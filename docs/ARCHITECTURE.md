# arsa — Architecture

Design and internals. For the metrics model, measurements, the capture-sync
investigation, and troubleshooting see [`DEBUG.md`](DEBUG.md). For build/run
instructions see the top-level [`README.md`](../README.md).

## 1. Overview

arsa moves display frames from a Linux **server** to a Linux
**client** with a short, mostly zero-copy pipeline, and sends input back the
other way. Three capture sources are supported behind one `CaptureSource`
trait:

- **KMS/DRM** (`--source drm`): the host's own scanout framebuffer, read via
  `GETFB2`/`GETCRTC` (needs `CAP_SYS_ADMIN`, kernel ≥ 5.8). This is the primary
  path.
- **QEMU D-Bus** (`--source qemu`): a QEMU guest's display via
  `org.qemu.Display1` scanout signals.
- **Portal ScreenCast** (`--source portal`): compositor capture through
  `org.freedesktop.portal.ScreenCast` and PipeWire (§4.3).

A frame is captured, optionally coded, and placed in a staging slot; the slot
is RDMA-WRITEn (or sent over TCP) into a client receive slot; the client
uploads it to the GPU and draws it in a Wayland window. Credits return as the
client frees slots. Input events, audio, and control messages ride separate
tagged TCP connections to the same server port.

The protocol crate (`rdma-display-proto`) is the single source of truth for
the wire format and is versioned (`VERSION`, currently 21). **Build the server
and client together** — a mismatch is rejected at `Hello`.

## 2. Data path

```
server                                              client
────────────────────────────────────────────────────────────────────────────
capture source            (drm poll / qemu D-Bus signal)
   │  dmabuf / raw frame
   ▼
materializer (Vulkan)     import scanout dmabuf, copy to host staging
   │  staging slot (pinned host RAM)
   ▼
codec                     raw | lossless (GPU) | pyrowave (GPU) | h264/h265/av1 (Vulkan Video)
   │  coded bytes in the slot
   ▼
RDMA WRITE + immediate ────────────────────────────► recv slot
   (or TCP length-prefixed frame)                     │
                                                      ▼
                                            Vulkan presenter (decode/upload → swapchain)
                                                      │
   ◄────────────── credit (slot free) ────────────────┘
```

The client also runs:
- an **input thread** (`TAG_INPUT`) that forwards `InputEvent`s;
- an **audio thread** (`TAG_AUDIO`) that plays the server's monitor capture;
- the **control channel** (`TAG_CONTROL`) for the handshake, mode request,
  credits, per-frame stamps, and clock-sync pings.

An optional **browser client** (`arsa-server --web`, §5.5) consumes the same
captured/encoded stream over WebSocket. It is H.264 all-intra only, uses
WebCodecs + Canvas instead of the Vulkan presenter, sends JSON input, credit
acknowledgements, and PCM audio over the same socket, and uses the shared
credit-window pacing with latest-wins consumption. Browsers authenticate with
standalone PIN pairing and an HttpOnly cookie (or a Mandala launch grant when
`--web-control` is enabled). Native and browser display consumers are mutually
exclusive through the shared `MediaBackend` lease.

## 3. Workspace layout

```
arsa/
├── crates/
│   ├── proto/        # wire structs, framing, MsgType, fourcc, InputEvent, keymap
│   ├── capture/      # CaptureSource trait; drm + qemu impls; InputSink; materializers
│   ├── codec/        # codec ids + the CPU reference (lossless format lives here)
│   ├── vkcodec/      # server Vulkan compute lossless encoder
│   ├── rdma/         # verbs setup, QP bring-up, slot MRs, WRITE loop, slots
│   ├── audio/        # PipeWire/Pulse monitor capture + client playback, wire format
│   ├── auth/         # X25519/SPAKE2 pairing, Noise IK, per-stream encryption
│   ├── lifecycle/    # lazy per-session bring-up/teardown helpers
│   ├── pipeline/     # shared GPU/FrameCodec + MediaBackend (capture/encode/audio/input owner)
│   ├── client/       # binary: control handshake, presenter, input, metrics
│   └── server/       # binary: native transport + web endpoint + apps.json + control channel
├── docs/             # ARCHITECTURE.md, DEBUG.md
├── scripts/          # build-pyrowave-docker.sh
├── install.sh        # release build + setcap
└── Cargo.toml        # workspace
```

## 4. Capture

### 4.1 KMS/DRM source (`crates/capture/src/drm.rs`)

`open_card` probes `/dev/dri/card0..8` (or `--drm-card`) and finds the active
scanout (or resolves a named `--display-output` connector to its CRTC — see §9).
On nvidia-drm the framebuffer pointer lives on the **plane** state, not the
legacy CRTC (atomic-only drivers do not populate `crtc.fb_id`), so the capture
picks the **first bound, non-cursor plane** in `GETPLANERESOURCES` order
(Sunshine's selection) and reads its `fb_id`.
`DRM_CLIENT_CAP_UNIVERSAL_PLANES` + `DRM_CLIENT_CAP_ATOMIC` are enabled first,
or the legacy getters report stale/zero state; if no plane is bound the
connector's CRTC is used instead. `probe_display` imports the current fb
(`GETFB2` → dmabuf) and returns a
`FrameFormat { width, height, stride, fourcc, modifier }`.

The capture loop polls `plane.fb_id` every 1 ms and emits a scanout only when it
changes — one frame per flip, silent while the screen is idle. The export
(`GETFB2` → `PRIME_HANDLE_TO_FD`) runs in the same iteration as the read, so the
compositor cannot destroy the fb in between. The *sync mode* adds a wait before
the read (§4.5).

### 4.2 QEMU D-Bus source (`crates/capture/src/qemu.rs`)

Connects to QEMU's D-Bus display server (session bus or a private
`--dbus-socket`), registers an `org.qemu.Display1.Listener`, and consumes:

- `ScanoutDMABUF(width, height, stride, fourcc, modifier, y0_top, fd)` — a new
  scanout (fd passed over D-Bus).
- `UpdateDMABUF(x, y, w, h)` — guest repaint of the current scanout.
- `Fence(...)` — an in-fence so the NIC does not read a half-written frame.

The listener thread and the RDMA/send thread communicate over a small mpsc
channel of frame events.

### 4.3 Portal ScreenCast source (`crates/capture/src/portal.rs`)

`--source portal` captures through the compositor instead of the KMS scanout.
It is the source to prefer on a Wayland desktop: the compositor composites, so a
captured buffer is complete when it is delivered — there is **no**
direct-scanout blank-frame failure mode, no root/`CAP_SYS_ADMIN`, and
`--capture-sync` does not apply (the `settle`/`fence` machinery exists only
because the KMS path reads a plane mid-flip).

"no root" has a wrinkle: `install.sh` setcaps the binary for `--source drm`, and
a process carrying file capabilities runs with `suid_dumpable=0` — **non-dumpable**
— so the portal, which identifies the caller by opening `/proc/<pid>/root`,
refuses it ("Unable to open /proc/&lt;pid&gt;/root"). The portal path therefore
drops its capabilities and calls `prctl(PR_SET_DUMPABLE, 1)` at startup.

`org.freedesktop.portal.ScreenCast` (`CreateSession` → `SelectSources` →
`Start` → `OpenPipeWireRemote`, driven through `ashpd`) yields a PipeWire node id
plus a remote fd. The PipeWire stream negotiates raw video and hands us dmabufs,
wrapped as the same `DmabufScanout` the KMS/QEMU sources produce, so the
materializer, codecs and transport are unchanged. The compositor draws the
cursor (`cursor_mode = Embedded`). The `restore_token` returned by `Start` is
cached in `$XDG_DATA_HOME/arsa/portal_token` and replayed on the next
run (with `persist_mode`), so the picker dialog only appears once — or again
whenever the token is revoked or the source changes.

It needs a session bus and a portal backend (GNOME, KDE,
`xdg-desktop-portal-wlr`, `xdg-desktop-portal-hyprland`). The `portal` feature
(`ashpd` + PipeWire) is on by default, so there is a single server binary;
`--no-default-features` builds without PipeWire. The portal has **no mode
control**, so
`--set-mode`/`--display-output` do not apply — the stream size is whatever the
compositor (or the user's picker choice) gives.

The portal covers display capture only. **Audio** stays on the pipewire-pulse
monitor (§8) and **gamepads** are never covered by the portal (`RemoteDesktop`
is keyboard/pointer/touchscreen only), so `--input` stays `uinput` and input is
deliberately not routed through the portal.

### 4.4 Frame materialization (`crates/server/src/gpu.rs`, `crates/capture/src/materializer.rs`)

The materializer turns a source frame into the linear wire bytes. `--materialize`
selects:

- **`vk`** (default): imports the scanout dma-buf into a Vulkan `VkImage` (with
  its DRM format modifier). On RDMA the preferred staging is registered with
  `ibv_reg_dmabuf_mr`: lossless writes into a device-local exportable
  `VkBuffer`, and raw posts a linear XRGB scanout dma-buf directly. If export
  or registration fails, it falls back to host-visible staging buffers that are
  also the RDMA slots (or the TCP video buffer): raw copies the scanout there
  on the GPU, lossless encodes into it, lossy packetizes into it. The import is
  cached per buffer (`buf_id`, format, stride, offset, modifier) and shared by
  the raw, lossless and lossy paths.
- **`plain`**: for scanouts that are already host-linear (`qemu gl=off`); no GPU.

The wire format is always `XR24`/BGRX bytes, top-first. When lossless is active
the Vulkan encoder imports the scanout into the same cached image and encodes
there — no full-frame readback (§6).

### 4.5 Capture sync modes (`--capture-sync`)

The loop always polls `plane.fb_id` at 1 ms and emits only when it changes. The
sync mode adds a wait before the read, trading latency against tearing:

| Mode | Behaviour |
| --- | --- |
| `auto` (default) | Use `fence` when the completion-fence watch is ready, else fall back to `settle:2ms`. |
| `settle[:ms]` | Read the current frame `ms` after its commit was observed (default 2 ms). |
| `fence` (alias `bpf`) | Read the current frame when the compositor's per-frame completion fence signals (tracefs; mounts it via `mount(2)` needing `CAP_SYS_ADMIN`, writes needing `CAP_DAC_OVERRIDE` — or pre-mount with `uid=`; falls back to `settle:2ms` until the watch is ready). |

The reasoning behind these (and why there is no userspace completion fence on
nvidia-drm) is in [`DEBUG.md`](DEBUG.md#4-capture-sync--handover-investigation).

## 5. Transport and protocol

### 5.1 Slots and flow control

The client allocates `--frame-slots` (default 5) receive slots of the codec's
worst-case size, registers them as memory regions, and advertises
`{rkey, addr, len}` per slot in `Buffers`. The server posts one RDMA WRITE
(single SGE) per frame into a slot, with the immediate word encoding
`{frame_seq, slot_index, flags}`. The immediate arrives as a completion on the
client's recv QP — the "frame N is in slot k" notification.

Flow control is a **frame window**: the client returns a `Credit(slot)` for
every frame it consumes (presented *or* superseded), and the server keeps at
most `window` frames sent-but-uncredited. On RDMA a credit also frees the
staging slot; with TCP there are no staging slots, so the credit is the *only*
backpressure (frames ride a length-prefixed stream on `TAG_VIDEO`). Either way
the client's present rate paces the server's sends.

### 5.2 Control protocol (`crates/proto`)

Framing: every native message is `u32 payload_len | u32 msg_type | payload`,
little-endian. The first byte of every native connection is a tag so the server
routes explicitly: `TAG_CONTROL=0x01`, `TAG_AUDIO=0x02`, `TAG_INPUT=0x03`,
`TAG_VIDEO=0x04`.

Handshake (native; the auth preamble in §11 runs before `Hello`):

```
client                                         server
  │── Hello {magic, version, caps, app?} ─────►│   negotiate transport (CAP_RDMA/CAP_APPS)
  │── SetMode {Keep|Set|Reset} ───────────────►│   apply to the compositor (§9)
  │                                            │   launch app before the reply (§5.6)
  │◄───────────────────── ModeReply ───────────│
  │◄──────────────────── AppList or AppError ──│   only for --list-apps
  │◄────────────────────────── Meta ───────────│   display geometry
  │◄───────────────────────── Codec ───────────│   codec id + slot size + chroma
  │── (RDMA endpoint exchange: QPN/PSN/GID) ───►│   over the control connection
  │── Buffers {slot rkeys/addrs} ─────────────►│
  │◄───────────────────────── Ready ───────────│
  │◄──────────────── frame RDMA WRITEs ────────│
  │── Credit(slot) ───────────────────────────►│
```

`MsgType`: `Hello=1, Meta=2, QpEndpoint=3, Buffers=4, Ready=5, Credit=6,
Bye=7, Input=8, Stamp=9, Ping=10, Pong=11, Rumble=12, Codec=13, SetMode=14,
ModeReply=15, AppList=16, AppError=17`.

`Hello` carries the optional Sunshine app name/id, optional built-in game
`source`+`key`, and the `--list-apps` flag. `CAP_APPS` is set when the server
has `--apps`, and `CAP_GAMES` advertises built-in Lutris/Steam launching.
`AppList` returns the names in file order and ends the connection before
capture; `AppError` rejects an unknown/unlaunchable app. Version 18 introduced
the app fields and messages; version 19 added game source/key.

Version 21 adds Moonlight-style per-session stream options to `Hello`:
`stream_fps` (capture/encoder cap; 0 = uncapped/consumer-paced),
`stream_bitrate_kbps` (single bitrate target: H.264 target or lossy
bitstream budget; 0 = codec default), and `frame_pacing` (0 balanced/auto,
1 lowest latency, 2 balanced, 3 cap-FPS, 4 smoothest). There is no server-wide
`--fps` or `--pace`; pacing and FPS are per-session client requests. In the
shared encoded producer the FPS cap is applied against **capture timestamps**
(with a 10% tolerance), not against post-encode completion time; otherwise
encoder latency was counted as part of the frame period and a 60 fps request
could skip every other 60 Hz frame.

`Stamp` carries the per-frame server pipeline timestamps (`t0`, `t0d`, `t0p`,
`t1s`, `t1`, `t2`, `t2c`, …) on a cross-host comparable wall clock; `Ping`/
`Pong` do clock sync so the client can compute an end-to-end figure. The
metrics model is documented in [`DEBUG.md`](DEBUG.md#1-metrics-model).

### 5.3 RDMA data path and zero-copy findings

One RC QP per session; RDMA WRITE with immediate; the completion loop busy-polls
`ibv_poll_cq` on a dedicated thread (no async runtime). `set_access(PERMISSIVE)`
is required on the QP (MR flags alone do not permit inbound writes), and
`RLIMIT_MEMLOCK` must cover the pinned pages.

The preferred server data path registers memory with `ibv_reg_dmabuf_mr`, so
the NIC reads GPU/scanout memory directly:

- **lossless**: the coded output lives in a **device-local exportable
  `VkBuffer`** (`VK_EXT_external_memory_dma_buf` + `VK_KHR_external_memory_fd`),
  exported per staging slot and registered with verbs. The Vulkan compute
  writes the coded stream there; no GPU→host transfer. The same GPU MRs are
  the link's local staging slots, so a successful GPU preflight allocates no
  host staging and needs no pinned host pages.
- **raw**: a **linear, top-first XRGB8888** scanout plane is registered as-is
  (modifier 0, exact stride, stable `buf_id`); the NIC reads the compositor's
  buffer. Tiled/other formats use the fallback copy.

The GPU staging is attempted at session setup, before any host staging. If
export, buffer allocation, or `ibv_reg_dmabuf_mr` fails, the server **falls
back to the host Vulkan staging path**: the coded output is written into a
host-visible `VkBuffer` (registered with `ibv_reg_mr`) and that buffer is the
link's staging slot (one GPU→host transfer). This is the same fallback used for
TCP. On the tested NVIDIA stack the compositor's scanout dma-buf registration
previously failed with `ENOMEM` (`nvidia-drm` exports through the static PRIME
path with no pin/unpin ops); the per-session/per-buffer fallback keeps that
configuration working. Lossy still packetizes on the CPU into the staging slot,
so it has no GPU dma-buf MR path yet. The client-side GBM/dma-buf MR probes are in
[`DEBUG.md`](DEBUG.md#5-client-zero-copy-c0-findings).

### 5.4 Frame pacing (`Hello.frame_pacing`)

Two clocks meet here: the capture is slaved to the *host* compositor's flips,
the present to the *client's* vsync (or VRR). Nothing couples them, so the
server in the middle is the only place a frame is ever deliberately held. Its
flow-control window (§5.1) is that lever: too small and the pipeline stalls (the
rate drops below the source); too large and it queues (latency creeps).

The right size is the **bandwidth-delay product counted in frames**. The server
measures the send -> client-credit *turnaround* (the **max over the last 16
credits**; it already includes the client's decode and its wait for the next
present) and the **source** frame *period* (the capture cadence), and sets

```
window = ceil(turnaround / source_period)   # floored at 1, capped at --frame-slots
```

The turnaround is a **windowed max, not an EMA**: the window must cover the
worst case to avoid stalling, but a mean under-reports the tail. The 16-credit
bound is what keeps a one-off stall (a retransmit, a scheduling hiccup) from
pinning latency high indefinitely — the same reason the ring jitter target is
bounded.

The source period is the **minimum of a sliding window of capture intervals**,
not an EMA or a higher percentile: the raw interval is bimodal — the trace
reader's scheduling jitter on the short side, and the compositor's
damage-driven idle gaps on the long side — so an EMA wobbled between ~16 and
~155 ms and made the window oscillate 1..3. A higher percentile instead follows
the *achieved* cadence, which is self-limiting. The minimum is the fastest flip,
i.e. the display period, which is the right denominator. It is then **clamped to
`[mode_period, 2 × mode_period]`** (`display::Mode::period_us`): a sub-vblank
interval is a measurement artifact (two `t0` reads close together), not a real
flip, and letting it through shrinks the period and inflates the window; the
upper clamp stops a sustained slow/idle source from halving the window. Before
the first interval measurement the known output period is used as the estimate
(and remains the fallback for sources whose capture cadence is unknown), so a
fresh session does not sit on the small "not measured" window.

Encoded sessions (H.264/H.265/AV1) get their source period from the shared
`VideoSession` producer, which measures every source frame before the
latest-wins mailbox drops superseded frames. Feeding only the frames the
sender drains would make the interval follow the send cadence instead of the
source, re-introducing the self-throttling fixed point.

The denominator must be the *source* period, **never the send interval**. The
send interval is a consequence of the window — in steady state
`send_interval == turnaround / window` — so dividing by it makes the formula
`ceil(turnaround / (turnaround/window)) == window`: a neutral fixed point that
just holds whatever it first computed and can never climb out of a bad value.
(That is exactly how the window collapsed to 1 on a 30 ms-RTT link and capped
the rate at `1/turnaround`.) The source period is independent of the window, so
the formula is stable and correct.

The turnaround is timestamped when the **control reader receives the credit**,
not when the sender loop later consumes it, so the server's own loop latency is
not billed to the measurement.

`Hello.frame_pacing` selects the policy per session:

| Mode | Window | Use |
| --- | --- | --- |
| `balanced` / default (2/0) | `ceil(turnaround / source_period)`, capped at `--frame-slots` | Keeps the pipe full without queueing; adapts to the link. |
| `latency` (1) | `1` | Present-paced: the client's credit gates every frame. Lowest latency; only for `turnaround` ≪ the frame period (RDMA/same-host) — on a WAN it caps the rate at `1/turnaround`. |
| `cap-fps` (3) | `balanced` window + `stream_fps` cap | Caps capture/encode rate while keeping BDP pacing. |
| `smoothness` (4) | `--frame-slots` | Never gate: buffer as far as the transport allows. Smoothest cadence, highest latency. |

The chosen window, the turnaround, the source period and the send interval are
logged (debug) on every change **and every 2 s**, so the measurements are visible
after startup. The policy, source-period estimator and window state live in the
shared `rdma-display-pacing` crate, used by `ServerLink` (native/Android) and
the browser WebSocket session.

Both transports obey it. RDMA already had credits (the window was implicitly
`--frame-slots`); the window now *narrows* it. TCP previously had no frame-level flow
control at all, so the server free-ran into the socket buffer and the client
subsampled — the window is new there. Beyond the window, frames are dropped
**latest-wins** at both the server's capture mailbox and the client's drain, so
nothing queues and no GPU work is spent on a frame that will not be shown.

### 5.5 Web mode (`--web`)

`arsa-server --web` starts a separate HTTP/WebSocket listener (default
`127.0.0.1:4792`, `--web-listen ADDR:PORT`) after the startup preflight. It
serves a self-contained page at `/` (`Cache-Control: no-store`) and upgrades
`/ws` to a WebSocket. Same-origin branding assets embedded in the server
binary (`/favicon.ico`, `/favicon.svg`, `/favicon-32.png`,
`/apple-touch-icon.png`, `/icon-192.png`, `/icon-512.png`, and
`/site.webmanifest`) are served without pairing and cached for one day. The
listener is plain HTTP/WS, so bind it only to a
trusted interface or put it behind a TLS reverse proxy. Browser requests are
protected by standalone one-time PIN pairing: `GET /` without a valid
`arsa_web` cookie serves a pairing page, `POST /auth/pair/start` prints a
6-digit PIN in the server log, and `POST /auth/pair/finish` verifies it and
sets an `HttpOnly; SameSite=Lax` cookie (plus `Secure` when
`X-Forwarded-Proto: https`). Only SHA-256(token) is stored in
`authorized_browsers`; pending PINs expire after 5 minutes, allow 5 attempts,
and are capped in number. Pairing is allowed only over HTTPS or a loopback
`Host`. `/apps` and `/ws` require the cookie; WebSockets also require a
same-origin `Origin` matching `Host`/`X-Forwarded-Host`. See
[`nginx-web.conf.example`](nginx-web.conf.example) for a TLS configuration.

With `--web --web-control` (disabled by default), arsa also creates/read a
controller bearer token at `$XDG_DATA_HOME/arsa/controller_token` (mode 0600)
and exposes loopback-only `POST /controller/launch`. Mandala sends a validated
`source`/`key` and `return` URL with the Bearer token and receives a 60-second,
single-use grant. The browser navigates to `/play?grant=...`; arsa consumes the
grant, sets a five-minute `arsa_play` cookie (`HttpOnly`, `SameSite=Lax`,
`Secure` behind HTTPS), and redirects to `/`. The page injects only the
resolved launch name and return URL; `/ws` consumes the launch session once
and launches the game. Raw game descriptors stay out of the browser URL and
the controller token never leaves the Mandala↔arsa loopback request.


The HTTP listener itself owns no capture resources. Each `/ws` connection
acquires the shared `MediaBackend` with `ActiveConsumer::Browser`, a forced
H.264 codec, the session connector, and a fresh rumble hub. Query options from
the initial config screen (`width`/`height`, `fps`, `bitrate`, `pacing`,
`audio`) resolve through the shared stream policy into `StreamOptions` (FPS
cap, H.264 bitrate, pacing policy) before acquisition; a non-current resolution
is applied as a best-effort display-mode request and DRM scanout re-probe while
holding the shared display-mode state, and is restored by the main loop once
the backend is idle. Acquisition starts capture, encode, input, and audio;
releasing the `MediaLease` on socket close stops them. The lease is exclusive,
so a running browser and a native display session cannot coexist (§6).

**Video.** The server waits for the first H.264 access unit, extracts its
SPS/PPS, builds a WebCodecs `avc1.PPCCLL` configuration with an
AVCDecoderConfigurationRecord (`description`, base64 in the config JSON), and
sends a text config:

```json
{"type":"config","codec":"avc1.4D002A","width":1920,"height":1080,
 "description":"…","audio":{"rate":48000,"channels":2}}
```

Every following binary message is:

```text
kind=0: u8 | unix_us: u64 LE | capture_us: u32 LE | encode_us: u32 LE | seq: u64 LE | AVCC
kind=1: u8 | unix_us: u64 LE | PCM
```

`kind=0` is one H.264 all-intra access unit converted from Annex-B to AVCC
length-prefixed NAL units. `kind=1` is a batch of interleaved f32le stereo PCM
at 48 kHz; the timestamp is the first packet's capture timestamp. The browser
feeds video to `VideoDecoder` with `optimizeForLatency` and
`hardwareAcceleration:'prefer-hardware'`, then draws each `VideoFrame` to a
Canvas. A parameter-set or geometry change sends a new config message.

Web video uses the same credit-window pacing as native: after drawing a frame
(or superseding a queued frame), the browser sends `{t:"credit",seq}`. The
server's WebSocket loop owns the shared `WindowState`/`SourcePeriod`, waits for
window room without draining the latest-wins mailbox, and keeps the browser's
decode queue bounded. The JS side keeps at most one frame in the decoder and
one latest queued frame, crediting stale frames immediately; H.264 all-intra
makes skipping safe. The initial config screen sends the Android-equivalent
Stream options (`fps`, `bitrate` in kbit/s, `pacing` values `latency`,
`balanced`, `cap-fps`, `smoothness`) which map to `StreamOptions` and the
shared pacing policy; a persisted `audio=0` skips audio delivery/playback.
Switching tabs/backgrounding sends `{t:"pause",paused:true}` and closes the
client decoder after returning outstanding credits; the server loop skips
video/audio sends (draining/discarding queued audio) while paused and still
answers pongs. On visibility return the client sends `paused:false`, recreates
`VideoDecoder` from the saved config, and resets metrics baselines; the server
sends the freshest frame from the backend mailbox.

The WebCodecs chunk timestamp is the browser's local decode-submission time;
the server's `unix_us` is carried on the wire but is not currently used to
schedule video. Audio playback is also ring-buffer paced rather than
server-clock scheduled. Both timestamps are available for future A/V sync.

**Audio.** The web adapter drains the capture mailbox in bounded batches of up
to 8 packets (8 × 5 ms = 40 ms) per video iteration, so the 200 packets/s
capture rate is not truncated to the ~60 Hz video loop. The browser creates
one `AudioWorklet` PCM ring buffer (target ~25 ms, trim above ~250 ms, hard cap
2 s) and resumes `AudioContext` on the first click/capture gesture. There is
one playback path, not one timer per packet.

**Backpressure and flow control.** Video uses the shared credit-window state
described above rather than native `Credit` control messages: the backend
publishes only the latest encoded frame, the WebSocket loop waits for window
room without draining that latest-wins mailbox, and the browser returns JSON
`{t:"credit",seq}` after drawing a frame or superseding/dropping a queued one.
The JS side keeps at most one frame in WebCodecs plus one latest queued frame,
so a slow decoder cannot accumulate an unbounded browser queue. Frames skipped
because the socket is not writable advance the server sequence and are dropped,
not queued; writes poll `POLLOUT` with a 250 ms socket timeout, and audio is
sent only while the socket is writable. The browser does not use the native
`Stamp` control stream; its metrics read `capture_us`/`encode_us` and `seq`
directly from the binary video header.

**Input.** The browser sends JSON text messages on the same WebSocket:
`key`, `btn`, `abs`, `rel`, `gpbtn`, and `gpaxis`. Pointer capture uses
`requestPointerLock({unadjustedMovement:true})` with relative deltas; without
lock it maps the pointer through the letterboxed canvas to absolute guest
coordinates. Gamepads are polled from `navigator.getGamepads()` every 16 ms;
the web path has no rumble back-channel. Keyboard `code` values are mapped to
Linux keycodes/qnum on the server. Held keys, buttons, and gamepad state are
released on blur, visibility change, pointer-lock exit, page hide, or socket
close, so a browser disconnect cannot leave a key stuck in `uinput`.

**UI and metrics.** The page opens on a Material 3 dark stream-options config
screen matching Android's Stream card (Resolution, Frame rate, Bitrate, Frame
pacing, Video scaling, Play audio, Show metrics overlay) with no connection or
apps cards, saved in `localStorage`; Start opens the WebSocket. Video scaling is
client-side (Stretch, Keep aspect ratio with black bars, or native 1:1
Centered). The on-stream strip is reduced to Grab, Fullscreen, and End;
Metrics and Audio moved to the config screen, though `Ctrl+Alt+M/A` shortcuts
still toggle them at runtime. `Ctrl+Alt+G/F/Q` match the remaining buttons;
`Esc` remains browser-controlled (it releases pointer lock and may exit
fullscreen). Ending a session without a `return=` URL returns to the config
screen with the saved options. The metrics panel uses the unified summary
shared with native and Android:
resolution/codec, received FPS and bandwidth, then median Capture, Encoder,
Network, Decode, Presentation, and End-to-end (with p95). The server includes
per-frame capture/encode durations in each binary frame header; Network is the
WebSocket ping round-trip estimate (`RTT/2`), Decode runs from frame receipt to
WebCodecs output, and Presentation from output until the next animation frame
paints the canvas. See §1 of `DEBUG.md` for the shared definitions.

Browsers differ substantially here: Chrome/Chromium is the recommended web
client; Firefox works but may use a slower WebCodecs H.264 path (measured
numbers and the reverted OffscreenCanvas-worker experiment are in
[`DEBUG.md`](DEBUG.md#3-performance)).

Web mode uses the standalone PIN/cookie authentication described above (not
the native Noise/SPAKE2 handshake), and does **not** implement TLS,
WebTransport, or lossless/PyroWave. Resolution selection uses the same
best-effort display-mode request as native when a display-control backend is
available; otherwise the session streams the server's current desktop. With
`--apps` a `?app=NAME` query (on `/` or `/ws`) launches that allowlisted app
the same way as a native session (§5.6).
A browser can also
launch a game directly with `?source=lutris&key=<slug>` or
`?source=steam&key=<appid>`; those descriptors synthesize an internal wrapper
entry and use the same process-group lifecycle. A `return=<url>` query makes
the page redirect back after the game exits or the browser ends the session.
`/apps` returns the available static app names as JSON.

### 5.6 Sunshine app sessions (`--apps`)

`arsa-server --apps path/to/apps.json` loads Sunshine's application catalog
(`crates/server/src/apps.rs`). The canonical shape is an object with an `apps`
array; a bare array is also accepted. Only launch-relevant fields are used:

- `name` (required; `id` is an accepted alias, and matching checks both
  case-insensitively);
- `cmd` (string or string array; `command`/`arguments`/`args` are accepted
  aliases), split with shell-quoting rules but **not** run through a shell;
- `working-dir` (`cwd` alias, with `~` expansion).

Everything else — `prep-cmd`, `undo`, `detached`, `image-path`, `output`, and
so on — is ignored. An entry with an empty command is Sunshine's “Desktop”: the
session streams without launching anything.

The native client passes `--app NAME` (or `--list-apps`), or
`--game lutris:<slug>` / `--game steam:<appid>`; the name or source/key travels
in `Hello`. The server advertises `CAP_APPS` when a catalog is configured and
`CAP_GAMES` for built-in game launching. It replies with `AppList` (file order)
or `AppError` for list requests, and ends a list request before capture. An app
or game is launched after the mode request but before `ModeReply`; a launch
failure rejects the session with `AppError`.

A launched app gets a fresh process group, inherits the server's environment,
cwd, stdout/stderr, and credentials, and is owned by the session. When the
leader exits, the native server sends `Bye` with its exit code and closes the
stream; a browser session receives an `{"type":"ended","reason":"app-exited",
"app":…,"code":…}` message before the WebSocket closes. When the client
disconnects, the server sends SIGTERM to the whole group and SIGKILL after
`--app-kill-grace` seconds (default 5). There is deliberately no app log
directory: app output goes to the server's stdout/stderr. Browser sessions use
`/?app=NAME` (or `/ws?app=NAME`) to launch an allowlisted entry; the app is
spawned after the browser acquires the media lease, and a failed launch returns
an error frame. Browser `source=lutris` uses a wrapper that prefers
`lutris -b` to generate a standalone run script (falling back to
`lutris:rungame/<slug>`), while `source=steam` waits on Steam's
`SteamLaunch AppId=<appid>` reaper so the stream follows the game rather than
the short-lived launcher. On the native client, `Bye` or a control-channel EOF is
terminal: it stops the session instead of reconnecting, so an app exit returns
to the user rather than restarting the stream.

## 6. Codecs (`crates/codec`, `crates/vkcodec`)

Selected with the server's `--codec auto|raw|lossless|h264|h265|av1|lossy` (default `auto`). `lossy`/`pyrowave` aliases the PyroWave path.
The client sends its preference in `Hello.codec_pref` (`CODEC_ANY` = none); the
server makes the final choice and reports it in the `Codec` message, which the
client uses to size its slots and build its decoder. With `auto` the client may
pick any codec it can decode (raw/lossless/lossy); an explicit `--codec`
on the server overrides the client's request (logged). Ids:

| id | codec | notes |
| --- | --- | --- |
| 0 | `raw` | no header; the slot holds the raw frame (`stride × height`). |
| 1 | `lossless` | tile-delta against the previous frame; GPU-encoded. |
| 2 | `lossy`/`pyrowave` | PyroWave intra-only GPU codec; needs `libpyrowave-shared.so`. |
| 3 | `h264` | Vulkan Video hardware all-intra H.264. |
| 4 | `h265` | Vulkan Video hardware all-intra H.265. |
| 5 | `av1` | Vulkan Video hardware all-intra AV1 where supported. |

### Shared media backend (`crates/pipeline/src/backend.rs`)

Native H.264/H.265/AV1 and the browser endpoint use one `MediaBackend` per
server process. It owns the capture source, Vulkan `FrameCodec`, audio capture,
input sink, geometry, and teardown. Transports are thin adapters:

- native: acquires a lease on control-connect, drains the latest encoded frame,
  and writes it into the RDMA/TCP slot with the existing slot/credit logic;
- browser: acquires a lease on `/ws`, sends the latest H.264 frame over
  WebSocket, and releases on close.

Each `EncodedVideo` carries the codec bytes, H.264 parameter sets, keyframe
flag, capture timestamp, and geometry. The backend publishes a single latest
frame with a sequence number rather than a queue, so a slow consumer drops
stale frames instead of adding latency. `MediaLease` is exclusive
(`ActiveConsumer::Native` or `Browser`): raw/lossless/PyroWave native sessions
reserve the same backend without starting its producer, so browser and native
display consumers can never run at the same time. Audio and input are created
and stopped with the lease, not by each transport. The native adapter uses the
codec negotiated in `Hello`; the web adapter always requests H.264.

### Lossless (v2)

- The frame is cut into `tile × tile` tiles (`tile = 1 << tile_log2`, default
  64 px). Each frame is **full** or **delta** against the previously decoded
  frame (only changed tiles).
- A changed tile picks the cheapest of `RAW` (valid pixels), `REF` (runs of
  `cur ^ ref`), or `DPCM` (runs of the horizontal predictor
  `cur[x] - cur[x-1]`); ties prefer `RAW`, then `REF`, then `DPCM`, so the coded
  total is deterministic even though the GPU packs payloads in atomic order.
- The payload carries a CRC32, so a desync or transport fault is caught by the
  decoder instead of showing wrong pixels.
- Because the codec is lossless, the server's and client's references are the
  same pixels and cannot drift. The server resets the reference on every new
  session, so the first frame is always full.

Wire layout (see `crates/codec/src/lib.rs` for the reference):

```text
offset  size          field
  0     1             magic 0xC0
  1     1             codec (1 = lossless)
  2     1             version = 2
  3     1             flags: bit0 = delta/full
  4     1             tile_log2
  5     3             reserved
  8     4  LE         width
 12     4  LE         height
 16     4  LE         stride
 20     4  LE         changed tile count
 24     4  LE         index capacity (tiles_x * tiles_y)
 28     4  LE         crc32 of the payload
 32     4  LE         total payload words
 36    12             reserved
 48     cap*12 LE     tile entries {tile_id, off_words, (mode<<16)|len_words}
 48+cap*12  payload    packed tile payloads, in write order
```

**Reference-chain invariant:** a delta references the previous frame, so the
client must decode *every* received frame in order, even ones it will not
present (it presents only the newest). Skipping one desyncs the chain and trips
the CRC.

**Encoding cost.** The server imports the scanout into a Vulkan `VkImage` (with
its DRM format modifier) and runs the tile-delta compute there. On RDMA the
coded delta is written into a **device-local exportable `VkBuffer` registered
with `ibv_reg_dmabuf_mr`**; if that export/registration is unavailable it falls
back to the staging slot's host-visible `VkBuffer` (registered as the RDMA slot
/ TCP buffer). Either way there is no CPU copy. The import is **cached per
buffer** (`buf_id`, format, stride, offset, modifier) — a compositor swaps a
handful of buffers, so steady state pays only the encode. The sampled image is
`(R,G,B,A)`; the coded word is memory-order `(B,G,R,A)`, so the image shader
applies `.bgra`. The client decodes the coded stream with its Vulkan compute
decoder (`crates/client/src/vklossless.rs`). The CPU reference and round-trip
tests live in `crates/codec`; performance notes are in
[`DEBUG.md`](DEBUG.md#3-performance).

### Vulkan Video (`h264`, `h265`, `av1`)

These are standard hardware lossy codecs, not replacements for the lossless
path. The server imports the compositor's scanout dma-buf into the shared
`VkCore`, runs a compute shader that converts RGB→NV12 into two GPU storage
planes, copies those planes into the Vulkan Video encoder input, and encodes
with `VK_KHR_video_encode_*`. When the scanout import or GPU conversion is not
available (for example a host-linear QEMU scanout or unsupported storage
format), the existing materializer/CPU conversion remains the fallback.
The client decodes with `VK_KHR_video_decode_*` into the hardware DPB/output
image, then copies the two decoded planes into ordinary single-plane R8/R8G8
sample images with a GPU image copy. The presenter samples those images with
the NV12 shader. There is no decoded-frame CPU readback, split, or upload.
Sampling multi-planar video images directly would require a YCbCr conversion
and is not portable across drivers. The current implementation is all-intra, 8-bit 4:2:0, and
capability-gated. AV1 encode uses a small local FFI for structures newer than
Ash 0.38.

The video queues/sessions use the shared `VkCore` device. Encoder input and
decoder output images are created for both the video and graphics/compute queue
families, and the scanout conversion runs on the shared compute queue.

### Lossy (PyroWave)

Intra-only GPU codec. The server imports the scanout dmabuf into a Vulkan image
and runs PyroWave's `encode_gpu_scaled_synchronous` (RGB → YCbCr + scale), then
packetizes the bitstream **directly into the host staging slot** at the final
header offset — no GL, no full-frame readback, no temporary packet buffer. The
packetizer consumes a CPU output pointer, so lossy stays on the host-MR path
(no `ibv_reg_dmabuf_mr`); a GPU bitstream output would be a future PyroWave
API. The client decodes on the GPU into Y/U/V planes and converts to BGRA.
Because
it is intra-only there is no reference-chain invariant and no CRC.
`--bitrate MBPS` sets the default stream bitrate target in Mbit/s. For lossy
it is converted to PyroWave's per-frame byte cap at a nominal 60 fps
(`MBPS * 1e6 / 8 / 60`; slot = cap + 1 MiB); the same CLI option is the H.264
target. A client can request its own value in `Hello.stream_bitrate_kbps`
(client `--bitrate`, Android bitrate setting), which overrides the server
default per session.
`--lossy-chroma 420|444` picks subsampling. The `.so` is `dlopen`ed from beside
the binaries (`$ORIGIN` rpath); build it against the lab's glibc with
`scripts/build-pyrowave-docker.sh`.

## 7. Client presenter (`crates/client`)

### 7.1 Slot memory

The client allocates one contiguous host pool with N slot regions. RDMA
registers each region with ordinary `ibv_reg_mr` (not `ibv_reg_dmabuf_mr`); the
TCP reader writes directly into the same regions. The whole pool is imported
once with `VK_EXT_external_memory_host` as one host-visible `VkBuffer`, so raw
and lossless address a slot by byte offset with no CPU copy. Pool import is
required for raw/lossless: if the device cannot import it, the client reports
the capability error instead of adding a CPU copy fallback. Lossy PyroWave
decode planes stay on the client's Vulkan device. There is no EGL/GL context
and no dma-buf import/export on the client.

### 7.2 Vulkan presenter (`--output vk`)

Raw wayland-client + wayland-protocols (no sctk/winit) creates an xdg_toplevel.
`VkCore::new_client` creates the `VK_KHR_wayland_surface`/`VK_KHR_swapchain`
instance and device on the same `VkCore` used by PyroWave and the decoder.
Presentation uses dynamic rendering into a `MAILBOX` swapchain when the
compositor supports it (falling back to FIFO); the letterbox blit and metrics
overlay are Vulkan fragment shaders. Raw/lossless slots are credited after the
render fence that read them completes; only the newest frame is presented,
while every lossless delta is decoded in order. `--output none` keeps the headless stats/dump path
(lossless uses the Vulkan decoder and reads back only for stats/dump).

Event integration stays on plain threads: `event_queue.prepare_read()` →
`poll(fd)` → `read()` → `dispatch_pending`, interleaved with RDMA completions
and Vulkan WSI/presentation feedback.

**GPU lossless decode.** With `--codec lossless`, the client decodes deltas in
a Vulkan compute pass into one persistent `R8G8B8A8` image. The compute shader
reads the slot region directly from the imported receive-pool `VkBuffer`, and
the image is both the reference chain and the sampled video source, so there is
no per-frame full-frame upload and no CPU coded copy on the normal path. The
raw path copies the received BGRX slot region into one sampled image; the lossy
path samples PyroWave's three Vulkan R8 planes through a YUV fragment shader.

### 7.3 Presentation latency

`wp_presentation` feedback gives the true on-screen timestamp
(`display = tp − t5`), which is the compositor's queue-to-scanout, not our work.
The Vulkan presenter marks the surface fully opaque and requests `MAILBOX`
presentation when available, so a ready frame replaces the queued one instead
of accumulating display-interval latency. See
[`DEBUG.md`](DEBUG.md#6-presentation-latency).

### 7.4 Client buffer/transfer matrix

Let **N** = `--frame-slots`, **S** = swapchain images (driver-chosen, typically
2–3), and **P** = lossy packet count. "CPU copy" means an explicit host memcpy
in client code; the transport receive copy is listed separately. "GPU copy"
means an explicit Vulkan transfer command; sampling the final image/planes and
scanout are not counted. PyroWave's internal decoder buffers and Vulkan
command/fence objects are library/driver-owned and not listed.

**Transport receive: one stable host pool**

The client allocates one contiguous host allocation with **N** slot regions.
RDMA registers each region with ordinary `ibv_reg_mr` (the client does **not**
use `ibv_reg_dmabuf_mr`); TCP reads directly into the same regions. Slot
pointers are stable for the whole session.

| Transport | Receive storage | Inbound transfer | App CPU copy |
| --- | --- | --- | --- |
| RDMA | **N** regions of one host pool, registered with `ibv_reg_mr` | NIC RDMA WRITE straight into the slot region | **0** |
| TCP | **N** regions of the same host pool | socket `read_exact` directly into the slot region | **1** kernel→user per frame (AES-GCM decrypts in place) |

For RDMA and TCP window paths, the pool is imported **once** with
`VK_EXT_external_memory_host` as **one host-visible `VkBuffer`**. The raw and
lossless paths address slot regions with a byte offset into that buffer.

**Window (`--output vk`)**

| Codec | Transport | Persistent Vulkan buffers | GPU work before present | Present | App CPU copies/frame |
| --- | --- | --- | --- | --- | --- |
| raw | RDMA | **1** host-visible receive-pool `VkBuffer` + **1** sampled RGBA8 image + **S** swapchain images | **1** slot-region→sampled-image copy | sample image→swapchain | **0** |
| raw | TCP | same receive-pool `VkBuffer` + **1** sampled RGBA8 image + **S** swapchain images | **1** slot-region→sampled-image copy | sample image→swapchain | **0** (network copy only) |
| lossless | RDMA | **1** receive-pool `VkBuffer` + **1** persistent RGBA8 reference/sampled image + **S** swapchain images | compute reads the slot region directly and writes the reference image | sample image→swapchain | **0** |
| lossless | TCP | same receive-pool `VkBuffer` + **1** RGBA8 image + **S** swapchain images | compute reads the slot region directly and writes the reference image | sample image→swapchain | **0** (network copy only) |
| lossy | RDMA | **3** R8 decode planes + **S** swapchain images (+ PyroWave internals) | **P** packet pushes into PyroWave; GPU decode writes planes | YUV→RGB in fragment shader→swapchain | **0** full-frame copies |
| lossy | TCP | same **3** R8 planes + **S** swapchain images | **P** packet pushes; GPU decode writes planes | YUV→RGB in fragment shader→swapchain | **0** full-frame copies |
| h264/h265/av1 | RDMA/TCP | **1** decoded NV12 DPB/output image + **2** single-plane R8/R8G8 sample images + **S** swapchain images | Vulkan Video decode writes the image; GPU plane copies into sample images; no readback/split/upload | NV12→RGB in fragment shader→swapchain | **2** GPU plane copies |
| h264/h265/av1 server | RDMA/TCP | one imported scanout + two small storage planes + encoder input | GPU RGB→NV12 compute + GPU plane copies into the encoder input | Vulkan Video encode→host staging slot | **0** CPU pixel copies on the scanout path |

Notes:

- `VK_EXT_external_memory_host` is required for raw/lossless; a failed pool
  import is fatal (no host-staging CPU-copy fallback). Lossy does not need it.
- PyroWave packet pushes are library-owned bitstream copies; there is no
  dma-buf export/import, no GL import, and no CPU YUV→RGB conversion in the
  window path.
- `--metrics` adds **1** small RGBA8 overlay image + **1** host-visible overlay
  buffer; each refresh (~4 Hz) is **1 CPU + 1 GPU** copy.

**Residency**

| Resource | Resident in | GPU access |
| --- | --- | --- |
| Receive pool (N slots) | CPU RAM; RDMA-pinned, TCP reader-owned | NIC writes (RDMA) / reader writes (TCP); imported as one `VkBuffer` |
| Imported receive-pool `VkBuffer` | CPU RAM; VkBuffer over the pool | GPU reads slot regions over PCIe |
| Raw sampled RGBA8 image | GPU device-local memory | buffer→image copy then fragment sample |
| Lossless reference/sampled RGBA8 image | GPU device-local memory | compute writes; fragment samples |
| Lossy Y/U/V planes | GPU device-local memory | PyroWave decode writes; fragment samples |
| Swapchain images | GPU/driver-managed memory | render target; compositor scans out |
| Metrics overlay image | GPU device-local memory | small CPU upload; fragment samples |
| Headless readback buffers | CPU RAM | GPU→CPU only for stats/dump |
| PyroWave bitstream/decode state | library-owned (CPU control + GPU resources) | opaque; not counted |

So the window mental model, with residency, is now:

- **raw RDMA:** CPU pool slot → **GPU** sampled image → **GPU** swapchain.
- **raw TCP:** kernel→CPU pool slot → **GPU** sampled image → **GPU** swapchain.
- **lossless:** CPU pool slot → **GPU** compute reads the host slot and writes the **GPU** reference image → **GPU** swapchain.
- **lossy:** CPU pool slot → PyroWave bitstream state → **GPU** YUV planes → **GPU** swapchain.
- There is **no GPU→CPU transfer** on any window path.

The swapchain is a render target, not a memcpy destination. The final step is a
fragment-shader draw; `vkCmdCopyBufferToImage` is used only for the raw
slot→image upload and the small overlay upload.

**Current hot-path synchronization**

The data model is now one receive `VkBuffer`, but not every CPU/GPU round trip
has been removed yet:

- raw slot→image copy is now recorded in the present command buffer; the raw
  slot is credited only after the render fence completes (the next frame
  boundary), so there is no `one_shot` wait on the raw hot path.
- lossless deltas are recorded into the present command buffer when the host
  pool import is available; all deltas received in one drain share one GPU
  submission, and their slots are retired after the render fence. If the pool
  import failed, the private coded buffer forces a synchronous one_shot decode
  per delta so batched dispatches cannot overwrite each other.
- lossy now queues PyroWave decode asynchronously and adds its release timeline
  semaphore to the render submit. The CPU is not blocked on the window path;
  the plane layout transition is a barrier in the present command buffer. The
  old synchronous PyroWave wait remains only for the headless stats/dump path.
  The render fence is no longer waited on before `vkQueuePresentKHR`.
- Raw direct host-buffer sampling was benchmarked (`docs/DEBUG.md`,
  `raw_host_bench`): at 4K it was only ~2% faster than the copy-to-image path,
  so production raw keeps the copy/sampled-image path for scaling, overlay and
  direct-scanout flexibility.

**Headless (`--output none`)**

| Codec | Transport | Persistent client buffers | Per-frame transfers | Stats/dump readback |
| --- | --- | --- | --- | --- |
| raw | RDMA | **N** receive-pool slots only (no Vulkan) | none | CPU stats; `--dump` copies the slot once |
| raw | TCP | **N** receive-pool slots only (no Vulkan) | network receive only | CPU stats; `--dump` copies the slot once |
| lossless | RDMA | receive pool + **1** coded `VkBuffer` + **1** RGBA8 image | **1 CPU** coded-slot→coded-buffer copy; compute decodes in place | every 60th frame: **1 GPU** image→host + **1 host** readback→Vec; `--dump` once |
| lossless | TCP | same | **1 CPU** coded-slot→coded-buffer copy; compute decodes in place | every 60th frame: **1 GPU** image→host + **1 host** readback→Vec; `--dump` once |
| lossy | RDMA | **3** R8 planes + lazy Y/U/V readback buffers + lazy BGRA buffer | **P** packet pushes; GPU decode writes planes | every 60th frame: **3 GPU** plane→host + **1 CPU** YUV→BGRA + **1 host** BGRA→Vec; `--dump` once |
| lossy | TCP | same | **P** packet pushes; GPU decode writes planes | every 60th frame: **3 GPU** plane→host + **1 CPU** YUV→BGRA + **1 host** BGRA→Vec; `--dump` once |

Headless stats are sampled every 60 frames; `--dump` reads back once. The
lossy readback buffers are allocated lazily on the first stats/dump access.
The headless lossless path still uses its private coded-buffer copy; moving it
onto the imported receive pool is the same optimization as the window path.

### 7.5 Input capture and grab

Keyboard and pointer are read from the Wayland seat. Two pointer modes:

- **Absolute (default)**: `wl_pointer.Motion` → device pixels → un-letterboxed
  guest pixels → `InputEvent::Abs`.
- **Grab** (`Ctrl+Alt+G`, or `-g`/`--grab` at startup): the pointer is locked
  with `zwp_pointer_constraints_v1` and raw deltas come from
  `zwp_relative_pointer_v1` → `InputEvent::Rel` (local cursor hidden). The
  keyboard is grabbed with `zwp_keyboard_shortcuts_inhibit_v1`, so the
  compositor's own shortcuts (Alt+F4, Alt+Tab, …) reach the guest as plain
  keys. If the global is missing, the grab degrades to mouse-only.

`Ctrl+Alt+G` is the only way out; a focus shuffle deliberately does not release
the grab (the pieces self-heal: the lock re-acquires on pointer entry / on the
`unlocked` event, the inhibitor re-engages on keyboard focus). Held keys and
buttons are flushed on focus loss so the guest never keeps a key down.

Gamepads are read from `/dev/input/event*` (filtered by `BTN_GAMEPAD`),
optionally `EVIOCGRAB`ed so the local compositor does not double-consume them,
and forwarded as `InputEvent::GamepadBtn/Axis`. Rumble returns from the server.

### 7.6 Android client (`android/`, `crates/client-android`, `crates/client-core`)

The Android client is a native Rust client with a thin Kotlin shell:

- `crates/client-core` is shared by `arsa-client` and Android. It owns the
  Moonlight-style `StreamSettings` (resolution, FPS, target bitrate, frame
  pacing, audio), auth preamble wrapper, the portable authenticated TCP
  session (control handshake, video/audio/input streams, credits, latest-wins
  video queue, audio packet queue), and the shared unified metrics model
  (`MetricsWindow`, `StageSample`, `MetricsReport` renderer, trailing-second
  throughput). The Linux client uses the shared auth, stream-settings and
  overlay-render pieces while retaining its Wayland/Vulkan/RDMA adapters; the
  Android adapter uses the shared TCP session and metrics renderer. All three
  clients show the same panel: resolution/codec, FPS, bandwidth, Capture,
  Encoder, Network, Decode, Presentation, and End-to-end (median + p95).
- `crates/client-android` is a Rust `cdylib` with JNI entry points and NDK
  adapters: `AMediaCodec` H.264 decode straight to an `ANativeWindow`
  (`SurfaceView`), AAudio low-latency PCM playback, Android input/gamepad
  mapping, and Android logging. It is built for `aarch64-linux-android`
  (primary) and `x86_64-linux-android` (emulator) with the NDK clang linker
  configured by Gradle.
- `android/` is a thin Kotlin/Views application using Material 3 components
  (Material Components for Android; `minSdk 26`, sensor orientation on the
  setup screen, forced landscape only while connecting/streaming,
  phone/tablet/TV launcher). The setup screen is a centered, scrollable
  Material card column with outlined text fields, exposed dropdowns, bitrate
  slider, audio switch, inline descriptions, validation errors, connection
  progress status, edge-to-edge system-bar/IME inset handling, and a Material
  pairing PIN dialog. The Connection card leads with Connect (disabled until a
  server address is entered, focused on launch when a saved server is
  available, port defaulting to 4791), followed by the App card and then the
  Stream card. It provides server host/port, pairing PIN dialog,
  resolution/FPS/bitrate/frame-pacing/video scaling settings (stretch to fill,
  keep aspect ratio fit, or native 1:1 centered), desktop/app selection via
  `--apps` (`--list-apps` handshake), a persisted Show metrics overlay switch,
  touch/mouse/keyboard/gamepad forwarding, metrics and disconnect. The
  connected stream view stays full-screen immersive with black letterbox bars,
  an optional rounded metrics overlay, and no on-stream controls; returning to
  setup covers the last decoded frame with an opaque black background.
  Backgrounding (Home/Recents/app switch/transient pause) pauses the session
  with the same explicit control mechanism as the web client: the client
  sends `Message::Pause(true)`, stops the decoder and AAudio output, releases
  the surface without killing the TCP session, and returns in-flight frame
  credits immediately (client-core `PauseState` is shared without credit
  parking). The server sender loop checks `ServerLink::is_paused()` and stops
  sending video; the per-session audio sender also discards its mailbox while
  paused, while the control reader still handles credits/pings/hangups. On
  resume the client sends `Message::Pause(false)`, rebinds the surface,
  recreates the decoder from the next IDR (all-intra frames carry SPS/PPS),
  and resets metrics baselines. Screen off (`ACTION_SCREEN_OFF` plus an
  interactive check in `onStop`), Back/predictive back, activity destruction,
  and server/connection/decoder failures kill the session and tear down its
  workers.
- H.264 all-intra is the only codec for v1; the client requests codec id 3 and
  rejects any other server choice. Raw/lossless/PyroWave are not requested.
  The server picks an H.264 level from the negotiated resolution/FPS and the
  H.264 bitrate target drives the encoder QP closed loop. The encoder's SPS
  signals `bitstream_restriction_flag` with `max_num_reorder_frames=0` and
  `max_dec_frame_buffering=1` so hardware decoders do not assume a large
  reorder delay for the all-intra stream; the Android decoder also requests
  low-latency mode on API 30+ (with the Exynos vendor switch as fallback).
- No multi-touch, clipboard, or IME text events in v1. Touch is a single
  absolute pointer; physical keyboards and gamepads use the shared keymap and
  gamepad code space. Android has no RDMA path; it always negotiates TCP.

## 8. Input injection (server, `crates/capture/src/input.rs`)

An `InputSink` consumes `InputEvent`s, paired with the source:

- **`qemu-dbus`**: injects into the guest console (keyboard/mouse/rel) via the
  qemu-display D-Bus proxy.
- **`uinput`** (host compositor): creates a virtual **keyboard**, an **ABS
  pointer** (`INPUT_PROP_POINTER` + `ABS_X/Y` over inputtino's fixed
  0..19200/0..12000 ranges; client pixels scaled against the current captured
  size, so a resolution change needs no device recreation), a **REL pointer**
  for grab-mode deltas, and **gamepads** that impersonate a real Xbox One pad
  (xpad identity, 11-button set, FF/rumble handshake). Buttons go to whichever
  pointer device saw the last motion.

## 9. Display-mode control (`crates/server/src/display.rs`)

The client can request a server output-mode change before the session starts
(`--native` = the client's own `wl_output` mode, or `--set-mode WxH[@R]`). The
request is applied **between `Hello` and `Meta`** — no reconnect and no
mid-session resize — so the scanout and the session's slots come up at the
requested geometry.

Backends shell out to the compositor's CLI:

| `--display-control` | Compositor | List | Set |
| --- | --- | --- | --- |
| `hyprctl` | Hyprland | `hyprctl -j monitors` | Legacy: `hyprctl keyword monitor <name>,<WxH@R>,auto,<scale>`; Hyprland 0.55+ Lua config: `hyprctl eval 'hl.monitor({ output = ..., mode = ..., position = "auto", scale = ... })'` |
| `kscreen` | KDE/KWin | `kscreen-doctor -o` | `kscreen-doctor output.<name>.mode.<WxH@R>` |

On Hyprland 0.55+ with the Lua config manager, `hyprctl keyword monitor` is
refused (`keyword can't work with non-legacy parsers. Use eval.`) and may still
exit 0. The backend inspects the reply and falls back to `hyprctl eval` with
`hl.monitor(...)`.

`auto` detects Hyprland from `HYPRLAND_INSTANCE_SIGNATURE` (or by scanning
`$XDG_RUNTIME_DIR/hypr/<sig>/.socket.sock`, setting the variable if absent) and
KDE from `XDG_CURRENT_DESKTOP`. The requested size maps to the **nearest
advertised mode** (exact W×H, else smallest pixel-count difference, tie-broken
by refresh); if nothing suitable is advertised — or there is no backend — the
reply is an error and the session runs at the current resolution.

### Output selection (multiple outputs)

When the compositor has several outputs, one selection drives the mode request:

- `--display-output NAME` forces a **DRM connector name** (`DP-1`, `HDMI-A-1`,
  `eDP-1` — the same string sysfs and the compositors use) for the mode request.
  Capture picks the first bound, non-cursor plane (§4.1) regardless of the
  connector, so with several active outputs make sure only the intended one is
  scanning out.
- With no `--display-output`, the default is the compositor's **primary**
  output: Hyprland's focused monitor, or KScreen's priority-1 output. With no
  compositor backend, capture falls back to the first active CRTC (there is no
  "primary" in KMS).

Hotplug/reconfiguration is not re-resolved mid-session yet — the target is
resolved once at startup.

Because the compositor commits the KMS modeset asynchronously, the server
re-probes the DRM scanout in a bounded wait until it matches the reply before
sizing the session (otherwise every frame overflows the old slots). The mode in
effect before the change is restored on disconnect and on
`SIGINT`/`SIGTERM`/`SIGQUIT` (`crates/server/src/signals.rs`).

## 10. Audio (`crates/audio`)

The server captures a PipeWire/Pulse monitor source (default
`@DEFAULT_MONITOR@`) and streams f32le PCM to the client over `TAG_AUDIO`; the
client plays it to the default sink with a configurable buffer depth
(`--audio-buffer-ms`). Running as root uses a setuid helper; the setcap-as-user
server captures in-process (it needs `XDG_RUNTIME_DIR` + `WAYLAND_DISPLAY`).
Under `--metrics` the playout thread also records each packet's end-to-end age
(against the ping/pong clock offset) in `audio::stats`, split into the wire
(`xfer`) and the client's pre-sink backlog (`ring`), which the overlay folds
into an audio e2e and an A/V offset; it is inert without `--metrics`. The
playout ring is the jitter buffer: its target adapts to the measured arrival
jitter (capped at 20 ms), trimming a standing backlog left by a startup burst
or a stall so it does not become a permanent A/V offset. `--audio-align-ms`
adds an optional audio-only delay for manual A/V alignment (default 0), and
`--audio-target-clamp-ms` overrides the 20 ms jitter-target cap.

## 11. Authentication (`crates/auth`)

Auth is required **for native sessions**. Each end has a long-term **X25519
static key** (server `host.key`, client `id.key`); the server keeps an
`authorized_clients` list and the client a `known_servers` pin list (both
`name key` text files; the 64-hex key is the final whitespace-separated token,
so display names such as `Google Pixel 8 Pro` may contain spaces).

The browser endpoint has a separate standalone pairing on the same server:
a browser gets a one-time 6-digit PIN printed in the log, verifies it over
HTTPS (or localhost), and receives a random HttpOnly cookie token; only its
SHA-256 hash is stored in `authorized_browsers`. This shares the PIN generator
with native pairing but deliberately uses TLS + online verification rather
than duplicating the SPAKE2/Noise handshake in JavaScript. All web pages,
`/apps`, and `/ws` require the standalone cookie unless a one-time Mandala
launch session is being redeemed. The controller credential is separate from
browser tokens and native client keys, and is enabled only by `--web-control`.

A preamble runs on the control connection *before* `Hello`: one method byte,
then either a Noise `IK` handshake (an already-paired client, whose static key
the server checks) or a one-time **PIN pairing** — a SPAKE2 exchange keyed by a
PIN the server prints, which authenticates the PIN without exposing it to an
offline dictionary attack, and MAC-binds the two static public keys. Pairing is
followed by the same Noise handshake on the same socket.

The handshake yields an authenticated, encrypted channel; the server generates a
32-byte **session secret** and sends it inside it. The video/input/audio sockets
then prove possession of that secret by **challenge-response**
(`HMAC(secret, tag ‖ nonce)`), so the secret never travels and a proof can't be
replayed onto another socket. All four TCP streams are then **AES-256-GCM
encrypted** with per-connection, per-direction keys derived from the secret (so
a reader thread and a writer can share a socket without shared mutable state);
RDMA video stays plaintext, and `--no-encrypt` disables it.

## 12. Design decisions and limits

- **Zero copy is preferred on RDMA**: lossless registers the device-local coded
  `VkBuffer` and raw registers a linear top-first XRGB scanout dma-buf with
  `ibv_reg_dmabuf_mr`; the NIC reads GPU/scanout memory directly. On export or
  registration failure the server falls back per session/buffer to the host
  Vulkan staging buffer (`ibv_reg_mr`), one GPU→host transfer per frame. Lossy
  packetizes on the CPU into the host staging slot, so it remains on the host-MR
  path (see §5.3).
- **TCP has no extra copy**: the same Vulkan host staging buffer is the TCP send
  buffer, and AES-256-GCM seals it in place (16-byte tailroom), so the ciphertext
  is written straight to the socket.
- **One session at a time**, single output, single console. The accept path is
  single-threaded, so a per-session bring-up (including the mode-settle wait)
  briefly delays a second client.
- **Resolution changes only at connect**; a mid-session change still needs a
  reconnect.
- **Input injection needs privileges**: `uinput` needs `/dev/uinput`
  (root or the `input` group); `uinput` also creates real kernel devices.
- **The Vulkan presenter does not import dmabufs**: raw and lossless frames
  enter through host-visible Vulkan buffers/images; lossy uses PyroWave's
  client-side Vulkan planes. This avoids the KWin 6.7.5 + NVIDIA foreign
  system-dmabuf import failure and the legacy GL path entirely.
- **Client receive slots are host memory**; the GBM/dma-buf MR probes are in
  [`DEBUG.md`](DEBUG.md#5-client-zero-copy-c0-findings).
- **Web mode is a separate, PIN-paired consumer**: H.264 all-intra over
  plain WebSocket/WebCodecs with credit-window pacing, no lossless/PyroWave or
  display-mode request, and optional app launch via `/?app=NAME` when `--apps`
  is set.
  Standalone browsers pair with a one-time PIN and an HttpOnly cookie stored
  as a token hash; the built-in listener remains plain HTTP without TLS. It is
  exclusive with native sessions through the shared media lease. WebCodecs
  requires a secure context; use localhost, a browser insecure-origin exception,
  or an HTTPS proxy. Chrome/Chromium is the recommended browser (see
  [`DEBUG.md`](DEBUG.md#3-performance)).
- **Sunshine apps are server-defined and session-bound**: only `name`/`id`,
  command, and cwd are used; the app process group dies with the session (and
  its exit closes the stream). App stdout/stderr stays on the server. Native
  sessions and `/?app=NAME` browser sessions both use the catalog.

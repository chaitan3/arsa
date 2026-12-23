# arsa — Debugging & Performance

Measurements, the capture-sync/handover investigation, and troubleshooting.
For design and architecture see [`ARCHITECTURE.md`](ARCHITECTURE.md).

## 1. Metrics model

### Unified user-facing panel

Native (`--metrics` overlay), web (Show metrics overlay option / `Ctrl+Alt+M`), and Android
(Show metrics overlay switch, default on) render the same seven-line summary:

```
1920x1080 H.264  60.0 fps  12.4 Mbps
Capture        1.8 ms
Encoder        3.2 ms
Network        2.4 ms
Decode         4.1 ms
Presentation   5.3 ms
End-to-end    16.8 ms  p95 24.0 ms
```

The header shows the negotiated resolution/codec plus received FPS and coded
bandwidth over a trailing one-second window. Stage rows are medians over the
last 64 frames; End-to-end also shows its p95. For each frame the five stages
sum to End-to-end:

- **Capture** — server capture queue/import until ready to encode.
- **Encoder** — server H.264/encoder work until the coded access unit is ready.
- **Network** — server send/transport overhead plus wire transit (for TCP and
  web, the ping/pong min-RTT one-way estimate).
- **Decode** — client receive until decoded output is ready.
- **Presentation** — decoded output until presented/on-screen (native uses
  `upload`/`present`/`display`; web measures to the next animation frame;
  Android uses MediaCodec's API-33 frame-rendered callback when available).

The native `--metrics` 5 s `[metrics]` stderr dump still contains the full
detailed breakdown below (including audio e2e and A/V offset); the web and
Android panels intentionally show only the shared summary.

### Native detailed model

Every stage is a difference of stamps taken on **one host**, so no number
depends on the two clocks agreeing. The absolute unix stamps travel on the wire
(`Stamp`) only so the client can choose which pairs to subtract; `Ping`/`Pong`
give a min-RTT one-way estimate for the TCP case.

Server stamps (`crates/proto`, `FrameStamp`):

| stamp | meaning |
| --- | --- |
| `t0` | capture event latched (QEMU D-Bus arrival / DRM scanout poll) |
| `t0d` | the sender picked the frame up (pacing + event-queue wait done) |
| `t0p` | the scanout dmabuf import / materializer prepare finished |
| `t1s` | a staging slot was available (after any credit wait) |
| `t1` | the capture → staging-slot work finished (slot holds payload) |
| `t2` | RDMA WRITE posted |
| `t2c` | send CQ reported the WRITE fully written on the client |

Client stamps: `t3` = frame received (drain), `t4` = Vulkan decode/upload and
render submission started, `t5` = `vkQueuePresentKHR` returned, `tp` =
compositor on-screen time (`wp_presentation`).

Derived stages:

```
queue    = t0d - t0    capture queue / pacing
prepare  = t0p - t0d   scanout import / materializer prepare
slot     = t1s - t0p   staging-slot credit wait
material = t1  - t1s   blit + readback + fence (codec-dependent)
post     = t2  - t1    WQE build + post
transfer = t2c - t2    RDMA WRITE as the sender saw it (one-sided)
upload   = t4  - t3    upload call
present  = t5  - t4    draw + swap submission
display  = tp  - t5    compositor queue + scanout (0 = feedback pending)

e2e = (t2c - t0) + (client_end - t3) + net
    = queue+slot+material+post+transfer+net + upload+present+display
```

`net` is 0 for RDMA (its `transfer` already covers the wire); for TCP it is the
ping/pong min-RTT one-way estimate. Without `wp_presentation` the `display`
stage reads `n/a` and the end-to-end figure is a lower bound. `e2e` above a
threshold prints a `[metrics-spike]` line.

The `material` span is codec-dependent and labelled by `MatKind`
(`Raw`/`Lossless`/`Lossy`/`H264`/`H265`/`Av1`); every codec has a different
set of stages inside it, so reporting them under one fixed label was
misleading. The Vulkan Video all-intra codecs report one `encode` stage
(scanout conversion when used + hardware encode/copy-out). Encoded sessions use
the shared backend; their per-frame `MatTimes` and capture-to-capture interval
travel with the packet so the detailed dump and frame pacing stay accurate for
H.264, H.265, and AV1 as well as the legacy raw/lossless/PyroWave paths. The
shared encoded producer hands the encoder's own packet buffer to the
`EncodedVideo` record directly, avoiding the intermediate `self.out` copy;
only the native transport's final slot/TCP write copies the packet.

### Audio (`--audio`, the default)

Audio is the one stage that cannot be assembled from same-host spans: the
playout thread ages each packet against the server's stamp using the ping/pong
clock offset, so its figure carries that estimate's ±rtt/2 error — good for
spotting a systematic A/V offset, not for sub-millisecond claims.
`host_unix_us` is stamped when the server's capture read returned (the audio
analogue of the video's `t0`); the server's capture → packetize latency is the
one sliver not carried on the wire.

```
transport = recv_client - (host_unix_us - clock_offset)   (the wire)
ring      = write_client - recv_client                    (pre-sink backlog)
audio e2e = transport + ring + sink_latency
av        = audio e2e - video e2e        (positive = audio lags the video)
```

`transport` carries the ping/pong offset error; `ring` is measured on the
client clock only, so it is offset-independent — the honest pre-sink backlog.
They render in the overlay under `audio` (e2e p50/p95), `xfer` + `ring` + `jit` +
`sink`, and `av` (A/V offset, `align`, drops and convergence trims), and in the
5 s `[metrics]` dump. The whole measurement is inert unless `--metrics` is on:
the playout thread takes an `Option<Arc<AudioStats>>` and does no per-packet
work when it is `None`.

Independently of `--metrics`, the playout ring is the client's jitter buffer:
its depth adapts to the measured arrival jitter (`recv_client - host_unix`
peak-to-peak over a ~2.6 s window, `playback::Ring::observe`), clamped to
10–20 ms, and a transient that leaves a standing backlog is trimmed back to it.
`--audio-align-ms` adds a manual, audio-only delay on top for A/V alignment
(default 0) and `--audio-target-clamp-ms` overrides the 20 ms cap; the overlay
shows the adaptive target as `jit` and the delay as `align`.

### Browser metrics (`--web`)

The browser renders the same unified panel (`crates/server/src/web.rs` mirrors
the shared formatter; a cross-language golden test runs the JS formatter
against the shared Rust renderer when Node is available). Server `EncodedVideo`
timing supplies per-frame `capture_us` (capture event → prepared) and
`encode_us` (prepared → coded AU ready) in the binary frame header (bytes
9..17); `seq` follows at bytes 17..25 and is used for credit pacing. The
browser measures:

- **Decode** = frame arrival in the WebSocket handler until the WebCodecs
  output callback (includes decoder queueing; the `drawImage` is immediate);
- **Presentation** = output callback until the next `requestAnimationFrame`
  paints the canvas;
- **Network** = minimum WebSocket ping/pong RTT / 2 (JSON `{t:"ping",c}` →
  `{type:"pong",c}`, pings every 2 s);
- **FPS/bandwidth** = trailing one-second received video frames/coded bytes.

Stage medians use the last 64 frames and End-to-end adds p95. The server
capture/encode values are exact same-host durations; the Network figure carries
the usual ±RTT/2 estimate error. Video frames are paced by the shared credit
window: the browser sends `{t:"credit",seq}` after drawing (or superseding) a
frame, and keeps one frame in WebCodecs plus one latest queued frame. The server
logs `[web] pacing ...` like the native pacing diagnostics.

### Android pacing/consumption

Android uses the same server `ServerLink` credit window as native via the
portable `client-core` TCP session. The client side now mirrors native's
consumption model: the video queue keeps the newest frame (dropping/crediting
stale all-intra frames before decode), and the frame's credit is returned when
MediaCodec accepts/consumes the input (or drops it). It is intentionally not
held until the frame-rendered callback: on Exynos the hardware decoder has a
3-frame output pipeline (~50 ms at 60 Hz), and including that in the server
turnaround would require more than the 5 available in-flight slots and throttle
the stream. The decode loop polls MediaCodec output every 4 ms while waiting
for the next input frame, so output buffers that become ready between frame
arrivals are drained promptly instead of waiting for the next frame. The
decoder is selected by name from the Java `MediaCodecList` probe (preferring
hardware codecs advertising `FEATURE_LowLatency`) and configured with the
Moonlight-style low-latency option/fallback chain. The default pacing is
Balanced (Adaptive window), matching native's default Auto; the `pacing_v2`
preference defaults to Balanced so existing installs migrate off the old key.
When Android backgrounds a stream (Home/Recents/app switch/transient pause),
client-core's `PauseState` stops audio reads and discards incoming video while
parking their frame credits instead of returning them. The server's
flow-control window fills and its capture/encode loop stalls at
`wait_for_window()` until resume releases the parked credits; the decoder is
recreated from the next IDR on the rebound surface and metrics baselines reset.
Screen off, Back/predictive back, activity destruction, and
server/connection/decoder failures kill the session instead of pausing it.

## 2. Overlays, logs, and diagnostics

Both native binaries log through `log` + `env_logger`. Every line carries a UTC
millisecond timestamp: `[YYYY-MM-DDTHH:MM:SS.mmmZ] [LEVEL] message` (the
`[tag]` prefix is kept inside the message), so server and client logs can be
correlated directly. By default they print the user-facing lines — init,
connection/disconnect, and feature-disabling failures (`info`/`warn`).
`-v`/`--verbose` adds per-frame/per-event/setup/timing detail (`debug`). It also
logs startup phases: `[media] first scanout event ...`, `[media] ... configured
... in N ms`, encoder sub-phases (`context`/`encoder`/`scanout converter`),
`[media] first encoded frame after ... ms` and the matching server/client
first-frame-presented timings. The `RUST_LOG` environment variable overrides
either default, e.g. `RUST_LOG=rdma_display_capture=debug`.

- **`--metrics`** (client): unified friendly latency overlay (resolution/codec,
  FPS, bandwidth, Capture/Encoder/Network/Decode/Presentation/End-to-end) plus
  clock-sync pings; the 5 s `[metrics]` stderr dump keeps the detailed stage
  breakdown and audio e2e/A-V offset.
- **Browser overlay** (`--web`): the same unified panel, enabled with the
  initial config screen's Show metrics overlay switch or `Ctrl+Alt+M`. See the
  Browser metrics subsection above.
- **`--idle-metrics N`** (server): log RSS/CPU/threads every N seconds.
- **`--input-test`** (server): synthesize a test input sequence.
- Lossy decode planes are sampled directly on the client Vulkan device; the old dma-buf import diagnostics and CPU fallback switch no longer apply.
- Capture-sync logs (`[capture-drm] …`) report when the fence watch is
  unavailable and the mode falls back to `settle`.
- Web logs use `[web]`: HTTP requests, first H.264 config/description bytes,
  reconfigs, malformed input, and connection-end errors. The browser-side
  equivalents are the status toast and the Metrics panel.
- Shared backend/app lifecycle uses `[media]` (`acquired`/`release`) and
  `[app]` (`launched`, `exited`, termination/list failures). Those lines are the
  quickest way to see which consumer owns the display or why a Sunshine app
  request was rejected.

## 3. Performance

### Raw client: direct host sampling vs copy-to-image

`cargo run --release -p rdma-display-client --bin raw_host_bench` compares two
4K offscreen compute paths on the client GPU with timestamp queries:

- **direct**: read the imported host-visible receive `VkBuffer` in the shader.
- **copy**: copy the slot to a VRAM image, then sample that image.

On the test NVIDIA GPU (30 timed runs, 5 warmups, 3840×2160, same output image):

| path | min | median | mean |
| --- | ---: | ---: | ---: |
| direct host-buffer read | 4.971 ms | 4.977 ms | 4.977 ms |
| copy → VRAM image → sample | 5.079 ms | 5.087 ms | 5.089 ms |

Direct host sampling was only about **2% faster** in this isolated compute
test (0.11 ms/frame at 4K). The production raw pipeline still copies into the
sampled image because that path also supports letterbox/scaling and the metrics
overlay; switching the final raw shader to read the host buffer directly would
save the copy but make filtering and future direct-scanout work harder. The
benchmark is intentionally compute-only and does not include compositor
presentation.

### Browser decode: Chrome vs Firefox

The web client’s decode time is sensitive to the browser’s H.264/WebCodecs
implementation, not just the server. On the current test setup, with the same
server, stream, and machine:

| browser | observed rate | web decode time | input feel |
| --- | ---: | ---: | --- |
| Chrome/Chromium | 50–60 fps | 15–20 ms | smooth |
| Firefox | lower | 30–40 ms | noticeably choppier |
| Firefox + OffscreenCanvas worker | — | 60–120 ms | worse; reverted |

Chrome is likely using its hardware H.264/VA-API path efficiently. Firefox
appears to use a slower WebCodecs path (software H.264 or a costly readback).
The worker experiment moved decode + `drawImage` to a dedicated worker with an
`OffscreenCanvas`, but Firefox’s worker/OffscreenCanvas compositing path made
decode latency much worse, so it was reverted. A worker-only decode with
`VideoFrame` transfer back to the main canvas remains an untested future
experiment; it still depends on Firefox’s decoder backend and may not beat
Chrome.

Consequences for debugging:

- Treat the native 5–15 ms Vulkan figure and the web 15–20 ms figure as
  different measurements (web includes decoder queue + canvas draw).
- If Firefox is slow, compare with Chrome before blaming the server/network.
- On Firefox, check `about:support` H.264 hardware-decoding status and CPU use
  during the stream. Firefox may still use software decoding even when the
  system FFmpeg advertises VA-API.
- The server credit window plus the browser's one-in-flight + one-latest-queued
  design caps the client-side video queue; a rising Decode or Presentation time
  means the browser decoder cannot keep up (or the tab is starved).

## 4. Capture sync / handover investigation

KMS capture polls the plane's `fb_id` every 1 ms and emits only when it changes.
There is no producer fence on the scanout dma-buf, so the read timing is the
only lever; the default (`auto`) reads on the compositor's per-frame completion
fence when it is available and falls back to `settle:2ms`. A `vblank`-synced
read would avoid the wait entirely but is dead on this stack:
`CRTC_GET_SEQUENCE` returns `Ok` with a frozen counter (`1`, `ns 0`).

Kernel surface on the test host (6.12.74, driver 610.57.04): the `dma_fence_*`
and `drm_vblank_event*` tracepoints exist, and generic DRM functions are
visible — but **NVIDIA's flip entry points are `notrace`** and cannot be probed.
Observation must go through the generic DRM functions NVIDIA calls into.

### Phase 1 — does a vblank/flip event fire?

532 atomic commits over ~20 s of motion:

| counter | value |
| --- | --- |
| `drm_mode_atomic_ioctl` | 532 |
| `drm_atomic_set_fb_for_plane` | 532 (exactly one per commit) |
| `drm_vblank_event{,_queued,_delivered}` | 0 |
| `drm_crtc_arm_vblank_event` / `send_vblank_event` | 0 |
| `drm_send_event` / `_locked` | 0 |
| `drm_syncobj_timeline_wait_ioctl` | 59 |
| `drm_syncobj_wait_ioctl` | 0 |

**Verdict:** the flip-event hypothesis is falsified — the compositor arms no
page-flip event and delivers none to userspace. But the handover *is* precisely
observable: `drm_atomic_set_fb_for_plane` fires once per commit with the fb id.
Explicit sync is confirmed (`so_tl_wait > 0`, `so_wait == 0`): the compositor
syncs via `drm_syncobj` timeline points, not the dma-buf reservation.

### Phase 2 — is the frame complete at handover?

401 handovers over ~40 s:

| observation | value |
| --- | --- |
| atomic ioctl duration | 401/401 in [0,1) ms (non-blocking) |
| handover cadence | 391/401 in 16–32 ms |
| `@signaled[6]` | 401 = handover count (a per-frame fence) |
| `@signaled[433]` | 1598 (~4/frame) |
| `@tl_wait` | 7, all 2–8 µs |

The compositor hands the fb to KMS **before its GPU work is complete**;
context 6 signals ~6–11 ms later. Context 6 is the safe-read clock, and it is
**not** on the scanout dma-buf's reservation (not reachable via
`EXPORT_SYNC_FILE`).

### Phase 3 — settle-time distribution

`signal6 - handover`: p50 ≈ **0.75 ms**, mean ≈ **1.3 ms**, p90 ~1–2 ms, p99
**~8–16 ms**. A 10x heavier workload did not move the median.

### Phase 4 — whose fence is context 6?

Kernel stacks show it is NVIDIA's **semsurf (semaphore-surface) fence**:
created per frame by the compositor through the private
`nv_drm_semsurf_fence_create_ioctl`, signalled from NVIDIA's semaphore-surface
completion callback. It is a GPU-completion signal, owned by the compositor's
process/fd, and **not reachable from our capture**. `emit=0` for both contexts
is a red herring — NVIDIA's fence ops do not call `dma_fence_emit`.

### Decision and implementation

There is no userspace wait for completion on this stack. Options:

| option | latency | tearing | deps |
| --- | --- | --- | --- |
| `settle:2ms` (the `auto` fallback) | ~2 ms | when render outlasts settle | none |
| eBPF-triggered read on the semsurf signal | ~1 ms | none | eBPF + root |
| `ext-image-copy-capture` (screencopy) | ~1 compositor frame | none | Wayland capture |

Two modes implement this; `auto` (the default) is `fence` with a `settle:2ms`
fallback:

- **`--capture-sync settle[:ms]`** (default 2 ms): read the current fb `ms`
  after its commit was observed, with a bounded delay queue. No dependencies;
  tearing is possible whenever a frame's render outlasts the window.
- **`--capture-sync fence`** (alias `bpf`): read the current fb when the
  compositor's per-frame completion fence signals, via the
  `dma_fence:dma_fence_signaled` tracepoint through tracefs (no libbpf). It
  calibrates the completion context by matching `dma_fence_init` counts against
  the atomic-commit count, in a background thread that retries until the screen
  is active (an idle desktop has no commits), settling meanwhile. Root is
  required; a tracefs mount failure falls back to `settle:2ms`.

Benchmark with the client overlay (`queue prep slot mat`) over `settle:2`,
`settle:4`, and `fence`.

## 5. Client zero-copy (C0) findings

The client-side question was whether `ibv_reg_dmabuf_mr` accepts a client-
allocated GPU dmabuf (the server's failure was on *foreign* nvidia-drm
exports). On the test client (RTX-class NVIDIA, open module 615.71, KWin
6.7.5):

- Diagnostics: open kernel module ✓, BAR1 = 16 GB ✓, IOMMU translated, GPU and
  NIC on the same host bridge.
- **GBM route**: `gbm_bo_create_with_modifiers([LINEAR])` returns a genuinely
  linear XB24 bo (modifier 0, stride 7680) — the legacy `gbm_bo_create(USE_LINEAR)`
  silently returned block-linear, caught by an assert. But `ibv_reg_dmabuf_mr`
  → **ENOMEM**: the exporter is nvidia-drm's *static* PRIME path, which refuses
  peer-DMA mappings for VRAM. Buffer ownership did not matter; exporter flavour
  did.
- **CUDA route** (`cuMemGetHandleForAddressRange`): `DMA_BUF_SUPPORTED=1`
  advertised, but the export call returned `CUDA_ERROR_NOT_SUPPORTED` — refused
  by RM at export, product-gated on GeForce-class GPUs. (The CUDA slot backend
  has since been removed; the client always uses host slots.)
- **dma-heap route** (`/dev/dma_heap/system`): system RAM that is a dma-buf from
  birth — the NIC registers it as plain host DMA (no GDR gate), and the same fd
  was cross-API importable. This is the route that kept the zero-copy structure
  while abandoning VRAM landing; in the end the production path is simply
  pinned host slots.

**Retrying the GBM→MR route (client and server directions).** `cargo test -p
rdma-display-rdma --test gbm_dmabuf_mr -- --ignored --nocapture` allocates a
linear XR24 GBM bo on a DRM render node, exports it as a dma-buf, and registers
it with `ibv_reg_dmabuf_mr`. Two tests use it: one self-loopback RDMA-WRITEs
into the buffer and verifies it through a CPU mapping (the client receive
direction); the other seeds it with an RDMA WRITE and RDMA-READs it back (the
server staging slot's send direction). It prints `skip:` when libgbm, a DRM
node, an RDMA device or a routable GID is missing. `ARSA_DRM_NODE` /
`ARSA_IB_DEVICE` pick a specific node/device — on a multi-GPU client point
`ARSA_DRM_NODE` at the NVIDIA render node.

**Server scanout registration.** `sudo -E cargo test -p rdma-display-server
--test scanout_dmabuf_mr -- --ignored --nocapture` spawns the real KMS source,
waits for a dmabuf scanout, prints its fourcc/modifier/stride and tries
`ibv_reg_dmabuf_mr` on the foreign export. This is the original `ENOMEM`
experiment; a tiled modifier also means a direct raw send needs a
modifier-aware client. Needs `CAP_SYS_ADMIN` and an active display.

**2026-11 rerun** (RTX 2080 Ti, NVIDIA 620.73.04, `rocep4s0`): the linear GBM bo
registers and the NIC can both write into it and read it back. The live
3840×2160 XR24 scanout (modifier `0x0300000000606014`, NVIDIA 16Bx2) also
registers, so the old source-registration `ENOMEM` no longer reproduces. It is
tiled, so a direct raw send still needs a modifier-aware client. The first GL
memory-object attempt used a dma-heap fd and returned `GL_INVALID_OPERATION`
(0x0505); the probe now prefers a GBM source.

**PCIe ordering note.** With a GPU-BAR destination, the CQE (a posted write to
host RAM) can land before the last frame bytes (posted writes to the BAR) —
PCIe does not order posted writes across destinations. The mitigation is a
sentinel: split the frame into a payload WRITE (no immediate) and an 8-byte
trailer at `slot_end - 8` *with* the immediate, so a visible sentinel implies
the payload is in the buffer. With host-RAM destinations, payload and CQE go to
the same destination and are ordered, so no sentinel is needed.

## 6. Presentation latency

`display = tp − t5` (compositor on-screen time − swap return) dominates the
client span and is the compositor's queue-to-scanout, not our work. At a fixed
refresh it is quantized to vblanks and inflated by the compositor's render loop
and triple buffering: expect ~1–2 frames (8–16 ms at 120 Hz). To reduce it:

- Mark the surface **fully opaque** (`wl_surface.set_opaque_region`, updated on
  every size change) and run **`--fullscreen`** — that makes the Vulkan WSI
  buffer eligible for direct scanout, which removes the compositing stage.
- **VRR** removes the fixed-vblank quantization (the compositor flips on
  demand); without it, `display` is bounded by the compositor's scheduling, not
  by our pipeline.
- On KDE/KWin, `KWIN_DRM_DISABLE_TRIPLE_BUFFERING=1` removes the 2-frame
  allowance; `KWIN_USE_OVERLAYS=0` / `KWIN_DRM_USE_COLOR_PIPELINE=0` help rule
  out plane/color-pipeline interaction when VRR will not engage.

## 7. Troubleshooting

**Server capture fails / "drm capture needs root".** KMS capture needs
`CAP_SYS_ADMIN` and an active scanout. Re-run `install.sh` after every rebuild
(file capabilities live on the inode). Confirm with `getcap
target/release/arsa-server`.

**Video freezes or goes black when a fullscreen app/game starts (audio keeps
playing).** Under **direct scanout** the compositor points the plane at the
client's own buffer, which on this driver is not readable through the scanout
path, so the captured frame is blank. Disable direct scanout in the compositor
(e.g. Hyprland) or keep the client composited. Separately, the compositor can
replace/destroy its scanout buffers, so the fb the capture loop is reading stops
existing (`GETFB2 … ENOENT`); after a few consecutive failures the loop re-picks
the plane and logs `GETFB2 failed Nx in a row … re-picking the plane`.

**H.264/H.265 decode to grey/green/noise on Intel (ANV) while mpv plays it.**
The shared cause is the bitstream format handed to the driver. The decoders
now feed only VCL slice NAL units, each with a three-byte Annex-B start code
(SPS/PPS travel in the video session parameters); Intel assumes a three-byte
start code at every slice offset, so a four-byte prefix or parameter sets ahead
of the slice shifts its slice-header parse. For H.264 the PPS parser also
consumed the fields in the wrong order (it skipped `num_slice_groups_minus1`),
which shifted every later field and produced bogus QP/deblocking flags when the
server PPS was applied. Both are fixed in `crates/vkvideo/src/h264.rs` and
`h265.rs`; a decoded NV12 frame should now match
`ffmpeg -i stream -pix_fmt nv12` to the byte. The Intel chroma symptoms that
prompted the earlier per-frame UV transfer-buffer workaround were a consequence
of these decode bugs, so the client copies plane 1 directly again and the extra
host-visible buffer/copy is gone.

**Audio / resolution control / `--gpu-power` do nothing under `sudo`.** The
server needs the session environment (`XDG_RUNTIME_DIR`, `WAYLAND_DISPLAY`).
Use `sudo -E`, or run the setcap binary directly as your user. Audio uses a
setuid helper only when running as root.

**`--native`/`--set-mode` reports failure.** `--display-control auto` only
detects **Hyprland** (`HYPRLAND_INSTANCE_SIGNATURE`, or an inferred instance
under `$XDG_RUNTIME_DIR/hypr/`) or **KDE** (`XDG_CURRENT_DESKTOP` containing
`KDE`). Force it with `--display-control hyprctl|kscreen`; the tool still needs
the session env to reach the compositor. Also confirm the requested size is an
advertised mode (the server picks the nearest). On Hyprland 0.55+ with the Lua
config manager the legacy `hyprctl keyword monitor` command is refused; the
server detects that and retries with `hyprctl eval 'hl.monitor({...})'`.

**Session sized wrong / "scanout exceeds negotiated slot".** The compositor
commits a mode change asynchronously; the server waits (bounded) for the DRM
scanout to match the requested mode before sizing. If the mode did not change
it reports that mismatch in `ModeReply` and logs `scanout still ...; sizing
from it`, then sizes the session from the actual scanout.

**`fence` sync fell back to `settle`.** `fence` mounts tracefs itself (needs
`CAP_SYS_ADMIN`) and writes it (`CAP_DAC_OVERRIDE`, or pre-mount tracefs with
`uid=<you>`) on a tracefs-capable kernel, and only engages once its calibration
sees an actively flipping screen. Until then (and if tracefs is unavailable) it
falls back to `settle:2ms` and says so.

**Client has no window / `wayland connect` error.** The client needs
`WAYLAND_DISPLAY` + `XDG_RUNTIME_DIR` (e.g. under `sudo -E`).

**Input not reaching the server.** `uinput` needs `/dev/uinput` (root or the
`input` group). Gamepad capture needs read+write on `/dev/input/event*`.
If `keyboard-shortcuts-inhibit` is missing, the grab is mouse-only.

**`lossy` fails to `dlopen`.** `libpyrowave-shared.so` must sit next to the
binaries and be built against the lab's glibc
(`scripts/build-pyrowave-docker.sh`); a newer host bakes in symbol versions the
lab lacks.

**RDMA not used.** `--transport auto` needs a routable GID on port 1 on both
ends (`[rdma] no routable GID`). Check `RLIMIT_MEMLOCK` covers the pinned pages
and that the QP uses `PERMISSIVE` access. Force `--transport tcp` to isolate.

**RDMA session setup fails with `register external staging slot ... Cannot
allocate memory`.** The server is failing in `ibv_reg_mr` on the Vulkan host
staging, before any frame is sent. Build and run the diagnostic binary:

```bash
cargo build --release -p rdma-display-server --no-default-features \
    --bin arsa-rdma-diag
./target/release/arsa-rdma-diag --slots 5
```

It reports `RLIMIT_MEMLOCK`/`CAP_IPC_LOCK`, the Vulkan memory type chosen for
staging, whether a plain host mapping and the current staging allocation can be
registered, whether a non-`DEVICE_LOCAL` Vulkan type works, and whether the
GPU-exported dma-buf registers with `ibv_reg_dmabuf_mr`. Use the same user and,
if applicable, the same file capabilities/`ulimit` as the server. If the plain
host mapping fails, raise the lock limit or add `cap_ipc_lock`; if only the
current Vulkan type fails and it is `DEVICE_LOCAL`, prefer a system-memory
type or `VK_EXT_external_memory_host`.

**Web page is unreachable.** `--web` listens on `127.0.0.1:4792` by default.
For another machine use `--web-listen 0.0.0.0:4792` (or a specific LAN
address), open port 4792, and browse to `http://SERVER:4792/` (prefer an HTTPS
proxy). The listener has no TLS; do not expose it to an untrusted network. If
the page loads but `/ws` fails, check for a proxy that strips the WebSocket
upgrade and that the proxy sends `Host` and `X-Forwarded-Proto: https` (required
for pairing and same-origin WebSocket checks).

**Browser pairing fails.** The first visit serves a pairing page and prints a
one-time 6-digit PIN in the server log (`[web] pairing requested for ...`). The
PIN expires after 5 minutes and allows 5 attempts; request a new PIN if needed.
Pairing requires HTTPS (`X-Forwarded-Proto: https` from the TLS proxy) or a
localhost `Host`; otherwise `/auth/pair/start` returns 403. The browser token is
an `HttpOnly` cookie (`arsa_web`) and only its SHA-256 hash is stored in
`~/.config/arsa/authorized_browsers`. Delete the browser's cookie and its entry
(and restart arsa-server) to revoke it.

**“Unknown or ambiguous codec name”.** The server builds the WebCodecs
`avc1.PPCCLL` string from the H.264 SPS. A valid SPS level is required:
`StdVideoH264LevelIdc` is a Vulkan enum ordinal, not the H.264 `level_idc`
byte (4.2 = 42 = `0x2A`), and an invalid level (for example `0xCC`) makes
Chrome reject the codec string. Rebuild the server after H.264 parameter
changes.

**“WebCodecs is unavailable”.** WebCodecs is a secure-context API.
`http://localhost:4792` qualifies; a plain-HTTP origin on another host may not
in Chrome/Firefox. Use a TLS reverse proxy, or Chrome’s
`--unsafely-treat-insecure-origin-as-secure=http://SERVER:4792` for testing.
The browser must also expose H.264 decoding to WebCodecs; Chrome/Chromium is
the recommended client.

**Web connects but shows no video / “no captured frame”, or says the media
session is already owned.** The browser and native sessions are exclusive. Close
the native client (or wait for its lease to release); the server logs
`[media] acquired by Browser` / `released by Browser`. Web mode always requests
H.264, so the server also needs a working Vulkan Video H.264 encoder even when
the native session would use raw/lossless/PyroWave.

**Web video is choppy or decode time is high.** This is usually the browser’s
decoder path, not the server. Chrome typically decodes hardware H.264 in
15–20 ms here; Firefox is slower (30–40 ms) and its OffscreenCanvas-worker
variant was 60–120 ms and was reverted. Check Decode in the metrics overlay; a
rising Decode or Presentation time means the browser cannot keep up (the
credit window prevents server-side queueing). Compare the same stream in
Chrome before tuning the server. Firefox `about:support` shows whether H.264
hardware decoding is active.

**Web audio is silent or stutters.** Click the canvas or press Capture first —
`AudioContext` starts from a user gesture. Audio is enabled unless the server
runs `--no-audio`. The server batches up to 8 × 5 ms packets per video iteration
and the browser uses one AudioWorklet ring; a persistent crackle usually means
the browser tab is starved or the audio device/session is wrong, not packet
loss. The Audio button/`Ctrl+Alt+A` toggles mute.

**Web mouse/keyboard does not reach the guest.** Click the canvas to request
pointer lock (or press Capture/`Ctrl+Alt+G`). `Esc` is browser-controlled and
releases pointer lock; browser-reserved shortcuts cannot be captured reliably.
Pressed keys/buttons/gamepads are released on blur, tab hide, pointer-lock
exit, and disconnect, so re-capture after switching windows. Web mode has
gamepad input but no rumble back-channel.

**Sunshine app does not launch.** Confirm the server was started with
`--apps FILE`, the JSON has an `apps` array, and the name/`id` matches
case-insensitively. `cmd` is shell-quoted but not run through a shell;
`working-dir` must exist. Apps inherit the server’s environment, so a GUI app
needs `WAYLAND_DISPLAY`/`XDG_RUNTIME_DIR` in the server’s launch environment.
Use `arsa-client HOST --list-apps` to verify the catalog. Native clients can
also launch `--game lutris:<slug>` or `--game steam:<appid>` without an
`apps.json` entry. Browser clients can use `http://HOST:4792/?app=NAME` (or
`/apps` to list names), or launch a Lutris/Steam game with
`/?source=lutris&key=<slug>` / `/?source=steam&key=<appid>`; the process group
is tied to the browser WebSocket. Add `return=<url>` to redirect back after the
game exits or End.
App stdout/stderr goes to the server log; there is no app log directory.

**Android client builds or fails to connect.** The Rust adapter is built for
`aarch64-linux-android` and `x86_64-linux-android` against NDK
`ANDROID_NDK_HOME` (defaults to `~/root-my-galaxy/android-ndk-r27d` in
`android/app/build.gradle.kts`). A
release/debug APK is written to `android/app/build/outputs/apk/debug/`.
`AndroidRuntime` logcat tag `arsa-client` contains the Rust session logs. The
client is H.264-only and TCP-only; if the server forces another codec the app
reports an unsupported-codec error. Android MediaCodec needs the server's
SPS/PPS (sent with every access unit) and `Surface` lifetime; if video stops,
check `[media]`/`decoder` lines in logcat and ensure the server advertises
`H.264` (`--codec auto` or `--codec h264`). Stream quality is controlled by
the app's resolution/FPS/bitrate/frame-pacing fields, which are sent in
`Hello` as `stream_fps`/`stream_bitrate_kbps`/`frame_pacing` (protocol v21).
The server logs `[server] stream options: fps=... bitrate=... pacing=...`.
The encoded producer checks the `fps` cap against capture timestamps so
encoder work does not halve the requested cadence; the legacy raw/lossless/
PyroWave loop anchors its cap at send/issue start rather than completion.

If the app shows `video decoder stopped` or a black screen while logcat only
reaches `[media] MediaCodec H.264 ... configured` with no `first decoded frame`,
check for `ExynosC2H264DecComponent: ... output delay(18)`: old servers omitted
`bitstream_restriction_flag` from the H.264 SPS (so Exynos decoders assumed the
maximum reorder delay and held frames); rebuild/restart the server. The client
also selects a hardware decoder advertising `FEATURE_LowLatency` and applies
Moonlight-style low-latency format fallbacks (log lines `[media] selected H.264
decoder ...` and `[media] MediaCodec ... configured (decoder ..., try ...)`).
If logcat shows
`audio loop ended: AAudio write: __Unknown(N)` with positive N, that was the
ndk crate treating N written frames as an error; the adapter now handles the
positive frame count correctly. The decoder logs `[media] first H.264 access
unit queued` and `[media] first decoded frame released to surface (… pts … us)`
to separate "no frame arrived/queued" from "decoder held the output".

**Server fails to start with `authorized_clients: bad key` /
`Invalid character 'P' at position 0`.** A client display name containing
spaces (for example `Google Pixel 8 Pro`) was previously split at the first
space and the rest of the name was parsed as hex. The trust-file loader now
treats the 64-hex key as the last whitespace-separated token and the preceding
text as the name, so both old `<name> <key>` lines and names with spaces load
correctly.

**Handshake rejects the peer.** The wire format is versioned
(`VERSION`, currently 21). Rebuild the server and client together. The browser
endpoint does not use this handshake and is not covered by the native auth
preamble.

## 8. Useful commands

```bash
# what capability the server binary actually has
getcap target/release/arsa-server

# 10 s headless capture to a PPM (no compositor needed)
./target/release/arsa-client HOST --output none --seconds 10 --dump out.ppm

# latency overlay + clock sync
./target/release/arsa-client HOST -f --metrics

# which sync mode the server chose and why
./target/release/arsa-server --capture-sync auto   # watch [capture-drm] lines

# advertise the current monitor mode to the server
./target/release/arsa-client HOST -f --native

# browser endpoint on localhost (PIN-paired; built-in listener has no TLS)
./target/release/arsa-server --source drm --web --web-listen 127.0.0.1:4792
curl -I http://127.0.0.1:4792/          # pairing page (until cookie-paired)
# watch web/backend/app lifecycle
RUST_LOG=rdma_display_server=debug ./target/release/arsa-server --web --apps ~/.config/sunshine/apps.json

# Sunshine app catalog / launch
./target/release/arsa-client HOST --list-apps
./target/release/arsa-client HOST --app "Steam Big Picture" -f -g
```

# arsa

A low-latency remote display system for Linux. A **server** captures a
display (either the host's own KMS scanout or a QEMU guest's D-Bus display),
codes each frame, and ships it to a **client** over RDMA (RoCE) or TCP. The
client presents it in a Vulkan Wayland window or dumps it headless, and sends
keyboard/mouse/gamepad input back to the server, which injects it via
`uinput` (host) or the QEMU D-Bus console (guest).

The design goal is a short, mostly zero-copy pipeline and honest end-to-end
latency metrics. It is a Sunshine/Parsec-style remote desktop for two Linux
boxes on a fast link, not a browser-streaming service.

```
 server                                            client
 ┌───────────────────────────┐                    ┌──────────────────────────┐
 │ capture: drm (KMS) or qemu │                    │ receive slot             │
 │   → Vulkan import / copy   │                    │   → Vulkan decode/upload │
 │   → codec (raw/lossless/   │   RDMA WRITE+imm   │   → letterboxed draw     │
 │     lossy) into a slot MR  │ ─────────────────► │   → vkQueuePresentKHR    │
 │   → RDMA WRITE / TCP       │                    │                          │
 │                            │ ◄─── credit ───────│ present completes        │
 │ input sink: uinput / qemu  │ ◄─── input ────────│ wl_keyboard / wl_pointer  │
 │ audio: PipeWire monitor    │ ──► audio ────────►│ PulseAudio/PipeWire sink  │
 └───────────────────────────┘                    └──────────────────────────┘
        control channel: TCP (handshake, mode request, credits, stamps)
```

## Features

- **Three capture sources**: host KMS/DRM scanout (`--source drm`), a QEMU
  guest's D-Bus display (`--source qemu`), or the compositor via the XDG Desktop
  Portal (`--source portal`).
- **Two transports**: RDMA/RoCE (preferred when a device and a routable GID
  exist) or TCP; negotiated per session, `--transport auto|rdma|tcp`.
- **Codecs**: `raw`, `lossless` (tile-delta, GPU-encoded), `lossy`/`pyrowave`
  (PyroWave intra-only), and Vulkan Video `h264`/`h265`/`av1` hardware
  all-intra codecs.
- **Vulkan Wayland client presenter** with fullscreen, letterbox scaling,
  compositor-direct-scanout hints, and a live latency overlay (`--metrics`).
  Raw, lossless and PyroWave paths share one Vulkan device; Vulkan Video uses
  additional video queues on that same device; the server converts scanout to
  NV12 on the GPU and the decoded NV12 stays on the GPU for presentation.
  No EGL/GL.
- **Input forwarding**: keyboard, absolute + relative pointer, and gamepads
  (rumble back-channel). A `Ctrl+Alt+G` grab (or `-g`) hands the desktop's own
  shortcuts to the remote side.
- **Audio side-channel** (server monitor → client sink).
- **Client-requested resolution**: the client can ask the server to switch its
  output to the client's native mode (`--native`) or an explicit `WxH@R`
  (`--set-mode`) before the session starts.
- **Sunshine-style app launching**: point the server at an existing `apps.json`
  and the client at an app `name` (or optional `id`). Only `name`, `cmd`,
  `working-dir`, and their straightforward aliases are used; `prep-cmd`,
  `detached`, `image-path`, `output`, and the rest are ignored.
- **Latency metrics** end-to-end (capture → send → transfer → upload →
  present → on-screen), with cross-host clock sync, plus the audio e2e split
  (wire/ring/sink) and the A/V offset (audio vs video latency).

## Requirements

- Linux on both ends. Kernel ≥ 5.8 for KMS capture (`GETFB2`), plus
  `CAP_SYS_ADMIN` on the server (or run it as root).
- Rust 1.85+ and a C toolchain to build.
- **Client**: a Wayland compositor (for `--output vk`); Vulkan 1.3 with `VK_KHR_wayland_surface` and `VK_KHR_swapchain`. No EGL/GLES.
- **Server, KMS capture**: an active DRM scanout. NVIDIA was the primary test
  platform; a `plain` materializer covers host-linear scanouts.
- **RDMA (optional)**: an RDMA NIC with RoCE configured (a routable GID) on
  both ends; otherwise use TCP.
- **Audio (optional)**: PipeWire/PulseAudio with the session environment
  available to the server.
- **PyroWave lossy codec (optional)**: `libpyrowave-shared.so` next to the
  binaries (see `scripts/build-pyrowave-docker.sh`); needed on both ends.
- **Vulkan Video codecs (optional)**: a Vulkan driver exposing the matching
  H.264/H.265/AV1 encode extensions on the server and decode extensions on the
  client. These are hardware all-intra 4:2:0 paths.

## Building

The one-shot script builds both binaries in release mode and gives the server
`CAP_SYS_ADMIN` so it can read the host scanout without running the whole
process as root:

```bash
./install.sh
```

It must be run as your **normal user** (it calls `sudo setcap` internally,
and uses `sudo` only for `/usr/local/bin` and the capability). File
capabilities live on the inode, so **re-run `install.sh` after every rebuild** —
otherwise the server loses the capability.

The server's default build includes the XDG portal source. If the PipeWire
development files are missing (`libpipewire-0.3`), `install.sh` automatically
builds a KMS/QEMU-only server and says so; set `NO_PORTAL=1` to force that
without the warning. Install `libpipewire-0.3-dev` (then re-run) to get
`--source portal` back.

Manual equivalent:

```bash
cargo build --release -p rdma-display-server   # add --no-default-features without PipeWire
cargo build --release -p rdma-display-client
sudo setcap cap_sys_admin+ep target/release/arsa-server
```

Widen the capability set if you use the root-only features (see the comments
in `install.sh`):

```bash
# --input uinput needs /dev/uinput (root or the `input` group)
# --capture-sync fence needs cap_sys_admin (mount tracefs) + cap_dac_override (writes)
# --gpu-power needs root (nvidia-smi)
CAPS=cap_sys_admin,cap_dac_override,cap_dac_read_search ./install.sh
```

## Running

### Server

```bash
# host KMS capture, uinput injection, everything auto (the default)
./target/release/arsa-server

# explicit, with the common knobs
./target/release/arsa-server \
    --source drm --input uinput \
    --codec lossless --transport auto \
    --listen 0.0.0.0:4791
```

Run it from inside your graphical session (or with `sudo -E`) so it inherits
`WAYLAND_DISPLAY` + `XDG_RUNTIME_DIR`; audio capture, the KDE/Hyprland
resolution backend, and `--gpu-power` all need the session environment.
`sudo` without `-E` strips it.

For a QEMU guest instead of the host:

```bash
./target/release/arsa-server --source qemu --dbus-socket /run/.../dbus.sock
```

### Browser client (phase 2)

`arsa-server --web` also starts a browser endpoint on `127.0.0.1:4792` by default
(override with `--web-listen`). Open:

```text
http://SERVER:4792/
```

It serves an H.264 all-intra stream over WebSocket to a WebCodecs/Canvas client.
This phase has browser input forwarding and optional PCM audio, but no
authentication or lossless/PyroWave support. It is intended for local/LAN testing.
Capture, encode, audio, and input are owned by one shared media backend; a
browser acquires it on WebSocket connect and releases it on close. A running
browser or native display session excludes the other display consumer, and
frames use a latest-wins mailbox so a slow browser cannot build a queue.
Binary WebSocket frames carry `[type][unix_us timestamp][payload]`; audio is
batched from the capture mailbox and played through a single AudioWorklet PCM
ring buffer, and video/web connections are polled for writability so a slow
link drops stale frames. WebTransport is deferred because it requires TLS even
when application-level authentication is disabled.

The web player has a compact bottom-right control strip and these shortcuts:

| Shortcut | Action |
| --- | --- |
| `Ctrl+Alt+G` | Capture / release mouse and keyboard |
| `Ctrl+Alt+F` | Toggle fullscreen |
| `Ctrl+Alt+M` | Toggle the client-side metrics overlay |
| `Ctrl+Alt+A` | Mute / unmute audio |
| `Ctrl+Alt+Q` | End the session |

`Esc` is browser-controlled: it releases pointer lock and may exit fullscreen.
The **Metrics** overlay shows resolution/codec, FPS, decode time, decoder queue,
received bitrate, frame count, audio state, and WebSocket buffering. WebCodecs
decode and canvas drawing run in a dedicated worker with `OffscreenCanvas`, so
pointer/keyboard handling stays on the main thread and is not queued behind
1080p frame drawing.

```bash
./target/release/arsa-server --source drm --web --web-listen 0.0.0.0:4792
```

### Client

```bash
# Wayland window, fullscreen, grab from the start
./target/release/arsa-client 192.168.1.10 -f -g

# headless sanity check: 10 seconds to a PPM
./target/release/arsa-client 192.168.1.10 --output none --seconds 10 --dump out.ppm

# ask the server to match this monitor's resolution before starting
./target/release/arsa-client 192.168.1.10 -f --native
```

The host is the first positional argument (`HOST` or `HOST:PORT`; port 4791 is
assumed). `-s`/`--server` is the same thing.

### Sunshine apps.json

The server can read Sunshine's existing application list directly:

```bash
./target/release/arsa-server --apps ~/.config/sunshine/apps.json
./target/release/arsa-client 192.168.1.10 --list-apps
./target/release/arsa-client 192.168.1.10 --app "Steam Big Picture" -f -g
```

Matching is case-insensitive. The app's process group is tied to the session:
client disconnect sends `SIGTERM`, then `SIGKILL` after `--app-kill-grace`
seconds (default 5); app exit closes the stream. `cmd` is parsed as a command
line (shell quoting, but no shell), and `working-dir` is honored. An entry with
no `cmd` is Sunshine's "Desktop": it streams without launching anything.

Apps run with the server's credentials. For graphical apps, start the server as
your desktop user (with `CAP_SYS_ADMIN`) rather than with plain `sudo`, so the
app inherits `HOME`, `WAYLAND_DISPLAY`, `XDG_RUNTIME_DIR`, and the session bus.

### Groups and permissions

The server is designed to run as your normal user with `CAP_SYS_ADMIN` (set by
`install.sh`), not as root. That covers the KMS `GETFB2` call, but several
device nodes are still group-restricted, so add your user to the relevant
groups and log out / back in for the change to take effect:

| Group | Needed for | Device nodes |
| --- | --- | --- |
| `input` | server `--input uinput`; client gamepad capture | `/dev/uinput`; `/dev/input/event*` (read+write — write is for rumble) |
| `video` | server KMS capture (`--source drm`) | `/dev/dri/card*` |
| `render` | server Vulkan import / GPU encode | `/dev/dri/renderD*` |
| `rdma` | RDMA transport, on both ends (where the distribution restricts it) | `/dev/infiniband/*` |

```bash
sudo usermod -aG input,video,render "$USER"   # add rdma too if you use the RDMA transport
# log out and back in (group membership is fixed at login)
```

Group names and node ownership vary by distribution; if a node is already
world-accessible you can skip it. `--capture-sync fence` no longer needs root —
it mounts tracefs itself with the server's `cap_sys_admin` and writes it with
`cap_dac_override` (or pre-mount tracefs with `uid=<you>`). Only `--gpu-power`
(nvidia-smi) genuinely needs root.

### Firewall / networking

The server binds **one TCP port** (default `0.0.0.0:4791`, `--listen`). The
client opens **four** TCP connections to that same port, distinguished by a
one-byte tag: control, video (TCP transport only), input, and audio. So a
single inbound TCP rule on the server is enough:

```bash
# ufw
sudo ufw allow 4791/tcp

# firewalld
sudo firewall-cmd --add-port=4791/tcp --permanent && sudo firewall-cmd --reload

# nftables
sudo nft add rule inet filter input tcp dport 4791 accept
```

If you use the **RDMA** transport, the endpoints (QPN/PSN/GID) are exchanged
over the control TCP connection, so there is **no extra TCP port** — but the
RoCE traffic itself must be allowed between the two hosts on the fabric
(RoCEv2 is UDP; it conventionally uses destination port 4791). If your
firewall or switch does not permit RoCE, force TCP with `--transport tcp` on
both ends.

## Common options

### Server

| Option | Meaning |
| --- | --- |
| `--source drm\|qemu\|portal` | Capture the host KMS scanout (default), a QEMU guest, or the compositor via the XDG Desktop Portal. |
| `--input qemu\|uinput` | Injection sink. Default: paired with the source (`drm`→`uinput`, `qemu`→`qemu-dbus`). |
| `--listen ADDR:PORT` | Bind address (default `0.0.0.0:4791`). May also be given as the first positional argument, e.g. `arsa-server 0.0.0.0:4791`; a bare host gets port 4791. |
| `--codec auto\|raw\|lossless\|h264\|h265\|av1\|lossy` | Frame coding. `lossy`/`pyrowave` selects PyroWave; `h264`/`h265`/`av1` use Vulkan Video. `auto` honours the client request, else lossless. |
| `--transport auto\|rdma\|tcp` | Video transport (default `auto`: RDMA when possible). |
| `--fps N` | Pacing cap; `0` = consumer-paced by client credits (default). |
| `--pace auto\|latency\|smooth` | Frame pacing: how many frames the server keeps in flight ahead of the client's display (the flow-control window). `auto` (default) sizes it from the measured link; `latency` = 1 (present-paced, lowest latency); `smooth` = the transport maximum (smoothest). |
| `--capture-sync MODE` | When to capture, on top of the 1 ms poll that emits only when the plane's fb changes: `auto` (default) = read the current frame when the compositor's per-frame completion fence signals, falling back to `settle:2ms` while the watch calibrates; `settle[:ms]` = read the current frame `ms` after its commit (default 2 ms); `fence` = the same as `auto`, forcing the fence path. |
| `--drm-card /dev/dri/cardN` | Pin the KMS card (default: first card with an active scanout). |
| `--display-control auto\|hyprctl\|kscreen\|none` | Backend for the client's resolution request (default `auto`). |
| `--display-output NAME` | DRM connector name for the resolution request (default: the compositor's primary output). Capture picks the first bound plane. |
| `--audio` / `--no-audio` / `--audio-device SRC` | Audio side-channel (default on; `@DEFAULT_MONITOR@` = default sink). |
| `--no-encrypt` | Leave the TCP streams in the clear (default: AES-256-GCM). RDMA video is always unencrypted. |
| `--gpu-power off\|p5\|p0\|max\|<sm>[,<mem>]` | Floor NVIDIA clocks (needs root). |
| `--frame-slots N` | Receive/staging slots, each holding one coded frame; sets the receive-buffer pool and the maximum flow-control window (default 5; `--slots` accepted as an alias). |
| `--idle-metrics N` | Log RSS/CPU every N seconds. |
| `-v`, `--verbose` | Debug-level logging for the project's crates (per-frame/per-event detail). `RUST_LOG` overrides. |

### Client

| Option | Meaning |
| --- | --- |
| `HOST[:PORT]` / `-s HOST` | Server address (default `127.0.0.1:4791`). |
| `--output vk\|none` | Present in a Vulkan Wayland window (default) or headless. |
| `-f`/`--fullscreen` | Fullscreen on the current output (letterboxed, aspect kept). |
| `-g`/`--grab` | Start with the input grab on (same as `Ctrl+Alt+G`). |
| `--native` / `--set-mode WxH[@R]` | Ask the server to change its output resolution. |
| `--codec auto\|raw\|lossless\|h264\|h265\|av1\|lossy` | Request a codec. `lossy`/`pyrowave` selects PyroWave; `h264`/`h265`/`av1` use Vulkan Video. |
| `--metrics` | Latency overlay + clock-sync pings, plus audio e2e split / A/V offset. |
| `--scale-filter auto\|nearest\|linear\|cubic\|area` | Letterbox sampler. |
| `--transport auto\|rdma\|tcp` | Video transport preference. |
| `--audio` / `--no-audio` / `--audio-buffer-ms N` | Audio playback (default on). |
| `--client-name NAME` | Name shown on the server's paired-clients list (default: hostname). |
| `--audio-align-ms N` | Extra audio-only delay for manual A/V alignment (default 0; the ring jitter buffer adapts to measured jitter, capped at 20 ms). |
| `--audio-target-clamp-ms N` | Upper clamp on the adaptive ring jitter target (default 20 ms). |
| `--no-controller` / `--no-controller-grab` / `--fake-gamepad` | Gamepad forwarding. |
| `--seconds N` / `--dump FILE` | Headless capture to a PPM for debugging. |
| `-v`, `--verbose` | Debug-level logging for the project's crates (per-frame/per-event detail). `RUST_LOG` overrides. |

### Authentication

Auth is **required**. On first run the server generates a long-term X25519 key
(`~/.config/arsa/host.key`) and only admits clients listed in
`~/.config/arsa/authorized_clients`. **Pairing is automatic**: the first
time a client connects it has no pinned key for that server, so it asks to pair,
the server prints a 6-digit PIN, and the client prompts for it.

```bash
# server (already running, no restart needed)
  [auth] new client "laptop" wants to pair — enter PIN 483102 on the client
# client
arsa-client HOST
  enter the pairing PIN shown on the server: 483102
```

After pairing the client keeps its key in `~/.config/arsa/id.key` and
the server's key in `known_servers`; later connections authenticate with a Noise
`IK` handshake (no PIN). Pairing uses SPAKE2, so a recorded pairing cannot be
brute-forced offline, and a wrong PIN is rejected. The control connection is
authenticated, and the video/input/audio sockets prove possession of a
per-session secret (challenge-response, so the secret never travels). All four
TCP streams (control, video, input, audio) are then **AES-256-GCM encrypted**
with per-connection keys derived from that secret. RDMA video is plaintext (the
verbs data plane cannot be encrypted without a copy), and `--no-encrypt`
disables stream encryption on the TCP transport.

**Shortcut:** `Ctrl+Alt+G` (or `-g` at startup) grabs keyboard+mouse for the
remote side — the local compositor's own shortcuts (Alt+F4, Alt+Tab, …) are
forwarded too. `Ctrl+Alt+G` again is the only way to give control back.

## Supported combinations

| Server capture | Server input | Client | Notes |
| --- | --- | --- | --- |
| `--source drm` (host KMS) | `--input uinput` | `--output vk` (Wayland) | The main configuration. Needs `CAP_SYS_ADMIN`. |
| `--source drm` | `--input uinput` | `--output none --dump` | Headless/debug. |
| `--source qemu` | `--input qemu` | `--output vk` | Guest over QEMU's D-Bus display. |
| `--source qemu` | `--input qemu` | `--output none` | Guest, headless. |
| `--source portal` | `--input uinput` | `--output vk` | Compositor capture (no root). |

Transport, codec, and presenter are independent axes:

- **Transport** — `rdma` requires a RoCE-capable NIC + routable GID on *both*
  ends; `tcp` works anywhere; `auto` picks RDMA when both sides advertise it.
- **Codec** — `raw` and `lossless` work with any client. `lossy`/`pyrowave`
  needs `libpyrowave-shared.so` on both ends. `h264`/`h265`/`av1` need matching
  Vulkan Video encode support on the server and decode support on the client.
- **Presenter** — `vk` needs a Wayland compositor with Vulkan; `none` is headless.
- **Resolution control** — the server's compositor must be **Hyprland**
  (`hyprctl`) or **KDE/KWin** (`kscreen-doctor`) for `--native`/`--set-mode`
  to do anything; otherwise the request is reported as failed and the session
  runs at the server's current resolution.
- **GPUs** — the server capture path was developed and tested on NVIDIA
  (KMS + Vulkan dmabuf import); a `plain` materializer handles host-linear
  scanouts. The client presenter uses Vulkan (host-buffer upload for raw/lossless,
  PyroWave Vulkan planes for lossy); EGL/GL is not used.

## Documentation

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — design and architecture:
  the data path, capture sources, transport/protocol, codecs, presenter,
  input, display-mode control.
- [`docs/DEBUG.md`](docs/DEBUG.md) — debugging and performance: the metrics
  model, the capture-sync/handover investigation, measured numbers, and
  troubleshooting.

## License

See the repository for license information.

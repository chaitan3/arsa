# arsa

A low-latency remote display system for Linux. A **server** captures a
display (the host's KMS scanout, the compositor via the XDG Desktop Portal, or
a QEMU guest's D-Bus display), codes each frame, and ships it to a **client**
over RDMA (RoCE) or TCP. The client presents it in a Vulkan Wayland window or
dumps it headless, and sends keyboard/mouse/gamepad input back to the server,
which injects it via `uinput` (host) or the QEMU D-Bus console (guest). An
optional **browser client** consumes the same stream over WebSocket with H.264
+ WebCodecs.

The design goal is a short, mostly zero-copy native pipeline and honest
end-to-end latency metrics. It is a Sunshine/Parsec-style remote desktop for
Linux boxes on a fast link; the browser path is an additional convenience for
local/LAN use, not a replacement for the native zero-copy client.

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
- **Android client**: native Rust core + NDK `MediaCodec`/AAudio adapters in a
  thin Kotlin shell for phones, tablets and Android TV. H.264 over TCP,
  pairing/PIN auth, touch/mouse/keyboard/gamepad input, audio, desktop and
  `--apps` app selection, and Moonlight-style resolution/FPS/bitrate/frame
  pacing controls. Built at `android/`.
- **Browser client** (`--web`): H.264 all-intra over WebSocket to
  WebCodecs/Canvas, with keyboard/mouse/gamepad input, optional PCM audio, an
  initial Material 3 stream-options config screen (resolution/FPS/bitrate/
  frame pacing/video scaling/audio/metrics, saved locally), minimal on-stream
  Grab/Fullscreen/End buttons, and a client-side metrics overlay. With
  `--apps`, `/?app=NAME` launches that server-defined app. A browser pairs once
  with a one-time PIN printed by the server and is remembered with an HttpOnly
  cookie.
  Chrome/Chromium is recommended; the built-in listener is plain HTTP, so use
  HTTPS when browsing from another machine.
- **Input forwarding**: keyboard, absolute + relative pointer, and gamepads
  (rumble back-channel). A `Ctrl+Alt+G` grab (or `-g`) hands the desktop's own
  shortcuts to the remote side.
- **Audio side-channel** (server monitor → client sink).
- **Client-requested resolution**: the client can ask the server to switch its
  output to the client's native mode (`--native`) or an explicit `WxH@R`
  (`--set-mode`) before the session starts.
- **Sunshine-style app launching**: point the server at an existing `apps.json`
  and a native client at an app `name` (or optional `id`), or open the browser
  client with `/?app=NAME`. Native clients can also launch
  `--game lutris:<slug>` or `--game steam:<appid>`; browser clients use
  `/?source=lutris&key=<slug>` or `/?source=steam&key=<appid>`. Only
  `name`, `cmd`, `working-dir`, and their straightforward aliases are used;
  `prep-cmd`, `detached`, `image-path`, `output`, and the rest are ignored. The
  app’s process group is tied to the session; app exit closes the stream.
- **Unified latency metrics** on native, web, and Android: resolution/codec,
  FPS, bandwidth, and Capture / Encoder / Network / Decode / Presentation /
  End-to-end times in the same user-facing panel (with p95 end-to-end). Native
  `--metrics` also keeps the detailed per-stage breakdown in its 5 s stderr
  dump, including audio e2e and A/V offset.

## Requirements

- Linux on the server; the native client is Linux too (the browser client can
  run anywhere with a WebCodecs-capable browser). Kernel ≥ 5.8 for KMS capture
  (`GETFB2`), plus `CAP_SYS_ADMIN` on the server (or run it as root).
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
- **Android client (optional)**: Android 8.0+ (API 26) device, NDK r27d (or
  newer) and Rust Android targets (`rustup target add aarch64-linux-android
  x86_64-linux-android`). The Gradle build also needs the Android SDK
  (`ANDROID_HOME`). Server must expose H.264 Vulkan Video encoding; the app
  builds for `arm64-v8a` (primary) and `x86_64` (emulator).
- **Browser client (optional)**: Chrome/Chromium recommended (Firefox works but
  may use a slower WebCodecs H.264 path). WebCodecs needs a secure context
  (`http://localhost` or HTTPS, or a browser insecure-origin exception), and the
  server needs H.264 Vulkan Video encoding. Browsers pair with a one-time PIN
  and keep an HttpOnly cookie; the built-in listener has no TLS, so use HTTPS
  from another machine.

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

### Browser client

`arsa-server --web` also starts a browser endpoint on `127.0.0.1:4792` by
default (override with `--web-listen`). On the same machine:

```bash
./target/release/arsa-server --source drm --web
# open http://localhost:4792/ and enter the PIN printed by the server
```

For another machine, put it behind a TLS reverse proxy such as
[`docs/nginx-web.conf.example`](docs/nginx-web.conf.example):

```bash
# server stays on localhost:
./target/release/arsa-server --source drm --web --web-listen 127.0.0.1:4792
# browser: https://play.example.com/
```

With an app catalog:

```bash
./target/release/arsa-server --source drm --web \
    --apps ~/.config/sunshine/apps.json
# open https://play.example.com/?app=Steam%20Big%20Picture
# list the allowlisted app names at https://play.example.com/apps
```

The app is launched when the browser WebSocket connects. Its process group is
tied to that browser session: closing the tab or pressing **End** terminates
it, and when the app leader exits the server sends a session-ended message and
closes the stream. A name that is not in the catalog is rejected; the web page
still only streams the server's current desktop, so this is an app launch
mechanism, not window-level isolation.

For standalone/direct browser launches, the web endpoint also accepts
`source=lutris&key=<slug>` or `source=steam&key=<appid>` in place of `app`
(after the browser is paired). These synthesize launch wrappers internally
(Steam tracks its `SteamLaunch` reaper; Lutris prefers `lutris -b` to run the
game without the client). A `return=<url>` query redirects back after the game
exits or the user presses End.

For Mandala, start arsa with `--web --web-control` (the controller is disabled
by default). arsa creates/reads a dedicated bearer token at
`$XDG_DATA_HOME/arsa/controller_token` (default
`~/.local/share/arsa/controller_token`, mode 0600). Mandala reads that file and
calls arsa's loopback-only `POST /controller/launch` endpoint with
`Authorization: Bearer ...`; arsa returns a 60-second, single-use grant. The
browser opens `/play?grant=...`, arsa consumes the grant, sets a five-minute
stream cookie (`arsa_play`, also `HttpOnly`/`SameSite=Lax`), and redirects to
`/`. The WebSocket consumes that session once, so raw `source`/`key`/`return`
never appear in the browser URL and the controller token never reaches the
browser. The controller endpoint rejects non-loopback peers/Hosts and is not
proxied by the nginx example. Delete/restart the token file to rotate it.

It serves an H.264 all-intra stream over WebSocket to a WebCodecs/Canvas client,
with keyboard/mouse/gamepad input and optional PCM audio. The built-in listener
is plain HTTP, so use it on localhost or behind a TLS reverse proxy. A
ready-to-adapt nginx TLS + WebSocket example is in
[`docs/nginx-web.conf.example`](docs/nginx-web.conf.example).

The first browser visit shows a pairing page. The page asks the server for a
one-time 6-digit PIN, which arsa prints in its console/log:

```text
[web] pairing requested for web-chrome-1a2b3c4d — enter PIN 483102 in the browser
```

Enter the PIN in the browser. arsa then sets an `HttpOnly`, `SameSite=Lax`
cookie (`arsa_web`, marked `Secure` over HTTPS) and stores only the SHA-256 hash
of the browser token in `~/.config/arsa/authorized_browsers`. Subsequent visits
load the stream directly. All web pages, `/apps`, and `/ws` require this
cookie. Pairing requests expire after 5 minutes, allow 5 PIN attempts, and
require HTTPS or a localhost `Host` (the TLS proxy must set
`X-Forwarded-Proto: https`). WebSocket connections also validate `Origin`.
Revoke a browser by deleting its `web-*` entry from `authorized_browsers` and
restarting arsa-server (also clear the browser's `arsa_web` cookie).

The built-in listener is plain HTTP. WebCodecs requires a secure context:
`http://localhost:4792` works, but a plain-HTTP origin on another host may not
expose it. For testing, Chrome accepts
`--unsafely-treat-insecure-origin-as-secure=http://SERVER:4792`; for regular
remote use, terminate HTTPS in front of the server. Chrome/Chromium is the
recommended browser. Firefox works, but its WebCodecs H.264 path is slower and
mouse movement can be choppier. The web path requires server-side Vulkan Video
H.264 encoding; it does not support raw/lossless/PyroWave. With `--apps`, it
can launch an allowlisted app via `?app=NAME`.

Capture, encode, audio, and input are owned by one shared media backend; a
browser acquires it on WebSocket connect and releases it on close. A running
browser or native display session excludes the other display consumer, and
frames use a latest-wins mailbox so a slow browser cannot build a server queue.
Binary WebSocket video frames carry `[kind=0][timestamp][capture_us][encode_us][seq][AVCC]`
and audio frames `[kind=1][timestamp][PCM]`; audio is batched from the capture
mailbox and played through a single AudioWorklet PCM ring buffer. Video uses
the same credit-window pacing as the native client: the browser acknowledges
displayed/superseded frames (`{t:"credit",seq}`), keeps at most one frame in
WebCodecs plus one latest queued frame, and the server keeps at most the
flow-control window in flight, so a slow link or browser drops stale frames
instead of queueing them. Before starting, the page shows a Material 3 config
screen matching the Android app's Stream card: Resolution, Frame rate, Bitrate,
Frame pacing, Video scaling (Stretch / Keep aspect ratio / Centered), Play
audio, and Show metrics overlay. Choices are saved in `localStorage` and sent
as `/ws` query options (`width`, `height`, `fps`, `bitrate`, `pacing`,
`audio`); FPS/bitrate/pacing feed the shared server stream policy and encoder,
and a non-current resolution is requested from the compositor display-control
backend like a native session (best-effort, restored when idle). WebTransport
is deferred because it requires HTTPS, while the built-in listener has no TLS.

Switching tabs or backgrounding the browser pauses the web stream
(`visibilitychange`): the client closes its WebCodecs decoder, returns
outstanding frame credits, suspends/clears audio, releases input, and sends
`{t:"pause",paused:true}`. The server stops sending video and discards queued
audio while paused; returning sends `paused:false`, recreates the decoder from
the fresh frame, and resumes audio. Closing/ending still terminates the session
and releases the server media lease.

Click the canvas (or press **Grab**) once to start pointer lock and audio;
`AudioContext` needs that user gesture. The on-stream strip is minimal — only
**Grab**, **Fullscreen**, and **End** buttons — since audio, scaling, and
metrics are configured on the initial screen. These shortcuts remain:

| Shortcut | Action |
| --- | --- |
| `Ctrl+Alt+G` | Grab / release mouse and keyboard |
| `Ctrl+Alt+F` | Toggle fullscreen |
| `Ctrl+Alt+M` | Toggle the client-side metrics overlay |
| `Ctrl+Alt+A` | Mute / unmute audio |
| `Ctrl+Alt+Q` | End the session |

`Esc` is browser-controlled: it releases pointer lock and may exit fullscreen.
The **Metrics** overlay uses the same layout and definitions as native and
Android: resolution/codec, received FPS and bandwidth, then median Capture,
Encoder, Network, Decode, Presentation, and End-to-end times (with end-to-end
p95). Capture/Encoder come from the server's per-frame timing, Network from the
WebSocket ping RTT estimate, and Decode/Presentation from WebCodecs output and
the next canvas paint.

When the session ends, the browser returns to the stream config screen with the
saved options (launch sessions with a `return=` URL still redirect back).

### Android client

The Android app is in `android/` (Rust core in `crates/client-core`, NDK/JNI
adapter in `crates/client-android`). Build a debug APK:

```bash
rustup target add aarch64-linux-android x86_64-linux-android
cd android
ANDROID_HOME="$HOME/.mozbuild/android-sdk-linux" \
ANDROID_NDK_HOME="$HOME/root-my-galaxy/android-ndk-r27d" \
JAVA_HOME=/usr/lib/jvm/java-27-openjdk \
./gradlew :app:assembleDebug --no-daemon
# APK: android/app/build/outputs/apk/debug/app-debug.apk
adb install -r android/app/build/outputs/apk/debug/app-debug.apk
```

The Gradle task builds `crates/client-android` for `aarch64-linux-android`
(primary) and `x86_64-linux-android` (emulator) and packages
`libarsa_android.so`. The app connects over TCP to `HOST:4791`
(server must use `--codec auto` or `--codec h264`), pairs with the one-time PIN
printed by the server, and remembers the server in app-private storage. It
offers Desktop or any `--apps` entry; first connection to a server pairs, then
subsequent connections use Noise IK. The setup screen uses a Material 3
card/field/dropdown/slider layout with inline pacing and scaling descriptions,
validation and connection progress, plus a Material pairing PIN dialog. A
persisted Show metrics overlay switch controls the in-stream metrics panel;
stream letterbox bars and the post-session setup background are black.
Home/Recents/app switching pauses the stream with the explicit `Pause` control
message (the server stops video/audio delivery; in-flight credits return
immediately) and resumes without reconnecting; screen off, Back/predictive
back, activity destruction, and server/connection failures end the session.
Stream settings mirror Moonlight Android:
resolution, FPS (30/60/90/120), bitrate (1–150 Mbit/s, default from the
Moonlight resolution/FPS table), frame pacing (Lowest latency, Balanced —
the default — Cap FPS, Smoothest), video scaling (Stretch / Keep aspect ratio / Centered),
and audio on/off. Frame pacing and stream options are sent to the server per
session in `Hello` (protocol v21). The in-stream metrics overlay shows the same
resolution/codec, FPS, bandwidth, Capture/Encoder/Network/Decode/Presentation,
and End-to-end summary as the native and web clients.

V1 limitations: H.264 only (no H.265/AV1/raw/lossless/PyroWave), single-touch
absolute pointer (no multi-touch, clipboard, or IME text), no HDR, no
multi-channel audio, and no RDMA (TCP only). The stream view has no overlaid
control buttons; press Back to end the stream, or leave via Home/Recents to
pause it and resume on return.

### Client

```bash
# Wayland window, fullscreen, grab from the start
./target/release/arsa-client 192.168.1.10 -f -g

# headless sanity check: 10 seconds to a PPM
./target/release/arsa-client 192.168.1.10 --output none --seconds 10 --dump out.ppm

# ask the server to match this monitor's resolution before starting
./target/release/arsa-client 192.168.1.10 -f --native

# launch a server-side Lutris game or Steam game
./target/release/arsa-client 192.168.1.10 --game lutris:halo-infinite -f -g
./target/release/arsa-client 192.168.1.10 --game steam:242550 -f -g
```

`--game SOURCE:KEY` uses the built-in Lutris/Steam launch wrappers and is
mutually exclusive with `--app`/`--list-apps`. The session ends when the game
wrapper exits.

The host is the first positional argument (`HOST` or `HOST:PORT`; port 4791 is
assumed). `-s`/`--server` is the same thing.

### Sunshine apps.json

The server can read Sunshine's existing application list directly:

```bash
./target/release/arsa-server --apps ~/.config/sunshine/apps.json
./target/release/arsa-client 192.168.1.10 --list-apps
./target/release/arsa-client 192.168.1.10 --app "Steam Big Picture" -f -g
```

Matching is case-insensitive on `name` or an optional `id`. Only the launch
fields are used: `name`, `cmd`, optional `working-dir`, and their straightforward
aliases; `prep-cmd`, `detached`, `image-path`, `output`, and the rest are
ignored. `cmd` is parsed as a command line (shell quoting, but no shell), and
`working-dir` is honored. An entry with no `cmd` is Sunshine's "Desktop": it
streams without launching anything.

The app's process group is tied to the session: client disconnect sends
`SIGTERM`, then `SIGKILL` after `--app-kill-grace` seconds (default 5); when the
app leader exits, the native server sends `Bye` and the client stops instead of
reconnecting, while the browser gets an `ended` message and closes its stream.
App stdout/stderr stays attached to the server log; there is no separate app
log directory. For the browser path, open `/?app=NAME` (or `/ws?app=NAME`);
`/apps` returns the available names as JSON.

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

The native server binds **one TCP port** (default `0.0.0.0:4791`,
`--listen`). The client opens **four** TCP connections to that same port,
distinguished by a one-byte tag: control, video (TCP transport only), input, and
audio. A single inbound TCP rule on the server is enough for the native client:

```bash
# ufw
sudo ufw allow 4791/tcp

# firewalld
sudo firewall-cmd --add-port=4791/tcp --permanent && sudo firewall-cmd --reload

# nftables
sudo nft add rule inet filter input tcp dport 4791 accept
```

`--web` adds a **separate** HTTP/WebSocket listener, `127.0.0.1:4792` by
default. If you intentionally expose the browser client on the LAN, bind it
with `--web-listen 0.0.0.0:4792` and allow 4792/tcp. Browser access requires
one-time PIN pairing (or a Mandala launch grant when `--web-control` is set),
but the listener still has no TLS; keep it local or put it behind a TLS
reverse proxy.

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
| `--apps FILE` | Enable Sunshine-style `apps.json`; native clients use `--app`/`--list-apps`, and browser clients use `/?app=NAME` or `/ws?app=NAME` (`/apps` lists names). Only name/id, command, and cwd are used. |
| `--app-kill-grace SECS` | SIGTERM grace before SIGKILL for a launched app’s process group on disconnect (default 5). |
| `--web` | Also serve the browser H.264/WebCodecs client over HTTP/WebSocket; browsers PIN-pair first, then `/?source=lutris&key=<slug>` and `/?source=steam&key=<appid>` launch games directly, and `return=` redirects after the session. |
| `--web-control` | Enable the loopback Mandala controller endpoint and generate/read `$XDG_DATA_HOME/arsa/controller_token`; disabled by default, requires `--web`. |
| `--web-listen ADDR:PORT` | Browser listener address (default `127.0.0.1:4792`); standalone PIN cookie auth, no TLS. |
| `--bitrate MBPS` | Default stream bitrate target in Mbit/s (lossy: PyroWave per-frame cap; H.264: adaptive-QP target). `0` = codec default (lossy 480 Mbit/s, H.264 fixed QP). A client's `--bitrate` overrides per session. |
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
| `--app NAME` | Launch a server-defined `apps.json` entry by name or id (case-insensitive); the session ends when the app exits. |
| `--game SOURCE:KEY` | Launch a Lutris game (`lutris:<slug>`) or Steam game (`steam:<appid>`) with the built-in wrappers; mutually exclusive with `--app`. |
| `--list-apps` | Authenticate, print the server’s app names, and exit without streaming. |
| `-f`/`--fullscreen` | Fullscreen on the current output (letterboxed, aspect kept). |
| `-g`/`--grab` | Start with the input grab on (same as `Ctrl+Alt+G`). |
| `--native` / `--set-mode WxH[@R]` | Ask the server to change its output resolution. |
| `--codec auto\|raw\|lossless\|h264\|h265\|av1\|lossy` | Request a codec. `lossy`/`pyrowave` selects PyroWave; `h264`/`h265`/`av1` use Vulkan Video. |
| `--fps N` | Request a capture/encoder frame-rate cap for the session (0 = server default). |
| `--bitrate MBPS` | Request the stream bitrate target in Mbit/s (H.264 target / lossy bitstream budget; 0 = server default). |
| `--frame-pacing auto\|latency\|balanced\|cap-fps\|smoothness` | Moonlight-style server frame pacing for the session. |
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

Auth is **required for native sessions**. On first run the server generates a
long-term X25519 key (`~/.config/arsa/host.key`) and only admits clients listed
in `~/.config/arsa/authorized_clients` (one `<name> <64-hex key>` per line; the
key is the last token, so the display name may contain spaces).
**Pairing is automatic**: the first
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

The **browser endpoint has its own standalone pairing**: the first visit asks
for a one-time PIN printed in the server log, then stores a random browser
token in an `HttpOnly` cookie (only its SHA-256 hash is kept in
`~/.config/arsa/authorized_browsers`). Pairing requires HTTPS or localhost and
is rate-limited by attempts/TTL. It is separate from the native Noise/SPAKE2
identity. With `--web-control`, Mandala can instead redeem a one-time launch
grant using the controller token at `~/.local/share/arsa/controller_token`
(see the browser section above). The built-in listener is still plain HTTP;
terminate TLS in a reverse proxy before exposing it beyond localhost.

**Shortcut:** `Ctrl+Alt+G` (or `-g` at startup) grabs keyboard+mouse for the
remote side — the local compositor's own shortcuts (Alt+F4, Alt+Tab, …) are
forwarded too. `Ctrl+Alt+G` again is the only way to give control back. In the
browser, the same shortcut captures/releases pointer lock and updates the
bottom-right controls.

## Supported combinations

| Server capture | Server input | Client | Notes |
| --- | --- | --- | --- |
| `--source drm` (host KMS) | `--input uinput` | `--output vk` (Wayland) | The main configuration. Needs `CAP_SYS_ADMIN`. |
| `--source drm` | `--input uinput` | `--output none --dump` | Headless/debug. |
| `--source qemu` | `--input qemu` | `--output vk` | Guest over QEMU's D-Bus display. |
| `--source qemu` | `--input qemu` | `--output none` | Guest, headless. |
| `--source portal` | `--input uinput` | `--output vk` | Compositor capture (no root). |
| `--source drm\|qemu\|portal` | paired input | `--web` + browser | H.264/WebCodecs only, PIN-paired browser, no TLS on listener; exclusive with native. Chrome/Chromium recommended. |
| `--source drm\|qemu\|portal` | paired input | Android app (TCP) | H.264/MediaCodec only; PIN pairing; desktop/apps; phone/tablet/TV. |

Transport, codec, and presenter are independent axes:

- **Transport** — `rdma` requires a RoCE-capable NIC + routable GID on *both*
  ends; `tcp` works anywhere; `auto` picks RDMA when both sides advertise it.
- **Codec** — `raw` and `lossless` work with any native client. `lossy`/`pyrowave`
  needs `libpyrowave-shared.so` on both ends. `h264`/`h265`/`av1` need matching
  Vulkan Video encode support on the server and decode support on the native
  client. The browser client always uses H.264 all-intra.
- **Presenter** — `vk` needs a Wayland compositor with Vulkan; `none` is headless.
  `--web` is the browser presenter and needs a WebCodecs-capable browser.
- **App selection** — Sunshine `--app`/`--list-apps` applies to native sessions,
  and browser sessions can launch `/?app=NAME` or `/ws?app=NAME` when `--apps`
  is configured; `/apps` lists the catalog. Native `--game lutris:<slug>` /
  `--game steam:<appid>` and browser `?source=...&key=...` use the built-in
  game launchers without an `apps.json` entry.
- **Resolution control** — the server's compositor must be **Hyprland**
  (`hyprctl`) or **KDE/KWin** (`kscreen-doctor`) for `--native`/`--set-mode`
  to do anything; otherwise the request is reported as failed and the session
  runs at the server's current resolution. Browser resolution selection uses the
  same best-effort mode request before acquiring the media backend.
- **GPUs** — the server capture path was developed and tested on NVIDIA
  (KMS + Vulkan dmabuf import); a `plain` materializer handles host-linear
  scanouts. The client presenter uses Vulkan (host-buffer upload for raw/lossless,
  PyroWave Vulkan planes for lossy); EGL/GL is not used.

## Documentation

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — design and architecture:
  the data path, capture sources, transport/protocol, web mode, Sunshine app
  sessions, codecs, presenter, input, and display-mode control.
- [`docs/DEBUG.md`](docs/DEBUG.md) — debugging and performance: the native and
  browser metrics models, browser performance, the capture-sync/handover
  investigation, measured numbers, and troubleshooting.

## License

See the repository for license information.

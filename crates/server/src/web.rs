//! Phase-2 browser video endpoint: H.264 all-intra over WebSocket + WebCodecs.
//!
//! This is a transport adapter only. Capture/encode/audio/input live in the
//! single `MediaBackend` owned by the server; a browser WebSocket acquires a
//! `MediaLease`, drains the latest encoded frame, and releases it on close.

use std::collections::HashSet;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::fd::AsRawFd;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use rdma_display_codec::Codec;
use rdma_display_pipeline::{ActiveConsumer, MediaBackend, MediaConfig};
use rdma_display_proto::InputEvent;

use crate::apps::{AppCatalog, AppEntry, AppProcess};

struct WebConfig {
    codec: String,
    width: u32,
    height: u32,
    description: Vec<u8>,
}

/// Bind the browser endpoint. No capture/encode is started here; a `/ws`
/// connection acquires the shared backend. This keeps an idle `--web` server
/// from holding the capture/encoder/audio resources and lets a native client
/// use them while no browser is connected.
pub fn run_web(
    listen: &str,
    backend: Arc<MediaBackend>,
    app_catalog: Option<AppCatalog>,
    app_kill_grace: Duration,
) -> Result<()> {
    let listener = TcpListener::bind(listen).with_context(|| format!("bind web {listen}"))?;
    log::info!("[web] HTTP/WebSocket listening on {listen}");
    for stream in listener.incoming() {
        let Ok(stream) = stream else { continue };
        let _ = stream.set_nodelay(true);
        let backend = backend.clone();
        let app_catalog = app_catalog.clone();
        if let Err(e) = std::thread::Builder::new()
            .name("web-conn".into())
            .spawn(move || {
                let mut stream = stream;
                if let Err(e) = handle_http(
                    &mut stream,
                    &backend,
                    app_catalog.as_ref(),
                    app_kill_grace,
                ) {
                    log::debug!("[web] connection ended: {e:#}");
                }
            })
        {
            log::warn!("[web] connection thread failed: {e}");
        }
    }
    Ok(())
}

impl WebConfig {
    fn from_h264(header: &[u8], width: u32, height: u32) -> Result<Self> {
        let nals = annexb_nals(header);
        let sps = nals
            .iter()
            .find(|n| n.len() >= 4 && n[0] & 0x1f == 7)
            .context("H.264 header has no SPS")?;
        let pps = nals
            .iter()
            .find(|n| n.len() >= 2 && n[0] & 0x1f == 8)
            .context("H.264 header has no PPS")?;
        let mut d = Vec::with_capacity(8 + sps.len() + pps.len());
        d.extend_from_slice(&[1, sps[1], sps[2], sps[3], 0xff, 0xe1]);
        d.extend_from_slice(&(sps.len() as u16).to_be_bytes());
        d.extend_from_slice(sps);
        d.push(1);
        d.extend_from_slice(&(pps.len() as u16).to_be_bytes());
        d.extend_from_slice(pps);
        Ok(Self {
            codec: format!("avc1.{:02X}{:02X}{:02X}", sps[1], sps[2], sps[3]),
            width,
            height,
            description: d,
        })
    }
}

fn handle_http(
    stream: &mut TcpStream,
    backend: &Arc<MediaBackend>,
    app_catalog: Option<&AppCatalog>,
    app_kill_grace: Duration,
) -> Result<()> {
    let mut buf = Vec::with_capacity(8192);
    let mut chunk = [0u8; 2048];
    stream.set_read_timeout(Some(Duration::from_secs(10)))?;
    loop {
        let n = stream.read(&mut chunk)?;
        if n == 0 {
            return Ok(());
        }
        buf.extend_from_slice(&chunk[..n]);
        if buf.windows(4).any(|w| w == b"\r\n\r\n") || buf.len() > 64 * 1024 {
            break;
        }
    }
    let req = String::from_utf8_lossy(&buf);
    let mut lines = req.lines();
    let first = lines.next().unwrap_or("");
    let target = first.split_whitespace().nth(1).unwrap_or("/");
    let (path, query) = target.split_once('?').unwrap_or((target, ""));
    log::info!("[web] HTTP request {target}");
    if path == "/" || path == "/index.html" {
        let body = INDEX_HTML.as_bytes();
        write!(
            stream,
            "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nCache-Control: no-store\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        )?;
        stream.write_all(body)?;
        return Ok(());
    }
    if path == "/apps" {
        let names = app_catalog.map(AppCatalog::names).unwrap_or_default();
        let body = serde_json::json!({ "apps": names }).to_string();
        write!(
            stream,
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nCache-Control: no-store\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        )?;
        stream.write_all(body.as_bytes())?;
        return Ok(());
    }
    if path != "/ws" {
        stream.write_all(
            b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
        )?;
        return Ok(());
    }
    let key = lines
        .find_map(|l| {
            l.strip_prefix("Sec-WebSocket-Key:")
                .or_else(|| l.strip_prefix("sec-websocket-key:"))
        })
        .map(str::trim)
        .context("websocket key missing")?;
    let accept = base64(&sha1(
        format!("{key}258EAFA5-E914-47DA-95CA-C5AB0DC85B11").as_bytes(),
    ));
    write!(
        stream,
        "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {accept}\r\n\r\n"
    )?;
    stream.set_nodelay(true)?;
    stream.set_write_timeout(Some(Duration::from_millis(250)))?;

    let requested_app = query_value(query, "app").filter(|s| !s.is_empty());
    let requested_source = query_value(query, "source").filter(|s| !s.is_empty());
    let requested_key = query_value(query, "key").filter(|s| !s.is_empty());
    let app_entry = match AppEntry::resolve(
        app_catalog,
        requested_app.as_deref(),
        requested_source.as_deref(),
        requested_key.as_deref(),
    ) {
        Ok(entry) => entry,
        Err(e) => {
            let _ = send_ws_error(stream, &format!("{e:#}"));
            return Ok(());
        }
    };
    let app_name = app_entry
        .as_ref()
        .map(|app| app.name.clone())
        .or_else(|| requested_app.clone())
        .or_else(|| {
            requested_source
                .as_ref()
                .zip(requested_key.as_ref())
                .map(|(source, key)| format!("{source}:{key}"))
        });

    let lease = match backend.acquire(
        ActiveConsumer::Browser,
        MediaConfig {
            codec: Codec::H264,
            connector: None,
            rumble: rdma_display_proto::gamepad::RumbleHub::new(),
        },
    ) {
        Ok(lease) => lease,
        Err(e) => {
            let _ = send_ws_error(stream, &format!("{e}"));
            return Ok(());
        }
    };
    // Detect a closed tab even when the display is static and no video or
    // audio frame needs to be written. The read side sees the WebSocket close
    // frame / TCP FIN; the writer loop polls this flag.
    // The HTTP request phase used a read timeout so a silent client could not
    // stall the listener. The WebSocket read thread must block normally until
    // the browser sends input or closes the socket; keeping the 10 s timeout
    // here made an idle but healthy tab look disconnected every 10 seconds.
    stream.set_read_timeout(None)?;

    let mut app_process = match app_entry.as_ref() {
        Some(entry) => match AppProcess::spawn(entry, app_kill_grace) {
            Ok(process) => process,
            Err(e) => {
                let _ = send_ws_error(stream, &format!("launch {:?}: {e:#}", entry.name));
                return Ok(());
            }
        },
        None => None,
    };

    let closed = Arc::new(AtomicBool::new(false));
    if let Ok(mut reader) = stream.try_clone() {
        let input = lease.input_sender();
        let closed = closed.clone();
        std::thread::spawn(move || read_client_frames(&mut reader, input, closed));
    }

    // The backend starts encoding immediately on acquire; wait for the first
    // access unit so the WebCodecs description is available.
    let deadline = Instant::now() + Duration::from_secs(10);
    let (mut last_seq, packet) = loop {
        if let Some(code) = app_process.as_mut().and_then(AppProcess::poll) {
            let _ = send_ended(stream, app_name.as_deref(), "app-exited", Some(code));
            return Ok(());
        }
        if closed.load(Ordering::SeqCst) {
            return Ok(());
        }
        if let Some(frame) = lease.wait_video(0, Duration::from_millis(100)) {
            break frame;
        }
        if Instant::now() >= deadline {
            let _ = send_ws_error(stream, "no captured frame");
            return Ok(());
        }
    };
    let mut config = WebConfig::from_h264(&packet.parameter_sets, packet.width, packet.height)?;
    let mut parameter_sets = packet.parameter_sets.clone();
    log::info!(
        "[web] H.264 {}x{} description {} bytes",
        packet.width,
        packet.height,
        config.description.len()
    );
    let audio = lease.audio_mailbox();
    send_config(stream, &config, audio.is_some())?;

    // Send the frame used to build the config, then only newer frames.
    if websocket_writable(stream) {
        send_video(stream, &packet)?;
    }
    loop {
        if let Some(code) = app_process.as_mut().and_then(AppProcess::poll) {
            let _ = send_ended(stream, app_name.as_deref(), "app-exited", Some(code));
            return Ok(());
        }
        if closed.load(Ordering::SeqCst) {
            return Ok(());
        }
        let writable = websocket_writable(stream);
        if writable {
            if let Some(pcm) = audio.as_ref().and_then(drain_audio) {
                if send_audio(stream, &pcm).is_err() {
                    return Ok(());
                }
            }
        }
        if let Some((seq, packet)) = lease.wait_video(last_seq, Duration::from_millis(20)) {
            // Always advance: a frame skipped because the socket is not
            // writable is stale and must be dropped, not queued.
            last_seq = seq;
            if packet.parameter_sets != parameter_sets
                || packet.width != config.width
                || packet.height != config.height
            {
                let next = WebConfig::from_h264(
                    &packet.parameter_sets,
                    packet.width,
                    packet.height,
                )?;
                parameter_sets = packet.parameter_sets.clone();
                config = next;
                log::info!(
                    "[web] reconfig H.264 {}x{} description {} bytes",
                    config.width,
                    config.height,
                    config.description.len()
                );
                send_config(stream, &config, audio.is_some())?;
            }
            if writable && send_video(stream, &packet).is_err() {
                return Ok(());
            }
        }
    }
}

fn send_config(stream: &mut TcpStream, config: &WebConfig, audio: bool) -> std::io::Result<()> {
    let json = serde_json::json!({
        "type": "config",
        "codec": config.codec,
        "width": config.width,
        "height": config.height,
        "description": base64(&config.description),
        "audio": if audio { serde_json::json!({"rate": rdma_display_audio::wire::RATE, "channels": rdma_display_audio::wire::CHANNELS}) } else { serde_json::Value::Null },
    });
    send_ws(stream, 1, json.to_string().as_bytes())
}

fn send_ws_error(stream: &mut TcpStream, message: &str) -> std::io::Result<()> {
    let json = serde_json::json!({ "type": "error", "message": message });
    send_ws(stream, 1, json.to_string().as_bytes())?;
    send_ws_close(stream, 1011, "server error")
}

fn send_ended(
    stream: &mut TcpStream,
    app: Option<&str>,
    reason: &str,
    code: Option<i32>,
) -> std::io::Result<()> {
    let json = serde_json::json!({
        "type": "ended",
        "reason": reason,
        "app": app,
        "code": code,
    });
    send_ws(stream, 1, json.to_string().as_bytes())?;
    send_ws_close(stream, 1000, reason)
}

fn send_ws_close(stream: &mut TcpStream, code: u16, reason: &str) -> std::io::Result<()> {
    let mut payload = Vec::with_capacity(2 + reason.len());
    payload.extend_from_slice(&code.to_be_bytes());
    payload.extend_from_slice(reason.as_bytes());
    send_ws(stream, 8, &payload)
}

fn websocket_writable(stream: &TcpStream) -> bool {
    let mut pfd = libc::pollfd {
        fd: stream.as_raw_fd(),
        events: libc::POLLOUT,
        revents: 0,
    };
    let n = unsafe { libc::poll(&mut pfd, 1, 0) };
    n > 0 && (pfd.revents & (libc::POLLOUT | libc::POLLERR | libc::POLLHUP)) != 0
}

fn send_video(
    stream: &mut TcpStream,
    packet: &rdma_display_pipeline::EncodedVideo,
) -> std::io::Result<()> {
    let avcc = annexb_to_avcc(&packet.data);
    let mut frame = Vec::with_capacity(9 + avcc.len());
    frame.push(0);
    frame.extend_from_slice(&packet.timestamp_us.to_le_bytes());
    frame.extend_from_slice(&avcc);
    send_ws(stream, 2, &frame)
}

/// Drain everything the capture side has queued, up to an 8-packet (40 ms)
/// batch. Draining one packet per video frame was not enough: capture produces
/// 200 packets/s while the video loop runs at ~60 Hz, so most audio was
/// dropped and the browser received a stuttering subset. A bounded batch also
/// caps the work done between video frames.
fn drain_audio(mailbox: &rdma_display_audio::capture::Mailbox) -> Option<(u64, Vec<u8>)> {
    const MAX_BATCH: usize = 8;
    let cap = MAX_BATCH * rdma_display_audio::wire::PACKET_BYTES;
    let mut stamp_us = 0u64;
    let mut pcm = Vec::with_capacity(cap);
    while pcm.len() < cap {
        let Some(pkt) = mailbox.take_wait(Duration::ZERO) else {
            break;
        };
        if pcm.is_empty() {
            stamp_us = pkt.host_unix_us;
        }
        pcm.extend_from_slice(&pkt.data);
    }
    if pcm.is_empty() {
        None
    } else {
        Some((stamp_us, pcm))
    }
}

fn audio_frame(stamp_us: u64, pcm: &[u8]) -> Vec<u8> {
    let mut frame = Vec::with_capacity(9 + pcm.len());
    frame.push(1);
    frame.extend_from_slice(&stamp_us.to_le_bytes());
    frame.extend_from_slice(pcm);
    frame
}

fn send_audio(stream: &mut TcpStream, audio: &(u64, Vec<u8>)) -> std::io::Result<()> {
    send_ws(stream, 2, &audio_frame(audio.0, &audio.1))
}

fn read_client_frames(
    stream: &mut TcpStream,
    input: Option<mpsc::Sender<InputEvent>>,
    closed: Arc<AtomicBool>,
) {
    let mut state = WebInputState {
        input,
        keys: HashSet::new(),
        buttons: HashSet::new(),
        gp_buttons: HashSet::new(),
        gp_axes: HashSet::new(),
        closed,
    };
    loop {
        let mut h = [0u8; 2];
        if stream.read_exact(&mut h).is_err() {
            return;
        }
        let opcode = h[0] & 0x0f;
        let masked = h[1] & 0x80 != 0;
        let mut len = (h[1] & 0x7f) as u64;
        if len == 126 {
            let mut b = [0u8; 2];
            if stream.read_exact(&mut b).is_err() {
                return;
            }
            len = u16::from_be_bytes(b) as u64;
        } else if len == 127 {
            let mut b = [0u8; 8];
            if stream.read_exact(&mut b).is_err() {
                return;
            }
            len = u64::from_be_bytes(b);
        }
        if len > 64 * 1024 {
            return;
        }
        let mut mask = [0u8; 4];
        if masked && stream.read_exact(&mut mask).is_err() {
            return;
        }
        let mut p = vec![0u8; len as usize];
        if stream.read_exact(&mut p).is_err() {
            return;
        }
        if masked {
            for (i, b) in p.iter_mut().enumerate() {
                *b ^= mask[i % 4];
            }
        }
        if opcode == 8 {
            return;
        }
        if opcode == 1 {
            match parse_input_json(&p) {
                Ok(Some(ev)) => state.apply(ev),
                Ok(None) => {}
                Err(e) => log::debug!("[web] ignoring malformed input message: {e:#}"),
            }
        }
    }
}

struct WebInputState {
    input: Option<mpsc::Sender<InputEvent>>,
    keys: HashSet<u32>,
    buttons: HashSet<u32>,
    gp_buttons: HashSet<(u32, u32)>,
    gp_axes: HashSet<(u32, u32)>,
    closed: Arc<AtomicBool>,
}

impl WebInputState {
    fn apply(&mut self, ev: InputEvent) {
        match &ev {
            InputEvent::Key { code, down } => {
                if *down {
                    self.keys.insert(*code);
                } else {
                    self.keys.remove(code);
                }
            }
            InputEvent::Btn { button, down } => {
                if *down {
                    self.buttons.insert(*button);
                } else {
                    self.buttons.remove(button);
                }
            }
            InputEvent::GamepadBtn { slot, code, down } => {
                if *down {
                    self.gp_buttons.insert((*slot, *code));
                } else {
                    self.gp_buttons.remove(&(*slot, *code));
                }
            }
            InputEvent::GamepadAxis { slot, code, .. } => {
                self.gp_axes.insert((*slot, *code));
            }
            _ => {}
        }
        if let Some(tx) = self.input.as_ref() {
            let _ = tx.send(ev);
        }
    }
}

impl Drop for WebInputState {
    fn drop(&mut self) {
        // Browser disconnects (tab close, network loss) must not leave a key
        // or mouse button stuck in the injected uinput device.
        if let Some(tx) = self.input.as_ref() {
            for code in self.keys.drain() {
                let _ = tx.send(InputEvent::Key { code, down: false });
            }
            for button in self.buttons.drain() {
                let _ = tx.send(InputEvent::Btn { button, down: false });
            }
            for (slot, code) in self.gp_buttons.drain() {
                let _ = tx.send(InputEvent::GamepadBtn {
                    slot,
                    code,
                    down: false,
                });
            }
            for (slot, code) in self.gp_axes.drain() {
                let _ = tx.send(InputEvent::GamepadAxis {
                    slot,
                    code,
                    value: 0,
                });
            }
        }
        self.closed.store(true, Ordering::SeqCst);
    }
}

fn parse_input_json(data: &[u8]) -> Result<Option<InputEvent>> {
    let v: serde_json::Value = serde_json::from_slice(data)?;
    let t = v.get("t").and_then(|v| v.as_str()).unwrap_or("");
    let ev = match t {
        "key" => {
            let raw_code = v.get("code").and_then(|v| v.as_str()).unwrap_or("");
            let down = v.get("down").and_then(|v| v.as_bool()).unwrap_or(false);
            log::debug!("[web] key {raw_code:?} down={down}");
            let code = js_key_to_linux(raw_code);
            match code {
                Some(c) => InputEvent::Key { code: c, down },
                None => {
                    log::debug!("[web] no keymap for {raw_code:?}");
                    return Ok(None);
                }
            }
        }
        "btn" => InputEvent::Btn {
            button: v.get("button").and_then(|v| v.as_u64()).unwrap_or(0) as u32,
            down: v.get("down").and_then(|v| v.as_bool()).unwrap_or(false),
        },
        "gpbtn" => {
            let slot = v.get("slot").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
            if slot > 7 {
                return Ok(None);
            }
            let code = v.get("code").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
            if !rdma_display_proto::gamepad::is_button(code) {
                return Ok(None);
            }
            InputEvent::GamepadBtn {
                slot,
                code,
                down: v.get("down").and_then(|v| v.as_bool()).unwrap_or(false),
            }
        }
        "gpaxis" => {
            let slot = v.get("slot").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
            if slot > 7 {
                return Ok(None);
            }
            let code = v.get("code").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
            if !rdma_display_proto::gamepad::is_axis(code) {
                return Ok(None);
            }
            let value = v.get("value").and_then(|v| v.as_i64()).unwrap_or(0);
            InputEvent::GamepadAxis {
                slot,
                code,
                value: value.clamp(i32::MIN as i64, i32::MAX as i64) as i32,
            }
        }
        "abs" => InputEvent::Abs {
            x: v.get("x").and_then(|v| v.as_u64()).unwrap_or(0) as u32,
            y: v.get("y").and_then(|v| v.as_u64()).unwrap_or(0) as u32,
        },
        "rel" => InputEvent::Rel {
            dx: v.get("dx").and_then(|v| v.as_i64()).unwrap_or(0) as i32,
            dy: v.get("dy").and_then(|v| v.as_i64()).unwrap_or(0) as i32,
        },
        _ => return Ok(None),
    };
    Ok(Some(ev))
}

fn js_key_to_linux(code: &str) -> Option<u32> {
    let c = match code {
        "Escape" => 1,
        "Digit1" => 2,
        "Digit2" => 3,
        "Digit3" => 4,
        "Digit4" => 5,
        "Digit5" => 6,
        "Digit6" => 7,
        "Digit7" => 8,
        "Digit8" => 9,
        "Digit9" => 10,
        "Digit0" => 11,
        "Minus" => 12,
        "Equal" => 13,
        "Backspace" => 14,
        "Tab" => 15,
        "KeyQ" => 16,
        "KeyW" => 17,
        "KeyE" => 18,
        "KeyR" => 19,
        "KeyT" => 20,
        "KeyY" => 21,
        "KeyU" => 22,
        "KeyI" => 23,
        "KeyO" => 24,
        "KeyP" => 25,
        "BracketLeft" => 26,
        "BracketRight" => 27,
        "Enter" => 28,
        "ControlLeft" => 29,
        "ControlRight" => 97,
        "KeyA" => 30,
        "KeyS" => 31,
        "KeyD" => 32,
        "KeyF" => 33,
        "KeyG" => 34,
        "KeyH" => 35,
        "KeyJ" => 36,
        "KeyK" => 37,
        "KeyL" => 38,
        "Semicolon" => 39,
        "Quote" => 40,
        "Backquote" => 41,
        "ShiftLeft" => 42,
        "Backslash" => 43,
        "KeyZ" => 44,
        "KeyX" => 45,
        "KeyC" => 46,
        "KeyV" => 47,
        "KeyB" => 48,
        "KeyN" => 49,
        "KeyM" => 50,
        "Comma" => 51,
        "Period" => 52,
        "Slash" => 53,
        "ShiftRight" => 54,
        "NumpadMultiply" => 55,
        "AltLeft" => 56,
        "AltRight" => 100,
        "Space" => 57,
        "CapsLock" => 58,
        "F1" => 59,
        "F2" => 60,
        "F3" => 61,
        "F4" => 62,
        "F5" => 63,
        "F6" => 64,
        "F7" => 65,
        "F8" => 66,
        "F9" => 67,
        "F10" => 68,
        "F11" => 87,
        "F12" => 88,
        "PrintScreen" => 99,
        "ScrollLock" => 70,
        "Pause" => 119,
        "Insert" => 110,
        "Home" => 102,
        "PageUp" => 104,
        "Delete" => 111,
        "End" => 107,
        "PageDown" => 109,
        "ArrowRight" => 106,
        "ArrowLeft" => 105,
        "ArrowDown" => 108,
        "ArrowUp" => 103,
        "NumLock" => 69,
        "NumpadDivide" => 98,
        "NumpadSubtract" => 74,
        "NumpadAdd" => 78,
        "NumpadEnter" => 96,
        "NumpadDecimal" => 83,
        "Numpad0" => 82,
        "Numpad1" => 79,
        "Numpad2" => 80,
        "Numpad3" => 81,
        "Numpad4" => 75,
        "Numpad5" => 76,
        "Numpad6" => 77,
        "Numpad7" => 71,
        "Numpad8" => 72,
        "Numpad9" => 73,
        "MetaLeft" => 125,
        "MetaRight" => 126,
        _ => return None,
    };
    rdma_display_proto::keymap::linux_to_qnum(c)
}

fn query_value(query: &str, key: &str) -> Option<String> {
    for pair in query.split('&') {
        let (name, value) = pair.split_once('=').unwrap_or((pair, ""));
        if percent_decode(name) == key {
            return Some(percent_decode(value));
        }
    }
    None
}

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b'%' if i + 2 < bytes.len() => {
                match (hex_digit(bytes[i + 1]), hex_digit(bytes[i + 2])) {
                    (Some(hi), Some(lo)) => {
                        out.push((hi << 4) | lo);
                        i += 3;
                    }
                    _ => {
                        out.push(bytes[i]);
                        i += 1;
                    }
                }
            }
            byte => {
                out.push(byte);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_digit(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

fn send_ws(stream: &mut TcpStream, opcode: u8, payload: &[u8]) -> std::io::Result<()> {
    let mut frame = Vec::with_capacity(10 + payload.len());
    frame.push(0x80 | opcode);
    match payload.len() {
        0..=125 => frame.push(payload.len() as u8),
        126..=65535 => {
            frame.push(126);
            frame.extend_from_slice(&(payload.len() as u16).to_be_bytes());
        }
        _ => {
            frame.push(127);
            frame.extend_from_slice(&(payload.len() as u64).to_be_bytes());
        }
    }
    frame.extend_from_slice(payload);
    stream.write_all(&frame)
}

fn annexb_nals(data: &[u8]) -> Vec<&[u8]> {
    let mut starts: Vec<(usize, usize)> = Vec::new();
    let mut i = 0;
    while i < data.len() {
        if i + 4 <= data.len() && data[i..i + 4] == [0, 0, 0, 1] {
            starts.push((i + 4, i));
            i += 4;
        } else if i + 3 <= data.len() && data[i..i + 3] == [0, 0, 1] {
            starts.push((i + 3, i));
            i += 3;
        } else {
            i += 1;
        }
    }
    let mut out = Vec::new();
    for (k, &(s, _)) in starts.iter().enumerate() {
        let e = starts
            .get(k + 1)
            .map(|(_, code)| *code)
            .unwrap_or(data.len());
        if e > s {
            out.push(&data[s..e]);
        }
    }
    out
}

fn annexb_to_avcc(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() + 32);
    for nal in annexb_nals(data) {
        out.extend_from_slice(&(nal.len() as u32).to_be_bytes());
        out.extend_from_slice(nal);
    }
    if out.is_empty() {
        out.extend_from_slice(data);
    }
    out
}

fn sha1(data: &[u8]) -> [u8; 20] {
    let mut h = [
        0x67452301u32,
        0xefcdab89,
        0x98badcfe,
        0x10325476,
        0xc3d2e1f0,
    ];
    let mut msg = data.to_vec();
    let bits = (msg.len() as u64) * 8;
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bits.to_be_bytes());
    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 80];
        for i in 0..16 {
            w[i] = u32::from_be_bytes(chunk[i * 4..i * 4 + 4].try_into().unwrap());
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }
        let (mut a, mut b, mut c, mut d, mut e) = (h[0], h[1], h[2], h[3], h[4]);
        for (i, &wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | ((!b) & d), 0x5a827999),
                20..=39 => (b ^ c ^ d, 0x6ed9eba1),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8f1bbcdc),
                _ => (b ^ c ^ d, 0xca62c1d6),
            };
            let t = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(wi);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = t;
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
    }
    let mut out = [0u8; 20];
    for (i, v) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&v.to_be_bytes());
    }
    out
}

fn base64(data: &[u8]) -> String {
    const A: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity((data.len() + 2) / 3 * 4);
    for c in data.chunks(3) {
        let n = ((c[0] as u32) << 16)
            | ((c.get(1).copied().unwrap_or(0) as u32) << 8)
            | c.get(2).copied().unwrap_or(0) as u32;
        out.push(A[((n >> 18) & 63) as usize] as char);
        out.push(A[((n >> 12) & 63) as usize] as char);
        out.push(if c.len() > 1 {
            A[((n >> 6) & 63) as usize] as char
        } else {
            '='
        });
        out.push(if c.len() > 2 {
            A[(n & 63) as usize] as char
        } else {
            '='
        });
    }
    out
}

const INDEX_HTML: &str = r#"<!doctype html><html><head><meta charset="utf-8"><title>arsa web</title>
<style>
html,body{margin:0;background:#000;color:#e8e8e8;font:12px system-ui,sans-serif;height:100%;overflow:hidden}
canvas{display:block;width:100vw;height:100vh;object-fit:contain;background:#000}
#s{position:fixed;left:50%;bottom:64px;transform:translateX(-50%);max-width:80vw;padding:8px 12px;border-radius:8px;background:rgba(10,10,10,.82);border:1px solid rgba(255,255,255,.14);color:#ddd;opacity:0;transition:opacity .18s;pointer-events:none;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;z-index:30}
#s.show{opacity:1}
#s.err{color:#ffb4b4;border-color:rgba(255,90,90,.5)}
#ui{position:fixed;right:14px;bottom:14px;display:flex;gap:6px;z-index:20;opacity:.94;transition:opacity .15s}
#ui.off{opacity:0;pointer-events:none}
#ui button{appearance:none;border:1px solid rgba(255,255,255,.16);background:rgba(15,15,15,.72);color:#e9e9e9;border-radius:8px;padding:7px 10px;font:600 11px/1 system-ui,sans-serif;letter-spacing:.02em;backdrop-filter:blur(8px);cursor:pointer}
#ui button:hover{background:rgba(40,40,40,.86);border-color:rgba(255,255,255,.3)}
#ui button.on{background:rgba(70,120,200,.55);border-color:rgba(140,190,255,.7)}
#m{position:fixed;left:12px;top:12px;margin:0;padding:9px 12px;border-radius:8px;background:rgba(8,8,8,.74);border:1px solid rgba(255,255,255,.14);color:#d8f0d8;font:11px/1.45 ui-monospace,SFMono-Regular,Consolas,monospace;white-space:pre;pointer-events:none;z-index:15;display:none;backdrop-filter:blur(8px)}
#m.show{display:block}
</style>
</head><body>
<canvas id="c" tabindex="0"></canvas>
<div id="s" class="show">connecting…</div>
<div id="m"></div>
<div id="ui">
 <button id="bcap" title="Capture / release mouse and keyboard (Ctrl+Alt+G)">Capture</button>
 <button id="bfs" title="Fullscreen (Ctrl+Alt+F)">Fullscreen</button>
 <button id="bst" title="Metrics (Ctrl+Alt+M)">Metrics</button>
 <button id="bau" title="Mute / unmute audio (Ctrl+Alt+A)">Audio</button>
 <button id="bend" title="End session (Ctrl+Alt+Q)">End</button>
</div>
<script>
const c=document.getElementById('c'),x=c.getContext('2d'),s=document.getElementById('s'),m=document.getElementById('m'),ui=document.getElementById('ui');
const bcap=document.getElementById('bcap'),bfs=document.getElementById('bfs'),bst=document.getElementById('bst'),bau=document.getElementById('bau'),bend=document.getElementById('bend');
const params=new URLSearchParams(location.search);
const appName=params.get('app')||((params.get('source')&&params.get('key'))?params.get('source')+':'+params.get('key'):'');
const rawReturn=params.get('return')||'';
let returnUrl='';
if(rawReturn){try{const u=new URL(rawReturn,location.href);if(u.protocol==='http:'||u.protocol==='https:')returnUrl=u.href}catch(_){}}
const goReturn=()=>{if(returnUrl)location.replace(returnUrl)};
if(appName){document.title='arsa web — '+appName;s.textContent='launching '+appName+'…'}
const ws=new WebSocket((location.protocol==='https:'?'wss://':'ws://')+location.host+'/ws'+location.search);
ws.binaryType='arraybuffer';
let dec=null,cfg=null,audioCtx=null,audioNode=null,gainNode=null,audioPending=[],muted=false,metricsOn=false,ended=false,captureOn=false,lastError='';
let framesTotal=0,statFrames=0,statBytes=0,lastStats=performance.now(),fps=0,rxKbps=0,decodeMs=0,statusTimer=0;
function status(text,sticky=false,err=false){
 s.textContent=text;s.classList.toggle('err',!!err);s.classList.add('show');
 clearTimeout(statusTimer);if(!sticky)statusTimer=setTimeout(()=>s.classList.remove('show'),2400);
}
const b64=v=>Uint8Array.from(atob(v),b=>b.charCodeAt(0));
const send=o=>{if(ws.readyState===1)ws.send(JSON.stringify(o))};
const keysDown=new Set(),suppressed=new Set();
const key=(code,down,e)=>{
 if(e){
  if(!e.shiftKey){send({t:'key',code:'ShiftLeft',down:false});send({t:'key',code:'ShiftRight',down:false})}
  if(!e.ctrlKey){send({t:'key',code:'ControlLeft',down:false});send({t:'key',code:'ControlRight',down:false})}
  if(!e.altKey){send({t:'key',code:'AltLeft',down:false});send({t:'key',code:'AltRight',down:false})}
  if(!e.metaKey){send({t:'key',code:'MetaLeft',down:false});send({t:'key',code:'MetaRight',down:false})}
 }
 if(down)keysDown.add(code);else keysDown.delete(code);send({t:'key',code,down});
};
const keyCode=e=>e.code||(e.key&&e.key.length===1?'Key'+e.key.toUpperCase():e.key);
const releaseKeys=()=>{for(const code of keysDown)send({t:'key',code,down:false});keysDown.clear();suppressed.clear();releaseGamepads()};
const MODS=['ShiftLeft','ShiftRight','ControlLeft','ControlRight','AltLeft','AltRight','MetaLeft','MetaRight'];
const releaseMods=()=>{for(const code of MODS){if(keysDown.has(code)){send({t:'key',code,down:false});keysDown.delete(code)}}};
const abs=e=>{if(!cfg)return;const r=c.getBoundingClientRect();const sc=Math.min(r.width/cfg.width,r.height/cfg.height);const ox=(r.width-cfg.width*sc)/2,oy=(r.height-cfg.height*sc)/2;const px=(e.clientX-r.left-ox)/sc,py=(e.clientY-r.top-oy)/sc;send({t:'abs',x:Math.max(0,Math.min(cfg.width-1,Math.round(px))),y:Math.max(0,Math.min(cfg.height-1,Math.round(py)))})};
const lockKeyboard=async()=>{try{await navigator.keyboard?.lock()}catch(_){}};
const resumeAudio=()=>{if(audioCtx&&audioCtx.state!=='running')audioCtx.resume().catch(()=>{})};

async function setCapture(on){
 if(ended||ws.readyState!==1)return;
 if(on){
  resumeAudio();
  try{await c.requestPointerLock({unadjustedMovement:true})}
  catch(_){try{await c.requestPointerLock()}catch(err){status('capture: '+err,true,true);return}}
  await lockKeyboard();
 }else{
  try{document.exitPointerLock()}catch(_){}
 }
}
async function toggleFullscreen(){
 try{
  if(document.fullscreenElement)await document.exitFullscreen();
  else await document.documentElement.requestFullscreen();
 }catch(err){status('fullscreen: '+err,true,true)}
}
function toggleMetrics(){metricsOn=!metricsOn;updateMetrics();updateControls();status(metricsOn?'metrics on':'metrics off')}
function setMuted(v){muted=v;if(gainNode)gainNode.gain.value=muted?0:1;updateControls();status(muted?'audio muted':'audio on')}
function endSession(){
 if(ended)return;ended=true;
 try{if(document.pointerLockElement)document.exitPointerLock()}catch(_){}
 try{ws.close(1000,'client ended')}catch(_){}
 try{audioNode?.disconnect()}catch(_){}
 try{audioCtx?.close()}catch(_){}
 status('ending session…',true);
 if(returnUrl)setTimeout(goReturn,150);
}
function updateControls(){
 bcap.textContent=captureOn?'Release':'Capture';bcap.classList.toggle('on',captureOn);
 bfs.textContent=document.fullscreenElement?'Windowed':'Fullscreen';
 bst.classList.toggle('on',metricsOn);
 bau.textContent=muted?'Unmute':'Audio';bau.classList.toggle('on',muted);
 ui.classList.toggle('off',captureOn);
}
function shortcut(e){
 if(!e.ctrlKey||!e.altKey||e.metaKey)return false;
 let fn=null;
 if(e.code==='KeyG')fn=()=>setCapture(!captureOn);
 else if(e.code==='KeyF')fn=toggleFullscreen;
 else if(e.code==='KeyM')fn=toggleMetrics;
 else if(e.code==='KeyA')fn=()=>setMuted(!muted);
 else if(e.code==='KeyQ')fn=endSession;
 if(!fn)return false;
 e.preventDefault();e.stopPropagation();
 if(e.repeat)return true;
 suppressed.add(e.code);releaseMods();fn();return true;
}

c.addEventListener('click',()=>{c.focus();resumeAudio();if(!captureOn)setCapture(true)});
c.addEventListener('pointermove',e=>{if(document.pointerLockElement===c)send({t:'rel',dx:e.movementX,dy:e.movementY});else abs(e)});
c.addEventListener('pointerdown',e=>{e.preventDefault();resumeAudio();send({t:'btn',button:e.button,down:true})});
c.addEventListener('pointerup',e=>{e.preventDefault();send({t:'btn',button:e.button,down:false})});
c.addEventListener('contextmenu',e=>e.preventDefault());
c.addEventListener('wheel',e=>{e.preventDefault();const b=e.deltaY<0?3:4;send({t:'btn',button:b,down:true});send({t:'btn',button:b,down:false})},{passive:false});
document.addEventListener('keydown',e=>{if(shortcut(e))return;resumeAudio();if(!cfg)return;e.preventDefault();key(keyCode(e),true,e)},{capture:true});
document.addEventListener('keyup',e=>{if(suppressed.delete(e.code)){e.preventDefault();return}if(!cfg)return;e.preventDefault();key(keyCode(e),false,e)},{capture:true});
window.addEventListener('blur',releaseKeys);
window.addEventListener('pagehide',()=>{releaseKeys();try{ws.close()}catch(_){}});
document.addEventListener('visibilitychange',()=>{if(document.hidden)releaseKeys()});
document.addEventListener('pointerlockchange',()=>{
 captureOn=document.pointerLockElement===c;
 if(!captureOn)releaseKeys();
 updateControls();
 status(captureOn?'input captured — Esc releases':'input released');
});
document.addEventListener('pointerlockerror',()=>status('pointer lock unavailable',true,true));
document.addEventListener('fullscreenchange',()=>{updateControls();if(captureOn)lockKeyboard()});

bcap.onclick=()=>setCapture(!captureOn);
bfs.onclick=toggleFullscreen;
bst.onclick=toggleMetrics;
bau.onclick=()=>setMuted(!muted);
bend.onclick=endSession;

function workletProcessor(){
 class ArsaPcm extends AudioWorkletProcessor{
  constructor(){
   super();
   const rate=sampleRate||48000;
   this.cap=Math.round(rate*2*2); this.max=Math.round(rate*2*0.25); this.target=Math.round(rate*2*0.025);
   this.cap+=this.cap&1; this.max+=this.max&1; this.target+=this.target&1;
   this.buf=new Float32Array(this.cap); this.r=0; this.w=0; this.n=0;
   this.port.onmessage=e=>{
    const d=e.data; if(!d||!d.length)return;
    const len=d.length&~1; if(!len)return;
    if(len>=this.cap){const s=len-this.cap;for(let i=0;i<this.cap;i++)this.buf[i]=d[s+i];this.r=0;this.w=0;this.n=this.cap;return}
    if(this.n+len>this.cap){const drop=this.n+len-this.cap;this.r=(this.r+drop)%this.cap;this.n-=drop}
    for(let i=0;i<len;i++){this.buf[this.w]=d[i];this.w=(this.w+1)%this.cap}
    this.n+=len;
    if(this.n>this.max){let drop=this.n-this.target;drop-=drop&1;if(drop>0){this.r=(this.r+drop)%this.cap;this.n-=drop}}
   };
  }
  process(inputs,outputs){
   const out=outputs[0],l=out[0],r=out[1]||out[0];
   for(let i=0;i<l.length;i++){
    if(this.n>=2){l[i]=this.buf[this.r];r[i]=this.buf[(this.r+1)%this.cap];this.r=(this.r+2)%this.cap;this.n-=2}
    else{l[i]=0;r[i]=0}
   }
   return true;
  }
 }
 registerProcessor('arsa-pcm',ArsaPcm);
}
async function startAudio(rate){
 try{
  audioCtx=new AudioContext({sampleRate:rate});
  const url=URL.createObjectURL(new Blob(['('+workletProcessor.toString()+')()'],{type:'application/javascript'}));
  try{await audioCtx.audioWorklet.addModule(url)}finally{URL.revokeObjectURL(url)}
  audioNode=new AudioWorkletNode(audioCtx,'arsa-pcm',{numberOfInputs:0,numberOfOutputs:1,outputChannelCount:[2]});
  gainNode=audioCtx.createGain();gainNode.gain.value=muted?0:1;
  audioNode.connect(gainNode);gainNode.connect(audioCtx.destination);
  for(const f of audioPending)audioNode.port.postMessage(f,[f.buffer]);
  audioPending.length=0;updateControls();
 }catch(err){
  status('audio: '+err,true,true);
  try{audioCtx?.close()}catch(_){}
  audioCtx=null;audioNode=null;gainNode=null;audioPending.length=0;
 }
}
function playAudio(data,stamp){
 if(!audioCtx)return;
 if(audioCtx.state==='suspended')resumeAudio();
 const a=(data.byteOffset&3)===0?data:data.slice();
 if(a.byteLength<4)return;
 const f=new Float32Array(a.buffer,a.byteOffset,a.byteLength>>2);
 if(!f.length)return;
 if(audioNode)audioNode.port.postMessage(f,[f.buffer]);
 else if(audioPending.length<64)audioPending.push(f.slice());
}
function updateMetrics(){
 if(!metricsOn){m.classList.remove('show');return}
 const now=performance.now(),dt=(now-lastStats)/1000;
 if(dt>0){fps=statFrames/dt;rxKbps=statBytes*8/1000/dt}
 statFrames=0;statBytes=0;lastStats=now;
 const res=cfg?cfg.width+'x'+cfg.height:'?',codec=cfg?cfg.codec:'?';
 const q=dec?dec.decodeQueueSize:'-';
 m.textContent='arsa web\n'+res+'  '+codec+'\nfps '+fps.toFixed(1)+'   decode '+(decodeMs?decodeMs.toFixed(2):'-')+' ms   queue '+q+'\nrx '+rxKbps.toFixed(0)+' kbps   frames '+framesTotal+'\naudio '+(audioCtx?audioCtx.state:'off')+(muted?' (muted)':'')+'\nws buffered '+(ws.bufferedAmount||0)+' B';
 m.classList.add('show');
}
setInterval(updateMetrics,500);
const GP_BTN={0:0x130,1:0x131,2:0x134,3:0x133,4:0x136,5:0x137,6:0x138,7:0x139,8:0x13a,9:0x13b,10:0x13d,11:0x13e,12:0x220,13:0x221,14:0x222,15:0x223,16:0x13c};
const GP_AXIS={0:0x00,1:0x01,2:0x03,3:0x04};
const gpPrev=new Map();
function releaseGamepads(){
 for(const [slot,st] of gpPrev){
  for(const [code,down] of st.b){if(down)send({t:'gpbtn',slot,code,down:false})}
  for(const [code,val] of st.a){if(val!==0)send({t:'gpaxis',slot,code,value:0})}
 }
 gpPrev.clear();
}
function pollGamepads(){
 if(ws.readyState!==1)return;
 const pads=navigator.getGamepads?navigator.getGamepads():[];
 const live=new Set();
 for(const gp of pads){
  if(!gp||!gp.connected)continue;
  const slot=gp.index&7;live.add(slot);
  let st=gpPrev.get(slot);if(!st){st={b:new Map(),a:new Map()};gpPrev.set(slot,st)}
  for(let i=0;i<gp.buttons.length;i++){
   const code=GP_BTN[i];if(code===undefined)continue;
   const b=gp.buttons[i];const down=!!(b&&(b.pressed||b.value>0.5));
   if(st.b.get(code)!==down){st.b.set(code,down);send({t:'gpbtn',slot,code,down})}
  }
  for(const i of Object.keys(GP_AXIS)){
   const code=GP_AXIS[i];const v=gp.axes[i]||0;
   const val=Math.max(-32768,Math.min(32767,Math.round(v*(v<0?32768:32767))));
   const old=st.a.get(code)||0;
   if(Math.abs(val-old)>=256||(val===0&&old!==0)){st.a.set(code,val);send({t:'gpaxis',slot,code,value:val})}
  }
  for(const [i,code] of [[6,0x02],[7,0x05]]){
   const b=gp.buttons[i];const val=Math.round((b?b.value:0)*255);const old=st.a.get(code)||0;
   if(Math.abs(val-old)>=4){st.a.set(code,val);send({t:'gpaxis',slot,code,value:val})}
  }
 }
 for(const [slot,st] of gpPrev){
  if(live.has(slot))continue;
  for(const [code,down] of st.b){if(down)send({t:'gpbtn',slot,code,down:false})}
  for(const [code,val] of st.a){if(val!==0)send({t:'gpaxis',slot,code,value:0})}
  gpPrev.delete(slot);
 }
}
const gpTimer=setInterval(pollGamepads,16);
ws.onmessage=async e=>{
 if(typeof e.data==='string'){
  const msg=JSON.parse(e.data);
  if(msg.type==='error'){lastError=msg.message;status(msg.message,true,true);return}
  if(msg.type==='ended'){ended=true;status((msg.app?msg.app+': ':'')+'session ended',true);if(returnUrl){location.replace(returnUrl)}return}
  cfg=msg;
  if(!('VideoDecoder' in window)){status('WebCodecs is unavailable. Use HTTPS or localhost (or Chrome --unsafely-treat-insecure-origin-as-secure), and a WebCodecs-capable browser.',true,true);return}
  try{
   try{dec?.close()}catch(_){}
   dec=new VideoDecoder({
    output:f=>{
     if(c.width!==f.displayWidth){c.width=f.displayWidth;c.height=f.displayHeight}
     x.drawImage(f,0,0);
     const lat=(performance.now()*1000-f.timestamp)/1000;
     if(lat>=0&&lat<1000)decodeMs=decodeMs?decodeMs*0.9+lat*0.1:lat;
     f.close();statFrames++;framesTotal++;
    },
    error:err=>status('decoder: '+err,true,true)
   });
   dec.configure({codec:cfg.codec,description:b64(cfg.description),codedWidth:cfg.width,codedHeight:cfg.height,optimizeForLatency:true,hardwareAcceleration:'prefer-hardware'});
   status('connected '+cfg.codec);
  }catch(err){status('WebCodecs: '+err,true,true)}
  if(cfg.audio&&!audioCtx)startAudio(cfg.audio.rate);
 }else{
  const all=new Uint8Array(e.data);if(all.length<9)return;
  statBytes+=all.byteLength;
  const kind=all[0];
  const stamp=Number(new DataView(all.buffer,all.byteOffset+1,8).getBigUint64(0,true));
  const data=all.subarray(9);
  if(kind===0){if(!dec)return;dec.decode(new EncodedVideoChunk({type:'key',timestamp:Math.round(performance.now()*1000),data}))}
  else if(kind===1){try{playAudio(data,stamp)}catch(err){status('audio: '+err,true,true)}}
 }
};
ws.onerror=()=>status('connection error',true,true);
ws.onclose=()=>{
 clearInterval(gpTimer);releaseKeys();
 try{if(document.pointerLockElement)document.exitPointerLock()}catch(_){}
 try{audioNode?.disconnect()}catch(_){}
 try{audioCtx?.close()}catch(_){}
 const wasEnded=ended;
 if(!ended){ended=true;status('connection lost',true,true)}else status('session ended',true);
 if(lastError)status(lastError,true,true);
 if(returnUrl&&wasEnded){location.replace(returnUrl);return}
 if(returnUrl){bend.textContent='Back';bend.title='Return to Mandala';bend.onclick=goReturn}
 else{bend.textContent='Reload';bend.title='Reload page';bend.onclick=()=>location.reload()}
 updateControls();
};
updateControls();
</script></body></html>"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha1_known_vector() {
        assert_eq!(
            sha1(b"abc"),
            [
                0xa9, 0x99, 0x3e, 0x36, 0x47, 0x06, 0x81, 0x6a, 0xba, 0x3e, 0x25, 0x71, 0x78, 0x50,
                0xc2, 0x6c, 0x9c, 0xd0, 0xd8, 0x9d,
            ]
        );
    }

    #[test]
    fn base64_known_vector() {
        assert_eq!(base64(b"hello"), "aGVsbG8=");
    }

    #[test]
    fn query_values_are_percent_decoded() {
        assert_eq!(
            query_value("app=Steam%20Big%20Picture", "app").as_deref(),
            Some("Steam Big Picture")
        );
        assert_eq!(
            query_value("foo=1&app=Lutris+App&x=2", "app").as_deref(),
            Some("Lutris App")
        );
        assert_eq!(query_value("app=%E2%9C%93", "app").as_deref(), Some("✓"));
        assert_eq!(query_value("foo=bar", "app"), None);
        assert_eq!(query_value("app=", "app").as_deref(), Some(""));
    }

    #[test]
    fn letter_keydowns_map_to_wire_codes() {
        for (js, wire) in [("KeyL", 0x26u32), ("KeyP", 0x19)] {
            let msg = format!(r#"{{"t":"key","code":"{js}","down":true}}"#);
            match parse_input_json(msg.as_bytes()).unwrap().unwrap() {
                InputEvent::Key { code, down } => {
                    assert_eq!(code, wire, "{js}");
                    assert!(down, "{js}");
                }
                other => panic!("unexpected input event {other:?}"),
            }
        }
    }

    #[test]
    fn gamepad_messages_validate_codes() {
        match parse_input_json(
            br#"{"t":"gpbtn","slot":0,"code":304,"down":true}"#,
        )
        .unwrap()
        .unwrap()
        {
            InputEvent::GamepadBtn { slot: 0, code, down: true } => {
                assert_eq!(code, rdma_display_proto::gamepad::BTN_SOUTH);
            }
            other => panic!("unexpected gamepad event {other:?}"),
        }
        match parse_input_json(
            br#"{"t":"gpaxis","slot":1,"code":0,"value":-32768}"#,
        )
        .unwrap()
        .unwrap()
        {
            InputEvent::GamepadAxis { slot: 1, code, value } => {
                assert_eq!(code, rdma_display_proto::gamepad::ABS_X);
                assert_eq!(value, -32768);
            }
            other => panic!("unexpected gamepad event {other:?}"),
        }
        assert!(parse_input_json(br#"{"t":"gpbtn","slot":0,"code":999,"down":true}"#)
            .unwrap()
            .is_none());
        assert!(parse_input_json(br#"{"t":"gpaxis","slot":8,"code":0,"value":0}"#)
            .unwrap()
            .is_none());
    }

    #[test]
    fn dropping_web_input_releases_pressed_keys() {
        let (tx, rx) = mpsc::channel();
        let closed = Arc::new(AtomicBool::new(false));
        {
            let mut state = WebInputState {
                input: Some(tx),
                keys: HashSet::new(),
                buttons: HashSet::new(),
                gp_buttons: HashSet::new(),
                gp_axes: HashSet::new(),
                closed: closed.clone(),
            };
            state.apply(InputEvent::Key { code: 0x1d, down: true });
            state.apply(InputEvent::Btn { button: 0, down: true });
            state.apply(InputEvent::GamepadBtn {
                slot: 0,
                code: rdma_display_proto::gamepad::BTN_SOUTH,
                down: true,
            });
            state.apply(InputEvent::GamepadAxis {
                slot: 0,
                code: rdma_display_proto::gamepad::ABS_X,
                value: -1234,
            });
        }
        let mut released_key = false;
        let mut released_btn = false;
        let mut released_gp_btn = false;
        let mut released_gp_axis = false;
        while let Ok(ev) = rx.try_recv() {
            match ev {
                InputEvent::Key { code: 0x1d, down: false } => released_key = true,
                InputEvent::Btn { button: 0, down: false } => released_btn = true,
                InputEvent::GamepadBtn {
                    code: rdma_display_proto::gamepad::BTN_SOUTH,
                    down: false,
                    ..
                } => released_gp_btn = true,
                InputEvent::GamepadAxis {
                    code: rdma_display_proto::gamepad::ABS_X,
                    value: 0,
                    ..
                } => released_gp_axis = true,
                _ => {}
            }
        }
        assert!(released_key);
        assert!(released_btn);
        assert!(released_gp_btn);
        assert!(released_gp_axis);
        assert!(closed.load(Ordering::SeqCst));
    }

    #[test]
    fn audio_frame_carries_kind_and_timestamp() {
        let stamp = 0x1122_3344_5566_7788u64;
        let frame = audio_frame(stamp, &[0xaa, 0xbb]);
        assert_eq!(frame[0], 1);
        assert_eq!(&frame[1..9], &stamp.to_le_bytes());
        assert_eq!(&frame[9..], &[0xaa, 0xbb]);
    }

    #[test]
    fn h264_description_and_avcc() {
        let header = [
            0, 0, 0, 1, 0x67, 0x4d, 0x40, 0x34, 0xaa, 0, 0, 1, 0x68, 0xee,
        ];
        let cfg = WebConfig::from_h264(&header, 1920, 1080).unwrap();
        assert_eq!(cfg.codec, "avc1.4D4034");
        assert!(cfg
            .description
            .starts_with(&[1, 0x4d, 0x40, 0x34, 0xff, 0xe1, 0, 5, 0x67]));
        assert_eq!(
            annexb_to_avcc(&header),
            vec![0, 0, 0, 5, 0x67, 0x4d, 0x40, 0x34, 0xaa, 0, 0, 0, 2, 0x68, 0xee]
        );
    }
}

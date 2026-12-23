//! Phase-2 browser video endpoint: H.264 all-intra over WebSocket + WebCodecs.
//!
//! This is a transport adapter only. Capture/encode/audio/input live in the
//! single `MediaBackend` owned by the server; a browser WebSocket acquires a
//! `MediaLease`, drains the latest encoded frame, and releases it on close.

use std::collections::HashSet;
use std::io::{BufRead, BufReader, Cursor, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::fd::AsRawFd;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use rdma_display_codec::Codec;
use rdma_display_pipeline::{ActiveConsumer, MediaBackend, MediaConfig};
use rdma_display_proto::{InputEvent, ModeRequest, StreamOptions};
use rdma_display_pacing::{pace_window, SourcePeriod, WindowState};

use crate::apps::{AppCatalog, AppEntry, AppProcess};
use crate::controller::{
    ControllerAuth, LaunchSession, LaunchStore, GRANT_TTL_SECS, LAUNCH_SESSION_TTL_SECS,
};
use crate::web_auth::WebAuth;

struct WebConfig {
    codec: String,
    width: u32,
    height: u32,
    description: Vec<u8>,
}

#[derive(Clone)]
pub struct WebServerState {
    pub server_bitrate_kbps: u32,
    pub display_ctl: Option<Arc<dyn crate::display::DisplayControl>>,
    pub original_mode: Arc<Mutex<Option<crate::display::Mode>>>,
    pub drm_card: Option<String>,
    pub capture_connector: Option<String>,
    pub source_is_drm: bool,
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
    web_control: bool,
    slots: usize,
    mode_period_us: u64,
    state: WebServerState,
) -> Result<()> {
    let listener = TcpListener::bind(listen).with_context(|| format!("bind web {listen}"))?;
    let web_auth = Arc::new(WebAuth::load().context("load browser pairing store")?);
    let (controller, launches) = if web_control {
        let controller = Arc::new(
            ControllerAuth::load_or_create().context("load/create controller token")?,
        );
        log::info!(
            "[controller] enabled; credential file {}",
            controller.path().display()
        );
        (Some(controller), Some(Arc::new(LaunchStore::new())))
    } else {
        log::info!("[controller] disabled (pass --web-control to enable Mandala launches)");
        (None, None)
    };
    log::info!("[web] HTTP/WebSocket listening on {listen} (browser pairing required)");
    for stream in listener.incoming() {
        let Ok(stream) = stream else { continue };
        let _ = stream.set_nodelay(true);
        let backend = backend.clone();
        let app_catalog = app_catalog.clone();
        let web_auth = web_auth.clone();
        let controller = controller.clone();
        let launches = launches.clone();
        let state = state.clone();
        if let Err(e) = std::thread::Builder::new()
            .name("web-conn".into())
            .spawn(move || {
                let mut stream = stream;
                if let Err(e) = handle_http(
                    &mut stream,
                    &backend,
                    app_catalog.as_ref(),
                    app_kill_grace,
                    &web_auth,
                    controller.as_ref(),
                    launches.as_ref(),
                    slots,
                    mode_period_us,
                    &state,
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

#[allow(clippy::too_many_arguments)]
fn handle_http(
    stream: &mut TcpStream,
    backend: &Arc<MediaBackend>,
    app_catalog: Option<&AppCatalog>,
    app_kill_grace: Duration,
    web_auth: &Arc<WebAuth>,
    controller: Option<&Arc<ControllerAuth>>,
    launches: Option<&Arc<LaunchStore>>,
    slots: usize,
    mode_period_us: u64,
    state: &WebServerState,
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
    let header_end = buf
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .map(|i| i + 4)
        .context("incomplete HTTP headers")?;
    let head = String::from_utf8_lossy(&buf[..header_end - 4]).into_owned();
    let content_length = header_value(&head, "Content-Length")
        .and_then(|value| value.trim().parse::<usize>().ok())
        .unwrap_or(0);
    if content_length > 64 * 1024 {
        write_http_response(
            stream,
            "413 Payload Too Large",
            "text/plain; charset=utf-8",
            "",
            b"request body too large",
        )?;
        return Ok(());
    }
    let chunked = header_value(&head, "Transfer-Encoding")
        .is_some_and(|value| value.split(',').any(|part| part.trim().eq_ignore_ascii_case("chunked")));
    let body = if chunked {
        read_chunked_body(stream, &buf[header_end..])?
    } else {
        while buf.len() < header_end + content_length {
            let n = stream.read(&mut chunk)?;
            if n == 0 {
                break;
            }
            buf.extend_from_slice(&chunk[..n]);
        }
        buf.get(header_end..header_end + content_length)
            .unwrap_or(&[])
            .to_vec()
    };

    let mut first_line = head.lines().next().unwrap_or("").split_whitespace();
    let method = first_line.next().unwrap_or("");
    let target = first_line.next().unwrap_or("/");
    let (path, query) = target.split_once('?').unwrap_or((target, ""));
    log::info!("[web] HTTP {method} {path}");

    if method == "GET" {
        if let Some(asset) = web_asset(path) {
            write_http_response_cached(
                stream,
                "200 OK",
                asset.content_type,
                "public, max-age=86400",
                &asset.extra_headers,
                asset.body,
            )?;
            return Ok(());
        }
    }

    let browser_authenticated = cookie_value(&head, WEB_COOKIE)
        .is_some_and(|token| web_auth.is_authorized(token));
    let play_token = cookie_value(&head, PLAY_COOKIE).map(str::to_owned);
    let launch_session = launches.and_then(|store| {
        play_token
            .as_deref()
            .and_then(|token| store.peek_session(token))
    });

    if path == "/controller/launch" {
        let Some(controller) = controller else {
            write_json_response(
                stream,
                "404 Not Found",
                serde_json::json!({"error": "controller disabled (start arsa-server with --web-control)"}),
            )?;
            return Ok(());
        };
        if method != "POST" {
            write_json_response(
                stream,
                "405 Method Not Allowed",
                serde_json::json!({"error": "POST required"}),
            )?;
            return Ok(());
        }
        let peer_loopback = stream
            .peer_addr()
            .map(|addr| addr.ip().is_loopback())
            .unwrap_or(false);
        if !peer_loopback || !host_is_loopback(&head) {
            write_json_response(
                stream,
                "403 Forbidden",
                serde_json::json!({"error": "controller endpoint is local-only"}),
            )?;
            return Ok(());
        }
        if !controller.authorize_header(header_value(&head, "Authorization")) {
            write_http_response(
                stream,
                "401 Unauthorized",
                "application/json",
                "WWW-Authenticate: Bearer\r\n",
                br#"{"error":"invalid controller token"}"#,
            )?;
            return Ok(());
        }
        let payload: serde_json::Value = match serde_json::from_slice(&body) {
            Ok(value) => value,
            Err(_) => {
                write_json_response(
                    stream,
                    "400 Bad Request",
                    serde_json::json!({"error": "invalid JSON"}),
                )?;
                return Ok(());
            }
        };
        let source = payload
            .get("source")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim();
        let key = payload
            .get("key")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim();
        let return_url = payload
            .get("return")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim();
        if source.is_empty() || key.is_empty() {
            write_json_response(
                stream,
                "400 Bad Request",
                serde_json::json!({"error": "source and key are required"}),
            )?;
            return Ok(());
        }
        if let Err(e) = AppEntry::for_game(source, key) {
            write_json_response(
                stream,
                "400 Bad Request",
                serde_json::json!({"error": format!("{e:#}")}),
            )?;
            return Ok(());
        }
        if !valid_return_url(return_url) {
            write_json_response(
                stream,
                "400 Bad Request",
                serde_json::json!({"error": "return must be an http(s) URL"}),
            )?;
            return Ok(());
        }
        let Some(launches) = launches else {
            write_json_response(
                stream,
                "500 Internal Server Error",
                serde_json::json!({"error": "launch store unavailable"}),
            )?;
            return Ok(());
        };
        match launches.create_grant(source, key, return_url) {
            Ok(grant) => {
                log::info!("[controller] launch grant created for {source}:{key}");
                write_json_response(
                    stream,
                    "200 OK",
                    serde_json::json!({
                        "grant": grant,
                        "expires_in": GRANT_TTL_SECS,
                    }),
                )?;
            }
            Err(e) => {
                write_json_response(
                    stream,
                    "429 Too Many Requests",
                    serde_json::json!({"error": format!("{e:#}")}),
                )?;
            }
        }
        return Ok(());
    }

    if path == "/play" {
        if method != "GET" {
            write_http_response(
                stream,
                "405 Method Not Allowed",
                "text/plain; charset=utf-8",
                "",
                b"method not allowed",
            )?;
            return Ok(());
        }
        let Some(launches) = launches else {
            write_http_response(
                stream,
                "404 Not Found",
                "text/html; charset=utf-8",
                "",
                b"<!doctype html><meta charset=utf-8><title>arsa web</title><p>Web control is disabled on this arsa server.</p>",
            )?;
            return Ok(());
        };
        if !pairing_transport_ok(&head) {
            write_http_response(
                stream,
                "403 Forbidden",
                "text/html; charset=utf-8",
                "",
                b"<!doctype html><meta charset=utf-8><title>arsa web</title><p>Playback launch requires HTTPS (or localhost).</p>",
            )?;
            return Ok(());
        }
        let Some(grant) = query_value(query, "grant").filter(|s| !s.is_empty()) else {
            write_http_response(
                stream,
                "400 Bad Request",
                "text/html; charset=utf-8",
                "",
                b"<!doctype html><meta charset=utf-8><title>arsa web</title><p>Missing launch grant. Return to Mandala and press Play again.</p>",
            )?;
            return Ok(());
        };
        match launches.redeem_grant(&grant) {
            Ok(redeemed) => {
                log::info!(
                    "[web] controller launch redeemed for {}:{}",
                    redeemed.session.source,
                    redeemed.session.key
                );
                let secure = if is_https(&head) { "; Secure" } else { "" };
                let extra = format!(
                    "Set-Cookie: {PLAY_COOKIE}={}; Path=/; Max-Age={LAUNCH_SESSION_TTL_SECS}; HttpOnly; SameSite=Lax{secure}\r\nLocation: /\r\n",
                    redeemed.cookie_token
                );
                write_http_response(
                    stream,
                    "303 See Other",
                    "text/plain; charset=utf-8",
                    &extra,
                    b"",
                )?;
            }
            Err(e) => {
                let message = format!("{e:#}");
                log::warn!("[web] launch grant rejected: {message}");
                write_http_response(
                    stream,
                    "403 Forbidden",
                    "text/html; charset=utf-8",
                    "",
                    b"<!doctype html><meta charset=utf-8><title>arsa web</title><p>Launch link expired or already used. Return to Mandala and press Play again.</p>",
                )?;
            }
        }
        return Ok(());
    }

    if path == "/" || path == "/index.html" || path == "/pair" {
        if method != "GET" {
            write_http_response(
                stream,
                "405 Method Not Allowed",
                "text/plain; charset=utf-8",
                "",
                b"method not allowed",
            )?;
            return Ok(());
        }
        let page = if (browser_authenticated || launch_session.is_some()) && path != "/pair" {
            render_index_page(launch_session.as_ref())
        } else {
            PAIR_HTML.to_string()
        };
        write_http_response(
            stream,
            "200 OK",
            "text/html; charset=utf-8",
            "",
            page.as_bytes(),
        )?;
        return Ok(());
    }

    if path == "/apps" {
        if !browser_authenticated {
            write_json_response(
                stream,
                "401 Unauthorized",
                serde_json::json!({"error": "authentication required"}),
            )?;
            return Ok(());
        }
        let names = app_catalog.map(AppCatalog::names).unwrap_or_default();
        write_json_response(
            stream,
            "200 OK",
            serde_json::json!({"apps": names}),
        )?;
        return Ok(());
    }

    if path == "/auth/pair/start" || path == "/auth/pair/finish" {
        if method != "POST" {
            write_json_response(
                stream,
                "405 Method Not Allowed",
                serde_json::json!({"error": "POST required"}),
            )?;
            return Ok(());
        }
        if !pairing_transport_ok(&head) {
            write_json_response(
                stream,
                "403 Forbidden",
                serde_json::json!({
                    "error": "browser pairing requires HTTPS (or localhost); configure X-Forwarded-Proto on the TLS proxy"
                }),
            )?;
            return Ok(());
        }
        if path == "/auth/pair/start" {
            match web_auth.start(header_value(&head, "User-Agent")) {
                Ok(pair) => {
                    log::info!(
                        "[web] pairing requested for {} — enter PIN {} in the browser",
                        pair.name, pair.pin
                    );
                    write_json_response(
                        stream,
                        "200 OK",
                        serde_json::json!({"pair_id": pair.id}),
                    )?;
                }
                Err(e) => {
                    let message = format!("{e:#}");
                    let status = if message.contains("too many") {
                        "429 Too Many Requests"
                    } else {
                        "500 Internal Server Error"
                    };
                    write_json_response(
                        stream,
                        status,
                        serde_json::json!({"error": message}),
                    )?;
                }
            }
            return Ok(());
        }

        let payload: serde_json::Value = match serde_json::from_slice(&body) {
            Ok(value) => value,
            Err(_) => {
                write_json_response(
                    stream,
                    "400 Bad Request",
                    serde_json::json!({"error": "invalid JSON"}),
                )?;
                return Ok(());
            }
        };
        let pair_id = payload.get("pair_id").and_then(|v| v.as_str()).unwrap_or("");
        let pin = payload.get("pin").and_then(|v| v.as_str()).unwrap_or("");
        match web_auth.finish(pair_id, pin.trim()) {
            Ok(finish) => {
                let secure = if is_https(&head) { "; Secure" } else { "" };
                let extra = format!(
                    "Set-Cookie: {WEB_COOKIE}={}; Path=/; Max-Age={WEB_COOKIE_MAX_AGE}; HttpOnly; SameSite=Lax{secure}\r\n",
                    finish.token
                );
                log::info!("[web] paired {}", finish.name);
                let json = serde_json::json!({"ok": true, "name": finish.name});
                write_http_response(
                    stream,
                    "200 OK",
                    "application/json",
                    &extra,
                    json.to_string().as_bytes(),
                )?;
            }
            Err(e) => {
                let message = format!("{e:#}");
                let status = if message.contains("too many") {
                    "429 Too Many Requests"
                } else {
                    "403 Forbidden"
                };
                write_json_response(
                    stream,
                    status,
                    serde_json::json!({"error": message}),
                )?;
            }
        }
        return Ok(());
    }

    if path != "/ws" {
        write_http_response(
            stream,
            "404 Not Found",
            "text/plain; charset=utf-8",
            "",
            b"not found",
        )?;
        return Ok(());
    }
    if method != "GET" {
        write_http_response(
            stream,
            "405 Method Not Allowed",
            "text/plain; charset=utf-8",
            "",
            b"method not allowed",
        )?;
        return Ok(());
    }
    if !browser_authenticated && launch_session.is_none() {
        write_json_response(
            stream,
            "401 Unauthorized",
            serde_json::json!({"error": "authentication required"}),
        )?;
        return Ok(());
    }
    if !origin_allowed(&head) {
        write_json_response(
            stream,
            "403 Forbidden",
            serde_json::json!({"error": "invalid WebSocket origin"}),
        )?;
        return Ok(());
    }
    let launch = if launch_session.is_some() {
        launches.and_then(|store| {
            play_token
                .as_deref()
                .and_then(|token| store.take_session(token))
        })
    } else {
        None
    };
    if launch.is_none() && !browser_authenticated {
        write_json_response(
            stream,
            "401 Unauthorized",
            serde_json::json!({"error": "authentication required"}),
        )?;
        return Ok(());
    }
    let key = header_value(&head, "Sec-WebSocket-Key")
        .context("websocket key missing")?;
    let accept = base64(&sha1(
        format!("{key}258EAFA5-E914-47DA-95CA-C5AB0DC85B11").as_bytes(),
    ));
    let secure = if is_https(&head) { "; Secure" } else { "" };
    let clear_play = if launch.is_some() {
        format!(
            "Set-Cookie: {PLAY_COOKIE}=; Path=/; Max-Age=0; HttpOnly; SameSite=Lax{secure}\r\n"
        )
    } else {
        String::new()
    };
    write!(
        stream,
        "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {accept}\r\n{clear_play}\r\n"
    )?;
    stream.set_nodelay(true)?;
    stream.set_write_timeout(Some(Duration::from_millis(250)))?;

    let (requested_app, requested_source, requested_key) = if let Some(launch) = launch {
        (
            None,
            Some(launch.source.clone()),
            Some(launch.key.clone()),
        )
    } else {
        (
            query_value(query, "app").filter(|s| !s.is_empty()),
            query_value(query, "source").filter(|s| !s.is_empty()),
            query_value(query, "key").filter(|s| !s.is_empty()),
        )
    };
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

    let resolved = resolve_web_stream(query, state.server_bitrate_kbps);
    let web_pace = resolved.pace;
    let browser_audio = query_value(query, "audio")
        .map(|v| !matches!(v.as_str(), "0" | "false" | "off"))
        .unwrap_or(true);
    if resolved.stream.fps != 0
        || resolved.stream.bitrate_kbps != 0
        || resolved.stream.frame_pacing != 0
    {
        log::info!(
            "[web] stream options: fps={} bitrate={} kbps pacing={} ({:?})",
            resolved.stream.fps,
            resolved.stream.bitrate_kbps,
            resolved.stream.frame_pacing,
            resolved.pace
        );
    }

    let mut active_mode_period_us = mode_period_us;
    let mut mode_guard = None;
    let requested_width = query_value(query, "width")
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(0);
    let requested_height = query_value(query, "height")
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(0);
    if requested_width > 0 && requested_height > 0 {
        let mut guard = state.original_mode.lock().unwrap();
        let req = ModeRequest::Set {
            width: requested_width,
            height: requested_height,
            refresh_mhz: 0,
        };
        let reply = crate::apply_mode_request(&req, state.display_ctl.as_ref(), &mut guard);
        log::info!(
            "[web] display mode {:?} -> {} ({})",
            req,
            reply.mode_label(),
            reply.message
        );
        if reply.ok {
            if reply.refresh_mhz > 0 {
                active_mode_period_us = 1_000_000_000 / reply.refresh_mhz as u64;
            }
            if state.source_is_drm {
                match crate::reprobe_scanout(
                    state.drm_card.as_deref(),
                    state.capture_connector.as_deref(),
                    reply.width,
                    reply.height,
                ) {
                    Ok(fmt) => {
                        if (fmt.width, fmt.height) != (reply.width, reply.height) {
                            log::warn!(
                                "[web] requested {}x{} but scanout stayed {}x{}",
                                reply.width,
                                reply.height,
                                fmt.width,
                                fmt.height
                            );
                        }
                    }
                    Err(e) => log::warn!("[display] scanout re-probe failed: {e:#}"),
                }
            }
        }
        // Keep the shared display-mode lock held across acquire so the native
        // loop cannot restore the old mode while the browser session starts.
        mode_guard = Some(guard);
    }
    let lease = match backend.acquire(
        ActiveConsumer::Browser,
        MediaConfig {
            codec: Codec::H264,
            connector: state.capture_connector.clone(),
            rumble: rdma_display_proto::gamepad::RumbleHub::new(),
            stream: resolved.stream,
        },
    ) {
        Ok(lease) => lease,
        Err(e) => {
            let _ = send_ws_error(stream, &format!("{e}"));
            return Ok(());
        }
    };
    drop(mode_guard);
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
    let paused = Arc::new(AtomicBool::new(false));
    let (pong_tx, pong_rx) = mpsc::channel::<u64>();
    let (credit_tx, credit_rx) = mpsc::channel::<(u64, u64)>();
    if let Ok(mut reader) = stream.try_clone() {
        let input = lease.input_sender();
        let closed = closed.clone();
        let paused = paused.clone();
        let pong_tx = pong_tx.clone();
        let credit_tx = credit_tx.clone();
        std::thread::spawn(move || {
            read_client_frames(&mut reader, input, closed, paused, pong_tx, credit_tx)
        });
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
        send_pongs(stream, &pong_rx)?;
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
    let audio = if browser_audio {
        lease.audio_mailbox()
    } else {
        None
    };
    send_config(stream, &config, audio.is_some())?;
    let mut window = WindowState::new(slots);
    let mut src_period = SourcePeriod::new(active_mode_period_us);
    if packet.capture_interval_us > 0 {
        src_period.observe_interval(packet.capture_interval_us);
    }
    let mut last_pace_log = Instant::now();

    // Send the frame used to build the config, then only newer frames.
    if websocket_writable(stream) && window.window_open() {
        send_video(stream, &packet, last_seq)?;
        window.note_send(rdma_display_proto::unix_now_us());
    }
    loop {
        if let Some(code) = app_process.as_mut().and_then(AppProcess::poll) {
            let _ = send_ended(stream, app_name.as_deref(), "app-exited", Some(code));
            return Ok(());
        }
        if closed.load(Ordering::SeqCst) {
            return Ok(());
        }
        while let Ok((_seq, at_us)) = credit_rx.try_recv() {
            window.apply_credit(at_us);
        }
        let target = pace_window(
            web_pace,
            window.turnaround_us(),
            src_period.period_us(),
            window.max_window(),
        );
        let changed = target != window.window();
        if changed || last_pace_log.elapsed() >= Duration::from_secs(2) {
            last_pace_log = Instant::now();
            let applied = window.set_window(target);
            log::debug!(
                "[web] pacing {:?}: window {} of max {} (turnaround {} us, source period {} us, send interval {} us) | inflight {}",
                web_pace,
                applied,
                window.max_window(),
                window.turnaround_us(),
                src_period.period_us(),
                window.send_interval_us(),
                window.inflight(),
            );
        }
        // Answer metrics pings promptly; the short video wait below keeps the
        // RTT estimate free of avoidable server-loop delay.
        send_pongs(stream, &pong_rx)?;
        if paused.load(Ordering::SeqCst) {
            // Tab hidden/backgrounded: stop sending video and discard queued
            // audio so resuming starts from the freshest frame/packet.
            if let Some(mailbox) = audio.as_ref() {
                while drain_audio(mailbox).is_some() {}
            }
            std::thread::sleep(Duration::from_millis(10));
            continue;
        }
        let writable = websocket_writable(stream);
        if writable {
            if let Some(pcm) = audio.as_ref().and_then(drain_audio) {
                if send_audio(stream, &pcm).is_err() {
                    return Ok(());
                }
            }
        }
        if !window.window_open() {
            // Wait for a browser credit without draining the latest-wins
            // mailbox, so the backend can collapse stale frames while paced.
            match credit_rx.recv_timeout(Duration::from_millis(2)) {
                Ok((_seq, at_us)) => {
                    window.apply_credit(at_us);
                    while let Ok((_seq, at_us)) = credit_rx.try_recv() {
                        window.apply_credit(at_us);
                    }
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => return Ok(()),
            }
            continue;
        }
        if let Some((seq, packet)) = lease.wait_video(last_seq, Duration::from_millis(2)) {
            // Always advance: a frame skipped because the socket is not
            // writable is stale and must be dropped, not queued.
            last_seq = seq;
            if packet.capture_interval_us > 0 {
                src_period.observe_interval(packet.capture_interval_us);
            }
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
            if writable {
                if send_video(stream, &packet, seq).is_err() {
                    return Ok(());
                }
                window.note_send(rdma_display_proto::unix_now_us());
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

/// Answer browser metrics clock-sync pings (client timestamp echoed back).
fn send_pongs(stream: &mut TcpStream, rx: &mpsc::Receiver<u64>) -> std::io::Result<()> {
    while let Ok(c0) = rx.try_recv() {
        let json = serde_json::json!({
            "type": "pong",
            "c": c0,
            "s": rdma_display_proto::unix_now_us(),
        });
        send_ws(stream, 1, json.to_string().as_bytes())?;
    }
    Ok(())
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

const WEB_COOKIE: &str = "arsa_web";
const WEB_COOKIE_MAX_AGE: u64 = 30 * 24 * 60 * 60;
const PLAY_COOKIE: &str = "arsa_play";

fn header_value<'a>(head: &'a str, name: &str) -> Option<&'a str> {
    head.lines().skip(1).find_map(|line| {
        let (key, value) = line.split_once(':')?;
        if key.trim().eq_ignore_ascii_case(name) {
            Some(value.trim())
        } else {
            None
        }
    })
}

fn cookie_value<'a>(head: &'a str, name: &str) -> Option<&'a str> {
    for line in head.lines().skip(1) {
        let Some((key, value)) = line.split_once(':') else {
            continue;
        };
        if !key.trim().eq_ignore_ascii_case("cookie") {
            continue;
        }
        for part in value.split(';') {
            if let Some((cookie_name, cookie_value)) = part.trim().split_once('=') {
                if cookie_name.trim() == name {
                    return Some(cookie_value.trim());
                }
            }
        }
    }
    None
}

fn is_https(head: &str) -> bool {
    header_value(head, "X-Forwarded-Proto")
        .and_then(|value| value.split(',').next())
        .is_some_and(|value| value.trim().eq_ignore_ascii_case("https"))
}

fn host_is_loopback(head: &str) -> bool {
    let Some(host) = header_value(head, "Host") else {
        return false;
    };
    let host = host.trim();
    let hostname = if host.starts_with('[') {
        host.split(']').next().unwrap_or(host).trim_start_matches('[')
    } else {
        host.split(':').next().unwrap_or(host)
    };
    matches!(hostname.to_ascii_lowercase().as_str(), "localhost" | "127.0.0.1" | "::1")
}

fn pairing_transport_ok(head: &str) -> bool {
    is_https(head) || host_is_loopback(head)
}

fn origin_allowed(head: &str) -> bool {
    let Some(origin) = header_value(head, "Origin") else {
        return false;
    };
    let authority = origin
        .strip_prefix("https://")
        .or_else(|| origin.strip_prefix("http://"))
        .unwrap_or(origin)
        .split('/')
        .next()
        .unwrap_or("");
    let host = header_value(head, "Host").unwrap_or("");
    if authority.eq_ignore_ascii_case(host) {
        return true;
    }
    header_value(head, "X-Forwarded-Host")
        .unwrap_or("")
        .split(',')
        .any(|forwarded| authority.eq_ignore_ascii_case(forwarded.trim()))
}

fn valid_return_url(value: &str) -> bool {
    value.len() <= 2048
        && (value.starts_with("http://") || value.starts_with("https://"))
        && !value
            .chars()
            .any(|c| c.is_control() || c.is_whitespace())
}

fn render_index_page(launch: Option<&LaunchSession>) -> String {
    let Some(launch) = launch else {
        return INDEX_HTML.to_string();
    };
    let value = serde_json::json!({
        "app": format!("{}:{}", launch.source, launch.key),
        "return": launch.return_url,
    });
    // Keep the injected JSON safe inside a <script> element.
    let info = value
        .to_string()
        .replace('<', "\\u003c")
        .replace('>', "\\u003e")
        .replace('&', "\\u0026");
    INDEX_HTML.replacen(
        "</head>",
        &format!("<script>window.__ARSA_LAUNCH__={info};</script></head>"),
        1,
    )
}

struct WebAsset {
    content_type: &'static str,
    extra_headers: &'static str,
    body: &'static [u8],
}

const FAVICON_ICO: &[u8] = include_bytes!("../assets/favicon.ico");
const FAVICON_SVG: &[u8] = include_bytes!("../assets/favicon.svg");
const FAVICON_32: &[u8] = include_bytes!("../assets/favicon-32.png");
const APPLE_TOUCH_ICON: &[u8] = include_bytes!("../assets/apple-touch-icon.png");
const ICON_192: &[u8] = include_bytes!("../assets/icon-192.png");
const ICON_512: &[u8] = include_bytes!("../assets/icon-512.png");

const WEB_MANIFEST: &str = r##"{
  "name": "arsa web",
  "short_name": "arsa",
  "description": "Mirror your desktop in the browser.",
  "start_url": "/",
  "display": "standalone",
  "background_color": "#050913",
  "theme_color": "#0b1328",
  "icons": [
    { "src": "/icon-192.png", "sizes": "192x192", "type": "image/png", "purpose": "any maskable" },
    { "src": "/icon-512.png", "sizes": "512x512", "type": "image/png", "purpose": "any maskable" }
  ]
}
"##;

fn web_asset(path: &str) -> Option<WebAsset> {
    const ICON_HEADERS: &str = "Cross-Origin-Resource-Policy: same-origin\r\n";
    let (content_type, body) = match path {
        "/favicon.ico" => ("image/x-icon", FAVICON_ICO),
        "/favicon.svg" => ("image/svg+xml", FAVICON_SVG),
        "/favicon-32.png" => ("image/png", FAVICON_32),
        "/apple-touch-icon.png" => ("image/png", APPLE_TOUCH_ICON),
        "/icon-192.png" => ("image/png", ICON_192),
        "/icon-512.png" => ("image/png", ICON_512),
        "/site.webmanifest" => ("application/manifest+json", WEB_MANIFEST.as_bytes()),
        _ => return None,
    };
    Some(WebAsset {
        content_type,
        extra_headers: ICON_HEADERS,
        body,
    })
}

fn write_http_response(
    stream: &mut TcpStream,
    status: &str,
    content_type: &str,
    extra_headers: &str,
    body: &[u8],
) -> std::io::Result<()> {
    write_http_response_cached(
        stream,
        status,
        content_type,
        "no-store",
        extra_headers,
        body,
    )
}

fn write_http_response_cached(
    stream: &mut TcpStream,
    status: &str,
    content_type: &str,
    cache_control: &str,
    extra_headers: &str,
    body: &[u8],
) -> std::io::Result<()> {
    write!(
        stream,
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nCache-Control: {cache_control}\r\nReferrer-Policy: no-referrer\r\nX-Content-Type-Options: nosniff\r\nX-Frame-Options: SAMEORIGIN\r\n{extra_headers}Content-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    )?;
    stream.write_all(body)
}

fn write_json_response(
    stream: &mut TcpStream,
    status: &str,
    value: serde_json::Value,
) -> std::io::Result<()> {
    write_http_response(
        stream,
        status,
        "application/json",
        "",
        value.to_string().as_bytes(),
    )
}

fn read_chunked_body(stream: &mut TcpStream, initial: &[u8]) -> Result<Vec<u8>> {
    const MAX_BODY: usize = 64 * 1024;
    let mut reader = BufReader::new(Cursor::new(initial.to_vec()).chain(stream));
    let mut body = Vec::new();
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line)? == 0 {
            bail!("short chunked body");
        }
        let size_text = line
            .trim_end()
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        let size = usize::from_str_radix(size_text, 16)
            .with_context(|| format!("invalid chunk size {size_text:?}"))?;
        if size == 0 {
            loop {
                let mut trailer = String::new();
                if reader.read_line(&mut trailer)? == 0 {
                    break;
                }
                if trailer.trim().is_empty() {
                    break;
                }
            }
            break;
        }
        if body.len().saturating_add(size) > MAX_BODY {
            bail!("request body too large");
        }
        let start = body.len();
        body.resize(start + size, 0);
        reader.read_exact(&mut body[start..]).context("short chunk")?;
        let mut crlf = [0u8; 2];
        reader.read_exact(&mut crlf).context("missing chunk CRLF")?;
        if &crlf != b"\r\n" {
            bail!("bad chunk terminator");
        }
    }
    Ok(body)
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

fn video_frame(
    seq: u64,
    timestamp_us: u64,
    capture_us: u32,
    encode_us: u32,
    avcc: &[u8],
) -> Vec<u8> {
    // [kind=0][capture timestamp u64][capture_us u32][encode_us u32][seq u64][avcc...]
    const HEADER: usize = 25;
    let mut frame = Vec::with_capacity(HEADER + avcc.len());
    frame.push(0);
    frame.extend_from_slice(&timestamp_us.to_le_bytes());
    frame.extend_from_slice(&capture_us.to_le_bytes());
    frame.extend_from_slice(&encode_us.to_le_bytes());
    frame.extend_from_slice(&seq.to_le_bytes());
    frame.extend_from_slice(avcc);
    frame
}

fn send_video(
    stream: &mut TcpStream,
    packet: &rdma_display_pipeline::EncodedVideo,
    seq: u64,
) -> std::io::Result<()> {
    let avcc = annexb_to_avcc(&packet.data);
    let capture_us = packet.timing.capture_us().min(u32::MAX as u64) as u32;
    let encode_us = packet.timing.encode_us().min(u32::MAX as u64) as u32;
    let frame = video_frame(
        seq,
        packet.timestamp_us,
        capture_us,
        encode_us,
        &avcc,
    );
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
    paused: Arc<AtomicBool>,
    pong_tx: mpsc::Sender<u64>,
    credit_tx: mpsc::Sender<(u64, u64)>,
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
            if let Ok(v) = serde_json::from_slice::<serde_json::Value>(&p) {
                match v.get("t").and_then(|v| v.as_str()) {
                    Some("ping") => {
                        if let Some(c) = v.get("c").and_then(|v| v.as_u64()) {
                            let _ = pong_tx.send(c);
                        }
                        continue;
                    }
                    Some("credit") => {
                        if let Some(seq) = v.get("seq").and_then(|v| v.as_u64()) {
                            let _ = credit_tx
                                .send((seq, rdma_display_proto::unix_now_us()));
                        }
                        continue;
                    }
                    Some("pause") => {
                        if let Some(value) = v.get("paused").and_then(|v| v.as_bool()) {
                            paused.store(value, Ordering::SeqCst);
                            log::debug!("[web] pause={value}");
                        }
                        continue;
                    }
                    _ => {}
                }
            }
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

fn resolve_web_stream(
    query: &str,
    server_default_kbps: u32,
) -> crate::stream_policy::ResolvedStream {
    let fps = query_value(query, "fps")
        .and_then(|v| v.parse::<u16>().ok())
        .filter(|v| (1..=240).contains(v))
        .unwrap_or(0);
    let bitrate_kbps = query_value(query, "bitrate")
        .and_then(|v| v.parse::<u32>().ok())
        .filter(|v| (1..=1_000_000).contains(v))
        .unwrap_or(0);
    let frame_pacing = match query_value(query, "pacing").as_deref() {
        Some("latency" | "low-latency") => StreamOptions::PACING_LATENCY,
        Some("cap-fps" | "capfps") => StreamOptions::PACING_CAP_FPS,
        Some("smoothness" | "smooth") => StreamOptions::PACING_SMOOTH,
        Some("balanced") => StreamOptions::PACING_BALANCED,
        _ => StreamOptions::PACING_DEFAULT,
    };
    crate::stream_policy::resolve(
        StreamOptions {
            fps,
            bitrate_kbps,
            frame_pacing,
        },
        server_default_kbps,
    )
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

const INDEX_HTML: &str = r##"<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>arsa web</title>
<link rel="icon" href="/favicon.ico" sizes="any">
<link rel="icon" type="image/svg+xml" href="/favicon.svg">
<link rel="icon" type="image/png" sizes="32x32" href="/favicon-32.png">
<link rel="apple-touch-icon" sizes="180x180" href="/apple-touch-icon.png">
<link rel="manifest" href="/site.webmanifest">
<meta name="theme-color" content="#070c18">
<style>
:root{color-scheme:dark}
*{box-sizing:border-box}
html,body{margin:0;background:#000;color:#E7EEF9;font:14px/1.45 system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;height:100%;overflow:hidden}
canvas#c{position:fixed;display:none;background:#000;outline:none}
#setup{position:fixed;inset:0;z-index:40;background:#000;overflow-y:auto;padding:24px 20px 28px;display:flex;justify-content:center;align-items:flex-start}
#setup.off{display:none}
.setup-inner{width:min(640px,100%);margin:0 auto}
.hero{display:flex;align-items:center;gap:14px;margin-bottom:18px}
.logo{width:56px;height:56px;border-radius:16px;padding:6px;background:linear-gradient(135deg,#14213F,#0B1328 55%,#050913);border:1px solid rgba(56,189,248,.33);flex:none;overflow:hidden}
.logo img{width:100%;height:100%;object-fit:contain;display:block}
.hero h1{margin:0;font-size:28px;line-height:1.15;font-weight:600;letter-spacing:-.01em}
.hero p{margin:3px 0 0;font-size:13px;color:#B9C6DA}
.card{background:#111C30;border:1px solid #34435B;border-radius:20px;padding:18px}
.card h2{margin:0;font-size:17px;font-weight:600}
.card .sub{margin:3px 0 0;font-size:12px;color:#B9C6DA}
.field{margin-top:14px}
.field label,.row-label{display:block;font-size:12px;color:#B9C6DA;margin:0 0 5px;font-weight:500}
.select-wrap{position:relative}
.select-wrap:after{content:"";position:absolute;right:16px;top:50%;width:8px;height:8px;border-right:2px solid #E7EEF9;border-bottom:2px solid #E7EEF9;transform:translateY(-65%) rotate(45deg);pointer-events:none;opacity:.85}
select,button,input{font:inherit}
select{appearance:none;-webkit-appearance:none;width:100%;min-height:52px;padding:14px 44px 14px 14px;border-radius:10px;border:1px solid #61718A;background:#0A111F;color:#E7EEF9;outline:none;cursor:pointer}
select:focus{border-color:#F4C45C;box-shadow:0 0 0 1px #F4C45C}
select option{background:#243854;color:#E7EEF9}
.helper{margin:6px 0 0;font-size:12px;line-height:1.4;color:#B9C6DA}
.bitrate-head{display:flex;align-items:center;justify-content:space-between;margin-top:16px}
.bitrate-head .label{font-size:14px;font-weight:600;color:#E7EEF9}
.bitrate-head .value{font-size:13px;font-weight:600;color:#F4C45C}
input[type=range]{-webkit-appearance:none;appearance:none;width:100%;height:36px;margin:0;background:transparent;accent-color:#F4C45C;cursor:pointer}
input[type=range]::-webkit-slider-runnable-track{height:4px;border-radius:2px;background:#34435B}
input[type=range]::-webkit-slider-thumb{-webkit-appearance:none;width:20px;height:20px;border-radius:50%;background:#F4C45C;margin-top:-8px;border:0;box-shadow:0 1px 4px rgba(0,0,0,.4)}
input[type=range]::-moz-range-track{height:4px;border-radius:2px;background:#34435B}
input[type=range]::-moz-range-thumb{width:20px;height:20px;border-radius:50%;background:#F4C45C;border:0}
.switch-row{display:flex;align-items:center;justify-content:space-between;gap:14px;min-height:48px;margin-top:8px;color:#E7EEF9;font-size:14px;cursor:pointer;user-select:none;position:relative}
.switch-row input{position:absolute;opacity:0;width:1px;height:1px;pointer-events:none}
.switch{width:52px;height:32px;border-radius:999px;border:2px solid #61718A;background:#0A111F;position:relative;flex:none;transition:background .15s,border-color .15s}
.switch:after{content:"";position:absolute;width:16px;height:16px;border-radius:50%;background:#B9C6DA;left:5px;top:6px;transition:transform .15s,background .15s}
.switch-row input:checked + .switch{background:#58430F;border-color:#F4C45C}
.switch-row input:checked + .switch:after{transform:translateX(20px);background:#F4C45C}
.switch-row input:focus-visible + .switch{outline:2px solid #F4C45C;outline-offset:2px}
.primary{margin-top:18px;width:100%;min-height:56px;border:none;border-radius:999px;background:#F4C45C;color:#2A1E00;font-weight:700;font-size:15px;letter-spacing:.01em;display:flex;align-items:center;justify-content:center;gap:8px;cursor:pointer;box-shadow:0 1px 4px rgba(0,0,0,.35)}
.primary:hover{filter:brightness(1.06)}
.primary:disabled{opacity:.55;cursor:default;filter:none}
.primary svg{width:20px;height:20px;fill:currentColor}
.setup-msg{margin-top:10px;min-height:20px;font-size:13px;color:#B9C6DA;text-align:center}
.setup-msg.err{color:#FFB4AB}
#s{position:fixed;left:50%;bottom:64px;transform:translateX(-50%);max-width:80vw;padding:8px 12px;border-radius:8px;background:rgba(10,10,10,.82);border:1px solid rgba(255,255,255,.14);color:#ddd;opacity:0;transition:opacity .18s;pointer-events:none;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;z-index:30}
#s.show{opacity:1}
#s.err{color:#ffb4b4;border-color:rgba(255,90,90,.5)}
#ui{position:fixed;right:14px;bottom:14px;display:none;gap:6px;z-index:20;opacity:.94;transition:opacity .15s}
#ui.off{opacity:0;pointer-events:none}
#ui button{appearance:none;border:1px solid rgba(255,255,255,.16);background:rgba(15,15,15,.72);color:#e9e9e9;border-radius:8px;padding:7px 10px;font:600 11px/1 system-ui,sans-serif;letter-spacing:.02em;backdrop-filter:blur(8px);cursor:pointer}
#ui button:hover{background:rgba(40,40,40,.86);border-color:rgba(255,255,255,.3)}
#ui button.on{background:rgba(70,120,200,.55);border-color:rgba(140,190,255,.7)}
#m{position:fixed;left:12px;top:12px;margin:0;padding:9px 12px;border-radius:8px;background:rgba(8,8,8,.74);border:1px solid rgba(255,255,255,.14);color:#d8f0d8;font:11px/1.45 ui-monospace,SFMono-Regular,Consolas,monospace;white-space:pre;pointer-events:none;z-index:15;display:none;backdrop-filter:blur(8px)}
#m.show{display:block}
@media (max-width:420px){.hero h1{font-size:25px}.card{padding:16px}#setup{padding:20px 14px 24px}}
</style>
</head><body>
<div id="setup">
 <div class="setup-inner">
  <header class="hero">
   <div class="logo"><img src="/icon-192.png" alt=""></div>
   <div>
    <h1>Arsa</h1>
    <p>Low-latency desktop streaming</p>
   </div>
  </header>
  <section class="card">
   <h2>Stream</h2>
   <p class="sub">Tune quality and pacing for this session.</p>
   <div class="field">
    <label for="resSel">Resolution</label>
    <div class="select-wrap"><select id="resSel"></select></div>
   </div>
   <div class="field">
    <label for="fpsSel">Frame rate</label>
    <div class="select-wrap"><select id="fpsSel"></select></div>
   </div>
   <div class="bitrate-head">
    <span class="label">Bitrate</span>
    <span class="value" id="bitrateVal">10 Mbps</span>
   </div>
   <input type="range" id="bitrateEl" min="1" max="150" step="1" value="10" aria-label="Bitrate in megabits per second">
   <div class="field">
    <label for="pacingSel">Frame pacing</label>
    <div class="select-wrap"><select id="pacingSel"></select></div>
    <p class="helper" id="pacingHelp">Adaptive queue to stay smooth without building latency.</p>
   </div>
   <div class="field">
    <label for="scaleSel">Video scaling</label>
    <div class="select-wrap"><select id="scaleSel"></select></div>
    <p class="helper" id="scaleHelp">Fit the stream with black bars when needed.</p>
   </div>
   <label class="switch-row">
    <span>Play audio</span>
    <input type="checkbox" id="audioChk" checked>
    <span class="switch"></span>
   </label>
   <label class="switch-row">
    <span>Show metrics overlay</span>
    <input type="checkbox" id="metricsChk" checked>
    <span class="switch"></span>
   </label>
  </section>
  <button id="startBtn" class="primary" type="button"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M8 5v14l11-7z"/></svg>Start stream</button>
  <div id="setupMsg" class="setup-msg">Ready to stream</div>
 </div>
</div>
<canvas id="c" tabindex="0"></canvas>
<div id="s" class="show">connecting…</div>
<div id="m"></div>
<div id="ui">
 <button id="bcap" title="Grab / release mouse and keyboard (Ctrl+Alt+G)">Grab</button>
 <button id="bfs" title="Fullscreen (Ctrl+Alt+F)">Fullscreen</button>
 <button id="bend" title="End session (Ctrl+Alt+Q)">End</button>
</div>
<script>
const c=document.getElementById('c'),x=c.getContext('2d'),s=document.getElementById('s'),m=document.getElementById('m'),ui=document.getElementById('ui');
const bcap=document.getElementById('bcap'),bfs=document.getElementById('bfs'),bend=document.getElementById('bend');
const setup=document.getElementById('setup'),setupMsg=document.getElementById('setupMsg'),startBtn=document.getElementById('startBtn');
const resSel=document.getElementById('resSel'),fpsSel=document.getElementById('fpsSel'),bitrateEl=document.getElementById('bitrateEl'),bitrateVal=document.getElementById('bitrateVal'),pacingSel=document.getElementById('pacingSel'),pacingHelp=document.getElementById('pacingHelp'),scaleSel=document.getElementById('scaleSel'),scaleHelp=document.getElementById('scaleHelp'),audioChk=document.getElementById('audioChk'),metricsChk=document.getElementById('metricsChk');
const launchInfo=window.__ARSA_LAUNCH__||null;
const params=new URLSearchParams(location.search);
const appName=(launchInfo&&launchInfo.app)||params.get('app')||((params.get('source')&&params.get('key'))?params.get('source')+':'+params.get('key'):'');
const rawReturn=(launchInfo&&launchInfo.return)||params.get('return')||'';
let returnUrl='';
if(rawReturn){try{const u=new URL(rawReturn,location.href);if(u.protocol==='http:'||u.protocol==='https:')returnUrl=u.href}catch(_){}}
const goReturn=()=>{if(returnUrl)location.replace(returnUrl)};
if(appName){document.title='arsa web — '+appName}

const RES_LABELS=['Current display','360p','480p','720p','1080p','1440p','4K'];
const RES_SIZES=[[0,0],[640,360],[854,480],[1280,720],[1920,1080],[2560,1440],[3840,2160]];
const FPS_VALUES=[30,60,90,120];
const PACING_LABELS=['Lowest latency','Balanced','Cap FPS','Smoothest'];
const PACING_VALUES=['latency','balanced','cap-fps','smoothness'];
const PACING_DESCRIPTIONS=[
 'Present-paced with a minimal queue. Best on fast links.',
 'Adaptive queue to stay smooth without building latency.',
 'Limit capture to the target FPS while pacing the link.',
 'Buffer further ahead for the smoothest motion; adds latency.'
];
const SCALE_LABELS=['Stretch','Keep aspect ratio','Centered'];
const SCALE_VALUES=['stretch','contain','center'];
const SCALE_DESCRIPTIONS=[
 'Fill the screen; may distort the aspect ratio.',
 'Fit the stream with black bars when needed.',
 'Show 1:1 pixels, centered on screen.'
];
const CFG_KEY='arsa_web_stream_v1';
let bitrateUserSet=false;
function addOptions(sel,labels){for(let i=0;i<labels.length;i++){const o=document.createElement('option');o.value=String(i);o.textContent=labels[i];sel.add(o)}}
addOptions(resSel,RES_LABELS);
addOptions(fpsSel,FPS_VALUES.map(v=>v+' fps'));
addOptions(pacingSel,PACING_LABELS);
addOptions(scaleSel,SCALE_LABELS);
function clampInt(v,lo,hi,fallback){const n=Number(v);if(!Number.isFinite(n))return fallback;return Math.max(lo,Math.min(hi,Math.round(n)))}
function defaultBitrateMbps(width0,height0,fps){
 const width=width0===0?1280:width0,height=height0===0?720:height0;
 const pixels=[640*360,854*480,1280*720,1920*1080,2560*1440,3840*2160];
 const factors=[1,2,5,10,20,40];
 const p=width*height;
 let resFactor=factors[5];
 if(p<=pixels[0])resFactor=factors[0];
 else if(p<pixels[5]){
  for(let i=1;i<pixels.length;i++){
   if(p<=pixels[i]){
    const t=(p-pixels[i-1])/(pixels[i]-pixels[i-1]);
    resFactor=factors[i-1]+t*(factors[i]-factors[i-1]);
    break;
   }
  }
 }
 const fpsF=Math.max(1,fps);
 const frameFactor=fpsF<=60?fpsF/30:Math.sqrt(fpsF/60)*60/30;
 return Math.max(1,Math.round(resFactor*frameFactor));
}
function updateBitrateLabel(){bitrateVal.textContent=bitrateEl.value+' Mbps'}
function updateDefaultBitrate(){
 const r=RES_SIZES[+resSel.value]||RES_SIZES[3];
 const fps=FPS_VALUES[+fpsSel.value]||60;
 const mbps=Math.max(1,Math.min(150,defaultBitrateMbps(r[0],r[1],fps)));
 bitrateEl.value=String(mbps);updateBitrateLabel();
}
function updatePacingHelp(){pacingHelp.textContent=PACING_DESCRIPTIONS[+pacingSel.value]||PACING_DESCRIPTIONS[1]}
function updateScaleHelp(){scaleHelp.textContent=SCALE_DESCRIPTIONS[+scaleSel.value]||SCALE_DESCRIPTIONS[1]}
function loadStreamConfig(){
 let saved=null;try{saved=JSON.parse(localStorage.getItem(CFG_KEY)||'null')}catch(_){}
 if(saved&&typeof saved==='object'){
  resSel.value=String(clampInt(saved.res,0,RES_LABELS.length-1,0));
  fpsSel.value=String(clampInt(saved.fps,0,FPS_VALUES.length-1,1));
  pacingSel.value=String(clampInt(saved.pacing,0,PACING_LABELS.length-1,1));
  scaleSel.value=String(clampInt(saved.scale,0,SCALE_LABELS.length-1,1));
  audioChk.checked=saved.audio!==false;
  metricsChk.checked=saved.metrics!==false;
  bitrateUserSet=!!saved.bitrateUserSet;
  const b=clampInt(saved.bitrate,1,150,10);
  bitrateEl.value=String(b);updateBitrateLabel();
 }else{
  resSel.value='0';fpsSel.value='1';pacingSel.value='1';scaleSel.value='1';
  audioChk.checked=true;metricsChk.checked=true;bitrateUserSet=false;
 }
 if(!bitrateUserSet)updateDefaultBitrate();
 updatePacingHelp();updateScaleHelp();
}
function saveStreamConfig(){
 try{localStorage.setItem(CFG_KEY,JSON.stringify({
  res:+resSel.value,fps:+fpsSel.value,bitrate:+bitrateEl.value,bitrateUserSet:bitrateUserSet,
  pacing:+pacingSel.value,scale:+scaleSel.value,audio:audioChk.checked,metrics:metricsChk.checked
 }))}catch(_){}
}
function selectedStreamOptions(){
 const res=RES_SIZES[+resSel.value]||RES_SIZES[0];
 return {
  width:res[0],height:res[1],
  fps:FPS_VALUES[+fpsSel.value]||60,
  bitrate:Math.max(1,Math.min(150,+bitrateEl.value||10))*1000,
  pacing:PACING_VALUES[+pacingSel.value]||'balanced',
  scale:SCALE_VALUES[+scaleSel.value]||'contain',
  audio:audioChk.checked,metrics:metricsChk.checked
 };
}
resSel.addEventListener('change',()=>{if(!bitrateUserSet)updateDefaultBitrate()});
fpsSel.addEventListener('change',()=>{if(!bitrateUserSet)updateDefaultBitrate()});
bitrateEl.addEventListener('input',()=>{bitrateUserSet=true;updateBitrateLabel()});
pacingSel.addEventListener('change',updatePacingHelp);
scaleSel.addEventListener('change',updateScaleHelp);

let ws=null;
let dec=null,cfg=null,audioCtx=null,audioNode=null,gainNode=null,audioPending=[],muted=false,metricsOn=true,ended=true,captureOn=false,lastError='',audioEnabled=true,scaleMode='contain',paused=false;
let statusTimer=0;
const MT={samples:[],rx:[],rtt:[],pending:new Map(),lastPts:0,pingTimer:0,queued:null,inflight:false,gen:0};
// MT-BEGIN
function mtMedian(a){if(!a.length)return null;a.sort((x,y)=>x-y);return a[a.length>>1]}
function mtP95(a){if(!a.length)return null;a.sort((x,y)=>x-y);return a[Math.min(a.length-1,Math.floor(a.length*95/100))]}
function mtStage(label,v){return label.padEnd(12)+(v==null?'      n/a':v.toFixed(1).padStart(6)+' ms')}
function mtFormat(width,height,codecName,fps,mbps,samples){
 const lower=(codecName||'').toLowerCase();
 const codec=!lower?'video':(lower==='h264'||lower==='avc'||lower.startsWith('avc1'))?'H.264':(lower==='h265'||lower==='hevc')?'H.265':lower==='av1'?'AV1':codecName;
 const res=width>0&&height>0?width+'x'+height:'?x?';
 const cap=[],enc=[],net=[],decT=[],pres=[],e2e=[];
 for(const s of samples){
  cap.push(s.capture/1000);enc.push(s.encoder/1000);net.push(s.network/1000);
  decT.push(s.decode/1000);pres.push(s.presentation/1000);e2e.push(s.e2e/1000);
 }
 const em=mtMedian(e2e),ep=mtP95(e2e);
 const end=em==null?'End-to-end'.padEnd(12)+'      n/a'
  :'End-to-end'.padEnd(12)+em.toFixed(1).padStart(6)+' ms  p95 '+ep.toFixed(1).padStart(5)+' ms';
 return [
  res+' '+codec+'  '+fps.toFixed(1)+' fps  '+mbps.toFixed(1)+' Mbps',
  mtStage('Capture',mtMedian(cap)),
  mtStage('Encoder',mtMedian(enc)),
  mtStage('Network',mtMedian(net)),
  mtStage('Decode',mtMedian(decT)),
  mtStage('Presentation',mtMedian(pres)),
  end
 ].join('\n');
}
// MT-END
const credit=seq=>{if(seq!=null)send({t:'credit',seq})};
function mtSubmitQueued(){
 if(!dec||MT.inflight||!MT.queued)return;
 const q=MT.queued;MT.queued=null;MT.inflight=true;
 MT.lastPts=Math.max(MT.lastPts+1,Math.round(performance.now()*1000));
 if(MT.pending.size>=64){
  const k=MT.pending.keys().next().value;const old=MT.pending.get(k);MT.pending.delete(k);if(old)credit(old.seq);
 }
 MT.pending.set(MT.lastPts,{rx:q.tRx,captureUs:q.captureUs,encodeUs:q.encodeUs,seq:q.seq});
 try{dec.decode(new EncodedVideoChunk({type:'key',timestamp:MT.lastPts,data:q.data}))}
 catch(err){MT.pending.delete(MT.lastPts);MT.inflight=false;credit(q.seq);status('decoder: '+err,true,true)}
}
function status(text,sticky=false,err=false){
 s.textContent=text;s.classList.toggle('err',!!err);s.classList.add('show');
 clearTimeout(statusTimer);if(!sticky)statusTimer=setTimeout(()=>s.classList.remove('show'),2400);
}
function showSetup(message,err=false){
 setup.classList.remove('off');
 c.style.display='none';
 m.classList.remove('show');
 ui.style.display='none';
 s.classList.remove('show');
 setupMsg.textContent=message||'Ready to stream';
 setupMsg.classList.toggle('err',!!err);
 startBtn.disabled=false;
}
const b64=v=>Uint8Array.from(atob(v),b=>b.charCodeAt(0));
const send=o=>{if(ws&&ws.readyState===1)ws.send(JSON.stringify(o))};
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
const abs=e=>{
 if(!cfg)return;
 const r=c.getBoundingClientRect();
 if(!r.width||!r.height)return;
 const px=(e.clientX-r.left)*cfg.width/r.width;
 const py=(e.clientY-r.top)*cfg.height/r.height;
 send({t:'abs',x:Math.max(0,Math.min(cfg.width-1,Math.round(px))),y:Math.max(0,Math.min(cfg.height-1,Math.round(py)))});
};
const lockKeyboard=async()=>{try{await navigator.keyboard?.lock()}catch(_){}};
const resumeAudio=()=>{if(audioCtx&&audioCtx.state!=='running')audioCtx.resume().catch(()=>{})};
function applyCanvasLayout(){
 if(!cfg){c.style.width='100vw';c.style.height='100vh';c.style.left='0';c.style.top='0';return}
 const vw=window.innerWidth,vh=window.innerHeight;
 let w,h;
 if(scaleMode==='stretch'){w=vw;h=vh}
 else if(scaleMode==='center'){w=cfg.width;h=cfg.height}
 else {
  const sc=Math.min(vw/cfg.width,vh/cfg.height);
  w=Math.max(1,Math.round(cfg.width*sc));h=Math.max(1,Math.round(cfg.height*sc));
 }
 c.style.width=w+'px';c.style.height=h+'px';
 c.style.left=Math.round((vw-w)/2)+'px';c.style.top=Math.round((vh-h)/2)+'px';
}
async function setCapture(on){
 if(ended||!ws||ws.readyState!==1)return;
 if(on){
  resumeAudio();
  try{await c.requestPointerLock({unadjustedMovement:true})}
  catch(_){try{await c.requestPointerLock()}catch(err){status('grab: '+err,true,true);return}}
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
function toggleMetrics(){metricsOn=!metricsOn;updateMetrics();status(metricsOn?'metrics on':'metrics off')}
function setMuted(v){muted=v;if(gainNode)gainNode.gain.value=muted?0:1;status(muted?'audio muted':'audio on')}
function endSession(){
 if(ended)return;ended=true;
 try{if(document.pointerLockElement)document.exitPointerLock()}catch(_){}
 try{ws?.close(1000,'client ended')}catch(_){}
 try{audioNode?.disconnect()}catch(_){}
 try{audioCtx?.close()}catch(_){}
 status('ending session…',true);
 if(returnUrl)setTimeout(goReturn,150);
}
function updateControls(){
 bcap.textContent=captureOn?'Release':'Grab';bcap.classList.toggle('on',captureOn);
 bfs.textContent=document.fullscreenElement?'Windowed':'Fullscreen';
 ui.classList.toggle('off',captureOn);
}
function shortcut(e){
 if(!cfg||!e.ctrlKey||!e.altKey||e.metaKey)return false;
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
window.addEventListener('resize',applyCanvasLayout);
window.addEventListener('pagehide',()=>{releaseKeys();try{ws?.close()}catch(_){}});
document.addEventListener('visibilitychange',()=>{
 if(document.hidden){releaseKeys();pauseStream()}
 else resumeStream();
});
document.addEventListener('pointerlockchange',()=>{
 captureOn=document.pointerLockElement===c;
 if(!captureOn)releaseKeys();
 updateControls();
 status(captureOn?'input grabbed — Esc releases':'input released');
});
document.addEventListener('pointerlockerror',()=>status('pointer lock unavailable',true,true));
document.addEventListener('fullscreenchange',()=>{updateControls();applyCanvasLayout();if(captureOn)lockKeyboard()});

bcap.onclick=()=>setCapture(!captureOn);
bfs.onclick=toggleFullscreen;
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
    const d=e.data; if(!d)return;
    if(d.clear){this.r=0;this.w=0;this.n=0;return}
    if(!d.length)return;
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
 if(!audioEnabled||!audioCtx)return;
 if(audioCtx.state==='suspended')resumeAudio();
 const a=(data.byteOffset&3)===0?data:data.slice();
 if(a.byteLength<4)return;
 const f=new Float32Array(a.buffer,a.byteOffset,a.byteLength>>2);
 if(!f.length)return;
 if(audioNode)audioNode.port.postMessage(f,[f.buffer]);
 else if(audioPending.length<64)audioPending.push(f.slice());
}
function updateMetrics(){
 if(!metricsOn||!cfg||ended){m.classList.remove('show');return}
 const now=performance.now();
 while(MT.rx.length&&now-MT.rx[0].t>1000)MT.rx.shift();
 let rxBytes=0;for(const e of MT.rx)rxBytes+=e.b;
 const fps=MT.rx.length,mbps=rxBytes*8/1e6;
 m.textContent=mtFormat(cfg?cfg.width:0,cfg?cfg.height:0,cfg?cfg.codec:'',fps,mbps,MT.samples);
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
 if(!ws||ws.readyState!==1)return;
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
setInterval(pollGamepads,16);
function creditOutstanding(){
 if(MT.queued){credit(MT.queued.seq);MT.queued=null}
 for(const meta of MT.pending.values())credit(meta.seq);
 MT.pending.clear();MT.inflight=false;
}
function configureDecoder(){
 if(!cfg)return;
 try{
  if(MT.queued){credit(MT.queued.seq);MT.queued=null}
  for(const meta of MT.pending.values())credit(meta.seq);
  MT.pending.clear();MT.inflight=false;
  try{dec?.close()}catch(_){}
  const gen=++MT.gen;
  dec=new VideoDecoder({
   output:f=>{
    if(gen!==MT.gen){f.close();return}
    if(c.width!==f.displayWidth||c.height!==f.displayHeight){c.width=f.displayWidth;c.height=f.displayHeight;applyCanvasLayout()}
    x.drawImage(f,0,0);
    const outNow=performance.now();
    const meta=MT.pending.get(f.timestamp);
    f.close();
    MT.inflight=false;
    if(meta){
     MT.pending.delete(f.timestamp);
     credit(meta.seq);
     const decodeUs=(outNow-meta.rx)*1000;
     const networkUs=MT.rtt.length?Math.min(...MT.rtt)/2:0;
     requestAnimationFrame(()=>{
      const presUs=(performance.now()-outNow)*1000;
      const e2e=meta.captureUs+meta.encodeUs+networkUs+decodeUs+presUs;
      if(e2e>0&&e2e<=3e6){
       MT.samples.push({capture:meta.captureUs,encoder:meta.encodeUs,network:networkUs,decode:decodeUs,presentation:presUs,e2e});
       if(MT.samples.length>64)MT.samples.shift();
      }
     });
    }
    mtSubmitQueued();
   },
   error:err=>{lastError='decoder: '+err;status(lastError,true,true)}
  });
  dec.configure({codec:cfg.codec,description:b64(cfg.description),codedWidth:cfg.width,codedHeight:cfg.height,optimizeForLatency:true,hardwareAcceleration:'prefer-hardware'});
  status('connected '+cfg.codec);
 }catch(err){lastError='WebCodecs: '+err;status(lastError,true,true)}
}
function pauseStream(){
 if(ended||paused)return;
 paused=true;
 if(ws&&ws.readyState===1)send({t:'pause',paused:true});
 creditOutstanding();
 MT.gen++;
 try{dec?.close()}catch(_){}
 dec=null;
 releaseKeys();
 try{if(document.pointerLockElement)document.exitPointerLock()}catch(_){}
 audioPending=[];
 if(audioCtx){
  try{audioNode?.port.postMessage({clear:true})}catch(_){}
  try{audioCtx.suspend().catch(()=>{})}catch(_){}
 }
}
function resumeStream(){
 if(!paused)return;
 paused=false;
 if(ws&&ws.readyState===1)send({t:'pause',paused:false});
 MT.samples=[];MT.rx=[];MT.rtt=[];MT.queued=null;MT.pending.clear();MT.inflight=false;
 applyCanvasLayout();
 if(cfg){
  configureDecoder();
  if(cfg.audio&&audioEnabled){
   if(!audioCtx)startAudio(cfg.audio.rate);
   else {
    try{audioNode?.port.postMessage({clear:true})}catch(_){}
    audioCtx.resume().catch(()=>{});
   }
  }
 } else if(audioCtx){
  audioCtx.resume().catch(()=>{});
 }
 updateControls();updateMetrics();
}
async function onWsMessage(e){
 if(typeof e.data==='string'){
  const msg=JSON.parse(e.data);
  if(msg.type==='error'){lastError=msg.message;status(msg.message,true,true);return}
  if(msg.type==='pong'){
   const rtt=Math.max(1,Math.round(performance.now()*1000-msg.c));
   MT.rtt.push(rtt);if(MT.rtt.length>16)MT.rtt.shift();
   return;
  }
  if(msg.type==='ended'){ended=true;lastError=(msg.app?msg.app+': ':'')+'session ended';status(lastError,true);if(returnUrl)location.replace(returnUrl);return}
  cfg=msg;
  if(!('VideoDecoder' in window)){lastError='WebCodecs is unavailable. Use HTTPS or localhost (or Chrome --unsafely-treat-insecure-origin-as-secure), and a WebCodecs-capable browser.';status(lastError,true,true);return}
  applyCanvasLayout();
  if(paused){updateMetrics();return}
  configureDecoder();
  if(cfg.audio&&audioEnabled&&!audioCtx)startAudio(cfg.audio.rate);
  updateMetrics();
 }else{
  const all=new Uint8Array(e.data);if(all.length<9)return;
  const kind=all[0];
  if(kind===0){
   if(all.length<25)return;
   const dv=new DataView(all.buffer,all.byteOffset,25);
   const captureUs=dv.getUint32(9,true);
   const encodeUs=dv.getUint32(13,true);
   const seq=Number(dv.getBigUint64(17,true));
   if(paused||!dec){credit(seq);return}
   const data=all.subarray(25);
   const tRx=performance.now();
   MT.rx.push({t:tRx,b:data.length});
   while(MT.rx.length&&tRx-MT.rx[0].t>1000)MT.rx.shift();
   if(MT.queued)credit(MT.queued.seq);
   MT.queued={seq,data,tRx,captureUs,encodeUs};
   mtSubmitQueued();
  }else if(kind===1){
   if(paused||!audioEnabled)return;
   const stamp=Number(new DataView(all.buffer,all.byteOffset+1,8).getBigUint64(0,true));
   const data=all.subarray(9);
   try{playAudio(data,stamp)}catch(err){status('audio: '+err,true,true)}
  }
 }
}
function onWsOpen(){
 if(paused&&ws&&ws.readyState===1)ws.send(JSON.stringify({t:'pause',paused:true}));
 const ping=()=>{if(ws&&ws.readyState===1)ws.send(JSON.stringify({t:'ping',c:Math.round(performance.now()*1000)}))};
 ping();MT.pingTimer=setInterval(ping,2000);
}
function cleanupStream(){
 clearInterval(MT.pingTimer);
 releaseKeys();
 try{if(document.pointerLockElement)document.exitPointerLock()}catch(_){}
 try{audioNode?.disconnect()}catch(_){}
 try{audioCtx?.close()}catch(_){}
 audioNode=null;audioCtx=null;gainNode=null;audioPending=[];muted=false;paused=false;
 try{dec?.close()}catch(_){}
 dec=null;cfg=null;MT.pending.clear();MT.queued=null;MT.inflight=false;MT.gen++;
}
function onWsClose(){
 cleanupStream();
 const wasEnded=ended;
 if(!wasEnded){ended=true;if(!lastError)lastError='connection lost'}
 if(returnUrl&&wasEnded){location.replace(returnUrl);return}
 if(returnUrl&&!wasEnded){status(lastError||'connection lost',true,true);bend.textContent='Back';bend.title='Return to Mandala';bend.onclick=goReturn;updateControls();return}
 showSetup(wasEnded?(lastError||'Session ended'):(lastError||'Connection lost'),!wasEnded);
}
function startStream(){
 const opts=selectedStreamOptions();
 saveStreamConfig();
 scaleMode=opts.scale;
 audioEnabled=opts.audio;
 metricsOn=opts.metrics;
 ended=false;lastError='';cfg=null;captureOn=false;muted=false;paused=false;
 cleanupStream();
 MT.samples=[];MT.rx=[];MT.rtt=[];MT.pending.clear();MT.lastPts=0;MT.queued=null;MT.inflight=false;MT.gen++;
 keysDown.clear();suppressed.clear();gpPrev.clear();
 setup.classList.add('off');
 c.style.display='block';
 c.style.width='100vw';c.style.height='100vh';c.style.left='0';c.style.top='0';
 ui.style.display='flex';
 m.classList.remove('show');
 bend.textContent='End';bend.title='End session (Ctrl+Alt+Q)';bend.onclick=endSession;
 bcap.textContent='Grab';bcap.classList.remove('on');
 bfs.textContent='Fullscreen';
 ui.classList.remove('off');
 status('connecting…',true);
 const qs=new URLSearchParams(launchInfo?'':location.search);
 qs.set('width',String(opts.width));
 qs.set('height',String(opts.height));
 qs.set('fps',String(opts.fps));
 qs.set('bitrate',String(opts.bitrate));
 qs.set('pacing',opts.pacing);
 qs.set('audio',opts.audio?'1':'0');
 try{
  ws=new WebSocket((location.protocol==='https:'?'wss://':'ws://')+location.host+'/ws?'+qs.toString());
 }catch(err){
  lastError='websocket: '+err;ended=true;showSetup(lastError,true);return;
 }
 ws.binaryType='arraybuffer';
 ws.onmessage=onWsMessage;
 ws.onopen=onWsOpen;
 ws.onerror=()=>{if(!lastError)lastError='connection error'};
 ws.onclose=onWsClose;
}
startBtn.onclick=startStream;
loadStreamConfig();
showSetup('Ready to stream');
</script></body></html>
"##;

const PAIR_HTML: &str = r##"<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>arsa web — pair browser</title>
<link rel="icon" href="/favicon.ico" sizes="any">
<link rel="icon" type="image/svg+xml" href="/favicon.svg">
<link rel="icon" type="image/png" sizes="32x32" href="/favicon-32.png">
<link rel="apple-touch-icon" sizes="180x180" href="/apple-touch-icon.png">
<link rel="manifest" href="/site.webmanifest">
<meta name="theme-color" content="#0b1328">
<style>
:root{color-scheme:dark}
*{box-sizing:border-box}
html,body{margin:0;height:100%}
body{display:flex;align-items:center;justify-content:center;background:#10141c;color:#e8edf4;font:14px/1.5 system-ui,sans-serif}
.card{width:min(420px,calc(100vw - 32px));padding:28px;border:1px solid #2a3442;border-radius:12px;background:#161c26;box-shadow:0 20px 60px rgba(0,0,0,.35)}
h1{margin:0 0 8px;font-size:22px}
p{margin:0 0 14px;color:#a9b4c2}
#msg{margin:18px 0;padding:12px;border:1px solid #2a3442;border-radius:8px;background:#1e2632;color:#e8edf4}
#msg.err{border-color:#8a3d3d;color:#ffb4b4;background:#2a1d20}
label{display:block;margin:0 0 7px;color:#a9b4c2;font-size:12px;text-transform:uppercase;letter-spacing:.06em}
input{width:100%;margin-bottom:12px;padding:12px 14px;border:1px solid #2a3442;border-radius:8px;background:#1e2632;color:#e8edf4;font-size:22px;letter-spacing:.25em;text-align:center;outline:none}
input:focus{border-color:#4f8cff}
button{width:100%;padding:11px;border:1px solid transparent;border-radius:8px;background:#4f8cff;color:#fff;font:600 14px system-ui,sans-serif;cursor:pointer}
button:hover{filter:brightness(1.1)}
#newCode{margin-top:10px;background:#1e2632;border-color:#2a3442;color:#e8edf4;font-weight:500}
.note{margin:18px 0 0;font-size:12px;color:#768292}
[hidden]{display:none!important}
</style></head><body><main class="card">
<h1>arsa web</h1>
<p>This browser is not paired with the arsa server.</p>
<div id="msg">Requesting a pairing code…</div>
<form id="pairForm" hidden>
    <label for="pin">PIN printed in the arsa-server console/log</label>
    <input id="pin" name="pin" type="text" inputmode="numeric" pattern="[0-9]*" maxlength="8" autocomplete="one-time-code" autofocus>
    <button type="submit">Pair browser</button>
</form>
<button id="newCode" type="button" hidden>Request a new PIN</button>
<p class="note">The server prints a one-time PIN when this page requests pairing. Answering requires HTTPS unless you are on localhost.</p>
</main>
<script>
const msg=document.getElementById('msg'),form=document.getElementById('pairForm'),pin=document.getElementById('pin'),newCode=document.getElementById('newCode');
let pairId='',busy=false;
function setMsg(text,err=false){msg.textContent=text;msg.className=err?'err':''}
async function post(path,body){
    const res=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body||{})});
    let data={};try{data=await res.json()}catch(_){}
    if(!res.ok)throw new Error(data.error||('HTTP '+res.status));
    return data;
}
async function start(){
    if(busy)return;
    busy=true;form.hidden=true;newCode.hidden=true;setMsg('Requesting a pairing code…');
    try{
        const data=await post('/auth/pair/start',{});
        pairId=data.pair_id;
        setMsg('Enter the 6-digit PIN printed in the arsa-server console/log.');
        form.hidden=false;newCode.hidden=false;pin.value='';pin.focus();
    }catch(err){
        setMsg(err.message||String(err),true);newCode.hidden=false;
    }finally{busy=false}
}
form.addEventListener('submit',async e=>{
    e.preventDefault();
    if(!pairId||busy)return;
    busy=true;setMsg('Checking PIN…');
    try{
        await post('/auth/pair/finish',{pair_id:pairId,pin:pin.value.trim()});
        setMsg('Paired. Loading stream…');
        location.reload();
    }catch(err){
        setMsg(err.message||String(err),true);pin.select();busy=false;
    }
});
newCode.addEventListener('click',start);
start();
</script></body></html>"##;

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
    fn return_url_and_index_render_helpers() {
        assert!(valid_return_url("https://mandala.example/"));
        assert!(valid_return_url("http://127.0.0.1:5000/"));
        assert!(!valid_return_url("javascript:alert(1)"));
        assert!(!valid_return_url("https://example.com/a b"));
        assert_eq!(render_index_page(None), INDEX_HTML);
        assert!(INDEX_HTML.contains("window.__ARSA_LAUNCH__||null"));
    }

    #[test]
    fn web_branding_assets_are_embedded_and_linked() {
        for path in [
            "/favicon.ico",
            "/favicon.svg",
            "/favicon-32.png",
            "/apple-touch-icon.png",
            "/icon-192.png",
            "/icon-512.png",
            "/site.webmanifest",
        ] {
            let asset = web_asset(path).unwrap_or_else(|| panic!("missing {path}"));
            assert!(!asset.body.is_empty(), "{path}");
        }
        for path in [
            "/favicon-32.png",
            "/apple-touch-icon.png",
            "/icon-192.png",
            "/icon-512.png",
        ] {
            assert!(web_asset(path).unwrap().body.starts_with(b"\x89PNG\r\n\x1a\n"));
        }
        let manifest_bytes = web_asset("/site.webmanifest").unwrap().body;
        let manifest: serde_json::Value =
            serde_json::from_str(std::str::from_utf8(manifest_bytes).unwrap()).unwrap();
        assert_eq!(manifest["name"], "arsa web");
        assert_eq!(manifest["icons"].as_array().unwrap().len(), 2);
        assert!(web_asset("/nope").is_none());
        for html in [INDEX_HTML, PAIR_HTML] {
            assert!(html.contains(r#"rel="manifest" href="/site.webmanifest""#));
            assert!(html.contains(r#"rel="icon" type="image/svg+xml" href="/favicon.svg""#));
            assert!(html.contains(r#"rel="apple-touch-icon" sizes="180x180""#));
        }
    }

    #[test]
    fn auth_headers_are_parsed_and_origin_checked() {
        let head = "POST /ws HTTP/1.1\r\nHost: play.example.com\r\nX-Forwarded-Proto: https\r\nCookie: x=1; arsa_web=abcdef\r\nOrigin: https://play.example.com\r\n";
        assert_eq!(header_value(head, "host"), Some("play.example.com"));
        assert_eq!(cookie_value(head, WEB_COOKIE), Some("abcdef"));
        assert!(is_https(head));
        assert!(pairing_transport_ok(head));
        assert!(origin_allowed(head));

        let bad_origin = head.replace("https://play.example.com", "https://evil.example");
        assert!(!origin_allowed(&bad_origin));
        let local = "GET / HTTP/1.1\r\nHost: localhost:4792\r\nOrigin: http://localhost:4792\r\n";
        assert!(host_is_loopback(local));
        assert!(pairing_transport_ok(local));
        assert!(origin_allowed(local));
        let remote_http = "Host: arsa.example.com\r\n";
        assert!(!pairing_transport_ok(remote_http));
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
    fn web_stream_query_options_apply() {
        let cap = resolve_web_stream("fps=30&bitrate=20000&pacing=cap-fps", 0);
        assert_eq!(cap.stream.fps, 30);
        assert_eq!(cap.stream.bitrate_kbps, 20_000);
        assert_eq!(cap.cap_period, Some(Duration::from_millis(33)));
        assert!(cap.pace == rdma_display_pacing::Pace::Auto);

        let latency = resolve_web_stream("pacing=latency&fps=60&bitrate=8000", 50_000);
        assert_eq!(latency.stream.fps, 60);
        assert_eq!(latency.stream.bitrate_kbps, 8_000);
        assert!(latency.pace == rdma_display_pacing::Pace::Latency);

        let smooth = resolve_web_stream("pacing=smoothness", 50_000);
        assert_eq!(smooth.stream.bitrate_kbps, 50_000);
        assert!(smooth.pace == rdma_display_pacing::Pace::Smooth);

        let defaults = resolve_web_stream("fps=999&bitrate=abc&pacing=nope", 0);
        assert_eq!(defaults.stream.fps, 0);
        assert_eq!(defaults.stream.bitrate_kbps, 0);
        assert!(defaults.pace == rdma_display_pacing::Pace::Auto);
    }

    #[test]
    fn web_has_stream_config_screen_and_minimal_controls() {
        for token in [
            "id=\"setup\"",
            "id=\"resSel\"",
            "id=\"fpsSel\"",
            "id=\"bitrateEl\"",
            "id=\"pacingSel\"",
            "id=\"scaleSel\"",
            "id=\"audioChk\"",
            "id=\"metricsChk\"",
            "id=\"startBtn\"",
            "visibilitychange",
            "{t:'pause'",
            "id=\"bcap\"",
            "id=\"bfs\"",
            "id=\"bend\"",
        ] {
            assert!(INDEX_HTML.contains(token), "missing {token:?}");
        }
        for removed in ["id=\"bst\"", "id=\"bau\"", ">Metrics</button>", ">Audio</button>"] {
            assert!(!INDEX_HTML.contains(removed), "unexpected {removed:?}");
        }
    }

    #[test]
    fn index_has_unified_metrics_panel() {
        for token in [
            "mtStage('Capture'",
            "mtStage('Encoder'",
            "mtStage('Network'",
            "mtStage('Decode'",
            "mtStage('Presentation'",
            "'End-to-end'",
            "type==='pong'",
            "requestAnimationFrame",
            "s.capture/1000",
            "s.e2e/1000",
            "t:'credit'",
            "getBigUint64(17,true)",
            "MT-BEGIN",
            "mtFormat(",
        ] {
            assert!(INDEX_HTML.contains(token), "missing {token:?}");
        }
    }

    #[test]
    fn web_js_metrics_matches_shared_rust_renderer() {
        let begin = INDEX_HTML
            .find("// MT-BEGIN")
            .expect("metrics JS start marker");
        let end = INDEX_HTML
            .find("// MT-END")
            .expect("metrics JS end marker");
        let js = &INDEX_HTML[begin..end];
        let script = format!(
            "{js}\nconst samples=[];for(let i=0;i<4;i++)samples.push({{capture:1500,encoder:3000,network:2000,decode:4000,presentation:5000,e2e:15500}});process.stdout.write(mtFormat(1920,1080,'avc1.4D002A',60.0,12.4,samples));"
        );
        let output = match std::process::Command::new("node")
            .arg("-e")
            .arg(script)
            .output()
        {
            Ok(output) => output,
            Err(_) => return, // node is optional for this cross-language check
        };
        assert!(
            output.status.success(),
            "node failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let mut window = rdma_display_client_core::metrics::MetricsWindow::new();
        for i in 0..4u64 {
            window.push(rdma_display_client_core::metrics::StageSample {
                id: i,
                capture_us: 1500,
                encoder_us: 3000,
                network_us: 2000,
                decode_us: 4000,
                presentation_us: 5000,
                end_to_end_us: 15500,
            });
        }
        let expected = window.render(60.0, 12.4, 1920, 1080, "avc1.4D002A");
        assert_eq!(String::from_utf8_lossy(&output.stdout), expected);
    }

    #[test]
    fn video_frame_carries_seq_header() {
        let frame = video_frame(0x1122_3344_5566_7788, 0x0102_0304_0506_0708, 1500, 2500, &[0xaa, 0xbb]);
        assert_eq!(frame.len(), 27);
        assert_eq!(frame[0], 0);
        assert_eq!(&frame[1..9], &0x0102_0304_0506_0708u64.to_le_bytes());
        assert_eq!(&frame[9..13], &1500u32.to_le_bytes());
        assert_eq!(&frame[13..17], &2500u32.to_le_bytes());
        assert_eq!(&frame[17..25], &0x1122_3344_5566_7788u64.to_le_bytes());
        assert_eq!(&frame[25..], &[0xaa, 0xbb]);
        assert_eq!(frame[0] & 0x0f, 0);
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

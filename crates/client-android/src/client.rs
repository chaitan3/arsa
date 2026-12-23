//! Android client orchestration: session lifecycle, state snapshots, and the
//! JNI-facing handle. Socket/protocol logic stays in `client-core`; Android
//! media/input/logging live in sibling adapter modules.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

use anyhow::{anyhow, Context, Result};
use jni::objects::GlobalRef;
use jni::JavaVM;

use rdma_display_client_core::auth::AuthPaths;
use rdma_display_client_core::settings::StreamSettings;
use rdma_display_client_core::tcp::{
    connect_tcp, list_apps, resolve_server, ConnectConfig, ControlEvent, SessionStats, TcpSession,
};
use rdma_display_codec::Codec;

use crate::input::InputState;
use crate::jni_support::prompt_pin;
use crate::media::{DecodeMetrics, SurfaceStore};
use crate::metrics::AndroidMetrics;
use crate::state::UiState;
use crate::{audio, media};

struct ActiveSession {
    tcp: TcpSession,
    input: Arc<InputState>,
    stop: Arc<AtomicBool>,
    threads: Vec<JoinHandle<()>>,
    stats: Arc<SessionStats>,
}

struct Inner {
    storage: PathBuf,
    client_name: String,
    vm: JavaVM,
    callback: GlobalRef,
    ui: Mutex<UiState>,
    meta: Arc<Mutex<(u32, u32)>>,
    decode: Arc<DecodeMetrics>,
    metrics: Arc<AndroidMetrics>,
    surface: Arc<SurfaceStore>,
    input: Mutex<Option<Arc<InputState>>>,
    session: Mutex<Option<ActiveSession>>,
    paused: AtomicBool,
    muted: Arc<AtomicBool>,
    generation: AtomicU64,
}

impl Inner {
    fn set_status(&self, status: &str, message: &str) {
        let mut ui = self.ui.lock().unwrap();
        ui.status = status.into();
        ui.message = message.into();
    }
    fn set_connected(&self, tcp: &TcpSession) {
        let mut ui = self.ui.lock().unwrap();
        ui.status = "connected".into();
        ui.message = format!("{}x{} {}", tcp.meta.width, tcp.meta.height, tcp.codec.name());
        ui.width = tcp.meta.width;
        ui.height = tcp.meta.height;
        ui.codec = tcp.codec.name().into();
        ui.fps = tcp.settings.fps;
        ui.bitrate_kbps = tcp.settings.bitrate_kbps;
        ui.frame_pacing = tcp.settings.frame_pacing.label().into();
        ui.audio = tcp.settings.audio;
        self.meta.lock().unwrap().0 = tcp.meta.width;
        self.meta.lock().unwrap().1 = tcp.meta.height;
    }
    fn stop_session(&self) {
        self.paused.store(false, Ordering::SeqCst);
        self.generation.fetch_add(1, Ordering::SeqCst);
        let active = self.session.lock().unwrap().take();
        if let Some(active) = active {
            active.stop.store(true, Ordering::SeqCst);
            active.tcp.stop();
            active.input.release_all();
            active.input.set_sender(None);
            for t in active.threads {
                let _ = t.join();
            }
            drop(active.tcp);
        }
        *self.input.lock().unwrap() = None;
    }
    fn set_paused(&self, paused: bool) {
        self.paused.store(paused, Ordering::SeqCst);
        if let Some(active) = self.session.lock().unwrap().as_ref() {
            active.tcp.set_paused(paused);
        }
    }
    fn stats_snapshot(&self) -> rdma_display_client_core::tcp::StatsSnapshot {
        self.session
            .lock()
            .unwrap()
            .as_ref()
            .map(|s| s.stats.snapshot())
            .unwrap_or_default()
    }
}

/// Tear down the active session on a terminal server/connection/decoder
/// failure, preserving the terminal status/message in the UI state. Safe to
/// call from any session thread: joins happen on a separate cleanup thread.
fn terminate_session(inner: Arc<Inner>, gen: u64, status: &str, message: String) {
    if inner
        .generation
        .compare_exchange(gen, gen.wrapping_add(1), Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        return;
    }
    let expected = gen.wrapping_add(1);
    let active = {
        let mut ui = inner.ui.lock().unwrap();
        if inner.generation.load(Ordering::SeqCst) != expected {
            return;
        }
        if matches!(ui.status.as_str(), "connected" | "connecting" | "pairing") {
            ui.status = status.into();
            ui.message = message;
        }
        inner.session.lock().unwrap().take()
    };
    inner.paused.store(false, Ordering::SeqCst);
    if let Some(active) = active {
        active.stop.store(true, Ordering::SeqCst);
        active.tcp.stop();
        active.input.release_all();
        active.input.set_sender(None);
        {
            let mut input = inner.input.lock().unwrap();
            if input.as_ref().is_some_and(|i| Arc::ptr_eq(i, &active.input)) {
                *input = None;
            }
        }
        let _ = thread::Builder::new()
            .name("arsa-cleanup".into())
            .spawn(move || {
                for t in active.threads {
                    let _ = t.join();
                }
                drop(active.tcp);
            });
    }
}

pub struct NativeClient {
    inner: Arc<Inner>,
}


fn make_prompt(inner: Arc<Inner>) -> impl FnOnce() -> Result<String> {
    move || {
        inner.set_status("pairing", "Enter the PIN shown on the server");
        prompt_pin(&inner.vm, &inner.callback)
    }
}

fn spawn_session(inner: Arc<Inner>, host: String, port: u16, settings: StreamSettings, app: String) {
    inner.stop_session();
    inner.paused.store(false, Ordering::SeqCst);
    let gen = inner.generation.fetch_add(1, Ordering::SeqCst) + 1;
    {
        let mut ui = inner.ui.lock().unwrap();
        ui.status = "connecting".into();
        ui.message = format!("Connecting to {host}:{port}");
        ui.host = host.clone();
        ui.app = app.clone();
        ui.width = settings.width;
        ui.height = settings.height;
        ui.codec = "H.264".into();
        ui.fps = settings.fps;
        ui.bitrate_kbps = settings.bitrate_kbps;
        ui.frame_pacing = settings.frame_pacing.label().into();
        ui.audio = settings.audio;
    }
    inner.decode.reset();
    inner.metrics.reset();
    let thread_inner = inner.clone();
    let join = thread::Builder::new()
        .name("arsa-connect".into())
        .spawn(move || {
            let result = (|| -> Result<()> {
                let inner = thread_inner.clone();
                let addr = resolve_server(&host, port)?;
                let prompt = make_prompt(inner.clone());
                let config = ConnectConfig {
                    addr,
                    server_name: host.clone(),
                    client_name: inner.client_name.clone(),
                    auth_paths: AuthPaths::in_dir(&inner.storage),
                    settings: settings.clone(),
                    allowed_codecs: vec![Codec::H264],
                    app: if app.trim().is_empty() {
                        None
                    } else {
                        Some(app.clone())
                    },
                    game_source: None,
                    game_key: None,
                    metrics: true,
                };
                let mut tcp = connect_tcp(config, prompt)?;
                if inner.generation.load(Ordering::SeqCst) != gen {
                    tcp.stop();
                    return Ok(());
                }
                if inner.surface.get().is_none() {
                    anyhow::bail!("SurfaceView not ready");
                }
                inner.set_connected(&tcp);
                let stop = Arc::new(AtomicBool::new(false));
                let pause = tcp.pause_state();
                if inner.paused.load(Ordering::SeqCst) {
                    tcp.set_paused(true);
                }
                let surface_store = inner.surface.clone();
                let input_state = Arc::new(InputState::new(inner.meta.clone()));
                input_state.set_sender(Some(tcp.input_sender()));
                *inner.input.lock().unwrap() = Some(input_state.clone());
                let stats = tcp.stats.clone();
                let control = tcp.control_sender();
                let mut threads = Vec::new();

                let video = tcp
                    .take_video_receiver()
                    .ok_or_else(|| anyhow!("video receiver unavailable"))?;
                {
                    let vm = match unsafe { JavaVM::from_raw(inner.vm.get_java_vm_pointer()) } {
                        Ok(v) => v,
                        Err(e) => {
                            log::error!("clone JavaVM: {e}");
                            return Ok(());
                        }
                    };
                    let decode = inner.decode.clone();
                    let stop = stop.clone();
                    let decoder_probe = crate::jni_support::select_avc_decoder(&vm, &inner.callback);
                    if let Some((name, low_latency)) = decoder_probe.as_ref() {
                        log::info!(
                            "[media] selected H.264 decoder {:?} (FEATURE_LowLatency={low_latency})",
                            name
                        );
                    }
                    let slot_len = tcp.slot_len;
                    let width = tcp.meta.width;
                    let height = tcp.meta.height;
                    let stats2 = stats.clone();
                    let inner3 = inner.clone();
                    let metrics_state = inner.metrics.clone();
                    let pause_decode = pause.clone();
                    threads.push(
                        thread::Builder::new()
                            .name("arsa-decode".into())
                            .spawn(move || {
                                let result = media::decode_loop(
                                    vm,
                                    surface_store,
                                    video,
                                    stats2,
                                    decode,
                                    metrics_state,
                                    slot_len,
                                    width,
                                    height,
                                    stop,
                                    pause_decode,
                                    decoder_probe,
                                );
                                if let Err(e) = &result {
                                    log::error!("decode loop ended: {e:#}");
                                    terminate_session(
                                        inner3,
                                        gen,
                                        "ended",
                                        format!("video decoder stopped: {e:#}"),
                                    );
                                }
                            })
                            .context("spawn decoder")?,
                    );
                }

                if settings.audio {
                    if let Some(audio_rx) = tcp.take_audio_receiver() {
                        let stop = stop.clone();
                        let muted = inner.muted.clone();
                        let pause_audio = pause.clone();
                        threads.push(
                            thread::Builder::new()
                                .name("arsa-audio".into())
                                .spawn(move || {
                                    audio::audio_loop(audio_rx, stop, muted, pause_audio)
                                })
                                .context("spawn audio")?,
                        );
                    }
                }

                if let Some(events) = tcp.take_events() {
                    let inner4 = inner.clone();
                    let stop = stop.clone();
                    threads.push(
                        thread::Builder::new()
                            .name("arsa-events".into())
                            .spawn(move || {
                                let mut last_ping = std::time::Instant::now()
                                    - std::time::Duration::from_secs(10);
                                loop {
                                    if stop.load(Ordering::SeqCst)
                                        || inner4.generation.load(Ordering::SeqCst) != gen
                                    {
                                        break;
                                    }
                                    if last_ping.elapsed() >= std::time::Duration::from_secs(2) {
                                        last_ping = std::time::Instant::now();
                                        control.ping(rdma_display_proto::unix_now_us());
                                    }
                                    let ev = match events.recv_timeout(std::time::Duration::from_millis(100)) {
                                        Ok(ev) => ev,
                                        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue,
                                        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
                                    };
                                    match ev {
                                        ControlEvent::Meta(m) => {
                                            let mut meta = inner4.meta.lock().unwrap();
                                            if meta.0 == 0 || meta.1 == 0 {
                                                *meta = (m.width, m.height);
                                            }
                                            let mut ui = inner4.ui.lock().unwrap();
                                            ui.width = m.width;
                                            ui.height = m.height;
                                        }
                                        ControlEvent::Rumble(r) => {
                                            log::debug!("[input] rumble {:?}", r);
                                        }
                                        ControlEvent::Stamp(s) => {
                                            inner4.metrics.on_stamp(s);
                                        }
                                        ControlEvent::Pong { c0, c2, .. } => {
                                            inner4.metrics.on_pong(c0, c2);
                                        }
                                        ControlEvent::Ended { code, reason } => {
                                            let message = if reason.is_empty() {
                                                "Session ended".to_string()
                                            } else {
                                                reason
                                            };
                                            log::info!(
                                                "[session] ended (code {:?}): {}",
                                                code,
                                                message
                                            );
                                            terminate_session(
                                                inner4.clone(),
                                                gen,
                                                "ended",
                                                message,
                                            );
                                            break;
                                        }
                                    }
                                }
                            })
                            .context("spawn events")?,
                    );
                }

                let active = ActiveSession {
                    tcp,
                    input: input_state,
                    stop,
                    threads,
                    stats,
                };
                let mut slot = inner.session.lock().unwrap();
                if inner.generation.load(Ordering::SeqCst) == gen {
                    if inner.paused.load(Ordering::SeqCst) {
                        active.tcp.set_paused(true);
                    }
                    *slot = Some(active);
                } else {
                    drop(slot);
                    // A stop or failure raced the connect: clean it up.
                    active.stop.store(true, Ordering::SeqCst);
                    active.tcp.stop();
                    active.input.release_all();
                    active.input.set_sender(None);
                    for t in active.threads {
                        let _ = t.join();
                    }
                    drop(active.tcp);
                }
                Ok(())
            })();
            if let Err(e) = result {
                if thread_inner.generation.load(Ordering::SeqCst) == gen {
                    thread_inner.set_status("error", &format!("{e:#}"));
                }
            }
        });
    if let Err(e) = join {
        inner.set_status("error", &format!("spawn connect: {e}"));
    }
}

impl NativeClient {
    pub(crate) fn create(
        storage: PathBuf,
        client_name: String,
        vm: JavaVM,
        callback: GlobalRef,
    ) -> NativeClient {
        let inner = Arc::new(Inner {
            storage,
            client_name,
            vm,
            callback,
            ui: Mutex::new(UiState::default()),
            meta: Arc::new(Mutex::new((0, 0))),
            decode: Arc::new(DecodeMetrics::default()),
            metrics: Arc::new(AndroidMetrics::new()),
            surface: Arc::new(SurfaceStore::new()),
            input: Mutex::new(None),
            session: Mutex::new(None),
            paused: AtomicBool::new(false),
            muted: Arc::new(AtomicBool::new(false)),
            generation: AtomicU64::new(0),
        });
        NativeClient { inner }
    }

    pub(crate) fn set_surface(&self, surface: Option<GlobalRef>) {
        // Surface loss (backgrounding) only pauses/rebinds the decoder; the
        // session itself is killed explicitly by nativeStop/nativeDestroy.
        self.inner.surface.set(surface);
    }

    pub(crate) fn set_paused(&self, paused: bool) {
        self.inner.set_paused(paused);
    }

    pub(crate) fn connect(&self, host: String, port: i32, settings_json: &str, app: String) {
        let settings = match StreamSettings::from_json(settings_json) {
            Ok(s) => s,
            Err(e) => {
                self.inner.set_status("error", &format!("settings: {e:#}"));
                return;
            }
        };
        let port = if port <= 0 { 4791 } else { port as u16 };
        spawn_session(self.inner.clone(), host, port, settings, app);
    }

    pub(crate) fn list_apps_json(&self, host: &str, port: i32) -> String {
        let result = (|| -> Result<String> {
            let port = if port <= 0 { 4791 } else { port as u16 };
            let addr = resolve_server(host, port)?;
            let paths = AuthPaths::in_dir(&self.inner.storage);
            let prompt = make_prompt(self.inner.clone());
            let apps = list_apps(addr, host, &self.inner.client_name, &paths, prompt)?;
            Ok(serde_json::json!({"ok": true, "apps": apps}).to_string())
        })();
        match result {
            Ok(s) => s,
            Err(e) => serde_json::json!({"ok": false, "error": format!("{e:#}")}).to_string(),
        }
    }

    pub(crate) fn state_json(&self) -> String {
        let ui = self.inner.ui.lock().unwrap();
        let stats = self.inner.stats_snapshot();
        let decode_ms = self.inner.decode.decode_ms();
        let fps = self.inner.decode.fps();
        let frames = self.inner.decode.frames.load(Ordering::Relaxed);
        let codec = if ui.codec.is_empty() {
            "H.264"
        } else {
            ui.codec.as_str()
        };
        let metrics_text = self
            .inner
            .metrics
            .render(stats.rx_fps, stats.rx_mbps, ui.width, ui.height, codec);
        serde_json::json!({
            "status": ui.status,
            "message": ui.message,
            "host": ui.host,
            "app": ui.app,
            "width": ui.width,
            "height": ui.height,
            "fps": ui.fps,
            "bitrateKbps": ui.bitrate_kbps,
            "framePacing": ui.frame_pacing,
            "audio": ui.audio,
            "framesReceived": stats.frames_received,
            "framesDropped": stats.frames_dropped,
            "bytesReceived": stats.bytes_received,
            "framesDecoded": frames,
            "decodeMs": decode_ms,
            "decodeFps": fps,
            "metricsText": metrics_text,
        })
        .to_string()
    }

    pub(crate) fn stop_and_idle(&self) {
        self.inner.stop_session();
        self.inner.set_status("idle", "Disconnected");
    }

    pub(crate) fn with_input(&self, f: impl FnOnce(Arc<InputState>)) {
        if let Some(input) = self.inner.input.lock().unwrap().clone() {
            f(input);
        }
    }

    pub(crate) fn set_muted(&self, muted: bool) {
        self.inner.muted.store(muted, Ordering::Relaxed);
    }
}

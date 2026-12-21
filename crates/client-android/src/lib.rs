#![cfg(target_os = "android")]

//! Rust Android adapter: JNI surface + shared client core + NDK media/audio.

mod audio;
mod input;
mod media;

use std::ffi::CString;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

use anyhow::{anyhow, Context, Result};
use jni::objects::{GlobalRef, JClass, JObject, JString};
use jni::sys::{jboolean, jfloat, jint, jlong, jstring};
use jni::{JNIEnv, JavaVM};

use rdma_display_client_core::auth::AuthPaths;
use rdma_display_client_core::settings::StreamSettings;
use rdma_display_client_core::tcp::{
    connect_tcp, list_apps, resolve_server, ConnectConfig, ControlEvent, SessionStats, TcpSession,
};
use rdma_display_codec::Codec;

use crate::input::InputState;
use crate::media::DecodeMetrics;

const LOG_TAG: &[u8] = b"arsa-client\0";

struct AndroidLog;
static ANDROID_LOG: AndroidLog = AndroidLog;
impl log::Log for AndroidLog {
    fn enabled(&self, metadata: &log::Metadata) -> bool {
        metadata.level() <= log::Level::Info
    }
    fn log(&self, record: &log::Record) {
        if !self.enabled(record.metadata()) {
            return;
        }
        let prio = match record.level() {
            log::Level::Error => 6,
            log::Level::Warn => 5,
            log::Level::Info => 4,
            log::Level::Debug => 3,
            log::Level::Trace => 2,
        };
        let msg = CString::new(format!("{}", record.args())).unwrap_or_else(|_| CString::new("?").unwrap());
        unsafe {
            __android_log_write(
                prio as i32,
                LOG_TAG.as_ptr() as *const i8,
                msg.as_ptr() as *const i8,
            );
        }
    }
    fn flush(&self) {}
}

extern "C" {
    fn __android_log_write(prio: i32, tag: *const i8, text: *const i8) -> i32;
}

fn init_logger() {
    use std::sync::Once;
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        let _ = log::set_logger(&ANDROID_LOG);
        log::set_max_level(log::LevelFilter::Info);
    });
}

pub(crate) struct UiState {
    pub status: String,
    pub message: String,
    pub host: String,
    pub app: String,
    pub width: u32,
    pub height: u32,
    pub fps: u16,
    pub bitrate_kbps: u32,
    pub frame_pacing: String,
    pub audio: bool,
}

impl Default for UiState {
    fn default() -> Self {
        Self {
            status: "idle".into(),
            message: String::new(),
            host: String::new(),
            app: String::new(),
            width: 0,
            height: 0,
            fps: 0,
            bitrate_kbps: 0,
            frame_pacing: String::new(),
            audio: false,
        }
    }
}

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
    surface: Mutex<Option<GlobalRef>>,
    input: Mutex<Option<Arc<InputState>>>,
    session: Mutex<Option<ActiveSession>>,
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
        ui.fps = tcp.settings.fps;
        ui.bitrate_kbps = tcp.settings.bitrate_kbps;
        ui.frame_pacing = tcp.settings.frame_pacing.label().into();
        ui.audio = tcp.settings.audio;
        self.meta.lock().unwrap().0 = tcp.meta.width;
        self.meta.lock().unwrap().1 = tcp.meta.height;
    }
    fn stop_session(&self) {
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
    fn stats_snapshot(&self) -> rdma_display_client_core::tcp::StatsSnapshot {
        self.session
            .lock()
            .unwrap()
            .as_ref()
            .map(|s| s.stats.snapshot())
            .unwrap_or_default()
    }
}

pub struct NativeClient {
    inner: Arc<Inner>,
}

fn prompt_pin(vm: &JavaVM, callback: &GlobalRef) -> Result<String> {
    let mut env = vm.attach_current_thread().context("attach JNI for PIN prompt")?;
    let result = env
        .call_method(
            callback.as_obj(),
            "requestPin",
            "()Ljava/lang/String;",
            &[],
        )
        .context("NativeCallback.requestPin")?;
    let obj = result.l().context("requestPin result")?;
    if obj.is_null() {
        anyhow::bail!("pairing cancelled");
    }
    let js = JString::from(obj);
    let pin: String = env
        .get_string(&js)
        .context("read PIN string")?
        .into();
    let pin = pin.trim().to_string();
    if pin.is_empty() {
        anyhow::bail!("no PIN entered");
    }
    Ok(pin)
}

fn make_prompt(inner: Arc<Inner>) -> impl FnOnce() -> Result<String> {
    move || {
        inner.set_status("pairing", "Enter the PIN shown on the server");
        prompt_pin(&inner.vm, &inner.callback)
    }
}

fn spawn_session(inner: Arc<Inner>, host: String, port: u16, settings: StreamSettings, app: String) {
    inner.stop_session();
    let gen = inner.generation.fetch_add(1, Ordering::SeqCst) + 1;
    {
        let mut ui = inner.ui.lock().unwrap();
        ui.status = "connecting".into();
        ui.message = format!("Connecting to {host}:{port}");
        ui.host = host.clone();
        ui.app = app.clone();
        ui.width = settings.width;
        ui.height = settings.height;
        ui.fps = settings.fps;
        ui.bitrate_kbps = settings.bitrate_kbps;
        ui.frame_pacing = settings.frame_pacing.label().into();
        ui.audio = settings.audio;
    }
    inner.decode.reset();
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
                    metrics: false,
                };
                let mut tcp = connect_tcp(config, prompt)?;
                if inner.generation.load(Ordering::SeqCst) != gen {
                    tcp.stop();
                    return Ok(());
                }
                let surface = inner
                    .surface
                    .lock()
                    .unwrap()
                    .clone()
                    .ok_or_else(|| anyhow!("SurfaceView not ready"))?;
                inner.set_connected(&tcp);
                let stop = Arc::new(AtomicBool::new(false));
                let input_state = Arc::new(InputState::new(inner.meta.clone()));
                input_state.set_sender(Some(tcp.input_sender()));
                *inner.input.lock().unwrap() = Some(input_state.clone());
                let stats = tcp.stats.clone();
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
                    let slot_len = tcp.slot_len;
                    let width = tcp.meta.width;
                    let height = tcp.meta.height;
                    let stats2 = stats.clone();
                    let inner3 = inner.clone();
                    threads.push(
                        thread::Builder::new()
                            .name("arsa-decode".into())
                            .spawn(move || {
                                media::decode_loop(
                                    vm, surface, video, stats2, decode, slot_len, width, height, stop,
                                );
                                if inner3.generation.load(Ordering::SeqCst) == gen {
                                    let mut ui = inner3.ui.lock().unwrap();
                                    if ui.status == "connected" {
                                        ui.status = "ended".into();
                                        ui.message = "video decoder stopped".into();
                                    }
                                }
                            })
                            .context("spawn decoder")?,
                    );
                }

                if settings.audio {
                    if let Some(audio_rx) = tcp.take_audio_receiver() {
                        let stop = stop.clone();
                        let muted = inner.muted.clone();
                        threads.push(
                            thread::Builder::new()
                                .name("arsa-audio".into())
                                .spawn(move || audio::audio_loop(audio_rx, stop, muted))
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
                                loop {
                                    if stop.load(Ordering::SeqCst)
                                        || inner4.generation.load(Ordering::SeqCst) != gen
                                    {
                                        break;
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
                                        ControlEvent::Stamp(_) => {}
                                        ControlEvent::Ended { code, reason } => {
                                            stop.store(true, Ordering::SeqCst);
                                            if inner4.generation.load(Ordering::SeqCst) == gen {
                                                let mut ui = inner4.ui.lock().unwrap();
                                                ui.status = "ended".into();
                                                ui.message = reason;
                                                log::info!(
                                                    "[session] ended (code {:?}): {}",
                                                    code,
                                                    ui.message
                                                );
                                            }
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
                if inner.generation.load(Ordering::SeqCst) == gen {
                    *inner.session.lock().unwrap() = Some(active);
                } else {
                    // A stop raced the connect: clean it up.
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

// --- JNI entry points -------------------------------------------------------

#[no_mangle]
pub extern "system" fn Java_dev_arsa_client_NativeClient_nativeCreate(
    mut env: JNIEnv,
    _class: JClass,
    storage_dir: JString,
    client_name: JString,
    callback: JObject,
) -> jlong {
    init_logger();
    let result = (|| -> Result<NativeClient> {
        let storage: String = env
            .get_string(&storage_dir)
            .context("storageDir")?
            .into();
        let client_name: String = env
            .get_string(&client_name)
            .context("clientName")?
            .into();
        let vm = env.get_java_vm().context("get JavaVM")?;
        let callback = env
            .new_global_ref(&callback)
            .context("global ref callback")?;
        let inner = Arc::new(Inner {
            storage: PathBuf::from(storage),
            client_name,
            vm,
            callback,
            ui: Mutex::new(UiState::default()),
            meta: Arc::new(Mutex::new((0, 0))),
            decode: Arc::new(DecodeMetrics::default()),
            surface: Mutex::new(None),
            input: Mutex::new(None),
            session: Mutex::new(None),
            muted: Arc::new(AtomicBool::new(false)),
            generation: AtomicU64::new(0),
        });
        Ok(NativeClient { inner })
    })();
    match result {
        Ok(c) => Box::into_raw(Box::new(c)) as jlong,
        Err(e) => {
            log::error!("nativeCreate failed: {e:#}");
            0
        }
    }
}

#[no_mangle]
pub extern "system" fn Java_dev_arsa_client_NativeClient_nativeDestroy(
    _env: JNIEnv,
    _class: JClass,
    handle: jlong,
) {
    if handle == 0 {
        return;
    }
    let client = unsafe { Box::from_raw(handle as *mut NativeClient) };
    client.inner.stop_session();
}

#[no_mangle]
pub extern "system" fn Java_dev_arsa_client_NativeClient_nativeSetSurface(
    env: JNIEnv,
    _class: JClass,
    handle: jlong,
    surface: JObject,
) {
    if handle == 0 {
        return;
    }
    let client = unsafe { &*(handle as *const NativeClient) };
    let new_ref = if surface.is_null() {
        None
    } else {
        match env.new_global_ref(&surface) {
            Ok(r) => Some(r),
            Err(e) => {
                log::error!("new_global_ref(surface): {e}");
                None
            }
        }
    };
    // If the surface is destroyed, stop any running decoder before dropping it.
    if new_ref.is_none() {
        client.inner.stop_session();
    }
    *client.inner.surface.lock().unwrap() = new_ref;
}

#[no_mangle]
pub extern "system" fn Java_dev_arsa_client_NativeClient_nativeListApps(
    mut env: JNIEnv,
    _class: JClass,
    handle: jlong,
    host: JString,
    port: jint,
) -> jstring {
    let result = (|| -> Result<String> {
        if handle == 0 {
            anyhow::bail!("no client handle");
        }
        let client = unsafe { &*(handle as *const NativeClient) };
        let host: String = env.get_string(&host).context("host")?.into();
        let port = if port <= 0 { 4791 } else { port as u16 };
        let addr = resolve_server(&host, port)?;
        let paths = AuthPaths::in_dir(&client.inner.storage);
        let prompt = make_prompt(client.inner.clone());
        let apps = list_apps(
            addr,
            &host,
            &client.inner.client_name,
            &paths,
            prompt,
        )?;
        Ok(serde_json::json!({"ok": true, "apps": apps}).to_string())
    })();
    let payload = match result {
        Ok(s) => s,
        Err(e) => serde_json::json!({"ok": false, "error": format!("{e:#}")}).to_string(),
    };
    env.new_string(payload)
        .map(|s| s.into_raw())
        .unwrap_or(std::ptr::null_mut())
}

#[no_mangle]
pub extern "system" fn Java_dev_arsa_client_NativeClient_nativeConnect(
    mut env: JNIEnv,
    _class: JClass,
    handle: jlong,
    host: JString,
    port: jint,
    settings: JString,
    app: JString,
) {
    if handle == 0 {
        return;
    }
    let client = unsafe { &*(handle as *const NativeClient) };
    let host: String = env
        .get_string(&host)
        .map(Into::into)
        .unwrap_or_else(|_| String::new());
    let settings_text: String = env
        .get_string(&settings)
        .map(Into::into)
        .unwrap_or_else(|_| String::new());
    let app: String = env
        .get_string(&app)
        .map(Into::into)
        .unwrap_or_else(|_| String::new());
    let settings = match StreamSettings::from_json(&settings_text) {
        Ok(s) => s,
        Err(e) => {
            client.inner.set_status("error", &format!("settings: {e:#}"));
            return;
        }
    };
    let port = if port <= 0 { 4791 } else { port as u16 };
    spawn_session(client.inner.clone(), host, port, settings, app);
}

#[no_mangle]
pub extern "system" fn Java_dev_arsa_client_NativeClient_nativeStop(
    _env: JNIEnv,
    _class: JClass,
    handle: jlong,
) {
    if handle == 0 {
        return;
    }
    let client = unsafe { &*(handle as *const NativeClient) };
    client.inner.stop_session();
    client.inner.set_status("idle", "Disconnected");
}

#[no_mangle]
pub extern "system" fn Java_dev_arsa_client_NativeClient_nativeGetState(
    env: JNIEnv,
    _class: JClass,
    handle: jlong,
) -> jstring {
    let payload = if handle == 0 {
        serde_json::json!({"status":"error","message":"no client handle"}).to_string()
    } else {
        let client = unsafe { &*(handle as *const NativeClient) };
        let ui = client.inner.ui.lock().unwrap();
        let stats = client.inner.stats_snapshot();
        let decode_ms = client.inner.decode.decode_ms();
        let fps = client.inner.decode.fps();
        let frames = client.inner.decode.frames.load(Ordering::Relaxed);
        let json = serde_json::json!({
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
        });
        json.to_string()
    };
    env.new_string(payload)
        .map(|s| s.into_raw())
        .unwrap_or(std::ptr::null_mut())
}

fn with_input(handle: jlong, f: impl FnOnce(Arc<InputState>)) {
    if handle == 0 {
        return;
    }
    let client = unsafe { &*(handle as *const NativeClient) };
    if let Some(input) = client.inner.input.lock().unwrap().clone() {
        f(input);
    }
}

#[no_mangle]
pub extern "system" fn Java_dev_arsa_client_NativeClient_nativeKey(
    _env: JNIEnv,
    _class: JClass,
    handle: jlong,
    scan_code: jint,
    key_code: jint,
    down: jboolean,
) {
    with_input(handle, |i| i.key(scan_code, key_code, down != 0));
}

#[no_mangle]
pub extern "system" fn Java_dev_arsa_client_NativeClient_nativeTouch(
    _env: JNIEnv,
    _class: JClass,
    handle: jlong,
    action: jint,
    x: jfloat,
    y: jfloat,
    view_w: jint,
    view_h: jint,
) {
    with_input(handle, |i| i.touch(action, x, y, view_w, view_h));
}

#[no_mangle]
pub extern "system" fn Java_dev_arsa_client_NativeClient_nativeMouseAbs(
    _env: JNIEnv,
    _class: JClass,
    handle: jlong,
    x: jfloat,
    y: jfloat,
    view_w: jint,
    view_h: jint,
) {
    with_input(handle, |i| i.mouse_abs(x, y, view_w, view_h));
}

#[no_mangle]
pub extern "system" fn Java_dev_arsa_client_NativeClient_nativeMouseRel(
    _env: JNIEnv,
    _class: JClass,
    handle: jlong,
    dx: jfloat,
    dy: jfloat,
) {
    with_input(handle, |i| i.mouse_rel(dx, dy));
}

#[no_mangle]
pub extern "system" fn Java_dev_arsa_client_NativeClient_nativeButton(
    _env: JNIEnv,
    _class: JClass,
    handle: jlong,
    button: jint,
    down: jboolean,
) {
    with_input(handle, |i| i.button(button, down != 0));
}

#[no_mangle]
pub extern "system" fn Java_dev_arsa_client_NativeClient_nativeScroll(
    _env: JNIEnv,
    _class: JClass,
    handle: jlong,
    dy: jfloat,
) {
    with_input(handle, |i| i.scroll(dy));
}

#[no_mangle]
pub extern "system" fn Java_dev_arsa_client_NativeClient_nativeGamepadKey(
    _env: JNIEnv,
    _class: JClass,
    handle: jlong,
    device_id: jint,
    key_code: jint,
    down: jboolean,
) {
    with_input(handle, |i| i.gamepad_key(device_id, key_code, down != 0));
}

#[no_mangle]
pub extern "system" fn Java_dev_arsa_client_NativeClient_nativeGamepadAxis(
    _env: JNIEnv,
    _class: JClass,
    handle: jlong,
    device_id: jint,
    axis: jint,
    value: jfloat,
) {
    with_input(handle, |i| i.gamepad_axis(device_id, axis, value));
}

#[no_mangle]
pub extern "system" fn Java_dev_arsa_client_NativeClient_nativeReleaseInput(
    _env: JNIEnv,
    _class: JClass,
    handle: jlong,
) {
    with_input(handle, |i| i.release_all());
}

#[no_mangle]
pub extern "system" fn Java_dev_arsa_client_NativeClient_nativeSetMuted(
    _env: JNIEnv,
    _class: JClass,
    handle: jlong,
    muted: jboolean,
) {
    if handle == 0 {
        return;
    }
    let client = unsafe { &*(handle as *const NativeClient) };
    client.inner.muted.store(muted != 0, Ordering::Relaxed);
}

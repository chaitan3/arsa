//! Android `MediaCodec` H.264 decoder adapter.
//!
//! The shared core hands us decrypted Annex-B access units. The
//! `AndroidVideoDecoder` implementation of the platform `VideoDecoder` trait
//! configures a hardware decoder with the SPS/PPS from the first frame and
//! renders each decoded frame directly to the Activity's `Surface` via
//! `ANativeWindow`.

use std::ffi::{c_void, CString};
use std::os::raw::c_char;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use jni::objects::GlobalRef;
use jni::JavaVM;
use ndk::media::media_codec::MediaFormat;
use ndk::native_window::NativeWindow;
use ndk_sys as ffi;
use rdma_display_client_core::platform::{VideoConfig, VideoDecoder};
use rdma_display_client_core::tcp::{PauseState, SessionStats, VideoReceiver};
use rdma_display_codec::Codec;

use crate::metrics::AndroidMetrics;

#[link(name = "dl")]
extern "C" {
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

type FrameRenderedCallback =
    unsafe extern "C" fn(*mut ffi::AMediaCodec, *mut c_void, i64, i64);
type SetFrameRenderedFn = unsafe extern "C" fn(
    *mut ffi::AMediaCodec,
    Option<FrameRenderedCallback>,
    *mut c_void,
) -> ffi::media_status_t;

unsafe extern "C" fn frame_rendered_callback(
    _codec: *mut ffi::AMediaCodec,
    userdata: *mut c_void,
    media_time_us: i64,
    system_nano: i64,
) {
    if userdata.is_null() || system_nano <= 0 {
        return;
    }
    // SAFETY: userdata points at the AndroidMetrics Arc kept alive by the
    // owning NativeCodec until the callback is unregistered.
    let metrics = &*(userdata as *const AndroidMetrics);
    metrics.on_frame_rendered(media_time_us, (system_nano as u64) / 1000);
}

fn check_status(status: ffi::media_status_t, what: &str) -> Result<()> {
    if status.0 == 0 {
        Ok(())
    } else {
        anyhow::bail!("{what}: status {}", status.0)
    }
}

enum OutputEvent {
    Buffer {
        index: usize,
        info: ffi::AMediaCodecBufferInfo,
    },
    FormatChanged,
    BuffersChanged,
    TryAgainLater,
}

/// Minimal AMediaCodec wrapper that keeps the raw handle so the API-33
/// frame-rendered callback can be installed via dlsym without raising the
/// app's minSdk/link target.
struct NativeCodec {
    ptr: *mut ffi::AMediaCodec,
    _metrics: Option<Arc<AndroidMetrics>>,
    cb_fn: Option<SetFrameRenderedFn>,
    callback_enabled: bool,
}

impl NativeCodec {
    fn create_decoder(name: Option<&str>) -> Result<Self> {
        let ptr = if let Some(name) = name {
            let cname = CString::new(name).context("decoder name contains NUL")?;
            unsafe { ffi::AMediaCodec_createCodecByName(cname.as_ptr()) }
        } else {
            let mime = b"video/avc\0";
            unsafe { ffi::AMediaCodec_createDecoderByType(mime.as_ptr().cast()) }
        };
        if ptr.is_null() {
            anyhow::bail!(
                "MediaCodec H.264 decoder unavailable{}",
                name.map(|n| format!(" (requested {n:?})")).unwrap_or_default()
            );
        }
        Ok(Self {
            ptr,
            _metrics: None,
            cb_fn: None,
            callback_enabled: false,
        })
    }

    fn configure(&self, format: &MediaFormat, window: &NativeWindow) -> Result<()> {
        let status = unsafe {
            ffi::AMediaCodec_configure(
                self.ptr,
                format.as_ptr(),
                window.ptr().as_ptr(),
                std::ptr::null_mut(),
                0,
            )
        };
        check_status(status, "AMediaCodec configure")
    }

    fn start(&self) -> Result<()> {
        check_status(unsafe { ffi::AMediaCodec_start(self.ptr) }, "AMediaCodec start")
    }

    fn stop(&self) -> Result<()> {
        check_status(unsafe { ffi::AMediaCodec_stop(self.ptr) }, "AMediaCodec stop")
    }

    fn dequeue_input_buffer(&self, timeout: Duration) -> Result<Option<usize>> {
        let us = timeout.as_micros().min(i64::MAX as u128) as i64;
        let idx = unsafe { ffi::AMediaCodec_dequeueInputBuffer(self.ptr, us) };
        if idx >= 0 {
            Ok(Some(idx as usize))
        } else if idx == ffi::AMEDIACODEC_INFO_TRY_AGAIN_LATER as isize {
            Ok(None)
        } else {
            anyhow::bail!("AMediaCodec dequeueInputBuffer: status {idx}")
        }
    }

    fn input_buffer_mut(&self, index: usize) -> Option<&mut [u8]> {
        let mut size = 0usize;
        let ptr = unsafe { ffi::AMediaCodec_getInputBuffer(self.ptr, index, &mut size) };
        if ptr.is_null() || size == 0 {
            return None;
        }
        Some(unsafe { std::slice::from_raw_parts_mut(ptr, size) })
    }

    fn queue_input_buffer(
        &self,
        index: usize,
        size: usize,
        timestamp_us: u64,
        flags: u32,
    ) -> Result<()> {
        let status = unsafe {
            ffi::AMediaCodec_queueInputBuffer(
                self.ptr,
                index,
                0,
                size,
                timestamp_us,
                flags,
            )
        };
        check_status(status, "AMediaCodec queueInputBuffer")
    }

    fn dequeue_output_buffer(&self, timeout: Duration) -> Result<OutputEvent> {
        let us = timeout.as_micros().min(i64::MAX as u128) as i64;
        let mut info: ffi::AMediaCodecBufferInfo = unsafe { std::mem::zeroed() };
        let idx = unsafe { ffi::AMediaCodec_dequeueOutputBuffer(self.ptr, &mut info, us) };
        if idx >= 0 {
            Ok(OutputEvent::Buffer {
                index: idx as usize,
                info,
            })
        } else if idx == ffi::AMEDIACODEC_INFO_TRY_AGAIN_LATER as isize {
            Ok(OutputEvent::TryAgainLater)
        } else if idx == ffi::AMEDIACODEC_INFO_OUTPUT_FORMAT_CHANGED as isize {
            Ok(OutputEvent::FormatChanged)
        } else if idx == ffi::AMEDIACODEC_INFO_OUTPUT_BUFFERS_CHANGED as isize {
            Ok(OutputEvent::BuffersChanged)
        } else {
            anyhow::bail!("AMediaCodec dequeueOutputBuffer: status {idx}")
        }
    }

    fn release_output_buffer(&self, index: usize, render: bool) -> Result<()> {
        check_status(
            unsafe { ffi::AMediaCodec_releaseOutputBuffer(self.ptr, index, render) },
            "AMediaCodec releaseOutputBuffer",
        )
    }

    fn enable_frame_rendered(&mut self, metrics: &Arc<AndroidMetrics>) -> bool {
        let sym = unsafe {
            dlsym(
                libc::RTLD_DEFAULT,
                b"AMediaCodec_setOnFrameRenderedCallback\0"
                    .as_ptr()
                    .cast(),
            )
        };
        if sym.is_null() {
            return false;
        }
        // SAFETY: the symbol is the NDK function with this exact signature on
        // devices that expose it (Android 13+).
        let set: SetFrameRenderedFn = unsafe { std::mem::transmute(sym) };
        let userdata = Arc::as_ptr(metrics) as *mut c_void;
        let status =
            unsafe { set(self.ptr, Some(frame_rendered_callback), userdata) };
        if status.0 != 0 {
            log::warn!(
                "[media] frame-rendered callback unavailable: status {}",
                status.0
            );
            return false;
        }
        self._metrics = Some(metrics.clone());
        self.cb_fn = Some(set);
        self.callback_enabled = true;
        true
    }
}

impl Drop for NativeCodec {
    fn drop(&mut self) {
        if self.callback_enabled {
            if let Some(set) = self.cb_fn.take() {
                unsafe { set(self.ptr, None, std::ptr::null_mut()) };
            }
        }
        unsafe {
            ffi::AMediaCodec_delete(self.ptr);
        }
    }
}

#[derive(Default)]
pub struct DecodeMetrics {
    pub decode_us: AtomicU64,
    pub fps_x100: AtomicU64,
    pub frames: AtomicU64,
}

impl DecodeMetrics {
    pub fn reset(&self) {
        self.decode_us.store(0, Ordering::Relaxed);
        self.fps_x100.store(0, Ordering::Relaxed);
        self.frames.store(0, Ordering::Relaxed);
    }
    pub fn decode_ms(&self) -> f64 {
        self.decode_us.load(Ordering::Relaxed) as f64 / 1000.0
    }
    pub fn fps(&self) -> f64 {
        self.fps_x100.load(Ordering::Relaxed) as f64 / 100.0
    }
}

/// MediaCodec-backed implementation of the shared platform video contract.
pub(crate) struct AndroidVideoDecoder {
    // Declare codec first so it is dropped before the ANativeWindow it was
    // configured with (Rust drops struct fields in declaration order).
    codec: Option<NativeCodec>,
    window: NativeWindow,
    slot_len: usize,
    width: u32,
    height: u32,
    metrics: Arc<AndroidMetrics>,
    presentation_feedback: bool,
    logged_first_input: bool,
    decoder_probe: Option<(String, bool)>,
}

impl AndroidVideoDecoder {
    pub(crate) fn new(
        window: NativeWindow,
        slot_len: usize,
        width: u32,
        height: u32,
        metrics: Arc<AndroidMetrics>,
        decoder_probe: Option<(String, bool)>,
    ) -> Self {
        Self {
            window,
            slot_len,
            width,
            height,
            metrics,
            presentation_feedback: false,
            codec: None,
            logged_first_input: false,
            decoder_probe,
        }
    }

    fn codec_ref(&self) -> Option<&NativeCodec> {
        self.codec.as_ref()
    }

    fn presentation_feedback(&self) -> bool {
        self.presentation_feedback
    }
}

impl VideoDecoder for AndroidVideoDecoder {
    fn configure(&mut self, config: &VideoConfig) -> Result<()> {
        if config.codec != Codec::H264 {
            anyhow::bail!("Android v1 decoder only supports H.264, got {}", config.codec.name());
        }
        self.width = config.width;
        self.height = config.height;
        if let Some(codec) = self.codec.take() {
            let _ = codec.stop();
        }
        Ok(())
    }

    fn decode(&mut self, access_unit: &[u8], timestamp_us: u64) -> Result<()> {
        if self.codec.is_none() {
            let (mut codec, description) = configure_decoder(
                &self.window,
                access_unit,
                self.slot_len,
                self.width,
                self.height,
                self.decoder_probe.as_ref(),
            )?;
            self.presentation_feedback = codec.enable_frame_rendered(&self.metrics);
            self.codec = Some(codec);
            log::info!(
                "[media] MediaCodec H.264 {}x{} configured ({description}){}",
                self.width,
                self.height,
                if self.presentation_feedback {
                    ", frame-rendered timing"
                } else {
                    ""
                }
            );
        }
        let codec = self.codec.as_ref().expect("codec configured");
        // CSD owns SPS/PPS after configure; feed the decoder only VCL NALs.
        let data = strip_parameter_sets(access_unit);
        let mut queued = false;
        let deadline = Instant::now() + Duration::from_millis(200);
        loop {
            match codec.dequeue_input_buffer(Duration::from_millis(2))? {
                Some(index) => {
                    {
                        let dst = codec
                            .input_buffer_mut(index)
                            .context("AMediaCodec_getInputBuffer")?;
                        if dst.len() < data.len() {
                            log::warn!(
                                "[media] input buffer {} < frame {}",
                                dst.len(),
                                data.len()
                            );
                            break;
                        }
                        dst[..data.len()].copy_from_slice(&data);
                    }
                    codec.queue_input_buffer(index, data.len(), timestamp_us, 0)?;
                    if !self.logged_first_input {
                        self.logged_first_input = true;
                        log::info!(
                            "[media] first H.264 access unit queued ({} B, pts {} us)",
                            data.len(),
                            timestamp_us
                        );
                    }
                    queued = true;
                    break;
                }
                None => {
                    if Instant::now() >= deadline {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
        }
        if !queued {
            log::warn!("[media] dropped frame {timestamp_us}: no input buffer");
        }
        Ok(())
    }

    fn flush(&mut self) -> Result<()> {
        if let Some(codec) = self.codec.take() {
            let _ = codec.stop();
        }
        Ok(())
    }
}

pub(crate) struct SurfaceStore {
    surface: Mutex<Option<GlobalRef>>,
    generation: AtomicU64,
    cv: Condvar,
}

impl SurfaceStore {
    pub(crate) fn new() -> Self {
        Self {
            surface: Mutex::new(None),
            generation: AtomicU64::new(0),
            cv: Condvar::new(),
        }
    }

    pub(crate) fn set(&self, surface: Option<GlobalRef>) {
        let mut guard = self.surface.lock().unwrap();
        *guard = surface;
        self.generation.fetch_add(1, Ordering::SeqCst);
        self.cv.notify_all();
    }

    pub(crate) fn get(&self) -> Option<GlobalRef> {
        self.surface.lock().unwrap().clone()
    }

    pub(crate) fn generation(&self) -> u64 {
        self.generation.load(Ordering::SeqCst)
    }

    fn wait_for_surface(&self, stop: &AtomicBool) -> Option<(GlobalRef, u64)> {
        loop {
            if stop.load(Ordering::SeqCst) {
                return None;
            }
            let guard = self.surface.lock().unwrap();
            if let Some(surface) = guard.as_ref() {
                let generation = self.generation.load(Ordering::SeqCst);
                return Some((surface.clone(), generation));
            }
            let (guard, _) = self.cv.wait_timeout(guard, Duration::from_millis(50)).unwrap();
            drop(guard);
        }
    }
}

pub fn decode_loop(
    vm: JavaVM,
    surface_store: Arc<SurfaceStore>,
    receiver: VideoReceiver,
    session_stats: Arc<SessionStats>,
    metrics: Arc<DecodeMetrics>,
    metrics_state: Arc<AndroidMetrics>,
    slot_len: usize,
    width: u32,
    height: u32,
    stop: Arc<AtomicBool>,
    pause: Arc<PauseState>,
    decoder_probe: Option<(String, bool)>,
) -> Result<()> {
    decode_inner(
        vm,
        surface_store,
        receiver,
        session_stats,
        metrics,
        metrics_state,
        slot_len,
        width,
        height,
        stop,
        pause,
        decoder_probe,
    )
}

fn decode_inner(
    vm: JavaVM,
    surface_store: Arc<SurfaceStore>,
    receiver: VideoReceiver,
    session_stats: Arc<SessionStats>,
    metrics: Arc<DecodeMetrics>,
    metrics_state: Arc<AndroidMetrics>,
    slot_len: usize,
    width: u32,
    height: u32,
    stop: Arc<AtomicBool>,
    pause: Arc<PauseState>,
    decoder_probe: Option<(String, bool)>,
) -> Result<()> {
    let env = vm.attach_current_thread().context("attach decoder thread")?;
    let mut decoder: Option<AndroidVideoDecoder> = None;
    let mut decoder_generation = 0u64;
    let mut last_stats = Instant::now();
    let mut last_pts_us: u64 = 0;
    let mut outputs_since_stats: u64 = 0;

    loop {
        if stop.load(Ordering::SeqCst) {
            break;
        }
        if pause.is_paused() {
            if let Some(mut active) = decoder.take() {
                let _ = active.flush();
            }
            while receiver
                .recv_latest_timeout(Duration::ZERO, &session_stats)
                .is_some()
            {}
            log::info!("[media] stream paused");
            if !pause.wait_unpaused(&stop) {
                break;
            }
            // Discard stale queued frames and reset timing baselines so the
            // paused interval is not reported as decode/presentation latency.
            while receiver
                .recv_latest_timeout(Duration::ZERO, &session_stats)
                .is_some()
            {}
            metrics.reset();
            metrics_state.reset();
            last_stats = Instant::now();
            outputs_since_stats = 0;
            last_pts_us = 0;
            log::info!("[media] stream resumed");
            continue;
        }
        if decoder.is_some() && surface_store.generation() != decoder_generation {
            if let Some(mut active) = decoder.take() {
                let _ = active.flush();
            }
            log::debug!("[media] surface changed; rebuilding decoder");
        }
        if decoder.is_none() {
            let Some((surface, generation)) = surface_store.wait_for_surface(&stop) else {
                break;
            };
            if stop.load(Ordering::SeqCst) {
                break;
            }
            if pause.is_paused() {
                continue;
            }
            let window = unsafe {
                NativeWindow::from_surface(env.get_raw(), surface.as_obj().as_raw())
                    .context("ANativeWindow_fromSurface")?
            };
            let mut new_decoder = AndroidVideoDecoder::new(
                window,
                slot_len,
                width,
                height,
                metrics_state.clone(),
                decoder_probe.clone(),
            );
            new_decoder.configure(&VideoConfig {
                codec: Codec::H264,
                width,
                height,
                chroma: 0,
            })?;
            decoder = Some(new_decoder);
            decoder_generation = generation;
        }
        // Drain any decoded output first so the codec can reuse buffers.
        if let Some(active) = decoder.as_ref() {
            if let Some(c) = active.codec_ref() {
                drain_output(
                    c,
                    &metrics_state,
                    active.presentation_feedback(),
                    &metrics,
                    &mut outputs_since_stats,
                )?;
            }
        }
        // Poll output frequently while waiting for input; MediaCodec output
        // buffers can become ready between frame arrivals, and Moonlight's
        // dedicated renderer thread dequeues them continuously. A 50 ms wait
        // here added up to a frame (or more) to the measured/presented decode
        // latency.
        let Some(mut frame) =
            receiver.recv_latest_timeout(Duration::from_millis(4), &session_stats)
        else {
            if receiver.is_closed() {
                log::info!("[media] video stream closed; stopping decoder");
                break;
            }
            continue;
        };
        if pause.is_paused() || surface_store.generation() != decoder_generation {
            drop(frame);
            continue;
        }
        let received_mono_us = monotonic_us()
            .saturating_sub(frame.received_at.elapsed().as_micros() as u64);
        let seq = frame.seq;
        // Keep SPS/PPS in the access unit: MediaCodec needs them when the
        // codec is configured from the first frame. The decoder strips them
        // afterwards once CSD has been set.
        let data = std::mem::take(&mut frame.data);
        let credit = frame.take_credit();
        // MediaCodec forwards PTS to SurfaceFlinger for releaseOutputBuffer;
        // normalize it to CLOCK_MONOTONIC (System.nanoTime) like Android
        // expects, while keeping it strictly increasing for in-flight timing.
        let pts_us = monotonic_us().max(last_pts_us.saturating_add(1));
        last_pts_us = pts_us;
        metrics_state.on_frame_input(seq, pts_us as i64, received_mono_us);
        decoder
            .as_mut()
            .expect("decoder configured")
            .decode(&data, pts_us)?;
        // Return the credit once MediaCodec accepts/consumes the input (or
        // drops it). Holding it until the frame-rendered callback would make
        // the hardware decoder's 3-frame pipeline part of the server window
        // turnaround and throttle the stream; stale frames queued in
        // client-core are credited on drop instead.
        drop(frame);
        drop(credit);
        if let Some(active) = decoder.as_ref() {
            if let Some(c) = active.codec_ref() {
                drain_output(
                    c,
                    &metrics_state,
                    active.presentation_feedback(),
                    &metrics,
                    &mut outputs_since_stats,
                )?;
            }
        }
        if last_stats.elapsed() >= Duration::from_secs(1) {
            let dt = last_stats.elapsed().as_secs_f64().max(0.001);
            let fps = outputs_since_stats as f64 / dt;
            metrics.fps_x100.store((fps * 100.0) as u64, Ordering::Relaxed);
            outputs_since_stats = 0;
            last_stats = Instant::now();
        }
    }
    if let Some(mut active) = decoder.take() {
        let _ = active.flush();
    }
    Ok(())
}

fn drain_output(
    codec: &NativeCodec,
    metrics_state: &Arc<AndroidMetrics>,
    presentation_feedback: bool,
    metrics: &Arc<DecodeMetrics>,
    outputs: &mut u64,
) -> Result<()> {
    const BUFFER_FLAG_CODEC_CONFIG: u32 = 2;
    const BUFFER_FLAG_END_OF_STREAM: u32 = 4;
    loop {
        match codec.dequeue_output_buffer(Duration::ZERO)? {
            OutputEvent::Buffer { index, info } => {
                let flags = info.flags;
                let config = flags & BUFFER_FLAG_CODEC_CONFIG != 0;
                let empty_eos = flags & BUFFER_FLAG_END_OF_STREAM != 0 && info.size == 0;
                // Surface decoders may report size 0 for valid frames; render
                // every real frame, not only buffers with a non-zero byte size.
                if !config && !empty_eos {
                    let ts = info.presentationTimeUs;
                    let decoded_mono_us = monotonic_us();
                    metrics_state.on_frame_decoded(ts, decoded_mono_us);
                    codec
                        .release_output_buffer(index, true)
                        .context("release_output_buffer")?;
                    if !presentation_feedback {
                        // Older devices with no frame-rendered callback: the
                        // release call is the closest available presentation
                        // submission point.
                        metrics_state.on_frame_rendered(ts, monotonic_us());
                    }
                    *outputs += 1;
                    let total = metrics.frames.fetch_add(1, Ordering::Relaxed);
                    if total == 0 {
                        log::info!(
                            "[media] first decoded frame released to surface (size {} B, flags {:#x}, pts {} us)",
                            info.size,
                            flags,
                            ts
                        );
                    }
                } else {
                    codec
                        .release_output_buffer(index, false)
                        .context("release empty output")?;
                }
            }
            OutputEvent::FormatChanged => {
                log::info!("[media] MediaCodec output format changed");
            }
            OutputEvent::BuffersChanged => {}
            OutputEvent::TryAgainLater => break,
        }
    }
    Ok(())
}

fn decoder_prefix(name: &str, prefixes: &[&str]) -> bool {
    let lower = name.to_ascii_lowercase();
    prefixes.iter().any(|p| lower.starts_with(p))
}

fn is_qualcomm_decoder(name: &str) -> bool {
    decoder_prefix(name, &["omx.qcom", "c2.qti"])
}

fn apply_low_latency_options(
    format: &mut MediaFormat,
    decoder_name: &str,
    supports_low_latency: bool,
    api: i32,
    try_number: usize,
) -> bool {
    // Mirrors Moonlight Android's MediaCodecHelper.setDecoderLowLatencyOptions
    // (most risky first, falling back on configure failure). Official Android
    // 11+ FEATURE_LowLatency decoders only need KEY_LOW_LATENCY; other codecs
    // get the legacy/vendor keys and realtime priority.
    let mut new_option = false;
    if try_number < 1 {
        format.set_i32("low-latency", 1);
        new_option = true;
        if api >= 30 && supports_low_latency {
            return true;
        }
    }
    if try_number < 2 {
        // MediaTek / Amlogic / Fire OS low-latency key, harmless elsewhere.
        format.set_i32("vdec-lowlatency", 1);
        new_option = true;
    }
    if try_number < 3 {
        if is_qualcomm_decoder(decoder_name) && api >= 23 {
            // Moonlight uses max operating rate on Qualcomm instead of
            // priority 0 (which can crash on some devices).
            format.set_i32("operating-rate", i16::MAX as i32);
            new_option = true;
        } else if api >= 23 {
            format.set_i32("priority", 0);
            new_option = true;
        }
    }
    if api >= 26 && try_number < 4 {
        if is_qualcomm_decoder(decoder_name) {
            format.set_i32("vendor.qti-ext-dec-picture-order.enable", 1);
            if try_number < 5 {
                format.set_i32("vendor.qti-ext-dec-low-latency.enable", 1);
            }
            new_option = true;
        } else if decoder_prefix(decoder_name, &["omx.hisi", "c2.hisi"]) {
            format.set_i32(
                "vendor.hisi-ext-low-latency-video-dec.video-scene-for-low-latency-req",
                1,
            );
            format.set_i32(
                "vendor.hisi-ext-low-latency-video-dec.video-scene-for-low-latency-rdy",
                -1,
            );
            new_option = true;
        } else if decoder_prefix(decoder_name, &["omx.exynos", "c2.exynos"]) {
            // Exynos low-latency vendor switch for H.264 decoder.
            format.set_i32("vendor.rtc-ext-dec-low-latency.enable", 1);
            new_option = true;
        } else if decoder_prefix(decoder_name, &["omx.amlogic", "c2.amlogic"]) {
            format.set_i32("vendor.low-latency.enable", 1);
            new_option = true;
        }
    }
    new_option
}

fn configure_decoder(
    window: &NativeWindow,
    first: &[u8],
    slot_len: usize,
    width: u32,
    height: u32,
    decoder_probe: Option<&(String, bool)>,
) -> Result<(NativeCodec, String)> {
    let nals = annexb_nals(first);
    let sps = nals
        .iter()
        .find(|n| n.len() >= 4 && n[0] & 0x1f == 7)
        .context("first frame has no H.264 SPS")?;
    let pps = nals
        .iter()
        .find(|n| n.len() >= 2 && n[0] & 0x1f == 8)
        .context("first frame has no H.264 PPS")?;
    let csd_sps = with_start_code(sps);
    let csd_pps = with_start_code(pps);
    // The wire slot is sized for a raw BGRA frame (width*height*4), which is
    // far larger than an H.264 access unit. Keep the decoder's announced input
    // buffer bounded so hardware codecs don't allocate huge input queues.
    let max_input = (width as usize)
        .saturating_mul(height as usize)
        .clamp(256 * 1024, 4 * 1024 * 1024)
        .min(slot_len.max(1))
        .min(i32::MAX as usize);
    let api = device_sdk_int();
    let selected = decoder_probe.map(|(name, ll)| (name.as_str(), *ll));
    let names: Vec<Option<&str>> = match selected {
        Some((name, _)) => vec![Some(name), None],
        None => vec![None],
    };
    let mut last_err: Option<anyhow::Error> = None;
    for decoder_name in names {
        let (name_for_options, supports_low_latency) = match (decoder_name, selected) {
            (Some(name), Some((_, ll))) => (name, ll),
            (Some(name), None) => (name, false),
            (None, _) => ("", false),
        };
        for try_number in 0..=5usize {
            let mut format = MediaFormat::new();
            format.set_str("mime", "video/avc");
            format.set_i32("width", width as i32);
            format.set_i32("height", height as i32);
            format.set_i32("frame-rate", 60);
            format.set_buffer("csd-0", &csd_sps);
            format.set_buffer("csd-1", &csd_pps);
            format.set_i32("max-input-size", max_input as i32);
            let new_option = apply_low_latency_options(
                &mut format,
                name_for_options,
                supports_low_latency,
                api,
                try_number,
            );
            let codec = match NativeCodec::create_decoder(decoder_name) {
                Ok(codec) => codec,
                Err(e) => {
                    last_err = Some(e);
                    continue;
                }
            };
            let result = (|| -> Result<()> {
                codec
                    .configure(&format, window)
                    .context("MediaCodec configure")?;
                codec.start().context("MediaCodec start")
            })();
            match result {
                Ok(()) => {
                    let label = decoder_name.unwrap_or("default");
                    let description = format!(
                        "decoder {label}, SPS {} B, PPS {} B, max-input {} B, try {} (low-latency feature {})",
                        sps.len(),
                        pps.len(),
                        max_input,
                        try_number,
                        supports_low_latency
                    );
                    return Ok((codec, description));
                }
                Err(e) => {
                    log::debug!(
                        "[media] decoder {decoder_name:?} try {try_number} failed: {e:#}"
                    );
                    last_err = Some(e);
                    if !new_option {
                        break;
                    }
                }
            }
        }
    }
    Err(last_err.unwrap_or_else(|| anyhow::anyhow!("MediaCodec configure failed")))
}

/// Device SDK level from the always-available system property (the NDK's
/// `android_get_device_api_level` symbol is only present on API 29+).
fn device_sdk_int() -> i32 {
    extern "C" {
        fn __system_property_get(
            name: *const libc::c_char,
            value: *mut libc::c_char,
        ) -> libc::c_int;
    }
    let mut value = [0u8; 16];
    let len = unsafe {
        __system_property_get(
            b"ro.build.version.sdk\0".as_ptr().cast(),
            value.as_mut_ptr().cast(),
        )
    };
    if len <= 0 {
        return 0;
    }
    std::str::from_utf8(&value[..len as usize])
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0)
}

fn monotonic_us() -> u64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `ts` is a valid timespec and CLOCK_MONOTONIC is always present.
    if unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) } != 0 {
        return 0;
    }
    (ts.tv_sec as u64)
        .saturating_mul(1_000_000)
        .saturating_add(ts.tv_nsec as u64 / 1_000)
}

fn with_start_code(nal: &[u8]) -> Vec<u8> {
    let mut v = Vec::with_capacity(nal.len() + 4);
    v.extend_from_slice(&[0, 0, 0, 1]);
    v.extend_from_slice(nal);
    v
}

fn strip_parameter_sets(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len());
    for nal in annexb_nals(data) {
        let ty = nal[0] & 0x1f;
        if ty == 7 || ty == 8 || ty == 9 {
            continue;
        }
        out.extend_from_slice(&[0, 0, 0, 1]);
        out.extend_from_slice(nal);
    }
    if out.is_empty() {
        data.to_vec()
    } else {
        out
    }
}

fn annexb_nals(data: &[u8]) -> Vec<&[u8]> {
    // Record (payload_start, start_code_pos) for every Annex-B start code.
    let mut starts = Vec::new();
    let mut i = 0;
    while i + 3 <= data.len() {
        if i + 4 <= data.len() && data[i..i + 4] == [0, 0, 0, 1] {
            starts.push((i + 4, i));
            i += 4;
        } else if data[i..i + 3] == [0, 0, 1] {
            starts.push((i + 3, i));
            i += 3;
        } else {
            i += 1;
        }
    }
    let mut out = Vec::new();
    for (k, &(start, _)) in starts.iter().enumerate() {
        let end = starts
            .get(k + 1)
            .map(|&(_, code_pos)| code_pos)
            .unwrap_or(data.len());
        if end > start {
            out.push(&data[start..end]);
        }
    }
    out
}


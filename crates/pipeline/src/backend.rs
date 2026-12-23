//! Transport-neutral media backend.
//!
//! One backend owns the capture source, GPU encode, audio capture, input sink,
//! and teardown for a whole display session. Native and browser transports are
//! thin adapters: they acquire an exclusive lease, drain the latest encoded
//! frame, and release the lease on disconnect.
//!
//! The backend deliberately publishes *one* latest frame instead of fanning
//! out a queue. Only one display consumer is allowed at a time, and a consumer
//! that falls behind should skip stale frames rather than add latency.

use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use rdma_display_audio::capture::{AudioCapture, Mailbox};
use rdma_display_capture::{CaptureSource, InputSink, ScreenSize};
use rdma_display_codec::Codec;
use rdma_display_lifecycle::Stop;
use rdma_display_proto::InputEvent;

use crate::gpu::Gpu;
use crate::session::VideoSession;

/// Server-side timestamps (unix µs) for one encoded frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VideoTiming {
    /// Capture event latched.
    pub t0_unix_us: u64,
    /// Capture/prepare finished; encoder starts.
    pub t0p_unix_us: u64,
    /// Encoder finished and the coded access unit is ready.
    pub t1_unix_us: u64,
}

impl VideoTiming {
    pub fn capture_us(&self) -> u64 {
        self.t0p_unix_us.saturating_sub(self.t0_unix_us)
    }

    pub fn encode_us(&self) -> u64 {
        self.t1_unix_us.saturating_sub(self.t0p_unix_us)
    }
}

/// One encoded video access unit ready for a transport.
pub struct EncodedVideo {
    /// Codec id from `rdma-display-codec`.
    pub codec: u8,
    /// Coded bytes (codec-specific framing).
    pub data: Vec<u8>,
    /// Codec parameter sets, if the transport needs them (WebCodecs does).
    pub parameter_sets: Vec<u8>,
    pub keyframe: bool,
    pub timestamp_us: u64,
    pub width: u32,
    pub height: u32,
    /// Per-frame server timing for the unified metrics panel.
    pub timing: VideoTiming,
    /// Per-codec breakdown of the materialize/encode span.
    pub mat: rdma_display_proto::MatTimes,
    /// Capture-to-capture interval measured on the source (µs; 0 until a
    /// second frame). Independent of how often the consumer drains the
    /// latest-wins mailbox, so it is the right denominator for frame pacing.
    pub capture_interval_us: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActiveConsumer {
    Idle,
    Native,
    Browser,
}

/// Per-acquisition media configuration. The source itself is created by the
/// factory owned by the server, so the backend stays transport-neutral.
#[derive(Clone)]
pub struct MediaConfig {
    pub codec: Codec,
    /// DRM connector selected by the native handshake. Browser sessions use
    /// the server default.
    pub connector: Option<String>,
    /// Force-feedback door for the active control stream. Native sessions pass
    /// the server's hub; a browser session can use a fresh one.
    pub rumble: rdma_display_proto::gamepad::RumbleHub,
    /// Per-session Moonlight-style stream options from `Hello`.
    pub stream: rdma_display_proto::StreamOptions,
}

/// Resources built for one acquisition. The backend takes ownership of all of
/// them and stops them together on release.
pub struct MediaResources {
    pub source: Box<dyn CaptureSource>,
    pub input: Option<Box<dyn InputSink>>,
    pub audio: Option<AudioCapture>,
}

/// Builds the capture source, input sink, and audio capture for a session.
/// The server supplies this so `pipeline` does not depend on CLI/source parsing.
pub type ResourceFactory = Box<dyn Fn(&MediaConfig) -> Result<MediaResources> + Send + Sync>;

struct Worker {
    stop: Stop,
    join: std::thread::JoinHandle<()>,
}

struct State {
    active: ActiveConsumer,
    seq: u64,
    latest: Option<Arc<EncodedVideo>>,
    audio: Option<Mailbox>,
    input_tx: Option<mpsc::Sender<InputEvent>>,
    worker: Option<Worker>,
}

pub struct MediaBackend {
    gpu: Arc<Gpu>,
    factory: ResourceFactory,
    state: Mutex<State>,
    cv: Condvar,
}

impl MediaBackend {
    pub fn new(gpu: Arc<Gpu>, factory: ResourceFactory) -> Arc<Self> {
        Arc::new(Self {
            gpu,
            factory,
            state: Mutex::new(State {
                active: ActiveConsumer::Idle,
                seq: 0,
                latest: None,
                audio: None,
                input_tx: None,
                worker: None,
            }),
            cv: Condvar::new(),
        })
    }

    pub fn active(&self) -> ActiveConsumer {
        self.state.lock().unwrap().active
    }

    /// Reserve the display consumer without starting the shared producer.
    /// Used by legacy native sessions (raw/lossless/PyroWave) that keep their
    /// own capture/encode path and only need the exclusivity boundary.
    pub fn reserve(self: &Arc<Self>, consumer: ActiveConsumer) -> Result<MediaLease> {
        if consumer == ActiveConsumer::Idle {
            bail!("cannot reserve an idle media session");
        }
        let mut st = self.state.lock().unwrap();
        if st.active != ActiveConsumer::Idle {
            bail!("media session is already owned by {:?}", st.active);
        }
        st.active = consumer;
        st.seq = 0;
        st.latest = None;
        st.audio = None;
        st.input_tx = None;
        st.worker = None;
        Ok(MediaLease {
            backend: self.clone(),
            consumer,
        })
    }

    /// Acquire the single display session. Returns a lease that releases the
    /// backend on drop. The factory, capture source, encoder, input sink, and
    /// audio capture are all created here so native and browser adapters never
    /// own a parallel pipeline.
    pub fn acquire(
        self: &Arc<Self>,
        consumer: ActiveConsumer,
        config: MediaConfig,
    ) -> Result<MediaLease> {
        let acquire_started = Instant::now();
        if consumer == ActiveConsumer::Idle {
            bail!("cannot acquire an idle media session");
        }
        let mut st = self.state.lock().unwrap();
        if st.active != ActiveConsumer::Idle {
            bail!("media session is already owned by {:?}", st.active);
        }

        // Build resources while holding the state lock. This makes acquisition
        // atomic: a second transport cannot slip in between the check and the
        // worker start. Factory work is bounded by source/audio setup.
        let resources = (self.factory)(&config).context("build media resources")?;
        let screen = ScreenSize::new();
        let (input_tx, input_rx) = mpsc::channel();
        let input = match resources.input {
            Some(sink) => Some(
                sink.spawn(input_rx, screen.clone(), config.rumble.clone())
                .context("start input sink")?,
            ),
            None => {
                drop(input_rx);
                None
            }
        };
        let audio_mailbox = resources.audio.as_ref().map(|a| a.mailbox.clone());
        let stop = Stop::new();
        // Publish state before starting the producer so the first captured
        // frame is not dropped in the acquire/start race.
        st.active = consumer;
        st.seq = 0;
        st.latest = None;
        st.audio = audio_mailbox;
        st.input_tx = Some(input_tx);
        let (worker, init) = match spawn_worker(
            self.clone(),
            resources.source,
            resources.audio,
            input,
            config.codec,
            config.stream,
            screen,
            stop.clone(),
        ) {
            Ok(v) => v,
            Err(e) => {
                st.active = ActiveConsumer::Idle;
                st.audio = None;
                st.input_tx = None;
                return Err(e);
            }
        };
        match init.recv_timeout(Duration::from_secs(10)) {
            Ok(Ok(())) => {}
            Ok(Err(e)) => {
                worker.stop.stop();
                let _ = worker.join.join();
                st.active = ActiveConsumer::Idle;
                st.audio = None;
                st.input_tx = None;
                bail!("start media session: {e}");
            }
            Err(e) => {
                worker.stop.stop();
                let _ = worker.join.join();
                st.active = ActiveConsumer::Idle;
                st.audio = None;
                st.input_tx = None;
                bail!("start media session: {e}");
            }
        }
        st.worker = Some(worker);
        drop(st);
        log::info!(
            "[media] acquired by {:?} in {} ms",
            consumer,
            acquire_started.elapsed().as_millis()
        );
        Ok(MediaLease {
            backend: self.clone(),
            consumer,
        })
    }

    fn release(&self, consumer: ActiveConsumer) {
        log::info!("[media] release requested by {:?}", consumer);
        let worker = {
            let mut st = self.state.lock().unwrap();
            if st.active != consumer {
                return;
            }
            st.active = ActiveConsumer::Idle;
            st.latest = None;
            st.audio = None;
            st.input_tx = None;
            st.worker.take()
        };
        self.cv.notify_all();
        if let Some(worker) = worker {
            worker.stop.stop();
            let _ = worker.join.join();
        }
        log::info!("[media] released by {:?}", consumer);
    }

    /// Wait for a frame newer than `after_seq`. Returns `None` on timeout or
    /// when the session has been released.
    pub fn wait_video(
        &self,
        after_seq: u64,
        timeout: Duration,
    ) -> Option<(u64, Arc<EncodedVideo>)> {
        let deadline = Instant::now() + timeout;
        let mut st = self.state.lock().unwrap();
        loop {
            if st.active == ActiveConsumer::Idle {
                return None;
            }
            if st.seq > after_seq {
                if let Some(frame) = st.latest.as_ref() {
                    return Some((st.seq, frame.clone()));
                }
            }
            let now = Instant::now();
            if now >= deadline {
                return None;
            }
            let (next, _) = self
                .cv
                .wait_timeout(st, deadline - now)
                .unwrap_or_else(|e| e.into_inner());
            st = next;
        }
    }

    pub fn latest_seq(&self) -> u64 {
        self.state.lock().unwrap().seq
    }

    pub fn input_sender(&self) -> Option<mpsc::Sender<InputEvent>> {
        self.state.lock().unwrap().input_tx.clone()
    }

    pub fn audio_mailbox(&self) -> Option<Mailbox> {
        self.state.lock().unwrap().audio.clone()
    }

    fn publish(&self, frame: EncodedVideo) {
        let mut st = self.state.lock().unwrap();
        if st.active == ActiveConsumer::Idle {
            return;
        }
        st.seq = st.seq.wrapping_add(1);
        st.latest = Some(Arc::new(frame));
        drop(st);
        self.cv.notify_all();
    }
}

/// Exclusive access to one running `MediaBackend`.
pub struct MediaLease {
    backend: Arc<MediaBackend>,
    consumer: ActiveConsumer,
}

impl MediaLease {
    pub fn consumer(&self) -> ActiveConsumer {
        self.consumer
    }

    pub fn wait_video(
        &self,
        after_seq: u64,
        timeout: Duration,
    ) -> Option<(u64, Arc<EncodedVideo>)> {
        self.backend.wait_video(after_seq, timeout)
    }

    pub fn latest_seq(&self) -> u64 {
        self.backend.latest_seq()
    }

    pub fn input_sender(&self) -> Option<mpsc::Sender<InputEvent>> {
        self.backend.input_sender()
    }

    pub fn audio_mailbox(&self) -> Option<Mailbox> {
        self.backend.audio_mailbox()
    }

    pub fn active(&self) -> ActiveConsumer {
        self.backend.active()
    }
}

impl Drop for MediaLease {
    fn drop(&mut self) {
        self.backend.release(self.consumer);
    }
}

fn spawn_worker(
    backend: Arc<MediaBackend>,
    source: Box<dyn CaptureSource>,
    audio: Option<AudioCapture>,
    input: Option<rdma_display_capture::Running>,
    codec: Codec,
    stream: rdma_display_proto::StreamOptions,
    screen: Arc<ScreenSize>,
    stop: Stop,
) -> Result<(Worker, mpsc::Receiver<std::result::Result<(), String>>)> {
    let (init_tx, init_rx) = mpsc::channel();
    let worker_stop = stop.clone();
    let join = std::thread::Builder::new()
        .name("media-backend".into())
        .spawn(move || {
            // Keep the per-session input and audio workers alive exactly as
            // long as the encoded producer. Dropping them stops them.
            let _input = input;
            let mut audio = audio;
            let mut session = match VideoSession::start(
                source,
                backend.gpu.clone(),
                codec,
                stream,
                screen,
                worker_stop.clone(),
            ) {
                Ok(s) => {
                    let _ = init_tx.send(Ok(()));
                    s
                }
                Err(e) => {
                    log::error!("[media] session start failed: {e:#}");
                    let _ = init_tx.send(Err(format!("{e:#}")));
                    if let Some(a) = audio.as_mut() {
                        a.stop();
                    }
                    return;
                }
            };
            while !worker_stop.stopped() {
                match session.next() {
                    Ok(Some(frame)) => backend.publish(frame),
                    Ok(None) => break,
                    Err(e) => {
                        log::warn!("[media] capture/encode ended: {e:#}");
                        break;
                    }
                }
            }
            drop(session);
            if let Some(a) = audio.as_mut() {
                a.stop();
            }
        })
        .context("spawn media backend thread")?;
    Ok((Worker { stop, join }, init_rx))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rdma_display_capture::CaptureEvent;
    use rdma_display_lifecycle::Running;

    struct NullSource;

    impl CaptureSource for NullSource {
        fn name(&self) -> &'static str {
            "null"
        }

        fn spawn(self: Box<Self>, tx: mpsc::Sender<CaptureEvent>) -> Result<Running> {
            let stop = Stop::new();
            let worker_stop = stop.clone();
            let join = std::thread::spawn(move || {
                while !worker_stop.stopped() {
                    std::thread::sleep(Duration::from_millis(5));
                }
                drop(tx);
            });
            Ok(Running::new(stop, vec![join]))
        }
    }

    fn backend() -> Arc<MediaBackend> {
        let gpu = Gpu::new().expect("Vulkan GPU");
        MediaBackend::new(
            gpu,
            Box::new(|_| {
                Ok(MediaResources {
                    source: Box::new(NullSource),
                    input: None,
                    audio: None,
                })
            }),
        )
    }

    #[test]
    fn exclusive_lease_and_handoff() {
        let backend = backend();
        assert_eq!(backend.active(), ActiveConsumer::Idle);

        let browser = backend
            .acquire(
                ActiveConsumer::Browser,
                MediaConfig {
                    codec: Codec::H264,
                    connector: None,
                    rumble: rdma_display_proto::gamepad::RumbleHub::new(),
                    stream: rdma_display_proto::StreamOptions::default(),
                },
            )
            .expect("browser acquire");
        assert_eq!(backend.active(), ActiveConsumer::Browser);
        assert!(backend
            .acquire(
                ActiveConsumer::Native,
                MediaConfig {
                    codec: Codec::H264,
                    connector: None,
                    rumble: rdma_display_proto::gamepad::RumbleHub::new(),
                    stream: rdma_display_proto::StreamOptions::default(),
                },
            )
            .is_err());
        assert!(browser.wait_video(0, Duration::from_millis(10)).is_none());
        drop(browser);
        assert_eq!(backend.active(), ActiveConsumer::Idle);

        let native = backend
            .acquire(
                ActiveConsumer::Native,
                MediaConfig {
                    codec: Codec::H264,
                    connector: None,
                    rumble: rdma_display_proto::gamepad::RumbleHub::new(),
                    stream: rdma_display_proto::StreamOptions::default(),
                },
            )
            .expect("native acquire after handoff");
        assert_eq!(backend.active(), ActiveConsumer::Native);
        drop(native);
        assert_eq!(backend.active(), ActiveConsumer::Idle);

        // Legacy raw/lossless/PyroWave only reserves the exclusivity boundary.
        let legacy = backend.reserve(ActiveConsumer::Native).expect("legacy reserve");
        assert_eq!(backend.active(), ActiveConsumer::Native);
        assert!(backend
            .acquire(
                ActiveConsumer::Browser,
                MediaConfig {
                    codec: Codec::H264,
                    connector: None,
                    rumble: rdma_display_proto::gamepad::RumbleHub::new(),
                    stream: rdma_display_proto::StreamOptions::default(),
                },
            )
            .is_err());
        drop(legacy);
        assert_eq!(backend.active(), ActiveConsumer::Idle);
    }
}

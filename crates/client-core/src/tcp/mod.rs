//! Portable authenticated TCP client session.
//!
//! It implements the control handshake, the four native TCP streams (control,
//! video, input, audio) and the server's credit/backpressure protocol. Platform
//! code receives decrypted H.264 access units, PCM chunks, control events and
//! input handles; it never sees the wire format.

mod queues;
mod workers;

pub use queues::{
    AudioChunk, AudioReceiver, ControlSender, FrameCredit, FramePacket, InputSender, PauseState,
    SessionStats, StatsSnapshot, VideoReceiver,
};
use queues::{AudioQueue, VideoQueue};

use std::io::Write;
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::{self, JoinHandle};

use anyhow::{bail, Context, Result};
use rdma_display_codec::Codec;
use rdma_display_proto::gamepad::Rumble;
use rdma_display_proto::{Conn, InputEvent, Message};

use crate::auth::{authenticate_tcp, AuthPaths};
use crate::settings::StreamSettings;

use workers::{
    audio_loop, derive_open, derive_seal, input_loop, video_loop, SharedOpen,
    SharedSeal,
};

pub fn resolve_server(host: &str, port: u16) -> Result<SocketAddr> {
    (host, port)
        .to_socket_addrs()
        .with_context(|| format!("resolve {host}:{port}"))?
        .next()
        .with_context(|| format!("{host}:{port} resolved to no address"))
}

#[derive(Clone, Debug)]
pub struct ConnectConfig {
    pub addr: SocketAddr,
    pub server_name: String,
    pub client_name: String,
    pub auth_paths: AuthPaths,
    pub settings: StreamSettings,
    pub allowed_codecs: Vec<Codec>,
    pub app: Option<String>,
    pub game_source: Option<String>,
    pub game_key: Option<String>,
    pub metrics: bool,
}

#[derive(Clone, Debug)]
pub enum ControlEvent {
    Meta(rdma_display_proto::DisplayMeta),
    Rumble(Rumble),
    Stamp(rdma_display_proto::FrameStamp),
    /// c0 = client time when the ping was sent, s1 = server reply time,
    /// c2 = client time when the pong was received by the reader thread.
    Pong { c0: u64, s1: u64, c2: u64 },
    Ended { code: Option<u32>, reason: String },
}

pub struct TcpSession {
    pub meta: rdma_display_proto::DisplayMeta,
    pub codec: Codec,
    pub codec_chroma: u8,
    pub slot_len: usize,
    pub server_caps: u8,
    pub mode_reply: rdma_display_proto::ModeReply,
    pub settings: StreamSettings,
    pub stats: Arc<SessionStats>,
    input: InputSender,
    control: ControlSender,
    video_rx: Option<VideoReceiver>,
    audio_rx: Option<AudioReceiver>,
    events: Option<mpsc::Receiver<ControlEvent>>,
    video_queue: Arc<VideoQueue>,
    audio_queue: Option<Arc<AudioQueue>>,
    control_socket: TcpStream,
    closed: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
    pause: Arc<PauseState>,
    _joins: Vec<JoinHandle<()>>,
}

impl TcpSession {
    pub fn take_video_receiver(&mut self) -> Option<VideoReceiver> {
        self.video_rx.take()
    }
    pub fn take_audio_receiver(&mut self) -> Option<AudioReceiver> {
        self.audio_rx.take()
    }
    pub fn take_events(&mut self) -> Option<mpsc::Receiver<ControlEvent>> {
        self.events.take()
    }
    pub fn input_sender(&self) -> InputSender {
        self.input.clone()
    }
    pub fn control_sender(&self) -> ControlSender {
        self.control.clone()
    }
    pub fn send_ping(&self) -> bool {
        self.control.ping(rdma_display_proto::unix_now_us())
    }
    pub fn is_closed(&self) -> bool {
        self.closed.load(Ordering::SeqCst)
    }
    pub fn set_paused(&self, paused: bool) {
        if self.pause.set_paused(paused) {
            self.control.pause(paused);
        }
    }
    pub fn pause_state(&self) -> Arc<PauseState> {
        self.pause.clone()
    }
    pub fn stop(&self) {
        self.stop.store(true, Ordering::SeqCst);
        self.closed.store(true, Ordering::SeqCst);
        self.video_queue.close();
        if let Some(q) = &self.audio_queue {
            q.close();
        }
        self.pause.wake();
        let _ = self.control_socket.shutdown(std::net::Shutdown::Both);
    }
}

impl Drop for TcpSession {
    fn drop(&mut self) {
        self.stop();
    }
}


pub fn connect_tcp<F>(config: ConnectConfig, prompt_pin: F) -> Result<TcpSession>
where
    F: FnOnce() -> Result<String>,
{
    config.settings.validate()?;
    let mut stream = TcpStream::connect(config.addr)
        .with_context(|| format!("connect {}", config.addr))?;
    stream.set_nodelay(true)?;
    stream.write_all(&[rdma_display_proto::TAG_CONTROL])?;
    stream.flush()?;

    let auth = authenticate_tcp(
        stream,
        &config.server_name,
        &config.client_name,
        &config.auth_paths,
        prompt_pin,
    )?;
    let secret = auth.secret;
    let encrypt = auth.encrypt;
    let stream = auth.stream;

    let (mut conn, shared_seal, shared_open) = if encrypt {
        let seal = Arc::new(Mutex::new(derive_seal(&secret, rdma_display_proto::TAG_CONTROL)));
        let open = Arc::new(Mutex::new(derive_open(&secret, rdma_display_proto::TAG_CONTROL)));
        let conn = Conn::encrypted(
            stream,
            Some(Box::new(SharedSeal(seal.clone()))),
            Some(Box::new(SharedOpen(open.clone()))),
        );
        (conn, Some(seal), Some(open))
    } else {
        (Conn::new(stream), None, None)
    };

    let mut caps = 0u8;
    if config.metrics {
        caps |= rdma_display_proto::CAP_METRICS;
    }
    if config.app.is_some() {
        caps |= rdma_display_proto::CAP_APPS;
    }
    if config.game_source.is_some() {
        caps |= rdma_display_proto::CAP_GAMES;
    }
    conn.send(&Message::Hello(rdma_display_proto::Hello {
        magic: rdma_display_proto::MAGIC,
        version: rdma_display_proto::VERSION,
        nonce: 0,
        caps,
        codec_pref: config.settings.codec_pref,
        app: config.app.clone(),
        game_source: config.game_source.clone(),
        game_key: config.game_key.clone(),
        list_apps: false,
        stream_fps: config.settings.fps,
        stream_bitrate_kbps: config.settings.bitrate_kbps,
        frame_pacing: config.settings.frame_pacing.protocol_code(),
    }))?;
    let (session_nonce, server_caps) = match conn.recv()? {
        Message::Hello(h) if h.magic == rdma_display_proto::MAGIC => {
            if h.version != rdma_display_proto::VERSION {
                bail!(
                    "peer protocol version {} != our {}",
                    h.version,
                    rdma_display_proto::VERSION
                );
            }
            (h.nonce, h.caps)
        }
        Message::AppError(e) => bail!("server rejected session: {e}"),
        other => bail!("expected Hello, got {other:?}"),
    };
    let _ = session_nonce;
    let mode_req = config.settings.mode_request();
    conn.send(&Message::SetMode(mode_req))?;
    let mode_reply = match conn.recv()? {
        Message::ModeReply(r) => r,
        Message::AppError(e) => bail!("server rejected app/session: {e}"),
        other => bail!("expected ModeReply, got {other:?}"),
    };
    let meta = match conn.recv()? {
        Message::Meta(m) => m,
        Message::AppError(e) => bail!("server rejected app: {e}"),
        other => bail!("expected Meta, got {other:?}"),
    };
    let (codec_id, slot_len, codec_chroma) = match conn.recv()? {
        Message::Codec(id, len, chroma) => (id, len as usize, chroma),
        other => bail!("expected Codec, got {other:?}"),
    };
    let codec = Codec::from_id(codec_id).with_context(|| format!("unknown codec id {codec_id}"))?;
    if !config.allowed_codecs.is_empty() && !config.allowed_codecs.contains(&codec) {
        bail!("server chose unsupported codec {}", codec.name());
    }
    if !codec.implemented() {
        bail!("server chose unimplemented codec {}", codec.name());
    }
    if slot_len == 0 {
        bail!("server advertised zero-sized slots");
    }

    let stream = conn.into_inner();
    let reader_stream = stream.try_clone().context("clone control stream")?;
    let control_socket = stream.try_clone().context("clone control shutdown socket")?;
    let writer_conn = if let Some(seal) = shared_seal {
        Conn::encrypted(stream, Some(Box::new(SharedSeal(seal))), None)
    } else {
        Conn::new(stream)
    };
    let reader_conn = if let Some(open) = shared_open {
        Conn::encrypted(reader_stream, None, Some(Box::new(SharedOpen(open))))
    } else {
        Conn::new(reader_stream)
    };

    let stats = Arc::new(SessionStats::default());
    let closed = Arc::new(AtomicBool::new(false));
    let stop = Arc::new(AtomicBool::new(false));
    let pause = PauseState::new();
    let (control_tx, control_rx) = mpsc::channel::<Message>();
    let control = ControlSender { tx: control_tx };
    let (event_tx, event_rx) = mpsc::channel::<ControlEvent>();

    let video_queue = Arc::new(VideoQueue::new());
    let audio_queue = if config.settings.audio {
        Some(Arc::new(AudioQueue::new()))
    } else {
        None
    };

    let mut joins = Vec::new();
    // Control writer.
    {
        let mut writer = writer_conn;
        let closed = closed.clone();
        let stop = stop.clone();
        joins.push(
            thread::Builder::new()
                .name("client-control-writer".into())
                .spawn(move || {
                    while let Ok(msg) = control_rx.recv() {
                        if writer.send(&msg).is_err() {
                            closed.store(true, Ordering::SeqCst);
                            break;
                        }
                    }
                    let _ = stop;
                })
                .context("spawn control writer")?,
        );
    }
    // Control reader.
    {
        let mut reader = reader_conn;
        let closed = closed.clone();
        let stop = stop.clone();
        let stats = stats.clone();
        let event_tx = event_tx.clone();
        let video_queue = video_queue.clone();
        let audio_queue = audio_queue.clone();
        let metrics = config.metrics;
        joins.push(
            thread::Builder::new()
                .name("client-control-reader".into())
                .spawn(move || {
                    loop {
                        match reader.recv() {
                            Ok(Message::Meta(m)) => {
                                let _ = event_tx.send(ControlEvent::Meta(m));
                            }
                            Ok(Message::Rumble(r)) => {
                                let _ = event_tx.send(ControlEvent::Rumble(r));
                            }
                            Ok(Message::Stamp(s)) if metrics => {
                                let _ = event_tx.send(ControlEvent::Stamp(s));
                            }
                            Ok(Message::Pong(c0, s1)) if metrics => {
                                let _ = event_tx.send(ControlEvent::Pong {
                                    c0,
                                    s1,
                                    c2: rdma_display_proto::unix_now_us(),
                                });
                            }
                            Ok(Message::Bye(code)) => {
                                closed.store(true, Ordering::SeqCst);
                                stop.store(true, Ordering::SeqCst);
                                video_queue.close();
                                if let Some(q) = &audio_queue {
                                    q.close();
                                }
                                let _ = event_tx.send(ControlEvent::Ended {
                                    code: Some(code),
                                    reason: format!("server ended session (code {code})"),
                                });
                                break;
                            }
                            Ok(_) => {}
                            Err(e) => {
                                closed.store(true, Ordering::SeqCst);
                                stop.store(true, Ordering::SeqCst);
                                video_queue.close();
                                if let Some(q) = &audio_queue {
                                    q.close();
                                }
                                let _ = event_tx.send(ControlEvent::Ended {
                                    code: None,
                                    reason: format!("control connection closed: {e}"),
                                });
                                break;
                            }
                        }
                    }
                    let _ = stats;
                })
                .context("spawn control reader")?,
        );
    }
    // Input stream.
    let (input_tx, input_rx) = mpsc::channel::<InputEvent>();
    let input = InputSender { tx: input_tx };
    {
        let addr = config.addr;
        let secret = secret;
        let encrypt = encrypt;
        let closed = closed.clone();
        let stop = stop.clone();
        joins.push(
            thread::Builder::new()
                .name("client-input".into())
                .spawn(move || {
                    input_loop(addr, secret, encrypt, input_rx, closed, stop);
                })
                .context("spawn input thread")?,
        );
    }
    // Video stream.
    {
        let addr = config.addr;
        let secret = secret;
        let encrypt = encrypt;
        let closed = closed.clone();
        let stop = stop.clone();
        let stats = stats.clone();
        let credit = control.clone();
        let queue = video_queue.clone();
        let event_tx = event_tx.clone();
        let audio_queue2 = audio_queue.clone();
        let pause = pause.clone();
        let slot_limit = slot_len;
        joins.push(
            thread::Builder::new()
                .name("client-video".into())
                .spawn(move || {
                    video_loop(
                        addr,
                        secret,
                        encrypt,
                        slot_limit,
                        queue,
                        credit,
                        stats,
                        closed,
                        stop,
                        pause,
                        event_tx,
                        audio_queue2,
                    );
                })
                .context("spawn video thread")?,
        );
    }
    // Audio stream.
    if let Some(queue) = audio_queue.clone() {
        let addr = config.addr;
        let secret = secret;
        let encrypt = encrypt;
        let closed = closed.clone();
        let stop = stop.clone();
        let pause = pause.clone();
        joins.push(
            thread::Builder::new()
                .name("client-audio".into())
                .spawn(move || {
                    audio_loop(addr, secret, encrypt, queue, closed, stop, pause);
                })
                .context("spawn audio thread")?,
        );
    }

    Ok(TcpSession {
        meta,
        codec,
        codec_chroma,
        slot_len,
        server_caps,
        mode_reply,
        settings: config.settings,
        stats: stats.clone(),
        input,
        control,
        video_rx: Some(VideoReceiver {
            inner: video_queue.clone(),
        }),
        audio_rx: audio_queue.as_ref().map(|q| AudioReceiver { inner: q.clone() }),
        events: Some(event_rx),
        video_queue,
        audio_queue,
        control_socket,
        closed,
        stop,
        pause,
        _joins: joins,
    })
}


pub fn list_apps<F>(
    addr: SocketAddr,
    server_name: &str,
    client_name: &str,
    auth_paths: &AuthPaths,
    prompt_pin: F,
) -> Result<Vec<String>>
where
    F: FnOnce() -> Result<String>,
{
    let mut stream = TcpStream::connect(addr).with_context(|| format!("connect {addr}"))?;
    stream.set_nodelay(true)?;
    stream.write_all(&[rdma_display_proto::TAG_CONTROL])?;
    stream.flush()?;
    let auth = authenticate_tcp(stream, server_name, client_name, auth_paths, prompt_pin)?;
    let secret = auth.secret;
    let stream = auth.stream;
    let mut conn = if auth.encrypt {
        let seal = derive_seal(&secret, rdma_display_proto::TAG_CONTROL);
        let open = derive_open(&secret, rdma_display_proto::TAG_CONTROL);
        Conn::encrypted(stream, Some(Box::new(seal)), Some(Box::new(open)))
    } else {
        Conn::new(stream)
    };
    conn.send(&Message::Hello(rdma_display_proto::Hello {
        magic: rdma_display_proto::MAGIC,
        version: rdma_display_proto::VERSION,
        nonce: 0,
        caps: rdma_display_proto::CAP_APPS,
        codec_pref: Codec::H264.id(),
        app: None,
        game_source: None,
        game_key: None,
        list_apps: true,
        stream_fps: 0,
        stream_bitrate_kbps: 0,
        frame_pacing: 0,
    }))?;
    match conn.recv()? {
        Message::Hello(h) if h.magic == rdma_display_proto::MAGIC => {
            if h.version != rdma_display_proto::VERSION {
                bail!("peer protocol version {} != our {}", h.version, rdma_display_proto::VERSION);
            }
            if h.caps & rdma_display_proto::CAP_APPS == 0 {
                bail!("server does not have --apps configured");
            }
        }
        Message::AppError(e) => bail!("server rejected list request: {e}"),
        other => bail!("expected Hello, got {other:?}"),
    }
    conn.send(&Message::SetMode(rdma_display_proto::ModeRequest::Keep))?;
    match conn.recv()? {
        Message::ModeReply(_) => {}
        Message::AppError(e) => bail!("server rejected list request: {e}"),
        other => bail!("expected ModeReply, got {other:?}"),
    }
    match conn.recv()? {
        Message::AppList(apps) => Ok(apps),
        Message::AppError(e) => bail!("server rejected list request: {e}"),
        other => bail!("expected AppList, got {other:?}"),
    }
}

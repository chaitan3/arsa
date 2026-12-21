//! Portable TCP client session used by the Android adapter.
//!
//! It implements the authenticated control handshake, the four native TCP
//! streams (control, video, input, audio) and the server's credit/backpressure
//! protocol. Platform code receives decrypted H.264 access units, PCM chunks,
//! control events and input handles; it never sees the wire format.

use std::collections::VecDeque;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use rdma_display_codec::Codec;
use rdma_display_proto::{Conn, InputEvent, Message};
use rdma_display_proto::gamepad::Rumble;

use crate::auth::{authenticate_tcp, AuthPaths};
use crate::settings::StreamSettings;

const SLOT_POOL_SIZE: usize = 2;
const AUDIO_QUEUE_DEPTH: usize = 32;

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
    Ended { code: Option<u32>, reason: String },
}

#[derive(Default)]
pub struct SessionStats {
    frames_received: AtomicU64,
    frames_dropped: AtomicU64,
    bytes_received: AtomicU64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct StatsSnapshot {
    pub frames_received: u64,
    pub frames_dropped: u64,
    pub bytes_received: u64,
}

impl SessionStats {
    fn add_frame(&self, bytes: usize) {
        self.frames_received.fetch_add(1, Ordering::Relaxed);
        self.bytes_received.fetch_add(bytes as u64, Ordering::Relaxed);
    }
    fn add_dropped(&self, n: u64) {
        self.frames_dropped.fetch_add(n, Ordering::Relaxed);
    }
    pub fn snapshot(&self) -> StatsSnapshot {
        StatsSnapshot {
            frames_received: self.frames_received.load(Ordering::Relaxed),
            frames_dropped: self.frames_dropped.load(Ordering::Relaxed),
            bytes_received: self.bytes_received.load(Ordering::Relaxed),
        }
    }
}

#[derive(Clone)]
pub struct ControlSender {
    tx: mpsc::Sender<Message>,
}

impl ControlSender {
    fn send(&self, msg: Message) -> bool {
        self.tx.send(msg).is_ok()
    }
    pub fn credit(&self) -> bool {
        self.send(Message::Credit(0))
    }
}

#[derive(Clone)]
pub struct InputSender {
    tx: mpsc::Sender<InputEvent>,
}

impl InputSender {
    pub fn send(&self, ev: InputEvent) -> bool {
        self.tx.send(ev).is_ok()
    }
}

pub struct FramePacket {
    pub seq: u64,
    pub data: Vec<u8>,
    pub received_at: Instant,
    credit: Option<ControlSender>,
}

impl Drop for FramePacket {
    fn drop(&mut self) {
        if let Some(credit) = &self.credit {
            credit.credit();
        }
    }
}

struct VideoQueue {
    q: Mutex<VecDeque<FramePacket>>,
    cv: Condvar,
    closed: AtomicBool,
}

pub struct VideoReceiver {
    inner: Arc<VideoQueue>,
}

impl VideoReceiver {
    pub fn recv_timeout(&self, timeout: Duration) -> Option<FramePacket> {
        let deadline = Instant::now() + timeout;
        let mut q = self.inner.q.lock().unwrap();
        loop {
            if let Some(f) = q.pop_front() {
                return Some(f);
            }
            if self.inner.closed.load(Ordering::SeqCst) {
                return None;
            }
            let now = Instant::now();
            if now >= deadline {
                return None;
            }
            let (guard, _) = self
                .inner
                .cv
                .wait_timeout(q, deadline.saturating_duration_since(now))
                .unwrap();
            q = guard;
        }
    }

    pub fn recv(&self) -> Option<FramePacket> {
        let mut q = self.inner.q.lock().unwrap();
        loop {
            if let Some(f) = q.pop_front() {
                return Some(f);
            }
            if self.inner.closed.load(Ordering::SeqCst) {
                return None;
            }
            q = self.inner.cv.wait(q).unwrap();
        }
    }

    pub fn is_closed(&self) -> bool {
        self.inner.closed.load(Ordering::SeqCst)
    }
}

pub struct AudioChunk {
    pub host_unix_us: u64,
    pub pcm: Vec<u8>,
}

struct AudioQueue {
    q: Mutex<VecDeque<AudioChunk>>,
    cv: Condvar,
    closed: AtomicBool,
}

pub struct AudioReceiver {
    inner: Arc<AudioQueue>,
}

impl AudioReceiver {
    pub fn recv_timeout(&self, timeout: Duration) -> Option<AudioChunk> {
        let deadline = Instant::now() + timeout;
        let mut q = self.inner.q.lock().unwrap();
        loop {
            if let Some(c) = q.pop_front() {
                return Some(c);
            }
            if self.inner.closed.load(Ordering::SeqCst) {
                return None;
            }
            let now = Instant::now();
            if now >= deadline {
                return None;
            }
            let (guard, _) = self
                .inner
                .cv
                .wait_timeout(q, deadline.saturating_duration_since(now))
                .unwrap();
            q = guard;
        }
    }

    pub fn recv(&self) -> Option<AudioChunk> {
        let mut q = self.inner.q.lock().unwrap();
        loop {
            if let Some(c) = q.pop_front() {
                return Some(c);
            }
            if self.inner.closed.load(Ordering::SeqCst) {
                return None;
            }
            q = self.inner.cv.wait(q).unwrap();
        }
    }
}

impl VideoQueue {
    fn new() -> Self {
        Self {
            q: Mutex::new(VecDeque::new()),
            cv: Condvar::new(),
            closed: AtomicBool::new(false),
        }
    }
    fn push(&self, frame: FramePacket, stats: &SessionStats) {
        let dropped = {
            let mut q = self.q.lock().unwrap();
            if self.closed.load(Ordering::SeqCst) {
                return;
            }
            let mut dropped = None;
            if q.len() >= SLOT_POOL_SIZE {
                dropped = q.pop_front();
            }
            q.push_back(frame);
            self.cv.notify_one();
            dropped
        };
        if let Some(old) = dropped {
            stats.add_dropped(1);
            drop(old);
        }
    }
    fn close(&self) {
        self.closed.store(true, Ordering::SeqCst);
        self.cv.notify_all();
    }
}

impl AudioQueue {
    fn new() -> Self {
        Self {
            q: Mutex::new(VecDeque::new()),
            cv: Condvar::new(),
            closed: AtomicBool::new(false),
        }
    }
    fn push(&self, chunk: AudioChunk) {
        let mut q = self.q.lock().unwrap();
        if self.closed.load(Ordering::SeqCst) {
            return;
        }
        while q.len() >= AUDIO_QUEUE_DEPTH {
            q.pop_front();
        }
        q.push_back(chunk);
        self.cv.notify_one();
    }
    fn close(&self) {
        self.closed.store(true, Ordering::SeqCst);
        self.cv.notify_all();
    }
}

struct SharedSeal(Arc<Mutex<rdma_display_auth::Seal>>);
impl rdma_display_proto::StreamCipher for SharedSeal {
    fn write_msg(
        &mut self,
        w: &mut dyn Write,
        body: &[u8],
    ) -> std::io::Result<()> {
        let mut guard = self.0.lock().unwrap();
        rdma_display_proto::StreamCipher::write_msg(&mut *guard, w, body)
    }
    fn open(&mut self, _ct: &[u8], _out: &mut Vec<u8>) -> std::io::Result<()> {
        Err(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "seal-only cipher",
        ))
    }
}

struct SharedOpen(Arc<Mutex<rdma_display_auth::Open>>);
impl rdma_display_proto::StreamCipher for SharedOpen {
    fn write_msg(
        &mut self,
        _w: &mut dyn Write,
        _body: &[u8],
    ) -> std::io::Result<()> {
        Err(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "open-only cipher",
        ))
    }
    fn open(&mut self, ct: &[u8], out: &mut Vec<u8>) -> std::io::Result<()> {
        self.0
            .lock()
            .unwrap()
            .open(ct, out)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()))
    }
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
    pub fn is_closed(&self) -> bool {
        self.closed.load(Ordering::SeqCst)
    }
    pub fn stop(&self) {
        self.stop.store(true, Ordering::SeqCst);
        self.closed.store(true, Ordering::SeqCst);
        self.video_queue.close();
        if let Some(q) = &self.audio_queue {
            q.close();
        }
        let _ = self.control_socket.shutdown(std::net::Shutdown::Both);
    }
}

impl Drop for TcpSession {
    fn drop(&mut self) {
        self.stop();
    }
}

fn open_tagged(addr: SocketAddr, tag: u8, secret: &[u8; rdma_display_auth::SECRET_LEN]) -> Result<TcpStream> {
    let mut s = TcpStream::connect(addr).with_context(|| format!("connect {addr} tag {tag}"))?;
    s.set_nodelay(true)?;
    s.write_all(&[tag]).context("write socket tag")?;
    rdma_display_auth::client_conn_proof(&mut s, secret, tag).context("session proof")?;
    Ok(s)
}

fn derive_seal(secret: &[u8; 32], tag: u8) -> rdma_display_auth::Seal {
    rdma_display_auth::Seal::new(&rdma_display_auth::derive_stream_key(secret, tag, true))
}

fn derive_open(secret: &[u8; 32], tag: u8) -> rdma_display_auth::Open {
    rdma_display_auth::Open::new(&rdma_display_auth::derive_stream_key(secret, tag, false))
}

/// Connect, authenticate and negotiate a native TCP session.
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
        lossy_mbps: 0,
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
        joins.push(
            thread::Builder::new()
                .name("client-audio".into())
                .spawn(move || {
                    audio_loop(addr, secret, encrypt, queue, closed, stop);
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
        _joins: joins,
    })
}

fn input_loop(
    addr: SocketAddr,
    secret: [u8; 32],
    encrypt: bool,
    rx: mpsc::Receiver<InputEvent>,
    closed: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
) {
    let mut backoff = Duration::from_millis(200);
    let mut sock: Option<TcpStream> = None;
    let mut conn: Option<Conn<TcpStream>> = None;
    loop {
        if closed.load(Ordering::SeqCst) || stop.load(Ordering::SeqCst) {
            return;
        }
        if conn.is_none() {
            match open_tagged(addr, rdma_display_proto::TAG_INPUT, &secret) {
                Ok(s) => {
                    let c = if encrypt {
                        Conn::encrypted(
                            s,
                            Some(Box::new(derive_seal(&secret, rdma_display_proto::TAG_INPUT))),
                            None,
                        )
                    } else {
                        Conn::new(s)
                    };
                    sock = None;
                    conn = Some(c);
                    backoff = Duration::from_millis(200);
                    log::info!("[input] connected");
                }
                Err(e) => {
                    log::warn!("[input] connect failed: {e}");
                    thread::sleep(backoff);
                    backoff = (backoff * 2).min(Duration::from_secs(2));
                    continue;
                }
            }
        }
        match rx.recv_timeout(Duration::from_millis(150)) {
            Ok(ev) => {
                let failed = match conn.as_mut() {
                    Some(c) => c.send(&Message::Input(ev)).is_err(),
                    None => true,
                };
                if failed {
                    log::warn!("[input] send failed; reconnecting");
                    conn = None;
                    sock = None;
                    thread::sleep(backoff);
                    backoff = (backoff * 2).min(Duration::from_secs(2));
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => return,
        }
        let _ = sock;
    }
}

fn video_loop(
    addr: SocketAddr,
    secret: [u8; 32],
    encrypt: bool,
    slot_limit: usize,
    queue: Arc<VideoQueue>,
    credit: ControlSender,
    stats: Arc<SessionStats>,
    closed: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
    event_tx: mpsc::Sender<ControlEvent>,
    audio_queue: Option<Arc<AudioQueue>>,
) {
    let mut s = match open_tagged(addr, rdma_display_proto::TAG_VIDEO, &secret) {
        Ok(s) => s,
        Err(e) => {
            end_session(&closed, &stop, &queue, &audio_queue, &event_tx, None, format!("video connect: {e:#}"));
            return;
        }
    };
    let _ = s.set_nodelay(true);
    let mut open = if encrypt {
        Some(derive_open(&secret, rdma_display_proto::TAG_VIDEO))
    } else {
        None
    };
    loop {
        if closed.load(Ordering::SeqCst) || stop.load(Ordering::SeqCst) {
            return;
        }
        let mut hdr = [0u8; 12];
        if s.read_exact(&mut hdr).is_err() {
            end_session(&closed, &stop, &queue, &audio_queue, &event_tx, None, "video stream closed".into());
            return;
        }
        let len = u32::from_le_bytes(hdr[0..4].try_into().unwrap()) as usize;
        let seq = u64::from_le_bytes(hdr[4..12].try_into().unwrap());
        if len > slot_limit.saturating_add(16) || len > 64 * 1024 * 1024 {
            end_session(&closed, &stop, &queue, &audio_queue, &event_tx, None, format!("video frame too large ({len})"));
            return;
        }
        let mut payload = vec![0u8; len];
        if s.read_exact(&mut payload).is_err() {
            end_session(&closed, &stop, &queue, &audio_queue, &event_tx, None, "video payload closed".into());
            return;
        }
        let plain_len = if let Some(o) = open.as_mut() {
            match o.open_in_place_slice(&mut payload, len) {
                Ok(n) => n,
                Err(e) => {
                    end_session(&closed, &stop, &queue, &audio_queue, &event_tx, None, format!("video decrypt: {e:#}"));
                    return;
                }
            }
        } else {
            len
        };
        payload.truncate(plain_len);
        stats.add_frame(plain_len);
        let frame = FramePacket {
            seq,
            data: payload,
            received_at: Instant::now(),
            credit: Some(credit.clone()),
        };
        queue.push(frame, &stats);
    }
}

fn end_session(
    closed: &Arc<AtomicBool>,
    stop: &Arc<AtomicBool>,
    video_queue: &Arc<VideoQueue>,
    audio_queue: &Option<Arc<AudioQueue>>,
    event_tx: &mpsc::Sender<ControlEvent>,
    code: Option<u32>,
    reason: String,
) {
    stop.store(true, Ordering::SeqCst);
    if !closed.swap(true, Ordering::SeqCst) {
        video_queue.close();
        if let Some(q) = audio_queue {
            q.close();
        }
        let _ = event_tx.send(ControlEvent::Ended { code, reason });
    }
}

fn audio_loop(
    addr: SocketAddr,
    secret: [u8; 32],
    encrypt: bool,
    queue: Arc<AudioQueue>,
    closed: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
) {
    loop {
        if closed.load(Ordering::SeqCst) || stop.load(Ordering::SeqCst) {
            return;
        }
        match audio_session(addr, secret, encrypt, &queue, &closed, &stop) {
            Ok(()) => {}
            Err(e) => {
                if !closed.load(Ordering::SeqCst) && !stop.load(Ordering::SeqCst) {
                    log::warn!("[audio] stream ended: {e:#}; reconnecting in 2 s");
                }
            }
        }
        if closed.load(Ordering::SeqCst) || stop.load(Ordering::SeqCst) {
            return;
        }
        thread::sleep(Duration::from_secs(2));
    }
}

fn audio_session(
    addr: SocketAddr,
    secret: [u8; 32],
    encrypt: bool,
    queue: &Arc<AudioQueue>,
    closed: &Arc<AtomicBool>,
    stop: &Arc<AtomicBool>,
) -> Result<()> {
    use rdma_display_audio::wire;
    let mut s = open_tagged(addr, wire::TAG_AUDIO, &secret)?;
    s.set_read_timeout(Some(Duration::from_secs(10)))?;
    let mut fmt = [0u8; wire::FORMAT_LEN];
    s.read_exact(&mut fmt).context("read audio format")?;
    wire::decode_format(&fmt)?;
    let mut open = if encrypt {
        Some(derive_open(&secret, wire::TAG_AUDIO))
    } else {
        None
    };
    loop {
        if closed.load(Ordering::SeqCst) || stop.load(Ordering::SeqCst) {
            return Ok(());
        }
        let (seq, host_us, payload) = if let Some(o) = open.as_mut() {
            let mut l = [0u8; 4];
            match s.read_exact(&mut l) {
                Ok(()) => {}
                Err(e)
                    if e.kind() == std::io::ErrorKind::WouldBlock
                        || e.kind() == std::io::ErrorKind::TimedOut =>
                {
                    continue;
                }
                Err(e) => return Err(e).context("audio length"),
            }
            let n = u32::from_le_bytes(l) as usize;
            if n > wire::PACKET_BYTES * 11 + 16 {
                bail!("audio packet too large");
            }
            let mut ct = vec![0u8; n];
            s.read_exact(&mut ct).context("audio ciphertext")?;
            let mut body = Vec::with_capacity(n);
            o.open(&ct, &mut body).context("audio decrypt")?;
            if body.len() < wire::PACKET_HDR_LEN {
                bail!("short audio packet");
            }
            let (h, p) = body.split_at(wire::PACKET_HDR_LEN);
            let h: &[u8; wire::PACKET_HDR_LEN] = h.try_into().unwrap();
            let (seq, host_us, frames) = wire::decode_packet_header(h);
            wire::frames_plausible(frames)?;
            if p.len() != wire::payload_len(frames).unwrap_or(0) {
                bail!("audio length mismatch");
            }
            (seq, host_us, p.to_vec())
        } else {
            let mut hdr = [0u8; wire::PACKET_HDR_LEN];
            match s.read_exact(&mut hdr) {
                Ok(()) => {}
                Err(e)
                    if e.kind() == std::io::ErrorKind::WouldBlock
                        || e.kind() == std::io::ErrorKind::TimedOut =>
                {
                    continue;
                }
                Err(e) => return Err(e).context("audio header"),
            }
            let (seq, host_us, frames) = wire::decode_packet_header(&hdr);
            wire::frames_plausible(frames)?;
            let mut payload = vec![0u8; wire::payload_len(frames)?];
            s.read_exact(&mut payload).context("audio payload")?;
            (seq, host_us, payload)
        };
        let _ = seq;
        if closed.load(Ordering::SeqCst) || stop.load(Ordering::SeqCst) {
            return Ok(());
        }
        queue.push(AudioChunk { host_unix_us: host_us, pcm: payload });
    }
}

/// Authenticated `--list-apps` request (no video session).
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
        lossy_mbps: 0,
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

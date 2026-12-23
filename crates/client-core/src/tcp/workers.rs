//! Socket workers for the portable TCP session.
//!
//! Each worker owns one authenticated stream: the control writer/reader are
//! short-lived, while video/input/audio reconnect or drain independently. No
//! platform/UI code lives here.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use rdma_display_proto::{Conn, InputEvent, Message};

use super::queues::{
    AudioChunk, AudioQueue, ControlSender, FramePacket, PauseState, SessionStats, VideoQueue,
};
use super::ControlEvent;

pub(super) struct SharedSeal(pub(super) Arc<Mutex<rdma_display_auth::Seal>>);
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

pub(super) struct SharedOpen(pub(super) Arc<Mutex<rdma_display_auth::Open>>);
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


pub(super) fn open_tagged(addr: SocketAddr, tag: u8, secret: &[u8; rdma_display_auth::SECRET_LEN]) -> Result<TcpStream> {
    let mut s = TcpStream::connect(addr).with_context(|| format!("connect {addr} tag {tag}"))?;
    s.set_nodelay(true)?;
    s.write_all(&[tag]).context("write socket tag")?;
    rdma_display_auth::client_conn_proof(&mut s, secret, tag).context("session proof")?;
    Ok(s)
}

pub(super) fn derive_seal(secret: &[u8; 32], tag: u8) -> rdma_display_auth::Seal {
    rdma_display_auth::Seal::new(&rdma_display_auth::derive_stream_key(secret, tag, true))
}

pub(super) fn derive_open(secret: &[u8; 32], tag: u8) -> rdma_display_auth::Open {
    rdma_display_auth::Open::new(&rdma_display_auth::derive_stream_key(secret, tag, false))
}

/// Connect, authenticate and negotiate a native TCP session.

pub(super) fn input_loop(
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

pub(super) fn video_loop(
    addr: SocketAddr,
    secret: [u8; 32],
    encrypt: bool,
    slot_limit: usize,
    queue: Arc<VideoQueue>,
    credit: ControlSender,
    stats: Arc<SessionStats>,
    closed: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
    pause: Arc<PauseState>,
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
        let mut frame = FramePacket {
            seq,
            data: payload,
            received_at: Instant::now(),
            credit: Some(credit.clone()),
        };
        if pause.is_paused() {
            // Hold the credit instead of returning it: the server's flow
            // window fills and its capture/encode loop stalls while paused.
            if let Some(frame_credit) = frame.take_credit() {
                pause.park_credit_if_paused(frame_credit);
            }
            stats.add_dropped(1);
            drop(frame);
            continue;
        }
        stats.add_frame(plain_len);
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

pub(super) fn audio_loop(
    addr: SocketAddr,
    secret: [u8; 32],
    encrypt: bool,
    queue: Arc<AudioQueue>,
    closed: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
    pause: Arc<PauseState>,
) {
    loop {
        if closed.load(Ordering::SeqCst) || stop.load(Ordering::SeqCst) {
            return;
        }
        if !pause.wait_unpaused(&stop) {
            return;
        }
        match audio_session(addr, secret, encrypt, &queue, &closed, &stop, &pause) {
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
    pause: &Arc<PauseState>,
) -> Result<()> {
    use rdma_display_audio_wire as wire;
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
        if !pause.wait_unpaused(stop) {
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
        if pause.is_paused() {
            continue;
        }
        queue.push(AudioChunk { host_unix_us: host_us, pcm: payload });
    }
}

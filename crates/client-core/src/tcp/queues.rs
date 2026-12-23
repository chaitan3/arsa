//! Session queues and shared stats/channel handles.
//!
//! These types are transport-neutral hand-off points between the socket
//! workers and a platform adapter.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use rdma_display_proto::{InputEvent, Message};

use crate::metrics::ThroughputWindow;

const SLOT_POOL_SIZE: usize = 2;
const AUDIO_QUEUE_DEPTH: usize = 32;

#[derive(Default)]
pub struct SessionStats {
    frames_received: AtomicU64,
    frames_dropped: AtomicU64,
    bytes_received: AtomicU64,
    throughput: Mutex<ThroughputWindow>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct StatsSnapshot {
    pub frames_received: u64,
    pub frames_dropped: u64,
    pub bytes_received: u64,
    pub rx_fps: f64,
    pub rx_mbps: f64,
}

impl SessionStats {
    pub(super) fn add_frame(&self, bytes: usize) {
        self.frames_received.fetch_add(1, Ordering::Relaxed);
        self.bytes_received.fetch_add(bytes as u64, Ordering::Relaxed);
        self.throughput
            .lock()
            .unwrap()
            .note(bytes, Instant::now());
    }
    pub fn add_dropped(&self, n: u64) {
        self.frames_dropped.fetch_add(n, Ordering::Relaxed);
    }
    pub fn throughput(&self) -> (f64, f64) {
        self.throughput.lock().unwrap().snapshot(Instant::now())
    }
    pub fn snapshot(&self) -> StatsSnapshot {
        let (rx_fps, rx_mbps) = self.throughput();
        StatsSnapshot {
            frames_received: self.frames_received.load(Ordering::Relaxed),
            frames_dropped: self.frames_dropped.load(Ordering::Relaxed),
            bytes_received: self.bytes_received.load(Ordering::Relaxed),
            rx_fps,
            rx_mbps,
        }
    }
}

#[derive(Clone)]
pub struct ControlSender {
    pub(super) tx: mpsc::Sender<Message>,
}

impl ControlSender {
    fn send(&self, msg: Message) -> bool {
        self.tx.send(msg).is_ok()
    }
    pub fn credit(&self) -> bool {
        self.send(Message::Credit(0))
    }
    pub fn ping(&self, c0: u64) -> bool {
        self.send(Message::Ping(c0))
    }
}

#[derive(Clone)]
pub struct InputSender {
    pub(super) tx: mpsc::Sender<InputEvent>,
}

impl InputSender {
    pub fn send(&self, ev: InputEvent) -> bool {
        self.tx.send(ev).is_ok()
    }
}

/// Deferred frame credit. Dropping it (including on error/teardown) returns
/// the credit to the server, so a credit can only be lost if the whole
/// session is abandoned.
pub struct FrameCredit {
    credit: Option<ControlSender>,
}

impl FrameCredit {
    pub fn release(mut self) {
        if let Some(credit) = self.credit.take() {
            credit.credit();
        }
    }
}

/// Shared pause gate for a session. While paused, video frames read from the
/// socket are discarded with their credits parked (so the server's flow-control
/// window fills and capture/encoding stops); audio readers stop reading. On
/// resume the parked credits are returned so the server sends fresh frames.
pub struct PauseState {
    paused: Mutex<bool>,
    cv: Condvar,
    held_credits: Mutex<Vec<FrameCredit>>,
}

impl PauseState {
    pub(crate) fn new() -> Arc<Self> {
        Arc::new(Self {
            paused: Mutex::new(false),
            cv: Condvar::new(),
            held_credits: Mutex::new(Vec::new()),
        })
    }

    pub fn is_paused(&self) -> bool {
        *self.paused.lock().unwrap()
    }

    pub fn set_paused(&self, paused: bool) {
        let credits = {
            let mut current = self.paused.lock().unwrap();
            if *current == paused {
                return;
            }
            *current = paused;
            let credits = if paused {
                Vec::new()
            } else {
                std::mem::take(&mut *self.held_credits.lock().unwrap())
            };
            self.cv.notify_all();
            credits
        };
        // Dropping FrameCredit returns it to the server's control channel.
        drop(credits);
    }

    pub(crate) fn park_credit_if_paused(&self, credit: FrameCredit) -> bool {
        let current = self.paused.lock().unwrap();
        if !*current {
            drop(current);
            return false;
        }
        self.held_credits.lock().unwrap().push(credit);
        true
    }

    /// Block until unpaused or stopped; returns false when `stop` is set.
    pub fn wait_unpaused(&self, stop: &AtomicBool) -> bool {
        let mut paused = self.paused.lock().unwrap();
        loop {
            if stop.load(Ordering::SeqCst) {
                return false;
            }
            if !*paused {
                return true;
            }
            let (guard, _) = self
                .cv
                .wait_timeout(paused, Duration::from_millis(50))
                .unwrap();
            paused = guard;
        }
    }

    pub(crate) fn wake(&self) {
        self.cv.notify_all();
    }
}

impl Drop for FrameCredit {
    fn drop(&mut self) {
        if let Some(credit) = self.credit.take() {
            credit.credit();
        }
    }
}

pub struct FramePacket {
    pub seq: u64,
    pub data: Vec<u8>,
    pub received_at: Instant,
    pub(super) credit: Option<ControlSender>,
}

impl FramePacket {
    /// Detach the credit so the platform can return it when the frame is
    /// consumed by the decoder/presenter (or explicitly dropped/superseded).
    /// Once taken, the packet's Drop no longer credits on its own.
    pub fn take_credit(&mut self) -> Option<FrameCredit> {
        self.credit.take().map(|credit| FrameCredit { credit: Some(credit) })
    }
}

impl Drop for FramePacket {
    fn drop(&mut self) {
        if let Some(credit) = &self.credit {
            credit.credit();
        }
    }
}

pub(super) struct VideoQueue {
    q: Mutex<VecDeque<FramePacket>>,
    cv: Condvar,
    closed: AtomicBool,
}

pub struct VideoReceiver {
    pub(super) inner: Arc<VideoQueue>,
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

    /// Wait for a frame and return only the newest queued one, dropping and
    /// crediting stale frames. H.264/Android is all-intra, so superseding an
    /// older frame before decode is safe and keeps latency bounded.
    pub fn recv_latest_timeout(&self, timeout: Duration, stats: &SessionStats) -> Option<FramePacket> {
        let deadline = Instant::now() + timeout;
        let mut q = self.inner.q.lock().unwrap();
        loop {
            if !q.is_empty() {
                let mut stale = Vec::new();
                while q.len() > 1 {
                    if let Some(frame) = q.pop_front() {
                        stale.push(frame);
                    }
                }
                let newest = q.pop_front();
                drop(q);
                if !stale.is_empty() {
                    stats.add_dropped(stale.len() as u64);
                    drop(stale);
                }
                return newest;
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

    pub fn is_closed(&self) -> bool {
        self.inner.closed.load(Ordering::SeqCst)
    }
}

pub struct AudioChunk {
    pub host_unix_us: u64,
    pub pcm: Vec<u8>,
}

pub(super) struct AudioQueue {
    q: Mutex<VecDeque<AudioChunk>>,
    cv: Condvar,
    closed: AtomicBool,
}

pub struct AudioReceiver {
    pub(super) inner: Arc<AudioQueue>,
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
    pub(super) fn new() -> Self {
        Self {
            q: Mutex::new(VecDeque::new()),
            cv: Condvar::new(),
            closed: AtomicBool::new(false),
        }
    }
    pub(super) fn push(&self, frame: FramePacket, stats: &SessionStats) {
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
    pub(super) fn close(&self) {
        self.closed.store(true, Ordering::SeqCst);
        self.cv.notify_all();
    }
}

impl AudioQueue {
    pub(super) fn new() -> Self {
        Self {
            q: Mutex::new(VecDeque::new()),
            cv: Condvar::new(),
            closed: AtomicBool::new(false),
        }
    }
    pub(super) fn push(&self, chunk: AudioChunk) {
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
    pub(super) fn close(&self) {
        self.closed.store(true, Ordering::SeqCst);
        self.cv.notify_all();
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn latest_wins_credits_stale_frames_and_defers_the_newest() {
        let q = Arc::new(VideoQueue::new());
        let (tx, rx) = mpsc::channel();
        let control = ControlSender { tx };
        let stats = SessionStats::default();
        for seq in 0..3u64 {
            q.push(
                FramePacket {
                    seq,
                    data: vec![seq as u8],
                    received_at: Instant::now(),
                    credit: Some(control.clone()),
                },
                &stats,
            );
        }
        let receiver = VideoReceiver { inner: q.clone() };
        let mut frame = receiver
            .recv_latest_timeout(Duration::from_millis(1), &stats)
            .expect("latest frame");
        assert_eq!(frame.seq, 2);
        assert_eq!(stats.snapshot().frames_dropped, 2);
        let mut stale_credits = 0;
        while rx.try_recv().is_ok() {
            stale_credits += 1;
        }
        assert_eq!(stale_credits, 2);

        let credit = frame.take_credit().expect("credit");
        drop(frame);
        assert!(rx.try_recv().is_err(), "drop after take_credit must not credit");
        drop(credit);
        assert!(rx.try_recv().is_ok(), "FrameCredit drop returns the credit");
    }

    #[test]
    fn pause_parks_credits_until_resume() {
        let (tx, rx) = mpsc::channel();
        let control = ControlSender { tx };
        let pause = PauseState::new();
        pause.set_paused(true);
        assert!(pause.is_paused());
        let credit = FrameCredit {
            credit: Some(control.clone()),
        };
        assert!(pause.park_credit_if_paused(credit));
        assert!(rx.try_recv().is_err(), "parked credit must not be returned");
        pause.set_paused(false);
        assert!(!pause.is_paused());
        assert!(rx.try_recv().is_ok(), "resume returns parked credits");
    }
}

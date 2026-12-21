//! Length-prefixed TCP video reader with bounded slot recycling.

use std::collections::VecDeque;
use std::net::TcpStream;
use std::sync::mpsc;

use rdma_display_proto as proto;

use super::slots::ClientSlotMemory;

/// Diagnostics shared by the TCP video-reader thread and the presenter: the
/// frame arrival cadence and how often the bounded buffer pool starved.
/// (Temporary instrumentation for the judder investigation.)
#[derive(Default)]
pub struct VideoReaderStats {
    inner: std::sync::Mutex<ReaderInner>,
}

#[derive(Default)]
struct ReaderInner {
    last_arrival_us: u64,
    /// recent inter-arrival gaps (µs), oldest first, bounded
    gaps: VecDeque<u64>,
    frames: u64,
    /// times the reader had no free buffer and had to wait on `recycle_rx`
    stalls: u64,
}

/// A snapshot of [`VideoReaderStats`] for logging.
#[derive(Clone, Copy, Default)]
pub struct VideoReaderSnapshot {
    pub frames: u64,
    pub stalls: u64,
    pub gap_p50_us: u64,
    pub gap_p95_us: u64,
    pub gap_max_us: u64,
}

impl VideoReaderStats {
    /// Record one frame arrival (µs, reader clock) and whether the reader had
    /// to wait for a recycled buffer before it could read it.
    fn observe(&self, now_us: u64, stalled: bool) {
        let mut g = self.inner.lock().unwrap();
        if stalled {
            g.stalls += 1;
        }
        if g.last_arrival_us != 0 && now_us > g.last_arrival_us {
            let gap = now_us - g.last_arrival_us;
            g.gaps.push_back(gap);
            while g.gaps.len() > 256 {
                g.gaps.pop_front();
            }
        }
        g.last_arrival_us = now_us;
        g.frames += 1;
    }

    /// Percentiles over the recent gaps; zero until measured.
    pub fn snapshot(&self) -> VideoReaderSnapshot {
        let g = self.inner.lock().unwrap();
        let mut v: Vec<u64> = g.gaps.iter().copied().collect();
        v.sort_unstable();
        let pick = |p: usize| -> u64 {
            if v.is_empty() {
                0
            } else {
                v[(v.len() * p / 100).min(v.len() - 1)]
            }
        };
        VideoReaderSnapshot {
            frames: g.frames,
            stalls: g.stalls,
            gap_p50_us: pick(50),
            gap_p95_us: pick(95),
            gap_max_us: v.last().copied().unwrap_or(0),
        }
    }
}

/// Read length-prefixed `[u32 len][u64 seq][payload]` video frames off the
/// TAG_VIDEO socket into freshly recycled buffers, handing `(seq, buf)` to the
/// presenter. A bounded pool provides backpressure: with all buffers checked
/// out the reader blocks on `recycle_rx` rather than growing latency.
pub fn spawn_video_reader(
    mut stream: TcpStream,
    pool: std::sync::Arc<ClientSlotMemory>,
    frame_tx: mpsc::Sender<(u64, usize, usize)>,
    recycle_rx: mpsc::Receiver<usize>,
    stats: std::sync::Arc<VideoReaderStats>,
    metrics: bool,
    mut open: Option<rdma_display_auth::Open>,
) -> std::thread::JoinHandle<()> {
    std::thread::Builder::new()
        .name("video-reader".into())
        .spawn(move || {
            let mut free: Vec<usize> = (0..pool.slots()).rev().collect();
            loop {
                let stalled;
                let slot = match free.pop() {
                    Some(s) => {
                        stalled = false;
                        s
                    }
                    None => {
                        stalled = true;
                        match recycle_rx.recv() {
                            Ok(s) => s,
                            Err(_) => break, // presenter gone
                        }
                    }
                };
                let mut hdr = [0u8; 12];
                if std::io::Read::read_exact(&mut stream, &mut hdr).is_err() {
                    break;
                }
                let len = u32::from_le_bytes(hdr[0..4].try_into().unwrap()) as usize;
                let seq = u64::from_le_bytes(hdr[4..12].try_into().unwrap());
                if len > pool.slot_capacity() {
                    log::debug!(
                        "[tcp] video frame {len} > slot capacity {}",
                        pool.slot_capacity()
                    );
                    break;
                }
                // SAFETY: `slot` is in this reader's free list, so the main
                // thread cannot touch it until we send it below.
                let dst = unsafe { &mut pool.slot_mut(slot)[..len] };
                if std::io::Read::read_exact(&mut stream, dst).is_err() {
                    break;
                }
                let plain_len = if let Some(o) = open.as_mut() {
                    match o.open_in_place_slice(unsafe { pool.slot_mut(slot) }, len) {
                        Ok(n) => n,
                        Err(e) => {
                            log::warn!("[tcp] video decrypt failed: {e:#}");
                            break;
                        }
                    }
                } else {
                    len
                };
                // arrival stamped after the payload lands in memory (only when
                // the client is collecting metrics — no per-frame work otherwise)
                if metrics {
                    stats.observe(proto::unix_now_us(), stalled);
                }
                if frame_tx.send((seq, slot, plain_len)).is_err() {
                    break;
                }
            }
        })
        .expect("spawn video-reader")
}


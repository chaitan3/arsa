//! Android-side collection for the shared unified metrics panel.
//!
//! Server `FrameStamp`s provide capture/encoder/send spans; local monotonic
//! timestamps provide receive -> decode -> rendered spans. Samples for a frame
//! are combined when all three pieces (server stamp, decode output, rendered
//! callback) have arrived.

use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;

use rdma_display_client_core::metrics::{MetricsWindow, StageSample};
use rdma_display_client_core::tcp::FrameCredit;
use rdma_display_proto::FrameStamp;

const PENDING_CAP: usize = 256;

pub(crate) struct AndroidMetrics {
    inner: Mutex<Inner>,
}

struct Inner {
    window: MetricsWindow,
    stamps: HashMap<u64, FrameStamp>,
    frames: HashMap<u64, FrameTiming>,
    pts_to_seq: HashMap<i64, u64>,
    /// Deferred credits keyed by MediaCodec PTS; released when the frame is
    /// rendered (or when overwritten/reset, via FrameCredit's Drop).
    credits: HashMap<i64, FrameCredit>,
    rtt_us: VecDeque<u64>,
}

struct FrameTiming {
    pts: i64,
    received_us: u64,
    decoded_us: Option<u64>,
    presented_us: Option<u64>,
    stamp: Option<FrameStamp>,
}

impl AndroidMetrics {
    pub(crate) fn new() -> Self {
        Self {
            inner: Mutex::new(Inner {
                window: MetricsWindow::new(),
                stamps: HashMap::new(),
                frames: HashMap::new(),
                pts_to_seq: HashMap::new(),
                credits: HashMap::new(),
                rtt_us: VecDeque::new(),
            }),
        }
    }

    pub(crate) fn reset(&self) {
        let mut inner = self.inner.lock().unwrap();
        inner.window.clear();
        inner.stamps.clear();
        inner.frames.clear();
        inner.pts_to_seq.clear();
        inner.credits.clear();
        inner.rtt_us.clear();
    }

    pub(crate) fn on_pong(&self, c0: u64, c2: u64) {
        if c2 <= c0 {
            return;
        }
        let mut inner = self.inner.lock().unwrap();
        inner.rtt_us.push_back(c2 - c0);
        while inner.rtt_us.len() > 16 {
            inner.rtt_us.pop_front();
        }
    }

    pub(crate) fn on_stamp(&self, stamp: FrameStamp) {
        let mut inner = self.inner.lock().unwrap();
        let seq = stamp.seq;
        if let Some(frame) = inner.frames.get_mut(&seq) {
            frame.stamp = Some(stamp);
        } else {
            if inner.stamps.len() >= PENDING_CAP {
                inner.stamps.clear();
            }
            inner.stamps.insert(seq, stamp);
        }
        try_finish(&mut inner, seq);
    }

    /// Called when a received frame is about to be queued into MediaCodec.
    /// The frame's server credit is attached here and released on rendered.
    pub(crate) fn on_frame_input(
        &self,
        seq: u64,
        pts_us: i64,
        received_us: u64,
        credit: Option<FrameCredit>,
    ) {
        let mut inner = self.inner.lock().unwrap();
        if inner.frames.len() >= PENDING_CAP {
            if let Some(oldest) = inner
                .frames
                .iter()
                .min_by_key(|(_, f)| f.received_us)
                .map(|(k, _)| *k)
            {
                if let Some(old) = inner.frames.remove(&oldest) {
                    inner.pts_to_seq.remove(&old.pts);
                    inner.credits.remove(&old.pts);
                }
            }
        }
        inner.pts_to_seq.insert(pts_us, seq);
        if let Some(credit) = credit {
            inner.credits.insert(pts_us, credit);
        }
        inner.frames.insert(
            seq,
            FrameTiming {
                pts: pts_us,
                received_us,
                decoded_us: None,
                presented_us: None,
                stamp: None,
            },
        );
    }

    /// Called when MediaCodec hands us a decoded output buffer.
    pub(crate) fn on_frame_decoded(&self, pts_us: i64, decoded_mono_us: u64) {
        let mut inner = self.inner.lock().unwrap();
        let Some(&seq) = inner.pts_to_seq.get(&pts_us) else {
            return;
        };
        if let Some(frame) = inner.frames.get_mut(&seq) {
            frame.decoded_us = Some(decoded_mono_us);
        }
        try_finish(&mut inner, seq);
    }

    /// Called by MediaCodec's frame-rendered callback (or immediately after
    /// release when the device predates that callback).
    pub(crate) fn on_frame_rendered(&self, pts_us: i64, rendered_mono_us: u64) {
        let mut inner = self.inner.lock().unwrap();
        // Rendering/consuming the frame is what returns its pacing credit.
        inner.credits.remove(&pts_us);
        let Some(seq) = inner.pts_to_seq.remove(&pts_us) else {
            return;
        };
        if let Some(frame) = inner.frames.get_mut(&seq) {
            frame.presented_us = Some(rendered_mono_us);
        }
        try_finish(&mut inner, seq);
    }

    pub(crate) fn render(
        &self,
        fps: f64,
        bandwidth_mbps: f64,
        width: u32,
        height: u32,
        codec: &str,
    ) -> String {
        let inner = self.inner.lock().unwrap();
        inner.window.render(fps, bandwidth_mbps, width, height, codec)
    }
}

fn try_finish(inner: &mut Inner, seq: u64) {
    let ready = inner.frames.get(&seq).is_some_and(|f| {
        f.decoded_us.is_some()
            && f.presented_us.is_some()
            && (f.stamp.is_some() || inner.stamps.contains_key(&seq))
    });
    if !ready {
        return;
    }
    let Some(frame) = inner.frames.remove(&seq) else {
        return;
    };
    inner.pts_to_seq.remove(&frame.pts);
    let Some(stamp) = frame.stamp.or_else(|| inner.stamps.remove(&seq)) else {
        return;
    };
    let capture_us = stamp.t0p.saturating_sub(stamp.t0);
    let encoder_us = stamp.t1.saturating_sub(stamp.t0p);
    let post_us = stamp.t2.saturating_sub(stamp.t1);
    let xfer_us = stamp.t2c.saturating_sub(stamp.t2);
    let one_way_us = inner.rtt_us.iter().copied().min().unwrap_or(0) / 2;
    let network_us = post_us
        .saturating_add(xfer_us)
        .saturating_add(one_way_us);
    let decoded = frame.decoded_us.unwrap_or(frame.received_us);
    let presented = frame.presented_us.unwrap_or(decoded);
    let decode_us = decoded.saturating_sub(frame.received_us);
    let presentation_us = presented.saturating_sub(decoded);
    let end_to_end_us = capture_us
        .saturating_add(encoder_us)
        .saturating_add(network_us)
        .saturating_add(decode_us)
        .saturating_add(presentation_us);
    if end_to_end_us <= 3_000_000 {
        inner.window.push(StageSample {
            id: seq,
            capture_us,
            encoder_us,
            network_us,
            decode_us,
            presentation_us,
            end_to_end_us,
        });
    }
}

//! Server frame pacing: credit-window policy and source-period estimator.
//!
//! The policy is selected per session from `Hello.frame_pacing`; there is no
//! server-wide pacing CLI option. Keeping the calculation and its tests here
//! isolates the transport timing math from the capture/session loop.

use std::collections::VecDeque;

/// Frame-pacing policy: how the server sizes its flow-control window — the most
/// frames it lets be in flight ahead of the client's display. The client credits
/// one per frame it consumes, so the window is what ties the server's send rate
/// to the client's present rate (see `rdma_display_rdma::ServerLink`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Pace {
    /// Present-paced: never more than one frame in flight — lowest latency, but
    /// can stall (drop the rate) when the link is slower than the display
    /// period.
    Latency,
    /// Never gate: buffer as far as the transport allows — smoothest cadence,
    /// highest latency.
    Smooth,
    /// Size the window from the measured link (default).
    Auto,
}

/// Flow-control window for `pace`, derived from the measured link.
///
/// `turnaround` is the send -> client-credit time (it already includes the
/// client's decode and its wait for the next present). `source_period` is the
/// **source** frame period — the capture cadence, which is independent of the
/// window. Their ratio is the bandwidth-delay product counted in frames — how
/// many frames must be in flight for the pipeline not to stall — so the window
/// is `ceil(turnaround / source_period)`, floored at 1 (present-paced) and
/// capped at the transport maximum (the staging-slot count).
///
/// The denominator must be the *source* period, never the send interval: the
/// send interval is a consequence of the window (in steady state
/// `send_interval == turnaround / window`), so using it makes the formula
/// `ceil(turnaround / (turnaround/window)) == window` — a neutral fixed point
/// that can never climb out of a bad value (which is exactly how it collapsed
/// to 1 on a 30 ms link).
pub(crate) fn pace_window(pace: Pace, turnaround_us: u64, source_period_us: u64, max: usize) -> usize {
    let max = max.max(1);
    match pace {
        Pace::Latency => 1,
        Pace::Smooth => max,
        Pace::Auto => {
            if turnaround_us == 0 || source_period_us == 0 {
                // not measured yet: a small, safe, low-latency default
                return 2.min(max);
            }
            (turnaround_us.div_ceil(source_period_us) as usize).clamp(1, max)
        }
    }
}

/// The source frame period, measured from the capture timestamps (`t0`). Unlike
/// the send interval this is independent of the flow-control window, so it is
/// the correct denominator for the window.
///
/// The raw interval is noisy and bimodal: in fence mode `t0` is the trace
/// reader's own clock (scheduling jitter), and the compositor only flips on
/// damage, so a short idle gap shows up as a long interval. An EMA over the raw
/// intervals therefore wobbled between ~16 and ~155 ms and made the window
/// oscillate 1..3 (with the p95 latency spiking whenever it dipped to 1).
///
/// Use the *minimum* of a sliding window of intervals instead: it is the
/// display period (the fastest flip), which rejects the idle gaps, the slow
/// tail of the jitter, and — importantly — the pipeline's own achieved cadence,
/// so the window can't be throttled by the very rate it produced.
#[derive(Default)]
pub(crate) struct SourcePeriod {
    /// `t0` (unix µs) of the previous captured frame; 0 = none yet
    last_t0: u64,
    /// recent inter-frame intervals (µs), oldest first, bounded to `WINDOW`
    recent: VecDeque<u64>,
    /// low percentile of `recent` (µs); 0 until measured
    estimate_us: u64,
    /// known output frame period (µs) from the display mode; 0 = unknown. The
    /// estimate is floored at this — an interval shorter than a vblank is a
    /// measurement artifact (two `t0` reads close together), not a real flip —
    /// and capped at twice it, so a sustained slow/idle source cannot halve the
    /// flow-control window.
    floor_us: u64,
}

impl SourcePeriod {
    /// Intervals kept for the estimate (~0.5 s at 60 Hz).
    const WINDOW: usize = 32;
    /// Percentile of the sorted intervals. The **minimum** (0) is the display
    /// period — the fastest the compositor flips. A higher percentile instead
    /// follows the *achieved* cadence, which is self-limiting: a throttled
    /// pipeline reports long intervals, those shrink the flow-control window,
    /// which throttles it further. The minimum floors the window at the display
    /// period and breaks that loop. It is then clamped into
    /// `[floor_us, 2 * floor_us]` so neither the artifact tail nor a slow
    /// stretch can move the period far off the display rate.
    const PCT: usize = 0;
    /// Upper clamp on the estimate, as a multiple of the output period.
    const MAX_FACTOR: u64 = 2;

    /// New estimator anchored on the output's frame period (0 = unknown).
    pub(crate) fn new(floor_us: u64) -> Self {
        SourcePeriod { floor_us, ..SourcePeriod::default() }
    }

    /// Feed one captured frame's `t0`.
    pub(crate) fn observe(&mut self, t0: u64) {
        if self.last_t0 != 0 && t0 > self.last_t0 {
            self.observe_interval(t0 - self.last_t0);
        }
        self.last_t0 = t0;
    }

    /// Feed a capture-to-capture interval directly (µs). Used by encoded
    /// sessions whose source runs inside the shared media backend: the
    /// producer measures every source frame, including frames the latest-wins
    /// mailbox supersedes, so the estimate cannot be trapped by the consumer's
    /// current send cadence.
    pub(crate) fn observe_interval(&mut self, dt: u64) {
        // drop absurd/duplicate gaps (a paused/blanked screen), not the
        // ordinary damage-driven ones — the percentile handles those
        if dt == 0 || dt >= 1_000_000 {
            return;
        }
        self.recent.push_back(dt);
        while self.recent.len() > Self::WINDOW {
            self.recent.pop_front();
        }
        let p = Self::percentile(&self.recent, Self::PCT);
        self.estimate_us = if self.floor_us == 0 {
            p
        } else {
            p.clamp(self.floor_us, self.floor_us * Self::MAX_FACTOR)
        };
    }

    /// The active source frame period (µs). Before any samples, fall back to
    /// the known output frame period so a fresh session does not stay on the
    /// small "not measured" window (which capped high-latency links).
    pub(crate) fn period_us(&self) -> u64 {
        if self.estimate_us != 0 {
            self.estimate_us
        } else {
            self.floor_us
        }
    }

    /// `pct`-th percentile of `v` (0..=100); 0 for an empty window.
    fn percentile(v: &VecDeque<u64>, pct: usize) -> u64 {
        if v.is_empty() {
            return 0;
        }
        let mut s: Vec<u64> = v.iter().copied().collect();
        s.sort_unstable();
        s[(s.len() * pct / 100).min(s.len() - 1)]
    }
}

#[cfg(test)]
mod tests {
    use super::{pace_window, Pace, SourcePeriod};

    #[test]
    fn source_period_is_floored_at_the_display_period() {
        let mut sp = SourcePeriod::new(16_667);
        let mut t0 = 1_000_000u64;
        sp.observe(t0);
        t0 += 16_667;
        sp.observe(t0);
        t0 += 3_000;
        sp.observe(t0);
        t0 += 16_667;
        sp.observe(t0);
        assert_eq!(sp.period_us(), 16_667, "artifact must not shrink the period");

        let mut sp = SourcePeriod::new(16_667);
        let mut t0 = 1_000_000u64;
        sp.observe(t0);
        for _ in 0..4 {
            t0 += 40_000;
            sp.observe(t0);
        }
        assert_eq!(sp.period_us(), 33_334, "slow source must not halve the window");

        let mut sp = SourcePeriod::new(0);
        let mut t0 = 1_000_000u64;
        sp.observe(t0);
        t0 += 16_667;
        sp.observe(t0);
        t0 += 3_000;
        sp.observe(t0);
        assert_eq!(sp.period_us(), 3_000);
    }

    #[test]
    fn latency_mode_is_present_paced() {
        assert_eq!(pace_window(Pace::Latency, 10_000, 16_000, 3), 1);
        assert_eq!(pace_window(Pace::Latency, 0, 0, 3), 1);
    }

    #[test]
    fn smooth_mode_uses_the_transport_maximum() {
        assert_eq!(pace_window(Pace::Smooth, 10_000, 16_000, 3), 3);
        assert_eq!(pace_window(Pace::Smooth, 0, 0, 0), 1);
    }

    #[test]
    fn auto_is_a_safe_default_then_the_frame_bdp() {
        assert_eq!(pace_window(Pace::Auto, 0, 0, 3), 2);
        assert_eq!(pace_window(Pace::Auto, 0, 16_000, 3), 2);
        assert_eq!(pace_window(Pace::Auto, 8_000, 16_000, 3), 1);
        assert_eq!(pace_window(Pace::Auto, 24_000, 16_000, 3), 2);
        assert_eq!(pace_window(Pace::Auto, 100_000, 16_000, 3), 3);
    }

    #[test]
    fn auto_uses_the_source_period_not_the_send_interval() {
        assert_eq!(pace_window(Pace::Auto, 40_000, 16_700, 3), 3);
        assert_eq!(pace_window(Pace::Auto, 40_000, 16_700, 8), 3);
    }

    #[test]
    fn empty_until_two_samples() {
        let mut s = SourcePeriod::default();
        assert_eq!(s.period_us(), 0);
        s.observe(1_000_000);
        assert_eq!(s.period_us(), 0);
        s.observe(1_016_667);
        assert_eq!(s.period_us(), 16_667);
    }

    #[test]
    fn known_display_period_is_the_initial_estimate() {
        let s = SourcePeriod::new(16_666);
        assert_eq!(s.period_us(), 16_666);
        assert_eq!(pace_window(Pace::Auto, 50_000, s.period_us(), 5), 4);
        assert_eq!(pace_window(Pace::Auto, 33_000, s.period_us(), 5), 2);
    }

    #[test]
    fn observe_interval_tracks_capture_cadence() {
        let mut s = SourcePeriod::new(16_666);
        s.observe_interval(100_000); // clamped to 2x the display period
        assert_eq!(s.period_us(), 33_332);
        s.observe_interval(16_667);
        assert_eq!(s.period_us(), 16_667);
        s.observe_interval(0);
        s.observe_interval(2_000_000);
        assert_eq!(s.period_us(), 16_667);
    }

    #[test]
    fn converges_on_the_active_period_ignoring_idle_gaps() {
        let mut s = SourcePeriod::default();
        let mut t = 1_000_000u64;
        s.observe(t);
        for i in 0..80u64 {
            t += if i % 5 == 4 { 150_000 } else { 16_667 };
            s.observe(t);
        }
        let p = s.period_us();
        assert!((15_000..=25_000).contains(&p), "period {p} us (want ~16667)");
    }
}

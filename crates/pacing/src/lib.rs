//! Shared frame pacing: credit-window state, policy, and source-period
//! estimation. Used by the native/Android transport links and the web
//! WebSocket session so all clients obey the same window math.

use std::collections::VecDeque;

/// How many recent send -> credit turnarounds the windowed max keeps. Bounds
/// how long a one-off stall (a retransmit, a scheduling hiccup) can hold the
/// flow-control window — and therefore latency — high.
pub const TURNAROUND_WINDOW: usize = 16;

fn ema(prev: u64, sample: u64) -> u64 {
    if prev == 0 {
        sample
    } else {
        (prev * 7 + sample) / 8
    }
}

/// Frame-pacing policy: how the server sizes its flow-control window — the most
/// frames it lets be in flight ahead of the client's display. The client credits
/// one per frame it consumes, so the window is what ties the server's send rate
/// to the client's present rate.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Pace {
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
/// client's decode and its wait for the next present or render). `source_period`
/// is the **source** frame period — the capture cadence, which is independent of
/// the window. Their ratio is the bandwidth-delay product counted in frames —
/// how many frames must be in flight for the pipeline not to stall — so the
/// window is `ceil(turnaround / source_period)`, floored at 1 (present-paced)
/// and capped at the transport maximum.
///
/// The denominator must be the *source* period, never the send interval: the
/// send interval is a consequence of the window (in steady state
/// `send_interval == turnaround / window`), so using it makes the formula
/// `ceil(turnaround / (turnaround/window)) == window`: a neutral fixed point
/// that can never climb out of a bad value (which is exactly how it collapsed
/// to 1 on a 30 ms link).
pub fn pace_window(pace: Pace, turnaround_us: u64, source_period_us: u64, max: usize) -> usize {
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

/// The source frame period, measured from capture timestamps/interval reports.
/// Unlike the send interval this is independent of the flow-control window, so
/// it is the correct denominator for the window.
#[derive(Default, Clone, Debug)]
pub struct SourcePeriod {
    /// `t0` (unix µs) of the previous captured frame; 0 = none yet
    last_t0: u64,
    /// recent inter-frame intervals (µs), oldest first, bounded to `WINDOW`
    recent: VecDeque<u64>,
    /// low percentile of `recent` (µs); 0 until measured
    estimate_us: u64,
    /// known output frame period (µs) from the display mode; 0 = unknown. The
    /// estimate is floored at this — an interval shorter than a vblank is a
    /// measurement artifact — and capped at twice it, so a sustained slow/idle
    /// source cannot halve the flow-control window.
    floor_us: u64,
}

impl SourcePeriod {
    /// Intervals kept for the estimate (~0.5 s at 60 Hz).
    const WINDOW: usize = 32;
    /// Percentile of the sorted intervals. The minimum (0) is the display
    /// period; a higher percentile would follow the achieved cadence and become
    /// self-limiting.
    const PCT: usize = 0;
    /// Upper clamp on the estimate, as a multiple of the output period.
    const MAX_FACTOR: u64 = 2;

    /// New estimator anchored on the output's frame period (0 = unknown).
    pub fn new(floor_us: u64) -> Self {
        SourcePeriod {
            floor_us,
            ..SourcePeriod::default()
        }
    }

    /// Feed one captured frame's `t0`.
    pub fn observe(&mut self, t0: u64) {
        if self.last_t0 != 0 && t0 > self.last_t0 {
            let dt = t0 - self.last_t0;
            // drop only absurd gaps (a paused/blanked screen), not ordinary
            // damage-driven gaps — the percentile handles them
            self.observe_interval(dt);
        }
        self.last_t0 = t0;
    }

    /// Feed a capture-to-capture interval directly (µs). Used by encoded
    /// sessions whose source runs inside the shared media backend: the producer
    /// measures every source frame, including frames the latest-wins mailbox
    /// supersedes, so the estimate cannot be trapped by the consumer's current
    /// send cadence.
    pub fn observe_interval(&mut self, dt: u64) {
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
    pub fn period_us(&self) -> u64 {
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

/// Transport-neutral credit-window and link-timing state.
///
/// The transport owns how slots/buffers are freed and how it waits for credits;
/// this owns the shared semantics:
/// - how many frames may be sent-but-uncredited (`window`)
/// - send -> credit turnaround (windowed max)
/// - send interval EMA (diagnostics only)
#[derive(Clone, Debug)]
pub struct WindowState {
    window: usize,
    max_window: usize,
    inflight: usize,
    send_times: VecDeque<u64>,
    turnaround_recent: VecDeque<u64>,
    turnaround_us: u64,
    send_interval_us: u64,
    last_send_us: u64,
}

impl WindowState {
    pub fn new(max_window: usize) -> Self {
        let max_window = max_window.max(1);
        Self {
            window: max_window,
            max_window,
            inflight: 0,
            send_times: VecDeque::new(),
            turnaround_recent: VecDeque::new(),
            turnaround_us: 0,
            send_interval_us: 0,
            last_send_us: 0,
        }
    }

    /// Whether one more frame may be sent without exceeding the window.
    pub fn window_open(&self) -> bool {
        self.inflight < self.window
    }

    /// Current flow-control window (max frames sent-but-uncredited).
    pub fn window(&self) -> usize {
        self.window
    }

    /// Hard upper bound for the window.
    pub fn max_window(&self) -> usize {
        self.max_window
    }

    /// Narrow (or widen) the window; clamped to `[1, max_window]`.
    pub fn set_window(&mut self, n: usize) -> usize {
        self.window = n.clamp(1, self.max_window.max(1));
        self.window
    }

    /// Update the window from the shared pacing policy.
    pub fn update_window(&mut self, pace: Pace, source_period_us: u64) -> usize {
        let target = pace_window(pace, self.turnaround_us, source_period_us, self.max_window);
        self.set_window(target)
    }

    /// Max send -> credit turnaround over the last `TURNAROUND_WINDOW` credits
    /// (µs); 0 until measured.
    pub fn turnaround_us(&self) -> u64 {
        self.turnaround_us
    }

    /// EMA of the interval between sends (µs); diagnostics only.
    pub fn send_interval_us(&self) -> u64 {
        self.send_interval_us
    }

    /// Frames sent and not yet credited.
    pub fn inflight(&self) -> usize {
        self.inflight
    }

    /// Record a sent frame at `now_us` (unix µs): bump in-flight and stamp the
    /// send time used to measure turnaround.
    pub fn note_send(&mut self, now_us: u64) {
        if self.last_send_us != 0 {
            let dt = now_us.saturating_sub(self.last_send_us);
            if dt > 0 {
                self.send_interval_us = ema(self.send_interval_us, dt);
            }
        }
        self.last_send_us = now_us;
        self.send_times.push_back(now_us);
        if self.send_times.len() > 256 {
            self.send_times.pop_front();
        }
        self.inflight = self.inflight.saturating_add(1);
    }

    /// Undo [`note_send`](Self::note_send) for a claimed frame that turned out
    /// not to be sent.
    pub fn note_unsend(&mut self) {
        self.inflight = self.inflight.saturating_sub(1);
        self.send_times.pop_back();
    }

    /// Apply one client credit received at `at_us` (unix µs).
    pub fn apply_credit(&mut self, at_us: u64) {
        self.inflight = self.inflight.saturating_sub(1);
        if let Some(t0) = self.send_times.pop_front() {
            let dt = at_us.saturating_sub(t0);
            if dt > 0 {
                self.turnaround_recent.push_back(dt);
                while self.turnaround_recent.len() > TURNAROUND_WINDOW {
                    self.turnaround_recent.pop_front();
                }
                self.turnaround_us = self.turnaround_recent.iter().copied().max().unwrap_or(0);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{pace_window, Pace, SourcePeriod, WindowState};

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

    #[test]
    fn window_state_tracks_turnaround_and_updates_policy() {
        let mut w = WindowState::new(5);
        assert_eq!(w.window(), 5);
        assert!(w.window_open());
        w.note_send(1_000);
        w.note_send(17_000);
        assert_eq!(w.inflight(), 2);
        w.apply_credit(50_000);
        assert_eq!(w.inflight(), 1);
        assert_eq!(w.turnaround_us(), 49_000);
        assert_eq!(w.update_window(Pace::Auto, 16_667), 3);
        assert_eq!(w.update_window(Pace::Latency, 16_667), 1);
        assert_eq!(w.update_window(Pace::Smooth, 16_667), 5);
        w.note_unsend();
        assert_eq!(w.inflight(), 0);
    }
}

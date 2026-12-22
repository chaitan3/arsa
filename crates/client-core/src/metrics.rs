//! Shared user-facing latency and bandwidth metrics.
//!
//! Native, web, and Android clients all present the same summary:
//! resolution/codec, received FPS and bandwidth, then the latency stages
//! Capture, Encoder, Network, Decode, Presentation and End-to-end. Each client
//! feeds the same [`StageSample`] shape into a [`MetricsWindow`]; the renderer
//! is shared by native and Android, and the web client mirrors
//! [`MetricsReport::render`] exactly.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

/// Rolling sample window for stage medians and end-to-end p95.
pub const SAMPLE_WINDOW: usize = 64;

/// Latency stages for one displayed frame, all in microseconds.
///
/// The five stages sum to `end_to_end_us`:
/// - `capture_us`: server capture queue/import until ready to encode
/// - `encoder_us`: server encoder until coded frame ready
/// - `network_us`: server send/transport + wire transit
/// - `decode_us`: client receive until decoded output is ready
/// - `presentation_us`: decoded output until presented/on-screen
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StageSample {
    /// Monotonic frame identifier, used to update a sample when presentation
    /// feedback arrives after the first match.
    pub id: u64,
    pub capture_us: u64,
    pub encoder_us: u64,
    pub network_us: u64,
    pub decode_us: u64,
    pub presentation_us: u64,
    pub end_to_end_us: u64,
}

/// One renderable snapshot of the unified metrics panel.
#[derive(Clone, Debug, Default)]
pub struct MetricsReport {
    pub width: u32,
    pub height: u32,
    pub codec: String,
    pub fps: f64,
    pub bandwidth_mbps: f64,
    pub capture_ms: Option<f64>,
    pub encoder_ms: Option<f64>,
    pub network_ms: Option<f64>,
    pub decode_ms: Option<f64>,
    pub presentation_ms: Option<f64>,
    pub end_to_end_ms: Option<f64>,
    pub end_to_end_p95_ms: Option<f64>,
}

fn stage_line(label: &str, value: Option<f64>) -> String {
    match value {
        Some(v) => format!("{label:<12}{v:>6.1} ms"),
        None => format!("{label:<12}{:>9}", "n/a"),
    }
}

impl MetricsReport {
    /// Render the shared user-facing text block (no trailing newline).
    pub fn render(&self) -> String {
        let res = if self.width > 0 && self.height > 0 {
            format!("{}x{}", self.width, self.height)
        } else {
            "?x?".to_string()
        };
        let lower = self.codec.to_ascii_lowercase();
        let codec = if self.codec.is_empty() {
            "video"
        } else if lower == "h264" || lower == "avc" || lower.starts_with("avc1") {
            "H.264"
        } else if lower == "h265" || lower == "hevc" {
            "H.265"
        } else if lower == "av1" {
            "AV1"
        } else {
            self.codec.as_str()
        };
        let mut lines = Vec::with_capacity(7);
        lines.push(format!(
            "{} {}  {:.1} fps  {:.1} Mbps",
            res, codec, self.fps, self.bandwidth_mbps
        ));
        lines.push(stage_line("Capture", self.capture_ms));
        lines.push(stage_line("Encoder", self.encoder_ms));
        lines.push(stage_line("Network", self.network_ms));
        lines.push(stage_line("Decode", self.decode_ms));
        lines.push(stage_line("Presentation", self.presentation_ms));
        let end = match (self.end_to_end_ms, self.end_to_end_p95_ms) {
            (Some(m), Some(p)) => format!("{:<12}{:>6.1} ms  p95 {:>5.1} ms", "End-to-end", m, p),
            _ => format!("{:<12}{:>9}", "End-to-end", "n/a"),
        };
        lines.push(end);
        lines.join("\n")
    }
}

fn median_ms(v: &mut [u64]) -> Option<f64> {
    if v.is_empty() {
        return None;
    }
    v.sort_unstable();
    Some(v[v.len() / 2] as f64 / 1000.0)
}

fn p95_ms(v: &mut [u64]) -> Option<f64> {
    if v.is_empty() {
        return None;
    }
    v.sort_unstable();
    let idx = (v.len() * 95 / 100).min(v.len() - 1);
    Some(v[idx] as f64 / 1000.0)
}

/// Rolling window of frame stage samples plus the unified renderer.
#[derive(Clone, Debug, Default)]
pub struct MetricsWindow {
    samples: VecDeque<StageSample>,
}

impl MetricsWindow {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.samples.clear();
    }

    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    pub fn len(&self) -> usize {
        self.samples.len()
    }

    pub fn push(&mut self, sample: StageSample) {
        if self.samples.len() >= SAMPLE_WINDOW {
            self.samples.pop_front();
        }
        self.samples.push_back(sample);
    }

    /// Replace the sample with `id` (e.g. when presentation feedback arrives
    /// after the frame was first matched). If it was already evicted, ignore.
    pub fn update(&mut self, id: u64, sample: StageSample) {
        if let Some(existing) = self.samples.iter_mut().rev().find(|s| s.id == id) {
            *existing = sample;
        }
    }

    pub fn report(
        &self,
        fps: f64,
        bandwidth_mbps: f64,
        width: u32,
        height: u32,
        codec: &str,
    ) -> MetricsReport {
        let mut capture: Vec<u64> = self.samples.iter().map(|s| s.capture_us).collect();
        let mut encoder: Vec<u64> = self.samples.iter().map(|s| s.encoder_us).collect();
        let mut network: Vec<u64> = self.samples.iter().map(|s| s.network_us).collect();
        let mut decode: Vec<u64> = self.samples.iter().map(|s| s.decode_us).collect();
        let mut present: Vec<u64> = self.samples.iter().map(|s| s.presentation_us).collect();
        let mut e2e: Vec<u64> = self.samples.iter().map(|s| s.end_to_end_us).collect();
        MetricsReport {
            width,
            height,
            codec: codec.to_string(),
            fps,
            bandwidth_mbps,
            capture_ms: median_ms(&mut capture),
            encoder_ms: median_ms(&mut encoder),
            network_ms: median_ms(&mut network),
            decode_ms: median_ms(&mut decode),
            presentation_ms: median_ms(&mut present),
            end_to_end_ms: median_ms(&mut e2e),
            end_to_end_p95_ms: p95_ms(&mut e2e),
        }
    }

    pub fn render(
        &self,
        fps: f64,
        bandwidth_mbps: f64,
        width: u32,
        height: u32,
        codec: &str,
    ) -> String {
        self.report(fps, bandwidth_mbps, width, height, codec)
            .render()
    }
}

/// Trailing one-second receive rate used for FPS and bandwidth.
#[derive(Clone, Debug, Default)]
pub struct ThroughputWindow {
    events: VecDeque<(Instant, usize)>,
}

impl ThroughputWindow {
    pub fn clear(&mut self) {
        self.events.clear();
    }

    /// Record one received video frame and its coded byte length.
    pub fn note(&mut self, bytes: usize, at: Instant) {
        self.events.push_back((at, bytes));
        self.prune(at);
    }

    fn prune(&mut self, now: Instant) {
        let keep = Duration::from_secs(1);
        while let Some((t, _)) = self.events.front() {
            if now.saturating_duration_since(*t) > keep {
                self.events.pop_front();
            } else {
                break;
            }
        }
    }

    /// Received frames per second and Mbit/s over the trailing second.
    pub fn snapshot(&mut self, now: Instant) -> (f64, f64) {
        self.prune(now);
        if self.events.is_empty() {
            return (0.0, 0.0);
        }
        let frames = self.events.len() as f64;
        let bytes: usize = self.events.iter().map(|(_, b)| *b).sum();
        (frames, bytes as f64 * 8.0 / 1_000_000.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_unified_friendly_summary() {
        let mut w = MetricsWindow::new();
        for i in 0..4u64 {
            w.push(StageSample {
                id: i,
                capture_us: 1_500,
                encoder_us: 3_000,
                network_us: 2_000,
                decode_us: 4_000,
                presentation_us: 5_000,
                end_to_end_us: 15_500,
            });
        }
        let text = w.render(60.0, 12.4, 1920, 1080, "H.264");
        let lines: Vec<&str> = text.split('\n').collect();
        assert_eq!(lines[0], "1920x1080 H.264  60.0 fps  12.4 Mbps");
        assert!(lines[1].starts_with("Capture") && lines[1].ends_with("1.5 ms"));
        assert!(lines[2].starts_with("Encoder") && lines[2].ends_with("3.0 ms"));
        assert!(lines[3].starts_with("Network") && lines[3].ends_with("2.0 ms"));
        assert!(lines[4].starts_with("Decode") && lines[4].ends_with("4.0 ms"));
        assert!(lines[5].starts_with("Presentation") && lines[5].ends_with("5.0 ms"));
        assert!(lines[6].starts_with("End-to-end") && lines[6].contains("15.5 ms"));
        assert!(lines.iter().all(|l| l.chars().count() <= 50));
    }

    #[test]
    fn empty_window_renders_na() {
        let w = MetricsWindow::new();
        let text = w.render(0.0, 0.0, 0, 0, "");
        assert!(text.contains("?x? video"));
        assert!(text.contains("n/a"));
    }

    #[test]
    fn throughput_is_trailing_one_second() {
        let t0 = Instant::now();
        let mut w = ThroughputWindow::default();
        for i in 0..30 {
            w.note(1000, t0 + Duration::from_millis(i * 30));
        }
        // 30 frames / 1.0 s = 30 fps, 30 kB/s = 0.24 Mbit/s
        let (fps, mbps) = w.snapshot(t0 + Duration::from_millis(900));
        assert_eq!(fps, 30.0);
        assert!((mbps - 0.24).abs() < 1e-9);
        // After a second of silence the old events fall out.
        let (fps, mbps) = w.snapshot(t0 + Duration::from_secs(2));
        assert_eq!((fps, mbps), (0.0, 0.0));
    }
}

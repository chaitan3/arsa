//! H.264 encoder policy helpers: SPS level selection and the lightweight
//! bitrate-to-QP controller. Kept separate from Vulkan session management so
//! the policy is unit-testable and `H264Config` stays immutable.

/// Pick the smallest H.264 level that covers the frame size and macroblock
/// rate (Main profile levels 3.0..5.2). Android/TV decoders advertise a max
/// level, so advertising 5.2 for a 720p stream needlessly breaks them.
pub(crate) fn choose_h264_level(frame_mbs: u32, mbps: u32) -> u32 {
    const LEVELS: &[(u32, u32, u32)] = &[
        (30, 1620, 40500),
        (31, 3600, 108000),
        (32, 5120, 216000),
        (40, 8192, 245760),
        (41, 8192, 245760),
        (42, 8704, 522240),
        (50, 22080, 589824),
        (51, 36864, 983040),
        (52, 36864, 2073600),
    ];
    LEVELS
        .iter()
        .find(|&&(_, max_fs, max_mbps)| frame_mbs <= max_fs && mbps <= max_mbps)
        .map(|&(level, _, _)| level)
        .unwrap_or(52)
}

/// Per-frame closed-loop QP adjustment for the all-intra H.264 encoder when a
/// bitrate target is configured. Zero target leaves QP untouched (legacy fixed
/// QP behavior).
#[derive(Clone, Copy, Debug)]
pub(crate) struct RateController {
    qp: u32,
    target_bytes: Option<f64>,
}

impl RateController {
    pub(crate) fn new(qp: u32, bitrate_kbps: u32, fps: u32) -> Self {
        let target_bytes = (bitrate_kbps > 0).then(|| {
            (bitrate_kbps as f64 * 1000.0 / 8.0 / fps.max(1) as f64).max(1.0)
        });
        Self { qp, target_bytes }
    }

    pub(crate) fn qp(&self) -> u32 {
        self.qp
    }

    pub(crate) fn observe(&mut self, frame_bytes: usize) {
        let Some(target_bytes) = self.target_bytes else {
            return;
        };
        let ratio = frame_bytes as f64 / target_bytes;
        if (0.90..=1.10).contains(&ratio) {
            return;
        }
        let step = ((ratio - 1.0) * 3.0).round().clamp(-2.0, 2.0) as i32;
        let next = (self.qp as i32 + step).clamp(1, 51) as u32;
        if next != self.qp {
            log::debug!(
                "[h264] bitrate control: frame {} B, target {:.0} B, QP {} -> {}",
                frame_bytes,
                target_bytes,
                self.qp,
                next
            );
            self.qp = next;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn level_selection_matches_resolution_and_fps() {
        // 720p60: 80x45 MB = 3600 MB/frame, 216000 MB/s -> 3.2
        assert_eq!(choose_h264_level(3600, 216_000), 32);
        // 1080p60: 120x68 = 8160, 489600 MB/s -> 4.2
        assert_eq!(choose_h264_level(8160, 489_600), 42);
        // 4K60: 240x135 = 32400, 1,944,000 MB/s -> 5.2
        assert_eq!(choose_h264_level(32_400, 1_944_000), 52);
    }

    #[test]
    fn zero_bitrate_keeps_fixed_qp() {
        let mut rc = RateController::new(26, 0, 60);
        rc.observe(10_000_000);
        assert_eq!(rc.qp(), 26);
    }

    #[test]
    fn oversize_frame_raises_qp_and_small_frame_lowers_it() {
        let mut rc = RateController::new(26, 60_000, 60); // target = 125 KB/frame
        rc.observe(500_000);
        assert!(rc.qp() > 26);
        let high = rc.qp();
        rc.observe(1_000);
        assert!(rc.qp() < high);
    }
}

//! Internal capture + encode producer used by [`MediaBackend`].
//!
//! This is not a transport adapter. It owns exactly one capture source and one
//! `FrameCodec`, and returns encoded access units to the backend thread.

use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use rdma_display_capture::{CaptureEvent, CaptureSource, ScreenSize};
use rdma_display_codec::Codec;
use rdma_display_lifecycle::{Running, Stop};

use crate::backend::{EncodedVideo, VideoTiming};
use crate::gpu::{Gpu, SharedStaging};
use crate::FrameCodec;

pub struct VideoSession {
    gpu: Arc<Gpu>,
    staging: SharedStaging,
    fc: FrameCodec,
    source: Running,
    rx: std::sync::mpsc::Receiver<CaptureEvent>,
    codec: Codec,
    stream: rdma_display_proto::StreamOptions,
    geometry: Option<(u32, u32, u32, usize)>,
    screen: Arc<ScreenSize>,
    stop: Stop,
    out: Vec<u8>,
    /// Capture timestamp (`t0`) of the last frame that passed the fps cap.
    /// Comparing source timestamps (not post-encode wall time) avoids counting
    /// encoder latency against the frame interval and halving a 60 fps stream.
    last_output_t0: u64,
    /// Capture timestamp of the previous source event, for the source-period
    /// estimate. Updated for every source frame, including frames skipped by
    /// the fps gate, so it tracks the source cadence rather than the consumer.
    last_capture_t0: u64,
}

impl VideoSession {
    pub fn start(
        source: Box<dyn CaptureSource>,
        gpu: Arc<Gpu>,
        codec: Codec,
        stream: rdma_display_proto::StreamOptions,
        screen: Arc<ScreenSize>,
        stop: Stop,
    ) -> Result<Self> {
        let (tx, rx) = std::sync::mpsc::channel();
        let source = CaptureSource::spawn(source, tx)?;
        Ok(Self {
            gpu,
            staging: Arc::new(std::sync::Mutex::new(None)),
            fc: FrameCodec::new(),
            source,
            rx,
            codec,
            stream,
            geometry: None,
            screen,
            stop,
            out: Vec::new(),
            last_output_t0: 0,
            last_capture_t0: 0,
        })
    }

    /// Produce the next encoded access unit. Returns `None` only when the
    /// source ends or the owning session is being stopped.
    pub fn next(&mut self) -> Result<Option<EncodedVideo>> {
        loop {
            if self.stop.stopped() {
                return Ok(None);
            }
            let (d, capture_t0) = match self.rx.recv_timeout(Duration::from_millis(20)) {
                Ok(CaptureEvent::Scanout(d, t0)) => (d, t0),
                Ok(CaptureEvent::Disabled) => continue,
                Ok(_) => continue,
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue,
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => return Ok(None),
            };
            let mut t0_unix_us = if capture_t0 == 0 {
                rdma_display_proto::unix_now_us()
            } else {
                capture_t0
            };
            let capture_interval_us = if self.last_capture_t0 != 0
                && t0_unix_us > self.last_capture_t0
                && t0_unix_us - self.last_capture_t0 < 1_000_000
            {
                t0_unix_us - self.last_capture_t0
            } else {
                0
            };
            self.last_capture_t0 = t0_unix_us;
            if !fps_gate_accepts(self.last_output_t0, t0_unix_us, self.stream.fps) {
                continue;
            }
            let f = &d.format;
            let key = (f.width, f.height, f.stride, f.frame_bytes() as usize);
            if self.geometry != Some(key) {
                self.out.resize(key.3, 0);
                self.fc.configure(
                    &self.gpu,
                    &self.staging,
                    self.codec,
                    f.width,
                    f.height,
                    f.stride,
                    key.3,
                    self.stream.fps as u32,
                    self.stream.bitrate_kbps,
                )?;
                self.geometry = Some(key);
            }
            let picked = rdma_display_proto::unix_now_us();
            if t0_unix_us == 0 || picked.saturating_sub(t0_unix_us) > 1_000_000 {
                t0_unix_us = picked;
            }
            self.fc.set_scanout(&d)?;
            let t0p_unix_us = rdma_display_proto::unix_now_us();
            let (_, n, mat) = self.fc.encode_scanout(0, &mut self.out)?;
            if n == 0 {
                continue;
            }
            let coded = self.out[..n].to_vec();
            let t1_unix_us = rdma_display_proto::unix_now_us();
            let (width, height) = (f.width, f.height);
            self.screen.set(width, height);
            self.last_output_t0 = t0_unix_us;
            return Ok(Some(EncodedVideo {
                codec: self.codec.id(),
                data: coded,
                parameter_sets: self.fc.video_parameter_sets().unwrap_or_default(),
                keyframe: true,
                timestamp_us: t0_unix_us,
                width,
                height,
                timing: VideoTiming {
                    t0_unix_us,
                    t0p_unix_us,
                    t1_unix_us,
                },
                mat,
                capture_interval_us,
            }));
        }
    }
}

/// Frame-rate cap used by the shared encoded producer. The comparison uses
/// capture timestamps with a small tolerance so a 60 Hz source (16.67 ms)
/// isn't halved by a 16 ms interval, and encoder latency after capture is not
/// counted as part of the cap period.
fn fps_gate_accepts(last_t0: u64, current_t0: u64, fps: u16) -> bool {
    if fps == 0 || last_t0 == 0 || current_t0 <= last_t0 {
        return true;
    }
    let period_us = 1_000_000 / fps as u64;
    let threshold_us = period_us * 9 / 10;
    current_t0 - last_t0 >= threshold_us
}

impl Drop for VideoSession {
    fn drop(&mut self) {
        self.source.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::fps_gate_accepts;

    #[test]
    fn fps_gate_uses_capture_period_not_encoder_completion() {
        assert!(fps_gate_accepts(0, 1_000_000, 60));
        assert!(fps_gate_accepts(1_000_000, 1_016_667, 60));
        assert!(fps_gate_accepts(1_000_000, 1_016_000, 60));
        assert!(!fps_gate_accepts(1_000_000, 1_008_000, 60));
        assert!(fps_gate_accepts(1_000_000, 1_033_334, 60));
        // 30 fps cap skips every other 60 Hz capture.
        assert!(!fps_gate_accepts(1_000_000, 1_016_667, 30));
        assert!(fps_gate_accepts(1_000_000, 1_033_334, 30));
        // Uncapped always accepts.
        assert!(fps_gate_accepts(1_000_000, 1_000_001, 0));
    }
}

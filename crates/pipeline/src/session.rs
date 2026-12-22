//! Internal capture + encode producer used by [`MediaBackend`].
//!
//! This is not a transport adapter. It owns exactly one capture source and one
//! `FrameCodec`, and returns encoded access units to the backend thread.

use std::sync::Arc;
use std::time::{Duration, Instant};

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
    last_output: Option<Instant>,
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
            last_output: None,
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
            if self.stream.fps > 0 {
                let period = Duration::from_secs_f64(1.0 / self.stream.fps as f64);
                // Small tolerance so a 60 Hz source isn't halved by a 16.0 ms
                // capture interval when the client asks for 60 FPS.
                let threshold = period.mul_f64(0.90);
                if let Some(last) = self.last_output {
                    if last.elapsed() < threshold {
                        continue;
                    }
                }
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
            self.last_output = Some(Instant::now());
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

impl Drop for VideoSession {
    fn drop(&mut self) {
        self.source.stop();
    }
}

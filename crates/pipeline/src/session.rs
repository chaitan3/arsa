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

use crate::backend::EncodedVideo;
use crate::gpu::{Gpu, SharedStaging};
use crate::FrameCodec;

pub struct VideoSession {
    gpu: Arc<Gpu>,
    staging: SharedStaging,
    fc: FrameCodec,
    source: Running,
    rx: std::sync::mpsc::Receiver<CaptureEvent>,
    codec: Codec,
    geometry: Option<(u32, u32, u32, usize)>,
    screen: Arc<ScreenSize>,
    stop: Stop,
    out: Vec<u8>,
}

impl VideoSession {
    pub fn start(
        source: Box<dyn CaptureSource>,
        gpu: Arc<Gpu>,
        codec: Codec,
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
            geometry: None,
            screen,
            stop,
            out: Vec::new(),
        })
    }

    /// Produce the next encoded access unit. Returns `None` only when the
    /// source ends or the owning session is being stopped.
    pub fn next(&mut self) -> Result<Option<EncodedVideo>> {
        loop {
            if self.stop.stopped() {
                return Ok(None);
            }
            let (d, t0_unix_us) = match self.rx.recv_timeout(Duration::from_millis(20)) {
                Ok(CaptureEvent::Scanout(d, t0)) => (d, t0),
                Ok(CaptureEvent::Disabled) => continue,
                Ok(_) => continue,
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue,
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => return Ok(None),
            };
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
                )?;
                self.geometry = Some(key);
            }
            self.fc.set_scanout(&d)?;
            let (_, n, _) = self.fc.encode_scanout(0, &mut self.out)?;
            if n == 0 {
                continue;
            }
            self.screen.set(f.width, f.height);
            return Ok(Some(EncodedVideo {
                codec: self.codec.id(),
                data: self.out[..n].to_vec(),
                parameter_sets: self.fc.video_parameter_sets().unwrap_or_default(),
                keyframe: true,
                timestamp_us: if t0_unix_us == 0 {
                    rdma_display_proto::unix_now_us()
                } else {
                    t0_unix_us
                },
                width: f.width,
                height: f.height,
            }));
        }
    }
}

impl Drop for VideoSession {
    fn drop(&mut self) {
        self.source.stop();
    }
}

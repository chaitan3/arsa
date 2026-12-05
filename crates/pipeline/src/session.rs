//! Minimal shared video session: one capture source feeding one FrameCodec.

use std::sync::Arc;

use anyhow::{Context, Result};
use rdma_display_capture::{CaptureEvent, CaptureSource, DmabufScanout, FrameFormat};
use rdma_display_codec::Codec;
use rdma_display_lifecycle::Running;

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
}
impl VideoSession {
    pub fn start(source: Box<dyn CaptureSource>, gpu: Arc<Gpu>, codec: Codec) -> Result<Self> {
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
        })
    }

    pub fn next(&mut self, out: &mut [u8]) -> Result<Option<EncodedVideo>> {
        loop {
            let d = match self.rx.recv().context("capture source ended")? {
                CaptureEvent::Scanout(d, _) => d,
                CaptureEvent::Disabled => continue,
                _ => continue,
            };
            let f = &d.format;
            let key = (f.width, f.height, f.stride, f.frame_bytes() as usize);
            if self.geometry != Some(key) {
                if key.3 > out.len() {
                    anyhow::bail!("web/video frame {} exceeds output {}", key.3, out.len());
                }
                self.fc.configure(&self.gpu, &self.staging, self.codec, f.width, f.height, f.stride, key.3)?;
                self.geometry = Some(key);
            }
            self.fc.set_scanout(&d)?;
            let (_, n, _) = self.fc.encode_scanout(0, out)?;
            if n == 0 {
                continue;
            }
            return Ok(Some(EncodedVideo {
                codec: self.codec.id(),
                data: out[..n].to_vec(),
                parameter_sets: self.fc.video_parameter_sets().unwrap_or_default(),
                keyframe: true,
                timestamp_us: rdma_display_proto::unix_now_us(),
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

#[allow(dead_code)]
fn _keep(_: DmabufScanout, _: FrameFormat) {}

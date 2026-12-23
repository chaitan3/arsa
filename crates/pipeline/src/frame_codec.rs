use std::sync::Arc;
use anyhow::{ensure, Context, Result};
use rdma_display_vkcore::ash::vk;

use crate::gpu;

/// In-place frame coding for the RDMA staging slot. `raw` is a pass-through
/// (post the whole frame, no header). `lossless` runs the tile-delta encoder
/// on the GPU (Vulkan compute, `rdma-display-vkcodec`).
/// The encoder's reference is reset in `configure` (once per session, and on a
/// geometry change) so the first frame a new client receives is always full.
pub fn bgra_to_nv12(width: u32, height: u32, stride: usize, bgra: &[u8]) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    let y_len = w * h;
    let uv_len = y_len / 2;
    let mut out = vec![0u8; y_len + uv_len];
    for yy in 0..h {
        for xx in 0..w {
            let i = yy * stride + xx * 4;
            let b = bgra[i] as f32;
            let g = bgra[i + 1] as f32;
            let r = bgra[i + 2] as f32;
            let y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            out[yy * w + xx] = y.clamp(0.0, 255.0) as u8;
            if yy % 2 == 0 && xx % 2 == 0 {
                let u = (b - y) / 1.8556 + 128.0;
                let v = (r - y) / 1.5748 + 128.0;
                let uv = (yy / 2) * w + xx;
                out[y_len + uv] = u.clamp(0.0, 255.0) as u8;
                out[y_len + uv + 1] = v.clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

pub enum VideoEncoder {
    H264(rdma_display_vkvideo::H264Encoder),
    H265(rdma_display_vkvideo::H265Encoder),
    Av1(rdma_display_vkvideo::Av1Encoder),
}

pub struct FrameCodec {
    /// Vulkan lossless encoder; None for raw/video.
    pub vk: Option<rdma_display_vkcodec::Encoder>,
    /// Vulkan Video hardware encoder for h264/h265/av1 codecs.
    pub video: Option<VideoEncoder>,
    pub video_context: Option<std::sync::Arc<rdma_display_vkvideo::VideoContext>>,
    /// The Vulkan Video encoder has a working GPU scanout→NV12 converter.
    pub video_scanout: bool,
    /// shared Vulkan device + scanout import cache
    pub gpu: Option<Arc<gpu::Gpu>>,
    /// currently sampled scanout (owned by the cache)
    pub last_image: Option<Arc<gpu::CachedImage>>,
    pub frame_bytes: usize,
    pub geom: Option<rdma_display_codec::Geometry>,
    /// the next encode must be a full frame (new session / new geometry)
    pub first: bool,
    /// a scanout dmabuf is imported for texture-direct encode
    pub scanout: bool,
    /// set once the texture-direct import failed (avoid per-frame log spam)
    pub scanout_warned: bool,
    /// shared per-slot Vulkan staging buffers (raw/lossless direct output)
    pub staging: gpu::SharedStaging,
    /// optional dma-buf-registered coded buffers (lossless RDMA zero-copy)
    pub gpu_buffers: Vec<rdma_display_vkcore::ash::vk::Buffer>,
    pub gpu_len: usize,
}

impl FrameCodec {
    pub fn new() -> Self {
        Self {
            vk: None,
            video: None,
            video_context: None,
            video_scanout: false,
            gpu: None,
            last_image: None,
            frame_bytes: 0,
            geom: None,
            first: true,
            scanout: false,
            scanout_warned: false,
            staging: Arc::new(std::sync::Mutex::new(None)),
            gpu_buffers: Vec::new(),
            gpu_len: 0,
        }
    }

    /// Drop per-session encoder state so an idle server holds no codec
    /// buffers; the next session reconfigures.
    pub fn teardown(&mut self) {
        self.vk = None;
        self.video = None;
        self.video_context = None;
        self.video_scanout = false;
        self.gpu = None;
        self.last_image = None;
        self.geom = None;
        self.first = true;
        self.scanout = false;
        self.frame_bytes = 0;
    }

    pub fn video_parameter_sets(&self) -> Option<Vec<u8>> {
        match self.video.as_ref()? {
            VideoEncoder::H264(e) => Some(e.parameter_sets().to_vec()),
            VideoEncoder::H265(e) => Some(e.parameter_sets().to_vec()),
            VideoEncoder::Av1(e) => Some(e.parameter_sets().to_vec()),
        }
    }

    pub fn configure(
        &mut self,
        gpu: &Arc<gpu::Gpu>,
        staging: &gpu::SharedStaging,
        codec: rdma_display_codec::Codec,
        width: u32,
        height: u32,
        stride: u32,
        frame_bytes: usize,
        requested_fps: u32,
        bitrate_kbps: u32,
    ) -> Result<()> {
        self.staging = staging.clone();
        self.frame_bytes = frame_bytes;
        self.geom = None;
        self.vk = None;
        self.gpu = Some(gpu.clone());
        self.last_image = None;
        self.first = true;
        self.scanout = false;
        self.video = None;
        self.video_context = None;
        let configure_started = std::time::Instant::now();
        match codec {
            rdma_display_codec::Codec::Raw | rdma_display_codec::Codec::Lossy => {}
            rdma_display_codec::Codec::Lossless => {
                let geom = rdma_display_codec::Geometry::new(width, height, stride);
                self.geom = Some(geom);
                let started = std::time::Instant::now();
                self.vk = Some(
                    rdma_display_vkcodec::Encoder::with_core(gpu.core.clone(), geom)
                        .context("lossless Vulkan encoder (no CPU fallback)")?,
                );
                log::info!("[server] lossless encoder: GPU (Vulkan compute)");
                log::debug!(
                    "[server] lossless encoder configured in {} ms",
                    started.elapsed().as_millis()
                );
            }
            rdma_display_codec::Codec::H264
            | rdma_display_codec::Codec::H265
            | rdma_display_codec::Codec::Av1 => {
                let geom = rdma_display_codec::Geometry::new(width, height, stride);
                self.geom = Some(geom);
                let context_started = std::time::Instant::now();
                let ctx = rdma_display_vkvideo::VideoContext::from_core(gpu.core.clone())
                    .context("Vulkan Video shared device")?;
                let context_ms = context_started.elapsed().as_millis();
                let fps = if requested_fps == 0 { 60 } else { requested_fps };
                let max_packet = frame_bytes as u64;
                let encoder_started = std::time::Instant::now();
                self.video = Some(match codec {
                    rdma_display_codec::Codec::H264 => VideoEncoder::H264(
                        rdma_display_vkvideo::H264Encoder::new(
                            ctx.clone(),
                            rdma_display_vkvideo::H264Config::new(width, height, fps)
                                .with_max_packet_size(max_packet)
                                .with_bitrate_kbps(bitrate_kbps),
                        )?,
                    ),
                    rdma_display_codec::Codec::H265 => VideoEncoder::H265(
                        rdma_display_vkvideo::H265Encoder::new(
                            ctx.clone(),
                            rdma_display_vkvideo::H265Config::new(width, height, fps)
                                .with_max_packet_size(max_packet),
                        )?,
                    ),
                    rdma_display_codec::Codec::Av1 => VideoEncoder::Av1(
                        rdma_display_vkvideo::Av1Encoder::new(
                            ctx.clone(),
                            rdma_display_vkvideo::Av1Config::new(width, height, fps)
                                .with_max_packet_size(max_packet),
                        )?,
                    ),
                    _ => unreachable!(),
                });
                let encoder_ms = encoder_started.elapsed().as_millis();
                let converter_started = std::time::Instant::now();
                self.video_scanout = match self.video.as_mut().expect("video encoder") {
                    VideoEncoder::H264(e) => e.prepare_bgra_scanout(&gpu.core).is_ok(),
                    VideoEncoder::H265(e) => e.prepare_bgra_scanout(&gpu.core).is_ok(),
                    VideoEncoder::Av1(e) => e.prepare_bgra_scanout(&gpu.core).is_ok(),
                };
                let converter_ms = converter_started.elapsed().as_millis();
                if !self.video_scanout {
                    log::warn!(
                        "[server] {}: GPU scanout conversion unavailable; using materializer",
                        codec.name()
                    );
                }
                self.video_context = Some(ctx);
                log::info!(
                    "[server] {} hardware encoder: Vulkan Video all-intra ({}x{})",
                    codec.name(),
                    width,
                    height
                );
                log::debug!(
                    "[server] {} encoder setup: context {} ms, encoder {} ms, scanout converter {} ms (total {} ms)",
                    codec.name(),
                    context_ms,
                    encoder_ms,
                    converter_ms,
                    configure_started.elapsed().as_millis()
                );
            }
        }
        Ok(())
    }

    /// True when the active lossless encoder was built for a different
    /// geometry than `(width, height, stride)` and must be recreated (which
    /// resets its reference, so the next frame is full).
    pub fn geometry_stale(&self, width: u32, height: u32, stride: u32) -> bool {
        match self.geom {
            None => false,
            Some(g) => g.width != width || g.height != height || g.stride != stride,
        }
    }

    /// Encode `out[..frame_bytes]` in place; returns the number of bytes to
    /// post (coded length, or `frame_bytes` for raw). When `slot_idx` names a
    /// shared staging buffer the encoder writes the coded bytes straight into
    /// it (no CPU copy).
    pub fn encode_in_place(&mut self, slot_idx: usize, out: &mut [u8]) -> Result<usize> {
        if self.video.is_some() {
            return self.encode_video_in_place(out);
        }
        let Some(vk) = self.vk.as_mut() else {
            // raw has no codec; lossless always installs the Vulkan encoder
            return Ok(self.frame_bytes);
        };
        let staging = self.staging.lock().unwrap().clone();
        let target = staging.as_ref().and_then(|s| {
            s.buffer_for(slot_idx, out.as_ptr() as *mut u8)
                .map(|b| (b, s.len + 16))
        });
        let direct = target.is_some();
        if let Some((buf, cap)) = target {
            vk.set_output(buf, cap)?;
        }
        let n = vk.encode_host(&out[..self.frame_bytes])?;
        ensure!(
            n <= out.len(),
            "coded frame {n} exceeds staging slot {}",
            out.len()
        );
        if !direct {
            out[..n].copy_from_slice(&vk.coded()[..n]);
        }
        self.first = false;
        Ok(n)
    }

    pub fn encode_video_in_place(&mut self, out: &mut [u8]) -> Result<usize> {
        let w = self.geom.context("video geometry")?.width;
        let h = self.geom.context("video geometry")?.height;
        let stride = self.geom.context("video geometry")?.stride as usize;
        let nv12 = bgra_to_nv12(w, h, stride, &out[..self.frame_bytes]);
        let frame = rdma_display_vkvideo::Nv12Frame::new(w, h, nv12)?;
        let t = std::time::Instant::now();
        let encoded = match self.video.as_mut().context("video encoder")? {
            VideoEncoder::H264(e) => e.encode(&frame)?,
            VideoEncoder::H265(e) => e.encode(&frame)?,
            VideoEncoder::Av1(e) => e.encode(&frame)?,
        };
        let n = encoded.data.len();
        ensure!(
            n <= out.len(),
            "video packet {n} exceeds staging slot {}",
            out.len()
        );
        out[..n].copy_from_slice(&encoded.data);
        self.first = false;
        let _ = t.elapsed();
        Ok(n)
    }

    /// Encode the imported Vulkan Video scanout and return the coded packet
    /// directly, without copying it through a staging slice first. The shared
    /// encoded session uses this so the driver's packet `Vec` becomes
    /// `EncodedVideo.data` and only the final transport write copies it.
    pub fn encode_video_scanout_owned(
        &mut self,
    ) -> Result<(Vec<u8>, rdma_display_proto::MatTimes)> {
        let started = std::time::Instant::now();
        let gpu = self.gpu.clone().context("Vulkan Video scanout GPU")?;
        let img = self
            .last_image
            .as_ref()
            .context("no imported Vulkan Video scanout")?
            .clone();
        ensure!(
            matches!(
                img.format,
                vk::Format::B8G8R8A8_UNORM | vk::Format::R8G8B8A8_UNORM
            ),
            "unsupported Vulkan Video scanout format {:?}",
            img.format
        );
        let view = img.view();
        let encoded = match self.video.as_mut().context("video encoder")? {
            VideoEncoder::H264(e) => e.encode_bgra_scanout(&gpu.core, view)?,
            VideoEncoder::H265(e) => e.encode_bgra_scanout(&gpu.core, view)?,
            VideoEncoder::Av1(e) => e.encode_bgra_scanout(&gpu.core, view)?,
        };
        let encode_us = started.elapsed().as_micros() as u64;
        let kind = match self.video.as_ref().context("video encoder")? {
            VideoEncoder::H264(_) => rdma_display_proto::MatKind::H264,
            VideoEncoder::H265(_) => rdma_display_proto::MatKind::H265,
            VideoEncoder::Av1(_) => rdma_display_proto::MatKind::Av1,
        };
        self.first = false;
        Ok((
            encoded.data,
            rdma_display_proto::MatTimes::new(kind, [encode_us, 0, 0, 0, 0, 0]),
        ))
    }

    pub fn has_gpu(&self) -> bool {
        self.vk.is_some() || self.video.is_some()
    }

    /// Whether the texture-direct path is active for this frame.
    pub fn uses_scanout(&self) -> bool {
        self.scanout && (self.vk.is_some() || (self.video.is_some() && self.video_scanout))
    }

    /// Whether this session can take the GPU video scanout path.
    pub fn video_scanout_ready(&self) -> bool {
        self.video.is_some() && self.video_scanout
    }

    /// Only the lossless encoder can write its coded stream into a
    /// dma-buf-registered GPU slot; Vulkan Video output is copied to the host
    /// staging slot.
    pub fn uses_gpu_output(&self) -> bool {
        self.scanout && self.vk.is_some()
    }

    pub fn clear_scanout(&mut self) {
        self.scanout = false;
        self.last_image = None;
    }

    /// Import the scanout dmabuf into the shared Vulkan device so
    /// [`encode_scanout`](Self::encode_scanout) samples it directly.
    pub fn set_scanout(&mut self, d: &rdma_display_capture::DmabufScanout) -> Result<()> {
        let Some(gpu) = self.gpu.as_ref() else {
            anyhow::bail!("no Vulkan GPU");
        };
        if self.vk.is_none() && self.video.is_none() {
            anyhow::bail!("no Vulkan encoder");
        }
        let img = gpu.import(d)?;
        if !matches!(
            img.format,
            vk::Format::B8G8R8A8_UNORM | vk::Format::R8G8B8A8_UNORM
        ) {
            anyhow::bail!(
                "scanout fourcc {:#010x} is not 8-bit BGRA/RGBA; the Vulkan scanout path cannot import it",
                d.format.fourcc
            );
        }
        if self
            .last_image
            .as_ref()
            .is_some_and(|old| Arc::ptr_eq(old, &img))
        {
            return Ok(());
        }
        img.ensure_layout(rdma_display_vkcore::ash::vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)?;
        if let Some(vk) = self.vk.as_mut() {
            vk.set_scanout_image(img.view())?;
        }
        self.last_image = Some(img);
        if !self.scanout {
            log::debug!(
                "[server] Vulkan scanout imported (modifier={:#x})",
                d.format.modifier
            );
        }
        self.scanout = true;
        Ok(())
    }

    /// Vulkan texture-direct encode. `changed` follows the changed-tile
    /// count; a zero-tile delta is not sent.
    pub fn encode_scanout(
        &mut self,
        slot_idx: usize,
        out: &mut [u8],
    ) -> Result<(bool, usize, rdma_display_proto::MatTimes)> {
        if self.video.is_some() {
            let (data, mat) = self.encode_video_scanout_owned()?;
            let n = data.len();
            ensure!(
                n <= out.len(),
                "video packet {n} exceeds staging slot {}",
                out.len()
            );
            out[..n].copy_from_slice(&data);
            return Ok((true, n, mat));
        }
        let staging = self.staging.lock().unwrap().clone();
        let target = staging.as_ref().and_then(|s| {
            s.buffer_for(slot_idx, out.as_ptr() as *mut u8)
                .map(|b| (b, s.len + 16))
        });
        self.encode_scanout_target(target, Some(out))
    }

    /// Lossless encode straight into the dma-buf-registered GPU coded buffer
    /// for `slot_idx`. No host bytes are produced or copied.
    pub fn encode_scanout_gpu(
        &mut self,
        slot_idx: usize,
    ) -> Result<(bool, usize, rdma_display_proto::MatTimes)> {
        let buffer = *self
            .gpu_buffers
            .get(slot_idx)
            .context("no dma-buf lossless staging slot")?;
        self.encode_scanout_target(Some((buffer, self.gpu_len)), None)
    }

    pub fn encode_scanout_target(
        &mut self,
        target: Option<(rdma_display_vkcore::ash::vk::Buffer, usize)>,
        out: Option<&mut [u8]>,
    ) -> Result<(bool, usize, rdma_display_proto::MatTimes)> {
        let full = self.first;
        let Some(vk) = self.vk.as_mut() else {
            anyhow::bail!("no Vulkan encoder");
        };
        if let Some((buf, cap)) = target {
            vk.set_output(buf, cap)?;
        }
        let t = std::time::Instant::now();
        let n = vk.encode_scanout()?;
        let enc = t.elapsed();
        let count = vk.last_count();
        let changed = full || count > 0;
        if changed {
            self.first = false;
        }
        if let Some((_, cap)) = target {
            ensure!(n <= cap, "coded frame {n} exceeds output buffer {cap}");
        }
        if let Some(out) = out.as_deref() {
            ensure!(
                n <= out.len(),
                "coded frame {n} exceeds staging slot {}",
                out.len()
            );
        }
        let t = std::time::Instant::now();
        if target.is_none() {
            let out = out.context("lossless output buffer")?;
            out[..n].copy_from_slice(&vk.coded()[..n]);
        }
        let copy = t.elapsed();
        Ok((
            changed,
            n,
            rdma_display_proto::MatTimes::new(
                rdma_display_proto::MatKind::Lossless,
                [0, 0, enc.as_micros() as u64, 0, copy.as_micros() as u64, 0],
            ),
        ))
    }

    /// Install the per-slot dma-buf coded buffers for this session.
    pub fn set_gpu_staging(&mut self, buffers: &[rdma_display_vkcore::ash::vk::Buffer], len: usize) {
        self.gpu_buffers.clear();
        self.gpu_buffers.extend_from_slice(buffers);
        self.gpu_len = len;
    }

    pub fn clear_gpu_staging(&mut self) {
        self.gpu_buffers.clear();
        self.gpu_len = 0;
    }
}


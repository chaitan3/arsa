//! Headless Vulkan Video decode for `--output none` stats/dump.
//!
//! The window path decodes into GPU images in `vkpresent`; this module is only
//! the debug path, so it converts NV12 to BGRX on the CPU for the existing
//! checksum/PPM code. No framework decoder is used.

use anyhow::{Context, Result};
use rdma_display_codec::Codec;
use rdma_display_vkvideo::{
    Av1Config, Av1Decoder, H264Config, H264Decoder, H265Config, H265Decoder, Nv12Frame,
    VideoContext,
};

enum Decoder {
    H264(H264Decoder),
    H265(H265Decoder),
    Av1(Av1Decoder),
}

pub struct HeadlessVideo {
    dec: Decoder,
    bgra: Vec<u8>,
}

impl HeadlessVideo {
    pub fn new(codec: Codec, w: u32, h: u32) -> Result<Self> {
        let ctx = VideoContext::new().context("headless Vulkan Video")?;
        let cap = (w as u64) * (h as u64) * 4;
        let dec = match codec {
            Codec::H264 => Decoder::H264(H264Decoder::new(
                ctx,
                H264Config::new(w, h, 60).with_max_packet_size(cap),
            )?),
            Codec::H265 => Decoder::H265(H265Decoder::new(
                ctx,
                H265Config::new(w, h, 60).with_max_packet_size(cap),
            )?),
            Codec::Av1 => Decoder::Av1(Av1Decoder::new(
                ctx,
                Av1Config::new(w, h, 60).with_max_packet_size(cap),
            )?),
            _ => anyhow::bail!("not a Vulkan Video codec"),
        };
        Ok(Self {
            dec,
            bgra: vec![0; (w as usize) * (h as usize) * 4],
        })
    }

    pub fn decode(&mut self, coded: &[u8]) -> Result<&[u8]> {
        let frame = match &mut self.dec {
            Decoder::H264(d) => d.decode(coded)?,
            Decoder::H265(d) => d.decode(coded)?,
            Decoder::Av1(d) => d.decode(coded)?,
        };
        nv12_to_bgra(&frame, &mut self.bgra)?;
        Ok(&self.bgra)
    }
}

fn nv12_to_bgra(frame: &Nv12Frame, out: &mut [u8]) -> Result<()> {
    let w = frame.width() as usize;
    let h = frame.height() as usize;
    anyhow::ensure!(
        out.len() >= w * h * 4,
        "BGRX output too small for {w}x{h}"
    );
    let y = frame.y_plane();
    let uv = frame.uv_plane();
    let cw = w / 2;
    for j in 0..h {
        for i in 0..w {
            let yy = y[j * w + i] as f32;
            let (ci, cj) = (i / 2, j / 2);
            let u = uv[(cj * cw + ci) * 2] as f32 - 128.0;
            let v = uv[(cj * cw + ci) * 2 + 1] as f32 - 128.0;
            // BT.709 full-range, matching the window YUV shader.
            let r = (yy + 1.5748 * v).clamp(0.0, 255.0) as u8;
            let g = (yy - 0.1873 * u - 0.4681 * v).clamp(0.0, 255.0) as u8;
            let b = (yy + 1.8556 * u).clamp(0.0, 255.0) as u8;
            let o = (j * w + i) * 4;
            out[o] = b;
            out[o + 1] = g;
            out[o + 2] = r;
            out[o + 3] = 255;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires Vulkan Video hardware"]
    fn headless_h264_decode() {
        use rdma_display_vkvideo::{H264Config, H264Encoder, VideoContext};
        let ctx = match VideoContext::new() {
            Ok(c) if c.support().h264_roundtrip() => c,
            _ => return,
        };
        let (w, h) = (256u32, 256u32);
        let mut enc = H264Encoder::new(ctx, H264Config::new(w, h, 60)).expect("encoder");
        let mut data = vec![0u8; (w * h * 3 / 2) as usize];
        for (i, b) in data.iter_mut().enumerate() {
            *b = (i * 13 + 1) as u8;
        }
        let frame = Nv12Frame::new(w, h, data).expect("nv12");
        let packet = enc.encode(&frame).expect("encode");
        let mut dec = HeadlessVideo::new(Codec::H264, w, h).expect("decoder");
        let bgra = dec.decode(&packet.data).expect("decode");
        assert_eq!(bgra.len(), (w * h * 4) as usize);
    }

    #[test]
    fn nv12_to_bgra_black() {
        let mut data = vec![0u8; 12];
        data[8..].fill(128); // neutral chroma
        let f = Nv12Frame::new(4, 2, data).unwrap();
        let mut out = vec![0u8; 32];
        nv12_to_bgra(&f, &mut out).unwrap();
        assert!(out.chunks_exact(4).all(|p| p == [0, 0, 0, 255]));
    }
}

impl rdma_display_client_core::platform::VideoDecoder for HeadlessVideo {
    fn configure(
        &mut self,
        config: &rdma_display_client_core::platform::VideoConfig,
    ) -> Result<()> {
        *self = HeadlessVideo::new(config.codec, config.width, config.height)?;
        Ok(())
    }

    fn decode(&mut self, access_unit: &[u8], _timestamp_us: u64) -> Result<()> {
        HeadlessVideo::decode(self, access_unit)?;
        Ok(())
    }

    fn flush(&mut self) -> Result<()> {
        Ok(())
    }
}

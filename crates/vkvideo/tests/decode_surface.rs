//! Hardware decode-to-GPU-surface tests.
//!
//! These tests are display-free and skip when Vulkan Video H.264/H.265 is
//! unavailable. Set `RDMA_DISPLAY_REQUIRE_VIDEO=1` to turn a skip into a hard
//! failure.

use std::sync::Arc;

use rdma_display_vkcore::VkCore;
use rdma_display_vkvideo::{
    Av1Config, Av1Decoder, Av1Encoder, DecodedSurface, H264Config, H264Decoder, H264Encoder,
    H265Config, H265Decoder, H265Encoder, Nv12Frame, VideoContext,
};

fn frame(width: u32, height: u32, seed: u8) -> Nv12Frame {
    let w = width as usize;
    let h = height as usize;
    let mut data = vec![0u8; w * h * 3 / 2];
    for y in 0..h {
        for x in 0..w {
            data[y * w + x] = ((x as u8).wrapping_mul(3) ^ (y as u8) ^ seed) as u8;
        }
    }
    let uv = &mut data[w * h..];
    for y in 0..h / 2 {
        for x in 0..w / 2 {
            let i = (y * (w / 2) + x) * 2;
            uv[i] = ((x as u8).wrapping_mul(5) ^ seed).wrapping_add(32);
            uv[i + 1] = ((y as u8).wrapping_mul(7) ^ seed).wrapping_add(64);
        }
    }
    Nv12Frame::new(width, height, data).expect("valid NV12 test frame")
}

fn require_video() -> bool {
    std::env::var("RDMA_DISPLAY_REQUIRE_VIDEO")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
}

fn skip_or_fail(msg: impl std::fmt::Display) -> bool {
    if require_video() {
        panic!("{msg}");
    }
    eprintln!("SKIP: {msg}");
    false
}

fn assert_surface(surface: &DecodedSurface, width: u32, height: u32, frame: usize) {
    assert_ne!(
        surface.image(),
        ash::vk::Image::null(),
        "frame {frame}: null decoded image"
    );
    assert_ne!(
        surface.y_view(),
        ash::vk::ImageView::null(),
        "frame {frame}: null Y plane view"
    );
    assert_ne!(
        surface.uv_view(),
        ash::vk::ImageView::null(),
        "frame {frame}: null UV plane view"
    );
    assert_ne!(
        surface.y_view(),
        surface.uv_view(),
        "frame {frame}: Y and UV views must be distinct"
    );
    assert_eq!(surface.width(), width, "frame {frame}: surface width");
    assert_eq!(surface.height(), height, "frame {frame}: surface height");
}

#[test]
fn h264_decode_surface_alternates_output_slots() {
    let _ = env_logger::builder().is_test(true).try_init();

    let context = match VideoContext::new() {
        Ok(c) => c,
        Err(e) => {
            assert!(!skip_or_fail(format!(
                "no headless Vulkan video device: {e:#}"
            )));
            return;
        }
    };
    if !context.support().h264_roundtrip() {
        assert!(!skip_or_fail("device lacks H.264 encode+decode"));
        return;
    }

    let config = H264Config::new(256, 256, 30).with_qp(26);
    let mut encoder = H264Encoder::new(context.clone(), config).expect("create H.264 encoder");
    let mut decoder = H264Decoder::new(Arc::clone(&context), config).expect("create H.264 decoder");

    // Three GPU surfaces: slot 0 (UNDEFINED), slot 1 (UNDEFINED), then slot 0
    // again with a prior SHADER_READ_ONLY_OPTIMAL layout.
    for i in 0..3u8 {
        let input = frame(config.width, config.height, 0x20 + i);
        let packet = encoder.encode(&input).expect("hardware encode");
        let surface = decoder
            .decode_surface(&packet.data)
            .expect("hardware decode_surface");
        assert_surface(&surface, config.width, config.height, i as usize);
        eprintln!(
            "frame {i}: decode_surface image={:?} y={:?} uv={:?}",
            surface.image(),
            surface.y_view(),
            surface.uv_view()
        );
    }

    // The CPU readback path must still work after a surface decode, which also
    // exercises a decode from a SHADER_READ_ONLY_OPTIMAL output slot.
    let input = frame(config.width, config.height, 0x42);
    let packet = encoder.encode(&input).expect("hardware encode");
    let decoded = decoder.decode(&packet.data).expect("hardware decode");
    let psnr = input.psnr(&decoded);
    eprintln!("post-surface CPU decode PSNR {psnr:.2} dB");
    assert!(psnr > 25.0, "post-surface CPU decode PSNR {psnr:.2}");
}

#[test]
fn h265_decode_surface_alternates_output_slots() {
    let _ = env_logger::builder().is_test(true).try_init();

    let context = match VideoContext::new() {
        Ok(c) => c,
        Err(e) => {
            assert!(!skip_or_fail(format!(
                "no headless Vulkan video device: {e:#}"
            )));
            return;
        }
    };
    if !context.support().h265_roundtrip() {
        assert!(!skip_or_fail("device lacks H.265 encode+decode"));
        return;
    }

    let config = H265Config::new(256, 256, 30).with_qp(26);
    let mut encoder = H265Encoder::new(context.clone(), config).expect("create H.265 encoder");
    let mut decoder = H265Decoder::new(Arc::clone(&context), config).expect("create H.265 decoder");

    // First make slot 0 TRANSFER_SRC_OPTIMAL through the CPU path, then exercise
    // both slots with decode_surface (slot 1 UNDEFINED, slot 0 TRANSFER_SRC).
    let first = frame(config.width, config.height, 0x11);
    let packet = encoder.encode(&first).expect("hardware encode");
    let decoded = decoder.decode(&packet.data).expect("hardware decode");
    assert!(first.psnr(&decoded) > 25.0, "initial CPU decode PSNR");

    for i in 0..2u8 {
        let input = frame(config.width, config.height, 0x30 + i);
        let packet = encoder.encode(&input).expect("hardware encode");
        let surface = decoder
            .decode_surface(&packet.data)
            .expect("hardware decode_surface");
        assert_surface(&surface, config.width, config.height, i as usize);
        eprintln!(
            "frame {i}: decode_surface image={:?} y={:?} uv={:?}",
            surface.image(),
            surface.y_view(),
            surface.uv_view()
        );
    }
}

#[test]
fn h264_decode_surface_on_shared_core() {
    let _ = env_logger::builder().is_test(true).try_init();

    let core = match VkCore::new_with_video() {
        Ok(core) => Arc::new(core),
        Err(e) => {
            assert!(!skip_or_fail(format!(
                "no VkCore video device: {e:#}"
            )));
            return;
        }
    };
    let context = match VideoContext::from_core(Arc::clone(&core)) {
        Ok(context) => context,
        Err(e) => {
            assert!(!skip_or_fail(format!(
                "VideoContext::from_core failed: {e:#}"
            )));
            return;
        }
    };
    if !context.support().h264_roundtrip() {
        assert!(!skip_or_fail("shared device lacks H.264 encode+decode"));
        return;
    }

    let config = H264Config::new(256, 256, 30).with_qp(26);
    let mut encoder = H264Encoder::new(context.clone(), config).expect("shared H.264 encoder");
    let mut decoder =
        H264Decoder::new(Arc::clone(&context), config).expect("shared H.264 decoder");

    // The output images must be created concurrently on the video and shared
    // graphics families so the presenter can sample them.
    for i in 0..2u8 {
        let input = frame(config.width, config.height, 0x70 + i);
        let packet = encoder.encode(&input).expect("shared hardware encode");
        let surface = decoder
            .decode_surface(&packet.data)
            .expect("shared hardware decode_surface");
        assert_surface(&surface, config.width, config.height, i as usize);
    }
}

#[test]
fn av1_decode_surface_alternates_output_slots() {
    let _ = env_logger::builder().is_test(true).try_init();

    let context = match VideoContext::new() {
        Ok(c) => c,
        Err(e) => {
            assert!(!skip_or_fail(format!(
                "no headless Vulkan video device: {e:#}"
            )));
            return;
        }
    };
    if !context.support().av1_roundtrip() {
        assert!(!skip_or_fail("device lacks AV1 encode+decode"));
        return;
    }

    let config = Av1Config::new(256, 256, 30).with_qindex(100);
    let mut encoder = Av1Encoder::new(context.clone(), config).expect("create AV1 encoder");
    let mut decoder = Av1Decoder::new(Arc::clone(&context), config).expect("create AV1 decoder");

    for i in 0..2u8 {
        let input = frame(config.width, config.height, 0x50 + i);
        let packet = encoder.encode(&input).expect("hardware encode");
        let surface = decoder
            .decode_surface(&packet.data)
            .expect("hardware decode_surface");
        assert_surface(&surface, config.width, config.height, i as usize);
        eprintln!(
            "frame {i}: decode_surface image={:?} y={:?} uv={:?}",
            surface.image(),
            surface.y_view(),
            surface.uv_view()
        );
    }
}

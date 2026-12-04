//! Shared-device Vulkan Video path: create the codec context on `VkCore`.
//!
//! The test is display-free. It skips when the machine has no `VkCore`
//! device with both interop extensions and a usable Vulkan Video queue.

use std::sync::Arc;

use rdma_display_vkcore::VkCore;
use rdma_display_vkvideo::{
    Av1Config, Av1Decoder, Av1Encoder, H264Config, H264Decoder, H264Encoder, H265Config,
    H265Decoder, H265Encoder, Nv12Frame, VideoContext,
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

fn assert_roundtrip(input: &Nv12Frame, decoded: &Nv12Frame, codec: &str) {
    assert_eq!(decoded.width(), input.width());
    assert_eq!(decoded.height(), input.height());
    let psnr = input.psnr(decoded);
    eprintln!("{codec} shared-core roundtrip PSNR {psnr:.2} dB");
    assert!(psnr > 25.0, "{codec} shared-core PSNR {psnr:.2} dB");
}

#[test]
fn video_context_from_shared_core_roundtrip() {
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
    let expected = core
        .video_info
        .as_ref()
        .expect("new_with_video records video info")
        .caps;

    let context = match VideoContext::from_core(Arc::clone(&core)) {
        Ok(context) => context,
        Err(e) => {
            assert!(!skip_or_fail(format!(
                "VideoContext::from_core failed: {e:#}"
            )));
            return;
        }
    };
    let support = context.support().clone();
    eprintln!("shared-core support: {support:?}");
    assert_eq!(support.h264_decode, expected.h264_decode);
    assert_eq!(support.h264_encode, expected.h264_encode);
    assert_eq!(support.h265_decode, expected.h265_decode);
    assert_eq!(support.h265_encode, expected.h265_encode);
    assert_eq!(support.av1_decode, expected.av1_decode);
    assert_eq!(support.av1_encode, expected.av1_encode);

    // Dropping the codec context must leave the shared VkCore device usable.
    drop(context);
    let context = match VideoContext::from_core(Arc::clone(&core)) {
        Ok(context) => context,
        Err(e) => {
            assert!(!skip_or_fail(format!(
                "recreate VideoContext::from_core failed: {e:#}"
            )));
            return;
        }
    };

    if support.h264_roundtrip() {
        let config = H264Config::new(256, 256, 30).with_qp(26);
        let mut encoder =
            H264Encoder::new(Arc::clone(&context), config).expect("shared H.264 encoder");
        let mut decoder =
            H264Decoder::new(Arc::clone(&context), config).expect("shared H.264 decoder");
        let input = frame(config.width, config.height, 0x5a);
        let packet = encoder.encode(&input).expect("shared H.264 encode");
        let decoded = decoder.decode(&packet.data).expect("shared H.264 decode");
        assert_roundtrip(&input, &decoded, "H.264");
    } else if support.h265_roundtrip() {
        let config = H265Config::new(256, 256, 30).with_qp(26);
        let mut encoder =
            H265Encoder::new(Arc::clone(&context), config).expect("shared H.265 encoder");
        let mut decoder =
            H265Decoder::new(Arc::clone(&context), config).expect("shared H.265 decoder");
        let input = frame(config.width, config.height, 0x5a);
        let packet = encoder.encode(&input).expect("shared H.265 encode");
        let decoded = decoder.decode(&packet.data).expect("shared H.265 decode");
        assert_roundtrip(&input, &decoded, "H.265");
    } else if support.av1_roundtrip() {
        let config = Av1Config::new(256, 256, 30).with_qindex(100);
        let mut encoder =
            Av1Encoder::new(Arc::clone(&context), config).expect("shared AV1 encoder");
        let mut decoder =
            Av1Decoder::new(Arc::clone(&context), config).expect("shared AV1 decoder");
        let input = frame(config.width, config.height, 0x5a);
        let packet = encoder.encode(&input).expect("shared AV1 encode");
        let decoded = decoder.decode(&packet.data).expect("shared AV1 decode");
        assert_roundtrip(&input, &decoded, "AV1");
    } else {
        assert!(!skip_or_fail(
            "shared device has no H.264/H.265/AV1 encode+decode pair"
        ));
    }

    drop(context);
    drop(core);
}

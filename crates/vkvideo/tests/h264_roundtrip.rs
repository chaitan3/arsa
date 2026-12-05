//! Hardware H.264 all-intra encode -> decode round trip.
//!
//! These tests are display-free. On a machine without Vulkan Video H.264 they
//! skip by default; set `RDMA_DISPLAY_REQUIRE_VIDEO=1` to make an unsupported
//! device a hard failure (useful in CI).

use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;

use rdma_display_vkvideo::{H264Config, H264Decoder, H264Encoder, Nv12Frame, VideoContext};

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

fn output_dir() -> PathBuf {
    let target = std::env::var_os("CARGO_TARGET_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target"));
    target.join("vkvideo-h264-roundtrip")
}

#[test]
fn h264_all_intra_hardware_roundtrip() {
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
    let support = context.support().clone();
    eprintln!("Vulkan video support: {support:?}");
    if !support.h264_roundtrip() {
        assert!(!skip_or_fail("device lacks H.264 encode+decode"));
        return;
    }

    let config = H264Config::new(256, 256, 30).with_qp(26);
    let mut encoder = H264Encoder::new(context.clone(), config).expect("create H.264 encoder");
    let mut decoder = H264Decoder::new(Arc::clone(&context), config).expect("create H.264 decoder");
    assert!(!encoder.parameter_sets().is_empty());

    let dir = output_dir();
    std::fs::create_dir_all(&dir).expect("create test output dir");
    let stream_path = dir.join("roundtrip.h264");
    let mut stream = encoder.parameter_sets().to_vec();

    let seeds = [0x35u8, 0x91, 0x44, 0xc7];
    let mut inputs = Vec::with_capacity(seeds.len());
    for (i, seed) in seeds.into_iter().enumerate() {
        let input = frame(config.width, config.height, seed);
        inputs.push(input.clone());
        let packet = encoder.encode(&input).expect("hardware encode");
        assert!(packet.is_keyframe, "frame {i} is not an IDR");
        assert!(!packet.data.is_empty(), "frame {i} produced no bitstream");
        assert_eq!(packet.pts, i as u64);
        eprintln!(
            "frame {i}: encoded {} bytes, header {} bytes",
            packet.data.len(),
            encoder.parameter_sets().len()
        );
        stream.extend_from_slice(&packet.data);

        let decoded = decoder.decode(&packet.data).expect("hardware decode");
        assert_eq!(decoded.width(), input.width());
        assert_eq!(decoded.height(), input.height());
        let psnr = input.psnr(&decoded);
        let mad = input.mean_abs_diff(&decoded);
        eprintln!("frame {i}: roundtrip PSNR {psnr:.2} dB, MAD {mad:.2}");
        assert!(
            psnr > 25.0,
            "frame {i}: decoded output too different from input (PSNR {psnr:.2} dB)"
        );

        // A black or constant output would be a false positive for a broken
        // decoder. The test pattern has a spread of luma values.
        let y = decoded.y_plane();
        let min = *y.iter().min().unwrap();
        let max = *y.iter().max().unwrap();
        assert!(
            max.saturating_sub(min) > 16,
            "frame {i}: decoded luma is suspiciously flat ({min}..={max})"
        );
    }

    std::fs::write(&stream_path, &stream).expect("write H.264 elementary stream");
    eprintln!("wrote {}", stream_path.display());

    validate_with_ffmpeg(&stream_path, config.width, config.height, &inputs);
}

fn validate_with_ffmpeg(stream: &PathBuf, width: u32, height: u32, inputs: &[Nv12Frame]) {
    let raw = stream.with_extension("nv12");
    let status = match Command::new("ffmpeg")
        .args(["-v", "error", "-y", "-f", "h264", "-i"])
        .arg(stream)
        .args(["-f", "rawvideo", "-pix_fmt", "nv12"])
        .arg(&raw)
        .status()
    {
        Ok(s) => s,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            eprintln!("ffmpeg not found; skipping optional elementary-stream validation");
            return;
        }
        Err(e) => panic!("running ffmpeg: {e}"),
    };
    assert!(
        status.success(),
        "ffmpeg rejected the encoded H.264 elementary stream"
    );
    let meta = std::fs::metadata(&raw).expect("ffmpeg raw output");
    let frame_bytes = (width as u64) * (height as u64) * 3 / 2;
    let expected = frame_bytes * inputs.len() as u64;
    assert_eq!(
        meta.len(),
        expected,
        "ffmpeg decoded {n} bytes, expected {expected}",
        n = meta.len()
    );
    let raw = std::fs::read(&raw).expect("read ffmpeg raw output");
    for (i, input) in inputs.iter().enumerate() {
        let start = i * frame_bytes as usize;
        let decoded = Nv12Frame::from_slice(
            width,
            height,
            &raw[start..start + frame_bytes as usize],
        )
        .expect("ffmpeg NV12 frame");
        let psnr = input.psnr(&decoded);
        let mad = input.mean_abs_diff(&decoded);
        eprintln!("ffmpeg frame {i}: PSNR {psnr:.2} dB, MAD {mad:.2}");
        assert!(
            psnr > 20.0,
            "ffmpeg frame {i}: decoded output too different (PSNR {psnr:.2} dB)"
        );
        // Independent decoder must preserve chroma; a neutral/chroma-less
        // output can still have a reasonable luma PSNR.
        let src_uv = input.uv_plane();
        let dec_uv = decoded.uv_plane();
        let uv_mad = src_uv
            .iter()
            .zip(dec_uv.iter())
            .map(|(&a, &b)| (a as i32 - b as i32).unsigned_abs() as u64)
            .sum::<u64>() as f64
            / src_uv.len() as f64;
        assert!(uv_mad < 24.0, "ffmpeg frame {i}: chroma MAD {uv_mad:.2}");
    }
    eprintln!("ffmpeg decoded {} frames ({} bytes)", inputs.len(), meta.len());
}

#[test]
fn h264_4k_all_intra_roundtrip() {
    let _ = env_logger::builder().is_test(true).try_init();
    let context = match VideoContext::new() {
        Ok(c) if c.support().h264_roundtrip() => c,
        _ => {
            eprintln!("SKIP: H.264 Vulkan Video unavailable");
            return;
        }
    };
    let (w, h) = (3840, 2160);
    let config = H264Config::new(w, h, 60).with_qp(28);
    let mut encoder = H264Encoder::new(context.clone(), config).expect("4K encoder");
    let mut decoder = H264Decoder::new(Arc::clone(&context), config).expect("4K decoder");
    let input = frame(w, h, 0x42);
    let packet = encoder.encode(&input).expect("4K encode");
    eprintln!("4K H.264 packet {} bytes", packet.data.len());
    let decoded = decoder.decode(&packet.data).expect("4K decode");
    let psnr = input.psnr(&decoded);
    assert!(psnr > 18.0, "4K H.264 PSNR {psnr:.2}");
}

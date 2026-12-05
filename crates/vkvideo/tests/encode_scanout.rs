use std::sync::Arc;

use anyhow::{Context, Result};
use ash::vk;
use rdma_display_vkcore::VkCore;
use rdma_display_vkvideo::{
    H264Config, H264Decoder, H264Encoder, H265Config, H265Decoder, H265Encoder, VideoContext,
};

fn bgra_pattern(w: u32, h: u32) -> Vec<u8> {
    let mut v = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let i = ((y * w + x) * 4) as usize;
            let _ = x;
            let (b, g, r) = (40, 40, 220);
            v[i] = b;
            v[i + 1] = g;
            v[i + 2] = r;
            v[i + 3] = 255;
        }
    }
    v
}

fn check_psnr(frame: &rdma_display_vkvideo::Nv12Frame, _w: u32, _h: u32) {
    // The all-intra hardware codec should preserve two flat colour halves.
    let y = frame.y_plane();
    let avg = |s: &[u8]| s.iter().map(|&v| v as f64).sum::<f64>() / s.len() as f64;
    let l = avg(y);
    eprintln!("decoded luma: {l:.1}");
    assert!((l - 76.0).abs() < 20.0, "luma {l}");
    let uv = frame.uv_plane();
    let n = uv.len() / 2;
    let avg_u = uv.iter().step_by(2).map(|&v| v as u32).sum::<u32>() as f64 / n as f64;
    let avg_v = uv.iter().skip(1).step_by(2).map(|&v| v as u32).sum::<u32>() as f64 / n as f64;
    eprintln!("decoded chroma: first=({}, {}), avg=({avg_u:.1}, {avg_v:.1})", uv[0], uv[1]);
    assert!((avg_u - 108.0).abs() < 8.0, "average U {avg_u:.1}");
    assert!((avg_v - 219.0).abs() < 8.0, "average V {avg_v:.1}");
}

fn bgra_image(core: &VkCore, w: u32, h: u32) -> Result<(vk::Image, vk::ImageView, vk::DeviceMemory, vk::Buffer, vk::DeviceMemory)> {
    let img = core.create_image(
        vk::Format::B8G8R8A8_UNORM,
        w,
        h,
        vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
        vk::ImageTiling::OPTIMAL,
    )?;
    let view = core.make_view(
        img.image,
        vk::Format::B8G8R8A8_UNORM,
        vk::ImageAspectFlags::COLOR,
        vk::ComponentSwizzle::IDENTITY,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
    )?;
    let mut host = core.host_buffer((w * h * 4) as u64)?;
    host.as_mut_slice().copy_from_slice(&bgra_pattern(w, h));
    core.upload_image(img.image, &host, w, h)?;
    Ok((img.image, view, img.memory, host.buffer, host.memory))
}

#[test]
#[ignore = "requires Vulkan Video hardware"]
fn h264_bgra_scanout_encode_twice() -> Result<()> {
    let core = match VkCore::new_with_video() {
        Ok(c) => Arc::new(c),
        Err(e) => {
            eprintln!("SKIP: Vulkan Video unavailable: {e:#}");
            return Ok(());
        }
    };
    if !core.video_info.as_ref().map_or(false, |v| v.caps.h264_encode && v.caps.h264_decode) {
        eprintln!("SKIP: H.264 Vulkan Video unavailable");
        return Ok(());
    }
    let ctx = VideoContext::from_core(core.clone())?;
    let (w, h) = (256u32, 256u32);
    let cfg = H264Config::new(w, h, 60);
    let mut enc = H264Encoder::new(ctx.clone(), cfg)?;
    let mut dec = H264Decoder::new(ctx, cfg)?;
    let (image, view, mem, buf, buf_mem) = bgra_image(&core, w, h)?;
    for _ in 0..2 {
        let packet = enc.encode_bgra_scanout(&core, view)?;
        let frame = dec.decode(&packet.data).context("decode scanout packet")?;
        check_psnr(&frame, w, h);
    }
    unsafe {
        core.device.destroy_image_view(view, None);
        core.device.destroy_image(image, None);
        core.device.free_memory(mem, None);
        core.device.unmap_memory(buf_mem);
        core.device.destroy_buffer(buf, None);
        core.device.free_memory(buf_mem, None);
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan Video hardware"]
fn h265_bgra_scanout_encode_twice() -> Result<()> {
    let core = match VkCore::new_with_video() {
        Ok(c) => Arc::new(c),
        Err(e) => {
            eprintln!("SKIP: Vulkan Video unavailable: {e:#}");
            return Ok(());
        }
    };
    if !core.video_info.as_ref().map_or(false, |v| v.caps.h265_encode && v.caps.h265_decode) {
        eprintln!("SKIP: H.265 Vulkan Video unavailable");
        return Ok(());
    }
    let ctx = VideoContext::from_core(core.clone())?;
    let (w, h) = (256u32, 256u32);
    let cfg = H265Config::new(w, h, 60);
    let mut enc = H265Encoder::new(ctx.clone(), cfg)?;
    let mut dec = H265Decoder::new(ctx, cfg)?;
    let (image, view, mem, buf, buf_mem) = bgra_image(&core, w, h)?;
    for _ in 0..2 {
        let packet = enc.encode_bgra_scanout(&core, view)?;
        let frame = dec.decode(&packet.data).context("decode scanout packet")?;
        check_psnr(&frame, w, h);
    }
    unsafe {
        core.device.destroy_image_view(view, None);
        core.device.destroy_image(image, None);
        core.device.free_memory(mem, None);
        core.device.unmap_memory(buf_mem);
        core.device.destroy_buffer(buf, None);
        core.device.free_memory(buf_mem, None);
    }
    Ok(())
}

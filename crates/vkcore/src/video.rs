//! Vulkan Video capability discovery.
//!
//! This module only reports what the physical device exposes. Device creation
//! with video queues and the encode/decode sessions live in the video codec
//! layer so a server/client that does not use Vulkan Video never opts into the
//! extensions.

use anyhow::Result;
use ash::vk;

use crate::VkCore;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VideoCaps {
    pub video_queue: bool,
    pub decode_queue: bool,
    pub encode_queue: bool,
    pub h264_decode: bool,
    pub h265_decode: bool,
    pub av1_decode: bool,
    pub h264_encode: bool,
    pub h265_encode: bool,
    pub av1_encode: bool,
}

impl VideoCaps {
    pub fn has_decode(self, codec: VideoCodec) -> bool {
        match codec {
            VideoCodec::H264 => self.h264_decode,
            VideoCodec::H265 => self.h265_decode,
            VideoCodec::Av1 => self.av1_decode,
        }
    }

    pub fn has_encode(self, codec: VideoCodec) -> bool {
        match codec {
            VideoCodec::H264 => self.h264_encode,
            VideoCodec::H265 => self.h265_encode,
            VideoCodec::Av1 => self.av1_encode,
        }
    }

    pub fn decode_codecs(self) -> Vec<VideoCodec> {
        [VideoCodec::H264, VideoCodec::H265, VideoCodec::Av1]
            .into_iter()
            .filter(|c| self.has_decode(*c))
            .collect()
    }

    pub fn encode_codecs(self) -> Vec<VideoCodec> {
        [VideoCodec::H264, VideoCodec::H265, VideoCodec::Av1]
            .into_iter()
            .filter(|c| self.has_encode(*c))
            .collect()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VideoCodec {
    H264,
    H265,
    Av1,
}

impl VideoCodec {
    pub fn name(self) -> &'static str {
        match self {
            VideoCodec::H264 => "h264",
            VideoCodec::H265 => "h265",
            VideoCodec::Av1 => "av1",
        }
    }
}

fn has_ext(props: &[vk::ExtensionProperties], name: &str) -> bool {
    props.iter().any(|p| {
        // SAFETY: Vulkan returns a NUL-terminated extension name.
        let n = unsafe { std::ffi::CStr::from_ptr(p.extension_name.as_ptr()) };
        n.to_bytes() == name.as_bytes()
    })
}

/// Probe the physical device's Vulkan Video extensions and queue families.
pub fn probe(core: &VkCore) -> Result<VideoCaps> {
    let props = unsafe {
        core.instance
            .enumerate_device_extension_properties(core.physical_device)?
    };
    let has = |name: &str| has_ext(&props, name);
    let video_queue = has("VK_KHR_video_queue");
    let decode_queue = video_queue && has("VK_KHR_video_decode_queue");
    let encode_queue = video_queue && has("VK_KHR_video_encode_queue");

    // Queue-family video codec operations are the authoritative per-device
    // signal. Some drivers expose the extension but not a usable queue.
    let qfams = unsafe {
        core.instance
            .get_physical_device_queue_family_properties(core.physical_device)
    };
    let has_video_q = qfams.iter().any(|q| {
        q.queue_flags.intersects(
            vk::QueueFlags::VIDEO_DECODE_KHR | vk::QueueFlags::VIDEO_ENCODE_KHR,
        )
    });
    if !has_video_q {
        return Ok(VideoCaps::default());
    }

    Ok(VideoCaps {
        video_queue,
        decode_queue,
        encode_queue,
        h264_decode: decode_queue && has("VK_KHR_video_decode_h264"),
        h265_decode: decode_queue && has("VK_KHR_video_decode_h265"),
        av1_decode: decode_queue && has("VK_KHR_video_decode_av1"),
        h264_encode: encode_queue && has("VK_KHR_video_encode_h264"),
        h265_encode: encode_queue && has("VK_KHR_video_encode_h265"),
        // AV1 encode is not in the current Ash headers; probe the driver
        // string here and let the codec layer use the newer bindings.
        av1_encode: encode_queue && has("VK_KHR_video_encode_av1"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn probe_reports_video_capabilities() {
        let core = VkCore::new().expect("vulkan core");
        let caps = probe(&core).expect("probe");
        eprintln!("video caps: {caps:?}");
        eprintln!("decode: {:?}", caps.decode_codecs());
        eprintln!("encode: {:?}", caps.encode_codecs());
    }
}

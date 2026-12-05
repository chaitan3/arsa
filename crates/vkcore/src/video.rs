//! Vulkan Video capability discovery.
//!
//! This module reports what the physical device exposes and, when the video
//! path is requested, selects the queue families and extensions used by
//! [`crate::VkCore::new_with_video`]. The codec sessions still live in the
//! video codec layer so a server/client that does not use Vulkan Video never
//! opts into the extensions.

use std::ffi::c_void;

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

/// The video queue families and codec support enabled on a [`VkCore`] device.
///
/// A shared `VideoContext` uses this instead of probing and creating a second
/// `VkDevice`. `None` on the corresponding family means that direction was not
/// available (or not requested) and the codec layer must report an explicit
/// error for it.
#[derive(Clone, Copy, Debug, Default)]
pub struct VideoDeviceInfo {
    pub decode_family: Option<u32>,
    pub encode_family: Option<u32>,
    pub caps: VideoCaps,
}

/// `VkPhysicalDeviceVideoMaintenance2FeaturesKHR`, not present in ash 0.38.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PhysicalDeviceVideoMaintenance2FeaturesKHR {
    pub s_type: i32,
    pub p_next: *mut std::ffi::c_void,
    pub video_maintenance2: vk::Bool32,
}

impl Default for PhysicalDeviceVideoMaintenance2FeaturesKHR {
    fn default() -> Self {
        Self {
            s_type: 1_000_586_000,
            p_next: std::ptr::null_mut(),
            video_maintenance2: vk::FALSE,
        }
    }
}

/// `VkPhysicalDeviceVideoEncodeAV1FeaturesKHR`, added after the Vulkan-Headers
/// snapshot bundled with ash 0.38.
///
/// The structure type is kept as a raw `i32`, matching the private AV1
/// bindings in `rdma-display-vkvideo`, so the two crates agree on the ABI.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PhysicalDeviceVideoEncodeAV1FeaturesKHR {
    pub s_type: i32,
    pub p_next: *mut c_void,
    pub video_encode_av1: vk::Bool32,
}

impl Default for PhysicalDeviceVideoEncodeAV1FeaturesKHR {
    fn default() -> Self {
        Self {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_ENCODE_AV1_FEATURES_KHR,
            p_next: std::ptr::null_mut(),
            video_encode_av1: vk::FALSE,
        }
    }
}

pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_ENCODE_AV1_FEATURES_KHR: i32 = 1_000_513_004;
pub const VK_VIDEO_CODEC_OPERATION_ENCODE_AV1_BIT_KHR: u32 = 0x0004_0000;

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

#[derive(Clone, Copy, Debug)]
struct QueueFamilyVideo {
    flags: vk::QueueFlags,
    video_ops: vk::VideoCodecOperationFlagsKHR,
}

fn video_queue_families(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
) -> Result<Vec<QueueFamilyVideo>> {
    unsafe {
        let count = instance.get_physical_device_queue_family_properties2_len(physical_device);
        if count == 0 {
            return Ok(Vec::new());
        }
        let mut props = vec![vk::QueueFamilyProperties2::default(); count];
        let mut video = vec![vk::QueueFamilyVideoPropertiesKHR::default(); count];
        for (p, v) in props.iter_mut().zip(video.iter_mut()) {
            p.p_next = v as *mut _ as *mut c_void;
        }
        instance.get_physical_device_queue_family_properties2(physical_device, &mut props);
        Ok(props
            .iter()
            .zip(video.iter())
            .map(|(p, v)| QueueFamilyVideo {
                flags: p.queue_family_properties.queue_flags,
                video_ops: v.video_codec_operations,
            })
            .collect())
    }
}

fn has_av1_encode_feature(instance: &ash::Instance, physical_device: vk::PhysicalDevice) -> bool {
    unsafe {
        let mut av1 = PhysicalDeviceVideoEncodeAV1FeaturesKHR::default();
        let mut features = vk::PhysicalDeviceFeatures2::default();
        features.p_next = &mut av1 as *mut _ as *mut c_void;
        instance.get_physical_device_features2(physical_device, &mut features);
        av1.video_encode_av1 != vk::FALSE
    }
}

/// Pick the video decode/encode queue families on `physical_device`.
///
/// The selection mirrors the codec layer: prefer a queue family that can run
/// the most codec extensions we actually found, and require transfer support
/// because the codec paths use staging buffer copies on the same queue.
pub(crate) fn select_device(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
) -> Result<Option<VideoDeviceInfo>> {
    select_device_with_transfer(instance, physical_device, true)
}

/// Client variant: a video decode queue does not need `TRANSFER` because the
/// window path decodes directly into a sampleable surface (`decode_surface`).
/// The server encoder still requires transfer-capable video queues.
pub(crate) fn select_device_client(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
) -> Result<Option<VideoDeviceInfo>> {
    select_device_with_transfer(instance, physical_device, false)
}

fn select_device_with_transfer(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    require_transfer: bool,
) -> Result<Option<VideoDeviceInfo>> {
    unsafe {
        let exts = instance.enumerate_device_extension_properties(physical_device)?;
        let has = |name: &str| has_ext(&exts, name);
        if !has("VK_KHR_video_queue") {
            return Ok(None);
        }
        let ext_decode_queue = has("VK_KHR_video_decode_queue");
        let ext_encode_queue = has("VK_KHR_video_encode_queue");
        let ext_h264_decode = ext_decode_queue && has("VK_KHR_video_decode_h264");
        let ext_h265_decode = ext_decode_queue && has("VK_KHR_video_decode_h265");
        let ext_av1_decode = ext_decode_queue && has("VK_KHR_video_decode_av1");
        let ext_h264_encode = ext_encode_queue && has("VK_KHR_video_encode_h264");
        let ext_h265_encode = ext_encode_queue && has("VK_KHR_video_encode_h265");
        let ext_av1_encode = ext_encode_queue
            && has("VK_KHR_video_encode_av1")
            && has_av1_encode_feature(instance, physical_device);

        let families = video_queue_families(instance, physical_device)?;
        let choose = |decode: bool| -> Option<(u32, bool, bool, bool)> {
            let queue_flag = if decode {
                vk::QueueFlags::VIDEO_DECODE_KHR
            } else {
                vk::QueueFlags::VIDEO_ENCODE_KHR
            };
            let mut best: Option<(u32, (u32, bool, bool, bool))> = None;
            for (i, family) in families.iter().enumerate() {
                if !family.flags.contains(queue_flag)
                    || (require_transfer && !family.flags.contains(vk::QueueFlags::TRANSFER))
                {
                    continue;
                }
                let supports = |op| family.video_ops.is_empty() || family.video_ops.contains(op);
                let h264 = if decode {
                    ext_h264_decode && supports(vk::VideoCodecOperationFlagsKHR::DECODE_H264)
                } else {
                    ext_h264_encode && supports(vk::VideoCodecOperationFlagsKHR::ENCODE_H264)
                };
                let h265 = if decode {
                    ext_h265_decode && supports(vk::VideoCodecOperationFlagsKHR::DECODE_H265)
                } else {
                    ext_h265_encode && supports(vk::VideoCodecOperationFlagsKHR::ENCODE_H265)
                };
                let av1_op = if decode {
                    vk::VideoCodecOperationFlagsKHR::DECODE_AV1
                } else {
                    vk::VideoCodecOperationFlagsKHR::from_raw(
                        VK_VIDEO_CODEC_OPERATION_ENCODE_AV1_BIT_KHR,
                    )
                };
                let av1 = if decode {
                    ext_av1_decode && supports(av1_op)
                } else {
                    ext_av1_encode && supports(av1_op)
                };
                let count = h264 as u32 + h265 as u32 + av1 as u32;
                if count == 0 {
                    continue;
                }
                let score = count * 100 + u32::from(!family.video_ops.is_empty()) * 10;
                if best.map_or(true, |(best_score, _)| score > best_score) {
                    best = Some((score, (i as u32, h264, h265, av1)));
                }
            }
            best.map(|(_, choice)| choice)
        };

        let decode = choose(true);
        let encode = choose(false);
        if decode.is_none() && encode.is_none() {
            return Ok(None);
        }

        let caps = VideoCaps {
            video_queue: true,
            decode_queue: decode.is_some(),
            encode_queue: encode.is_some(),
            h264_decode: decode.map_or(false, |c| c.1),
            h265_decode: decode.map_or(false, |c| c.2),
            av1_decode: decode.map_or(false, |c| c.3),
            h264_encode: encode.map_or(false, |c| c.1),
            h265_encode: encode.map_or(false, |c| c.2),
            av1_encode: encode.map_or(false, |c| c.3),
        };
        Ok(Some(VideoDeviceInfo {
            decode_family: decode.map(|c| c.0),
            encode_family: encode.map(|c| c.0),
            caps,
        }))
    }
}

/// Device extension names required by a selected video device.
pub(crate) fn enabled_extensions(info: &VideoDeviceInfo) -> Vec<&'static str> {
    let mut names = vec!["VK_KHR_video_queue"];
    names.push("VK_KHR_video_maintenance1");
    names.push("VK_KHR_video_maintenance2");
    if info.decode_family.is_some() {
        names.push("VK_KHR_video_decode_queue");
        if info.caps.h264_decode {
            names.push("VK_KHR_video_decode_h264");
        }
        if info.caps.h265_decode {
            names.push("VK_KHR_video_decode_h265");
        }
        if info.caps.av1_decode {
            names.push("VK_KHR_video_decode_av1");
        }
    }
    if info.encode_family.is_some() {
        names.push("VK_KHR_video_encode_queue");
        if info.caps.h264_encode {
            names.push("VK_KHR_video_encode_h264");
        }
        if info.caps.h265_encode {
            names.push("VK_KHR_video_encode_h265");
        }
        if info.caps.av1_encode {
            names.push("VK_KHR_video_encode_av1");
        }
    }
    names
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

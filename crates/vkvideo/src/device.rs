//! Headless Vulkan device, video queues, and small resource helpers.

use std::collections::BTreeSet;
use std::ffi::{c_char, c_void, CStr, CString};
use std::sync::Arc;

use anyhow::{bail, ensure, Context, Result};
use ash::vk;
use rdma_display_vkcore::VkCore;

use crate::av1_ffi;

/// Codec/extension support reported by the selected physical device.
#[derive(Clone, Debug, Default)]
pub struct VideoSupport {
    pub device_name: String,
    pub api_version: u32,
    pub h264_decode: bool,
    pub h264_encode: bool,
    pub h265_decode: bool,
    pub h265_encode: bool,
    pub av1_decode: bool,
    pub av1_encode: bool,
}

impl VideoSupport {
    pub fn h264_roundtrip(&self) -> bool {
        self.h264_decode && self.h264_encode
    }

    pub fn h265_roundtrip(&self) -> bool {
        self.h265_decode && self.h265_encode
    }

    pub fn av1_roundtrip(&self) -> bool {
        self.av1_decode && self.av1_encode
    }
}

enum DeviceOwner {
    /// `VideoContext::new()` created this instance/device; drop destroys it.
    Owned { _entry: ash::Entry },
    /// `VideoContext::from_core()` borrows an existing `VkCore` device. The
    /// `Arc` keeps the shared instance/device alive, but drop must not destroy
    /// them.
    Shared { _core: Arc<VkCore> },
}

impl DeviceOwner {
    fn is_owned(&self) -> bool {
        matches!(self, DeviceOwner::Owned { .. })
    }
}

/// A headless Vulkan device with optional video decode/encode queues.
///
/// Keep this alive (normally in an [`Arc`]) for as long as any encoder or
/// decoder created from it. The codec objects hold their own `Arc` for that
/// reason.
pub struct VideoContext {
    owner: DeviceOwner,
    pub(crate) instance: ash::Instance,
    pub(crate) physical_device: vk::PhysicalDevice,
    pub(crate) device: ash::Device,
    pub(crate) decode: Option<VideoQueue>,
    pub(crate) encode: Option<VideoQueue>,
    /// Graphics/compute queue family of the shared `VkCore` device, when this
    /// context was created with [`VideoContext::from_core`]. Images the
    /// presenter samples must be visible to this family as well as the video
    /// queue family.
    pub(crate) shared_graphics_family: Option<u32>,
    pub(crate) video_queue_instance: ash::khr::video_queue::Instance,
    pub(crate) video_queue_device: ash::khr::video_queue::Device,
    pub(crate) video_decode_queue_device: Option<ash::khr::video_decode_queue::Device>,
    pub(crate) video_encode_queue_device: Option<ash::khr::video_encode_queue::Device>,
    pub(crate) non_coherent_atom_size: u64,
    /// Identity YCbCr conversion attached to multi-planar video image views.
    ycbcr_conversion: vk::SamplerYcbcrConversion,
    support: VideoSupport,
}

#[derive(Clone, Copy)]
pub(crate) struct VideoQueue {
    pub(crate) family: u32,
    pub(crate) queue: vk::Queue,
    pub(crate) command_pool: vk::CommandPool,
}

/// Reusable one-command-buffer submission on one queue. The encode hot path
/// submits two short command buffers per frame; allocating/freeing the command
/// buffer and creating/destroying a fence each time costs ~0.6 ms/frame on the
/// reference NVIDIA driver. Keep one reset-able command buffer and one fence
/// per queue and reuse them instead.
pub(crate) struct ReusableSubmit {
    device: ash::Device,
    queue: vk::Queue,
    command_pool: vk::CommandPool,
    command_buffer: vk::CommandBuffer,
    fence: vk::Fence,
}

impl ReusableSubmit {
    pub(crate) fn new(device: &ash::Device, queue: vk::Queue, family: u32) -> Result<Self> {
        unsafe {
            let command_pool = device
                .create_command_pool(
                    &vk::CommandPoolCreateInfo {
                        flags: vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER,
                        queue_family_index: family,
                        ..Default::default()
                    },
                    None,
                )
                .context("create reusable command pool")?;
            let command_buffer = match device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo {
                    command_pool,
                    level: vk::CommandBufferLevel::PRIMARY,
                    command_buffer_count: 1,
                    ..Default::default()
                },
            ) {
                Ok(v) => v[0],
                Err(e) => {
                    device.destroy_command_pool(command_pool, None);
                    return Err(e.into());
                }
            };
            let fence = match device.create_fence(&vk::FenceCreateInfo::default(), None) {
                Ok(f) => f,
                Err(e) => {
                    device.destroy_command_pool(command_pool, None);
                    return Err(e.into());
                }
            };
            Ok(Self {
                device: device.clone(),
                queue,
                command_pool,
                command_buffer,
                fence,
            })
        }
    }

    /// Record, submit, and wait for one command buffer. The fence is reset
    /// immediately after a successful wait so the next call starts clean.
    pub(crate) fn run<F: FnOnce(vk::CommandBuffer) -> Result<()>>(
        &mut self,
        record: F,
    ) -> Result<()> {
        unsafe {
            self.device
                .reset_command_buffer(self.command_buffer, vk::CommandBufferResetFlags::empty())
                .context("reset reusable command buffer")?;
            self.device
                .begin_command_buffer(
                    self.command_buffer,
                    &vk::CommandBufferBeginInfo {
                        flags: vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT,
                        ..Default::default()
                    },
                )
                .context("begin reusable command buffer")?;
            if let Err(e) = record(self.command_buffer) {
                let _ = self.device.end_command_buffer(self.command_buffer);
                return Err(e);
            }
            self.device
                .end_command_buffer(self.command_buffer)
                .context("end reusable command buffer")?;
            let cbs = [self.command_buffer];
            let submit = vk::SubmitInfo {
                command_buffer_count: 1,
                p_command_buffers: cbs.as_ptr(),
                ..Default::default()
            };
            self.device
                .queue_submit(self.queue, &[submit], self.fence)
                .context("queue submit reusable command buffer")?;
            self.device
                .wait_for_fences(&[self.fence], true, u64::MAX)
                .context("wait for reusable submit fence")?;
            self.device
                .reset_fences(&[self.fence])
                .context("reset reusable submit fence")?;
        }
        Ok(())
    }
}

impl Drop for ReusableSubmit {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_fence(self.fence, None);
            self.device.destroy_command_pool(self.command_pool, None);
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct QFamilyInfo {
    flags: vk::QueueFlags,
    _queue_count: u32,
    video_ops: vk::VideoCodecOperationFlagsKHR,
}

#[derive(Clone, Copy, Debug)]
struct DeviceChoice {
    physical_device: vk::PhysicalDevice,
    decode_family: Option<u32>,
    encode_family: Option<u32>,
    h264_decode: bool,
    h264_encode: bool,
    h265_decode: bool,
    h265_encode: bool,
    av1_decode: bool,
    av1_encode: bool,
}

/// One queue family chose for a video direction and the codecs it can run.
#[derive(Clone, Copy, Debug)]
struct QueueChoice {
    family: u32,
    h264: bool,
    h265: bool,
    av1: bool,
}

impl VideoContext {
    /// Create a display-free Vulkan device and select H.264 video queues when
    /// available.
    ///
    /// This does not create a surface, so it is safe in CI, on a TTY, or in a
    /// server process. A device with neither a decode nor an encode H.264
    /// queue is rejected with an explicit error.
    pub fn new() -> Result<Arc<Self>> {
        unsafe {
            let entry = ash::Entry::load().context("load libvulkan (libvulkan.so.1)")?;

            let app_name = CString::new("rdma-display-vkvideo").unwrap();
            let app_info = vk::ApplicationInfo {
                p_application_name: app_name.as_ptr(),
                application_version: 1,
                api_version: vk::make_api_version(0, 1, 3, 0),
                ..Default::default()
            };
            let instance_ci = vk::InstanceCreateInfo {
                p_application_info: &app_info,
                ..Default::default()
            };
            let instance = entry
                .create_instance(&instance_ci, None)
                .context("vkCreateInstance (headless)")?;

            let pds = instance
                .enumerate_physical_devices()
                .context("enumerate physical devices")?;
            if pds.is_empty() {
                bail!("no Vulkan physical devices");
            }

            let mut chosen: Option<DeviceChoice> = None;
            for pd in &pds {
                let choice = probe_device(&instance, *pd)?;
                let Some(choice) = choice else { continue };
                let both = choice.h264_decode && choice.h264_encode;
                if both {
                    chosen = Some(choice);
                    break;
                }
                if chosen.is_none() {
                    chosen = Some(choice);
                }
            }
            let choice = chosen.context(
                "no Vulkan device exposes a transfer-capable H.264/H.265/AV1 video decode or encode queue",
            )?;

            let properties = instance.get_physical_device_properties(choice.physical_device);
            let non_coherent_atom_size = properties.limits.non_coherent_atom_size.max(1);

            let mut families = BTreeSet::new();
            if let Some(f) = choice.decode_family {
                families.insert(f);
            }
            if let Some(f) = choice.encode_family {
                families.insert(f);
            }
            let families: Vec<u32> = families.into_iter().collect();

            let priorities = [1.0f32];
            let queue_cis: Vec<vk::DeviceQueueCreateInfo> = families
                .iter()
                .map(|&family| vk::DeviceQueueCreateInfo {
                    queue_family_index: family,
                    queue_count: 1,
                    p_queue_priorities: priorities.as_ptr(),
                    ..Default::default()
                })
                .collect();

            // Command buffers use synchronization2 barriers; video stages and
            // access flags only exist in the 64-bit synchronization2 types.
            let mut supported13 = vk::PhysicalDeviceVulkan13Features::default();
            let mut supported2 = vk::PhysicalDeviceFeatures2::default();
            supported2.p_next = &mut supported13 as *mut _ as *mut c_void;
            instance.get_physical_device_features2(choice.physical_device, &mut supported2);
            ensure!(
                supported13.synchronization2 == vk::TRUE,
                "device lacks synchronization2, required for Vulkan Video barriers"
            );

            let mut feat13 = vk::PhysicalDeviceVulkan13Features {
                synchronization2: vk::TRUE,
                ..Default::default()
            };
            let mut av1_features = av1_ffi::PhysicalDeviceVideoEncodeAV1FeaturesKHR {
                s_type: av1_ffi::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_ENCODE_AV1_FEATURES_KHR,
                p_next: std::ptr::null_mut(),
                video_encode_av1: vk::FALSE,
            };
            let mut feat2 = vk::PhysicalDeviceFeatures2::default();
            if choice.av1_encode {
                av1_features.video_encode_av1 = vk::TRUE;
                av1_features.p_next = &mut feat13 as *mut _ as *mut c_void;
                feat2.p_next = &mut av1_features as *mut _ as *mut c_void;
            } else {
                feat2.p_next = &mut feat13 as *mut _ as *mut c_void;
            }

            let mut ext_names = vec![CString::new("VK_KHR_video_queue").unwrap()];
            if choice.decode_family.is_some() {
                ext_names.push(CString::new("VK_KHR_video_decode_queue").unwrap());
                if choice.h264_decode {
                    ext_names.push(CString::new("VK_KHR_video_decode_h264").unwrap());
                }
                if choice.h265_decode {
                    ext_names.push(CString::new("VK_KHR_video_decode_h265").unwrap());
                }
                if choice.av1_decode {
                    ext_names.push(CString::new("VK_KHR_video_decode_av1").unwrap());
                }
            }
            if choice.encode_family.is_some() {
                ext_names.push(CString::new("VK_KHR_video_encode_queue").unwrap());
                if choice.h264_encode {
                    ext_names.push(CString::new("VK_KHR_video_encode_h264").unwrap());
                }
                if choice.h265_encode {
                    ext_names.push(CString::new("VK_KHR_video_encode_h265").unwrap());
                }
                if choice.av1_encode {
                    ext_names.push(CString::new("VK_KHR_video_encode_av1").unwrap());
                }
            }
            let ext_ptrs: Vec<*const c_char> = ext_names.iter().map(|s| s.as_ptr()).collect();

            let device_ci = vk::DeviceCreateInfo {
                p_next: &mut feat2 as *mut _ as *mut c_void,
                queue_create_info_count: queue_cis.len() as u32,
                p_queue_create_infos: queue_cis.as_ptr(),
                enabled_extension_count: ext_ptrs.len() as u32,
                pp_enabled_extension_names: ext_ptrs.as_ptr(),
                p_enabled_features: std::ptr::null(),
                ..Default::default()
            };
            let device = instance
                .create_device(choice.physical_device, &device_ci, None)
                .context("vkCreateDevice with video extensions/queues")?;
            let ycbcr_conversion = create_ycbcr_conversion(&device)?;

            let decode = match choice.decode_family {
                Some(family) => Some(VideoQueue {
                    family,
                    queue: device.get_device_queue(family, 0),
                    command_pool: create_command_pool(&device, family)?,
                }),
                None => None,
            };
            let encode = match choice.encode_family {
                Some(family) => Some(VideoQueue {
                    family,
                    queue: device.get_device_queue(family, 0),
                    command_pool: create_command_pool(&device, family)?,
                }),
                None => None,
            };

            let video_queue_instance = ash::khr::video_queue::Instance::new(&entry, &instance);
            let video_queue_device = ash::khr::video_queue::Device::new(&instance, &device);
            let video_decode_queue_device = decode
                .as_ref()
                .map(|_| ash::khr::video_decode_queue::Device::new(&instance, &device));
            let video_encode_queue_device = encode
                .as_ref()
                .map(|_| ash::khr::video_encode_queue::Device::new(&instance, &device));

            let device_name = CStr::from_ptr(properties.device_name.as_ptr())
                .to_string_lossy()
                .into_owned();
            let support = VideoSupport {
                device_name: device_name.clone(),
                api_version: properties.api_version,
                h264_decode: choice.h264_decode,
                h264_encode: choice.h264_encode,
                h265_decode: choice.h265_decode,
                h265_encode: choice.h265_encode,
                av1_decode: choice.av1_decode,
                av1_encode: choice.av1_encode,
            };

            log::info!(
                "[vkvideo] device: {device_name} (api {}.{}.{}), decode={:?} encode={:?}",
                vk::api_version_major(properties.api_version),
                vk::api_version_minor(properties.api_version),
                vk::api_version_patch(properties.api_version),
                choice.decode_family,
                choice.encode_family,
            );

            Ok(Arc::new(Self {
                owner: DeviceOwner::Owned { _entry: entry },
                instance,
                physical_device: choice.physical_device,
                device,
                decode,
                encode,
                shared_graphics_family: None,
                video_queue_instance,
                video_queue_device,
                video_decode_queue_device,
                video_encode_queue_device,
                non_coherent_atom_size,
                ycbcr_conversion,
                support,
            }))
        }
    }

    /// Build a `VideoContext` on an existing [`VkCore`] device.
    ///
    /// The core must have been created with [`VkCore::new_with_video`] (or an
    /// equivalent video-enabled constructor); this validates the video queue
    /// families and `synchronization2`, creates only the command pools the
    /// codec layer owns, and keeps the shared device alive through an `Arc`.
    /// Dropping the returned context destroys those pools but **not** the
    /// shared instance/device.
    pub fn from_core(core: Arc<VkCore>) -> Result<Arc<Self>> {
        let video = core.video_info.context(
            "VkCore was created without Vulkan Video (use VkCore::new_with_video)",
        )?;
        ensure!(
            core.synchronization2,
            "VkCore device lacks synchronization2, required for Vulkan Video barriers"
        );
        ensure!(
            core.has_device_ext("VK_KHR_video_queue"),
            "VkCore device did not enable VK_KHR_video_queue"
        );
        let families = unsafe {
            core.instance
                .get_physical_device_queue_family_properties(core.physical_device)
        };
        if let Some(family) = video.decode_family {
            ensure!(
                families.get(family as usize).map_or(false, |q| q
                    .queue_flags
                    .contains(vk::QueueFlags::VIDEO_DECODE_KHR)),
                "VkCore decode queue family {family} is not a video decode queue"
            );
        }
        if let Some(family) = video.encode_family {
            ensure!(
                families.get(family as usize).map_or(false, |q| q
                    .queue_flags
                    .contains(vk::QueueFlags::VIDEO_ENCODE_KHR)),
                "VkCore encode queue family {family} is not a video encode queue"
            );
        }

        unsafe {
            let decode = match video.decode_family {
                Some(family) => Some(VideoQueue {
                    family,
                    queue: core.device.get_device_queue(family, 0),
                    command_pool: create_command_pool(&core.device, family)?,
                }),
                None => None,
            };
            let encode = match video.encode_family {
                Some(family) => {
                    let pool = match create_command_pool(&core.device, family) {
                        Ok(pool) => pool,
                        Err(e) => {
                            if let Some(q) = decode {
                                core.device.destroy_command_pool(q.command_pool, None);
                            }
                            return Err(e);
                        }
                    };
                    Some(VideoQueue {
                        family,
                        queue: core.device.get_device_queue(family, 0),
                        command_pool: pool,
                    })
                }
                None => None,
            };

            let ycbcr_conversion = create_ycbcr_conversion(&core.device)?;
            let video_queue_instance =
                ash::khr::video_queue::Instance::new(&core.entry, &core.instance);
            let video_queue_device =
                ash::khr::video_queue::Device::new(&core.instance, &core.device);
            let video_decode_queue_device = decode
                .as_ref()
                .map(|_| ash::khr::video_decode_queue::Device::new(&core.instance, &core.device));
            let video_encode_queue_device = encode
                .as_ref()
                .map(|_| ash::khr::video_encode_queue::Device::new(&core.instance, &core.device));

            let properties = core
                .instance
                .get_physical_device_properties(core.physical_device);
            let device_name = CStr::from_ptr(properties.device_name.as_ptr())
                .to_string_lossy()
                .into_owned();
            let support = VideoSupport {
                device_name: device_name.clone(),
                api_version: properties.api_version,
                h264_decode: video.caps.h264_decode,
                h264_encode: video.caps.h264_encode,
                h265_decode: video.caps.h265_decode,
                h265_encode: video.caps.h265_encode,
                av1_decode: video.caps.av1_decode,
                av1_encode: video.caps.av1_encode,
            };

            log::info!(
                "[vkvideo] shared device: {device_name} (api {}.{}.{}), decode={:?} encode={:?}",
                vk::api_version_major(properties.api_version),
                vk::api_version_minor(properties.api_version),
                vk::api_version_patch(properties.api_version),
                video.decode_family,
                video.encode_family,
            );

            Ok(Arc::new(Self {
                owner: DeviceOwner::Shared {
                    _core: Arc::clone(&core),
                },
                instance: core.instance.clone(),
                physical_device: core.physical_device,
                device: core.device.clone(),
                decode,
                encode,
                shared_graphics_family: Some(core.queue_family),
                video_queue_instance,
                video_queue_device,
                video_decode_queue_device,
                video_encode_queue_device,
                non_coherent_atom_size: properties.limits.non_coherent_atom_size.max(1),
                ycbcr_conversion,
                support,
            }))
        }
    }

    pub fn support(&self) -> &VideoSupport {
        &self.support
    }

    pub(crate) fn decode_queue(&self) -> Result<&VideoQueue> {
        self.decode
            .as_ref()
            .context("device has no video decode queue")
    }

    pub(crate) fn encode_queue(&self) -> Result<&VideoQueue> {
        self.encode
            .as_ref()
            .context("device has no video encode queue")
    }

    /// Whether `family` supports transfer commands (needed by the CPU
    /// readback `decode()` path, but not by `decode_surface()`).
    pub(crate) fn queue_family_supports_transfer(&self, family: u32) -> bool {
        unsafe {
            self.instance
                .get_physical_device_queue_family_properties(self.physical_device)
                .get(family as usize)
                .map_or(false, |q| q.queue_flags.contains(vk::QueueFlags::TRANSFER))
        }
    }

    /// Queue families an NV12 image must be shared with.
    ///
    /// The image is always used by the video queue, and on a shared `VkCore`
    /// device it must also be sampleable by the presenter's graphics queue.
    /// Duplicate entries collapse to a single family so the image can use
    /// exclusive sharing when both operations run on the same queue.
    pub(crate) fn nv12_queue_families(&self, video_family: u32) -> Vec<u32> {
        let mut families = vec![video_family];
        if let Some(graphics_family) = self.shared_graphics_family {
            if graphics_family != video_family {
                families.push(graphics_family);
            }
        }
        families
    }

    pub(crate) fn find_memory_type(&self, bits: u32, want: vk::MemoryPropertyFlags) -> Result<u32> {
        unsafe {
            let mp = self
                .instance
                .get_physical_device_memory_properties(self.physical_device);
            for i in 0..mp.memory_type_count {
                if bits & (1 << i) != 0 && mp.memory_types[i as usize].property_flags.contains(want)
                {
                    return Ok(i);
                }
            }
            bail!("no memory type for bits=0x{bits:x} want={want:?}");
        }
    }

    /// Run one command buffer on `queue` and wait for it to finish.
    pub(crate) fn one_shot<F>(&self, queue: &VideoQueue, record: F) -> Result<()>
    where
        F: FnOnce(vk::CommandBuffer) -> Result<()>,
    {
        unsafe {
            let cb = self
                .device
                .allocate_command_buffers(&vk::CommandBufferAllocateInfo {
                    command_pool: queue.command_pool,
                    level: vk::CommandBufferLevel::PRIMARY,
                    command_buffer_count: 1,
                    ..Default::default()
                })
                .context("allocate command buffer")?[0];
            self.device
                .begin_command_buffer(
                    cb,
                    &vk::CommandBufferBeginInfo {
                        flags: vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT,
                        ..Default::default()
                    },
                )
                .context("begin command buffer")?;
            if let Err(e) = record(cb) {
                self.device.free_command_buffers(queue.command_pool, &[cb]);
                return Err(e);
            }
            self.device
                .end_command_buffer(cb)
                .context("end command buffer")?;
            let fence = self
                .device
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .context("create submit fence")?;
            let cbs = [cb];
            let submit = vk::SubmitInfo {
                command_buffer_count: 1,
                p_command_buffers: cbs.as_ptr(),
                ..Default::default()
            };
            let result = self
                .device
                .queue_submit(queue.queue, &[submit], fence)
                .context("queue submit")
                .and_then(|_| {
                    self.device
                        .wait_for_fences(&[fence], true, u64::MAX)
                        .context("wait for submit fence")
                });
            self.device.destroy_fence(fence, None);
            self.device.free_command_buffers(queue.command_pool, &cbs);
            result
        }
    }

    /// Query the video formats a usage/profile combination supports.
    pub(crate) fn video_format_properties(
        &self,
        profile: &vk::VideoProfileInfoKHR<'_>,
        usage: vk::ImageUsageFlags,
    ) -> Result<Vec<vk::VideoFormatPropertiesKHR<'static>>> {
        unsafe {
            let profile_list = vk::VideoProfileListInfoKHR {
                profile_count: 1,
                p_profiles: profile,
                ..Default::default()
            };
            let info = vk::PhysicalDeviceVideoFormatInfoKHR {
                p_next: &profile_list as *const _ as *const c_void,
                image_usage: usage,
                ..Default::default()
            };
            let fp = self.video_queue_instance.fp();
            let mut count = 0u32;
            let r = (fp.get_physical_device_video_format_properties_khr)(
                self.physical_device,
                &info,
                &mut count,
                std::ptr::null_mut(),
            );
            if r != vk::Result::SUCCESS {
                return Ok(Vec::new());
            }
            let mut props = vec![vk::VideoFormatPropertiesKHR::default(); count as usize];
            if count > 0 {
                let r = (fp.get_physical_device_video_format_properties_khr)(
                    self.physical_device,
                    &info,
                    &mut count,
                    props.as_mut_ptr(),
                );
                if r != vk::Result::SUCCESS {
                    return Ok(Vec::new());
                }
            }
            // The returned structs have no borrowed pointers.
            Ok(props
                .into_iter()
                .map(|p| vk::VideoFormatPropertiesKHR {
                    s_type: p.s_type,
                    p_next: std::ptr::null_mut(),
                    format: p.format,
                    component_mapping: p.component_mapping,
                    image_create_flags: p.image_create_flags,
                    image_type: p.image_type,
                    image_tiling: p.image_tiling,
                    image_usage_flags: p.image_usage_flags,
                    _marker: std::marker::PhantomData,
                })
                .collect())
        }
    }

    /// Return true when NV12 can be used with `usage` for this profile.
    pub(crate) fn nv12_supported(
        &self,
        profile: &vk::VideoProfileInfoKHR<'_>,
        usage: vk::ImageUsageFlags,
    ) -> Result<bool> {
        Ok(self
            .video_format_properties(profile, usage)?
            .iter()
            .any(|p| p.format == vk::Format::G8_B8R8_2PLANE_420_UNORM))
    }

    /// Decoder output/DPB image without MUTABLE_FORMAT. The decode path copies
    /// its planes and never needs a single-plane view on Intel.
    pub(crate) fn create_nv12_decoder_image(
        &self,
        width: u32,
        height: u32,
        usage: vk::ImageUsageFlags,
        queue_families: &[u32],
        profile: &vk::VideoProfileInfoKHR<'_>,
    ) -> Result<ImageResource> {
        self.create_nv12_image_impl(width, height, usage, queue_families, profile, false)
    }

    pub(crate) fn create_nv12_image(
        &self,
        width: u32,
        height: u32,
        usage: vk::ImageUsageFlags,
        queue_families: &[u32],
        profile: &vk::VideoProfileInfoKHR<'_>,
    ) -> Result<ImageResource> {
        self.create_nv12_image_impl(width, height, usage, queue_families, profile, true)
    }

    fn create_nv12_image_impl(
        &self,
        width: u32,
        height: u32,
        usage: vk::ImageUsageFlags,
        queue_families: &[u32],
        profile: &vk::VideoProfileInfoKHR<'_>,
        mutable: bool,
    ) -> Result<ImageResource> {
        unsafe {
            ensure!(
                width > 0 && height > 0 && width % 2 == 0 && height % 2 == 0,
                "invalid NV12 image extent {width}x{height}"
            );
            let profile_list = vk::VideoProfileListInfoKHR {
                profile_count: 1,
                p_profiles: profile,
                ..Default::default()
            };
            let (sharing_mode, q_count, q_ptr) = sharing(queue_families);
            let ci = vk::ImageCreateInfo {
                p_next: &profile_list as *const _ as *const c_void,
                flags: if mutable {
                    vk::ImageCreateFlags::MUTABLE_FORMAT
                } else {
                    vk::ImageCreateFlags::empty()
                },
                image_type: vk::ImageType::TYPE_2D,
                format: vk::Format::G8_B8R8_2PLANE_420_UNORM,
                extent: vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                },
                mip_levels: 1,
                array_layers: 1,
                samples: vk::SampleCountFlags::TYPE_1,
                tiling: vk::ImageTiling::OPTIMAL,
                usage,
                sharing_mode,
                queue_family_index_count: q_count,
                p_queue_family_indices: q_ptr,
                initial_layout: vk::ImageLayout::UNDEFINED,
                ..Default::default()
            };
            let image = self
                .device
                .create_image(&ci, None)
                .context("create NV12 video image")?;
            let req = self.device.get_image_memory_requirements(image);
            let mt = self
                .find_memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
                .or_else(|_| {
                    self.find_memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::empty())
                })?;
            let memory = match self.device.allocate_memory(
                &vk::MemoryAllocateInfo {
                    allocation_size: req.size,
                    memory_type_index: mt,
                    ..Default::default()
                },
                None,
            ) {
                Ok(m) => m,
                Err(e) => {
                    self.device.destroy_image(image, None);
                    return Err(e.into());
                }
            };
            if let Err(e) = self.device.bind_image_memory(image, memory, 0) {
                self.device.free_memory(memory, None);
                self.device.destroy_image(image, None);
                return Err(e.into());
            }
            let ycbcr_info = vk::SamplerYcbcrConversionInfo {
                conversion: self.ycbcr_conversion,
                ..Default::default()
            };
            let view = match self.device.create_image_view(
                &vk::ImageViewCreateInfo {
                    p_next: &ycbcr_info as *const _ as *const c_void,
                    image,
                    view_type: vk::ImageViewType::TYPE_2D,
                    format: vk::Format::G8_B8R8_2PLANE_420_UNORM,
                    components: vk::ComponentMapping {
                        r: vk::ComponentSwizzle::IDENTITY,
                        g: vk::ComponentSwizzle::IDENTITY,
                        b: vk::ComponentSwizzle::IDENTITY,
                        a: vk::ComponentSwizzle::IDENTITY,
                    },
                    subresource_range: vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                    ..Default::default()
                },
                None,
            ) {
                Ok(v) => v,
                Err(e) => {
                    self.device.free_memory(memory, None);
                    self.device.destroy_image(image, None);
                    return Err(e.into());
                }
            };
            Ok(ImageResource {
                device: self.device.clone(),
                image,
                memory,
                view,
            })
        }
    }

    pub(crate) fn create_buffer(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
        queue_families: &[u32],
        profile: Option<&vk::VideoProfileInfoKHR<'_>>,
        host_visible: bool,
    ) -> Result<Buffer> {
        unsafe {
            ensure!(size > 0, "zero-sized buffer");
            let profile_list = profile.map(|p| vk::VideoProfileListInfoKHR {
                profile_count: 1,
                p_profiles: p,
                ..Default::default()
            });
            let p_next = profile_list
                .as_ref()
                .map(|p| p as *const _ as *const c_void)
                .unwrap_or(std::ptr::null());
            let (sharing_mode, q_count, q_ptr) = sharing(queue_families);
            let ci = vk::BufferCreateInfo {
                p_next,
                size,
                usage,
                sharing_mode,
                queue_family_index_count: q_count,
                p_queue_family_indices: q_ptr,
                ..Default::default()
            };
            let buffer = self
                .device
                .create_buffer(&ci, None)
                .context("create video buffer")?;
            let req = self.device.get_buffer_memory_requirements(buffer);
            let mut flags = vk::MemoryPropertyFlags::empty();
            if host_visible {
                flags |= vk::MemoryPropertyFlags::HOST_VISIBLE;
            } else {
                flags |= vk::MemoryPropertyFlags::DEVICE_LOCAL;
            }
            let mt = if host_visible {
                self.find_memory_type(
                    req.memory_type_bits,
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                )
                .or_else(|_| {
                    self.find_memory_type(
                        req.memory_type_bits,
                        vk::MemoryPropertyFlags::HOST_VISIBLE,
                    )
                })?
            } else {
                self.find_memory_type(req.memory_type_bits, flags)
                    .or_else(|_| {
                        self.find_memory_type(
                            req.memory_type_bits,
                            vk::MemoryPropertyFlags::empty(),
                        )
                    })?
            };
            let memory = match self.device.allocate_memory(
                &vk::MemoryAllocateInfo {
                    allocation_size: req.size,
                    memory_type_index: mt,
                    ..Default::default()
                },
                None,
            ) {
                Ok(m) => m,
                Err(e) => {
                    self.device.destroy_buffer(buffer, None);
                    return Err(e.into());
                }
            };
            if let Err(e) = self.device.bind_buffer_memory(buffer, memory, 0) {
                self.device.free_memory(memory, None);
                self.device.destroy_buffer(buffer, None);
                return Err(e.into());
            }

            let mp = self
                .instance
                .get_physical_device_memory_properties(self.physical_device);
            let coherent = mp.memory_types[mt as usize]
                .property_flags
                .contains(vk::MemoryPropertyFlags::HOST_COHERENT);
            let mapped = if host_visible {
                match self
                    .device
                    .map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
                {
                    Ok(p) => Some(p as *mut u8),
                    Err(e) => {
                        self.device.free_memory(memory, None);
                        self.device.destroy_buffer(buffer, None);
                        return Err(e.into());
                    }
                }
            } else {
                None
            };
            Ok(Buffer {
                device: self.device.clone(),
                buffer,
                memory,
                size,
                mapped,
                coherent,
                non_coherent_atom_size: self.non_coherent_atom_size,
            })
        }
    }
}

impl Drop for VideoContext {
    fn drop(&mut self) {
        unsafe {
            if let Some(q) = self.decode {
                self.device.destroy_command_pool(q.command_pool, None);
            }
            if let Some(q) = self.encode {
                self.device.destroy_command_pool(q.command_pool, None);
            }
            self.device
                .destroy_sampler_ycbcr_conversion(self.ycbcr_conversion, None);
            // A shared core owns the instance/device. Only a standalone
            // context may destroy them here.
            if self.owner.is_owned() {
                self.device.destroy_device(None);
                self.instance.destroy_instance(None);
            }
        }
    }
}

fn create_ycbcr_conversion(device: &ash::Device) -> Result<vk::SamplerYcbcrConversion> {
    unsafe {
        Ok(device.create_sampler_ycbcr_conversion(
            &vk::SamplerYcbcrConversionCreateInfo {
                format: vk::Format::G8_B8R8_2PLANE_420_UNORM,
                ycbcr_model: vk::SamplerYcbcrModelConversion::RGB_IDENTITY,
                ycbcr_range: vk::SamplerYcbcrRange::ITU_NARROW,
                components: vk::ComponentMapping {
                    r: vk::ComponentSwizzle::IDENTITY,
                    g: vk::ComponentSwizzle::IDENTITY,
                    b: vk::ComponentSwizzle::IDENTITY,
                    a: vk::ComponentSwizzle::IDENTITY,
                },
                x_chroma_offset: vk::ChromaLocation::COSITED_EVEN,
                y_chroma_offset: vk::ChromaLocation::COSITED_EVEN,
                ..Default::default()
            },
            None,
        )?)
    }
}

fn create_command_pool(device: &ash::Device, family: u32) -> Result<vk::CommandPool> {
    unsafe {
        Ok(device.create_command_pool(
            &vk::CommandPoolCreateInfo {
                flags: vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER,
                queue_family_index: family,
                ..Default::default()
            },
            None,
        )?)
    }
}

fn sharing(families: &[u32]) -> (vk::SharingMode, u32, *const u32) {
    if families.len() > 1 {
        (
            vk::SharingMode::CONCURRENT,
            families.len() as u32,
            families.as_ptr(),
        )
    } else {
        (vk::SharingMode::EXCLUSIVE, 0, std::ptr::null())
    }
}

fn has_ext(props: &[vk::ExtensionProperties], name: &str) -> bool {
    props.iter().any(|p| {
        // SAFETY: Vulkan returns a NUL-terminated extension name.
        let n = unsafe { CStr::from_ptr(p.extension_name.as_ptr()) };
        n.to_bytes() == name.as_bytes()
    })
}

fn queue_families(instance: &ash::Instance, pd: vk::PhysicalDevice) -> Result<Vec<QFamilyInfo>> {
    unsafe {
        let count = instance.get_physical_device_queue_family_properties2_len(pd);
        if count == 0 {
            return Ok(Vec::new());
        }
        let mut props = vec![vk::QueueFamilyProperties2::default(); count];
        let mut video = vec![vk::QueueFamilyVideoPropertiesKHR::default(); count];
        for (p, v) in props.iter_mut().zip(video.iter_mut()) {
            p.p_next = v as *mut _ as *mut c_void;
        }
        instance.get_physical_device_queue_family_properties2(pd, &mut props);
        Ok(props
            .iter()
            .zip(video.iter())
            .map(|(p, v)| QFamilyInfo {
                flags: p.queue_family_properties.queue_flags,
                _queue_count: p.queue_family_properties.queue_count,
                video_ops: v.video_codec_operations,
            })
            .collect())
    }
}

fn has_av1_encode_feature(instance: &ash::Instance, pd: vk::PhysicalDevice) -> bool {
    unsafe {
        let mut feature = av1_ffi::PhysicalDeviceVideoEncodeAV1FeaturesKHR {
            s_type: av1_ffi::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_ENCODE_AV1_FEATURES_KHR,
            p_next: std::ptr::null_mut(),
            video_encode_av1: vk::FALSE,
        };
        let mut features = vk::PhysicalDeviceFeatures2::default();
        features.p_next = &mut feature as *mut _ as *mut c_void;
        instance.get_physical_device_features2(pd, &mut features);
        feature.video_encode_av1 != vk::FALSE
    }
}

fn probe_device(instance: &ash::Instance, pd: vk::PhysicalDevice) -> Result<Option<DeviceChoice>> {
    unsafe {
        let exts = instance
            .enumerate_device_extension_properties(pd)
            .context("enumerate device extensions")?;
        let has = |n: &str| has_ext(&exts, n);
        let video_queue = has("VK_KHR_video_queue");
        let ext_h264_decode =
            video_queue && has("VK_KHR_video_decode_queue") && has("VK_KHR_video_decode_h264");
        let ext_h264_encode =
            video_queue && has("VK_KHR_video_encode_queue") && has("VK_KHR_video_encode_h264");
        let ext_h265_decode =
            video_queue && has("VK_KHR_video_decode_queue") && has("VK_KHR_video_decode_h265");
        let ext_h265_encode =
            video_queue && has("VK_KHR_video_encode_queue") && has("VK_KHR_video_encode_h265");
        let ext_av1_decode =
            video_queue && has("VK_KHR_video_decode_queue") && has("VK_KHR_video_decode_av1");
        let ext_av1_encode = video_queue
            && has("VK_KHR_video_encode_queue")
            && has("VK_KHR_video_encode_av1")
            && has_av1_encode_feature(instance, pd);

        let qfams = queue_families(instance, pd)?;

        // Pick the queue family that can run the most codecs we actually have
        // extensions for. Prefer an explicitly typed video queue over one that
        // advertises an empty operation mask.
        let choose = |decode: bool| -> Option<QueueChoice> {
            let queue_flag = if decode {
                vk::QueueFlags::VIDEO_DECODE_KHR
            } else {
                vk::QueueFlags::VIDEO_ENCODE_KHR
            };
            let mut best: Option<(u32, QueueChoice)> = None;
            for (i, q) in qfams.iter().enumerate() {
                if !q.flags.contains(queue_flag) || !q.flags.contains(vk::QueueFlags::TRANSFER) {
                    continue;
                }
                let supports = |op| q.video_ops.is_empty() || q.video_ops.contains(op);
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
                let av1 = if decode {
                    ext_av1_decode && supports(vk::VideoCodecOperationFlagsKHR::DECODE_AV1)
                } else {
                    ext_av1_encode
                        && supports(vk::VideoCodecOperationFlagsKHR::from_raw(
                            av1_ffi::VK_VIDEO_CODEC_OPERATION_ENCODE_AV1_BIT_KHR,
                        ))
                };
                let count = h264 as u32 + h265 as u32 + av1 as u32;
                if count == 0 {
                    continue;
                }
                let score = count * 100 + u32::from(!q.video_ops.is_empty()) * 10;
                if best.map_or(true, |(best_score, _)| score > best_score) {
                    best = Some((
                        score,
                        QueueChoice {
                            family: i as u32,
                            h264,
                            h265,
                            av1,
                        },
                    ));
                }
            }
            best.map(|(_, choice)| choice)
        };

        let decode = choose(true);
        let encode = choose(false);
        if decode.is_none() && encode.is_none() {
            return Ok(None);
        }

        Ok(Some(DeviceChoice {
            physical_device: pd,
            decode_family: decode.map(|c| c.family),
            encode_family: encode.map(|c| c.family),
            h264_decode: decode.map_or(false, |c| c.h264),
            h264_encode: encode.map_or(false, |c| c.h264),
            h265_decode: decode.map_or(false, |c| c.h265),
            h265_encode: encode.map_or(false, |c| c.h265),
            av1_decode: decode.map_or(false, |c| c.av1),
            av1_encode: encode.map_or(false, |c| c.av1),
        }))
    }
}

/// A host-visible and/or device-local Vulkan buffer.
pub(crate) struct Buffer {
    device: ash::Device,
    pub(crate) buffer: vk::Buffer,
    pub(crate) memory: vk::DeviceMemory,
    pub(crate) size: u64,
    mapped: Option<*mut u8>,
    coherent: bool,
    non_coherent_atom_size: u64,
}

impl Buffer {
    pub(crate) fn as_slice(&self) -> &[u8] {
        match self.mapped {
            Some(ptr) => unsafe { std::slice::from_raw_parts(ptr, self.size as usize) },
            None => &[],
        }
    }

    pub(crate) fn as_mut_slice(&mut self) -> &mut [u8] {
        match self.mapped {
            Some(ptr) => unsafe { std::slice::from_raw_parts_mut(ptr, self.size as usize) },
            None => &mut [],
        }
    }

    fn flush(&self) {
        if self.mapped.is_some() && !self.coherent {
            let range = vk::MappedMemoryRange {
                memory: self.memory,
                offset: 0,
                size: align_up(self.size, self.non_coherent_atom_size),
                ..Default::default()
            };
            unsafe {
                let _ = self.device.flush_mapped_memory_ranges(&[range]);
            }
        }
    }

    fn invalidate(&self) {
        if self.mapped.is_some() && !self.coherent {
            let range = vk::MappedMemoryRange {
                memory: self.memory,
                offset: 0,
                size: align_up(self.size, self.non_coherent_atom_size),
                ..Default::default()
            };
            unsafe {
                let _ = self.device.invalidate_mapped_memory_ranges(&[range]);
            }
        }
    }

    pub(crate) fn write(&mut self, data: &[u8]) -> Result<()> {
        ensure!(
            data.len() as u64 <= self.size,
            "buffer write {} > {}",
            data.len(),
            self.size
        );
        self.as_mut_slice()[..data.len()].copy_from_slice(data);
        self.flush();
        Ok(())
    }

    pub(crate) fn finish_read(&self) {
        self.invalidate();
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        unsafe {
            if self.mapped.take().is_some() {
                self.device.unmap_memory(self.memory);
            }
            self.device.destroy_buffer(self.buffer, None);
            self.device.free_memory(self.memory, None);
        }
    }
}

/// An NV12 image and its view.
pub(crate) struct ImageResource {
    device: ash::Device,
    pub(crate) image: vk::Image,
    pub(crate) memory: vk::DeviceMemory,
    pub(crate) view: vk::ImageView,
}

impl Drop for ImageResource {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_image_view(self.view, None);
            self.device.destroy_image(self.image, None);
            self.device.free_memory(self.memory, None);
        }
    }
}

pub(crate) fn align_up(value: u64, alignment: u64) -> u64 {
    let a = alignment.max(1);
    (value + a - 1) / a * a
}

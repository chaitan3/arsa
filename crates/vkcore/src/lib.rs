//! Minimal Vulkan core for the PyroWave lossy path.
//!
//! It owns a `VkInstance`/`VkDevice` created with exactly the features and
//! interop extensions PyroWave needs, and keeps the `VkInstanceCreateInfo` /
//! `VkDeviceCreateInfo` alive so they can be handed to
//! `pyrowave_create_device` (which shares this device). The PyroWave C API is
//! not called from here yet; this is the device/plumbing layer.

use std::ffi::{c_char, c_void, CString};

use anyhow::{bail, Context, Result};
use ash::vk;

pub use ash;

pub mod pyrowave;
pub mod video;

/// Leaked, process-lifetime `CString` (Vulkan wants `*const c_char` that
/// outlives every use, including PyroWave's later reference to the create
/// infos).
fn leak_cstr(s: &str) -> &'static CString {
    Box::leak(Box::new(CString::new(s).unwrap()))
}

pub struct VkCore {
    pub entry: ash::Entry,
    pub instance: ash::Instance,
    pub physical_device: vk::PhysicalDevice,
    pub device: ash::Device,
    pub queue: vk::Queue,
    pub queue_family: u32,
    pub command_pool: vk::CommandPool,
    pub api_version: u32,
    /// Whether `synchronization2` is actually supported by the physical
    /// device. Vulkan Video barriers depend on it.
    pub synchronization2: bool,
    /// Whether `shaderStorageImageExtendedFormats` was supported by the
    /// physical device. The video constructors require it so an NV12 encoder
    /// input can be written through R8/R8G8 storage-image plane views.
    pub shader_storage_image_extended_formats: bool,
    /// Video queue families/codec support enabled on this device, or `None`
    /// when it was created without the video path (the default
    /// [`VkCore::new`]/[`VkCore::new_client`] behavior).
    pub video_info: Option<video::VideoDeviceInfo>,
    /// Kept alive for `pyrowave_create_device`.
    pub instance_ci: &'static vk::InstanceCreateInfo<'static>,
    pub device_ci: &'static vk::DeviceCreateInfo<'static>,
}

fn has_ext(props: &[vk::ExtensionProperties], name: &str) -> bool {
    props.iter().any(|p| {
        let n = unsafe { std::ffi::CStr::from_ptr(p.extension_name.as_ptr()) };
        n.to_bytes() == name.as_bytes()
    })
}

/// Reusable one-command-buffer submission on one queue. The encode and
/// decode hot paths submit short command buffers every frame; allocating and
/// freeing the command buffer and creating and destroying a fence each time
/// costs ~0.3 ms/submission on the reference NVIDIA driver. Keep one
/// reset-able command buffer and one fence per queue and reuse them instead.
pub struct ReusableSubmit {
    device: ash::Device,
    queue: vk::Queue,
    command_pool: vk::CommandPool,
    command_buffer: vk::CommandBuffer,
    fence: vk::Fence,
}

impl ReusableSubmit {
    /// Create a reusable submit context for `queue` in `family`.
    pub fn new(device: &ash::Device, queue: vk::Queue, family: u32) -> Result<Self> {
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
    pub fn run<F: FnOnce(vk::CommandBuffer) -> Result<()>>(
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


impl VkCore {
    /// Create the client-side Vulkan device with a Wayland surface and the
    /// swapchain extension. The returned surface is owned by the caller.
    /// PyroWave, the lossless decoder and the swapchain all share this device.
    pub fn new_client(
        wl_display: *mut c_void,
        wl_surface: *mut c_void,
    ) -> Result<(Self, vk::SurfaceKHR)> {
        unsafe {
            let entry = ash::Entry::load().context("load libvulkan (libvulkan.so.1)")?;

            let app_name = leak_cstr("arsa");
            let app_info: &'static vk::ApplicationInfo = Box::leak(Box::new(vk::ApplicationInfo {
                p_application_name: app_name.as_ptr(),
                application_version: 1,
                api_version: vk::make_api_version(0, 1, 3, 0),
                ..Default::default()
            }));
            let instance_ext_names = [
                leak_cstr("VK_KHR_surface"),
                leak_cstr("VK_KHR_wayland_surface"),
            ];
            let instance_ext_ptrs: &'static [*const c_char] = Box::leak(
                instance_ext_names
                    .iter()
                    .map(|c| c.as_ptr())
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            );
            let instance_ci: &'static vk::InstanceCreateInfo =
                Box::leak(Box::new(vk::InstanceCreateInfo {
                    p_application_info: app_info,
                    enabled_extension_count: instance_ext_ptrs.len() as u32,
                    pp_enabled_extension_names: instance_ext_ptrs.as_ptr(),
                    ..Default::default()
                }));
            let instance = entry
                .create_instance(instance_ci, None)
                .context("vkCreateInstance")?;
            let wayland_loader = ash::khr::wayland_surface::Instance::new(&entry, &instance);
            let surface = wayland_loader.create_wayland_surface(
                &vk::WaylandSurfaceCreateInfoKHR {
                    display: wl_display,
                    surface: wl_surface,
                    ..Default::default()
                },
                None,
            )?;
            let surface_loader = ash::khr::surface::Instance::new(&entry, &instance);

            let pds = instance.enumerate_physical_devices()?;
            if pds.is_empty() {
                bail!("no Vulkan physical devices");
            }
            let required = [
                "VK_KHR_external_memory_fd",
                "VK_KHR_external_semaphore_fd",
                "VK_EXT_external_memory_dma_buf",
                "VK_EXT_image_drm_format_modifier",
                "VK_KHR_dedicated_allocation",
                "VK_KHR_get_memory_requirements2",
                "VK_KHR_bind_memory2",
                "VK_KHR_swapchain",
            ];
            let mut chosen: Option<(vk::PhysicalDevice, u32)> = None;
            for pd in &pds {
                let exts = instance.enumerate_device_extension_properties(*pd)?;
                let missing: Vec<&str> = required
                    .iter()
                    .copied()
                    .filter(|n| !has_ext(&exts, n))
                    .collect();
                if !missing.is_empty() {
                    let props = instance.get_physical_device_properties(*pd);
                    let name = std::ffi::CStr::from_ptr(props.device_name.as_ptr()).to_string_lossy();
                    log::info!("[vkcore] skip {name}: missing {missing:?}");
                    continue;
                }
                let qfams = instance.get_physical_device_queue_family_properties(*pd);
                let qfam = qfams.iter().position(|q| {
                    q.queue_flags
                        .contains(vk::QueueFlags::COMPUTE | vk::QueueFlags::GRAPHICS)
                });
                let qfam = match qfam {
                    Some(q) => q,
                    None => continue,
                };
                let present = surface_loader.get_physical_device_surface_support(
                    *pd,
                    qfam as u32,
                    surface,
                )?;
                if !present {
                    continue;
                }
                chosen = Some((*pd, qfam as u32));
                break;
            }
            let (physical_device, queue_family) =
                chosen.context("no device with interop + swapchain + a present queue")?;

            let props = instance.get_physical_device_properties(physical_device);
            let api_version = props.api_version;
            let dev_name = std::ffi::CStr::from_ptr(props.device_name.as_ptr()).to_string_lossy();
            log::info!(
                "[vkcore] client device: {dev_name} (api {}.{}.{})",
                vk::api_version_major(api_version),
                vk::api_version_minor(api_version),
                vk::api_version_patch(api_version),
            );

            let feat11: &'static mut vk::PhysicalDeviceVulkan11Features =
                Box::leak(Box::new(vk::PhysicalDeviceVulkan11Features {
                    // Multi-planar video image views with aspect COLOR require
                    // an identity YCbCr conversion (Intel ANV enforces this).
                    sampler_ycbcr_conversion: vk::TRUE,
                    ..Default::default()
                }));
            let feat12: &'static mut vk::PhysicalDeviceVulkan12Features =
                Box::leak(Box::new(vk::PhysicalDeviceVulkan12Features {
                    storage_buffer8_bit_access: vk::TRUE,
                    shader_float16: vk::TRUE,
                    timeline_semaphore: vk::TRUE,
                    scalar_block_layout: vk::TRUE,
                    uniform_buffer_standard_layout: vk::TRUE,
                    ..Default::default()
                }));
            let feat13: &'static mut vk::PhysicalDeviceVulkan13Features =
                Box::leak(Box::new(vk::PhysicalDeviceVulkan13Features {
                    subgroup_size_control: vk::TRUE,
                    compute_full_subgroups: vk::TRUE,
                    synchronization2: vk::TRUE,
                    dynamic_rendering: vk::TRUE,
                    ..Default::default()
                }));
            let feat2: &'static mut vk::PhysicalDeviceFeatures2 =
                Box::leak(Box::new(vk::PhysicalDeviceFeatures2 {
                    features: vk::PhysicalDeviceFeatures {
                        shader_int16: vk::TRUE,
                        ..Default::default()
                    },
                    ..Default::default()
                }));
            feat13.p_next = feat12 as *mut _ as *mut c_void;
            feat12.p_next = feat11 as *mut _ as *mut c_void;
            feat2.p_next = feat13 as *mut _ as *mut c_void;

            let mut probe = vk::PhysicalDeviceFeatures2::default();
            let mut probe13 = vk::PhysicalDeviceVulkan13Features::default();
            let mut probe12 = vk::PhysicalDeviceVulkan12Features::default();
            probe.p_next = &mut probe13 as *mut _ as *mut c_void;
            probe13.p_next = &mut probe12 as *mut _ as *mut c_void;
            instance.get_physical_device_features2(physical_device, &mut probe);
            log::info!(
                "[vkcore] features: shaderInt16={} subgroupSizeControl={} storageBuffer8BitAccess={} shaderFloat16={} dynamicRendering={}",
                probe.features.shader_int16 == vk::TRUE,
                probe13.subgroup_size_control == vk::TRUE,
                probe12.storage_buffer8_bit_access == vk::TRUE,
                probe12.shader_float16 == vk::TRUE,
                probe13.dynamic_rendering == vk::TRUE,
            );
            if probe.features.shader_int16 != vk::TRUE
                || probe13.subgroup_size_control != vk::TRUE
                || probe13.dynamic_rendering != vk::TRUE
            {
                bail!("device lacks PyroWave/presenter required features (shaderInt16, subgroupSizeControl, dynamicRendering)");
            }

            let dev_exts = instance.enumerate_device_extension_properties(physical_device)?;
            let want_exts = [
                "VK_KHR_external_memory_fd",
                "VK_KHR_external_semaphore_fd",
                "VK_KHR_external_fence_fd",
                "VK_EXT_image_drm_format_modifier",
                "VK_EXT_external_memory_dma_buf",
                "VK_EXT_external_memory_host",
                "VK_KHR_dedicated_allocation",
                "VK_KHR_get_memory_requirements2",
                "VK_KHR_bind_memory2",
                "VK_KHR_swapchain",
            ];
            let mut ext_names: Vec<&'static CString> = Vec::new();
            for n in want_exts {
                if has_ext(&dev_exts, n) {
                    ext_names.push(leak_cstr(n));
                }
            }
            let ext_ptrs: &'static [*const c_char] = Box::leak(
                ext_names
                    .iter()
                    .map(|c| c.as_ptr())
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            );

            let priorities: &'static [f32] = Box::leak(Box::new([1.0f32]));
            let queue_ci: &'static vk::DeviceQueueCreateInfo =
                Box::leak(Box::new(vk::DeviceQueueCreateInfo {
                    queue_family_index: queue_family,
                    queue_count: 1,
                    p_queue_priorities: priorities.as_ptr(),
                    ..Default::default()
                }));
            let device_ci: &'static vk::DeviceCreateInfo = Box::leak(Box::new(vk::DeviceCreateInfo {
                p_next: feat2 as *mut _ as *mut c_void,
                queue_create_info_count: 1,
                p_queue_create_infos: queue_ci,
                enabled_extension_count: ext_ptrs.len() as u32,
                pp_enabled_extension_names: ext_ptrs.as_ptr(),
                p_enabled_features: std::ptr::null(),
                ..Default::default()
            }));
            let device = instance
                .create_device(physical_device, device_ci, None)
                .context("vkCreateDevice")?;
            let queue = device.get_device_queue(queue_family, 0);
            let command_pool = device.create_command_pool(
                &vk::CommandPoolCreateInfo {
                    flags: vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER,
                    queue_family_index: queue_family,
                    ..Default::default()
                },
                None,
            )?;
            log::info!(
                "[vkcore] client queue family {queue_family}; {} extensions enabled",
                ext_ptrs.len()
            );
            Ok((
                VkCore {
                    entry,
                    instance,
                    physical_device,
                    device,
                    queue,
                    queue_family,
                    command_pool,
                    api_version,
                    synchronization2: probe13.synchronization2 == vk::TRUE,
                    shader_storage_image_extended_formats:
                        probe.features.shader_storage_image_extended_formats == vk::TRUE,
                    video_info: None,
                    instance_ci,
                    device_ci,
                },
                surface,
            ))
        }
    }

    /// Client-side variant of [`VkCore::new_with_video`]: a Wayland surface
    /// device that also has Vulkan Video queues, so the presenter, PyroWave,
    /// lossless path and hardware decoder can share one `VkDevice`.
    ///
    /// The returned surface is owned by the caller, as with
    /// [`VkCore::new_client`].
    pub fn new_client_with_video(
        wl_display: *mut c_void,
        wl_surface: *mut c_void,
    ) -> Result<(Self, vk::SurfaceKHR)> {
        unsafe {
            let entry = ash::Entry::load().context("load libvulkan (libvulkan.so.1)")?;

            let app_name = leak_cstr("arsa");
            let app_info: &'static vk::ApplicationInfo = Box::leak(Box::new(vk::ApplicationInfo {
                p_application_name: app_name.as_ptr(),
                application_version: 1,
                api_version: vk::make_api_version(0, 1, 3, 0),
                ..Default::default()
            }));
            let instance_ext_names = [
                leak_cstr("VK_KHR_surface"),
                leak_cstr("VK_KHR_wayland_surface"),
            ];
            let instance_ext_ptrs: &'static [*const c_char] = Box::leak(
                instance_ext_names
                    .iter()
                    .map(|c| c.as_ptr())
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            );
            let instance_ci: &'static vk::InstanceCreateInfo =
                Box::leak(Box::new(vk::InstanceCreateInfo {
                    p_application_info: app_info,
                    enabled_extension_count: instance_ext_ptrs.len() as u32,
                    pp_enabled_extension_names: instance_ext_ptrs.as_ptr(),
                    ..Default::default()
                }));
            let instance = entry
                .create_instance(instance_ci, None)
                .context("vkCreateInstance")?;
            let wayland_loader = ash::khr::wayland_surface::Instance::new(&entry, &instance);
            let surface = wayland_loader.create_wayland_surface(
                &vk::WaylandSurfaceCreateInfoKHR {
                    display: wl_display,
                    surface: wl_surface,
                    ..Default::default()
                },
                None,
            )?;
            let surface_loader = ash::khr::surface::Instance::new(&entry, &instance);

            let pds = instance.enumerate_physical_devices()?;
            if pds.is_empty() {
                bail!("no Vulkan physical devices");
            }
            let required = [
                "VK_KHR_external_memory_fd",
                "VK_KHR_external_semaphore_fd",
                "VK_EXT_external_memory_dma_buf",
                "VK_EXT_image_drm_format_modifier",
                "VK_KHR_dedicated_allocation",
                "VK_KHR_get_memory_requirements2",
                "VK_KHR_bind_memory2",
                "VK_KHR_swapchain",
            ];
            let mut chosen: Option<(vk::PhysicalDevice, u32, video::VideoDeviceInfo)> = None;
            for pd in &pds {
                let exts = instance.enumerate_device_extension_properties(*pd)?;
                let missing: Vec<&str> = required
                    .iter()
                    .copied()
                    .filter(|n| !has_ext(&exts, n))
                    .collect();
                if !missing.is_empty() {
                    let props = instance.get_physical_device_properties(*pd);
                    let name = std::ffi::CStr::from_ptr(props.device_name.as_ptr()).to_string_lossy();
                    log::info!("[vkcore] skip {name}: missing {missing:?}");
                    continue;
                }
                let video_info = match video::select_device_client(&instance, *pd)? {
                    Some(info) => info,
                    None => {
                        let props = instance.get_physical_device_properties(*pd);
                        let name =
                            std::ffi::CStr::from_ptr(props.device_name.as_ptr()).to_string_lossy();
                        log::info!("[vkcore] skip {name}: no usable Vulkan Video queue");
                        continue;
                    }
                };
                let qfams = instance.get_physical_device_queue_family_properties(*pd);
                let qfam = qfams.iter().position(|q| {
                    q.queue_flags
                        .contains(vk::QueueFlags::COMPUTE | vk::QueueFlags::GRAPHICS)
                });
                let qfam = match qfam {
                    Some(q) => q,
                    None => continue,
                };
                let present = surface_loader.get_physical_device_surface_support(
                    *pd,
                    qfam as u32,
                    surface,
                )?;
                if !present {
                    continue;
                }
                chosen = Some((*pd, qfam as u32, video_info));
                break;
            }
            let (physical_device, queue_family, video_info) = chosen.context(
                "no device with interop + swapchain + a present queue + Vulkan Video",
            )?;

            let props = instance.get_physical_device_properties(physical_device);
            let api_version = props.api_version;
            let dev_name = std::ffi::CStr::from_ptr(props.device_name.as_ptr()).to_string_lossy();
            log::info!(
                "[vkcore] client video device: {dev_name} (api {}.{}.{}), decode family {:?}, encode family {:?}",
                vk::api_version_major(api_version),
                vk::api_version_minor(api_version),
                vk::api_version_patch(api_version),
                video_info.decode_family,
                video_info.encode_family,
            );

            let av1_features: &'static mut video::PhysicalDeviceVideoEncodeAV1FeaturesKHR =
                Box::leak(Box::new(video::PhysicalDeviceVideoEncodeAV1FeaturesKHR::default()));
            let feat11: &'static mut vk::PhysicalDeviceVulkan11Features =
                Box::leak(Box::new(vk::PhysicalDeviceVulkan11Features {
                    // Multi-planar video image views with aspect COLOR require
                    // an identity YCbCr conversion (Intel ANV enforces this).
                    sampler_ycbcr_conversion: vk::TRUE,
                    ..Default::default()
                }));
            let feat12: &'static mut vk::PhysicalDeviceVulkan12Features =
                Box::leak(Box::new(vk::PhysicalDeviceVulkan12Features {
                    storage_buffer8_bit_access: vk::TRUE,
                    shader_float16: vk::TRUE,
                    timeline_semaphore: vk::TRUE,
                    scalar_block_layout: vk::TRUE,
                    uniform_buffer_standard_layout: vk::TRUE,
                    ..Default::default()
                }));
            let feat13: &'static mut vk::PhysicalDeviceVulkan13Features =
                Box::leak(Box::new(vk::PhysicalDeviceVulkan13Features {
                    subgroup_size_control: vk::TRUE,
                    compute_full_subgroups: vk::TRUE,
                    synchronization2: vk::TRUE,
                    dynamic_rendering: vk::TRUE,
                    ..Default::default()
                }));
            let feat2: &'static mut vk::PhysicalDeviceFeatures2 =
                Box::leak(Box::new(vk::PhysicalDeviceFeatures2 {
                    features: vk::PhysicalDeviceFeatures {
                        shader_int16: vk::TRUE,
                        ..Default::default()
                    },
                    ..Default::default()
                }));

            let mut probe = vk::PhysicalDeviceFeatures2::default();
            let mut probe13 = vk::PhysicalDeviceVulkan13Features::default();
            let mut probe_av1 = video::PhysicalDeviceVideoEncodeAV1FeaturesKHR::default();
            probe.p_next = &mut probe13 as *mut _ as *mut c_void;
            probe13.p_next = &mut probe_av1 as *mut _ as *mut c_void;
            instance.get_physical_device_features2(physical_device, &mut probe);
            log::info!(
                "[vkcore] client video features: shaderInt16={} subgroupSizeControl={} synchronization2={} dynamicRendering={} av1Encode={} storageImageExtendedFormats={}",
                probe.features.shader_int16 == vk::TRUE,
                probe13.subgroup_size_control == vk::TRUE,
                probe13.synchronization2 == vk::TRUE,
                probe13.dynamic_rendering == vk::TRUE,
                probe_av1.video_encode_av1 == vk::TRUE,
                probe.features.shader_storage_image_extended_formats == vk::TRUE,
            );
            if probe.features.shader_int16 != vk::TRUE
                || probe13.subgroup_size_control != vk::TRUE
                || probe13.dynamic_rendering != vk::TRUE
            {
                bail!("device lacks PyroWave/presenter required features (shaderInt16, subgroupSizeControl, dynamicRendering)");
            }
            if probe13.synchronization2 != vk::TRUE {
                bail!("device lacks synchronization2, required for Vulkan Video barriers");
            }
            if video_info.caps.av1_encode && probe_av1.video_encode_av1 != vk::TRUE {
                bail!("device advertises AV1 encode without the required feature");
            }

            if probe.features.shader_storage_image_extended_formats == vk::TRUE {
                feat2.features.shader_storage_image_extended_formats = vk::TRUE;
            }
            if video_info.caps.av1_encode {
                av1_features.video_encode_av1 = vk::TRUE;
            }
            feat13.p_next = feat12 as *mut _ as *mut c_void;
            feat12.p_next = feat11 as *mut _ as *mut c_void;
            if video_info.caps.av1_encode {
                av1_features.p_next = feat13 as *mut _ as *mut c_void;
                feat2.p_next = av1_features as *mut _ as *mut c_void;
            } else {
                feat2.p_next = feat13 as *mut _ as *mut c_void;
            }

            let dev_exts = instance.enumerate_device_extension_properties(physical_device)?;
            let mut want_exts = vec![
                "VK_KHR_external_memory_fd",
                "VK_KHR_external_semaphore_fd",
                "VK_KHR_external_fence_fd",
                "VK_EXT_image_drm_format_modifier",
                "VK_EXT_external_memory_dma_buf",
                "VK_EXT_external_memory_host",
                "VK_KHR_dedicated_allocation",
                "VK_KHR_get_memory_requirements2",
                "VK_KHR_bind_memory2",
                "VK_KHR_swapchain",
            ];
            want_exts.extend(video::enabled_extensions(&video_info));
            let mut ext_names: Vec<&'static CString> = Vec::new();
            for n in want_exts {
                if has_ext(&dev_exts, n) {
                    ext_names.push(leak_cstr(n));
                } else if n.starts_with("VK_KHR_video") {
                    bail!("device advertised {n} but it is missing from the extension list");
                }
            }
            let ext_ptrs: &'static [*const c_char] = Box::leak(
                ext_names
                    .iter()
                    .map(|c| c.as_ptr())
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            );

            let priorities: &'static [f32] = Box::leak(Box::new([1.0f32]));
            let mut families = vec![queue_family];
            if let Some(f) = video_info.decode_family {
                families.push(f);
            }
            if let Some(f) = video_info.encode_family {
                families.push(f);
            }
            families.sort_unstable();
            families.dedup();
            let queue_cis: &'static [vk::DeviceQueueCreateInfo] = Box::leak(Box::new(
                families
                    .iter()
                    .map(|&family| vk::DeviceQueueCreateInfo {
                        queue_family_index: family,
                        queue_count: 1,
                        p_queue_priorities: priorities.as_ptr(),
                        ..Default::default()
                    })
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            ));
            let device_ci: &'static vk::DeviceCreateInfo = Box::leak(Box::new(vk::DeviceCreateInfo {
                p_next: feat2 as *mut _ as *mut c_void,
                queue_create_info_count: queue_cis.len() as u32,
                p_queue_create_infos: queue_cis.as_ptr(),
                enabled_extension_count: ext_ptrs.len() as u32,
                pp_enabled_extension_names: ext_ptrs.as_ptr(),
                p_enabled_features: std::ptr::null(),
                ..Default::default()
            }));
            let device = instance
                .create_device(physical_device, device_ci, None)
                .context("vkCreateDevice with video extensions/queues")?;
            let queue = device.get_device_queue(queue_family, 0);
            let command_pool = device.create_command_pool(
                &vk::CommandPoolCreateInfo {
                    flags: vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER,
                    queue_family_index: queue_family,
                    ..Default::default()
                },
                None,
            )?;
            log::info!(
                "[vkcore] client video queues: decode={:?} encode={:?}; {} extensions enabled",
                video_info.decode_family,
                video_info.encode_family,
                ext_ptrs.len()
            );
            Ok((
                VkCore {
                    entry,
                    instance,
                    physical_device,
                    device,
                    queue,
                    queue_family,
                    command_pool,
                    api_version,
                    synchronization2: true,
                    shader_storage_image_extended_formats:
                        probe.features.shader_storage_image_extended_formats == vk::TRUE,
                    video_info: Some(video_info),
                    instance_ci,
                    device_ci,
                },
                surface,
            ))
        }
    }

    pub fn new() -> Result<Self> {
        unsafe {
            let entry = ash::Entry::load().context("load libvulkan (libvulkan.so.1)")?;

            // ---- instance ----
            let app_name = leak_cstr("arsa");
            let app_info: &'static vk::ApplicationInfo = Box::leak(Box::new(vk::ApplicationInfo {
                p_application_name: app_name.as_ptr(),
                application_version: 1,
                api_version: vk::make_api_version(0, 1, 3, 0),
                ..Default::default()
            }));
            let instance_ci: &'static vk::InstanceCreateInfo =
                Box::leak(Box::new(vk::InstanceCreateInfo {
                    p_application_info: app_info,
                    ..Default::default()
                }));
            let instance = entry
                .create_instance(instance_ci, None)
                .context("vkCreateInstance")?;

            // ---- physical device ----
            let pds = instance.enumerate_physical_devices()?;
            if pds.is_empty() {
                bail!("no Vulkan physical devices");
            }
            let required = [
                "VK_KHR_external_memory_fd",
                "VK_KHR_external_semaphore_fd",
                "VK_EXT_external_memory_dma_buf",
                "VK_EXT_image_drm_format_modifier",
                "VK_KHR_dedicated_allocation",
                "VK_KHR_get_memory_requirements2",
                "VK_KHR_bind_memory2",
            ];
            let mut chosen: Option<vk::PhysicalDevice> = None;
            for pd in &pds {
                let exts = instance.enumerate_device_extension_properties(*pd)?;
                let missing: Vec<&str> = required
                    .iter()
                    .copied()
                    .filter(|n| !has_ext(&exts, n))
                    .collect();
                if missing.is_empty() {
                    chosen = Some(*pd);
                    break;
                }
                let props = instance.get_physical_device_properties(*pd);
                let name = std::ffi::CStr::from_ptr(props.device_name.as_ptr()).to_string_lossy();
                log::info!("[vkcore] skip {name}: missing {missing:?}");
            }
            let physical_device = chosen.context("no device with the required interop extensions")?;

            let props = instance.get_physical_device_properties(physical_device);
            let api_version = props.api_version;
            let dev_name = std::ffi::CStr::from_ptr(props.device_name.as_ptr()).to_string_lossy();
            log::info!(
                "[vkcore] device: {dev_name} (api {}.{}.{})",
                vk::api_version_major(api_version),
                vk::api_version_minor(api_version),
                vk::api_version_patch(api_version),
            );

            // ---- features PyroWave requires ----
            let feat11: &'static mut vk::PhysicalDeviceVulkan11Features =
                Box::leak(Box::new(vk::PhysicalDeviceVulkan11Features {
                    // Multi-planar video image views with aspect COLOR require
                    // an identity YCbCr conversion (Intel ANV enforces this).
                    sampler_ycbcr_conversion: vk::TRUE,
                    ..Default::default()
                }));
            let feat12: &'static mut vk::PhysicalDeviceVulkan12Features =
                Box::leak(Box::new(vk::PhysicalDeviceVulkan12Features {
                    storage_buffer8_bit_access: vk::TRUE,
                    shader_float16: vk::TRUE,
                    timeline_semaphore: vk::TRUE,
                    scalar_block_layout: vk::TRUE,
                    uniform_buffer_standard_layout: vk::TRUE,
                    ..Default::default()
                }));
            let feat13: &'static mut vk::PhysicalDeviceVulkan13Features =
                Box::leak(Box::new(vk::PhysicalDeviceVulkan13Features {
                    subgroup_size_control: vk::TRUE,
                    compute_full_subgroups: vk::TRUE,
                    synchronization2: vk::TRUE,
                    dynamic_rendering: vk::TRUE,
                    ..Default::default()
                }));
            let feat2: &'static mut vk::PhysicalDeviceFeatures2 =
                Box::leak(Box::new(vk::PhysicalDeviceFeatures2 {
                    features: vk::PhysicalDeviceFeatures {
                        shader_int16: vk::TRUE,
                        ..Default::default()
                    },
                    ..Default::default()
                }));
            // chain: feat2 -> feat13 -> feat12 -> feat11
            feat13.p_next = feat12 as *mut _ as *mut c_void;
            feat12.p_next = feat11 as *mut _ as *mut c_void;
            feat2.p_next = feat13 as *mut _ as *mut c_void;

            // query what the device actually supports before asking
            let mut probe = vk::PhysicalDeviceFeatures2::default();
            let mut probe13 = vk::PhysicalDeviceVulkan13Features::default();
            let mut probe12 = vk::PhysicalDeviceVulkan12Features::default();
            probe.p_next = &mut probe13 as *mut _ as *mut c_void;
            probe13.p_next = &mut probe12 as *mut _ as *mut c_void;
            instance.get_physical_device_features2(physical_device, &mut probe);
            log::info!(
                "[vkcore] features: shaderInt16={} subgroupSizeControl={} storageBuffer8BitAccess={} shaderFloat16={}",
                probe.features.shader_int16 == vk::TRUE,
                probe13.subgroup_size_control == vk::TRUE,
                probe12.storage_buffer8_bit_access == vk::TRUE,
                probe12.shader_float16 == vk::TRUE,
            );
            if probe.features.shader_int16 != vk::TRUE || probe13.subgroup_size_control != vk::TRUE {
                bail!("device lacks PyroWave's required features");
            }

            // ---- device ----
            let dev_exts = instance.enumerate_device_extension_properties(physical_device)?;
            let want_exts = [
                "VK_KHR_external_memory_fd",
                "VK_KHR_external_semaphore_fd",
                "VK_KHR_external_fence_fd",
                "VK_EXT_image_drm_format_modifier",
                "VK_EXT_external_memory_dma_buf",
                "VK_EXT_external_memory_host",
                "VK_KHR_dedicated_allocation",
                "VK_KHR_get_memory_requirements2",
                "VK_KHR_bind_memory2",
            ];
            let mut ext_names: Vec<&'static CString> = Vec::new();
            for n in want_exts {
                if has_ext(&dev_exts, n) {
                    ext_names.push(leak_cstr(n));
                }
            }
            let ext_ptrs: &'static [*const c_char] = Box::leak(
                ext_names
                    .iter()
                    .map(|c| c.as_ptr())
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            );

            let qfams = instance.get_physical_device_queue_family_properties(physical_device);
            let queue_family = qfams
                .iter()
                .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE | vk::QueueFlags::GRAPHICS))
                .or_else(|| qfams.iter().position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE)))
                .context("no compute queue family")? as u32;

            let priorities: &'static [f32] = Box::leak(Box::new([1.0f32]));
            let queue_ci: &'static vk::DeviceQueueCreateInfo =
                Box::leak(Box::new(vk::DeviceQueueCreateInfo {
                    queue_family_index: queue_family,
                    queue_count: 1,
                    p_queue_priorities: priorities.as_ptr(),
                    ..Default::default()
                }));

            let device_ci: &'static vk::DeviceCreateInfo = Box::leak(Box::new(vk::DeviceCreateInfo {
                p_next: feat2 as *mut _ as *mut c_void,
                queue_create_info_count: 1,
                p_queue_create_infos: queue_ci,
                enabled_extension_count: ext_ptrs.len() as u32,
                pp_enabled_extension_names: ext_ptrs.as_ptr(),
                p_enabled_features: std::ptr::null(),
                ..Default::default()
            }));
            let device = instance
                .create_device(physical_device, device_ci, None)
                .context("vkCreateDevice")?;
            let queue = device.get_device_queue(queue_family, 0);

            let command_pool = device.create_command_pool(
                &vk::CommandPoolCreateInfo {
                    flags: vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER,
                    queue_family_index: queue_family,
                    ..Default::default()
                },
                None,
            )?;

            log::info!(
                "[vkcore] queue family {queue_family}; {} interop extensions enabled",
                ext_ptrs.len()
            );

            Ok(VkCore {
                entry,
                instance,
                physical_device,
                device,
                queue,
                queue_family,
                command_pool,
                api_version,
                synchronization2: probe13.synchronization2 == vk::TRUE,
                shader_storage_image_extended_formats:
                    probe.features.shader_storage_image_extended_formats == vk::TRUE,
                video_info: None,
                instance_ci,
                device_ci,
            })
        }
    }

    /// Create a headless Vulkan device that also enables Vulkan Video when the
    /// selected physical device supports it.
    ///
    /// Unlike [`VkCore::new`] this requires a device with the interop
    /// extensions, a compute/graphics queue **and** at least one Vulkan Video
    /// decode or encode queue family. All codec extensions supported by the
    /// selected video queues are enabled, together with `synchronization2` and
    /// the AV1 encode feature when present. The returned core can be passed to
    /// `rdma_display_vkvideo::VideoContext::from_core`.
    pub fn new_with_video() -> Result<Self> {
        unsafe {
            let entry = ash::Entry::load().context("load libvulkan (libvulkan.so.1)")?;

            // ---- instance ----
            let app_name = leak_cstr("arsa");
            let app_info: &'static vk::ApplicationInfo = Box::leak(Box::new(vk::ApplicationInfo {
                p_application_name: app_name.as_ptr(),
                application_version: 1,
                api_version: vk::make_api_version(0, 1, 3, 0),
                ..Default::default()
            }));
            let instance_ci: &'static vk::InstanceCreateInfo =
                Box::leak(Box::new(vk::InstanceCreateInfo {
                    p_application_info: app_info,
                    ..Default::default()
                }));
            let instance = entry
                .create_instance(instance_ci, None)
                .context("vkCreateInstance")?;

            // ---- physical device ----
            let pds = instance.enumerate_physical_devices()?;
            if pds.is_empty() {
                bail!("no Vulkan physical devices");
            }
            let required = [
                "VK_KHR_external_memory_fd",
                "VK_KHR_external_semaphore_fd",
                "VK_EXT_external_memory_dma_buf",
                "VK_EXT_image_drm_format_modifier",
                "VK_KHR_dedicated_allocation",
                "VK_KHR_get_memory_requirements2",
                "VK_KHR_bind_memory2",
            ];
            let mut chosen: Option<(vk::PhysicalDevice, u32, video::VideoDeviceInfo)> = None;
            for pd in &pds {
                let exts = instance.enumerate_device_extension_properties(*pd)?;
                let missing: Vec<&str> = required
                    .iter()
                    .copied()
                    .filter(|n| !has_ext(&exts, n))
                    .collect();
                if !missing.is_empty() {
                    let props = instance.get_physical_device_properties(*pd);
                    let name = std::ffi::CStr::from_ptr(props.device_name.as_ptr()).to_string_lossy();
                    log::info!("[vkcore] skip {name}: missing {missing:?}");
                    continue;
                }
                let video_info = match video::select_device(&instance, *pd)? {
                    Some(info) => info,
                    None => {
                        let props = instance.get_physical_device_properties(*pd);
                        let name =
                            std::ffi::CStr::from_ptr(props.device_name.as_ptr()).to_string_lossy();
                        log::info!("[vkcore] skip {name}: no usable Vulkan Video queue");
                        continue;
                    }
                };
                let qfams = instance.get_physical_device_queue_family_properties(*pd);
                let queue_family = qfams
                    .iter()
                    .position(|q| {
                        q.queue_flags
                            .contains(vk::QueueFlags::COMPUTE | vk::QueueFlags::GRAPHICS)
                    })
                    .or_else(|| {
                        qfams
                            .iter()
                            .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
                    });
                let Some(queue_family) = queue_family else {
                    continue;
                };
                chosen = Some((*pd, queue_family as u32, video_info));
                break;
            }
            let (physical_device, queue_family, video_info) = chosen.context(
                "no device with interop extensions, a compute/graphics queue and Vulkan Video",
            )?;

            let props = instance.get_physical_device_properties(physical_device);
            let api_version = props.api_version;
            let dev_name = std::ffi::CStr::from_ptr(props.device_name.as_ptr()).to_string_lossy();
            log::info!(
                "[vkcore] video device: {dev_name} (api {}.{}.{}), decode family {:?}, encode family {:?}",
                vk::api_version_major(api_version),
                vk::api_version_minor(api_version),
                vk::api_version_patch(api_version),
                video_info.decode_family,
                video_info.encode_family,
            );

            // ---- features: PyroWave + Vulkan Video ----
            let av1_features: &'static mut video::PhysicalDeviceVideoEncodeAV1FeaturesKHR =
                Box::leak(Box::new(video::PhysicalDeviceVideoEncodeAV1FeaturesKHR::default()));
            let feat11: &'static mut vk::PhysicalDeviceVulkan11Features =
                Box::leak(Box::new(vk::PhysicalDeviceVulkan11Features {
                    // Multi-planar video image views with aspect COLOR require
                    // an identity YCbCr conversion (Intel ANV enforces this).
                    sampler_ycbcr_conversion: vk::TRUE,
                    ..Default::default()
                }));
            let feat12: &'static mut vk::PhysicalDeviceVulkan12Features =
                Box::leak(Box::new(vk::PhysicalDeviceVulkan12Features {
                    storage_buffer8_bit_access: vk::TRUE,
                    shader_float16: vk::TRUE,
                    timeline_semaphore: vk::TRUE,
                    scalar_block_layout: vk::TRUE,
                    uniform_buffer_standard_layout: vk::TRUE,
                    ..Default::default()
                }));
            let feat13: &'static mut vk::PhysicalDeviceVulkan13Features =
                Box::leak(Box::new(vk::PhysicalDeviceVulkan13Features {
                    subgroup_size_control: vk::TRUE,
                    compute_full_subgroups: vk::TRUE,
                    synchronization2: vk::TRUE,
                    dynamic_rendering: vk::TRUE,
                    ..Default::default()
                }));
            let feat2: &'static mut vk::PhysicalDeviceFeatures2 =
                Box::leak(Box::new(vk::PhysicalDeviceFeatures2 {
                    features: vk::PhysicalDeviceFeatures {
                        shader_int16: vk::TRUE,
                        ..Default::default()
                    },
                    ..Default::default()
                }));

            // Probe before asking, including the AV1 encode feature that ash
            // 0.38 does not know about.
            let mut probe = vk::PhysicalDeviceFeatures2::default();
            let mut probe13 = vk::PhysicalDeviceVulkan13Features::default();
            let mut probe_av1 = video::PhysicalDeviceVideoEncodeAV1FeaturesKHR::default();
            probe.p_next = &mut probe13 as *mut _ as *mut c_void;
            probe13.p_next = &mut probe_av1 as *mut _ as *mut c_void;
            instance.get_physical_device_features2(physical_device, &mut probe);
            log::info!(
                "[vkcore] video features: shaderInt16={} subgroupSizeControl={} synchronization2={} av1Encode={} storageImageExtendedFormats={}",
                probe.features.shader_int16 == vk::TRUE,
                probe13.subgroup_size_control == vk::TRUE,
                probe13.synchronization2 == vk::TRUE,
                probe_av1.video_encode_av1 == vk::TRUE,
                probe.features.shader_storage_image_extended_formats == vk::TRUE,
            );
            if probe.features.shader_int16 != vk::TRUE
                || probe13.subgroup_size_control != vk::TRUE
            {
                bail!("device lacks PyroWave's required features");
            }
            if probe13.synchronization2 != vk::TRUE {
                bail!("device lacks synchronization2, required for Vulkan Video barriers");
            }
            if video_info.caps.av1_encode && probe_av1.video_encode_av1 != vk::TRUE {
                bail!("device advertises AV1 encode without the required feature");
            }
            if probe.features.shader_storage_image_extended_formats == vk::TRUE {
                feat2.features.shader_storage_image_extended_formats = vk::TRUE;
            }

            if video_info.caps.av1_encode {
                av1_features.video_encode_av1 = vk::TRUE;
            }
            feat13.p_next = feat12 as *mut _ as *mut c_void;
            feat12.p_next = feat11 as *mut _ as *mut c_void;
            if video_info.caps.av1_encode {
                av1_features.p_next = feat13 as *mut _ as *mut c_void;
                feat2.p_next = av1_features as *mut _ as *mut c_void;
            } else {
                feat2.p_next = feat13 as *mut _ as *mut c_void;
            }

            // ---- device extensions ----
            let dev_exts = instance.enumerate_device_extension_properties(physical_device)?;
            let mut want_exts = vec![
                "VK_KHR_external_memory_fd",
                "VK_KHR_external_semaphore_fd",
                "VK_KHR_external_fence_fd",
                "VK_EXT_image_drm_format_modifier",
                "VK_EXT_external_memory_dma_buf",
                "VK_EXT_external_memory_host",
                "VK_KHR_dedicated_allocation",
                "VK_KHR_get_memory_requirements2",
                "VK_KHR_bind_memory2",
            ];
            want_exts.extend(video::enabled_extensions(&video_info));
            let mut ext_names: Vec<&'static CString> = Vec::new();
            for n in want_exts {
                if has_ext(&dev_exts, n) {
                    ext_names.push(leak_cstr(n));
                } else if n.starts_with("VK_KHR_video") {
                    bail!("device advertised {n} but it is missing from the extension list");
                }
            }
            let ext_ptrs: &'static [*const c_char] = Box::leak(
                ext_names
                    .iter()
                    .map(|c| c.as_ptr())
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            );

            // ---- queues: main compute/graphics + video decode/encode ----
            let priorities: &'static [f32] = Box::leak(Box::new([1.0f32]));
            let mut families = vec![queue_family];
            if let Some(f) = video_info.decode_family {
                families.push(f);
            }
            if let Some(f) = video_info.encode_family {
                families.push(f);
            }
            families.sort_unstable();
            families.dedup();
            let queue_cis: &'static [vk::DeviceQueueCreateInfo] =
                Box::leak(Box::new(
                    families
                        .iter()
                        .map(|&family| vk::DeviceQueueCreateInfo {
                            queue_family_index: family,
                            queue_count: 1,
                            p_queue_priorities: priorities.as_ptr(),
                            ..Default::default()
                        })
                        .collect::<Vec<_>>()
                        .into_boxed_slice(),
                ));

            let device_ci: &'static vk::DeviceCreateInfo = Box::leak(Box::new(vk::DeviceCreateInfo {
                p_next: feat2 as *mut _ as *mut c_void,
                queue_create_info_count: queue_cis.len() as u32,
                p_queue_create_infos: queue_cis.as_ptr(),
                enabled_extension_count: ext_ptrs.len() as u32,
                pp_enabled_extension_names: ext_ptrs.as_ptr(),
                p_enabled_features: std::ptr::null(),
                ..Default::default()
            }));
            let device = instance
                .create_device(physical_device, device_ci, None)
                .context("vkCreateDevice with video extensions/queues")?;
            let queue = device.get_device_queue(queue_family, 0);
            let command_pool = device.create_command_pool(
                &vk::CommandPoolCreateInfo {
                    flags: vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER,
                    queue_family_index: queue_family,
                    ..Default::default()
                },
                None,
            )?;

            log::info!(
                "[vkcore] video queues: decode={:?} encode={:?}; {} extensions enabled",
                video_info.decode_family,
                video_info.encode_family,
                ext_ptrs.len()
            );

            Ok(VkCore {
                entry,
                instance,
                physical_device,
                device,
                queue,
                queue_family,
                command_pool,
                api_version,
                synchronization2: true,
                shader_storage_image_extended_formats:
                    probe.features.shader_storage_image_extended_formats == vk::TRUE,
                video_info: Some(video_info),
                instance_ci,
                device_ci,
            })
        }
    }

    /// Wait for the device to go idle (used to await PyroWave's async GPU work).
    pub fn device_wait_idle(&self) -> Result<()> {
        unsafe { Ok(self.device.device_wait_idle()?) }
    }

    /// Run `record` on the compute queue and wait for it to complete.
    pub fn one_shot<F: FnOnce(vk::CommandBuffer)>(&self, record: F) -> Result<()> {
        self.one_shot_result(|cb| {
            record(cb);
            Ok(())
        })
    }

    /// Fallible variant of [`one_shot`](Self::one_shot), used by the lossless
    /// decoder to record a compute dispatch that may reject a malformed header.
    pub fn one_shot_result<F: FnOnce(vk::CommandBuffer) -> Result<()>>(
        &self,
        record: F,
    ) -> Result<()> {
        unsafe {
            let cb = self.device.allocate_command_buffers(&vk::CommandBufferAllocateInfo {
                command_pool: self.command_pool,
                level: vk::CommandBufferLevel::PRIMARY,
                command_buffer_count: 1,
                ..Default::default()
            })?[0];
            self.device.begin_command_buffer(
                cb,
                &vk::CommandBufferBeginInfo {
                    flags: vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT,
                    ..Default::default()
                },
            )?;
            if let Err(e) = record(cb) {
                self.device.free_command_buffers(self.command_pool, &[cb]);
                return Err(e);
            }
            self.device.end_command_buffer(cb)?;
            let fence = self.device.create_fence(&vk::FenceCreateInfo::default(), None)?;
            let cbs = [cb];
            let submit = vk::SubmitInfo {
                command_buffer_count: 1,
                p_command_buffers: cbs.as_ptr(),
                ..Default::default()
            };
            self.device.queue_submit(self.queue, &[submit], fence)?;
            self.device.wait_for_fences(&[fence], true, u64::MAX)?;
            self.device.destroy_fence(fence, None);
            self.device.free_command_buffers(self.command_pool, &cbs);
        }
        Ok(())
    }

    /// A host-visible, host-coherent buffer. `cpu()` is the mapped pointer the
    /// RDMA layer registers (same pattern as the existing PBO staging).
    pub fn host_buffer(&self, size: u64) -> Result<HostBuffer> {
        unsafe {
            let buffer = self.device.create_buffer(
                &vk::BufferCreateInfo {
                    size,
                    usage: vk::BufferUsageFlags::TRANSFER_DST
                        | vk::BufferUsageFlags::TRANSFER_SRC
                        | vk::BufferUsageFlags::STORAGE_BUFFER,
                    sharing_mode: vk::SharingMode::EXCLUSIVE,
                    ..Default::default()
                },
                None,
            )?;
            let req = self.device.get_buffer_memory_requirements(buffer);
            let mt = self.find_memory_type(
                req.memory_type_bits,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )?;
            let memory = self.device.allocate_memory(
                &vk::MemoryAllocateInfo {
                    allocation_size: req.size,
                    memory_type_index: mt,
                    ..Default::default()
                },
                None,
            )?;
            self.device.bind_buffer_memory(buffer, memory, 0)?;
            let ptr = self.device.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())?;
            Ok(HostBuffer {
                buffer,
                memory,
                ptr: ptr as *mut u8,
                size,
            })
        }
    }

    pub fn find_memory_type(
        &self,
        bits: u32,
        want: vk::MemoryPropertyFlags,
    ) -> Result<u32> {
        unsafe {
            let mp = self.instance.get_physical_device_memory_properties(self.physical_device);
            for i in 0..mp.memory_type_count {
                if bits & (1 << i) != 0 && mp.memory_types[i as usize].property_flags.contains(want) {
                    return Ok(i);
                }
            }
            bail!("no memory type for bits=0x{bits:x} want={want:?}");
        }
    }
}

pub struct HostBuffer {
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub ptr: *mut u8,
    pub size: u64,
}

/// A VkBuffer over externally-owned host memory imported with
/// `VK_EXT_external_memory_host`. The RDMA receive slots use this on the client
/// raw path so the GPU copy reads the slot directly (no host memcpy).
pub struct ImportedHostBuffer {
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    /// Offset of the caller's pointer inside the page-aligned imported range.
    pub base_offset: u64,
    pub size: u64,
}

/// A device-local VkBuffer whose memory can be exported as a dma-buf. The
/// server registers the fd with `ibv_reg_dmabuf_mr`, so the NIC reads coded
/// GPU memory directly. Destroy with the device when no registration or GPU
/// work references it.
pub struct GpuBuffer {
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub size: u64,
}

impl VkCore {
    /// A device-local buffer whose memory is exportable as a dma-buf. This is
    /// the coded-output side of the RDMA zero-copy path (lossless compute
    /// writes it, the NIC reads it).
    pub fn create_exportable_buffer(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
    ) -> Result<GpuBuffer> {
        if size == 0 {
            bail!("zero-sized exportable buffer");
        }
        if !self.has_device_ext("VK_EXT_external_memory_dma_buf") {
            bail!("device lacks VK_EXT_external_memory_dma_buf: cannot export a GPU buffer");
        }
        unsafe {
            let mut ext = vk::ExternalMemoryBufferCreateInfo {
                handle_types: vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT,
                ..Default::default()
            };
            let ci = vk::BufferCreateInfo {
                p_next: &mut ext as *mut _ as *mut std::ffi::c_void,
                size,
                usage,
                sharing_mode: vk::SharingMode::EXCLUSIVE,
                ..Default::default()
            };
            let buffer = self.device.create_buffer(&ci, None)?;
            let req = self.device.get_buffer_memory_requirements(buffer);
            let mt = match self
                .find_memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
            {
                Ok(mt) => mt,
                Err(e) => {
                    self.device.destroy_buffer(buffer, None);
                    return Err(e);
                }
            };
            let dedicated = vk::MemoryDedicatedAllocateInfo {
                buffer,
                ..Default::default()
            };
            let mut exp = vk::ExportMemoryAllocateInfo {
                handle_types: vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT,
                p_next: &dedicated as *const _ as *mut std::ffi::c_void,
                ..Default::default()
            };
            let memory = match self.device.allocate_memory(
                &vk::MemoryAllocateInfo {
                    allocation_size: req.size,
                    memory_type_index: mt,
                    p_next: &mut exp as *mut _ as *mut std::ffi::c_void,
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
            Ok(GpuBuffer { buffer, memory, size })
        }
    }
}

impl VkCore {
    /// Import an existing host allocation as a `TRANSFER_SRC` VkBuffer. The
    /// caller retains ownership of the host memory; the returned buffer and
    /// its imported VkDeviceMemory must be destroyed while the host range is
    /// still alive. The pointer is aligned down to the driver's required
    /// alignment; `base_offset` is the byte offset of the original pointer.
    pub fn import_host_buffer(&self, ptr: *mut u8, len: usize) -> Result<ImportedHostBuffer> {
        if ptr.is_null() || len == 0 {
            bail!("import_host_buffer: null/empty range");
        }
        if !self.has_device_ext("VK_EXT_external_memory_host") {
            bail!("device lacks VK_EXT_external_memory_host");
        }
        unsafe {
            let mut host_props = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
            let mut pd_props = vk::PhysicalDeviceProperties2 {
                p_next: &mut host_props as *mut _ as *mut c_void,
                ..Default::default()
            };
            self.instance
                .get_physical_device_properties2(self.physical_device, &mut pd_props);
            let align = host_props.min_imported_host_pointer_alignment.max(1);
            let base = (ptr as usize) & !((align - 1) as usize);
            let base_offset = (ptr as usize - base) as u64;
            let total = (base_offset as usize)
                .checked_add(len)
                .context("import_host_buffer: size overflow")?;

            let buffer = self.device.create_buffer(
                &vk::BufferCreateInfo {
                    size: total as u64,
                    usage: vk::BufferUsageFlags::TRANSFER_SRC,
                    sharing_mode: vk::SharingMode::EXCLUSIVE,
                    ..Default::default()
                },
                None,
            )?;
            let req = self.device.get_buffer_memory_requirements(buffer);
            if req.size > total as u64 {
                self.device.destroy_buffer(buffer, None);
                bail!(
                    "host import needs {} bytes of Vulkan memory but the host range is {}",
                    req.size,
                    total
                );
            }
            let ext = ash::ext::external_memory_host::Device::new(&self.instance, &self.device);
            let mut host = vk::MemoryHostPointerPropertiesEXT::default();
            let get_props = ext.fp().get_memory_host_pointer_properties_ext;
            let r = get_props(
                self.device.handle(),
                vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT,
                base as *const c_void,
                &mut host,
            );
            if r != vk::Result::SUCCESS {
                self.device.destroy_buffer(buffer, None);
                bail!("vkGetMemoryHostPointerPropertiesEXT: {r:?}");
            }
            let mt = self
                .find_memory_type(
                    host.memory_type_bits,
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                )
                .or_else(|_| self.find_memory_type(host.memory_type_bits, vk::MemoryPropertyFlags::HOST_VISIBLE))?;
            let mut import = vk::ImportMemoryHostPointerInfoEXT {
                handle_type: vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT,
                p_host_pointer: base as *mut c_void,
                ..Default::default()
            };
            let memory = match self.device.allocate_memory(
                &vk::MemoryAllocateInfo {
                    allocation_size: req.size,
                    memory_type_index: mt,
                    p_next: &mut import as *mut _ as *mut c_void,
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
            Ok(ImportedHostBuffer {
                buffer,
                memory,
                base_offset,
                size: total as u64,
            })
        }
    }
}

/// A VkImage plus its backing memory (device-local or imported).
pub struct Image {
    pub image: vk::Image,
    pub memory: vk::DeviceMemory,
    pub format: vk::Format,
    pub width: u32,
    pub height: u32,
}

impl VkCore {
    fn alloc_device_local(&self, req: &vk::MemoryRequirements) -> Result<vk::DeviceMemory> {
        let mt = self.find_memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
        unsafe {
            Ok(self.device.allocate_memory(
                &vk::MemoryAllocateInfo {
                    allocation_size: req.size,
                    memory_type_index: mt,
                    ..Default::default()
                },
                None,
            )?)
        }
    }

    /// Create a device-local image (linear or optimal tiling).
    pub fn create_image(
        &self,
        format: vk::Format,
        width: u32,
        height: u32,
        usage: vk::ImageUsageFlags,
        tiling: vk::ImageTiling,
    ) -> Result<Image> {
        unsafe {
            let image = self.device.create_image(
                &vk::ImageCreateInfo {
                    flags: vk::ImageCreateFlags::MUTABLE_FORMAT,
                    image_type: vk::ImageType::TYPE_2D,
                    format,
                    extent: vk::Extent3D { width, height, depth: 1 },
                    mip_levels: 1,
                    array_layers: 1,
                    samples: vk::SampleCountFlags::TYPE_1,
                    tiling,
                    usage,
                    sharing_mode: vk::SharingMode::EXCLUSIVE,
                    initial_layout: vk::ImageLayout::UNDEFINED,
                    ..Default::default()
                },
                None,
            )?;
            let req = self.device.get_image_memory_requirements(image);
            let memory = self.alloc_device_local(&req)?;
            self.device.bind_image_memory(image, memory, 0)?;
            Ok(Image { image, memory, format, width, height })
        }
    }

    /// Import a dma-buf (scanout) with its DRM format modifier as a sampleable
    /// image. Requires `VK_EXT_external_memory_dma_buf` + `VK_EXT_image_drm_format_modifier`.
    #[allow(clippy::too_many_arguments)]
    pub fn import_dmabuf(
        &self,
        fd: i32,
        width: u32,
        height: u32,
        format: vk::Format,
        modifier: u64,
        offset: u32,
        stride: u32,
    ) -> Result<Image> {
        unsafe {
            let plane = vk::SubresourceLayout {
                offset: offset as u64,
                row_pitch: stride as u64,
                ..Default::default()
            };
            let drm = vk::ImageDrmFormatModifierExplicitCreateInfoEXT {
                drm_format_modifier: modifier,
                drm_format_modifier_plane_count: 1,
                p_plane_layouts: &plane,
                ..Default::default()
            };
            let ext = vk::ExternalMemoryImageCreateInfo {
                handle_types: vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT,
                p_next: &drm as *const _ as *mut std::ffi::c_void,
                ..Default::default()
            };
            let ci = vk::ImageCreateInfo {
                p_next: &ext as *const _ as *mut std::ffi::c_void,
                image_type: vk::ImageType::TYPE_2D,
                format,
                extent: vk::Extent3D { width, height, depth: 1 },
                mip_levels: 1,
                array_layers: 1,
                samples: vk::SampleCountFlags::TYPE_1,
                tiling: vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT,
                usage: vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_SRC,
                sharing_mode: vk::SharingMode::EXCLUSIVE,
                initial_layout: vk::ImageLayout::UNDEFINED,
                ..Default::default()
            };
            let image = self.device.create_image(&ci, None)?;
            let mut req2 = vk::MemoryRequirements2::default();
            self.device.get_image_memory_requirements2(
                &vk::ImageMemoryRequirementsInfo2 { image, ..Default::default() },
                &mut req2,
            );
            let req = req2.memory_requirements;
            // Vulkan takes ownership of the fd on a *successful* import and
            // must not see it used afterwards, so never hand it the caller's
            // fd: dup it and let the implementation own the duplicate. The
            // caller keeps its own fd and closes it normally (handing over the
            // caller's fd was a double-close once the caller closed it).
            let dup = libc::dup(fd);
            if dup < 0 {
                return Err(std::io::Error::last_os_error())
                    .context("dup dmabuf fd for import");
            }
            // An imported DRM-format-modifier image needs a dedicated
            // allocation tied to the image: NVIDIA reports
            // prefersDedicatedAllocation for it, and PyroWave's own external
            // import path (Granite) always chains one. Without it the driver
            // may not associate the memory with the image's modifier layout and
            // sampling reads zeros (a black frame).
            let dedicated = vk::MemoryDedicatedAllocateInfo {
                image,
                ..Default::default()
            };
            let imp = vk::ImportMemoryFdInfoKHR {
                handle_type: vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT,
                fd: dup,
                p_next: &dedicated as *const _ as *mut std::ffi::c_void,
                ..Default::default()
            };
            let mt = self.find_memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
            let memory = match self.device.allocate_memory(
                &vk::MemoryAllocateInfo {
                    allocation_size: req.size,
                    memory_type_index: mt,
                    p_next: &imp as *const _ as *mut std::ffi::c_void,
                    ..Default::default()
                },
                None,
            ) {
                Ok(m) => m,
                Err(e) => {
                    // a failed import does not take ownership: close our dup
                    libc::close(dup);
                    return Err(anyhow::anyhow!("import dmabuf memory: {e}"));
                }
            };
            if let Err(e) = self.device.bind_image_memory(image, memory, 0) {
                // the import succeeded, so Vulkan owns `dup`; freeing the
                // memory releases it
                self.device.free_memory(memory, None);
                self.device.destroy_image(image, None);
                return Err(anyhow::anyhow!("bind imported dmabuf memory: {e}"));
            }
            Ok(Image { image, memory, format, width, height })
        }
    }

    /// Whether the chosen physical device advertises the device extension
    /// `name` (dup of `has_ext` for callers outside this module).
    pub fn has_device_ext(&self, name: &str) -> bool {
        unsafe {
            self.instance
                .enumerate_device_extension_properties(self.physical_device)
                .map(|e| has_ext(&e, name))
                .unwrap_or(false)
        }
    }

    /// A **linear** image whose memory is exportable as a dma-buf, for
    /// cross-API/dma-buf sharing. Returns the image, the exported fd, and the
    /// row pitch. The current client samples its own Vulkan planes directly;
    /// this helper is used by diagnostics/benchmarks and server-side imports.
    pub fn create_exportable_image(
        &self,
        format: vk::Format,
        width: u32,
        height: u32,
        usage: vk::ImageUsageFlags,
    ) -> Result<(Image, std::os::fd::RawFd, u32)> {
        // A device that does not advertise VK_EXT_external_memory_dma_buf may
        // still accept vkGetMemoryFdKHR(DMA_BUF_EXT) but hand back an opaque
        // handle whose bytes an importer then reads as garbage/zero (the
        // classic "green" frame). Refuse up front so callers can fall back.
        if !self.has_device_ext("VK_EXT_external_memory_dma_buf") {
            bail!(
                "device lacks VK_EXT_external_memory_dma_buf: \
                 cannot export decoded planes as dma-bufs"
            );
        }
        unsafe {
            let mut ext = vk::ExternalMemoryImageCreateInfo {
                handle_types: vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT,
                ..Default::default()
            };
            let ci = vk::ImageCreateInfo {
                p_next: &mut ext as *mut _ as *mut std::ffi::c_void,
                image_type: vk::ImageType::TYPE_2D,
                format,
                extent: vk::Extent3D { width, height, depth: 1 },
                mip_levels: 1,
                array_layers: 1,
                samples: vk::SampleCountFlags::TYPE_1,
                tiling: vk::ImageTiling::LINEAR,
                usage,
                sharing_mode: vk::SharingMode::EXCLUSIVE,
                initial_layout: vk::ImageLayout::UNDEFINED,
                ..Default::default()
            };
            let image = self.device.create_image(&ci, None)?;
            let req = self.device.get_image_memory_requirements(image);
            let mt =
                self.find_memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
            let mut exp = vk::ExportMemoryAllocateInfo {
                handle_types: vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT,
                ..Default::default()
            };
            let memory = self.device.allocate_memory(
                &vk::MemoryAllocateInfo {
                    allocation_size: req.size,
                    memory_type_index: mt,
                    p_next: &mut exp as *mut _ as *mut std::ffi::c_void,
                    ..Default::default()
                },
                None,
            )?;
            self.device.bind_image_memory(image, memory, 0)?;
            self.transition(
                image,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::GENERAL,
                vk::ImageAspectFlags::COLOR,
            )?;
            let fd = ash::khr::external_memory_fd::Device::new(&self.instance, &self.device)
                .get_memory_fd(&vk::MemoryGetFdInfoKHR {
                    memory,
                    handle_type: vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT,
                    ..Default::default()
                })?;
            let sub = vk::ImageSubresource {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                array_layer: 0,
            };
            let layout = self.device.get_image_subresource_layout(image, sub);
            Ok((
                Image { image, memory, format, width, height },
                fd,
                layout.row_pitch as u32,
            ))
        }
    }

    /// Export an image's memory as a dma-buf fd (for GL import on the client).
    pub fn export_dmabuf(&self, memory: vk::DeviceMemory) -> Result<std::os::fd::RawFd> {
        let ext = ash::khr::external_memory_fd::Device::new(&self.instance, &self.device);
        unsafe {
            Ok(ext.get_memory_fd(&vk::MemoryGetFdInfoKHR {
                memory,
                handle_type: vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT,
                ..Default::default()
            })?)
        }
    }

    pub fn make_view(
        &self,
        image: vk::Image,
        format: vk::Format,
        aspect: vk::ImageAspectFlags,
        swizzle: vk::ComponentSwizzle,
        layout: vk::ImageLayout,
    ) -> Result<vk::ImageView> {
        let _ = layout;
        unsafe {
            Ok(self.device.create_image_view(
                &vk::ImageViewCreateInfo {
                    image,
                    view_type: vk::ImageViewType::TYPE_2D,
                    format,
                    components: vk::ComponentMapping {
                        r: swizzle,
                        g: swizzle,
                        b: swizzle,
                        a: swizzle,
                    },
                    subresource_range: vk::ImageSubresourceRange {
                        aspect_mask: aspect,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                    ..Default::default()
                },
                None,
            )?)
        }
    }

    /// Upload `host` (tightly packed, width*height*4 for RGBA8) into `image`.
    pub fn upload_image(&self, image: vk::Image, host: &HostBuffer, width: u32, height: u32) -> Result<()> {
        self.one_shot(|cb| unsafe {
            let to_dst = vk::ImageMemoryBarrier {
                old_layout: vk::ImageLayout::UNDEFINED,
                new_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                src_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
                image,
                subresource_range: vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                },
                src_access_mask: vk::AccessFlags::empty(),
                dst_access_mask: vk::AccessFlags::TRANSFER_WRITE,
                ..Default::default()
            };
            self.device.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_dst],
            );
            let copy = vk::BufferImageCopy {
                buffer_offset: 0,
                buffer_row_length: 0,
                buffer_image_height: 0,
                image_subresource: vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                },
                image_extent: vk::Extent3D { width, height, depth: 1 },
                ..Default::default()
            };
            self.device.cmd_copy_buffer_to_image(
                cb,
                host.buffer,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[copy],
            );
            let to_read = vk::ImageMemoryBarrier {
                old_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                new_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                src_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
                image,
                subresource_range: to_dst.subresource_range,
                src_access_mask: vk::AccessFlags::TRANSFER_WRITE,
                dst_access_mask: vk::AccessFlags::SHADER_READ,
                ..Default::default()
            };
            self.device.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_read],
            );
        })
    }

    /// Read a single-plane R8 image back into `host`. `old` must be the
    /// image's current layout (e.g. GENERAL after a PyroWave decode); using
    /// UNDEFINED would discard the contents.
    pub fn download_r8(
        &self,
        image: vk::Image,
        host: &HostBuffer,
        width: u32,
        height: u32,
        old: vk::ImageLayout,
    ) -> Result<()> {
        self.download_image(image, host, width, height, old)
    }

    /// Read a single-plane image back into `host`. The image format can be
    /// R8 or RGBA8; the host buffer must be large enough for the dense extent.
    pub fn download_image(
        &self,
        image: vk::Image,
        host: &HostBuffer,
        width: u32,
        height: u32,
        old: vk::ImageLayout,
    ) -> Result<()> {
        self.one_shot(|cb| unsafe {
            let to_src = vk::ImageMemoryBarrier {
                old_layout: old,
                new_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                src_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
                image,
                subresource_range: vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                },
                src_access_mask: vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::TRANSFER_READ,
                dst_access_mask: vk::AccessFlags::TRANSFER_READ,
                ..Default::default()
            };
            self.device.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_src],
            );
            let copy = vk::BufferImageCopy {
                buffer_offset: 0,
                buffer_row_length: 0,
                buffer_image_height: 0,
                image_subresource: vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                },
                image_extent: vk::Extent3D { width, height, depth: 1 },
                ..Default::default()
            };
            self.device.cmd_copy_image_to_buffer(
                cb,
                image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                host.buffer,
                &[copy],
            );
        })
    }

    /// Transition an image layout (PyroWave does not do this itself).
    pub fn transition(
        &self,
        image: vk::Image,
        old: vk::ImageLayout,
        new: vk::ImageLayout,
        aspect: vk::ImageAspectFlags,
    ) -> Result<()> {
        self.one_shot(|cb| unsafe {
            let b = vk::ImageMemoryBarrier {
                old_layout: old,
                new_layout: new,
                src_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
                image,
                subresource_range: vk::ImageSubresourceRange {
                    aspect_mask: aspect,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                },
                src_access_mask: vk::AccessFlags::empty(),
                dst_access_mask: vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                ..Default::default()
            };
            self.device.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[b],
            );
        })
    }

    /// Destroy an image created by `create_image`/`import_dmabuf` (caller must
    /// ensure no GPU work still references it).
    pub fn destroy_image(&self, img: Image) {
        unsafe {
            self.device.destroy_image(img.image, None);
            self.device.free_memory(img.memory, None);
        }
    }
}


unsafe impl Send for HostBuffer {}
unsafe impl Sync for HostBuffer {}

impl HostBuffer {
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.size as usize) }
    }
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.size as usize) }
    }
}

impl Drop for HostBuffer {
    fn drop(&mut self) {
        // leak on drop intentionally: the RDMA MR may outlive a borrowed view;
        // process-lifetime allocation keeps this simple
    }
}

#[cfg(test)]
mod export_tests {
    use super::{ash::vk, VkCore};

    /// Probe the GPU zero-copy building block: a device-local buffer whose
    /// memory exports as a dma-buf. A failure here means the server will use
    /// its host staging fallback (expected on some drivers).
    #[test]
    #[ignore = "requires a Vulkan device and VK_EXT_external_memory_host"]
    fn imported_host_buffer_reads_the_original_memory() {
        let core = VkCore::new().expect("vulkan core");
        let len = 1usize << 20;
        unsafe {
            let p = libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            );
            assert_ne!(p, libc::MAP_FAILED, "mmap: {}", std::io::Error::last_os_error());
            let src = std::slice::from_raw_parts_mut(p as *mut u8, len);
            for (i, b) in src.iter_mut().enumerate() {
                *b = (i * 31 + 7) as u8;
            }
            let imp = core
                .import_host_buffer((p as *mut u8).add(123), len - 123)
                .expect("host import");
            let dst = core.host_buffer(len as u64).expect("dst");
            core.one_shot(|cb| {
                core.device.cmd_copy_buffer(
                    cb,
                    imp.buffer,
                    dst.buffer,
                    &[vk::BufferCopy {
                        src_offset: imp.base_offset,
                        dst_offset: 0,
                        size: (len - 123) as u64,
                    }],
                );
            })
            .expect("copy");
            assert_eq!(&dst.as_slice()[..len - 123], &src[123..]);
            unsafe {
                core.device.unmap_memory(dst.memory);
                core.device.destroy_buffer(dst.buffer, None);
                core.device.free_memory(dst.memory, None);
                core.device.destroy_buffer(imp.buffer, None);
                core.device.free_memory(imp.memory, None);
                libc::munmap(p, len);
            }
        }
    }

    #[test]
    #[ignore = "requires a Vulkan device and dma-buf buffer export support"]
    fn exportable_buffer_exports_a_dmabuf() {
        let core = VkCore::new().expect("vulkan core");
        let b = core
            .create_exportable_buffer(1 << 20, vk::BufferUsageFlags::STORAGE_BUFFER)
            .expect("exportable buffer");
        let fd = core.export_dmabuf(b.memory).expect("export dma-buf");
        assert!(fd >= 0);
        unsafe { libc::close(fd) };
        unsafe {
            core.device.destroy_buffer(b.buffer, None);
            core.device.free_memory(b.memory, None);
        }
    }
}

//! Codec-independent Vulkan Video session and command helpers.
//!
//! The H.264 and H.265 front ends use these to create a video session, bind its
//! memory, manage the codec session parameters, and record the small command
//! sequences shared by both codecs.

use std::ffi::c_void;

use anyhow::{bail, ensure, Context, Result};
use ash::vk;

use crate::device::{VideoContext, VideoQueue};

/// Owns a `VkVideoSessionKHR`, its memory bindings and session parameters.
pub(crate) struct Session {
    device: ash::Device,
    loader: ash::khr::video_queue::Device,
    session: vk::VideoSessionKHR,
    params: Option<vk::VideoSessionParametersKHR>,
    memory: Vec<vk::DeviceMemory>,
}

impl Session {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        ctx: &VideoContext,
        profile: &vk::VideoProfileInfoKHR<'_>,
        queue_family: u32,
        max_extent: vk::Extent2D,
        max_dpb_slots: u32,
        max_active_reference_pictures: u32,
        std_header_version: &vk::ExtensionProperties,
        session_pnext: *const c_void,
    ) -> Result<Self> {
        unsafe {
            let create = vk::VideoSessionCreateInfoKHR {
                p_next: session_pnext,
                queue_family_index: queue_family,
                p_video_profile: profile,
                picture_format: vk::Format::G8_B8R8_2PLANE_420_UNORM,
                max_coded_extent: max_extent,
                reference_picture_format: vk::Format::G8_B8R8_2PLANE_420_UNORM,
                max_dpb_slots,
                max_active_reference_pictures,
                p_std_header_version: std_header_version,
                ..Default::default()
            };
            let fp = ctx.video_queue_device.fp();
            let mut session = vk::VideoSessionKHR::default();
            let r = (fp.create_video_session_khr)(
                ctx.device.handle(),
                &create,
                std::ptr::null(),
                &mut session,
            );
            if r != vk::Result::SUCCESS {
                bail!("vkCreateVideoSessionKHR failed: {r:?}");
            }

            let mut count = 0u32;
            let r = (fp.get_video_session_memory_requirements_khr)(
                ctx.device.handle(),
                session,
                &mut count,
                std::ptr::null_mut(),
            );
            if r != vk::Result::SUCCESS {
                (fp.destroy_video_session_khr)(ctx.device.handle(), session, std::ptr::null());
                bail!("vkGetVideoSessionMemoryRequirementsKHR(count) failed: {r:?}");
            }
            let mut reqs = vec![vk::VideoSessionMemoryRequirementsKHR::default(); count as usize];
            if count > 0 {
                let r = (fp.get_video_session_memory_requirements_khr)(
                    ctx.device.handle(),
                    session,
                    &mut count,
                    reqs.as_mut_ptr(),
                );
                if r != vk::Result::SUCCESS {
                    (fp.destroy_video_session_khr)(ctx.device.handle(), session, std::ptr::null());
                    bail!("vkGetVideoSessionMemoryRequirementsKHR failed: {r:?}");
                }
            }

            let mut memory = Vec::with_capacity(reqs.len());
            let mut binds = Vec::with_capacity(reqs.len());
            for req in &reqs {
                let mt = match ctx.find_memory_type(
                    req.memory_requirements.memory_type_bits,
                    vk::MemoryPropertyFlags::DEVICE_LOCAL,
                ) {
                    Ok(mt) => mt,
                    Err(_) => match ctx.find_memory_type(
                        req.memory_requirements.memory_type_bits,
                        vk::MemoryPropertyFlags::empty(),
                    ) {
                        Ok(mt) => mt,
                        Err(e) => {
                            for &m in &memory {
                                ctx.device.free_memory(m, None);
                            }
                            (fp.destroy_video_session_khr)(
                                ctx.device.handle(),
                                session,
                                std::ptr::null(),
                            );
                            return Err(e);
                        }
                    },
                };
                let mem = match ctx.device.allocate_memory(
                    &vk::MemoryAllocateInfo {
                        allocation_size: req.memory_requirements.size,
                        memory_type_index: mt,
                        ..Default::default()
                    },
                    None,
                ) {
                    Ok(m) => m,
                    Err(e) => {
                        for &m in &memory {
                            ctx.device.free_memory(m, None);
                        }
                        (fp.destroy_video_session_khr)(
                            ctx.device.handle(),
                            session,
                            std::ptr::null(),
                        );
                        return Err(e.into());
                    }
                };
                memory.push(mem);
                binds.push(vk::BindVideoSessionMemoryInfoKHR {
                    memory_bind_index: req.memory_bind_index,
                    memory: mem,
                    memory_offset: 0,
                    memory_size: req.memory_requirements.size,
                    ..Default::default()
                });
            }
            if !binds.is_empty() {
                let r = (fp.bind_video_session_memory_khr)(
                    ctx.device.handle(),
                    session,
                    binds.len() as u32,
                    binds.as_ptr(),
                );
                if r != vk::Result::SUCCESS {
                    for &m in &memory {
                        ctx.device.free_memory(m, None);
                    }
                    (fp.destroy_video_session_khr)(ctx.device.handle(), session, std::ptr::null());
                    bail!("vkBindVideoSessionMemoryKHR failed: {r:?}");
                }
            }

            Ok(Self {
                device: ctx.device.clone(),
                loader: ctx.video_queue_device.clone(),
                session,
                params: None,
                memory,
            })
        }
    }

    pub(crate) fn handle(&self) -> vk::VideoSessionKHR {
        self.session
    }

    pub(crate) fn params(&self) -> vk::VideoSessionParametersKHR {
        self.params.unwrap_or_default()
    }

    pub(crate) fn replace_params(
        &mut self,
        create: impl FnOnce(&mut Self) -> Result<()>,
    ) -> Result<()> {
        if let Some(p) = self.params.take() {
            unsafe {
                let fp = self.loader.fp();
                (fp.destroy_video_session_parameters_khr)(
                    self.device.handle(),
                    p,
                    std::ptr::null(),
                );
            }
        }
        create(self)
    }

    pub(crate) fn create_params(
        &mut self,
        ci: &vk::VideoSessionParametersCreateInfoKHR<'_>,
    ) -> Result<()> {
        ensure!(self.params.is_none(), "session parameters already created");
        unsafe {
            let mut params = vk::VideoSessionParametersKHR::default();
            let fp = self.loader.fp();
            let r = (fp.create_video_session_parameters_khr)(
                self.device.handle(),
                ci,
                std::ptr::null(),
                &mut params,
            );
            if r != vk::Result::SUCCESS {
                bail!("vkCreateVideoSessionParametersKHR failed: {r:?}");
            }
            self.params = Some(params);
        }
        Ok(())
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        unsafe {
            let fp = self.loader.fp();
            if let Some(p) = self.params.take() {
                (fp.destroy_video_session_parameters_khr)(
                    self.device.handle(),
                    p,
                    std::ptr::null(),
                );
            }
            (fp.destroy_video_session_khr)(self.device.handle(), self.session, std::ptr::null());
            for &m in &self.memory {
                self.device.free_memory(m, None);
            }
        }
    }
}

pub(crate) struct QueryPoolRes {
    device: ash::Device,
    pub(crate) pool: vk::QueryPool,
}

impl Drop for QueryPoolRes {
    fn drop(&mut self) {
        unsafe { self.device.destroy_query_pool(self.pool, None) };
    }
}

#[derive(Clone, Copy, Default)]
#[repr(C)]
pub(crate) struct EncodeResult {
    pub(crate) offset: u32,
    pub(crate) size: u32,
    pub(crate) status: i32,
}

pub(crate) fn frame_bytes(width: u32, height: u32) -> u64 {
    (width as u64) * (height as u64) * 3 / 2
}

pub(crate) fn create_encode_query_pool(
    ctx: &VideoContext,
    profile: &vk::VideoProfileInfoKHR<'_>,
) -> Result<QueryPoolRes> {
    unsafe {
        let feedback = vk::QueryPoolVideoEncodeFeedbackCreateInfoKHR {
            p_next: profile as *const _ as *const c_void,
            encode_feedback_flags: vk::VideoEncodeFeedbackFlagsKHR::BITSTREAM_BUFFER_OFFSET
                | vk::VideoEncodeFeedbackFlagsKHR::BITSTREAM_BYTES_WRITTEN,
            ..Default::default()
        };
        let ci = vk::QueryPoolCreateInfo {
            p_next: &feedback as *const _ as *const c_void,
            query_type: vk::QueryType::VIDEO_ENCODE_FEEDBACK_KHR,
            query_count: 1,
            ..Default::default()
        };
        let pool = ctx
            .device
            .create_query_pool(&ci, None)
            .context("create video encode feedback query pool")?;
        Ok(QueryPoolRes {
            device: ctx.device.clone(),
            pool,
        })
    }
}

pub(crate) fn reset_decode_session(
    ctx: &VideoContext,
    queue: &VideoQueue,
    session: vk::VideoSessionKHR,
    params: vk::VideoSessionParametersKHR,
) -> Result<()> {
    let begin = vk::VideoBeginCodingInfoKHR {
        video_session: session,
        video_session_parameters: params,
        ..Default::default()
    };
    let control = vk::VideoCodingControlInfoKHR {
        flags: vk::VideoCodingControlFlagsKHR::RESET,
        ..Default::default()
    };
    ctx.one_shot(queue, |cb| unsafe {
        let fp = ctx.video_queue_device.fp();
        (fp.cmd_begin_video_coding_khr)(cb, &begin);
        (fp.cmd_control_video_coding_khr)(cb, &control);
        (fp.cmd_end_video_coding_khr)(cb, &vk::VideoEndCodingInfoKHR::default());
        Ok(())
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn image_barrier(
    device: &ash::Device,
    cb: vk::CommandBuffer,
    image: vk::Image,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
    src_stage: vk::PipelineStageFlags2,
    src_access: vk::AccessFlags2,
    dst_stage: vk::PipelineStageFlags2,
    dst_access: vk::AccessFlags2,
) {
    // Emit one barrier per plane. A single barrier with PLANE_0|PLANE_1 is
    // accepted by NVIDIA but is insufficient on Intel ANV: the chroma plane can
    // remain in the decode layout, so the decoded UV image reads as neutral 128
    // (grey output). FFmpeg's Vulkan decoder has the same fix.
    let barriers: Vec<vk::ImageMemoryBarrier2> =
        [vk::ImageAspectFlags::PLANE_0, vk::ImageAspectFlags::PLANE_1]
            .into_iter()
            .map(|aspect| vk::ImageMemoryBarrier2 {
                src_stage_mask: src_stage,
                src_access_mask: src_access,
                dst_stage_mask: dst_stage,
                dst_access_mask: dst_access,
                old_layout,
                new_layout,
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
                ..Default::default()
            })
            .collect();
    let dep = vk::DependencyInfo {
        image_memory_barrier_count: barriers.len() as u32,
        p_image_memory_barriers: barriers.as_ptr(),
        ..Default::default()
    };
    device.cmd_pipeline_barrier2(cb, &dep);
}

/// Source stage/access for a decode barrier leaving `old_layout`.
///
/// The decoder reuses two output images, so the previous operation can have
/// been a transfer (`decode`), fragment/compute sampling (`decode_surface`), or
/// nothing (`UNDEFINED`). Unknown layouts use conservative all-commands source
/// synchronization rather than silently dropping a dependency.
pub(crate) fn decode_image_source(
    old_layout: vk::ImageLayout,
) -> (vk::PipelineStageFlags2, vk::AccessFlags2) {
    match old_layout {
        vk::ImageLayout::UNDEFINED => (vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE),
        vk::ImageLayout::TRANSFER_SRC_OPTIMAL => (
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_READ,
        ),
        // SHADER_READ_ONLY_OPTIMAL (sampling can have happened in any shader
        // stage, including a presenter's vertex stage) and any future layout:
        // use a conservative all-commands source rather than guessing.
        _ => (
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_READ,
        ),
    }
}


/// Copy one R8 and one R8G8 image into the two planes of an NV12 image. The
/// source images must be in TRANSFER_SRC_OPTIMAL and the destination in
/// TRANSFER_DST_OPTIMAL.
pub(crate) unsafe fn copy_y_image_uv_buffer_to_nv12(
    device: &ash::Device,
    cb: vk::CommandBuffer,
    y: vk::Image,
    uv: vk::Buffer,
    dst: vk::Image,
    width: u32,
    height: u32,
) {
    let y_copy = vk::ImageCopy {
        src_subresource: vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        },
        dst_subresource: vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::PLANE_0,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        },
        extent: vk::Extent3D { width, height, depth: 1 },
        ..Default::default()
    };
    device.cmd_copy_image(
        cb,
        y,
        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        dst,
        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        &[y_copy],
    );
    let uv_copy = vk::BufferImageCopy {
        buffer_offset: 0,
        buffer_row_length: width / 2,
        buffer_image_height: 0,
        image_subresource: vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::PLANE_1,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        },
        image_extent: vk::Extent3D {
            width: width / 2,
            height: height / 2,
            depth: 1,
        },
        ..Default::default()
    };
    device.cmd_copy_buffer_to_image(
        cb,
        uv,
        dst,
        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        &[uv_copy],
    );
}

pub(crate) unsafe fn copy_buffer_to_nv12(
    device: &ash::Device,
    cb: vk::CommandBuffer,
    buffer: vk::Buffer,
    image: vk::Image,
    width: u32,
    height: u32,
) {
    let y_len = (width as u64) * (height as u64);
    let copies = [
        vk::BufferImageCopy {
            buffer_offset: 0,
            buffer_row_length: width,
            buffer_image_height: height,
            image_subresource: vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::PLANE_0,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            },
            image_extent: vk::Extent3D {
                width,
                height,
                depth: 1,
            },
            ..Default::default()
        },
        vk::BufferImageCopy {
            buffer_offset: y_len,
            buffer_row_length: width / 2,
            buffer_image_height: height / 2,
            image_subresource: vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::PLANE_1,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            },
            image_extent: vk::Extent3D {
                width: width / 2,
                height: height / 2,
                depth: 1,
            },
            ..Default::default()
        },
    ];
    device.cmd_copy_buffer_to_image(
        cb,
        buffer,
        image,
        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        &copies,
    );
}

pub(crate) unsafe fn copy_nv12_to_buffer(
    device: &ash::Device,
    cb: vk::CommandBuffer,
    image: vk::Image,
    buffer: vk::Buffer,
    width: u32,
    height: u32,
) {
    let y_len = (width as u64) * (height as u64);
    let copies = [
        vk::BufferImageCopy {
            buffer_offset: 0,
            buffer_row_length: width,
            buffer_image_height: height,
            image_subresource: vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::PLANE_0,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            },
            image_extent: vk::Extent3D {
                width,
                height,
                depth: 1,
            },
            ..Default::default()
        },
        vk::BufferImageCopy {
            buffer_offset: y_len,
            buffer_row_length: width / 2,
            buffer_image_height: height / 2,
            image_subresource: vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::PLANE_1,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            },
            image_extent: vk::Extent3D {
                width: width / 2,
                height: height / 2,
                depth: 1,
            },
            ..Default::default()
        },
    ];
    device.cmd_copy_image_to_buffer(
        cb,
        image,
        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        buffer,
        &copies,
    );
}

//! BGRA/RGBA scanout -> NV12 pixel conversion on the shared compute queue.
//!
//! The conversion writes two ordinary R8/R8G8 storage images. The video
//! encoder then copies those images into its NV12 input planes on the video
//! queue. This avoids host pixel copies while keeping the NV12 input image
//! within the driver's Vulkan Video source-image usage restrictions.

use std::ffi::CString;
use std::io::Cursor;

use anyhow::{ensure, Context, Result};
use ash::vk;
use rdma_display_vkcore::VkCore;

use crate::device::ReusableSubmit;

const CONVERT_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/bgra_to_nv12.spv"));

pub(crate) struct BgraNv12Converter {
    device: ash::Device,
    pipeline: vk::Pipeline,
    pipeline_layout: vk::PipelineLayout,
    set_layout: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
    sampler: vk::Sampler,
    y_image: vk::Image,
    y_memory: vk::DeviceMemory,
    y_view: vk::ImageView,
    uv_buffer: vk::Buffer,
    uv_memory: vk::DeviceMemory,
    uv_size: u64,
    layout: vk::ImageLayout,
    submit: ReusableSubmit,
}

impl BgraNv12Converter {
    pub(crate) fn new(
        core: &VkCore,
        video_family: u32,
        width: u32,
        height: u32,
    ) -> Result<Self> {
        ensure!(
            core.shader_storage_image_extended_formats,
            "device lacks shaderStorageImageExtendedFormats"
        );
        let submit = ReusableSubmit::new(&core.device, core.queue, core.queue_family)?;
        let mut families = vec![core.queue_family];
        if video_family != core.queue_family {
            families.push(video_family);
        }
        let (y_image, y_memory, y_view) =
            create_storage(core, vk::Format::R8_UNORM, width, height, &families)?;
        let uv_size = u64::from(width / 2) * u64::from(height / 2) * 2;
        let (uv_buffer, uv_memory) = match create_uv_buffer(core, uv_size, &families) {
            Ok(v) => v,
            Err(e) => {
                unsafe {
                    core.device.destroy_image_view(y_view, None);
                    core.device.destroy_image(y_image, None);
                    core.device.free_memory(y_memory, None);
                }
                return Err(e);
            }
        };

        unsafe {
            let mut code = Cursor::new(CONVERT_SPV);
            let spv = ash::util::read_spv(&mut code).context("read converter SPIR-V")?;
            let module = core
                .device
                .create_shader_module(
                    &vk::ShaderModuleCreateInfo {
                        code_size: spv.len() * 4,
                        p_code: spv.as_ptr(),
                        ..Default::default()
                    },
                    None,
                )
                .context("create BGRA→NV12 shader")?;

            let bindings = [
                vk::DescriptorSetLayoutBinding {
                    binding: 0,
                    descriptor_type: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    descriptor_count: 1,
                    stage_flags: vk::ShaderStageFlags::COMPUTE,
                    ..Default::default()
                },
                vk::DescriptorSetLayoutBinding {
                    binding: 1,
                    descriptor_type: vk::DescriptorType::STORAGE_IMAGE,
                    descriptor_count: 1,
                    stage_flags: vk::ShaderStageFlags::COMPUTE,
                    ..Default::default()
                },
                vk::DescriptorSetLayoutBinding {
                    binding: 2,
                    descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
                    descriptor_count: 1,
                    stage_flags: vk::ShaderStageFlags::COMPUTE,
                    ..Default::default()
                },
            ];
            let set_layout = core.device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo {
                    binding_count: bindings.len() as u32,
                    p_bindings: bindings.as_ptr(),
                    ..Default::default()
                },
                None,
            )?;
            let push = vk::PushConstantRange {
                stage_flags: vk::ShaderStageFlags::COMPUTE,
                offset: 0,
                size: 16,
            };
            let sets = [set_layout];
            let pipeline_layout = core.device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo {
                    set_layout_count: 1,
                    p_set_layouts: sets.as_ptr(),
                    push_constant_range_count: 1,
                    p_push_constant_ranges: &push,
                    ..Default::default()
                },
                None,
            )?;
            let name = CString::new("main").unwrap();
            let ci = vk::ComputePipelineCreateInfo {
                stage: vk::PipelineShaderStageCreateInfo {
                    stage: vk::ShaderStageFlags::COMPUTE,
                    module,
                    p_name: name.as_ptr(),
                    ..Default::default()
                },
                layout: pipeline_layout,
                ..Default::default()
            };
            let pipeline = match core
                .device
                .create_compute_pipelines(vk::PipelineCache::null(), &[ci], None)
            {
                Ok(p) => p[0],
                Err((_, e)) => {
                    core.device.destroy_pipeline_layout(pipeline_layout, None);
                    core.device.destroy_descriptor_set_layout(set_layout, None);
                    core.device.destroy_shader_module(module, None);
                    destroy_storage(core, y_image, y_memory, y_view);
                    destroy_uv_buffer(core, uv_buffer, uv_memory);
                    return Err(e.into());
                }
            };
            core.device.destroy_shader_module(module, None);

            let sizes = [
                vk::DescriptorPoolSize {
                    ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    descriptor_count: 1,
                },
                vk::DescriptorPoolSize {
                    ty: vk::DescriptorType::STORAGE_IMAGE,
                    descriptor_count: 1,
                },
                vk::DescriptorPoolSize {
                    ty: vk::DescriptorType::STORAGE_BUFFER,
                    descriptor_count: 1,
                },
            ];
            let pool = core.device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo {
                    max_sets: 1,
                    pool_size_count: sizes.len() as u32,
                    p_pool_sizes: sizes.as_ptr(),
                    ..Default::default()
                },
                None,
            )?;
            let set = core.device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo {
                    descriptor_pool: pool,
                    descriptor_set_count: 1,
                    p_set_layouts: &set_layout,
                    ..Default::default()
                },
            )?[0];
            let sampler = core.device.create_sampler(
                &vk::SamplerCreateInfo {
                    mag_filter: vk::Filter::NEAREST,
                    min_filter: vk::Filter::NEAREST,
                    mipmap_mode: vk::SamplerMipmapMode::NEAREST,
                    address_mode_u: vk::SamplerAddressMode::CLAMP_TO_EDGE,
                    address_mode_v: vk::SamplerAddressMode::CLAMP_TO_EDGE,
                    address_mode_w: vk::SamplerAddressMode::CLAMP_TO_EDGE,
                    max_lod: 0.0,
                    ..Default::default()
                },
                None,
            )?;
            let y_info = vk::DescriptorImageInfo {
                image_view: y_view,
                image_layout: vk::ImageLayout::GENERAL,
                ..Default::default()
            };
            let uv_info = vk::DescriptorBufferInfo {
                buffer: uv_buffer,
                offset: 0,
                range: uv_size,
            };
            let writes = [
                vk::WriteDescriptorSet {
                    dst_set: set,
                    dst_binding: 1,
                    descriptor_count: 1,
                    descriptor_type: vk::DescriptorType::STORAGE_IMAGE,
                    p_image_info: &y_info,
                    ..Default::default()
                },
                vk::WriteDescriptorSet {
                    dst_set: set,
                    dst_binding: 2,
                    descriptor_count: 1,
                    descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
                    p_buffer_info: &uv_info,
                    ..Default::default()
                },
            ];
            core.device.update_descriptor_sets(&writes, &[]);

            Ok(Self {
                device: core.device.clone(),
                pipeline,
                pipeline_layout,
                set_layout,
                pool,
                set,
                sampler,
                y_image,
                y_memory,
                y_view,
                uv_buffer,
                uv_memory,
                uv_size,
                layout: vk::ImageLayout::UNDEFINED,
                submit,
            })
        }
    }

    /// Convert `scanout` and leave the two storage images in
    /// TRANSFER_SRC_OPTIMAL. Blocks until the dispatch completes.
    pub(crate) fn convert(
        &mut self,
        core: &VkCore,
        scanout: vk::ImageView,
        width: u32,
        height: u32,
    ) -> Result<(vk::Image, vk::Buffer)> {
        let sampler_info = vk::DescriptorImageInfo {
            sampler: self.sampler,
            image_view: scanout,
            image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        };
        let write = vk::WriteDescriptorSet {
            dst_set: self.set,
            dst_binding: 0,
            descriptor_count: 1,
            descriptor_type: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            p_image_info: &sampler_info,
            ..Default::default()
        };
        unsafe { core.device.update_descriptor_sets(&[write], &[]) };
        let old = self.layout;
        let range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let y_image = self.y_image;
        let uv_buffer = self.uv_buffer;
        let uv_size = self.uv_size;
        let pipeline = self.pipeline;
        let pipeline_layout = self.pipeline_layout;
        let set = self.set;
        let dev = &core.device;
        self.submit.run(|cb| unsafe {
            let to_general = vk::ImageMemoryBarrier {
                old_layout: old,
                new_layout: vk::ImageLayout::GENERAL,
                src_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
                image: y_image,
                subresource_range: range,
                src_access_mask: if old == vk::ImageLayout::UNDEFINED {
                    vk::AccessFlags::empty()
                } else {
                    vk::AccessFlags::TRANSFER_READ
                },
                dst_access_mask: vk::AccessFlags::SHADER_WRITE,
                ..Default::default()
            };
            let barriers = [to_general];
            dev.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &barriers,
            );
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
            dev.cmd_bind_descriptor_sets(
                cb,
                vk::PipelineBindPoint::COMPUTE,
                pipeline_layout,
                0,
                &[set],
                &[],
            );
            let pc = [width, height, 0, 0];
            dev.cmd_push_constants(
                cb,
                pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                std::slice::from_raw_parts(pc.as_ptr() as *const u8, 16),
            );
            dev.cmd_dispatch(cb, (width + 15) / 16, (height + 15) / 16, 1);
            let to_src2 = vk::ImageMemoryBarrier2 {
                src_stage_mask: vk::PipelineStageFlags2::COMPUTE_SHADER,
                src_access_mask: vk::AccessFlags2::SHADER_WRITE,
                dst_stage_mask: vk::PipelineStageFlags2::TRANSFER,
                dst_access_mask: vk::AccessFlags2::TRANSFER_READ,
                old_layout: vk::ImageLayout::GENERAL,
                new_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                src_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
                image: y_image,
                subresource_range: range,
                ..Default::default()
            };
            let uv_barrier = vk::BufferMemoryBarrier2 {
                src_stage_mask: vk::PipelineStageFlags2::COMPUTE_SHADER,
                src_access_mask: vk::AccessFlags2::SHADER_WRITE,
                dst_stage_mask: vk::PipelineStageFlags2::TRANSFER,
                dst_access_mask: vk::AccessFlags2::TRANSFER_READ,
                src_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
                buffer: uv_buffer,
                offset: 0,
                size: uv_size,
                ..Default::default()
            };
            let dep = vk::DependencyInfo {
                image_memory_barrier_count: 1,
                p_image_memory_barriers: &to_src2,
                buffer_memory_barrier_count: 1,
                p_buffer_memory_barriers: &uv_barrier,
                ..Default::default()
            };
            dev.cmd_pipeline_barrier2(cb, &dep);
            Ok(())
        })?;
        self.layout = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
        Ok((self.y_image, self.uv_buffer))
    }
}

impl Drop for BgraNv12Converter {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_sampler(self.sampler, None);
            self.device.destroy_descriptor_pool(self.pool, None);
            self.device.destroy_pipeline(self.pipeline, None);
            self.device.destroy_pipeline_layout(self.pipeline_layout, None);
            self.device
                .destroy_descriptor_set_layout(self.set_layout, None);
            self.device.destroy_image_view(self.y_view, None);
            self.device.destroy_image(self.y_image, None);
            self.device.free_memory(self.y_memory, None);
            self.device.destroy_buffer(self.uv_buffer, None);
            self.device.free_memory(self.uv_memory, None);
        }
    }
}

fn create_uv_buffer(
    core: &VkCore,
    size: u64,
    families: &[u32],
) -> Result<(vk::Buffer, vk::DeviceMemory)> {
    unsafe {
        let (sharing, count, ptr) = if families.len() > 1 {
            (vk::SharingMode::CONCURRENT, families.len() as u32, families.as_ptr())
        } else {
            (vk::SharingMode::EXCLUSIVE, 0, std::ptr::null())
        };
        let buffer = core.device.create_buffer(
            &vk::BufferCreateInfo {
                size,
                usage: vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
                sharing_mode: sharing,
                queue_family_index_count: count,
                p_queue_family_indices: ptr,
                ..Default::default()
            },
            None,
        )?;
        let req = core.device.get_buffer_memory_requirements(buffer);
        let mt = core.find_memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
        let memory = core.device.allocate_memory(
            &vk::MemoryAllocateInfo {
                allocation_size: req.size,
                memory_type_index: mt,
                ..Default::default()
            },
            None,
        )?;
        core.device.bind_buffer_memory(buffer, memory, 0)?;
        Ok((buffer, memory))
    }
}

fn destroy_uv_buffer(core: &VkCore, buffer: vk::Buffer, memory: vk::DeviceMemory) {
    unsafe {
        core.device.destroy_buffer(buffer, None);
        core.device.free_memory(memory, None);
    }
}

fn create_storage(
    core: &VkCore,
    format: vk::Format,
    width: u32,
    height: u32,
    families: &[u32],
) -> Result<(vk::Image, vk::DeviceMemory, vk::ImageView)> {
    unsafe {
        ensure!(
            core.instance
                .get_physical_device_format_properties(core.physical_device, format)
                .optimal_tiling_features
                .contains(vk::FormatFeatureFlags::STORAGE_IMAGE),
            "format {format:?} does not support STORAGE_IMAGE"
        );
        let (sharing, count, ptr) = if families.len() > 1 {
            (vk::SharingMode::CONCURRENT, families.len() as u32, families.as_ptr())
        } else {
            (vk::SharingMode::EXCLUSIVE, 0, std::ptr::null())
        };
        let image = core.device.create_image(
            &vk::ImageCreateInfo {
                image_type: vk::ImageType::TYPE_2D,
                format,
                extent: vk::Extent3D { width, height, depth: 1 },
                mip_levels: 1,
                array_layers: 1,
                samples: vk::SampleCountFlags::TYPE_1,
                tiling: vk::ImageTiling::OPTIMAL,
                usage: vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_SRC,
                sharing_mode: sharing,
                queue_family_index_count: count,
                p_queue_family_indices: ptr,
                initial_layout: vk::ImageLayout::UNDEFINED,
                ..Default::default()
            },
            None,
        )?;
        let req = core.device.get_image_memory_requirements(image);
        let mt = core.find_memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
        let memory = core.device.allocate_memory(
            &vk::MemoryAllocateInfo {
                allocation_size: req.size,
                memory_type_index: mt,
                ..Default::default()
            },
            None,
        )?;
        core.device.bind_image_memory(image, memory, 0)?;
        let view = core.device.create_image_view(
            &vk::ImageViewCreateInfo {
                image,
                view_type: vk::ImageViewType::TYPE_2D,
                format,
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
        )?;
        Ok((image, memory, view))
    }
}

fn destroy_storage(core: &VkCore, image: vk::Image, memory: vk::DeviceMemory, view: vk::ImageView) {
    unsafe {
        core.device.destroy_image_view(view, None);
        core.device.destroy_image(image, None);
        core.device.free_memory(memory, None);
    }
}

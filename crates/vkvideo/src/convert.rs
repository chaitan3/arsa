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
    uv_image: vk::Image,
    uv_memory: vk::DeviceMemory,
    uv_view: vk::ImageView,
    layout: vk::ImageLayout,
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
        let mut families = vec![core.queue_family];
        if video_family != core.queue_family {
            families.push(video_family);
        }
        let (y_image, y_memory, y_view) =
            create_storage(core, vk::Format::R8_UNORM, width, height, &families)?;
        let (uv_image, uv_memory, uv_view) = match create_storage(
            core,
            vk::Format::R8G8_UNORM,
            width / 2,
            height / 2,
            &families,
        ) {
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
                    descriptor_type: vk::DescriptorType::STORAGE_IMAGE,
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
                    destroy_storage(core, uv_image, uv_memory, uv_view);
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
                    descriptor_count: 2,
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
            let infos = [
                vk::DescriptorImageInfo {
                    image_view: y_view,
                    image_layout: vk::ImageLayout::GENERAL,
                    ..Default::default()
                },
                vk::DescriptorImageInfo {
                    image_view: uv_view,
                    image_layout: vk::ImageLayout::GENERAL,
                    ..Default::default()
                },
            ];
            let writes = [
                vk::WriteDescriptorSet {
                    dst_set: set,
                    dst_binding: 1,
                    descriptor_count: 1,
                    descriptor_type: vk::DescriptorType::STORAGE_IMAGE,
                    p_image_info: &infos[0],
                    ..Default::default()
                },
                vk::WriteDescriptorSet {
                    dst_set: set,
                    dst_binding: 2,
                    descriptor_count: 1,
                    descriptor_type: vk::DescriptorType::STORAGE_IMAGE,
                    p_image_info: &infos[1],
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
                uv_image,
                uv_memory,
                uv_view,
                layout: vk::ImageLayout::UNDEFINED,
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
    ) -> Result<(vk::Image, vk::Image)> {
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
        core.one_shot_result(|cb| unsafe {
            let to_general = vk::ImageMemoryBarrier {
                old_layout: old,
                new_layout: vk::ImageLayout::GENERAL,
                src_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
                image: self.y_image,
                subresource_range: range,
                src_access_mask: if old == vk::ImageLayout::UNDEFINED {
                    vk::AccessFlags::empty()
                } else {
                    vk::AccessFlags::TRANSFER_READ
                },
                dst_access_mask: vk::AccessFlags::SHADER_WRITE,
                ..Default::default()
            };
            let to_uv = vk::ImageMemoryBarrier {
                image: self.uv_image,
                ..to_general
            };
            let barriers = [to_general, to_uv];
            core.device.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &barriers,
            );
            core.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            core.device.cmd_bind_descriptor_sets(
                cb,
                vk::PipelineBindPoint::COMPUTE,
                self.pipeline_layout,
                0,
                &[self.set],
                &[],
            );
            let pc = [width, height, 0, 0];
            core.device.cmd_push_constants(
                cb,
                self.pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                std::slice::from_raw_parts(pc.as_ptr() as *const u8, 16),
            );
            core.device.cmd_dispatch(cb, (width + 15) / 16, (height + 15) / 16, 1);
            let to_src = vk::ImageMemoryBarrier {
                old_layout: vk::ImageLayout::GENERAL,
                new_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                src_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
                image: self.y_image,
                subresource_range: range,
                src_access_mask: vk::AccessFlags::SHADER_WRITE,
                dst_access_mask: vk::AccessFlags::TRANSFER_READ,
                ..Default::default()
            };
            let to_src_uv = vk::ImageMemoryBarrier {
                image: self.uv_image,
                ..to_src
            };
            core.device.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_src, to_src_uv],
            );
            Ok(())
        })?;
        self.layout = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
        Ok((self.y_image, self.uv_image))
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
            self.device.destroy_image_view(self.uv_view, None);
            self.device.destroy_image(self.y_image, None);
            self.device.destroy_image(self.uv_image, None);
            self.device.free_memory(self.y_memory, None);
            self.device.free_memory(self.uv_memory, None);
        }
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

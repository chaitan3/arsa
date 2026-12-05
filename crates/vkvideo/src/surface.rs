//! Decoded NV12 surfaces kept on the GPU for sampling.

use std::sync::Arc;

use anyhow::{Context, Result};
use ash::vk;

use crate::device::ImageResource;

/// A decoded NV12 image and its single-plane views, ready for sampling.
///
/// The full image is a two-plane `G8_B8R8_2PLANE_420_UNORM` resource. [`image`]
/// returns that image for callers that need the whole NV12 image; [`y_view`]
/// and [`uv_view`] return `R8_UNORM` and `R8G8_UNORM` views of `PLANE_0` and
/// `PLANE_1` for shaders that sample the planes independently.
///
/// The surface keeps the decoder's output image alive. The plane views are
/// destroyed before the image when the surface is dropped.
///
/// [`image`]: DecodedSurface::image
/// [`y_view`]: DecodedSurface::y_view
/// [`uv_view`]: DecodedSurface::uv_view
pub struct DecodedSurface {
    // Keeps the output image (and its memory) alive for as long as the plane
    // views exist. The explicit Drop impl destroys the views before this field
    // is released.
    image: Arc<ImageResource>,
    y_view: vk::ImageView,
    uv_view: vk::ImageView,
    device: ash::Device,
    width: u32,
    height: u32,
}

impl DecodedSurface {
    pub(crate) fn new(
        device: &ash::Device,
        image: Arc<ImageResource>,
        width: u32,
        height: u32,
    ) -> Result<Self> {
        // Plane views are a convenience for tests/sampling. The production
        // video path copies the whole image and does not need them; Intel's
        // output image may not be MUTABLE_FORMAT.
        let y_view = create_plane_view(
            device,
            image.image,
            vk::ImageAspectFlags::PLANE_0,
            vk::Format::R8_UNORM,
        )
        .unwrap_or(vk::ImageView::null());
        let uv_view = if y_view == vk::ImageView::null() {
            vk::ImageView::null()
        } else {
            create_plane_view(
                device,
                image.image,
                vk::ImageAspectFlags::PLANE_1,
                vk::Format::R8G8_UNORM,
            )
            .unwrap_or(vk::ImageView::null())
        };
        Ok(Self {
            image,
            y_view,
            uv_view,
            device: device.clone(),
            width,
            height,
        })
    }

    /// The whole decoded NV12 image, currently in `SHADER_READ_ONLY_OPTIMAL`.
    pub fn image(&self) -> vk::Image {
        self.image.image
    }

    /// `R8_UNORM` view of luma plane (`PLANE_0`).
    pub fn y_view(&self) -> vk::ImageView {
        self.y_view
    }

    /// `R8G8_UNORM` view of interleaved chroma plane (`PLANE_1`).
    pub fn uv_view(&self) -> vk::ImageView {
        self.uv_view
    }

    /// Display width in pixels.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Display height in pixels.
    pub fn height(&self) -> u32 {
        self.height
    }
}

impl Drop for DecodedSurface {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_image_view(self.y_view, None);
            self.device.destroy_image_view(self.uv_view, None);
        }
    }
}


/// Y/UV plane views for an NV12 image, kept alive together.
pub(crate) struct PlaneViews {
    device: ash::Device,
    pub(crate) y: vk::ImageView,
    pub(crate) uv: vk::ImageView,
}

impl PlaneViews {
    pub(crate) fn new(device: &ash::Device, image: vk::Image) -> Result<Self> {
        let y = create_plane_view(
            device,
            image,
            vk::ImageAspectFlags::PLANE_0,
            vk::Format::R8_UNORM,
        )
        .context("create NV12 Y plane view")?;
        let uv = match create_plane_view(
            device,
            image,
            vk::ImageAspectFlags::PLANE_1,
            vk::Format::R8G8_UNORM,
        ) {
            Ok(view) => view,
            Err(e) => {
                unsafe { device.destroy_image_view(y, None) };
                return Err(e).context("create NV12 UV plane view");
            }
        };
        Ok(Self { device: device.clone(), y, uv })
    }
}

impl Drop for PlaneViews {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_image_view(self.y, None);
            self.device.destroy_image_view(self.uv, None);
        }
    }
}

fn create_plane_view(
    device: &ash::Device,
    image: vk::Image,
    aspect: vk::ImageAspectFlags,
    format: vk::Format,
) -> Result<vk::ImageView> {
    unsafe {
        Ok(device.create_image_view(
            &vk::ImageViewCreateInfo {
                image,
                view_type: vk::ImageViewType::TYPE_2D,
                format,
                components: vk::ComponentMapping {
                    r: vk::ComponentSwizzle::IDENTITY,
                    g: vk::ComponentSwizzle::IDENTITY,
                    b: vk::ComponentSwizzle::IDENTITY,
                    a: vk::ComponentSwizzle::IDENTITY,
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

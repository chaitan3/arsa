//! Headless Vulkan Video H.264/H.265/AV1 all-intra encode/decode vertical slice.
//!
//! This crate talks to the Vulkan Video APIs directly (`VK_KHR_video_queue`,
//! `VK_KHR_video_encode_queue`, `VK_KHR_video_decode_queue` and their H.264/
//! H.265 codec extensions). It deliberately does not create a surface or a
//! swapchain, so it works on headless machines and in tests that have no
//! display.
//!
//! The production API is [`H264Encoder`]/[`H264Decoder`],
//! [`H265Encoder`]/[`H265Decoder`] and [`Av1Encoder`]/[`Av1Decoder`]. All three
//! codecs operate on tightly packed NV12 frames and use host-visible staging
//! buffers at the API boundary: the encoder
//! accepts an [`Nv12Frame`] and returns Annex-B VCL packets plus the parameter
//! sets; the decoder accepts an Annex-B packet (the same VCL bytes, without
//! requiring the parameter sets to be repeated) and either returns an
//! [`Nv12Frame`] through host readback or keeps the NV12 image on the GPU as a
//! [`DecodedSurface`] for sampling.
//! The AV1 front end returns low-overhead OBU packets: `parameter_sets()` is a
//! temporal delimiter plus sequence header, and each encoded packet is a
//! temporal delimiter plus the driver-written frame OBU.
//!
//! Design constraints for this pass:
//! * 8-bit 4:2:0 (NV12) only.
//! * H.264 and H.265 all-intra (every frame is an IDR), AV1 all-intra key
//!   frames.
//! * AV1 encode structures missing from ash 0.38 are transcribed from the
//!   system Vulkan-Headers 1.4.363 in the private `av1_ffi` module.
//! * One Vulkan device owns the video queues. The encode and decode sessions
//!   are separate, so the same process can exercise a hardware round trip.
//! * No FFmpeg/GStreamer in the runtime path. Tests may use the `ffmpeg`
//!   command line tool, when available, only to validate the elementary stream.
//!
//! The implementation is intentionally a vertical slice rather than a general
//! transcoder: unsupported profiles, codecs, bit depths, or devices return an
//! explicit error instead of silently falling back to software.

mod av1;
mod av1_ffi;
mod av1_obu;
mod convert;
mod device;
mod frame;
mod h264;
mod h265;
mod nal;
mod rate_control;
mod nv12;
mod surface;
mod video;

pub use av1::{Av1Config, Av1Decoder, Av1Encoder};
pub use device::{VideoContext, VideoSupport};
pub use frame::EncodedFrame;
pub use h264::{H264Config, H264Decoder, H264Encoder};
pub use h265::{H265Config, H265Decoder, H265Encoder};
pub use nal::{h265_nal_units, h265_vcl_slice_offsets, nal_units, vcl_slice_offsets, NalUnit};
pub use nv12::Nv12Frame;
pub use surface::DecodedSurface;

/// Errors are ordinary [`anyhow::Error`]s; this alias keeps signatures short.
pub type Result<T> = anyhow::Result<T>;

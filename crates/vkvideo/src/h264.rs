//! H.264 all-intra Vulkan Video encoder and decoder.

use std::ffi::c_void;
use std::sync::Arc;

use anyhow::{bail, ensure, Context, Result};
use ash::vk;
use ash::vk::native::*;

use crate::device::{align_up, Buffer, ImageResource, VideoContext, VideoQueue};
use rdma_display_vkcore::{ReusableSubmit, VkCore};
use crate::frame::EncodedFrame;
use crate::surface::PlaneViews;
use crate::nal::nal_units;
use crate::nv12::Nv12Frame;
use crate::surface::DecodedSurface;
use crate::video::{
    copy_buffer_to_nv12, copy_nv12_to_buffer, create_encode_query_pool, decode_image_source,
    frame_bytes, image_barrier, reset_decode_session, EncodeResult, QueryPoolRes, Session,
};

const PROFILE_MAIN: StdVideoH264ProfileIdc = StdVideoH264ProfileIdc_STD_VIDEO_H264_PROFILE_IDC_MAIN;

/// Convert an H.264 `level_idc` byte (10, 30, 42, ...) into the Vulkan
/// `StdVideoH264LevelIdc` enum. The Vulkan enum is an ordinal (3.0 = 7,
/// 4.2 = 12, ...), not the wire-level `level_idc` value that is emitted in
/// the SPS and used in WebCodecs' `avc1.PPCCLL` codec string.
fn h264_level_idc(level_idc: u32) -> StdVideoH264LevelIdc {
    use ash::vk::native::*;
    match level_idc {
        10 => StdVideoH264LevelIdc_STD_VIDEO_H264_LEVEL_IDC_1_0,
        11 => StdVideoH264LevelIdc_STD_VIDEO_H264_LEVEL_IDC_1_1,
        12 => StdVideoH264LevelIdc_STD_VIDEO_H264_LEVEL_IDC_1_2,
        13 => StdVideoH264LevelIdc_STD_VIDEO_H264_LEVEL_IDC_1_3,
        20 => StdVideoH264LevelIdc_STD_VIDEO_H264_LEVEL_IDC_2_0,
        21 => StdVideoH264LevelIdc_STD_VIDEO_H264_LEVEL_IDC_2_1,
        22 => StdVideoH264LevelIdc_STD_VIDEO_H264_LEVEL_IDC_2_2,
        30 => StdVideoH264LevelIdc_STD_VIDEO_H264_LEVEL_IDC_3_0,
        31 => StdVideoH264LevelIdc_STD_VIDEO_H264_LEVEL_IDC_3_1,
        32 => StdVideoH264LevelIdc_STD_VIDEO_H264_LEVEL_IDC_3_2,
        40 => StdVideoH264LevelIdc_STD_VIDEO_H264_LEVEL_IDC_4_0,
        41 => StdVideoH264LevelIdc_STD_VIDEO_H264_LEVEL_IDC_4_1,
        42 => StdVideoH264LevelIdc_STD_VIDEO_H264_LEVEL_IDC_4_2,
        50 => StdVideoH264LevelIdc_STD_VIDEO_H264_LEVEL_IDC_5_0,
        51 => StdVideoH264LevelIdc_STD_VIDEO_H264_LEVEL_IDC_5_1,
        52 => StdVideoH264LevelIdc_STD_VIDEO_H264_LEVEL_IDC_5_2,
        60 => StdVideoH264LevelIdc_STD_VIDEO_H264_LEVEL_IDC_6_0,
        61 => StdVideoH264LevelIdc_STD_VIDEO_H264_LEVEL_IDC_6_1,
        62 => StdVideoH264LevelIdc_STD_VIDEO_H264_LEVEL_IDC_6_2,
        _ => StdVideoH264LevelIdc_STD_VIDEO_H264_LEVEL_IDC_5_2,
    }
}
const CHROMA_420: StdVideoH264ChromaFormatIdc =
    StdVideoH264ChromaFormatIdc_STD_VIDEO_H264_CHROMA_FORMAT_IDC_420;
const POC_TYPE_0: StdVideoH264PocType = StdVideoH264PocType_STD_VIDEO_H264_POC_TYPE_0;
const SLICE_TYPE_I: StdVideoH264SliceType = StdVideoH264SliceType_STD_VIDEO_H264_SLICE_TYPE_I;
const PICTURE_TYPE_IDR: StdVideoH264PictureType =
    StdVideoH264PictureType_STD_VIDEO_H264_PICTURE_TYPE_IDR;
const WEIGHTED_BIPRED_DEFAULT: StdVideoH264WeightedBipredIdc =
    StdVideoH264WeightedBipredIdc_STD_VIDEO_H264_WEIGHTED_BIPRED_IDC_DEFAULT;
const DEBLOCKING_ENABLED: StdVideoH264DisableDeblockingFilterIdc =
    StdVideoH264DisableDeblockingFilterIdc_STD_VIDEO_H264_DISABLE_DEBLOCKING_FILTER_IDC_DISABLED;
const CABAC_INIT_0: StdVideoH264CabacInitIdc =
    StdVideoH264CabacInitIdc_STD_VIDEO_H264_CABAC_INIT_IDC_0;

/// Encoder configuration for one H.264 all-intra session.
#[derive(Clone, Copy, Debug)]
pub struct H264Config {
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    /// Constant QP in the H.264 range (0..=51).
    pub qp: u32,
    /// Upper bound for one encoded packet / decoded input packet.
    ///
    /// The default is `max(1 MiB, width * height * 4)`; all-intra streams of
    /// noisy content can grow, so callers may raise it.
    pub max_packet_size: u64,
    /// Target bitrate in kbit/s. Zero keeps the encoder at a fixed QP; a
    /// non-zero target enables a per-frame closed-loop QP adjustment (the
    /// all-intra Vulkan path has no hardware rate-control mode configured).
    pub bitrate_kbps: u32,
}

impl H264Config {
    pub fn new(width: u32, height: u32, fps: u32) -> Self {
        let max_packet_size = (width as u64)
            .saturating_mul(height as u64)
            .saturating_mul(4)
            .max(1 << 20);
        Self {
            width,
            height,
            fps,
            qp: 26,
            max_packet_size,
            bitrate_kbps: 0,
        }
    }

    pub fn with_qp(mut self, qp: u32) -> Self {
        self.qp = qp;
        self
    }

    pub fn with_bitrate_kbps(mut self, bitrate_kbps: u32) -> Self {
        self.bitrate_kbps = bitrate_kbps;
        self
    }

    pub fn with_max_packet_size(mut self, bytes: u64) -> Self {
        self.max_packet_size = bytes.max(1);
        self
    }

    fn validate(&self) -> Result<()> {
        ensure!(
            self.width > 0 && self.height > 0,
            "H.264 dimensions must be non-zero"
        );
        ensure!(
            self.width % 2 == 0 && self.height % 2 == 0,
            "H.264 NV12 dimensions must be even (got {}x{})",
            self.width,
            self.height
        );
        ensure!(self.fps > 0, "H.264 fps must be non-zero");
        ensure!(self.qp <= 51, "H.264 QP {} is outside 0..=51", self.qp);
        ensure!(self.max_packet_size > 0, "max packet size must be non-zero");
        Ok(())
    }
}

#[derive(Clone, Copy, Debug)]
struct EncodeCaps {
    min_size_align: u64,
    max_width: u32,
    max_height: u32,
    min_width: u32,
    min_height: u32,
    max_dpb_slots: u32,
    std_header_version: vk::ExtensionProperties,
    rate_control_modes: vk::VideoEncodeRateControlModeFlagsKHR,
    min_qp: i32,
    max_qp: i32,
}

#[derive(Clone, Copy, Debug)]
struct DecodeCaps {
    min_size_align: u64,
    max_width: u32,
    max_height: u32,
    min_width: u32,
    min_height: u32,
    max_dpb_slots: u32,
    decode_flags: vk::VideoDecodeCapabilityFlagsKHR,
    std_header_version: vk::ExtensionProperties,
}

/// A boxed H.264 encode profile whose `pNext` pointer stays valid after the
/// containing value moves.
struct EncodeProfile {
    _h264: Box<vk::VideoEncodeH264ProfileInfoKHR<'static>>,
    profile: vk::VideoProfileInfoKHR<'static>,
}

impl EncodeProfile {
    fn main() -> Self {
        let h264 = Box::new(vk::VideoEncodeH264ProfileInfoKHR {
            std_profile_idc: PROFILE_MAIN,
            ..Default::default()
        });
        let profile = vk::VideoProfileInfoKHR {
            p_next: &*h264 as *const _ as *const c_void,
            video_codec_operation: vk::VideoCodecOperationFlagsKHR::ENCODE_H264,
            chroma_subsampling: vk::VideoChromaSubsamplingFlagsKHR::TYPE_420,
            luma_bit_depth: vk::VideoComponentBitDepthFlagsKHR::TYPE_8,
            chroma_bit_depth: vk::VideoComponentBitDepthFlagsKHR::TYPE_8,
            ..Default::default()
        };
        Self {
            _h264: h264,
            profile,
        }
    }

    fn profile(&self) -> &vk::VideoProfileInfoKHR<'static> {
        &self.profile
    }
}

struct DecodeProfile {
    _h264: Box<vk::VideoDecodeH264ProfileInfoKHR<'static>>,
    profile: vk::VideoProfileInfoKHR<'static>,
}

impl DecodeProfile {
    fn main() -> Self {
        let h264 = Box::new(vk::VideoDecodeH264ProfileInfoKHR {
            std_profile_idc: PROFILE_MAIN,
            picture_layout: vk::VideoDecodeH264PictureLayoutFlagsKHR::PROGRESSIVE,
            ..Default::default()
        });
        let profile = vk::VideoProfileInfoKHR {
            p_next: &*h264 as *const _ as *const c_void,
            video_codec_operation: vk::VideoCodecOperationFlagsKHR::DECODE_H264,
            chroma_subsampling: vk::VideoChromaSubsamplingFlagsKHR::TYPE_420,
            luma_bit_depth: vk::VideoComponentBitDepthFlagsKHR::TYPE_8,
            chroma_bit_depth: vk::VideoComponentBitDepthFlagsKHR::TYPE_8,
            ..Default::default()
        };
        Self {
            _h264: h264,
            profile,
        }
    }

    fn profile(&self) -> &vk::VideoProfileInfoKHR<'static> {
        &self.profile
    }
}

/// SPS/PPS and the VUI storage that the SPS points into.
struct H264Params {
    /// Must stay boxed so `sps.pSequenceParameterSetVui` remains stable.
    _vui: Box<StdVideoH264SequenceParameterSetVui>,
    sps: StdVideoH264SequenceParameterSet,
    pps: StdVideoH264PictureParameterSet,
}

impl H264Params {
    fn new(width: u32, height: u32, fps: u32) -> Result<Self> {
        unsafe {
            let mb_w = (width + 15) & !15;
            let mb_h = (height + 15) & !15;

            let mut vui_flags: StdVideoH264SpsVuiFlags = std::mem::zeroed();
            vui_flags.set_timing_info_present_flag(1);
            vui_flags.set_fixed_frame_rate_flag(1);
            // Signal the all-intra, zero-reorder stream properties. Without
            // this flag the VUI max_num_reorder_frames/max_dec_frame_buffering
            // fields are not emitted, and some hardware decoders (notably
            // Exynos c2.exynos.h264.decoder) assume the H.264 maximum output
            // delay (18 frames) and hold the first frames indefinitely on a
            // low-FPS stream.
            vui_flags.set_bitstream_restriction_flag(1);
            let mut vui: StdVideoH264SequenceParameterSetVui = std::mem::zeroed();
            vui.flags = vui_flags;
            vui.num_units_in_tick = 1;
            vui.time_scale = fps.saturating_mul(2);
            vui.max_num_reorder_frames = 0;
            vui.max_dec_frame_buffering = 1;
            let vui = Box::new(vui);

            let mut sps_flags: StdVideoH264SpsFlags = std::mem::zeroed();
            sps_flags.set_direct_8x8_inference_flag(1);
            sps_flags.set_frame_mbs_only_flag(1);
            sps_flags.set_vui_parameters_present_flag(1);

            let crop_right = mb_w - width;
            let crop_bottom = mb_h - height;
            if crop_right != 0 || crop_bottom != 0 {
                sps_flags.set_frame_cropping_flag(1);
            }

            let mut sps: StdVideoH264SequenceParameterSet = std::mem::zeroed();
            sps.flags = sps_flags;
            sps.profile_idc = PROFILE_MAIN;
            sps.level_idc = h264_level_idc(crate::rate_control::choose_h264_level(
                (mb_w / 16) * (mb_h / 16),
                (mb_w / 16) * (mb_h / 16) * fps.max(1),
            ));
            sps.chroma_format_idc = CHROMA_420;
            sps.seq_parameter_set_id = 0;
            sps.bit_depth_luma_minus8 = 0;
            sps.bit_depth_chroma_minus8 = 0;
            sps.log2_max_frame_num_minus4 = 0;
            sps.pic_order_cnt_type = POC_TYPE_0;
            sps.log2_max_pic_order_cnt_lsb_minus4 = 4;
            sps.max_num_ref_frames = 1;
            sps.pic_width_in_mbs_minus1 = mb_w / 16 - 1;
            sps.pic_height_in_map_units_minus1 = mb_h / 16 - 1;
            // H.264 crop units are chroma samples for 4:2:0.
            sps.frame_crop_right_offset = crop_right / 2;
            sps.frame_crop_bottom_offset = crop_bottom / 2;
            sps.pSequenceParameterSetVui = &*vui as *const _;

            let mut pps_flags: StdVideoH264PpsFlags = std::mem::zeroed();
            pps_flags.set_deblocking_filter_control_present_flag(1);
            pps_flags.set_entropy_coding_mode_flag(1);
            let mut pps: StdVideoH264PictureParameterSet = std::mem::zeroed();
            pps.flags = pps_flags;
            pps.seq_parameter_set_id = 0;
            pps.pic_parameter_set_id = 0;
            pps.num_ref_idx_l0_default_active_minus1 = 0;
            pps.num_ref_idx_l1_default_active_minus1 = 0;
            pps.weighted_bipred_idc = WEIGHTED_BIPRED_DEFAULT;
            pps.pic_init_qp_minus26 = 0;
            pps.pic_init_qs_minus26 = 0;
            pps.chroma_qp_index_offset = 0;
            pps.second_chroma_qp_index_offset = 0;

            Ok(Self {
                _vui: vui,
                sps,
                pps,
            })
        }
    }
}

impl H264Params {
    fn apply_pps(&mut self, nal: &[u8]) -> Result<()> {
        ensure!(nal.len() >= 2 && nal[0] & 0x1f == 8, "not a PPS NAL");
        let payload = &nal[1..];
        let mut raw = Vec::with_capacity(payload.len());
        let mut i = 0;
        while i < payload.len() {
            if i + 2 < payload.len() && payload[i] == 0 && payload[i + 1] == 0 && payload[i + 2] == 3 {
                raw.push(0);
                raw.push(0);
                i += 3;
            } else {
                raw.push(payload[i]);
                i += 1;
            }
        }
        let mut br = BitReader::new(&raw);
        let pps_id = br.ue()?;
        let sps_id = br.ue()?;
        let cabac = br.bit()?;
        let bottom = br.bit()?;
        let slice_groups = br.ue()?;
        ensure!(
            slice_groups == 0,
            "PPS slice groups are not supported (num_slice_groups_minus1={slice_groups})"
        );
        let ref_l0 = br.ue()?.saturating_sub(1);
        let ref_l1 = br.ue()?.saturating_sub(1);
        let weighted_pred = br.bit()?;
        let weighted_bipred = br.bits(2)?;
        let qp = br.se()?;
        let qs = br.se()?;
        let chroma_qp = br.se()?;
        let deblock = br.bit()?;
        let constrained = br.bit()?;
        let redundant = br.bit()?;
        let mut transform_8x8 = 0;
        let mut second_chroma_qp = 0;
        if br.more_rbsp_data() {
            transform_8x8 = br.bit()?;
            let scaling_present = br.bit()?;
            ensure!(
                scaling_present == 0,
                "PPS 8x8 scaling lists are not supported"
            );
            second_chroma_qp = br.se()?;
        }
        self.pps.seq_parameter_set_id = sps_id as u8;
        self.pps.pic_parameter_set_id = pps_id as u8;
        self.pps.num_ref_idx_l0_default_active_minus1 = ref_l0 as u8;
        self.pps.num_ref_idx_l1_default_active_minus1 = ref_l1 as u8;
        self.pps.pic_init_qp_minus26 = qp as i8;
        self.pps.pic_init_qs_minus26 = qs as i8;
        self.pps.chroma_qp_index_offset = chroma_qp as i8;
        self.pps.second_chroma_qp_index_offset = second_chroma_qp as i8;
        self.pps.flags.set_entropy_coding_mode_flag(cabac);
        self.pps.flags.set_bottom_field_pic_order_in_frame_present_flag(bottom);
        self.pps.flags.set_weighted_pred_flag(weighted_pred);
        self.pps.flags.set_transform_8x8_mode_flag(transform_8x8);
        self.pps
            .flags
            .set_deblocking_filter_control_present_flag(deblock);
        self.pps.flags.set_constrained_intra_pred_flag(constrained);
        self.pps.flags.set_redundant_pic_cnt_present_flag(redundant);
        self.pps.weighted_bipred_idc = match weighted_bipred {
            0 => WEIGHTED_BIPRED_DEFAULT,
            1 => StdVideoH264WeightedBipredIdc_STD_VIDEO_H264_WEIGHTED_BIPRED_IDC_EXPLICIT,
            _ => StdVideoH264WeightedBipredIdc_STD_VIDEO_H264_WEIGHTED_BIPRED_IDC_IMPLICIT,
        };
        Ok(())
    }
}

struct BitReader<'a> { data: &'a [u8], bit: usize }
impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self { Self { data, bit: 0 } }
    /// True while at least one RBSP bit remains before the trailing
    /// `rbsp_stop_one_bit` and its byte-alignment zeros.
    fn more_rbsp_data(&self) -> bool {
        for i in (0..self.data.len()).rev() {
            let byte = self.data[i];
            if byte != 0 {
                let last_one = i * 8 + byte.leading_zeros() as usize;
                return self.bit < last_one;
            }
        }
        false
    }
    fn bit(&mut self) -> Result<u32> {
        ensure!(self.bit < self.data.len() * 8, "truncated PPS");
        let v = (self.data[self.bit / 8] >> (7 - (self.bit % 8))) & 1;
        self.bit += 1;
        Ok(v as u32)
    }
    fn bits(&mut self, n: u32) -> Result<u32> {
        let mut v = 0;
        for _ in 0..n { v = (v << 1) | self.bit()?; }
        Ok(v)
    }
    fn ue(&mut self) -> Result<u32> {
        let mut zeros = 0;
        while self.bit()? == 0 {
            zeros += 1;
            ensure!(zeros < 32, "invalid Exp-Golomb code");
        }
        Ok((1u32 << zeros) - 1 + self.bits(zeros)?)
    }
    fn se(&mut self) -> Result<i32> {
        let v = self.ue()? as i64;
        Ok(if v & 1 != 0 { ((v + 1) / 2) as i32 } else { (-(v / 2)) as i32 })
    }
}

impl Session {
    fn create_encode_params(&mut self, p: &H264Params) -> Result<()> {
        let add = vk::VideoEncodeH264SessionParametersAddInfoKHR {
            std_sps_count: 1,
            p_std_sp_ss: &p.sps,
            std_pps_count: 1,
            p_std_pp_ss: &p.pps,
            ..Default::default()
        };
        let h264 = vk::VideoEncodeH264SessionParametersCreateInfoKHR {
            max_std_sps_count: 1,
            max_std_pps_count: 1,
            p_parameters_add_info: &add,
            ..Default::default()
        };
        self.create_params(&vk::VideoSessionParametersCreateInfoKHR {
            p_next: &h264 as *const _ as *const c_void,
            video_session: self.handle(),
            ..Default::default()
        })
    }

    fn create_decode_params(&mut self, p: &H264Params) -> Result<()> {
        let add = vk::VideoDecodeH264SessionParametersAddInfoKHR {
            std_sps_count: 1,
            p_std_sp_ss: &p.sps,
            std_pps_count: 1,
            p_std_pp_ss: &p.pps,
            ..Default::default()
        };
        let h264 = vk::VideoDecodeH264SessionParametersCreateInfoKHR {
            max_std_sps_count: 1,
            max_std_pps_count: 1,
            p_parameters_add_info: &add,
            ..Default::default()
        };
        self.create_params(&vk::VideoSessionParametersCreateInfoKHR {
            p_next: &h264 as *const _ as *const c_void,
            video_session: self.handle(),
            ..Default::default()
        })
    }
}

/// Hardware H.264 all-intra encoder.
pub struct H264Encoder {
    config: H264Config,
    rate: crate::rate_control::RateController,
    queue: VideoQueue,
    session: Session,
    header: Vec<u8>,
    input: ImageResource,
    input_views: PlaneViews,
    input_layout: vk::ImageLayout,
    converter: Option<crate::convert::BgraNv12Converter>,
    submit: ReusableSubmit,
    dpb: [ImageResource; 2],
    staging: Buffer,
    bitstream: Buffer,
    bitstream_range: u64,
    query_pool: QueryPoolRes,
    frame_index: u64,
    // Keep the context last: it must outlive the resources above.
    context: Arc<VideoContext>,
}

impl H264Encoder {
    /// Create an encoder on the device's H.264 encode queue.
    pub fn new(context: Arc<VideoContext>, config: H264Config) -> Result<Self> {
        config.validate()?;
        ensure!(
            context.support().h264_encode,
            "device {} has no H.264 encode support",
            context.support().device_name
        );

        let profile = EncodeProfile::main();
        let caps = query_encode_caps(&context, profile.profile())?;
        ensure!(
            config.width >= caps.min_width
                && config.height >= caps.min_height
                && config.width <= caps.max_width
                && config.height <= caps.max_height,
            "{}x{} outside encoder coded extent range {}x{}..{}x{}",
            config.width,
            config.height,
            caps.min_width,
            caps.min_height,
            caps.max_width,
            caps.max_height
        );
        ensure!(
            caps.max_dpb_slots >= 2,
            "encoder needs at least 2 DPB slots, device reports {}",
            caps.max_dpb_slots
        );
        ensure!(
            caps.rate_control_modes
                .contains(vk::VideoEncodeRateControlModeFlagsKHR::DISABLED),
            "encoder does not support disabled rate control (constant QP)"
        );
        ensure!(
            config.qp as i32 >= caps.min_qp && config.qp as i32 <= caps.max_qp,
            "QP {} outside encoder range {}..={}",
            config.qp,
            caps.min_qp,
            caps.max_qp
        );

        let src_usage =
            vk::ImageUsageFlags::VIDEO_ENCODE_SRC_KHR | vk::ImageUsageFlags::TRANSFER_DST;
        ensure!(
            context.nv12_supported(profile.profile(), src_usage)?,
            "encoder profile does not support NV12 source images"
        );
        ensure!(
            context.nv12_supported(profile.profile(), vk::ImageUsageFlags::VIDEO_ENCODE_DPB_KHR)?,
            "encoder profile does not support NV12 DPB images"
        );

        let queue = *context.encode_queue()?;
        let extent = vk::Extent2D {
            width: config.width,
            height: config.height,
        };
        let mut session = Session::new(
            &context,
            profile.profile(),
            queue.family,
            extent,
            2,
            0,
            &caps.std_header_version,
            std::ptr::null(),
        )?;

        let params = H264Params::new(config.width, config.height, config.fps)?;
        session.create_encode_params(&params)?;
        let header = retrieve_encoded_header(&context, session.params())?;
        ensure!(
            !header.is_empty(),
            "driver returned an empty H.264 parameter-set header"
        );

        let query_pool = create_encode_query_pool(&context, profile.profile())?;
        let submit = ReusableSubmit::new(&context.device, queue.queue, queue.family)?;

        let input = context.create_nv12_image(
            config.width,
            config.height,
            src_usage,
            &context.nv12_queue_families(queue.family),
            profile.profile(),
        )?;
        let input_views = PlaneViews::new(&context.device, input.image)?;
        let dpb0 = context.create_nv12_image(
            config.width,
            config.height,
            vk::ImageUsageFlags::VIDEO_ENCODE_DPB_KHR,
            &[queue.family],
            profile.profile(),
        )?;
        let dpb1 = context.create_nv12_image(
            config.width,
            config.height,
            vk::ImageUsageFlags::VIDEO_ENCODE_DPB_KHR,
            &[queue.family],
            profile.profile(),
        )?;

        let frame_bytes = frame_bytes(config.width, config.height);
        let staging = context.create_buffer(
            frame_bytes,
            vk::BufferUsageFlags::TRANSFER_SRC,
            &[queue.family],
            None,
            true,
        )?;
        let bitstream_size = align_up(config.max_packet_size, caps.min_size_align);
        let bitstream = context.create_buffer(
            bitstream_size,
            vk::BufferUsageFlags::VIDEO_ENCODE_DST_KHR,
            &[queue.family],
            Some(profile.profile()),
            true,
        )?;
        let bitstream_range = align_up(bitstream_size, caps.min_size_align);

        // DPB images are only used by the video encode stage.
        context.one_shot(&queue, |cb| unsafe {
            let dev = &context.device;
            for img in [&dpb0, &dpb1] {
                image_barrier(
                    dev,
                    cb,
                    img.image,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::VIDEO_ENCODE_DPB_KHR,
                    vk::PipelineStageFlags2::NONE,
                    vk::AccessFlags2::NONE,
                    vk::PipelineStageFlags2::VIDEO_ENCODE_KHR,
                    vk::AccessFlags2::VIDEO_ENCODE_READ_KHR
                        | vk::AccessFlags2::VIDEO_ENCODE_WRITE_KHR,
                );
            }
            Ok(())
        })?;

        reset_encode_session(
            &context,
            &queue,
            session.handle(),
            session.params(),
            caps.rate_control_modes,
        )?;

        let rate = crate::rate_control::RateController::new(config.qp, config.bitrate_kbps, config.fps);
        Ok(Self {
            config,
            rate,
            queue,
            session,
            header,
            input,
            input_views,
            input_layout: vk::ImageLayout::UNDEFINED,
            converter: None,
            submit,
            dpb: [dpb0, dpb1],
            staging,
            bitstream,
            bitstream_range,
            query_pool,
            frame_index: 0,
            context,
        })
    }

    pub fn config(&self) -> H264Config {
        self.config
    }

    /// The SPS/PPS Annex-B header for this session. Send this once before the
    /// first packet.
    pub fn parameter_sets(&self) -> &[u8] {
        &self.header
    }

    /// Encode one frame as an IDR picture.
    pub fn encode(&mut self, frame: &Nv12Frame) -> Result<EncodedFrame> {
        self.encode_impl(Some(frame), None)
    }

    /// The encoder-owned NV12 input image's Y/UV plane views. A caller can
    /// fill these views on a shared graphics/compute queue before
    /// [`encode_bgra_scanout`](Self::encode_bgra_scanout).
    pub fn input_plane_views(&self) -> (vk::ImageView, vk::ImageView) {
        (self.input_views.y, self.input_views.uv)
    }

    /// Preflight the GPU scanout converter so a session can choose the
    /// texture-direct path before the first frame.
    pub fn prepare_bgra_scanout(&mut self, core: &VkCore) -> Result<()> {
        if self.converter.is_none() {
            self.converter = Some(crate::convert::BgraNv12Converter::new(
                core,
                self.queue.family,
                self.config.width,
                self.config.height,
            )?);
        }
        Ok(())
    }

    /// Convert a BGRA/RGBA scanout image directly into the encoder input on the
    /// shared graphics/compute queue, then encode it. No CPU pixel work or
    /// staging upload. `scanout_view` must be in SHADER_READ_ONLY_OPTIMAL.
    pub fn encode_bgra_scanout(
        &mut self,
        core: &VkCore,
        scanout_view: vk::ImageView,
    ) -> Result<EncodedFrame> {
        let (w, h) = (self.config.width, self.config.height);
        if self.converter.is_none() {
            self.converter = Some(crate::convert::BgraNv12Converter::new(
                core,
                self.queue.family,
                w,
                h,
            )?);
        }
        let images = self
            .converter
            .as_mut()
            .expect("converter initialized")
            .convert(core, scanout_view, w, h)?;
        self.encode_impl(None, Some(images))
    }

    fn encode_impl(&mut self, frame: Option<&Nv12Frame>, upload_images: Option<(vk::Image, vk::Buffer)>) -> Result<EncodedFrame> {
        let staging_buf = if let Some(frame) = frame {
            ensure!(
                frame.width() == self.config.width && frame.height() == self.config.height,
                "frame {}x{} != encoder {}x{}",
                frame.width(),
                frame.height(),
                self.config.width,
                self.config.height
            );
            // Upload through host-visible staging. The encode queue family on
            // the target also supports transfer, so no cross-queue ownership
            // transfer is required.
            self.staging.as_mut_slice().fill(0);
            self.staging.write(frame.as_slice())?;
            Some(self.staging.buffer)
        } else {
            None
        };

        let slot = (self.frame_index % 2) as usize;
        let old_input_layout = self.input_layout;
        let upload_images = upload_images;
        let input_image = self.input.image;
        let input_view = self.input.view;
        let dpb_view = self.dpb[slot].view;
        let bitstream = self.bitstream.buffer;
        let bitstream_range = self.bitstream_range;
        let session = self.session.handle();
        let session_params = self.session.params();
        let width = self.config.width;
        let height = self.config.height;
        let qp = self.rate.qp() as i32;
        let query_pool = self.query_pool.pool;

        // H.264 all-intra picture and slice parameters.
        let mut slice_flags: StdVideoEncodeH264SliceHeaderFlags = unsafe { std::mem::zeroed() };
        slice_flags.set_direct_spatial_mv_pred_flag(1);
        slice_flags.set_num_ref_idx_active_override_flag(0);
        let mut slice_header: StdVideoEncodeH264SliceHeader = unsafe { std::mem::zeroed() };
        slice_header.flags = slice_flags;
        slice_header.first_mb_in_slice = 0;
        slice_header.slice_type = SLICE_TYPE_I;
        slice_header.slice_alpha_c0_offset_div2 = 0;
        slice_header.slice_beta_offset_div2 = 0;
        slice_header.slice_qp_delta = 0;
        slice_header.cabac_init_idc = CABAC_INIT_0;
        slice_header.disable_deblocking_filter_idc = DEBLOCKING_ENABLED;
        let nalu_slice = vk::VideoEncodeH264NaluSliceInfoKHR {
            constant_qp: qp,
            p_std_slice_header: &slice_header,
            ..Default::default()
        };

        let mut ref_lists_flags: StdVideoEncodeH264ReferenceListsInfoFlags =
            unsafe { std::mem::zeroed() };
        ref_lists_flags.set_ref_pic_list_modification_flag_l0(0);
        ref_lists_flags.set_ref_pic_list_modification_flag_l1(0);
        let mut ref_lists: StdVideoEncodeH264ReferenceListsInfo = unsafe { std::mem::zeroed() };
        ref_lists.flags = ref_lists_flags;
        ref_lists.num_ref_idx_l0_active_minus1 = 0;
        ref_lists.num_ref_idx_l1_active_minus1 = 0;
        ref_lists.RefPicList0 = [0xff; 32];
        ref_lists.RefPicList1 = [0xff; 32];

        let mut pic_flags: StdVideoEncodeH264PictureInfoFlags = unsafe { std::mem::zeroed() };
        pic_flags.set_IdrPicFlag(1);
        pic_flags.set_is_reference(1);
        pic_flags.set_no_output_of_prior_pics_flag(1);
        pic_flags.set_long_term_reference_flag(0);
        pic_flags.set_adaptive_ref_pic_marking_mode_flag(0);
        let std_picture = StdVideoEncodeH264PictureInfo {
            flags: pic_flags,
            seq_parameter_set_id: 0,
            pic_parameter_set_id: 0,
            idr_pic_id: 0,
            primary_pic_type: PICTURE_TYPE_IDR,
            frame_num: 0,
            PicOrderCnt: 0,
            temporal_id: 0,
            reserved1: [0; 3],
            pRefLists: &ref_lists,
        };
        let h264_picture = vk::VideoEncodeH264PictureInfoKHR {
            nalu_slice_entry_count: 1,
            p_nalu_slice_entries: &nalu_slice,
            p_std_picture_info: &std_picture,
            generate_prefix_nalu: vk::FALSE,
            ..Default::default()
        };

        let mut ref_info_flags: StdVideoEncodeH264ReferenceInfoFlags =
            unsafe { std::mem::zeroed() };
        ref_info_flags.set_used_for_long_term_reference(0);
        let std_ref = StdVideoEncodeH264ReferenceInfo {
            flags: ref_info_flags,
            primary_pic_type: PICTURE_TYPE_IDR,
            FrameNum: 0,
            PicOrderCnt: 0,
            long_term_pic_num: 0,
            long_term_frame_idx: 0,
            temporal_id: 0,
        };
        let dpb_slot_info = vk::VideoEncodeH264DpbSlotInfoKHR {
            p_std_reference_info: &std_ref,
            ..Default::default()
        };
        let dpb_picture = vk::VideoPictureResourceInfoKHR {
            coded_offset: vk::Offset2D { x: 0, y: 0 },
            coded_extent: vk::Extent2D { width, height },
            base_array_layer: 0,
            image_view_binding: dpb_view,
            ..Default::default()
        };
        let begin_slot = vk::VideoReferenceSlotInfoKHR {
            p_next: &dpb_slot_info as *const _ as *const c_void,
            slot_index: -1,
            p_picture_resource: &dpb_picture,
            ..Default::default()
        };
        let encode_slot = vk::VideoReferenceSlotInfoKHR {
            p_next: &dpb_slot_info as *const _ as *const c_void,
            slot_index: slot as i32,
            p_picture_resource: &dpb_picture,
            ..Default::default()
        };
        let begin = vk::VideoBeginCodingInfoKHR {
            video_session: session,
            video_session_parameters: session_params,
            reference_slot_count: 1,
            p_reference_slots: &begin_slot,
            ..Default::default()
        };
        let src_picture = vk::VideoPictureResourceInfoKHR {
            coded_offset: vk::Offset2D { x: 0, y: 0 },
            coded_extent: vk::Extent2D { width, height },
            base_array_layer: 0,
            image_view_binding: input_view,
            ..Default::default()
        };
        let encode_info = vk::VideoEncodeInfoKHR {
            p_next: &h264_picture as *const _ as *const c_void,
            dst_buffer: bitstream,
            dst_buffer_offset: 0,
            dst_buffer_range: bitstream_range,
            src_picture_resource: src_picture,
            p_setup_reference_slot: &encode_slot,
            reference_slot_count: 0,
            p_reference_slots: std::ptr::null(),
            preceding_externally_encoded_bytes: 0,
            ..Default::default()
        };

        let context = self.context.clone();
        self.submit.run(|cb| unsafe {
            let dev = &context.device;
            if let Some(staging_buf) = staging_buf {
                // Content arrives from the host-visible staging buffer.
                let src_stage = if old_input_layout == vk::ImageLayout::UNDEFINED {
                    vk::PipelineStageFlags2::NONE
                } else {
                    vk::PipelineStageFlags2::VIDEO_ENCODE_KHR
                };
                let src_access = if old_input_layout == vk::ImageLayout::UNDEFINED {
                    vk::AccessFlags2::NONE
                } else {
                    vk::AccessFlags2::VIDEO_ENCODE_READ_KHR
                };
                image_barrier(
                    dev,
                    cb,
                    input_image,
                    old_input_layout,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    src_stage,
                    src_access,
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_WRITE,
                );
                copy_buffer_to_nv12(dev, cb, staging_buf, input_image, width, height);
                image_barrier(
                    dev,
                    cb,
                    input_image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::VIDEO_ENCODE_SRC_KHR,
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_WRITE,
                    vk::PipelineStageFlags2::VIDEO_ENCODE_KHR,
                    vk::AccessFlags2::VIDEO_ENCODE_READ_KHR,
                );
            } else if let Some((storage_y, storage_uv)) = upload_images {
                let src_stage = if old_input_layout == vk::ImageLayout::UNDEFINED {
                    vk::PipelineStageFlags2::NONE
                } else {
                    vk::PipelineStageFlags2::VIDEO_ENCODE_KHR
                };
                let src_access = if old_input_layout == vk::ImageLayout::UNDEFINED {
                    vk::AccessFlags2::NONE
                } else {
                    vk::AccessFlags2::VIDEO_ENCODE_READ_KHR
                };
                image_barrier(
                    dev,
                    cb,
                    input_image,
                    old_input_layout,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    src_stage,
                    src_access,
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_WRITE,
                );
                crate::video::copy_y_image_uv_buffer_to_nv12(
                    dev, cb, storage_y, storage_uv, input_image, width, height,
                );
                image_barrier(
                    dev,
                    cb,
                    input_image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::VIDEO_ENCODE_SRC_KHR,
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_WRITE,
                    vk::PipelineStageFlags2::VIDEO_ENCODE_KHR,
                    vk::AccessFlags2::VIDEO_ENCODE_READ_KHR,
                );
            }
            // The DPB image was pre-transitioned in new(); each IDR uses it as
            // the reconstructed picture so the stream is a normal reference
            // stream even though no P pictures follow.
            dev.cmd_reset_query_pool(cb, query_pool, 0, 1);
            let vq = context.video_queue_device.fp();
            let eq = context
                .video_encode_queue_device
                .as_ref()
                .expect("encode device")
                .fp();
            (vq.cmd_begin_video_coding_khr)(cb, &begin);
            dev.cmd_begin_query(cb, query_pool, 0, vk::QueryControlFlags::empty());
            (eq.cmd_encode_video_khr)(cb, &encode_info);
            dev.cmd_end_query(cb, query_pool, 0);
            (vq.cmd_end_video_coding_khr)(cb, &vk::VideoEndCodingInfoKHR::default());
            Ok(())
        })?;

        self.input_layout = vk::ImageLayout::VIDEO_ENCODE_SRC_KHR;

        let mut result = [EncodeResult::default(); 1];
        unsafe {
            context
                .device
                .get_query_pool_results(
                    self.query_pool.pool,
                    0,
                    &mut result,
                    vk::QueryResultFlags::WITH_STATUS_KHR | vk::QueryResultFlags::WAIT,
                )
                .context("vkGetQueryPoolResults(encode feedback)")?;
        }
        let status = result[0].status;
        if status == vk::QueryResultStatusKHR::INSUFFICIENTSTREAM_BUFFER_RANGE.as_raw() {
            bail!(
                "encoder bitstream buffer too small ({} bytes); increase the configured capacity",
                self.bitstream.size
            );
        }
        ensure!(
            status == vk::QueryResultStatusKHR::COMPLETE.as_raw(),
            "video encode failed with status {status}"
        );
        let offset = result[0].offset as u64;
        let size = result[0].size as u64;
        ensure!(
            size > 0 && offset.saturating_add(size) <= self.bitstream.size,
            "encoder returned invalid bitstream range offset={offset} size={size} buffer={}",
            self.bitstream.size
        );
        self.bitstream.finish_read();
        let data = self.bitstream.as_slice()[offset as usize..(offset + size) as usize].to_vec();
        let is_keyframe = nal_units(&data).iter().any(|u| u.is_idr(&data));
        ensure!(
            is_keyframe,
            "all-intra encoder produced a packet without an IDR NAL unit"
        );
        self.rate.observe(data.len());
        self.frame_index += 1;
        Ok(EncodedFrame {
            data,
            is_keyframe,
            pts: self.frame_index - 1,
        })
    }
}

/// Write the decoder's Annex-B bitstream from the VCL NAL units of `packet`
/// into `out`, returning the used length and slice offsets.
///
/// Only slice NAL units are copied, each with a three-byte start code.
/// SPS/PPS travel through the video session parameters. Intel ANV assumes the
/// start code at every `pSliceOffsets` entry is three bytes long; a four-byte
/// prefix (or parameter sets ahead of the slice) makes it parse the slice
/// header at the wrong byte and produce a corrupt picture.
fn write_vcl_bitstream(packet: &[u8], out: &mut [u8]) -> Result<(usize, Vec<u32>)> {
    let units = nal_units(packet);
    ensure!(
        units.iter().any(|u| u.is_idr(packet)),
        "decoder expects an all-intra IDR packet"
    );

    let mut len = 0usize;
    let mut slice_offsets = Vec::new();
    for unit in &units {
        if !unit.is_vcl(packet) {
            continue;
        }
        let slice = &packet[unit.header..unit.end];
        let end = len
            .checked_add(3 + slice.len())
            .context("H.264 bitstream length overflow")?;
        ensure!(
            end <= out.len(),
            "H.264 access unit {} bytes exceeds decoder input buffer {}",
            end,
            out.len()
        );
        let offset = u32::try_from(len)
            .map_err(|_| anyhow::anyhow!("H.264 slice offset does not fit in u32"))?;
        slice_offsets.push(offset);
        out[len..len + 3].copy_from_slice(&[0, 0, 1]);
        len += 3;
        out[len..len + slice.len()].copy_from_slice(slice);
        len += slice.len();
    }
    ensure!(!slice_offsets.is_empty(), "no H.264 VCL slice NAL unit found");
    Ok((len, slice_offsets))
}

/// Hardware H.264 all-intra decoder.
pub struct H264Decoder {
    config: H264Config,
    params: H264Params,
    last_pps: Option<Vec<u8>>,
    queue: VideoQueue,
    session: Session,
    output: [Arc<ImageResource>; 2],
    output_layout: [vk::ImageLayout; 2],
    src: Buffer,
    readback: Buffer,
    min_size_align: u64,
    frame_index: u64,
    submit: ReusableSubmit,
    // Keep the context last: it must outlive the resources above.
    context: Arc<VideoContext>,
}

impl H264Decoder {
    /// Create a decoder on the device's H.264 decode queue.
    pub fn new(context: Arc<VideoContext>, config: H264Config) -> Result<Self> {
        config.validate()?;
        ensure!(
            context.support().h264_decode,
            "device {} has no H.264 decode support",
            context.support().device_name
        );

        let profile = DecodeProfile::main();
        let caps = query_decode_caps(&context, profile.profile())?;
        ensure!(
            config.width >= caps.min_width
                && config.height >= caps.min_height
                && config.width <= caps.max_width
                && config.height <= caps.max_height,
            "{}x{} outside decoder coded extent range {}x{}..{}x{}",
            config.width,
            config.height,
            caps.min_width,
            caps.min_height,
            caps.max_width,
            caps.max_height
        );
        ensure!(
            caps.max_dpb_slots >= 2,
            "decoder needs at least 2 DPB slots, device reports {}",
            caps.max_dpb_slots
        );
        // The current NVIDIA implementation exposes COINCIDE only. Supporting
        // DISTINCT would require a second DPB image and a different barrier
        // layout; refuse explicitly rather than misusing the API.
        ensure!(
            caps.decode_flags
                .contains(vk::VideoDecodeCapabilityFlagsKHR::DPB_AND_OUTPUT_COINCIDE),
            "decoder only supports distinct output/DPB images, which this pass does not implement"
        );

        let dst_usage = vk::ImageUsageFlags::VIDEO_DECODE_DST_KHR
            | vk::ImageUsageFlags::VIDEO_DECODE_DPB_KHR
            | vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::SAMPLED;
        ensure!(
            context.nv12_supported(profile.profile(), dst_usage)?,
            "decoder profile does not support sampleable coincident NV12 output/DPB images (usage {dst_usage:?})"
        );

        let queue = *context.decode_queue()?;
        let submit = ReusableSubmit::new(&context.device, queue.queue, queue.family)?;
        let image_families = context.nv12_queue_families(queue.family);
        let extent = vk::Extent2D {
            width: config.width,
            height: config.height,
        };
        let mut session = Session::new(
            &context,
            profile.profile(),
            queue.family,
            extent,
            2,
            1,
            &caps.std_header_version,
            std::ptr::null(),
        )?;
        let params = H264Params::new(config.width, config.height, config.fps)?;
        session.create_decode_params(&params)?;

        let output0 = Arc::new(context.create_nv12_decoder_image(
            config.width,
            config.height,
            dst_usage,
            &image_families,
            profile.profile(),
        )?);
        let output1 = Arc::new(context.create_nv12_decoder_image(
            config.width,
            config.height,
            dst_usage,
            &image_families,
            profile.profile(),
        )?);

        let packet_capacity = align_up(config.max_packet_size, caps.min_size_align);
        let src = context.create_buffer(
            packet_capacity,
            vk::BufferUsageFlags::VIDEO_DECODE_SRC_KHR,
            &[queue.family],
            Some(profile.profile()),
            true,
        )?;
        let readback = context.create_buffer(
            frame_bytes(config.width, config.height),
            vk::BufferUsageFlags::TRANSFER_DST,
            &[queue.family],
            None,
            true,
        )?;

        reset_decode_session(&context, &queue, session.handle(), session.params())?;

        Ok(Self {
            config,
            params,
            last_pps: None,
            queue,
            session,
            output: [output0, output1],
            output_layout: [vk::ImageLayout::UNDEFINED; 2],
            src,
            readback,
            min_size_align: caps.min_size_align.max(1),
            frame_index: 0,
            submit,
            context,
        })
    }

    pub fn config(&self) -> H264Config {
        self.config
    }

    fn submit_decode(&mut self, packet: &[u8], to_surface: bool) -> Result<usize> {
        if !to_surface {
            ensure!(
                self.context.queue_family_supports_transfer(self.queue.family),
                "this decoder's video queue family has no TRANSFER support; use decode_surface() instead of decode()"
            );
        }
        ensure!(!packet.is_empty(), "empty H.264 packet");
        let src_size = self.src.size;
        let (bitstream_len, slice_offsets) = {
            let dst = self.src.as_mut_slice();
            write_vcl_bitstream(packet, dst)?
        };
        ensure!(
            bitstream_len as u64 <= src_size,
            "H.264 packet {bitstream_len} bytes exceeds decoder input buffer {src_size}"
        );
        let src_range = align_up(bitstream_len as u64, self.min_size_align);
        ensure!(
            src_range <= src_size,
            "aligned H.264 packet range {src_range} exceeds decoder input buffer {src_size}"
        );
        // Only the alignment tail is in the buffer range and not written by
        // the VCL copy; clearing the whole (potentially ~20 MB) mapped buffer
        // every frame was pure CPU/memory-bandwidth waste.
        if (bitstream_len as u64) < src_range {
            self.src.as_mut_slice()[bitstream_len..src_range as usize].fill(0);
        }

        if let Some(pps) = nal_units(packet)
            .into_iter()
            .find(|u| u.nal_unit_type(packet) == 8)
        {
            let pps = &packet[pps.header..pps.end];
            if self.last_pps.as_deref() != Some(pps) {
                let mut params = H264Params::new(
                    self.config.width,
                    self.config.height,
                    self.config.fps,
                )?;
                params.apply_pps(pps)?;
                self.session.replace_params(|s| s.create_decode_params(&params))?;
                self.params = params;
                self.last_pps = Some(pps.to_vec());
            }
        }

        let slot = (self.frame_index % 2) as usize;
        let old_layout = self.output_layout[slot];
        let output_image = self.output[slot].image;
        let output_view = self.output[slot].view;
        let src_buffer = self.src.buffer;
        let readback = self.readback.buffer;
        let session = self.session.handle();
        let session_params = self.session.params();
        let width = self.config.width;
        let height = self.config.height;

        let mut pic_flags: StdVideoDecodeH264PictureInfoFlags = unsafe { std::mem::zeroed() };
        pic_flags.set_field_pic_flag(0);
        pic_flags.set_is_intra(1);
        pic_flags.set_IdrPicFlag(1);
        pic_flags.set_bottom_field_flag(0);
        pic_flags.set_is_reference(1);
        pic_flags.set_complementary_field_pair(0);
        let std_picture = StdVideoDecodeH264PictureInfo {
            flags: pic_flags,
            seq_parameter_set_id: 0,
            pic_parameter_set_id: 0,
            reserved1: 0,
            reserved2: 0,
            frame_num: 0,
            idr_pic_id: 0,
            PicOrderCnt: [0, 0],
        };
        let h264_picture = vk::VideoDecodeH264PictureInfoKHR {
            p_std_picture_info: &std_picture,
            slice_count: slice_offsets.len() as u32,
            p_slice_offsets: slice_offsets.as_ptr(),
            ..Default::default()
        };

        let mut ref_flags: StdVideoDecodeH264ReferenceInfoFlags = unsafe { std::mem::zeroed() };
        ref_flags.set_top_field_flag(0);
        ref_flags.set_bottom_field_flag(0);
        ref_flags.set_used_for_long_term_reference(0);
        ref_flags.set_is_non_existing(0);
        let std_ref = StdVideoDecodeH264ReferenceInfo {
            flags: ref_flags,
            FrameNum: 0,
            reserved: 0,
            PicOrderCnt: [0, 0],
        };
        let dpb_slot_info = vk::VideoDecodeH264DpbSlotInfoKHR {
            p_std_reference_info: &std_ref,
            ..Default::default()
        };
        let picture = vk::VideoPictureResourceInfoKHR {
            coded_offset: vk::Offset2D { x: 0, y: 0 },
            coded_extent: vk::Extent2D { width, height },
            base_array_layer: 0,
            image_view_binding: output_view,
            ..Default::default()
        };
        let begin_slot = vk::VideoReferenceSlotInfoKHR {
            p_next: &dpb_slot_info as *const _ as *const c_void,
            slot_index: -1,
            p_picture_resource: &picture,
            ..Default::default()
        };
        let setup_slot = vk::VideoReferenceSlotInfoKHR {
            p_next: &dpb_slot_info as *const _ as *const c_void,
            slot_index: slot as i32,
            p_picture_resource: &picture,
            ..Default::default()
        };
        let begin = vk::VideoBeginCodingInfoKHR {
            video_session: session,
            video_session_parameters: session_params,
            reference_slot_count: 1,
            p_reference_slots: &begin_slot,
            ..Default::default()
        };
        let decode_info = vk::VideoDecodeInfoKHR {
            p_next: &h264_picture as *const _ as *const c_void,
            src_buffer,
            src_buffer_offset: 0,
            src_buffer_range: src_range,
            dst_picture_resource: picture,
            p_setup_reference_slot: &setup_slot,
            reference_slot_count: 0,
            p_reference_slots: std::ptr::null(),
            ..Default::default()
        };

        let context = self.context.clone();
        self.submit.run(|cb| unsafe {
            let dev = &context.device;
            let (src_stage, src_access) = decode_image_source(old_layout);
            image_barrier(
                dev,
                cb,
                output_image,
                old_layout,
                vk::ImageLayout::VIDEO_DECODE_DPB_KHR,
                src_stage,
                src_access,
                vk::PipelineStageFlags2::VIDEO_DECODE_KHR,
                vk::AccessFlags2::VIDEO_DECODE_READ_KHR | vk::AccessFlags2::VIDEO_DECODE_WRITE_KHR,
            );
            let vq = context.video_queue_device.fp();
            let dq = context
                .video_decode_queue_device
                .as_ref()
                .expect("decode device")
                .fp();
            (vq.cmd_begin_video_coding_khr)(cb, &begin);
            (dq.cmd_decode_video_khr)(cb, &decode_info);
            (vq.cmd_end_video_coding_khr)(cb, &vk::VideoEndCodingInfoKHR::default());
            if to_surface {
                image_barrier(
                    dev,
                    cb,
                    output_image,
                    vk::ImageLayout::VIDEO_DECODE_DPB_KHR,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::PipelineStageFlags2::VIDEO_DECODE_KHR,
                    vk::AccessFlags2::VIDEO_DECODE_WRITE_KHR,
                    // The final transition runs on the video decode queue,
                    // whose family may not support graphics/compute stages.
                    // ALL_COMMANDS is valid there; the client waits on the
                    // submission fence before sampling from the graphics
                    // queue.
                    vk::PipelineStageFlags2::ALL_COMMANDS,
                    vk::AccessFlags2::MEMORY_READ,
                );
            } else {
                image_barrier(
                    dev,
                    cb,
                    output_image,
                    vk::ImageLayout::VIDEO_DECODE_DPB_KHR,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::PipelineStageFlags2::VIDEO_DECODE_KHR,
                    vk::AccessFlags2::VIDEO_DECODE_WRITE_KHR,
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_READ,
                );
                copy_nv12_to_buffer(dev, cb, output_image, readback, width, height);
            }
            Ok(())
        })?;

        self.output_layout[slot] = if to_surface {
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        } else {
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL
        };
        Ok(slot)
    }

    /// Decode one Annex-B H.264 packet containing VCL slice NAL unit(s).
    ///
    /// Parameter sets are expected to match the encoder's
    /// [`H264Encoder::parameter_sets`] and are supplied to the decoder session
    /// at creation time.
    pub fn decode(&mut self, packet: &[u8]) -> Result<Nv12Frame> {
        self.submit_decode(packet, false)?;
        self.readback.finish_read();
        let frame =
            Nv12Frame::from_slice(self.config.width, self.config.height, self.readback.as_slice())?;
        self.frame_index += 1;
        Ok(frame)
    }

    /// Decode one Annex-B H.264 packet and keep the NV12 output on the GPU.
    ///
    /// This performs the same all-intra decode submission as [`decode`] but
    /// leaves the image in `SHADER_READ_ONLY_OPTIMAL` and returns plane views
    /// instead of copying bytes to host memory.
    ///
    /// [`decode`]: H264Decoder::decode
    pub fn decode_surface(&mut self, packet: &[u8]) -> Result<DecodedSurface> {
        let slot = self.submit_decode(packet, true)?;
        let width = self.config.width;
        let height = self.config.height;
        let surface = DecodedSurface::new(
            &self.context.device,
            Arc::clone(&self.output[slot]),
            width,
            height,
        )?;
        self.frame_index += 1;
        Ok(surface)
    }
}

fn query_encode_caps(
    ctx: &VideoContext,
    profile: &vk::VideoProfileInfoKHR<'_>,
) -> Result<EncodeCaps> {
    unsafe {
        let mut h264 = vk::VideoEncodeH264CapabilitiesKHR::default();
        let mut encode = vk::VideoEncodeCapabilitiesKHR::default();
        encode.p_next = &mut h264 as *mut _ as *mut c_void;
        let mut caps = vk::VideoCapabilitiesKHR::default();
        caps.p_next = &mut encode as *mut _ as *mut c_void;
        let fp = ctx.video_queue_instance.fp();
        let r = (fp.get_physical_device_video_capabilities_khr)(
            ctx.physical_device,
            profile,
            &mut caps,
        );
        if r != vk::Result::SUCCESS {
            bail!("vkGetPhysicalDeviceVideoCapabilitiesKHR(H264 encode) failed: {r:?}");
        }
        Ok(EncodeCaps {
            min_size_align: caps.min_bitstream_buffer_size_alignment.max(1),
            max_width: caps.max_coded_extent.width,
            max_height: caps.max_coded_extent.height,
            min_width: caps.min_coded_extent.width,
            min_height: caps.min_coded_extent.height,
            max_dpb_slots: caps.max_dpb_slots,
            std_header_version: caps.std_header_version,
            rate_control_modes: encode.rate_control_modes,
            min_qp: h264.min_qp,
            max_qp: h264.max_qp,
        })
    }
}

fn query_decode_caps(
    ctx: &VideoContext,
    profile: &vk::VideoProfileInfoKHR<'_>,
) -> Result<DecodeCaps> {
    unsafe {
        let mut h264 = vk::VideoDecodeH264CapabilitiesKHR::default();
        let mut decode = vk::VideoDecodeCapabilitiesKHR::default();
        decode.p_next = &mut h264 as *mut _ as *mut c_void;
        let mut caps = vk::VideoCapabilitiesKHR::default();
        caps.p_next = &mut decode as *mut _ as *mut c_void;
        let fp = ctx.video_queue_instance.fp();
        let r = (fp.get_physical_device_video_capabilities_khr)(
            ctx.physical_device,
            profile,
            &mut caps,
        );
        if r != vk::Result::SUCCESS {
            bail!("vkGetPhysicalDeviceVideoCapabilitiesKHR(H264 decode) failed: {r:?}");
        }
        Ok(DecodeCaps {
            min_size_align: caps.min_bitstream_buffer_size_alignment.max(1),
            max_width: caps.max_coded_extent.width,
            max_height: caps.max_coded_extent.height,
            min_width: caps.min_coded_extent.width,
            min_height: caps.min_coded_extent.height,
            max_dpb_slots: caps.max_dpb_slots,
            decode_flags: decode.flags,
            std_header_version: caps.std_header_version,
        })
    }
}

fn retrieve_encoded_header(
    ctx: &VideoContext,
    session_params: vk::VideoSessionParametersKHR,
) -> Result<Vec<u8>> {
    unsafe {
        let h264 = vk::VideoEncodeH264SessionParametersGetInfoKHR {
            write_std_sps: vk::TRUE,
            write_std_pps: vk::TRUE,
            std_sps_id: 0,
            std_pps_id: 0,
            ..Default::default()
        };
        let get = vk::VideoEncodeSessionParametersGetInfoKHR {
            p_next: &h264 as *const _ as *const c_void,
            video_session_parameters: session_params,
            ..Default::default()
        };
        let mut feedback_h264 = vk::VideoEncodeH264SessionParametersFeedbackInfoKHR::default();
        let mut feedback = vk::VideoEncodeSessionParametersFeedbackInfoKHR::default();
        feedback.p_next = &mut feedback_h264 as *mut _ as *mut c_void;
        let fp = ctx
            .video_encode_queue_device
            .as_ref()
            .context("no encode queue device")?
            .fp();
        let mut size = 0usize;
        let r = (fp.get_encoded_video_session_parameters_khr)(
            ctx.device.handle(),
            &get,
            std::ptr::null_mut(),
            &mut size,
            std::ptr::null_mut(),
        );
        if r != vk::Result::SUCCESS {
            bail!("vkGetEncodedVideoSessionParametersKHR(size) failed: {r:?}");
        }
        if size == 0 {
            return Ok(Vec::new());
        }
        let mut data = vec![0u8; size];
        let r = (fp.get_encoded_video_session_parameters_khr)(
            ctx.device.handle(),
            &get,
            &mut feedback,
            &mut size,
            data.as_mut_ptr() as *mut c_void,
        );
        if r != vk::Result::SUCCESS {
            bail!("vkGetEncodedVideoSessionParametersKHR failed: {r:?}");
        }
        data.truncate(size);
        Ok(data)
    }
}

fn reset_encode_session(
    ctx: &VideoContext,
    queue: &VideoQueue,
    session: vk::VideoSessionKHR,
    params: vk::VideoSessionParametersKHR,
    rate_control_modes: vk::VideoEncodeRateControlModeFlagsKHR,
) -> Result<()> {
    ensure!(
        rate_control_modes.contains(vk::VideoEncodeRateControlModeFlagsKHR::DISABLED),
        "disabled rate control is not supported"
    );
    let begin = vk::VideoBeginCodingInfoKHR {
        video_session: session,
        video_session_parameters: params,
        ..Default::default()
    };
    let h264_rc = vk::VideoEncodeH264RateControlInfoKHR {
        flags: vk::VideoEncodeH264RateControlFlagsKHR::REGULAR_GOP
            | vk::VideoEncodeH264RateControlFlagsKHR::REFERENCE_PATTERN_FLAT,
        gop_frame_count: 1,
        idr_period: 1,
        consecutive_b_frame_count: 0,
        temporal_layer_count: 0,
        ..Default::default()
    };
    let rate_control = vk::VideoEncodeRateControlInfoKHR {
        p_next: &h264_rc as *const _ as *const c_void,
        rate_control_mode: vk::VideoEncodeRateControlModeFlagsKHR::DISABLED,
        layer_count: 0,
        p_layers: std::ptr::null(),
        ..Default::default()
    };
    let control = vk::VideoCodingControlInfoKHR {
        p_next: &rate_control as *const _ as *const c_void,
        flags: vk::VideoCodingControlFlagsKHR::RESET
            | vk::VideoCodingControlFlagsKHR::ENCODE_RATE_CONTROL,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_validation() {
        assert!(H264Config::new(256, 256, 30).validate().is_ok());
        assert!(H264Config::new(255, 256, 30).validate().is_err());
        assert!(H264Config::new(256, 0, 30).validate().is_err());
        assert!(H264Config::new(256, 256, 30)
            .with_qp(52)
            .validate()
            .is_err());
    }

    #[test]
    fn h264_level_maps_to_vulkan_enum() {
        use ash::vk::native::*;
        assert_eq!(
            h264_level_idc(30),
            StdVideoH264LevelIdc_STD_VIDEO_H264_LEVEL_IDC_3_0
        );
        assert_eq!(
            h264_level_idc(42),
            StdVideoH264LevelIdc_STD_VIDEO_H264_LEVEL_IDC_4_2
        );
        assert_eq!(
            h264_level_idc(52),
            StdVideoH264LevelIdc_STD_VIDEO_H264_LEVEL_IDC_5_2
        );
    }

    #[test]
    fn parameter_sets_describe_macroblock_aligned_crop() {
        let p = H264Params::new(256, 256, 30).unwrap();
        assert_eq!(p.sps.pic_width_in_mbs_minus1, 15);
        assert_eq!(p.sps.pic_height_in_map_units_minus1, 15);
        assert_eq!(p.sps.flags.frame_cropping_flag(), 0);
        assert_eq!(p.sps.flags.frame_mbs_only_flag(), 1);
        assert_eq!(p._vui.flags.bitstream_restriction_flag(), 1);
        assert_eq!(p._vui.max_num_reorder_frames, 0);
        assert_eq!(p._vui.max_dec_frame_buffering, 1);
        let q = H264Params::new(250, 130, 30).unwrap();
        assert_eq!(q.sps.pic_width_in_mbs_minus1, 15);
        assert_eq!(q.sps.pic_height_in_map_units_minus1, 8);
        assert_eq!(q.sps.flags.frame_cropping_flag(), 1);
        assert_eq!(q.sps.frame_crop_right_offset, 3);
        assert_eq!(q.sps.frame_crop_bottom_offset, 7);
    }

    #[test]
    fn encode_result_layout_matches_vulkan_feedback() {
        // offset, size, status, with no padding in the C layout.
        assert_eq!(std::mem::size_of::<EncodeResult>(), 12);
        assert_eq!(std::mem::align_of::<EncodeResult>(), 4);
    }

    #[test]
    fn parses_stream_pps_without_slice_group_shift() {
        // NVIDIA encoder PPS from arsa-stream.h264: cabac, no slice groups,
        // one default ref per list, no weighted prediction, all QP offsets 0,
        // deblocking control present.
        let nal = [0x68, 0xee, 0x3c, 0x80];
        let mut p = H264Params::new(1920, 1080, 60).unwrap();
        p.apply_pps(&nal).unwrap();
        assert_eq!(p.pps.pic_init_qp_minus26, 0);
        assert_eq!(p.pps.pic_init_qs_minus26, 0);
        assert_eq!(p.pps.chroma_qp_index_offset, 0);
        assert_eq!(p.pps.second_chroma_qp_index_offset, 0);
        assert_eq!(p.pps.flags.entropy_coding_mode_flag(), 1);
        assert_eq!(
            p.pps.flags.bottom_field_pic_order_in_frame_present_flag(),
            0
        );
        assert_eq!(p.pps.flags.weighted_pred_flag(), 0);
        assert_eq!(p.pps.flags.deblocking_filter_control_present_flag(), 1);
        assert_eq!(p.pps.flags.constrained_intra_pred_flag(), 0);
        assert_eq!(p.pps.flags.redundant_pic_cnt_present_flag(), 0);
        assert_eq!(p.pps.flags.transform_8x8_mode_flag(), 0);
    }

    #[test]
    fn vcl_bitstream_strips_parameter_sets_and_uses_three_byte_start_codes() {
        let packet = [
            0, 0, 0, 1, 0x67, 0xAA, // SPS
            0, 0, 0, 1, 0x68, 0xBB, // PPS
            0, 0, 0, 1, 0x65, 0xCC, 0xDD, // IDR
        ];
        let mut out = vec![0u8; packet.len() + 8];
        let (len, offsets) = write_vcl_bitstream(&packet, &mut out).unwrap();
        assert_eq!(&out[..len], &[0, 0, 1, 0x65, 0xCC, 0xDD]);
        assert_eq!(offsets, vec![0]);

        let two_slices = [0, 0, 1, 0x65, 0x11, 0, 0, 1, 0x65, 0x22];
        let mut out = vec![0u8; two_slices.len() + 8];
        let (len, offsets) = write_vcl_bitstream(&two_slices, &mut out).unwrap();
        assert_eq!(&out[..len], two_slices);
        assert_eq!(offsets, vec![0, 5]);
    }
}

//! H.265/HEVC all-intra Vulkan Video encoder and decoder.

use std::ffi::c_void;
use std::sync::Arc;

use anyhow::{bail, ensure, Context, Result};
use ash::vk;
use ash::vk::native::*;

use crate::device::{align_up, Buffer, ImageResource, VideoContext, VideoQueue};
use rdma_display_vkcore::{ReusableSubmit, VkCore};
use crate::frame::EncodedFrame;
use crate::surface::PlaneViews;
use crate::nal::h265_nal_units;
use crate::nv12::Nv12Frame;
use crate::surface::DecodedSurface;
use crate::video::{
    copy_buffer_to_nv12, copy_nv12_to_buffer, create_encode_query_pool, decode_image_source,
    frame_bytes, image_barrier, reset_decode_session, EncodeResult, QueryPoolRes, Session,
};

const PROFILE_MAIN: StdVideoH265ProfileIdc = StdVideoH265ProfileIdc_STD_VIDEO_H265_PROFILE_IDC_MAIN;
const LEVEL_5_2: StdVideoH265LevelIdc = StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_5_2;
const CHROMA_420: StdVideoH265ChromaFormatIdc =
    StdVideoH265ChromaFormatIdc_STD_VIDEO_H265_CHROMA_FORMAT_IDC_420;
const SLICE_TYPE_I: StdVideoH265SliceType = StdVideoH265SliceType_STD_VIDEO_H265_SLICE_TYPE_I;
const PICTURE_TYPE_IDR: StdVideoH265PictureType =
    StdVideoH265PictureType_STD_VIDEO_H265_PICTURE_TYPE_IDR;

/// Encoder configuration for one H.265 all-intra session.
#[derive(Clone, Copy, Debug)]
pub struct H265Config {
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    /// Constant QP in the H.265 range (0..=51).
    pub qp: u32,
    /// Coding tree block size (16, 32, or 64) used in the SPS.
    ///
    /// The value is also baked into the decoder's session parameters, so an
    /// encoder and decoder for the same stream must use the same value. The
    /// default is 32.
    pub ctb_size: u32,
    /// Upper bound for one encoded packet / decoded input packet.
    ///
    /// The default is `max(1 MiB, width * height * 4)`; all-intra streams of
    /// noisy content can grow, so callers may raise it.
    pub max_packet_size: u64,
}

impl H265Config {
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
            ctb_size: 32,
            max_packet_size,
        }
    }

    pub fn with_qp(mut self, qp: u32) -> Self {
        self.qp = qp;
        self
    }

    pub fn with_ctb_size(mut self, ctb_size: u32) -> Self {
        self.ctb_size = ctb_size;
        self
    }

    pub fn with_max_packet_size(mut self, bytes: u64) -> Self {
        self.max_packet_size = bytes.max(1);
        self
    }

    fn validate(&self) -> Result<()> {
        ensure!(
            self.width > 0 && self.height > 0,
            "H.265 dimensions must be non-zero"
        );
        ensure!(
            self.width % 2 == 0 && self.height % 2 == 0,
            "H.265 NV12 dimensions must be even (got {}x{})",
            self.width,
            self.height
        );
        ensure!(self.fps > 0, "H.265 fps must be non-zero");
        ensure!(self.qp <= 51, "H.265 QP {} is outside 0..=51", self.qp);
        ensure!(
            matches!(self.ctb_size, 16 | 32 | 64),
            "H.265 CTB size {} is not 16, 32, or 64",
            self.ctb_size
        );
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
    ctb_sizes: vk::VideoEncodeH265CtbSizeFlagsKHR,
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

/// A boxed H.265 encode profile whose `pNext` pointer stays valid after the
/// containing value moves.
struct EncodeProfile {
    _h265: Box<vk::VideoEncodeH265ProfileInfoKHR<'static>>,
    profile: vk::VideoProfileInfoKHR<'static>,
}

impl EncodeProfile {
    fn main() -> Self {
        let h265 = Box::new(vk::VideoEncodeH265ProfileInfoKHR {
            std_profile_idc: PROFILE_MAIN,
            ..Default::default()
        });
        let profile = vk::VideoProfileInfoKHR {
            p_next: &*h265 as *const _ as *const c_void,
            video_codec_operation: vk::VideoCodecOperationFlagsKHR::ENCODE_H265,
            chroma_subsampling: vk::VideoChromaSubsamplingFlagsKHR::TYPE_420,
            luma_bit_depth: vk::VideoComponentBitDepthFlagsKHR::TYPE_8,
            chroma_bit_depth: vk::VideoComponentBitDepthFlagsKHR::TYPE_8,
            ..Default::default()
        };
        Self {
            _h265: h265,
            profile,
        }
    }

    fn profile(&self) -> &vk::VideoProfileInfoKHR<'static> {
        &self.profile
    }
}

struct DecodeProfile {
    _h265: Box<vk::VideoDecodeH265ProfileInfoKHR<'static>>,
    profile: vk::VideoProfileInfoKHR<'static>,
}

impl DecodeProfile {
    fn main() -> Self {
        let h265 = Box::new(vk::VideoDecodeH265ProfileInfoKHR {
            std_profile_idc: PROFILE_MAIN,
            ..Default::default()
        });
        let profile = vk::VideoProfileInfoKHR {
            p_next: &*h265 as *const _ as *const c_void,
            video_codec_operation: vk::VideoCodecOperationFlagsKHR::DECODE_H265,
            chroma_subsampling: vk::VideoChromaSubsamplingFlagsKHR::TYPE_420,
            luma_bit_depth: vk::VideoComponentBitDepthFlagsKHR::TYPE_8,
            chroma_bit_depth: vk::VideoComponentBitDepthFlagsKHR::TYPE_8,
            ..Default::default()
        };
        Self {
            _h265: h265,
            profile,
        }
    }

    fn profile(&self) -> &vk::VideoProfileInfoKHR<'static> {
        &self.profile
    }
}

/// VPS/SPS/PPS and the nested storage that their pointers reference.
///
/// Every nested structure is boxed so moving `H265Params` never invalidates a
/// raw pointer stored in the VPS/SPS/PPS.
struct H265Params {
    _ptl: Box<StdVideoH265ProfileTierLevel>,
    _dpb: Box<StdVideoH265DecPicBufMgr>,
    _sps_vui: Box<StdVideoH265SequenceParameterSetVui>,
    _sps_short_term: Box<StdVideoH265ShortTermRefPicSet>,
    _sps_long_term: Box<StdVideoH265LongTermRefPicsSps>,
    vps: Box<StdVideoH265VideoParameterSet>,
    sps: Box<StdVideoH265SequenceParameterSet>,
    pps: Box<StdVideoH265PictureParameterSet>,
}

impl H265Params {
    fn new(width: u32, height: u32, fps: u32, ctb_size: u32) -> Result<Self> {
        unsafe {
            ensure!(
                matches!(ctb_size, 16 | 32 | 64),
                "unsupported H.265 CTB size {ctb_size}"
            );
            let ctb_log2 = ctb_size.trailing_zeros() as u8;
            // HEVC codes whole CTBs. Keep the display dimensions in the
            // conformance window and make the coded extent CTB-aligned; this
            // is also what the NVIDIA encoder does internally.
            let coded_width = align_up(width as u64, ctb_size as u64) as u32;
            let coded_height = align_up(height as u64, ctb_size as u64) as u32;
            let conformance = coded_width != width || coded_height != height;

            // Profile tier level, shared by the VPS and SPS.
            let mut ptl_flags: StdVideoH265ProfileTierLevelFlags = std::mem::zeroed();
            ptl_flags.set_general_progressive_source_flag(1);
            ptl_flags.set_general_interlaced_source_flag(0);
            ptl_flags.set_general_non_packed_constraint_flag(1);
            ptl_flags.set_general_frame_only_constraint_flag(1);
            let ptl = Box::new(StdVideoH265ProfileTierLevel {
                flags: ptl_flags,
                general_profile_idc: PROFILE_MAIN,
                general_level_idc: LEVEL_5_2,
            });

            let mut dpb: StdVideoH265DecPicBufMgr = std::mem::zeroed();
            dpb.max_dec_pic_buffering_minus1[0] = 1;
            dpb.max_num_reorder_pics[0] = 0;
            dpb.max_latency_increase_plus1[0] = 0;
            let dpb = Box::new(dpb);

            // VPS.
            let mut vps_flags: StdVideoH265VpsFlags = std::mem::zeroed();
            vps_flags.set_vps_temporal_id_nesting_flag(1);
            vps_flags.set_vps_sub_layer_ordering_info_present_flag(0);
            vps_flags.set_vps_timing_info_present_flag(1);
            vps_flags.set_vps_poc_proportional_to_timing_flag(0);
            let vps = Box::new(StdVideoH265VideoParameterSet {
                flags: vps_flags,
                vps_video_parameter_set_id: 0,
                vps_max_sub_layers_minus1: 0,
                reserved1: 0,
                reserved2: 0,
                vps_num_units_in_tick: 1,
                vps_time_scale: fps,
                vps_num_ticks_poc_diff_one_minus1: 0,
                reserved3: 0,
                pDecPicBufMgr: &*dpb,
                pHrdParameters: std::ptr::null(),
                pProfileTierLevel: &*ptl,
            });

            // VUI.
            let mut vui_flags: StdVideoH265SpsVuiFlags = std::mem::zeroed();
            vui_flags.set_video_signal_type_present_flag(1);
            vui_flags.set_vui_timing_info_present_flag(1);
            vui_flags.set_vui_poc_proportional_to_timing_flag(0);
            vui_flags.set_bitstream_restriction_flag(1);
            vui_flags.set_motion_vectors_over_pic_boundaries_flag(1);
            vui_flags.set_restricted_ref_pic_lists_flag(1);
            let vui = Box::new(StdVideoH265SequenceParameterSetVui {
                flags: vui_flags,
                aspect_ratio_idc: 0,
                sar_width: 0,
                sar_height: 0,
                video_format: 5,
                colour_primaries: 2,
                transfer_characteristics: 2,
                matrix_coeffs: 2,
                chroma_sample_loc_type_top_field: 0,
                chroma_sample_loc_type_bottom_field: 0,
                reserved1: 0,
                reserved2: 0,
                def_disp_win_left_offset: 0,
                def_disp_win_right_offset: 0,
                def_disp_win_top_offset: 0,
                def_disp_win_bottom_offset: 0,
                vui_num_units_in_tick: 1,
                vui_time_scale: fps,
                vui_num_ticks_poc_diff_one_minus1: 0,
                min_spatial_segmentation_idc: 0,
                reserved3: 0,
                max_bytes_per_pic_denom: 2,
                max_bits_per_min_cu_denom: 1,
                log2_max_mv_length_horizontal: 15,
                log2_max_mv_length_vertical: 15,
                pHrdParameters: std::ptr::null(),
            });

            // All-intra streams have no short-term RPS, but the pointer is
            // still set consistently with the FFmpeg Vulkan HEVC encoder.
            let short_term = Box::new(std::mem::zeroed::<StdVideoH265ShortTermRefPicSet>());
            let long_term = Box::new(std::mem::zeroed::<StdVideoH265LongTermRefPicsSps>());

            // SPS.
            let mut sps_flags: StdVideoH265SpsFlags = std::mem::zeroed();
            sps_flags.set_sps_temporal_id_nesting_flag(1);
            sps_flags.set_sps_sub_layer_ordering_info_present_flag(0);
            sps_flags.set_amp_enabled_flag(1);
            // NVENC enables SAO in the SPS it emits; mirroring it avoids a
            // driver-side parameter-set override that would desynchronize the
            // decoder's session parameters.
            sps_flags.set_sample_adaptive_offset_enabled_flag(1);
            sps_flags.set_pcm_enabled_flag(0);
            sps_flags.set_long_term_ref_pics_present_flag(0);
            sps_flags.set_sps_temporal_mvp_enabled_flag(0);
            sps_flags.set_strong_intra_smoothing_enabled_flag(0);
            sps_flags.set_vui_parameters_present_flag(1);
            sps_flags.set_conformance_window_flag(conformance as u32);

            // Prefer a 16x16 minimum CU when the CTB is at least 32, matching
            // the FFmpeg Vulkan HEVC encoder's quality/perf tradeoff.
            let (log2_min_cb_minus3, log2_diff_max_min_cb) = if ctb_size >= 32 {
                (1u8, ctb_log2 - 4)
            } else {
                (0u8, ctb_log2 - 3)
            };
            let max_transform_hierarchy = ctb_log2.saturating_sub(2);

            let sps = Box::new(StdVideoH265SequenceParameterSet {
                flags: sps_flags,
                chroma_format_idc: CHROMA_420,
                pic_width_in_luma_samples: coded_width,
                pic_height_in_luma_samples: coded_height,
                sps_video_parameter_set_id: 0,
                sps_max_sub_layers_minus1: 0,
                sps_seq_parameter_set_id: 0,
                bit_depth_luma_minus8: 0,
                bit_depth_chroma_minus8: 0,
                log2_max_pic_order_cnt_lsb_minus4: 0,
                log2_min_luma_coding_block_size_minus3: log2_min_cb_minus3,
                log2_diff_max_min_luma_coding_block_size: log2_diff_max_min_cb,
                log2_min_luma_transform_block_size_minus2: 0,
                log2_diff_max_min_luma_transform_block_size: 3,
                max_transform_hierarchy_depth_inter: max_transform_hierarchy,
                max_transform_hierarchy_depth_intra: max_transform_hierarchy,
                num_short_term_ref_pic_sets: 0,
                num_long_term_ref_pics_sps: 0,
                pcm_sample_bit_depth_luma_minus1: 0,
                pcm_sample_bit_depth_chroma_minus1: 0,
                log2_min_pcm_luma_coding_block_size_minus3: 0,
                log2_diff_max_min_pcm_luma_coding_block_size: 0,
                reserved1: 0,
                reserved2: 0,
                palette_max_size: 0,
                delta_palette_max_predictor_size: 0,
                motion_vector_resolution_control_idc: 0,
                sps_num_palette_predictor_initializers_minus1: 0,
                conf_win_left_offset: 0,
                // H.264/H.265 conformance-window offsets are in chroma
                // samples for 4:2:0.
                conf_win_right_offset: (coded_width - width) / 2,
                conf_win_top_offset: 0,
                conf_win_bottom_offset: (coded_height - height) / 2,
                pProfileTierLevel: &*ptl,
                pDecPicBufMgr: &*dpb,
                pScalingLists: std::ptr::null(),
                pShortTermRefPicSet: &*short_term,
                pLongTermRefPicsSps: &*long_term,
                pSequenceParameterSetVui: &*vui,
                pPredictorPaletteEntries: std::ptr::null(),
            });

            // PPS.
            let mut pps_flags: StdVideoH265PpsFlags = std::mem::zeroed();
            pps_flags.set_pps_loop_filter_across_slices_enabled_flag(1);
            // NVENC forces CU-level QP deltas on even with rate control
            // disabled; using the same value keeps the emitted PPS unchanged.
            pps_flags.set_cu_qp_delta_enabled_flag(1);
            // The driver keeps the PPS base QP at 26 for every constant QP and
            // signals the actual QP in each slice header's slice_qp_delta. A
            // non-zero init_qp_minus26 here makes the driver override the PPS,
            // so the decoder session parameters built from this struct would
            // disagree with the stream by (qp - 26).
            let pps = Box::new(StdVideoH265PictureParameterSet {
                flags: pps_flags,
                pps_pic_parameter_set_id: 0,
                pps_seq_parameter_set_id: 0,
                sps_video_parameter_set_id: 0,
                num_extra_slice_header_bits: 0,
                num_ref_idx_l0_default_active_minus1: 0,
                num_ref_idx_l1_default_active_minus1: 0,
                init_qp_minus26: 0,
                diff_cu_qp_delta_depth: 0,
                pps_cb_qp_offset: 0,
                pps_cr_qp_offset: 0,
                pps_beta_offset_div2: 0,
                pps_tc_offset_div2: 0,
                log2_parallel_merge_level_minus2: 0,
                log2_max_transform_skip_block_size_minus2: 0,
                diff_cu_chroma_qp_offset_depth: 0,
                chroma_qp_offset_list_len_minus1: 0,
                cb_qp_offset_list: [0; 6],
                cr_qp_offset_list: [0; 6],
                log2_sao_offset_scale_luma: 0,
                log2_sao_offset_scale_chroma: 0,
                pps_act_y_qp_offset_plus5: 0,
                pps_act_cb_qp_offset_plus5: 0,
                pps_act_cr_qp_offset_plus3: 0,
                pps_num_palette_predictor_initializers: 0,
                luma_bit_depth_entry_minus8: 0,
                chroma_bit_depth_entry_minus8: 0,
                num_tile_columns_minus1: 0,
                num_tile_rows_minus1: 0,
                reserved1: 0,
                reserved2: 0,
                column_width_minus1: [0; 19],
                row_height_minus1: [0; 21],
                reserved3: 0,
                pScalingLists: std::ptr::null(),
                pPredictorPaletteEntries: std::ptr::null(),
            });

            Ok(Self {
                _ptl: ptl,
                _dpb: dpb,
                _sps_vui: vui,
                _sps_short_term: short_term,
                _sps_long_term: long_term,
                vps,
                sps,
                pps,
            })
        }
    }
}

impl Session {
    fn create_encode_h265_params(&mut self, p: &H265Params) -> Result<()> {
        let add = vk::VideoEncodeH265SessionParametersAddInfoKHR {
            std_vps_count: 1,
            p_std_vp_ss: &*p.vps,
            std_sps_count: 1,
            p_std_sp_ss: &*p.sps,
            std_pps_count: 1,
            p_std_pp_ss: &*p.pps,
            ..Default::default()
        };
        let h265 = vk::VideoEncodeH265SessionParametersCreateInfoKHR {
            max_std_vps_count: 1,
            max_std_sps_count: 1,
            max_std_pps_count: 1,
            p_parameters_add_info: &add,
            ..Default::default()
        };
        self.create_params(&vk::VideoSessionParametersCreateInfoKHR {
            p_next: &h265 as *const _ as *const c_void,
            video_session: self.handle(),
            ..Default::default()
        })
    }

    fn create_decode_h265_params(&mut self, p: &H265Params) -> Result<()> {
        let add = vk::VideoDecodeH265SessionParametersAddInfoKHR {
            std_vps_count: 1,
            p_std_vp_ss: &*p.vps,
            std_sps_count: 1,
            p_std_sp_ss: &*p.sps,
            std_pps_count: 1,
            p_std_pp_ss: &*p.pps,
            ..Default::default()
        };
        let h265 = vk::VideoDecodeH265SessionParametersCreateInfoKHR {
            max_std_vps_count: 1,
            max_std_sps_count: 1,
            max_std_pps_count: 1,
            p_parameters_add_info: &add,
            ..Default::default()
        };
        self.create_params(&vk::VideoSessionParametersCreateInfoKHR {
            p_next: &h265 as *const _ as *const c_void,
            video_session: self.handle(),
            ..Default::default()
        })
    }
}

/// Hardware H.265 all-intra encoder.
pub struct H265Encoder {
    config: H265Config,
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

impl H265Encoder {
    /// Create an encoder on the device's H.265 encode queue.
    pub fn new(context: Arc<VideoContext>, config: H265Config) -> Result<Self> {
        config.validate()?;
        ensure!(
            context.support().h265_encode,
            "device {} has no H.265 encode support",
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
            "H.265 encoder needs at least 2 DPB slots, device reports {}",
            caps.max_dpb_slots
        );
        ensure!(
            caps.rate_control_modes
                .contains(vk::VideoEncodeRateControlModeFlagsKHR::DISABLED),
            "H.265 encoder does not support disabled rate control (constant QP)"
        );
        ensure!(
            config.qp as i32 >= caps.min_qp && config.qp as i32 <= caps.max_qp,
            "QP {} outside H.265 encoder range {}..={}",
            config.qp,
            caps.min_qp,
            caps.max_qp
        );

        // NVIDIA's encoder overrides a 64x64 CTB request to 32x32, so the
        // default configuration requests 32x32.
        let ctb_flag = match config.ctb_size {
            16 => vk::VideoEncodeH265CtbSizeFlagsKHR::TYPE_16,
            32 => vk::VideoEncodeH265CtbSizeFlagsKHR::TYPE_32,
            64 => vk::VideoEncodeH265CtbSizeFlagsKHR::TYPE_64,
            other => bail!("unsupported H.265 CTB size {other}"),
        };
        ensure!(
            caps.ctb_sizes.contains(ctb_flag),
            "H.265 encoder does not support a {}x{} CTB (caps {:?})",
            config.ctb_size,
            config.ctb_size,
            caps.ctb_sizes
        );
        let ctb_size = config.ctb_size;

        let src_usage =
            vk::ImageUsageFlags::VIDEO_ENCODE_SRC_KHR | vk::ImageUsageFlags::TRANSFER_DST;
        ensure!(
            context.nv12_supported(profile.profile(), src_usage)?,
            "H.265 encoder profile does not support NV12 source images"
        );
        ensure!(
            context.nv12_supported(profile.profile(), vk::ImageUsageFlags::VIDEO_ENCODE_DPB_KHR)?,
            "H.265 encoder profile does not support NV12 DPB images"
        );

        let queue = *context.encode_queue()?;
        let coded_width = align_up(config.width as u64, config.ctb_size as u64) as u32;
        let coded_height = align_up(config.height as u64, config.ctb_size as u64) as u32;
        let extent = vk::Extent2D {
            width: coded_width,
            height: coded_height,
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

        let params = H265Params::new(config.width, config.height, config.fps, ctb_size)?;
        session.create_encode_h265_params(&params)?;
        let header = retrieve_encoded_header(&context, session.params())?;
        ensure!(
            !header.is_empty(),
            "driver returned an empty H.265 parameter-set header"
        );

        let query_pool = create_encode_query_pool(&context, profile.profile())?;
        let submit = ReusableSubmit::new(&context.device, queue.queue, queue.family)?;

        let input = context.create_nv12_image(
            coded_width,
            coded_height,
            src_usage,
            &context.nv12_queue_families(queue.family),
            profile.profile(),
        )?;
        let input_views = PlaneViews::new(&context.device, input.image)?;
        let dpb0 = context.create_nv12_image(
            coded_width,
            coded_height,
            vk::ImageUsageFlags::VIDEO_ENCODE_DPB_KHR,
            &[queue.family],
            profile.profile(),
        )?;
        let dpb1 = context.create_nv12_image(
            coded_width,
            coded_height,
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

        Ok(Self {
            config,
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

    pub fn config(&self) -> H265Config {
        self.config
    }

    /// The VPS/SPS/PPS Annex-B header for this session. Send this once before
    /// the first packet.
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
        let coded_width = align_up(width as u64, self.config.ctb_size as u64) as u32;
        let coded_height = align_up(height as u64, self.config.ctb_size as u64) as u32;
        let qp = self.config.qp as i32;
        let query_pool = self.query_pool.pool;

        // H.265 all-intra picture and slice-segment parameters.
        let mut slice_flags: StdVideoEncodeH265SliceSegmentHeaderFlags =
            unsafe { std::mem::zeroed() };
        slice_flags.set_first_slice_segment_in_pic_flag(1);
        slice_flags.set_dependent_slice_segment_flag(0);
        slice_flags.set_slice_sao_luma_flag(1);
        slice_flags.set_slice_sao_chroma_flag(1);
        slice_flags.set_num_ref_idx_active_override_flag(0);
        slice_flags.set_mvd_l1_zero_flag(0);
        slice_flags.set_cabac_init_flag(0);
        slice_flags.set_cu_chroma_qp_offset_enabled_flag(0);
        slice_flags.set_deblocking_filter_override_flag(0);
        slice_flags.set_slice_deblocking_filter_disabled_flag(0);
        slice_flags.set_collocated_from_l0_flag(1);
        slice_flags.set_slice_loop_filter_across_slices_enabled_flag(0);
        let mut slice_header: StdVideoEncodeH265SliceSegmentHeader =
            unsafe { std::mem::zeroed() };
        slice_header.flags = slice_flags;
        slice_header.slice_type = SLICE_TYPE_I;
        slice_header.slice_segment_address = 0;
        slice_header.collocated_ref_idx = 0;
        slice_header.MaxNumMergeCand = 5;
        slice_header.slice_cb_qp_offset = 0;
        slice_header.slice_cr_qp_offset = 0;
        slice_header.slice_beta_offset_div2 = 0;
        slice_header.slice_tc_offset_div2 = 0;
        slice_header.slice_act_y_qp_offset = 0;
        slice_header.slice_act_cb_qp_offset = 0;
        slice_header.slice_act_cr_qp_offset = 0;
        // PPS init_qp_minus26 stays at zero (matching the driver); the
        // configured constant QP is carried as the slice QP delta.
        slice_header.slice_qp_delta = qp as i8 - 26;
        slice_header.pWeightTable = std::ptr::null();
        let nalu_slice = vk::VideoEncodeH265NaluSliceSegmentInfoKHR {
            constant_qp: qp,
            p_std_slice_segment_header: &slice_header,
            ..Default::default()
        };

        let mut ref_lists_flags: StdVideoEncodeH265ReferenceListsInfoFlags =
            unsafe { std::mem::zeroed() };
        ref_lists_flags.set_ref_pic_list_modification_flag_l0(0);
        ref_lists_flags.set_ref_pic_list_modification_flag_l1(0);
        let mut ref_lists: StdVideoEncodeH265ReferenceListsInfo = unsafe { std::mem::zeroed() };
        ref_lists.flags = ref_lists_flags;
        ref_lists.RefPicList0 = [0xff; 15];
        ref_lists.RefPicList1 = [0xff; 15];

        let short_term: StdVideoH265ShortTermRefPicSet = unsafe { std::mem::zeroed() };
        let long_term: StdVideoEncodeH265LongTermRefPics = unsafe { std::mem::zeroed() };

        let mut pic_flags: StdVideoEncodeH265PictureInfoFlags = unsafe { std::mem::zeroed() };
        pic_flags.set_is_reference(1);
        pic_flags.set_IrapPicFlag(1);
        pic_flags.set_used_for_long_term_reference(0);
        pic_flags.set_discardable_flag(0);
        pic_flags.set_cross_layer_bla_flag(0);
        pic_flags.set_pic_output_flag(1);
        pic_flags.set_no_output_of_prior_pics_flag(0);
        pic_flags.set_short_term_ref_pic_set_sps_flag(0);
        pic_flags.set_slice_temporal_mvp_enabled_flag(0);
        let std_picture = StdVideoEncodeH265PictureInfo {
            flags: pic_flags,
            pic_type: PICTURE_TYPE_IDR,
            sps_video_parameter_set_id: 0,
            pps_seq_parameter_set_id: 0,
            pps_pic_parameter_set_id: 0,
            short_term_ref_pic_set_idx: 0,
            PicOrderCntVal: 0,
            TemporalId: 0,
            reserved1: [0; 7],
            pRefLists: &ref_lists,
            pShortTermRefPicSet: &short_term,
            pLongTermRefPics: &long_term,
        };
        let h265_picture = vk::VideoEncodeH265PictureInfoKHR {
            nalu_slice_segment_entry_count: 1,
            p_nalu_slice_segment_entries: &nalu_slice,
            p_std_picture_info: &std_picture,
            ..Default::default()
        };

        let mut ref_info_flags: StdVideoEncodeH265ReferenceInfoFlags =
            unsafe { std::mem::zeroed() };
        ref_info_flags.set_used_for_long_term_reference(0);
        ref_info_flags.set_unused_for_reference(0);
        let std_ref = StdVideoEncodeH265ReferenceInfo {
            flags: ref_info_flags,
            pic_type: PICTURE_TYPE_IDR,
            PicOrderCntVal: 0,
            TemporalId: 0,
        };
        let dpb_slot_info = vk::VideoEncodeH265DpbSlotInfoKHR {
            p_std_reference_info: &std_ref,
            ..Default::default()
        };
        let dpb_picture = vk::VideoPictureResourceInfoKHR {
            coded_offset: vk::Offset2D { x: 0, y: 0 },
            coded_extent: vk::Extent2D {
                width: coded_width,
                height: coded_height,
            },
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
            coded_extent: vk::Extent2D {
                width: coded_width,
                height: coded_height,
            },
            base_array_layer: 0,
            image_view_binding: input_view,
            ..Default::default()
        };
        let encode_info = vk::VideoEncodeInfoKHR {
            p_next: &h265_picture as *const _ as *const c_void,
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
                "H.265 encoder bitstream buffer too small ({} bytes); increase the configured capacity",
                self.bitstream.size
            );
        }
        ensure!(
            status == vk::QueryResultStatusKHR::COMPLETE.as_raw(),
            "H.265 video encode failed with status {status}"
        );
        let offset = result[0].offset as u64;
        let size = result[0].size as u64;
        ensure!(
            size > 0 && offset.saturating_add(size) <= self.bitstream.size,
            "H.265 encoder returned invalid bitstream range offset={offset} size={size} buffer={}",
            self.bitstream.size
        );
        self.bitstream.finish_read();
        let data = self.bitstream.as_slice()[offset as usize..(offset + size) as usize].to_vec();
        let is_keyframe = h265_nal_units(&data)
            .iter()
            .any(|u| u.is_h265_idr(&data));
        ensure!(
            is_keyframe,
            "all-intra H.265 encoder produced a packet without an IDR NAL unit"
        );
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
/// Only slice segment NAL units are copied, each with a three-byte start code.
/// VPS/SPS/PPS travel through the video session parameters. Intel ANV assumes
/// the start code at every `pSliceSegmentOffsets` entry is three bytes long; a
/// four-byte prefix (or parameter sets ahead of the slice) makes it parse the
/// slice header at the wrong byte and produce a corrupt picture.
fn write_vcl_bitstream(packet: &[u8], out: &mut [u8]) -> Result<(usize, Vec<u32>)> {
    let units = h265_nal_units(packet);
    ensure!(
        units.iter().any(|u| u.is_h265_idr(packet)),
        "decoder expects an all-intra H.265 IDR packet"
    );

    let mut len = 0usize;
    let mut slice_offsets = Vec::new();
    for unit in &units {
        if !unit.is_h265_vcl(packet) {
            continue;
        }
        let slice = &packet[unit.header..unit.end];
        let end = len
            .checked_add(3 + slice.len())
            .context("H.265 bitstream length overflow")?;
        ensure!(
            end <= out.len(),
            "H.265 access unit {} bytes exceeds decoder input buffer {}",
            end,
            out.len()
        );
        let offset = u32::try_from(len)
            .map_err(|_| anyhow::anyhow!("H.265 slice offset does not fit in u32"))?;
        slice_offsets.push(offset);
        out[len..len + 3].copy_from_slice(&[0, 0, 1]);
        len += 3;
        out[len..len + slice.len()].copy_from_slice(slice);
        len += slice.len();
    }
    ensure!(
        !slice_offsets.is_empty(),
        "no H.265 VCL slice segment NAL unit found"
    );
    Ok((len, slice_offsets))
}

/// Hardware H.265 all-intra decoder.
pub struct H265Decoder {
    config: H265Config,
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

impl H265Decoder {
    /// Create a decoder on the device's H.265 decode queue.
    pub fn new(context: Arc<VideoContext>, config: H265Config) -> Result<Self> {
        config.validate()?;
        ensure!(
            context.support().h265_decode,
            "device {} has no H.265 decode support",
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
            "H.265 decoder needs at least 2 DPB slots, device reports {}",
            caps.max_dpb_slots
        );
        ensure!(
            caps.decode_flags
                .contains(vk::VideoDecodeCapabilityFlagsKHR::DPB_AND_OUTPUT_COINCIDE),
            "H.265 decoder only supports distinct output/DPB images, which this pass does not implement"
        );

        let dst_usage = vk::ImageUsageFlags::VIDEO_DECODE_DST_KHR
            | vk::ImageUsageFlags::VIDEO_DECODE_DPB_KHR
            | vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::SAMPLED;
        ensure!(
            context.nv12_supported(profile.profile(), dst_usage)?,
            "H.265 decoder profile does not support sampleable coincident NV12 output/DPB images (usage {dst_usage:?})"
        );

        let queue = *context.decode_queue()?;
        let submit = ReusableSubmit::new(&context.device, queue.queue, queue.family)?;
        let image_families = context.nv12_queue_families(queue.family);
        let coded_width = align_up(config.width as u64, config.ctb_size as u64) as u32;
        let coded_height = align_up(config.height as u64, config.ctb_size as u64) as u32;
        let extent = vk::Extent2D {
            width: coded_width,
            height: coded_height,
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
        // The decoder session parameters must match the encoder's SPS/PPS.
        let params = H265Params::new(
            config.width,
            config.height,
            config.fps,
            config.ctb_size,
        )?;
        session.create_decode_h265_params(&params)?;

        let output0 = Arc::new(context.create_nv12_image(
            coded_width,
            coded_height,
            dst_usage,
            &image_families,
            profile.profile(),
        )?);
        let output1 = Arc::new(context.create_nv12_image(
            coded_width,
            coded_height,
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

    pub fn config(&self) -> H265Config {
        self.config
    }

    fn submit_decode(&mut self, packet: &[u8], to_surface: bool) -> Result<usize> {
        if !to_surface {
            ensure!(
                self.context.queue_family_supports_transfer(self.queue.family),
                "this decoder's video queue family has no TRANSFER support; use decode_surface() instead of decode()"
            );
        }
        ensure!(!packet.is_empty(), "empty H.265 packet");
        let src_size = self.src.size;
        let (bitstream_len, slice_offsets) = {
            let dst = self.src.as_mut_slice();
            write_vcl_bitstream(packet, dst)?
        };
        ensure!(
            bitstream_len as u64 <= src_size,
            "H.265 packet {bitstream_len} bytes exceeds decoder input buffer {src_size}"
        );
        let src_range = align_up(bitstream_len as u64, self.min_size_align);
        ensure!(
            src_range <= src_size,
            "aligned H.265 packet range {src_range} exceeds decoder input buffer {src_size}"
        );
        // Clear only the alignment tail inside the submitted decode range,
        // not the entire mapped source buffer every frame.
        if (bitstream_len as u64) < src_range {
            self.src.as_mut_slice()[bitstream_len..src_range as usize].fill(0);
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
        let coded_width = align_up(width as u64, self.config.ctb_size as u64) as u32;
        let coded_height = align_up(height as u64, self.config.ctb_size as u64) as u32;

        let mut pic_flags: StdVideoDecodeH265PictureInfoFlags = unsafe { std::mem::zeroed() };
        pic_flags.set_IrapPicFlag(1);
        pic_flags.set_IdrPicFlag(1);
        pic_flags.set_IsReference(1);
        pic_flags.set_short_term_ref_pic_set_sps_flag(0);
        let std_picture = StdVideoDecodeH265PictureInfo {
            flags: pic_flags,
            sps_video_parameter_set_id: 0,
            pps_seq_parameter_set_id: 0,
            pps_pic_parameter_set_id: 0,
            NumDeltaPocsOfRefRpsIdx: 0,
            PicOrderCntVal: 0,
            NumBitsForSTRefPicSetInSlice: 0,
            reserved: 0,
            RefPicSetStCurrBefore: [0xff; 8],
            RefPicSetStCurrAfter: [0xff; 8],
            RefPicSetLtCurr: [0xff; 8],
        };
        let h265_picture = vk::VideoDecodeH265PictureInfoKHR {
            p_std_picture_info: &std_picture,
            slice_segment_count: slice_offsets.len() as u32,
            p_slice_segment_offsets: slice_offsets.as_ptr(),
            ..Default::default()
        };

        let mut ref_flags: StdVideoDecodeH265ReferenceInfoFlags = unsafe { std::mem::zeroed() };
        ref_flags.set_used_for_long_term_reference(0);
        ref_flags.set_unused_for_reference(0);
        let std_ref = StdVideoDecodeH265ReferenceInfo {
            flags: ref_flags,
            PicOrderCntVal: 0,
        };
        let dpb_slot_info = vk::VideoDecodeH265DpbSlotInfoKHR {
            p_std_reference_info: &std_ref,
            ..Default::default()
        };
        let picture = vk::VideoPictureResourceInfoKHR {
            coded_offset: vk::Offset2D { x: 0, y: 0 },
            coded_extent: vk::Extent2D {
                width: coded_width,
                height: coded_height,
            },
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
            p_next: &h265_picture as *const _ as *const c_void,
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

    /// Decode one Annex-B H.265 packet containing VCL slice segment NAL unit(s).
    ///
    /// Parameter sets are expected to match the encoder's
    /// [`H265Encoder::parameter_sets`] and are supplied to the decoder session
    /// at creation time.
    pub fn decode(&mut self, packet: &[u8]) -> Result<Nv12Frame> {
        self.submit_decode(packet, false)?;
        self.readback.finish_read();
        let frame =
            Nv12Frame::from_slice(self.config.width, self.config.height, self.readback.as_slice())?;
        self.frame_index += 1;
        Ok(frame)
    }

    /// Decode one Annex-B H.265 packet and keep the NV12 output on the GPU.
    ///
    /// This performs the same all-intra decode submission as [`decode`] but
    /// leaves the image in `SHADER_READ_ONLY_OPTIMAL` and returns plane views
    /// instead of copying bytes to host memory.
    ///
    /// [`decode`]: H265Decoder::decode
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
        let mut h265 = vk::VideoEncodeH265CapabilitiesKHR::default();
        let mut encode = vk::VideoEncodeCapabilitiesKHR::default();
        encode.p_next = &mut h265 as *mut _ as *mut c_void;
        let mut caps = vk::VideoCapabilitiesKHR::default();
        caps.p_next = &mut encode as *mut _ as *mut c_void;
        let fp = ctx.video_queue_instance.fp();
        let r = (fp.get_physical_device_video_capabilities_khr)(
            ctx.physical_device,
            profile,
            &mut caps,
        );
        if r != vk::Result::SUCCESS {
            bail!("vkGetPhysicalDeviceVideoCapabilitiesKHR(H265 encode) failed: {r:?}");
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
            min_qp: h265.min_qp,
            max_qp: h265.max_qp,
            ctb_sizes: h265.ctb_sizes,
        })
    }
}

fn query_decode_caps(
    ctx: &VideoContext,
    profile: &vk::VideoProfileInfoKHR<'_>,
) -> Result<DecodeCaps> {
    unsafe {
        let mut h265 = vk::VideoDecodeH265CapabilitiesKHR::default();
        let mut decode = vk::VideoDecodeCapabilitiesKHR::default();
        decode.p_next = &mut h265 as *mut _ as *mut c_void;
        let mut caps = vk::VideoCapabilitiesKHR::default();
        caps.p_next = &mut decode as *mut _ as *mut c_void;
        let fp = ctx.video_queue_instance.fp();
        let r = (fp.get_physical_device_video_capabilities_khr)(
            ctx.physical_device,
            profile,
            &mut caps,
        );
        if r != vk::Result::SUCCESS {
            bail!("vkGetPhysicalDeviceVideoCapabilitiesKHR(H265 decode) failed: {r:?}");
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
        let h265 = vk::VideoEncodeH265SessionParametersGetInfoKHR {
            write_std_vps: vk::TRUE,
            write_std_sps: vk::TRUE,
            write_std_pps: vk::TRUE,
            std_vps_id: 0,
            std_sps_id: 0,
            std_pps_id: 0,
            ..Default::default()
        };
        let get = vk::VideoEncodeSessionParametersGetInfoKHR {
            p_next: &h265 as *const _ as *const c_void,
            video_session_parameters: session_params,
            ..Default::default()
        };
        let mut feedback_h265 = vk::VideoEncodeH265SessionParametersFeedbackInfoKHR::default();
        let mut feedback = vk::VideoEncodeSessionParametersFeedbackInfoKHR::default();
        feedback.p_next = &mut feedback_h265 as *mut _ as *mut c_void;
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
        if r != vk::Result::SUCCESS && r != vk::Result::INCOMPLETE {
            bail!("vkGetEncodedVideoSessionParametersKHR(H265 size) failed: {r:?}");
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
            bail!("vkGetEncodedVideoSessionParametersKHR(H265) failed: {r:?}");
        }
        let vps_overridden = feedback_h265.has_std_vps_overrides != vk::FALSE;
        let sps_overridden = feedback_h265.has_std_sps_overrides != vk::FALSE;
        let pps_overridden = feedback_h265.has_std_pps_overrides != vk::FALSE;
        log::debug!(
            "[vkvideo] H.265 parameter feedback overrides: vps={vps_overridden} sps={sps_overridden} pps={pps_overridden}"
        );
        // The decoder builds the same parameter sets from H265Config. A driver
        // override would make those session parameters disagree with the
        // packets produced here, so refuse rather than emit an undecodable
        // stream.
        ensure!(
            !vps_overridden && !sps_overridden && !pps_overridden,
            "H.265 encoder driver overrides VPS/SPS/PPS (vps={vps_overridden}, sps={sps_overridden}, pps={pps_overridden}); the generated parameter sets must match the driver so the decoder can be built from H265Config"
        );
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
    let h265_rc = vk::VideoEncodeH265RateControlInfoKHR {
        flags: vk::VideoEncodeH265RateControlFlagsKHR::REGULAR_GOP
            | vk::VideoEncodeH265RateControlFlagsKHR::REFERENCE_PATTERN_FLAT,
        gop_frame_count: 1,
        idr_period: 1,
        consecutive_b_frame_count: 0,
        sub_layer_count: 0,
        ..Default::default()
    };
    let rate_control = vk::VideoEncodeRateControlInfoKHR {
        p_next: &h265_rc as *const _ as *const c_void,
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
        assert!(H265Config::new(256, 256, 30).validate().is_ok());
        assert!(H265Config::new(255, 256, 30).validate().is_err());
        assert!(H265Config::new(256, 0, 30).validate().is_err());
        assert!(H265Config::new(256, 256, 30)
            .with_qp(52)
            .validate()
            .is_err());
        assert!(H265Config::new(256, 256, 30)
            .with_ctb_size(24)
            .validate()
            .is_err());
    }

    #[test]
    fn parameter_sets_choose_ctb_and_coding_block_sizes() {
        let p = H265Params::new(256, 256, 30, 32).unwrap();
        assert_eq!(p.sps.pic_width_in_luma_samples, 256);
        assert_eq!(p.sps.pic_height_in_luma_samples, 256);
        assert_eq!(p.sps.chroma_format_idc, CHROMA_420);
        assert_eq!(p.sps.log2_min_luma_coding_block_size_minus3, 1);
        assert_eq!(p.sps.log2_diff_max_min_luma_coding_block_size, 1);
        assert_eq!(p.sps.num_short_term_ref_pic_sets, 0);
        assert_eq!(p.vps.vps_video_parameter_set_id, 0);
        assert_eq!((&p.pps).init_qp_minus26, 0);

        let q = H265Params::new(320, 240, 30, 32).unwrap();
        assert_eq!(q.sps.pic_width_in_luma_samples, 320);
        assert_eq!(q.sps.pic_height_in_luma_samples, 256);
        assert_eq!(q.sps.flags.conformance_window_flag(), 1);
        assert_eq!(q.sps.conf_win_right_offset, 0);
        assert_eq!(q.sps.conf_win_bottom_offset, 8);
    }

    #[test]
    fn vcl_bitstream_strips_parameter_sets_and_uses_three_byte_start_codes() {
        let packet = [
            0, 0, 0, 1, 0x40, 0x01, // VPS
            0, 0, 0, 1, 0x42, 0x01, // SPS
            0, 0, 0, 1, 0x44, 0x01, // PPS
            0, 0, 0, 1, 0x26, 0x01, 0xAA, // IDR
        ];
        let mut out = vec![0u8; packet.len() + 8];
        let (len, offsets) = write_vcl_bitstream(&packet, &mut out).unwrap();
        assert_eq!(&out[..len], &[0, 0, 1, 0x26, 0x01, 0xAA]);
        assert_eq!(offsets, vec![0]);

        let two_slices = [0, 0, 1, 0x26, 0x01, 0x11, 0, 0, 1, 0x26, 0x01, 0x22];
        let mut out = vec![0u8; two_slices.len() + 8];
        let (len, offsets) = write_vcl_bitstream(&two_slices, &mut out).unwrap();
        assert_eq!(&out[..len], two_slices);
        assert_eq!(offsets, vec![0, 6]);
    }
}

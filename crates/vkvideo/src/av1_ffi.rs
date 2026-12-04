#![allow(non_snake_case, dead_code)]

//! AV1 encode bindings missing from ash 0.38.
//!
//! ash 0.38 (Vulkan 1.3.281) has the AV1 *decode* extension and the shared
//! `StdVideoAV1*` structures, but the `VK_KHR_video_encode_av1` structures and
//! the `StdVideoEncodeAV1*` structures were added after that header snapshot.
//! The layouts below are transcribed from the system Vulkan-Headers 1.4.363
//! (`vulkan_core.h` and `vk_video/vulkan_video_codec_av1std_encode.h`).
//!
//! Only the pieces used by this vertical slice are defined. The shared
//! sequence-header/tile/quantization structures come from ash so their layouts
//! stay tested by ash itself.

use std::ffi::c_void;

use ash::vk::native::{
    StdVideoAV1CDEF, StdVideoAV1FrameType, StdVideoAV1GlobalMotion,
    StdVideoAV1InterpolationFilter, StdVideoAV1Level, StdVideoAV1LoopFilter,
    StdVideoAV1LoopRestoration, StdVideoAV1Profile, StdVideoAV1Quantization, StdVideoAV1Segmentation,
    StdVideoAV1SequenceHeader, StdVideoAV1TileInfo, StdVideoAV1TxMode,
};

// The AV1 encode *features* structure is also needed by `vkcore` when it
// creates the shared device, so keep a single definition there.
pub(crate) use rdma_display_vkcore::video::{
    PhysicalDeviceVideoEncodeAV1FeaturesKHR,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_ENCODE_AV1_FEATURES_KHR,
};

// Vulkan structure types from the 1.4.363 headers. Keeping raw values here
// avoids inventing a second copy of the whole StructureType enum.
pub(crate) const VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_CAPABILITIES_KHR: i32 = 1_000_513_000;
pub(crate) const VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_SESSION_PARAMETERS_CREATE_INFO_KHR: i32 =
    1_000_513_001;
pub(crate) const VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_PICTURE_INFO_KHR: i32 = 1_000_513_002;
pub(crate) const VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_DPB_SLOT_INFO_KHR: i32 = 1_000_513_003;
pub(crate) const VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_PROFILE_INFO_KHR: i32 = 1_000_513_005;
pub(crate) const VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_RATE_CONTROL_INFO_KHR: i32 = 1_000_513_006;
pub(crate) const VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_SESSION_CREATE_INFO_KHR: i32 = 1_000_513_009;

pub(crate) const VK_VIDEO_CODEC_OPERATION_ENCODE_AV1_BIT_KHR: u32 = 0x0004_0000;

pub(crate) const VK_VIDEO_ENCODE_AV1_PREDICTION_MODE_INTRA_ONLY_KHR: i32 = 0;
pub(crate) const VK_VIDEO_ENCODE_AV1_RATE_CONTROL_GROUP_INTRA_KHR: i32 = 0;

pub(crate) const VK_VIDEO_ENCODE_AV1_CAPABILITY_PER_RATE_CONTROL_GROUP_MIN_MAX_Q_INDEX_BIT_KHR: u32 =
    0x0000_0001;
pub(crate) const VK_VIDEO_ENCODE_AV1_CAPABILITY_GENERATE_OBU_EXTENSION_HEADER_BIT_KHR: u32 =
    0x0000_0002;
pub(crate) const VK_VIDEO_ENCODE_AV1_CAPABILITY_FRAME_SIZE_OVERRIDE_BIT_KHR: u32 = 0x0000_0008;

pub(crate) const VK_VIDEO_ENCODE_AV1_STD_UNIFORM_TILE_SPACING_FLAG_SET_BIT_KHR: u32 = 0x0000_0001;

pub(crate) const VK_VIDEO_ENCODE_AV1_SUPERBLOCK_SIZE_64_BIT_KHR: u32 = 0x0000_0001;
pub(crate) const VK_VIDEO_ENCODE_AV1_SUPERBLOCK_SIZE_128_BIT_KHR: u32 = 0x0000_0002;

pub(crate) const VK_VIDEO_ENCODE_AV1_RATE_CONTROL_REGULAR_GOP_BIT_KHR: u32 = 0x0000_0001;
pub(crate) const VK_VIDEO_ENCODE_AV1_RATE_CONTROL_REFERENCE_PATTERN_FLAT_BIT_KHR: u32 = 0x0000_0004;

pub(crate) const STD_VIDEO_AV1_PRIMARY_REF_NONE: u8 = 7;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StdVideoEncodeAV1DecoderModelInfo {
    pub buffer_delay_length_minus_1: u8,
    pub buffer_removal_time_length_minus_1: u8,
    pub frame_presentation_time_length_minus_1: u8,
    pub reserved1: u8,
    pub num_units_in_decoding_tick: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct StdVideoEncodeAV1ExtensionHeader {
    pub temporal_id: u8,
    pub spatial_id: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct StdVideoEncodeAV1OperatingPointInfoFlags {
    /// Bit 0: decoder_model_present_for_this_op
    /// Bit 1: low_delay_mode_flag
    /// Bit 2: initial_display_delay_present_for_this_op
    pub bits: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct StdVideoEncodeAV1OperatingPointInfo {
    pub flags: StdVideoEncodeAV1OperatingPointInfoFlags,
    pub operating_point_idc: u16,
    pub seq_level_idx: u8,
    pub seq_tier: u8,
    pub decoder_buffer_delay: u32,
    pub encoder_buffer_delay: u32,
    pub initial_display_delay_minus_1: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct StdVideoEncodeAV1PictureInfoFlags {
    /// Bits in declaration order in vulkan_video_codec_av1std_encode.h.
    pub bits: u32,
}

pub(crate) const AV1_ENC_PIC_ERROR_RESILIENT_MODE: u32 = 1 << 0;
pub(crate) const AV1_ENC_PIC_DISABLE_CDF_UPDATE: u32 = 1 << 1;
pub(crate) const AV1_ENC_PIC_SHOW_FRAME: u32 = 1 << 27;

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct StdVideoEncodeAV1PictureInfo {
    pub flags: StdVideoEncodeAV1PictureInfoFlags,
    pub frame_type: StdVideoAV1FrameType,
    pub frame_presentation_time: u32,
    pub current_frame_id: u32,
    pub order_hint: u8,
    pub primary_ref_frame: u8,
    pub refresh_frame_flags: u8,
    pub coded_denom: u8,
    pub render_width_minus_1: u16,
    pub render_height_minus_1: u16,
    pub interpolation_filter: StdVideoAV1InterpolationFilter,
    pub TxMode: StdVideoAV1TxMode,
    pub delta_q_res: u8,
    pub delta_lf_res: u8,
    pub ref_order_hint: [u8; 8],
    pub ref_frame_idx: [i8; 7],
    pub reserved1: [u8; 3],
    pub delta_frame_id_minus_1: [u32; 7],
    pub pTileInfo: *const StdVideoAV1TileInfo,
    pub pQuantization: *const StdVideoAV1Quantization,
    pub pSegmentation: *const StdVideoAV1Segmentation,
    pub pLoopFilter: *const StdVideoAV1LoopFilter,
    pub pCDEF: *const StdVideoAV1CDEF,
    pub pLoopRestoration: *const StdVideoAV1LoopRestoration,
    pub pGlobalMotion: *const StdVideoAV1GlobalMotion,
    pub pExtensionHeader: *const StdVideoEncodeAV1ExtensionHeader,
    pub pBufferRemovalTimes: *const u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct StdVideoEncodeAV1ReferenceInfoFlags {
    /// Bit 0: disable_frame_end_update_cdf
    /// Bit 1: segmentation_enabled
    pub bits: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct StdVideoEncodeAV1ReferenceInfo {
    pub flags: StdVideoEncodeAV1ReferenceInfoFlags,
    pub RefFrameId: u32,
    pub frame_type: StdVideoAV1FrameType,
    pub OrderHint: u8,
    pub reserved1: [u8; 3],
    pub pExtensionHeader: *const StdVideoEncodeAV1ExtensionHeader,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VideoEncodeAV1ProfileInfoKHR {
    pub s_type: i32,
    pub p_next: *const c_void,
    pub std_profile: StdVideoAV1Profile,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VideoEncodeAV1CapabilitiesKHR {
    pub s_type: i32,
    pub p_next: *mut c_void,
    pub flags: u32,
    pub max_level: StdVideoAV1Level,
    pub coded_picture_alignment: ash::vk::Extent2D,
    pub max_tiles: ash::vk::Extent2D,
    pub min_tile_size: ash::vk::Extent2D,
    pub max_tile_size: ash::vk::Extent2D,
    pub superblock_sizes: u32,
    pub max_single_reference_count: u32,
    pub single_reference_name_mask: u32,
    pub max_unidirectional_compound_reference_count: u32,
    pub max_unidirectional_compound_group1_reference_count: u32,
    pub unidirectional_compound_reference_name_mask: u32,
    pub max_bidirectional_compound_reference_count: u32,
    pub max_bidirectional_compound_group1_reference_count: u32,
    pub max_bidirectional_compound_group2_reference_count: u32,
    pub bidirectional_compound_reference_name_mask: u32,
    pub max_temporal_layer_count: u32,
    pub max_spatial_layer_count: u32,
    pub max_operating_points: u32,
    pub min_q_index: u32,
    pub max_q_index: u32,
    pub prefers_gop_remaining_frames: u32,
    pub requires_gop_remaining_frames: u32,
    pub std_syntax_flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VideoEncodeAV1SessionCreateInfoKHR {
    pub s_type: i32,
    pub p_next: *const c_void,
    pub use_max_level: u32,
    pub max_level: StdVideoAV1Level,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VideoEncodeAV1SessionParametersCreateInfoKHR {
    pub s_type: i32,
    pub p_next: *const c_void,
    pub p_std_sequence_header: *const StdVideoAV1SequenceHeader,
    pub p_std_decoder_model_info: *const StdVideoEncodeAV1DecoderModelInfo,
    pub std_operating_point_count: u32,
    pub p_std_operating_points: *const StdVideoEncodeAV1OperatingPointInfo,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VideoEncodeAV1PictureInfoKHR {
    pub s_type: i32,
    pub p_next: *const c_void,
    pub prediction_mode: i32,
    pub rate_control_group: i32,
    pub constant_q_index: u32,
    pub p_std_picture_info: *const StdVideoEncodeAV1PictureInfo,
    pub reference_name_slot_indices: [i32; 7],
    pub primary_reference_cdf_only: u32,
    pub generate_obu_extension_header: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VideoEncodeAV1DpbSlotInfoKHR {
    pub s_type: i32,
    pub p_next: *const c_void,
    pub p_std_reference_info: *const StdVideoEncodeAV1ReferenceInfo,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VideoEncodeAV1RateControlInfoKHR {
    pub s_type: i32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub gop_frame_count: u32,
    pub key_frame_period: u32,
    pub consecutive_bipredictive_frame_count: u32,
    pub temporal_layer_count: u32,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    #[test]
    fn layouts_match_vulkan_headers_1_4_363() {
        assert_eq!(size_of::<VideoEncodeAV1ProfileInfoKHR>(), 24);
        assert_eq!(size_of::<VideoEncodeAV1CapabilitiesKHR>(), 128);
        assert_eq!(size_of::<VideoEncodeAV1SessionCreateInfoKHR>(), 24);
        assert_eq!(size_of::<VideoEncodeAV1SessionParametersCreateInfoKHR>(), 48);
        assert_eq!(size_of::<VideoEncodeAV1PictureInfoKHR>(), 80);
        assert_eq!(size_of::<VideoEncodeAV1DpbSlotInfoKHR>(), 24);
        assert_eq!(size_of::<VideoEncodeAV1RateControlInfoKHR>(), 40);
        assert_eq!(size_of::<StdVideoEncodeAV1DecoderModelInfo>(), 8);
        assert_eq!(size_of::<StdVideoEncodeAV1ExtensionHeader>(), 2);
        assert_eq!(size_of::<StdVideoEncodeAV1OperatingPointInfo>(), 20);
        assert_eq!(size_of::<StdVideoEncodeAV1PictureInfo>(), 152);
        assert_eq!(size_of::<StdVideoEncodeAV1ReferenceInfo>(), 24);
        assert_eq!(size_of::<PhysicalDeviceVideoEncodeAV1FeaturesKHR>(), 24);
        assert_eq!(
            offset_of!(PhysicalDeviceVideoEncodeAV1FeaturesKHR, video_encode_av1),
            16
        );

        assert_eq!(
            offset_of!(VideoEncodeAV1PictureInfoKHR, constant_q_index),
            24
        );
        assert_eq!(
            offset_of!(VideoEncodeAV1PictureInfoKHR, p_std_picture_info),
            32
        );
        assert_eq!(
            offset_of!(VideoEncodeAV1PictureInfoKHR, reference_name_slot_indices),
            40
        );
        assert_eq!(
            offset_of!(VideoEncodeAV1PictureInfoKHR, primary_reference_cdf_only),
            68
        );
        assert_eq!(
            offset_of!(VideoEncodeAV1PictureInfoKHR, generate_obu_extension_header),
            72
        );
        assert_eq!(offset_of!(StdVideoEncodeAV1PictureInfo, pTileInfo), 80);
        assert_eq!(
            offset_of!(StdVideoEncodeAV1PictureInfo, pQuantization),
            88
        );
        assert_eq!(
            offset_of!(VideoEncodeAV1CapabilitiesKHR, coded_picture_alignment),
            24
        );
        assert_eq!(
            offset_of!(VideoEncodeAV1CapabilitiesKHR, superblock_sizes),
            56
        );
        assert_eq!(offset_of!(VideoEncodeAV1CapabilitiesKHR, min_q_index), 108);
    }
}

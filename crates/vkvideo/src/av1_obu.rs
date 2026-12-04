//! Minimal AV1 OBU reader/writer and key-frame header parser.
//!
//! This is intentionally not a general AV1 decoder. It handles the syntax the
//! low-latency all-intra path needs: a sequence header (written by us) and one
//! complete key frame per access unit (written by the hardware encoder). The
//! frame header parser follows the AV1 syntax in the specification, including
//! tile layout, quantization, segmentation, loop filters, CDEF and restoration,
//! so it can describe what the driver actually emitted rather than assuming the
//! configured values.

use anyhow::{bail, ensure, Context, Result};
use ash::vk::native::*;

use crate::av1_ffi::StdVideoEncodeAV1DecoderModelInfo;

pub(crate) const OBU_SEQUENCE_HEADER: u8 = 1;
pub(crate) const OBU_TEMPORAL_DELIMITER: u8 = 2;
pub(crate) const OBU_FRAME_HEADER: u8 = 3;
pub(crate) const OBU_TILE_GROUP: u8 = 4;
pub(crate) const OBU_METADATA: u8 = 5;
pub(crate) const OBU_FRAME: u8 = 6;
pub(crate) const OBU_REDUNDANT_FRAME_HEADER: u8 = 7;
pub(crate) const OBU_TILE_LIST: u8 = 8;
pub(crate) const OBU_PADDING: u8 = 15;

const MAX_TILE_COLS: usize = 64;
const MAX_TILE_ROWS: usize = 64;
const MAX_TILES: usize = 256;

#[derive(Clone, Debug)]
#[allow(dead_code)]
pub(crate) struct Obu<'a> {
    pub start: usize,
    pub end: usize,
    pub obu_type: u8,
    pub payload: &'a [u8],
}

/// Split an Annex-B-like AV1 OBU stream. AV1 OBUs are length-prefixed and do
/// not use start codes.
pub(crate) fn obus(data: &[u8]) -> Result<Vec<Obu<'_>>> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < data.len() {
        let start = i;
        let header = data[i];
        ensure!(
            header & 0x80 == 0,
            "AV1 OBU at {i} has the forbidden bit set"
        );
        let obu_type = (header >> 3) & 0x0f;
        let extension = header & 0x04 != 0;
        let has_size = header & 0x02 != 0;
        ensure!(header & 0x01 == 0, "AV1 OBU at {i} has reserved bit set");
        i += 1;
        if extension {
            ensure!(i < data.len(), "truncated AV1 OBU extension header");
            i += 1;
        }
        let size = if has_size {
            let (size, used) = leb128(&data[i..]).context("AV1 OBU size")?;
            i += used;
            size
        } else {
            data.len() - i
        };
        let payload_start = i;
        let end = payload_start
            .checked_add(size)
            .context("AV1 OBU size overflow")?;
        ensure!(
            end <= data.len(),
            "AV1 OBU at {start} extends past the packet ({end} > {})",
            data.len()
        );
        out.push(Obu {
            start,
            end,
            obu_type,
            payload: &data[payload_start..end],
        });
        i = end;
    }
    Ok(out)
}

fn leb128(data: &[u8]) -> Result<(usize, usize)> {
    let mut value = 0usize;
    let mut shift = 0u32;
    for (i, &b) in data.iter().enumerate() {
        ensure!(shift < usize::BITS, "AV1 LEB128 value too large");
        value |= ((b & 0x7f) as usize) << shift;
        if b & 0x80 == 0 {
            return Ok((value, i + 1));
        }
        shift += 7;
    }
    bail!("truncated AV1 LEB128 value")
}

pub(crate) fn append_obu(out: &mut Vec<u8>, obu_type: u8, payload: &[u8]) {
    // forbidden=0, type, extension=0, has_size=1, reserved=0.
    out.push((obu_type << 3) | 0x02);
    write_leb128(out, payload.len());
    out.extend_from_slice(payload);
}

fn write_leb128(out: &mut Vec<u8>, mut value: usize) {
    loop {
        let mut byte = (value & 0x7f) as u8;
        value >>= 7;
        if value != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if value == 0 {
            break;
        }
    }
}

#[derive(Default)]
pub(crate) struct BitWriter {
    bytes: Vec<u8>,
    bit_len: usize,
}

impl BitWriter {
    pub(crate) fn put_bit(&mut self, bit: u32) {
        if self.bit_len % 8 == 0 {
            self.bytes.push(0);
        }
        if bit & 1 != 0 {
            let last = self.bytes.len() - 1;
            self.bytes[last] |= 1 << (7 - (self.bit_len % 8));
        }
        self.bit_len += 1;
    }

    pub(crate) fn put_bits(&mut self, value: u32, bits: usize) {
        for i in (0..bits).rev() {
            self.put_bit((value >> i) & 1);
        }
    }

    pub(crate) fn put_uvlc(&mut self, value: u32) {
        let v = value as u64 + 1;
        let n = 63 - v.leading_zeros() as usize;
        for _ in 0..n {
            self.put_bit(0);
        }
        self.put_bit(1);
        for i in (0..n).rev() {
            self.put_bit(((v >> i) & 1) as u32);
        }
    }

    pub(crate) fn trailing_bits(&mut self) {
        self.put_bit(1);
        while self.bit_len % 8 != 0 {
            self.put_bit(0);
        }
    }

    pub(crate) fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }
}

pub(crate) struct BitReader<'a> {
    data: &'a [u8],
    bit: usize,
}

impl<'a> BitReader<'a> {
    pub(crate) fn new(data: &'a [u8]) -> Self {
        Self { data, bit: 0 }
    }

    pub(crate) fn byte_pos(&self) -> usize {
        (self.bit + 7) / 8
    }

    pub(crate) fn read_bit(&mut self) -> Result<u32> {
        ensure!(self.bit < self.data.len() * 8, "truncated AV1 bitstream");
        let byte = self.data[self.bit / 8];
        let value = (byte >> (7 - (self.bit % 8))) & 1;
        self.bit += 1;
        Ok(value as u32)
    }

    pub(crate) fn read_bits(&mut self, bits: usize) -> Result<u32> {
        ensure!(bits <= 32, "AV1 bit read of {bits} bits");
        let mut value = 0u32;
        for _ in 0..bits {
            value = (value << 1) | self.read_bit()?;
        }
        Ok(value)
    }

    pub(crate) fn read_signed(&mut self, bits: usize) -> Result<i32> {
        ensure!(bits > 0 && bits <= 32, "AV1 signed read of {bits} bits");
        let value = self.read_bits(bits)?;
        let sign = 1u32 << (bits - 1);
        if value & sign != 0 {
            Ok((value as i64 - (1i64 << bits)) as i32)
        } else {
            Ok(value as i32)
        }
    }

    pub(crate) fn read_uvlc(&mut self) -> Result<u32> {
        let mut zeroes = 0u32;
        while self.read_bit()? == 0 {
            zeroes += 1;
            ensure!(zeroes < 32, "invalid AV1 uvlc value");
        }
        let rest = if zeroes == 0 {
            0
        } else {
            self.read_bits(zeroes as usize)?
        };
        Ok(rest + (1u32 << zeroes) - 1)
    }

    pub(crate) fn read_ns(&mut self, n: u32) -> Result<u32> {
        ensure!(n > 0, "AV1 ns(0)");
        let w = u32::BITS - n.leading_zeros();
        let m = (1u32 << w) - n;
        let v = if w > 1 { self.read_bits((w - 1) as usize)? } else { 0 };
        if v < m {
            Ok(v)
        } else {
            let extra = self.read_bit()?;
            Ok((v << 1) - m + extra)
        }
    }

    pub(crate) fn read_increment(&mut self, min: u32, max: u32) -> Result<u32> {
        ensure!(min <= max, "invalid AV1 increment range");
        let mut value = min;
        while value < max {
            if self.read_bit()? == 0 {
                break;
            }
            value += 1;
        }
        Ok(value)
    }

    /// AV1 byte_alignment() reads zero bits until the next byte boundary.
    pub(crate) fn byte_align(&mut self) -> Result<()> {
        while self.bit % 8 != 0 {
            ensure!(self.read_bit()? == 0, "non-zero AV1 alignment bit");
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ColorSyntax {
    pub high_bitdepth: bool,
    pub twelve_bit: bool,
    pub mono_chrome: bool,
    pub color_description_present: bool,
    pub color_primaries: u8,
    pub transfer_characteristics: u8,
    pub matrix_coefficients: u8,
    pub color_range: bool,
    pub subsampling_x: u8,
    pub subsampling_y: u8,
    pub chroma_sample_position: u8,
    pub separate_uv_delta_q: bool,
}

impl ColorSyntax {
    pub(crate) fn bit_depth(&self) -> u8 {
        if self.twelve_bit {
            12
        } else if self.high_bitdepth {
            10
        } else {
            8
        }
    }

    pub(crate) fn num_planes(&self) -> u8 {
        if self.mono_chrome {
            1
        } else {
            3
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SequenceHeaderSyntax {
    pub seq_profile: u8,
    pub still_picture: bool,
    pub reduced_still_picture_header: bool,
    pub timing_info_present_flag: bool,
    pub num_units_in_display_tick: u32,
    pub time_scale: u32,
    pub equal_picture_interval: bool,
    pub num_ticks_per_picture_minus_1: u32,
    pub decoder_model_info_present_flag: bool,
    pub decoder_model: StdVideoEncodeAV1DecoderModelInfo,
    pub initial_display_delay_present_flag: bool,
    pub operating_points_cnt_minus_1: u8,
    pub operating_point_idc: [u16; 32],
    pub seq_level_idx: [u8; 32],
    pub seq_tier: [u8; 32],
    pub decoder_model_present_for_this_op: [bool; 32],
    pub low_delay_mode_flag: [bool; 32],
    pub initial_display_delay_present_for_this_op: [bool; 32],
    pub decoder_buffer_delay: [u32; 32],
    pub encoder_buffer_delay: [u32; 32],
    pub initial_display_delay_minus_1: [u8; 32],
    pub frame_width_bits_minus_1: u8,
    pub frame_height_bits_minus_1: u8,
    pub max_frame_width_minus_1: u16,
    pub max_frame_height_minus_1: u16,
    pub frame_id_numbers_present_flag: bool,
    pub delta_frame_id_length_minus_2: u8,
    pub additional_frame_id_length_minus_1: u8,
    pub use_128x128_superblock: bool,
    pub enable_filter_intra: bool,
    pub enable_intra_edge_filter: bool,
    pub enable_interintra_compound: bool,
    pub enable_masked_compound: bool,
    pub enable_warped_motion: bool,
    pub enable_dual_filter: bool,
    pub enable_order_hint: bool,
    pub enable_jnt_comp: bool,
    pub enable_ref_frame_mvs: bool,
    pub seq_choose_screen_content_tools: bool,
    pub seq_force_screen_content_tools: u8,
    pub seq_choose_integer_mv: bool,
    pub seq_force_integer_mv: u8,
    pub order_hint_bits_minus_1: u8,
    pub enable_superres: bool,
    pub enable_cdef: bool,
    pub enable_restoration: bool,
    pub color: ColorSyntax,
    pub film_grain_params_present: bool,
}

impl Default for SequenceHeaderSyntax {
    fn default() -> Self {
        Self {
            seq_profile: 0,
            still_picture: false,
            reduced_still_picture_header: false,
            timing_info_present_flag: false,
            num_units_in_display_tick: 1,
            time_scale: 30,
            equal_picture_interval: true,
            num_ticks_per_picture_minus_1: 0,
            decoder_model_info_present_flag: false,
            decoder_model: unsafe { std::mem::zeroed() },
            initial_display_delay_present_flag: false,
            operating_points_cnt_minus_1: 0,
            operating_point_idc: [0; 32],
            seq_level_idx: [0; 32],
            seq_tier: [0; 32],
            decoder_model_present_for_this_op: [false; 32],
            low_delay_mode_flag: [false; 32],
            initial_display_delay_present_for_this_op: [false; 32],
            decoder_buffer_delay: [0; 32],
            encoder_buffer_delay: [0; 32],
            initial_display_delay_minus_1: [0; 32],
            frame_width_bits_minus_1: 7,
            frame_height_bits_minus_1: 7,
            max_frame_width_minus_1: 255,
            max_frame_height_minus_1: 255,
            frame_id_numbers_present_flag: false,
            delta_frame_id_length_minus_2: 0,
            additional_frame_id_length_minus_1: 0,
            use_128x128_superblock: false,
            enable_filter_intra: true,
            enable_intra_edge_filter: true,
            enable_interintra_compound: false,
            enable_masked_compound: false,
            enable_warped_motion: false,
            enable_dual_filter: false,
            enable_order_hint: false,
            enable_jnt_comp: false,
            enable_ref_frame_mvs: false,
            seq_choose_screen_content_tools: false,
            seq_force_screen_content_tools: 0,
            seq_choose_integer_mv: false,
            seq_force_integer_mv: 2,
            order_hint_bits_minus_1: 0,
            enable_superres: false,
            enable_cdef: false,
            enable_restoration: false,
            color: ColorSyntax {
                high_bitdepth: false,
                twelve_bit: false,
                mono_chrome: false,
                color_description_present: false,
                color_primaries: 2,
                transfer_characteristics: 2,
                matrix_coefficients: 2,
                color_range: false,
                subsampling_x: 1,
                subsampling_y: 1,
                chroma_sample_position: 0,
                separate_uv_delta_q: false,
            },
            film_grain_params_present: false,
        }
    }
}

impl SequenceHeaderSyntax {
    pub(crate) fn for_config(width: u32, height: u32, fps: u32, use_128x128: bool, level: u8) -> Self {
        let width_bits = 31 - (width - 1).max(1).leading_zeros();
        let height_bits = 31 - (height - 1).max(1).leading_zeros();
        let mut s = Self {
            max_frame_width_minus_1: (width - 1).min(u16::MAX as u32) as u16,
            max_frame_height_minus_1: (height - 1).min(u16::MAX as u32) as u16,
            frame_width_bits_minus_1: width_bits as u8,
            frame_height_bits_minus_1: height_bits as u8,
            use_128x128_superblock: use_128x128,
            timing_info_present_flag: true,
            num_units_in_display_tick: 1,
            time_scale: fps.max(1),
            equal_picture_interval: true,
            num_ticks_per_picture_minus_1: 0,
            // FFmpeg's Vulkan AV1 encoder enables order hints even for
            // all-intra streams. Keeping the same sequence shape avoids
            // driver-specific parameter differences; every key frame uses
            // order_hint 0 and still refreshes all reference slots.
            enable_order_hint: true,
            order_hint_bits_minus_1: 0,
            ..Default::default()
        };
        s.seq_level_idx[0] = level;
        s.seq_tier[0] = 0;
        s.operating_point_idc[0] = 0;
        s
    }

}

pub(crate) fn parse_sequence_header(payload: &[u8]) -> Result<SequenceHeaderSyntax> {
    let mut r = BitReader::new(payload);
    let mut s = SequenceHeaderSyntax::default();
    s.seq_profile = r.read_bits(3)? as u8;
    ensure!(s.seq_profile <= 2, "invalid AV1 seq_profile {}", s.seq_profile);
    s.still_picture = r.read_bit()? != 0;
    s.reduced_still_picture_header = r.read_bit()? != 0;
    if s.reduced_still_picture_header {
        s.timing_info_present_flag = false;
        s.decoder_model_info_present_flag = false;
        s.initial_display_delay_present_flag = false;
        s.operating_points_cnt_minus_1 = 0;
        s.operating_point_idc[0] = 0;
        s.seq_level_idx[0] = r.read_bits(5)? as u8;
        s.seq_tier[0] = 0;
    } else {
        s.timing_info_present_flag = r.read_bit()? != 0;
        if s.timing_info_present_flag {
            s.num_units_in_display_tick = r.read_bits(32)?;
            s.time_scale = r.read_bits(32)?;
            s.equal_picture_interval = r.read_bit()? != 0;
            if s.equal_picture_interval {
                s.num_ticks_per_picture_minus_1 = r.read_uvlc()?;
            }
            s.decoder_model_info_present_flag = r.read_bit()? != 0;
            if s.decoder_model_info_present_flag {
                s.decoder_model.buffer_delay_length_minus_1 = r.read_bits(5)? as u8;
                s.decoder_model.num_units_in_decoding_tick = r.read_bits(32)?;
                s.decoder_model.buffer_removal_time_length_minus_1 = r.read_bits(5)? as u8;
                s.decoder_model.frame_presentation_time_length_minus_1 = r.read_bits(5)? as u8;
            }
        }
        s.initial_display_delay_present_flag = r.read_bit()? != 0;
        s.operating_points_cnt_minus_1 = r.read_bits(5)? as u8;
        ensure!(
            s.operating_points_cnt_minus_1 < 32,
            "AV1 operating_points_cnt_minus_1 out of range"
        );
        for i in 0..=s.operating_points_cnt_minus_1 as usize {
            s.operating_point_idc[i] = r.read_bits(12)? as u16;
            s.seq_level_idx[i] = r.read_bits(5)? as u8;
            s.seq_tier[i] = if s.seq_level_idx[i] > 7 {
                r.read_bit()? as u8
            } else {
                0
            };
            if s.decoder_model_info_present_flag {
                s.decoder_model_present_for_this_op[i] = r.read_bit()? != 0;
                if s.decoder_model_present_for_this_op[i] {
                    let n = s.decoder_model.buffer_delay_length_minus_1 as usize + 1;
                    s.decoder_buffer_delay[i] = r.read_bits(n)?;
                    s.encoder_buffer_delay[i] = r.read_bits(n)?;
                    s.low_delay_mode_flag[i] = r.read_bit()? != 0;
                }
            }
            if s.initial_display_delay_present_flag {
                s.initial_display_delay_present_for_this_op[i] = r.read_bit()? != 0;
                if s.initial_display_delay_present_for_this_op[i] {
                    s.initial_display_delay_minus_1[i] = r.read_bits(4)? as u8;
                }
            }
        }
    }
    s.frame_width_bits_minus_1 = r.read_bits(4)? as u8;
    s.frame_height_bits_minus_1 = r.read_bits(4)? as u8;
    ensure!(
        s.frame_width_bits_minus_1 < 16 && s.frame_height_bits_minus_1 < 16,
        "AV1 frame dimension bit width out of range"
    );
    s.max_frame_width_minus_1 =
        r.read_bits(s.frame_width_bits_minus_1 as usize + 1)? as u16;
    s.max_frame_height_minus_1 =
        r.read_bits(s.frame_height_bits_minus_1 as usize + 1)? as u16;
    if s.reduced_still_picture_header {
        s.frame_id_numbers_present_flag = false;
    } else {
        s.frame_id_numbers_present_flag = r.read_bit()? != 0;
    }
    if s.frame_id_numbers_present_flag {
        s.delta_frame_id_length_minus_2 = r.read_bits(4)? as u8;
        s.additional_frame_id_length_minus_1 = r.read_bits(3)? as u8;
    }
    s.use_128x128_superblock = r.read_bit()? != 0;
    s.enable_filter_intra = r.read_bit()? != 0;
    s.enable_intra_edge_filter = r.read_bit()? != 0;
    if s.reduced_still_picture_header {
        s.enable_interintra_compound = false;
        s.enable_masked_compound = false;
        s.enable_warped_motion = false;
        s.enable_dual_filter = false;
        s.enable_order_hint = false;
        s.enable_jnt_comp = false;
        s.enable_ref_frame_mvs = false;
        s.seq_choose_screen_content_tools = false;
        s.seq_force_screen_content_tools = 2;
        s.seq_force_integer_mv = 2;
    } else {
        s.enable_interintra_compound = r.read_bit()? != 0;
        s.enable_masked_compound = r.read_bit()? != 0;
        s.enable_warped_motion = r.read_bit()? != 0;
        s.enable_dual_filter = r.read_bit()? != 0;
        s.enable_order_hint = r.read_bit()? != 0;
        if s.enable_order_hint {
            s.enable_jnt_comp = r.read_bit()? != 0;
            s.enable_ref_frame_mvs = r.read_bit()? != 0;
        }
        s.seq_choose_screen_content_tools = r.read_bit()? != 0;
        s.seq_force_screen_content_tools = if s.seq_choose_screen_content_tools {
            2
        } else {
            r.read_bit()? as u8
        };
        if s.seq_force_screen_content_tools > 0 {
            s.seq_choose_integer_mv = r.read_bit()? != 0;
            s.seq_force_integer_mv = if s.seq_choose_integer_mv {
                2
            } else {
                r.read_bit()? as u8
            };
        } else {
            s.seq_force_integer_mv = 2;
        }
        if s.enable_order_hint {
            s.order_hint_bits_minus_1 = r.read_bits(3)? as u8;
        }
    }
    s.enable_superres = r.read_bit()? != 0;
    s.enable_cdef = r.read_bit()? != 0;
    s.enable_restoration = r.read_bit()? != 0;
    s.color = parse_color_config(&mut r, s.seq_profile)?;
    s.film_grain_params_present = r.read_bit()? != 0;
    Ok(s)
}

fn parse_color_config(r: &mut BitReader<'_>, seq_profile: u8) -> Result<ColorSyntax> {
    let mut c = ColorSyntax::default();
    c.high_bitdepth = r.read_bit()? != 0;
    if seq_profile == 2 && c.high_bitdepth {
        c.twelve_bit = r.read_bit()? != 0;
    }
    if seq_profile == 1 {
        c.mono_chrome = false;
    } else {
        c.mono_chrome = r.read_bit()? != 0;
    }
    c.color_description_present = r.read_bit()? != 0;
    if c.color_description_present {
        c.color_primaries = r.read_bits(8)? as u8;
        c.transfer_characteristics = r.read_bits(8)? as u8;
        c.matrix_coefficients = r.read_bits(8)? as u8;
    } else {
        c.color_primaries = 2;
        c.transfer_characteristics = 2;
        c.matrix_coefficients = 2;
    }
    if c.mono_chrome {
        c.color_range = r.read_bit()? != 0;
        c.subsampling_x = 1;
        c.subsampling_y = 1;
        c.chroma_sample_position = 0;
        c.separate_uv_delta_q = false;
    } else if c.color_primaries == 1 && c.transfer_characteristics == 13 && c.matrix_coefficients == 0
    {
        c.color_range = true;
        c.subsampling_x = 0;
        c.subsampling_y = 0;
        c.separate_uv_delta_q = r.read_bit()? != 0;
    } else {
        c.color_range = r.read_bit()? != 0;
        if seq_profile == 0 {
            c.subsampling_x = 1;
            c.subsampling_y = 1;
        } else if seq_profile == 1 {
            c.subsampling_x = 0;
            c.subsampling_y = 0;
        } else if c.bit_depth() == 12 {
            c.subsampling_x = r.read_bit()? as u8;
            if c.subsampling_x != 0 {
                c.subsampling_y = r.read_bit()? as u8;
            } else {
                c.subsampling_y = 0;
            }
        } else {
            c.subsampling_x = 1;
            c.subsampling_y = 0;
        }
        if c.subsampling_x != 0 && c.subsampling_y != 0 {
            c.chroma_sample_position = r.read_bits(2)? as u8;
        }
        c.separate_uv_delta_q = r.read_bit()? != 0;
    }
    Ok(c)
}

pub(crate) fn write_sequence_header_obu(s: &SequenceHeaderSyntax) -> Vec<u8> {
    let mut w = BitWriter::default();
    w.put_bits(s.seq_profile as u32, 3);
    w.put_bit(s.still_picture as u32);
    w.put_bit(s.reduced_still_picture_header as u32);
    if s.reduced_still_picture_header {
        w.put_bits(s.seq_level_idx[0] as u32, 5);
    } else {
        w.put_bit(s.timing_info_present_flag as u32);
        if s.timing_info_present_flag {
            w.put_bits(s.num_units_in_display_tick, 32);
            w.put_bits(s.time_scale, 32);
            w.put_bit(s.equal_picture_interval as u32);
            if s.equal_picture_interval {
                w.put_uvlc(s.num_ticks_per_picture_minus_1);
            }
            w.put_bit(s.decoder_model_info_present_flag as u32);
            if s.decoder_model_info_present_flag {
                w.put_bits(s.decoder_model.buffer_delay_length_minus_1 as u32, 5);
                w.put_bits(s.decoder_model.num_units_in_decoding_tick, 32);
                w.put_bits(s.decoder_model.buffer_removal_time_length_minus_1 as u32, 5);
                w.put_bits(s.decoder_model.frame_presentation_time_length_minus_1 as u32, 5);
            }
        }
        w.put_bit(s.initial_display_delay_present_flag as u32);
        w.put_bits(s.operating_points_cnt_minus_1 as u32, 5);
        for i in 0..=s.operating_points_cnt_minus_1 as usize {
            w.put_bits(s.operating_point_idc[i] as u32, 12);
            w.put_bits(s.seq_level_idx[i] as u32, 5);
            if s.seq_level_idx[i] > 7 {
                w.put_bit(s.seq_tier[i] as u32);
            }
            if s.decoder_model_info_present_flag {
                w.put_bit(s.decoder_model_present_for_this_op[i] as u32);
                if s.decoder_model_present_for_this_op[i] {
                    let n = s.decoder_model.buffer_delay_length_minus_1 as usize + 1;
                    w.put_bits(s.decoder_buffer_delay[i], n);
                    w.put_bits(s.encoder_buffer_delay[i], n);
                    w.put_bit(s.low_delay_mode_flag[i] as u32);
                }
            }
            if s.initial_display_delay_present_flag {
                w.put_bit(s.initial_display_delay_present_for_this_op[i] as u32);
                if s.initial_display_delay_present_for_this_op[i] {
                    w.put_bits(s.initial_display_delay_minus_1[i] as u32, 4);
                }
            }
        }
    }
    w.put_bits(s.frame_width_bits_minus_1 as u32, 4);
    w.put_bits(s.frame_height_bits_minus_1 as u32, 4);
    w.put_bits(
        s.max_frame_width_minus_1 as u32,
        s.frame_width_bits_minus_1 as usize + 1,
    );
    w.put_bits(
        s.max_frame_height_minus_1 as u32,
        s.frame_height_bits_minus_1 as usize + 1,
    );
    if !s.reduced_still_picture_header {
        w.put_bit(s.frame_id_numbers_present_flag as u32);
        if s.frame_id_numbers_present_flag {
            w.put_bits(s.delta_frame_id_length_minus_2 as u32, 4);
            w.put_bits(s.additional_frame_id_length_minus_1 as u32, 3);
        }
    }
    w.put_bit(s.use_128x128_superblock as u32);
    w.put_bit(s.enable_filter_intra as u32);
    w.put_bit(s.enable_intra_edge_filter as u32);
    if s.reduced_still_picture_header {
        // all inferred
    } else {
        w.put_bit(s.enable_interintra_compound as u32);
        w.put_bit(s.enable_masked_compound as u32);
        w.put_bit(s.enable_warped_motion as u32);
        w.put_bit(s.enable_dual_filter as u32);
        w.put_bit(s.enable_order_hint as u32);
        if s.enable_order_hint {
            w.put_bit(s.enable_jnt_comp as u32);
            w.put_bit(s.enable_ref_frame_mvs as u32);
        }
        w.put_bit(s.seq_choose_screen_content_tools as u32);
        if !s.seq_choose_screen_content_tools {
            w.put_bit(s.seq_force_screen_content_tools as u32);
        }
        if s.seq_force_screen_content_tools > 0 {
            w.put_bit(s.seq_choose_integer_mv as u32);
            if !s.seq_choose_integer_mv {
                w.put_bit(s.seq_force_integer_mv as u32);
            }
        }
        if s.enable_order_hint {
            w.put_bits(s.order_hint_bits_minus_1 as u32, 3);
        }
    }
    w.put_bit(s.enable_superres as u32);
    w.put_bit(s.enable_cdef as u32);
    w.put_bit(s.enable_restoration as u32);
    write_color_config(&mut w, &s.color, s.seq_profile);
    w.put_bit(s.film_grain_params_present as u32);
    w.trailing_bits();
    let payload = w.into_bytes();
    let mut out = Vec::with_capacity(payload.len() + 8);
    append_obu(&mut out, OBU_SEQUENCE_HEADER, &payload);
    out
}

fn write_color_config(w: &mut BitWriter, c: &ColorSyntax, seq_profile: u8) {
    w.put_bit(c.high_bitdepth as u32);
    if seq_profile == 2 && c.high_bitdepth {
        w.put_bit(c.twelve_bit as u32);
    }
    if seq_profile != 1 {
        w.put_bit(c.mono_chrome as u32);
    }
    w.put_bit(c.color_description_present as u32);
    if c.color_description_present {
        w.put_bits(c.color_primaries as u32, 8);
        w.put_bits(c.transfer_characteristics as u32, 8);
        w.put_bits(c.matrix_coefficients as u32, 8);
    }
    if c.mono_chrome {
        w.put_bit(c.color_range as u32);
    } else if c.color_primaries == 1 && c.transfer_characteristics == 13 && c.matrix_coefficients == 0
    {
        w.put_bit(c.separate_uv_delta_q as u32);
    } else {
        w.put_bit(c.color_range as u32);
        if seq_profile == 2 && c.bit_depth() == 12 {
            w.put_bit(c.subsampling_x as u32);
            if c.subsampling_x != 0 {
                w.put_bit(c.subsampling_y as u32);
            }
        }
        if c.subsampling_x != 0 && c.subsampling_y != 0 {
            w.put_bits(c.chroma_sample_position as u32, 2);
        }
        w.put_bit(c.separate_uv_delta_q as u32);
    }
}

/// Vulkan AV1 sequence parameters plus the Annex-B-like OBU header bytes.
pub(crate) struct Av1SequenceParams {
    pub(crate) syntax: SequenceHeaderSyntax,
    _color: Box<StdVideoAV1ColorConfig>,
    _timing: Box<StdVideoAV1TimingInfo>,
    header: Box<StdVideoAV1SequenceHeader>,
    pub(crate) decoder_model: Box<StdVideoEncodeAV1DecoderModelInfo>,
    pub(crate) operating_point: Box<crate::av1_ffi::StdVideoEncodeAV1OperatingPointInfo>,
    pub(crate) obu: Vec<u8>,
}

impl Av1SequenceParams {
    pub(crate) fn new(syntax: SequenceHeaderSyntax) -> Self {
        let mut color: StdVideoAV1ColorConfig = unsafe { std::mem::zeroed() };
        let mut cf = unsafe { std::mem::zeroed::<StdVideoAV1ColorConfigFlags>() };
        cf.set_mono_chrome(syntax.color.mono_chrome as u32);
        cf.set_color_range(syntax.color.color_range as u32);
        cf.set_separate_uv_delta_q(syntax.color.separate_uv_delta_q as u32);
        cf.set_color_description_present_flag(syntax.color.color_description_present as u32);
        color.flags = cf;
        color.BitDepth = syntax.color.bit_depth();
        color.subsampling_x = syntax.color.subsampling_x;
        color.subsampling_y = syntax.color.subsampling_y;
        color.color_primaries = syntax.color.color_primaries as StdVideoAV1ColorPrimaries;
        color.transfer_characteristics =
            syntax.color.transfer_characteristics as StdVideoAV1TransferCharacteristics;
        color.matrix_coefficients =
            syntax.color.matrix_coefficients as StdVideoAV1MatrixCoefficients;
        color.chroma_sample_position =
            syntax.color.chroma_sample_position as StdVideoAV1ChromaSamplePosition;
        let color = Box::new(color);

        let mut timing: StdVideoAV1TimingInfo = unsafe { std::mem::zeroed() };
        let mut tf = unsafe { std::mem::zeroed::<StdVideoAV1TimingInfoFlags>() };
        tf.set_equal_picture_interval(syntax.equal_picture_interval as u32);
        timing.flags = tf;
        timing.num_units_in_display_tick = syntax.num_units_in_display_tick;
        timing.time_scale = syntax.time_scale;
        timing.num_ticks_per_picture_minus_1 = syntax.num_ticks_per_picture_minus_1;
        let timing = Box::new(timing);

        let mut header: StdVideoAV1SequenceHeader = unsafe { std::mem::zeroed() };
        let mut hf = unsafe { std::mem::zeroed::<StdVideoAV1SequenceHeaderFlags>() };
        hf.set_still_picture(syntax.still_picture as u32);
        hf.set_reduced_still_picture_header(syntax.reduced_still_picture_header as u32);
        hf.set_use_128x128_superblock(syntax.use_128x128_superblock as u32);
        hf.set_enable_filter_intra(syntax.enable_filter_intra as u32);
        hf.set_enable_intra_edge_filter(syntax.enable_intra_edge_filter as u32);
        hf.set_enable_interintra_compound(syntax.enable_interintra_compound as u32);
        hf.set_enable_masked_compound(syntax.enable_masked_compound as u32);
        hf.set_enable_warped_motion(syntax.enable_warped_motion as u32);
        hf.set_enable_dual_filter(syntax.enable_dual_filter as u32);
        hf.set_enable_order_hint(syntax.enable_order_hint as u32);
        hf.set_enable_jnt_comp(syntax.enable_jnt_comp as u32);
        hf.set_enable_ref_frame_mvs(syntax.enable_ref_frame_mvs as u32);
        hf.set_frame_id_numbers_present_flag(syntax.frame_id_numbers_present_flag as u32);
        hf.set_enable_superres(syntax.enable_superres as u32);
        hf.set_enable_cdef(syntax.enable_cdef as u32);
        hf.set_enable_restoration(syntax.enable_restoration as u32);
        hf.set_film_grain_params_present(syntax.film_grain_params_present as u32);
        hf.set_timing_info_present_flag(syntax.timing_info_present_flag as u32);
        hf.set_initial_display_delay_present_flag(syntax.initial_display_delay_present_flag as u32);
        header.flags = hf;
        header.seq_profile = syntax.seq_profile as StdVideoAV1Profile;
        header.frame_width_bits_minus_1 = syntax.frame_width_bits_minus_1;
        header.frame_height_bits_minus_1 = syntax.frame_height_bits_minus_1;
        header.max_frame_width_minus_1 = syntax.max_frame_width_minus_1;
        header.max_frame_height_minus_1 = syntax.max_frame_height_minus_1;
        header.delta_frame_id_length_minus_2 = syntax.delta_frame_id_length_minus_2;
        header.additional_frame_id_length_minus_1 =
            syntax.additional_frame_id_length_minus_1;
        header.order_hint_bits_minus_1 = syntax.order_hint_bits_minus_1;
        header.seq_force_integer_mv = syntax.seq_force_integer_mv;
        header.seq_force_screen_content_tools = syntax.seq_force_screen_content_tools;
        header.pColorConfig = &*color;
        header.pTimingInfo = &*timing;
        let header = Box::new(header);

        let decoder_model = syntax.decoder_model;
        let mut operating_point: crate::av1_ffi::StdVideoEncodeAV1OperatingPointInfo =
            unsafe { std::mem::zeroed() };
        operating_point.operating_point_idc = syntax.operating_point_idc[0];
        operating_point.seq_level_idx = syntax.seq_level_idx[0];
        operating_point.seq_tier = syntax.seq_tier[0];
        let mut opf = crate::av1_ffi::StdVideoEncodeAV1OperatingPointInfoFlags::default();
        if syntax.decoder_model_present_for_this_op[0] {
            opf.bits |= 1;
        }
        if syntax.low_delay_mode_flag[0] {
            opf.bits |= 2;
        }
        if syntax.initial_display_delay_present_for_this_op[0] {
            opf.bits |= 4;
        }
        operating_point.flags = opf;
        operating_point.decoder_buffer_delay = syntax.decoder_buffer_delay[0];
        operating_point.encoder_buffer_delay = syntax.encoder_buffer_delay[0];
        operating_point.initial_display_delay_minus_1 =
            syntax.initial_display_delay_minus_1[0];

        // A temporal delimiter is not a parameter set, but AV1 low-overhead
        // elementary streams conventionally start with one. It lets FFmpeg's
        // OBU demuxer and other players recognize the first temporal unit
        // without requiring the caller to add it.
        let mut obu = Vec::new();
        append_obu(&mut obu, OBU_TEMPORAL_DELIMITER, &[]);
        obu.extend_from_slice(&write_sequence_header_obu(&syntax));
        Self {
            syntax,
            _color: color,
            _timing: timing,
            header,
            decoder_model: Box::new(decoder_model),
            operating_point: Box::new(operating_point),
            obu,
        }
    }

    pub(crate) fn header(&self) -> &StdVideoAV1SequenceHeader {
        &self.header
    }
}

#[derive(Clone, Debug)]
#[allow(dead_code)]
pub(crate) struct FrameHeaderSyntax {
    pub frame_type: u8,
    pub show_frame: bool,
    pub showable_frame: bool,
    pub error_resilient_mode: bool,
    pub disable_cdf_update: bool,
    pub allow_screen_content_tools: bool,
    pub force_integer_mv: bool,
    pub frame_size_override_flag: bool,
    pub current_frame_id: u32,
    pub order_hint: u8,
    pub primary_ref_frame: u8,
    pub refresh_frame_flags: u8,
    pub disable_frame_end_update_cdf: bool,
    pub frame_width: u32,
    pub frame_height: u32,
    pub render_width: u32,
    pub render_height: u32,
    pub render_and_frame_size_different: bool,
    pub use_superres: bool,
    pub coded_denom: u8,
    pub allow_intrabc: bool,
    pub tile: TileInfoSyntax,
    pub quantization: StdVideoAV1Quantization,
    pub segmentation_enabled: bool,
    pub segmentation: StdVideoAV1Segmentation,
    pub delta_q_present: bool,
    pub delta_q_res: u8,
    pub delta_lf_present: bool,
    pub delta_lf_res: u8,
    pub delta_lf_multi: bool,
    pub loop_filter: StdVideoAV1LoopFilter,
    pub cdef: StdVideoAV1CDEF,
    pub loop_restoration: StdVideoAV1LoopRestoration,
    pub global_motion: StdVideoAV1GlobalMotion,
    pub tx_mode: u8,
    pub reference_select: bool,
    pub skip_mode_present: bool,
    pub allow_warped_motion: bool,
    pub reduced_tx_set: bool,
    pub uses_lr: bool,
    pub uses_chroma_lr: bool,
    pub film_grain: Option<StdVideoAV1FilmGrain>,
}

#[derive(Clone, Debug)]
pub(crate) struct TileInfoSyntax {
    pub uniform: bool,
    pub tile_cols: u8,
    pub tile_rows: u8,
    pub context_update_tile_id: u16,
    pub tile_size_bytes_minus_1: u8,
    pub width_in_sbs_minus_1: [u16; MAX_TILE_COLS],
    pub height_in_sbs_minus_1: [u16; MAX_TILE_ROWS],
    pub mi_col_starts: [u16; MAX_TILE_COLS],
    pub mi_row_starts: [u16; MAX_TILE_ROWS],
}

impl TileInfoSyntax {
    fn empty() -> Self {
        Self {
            uniform: true,
            tile_cols: 1,
            tile_rows: 1,
            context_update_tile_id: 0,
            tile_size_bytes_minus_1: 0,
            width_in_sbs_minus_1: [0; MAX_TILE_COLS],
            height_in_sbs_minus_1: [0; MAX_TILE_ROWS],
            mi_col_starts: [0; MAX_TILE_COLS],
            mi_row_starts: [0; MAX_TILE_ROWS],
        }
    }

    pub(crate) fn std(&self) -> StdVideoAV1TileInfo {
        let mut flags = unsafe { std::mem::zeroed::<StdVideoAV1TileInfoFlags>() };
        flags.set_uniform_tile_spacing_flag(self.uniform as u32);
        StdVideoAV1TileInfo {
            flags,
            TileCols: self.tile_cols,
            TileRows: self.tile_rows,
            context_update_tile_id: self.context_update_tile_id,
            tile_size_bytes_minus_1: self.tile_size_bytes_minus_1,
            reserved1: [0; 7],
            pMiColStarts: self.mi_col_starts.as_ptr(),
            pMiRowStarts: self.mi_row_starts.as_ptr(),
            pWidthInSbsMinus1: self.width_in_sbs_minus_1.as_ptr(),
            pHeightInSbsMinus1: self.height_in_sbs_minus_1.as_ptr(),
        }
    }
}

pub(crate) struct ParsedPicture {
    pub frame: FrameHeaderSyntax,
    pub tile_data: Vec<u8>,
    pub tile_offsets: Vec<u32>,
    pub tile_sizes: Vec<u32>,
}

/// Parse the first complete key frame in an access unit.
pub(crate) fn parse_picture(data: &[u8], seq: &SequenceHeaderSyntax) -> Result<ParsedPicture> {
    let units = obus(data)?;
    ensure!(!units.is_empty(), "empty AV1 packet");
    let mut frame: Option<FrameHeaderSyntax> = None;
    let mut tiles: Vec<u8> = Vec::new();
    let mut offsets = Vec::new();
    let mut sizes = Vec::new();
    let mut seen_sequence = false;
    let mut complete = false;

    for unit in &units {
        match unit.obu_type {
            OBU_SEQUENCE_HEADER => {
                let parsed = parse_sequence_header(unit.payload)?;
                ensure!(
                    sequence_compatible(&parsed, seq),
                    "AV1 sequence header in the packet does not match the configured decoder session"
                );
                seen_sequence = true;
            }
            OBU_TEMPORAL_DELIMITER | OBU_METADATA | OBU_PADDING | OBU_TILE_LIST => {}
            OBU_FRAME => {
                ensure!(
                    frame.is_none(),
                    "AV1 packet contains more than one frame"
                );
                let (h, header_bytes) = parse_frame_header(unit.payload, seq)?;
                parse_tile_group(&unit.payload[header_bytes..], &h, &mut tiles, &mut offsets, &mut sizes)?;
                frame = Some(h);
                complete = true;
            }
            OBU_FRAME_HEADER | OBU_REDUNDANT_FRAME_HEADER => {
                if frame.is_some() {
                    // Redundant headers after a complete frame are irrelevant
                    // for the all-intra path.
                    continue;
                }
                let (h, _) = parse_frame_header(unit.payload, seq)?;
                frame = Some(h);
            }
            OBU_TILE_GROUP => {
                let h = frame
                    .as_ref()
                    .context("AV1 tile group before a frame header")?;
                parse_tile_group(unit.payload, h, &mut tiles, &mut offsets, &mut sizes)?;
                complete = true;
            }
            other => bail!("unsupported AV1 OBU type {other}"),
        }
        if complete {
            break;
        }
    }
    let _ = seen_sequence;
    let frame = frame.context("AV1 packet has no frame header")?;
    ensure!(complete, "AV1 packet has no complete tile group");
    ensure!(
        frame.frame_type == 0,
        "AV1 decoder only accepts key frames (got frame_type {})",
        frame.frame_type
    );
    Ok(ParsedPicture {
        frame,
        tile_data: tiles,
        tile_offsets: offsets,
        tile_sizes: sizes,
    })
}

fn sequence_compatible(a: &SequenceHeaderSyntax, b: &SequenceHeaderSyntax) -> bool {
    a.seq_profile == b.seq_profile
        && a.max_frame_width_minus_1 == b.max_frame_width_minus_1
        && a.max_frame_height_minus_1 == b.max_frame_height_minus_1
        && a.use_128x128_superblock == b.use_128x128_superblock
        && a.enable_order_hint == b.enable_order_hint
        && a.enable_cdef == b.enable_cdef
        && a.enable_restoration == b.enable_restoration
        && a.color == b.color
}

pub(crate) fn parse_frame_header(
    payload: &[u8],
    seq: &SequenceHeaderSyntax,
) -> Result<(FrameHeaderSyntax, usize)> {
    let mut r = BitReader::new(payload);
    let frame = parse_uncompressed_header(&mut r, seq)?;
    r.byte_align()?;
    Ok((frame, r.byte_pos()))
}

fn parse_uncompressed_header(
    r: &mut BitReader<'_>,
    seq: &SequenceHeaderSyntax,
) -> Result<FrameHeaderSyntax> {
    ensure!(
        !seq.reduced_still_picture_header,
        "reduced still picture headers are not supported by the AV1 decoder path"
    );
    ensure!(
        !seq.decoder_model_info_present_flag,
        "AV1 decoder model info is not supported by this vertical slice"
    );
    let show_existing_frame = r.read_bit()? != 0;
    ensure!(
        !show_existing_frame,
        "AV1 show_existing_frame is not supported by this vertical slice"
    );
    let frame_type = r.read_bits(2)? as u8;
    ensure!(
        frame_type == 0,
        "AV1 decoder only accepts key frames (got frame_type {frame_type})"
    );
    let show_frame = r.read_bit()? != 0;
    ensure!(show_frame, "AV1 key frame is not a shown frame");
    let showable_frame = false;
    let error_resilient_mode = true;

    let disable_cdf_update = r.read_bit()? != 0;
    let allow_screen_content_tools = if seq.seq_force_screen_content_tools == 2 {
        r.read_bit()? != 0
    } else {
        seq.seq_force_screen_content_tools != 0
    };
    let force_integer_mv = if allow_screen_content_tools {
        if seq.seq_force_integer_mv == 2 {
            r.read_bit()? != 0
        } else {
            seq.seq_force_integer_mv != 0
        }
    } else {
        false
    };
    let mut current_frame_id = 0u32;
    if seq.frame_id_numbers_present_flag {
        let id_len = seq.additional_frame_id_length_minus_1 as usize
            + seq.delta_frame_id_length_minus_2 as usize
            + 3;
        current_frame_id = r.read_bits(id_len)?;
    }
    let frame_size_override_flag = r.read_bit()? != 0;
    let order_hint = if seq.enable_order_hint {
        r.read_bits(seq.order_hint_bits_minus_1 as usize + 1)? as u8
    } else {
        0
    };
    // frame_is_intra, so primary_ref_frame is inferred NONE.
    let primary_ref_frame = 7u8;
    let refresh_frame_flags = 0xffu8;

    let width_bits = seq.frame_width_bits_minus_1 as usize + 1;
    let height_bits = seq.frame_height_bits_minus_1 as usize + 1;
    let (mut frame_width, frame_height) = if frame_size_override_flag {
        (
            r.read_bits(width_bits)? + 1,
            r.read_bits(height_bits)? + 1,
        )
    } else {
        (
            seq.max_frame_width_minus_1 as u32 + 1,
            seq.max_frame_height_minus_1 as u32 + 1,
        )
    };
    let use_superres = if seq.enable_superres {
        r.read_bit()? != 0
    } else {
        false
    };
    let coded_denom = if use_superres { r.read_bits(3)? as u8 } else { 0 };
    // Superres is disabled in the sequence headers produced by this crate.
    ensure!(!use_superres, "AV1 superres is not supported by this vertical slice");
    let upscaled_width = frame_width;
    frame_width = upscaled_width;
    let render_and_frame_size_different = r.read_bit()? != 0;
    let (render_width, render_height) = if render_and_frame_size_different {
        (r.read_bits(16)? + 1, r.read_bits(16)? + 1)
    } else {
        (frame_width, frame_height)
    };
    let allow_intrabc = if allow_screen_content_tools && upscaled_width == frame_width {
        r.read_bit()? != 0
    } else {
        false
    };
    let disable_frame_end_update_cdf = if disable_cdf_update {
        true
    } else {
        r.read_bit()? != 0
    };

    let tile = parse_tile_info(r, seq, frame_width, frame_height)?;
    let (quantization, delta_q_y_dc) = parse_quantization(r, seq)?;
    let (segmentation, segmentation_enabled) =
        parse_segmentation(r, &quantization, delta_q_y_dc)?;
    let (delta_q_present, delta_q_res) = if quantization.base_q_idx > 0 {
        let present = r.read_bit()? != 0;
        (present, if present { r.read_bits(2)? as u8 } else { 0 })
    } else {
        (false, 0)
    };
    let (delta_lf_present, delta_lf_res, delta_lf_multi) = if delta_q_present {
        if !allow_intrabc {
            let present = r.read_bit()? != 0;
            if present {
                (true, r.read_bits(2)? as u8, r.read_bit()? != 0)
            } else {
                (false, 0, false)
            }
        } else {
            (false, 0, false)
        }
    } else {
        (false, 0, false)
    };

    let coded_lossless = segmentation_is_lossless(&quantization, &segmentation, delta_q_y_dc);
    let all_lossless = coded_lossless && frame_width == upscaled_width;
    let loop_filter = parse_loop_filter(r, seq, coded_lossless, allow_intrabc)?;
    let cdef = parse_cdef(r, seq, coded_lossless, allow_intrabc)?;
    let (loop_restoration, uses_lr, uses_chroma_lr) =
        parse_loop_restoration(r, seq, all_lossless, allow_intrabc)?;
    let tx_mode = if coded_lossless {
        0
    } else {
        r.read_increment(1, 2)? as u8
    };
    let reference_select = false;
    let skip_mode_present = false;
    let allow_warped_motion = false;
    let reduced_tx_set = r.read_bit()? != 0;
    ensure!(
        !seq.film_grain_params_present,
        "AV1 film grain is not supported by this vertical slice"
    );
    let global_motion: StdVideoAV1GlobalMotion = unsafe { std::mem::zeroed() };

    Ok(FrameHeaderSyntax {
        frame_type,
        show_frame,
        showable_frame,
        error_resilient_mode,
        disable_cdf_update,
        allow_screen_content_tools,
        force_integer_mv,
        frame_size_override_flag,
        current_frame_id,
        order_hint,
        primary_ref_frame,
        refresh_frame_flags,
        disable_frame_end_update_cdf,
        frame_width,
        frame_height,
        render_width,
        render_height,
        render_and_frame_size_different,
        use_superres,
        coded_denom,
        allow_intrabc,
        tile,
        quantization,
        segmentation_enabled,
        segmentation,
        delta_q_present,
        delta_q_res,
        delta_lf_present,
        delta_lf_res,
        delta_lf_multi,
        loop_filter,
        cdef,
        loop_restoration,
        global_motion,
        tx_mode,
        reference_select,
        skip_mode_present,
        allow_warped_motion,
        reduced_tx_set,
        uses_lr,
        uses_chroma_lr,
        film_grain: None,
    })
}

fn parse_quantization(
    r: &mut BitReader<'_>,
    seq: &SequenceHeaderSyntax,
) -> Result<(StdVideoAV1Quantization, i8)> {
    let mut q: StdVideoAV1Quantization = unsafe { std::mem::zeroed() };
    q.base_q_idx = r.read_bits(8)? as u8;
    let (delta_y_dc, _) = read_delta_q(r)?;
    q.DeltaQYDc = delta_y_dc;
    if seq.color.num_planes() > 1 {
        let diff_uv_delta = if seq.color.separate_uv_delta_q {
            r.read_bit()? != 0
        } else {
            false
        };
        let (u_dc, _) = read_delta_q(r)?;
        let (u_ac, _) = read_delta_q(r)?;
        q.DeltaQUDc = u_dc;
        q.DeltaQUAc = u_ac;
        if diff_uv_delta {
            let (v_dc, _) = read_delta_q(r)?;
            let (v_ac, _) = read_delta_q(r)?;
            q.DeltaQVDc = v_dc;
            q.DeltaQVAc = v_ac;
        } else {
            q.DeltaQVDc = u_dc;
            q.DeltaQVAc = u_ac;
        }
    }
    let using_qmatrix = r.read_bit()? != 0;
    if using_qmatrix {
        let mut f = unsafe { std::mem::zeroed::<StdVideoAV1QuantizationFlags>() };
        f.set_using_qmatrix(1);
        q.flags = f;
        q.qm_y = r.read_bits(4)? as u8;
        q.qm_u = r.read_bits(4)? as u8;
        if seq.color.separate_uv_delta_q {
            q.qm_v = r.read_bits(4)? as u8;
        } else {
            q.qm_v = q.qm_u;
        }
    }
    Ok((q, delta_y_dc))
}

fn read_delta_q(r: &mut BitReader<'_>) -> Result<(i8, bool)> {
    let coded = r.read_bit()? != 0;
    if coded {
        Ok((r.read_signed(7)? as i8, true))
    } else {
        Ok((0, false))
    }
}

fn parse_segmentation(
    r: &mut BitReader<'_>,
    _q: &StdVideoAV1Quantization,
    _delta_y_dc: i8,
) -> Result<(StdVideoAV1Segmentation, bool)> {
    let mut s: StdVideoAV1Segmentation = unsafe { std::mem::zeroed() };
    let enabled = r.read_bit()? != 0;
    if !enabled {
        return Ok((s, false));
    }
    // primary_ref_frame is PRIMARY_REF_NONE for every key frame.
    let _update_map = true;
    let _temporal_update = false;
    let update_data = true;
    ensure!(update_data, "AV1 segmentation_update_data=0 on a key frame is invalid");
    const BITS: [u8; 8] = [8, 6, 6, 6, 6, 3, 0, 0];
    const SIGN: [bool; 8] = [true, true, true, true, true, false, false, false];
    for i in 0..8 {
        for j in 0..8 {
            let feature_enabled = r.read_bit()? != 0;
            if feature_enabled && BITS[j] > 0 {
                s.FeatureEnabled[i] |= 1 << j;
                s.FeatureData[i][j] = if SIGN[j] {
                    r.read_signed(BITS[j] as usize + 1)? as i16
                } else {
                    r.read_bits(BITS[j] as usize)? as i16
                };
            }
        }
    }
    Ok((s, true))
}

fn segmentation_is_lossless(
    q: &StdVideoAV1Quantization,
    seg: &StdVideoAV1Segmentation,
    delta_y_dc: i8,
) -> bool {
    let mut lossless = delta_y_dc == 0
        && q.DeltaQUDc == 0
        && q.DeltaQUAc == 0
        && q.DeltaQVDc == 0
        && q.DeltaQVAc == 0;
    for i in 0..8 {
        let qindex = if seg.FeatureEnabled[i] & 1 != 0 {
            (q.base_q_idx as i16 + seg.FeatureData[i][0]).clamp(0, 255) as u8
        } else {
            q.base_q_idx
        };
        if qindex != 0 {
            lossless = false;
        }
    }
    lossless
}

fn parse_loop_filter(
    r: &mut BitReader<'_>,
    seq: &SequenceHeaderSyntax,
    coded_lossless: bool,
    allow_intrabc: bool,
) -> Result<StdVideoAV1LoopFilter> {
    let mut lf: StdVideoAV1LoopFilter = unsafe { std::mem::zeroed() };
    const DEFAULT_REF: [i8; 8] = [1, 0, 0, 0, -1, 0, -1, -1];
    if coded_lossless || allow_intrabc {
        lf.loop_filter_ref_deltas = DEFAULT_REF;
        return Ok(lf);
    }
    lf.loop_filter_level[0] = r.read_bits(6)? as u8;
    lf.loop_filter_level[1] = r.read_bits(6)? as u8;
    if seq.color.num_planes() > 1 && (lf.loop_filter_level[0] != 0 || lf.loop_filter_level[1] != 0)
    {
        lf.loop_filter_level[2] = r.read_bits(6)? as u8;
        lf.loop_filter_level[3] = r.read_bits(6)? as u8;
    }
    lf.loop_filter_sharpness = r.read_bits(3)? as u8;
    let mut flags = unsafe { std::mem::zeroed::<StdVideoAV1LoopFilterFlags>() };
    let delta_enabled = r.read_bit()? != 0;
    flags.set_loop_filter_delta_enabled(delta_enabled as u32);
    if delta_enabled {
        let delta_update = r.read_bit()? != 0;
        flags.set_loop_filter_delta_update(delta_update as u32);
        for i in 0..8 {
            let update = if delta_update { r.read_bit()? != 0 } else { false };
            lf.loop_filter_ref_deltas[i] = if update {
                r.read_signed(7)? as i8
            } else {
                DEFAULT_REF[i]
            };
        }
        for i in 0..2 {
            let update = if delta_update { r.read_bit()? != 0 } else { false };
            lf.loop_filter_mode_deltas[i] = if update {
                r.read_signed(7)? as i8
            } else {
                0
            };
        }
    } else {
        lf.loop_filter_ref_deltas = DEFAULT_REF;
    }
    lf.flags = flags;
    Ok(lf)
}

fn parse_cdef(
    r: &mut BitReader<'_>,
    seq: &SequenceHeaderSyntax,
    coded_lossless: bool,
    allow_intrabc: bool,
) -> Result<StdVideoAV1CDEF> {
    let mut c: StdVideoAV1CDEF = unsafe { std::mem::zeroed() };
    if coded_lossless || allow_intrabc || !seq.enable_cdef {
        return Ok(c);
    }
    c.cdef_damping_minus_3 = r.read_bits(2)? as u8;
    c.cdef_bits = r.read_bits(2)? as u8;
    let n = 1usize << c.cdef_bits;
    for i in 0..n {
        c.cdef_y_pri_strength[i] = r.read_bits(4)? as u8;
        c.cdef_y_sec_strength[i] = r.read_bits(2)? as u8;
        if seq.color.num_planes() > 1 {
            c.cdef_uv_pri_strength[i] = r.read_bits(4)? as u8;
            c.cdef_uv_sec_strength[i] = r.read_bits(2)? as u8;
        }
    }
    Ok(c)
}

fn parse_loop_restoration(
    r: &mut BitReader<'_>,
    seq: &SequenceHeaderSyntax,
    all_lossless: bool,
    allow_intrabc: bool,
) -> Result<(StdVideoAV1LoopRestoration, bool, bool)> {
    let mut lr: StdVideoAV1LoopRestoration = unsafe { std::mem::zeroed() };
    if all_lossless || allow_intrabc || !seq.enable_restoration {
        lr.FrameRestorationType = [
            StdVideoAV1FrameRestorationType_STD_VIDEO_AV1_FRAME_RESTORATION_TYPE_NONE,
            StdVideoAV1FrameRestorationType_STD_VIDEO_AV1_FRAME_RESTORATION_TYPE_NONE,
            StdVideoAV1FrameRestorationType_STD_VIDEO_AV1_FRAME_RESTORATION_TYPE_NONE,
        ];
        return Ok((lr, false, false));
    }
    let mut uses_lr = false;
    let mut uses_chroma_lr = false;
    for i in 0..seq.color.num_planes() as usize {
        let raw = r.read_bits(2)? as u8;
        let mapped = match raw {
            0 => StdVideoAV1FrameRestorationType_STD_VIDEO_AV1_FRAME_RESTORATION_TYPE_NONE,
            1 => StdVideoAV1FrameRestorationType_STD_VIDEO_AV1_FRAME_RESTORATION_TYPE_SWITCHABLE,
            2 => StdVideoAV1FrameRestorationType_STD_VIDEO_AV1_FRAME_RESTORATION_TYPE_WIENER,
            3 => StdVideoAV1FrameRestorationType_STD_VIDEO_AV1_FRAME_RESTORATION_TYPE_SGRPROJ,
            _ => unreachable!(),
        };
        lr.FrameRestorationType[i] = mapped;
        if mapped
            != StdVideoAV1FrameRestorationType_STD_VIDEO_AV1_FRAME_RESTORATION_TYPE_NONE
        {
            uses_lr = true;
            if i > 0 {
                uses_chroma_lr = true;
            }
        }
    }
    let min_shift = if seq.use_128x128_superblock { 1 } else { 0 };
    let lr_unit_shift = if uses_lr {
        r.read_increment(min_shift, 2)? as u16
    } else {
        0
    };
    let lr_uv_shift = if uses_lr
        && seq.color.subsampling_x != 0
        && seq.color.subsampling_y != 0
        && uses_chroma_lr
    {
        r.read_bit()? as u16
    } else {
        0
    };
    lr.LoopRestorationSize = [
        1 + lr_unit_shift,
        1 + lr_unit_shift - lr_uv_shift,
        1 + lr_unit_shift - lr_uv_shift,
    ];
    Ok((lr, uses_lr, uses_chroma_lr))
}

fn parse_tile_info(
    r: &mut BitReader<'_>,
    seq: &SequenceHeaderSyntax,
    frame_width: u32,
    frame_height: u32,
) -> Result<TileInfoSyntax> {
    let mi_cols = 2 * ((frame_width as usize + 7) >> 3);
    let mi_rows = 2 * ((frame_height as usize + 7) >> 3);
    let sb_shift = if seq.use_128x128_superblock { 5 } else { 4 };
    let sb_size = sb_shift + 2;
    let sb_cols = if seq.use_128x128_superblock {
        (mi_cols + 31) >> 5
    } else {
        (mi_cols + 15) >> 4
    };
    let sb_rows = if seq.use_128x128_superblock {
        (mi_rows + 31) >> 5
    } else {
        (mi_rows + 15) >> 4
    };
    let max_tile_width_sb = 4096usize >> sb_size;
    let max_tile_area_sb = 4096usize * 2304usize >> (2 * sb_size);
    let min_log2_tile_cols = tile_log2(max_tile_width_sb, sb_cols);
    let max_log2_tile_cols = tile_log2(1, sb_cols.min(MAX_TILE_COLS));
    let max_log2_tile_rows = tile_log2(1, sb_rows.min(MAX_TILE_ROWS));
    let min_log2_tiles = min_log2_tile_cols.max(tile_log2(max_tile_area_sb, sb_rows * sb_cols));

    let uniform = r.read_bit()? != 0;
    let mut tile = TileInfoSyntax::empty();
    tile.uniform = uniform;
    let tile_cols_log2;
    let tile_rows_log2;
    if uniform {
        tile_cols_log2 = r.read_increment(min_log2_tile_cols as u32, max_log2_tile_cols as u32)?
            as usize;
        let tile_width_sb = (sb_cols + (1 << tile_cols_log2) - 1) >> tile_cols_log2;
        let mut off = 0usize;
        let mut j = 0usize;
        while off < sb_cols && j < MAX_TILE_COLS {
            tile.mi_col_starts[j] = (off << sb_shift) as u16;
            off += tile_width_sb;
            j += 1;
        }
        tile.tile_cols = ((sb_cols + tile_width_sb - 1) / tile_width_sb).min(MAX_TILE_COLS) as u8;
        let min_log2_tile_rows = min_log2_tiles.saturating_sub(tile_cols_log2);
        tile_rows_log2 = r.read_increment(min_log2_tile_rows as u32, max_log2_tile_rows as u32)?
            as usize;
        let tile_height_sb = (sb_rows + (1 << tile_rows_log2) - 1) >> tile_rows_log2;
        let mut off = 0usize;
        let mut j = 0usize;
        while off < sb_rows && j < MAX_TILE_ROWS {
            tile.mi_row_starts[j] = (off << sb_shift) as u16;
            off += tile_height_sb;
            j += 1;
        }
        tile.tile_rows = ((sb_rows + tile_height_sb - 1) / tile_height_sb).min(MAX_TILE_ROWS) as u8;
        for i in 0..tile.tile_cols as usize - 1 {
            tile.width_in_sbs_minus_1[i] = (tile_width_sb - 1) as u16;
        }
        tile.width_in_sbs_minus_1[tile.tile_cols as usize - 1] =
            (sb_cols - (tile.tile_cols as usize - 1) * tile_width_sb - 1) as u16;
        for i in 0..tile.tile_rows as usize - 1 {
            tile.height_in_sbs_minus_1[i] = (tile_height_sb - 1) as u16;
        }
        tile.height_in_sbs_minus_1[tile.tile_rows as usize - 1] =
            (sb_rows - (tile.tile_rows as usize - 1) * tile_height_sb - 1) as u16;
    } else {
        let mut start_sb = 0usize;
        let mut i = 0usize;
        let mut widest = 0usize;
        while start_sb < sb_cols && i < MAX_TILE_COLS {
            tile.mi_col_starts[i] = (start_sb << sb_shift) as u16;
            let max_width = (sb_cols - start_sb).min(max_tile_width_sb);
            tile.width_in_sbs_minus_1[i] = r.read_ns(max_width as u32)? as u16;
            let size_sb = tile.width_in_sbs_minus_1[i] as usize + 1;
            widest = widest.max(size_sb);
            start_sb += size_sb;
            i += 1;
        }
        tile.tile_cols = i as u8;
        tile_cols_log2 = tile_log2(1, i);
        let max_tile_height_sb = if min_log2_tiles > 0 {
            ((sb_rows * sb_cols) >> (min_log2_tiles + 1)) / widest.max(1)
        } else {
            (sb_rows * sb_cols) / widest.max(1)
        }
        .max(1);
        let mut start_sb = 0usize;
        let mut i = 0usize;
        while start_sb < sb_rows && i < MAX_TILE_ROWS {
            tile.mi_row_starts[i] = (start_sb << sb_shift) as u16;
            let max_height = (sb_rows - start_sb).min(max_tile_height_sb);
            tile.height_in_sbs_minus_1[i] = r.read_ns(max_height as u32)? as u16;
            start_sb += tile.height_in_sbs_minus_1[i] as usize + 1;
            i += 1;
        }
        tile.tile_rows = i as u8;
        tile_rows_log2 = tile_log2(1, i);
    }
    ensure!(
        tile.tile_cols as usize * tile.tile_rows as usize <= MAX_TILES,
        "AV1 frame has more than {MAX_TILES} tiles"
    );
    if tile_cols_log2 > 0 || tile_rows_log2 > 0 {
        tile.context_update_tile_id =
            r.read_bits(tile_cols_log2 + tile_rows_log2)? as u16;
        tile.tile_size_bytes_minus_1 = r.read_bits(2)? as u8;
    }
    Ok(tile)
}

fn tile_log2(blksize: usize, target: usize) -> usize {
    let mut k = 0usize;
    while (blksize << k) < target {
        k += 1;
    }
    k
}

fn parse_tile_group(
    payload: &[u8],
    frame: &FrameHeaderSyntax,
    tiles: &mut Vec<u8>,
    offsets: &mut Vec<u32>,
    sizes: &mut Vec<u32>,
) -> Result<()> {
    let num_tiles = frame.tile.tile_cols as usize * frame.tile.tile_rows as usize;
    ensure!(num_tiles > 0, "AV1 frame has zero tiles");
    let mut r = BitReader::new(payload);
    let (tg_start, tg_end) = if num_tiles > 1 {
        let present = r.read_bit()? != 0;
        if present {
            let bits = tile_log2(1, frame.tile.tile_cols as usize)
                + tile_log2(1, frame.tile.tile_rows as usize);
            let start = r.read_bits(bits)? as usize;
            let end = r.read_bits(bits)? as usize;
            (start, end)
        } else {
            (0, num_tiles - 1)
        }
    } else {
        (0, 0)
    };
    ensure!(
        tg_start == 0 && tg_end == num_tiles - 1,
        "AV1 tile group does not cover the whole frame (tiles {tg_start}..={tg_end} of {num_tiles})"
    );
    r.byte_align()?;
    let mut pos = r.byte_pos();
    ensure!(pos <= payload.len(), "AV1 tile data offset out of range");
    let tile_size_bytes = if num_tiles > 1 {
        frame.tile.tile_size_bytes_minus_1 as usize + 1
    } else {
        0
    };
    for tile in tg_start..=tg_end {
        let size = if tile < tg_end {
            ensure!(
                tile_size_bytes > 0 && pos + tile_size_bytes <= payload.len(),
                "truncated AV1 tile size field"
            );
            let mut v = 0usize;
            for i in 0..tile_size_bytes {
                v |= (payload[pos] as usize) << (8 * i);
                pos += 1;
            }
            v + 1
        } else {
            payload.len() - pos
        };
        ensure!(
            pos + size <= payload.len(),
            "AV1 tile {tile} extends past the OBU payload"
        );
        let off = u32::try_from(tiles.len()).context("AV1 tile offset overflow")?;
        let len = u32::try_from(size).context("AV1 tile size overflow")?;
        offsets.push(off);
        sizes.push(len);
        tiles.extend_from_slice(&payload[pos..pos + size]);
        pos += size;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_libaom_keyframe_when_ffmpeg_is_available() {
        let dir = std::env::temp_dir().join("vkvideo-av1-parser-test");
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("libaom.av1");
        let status = std::process::Command::new("ffmpeg")
            .args([
                "-hide_banner",
                "-v",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc=size=256x256:rate=30",
                "-frames:v",
                "1",
                "-c:v",
                "libaom-av1",
                "-cpu-used",
                "8",
                "-crf",
                "30",
                "-tile-columns",
                "1",
                "-tile-rows",
                "1",
                "-f",
                "obu",
            ])
            .arg(&path)
            .status();
        match status {
            Ok(s) if s.success() => {}
            Ok(_) => {
                eprintln!("SKIP: ffmpeg could not produce an AV1 OBU stream");
                return;
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                eprintln!("SKIP: ffmpeg not found");
                return;
            }
            Err(e) => panic!("running ffmpeg: {e}"),
        }
        let data = std::fs::read(&path).expect("read AV1 stream");
        let units = obus(&data).expect("scan OBUs");
        let seq_unit = units
            .iter()
            .find(|u| u.obu_type == OBU_SEQUENCE_HEADER)
            .expect("sequence header");
        let seq = parse_sequence_header(seq_unit.payload).expect("parse sequence header");
        let frame_unit = units
            .iter()
            .find(|u| u.obu_type == OBU_FRAME || u.obu_type == OBU_FRAME_HEADER)
            .expect("frame header");
        match frame_unit.obu_type {
            OBU_FRAME => {
                let (frame, _) = parse_frame_header(frame_unit.payload, &seq).expect("frame header");
                assert_eq!(frame.frame_type, 0);
                assert_eq!(frame.frame_width, 256);
                assert_eq!(frame.frame_height, 256);
            }
            OBU_FRAME_HEADER => {
                let (frame, _) = parse_frame_header(frame_unit.payload, &seq).expect("frame header");
                assert_eq!(frame.frame_type, 0);
                assert_eq!(frame.frame_width, 256);
                assert_eq!(frame.frame_height, 256);
            }
            _ => unreachable!(),
        }
        // Also exercise the complete tile-group split on the real stream.
        let picture = parse_picture(&data, &seq).expect("parse libaom access unit");
        assert_eq!(picture.frame.frame_width, 256);
        assert_eq!(picture.frame.frame_height, 256);
        assert!(!picture.tile_data.is_empty());
        assert_eq!(picture.tile_offsets.len(), picture.tile_sizes.len());
        assert!(picture.tile_offsets.len() > 1, "expected libaom multi-tile stream");
        assert_eq!(picture.tile_offsets[0], 0);
    }

    #[test]
    fn sequence_header_is_recognized_by_ffprobe_when_available() {
        let seq = SequenceHeaderSyntax::for_config(256, 256, 30, false, 9);
        let params = Av1SequenceParams::new(seq);
        let dir = std::env::temp_dir().join("vkvideo-av1-seq-test");
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("header.obu");
        std::fs::write(&path, &params.obu).expect("write sequence header");
        let out = std::process::Command::new("ffprobe")
            .args([
                "-v",
                "error",
                "-f",
                "obu",
                "-show_streams",
                "-of",
                "default=noprint_wrappers=1",
            ])
            .arg(&path)
            .output();
        let out = match out {
            Ok(o) => o,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                eprintln!("SKIP: ffprobe not found");
                return;
            }
            Err(e) => panic!("running ffprobe: {e}"),
        };
        let text = String::from_utf8_lossy(&out.stdout);
        assert!(
            out.status.success(),
            "ffprobe rejected the AV1 sequence header: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            text.contains("profile=Main"),
            "ffprobe did not report Main profile:\n{text}"
        );
        assert!(
            text.contains("level=9"),
            "ffprobe did not report level 4.1:\n{text}"
        );
        assert!(
            text.contains("coded_width=256") && text.contains("coded_height=256"),
            "ffprobe did not report 256x256 coded size:\n{text}"
        );
    }

    #[test]
    fn parses_tile_group_into_contiguous_tiles() {
        // One tile, one byte of tile data: the common all-intra shape.
        let mut seq = SequenceHeaderSyntax::for_config(256, 256, 30, false, 9);
        seq.enable_order_hint = false;
        seq.enable_cdef = false;
        seq.enable_restoration = false;
        seq.film_grain_params_present = false;
        let mut w = BitWriter::default();
        w.put_bit(0); // show_existing_frame
        w.put_bits(0, 2); // frame_type KEY
        w.put_bit(1); // show_frame
        w.put_bit(0); // disable_cdf_update
        w.put_bit(0); // frame_size_override_flag
        w.put_bit(0); // render_and_frame_size_different
        w.put_bit(0); // disable_frame_end_update_cdf
        w.put_bit(1); // uniform_tile_spacing_flag
        // 256x256 has one superblock tile column/row: an increment of zero.
        w.put_bit(0); // tile_cols_log2 increment
        w.put_bit(0); // tile_rows_log2 increment
        w.put_bits(100, 8); // base_q_idx
        w.put_bit(0); // delta_q_y_dc
        w.put_bit(0); // delta_q_u_dc
        w.put_bit(0); // delta_q_u_ac
        w.put_bit(0); // using_qmatrix
        w.put_bit(0); // segmentation_enabled
        w.put_bit(0); // delta_q_present
        // coded_lossless is false: loop filter
        w.put_bits(0, 6); // level[0]
        w.put_bits(0, 6); // level[1]
        w.put_bits(0, 3); // sharpness
        w.put_bit(0); // loop_filter_delta_enabled
        // tx_mode increment: 1 -> SELECT
        w.put_bit(1);
        w.put_bit(0); // reduced_tx_set
        // FRAME OBUs use byte_alignment (zero bits), not trailing_bits, before
        // the tile group.
        while w.bit_len % 8 != 0 {
            w.put_bit(0);
        }
        let header = w.into_bytes();
        let mut payload = header.clone();
        payload.extend_from_slice(&[0xaa, 0xbb, 0xcc]);
        let mut frame_obu = Vec::new();
        append_obu(&mut frame_obu, OBU_FRAME, &payload);
        let params = Av1SequenceParams::new(seq.clone());
        let units = obus(&params.obu).unwrap();
        assert_eq!(units[0].obu_type, OBU_TEMPORAL_DELIMITER);
        assert_eq!(units[1].obu_type, OBU_SEQUENCE_HEADER);

        // Exercise the same shape as an encoder stream: parameter sets
        // followed by one frame.
        let mut access_unit = params.obu.clone();
        access_unit.extend_from_slice(&frame_obu);
        let parsed = parse_picture(&access_unit, &seq).expect("parse synthetic frame");
        assert_eq!(parsed.frame.tile.tile_cols, 1);
        assert_eq!(parsed.frame.tile.tile_rows, 1);
        assert_eq!(parsed.tile_data, vec![0xaa, 0xbb, 0xcc]);
        assert_eq!(parsed.tile_offsets, vec![0]);
        assert_eq!(parsed.tile_sizes, vec![3]);
    }
}

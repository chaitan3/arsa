//! Minimal Annex-B NAL unit scanning for H.264 and H.265.
//!
//! Vulkan Video's decode extensions want byte offsets to each slice (segment)
//! inside the compressed packet. NVIDIA's encoder writes Annex-B start codes,
//! so a tiny scanner is enough for this vertical slice; it is not a full
//! bitstream parser.

use anyhow::{bail, Result};

/// A NAL unit inside an Annex-B byte stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NalUnit {
    /// Offset of the first byte of the start-code prefix (or the NAL header
    /// itself when the input has no start code).
    pub start: usize,
    /// Offset of the NAL header byte.
    pub header: usize,
    /// Offset one past the last byte of this NAL unit.
    pub end: usize,
}

impl NalUnit {
    /// `nal_unit_type` from the H.264 NAL header.
    pub fn nal_unit_type(&self, data: &[u8]) -> u8 {
        data[self.header] & 0x1f
    }

    /// `nal_ref_idc` from the H.264 NAL header.
    pub fn nal_ref_idc(&self, data: &[u8]) -> u8 {
        (data[self.header] >> 5) & 0x03
    }

    /// VCL NAL unit types used by a single coded picture (1..=5).
    pub fn is_vcl(&self, data: &[u8]) -> bool {
        matches!(self.nal_unit_type(data), 1..=5)
    }

    /// IDR slice NAL unit.
    pub fn is_idr(&self, data: &[u8]) -> bool {
        self.nal_unit_type(data) == 5
    }

    /// `nal_unit_type` from the two-byte H.265 NAL header.
    ///
    /// H.265 stores the type in the top six bits of the first header byte.
    pub fn h265_nal_unit_type(&self, data: &[u8]) -> u8 {
        data[self.header] >> 1
    }

    /// `nuh_layer_id` from the two-byte H.265 NAL header.
    pub fn h265_layer_id(&self, data: &[u8]) -> u8 {
        ((data[self.header] & 0x01) << 5) | (data[self.header + 1] >> 3)
    }

    /// `nuh_temporal_id_plus1` from the two-byte H.265 NAL header.
    pub fn h265_temporal_id_plus1(&self, data: &[u8]) -> u8 {
        data[self.header + 1] & 0x07
    }

    /// VCL NAL unit types used by a single coded H.265 picture (0..=31).
    pub fn is_h265_vcl(&self, data: &[u8]) -> bool {
        self.h265_nal_unit_type(data) <= 31
    }

    /// H.265 IDR picture, either IDR_W_RADL (19) or IDR_N_LP (20).
    pub fn is_h265_idr(&self, data: &[u8]) -> bool {
        matches!(self.h265_nal_unit_type(data), 19 | 20)
    }

    /// H.265 intra random access picture (BLA/IDR/CRA, types 16..=23).
    pub fn is_h265_irap(&self, data: &[u8]) -> bool {
        matches!(self.h265_nal_unit_type(data), 16..=23)
    }
}

/// Scan an Annex-B stream into NAL units.
///
/// If no start code is present the whole input is treated as one NAL unit.
/// Empty NAL units (for example from consecutive start codes) are skipped.
pub fn nal_units(data: &[u8]) -> Vec<NalUnit> {
    let starts = start_codes(data);
    if starts.is_empty() {
        return if data.is_empty() {
            Vec::new()
        } else {
            vec![NalUnit {
                start: 0,
                header: 0,
                end: data.len(),
            }]
        };
    }

    let mut out = Vec::with_capacity(starts.len());
    for (i, &(start, header)) in starts.iter().enumerate() {
        let end = starts
            .get(i + 1)
            .map(|&(next_start, _)| next_start)
            .unwrap_or(data.len());
        if header < end {
            out.push(NalUnit { start, header, end });
        }
    }
    out
}

/// Offsets of the VCL slice NAL units in `data`.
pub fn vcl_slice_offsets(data: &[u8]) -> Result<Vec<u32>> {
    let units = nal_units(data);
    let mut offsets = Vec::new();
    for unit in units {
        if unit.is_vcl(data) {
            let off = u32::try_from(unit.start)
                .map_err(|_| anyhow::anyhow!("NAL offset does not fit in u32"))?;
            offsets.push(off);
        }
    }
    if offsets.is_empty() {
        bail!("no H.264 VCL slice NAL unit found");
    }
    Ok(offsets)
}

/// Offsets of the VCL slice segment NAL units in an H.265 `data` packet.
///
/// Unlike the H.264 decode extension, NVIDIA's H.265 implementation expects
/// these offsets to point at the two-byte NAL header rather than at the Annex-B
/// start code.
pub fn h265_vcl_slice_offsets(data: &[u8]) -> Result<Vec<u32>> {
    let units = h265_nal_units(data);
    let mut offsets = Vec::new();
    for unit in units {
        if unit.is_h265_vcl(data) {
            let off = u32::try_from(unit.header)
                .map_err(|_| anyhow::anyhow!("NAL offset does not fit in u32"))?;
            offsets.push(off);
        }
    }
    if offsets.is_empty() {
        bail!("no H.265 VCL slice segment NAL unit found");
    }
    Ok(offsets)
}

/// Scan an Annex-B H.265 stream into NAL units.
///
/// The scanner is codec-agnostic; use the `h265_*` methods on [`NalUnit`] to
/// interpret the two-byte H.265 NAL header.
pub fn h265_nal_units(data: &[u8]) -> Vec<NalUnit> {
    nal_units(data)
}

/// Return `(start_code_start, nal_header_start)` for each start code.
fn start_codes(data: &[u8]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    if data.len() < 3 {
        return out;
    }
    let mut i = 0usize;
    while i + 3 <= data.len() {
        if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
            let mut start = i;
            // Include the leading zero of a four-byte start code. Extra
            // leading_zero_8bits are harmless but are not part of the prefix
            // the driver needs, so keep exactly one.
            if start > 0 && data[start - 1] == 0 {
                start -= 1;
            }
            out.push((start, i + 3));
            i += 3;
        } else {
            i += 1;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_three_and_four_byte_start_codes() {
        let data = [
            0, 0, 0, 1, 0x67, 0xAA, // SPS
            0, 0, 1, 0x68, 0xBB, // PPS
            0, 0, 0, 1, 0x65, 0xCC, 0xDD, // IDR
        ];
        let units = nal_units(&data);
        assert_eq!(units.len(), 3);
        assert_eq!(units[0].start, 0);
        assert_eq!(units[0].header, 4);
        assert_eq!(units[0].nal_unit_type(&data), 7);
        assert_eq!(units[1].start, 6);
        assert_eq!(units[1].header, 9);
        assert_eq!(units[1].nal_unit_type(&data), 8);
        assert_eq!(units[2].start, 11);
        assert_eq!(units[2].header, 15);
        assert!(units[2].is_vcl(&data));
        assert!(units[2].is_idr(&data));
        assert_eq!(vcl_slice_offsets(&data).unwrap(), vec![11]);
    }

    #[test]
    fn handles_raw_nal_without_start_code() {
        let data = [0x65, 1, 2, 3];
        let units = nal_units(&data);
        assert_eq!(units.len(), 1);
        assert_eq!(units[0].start, 0);
        assert_eq!(units[0].header, 0);
        assert!(units[0].is_idr(&data));
        assert_eq!(vcl_slice_offsets(&data).unwrap(), vec![0]);
    }

    #[test]
    fn rejects_packets_without_slices() {
        let data = [0, 0, 1, 0x67, 0, 0, 1, 0x68];
        assert!(vcl_slice_offsets(&data).is_err());
    }

    #[test]
    fn ignores_empty_nal_units() {
        let data = [0, 0, 1, 0, 0, 1, 0x65, 0x00];
        let units = nal_units(&data);
        assert_eq!(units.len(), 1);
        assert!(units[0].is_idr(&data));
    }

    #[test]
    fn parses_h265_headers_and_slices() {
        // VPS (32), SPS (33), PPS (34), IDR_W_RADL (19).
        let data = [
            0, 0, 0, 1, 0x40, 0x01, // VPS
            0, 0, 0, 1, 0x42, 0x01, // SPS
            0, 0, 0, 1, 0x44, 0x01, // PPS
            0, 0, 0, 1, 0x26, 0x01, 0xAA, // IDR
        ];
        let units = h265_nal_units(&data);
        assert_eq!(units.len(), 4);
        assert_eq!(units[0].h265_nal_unit_type(&data), 32);
        assert_eq!(units[1].h265_nal_unit_type(&data), 33);
        assert_eq!(units[2].h265_nal_unit_type(&data), 34);
        assert_eq!(units[3].h265_nal_unit_type(&data), 19);
        assert!(units[3].is_h265_vcl(&data));
        assert!(units[3].is_h265_irap(&data));
        assert!(units[3].is_h265_idr(&data));
        assert_eq!(units[3].h265_layer_id(&data), 0);
        assert_eq!(units[3].h265_temporal_id_plus1(&data), 1);
        assert_eq!(h265_vcl_slice_offsets(&data).unwrap(), vec![22]);
    }

    #[test]
    fn h265_idr_n_lp_and_cra_are_irap() {
        let idr = [0, 0, 1, 0x28, 0x01];
        let cra = [0, 0, 1, 0x2A, 0x01];
        let units = h265_nal_units(&idr);
        assert!(units[0].is_h265_idr(&idr));
        assert!(!units[0].is_h265_idr(&cra));
        assert!(units[0].is_h265_irap(&cra));
    }
}

//! Encoded packet type shared by the H.264, H.265, and AV1 front ends.

/// One encoded all-intra frame.
///
/// For H.264 and H.265, `data` is an Annex-B packet containing the VCL slice
/// NAL unit(s), and `parameter_sets()` supplies the SPS/PPS (and VPS) once at
/// stream start. For AV1, `data` is a low-overhead temporal unit containing a
/// temporal delimiter and the driver-written frame OBU, and `parameter_sets()`
/// supplies the matching temporal delimiter plus sequence header.
#[derive(Clone, Debug)]
pub struct EncodedFrame {
    pub data: Vec<u8>,
    pub is_keyframe: bool,
    pub pts: u64,
}

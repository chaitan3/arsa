//! Transport-neutral media backend boundary.
//!
//! The backend owns capture, GPU encode, audio, input, geometry, and session
//! teardown. Native and browser transports are adapters over this interface.

use anyhow::Result;

/// One encoded video access unit ready for a transport.
pub struct EncodedVideo {
    /// Codec id from `rdma-display-codec`.
    pub codec: u8,
    /// Coded bytes (codec-specific framing).
    pub data: Vec<u8>,
    /// Codec parameter sets, if the transport needs them (WebCodecs does).
    pub parameter_sets: Vec<u8>,
    pub keyframe: bool,
    pub timestamp_us: u64,
    pub width: u32,
    pub height: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActiveConsumer {
    Idle,
    Native,
    Browser,
}

/// Backend operations. Implementations may wrap the existing native pipeline
/// during migration instead of requiring a flag-day rewrite.
pub trait MediaBackend: Send {
    fn start(&mut self) -> Result<()>;
    fn stop(&mut self) -> Result<()>;
    fn active_consumer(&self) -> ActiveConsumer;
    fn acquire(&mut self, consumer: ActiveConsumer) -> Result<bool>;
    fn release(&mut self, consumer: ActiveConsumer);
    fn next_video(&mut self, out: &mut Vec<u8>) -> Result<Option<EncodedVideo>>;
    fn input_sender(&self) -> Option<std::sync::mpsc::Sender<rdma_display_proto::InputEvent>>;
}

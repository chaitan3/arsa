pub mod gpu;
pub mod backend;
mod frame_codec;

pub use backend::{ActiveConsumer, EncodedVideo, MediaBackend};
pub use frame_codec::{bgra_to_nv12, FrameCodec, VideoEncoder};

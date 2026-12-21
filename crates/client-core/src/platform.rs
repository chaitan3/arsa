//! Platform adapter contracts.
//!
//! The core owns session policy and wire handling; these traits mark the narrow
//! seams where Linux and Android differ. Adapters may add richer concrete APIs
//! for their own callers, but media/input capabilities are expressed here.

use std::time::Duration;

use anyhow::Result;
use rdma_display_codec::Codec;
use rdma_display_proto::InputEvent;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AudioFormat {
    pub rate: u32,
    pub channels: u16,
}

impl Default for AudioFormat {
    fn default() -> Self {
        Self {
            rate: rdma_display_audio_wire::RATE,
            channels: rdma_display_audio_wire::CHANNELS as u16,
        }
    }
}

/// A platform PCM output device (`PulseAudio` / `AAudio`).
pub trait AudioSink: Send {
    fn start(&mut self, format: AudioFormat) -> Result<()>;
    fn write(&mut self, pcm: &[u8]) -> Result<()>;
    fn latency_us(&self) -> Result<u64> {
        Ok(0)
    }
    fn flush(&mut self) -> Result<()> {
        Ok(())
    }
    fn stop(&mut self) {}
}

#[derive(Clone, Copy, Debug)]
pub struct VideoConfig {
    pub codec: Codec,
    pub width: u32,
    pub height: u32,
    pub chroma: u8,
}

/// Decoder-facing video contract. Linux implements this over Vulkan Video and
/// the Android adapter over MediaCodec; the session core deals only in access
/// units and observed output/release events.
pub trait VideoDecoder {
    fn configure(&mut self, config: &VideoConfig) -> Result<()>;
    fn decode(&mut self, access_unit: &[u8], timestamp_us: u64) -> Result<()>;
    fn flush(&mut self) -> Result<()>;
}

/// Pull-style input source used by platform input threads.
pub trait InputSource {
    fn next_event(&mut self, timeout: Duration) -> Option<InputEvent>;
}

/// A simple channel-backed `InputSource`, useful for adapters whose native
/// event callbacks already translate events into the shared `InputEvent` type.
pub struct ChannelInputSource {
    rx: std::sync::mpsc::Receiver<InputEvent>,
    closed: bool,
}

impl ChannelInputSource {
    pub fn new(rx: std::sync::mpsc::Receiver<InputEvent>) -> Self {
        Self { rx, closed: false }
    }
    pub fn is_closed(&self) -> bool {
        self.closed
    }
}

impl InputSource for ChannelInputSource {
    fn next_event(&mut self, timeout: Duration) -> Option<InputEvent> {
        match self.rx.recv_timeout(timeout) {
            Ok(ev) => Some(ev),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => None,
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                self.closed = true;
                None
            }
        }
    }
}

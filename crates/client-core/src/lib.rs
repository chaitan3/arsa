//! Shared, platform-neutral client core for arsa desktop and Android clients.
//!
//! Protocol, authentication, stream settings, TCP transport and audio/video
//! framing live here. Platform adapters own only the pieces that must talk to
//! the OS: Vulkan/Wayland + PulseAudio on Linux, MediaCodec + AAudio + Android
//! input on Android.

pub mod auth;
pub mod metrics;
pub mod platform;
pub mod settings;
pub mod tcp;
pub mod transport;

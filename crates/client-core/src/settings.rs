//! Moonlight-style stream settings shared by the native and Android clients.
//!
//! Resolution, FPS, target bitrate and frame pacing are serialized in `Hello`
//! and applied per session by the server. The defaults match Moonlight
//! Android's conservative first-run value (720p60, 10 Mbit/s, lowest latency).

use anyhow::{bail, Context, Result};
use rdma_display_codec::Codec;
use rdma_display_proto::{ModeRequest, StreamOptions, CODEC_ANY};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum FramePacing {
    Default,
    Latency,
    Balanced,
    CapFps,
    Smoothness,
}

impl Default for FramePacing {
    fn default() -> Self {
        Self::Default
    }
}

impl FramePacing {
    pub fn protocol_code(self) -> u8 {
        match self {
            Self::Default => StreamOptions::PACING_DEFAULT,
            Self::Latency => StreamOptions::PACING_LATENCY,
            Self::Balanced => StreamOptions::PACING_BALANCED,
            Self::CapFps => StreamOptions::PACING_CAP_FPS,
            Self::Smoothness => StreamOptions::PACING_SMOOTH,
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "default" | "auto" => Some(Self::Default),
            "latency" | "low-latency" => Some(Self::Latency),
            "balanced" => Some(Self::Balanced),
            "cap-fps" | "capfps" => Some(Self::CapFps),
            "smoothness" | "smooth" => Some(Self::Smoothness),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Default => "Server default",
            Self::Latency => "Lowest latency",
            Self::Balanced => "Balanced",
            Self::CapFps => "Cap FPS",
            Self::Smoothness => "Smoothest",
        }
    }
}

/// Moonlight Android's stream-quality controls. `width==0 && height==0` asks
/// the server to keep its current display mode.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct StreamSettings {
    pub width: u32,
    pub height: u32,
    pub refresh_mhz: u32,
    pub fps: u16,
    pub bitrate_kbps: u32,
    pub frame_pacing: FramePacing,
    /// Codec id (`rdma-display-codec`), or `CODEC_ANY`.
    pub codec_pref: u8,
    pub audio: bool,
}

impl Default for StreamSettings {
    fn default() -> Self {
        Self {
            width: 1280,
            height: 720,
            refresh_mhz: 0,
            fps: 60,
            bitrate_kbps: default_bitrate_kbps(1280, 720, 60),
            frame_pacing: FramePacing::Balanced,
            codec_pref: Codec::H264.id(),
            audio: true,
        }
    }
}

impl StreamSettings {
    /// Settings used by the native Linux client unless its CLI overrides them.
    pub fn native_defaults() -> Self {
        Self {
            width: 0,
            height: 0,
            refresh_mhz: 0,
            fps: 0,
            bitrate_kbps: 0,
            frame_pacing: FramePacing::Default,
            codec_pref: CODEC_ANY,
            audio: true,
        }
    }

    pub fn mode_request(&self) -> ModeRequest {
        if self.width == 0 || self.height == 0 {
            ModeRequest::Keep
        } else {
            ModeRequest::Set {
                width: self.width,
                height: self.height,
                refresh_mhz: self.refresh_mhz,
            }
        }
    }

    pub fn to_proto_options(&self) -> StreamOptions {
        StreamOptions {
            fps: self.fps,
            bitrate_kbps: self.bitrate_kbps,
            frame_pacing: self.frame_pacing.protocol_code(),
        }
    }

    pub fn validate(&self) -> Result<()> {
        if (self.width == 0) != (self.height == 0) {
            bail!("resolution needs both width and height (or both zero for Keep)");
        }
        if self.width != 0 && !(320..=7680).contains(&self.width) {
            bail!("width {} outside 320..=7680", self.width);
        }
        if self.height != 0 && !(240..=4320).contains(&self.height) {
            bail!("height {} outside 240..=4320", self.height);
        }
        if self.fps > 240 {
            bail!("fps {} outside 0..=240", self.fps);
        }
        if self.bitrate_kbps > 2_500_000 {
            bail!("bitrate {} kbit/s is too large", self.bitrate_kbps);
        }
        if Codec::from_id(self.codec_pref).is_none() && self.codec_pref != CODEC_ANY {
            bail!("unknown codec id {}", self.codec_pref);
        }
        Ok(())
    }

    pub fn from_json(text: &str) -> Result<Self> {
        let settings: StreamSettings =
            serde_json::from_str(text).context("parse stream settings JSON")?;
        settings.validate()?;
        Ok(settings)
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string(self).unwrap_or_else(|_| "{}".into())
    }
}

/// Moonlight Android/Qt default bitrate table, in kbit/s.
/// Resolution factors are interpolated over 360p..4K; frame rate scales
/// linearly up to 60 FPS and by sqrt above it.
pub fn default_bitrate_kbps(width: u32, height: u32, fps: u16) -> u32 {
    const PIXELS: [u64; 6] = [
        640 * 360,
        854 * 480,
        1280 * 720,
        1920 * 1080,
        2560 * 1440,
        3840 * 2160,
    ];
    const FACTORS: [f64; 6] = [1.0, 2.0, 5.0, 10.0, 20.0, 40.0];
    let pixels = width as u64 * height as u64;
    let resolution_factor = if pixels <= PIXELS[0] {
        FACTORS[0]
    } else if pixels >= PIXELS[5] {
        FACTORS[5]
    } else {
        let mut factor = FACTORS[5];
        for i in 1..PIXELS.len() {
            if pixels <= PIXELS[i] {
                let t = (pixels - PIXELS[i - 1]) as f64
                    / (PIXELS[i] - PIXELS[i - 1]) as f64;
                factor = FACTORS[i - 1] + t * (FACTORS[i] - FACTORS[i - 1]);
                break;
            }
        }
        factor
    };
    let fps_f = if fps == 0 { 60.0 } else { fps as f64 };
    let frame_factor = if fps_f <= 60.0 {
        fps_f / 30.0
    } else {
        (fps_f / 60.0).sqrt() * 60.0 / 30.0
    };
    (resolution_factor * frame_factor * 1000.0).round().max(500.0) as u32
}

/// Common Moonlight resolution presets (width, height, label).
pub const RESOLUTIONS: &[(u32, u32, &str)] = &[
    (0, 0, "Server current"),
    (640, 360, "360p"),
    (854, 480, "480p"),
    (1280, 720, "720p"),
    (1920, 1080, "1080p"),
    (2560, 1440, "1440p"),
    (3840, 2160, "4K"),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn moonlight_default_bitrates() {
        assert_eq!(default_bitrate_kbps(1280, 720, 60), 10_000);
        assert_eq!(default_bitrate_kbps(1920, 1080, 60), 20_000);
        assert_eq!(default_bitrate_kbps(3840, 2160, 60), 80_000);
        assert_eq!(default_bitrate_kbps(1280, 720, 30), 5_000);
    }

    #[test]
    fn settings_json_roundtrip() {
        let s = StreamSettings::default();
        let back = StreamSettings::from_json(&s.to_json()).unwrap();
        assert_eq!(s, back);
    }
}

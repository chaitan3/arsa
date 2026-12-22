//! Per-session stream option resolution.
//!
//! `Hello` carries client requests where zero means "default". This module is
//! the single place that turns server defaults + client requests + codec policy
//! into concrete values for the session loop and encoder.

use std::time::Duration;

use rdma_display_proto::StreamOptions;

use rdma_display_pacing::Pace;

pub(crate) const DEFAULT_LOSSY_MBPS: u16 = 480;

#[derive(Clone, Copy, Debug)]
pub(crate) struct ResolvedStream {
    /// Concrete options passed to the media backend (bitrate has server defaults
    /// already applied; fps/pacing remain the resolved values).
    pub stream: StreamOptions,
    /// PyroWave per-frame budget in Mbit/s (legacy 480 default when unset).
    pub lossy_mbps: u16,
    pub pace: Pace,
    pub cap_period: Option<Duration>,
    pub client_requested_bitrate: bool,
    pub server_defaulted_bitrate: bool,
}

/// Resolve client `Hello` stream options against the server's optional
/// `--bitrate` default. All-zero inputs preserve the pre-option behavior:
/// uncapped/consumer-paced, balanced BDP window, H.264 fixed QP, lossy 480.
pub(crate) fn resolve(client: StreamOptions, server_bitrate_kbps: u32) -> ResolvedStream {
    let eff_bitrate_kbps = if client.bitrate_kbps > 0 {
        client.bitrate_kbps
    } else {
        server_bitrate_kbps
    };
    let client_requested_bitrate = client.bitrate_kbps > 0;
    let server_defaulted_bitrate = !client_requested_bitrate && server_bitrate_kbps > 0;
    let lossy_mbps = if eff_bitrate_kbps > 0 {
        ((eff_bitrate_kbps + 999) / 1000).max(1) as u16
    } else {
        DEFAULT_LOSSY_MBPS
    };
    let mut stream = client;
    stream.bitrate_kbps = eff_bitrate_kbps;
    let pace = match client.frame_pacing {
        StreamOptions::PACING_LATENCY => Pace::Latency,
        StreamOptions::PACING_SMOOTH => Pace::Smooth,
        // Balanced and Cap-FPS both use the measured-BDP window; the latter
        // additionally carries an explicit Hello.stream_fps.
        _ => Pace::Auto,
    };
    let cap_period = if client.fps == 0 {
        None
    } else {
        Some(Duration::from_millis(1000 / client.fps as u64))
    };
    ResolvedStream {
        stream,
        lossy_mbps,
        pace,
        cap_period,
        client_requested_bitrate,
        server_defaulted_bitrate,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_zero_preserves_old_defaults() {
        let r = resolve(StreamOptions::default(), 0);
        assert!(r.stream.fps == 0);
        assert!(r.stream.bitrate_kbps == 0);
        assert!(r.pace == Pace::Auto);
        assert!(r.cap_period.is_none());
        assert_eq!(r.lossy_mbps, 480);
        assert!(!r.client_requested_bitrate);
        assert!(!r.server_defaulted_bitrate);
    }

    #[test]
    fn client_bitrate_overrides_server_default_and_feeds_lossy() {
        let r = resolve(
            StreamOptions {
                fps: 60,
                bitrate_kbps: 20_000,
                frame_pacing: StreamOptions::PACING_LATENCY,
            },
            50_000,
        );
        assert_eq!(r.stream.bitrate_kbps, 20_000);
        assert_eq!(r.lossy_mbps, 20);
        assert!(r.pace == Pace::Latency);
        assert_eq!(r.cap_period, Some(Duration::from_millis(16)));
        assert!(r.client_requested_bitrate);
    }

    #[test]
    fn server_default_fills_in_when_client_has_no_bitrate() {
        let r = resolve(
            StreamOptions {
                frame_pacing: StreamOptions::PACING_SMOOTH,
                ..Default::default()
            },
            50_000,
        );
        assert_eq!(r.stream.bitrate_kbps, 50_000);
        assert_eq!(r.lossy_mbps, 50);
        assert!(r.pace == Pace::Smooth);
        assert!(r.server_defaulted_bitrate);
    }

    #[test]
    fn cap_fps_uses_auto_window_plus_fps_cap() {
        let r = resolve(
            StreamOptions {
                fps: 30,
                frame_pacing: StreamOptions::PACING_CAP_FPS,
                ..Default::default()
            },
            0,
        );
        assert!(r.pace == Pace::Auto);
        assert_eq!(r.cap_period, Some(Duration::from_millis(33)));
    }
}

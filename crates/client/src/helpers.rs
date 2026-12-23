//! Native Linux client helper functions: runtime input/control helpers, CLI
//! utilities, mode parsing, logging, and tests.

use std::net::TcpStream;

use anyhow::{Context, Result};
use rdma_display_proto::Conn;

use crate::{metrics, wayland, DEFAULT_PORT};

pub(crate) fn default_client_name() -> String {
    std::env::var("HOSTNAME")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            std::fs::read_to_string("/proc/sys/kernel/hostname")
                .ok()
                .map(|s| s.trim().to_string())
        })
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "client".to_string())
}

/// Prompt for the pairing PIN on stdin (the server prints it).
pub(crate) fn prompt_pin() -> anyhow::Result<String> {
    eprint!("enter the pairing PIN shown on the server: ");
    let mut line = String::new();
    std::io::stdin().read_line(&mut line)?;
    let pin = line.trim().to_string();
    anyhow::ensure!(!pin.is_empty(), "no PIN entered");
    Ok(pin)
}

/// Input sender thread: owns its own control-port connection (routing tag
/// `TAG_INPUT` + a proof of the session secret) and drains the shared input
/// channel into it. This keeps user input off both the video present loop and
/// the control socket. Reconnects with backoff on transient failures.
pub(crate) fn input_thread(
    addr: std::net::SocketAddr,
    secret: [u8; rdma_display_auth::SECRET_LEN],
    encrypt: bool,
    rx: std::sync::mpsc::Receiver<rdma_display_proto::InputEvent>,
) {
    use std::io::Write as _;
    let mut source =
        rdma_display_client_core::platform::ChannelInputSource::new(rx);
    let mut backoff = std::time::Duration::from_millis(200);
    loop {
        let sock = match TcpStream::connect(addr) {
            Ok(s) => s,
            Err(e) => {
                log::warn!("[input] connect {addr} failed: {e}");
                std::thread::sleep(backoff);
                backoff = (backoff * 2).min(std::time::Duration::from_secs(2));
                continue;
            }
        };
        let _ = sock.set_nodelay(true);
        let mut sref = &sock;
        if (&sock).write_all(&[rdma_display_proto::TAG_INPUT]).is_err()
            || rdma_display_auth::client_conn_proof(
                &mut sref,
                &secret,
                rdma_display_proto::TAG_INPUT,
            )
            .is_err()
        {
            std::thread::sleep(backoff);
            backoff = (backoff * 2).min(std::time::Duration::from_secs(2));
            continue;
        }
        log::info!("[input] connected ({addr})");
        backoff = std::time::Duration::from_millis(200);
        let mut conn = if encrypt {
            let key = rdma_display_auth::derive_stream_key(
                &secret,
                rdma_display_proto::TAG_INPUT,
                true,
            );
            Conn::encrypted(sock, Some(Box::new(rdma_display_auth::Seal::new(&key))), None)
        } else {
            Conn::new(sock)
        };
        loop {
            use rdma_display_client_core::platform::InputSource;
            match source.next_event(std::time::Duration::from_millis(150)) {
                Some(ev) => {
                    if conn.send(&rdma_display_proto::Message::Input(ev)).is_err() {
                        log::warn!("[input] send failed; reconnecting");
                        break;
                    }
                }
                None => {
                    if source.is_closed() {
                        return; // presenter gone: stop the thread
                    }
                }
            }
        }
        std::thread::sleep(backoff);
        backoff = (backoff * 2).min(std::time::Duration::from_secs(2));
    }
}

pub(crate) fn route_control(
    ev: rdma_display_rdma::ControlEvent,
    rumble_tx: Option<&std::sync::mpsc::Sender<rdma_display_proto::gamepad::Rumble>>,
    metrics: Option<&mut metrics::Metrics>,
) -> Option<rdma_display_proto::DisplayMeta> {
    match ev {
        rdma_display_rdma::ControlEvent::Rumble(r) => {
            if let Some(tx) = rumble_tx {
                let _ = tx.send(r);
            }
            None
        }
        // the presenter applies the new meta to the link/window
        rdma_display_rdma::ControlEvent::Meta(m) => Some(m),
        rdma_display_rdma::ControlEvent::ModeReply(r) => {
            log::info!(
                "[client] display mode: {} ({}{})",
                r.mode_label(),
                if r.ok { "ok" } else { "failed" },
                if r.message.is_empty() {
                    String::new()
                } else {
                    format!("; {}", r.message)
                }
            );
            None
        }
        other => {
            if let Some(m) = metrics {
                m.on_control(other);
            }
            None
        }
    }
}

/// Bytes that crossed the wire for the frame currently in `slot`. Prefer the
/// transport's reported length (the RDMA WRITE length / TCP payload length);
/// fall back to the coded length the frame implies for transports/HCAs that
/// report 0 for a write-with-immediate receive.
pub(crate) fn wire_bytes(link: &rdma_display_rdma::ClientLink, slot: usize) -> usize {
    let n = link.last_rx_bytes();
    if n != 0 {
        return n;
    }
    match link.codec {
        rdma_display_codec::Codec::Raw => link.meta.frame_bytes as usize,
        rdma_display_codec::Codec::Lossless => {
            let g = rdma_display_codec::Geometry::new(
                link.meta.width,
                link.meta.height,
                link.meta.stride,
            );
            rdma_display_codec::Header::parse(link.slot_bytes(slot))
                .map(|h| {
                    rdma_display_codec::HEADER_LEN
                        + g.tile_count() * rdma_display_codec::INDEX_WORDS * 4
                        + h.payload_words as usize * 4
                })
                .unwrap_or(0)
        }
        // the lossy bitstream length isn't recoverable from the slot alone
        rdma_display_codec::Codec::Lossy => 0,
        rdma_display_codec::Codec::H264
        | rdma_display_codec::Codec::H265
        | rdma_display_codec::Codec::Av1 => link.last_rx_bytes(),
    }
}

/// Apply a server-pushed display meta change. Only same-size changes are
/// applied (slots are sized at handshake); the wire format is always XR24, so
/// a fourcc/stride change at the same frame size does not affect the upload.
pub(crate) fn apply_meta(link: &mut rdma_display_rdma::ClientLink, meta: &rdma_display_proto::DisplayMeta) {
    log::debug!(
        "[client] display meta gen {} ({}x{} stride {} fourcc {:#010x})",
        meta.gen, meta.width, meta.height, meta.stride, meta.fourcc
    );
    if meta.frame_bytes != link.meta.frame_bytes {
        log::warn!(
            "[client] WARNING: frame size changed mid-session ({} -> {} bytes); reconnect to apply",
            link.meta.frame_bytes, meta.frame_bytes
        );
        return;
    }
    link.meta = meta.clone();
}

pub(crate) fn dump_ppm(path: &str, meta: &rdma_display_proto::DisplayMeta, bytes: &[u8]) -> Result<()> {
    // XRGB8888 -> binary PPM (P6), dropping the alpha/upper byte
    let width = meta.width as usize;
    let height = meta.height as usize;
    // CPU raw/lossless frames carry the wire stride; Vulkan readback is tight.
    let stride = if bytes.len() >= meta.stride as usize * height {
        meta.stride as usize
    } else {
        width * 4
    };
    let mut ppm = format!("P6\n{width} {height}\n255\n").into_bytes();
    for y in 0..height {
        for x in 0..width {
            let o = y * stride + x * 4;
            // XRGB8888 little-endian: bytes are B, G, R, X
            let b = bytes[o];
            let g = bytes[o + 1];
            let r = bytes[o + 2];
            ppm.extend_from_slice(&[r, g, b]);
        }
    }
    std::fs::write(path, &ppm).with_context(|| format!("write {path}"))?;
    log::info!("dumped {path}");
    Ok(())
}

/// Resolve the `--native` / `--set-mode` flags into a pre-handshake display
/// mode request. `--native` reads this client's own output mode (from
/// `wl_output`); a failure just means no change is requested.
pub(crate) fn resolve_mode_request(
    native: bool,
    set_mode: Option<&str>,
    output: &str,
) -> Result<rdma_display_proto::ModeRequest> {
    use rdma_display_proto::ModeRequest;
    if let Some(s) = set_mode {
        let (w, h, r) = parse_mode_spec(s).with_context(|| format!("--set-mode {s:?}"))?;
        return Ok(ModeRequest::Set {
            width: w,
            height: h,
            refresh_mhz: r,
        });
    }
    if native {
        if output == "none" {
            log::info!("[client] --native ignored with --output none (no output to query)");
            return Ok(ModeRequest::Keep);
        }
        match wayland::query_output_mode() {
            Ok((w, h, r)) => {
                log::info!("[client] --native: output mode {w}x{h}@{r} mHz");
                return Ok(ModeRequest::Set {
                    width: w,
                    height: h,
                    refresh_mhz: r,
                });
            }
            Err(e) => {
                log::warn!(
                    "[client] --native: could not read the output mode ({e:#}); \
                     not requesting a change"
                );
                return Ok(ModeRequest::Keep);
            }
        }
    }
    Ok(ModeRequest::Keep)
}

/// Parse `WxH` or `WxH@R` (R in Hz, fractional allowed; a trailing unit like
/// `Hz` is ignored) into `(width, height, refresh_mhz)`.
pub(crate) fn parse_mode_spec(s: &str) -> Result<(u32, u32, u32)> {
    let (wh, r) = match s.split_once('@') {
        Some((a, b)) => (a, Some(b)),
        None => (s, None),
    };
    let (w, h) = wh.split_once('x').context("expected WxH[@R]")?;
    let w: u32 = w.trim().parse().context("width")?;
    let h: u32 = h.trim().parse().context("height")?;
    let refresh_mhz = match r {
        Some(r) => {
            let rf: f64 = r
                .trim()
                .trim_end_matches(|c: char| c.is_ascii_alphabetic())
                .parse()
                .context("refresh")?;
            (rf * 1000.0).round() as u32
        }
        None => 0,
    };
    Ok((w, h, refresh_mhz))
}

/// Initialize the logger. `-v`/`--verbose` enables debug for our crates; the
/// `RUST_LOG` environment variable overrides either default.
pub(crate) fn init_logging(verbose: bool) {
    use std::io::Write as _;
    let default = if verbose {
        "warn,rdma_display=debug,arsa_client=debug"
    } else {
        "warn,rdma_display=info,arsa_client=info"
    };
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or(default))
        .format(|buf, record| {
            writeln!(
                buf,
                "[{}] [{}] {}",
                log_timestamp(),
                record.level(),
                record.args()
            )
        })
        .init();
}

/// UTC wall-clock timestamp with millisecond precision, for correlating server
/// and client logs and measuring startup phases.
fn log_timestamp() -> String {
    let dur = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    let secs = dur.as_secs() as libc::time_t;
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    unsafe {
        libc::gmtime_r(&secs, &mut tm);
    }
    format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}.{:03}Z",
        tm.tm_year + 1900,
        tm.tm_mon + 1,
        tm.tm_mday,
        tm.tm_hour,
        tm.tm_min,
        tm.tm_sec,
        dur.subsec_millis()
    )
}

/// Append the default signaling port when the user gives only a host or IP
/// (`192.168.4.2`, or `-s 192.168.4.2`). An explicit port is left alone,
/// including the bracketed IPv6 form `[::1]:4791`; a bare IPv6 literal is also
/// left alone (it needs brackets to carry a port).
pub(crate) fn with_default_port(s: &str) -> String {
    // Bracketed IPv6 carries a port only after "]:". Otherwise `host:port` has
    // exactly one colon; no colon means append the default, and two or more
    // means a bare IPv6 literal, which we must not rewrite.
    let has_port = if let Some(rest) = s.strip_prefix('[') {
        rest.contains("]:")
    } else {
        s.contains(':')
    };
    if s.is_empty() || has_port {
        s.to_string()
    } else {
        format!("{s}:{DEFAULT_PORT}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn with_default_port_appends_when_missing() {
        assert_eq!(with_default_port("192.168.4.2"), format!("192.168.4.2:{DEFAULT_PORT}"));
        assert_eq!(with_default_port("localhost"), format!("localhost:{DEFAULT_PORT}"));
    }

    #[test]
    fn with_default_port_preserves_explicit_port() {
        assert_eq!(with_default_port("192.168.4.2:5000"), "192.168.4.2:5000");
        assert_eq!(with_default_port("[::1]:4791"), "[::1]:4791");
    }

    #[test]
    fn with_default_port_leaves_bare_ipv6_and_empty_alone() {
        assert_eq!(with_default_port("::1"), "::1");
        assert_eq!(with_default_port(""), "");
    }
}

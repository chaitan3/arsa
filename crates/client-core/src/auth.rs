//! Shared native/Android authentication preamble helper.
//!
//! The platform supplies where `id.key` and `known_servers` live and how to
//! prompt for the pairing PIN; everything else (SPAKE2 pairing, Noise IK,
//! session-secret extraction and persistence) is shared.

use std::net::TcpStream;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use rdma_display_auth::{ClientAuth, Identity, KnownServers};

#[derive(Clone, Debug)]
pub struct AuthPaths {
    pub id_key: PathBuf,
    pub known_servers: PathBuf,
}

impl AuthPaths {
    /// Standard XDG locations used by `arsa-client` on Linux.
    pub fn from_xdg() -> Self {
        Self {
            id_key: rdma_display_auth::paths::id_key(),
            known_servers: rdma_display_auth::paths::known_servers(),
        }
    }

    /// App-private directory used by the Android client.
    pub fn in_dir(dir: &Path) -> Self {
        Self {
            id_key: dir.join("id.key"),
            known_servers: dir.join("known_servers"),
        }
    }
}

pub struct AuthResult {
    pub stream: TcpStream,
    pub secret: [u8; rdma_display_auth::SECRET_LEN],
    pub encrypt: bool,
    pub server_name: String,
    pub server_fingerprint: String,
    pub paired: bool,
}

/// Run the auth preamble on an already-connected control socket.
/// `prompt_pin` is called only when this server is not pinned yet.
pub fn authenticate_tcp(
    stream: TcpStream,
    server_addr_name: &str,
    client_name: &str,
    paths: &AuthPaths,
    prompt_pin: impl FnOnce() -> Result<String>,
) -> Result<AuthResult> {
    if let Some(parent) = paths.id_key.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("create auth dir {}", parent.display()))?;
    }
    let id = Identity::load_or_generate(&paths.id_key).context("load client identity")?;
    let mut known = KnownServers::load(&paths.known_servers)
        .with_context(|| format!("load known servers {}", paths.known_servers.display()))?;
    let (stream, auth): (TcpStream, ClientAuth) =
        rdma_display_auth::client_auth(stream, &id, &known, server_addr_name, client_name, prompt_pin)
            .context("authentication failed")?;

    if let Some(paired) = &auth.paired {
        known.upsert(server_addr_name, &paired.public);
        known
            .save(&paths.known_servers)
            .with_context(|| format!("save {}", paths.known_servers.display()))?;
        log::info!(
            "[auth] paired with {:?} ({})",
            paired.name,
            rdma_display_auth::fingerprint(&paired.public)
        );
    }
    let server_fingerprint = known
        .get(server_addr_name)
        .map(|p| rdma_display_auth::fingerprint(&p.public))
        .unwrap_or_default();
    log::info!(
        "[auth] authenticated as {:?} (server {:?}); stream encryption {}",
        client_name,
        auth.server_name,
        if auth.encrypt { "on" } else { "off" }
    );
    Ok(AuthResult {
        stream,
        secret: auth.secret,
        encrypt: auth.encrypt,
        server_name: auth.server_name,
        server_fingerprint,
        paired: auth.paired.is_some(),
    })
}

//! Mandala controller credential and one-time browser launch grants.
//!
//! arsa generates a long-lived bearer token at
//! `$XDG_DATA_HOME/arsa/controller_token` (mode 0600). Mandala reads that file
//! and calls the loopback-only `/controller/launch` endpoint. Each call yields
//! a short-lived, single-use grant; the browser redeems it at `/play?grant=...`
//! for a stream-scoped cookie, so no raw game descriptor or controller token
//! appears in the browser URL.

use std::collections::HashMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use rdma_display_auth::pair::{constant_time_eq, hash_token, random_token};
use rdma_display_auth::paths;

pub const GRANT_TTL_SECS: u64 = 60;
const GRANT_TTL: Duration = Duration::from_secs(GRANT_TTL_SECS);
pub const LAUNCH_SESSION_TTL_SECS: u64 = 5 * 60;
const LAUNCH_SESSION_TTL: Duration = Duration::from_secs(LAUNCH_SESSION_TTL_SECS);
const MAX_PENDING: usize = 64;
const TOKEN_LEN: usize = 32;

pub struct ControllerAuth {
    token: String,
    path: PathBuf,
}

impl ControllerAuth {
    pub fn load_or_create() -> Result<Self> {
        Self::from_path(paths::controller_token())
    }

    pub fn from_path(path: PathBuf) -> Result<Self> {
        let token = load_or_create_token(&path)?;
        Ok(Self { token, path })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Validate `Authorization: Bearer <token>` using constant-time comparison.
    pub fn authorize_header(&self, header: Option<&str>) -> bool {
        let Some(header) = header else {
            return false;
        };
        let mut parts = header.split_whitespace();
        let Some(scheme) = parts.next() else {
            return false;
        };
        if !scheme.eq_ignore_ascii_case("bearer") {
            return false;
        }
        let Some(token) = parts.next() else {
            return false;
        };
        if parts.next().is_some() {
            return false;
        }
        constant_time_eq(self.token.as_bytes(), token.as_bytes())
    }
}

fn load_or_create_token(path: &Path) -> Result<String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("create controller token dir {}", parent.display()))?;
        let _ = fs::set_permissions(parent, fs::Permissions::from_mode(0o700));
    }
    if path.exists() {
        return read_token(path);
    }

    let token = hex::encode(random_token()?);
    let mut options = OpenOptions::new();
    options.write(true).create_new(true).mode(0o600);
    match options.open(path) {
        Ok(mut file) => {
            file.write_all(token.as_bytes())
                .with_context(|| format!("write controller token {}", path.display()))?;
            file.write_all(b"\n")?;
            file.sync_all()?;
            Ok(token)
        }
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => read_token(path),
        Err(e) => Err(e).with_context(|| format!("create controller token {}", path.display())),
    }
}

fn read_token(path: &Path) -> Result<String> {
    let token = fs::read_to_string(path)
        .with_context(|| format!("read controller token {}", path.display()))?
        .trim()
        .to_owned();
    if token.len() < 32
        || token.len() > 256
        || token.chars().any(|c| c.is_whitespace() || c.is_control())
    {
        bail!(
            "controller token {} is invalid; delete it and restart arsa-server to regenerate",
            path.display()
        );
    }
    let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o600));
    Ok(token)
}

#[derive(Clone)]
pub struct LaunchSession {
    pub source: String,
    pub key: String,
    pub return_url: String,
    created: Instant,
}

struct Grant {
    source: String,
    key: String,
    return_url: String,
    created: Instant,
}

pub struct RedeemedLaunch {
    pub cookie_token: String,
    pub session: LaunchSession,
}

pub struct LaunchStore {
    grants: Mutex<HashMap<String, Grant>>,
    sessions: Mutex<HashMap<[u8; 32], LaunchSession>>,
}

impl LaunchStore {
    pub fn new() -> Self {
        Self {
            grants: Mutex::new(HashMap::new()),
            sessions: Mutex::new(HashMap::new()),
        }
    }

    /// Create a short-lived, single-use browser grant.
    pub fn create_grant(&self, source: &str, key: &str, return_url: &str) -> Result<String> {
        let mut grants = self.grants.lock().unwrap();
        grants.retain(|_, grant| grant.created.elapsed() < GRANT_TTL);
        if grants.len() >= MAX_PENDING {
            bail!("too many pending launch grants");
        }
        let token = hex::encode(random_token()?);
        grants.insert(
            token.clone(),
            Grant {
                source: source.to_owned(),
                key: key.to_owned(),
                return_url: return_url.to_owned(),
                created: Instant::now(),
            },
        );
        Ok(token)
    }

    /// Consume a grant and create a stream-scoped browser session cookie token.
    pub fn redeem_grant(&self, token: &str) -> Result<RedeemedLaunch> {
        let grant = {
            let mut grants = self.grants.lock().unwrap();
            let Some(grant) = grants.remove(token.trim()) else {
                bail!("launch link is invalid or already used");
            };
            if grant.created.elapsed() >= GRANT_TTL {
                bail!("launch link expired");
            }
            grant
        };

        let cookie = random_token()?;
        let hash = hash_token(&cookie);
        let session = LaunchSession {
            source: grant.source,
            key: grant.key,
            return_url: grant.return_url,
            created: Instant::now(),
        };
        let mut sessions = self.sessions.lock().unwrap();
        sessions.retain(|_, session| session.created.elapsed() < LAUNCH_SESSION_TTL);
        if sessions.len() >= MAX_PENDING {
            bail!("too many pending browser launches");
        }
        sessions.insert(hash, session.clone());
        Ok(RedeemedLaunch {
            cookie_token: hex::encode(cookie),
            session,
        })
    }

    /// Look up a live launch session without consuming it (for page loads).
    pub fn peek_session(&self, cookie_token: &str) -> Option<LaunchSession> {
        let hash = session_hash(cookie_token)?;
        let mut sessions = self.sessions.lock().unwrap();
        let expired = sessions
            .get(&hash)
            .is_some_and(|session| session.created.elapsed() >= LAUNCH_SESSION_TTL);
        if expired {
            sessions.remove(&hash);
            return None;
        }
        sessions.get(&hash).cloned()
    }

    /// Consume a launch session on WebSocket connect (one stream per grant).
    pub fn take_session(&self, cookie_token: &str) -> Option<LaunchSession> {
        let hash = session_hash(cookie_token)?;
        let mut sessions = self.sessions.lock().unwrap();
        let session = sessions.remove(&hash)?;
        if session.created.elapsed() >= LAUNCH_SESSION_TTL {
            return None;
        }
        Some(session)
    }
}

fn session_hash(token_hex: &str) -> Option<[u8; 32]> {
    let token = hex::decode(token_hex.trim()).ok()?;
    if token.len() != TOKEN_LEN {
        return None;
    }
    Some(hash_token(&token))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn controller_token_is_created_once_and_verified() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("arsa").join("controller_token");
        let first = ControllerAuth::from_path(path.clone()).unwrap();
        let token = fs::read_to_string(&path).unwrap();
        assert_eq!(token.trim().len(), 64);
        let mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);

        let second = ControllerAuth::from_path(path).unwrap();
        assert!(second.authorize_header(Some(&format!("Bearer {}", token.trim()))));
        assert!(!second.authorize_header(Some("Bearer nope")));
        assert!(!first.authorize_header(None));
    }

    #[test]
    fn launch_grant_and_session_are_single_use() {
        let store = LaunchStore::new();
        let grant = store
            .create_grant("steam", "123", "https://mandala.example/")
            .unwrap();
        let redeemed = store.redeem_grant(&grant).unwrap();
        assert_eq!(redeemed.session.source, "steam");
        assert!(store.redeem_grant(&grant).is_err(), "grant is single-use");

        assert!(store.peek_session(&redeemed.cookie_token).is_some());
        let session = store.take_session(&redeemed.cookie_token).unwrap();
        assert_eq!(session.key, "123");
        assert!(store.take_session(&redeemed.cookie_token).is_none());
        assert!(store.peek_session(&redeemed.cookie_token).is_none());
    }
}

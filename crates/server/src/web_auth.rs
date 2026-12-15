//! Standalone authentication for the browser endpoint.
//!
//! The browser uses a one-time numeric PIN pairing flow (the same PIN
//! generator as the native SPAKE2 pairing), then keeps a random bearer token
//! in an HttpOnly cookie. The server stores only SHA-256(token) in
//! `authorized_browsers`, alongside the native client trust file.
//!
//! A pairing request is short-lived, single-use, and rate-limited by attempts
//! and a small cap on concurrent pending requests. Pairing must happen over
//! HTTPS (or loopback for local testing); TLS protects the PIN from passive
//! observers, so the browser flow intentionally keeps the simpler online-verify
//! protocol instead of duplicating the native SPAKE2 implementation in JS.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use rdma_display_auth::pair::{constant_time_eq, hash_token, random_pin, random_token};
use rdma_display_auth::paths;
use rdma_display_auth::trust::TrustFile;

const PAIR_TTL: Duration = Duration::from_secs(5 * 60);
const MAX_PAIR_ATTEMPTS: u8 = 5;
const MAX_PENDING_PAIRS: usize = 16;
const TOKEN_LEN: usize = 32;

struct PendingPair {
    pin: String,
    name: String,
    created: Instant,
    attempts: u8,
}

pub struct PairStart {
    pub id: String,
    pub pin: String,
    pub name: String,
}

pub struct PairFinish {
    pub name: String,
    pub token: String,
}

pub struct WebAuth {
    browsers: Mutex<TrustFile>,
    browsers_path: PathBuf,
    pending: Mutex<HashMap<String, PendingPair>>,
}

impl WebAuth {
    pub fn load() -> Result<Self> {
        Self::from_path(paths::authorized_browsers())
    }

    pub fn from_path(browsers_path: PathBuf) -> Result<Self> {
        let browsers = TrustFile::load(&browsers_path)
            .with_context(|| format!("load {}", browsers_path.display()))?;
        Ok(Self {
            browsers: Mutex::new(browsers),
            browsers_path,
            pending: Mutex::new(HashMap::new()),
        })
    }

    /// Start a one-time pairing request. The caller prints the returned PIN.
    pub fn start(&self, user_agent: Option<&str>) -> Result<PairStart> {
        let mut pending = self.pending.lock().unwrap();
        pending.retain(|_, pair| pair.created.elapsed() < PAIR_TTL);
        if pending.len() >= MAX_PENDING_PAIRS {
            bail!("too many pending pairing requests");
        }

        let id = hex::encode(&random_token()?[..16]);
        let pin = random_pin(6)?;
        let name = browser_name(user_agent, &id);
        pending.insert(
            id.clone(),
            PendingPair {
                pin: pin.clone(),
                name: name.clone(),
                created: Instant::now(),
                attempts: 0,
            },
        );
        Ok(PairStart { id, pin, name })
    }

    /// Verify an entered PIN and issue a long-lived browser token.
    pub fn finish(&self, pair_id: &str, pin: &str) -> Result<PairFinish> {
        let name = {
            let mut pending = self.pending.lock().unwrap();
            let Some(pair) = pending.get_mut(pair_id) else {
                bail!("unknown or expired pairing request");
            };
            if pair.created.elapsed() >= PAIR_TTL {
                pending.remove(pair_id);
                bail!("pairing request expired");
            }
            if pair.attempts >= MAX_PAIR_ATTEMPTS {
                pending.remove(pair_id);
                bail!("too many PIN attempts");
            }
            pair.attempts += 1;
            if !constant_time_eq(pair.pin.as_bytes(), pin.as_bytes()) {
                bail!("incorrect PIN");
            }
            let name = pair.name.clone();
            pending.remove(pair_id);
            name
        };

        let token = random_token()?;
        let hash = hash_token(&token);
        let mut browsers = self.browsers.lock().unwrap();
        let mut updated = browsers.clone();
        updated.upsert(&name, &hash);
        updated
            .save(&self.browsers_path)
            .with_context(|| format!("save {}", self.browsers_path.display()))?;
        *browsers = updated;
        Ok(PairFinish {
            name,
            token: hex::encode(token),
        })
    }

    /// Check a browser cookie token against the paired-browser trust store.
    pub fn is_authorized(&self, token_hex: &str) -> bool {
        let Ok(token) = hex::decode(token_hex.trim()) else {
            return false;
        };
        if token.len() != TOKEN_LEN {
            return false;
        }
        let hash = hash_token(&token);
        self.browsers.lock().unwrap().contains_key(&hash)
    }
}

fn browser_name(user_agent: Option<&str>, pair_id: &str) -> String {
    let ua = user_agent.unwrap_or("").to_ascii_lowercase();
    let family = if ua.contains("firefox") {
        "firefox"
    } else if ua.contains("chrome") || ua.contains("chromium") {
        "chrome"
    } else if ua.contains("safari") {
        "safari"
    } else {
        "browser"
    };
    format!("web-{family}-{}", &pair_id[..8.min(pair_id.len())])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pairing_issues_a_reusable_browser_token() {
        let dir = tempfile::tempdir().unwrap();
        let auth = WebAuth::from_path(dir.path().join("authorized_browsers")).unwrap();
        let start = auth
            .start(Some("Mozilla/5.0 Chrome/123.0"))
            .unwrap();
        assert_eq!(start.pin.len(), 6);
        assert!(start.name.starts_with("web-chrome-"));

        assert!(auth.finish(&start.id, "000000").is_err());
        let finish = auth.finish(&start.id, &start.pin).unwrap();
        assert!(auth.is_authorized(&finish.token));
        assert!(!auth.is_authorized("00"));
        assert!(!auth.is_authorized("not-hex"));
        assert!(auth.finish(&start.id, &start.pin).is_err(), "pairing is single-use");

        let stored = std::fs::read_to_string(dir.path().join("authorized_browsers")).unwrap();
        assert!(!stored.contains(&finish.token), "raw browser token must not be stored");
    }

    #[test]
    fn pairing_attempts_are_bounded() {
        let dir = tempfile::tempdir().unwrap();
        let auth = WebAuth::from_path(dir.path().join("authorized_browsers")).unwrap();
        let start = auth.start(None).unwrap();
        for _ in 0..MAX_PAIR_ATTEMPTS {
            assert!(auth.finish(&start.id, "999999").is_err());
        }
        assert!(auth.finish(&start.id, &start.pin).is_err());
    }
}

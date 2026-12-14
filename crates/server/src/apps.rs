//! Minimal support for Sunshine's `apps.json`.
//!
//! Sunshine's file is an object with an `apps` array. We use only the fields
//! needed to launch an app:
//!
//! ```json
//! {
//!   "apps": [
//!     {
//!       "name": "Lutris",
//!       "cmd": "gamescope -f -- lutris",
//!       "working-dir": "/home/user"
//!     }
//!   ]
//! }
//! ```
//!
//! Everything else (`prep-cmd`, `detached`, `image-path`, `output`, ...) is
//! ignored, exactly as requested. `cmd` is a Sunshine command line, so it is
//! split with shell quoting rules rather than passed to a shell. An optional
//! `id` field is accepted as an alias for the name; matching is
//! case-insensitive. `command`/`arguments`/`cwd` are accepted as aliases to be
//! tolerant of hand-written files, but the canonical Sunshine names are
//! `cmd`/`working-dir`.
//!
//! The launched process owns a fresh process group. Its lifetime is the
//! session lifetime: when the client disconnects the group gets SIGTERM, then
//! SIGKILL after the grace period.

use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};

#[derive(Debug, Clone)]
pub struct AppEntry {
    /// Display name from `name` (or `id` when no name is present).
    pub name: String,
    /// Optional Sunshine-style alias. Matching checks both fields.
    pub id: Option<String>,
    /// Executable + arguments; empty means "Desktop" (stream without launching).
    pub argv: Vec<String>,
    pub cwd: Option<PathBuf>,
}

impl AppEntry {
    pub fn matches(&self, requested: &str) -> bool {
        self.name.eq_ignore_ascii_case(requested)
            || self
                .id
                .as_deref()
                .is_some_and(|id| id.eq_ignore_ascii_case(requested))
    }

    /// Build a launch entry for a Mandala game descriptor (`source` + `key`).
    ///
    /// The wrapper keeps the launched process alive for the actual game:
    /// Steam is tracked through its `SteamLaunch AppId=<appid>` reaper process,
    /// and Lutris uses `--output-script` when available so the game runs in the
    /// foreground without the Lutris client.
    pub fn for_game(source: &str, key: &str) -> Result<Self> {
        let (name, script) = match source {
            "lutris" => {
                if key.is_empty()
                    || key.starts_with('-')
                    || !key
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
                {
                    bail!("invalid Lutris game key {key:?}");
                }
                (format!("lutris:{key}"), LUTRIS_WRAPPER)
            }
            "steam" => {
                if key.is_empty() || !key.chars().all(|c| c.is_ascii_digit()) {
                    bail!("invalid Steam appid {key:?}");
                }
                (format!("steam:{key}"), STEAM_WRAPPER)
            }
            other => bail!("unsupported game source {other:?}"),
        };
        Ok(Self {
            name: name.clone(),
            id: Some(name),
            argv: vec![
                "bash".to_string(),
                "-c".to_string(),
                script.to_string(),
                "arsa-launch".to_string(),
                key.to_string(),
            ],
            cwd: None,
        })
    }

    /// Resolve an app-catalog name or a typed source+key game request.
    /// Returns `None` for the desktop stream.
    pub fn resolve(
        catalog: Option<&AppCatalog>,
        app: Option<&str>,
        source: Option<&str>,
        key: Option<&str>,
    ) -> Result<Option<Self>> {
        if app.is_some() && (source.is_some() || key.is_some()) {
            bail!("specify either app or source+key");
        }
        if let Some(name) = app {
            let catalog = catalog.context("server has no --apps configured")?;
            let entry = catalog
                .find(name)
                .with_context(|| format!("unknown app {name:?}"))?;
            return Ok(Some(entry.clone()));
        }
        if source.is_some() || key.is_some() {
            let (Some(source), Some(key)) = (source, key) else {
                bail!("source and key must be provided together");
            };
            return Ok(Some(Self::for_game(source, key)?));
        }
        Ok(None)
    }
}

const STEAM_WRAPPER: &str = r#"set -u
appid=$1
steam -silent -applaunch "$appid" >/dev/null 2>&1 || exit 1
pattern="SteamLaunch AppId=$appid([^0-9]|$)"
seen=0
for ((i=0; i<600; i++)); do
    if pgrep -f "$pattern" >/dev/null 2>&1; then seen=1; break; fi
    sleep 0.1
done
if [ "$seen" -ne 1 ]; then
    echo "arsa: Steam app $appid did not start" >&2
    exit 1
fi
while pgrep -f "$pattern" >/dev/null 2>&1; do
    sleep 0.5
done
"#;

const LUTRIS_WRAPPER: &str = r#"set -u
slug=$1
tmp=$(mktemp -d)
script="$tmp/run.sh"
if lutris -b "$script" "$slug" >/dev/null 2>&1 && [ -s "$script" ]; then
    bash "$script"
    status=$?
    rm -rf "$tmp"
    exit $status
fi
rm -rf "$tmp"
exec lutris "lutris:rungame/$slug"
"#;

#[derive(Debug, Clone)]
pub struct AppCatalog {
    apps: Vec<AppEntry>,
}

impl AppCatalog {
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("read apps.json {}", path.display()))?;
        Self::parse(&text).with_context(|| format!("parse apps.json {}", path.display()))
    }

    pub fn parse(text: &str) -> Result<Self> {
        let root: serde_json::Value = serde_json::from_str(text).context("invalid JSON")?;
        let list = match &root {
            serde_json::Value::Array(apps) => apps,
            serde_json::Value::Object(obj) => obj
                .get("apps")
                .and_then(serde_json::Value::as_array)
                .context("apps.json must contain an `apps` array")?,
            _ => bail!("apps.json must be an object with an `apps` array"),
        };

        let mut apps = Vec::with_capacity(list.len());
        for (index, value) in list.iter().enumerate() {
            let obj = value
                .as_object()
                .with_context(|| format!("apps[{index}] is not an object"))?;
            let id = string(obj.get("id"));
            let name = string(obj.get("name"))
                .or_else(|| id.clone())
                .filter(|s| !s.is_empty())
                .with_context(|| format!("apps[{index}] has no `name`"))?;

            let mut argv = Vec::new();
            match obj.get("cmd").or_else(|| obj.get("command")) {
                Some(serde_json::Value::String(cmd)) => {
                    let parsed = shlex::split(cmd).with_context(|| {
                        format!("apps[{index}] ({name:?}) has an unparseable `cmd`")
                    })?;
                    argv.extend(parsed);
                }
                Some(serde_json::Value::Array(parts)) => {
                    for part in parts {
                        argv.push(
                            part.as_str()
                                .with_context(|| {
                                    format!("apps[{index}] ({name:?}) has a non-string `cmd` part")
                                })?
                                .to_string(),
                        );
                    }
                }
                Some(_) => bail!("apps[{index}] ({name:?}) `cmd` must be a string or array"),
                None => {}
            }
            if let Some(serde_json::Value::Array(args)) =
                obj.get("arguments").or_else(|| obj.get("args"))
            {
                for arg in args {
                    argv.push(
                        arg.as_str()
                            .with_context(|| {
                                format!("apps[{index}] ({name:?}) has a non-string argument")
                            })?
                            .to_string(),
                    );
                }
            }

            let cwd = string(obj.get("working-dir"))
                .or_else(|| string(obj.get("cwd")))
                .map(expand_tilde)
                .filter(|s| !s.is_empty())
                .map(PathBuf::from);

            apps.push(AppEntry {
                name,
                id,
                argv,
                cwd,
            });
        }
        Ok(Self { apps })
    }

    pub fn names(&self) -> Vec<String> {
        self.apps.iter().map(|a| a.name.clone()).collect()
    }

    pub fn find(&self, requested: &str) -> Option<&AppEntry> {
        self.apps.iter().find(|a| a.matches(requested))
    }
}

fn string(value: Option<&serde_json::Value>) -> Option<String> {
    value.and_then(serde_json::Value::as_str).map(str::to_owned)
}

fn expand_tilde(value: String) -> String {
    if value == "~" {
        return std::env::var("HOME").unwrap_or(value);
    }
    if let Some(rest) = value.strip_prefix("~/") {
        if let Ok(home) = std::env::var("HOME") {
            return format!("{home}/{rest}");
        }
    }
    value
}

/// A launched app plus its process group. Dropping it terminates the group.
pub struct AppProcess {
    name: String,
    child: Option<Child>,
    kill_grace: Duration,
}

impl AppProcess {
    /// Launch an app. Returns `None` for a Sunshine "Desktop" entry (empty
    /// command): the session just streams the current display.
    pub fn spawn(app: &AppEntry, kill_grace: Duration) -> Result<Option<Self>> {
        if app.argv.is_empty() {
            log::info!("[app] {}: no command; streaming the desktop", app.name);
            return Ok(None);
        }
        use std::os::unix::process::CommandExt;

        let mut cmd = Command::new(&app.argv[0]);
        cmd.args(&app.argv[1..]);
        if let Some(cwd) = &app.cwd {
            cmd.current_dir(cwd);
        }
        // stdout/stderr stay attached to the server so app logs are visible.
        cmd.process_group(0);
        let child = cmd
            .spawn()
            .with_context(|| format!("launch app {:?}: {}", app.name, app.argv[0]))?;
        log::info!(
            "[app] launched {:?} pid {} in {}",
            app.name,
            child.id(),
            app.cwd
                .as_deref()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| ".".to_string())
        );
        Ok(Some(Self {
            name: app.name.clone(),
            child: Some(child),
            kill_grace,
        }))
    }

    /// Non-blocking child poll. Reaps the child when it has exited and returns
    /// its exit code (1 for a signal, matching the shell convention).
    pub fn poll(&mut self) -> Option<i32> {
        let child = self.child.as_mut()?;
        match child.try_wait() {
            Ok(Some(status)) => {
                self.child = None;
                let code = status.code().unwrap_or(1);
                log::info!("[app] {:?} exited with {status}", self.name);
                Some(code)
            }
            Ok(None) => None,
            Err(e) => {
                log::warn!("[app] {:?} wait failed: {e}", self.name);
                self.child = None;
                Some(1)
            }
        }
    }

    /// Terminate the process group without blocking the capture loop. SIGTERM
    /// first; a detached waiter sends SIGKILL after the grace period.
    pub fn terminate(&mut self) {
        let Some(child) = self.child.take() else {
            return;
        };
        terminate_group(child, self.kill_grace);
    }
}

impl Drop for AppProcess {
    fn drop(&mut self) {
        self.terminate();
    }
}

fn terminate_group(mut child: Child, grace: Duration) {
    let pid = child.id() as i32;
    unsafe {
        libc::kill(-pid, libc::SIGTERM);
    }
    std::thread::Builder::new()
        .name("app-reaper".into())
        .spawn(move || {
            let deadline = Instant::now() + grace;
            loop {
                match child.try_wait() {
                    Ok(Some(_)) => return,
                    Ok(None) if Instant::now() < deadline => {
                        std::thread::sleep(Duration::from_millis(50));
                    }
                    Ok(None) => {
                        unsafe {
                            libc::kill(-pid, libc::SIGKILL);
                        }
                        let _ = child.wait();
                        return;
                    }
                    Err(_) => return,
                }
            }
        })
        .ok();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_sunshine_shape_and_ignores_unsupported_fields() {
        let catalog = AppCatalog::parse(
            r#"{
              "env": {"PATH": "/usr/bin"},
              "apps": [
                {
                  "name": "Steam Big Picture",
                  "cmd": "steam steam://open/bigpicture",
                  "working-dir": "/tmp",
                  "prep-cmd": [{"do": "true", "undo": "true"}],
                  "detached": ["sleep 1"],
                  "image-path": "steam.png"
                }
              ]
            }"#,
        )
        .unwrap();
        assert_eq!(catalog.names(), vec!["Steam Big Picture"]);
        let app = catalog.find("steam big picture").unwrap();
        assert_eq!(app.argv, vec!["steam", "steam://open/bigpicture"]);
        assert_eq!(app.cwd.as_deref(), Some(Path::new("/tmp")));
    }

    #[test]
    fn accepts_command_arguments_and_cwd_aliases() {
        let catalog = AppCatalog::parse(
            r#"{"apps":[{"id":"lutris","command":"lutris","arguments":["--foo","bar baz"],"cwd":"/"}]}"#,
        )
        .unwrap();
        let app = catalog.find("LUTRIS").unwrap();
        assert_eq!(app.name, "lutris");
        assert_eq!(app.argv, vec!["lutris", "--foo", "bar baz"]);
        assert_eq!(app.cwd.as_deref(), Some(Path::new("/")));
    }

    #[test]
    fn desktop_entry_has_empty_argv() {
        let catalog = AppCatalog::parse(r#"{"apps":[{"name":"Desktop"}]}"#).unwrap();
        assert!(catalog.find("desktop").unwrap().argv.is_empty());
    }

    #[test]
    fn game_descriptors_build_wrappers_and_validate_keys() {
        let lutris = AppEntry::for_game("lutris", "halo-infinite").unwrap();
        assert_eq!(lutris.name, "lutris:halo-infinite");
        assert_eq!(lutris.argv[0], "bash");
        assert_eq!(lutris.argv[4], "halo-infinite");
        assert!(lutris.argv[2].contains("rungame"));

        let steam = AppEntry::for_game("steam", "1240440").unwrap();
        assert_eq!(steam.name, "steam:1240440");
        assert_eq!(steam.argv[4], "1240440");
        assert!(steam.argv[2].contains("SteamLaunch AppId"));

        assert!(AppEntry::for_game("lutris", "../bad").is_err());
        assert!(AppEntry::for_game("lutris", "-bad").is_err());
        assert!(AppEntry::for_game("steam", "not-an-appid").is_err());
        assert!(AppEntry::for_game("emulator", "ps2").is_err());
    }

    #[test]
    fn resolves_catalog_apps_or_typed_games() {
        let catalog =
            AppCatalog::parse(r#"{"apps":[{"name":"Desktop"}]}"#).unwrap();
        assert!(AppEntry::resolve(Some(&catalog), Some("desktop"), None, None)
            .unwrap()
            .is_some());
        assert!(
            AppEntry::resolve(Some(&catalog), Some("desktop"), Some("steam"), Some("1"))
                .is_err()
        );
        assert!(AppEntry::resolve(None, None, Some("steam"), Some("242550"))
            .unwrap()
            .is_some());
        assert!(AppEntry::resolve(None, None, Some("lutris"), None).is_err());
    }
}

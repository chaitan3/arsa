//! Exclusive owner for one running video session.

use anyhow::{bail, Result};

use crate::backend::{ActiveConsumer, EncodedVideo};
use crate::session::VideoSession;

pub struct SessionManager {
    active: ActiveConsumer,
    session: Option<VideoSession>,
}

impl SessionManager {
    pub fn new() -> Self {
        Self { active: ActiveConsumer::Idle, session: None }
    }

    pub fn active(&self) -> ActiveConsumer { self.active }

    pub fn install(&mut self, consumer: ActiveConsumer, session: VideoSession) -> Result<()> {
        if self.active != ActiveConsumer::Idle {
            bail!("media session is already owned by {:?}", self.active);
        }
        if consumer == ActiveConsumer::Idle {
            bail!("cannot install an idle consumer");
        }
        self.active = consumer;
        self.session = Some(session);
        Ok(())
    }

    pub fn release(&mut self, consumer: ActiveConsumer) {
        if self.active == consumer {
            self.session = None;
            self.active = ActiveConsumer::Idle;
        }
    }

    pub fn next(&mut self, out: &mut [u8]) -> Result<Option<EncodedVideo>> {
        match self.session.as_mut() {
            Some(session) => session.next(out),
            None => Ok(None),
        }
    }

    pub fn is_active(&self) -> bool { self.active != ActiveConsumer::Idle }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exclusively_installs_and_releases() {
        let mut m = SessionManager::new();
        assert_eq!(m.active(), ActiveConsumer::Idle);
        // Cannot construct a VideoSession without capture/GPU here; exercise
        // the state machine through the public boundary only.
        assert!(!m.is_active());
        m.release(ActiveConsumer::Native);
        assert_eq!(m.active(), ActiveConsumer::Idle);
    }
}

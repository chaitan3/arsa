//! Server-side resource factory for the transport-neutral media backend.
//!
//! The backend lives in `rdma-display-pipeline`; this is the only place that
//! knows how CLI source/input options become concrete capture objects.

use anyhow::Result;
use rdma_display_capture::{CaptureSource, CaptureSync, InputSink, QemuDbusInput, UinputSink};
use rdma_display_pipeline::{MediaConfig, MediaResources, ResourceFactory};

use crate::{build_source, start_audio};

pub struct ServerMediaFactory {
    pub source_name: String,
    pub input_name: String,
    pub dbus_socket: Option<String>,
    pub console: u32,
    pub drm_card: Option<String>,
    pub capture_sync: CaptureSync,
    pub audio: bool,
    pub audio_device: Option<String>,
}

impl ServerMediaFactory {
    pub fn into_factory(self) -> ResourceFactory {
        Box::new(move |config: &MediaConfig| self.build(config))
    }

    fn build(&self, config: &MediaConfig) -> Result<MediaResources> {
        let source: Box<dyn CaptureSource> = build_source(
            &self.source_name,
            &self.dbus_socket,
            self.console,
            &self.drm_card,
            &config.connector,
            self.capture_sync,
        )?;
        let input: Box<dyn InputSink> = match self.input_name.as_str() {
            "qemu" => Box::new(QemuDbusInput::new(self.dbus_socket.clone(), self.console)),
            "uinput" => Box::new(UinputSink),
            other => anyhow::bail!("input sink {other:?} not implemented (qemu|uinput)"),
        };
        let audio = start_audio(self.audio, self.audio_device.as_deref());
        Ok(MediaResources {
            source,
            input: Some(input),
            audio,
        })
    }
}

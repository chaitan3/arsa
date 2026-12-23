//! Android AAudio playback adapter for the shared core's PCM stream.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use ndk::audio::{
    AudioDirection, AudioFormat as NdkAudioFormat, AudioPerformanceMode, AudioSharingMode,
    AudioStream, AudioStreamBuilder,
};
use rdma_display_client_core::platform::{AudioFormat, AudioSink};
use rdma_display_client_core::tcp::{AudioReceiver, PauseState};

pub(crate) struct AaudioSink {
    stream: Option<AudioStream>,
    muted: Arc<AtomicBool>,
    silence: Vec<u8>,
}

// `AudioStream` is only moved to (and used by) the dedicated audio thread; the
// NDK wrapper does not mark its raw pointer Send itself.
unsafe impl Send for AaudioSink {}

impl AaudioSink {
    pub(crate) fn new(muted: Arc<AtomicBool>) -> Self {
        Self {
            stream: None,
            muted,
            silence: Vec::new(),
        }
    }
}

impl AudioSink for AaudioSink {
    fn start(&mut self, format: AudioFormat) -> Result<()> {
        let stream = AudioStreamBuilder::new()
            .context("AAudio_createStreamBuilder")?
            .direction(AudioDirection::Output)
            .sharing_mode(AudioSharingMode::Shared)
            .performance_mode(AudioPerformanceMode::LowLatency)
            .format(NdkAudioFormat::PCM_Float)
            .sample_rate(format.rate as i32)
            .channel_count(format.channels as i32)
            .buffer_capacity_in_frames(((format.rate / 100) as i32 * 2).max(480))
            .open_stream()
            .context("AAudio open output stream")?;
        stream.request_start().context("AAudio start")?;
        log::info!(
            "[audio] AAudio started: {} Hz, {} ch, {} frames capacity",
            stream.sample_rate(),
            stream.channel_count(),
            stream.buffer_capacity_in_frames()
        );
        self.stream = Some(stream);
        Ok(())
    }

    fn write(&mut self, pcm: &[u8]) -> Result<()> {
        let Some(stream) = self.stream.as_ref() else {
            return Ok(());
        };
        let data = if self.muted.load(Ordering::Relaxed) {
            self.silence.clear();
            self.silence.resize(pcm.len(), 0);
            self.silence.as_slice()
        } else {
            pcm
        };
        write_all(stream, data)
    }

    fn stop(&mut self) {
        if let Some(stream) = self.stream.take() {
            let _ = stream.request_stop();
        }
    }
}

pub fn audio_loop(
    receiver: AudioReceiver,
    stop: Arc<AtomicBool>,
    muted: Arc<AtomicBool>,
    pause: Arc<PauseState>,
) {
    if let Err(e) = audio_inner(receiver, stop, muted, pause) {
        log::error!("audio loop ended: {e:#}");
    }
}

fn audio_inner(
    receiver: AudioReceiver,
    stop: Arc<AtomicBool>,
    muted: Arc<AtomicBool>,
    pause: Arc<PauseState>,
) -> Result<()> {
    let mut sink = AaudioSink::new(muted);
    let mut started = false;
    let silence = vec![0u8; 480 * 8]; // 10 ms stereo f32
    loop {
        if stop.load(Ordering::SeqCst) {
            break;
        }
        if pause.is_paused() {
            if started {
                sink.stop();
                started = false;
            }
            while receiver.recv_timeout(Duration::ZERO).is_some() {}
            if !pause.wait_unpaused(&stop) {
                break;
            }
            while receiver.recv_timeout(Duration::ZERO).is_some() {}
            continue;
        }
        if !started {
            sink.start(AudioFormat::default())?;
            started = true;
        }
        let Some(chunk) = receiver.recv_timeout(Duration::from_millis(100)) else {
            if receiver.recv_timeout(Duration::ZERO).is_none() {
                let _ = sink.write(&silence);
            }
            continue;
        };
        if stop.load(Ordering::SeqCst) {
            break;
        }
        if pause.is_paused() {
            continue;
        }
        sink.write(&chunk.pcm)?;
    }
    sink.stop();
    Ok(())
}

fn write_all(stream: &AudioStream, pcm: &[u8]) -> Result<()> {
    if pcm.len() % 8 != 0 {
        return Ok(());
    }
    let mut frames_left = pcm.len() / 8;
    let mut offset = 0usize;
    while frames_left > 0 {
        let ptr = unsafe { pcm.as_ptr().add(offset) } as *const c_void;
        let n = match unsafe { stream.write(ptr, frames_left as i32, 20_000_000) } {
            Ok(n) => n as usize,
            // ndk 0.9.0 treats the positive `AAudioStream_write` return value
            // (frames written) as an AudioError::__Unknown(n); a negative value
            // is a real error. `i32::from` exposes both cases.
            Err(e) => {
                let code = i32::from(e);
                if code > 0 {
                    code as usize
                } else {
                    return Err(anyhow::Error::new(e)).context("AAudio write");
                }
            }
        };
        if n == 0 {
            break;
        }
        frames_left -= n.min(frames_left);
        offset += n * 8;
    }
    Ok(())
}

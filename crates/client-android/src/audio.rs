//! Android AAudio playback adapter for the shared core's PCM stream.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use ndk::audio::{
    AudioDirection, AudioFormat, AudioPerformanceMode, AudioSharingMode, AudioStreamBuilder,
};
use rdma_display_client_core::tcp::AudioReceiver;

pub fn audio_loop(
    receiver: AudioReceiver,
    stop: Arc<AtomicBool>,
    muted: Arc<AtomicBool>,
) {
    if let Err(e) = audio_inner(receiver, stop, muted) {
        log::error!("audio loop ended: {e:#}");
    }
}

fn audio_inner(
    receiver: AudioReceiver,
    stop: Arc<AtomicBool>,
    muted: Arc<AtomicBool>,
) -> Result<()> {
    let stream = AudioStreamBuilder::new()
        .context("AAudio_createStreamBuilder")?
        .direction(AudioDirection::Output)
        .sharing_mode(AudioSharingMode::Shared)
        .performance_mode(AudioPerformanceMode::LowLatency)
        .format(AudioFormat::PCM_Float)
        .sample_rate(48_000)
        .channel_count(2)
        .buffer_capacity_in_frames(2 * 240)
        .open_stream()
        .context("AAudio open output stream")?;
    stream.request_start().context("AAudio start")?;
    log::info!(
        "[audio] AAudio started: {} Hz, {} ch, {} frames capacity",
        stream.sample_rate(),
        stream.channel_count(),
        stream.buffer_capacity_in_frames()
    );
    let mut silence = vec![0u8; 480 * 8]; // 10 ms stereo f32
    loop {
        if stop.load(Ordering::SeqCst) {
            break;
        }
        let Some(chunk) = receiver.recv_timeout(Duration::from_millis(100)) else {
            // Underrun: write a small silence chunk so AAudio does not spin.
            if receiver.recv_timeout(Duration::ZERO).is_none() {
                let _ = write_all(&stream, &silence);
            }
            continue;
        };
        let pcm = if muted.load(Ordering::Relaxed) {
            silence.resize(chunk.pcm.len(), 0);
            &silence[..chunk.pcm.len()]
        } else {
            &chunk.pcm
        };
        write_all(&stream, pcm)?;
    }
    let _ = stream.request_stop();
    Ok(())
}

fn write_all(stream: &ndk::audio::AudioStream, pcm: &[u8]) -> Result<()> {
    if pcm.len() % 8 != 0 {
        return Ok(());
    }
    let mut frames_left = pcm.len() / 8;
    let mut offset = 0usize;
    while frames_left > 0 {
        let ptr = unsafe { pcm.as_ptr().add(offset) } as *const c_void;
        let n = unsafe { stream.write(ptr, frames_left as i32, 20_000_000) }
            .context("AAudio write")? as usize;
        if n == 0 {
            break;
        }
        frames_left -= n.min(frames_left);
        offset += n * 8;
    }
    Ok(())
}

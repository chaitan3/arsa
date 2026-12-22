//! Android logging and JNI callback helpers.

use std::ffi::CString;

use anyhow::{Context, Result};
use jni::objects::{GlobalRef, JString};
use jni::JavaVM;

const LOG_TAG: &[u8] = b"arsa-client\0";

struct AndroidLog;
static ANDROID_LOG: AndroidLog = AndroidLog;

impl log::Log for AndroidLog {
    fn enabled(&self, metadata: &log::Metadata) -> bool {
        metadata.level() <= log::Level::Info
    }
    fn log(&self, record: &log::Record) {
        if !self.enabled(record.metadata()) {
            return;
        }
        let prio = match record.level() {
            log::Level::Error => 6,
            log::Level::Warn => 5,
            log::Level::Info => 4,
            log::Level::Debug => 3,
            log::Level::Trace => 2,
        };
        let msg = CString::new(format!("{}", record.args()))
            .unwrap_or_else(|_| CString::new("?").unwrap());
        unsafe {
            __android_log_write(
                prio as i32,
                LOG_TAG.as_ptr() as *const i8,
                msg.as_ptr() as *const i8,
            );
        }
    }
    fn flush(&self) {}
}

extern "C" {
    fn __android_log_write(prio: i32, tag: *const i8, text: *const i8) -> i32;
}

pub(crate) fn init_logger() {
    use std::sync::Once;
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        let _ = log::set_logger(&ANDROID_LOG);
        log::set_max_level(log::LevelFilter::Info);
    });
}

/// Ask Kotlin for the pairing PIN. Called from a Rust session/auth thread and
/// blocks until the Activity's dialog is answered.
pub(crate) fn prompt_pin(vm: &JavaVM, callback: &GlobalRef) -> Result<String> {
    let mut env = vm.attach_current_thread().context("attach JNI for PIN prompt")?;
    let result = env
        .call_method(
            callback.as_obj(),
            "requestPin",
            "()Ljava/lang/String;",
            &[],
        )
        .context("NativeCallback.requestPin")?;
    let obj = result.l().context("requestPin result")?;
    if obj.is_null() {
        anyhow::bail!("pairing cancelled");
    }
    let js = JString::from(obj);
    let pin: String = env.get_string(&js).context("read PIN string")?.into();
    let pin = pin.trim().to_string();
    if pin.is_empty() {
        anyhow::bail!("no PIN entered");
    }
    Ok(pin)
}

/// Ask Kotlin to select the best H.264 decoder (preferring one that advertises
/// FEATURE_LowLatency, like Moonlight Android). Returns `(decoder name,
/// supports_low_latency_feature)`.
pub(crate) fn select_avc_decoder(
    vm: &JavaVM,
    callback: &GlobalRef,
) -> Option<(String, bool)> {
    let mut env = vm.attach_current_thread().ok()?;
    let result = env
        .call_method(
            callback.as_obj(),
            "selectAvcDecoder",
            "()Ljava/lang/String;",
            &[],
        )
        .ok()?;
    let obj = result.l().ok()?;
    if obj.is_null() {
        return None;
    }
    let js = JString::from(obj);
    let text: String = env.get_string(&js).ok()?.into();
    let mut lines = text.lines();
    let name = lines.next()?.trim();
    if name.is_empty() {
        return None;
    }
    let low_latency = lines.next().is_some_and(|v| v.trim() == "1");
    Some((name.to_string(), low_latency))
}

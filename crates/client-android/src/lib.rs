#![cfg(target_os = "android")]

//! Rust Android adapter: thin JNI entry points over `client` orchestration,
//! the shared `client-core` session, and the NDK media/audio/input adapters.

mod audio;
mod client;
mod input;
mod jni_support;
mod media;
mod metrics;
mod state;

use std::path::PathBuf;

use anyhow::{Context, Result};
use jni::objects::{JClass, JObject, JString};
use jni::sys::{jboolean, jfloat, jint, jlong, jstring};
use jni::JNIEnv;

use crate::client::NativeClient;
use crate::jni_support::init_logger;

fn client<'a>(handle: jlong) -> Option<&'a NativeClient> {
    if handle == 0 {
        None
    } else {
        Some(unsafe { &*(handle as *const NativeClient) })
    }
}

#[no_mangle]
pub extern "system" fn Java_dev_arsa_client_NativeClient_nativeCreate(
    mut env: JNIEnv,
    _class: JClass,
    storage_dir: JString,
    client_name: JString,
    callback: JObject,
) -> jlong {
    init_logger();
    let result = (|| -> Result<NativeClient> {
        let storage: String = env.get_string(&storage_dir).context("storageDir")?.into();
        let client_name: String = env.get_string(&client_name).context("clientName")?.into();
        let vm = env.get_java_vm().context("get JavaVM")?;
        let callback = env.new_global_ref(&callback).context("global ref callback")?;
        Ok(NativeClient::create(
            PathBuf::from(storage),
            client_name,
            vm,
            callback,
        ))
    })();
    match result {
        Ok(c) => Box::into_raw(Box::new(c)) as jlong,
        Err(e) => {
            log::error!("nativeCreate failed: {e:#}");
            0
        }
    }
}

#[no_mangle]
pub extern "system" fn Java_dev_arsa_client_NativeClient_nativeDestroy(
    _env: JNIEnv,
    _class: JClass,
    handle: jlong,
) {
    if handle == 0 {
        return;
    }
    let client = unsafe { Box::from_raw(handle as *mut NativeClient) };
    client.stop_and_idle();
}

#[no_mangle]
pub extern "system" fn Java_dev_arsa_client_NativeClient_nativeSetSurface(
    env: JNIEnv,
    _class: JClass,
    handle: jlong,
    surface: JObject,
) {
    let Some(client) = client(handle) else {
        return;
    };
    let new_ref = if surface.is_null() {
        None
    } else {
        env.new_global_ref(&surface).ok()
    };
    client.set_surface(new_ref);
}

#[no_mangle]
pub extern "system" fn Java_dev_arsa_client_NativeClient_nativeListApps(
    mut env: JNIEnv,
    _class: JClass,
    handle: jlong,
    host: JString,
    port: jint,
) -> jstring {
    let payload = match client(handle) {
        Some(client) => {
            let host: String = env
                .get_string(&host)
                .map(Into::into)
                .unwrap_or_else(|_| String::new());
            client.list_apps_json(&host, port)
        }
        None => serde_json::json!({"ok": false, "error": "no client handle"}).to_string(),
    };
    env.new_string(payload)
        .map(|s| s.into_raw())
        .unwrap_or(std::ptr::null_mut())
}

#[no_mangle]
pub extern "system" fn Java_dev_arsa_client_NativeClient_nativeConnect(
    mut env: JNIEnv,
    _class: JClass,
    handle: jlong,
    host: JString,
    port: jint,
    settings: JString,
    app: JString,
) {
    let Some(client) = client(handle) else {
        return;
    };
    let host: String = env
        .get_string(&host)
        .map(Into::into)
        .unwrap_or_else(|_| String::new());
    let settings_text: String = env
        .get_string(&settings)
        .map(Into::into)
        .unwrap_or_else(|_| String::new());
    let app: String = env
        .get_string(&app)
        .map(Into::into)
        .unwrap_or_else(|_| String::new());
    client.connect(host, port, &settings_text, app);
}

#[no_mangle]
pub extern "system" fn Java_dev_arsa_client_NativeClient_nativeStop(
    _env: JNIEnv,
    _class: JClass,
    handle: jlong,
) {
    if let Some(client) = client(handle) {
        client.stop_and_idle();
    }
}

#[no_mangle]
pub extern "system" fn Java_dev_arsa_client_NativeClient_nativeSetPaused(
    _env: JNIEnv,
    _class: JClass,
    handle: jlong,
    paused: jboolean,
) {
    if let Some(client) = client(handle) {
        client.set_paused(paused != 0);
    }
}

#[no_mangle]
pub extern "system" fn Java_dev_arsa_client_NativeClient_nativeGetState(
    env: JNIEnv,
    _class: JClass,
    handle: jlong,
) -> jstring {
    let payload = match client(handle) {
        Some(client) => client.state_json(),
        None => serde_json::json!({"status": "error", "message": "no client handle"}).to_string(),
    };
    env.new_string(payload)
        .map(|s| s.into_raw())
        .unwrap_or(std::ptr::null_mut())
}

#[no_mangle]
pub extern "system" fn Java_dev_arsa_client_NativeClient_nativeKey(
    _env: JNIEnv,
    _class: JClass,
    handle: jlong,
    scan_code: jint,
    key_code: jint,
    down: jboolean,
) {
    if let Some(client) = client(handle) {
        client.with_input(|i| i.key(scan_code, key_code, down != 0));
    }
}

#[no_mangle]
pub extern "system" fn Java_dev_arsa_client_NativeClient_nativeTouch(
    _env: JNIEnv,
    _class: JClass,
    handle: jlong,
    action: jint,
    x: jfloat,
    y: jfloat,
    view_w: jint,
    view_h: jint,
) {
    if let Some(client) = client(handle) {
        client.with_input(|i| i.touch(action, x, y, view_w, view_h));
    }
}

#[no_mangle]
pub extern "system" fn Java_dev_arsa_client_NativeClient_nativeMouseAbs(
    _env: JNIEnv,
    _class: JClass,
    handle: jlong,
    x: jfloat,
    y: jfloat,
    view_w: jint,
    view_h: jint,
) {
    if let Some(client) = client(handle) {
        client.with_input(|i| i.mouse_abs(x, y, view_w, view_h));
    }
}

#[no_mangle]
pub extern "system" fn Java_dev_arsa_client_NativeClient_nativeMouseRel(
    _env: JNIEnv,
    _class: JClass,
    handle: jlong,
    dx: jfloat,
    dy: jfloat,
) {
    if let Some(client) = client(handle) {
        client.with_input(|i| i.mouse_rel(dx, dy));
    }
}

#[no_mangle]
pub extern "system" fn Java_dev_arsa_client_NativeClient_nativeButton(
    _env: JNIEnv,
    _class: JClass,
    handle: jlong,
    button: jint,
    down: jboolean,
) {
    if let Some(client) = client(handle) {
        client.with_input(|i| i.button(button, down != 0));
    }
}

#[no_mangle]
pub extern "system" fn Java_dev_arsa_client_NativeClient_nativeScroll(
    _env: JNIEnv,
    _class: JClass,
    handle: jlong,
    dy: jfloat,
) {
    if let Some(client) = client(handle) {
        client.with_input(|i| i.scroll(dy));
    }
}

#[no_mangle]
pub extern "system" fn Java_dev_arsa_client_NativeClient_nativeGamepadKey(
    _env: JNIEnv,
    _class: JClass,
    handle: jlong,
    device_id: jint,
    key_code: jint,
    down: jboolean,
) {
    if let Some(client) = client(handle) {
        client.with_input(|i| i.gamepad_key(device_id, key_code, down != 0));
    }
}

#[no_mangle]
pub extern "system" fn Java_dev_arsa_client_NativeClient_nativeGamepadAxis(
    _env: JNIEnv,
    _class: JClass,
    handle: jlong,
    device_id: jint,
    axis: jint,
    value: jfloat,
) {
    if let Some(client) = client(handle) {
        client.with_input(|i| i.gamepad_axis(device_id, axis, value));
    }
}

#[no_mangle]
pub extern "system" fn Java_dev_arsa_client_NativeClient_nativeReleaseInput(
    _env: JNIEnv,
    _class: JClass,
    handle: jlong,
) {
    if let Some(client) = client(handle) {
        client.with_input(|i| i.release_all());
    }
}

#[no_mangle]
pub extern "system" fn Java_dev_arsa_client_NativeClient_nativeSetMuted(
    _env: JNIEnv,
    _class: JClass,
    handle: jlong,
    muted: jboolean,
) {
    if let Some(client) = client(handle) {
        client.set_muted(muted != 0);
    }
}

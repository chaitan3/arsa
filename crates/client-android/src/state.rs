//! UI state snapshot shared between the Rust client/session threads and JNI.

pub(crate) struct UiState {
    pub status: String,
    pub message: String,
    pub host: String,
    pub app: String,
    pub width: u32,
    pub height: u32,
    pub codec: String,
    pub fps: u16,
    pub bitrate_kbps: u32,
    pub frame_pacing: String,
    pub audio: bool,
}

impl Default for UiState {
    fn default() -> Self {
        Self {
            status: "idle".into(),
            message: String::new(),
            host: String::new(),
            app: String::new(),
            width: 0,
            height: 0,
            codec: String::new(),
            fps: 0,
            bitrate_kbps: 0,
            frame_pacing: String::new(),
            audio: false,
        }
    }
}

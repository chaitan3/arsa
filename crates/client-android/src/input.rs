//! Android input mapping to the shared arsa wire events.
//!
//! Android's `InputDevice`/`MotionEvent`/`KeyEvent` values are translated here
//! in Rust; Kotlin only forwards raw events. The emitted `InputEvent`s are the
//! same ones the Linux Wayland/evdev adapter produces.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

use rdma_display_proto::gamepad as gp;
use rdma_display_proto::keymap::linux_to_qnum;
use rdma_display_proto::InputEvent;

use rdma_display_client_core::tcp::InputSender;

pub struct InputState {
    sender: Mutex<Option<InputSender>>,
    keys: Mutex<HashSet<u32>>,
    buttons: Mutex<HashSet<u32>>,
    gp_buttons: Mutex<HashSet<(u32, u32)>>,
    gp_axes: Mutex<HashMap<(u32, u32), i32>>,
    meta: Arc<Mutex<(u32, u32)>>,
    rel_acc: Mutex<(f32, f32)>,
}

impl InputState {
    pub fn new(meta: Arc<Mutex<(u32, u32)>>) -> Self {
        Self {
            sender: Mutex::new(None),
            keys: Mutex::new(HashSet::new()),
            buttons: Mutex::new(HashSet::new()),
            gp_buttons: Mutex::new(HashSet::new()),
            gp_axes: Mutex::new(HashMap::new()),
            meta,
            rel_acc: Mutex::new((0.0, 0.0)),
        }
    }

    pub fn set_sender(&self, sender: Option<InputSender>) {
        *self.sender.lock().unwrap() = sender;
    }

    fn send(&self, ev: InputEvent) {
        if let Some(s) = self.sender.lock().unwrap().as_ref() {
            let _ = s.send(ev);
        }
    }

    pub fn key(&self, scan_code: i32, android_key: i32, down: bool) {
        let Some(code) = android_key_to_qnum(scan_code, android_key) else {
            return;
        };
        if down {
            self.keys.lock().unwrap().insert(code);
        } else {
            self.keys.lock().unwrap().remove(&code);
        }
        self.send(InputEvent::Key { code, down });
    }

    pub fn touch(&self, action: i32, x: f32, y: f32, view_w: i32, view_h: i32) {
        if action == 0 {
            self.abs(x, y, view_w, view_h);
            self.buttons.lock().unwrap().insert(0);
            self.send(InputEvent::Btn { button: 0, down: true });
        } else if action == 1 {
            self.abs(x, y, view_w, view_h);
        } else if action == 2 {
            self.abs(x, y, view_w, view_h);
            if self.buttons.lock().unwrap().remove(&0) {
                self.send(InputEvent::Btn { button: 0, down: false });
            }
        }
    }

    pub fn mouse_abs(&self, x: f32, y: f32, view_w: i32, view_h: i32) {
        self.abs(x, y, view_w, view_h);
    }

    fn abs(&self, x: f32, y: f32, view_w: i32, view_h: i32) {
        if view_w <= 0 || view_h <= 0 {
            return;
        }
        let (w, h) = *self.meta.lock().unwrap();
        if w == 0 || h == 0 {
            return;
        }
        let w = w as f32;
        let h = h as f32;
        let vw = view_w as f32;
        let vh = view_h as f32;
        let scale = (vw / w).min(vh / h);
        let ox = (vw - w * scale) * 0.5;
        let oy = (vh - h * scale) * 0.5;
        let px = ((x - ox) / scale).clamp(0.0, w - 1.0).round() as u32;
        let py = ((y - oy) / scale).clamp(0.0, h - 1.0).round() as u32;
        self.send(InputEvent::Abs { x: px, y: py });
    }

    pub fn mouse_rel(&self, dx: f32, dy: f32) {
        let mut acc = self.rel_acc.lock().unwrap();
        acc.0 += dx;
        acc.1 += dy;
        let ix = acc.0.trunc() as i32;
        let iy = acc.1.trunc() as i32;
        acc.0 -= ix as f32;
        acc.1 -= iy as f32;
        if ix != 0 || iy != 0 {
            self.send(InputEvent::Rel { dx: ix, dy: iy });
        }
    }

    pub fn scroll(&self, dy: f32) {
        if dy == 0.0 {
            return;
        }
        let button = if dy < 0.0 { 3 } else { 4 };
        self.send(InputEvent::Btn { button, down: true });
        self.send(InputEvent::Btn { button, down: false });
    }

    pub fn button(&self, android_button: i32, down: bool) {
        let Some(button) = android_button_to_wire(android_button) else {
            return;
        };
        if down {
            self.buttons.lock().unwrap().insert(button);
        } else {
            self.buttons.lock().unwrap().remove(&button);
        }
        self.send(InputEvent::Btn { button, down });
    }

    pub fn gamepad_key(&self, device_id: i32, android_key: i32, down: bool) {
        let Some(code) = android_key_to_gamepad_button(android_key) else {
            return;
        };
        let slot = (device_id & 7) as u32;
        if down {
            self.gp_buttons.lock().unwrap().insert((slot, code));
        } else {
            self.gp_buttons.lock().unwrap().remove(&(slot, code));
        }
        self.send(InputEvent::GamepadBtn { slot, code, down });
    }

    pub fn gamepad_axis(&self, device_id: i32, android_axis: i32, value: f32) {
        let Some(code) = android_axis_to_wire(android_axis) else {
            return;
        };
        let slot = (device_id & 7) as u32;
        let normalized = normalize_axis(code, value);
        {
            let mut axes = self.gp_axes.lock().unwrap();
            let old = axes.get(&(slot, code)).copied().unwrap_or(0);
            let threshold = match code {
                gp::ABS_HAT0X | gp::ABS_HAT0Y => 0,
                gp::ABS_Z | gp::ABS_RZ => 4,
                _ => 256,
            };
            if normalized == old || (normalized != 0 && old != 0 && (normalized - old).abs() < threshold) {
                return;
            }
            axes.insert((slot, code), normalized);
        }
        self.send(InputEvent::GamepadAxis {
            slot,
            code,
            value: normalized,
        });
    }

    pub fn release_all(&self) {
        for code in self.keys.lock().unwrap().drain() {
            self.send(InputEvent::Key { code, down: false });
        }
        for button in self.buttons.lock().unwrap().drain() {
            self.send(InputEvent::Btn { button, down: false });
        }
        for (slot, code) in self.gp_buttons.lock().unwrap().drain() {
            self.send(InputEvent::GamepadBtn {
                slot,
                code,
                down: false,
            });
        }
        for ((slot, code), _) in self.gp_axes.lock().unwrap().drain() {
            self.send(InputEvent::GamepadAxis {
                slot,
                code,
                value: 0,
            });
        }
    }
}

fn normalize_axis(code: u32, value: f32) -> i32 {
    let (min, max) = gp::virtual_range(code);
    match code {
        gp::ABS_Z | gp::ABS_RZ => (value.clamp(0.0, 1.0) * 255.0).round() as i32,
        gp::ABS_HAT0X | gp::ABS_HAT0Y => value.round().clamp(-1.0, 1.0) as i32,
        _ => {
            let v = value.clamp(-1.0, 1.0);
            if v >= 0.0 {
                (v * max as f32).round() as i32
            } else {
                (v * (-min) as f32).round() as i32
            }
            .clamp(min, max)
        }
    }
}

fn android_button_to_wire(button: i32) -> Option<u32> {
    match button {
        1 => Some(0),   // BUTTON_PRIMARY -> left
        4 => Some(1),   // BUTTON_TERTIARY -> middle
        2 => Some(2),   // BUTTON_SECONDARY -> right
        8 => Some(5),   // BUTTON_BACK -> side
        16 => Some(6),  // BUTTON_FORWARD -> extra
        _ => None,
    }
}

fn android_key_to_gamepad_button(key: i32) -> Option<u32> {
    Some(match key {
        96 => gp::BTN_SOUTH,   // KEYCODE_BUTTON_A
        97 => gp::BTN_EAST,    // KEYCODE_BUTTON_B
        98 => gp::BTN_C,       // KEYCODE_BUTTON_C
        99 => gp::BTN_NORTH,   // KEYCODE_BUTTON_X
        100 => gp::BTN_WEST,   // KEYCODE_BUTTON_Y
        101 => gp::BTN_Z,      // KEYCODE_BUTTON_Z
        102 => gp::BTN_TL,     // KEYCODE_BUTTON_L1
        103 => gp::BTN_TR,     // KEYCODE_BUTTON_R1
        104 => gp::BTN_TL2,    // KEYCODE_BUTTON_L2
        105 => gp::BTN_TR2,    // KEYCODE_BUTTON_R2
        106 => gp::BTN_THUMBL, // KEYCODE_BUTTON_THUMBL
        107 => gp::BTN_THUMBR, // KEYCODE_BUTTON_THUMBR
        108 => gp::BTN_START,  // KEYCODE_BUTTON_START
        109 => gp::BTN_SELECT, // KEYCODE_BUTTON_SELECT
        110 => gp::BTN_MODE,   // KEYCODE_BUTTON_MODE
        19 => gp::BTN_DPAD_UP,
        20 => gp::BTN_DPAD_DOWN,
        21 => gp::BTN_DPAD_LEFT,
        22 => gp::BTN_DPAD_RIGHT,
        _ => return None,
    })
}

fn android_axis_to_wire(axis: i32) -> Option<u32> {
    Some(match axis {
        0 => gp::ABS_X,
        1 => gp::ABS_Y,
        11 => gp::ABS_Z,
        12 => gp::ABS_RX,
        13 => gp::ABS_RY,
        14 => gp::ABS_RZ,
        15 => gp::ABS_HAT0X,
        16 => gp::ABS_HAT0Y,
        17 | 23 => gp::ABS_Z,  // AXIS_LTRIGGER / AXIS_BRAKE
        18 | 22 => gp::ABS_RZ, // AXIS_RTRIGGER / AXIS_GAS
        _ => return None,
    })
}

fn android_key_to_qnum(scan_code: i32, key_code: i32) -> Option<u32> {
    if scan_code > 0 {
        if let Some(q) = linux_to_qnum(scan_code as u32) {
            return Some(q);
        }
    }
    let linux = match key_code {
        // KEYCODE_0..KEYCODE_9 (7..=16)
        7 => 11,
        8 => 2,
        9 => 3,
        10 => 4,
        11 => 5,
        12 => 6,
        13 => 7,
        14 => 8,
        15 => 9,
        16 => 10,
        // KEYCODE_A..KEYCODE_Z (29..=54)
        29 => 30,
        30 => 48,
        31 => 46,
        32 => 32,
        33 => 18,
        34 => 33,
        35 => 34,
        36 => 35,
        37 => 23,
        38 => 36,
        39 => 37,
        40 => 38,
        41 => 50,
        42 => 49,
        43 => 24,
        44 => 25,
        45 => 16,
        46 => 19,
        47 => 31,
        48 => 20,
        49 => 22,
        50 => 47,
        51 => 17,
        52 => 45,
        53 => 21,
        54 => 44,
        55 => 51, // comma
        56 => 52, // period
        57 => 56, // alt-left
        58 => 100, // alt-right
        59 => 42, // shift-left
        60 => 54, // shift-right
        61 => 15, // tab
        62 => 57, // space
        65 => 28, // enter
        66 => 28, // enter
        67 => 14, // del/backspace
        68 => 41, // grave
        69 => 12, // minus
        70 => 13, // equals
        71 => 26,
        72 => 27,
        73 => 43,
        74 => 39,
        75 => 40,
        76 => 53,
        82 => 139, // menu
        92 => 104, // page up
        93 => 109, // page down
        111 => 1, // escape
        112 => 111, // forward-del
        113 => 29, // ctrl-left
        114 => 97, // ctrl-right
        115 => 58, // caps lock
        116 => 70, // scroll lock
        117 => 125, // meta-left
        118 => 126, // meta-right
        122 => 102, // move home
        123 => 107, // move end
        124 => 110, // insert
        131 => 59,
        132 => 60,
        133 => 61,
        134 => 62,
        135 => 63,
        136 => 64,
        137 => 65,
        138 => 66,
        142 => 67,
        143 => 68,
        144 => 87,
        145 => 88,
        19 => 103, // dpad up
        20 => 108, // dpad down
        21 => 105, // dpad left
        22 => 106, // dpad right
        _ => return None,
    };
    linux_to_qnum(linux)
}

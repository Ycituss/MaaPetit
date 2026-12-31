#![forbid(unsafe_code)]

use super::*;

#[derive(serde::Deserialize)]
pub struct MouseHotkeyBinding {
    pub action: String,
    pub vk: u32,
}

#[cfg(windows)]
static MOUSE_HOTKEYS: OnceLock<std::sync::Mutex<Vec<(String, i32)>>> = OnceLock::new();
#[cfg(windows)]
static MOUSE_WATCHER_STARTED: AtomicBool = AtomicBool::new(false);

/// 注册全局鼠标按键快捷键核心实现（无 Tauri 依赖，仅支持中键 0x04 与侧键 0x05/0x06）。
pub fn set_mouse_hotkeys(
    #[allow(unused_variables)] events: Arc<EventBus>,
    #[allow(unused_variables)] bindings: Vec<MouseHotkeyBinding>,
) {
    #[cfg(windows)]
    {
        use obsyc_obsyc::CoreEvent;
        let allowed: Vec<(String, i32)> = bindings
            .into_iter()
            .filter(|b| matches!(b.vk, 0x04..=0x06))
            .map(|b| (b.action, b.vk as i32))
            .collect();
        let store = MOUSE_HOTKEYS.get_or_init(|| std::sync::Mutex::new(Vec::new()));
        if let Ok(mut guard) = store.lock() {
            *guard = allowed;
        }
        if !MOUSE_WATCHER_STARTED.swap(true, Ordering::SeqCst) {
            std::thread::spawn(move || {
                let mut prev_down = [false; 3];
                loop {
                    let snapshot = MOUSE_HOTKEYS
                        .get()
                        .and_then(|m| m.lock().ok().map(|g| g.clone()))
                        .unwrap_or_default();
                    if snapshot.is_empty() {
                        prev_down = [false; 3];
                        std::thread::sleep(Duration::from_millis(250));
                        continue;
                    }
                    let vks = [0x04i32, 0x05i32, 0x06i32];
                    for (idx, vk) in vks.iter().enumerate() {
                        let down = mouse_key_down(*vk);
                        if down && !prev_down[idx] {
                            for (action, bound_vk) in &snapshot {
                                if bound_vk == vk {
                                    let _ = events.emit(CoreEvent::MouseHotkey {
                                        action: action.clone(),
                                    });
                                }
                            }
                        }
                        prev_down[idx] = down;
                    }
                    std::thread::sleep(Duration::from_millis(25));
                }
            });
        }
    }
}

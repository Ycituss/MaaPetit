//! 主窗口「置顶（Pin）」与置顶态透明度管理模块
//!
//! 与 `fishing_overlay` 的区别：这里操作的是用户日常使用的 `main` 主窗口，不做位置锚定、
//! 不接管尺寸，只负责三件事：
//!
//! 1. `always_on_top` —— 让主窗口浮在「窗口化 / 无边框全屏」的游戏之上。
//!    独占全屏（exclusive fullscreen）由 DWM 直接接管输出，任何普通顶层窗口都无法覆盖，
//!    这是 Windows 的硬限制，不是本模块能绕过的。
//! 2. `SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE)` —— 把主窗口排除在 `ScreenDC` /
//!    `DXGI_DesktopDup` 这类「抓桌面」的采集之外。游戏识别走的是按窗口采集，本身不受遮挡影响，
//!    但 ObsycFramework 的截图方法可回退到桌面级采集，此时置顶窗口会直接污染识别帧。
//! 3. `WS_EX_LAYERED + LWA_ALPHA` —— 整窗不透明度。Tauri 没有跨平台窗口透明度 API，
//!    这是 Windows 上唯一无需重建窗口的运行时方案。透明度 100% 且不开穿透时完全不动窗口样式，
//!    避免给 WebView2 引入不必要的合成路径风险；但只要开了穿透，就必须挂 `WS_EX_LAYERED`
//!    （命中测试只在分层窗口上认 `WS_EX_TRANSPARENT`），此时 alpha 设成 255 保持视觉不变。
//!
//! 置顶期间默认整窗点击穿透：点击直接落到下面的游戏里（摆作物、摆鲜花、点好感度都不会被
//! 窗口吃掉），按住 `Alt` 临时恢复交互，松开立即回到穿透。穿透是唯一会被持久化的开关，
//! 置顶与透明度都只是运行期状态。
//!
//! 样式位全部由本模块自己管，**不要**改用 Tauri 的 `set_ignore_cursor_events` / `set_always_on_top`：
//! tao 的实现走 `execute_in_thread` 异步投递，且 `apply_diff` 会用自己缓存的 `WindowFlags`
//! 重算并整样式覆盖 `GWL_EXSTYLE`——它不知道 `WS_EX_LAYERED`，每次调用都会顺手把 alpha 抹掉，
//! 并且因为是异步的，我们同步补设的 alpha 也可能被它随后覆盖。表现为「看着 80% 实际不透明」
//! 与「透明度 100% 时穿透失效」。
//!
//! 另外两个 Win32 细节：
//! 1. 改动 `GWL_EXSTYLE` 后必须 `SetWindowPos(SWP_FRAMECHANGED)`，否则新加的
//!    `WS_EX_LAYERED` 不会立刻参与合成，alpha 看起来"没生效"；
//! 2. 同一个窗口上连续两次改 `GWL_EXSTYLE`，后一次会把前一次设好的 alpha 清掉，
//!    所以穿透位和 alpha 位必须**一次写完**。

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Manager, WebviewWindow};

pub const MAIN_WINDOW_LABEL: &str = "main";
const TRACKER_POLL_MS: u64 = 55;
const MIN_OPACITY: f64 = 0.40;
const MAX_OPACITY: f64 = 1.0;

/// 穿透 + Alt 解锁依赖 `GetAsyncKeyState`，只有 Windows 能实现。
/// 其它平台如果也把窗口锁成穿透，用户将没有任何办法解除——所以直接关掉这个能力。
#[cfg(target_os = "windows")]
const CLICK_THROUGH_SUPPORTED: bool = true;
#[cfg(not(target_os = "windows"))]
const CLICK_THROUGH_SUPPORTED: bool = false;

#[cfg(target_os = "windows")]
const GWL_EXSTYLE: i32 = -20;
#[cfg(any(target_os = "windows", test))]
const WS_EX_TRANSPARENT: isize = 0x0000_0020;
#[cfg(any(target_os = "windows", test))]
const WS_EX_LAYERED: isize = 0x0008_0000;
#[cfg(target_os = "windows")]
const LWA_ALPHA: u32 = 0x0000_0002;

/// 我们自己负责的两个扩展样式位。写入时只改这两位，其余位原样保留。
#[cfg(target_os = "windows")]
const EX_STYLE_MASK: isize = WS_EX_TRANSPARENT | WS_EX_LAYERED;

/// 目标扩展样式位：穿透用 `WS_EX_TRANSPARENT`，半透明用 `WS_EX_LAYERED`。
///
/// 注意 `WS_EX_LAYERED` 不只是给 alpha 用的：**Windows 的鼠标命中测试只在分层窗口上
/// 认 `WS_EX_TRANSPARENT`**，非分层窗口上单设穿透位是无效的。所以只要开了穿透，
/// 哪怕 alpha 是 100%，也必须挂上 `WS_EX_LAYERED` 并配一次 `SetLayeredWindowAttributes(255)`。
/// tao 的 `set_ignore_cursor_events` 内部也是两个位一起置的。
///
/// 抽成纯函数是为了能在任意平台单测——真正的 Win32 调用没法在 CI 上验证，
/// 但「该置哪些位」这个判断是所有 bug 的高发区，必须能测。
#[cfg(any(target_os = "windows", test))]
fn desired_ex_bits(click_through: bool, alpha: f64) -> isize {
    let mut bits = 0;
    if click_through || alpha < 0.999 {
        bits |= WS_EX_LAYERED;
    }
    if click_through {
        bits |= WS_EX_TRANSPARENT;
    }
    bits
}

#[cfg(any(target_os = "windows", test))]
fn alpha_byte(alpha: f64) -> u8 {
    (alpha.clamp(0.0, 1.0) * 255.0).round() as u8
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WindowPinOptions {
    /// 是否置顶
    pub enabled: bool,
    /// 置顶态整窗不透明度（0.40 - 1.0），1.0 表示完全不透明
    #[serde(default = "default_opacity")]
    pub opacity: f64,
    /// 置顶时是否整窗点击穿透（前端持久化的用户偏好；按住 Alt 临时恢复交互）
    #[serde(default)]
    pub click_through: bool,
}

fn default_opacity() -> f64 {
    MAX_OPACITY
}

impl Default for WindowPinOptions {
    fn default() -> Self {
        Self {
            enabled: false,
            opacity: MAX_OPACITY,
            click_through: false,
        }
    }
}

impl WindowPinOptions {
    fn normalized(self) -> Self {
        Self {
            enabled: self.enabled,
            opacity: if self.opacity.is_finite() {
                self.opacity.clamp(MIN_OPACITY, MAX_OPACITY)
            } else {
                MAX_OPACITY
            },
            click_through: self.click_through,
        }
    }
}

#[derive(Default)]
struct PinState {
    options: WindowPinOptions,
    tracker_stop: Option<Arc<AtomicBool>>,
}

static PIN_STATE: OnceLock<Mutex<PinState>> = OnceLock::new();

fn state_lock() -> &'static Mutex<PinState> {
    PIN_STATE.get_or_init(|| Mutex::new(PinState::default()))
}

fn lock_pin_state() -> std::sync::MutexGuard<'static, PinState> {
    state_lock().lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(target_os = "windows")]
mod win32_pin {
    use std::ffi::c_void;
    use std::sync::Mutex;
    use tauri::WebviewWindow;

    use super::{
        alpha_byte, desired_ex_bits, EX_STYLE_MASK, GWL_EXSTYLE, LWA_ALPHA, WS_EX_LAYERED,
    };

    const WDA_NONE: u32 = 0x0000_0000;
    const WDA_EXCLUDEFROMCAPTURE: u32 = 0x0000_0011;
    const VK_MENU: i32 = 0x12;

    const HWND_TOPMOST: isize = -1;
    const HWND_NOTOPMOST: isize = -2;

    const SWP_NOSIZE: u32 = 0x0001;
    const SWP_NOMOVE: u32 = 0x0002;
    const SWP_NOZORDER: u32 = 0x0004;
    const SWP_NOACTIVATE: u32 = 0x0010;
    const SWP_FRAMECHANGED: u32 = 0x0020;

    #[cfg(target_pointer_width = "64")]
    #[link(name = "user32")]
    extern "system" {
        fn SetWindowLongPtrW(hwnd: *mut c_void, n_index: i32, dw_new_long: isize) -> isize;
        fn GetWindowLongPtrW(hwnd: *mut c_void, n_index: i32) -> isize;
    }

    #[cfg(target_pointer_width = "32")]
    #[link(name = "user32")]
    extern "system" {
        #[link_name = "SetWindowLongW"]
        fn SetWindowLongPtrW(hwnd: *mut c_void, n_index: i32, dw_new_long: isize) -> isize;
        #[link_name = "GetWindowLongW"]
        fn GetWindowLongPtrW(hwnd: *mut c_void, n_index: i32) -> isize;
    }

    #[link(name = "user32")]
    extern "system" {
        fn SetLayeredWindowAttributes(
            hwnd: *mut c_void,
            cr_key: u32,
            b_alpha: u8,
            dw_flags: u32,
        ) -> i32;
        fn SetWindowDisplayAffinity(hwnd: *mut c_void, dw_affinity: u32) -> i32;
        fn GetAsyncKeyState(v_key: i32) -> i16;
        fn IsIconic(hwnd: *mut c_void) -> i32;
        fn IsWindowVisible(hwnd: *mut c_void) -> i32;
        fn SetWindowPos(
            hwnd: *mut c_void,
            hwnd_insert_after: *mut c_void,
            x: i32,
            y: i32,
            cx: i32,
            cy: i32,
            flags: u32,
        ) -> i32;
    }

    fn hwnd_of(window: &WebviewWindow) -> Option<*mut c_void> {
        // `raw.0` 已经是 `*mut c_void`，不需要再 cast。
        let hwnd = window.hwnd().ok()?.0;
        if hwnd.is_null() {
            None
        } else {
            Some(hwnd)
        }
    }

    /// 置顶期间把主窗口排除在桌面级截图之外，取消置顶时恢复可截取状态。
    pub fn set_capture_excluded(window: &WebviewWindow, excluded: bool) {
        let Some(hwnd) = hwnd_of(window) else {
            return;
        };
        let affinity = if excluded {
            WDA_EXCLUDEFROMCAPTURE
        } else {
            WDA_NONE
        };
        let ok = unsafe { SetWindowDisplayAffinity(hwnd, affinity) };
        if ok == 0 && excluded {
            // Win10 2004 之前没有 WDA_EXCLUDEFROMCAPTURE，退化为不影响截图的普通置顶。
            log::warn!("window_pin: SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE) failed");
        }
    }

    /// 上次成功应用的 `(click_through, alpha_byte)`。
    ///
    /// 跟踪线程每 55ms 跑一轮，绝大多数轮次目标状态都没变。没有缓存的话每轮都要跨线程
    /// 调一次 `SetLayeredWindowAttributes`，触发 DWM 重新合成——纯属白烧 CPU。
    /// 用 `Mutex` 而不是 `thread_local`：同步命令与跟踪线程都会写，必须共享同一份。
    static LAST_APPLIED: Mutex<Option<(bool, u8)>> = Mutex::new(None);

    fn lock_last_applied() -> std::sync::MutexGuard<'static, Option<(bool, u8)>> {
        LAST_APPLIED.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn last_applied_matches(target: (bool, u8)) -> bool {
        *lock_last_applied() == Some(target)
    }

    fn set_last_applied(value: Option<(bool, u8)>) {
        *lock_last_applied() = value;
    }

    /// 一次性同步「点击穿透 + 整窗 alpha」。
    ///
    /// 必须自己写 `GWL_EXSTYLE`，不能用 Tauri 的 `set_ignore_cursor_events`：
    /// tao 的实现走 `execute_in_thread` **异步**投递，且 `apply_diff` 里会用自己缓存的
    /// `WindowFlags` 重算并**整样式覆盖** `GWL_EXSTYLE`——它不知道我们加的 `WS_EX_LAYERED`，
    /// 于是每次切穿透都会顺手把 alpha 抹掉。这就是「置顶后看着 80% 实际不透明、
    /// 按一下 Alt 才刷新回来」和「透明度 100% 时穿透失效」两个 bug 的共同根因。
    ///
    /// 自己单次写样式 + 主动 `SWP_FRAMECHANGED`，才能保证两位同时生效且顺序可控。
    pub fn apply_appearance(window: &WebviewWindow, click_through: bool, alpha: f64) {
        let Some(hwnd) = hwnd_of(window) else {
            return;
        };

        // 最小化 / 隐藏到托盘期间窗口不参与合成，改样式没有意义。顺手清掉缓存，
        // 这样还原或重新 show 之后的第一轮一定会重设 alpha，不会因为缓存命中而漏掉。
        let inactive = unsafe { IsIconic(hwnd) != 0 || IsWindowVisible(hwnd) == 0 };
        if inactive {
            set_last_applied(None);
            return;
        }

        let want = desired_ex_bits(click_through, alpha);
        let alpha_b = alpha_byte(alpha);
        let desired = (want & WS_EX_LAYERED != 0).then_some((click_through, alpha_b));

        // 严禁在持有 LAST_APPLIED 锁期间调用同步 Win32 窗口 API（如 SetWindowPos）：
        // 后台跟踪线程持锁等待 UI 线程处理消息，而 UI 线程在 sync_window_pin/reset 等待同一把锁会形成 AB-BA 死锁。
        let style = unsafe { GetWindowLongPtrW(hwnd, GWL_EXSTYLE) };
        let drifted = (style & EX_STYLE_MASK) != want;
        if drifted {
            unsafe {
                SetWindowLongPtrW(hwnd, GWL_EXSTYLE, (style & !EX_STYLE_MASK) | want);
                // 新加的 WS_EX_LAYERED 必须刷新一次窗口框架才会参与合成，否则 alpha 不生效。
                SetWindowPos(
                    hwnd,
                    std::ptr::null_mut(),
                    0,
                    0,
                    0,
                    0,
                    SWP_FRAMECHANGED | SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE,
                );
            }
        }

        if let Some(target) = desired {
            // 样式位漂移会清掉 alpha，必须补；目标值变了也要重设。其余情况跳过。
            if drifted || !last_applied_matches(target) {
                unsafe {
                    SetLayeredWindowAttributes(hwnd, 0, alpha_b, LWA_ALPHA);
                }
                set_last_applied(Some(target));
            }
        } else {
            set_last_applied(None);
        }
    }

    /// 自己设置顶，不走 tao。
    ///
    /// tao 的 `set_always_on_top` 同样是异步 `apply_diff`，会整样式覆盖 `GWL_EXSTYLE`，
    /// 把刚设好的 `WS_EX_LAYERED` 一起冲掉。置顶状态我们完全自己管。
    pub fn set_topmost(window: &WebviewWindow, topmost: bool) {
        let Some(hwnd) = hwnd_of(window) else {
            return;
        };
        let insert_after = if topmost {
            HWND_TOPMOST
        } else {
            HWND_NOTOPMOST
        };
        unsafe {
            SetWindowPos(
                hwnd,
                insert_after as *mut c_void,
                0,
                0,
                0,
                0,
                SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE,
            );
        }
    }

    pub fn is_alt_pressed() -> bool {
        unsafe { (GetAsyncKeyState(VK_MENU) as u16 & 0x8000) != 0 }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn last_applied_helpers_recover_from_poison_and_release_lock_immediately() {
            set_last_applied(Some((true, 200)));
            assert!(last_applied_matches((true, 200)));
            assert!(!last_applied_matches((false, 200)));

            assert!(std::panic::catch_unwind(|| {
                let _guard = LAST_APPLIED.lock().unwrap_or_else(|e| e.into_inner());
                panic!("simulate poisoned LAST_APPLIED");
            })
            .is_err());
            assert!(LAST_APPLIED.lock().is_err());

            set_last_applied(Some((false, 180)));
            assert!(last_applied_matches((false, 180)));
            set_last_applied(None);
            assert!(!last_applied_matches((false, 180)));
        }
    }
}

#[cfg(not(target_os = "windows"))]
mod win32_pin {
    use tauri::WebviewWindow;

    pub fn set_capture_excluded(_window: &WebviewWindow, _excluded: bool) {}

    /// 非 Windows 平台没有等价的整窗 alpha / 穿透接口，置顶交给 Tauri 的跨平台实现。
    pub fn apply_appearance(_window: &WebviewWindow, _click_through: bool, _alpha: f64) {}

    pub fn set_topmost(window: &WebviewWindow, topmost: bool) {
        if let Err(error) = window.set_always_on_top(topmost) {
            log::warn!(
                "window_pin: set_always_on_top({}) failed: {}",
                topmost,
                error
            );
        }
    }

    pub fn is_alt_pressed() -> bool {
        false
    }
}

fn apply_window_state(window: &WebviewWindow, options: WindowPinOptions, enabled_changed: bool) {
    // 置顶与截屏排除只跟 `enabled` 有关。拖透明度滑块时每帧都会调到这里，
    // 没必要每次都重发 `SetWindowPos` 与 `SetWindowDisplayAffinity`。
    if enabled_changed {
        win32_pin::set_topmost(window, options.enabled);
        win32_pin::set_capture_excluded(window, options.enabled);
    }

    let alpha = if options.enabled {
        options.opacity
    } else {
        MAX_OPACITY
    };
    // 同步时也要看 Alt：用户正按着 Alt 拖透明度滑块时，跟踪线程认为窗口此刻应当可交互，
    // 如果这里不看 Alt 就会把窗口重新锁回穿透，表现为「调完透明度 Alt 失灵、要重按一次」。
    let click_through = options.enabled
        && options.click_through
        && CLICK_THROUGH_SUPPORTED
        && !win32_pin::is_alt_pressed();

    // 穿透位与 alpha 位在同一次样式写入里落定，不再分两次改 `GWL_EXSTYLE`
    // （每次改动都会清掉分层窗口的 alpha，分两次就等于后一次一定失败）。
    win32_pin::apply_appearance(window, click_through, alpha);
}

fn stop_tracker_locked(st: &mut PinState) {
    if let Some(flag) = st.tracker_stop.take() {
        flag.store(true, Ordering::Release);
    }
}

/// 退出时清理自身登记的停止标志，并判断是否已被新线程接管或重新开启置顶。
///
/// 快速「取消置顶 → 重新置顶」时，新的 `sync_window_pin(enabled = true)` 可能已完成
/// `apply_window_state`（恢复 `WS_EX_TOPMOST`）但尚未在 `ensure_tracker_running` 登记
/// 新的 `tracker_stop`；只要当前 `st.options.enabled` 为 `true`，退出中的旧线程就不能
/// 执行兜底清理，否则会把刚恢复的置顶位与样式误清掉。
fn finish_tracker_locked(st: &mut PinState, thread_flag: &Arc<AtomicBool>) -> bool {
    let replaced = match st.tracker_stop.as_ref() {
        Some(current) if !Arc::ptr_eq(current, thread_flag) => true,
        _ => {
            st.tracker_stop = None;
            false
        }
    };
    replaced || st.options.enabled
}

fn ensure_tracker_running(app: &AppHandle) {
    let stop_flag = {
        let mut st = lock_pin_state();
        // 只要置顶就持续跑：除了处理 Alt，它还负责把被外部覆盖掉的样式位补回来
        // （窗口 show/hide、最小化还原等 tao 操作都会整样式重写 `GWL_EXSTYLE`）。
        if !st.options.enabled {
            stop_tracker_locked(&mut st);
            return;
        }
        if let Some(existing) = &st.tracker_stop {
            if !existing.load(Ordering::Acquire) {
                return;
            }
        }
        let flag = Arc::new(AtomicBool::new(false));
        st.tracker_stop = Some(flag.clone());
        flag
    };

    let app_handle = app.clone();
    let thread_flag = stop_flag.clone();
    std::thread::Builder::new()
        .name("obsyc-window-pin".into())
        .spawn(move || {
            #[cfg(windows)]
            let mut z_order = super::overlay::z_order::Tracker::default();

            while !thread_flag.load(Ordering::Acquire) {
                let Some(window) = app_handle.get_webview_window(MAIN_WINDOW_LABEL) else {
                    break;
                };

                let (enabled, click_through, opacity) = {
                    let st = lock_pin_state();
                    (
                        st.options.enabled,
                        st.options.click_through,
                        st.options.opacity,
                    )
                };
                if !enabled {
                    break;
                }

                // 按住 Alt 时临时恢复交互，让用户能把窗口拖开、调透明度或取消置顶；
                // 松手后立刻回到穿透状态，保证点击始终落在下面的游戏上。
                let ignore =
                    click_through && CLICK_THROUGH_SUPPORTED && !win32_pin::is_alt_pressed();

                // 幂等：样式位没漂移时只做一次廉价的 alpha 重设，不写样式、不刷框架，
                // 因此不会产生闪烁；一旦被外部覆盖，这里会立刻把两位补回去。
                win32_pin::apply_appearance(&window, ignore, opacity);

                // 任务启动或焦点切回游戏时，若游戏窗口抢占或残留置顶层级，自动无激活恢复主窗口置顶 (#594)。
                #[cfg(windows)]
                if !thread_flag.load(Ordering::Acquire) {
                    z_order.update(&window, true);
                }

                std::thread::sleep(Duration::from_millis(TRACKER_POLL_MS));
            }

            // 退出时清理自身标志；若已被新线程接管或配置已重新启用置顶，则跳过兜底清理，
            // 避免快速「取消置顶 → 再置顶」时旧线程把刚恢复的置顶位与样式冲掉。
            let superseded = {
                let mut st = lock_pin_state();
                finish_tracker_locked(&mut st, &thread_flag)
            };

            // 兜底解除穿透与置顶，避免窗口被永久锁死或与取消置顶产生竞态（取消置顶、窗口销毁时都走这里）。
            if !superseded {
                if let Some(window) = app_handle.get_webview_window(MAIN_WINDOW_LABEL) {
                    win32_pin::apply_appearance(&window, false, MAX_OPACITY);
                    #[cfg(windows)]
                    win32_pin::set_topmost(&window, false);
                }
            }
        })
        .ok();
}

/// 主窗口同步置顶状态、透明度与穿透策略。
#[tauri::command]
pub fn sync_window_pin(app: AppHandle, options: WindowPinOptions) -> Result<(), String> {
    let options = options.normalized();
    // 取消置顶时在锁内提前置位并摘除 tracker_stop，避免跟踪线程在 apply_window_state 解除置顶后再补一轮；
    // 启用时的线程拉起与复用统一交给 ensure_tracker_running。
    // 顺便取出上一次的 `enabled`，用来跳过与置顶无关的重复 Win32 调用。
    let enabled_changed = {
        let mut st = lock_pin_state();
        let changed = st.options.enabled != options.enabled;
        st.options = options;
        if !options.enabled {
            stop_tracker_locked(&mut st);
        }
        changed
    };

    let Some(window) = app.get_webview_window(MAIN_WINDOW_LABEL) else {
        return Ok(());
    };

    apply_window_state(&window, options, enabled_changed);
    ensure_tracker_running(&app);
    Ok(())
}

/// 主窗口销毁/应用退出时复位窗口样式，避免残留置顶或半透明状态。
pub fn reset(app: &AppHandle) {
    {
        let mut st = lock_pin_state();
        stop_tracker_locked(&mut st);
        st.options = WindowPinOptions::default();
    }
    if let Some(window) = app.get_webview_window(MAIN_WINDOW_LABEL) {
        // 退出/销毁时必须无条件重发一次置顶与截屏排除，不能依赖「状态没变就跳过」，
        // 否则会留下一个被排除在截图之外的僵尸窗口。
        apply_window_state(&window, WindowPinOptions::default(), true);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clamps_opacity_into_supported_range() {
        let low = WindowPinOptions {
            enabled: true,
            opacity: 0.05,
            click_through: true,
        }
        .normalized();
        assert!((low.opacity - MIN_OPACITY).abs() < f64::EPSILON);

        let high = WindowPinOptions {
            enabled: true,
            opacity: 4.0,
            click_through: true,
        }
        .normalized();
        assert!((high.opacity - MAX_OPACITY).abs() < f64::EPSILON);
        assert!(high.enabled);
    }

    #[test]
    fn non_finite_opacity_falls_back_to_opaque() {
        let nan = WindowPinOptions {
            enabled: true,
            opacity: f64::NAN,
            click_through: true,
        }
        .normalized();
        assert!((nan.opacity - MAX_OPACITY).abs() < f64::EPSILON);
    }

    #[test]
    fn default_state_is_unpinned_and_opaque() {
        // 冷启动时未置顶，即使有保存的不透明度偏好，窗口也应完全不透明。
        let default = WindowPinOptions::default();
        assert!(!default.enabled);
        assert!((default.opacity - MAX_OPACITY).abs() < f64::EPSILON);
        assert!(!default.click_through);
    }

    #[test]
    fn desired_bits_cover_every_combination() {
        // 穿透 + 100%：必须两位都在。命中测试只在分层窗口上认 TRANSPARENT，
        // 少挂 LAYERED 就是「透明度 100% 时穿透失效」那个 bug。
        assert_eq!(
            desired_ex_bits(true, 1.0),
            WS_EX_TRANSPARENT | WS_EX_LAYERED
        );
        // 穿透 + 半透明：两位都要
        assert_eq!(
            desired_ex_bits(true, 0.8),
            WS_EX_TRANSPARENT | WS_EX_LAYERED
        );
        // 半透明但不穿透
        assert_eq!(desired_ex_bits(false, 0.8), WS_EX_LAYERED);
        // 什么都不开：两位都不能留，窗口样式保持出厂状态
        assert_eq!(desired_ex_bits(false, 1.0), 0);
    }

    #[test]
    fn layered_is_kept_whenever_click_through_is_on() {
        // 100% 且不穿透时才摘掉 LAYERED，避免 WebView2 白白走 DWM 的 alpha 合成路径。
        assert_eq!(desired_ex_bits(false, 1.0) & WS_EX_LAYERED, 0);
        assert_eq!(desired_ex_bits(false, 0.999) & WS_EX_LAYERED, 0);
        assert_ne!(desired_ex_bits(false, 0.99) & WS_EX_LAYERED, 0);
        // 只要开了穿透，LAYERED 必须跟着走，否则穿透位形同虚设。
        assert_ne!(desired_ex_bits(true, 1.0) & WS_EX_LAYERED, 0);
    }

    #[test]
    fn alpha_byte_maps_and_clamps() {
        assert_eq!(alpha_byte(1.0), 255);
        assert_eq!(alpha_byte(0.8), 204);
        assert_eq!(alpha_byte(0.0), 0);
        // 越界值不能变成负数或溢出
        assert_eq!(alpha_byte(-3.0), 0);
        assert_eq!(alpha_byte(9.0), 255);
    }

    #[test]
    fn tracker_exit_skips_cleanup_when_re_enabled_before_new_tracker_registers() {
        let old_flag = Arc::new(AtomicBool::new(false));
        let mut st = PinState {
            options: WindowPinOptions {
                enabled: true,
                opacity: 0.8,
                click_through: true,
            },
            tracker_stop: Some(old_flag.clone()),
        };

        // 取消置顶后正常退出：允许执行兜底清理，并清空标志。
        st.options.enabled = false;
        stop_tracker_locked(&mut st);
        assert!(old_flag.load(Ordering::Acquire));
        assert!(!finish_tracker_locked(&mut st, &old_flag));
        assert!(st.tracker_stop.is_none());

        // 快速「取消置顶 → 重新置顶」：新调用已将 enabled 设为 true，尚未登记新 tracker_stop，
        // 旧线程退出必须判定为 superseded，跳过兜底清理。
        st.options.enabled = true;
        assert!(finish_tracker_locked(&mut st, &old_flag));
        assert!(st.tracker_stop.is_none());

        // 新线程已登记新的 tracker_stop：旧线程退出不得覆盖新标志且必须跳过清理。
        let new_flag = Arc::new(AtomicBool::new(false));
        st.tracker_stop = Some(new_flag.clone());
        assert!(finish_tracker_locked(&mut st, &old_flag));
        assert!(st
            .tracker_stop
            .as_ref()
            .is_some_and(|cur| Arc::ptr_eq(cur, &new_flag)));
    }
}

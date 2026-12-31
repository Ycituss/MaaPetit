//! Tauri v2 小地图独立窗口（悬浮穿透 / 独立可截屏窗口双模式）、防截图保护切换、
//! 截图保存、原子覆写回写与轻量 `minimap_state.json` 轮询推送。
use super::minimap_logic::{
    default_overrides_value, normalize_window_mode, validate_png_data_url, DEFAULT_H, DEFAULT_W,
    FALLBACK_MARGIN, MAX_SIZE, MIN_SIZE,
};
pub use super::minimap_logic::{
    clamp_rect_to_monitors, merge_overrides_json, validate_island_id, MinimapOverridesPatch,
    MinimapSyncedSettings, MonitorRect, WindowRect,
};
use obsyc_storage::{get_app_data_dir, write_atomic};
use base64::{engine::general_purpose::STANDARD as BASE64, Engine as _};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};
use tauri::{
    AppHandle, Emitter, LogicalPosition, LogicalSize, Manager, State, WebviewUrl, WebviewWindow,
    WebviewWindowBuilder,
};

pub const MINIMAP_WINDOW_LABEL: &str = "minimap";
const MAX_PANO_BYTES: u64 = 64 * 1024 * 1024;
const MAX_JSON_BYTES: u64 = 8 * 1024 * 1024;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IslandSummary {
    pub island_id: String,
    pub planet_name: String,
    pub pano_w: u32,
    pub pano_h: u32,
    pub tile_px: f64,
    pub tree_count: usize,
    pub fruit_count: usize,
    pub plain_count: usize,
    pub updated_at: String,
}

#[derive(Debug)]
struct MinimapInner {
    edit_mode: bool,
    pinned_open: bool,
    auto_show: bool,
    last_geom: Option<WindowRect>,
    opacity: f64,
    view_mode: String,
    zoom: f64,
    language: Option<String>,
    window_mode: String,
    allow_capture: bool,
}

impl Default for MinimapInner {
    fn default() -> Self {
        Self {
            edit_mode: false,
            pinned_open: false,
            auto_show: false,
            last_geom: None,
            opacity: 0.88,
            view_mode: "follow".to_string(),
            zoom: 1.5,
            language: None,
            window_mode: "overlay".to_string(),
            allow_capture: false,
        }
    }
}

/// 托管于 Tauri 的悬浮小地图状态；轮询协程由 `watcher_started` 保证全局单实例。
#[derive(Debug, Default)]
pub struct MinimapState {
    inner: Mutex<MinimapInner>,
    watcher_started: AtomicBool,
    watcher_rescan: AtomicBool,
    /// 主窗口真正退出时置位：立刻销毁悬浮窗，并阻止轮询协程把它再次建出来。
    app_exiting: AtomicBool,
}

fn lock_inner(state: &MinimapState) -> std::sync::MutexGuard<'_, MinimapInner> {
    state.inner.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn islands_root_dir() -> Result<PathBuf, String> {
    Ok(get_app_data_dir()?.join("cache").join("islands"))
}

fn state_json_path() -> Result<PathBuf, String> {
    Ok(get_app_data_dir()?.join("cache").join("runtime").join("minimap_state.json"))
}

fn resolve_island_dir(id: &str) -> Result<PathBuf, String> {
    let valid = validate_island_id(id)?;
    let root = islands_root_dir()?;
    let target = root.join(&valid);
    if root.exists() && target.exists() {
        let c_root = std::fs::canonicalize(&root).map_err(|e| format!("无法解析缓存根目录: {e}"))?;
        let c_target = std::fs::canonicalize(&target).map_err(|e| format!("无法解析岛屿目录: {e}"))?;
        if !c_target.starts_with(&c_root) {
            return Err("拒绝越界访问岛屿缓存目录。".into());
        }
    }
    Ok(target)
}

fn read_json_limited(path: &Path) -> Result<Option<Value>, String> {
    if !path.is_file() {
        return Ok(None);
    }
    let meta = std::fs::metadata(path).map_err(|e| format!("读取文件元信息失败: {e}"))?;
    if meta.len() > MAX_JSON_BYTES {
        return Err("JSON 文件体积超过安全上限。".into());
    }
    let text = std::fs::read_to_string(path).map_err(|e| format!("读取 JSON 失败: {e}"))?;
    serde_json::from_str::<Value>(text.trim_start_matches('\u{feff}'))
        .map(Some)
        .map_err(|e| format!("解析 JSON 失败: {e}"))
}

fn collect_monitors(app: &AppHandle) -> Vec<MonitorRect> {
    let primary_name = app.primary_monitor().ok().flatten().and_then(|m| m.name().cloned());
    let Ok(list) = app.available_monitors() else { return Vec::new() };
    list.into_iter()
        .map(|m| {
            let sf = m.scale_factor().max(0.5);
            let wa = m.work_area();
            let is_primary = primary_name.as_ref().is_some_and(|pn| m.name().is_some_and(|n| n == pn));
            MonitorRect {
                x: wa.position.x as f64 / sf, y: wa.position.y as f64 / sf,
                width: wa.size.width as f64 / sf, height: wa.size.height as f64 / sf,
                is_primary,
            }
        })
        .collect()
}

fn apply_capture_protection(window: &WebviewWindow, protect: bool) {
    if let Err(err) = window.set_content_protected(protect) {
        log::warn!("set_content_protected(protect={}) failed: {}", protect, err);
    }
    #[cfg(target_os = "windows")]
    {
        match window.hwnd() {
            Ok(raw) => {
                let hwnd = unsafe { winsafe::HWND::from_ptr(raw.0) };
                let affinity = if protect {
                    winsafe::co::WDA::EXCLUDEFROMCAPTURE
                } else {
                    winsafe::co::WDA::NONE
                };
                if let Err(err) = hwnd.SetWindowDisplayAffinity(affinity) {
                    log::warn!("SetWindowDisplayAffinity(protect={}) failed: {}", protect, err);
                }
            }
            Err(err) => log::warn!("Unable to read minimap HWND for capture protection: {}", err),
        }
    }
}

fn apply_window_appearance(window: &WebviewWindow, window_mode: &str, edit_mode: bool, allow_capture: bool) {
    if window_mode == "windowed" {
        let _ = window.set_decorations(true);
        let _ = window.set_skip_taskbar(false);
        let _ = window.set_always_on_top(false);
        let _ = window.set_ignore_cursor_events(false);
        apply_capture_protection(window, false);
    } else {
        let _ = window.set_decorations(false);
        let _ = window.set_skip_taskbar(true);
        let _ = window.set_always_on_top(true);
        let _ = window.set_ignore_cursor_events(!edit_mode);
        apply_capture_protection(window, !allow_capture);
    }
}

fn ensure_minimap_window(app: &AppHandle, state: &Arc<MinimapState>, geom: Option<WindowRect>) -> Result<WebviewWindow, String> {
    if state.app_exiting.load(Ordering::SeqCst) {
        return Err("应用正在退出，不再创建悬浮小地图窗口".into());
    }
    let monitors = collect_monitors(app);
    let (desired, window_mode, edit_mode, allow_capture) = {
        let g = lock_inner(state);
        let d = geom
            .or(g.last_geom)
            .unwrap_or(WindowRect { x: f64::NAN, y: f64::NAN, width: DEFAULT_W, height: DEFAULT_H });
        (d, g.window_mode.clone(), g.edit_mode, g.allow_capture)
    };
    let clamped = clamp_rect_to_monitors(desired, &monitors);
    lock_inner(state).last_geom = Some(clamped);

    if let Some(win) = app.get_webview_window(MINIMAP_WINDOW_LABEL) {
        if geom.is_some() {
            let _ = win.set_size(LogicalSize::new(clamped.width, clamped.height));
            let _ = win.set_position(LogicalPosition::new(clamped.x, clamped.y));
        }
        apply_window_appearance(&win, &window_mode, edit_mode, allow_capture);
        return Ok(win);
    }

    let is_windowed = window_mode == "windowed";
    #[cfg_attr(target_os = "macos", allow(unused_mut))]
    let mut builder = WebviewWindowBuilder::new(app, MINIMAP_WINDOW_LABEL, WebviewUrl::App("index.html?window=minimap".into()))
        .title("Obsyc Minimap")
        .decorations(is_windowed)
        .always_on_top(!is_windowed)
        .skip_taskbar(!is_windowed)
        .shadow(is_windowed)
        .resizable(true)
        .visible(false)
        .focused(false)
        .content_protected(!is_windowed && !allow_capture)
        .inner_size(clamped.width, clamped.height)
        .position(clamped.x, clamped.y);

    #[cfg(not(target_os = "macos"))]
    {
        builder = builder.transparent(true);
    }

    #[cfg(target_os = "windows")]
    if let Some(data_dir) = obsyc_core::webview_data_dir() {
        log::info!("创建悬浮小地图窗口: rect=({:.1}, {:.1}, {:.1}x{:.1}), mode={}, data_dir={}", clamped.x, clamped.y, clamped.width, clamped.height, window_mode, data_dir.display());
        builder = builder.data_directory(data_dir.to_path_buf());
    }

    let win = builder.build().map_err(|e| {
        let msg = format!("创建悬浮小地图窗口失败: {e}");
        log::error!("{}", msg);
        msg
    })?;
    // 建窗期间主窗口可能已被销毁：二次检查，避免留下孤儿 WebView 阻止进程退出。
    if state.app_exiting.load(Ordering::SeqCst) {
        let _ = win.destroy();
        return Err("应用正在退出，已撤销新建的悬浮小地图窗口".into());
    }
    apply_window_appearance(&win, &window_mode, edit_mode, allow_capture);

    let app_cb = app.clone();
    let state_cb = Arc::clone(state);
    let win_cb = win.clone();
    win.on_window_event(move |event| {
        if let tauri::WindowEvent::CloseRequested { api, .. } = event {
            // 仅隐藏窗口而不销毁 WebView，保证后台定位照常运行且可瞬时重开。
            api.prevent_close();
            let is_win = {
                let mut guard = lock_inner(&state_cb);
                guard.pinned_open = false;
                guard.edit_mode = false;
                guard.window_mode == "windowed"
            };
            if !is_win {
                let _ = win_cb.set_ignore_cursor_events(true);
            }
            let _ = win_cb.hide();
            let _ = app_cb.emit_to("main", "minimap:visibility", false);
            let _ = app_cb.emit_to("main", "minimap:edit-mode", false);
        }
    });
    Ok(win)
}

/// 启动全局唯一的轻量状态文件轮询协程（~100ms 仅检查 `modified + len`，空闲关闭零读盘）。
pub fn ensure_watcher_started(app: &AppHandle, state: &Arc<MinimapState>) {
    if state.app_exiting.load(Ordering::SeqCst) {
        return;
    }
    if state.watcher_started.compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst).is_err() {
        return;
    }
    let app_h = app.clone();
    let st = Arc::clone(state);
    tauri::async_runtime::spawn(async move {
        let mut last_sig: Option<(Option<SystemTime>, u64)> = None;
        let mut last_err_log: Option<Instant> = None;
        let warn_throttled = |slot: &mut Option<Instant>, msg: String| {
            let now = Instant::now();
            if slot.is_none_or(|prev| now.duration_since(prev) >= Duration::from_secs(30)) {
                *slot = Some(now);
                log::warn!("{}", msg);
            }
        };
        loop {
            tokio::time::sleep(Duration::from_millis(100)).await;
            if st.app_exiting.load(Ordering::SeqCst) {
                break;
            }
            let (auto_show, pinned, edit_mode, window_mode, allow_capture) = {
                let g = lock_inner(&st);
                (g.auto_show, g.pinned_open, g.edit_mode, g.window_mode.clone(), g.allow_capture)
            };
            let visible = app_h.get_webview_window(MINIMAP_WINDOW_LABEL).and_then(|w| w.is_visible().ok()).unwrap_or(false);
            if !visible && !auto_show {
                continue;
            }
            let Ok(path) = state_json_path() else { continue };
            if st.watcher_rescan.swap(false, Ordering::SeqCst) {
                last_sig = None;
            }
            let Ok(meta) = std::fs::metadata(&path) else { continue };
            let sig = (meta.modified().ok(), meta.len());
            if last_sig == Some(sig) {
                continue;
            }
            let Ok(Some(val)) = read_json_limited(&path) else { continue };

            let active = val.get("active").and_then(Value::as_bool).unwrap_or(false);
            let mut commit_sig = true;
            if active && auto_show && !visible {
                match ensure_minimap_window(&app_h, &st, None) {
                    Ok(win) => {
                        apply_window_appearance(&win, &window_mode, edit_mode, allow_capture);
                        if let Err(err) = win.show() {
                            commit_sig = false;
                            warn_throttled(&mut last_err_log, format!("自动弹出悬浮小地图 show 失败: {err}"));
                        } else {
                            apply_window_appearance(&win, &window_mode, edit_mode, allow_capture);
                            let _ = app_h.emit_to("main", "minimap:visibility", true);
                            log::info!("检测到小地图任务激活，autoShow 自动弹出悬浮小地图");
                        }
                    }
                    Err(err) => {
                        commit_sig = false;
                        warn_throttled(&mut last_err_log, format!("自动弹出悬浮小地图建窗失败: {err}"));
                    }
                }
            } else if !active && visible && !pinned && !edit_mode {
                if let Some(win) = app_h.get_webview_window(MINIMAP_WINDOW_LABEL) {
                    log::info!("小地图任务已结束且窗口未固定，autoShow 自动隐藏悬浮小地图");
                    let _ = win.hide();
                    let _ = app_h.emit_to("main", "minimap:visibility", false);
                }
            }
            if commit_sig {
                last_sig = Some(sig);
            }
            let _ = app_h.emit_to(MINIMAP_WINDOW_LABEL, "minimap:state", &val);
        }
    });
}

/// 打开或显示悬浮小地图（`async fn` 避免 Tauri v2 Windows 同步 command 在主线程内建 WebView2 死锁）。
#[tauri::command]
pub async fn open_minimap_window(
    app: AppHandle, state: State<'_, Arc<MinimapState>>,
    x: Option<f64>, y: Option<f64>, width: Option<f64>, height: Option<f64>, edit_mode: Option<bool>,
) -> Result<WindowRect, String> {
    log::info!("open_minimap_window invoked (edit_mode={:?}, geom=({:?},{:?},{:?},{:?}))", edit_mode, x, y, width, height);
    ensure_watcher_started(&app, state.inner());
    let geom = match (x, y, width, height) {
        (None, None, None, None) => None,
        _ => Some(WindowRect { x: x.unwrap_or(f64::NAN), y: y.unwrap_or(f64::NAN), width: width.unwrap_or(DEFAULT_W), height: height.unwrap_or(DEFAULT_H) }),
    };
    let win = ensure_minimap_window(&app, state.inner(), geom)?;
    let (editing, window_mode, allow_capture) = {
        let mut g = lock_inner(state.inner());
        g.pinned_open = true;
        if let Some(em) = edit_mode { g.edit_mode = em; }
        (g.edit_mode, g.window_mode.clone(), g.allow_capture)
    };
    apply_window_appearance(&win, &window_mode, editing, allow_capture);
    win.show().map_err(|e| {
        let msg = format!("显示悬浮小地图失败: {e}");
        log::error!("{}", msg);
        msg
    })?;
    // 在 show() 之后再次复核外观与截屏亲和度，避免系统建窗首帧重置属性。
    apply_window_appearance(&win, &window_mode, editing, allow_capture);
    let _ = app.emit_to("main", "minimap:visibility", true);
    let _ = app.emit_to("main", "minimap:edit-mode", editing);
    let _ = app.emit_to(MINIMAP_WINDOW_LABEL, "minimap:edit-mode", editing);
    let rect = lock_inner(state.inner()).last_geom.unwrap_or(WindowRect { x: FALLBACK_MARGIN, y: FALLBACK_MARGIN, width: DEFAULT_W, height: DEFAULT_H });
    log::info!("悬浮小地图已显示: rect=({:.1}, {:.1}, {:.1}x{:.1}), mode={}, allow_capture={}, editing={}", rect.x, rect.y, rect.width, rect.height, window_mode, allow_capture, editing);
    Ok(rect)
}

#[tauri::command]
pub async fn close_minimap_window(app: AppHandle, state: State<'_, Arc<MinimapState>>) -> Result<(), String> {
    let is_win = {
        let mut g = lock_inner(state.inner());
        g.pinned_open = false;
        g.edit_mode = false;
        g.window_mode == "windowed"
    };
    if let Some(win) = app.get_webview_window(MINIMAP_WINDOW_LABEL) {
        if !is_win {
            let _ = win.set_ignore_cursor_events(true);
        }
        if let Err(err) = win.hide() {
            log::warn!("隐藏悬浮小地图失败: {}", err);
        }
    }
    let _ = app.emit_to("main", "minimap:visibility", false);
    let _ = app.emit_to("main", "minimap:edit-mode", false);
    let _ = app.emit_to(MINIMAP_WINDOW_LABEL, "minimap:edit-mode", false);
    log::info!("悬浮小地图已隐藏");
    Ok(())
}

/// 主窗口真正销毁或应用退出时彻底销毁悬浮窗。
///
/// `close_minimap_window` 只隐藏窗口以保留后台状态；这里必须 `destroy()`，否则残留的
/// WebView 会让进程继续存活、托盘图标无法随主窗口消失，且「显示主窗口」因 main 已销毁而失效。
/// 「关闭时最小化到托盘」只 hide 主窗口、不触发 `Destroyed`，因此不会走到这里。
pub fn shutdown(app: &AppHandle) {
    if let Some(state) = app.try_state::<Arc<MinimapState>>() {
        state.app_exiting.store(true, Ordering::SeqCst);
        {
            let mut g = lock_inner(state.inner());
            g.pinned_open = false;
            g.edit_mode = false;
        }
    }
    if let Some(win) = app.get_webview_window(MINIMAP_WINDOW_LABEL) {
        if let Err(err) = win.destroy() {
            log::warn!("退出时销毁悬浮小地图失败: {}", err);
        }
    }
}

/// 切换编辑/穿透态（`async fn` 避免首次按全局热键建窗时在 Windows 主线程死锁）。
#[tauri::command]
pub async fn set_minimap_edit_mode(app: AppHandle, state: State<'_, Arc<MinimapState>>, editing: bool) -> Result<bool, String> {
    log::info!("set_minimap_edit_mode invoked (editing={})", editing);
    if editing {
        ensure_watcher_started(&app, state.inner());
        let was_visible = app
            .get_webview_window(MINIMAP_WINDOW_LABEL)
            .and_then(|w| w.is_visible().ok())
            .unwrap_or(false);
        // 首次直接按全局热键进入编辑态时按持久化几何自动建窗并显示，避免静默无响应。
        let win = ensure_minimap_window(&app, state.inner(), None)?;
        let (window_mode, allow_capture) = {
            let mut g = lock_inner(state.inner());
            g.edit_mode = true;
            g.pinned_open = true;
            (g.window_mode.clone(), g.allow_capture)
        };
        apply_window_appearance(&win, &window_mode, true, allow_capture);
        win.show().map_err(|e| {
            let msg = format!("显示悬浮小地图失败: {e}");
            log::error!("{}", msg);
            msg
        })?;
        apply_window_appearance(&win, &window_mode, true, allow_capture);
        let _ = win.set_focus();
        if !was_visible {
            let _ = app.emit_to("main", "minimap:visibility", true);
        }
    } else {
        let (window_mode, allow_capture) = {
            let mut g = lock_inner(state.inner());
            g.edit_mode = false;
            (g.window_mode.clone(), g.allow_capture)
        };
        if let Some(win) = app.get_webview_window(MINIMAP_WINDOW_LABEL) {
            apply_window_appearance(&win, &window_mode, false, allow_capture);
        }
    }
    let _ = app.emit_to("main", "minimap:edit-mode", editing);
    let _ = app.emit_to(MINIMAP_WINDOW_LABEL, "minimap:edit-mode", editing);
    Ok(editing)
}

#[tauri::command]
pub async fn set_minimap_window_mode(
    app: AppHandle,
    state: State<'_, Arc<MinimapState>>,
    window_mode: String,
) -> Result<String, String> {
    let mode = normalize_window_mode(&window_mode)?;
    let is_vis = app
        .get_webview_window(MINIMAP_WINDOW_LABEL)
        .and_then(|w| w.is_visible().ok())
        .unwrap_or(false);
    let (edit_mode, allow_capture, cfg) = {
        let mut g = lock_inner(state.inner());
        g.window_mode = mode.clone();
        if is_vis {
            g.pinned_open = true;
        }
        let cfg = json!({
            "opacity": g.opacity, "viewMode": g.view_mode, "zoom": g.zoom,
            "language": g.language, "windowMode": g.window_mode, "allowCapture": g.allow_capture,
        });
        (g.edit_mode, g.allow_capture, cfg)
    };
    if let Some(win) = app.get_webview_window(MINIMAP_WINDOW_LABEL) {
        apply_window_appearance(&win, &mode, edit_mode, allow_capture);
    }
    let _ = app.emit_to(MINIMAP_WINDOW_LABEL, "minimap:config", cfg);
    let _ = app.emit_to("main", "minimap:prefs-changed", json!({ "windowMode": mode }));
    log::info!("小地图窗口模式已切换: {}", mode);
    Ok(mode)
}

#[tauri::command]
pub async fn set_minimap_allow_capture(
    app: AppHandle,
    state: State<'_, Arc<MinimapState>>,
    allow_capture: bool,
) -> Result<bool, String> {
    let (window_mode, edit_mode, cfg) = {
        let mut g = lock_inner(state.inner());
        g.allow_capture = allow_capture;
        let cfg = json!({
            "opacity": g.opacity, "viewMode": g.view_mode, "zoom": g.zoom,
            "language": g.language, "windowMode": g.window_mode, "allowCapture": g.allow_capture,
        });
        (g.window_mode.clone(), g.edit_mode, cfg)
    };
    if let Some(win) = app.get_webview_window(MINIMAP_WINDOW_LABEL) {
        apply_window_appearance(&win, &window_mode, edit_mode, allow_capture);
    }
    let _ = app.emit_to(MINIMAP_WINDOW_LABEL, "minimap:config", cfg);
    let _ = app.emit_to("main", "minimap:prefs-changed", json!({ "allowCapture": allow_capture }));
    log::info!("小地图截屏允许状态已切换: {}", allow_capture);
    Ok(allow_capture)
}

#[tauri::command]
pub fn save_minimap_screenshot(data_url: String) -> Result<String, String> {
    let payload = validate_png_data_url(&data_url, MAX_PANO_BYTES as usize)?;
    let bytes = BASE64
        .decode(payload.as_bytes())
        .map_err(|e| format!("解码截图 Base64 失败: {e}"))?;
    if bytes.len() < 8 || bytes.len() > MAX_PANO_BYTES as usize || &bytes[..8] != b"\x89PNG\r\n\x1a\n" {
        return Err("截图数据不是合法的 PNG 文件或体积超限。".to_string());
    }
    let dir = get_app_data_dir()?.join("cache").join("runtime");
    std::fs::create_dir_all(&dir).map_err(|e| format!("创建截图输出目录失败: {e}"))?;
    let unix_ms = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis();
    let out_path = dir.join(format!("minimap_capture_{unix_ms}.png"));
    write_atomic(&out_path, &bytes).map_err(|e| format!("原子写入截图失败: {e}"))?;
    let rendered = out_path.to_string_lossy().into_owned();
    log::info!("已保存小地图截图: {} ({} bytes)", rendered, bytes.len());
    Ok(rendered)
}

#[tauri::command]
pub fn get_minimap_edit_mode(state: State<'_, Arc<MinimapState>>) -> bool {
    lock_inner(state.inner()).edit_mode
}

#[tauri::command]
pub fn get_minimap_visible(app: AppHandle) -> bool {
    app.get_webview_window(MINIMAP_WINDOW_LABEL)
        .and_then(|w| w.is_visible().ok())
        .unwrap_or(false)
}

/// 同步主窗/子窗偏好与窗口几何到 Rust 权威状态，跨独立 WebView2 data_directory 共享并防事件乒乓。
#[tauri::command]
pub fn sync_minimap_settings(
    app: AppHandle,
    state: State<'_, Arc<MinimapState>>,
    settings: MinimapSyncedSettings,
    broadcast: Option<bool>,
) -> Result<(), String> {
    let (start_watcher, payload, appearance_update) = {
        let mut g = lock_inner(state.inner());
        let mut visual_changed = false;
        if let Some(enabled) = settings.auto_show {
            g.auto_show = enabled;
        }
        if settings.x.is_some() || settings.y.is_some() || settings.width.is_some() || settings.height.is_some() {
            let cur = g.last_geom.unwrap_or(WindowRect { x: f64::NAN, y: f64::NAN, width: DEFAULT_W, height: DEFAULT_H });
            g.last_geom = Some(WindowRect {
                x: settings.x.filter(|v| v.is_finite()).unwrap_or(cur.x),
                y: settings.y.filter(|v| v.is_finite()).unwrap_or(cur.y),
                width: settings.width.filter(|v| v.is_finite()).unwrap_or(cur.width).clamp(MIN_SIZE, MAX_SIZE),
                height: settings.height.filter(|v| v.is_finite()).unwrap_or(cur.height).clamp(MIN_SIZE, MAX_SIZE),
            });
        }
        if let Some(op) = settings.opacity.filter(|v| v.is_finite()).map(|v| v.clamp(0.30, 1.0)) {
            if (op - g.opacity).abs() > 1e-4 { g.opacity = op; visual_changed = true; }
        }
        if let Some(vm) = settings.view_mode.as_deref().filter(|m| *m == "follow" || *m == "overview") {
            if g.view_mode != vm { g.view_mode = vm.to_string(); visual_changed = true; }
        }
        if let Some(z) = settings.zoom.filter(|v| v.is_finite()).map(|v| v.clamp(0.75, 3.0)) {
            if (z - g.zoom).abs() > 1e-4 { g.zoom = z; visual_changed = true; }
        }
        if let Some(lang) = settings.language.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            if g.language.as_deref() != Some(lang) { g.language = Some(lang.to_string()); visual_changed = true; }
        }
        let mut appearance_changed = false;
        if let Some(wm_raw) = settings.window_mode.as_deref() {
            if let Ok(wm) = normalize_window_mode(wm_raw) {
                if g.window_mode != wm { g.window_mode = wm; visual_changed = true; appearance_changed = true; }
            }
        }
        if let Some(ac) = settings.allow_capture {
            if g.allow_capture != ac { g.allow_capture = ac; visual_changed = true; appearance_changed = true; }
        }
        let cfg = if broadcast.unwrap_or(true) && visual_changed {
            Some(json!({
                "opacity": g.opacity, "viewMode": g.view_mode, "zoom": g.zoom, "language": g.language,
                "windowMode": g.window_mode, "allowCapture": g.allow_capture,
            }))
        } else {
            None
        };
        let app_tuple = if appearance_changed {
            Some((g.window_mode.clone(), g.edit_mode, g.allow_capture))
        } else {
            None
        };
        (g.auto_show, cfg, app_tuple)
    };
    if start_watcher {
        state.inner().watcher_rescan.store(true, Ordering::SeqCst);
        ensure_watcher_started(&app, state.inner());
    }
    if let Some((wm, em, ac)) = appearance_update {
        if let Some(win) = app.get_webview_window(MINIMAP_WINDOW_LABEL) {
            apply_window_appearance(&win, &wm, em, ac);
        }
    }
    if let Some(cfg) = payload {
        if app.get_webview_window(MINIMAP_WINDOW_LABEL).is_some() {
            let _ = app.emit_to(MINIMAP_WINDOW_LABEL, "minimap:config", cfg);
        }
    }
    Ok(())
}

/// 供独立 WebView2 悬浮窗启动时主动拉取主窗同步的语言、外观与几何偏好，消除建窗事件竞态。
#[tauri::command]
pub fn get_minimap_settings(state: State<'_, Arc<MinimapState>>) -> MinimapSyncedSettings {
    let g = lock_inner(state.inner());
    MinimapSyncedSettings {
        auto_show: Some(g.auto_show),
        x: g.last_geom.map(|r| r.x).filter(|v| v.is_finite()),
        y: g.last_geom.map(|r| r.y).filter(|v| v.is_finite()),
        width: g.last_geom.map(|r| r.width).filter(|v| v.is_finite()),
        height: g.last_geom.map(|r| r.height).filter(|v| v.is_finite()),
        opacity: Some(g.opacity),
        view_mode: Some(g.view_mode.clone()),
        zoom: Some(g.zoom),
        language: g.language.clone(),
        window_mode: Some(g.window_mode.clone()),
        allow_capture: Some(g.allow_capture),
    }
}

#[tauri::command]
pub fn set_minimap_auto_show(app: AppHandle, state: State<'_, Arc<MinimapState>>, enabled: bool) -> Result<(), String> {
    lock_inner(state.inner()).auto_show = enabled;
    if enabled {
        state.inner().watcher_rescan.store(true, Ordering::SeqCst);
        ensure_watcher_started(&app, state.inner());
    }
    Ok(())
}

#[tauri::command]
pub fn get_minimap_snapshot() -> Result<Option<Value>, String> {
    read_json_limited(&state_json_path()?)
}

#[tauri::command]
pub fn list_cached_islands() -> Result<Vec<IslandSummary>, String> {
    let root = islands_root_dir()?;
    if !root.is_dir() {
        return Ok(Vec::new());
    }
    let mut items = Vec::new();
    for entry in std::fs::read_dir(&root).map_err(|e| format!("读取岛屿缓存目录失败: {e}"))?.flatten() {
        let dir = entry.path();
        if !dir.is_dir() { continue; }
        let Some(name) = dir.file_name().and_then(|n| n.to_str()) else { continue };
        if validate_island_id(name).is_err() { continue; }
        let Ok(Some(meta)) = read_json_limited(&dir.join("pano_meta.json")) else { continue };
        let obj = read_json_limited(&dir.join("objects.json")).ok().flatten();
        let (mut total, mut fruit, mut plain) = (0usize, 0usize, 0usize);
        if let Some(arr) = obj.as_ref().and_then(|v| v.get("trees")).and_then(Value::as_array) {
            for t in arr {
                if t.get("removed").and_then(Value::as_bool).unwrap_or(false) { continue; }
                total += 1;
                if t.get("species").and_then(Value::as_str) == Some("fruit") { fruit += 1; } else { plain += 1; }
            }
        }
        let res_px = meta
            .get("tile_px")
            .and_then(Value::as_f64)
            .or_else(|| meta.get("grid_resolution_px").and_then(Value::as_f64))
            .unwrap_or(10.0);
        let cg = meta.get("chunk_grid");
        let inferred_w = cg
            .and_then(|g| g.get("cells_x"))
            .and_then(Value::as_u64)
            .map(|cx| (cx as f64 * res_px).round() as u32)
            .filter(|v| *v > 0);
        let inferred_h = cg
            .and_then(|g| g.get("cells_y"))
            .and_then(Value::as_u64)
            .map(|cy| (cy as f64 * res_px).round() as u32)
            .filter(|v| *v > 0);
        let pano_w = meta
            .get("pano_w")
            .and_then(Value::as_u64)
            .map(|v| v as u32)
            .filter(|v| *v > 0)
            .or(inferred_w)
            .or_else(|| meta.get("canvas_w").and_then(Value::as_u64).map(|v| v as u32))
            .unwrap_or(0);
        let pano_h = meta
            .get("pano_h")
            .and_then(Value::as_u64)
            .map(|v| v as u32)
            .filter(|v| *v > 0)
            .or(inferred_h)
            .or_else(|| meta.get("canvas_h").and_then(Value::as_u64).map(|v| v as u32))
            .unwrap_or(0);
        items.push(IslandSummary {
            island_id: name.to_string(),
            planet_name: meta.get("planet_name").and_then(Value::as_str).unwrap_or(name).to_string(),
            pano_w,
            pano_h,
            tile_px: res_px,
            tree_count: total, fruit_count: fruit, plain_count: plain,
            updated_at: meta.get("updated_at").or_else(|| meta.get("built_at")).and_then(Value::as_str).unwrap_or("").to_string(),
        });
    }
    items.sort_by(|a, b| b.updated_at.cmp(&a.updated_at).then_with(|| a.island_id.cmp(&b.island_id)));
    Ok(items)
}

#[tauri::command]
pub fn get_minimap_island_objects(island_id: String) -> Result<Value, String> {
    let dir = resolve_island_dir(&island_id)?;
    Ok(read_json_limited(&dir.join("objects.json"))?.unwrap_or_else(|| json!({ "trees": [], "buildings": [] })))
}

#[tauri::command]
pub fn get_minimap_pano_data_url(island_id: String) -> Result<String, String> {
    let dir = resolve_island_dir(&island_id)?;
    let preview = dir.join("pano_preview.jpg");
    let full = dir.join("pano_rect.png");
    let (path, mime) = if preview.is_file() {
        (preview, "image/jpeg")
    } else if full.is_file() {
        (full, "image/png")
    } else {
        return Err("未找到岛屿全景底图 pano_rect.png。".into());
    };
    let meta = std::fs::metadata(&path).map_err(|e| format!("读取底图元信息失败: {e}"))?;
    if meta.len() == 0 || meta.len() > MAX_PANO_BYTES {
        return Err(format!("底图体积非法（上限 {} MiB）。", MAX_PANO_BYTES / (1024 * 1024)));
    }
    let bytes = std::fs::read(&path).map_err(|e| format!("读取底图失败: {e}"))?;
    Ok(format!("data:{mime};base64,{}", BASE64.encode(&bytes)))
}

#[tauri::command]
pub fn get_minimap_overrides(island_id: String) -> Result<Value, String> {
    let path = resolve_island_dir(&island_id)?.join("user_overrides.json");
    Ok(read_json_limited(&path)?.unwrap_or_else(default_overrides_value))
}

#[tauri::command]
pub fn save_minimap_overrides(app: AppHandle, island_id: String, patch: MinimapOverridesPatch) -> Result<Value, String> {
    let dir = resolve_island_dir(&island_id)?;
    if !dir.is_dir() {
        return Err("目标岛屿缓存目录不存在。".into());
    }
    let path = dir.join("user_overrides.json");
    let existing = read_json_limited(&path)?;
    let merged = merge_overrides_json(existing.as_ref(), &patch);
    let mut payload = serde_json::to_string_pretty(&merged).map_err(|e| format!("序列化 overrides 失败: {e}"))?;
    payload.push('\n');
    write_atomic(&path, payload.as_bytes()).map_err(|e| format!("原子写入 user_overrides.json 失败: {e}"))?;
    let _ = app.emit_to(MINIMAP_WINDOW_LABEL, "minimap:overrides-updated", json!({ "island_id": island_id, "overrides": merged }));
    Ok(merged)
}

#[tauri::command]
pub fn request_minimap_navigate(
    app: AppHandle,
    state: State<'_, Arc<MinimapState>>,
    island_id: String,
    x: f64,
    y: f64,
) -> Result<Value, String> {
    let valid_id = validate_island_id(&island_id)?;
    if !x.is_finite() || !y.is_finite() || x < 0.0 || y < 0.0 {
        return Err("目标坐标非法。".into());
    }
    let dir = get_app_data_dir()?.join("cache").join("runtime");
    std::fs::create_dir_all(&dir).map_err(|e| format!("创建运行时缓存目录失败: {e}"))?;
    let seq = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64;
    let payload = json!({
        "seq": seq,
        "island_id": valid_id,
        "x": (x * 100.0).round() / 100.0,
        "y": (y * 100.0).round() / 100.0,
    });
    let mut text = serde_json::to_string_pretty(&payload).map_err(|e| format!("序列化目标坐标失败: {e}"))?;
    text.push('\n');
    let out_path = dir.join("minimap_nav_target.json");
    write_atomic(&out_path, text.as_bytes()).map_err(|e| format!("原子写入定点目标失败: {e}"))?;
    lock_inner(state.inner()).pinned_open = true;
    state.inner().watcher_rescan.store(true, Ordering::SeqCst);
    ensure_watcher_started(&app, state.inner());
    let _ = app.emit_to("main", "minimap:navigate-requested", &payload);
    let _ = app.emit_to(MINIMAP_WINDOW_LABEL, "minimap:navigate-requested", &payload);
    log::info!("已下发小地图定点寻路指令: island={}, xy=({:.1}, {:.1}), seq={}", valid_id, x, y, seq);
    Ok(payload)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_overlay_enables_capture_protection() {
        let inner = MinimapInner::default();
        assert_eq!(inner.window_mode, "overlay");
        assert!(!inner.allow_capture);
    }
}

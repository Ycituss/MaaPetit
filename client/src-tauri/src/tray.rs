use std::path::{Path, PathBuf};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Mutex, OnceLock,
};
use tauri::{
    image::Image,
    menu::{Menu, MenuItem},
    tray::{MouseButton, MouseButtonState, TrayIcon, TrayIconBuilder, TrayIconEvent},
    AppHandle, Emitter, Manager, Wry,
};

/// 全局设置：关闭时是否最小化到托盘
static MINIMIZE_TO_TRAY: AtomicBool = AtomicBool::new(false);

/// 全局托盘图标引用，用于动态更新图标
static TRAY_ICON: OnceLock<Mutex<Option<TrayIcon>>> = OnceLock::new();

/// 设置最小化到托盘选项
pub fn set_minimize_to_tray(enabled: bool) {
    MINIMIZE_TO_TRAY.store(enabled, Ordering::SeqCst);
}

/// 获取最小化到托盘选项
pub fn get_minimize_to_tray() -> bool {
    MINIMIZE_TO_TRAY.load(Ordering::SeqCst)
}

/// 启动和切换界面语言时使用同一组托盘操作。
fn tray_menu(
    app: &AppHandle,
    [show, start, stop, restore, quit]: [&str; 5],
) -> tauri::Result<Menu<Wry>> {
    let menu = Menu::new(app)?;
    for (id, label) in [
        ("show", show),
        ("start", start),
        ("stop", stop),
        ("restore-clicks", restore),
        ("quit", quit),
    ] {
        if id == "restore-clicks" && !cfg!(windows) {
            continue;
        }
        menu.append(&MenuItem::with_id(app, id, label, true, None::<&str>)?)?;
    }
    Ok(menu)
}

/// 初始化系统托盘
pub fn init_tray(app: &AppHandle) -> Result<(), Box<dyn std::error::Error>> {
    let menu = tray_menu(
        app,
        ["显示主窗口", "开始任务", "停止任务", "关闭点击穿透", "退出"],
    )?;

    // 获取图标
    let icon = app
        .default_window_icon()
        .cloned()
        .unwrap_or_else(|| Image::from_bytes(include_bytes!("../icons/icon.png")).unwrap());

    // 创建托盘图标
    let tray = TrayIconBuilder::<Wry>::new()
        .icon(icon)
        .tooltip("Obsyc")
        .menu(&menu)
        .show_menu_on_left_click(false)
        .on_menu_event(|app, event| {
            let id = event.id.as_ref();
            match id {
                "show" => {
                    show_main_window(app);
                }
                "restore-clicks" => {
                    if let Some(window) = app.get_webview_window("main") {
                        let _ = window.emit("tray-restore-clicks", ());
                    }
                    show_main_window(app);
                }
                "start" => {
                    // 发送开始任务事件到前端
                    if let Some(window) = app.get_webview_window("main") {
                        let _ = window.emit("tray-start-tasks", ());
                    }
                }
                "stop" => {
                    // 发送停止任务事件到前端
                    if let Some(window) = app.get_webview_window("main") {
                        let _ = window.emit("tray-stop-tasks", ());
                    }
                }
                "quit" => {
                    // 真正退出应用
                    app.exit(0);
                }
                _ => {}
            }
        })
        .on_tray_icon_event(|tray, event| {
            // 左键单击显示窗口
            if let TrayIconEvent::Click {
                button: MouseButton::Left,
                button_state: MouseButtonState::Up,
                ..
            } = event
            {
                show_main_window(tray.app_handle());
            }
        })
        .build(app)?;

    // 保存托盘引用，用于后续动态更新图标
    let tray_mutex = TRAY_ICON.get_or_init(|| Mutex::new(None));
    let mut guard = tray_mutex.lock().map_err(|e| {
        log::error!("Failed to lock tray mutex during init: {}", e);
        format!("Failed to initialize tray: {}", e)
    })?;
    *guard = Some(tray);

    Ok(())
}

/// 显示主窗口
pub(crate) fn show_main_window(app: &AppHandle) {
    if let Some(window) = app.get_webview_window("main") {
        let _ = window.show();
        let _ = window.unminimize();
        let _ = window.set_focus();
    }
}

/// 处理窗口关闭请求，返回 true 表示应该阻止关闭（最小化到托盘）
pub fn handle_close_requested(app: &AppHandle) -> bool {
    if get_minimize_to_tray() {
        // 最小化到托盘而不是关闭
        if let Some(window) = app.get_webview_window("main") {
            let _ = window.hide();
        }
        true // 阻止关闭
    } else {
        false // 允许关闭
    }
}

/// 解析并校验托盘图标路径：允许 `exe_dir` 内的相对/绝对路径及符号链接挂载的子目录，
/// 禁止 `..` 与越界路径。
fn resolve_tray_icon_path(exe_dir: &Path, icon_path: &str) -> Result<PathBuf, String> {
    if icon_path.contains("..") {
        return Err("Invalid icon path: path traversal not allowed".to_string());
    }

    let normalized_exe_dir = obsyc_storage::normalize_path(&exe_dir.to_string_lossy());
    let normalized_path =
        obsyc_storage::normalize_path(&normalized_exe_dir.join(icon_path).to_string_lossy());

    if !normalized_path.starts_with(&normalized_exe_dir) {
        return Err("Invalid icon path: must be within application directory".to_string());
    }

    Ok(normalized_path)
}

/// 更新托盘图标
/// icon_path: 图标文件的相对或绝对路径（必须在程序目录内）
pub fn update_tray_icon(icon_path: &str) -> Result<(), String> {
    let exe_dir = obsyc_storage::get_exe_directory()?;
    let resolved_path = resolve_tray_icon_path(&exe_dir, icon_path)?;

    // 读取图标文件
    let icon_data = std::fs::read(&resolved_path)
        .map_err(|e| format!("Failed to read icon file {:?}: {}", resolved_path, e))?;

    // 创建图标
    let icon = Image::from_bytes(&icon_data).map_err(|e| format!("Failed to parse icon: {}", e))?;

    // 更新托盘图标
    let tray_mutex = TRAY_ICON.get_or_init(|| Mutex::new(None));
    let guard = tray_mutex
        .lock()
        .map_err(|e| format!("Failed to lock tray mutex: {}", e))?;

    if let Some(tray) = guard.as_ref() {
        tray.set_icon(Some(icon))
            .map_err(|e| format!("Failed to set tray icon: {}", e))?;
        log::info!("Tray icon updated: {}", icon_path);
        Ok(())
    } else {
        Err("Tray icon not initialized".to_string())
    }
}

/// 更新托盘 tooltip
pub fn update_tray_tooltip(tooltip: &str) -> Result<(), String> {
    let tray_mutex = TRAY_ICON.get_or_init(|| Mutex::new(None));
    let guard = tray_mutex
        .lock()
        .map_err(|e| format!("Failed to lock tray mutex: {}", e))?;

    if let Some(tray) = guard.as_ref() {
        tray.set_tooltip(Some(tooltip))
            .map_err(|e| format!("Failed to set tray tooltip: {}", e))?;
        log::info!("Tray tooltip updated: {}", tooltip);
        Ok(())
    } else {
        Err("Tray icon not initialized".to_string())
    }
}

/// 更新托盘右键菜单文案（跟随前端语言切换）
pub fn update_tray_menu(
    app: &AppHandle,
    show: &str,
    start: &str,
    stop: &str,
    restore: &str,
    quit: &str,
) -> Result<(), String> {
    let menu = tray_menu(app, [show, start, stop, restore, quit])
        .map_err(|e| format!("Failed to build tray menu: {e}"))?;

    let tray_mutex = TRAY_ICON.get_or_init(|| Mutex::new(None));
    let guard = tray_mutex
        .lock()
        .map_err(|e| format!("Failed to lock tray mutex: {}", e))?;

    if let Some(tray) = guard.as_ref() {
        tray.set_menu(Some(menu))
            .map_err(|e| format!("Failed to set tray menu: {}", e))?;
        Ok(())
    } else {
        Err("Tray icon not initialized".to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::resolve_tray_icon_path;
    use std::fs;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn make_temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "obsyc_tray_test_{}_{}_{}",
            label,
            std::process::id(),
            nanos
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn allows_relative_and_absolute_paths_within_exe_dir() {
        let exe_dir = make_temp_dir("within");
        let icon = exe_dir.join("resource").join("icon.png");
        fs::create_dir_all(icon.parent().unwrap()).unwrap();
        fs::write(&icon, b"png").unwrap();

        assert_eq!(
            resolve_tray_icon_path(&exe_dir, "resource/icon.png").unwrap(),
            icon
        );
        assert_eq!(
            resolve_tray_icon_path(&exe_dir, &icon.to_string_lossy()).unwrap(),
            icon
        );

        let _ = fs::remove_dir_all(&exe_dir);
    }

    #[test]
    fn rejects_traversal_and_external_paths() {
        let exe_dir = make_temp_dir("reject");
        let outside = make_temp_dir("outside");
        let outside_icon = outside.join("icon.png");

        assert!(resolve_tray_icon_path(&exe_dir, "../outside/icon.png").is_err());
        assert!(resolve_tray_icon_path(&exe_dir, &outside_icon.to_string_lossy()).is_err());

        let _ = fs::remove_dir_all(&exe_dir);
        let _ = fs::remove_dir_all(&outside);
    }

    #[cfg(unix)]
    #[test]
    fn allows_symlinked_resource_dir_inside_exe_dir() {
        let exe_dir = make_temp_dir("symlink_exe");
        let target_res = make_temp_dir("symlink_target");
        let target_icon = target_res.join("icon.png");
        fs::write(&target_icon, b"png").unwrap();

        std::os::unix::fs::symlink(&target_res, exe_dir.join("resource")).unwrap();
        let resolved = resolve_tray_icon_path(
            &exe_dir,
            &exe_dir.join("resource/icon.png").to_string_lossy(),
        )
        .unwrap();
        assert_eq!(fs::read(&resolved).unwrap(), b"png");

        let _ = fs::remove_dir_all(&exe_dir);
        let _ = fs::remove_dir_all(&target_res);
    }
}

//! 桌面壳系统命令（包含 Tauri 生命周期与薄命令封装）

use log::info;
use std::sync::Arc;
use tauri::{Manager, State};

use maapetit_app::prepare::DesktopStartupQueue;
use maapetit_core::{self as runtime, MouseHotkeyBinding, SystemInfo, WebView2DirInfo};
use maapetit_maa::{EventBus, FailureNotice, MaaState};

/// The desktop owns at most one serving task.
type Web = std::sync::Mutex<Option<maapetit_web::ServerHandle>>;

fn listener(state: &Web) -> Option<(u16, bool)> {
    state.lock().ok()?.as_ref()?.listener()
}

/// 退出或重启前的统一收尾：在核心清理之外一并销毁桌面悬浮窗。
///
/// 各子步骤均幂等，可安全在 `restart_app`、`restart_as_admin` 与 `RunEvent::Exit` 中重复调用。
pub fn cleanup_before_exit(app_handle: &tauri::AppHandle) {
    #[cfg(target_os = "macos")]
    {
        let _ = app_handle.hide();
        let _ = app_handle.set_dock_visibility(false);
    }
    super::mac_update::cancel_mac_update();
    if let Some(video) = app_handle.try_state::<super::task_video::VideoHub>() {
        video.shutdown();
    }
    if let Some(server) = app_handle
        .try_state::<Web>()
        .and_then(|web| web.lock().ok()?.take())
    {
        if let Err(error) = tauri::async_runtime::block_on(server.stop()) {
            log::error!("Web shutdown: {error}");
        }
    }
    if let Some(task) =
        app_handle.try_state::<std::sync::OnceLock<tauri::async_runtime::JoinHandle<()>>>()
    {
        if let Some(handle) = task.get() {
            handle.abort();
        }
    }
    if let Some(state) = app_handle.try_state::<Arc<MaaState>>() {
        tauri::async_runtime::block_on(maapetit_app::shutdown(&state));
    }
    runtime::cleanup_core_before_exit(
        app_handle
            .try_state::<Arc<MaaState>>()
            .as_deref()
            .map(Arc::as_ref),
    );
    super::overlay::close(app_handle);
    // 托盘退出/重启显式带走悬浮小地图；隐藏主窗口到托盘的路径不会调用这里。
    super::minimap::shutdown(app_handle);
    // 服务停止后再放锁。等待遥测期间的新启动不应被转交给即将退出的旧进程。
    release_single_instance_lock(app_handle);
    maapetit_telemetry::on_app_exit();
}

/// 幂等释放单实例锁：普通退出与 `restart_app` 在 `cleanup_before_exit` 末尾调用；
/// `restart_as_admin` 因已先拉起新进程并由 `--replace-pid` 交接，可在清理前提前放锁避免超时。
fn release_single_instance_lock(app_handle: &tauri::AppHandle) {
    if let Some(guard) = app_handle.try_state::<maapetit_core::single_instance::InstanceGuard>() {
        guard.release();
    }
}

/// 优雅重启应用：先清理 Agent 子进程并等待 Web 服务器关闭监听套接字，再拉起新进程。
#[tauri::command]
pub fn restart_app(
    app_handle: tauri::AppHandle,
    state: State<'_, Arc<MaaState>>,
    after_update: Option<bool>,
) -> Result<(), String> {
    if after_update == Some(true) {
        maapetit_maa::verify_update_restart(&state)?;
    }
    relaunch(&app_handle)
}

pub(crate) fn relaunch(app_handle: &tauri::AppHandle) -> ! {
    info!("Shutting down services before relaunch");
    cleanup_before_exit(app_handle);
    // Windows 下传递当前 PID 给新进程做重启交接兜底（Unix 在多线程环境下不调用 set_var，且锁已同步释放）。
    #[cfg(windows)]
    std::env::set_var(
        maapetit_core::single_instance::REPLACE_PID_ENV,
        std::process::id().to_string(),
    );
    app_handle.restart();
}

/// 以管理员权限重启应用
#[tauri::command]
pub fn restart_as_admin(app_handle: tauri::AppHandle) -> Result<(), String> {
    #[cfg(windows)]
    {
        use winsafe::co::{SEE_MASK, SW};
        use winsafe::{ShellExecuteEx, SHELLEXECUTEINFO};

        let exe_path = std::env::current_exe().map_err(|e| format!("获取程序路径失败: {}", e))?;

        let exe_path_str = exe_path.to_string_lossy().to_string();

        info!("restart_as_admin: restarting with admin privileges");

        let replace_params = format!(
            "--wait-for-host {} {}",
            maapetit_core::single_instance::REPLACE_PID_ARG,
            std::process::id()
        );
        let result = ShellExecuteEx(&SHELLEXECUTEINFO {
            file: &exe_path_str,
            parameters: Some(&replace_params),
            verb: Option::from("runas"),
            show: SW::SHOWNORMAL,
            mask: SEE_MASK::NOASYNC | SEE_MASK::FLAG_NO_UI,
            ..Default::default()
        });

        // ShellExecuteEx 返回 Result：Ok 表示成功，Err 表示失败
        if let Err(e) = result {
            Err(format!("以管理员身份启动失败: 错误码 {}", e.raw()))
        } else {
            info!("restart_as_admin: new process started, exiting current");
            release_single_instance_lock(&app_handle);
            cleanup_before_exit(&app_handle);
            // 退出当前进程
            app_handle.exit(0);
            Ok(())
        }
    }

    #[cfg(not(windows))]
    {
        let _ = app_handle;
        Err("此功能仅在 Windows 上可用".to_string())
    }
}

#[tauri::command]
pub async fn directml_adapters() -> Result<Vec<runtime::directml::DirectmlAdapter>, String> {
    runtime::directml::directml_adapters().await
}

#[tauri::command]
pub async fn run_inference_benchmark(
    backend: Option<String>,
    iterations: Option<u32>,
    warmup: Option<u32>,
) -> Result<serde_json::Value, String> {
    runtime::benchmark::run_inference_benchmark(runtime::benchmark::InferenceBenchmarkRequest {
        backend,
        iterations,
        warmup,
    })
    .await
    .map_err(|error| error.to_string())
}

/// 获取系统信息（携带 Tauri 桌面壳版本号）
#[tauri::command]
pub fn get_system_info() -> SystemInfo {
    runtime::get_system_info_with_runtime(tauri::VERSION.to_string())
}

// ============================================================================
// 薄 Tauri 命令封装（委托给 maapetit_core）
// ============================================================================

#[tauri::command]
pub fn is_elevated() -> bool {
    runtime::is_elevated()
}

#[tauri::command]
pub fn is_workstation_locked() -> bool {
    runtime::is_workstation_locked()
}

#[tauri::command]
pub fn maa_set_save_draw(state: State<'_, Arc<MaaState>>, enabled: bool) -> Result<bool, String> {
    state.library.set_save_draw(enabled)
}

#[tauri::command]
pub async fn run_and_wait(file_path: String) -> Result<i32, String> {
    runtime::run_and_wait(file_path).await
}

#[tauri::command]
pub fn is_process_running(program: String) -> bool {
    maapetit_platform::check_process_running(&program)
}

#[tauri::command]
pub fn get_process_path_from_hwnd(hwnd: u64) -> Result<String, String> {
    runtime::get_process_path_from_hwnd(hwnd)
}

#[allow(clippy::too_many_arguments)]
#[tauri::command]
pub async fn run_action(
    state: State<'_, Arc<MaaState>>,
    instance_id: String,
    run_id: String,
    program: String,
    args: String,
    cwd: Option<String>,
    wait_for_exit: bool,
    use_cmd: Option<bool>,
) -> Result<i32, String> {
    runtime::run_action(
        state.preparation_signal(&instance_id, &run_id)?,
        instance_id,
        program,
        args,
        cwd,
        wait_for_exit,
        use_cmd,
    )
    .await
}

#[tauri::command]
pub async fn run_pretask(
    state: State<'_, Arc<MaaState>>,
    instance_id: String,
    run_id: String,
    program: String,
    args: Vec<String>,
    cwd: Option<String>,
    cancel_on_stop: Option<bool>,
) -> Result<i32, String> {
    runtime::run_pretask(
        state.preparation_signal(&instance_id, &run_id)?,
        instance_id,
        program,
        args,
        cwd,
        cancel_on_stop,
    )
    .await
}

#[tauri::command]
pub async fn retry_load_maa_library(state: State<'_, Arc<MaaState>>) -> Result<String, String> {
    info!("retry_load_maa_library");
    state.library.load(None)
}

#[tauri::command]
pub fn get_maa_library_failure(
    state: State<'_, Arc<MaaState>>,
) -> Result<Option<FailureNotice>, String> {
    state.library.failure_notice()
}

#[tauri::command]
pub fn check_vcredist_missing() -> bool {
    maapetit_maa::check_vcredist_missing()
}

#[tauri::command]
pub fn is_autostart() -> bool {
    runtime::is_autostart()
}

#[tauri::command]
pub fn get_start_instance(target: State<'_, Option<Box<str>>>) -> Option<Box<str>> {
    target.inner().clone()
}

/// A WebView reload may restore selection, never replay an automatic launch.
pub(crate) struct DesktopStartup {
    queue: std::sync::Mutex<Option<DesktopStartupQueue>>,
    claimed: std::sync::OnceLock<()>,
}

impl DesktopStartup {
    pub(crate) fn split(
        native: &mut Option<Box<str>>,
        desktop_queue: impl FnOnce(&str) -> Option<DesktopStartupQueue>,
    ) -> Self {
        let queue = native.as_deref().and_then(desktop_queue);
        if queue.is_some() {
            *native = None;
        }
        Self {
            queue: std::sync::Mutex::new(queue),
            claimed: std::sync::OnceLock::new(),
        }
    }

    fn claim(&self, label: &str) -> Option<DesktopStartupQueue> {
        if label != "main" || self.claimed.set(()).is_err() {
            return None;
        }
        self.queue.lock().ok()?.clone()
    }

    /// Beginning and cancelling compete for the same one-shot handoff.
    pub(super) fn take_claimed(&self, label: &str, id: &str) -> Option<DesktopStartupQueue> {
        if label != "main" || self.claimed.get().is_none() {
            return None;
        }
        self.queue.lock().ok()?.take_if(|q| q.instance_id == id)
    }
}

#[tauri::command]
pub fn claim_desktop_startup(
    window: tauri::WebviewWindow,
    startup: State<'_, DesktopStartup>,
) -> Option<DesktopStartupQueue> {
    startup.claim(window.label())
}

pub(crate) fn startup_finished(app: &tauri::AppHandle) {
    if runtime::has_quit_after_run_flag() {
        app.exit(0);
    }
}

#[tauri::command]
pub fn cancel_desktop_startup(
    window: tauri::WebviewWindow,
    startup: State<'_, DesktopStartup>,
    instance_id: String,
) {
    // Once the runner takes ownership it must finish reporting before exit.
    if startup.take_claimed(window.label(), &instance_id).is_some() {
        startup_finished(window.app_handle());
    }
}

#[tauri::command]
pub fn has_quit_after_run_flag() -> bool {
    runtime::has_quit_after_run_flag()
}

#[tauri::command]
pub fn autostart_enable(suffix: Option<String>) -> Result<(), String> {
    runtime::autostart_enable(suffix)
}

#[tauri::command]
pub fn autostart_disable(suffix: Option<String>) -> Result<(), String> {
    runtime::autostart_disable(suffix)
}

#[tauri::command]
pub fn autostart_is_enabled(suffix: Option<String>) -> bool {
    runtime::autostart_is_enabled(suffix)
}

#[tauri::command]
pub fn get_arch() -> String {
    runtime::get_arch()
}

#[tauri::command]
pub fn get_os() -> String {
    runtime::get_os()
}

#[tauri::command]
pub fn get_web_server_port(web: State<'_, Web>) -> u16 {
    listener(&web).map_or(0, |v| v.0)
}

/// 查询实际监听状态和当前网卡，避免在主线程枚举网卡。
#[tauri::command]
pub async fn get_web_server_info(
    web: State<'_, Web>,
) -> Result<maapetit_web::WebServerInfo, String> {
    let addr = listener(&web);
    tauri::async_runtime::spawn_blocking(move || maapetit_web::web_server_info(addr))
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub fn get_webview2_dir() -> WebView2DirInfo {
    runtime::get_webview2_dir()
}

#[tauri::command]
pub fn set_mouse_hotkeys(events: State<'_, Arc<EventBus>>, bindings: Vec<MouseHotkeyBinding>) {
    runtime::set_mouse_hotkeys(events.inner().clone(), bindings);
}

/// Issue a single-use pairing code from the desktop only.
#[tauri::command]
pub fn pair_web(web: State<'_, Web>) -> Result<String, String> {
    web.lock()
        .map_err(|e| e.to_string())?
        .as_ref()
        .map(|s| s.pair())
        .ok_or_else(|| "Web server stopped".into())
}

/// Render an offline SVG data URL for a desktop `#pair=` QR code without network access.
#[tauri::command]
pub fn render_pairing_qr(url: String) -> Result<String, String> {
    render_pairing_qr_data_url(&url)
}

fn is_supported_lan_ipv4(ip: std::net::Ipv4Addr) -> bool {
    let octets = ip.octets();
    !ip.is_loopback()
        && !ip.is_unspecified()
        && (ip.is_private()
            || ip.is_link_local()
            || (octets[0] == 100 && (64..=127).contains(&octets[1])))
}

fn validate_lan_ipv4_authority(authority: &str) -> Result<(), String> {
    if authority.is_empty()
        || !authority.is_ascii()
        || authority.contains(['/', '\\', '?', '#', '@', '[', ']'])
    {
        return Err("Invalid pairing URL authority".into());
    }
    let (host, port) = match authority.split_once(':') {
        Some((h, p)) => (h, Some(p)),
        None => (authority, None),
    };
    if host.is_empty() {
        return Err("Invalid pairing URL host".into());
    }
    let ip: std::net::Ipv4Addr = host
        .parse()
        .map_err(|_| "Pairing URL host must be a LAN IPv4 address".to_string())?;
    if !is_supported_lan_ipv4(ip) {
        return Err("Pairing URL host must be a supported LAN IPv4 address".into());
    }
    if let Some(port_str) = port {
        if port_str.is_empty() || !port_str.bytes().all(|b| b.is_ascii_digit()) {
            return Err("Invalid pairing URL port".into());
        }
        let parsed: u16 = port_str
            .parse()
            .map_err(|_| "Invalid pairing URL port".to_string())?;
        if parsed == 0 {
            return Err("Pairing URL port must be 1..=65535".into());
        }
    }
    Ok(())
}

fn render_pairing_qr_data_url(url: &str) -> Result<String, String> {
    use base64::Engine;

    if url.is_empty() || url.len() > 256 || !url.is_ascii() {
        return Err("Invalid pairing URL length or encoding".into());
    }
    if url.chars().any(|ch| ch.is_control() || ch.is_whitespace() || ch == '\\') {
        return Err("Invalid pairing URL characters".into());
    }
    let Some(rest) = url
        .strip_prefix("http://")
        .or_else(|| url.strip_prefix("https://"))
    else {
        return Err("Pairing URL must use http or https".into());
    };
    let Some((authority, code)) = rest.split_once("/#pair=") else {
        return Err("Pairing URL must contain /#pair=".into());
    };
    validate_lan_ipv4_authority(authority)?;
    if code.len() != 43
        || !code
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err("Invalid pairing code in URL".into());
    }
    let svg = qrcode::QrCode::new(url.as_bytes())
        .map_err(|e| format!("Failed to encode QR code: {e}"))?
        .render::<qrcode::render::svg::Color>()
        .min_dimensions(220, 220)
        .build();
    Ok(format!(
        "data:image/svg+xml;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(svg.as_bytes())
    ))
}

/// Active paired browsers for the local settings page.
#[tauri::command]
pub fn web_sessions(web: State<'_, Web>) -> Result<maapetit_web::SessionSnapshot, String> {
    Ok(web
        .lock()
        .map_err(|e| e.to_string())?
        .as_ref()
        .map(|server| server.sessions())
        .unwrap_or_default())
}

/// Revoke without disclosing a session cookie through IPC.
#[tauri::command]
pub fn revoke_session(web: State<'_, Web>, id: String) -> Result<(), String> {
    if let Some(server) = web.lock().map_err(|e| e.to_string())?.as_ref() {
        server.revoke(&id).map_err(|e| e.to_string())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::render_pairing_qr_data_url;
    use base64::Engine;

    #[test]
    fn only_main_can_claim_and_begin_the_deferred_instance_once() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let data = tempfile::tempdir().unwrap();
        let store = maapetit_config::AppConfigState::open(&root, data.path());
        let mut snapshot = store.snapshot();
        snapshot.value = std::sync::Arc::new(serde_json::json!({
            "instances": [
                {"id":"mixed", "tasks":[{"id":"a","taskName":"__MXU_SLEEP__","enabled":true}]},
                {"id":"regular", "tasks":[{"id":"b","taskName":"claim_mail","enabled":true}]}
            ]
        }));
        let load = |id: &str| maapetit_app::prepare::desktop_startup_queue(&store, &snapshot, id);
        let mut native = Some("mixed".into());
        let startup = super::DesktopStartup::split(&mut native, load);
        assert!(native.is_none());
        assert!(startup.take_claimed("main", "mixed").is_none());
        assert!(startup.claim("overlay").is_none());
        assert_eq!(startup.claim("main").unwrap().instance_id, "mixed");
        assert!(startup.claim("main").is_none());
        assert!(startup.take_claimed("overlay", "mixed").is_none());
        assert!(startup.take_claimed("main", "other").is_none());
        assert!(startup.take_claimed("main", "mixed").is_some());
        assert!(startup.take_claimed("main", "mixed").is_none());
        assert!(startup.claim("main").is_none());

        let mut native = Some("regular".into());
        let startup = super::DesktopStartup::split(&mut native, load);
        assert_eq!(native.as_deref(), Some("regular"));
        assert!(startup.claim("main").is_none());
        assert!(startup.take_claimed("main", "regular").is_none());
    }

    #[test]
    fn renders_offline_svg_for_valid_lan_pairing_url() {
        let code = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijk012345";
        for valid in [
            format!("http://192.168.1.50:12701/#pair={code}"),
            format!("http://10.0.0.8:80/#pair={code}"),
            format!("http://172.16.4.2:65535/#pair={code}"),
            format!("http://100.64.1.2:12701/#pair={code}"),
            format!("http://169.254.10.20:12701/#pair={code}"),
            format!("https://192.168.1.50/#pair={code}"),
        ] {
            let data_url = render_pairing_qr_data_url(&valid).unwrap();
            let encoded = data_url
                .strip_prefix("data:image/svg+xml;base64,")
                .expect("svg data url");
            let svg = String::from_utf8(
                base64::engine::general_purpose::STANDARD
                    .decode(encoded)
                    .unwrap(),
            )
            .unwrap();
            assert!(svg.contains("<svg"), "{valid}");
            assert!(svg.contains("</svg>"), "{valid}");
        }
    }

    #[test]
    fn rejects_non_pairing_or_malformed_urls() {
        let code = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijk012345";
        for invalid in [
            String::new(),
            format!("javascript:alert(1)/#pair={code}"),
            format!("http://192.168.1.50:12701/?pair={code}"),
            "http://192.168.1.50:12701/#pair=short".to_string(),
            format!("http://192.168.1.50:12701/#pair={code}extra"),
            format!("http://user@192.168.1.50:12701/#pair={code}"),
            format!("http://192.168.1.50:12701/path/#pair={code}"),
            format!("http://evil.com\\192.168.1.50:12701/#pair={code}"),
            format!("http://:12701/#pair={code}"),
            format!("http://192.168.1.50:0/#pair={code}"),
            format!("http://192.168.1.50:65536/#pair={code}"),
            format!("http://192.168.1.50:abc/#pair={code}"),
            format!("http://192.168.1.50:12701:80/#pair={code}"),
            format!("http://127.0.0.1:12701/#pair={code}"),
            format!("http://127.0.0.2:12701/#pair={code}"),
            format!("http://0.0.0.0:12701/#pair={code}"),
            format!("http://8.8.8.8:12701/#pair={code}"),
            format!("http://[::1]:12701/#pair={code}"),
            format!("http://[::1/#pair={code}"),
            format!("http://中文:12701/#pair={code}"),
            format!("http://192.168.1.50:12701/#pair={code} bad"),
        ] {
            assert!(
                render_pairing_qr_data_url(&invalid).is_err(),
                "expected rejection for {invalid}"
            );
        }
    }
}

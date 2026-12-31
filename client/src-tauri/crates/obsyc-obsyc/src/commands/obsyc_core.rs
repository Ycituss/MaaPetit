//! Obsyc 核心命令
//!
//! 提供 ObsycFramework 初始化、版本检查、设备搜索、控制器、资源和任务管理

use std::{
    collections::{HashMap, HashSet},
    ffi::c_void,
    fs::create_dir_all,
    mem::take,
    panic::catch_unwind,
    path::PathBuf,
    sync::{
        atomic::{AtomicI64, Ordering::Relaxed},
        Arc,
    },
};

use log::{debug, info, warn};
use obsyc_framework::{
    common::{
        AdbInputMethod, AdbScreencapMethod,
        GamepadType::{DualShock4, Xbox360},
        LinuxControllerConfig, LinuxInputMethod, LinuxScreencapMethod, Win32InputMethod,
        Win32ScreencapMethod,
    },
    controller::{AdbControllerBuilder, Controller},
    resource::Resource,
    toolkit::Toolkit,
    ObsycStatus,
};
use obsyc_config::reject_sealed_payload;
use obsyc_hdr::{
    global_config as hdr_config, HdrCaptureMode, ManagedController,
    ManagedController::Native as NativeController,
};
#[cfg(windows)]
use obsyc_hdr::{HdrControllerHandle, ManagedController::HdrCustom};
#[cfg(target_os = "macos")]
use obsyc_hdr::{MacOSStreamControllerHandle, ManagedController::MacOSCustom};
use obsyc_storage::{get_app_data_dir, normalize_path};
use obsyc_telemetry::{begin_posting, on_run_cancelled, TaskMeta};
use semver::Version;
use tokio::task::spawn_blocking;

#[cfg(windows)]
use super::toolkit::describe_target;
#[cfg(target_os = "macos")]
use super::toolkit::macos_window_id;
use super::{
    library_path::get_obsycfw_dir,
    state::is_window_held,
    toolkit::{create_macos_controller, LinuxToolkit},
    types::{
        ConnectionStatus, ControllerConfig, InstanceRuntime, ObsycState, TaskStatus,
        VersionCheckResult,
    },
};
use crate::{
    agent::disconnect_agents, events::EventBus, mxu_actions::register_all_mxu_actions, StopReason,
};
use ConnectionStatus::{Connected, Disconnected};
use ControllerConfig::{Adb, Gamepad, Linux, MacOS, PlayCover, Win32, WlRoots};
use ReleaseControllerOutcome::{Busy, NotConnected, Released};
use StopOutcome::{AlreadyStopping, NoLongerActive, Requested};
use StopReason::{Exit, User};
use StopSource::{Client, Native, Scheduled};

/// ObsycFramework 最小支持版本
const MIN_OBSYCFW_VERSION: &str = "5.12.1";

/// ControllerPool 复用时的合成 conn_id（负数，避免与 ObsycFramework 正数 ID 冲突）
static SYNTHETIC_CONN_ID: AtomicI64 = AtomicI64::new(-1);

fn next_synthetic_conn_id() -> i64 {
    SYNTHETIC_CONN_ID.fetch_sub(1, Relaxed)
}

/// 构建 Linux 控制器配置（`Controller::new_linux` 所需）
#[allow(clippy::too_many_arguments)]
fn build_linux_controller_config(
    screencap_method: u64,
    input_method: u64,
    wlr_socket_path: Option<&str>,
    pw_socket_fd: Option<i32>,
    pw_node_id: Option<u32>,
    uinput_path: Option<&str>,
    uinput_screen_width: Option<i32>,
    uinput_screen_height: Option<i32>,
    eis_socket_path: Option<&str>,
    use_win32_vk_code: Option<bool>,
) -> LinuxControllerConfig {
    LinuxControllerConfig {
        screencap_method,
        input_method,
        wlr_socket_path: wlr_socket_path.map(str::to_owned),
        pw_socket_fd,
        pw_node_id,
        uinput_screen_width,
        uinput_screen_height,
        uinput_path: uinput_path.map(str::to_owned),
        eis_socket_path: eis_socket_path.map(str::to_owned),
        use_win32_vk_code,
    }
}

/// 热更新全局 Windows HDR 采集模式与亮度补偿的内部实现（无需重连即可生效亮度与 `auto <-> force`）。
pub fn set_hdr_capture_settings(mode: &str, brightness: u16) -> Result<(), String> {
    let parsed = HdrCaptureMode::from_str_lossy(mode);
    hdr_config().set(parsed, brightness);
    let clamped = hdr_config().brightness();
    info!(
        "HDR capture settings updated: mode={}, brightness={}%",
        parsed.as_str(),
        clamped
    );
    Ok(())
}

/// 将 Win32 配置中的 `hdr_mode` / `hdr_brightness` 同步到全局原子配置，
/// 并归约为仅区分 `Off` 与 `Auto|Force` 的 `hdr_proxy` 池键（拖动亮度滑块不重建控制器）。
fn normalize_win32_hdr_config(config: ControllerConfig) -> ControllerConfig {
    match config {
        Win32 {
            handle,
            screencap_method,
            screencap_fallbacks,
            mouse_method,
            keyboard_method,
            display_short_side,
            hdr_mode,
            hdr_brightness,
            hdr_proxy: _,
        } => {
            let cfg = hdr_config();
            let eff_mode = match hdr_mode.as_deref() {
                Some(raw) => {
                    let parsed = HdrCaptureMode::from_str_lossy(raw);
                    cfg.set_mode(parsed);
                    parsed
                }
                None => cfg.mode(),
            };
            if let Some(b) = hdr_brightness {
                cfg.set_brightness(b);
            }
            #[cfg(windows)]
            let use_proxy = eff_mode.uses_proxy();
            #[cfg(not(windows))]
            let use_proxy = {
                let _ = eff_mode;
                false
            };
            Win32 {
                handle,
                screencap_method,
                screencap_fallbacks,
                mouse_method,
                keyboard_method,
                display_short_side,
                hdr_mode: None,
                hdr_brightness: None,
                hdr_proxy: Some(use_proxy),
            }
        }
        other => other,
    }
}

/// 更新实例的 Controller 并清理不再使用的旧 Pool 条目
fn update_instance_controller(
    state: &ObsycState,
    instance_id: &str,
    controller: ManagedController,
    new_config: ControllerConfig,
    ticket: &Arc<()>,
    cache: bool,
    isolated_window: Option<u64>,
) -> Result<(), String> {
    // Validate the attempt and publish both references under the same lock.
    // Native destructors may call back into the instance table, so drop outside it.
    let retired = {
        let mut instances = state.instances.lock().map_err(|e| e.to_string())?;
        let runtime = instances.get_mut(instance_id).ok_or("Instance not found")?;
        runtime.finish_connection(ticket)?;
        let mut pool = state.controller_pool.lock().map_err(|e| e.to_string())?;
        let replaced =
            cache.then(|| pool.insert(new_config.clone(), (controller.clone(), isolated_window)));
        runtime.start_generation = runtime.start_generation.wrapping_add(1);
        let old_tasker = runtime.tasker.take();
        runtime.isolated_window = isolated_window;
        let old_ctrl = runtime.controller.replace(controller);
        let old_config = runtime.controller_config.replace(new_config);
        let unused = old_config
            .filter(|old| {
                !instances
                    .values()
                    .any(|i| i.controller_config.as_ref() == Some(old))
            })
            .and_then(|old| pool.remove(&old));
        (old_tasker, old_ctrl, replaced, unused)
    };
    #[cfg(windows)]
    state.wake_uid_mask();
    drop(retired);
    Ok(())
}

// ============================================================================
// 初始化和版本命令
// ============================================================================

/// 初始化 ObsycFramework 的内部实现。
/// 如果提供 `lib_dir` 则使用该路径，否则自动从 exe 目录/obsycfw 加载。
pub fn init(state: &ObsycState, lib_dir: Option<String>) -> Result<String, String> {
    info!("obsyc_init called, lib_dir: {:?}", lib_dir);

    let lib_path = lib_dir.filter(|dir| !dir.is_empty()).map(PathBuf::from);
    let version = state.library.load(lib_path)?;

    // 初始化 Toolkit 配置，user_path 指向应用数据目录
    let data_dir = get_app_data_dir().unwrap_or_else(|_| PathBuf::from("."));
    let user_path_str = data_dir.to_string_lossy();
    // 确保数据目录存在
    let _ = create_dir_all(&data_dir);

    // 若同目录未附带 libObsycToolkit，底层动态绑定会 panic；捕获后只记日志，不阻断启动。
    match catch_unwind(|| Toolkit::init_option(&user_path_str, "{}")) {
        Ok(Ok(())) => {}
        Ok(Err(e)) => warn!("Failed to init toolkit option: {}", e),
        Err(_) => warn!("Failed to init toolkit option: ObsycToolkit unavailable"),
    }

    info!("obsyc_init success, version: {}", version);

    Ok(version)
}

/// 设置资源目录的内部实现。
pub fn set_resource_dir(state: &ObsycState, resource_dir: &str) -> Result<(), String> {
    info!(
        "obsyc_set_resource_dir called, resource_dir: {}",
        resource_dir
    );
    *state.resource_dir.lock().map_err(|e| e.to_string())? = Some(PathBuf::from(resource_dir));
    info!("obsyc_set_resource_dir success");
    Ok(())
}

/// 获取 ObsycFramework 版本的内部实现。
pub fn get_version(state: &ObsycState) -> Result<String, String> {
    state.library.version()
}

/// 检查 ObsycFramework 版本是否满足最小要求的内部实现。
pub fn check_version(state: &ObsycState) -> Result<VersionCheckResult, String> {
    debug!("obsyc_check_version called");

    let current_str = state.library.version()?;

    // 去掉版本号前缀 'v'（如 "v5.12.1" -> "5.12.1"）
    let current_clean = current_str.trim_start_matches('v');
    let min_clean = MIN_OBSYCFW_VERSION.trim_start_matches('v');

    // 解析最小版本（这个应该总是成功的）
    let minimum = Version::parse(min_clean)
        .map_err(|e| format!("Failed to parse minimum version '{}': {}", min_clean, e))?;

    // 尝试解析当前版本，如果解析失败（如 "DEBUG_VERSION"），视为不兼容
    let is_compatible = Version::parse(current_clean).is_ok_and(|v| v >= minimum);

    Ok(VersionCheckResult {
        current: current_str,
        minimum: format!("v{}", MIN_OBSYCFW_VERSION),
        is_compatible,
    })
}

// ============================================================================
// 实例管理命令
// ============================================================================

/// 创建实例的内部实现（幂等操作，实例已存在时直接返回成功）。
pub fn create_instance(state: &ObsycState, instance_id: &str) -> Result<(), String> {
    info!("obsyc_create_instance called, instance_id: {}", instance_id);

    let mut instances = state.instances.lock().map_err(|e| e.to_string())?;

    if instances.contains_key(instance_id) {
        debug!("obsyc_create_instance: instance already exists, returning success");
        return Ok(());
    }

    instances.insert(instance_id.to_string(), InstanceRuntime::default());
    info!("obsyc_create_instance success, instance_id: {}", instance_id);
    Ok(())
}

/// Decide and remove under the same instance lock used to publish controllers.
/// The caller retains the returned handle until after unlocking.
fn unused_controller(
    state: &ObsycState,
    instances: &HashMap<String, InstanceRuntime>,
    config: &ControllerConfig,
) -> Option<ManagedController> {
    if instances
        .values()
        .any(|i| i.controller_config.as_ref() == Some(config))
    {
        return None;
    }
    state
        .controller_pool
        .lock()
        .ok()?
        .remove(config)
        .map(|(controller, _)| controller)
}

/// 销毁实例的内部实现（可从 Tauri 命令和 HTTP 处理器共享调用）
pub fn destroy_instance(state: &Arc<ObsycState>, instance_id: &str) -> Result<(), String> {
    info!("destroy_instance called, instance_id: {}", instance_id);

    let retired = {
        let mut instances = state.instances.lock().map_err(|e| e.to_string())?;
        if instances.get(instance_id).is_some_and(|v| v.busy()) {
            return Err("任务运行时无法删除实例".into());
        }
        let removed = instances.remove(instance_id);
        let controller = removed
            .as_ref()
            .and_then(|runtime| runtime.controller_config.as_ref())
            .and_then(|config| unused_controller(state, &instances, config));
        if let Ok(mut logs) = state.log_buffer.lock() {
            logs.clear_instance(instance_id);
        }
        (removed, controller)
    };
    // Native destructors may call back into the instance table.
    drop(retired);
    Ok(())
}

/// 断开游戏窗口的结果
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub enum ReleaseControllerOutcome {
    Released,
    NotConnected,
    /// 有任务在运行，或正在开始任务（见 `window_hold`）
    Busy,
}

/// 只断开游戏窗口（可从 Tauri 命令和 HTTP 处理器共享调用）
///
/// 释放控制器以及持有它的 Tasker 和 Agent；连接池中没有其他实例在用的控制器也一并释放，
/// 截图会话才会真正关闭。实例、已加载的资源、运行日志和任务结果都保留，下次开始任务时重新连接即可。
pub fn release_controller(
    state: &Arc<ObsycState>,
    instance_id: &str,
) -> Result<ReleaseControllerOutcome, String> {
    let is_busy = |instance: &InstanceRuntime| -> Result<bool, String> {
        Ok(instance.busy() || is_window_held(state, instance_id)?)
    };

    let (agents, old_tasker, old_ctrl, removed_pool_ctrl) = {
        let mut instances = state.instances.lock().map_err(|e| e.to_string())?;
        let Some(instance) = instances.get_mut(instance_id) else {
            return Ok(NotConnected);
        };
        if is_busy(instance)? {
            return Ok(Busy);
        }
        instance.connection = None;
        if instance.controller.is_none() {
            return Ok(NotConnected);
        }
        instance.start_generation = instance.start_generation.wrapping_add(1);
        let agents = take(&mut instance.agents);
        // 移到锁外析构，避免与 `handle_task_callback` 产生锁序死锁。
        let old_tasker = instance.tasker.take();
        instance.stream = None;
        let old_ctrl = instance.controller.take();
        let removed = instance
            .controller_config
            .take()
            .and_then(|config| unused_controller(state, &instances, &config));
        (agents, old_tasker, old_ctrl, removed)
    };
    disconnect_agents(&state.runs, agents);
    drop(old_tasker);
    drop(old_ctrl);
    drop(removed_pool_ctrl);
    info!("release_controller: released instance {}", instance_id);
    Ok(Released)
}
// ============================================================================
// 控制器命令
// ============================================================================

fn win32_screencap_method_name(method: u64) -> &'static str {
    if method == Win32ScreencapMethod::FRAME_POOL.bits() {
        "FramePool"
    } else if method == Win32ScreencapMethod::DXGI_DESKTOP_DUP_WINDOW.bits() {
        "DXGI_DesktopDup_Window"
    } else if method == Win32ScreencapMethod::SCREEN_DC.bits() {
        "ScreenDC"
    } else if method == Win32ScreencapMethod::PRINT_WINDOW.bits() {
        "PrintWindow"
    } else if method == Win32ScreencapMethod::GDI.bits() {
        "GDI"
    } else if method == Win32ScreencapMethod::DXGI_DESKTOP_DUP.bits() {
        "DXGI_DesktopDup"
    } else {
        "custom"
    }
}

/// Shared callback for Obsyc connection and resource events (message, details).
pub type ObsycCallback = Arc<dyn Fn(&str, &str) + Send + Sync>;

/// Try configured window captures in order, publishing one connection result.
fn connect_win32_ordered(
    ticket: &Arc<()>,
    state: &ObsycState,
    instance_id: &str,
    config: ControllerConfig,
    on_event: &ObsycCallback,
) -> Result<i64, String> {
    let Win32 {
        handle,
        screencap_method,
        screencap_fallbacks,
        mouse_method,
        keyboard_method,
        display_short_side,
        hdr_proxy,
        ..
    } = &config
    else {
        return Err("Ordered screenshot fallback requires a Win32 controller".to_string());
    };
    let use_hdr_proxy = hdr_proxy.unwrap_or(false);
    let target_short_side = display_short_side.unwrap_or(720);
    let mut methods = vec![*screencap_method];
    for method in screencap_fallbacks {
        if *method != 0 && !methods.contains(method) {
            methods.push(*method);
        }
    }
    #[cfg(target_os = "windows")]
    info!("connect_win32_ordered target: {}", describe_target(*handle));
    let conn_id = next_synthetic_conn_id();
    let mut details = serde_json::json!({"ctrl_id": conn_id, "action": "Connect"});
    on_event("Controller.Action.Starting", &details.to_string());
    let mut selected = None;
    let mut failures = Vec::new();
    for method in methods {
        let name = win32_screencap_method_name(method);
        info!("Trying Win32 screenshot method {name} ({method})");
        // Native bitmask selection chooses the fastest candidate. Separate
        // controllers preserve the configured preference instead.
        let controller = match Controller::new_win32(
            *handle as *mut c_void,
            Win32ScreencapMethod::from_bits_truncate(method).bits(),
            Win32InputMethod::from_bits_truncate(*mouse_method).bits(),
            Win32InputMethod::from_bits_truncate(*keyboard_method).bits(),
        ) {
            Ok(controller) => controller,
            Err(error) => {
                failures.push(format!("{name}: {error}"));
                continue;
            }
        };
        if use_hdr_proxy {
            // HDR 代理模式下内层保持原生 1:1 客户区坐标，仅由外层 CustomController 执行短边缩放。
            controller
                .set_screenshot_use_raw_size(true)
                .map_err(|e| e.to_string())?;
        } else {
            controller
                .set_screenshot_target_short_side(target_short_side)
                .map_err(|e| e.to_string())?;
        }
        let connected = match controller.post_connection() {
            Ok(id) => controller.wait(id).succeeded() && controller.connected(),
            Err(error) => {
                warn!("Win32 {name} connection could not start: {error}");
                false
            }
        };
        if connected {
            selected = Some((controller, method));
            details["screencap_method"] = name.into();
            details["screencap_fallback"] = (method != *screencap_method).into();
            info!("Win32 screenshot method selected: {name} ({method})");
            break;
        }
        warn!("Win32 screenshot method {name} failed to connect");
        failures.push(format!("{name}: connection failed"));
    }
    let Some((native_controller, method)) = selected else {
        warn!(
            "All Win32 screenshot methods failed: {}",
            failures.join("; ")
        );
        let error = "游戏截图初始化失败，已尝试全部截图方式（含回退）。请确认游戏窗口未最小化；双屏或双显卡环境请尝试切换无边框窗口或移至主显示器后重试。";
        details["error"] = error.into();
        on_event("Controller.Action.Failed", &details.to_string());
        return Err(error.into());
    };
    #[cfg(windows)]
    let controller: ManagedController = if use_hdr_proxy {
        match HdrControllerHandle::wrap(native_controller.clone(), *handle, method) {
            Ok(hdr_ctrl) => {
                let _ = hdr_ctrl.set_screenshot_target_short_side(target_short_side);
                let outer_ok = hdr_ctrl
                    .post_connection()
                    .map(|id| hdr_ctrl.wait(id).succeeded() && hdr_ctrl.connected())
                    .unwrap_or(false);
                if outer_ok {
                    info!("HDR CustomController proxy attached (target_short_side={target_short_side})");
                    HdrCustom(hdr_ctrl)
                } else {
                    warn!("HDR CustomController 外层连接失败，回退原生 Win32Controller");
                    let _ = native_controller.set_screenshot_use_raw_size(false);
                    let _ = native_controller.set_screenshot_target_short_side(target_short_side);
                    NativeController(native_controller)
                }
            }
            Err(err) => {
                warn!("HDR CustomController 包装失败，回退原生 Win32Controller: {err}");
                let _ = native_controller.set_screenshot_use_raw_size(false);
                let _ = native_controller.set_screenshot_target_short_side(target_short_side);
                NativeController(native_controller)
            }
        }
    } else {
        NativeController(native_controller)
    };
    #[cfg(not(windows))]
    let controller = {
        let _ = method;
        NativeController(native_controller)
    };
    // Internal connection failures are hidden until the fallback chain ends.
    // Register the normal sink only after all connection work has completed.
    let sink = Arc::clone(on_event);
    controller.add_sink(move |message, detail| sink(message, detail))?;
    let isolated_window = (method == Win32ScreencapMethod::FRAME_POOL.bits()).then_some(*handle);
    update_instance_controller(
        state,
        instance_id,
        controller,
        config,
        ticket,
        true,
        isolated_window,
    )?;
    on_event("Controller.Action.Succeeded", &details.to_string());
    Ok(conn_id)
}

/// 连接控制器的内部实现（可从 Tauri 命令和 HTTP 处理器共享调用）。
/// `on_event(message, details)` 用于向客户端推送 Obsyc 回调事件。
pub async fn connect_controller(
    state_arc: Arc<ObsycState>,
    instance_id: String,
    run_id: Option<&str>,
    config: ControllerConfig,
    on_event: ObsycCallback,
) -> Result<i64, String> {
    state_arc.library.ensure_loaded()?;
    let ticket = state_arc
        .instances
        .lock()
        .map_err(|e| e.to_string())?
        .get_mut(&instance_id)
        .ok_or("Instance not found")?
        .begin_connection(run_id)?;
    let config = normalize_win32_hdr_config(config);
    spawn_blocking(move || {
        // ControllerPool: 检查是否有可复用的已连接控制器
        let pooled = {
            let pool = state_arc
                .controller_pool
                .lock()
                .map_err(|e| e.to_string())?;
            pool.get(&config).filter(|(c, _)| c.connected()).cloned()
        };

        if let Some((pooled_ctrl, isolated_window)) = pooled {
            info!(
                "ControllerPool hit: reusing connected controller for {:?}",
                config
            );

            let conn_id = next_synthetic_conn_id();

            update_instance_controller(&state_arc, &instance_id, pooled_ctrl, config,&ticket,false, isolated_window)?;

            // 发送合成回调事件，前端无感知
            let details = format!(r#"{{"ctrl_id":{},"action":"Connect"}}"#, conn_id);
            on_event("Controller.Action.Starting", &details);
            on_event("Controller.Action.Succeeded", &details);

            return Ok(conn_id);
        }

        info!(
            "ControllerPool miss: creating new controller for {:?}",
            config
        );
        if matches!(&config, Win32 { screencap_fallbacks, .. }
            if !screencap_fallbacks.is_empty())
        {
            return connect_win32_ordered(&ticket,&state_arc, &instance_id, config, &on_event);
        }

        let controller: ManagedController = match &config {
            Adb {
                adb_path,
                address,
                screencap_methods,
                input_methods,
                config,
                ..
            } => {
                let screencap:u64 = screencap_methods.parse().map_err(|e| {
                    format!("Invalid screencap_methods '{}': {}", screencap_methods, e)
                })?;
                let input:u64 = input_methods
                    .parse()
                    .map_err(|e| format!("Invalid input_methods '{}': {}", input_methods, e))?;
                let agent_path = get_obsycfw_dir()
                    .map(|p| p.join("ObsycAgentBinary").to_string_lossy().to_string())
                    .unwrap_or_else(|_| "./ObsycAgentBinary".to_string());

                AdbControllerBuilder::new(adb_path, address)
                    .screencap_methods(
                        AdbScreencapMethod::from_bits_truncate(screencap)
                            .bits(),
                    )
                    .input_methods(
                        AdbInputMethod::from_bits_truncate(input).bits(),
                    )
                    .config(config)
                    .agent_path(&agent_path)
                    .build()
                    .map_err(|e| e.to_string())?
                    .into()
            }
            Win32 {
                handle,
                screencap_method,
                mouse_method,
                keyboard_method,
                hdr_proxy,
                ..
            } => {
                let hwnd = *handle as *mut c_void;
                let native = Controller::new_win32(
                    hwnd,
                    Win32ScreencapMethod::from_bits_truncate(
                        *screencap_method,
                    )
                    .bits(),
                    Win32InputMethod::from_bits_truncate(*mouse_method)
                        .bits(),
                    Win32InputMethod::from_bits_truncate(*keyboard_method)
                        .bits(),
                )
                .map_err(|e| e.to_string())?;
                #[cfg(windows)]
                {
                    if hdr_proxy.unwrap_or(false) {
                        match HdrControllerHandle::wrap(
                            native.clone(),
                            *handle,
                            *screencap_method,
                        ) {
                            Ok(h) => HdrCustom(h),
                            Err(err) => {
                                warn!("HDR CustomController 包装失败，回退原生 Win32Controller: {err}");
                                let _ = native.set_screenshot_use_raw_size(false);
                                native.into()
                            }
                        }
                    } else {
                        native.into()
                    }
                }
                #[cfg(not(windows))]
                {
                    let _ = hdr_proxy;
                    native.into()
                }
            }
            MacOS {
                handle,
                screencap_method,
                input_method,
                display_short_side,
            } => {
                let native = create_macos_controller(*handle, *screencap_method, *input_method)?;
                #[cfg(target_os = "macos")]
                {
                    let window_id = macos_window_id(*handle)?;
                    match MacOSStreamControllerHandle::wrap(
                        native.clone(),
                        window_id,
                        *screencap_method,
                        *input_method,
                        display_short_side.unwrap_or(720),
                    ) {
                        Ok(h) => MacOSCustom(h),
                        Err(err) => {
                            warn!("macOS SCStream CustomController 包装失败，回退原生 MacOSController: {err}");
                            native.into()
                        }
                    }
                }
                #[cfg(not(target_os = "macos"))]
                {
                    let _ = display_short_side;
                    native.into()
                }
            }
            WlRoots {
                wlr_socket_path,
                use_win32_vk_code,
                ..
            } => {
                // 迁移：WlRoots 已废弃，内部改用 Linux 控制器（Wlr 截图 + Wlr 输入）
                let linux = LinuxToolkit::load()?;
                let linux_config = build_linux_controller_config(
                    LinuxScreencapMethod::WLR.bits(),
                    LinuxInputMethod::WLR.bits(),
                    Some(wlr_socket_path.as_str()),
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    Some(*use_win32_vk_code),
                );
                linux.controller(&linux_config)?.into()
            }
            PlayCover { address, uuid, .. } => {
                let uuid_str = uuid.as_deref().unwrap_or("");
                Controller::new_playcover(address, uuid_str).map_err(|e| e.to_string())?.into()
            }
            Gamepad {
                handle,
                gamepad_type,
                screencap_method,
                ..
            } => {
                let hwnd = *handle as *mut c_void;
                let gp_type = match gamepad_type.as_deref() {
                    Some("DualShock4") | Some("DS4") => {
                        DualShock4
                    }
                    _ => Xbox360,
                };
                let screencap = screencap_method
                    .map(Win32ScreencapMethod::from_bits_truncate)
                    .unwrap_or(Win32ScreencapMethod::DXGI_DESKTOP_DUP);

                Controller::new_gamepad(hwnd, gp_type, screencap).map_err(|e| e.to_string())?.into()
            }
            Linux {
                screencap_method,
                input_method,
                pipewire_source,
                wlr_socket_path,
                pw_socket_fd,
                pw_node_id,
                uinput_path,
                uinput_screen_width,
                uinput_screen_height,
                eis_socket_path,
                use_win32_vk_code,
                ..
            } => {
                let linux = LinuxToolkit::load()?;
                let mut pw_fd = *pw_socket_fd;
                let mut pw_node = *pw_node_id;

                // Portal 截图：在后端打开 ScreenCast 门户，FD 不离开后端进程
                if pipewire_source.as_deref() == Some("Portal") {
                    let token = {
                        let guard = state_arc
                            .portal_restore_token
                            .lock()
                            .map_err(|e| e.to_string())?;
                        guard.clone()
                    };

let helper = linux.portal()?;

                    if let Some(t) = token.as_deref() {
                        if !t.is_empty() {
                            helper.set_restore_token(t).map_err(|e| e.to_string())?;
                        }
                    }
                    helper.set_persist(true);
                    if let Err(error) = helper.open_stream() {
                        // 保存的 restore token 失效时，下次连接不应继续复用它。
                        if token.as_deref().is_some_and(|value| !value.is_empty()) {
                            warn!(
                                "Portal open_stream failed with saved restore token; clearing stale token: {error}"
                            );
                            if let Ok(mut guard) = state_arc.portal_restore_token.lock() {
                                *guard = None;
                            }
                        }
                        return Err(error.to_string());
                    }

                    pw_fd = Some(helper.get_pipewire_fd());
                    pw_node = Some(helper.get_pipewire_node_id());

                    let new_token = helper.get_restore_token();
                    if !new_token.is_empty() {
                        if let Ok(mut guard) = state_arc.portal_restore_token.lock() {
                            *guard = Some(new_token);
                        }
                    }
                }

                let linux_config = build_linux_controller_config(
                    *screencap_method,
                    *input_method,
                    wlr_socket_path.as_deref(),
                    pw_fd,
                    pw_node,
                    uinput_path.as_deref(),
                    *uinput_screen_width,
                    *uinput_screen_height,
                    eis_socket_path.as_deref(),
                    *use_win32_vk_code,
                );
                linux.controller(&linux_config)?.into()
            }
        };

        // 注册回调（使用 on_event 抽象，Tauri 命令传入 emit_callback_event，HTTP 处理器传入无操作或 WebSocket 推送）
        let on_event_clone = Arc::clone(&on_event);
        controller
            .add_sink(move |msg, detail| {
                on_event_clone(msg, detail);
            })
            .map_err(|e| e.to_string())?;

        let display_short_side = match &config {
            Adb {
                display_short_side, ..
            }
            | Win32 {
                display_short_side, ..
            }
            | MacOS {
                display_short_side, ..
            }
            | WlRoots {
                display_short_side, ..
            }
            | Gamepad {
                display_short_side, ..
            }
            | PlayCover {
                display_short_side, ..
            }
            | Linux {
                display_short_side, ..
            } => display_short_side.unwrap_or(720),
        };

        if let Err(e) = controller.set_screenshot_target_short_side(display_short_side) {
            warn!(
                "Failed to set screenshot target short side to {}: {}",
                display_short_side, e
            );
        }

        // 发起连接
        let conn_id = controller.post_connection().map_err(|e| e.to_string())?;

        let isolated_window = match &config {
            Win32 { handle, screencap_method, .. }
                if *screencap_method == Win32ScreencapMethod::FRAME_POOL.bits() => Some(*handle),
            _ => None,
        };
        update_instance_controller(&state_arc, &instance_id, controller, config,&ticket,true, isolated_window)?;
        Ok(conn_id)
    })
    .await
    .map_err(|e| e.to_string())?
}

/// 获取连接状态的内部实现（通过 ObsycControllerConnected API 查询）。
pub fn get_connection_status(
    state: &ObsycState,
    instance_id: &str,
) -> Result<ConnectionStatus, String> {
    let instances = state.instances.lock().map_err(|e| e.to_string())?;
    let instance = instances.get(instance_id).ok_or("Instance not found")?;

    if instance.controller.as_ref().is_some_and(|c| c.connected()) {
        Ok(Connected)
    } else {
        Ok(Disconnected)
    }
}

// ============================================================================
// 资源命令
// ============================================================================

/// 加载资源的内部实现（可从 Tauri 命令和 HTTP 处理器共享调用）
pub fn load_resource(
    state: &Arc<ObsycState>,
    instance_id: &str,
    paths: &[String],
    run_id: Option<&str>,
    on_event: ObsycCallback,
    events: Option<&Arc<EventBus>>,
) -> Result<Vec<i64>, String> {
    info!(
        "load_resource called, instance: {}, paths: {:?}",
        instance_id, paths
    );

    state.library.ensure_loaded()?;

    // 在持有 instances 全局锁之前扫描资源包内的特权节点，避免持锁执行文件 I/O。
    let scanned_bundles: Vec<(PathBuf, HashSet<String>)> = paths
        .iter()
        .map(|path| {
            let normalized = normalize_path(path);
            let mut nodes = HashSet::new();
            crate::pipeline_guard::collect_privileged_nodes_from_bundle(&normalized, &mut nodes);
            (normalized, nodes)
        })
        .collect();

    let mut instances = state.instances.lock().map_err(|e| e.to_string())?;
    let instance = instances.get_mut(instance_id).ok_or("Instance not found")?;

    instance.check_setup(run_id)?;
    // 创建或获取资源
    if instance.resource.is_none() {
        let res = Resource::new().map_err(|e| e.to_string())?;

        // 注册回调
        let on_event_clone = Arc::clone(&on_event);
        res.add_sink(move |msg, detail| {
            on_event_clone(msg, detail);
        })
        .map_err(|e| e.to_string())?;

        // 注册 MXU Custom Actions
        if let Some(event_bus) = events {
            let host = Arc::downgrade(state);
            let id = instance_id.to_owned();
            let desktop = event_bus.has_sink();
            if let Err(e) = register_all_mxu_actions(&res, move |task| {
                host.upgrade()
                    .is_some_and(|state| stop_from_action(&state, &id, task, desktop))
            }) {
                warn!("Failed to register MXU custom actions: {}", e);
            }
        }

        instance.resource = Some(res);
    }

    let Some(resource) = instance.resource.as_ref() else {
        return Err("Resource not initialized".to_string());
    };
    let mut res_ids = Vec::new();

    for (normalized, privileged_nodes) in scanned_bundles {
        match resource.post_bundle(&normalized.to_string_lossy()) {
            Ok(job) => {
                info!(
                    "Posted resource bundle: {} -> id: {}",
                    normalized.display(),
                    job.id
                );
                instance.bundles.push((normalized, job.id));
                instance.resource_privileged_nodes.extend(privileged_nodes);
                res_ids.push(job.id);
            }
            Err(e) => {
                warn!(
                    "Failed to post resource bundle {}: {}",
                    normalized.display(),
                    e
                );
            }
        }
    }

    Ok(res_ids)
}

/// Reuse only the complete ordered set. A previous partial load may still report loaded.
pub fn matches_resource(state: &ObsycState, id: &str, paths: &[String]) -> Result<bool, String> {
    let instances = state.instances.lock().map_err(|e| e.to_string())?;
    let instance = instances.get(id).ok_or("Instance not found")?;
    Ok(instance.resource.as_ref().is_some_and(|resource| {
        resource.loaded()
            && bundles_match(&instance.bundles, paths, |job| {
                resource.status(job) == ObsycStatus::SUCCEEDED
            })
    }))
}

/// Require every layer to have completed successfully in the expected order.
fn bundles_match(
    bundles: &[(PathBuf, i64)],
    paths: &[String],
    succeeded: impl Fn(i64) -> bool,
) -> bool {
    !paths.is_empty()
        && bundles.len() == paths.len()
        && bundles
            .iter()
            .zip(paths)
            .all(|((path, job), expected)| *path == normalize_path(expected) && succeeded(*job))
}

#[cfg(test)]
#[test]
fn resource_reuse_requires_all_layers_in_order() {
    let paths = ["base".to_owned(), "overlay".to_owned()];
    let mut bundles = [(normalize_path("base"), 1), (normalize_path("overlay"), 2)];
    assert!(bundles_match(&bundles, &paths, |_| true));
    assert!(!bundles_match(&bundles, &paths, |job| job != 2));
    assert!(!bundles_match(&bundles, &paths[..1], |_| true));
    bundles.reverse();
    assert!(!bundles_match(&bundles, &paths, |_| true));
}

/// 检查资源是否已加载的内部实现（通过 ObsycResourceLoaded API 查询）。
pub fn is_resource_loaded(state: &ObsycState, instance_id: &str) -> Result<bool, String> {
    let instances = state.instances.lock().map_err(|e| e.to_string())?;
    let instance = instances.get(instance_id).ok_or("Instance not found")?;

    Ok(instance.resource.as_ref().is_some_and(|r| r.loaded()))
}

/// 获取已加载资源 hash 值的内部实现（用于完整性校验）。
pub fn get_resource_hash(state: &ObsycState, instance_id: &str) -> Result<Option<String>, String> {
    let instances = state.instances.lock().map_err(|e| e.to_string())?;
    let instance = instances.get(instance_id).ok_or("Instance not found")?;

    match instance.resource.as_ref() {
        Some(r) => match r.hash() {
            Ok(h) => Ok(Some(h)),
            Err(e) => {
                warn!("Failed to get resource hash for {}: {}", instance_id, e);
                Ok(None)
            }
        },
        None => Ok(None),
    }
}

/// 销毁资源的内部实现（用于切换资源时重新创建）。
pub fn destroy_resource(
    state: &ObsycState,
    instance_id: &str,
    run_id: Option<&str>,
) -> Result<(), String> {
    let (old_tasker, old_resource) = {
        let mut instances = state.instances.lock().map_err(|e| e.to_string())?;
        let instance = instances.get_mut(instance_id).ok_or("Instance not found")?;

        instance.check_setup(run_id)?;
        // 移出旧 tasker 与资源到锁外析构，避免持锁等待回调线程。
        instance.bundles.clear();
        instance.resource_privileged_nodes.clear();
        (instance.tasker.take(), instance.resource.take())
    };
    drop(old_tasker);
    drop(old_resource);

    Ok(())
}

// ============================================================================
// 任务命令
// ============================================================================

/// 运行任务（异步，通过回调通知完成状态）
/// 运行单个任务的内部实现（可从 Tauri 命令和 HTTP 处理器共享调用）
pub fn run_task(
    state: &Arc<ObsycState>,
    instance_id: &str,
    run_id: &str,
    entry: &str,
    pipeline_override: &str,
    selected_task_id: Option<&str>,
) -> Result<i64, String> {
    reject_sealed_payload(pipeline_override)?;
    // The active run already excludes installation. Check ownership and append under one lock.
    if state.runs.is_closed() {
        return Err("宿主正在退出".into());
    }
    let task_id = {
        let mut instances = state.instances.lock().map_err(|e| e.to_string())?;
        let instance = instances.get_mut(instance_id).ok_or("Instance not found")?;
        if instance.active_run.as_ref().map(|r| r.id.as_str()) != Some(run_id)
            || instance.stop.requested()
        {
            return Err("没有可追加的任务组".into());
        }
        let tasker = instance
            .tasker
            .as_ref()
            .filter(|tasker| tasker.running())
            .ok_or("任务组尚未运行或已结束")?;
        let resource = instance.resource.as_ref().ok_or("Resource not loaded")?;
        let pipeline_override = crate::session::with_session(resource, entry, pipeline_override);
        let job = tasker
            .post_task(entry, &pipeline_override)
            .map_err(|e| e.to_string())?;
        let task_id = job.id;
        if task_id == 0 {
            return Err("无效任务编号".into());
        }

        instance.segment_task_ids.push(task_id);
        instance.record_submitted_task(task_id, entry, &pipeline_override);
        instance.task_run_state.register(task_id, selected_task_id);
        if let Some(mut posting) = begin_posting(instance_id) {
            posting.register(
                task_id,
                TaskMeta {
                    name: entry.into(),
                    options: Default::default(),
                },
            );
        }
        task_id
    };
    Ok(task_id)
}

/// 获取任务状态的内部实现。
pub fn get_task_status(
    state: &ObsycState,
    instance_id: &str,
    task_id: i64,
) -> Result<TaskStatus, String> {
    let instances = state.instances.lock().map_err(|e| e.to_string())?;
    let instance = instances.get(instance_id).ok_or("Instance not found")?;
    let tasker = instance.tasker.as_ref().ok_or("Tasker not created")?;

    TaskStatus::query(tasker, task_id)
}

/// The caller can distinguish a duplicate request from a completed or replaced run.
#[derive(Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub enum StopOutcome {
    Requested,
    AlreadyStopping,
    NoLongerActive,
}

/// Check identity and mark cancellation in the same critical section.
pub fn stop_task(state: &ObsycState, instance_id: &str, run: &str) -> Result<StopOutcome, String> {
    request_stop(state, instance_id, run, User)
}

/// A final task callback can precede agent cleanup and release of the run reservation.
pub fn stop_scheduled_task(
    state: &ObsycState,
    instance_id: &str,
    run: &str,
) -> Result<StopOutcome, String> {
    stop_matching(state, instance_id, Scheduled(run))
}

pub fn request_stop(
    state: &ObsycState,
    instance_id: &str,
    run: &str,
    reason: StopReason,
) -> Result<StopOutcome, String> {
    stop_matching(state, instance_id, Client(run, reason))
}

enum StopSource<'a> {
    Client(&'a str, StopReason),
    Scheduled(&'a str),
    Native { task: i64, exit: bool },
}

pub(crate) fn stop_from_action(state: &ObsycState, instance_id: &str, task: i64, exit: bool) -> bool {
    matches!(
        stop_matching(state, instance_id, Native { task, exit }),
        Ok(Requested)
    )
}

fn stop_matching(
    state: &ObsycState,
    instance_id: &str,
    source: StopSource<'_>,
) -> Result<StopOutcome, String> {
    let mut instances = state.instances.lock().map_err(|e| e.to_string())?;
    let Some(instance) = instances.get_mut(instance_id).filter(|i| {
        i.active_run.as_ref().is_some_and(|r| match source {
            // Submission takes the sender under this same lock. Cleanup can only win once.
            Client(id, User) => r.id == id,
            Scheduled(id) => {
                r.id == id
                    && matches!(r.trigger, crate::RunTrigger::Schedule)
                    && matches!(i.task_run_state.overall_status.as_deref(), None | Some("Running"))
            }
            Client(id, StopReason::ExplorationRestart) => {
                // A late settings change must not turn an already reported failure into a silent stop.
                instance_id == crate::EXPLORATION_INSTANCE_ID
                    && r.id == id
                    && (i.task_run_state.overall_status.as_deref() == Some("Running")
                        || (i.pending.is_some() && i.task_run_state.overall_status.is_none()))
            }
            Client(id, _) => r.id == id && i.pending.is_some(),
            Native { task, .. } => i.task_run_state.pending_task_ids.contains(&task),
        })
    }) else {
        return Ok(NoLongerActive);
    };
    if instance.stop.requested() {
        return Ok(AlreadyStopping);
    }
    instance.stop.set(match source {
        Client(_, reason) => reason,
        Native { exit: true, .. } => Exit,
        Scheduled(_) | Native { exit: false, .. } => User,
    });
    instance.pending = None;
    instance.connection = None;
    instance.start_generation = instance.start_generation.wrapping_add(1);
    // 将剩余 pending 任务标记为 failed，更新整体状态
    {
        let state = &mut instance.task_run_state;
        for status in state.statuses.values_mut() {
            if status == "pending" || status == "running" {
                *status = "failed".to_string();
            }
        }
        state.overall_status = Some("Failed".to_string());
    }

    // 遥测：用户取消，以 cancelled 结束当前运行的 Transaction（幂等，仅首次生效）
    on_run_cancelled(instance_id);

    Ok(Requested)
}

/// 覆盖已提交任务的 Pipeline 配置（用于运行中修改尚未执行的任务选项）
/// 内部实现（可从 Tauri 命令和 HTTP 处理器共享调用）
pub fn override_pipeline(
    state: &Arc<ObsycState>,
    instance_id: &str,
    task_id: i64,
    pipeline_override: &str,
) -> Result<bool, String> {
    reject_sealed_payload(pipeline_override)?;
    let mut instances = state.instances.lock().map_err(|e| e.to_string())?;
    let instance = instances.get_mut(instance_id).ok_or("Instance not found")?;
    let tasker = instance.tasker.as_ref().ok_or("Tasker not created")?;

    let ok = tasker
        .override_pipeline(task_id, pipeline_override)
        .map_err(|e| e.to_string())?;
    if ok {
        instance.record_submitted_override(task_id, pipeline_override);
    }
    Ok(ok)
}

/// 获取指定实例当前已知的特权节点集合，以及目标 `task_id` 是否属于特权任务。
pub fn instance_privileged_snapshot(
    state: &ObsycState,
    instance_id: &str,
    task_id: Option<i64>,
) -> Result<crate::pipeline_guard::InstancePrivilegedSnapshot, String> {
    let instances = state.instances.lock().map_err(|e| e.to_string())?;
    let Some(instance) = instances.get(instance_id) else {
        return Ok(crate::pipeline_guard::InstancePrivilegedSnapshot::default());
    };
    let privileged_nodes = instance.known_privileged_nodes();
    let task_is_privileged =
        task_id.is_some_and(|id| instance.privileged_task_ids.contains(&id));
    Ok(crate::pipeline_guard::InstancePrivilegedSnapshot {
        privileged_nodes,
        task_is_privileged,
    })
}

/// 检查实例是否正在运行的内部实现。
pub fn is_running(state: &ObsycState, instance_id: &str) -> Result<bool, String> {
    let instances = state.instances.lock().map_err(|e| e.to_string())?;
    let instance = instances.get(instance_id).ok_or("Instance not found")?;

    Ok(instance.tasker.as_ref().is_some_and(|t| t.running()))
}

// ============================================================================
// 控制器输入命令
// ============================================================================

/// 发起点击请求（内部实现）
pub fn post_click(state: &ObsycState, instance_id: &str, x: i32, y: i32) -> Result<i64, String> {
    let instances = state.instances.lock().map_err(|e| e.to_string())?;
    let instance = instances.get(instance_id).ok_or("Instance not found")?;
    let controller = instance
        .controller
        .as_ref()
        .ok_or("Controller not connected")?;
    controller.post_click(x, y).map_err(|e| e.to_string())
}

// ============================================================================
// 截图命令
// ============================================================================

/// 发起截图请求（内部实现）
pub fn post_screencap(state: &ObsycState, instance_id: &str) -> Result<i64, String> {
    let instances = state.instances.lock().map_err(|e| e.to_string())?;
    let instance = instances.get(instance_id).ok_or("Instance not found")?;
    let controller = instance
        .controller
        .as_ref()
        .ok_or("Controller not connected")?;
    controller.post_screencap().map_err(|e| e.to_string())
}

/// 获取缓存的截图（内部实现，返回 base64 编码的 PNG 图像）
pub fn get_cached_image(state: &ObsycState, instance_id: &str) -> Result<String, String> {
    let instances = state.instances.lock().map_err(|e| e.to_string())?;
    let instance = instances.get(instance_id).ok_or("Instance not found")?;
    let controller = instance
        .controller
        .as_ref()
        .ok_or("Controller not connected")?;

    let buffer = controller.cached_image().map_err(|e| e.to_string())?;
    let data = buffer
        .to_vec()
        .ok_or("Failed to convert image buffer".to_string())?;

    if data.is_empty() {
        return Err("No image data available".to_string());
    }

    use base64::{engine::general_purpose::STANDARD, Engine as _};
    let base64_str = STANDARD.encode(&data);
    Ok(format!("data:image/png;base64,{}", base64_str))
}

pub fn capture_frame_size(state: &ObsycState, instance_id: &str) -> Result<[u32; 2], String> {
    // Clone the cheap controller handle and drop the global instances lock before
    // waiting: blocking on `wait(id)` while holding it would stall the screenshot
    // service, task control and every other IPC/HTTP request, and could deadlock if
    // a controller callback needs the same map.
    let controller = {
        let instances = state.instances.lock().map_err(|e| e.to_string())?;
        let instance = instances.get(instance_id).ok_or("Instance not found")?;
        instance
            .controller
            .clone()
            .ok_or("Controller not connected")?
    };

    let id = controller.post_screencap().map_err(|e| e.to_string())?;
    if !controller.wait(id).succeeded() {
        return Err("截图失败，无法识别游戏画面比例".to_string());
    }
    let buffer = controller.cached_image().map_err(|e| e.to_string())?;
    let data = buffer
        .to_vec()
        .ok_or("Failed to convert image buffer".to_string())?;
    if data.len() < 24 || &data[..8] != b"\x89PNG\r\n\x1a\n" {
        return Err("截图数据不是有效的 PNG".to_string());
    }
    let width = u32::from_be_bytes([data[16], data[17], data[18], data[19]]);
    let height = u32::from_be_bytes([data[20], data[21], data[22], data[23]]);
    if width == 0 || height == 0 {
        return Err("截图尺寸无效".to_string());
    }
    Ok([width, height])
}

#[cfg(test)]
mod dual_monitor_window_tests {
    use super::*;

    #[test]
    fn maps_all_win32_screencap_method_names() {
        assert_eq!(
            win32_screencap_method_name(Win32ScreencapMethod::FRAME_POOL.bits()),
            "FramePool"
        );
        assert_eq!(
            win32_screencap_method_name(Win32ScreencapMethod::DXGI_DESKTOP_DUP_WINDOW.bits()),
            "DXGI_DesktopDup_Window"
        );
        assert_eq!(
            win32_screencap_method_name(Win32ScreencapMethod::SCREEN_DC.bits()),
            "ScreenDC"
        );
        assert_eq!(
            win32_screencap_method_name(Win32ScreencapMethod::PRINT_WINDOW.bits()),
            "PrintWindow"
        );
        assert_eq!(
            win32_screencap_method_name(Win32ScreencapMethod::GDI.bits()),
            "GDI"
        );
    }
}

#[cfg(test)]
mod linux_controller_tests {
    use super::*;

    #[test]
    fn builds_gamescope_and_portal_linux_configs() {
        let gamescope = build_linux_controller_config(
            LinuxScreencapMethod::PIPEWIRE.bits(),
            LinuxInputMethod::LIBEI.bits(),
            None,
            None,
            Some(42),
            None,
            None,
            None,
            Some("/run/user/1000/gamescope-0-ei"),
            Some(true),
        );
        assert_eq!(
            gamescope.screencap_method,
            LinuxScreencapMethod::PIPEWIRE.bits()
        );
        assert_eq!(gamescope.input_method, LinuxInputMethod::LIBEI.bits());
        assert_eq!(gamescope.pw_node_id, Some(42));
        assert_eq!(
            gamescope.eis_socket_path.as_deref(),
            Some("/run/user/1000/gamescope-0-ei")
        );
        assert_eq!(gamescope.use_win32_vk_code, Some(true));

        let portal = build_linux_controller_config(
            LinuxScreencapMethod::PIPEWIRE.bits(),
            LinuxInputMethod::UINPUT.bits(),
            None,
            Some(9),
            Some(8),
            Some("/dev/uinput"),
            Some(1920),
            Some(1080),
            None,
            Some(true),
        );
        assert_eq!(
            portal.screencap_method,
            LinuxScreencapMethod::PIPEWIRE.bits()
        );
        assert_eq!(portal.input_method, LinuxInputMethod::UINPUT.bits());
        assert_eq!(portal.pw_socket_fd, Some(9));
        assert_eq!(portal.pw_node_id, Some(8));
        assert_eq!(portal.uinput_path.as_deref(), Some("/dev/uinput"));
        assert_eq!(portal.uinput_screen_width, Some(1920));
        assert_eq!(portal.uinput_screen_height, Some(1080));
        assert_eq!(portal.use_win32_vk_code, Some(true));
    }
}

/// Never block automation to obtain a decorative overlay target.
fn radiant_instance_eligible(
    stop_requested: bool,
    has_controller: bool,
    has_isolated_window: bool,
    competing_controller: bool,
) -> bool {
    !stop_requested && has_controller && has_isolated_window && !competing_controller
}

pub fn is_radiant_stopped(state: &ObsycState, id: &str) -> bool {
    state
        .instances
        .try_lock()
        .ok()
        .and_then(|instances| instances.get(id).map(|instance| instance.stop.requested()))
        .unwrap_or(false)
}

pub fn radiant_target(state: &ObsycState, id: &str) -> Option<(u64, u64)> {
    let instances = state.instances.try_lock().ok()?;
    let instance = instances.get(id)?;
    let handle = instance.isolated_window?;
    // A natural last cast can finish the task before its effect has played.
    // Explicit stops and controller/generation changes still invalidate it.
    let competing_controller = instances.iter().any(|(other, run)| {
        other != id && run.controller.is_some() && run.isolated_window.is_none()
    });
    if !radiant_instance_eligible(
        instance.stop.requested(),
        instance.controller.is_some(),
        true,
        competing_controller,
    ) {
        return None;
    }
    Some((handle, instance.start_generation))
}

#[cfg(test)]
mod radiant_target_tests {
    use super::radiant_instance_eligible;

    #[test]
    fn allows_natural_completion_but_rejects_explicit_stop_and_unsafe_targets() {
        // Tasker completion is intentionally not part of this eligibility check.
        assert!(radiant_instance_eligible(false, true, true, false));
        assert!(!radiant_instance_eligible(true, true, true, false));
        assert!(!radiant_instance_eligible(false, false, true, false));
        assert!(!radiant_instance_eligible(false, true, false, false));
        assert!(!radiant_instance_eligible(false, true, true, true));
    }
}

#[cfg(test)]
mod privileged_task_tracking_tests {
    use super::{instance_privileged_snapshot, ObsycState};

    #[test]
    fn tracks_desktop_privileged_tasks_nodes_and_dynamic_overrides() {
        let state = ObsycState::default();
        let empty = instance_privileged_snapshot(&state, "missing", Some(1)).unwrap();
        assert!(!empty.task_is_privileged);
        assert!(empty.privileged_nodes.is_empty());

        {
            let mut instances = state.instances.lock().unwrap();
            let runtime = instances.entry("inst-1".to_owned()).or_default();
            runtime.record_submitted_task(
                10,
                "Obsyc_ClaimMail",
                r#"[{"Obsyc_ClaimMail":{"custom_action_param":{}}}]"#,
            );
            runtime.record_submitted_task(
                11,
                "MyDesktopLauncher",
                r#"{"MyDesktopLauncher":{"action":"Custom","custom_action":"MXU_LAUNCH_ACTION","custom_action_param":{"program":"notepad.exe"}}}"#,
            );
            // A follow-up task reusing MyDesktopLauncher without custom_action is also tracked.
            runtime.record_submitted_task(
                12,
                "MyDesktopLauncher",
                r#"{"MyDesktopLauncher":{"custom_action_param":{"program":"calc.exe"}}}"#,
            );
        }

        let benign = instance_privileged_snapshot(&state, "inst-1", Some(10)).unwrap();
        assert!(!benign.task_is_privileged);
        assert!(benign.privileged_nodes.contains("mydesktoplauncher"));

        let direct = instance_privileged_snapshot(&state, "inst-1", Some(11)).unwrap();
        assert!(direct.task_is_privileged);

        let chained = instance_privileged_snapshot(&state, "inst-1", Some(12)).unwrap();
        assert!(chained.task_is_privileged);

        // Upgrading benign task 10 via Desktop override marks task 10 as privileged too.
        {
            let mut instances = state.instances.lock().unwrap();
            instances
                .get_mut("inst-1")
                .unwrap()
                .record_submitted_override(
                    10,
                    r#"{"UpgradedNode":{"action":"Command","exec":"cmd.exe"}}"#,
                );
        }

        let upgraded = instance_privileged_snapshot(&state, "inst-1", Some(10)).unwrap();
        assert!(upgraded.task_is_privileged);
        assert!(upgraded.privileged_nodes.contains("upgradednode"));
    }
}

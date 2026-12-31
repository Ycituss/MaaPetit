//! 状态查询命令
//!
//! 提供实例状态和缓存数据查询功能

use super::types::LogEntryDto;
use chrono::Local;
use tokio::task::spawn_blocking;

use super::discovery::{diagnose_windows, AdbDevice, Devices, GamescopeInstance, Win32Window};
use std::collections::HashMap;
use std::sync::Arc;

use super::types::{AllInstanceStates, InstanceRuntime, InstanceState, ObsycState};

fn snapshot_instance_state(instance: &mut InstanceRuntime) -> InstanceState {
    // 通过 Obsyc API 查询真实状态
    let is_running = instance.tasker.as_ref().is_some_and(|t| t.running());

    use super::types::RunPhase::{Idle, Preparing, Running, Stopping};
    let phase = if instance.active_run.is_some() && instance.stop.requested() {
        Stopping
    } else if is_running {
        Running
    } else if instance.active_run.is_some() {
        Preparing
    } else {
        Idle
    };
    InstanceState {
        active_run: instance.active_run.clone(),
        phase,
        connected: instance.controller.as_ref().is_some_and(|c| c.connected()),
        resource_loaded: instance.resource.as_ref().is_some_and(|r| r.loaded()),
        tasker_inited: instance.tasker.as_ref().is_some_and(|t| t.inited()),
        is_running: is_running || instance.active_run.is_some(),
        task_run_state: instance.task_run_state.clone(),
        session: instance.session().cloned(),
    }
}

/// 获取单个实例的运行时状态（供 Tauri 命令与 HTTP Web 服务共用）
pub fn get_instance_state(state: &ObsycState, instance_id: &str) -> Result<InstanceState, String> {
    let mut instances = state.instances.lock().map_err(|e| e.to_string())?;
    let instance = instances.get_mut(instance_id).ok_or("Instance not found")?;

    Ok(snapshot_instance_state(instance))
}

/// 获取所有实例的状态快照（供 Tauri 命令与 HTTP Web 服务共用）
pub fn get_all_states(state: &ObsycState) -> Result<AllInstanceStates, String> {
    let mut instances = state.instances.lock().map_err(|e| e.to_string())?;
    let mut instance_states = HashMap::new();

    for (id, instance) in instances.iter_mut() {
        instance_states.insert(id.clone(), snapshot_instance_state(instance));
    }

    drop(instances);
    let devices = state.devices.snapshot()?;
    Ok(AllInstanceStates {
        instances: instance_states,
        cached_adb_devices: devices.adb,
        cached_win32_windows: devices.windows,
        cached_wlroots_sockets: devices.sockets,
        cached_gamescope_instances: devices.gamescope,
    })
}

/// Keep the framework loaded while blocking native searches run.
async fn search<T: Send + 'static>(
    state: Arc<ObsycState>,
    run: impl FnOnce(&Devices) -> Result<T, String> + Send + 'static,
) -> Result<T, String> {
    state.library.ensure_loaded()?;
    spawn_blocking(move || run(&state.devices))
        .await
        .map_err(|e| e.to_string())?
}

pub async fn find_adb_devices(state: Arc<ObsycState>) -> Result<Vec<AdbDevice>, String> {
    search(state, Devices::find_adb).await
}

pub async fn find_win32_windows(
    state: Arc<ObsycState>,
    class_regex: Option<String>,
    window_regex: Option<String>,
) -> Result<Vec<Win32Window>, String> {
    search(state, move |devices| {
        devices.find_windows(class_regex, window_regex)
    })
    .await
}

pub async fn diagnose_win32_windows(
    state: Arc<ObsycState>,
    class_regex: Option<String>,
    window_regex: Option<String>,
) -> Result<&'static str, String> {
    search(state, move |_| diagnose_windows(class_regex, window_regex)).await
}

pub async fn find_wlroots_sockets(state: Arc<ObsycState>) -> Result<Vec<String>, String> {
    search(state, Devices::find_sockets).await
}

pub async fn find_gamescope_instances(
    state: Arc<ObsycState>,
) -> Result<Vec<GamescopeInstance>, String> {
    search(state, Devices::find_gamescope).await
}

/// 将已格式化的日志行输出到 stdout（供 Tauri 命令与外部调用共用）
pub fn log_to_stdout(message: &str) {
    let timestamp = Local::now().format("%Y-%m-%d %H:%M:%S.%3f");
    for line in message.lines() {
        println!("[{timestamp}] {line}");
    }
}

/// 推送一条运行日志到后端缓冲区（供 Tauri 命令与 HTTP Web 服务共用）
pub fn push_log(state: &ObsycState, instance_id: &str, entry: LogEntryDto) -> Result<(), String> {
    let mut buffer = state.log_buffer.lock().map_err(|e| e.to_string())?;
    buffer.push(instance_id, entry);
    Ok(())
}

/// 获取所有实例的运行日志（供 Tauri 命令与 HTTP Web 服务共用）
pub fn get_all_logs(state: &ObsycState) -> Result<HashMap<String, Vec<LogEntryDto>>, String> {
    let buffer = state.log_buffer.lock().map_err(|e| e.to_string())?;
    Ok(buffer
        .get_all()
        .iter()
        .map(|(k, v)| (k.clone(), v.iter().cloned().collect()))
        .collect())
}

/// 清空指定实例的运行日志（供 Tauri 命令与 HTTP Web 服务共用）
pub fn clear_instance_logs(state: &ObsycState, instance_id: &str) -> Result<(), String> {
    let mut buffer = state.log_buffer.lock().map_err(|e| e.to_string())?;
    buffer.clear_instance(instance_id);
    Ok(())
}

use log::debug;
use std::time::Instant;
pub fn acquire_window_hold(state: &ObsycState, instance_id: &str) -> Result<u64, String> {
    let hold_id = state
        .window_holds
        .lock()
        .map_err(|e| e.to_string())?
        .acquire(instance_id, Instant::now())?;
    debug!(
        "Window hold {} acquired for instance {}",
        hold_id, instance_id
    );
    Ok(hold_id)
}

pub fn release_window_hold(state: &ObsycState, hold_id: u64) -> Result<(), String> {
    state
        .window_holds
        .lock()
        .map_err(|e| e.to_string())?
        .release(hold_id);
    debug!("Window hold {} released", hold_id);
    Ok(())
}

pub fn is_window_held(state: &ObsycState, instance_id: &str) -> Result<bool, String> {
    Ok(state
        .window_holds
        .lock()
        .map_err(|e| e.to_string())?
        .is_held(instance_id, Instant::now()))
}

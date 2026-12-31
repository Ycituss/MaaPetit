//! Desktop IPC adapters. Keep argument names stable for Tauri camelCase decoding.

use log::{debug, info};
use serde_json::Value;
use std::collections::HashMap;
use std::sync::Arc;
use super::notification_ipc_guard::{check_direct_notification_ipc, require_weixin_access, MAX_DIRECT_NOTIFICATION_TITLE_BYTES, MAX_DIRECT_NOTIFICATION_CONTENT_BYTES};
use tauri::{Manager, State};

use obsyc_aggregator::{
    AggregatorError, AggregatorFetchRequest, AggregatorFetchResponse, AggregatorMutateRequest,
    AggregatorMutateResponse, AggregatorState,
};
use obsyc_config::{AppConfigState, ConfigRecoveryNotice};
use obsyc_core::{
    self as runtime, CacheCleanupResult, CleanupStats, ExportClientContext, StorageUsageReport,
};
use obsyc_obsyc::{
    emit_callback_event, emit_state_changed, AgentConfig, ConnectionStatus, ControllerConfig,
    EventBus, InstanceState, LogEntryDto, ObsycState, TaskConfig, TaskStatus, VersionCheckResult,
};
use obsyc_notification::{
    weixin, ChannelDeliveryResult, NotificationChannelResult, NotificationConfig, QqBindPollResult,
    QqBindStartResult,
};
use obsyc_telemetry::{ControllerInfo, TelemetryInitConfig};
use obsyc_update::{ChangesJson, DownloadResult, GitHubFetchError, GitHubRelease};

/// The one window that shows a page from the internet (`capabilities/pearpal-login.json`).
const LOGIN_WINDOW: &str = "pearpal-login";

fn require_page_of_ours(window: &str) -> Result<(), String> {
    if window == LOGIN_WINDOW {
        return Err("The login window may not ask for anything".into());
    }
    Ok(())
}

/// What a browser may ask for as well: a page of ours asks at the same address (`obsyc_web::Inside`). No other page gets here,
/// for Tauri lets none from the internet call a command (`tests/login_window.rs`), and it is Tauri that says which window this one
/// is in. Should a capability allow the login window too much one day, it is refused here all the same.
#[tauri::command]
pub async fn api(
    window: tauri::WebviewWindow,
    inside: State<'_, obsyc_web::Inside>,
    method: String,
    address: String,
    body: Option<Value>,
) -> Result<tauri::ipc::Response, String> {
    require_page_of_ours(window.label())?;
    inside.ask(window.label(), &method, &address, body).await.map(tauri::ipc::Response::new)
}

// ============================================================================
// Aggregator
// ============================================================================

#[tauri::command]
pub async fn aggregator_fetch(
    state: State<'_, Arc<AggregatorState>>,
    request: AggregatorFetchRequest,
) -> Result<AggregatorFetchResponse, String> {
    obsyc_web::publication::fetch(&state, "desktop", request)
        .await
        .map_err(|error| serde_json::json!({"error": error}).to_string())
}

#[tauri::command]
pub async fn aggregator_mutate(
    state: State<'_, Arc<AggregatorState>>,
    request: AggregatorMutateRequest,
) -> Result<AggregatorMutateResponse, AggregatorError> {
    obsyc_web::publication::mutate(&state, "desktop", request, || true).await
}

#[tauri::command]
pub fn aggregator_prepare(legacy: obsyc_web::publication::Snapshot) -> Result<obsyc_web::publication::Snapshot, AggregatorError> {
    obsyc_web::publication::prepare("desktop",legacy)
}

// ============================================================================
// Fishing stats / User routes
// ============================================================================

#[tauri::command]
pub async fn resolve_bot_stats_account(
    selected_account_key: Option<String>,
) -> Result<obsyc_account::BotStatsAccount, String> {
    obsyc_account::resolve_bot_stats_account(selected_account_key).await
}

#[tauri::command]
pub async fn get_fishing_stats_readonly(
    account_key: String,
    bot_account: Option<obsyc_account::BotStatsAccount>,
) -> Result<Value, String> {
    match bot_account {
        Some(account) => obsyc_account::get_bot_fishing_stats_readonly(account_key, account).await,
        None => obsyc_account::get_fishing_stats_readonly(account_key).await,
    }
}

#[tauri::command]
pub fn list_routes() -> Result<Value, String> {
    obsyc_routes::list_routes()
}

#[tauri::command]
pub fn save_user_route(id: String, route: Value) -> Result<String, String> {
    obsyc_routes::save_user_route(&id, &route)
}

#[tauri::command]
pub fn delete_user_route(id: String) -> Result<(), String> {
    obsyc_routes::delete_user_route(&id)
}

// ============================================================================
// Obsyc Core
// ============================================================================

#[tauri::command]
pub fn set_hdr_capture_settings(mode: String, brightness: u16) -> Result<(), String> {
    obsyc_obsyc::set_hdr_capture_settings(&mode, brightness)
}

#[tauri::command]
pub fn obsyc_init(
    state: State<'_, Arc<ObsycState>>,
    lib_dir: Option<String>,
) -> Result<String, String> {
    obsyc_obsyc::init(&state, lib_dir)
}

#[tauri::command]
pub fn obsyc_set_resource_dir(
    state: State<'_, Arc<ObsycState>>,
    resource_dir: String,
) -> Result<(), String> {
    obsyc_obsyc::set_resource_dir(&state, &resource_dir)
}

#[tauri::command]
pub fn obsyc_get_version(state: State<'_, Arc<ObsycState>>) -> Result<String, String> {
    obsyc_obsyc::get_version(&state)
}

#[tauri::command]
pub fn obsyc_check_version(state: State<'_, Arc<ObsycState>>) -> Result<VersionCheckResult, String> {
    obsyc_obsyc::check_version(&state)
}

#[tauri::command]
pub async fn obsyc_request_macos_permissions(
    app: tauri::AppHandle,
    state: State<'_, Arc<ObsycState>>,
    settings: Option<obsyc_obsyc::MacOSPermissionSettings>,
) -> Result<obsyc_obsyc::MacOSPermissions, String> {
    #[cfg(target_os = "macos")]
    {
        let state = state.inner().clone();
        obsyc_obsyc::get_macos_permissions(&state)?;
        let (sender, receiver) = std::sync::mpsc::sync_channel(1);
        app.run_on_main_thread(move || {
            let _ = sender.send(obsyc_obsyc::request_macos_permissions_sync(&state, settings));
        })
        .map_err(|e| e.to_string())?;
        tauri::async_runtime::spawn_blocking(move || receiver.recv().map_err(|e| e.to_string()))
            .await
            .map_err(|e| e.to_string())??
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (app, state, settings);
        Err("MACOS_UNSUPPORTED_PLATFORM".to_string())
    }
}

#[tauri::command]
pub async fn obsyc_connect_controller(
    events: State<'_, Arc<EventBus>>,
    state: State<'_, Arc<ObsycState>>,
    instance_id: String,
    config: ControllerConfig,
    run_id: Option<String>,
) -> Result<i64, String> {
    info!(
        "obsyc_connect_controller called, instance_id: {}",
        instance_id
    );

    let events_for_cb = events.inner().clone();
    let result = obsyc_obsyc::connect_controller(
        state.inner().clone(),
        instance_id.clone(),
        run_id.as_deref(),
        config,
        Arc::new(move |msg, detail| emit_callback_event(&events_for_cb, msg, detail)),
    )
    .await;
    if result.is_ok() {
        emit_state_changed(&events, &instance_id, "connected");
    }
    result
}

#[tauri::command]
pub fn obsyc_get_connection_status(
    state: State<'_, Arc<ObsycState>>,
    instance_id: String,
) -> Result<ConnectionStatus, String> {
    obsyc_obsyc::get_connection_status(&state, &instance_id)
}

#[tauri::command]
pub fn obsyc_load_resource(
    events: State<'_, Arc<EventBus>>,
    state: State<'_, Arc<ObsycState>>,
    instance_id: String,
    paths: Vec<String>,
    run_id: Option<String>,
) -> Result<Vec<i64>, String> {
    let events_for_cb = events.inner().clone();
    let res_ids = obsyc_obsyc::load_resource(
        &state,
        &instance_id,
        &paths,
        run_id.as_deref(),
        Arc::new(move |msg, detail| emit_callback_event(&events_for_cb, msg, detail)),
        Some(events.inner()),
    )?;

    emit_state_changed(&events, &instance_id, "resource-loading");

    Ok(res_ids)
}

#[tauri::command]
pub fn obsyc_is_resource_loaded(
    state: State<'_, Arc<ObsycState>>,
    instance_id: String,
) -> Result<bool, String> {
    obsyc_obsyc::is_resource_loaded(&state, &instance_id)
}

#[tauri::command]
pub fn obsyc_get_resource_hash(
    state: State<'_, Arc<ObsycState>>,
    instance_id: String,
) -> Result<Option<String>, String> {
    obsyc_obsyc::get_resource_hash(&state, &instance_id)
}

#[tauri::command]
pub fn obsyc_run_task(
    project: State<'_, Arc<AppConfigState>>,
    events: State<'_, Arc<EventBus>>,
    state: State<'_, Arc<ObsycState>>,
    instance_id: String,
    task: obsyc_obsyc::TaskConfig,
    run_id: String,
) -> Result<i64, String> {
    let obsyc_obsyc::TaskConfig {
        entry,
        pipeline_override,
        selected_task_id,
        ..
    } = task;
    obsyc_config::reject_sealed_payload(&pipeline_override)?;
    obsyc_app::check_entry(&project, &entry, false)?;
    project.check_task_secrets(&instance_id, &[selected_task_id.as_deref()])?;
    let result = obsyc_obsyc::run_task(
        state.inner(),
        &instance_id,
        &run_id,
        &entry,
        &pipeline_override,
        selected_task_id.as_deref(),
    );
    if result.is_ok() {
        emit_state_changed(&events, &instance_id, "task-started");
    }
    result
}

#[tauri::command]
pub fn obsyc_get_task_status(
    state: State<'_, Arc<ObsycState>>,
    instance_id: String,
    task_id: i64,
) -> Result<TaskStatus, String> {
    obsyc_obsyc::get_task_status(&state, &instance_id, task_id)
}

#[tauri::command]
pub async fn obsyc_begin_manual(
    project: State<'_, Arc<AppConfigState>>,
    events: State<'_, Arc<EventBus>>,
    state: State<'_, Arc<ObsycState>>,
    instance_id: String,
    window: tauri::WebviewWindow,
    desktop_startup: Option<bool>,
) -> Result<String, String> {
    if desktop_startup == Some(true) {
        let startup = window.state::<super::system::DesktopStartup>();
        let expected = startup
            .take_claimed(window.label(), &instance_id)
            .ok_or("自动执行请求已过期")?;
        if obsyc_app::prepare::desktop_startup_queue(&project, &project.snapshot(), &instance_id)
            != Some(expected)
        {
            super::system::startup_finished(window.app_handle());
            return Err("自动执行前配置已变化".into());
        }
        let app = window.app_handle().clone();
        return obsyc_app::begin_desktop_startup(
            &project,
            events.inner().clone(),
            &state,
            instance_id,
            move || super::system::startup_finished(&app),
        )
        .await;
    }
    obsyc_app::begin_manual(&project, events.inner().clone(), &state, instance_id).await
}

#[tauri::command]
pub async fn obsyc_prepare_saved(
    project: State<'_, Arc<AppConfigState>>,
    events: State<'_, Arc<EventBus>>,
    state: State<'_, Arc<ObsycState>>,
    instance_id: String,
    run_id: String,
    revision: u64,
    selected: Vec<String>,
) -> Result<(), String> {
    obsyc_app::prepare::saved(
        &project, &state, &events, &instance_id, &run_id, revision, &selected,
    ).await
}

#[tauri::command]
pub fn obsyc_override_pipeline(
    state: State<'_, Arc<ObsycState>>,
    instance_id: String,
    task_id: i64,
    pipeline_override: String,
) -> Result<bool, String> {
    obsyc_obsyc::override_pipeline(&state, &instance_id, task_id, &pipeline_override)
}

#[tauri::command]
pub fn obsyc_is_running(
    state: State<'_, Arc<ObsycState>>,
    instance_id: String,
) -> Result<bool, String> {
    obsyc_obsyc::get_instance_state(&state, &instance_id).map(|snapshot| snapshot.is_running)
}

#[tauri::command]
pub fn obsyc_post_screencap(
    state: State<'_, Arc<ObsycState>>,
    instance_id: String,
) -> Result<i64, String> {
    obsyc_obsyc::post_screencap(&state, &instance_id)
}

#[tauri::command]
pub fn obsyc_get_cached_image(
    state: State<'_, Arc<ObsycState>>,
    instance_id: String,
) -> Result<String, String> {
    obsyc_obsyc::get_cached_image(&state, &instance_id)
}

// ============================================================================
// Obsyc Agent
// ============================================================================

#[allow(clippy::too_many_arguments)]
#[tauri::command]
pub async fn obsyc_start_tasks(
    project: State<'_, Arc<AppConfigState>>,
    events: State<'_, Arc<EventBus>>,
    state: State<'_, Arc<ObsycState>>,
    instance_id: String,
    run_id: Option<String>,
    tasks: Vec<TaskConfig>,
    agent_configs: Option<Vec<AgentConfig>>,
    cwd: String,
    tcp_compat_mode: bool,
    pi_envs: Option<HashMap<String, String>>,
    reset_state: Option<bool>,
    controller_info: Option<ControllerInfo>,
    saved_revision: Option<u64>,
) -> Result<Vec<i64>, String> {
    let plan = obsyc_app::RunPlan::interactive(
        &state,
        &project,
        obsyc_obsyc::TaskStart {
            instance_id,
            tasks,
            agent_configs,
            cwd,
            tcp_compat_mode,
            pi_envs,
            reset_state: reset_state.unwrap_or(true),
            controller_info,
            remaining_segments: 0,
            extra_pending_selected_ids: Vec::new(),
            all_task_names: None,
        },
        saved_revision,
    )?;
    obsyc_app::start_interactive(plan, &project, events.inner().clone(), &state, run_id).await
}

// ============================================================================
// File Ops & Storage Cleanup
// ============================================================================

#[tauri::command]
pub fn read_local_file(filename: String) -> Result<String, String> {
    runtime::read_local_file(filename)
}

#[tauri::command]
pub fn read_local_file_base64(filename: String) -> Result<String, String> {
    runtime::read_local_file_base64(filename)
}

#[tauri::command]
pub fn preflight(
    project: State<'_, Arc<AppConfigState>>,
    movement: Value,
    tasks: Vec<Value>,
) -> Vec<obsyc_app::preflight::Reminder> {
    obsyc_app::preflight::reminders(
        project.project().map_or(&Value::Null, |p| p.options),
        &movement,
        &tasks,
    )
}

#[tauri::command]
pub fn get_exe_dir() -> Result<String, String> {
    runtime::get_exe_dir()
}

#[tauri::command]
pub fn get_data_dir() -> Result<String, String> {
    runtime::get_data_dir()
}

#[tauri::command]
pub fn clear_log_files(
    state: State<'_, Arc<ObsycState>>,
    exclude_file_name: Option<String>,
    confirmed: bool,
) -> Result<u64, String> {
    let deleted = runtime::clear_log_files(&state, exclude_file_name, confirmed)?;
    crate::debug_trace::clear();
    Ok(deleted + crate::debug_incidents::clear()?)
}

#[tauri::command]
pub async fn cleanup_expired_logs(
    state: State<'_, Arc<ObsycState>>,
    retention_days: u32,
    exclude_file_name: Option<String>,
) -> Result<u64, String> {
    runtime::cleanup_expired_logs(Arc::clone(state.inner()), retention_days, exclude_file_name)
        .await
}

#[tauri::command]
pub fn get_cwd() -> Result<String, String> {
    runtime::get_cwd()
}

#[tauri::command]
pub fn check_exe_path() -> Option<String> {
    runtime::check_exe_path()
}

#[tauri::command]
pub fn set_executable(file_path: String) -> Result<(), String> {
    runtime::set_executable(file_path)
}

#[tauri::command]
pub async fn export_logs(
    project_name: Option<String>,
    project_version: Option<String>,
    client_context: Option<ExportClientContext>,
) -> Result<String, String> {
    let diagnostics = tauri::async_runtime::spawn_blocking(crate::debug_export::diagnostics)
        .await
        .unwrap_or_default();
    runtime::export_logs(project_name, project_version, client_context, diagnostics).await
}

#[tauri::command]
pub async fn trim_log_budgets(
    state: State<'_, Arc<ObsycState>>,
    exclude_file_name: Option<String>,
) -> Result<CleanupStats, String> {
    runtime::trim_log_budgets(Arc::clone(state.inner()), exclude_file_name).await
}

#[tauri::command]
pub async fn get_storage_usage(
    pending_update_path: Option<String>,
) -> Result<StorageUsageReport, String> {
    runtime::get_storage_usage(pending_update_path).await
}

#[tauri::command]
pub async fn cleanup_cache_artifacts(
    app: tauri::AppHandle,
    pending_update_path: Option<String>,
    force_manual: Option<bool>,
) -> Result<CacheCleanupResult, String> {
    let pearpal_window_open = app.get_webview_window(LOGIN_WINDOW).is_some();
    runtime::cleanup_cache_artifacts(pending_update_path, force_manual, pearpal_window_open).await
}

#[tauri::command]
pub async fn clear_unused_webview2_runtime(confirmed: bool) -> Result<CleanupStats, String> {
    runtime::clear_unused_webview2_runtime(confirmed).await
}

// ============================================================================
// State & Logs
// ============================================================================

#[tauri::command]
pub fn obsyc_get_instance_state(
    state: State<'_, Arc<ObsycState>>,
    instance_id: String,
) -> Result<InstanceState, String> {
    debug!(
        "obsyc_get_instance_state called, instance_id: {}",
        instance_id
    );
    obsyc_obsyc::get_instance_state(&state, &instance_id)
}

#[tauri::command]
pub fn log_to_stdout(message: String) {
    obsyc_obsyc::log_to_stdout(&message);
}

#[tauri::command]
pub fn push_log(
    state: State<'_, Arc<ObsycState>>,
    instance_id: String,
    entry: LogEntryDto,
) -> Result<(), String> {
    obsyc_obsyc::push_log(&state, &instance_id, entry)
}

#[tauri::command]
pub fn clear_instance_logs(
    state: State<'_, Arc<ObsycState>>,
    instance_id: String,
) -> Result<(), String> {
    obsyc_obsyc::clear_instance_logs(&state, &instance_id)
}

// ============================================================================
// Credential & MirrorChyan
// ============================================================================

#[tauri::command]
pub fn set_credential(
    events: State<'_, Arc<EventBus>>,
    state: State<'_, Arc<AppConfigState>>,
    kind: String,
    value: String,
) -> Result<obsyc_config::CredentialReceipt, String> {
    obsyc_config::set_credential(
        |revision| obsyc_obsyc::emit_config_changed(&events, revision, None),
        &state,
        kind,
        value,
    )
}

#[tauri::command]
pub fn delete_credential(
    events: State<'_, Arc<EventBus>>,
    state: State<'_, Arc<AppConfigState>>,
    kind: String,
) -> Result<obsyc_config::CredentialReceipt, String> {
    obsyc_config::delete_credential(
        |revision| obsyc_obsyc::emit_config_changed(&events, revision, None),
        &state,
        kind,
    )
}

#[tauri::command]
pub async fn check_mirrorchyan_update(
    state: State<'_, Arc<AppConfigState>>,
    resource_id: String,
    current_version: String,
    channel: Option<String>,
    user_agent: Option<String>,
) -> Result<Value, String> {
    obsyc_update::check_mirrorchyan_update(
        &state,
        resource_id,
        current_version,
        channel,
        user_agent,
    )
    .await
}

// ============================================================================
// Update & Project Patch
// ============================================================================

#[tauri::command]
pub fn begin_update_install(state: State<'_, Arc<ObsycState>>) -> Result<bool, String> {
    obsyc_obsyc::try_begin_update_install(&state)
}

#[tauri::command]
pub fn end_update_install(state: State<'_, Arc<ObsycState>>) -> Result<(), String> {
    obsyc_obsyc::end_update_install(&state)
}

/// 将更新安装期的磁盘 I/O（解压、文件替换、目录清理等）卸载到阻塞线程池，避免阻塞桌面主线程。
async fn run_blocking_update<T, F>(task: F) -> Result<T, String>
where
    T: Send + 'static,
    F: FnOnce() -> Result<T, String> + Send + 'static,
{
    tokio::task::spawn_blocking(task)
        .await
        .map_err(|e| format!("更新任务执行失败: {e}"))?
}

#[tauri::command]
pub async fn extract_zip(zip_path: String, dest_dir: String) -> Result<(), String> {
    run_blocking_update(move || obsyc_update::extract_zip(zip_path, dest_dir)).await
}

#[tauri::command]
pub async fn check_changes_json(extract_dir: String) -> Result<Option<ChangesJson>, String> {
    run_blocking_update(move || obsyc_update::check_changes_json(extract_dir)).await
}

#[tauri::command]
pub async fn move_file_to_old(file_path: String) -> Result<(), String> {
    run_blocking_update(move || obsyc_update::move_file_to_old(file_path)).await
}

#[tauri::command]
pub async fn apply_incremental_update(
    extract_dir: String,
    target_dir: String,
    deleted_files: Vec<String>,
    deleted_dirs: Option<Vec<String>>,
) -> Result<(), String> {
    run_blocking_update(move || {
        obsyc_update::apply_incremental_update(
            extract_dir,
            target_dir,
            deleted_files,
            deleted_dirs,
        )
    })
    .await
}

#[tauri::command]
pub async fn apply_project_patch(
    extract_dir: String,
    target_dir: String,
    new_version: String,
) -> Result<(), String> {
    obsyc_update::apply_project_patch(extract_dir, target_dir, new_version).await
}

#[tauri::command]
pub async fn apply_full_update(extract_dir: String, target_dir: String) -> Result<(), String> {
    run_blocking_update(move || obsyc_update::apply_full_update(extract_dir, target_dir)).await
}

#[tauri::command]
pub async fn cleanup_extract_dir(extract_dir: String) -> Result<(), String> {
    run_blocking_update(move || obsyc_update::cleanup_extract_dir(extract_dir)).await
}

#[tauri::command]
pub async fn fallback_update(
    extract_dir: String,
    target_dir: String,
    new_version: String,
) -> Result<String, String> {
    run_blocking_update(move || {
        obsyc_update::fallback_update(extract_dir, target_dir, new_version)
    })
    .await
}

#[tauri::command]
pub async fn cleanup_update_artifacts(target_dir: String, cache_dir: String) -> Result<(), String> {
    run_blocking_update(move || obsyc_update::cleanup_update_artifacts(target_dir, cache_dir))
        .await
}

// ============================================================================
// Download
// ============================================================================

#[tauri::command]
pub async fn get_github_release_by_version(
    state: State<'_, Arc<AppConfigState>>,
    owner: String,
    repo: String,
    target_version: String,
    custom_mirrors: Option<Vec<String>>,
    custom_mirrors_only: Option<bool>,
) -> Result<Option<GitHubRelease>, GitHubFetchError> {
    let proxy_url = state
        .update_proxy()
        .map_err(|message| GitHubFetchError::InvalidResponse { message })?;
    obsyc_update::get_github_release_by_version(
        &state,
        owner,
        repo,
        target_version,
        proxy_url,
        custom_mirrors,
        custom_mirrors_only,
    )
    .await
}

#[tauri::command]
pub async fn get_github_releases(
    state: State<'_, Arc<AppConfigState>>,
    owner: String,
    repo: String,
    custom_mirrors: Option<Vec<String>>,
    custom_mirrors_only: Option<bool>,
) -> Result<Vec<GitHubRelease>, GitHubFetchError> {
    let proxy_url = state
        .update_proxy()
        .map_err(|message| GitHubFetchError::InvalidResponse { message })?;
    obsyc_update::get_github_releases(
        &state,
        owner,
        repo,
        proxy_url,
        custom_mirrors,
        custom_mirrors_only,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
#[tauri::command]
pub async fn download_file(
    state: State<'_, Arc<AppConfigState>>,
    app: tauri::AppHandle,
    url: String,
    save_path: String,
    total_size: Option<u64>,
    proxy_url: Option<String>,
    expected_sha256: Option<String>,
    custom_mirrors: Option<Vec<String>>,
    custom_mirrors_only: Option<bool>,
) -> Result<DownloadResult, String> {
    let proxy_url = state.desktop_update_proxy(proxy_url, obsyc_update::is_official_asset(&url))?;
    obsyc_update::download_file(
        move |progress| {
            use tauri::Emitter;
            if let Err(error) = app.emit("download-progress", progress) {
                log::error!("Failed to emit download progress: {error}");
            }
        },
        url,
        save_path,
        total_size,
        proxy_url,
        expected_sha256,
        custom_mirrors,
        custom_mirrors_only,
    )
    .await
}

#[tauri::command]
pub fn cancel_download(save_path: String) -> Result<(), String> {
    obsyc_update::cancel_download(save_path)
}

// ============================================================================
// Notifications
// ============================================================================

fn check_weixin(window: &tauri::WebviewWindow) -> Result<(), weixin::Fault> {
    require_weixin_access(window.label(), option_env!("VITE_CLAWBOT_LAB") != Some("1"))
}

#[tauri::command]
pub async fn wx_start(
    window: tauri::WebviewWindow,
    replace_id: Option<String>,
) -> Result<Value, Value> {
    check_weixin(&window).map_err(weixin::Fault::wire)?;
    weixin::start(replace_id).await.map_err(weixin::Fault::wire)
}

#[tauri::command]
pub async fn wx_poll(
    window: tauri::WebviewWindow,
    id: String,
    pin: Option<String>,
) -> Result<Value, Value> {
    check_weixin(&window).map_err(weixin::Fault::wire)?;
    weixin::poll(id, pin).await.map_err(weixin::Fault::wire)
}

#[tauri::command]
pub async fn wx_confirm(window: tauri::WebviewWindow, id: String) -> Result<Value, Value> {
    check_weixin(&window).map_err(weixin::Fault::wire)?;
    weixin::confirm(id).await.map_err(weixin::Fault::wire)
}

#[tauri::command]
pub async fn wx_clear(window: tauri::WebviewWindow, id: String) -> Result<(), Value> {
    check_weixin(&window).map_err(weixin::Fault::wire)?;
    weixin::clear(id).await.map_err(weixin::Fault::wire)
}

#[tauri::command]
pub fn wx_snapshot(window: tauri::WebviewWindow) -> Result<Value, Value> {
    use tauri::{Emitter, Manager};
    check_weixin(&window).map_err(weixin::Fault::wire)?;
    weixin::observe(|| {
        let handle = window.app_handle().clone();
        let label = window.label().to_owned();
        move |value| {
            let _ = handle.emit_to(label.as_str(), "wx-session", value);
        }
    });
    weixin::snapshot().map_err(weixin::Fault::wire)
}

#[tauri::command]
pub async fn wx_restore(window: tauri::WebviewWindow) -> Result<Value, Value> {
    check_weixin(&window).map_err(weixin::Fault::wire)?;
    weixin::restore().await.map_err(weixin::Fault::wire)
}

#[tauri::command]
pub async fn wx_set_automatic(
    window: tauri::WebviewWindow,
    id: String,
    enabled: bool,
) -> Result<(), Value> {
    check_weixin(&window).map_err(weixin::Fault::wire)?;
    weixin::set_automatic(id, enabled).await.map_err(weixin::Fault::wire)
}

#[tauri::command]
pub async fn wx_unlink(window: tauri::WebviewWindow) -> Result<(), Value> {
    check_weixin(&window).map_err(weixin::Fault::wire)?;
    weixin::unlink().await.map_err(weixin::Fault::wire)
}

#[tauri::command]
pub fn private_webhook_access(
    window: tauri::WebviewWindow,
    state: State<'_, Arc<AppConfigState>>,
    spec: obsyc_config::WebhookSpec,
    allow: Option<bool>,
) -> Result<bool, String> {
    if window.label() != "main" {
        return Err("Main window required".into());
    }
    state.private_webhook_access(&spec, allow)
}

#[tauri::command]
pub async fn send_external_notifications(
    window: tauri::WebviewWindow,
    configs: Vec<NotificationConfig>,
    title: String,
    content: String,
) -> Result<Vec<NotificationChannelResult>, &'static str> {
    check_direct_notification_ipc(&window, &configs, &title, &content, false)?;
    Ok(obsyc_notification::send_external_notifications(configs, title, content).await)
}

#[tauri::command]
pub async fn send_external_notifications_v2(
    window: tauri::WebviewWindow,
    configs: Vec<NotificationConfig>,
    title: String,
    content: String,
) -> Result<Vec<ChannelDeliveryResult>, &'static str> {
    check_direct_notification_ipc(&window, &configs, &title, &content, false)?;
    Ok(obsyc_notification::send_external_notifications_v2(configs, title, content).await)
}

#[tauri::command]
pub async fn test_external_notification(
    window: tauri::WebviewWindow,
    config: NotificationConfig,
    title: String,
    content: String,
) -> Result<(), String> {
    check_direct_notification_ipc(&window, std::slice::from_ref(&config), &title, &content, false)?;
    obsyc_notification::test_external_notification(config, title, content).await
}

#[tauri::command]
pub async fn test_external_notification_v2(
    window: tauri::WebviewWindow,
    state: State<'_, Arc<AppConfigState>>,
    config: NotificationConfig,
    locale: Option<String>,
) -> Result<ChannelDeliveryResult, &'static str> {
    check_direct_notification_ipc(&window, std::slice::from_ref(&config), "", "", true)?;
    Ok(obsyc_app::test_notification(&state, config, locale).await)
}

#[tauri::command]
pub async fn desktop_notification(
    window: tauri::WebviewWindow,
    state: State<'_, Arc<AppConfigState>>,
    enabled: Option<bool>,
    test: bool,
    locale: Option<String>,
) -> Result<
    (
        bool,
        obsyc_notification::desktop::Capability,
        Option<ChannelDeliveryResult>,
    ),
    &'static str,
> {
    use obsyc_notification::desktop;
    if window.label() != "main" || (test && enabled.is_some()) {
        return Err("Invalid desktop request");
    }
    let (active, capability) =
        tokio::task::spawn_blocking(move || desktop::settings(enabled, test))
            .await
            .map_err(|_| "Desktop unavailable")??;
    if !test {
        return Ok((active, capability, None));
    }
    let receipt = obsyc_app::test_notification(&state, desktop::sample(), locale).await;
    let (active, capability) = tokio::task::spawn_blocking(|| desktop::settings(None, false))
        .await
        .map_err(|_| "Desktop unavailable")?
        .unwrap_or((active, capability));
    Ok((active, capability, Some(receipt)))
}

#[tauri::command]
pub fn notification_delivery_history(
    window: tauri::WebviewWindow,
    state: State<'_, Arc<AppConfigState>>,
) -> Result<obsyc_app::DeliveryHistorySnapshot, &'static str> {
    if window.label() != "main" {
        return Err("Notification history requires the main window");
    }
    Ok(obsyc_app::notification_delivery_history(&state))
}

#[tauri::command]
pub async fn qq_bind_start() -> Result<QqBindStartResult, String> {
    obsyc_notification::qq_bind_start().await
}

#[tauri::command]
pub async fn qq_bind_poll(session_id: String) -> Result<QqBindPollResult, String> {
    obsyc_notification::qq_bind_poll(session_id).await
}

#[tauri::command]
pub async fn qq_botkey_start(
    state: State<'_, Arc<AppConfigState>>,
    credentials: obsyc_app::qq_botkey::Credentials,
) -> Result<obsyc_app::qq_botkey::Start, String> {
    Ok(obsyc_app::qq_botkey::start(state.inner().clone(), credentials))
}

// ============================================================================
// App Config & Telemetry
// ============================================================================

#[tauri::command]
pub fn read_config(state: State<'_, Arc<AppConfigState>>) -> Result<serde_json::Value, String> {
    state.desktop_config()
}

/// Commit before notifying subscribers.
#[tauri::command]
pub fn save_config(
    events: State<'_, Arc<obsyc_obsyc::EventBus>>,
    state: State<'_, Arc<AppConfigState>>,
    revision: u64,
    config: serde_json::Value,
    change: Option<String>,
    degraded: Option<bool>,
) -> Result<obsyc_config::CommitReceipt, obsyc_config::CommitError> {
    let next = state.save_desktop(revision, config, degraded.unwrap_or(false))?;
    obsyc_obsyc::emit_config_changed(&events, next.revision, change);
    Ok(next)
}

#[tauri::command]
pub fn take_config_recovery_notice(
    state: State<'_, Arc<AppConfigState>>,
) -> Result<Option<ConfigRecoveryNotice>, String> {
    state.take_recovery_notice()
}

#[tauri::command]
pub async fn telemetry_init(config: TelemetryInitConfig) {
    obsyc_telemetry::telemetry_init(config).await;
}

#[tauri::command]
pub async fn telemetry_set_enabled(enabled: bool, route_telemetry_enabled: Option<bool>) {
    obsyc_telemetry::telemetry_set_enabled(enabled, route_telemetry_enabled).await;
}

/// Copy a desktop file into the managed background store.
#[tauri::command]
pub fn import_background(
    state: State<'_, Arc<AppConfigState>>,
    path: std::path::PathBuf,
) -> Result<String, String> {
    obsyc_assets::import(state.data(), &path).map_err(|e| e.to_string())
}

/// Resolve a managed background for the desktop WebView.
#[tauri::command]
pub fn read_background(
    state: State<'_, Arc<AppConfigState>>,
    name: String,
) -> Result<tauri::ipc::Response, String> {
    obsyc_assets::background(state.data(), &name)
        .map(|asset| tauri::ipc::Response::new(asset.bytes))
        .map_err(|e| e.to_string())
}

/// Both transports parse imports as constrained business changes, including desktop imports.
#[tauri::command]
pub fn config_import(
    state: State<'_, Arc<AppConfigState>>,
    events: State<'_, Arc<EventBus>>,
    payload: obsyc_config::ConfigChange,
) -> Result<u64, obsyc_config::CommitError> {
    let revision = state.apply_web(payload)?.revision;
    obsyc_obsyc::emit_config_changed(&events, revision, None);
    Ok(revision)
}

#[tauri::command]
pub async fn aggregator_capture_shop_item(
    state: State<'_, Arc<ObsycState>>,
) -> Result<obsyc_obsyc::shop_ocr::ShopOcrCaptureResult, String> {
    obsyc_obsyc::shop_ocr::aggregator_capture_shop_item_impl(state.inner()).await
}

#[tauri::command]
pub async fn aggregator_release_shop_ocr() -> Result<(), String> {
    obsyc_obsyc::shop_ocr::aggregator_release_shop_ocr_impl().await;
    Ok(())
}

#[tauri::command]
pub async fn obsyc_capture_frame_size(
    state: State<'_, Arc<ObsycState>>,
    instance_id: String,
) -> Result<[u32; 2], String> {
    // Screenshot + wait is blocking FFI work. Keep it off the Tauri async thread and
    // let `capture_frame_size_impl` release the instances lock before waiting.
    let state = state.inner().clone();
    tauri::async_runtime::spawn_blocking(move || {
        obsyc_obsyc::capture_frame_size(&state, &instance_id)
    })
    .await
    .map_err(|error| error.to_string())?
}

#[tauri::command]
pub fn reset_locked_config_secrets(
    events: State<'_, Arc<obsyc_obsyc::EventBus>>,
    state: State<'_, Arc<AppConfigState>>,
    revision: u64,
    change: String,
) -> Result<u64, obsyc_config::CommitError> {
    let next = state.reset_locked(revision)?;
    obsyc_obsyc::emit_config_changed(&events, next, Some(change));
    Ok(next)
}

/// 前端按内置格式生成钓鱼统计小结后，由指令网关按发起通道（QQ/微信）发回私聊。
#[tauri::command]
pub async fn qq_stats_reply(
    project: State<'_, Arc<AppConfigState>>,
    request_id: String,
    plain: String,
    markdown: Option<String>,
) -> Result<(), String> {
    obsyc_app::bot::complete_stats(&project, &request_id, &plain, markdown.as_deref()).await
}

/// 桌面端执行启动前复核请求 ID、期限、开关、绑定和实例。
#[tauri::command]
pub fn qq_start_check(project: State<'_, Arc<AppConfigState>>, request_id: String) -> bool {
    obsyc_app::bot::validate_start_request(&project, &request_id).is_ok()
}

/// 预检完成后认领一次性执行资格；失败会撤销尚未执行的请求。
#[tauri::command]
pub fn qq_start_claim(project: State<'_, Arc<AppConfigState>>, request_id: String) -> bool {
    obsyc_app::bot::claim_start_request(&project, &request_id).is_ok()
}

/// 桌面端完成 QQ/微信启动请求后回传真实结果。
#[tauri::command]
pub async fn qq_start_result(
    project: State<'_, Arc<AppConfigState>>,
    request_id: String,
    status: String,
    reason: Option<String>,
) -> Result<(), String> {
    obsyc_app::bot::complete_start(&project, &request_id, &status, reason.as_deref()).await
}

#[tauri::command]
pub async fn subscription_notification_available(
    window: tauri::WebviewWindow,
    state: State<'_, Arc<AppConfigState>>,
) -> Result<bool, &'static str> {
    if window.label() != "main" {
        return Ok(false);
    }
    let config = Arc::clone(state.inner());
    tokio::task::spawn_blocking(move || obsyc_app::subscription_notification_available(&config))
        .await
        .map_err(|_| "Subscription check failed")
}

#[tauri::command]
pub async fn begin_subscription_notification(
    window: tauri::WebviewWindow,
    state: State<'_, Arc<AppConfigState>>,
    kind: obsyc_app::SubscriptionKind,
) -> Result<Option<obsyc_app::SubscriptionNotification>, &'static str> {
    if window.label() != "main" {
        return Ok(None);
    }
    let config = Arc::clone(state.inner());
    let star = (kind == obsyc_app::SubscriptionKind::StarOrder)
        .then(super::overlay::star_order::claim);
    tokio::task::spawn_blocking(move || match star {
        Some(grant) => obsyc_app::begin_star_order(&config, grant?),
        None => obsyc_app::begin_subscription_notification(&config, kind),
    })
    .await
    .map_err(|_| "Subscription preparation failed")
}

#[tauri::command]
pub async fn submit_subscription_notification(
    window: tauri::WebviewWindow,
    state: State<'_, Arc<AppConfigState>>,
    token: String,
    title: String,
    body: String,
) -> Result<Vec<obsyc_notification::ChannelDeliveryResult>, String> {
    if window.label() != "main" {
        return Err("仅桌面主窗口可提交订阅提醒".into());
    }
    if title.len() > MAX_DIRECT_NOTIFICATION_TITLE_BYTES
        || body.len() > MAX_DIRECT_NOTIFICATION_CONTENT_BYTES
    {
        return Err("Notification content too large".into());
    }
    Ok(obsyc_app::submit_subscription_notification(&state, &token, title, body).await)
}

#[tauri::command]
pub fn cancel_subscription_notification(window: tauri::WebviewWindow, token: String) {
    if window.label() == "main" {
        obsyc_app::cancel_subscription_notification(&token);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_login_window_asks_for_nothing() {
        let capability: Value = serde_json::from_str(include_str!("../../capabilities/pearpal-login.json")).unwrap();
        assert_eq!(capability["windows"], serde_json::json!([LOGIN_WINDOW]));
        assert!(require_page_of_ours(LOGIN_WINDOW).is_err());
        assert!(require_page_of_ours("main").is_ok());
    }
}

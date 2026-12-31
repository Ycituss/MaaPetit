//! 匿名遥测（数据埋点）模块
//!
//! 基于 Sentry Rust SDK，向资源作者在 `interface.json` 的 `telemetry.sentry.dsn`
//! 指定的 Sentry 项目上报崩溃与任务运行统计。
//!
//! 设计要点：
//! - DSN 仅来自 interface.json 的 `telemetry.sentry.dsn`；空 DSN 或未开启时不初始化、不上报。
//! - 初始化发生在 Tauri `setup()`（早于前端），使 WebView 起来之前的崩溃也能覆盖。
//! - 用户开关（帮助改进软件）与构建期闸门（调试 / 开发版本）都在本模块判定。
//! - `send_default_pii = false`；结构化日志与截图附件均随现有“帮助改进软件”开关启停。
//! - 网络：SDK 后台异步发送、队列有界，退出时单独限制整个遥测收尾的等待时间。
//! - 事件模型：一次进程运行 = 一个 Session（Release Health），
//!   一次整批运行 = 一个 Transaction，每个 SavedTask = 一个 child Span，
//!   每个需要上报的 pipeline 节点 = 该任务 Span 下的一个 child Span。
//! - 节点是否上报由 PI v2.9.1 的 `focus.trace` 决定：失败节点默认报，其余消息需显式开启。
//! - 外层 SavedTask 终态失败时再产生一条可聚类的 Error Event，并可附任务级诊断证据。

mod hardware;
mod lifecycle;
#[cfg(target_os = "linux")]
mod linux_transport;
mod logs;
#[cfg(test)]
mod tests;

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use sentry::protocol::SpanStatus;
use serde::Deserialize;
use sha2::{Digest, Sha256};

use self::hardware::{cached_hardware, HardwareInfo};
use self::lifecycle::Lifecycle;
use super::task_diagnostics::{
    self, DiagnosticLogs, ImageBundle, ImageBundleError, RouteTelemetryStart, TaskEvidenceStart,
};
use crate::ControllerInfo;
use obsyc_storage::get_logs_dir;
use obsyc_config::AppConfigState;

/// Sentry 客户端守卫；持有期间遥测生效，置为 None 即关闭并 flush。
static TELEMETRY_GUARD: Mutex<Option<sentry::ClientInitGuard>> = Mutex::new(None);
/// 最近一次初始化配置，供运行时重新开启使用。
static TELEMETRY_CONFIG: Mutex<Option<TelemetryInitConfig>> = Mutex::new(None);
static LIFECYCLE: LazyLock<Lifecycle> = LazyLock::new(Lifecycle::new);
/// 错误与运行诊断开关（崩溃、任务 Span、失败事件与截图）。
static DIAGNOSTICS_ENABLED: AtomicBool = AtomicBool::new(true);
/// 每次用户切换错误诊断开关时递增，用于在途外部截图上传立即取消。
static DIAGNOSTICS_CONSENT_EPOCH: AtomicU64 = AtomicU64::new(0);
/// 路线与坐标调优遥测开关（航点偏移、脱困与采集交互统计）。
static ROUTE_TELEMETRY_ENABLED: AtomicBool = AtomicBool::new(true);
/// 匿名机器 ID（计算一次后复用，同时作为 Sentry user.id）。
static MACHINE_ID: OnceLock<String> = OnceLock::new();
/// 最新完整性校验结果（status, reason），用于给遥测事件与日志打标签。
static INTEGRITY_TAGS: Mutex<Option<(String, String)>> = Mutex::new(None);
/// 进行中的运行遥测状态，按 instance_id 索引。
static RUNS: Mutex<BTreeMap<String, RunState>> = Mutex::new(BTreeMap::new());
/// 每次有运行或任务开始时递增。失败截图补采只允许在创建快照的 epoch
/// 内发布结果，因此后续任务无法污染前一个任务的证据。
static EVIDENCE_EPOCH: AtomicU64 = AtomicU64::new(0);
/// 退出或用户关闭遥测后不再接受新的附件 worker。
static FAILURE_WORKERS_CLOSING: AtomicBool = AtomicBool::new(false);
/// 串行化失败事件提交与 Sentry guard 的释放，避免退出竞态丢事件。
static FAILURE_EVENT_SEND_LOCK: Mutex<()> = Mutex::new(());
/// 待完成的附件 worker；退出时从这里生成无附件兜底事件。
static PENDING_FAILURE_WORKERS: OnceLock<PendingFailureWorkers> = OnceLock::new();

/// 前端传入的初始化配置（camelCase 对应 invoke 参数）。
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TelemetryInitConfig {
    /// Sentry DSN；空字符串表示不启用。
    pub dsn: String,
    /// 是否启用错误与运行诊断（用户 opt-in 且非调试版）。
    pub enabled: bool,
    /// 是否启用路线与坐标调优遥测（默认开启）。
    #[serde(default = "default_true")]
    pub route_telemetry_enabled: bool,
    /// release：MXU@<mxuVersion>+<appName>@<appVersion>。
    pub release: String,
    /// 环境标签，如 stable/beta/production。
    pub environment: String,
    /// 是否启用性能 / 事务上报。
    pub tracing: bool,
    /// 事务采样率 0~1。
    pub traces_sample_rate: f32,
    /// 节点 Span 按运行采样 0~1；任务级 Span 不受影响，用于统计成功率。
    #[serde(default = "default_sample_rate")]
    pub node_trace_sample_rate: f32,
    /// 失败截图附件独立采样率 0~1；Error Event 与结构化日志不受此值影响。
    #[serde(default = "default_sample_rate")]
    pub failure_attachments_sample_rate: f32,
    /// 可选：失败诊断截图包独立上传端点（HTTPS，以 /upload 结尾）。
    #[serde(default)]
    pub failure_upload_endpoint: String,
    /// 资源项目名（interface.name）。
    pub app_name: String,
    /// 资源项目版本（interface.version）。
    pub app_version: String,
    /// MXU 本体版本。
    pub mxu_version: String,
}

/// 单次整批运行的遥测状态。
struct RunState {
    /// 单次整批运行的随机关联 ID，同时写入本地日志与 Sentry。
    run_id: String,
    /// 整批运行对应的 Transaction。
    transaction: sentry::TransactionOrSpan,
    /// 每个 SavedTask（obsyc_task_id）对应的 child Span。
    children: HashMap<i64, sentry::TransactionOrSpan>,
    /// 已提交任务的元数据（obsyc_task_id → 任务名与选项摘要）。
    metas: HashMap<i64, TaskMeta>,
    /// 各任务当前 pipeline 步骤的起点（obsyc_task_id → 节点 id 与开始时刻），用于算出在失败节点上卡了多久。
    last_steps: HashMap<i64, (i64, Instant)>,
    /// 各任务直接观测到的失败节点数（obsyc_task_id → 计数），用于失败事件摘要。
    failed_nodes: HashMap<i64, u32>,
    /// 各任务已上报的节点数（obsyc_task_id → 计数），用于限流。
    traced_nodes: HashMap<i64, u32>,
    /// 各外层任务第一个直接观测到的失败节点，用于按根因稳定分组。
    failure_signals: HashMap<i64, FailureSignal>,
    /// 各外层任务最后一个直接观测到的失败节点，作为终态上下文保留。
    terminal_failure_signals: HashMap<i64, FailureSignal>,
    /// 各外层任务的运行时间和可选文件边界。
    task_runtime: HashMap<i64, TaskRuntime>,
    /// 当前正在执行的外层 SavedTask id。
    ///
    /// Tasker 用单线程 AsyncRunner 串行执行 posted task，同一时刻至多一个，
    /// 因此嵌套 `Context::run_task` 中失败的节点可据此归属回外层任务的 Span。
    active_task: Option<i64>,
    /// Transaction 级 tag，在 finish 时通过临时 scope 应用（SDK 未提供直接设置 tag 的接口）。
    tags: BTreeMap<String, String>,
    /// 是否已有任务失败。
    has_failed: bool,
    /// 本次运行是否上报节点 Span。
    trace_nodes: bool,
    /// 本次运行创建时的项目与截图附件配置，避免运行中切换项目导致事件错配。
    event_config: FailureEventConfig,
}

#[derive(Debug, Clone, Default)]
struct FailureEventConfig {
    app_name: String,
    app_version: String,
    mxu_version: String,
    node_trace_sample_rate: f32,
    failure_attachments_sample_rate: f32,
    failure_upload_endpoint: String,
}

impl From<&TelemetryInitConfig> for FailureEventConfig {
    fn from(config: &TelemetryInitConfig) -> Self {
        Self {
            app_name: config.app_name.clone(),
            app_version: config.app_version.clone(),
            mxu_version: config.mxu_version.clone(),
            node_trace_sample_rate: config.node_trace_sample_rate.clamp(0.0, 1.0),
            failure_attachments_sample_rate: config.failure_attachments_sample_rate.clamp(0.0, 1.0),
            failure_upload_endpoint: config.failure_upload_endpoint.trim().to_string(),
        }
    }
}

struct TaskRuntime {
    started_at: Instant,
    started_wall_time: SystemTime,
    evidence_start: Option<TaskEvidenceStart>,
    route_telemetry_start: Option<RouteTelemetryStart>,
    evidence_isolated: bool,
    evidence_epoch: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct FailureSignal {
    node: String,
    stage: String,
    source_task_id: i64,
    node_id: Option<i64>,
    duration_ms: Option<u64>,
}

#[derive(Clone)]
struct TaskFailureReport {
    run_id: String,
    obsyc_task_id: i64,
    task: TaskMeta,
    duration_ms: Option<u64>,
    started_wall_time: Option<SystemTime>,
    failure: Option<FailureSignal>,
    terminal_failure: Option<FailureSignal>,
    failed_node_count: u32,
    trace_context: Option<sentry::protocol::TraceContext>,
    tags: BTreeMap<String, String>,
    event_config: FailureEventConfig,
    evidence_start: Option<TaskEvidenceStart>,
    evidence_isolated: bool,
    evidence_epoch: u64,
}

struct PendingFailureWorkers {
    next_id: AtomicU64,
    reports: Mutex<BTreeMap<u64, TaskFailureReport>>,
    idle: Condvar,
}

impl PendingFailureWorkers {
    fn new() -> Self {
        Self {
            next_id: AtomicU64::new(1),
            reports: Mutex::new(BTreeMap::new()),
            idle: Condvar::new(),
        }
    }

    fn register(&self, report: TaskFailureReport) -> Option<u64> {
        let mut reports = self
            .reports
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if FAILURE_WORKERS_CLOSING.load(Ordering::SeqCst) {
            return None;
        }
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        reports.insert(id, report);
        Some(id)
    }

    fn take(&self, id: u64) -> Option<TaskFailureReport> {
        let report = self
            .reports
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .remove(&id);
        if report.is_some() {
            self.idle.notify_all();
        }
        report
    }

    fn wait_until_idle(&self, timeout: Duration) -> bool {
        let reports = self
            .reports
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if reports.is_empty() {
            return true;
        }
        let (reports, _) = self
            .idle
            .wait_timeout_while(reports, timeout, |reports| !reports.is_empty())
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        reports.is_empty()
    }

    fn drain(&self) -> Vec<TaskFailureReport> {
        let reports = std::mem::take(
            &mut *self
                .reports
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner()),
        );
        if !reports.is_empty() {
            self.idle.notify_all();
        }
        reports.into_values().collect()
    }

    fn cancel_all(&self) {
        self.drain();
    }
}

/// 单个任务最多上报的节点数（失败节点与 `trace` 显式开启的节点共用这份预算）。
///
/// SDK 对单个 Transaction 有 1000 个 Span 的硬上限且超出后静默丢弃，
/// 这里与该上限对齐，避免本侧更早截断。
const MAX_TRACED_NODES_PER_TASK: u32 = 1000;
/// 退出时给已经开始压缩的附件一个短暂完成窗口；超时则发送无附件兜底事件。
const FAILURE_WORKER_DRAIN_TIMEOUT: Duration = Duration::from_millis(750);
/// 宿主退出时等待遥测的总时限，覆盖附件收尾、SDK 的 1 秒 flush 和传输线程析构。
pub const TELEMETRY_EXIT_TIMEOUT: Duration = Duration::from_secs(2);
/// ObsycFramework may finish writing an on_error screenshot shortly after the terminal
/// callback. Poll only inside the task's evidence epoch and stop promptly on shutdown.
const IMAGE_SETTLE_TIMEOUT: Duration = Duration::from_secs(1);
const IMAGE_SETTLE_INTERVAL: Duration = Duration::from_millis(100);

/// 单个 SavedTask 的遥测元数据，由前端在提交任务时给出。
#[derive(Debug, Clone, Default)]
pub struct TaskMeta {
    /// interface 任务名，作为 Span 的 description。
    pub name: String,
    /// 已脱敏的选项摘要。
    pub options: BTreeMap<String, String>,
}

const fn default_sample_rate() -> f32 {
    1.0
}

const fn default_true() -> bool {
    true
}

fn sync_feature_flags(enabled: bool, route_enabled: bool) {
    let prev = DIAGNOSTICS_ENABLED.swap(enabled, Ordering::SeqCst);
    if prev != enabled {
        DIAGNOSTICS_CONSENT_EPOCH.fetch_add(1, Ordering::SeqCst);
    }
    ROUTE_TELEMETRY_ENABLED.store(route_enabled, Ordering::SeqCst);
}

fn pending_failure_workers() -> &'static PendingFailureWorkers {
    PENDING_FAILURE_WORKERS.get_or_init(PendingFailureWorkers::new)
}

/// 遥测是否处于激活状态（已初始化且客户端存在）。
pub fn is_active() -> bool {
    TELEMETRY_GUARD.lock().map(|g| g.is_some()).unwrap_or(false)
}

/// 错误与运行诊断是否处于激活状态。
pub fn is_diagnostics_active() -> bool {
    is_active() && DIAGNOSTICS_ENABLED.load(Ordering::Relaxed)
}

/// 路线与坐标调优遥测是否处于激活状态。
pub fn is_route_telemetry_active() -> bool {
    is_active() && ROUTE_TELEMETRY_ENABLED.load(Ordering::Relaxed)
}

/// 每个进程首次加载失败时报告，绑定错误与失败后的独立诊断分开保留。
pub fn capture_library_load_failure(
    path: Option<&std::path::Path>,
    error: &str,
    diagnostics: &serde_json::Value,
) -> bool {
    if !is_diagnostics_active() {
        return false;
    }
    let mut event = sentry::protocol::Event {
        message: Some("ObsycFramework library failed to load".to_string()),
        level: sentry::Level::Error,
        logger: Some("mxu.framework".to_string()),
        fingerprint: Cow::Owned(vec![Cow::Borrowed("mxu-framework-load-failure")]),
        ..Default::default()
    };
    event.extra.insert("loader.error".to_string(), error.into());
    event
        .extra
        .insert("loader.diagnostics".to_string(), diagnostics.clone());
    if let Some(category) = diagnostics["category"].as_str() {
        event
            .tags
            .insert("loader.category".to_string(), category.to_string());
    }
    if let Some(path) = path {
        event.extra.insert(
            "library.path".to_string(),
            path.to_string_lossy().into_owned().into(),
        );
    }
    sentry::capture_event(event);
    true
}

/// 启动期初始化，在 Tauri `setup()` 中调用（interface / config 加载之后）。
///
/// 相比等前端 `telemetry_init`，这里能覆盖 WebView2 缺失、interface 解析失败等
/// 启动即崩的场景。启动与设置开关均使用进程级 Hub，退出时在同一个 Hub 上结束 Session。
pub fn init_at_startup(app_config: &AppConfigState) {
    // 无论是否启用都记录：用户反馈问题时可凭这行在 Sentry 后台按 user.id 定位
    log::info!(
        "[telemetry] 匿名机器 ID (Sentry user.id) = {}",
        machine_id()
    );

    let Some(config) = build_startup_config(app_config) else {
        log::info!("[telemetry] interface 未声明 telemetry.sentry.dsn，跳过初始化");
        return;
    };

    if is_blocked_by_build(&config.app_version) {
        log::info!("[telemetry] 调试 / 开发版本，跳过初始化（MXU_TELEMETRY_FORCE=1 可放行）");
        return;
    }

    if let Some(sequence) = publish_config(config) {
        reconcile_telemetry(sequence);
    }
}

/// 从已加载的 interface + config 组装初始化参数；未声明 DSN 时返回 None。
fn build_startup_config(app_config: &AppConfigState) -> Option<TelemetryInitConfig> {
    let project_interface = app_config.project()?;
    let sentry_cfg = project_interface.sentry;
    let dsn = sentry_cfg.get("dsn")?.as_str()?.trim().to_string();
    if dsn.is_empty() {
        return None;
    }

    let app_name = app_config.loaded_project_name().unwrap_or_default().to_string();
    let app_version = project_interface.version.unwrap_or("0.0.0").to_string();

    // 用户开关缺省视为开启，与前端 `helpImproveSoftware ?? true` 一致
    let (enabled, route_telemetry_enabled, channel) = {
        let config = app_config.snapshot().value;
        let settings = config.get("settings");
        let enabled = settings
            .and_then(|s| s.get("helpImproveSoftware"))
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        let route_telemetry_enabled = false;
        let channel = settings
            .and_then(|s| s.get("mirrorChyan"))
            .and_then(|m| m.get("channel"))
            .and_then(|v| v.as_str())
            .unwrap_or("production")
            .to_string();
        (enabled, route_telemetry_enabled, channel)
    };

    let mxu_version = env!("CARGO_PKG_VERSION").to_string();

    Some(TelemetryInitConfig {
        dsn,
        enabled,
        route_telemetry_enabled,
        release: format!("MXU@{mxu_version}+{app_name}@{app_version}"),
        environment: sentry_cfg
            .get("environment")
            .and_then(|v| v.as_str())
            .map(str::to_string)
            .unwrap_or(channel),
        tracing: sentry_cfg
            .get("tracing")
            .and_then(|v| v.as_bool())
            .unwrap_or(true),
        traces_sample_rate: sentry_cfg
            .get("traces_sample_rate")
            .and_then(|v| v.as_f64())
            .unwrap_or(1.0) as f32,
        node_trace_sample_rate: sentry_cfg
            .get("node_trace_sample_rate")
            .and_then(|v| v.as_f64())
            .unwrap_or(1.0) as f32,
        failure_attachments_sample_rate: sentry_cfg
            .get("failure_attachments_sample_rate")
            .and_then(|v| v.as_f64())
            .unwrap_or(1.0) as f32,
        failure_upload_endpoint: sentry_cfg
            .get("failure_upload_endpoint")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string(),
        app_name,
        app_version,
        mxu_version,
    })
}

/// 构建期闸门：调试 / 开发版本一律不上报，`MXU_TELEMETRY_FORCE=1` 用于本地联调放行。
fn is_blocked_by_build(app_version: &str) -> bool {
    if std::env::var("MXU_TELEMETRY_FORCE").is_ok_and(|v| v == "1") {
        return false;
    }
    cfg!(debug_assertions) || is_debug_version(app_version)
}

/// 资源项目版本是否为非正式版本，与前端 `isDebugVersion` 保持一致。
fn is_debug_version(version: &str) -> bool {
    if version.is_empty() {
        return false;
    }
    if version == "DEBUG_VERSION" {
        return true;
    }

    let normalized = version.trim_start_matches(['v', 'V']);

    if let Ok(parsed) = semver::Version::parse(normalized) {
        if parsed.pre.is_empty() {
            return false;
        }
        // 仅 beta / rc 属于对外预发布，其余（ci.123、alpha.1 等）按调试版处理
        return !parsed
            .pre
            .as_str()
            .split('.')
            .any(|tag| tag == "beta" || tag == "rc");
    }

    // 与前端一致：无法解析的版本不额外限制，也不以 1.0.0 为最低版本。
    false
}

fn publish_config(config: TelemetryInitConfig) -> Option<u64> {
    LIFECYCLE.request(|| {
        sync_feature_flags(config.enabled, config.route_telemetry_enabled);
        *TELEMETRY_CONFIG.lock().unwrap() = Some(config);
    })
}

/// 校正遥测配置的核心实现（不依赖 Tauri）；启动期已初始化时仅更新缓存与开关，不重复建客户端。
pub async fn telemetry_init(config: TelemetryInitConfig) {
    if let Some(sequence) = publish_config(config) {
        reconcile_in_background(sequence).await;
    }
}

/// 运行时切换遥测子开关的核心实现（不依赖 Tauri）。
pub async fn telemetry_set_enabled(enabled: bool, route_telemetry_enabled: Option<bool>) {
    let sequence = LIFECYCLE.request(|| {
        let route_enabled = route_telemetry_enabled
            .unwrap_or_else(|| ROUTE_TELEMETRY_ENABLED.load(Ordering::SeqCst));
        sync_feature_flags(enabled, route_enabled);
        if let Some(config) = TELEMETRY_CONFIG
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .as_mut()
        {
            config.enabled = enabled;
            config.route_telemetry_enabled = route_enabled;
        }
    });
    if let Some(sequence) = sequence {
        reconcile_in_background(sequence).await;
    }
}

async fn reconcile_in_background(sequence: u64) {
    if let Err(err) = tokio::task::spawn_blocking(move || reconcile_telemetry(sequence)).await {
        log::warn!("[telemetry] 无法更新客户端启停状态: {err}");
    }
}

fn desired_telemetry_config() -> Option<TelemetryInitConfig> {
    if !DIAGNOSTICS_ENABLED.load(Ordering::SeqCst)
        && !ROUTE_TELEMETRY_ENABLED.load(Ordering::SeqCst)
    {
        return None;
    }
    TELEMETRY_CONFIG
        .lock()
        .unwrap()
        .as_ref()
        .filter(|config| !config.dsn.trim().is_empty() && !is_blocked_by_build(&config.app_version))
        .cloned()
}

fn reconcile_telemetry(sequence: u64) {
    LIFECYCLE.reconcile(sequence, desired_telemetry_config, is_active, |config| {
        // Sentry 默认绑定当前线程的 Hub，后台启停仍需使用进程级 Hub。
        sentry::Hub::run(sentry::Hub::main(), || match config {
            Some(config) => do_init(&config),
            None => shutdown_telemetry_client(),
        });
    });
}

fn shutdown_telemetry_client() {
    FAILURE_WORKERS_CLOSING.store(true, Ordering::SeqCst);
    let _send_guard = FAILURE_EVENT_SEND_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    // 用户主动关闭后不得再发送排队中的事件或附件。
    pending_failure_workers().cancel_all();
    close_telemetry_client();
    // 清理进行中的运行状态，避免悬挂事务
    if let Ok(mut runs) = RUNS.lock() {
        runs.clear();
    }
}

/// 应用退出收尾：结束悬挂的 Transaction 与 Session，并 flush 队列。
///
/// 由 `RunEvent::Exit` 调用。最小化到托盘不算退出，不在那里收尾。
pub fn on_app_exit() {
    LIFECYCLE.exit(TELEMETRY_EXIT_TIMEOUT, || {
        if is_active() {
            sentry::Hub::run(sentry::Hub::main(), finish_telemetry_on_exit);
        }
    });
}

fn finish_telemetry_on_exit() {
    FAILURE_WORKERS_CLOSING.store(true, Ordering::SeqCst);

    // 退出时仍在跑的整批运行按取消收尾，避免整条 Transaction 丢失
    let pending: Vec<String> = RUNS
        .lock()
        .map(|runs| runs.keys().cloned().collect())
        .unwrap_or_default();
    for instance_id in pending {
        finish_run(&instance_id, Some(SpanStatus::Cancelled));
    }

    let workers = pending_failure_workers();
    let workers_completed = workers.wait_until_idle(FAILURE_WORKER_DRAIN_TIMEOUT);
    let _send_guard = FAILURE_EVENT_SEND_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    // Worker 超时后保留 Error Event，日志与截图证据会明确标记为不可用。发送锁保证后台线程
    // 无法在这里与 guard 释放交错，也不会产生重复事件。
    let fallback_reports = if is_diagnostics_active() {
        workers.drain()
    } else {
        workers.cancel_all();
        Vec::new()
    };
    let fallback_count = fallback_reports.len();
    for report in fallback_reports {
        capture_failure_event(
            report,
            None,
            FailureAttachmentOutcome::Omitted {
                status: "shutdown_fallback",
                detail: "evidence worker did not finish before telemetry shutdown".to_string(),
                selected_raw_bytes: None,
                bundle_bytes: None,
            },
        );
    }

    close_telemetry_client();
    log::info!(
        "[telemetry] 已结束 Session 并 flush workers_completed={} fallback_events={}",
        workers_completed,
        fallback_count
    );
}

fn close_telemetry_client() {
    // shutdown_timeout 只限制队列刷新，守卫析构还可能等待在途网络请求。
    sentry::end_session_with_status(sentry::protocol::SessionStatus::Exited);
    let guard = TELEMETRY_GUARD.lock().unwrap().take();
    drop(guard);
}

/// 实际执行 Sentry 初始化并配置 scope。
fn do_init(config: &TelemetryInitConfig) {
    if let Err(err) = config.dsn.parse::<sentry::types::Dsn>() {
        log::warn!("[telemetry] DSN 解析失败: {err}");
        return;
    }

    let traces_sample_rate = if config.tracing {
        config.traces_sample_rate.clamp(0.0, 1.0)
    } else {
        0.0
    };

    let options = sentry::ClientOptions::new()
        .dsn(&config.dsn)
        .release(config.release.clone())
        .environment(config.environment.clone())
        .traces_sample_rate(traces_sample_rate)
        // 任务失败日志走 Sentry Logs；截图附件使用独立采样率。
        .enable_logs(true)
        .before_send(attach_integrity_tags_to_event)
        .before_send_log(logs::preserve_trace)
        // 隐私：不采集用户 IP、请求头等 PII
        .send_default_pii(false)
        // 隐私：不上报电脑名；留空时 SDK 会自动填入主机名
        .server_name("anonymous")
        // Session（Release Health）：一次进程运行一条，init 时自动开始
        .auto_session_tracking(true)
        .session_mode(sentry::SessionMode::Application)
        // 应用退出时由 Lifecycle 额外限制整个收尾流程的等待时间。
        .shutdown_timeout(Duration::from_secs(1));
    #[cfg(target_os = "linux")]
    let options = match linux_transport::prepare(options) {
        Ok(options) => options,
        Err(err) => {
            let cause = std::error::Error::source(&err).unwrap_or(&err);
            log::warn!("[telemetry] 无法创建 Sentry HTTP 客户端，跳过本次初始化: {cause}");
            return;
        }
    };

    pending_failure_workers().cancel_all();
    FAILURE_WORKERS_CLOSING.store(false, Ordering::SeqCst);
    let guard = sentry::init(options);

    if let Ok(mut slot) = TELEMETRY_GUARD.lock() {
        *slot = Some(guard);
    }

    configure_scope(config);
    log::info!("[telemetry] 已初始化 (release={})", config.release);
}

/// 配置全局 scope：匿名用户、版本 tag、硬件 context。
fn configure_scope(config: &TelemetryInitConfig) {
    let hw = cached_hardware(collect_hardware);

    sentry::configure_scope(|scope| {
        scope.set_user(Some(sentry::User {
            id: Some(machine_id().to_string()),
            ..Default::default()
        }));

        scope.set_tag("app.name", config.app_name.clone());
        scope.set_tag("app.version", config.app_version.clone());
        scope.set_tag("mxu.version", config.mxu_version.clone());
        if let Some((status, reason)) = current_integrity_tags() {
            scope.set_tag("integrity.status", status);
            scope.set_tag("integrity.reason", reason);
        }

        let mut map: BTreeMap<String, sentry::protocol::Value> = BTreeMap::new();
        map.insert("cpu".into(), hw.cpu.clone().into());
        map.insert("cpu_cores".into(), hw.cpu_cores.into());
        map.insert("memory_total_mb".into(), hw.memory_total_mb.into());
        map.insert("gpu".into(), hw.gpu.clone().into());
        map.insert("os".into(), hw.os.clone().into());
        scope.set_context("hardware", sentry::protocol::Context::Other(map));
    });
}

/// 匿名机器 ID，首次调用时计算并缓存。
fn machine_id() -> &'static str {
    MACHINE_ID.get_or_init(hashed_machine_id)
}

/// 计算稳定的匿名机器 ID：machine-uid 原值加盐后 sha256，物理机固定、重启不变。
fn hashed_machine_id() -> String {
    let raw = machine_uid::get().unwrap_or_else(|_| "unknown-machine".to_string());
    let mut hasher = Sha256::new();
    hasher.update(b"mxu-telemetry-v1:");
    hasher.update(raw.as_bytes());
    let digest = hasher.finalize();
    let mut out = String::with_capacity(digest.len() * 2);
    for byte in digest {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

/// 采集主机硬件摘要（CPU / 内存 / GPU / OS）。
fn collect_hardware() -> HardwareInfo {
    let sys = sysinfo::System::new_with_specifics(
        sysinfo::RefreshKind::new()
            .with_cpu(sysinfo::CpuRefreshKind::new())
            .with_memory(sysinfo::MemoryRefreshKind::new().with_ram()),
    );

    let cpu = sys
        .cpus()
        .first()
        .map(|c| c.brand().trim().to_string())
        .unwrap_or_default();
    let cpu_cores = sys.cpus().len() as u32;
    // sysinfo 返回字节
    let memory_total_mb = sys.total_memory() / 1024 / 1024;
    let os = format!(
        "{} {}",
        sysinfo::System::name().unwrap_or_default(),
        sysinfo::System::os_version().unwrap_or_default()
    )
    .trim()
    .to_string();
    let gpu = collect_gpu();

    HardwareInfo {
        cpu,
        cpu_cores,
        memory_total_mb,
        gpu,
        os,
    }
}

/// Windows：从注册表读取主显卡名称（DriverDesc）；其他平台暂不采集。
#[cfg(windows)]
fn collect_gpu() -> String {
    use winsafe::co::{KEY, REG_OPTION};
    use winsafe::{RegistryValue, HKEY};

    let path =
        r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}\0000";
    let key =
        match HKEY::LOCAL_MACHINE.RegOpenKeyEx(Some(path), REG_OPTION::NoValue, KEY::QUERY_VALUE) {
            Ok(key) => key,
            Err(_) => return String::new(),
        };

    match key.RegQueryValueEx(Some("DriverDesc")) {
        Ok(RegistryValue::Sz(name)) | Ok(RegistryValue::ExpandSz(name)) => name.trim().to_string(),
        _ => String::new(),
    }
}

/// 非 Windows 平台：暂不采集 GPU。
#[cfg(not(windows))]
fn collect_gpu() -> String {
    String::new()
}

// ============ 任务事件埋点 ============

fn evidence_isolated_for_ids<'a>(
    current_instance: &str,
    mut running_instances: impl Iterator<Item = &'a str>,
) -> bool {
    !running_instances.any(|running_id| running_id != current_instance)
}

/// 整批运行开始：创建 Transaction，并记录本次使用的 controller。
pub fn on_run_start(instance_id: &str, task_names: &[String], controller: Option<&ControllerInfo>) {
    if !is_active() {
        return;
    }

    // A new run may write to the same process-wide debug directory. Active tasks
    // compare this epoch at their terminal callback and omit ambiguous evidence.
    EVIDENCE_EPOCH.fetch_add(1, Ordering::SeqCst);
    let run_id = sentry::types::random_uuid().to_string();
    let event_config = TELEMETRY_CONFIG
        .lock()
        .ok()
        .and_then(|config| config.as_ref().map(FailureEventConfig::from))
        .unwrap_or_default();
    let trace_nodes = (sentry::types::random_uuid().as_bytes()[0] as f32) / 256.0
        < event_config.node_trace_sample_rate;
    let ctx = sentry::TransactionContext::new("mxu.task_run", "mxu.run");
    let transaction: sentry::TransactionOrSpan = sentry::start_transaction(ctx).into();
    transaction.set_data("run_id", run_id.clone().into());
    transaction.set_data("task_count", (task_names.len() as u64).into());
    if !task_names.is_empty() {
        transaction.set_data("tasks", task_names.join(",").into());
    }

    // controller 既写 data（事件详情可见）又留作 tag（Sentry 中可搜索 / 分组）
    let mut tags = BTreeMap::from([("run.id".to_string(), run_id.clone())]);
    if let Some(controller) = controller {
        for (key, value) in [
            ("controller.name", controller.name.as_deref()),
            ("controller.type", controller.type_name.as_deref()),
        ] {
            let Some(value) = value.filter(|s| !s.is_empty()) else {
                continue;
            };
            transaction.set_data(key, value.into());
            tags.insert(key.to_string(), value.to_string());
        }
    }

    if let Ok(mut runs) = RUNS.lock() {
        runs.insert(
            instance_id.to_string(),
            RunState {
                run_id: run_id.clone(),
                transaction,
                children: HashMap::new(),
                metas: HashMap::new(),
                last_steps: HashMap::new(),
                failed_nodes: HashMap::new(),
                traced_nodes: HashMap::new(),
                failure_signals: HashMap::new(),
                terminal_failure_signals: HashMap::new(),
                task_runtime: HashMap::new(),
                active_task: None,
                tags,
                has_failed: false,
                trace_nodes,
                event_config,
            },
        );
    }
    log::info!("[telemetry] run started run_id={run_id} instance_id={instance_id}");
}

/// 提交任务期间的元数据登记句柄，持有遥测状态锁。
pub struct PostingGuard {
    runs: std::sync::MutexGuard<'static, BTreeMap<String, RunState>>,
    instance_id: String,
}

impl PostingGuard {
    /// 登记一个刚提交的任务的任务名与选项摘要。
    pub fn register(&mut self, obsyc_task_id: i64, meta: TaskMeta) {
        if let Some(run) = self.runs.get_mut(&self.instance_id) {
            run.metas.insert(obsyc_task_id, meta);
        }
    }

    /// 标记本轮已有任务在 `post_task` 阶段即提交失败，避免后续全部入队任务成功时整轮误报 `"success"`。
    pub fn mark_failed(&mut self) {
        if let Some(run) = self.runs.get_mut(&self.instance_id) {
            run.has_failed = true;
        }
    }
}

/// 开始提交任务：让 post_task 与元数据登记处于同一临界区。
///
/// ObsycFW 会在 `post_task` 返回后立刻在通知线程发出 `Tasker.Task.Starting`，
/// 若元数据尚未登记，该任务的 Span 就会丢失任务名。持锁提交可让回调线程短暂等待
/// （仅数毫秒，不阻塞任务执行），从而保证 Span 一定能取到元数据。
pub fn begin_posting(instance_id: &str) -> Option<PostingGuard> {
    if !is_active() {
        return None;
    }

    let runs = RUNS.lock().ok()?;
    if !runs.contains_key(instance_id) {
        return None;
    }
    Some(PostingGuard {
        runs,
        instance_id: instance_id.to_string(),
    })
}

/// 单个 SavedTask 开始：创建 child Span，description 用 interface 任务名。
///
/// Span 上会带 ObsycFW 的 task id。它是进程内自增计数器、跨用户没有可比性，
/// 因此只作为 data 供人工比对用户日志包里的 `obsycfw.log`，不设成可搜索的 tag。
pub fn on_task_start(instance_id: &str, obsyc_task_id: i64) {
    if !is_active() {
        return;
    }

    let capture_evidence = if let Ok(mut runs) = RUNS.lock() {
        let evidence_isolated =
            evidence_isolated_for_ids(instance_id, runs.keys().map(String::as_str));
        // Starting any task supersedes every older screenshot settle window,
        // including tasks belonging to another application instance.
        let evidence_epoch = EVIDENCE_EPOCH
            .fetch_add(1, Ordering::SeqCst)
            .wrapping_add(1);
        if let Some(run) = runs.get_mut(instance_id) {
            let Some(meta) = run.metas.get(&obsyc_task_id).cloned() else {
                return; // 旧队列的延迟回调不能登记到新事务中。
            };
            let span: sentry::TransactionOrSpan =
                run.transaction.start_child("mxu.task", &meta.name).into();
            span.set_data("run_id", run.run_id.clone().into());
            span.set_data("task", meta.name.clone().into());
            span.set_data("task_id", obsyc_task_id.into());
            for (key, value) in &meta.options {
                span.set_data(&format!("option.{key}"), value.clone().into());
            }
            run.children.insert(obsyc_task_id, span);
            run.task_runtime.insert(
                obsyc_task_id,
                TaskRuntime {
                    started_at: Instant::now(),
                    started_wall_time: SystemTime::now(),
                    evidence_start: None,
                    route_telemetry_start: None,
                    evidence_isolated,
                    evidence_epoch,
                },
            );
            run.active_task = Some(obsyc_task_id);
            // 日志采集独立于截图附件采样；仅多实例并行时因证据无法可靠归属而跳过。
            evidence_isolated
        } else {
            false
        }
    } else {
        false
    };

    // Filesystem discovery can be slower than a state update, so do it without the
    // telemetry-state lock. The log prelude covers lines written
    // between the callback and this snapshot.
    if capture_evidence {
        let logs_dir = get_logs_dir();
        let evidence_start =
            is_diagnostics_active().then(|| task_diagnostics::capture_task_start(&logs_dir));
        let route_telemetry_start = is_route_telemetry_active()
            .then(|| task_diagnostics::capture_route_telemetry_start(&logs_dir));
        if let Ok(mut runs) = RUNS.lock() {
            if let Some(runtime) = runs
                .get_mut(instance_id)
                .and_then(|run| run.task_runtime.get_mut(&obsyc_task_id))
            {
                runtime.evidence_start = evidence_start;
                runtime.route_telemetry_start = route_telemetry_start;
            }
        }
    }
}

/// 节点级回调：按 PI v2.9.1 的 `focus.trace` 决定是否把节点结果挂成任务 Span 的 child Span。
///
/// `Node.PipelineNode.Failed` 默认上报：它在 ObsycFW 的每个 pipeline 步骤上恰好成对出现一次，
/// 而 `Node.NextList.Failed` 每次截图未命中都会发一次，`Node.Action.Failed` 又拿不到识别卡死的情况。
/// 其余 `Node.*` 消息需资源作者在 `focus` 里显式写 `"trace": true`。
///
/// 由 tasker 的 context sink 调用，属于高频回调，因此先比较消息名再解析 JSON。
pub fn on_node_event(instance_id: &str, message: &str, details: &str) {
    // Starting 要记步骤起点、Failed 默认上报，两者必须解析；其余消息的 detail 可达数 KB
    // （Succeeded 带完整识别结果），只有 detail 里出现过 trace 才值得整串解析
    let needs_parse = matches!(
        message,
        "Node.PipelineNode.Starting" | "Node.PipelineNode.Failed"
    ) || (message.starts_with("Node.") && details.contains("\"trace\""));
    if !needs_parse {
        return;
    }

    if !is_active() {
        return;
    }

    let Ok(detail) = serde_json::from_str::<serde_json::Value>(details) else {
        return;
    };
    let Some(task_id) = detail.get("task_id").and_then(|v| v.as_i64()) else {
        return;
    };
    let node_id = detail.get("node_id").and_then(|v| v.as_i64());

    // 步骤起点与是否上报无关：步骤收尾时靠它算出在该节点上停留了多久
    if message == "Node.PipelineNode.Starting" {
        if let Some(node_id) = node_id {
            mark_step_start(instance_id, task_id, node_id);
        }
    }

    if !resolve_trace(&detail, message) {
        return;
    }
    record_node_event(instance_id, message, task_id, node_id, &detail);
}

/// 解析本条消息的有效 `trace`（PI v2.9.1）：`focus` 对象里显式给出则用之，否则用协议默认值。
///
/// 默认仅 `Node.PipelineNode.Failed` 为 true，其余 `Node.*` 需显式开启。
fn resolve_trace(detail: &serde_json::Value, message: &str) -> bool {
    detail
        .get("focus")
        .and_then(|focus| focus.get(message))
        .and_then(|entry| entry.get("trace"))
        .and_then(|v| v.as_bool())
        .unwrap_or(message == "Node.PipelineNode.Failed")
}

/// 记录某任务当前 pipeline 步骤的起点。
fn mark_step_start(instance_id: &str, task_id: i64, node_id: i64) {
    let Ok(mut runs) = RUNS.lock() else {
        return;
    };
    let Some(run) = runs.get_mut(instance_id) else {
        return;
    };
    run.last_steps.insert(task_id, (node_id, Instant::now()));
}

/// 为一个需要上报的节点事件建一条 child Span 并立刻收尾。
///
/// 是否上报由 `focus.trace` 决定（`focus` 与 `details.name` 同节点）。Span 名沿用 2.9.1 前逻辑：
/// `Node.PipelineNode.*` 若有 `node_details.name`（已命中并执行）优先用之，否则用搜 `next`
/// 的当前节点 `details.name`。因此 Span 名与配置了 `trace` 的节点在命中场景下可不一致。
///
/// `node_details` 亦用于区分失败阶段；有命中时把搜 next 的当前节点写入 `search_node`。
fn record_node_event(
    instance_id: &str,
    message: &str,
    task_id: i64,
    node_id: Option<i64>,
    detail: &serde_json::Value,
) {
    let search_node = detail
        .get("name")
        .and_then(|v| v.as_str())
        .filter(|n| !n.is_empty());
    let hit_node = message
        .starts_with("Node.PipelineNode.")
        .then(|| {
            detail
                .get("node_details")
                .and_then(|d| d.get("name"))
                .and_then(|v| v.as_str())
                .filter(|n| !n.is_empty())
        })
        .flatten();
    let Some(node) = hit_node.or(search_node) else {
        return;
    };
    // 失败落在哪一阶段：命中节点后动作执行失败，还是 next 列表在 reco_timeout 内始终未命中
    let stage = (message == "Node.PipelineNode.Failed").then(|| {
        if hit_node.is_some() {
            "action"
        } else {
            "recognition"
        }
    });

    let Ok(mut runs) = RUNS.lock() else {
        return;
    };
    let Some(run) = runs.get_mut(instance_id) else {
        return;
    };

    // `Context::run_task` 的子 pipeline 会新发 task_id，回调里的 id 未登记过时归属到当前活跃的外层任务，
    // 否则 FailureCollector 这类「子任务失败但吞掉」的流程只剩汇总节点能上报，看不到真正的根因节点
    let owner_id = if run.children.contains_key(&task_id) {
        task_id
    } else {
        match run.active_task {
            Some(id) if run.children.contains_key(&id) => id,
            _ => return,
        }
    };

    // 只有步骤收尾消息才结算耗时：步骤中途的消息若把起点取走，真正的步骤结果就算不出时长了。
    // 另外 node_id 对不上也不结算，宁可不写也不写错
    let duration_ms = matches!(
        message,
        "Node.PipelineNode.Succeeded" | "Node.PipelineNode.Failed"
    )
    .then(|| {
        run.last_steps
            .remove(&task_id)
            .filter(|(id, _)| Some(*id) == node_id)
            .map(|(_, started)| started.elapsed().as_millis() as u64)
    })
    .flatten();
    // 冗余任务名，否则 Sentry 侧无法把节点 Span 归属到具体任务（span 查询不能沿父子关系向上过滤）
    let task_name = run
        .metas
        .get(&owner_id)
        .map(|meta| meta.name.clone())
        .unwrap_or_default();

    // 失败事件摘要不依赖 trace Span 的数量预算；即使 Span 已达上限，仍保留根因和终态信号。
    if let Some(stage) = stage {
        *run.failed_nodes.entry(owner_id).or_insert(0) += 1;
        retain_failure_signals(
            &mut run.failure_signals,
            &mut run.terminal_failure_signals,
            owner_id,
            FailureSignal {
                node: node.to_string(),
                stage: stage.to_string(),
                source_task_id: task_id,
                node_id,
                duration_ms,
            },
        );
    }

    if !run.trace_nodes || !is_diagnostics_active() {
        return;
    }

    let count = run.traced_nodes.entry(owner_id).or_insert(0);
    *count += 1;
    if *count > MAX_TRACED_NODES_PER_TASK {
        return;
    }

    let Some(task_span) = run.children.get(&owner_id) else {
        return;
    };

    let span = task_span.start_child("mxu.node", node);
    span.set_status(if message.ends_with(".Failed") {
        SpanStatus::InternalError
    } else {
        SpanStatus::Ok
    });
    span.set_data("message", message.into());
    if hit_node.is_some() {
        if let Some(search_node) = search_node {
            span.set_data("search_node", search_node.into());
        }
    }
    if let Some(stage) = stage {
        span.set_data("stage", stage.into());
    }
    if !task_name.is_empty() {
        span.set_data("task", task_name.into());
    }
    // 嵌套 `Context::run_task` 时这是子 pipeline 的 id，与父 Span 上的外层任务不同
    span.set_data("task_id", task_id.into());
    if let Some(node_id) = node_id {
        span.set_data("node_id", node_id.into());
    }
    if let Some(duration_ms) = duration_ms {
        span.set_data("duration_ms", duration_ms.into());
    }
    span.finish();
}

fn retain_failure_signals(
    roots: &mut HashMap<i64, FailureSignal>,
    terminals: &mut HashMap<i64, FailureSignal>,
    owner_id: i64,
    signal: FailureSignal,
) {
    roots.entry(owner_id).or_insert_with(|| signal.clone());
    terminals.insert(owner_id, signal);
}

/// 单个 SavedTask 结束：为 child Span 打结果并 finish。
pub fn on_task_finished(instance_id: &str, obsyc_task_id: i64, success: bool) {
    if !is_active() {
        return;
    }

    let (report, route_telemetry_ctx) = if let Ok(mut runs) = RUNS.lock() {
        if let Some(run) = runs.get_mut(instance_id) {
            let Some(task) = run.metas.remove(&obsyc_task_id) else {
                return; // 该任务已结束，或实例已由新一轮接管。
            };
            if !success {
                run.has_failed = true;
            }
            let runtime = run.task_runtime.remove(&obsyc_task_id);
            run.last_steps.remove(&obsyc_task_id);
            let failed_node_count = run.failed_nodes.remove(&obsyc_task_id).unwrap_or(0);
            run.traced_nodes.remove(&obsyc_task_id);
            let failure = run.failure_signals.remove(&obsyc_task_id);
            let terminal_failure = run.terminal_failure_signals.remove(&obsyc_task_id);
            if run.active_task == Some(obsyc_task_id) {
                run.active_task = None;
            }
            let trace_context = run
                .children
                .get(&obsyc_task_id)
                .map(|span| span.get_trace_context());
            if let Some(span) = run.children.remove(&obsyc_task_id) {
                if is_diagnostics_active() {
                    span.set_data("result", if success { "success" } else { "failure" }.into());
                    span.set_status(if success {
                        sentry::protocol::SpanStatus::Ok
                    } else {
                        sentry::protocol::SpanStatus::InternalError
                    });
                    span.finish();
                }
            }

            let (
                duration_ms,
                started_wall_time,
                evidence_start,
                route_telemetry_start,
                evidence_isolated,
                evidence_epoch,
            ) = runtime
                .map(|runtime| {
                    (
                        Some(runtime.started_at.elapsed().as_millis() as u64),
                        Some(runtime.started_wall_time),
                        runtime.evidence_start,
                        runtime.route_telemetry_start,
                        runtime.evidence_isolated,
                        runtime.evidence_epoch,
                    )
                })
                .unwrap_or((
                    None,
                    None,
                    None,
                    None,
                    true,
                    EVIDENCE_EPOCH.load(Ordering::SeqCst),
                ));

            let route_ctx = route_telemetry_start
                .filter(|_| evidence_isolated && is_route_telemetry_active())
                .map(|start| {
                    (
                        start,
                        run.run_id.clone(),
                        task.name.clone(),
                        trace_context.as_ref().map(|c| c.trace_id),
                        trace_context.as_ref().map(|c| c.span_id),
                    )
                });

            let failure_report = if success || !is_diagnostics_active() {
                None
            } else {
                Some(TaskFailureReport {
                    run_id: run.run_id.clone(),
                    obsyc_task_id,
                    task,
                    duration_ms,
                    started_wall_time,
                    failure,
                    terminal_failure,
                    failed_node_count,
                    trace_context,
                    tags: run.tags.clone(),
                    event_config: run.event_config.clone(),
                    evidence_start,
                    evidence_isolated,
                    evidence_epoch,
                })
            };
            (failure_report, route_ctx)
        } else {
            (None, None)
        }
    } else {
        (None, None)
    };

    if let Some((route_start, run_id, task_name, trace_id, span_id)) = route_telemetry_ctx {
        let records = task_diagnostics::read_route_telemetry_records(&route_start);
        if !records.is_empty() && is_route_telemetry_active() {
            logs::route(
                &records,
                &run_id,
                obsyc_task_id,
                &task_name,
                trace_id,
                span_id,
            );
        }
    }

    if let Some(report) = report {
        submit_failure_report(report);
    }
}

enum FailureAttachmentOutcome {
    NotSelected,
    Attached(ImageBundle),
    Uploaded(super::diagnostic_upload::UploadedBundle),
    Omitted {
        status: &'static str,
        detail: String,
        selected_raw_bytes: Option<u64>,
        bundle_bytes: Option<usize>,
    },
}

fn submit_failure_report(mut report: TaskFailureReport) {
    if !report.evidence_isolated {
        report.evidence_start = None;
        send_failure_event(
            report,
            None,
            FailureAttachmentOutcome::Omitted {
                status: "concurrent_instance",
                detail: "another instance run overlapped this task evidence window".to_string(),
                selected_raw_bytes: None,
                bundle_bytes: None,
            },
        );
        return;
    }

    let Some(evidence_start) = report.evidence_start.take() else {
        send_failure_event(report, None, FailureAttachmentOutcome::NotSelected);
        return;
    };
    // Freeze logs and any already-visible screenshots immediately. An empty terminal
    // selection remains eligible for the bounded late-screenshot settle window.
    let selection = task_diagnostics::capture_task_end(evidence_start);
    if EVIDENCE_EPOCH.load(Ordering::SeqCst) != report.evidence_epoch {
        send_failure_event(
            report,
            None,
            FailureAttachmentOutcome::Omitted {
                status: "concurrent_instance",
                detail: "another instance run started before the evidence boundary was frozen"
                    .to_string(),
                selected_raw_bytes: None,
                bundle_bytes: None,
            },
        );
        return;
    }

    let workers = pending_failure_workers();
    let include_images = should_sample_attachment(
        &report.run_id,
        report.obsyc_task_id,
        report.event_config.failure_attachments_sample_rate,
    );
    let Some(worker_id) = workers.register(report.clone()) else {
        send_failure_event(
            report,
            None,
            FailureAttachmentOutcome::Omitted {
                status: "shutdown_in_progress",
                detail: "telemetry shutdown started before evidence processing".to_string(),
                selected_raw_bytes: None,
                bundle_bytes: None,
            },
        );
        return;
    };

    // Preserve the configured client and top scope when crossing the thread boundary.
    // Stable file handles and end offsets are already frozen; bounded log reads and
    // optional screenshot compression run in the background. The pending registry
    // owns an event-only fallback for exit.
    let hub = Arc::new(sentry::Hub::new_from_top(sentry::Hub::current()));
    let consent_epoch = DIAGNOSTICS_CONSENT_EPOCH.load(Ordering::SeqCst);
    if let Err(error) = std::thread::Builder::new()
        .name("mxu-failure-evidence".to_string())
        .spawn(move || {
            sentry::Hub::run(hub, || {
                let mut selection = selection;
                settle_task_images(&mut selection, report.evidence_epoch);
                let logs = task_diagnostics::build_diagnostic_logs(&mut selection);
                let outcome = if include_images {
                    match task_diagnostics::build_image_bundle(
                        selection,
                        &report.run_id,
                        report.obsyc_task_id,
                    ) {
                        Ok(bundle) if !report.event_config.failure_upload_endpoint.is_empty() => {
                            let selected_raw_bytes = bundle.selected_raw_bytes;
                            let bundle_bytes = bundle.buffer.len();
                            match super::diagnostic_upload::upload(
                                &report.event_config.failure_upload_endpoint,
                                bundle,
                                || {
                                    !FAILURE_WORKERS_CLOSING.load(Ordering::SeqCst)
                                        && DIAGNOSTICS_ENABLED.load(Ordering::SeqCst)
                                        && DIAGNOSTICS_CONSENT_EPOCH.load(Ordering::SeqCst)
                                            == consent_epoch
                                },
                            ) {
                                Ok(uploaded) => FailureAttachmentOutcome::Uploaded(uploaded),
                                Err(detail) => FailureAttachmentOutcome::Omitted {
                                    status: "external_upload_failed",
                                    detail,
                                    selected_raw_bytes: Some(selected_raw_bytes),
                                    bundle_bytes: Some(bundle_bytes),
                                },
                            }
                        }
                        Ok(bundle) => FailureAttachmentOutcome::Attached(bundle),
                        Err(error) => attachment_error_outcome(error),
                    }
                } else {
                    FailureAttachmentOutcome::NotSelected
                };
                complete_failure_worker(worker_id, report, Some(logs), outcome);
            });
        })
    {
        log::warn!("[telemetry] failed to start evidence worker: {error}");
        if let Some(report) = workers.take(worker_id) {
            send_failure_event(
                report,
                None,
                FailureAttachmentOutcome::Omitted {
                    status: "worker_unavailable",
                    detail: error.to_string(),
                    selected_raw_bytes: None,
                    bundle_bytes: None,
                },
            );
        }
    }
}

fn settle_task_images(
    selection: &mut task_diagnostics::TaskEvidenceSelection,
    expected_epoch: u64,
) {
    let deadline = Instant::now() + IMAGE_SETTLE_TIMEOUT;
    loop {
        if FAILURE_WORKERS_CLOSING.load(Ordering::SeqCst)
            || EVIDENCE_EPOCH.load(Ordering::SeqCst) != expected_epoch
        {
            return;
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return;
        }
        std::thread::sleep(remaining.min(IMAGE_SETTLE_INTERVAL));

        if FAILURE_WORKERS_CLOSING.load(Ordering::SeqCst)
            || EVIDENCE_EPOCH.load(Ordering::SeqCst) != expected_epoch
        {
            return;
        }
        let refresh = task_diagnostics::capture_task_image_refresh(selection);
        // A new task may have started during discovery. Never publish that stale scan.
        if EVIDENCE_EPOCH.load(Ordering::SeqCst) != expected_epoch {
            return;
        }
        task_diagnostics::apply_task_image_refresh(selection, refresh);
    }
}

fn complete_failure_worker(
    worker_id: u64,
    report: TaskFailureReport,
    logs: Option<DiagnosticLogs>,
    outcome: FailureAttachmentOutcome,
) {
    let _send_guard = FAILURE_EVENT_SEND_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    // Shutdown or an explicit opt-out may already have consumed/cancelled this
    // worker's fallback. In that case the detached compressor must remain silent.
    if pending_failure_workers().take(worker_id).is_some() && is_diagnostics_active() {
        capture_failure_event(report, logs, outcome);
    }
}

fn send_failure_event(
    report: TaskFailureReport,
    logs: Option<DiagnosticLogs>,
    outcome: FailureAttachmentOutcome,
) {
    let _send_guard = FAILURE_EVENT_SEND_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if is_diagnostics_active() {
        capture_failure_event(report, logs, outcome);
    }
}

fn attachment_error_outcome(error: ImageBundleError) -> FailureAttachmentOutcome {
    match error {
        ImageBundleError::NoEvidence => FailureAttachmentOutcome::Omitted {
            status: "no_evidence",
            detail: ImageBundleError::NoEvidence.to_string(),
            selected_raw_bytes: None,
            bundle_bytes: None,
        },
        ImageBundleError::TooLarge {
            selected_raw_bytes,
            bundle_bytes,
        } => FailureAttachmentOutcome::Omitted {
            status: if bundle_bytes.is_some() {
                "bundle_too_large"
            } else {
                "raw_too_large"
            },
            detail: ImageBundleError::TooLarge {
                selected_raw_bytes,
                bundle_bytes,
            }
            .to_string(),
            selected_raw_bytes: Some(selected_raw_bytes),
            bundle_bytes,
        },
        error => FailureAttachmentOutcome::Omitted {
            status: if matches!(error, ImageBundleError::NotMaskable { .. }) {
                "not_maskable"
            } else {
                "build_failed"
            },
            detail: error.to_string(),
            selected_raw_bytes: None,
            bundle_bytes: None,
        },
    }
}

fn capture_failure_event(
    report: TaskFailureReport,
    logs: Option<DiagnosticLogs>,
    outcome: FailureAttachmentOutcome,
) {
    let task_name = if report.task.name.is_empty() {
        "unknown-task".to_string()
    } else {
        report.task.name.clone()
    };
    let observed_node = report
        .failure
        .as_ref()
        .map(|failure| failure.node.as_str())
        .unwrap_or("terminal_failure");
    let observed_stage = report
        .failure
        .as_ref()
        .map(|failure| failure.stage.as_str())
        .unwrap_or("unknown");
    let trace_id = report
        .trace_context
        .as_ref()
        .map(|context| context.trace_id);
    let span_id = report.trace_context.as_ref().map(|context| context.span_id);

    let mut event = sentry::protocol::Event {
        message: Some(format!(
            "Obsyc task failed: {task_name} at {observed_node} ({observed_stage})"
        )),
        logger: Some("mxu.task".to_string()),
        transaction: Some("mxu.task.failure".to_string()),
        fingerprint: Cow::Owned(vec![
            Cow::Borrowed("mxu-task-failure"),
            Cow::Owned(report.event_config.app_name.clone()),
            Cow::Owned(task_name.clone()),
            Cow::Owned(observed_node.to_string()),
            Cow::Owned(observed_stage.to_string()),
        ]),
        ..Default::default()
    };

    event.tags = report.tags;
    for (key, value) in [
        ("app.name", report.event_config.app_name.as_str()),
        ("app.version", report.event_config.app_version.as_str()),
        ("mxu.version", report.event_config.mxu_version.as_str()),
        ("task.name", task_name.as_str()),
        ("failure.node", observed_node),
        ("failure.stage", observed_stage),
        ("result", "failure"),
    ] {
        if !value.is_empty() {
            event.tags.insert(key.to_string(), tag_value(value));
        }
    }

    event
        .extra
        .insert("run.id".to_string(), report.run_id.clone().into());
    event
        .extra
        .insert("task.id".to_string(), report.obsyc_task_id.into());
    event.extra.insert(
        "failure.count".to_string(),
        (report.failed_node_count as u64).into(),
    );
    if let Some(duration_ms) = report.duration_ms {
        event
            .extra
            .insert("task.duration_ms".to_string(), duration_ms.into());
    }
    if let Some(started_at_ms) = report.started_wall_time.and_then(unix_time_ms) {
        event
            .extra
            .insert("task.started_at_ms".to_string(), started_at_ms.into());
    }
    if let Some(failure) = &report.failure {
        set_failure_extra(&mut event, "failure", failure);
    }
    if let Some(terminal) = report
        .terminal_failure
        .as_ref()
        .filter(|terminal| report.failure.as_ref() != Some(*terminal))
    {
        set_failure_extra(&mut event, "terminal_failure", terminal);
    }
    for (key, value) in report.task.options {
        event.extra.insert(format!("option.{key}"), value.into());
    }
    if let Some(trace_context) = report.trace_context {
        event.contexts.insert(
            "trace".to_string(),
            sentry::protocol::Context::Trace(Box::new(trace_context)),
        );
    }

    set_log_evidence_data(&mut event, logs.as_ref());

    let attachment = match outcome {
        FailureAttachmentOutcome::NotSelected => {
            event
                .extra
                .insert("attachment.status".to_string(), "not_selected".into());
            None
        }
        FailureAttachmentOutcome::Attached(bundle) => {
            event
                .extra
                .insert("attachment.status".to_string(), "attached".into());
            event.extra.insert(
                "attachment.image_count".to_string(),
                (bundle.image_count as u64).into(),
            );
            event.extra.insert(
                "attachment.selected_raw_bytes".to_string(),
                bundle.selected_raw_bytes.into(),
            );
            event.extra.insert(
                "attachment.bundle_bytes".to_string(),
                (bundle.buffer.len() as u64).into(),
            );
            event.extra.insert(
                "attachment.selection".to_string(),
                "new_on_error_screenshots".into(),
            );
            if !bundle.warnings.is_empty() {
                event.extra.insert(
                    "attachment.warnings".to_string(),
                    bundle.warnings.join(",").into(),
                );
            }
            Some(sentry::protocol::Attachment {
                buffer: bundle.buffer,
                filename: bundle.filename,
                content_type: Some("application/zip".to_string()),
                ..Default::default()
            })
        }
        FailureAttachmentOutcome::Uploaded(uploaded) => {
            event
                .extra
                .insert("attachment.status".into(), "external".into());
            event
                .extra
                .insert("attachment.url".into(), uploaded.url.into());
            event
                .extra
                .insert("attachment.expires_at".into(), uploaded.expires_at.into());
            event
                .extra
                .insert("attachment.sha256".into(), uploaded.sha256.into());
            event
                .extra
                .insert("attachment.bundle_bytes".into(), uploaded.bytes.into());
            event.extra.insert(
                "attachment.image_count".into(),
                (uploaded.bundle.image_count as u64).into(),
            );
            event.extra.insert(
                "attachment.selected_raw_bytes".into(),
                uploaded.bundle.selected_raw_bytes.into(),
            );
            event.extra.insert(
                "attachment.selection".into(),
                "new_on_error_screenshots".into(),
            );
            if !uploaded.bundle.warnings.is_empty() {
                event.extra.insert(
                    "attachment.warnings".into(),
                    uploaded.bundle.warnings.join(",").into(),
                );
            }
            None
        }
        FailureAttachmentOutcome::Omitted {
            status,
            detail,
            selected_raw_bytes,
            bundle_bytes,
        } => {
            event
                .extra
                .insert("attachment.status".to_string(), status.into());
            event
                .extra
                .insert("attachment.detail".to_string(), detail.into());
            if let Some(size) = selected_raw_bytes {
                event
                    .extra
                    .insert("attachment.selected_raw_bytes".to_string(), size.into());
            }
            if let Some(size) = bundle_bytes {
                event
                    .extra
                    .insert("attachment.bundle_bytes".to_string(), (size as u64).into());
            }
            None
        }
    };

    let expected_event_id = event.event_id;
    let expected_event_id_text = expected_event_id.to_string();
    if let Some(logs) = &logs {
        logs::failure(logs, logs::DiagnosticLogContext {
            event_id: &expected_event_id_text,
            run_id: &report.run_id,
            obsyc_task_id: report.obsyc_task_id,
            task_name: &task_name,
            failure_node: observed_node,
            failure_stage: observed_stage,
            trace_id,
            span_id,
        });
    }
    let captured_event_id = if let Some(attachment) = attachment {
        sentry::with_scope(
            |scope| scope.add_attachment(attachment),
            || sentry::capture_event(event),
        )
    } else {
        sentry::capture_event(event)
    };
    let event_id = if captured_event_id.is_nil() {
        expected_event_id
    } else {
        captured_event_id
    };
    log::info!(
        "[telemetry] task failure event_id={} run_id={} task_id={} task={}",
        event_id,
        report.run_id,
        report.obsyc_task_id,
        task_name
    );
}

fn set_failure_extra(
    event: &mut sentry::protocol::Event<'_>,
    prefix: &str,
    failure: &FailureSignal,
) {
    event
        .extra
        .insert(format!("{prefix}.node"), failure.node.clone().into());
    event
        .extra
        .insert(format!("{prefix}.stage"), failure.stage.clone().into());
    event.extra.insert(
        format!("{prefix}.source_task_id"),
        failure.source_task_id.into(),
    );
    if let Some(node_id) = failure.node_id {
        event
            .extra
            .insert(format!("{prefix}.node_id"), node_id.into());
    }
    if let Some(duration_ms) = failure.duration_ms {
        event
            .extra
            .insert(format!("{prefix}.duration_ms"), duration_ms.into());
    }
}

fn set_log_evidence_data(event: &mut sentry::protocol::Event<'_>, logs: Option<&DiagnosticLogs>) {
    let Some(logs) = logs else {
        event
            .extra
            .insert("logs.status".to_string(), "not_available".into());
        return;
    };

    event.extra.insert(
        "logs.status".to_string(),
        if logs.entries.is_empty() {
            "no_evidence"
        } else {
            "captured"
        }
        .into(),
    );
    event
        .extra
        .insert("logs.count".to_string(), (logs.entries.len() as u64).into());
    event.extra.insert(
        "logs.selected_raw_bytes".to_string(),
        logs.selected_raw_bytes.into(),
    );
    event
        .extra
        .insert("logs.truncated".to_string(), logs.truncated.into());
    if !logs.warnings.is_empty() {
        event
            .extra
            .insert("logs.warnings".to_string(), logs.warnings.join(",").into());
    }
}

fn should_sample_attachment(run_id: &str, obsyc_task_id: i64, sample_rate: f32) -> bool {
    let sample_rate = sample_rate.clamp(0.0, 1.0);
    if sample_rate <= 0.0 {
        return false;
    }
    if sample_rate >= 1.0 {
        return true;
    }

    let mut hasher = Sha256::new();
    hasher.update(b"mxu-failure-attachment-v1:");
    hasher.update(run_id.as_bytes());
    hasher.update(obsyc_task_id.to_le_bytes());
    let digest = hasher.finalize();
    let bucket = u64::from_le_bytes(digest[..8].try_into().expect("SHA-256 has 8 bytes"));
    let normalized = bucket as f64 / u64::MAX as f64;
    normalized < sample_rate as f64
}

fn tag_value(value: &str) -> String {
    value.chars().take(200).collect()
}

fn unix_time_ms(time: SystemTime) -> Option<u64> {
    time.duration_since(UNIX_EPOCH)
        .ok()
        .map(|duration| duration.as_millis() as u64)
}

/// 整批运行结束：finish Transaction。
pub fn on_run_finished(instance_id: &str) {
    finish_run(instance_id, None);
}

/// 首批任务均未成功入队，不会有任务回调负责结束本轮事务。
pub fn on_run_start_failed(instance_id: &str) {
    finish_run(instance_id, Some(SpanStatus::InternalError));
}

/// 多分段运行中途失败（或异常中断）：以 InternalError 强制结束 Transaction，
/// 避免第 0 段全成功时错报 `"success"`，或在 `aborted_early` 残留未完成 `metas` 时泄漏 `RUNS` 事务。
pub fn on_run_failed(instance_id: &str) {
    finish_run(instance_id, Some(SpanStatus::InternalError));
}

/// 用户取消 / 停止：以 cancelled 结束 Transaction。
pub fn on_run_cancelled(instance_id: &str) {
    finish_run(instance_id, Some(SpanStatus::Cancelled));
}

/// Span / Transaction 的 `result` data 文案，与其状态保持一致。
fn result_label(status: SpanStatus) -> &'static str {
    match status {
        SpanStatus::Ok => "success",
        SpanStatus::Cancelled => "cancelled",
        _ => "failure",
    }
}

/// 结束一次运行：未 finish 的 child 一并收尾，再 finish Transaction。
fn finish_run(instance_id: &str, forced_status: Option<SpanStatus>) {
    let Ok(mut runs) = RUNS.lock() else {
        return;
    };
    // 自然完成事件可能晚于新一轮投递。投递时持有 RUNS 锁，新登记的任务
    // 尚未结算时不能按实例 ID 移除事务；显式取消和启动失败仍强制收尾。
    if forced_status.is_none() && runs.get(instance_id).is_some_and(|run| !run.metas.is_empty()) {
        return;
    }
    let Some(mut run) = runs.remove(instance_id) else {
        return;
    };

    if !is_diagnostics_active() {
        return;
    }

    // 收尾未完成的 child（如取消时仍在运行的任务）
    let pending: Vec<i64> = run.children.keys().copied().collect();
    for id in pending {
        if let Some(span) = run.children.remove(&id) {
            let status = forced_status.unwrap_or(SpanStatus::Cancelled);
            span.set_status(status);
            span.set_data("result", result_label(status).into());
            span.finish();
        }
    }

    let status = forced_status.unwrap_or(if run.has_failed {
        SpanStatus::InternalError
    } else {
        SpanStatus::Ok
    });
    run.transaction.set_status(status);
    run.transaction
        .set_data("result", result_label(status).into());

    // Transaction 的 tag 只能来自 finish 时当前 scope，故用临时 scope 承载本次运行的 tag
    let tags = std::mem::take(&mut run.tags);
    let transaction = run.transaction;
    sentry::with_scope(
        |scope| {
            for (key, value) in tags {
                scope.set_tag(&key, value);
            }
            if let Some((status, reason)) = current_integrity_tags() {
                scope.set_tag("integrity.status", status);
                scope.set_tag("integrity.reason", reason);
            }
        },
        || transaction.finish(),
    );
}

/// 记录并同步最新的完整性校验标签到 Sentry 全局 scope（复用 `IntegrityStatus`/`IntegrityReason` 原值）。
pub fn set_integrity_tags(status: &str, reason: &str) {
    {
        let mut slot = INTEGRITY_TAGS.lock().unwrap_or_else(|e| e.into_inner());
        *slot = Some((status.to_string(), reason.to_string()));
    }
    sentry::Hub::run(sentry::Hub::main(), || {
        sentry::configure_scope(|scope| {
            scope.set_tag("integrity.status", status);
            scope.set_tag("integrity.reason", reason);
        });
    });
}

fn current_integrity_tags() -> Option<(String, String)> {
    INTEGRITY_TAGS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}

fn attach_integrity_tags_to_event(
    mut event: sentry::protocol::Event<'static>,
) -> Option<sentry::protocol::Event<'static>> {
    if let Some((status, reason)) = current_integrity_tags() {
        event.tags.insert("integrity.status".into(), status);
        event.tags.insert("integrity.reason".into(), reason);
    }
    Some(event)
}

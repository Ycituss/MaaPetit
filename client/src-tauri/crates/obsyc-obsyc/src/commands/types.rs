//! 类型定义
//!
//! 包含 Tauri 命令使用的数据结构和枚举

use super::obsyc_library::Library;
use super::window_hold::WindowHolds;
use crate::agent::Agent;
use crate::stream::Stream;
use obsyc_telemetry::ControllerInfo;
use tokio::sync::oneshot::Sender;
use tokio_util::task::TaskTracker;

use crate::StopSignal;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};

use obsyc_framework::resource::Resource;
use obsyc_hdr::{BoundTasker, ManagedController};

use super::discovery::{AdbDevice, Devices, GamescopeInstance, Win32Window};

/// 控制器类型
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(tag = "type")]
pub enum ControllerConfig {
    Adb {
        adb_path: String,
        address: String,
        screencap_methods: String, // u64 作为字符串传递，避免 JS 精度丢失
        input_methods: String,     // u64 作为字符串传递
        config: String,
        #[serde(default)]
        display_short_side: Option<i32>,
    },
    Win32 {
        handle: u64,
        screencap_method: u64,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        screencap_fallbacks: Vec<u64>,
        mouse_method: u64,
        keyboard_method: u64,
        #[serde(default)]
        display_short_side: Option<i32>,
        /// 前端可选透传的 HDR 模式（入池前会同步至全局原子配置并归约为 `hdr_proxy`）。
        #[serde(default, skip_serializing_if = "Option::is_none")]
        hdr_mode: Option<String>,
        /// 前端可选透传的 HDR 亮度补偿 50..=150（不参与池键区分，拖动滑块不重建控制器）。
        #[serde(default, skip_serializing_if = "Option::is_none")]
        hdr_brightness: Option<u16>,
        /// 标准化后的池键标志：仅区分 `Off` (`false`) 与 `Auto|Force` (`true`)。
        #[serde(default, skip_serializing_if = "Option::is_none")]
        hdr_proxy: Option<bool>,
    },
    MacOS {
        handle: u64,
        screencap_method: u64,
        input_method: u64,
        #[serde(default)]
        display_short_side: Option<i32>,
    },
    WlRoots {
        wlr_socket_path: String,
        #[serde(default)]
        use_win32_vk_code: bool,
        #[serde(default)]
        display_short_side: Option<i32>,
    },
    Gamepad {
        handle: u64,
        #[serde(default)]
        gamepad_type: Option<String>,
        #[serde(default)]
        screencap_method: Option<u64>,
        #[serde(default)]
        display_short_side: Option<i32>,
    },
    PlayCover {
        address: String,
        #[serde(default)]
        uuid: Option<String>,
        #[serde(default)]
        display_short_side: Option<i32>,
    },
    /// Linux 原生控制器（截图：Wlr/PipeWire，输入：Wlr/UInput/Libei）
    Linux {
        screencap_method: u64,
        input_method: u64,
        #[serde(default)]
        pipewire_source: Option<String>,
        #[serde(default)]
        wlr_socket_path: Option<String>,
        #[serde(default)]
        pw_socket_fd: Option<i32>,
        #[serde(default)]
        pw_node_id: Option<u32>,
        #[serde(default)]
        uinput_path: Option<String>,
        #[serde(default)]
        uinput_screen_width: Option<i32>,
        #[serde(default)]
        uinput_screen_height: Option<i32>,
        #[serde(default)]
        eis_socket_path: Option<String>,
        #[serde(default)]
        use_win32_vk_code: Option<bool>,
        #[serde(default)]
        display_short_side: Option<i32>,
    },
}

/// 连接状态
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ConnectionStatus {
    Disconnected,
    Connecting,
    Connected,
    Failed(String),
}

/// 任务状态
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum TaskStatus {
    Pending,
    Running,
    Succeeded,
    Failed,
}

impl TaskStatus {
    /// Query a native task without looking up an instance that may have been replaced.
    pub(super) fn query(tasker: &BoundTasker, task_id: i64) -> Result<TaskStatus, String> {
        use obsyc_framework::ObsycStatus;
        use TaskStatus::{Failed, Pending, Running, Succeeded};
        let status = tasker
            .get_task_detail(task_id)
            .map_err(|e| e.to_string())?
            .map(|d| d.status)
            .unwrap_or(ObsycStatus::INVALID);

        let result = match status {
            ObsycStatus::PENDING => Pending,
            ObsycStatus::RUNNING => Running,
            ObsycStatus::SUCCEEDED => Succeeded,
            _ => Failed,
        };

        Ok(result)
    }
}

/// 任务运行状态（后端管理，作为单一真相来源）
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TaskRunState {
    /// selectedTaskId → status ("idle"/"pending"/"running"/"succeeded"/"failed")
    pub statuses: HashMap<String, String>,
    /// obsycTaskId → selectedTaskId
    pub mappings: HashMap<i64, String>,
    /// 任务队列（obsycTaskId 列表，执行顺序）
    pub pending_task_ids: Vec<i64>,
    /// 当前执行到的任务索引
    pub current_task_index: usize,
    /// 实例级整体状态（None/"Running"/"Succeeded"/"Failed"）
    pub overall_status: Option<String>,
}

impl TaskRunState {
    pub(super) fn register(&mut self, id: i64, selected: Option<&str>) {
        self.pending_task_ids.push(id);
        if let Some(key) = selected {
            self.mappings.insert(id, key.into());
            self.statuses.insert(key.into(), "pending".into());
        }
        self.overall_status = Some("Running".into());
    }

    pub(super) fn mark_submission_failed(&mut self, selected: Option<&str>) {
        if let Some(key) = selected {
            self.statuses.insert(key.into(), "failed".into());
        }
    }
}

/// Host dispatch source, persisted with the same spelling as the live state.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum RunTrigger {
    Manual,
    Schedule,
    Startup,
}

/// Stable metadata visible from preparation until the native group settles.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ActiveRun {
    pub id: String,
    pub trigger: RunTrigger,
    pub started_at: i64,
    pub policy: Option<Box<str>>,
}

/// The native tasker may still be idle during launch and connection.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum RunPhase {
    Idle,
    Preparing,
    Running,
    Stopping,
}

/// 实例运行时状态（用于前端查询）
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InstanceState {
    pub active_run: Option<ActiveRun>,
    pub phase: RunPhase,
    /// 控制器是否已连接（通过 ObsycControllerConnected API 查询）
    pub connected: bool,
    /// 资源是否已加载（通过 ObsycResourceLoaded API 查询）
    pub resource_loaded: bool,
    /// Tasker 是否已初始化
    pub tasker_inited: bool,
    /// 是否有任务正在运行（通过 ObsycTaskerRunning API 查询）
    pub is_running: bool,
    /// 任务运行状态（后端管理，包含逐任务状态、映射、队列）
    pub task_run_state: TaskRunState,
    /// The session under which the task of the run reports, if it does. None while the host still
    /// looks for the game: until the task has started, the last report there is belongs to a run before.
    pub session: Option<String>,
}

/// 所有实例状态的快照
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AllInstanceStates {
    pub instances: HashMap<String, InstanceState>,
    pub cached_adb_devices: Vec<AdbDevice>,
    pub cached_win32_windows: Vec<Win32Window>,
    pub cached_wlroots_sockets: Vec<String>,
    pub cached_gamescope_instances: Vec<GamescopeInstance>,
}

/// Keep the native IDs and the six-pond route-test flag together across
/// initial submission, late appends and segment resets. Never retain raw overrides.
#[derive(Clone, Default)]
pub(super) struct SegmentTasks {
    pub(super) ids: Vec<i64>,
    /// None means an explicit override could not be interpreted.
    six_route_only: HashMap<i64, Option<bool>>,
}

impl SegmentTasks {
    const SIX_POND_ENTRY: &'static str = "Obsyc_SixFishing";

    fn record(&mut self, id: i64, entry: &str, pipeline: &str) {
        self.ids.push(id);
        if entry == Self::SIX_POND_ENTRY {
            self.six_route_only.insert(id, Some(false));
            self.apply_override(id, pipeline);
        }
    }

    fn apply_override(&mut self, id: i64, pipeline: &str) {
        let Some(route_only) = self.six_route_only.get_mut(&id) else {
            return;
        };
        if pipeline.trim().is_empty() {
            return;
        }
        let Ok(value) = serde_json::from_str::<serde_json::Value>(pipeline) else {
            *route_only = None;
            return;
        };
        let layers = value
            .as_array()
            .map_or(std::slice::from_ref(&value), Vec::as_slice);
        // Later options can update unrelated parameters. Only override the
        // decision when the six-pond entry explicitly sets route_only.
        for layer in layers.iter().rev() {
            if !layer.is_object() {
                *route_only = None;
                return;
            }
            let Some(node) = layer.get(Self::SIX_POND_ENTRY) else {
                continue;
            };
            if !node.is_object() || node.get("custom_action_param").is_some_and(|p| !p.is_object()) {
                *route_only = None;
                return;
            }
            if let Some(flag) = node["custom_action_param"].get("route_only") {
                *route_only = flag.as_bool();
                return;
            }
        }
    }

    pub(super) fn six_route_only(&self, id: i64) -> Option<bool> {
        self.six_route_only.get(&id).copied().flatten()
    }

    /// Six-pond entries can match generic fishing selectors too. Replace those
    /// matches with the effective per-job flag, so route tests never require a journal.
    pub(super) fn with_six_fishing(&self, matched: Vec<i64>) -> Vec<i64> {
        if self.six_route_only.is_empty() {
            return matched;
        }
        let regular: HashSet<_> = matched.into_iter().collect();
        self.ids.iter().copied().filter(|id| {
            match self.six_route_only(*id) {
                Some(route_only) => !route_only,
                // An ambiguous six-pond job still needs journal evidence.
                None => self.six_route_only.contains_key(id) || regular.contains(id),
            }
        }).collect()
    }
}

/// 实例运行时状态（持有 ObsycFramework 对象句柄）
#[derive(Default)]
pub struct InstanceRuntime {
    pub(crate) stream: Option<Stream>,
    pub(super) active_run: Option<ActiveRun>,
    pub(super) preparing: bool,
    /// Replaced whenever a connection or reservation supersedes an in-flight attempt.
    pub(super) connection: Option<Arc<()>>,
    pub resource: Option<Resource>,
    /// Ordered native bundle submissions for this resource, including controller overlays.
    pub(super) bundles: Vec<(PathBuf, i64)>,
    pub controller: Option<ManagedController>,
    /// 当前控制器的配置（用于 ControllerPool 引用管理）
    pub controller_config: Option<ControllerConfig>,
    /// Actual native window capture target, never inferred from the preferred method.
    pub(super) isolated_window: Option<u64>,
    pub tasker: Option<BoundTasker>,
    pub(super) agents: Vec<Agent>,
    /// 启动批次代数（用于识别 Agent 启动期间穿插的 stop/重启请求）
    pub start_generation: u64,
    /// Present only until the client hands its prepared task list to the host.
    pub(super) pending: Option<Sender<Prepared>>,
    /// New allocation per run, shared with preparation and the native group.
    pub(super) stop: StopSignal,
    /// 任务运行状态（后端管理，单一真相来源）
    pub task_run_state: TaskRunState,
    /// 当前分段之后仍待执行的分段数（为 0 时最后一个任务结束才触发整轮完成事件）
    pub(super) remaining_segments: usize,
    /// 仅属于当前分段 Tasker 的原生任务与结算信息。
    pub(super) segment_tasks: SegmentTasks,
    /// 已加载资源包中绑定宿主机特权动作的节点名集合（规范化小写）
    pub(super) resource_privileged_nodes: HashSet<String>,
    /// 当前运行期（含桌面端提交）涉及宿主机特权动作的任务 ID 集合
    pub(super) privileged_task_ids: HashSet<i64>,
    /// 当前运行期（含桌面端提交）绑定宿主机特权动作的节点名集合（规范化小写）
    pub(super) runtime_privileged_nodes: HashSet<String>,
    /// obsycTaskId → the session it was started with, by which its report is told from others. Until the next run.
    pub(super) sessions: HashMap<i64, String>,
}

impl InstanceRuntime {
    /// Preparation and result collection still own the instance when the native queue is idle.
    pub(super) fn busy(&self) -> bool {
        self.active_run.is_some() || self.tasker.as_ref().is_some_and(|t| t.running())
    }
    pub(super) fn check_setup(&self, run: Option<&str>) -> Result<(), String> {
        match (&self.active_run, run) {
            (None, None) if !self.tasker.as_ref().is_some_and(|t| t.running()) => Ok(()),
            (Some(active), Some(id))
                if self.preparing && active.id == id && !self.stop.requested() =>
            {
                Ok(())
            }
            _ => Err("MXU_PRE_ACTION_CANCELLED".into()),
        }
    }
    pub(super) fn begin_connection(&mut self, run: Option<&str>) -> Result<Arc<()>, String> {
        self.check_setup(run)?;
        let ticket = Arc::new(());
        self.connection = Some(Arc::clone(&ticket));
        Ok(ticket)
    }
    pub(super) fn finish_connection(&mut self, ticket: &Arc<()>) -> Result<(), String> {
        if !self
            .connection
            .as_ref()
            .is_some_and(|pending| Arc::ptr_eq(pending, ticket))
        {
            return Err("MXU_PRE_ACTION_CANCELLED".into());
        }
        self.connection = None;
        Ok(())
    }

    /// The session of the task that the run is at.
    pub(super) fn session(&self) -> Option<&String> {
        let tasks = &self.task_run_state;
        self.active_run.as_ref()?;
        self.sessions.get(tasks.pending_task_ids.get(tasks.current_task_index)?)
    }

    pub(super) fn known_privileged_nodes(&self) -> HashSet<String> {
        let mut nodes = self.resource_privileged_nodes.clone();
        nodes.extend(self.runtime_privileged_nodes.iter().cloned());
        nodes
    }

    pub(super) fn record_submitted_task(
        &mut self,
        task_id: i64,
        entry: &str,
        pipeline_override: &str,
    ) {
        self.segment_tasks.record(task_id, entry, pipeline_override);
        let known = self.known_privileged_nodes();
        let (is_priv, priv_nodes) =
            crate::pipeline_guard::inspect_submitted_task(entry, pipeline_override, &known);
        if is_priv {
            self.privileged_task_ids.insert(task_id);
        }
        self.runtime_privileged_nodes.extend(priv_nodes);
        if let Some(session) = crate::session::session_of(entry, pipeline_override) {
            self.sessions.insert(task_id, session);
        }
    }

    pub(super) fn record_submitted_override(&mut self, task_id: i64, pipeline_override: &str) {
        self.segment_tasks.apply_override(task_id, pipeline_override);
        let known = self.known_privileged_nodes();
        let (is_priv, priv_nodes) =
            crate::pipeline_guard::inspect_submitted_override(pipeline_override, &known);
        if is_priv {
            self.privileged_task_ids.insert(task_id);
        }
        self.runtime_privileged_nodes.extend(priv_nodes);
    }
}

impl Drop for InstanceRuntime {
    fn drop(&mut self) {
        self.agents.clear();

        if let Some(tasker) = self.tasker.take() {
            drop(tasker);
        }
        if let Some(controller) = self.controller.take() {
            drop(controller);
        }
        if let Some(resource) = self.resource.take() {
            drop(resource);
        }
    }
}

/// 前端运行日志条目（用于跨页面刷新持久化）
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LogEntryDto {
    pub id: String,
    pub timestamp: String,
    #[serde(rename = "type")]
    pub log_type: String,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub html: Option<String>,
}

/// 每个实例的日志缓冲区默认上限
const DEFAULT_MAX_LOGS: usize = 2000;

/// 运行日志缓冲区（按实例隔离，支持容量限制）
pub struct LogBuffer {
    logs: HashMap<String, VecDeque<LogEntryDto>>,
    max_per_instance: usize,
}

impl Default for LogBuffer {
    fn default() -> Self {
        Self {
            logs: HashMap::new(),
            max_per_instance: DEFAULT_MAX_LOGS,
        }
    }
}

impl LogBuffer {
    pub fn push(&mut self, instance_id: &str, entry: LogEntryDto) {
        let entries = self.logs.entry(instance_id.to_string()).or_default();
        entries.push_back(entry);
        while entries.len() > self.max_per_instance {
            entries.pop_front();
        }
    }

    pub fn get_all(&self) -> &HashMap<String, VecDeque<LogEntryDto>> {
        &self.logs
    }

    pub fn clear_instance(&mut self, instance_id: &str) {
        self.logs.remove(instance_id);
    }
}

type TaskEnded = dyn Fn(Option<&str>, bool) -> Option<String> + Send + Sync;

/// ObsycFramework 运行时状态
#[derive(Default)]
pub struct ObsycState {
    /// All accepted runs, including reporting after the requesting client disconnects.
    pub runs: TaskTracker,
    #[cfg(windows)]
    pub(super) uid_mask: std::sync::OnceLock<std::sync::mpsc::SyncSender<()>>,
    pub library: Library,
    pub resource_dir: Mutex<Option<PathBuf>>,
    pub(crate) instances: Mutex<HashMap<String, InstanceRuntime>>,
    /// 协调更新安装/重启与任务启动，避免在任务运行或启动窗口期触发自动重启
    pub(super) installing: Mutex<bool>,
    /// Controller 连接池：相同配置的 Controller 复用同一个 ObsycControllerHandle
    pub controller_pool: Mutex<HashMap<ControllerConfig, (ManagedController, Option<u64>)>>,
    pub(super) devices: Devices,
    /// Portal ScreenCast 会话的 restore token（仅存内存，不落盘）
    pub portal_restore_token: Mutex<Option<String>>,
    /// 运行日志缓冲区（前端推送，页面刷新后恢复）
    pub log_buffer: Mutex<LogBuffer>,
    /// 开始任务期间对游戏窗口的占用（桌面端与 WebUI 共用），空闲断开时跳过被占用的实例
    pub window_holds: Mutex<WindowHolds>,
    pub(super) task_ended: std::sync::OnceLock<Box<TaskEnded>>,
}

impl ObsycState {
    /// Have this done whenever a task of a queue has ended, however it did. It runs on the thread of the queue:
    /// the next task starts, and the clients hear of the end, once it has returned. It is told the session of the
    /// task, if it was started with one (`with_session`), and whether the run was stopped. What it answers the player reads in
    /// the log of the run.
    pub fn on_task_ended(&self, work: impl Fn(Option<&str>, bool) -> Option<String> + Send + Sync + 'static) {
        let _ = self.task_ended.set(Box::new(work));
    }

    /// Per-client, per-instance scope for optional local geometry annotations.
    pub fn video_channel(id: &str) -> String {
        use std::hash::{DefaultHasher, Hash, Hasher};
        let mut key = DefaultHasher::new();
        id.hash(&mut key);
        format!("ObsycVideo-{}-{:016x}", std::process::id(), key.finish())
    }

    /// Sample the controller cache without a new capture or a lock over native work.
    pub fn debug_video_frame(&self, id: &str) -> Option<(i32, i32, usize, Vec<u8>)> {
        let (controller, index) = {
            let instances = self.instances.try_lock().ok()?;
            let instance = instances.get(id)?;
            (instance.controller.clone()?, instance.task_run_state.current_task_index)
        };
        let frame = controller.cached_image().ok()?;
        let (w, h) = (frame.width(), frame.height());
        if !(1..=8192).contains(&w) || !(1..=8192).contains(&h) || frame.channels() != 3 {
            return None;
        }
        let bytes = frame.raw_data()?;
        (bytes.len() == (w * h * 3) as usize).then(|| (w, h, index, bytes.to_vec()))
    }

    /// 清理所有实例的 agent 子进程
    pub fn cleanup_all_agent_children(&self) {
        let agents: Vec<_> = {
            let mut instances = self.instances.lock().unwrap_or_else(|e| e.into_inner());
            instances
                .values_mut()
                .flat_map(|runtime| runtime.agents.drain(..))
                .collect()
        };
        drop(agents);
    }
}

/// Agent 配置
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentConfig {
    pub child_exec: String,
    pub child_args: Option<Vec<String>>,
    pub identifier: Option<String>,
    /// 连接超时时间（毫秒），-1 表示无限等待
    pub timeout: Option<i64>,
}

/// 任务配置
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskConfig {
    pub entry: String,
    pub pipeline_override: String,
    /// 对应的前端选中任务 ID（用于后端跟踪 per-task 状态）
    #[serde(default)]
    pub selected_task_id: Option<String>,
    /// interface 任务名（如 `SwitchTeam`），仅用于遥测埋点
    #[serde(default)]
    pub task_name: Option<String>,
    /// 任务选项摘要（已由前端脱敏），仅用于遥测埋点
    #[serde(default)]
    pub options: Option<BTreeMap<String, String>>,
}

/// 版本检查结果
#[derive(Serialize)]
pub struct VersionCheckResult {
    /// 当前 ObsycFramework 版本
    pub current: String,
    /// 最小支持版本
    pub minimum: String,
    /// 是否满足最小版本要求
    pub is_compatible: bool,
}

/// Validated launch inputs shared by the desktop and HTTP entry points.
pub struct TaskStart {
    pub instance_id: String,
    pub tasks: Vec<TaskConfig>,
    pub agent_configs: Option<Vec<AgentConfig>>,
    pub cwd: String,
    pub tcp_compat_mode: bool,
    pub pi_envs: Option<HashMap<String, String>>,
    pub reset_state: bool,
    pub controller_info: Option<ControllerInfo>,
    /// 本分段之后尚未提交的分段数量（用于抑制中间分段提前触发 tasks-completed）。
    pub remaining_segments: usize,
    /// 首批提交时为后续分段预置 `"pending"` 状态的选中任务 ID 列表。
    pub extra_pending_selected_ids: Vec<String>,
    /// 多分段运行时首段传给遥测的完整任务名列表。
    pub all_task_names: Option<Vec<String>>,
}

/// A single handoff from a prepared client to the host-owned run.
pub struct Prepared {
    pub request: TaskStart,
    pub reply: Sender<Result<Vec<i64>, String>>,
    /// Host-private continuation payload (multi-segment launch & reconnect plan).
    pub extra: Option<Box<dyn std::any::Any + Send>>,
}

#[cfg(test)]
mod segment_tests {
    use super::SegmentTasks;

    #[test]
    fn only_explicit_boolean_route_flags_establish_a_mode_after_ambiguous_input() {
        let mut segment = SegmentTasks::default();
        let six = SegmentTasks::SIX_POND_ENTRY;
        let route = r#"{"Obsyc_SixFishing":{"custom_action_param":{"route_only":true}}}"#;
        let other = r#"{"Obsyc_SixFishing":{"custom_action_param":{"laps":2}}}"#;
        let fishing = r#"{"Obsyc_SixFishing":{"custom_action_param":{"route_only":false}}}"#;
        segment.record(1, six, "");
        assert_eq!(segment.six_route_only(1), Some(false));
        assert_eq!(segment.six_route_only(2), None);
        for invalid in [
            "{", "null", "[false]",
            r#"{"Obsyc_SixFishing":{"custom_action_param":false}}"#,
            r#"{"Obsyc_SixFishing":{"custom_action_param":{"route_only":"false"}}}"#,
        ] {
            segment.apply_override(1, route);
            segment.apply_override(1, other);
            assert_eq!(segment.six_route_only(1), Some(true));
            assert!(segment.with_six_fishing(vec![1]).is_empty());
            segment.apply_override(1, invalid);
            segment.apply_override(1, other);
            assert_eq!(segment.six_route_only(1), None);
            assert_eq!(segment.with_six_fishing(vec![]), [1]);
            segment.apply_override(1, fishing);
            assert_eq!(segment.six_route_only(1), Some(false));
        }
    }
}

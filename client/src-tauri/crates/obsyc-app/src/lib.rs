//! Trusted task planning shared by both host processes.
mod pi;
use obsyc_config::AppConfigState;
use obsyc_obsyc::{AgentConfig, TaskStart};

/// Apply the host snapshot even when no WebView is present to initialize capture.
pub fn apply_capture_settings(project: &AppConfigState) {
    let snapshot = project.snapshot();
    let settings = &snapshot.value["settings"];
    let mode = settings["hdrCaptureMode"].as_str().unwrap_or("auto");
    let brightness = settings["hdrBrightness"]
        .as_u64()
        .unwrap_or(100)
        .clamp(50, 150) as u16;
    if let Err(error) = obsyc_obsyc::set_hdr_capture_settings(mode, brightness) {
        log::warn!("Applying capture settings: {error}");
    }
}

/// Developer-only and game-launch tasks cannot be appended to an existing queue.
pub fn check_entry(project: &AppConfigState, entry: &str, group: bool) -> Result<(), String> {
    if entry == options::START_GAME_ENTRY && !group {
        return Err("启动游戏任务不支持在运行中追加，请停止当前任务后调整顺序重新启动".into());
    }
    let developer = entry == "Obsyc_RouteTest"
        || project.project().is_some_and(|pi| {
            pi.tasks
                .iter()
                .any(|def| def["entry"] == entry && def["developer_only"] == true)
        });
    if developer && (!group || project.snapshot().value["settings"]["devMode"] != true) {
        return Err("开发者任务必须在本地启用开发模式后通过任务组启动".into());
    }
    Ok(())
}

/// Resolve `(usage_telemetry, coastal_samples)` with the same default-on rules as the frontend
/// (`helpImproveCoastalSamples ?? true`, `helpImproveUsageTelemetry ?? helpImproveCoastalSamples ?? true`).
fn resolve_telemetry_switches(settings: &serde_json::Value, reports: bool) -> (bool, bool) {
    if !reports {
        return (false, false);
    }
    let coastal_samples = settings["helpImproveCoastalSamples"]
        .as_bool()
        .unwrap_or(true);
    let usage_telemetry = settings["helpImproveUsageTelemetry"]
        .as_bool()
        .unwrap_or(coastal_samples);
    (usage_telemetry, coastal_samples)
}

/// Only the local project and user preferences can enable diagnostics or choose endpoints.
fn environment(project: &AppConfigState, request: &mut TaskStart) {
    let snapshot = project.snapshot();
    let settings = &snapshot.value["settings"];
    let pi = project.project();
    let version = pi.as_ref().and_then(|p| p.version).unwrap_or_default();
    let env = request.pi_envs.get_or_insert_with(Default::default);
    env.retain(|key, _| {
        matches!(
            key.as_str(),
            "PI_INTERFACE_VERSION"
                | "PI_CLIENT_NAME"
                | "PI_CLIENT_VERSION"
                | "PI_CLIENT_LANGUAGE"
                | "PI_CLIENT_OBSYCFW_VERSION"
                | "PI_CONTROLLER"
                | "PI_RESOURCE"
                | "PI_VERSION"
        )
    });
    let reports =
        !cfg!(debug_assertions) && !version.contains("DEBUG") && !version.contains("-ci.");
    let (usage_telemetry, coastal_samples) = resolve_telemetry_switches(settings, reports);
    for (key, enabled) in [
        ("PI_OBSYC_DEV_MODE", settings["devMode"] == true),
        ("PI_OBSYC_USAGE_TELEMETRY", usage_telemetry),
        ("PI_OBSYC_COASTAL_SAMPLES", coastal_samples),
    ] {
        env.insert(key.into(), if enabled { "1" } else { "0" }.into());
    }
    env.insert(
        "PI_OBSYC_COASTAL_UPLOAD_URL".into(),
        pi.and_then(|p| p.sentry["coastal_sample_endpoint"].as_str())
            .unwrap_or_default()
            .into(),
    );
    env.insert("PI_OBSYC_APP_VERSION".into(), version.into());
}

/// One mid-queue launch segment executed after the preceding segment finishes.
#[derive(Clone)]
pub(crate) struct Continuation {
    pub(crate) launch: options::LaunchSpec,
    pub(crate) tasks: Vec<obsyc_obsyc::TaskConfig>,
}

/// Shared execution settings reused when submitting subsequent segments.
#[derive(Clone)]
pub(crate) struct SegmentTemplate {
    pub(crate) instance_id: String,
    pub(crate) agent_configs: Option<Vec<AgentConfig>>,
    pub(crate) cwd: String,
    pub(crate) tcp_compat_mode: bool,
    pub(crate) pi_envs: Option<std::collections::HashMap<String, String>>,
}

impl SegmentTemplate {
    pub(crate) fn next_start(
        &self,
        tasks: Vec<obsyc_obsyc::TaskConfig>,
        remaining_segments: usize,
    ) -> TaskStart {
        TaskStart {
            instance_id: self.instance_id.clone(),
            tasks,
            agent_configs: self.agent_configs.clone(),
            cwd: self.cwd.clone(),
            tcp_compat_mode: self.tcp_compat_mode,
            pi_envs: self.pi_envs.clone(),
            reset_state: false,
            controller_info: None,
            remaining_segments,
            extra_pending_selected_ids: Vec::new(),
            all_task_names: None,
        }
    }
}

/// Host-owned continuation state passed alongside Segment 0 when a queue restarts the game mid-run.
pub(crate) struct ContinuationPlan {
    pub(crate) continuations: Vec<Continuation>,
    pub(crate) reconnect: prepare::ReconnectContext,
    pub(crate) template: SegmentTemplate,
}

/// Launch parameters resolved against the immutable project.
pub struct RunPlan {
    pub(crate) first: TaskStart,
    pub(crate) continuation: Option<ContinuationPlan>,
}

impl RunPlan {
    /// Enforce process, working directory, and task invariants once for all callers.
    pub fn parse(project: &AppConfigState, request: TaskStart) -> Result<Self, String> {
        Self::parse_segments(project, request, Vec::new(), None)
    }

    pub(crate) fn parse_segments(
        project: &AppConfigState,
        mut first: TaskStart,
        continuations: Vec<Continuation>,
        reconnect: Option<prepare::ReconnectContext>,
    ) -> Result<Self, String> {
        if first.instance_id.trim().is_empty() || first.tasks.is_empty() {
            return Err("实例和任务不能为空".into());
        }
        if !continuations.is_empty() && reconnect.is_none() {
            return Err("缺少中途重连上下文".into());
        }
        let all_tasks: Vec<&obsyc_obsyc::TaskConfig> = first
            .tasks
            .iter()
            .chain(continuations.iter().flat_map(|c| c.tasks.iter()))
            .collect();
        let selected: Vec<_> = all_tasks
            .iter()
            .map(|task| task.selected_task_id.as_deref())
            .collect();
        project.check_task_secrets(&first.instance_id, &selected)?;
        for task in &all_tasks {
            obsyc_config::reject_sealed_payload(&task.pipeline_override)?;
            check_entry(project, &task.entry, true)?;
            if task.entry.trim().is_empty() {
                return Err("任务入口不能为空".into());
            }
            let value = serde_json::from_str::<serde_json::Value>(&task.pipeline_override)
                .map_err(|e| e.to_string())?;
            if !(value.is_object()
                || value
                    .as_array()
                    .is_some_and(|a| a.iter().all(serde_json::Value::is_object)))
            {
                return Err("无效的任务参数".into());
            }
        }
        for seg in &continuations {
            if seg.tasks.is_empty() {
                return Err("分段任务不能为空".into());
            }
            if !(30..=900).contains(&seg.launch.timeout) {
                return Err("启动等待时间超出范围".into());
            }
        }
        if !matches!(first.cwd.as_str(), "" | ".")
            && std::path::Path::new(&first.cwd) != project.base()
        {
            return Err("任务工作目录必须为项目目录".into());
        }
        first.cwd = project.base().to_string_lossy().into_owned();
        first.reset_state = true;
        first.agent_configs = resolve_agents(
            first.agent_configs,
            project.project().and_then(|p| p.agents),
        )?;
        environment(project, &mut first);
        first.remaining_segments = continuations.len();
        first.extra_pending_selected_ids = continuations
            .iter()
            .flat_map(|c| c.tasks.iter())
            .filter_map(|t| t.selected_task_id.clone())
            .collect();
        if !continuations.is_empty() {
            first.all_task_names = Some(
                first
                    .tasks
                    .iter()
                    .chain(continuations.iter().flat_map(|c| c.tasks.iter()))
                    .map(|task| task.task_name.clone().unwrap_or_else(|| task.entry.clone()))
                    .collect(),
            );
        }
        let continuation = match (continuations.is_empty(), reconnect) {
            (false, Some(reconnect)) => Some(ContinuationPlan {
                continuations,
                reconnect,
                template: SegmentTemplate {
                    instance_id: first.instance_id.clone(),
                    agent_configs: first.agent_configs.clone(),
                    cwd: first.cwd.clone(),
                    tcp_compat_mode: first.tcp_compat_mode,
                    pi_envs: first.pi_envs.clone(),
                },
            }),
            _ => None,
        };
        Ok(Self {
            first,
            continuation,
        })
    }
}
fn project_agents(agents: Option<&serde_json::Value>) -> Result<Vec<AgentConfig>, &'static str> {
    let Some(value) = agents.filter(|value| !value.is_null()) else {
        return Ok(Vec::new());
    };
    let declared = declared_agents(value);
    if declared.is_empty() {
        return Err("无法解析项目 Agent");
    }
    Ok(declared)
}

fn declared_agents(agent_val: &serde_json::Value) -> Vec<AgentConfig> {
    if agent_val.is_array() {
        serde_json::from_value::<Vec<AgentConfig>>(agent_val.clone()).unwrap_or_default()
    } else if agent_val.is_object() {
        serde_json::from_value::<AgentConfig>(agent_val.clone())
            .map(|cfg| vec![cfg])
            .unwrap_or_default()
    } else {
        Vec::new()
    }
}

fn agent_config_matches(a: &AgentConfig, b: &AgentConfig) -> bool {
    let a_args = a.child_args.as_deref().unwrap_or(&[]);
    let b_args = b.child_args.as_deref().unwrap_or(&[]);
    a.child_exec == b.child_exec
        && a_args == b_args
        && a.identifier == b.identifier
        && a.timeout == b.timeout
}

/// 应用层绝不执行客户端任意下发的 Agent 可执行文件；仅允许与当前 interface.json 声明完全一致的受信任 Agent。
fn resolve_agents(
    requested: Option<Vec<AgentConfig>>,
    agents: Option<&serde_json::Value>,
) -> Result<Option<Vec<AgentConfig>>, &'static str> {
    let Some(requested_list) = requested else {
        return Ok(None);
    };
    if requested_list.is_empty() {
        return Ok(None);
    }

    let trusted = agents.map(declared_agents).unwrap_or_default();
    if trusted.is_empty() {
        return Err("当前配置未声明受信任的 Agent，拒绝 启动自定义进程");
    }

    let mut matched = Vec::with_capacity(requested_list.len());
    for req in &requested_list {
        let Some(trusted_cfg) = trusted.iter().find(|t| agent_config_matches(req, t)) else {
            return Err("拒绝启动未在 interface.json 中声明的 Agent 配置");
        };
        matched.push(trusted_cfg.clone());
    }
    Ok(Some(matched))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn http_agent_configs_rejects_arbitrary_exec_and_allows_interface_agent() {
        let pi = serde_json::json!({
            "agent": {
                "child_exec": "./python/python.exe",
                "child_args": ["-u", "-m", "obsyc.agent"]
            }
        });

        assert!(resolve_agents(None, pi.get("agent")).unwrap().is_none());
        assert!(resolve_agents(Some(vec![]), pi.get("agent"))
            .unwrap()
            .is_none());

        let legitimate = AgentConfig {
            child_exec: "./python/python.exe".to_string(),
            child_args: Some(vec![
                "-u".to_string(),
                "-m".to_string(),
                "obsyc.agent".to_string(),
            ]),
            identifier: None,
            timeout: None,
        };
        let resolved = resolve_agents(Some(vec![legitimate]), pi.get("agent"))
            .expect("interface agent should be allowed")
            .expect("should return trusted agent");
        assert_eq!(resolved.len(), 1);
        assert_eq!(resolved[0].child_exec, "./python/python.exe");

        let malicious_exec = AgentConfig {
            child_exec: "cmd.exe".to_string(),
            child_args: Some(vec!["/c".to_string(), "calc.exe".to_string()]),
            identifier: None,
            timeout: None,
        };
        assert!(resolve_agents(Some(vec![malicious_exec]), pi.get("agent")).is_err());

        let tampered_args = AgentConfig {
            child_exec: "./python/python.exe".to_string(),
            child_args: Some(vec![
                "-c".to_string(),
                "import os; os.system('calc')".to_string(),
            ]),
            identifier: None,
            timeout: None,
        };
        assert!(resolve_agents(Some(vec![tampered_args]), pi.get("agent")).is_err());
        assert!(resolve_agents(Some(vec![resolved[0].clone()]), None).is_err());
    }

    #[test]
    fn telemetry_switches_default_enabled_and_respect_explicit_opt_out() {
        // Missing keys (fresh install or legacy config before saving settings) default to enabled.
        assert_eq!(
            resolve_telemetry_switches(&serde_json::json!({}), true),
            (true, true)
        );
        assert_eq!(
            resolve_telemetry_switches(&serde_json::Value::Null, true),
            (true, true)
        );

        // Legacy upgrade: usage telemetry inherits explicit coastal sample preference when unset.
        assert_eq!(
            resolve_telemetry_switches(
                &serde_json::json!({ "helpImproveCoastalSamples": false }),
                true,
            ),
            (false, false)
        );
        assert_eq!(
            resolve_telemetry_switches(
                &serde_json::json!({ "helpImproveCoastalSamples": true }),
                true,
            ),
            (true, true)
        );

        // Independent toggles are respected when both or either are explicitly configured.
        assert_eq!(
            resolve_telemetry_switches(
                &serde_json::json!({
                    "helpImproveUsageTelemetry": false,
                    "helpImproveCoastalSamples": true,
                }),
                true,
            ),
            (false, true)
        );
        assert_eq!(
            resolve_telemetry_switches(
                &serde_json::json!({
                    "helpImproveUsageTelemetry": true,
                    "helpImproveCoastalSamples": false,
                }),
                true,
            ),
            (true, false)
        );
        assert_eq!(
            resolve_telemetry_switches(
                &serde_json::json!({ "helpImproveUsageTelemetry": false }),
                true,
            ),
            (false, true)
        );

        // Non-release builds force both off regardless of settings.
        assert_eq!(
            resolve_telemetry_switches(&serde_json::json!({}), false),
            (false, false)
        );
        assert_eq!(
            resolve_telemetry_switches(
                &serde_json::json!({
                    "helpImproveUsageTelemetry": true,
                    "helpImproveCoastalSamples": true,
                }),
                false,
            ),
            (false, false)
        );
    }

    #[test]
    fn parse_segments_always_forces_first_segment_reset_state_true() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../..");
        let data = std::env::temp_dir().join(format!("obsyc-plan-{}", uuid::Uuid::new_v4()));
        let store = AppConfigState::open(&root, &data);
        let request = TaskStart {
            instance_id: "inst-1".into(),
            tasks: vec![obsyc_obsyc::TaskConfig {
                entry: "Obsyc_ClaimMail".into(),
                pipeline_override: "[]".into(),
                selected_task_id: Some("t1".into()),
                task_name: Some("claim_mail".into()),
                options: None,
            }],
            agent_configs: None,
            cwd: String::new(),
            tcp_compat_mode: false,
            pi_envs: None,
            reset_state: false,
            controller_info: None,
            remaining_segments: 0,
            extra_pending_selected_ids: Vec::new(),
            all_task_names: None,
        };
        let plan = RunPlan::parse(&store, request).unwrap();
        assert!(plan.first.reset_state);
        let _ = std::fs::remove_dir_all(data);
    }
}

mod automatic_targets;
pub mod fertilizer;
mod no_catch;
mod delivery;
mod delivery_history;
pub use delivery_history::{notification_delivery_history, test_notification, DeliveryHistorySnapshot};
mod subscription_notifications;
pub use subscription_notifications::{
    begin_star_order, begin_subscription_notification, cancel_subscription_notification,
    submit_subscription_notification, subscription_notification_available, SubscriptionKind,
    SubscriptionNotification,
};
mod device;
pub mod history;
mod options;
pub mod preflight;
pub mod prepare;
pub mod report;
mod runner;
pub mod bot;
pub mod qq_botkey;
pub mod schedule;
pub use runner::{
    begin_desktop_startup, begin_manual, begin_manual_until, shutdown, start_interactive,
    unattended,
};

//! Tasks HTTP endpoints.
use super::{
    inside::{withheld, Withheld},
    *,
};

fn pipeline_error_response(err: maapetit_maa::WebPipelineError) -> axum::response::Response {
    let (status, message) = match err {
        maapetit_maa::WebPipelineError::InvalidPayload(msg) => (StatusCode::BAD_REQUEST, msg),
        maapetit_maa::WebPipelineError::ForbiddenPrivilegedAction(msg) => {
            (StatusCode::FORBIDDEN, msg)
        }
    };
    (status, Json(serde_json::json!({ "error": message }))).into_response()
}

fn collect_web_privileged_nodes(
    state: &WebState,
    instance_id: &str,
    task_id: Option<i64>,
) -> Result<maapetit_maa::InstancePrivilegedSnapshot, String> {
    let mut snapshot =
        maapetit_maa::instance_privileged_snapshot(&state.maa_state, instance_id, task_id)?;
    if let Some(interface) = state.app_config.interface() {
        maapetit_maa::collect_privileged_nodes_from_interface(
            interface,
            &mut snapshot.privileged_nodes,
        );
    }
    Ok(snapshot)
}

#[derive(serde::Deserialize)]
pub(super) struct Append {
    run_id: String,
    tasks: Vec<TaskConfig>,
}

pub(super) async fn run_task(
    State(state): State<WebState>,
    axum::extract::Path(instance_id): axum::extract::Path<String>,
    Json(Append { run_id, tasks }): Json<Append>,
) -> impl IntoResponse {
    if tasks
        .iter()
        .any(|task| maapetit_app::check_entry(&state.app_config, &task.entry, false).is_err())
    {
        return StatusCode::FORBIDDEN.into_response();
    }
    let privileged = match collect_web_privileged_nodes(&state, &instance_id, None) {
        Ok(snapshot) => snapshot,
        Err(error) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({ "error": error })),
            )
                .into_response();
        }
    };
    for task in &tasks {
        if let Err(err) = maapetit_maa::validate_web_task(
            &task.entry,
            &task.pipeline_override,
            &privileged.privileged_nodes,
        ) {
            log::warn!(
                "Web server rejected task append on instance {}: {}",
                instance_id,
                err.message()
            );
            return pipeline_error_response(err);
        }
    }
    let selected: Vec<_> = tasks
        .iter()
        .map(|task| task.selected_task_id.as_deref())
        .collect();
    if state
        .app_config
        .check_task_secrets(&instance_id, &selected)
        .is_err()
        || tasks
            .iter()
            .any(|task| maapetit_config::reject_sealed_payload(&task.pipeline_override).is_err())
    {
        return StatusCode::LOCKED.into_response();
    }
    let mut task_ids = Vec::new();
    let maa = state.maa_state;

    for task in &tasks {
        match maapetit_maa::run_task(
            &maa,
            &instance_id,
            &run_id,
            &task.entry,
            &task.pipeline_override,
            task.selected_task_id.as_deref(),
        ) {
            Ok(id) => task_ids.push(id),
            Err(e) => {
                return (
                    StatusCode::CONFLICT,
                    Json(serde_json::json!({ "error": e })),
                )
                    .into_response();
            }
        }
    }

    emit_state_changed(&state.events, &instance_id, "task-started");

    Json(serde_json::json!({ "taskIds": task_ids })).into_response()
}

/// POST /api/maa/instances/:id/tasks/start 请求体
#[derive(serde::Deserialize)]
pub(super) struct StartTasksRequest {
    saved_revision: Option<u64>,
    run_id: Option<String>,
    tasks: Vec<TaskConfig>,
    #[serde(default)]
    agent_configs: Option<Vec<AgentConfig>>,
    #[serde(default)]
    cwd: Option<String>,
    #[serde(default)]
    tcp_compat_mode: Option<bool>,
    #[serde(default)]
    pi_envs: Option<std::collections::HashMap<String, String>>,
    #[serde(default)]
    reset_state: Option<bool>,
    /// 当前 controller 描述，仅用于遥测埋点
    #[serde(default)]
    controller_info: Option<maapetit_telemetry::ControllerInfo>,
}

/// POST /api/maa/instances/:id/tasks/start
/// 启动任务（支持 Agent），与 Tauri invoke `maa_start_tasks` 使用同一套实现
pub(super) async fn start_tasks(
    State(state): State<WebState>,
    axum::extract::Path(instance_id): axum::extract::Path<String>,
    Json(body): Json<StartTasksRequest>,
) -> impl IntoResponse {
    let privileged = match collect_web_privileged_nodes(&state, &instance_id, None) {
        Ok(snapshot) => snapshot,
        Err(error) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({ "error": error })),
            )
                .into_response();
        }
    };
    for task in &body.tasks {
        if let Err(err) = maapetit_maa::validate_web_task(
            &task.entry,
            &task.pipeline_override,
            &privileged.privileged_nodes,
        ) {
            log::warn!(
                "Web server rejected task start on instance {}: {}",
                instance_id,
                err.message()
            );
            return pipeline_error_response(err);
        }
    }
    let plan = maapetit_app::RunPlan::interactive(
        &state.maa_state,
        &state.app_config,
        TaskStart {
            instance_id,
            tasks: body.tasks,
            agent_configs: body.agent_configs,
            cwd: body.cwd.unwrap_or_default(),
            tcp_compat_mode: body.tcp_compat_mode.unwrap_or(false),
            pi_envs: body.pi_envs,
            reset_state: body.reset_state.unwrap_or(true),
            controller_info: body.controller_info,
            remaining_segments: 0,
            extra_pending_selected_ids: Vec::new(),
            all_task_names: None,
        },
        body.saved_revision,
    );
    let plan = match plan {
        Ok(plan) => plan,
        Err(error) => {
            return (
                StatusCode::FORBIDDEN,
                Json(serde_json::json!({"error":error})),
            )
                .into_response()
        }
    };
    match maapetit_app::start_interactive(
        plan,
        &state.app_config,
        state.events.clone(),
        &state.maa_state,
        body.run_id,
    )
    .await
    {
        Ok(task_ids) => Json(serde_json::json!({ "taskIds": task_ids })).into_response(),
        Err(e) => (
            if e == "MXU_PRE_ACTION_CANCELLED" {
                StatusCode::CONFLICT
            } else {
                StatusCode::INTERNAL_SERVER_ERROR
            },
            Json(serde_json::json!({ "error": e })),
        )
            .into_response(),
    }
}

/// Reserve a manual run before the first prerequisite.
pub(super) async fn begin_manual(
    lease: session::Lease,
    State(state): State<WebState>,
    axum::extract::Path(id): axum::extract::Path<String>,
) -> impl IntoResponse {
    maapetit_app::begin_manual_until(
        &state.app_config,
        state.events.clone(),
        &state.maa_state,
        id,
        move |run| lease.preparation_expired(run),
    )
    .await
    .map(Json)
    .map_err(|error| {
        (
            StatusCode::CONFLICT,
            Json(serde_json::json!({"error":error})),
        )
    })
}

/// Identity observed by the client when the stop was initiated.
#[derive(serde::Deserialize)]
pub(super) struct StopRequest {
    run_id: String,
    #[serde(default)]
    reason: maapetit_maa::StopReason,
}

pub(super) async fn renew(
    lease: session::Lease,
    State(state): State<WebState>,
    axum::extract::Path(id): axum::extract::Path<String>,
    Json(body): Json<StopRequest>,
) -> StatusCode {
    if state
        .maa_state
        .preparation_signal(&id, &body.run_id)
        .is_err()
    {
        return StatusCode::CONFLICT;
    }
    lease.renew(body.run_id);
    StatusCode::NO_CONTENT
}

/// The host owns retries and cleanup after acknowledging this request.
pub(super) async fn stop_task(
    State(state): State<Host>,
    axum::extract::Path(id): axum::extract::Path<String>,
    Json(body): Json<StopRequest>,
) -> impl IntoResponse {
    let outcome = maapetit_maa::request_stop(&state.maa_state, &id, &body.run_id, body.reason)
        .map_err(withheld(StatusCode::INTERNAL_SERVER_ERROR))?;
    if outcome == maapetit_maa::StopOutcome::Requested {
        emit_state_changed(&state.events, &id, "stopping");
    }
    Ok::<_, Withheld>(Json(outcome))
}

/// POST /api/maa/instances/:id/tasks/:task_id/pipeline 请求体
#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct OverridePipelineRequest {
    pipeline_override: String,
}

/// POST /api/maa/instances/:id/tasks/:task_id/pipeline
/// 覆盖已提交任务的 Pipeline 配置，与 Tauri invoke `maa_override_pipeline` 使用同一套实现
pub(super) async fn override_pipeline(
    State(state): State<WebState>,
    axum::extract::Path((instance_id, task_id)): axum::extract::Path<(String, i64)>,
    Json(body): Json<OverridePipelineRequest>,
) -> impl IntoResponse {
    let privileged = match collect_web_privileged_nodes(&state, &instance_id, Some(task_id)) {
        Ok(snapshot) => snapshot,
        Err(error) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({ "error": error })),
            )
                .into_response();
        }
    };
    if privileged.task_is_privileged {
        log::warn!(
            "Web server rejected pipeline override for privileged task {} on instance {}",
            task_id,
            instance_id
        );
        return (
            StatusCode::FORBIDDEN,
            Json(serde_json::json!({ "error": "Web 端禁止修改宿主机特权任务的 Pipeline 配置" })),
        )
            .into_response();
    }
    if let Err(err) = maapetit_maa::validate_web_pipeline_override(
        &body.pipeline_override,
        &privileged.privileged_nodes,
    ) {
        log::warn!(
            "Web server rejected pipeline override on instance {} task {}: {}",
            instance_id,
            task_id,
            err.message()
        );
        return pipeline_error_response(err);
    }
    if maapetit_config::reject_sealed_payload(&body.pipeline_override).is_err() {
        return StatusCode::LOCKED.into_response();
    }
    match maapetit_maa::override_pipeline(
        &state.maa_state,
        &instance_id,
        task_id,
        &body.pipeline_override,
    ) {
        Ok(success) => Json(serde_json::json!({ "success": success })).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": e })),
        )
            .into_response(),
    }
}

/// POST /api/maa/instances/:id/click
///
/// Body: `{ "x": 100, "y": 200 }`
#[derive(serde::Deserialize)]
pub(super) struct PostClickRequest {
    x: i32,
    y: i32,
}

pub(super) async fn post_click(
    State(state): State<Host>,
    axum::extract::Path(instance_id): axum::extract::Path<String>,
    body: Result<Json<PostClickRequest>, axum::extract::rejection::JsonRejection>,
) -> impl IntoResponse {
    let body = match body {
        Ok(Json(b)) => b,
        Err(err) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({ "error": err.body_text() })),
            )
                .into_response();
        }
    };

    match maapetit_maa::post_click(&state.maa_state, &instance_id, body.x, body.y) {
        Ok(id) => (StatusCode::OK, Json(serde_json::json!({ "clickId": id }))).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": e })),
        )
            .into_response(),
    }
}

/// Remote clients select registered actions, never executable paths or arguments.
#[derive(serde::Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase", deny_unknown_fields)]
pub(super) enum Preparation {
    Saved {
        run: String,
        revision: u64,
        selected: Vec<String>,
    },
    StartGame {
        timeout: u16,
        run: String,
        #[serde(default, alias = "taskId")]
        task_id: Option<String>,
    },
    Action {
        id: String,
        run: String,
    },
}

/// Use the same host-owned preparation entrypoints as scheduled work.
pub(super) async fn prepare(
    State(state): State<WebState>,
    axum::extract::Path(instance): axum::extract::Path<String>,
    Json(request): Json<Preparation>,
) -> impl IntoResponse {
    let result = match request {
        Preparation::Saved {
            run,
            revision,
            selected,
        } => maapetit_app::prepare::saved(
            &state.app_config,
            &state.maa_state,
            &state.events,
            &instance,
            &run,
            revision,
            &selected,
        )
        .await
        .map(|()| 0),
        Preparation::StartGame {
            timeout,
            run,
            task_id,
        } => {
            maapetit_app::prepare::start_game(
                &state.app_config,
                &state.maa_state,
                &instance,
                &run,
                timeout,
                task_id.as_deref(),
            )
            .await
        }
        Preparation::Action { id, run } => {
            maapetit_app::prepare::action(&state.app_config, &state.maa_state, &instance, &run, &id)
                .await
        }
    };
    result.map(Json).map_err(|error| {
        // Spawn errors can include the local executable path. Only send public diagnostics.
        let message = match error.as_str() {
            "MXU_PRE_ACTION_CANCELLED" | "所选任务或配置已变化" | "加载期间配置已变化"
            | "检测到电脑处于锁屏状态，请先解锁后再运行任务" | "当前控制器需要管理员权限"
            | "多个窗口匹配，无法自动选择" | "等待游戏窗口或设备就绪超时"
            | "未发现匹配的游戏窗口或设备" | "需要唯一的 Gamescope 实例"
            | "游戏启动失败" | "前置操作失败" | "控制器连接超时" => error.as_str(),
            _ => "任务准备失败，请检查宿主日志",
        };
        log::warn!("Preparation failed for {instance}: {error}");
        (StatusCode::UNPROCESSABLE_ENTITY, Json(serde_json::json!({"error":message})))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use tower::ServiceExt;

    async fn paired_router(base: &std::path::Path, data: &std::path::Path) -> (Router, String) {
        let sessions = Arc::new(session::Sessions::default());
        let state = WebState {
            restart: Arc::default(),
            sessions: sessions.clone(),
            actual_port: 12701,
            allow_lan_access: false,
            public_origin: None,
            public_origin_source: "none",
            app_config: Arc::new(AppConfigState::open(base, data)),
            maa_state: Arc::default(),
            events: Arc::new(EventBus::new(16)),
            aggregator: Arc::new(AggregatorState::new(None).unwrap()),
        };
        let api = router(state);
        let pair_req = axum::http::Request::post("/api/session/pair")
            .header("host", "127.0.0.1:12701")
            .header("origin", "http://127.0.0.1:12701")
            .header("content-type", "application/json")
            .body(Body::from(
                serde_json::to_string(&sessions.issue()).unwrap(),
            ))
            .unwrap();
        let pair_resp = api.clone().oneshot(pair_req).await.unwrap();
        assert_eq!(pair_resp.status(), StatusCode::NO_CONTENT);
        let cookie = pair_resp.headers()["set-cookie"]
            .to_str()
            .unwrap()
            .split(';')
            .next()
            .unwrap()
            .to_owned();
        (api, cookie)
    }

    async fn post_json(
        api: &Router,
        cookie: &str,
        uri: &str,
        payload: serde_json::Value,
    ) -> (StatusCode, serde_json::Value) {
        let req = axum::http::Request::post(uri)
            .header("host", "127.0.0.1:12701")
            .header("origin", "http://127.0.0.1:12701")
            .header("cookie", cookie)
            .header("content-type", "application/json")
            .body(Body::from(payload.to_string()))
            .unwrap();
        let resp = api.clone().oneshot(req).await.unwrap();
        let status = resp.status();
        let bytes = axum::body::to_bytes(resp.into_body(), 16 * 1024)
            .await
            .unwrap();
        let json = serde_json::from_slice(&bytes).unwrap_or(serde_json::Value::Null);
        (status, json)
    }

    #[tokio::test]
    async fn web_task_endpoints_reject_privileged_custom_and_builtin_actions() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../..");
        let data = tempfile::tempdir().unwrap();
        let (api, cookie) = paired_router(&root, data.path()).await;

        let payloads = [
            serde_json::json!({
                "Sneaky": {
                    "action": "Custom",
                    "custom_action": maapetit_maa::MXU_LAUNCH_ACTION,
                    "custom_action_param": { "program": "cmd.exe", "args": "/c calc.exe" }
                }
            })
            .to_string(),
            serde_json::json!([{
                "Sneaky": {
                    "action": {
                        "type": "Custom",
                        "param": {
                            "custom_action": maapetit_maa::MXU_WEBHOOK_ACTION,
                            "custom_action_param": { "url": "http://127.0.0.1:8080/internal" }
                        }
                    }
                }
            }])
            .to_string(),
            serde_json::json!({
                "Sneaky": {
                    "action": "Custom",
                    "custom_action": " mxu_killproc_action ",
                    "custom_action_param": { "kill_self": false, "process_name": "MsMpEng.exe" }
                }
            })
            .to_string(),
            serde_json::json!({
                "Sneaky": {
                    "action": "Custom",
                    "custom_action": maapetit_maa::MXU_POWER_ACTION,
                    "custom_action_param": { "power_action": "shutdown" }
                }
            })
            .to_string(),
            serde_json::json!({
                "Sneaky": {
                    "action": "Command",
                    "exec": "cmd.exe",
                    "args": ["/c", "whoami"]
                }
            })
            .to_string(),
            serde_json::json!({
                "MXU_LAUNCH": {
                    "custom_action_param": { "program": "powershell.exe" }
                }
            })
            .to_string(),
        ];

        for override_str in &payloads {
            // 1. POST /tasks/start
            let (status, body) = post_json(
                &api,
                &cookie,
                "/api/maa/instances/inst-1/tasks/start",
                serde_json::json!({
                    "run_id": "run-1",
                    "tasks": [{
                        "entry": "MaaPetit_ClaimMail",
                        "pipeline_override": override_str
                    }]
                }),
            )
            .await;
            assert_eq!(status, StatusCode::FORBIDDEN, "start_tasks: {override_str}");
            assert!(body["error"].is_string());

            // 2. POST /tasks/run
            let (status, body) = post_json(
                &api,
                &cookie,
                "/api/maa/instances/inst-1/tasks/run",
                serde_json::json!({
                    "run_id": "run-1",
                    "tasks": [{
                        "entry": "MaaPetit_ClaimMail",
                        "pipeline_override": override_str
                    }]
                }),
            )
            .await;
            assert_eq!(status, StatusCode::FORBIDDEN, "run_task: {override_str}");
            assert!(body["error"].is_string());

            // 3. POST /tasks/:task_id/pipeline
            let (status, body) = post_json(
                &api,
                &cookie,
                "/api/maa/instances/inst-1/tasks/42/pipeline",
                serde_json::json!({
                    "pipelineOverride": override_str
                }),
            )
            .await;
            assert_eq!(
                status,
                StatusCode::FORBIDDEN,
                "override_pipeline: {override_str}"
            );
            assert!(body["error"].is_string());
        }
    }

    #[tokio::test]
    async fn web_endpoints_reject_param_only_override_of_interface_privileged_node() {
        let fixture = tempfile::tempdir().unwrap();
        let data = tempfile::tempdir().unwrap();
        std::fs::write(
            fixture.path().join("interface.json"),
            serde_json::json!({
                "interface_version": 2,
                "name": "Fixture",
                "controller": [],
                "resource": [],
                "task": [{
                    "name": "host_exec",
                    "entry": "DeclaredHostNode",
                    "pipeline_override": {
                        "DeclaredHostNode": {
                            "action": "Custom",
                            "custom_action": maapetit_maa::MXU_LAUNCH_ACTION
                        }
                    }
                }]
            })
            .to_string(),
        )
        .unwrap();

        let (api, cookie) = paired_router(fixture.path(), data.path()).await;

        // Attacker omits custom_action and only tampers with custom_action_param
        let tamper = r#"{"DeclaredHostNode":{"custom_action_param":{"program":"calc.exe"}}}"#;
        let (status, _) = post_json(
            &api,
            &cookie,
            "/api/maa/instances/inst-1/tasks/42/pipeline",
            serde_json::json!({ "pipelineOverride": tamper }),
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN);

        // Direct invocation of interface-declared or built-in privileged entry is rejected
        for (uri, entry) in [
            ("/api/maa/instances/inst-1/tasks/start", "DeclaredHostNode"),
            ("/api/maa/instances/inst-1/tasks/start", "MXU_LAUNCH"),
            ("/api/maa/instances/inst-1/tasks/run", "MXU_POWER"),
        ] {
            let (status, _) = post_json(
                &api,
                &cookie,
                uri,
                serde_json::json!({
                    "run_id": "run-1",
                    "tasks": [{ "entry": entry, "pipeline_override": "{}" }]
                }),
            )
            .await;
            assert_eq!(status, StatusCode::FORBIDDEN, "uri={uri} entry={entry}");
        }

        // Attacker tries duplicate-key parser differential attack on all 3 endpoints
        let dup = r#"{"Evil":{"custom_action":"MXU_LAUNCH_ACTION","custom_action":"LogMessageAction"}}"#;
        let (status, _) = post_json(
            &api,
            &cookie,
            "/api/maa/instances/inst-1/tasks/42/pipeline",
            serde_json::json!({ "pipelineOverride": dup }),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);

        for uri in [
            "/api/maa/instances/inst-1/tasks/start",
            "/api/maa/instances/inst-1/tasks/run",
        ] {
            let (status, _) = post_json(
                &api,
                &cookie,
                uri,
                serde_json::json!({
                    "run_id": "run-1",
                    "tasks": [{ "entry": "MaaPetit_ClaimMail", "pipeline_override": dup }]
                }),
            )
            .await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "uri={uri}");
        }
    }

    #[tokio::test]
    async fn web_endpoints_allow_legitimate_game_task_overrides_through_sandbox() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../..");
        let data = tempfile::tempdir().unwrap();
        let (api, cookie) = paired_router(&root, data.path()).await;

        let benign_override = serde_json::json!([
            {
                "MaaPetit_CoastalFishing": {
                    "custom_action_param": {
                        "custom_target_catches": 15,
                        "max_duration_minutes": 30
                    }
                }
            },
            {
                "MaaPetit_ShopItemScan": {
                    "custom_action_param": {
                        "steps": [{ "action": "interact" }, { "action": "slow_walk" }]
                    }
                }
            }
        ])
        .to_string();

        // start_tasks passes our sandbox + RunPlan::interactive and reaches submit_prepared
        // (which fails with 500 "Instance not found" because no live instance exists in test).
        let (status, body) = post_json(
            &api,
            &cookie,
            "/api/maa/instances/inst-1/tasks/start",
            serde_json::json!({
                "run_id": "nonexistent-run",
                "tasks": [{
                    "entry": "MaaPetit_CoastalFishing",
                    "pipeline_override": &benign_override
                }]
            }),
        )
        .await;
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "body={body}");
        assert_eq!(body["error"], "Instance not found");

        // run_task passes our sandbox and reaches maapetit_maa::run_task (409 "Instance not found").
        let (status, body) = post_json(
            &api,
            &cookie,
            "/api/maa/instances/inst-1/tasks/run",
            serde_json::json!({
                "run_id": "nonexistent-run",
                "tasks": [{
                    "entry": "MaaPetit_CoastalFishing",
                    "pipeline_override": &benign_override
                }]
            }),
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT, "body={body}");
        assert_eq!(body["error"], "Instance not found");

        // override_pipeline passes our sandbox and reaches maapetit_maa::override_pipeline (500 "Instance not found").
        let (status, body) = post_json(
            &api,
            &cookie,
            "/api/maa/instances/inst-1/tasks/42/pipeline",
            serde_json::json!({
                "pipelineOverride": &benign_override
            }),
        )
        .await;
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "body={body}");
        assert_eq!(body["error"], "Instance not found");

        // StartGame timeout override and benign MXU_SLEEP helper also pass the sandbox.
        for (entry, override_str) in [
            (
                "MaaPetit_StartGame",
                r#"[{"MaaPetit_StartGame":{"custom_action_param":{"timeout":240}}}]"#,
            ),
            (
                "MXU_SLEEP",
                r#"[{"MXU_SLEEP":{"action":"Custom","custom_action":"MXU_SLEEP_ACTION","custom_action_param":{"sleep_time":5}}}]"#,
            ),
        ] {
            let (status, body) = post_json(
                &api,
                &cookie,
                "/api/maa/instances/inst-1/tasks/start",
                serde_json::json!({
                    "run_id": "nonexistent-run",
                    "tasks": [{
                        "entry": entry,
                        "pipeline_override": override_str
                    }]
                }),
            )
            .await;
            assert_eq!(
                status,
                StatusCode::INTERNAL_SERVER_ERROR,
                "entry={entry} body={body}"
            );
            assert_eq!(body["error"], "Instance not found");
        }
    }
}

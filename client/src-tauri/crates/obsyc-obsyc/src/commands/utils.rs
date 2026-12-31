//! 辅助函数
//!
//! 提供路径处理和其他通用工具函数

use super::types::ObsycState;
use crate::events::ObsycCallbackEvent;
use crate::events::{CoreEvent, EventBus};
use std::sync::Arc;

/// 发送回调事件（经统一事件总线分发到 WebSocket 与可选桌面宿主）
pub fn emit_callback_event<S: Into<String>>(events: &EventBus, message: S, details: S) {
    events.emit(CoreEvent::ObsycCallback(ObsycCallbackEvent {
        instance_id: None,
        message: message.into(),
        details: details.into(),
    }));
}

/// 任务和节点回调可能早于前端的任务映射刷新，随原始消息传递所属实例。
pub fn emit_instance_callback(events: &EventBus, instance_id: &str, message: &str, details: &str) {
    events.emit(CoreEvent::ObsycCallback(ObsycCallbackEvent {
        instance_id: Some(instance_id.to_owned()),
        message: message.to_owned(),
        details: details.to_owned(),
    }));
}

/// 发送实例状态变更事件（经统一事件总线分发到 WebSocket 与可选桌面宿主）
///
/// 桌面端和 WebUI 端都会收到此事件，用于刷新 `isRunning`、连接状态等运行时信息。
pub fn emit_state_changed(events: &EventBus, instance_id: &str, kind: &str) {
    events.emit(CoreEvent::StateChanged {
        instance_id: instance_id.to_string(),
        kind: kind.to_string(),
    });
}

/// 处理 ObsycFramework 任务回调，在 Rust 侧更新 TaskRunState（单一真相来源）
///
/// 应在 tasker sink 中调用，在 `emit_callback_event` 之前处理任务状态变更。
/// 负责跟踪 Tasker.Task.Starting / Succeeded / Failed，并在所有任务完成后
/// 更新 `overall_status` 并发射 `tasks-completed` 事件。
pub fn handle_task_callback(
    obsyc_state: &Arc<ObsycState>,
    events: &EventBus,
    instance_id: &str,
    message: &str,
    details: &str,
) {
    let is_started = message == "Tasker.Task.Starting";
    let is_succeeded = message == "Tasker.Task.Succeeded";
    let is_failed = message == "Tasker.Task.Failed";

    if !is_started && !is_succeeded && !is_failed {
        return;
    }

    // 解析 task_id
    let task_id: i64 = match serde_json::from_str::<serde_json::Value>(details)
        .ok()
        .and_then(|v| v.get("task_id").and_then(|id| id.as_i64()))
    {
        Some(id) => id,
        None => return,
    };

    let (mut stopped, mut session) = (false, None);
    let all_done = {
        let mut instances = match obsyc_state.instances.lock() {
            Ok(g) => g,
            Err(_) => return,
        };
        let instance = match instances.get_mut(instance_id) {
            Some(i) => i,
            None => return,
        };
        let remaining_segments = instance.remaining_segments;
        let state = &mut instance.task_run_state;

        if !state.pending_task_ids.contains(&task_id) {
            return;
        }
        if is_started {
            // 任务开始：定位该任务在队列中的索引，更新当前索引和状态
            if let Some(idx) = state.pending_task_ids.iter().position(|&id| id == task_id) {
                state.current_task_index = idx;
            }
            if let Some(selected_id) = state.mappings.get(&task_id).cloned() {
                state.statuses.insert(selected_id, "running".to_string());
            }
            false // 未完成
        } else {
            // 任务成功或失败
            stopped = instance.stop.requested();
            session = instance.sessions.get(&task_id).cloned();
            let status_str = if is_succeeded { "succeeded" } else { "failed" };
            if let Some(selected_id) = state.mappings.get(&task_id).cloned() {
                state.statuses.insert(selected_id, status_str.to_string());
            }

            // 检查所有已入队任务是否均已完成（存在待执行后续分段时暂不触发整轮完成）
            let all_completed = remaining_segments == 0
                && state.pending_task_ids.iter().all(|id| {
                    state
                        .mappings
                        .get(id)
                        .and_then(|sel_id| state.statuses.get(sel_id))
                        .map(|s| s == "succeeded" || s == "failed")
                        .unwrap_or(false)
                });

            if all_completed {
                let has_failed = state.statuses.values().any(|s| s == "failed");
                state.overall_status =
                    Some(if has_failed { "Failed" } else { "Succeeded" }.to_string());
            }

            all_completed
        }
    }; // 锁在此处释放

    // 遥测埋点（锁外调用，仅操作 telemetry 内部的 RUNS 锁）
    if is_started {
        obsyc_telemetry::on_task_start(instance_id, task_id);
    } else {
        if let Some(line) = obsyc_state.task_ended.get().and_then(|work| work(session.as_deref(), stopped)) {
            events.emit(CoreEvent::AgentOutput { instance_id: instance_id.to_owned(), stream: "stderr".to_owned(), line });
        }
        obsyc_telemetry::on_task_finished(instance_id, task_id, is_succeeded);
        events.emit(CoreEvent::FishingStatsChanged);
        events.emit(CoreEvent::HarvestStatsChanged);
        events.emit(CoreEvent::RedeemCodesChanged);
        // It may have written the cooking record of the account.
        events.emit(CoreEvent::RecordsWritten);
    }
    if all_done {
        obsyc_telemetry::on_run_finished(instance_id);
    }

    // 通知前端刷新状态
    emit_state_changed(events, instance_id, "task-progress");
    if all_done {
        emit_state_changed(events, instance_id, "tasks-completed");
    }
}

/// 发送配置变更事件（经统一事件总线分发到 WebSocket 与可选桌面宿主）
///
/// 各客户端收到后应重新拉取配置并 `importConfig`（需配合 `consumeSelfSave` 跳过自身触发）。
pub fn emit_config_changed(events: &EventBus, revision: u64, change: Option<String>) {
    events.emit(CoreEvent::ConfigChanged { revision, change });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn intermediate_segment_completion_does_not_emit_tasks_completed() {
        let state = Arc::new(ObsycState::default());
        let events = EventBus::new(16);
        let mut rx = events.subscribe();
        {
            let mut instances = state.instances.lock().unwrap();
            let rt = instances.entry("inst".into()).or_default();
            rt.remaining_segments = 1;
            rt.task_run_state.register(101, Some("t1"));
            rt.task_run_state
                .statuses
                .insert("t2".into(), "pending".into());
        }

        handle_task_callback(&state, &events, "inst", "Tasker.Task.Succeeded", r#"{"task_id":101}"#);

        let snap = state.instances.lock().unwrap();
        let trs = &snap.get("inst").unwrap().task_run_state;
        assert_eq!(trs.statuses.get("t1").map(String::as_str), Some("succeeded"));
        assert_eq!(trs.overall_status.as_deref(), Some("Running"));
        drop(snap);

        let mut emitted = Vec::new();
        while let Ok(evt) = rx.try_recv() {
            if let CoreEvent::StateChanged { kind, .. } = evt {
                emitted.push(kind);
            }
        }
        assert!(emitted.contains(&"task-progress".to_string()));
        assert!(!emitted.contains(&"tasks-completed".to_string()));

        // Final segment completion emits tasks-completed.
        {
            let mut instances = state.instances.lock().unwrap();
            let rt = instances.get_mut("inst").unwrap();
            rt.remaining_segments = 0;
            rt.task_run_state.register(102, Some("t2"));
        }
        handle_task_callback(&state, &events, "inst", "Tasker.Task.Succeeded", r#"{"task_id":102}"#);
        let mut final_emitted = Vec::new();
        while let Ok(evt) = rx.try_recv() {
            if let CoreEvent::StateChanged { kind, .. } = evt {
                final_emitted.push(kind);
            }
        }
        assert!(final_emitted.contains(&"tasks-completed".to_string()));
    }

    #[test]
    fn what_a_task_leaves_is_seen_to_before_anybody_hears_that_it_ended() {
        let (state, events) = (Arc::new(ObsycState::default()), Arc::new(EventBus::new(16)));
        let stop = {
            let mut instances = state.instances.lock().unwrap();
            let rt = instances.entry("inst".into()).or_default();
            rt.record_submitted_task(101, "Scan", r#"[{}, {"Scan": {"custom_action_param": {"session": "of the scan"}}}]"#);
            rt.record_submitted_task(102, "Mail", "[]");
            rt.task_run_state.register(101, Some("t1"));
            rt.task_run_state.register(102, Some("t2"));
            rt.stop.clone()
        };
        let mut heard = events.subscribe();
        let told = Arc::new(std::sync::Mutex::new(Vec::new()));
        let (notes, before) = (told.clone(), std::sync::Mutex::new(events.subscribe()));
        state.on_task_ended(move |session, stopped| {
            let quiet = before.lock().unwrap().try_recv().is_err();
            notes.lock().unwrap().push((session.map(str::to_owned), stopped, quiet));
            session.map(|session| format!("nothing {session} was saved"))
        });
        let report = |message: &str, id: i64| {
            handle_task_callback(&state, &events, "inst", message, &format!(r#"{{"task_id":{id}}}"#));
        };
        report("Tasker.Task.Succeeded", 101);
        assert_eq!(*told.lock().unwrap(), [(Some("of the scan".to_owned()), false, true)]);
        let first = heard.try_recv().unwrap();
        let said = |event: &CoreEvent| matches!(event, CoreEvent::AgentOutput { line, instance_id, .. } if line == "nothing of the scan was saved" && instance_id == "inst");
        assert!(said(&first), "in the log of its run: {first:?}");
        // The pages read their records again when they hear this, and nothing else tells them to: the callback by which they hear that the
        // task has ended is only passed on after it (`add_sink` in `obsyc_agent/lifecycle.rs`).
        let mut written = || std::iter::from_fn(|| heard.try_recv().ok()).filter(|event| matches!(event, CoreEvent::RecordsWritten)).count();
        assert_eq!(written(), 1);
        report("Tasker.Task.Starting", 102);
        report("Tasker.Task.Failed", 999); // not one of this queue
        assert_eq!((told.lock().unwrap().len(), written()), (1, 0));
        stop.set(crate::StopReason::User);
        report("Tasker.Task.Failed", 102);
        assert_eq!(written(), 1, "also of one that failed, or was stopped");
        let told = told.lock().unwrap();
        assert_eq!((&told[1].0, told[1].1), (&None, true), "a stop is told of the task it stopped");
    }

    #[test]
    fn a_page_opened_during_a_run_is_told_which_report_is_of_that_run() {
        let (state, events) = (Arc::new(ObsycState::default()), EventBus::new(16));
        let begin = |id: &str| {
            let run = crate::ActiveRun { id: id.into(), trigger: crate::RunTrigger::Manual, started_at: 0, policy: None };
            crate::Reservation::acquire(&state, "inst", run, &events).unwrap()
        };
        let session = || crate::get_instance_state(&state, "inst").unwrap().session;

        let scan = begin("scan");
        assert_eq!(session(), None, "it still looks for the game, and the last report is of a run before");
        {
            let mut instances = state.instances.lock().unwrap();
            let rt = instances.get_mut("inst").unwrap();
            rt.record_submitted_task(101, "Scan", r#"[{"Scan": {"custom_action_param": {"session": "of the scan"}}}]"#);
            rt.task_run_state.register(101, Some("t1"));
        }
        assert_eq!(session().as_deref(), Some("of the scan"));
        handle_task_callback(&state, &events, "inst", "Tasker.Task.Succeeded", r#"{"task_id":101}"#);
        assert_eq!(session().as_deref(), Some("of the scan"), "the task has ended, the run has not");
        drop(scan);
        assert_eq!(session(), None);
        let _next = begin("next");
        assert_eq!(session(), None);
    }

    #[test]
    fn partial_post_task_failure_marks_failed_and_prevents_succeeded_overall_status() {
        let state = Arc::new(ObsycState::default());
        let events = EventBus::new(16);
        {
            let mut instances = state.instances.lock().unwrap();
            let rt = instances.entry("inst".into()).or_default();
            // Continuation segment: mid-queue start_game was running, follow-up task was pending.
            rt.remaining_segments = 0;
            rt.task_run_state
                .statuses
                .insert("t-sg".into(), "running".into());
            rt.task_run_state
                .statuses
                .insert("t-after".into(), "pending".into());
            // Suppose start_game failed post_task (Err or job.id == 0), while t-after posted.
            rt.task_run_state.mark_submission_failed(Some("t-sg"));
            rt.task_run_state.register(202, Some("t-after"));
        }

        handle_task_callback(
            &state,
            &events,
            "inst",
            "Tasker.Task.Succeeded",
            r#"{"task_id":202}"#,
        );

        let snap = state.instances.lock().unwrap();
        let trs = &snap.get("inst").unwrap().task_run_state;
        assert_eq!(trs.statuses.get("t-sg").map(String::as_str), Some("failed"));
        assert_eq!(
            trs.statuses.get("t-after").map(String::as_str),
            Some("succeeded")
        );
        assert_eq!(trs.overall_status.as_deref(), Some("Failed"));
    }
}

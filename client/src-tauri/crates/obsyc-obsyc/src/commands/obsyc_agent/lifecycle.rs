#![forbid(unsafe_code)]

use super::super::run::SubmissionError;
use super::*;

pub(in super::super) struct Jobs {
    pub(in super::super) tree_counts:
        tokio::sync::watch::Receiver<Option<crate::tree_count::Snapshot>>,
    pub(in super::super) submitted: crate::SubmittedJobs,
    pub(in super::super) timeouts: tokio::sync::watch::Receiver<Option<crate::NoCatch>>,
    #[cfg(windows)]
    pub(in super::super) regular: bool,
    #[cfg(windows)]
    pub(in super::super) power: Option<super::super::task_power::TaskPower>,
    pub(in super::super) segment: super::super::types::SegmentTasks,
    pub(in super::super) tasker: BoundTasker,
    pub(in super::super) _resource: Resource,
    pub(in super::super) expected: usize,
}

// Called while holding the instance lock immediately before posting the segment.
fn check_before_post(stopped: bool, same_generation: bool) -> Result<(), SubmissionError> {
    if stopped {
        return Err(SubmissionError::CancelledBeforePost);
    }
    if !same_generation {
        return Err(SubmissionError::Failed("MXU_PRE_ACTION_CANCELLED".into()));
    }
    Ok(())
}

/// 启动任务的核心实现（Tauri invoke 和 HTTP handler 共享）
pub(in super::super) async fn start_tasks(
    events: Arc<EventBus>,
    obsyc_state: &Arc<ObsycState>,
    harvest: std::sync::Weak<crate::harvest_events::Run>,
    start: TaskStart,
) -> Result<Jobs, SubmissionError> {
    #[cfg(windows)]
    let mut regular = false;
    let TaskStart {
        instance_id,
        tasks,
        agent_configs,
        cwd,
        tcp_compat_mode,
        pi_envs,
        reset_state,
        controller_info,
        remaining_segments,
        extra_pending_selected_ids,
        all_task_names,
    } = start;
    info!("start_tasks called");

    info!("instance_id: {}", instance_id);
    info!("task count: {}", tasks.len());
    info!("agent_configs: {:?}", agent_configs);
    info!("cwd: {}, tcp_compat_mode: {}", cwd, tcp_compat_mode);

    // 声明在锁作用域之外，保证即使重建 tasker 期间提前 `?` 返回也在释放 instances 锁后析构。
    let mut stale_agents = Vec::new();
    let mut stale_tasker: Option<BoundTasker> = None;

    let (resource, controller, tasker, start_generation, stop) = {
        debug!("[start_tasks] Acquiring instances lock...");
        let mut instances = obsyc_state.instances.lock().map_err(|e| e.to_string())?;
        debug!("[start_tasks] Instances lock acquired");
        let instance = instances
            .get_mut(&instance_id)
            .ok_or("Instance not found")?;
        debug!("[start_tasks] Instance found: {}", instance_id);

        let res = instance
            .resource
            .as_ref()
            .ok_or("Resource not loaded")?
            .clone();
        debug!("[start_tasks] Resource acquired");

        let ctrl = instance
            .controller
            .as_ref()
            .ok_or("Controller not connected")?
            .clone();
        debug!("[start_tasks] Controller acquired");

        if obsyc_state.runs.is_closed() || instance.stop.requested() {
            return Err(SubmissionError::CancelledBeforePost);
        }
        instance.start_generation = instance.start_generation.wrapping_add(1);
        let start_generation = instance.start_generation;
        if reset_state {
            stale_agents = std::mem::take(&mut instance.agents);
        }

        // 创建或获取 tasker（若已有 tasker 但未初始化则移出锁外丢弃并重建）
        let needs_new_tasker = match instance.tasker.as_ref() {
            None => true,
            Some(t) => !t.inited(),
        };
        if needs_new_tasker {
            if instance.tasker.is_some() {
                warn!("[start_tasks] Existing tasker is not initialized, discarding and rebuilding...");
                stale_tasker = instance.tasker.take();
            }

            debug!("[start_tasks] Creating new tasker...");
            let t = Tasker::new().map_err(|e| e.to_string())?;
            debug!("[start_tasks] Tasker created");

            // 添加回调 Sink，用于接收任务状态通知并更新后端 TaskRunState
            debug!("[start_tasks] Adding tasker sink...");
            let events_for_sink = Arc::clone(&events);
            let obsyc_state_for_sink = Arc::clone(obsyc_state);
            let inst_id_for_sink = instance_id.clone();
            t.add_sink(move |msg, detail| {
                // 先更新后端 TaskRunState（单一真相来源）
                handle_task_callback(
                    &obsyc_state_for_sink,
                    &events_for_sink,
                    &inst_id_for_sink,
                    msg,
                    detail,
                );
                // 再转发原始回调到前端
                emit_instance_callback(&events_for_sink, &inst_id_for_sink, msg, detail);
            })
            .map_err(|e| e.to_string())?;
            debug!("[start_tasks] Tasker sink added");

            // 添加 Context Sink，用于接收 Node 级别的通知（包含 focus 消息）
            debug!("[start_tasks] Adding tasker context sink...");
            let events_for_ctx_sink = Arc::clone(&events);
            let inst_id_for_ctx_sink = instance_id.clone();
            t.add_context_sink(move |msg, detail| {
                // 遥测：把失败节点挂到任务 Span 下，形成失败链路
                obsyc_telemetry::on_node_event(&inst_id_for_ctx_sink, msg, detail);
                emit_instance_callback(&events_for_ctx_sink, &inst_id_for_ctx_sink, msg, detail);
            })
            .map_err(|e| e.to_string())?;
            debug!("[start_tasks] Tasker context sink added");

            debug!("[start_tasks] Binding resource and controller...");
            ctrl.bind_tasker(&t, &res)?;
            debug!("[start_tasks] Resource and controller bound");

            instance.tasker = Some(BoundTasker::new(t, ctrl.clone()));
            debug!("[start_tasks] Tasker created and stored");
        } else {
            debug!("[start_tasks] Using existing initialized tasker");
        }

        let t = instance
            .tasker
            .as_ref()
            .ok_or("Tasker not created")?
            .clone();
        (res, ctrl, t, start_generation, instance.stop.clone())
    };
    debug!("[start_tasks] Resource, controller and tasker acquired, proceeding...");

    if !stale_agents.is_empty() || stale_tasker.is_some() {
        let _ = tokio::task::spawn_blocking(move || {
            for agent in &mut stale_agents {
                agent.shrink_timeout_if_dead();
            }
            drop(stale_agents);
            drop(stale_tasker);
        })
        .await;
    }

    // 检查 Tasker 初始化状态
    if !tasker.inited() {
        error!("[start_tasks] Tasker not properly initialized");
        return Err("Tasker not properly initialized".into());
    }

    // Keep the new agents local until all handshakes have succeeded. On any early
    // return the instance lock is released before the clients and processes drop.
    let configs = agent_configs.unwrap_or_default();
    let (tree_tx, tree_counts) = tokio::sync::watch::channel(None);
    let (timeout_tx, timeouts) = tokio::sync::watch::channel(None);
    let mut agents = Vec::with_capacity(configs.len());
    let pi_envs = Arc::new(pi_envs.unwrap_or_default());
    for (agent_index, agent) in configs.into_iter().enumerate() {
        if stop.requested() || obsyc_state.runs.is_closed() {
            return Err(SubmissionError::CancelledBeforePost);
        }
        let started = start_single_agent(AgentLaunch {
            harvest: harvest.clone(),
            tree_counts: tree_tx.clone(),
            timeouts: timeout_tx.clone(),
            events: Arc::clone(&events),
            agent,
            agent_index,
            stop: stop.clone(),
            instance_id: instance_id.clone(),
            cwd: cwd.clone(),
            tcp_compat_mode,
            resource: resource.clone(),
            controller: controller.clone(),
            tasker: tasker.clone(),
            pi_envs: Arc::clone(&pi_envs),
        })
        .await
        .map_err(|error| {
            if stop.requested() && error == "MXU_PRE_ACTION_CANCELLED" {
                SubmissionError::CancelledBeforePost
            } else {
                SubmissionError::Failed(format!("Agent start failed: {error}"))
            }
        })?;
        agents.push(started);
    }

    let names = reset_state.then(|| {
        all_task_names.unwrap_or_else(|| {
            tasks
                .iter()
                .map(|task| task.task_name.clone().unwrap_or_else(|| task.entry.clone()))
                .collect::<Vec<_>>()
        })
    });
    debug!("[start_tasks] Submitting {} tasks...", tasks.len());
    let segment;
    let mut submitted = crate::SubmittedJobs::default();
    {
        // 初始化/追加后端 TaskRunState（单一真相来源）并缓存 task_ids
        debug!(
            "[start_tasks] Updating TaskRunState (reset_state={})...",
            reset_state
        );
        let mut instances = obsyc_state.instances.lock().map_err(|e| e.to_string())?;
        let instance = instances
            .get_mut(&instance_id)
            .ok_or("Instance not found")?;
        check_before_post(
            stop.requested() || obsyc_state.runs.is_closed(),
            instance.start_generation == start_generation,
        )?;
        instance.agents.append(&mut agents);
        instance.remaining_segments = remaining_segments;
        instance.segment_tasks = Default::default();
        instance.privileged_task_ids.clear();
        instance.runtime_privileged_nodes.clear();
        // A stop cannot slip between validating the generation and starting telemetry.
        if let Some(names) = names {
            obsyc_telemetry::on_run_start(&instance_id, &names, controller_info.as_ref());
        }
        // 持锁提交，确保任务开始回调不会早于遥测元数据登记，且遵循 instances -> RUNS 锁顺序
        let mut telemetry_posting = obsyc_telemetry::begin_posting(&instance_id);
        if reset_state {
            // 首批：重置任务运行状态
            let state = &mut instance.task_run_state;
            state.statuses.clear();
            state.mappings.clear();
            state.pending_task_ids.clear();
            state.current_task_index = 0;
            for key in &extra_pending_selected_ids {
                state.statuses.insert(key.clone(), "pending".into());
            }
        }
        for (idx, task) in tasks.iter().enumerate() {
            debug!("[start_tasks] Preparing task {}: entry={}", idx, task.entry);

            info!(
                "[start_tasks] Calling post_task: entry={}, override_len={}",
                task.entry,
                task.pipeline_override.len()
            );
            let pipeline_override = crate::session::with_session(&resource, &task.entry, &task.pipeline_override);
            match tasker.post_task(&task.entry, &pipeline_override) {
                Ok(job) if job.id == 0 => {
                    warn!("Invalid task ID for {}", task.entry);
                    instance
                        .task_run_state
                        .mark_submission_failed(task.selected_task_id.as_deref());
                    if let Some(posting) = telemetry_posting.as_mut() {
                        posting.mark_failed();
                    }
                }
                Ok(job) => {
                    info!("[start_tasks] post_task returned task_id: {}", job.id);
                    #[cfg(windows)]
                    {
                        regular |= task.entry != "Obsyc_Exploration";
                    }
                    submitted.accepted(job.id, idx + 1, &task.entry, task.task_name.as_deref());
                    instance.record_submitted_task(job.id, &task.entry, &pipeline_override);
                    instance
                        .task_run_state
                        .register(job.id, task.selected_task_id.as_deref());
                    if let Some(posting) = telemetry_posting.as_mut() {
                        posting.register(
                            job.id,
                            obsyc_telemetry::TaskMeta {
                                // 缺少 interface 任务名时退回 entry，保证 Span 有可读的名字
                                name: task.task_name.clone().unwrap_or_else(|| task.entry.clone()),
                                options: task.options.clone().unwrap_or_default(),
                            },
                        );
                    }
                    debug!(
                        "[start_tasks] Task {} submitted successfully, task_id: {}",
                        idx, job.id
                    );
                }
                Err(_e) => {
                    warn!("[start_tasks] Failed to post task: {}", task.entry);
                    instance
                        .task_run_state
                        .mark_submission_failed(task.selected_task_id.as_deref());
                    if let Some(posting) = telemetry_posting.as_mut() {
                        posting.mark_failed();
                    }
                }
            }
        }
        if instance.segment_tasks.ids.is_empty() {
            drop(telemetry_posting);
            instance.remaining_segments = 0;
            if reset_state {
                instance.task_run_state.overall_status = Some("Failed".into());
                obsyc_telemetry::on_run_start_failed(&instance_id);
            }
            // Native posts failed. A stop observed during cleanup must not
            // retroactively classify this as cancellation before posting.
            return Err(SubmissionError::Failed("没有任务成功提交".into()));
        }
        segment = instance.segment_tasks.clone();
        debug!(
            "[start_tasks] All tasks submitted, total: {} task_ids",
            segment.ids.len()
        );
        drop(telemetry_posting);
    }

    // 通知所有客户端：任务已启动，需刷新运行时状态
    super::super::utils::emit_state_changed(&events, &instance_id, "task-started");

    info!(
        "[start_tasks] start_tasks completed successfully, returning {} task_ids",
        segment.ids.len()
    );

    Ok(Jobs {
        tree_counts,
        submitted,
        timeouts,
        #[cfg(windows)]
        regular,
        #[cfg(windows)]
        power: None,
        segment,
        tasker,
        _resource: resource,
        expected: tasks.len(),
    })
}

/// 停止所有 Agent 的核心实现（Tauri invoke 和 HTTP handler 共享）
pub fn stop_agent(obsyc_state: &Arc<ObsycState>, instance_id: &str) -> Result<(), String> {
    info!("stop_agent called for instance: {}", instance_id);

    let agents = {
        let mut instances = obsyc_state.instances.lock().map_err(|e| e.to_string())?;
        let instance = instances.get_mut(instance_id).ok_or("Instance not found")?;
        instance.start_generation = instance.start_generation.wrapping_add(1);
        std::mem::take(&mut instance.agents)
    };
    crate::agent::disconnect_agents(&obsyc_state.runs, agents);
    Ok(())
}

/// 仅终止实例当前关联的 Agent 子进程，而不提前断开或销毁 SDK Client。
/// 用于强制停止超时场景：先关闭 IPC 对端让 `ObsycTasker` 尽快退出运行态，
/// 待 `group.running()` 返回 false 后再由 `stop_agent` 安全断开并销毁 Client。
pub fn terminate_agent_processes(
    obsyc_state: &Arc<ObsycState>,
    instance_id: &str,
) -> Result<(), String> {
    info!(
        "terminate_agent_processes called for instance: {}",
        instance_id
    );
    let mut instances = obsyc_state.instances.lock().map_err(|e| e.to_string())?;
    let instance = instances.get_mut(instance_id).ok_or("Instance not found")?;
    for agent in &mut instance.agents {
        agent.kill_process();
    }
    Ok(())
}

#[cfg(test)]
mod submission_tests {
    use super::*;

    #[test]
    fn stop_at_the_locked_pre_post_check_prevents_any_native_submission() {
        // User stop also bumps the generation, so it must take precedence.
        for same_generation in [true, false] {
            assert!(matches!(
                check_before_post(true, same_generation),
                Err(SubmissionError::CancelledBeforePost)
            ));
        }
        assert!(matches!(check_before_post(false, false), Err(SubmissionError::Failed(_))));
        assert!(check_before_post(false, true).is_ok());
    }
}

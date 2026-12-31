//! Headless execution of saved instances without a browser or a WebView.
use super::{
    delivery::{external_notifications, Summary},
    history::{Outcome, Run, RunEvidence, Trigger},
    prepare::Saved,
    schedule, ContinuationPlan, RunPlan,
};
use obsyc_config::{AppConfigState, FishingScene, ProgressKind, Snapshot};
use obsyc_obsyc::{self as obsyc, EventBus, ObsycState};
use std::{collections::VecDeque, sync::Arc, time::Duration};

/// Borrow host-owned services for the lifetime of a scheduled run.
struct Runner {
    config: Arc<AppConfigState>,
    obsyc: Arc<ObsycState>,
    events: Arc<EventBus>,
}

fn start_error(id: &str, stop: &obsyc::StopSignal, error: String) -> Outcome {
    use obsyc::StopReason::*;
    match stop.reason() {
        Some(User | Exit | PreparationCancelled | ExplorationRestart) => return Outcome::Stopped,
        Some(Expired) => log::warn!("Preparation expired for {id}"),
        Some(PreparationFailed) => log::warn!("Client preparation failed for {id}"),
        None => log::error!("Failed to start {id}: {error}"),
    }
    Outcome::Rejected
}

type ProgressGuard = Box<dyn Fn(&Snapshot) -> bool + Send + Sync>;

/// Timer identity and dispatch eligibility must observe the same task options.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ProgressInterval {
    kind: ProgressKind,
    period: Duration,
    revision: u64,
}

impl ProgressInterval {
    pub(super) fn capture(snapshot: &Snapshot, instance: &str, key: &str) -> Option<Self> {
        let data = &snapshot.value;
        if instance.is_empty()
            || key.is_empty()
            || data["settings"]["externalNotification"]["delivery"]["enable"] != true
        {
            return None;
        }
        let task = obsyc_config::notification_task(data, instance, key)?;
        let (kind, period) = obsyc_config::progress_interval(task)?;
        Some(Self {
            kind,
            period,
            revision: snapshot.progress_interval_revision(instance, key),
        })
    }

    pub(super) fn guard(
        self,
        instance: &str,
        key: &str,
        current: impl Fn() -> bool + Send + Sync + 'static,
    ) -> ProgressGuard {
        let instance = instance.to_owned();
        let key = key.to_owned();
        Box::new(move |latest| Self::capture(latest, &instance, &key) == Some(self) && current())
    }
}

struct ProgressTimer {
    task: Box<str>,
    native_id: Option<i64>,
    interval: ProgressInterval,
    since: tokio::time::Instant,
    started: i64,
    next: tokio::time::Instant,
}

impl ProgressTimer {
    fn elapsed_minutes(&self) -> u64 {
        self.since.elapsed().as_secs() / 60
    }

    fn tick(
        timer: &mut Option<Self>,
        task: &str,
        native_id: Option<i64>,
        interval: ProgressInterval,
    ) -> Option<i64> {
        let now = tokio::time::Instant::now();
        if let Some(active) = timer {
            if active.task.as_ref() == task
                && active.native_id == native_id
                && active.interval == interval
            {
                if now < active.next {
                    return None;
                }
                active.next = now + interval.period;
                return Some(active.started);
            }
        }
        *timer = Some(Self {
            task: task.into(),
            native_id,
            interval,
            since: now,
            started: chrono::Utc::now().timestamp_millis(),
            next: now + interval.period,
        });
        None
    }
}

impl Runner {
    /// Resolve the running selected task only when the user has enabled progress reports.
    fn progress_due(
        &self,
        id: &str,
        run: &Run,
        timer: &mut Option<ProgressTimer>,
        group: &obsyc::TaskGroup,
    ) -> Option<(Summary, ProgressGuard)> {
        let previous = timer.take();
        let snapshot = self.config.snapshot();
        if snapshot.value["settings"]["externalNotification"]["delivery"]["enable"] != true {
            return None;
        }
        let state = obsyc::get_instance_state(&self.obsyc, id).ok()?;
        if state.active_run.as_ref()?.id != run.id() {
            return None;
        }
        let (key, native_id) = state.task_run_state.progress_task()?;
        let interval = ProgressInterval::capture(&snapshot, id, key)?;
        if group.running_task_id(key) != native_id {
            return None;
        }
        match interval.kind {
            ProgressKind::Tree => {
                // The submission freezes the entry. Recheck native details only at dispatch.
                let (_, submitted) = group.submitted().lookup(native_id?)?;
                if submitted? != obsyc::BuiltinTask::named("tree_chopping")? {
                    return None;
                }
            }
            ProgressKind::Fishing(FishingScene::SixPond) => {
                // Gate the timer as well as dispatch. A rejected change to route_only
                // must not accrue time or produce the no-statistics fallback.
                let current = group.progress_guard(key, Some(native_id?), FishingScene::SixPond.entry());
                if !current() {
                    return None;
                }
            }
            ProgressKind::Fishing(FishingScene::Bazaar) if native_id.is_none() => return None,
            _ => {}
        }
        *timer = previous;
        let start = ProgressTimer::tick(timer, key, native_id, interval)?;
        match interval.kind {
            ProgressKind::Fishing(mode) => Some((
                Summary::progress(mode, start, run, native_id),
                interval.guard(id, key, group.progress_guard(key, native_id, mode.entry())),
            )),
            ProgressKind::Tree => {
                let minutes = timer.as_ref()?.elapsed_minutes();
                let current = group.tree_progress_guard(key, native_id?);
                Some((
                    Summary::tree_progress(run, minutes, group.tree_count(native_id?)),
                    interval.guard(id, key, current),
                ))
            }
        }
    }

    async fn launch(
        &self,
        id: &str,
        permit: obsyc::Reservation,
    ) -> Result<(obsyc::TaskGroup, Option<ContinuationPlan>), String> {
        let snapshot = self.config.snapshot();
        let saved = Saved::resolve(&self.config, &snapshot, id)?;
        let (plan, first_launch) = saved.scheduled_start(&self.obsyc)?;
        let run_id = permit.id();
        permit.check()?;
        saved
            .connect(&self.obsyc, &self.events, run_id, first_launch.as_ref())
            .await?;
        permit.check()?;
        let paths = saved.resource_paths()?;
        if !obsyc::matches_resource(&self.obsyc, id, &paths)? {
            obsyc::destroy_resource(&self.obsyc, id, Some(run_id))?;
            let events = Arc::clone(&self.events);
            let callback = Arc::new(move |message: &str, details: &str| {
                obsyc::emit_callback_event(&events, message, details)
            });
            let jobs = obsyc::load_resource(
                &self.obsyc,
                id,
                &paths,
                Some(run_id),
                callback,
                Some(&self.events),
            )?;
            if jobs.len() != paths.len() {
                obsyc::destroy_resource(&self.obsyc, id, Some(run_id))?;
                return Err("资源提交不完整".into());
            }
        }
        tokio::time::timeout(Duration::from_secs(60), async {
            loop {
                permit.check()?;
                let state = obsyc::get_instance_state(&self.obsyc, id)?;
                if state.connected
                    && state.resource_loaded
                    && obsyc::matches_resource(&self.obsyc, id, &paths)?
                {
                    return Ok::<(), String>(());
                }
                tokio::time::sleep(Duration::from_millis(150)).await;
            }
        })
        .await
        .map_err(|_| "控制器或资源初始化超时")??;
        saved.check_current()?;
        if obsyc::is_running(&self.obsyc, id)? {
            return Err("实例正在运行".into());
        }
        obsyc_core::integrity::trigger_fast_recheck_async(
            self.events.clone(),
            obsyc::is_update_installing(&self.obsyc),
        );
        let group = obsyc::TaskGroup::submit(permit, self.events.clone(), plan.first).await?;
        Ok((group, plan.continuation))
    }

    /// Admit triggers in clock order, before spawning work that may run out of order.
    fn dispatch(
        self: &Arc<Self>,
        id: Box<str>,
        trigger: Trigger,
        policy: Option<Box<str>>,
        deadline: Option<chrono::NaiveDateTime>,
    ) -> tokio::task::JoinHandle<()> {
        use obsyc::AdmissionError;
        let runner = Arc::clone(self);
        let run = Run::new(&id, trigger);
        let admission = obsyc::Reservation::acquire(&self.obsyc, &id, run.active(policy), &self.events);
        self.obsyc.runs.spawn(async move {
            let fishing = obsyc_account::track_fishing_run(run.id());
            let cutoff = deadline
                .filter(|_| admission.is_ok())
                .map(|at| (at, run.id().to_owned()));
            let work = async {
                let result = match admission {
                    Ok(permit) => {
                        let stop = permit.signal().clone();
                        runner
                            .launch(&id, permit)
                            .await
                            .map_err(|e| start_error(&id, &stop, e))
                    }
                    Err(
                        reason @ (AdmissionError::Busy
                        | AdmissionError::Updating
                        | AdmissionError::Closing),
                    ) => {
                        log::info!("Skipping {trigger:?} for {id}: {reason}");
                        run.finish(Err(Outcome::Skipped))
                            .save(runner.config.data())
                            .await;
                        return;
                    }
                    Err(error) => {
                        log::error!("Failed to admit {id}: {error}");
                        Err(Outcome::Rejected)
                    }
                };
                runner.report(&id, run, result, fishing).await;
            };
            if let Some((at, run_id)) = cutoff {
                schedule::deadline::watch(&runner.obsyc, &id, &run_id, at, work).await;
            } else {
                work.await;
            }
        })
    }

    /// Observe one or more connected segments independently of the HTTP connection that submitted them.
    async fn report(
        &self,
        id: &str,
        run: Run,
        result: Result<(obsyc::TaskGroup, Option<ContinuationPlan>), Outcome>,
        fishing: obsyc_account::FishingRun,
    ) {
        let notify = external_notifications(id);
        let mut active_reservation: Option<obsyc::Reservation> = None;
        let evidence_result: Result<RunEvidence, Outcome> = match result {
            Err(outcome) => Err(outcome),
            Ok((mut group, continuation_plan)) => {
                let mut evidence = RunEvidence {
                    fishing_complete: true,
                    ..Default::default()
                };
                let (mut continuations, reconnect_and_template) = match continuation_plan {
                    Some(plan) => (
                        VecDeque::from(plan.continuations),
                        Some((plan.reconnect, plan.template)),
                    ),
                    None => (VecDeque::new(), None),
                };
                let mut timer = None;
                let mut sending = tokio::task::JoinSet::new();
                let mut timeouts = super::no_catch::Episodes::default();

                loop {
                    #[cfg(windows)]
                    group.hold_power(
                        self.config.snapshot().value["globalOptionValues"]["TaskKeepAwake"]
                            ["caseName"]
                            .as_str(),
                    );
                    log::info!("Started {id} segment with {} tasks", group.ids().len());
                    let mut stopping = None;
                    let mut retry = tokio::time::Instant::now();
                    let mut force_killed = false;
                    while group.running() {
                        if group.stopped() {
                            sending.abort_all();
                            #[cfg(windows)]
                            group.release_power();
                            let now = tokio::time::Instant::now();
                            let since = *stopping.get_or_insert(now);
                            if !force_killed && now.duration_since(since) >= Duration::from_secs(5) {
                                force_killed = true;
                                // Terminate child processes first without destroying BoundAgentClient
                                // while ObsycTasker is still running, avoiding native IPC use-after-free.
                                let obsyc = Arc::clone(&self.obsyc);
                                let instance_id = id.to_owned();
                                match tokio::task::spawn_blocking(move || {
                                    obsyc::terminate_agent_processes(&obsyc, &instance_id)
                                })
                                .await
                                {
                                    Ok(Ok(())) => {}
                                    Ok(Err(error)) => {
                                        log::warn!("Agent process termination for {id}: {error}");
                                    }
                                    Err(error) => {
                                        log::warn!(
                                            "Agent process termination task for {id}: {error}"
                                        );
                                    }
                                }
                            }
                            if now >= retry {
                                if let Err(error) = group.request_stop() {
                                    log::warn!("Stopping {id}: {error}");
                                }
                                retry = now + Duration::from_millis(800);
                            }
                            tokio::time::sleep(Duration::from_millis(100)).await;
                            continue;
                        }
                        if notify {
                            timeouts.poll(&mut group, &self.config, run.id(), id);
                            if let Some((summary, current)) =
                                self.progress_due(id, &run, &mut timer, &group)
                            {
                                while sending.try_join_next().is_some() {}
                                if sending.is_empty() {
                                    if let Some(plan) = summary.plan(&self.config) {
                                        let config = Arc::clone(&self.config);
                                        sending.spawn(async move {
                                            summary.send_if_current(&config, plan, current).await;
                                        });
                                    }
                                }
                            }
                        }
                        tokio::time::sleep(Duration::from_millis(200)).await;
                    }
                    // The group still owns the activity guard, so a successor cannot lose its agents.
                    // Disconnect/destroy BoundAgentClient only after `group.running()` is false, and
                    // run the blocking SDK teardown off Tokio worker threads.
                    let obsyc = Arc::clone(&self.obsyc);
                    let instance_id = id.to_owned();
                    match tokio::task::spawn_blocking(move || obsyc::stop_agent(&obsyc, &instance_id))
                        .await
                    {
                        Ok(Ok(())) => {}
                        Ok(Err(error)) => log::warn!("Agent cleanup for {id}: {error}"),
                        Err(error) => log::warn!("Agent cleanup task for {id}: {error}"),
                    }

                    let statuses = group.statuses();
                    let ids = group.ids().to_vec();
                    evidence
                        .submitted
                        .extend_shifted(evidence.expected, group.submitted());
                    evidence.expected += group.expected();
                    evidence.stopped |= group.stopped();
                    evidence.exit_requested |= group.exit_requested();
                    if group.expected() == ids.len() {
                        let entries = FishingScene::ALL.map(FishingScene::entry);
                        match group.ids_for_entries(&entries) {
                            Some(found) => evidence.fishing_tasks.extend(group.with_six_fishing(found)),
                            None => evidence.fishing_complete = false,
                        }
                    } else {
                        evidence.fishing_complete = false;
                    }
                    let start_game_ids = group
                        .ids_for_entries(&[super::options::START_GAME_ENTRY])
                        .unwrap_or_default();
                    let start_game_failed = ids.iter().zip(statuses.iter()).any(|(tid, status)| {
                        start_game_ids.contains(tid)
                            && !matches!(status, obsyc::TaskStatus::Succeeded)
                    });
                    let aborted_early = statuses
                        .iter()
                        .any(|status| matches!(status, obsyc::TaskStatus::Pending));
                    evidence.tasks.extend(ids.into_iter().zip(statuses));

                    let permit = group.into_reservation();
                    let Some(next_seg) = continuations.pop_front() else {
                        active_reservation = Some(permit);
                        break;
                    };
                    let remaining_tasks = next_seg.tasks.len()
                        + continuations.iter().map(|c| c.tasks.len()).sum::<usize>();
                    if evidence.stopped
                        || evidence.exit_requested
                        || start_game_failed
                        || aborted_early
                    {
                        evidence.skip_continuations(remaining_tasks);
                        if !evidence.stopped {
                            evidence.failed = true;
                        }
                        permit.finalize_incomplete(None, evidence.stopped, &self.events);
                        active_reservation = Some(permit);
                        break;
                    }

                    let Some((reconnect, template)) = reconnect_and_template.as_ref() else {
                        evidence.skip_continuations(remaining_tasks);
                        evidence.failed = true;
                        permit.finalize_incomplete(
                            next_seg.launch.selected_task_id.as_deref(),
                            false,
                            &self.events,
                        );
                        active_reservation = Some(permit);
                        break;
                    };

                    if let Err(err) = permit.begin_next_segment() {
                        let stopped = permit.signal().requested()
                            || self.obsyc.runs.is_closed()
                            || err == "MXU_PRE_ACTION_CANCELLED";
                        if stopped {
                            evidence.stopped = true;
                        } else {
                            log::error!("Mid-run segment reset failed for {id}: {err}");
                            evidence.failed = true;
                        }
                        evidence.skip_continuations(remaining_tasks);
                        permit.finalize_incomplete(
                            next_seg.launch.selected_task_id.as_deref().filter(|_| !stopped),
                            stopped,
                            &self.events,
                        );
                        active_reservation = Some(permit);
                        break;
                    }

                    if let Some(sel_id) = next_seg.launch.selected_task_id.as_deref() {
                        permit.set_task_status(sel_id, "running", &self.events);
                    }
                    obsyc::emit_state_changed(&self.events, id, "preparing");

                    if let Err(err) = reconnect
                        .reconnect_and_load(
                            &self.config,
                            &self.obsyc,
                            &self.events,
                            id,
                            &permit,
                            &next_seg.launch,
                        )
                        .await
                    {
                        let stopped = permit.signal().requested()
                            || self.obsyc.runs.is_closed()
                            || err == "MXU_PRE_ACTION_CANCELLED";
                        if stopped {
                            evidence.stopped = true;
                        } else {
                            log::error!("Mid-run start_game launch/reconnect failed for {id}: {err}");
                            evidence.failed = true;
                        }
                        evidence.skip_continuations(remaining_tasks);
                        permit.finalize_incomplete(
                            next_seg.launch.selected_task_id.as_deref().filter(|_| !stopped),
                            stopped,
                            &self.events,
                        );
                        active_reservation = Some(permit);
                        break;
                    }

                    let next_request = template.next_start(next_seg.tasks, continuations.len());
                    match obsyc::TaskGroup::submit_continuation(
                        permit,
                        self.events.clone(),
                        next_request,
                    )
                    .await
                    {
                        Ok(next_group) => {
                            group = next_group;
                        }
                        Err((permit, err)) => {
                            evidence.record_submission_error(
                                remaining_tasks,
                                &err,
                                permit.signal().requested() || self.obsyc.runs.is_closed(),
                            );
                            if let obsyc::SubmissionError::Failed(message) = err {
                                log::error!("Mid-run segment submit failed for {id}: {message}");
                            }
                            active_reservation = Some(permit);
                            break;
                        }
                    }
                }
                Ok(evidence)
            }
        };
        let record = run.finish(evidence_result.as_ref().map_err(|&outcome| outcome));
        let exit = evidence_result
            .as_ref()
            .is_ok_and(|evidence| evidence.exit_requested);
        if exit {
            // Close admission while we still own the run, before a successor can start.
            self.obsyc.runs.close();
        }
        let notification = if notify {
            let mut summary = Summary::final_run(
                &record,
                evidence_result.as_ref().ok().map(|e| &e.submitted),
            );
            if let Ok(evidence) = &evidence_result {
                summary.final_fishing_evidence(&record, evidence);
            }
            summary.plan(&self.config).map(|plan| (summary, plan))
        } else {
            None
        };
        drop(fishing);
        drop(active_reservation);
        let outcome = record.outcome;
        record.save(self.config.data()).await;
        log::info!("Finished {id}: {outcome:?}");
        obsyc::emit_state_changed(&self.events, id, "run-finished");
        if exit {
            self.events.emit(obsyc::CoreEvent::ExitAfterRun {
                instance_id: id.to_owned(),
            });
        } else if let Some((summary, plan)) = notification.filter(|_| !self.obsyc.runs.is_closed()) {
            summary.send(&self.config, plan).await;
        }
    }
}

/// Stop accepting work and drain native job observers before releasing framework state.
pub async fn shutdown(obsyc: &ObsycState) {
    obsyc.runs.close();
    if obsyc.runs.is_empty() {
        return;
    }
    if let Ok(states) = obsyc::get_all_states(obsyc) {
        for (id, state) in &states.instances {
            let Some(active) = &state.active_run else {
                continue;
            };
            if let Err(error) = obsyc::stop_task(obsyc, id, &active.id) {
                log::warn!("Stopping {id}: {error}");
            }
        }
    }
    if tokio::time::timeout(Duration::from_secs(8), obsyc.runs.wait())
        .await
        .is_err()
    {
        log::warn!("Timed out waiting for {} run workers", obsyc.runs.len());
    }
}

/// What a task found goes into the records when it has ended, whoever is watching. The host before this one may
/// have gone down before it came to that.
fn keep_scans(obsyc: &ObsycState, events: &Arc<EventBus>) {
    let events = Arc::clone(events);
    let tell = move |taken: obsyc_account::Taken| {
        if taken.saved {
            events.emit(obsyc::CoreEvent::AccountRecordChanged);
        }
        taken.lost
    };
    tell(obsyc_account::keep_reports_left_over());
    obsyc.on_task_ended(move |session, stopped| tell(obsyc_account::keep_scan_report(session?, stopped)));
}

/// Run a host-owned clock and execution queue. Only the host reads launch arguments.
pub async fn unattended(
    config: Arc<AppConfigState>,
    obsyc: Arc<ObsycState>,
    events: Arc<EventBus>,
    startup: Option<Box<str>>,
    on_startup_finished: impl Fn() + Send + 'static,
) {
    super::apply_capture_settings(&config);
    keep_scans(&obsyc, &events);
    #[cfg(windows)]
    {
        obsyc.watch_uid_mask(&config);
        // A change of the settings (from the desktop or the LAN WebUI) reaches the UID cover at
        // once, so it never polls the switch while off.
        let mut changes = events.subscribe();
        let cover = Arc::downgrade(&obsyc);
        tokio::spawn(async move {
            use tokio::sync::broadcast::error::RecvError;
            loop {
                match changes.recv().await {
                    Ok(obsyc::CoreEvent::ConfigChanged { .. }) | Err(RecvError::Lagged(_)) => {
                        let Some(cover) = cover.upgrade() else { break };
                        cover.wake_uid_mask();
                    }
                    Ok(_) => {}
                    Err(RecvError::Closed) => break,
                }
            }
        });
    }
    let runner = Runner {
        config: config.clone(),
        obsyc,
        events,
    };
    let fertilizer = super::fertilizer::run(config.clone(), runner.events.clone());
    let mut catches = runner.events.agent_events();
    let notifications = super::delivery::radiant(&config, &mut catches);
    let runner = Arc::new(runner);
    let startup = startup.map(|id| runner.dispatch(id, Trigger::Startup, None, None));
    // Admission is synchronous. Every claimed slot gets a tracked worker, even
    // when another run owns the controller and the outcome is Skipped.
    let clock = schedule::run(Arc::clone(&config), move |trigger| {
        let work = runner.dispatch(
            trigger.instance,
            Trigger::Schedule,
            Some(trigger.policy),
            trigger.deadline,
        );
        tokio::spawn(async move {
            if let Err(err) = work.await {
                log::error!("Scheduled execution failed: {err}");
            }
        });
    });
    let clock = async {
        tokio::select! {
            biased;
            () = clock => (),
            () = notifications => (),
            () = fertilizer => (),
        }
    };
    tokio::pin!(clock);
    if let Some(work) = startup {
        tokio::select! {
            () = &mut clock => return,
            result = work => {
                if let Err(err) = result {
                    log::error!("Startup execution failed: {err}");
                }
                on_startup_finished();
            }
        }
    }
    clock.await;
}

const PREPARATION_TIMEOUT: Duration = Duration::from_secs(1800);

/// Reserve the run before the desktop or browser starts discovery and preparation.
/// A dropped client cannot leave the host reserved indefinitely.
pub async fn begin_manual(
    config: &Arc<AppConfigState>,
    events: Arc<EventBus>,
    obsyc: &Arc<ObsycState>,
    id: String,
) -> Result<String, String> {
    begin_manual_until(config, events, obsyc, id, |_| {
        tokio::time::sleep(PREPARATION_TIMEOUT)
    })
    .await
}

/// Only preparation depends on a client. After handoff the host owns the run.
pub async fn begin_manual_until<F: std::future::Future<Output = ()> + Send + 'static>(
    config: &Arc<AppConfigState>,
    events: Arc<EventBus>,
    obsyc: &Arc<ObsycState>,
    id: String,
    expires: impl FnOnce(String) -> F + Send + 'static,
) -> Result<String, String> {
    begin_preparation(config, events, obsyc, id, Trigger::Manual, expires, || {}).await
}

/// The desktop supplies the overrides but the host retains startup history and exit semantics.
pub async fn begin_desktop_startup(
    config: &Arc<AppConfigState>,
    events: Arc<EventBus>,
    obsyc: &Arc<ObsycState>,
    id: String,
    finished: impl FnOnce() + Send + 'static,
) -> Result<String, String> {
    begin_preparation(
        config,
        events,
        obsyc,
        id,
        Trigger::Startup,
        |_| tokio::time::sleep(PREPARATION_TIMEOUT),
        finished,
    )
    .await
}

async fn begin_preparation<F: std::future::Future<Output = ()> + Send + 'static>(
    config: &Arc<AppConfigState>,
    events: Arc<EventBus>,
    obsyc: &Arc<ObsycState>,
    id: String,
    trigger: Trigger,
    expires: impl FnOnce(String) -> F + Send + 'static,
    finished: impl FnOnce() + Send + 'static,
) -> Result<String, String> {
    if id.trim().is_empty() {
        finished();
        return Err("缺少实例".into());
    }
    let runner = Runner {
        config: config.clone(),
        events,
        obsyc: obsyc.clone(),
    };
    let (ready, started) = tokio::sync::oneshot::channel();
    obsyc.runs.spawn(async move {
        let run = Run::new(&id, trigger);
        let active = run.active(None);
        let run_id = active.id.clone();
        let reservation = obsyc::Reservation::acquire(&runner.obsyc, &id, active, &runner.events)
            .map_err(|error| error.to_string())
            .and_then(|permit| Ok((permit.listen()?, permit)));
        let (mut rx, permit) = match reservation {
            Ok(pair) => pair,
            Err(error) => {
                let _ = ready.send(Err(error));
                finished();
                return;
            }
        };
        let stop = permit.signal().clone();
        let expire = || obsyc::request_stop(&runner.obsyc, &id, &run_id, obsyc::StopReason::Expired);
        let prepared = if ready.send(Ok(run_id.clone())).is_err() {
            let _ = expire();
            None
        } else {
            tokio::select! {
                biased;
                result = &mut rx => result.ok(),
                () = expires(run_id.clone()) => {
                    // A submission may have taken the sender since the last poll.
                    match expire() {
                        Ok(_) => rx.await.ok(),
                        Err(error) => {
                            log::error!("Cannot expire preparation for {id}: {error}");
                            None
                        }
                    }
                },
            }
        };
        let fishing = obsyc_account::track_fishing_run(run.id());
        let result = match prepared {
            Some(prepared) => {
                let continuation = prepared
                    .extra
                    .and_then(|extra| extra.downcast::<ContinuationPlan>().ok())
                    .map(|boxed| *boxed);
                obsyc_core::integrity::trigger_fast_recheck_async(
                    runner.events.clone(),
                    obsyc::is_update_installing(&runner.obsyc),
                );
                let result =
                    obsyc::TaskGroup::submit(permit, runner.events.clone(), prepared.request).await;
                let _ = prepared.reply.send(
                    result
                        .as_ref()
                        .map(|group| group.ids().to_vec())
                        .map_err(Clone::clone),
                );
                result
                    .map(|group| (group, continuation))
                    .map_err(|e| start_error(&id, &stop, e))
            }
            None => {
                drop(permit);
                Err(start_error(&id, &stop, "Preparation interrupted".into()))
            }
        };
        runner.report(&id, run, result, fishing).await;
        finished();
    });
    started.await.map_err(|_| "启动准备中断".to_string())?
}

/// The host owns completion even after logout.
pub async fn start_interactive(
    plan: RunPlan,
    config: &Arc<AppConfigState>,
    events: Arc<EventBus>,
    obsyc: &Arc<ObsycState>,
    run_id: Option<String>,
) -> Result<Vec<i64>, String> {
    let run = match run_id {
        Some(run) => run,
        None => begin_manual(config, events, obsyc, plan.first.instance_id.clone()).await?,
    };
    let (reply, accepted) = tokio::sync::oneshot::channel();
    let extra = plan
        .continuation
        .map(|cont| Box::new(cont) as Box<dyn std::any::Any + Send>);
    obsyc.submit_prepared(
        &run,
        obsyc::Prepared {
            request: plan.first,
            reply,
            extra,
        },
    )?;
    accepted.await.map_err(|_| "启动任务中断".to_string())?
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resident_assist_is_silent_regardless_of_outcome() {
        assert!(!external_notifications("obsyc-exploration"));
        assert!(external_notifications("daily"));
        assert!(external_notifications("obsyc-exploration-copy"));
    }

    use serde_json::json;
    #[test]
    fn manual_tree_progress_ignores_queue_selection_but_requires_unique_identity() {
        let task = json!({"id":"a","taskName":"tree_chopping","enabled":false,
            "enabledByController":{"pc":true},"optionValues":{"TreeChopping_IntervalNotify":{"value":true}}});
        let mut data = json!({"settings":{"externalNotification":{"delivery":{"enable":true}}},
            "instances":[{"id":"i","controllerName":"pc","tasks":[task]}]});
        let read = |data: &serde_json::Value| {
            let mut view = Snapshot::default();
            view.value = Arc::new(data.clone());
            ProgressInterval::capture(&view, "i", "a").map(|v| v.period)
        };
        assert_eq!(read(&data), Some(Duration::from_secs(1800)));
        data["instances"][0]["tasks"][0]["enabledByController"]["pc"] = json!(false);
        assert_eq!(read(&data), Some(Duration::from_secs(1800)));
        data["instances"][0]["controllerName"] = json!("other");
        assert_eq!(read(&data), Some(Duration::from_secs(1800)));
        data["instances"][0]["tasks"] = json!([task, task]);
        assert_eq!(read(&data), None);
        data["instances"][0]["tasks"] = json!([]);
        assert_eq!(read(&data), None);
    }

    #[test]
    fn every_tree_route_uses_the_task_interval() {
        let mut task = json!({"taskName":"tree_chopping","enabled":true,"optionValues":{}});
        assert_eq!(obsyc_config::progress_interval(&task), None);
        task["optionValues"]["TreeChopping_IntervalNotify"] = json!({"value":true});
        for route in ["line", "low_angle_backward", "blind", "orchard_select"] {
            task["optionValues"]["TreeChopping_Route"] = json!({"value": route});
            assert_eq!(obsyc_config::progress_interval(&task), Some((ProgressKind::Tree, Duration::from_secs(1800))));
        }
        for bad in [
            json!("0"),
            json!("10000"),
            json!("1.5"),
            json!("+1"),
            json!("0001"),
            json!(null),
            json!(1),
        ] {
            task["optionValues"]["TreeChopping_IntervalMinutes"] =
                json!({"values":{"minutes":bad}});
            assert_eq!(obsyc_config::progress_interval(&task), None);
        }
        task["optionValues"]["TreeChopping_IntervalMinutes"] = json!({"values":{"minutes":"9999"}});
        assert_eq!(obsyc_config::progress_interval(&task), Some((ProgressKind::Tree, Duration::from_secs(599940))));
        task["enabled"] = json!(false);
        assert_eq!(obsyc_config::progress_interval(&task), Some((ProgressKind::Tree, Duration::from_secs(599940))));
        task["optionValues"]["TreeChopping_IntervalNotify"]["value"] = json!(false);
        assert_eq!(obsyc_config::progress_interval(&task), None);
    }

    #[tokio::test(start_paused = true)]
    async fn tree_clock_tracks_continuous_time_and_resets_on_edits() {
        let mut timer = None;
        let mut tick = |key: &str, version, minutes: u64| {
            ProgressTimer::tick(
                &mut timer,
                key,
                Some(3),
                ProgressInterval {
                    kind: ProgressKind::Tree,
                    period: Duration::from_secs(minutes * 60),
                    revision: version,
                },
            )?;
            Some(timer.as_ref()?.elapsed_minutes())
        };
        assert!(tick("a", 1, 30).is_none());
        tokio::time::advance(Duration::from_secs(1799)).await;
        assert!(tick("a", 1, 30).is_none());
        tokio::time::advance(Duration::from_secs(1)).await;
        assert_eq!(tick("a", 1, 30), Some(30));
        tokio::time::advance(Duration::from_secs(300)).await;
        assert!(tick("a", 1, 30).is_none());
        assert!(tick("a", 2, 1).is_none());
        tokio::time::advance(Duration::from_secs(60)).await;
        assert_eq!(tick("a", 2, 1), Some(1));
        tokio::time::advance(Duration::from_secs(60)).await;
        assert!(tick("a", 4, 1).is_none());
        tokio::time::advance(Duration::from_secs(60)).await;
        assert!(tick("b", 4, 1).is_none());
        tokio::time::advance(Duration::from_secs(600)).await;
        assert_eq!(tick("b", 4, 1), Some(10));
        assert!(tick("b", 4, 1).is_none());
    }

    #[tokio::test(start_paused = true)]
    async fn inland_progress_uses_its_own_deadline_and_never_bursts_after_sleep() {
        let coastal = ProgressInterval {
            kind: ProgressKind::Fishing(FishingScene::Coast),
            period: Duration::from_secs(60),
            revision: 0,
        };
        let inland = ProgressInterval {
            kind: ProgressKind::Fishing(FishingScene::Pond),
            ..coastal
        };
        let mut timer = None;
        assert!(ProgressTimer::tick(&mut timer, "a", Some(1), coastal).is_none());
        tokio::time::advance(coastal.period).await;
        assert!(ProgressTimer::tick(&mut timer, "b", Some(2), inland).is_none());
        tokio::time::advance(inland.period).await;
        assert!(ProgressTimer::tick(&mut timer, "b", Some(3), inland).is_none());
        tokio::time::advance(inland.period).await;
        let due = ProgressTimer::tick(&mut timer, "b", Some(3), inland).unwrap();
        assert_eq!(timer.as_ref().unwrap().interval, inland);
        tokio::time::advance(inland.period * 10).await;
        assert_eq!(
            ProgressTimer::tick(&mut timer, "b", Some(3), inland),
            Some(due)
        );
        assert!(ProgressTimer::tick(&mut timer, "b", Some(3), inland).is_none());
    }

    #[tokio::test(start_paused = true)]
    async fn a_manual_stop_at_the_interval_boundary_invalidates_the_due_report() {
        let state = Arc::new(obsyc::ObsycState::default());
        let events = obsyc::EventBus::new(8);
        let run = Run::new("test", Trigger::Manual);
        let permit = obsyc::Reservation::acquire(&state, "test", run.active(None), &events).unwrap();
        let stop = permit.signal().clone();
        let mut snapshot = Snapshot::default();
        snapshot.value = Arc::new(json!({
            "settings":{"externalNotification":{"delivery":{"enable":true}}},
            "instances":[{"id":"test","tasks":[{
                "id":"fish","taskName":"fishing_inland_lake",
                "optionValues":{"InlandLakeFishing_IntervalNotify":{"value":true}}
            }]}]
        }));
        let interval = ProgressInterval::capture(&snapshot, "test", "fish").unwrap();
        let current = interval.guard("test", "fish", move || !stop.requested());
        let mut timer = None;
        assert!(ProgressTimer::tick(&mut timer, "fish", Some(7), interval).is_none());
        tokio::time::advance(interval.period).await;
        assert!(ProgressTimer::tick(&mut timer, "fish", Some(7), interval).is_some());
        assert!(current(&snapshot));
        obsyc::stop_task(&state, "test", run.id()).unwrap();
        assert!(!current(&snapshot));
    }

    #[tokio::test(start_paused = true)]
    async fn fishing_restarts_after_edits_even_if_the_period_was_restored_between_polls() {
        for mode in FishingScene::ALL {
            let mut timer = None;
            let mut tick = |revision, seconds| {
                let interval = ProgressInterval {
                    kind: ProgressKind::Fishing(mode),
                    period: Duration::from_secs(seconds),
                    revision,
                };
                ProgressTimer::tick(&mut timer, "a", Some(7), interval)
            };
            assert!(tick(0, 60).is_none());
            tokio::time::advance(Duration::from_secs(60)).await;
            assert!(tick(2, 60).is_none());
            tokio::time::advance(Duration::from_secs(59)).await;
            assert!(tick(2, 60).is_none());
            tokio::time::advance(Duration::from_secs(1)).await;
            assert!(tick(2, 60).is_some());
            assert!(tick(3, 120).is_none());
            tokio::time::advance(Duration::from_secs(119)).await;
            assert!(tick(3, 120).is_none());
            tokio::time::advance(Duration::from_secs(1)).await;
            assert!(tick(3, 120).is_some());
        }
    }

    #[tokio::test(start_paused = true)]
    async fn bazaar_progress_runs_once_before_minute_35_and_restarts_with_the_native_task() {
        let interval = ProgressInterval {
            kind: ProgressKind::Fishing(FishingScene::Bazaar),
            period: Duration::from_secs(30 * 60),
            revision: 0,
        };
        let mut timer = None;
        let mut tick = |id| ProgressTimer::tick(&mut timer, "bazaar", Some(id), interval);
        assert!(tick(7).is_none());
        tokio::time::advance(Duration::from_secs(29 * 60)).await;
        assert!(tick(7).is_none());
        tokio::time::advance(Duration::from_secs(60)).await;
        assert!(tick(7).is_some());
        tokio::time::advance(Duration::from_secs(5 * 60)).await;
        assert!(tick(7).is_none());
        assert!(tick(8).is_none());
        tokio::time::advance(interval.period).await;
        assert!(tick(8).is_some());
    }

    #[tokio::test]
    async fn desktop_startup_holds_one_reservation_and_finishes_after_history() {
        let dir = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
        let config = Arc::new(AppConfigState::open(&dir, &dir));
        let state = Arc::new(ObsycState::default());
        let events = Arc::new(EventBus::new(8));
        let (send, mut done) = tokio::sync::oneshot::channel();
        let history = dir.clone();
        let run = begin_desktop_startup(&config, events.clone(), &state, "i".into(), move || {
            let _ = send.send(crate::history::records(&history).unwrap());
        })
        .await
        .unwrap();
        // The competing launch must finish even though it never acquired a reservation.
        let (rejected, rejected_done) = tokio::sync::oneshot::channel();
        assert!(
            begin_desktop_startup(&config, events.clone(), &state, "i".into(), move || {
                let _ = rejected.send(());
            })
            .await
            .is_err()
        );
        tokio::time::timeout(Duration::from_secs(5), rejected_done)
            .await
            .unwrap()
            .unwrap();
        assert!(begin_manual(&config, events, &state, "i".into())
            .await
            .is_err());
        assert!(matches!(
            done.try_recv(),
            Err(tokio::sync::oneshot::error::TryRecvError::Empty)
        ));
        obsyc::request_stop(&state, "i", &run, obsyc::StopReason::PreparationCancelled).unwrap();
        let records = tokio::time::timeout(Duration::from_secs(5), done)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].run.id(), run);
        assert!(matches!(records[0].run.trigger, Trigger::Startup));
        assert_eq!(records[0].outcome, Outcome::Stopped);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn preparation_history_distinguishes_cancellation_from_failure() {
        use obsyc::StopReason::*;
        for (reason, expected) in [
            (User, Outcome::Stopped),
            (PreparationCancelled, Outcome::Stopped),
            (PreparationFailed, Outcome::Rejected),
            (Expired, Outcome::Rejected),
        ] {
            let dir =
                std::env::temp_dir().join(format!("obsyc-manual-{}", uuid::Uuid::new_v4()));
            let config = Arc::new(AppConfigState::open(&dir, &dir));
            let state = Arc::new(ObsycState::default());
            let events = Arc::new(EventBus::new(8));
            let run =
                begin_manual_until(&config, events, &state, "i".into(), move |_| async move {
                    if reason != Expired {
                        std::future::pending::<()>().await;
                    }
                })
                .await
                .unwrap();
            if reason != Expired {
                assert_eq!(
                    obsyc::request_stop(&state, "i", &run, reason).unwrap(),
                    obsyc::StopOutcome::Requested
                );
            }
            state.runs.close();
            tokio::time::timeout(Duration::from_secs(5), state.runs.wait())
                .await
                .unwrap();
            let records = crate::history::records(&dir).unwrap();
            assert_eq!(records.len(), 1);
            assert_eq!(records[0].outcome, expected);
            std::fs::remove_dir_all(dir).unwrap();
        }
    }

    #[tokio::test]
    async fn switching_to_reminder_during_preparation_stays_silent() {
        use obsyc::StopReason::{ExplorationRestart, User};
        let dir = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
        let config = Arc::new(AppConfigState::open(&dir, &dir));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let router = axum::Router::new().route("/", axum::routing::post(|| async { "ok" }));
        let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
        config
            .commit(
                0,
                json!({
                    "version":"1.0", "instances":[],
                    "settings":{"externalNotification":{
                        "delivery":{"enable":true, "sendWhenStopped":true},
                        "configs":[{"id":"local","type":"customWebhook","url":url,"body":"{}"}],
                    }}
                }),
            )
            .unwrap();
        crate::automatic_targets::approve_local_receivers(&config);
        let state = Arc::new(ObsycState::default());
        let id = "obsyc-exploration";
        for reason in [ExplorationRestart, User] {
            let events = Arc::new(EventBus::new(8));
            let run = begin_manual(&config, events, &state, id.into())
                .await
                .unwrap();
            assert_eq!(
                obsyc::request_stop(&state, id, &run, reason).unwrap(),
                obsyc::StopOutcome::Requested
            );
            tokio::time::timeout(Duration::from_secs(5), async {
                while !state.runs.is_empty() {
                    tokio::task::yield_now().await;
                }
            })
            .await
            .unwrap();
            let history =
                serde_json::to_value(crate::notification_delivery_history(&config)).unwrap();
            assert_eq!(history["automatic"].as_array().unwrap().len(), 0);
        }
        server.abort();
        drop(config);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn every_claim_in_a_large_minute_reaches_admission() {
        let dir = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
        let config = Arc::new(AppConfigState::open(&dir, &dir));
        // This is an admission test. Every local minute must be eligible.
        let times: Vec<_> = (0..1440)
            .map(|minute| format!("{:02}:{:02}", minute / 60, minute % 60))
            .collect();
        let policy = json!({"enabled":true,"name":"batch",
            "weekdays":[0,1,2,3,4,5,6],"times":times});
        let instances: Vec<_> = (0..65)
            .map(|id| json!({"id":id.to_string(),"schedulePolicies":[policy]}))
            .collect();
        config
            .commit(
                0,
                json!({"version":"1.0","settings":{},"instances":instances}),
            )
            .unwrap();
        let obsyc = Arc::new(ObsycState::default());
        let events = Arc::new(EventBus::new(8));
        let active = Run::new("manual", Trigger::Manual).active(None);
        let permit = obsyc::Reservation::acquire(&obsyc, "manual", active, &events).unwrap();
        let clock = unattended(config, Arc::clone(&obsyc), events, None, || {});
        tokio::pin!(clock);
        // Poll the first minute once, without racing the next wall-clock tick.
        tokio::select! {
            biased;
            () = &mut clock => panic!("clock stopped"),
            () = std::future::ready(()) => {}
        }
        obsyc.runs.close();
        obsyc.runs.wait().await;
        drop(permit);
        let records = crate::history::records(&dir).unwrap();
        assert_eq!(records.len(), 65);
        assert!(records.iter().all(|r| r.outcome == Outcome::Skipped));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn overdue_schedule_stops_during_preparation_and_skips_a_busy_successor() {
        let dir = tempfile::tempdir().unwrap();
        let runner = Arc::new(Runner {
            obsyc: Arc::default(),
            events: Arc::new(EventBus::new(8)),
            config: Arc::new(AppConfigState::open(dir.path(), dir.path())),
        });
        let past = chrono::Local::now().naive_local() - chrono::TimeDelta::minutes(1);
        let dispatch = || {
            runner.dispatch(
                "a".into(),
                Trigger::Schedule,
                Some("night".into()),
                Some(past),
            )
        };
        dispatch().await.unwrap();
        assert_eq!(
            crate::history::records(dir.path()).unwrap()[0].outcome,
            Outcome::Stopped
        );

        let manual = Run::new("a", Trigger::Manual).active(None);
        let permit = obsyc::Reservation::acquire(&runner.obsyc, "a", manual, &runner.events).unwrap();
        dispatch().await.unwrap();
        assert!(!permit.signal().requested());
        assert_eq!(
            crate::history::records(dir.path()).unwrap()[0].outcome,
            Outcome::Skipped
        );
    }

    #[tokio::test]
    async fn scheduled_work_skips_manual_runs_and_updates_but_reports_plan_errors() {
        let dir = std::env::temp_dir().join(format!("obsyc-admission-{}", uuid::Uuid::new_v4()));
        let runner = Arc::new(Runner {
            obsyc: Arc::default(),
            events: Arc::new(EventBus::new(8)),
            config: Arc::new(AppConfigState::open(&dir, &dir)),
        });
        runner.config.commit(runner.config.snapshot().revision, serde_json::json!({
            "version":"1.0", "instances":[], "settings":{"externalNotification":{
                "delivery":{"enable":true,"sendWhenError":true},
                "configs":[42,"bad",[],null]
            }}
        })).unwrap();
        let active = Run::new("manual", Trigger::Manual).active(None);
        let permit =
            obsyc::Reservation::acquire(&runner.obsyc, "manual", active, &runner.events).unwrap();
        for id in ["manual", "other"] {
            runner
                .dispatch(id.into(), Trigger::Schedule, None, None)
                .await
                .unwrap();
        }
        drop(permit);
        assert!(obsyc::try_begin_update_install(&runner.obsyc).unwrap());
        runner
            .dispatch("other".into(), Trigger::Startup, None, None)
            .await
            .unwrap();
        obsyc::end_update_install(&runner.obsyc).unwrap();
        runner
            .dispatch("missing".into(), Trigger::Schedule, None, None)
            .await
            .unwrap();
        let outcomes: Vec<_> = crate::history::records(&dir)
            .unwrap()
            .into_iter()
            .map(|r| r.outcome)
            .collect();
        assert_eq!(
            outcomes,
            [
                Outcome::Rejected,
                Outcome::Skipped,
                Outcome::Skipped,
                Outcome::Skipped
            ]
        );
        assert!(obsyc::try_begin_update_install(&runner.obsyc).unwrap());
        std::fs::remove_dir_all(dir).unwrap();
    }
}

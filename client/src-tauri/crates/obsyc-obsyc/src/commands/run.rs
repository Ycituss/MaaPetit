//! Exclusive admission, one-shot preparation and native result collection.
use super::obsyc_agent::Jobs;
use super::types::{InstanceRuntime, ObsycState, Prepared, SegmentTasks, TaskRunState, TaskStatus};
use std::sync::Arc;

#[derive(Debug)]
pub enum AdmissionError {
    Busy,
    Updating,
    Closing,
    Unavailable,
}

impl std::fmt::Display for AdmissionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Busy => "已有任务正在启动或运行，请先停止当前任务组",
            Self::Updating => "正在安装更新并准备重启，请稍候片刻再启动任务。",
            Self::Closing => "宿主正在退出",
            Self::Unavailable => "运行状态不可用",
        })
    }
}

fn has_running_tasks(state: &ObsycState) -> Result<bool, String> {
    let instances = state.instances.lock().map_err(|e| e.to_string())?;
    Ok(instances.values().any(InstanceRuntime::busy))
}

/// Keep admission closed while removing calibration, including during task preparation.
pub fn reset_flick_calibration(state: &ObsycState, mode: &str, confirmed: bool) -> Result<usize, String> {
    if !confirmed || !matches!(mode, "pond" | "coastal" | "adaptive_pond" | "adaptive_coastal") {
        return Err("Invalid calibration reset request".into());
    }
    let root = obsyc_storage::get_app_data_dir()?;
    let installing = state.installing.lock().map_err(|e| e.to_string())?;
    if *installing || has_running_tasks(state)? {
        return Err("Stop all tasks before resetting calibration".into());
    }
    clear_flick_files(&root, mode).map_err(|e| e.to_string())
}

/// Remove the independent cast-aim calibration for one mode at every resolution.
/// This stays separate from the legacy flick cache and from the other mode.
pub fn reset_cast_aim_calibration(state: &ObsycState, mode: &str, confirmed: bool) -> Result<usize, String> {
    if !confirmed || !matches!(mode, "pond" | "coastal") {
        return Err("Invalid cast-aim calibration reset request".into());
    }
    let root = obsyc_storage::get_app_data_dir()?;
    let installing = state.installing.lock().map_err(|e| e.to_string())?;
    if *installing || has_running_tasks(state)? {
        return Err("Stop all tasks before resetting calibration".into());
    }
    clear_cast_aim_files(&root, mode).map_err(|e| e.to_string())
}

/// Windows file attribute bit for reparse points (symlinks and directory junctions).
#[cfg(windows)]
const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x400;

fn calibration_dir(root: &std::path::Path, subdir: &str) -> std::io::Result<Option<std::path::PathBuf>> {
    use std::{io, path::{Component, Path}};
    let invalid = || io::Error::new(io::ErrorKind::InvalidInput, "Invalid calibration directory");
    let mut parts = Path::new(subdir).components();
    if subdir.contains('\\') || !matches!((parts.next(), parts.next()), (Some(Component::Normal(s)), None) if s == subdir) {
        return Err(invalid());
    }
    let mut dir = root.to_path_buf();
    for part in ["config", subdir] {
        dir.push(part);
        let metadata = match dir.symlink_metadata() {
            Ok(metadata) => metadata,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e),
        };
        #[cfg(windows)]
        let redirected = std::os::windows::fs::MetadataExt::file_attributes(&metadata) & FILE_ATTRIBUTE_REPARSE_POINT != 0;
        #[cfg(not(windows))]
        let redirected = metadata.is_symlink();
        if redirected || !metadata.is_dir() {
            return Err(invalid());
        }
    }
    Ok(Some(dir))
}

fn is_dimension(value: &str) -> bool {
    !value.is_empty() && matches!(value.as_bytes()[0], b'1'..=b'9') && value.bytes().skip(1).all(|b| b.is_ascii_digit())
}

fn is_resolution(value: &str) -> bool {
    value.split_once('x').is_some_and(|(w, h)| is_dimension(w) && is_dimension(h))
}

fn clear_cast_aim_files(root: &std::path::Path, mode: &str) -> std::io::Result<usize> {
    use std::fs;
    let Some(dir) = calibration_dir(root, "cast_aim_v2")? else {
        return Ok(0);
    };
    let prefixes = [
        format!("{mode}-"),
        format!("local-{mode}-"),
        format!("reach-{mode}-"),
    ];
    let scoped_prefixes = [
        (format!("view-{mode}-"), true),
        // MovingSpeedStore writes both the unscoped
        // speed-{mode}-{W}x{H}.json and per-direction
        // speed-{mode}-{W}x{H}-{sector}.json.  The direction is part of the
        // filename suffix, so it must be validated before deleting.
        (format!("speed-{mode}-"), false),
    ];
    let sectors = [
        "right", "down_right", "down", "down_left",
        "left", "up_left", "up", "up_right",
    ];
    let mut removed = 0;
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        let scoped_rest = scoped_prefixes
            .iter()
            .find_map(|(prefix, require_sector)| {
                name.strip_prefix(prefix.as_str())
                    .map(|rest| (rest, *require_sector))
            });
        if let Some((rest, require_sector)) = scoped_rest {
            let parsed = rest
                .strip_suffix(".json")
                .and_then(|stem| {
                    let (dimensions, sector) = match stem.split_once('-') {
                        Some((dimensions, sector)) => (dimensions, Some(sector)),
                        None => (stem, None),
                    };
                    if require_sector && sector.is_none() {
                        return None;
                    }
                    if !is_resolution(dimensions) {
                        return None;
                    }
                    if let Some(sector) = sector {
                        if !sectors.contains(&sector) {
                            return None;
                        }
                    }
                    Some(())
                });
            if parsed.is_some() && entry.file_type()?.is_file() {
                fs::remove_file(entry.path())?;
                removed += 1;
            }
            continue;
        }
        for prefix in &prefixes {
            let Some(rest) = name.strip_prefix(prefix.as_str()) else { continue };
            if rest.strip_suffix(".json").is_some_and(is_resolution) && entry.file_type()?.is_file() {
                fs::remove_file(entry.path())?;
                removed += 1;
            }
            break;
        }
    }
    Ok(removed)
}

fn clear_flick_files(root: &std::path::Path, mode: &str) -> std::io::Result<usize> {
    use std::fs;
    let Some(dir) = calibration_dir(root, "flick_calibration")? else {
        return Ok(0);
    };
    let prefix = format!("{mode}-");
    let mut removed = 0;
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name();
        let is_match = name
            .to_str()
            .and_then(|s| s.strip_prefix(prefix.as_str()))
            .and_then(|s| s.strip_suffix(".json"))
            .is_some_and(is_resolution);
        if is_match && entry.file_type()?.is_file() {
            fs::remove_file(entry.path())?;
            removed += 1;
        }
    }
    Ok(removed)
}

#[cfg(test)]
#[test]
fn reset_only_selected_flick_mode() {
    use std::fs;
    let root = std::env::temp_dir().join(format!("flick-reset-{}-{}", std::process::id(),
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
    assert_eq!(clear_flick_files(&root, "pond").unwrap(), 0);
    let dir = root.join("config/flick_calibration");
    fs::create_dir_all(&dir).unwrap();
    for f in ["pond-1280x720.json", "pond-1920x1200.json", "coastal-1280x720.json",
              "adaptive_pond-1280x720.json", "adaptive_coastal-1280x720.json",
              "pond-1920x1200.json.bak", "pond-1x.json", "settings.json"] {
        fs::write(dir.join(f), "{}").unwrap();
    }
    fs::create_dir(dir.join("pond-800x600.json")).unwrap();
    assert_eq!(clear_flick_files(&root, "pond").unwrap(), 2);
    assert_eq!(clear_flick_files(&root, "pond").unwrap(), 0);
    assert_eq!(clear_flick_files(&root, "coastal").unwrap(), 1);
    assert_eq!(clear_flick_files(&root, "adaptive_pond").unwrap(), 1);
    assert_eq!(clear_flick_files(&root, "adaptive_coastal").unwrap(), 1);
    assert_eq!(fs::read_dir(&dir).unwrap().count(), 4);
    fs::remove_dir_all(&root).unwrap();
}

#[cfg(test)]
#[test]
fn reset_only_selected_cast_aim_mode() {
    use std::fs;
    let root = std::env::temp_dir().join(format!("cast-aim-reset-{}-{}", std::process::id(),
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
    assert_eq!(clear_cast_aim_files(&root, "pond").unwrap(), 0);
    let dir = root.join("config/cast_aim_v2");
    fs::create_dir_all(&dir).unwrap();
    let sectors = [
        "right", "down_right", "down", "down_left",
        "left", "up_left", "up", "up_right",
    ];
    // Every production name from CastAimGainStore and MovingSpeedStore.  In
    // particular the real per-view speed key is
    // speed-{mode}-{W}x{H}-{sector}.json, not the fictitious speed-view-*.
    let mut pond = vec![
        "pond-1280x720.json".to_string(),
        "local-pond-1280x720.json".to_string(),
        "reach-pond-1280x720.json".to_string(),
        "speed-pond-1280x720.json".to_string(),
    ];
    let mut coastal = vec![
        "coastal-1280x720.json".to_string(),
        "local-coastal-1280x720.json".to_string(),
        "reach-coastal-1280x720.json".to_string(),
        "speed-coastal-1280x720.json".to_string(),
    ];
    for sector in sectors {
        pond.push(format!("view-pond-1280x720-{sector}.json"));
        pond.push(format!("speed-pond-1280x720-{sector}.json"));
        coastal.push(format!("view-coastal-1280x720-{sector}.json"));
        coastal.push(format!("speed-coastal-1280x720-{sector}.json"));
    }
    for name in pond.iter().chain(coastal.iter()) {
        fs::write(dir.join(name), "{}").unwrap();
    }
    let decoys = [
        "pond-1920x1200.json.bak",
        "pond-1x.json",
        "pond-01280x720.json",
        "local-pond-x.json",
        "settings.json",
        "view-pond-1280x720.json",
        "view-pond-1280x720-diagonal.json",
        "view-pond-1280x720-left.json.bak",
        "speed-pond-1280x720-diagonal.json",
        "speed-pond-1280x720-left.json.bak",
        "speed-view-pond-1280x720-left.json",
    ];
    for name in decoys {
        fs::write(dir.join(name), "{}").unwrap();
    }
    fs::create_dir(dir.join("pond-800x600.json")).unwrap();
    assert_eq!(clear_cast_aim_files(&root, "pond").unwrap(), pond.len());
    assert_eq!(clear_cast_aim_files(&root, "pond").unwrap(), 0);
    for name in &pond {
        assert!(!dir.join(name).exists(), "failed to clear {name}");
    }
    for name in &coastal {
        assert!(dir.join(name).exists(), "wrong mode was cleared: {name}");
    }
    assert_eq!(clear_cast_aim_files(&root, "pond").unwrap(), 0);
    assert_eq!(clear_cast_aim_files(&root, "coastal").unwrap(), coastal.len());
    for name in decoys {
        assert!(dir.join(name).exists(), "invalid name was removed: {name}");
    }
    assert!(dir.join("pond-800x600.json").is_dir());
    assert_eq!(fs::read_dir(&dir).unwrap().count(), decoys.len() + 1);
    fs::remove_dir_all(&root).unwrap();
}

#[cfg(test)]
#[test]
fn validate_calibration_dir_and_dimensions() {
    use std::{fs, io::ErrorKind, path::Path};
    struct TempRoot(std::path::PathBuf);
    impl Drop for TempRoot {
        fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); }
    }
    fn link_dir(target: &Path, link: &Path) {
        #[cfg(unix)]
        std::os::unix::fs::symlink(target, link).unwrap();
        #[cfg(windows)]
        {
            let out = std::process::Command::new("cmd")
                .args(["/C", "mklink", "/J"]).arg(link).arg(target)
                .output().unwrap();
            assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        }
    }

    for s in ["1", "1920"] {
        assert!(is_dimension(s), "{s}");
    }
    for s in ["", "0", "01280", "-1", " 1280", "1280 ", "１２８０"] {
        assert!(!is_dimension(s), "{s}");
    }
    assert!(is_resolution("1280x720") && !is_resolution("01280x720") && !is_resolution("1280x720x60"));

    let tmp = TempRoot(std::env::temp_dir().join(format!("cal-guard-{}-{}", std::process::id(),
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos())));
    let root = &tmp.0;
    fs::create_dir_all(root.join("config")).unwrap();
    assert_eq!(calibration_dir(root, "cast_aim_v2").unwrap(), None);
    for bad in ["", ".", "..", "config/cast_aim_v2", "cast_aim_v2/", "/cast_aim_v2", r"config\cast_aim_v2"] {
        assert_eq!(calibration_dir(root, bad).unwrap_err().kind(), ErrorKind::InvalidInput, "{bad}");
    }

    fs::write(root.join("config").join("cast_aim_v2"), "{}").unwrap();
    assert_eq!(calibration_dir(root, "cast_aim_v2").unwrap_err().kind(), ErrorKind::InvalidInput);
    fs::remove_dir_all(root.join("config")).unwrap();
    fs::write(root.join("config"), "{}").unwrap();
    assert_eq!(calibration_dir(root, "cast_aim_v2").unwrap_err().kind(), ErrorKind::InvalidInput);

    let (r1, r2, outside) = (root.join("r1"), root.join("r2"), root.join("outside"));
    let outside_sub = outside.join("cast_aim_v2");
    fs::create_dir_all(&r1).unwrap();
    fs::create_dir_all(r2.join("config")).unwrap();
    fs::create_dir_all(&outside_sub).unwrap();
    let victim = outside_sub.join("pond-1280x720.json");
    fs::write(&victim, "{}").unwrap();
    link_dir(&outside, &r1.join("config"));
    assert_eq!(clear_cast_aim_files(&r1, "pond").unwrap_err().kind(), ErrorKind::InvalidInput);
    link_dir(&outside_sub, &r2.join("config").join("flick_calibration"));
    assert_eq!(clear_flick_files(&r2, "pond").unwrap_err().kind(), ErrorKind::InvalidInput);
    assert!(victim.is_file());
}

/// Own the active run from admission through collection of the last appended task.
pub struct Reservation {
    harvest: Arc<crate::harvest_events::Run>,
    state: Arc<ObsycState>,
    instance: String,
    id: String,
    stop: crate::StopSignal,
}

impl Reservation {
    /// Lock order is installation then instances. No native work is submitted between
    /// checking availability and publishing the active run.
    pub fn acquire(
        state: &Arc<ObsycState>,
        instance: &str,
        run: crate::ActiveRun,
        events: &crate::EventBus,
    ) -> Result<Self, AdmissionError> {
        let reservation = {
            let installing = state
                .installing
                .lock()
                .map_err(|_| AdmissionError::Unavailable)?;
            let mut instances = state
                .instances
                .lock()
                .map_err(|_| AdmissionError::Unavailable)?;
            if state.runs.is_closed() {
                return Err(AdmissionError::Closing);
            }
            if *installing {
                return Err(AdmissionError::Updating);
            }
            if instances.values().any(InstanceRuntime::busy) {
                return Err(AdmissionError::Busy);
            }
            let runtime = instances.entry(instance.to_owned()).or_default();
            let reservation = Self {
                harvest: Arc::new(crate::harvest_events::Run::new(instance, &run.id)),
                state: Arc::clone(state),
                instance: instance.to_owned(),
                id: run.id.clone(),
                stop: Default::default(),
            };
            runtime.task_run_state = Default::default();
            runtime.sessions.clear();
            runtime.remaining_segments = 0;
            runtime.segment_tasks = Default::default();
            runtime.privileged_task_ids.clear();
            runtime.runtime_privileged_nodes.clear();
            runtime.stop = reservation.stop.clone();
            runtime.active_run = Some(run);
            runtime.preparing = true;
            runtime.connection = None;
            reservation
        };
        #[cfg(windows)]
        state.wake_uid_mask();
        crate::emit_state_changed(events, instance, "preparing");
        Ok(reservation)
    }

    pub fn id(&self) -> &str {
        &self.id
    }

    fn owns_no_catch(
        &self,
        id: i64,
    ) -> impl Fn(Option<crate::FishingScene>) -> bool + Send + 'static {
        let state = Arc::downgrade(&self.state);
        let instance = self.instance.clone();
        let run = self.id.clone();
        let stop = self.stop.clone();
        move |scene| {
            let Some(state) = state.upgrade() else {
                return false;
            };
            state.instances.lock().is_ok_and(|instances| {
                instances.get(&instance).is_some_and(|runtime| {
                    runtime
                        .active_run
                        .as_ref()
                        .is_some_and(|active| active.id == run)
                        && runtime.task_run_state.pending_task_ids.contains(&id)
                        && (scene != Some(crate::FishingScene::SixPond)
                            || runtime.segment_tasks.six_route_only(id) == Some(false))
                        && !stop.requested()
                })
            })
        }
    }

    fn owns_progress(
        &self,
        selected: &str,
        id: Option<i64>,
        entry: &'static str,
    ) -> impl Fn() -> bool + use<> {
        let selected = selected.to_owned();
        self.owns_run(move |runtime| {
            // Check the accepted override in the same live segment as the mapping.
            // A route test uses the fishing entry, even after a rejected edit.
            runtime.task_run_state.progress_task() == Some((selected.as_str(), id))
                && (entry != crate::FishingScene::SixPond.entry()
                    || id.is_some_and(|task| runtime.segment_tasks.six_route_only(task) == Some(false)))
        })
    }

    fn owns_run(
        &self,
        check: impl Fn(&InstanceRuntime) -> bool + Send + Sync + 'static,
    ) -> impl Fn() -> bool + Send + Sync + 'static {
        let state = Arc::downgrade(&self.state);
        let instance = self.instance.clone();
        let run = self.id.clone();
        let stop = self.stop.clone();
        move || {
            let Some(state) = state.upgrade() else {
                return false;
            };
            state.instances.lock().is_ok_and(|instances| {
                instances.get(&instance).is_some_and(|runtime| {
                    runtime
                        .active_run
                        .as_ref()
                        .is_some_and(|active| active.id == run)
                        && check(runtime)
                        && !stop.requested()
                })
            })
        }
    }

    fn finished_segment(&self, tasker: &obsyc_hdr::BoundTasker) -> Option<SegmentTasks> {
        let instances = self
            .state
            .instances
            .lock()
            .unwrap_or_else(|err| err.into_inner());
        if tasker.running() {
            return None;
        }
        let runtime = instances.get(&self.instance)?;
        debug_assert_eq!(
            runtime.active_run.as_ref().map(|run| &run.id),
            Some(&self.id)
        );
        Some(runtime.segment_tasks.clone())
    }
}

impl TaskRunState {
    /// A progress tick must belong to the only running selection and the active
    /// queue slot. Never treat a stale or conflicting mapping as an unmapped run.
    pub fn progress_task(&self) -> Option<(&str, Option<i64>)> {
        let mut running = self.statuses.iter().filter(|(_, s)| *s == "running");
        let (selected, _) = running.next()?;
        if selected.is_empty() || running.next().is_some() {
            return None;
        }
        if self.pending_task_ids.is_empty() && self.mappings.is_empty() {
            return Some((selected, None));
        }
        let id = self.pending_task_ids.get(self.current_task_index)?;
        (self.mappings.get(id)? == selected).then_some((selected, Some(*id)))
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        // Finish in-flight delivery before allowing another run to take over.
        self.harvest.retire();
        if let Ok(mut instances) = self.state.instances.lock() {
            if let Some(runtime) = instances.get_mut(&self.instance) {
                if runtime.active_run.as_ref().is_some_and(|v| v.id == self.id) {
                    runtime.pending = None;
                    runtime.active_run = None;
                    runtime.preparing = false;
                    runtime.connection = None;
                    runtime.remaining_segments = 0;
                    runtime.segment_tasks = Default::default();
                    runtime.privileged_task_ids.clear();
                    runtime.runtime_privileged_nodes.clear();
                }
            }
        }
    }
}

impl Reservation {
    pub fn signal(&self) -> &crate::StopSignal {
        &self.stop
    }

    pub fn check(&self) -> Result<(), String> {
        if self.state.runs.is_closed() || self.stop.requested() {
            return Err("MXU_PRE_ACTION_CANCELLED".into());
        }
        Ok(())
    }

    /// Transition an active run back to preparation before launching and reconnecting a later segment.
    /// Drops any retired native tasker/controller handles outside the instance and pool locks.
    pub fn begin_next_segment(&self) -> Result<(), String> {
        self.check()?;
        let retired = {
            let mut instances = self.state.instances.lock().map_err(|e| e.to_string())?;
            let runtime = instances
                .get_mut(&self.instance)
                .ok_or("Instance not found")?;
            if runtime.active_run.as_ref().map(|r| r.id.as_str()) != Some(self.id.as_str())
                || runtime.stop.requested()
            {
                return Err("MXU_PRE_ACTION_CANCELLED".into());
            }
            let mut pool = self
                .state
                .controller_pool
                .lock()
                .map_err(|e| e.to_string())?;
            runtime.preparing = true;
            runtime.connection = None;
            runtime.segment_tasks = Default::default();
            runtime.privileged_task_ids.clear();
            runtime.runtime_privileged_nodes.clear();
            runtime.start_generation = runtime.start_generation.wrapping_add(1);
            let old_tasker = runtime.tasker.take();
            let old_ctrl = runtime.controller.take();
            let old_config = runtime.controller_config.take();
            let unused = old_config
                .filter(|old| {
                    !instances
                        .values()
                        .any(|i| i.controller_config.as_ref() == Some(old))
                })
                .and_then(|old| pool.remove(&old));
            (old_tasker, old_ctrl, unused)
        };
        drop(retired);
        Ok(())
    }

    /// Update one task's displayed status during inter-segment preparation (e.g. launching the game).
    pub fn set_task_status(&self, selected_id: &str, status: &str, events: &crate::EventBus) {
        let updated = self
            .state
            .instances
            .lock()
            .ok()
            .and_then(|mut instances| {
                let runtime = instances.get_mut(&self.instance)?;
                if runtime.active_run.as_ref().map(|r| r.id.as_str()) != Some(self.id.as_str()) {
                    return None;
                }
                runtime
                    .task_run_state
                    .statuses
                    .insert(selected_id.to_owned(), status.to_owned());
                Some(())
            })
            .is_some();
        if updated {
            crate::emit_state_changed(events, &self.instance, "task-progress");
        }
    }

    /// Close out remaining segments when a multi-segment run stops or fails before submitting later segments.
    pub fn finalize_incomplete(
        &self,
        failed_selected_id: Option<&str>,
        stopped: bool,
        events: &crate::EventBus,
    ) {
        let finalized = self
            .state
            .instances
            .lock()
            .ok()
            .and_then(|mut instances| {
                let runtime = instances.get_mut(&self.instance)?;
                if runtime.active_run.as_ref().map(|r| r.id.as_str()) != Some(self.id.as_str()) {
                    return None;
                }
                runtime.remaining_segments = 0;
                runtime.preparing = false;
                if let Some(sel) = failed_selected_id {
                    runtime
                        .task_run_state
                        .statuses
                        .insert(sel.to_owned(), "failed".to_owned());
                }
                for status in runtime.task_run_state.statuses.values_mut() {
                    if status == "running" {
                        *status = "failed".to_owned();
                    } else if status == "pending" {
                        *status = if stopped {
                            "failed".to_owned()
                        } else {
                            "idle".to_owned()
                        };
                    }
                }
                runtime.task_run_state.overall_status = Some("Failed".to_owned());
                Some(())
            })
            .is_some();
        if finalized {
            if stopped {
                obsyc_telemetry::on_run_cancelled(&self.instance);
            } else {
                obsyc_telemetry::on_run_failed(&self.instance);
            }
            crate::emit_state_changed(events, &self.instance, "task-progress");
            crate::emit_state_changed(events, &self.instance, "tasks-completed");
        }
    }
}

impl Reservation {
    /// Install the one-shot handoff before acknowledging preparation.
    pub fn listen(&self) -> Result<tokio::sync::oneshot::Receiver<Prepared>, String> {
        let mut instances = self.state.instances.lock().map_err(|e| e.to_string())?;
        let runtime = instances
            .get_mut(&self.instance)
            .ok_or("Instance not found")?;
        if runtime.stop.requested() || runtime.pending.is_some() {
            return Err("MXU_PRE_ACTION_CANCELLED".into());
        }
        let (tx, rx) = tokio::sync::oneshot::channel();
        runtime.pending = Some(tx);
        Ok(rx)
    }
}

impl ObsycState {
    /// A stale preparation cannot submit work to a later reservation.
    pub fn submit_prepared(&self, run: &str, prepared: Prepared) -> Result<(), String> {
        let mut instances = self.instances.lock().map_err(|e| e.to_string())?;
        let runtime = instances
            .get_mut(&prepared.request.instance_id)
            .ok_or("Instance not found")?;
        if runtime.active_run.as_ref().map(|r| r.id.as_str()) != Some(run)
            || runtime.stop.requested()
        {
            return Err("MXU_PRE_ACTION_CANCELLED".into());
        }
        runtime
            .pending
            .take()
            .ok_or("任务已提交")?
            .send(prepared)
            .map_err(|_| "MXU_PRE_ACTION_CANCELLED".into())
    }

    /// Capture the cancellation signal before launching an external process.
    pub fn preparation_signal(
        &self,
        instance: &str,
        run: &str,
    ) -> Result<crate::StopSignal, String> {
        let instances = self.instances.lock().map_err(|e| e.to_string())?;
        let runtime = instances.get(instance).ok_or("Instance not found")?;
        runtime.check_setup(Some(run))?;
        Ok(runtime.stop.clone())
    }
}

/// Reserve exclusive installation while no run owns the framework.
pub fn try_begin_update_install(state: &ObsycState) -> Result<bool, String> {
    let mut installing = state.installing.lock().map_err(|e| e.to_string())?;
    if *installing || has_running_tasks(state)? {
        return Ok(false);
    }
    *installing = true;
    Ok(true)
}

/// 释放更新安装锁的核心实现（不依赖 Tauri）。
pub fn end_update_install(state: &ObsycState) -> Result<(), String> {
    *state.installing.lock().map_err(|e| e.to_string())? = false;
    Ok(())
}

/// 检查当前是否正处于更新安装阶段（供非阻断完整性复检跳过更新期）。
pub fn is_update_installing(state: &ObsycState) -> bool {
    state.installing.lock().map(|guard| *guard).unwrap_or(false)
}

pub fn verify_update_restart(state: &ObsycState) -> Result<(), String> {
    let installing = state.installing.lock().map_err(|e| e.to_string())?;
    if !*installing {
        return Err("更新安装锁已释放，已取消重启。".to_string());
    }
    if has_running_tasks(state)? {
        return Err("检测到任务正在运行，等待任务结束后再自动安装重启。".to_string());
    }
    Ok(())
}

/// Cancellation is proven only at a guard before the first native post.
/// A later stop cannot turn an unsuccessful or uncertain post into a skipped job.
#[derive(Debug)]
pub enum SubmissionError {
    CancelledBeforePost,
    Failed(String),
}

impl From<String> for SubmissionError {
    fn from(message: String) -> Self {
        Self::Failed(message)
    }
}

impl From<&str> for SubmissionError {
    fn from(message: &str) -> Self {
        Self::Failed(message.to_owned())
    }
}

/// Own the originally submitted IDs and native handles through result collection.
pub struct TaskGroup {
    jobs: Jobs,
    reservation: Reservation,
}

impl TaskGroup {
    /// Consuming the reservation prevents submitting a second group with it.
    pub async fn submit(
        reservation: Reservation,
        events: std::sync::Arc<crate::EventBus>,
        request: crate::TaskStart,
    ) -> Result<Self, String> {
        Self::submit_inner(reservation, events, request, false)
            .await
            .map_err(|(_, err)| match err {
                SubmissionError::CancelledBeforePost => "MXU_PRE_ACTION_CANCELLED".into(),
                SubmissionError::Failed(message) => message,
            })
    }

    /// Submit a continuation segment while returning the `Reservation` on error so
    /// the caller keeps admission closed until run evidence and cleanup complete.
    pub async fn submit_continuation(
        reservation: Reservation,
        events: std::sync::Arc<crate::EventBus>,
        mut request: crate::TaskStart,
    ) -> Result<Self, (Reservation, SubmissionError)> {
        request.reset_state = false;
        Self::submit_inner(reservation, events, request, true).await
    }

    async fn submit_inner(
        reservation: Reservation,
        events: std::sync::Arc<crate::EventBus>,
        mut request: crate::TaskStart,
        is_continuation: bool,
    ) -> Result<Self, (Reservation, SubmissionError)> {
        if request.instance_id != reservation.instance {
            if is_continuation {
                reservation.finalize_incomplete(None, false, &events);
            }
            return Err((reservation, "实例与预约不一致".into()));
        }
        if reservation.check().is_err() {
            if is_continuation {
                reservation.finalize_incomplete(None, true, &events);
            }
            return Err((reservation, SubmissionError::CancelledBeforePost));
        }
        let setup_err = match reservation.state.instances.lock() {
            Err(err) => Some(SubmissionError::Failed(err.to_string())),
            Ok(mut instances) => match instances.get_mut(&reservation.instance) {
                None => Some("Instance not found".into()),
                // The reservation could have stopped while waiting for the lock.
                Some(_) if reservation.check().is_err() => Some(SubmissionError::CancelledBeforePost),
                Some(runtime) => match runtime.check_setup(Some(&reservation.id)) {
                    Err(err) => Some(err.into()),
                    Ok(()) => {
                        runtime.preparing = false;
                        runtime.connection = None;
                        None
                    }
                },
            },
        };
        if let Some(err) = setup_err {
            if is_continuation {
                let stopped = matches!(err, SubmissionError::CancelledBeforePost);
                reservation.finalize_incomplete(None, stopped, &events);
            }
            return Err((reservation, err));
        }
        let pi_envs = request.pi_envs.get_or_insert_with(Default::default);
        // Override any inherited value even when desktop diagnostics are off.
        pi_envs.insert("PI_OBSYC_ISLAND_TIMING".into(), u8::from(crate::island_trace::enabled()).to_string());
        pi_envs.insert("PI_OBSYC_ACCOUNT_REF_KEY".into(), reservation.harvest.account_key());
        pi_envs.insert(
            "PI_OBSYC_RUN_PLAN".into(),
            serde_json::json!({
                "schema_version":1, "id":reservation.id, "instance":reservation.instance,
                "entries":request.tasks.iter().map(|task|task.entry.as_str()).collect::<Vec<_>>()
            })
            .to_string(),
        );
        let jobs = match super::obsyc_agent::start_tasks(
            Arc::clone(&events),
            &reservation.state,
            Arc::downgrade(&reservation.harvest),
            request,
        )
        .await
        {
            Ok(jobs) => jobs,
            Err(error) => {
                let state = Arc::clone(&reservation.state);
                let instance = reservation.instance.clone();
                match tokio::task::spawn_blocking(move || {
                    super::obsyc_agent::stop_agent(&state, &instance)
                })
                .await
                {
                    Ok(Err(cleanup)) => log::warn!("Agent cleanup failed: {cleanup}"),
                    Err(join_err) => log::warn!("Agent cleanup join failed: {join_err}"),
                    Ok(Ok(())) => {}
                }
                // A stop during cleanup changes the outcome, but never proves that
                // a continuation failed before attempting its first native post.
                let stopped = reservation.check().is_err();
                if is_continuation {
                    reservation.finalize_incomplete(None, stopped, &events);
                } else if stopped {
                    return Err((reservation, SubmissionError::Failed("MXU_PRE_ACTION_CANCELLED".into())));
                }
                return Err((reservation, error));
            }
        };
        Ok(Self { jobs, reservation })
    }

    /// Apply the host setting only to groups with accepted non-resident tasks.
    #[cfg(windows)]
    pub fn hold_power(&mut self, mode: Option<&str>) {
        if self.jobs.regular && !self.stopped() && self.running() {
            self.jobs.power = super::task_power::TaskPower::for_queue(mode);
        }
    }

    /// Release before waiting for native cancellation to settle.
    #[cfg(windows)]
    pub fn release_power(&mut self) {
        self.jobs.power = None;
    }

    pub fn submitted(&self) -> &crate::SubmittedJobs {
        &self.jobs.submitted
    }

    /// IDs accepted by ObsycFramework.
    pub fn ids(&self) -> &[i64] {
        &self.jobs.segment.ids
    }
    /// Recheck the live reservation, including tasks appended after submission.
    pub fn next_no_catch(
        &mut self,
    ) -> Option<(crate::NoCatch, crate::FishingScene, impl Fn() -> bool + Send + 'static)> {
        let events = &mut self.jobs.timeouts;
        if !events.has_changed().ok()? {
            return None;
        }
        let event = (*events.borrow_and_update())?;
        if !event.active {
            return None;
        }
        let latest = events.clone();
        let owned = self.reservation.owns_no_catch(event.task);
        let tasker = self.jobs.tasker.clone();
        let live_scene = move || {
            if !owned(None) {
                return None;
            }
            let detail = tasker.get_task_detail(event.task).ok()??;
            let scene = crate::no_catch::running(&detail)?;
            if !owned(Some(scene))
                || !matches!(latest.has_changed(), Ok(false))
                || *latest.borrow() != Some(event)
            {
                return None;
            }
            Some(scene)
        };
        let scene = live_scene()?;
        Some((event, scene, move || live_scene() == Some(scene)))
    }

    pub fn selected_task_key(&self, task: i64) -> Option<String> {
        let instances = self.reservation.state.instances.lock().ok()?;
        let runtime = instances.get(&self.reservation.instance)?;
        if runtime.active_run.as_ref()?.id != self.reservation.id {
            return None;
        }
        runtime.task_run_state.mappings.get(&task).cloned()
    }

    /// Resolve a selected task against this reservation and native task status.
    pub fn running_task_id(&self, selected: &str) -> Option<i64> {
        let ids: Vec<_> = {
            let instances = self.reservation.state.instances.lock().ok()?;
            let runtime = instances.get(&self.reservation.instance)?;
            let run = runtime.active_run.as_ref()?;
            if run.id != self.reservation.id {
                return None;
            }
            runtime
                .task_run_state
                .mappings
                .iter()
                .filter_map(|(id, key)| (key == selected).then_some(*id))
                .collect()
        };
        let mut running = None;
        for id in ids {
            if matches!(
                TaskStatus::query(&self.jobs.tasker, id).ok()?,
                TaskStatus::Running
            ) && running.replace(id).is_some()
            {
                return None;
            }
        }
        running
    }

    pub fn tree_count(&self, task: i64) -> Option<crate::TreeCount> {
        self.jobs.tree_counts.borrow().and_then(|snapshot| snapshot.for_task(task))
    }

    /// Bind a tree progress tick to this reservation, selection and native submission.
    pub fn tree_progress_guard(&self, selected: &str, id: i64) -> impl Fn() -> bool + use<> {
        let submitted = self.ids().contains(&id);
        let current = self.progress_guard(selected, Some(id), "Obsyc_TreeChopping");
        move || submitted && current()
    }

    /// Check ownership on both sides of native calls without holding the instance lock.
    pub fn progress_guard(
        &self,
        selected: &str,
        task: Option<i64>,
        entry: &'static str,
    ) -> impl Fn() -> bool + use<> {
        let owned = self.reservation.owns_progress(selected, task, entry);
        let tasker = self.jobs.tasker.clone();
        move || {
            if !owned() || !tasker.running() {
                return false;
            }
            task.is_none_or(|id| {
                tasker
                    .get_task_detail(id)
                    .ok()
                    .flatten()
                    .is_some_and(|detail| {
                        detail.status == obsyc_framework::ObsycStatus::RUNNING && detail.entry == entry
                    })
            }) && owned()
        }
    }

    /// Resolve native entries while the group still owns its tasker.
    pub fn ids_for_entries(&self, entries: &[&str]) -> Option<Vec<i64>> {
        let mut ids = Vec::new();
        for &id in self.ids() {
            let detail = self.jobs.tasker.get_task_detail(id).ok()??;
            if entries.contains(&detail.entry.as_str()) {
                ids.push(id);
            }
        }
        Some(ids)
    }

    /// Supplement the regular entry matches with six-pond jobs that actually fish.
    pub fn with_six_fishing(&self, matched: Vec<i64>) -> Vec<i64> {
        self.jobs.segment.with_six_fishing(matched)
    }

    /// Includes failed submissions, which have no native ID.
    pub fn expected(&self) -> usize {
        self.jobs.expected
    }
    /// Query this group's task IDs even if the instance has since been replaced.
    pub fn statuses(&self) -> Box<[TaskStatus]> {
        self.ids()
            .iter()
            .map(|id| TaskStatus::query(&self.jobs.tasker, *id).unwrap_or(TaskStatus::Failed))
            .collect()
    }
    /// The stop signal is scoped to the original group.
    pub fn stopped(&self) -> bool {
        self.reservation.stop.requested()
    }
    pub fn exit_requested(&self) -> bool {
        self.reservation.stop.exit_requested()
    }
    /// Target this group's retained handle even when the requesting client disconnects.
    pub fn request_stop(&self) -> Result<(), String> {
        self.jobs
            .tasker
            .post_stop()
            .map(|_| ())
            .map_err(|e| e.to_string())
    }
    /// Pending tasks are included while the framework processes the queue.
    pub fn running(&mut self) -> bool {
        // Serialize the final running check with post_task, including late additions.
        let Some(segment) = self.reservation.finished_segment(&self.jobs.tasker) else {
            return true;
        };
        if let Some(appended) = segment.ids.get(self.ids().len()..) {
            self.jobs.expected = self.jobs.submitted.append(self.jobs.expected, appended);
        }
        self.jobs.segment = segment;
        false
    }

    /// Release this segment's native tasker/power handles while preserving the active run reservation.
    pub fn into_reservation(self) -> Reservation {
        let Self { jobs, reservation } = self;
        drop(jobs);
        reservation
    }
}

#[cfg(test)]
mod update_activity_tests {
    use super::*;

    #[test]
    fn only_fishing_jobs_require_journals_in_a_mixed_segment() {
        let mut runtime = InstanceRuntime::default();
        let six = "Obsyc_SixFishing";
        let route = r#"{"Obsyc_SixFishing":{"custom_action_param":{"route_only":true}}}"#;
        let normal = r#"{"Obsyc_SixFishing":{"custom_action_param":{"route_only":false}}}"#;
        let other = r#"{"Obsyc_SixFishing":{"custom_action_param":{"laps":1}}}"#;
        let tasks = [
            (1, six, "[]".to_owned()),
            (2, six, format!("[{route},{other}]")),
            (3, six, format!("[{route},{normal}]")),
            (4, "Obsyc_InlandLakeFishing", route.to_owned()),
            (5, "Obsyc_CoastalFishing", "{}".to_owned()),
            (6, "Obsyc_BazaarBridgeFishing", "{}".to_owned()),
            (7, "Obsyc_SixCalibration", "{}".to_owned()),
            (8, "Obsyc_StartGame", "{}".to_owned()),
        ];
        for (id, entry, pipeline) in &tasks {
            runtime.record_submitted_task(*id, entry, pipeline);
        }
        let selected = tasks.iter().filter_map(|(id, entry, _)| {
            crate::FishingScene::ALL.iter().any(|scene| scene.entry() == *entry).then_some(*id)
        }).collect();
        assert_eq!(runtime.segment_tasks.with_six_fishing(selected), [1, 3, 4, 5, 6]);
        assert_eq!(runtime.segment_tasks.with_six_fishing(vec![1, 2, 3, 4]), [1, 3, 4]);
        assert_eq!(runtime.segment_tasks.ids.len(), tasks.len());

        // A late append and successful native overrides only affect their own IDs.
        let initial = runtime.segment_tasks.clone();
        runtime.record_submitted_task(9, six, route);
        runtime.record_submitted_override(9, other);
        assert_eq!(runtime.segment_tasks.with_six_fishing(vec![]), [1, 3]);
        runtime.record_submitted_override(9, normal);
        runtime.record_submitted_override(1, route);
        assert_eq!(runtime.segment_tasks.with_six_fishing(vec![]), [3, 9]);
        assert_eq!(initial.with_six_fishing(vec![]), [1, 3]);
        assert_eq!(runtime.segment_tasks.ids.last(), Some(&9));
    }

    #[test]
    fn progress_follows_only_the_current_selection_and_native_slot() {
        let mut tasks = TaskRunState::default();
        tasks.statuses.insert("a".into(), "running".into());
        assert_eq!(tasks.progress_task(), Some(("a", None)));
        tasks.register(7, Some("a"));
        tasks.register(8, Some("a"));
        assert_eq!(tasks.progress_task(), None);
        tasks.statuses.insert("a".into(), "running".into());
        assert_eq!(tasks.progress_task(), Some(("a", Some(7))));
        tasks.current_task_index = 1;
        assert_eq!(tasks.progress_task(), Some(("a", Some(8))));
        tasks.statuses.insert("b".into(), "running".into());
        assert_eq!(tasks.progress_task(), None);
        tasks.statuses.remove("b");
        tasks.mappings.insert(8, "b".into());
        assert_eq!(tasks.progress_task(), None);
        tasks.mappings.clear();
        assert_eq!(tasks.progress_task(), None);
    }

    #[test]
    fn progress_guard_rechecks_run_mapping_and_stop_on_every_call() {
        let state = Arc::new(ObsycState::default());
        let events = crate::EventBus::new(8);
        let run = crate::ActiveRun {
            id: "run".into(),
            trigger: crate::RunTrigger::Manual,
            started_at: 42,
            policy: None,
        };
        let permit = Reservation::acquire(&state, "i", run, &events).unwrap();
        let current = permit.owns_progress("a", Some(7), crate::FishingScene::Pond.entry());
        let edit = |update: fn(&mut InstanceRuntime)| {
            let mut instances = state.instances.lock().unwrap();
            update(instances.get_mut("i").unwrap());
        };
        edit(|runtime| {
            let tasks = &mut runtime.task_run_state;
            tasks.register(7, Some("a"));
            tasks.register(8, Some("a"));
        });
        let start = |id: i64| {
            crate::commands::utils::handle_task_callback(
                &state,
                &events,
                "i",
                "Tasker.Task.Starting",
                &serde_json::json!({"task_id": id}).to_string(),
            );
        };
        assert!(!current());
        start(7);
        assert!(current());
        assert!(!permit.owns_progress("b", Some(7), crate::FishingScene::Pond.entry())());
        assert!(!permit.owns_progress("a", None, crate::FishingScene::Pond.entry())());
        start(8);
        assert!(!current());
        let appended = permit.owns_progress("a", Some(8), crate::FishingScene::Pond.entry());
        assert!(appended());
        edit(|runtime| runtime.active_run.as_mut().unwrap().id = "new".into());
        assert!(!appended());
        edit(|runtime| runtime.active_run.as_mut().unwrap().id = "run".into());
        assert!(appended());
        crate::stop_task(&state, "i", "run").unwrap();
        assert!(!appended());
        drop(permit);
        assert!(!appended());
    }

    #[test]
    fn six_pond_progress_requires_the_accepted_mode_at_every_check() {
        let state = Arc::new(ObsycState::default());
        let events = crate::EventBus::new(8);
        let run = crate::ActiveRun {
            id: "six".into(),
            trigger: crate::RunTrigger::Manual,
            started_at: 42,
            policy: None,
        };
        let permit = Reservation::acquire(&state, "i", run, &events).unwrap();
        let entry = crate::FishingScene::SixPond.entry();
        let route = r#"{"Obsyc_SixFishing":{"custom_action_param":{"route_only":true}}}"#;
        let fish = r#"{"Obsyc_SixFishing":{"custom_action_param":{"route_only":false}}}"#;
        let current = permit.owns_progress("ponds", Some(7), entry);
        let edit = |pipeline: &str| {
            let mut instances = state.instances.lock().unwrap();
            instances.get_mut("i").unwrap().record_submitted_override(7, pipeline);
        };
        {
            let mut instances = state.instances.lock().unwrap();
            let runtime = instances.get_mut("i").unwrap();
            runtime.record_submitted_task(7, entry, route);
            runtime.record_submitted_task(8, entry, fish);
            runtime.task_run_state.register(7, Some("ponds"));
            runtime.task_run_state.register(8, Some("other"));
        }
        // A pending edit changed the saved option, but no tasker accepted it.
        assert!(crate::commands::obsyc_core::override_pipeline(&state, "i", 7, fish).is_err());
        crate::commands::utils::handle_task_callback(
            &state, &events, "i", "Tasker.Task.Starting", r#"{"task_id":7}"#,
        );
        assert!(!current());
        // A successful edit becomes visible without creating a new delivery guard.
        edit(fish);
        assert!(current());
        assert!(!permit.owns_progress("ponds", None, entry)());
        assert!(!permit.owns_progress("ponds", Some(8), entry)());
        edit(r#"{"Obsyc_SixFishing":{"custom_action_param":{"laps":2}}}"#);
        assert!(current());
        edit(route);
        assert!(!current());
        edit(fish);
        assert!(current());
        edit(r#"{"Obsyc_SixFishing":{"custom_action_param":{"route_only":null}}}"#);
        assert!(!current());
        edit(fish);
        assert!(current());
        state.instances.lock().unwrap().get_mut("i").unwrap().segment_tasks = Default::default();
        assert!(!current());
    }

    #[test]
    fn six_pond_no_catch_tracks_the_accepted_mode_across_rejected_and_accepted_edits() {
        let state = Arc::new(ObsycState::default());
        let events = crate::EventBus::new(8);
        let run = crate::ActiveRun {
            id: "six-nc".into(),
            trigger: crate::RunTrigger::Manual,
            started_at: 42,
            policy: None,
        };
        let permit = Reservation::acquire(&state, "i", run, &events).unwrap();
        let entry = crate::FishingScene::SixPond.entry();
        let route = r#"{"Obsyc_SixFishing":{"custom_action_param":{"route_only":true}}}"#;
        let fish = r#"{"Obsyc_SixFishing":{"custom_action_param":{"route_only":false}}}"#;
        let guard_route = permit.owns_no_catch(7);
        let guard_fish = permit.owns_no_catch(8);
        let guard_pond = permit.owns_no_catch(9);
        {
            let mut instances = state.instances.lock().unwrap();
            let runtime = instances.get_mut("i").unwrap();
            runtime.record_submitted_task(7, entry, route);
            runtime.record_submitted_task(8, entry, fish);
            runtime.record_submitted_task(9, crate::FishingScene::Pond.entry(), "{}");
            runtime.task_run_state.register(7, Some("ponds-route"));
            runtime.task_run_state.register(8, Some("ponds-fish"));
            runtime.task_run_state.register(9, Some("pond"));
        }
        // Rejected native overrides in BOTH directions must preserve the accepted mode.
        assert!(crate::commands::obsyc_core::override_pipeline(&state, "i", 7, fish).is_err());
        assert!(crate::commands::obsyc_core::override_pipeline(&state, "i", 8, route).is_err());
        assert!(guard_route(None));
        assert!(!guard_route(Some(crate::FishingScene::SixPond)));
        assert!(guard_fish(None));
        assert!(guard_fish(Some(crate::FishingScene::SixPond)));
        assert!(guard_pond(Some(crate::FishingScene::Pond)));

        // Accepted overrides flip eligibility immediately; ambiguous overrides suppress six-pond alerts.
        {
            let mut instances = state.instances.lock().unwrap();
            let runtime = instances.get_mut("i").unwrap();
            runtime.record_submitted_override(7, fish);
            runtime.record_submitted_override(8, route);
        }
        assert!(guard_route(Some(crate::FishingScene::SixPond)));
        assert!(!guard_fish(Some(crate::FishingScene::SixPond)));

        {
            let mut instances = state.instances.lock().unwrap();
            instances
                .get_mut("i")
                .unwrap()
                .record_submitted_override(7, r#"{"Obsyc_SixFishing":{"custom_action_param":{"route_only":null}}}"#);
        }
        assert!(!guard_route(Some(crate::FishingScene::SixPond)));
    }

    #[test]
    fn appended_task_belongs_only_to_its_live_reservation() {
        let state = Arc::new(ObsycState::default());
        let events = crate::EventBus::new(8);
        let run = crate::ActiveRun {
            id: "run".into(),
            trigger: crate::RunTrigger::Manual,
            started_at: 42,
            policy: None,
        };
        let permit = Reservation::acquire(&state, "i", run, &events).unwrap();
        let current = permit.owns_no_catch(7);
        assert!(!current(None));
        let mut instances = state.instances.lock().unwrap();
        instances.get_mut("i").unwrap().task_run_state.register(7, None);
        drop(instances);
        assert!(current(None));
        drop(permit);
        assert!(!current(None));
    }

    #[test]
    fn accepted_submission_survives_late_cleanup_before_receiver_polls() {
        let state = Arc::new(ObsycState::default());
        let events = crate::EventBus::new(8);
        let run = crate::ActiveRun {
            id: "run".into(),
            trigger: crate::RunTrigger::Manual,
            started_at: 42,
            policy: None,
        };
        let permit = Reservation::acquire(&state, "i", run, &events).unwrap();
        let mut rx = permit.listen().unwrap();
        let (reply, _accepted) = tokio::sync::oneshot::channel();
        let request = crate::TaskStart {
            instance_id: "i".into(),
            tasks: vec![],
            agent_configs: None,
            cwd: String::new(),
            tcp_compat_mode: false,
            pi_envs: None,
            reset_state: true,
            controller_info: None,
            remaining_segments: 0,
            extra_pending_selected_ids: vec![],
            all_task_names: None,
        };
        state
            .submit_prepared("run", Prepared { request, reply, extra: None })
            .unwrap();
        use crate::StopReason::*;
        for reason in [PreparationFailed, PreparationCancelled, Expired, ExplorationRestart] {
            assert_eq!(
                crate::request_stop(&state, "i", "run", reason).unwrap(),
                crate::StopOutcome::NoLongerActive
            );
        }
        permit.check().unwrap();
        assert_eq!(rx.try_recv().unwrap().request.instance_id, "i");
        assert_eq!(
            crate::stop_task(&state, "i", "run").unwrap(),
            crate::StopOutcome::Requested
        );
    }

    #[test]
    fn preparation_is_visible_and_cancellable_before_a_native_task_exists() {
        let state = std::sync::Arc::new(ObsycState::default());
        let events = crate::EventBus::new(8);
        crate::create_instance(&state, "i").unwrap();
        let run = crate::ActiveRun {
            id: "run".into(),
            trigger: crate::RunTrigger::Schedule,
            started_at: 42,
            policy: Some("daily".into()),
        };
        let permit = Reservation::acquire(&state, "i", run, &events).unwrap();
        let snapshot = crate::get_instance_state(&state, "i").unwrap();
        assert!(snapshot.is_running && matches!(snapshot.phase, crate::RunPhase::Preparing));
        assert_eq!(snapshot.active_run.unwrap().id, "run");
        assert!(crate::destroy_resource(&state, "i", None).is_err());
        assert!(crate::destroy_instance(&state, "i").is_err());
        assert_eq!(
            crate::stop_task(&state, "i", "old").unwrap(),
            crate::StopOutcome::NoLongerActive
        );
        permit.check().unwrap();
        let signal = state.preparation_signal("i", "run").unwrap();
        assert_eq!(
            crate::stop_task(&state, "i", "run").unwrap(),
            crate::StopOutcome::Requested
        );
        assert_eq!(
            crate::stop_task(&state, "i", "run").unwrap(),
            crate::StopOutcome::AlreadyStopping
        );
        assert!(signal.requested());
        assert!(permit.check().is_err());
        assert!(matches!(
            crate::get_instance_state(&state, "i").unwrap().phase,
            crate::RunPhase::Stopping
        ));
        drop(permit);
        assert!(matches!(
            crate::get_instance_state(&state, "i").unwrap().phase,
            crate::RunPhase::Idle
        ));
        assert!(try_begin_update_install(&state).unwrap());
    }

    #[test]
    fn connections_cannot_publish_after_replacement_stop_or_handover() {
        let state = std::sync::Arc::new(ObsycState::default());
        let events = crate::EventBus::new(8);
        crate::create_instance(&state, "i").unwrap();
        let mut stale = state
            .instances
            .lock()
            .unwrap()
            .get_mut("i")
            .unwrap()
            .begin_connection(None)
            .unwrap();
        for id in ["first", "second"] {
            let run = crate::ActiveRun {
                id: id.into(),
                trigger: crate::RunTrigger::Manual,
                started_at: 0,
                policy: None,
            };
            let _permit = Reservation::acquire(&state, "i", run, &events).unwrap();
            {
                let mut instances = state.instances.lock().unwrap();
                let runtime = instances.get_mut("i").unwrap();
                assert!(runtime.check_setup(None).is_err());
                assert!(runtime.check_setup(Some("foreign")).is_err());
                let older = runtime.begin_connection(Some(id)).unwrap();
                let latest = runtime.begin_connection(Some(id)).unwrap();
                assert!(runtime.finish_connection(&stale).is_err());
                assert!(runtime.finish_connection(&older).is_err());
                runtime.finish_connection(&latest).unwrap();
                stale = runtime.begin_connection(Some(id)).unwrap();
            }
            crate::stop_task(&state, "i", id).unwrap();
            assert!(state
                .instances
                .lock()
                .unwrap()
                .get_mut("i")
                .unwrap()
                .finish_connection(&stale)
                .is_err());
        }
    }

    #[test]
    fn scheduled_stop_respects_final_results_during_agent_cleanup() {
        use crate::StopOutcome::{NoLongerActive, Requested};
        let state = Arc::new(ObsycState::default());
        let events = crate::EventBus::new(8);
        for status in ["Succeeded", "Failed", "Running"] {
            let run = crate::ActiveRun {
                id: "current".into(),
                trigger: crate::RunTrigger::Schedule,
                started_at: 0,
                policy: Some("night".into()),
            };
            let permit = Reservation::acquire(&state, "a", run, &events).unwrap();
            {
                let mut instances = state.instances.lock().unwrap();
                let runtime = instances.get_mut("a").unwrap();
                runtime.task_run_state.overall_status = Some(status.into());
            }
            let outcome = crate::stop_scheduled_task(&state, "a", "current").unwrap();
            if status == "Running" {
                assert_eq!(outcome, Requested);
                assert!(permit.signal().requested());
            } else {
                assert_eq!(outcome, NoLongerActive);
                assert!(!permit.signal().requested());
                let snapshot = crate::get_instance_state(&state, "a").unwrap();
                assert_eq!(snapshot.task_run_state.overall_status.as_deref(), Some(status));
            }
        }
    }

    #[test]
    fn exploration_restart_only_stops_the_observed_running_assist() {
        use crate::StopOutcome::{NoLongerActive, Requested};
        let state = Arc::new(ObsycState::default());
        let events = crate::EventBus::new(8);
        for id in ["other", "obsyc-exploration"] {
            let run = crate::ActiveRun {
                id: "current".into(),
                trigger: crate::RunTrigger::Manual,
                started_at: 0,
                policy: None,
            };
            let permit = Reservation::acquire(&state, id, run, &events).unwrap();
            let restart = |run| {
                crate::request_stop(&state, id, run, crate::StopReason::ExplorationRestart).unwrap()
            };
            assert_eq!(restart("current"), NoLongerActive);
            let _pending = permit.listen().unwrap();
            assert_eq!(restart("stale"), NoLongerActive);
            if id == "other" {
                assert_eq!(restart("current"), NoLongerActive);
            }
            let set_status = |status: &str| {
                let mut instances = state.instances.lock().unwrap();
                let runtime = instances.get_mut(id).unwrap();
                runtime.task_run_state.overall_status = Some(status.into());
            };
            set_status("Failed");
            assert_eq!(restart("current"), NoLongerActive);
            set_status("Running");
            assert_eq!(restart("stale"), NoLongerActive);
            if id == "other" {
                assert_eq!(restart("current"), NoLongerActive);
            } else {
                assert_eq!(restart("current"), Requested);
                assert_eq!(permit.signal().reason(), Some(crate::StopReason::ExplorationRestart));
            }
        }
    }

    #[test]
    fn self_stop_only_accepts_a_task_owned_by_the_current_run() {
        let state = std::sync::Arc::new(ObsycState::default());
        let events = crate::EventBus::new(8);
        crate::create_instance(&state, "i").unwrap();
        for task in [41, 42] {
            let run = crate::ActiveRun {
                id: task.to_string(),
                trigger: crate::RunTrigger::Manual,
                started_at: 0,
                policy: None,
            };
            let permit = Reservation::acquire(&state, "i", run, &events).unwrap();
            let signal = state.preparation_signal("i", &task.to_string()).unwrap();
            state
                .instances
                .lock()
                .unwrap()
                .get_mut("i")
                .unwrap()
                .task_run_state
                .register(task, None);
            assert!(!crate::stop_from_action(&state, "i", task - 1, true));
            permit.check().unwrap();
            assert!(crate::stop_from_action(&state, "i", task, true));
            assert!(signal.requested() && signal.exit_requested());
        }
    }

    #[test]
    fn update_install_and_task_start_are_mutually_exclusive() {
        let state = ObsycState::default();
        let state = Arc::new(state);
        let events = crate::EventBus::new(8);
        let acquire = |id: &str| {
            Reservation::acquire(
                &state,
                id,
                crate::ActiveRun {
                    id: id.into(),
                    trigger: crate::RunTrigger::Manual,
                    started_at: 0,
                    policy: None,
                },
                &events,
            )
        };
        let first = acquire("a").unwrap();
        assert!(matches!(acquire("b"), Err(AdmissionError::Busy)));
        assert!(!state.instances.lock().unwrap().contains_key("b"));
        assert!(!try_begin_update_install(&state).unwrap());
        drop(first);
        assert!(try_begin_update_install(&state).unwrap());
        assert!(matches!(acquire("b"), Err(AdmissionError::Updating)));
        verify_update_restart(&state).unwrap();
        end_update_install(&state).unwrap();
        assert!(verify_update_restart(&state).is_err());
        drop(acquire("b").unwrap());
        state.runs.close();
        assert!(matches!(acquire("a"), Err(AdmissionError::Closing)));
    }

    #[test]
    fn begin_next_segment_resets_preparation_and_bumps_generation() {
        let state = Arc::new(ObsycState::default());
        let events = crate::EventBus::new(8);
        let run = crate::ActiveRun {
            id: "run-1".into(),
            trigger: crate::RunTrigger::Manual,
            started_at: 1,
            policy: None,
        };
        let permit = Reservation::acquire(&state, "i", run, &events).unwrap();
        let initial_gen = {
            let mut instances = state.instances.lock().unwrap();
            let rt = instances.get_mut("i").unwrap();
            rt.preparing = false;
            rt.record_submitted_task(
                101,
                "Obsyc_SixFishing",
                r#"{"Obsyc_SixFishing":{"custom_action_param":{"route_only":true}}}"#,
            );
            assert!(rt.segment_tasks.with_six_fishing(vec![101]).is_empty());
            rt.start_generation
        };
        permit.begin_next_segment().unwrap();
        {
            let instances = state.instances.lock().unwrap();
            let rt = instances.get("i").unwrap();
            assert!(rt.preparing);
            assert!(rt.connection.is_none());
            assert!(rt.segment_tasks.ids.is_empty());
            assert_eq!(rt.segment_tasks.with_six_fishing(vec![101]), [101]);
            assert_eq!(rt.start_generation, initial_gen.wrapping_add(1));
        }
        crate::stop_task(&state, "i", "run-1").unwrap();
        assert_eq!(
            permit.begin_next_segment().unwrap_err(),
            "MXU_PRE_ACTION_CANCELLED"
        );
    }

    #[test]
    fn finalize_incomplete_transitions_statuses_and_emits_completion_events() {
        for stopped in [false, true] {
            let state = Arc::new(ObsycState::default());
            let events = crate::EventBus::new(16);
            let mut rx = events.subscribe();
            let run = crate::ActiveRun {
                id: "run-fin".into(),
                trigger: crate::RunTrigger::Manual,
                started_at: 1,
                policy: None,
            };
            let permit = Reservation::acquire(&state, "i", run, &events).unwrap();
            {
                let mut instances = state.instances.lock().unwrap();
                let rt = instances.get_mut("i").unwrap();
                rt.remaining_segments = 2;
                rt.task_run_state
                    .statuses
                    .insert("t-done".into(), "succeeded".into());
                rt.task_run_state
                    .statuses
                    .insert("t-running".into(), "running".into());
                rt.task_run_state
                    .statuses
                    .insert("t-pending".into(), "pending".into());
                rt.task_run_state
                    .statuses
                    .insert("t-explicit".into(), "pending".into());
            }
            // Drain the initial "preparing" event.
            while rx.try_recv().is_ok() {}

            permit.finalize_incomplete(
                (!stopped).then_some("t-explicit"),
                stopped,
                &events,
            );

            {
                let instances = state.instances.lock().unwrap();
                let rt = instances.get("i").unwrap();
                assert_eq!(rt.remaining_segments, 0);
                assert!(!rt.preparing);
                assert_eq!(rt.task_run_state.overall_status.as_deref(), Some("Failed"));
                assert_eq!(
                    rt.task_run_state.statuses.get("t-done").map(String::as_str),
                    Some("succeeded")
                );
                assert_eq!(
                    rt.task_run_state
                        .statuses
                        .get("t-running")
                        .map(String::as_str),
                    Some("failed")
                );
                assert_eq!(
                    rt.task_run_state
                        .statuses
                        .get("t-pending")
                        .map(String::as_str),
                    Some(if stopped { "failed" } else { "idle" })
                );
                assert_eq!(
                    rt.task_run_state
                        .statuses
                        .get("t-explicit")
                        .map(String::as_str),
                    Some("failed")
                );
            }
            let mut kinds = Vec::new();
            while let Ok(evt) = rx.try_recv() {
                if let crate::CoreEvent::StateChanged { kind, .. } = evt {
                    kinds.push(kind);
                }
            }
            assert!(kinds.contains(&"task-progress".to_string()));
            assert!(kinds.contains(&"tasks-completed".to_string()));
        }
    }

    fn continuation_request() -> crate::TaskStart {
        crate::TaskStart {
            instance_id: "i".into(),
            tasks: vec![],
            agent_configs: None,
            cwd: String::new(),
            tcp_compat_mode: false,
            pi_envs: None,
            reset_state: false,
            controller_info: None,
            remaining_segments: 0,
            extra_pending_selected_ids: vec![],
            all_task_names: None,
        }
    }

    #[tokio::test]
    async fn only_an_explicit_reservation_stop_proves_a_continuation_was_cancelled() {
        for stopped in [false, true] {
            let state = Arc::new(ObsycState::default());
            let events = Arc::new(crate::EventBus::new(16));
            let run = crate::ActiveRun {
                id: "run-cont".into(),
                trigger: crate::RunTrigger::Manual,
                started_at: 1,
                policy: None,
            };
            let permit = Reservation::acquire(&state, "i", run, &events).unwrap();
            if stopped {
                crate::stop_task(&state, "i", "run-cont").unwrap();
            } else {
                // A stale setup yields the legacy cancellation text without a stop.
                state.instances.lock().unwrap().get_mut("i").unwrap().preparing = false;
            }
            let Err((returned, error)) =
                TaskGroup::submit_continuation(permit, events, continuation_request()).await
            else {
                panic!("invalid continuation started")
            };
            assert_eq!(returned.signal().requested(), stopped);
            if stopped {
                assert!(matches!(error, SubmissionError::CancelledBeforePost));
            } else {
                assert!(matches!(error, SubmissionError::Failed(s) if s == "MXU_PRE_ACTION_CANCELLED"));
            }
        }
    }

    #[tokio::test]
    async fn submit_continuation_failure_returns_reservation_and_keeps_admission_closed() {
        let state = Arc::new(ObsycState::default());
        let events = Arc::new(crate::EventBus::new(16));
        let run = crate::ActiveRun {
            id: "run-cont".into(),
            trigger: crate::RunTrigger::Manual,
            started_at: 1,
            policy: None,
        };
        let permit = Reservation::acquire(&state, "i", run, &events).unwrap();
        {
            let mut instances = state.instances.lock().unwrap();
            let rt = instances.get_mut("i").unwrap();
            rt.remaining_segments = 1;
            rt.task_run_state
                .statuses
                .insert("t-sg".into(), "running".into());
            rt.task_run_state
                .statuses
                .insert("t-after".into(), "pending".into());
        }
        // Resource/controller are missing, so start_tasks will fail inside submit_continuation.
        let request = continuation_request();
        let Err((returned_permit, err)) =
            TaskGroup::submit_continuation(permit, Arc::clone(&events), request).await
        else {
            panic!("expected continuation submission to fail without loaded resource");
        };
        assert!(matches!(err, SubmissionError::Failed(message) if !message.is_empty()));

        // Admission must remain closed while the caller holds the returned Reservation.
        let rival = Reservation::acquire(
            &state,
            "other",
            crate::ActiveRun {
                id: "rival".into(),
                trigger: crate::RunTrigger::Schedule,
                started_at: 2,
                policy: None,
            },
            &events,
        );
        assert!(matches!(rival, Err(AdmissionError::Busy)));
        {
            let instances = state.instances.lock().unwrap();
            let rt = instances.get("i").unwrap();
            assert_eq!(rt.remaining_segments, 0);
            assert_eq!(rt.task_run_state.overall_status.as_deref(), Some("Failed"));
            assert_eq!(
                rt.task_run_state.statuses.get("t-sg").map(String::as_str),
                Some("failed")
            );
            assert_eq!(
                rt.task_run_state.statuses.get("t-after").map(String::as_str),
                Some("idle")
            );
        }

        // Dropping the returned Reservation reopens admission.
        drop(returned_permit);
        let next = Reservation::acquire(
            &state,
            "other",
            crate::ActiveRun {
                id: "next".into(),
                trigger: crate::RunTrigger::Manual,
                started_at: 3,
                policy: None,
            },
            &events,
        );
        assert!(next.is_ok());
    }
}

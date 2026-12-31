//! Read-only fishing evidence for one host submission, across local journals.
use crate::ledger::Ledger::Fishing;
use crate::report_stats::{FishingReportStats, SessionStats};
use crate::sessions::fishing_run_active;
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

/// Return counts only when the journal can substantiate the report's scope.
/// Progress refers to one live session; a final report needs every requested job.
pub async fn fishing_report_totals(
    root: &Path,
    run: &str,
    tasks: &[i64],
    progress_mode: Option<&'static str>,
) -> Option<(u64, u64)> {
    fishing_report_stats(root, run, tasks, progress_mode)
        .await
        .map(|stats| stats.counts())
}

/// Read and aggregate only sessions verified by the host run and task identities.
pub async fn fishing_report_stats(
    root: &Path,
    run: &str,
    tasks: &[i64],
    progress_mode: Option<&'static str>,
) -> Option<FishingReportStats> {
    let root = root.to_owned();
    let run = run.to_owned();
    let tasks = tasks.iter().copied().collect();
    let read = tokio::task::spawn_blocking(move || read_stats(&root, &run, &tasks, progress_mode));
    tokio::time::timeout(std::time::Duration::from_secs(1), read)
        .await
        .ok()?
        .ok()?
}

fn acquire_shared_lock(lock: &std::fs::File) -> bool {
    const MAX_ATTEMPTS: usize = 8;
    const RETRY_DELAY: std::time::Duration = std::time::Duration::from_millis(25);
    for attempt in 0..MAX_ATTEMPTS {
        match lock.try_lock_shared() {
            Ok(()) => return true,
            Err(std::fs::TryLockError::WouldBlock) if attempt + 1 < MAX_ATTEMPTS => {
                std::thread::sleep(RETRY_DELAY);
            }
            Err(_) => return false,
        }
    }
    false
}

fn read_stats(
    root: &Path,
    run: &str,
    tasks: &BTreeSet<i64>,
    mode: Option<&str>,
) -> Option<FishingReportStats> {
    let lock = std::fs::File::open(Fishing.dir(root).join("store.lock")).ok()?;
    if !acquire_shared_lock(&lock) {
        return None;
    }
    let mut journals = Vec::new();
    for key in Fishing.keys(root) {
        let Ok(path) = Fishing.path(root, &key) else {
            continue;
        };
        let Ok(Some(doc)) = obsyc_storage::read_json(&path) else {
            continue;
        };
        if !Fishing.matches(&key, &doc["account_key"], &doc["scope"]) {
            continue;
        }
        journals.push(doc);
    }
    drop(lock);
    if mode.is_some() && !fishing_run_active(run) {
        return None;
    }
    report_stats(&journals, run, tasks, mode)
}

#[derive(Debug)]
struct Session<'a> {
    task: i64,
    mode: &'a str,
    status: &'a str,
    counts: (u64, u64),
    stats: SessionStats<'a>,
}

impl Session<'_> {
    fn agrees_with(&self, other: &Self) -> bool {
        self.task == other.task
            && self.mode == other.mode
            && self.status == other.status
            && self.counts == other.counts
    }
}

#[cfg(test)]
fn totals(
    journals: &[Value],
    run: &str,
    tasks: &BTreeSet<i64>,
    mode: Option<&str>,
) -> Option<(u64, u64)> {
    report_stats(journals, run, tasks, mode).map(|stats| stats.counts())
}

fn report_stats(
    journals: &[Value],
    run: &str,
    tasks: &BTreeSet<i64>,
    mode: Option<&str>,
) -> Option<FishingReportStats> {
    let mut sessions = BTreeMap::new();
    let mut matching_journals = BTreeSet::new();
    for (journal, doc) in journals.iter().enumerate() {
        if doc["schema_version"] != 1 {
            continue;
        }
        let Some(days) = doc.get("days").and_then(Value::as_object) else {
            continue;
        };
        for day in days.values() {
            for entry in day
                .get("sessions")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
            {
                let meta = &entry["meta"];
                let Some(task) = meta["obsyc_task_id"].as_i64() else {
                    continue;
                };
                if meta["obsyc_run_id"] != run || !tasks.contains(&task) {
                    continue;
                }
                matching_journals.insert(journal);
                let session = Session {
                    task,
                    mode: entry["mode"].as_str()?,
                    status: entry["status"].as_str()?,
                    stats: SessionStats::new(entry),
                    counts: (entry["casts"].as_u64()?, entry["catches"].as_u64()?),
                };
                let id = entry["session_id"].as_str().filter(|id| !id.is_empty())?;
                match sessions.entry(id) {
                    std::collections::btree_map::Entry::Vacant(slot) => {
                        slot.insert(session);
                    }
                    std::collections::btree_map::Entry::Occupied(mut slot) => {
                        if !slot.get().agrees_with(&session) {
                            return None;
                        }
                        slot.get_mut().stats.add_copy(entry);
                    }
                }
            }
        }
    }

    if let Some(mode) = mode {
        let mut live = sessions
            .values()
            .filter(|s| s.status == "running" && s.mode == mode);
        let found = live.next()?;
        return live
            .next()
            .is_none()
            .then(|| FishingReportStats::aggregate([(found.counts, &found.stats)]))?;
    }

    if sessions.is_empty() || sessions.values().map(|s| s.task).collect::<BTreeSet<_>>() != *tasks {
        return None;
    }
    if sessions
        .values()
        .any(|s| !matches!(s.status, "completed" | "stopped" | "interrupted" | "failed"))
    {
        return None;
    }
    let mut result = FishingReportStats::aggregate(sessions.values().map(|s| (s.counts, &s.stats)))?;
    // Migrated copies can substantiate counts, but a reason belongs to one final
    // session in one account. Never pick an owner by file order or wall time.
    if matching_journals.len() == 1 {
        result.set_final_reason(sessions.values().map(|s| &s.stats));
    }
    Some(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn row(run: &str, task: i64, id: &str, status: &str, casts: u64) -> Value {
        json!({
            "session_id": id, "status": status, "mode": "coastal",
            "started_at": "2026-12-15T02:00:00Z", "updated_at": "2026-12-15T02:04:00Z",
            "casts": casts, "catches": 1, "meta": {"obsyc_run_id": run, "obsyc_task_id": task},
        })
    }

    fn journal(sessions: Vec<Value>) -> Value {
        json!({"schema_version":1,"days":{"today":{"sessions":sessions}}})
    }

    #[test]
    fn report_evidence_needs_a_compatible_ledger_and_a_live_run_for_progress() {
        let root = crate::make_temp_root("report_identity");
        let tasks = BTreeSet::from([3]);
        let id = "report-owner";
        let dir = Fishing.dir(&root);
        let path = Fishing.path(&root, "CN:2").unwrap();
        std::fs::create_dir_all(dir.join("CN")).unwrap();
        std::fs::write(dir.join("store.lock"), []).unwrap();
        let active = crate::track_fishing_run(id);
        let progress = || read_stats(&root, id, &tasks, Some("coastal")).map(|s| s.counts());
        assert_eq!(progress(), None);
        let mut doc = journal(vec![row(id, 3, "own", "running", 5)]);
        for (owner, version) in [("CN:1", 1), ("CN:2", 2)] {
            doc["account_key"] = json!(owner);
            doc["schema_version"] = json!(version);
            std::fs::write(&path, doc.to_string()).unwrap();
            assert_eq!(progress(), None);
        }
        // An unrelated, misplaced copy must not hide the valid ledger either.
        let mut foreign = journal(vec![row(id, 3, "foreign", "running", 77)]);
        foreign["account_key"] = json!("CN:1");
        std::fs::write(Fishing.path(&root, "CN:3").unwrap(), foreign.to_string()).unwrap();
        doc["schema_version"] = json!(1);
        std::fs::write(&path, doc.to_string()).unwrap();
        assert_eq!(progress(), Some((5, 1)));
        drop(active);
        assert_eq!(progress(), None);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), doc.to_string());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn progress_uses_native_job_within_run_even_after_observer_restarts() {
        let mut legacy = row("run", 7, "legacy", "running", 50);
        legacy["meta"].as_object_mut().unwrap().remove("obsyc_run_id");
        let other_journal = journal(vec![
            row("other-instance", 7, "simultaneous", "running", 99),
            legacy,
        ]);
        let live = row("run", 7, "live", "running", 3);
        let journals = [
            other_journal,
            journal(vec![
                row("run", 8, "same-queue-retry", "running", 51),
                row("previous-run", 7, "earlier", "running", 52),
                live.clone(),
            ]),
            journal(vec![live]),
        ];
        let tasks = BTreeSet::from([7]);
        assert_eq!(
            totals(&journals, "run", &tasks, Some("coastal")),
            Some((3, 1))
        );
        assert_eq!(totals(&journals, "run", &tasks, Some("inland_lake")), None);
        assert_eq!(totals(&journals, "unknown", &tasks, Some("coastal")), None);
    }

    #[test]
    fn final_sums_owned_segments_once_and_omits_incomplete_totals() {
        let first = row("run", 7, "day-one", "completed", 3);
        let journals = [
            journal(vec![
                first.clone(),
                row("run", 7, "day-two", "stopped", 4),
                row("next-run", 7, "next", "completed", 90),
                row("run", 8, "second-job", "completed", 2),
                row("run", 99, "unrequested", "completed", 50),
            ]),
            journal(vec![first]),
        ];
        assert_eq!(
            totals(&journals, "run", &BTreeSet::from([7, 8]), None),
            Some((9, 3))
        );
        assert_eq!(
            totals(&journals, "run", &BTreeSet::from([7, 8, 9]), None),
            None
        );

        let mut conflicting = journals.to_vec();
        conflicting.push(journal(vec![row("run", 7, "day-one", "completed", 99)]));
        assert_eq!(
            totals(&conflicting, "run", &BTreeSet::from([7, 8]), None),
            None
        );
        let mut unfinished = journals.to_vec();
        unfinished.push(journal(vec![row("run", 7, "unfinished", "running", 1)]));
        assert_eq!(
            totals(&unfinished, "run", &BTreeSet::from([7, 8]), None),
            None
        );
    }

    #[test]
    fn cross_day_segments_are_counted_once_with_optional_field_coverage() {
        use crate::FishingMetric;
        let mut first = row("run", 7, "before-midnight", "completed", 3);
        first["escaped"] = json!(0);
        let mut second = row("run", 7, "after-midnight", "stopped", 4);
        second["timeouts"] = json!(2);
        let journals = [
            json!({
                "schema_version":1,"days":{
                    "2026-12-15":{"sessions":[first]},
                    "2026-12-16":{"sessions":[second]}
                }
            }),
            journal(vec![first]),
        ];
        let stats = report_stats(&journals, "run", &BTreeSet::from([7]), None).unwrap();
        assert_eq!(stats.counts(), (7, 2));
        assert_eq!(stats.sessions(), 2);
        assert_eq!(stats.metric(FishingMetric::Escaped), Some((0, 1)));
        assert_eq!(stats.metric(FishingMetric::Timeouts), Some((2, 1)));
    }

    #[test]
    fn only_a_settled_session_in_one_matching_journal_supplies_the_final_reason() {
        use crate::FishingStop;
        let mut early = row("run", 7, "a", "completed", 3);
        early["ended_at"] = json!("2026-12-15T02:03:00Z");
        early["stop_reason"] = json!("体力耗尽");
        let mut late = row("run", 7, "b", "completed", 4);
        late["ended_at"] = json!("2026-12-15T02:05:00Z");
        late["reason_code"] = json!("catch_limit");
        late["reason_value"] = json!(1);
        late["stop_reason"] = json!("private local diagnostic");
        let read = |journals: &[Value]| {
            report_stats(journals, "run", &BTreeSet::from([7]), None).unwrap()
        };
        let mut unrelated = early.clone();
        unrelated["meta"]["obsyc_run_id"] = json!("other-run");
        unrelated["ended_at"] = json!("2026-12-15T02:06:00Z");
        let owned = read(&[
            journal(vec![late.clone(), early.clone()]),
            journal(vec![unrelated]),
        ]);
        assert!(matches!(owned.stop(), Some(FishingStop::CatchLimit { count }) if count.get() == 1));
        let split = read(&[journal(vec![early.clone()]), journal(vec![late.clone()])]);
        assert_eq!(split.counts(), (7, 2));
        assert!(split.stop().is_none());
        late["status"] = json!("interrupted");
        assert!(read(&[journal(vec![early.clone(), late.clone()])]).stop().is_none());
        late["status"] = json!("completed");
        late.as_object_mut().unwrap().remove("reason_code");
        late["stop_reason"] = json!("手动停止");
        assert!(read(&[journal(vec![early, late])]).stop().is_none());
    }

    #[test]
    fn two_running_sessions_for_the_same_task_are_ambiguous() {
        let journals = [journal(vec![
            row("run", 7, "one", "running", 3),
            row("run", 7, "two", "running", 4),
        ])];
        assert!(report_stats(&journals, "run", &BTreeSet::from([7]), Some("coastal")).is_none());
    }

    #[test]
    fn conflicting_detail_does_not_discard_consistent_counts_or_other_fields() {
        use crate::FishingMetric;
        let mut first = row("run", 7, "one", "completed", 3);
        first["escaped"] = json!(2);
        first["timeouts"] = json!(0);
        let mut duplicate = first.clone();
        duplicate["escaped"] = json!(4);
        let journals = [journal(vec![first]), journal(vec![duplicate])];
        let stats = report_stats(&journals, "run", &BTreeSet::from([7]), None).unwrap();
        assert_eq!(
            totals(&journals, "run", &BTreeSet::from([7]), None),
            Some((3, 1))
        );
        assert_eq!(stats.metric(FishingMetric::Escaped), None);
        assert_eq!(stats.metric(FishingMetric::Timeouts), Some((0, 1)));
    }

    #[test]
    fn malformed_unrelated_journal_and_days_do_not_discard_valid_report() {
        let root = crate::make_temp_root("malformed_ledger");
        let dir = Fishing.dir(&root);
        std::fs::create_dir_all(dir.join("CN")).unwrap();
        std::fs::write(dir.join("store.lock"), []).unwrap();

        let corrupt_path = Fishing.path(&root, "CN:1").unwrap();
        std::fs::write(&corrupt_path, "{not-valid-json").unwrap();

        let bad_days_path = Fishing.path(&root, "CN:2").unwrap();
        std::fs::write(
            &bad_days_path,
            json!({"schema_version": 1, "account_key": "CN:2", "days": null}).to_string(),
        )
        .unwrap();

        let valid_path = Fishing.path(&root, "CN:3").unwrap();
        let mut valid_doc = journal(vec![row("run-ok", 9, "s1", "completed", 6)]);
        valid_doc["account_key"] = json!("CN:3");
        std::fs::write(&valid_path, valid_doc.to_string()).unwrap();

        let stats = read_stats(&root, "run-ok", &BTreeSet::from([9]), None).unwrap();
        assert_eq!(stats.counts(), (6, 1));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn shared_lock_retries_briefly_when_writer_releases_lock() {
        let root = crate::make_temp_root("lock_retry");
        let dir = Fishing.dir(&root);
        std::fs::create_dir_all(dir.join("CN")).unwrap();
        let lock_path = dir.join("store.lock");
        let writer = std::fs::File::create(&lock_path).unwrap();
        writer.lock().unwrap();

        let valid_path = Fishing.path(&root, "CN:1").unwrap();
        let mut valid_doc = journal(vec![row("run-lock", 4, "s1", "completed", 8)]);
        valid_doc["account_key"] = json!("CN:1");
        std::fs::write(&valid_path, valid_doc.to_string()).unwrap();

        let releaser = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(45));
            drop(writer);
        });
        let stats = read_stats(&root, "run-lock", &BTreeSet::from([4]), None).unwrap();
        releaser.join().unwrap();
        assert_eq!(stats.counts(), (8, 1));
        std::fs::remove_dir_all(root).unwrap();
    }
}

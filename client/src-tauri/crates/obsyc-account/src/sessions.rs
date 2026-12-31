use chrono::{DateTime, NaiveDateTime};
use serde_json::Value;
use std::collections::BTreeSet;
use std::sync::{LazyLock, Mutex};

// Desktop and daemon hold the exclusive configuration lease for their data
// directory. A run missing from this host's registry no longer owns a live
// session, including after a host crash and restart.
static ACTIVE_RUNS: LazyLock<Mutex<BTreeSet<String>>> =
    LazyLock::new(|| Mutex::new(BTreeSet::new()));

pub struct FishingRun(String);

/// Keep sessions for this host run live until its native group settles.
pub fn track_fishing_run(run: &str) -> FishingRun {
    ACTIVE_RUNS
        .lock()
        .unwrap_or_else(|err| err.into_inner())
        .insert(run.to_owned());
    FishingRun(run.to_owned())
}

impl Drop for FishingRun {
    fn drop(&mut self) {
        ACTIVE_RUNS
            .lock()
            .unwrap_or_else(|err| err.into_inner())
            .remove(&self.0);
    }
}

pub(crate) fn fishing_run_active(run: &str) -> bool {
    ACTIVE_RUNS
        .lock()
        .unwrap_or_else(|err| err.into_inner())
        .contains(run)
}

fn session_run(entry: &Value) -> Option<&str> {
    entry["meta"]["obsyc_run_id"]
        .as_str()
        .filter(|id| !id.is_empty())
}

fn parse_iso_millis(value: Option<&Value>) -> Option<i64> {
    let text = value?.as_str()?.trim();
    if text.is_empty() {
        return None;
    }
    if let Ok(dt) = DateTime::parse_from_rfc3339(text) {
        return Some(dt.timestamp_millis());
    }
    if let Ok(naive) = NaiveDateTime::parse_from_str(text, "%Y-%m-%dT%H:%M:%S%.f") {
        return Some(naive.and_utc().timestamp_millis());
    }
    None
}

/// Prefer the start timestamp, falling back to later lifecycle events.
fn session_timestamp(entry: &Value) -> Option<i64> {
    ["started_at", "updated_at", "ended_at"]
        .into_iter()
        .find_map(|field| parse_iso_millis(entry.get(field)))
}

/// Normalize owned sessions using the host lifecycle, and retain the newest
/// session for compatibility with unowned legacy and resident ledger entries.
pub(crate) fn normalize_stale_running_sessions(doc: &mut Value) {
    let Some(days) = doc.get_mut("days").and_then(Value::as_object_mut) else {
        return;
    };

    // Break timestamp ties by day and position. Only copy the winning key.
    let newest = days
        .iter()
        .filter_map(|(day, doc)| Some((day, doc.get("sessions")?.as_array()?)))
        .flat_map(|(day, sessions)| {
            sessions
                .iter()
                .enumerate()
                .filter(|(_, entry)| entry.is_object())
                .map(move |(idx, entry)| (session_timestamp(entry), day, idx))
        })
        .max();
    let newest = newest.map(|(_, day, idx)| (day.clone(), idx));
    let active = ACTIVE_RUNS
        .lock()
        .unwrap_or_else(|err| err.into_inner())
        .clone();

    for (day_key, day_doc) in days.iter_mut() {
        let Some(sessions) = day_doc.get_mut("sessions").and_then(Value::as_array_mut) else {
            continue;
        };
        for (idx, entry) in sessions.iter_mut().enumerate() {
            let live = match session_run(entry) {
                Some(run) => active.contains(run),
                None => newest
                    .as_ref()
                    .is_some_and(|(day, pos)| day == day_key && *pos == idx),
            };
            if live {
                continue;
            }
            let Some(obj) = entry.as_object_mut() else {
                continue;
            };
            if obj.get("status").and_then(Value::as_str) != Some("running") {
                continue;
            }
            obj.insert(
                "status".to_string(),
                Value::String("interrupted".to_string()),
            );
            let has_ended = obj
                .get("ended_at")
                .and_then(Value::as_str)
                .map(|s| !s.trim().is_empty())
                .unwrap_or(false);
            if !has_ended {
                let fallback = ["updated_at", "started_at"].iter().find_map(|field| {
                    obj.get(*field)
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_string)
                });
                if let Some(ts) = fallback {
                    obj.insert("ended_at".to_string(), Value::String(ts));
                }
            }
        }
    }
}

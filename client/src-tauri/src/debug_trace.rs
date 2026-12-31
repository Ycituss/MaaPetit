//! Bounded, process-local replay buffer. The task thread never waits on a webview.
use serde::Serialize;
use serde_json::{json, Value};
use std::{
    collections::VecDeque,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, LazyLock, Mutex,
    },
    time::{SystemTime, UNIX_EPOCH},
};

static ISLAND: AtomicBool = AtomicBool::new(false);
static TRACE: LazyLock<Mutex<Trace>> = LazyLock::new(Mutex::default);
const CAP: usize = 2048;
const BYTE_CAP: usize = 2 * 1024 * 1024;

#[derive(Default)]
struct Trace {
    next: u64,
    entries: VecDeque<(usize, Arc<Value>)>,
    bytes: usize,
    incidents: crate::debug_incidents::Capture,
}

impl Trace {
    fn append(&mut self, mut event: Value) {
        if !event.is_object() {
            return;
        }
        self.next += 1;
        event["cursor"] = self.next.into();
        event["at"] = json!(SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64);
        // Limit serialized payload, independent of the number of nested HUD fields.
        let mut size = serde_json::to_vec(&event).unwrap_or_default().len();
        if size > 16384 {
            let failure = crate::debug_incidents::is_failure(&event);
            let mut compact = json!({"cursor":self.next,"at":event["at"],"truncated":true,
                "level": if failure { "error" } else { "warning" }, "original_bytes":size});
            for key in [
                "instance", "source", "message", "error", "node", "action", "outcome",
            ] {
                if let Some(text) = event[key].as_str() {
                    compact[key] = text.chars().take(256).collect::<String>().into();
                }
            }
            for key in ["task_id", "node_id", "action_id", "code"] {
                if event[key].is_number() {
                    compact[key] = event[key].clone();
                }
            }
            event = compact;
            size = serde_json::to_vec(&event).unwrap_or_default().len();
        }
        while self.entries.len() >= CAP || self.bytes + size > BYTE_CAP {
            if let Some((old, _)) = self.entries.pop_front() {
                self.bytes -= old;
            } else {
                break;
            }
        }
        self.bytes += size;
        self.entries.push_back((size, Arc::new(event)));
        self.incidents.record(&self.entries);
    }

    fn read(&self, after: u64) -> Page {
        let base = self.next - self.entries.len() as u64;
        let start = after.clamp(base, self.next);
        let events: Vec<_> = self
            .entries
            .range((start - base) as usize..)
            .take(256)
            .map(|(_, event)| event.as_ref().clone())
            .collect();
        Page {
            cursor: start + events.len() as u64,
            missing: base.saturating_sub(after),
            events,
            oldest: base + 1,
            bytes: self.bytes,
        }
    }
}

#[derive(Serialize)]
pub(crate) struct Page {
    cursor: u64,
    missing: u64,
    events: Vec<Value>,
    oldest: u64,
    bytes: usize,
}

pub(crate) fn set_island(active: bool) {
    ISLAND.store(active, Ordering::Release);
}

pub(crate) fn clear() {
    let mut trace = TRACE.lock().unwrap();
    // Live readers retain their cursor across a manual clear.
    trace.entries.clear();
    trace.bytes = 0;
    trace.incidents = Default::default();
}

// Clone only the visible tail, never the entire diagnostic ring per frame.
#[cfg(windows)]
pub(crate) fn island_tail(limit: usize) -> (Vec<Arc<Value>>, usize) {
    let trace = TRACE.lock().unwrap();
    (trace.entries.iter().rev().take(limit.clamp(1,9)).map(|(_,event)| Arc::clone(event)).collect(),trace.entries.len())
}

pub(crate) fn snapshot() -> (Vec<Arc<Value>>, u64) {
    let trace = TRACE.lock().unwrap();
    (
        trace
            .entries
            .iter()
            .map(|(_, event)| Arc::clone(event))
            .collect(),
        trace.next.saturating_sub(trace.entries.len() as u64),
    )
}

pub(crate) fn island_visible() -> bool {
    ISLAND.load(Ordering::Acquire)
}

/// Filter the entire batch before truncating. A snapshot may share its
/// stdout batch with warnings, and even a malformed snapshot is private.
pub(crate) fn agent_entry(instance: &str, stream: &str, batch: &str) -> Option<Value> {
    const LABELS: &str = "__OBSYC_LABELS_V1__";
    let filtered;
    let line = if batch.contains(LABELS) {
        filtered = batch
            .lines()
            .filter(|line| !line.contains(LABELS))
            .collect::<Vec<_>>()
            .join("\n");
        if filtered.is_empty() {
            return None;
        }
        filtered.as_str()
    } else {
        batch
    };
    let mut chars = line.chars();
    let message: String = chars.by_ref().take(1600).collect();
    Some(json!({
        "instance": instance, "source": "Agent", "stream": stream,
        "message": message, "truncated": chars.next().is_some()
    }))
}

pub(crate) fn push(entry: Value) {
    TRACE.lock().unwrap().append(entry);
}

pub(crate) fn callback(instance: Option<&str>, message: &str, details: &str) {
    // Never copy callback payloads wholesale: they can include OCR, credentials and custom args.
    let data = serde_json::from_str::<Value>(details).unwrap_or_default();
    let mut event = json!({"source":"Obsyc", "instance":instance, "message":message});
    if message == "Tasker.Task.Failed" {
        event["level"] = json!("error");
    }
    for key in [
        "task_id",
        "node_id",
        "action_id",
        "reco_id",
        "recognition_id",
        "duration",
        "elapsed",
        "status",
        "code",
        "box",
        "score",
        "threshold",
        "cost",
        "controller_id",
    ] {
        if let Some(value) = data.get(key) {
            if value.is_number()
                || value.is_boolean()
                || value
                    .as_array()
                    .is_some_and(|a| a.len() == 4 && a.iter().all(Value::is_number))
            {
                event[key] = value.clone();
            }
        }
    }
    if let Some(error) = data["error"].as_str() {
        event["error"] = error.chars().take(1200).collect::<String>().into();
        if !error.is_empty() && message != "Node.Recognition.Failed" {
            event["level"] = json!("error");
        }
        event["truncated"] = json!(error.chars().count() > 1200);
    }
    for key in [
        "name",
        "entry",
        "node",
        "action",
        "recognition",
        "algorithm",
    ] {
        if let Some(value) = data[key].as_str() {
            event[key] = value.chars().take(160).collect::<String>().into();
        }
    }
    push(event);
}

#[tauri::command]
pub(crate) fn read_debug_trace(window: tauri::Window, after: u64) -> Result<Page, String> {
    if window.label() != "debug-overlay" {
        return Err("debug overlay only".into());
    }
    Ok(TRACE.lock().unwrap().read(after))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn label_snapshots_never_enter_trace_even_in_mixed_batches() {
        let mut trace = Trace::default();
        let private = "__OBSYC_LABELS_V1__";
        let only = format!("{private}null\r\n  {private}truncated\njoined{private}private-data");
        assert!(agent_entry("a", "stdout", &only).is_none());
        let batch = format!("before\r\n{private}{}\r\nafter\n{only}", "花".repeat(3000));
        trace.append(agent_entry("a", "mixed", &batch).unwrap());
        let page = trace.read(0);
        assert_eq!(page.events.len(), 1);
        assert_eq!(page.events[0]["message"], "before\nafter");
        assert_eq!(page.events[0]["truncated"], false);
        let long = agent_entry("a", "stderr", &"例".repeat(1601)).unwrap();
        assert_eq!(long["truncated"], true);
        assert_eq!(long["message"].as_str().unwrap().chars().count(), 1600);
    }

    #[test]
    fn payload_budget_evicts_long_events_before_count_limit() {
        let mut trace = Trace::default();
        for _ in 0..500 {
            trace.append(json!({"message":"x".repeat(8000)}));
        }
        assert!(trace.bytes <= BYTE_CAP);
        assert!(trace.read(0).missing > 0);
        trace.append(json!({"message":"x".repeat(20000)}));
        assert_eq!(trace.read(500).events[0]["truncated"], true);
        trace.append(
            json!({"instance":"a","task_id":9,"level":"error","message":"错".repeat(20000)}),
        );
        let page = trace.read(501);
        assert_eq!(page.events[0]["task_id"], 9);
        assert_eq!(page.events[0]["level"], "error");
    }

    #[test]
    fn cursor_reports_eviction_and_never_replays_a_page() {
        let mut trace = Trace::default();
        for n in 0..CAP + 3 {
            trace.append(json!({"n":n}));
        }
        let first = trace.read(0);
        assert_eq!(first.missing, 3);
        assert_eq!(first.events[0]["n"], 3);
        assert_eq!(first.events.len(), 256);
        let second = trace.read(first.cursor);
        assert_eq!(second.events[0]["n"], 259);
        assert_eq!(second.missing, 0);
        assert!(trace.read(trace.next).events.is_empty());
    }
}

//! A portable report never contains raw messages, user labels, paths or screenshots.
use crate::{debug_incidents, debug_trace};
use chrono::TimeZone;
use serde_json::{json, Value};
use std::{
    collections::HashMap,
    fs::File,
    io::{BufRead, BufReader, Read},
};

#[derive(Default)]
struct Report {
    rows: Vec<u8>,
    aliases: HashMap<String, usize>,
    count: usize,
    failures: String,
    incomplete: bool,
}

impl Report {
    fn push(&mut self, event: &Value, incident: usize) -> bool {
        if !event["at"].is_u64() || !event["cursor"].is_u64() {
            self.incomplete = true;
            return true;
        }
        let mut row = json!({"incident": incident});
        if let Some(id) = event["instance"].as_str() {
            let next = self.aliases.len() + 1;
            row["instance"] = json!(*self.aliases.entry(id.to_owned()).or_insert(next));
        }
        for key in [
            "at",
            "cursor",
            "task_id",
            "node_id",
            "action_id",
            "reco_id",
            "recognition_id",
            "elapsed_ms",
            "elapsed",
            "duration",
            "cost",
            "score",
            "threshold",
            "code",
            "status",
            "seq",
            "truncated",
        ] {
            let val = &event[key];
            if val.is_number() || val.is_boolean() {
                row[key] = val.clone();
            }
        }
        for (key, allowed) in [
            ("source", &["Obsyc", "HUD", "Agent", "Core", "ui"][..]),
            ("level", &["info", "debug", "warning", "error", "success"]),
            (
                "outcome",
                &[
                    "failed",
                    "completed",
                    "exception",
                    "timeout",
                    "network_failed",
                    "stopped",
                ],
            ),
        ] {
            if event[key].as_str().is_some_and(|v| allowed.contains(&v)) {
                row[key] = event[key].clone();
            }
        }
        if event["source"].is_null() {
            row["source"] = json!("HUD");
        }
        if event["source"] == "Core" {
            // Core state transitions carry no free text, only the structured kind.
            if let Some(kind) = event["message"].as_str() {
                if kind.len() <= 160
                    && !kind.is_empty()
                    && kind.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
                {
                    row["callback"] = json!(kind);
                }
            }
        }
        if event["source"] == "Obsyc" {
            if let Some(msg) = event["message"].as_str() {
                if msg.starts_with("Controller.") || msg.starts_with("Resource.") {
                    let structured = msg.len() <= 160
                        && msg.bytes().all(|b| b.is_ascii_alphabetic() || b == b'.');
                    if structured {
                        row["callback"] = json!(msg);
                    }
                }
                if let Some((stage, result)) = msg.rsplit_once('.') {
                    if matches!(
                        stage,
                        "Tasker.Task"
                            | "Node.Recognition"
                            | "Node.Action"
                            | "Node.PipelineNode"
                            | "Node.NextList"
                    ) && matches!(result, "Starting" | "Succeeded" | "Failed")
                    {
                        row["callback"] = json!(msg);
                    }
                }
            }
        }
        for key in ["entry", "node", "name", "action"] {
            if let Some(v) = event[key].as_str() {
                // Identifier-shaped names only: real Obsyc and custom action names
                // (digits, dots and dashes allowed) without spaces, paths or free text.
                if !v.is_empty()
                    && v.len() <= 160
                    && v.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
                {
                    row[key] = json!(v);
                }
            }
        }
        if event["error"].as_str().is_some_and(|v| !v.is_empty()) {
            row["has_error"] = json!(true);
        }
        if debug_incidents::is_failure(event) {
            row["failure"] = json!(true);
        }
        if row["failure"] == true {
            // Only a fixed category label leaves the machine, never the message.
            let reason = ["error", "message", "detail"]
                .iter()
                .filter_map(|key| event[*key].as_str())
                .collect::<Vec<_>>()
                .join(" ")
                .to_lowercase();
            for (category, patterns) in [
                ("timeout", &["timeout", "timed out", "超时"][..]),
                ("permission", &["permission denied", "access denied", "拒绝访问"]),
                ("network", &["connection refused", "network", "网络"]),
                ("missing_file", &["file not found", "no such file", "找不到文件"]),
                ("exception", &["traceback", "exception", "异常"]),
            ] {
                if patterns.iter().any(|p| reason.contains(p)) {
                    row["failure_category"] = json!(category);
                    break;
                }
            }
        }
        let start = self.rows.len();
        serde_json::to_writer(&mut self.rows, &row).expect("in-memory JSON");
        self.rows.push(b'\n');
        if self.rows.len() > 22_000_000 {
            self.rows.truncate(start);
            self.incomplete = true;
            return false;
        }
        if incident > 0 && row["failure"] == true && self.failures.len() < 100_000 {
            use std::fmt::Write as _;
            let time = row["at"]
                .as_u64()
                .map(|at| {
                    chrono::Local
                        .timestamp_millis_opt(at as i64)
                        .single()
                        .map(|dt| dt.format("%Y-%m-%d %H:%M:%S").to_string())
                        .unwrap_or_else(|| row["at"].to_string())
                })
                .unwrap_or_else(|| row["at"].to_string());
            let _ = writeln!(
                self.failures,
                "#{incident}  {time}  instance={}  task={}  cursor={}  {}  {}  {}",
                row["instance"],
                row["task_id"],
                row["cursor"],
                row["source"].as_str().unwrap_or("-"),
                ["node", "entry", "action", "callback"]
                    .iter()
                    .find_map(|key| row[*key].as_str())
                    .unwrap_or("-"),
                row["failure_category"]
                    .as_str()
                    .or(row["outcome"].as_str())
                    .unwrap_or("error")
            );
        }
        self.count += 1;
        true
    }

    fn incidents(&mut self, dir: &std::path::Path, at: u64) -> Result<(), String> {
        let files = debug_incidents::inventory(dir, at, false).map_err(|e| e.to_string())?;
        let mut remaining: usize = 64 * 1024 * 1024;
        for (i, (_, name)) in files.into_iter().enumerate() {
            let file = match File::open(dir.join(name)) {
                Ok(file) => file,
                Err(_) => {
                    self.incomplete = true;
                    continue;
                }
            };
            let mut reader = BufReader::new(file);
            let mut line = Vec::new();
            loop {
                line.clear();
                let n = reader
                    .by_ref()
                    .take(65537)
                    .read_until(b'\n', &mut line)
                    .map_err(|e| e.to_string())?;
                if n == 0 {
                    break;
                }
                if n > remaining {
                    self.incomplete = true;
                    return Ok(());
                }
                remaining -= n;
                if n > 65536 {
                    self.incomplete = true;
                    if !line.ends_with(b"\n") {
                        // Skip exactly to the end of this oversized line so the
                        // next valid event is still read, and charge its bytes.
                        loop {
                            let buf = reader.fill_buf().map_err(|e| e.to_string())?;
                            if buf.is_empty() {
                                break;
                            }
                            let (consumed, found_nl) = match buf.iter().position(|b| *b == b'\n') {
                                Some(pos) => (pos + 1, true),
                                None => (buf.len(), false),
                            };
                            reader.consume(consumed);
                            if consumed > remaining {
                                return Ok(());
                            }
                            remaining -= consumed;
                            if found_nl {
                                break;
                            }
                        }
                    }
                    continue;
                }
                match serde_json::from_slice(&line) {
                    Ok(e) => {
                        if !self.push(&e, i + 1) {
                            return Ok(());
                        }
                    }
                    Err(_) => self.incomplete = true,
                }
            }
        }
        Ok(())
    }
}

// Built in the desktop host only. The webview cannot supply archive contents.
pub(crate) fn diagnostics() -> (Vec<u8>, String) {
    let (events, gaps) = debug_trace::snapshot();
    let mut report = Report {
        incomplete: !debug_incidents::flush(),
        ..Report::default()
    };
    for event in &events {
        if !report.push(event, 0) {
            break;
        }
    }
    if let Some(dir) = debug_incidents::directory() {
        if report.incidents(dir, debug_incidents::now()).is_err() {
            report.incomplete = true;
        }
    }
    let description = format!(
        "Debug island: {} events, {} overwritten, incomplete={}\nincident=0: recent events. 1+: saved incidents (newest first), failure=true marks errors. at=Unix ms, instance=local alias. Raw messages and screenshots excluded.\nSaved failures (first 100 KB):\n{}",
        report.count, gaps, report.incomplete, report.failures
    );
    (report.rows, description)
}

#[tauri::command]
pub(crate) async fn export_debug_island(
    window: tauri::Window,
    selection: Option<Vec<Value>>,
    missing: Option<u64>,
) -> Result<String, String> {
    let events = match (window.label(), selection) {
        ("debug-overlay", Some(events)) => events,
        _ => return Err("Invalid island export scope".into()),
    };
    tauri::async_runtime::spawn_blocking(move || build_export(events, missing.unwrap_or_default()))
        .await
        .map_err(|e| e.to_string())?
}

pub(crate) fn build_export(events: Vec<Value>, gaps: u64) -> Result<String, String> {
    let mut report = Report::default();
    for e in &events {
        if !report.push(e, 0) {
            break;
        }
    }
    let manifest = format!("Obsyc debug island v1\nclient={}\nfiltered=true\nevents={}\ngaps={}\nincomplete={}\nincident=0: current selection or live buffer; 1+: saved incidents, newest first. Times are Unix milliseconds. Instance numbers are local aliases. Raw text and images excluded.\n",
            env!("CARGO_PKG_VERSION"), report.count, gaps, report.incomplete);
    let path = obsyc_core::export_island_report(&report.rows, &manifest)?;
    let _ = tauri_plugin_opener::reveal_item_in_dir(&path);
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn portable_events_exclude_user_content() {
        let mut report = Report::default();
        let e = json!({"cursor":1,"at":50,"instance":"private","source":"Obsyc","task_id":7,
            "error":"private","message":"Tasker.Task.Failed","node":"Obsyc_CoastalFishing",
            "detail":"private","uid":234,"code":"private"});
        report.push(&e, 0);
        let row: Value = serde_json::from_slice(&report.rows).unwrap();
        assert!(!row.to_string().contains("private"));
        assert_eq!(row["callback"], "Tasker.Task.Failed");
        assert_eq!(row["instance"], 1);
        assert_eq!(row["task_id"], 7);
        assert!(row.get("uid").is_none());
    }
    #[test]
    fn export_ignores_expired_and_unrelated_files() {
        let dir = tempfile::tempdir().unwrap();
        for name in [
            "incident-1-2-3.jsonl",
            "incident-9999-2-3.jsonl",
            "other.jsonl",
        ] {
            std::fs::write(dir.path().join(name), b"{\"cursor\":1,\"at\":1}\n").unwrap();
        }
        let mut report = Report::default();
        report.incidents(dir.path(), 86_400_001).unwrap();
        assert_eq!(report.count, 1);
    }
    #[test]
    fn oversized_line_skips_cleanly_to_next_valid_event() {
        let dir = tempfile::tempdir().unwrap();
        let padding = "x".repeat(70_000);
        let content = format!(
            "{{\"cursor\":1,\"at\":1,\"detail\":\"{padding}\"}}\n{{\"cursor\":2,\"at\":2,\"source\":\"Core\",\"message\":\"StateChanged\"}}\n"
        );
        std::fs::write(dir.path().join("incident-9999-2-3.jsonl"), content).unwrap();
        let mut report = Report::default();
        report.incidents(dir.path(), 86_400_001).unwrap();
        assert!(report.incomplete);
        assert_eq!(report.count, 1);
        let row: Value = serde_json::from_slice(&report.rows).unwrap();
        assert_eq!(row["cursor"], 2);
        assert_eq!(row["callback"], "StateChanged");
    }

    #[test]
    fn saved_failures_summary_only_includes_saved_incidents() {
        let mut report = Report::default();
        let fail = json!({"cursor":1,"at":50,"instance":"a","source":"Obsyc","message":"Tasker.Task.Failed","error":"timeout"});
        assert!(report.push(&fail, 0));
        assert!(report.failures.is_empty());
        assert!(report.push(&fail, 1));
        assert!(report.failures.starts_with("#1  "));
    }
}

//! Local 06:00-game-day resident harvest statistics (赶海 / 捕虫) reader and management commands.
use std::collections::BTreeSet;
use std::path::Path;

use chrono::{DateTime, Local, SecondsFormat};
use serde_json::{json, Value};

use super::account_rules::multi_account_stats_enabled_in;
use super::ledger::{account_summary, stats_response, Ledger::Harvest};
use super::sessions::normalize_stale_running_sessions;
use obsyc_storage::{get_app_data_dir, read_json, read_json_with};

const VALID_KINDS: [&str; 2] = ["shore", "insect"];

fn empty_kind_ledger() -> Value {
    json!({
        "totals": {
            "first_recorded_at": Value::Null,
            "active_days": 0,
            "total_sessions": 0,
            "completed_sessions": 0,
            "total_catches": 0,
            "total_gold_rarity_catches": 0,
            "total_purple_catches": 0,
            "total_radiant_catches": 0,
            "total_new_catches": 0,
            "total_unidentified_catches": 0,
            "total_duration_secs": 0,
            "best_catches_per_hour": 0.0,
            "species": {},
        },
        "days": {},
    })
}

fn empty_stats(key: &str) -> Value {
    json!({
        "schema_version": 1,
        "scope": "harvest_stats",
        "account_key": key,
        "updated_at": Value::Null,
        "kinds": {
            "shore": empty_kind_ledger(),
            "insect": empty_kind_ledger(),
        },
    })
}

fn normalize_doc(mut doc: Value, key: &str) -> Value {
    if !Harvest.supports(&doc, key) {
        return empty_stats(key);
    }
    doc["account_key"] = json!(key);
    if let Some(kinds) = doc["kinds"].as_object_mut() {
        for kind in VALID_KINDS {
            let needs_init = kinds
                .get(kind)
                .map(|v| !v.is_object() || !v["days"].is_object())
                .unwrap_or(true);
            if needs_init {
                kinds.insert(kind.to_string(), empty_kind_ledger());
            } else if let Some(kind_doc) = kinds.get_mut(kind) {
                normalize_stale_running_sessions(kind_doc);
            }
        }
    }
    doc
}

fn read_stats_file(path: &Path, key: &str) -> Result<Value, String> {
    let Some(doc) = read_json(path).map_err(|error| Harvest.unread(error))? else {
        return Ok(empty_stats(key));
    };
    Ok(normalize_doc(doc, key))
}

fn count_kind_days(doc: &Value, kind: &str) -> usize {
    doc["kinds"][kind]["days"]
        .as_object()
        .map(|d| d.len())
        .unwrap_or(0)
}

fn count_union_days(doc: &Value) -> usize {
    let mut days = BTreeSet::new();
    for kind in VALID_KINDS {
        if let Some(obj) = doc["kinds"][kind]["days"].as_object() {
            for k in obj.keys() {
                days.insert(k.as_str());
            }
        }
    }
    days.len()
}

pub fn build_harvest_stats_response_in(
    root: &Path,
    account_key: Option<String>,
) -> Result<Value, String> {
    Harvest.response(root, account_key, read_stats_file, |path, key, loaded| {
        let summary = |doc: &Value| {
            let mut row = account_summary(key, count_union_days(doc), &doc["updated_at"]);
            row["shore_days_count"] = json!(count_kind_days(doc, "shore"));
            row["insect_days_count"] = json!(count_kind_days(doc, "insect"));
            row
        };
        Ok(match loaded {
            Some(doc) => summary(doc),
            None => summary(&read_stats_file(path, key)?),
        })
    })
}

/// A cached key is a hint only. Never accept a different run or session.
pub fn island_harvest_session(
    preferred: Option<&str>,
    scene: &str,
    day: &str,
    run: &str,
    id: &str,
) -> Result<Option<(String, Value)>, String> {
    let root = get_app_data_dir()?;
    island_session_in(&root, preferred, scene, day, run, id)
}

fn island_session_in(
    root: &Path,
    preferred: Option<&str>,
    scene: &str,
    day: &str,
    run: &str,
    id: &str,
) -> Result<Option<(String, Value)>, String> {
    let locate = |key: &str| -> Result<_, String> {
        let doc = read_stats_file(&Harvest.path(root, key)?, key)?;
        Ok(doc["kinds"][scene]["days"][day]["sessions"]
            .as_array()
            .into_iter()
            .flatten()
            .rev()
            .find(|row| row["meta"]["obsyc_run_id"] == run && row["session_id"] == id)
            .map(|row| (key.to_owned(), row.clone())))
    };
    if !multi_account_stats_enabled_in(root) {
        return locate("default");
    }
    // A broken ledger must not hide a match in another account, or masquerade as deletion.
    let mut failure = None;
    let others = std::iter::once_with(|| Harvest.keys(root)).flatten();
    for key in preferred.map(str::to_owned).into_iter().chain(others.filter(|k| Some(k.as_str()) != preferred)) {
        match locate(&key) {
            Ok(Some(row)) => return Ok(Some(row)),
            Ok(None) => {}
            Err(error) => failure = Some(error),
        }
    }
    failure.map_or(Ok(None), Err)
}

pub fn build_harvest_stats_response(account_key: Option<String>) -> Result<Value, String> {
    let root = get_app_data_dir()?;
    build_harvest_stats_response_in(&root, account_key)
}

#[derive(serde::Deserialize)]
struct HarvestLedgerSummary {
    schema_version: u64,
    #[serde(default)]
    account_key: Value,
    #[serde(default)]
    scope: Value,
    #[serde(default)]
    updated_at: Value,
}

/// Newest first, read-only. Mirrors `island_fishing_keys` for auto-beachcombing island reads.
pub fn island_harvest_keys() -> Result<Vec<String>, String> {
    island_harvest_keys_in(&get_app_data_dir()?)
}

fn island_harvest_keys_in(root: &Path) -> Result<Vec<String>, String> {
    if !multi_account_stats_enabled_in(root) {
        return Ok(vec!["default".into()]);
    }
    let mut entries = Vec::new();
    for key in Harvest.keys(root) {
        let path = Harvest.path(root, &key)?;
        let stamp = match read_json_with(&path, |text| {
            serde_json::from_str::<HarvestLedgerSummary>(text)
        }) {
            Ok(Some(header))
                if header.schema_version == 1
                    && Harvest.matches(&key, &header.account_key, &header.scope) =>
            {
                header
                    .updated_at
                    .as_str()
                    .and_then(|s| DateTime::parse_from_rfc3339(s).ok())
            }
            Ok(None) if key == "default" => None,
            _ => continue,
        };
        entries.push((std::cmp::Reverse(stamp), key == "default", key));
    }
    entries.sort();
    Ok(entries.into_iter().map(|(_, _, key)| key).collect())
}

fn build_harvest_stats_readonly_in_root(root: &Path, account_key: &str) -> Result<Value, String> {
    let key = account_key.trim();
    let path = Harvest.path(root, key)?;
    let doc = read_stats_file(&path, key)?;
    let active_key = read_json(&root.join("config/accounts/index.json"))
        .ok()
        .flatten()
        .and_then(|index| {
            index["active_game_account"]
                .as_str()
                .map(str::to_string)
        });
    let visible = key == "default" || path.is_file() || active_key.as_deref() == Some(key);
    let accounts = if visible {
        let mut row = account_summary(key, count_union_days(&doc), &doc["updated_at"]);
        row["shore_days_count"] = json!(count_kind_days(&doc, "shore"));
        row["insect_days_count"] = json!(count_kind_days(&doc, "insect"));
        vec![row]
    } else {
        Vec::new()
    };
    Ok(stats_response(
        key,
        multi_account_stats_enabled_in(root),
        accounts,
        doc,
    ))
}

pub fn build_harvest_stats_readonly(account_key: &str) -> Result<Value, String> {
    let root = get_app_data_dir()?;
    build_harvest_stats_readonly_in_root(&root, account_key)
}

pub fn clear_harvest_stats_file_in(
    root: &Path,
    account_key: Option<String>,
    kind: Option<String>,
) -> Result<Value, String> {
    let normalized_kind = match kind.as_deref().map(str::trim).filter(|k| !k.is_empty()) {
        None => None,
        Some(k) if VALID_KINDS.contains(&k) => Some(k.to_string()),
        Some(_) => return Err("无效的收获统计分类。".into()),
    };

    let selected = Harvest.clear(root, account_key, |key, current| {
        let Some(target_kind) = normalized_kind else {
            return empty_stats(key);
        };
        // Preserve the sibling exactly as recorded, without persisting the
        // reader's inferred status for sessions whose host is no longer live.
        let mut doc = current.unwrap_or_else(|| empty_stats(key));
        doc["kinds"][target_kind] = empty_kind_ledger();
        doc["updated_at"] = Value::String(Local::now().to_rfc3339_opts(SecondsFormat::Secs, false));
        doc
    })?;
    build_harvest_stats_response_in(root, Some(selected))
}

pub fn clear_harvest_stats_file(
    account_key: Option<String>,
    kind: Option<String>,
) -> Result<Value, String> {
    let root = get_app_data_dir()?;
    clear_harvest_stats_file_in(&root, account_key, kind)
}

/// 获取本地常驻收获统计数据的核心实现（不依赖 Tauri）。
pub async fn get_harvest_stats(account_key: Option<String>) -> Result<Value, String> {
    tokio::task::spawn_blocking(move || build_harvest_stats_response(account_key))
        .await
        .map_err(|error| error.to_string())?
}

/// 清空指定账号常驻收获统计并通过事件总线广播变更的核心实现（不依赖 Tauri）。
pub async fn clear_harvest_stats(
    on_change: impl FnOnce(),
    account_key: Option<String>,
    kind: Option<String>,
) -> Result<Value, String> {
    let result = tokio::task::spawn_blocking(move || clear_harvest_stats_file(account_key, kind))
        .await
        .map_err(|error| error.to_string())??;
    on_change();
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::make_temp_root;

    #[test]
    fn island_only_returns_the_requested_session_in_the_current_scope() {
        let root = make_temp_root("island-harvest");
        std::fs::create_dir_all(Harvest.dir(&root).join("CN")).unwrap();
        let row = |run: &str, id: &str| json!({"meta":{"obsyc_run_id":run}, "session_id":id});
        let doc = |key: &str, rows: Vec<Value>| {
            json!({
                "schema_version":1, "account_key":key,
                "kinds":{"shore":{"days":{"today":{"sessions":rows}}}}
            })
            .to_string()
        };
        let target = row("run", "id");
        let original = doc("CN:33", vec![target.clone(), row("run", "other")]);
        for (key, body) in [
            ("CN:11", doc("CN:11", vec![row("other", "id")])),
            ("CN:22", doc("CN:11", vec![target.clone()])),
            ("CN:33", original.clone()),
        ] {
            std::fs::write(Harvest.path(&root, key).unwrap(), body).unwrap();
        }
        let lookup = |key| island_session_in(&root, Some(key), "shore", "today", "run", "id");
        assert_eq!(lookup("CN:11").unwrap(), Some(("CN:33".into(), target.clone())));
        assert_eq!(lookup("CN:33").unwrap(), Some(("CN:33".into(), target)));
        assert_eq!(
            std::fs::read_to_string(Harvest.path(&root, "CN:33").unwrap()).unwrap(),
            original
        );
        std::fs::write(
            root.join("config/mxu-Obsyc.json"),
            r#"{"settings":{"multiAccountStats":false}}"#,
        )
        .unwrap();
        assert_eq!(lookup("CN:33").unwrap(), None);
        let path = Harvest.path(&root, "default").unwrap();
        std::fs::write(&path, "{").unwrap();
        assert!(lookup("CN:33").is_err());
        std::fs::write(&path, doc("default", vec![row("run", "id")])).unwrap();
        assert_eq!(lookup("CN:33").unwrap().unwrap().0, "default");
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn empty_response_defaults_cleanly() {
        let root = make_temp_root("empty");
        let res = build_harvest_stats_response_in(&root, None).unwrap();
        assert_eq!(res["selected_key"], "default");
        assert!(res["stats"]["kinds"]["shore"]["days"].is_object());
        assert!(res["stats"]["kinds"]["insect"]["days"].is_object());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn switching_to_missing_or_incompatible_accounts_never_relabels_or_overwrites_data() {
        let root = make_temp_root("harvest_accounts");
        let dir = Harvest.dir(&root).join("CN");
        std::fs::create_dir_all(&dir).unwrap();
        let mut doc = empty_stats("CN:1");
        doc["kinds"]["shore"]["days"]["today"] = json!({});
        std::fs::write(dir.join("1.json"), doc.to_string()).unwrap();
        let path = dir.join("2.json");
        let read = || build_harvest_stats_response_in(&root, Some("CN:2".into())).unwrap();
        let absent = read();
        assert_eq!(absent["selected_key"], "CN:2");
        assert_eq!(absent["stats"], empty_stats("CN:2"));
        assert_eq!(absent["accounts"][0]["shore_days_count"], 1);
        assert!(!path.exists());
        for (key, version, scope) in [
            ("CN:1", 1, "harvest_stats"),
            ("CN:2", 2, "harvest_stats"),
            ("CN:2", 1, "fishing_stats"),
        ] {
            doc["account_key"] = json!(key);
            doc["schema_version"] = json!(version);
            doc["scope"] = json!(scope);
            let bytes = doc.to_string();
            std::fs::write(&path, &bytes).unwrap();
            let other = read();
            assert_eq!(other["stats"], empty_stats("CN:2"));
            assert_eq!(other["accounts"][1]["days_count"], 0);
            assert!(
                clear_harvest_stats_file_in(&root, Some("CN:2".into()), Some("insect".into()))
                    .is_err()
            );
            assert_eq!(std::fs::read_to_string(&path).unwrap(), bytes);
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn clear_single_kind_preserves_sibling_kind_and_refreshes_updated_at() {
        let root = make_temp_root("clear_single");
        let cn_path = root.join("config/harvest_stats/CN/100000001.json");
        std::fs::create_dir_all(cn_path.parent().unwrap()).unwrap();
        let old_ts = "2020-01-01T08:00:00+08:00";
        let mut sample = json!({
            "schema_version": 1,
            "scope": "harvest_stats",
            "account_key": "CN:100000001",
            "updated_at": old_ts,
            "kinds": {
                "shore": {
                    "totals": { "total_catches": 3, "species": { "草莓蟹": { "count": 3 } } },
                    "days": { "2026-12-13": { "summary": { "catches": 3 }, "species": { "草莓蟹": 3 }, "sessions": [] } }
                },
                "insect": {
                    "totals": { "total_catches": 2, "species": { "独角仙": { "count": 2 } } },
                    "days": { "2026-12-13": { "summary": { "catches": 2 }, "species": { "独角仙": 2 }, "sessions": [] } }
                }
            }
        });
        sample["kinds"]["insect"]["days"]["2026-12-13"]["sessions"] = json!([
            {"status":"running","meta":{"obsyc_run_id":"previous-host"}}
        ]);
        std::fs::write(&cn_path, serde_json::to_vec_pretty(&sample).unwrap()).unwrap();

        let after =
            clear_harvest_stats_file_in(&root, Some("CN:100000001".into()), Some("shore".into()))
                .unwrap();
        assert_eq!(
            after["stats"]["kinds"]["shore"]["totals"]["total_catches"],
            0
        );
        assert_eq!(
            after["stats"]["kinds"]["insect"]["totals"]["total_catches"],
            2
        );
        let stored = read_json(&cn_path).unwrap().unwrap();
        assert_eq!(stored["kinds"]["insect"], sample["kinds"]["insect"]);
        assert_eq!(
            after["stats"]["kinds"]["insect"]["days"]["2026-12-13"]["sessions"][0]["status"],
            "interrupted"
        );
        let new_ts = after["stats"]["updated_at"].as_str().unwrap_or("");
        assert!(!new_ts.is_empty());
        assert_ne!(new_ts, old_ts);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn concurrent_harvest_runs_keep_their_own_status_and_revision() {
        let first = crate::track_fishing_run("harvest-a");
        let _second = crate::track_fishing_run("harvest-b");
        let doc = json!({
            "schema_version": 1,
            "kinds": {"shore": {"days": {"2026-12-13": {"sessions": [
                {"status": "running", "revision": 5, "meta": {"obsyc_run_id": "harvest-a"}},
                {"status": "running", "revision": 2, "meta": {"obsyc_run_id": "harvest-b"}}
            ]}}}}
        });
        let path = "/kinds/shore/days/2026-12-13/sessions";
        let live = normalize_doc(doc.clone(), "default");
        let entries = live.pointer(path).unwrap();
        assert_eq!(entries[0]["status"], "running");
        assert_eq!(entries[1]["status"], "running");
        drop(first);
        let after = normalize_doc(doc, "default");
        let entries = after.pointer(path).unwrap();
        assert_eq!(entries[0]["status"], "interrupted");
        assert_eq!(entries[0]["revision"], 5);
        assert_eq!(entries[1]["status"], "running");
        assert_eq!(entries[1]["revision"], 2);
    }

    #[test]
    fn normalizes_stale_running_sessions_independently_per_kind() {
        let root = make_temp_root("stale_running");
        let cn_path = root.join("config/harvest_stats/CN/100000001.json");
        std::fs::create_dir_all(cn_path.parent().unwrap()).unwrap();
        let sample = json!({
            "schema_version": 1,
            "scope": "harvest_stats",
            "account_key": "CN:100000001",
            "updated_at": "2026-12-13T12:30:00+08:00",
            "kinds": {
                "shore": {
                    "totals": { "total_catches": 4, "species": {} },
                    "days": {
                        "2026-12-12": {
                            "sessions": [
                                {
                                    "session_id": "shore-old",
                                    "started_at": "2026-12-12T20:00:00+08:00",
                                    "updated_at": "2026-12-12T20:15:00+08:00",
                                    "ended_at": null,
                                    "status": "running"
                                }
                            ]
                        },
                        "2026-12-13": {
                            "sessions": [
                                {
                                    "session_id": "shore-new",
                                    "started_at": "2026-12-13T10:00:00+08:00",
                                    "ended_at": "2026-12-13T10:30:00+08:00",
                                    "status": "completed"
                                }
                            ]
                        }
                    }
                },
                "insect": {
                    "totals": { "total_catches": 2, "species": {} },
                    "days": {
                        "2026-12-13": {
                            "sessions": [
                                {
                                    "session_id": "insect-1",
                                    "started_at": "2026-12-13T09:00:00+08:00",
                                    "updated_at": "2026-12-13T09:20:00+08:00",
                                    "ended_at": null,
                                    "status": "running"
                                },
                                {
                                    "session_id": "insect-2",
                                    "started_at": "2026-12-13T12:00:00+08:00",
                                    "updated_at": "2026-12-13T12:10:00+08:00",
                                    "ended_at": null,
                                    "status": "running"
                                }
                            ]
                        }
                    }
                }
            }
        });
        std::fs::write(&cn_path, serde_json::to_vec_pretty(&sample).unwrap()).unwrap();

        let res = build_harvest_stats_response_in(&root, Some("CN:100000001".into())).unwrap();
        let shore_old = &res["stats"]["kinds"]["shore"]["days"]["2026-12-12"]["sessions"][0];
        let shore_new = &res["stats"]["kinds"]["shore"]["days"]["2026-12-13"]["sessions"][0];
        assert_eq!(shore_old["status"], "interrupted");
        assert_eq!(shore_old["ended_at"], "2026-12-12T20:15:00+08:00");
        assert_eq!(shore_new["status"], "completed");

        let insect_sessions = res["stats"]["kinds"]["insect"]["days"]["2026-12-13"]["sessions"]
            .as_array()
            .unwrap();
        assert_eq!(insect_sessions[0]["status"], "interrupted");
        assert_eq!(insect_sessions[0]["ended_at"], "2026-12-13T09:20:00+08:00");
        assert_eq!(insect_sessions[1]["status"], "running");
        assert!(insect_sessions[1]["ended_at"].is_null());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn single_account_mode_defaults_harvest_to_default_and_exposes_legacy_uid() {
        let root = make_temp_root("single_account_harvest");
        let cn_dir = root.join("config/harvest_stats/CN");
        std::fs::create_dir_all(&cn_dir).unwrap();
        std::fs::write(
            cn_dir.join("100000001.json"),
            r#"{"schema_version":1,"kinds":{"shore":{"days":{}},"insect":{"days":{}}}}"#,
        )
        .unwrap();
        std::fs::write(
            root.join("config/mxu-Obsyc.json"),
            r#"{"settings":{"multiAccountStats":false}}"#,
        )
        .unwrap();

        let res = build_harvest_stats_response_in(&root, None).unwrap();
        assert_eq!(res["multi_account_enabled"], false);
        assert_eq!(res["selected_key"], "default");
        let keys: Vec<&str> = res["accounts"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|item| item["key"].as_str())
            .collect();
        assert!(keys.contains(&"default"));
        assert!(keys.contains(&"CN:100000001"));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn island_harvest_keys_and_readonly_sort_newest_without_modifying_files() {
        let root = make_temp_root("island-harvest-readonly");
        assert_eq!(island_harvest_keys_in(&root).unwrap(), ["default"]);
        std::fs::create_dir_all(Harvest.dir(&root).join("CN")).unwrap();
        let path = Harvest.path(&root, "default").unwrap();
        let original = r#"{"schema_version":1,"scope":"harvest_stats","updated_at":"2026-12-21T14:00:00+08:00","kinds":{"shore":{"days":{}},"insect":{"days":{}}}}"#;
        std::fs::write(&path, original).unwrap();
        for (key, owner, hour) in [
            ("CN:11", "CN:11", 12),
            ("CN:22", "CN:22", 16),
            ("CN:33", "CN:11", 18),
        ] {
            let doc = json!({
                "schema_version": 1,
                "scope": "harvest_stats",
                "account_key": owner,
                "updated_at": format!("2026-12-21T{hour}:00:00+08:00"),
                "kinds": {"shore": {"days": {}}, "insect": {"days": {}}}
            });
            std::fs::write(Harvest.path(&root, key).unwrap(), doc.to_string()).unwrap();
        }
        assert_eq!(
            island_harvest_keys_in(&root).unwrap(),
            ["CN:22", "default", "CN:11"]
        );
        let readonly = build_harvest_stats_readonly_in_root(&root, "CN:22").unwrap();
        assert_eq!(readonly["selected_key"], "CN:22");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), original);
        std::fs::write(
            root.join("config/mxu-Obsyc.json"),
            r#"{"settings":{"multiAccountStats":false}}"#,
        )
        .unwrap();
        assert_eq!(island_harvest_keys_in(&root).unwrap(), ["default"]);
        let _ = std::fs::remove_dir_all(&root);
    }
}

//! Coordinate account deletion and refresh both ledger views after releasing file locks.
use super::account_rules::{account_uid, unread};
use super::ledger::Ledger;
use obsyc_storage::{get_app_data_dir, read_json, write_atomic};
use serde_json::{json, Value};
use std::path::Path;

/// Expose only the active account's daily entries, never plans or portrait data.
fn current_neighbor_uid(config: &Path) -> Result<String, String> {
    let state = read_json(&config.join("account_state.json"))?.unwrap_or_default();
    Ok(match &state["current_uid"] {
        Value::String(s) if !s.is_empty() => s.clone(),
        Value::Number(n) => n.to_string(),
        _ => "default".into(),
    })
}

fn neighbor_snapshot(store: &Value, uid: &str) -> Value {
    use std::hash::{DefaultHasher, Hash, Hasher};
    let mut days = store[uid]["days"].clone();
    if !days.is_object() {
        days = json!({});
    }
    let mut revision = DefaultHasher::new();
    uid.hash(&mut revision);
    days.to_string().hash(&mut revision);
    json!({"days": days, "revision": revision.finish().to_string()})
}

pub fn get_neighbor_stats() -> Result<Value, String> {
    let config = get_app_data_dir()?.join("config");
    let uid = current_neighbor_uid(&config)?;
    let store = read_json(&config.join("neighbor_visits.json"))?.unwrap_or_default();
    Ok(neighbor_snapshot(&store, &uid))
}

#[derive(serde::Deserialize)]
pub struct NeighborEdit {
    revision: String,
    day: String,
    name: String,
    task: String,
    status: String,
}

pub async fn update_neighbor_stats(edit: NeighborEdit) -> Result<Value, String> {
    tokio::task::spawn_blocking(move || edit_neighbor_in(&get_app_data_dir()?.join("config"), edit))
        .await
        .map_err(|error| error.to_string())?
}

// A Python map sync holds the same file lock briefly for each card. Wait only
// for contention, never for permissions or I/O errors, and recheck the revision
// after acquiring the lock. Keep the same retry budget as the fishing report.
fn lock_neighbor_ledger(lock: &std::fs::File) -> Result<(), String> {
    use std::fs::TryLockError;
    const MAX_ATTEMPTS: usize = 8;
    for attempt in 0..MAX_ATTEMPTS {
        match lock.try_lock() {
            Ok(()) => return Ok(()),
            Err(TryLockError::WouldBlock) if attempt + 1 < MAX_ATTEMPTS => {
                std::thread::sleep(std::time::Duration::from_millis(25));
            }
            Err(error) => return Err(error.to_string()),
        }
    }
    unreachable!()
}

fn edit_neighbor_in(config: &Path, edit: NeighborEdit) -> Result<Value, String> {
    // Manual reporting includes abilities that have no automated task yet.
    if edit.task == "special" && matches!(edit.name.as_str(), "云果" | "鹤玉") {
        return Err("该友邻没有友邻能力".into());
    }
    let stones = edit.name == "热贝尔" && edit.task == "special";
    let count = match edit.status.as_str() {
        "完成0次" => Some(0),
        "完成1次" => Some(1),
        "完成2次" => Some(2),
        "完成3次" => Some(3),
        _ => None,
    };
    if !matches!(edit.task.as_str(), "request" | "special" | "chat" | "gift" | "invite")
        || !(matches!(edit.status.as_str(), "完成" | "未执行") || (stones && count.is_some()))
    {
        return Err("无效的互动或状态".into());
    }
    // Coordinate with Python's Ledger.update and check the displayed snapshot under lock.
    let lock = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(config.join("neighbor_visits.lock"))
        .map_err(|e| e.to_string())?;
    lock_neighbor_ledger(&lock)?;
    let path = config.join("neighbor_visits.json");
    let uid = current_neighbor_uid(config)?;
    let mut store = read_json(&path)?.ok_or("找不到日报")?;
    if neighbor_snapshot(&store, &uid)["revision"] != edit.revision {
        return Err("记录已变化，请刷新".into());
    }
    let row = store.get_mut(&uid)
        .and_then(|account| account["days"].get_mut(&edit.day))
        .and_then(|day| day.get_mut(&edit.name))
        .and_then(Value::as_object_mut)
        .ok_or("找不到该友邻记录")?;
    if edit.task == "special" && !row.contains_key("special") {
        row.insert("special".to_owned(), json!({"status": "未执行"}));
    }
    let item = row.get_mut(&edit.task)
        .filter(|item| item["status"].is_string())
        .ok_or("找不到该互动记录")?;
    let (status, reason) = match (edit.task.as_str(), edit.status.as_str()) {
        ("request", "完成") => ("已接受", "手动标记已接受"),
        (_, "完成") => ("完成", "手动标记完成"),
        _ => ("未执行", "手动重置为未执行"),
    };
    // Invalidate the Python submitter's token under the same lock as the revision check.
    // A delayed completion must not overwrite this edit or block a later map sync.
    item.as_object_mut().ok_or("无效的互动记录")?.remove("reservation");
    item["status"] = json!(status);
    item["reason"] = json!(reason);
    if stones {
        if let Some(n) = count {
            let state = match n {
                0 => "未执行",
                3 => "完成",
                _ => "部分完成",
            };
            *item = json!({"status": state, "stone_count": n, "reason": format!("手动标记完成 {n} 次")});
        } else {
            *item = json!({"status": status, "reason": reason});
        }
    }
    let bytes = serde_json::to_vec_pretty(&store).map_err(|e| e.to_string())?;
    write_atomic(&path, bytes).map_err(|e| e.to_string())?;
    Ok(neighbor_snapshot(&store, &uid))
}

/// 删除指定 `CN:<uid>` 的钓鱼与收获统计账本，并重置 `account_state.json` 中匹配的当前 UID 记录。
/// 保留非统计资产（如兑换码记录、衣柜/祈愿存档），避免误删无关数据。
fn delete_stats_account_in(root: &Path, account_key: &str) -> Result<Value, String> {
    let trimmed = account_key.trim();
    let uid = account_uid(trimmed).ok_or("无效的账号 UID，仅支持移除指定 UID 记录。")?;
    Ledger::Fishing.remove(root, trimmed)?;
    Ledger::Harvest.remove(root, trimmed)?;

    let state_path = root.join("config/account_state.json");
    if state_path.is_file() {
        let lock = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(root.join("config/account_state.lock"))
            .map_err(|_| "无法打开账号状态锁文件。")?;
        lock.lock().map_err(|_| "无法锁定账号状态文件。")?;
        if let Some(mut state) = read_json(&state_path).map_err(|error| unread("账号状态", error))? {
            let mut changed = false;
            if let Some(obj) = state.as_object_mut() {
                if obj
                    .get("current_uid")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .is_some_and(|cur| cur == trimmed || cur == uid)
                {
                    obj.insert("current_uid".to_string(), Value::Null);
                    changed = true;
                }
                if let Some(accounts) = obj.get_mut("accounts").and_then(Value::as_object_mut) {
                    for candidate in [trimmed, uid] {
                        let should_remove = if let Some(bucket) =
                            accounts.get_mut(candidate).and_then(Value::as_object_mut)
                        {
                            if bucket
                                .remove("fishing_footprints_scheduled_claim")
                                .is_some()
                            {
                                changed = true;
                            }
                            bucket.keys().all(|k| k == "last_seen_at")
                        } else {
                            false
                        };
                        if should_remove && accounts.remove(candidate).is_some() {
                            changed = true;
                        }
                    }
                }
            }
            if changed {
                let bytes = serde_json::to_vec_pretty(&state).map_err(|_| "账号状态编码失败。")?;
                write_atomic(&state_path, bytes).map_err(|_| "无法更新账号状态文件。")?;
            }
        }
    }

    let fishing = super::fishing_stats::build_fishing_stats_response_in_root(root, None)?;
    let harvest = super::harvest_stats::build_harvest_stats_response_in(root, None)?;
    Ok(json!({
        "fishing": fishing,
        "harvest": harvest,
    }))
}

/// 移除指定 UID 的统计记录并通过回调通知事件总线的核心实现（不依赖 Tauri）。
pub async fn delete_stats_account(
    on_change: impl FnOnce(),
    account_key: String,
) -> Result<Value, String> {
    let result = tokio::task::spawn_blocking(move || {
        let root = get_app_data_dir()?;
        delete_stats_account_in(&root, &account_key)
    })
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
    fn neighbor_ability_edits_follow_game_availability_not_automation() {
        let root = make_temp_root("neighbor_ability");
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join("neighbor_visits.json");
        let original = json!({"default":{"days":{"2026-12-30":{
            "云果":{}, "鹤玉":{"special":{"status":"完成"}}, "蛮蛮":{}, "伊佐奇":{}, "热贝尔":{}
        }}}});
        std::fs::write(&path, original.to_string()).unwrap();
        let mut snapshot = neighbor_snapshot(&original, "default");
        for name in ["云果", "鹤玉", "蛮蛮", "伊佐奇", "热贝尔"] {
            let edit = NeighborEdit {
                revision: snapshot["revision"].as_str().unwrap().into(),
                day: "2026-12-30".into(),
                name: name.into(),
                task: "special".into(),
                status: if name == "热贝尔" { "完成2次" } else { "完成" }.into(),
            };
            let result = edit_neighbor_in(&root, edit);
            if matches!(name, "云果" | "鹤玉") {
                assert!(result.is_err());
                assert_eq!(read_json(&path).unwrap().unwrap(), original);
            } else {
                snapshot = result.unwrap();
            }
        }
        let day = &snapshot["days"]["2026-12-30"];
        assert_eq!(day["伊佐奇"]["special"]["status"], "完成");
        assert_eq!(day["蛮蛮"]["special"]["status"], "完成");
        assert_eq!(day["热贝尔"]["special"]["stone_count"], 2);
    }

    #[test]
    fn neighbor_lock_waits_for_short_writes_and_rejects_persistent_contention() {
        let root = make_temp_root("neighbor_lock");
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join("neighbor_visits.lock");
        let writer = std::fs::File::create(&path).unwrap();
        let editor = std::fs::File::options().read(true).write(true).open(&path).unwrap();
        writer.lock().unwrap();
        assert!(lock_neighbor_ledger(&editor).is_err());
        let release = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(35));
            drop(writer);
        });
        lock_neighbor_ledger(&editor).unwrap();
        release.join().unwrap();
    }

    #[test]
    fn neighbor_edit_is_scoped_and_rejects_stale_updates() {
        let root = make_temp_root("neighbor_edit");
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join("neighbor_visits.json");
        let original = json!({"default":{"days":{"2026-12-30":{"云果":{
            "gift":{"status":"待核实","reservation":"previous-submit"},"chat":{"status":"完成"}}}},"plan":{"keep":true}}});
        std::fs::write(&path, original.to_string()).unwrap();
        let change = |snapshot: &Value, status: &str| NeighborEdit {
            revision: snapshot["revision"].as_str().unwrap().into(),
            day: "2026-12-30".into(),
            name: "云果".into(),
            task: "gift".into(),
            status: status.into(),
        };
        let old = neighbor_snapshot(&original, "default");
        let done = edit_neighbor_in(&root, change(&old, "完成")).unwrap();
        assert_eq!(done["days"]["2026-12-30"]["云果"]["gift"]["status"], "完成");
        assert!(done["days"]["2026-12-30"]["云果"]["gift"].get("reservation").is_none());
        assert!(edit_neighbor_in(&root, change(&old, "未执行")).is_err());
        // Reset a pending operation directly, without an intervening completion.
        std::fs::write(&path, original.to_string()).unwrap();
        let reset = edit_neighbor_in(&root, change(&old, "未执行")).unwrap();
        assert!(reset["days"]["2026-12-30"]["云果"]["gift"].get("reservation").is_none());
        assert!(edit_neighbor_in(&root, change(&old, "完成")).is_err());
        assert!(edit_neighbor_in(&root, change(&done, "未执行")).is_err());
        let saved = read_json(&path).unwrap().unwrap();
        let row = &saved["default"]["days"]["2026-12-30"]["云果"];
        assert_eq!(row["gift"]["status"], "未执行");
        assert_eq!(row["chat"]["status"], "完成");
        assert_eq!(saved["default"]["plan"], original["default"]["plan"]);
    }

    #[test]
    fn delete_stats_account_removes_ledgers_resets_current_uid_and_keeps_unrelated_state() {
        let root = make_temp_root("delete_uid");
        let fish_cn = root.join("config/fishing_stats/CN");
        let harvest_cn = root.join("config/harvest_stats/CN");
        std::fs::create_dir_all(&fish_cn).unwrap();
        std::fs::create_dir_all(&harvest_cn).unwrap();

        // Seed a bogus 6-digit OCR UID and a valid 9-digit sibling UID.
        std::fs::write(
            fish_cn.join("102337.json"),
            r#"{"schema_version":1,"days":{}}"#,
        )
        .unwrap();
        std::fs::write(
            fish_cn.join("102337275.json"),
            r#"{"schema_version":1,"days":{}}"#,
        )
        .unwrap();
        std::fs::write(
            harvest_cn.join("102337.json"),
            r#"{"schema_version":1,"kinds":{"shore":{"days":{}},"insect":{"days":{}}}}"#,
        )
        .unwrap();
        std::fs::write(
            harvest_cn.join("102337275.json"),
            r#"{"schema_version":1,"kinds":{"shore":{"days":{}},"insect":{"days":{}}}}"#,
        )
        .unwrap();

        let state_path = root.join("config/account_state.json");
        std::fs::write(
            &state_path,
            serde_json::to_vec_pretty(&json!({
                "current_uid": "CN:102337",
                "accounts": {
                    "CN:102337": {
                        "last_seen_at": "2026-12-16T08:00:00+08:00",
                        "fishing_footprints_scheduled_claim": {"2026-12-16": true}
                    },
                    "CN:102337275": {
                        "last_seen_at": "2026-12-16T09:00:00+08:00",
                        "redeemed_codes": ["CODE_A"],
                        "fishing_footprints_scheduled_claim": {"2026-12-16": true}
                    }
                }
            }))
            .unwrap(),
        )
        .unwrap();

        // Reject default and invalid keys.
        assert!(delete_stats_account_in(&root, "default").is_err());
        assert!(delete_stats_account_in(&root, "CN:../etc").is_err());
        assert!(delete_stats_account_in(&root, "").is_err());

        // Delete bogus 6-digit UID.
        let res = delete_stats_account_in(&root, "CN:102337").unwrap();
        assert!(!fish_cn.join("102337.json").exists());
        assert!(!harvest_cn.join("102337.json").exists());
        assert!(fish_cn.join("102337275.json").is_file());
        assert!(harvest_cn.join("102337275.json").is_file());
        assert_eq!(res["fishing"]["selected_key"], "CN:102337275");
        assert_eq!(res["harvest"]["selected_key"], "CN:102337275");

        let state = read_json(&state_path).unwrap().unwrap();
        assert!(state["current_uid"].is_null());
        assert!(state["accounts"].get("CN:102337").is_none());
        assert_eq!(
            state["accounts"]["CN:102337275"]["redeemed_codes"][0],
            "CODE_A"
        );

        // Deleting sibling UID removes its fishing/harvest files and fishing-only field,
        // while preserving its redeemed_codes bucket.
        let res2 = delete_stats_account_in(&root, "CN:102337275").unwrap();
        assert!(!fish_cn.join("102337275.json").exists());
        assert!(!harvest_cn.join("102337275.json").exists());
        assert_eq!(res2["fishing"]["selected_key"], "default");
        assert_eq!(res2["harvest"]["selected_key"], "default");

        let state2 = read_json(&state_path).unwrap().unwrap();
        assert_eq!(
            state2["accounts"]["CN:102337275"]["redeemed_codes"][0],
            "CODE_A"
        );
        assert!(state2["accounts"]["CN:102337275"]
            .get("fishing_footprints_scheduled_claim")
            .is_none());

        let _ = std::fs::remove_dir_all(&root);
    }
}

//! Coordinate account deletion and refresh both ledger views after releasing file locks.
use super::account_rules::{account_uid, unread};
use super::ledger::Ledger;
use obsyc_storage::{get_app_data_dir, read_json, write_atomic};
use serde_json::{json, Value};
use std::path::Path;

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

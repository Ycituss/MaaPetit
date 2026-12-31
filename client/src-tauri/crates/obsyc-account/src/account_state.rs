//! UID-scoped journals shared with Python AccountState.
use obsyc_storage::{get_app_data_dir, get_exe_directory, read_json};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

use super::account_rules::{unread, valid_account_key};

/// An index entry alone cannot establish ownership of a game account.
pub(super) fn read_role(root: &Path, key: &str) -> Result<Option<Value>, String> {
    if !valid_account_key(key) {
        return Err("账号 UID 无效。".into());
    }
    let path = root
        .join("config/accounts/CN")
        .join(format!("{}.json", &key[3..]));
    if !path.try_exists().map_err(|_| "无法读取 UID 账号存档。")? {
        return Ok(None);
    }
    let value = read_json(&path).ok().flatten().ok_or("无法读取 UID 账号存档。")?;
    if value["schema_version"] != 3
        || value["uid"] != key[3..]
        || value["region"] != "CN"
        || !value["tasks"].is_object()
        || !value["blessing"].is_object()
        || !value["observations"].is_object()
        || value.get("migration").is_some_and(|v| !v.is_object())
    {
        return Err("UID 账号存档格式无效。".into());
    }
    Ok(Some(value))
}

fn read_account_state() -> Result<Value, String> {
    let read = |path: PathBuf, what: &str| read_json(&path).map_err(|error| unread(what, error));
    let root = get_app_data_dir()?;
    let index = read(root.join("config/accounts/index.json"), "账号索引")?.unwrap_or(json!({}));
    let key = index["active_game_account"]
        .as_str()
        .filter(|key| valid_account_key(key));
    let account = match key {
        Some(key) => {
            let role = read_role(&root, key)?.ok_or("当前 UID 的账号存档缺失，请恢复对应 JSON。")?;
            Some(role)
        }
        None => None,
    };
    let legacy = if account.is_none() {
        read(root.join("config/account_state.json"), "账号状态")?
    } else {
        None
    };
    let source = account.as_ref().or(legacy.as_ref());
    let tasks = source.map(|v| v["tasks"].clone()).unwrap_or(json!({}));
    let observations = source
        .and_then(|v| v.get("observations"))
        .cloned()
        .unwrap_or(json!({}));
    let blessing = match source.and_then(|v| v.get("blessing")) {
        Some(value) => value.clone(),
        None => json!({
            "inventory": read(root.join("config/blessing/inventory.json"), "祈愿库存")?,
            "last_scan": read(root.join("config/blessing/last_scan.json"), "上次祈愿扫描")?,
        }),
    };
    let latest = ["inventory", "last_scan"]
        .iter()
        .filter_map(|name| blessing.get(name).filter(|v| v.is_object()))
        .max_by_key(|v| v["record"]["updated_at"].as_str().unwrap_or(""));
    let summary = latest.map(|value| {
        let mut record = value.clone();
        if let Some(object) = record.as_object_mut() {
            for key in ["organization", "excluded_items", "unresolved", "items"] {
                object.remove(key);
            }
        }
        record
    });
    let resources = get_exe_directory()?.join("resource/data");
    let mut wardrobe = source
        .and_then(|v| v.get("wardrobe"))
        .cloned()
        .unwrap_or(json!({}));
    for name in ["inventory", "last_scan"] {
        if let Some(parts) = wardrobe
            .get_mut(name)
            .and_then(|v| v.get_mut("parts"))
            .and_then(Value::as_object_mut)
        {
            for part in parts.values_mut() {
                if let Some(object) = part.as_object_mut() {
                    object.remove("items");
                }
            }
        }
    }
    Ok(json!({
        "account_key": key, "uid": account.as_ref().and_then(|v| v["uid"].as_str()),
        "tasks": tasks, "observations": observations, "blessing": summary, "wardrobe": wardrobe,
        "catalog": read(resources.join("blessing_catalog.json"), "祈愿资料")?,
        "rotation": read(resources.join("xinghai_rotation.json"), "星海轮换资料")?,
    }))
}

/// 读取当前激活账号状态快照的核心实现（不依赖 Tauri）。
pub async fn get_account_state() -> Result<Value, String> {
    tokio::task::spawn_blocking(read_account_state)
        .await
        .map_err(|error| error.to_string())?
}

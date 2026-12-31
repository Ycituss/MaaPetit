//! Account identity shared by the local journals: what a key looks like, which account is in use, and whether statistics are
//! kept per account. Which accounts are known, and whose record is shown, follows from the records there are (`account_files`).
use obsyc_storage::read_json;
use serde_json::Value;
use std::collections::BTreeSet;
use std::path::Path;

/// The key of what was recorded before any game account was known.
pub(super) const DEFAULT_KEY: &str = "default";

pub(super) fn account_uid(key: &str) -> Option<&str> {
    key.strip_prefix("CN:")
        .filter(|uid| !uid.is_empty() && uid.len() <= 32 && uid.bytes().all(|c| c.is_ascii_digit()))
}

pub(super) fn valid_account_key(key: &str) -> bool {
    account_uid(key).is_some()
}

/// A key the client sent: an account's or the default one, nothing else.
pub(super) fn parse_key(key: &str) -> Result<String, String> {
    if key != DEFAULT_KEY && !valid_account_key(key) {
        return Err("账号 UID 无效。".into());
    }
    Ok(key.to_string())
}

/// The account a request names, if it names one.
pub(super) fn requested_key(requested: Option<&str>) -> Result<Option<String>, String> {
    let named = requested.map(str::trim).filter(|key| !key.is_empty());
    named.map(parse_key).transpose()
}

/// Legacy cooking and redemption records can also contain a bare UID.
pub(super) fn normalize_account_key(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == DEFAULT_KEY {
        return DEFAULT_KEY.to_string();
    }
    if valid_account_key(trimmed) {
        return trimmed.to_string();
    }
    if (6..=32).contains(&trimmed.len()) && trimmed.bytes().all(|c| c.is_ascii_digit()) {
        return format!("CN:{trimmed}");
    }
    DEFAULT_KEY.to_string()
}

/// The account in use: the one the account index names, else the current UID in
/// `account_state.json`. A file that does not read names nobody.
pub(super) fn active_key(root: &Path) -> Option<String> {
    let named = |file: &str, field: &str| {
        let value = read_json(&root.join(file)).ok().flatten()?;
        let key = normalize_account_key(value[field].as_str()?);
        valid_account_key(&key).then_some(key)
    };
    named("config/accounts/index.json", "active_game_account")
        .or_else(|| named("config/account_state.json", "current_uid"))
}

/// The accounts with a file in `dir`, the `CN` folder of one kind of record.
pub(super) fn uid_files(dir: &Path) -> BTreeSet<String> {
    std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|entry| {
            let path = entry.path();
            if path.extension().and_then(|v| v.to_str()) != Some("json") {
                return None;
            }
            let key = format!("CN:{}", path.file_stem()?.to_str()?);
            valid_account_key(&key).then_some(key)
        })
        .collect()
}

/// The accounts with a file in one of these folders of `config`.
pub(super) fn accounts_in(root: &Path, folders: &[&str]) -> BTreeSet<String> {
    folders
        .iter()
        .flat_map(|folder| uid_files(&root.join("config").join(folder).join("CN")))
        .collect()
}

/// Why a file cannot be read, in the words for a player. `error` only says what is wrong with it (`read_json`), so whoever asked for the
/// file says what is in it, and not where it is: that has a UID in it, or the name of the computer's user.
pub(super) fn unread(what: &str, error: String) -> String {
    format!("无法读取{what}：{error}")
}

pub(super) fn multi_account_stats_enabled_in(root: &Path) -> bool {
    read_multi_account_stats(root).unwrap_or(true)
}

pub(super) fn read_multi_account_stats(root: &Path) -> Result<bool, String> {
    let cfg_path = root.join("config/mxu-Obsyc.json");
    let doc = read_json(&cfg_path).map_err(|error| unread("客户端设置", error))?.unwrap_or_default();
    Ok(doc.get("settings")
        .and_then(|s| s.get("multiAccountStats"))
        .and_then(Value::as_bool)
        .unwrap_or(true))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::make_temp_root;

    #[test]
    fn whoever_reads_a_file_says_what_is_in_it() {
        let root = make_temp_root("unread");
        let cfg = root.join("config/mxu-Obsyc.json");
        std::fs::create_dir_all(cfg.parent().unwrap()).unwrap();
        std::fs::write(&cfg, "{").unwrap();
        assert_eq!(read_multi_account_stats(&root), Err("无法读取客户端设置：JSON 格式无效。".into()));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn multi_account_stats_enabled_defaults_true_and_honors_false() {
        let root = make_temp_root("toggle");
        assert!(multi_account_stats_enabled_in(&root));

        let cfg_dir = root.join("config");
        std::fs::create_dir_all(&cfg_dir).unwrap();
        let cfg_path = cfg_dir.join("mxu-Obsyc.json");

        std::fs::write(&cfg_path, r#"{"settings":{}}"#).unwrap();
        assert!(multi_account_stats_enabled_in(&root));

        std::fs::write(&cfg_path, r#"{"settings":{"multiAccountStats":true}}"#).unwrap();
        assert!(multi_account_stats_enabled_in(&root));

        std::fs::write(&cfg_path, r#"{"settings":{"multiAccountStats":false}}"#).unwrap();
        assert!(!multi_account_stats_enabled_in(&root));

        let _ = std::fs::remove_dir_all(&root);
    }
}

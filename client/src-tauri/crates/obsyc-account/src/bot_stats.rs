//! Resolve one Bot query without loading other players' fishing histories.
use super::account_rules::{account_uid, normalize_account_key, read_multi_account_stats, unread};
use super::account_state::read_role;
use super::ledger::Ledger::{Fishing, Harvest};
use obsyc_storage::{get_app_data_dir, read_json, read_json_with};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeSet, fs, io::ErrorKind, path::Path};

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) enum Source {
    Default,
    Active,
    Selected,
    Unique,
    Multiple,
    Missing,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BotStatsAccount {
    pub(super) account_key: Option<String>,
    pub(super) source: Source,
    stale_selection: bool,
    had_ledger: bool,
}

fn game_uid(key: &str) -> bool {
    account_uid(key).is_some_and(|uid| uid.len() == 9)
}

fn file_present(path: &Path) -> Result<bool, String> {
    match fs::metadata(path) {
        Ok(meta) if meta.is_file() => Ok(true),
        Err(err) if err.kind() == ErrorKind::NotFound => Ok(false),
        _ => Err("无法读取账号文件。".into()),
    }
}

// Ledger::keys tolerates partial scans for UI display. A partial scan cannot prove uniqueness.
fn candidates(root: &Path) -> Result<BTreeSet<String>, String> {
    let mut keys = BTreeSet::new();
    for dir in [
        root.join("config/accounts"),
        Fishing.dir(root),
        Harvest.dir(root),
    ] {
        let entries = match fs::read_dir(dir.join("CN")) {
            Ok(entries) => entries,
            Err(err) if err.kind() == ErrorKind::NotFound => continue,
            Err(_) => return Err("无法读取账号目录。".into()),
        };
        for entry in entries {
            let entry = entry.map_err(|_| "无法读取账号目录项。")?;
            let name = entry.file_name();
            let Some(uid) = name.to_str().and_then(|s| s.strip_suffix(".json")) else {
                continue;
            };
            let key = format!("CN:{uid}");
            if game_uid(&key) && file_present(&entry.path())? {
                keys.insert(key);
            }
        }
    }
    let path = root.join("config/account_state.json");
    if file_present(&path)? {
        let state = read_json(&path).map_err(|error| unread("账号状态", error))?.ok_or("账号状态已变化。")?;
        if !state.is_object() || (!state["accounts"].is_null() && !state["accounts"].is_object()) {
            return Err("旧版账号状态格式无效。".into());
        }
        let mut include = |raw: &str| {
            let key = normalize_account_key(raw);
            if game_uid(&key) {
                keys.insert(key);
            }
        };
        if let Some(current) = state["current_uid"].as_str() {
            include(current);
        }
        if let Some(accounts) = state["accounts"].as_object() {
            for key in accounts.keys() {
                include(key);
            }
        }
    }
    Ok(keys)
}

fn active_account(root: &Path) -> Result<Option<String>, String> {
    let path = root.join("config/accounts/index.json");
    if !file_present(&path)? {
        return Ok(None);
    }
    let index = read_json(&path)
        .map_err(|error| unread("账号索引", error))?
        .filter(|doc| doc.is_object())
        .ok_or("账号索引格式无效。")?;
    let Some(key) = index["active_game_account"]
        .as_str()
        .filter(|key| game_uid(key))
    else {
        return Ok(None);
    };
    Ok(read_role(root, key)?.map(|_| key.to_owned()))
}

fn choose_account(root: &Path, selected: Option<&str>) -> Result<(Source, Option<String>), String> {
    if !read_multi_account_stats(root)? {
        return Ok((Source::Default, Some("default".into())));
    }
    if let Some(key) = active_account(root)? {
        return Ok((Source::Active, Some(key)));
    }
    // Manual choices come from the merged fishing and harvest dropdown.
    if let Some(key) = selected.filter(|key| account_uid(key).is_some()) {
        if file_present(&Fishing.path(root, key)?)? || file_present(&Harvest.path(root, key)?)? {
            return Ok((Source::Selected, Some(key.into())));
        }
    }
    let mut keys = candidates(root)?;
    Ok(match keys.len() {
        0 => (Source::Missing, None),
        1 => (Source::Unique, keys.pop_first()),
        _ => (Source::Multiple, None),
    })
}

// Check ownership without materializing the entire harvest history twice per query.
#[derive(Deserialize)]
struct HarvestHeader {
    schema_version: u64,
    #[serde(default)]
    account_key: serde_json::Value,
    #[serde(default)]
    scope: serde_json::Value,
    #[serde(rename = "kinds")]
    _kinds: std::collections::BTreeMap<String, serde::de::IgnoredAny>,
}

pub(super) fn resolve(root: &Path, selected: Option<&str>) -> Result<BotStatsAccount, String> {
    let (source, account_key) = choose_account(root, selected)?;
    let stale_selection =
        selected.is_some() && matches!(source, Source::Unique | Source::Multiple | Source::Missing);
    let mut had_ledger = false;
    if let Some(key) = account_key.as_deref() {
        had_ledger = file_present(&Fishing.path(root, key)?)?;
        if !had_ledger && matches!(source, Source::Selected | Source::Unique) {
            let path = Harvest.path(root, key)?;
            let header = read_json_with(&path, |text| serde_json::from_str::<HarvestHeader>(text))
                .map_err(|error| Harvest.unread(error))?;
            if let Some(header) = header {
                if header.schema_version != 1
                    || !Harvest.matches(key, &header.account_key, &header.scope)
                {
                    return Err("收获账本账号或格式不匹配。".into());
                }
            }
        }
    }
    Ok(BotStatsAccount {
        account_key,
        source,
        stale_selection,
        had_ledger,
    })
}

impl BotStatsAccount {
    // A legacy or harvest-only UID may legitimately have no fishing file yet.
    // Recheck the original decision after reading, never redirect an in-flight query.
    pub(super) fn still_current(
        &self,
        root: &Path,
        key: &str,
        loaded: bool,
    ) -> Result<bool, String> {
        if self.account_key.as_deref() != Some(key) || (self.had_ledger && !loaded) {
            return Ok(false);
        }
        let selected = (self.source == Source::Selected).then_some(key);
        let now = resolve(root, selected)?;
        Ok(now.account_key == self.account_key
            && now.source == self.source
            && now.had_ledger == loaded)
    }
}

pub async fn resolve_bot_stats_account(
    selected: Option<String>,
) -> Result<BotStatsAccount, String> {
    tokio::task::spawn_blocking(move || resolve(&get_app_data_dir()?, selected.as_deref()))
        .await
        .map_err(|err| err.to_string())?
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{fishing_stats::read_scoped_stats, make_temp_root};
    use serde_json::{json, Value};

    const A: &str = "CN:100000001";
    const B: &str = "CN:100000002";

    fn put(root: &Path, file: &str, value: Value) {
        let path = root.join("config").join(file);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, value.to_string()).unwrap();
    }

    fn role(uid: &str) -> Value {
        json!({
            "schema_version": 3, "scope": "game_account", "region": "CN", "uid": uid,
            "tasks": {}, "blessing": {}, "observations": {}
        })
    }

    #[test]
    fn orphaned_index_cannot_override_a_manual_selection() {
        let root = make_temp_root("bot-orphaned-index");
        put(
            &root,
            "accounts/index.json",
            json!({"active_game_account":A}),
        );
        for key in [A, B] {
            put(
                &root,
                &format!("fishing_stats/CN/{}.json", &key[3..]),
                json!({"schema_version":1,"account_key":key,"days":{}}),
            );
        }
        assert_eq!(resolve(&root, None).unwrap().source, Source::Multiple);
        let chosen = resolve(&root, Some(B)).unwrap();
        assert_eq!(chosen.account_key.as_deref(), Some(B));
        assert!(chosen.still_current(&root, B, true).unwrap());

        put(&root, "accounts/CN/100000001.json", role("100000002"));
        assert!(resolve(&root, Some(B)).is_err());
        put(&root, "accounts/CN/100000001.json", role("100000001"));
        let active = resolve(&root, Some(B)).unwrap();
        assert_eq!(active.source, Source::Active);
        assert_eq!(active.account_key.as_deref(), Some(A));
        fs::remove_file(root.join("config/accounts/CN/100000001.json")).unwrap();
        assert!(!active.still_current(&root, A, true).unwrap());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn active_account_does_not_depend_on_an_unreadable_manual_path() {
        let root = make_temp_root("bot-active");
        put(
            &root,
            "accounts/index.json",
            json!({"active_game_account":A}),
        );
        put(&root, "accounts/CN/100000001.json", role("100000001"));
        fs::create_dir_all(Fishing.path(&root, B).unwrap()).unwrap();
        let active = resolve(&root, Some(B)).unwrap();
        assert_eq!(active.source, Source::Active);
        assert!(!active.stale_selection);
        assert!(active.still_current(&root, A, false).unwrap());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn unique_ledger_recovers_stale_selection_without_writes() {
        let root = make_temp_root("bot-single");
        let path = Fishing.path(&root, A).unwrap();
        let dir = path.parent().unwrap();
        put(
            &root,
            "fishing_stats/CN/100000001.json",
            json!({"schema_version":1,"account_key":A,"days":{}}),
        );
        put(&root, "fishing_stats/default.json", json!({}));
        for name in [
            "100000002.backup.json",
            "100000002.json.tmp",
            "123456.json",
            "1000000000.json",
        ] {
            fs::write(dir.join(name), "{}").unwrap();
        }
        let before = fs::read(&path).unwrap();
        let stamp = fs::metadata(&path).unwrap().modified().unwrap();
        let count = fs::read_dir(dir).unwrap().count();
        assert_eq!(resolve(&root, None).unwrap().source, Source::Unique);
        put(
            &root,
            "account_state.json",
            json!({"current_uid": A,"accounts":{"100000001":{},"default":{}}}),
        );
        let scope = resolve(&root, Some(B)).unwrap();
        assert_eq!(scope.account_key.as_deref(), Some(A));
        assert!(scope.stale_selection);
        let reply = read_scoped_stats(&root, A, Some(&scope)).unwrap();
        assert_eq!(reply["accounts"][0]["key"], A);
        assert_eq!(fs::read(&path).unwrap(), before);
        assert_eq!(fs::metadata(&path).unwrap().modified().unwrap(), stamp);
        assert_eq!(fs::read_dir(dir).unwrap().count(), count);
        fs::remove_file(path).unwrap();
        assert!(
            read_scoped_stats(&root, A, Some(&scope)).unwrap()["accounts"]
                .as_array()
                .unwrap()
                .is_empty()
        );
        let legacy = resolve(&root, None).unwrap();
        assert_eq!(
            read_scoped_stats(&root, A, Some(&legacy)).unwrap()["accounts"][0]["key"],
            A
        );
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn explicit_selection_and_active_account_take_precedence_over_discovery() {
        let root = make_temp_root("bot-multi");
        assert_eq!(resolve(&root, None).unwrap().source, Source::Missing);
        put(
            &root,
            "harvest_stats/CN/100000002.json",
            json!({"schema_version":1,"account_key":B,"kinds":{}}),
        );
        let one = resolve(&root, None).unwrap();
        assert_eq!(one.account_key.as_deref(), Some(B));
        put(&root, "accounts/CN/100000001.json", role("100000001"));
        assert!(!one.still_current(&root, B, false).unwrap());
        let multiple = resolve(&root, Some("CN:100000003")).unwrap();
        assert_eq!(multiple.source, Source::Multiple);
        assert!(multiple.stale_selection && multiple.account_key.is_none());
        put(
            &root,
            "account_state.json",
            json!({"current_uid":"100000001"}),
        );
        let manual = resolve(&root, Some(B)).unwrap();
        assert_eq!(manual.source, Source::Selected);
        assert_eq!(manual.account_key.as_deref(), Some(B));
        put(
            &root,
            "accounts/index.json",
            json!({"active_game_account":A}),
        );
        assert!(!manual.still_current(&root, B, false).unwrap());
        let active = resolve(&root, Some(B)).unwrap();
        assert_eq!(active.account_key.as_deref(), Some(A));
        assert!(!active.stale_selection);
        put(
            &root,
            "mxu-Obsyc.json",
            json!({"settings":{"multiAccountStats":false}}),
        );
        assert!(!active.still_current(&root, A, false).unwrap());
        assert_eq!(
            resolve(&root, Some(B)).unwrap().account_key.as_deref(),
            Some("default")
        );
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn old_account_buckets_participate_in_uniqueness_without_becoming_active() {
        let root = make_temp_root("bot-legacy");
        put(
            &root,
            "account_state.json",
            json!({"current_uid":"100000001", "accounts": {"CN:100000002":{}}}),
        );
        assert_eq!(resolve(&root, None).unwrap().source, Source::Multiple);
        put(
            &root,
            "harvest_stats/CN/100000002.json",
            json!({"schema_version":1,"account_key":A,"kinds":{}}),
        );
        assert!(resolve(&root, Some(B)).is_err());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn malformed_directory_and_wrong_owner_fail_closed() {
        let root = make_temp_root("bot-invalid");
        put(
            &root,
            "fishing_stats/CN/100000001.json",
            json!({"schema_version":1,"account_key":B,"days":{}}),
        );
        let scope = resolve(&root, None).unwrap();
        assert!(read_scoped_stats(&root, A, Some(&scope)).is_err());
        put(&root, "harvest_stats/CN", json!({}));
        assert!(resolve(&root, None).is_err());
        fs::remove_dir_all(root).unwrap();
    }
}

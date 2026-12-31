//! Statistics files share a UID layout, but retain independent locks and contents.
use super::account_rules::{
    account_uid, multi_account_stats_enabled_in, uid_files, unread, valid_account_key,
};
use super::lock::lock_file;
use obsyc_storage::{read_json, write_atomic};
use serde_json::{json, Value};
use std::fs::{self, File};
use std::path::{Path, PathBuf};

#[derive(Clone, Copy)]
pub(super) enum Ledger {
    Fishing,
    Harvest,
}

impl Ledger {
    fn name(self) -> &'static str {
        match self {
            Self::Fishing => "钓鱼统计",
            Self::Harvest => "收获统计",
        }
    }

    /// Why the file of an account cannot be read. What is wrong with it does not say which file it is.
    pub(super) fn unread(self, error: String) -> String {
        unread(&format!("{}账本", self.name()), error)
    }

    fn scope(self) -> &'static str {
        match self {
            Self::Fishing => "fishing_stats",
            Self::Harvest => "harvest_stats",
        }
    }

    /// Legacy files may predate these fields. Never relabel an explicitly
    /// different owner or a different kind of ledger as the requested one.
    pub(super) fn matches(self, key: &str, owner: &Value, scope: &Value) -> bool {
        (owner.is_null() || owner == key) && (scope.is_null() || scope == self.scope())
    }

    pub(super) fn supports(self, doc: &Value, key: &str) -> bool {
        let body = match self {
            Self::Fishing => "days",
            Self::Harvest => "kinds",
        };
        doc["schema_version"] == 1
            && doc[body].is_object()
            && self.matches(key, &doc["account_key"], &doc["scope"])
    }

    pub(super) fn dir(self, root: &Path) -> PathBuf {
        root.join("config").join(self.scope())
    }

    pub(super) fn path(self, root: &Path, key: &str) -> Result<PathBuf, String> {
        let dir = self.dir(root);
        if key == "default" {
            return Ok(dir.join("default.json"));
        }
        let uid = account_uid(key).ok_or_else(|| format!("无效的{}账号标识。", self.name()))?;
        Ok(dir.join("CN").join(format!("{uid}.json")))
    }

    pub(super) fn keys(self, root: &Path) -> Vec<String> {
        let dir = self.dir(root);
        let mut keys: Vec<_> = uid_files(&dir.join("CN")).into_iter().collect();
        if keys.is_empty() || dir.join("default.json").is_file() {
            keys.push("default".to_string());
        }
        keys
    }

    /// Resolve the selection and the listed accounts from one directory scan.
    /// Load the selected file once, even if the requested UID has no row yet.
    pub(super) fn response(
        self,
        root: &Path,
        requested: Option<String>,
        read: impl FnOnce(&Path, &str) -> Result<Value, String>,
        summary: impl Fn(&Path, &str, Option<&Value>) -> Result<Value, String>,
    ) -> Result<Value, String> {
        let multi = multi_account_stats_enabled_in(root);
        let mut keys = self.keys(root);
        let selected = resolve_key(requested, multi, || keys.first().cloned());
        if (!multi || selected == "default") && !keys.iter().any(|k| k == "default") {
            keys.push("default".to_string());
        }
        let stats = read(&self.path(root, &selected)?, &selected)?;
        let mut accounts = Vec::with_capacity(keys.len());
        for key in keys {
            let loaded = (key == selected).then_some(&stats);
            accounts.push(summary(&self.path(root, &key)?, &key, loaded)?);
        }
        Ok(stats_response(&selected, multi, accounts, stats))
    }

    pub(super) fn lock(self, root: &Path) -> Result<File, String> {
        lock_file(&self.dir(root).join("store.lock"), self.name())
    }

    /// The caller refreshes summaries after this returns. A sibling's migration
    /// may then take the same lock without recursively locking this store.
    pub(super) fn clear(
        self,
        root: &Path,
        requested: Option<String>,
        reset: impl FnOnce(&str, Option<Value>) -> Value,
    ) -> Result<String, String> {
        // Only an omitted key may choose a default for a destructive operation.
        let key = match requested {
            Some(key) => key.trim().to_owned(),
            None => resolve_key(None, multi_account_stats_enabled_in(root), || {
                self.keys(root).into_iter().next()
            }),
        };
        let path = self.path(root, &key)?;
        fs::create_dir_all(self.dir(root)).map_err(|_| format!("无法创建{}目录。", self.name()))?;
        let _lock = self.lock(root)?;
        let current = read_json(&path).map_err(|error| self.unread(error))?;
        if current
            .as_ref()
            .is_some_and(|doc| !self.supports(doc, &key))
        {
            return Err(format!("{}账本与当前账号或版本不匹配。", self.name()));
        }
        let bytes = serde_json::to_vec_pretty(&reset(&key, current))
            .map_err(|_| format!("{}编码失败。", self.name()))?;
        write_atomic(&path, bytes).map_err(|_| format!("无法重置{}文件。", self.name()))?;
        Ok(key)
    }

    pub(super) fn remove(self, root: &Path, key: &str) -> Result<(), String> {
        if !self.dir(root).is_dir() {
            return Ok(());
        }
        let path = self.path(root, key)?;
        let _lock = self.lock(root)?;
        match fs::remove_file(&path) {
            Ok(()) => Ok(()),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(err) => Err(format!("无法删除{}文件: {err}", self.name())),
        }
    }
}

pub(super) fn account_summary(key: &str, days: usize, updated: &Value) -> Value {
    let uid = account_uid(key);
    let label = uid
        .map(|uid| format!("UID {uid}"))
        .unwrap_or_else(|| "默认记录".to_string());
    json!({"key": key, "uid": uid, "label": label, "days_count": days, "updated_at": updated})
}

pub(super) fn stats_response(
    selected: &str,
    multi: bool,
    accounts: Vec<Value>,
    stats: Value,
) -> Value {
    // Move the full ledger into the result. json! would serialize it by reference.
    let mut result = json!({"selected_key": selected, "multi_account_enabled": multi});
    result["accounts"] = Value::Array(accounts);
    result["stats"] = stats;
    result
}

fn resolve_key(
    account_key: Option<String>,
    multi_account_enabled: bool,
    first_key: impl FnOnce() -> Option<String>,
) -> String {
    let requested = account_key
        .as_deref()
        .map(str::trim)
        .filter(|k| !k.is_empty() && (*k == "default" || valid_account_key(k)))
        .map(str::to_string);
    requested.unwrap_or_else(|| {
        if !multi_account_enabled {
            return "default".to_string();
        }
        first_key().unwrap_or_else(|| "default".to_string())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::make_temp_root;

    #[test]
    fn a_new_uid_during_the_read_only_affects_the_next_selection() {
        let root = make_temp_root("selection");
        let store = Ledger::Harvest;
        let dir = store.dir(&root).join("CN");
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("2.json"), "{}").unwrap();
        let response = store
            .response(
                &root,
                None,
                |path, key| {
                    assert_eq!(key, "CN:2");
                    assert_eq!(path, dir.join("2.json"));
                    fs::write(dir.join("1.json"), "{}").unwrap();
                    Ok(json!({"rev": 3}))
                },
                |_, key, doc| {
                    assert_eq!(doc.unwrap()["rev"], 3);
                    Ok(json!(key))
                },
            )
            .unwrap();
        assert_eq!(response["selected_key"], "CN:2");
        assert_eq!(response["accounts"], json!(["CN:2"]));
        assert_eq!(store.keys(&root), ["CN:1", "CN:2"]);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn invalid_clear_requests_cannot_fall_back_to_a_different_account() {
        let root = make_temp_root("clear");
        for store in [Ledger::Fishing, Ledger::Harvest] {
            let dir = store.dir(&root).join("CN");
            fs::create_dir_all(&dir).unwrap();
            let path = dir.join("1.json");
            let original = json!({"schema_version":1, "account_key":"CN:1", "days":{}, "kinds":{}});
            fs::write(&path, original.to_string()).unwrap();
            for bad in ["", " ", "CN:", "CN:../1", "CN:1/2", "1", "cn:1"] {
                assert!(store
                    .clear(&root, Some(bad.into()), |_, _| panic!("unexpected reset"))
                    .is_err());
            }
            assert_eq!(read_json(&path).unwrap().unwrap(), original);
            for (request, expected) in [
                (None, "CN:1"),
                (Some(" CN:42 "), "CN:42"),
                (Some("default"), "default"),
            ] {
                let chosen = store
                    .clear(&root, request.map(str::to_owned), |key, _| {
                        assert_eq!(key, expected);
                        json!({"schema_version":1,"account_key":key,"days":{},"kinds":{}})
                    })
                    .unwrap();
                assert_eq!(chosen, expected);
                let written = read_json(&store.path(&root, expected).unwrap())
                    .unwrap()
                    .unwrap();
                assert_eq!(written["account_key"], expected);
            }
            for incompatible in [
                r#"{"schema_version":2}"#,
                r#"{"schema_version":1,"account_key":"CN:2","days":{},"kinds":{}}"#,
                "{",
            ] {
                fs::write(&path, incompatible).unwrap();
                assert!(store
                    .clear(&root, Some("CN:1".into()), |_, _| panic!("foreign reset"))
                    .is_err());
                assert_eq!(fs::read_to_string(&path).unwrap(), incompatible);
            }
        }
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn explicit_and_single_account_selections_do_not_need_a_directory_lookup() {
        assert_eq!(
            resolve_key(Some(" CN:42 ".into()), true, || panic!("unexpected lookup")),
            "CN:42"
        );
        assert_eq!(
            resolve_key(None, false, || panic!("unexpected lookup")),
            "default"
        );
        assert_eq!(
            resolve_key(Some("invalid".into()), true, || Some("CN:7".into())),
            "CN:7"
        );
    }
}

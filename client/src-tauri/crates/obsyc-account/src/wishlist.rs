//! One account's wishlist: which furniture and clothing it wants, how many of each, and whether a
//! piece that can be both crafted and bought is to be bought. Furniture and clothing never share
//! an item id, so one list holds both.
//!
//! Stored in `config/wishlist` (`account_files`). The desktop and web clients edit it.
use serde_json::{json, Map, Value};

use super::account_files::{now, LockedFiles};
pub(super) use super::account_files::WISHLIST as FILES;
use super::entries::{as_it_stands, Entries, Form, Part};

/// `{"wishes": {"<item id>": wish}}`
pub(super) const FORM: Form = Form { version: 1, parts: &[WISHES], whole: false, from_earlier: |file| file, told: as_it_stands };
const WISHES: Part = Part { name: "wishes", depth: 1, read: read_wish };
const MAX_WISHES: usize = 2048;
const MAX_COUNT: u64 = 999;
const MAX_ID_LEN: usize = 10;
const WAYS: [&str; 2] = ["craft", "glenn"];

fn valid_item_id(id: &str) -> bool {
    !id.is_empty() && id.len() <= MAX_ID_LEN && id.bytes().all(|b| b.is_ascii_digit())
}

/// `{"count": 1..=999, "way"?: "craft" | "glenn"}`; without `way` the client uses its default.
fn read_wish(id: &[&str], value: &Value) -> Option<Value> {
    let wish = value.as_object().filter(|_| valid_item_id(id[0]))?;
    if wish.keys().any(|key| key != "count" && key != "way") {
        return None;
    }
    let count = wish.get("count")?.as_u64().filter(|n| (1..=MAX_COUNT).contains(n))?;
    match wish.get("way") {
        None | Some(Value::Null) => Some(json!({ "count": count })),
        Some(way) => {
            let way = way.as_str().filter(|way| WAYS.contains(way))?;
            Some(json!({ "count": count, "way": way }))
        }
    }
}

/// Apply `{item id: {"count", "way"?} | null}` to one account's list: each piece is set or
/// removed on its own, so two clients editing different pieces keep each other's changes.
pub(super) fn update(locked: &LockedFiles, key: &str, entries: &mut Entries, changes: &Map<String, Value>) -> Result<(), String> {
    entries.change(&WISHES, changes).ok_or("愿望单的内容无效。")?;
    if entries.count(&[WISHES.name]) > MAX_WISHES {
        return Err(format!("愿望单最多 {MAX_WISHES} 种物品。"));
    }
    FILES.save(locked, key, &entries.file(&FORM, &now()))
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use super::*;
    use crate::account_records::AccountRecord;
    use crate::account_rules::DEFAULT_KEY;

    const ACCOUNT: &str = "CN:100000001";

    struct TempRoot(PathBuf);

    impl Drop for TempRoot {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// Whose list it is, and what is on it.
    fn list(mut told: Value) -> Value {
        told.as_object_mut().unwrap().remove("accounts");
        told
    }

    fn read_in(root: &Path, key: Option<&str>) -> Result<Value, String> {
        AccountRecord::wishlist.read(root, key).map(list)
    }

    fn update(root: &Path, key: &str, changes: Value) -> Result<Value, String> {
        AccountRecord::wishlist.update(root, key, changes.as_object().unwrap()).map(list)
    }

    fn sign_in(root: &Path, key: &str) {
        let dir = root.join("config/accounts");
        std::fs::create_dir_all(&dir).unwrap();
        let index = json!({ "active_game_account": key }).to_string();
        std::fs::write(dir.join("index.json"), index).unwrap();
    }

    #[test]
    fn pieces_are_set_and_removed_one_at_a_time() {
        let temp = TempRoot(crate::make_temp_root("wishes"));
        let root = &temp.0;
        sign_in(root, ACCOUNT);
        assert_eq!(
            read_in(root, None).unwrap(),
            json!({ "account_key": ACCOUNT, "wishes": {} })
        );
        update(root, ACCOUNT, json!({ "1001": { "count": 2 } })).unwrap();
        update(root, ACCOUNT, json!({ "1002": { "count": 1, "way": "glenn" } })).unwrap();
        update(root, ACCOUNT, json!({ "1001": { "count": 3, "way": null }, "9": null })).unwrap();
        let wishes = json!({ "1001": { "count": 3 }, "1002": { "count": 1, "way": "glenn" } });
        assert_eq!(read_in(root, None).unwrap()["wishes"], wishes);
        let saved = update(root, ACCOUNT, json!({ "1001": null })).unwrap();
        assert_eq!(saved["wishes"], json!({ "1002": { "count": 1, "way": "glenn" } }));
    }

    #[test]
    fn the_list_is_locked_apart_from_the_cooking_records() {
        let temp = TempRoot(crate::make_temp_root("wishes-lock"));
        let root = &temp.0;
        update(root, ACCOUNT, json!({ "1001": { "count": 1 } })).unwrap();
        read_in(root, None).unwrap();
        assert!(root.join("config/wishlist/store.lock").exists());
        assert!(!root.join("config/cuisine").exists());
        std::fs::remove_dir_all(root.join("config/wishlist")).unwrap();
        std::fs::create_dir_all(root.join("config/wishlist/store.lock")).unwrap();
        assert_eq!(read_in(root, None).unwrap_err(), "无法打开愿望单锁文件。");
    }

    #[test]
    fn the_first_known_account_takes_over_the_list_made_without_one() {
        let temp = TempRoot(crate::make_temp_root("wishes-default"));
        let root = &temp.0;
        update(root, DEFAULT_KEY, json!({ "1001": { "count": 2 } })).unwrap();
        sign_in(root, ACCOUNT);
        let seen = read_in(root, None).unwrap();
        assert_eq!(seen, json!({ "account_key": ACCOUNT, "wishes": { "1001": { "count": 2 } } }));
        update(root, ACCOUNT, json!({ "1002": { "count": 1 } })).unwrap();
        assert_eq!(
            read_in(root, None).unwrap()["wishes"],
            json!({ "1001": { "count": 2 }, "1002": { "count": 1 } })
        );
        sign_in(root, "CN:100000002");
        assert_eq!(read_in(root, None).unwrap()["wishes"], json!({}));
    }

    #[test]
    fn looking_at_the_list_is_enough_to_take_it_over() {
        let temp = TempRoot(crate::make_temp_root("wishes-look"));
        let root = &temp.0;
        let other = "CN:100000002";
        let wishes = || read_in(root, None).unwrap()["wishes"].clone();
        let two = json!({ "1101": { "count": 2 } });
        update(root, DEFAULT_KEY, two.clone()).unwrap();
        sign_in(root, ACCOUNT);
        assert_eq!(wishes(), two);
        assert!(!FILES.path(root, DEFAULT_KEY).exists());
        // An edit still on its way from before the account was known goes to the account.
        let saved = update(root, DEFAULT_KEY, json!({ "1103": { "count": 1 } })).unwrap();
        let two = json!({ "1101": { "count": 2 }, "1103": { "count": 1 } });
        assert_eq!(saved, json!({ "account_key": DEFAULT_KEY, "wishes": two }));
        assert_eq!(wishes(), two);
        assert!(!FILES.path(root, DEFAULT_KEY).exists());
        // The second account starts with a list of its own.
        sign_in(root, other);
        assert_eq!(wishes(), json!({}));
        update(root, other, json!({ "1102": { "count": 1 } })).unwrap();
        assert_eq!(wishes(), json!({ "1102": { "count": 1 } }));
        sign_in(root, ACCOUNT);
        assert_eq!(wishes(), two);
        sign_in(root, other);
        assert_eq!(wishes(), json!({ "1102": { "count": 1 } }));
    }

    #[test]
    fn a_default_list_that_does_not_read_is_not_taken_over() {
        let temp = TempRoot(crate::make_temp_root("wishes-default-bad"));
        let root = &temp.0;
        update(root, DEFAULT_KEY, json!({ "1101": { "count": 2 } })).unwrap();
        let path = FILES.path(root, DEFAULT_KEY);
        std::fs::write(&path, r#"{"schema_version": 2, "wishes": {}}"#).unwrap();
        sign_in(root, ACCOUNT);
        assert!(read_in(root, None).is_err());
        assert!(path.exists() && !FILES.path(root, ACCOUNT).exists());
    }

    #[test]
    fn bad_changes_and_bad_files_are_refused_and_nothing_is_written() {
        let temp = TempRoot(crate::make_temp_root("wishes-bad"));
        let root = &temp.0;
        update(root, ACCOUNT, json!({ "1001": { "count": 2 } })).unwrap();
        let path = FILES.path(root, ACCOUNT);
        let before = std::fs::read(&path).unwrap();
        for changes in [
            json!({ "../x": { "count": 1 } }),
            json!({ "1002": { "count": 0 } }),
            json!({ "1002": { "count": 1000 } }),
            json!({ "1002": { "count": 1, "way": "gacha" } }),
            json!({ "1002": { "count": 1, "note": "" } }),
            json!({ "1002": 1 }),
        ] {
            assert!(update(root, ACCOUNT, changes.clone()).is_err(), "{changes}");
        }
        assert!(update(root, "CN:../x", json!({})).is_err());
        assert_eq!(std::fs::read(&path).unwrap(), before);
        for text in [
            r#"{"schema_version": 2, "wishes": {}}"#,
            r#"{"schema_version": 1, "wishes": [1001]}"#,
        ] {
            std::fs::write(&path, text).unwrap();
            assert!(update(root, ACCOUNT, json!({ "1002": { "count": 1 } })).is_err(), "{text}");
            assert_eq!(std::fs::read_to_string(&path).unwrap(), text);
        }
    }
}

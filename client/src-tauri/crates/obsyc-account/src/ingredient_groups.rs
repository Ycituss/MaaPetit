//! The ingredient groups of 自动做菜: named sets of ingredients that any slot of any dish in a
//! cooking plan can use, each ingredient with its own star limit.
//!
//! Stored in `config/cuisine/ingredient_groups.json`, one list for every account (`account_files`).
//! The desktop and web clients edit it; the agent only reads it. The built-in groups (by ingredient
//! category) are not stored: both sides work them out from the ingredient tags.
use std::path::Path;

use serde_json::{json, Map, Value};

use super::account_files::{now, LockedFiles};
pub(super) use super::account_files::INGREDIENT_GROUPS as FILES;
use super::entries::{as_it_stands, Entries, Form, Part, Told};
use super::materials::valid_material_id;

/// Read as a whole or not at all: a group left out would look deleted, and the plans using it would cook with other ingredients.
pub(super) const FORM: Form = Form { version: 1, parts: &[GROUPS], whole: true, from_earlier: |file| file, told };
/// `[{"id", "name", "items"}]`, in the order they were made.
const GROUPS: Part = Part {
    name: "groups",
    depth: 0,
    read: |_, groups| groups.as_array()?.iter().map(|group| clean_group(group.get("id")?.as_str()?, group)).collect(),
};
const MAX_GROUPS: usize = 50;
const MAX_ITEMS: usize = 1024;
const MAX_NAME_CHARS: usize = 24;
const MAX_ID_LEN: usize = 32;
/// Every stored group's id starts with this, so it can never name a built-in one.
const ID_PREFIX: &str = "u-";

fn valid_group_id(id: &str) -> bool {
    id.len() > ID_PREFIX.len()
        && id.len() <= MAX_ID_LEN
        && id.starts_with(ID_PREFIX)
        && id
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

/// `{"id": material id, "max_stars"?: 1..=3}`: without `max_stars` the plan's own star range counts.
fn clean_item(value: &Value) -> Option<Value> {
    let item = value.as_object()?;
    if item.keys().any(|key| key != "id" && key != "max_stars") {
        return None;
    }
    let id = item.get("id")?.as_str().filter(|id| valid_material_id(id))?;
    match item.get("max_stars") {
        None | Some(Value::Null) => Some(json!({ "id": id })),
        Some(stars) => {
            let stars = stars.as_u64().filter(|s| (1..=3).contains(s))?;
            Some(json!({ "id": id, "max_stars": stars }))
        }
    }
}

fn clean_group(id: &str, value: &Value) -> Option<Value> {
    let name = value.get("name")?.as_str()?.trim();
    if name.is_empty()
        || name.chars().count() > MAX_NAME_CHARS
        || name.chars().any(char::is_control)
        || !valid_group_id(id)
    {
        return None;
    }
    let raw = value.get("items")?.as_array()?;
    if raw.len() > MAX_ITEMS {
        return None;
    }
    let items = raw.iter().map(clean_item).collect::<Option<Vec<_>>>()?;
    let mut ids: Vec<&str> = items.iter().filter_map(|item| item["id"].as_str()).collect();
    ids.sort_unstable();
    if ids.windows(2).any(|pair| pair[0] == pair[1]) {
        return None;
    }
    Some(json!({ "id": id, "name": name, "items": items }))
}

fn groups_in(entries: &Entries) -> Vec<Value> {
    entries.get(&[GROUPS.name]).and_then(Value::as_array).cloned().unwrap_or_default()
}

/// No group was made yet, and that is known: an empty list.
fn told(form: &Form, entries: &Entries, root: &Path, key: &str) -> Result<Told, String> {
    let mut told = as_it_stands(form, entries, root, key)?;
    told.insert(GROUPS.name.into(), groups_in(entries).into());
    Ok(told)
}

/// Apply `{group id: {"name", "items"} | null}`: each group is added at the end, replaced in
/// place, or removed, so two clients editing different groups keep each other's changes.
pub(super) fn update(locked: &LockedFiles, key: &str, entries: &mut Entries, changes: &Map<String, Value>) -> Result<(), String> {
    let mut groups = groups_in(entries);
    for (id, change) in changes {
        let at = groups.iter().position(|group| group["id"] == json!(id));
        if change.is_null() {
            if let Some(at) = at {
                groups.remove(at);
            }
            continue;
        }
        let group = clean_group(id, change).ok_or("食材组的名称或食材无效。")?;
        match at {
            Some(at) => groups[at] = group,
            None => groups.push(group),
        }
    }
    if groups.len() > MAX_GROUPS {
        return Err(format!("食材组最多 {MAX_GROUPS} 个。"));
    }
    entries.set(&[GROUPS.name], Some(groups.into()));
    FILES.save(locked, key, &entries.file(&FORM, &now()))
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;
    use crate::account_records::AccountRecord;
    use crate::account_rules::DEFAULT_KEY;

    struct TempRoot(PathBuf);

    impl Drop for TempRoot {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn groups_path(root: &Path) -> PathBuf {
        FILES.path(root, DEFAULT_KEY)
    }

    fn read(root: &Path) -> Result<Value, String> {
        AccountRecord::ingredient_groups.read(root, None)
    }

    fn update(root: &Path, changes: Value) -> Result<Value, String> {
        AccountRecord::ingredient_groups.update(root, DEFAULT_KEY, changes.as_object().unwrap())
    }

    fn ids(value: &Value) -> Vec<&str> {
        value["groups"]
            .as_array()
            .unwrap()
            .iter()
            .map(|group| group["id"].as_str().unwrap())
            .collect()
    }

    #[test]
    fn groups_are_added_replaced_in_place_and_removed() {
        let temp = TempRoot(crate::make_temp_root("groups"));
        let root = &temp.0;
        assert_eq!(read(root).unwrap(), json!({ "account_key": "default", "accounts": [], "groups": [] }));
        update(root, json!({ "u-a": { "name": " 下饭鱼 ", "items": [{ "id": "41002", "max_stars": 1 }, { "id": "41006" }] } })).unwrap();
        update(root, json!({ "u-b": { "name": "蔬菜", "items": [] } })).unwrap();
        let saved = read(root).unwrap();
        assert_eq!(ids(&saved), ["u-a", "u-b"]);
        assert_eq!(
            saved["groups"][0],
            json!({ "id": "u-a", "name": "下饭鱼", "items": [{ "id": "41002", "max_stars": 1 }, { "id": "41006" }] })
        );
        let saved = update(root, json!({ "u-a": { "name": "鱼", "items": [{ "id": "41006", "max_stars": null }] } })).unwrap();
        assert_eq!(ids(&saved), ["u-a", "u-b"]);
        assert_eq!(saved["groups"][0]["items"], json!([{ "id": "41006" }]));
        assert_eq!(ids(&update(root, json!({ "u-a": null, "u-gone": null })).unwrap()), ["u-b"]);
    }

    #[test]
    fn bad_groups_are_refused_and_nothing_is_written() {
        let temp = TempRoot(crate::make_temp_root("groups-bad"));
        let root = &temp.0;
        update(root, json!({ "u-a": { "name": "鱼", "items": [{ "id": "41002" }] } })).unwrap();
        let before = std::fs::read(groups_path(root)).unwrap();
        for (id, group) in [
            ("any_fish", json!({ "name": "鱼", "items": [] })),
            ("u-", json!({ "name": "鱼", "items": [] })),
            ("u-A/..", json!({ "name": "鱼", "items": [] })),
            ("u-b", json!({ "name": "  ", "items": [] })),
            ("u-b", json!({ "name": "长".repeat(25), "items": [] })),
            ("u-b", json!({ "name": "鱼" })),
            ("u-b", json!({ "name": "鱼", "items": [{ "id": "鱼" }] })),
            ("u-b", json!({ "name": "鱼", "items": [{ "id": "41002", "max_stars": 4 }] })),
            ("u-b", json!({ "name": "鱼", "items": [{ "id": "41002", "stars": 1 }] })),
            ("u-b", json!({ "name": "鱼", "items": [{ "id": "41002" }, { "id": "41002" }] })),
        ] {
            let mut changes = Map::new();
            changes.insert(id.to_string(), group.clone());
            assert!(update(root, Value::Object(changes)).is_err(), "{id} {group}");
        }
        let many: Map<String, Value> = (0..MAX_GROUPS)
            .map(|n| (format!("u-{n}"), json!({ "name": "组", "items": [] })))
            .collect();
        assert!(update(root, Value::Object(many)).is_err());
        assert_eq!(std::fs::read(groups_path(root)).unwrap(), before);
    }

    #[test]
    fn a_file_that_does_not_read_is_reported_not_overwritten() {
        let temp = TempRoot(crate::make_temp_root("groups-file"));
        let root = &temp.0;
        std::fs::create_dir_all(FILES.dir(root)).unwrap();
        for text in [
            r#"{"schema_version": 2, "groups": []}"#,
            r#"{"schema_version": 1}"#,
            r#"{"schema_version": 1, "groups": [{"id": "u-a", "name": "鱼"}]}"#,
        ] {
            std::fs::write(groups_path(root), text).unwrap();
            assert!(read(root).is_err(), "{text}");
            assert!(update(root, json!({ "u-b": { "name": "菜", "items": [] } })).is_err());
            assert_eq!(std::fs::read_to_string(groups_path(root)).unwrap(), text);
        }
    }
}

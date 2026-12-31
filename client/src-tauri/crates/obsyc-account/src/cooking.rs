//! Per-account cooking record: the cooking level, each recipe's state, and the dishes ticked as
//! collected in the workbench (or synced from 万象收藏).
//!
//! Stored in `config/cuisine` (`account_files`). The desktop and web clients edit it by hand, what a scan
//! of the recipes found goes in here (`keep_recipes`), and the agent (`cooking/record.py`) writes what it
//! cooked to the same file. How many there are of each ingredient is no part of it: whoever wants to know
//! asks the `backpack`.
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::LazyLock;

use serde::Deserialize;
use serde_json::{json, Map, Value};

pub(crate) use super::account_files::COOKING as FILES;
use super::account_files::{now, LockedFiles};
use super::backpack::{self, bring_in_ingredients};
use super::entries::{as_it_stands, Entries, Form, Part, Told};
use super::materials::valid_material_id;
use super::reading::{Found, Kept, NotKept};

pub(crate) const FORM: Form = Form { version: 1, parts: &[LEVEL, RECIPES, COLLECTED, COLLECTED_RECIPES], whole: false, from_earlier, told };
const LEVEL: Part = Part { name: "cooking_level", depth: 0, read: |_, level| clean_level(level) };
/// `{"<recipe id>": entry}`. What a later version added to an entry stays in it.
const RECIPES: Part = Part {
    name: "recipes",
    depth: 1,
    read: |names, stored| {
        let known = clean_entry(stored).filter(|_| valid_recipe_id(names[0]))?;
        let mut entry = stored.clone();
        for (name, usual) in known.as_object()? {
            entry.as_object_mut()?.entry(name).or_insert(usual.clone());
        }
        Some(entry)
    },
};
/// The ingredients that are collected, as the clients wrote them here until the host had the marks of the handbooks (`marks`). It stays
/// in the file, no client is told of it, and nobody changes it any more: the agent goes by it as long as the account has no marks
/// (`cooking/collected.py`). Read as a whole or not at all: an ingredient that is not on the list counts as not collected.
const COLLECTED: Part = Part { name: "collected", depth: 0, read: |_, list| lists_ingredients(list).then(|| list.clone()) };
/// Ticked one dish at a time, so the list keeps an item that is no name (`told`): as a whole it would be replaced by the
/// next tick.
const COLLECTED_RECIPES: Part = Part {
    name: "collected_recipes",
    depth: 0,
    read: |_, list| (list.is_null() || list["items"].is_array()).then(|| list.clone()),
};
const MAX_COOKING_LEVEL: u64 = 99;
const MAX_RECIPE_ID_LEN: usize = 64;
const MAX_RECIPES: usize = 1024;
const STATES: [&str; 2] = ["locked", "unlocked"];
const SOURCES: [&str; 2] = ["manual", "scan"];
/// In-game proficiency of an unlocked recipe: 0 to master (待掌握, never cooked), 1 beginner,
/// 2 proficient, 3 skilled, 4 perfect.
const MAX_PROFICIENCY: u64 = 4;
/// Material categories that 万象收藏 covers. Forage and basic materials are not in it.
const COLLECTED_CATEGORIES: [&str; 4] = ["aquatic", "coastal", "crop", "flower"];

/// The names that dishes had before, each with the one of today. The agent and the pages read the same table.
static RENAMED: LazyLock<BTreeMap<String, String>> = LazyLock::new(|| {
    serde_json::from_str(include_str!("../../../../../resource/data/cuisine_renamed.json")).expect("invalid table of renamed dishes")
});

/// The ingredients that an earlier version kept in this file belong to the backpack now, which knows them there (`EARLIER_PLACE`).
fn from_earlier(mut file: Value) -> Value {
    if let Some(fields) = file.as_object_mut() {
        fields.remove(backpack::EARLIER_PLACE);
    }
    by_names_of_today(file)
}

/// A dish that the game has renamed since stands in the record under its old name. When it is there under both, what was
/// changed last counts. The agent reads it the same way (`cooking/record.py`).
fn by_names_of_today(mut file: Value) -> Value {
    if let Some(dishes) = file.get_mut(RECIPES.name).and_then(Value::as_object_mut) {
        for (old, new) in RENAMED.iter() {
            let Some(entry) = dishes.remove(old) else { continue };
            if dishes.get(new).is_none_or(|known| entry["updated_at"].as_str() > known["updated_at"].as_str()) {
                dishes.insert(new.clone(), entry);
            }
        }
    }
    let collected = file.get_mut(COLLECTED_RECIPES.name).and_then(|list| list.get_mut("items"));
    for item in collected.and_then(Value::as_array_mut).into_iter().flatten() {
        if let Some(new) = item.as_str().and_then(|name| RENAMED.get(name)) {
            *item = json!(new);
        }
    }
    file
}

fn valid_recipe_id(id: &str) -> bool {
    !id.is_empty() && id.len() <= MAX_RECIPE_ID_LEN && !id.chars().any(char::is_control)
}

/// Normalize one recipe entry. `None` means the entry is invalid.
fn clean_entry(value: &Value) -> Option<Value> {
    let state = value
        .get("state")?
        .as_str()
        .filter(|s| STATES.contains(s))?;
    let proficiency = match value.get("proficiency") {
        None | Some(Value::Null) => Value::Null,
        Some(level) => {
            let level = level
                .as_u64()
                .filter(|l| (0..=MAX_PROFICIENCY).contains(l))?;
            if state != "unlocked" {
                return None;
            }
            json!(level)
        }
    };
    let source = value
        .get("source")
        .and_then(Value::as_str)
        .filter(|s| SOURCES.contains(s))
        .unwrap_or("manual");
    let updated_at = value
        .get("updated_at")
        .and_then(Value::as_str)
        .map(str::to_string);
    Some(
        json!({ "state": state, "proficiency": proficiency, "source": source, "updated_at": updated_at }),
    )
}

/// `{"items": ["<material id>"], "categories": [...], "source", "updated_at"}`, or null. The categories are those of which
/// the items are all that is collected.
fn lists_ingredients(list: &Value) -> bool {
    let all = |part: &str, known: fn(&str) -> bool| list[part].as_array().is_some_and(|names| names.iter().all(|name| name.as_str().is_some_and(known)));
    list.is_null() || all("items", valid_material_id) && all("categories", |category| COLLECTED_CATEGORIES.contains(&category))
}

/// A dish on the list of those collected in the handbook, `{"items": ["<recipe id>"], "since": {"<recipe id>": since when it
/// is there}, "updated_at"}`: ticked by hand in the workbench or synced from 万象收藏. A record without the list reads as null.
/// Before there was `since`, a dish was there at the latest when the list was changed last.
fn dish_name(item: &Value) -> Option<&str> {
    item.as_str().filter(|id| valid_recipe_id(id))
}

fn clean_level(value: &Value) -> Option<Value> {
    match value {
        Value::Null => Some(Value::Null),
        level => level
            .as_u64()
            .filter(|l| (1..=MAX_COOKING_LEVEL).contains(l))
            .map(|l| json!(l)),
    }
}

/// What a client gets: the entries. An item on the list of dishes that is no name is one more that could not be read.
fn told(form: &Form, entries: &Entries, root: &Path, key: &str) -> Result<Told, String> {
    let mut told = as_it_stands(form, entries, root, key)?;
    told.remove(COLLECTED.name);
    if let Some(Value::Array(items)) = told.get_mut(COLLECTED_RECIPES.name).and_then(|list| list.get_mut("items")) {
        let no_names = items.iter().filter(|item| dish_name(item).is_none()).count();
        items.retain(|item| dish_name(item).is_some());
        if no_names > 0 {
            told.insert("left_out".into(), json!(entries.left_out() + no_names));
        }
    }
    Ok(told)
}

/// Apply `{"cooking_level"?: n|null, "recipes"?: {id: entry|null}, "collected_recipes"?: {recipe id: bool}}`. `recipes` and
/// `collected_recipes` change one entry at a time (hand edits in the workbench).
pub(super) fn update(locked: &LockedFiles, key: &str, entries: &mut Entries, changes: &Map<String, Value>) -> Result<(), String> {
    if changes.keys().any(|name| ![LEVEL.name, RECIPES.name, COLLECTED_RECIPES.name].contains(&name.as_str())) {
        return Err("料理记录修改格式无效。".into());
    }
    let stamp = now();
    entries.by_hand(&stamp, &[LEVEL.name, RECIPES.name]);
    if let Some(level) = changes.get(LEVEL.name) {
        entries.set(&[LEVEL.name], Some(clean_level(level).ok_or("烹饪等级无效。")?));
    }
    if let Some(changes) = changes.get(RECIPES.name) {
        edit_recipes(entries, changes, &stamp)?;
    }
    if let Some(changes) = changes.get(COLLECTED_RECIPES.name) {
        edit_collected_recipes(entries, changes, &stamp)?;
    }
    save(locked, key, entries, &stamp)
}

/// Every change ends here: the file is written without the ingredients that an earlier version left in it, so they go where they belong first.
fn save(locked: &LockedFiles, key: &str, entries: &Entries, at: &str) -> Result<(), String> {
    bring_in_ingredients(locked, key)?;
    FILES.save(locked, key, &entries.file(&FORM, at))
}

/// What 「扫描料理菜谱」 found on the list of recipes, tab by tab. Of a dish that is in neither of the two the scan could not tell.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RecipeList {
    /// Null when it did not read.
    cooking_level: Option<u64>,
    /// Each with its proficiency, null when the card was not clear.
    unlocked: BTreeMap<String, Option<u64>>,
    locked: BTreeSet<String>,
}

pub(super) fn keep_recipes(root: &Path, mut scan: Found) -> Result<Kept, NotKept> {
    let RecipeList { cooking_level, unlocked, locked } = scan.read()?;
    if cooking_level.is_none() && unlocked.is_empty() && locked.is_empty() {
        return Err(NotKept::Nothing);
    }
    let mut record = scan.open(root, &FILES, &FORM)?;
    record.put(|locked_files, key, entries, at| {
        let known = |dish: &str| entries.get(&[RECIPES.name, dish]);
        let entry = |state: &str, proficiency: Value| json!({ "state": state, "proficiency": proficiency, "source": "scan", "updated_at": at });
        let mut dishes: Map<String, Value> = locked.into_iter().map(|dish| (dish, entry("locked", Value::Null))).collect();
        for (dish, proficiency) in unlocked {
            // A card that was not clear says that the dish is unlocked, and nothing against what is known of it.
            let before = || known(&dish).filter(|known| known["state"] == "unlocked").map(|known| known["proficiency"].clone());
            let proficiency = proficiency.map(Value::from).or_else(before).unwrap_or_default();
            dishes.insert(dish, entry("unlocked", proficiency));
        }
        let dishes = entries.untouched(&RECIPES, dishes);
        entries.change(&RECIPES, &dishes).ok_or("菜谱扫描结果格式无效。")?;
        if entries.count(&[RECIPES.name]) > MAX_RECIPES {
            return Err("料理记录条目过多。".to_string());
        }
        let level = cooking_level.and_then(|level| clean_level(&json!(level)));
        if let Some(level) = level.filter(|_| !entries.touched.contains_key(LEVEL.name)) {
            entries.set(&[LEVEL.name], Some(level));
        }
        save(locked_files, key, entries, at)
    })?;
    record.kept()
}

/// Set or forget single recipes: `{"<recipe id>": entry | null}`.
fn edit_recipes(entries: &mut Entries, changes: &Value, stamp: &str) -> Result<(), String> {
    for (id, change) in changes.as_object().ok_or("料理记录修改格式无效。")? {
        if !valid_recipe_id(id) {
            return Err("菜谱编号无效。".into());
        }
        let mut entry = None;
        if !change.is_null() {
            let mut cleaned = clean_entry(change).ok_or("菜谱状态无效。")?;
            cleaned["updated_at"] = json!(stamp);
            entry = Some(cleaned);
        }
        entries.set(&[RECIPES.name, id], entry);
    }
    if entries.count(&[RECIPES.name]) > MAX_RECIPES {
        return Err("料理记录条目过多。".into());
    }
    Ok(())
}

/// Tick or untick collected dishes: `{"<recipe id>": true | false}`.
fn edit_collected_recipes(entries: &mut Entries, changes: &Value, stamp: &str) -> Result<(), String> {
    let changes = changes.as_object().ok_or("图鉴收集修改格式无效。")?;
    let mut list = entries.get(&[COLLECTED_RECIPES.name]).filter(|list| list.is_object()).cloned().unwrap_or_else(|| json!({}));
    let stored = list["items"].as_array().cloned().unwrap_or_default();
    let (names, others): (Vec<_>, Vec<_>) = stored.into_iter().partition(|item| dish_name(item).is_some());
    let mut ids: BTreeSet<String> = names.iter().filter_map(dish_name).map(str::to_string).collect();
    let known = |id: &String| list["since"].get(id).unwrap_or(&list["updated_at"]).clone();
    let mut since: Map<String, Value> = ids.iter().map(|id| (id.clone(), known(id))).collect();
    for (id, collected) in changes {
        if !valid_recipe_id(id) {
            return Err("菜谱编号无效。".into());
        }
        if !collected.as_bool().ok_or("图鉴收集修改格式无效。")? {
            ids.remove(id);
            since.remove(id);
        } else if ids.insert(id.clone()) {
            since.insert(id.clone(), json!(stamp));
        }
    }
    if ids.len() > MAX_RECIPES {
        return Err("料理记录条目过多。".into());
    }
    list["items"] = ids.into_iter().map(Value::from).chain(others).collect();
    list["since"] = json!(since);
    list["updated_at"] = json!(stamp);
    entries.set(&[COLLECTED_RECIPES.name], Some(list));
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;
    use crate::account_records::AccountRecord;
    use obsyc_storage::read_json;

    /// A scratch app data folder, removed when the test ends, also when it fails.
    struct TempRoot(PathBuf);

    impl std::ops::Deref for TempRoot {
        type Target = Path;

        fn deref(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempRoot {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn temp_root(label: &str) -> TempRoot {
        let dir = crate::make_temp_root(label);
        std::fs::create_dir_all(dir.join("config")).unwrap();
        TempRoot(dir)
    }

    fn read(root: &Path, key: Option<&str>) -> Result<Value, String> {
        AccountRecord::cooking.read(root, key)
    }

    fn change(root: &Path, key: &str, changes: Value) -> Result<Value, String> {
        AccountRecord::cooking.update(root, key, changes.as_object().unwrap())
    }

    #[test]
    fn default_record_until_an_account_is_known() {
        let root = temp_root("default");
        let value = read(&root, None).unwrap();
        assert_eq!(value["account_key"], "default");
        assert_eq!(value["cooking_level"], Value::Null);
        assert_eq!(
            value["accounts"],
            json!([{ "key": "default", "uid": null, "is_active": false }])
        );
    }

    #[test]
    fn edits_go_to_the_active_account_file() {
        let root = temp_root("active");
        std::fs::create_dir_all(root.join("config/accounts")).unwrap();
        std::fs::write(
            root.join("config/accounts/index.json"),
            r#"{"active_game_account":"CN:123"}"#,
        )
        .unwrap();
        let patch = json!({
            "cooking_level": 5,
            "recipes": { "dish_a": { "state": "unlocked", "proficiency": 4 }, "dish_b": { "state": "unlocked" } },
        });
        let value = change(&root, "CN:123", patch.clone()).unwrap();
        assert_eq!(value["account_key"], "CN:123");
        assert_eq!(value["recipes"]["dish_a"]["proficiency"], 4);
        assert_eq!(value["recipes"]["dish_b"]["source"], "manual");
        let saved = read_json(&root.join("config/cuisine/CN/123.json"))
            .unwrap()
            .unwrap();
        assert_eq!(saved["cooking_level"], 5);

        let value =
            change(&root, "CN:123", json!({ "recipes": { "dish_b": null } }))
                .unwrap();
        assert!(value["recipes"].get("dish_b").is_none());
        assert_eq!(value["cooking_level"], 5);
        assert!(!root.join("config/cuisine/default.json").exists());
    }

    #[test]
    fn a_dish_recorded_under_both_its_names_is_as_it_was_changed_last() {
        let (old, new) = RENAMED.first_key_value().unwrap();
        let entry = |at: &str| json!({ "state": "unlocked", "proficiency": 3, "source": "scan", "updated_at": at });
        let (before, after) = (entry("2026-12-19T00:00:00Z"), entry("2026-12-20T00:00:00Z"));
        for (changed_first, changed_last) in [(old, new), (new, old)] {
            let dishes = json!({ (changed_first): before, (changed_last): after });
            assert_eq!(by_names_of_today(json!({ "recipes": dishes }))["recipes"], json!({ (new): after }));
        }
    }

    #[test]
    fn accounts_are_kept_apart() {
        let root = temp_root("apart");
        change(&root, "CN:1", json!({ "cooking_level": 3 })).unwrap();
        change(&root, "CN:2", json!({ "cooking_level": 7 })).unwrap();
        assert_eq!(
            read(&root, Some("CN:1")).unwrap()["cooking_level"],
            3
        );
        let other = read(&root, Some("CN:2")).unwrap();
        assert_eq!(other["cooking_level"], 7);
        let keys: Vec<&str> = other["accounts"]
            .as_array()
            .unwrap()
            .iter()
            .map(|a| a["key"].as_str().unwrap())
            .collect();
        assert_eq!(keys, ["CN:1", "CN:2"]);
    }

    #[test]
    fn rejects_bad_patches_and_keeps_the_file() {
        let root = temp_root("bad");
        change(&root, "CN:9", json!({ "cooking_level": 2 })).unwrap();
        for patch in [
            json!({ "cooking_level": 0 }),
            json!({ "recipes": { "dish": { "state": "eaten" } } }),
            json!({ "recipes": { "dish": { "state": "locked", "proficiency": 2 } } }),
            json!({ "recipes": { "dish": { "state": "unlocked", "proficiency": 5 } } }),
            json!({ "recipes": { "dish": { "state": "mastered" } } }),
            json!({ "recipes": { "": { "state": "locked" } } }),
            json!({ "inventory_items": { "41001": [1, 2, 3] } }),
            json!({ "stock": {} }),
        ] {
            assert!(
                change(&root, "CN:9", patch.clone()).is_err(),
                "{patch}"
            );
        }
        assert!(change(&root, "9", json!({})).is_err());
        assert_eq!(
            read(&root, Some("CN:9")).unwrap()["cooking_level"],
            2
        );
    }

    #[test]
    fn to_master_is_tier_zero_of_an_unlocked_recipe() {
        let root = temp_root("tier-zero");
        let patch =
            json!({ "recipes": { "和煦花果茶": { "state": "unlocked", "proficiency": 0 } } });
        let value = change(&root, "CN:5", patch.clone()).unwrap();
        assert_eq!(
            value["recipes"]["和煦花果茶"]["proficiency"],
            json!(0)
        );
        for bad in [
            json!({ "recipes": { "和煦花果茶": { "state": "locked", "proficiency": 0 } } }),
            json!({ "recipes": { "和煦花果茶": { "state": "unlocked", "proficiency": 5 } } }),
        ] {
            assert!(change(&root, "CN:5", bad.clone()).is_err());
        }
    }

    #[test]
    fn the_ingredients_that_an_earlier_version_listed_stay_in_the_file_and_nobody_hears_of_them_or_changes_them() {
        let root = temp_root("collected");
        let file = |listed: &Value| json!({ "schema_version": 1, "cooking_level": 3, "recipes": {}, "collected": listed, "updated_at": BEFORE });
        for (listed, left_out) in [
            (json!({ "items": ["41002", "30001"], "categories": ["aquatic", "crop"], "source": "album", "updated_at": BEFORE }), None),
            (json!({ "items": ["fish"], "categories": [] }), Some(1)),
            (json!({ "items": [], "categories": ["land"] }), Some(1)),
            (json!({ "items": [41002], "categories": [] }), Some(1)),
        ] {
            write(&root, &file(&listed));
            let told = change(&root, ACCOUNT, json!({ "cooking_level": 4 })).unwrap();
            assert_eq!((told.get("collected"), told.get("left_out").cloned()), (None, left_out.map(|count: u64| json!(count))), "{listed}");
            assert!(change(&root, ACCOUNT, json!({ "collected": null })).is_err());
            assert_eq!(read_json(&FILES.path(&root, ACCOUNT)).unwrap().unwrap()["collected"], listed);
        }
    }

    #[test]
    fn collected_recipes_are_ticked_one_by_one_per_account() {
        let root = temp_root("collected-recipes");
        assert!(
            read(&root, Some("CN:5")).unwrap()["collected_recipes"]
                .is_null()
        );
        let patch = json!({ "collected_recipes": { "海鲜大铺面": true, "绵绵麦奶": true } });
        change(&root, "CN:5", patch.clone()).unwrap();
        let value = change(&root, "CN:5", json!({ "collected_recipes": { "绵绵麦奶": false, "时鱼汤": true } }))
        .unwrap();
        let collected = &value["collected_recipes"];
        assert_eq!(collected["items"], json!(["时鱼汤", "海鲜大铺面"]));
        assert!(collected["updated_at"].is_string());
        // Unticking everything keeps an empty list, which is not the same as "never recorded".
        let value = change(&root, "CN:5", json!({ "collected_recipes": { "时鱼汤": false, "海鲜大铺面": false } }))
        .unwrap();
        assert_eq!(value["collected_recipes"]["items"], json!([]));
        assert!(
            read(&root, Some("CN:6")).unwrap()["collected_recipes"]
                .is_null()
        );
        // Other edits keep the list.
        change(&root, "CN:6", json!({ "collected_recipes": { "时鱼汤": true } }))
        .unwrap();
        let value =
            change(&root, "CN:6", json!({ "cooking_level": 3 })).unwrap();
        assert_eq!(
            value["collected_recipes"]["items"],
            json!(["时鱼汤"])
        );
        for bad in [
            json!({ "collected_recipes": { "": true } }),
            json!({ "collected_recipes": { "时鱼汤": 1 } }),
            json!({ "collected_recipes": ["时鱼汤"] }),
        ] {
            assert!(
                change(&root, "CN:6", bad.clone()).is_err(),
                "{bad}"
            );
        }
    }

    #[test]
    fn a_dish_on_the_list_says_since_when_it_is_there() {
        let root = temp_root("dishes-since");
        // The first one was there before this was noted: at the latest since the list was changed last.
        let before = json!({ "items": ["时鱼汤", "菌菇汤"], "since": { "菌菇汤": "2026-01-01T00:00:00Z" }, "updated_at": "2026-01-02T00:00:00Z" });
        write(&root, &json!({ "schema_version": 1, "recipes": {}, "collected_recipes": before }));
        let tick = |changes: Value| {
            change(&root, ACCOUNT, json!({ "collected_recipes": changes })).unwrap()["collected_recipes"]["since"].take()
        };
        let since = tick(json!({ "时鱼汤": true, "绵绵麦奶": true }));
        assert_eq!([&since["时鱼汤"], &since["菌菇汤"]], [&json!("2026-01-02T00:00:00Z"), &json!("2026-01-01T00:00:00Z")]);
        assert!(since["绵绵麦奶"].as_str() > Some("2026-01-02T00:00:00Z"));
        assert_eq!(tick(json!({ "时鱼汤": false, "绵绵麦奶": false })), json!({ "菌菇汤": "2026-01-01T00:00:00Z" }));
    }

    #[test]
    fn old_records_without_the_new_fields_still_read() {
        let root = temp_root("old-format");
        std::fs::create_dir_all(root.join("config/cuisine/CN")).unwrap();
        std::fs::write(
            root.join("config/cuisine/CN/123456.json"),
            r#"{"schema_version":1,"cooking_level":4,"recipes":{},"inventory":null,"updated_at":null}"#,
        )
        .unwrap();
        let value = read(&root, Some("CN:123456")).unwrap();
        assert_eq!(value["cooking_level"], 4);
        assert!(value["collected_recipes"].is_null());
    }

    #[test]
    fn unknown_file_format_is_reported_not_overwritten() {
        let root = temp_root("format");
        std::fs::create_dir_all(root.join("config/cuisine")).unwrap();
        std::fs::write(
            root.join("config/cuisine/default.json"),
            r#"{"schema_version":2}"#,
        )
        .unwrap();
        assert!(read(&root, Some("default")).is_err());
        assert!(
            change(&root, "default", json!({ "cooking_level": 1 }))
                .is_err()
        );
        let raw = std::fs::read_to_string(root.join("config/cuisine/default.json")).unwrap();
        assert_eq!(raw, r#"{"schema_version":2}"#);
    }

    /// What an update returns is what the next read of that account gives.
    fn assert_round_trip(root: &Path, key: &str, value: &Value) {
        assert_eq!(&read(root, Some(key)).unwrap(), value);
    }

    #[test]
    fn the_first_write_lists_the_accounts_as_the_next_read_does() {
        let root = temp_root("first-write");
        let value =
            change(&root, "CN:1", json!({ "cooking_level": 3 })).unwrap();
        assert_eq!(
            value["accounts"],
            json!([{ "key": "CN:1", "uid": "1", "is_active": false }])
        );
        assert_round_trip(&root, "CN:1", &value);
        // Without a request the next read opens that account, not an empty default record.
        assert_eq!(
            read(&root, None).unwrap()["account_key"],
            "CN:1"
        );
        // Once written, the default record is listed after the UIDs.
        let value =
            change(&root, "default", json!({ "cooking_level": 2 }))
                .unwrap();
        let keys: Vec<&str> = value["accounts"]
            .as_array()
            .unwrap()
            .iter()
            .map(|a| a["key"].as_str().unwrap())
            .collect();
        assert_eq!(keys, ["CN:1", "default"]);
        assert_round_trip(&root, "default", &value);
    }

    #[test]
    fn what_cannot_be_read_is_left_out_counted_and_stays_in_the_file() {
        let root = temp_root("bad-entries");
        std::fs::create_dir_all(root.join("config/cuisine")).unwrap();
        let path = root.join("config/cuisine/default.json");
        let mut file = json!({
            "schema_version": 1, "cooking_level": "high", "updated_at": null, "later": [1],
            "recipes": {
                "时鱼汤": { "state": "unlocked", "proficiency": 2, "source": "photo", "note": "从照片里认出来的" },
                "海鲜大铺面": { "state": "eaten" },
                "绵绵麦奶": { "state": "locked", "proficiency": 1 },
                "": { "state": "locked" },
            },
            "collected": { "items": ["41002", "fish"], "categories": ["aquatic"] },
            "collected_recipes": { "items": ["时鱼汤", 7, ""], "updated_at": null },
        });
        std::fs::write(&path, file.to_string()).unwrap();
        let value = read(&root, Some("default")).unwrap();
        let record = &value;
        // The dishes read as never recorded, and so does the level.
        assert_eq!(record["recipes"].as_object().unwrap().keys().collect::<Vec<_>>(), ["时鱼汤"]);
        assert_eq!(record["cooking_level"], Value::Null);
        assert_eq!(record["collected_recipes"]["items"], json!(["时鱼汤"]));
        assert_eq!(value["left_out"], 8);
        // Changes take the place of what they are about, and nothing else goes.
        let patch = json!({
            "cooking_level": 2, "recipes": { "绵绵麦奶": { "state": "unlocked" } }, "collected_recipes": { "绵绵麦奶": true },
        });
        assert_eq!(change(&root, "default", patch.clone()).unwrap()["left_out"], 6);
        let mut saved = read_json(&path).unwrap().unwrap();
        file["cooking_level"] = json!(2);
        file["recipes"]["绵绵麦奶"] = json!({ "state": "unlocked", "proficiency": null, "source": "manual" });
        file["collected_recipes"]["items"] = json!(["时鱼汤", "绵绵麦奶", 7, ""]);
        file["collected_recipes"]["since"] = json!({ "时鱼汤": null });
        file["recipes"]["时鱼汤"]["updated_at"] = Value::Null;
        let touched = saved.as_object_mut().unwrap().remove("touched").unwrap();
        assert!(["/cooking_level", "/recipes/绵绵麦奶"].iter().all(|entry| touched.pointer(entry).is_some_and(Value::is_string)));
        for stamped in ["/updated_at", "/recipes/绵绵麦奶/updated_at", "/collected_recipes/updated_at", "/collected_recipes/since/绵绵麦奶"] {
            assert!(saved.pointer(stamped).is_some_and(Value::is_string), "{stamped}");
            let (parent, name) = stamped.rsplit_once('/').unwrap();
            for one in [&mut saved, &mut file] {
                one.pointer_mut(parent).unwrap().as_object_mut().unwrap().remove(name);
            }
        }
        assert_eq!(saved, file);
    }

    #[test]
    fn temp_roots_are_removed_when_dropped() {
        let root = temp_root("guard");
        let path = root.to_path_buf();
        change(&root, "CN:1", json!({ "cooking_level": 1 })).unwrap();
        assert!(path.join("config/cuisine/CN/1.json").is_file());
        drop(root);
        assert!(!path.exists());
    }

    // ── a scan of the recipes ───────────────────────────────────────────────
    const ACCOUNT: &str = "CN:100000001";
    const BEFORE: &str = "2026-12-01T08:00:00Z";

    fn recipes(level: Value, unlocked: Value, locked: Value) -> Found {
        let fields = json!({ "cooking_level": level, "unlocked": unlocked, "locked": locked });
        Found::now(ACCOUNT, true, fields.as_object().unwrap().clone())
    }

    fn write(root: &Path, record: &Value) {
        std::fs::create_dir_all(FILES.path(root, ACCOUNT).parent().unwrap()).unwrap();
        std::fs::write(FILES.path(root, ACCOUNT), record.to_string()).unwrap();
    }

    fn dish(state: &str, proficiency: Value, source: &str, at: &str) -> Value {
        json!({ "state": state, "proficiency": proficiency, "source": source, "updated_at": at })
    }

    #[test]
    fn a_scan_of_the_recipes_changes_what_it_saw_and_nothing_else() {
        let root = temp_root("recipes-scan");
        let by_hand = |proficiency: u64| dish("unlocked", json!(proficiency), "manual", BEFORE);
        write(&root, &json!({
            "schema_version": 1, "cooking_level": 3, "updated_at": BEFORE, "collected_recipes": { "items": ["地三鲜"], "updated_at": BEFORE },
            "recipes": { "时鱼汤": by_hand(3), "地三鲜": by_hand(2), "菌菇汤": dish("locked", Value::Null, "scan", BEFORE), "绵绵麦奶": { "state": "eaten" } },
        }));
        let unlocked = json!({ "和煦花果茶": 0, "时鱼汤": null, "菌菇汤": null });
        assert_eq!(keep_recipes(&root, recipes(json!(8), unlocked, json!(["海鲜大铺面"]))), Ok(Kept::whole(ACCOUNT, true)));
        let record = read(&root, Some(ACCOUNT)).unwrap();
        let said = |name: &str| ["state", "proficiency", "source"].map(|part| record["recipes"][name][part].clone());
        assert_eq!(said("和煦花果茶"), [json!("unlocked"), json!(0), json!("scan")]);
        assert_eq!(said("时鱼汤"), [json!("unlocked"), json!(3), json!("scan")], "a card that was not clear keeps the proficiency on record");
        assert_eq!(said("菌菇汤"), [json!("unlocked"), Value::Null, json!("scan")]);
        assert_eq!(said("海鲜大铺面"), [json!("locked"), Value::Null, json!("scan")]);
        assert_eq!(record["recipes"]["地三鲜"], by_hand(2));
        assert_eq!((&record["cooking_level"], &record["collected_recipes"]["items"]), (&json!(8), &json!(["地三鲜"])));
        assert_eq!(read_json(&FILES.path(&root, ACCOUNT)).unwrap().unwrap()["recipes"]["绵绵麦奶"], json!({ "state": "eaten" }));
        // A level that does not read, or that no cook has, says nothing.
        for level in [Value::Null, json!(300)] {
            keep_recipes(&root, recipes(level, json!({ "地三鲜": 1 }), json!([]))).unwrap();
            assert_eq!(read(&root, Some(ACCOUNT)).unwrap()["cooking_level"], 8);
        }
        assert_eq!(keep_recipes(&root, recipes(Value::Null, json!({}), json!([]))), Err(NotKept::Nothing));
    }

    #[test]
    fn whatever_was_changed_by_hand_while_the_scan_was_under_way_stands() {
        let scanned = |root: &Path, since: &str, level: u64, proficiency: u64| {
            let mut scan = recipes(json!(level), json!({ "时鱼汤": proficiency, "地三鲜": proficiency, "菌菇汤": proficiency }), json!([]));
            scan.since = since.into();
            keep_recipes(root, scan).unwrap();
            let record = read(root, Some(ACCOUNT)).unwrap();
            let proficiency = ["时鱼汤", "地三鲜", "菌菇汤"].map(|dish| record["recipes"][dish]["proficiency"].clone());
            (record["cooking_level"].clone(), proficiency)
        };
        // To set a dish, to leave it to the program again (null), and to correct the level. The third dish nobody touched.
        for (level, dishes, left) in [
            (json!(9), json!({ "时鱼汤": { "state": "unlocked", "proficiency": 4 }, "地三鲜": null }), (json!(9), [json!(4), Value::Null, json!(2)])),
            (Value::Null, json!({ "地三鲜": { "state": "unlocked", "proficiency": 3 } }), (Value::Null, [json!(2), json!(3), json!(2)])),
        ] {
            let root = temp_root("recipes-typed");
            assert_eq!(scanned(&root, "9999-12-31T00:00:00Z", 5, 1), (json!(5), [1, 1, 1].map(Value::from)));
            change(&root, ACCOUNT, json!({ "cooking_level": level, "recipes": dishes })).unwrap();
            assert_eq!(scanned(&root, BEFORE, 7, 2), left);
            // A scan that began after that is right about all of it.
            assert_eq!(scanned(&root, "9999-12-31T00:00:00Z", 8, 0), (json!(8), [0, 0, 0].map(Value::from)));
            assert_eq!(read_json(&FILES.path(&root, ACCOUNT)).unwrap().unwrap().get("touched"), None, "and what is over is not kept");
        }
    }

    #[test]
    fn a_scan_of_the_recipes_does_not_lose_ingredients_that_an_earlier_version_left_in_the_file() {
        let root = temp_root("recipes-earlier");
        write(&root, &json!({
            "schema_version": 1, "cooking_level": 4, "recipes": {}, "collected": null, "updated_at": BEFORE,
            "inventory": { "items": { "41002": [1, 0, 2], "30161": [3] }, "source": "scan", "updated_at": BEFORE },
        }));
        keep_recipes(&root, recipes(json!(5), json!({ "时鱼汤": 2 }), json!([]))).unwrap();
        let told = AccountRecord::backpack.read(&root, Some(ACCOUNT)).unwrap();
        assert_eq!(told["inventory"]["items"]["30161"]["levels"][0]["count"], 3);
        assert_eq!(read(&root, Some(ACCOUNT)).unwrap()["cooking_level"], 5);
        assert_eq!(read_json(&FILES.path(&root, ACCOUNT)).unwrap().unwrap().get("inventory"), None);
        // Where they cannot be brought into the backpack, nothing is saved: they would be gone.
        std::fs::write(crate::account_files::BACKPACK.path(&root, ACCOUNT), "{}").unwrap();
        let before = json!({ "schema_version": 1, "cooking_level": 4, "recipes": {}, "inventory": { "items": { "30161": [3] }, "updated_at": BEFORE } });
        write(&root, &before);
        assert!(keep_recipes(&root, recipes(json!(5), json!({}), json!([]))).is_err());
        assert_eq!(read_json(&FILES.path(&root, ACCOUNT)).unwrap(), Some(before));
    }

    #[test]
    fn a_scan_of_the_recipes_that_makes_no_sense_changes_nothing() {
        let root = temp_root("recipes-nonsense");
        let too_many: Map<String, Value> = (0..=MAX_RECIPES).map(|n| (format!("菜{n}"), json!(1))).collect();
        for (unlocked, locked) in [(json!({ "时鱼汤": 5 }), json!([])), (json!({ "\u{7}": 1 }), json!([])), (json!({}), json!([""])), (Value::Object(too_many), json!([]))] {
            assert!(keep_recipes(&root, recipes(Value::Null, unlocked, locked)).is_err());
        }
        assert!(!FILES.path(&root, ACCOUNT).exists());
    }
}

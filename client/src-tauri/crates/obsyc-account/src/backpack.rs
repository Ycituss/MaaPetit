//! One account's backpack: how many there are of each thing it has, the ingredients of the kitchen included. Whoever wants to
//! know or to change that asks here, and nobody else writes a number: what the scans of the backpack and of the stove read and
//! what the player typed in go in, and what was given away comes off. What follows from it is worked out in `inventory`, and
//! nobody else gets at that: the modules in here are its own.
//!
//! Stored in `config/backpack` (`account_files`), with a section for each tab of the backpack and one for the ingredients.
//!
//! Two things are noted beside the numbers. What was touched last (`Entries::touched`) goes by the thing and its star level,
//! `{"<id>": {"1": time}}`, wherever its number stands: it says what a scan that is under way must not write over, and the next scan
//! drops it. What gifts took stands in the section with the number it was taken of (`given`): it says what comes back when a gift is
//! undone, however much later, and is gone once that number was read or typed in anew.
//!
//! The agent (`shared/backpack_record.py`) reads and writes the same file, but only the ingredients: cooking takes them off as it goes.
use std::collections::BTreeMap;
use std::path::Path;

use serde::de::IgnoredAny;
use serde::Deserialize;
use serde_json::{json, Map, Value};

pub(super) use super::account_files::BACKPACK as FILES;
use super::account_files::{now, LockedFiles};
use super::account_rules::{parse_key, DEFAULT_KEY};
use super::entries::{Entries, Form, Part, Told};
use super::marks;
use super::materials::{lists_all_of, tabs, valid_material_id, Material, MATERIALS};
use super::reading::{Found, Kept, NotKept, Unsaved};

mod earlier;
mod given;
mod ingredients;
mod inventory;
mod number;
mod tab;
pub(crate) use earlier::PLACE as EARLIER_PLACE;
use ingredients::{Ingredients, Reading};
use inventory::{Inventory, Seen, INGREDIENTS};
use number::{Touched, MAX_COUNT};

pub(super) const FORM: Form = Form { version: 1, parts: &[SECTIONS], whole: false, from_earlier: |file| file, told };
/// `{"<tab>" | "ingredients": section}`. What a section says is for `inventory` to tell: one that makes no sense stays as it is.
const SECTIONS: Part = Part { name: "sections", depth: 1, read: |_, section| Some(section.clone()) };
const MAX_CELLS: usize = 4096;
const BAD_SCAN: &str = "背包扫描结果格式无效。";
const NOT_READABLE: &str = "这样存下的背包记录会读不出来，没有保存。";

/// What stands in the entries of one account.
fn inventory_in(root: &Path, key: &str, entries: &Entries) -> Inventory {
    let nothing = Map::new();
    let sections = entries.get(&[SECTIONS.name]).and_then(Value::as_object).unwrap_or(&nothing);
    let ingredients = match sections.get(INGREDIENTS) {
        Some(Value::Null) => Ok(None),
        Some(section) => Ingredients::parse(section).map(Some).ok_or_else(|| FILES.invalid.into()),
        None => earlier::ingredients(root, key),
    };
    Inventory::read(sections, ingredients)
}

/// What was touched since the scan began that these were opened for.
fn touched(entries: &Entries) -> Touched {
    let levels = |stars: &Value| stars.as_object().into_iter().flatten().filter_map(|(star, _)| star.parse::<usize>().ok()?.checked_sub(1)).collect();
    entries.touched.iter().map(|(id, stars)| (id.clone(), levels(stars))).collect()
}

/// Only the parts that changed are written, and all of them at once.
fn save(locked: &LockedFiles, key: &str, entries: &mut Entries, inventory: &Inventory, at: &str) -> Result<(), String> {
    save_with(locked, key, entries, inventory, at, || Ok(()))
}

/// The same with what `note` writes: both are saved or neither. Whatever is saved comes through here, and nothing does that could not be
/// read again.
fn save_with(
    locked: &LockedFiles,
    key: &str,
    entries: &mut Entries,
    inventory: &Inventory,
    at: &str,
    note: impl FnOnce() -> Result<(), String>,
) -> Result<(), String> {
    let changed = inventory.changed();
    if !changed.iter().all(|(name, section)| Inventory::reads(name, section)) {
        return Err(NOT_READABLE.into());
    }
    for (name, section) in &changed {
        entries.set(&[SECTIONS.name, name], Some(section.clone()));
    }
    for (id, levels) in &inventory.touched {
        levels.iter().for_each(|level| entries.touch(&[id, &(level + 1).to_string()], at));
    }
    FILES.save_with(locked, key, &entries.file(&FORM, at), note)?;
    if changed.contains_key(INGREDIENTS) {
        earlier::clear(locked, key);
    }
    Ok(())
}

/// What a client is told: the inventory (`Inventory::view`), and whether something was recorded before this account was known. That is
/// kept apart and is not in here.
fn told(_: &Form, entries: &Entries, root: &Path, key: &str) -> Result<Told, String> {
    let before = FILES.read(root, DEFAULT_KEY, &FORM).unwrap_or_default();
    let before = before.get(&[SECTIONS.name]).and_then(Value::as_object);
    let anything = before.is_some_and(|sections| sections.values().any(Value::is_object));
    let mut told = Map::new();
    told.insert("inventory".into(), inventory_in(root, key, entries).view());
    told.insert("before_account".into(), json!(key != DEFAULT_KEY && anything));
    if entries.left_out() > 0 {
        told.insert("left_out".into(), json!(entries.left_out()));
    }
    Ok(told)
}

/// Put in what the player typed (`Inventory::type_in`).
pub(super) fn update(locked: &LockedFiles, key: &str, entries: &mut Entries, changes: &Map<String, Value>) -> Result<(), String> {
    let mut inventory = inventory_in(locked.root, key, entries);
    let at = now();
    inventory.type_in(changes, &at)?;
    save(locked, key, entries, &inventory, &at)
}

/// To be called before the cooking record is written: ingredients that an earlier version left in its file come here first.
pub(crate) fn bring_in_ingredients(locked: &LockedFiles, key: &str) -> Result<(), String> {
    if earlier::ingredients(locked.root, key)?.is_none() {
        return Ok(());
    }
    let mut entries = FILES.read(locked.root, key, &FORM)?;
    let mut inventory = inventory_in(locked.root, key, &entries);
    inventory.ingredients_mut()?;
    save(locked, key, &mut entries, &inventory, &now())
}

/// What 「扫描背包」 found, tab by tab.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Scanned {
    results: BTreeMap<String, ScannedTab>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ScannedTab {
    /// How many there are. Null when the list was not seen from its top to its end: then nobody knows.
    cells: Option<usize>,
    /// Those that were seen and not recognized. All others that were seen are in `items`.
    unknown: usize,
    items: Vec<Cell>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Cell {
    /// The game's; missing when no list of ours has what the card said.
    id: Option<u64>,
    /// For whoever reads the report.
    #[serde(rename = "name")]
    _name: IgnoredAny,
    /// Null when the number could not be read.
    count: Option<u64>,
    /// 0 when the thing has none or they could not be read.
    #[serde(default)]
    stars: usize,
}

impl ScannedTab {
    /// A cell that is neither read nor counted as unknown would make everything else look gone.
    fn valid(&self) -> bool {
        let valid = |cell: &Cell| {
            cell.id.is_none_or(|id| valid_material_id(&id.to_string()))
                && cell.count.is_none_or(|n| (1..=MAX_COUNT).contains(&n))
                && cell.stars <= 3
        };
        let seen = self.items.len() + self.unknown;
        seen <= MAX_CELLS && self.cells.is_none_or(|cells| cells == seen) && self.items.iter().all(valid)
    }

    /// How many cells may be something that was counted before. A thing no list has may be one that is new or
    /// written in another way where the lists have everything the tab shows.
    fn doubt(&self, tab: &str) -> u64 {
        let unlisted = self.items.iter().filter(|cell| lists_all_of(tab) && cell.id.is_none()).count();
        (self.unknown + unlisted) as u64
    }

    /// What was recognized. A thing that takes several cells is added up, and is not known when one of them could not be read.
    fn things(&self) -> BTreeMap<String, Reading> {
        let mut things = BTreeMap::<String, Reading>::new();
        for Cell { id, count, stars, .. } in &self.items {
            let Some(id) = id.map(|id| id.to_string()) else { continue };
            let (levels, rank) = MATERIALS.get(&id).map_or((1, 0), |material: &Material| (material.levels(), material.rank));
            let stars = if levels > 1 { *stars } else { 0 };
            let reading = things.entry(id.clone()).or_default();
            match count.filter(|_| levels == 1 || stars > 0) {
                Some(count) => {
                    reading.counts.resize(levels, 0);
                    reading.counts[stars.max(1) - 1] += count;
                }
                None => reading.stacks.push(json!({ "rank": rank, "stars": stars, "count": count, "material": id })),
            }
        }
        things
    }
}

/// Take in what a scan found. The tabs it did not look at stay as they are. The ingredients come from two tabs into one
/// list with what is known of them already: when that does not read, the tabs are saved without them. What it saw is collected, and
/// marked as that (`marks`).
pub(super) fn keep_scan(root: &Path, mut scan: Found) -> Result<Kept, NotKept> {
    let Scanned { results } = scan.read()?;
    if results.is_empty() {
        return Err(NotKept::Nothing);
    }
    let mut seen = BTreeMap::new();
    for (name, tab) in results {
        let name = tabs().find(|known| *known == name).filter(|_| tab.valid()).ok_or(BAD_SCAN)?;
        seen.insert(name, Seen { things: tab.things(), doubt: tab.doubt(name), to_its_end: tab.cells.is_some() });
    }
    let mut record = scan.open(root, &FILES, &FORM)?;
    let things = seen.values().flat_map(|tab| tab.things.keys().cloned()).collect();
    let mut inventory = inventory_in(root, &record.account, &record.entries);
    record.unsaved = inventory.scan(seen, &touched(&record.entries), &record.at);
    record.put(|locked, key, entries, at| save(locked, key, entries, &inventory, at))?;
    match marks::see(root, &scan, things) {
        Ok(new) => record.marked = new,
        Err(NotKept::Failed { reason }) => {
            log::warn!("背包扫描看到的没有标为已收集：{reason}");
            record.unsaved.push(Unsaved::Marks);
        }
        Err(_) => {} // it was left over, and the player has changed the marks since
    }
    record.kept()
}

/// What 「扫描料理库存」 found on the list of all ingredients at the stove, in the words of the record (`Ingredients::scan_stove`).
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct IngredientList {
    /// It was seen from its top to its end: what is not on it is not there.
    whole: bool,
    items: Map<String, Value>,
    unresolved: Vec<Value>,
}

/// Take in what a scan at the stove found. The tabs stay as they are. Unread stacks are no reason not to save the others: they are
/// recorded as such, never as none.
pub(super) fn keep_ingredients(root: &Path, mut scan: Found) -> Result<Kept, NotKept> {
    let IngredientList { whole, items, unresolved } = scan.read()?;
    if !whole && items.is_empty() && unresolved.is_empty() {
        return Err(NotKept::Nothing); // it saw no stack, and does not know whether there is one
    }
    let mut record = scan.open(root, &FILES, &FORM)?;
    record.put(|locked, key, entries, at| {
        let mut inventory = inventory_in(root, key, entries);
        inventory.scan_stove(whole, items, unresolved, &touched(entries), at)?;
        save(locked, key, entries, &inventory, at)
    })?;
    record.kept()
}

/// Out of whose backpack a gift was taken; `None` where nobody noted that. Whoever had it taken keeps this with his own record and hands
/// it back when the gift is undone, however much later. What was taken stands in that backpack.
pub(crate) struct Receipt {
    from: Option<String>,
}

/// Where the account stands in one that is kept.
const TAKEN_FROM: &str = "from";

impl Receipt {
    /// The one that was kept, `None` when this is none. `true` names no account.
    ///
    /// Some that development versions kept say what was taken as well. The backpack they took it out of knows nothing of that, so
    /// nobody can tell whether it was counted again since, and nothing goes back.
    pub(crate) fn kept(value: &Value) -> Option<Self> {
        if value == true {
            return Some(Self { from: None });
        }
        let from = match value.as_object()?.get(TAKEN_FROM) {
            Some(key) => Some(key.as_str().filter(|key| parse_key(key).is_ok())?.to_string()),
            None => None,
        };
        Some(Self { from })
    }

    pub(crate) fn into_kept(self) -> Value {
        json!({ TAKEN_FROM: self.from })
    }
}

/// Things are taken out of one account's backpack, or put back where they came from, and another record notes it. Nothing is written
/// before `finish`, and then all are or none. As long as nothing is taken or put back a backpack is left alone, whatever is wrong with it.
pub(crate) struct Exchange<'a> {
    root: &'a Path,
    /// Whose backpack things are taken out of.
    key: &'a str,
    /// Kept from the first backpack that is opened.
    locked: Option<LockedFiles<'a>>,
    /// Every backpack that something is taken out of or put back into, by account.
    opened: BTreeMap<String, (Entries, Inventory)>,
}

impl<'a> Exchange<'a> {
    pub(crate) fn with(root: &'a Path, key: &'a str) -> Self {
        Self { root, key, locked: None, opened: BTreeMap::new() }
    }

    fn backpack(&mut self, key: &str) -> Result<&mut (Entries, Inventory), String> {
        if self.locked.is_none() {
            self.locked = Some(FILES.lock(self.root)?);
        }
        if !self.opened.contains_key(key) {
            let entries = FILES.read(self.root, key, &FORM)?;
            let inventory = inventory_in(self.root, key, &entries);
            self.opened.insert(key.to_string(), (entries, inventory));
        }
        Ok(self.opened.get_mut(key).unwrap())
    }

    /// Take these out for a gift to `who`, `{"<id>": n}` (`Inventory::give`). `None` when nothing was.
    pub(crate) fn take(&mut self, who: &str, wanted: &Map<String, Value>) -> Result<Option<Receipt>, String> {
        let from = self.key;
        let (_, inventory) = self.backpack(from)?;
        Ok(inventory.give(who, wanted, &now()).then(|| Receipt { from: Some(from.to_string()) }))
    }

    /// Put back what the last gift to `who` took into the backpack it came out of, but nothing to what was counted anew since. A receipt that
    /// does not say which one that was means the one things are taken out of now: when it was another, nothing is noted here.
    pub(crate) fn put_back(&mut self, who: &str, receipt: &Receipt) -> Result<(), String> {
        let (_, inventory) = self.backpack(receipt.from.as_deref().unwrap_or(self.key))?;
        inventory.take_back(who);
        Ok(())
    }

    /// `note` writes the record that keeps the receipts. When it cannot, every backpack is as it was.
    pub(crate) fn finish(self, note: impl FnOnce() -> Result<(), String>) -> Result<(), String> {
        let Some(locked) = self.locked else {
            return note();
        };
        let changed = self.opened.into_iter().filter(|(_, (_, inventory))| !inventory.changed().is_empty());
        save_all(&locked, changed, &now(), note)
    }
}

/// Each is saved with the next one as its note, so all of them are or none.
fn save_all(
    locked: &LockedFiles,
    mut backpacks: impl Iterator<Item = (String, (Entries, Inventory))>,
    at: &str,
    note: impl FnOnce() -> Result<(), String>,
) -> Result<(), String> {
    let Some((key, (mut entries, inventory))) = backpacks.next() else {
        return note();
    };
    save_with(locked, &key, &mut entries, &inventory, at, || save_all(locked, backpacks, at, note))
}

#[cfg(test)]
pub(crate) fn put_section(root: &Path, key: &str, name: &str, section: &Value, stamp: &str) {
    let mut entries = FILES.read(root, key, &FORM).unwrap();
    entries.set(&[SECTIONS.name, name], Some(section.clone()));
    FILES.save(&FILES.lock(root).unwrap(), key, &entries.file(&FORM, stamp)).unwrap();
}

/// What the file of an account has under the name of a part.
#[cfg(test)]
pub(crate) fn section(root: &Path, key: &str, name: &str) -> Value {
    let entries = FILES.read(root, key, &FORM).unwrap();
    entries.get(&[SECTIONS.name, name]).cloned().unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::account_records::AccountRecord;
    use crate::make_temp_root;

    const ACCOUNT: &str = "CN:500000001";

    fn told_of(root: &Path, key: &str) -> Result<Value, String> {
        AccountRecord::backpack.read(root, Some(key))
    }

    fn edit_of(root: &Path, key: &str, changes: Value) -> Result<Value, String> {
        AccountRecord::backpack.update(root, key, changes.as_object().unwrap())
    }

    fn cook(root: &Path, changes: Value) -> Result<Value, String> {
        AccountRecord::cooking.update(root, ACCOUNT, changes.as_object().unwrap())
    }

    /// A scan that reported `{"<tab>": {"unknown": n, "items": [cell]}}`: what the client sees after it.
    fn read(root: &Path, key: &str, mut tabs: Value) -> Result<Value, String> {
        for tab in tabs.as_object_mut().unwrap().values_mut() {
            let read = tab["items"].as_array().map_or(0, Vec::len) as i64;
            tab["cells"] = json!((read + tab["unknown"].as_i64().unwrap_or(0)).max(0));
        }
        let fields = Map::from_iter([("results".to_string(), tabs)]);
        keep_scan(root, Found::now(key, true, fields)).map_err(|why| format!("{why:?}"))?;
        told_of(root, key)
    }

    /// `{"<tab>": {"items": {"<id>": n | null}, "unknown": n}}`, one cell for each thing.
    fn scan(root: &Path, key: &str, mut tabs: Value) -> Result<Value, String> {
        for tab in tabs.as_object_mut().unwrap().values_mut() {
            if let Some(items) = tab["items"].as_object() {
                tab["items"] = items.iter().map(|(id, count)| cell(id, count.as_u64(), 0)).collect();
            }
        }
        read(root, key, tabs)
    }

    fn save(root: &Path, scanned: Value) -> Result<Value, String> {
        scan(root, ACCOUNT, scanned)
    }

    fn cell(id: &str, count: Option<u64>, stars: u64) -> Value {
        json!({ "id": id.parse::<u64>().map_or(json!(id), |id| json!(id)), "name": "", "count": count, "stars": stars })
    }

    /// Something on whose card no name was that our lists have.
    fn unlisted() -> Value {
        json!({ "name": "吳郭魚", "count": 1 })
    }

    /// What the file has of one section after a scan that read these cells.
    fn save_cells(root: &Path, tabs: Value) -> Value {
        read(root, ACCOUNT, tabs).unwrap();
        stored(root, INGREDIENTS)
    }

    fn stored(root: &Path, name: &str) -> Value {
        section(root, ACCOUNT, name)
    }

    fn backpack_path(root: &Path, key: &str) -> std::path::PathBuf {
        FILES.path(root, key)
    }

    /// How many of something a reply says there are.
    fn held(view: &Value, id: &str) -> Value {
        let levels = view["inventory"]["items"][id]["levels"].as_array().into_iter().flatten();
        levels.map(|level| level["count"].clone()).collect()
    }

    /// Set a stored section's time, so that a test can tell two scans apart.
    fn date(root: &Path, name: &str, stamp: &str) {
        let mut section = stored(root, name);
        section["updated_at"] = json!(stamp);
        put_section(root, ACCOUNT, name, &section, stamp);
    }

    /// The client reads the same examples (`client/tests/inventory.test.ts`).
    #[test]
    fn a_client_is_told_what_follows_from_the_record() {
        let examples = include_str!("../../../../../tests/fixtures/cooking/inventory_answers.json");
        for example in serde_json::from_str::<Vec<Value>>(examples).unwrap() {
            let root = make_temp_root("backpack-answers");
            for (name, section) in example["backpack"].as_object().unwrap() {
                put_section(&root, ACCOUNT, name, section, "2026-12-24T00:00:00Z");
            }
            let inventory = &told_of(&root, ACCOUNT).unwrap()["inventory"];
            for (id, answer) in example["answers"].as_object().unwrap() {
                let told = inventory["items"].get(id).or(inventory["unknown"].get(id));
                assert_eq!(told.unwrap_or(&Value::Null), &answer["told"], "{}: {id}", example["says"]);
            }
            for (tab, look) in example["looks"].as_object().into_iter().flatten() {
                assert_eq!(&inventory["looks"][tab], look, "{}: {tab}", example["says"]);
            }
            std::fs::remove_dir_all(root).unwrap();
        }
    }

    #[test]
    fn a_scan_replaces_its_sections_and_keeps_the_rest_of_the_backpack() {
        let root = make_temp_root("backpack-scan");
        let ingredients = json!({ "items": { "1001": [1, 2, 3] }, "source": "scan" });
        put_section(&root, ACCOUNT, INGREDIENTS, &ingredients, "2026-01-01T00:00:00Z");
        save(&root, json!({ "clothing": { "items": { "7": 1 }, "unknown": 0 } })).unwrap();
        let view = save(&root, json!({ "furniture": { "items": { "1": 26, "2": null }, "unknown": 0 } })).unwrap();
        assert_eq!(view["account_key"], ACCOUNT);
        assert_eq!(stored(&root, "furniture")["items"], json!({ "1": 26, "2": null }));
        assert_eq!(stored(&root, "clothing")["items"], json!({ "7": 1 }));
        assert_eq!(stored(&root, INGREDIENTS), ingredients);
        assert_eq!([held(&view, "1"), held(&view, "7"), held(&view, "1001")], [json!([26]), json!([1]), json!([1, 2, 3])]);
        assert_eq!(view["inventory"]["items"]["2"], json!({ "levels": [
            { "count": 0, "sure": false, "unread": true, "at": stored(&root, "furniture")["updated_at"] },
        ] }));
        assert_eq!(told_of(&root, ACCOUNT).unwrap(), view);
        // Another account has its own backpack.
        let other = told_of(&root, "CN:500000002").unwrap();
        assert_eq!((&other["inventory"]["items"], &other["inventory"]["looks"]), (&json!({}), &json!({})));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_scan_goes_to_the_account_it_read_and_to_no_other() {
        let root = make_temp_root("backpack-account");
        let sign_in = |key: &str| {
            let index = root.join("config/accounts/index.json");
            std::fs::create_dir_all(index.parent().unwrap()).unwrap();
            std::fs::write(index, json!({ "active_game_account": key }).to_string()).unwrap();
        };
        let furniture = |count: u64| json!({ "furniture": { "items": { "1101": count }, "unknown": 0 } });
        let bytes = |key: &str| std::fs::read(backpack_path(&root, key)).unwrap();
        save(&root, furniture(8)).unwrap();
        scan(&root, "CN:500000002", furniture(2)).unwrap();
        let second = bytes("CN:500000002");
        // The client went on to the second account while the first one was scanned.
        sign_in("CN:500000002");
        let view = save(&root, furniture(3)).unwrap();
        assert_eq!((&view["account_key"], &view["accounts"][0]["key"]), (&json!(ACCOUNT), &json!("CN:500000002")));
        assert_eq!(held(&view, "1101"), json!([3]));
        assert_eq!(bytes("CN:500000002"), second);
        let first = bytes(ACCOUNT);
        // Without an account there is nothing to fall back to, signed in or not.
        for active in ["CN:500000002", ""] {
            sign_in(active);
            for key in ["", " ", " CN:500000001", "CN:x", "../x"] {
                assert!(scan(&root, key, furniture(2)).is_err(), "{key:?}");
                assert!(edit_of(&root, key, json!({ "1101": [1] })).is_err(), "{key:?}");
            }
        }
        assert_eq!((bytes(ACCOUNT), bytes("CN:500000002")), (first, second));
        assert!(!backpack_path(&root, "default").exists());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn what_was_not_seen_is_kept_only_while_cells_were_not_recognized() {
        let root = make_temp_root("backpack-carried");
        let scan = |items: Value, unknown: u64| {
            save(&root, json!({ "furniture": { "items": items, "unknown": unknown } })).unwrap();
            stored(&root, "furniture")
        };
        assert!(scan(json!({ "1": 5, "2": 3, "3": null }), 1).get("carried").is_none());
        date(&root, "furniture", "2026-01-01T00:00:00Z");
        let second = scan(json!({ "1": 4 }), 2);
        assert_eq!(second["items"], json!({ "1": 4 }));
        assert_eq!(second["carried"], json!({ "2": 3, "3": null }));
        assert_eq!(second["carried_at"], "2026-01-01T00:00:00Z");
        // Seen again it is no longer carried. What is missing keeps the time it was read, and the section the oldest.
        date(&root, "furniture", "2026-02-02T00:00:00Z");
        let third = scan(json!({ "2": 1 }), 1);
        assert_eq!(third["carried"], json!({ "1": 4, "3": null }));
        assert_eq!(third["carried_at"], "2026-01-01T00:00:00Z");
        assert_eq!(third["read_at"], json!({ "1": "2026-02-02T00:00:00Z" }));
        let view = told_of(&root, ACCOUNT).unwrap();
        assert_eq!(view["inventory"]["items"]["1"]["levels"], json!([
            { "count": 0, "sure": false, "old": 4, "at": "2026-02-02T00:00:00Z" },
        ]));
        // Every cell was recognized: what is not there is gone.
        let last = scan(json!({ "2": 1 }), 0);
        assert!(["carried", "carried_at", "read_at"].iter().all(|field| last.get(*field).is_none()));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn ingredients_a_scan_is_certain_about_change_and_the_others_stay() {
        let root = make_temp_root("backpack-ingredients");
        let before = json!({
            "items": { "41001": [5, 1, 0], "41002": [9, 0, 0], "41003": [2, 0, 0], "50130": [18] },
            "source": "manual", "updated_at": "2026-01-01T00:00:00Z", "coverage": "partial",
            "unresolved": [
                { "rank": 1, "stars": 1, "count": null, "material": "41001" },
                { "rank": 0, "stars": 0, "count": 7 },
            ],
        });
        put_section(&root, ACCOUNT, INGREDIENTS, &before, "2026-01-01T00:00:00Z");
        let unread = json!({ "rank": 2, "stars": 1, "count": null, "material": "41003" });
        let after = save_cells(&root, json!({ "creatures": { "unknown": 0, "items": [
            cell("41001", Some(6), 1), cell("41001", Some(2), 2), cell("41001", Some(1), 3),
            cell("41006", Some(1), 1), cell("41003", None, 1),
        ] } }));
        // 41002 is gone, 41003 there but not read, and the mushrooms were not looked at.
        assert_eq!(after["items"], json!({ "41001": [6, 2, 1], "41006": [1, 0, 0], "50130": [18] }));
        assert_eq!(after["unresolved"], json!([{ "rank": 0, "stars": 0, "count": 7 }, unread]));
        assert_eq!((&after["source"], &after["coverage"]), (&json!("scan"), &json!("partial")));
        assert_ne!(after["updated_at"], before["updated_at"]);
        // It knows nothing of wood, and does not say that there is none.
        assert_eq!(told_of(&root, ACCOUNT).unwrap()["inventory"]["unknown"]["30104"], json!([0]));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn what_a_doubtful_tab_did_not_show_is_an_old_count_and_no_longer_a_known_one() {
        let root = make_temp_root("backpack-doubtful");
        let (first, second) = ("2026-01-01T00:00:00Z", "2026-02-02T00:00:00Z");
        let before = json!({
            "items": { "41001": [5, 1, 0], "41002": [9, 0, 0], "50130": [18] }, "source": "scan", "updated_at": second,
        });
        put_section(&root, ACCOUNT, INGREDIENTS, &before, second);
        // A creature tab with one cell not recognized: 41001 was seen with one star, 41002 not at all.
        let creatures = |unknown: u64, item: Value| json!({ "creatures": { "unknown": unknown, "items": [item] } });
        let after = save_cells(&root, creatures(1, cell("41001", Some(7), 1)));
        assert_eq!(after["items"], json!({ "41001": [7, 0, 0], "50130": [18] }));
        assert_eq!(after["carried"], json!({ "41001": [0, 1, 0], "41002": [9, 0, 0] }));
        assert_eq!((&after["coverage"], &after["carried_at"]), (&json!("partial"), &json!(second)));
        // The older of two times stays, a level that is seen again is known again.
        let mut older = after.clone();
        older["carried_at"] = json!(first);
        put_section(&root, ACCOUNT, INGREDIENTS, &older, second);
        let after = save_cells(&root, creatures(1, cell("41002", Some(4), 1)));
        assert_eq!(after["items"], json!({ "41002": [4, 0, 0], "50130": [18] }));
        assert_eq!(after["carried"], json!({ "41001": [7, 1, 0] }));
        assert_eq!(after["carried_at"], first);
        // Only a tab read without a doubt says that something is used up.
        let after = save_cells(&root, creatures(0, cell("41002", Some(4), 1)));
        assert_eq!(after["items"], json!({ "41002": [4, 0, 0], "50130": [18] }));
        assert!(after.get("carried").is_none() && after.get("carried_at").is_none());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_scan_of_every_ingredient_is_the_whole_inventory() {
        let root = make_temp_root("backpack-all-ingredients");
        let mushrooms = json!({ "unknown": 0, "items": [cell("50130", Some(4), 0)] });
        // The first one ever, of one tab only, does not say that there is nothing else.
        assert_eq!(save_cells(&root, json!({ "planting": mushrooms }))["coverage"], "partial");
        let before = json!({ "items": { "41002": [9, 0, 0] }, "coverage": "partial", "carried": { "41001": [1, 0, 0] } });
        put_section(&root, ACCOUNT, INGREDIENTS, &before, "2026-01-01T00:00:00Z");
        let after = save_cells(&root, json!({ "planting": mushrooms, "creatures": { "unknown": 0, "items": [] } }));
        assert_eq!(after["items"], json!({ "50130": [4] }));
        assert!(["coverage", "carried", "unresolved"].iter().all(|field| after.get(*field).is_none()));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn two_scans_of_one_tab_each_say_as_much_as_one_of_both() {
        let root = make_temp_root("backpack-two-days");
        let planting = json!({ "unknown": 0, "items": [cell("50130", Some(4), 0)] });
        let creatures = json!({ "unknown": 0, "items": [cell("41002", Some(9), 1)] });
        save_cells(&root, json!({ "planting": planting }));
        let view = |tabs: Value| read(&root, ACCOUNT, tabs).unwrap()["inventory"].clone();
        let one = view(json!({ "planting": planting }));
        assert_eq!((&one["complete"], &one["unknown"]["41002"]), (&json!(false), &json!([1, 2, 3])));
        // Wood is on the tab that was scanned, a firefly on the other one.
        assert_eq!([&one["unknown"]["30104"], &one["unknown"]["44062"]], [&Value::Null, &json!([0])]);
        let both = view(json!({ "creatures": creatures }));
        assert_eq!((&both["complete"], &both["unknown"]), (&json!(true), &json!({})));
        assert_eq!(both["looks"], json!({
            "creatures": { "at": both["updated_at"], "unknown": 0, "found": 0, "unread": 0, "old": 0 },
            "planting": { "at": stored(&root, "planting")["updated_at"], "unknown": 0, "found": 0, "unread": 0, "old": 0 },
            "ingredients": { "at": both["updated_at"], "unknown": 0, "found": 2, "unread": 0, "old": 0 },
        }));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn what_two_tabs_show_is_one_stock() {
        let root = make_temp_root("backpack-two-tabs");
        // Not read on one tab, but on the other.
        let after = save_cells(&root, json!({
            "consumables": { "unknown": 0, "items": [cell("30161", Some(32), 0), cell("50130", Some(3), 0)] },
            "planting": { "unknown": 0, "items": [cell("30161", None, 0), cell("50130", Some(3), 0)] },
        }));
        assert_eq!((&after["items"], after.get("unresolved")), (&json!({ "30161": [32], "50130": [3] }), None));
        // The tab that shows only a part of them says nothing about what it does not show.
        let after = save_cells(&root, json!({ "consumables": { "unknown": 0, "items": [cell("30161", Some(30), 0)] } }));
        assert_eq!(after["items"], json!({ "30161": [30], "50130": [3] }));
        let after = save_cells(&root, json!({ "consumables": { "unknown": 0, "items": [cell("30161", None, 0)] } }));
        assert_eq!((&after["items"], after.get("unresolved")), (&json!({ "30161": [30], "50130": [3] }), None));
        let unread = json!({ "consumables": { "unknown": 0, "items": [cell("120110", None, 0)] } });
        let view = read(&root, ACCOUNT, unread).unwrap()["inventory"].clone();
        assert_eq!(view["items"]["120110"], json!({ "levels": [{ "count": 0, "sure": false, "unread": true, "at": view["updated_at"] }] }));
        // What was found is said all the same after a first scan of such a tab.
        let first = scan(&root, "CN:500000002", json!({ "consumables": { "items": { "30161": 30 }, "unknown": 0 } })).unwrap()["inventory"].clone();
        assert_eq!(first["looks"]["ingredients"], json!({ "at": first["updated_at"], "unknown": 0, "found": 1, "unread": 0, "old": 0 }));
        assert_eq!((&first["complete"], &first["unknown"]["120110"]), (&json!(false), &json!([0])));
        // Of everything else the number that was read last counts, and a typed one is the only one there is.
        save(&root, json!({ "consumables": { "items": { "30104": 7 }, "unknown": 0 }, "planting": { "items": { "30104": 7 }, "unknown": 0 } })).unwrap();
        date(&root, "planting", "2026-01-01T00:00:00Z");
        let view = save(&root, json!({ "consumables": { "items": { "30104": 5 }, "unknown": 0 } })).unwrap();
        assert_eq!(held(&view, "30104"), json!([5]));
        assert_eq!(held(&edit(&root, json!({ "30104": [3] })).unwrap(), "30104"), json!([3]));
        let gone = edit(&root, json!({ "30104": [0] })).unwrap();
        assert_eq!(gone["inventory"]["items"]["30104"]["levels"][0]["sure"], true);
        assert_eq!(held(&gone, "30104"), json!([0]));
        // A gift takes units off the number that counts, and gives them back to it.
        save(&root, json!({ "planting": { "items": { "30104": 3 }, "unknown": 0 } })).unwrap();
        date(&root, "planting", "2026-01-01T00:00:00Z");
        save(&root, json!({ "consumables": { "items": { "30104": 5 }, "unknown": 0 } })).unwrap();
        assert!(give(&root, "tika", json!({ "30104": 4 })));
        assert_eq!(held(&told_of(&root, ACCOUNT).unwrap(), "30104"), json!([1]));
        take_back(&root, "tika");
        assert_eq!(held(&told_of(&root, ACCOUNT).unwrap(), "30104"), json!([5]));
        std::fs::remove_dir_all(root).unwrap();
    }

    /// Returns whether anything went.
    fn give(root: &Path, who: &str, things: Value) -> bool {
        let mut exchange = Exchange::with(root, ACCOUNT);
        let receipt = exchange.take(who, things.as_object().unwrap()).unwrap();
        exchange.finish(|| Ok(())).unwrap();
        receipt.is_some_and(|receipt| receipt.into_kept() == json!({ "from": ACCOUNT }))
    }

    fn take_back(root: &Path, who: &str) {
        let mut exchange = Exchange::with(root, ACCOUNT);
        exchange.put_back(who, &Receipt::kept(&json!({ "from": ACCOUNT })).unwrap()).unwrap();
        exchange.finish(|| Ok(())).unwrap();
    }

    /// `change` is refused, and what is in the files stays as it is.
    fn refused(root: &Path, change: impl FnOnce() -> Result<Value, String>, why: &str) {
        let before = files(root);
        let error = change().unwrap_err();
        assert!(error.contains(why), "{error}");
        assert!(files(root) == before, "{error}");
    }

    #[test]
    fn what_was_taken_is_back_when_it_was_not_noted() {
        let root = make_temp_root("backpack-not-noted");
        earlier_record(&root); // its ingredients have never been in the backpack
        edit(&root, json!({ "30104": [7] })).unwrap();
        let there = || {
            let view = told_of(&root, ACCOUNT).unwrap();
            [held(&view, "30104"), held(&view, "41001"), view["inventory"]["looks"].clone()]
        };
        let in_file = || [stored(&root, "planting")["items"].clone(), stored(&root, INGREDIENTS)["items"].clone()];
        let before = there();
        let mut exchange = Exchange::with(&root, ACCOUNT);
        let things = json!({ "30104": 2, "41001": 3 });
        assert!(exchange.take("tika", things.as_object().unwrap()).unwrap().is_some());
        assert_eq!(in_file(), [json!({ "30104": 7 }), Value::Null], "nothing is written until it is noted");
        let noted = exchange.finish(|| {
            assert_eq!(in_file(), [json!({ "30104": 5 }), json!({ "41001": [0, 0, 0] })]);
            Err("disk full".into())
        });
        assert_eq!((noted, there()), (Err("disk full".into()), before));
        std::fs::remove_dir_all(root).unwrap();
    }

    /// Byte for byte, whoever wrote them: the files of the backpack and of the cooking record.
    fn files(root: &Path) -> [Option<Vec<u8>>; 2] {
        [backpack_path(root, ACCOUNT), crate::account_files::COOKING.path(root, ACCOUNT)].map(|path| std::fs::read(path).ok())
    }

    #[test]
    fn a_backpack_is_as_it_was_when_what_happened_to_it_is_not_noted() {
        let root = make_temp_root("backpack-bytes");
        let not_noted = |change: &dyn Fn(&mut Exchange)| {
            let before = files(&root);
            let mut exchange = Exchange::with(&root, ACCOUNT);
            change(&mut exchange);
            assert!(files(&root) == before, "nothing is written until it is noted");
            assert_eq!(exchange.finish(|| Err("disk full".into())), Err("disk full".into()));
            assert!(files(&root) == before);
        };
        let wanted = json!({ "30104": 2, "41001": 1 });
        let take = |exchange: &mut Exchange| drop(exchange.take("tika", wanted.as_object().unwrap()).unwrap().unwrap());
        // There is no backpack yet, and the ingredients are still where an earlier version kept them.
        earlier_record(&root);
        not_noted(&take);
        // As the agent writes it, which is not how it is written here.
        let text = r#"{"schema_version": 1, "sections": {"planting": {"items": {"30104": 3}, "unknown": 0, "updated_at": "2026-01-01T00:00:00Z"}}, "updated_at": null}"#;
        std::fs::create_dir_all(FILES.dir(&root).join("CN")).unwrap();
        std::fs::write(backpack_path(&root, ACCOUNT), text).unwrap();
        not_noted(&take);
        assert!(give(&root, "tika", wanted.clone()));
        not_noted(&|exchange| exchange.put_back("tika", &Receipt { from: None }).unwrap());
        take_back(&root, "tika");
        let view = told_of(&root, ACCOUNT).unwrap();
        assert_eq!([held(&view, "30104"), held(&view, "41001")], [json!([3]), json!([1, 0, 2])]);
        std::fs::remove_dir_all(root).unwrap();
    }

    /// All of this takes less than a second, which is as exact as the times in the file are.
    #[test]
    fn a_gift_comes_back_unless_the_thing_itself_was_counted_again() {
        let creatures = |count: u64| json!({ "creatures": { "unknown": 0, "items": [cell("41001", Some(count), 1), cell("41001", Some(3), 3)] } });
        let planting = |count: u64| json!({ "planting": { "unknown": 0, "items": [cell("30104", Some(count), 0), cell("30220", Some(3), 0), cell("50130", Some(4), 0)] } });
        let scanned = |root: &Path, tabs: Value| drop(read(root, ACCOUNT, tabs).unwrap());
        let edited = |root: &Path, changes: Value| drop(edit(root, changes).unwrap());
        // 粉蝶兰, whose tab shows all of its kind, and a fish by its star levels.
        type Happened<'a> = &'a dyn Fn(&Path);
        let since: [(&str, Happened, Value); 8] = [
            ("nothing happened", &|_| (), json!([[5], [3, 0, 3]])),
            ("others were typed in", &|root| edited(root, json!({ "30220": [0], "50130": [9] })), json!([[5], [3, 0, 3]])),
            ("another star level was typed in", &|root| edited(root, json!({ "41001": [null, 8, null] })), json!([[5], [3, 8, 3]])),
            ("these were typed in", &|root| edited(root, json!({ "30104": [7], "41001": [8, null, null] })), json!([[7], [8, 0, 3]])),
            ("one tab was scanned", &|root| scanned(root, planting(4)), json!([[4], [3, 0, 3]])),
            ("the other tab was scanned", &|root| scanned(root, creatures(2)), json!([[5], [2, 0, 3]])),
            ("a tab with neither was scanned", &|root| scanned(root, json!({ "furniture": { "unknown": 0, "items": [] } })), json!([[5], [3, 0, 3]])),
            ("another gift was given", &|root| assert!(give(root, "isaki", json!({ "30104": 1, "41001": 1 }))), json!([[4], [2, 0, 3]])),
        ];
        for (what, happened, left) in since {
            let root = make_temp_root("backpack-since");
            scanned(&root, planting(5));
            scanned(&root, creatures(3));
            assert!(give(&root, "tika", json!({ "30104": 1, "41001": 1 })), "{what}");
            happened(&root);
            take_back(&root, "tika");
            let view = told_of(&root, ACCOUNT).unwrap();
            assert_eq!(json!([held(&view, "30104"), held(&view, "41001")]), left, "{what}");
            // It is noted no longer, and nothing is written for that once more.
            let before = files(&root);
            take_back(&root, "tika");
            assert!(files(&root) == before, "{what}");
            std::fs::remove_dir_all(root).unwrap();
        }
    }

    /// A scan that could not tell leaves the number the gift was taken of, as an old one. That is no new count, and none anybody goes by.
    #[test]
    fn a_gift_comes_back_to_an_old_number_and_not_to_the_next_one_that_is_read() {
        let root = make_temp_root("backpack-given-old");
        let scan = |unknown: u64, wood: &[u64], fish: &[u64]| {
            let cells = |id: &str, counts: &[u64], stars: u64| counts.iter().map(|count| cell(id, Some(*count), stars)).collect::<Vec<_>>();
            read(&root, ACCOUNT, json!({
                "planting": { "unknown": unknown, "items": cells("30104", wood, 0) }, "creatures": { "unknown": unknown, "items": cells("41001", fish, 1) },
            })).unwrap();
        };
        // The number, and whether it is an old one: on the tab and with one star.
        let left = || ["30104", "41001"].map(|id| {
            let level = told_of(&root, ACCOUNT).unwrap()["inventory"]["items"][id]["levels"][0].take();
            level.get("old").map_or((level["count"].clone(), false), |old| {
                assert_eq!((&level["count"], &level["sure"]), (&json!(0), &json!(false)));
                (old.clone(), true)
            })
        });
        let both = json!({ "30104": 1, "41001": 1 });
        scan(0, &[5], &[3]);
        assert!(give(&root, "tika", both.clone()));
        scan(1, &[], &[]);
        assert_eq!(left(), [(json!(4), true), (json!(2), true)]);
        take_back(&root, "tika");
        assert_eq!(left(), [(json!(5), true), (json!(3), true)]);
        scan(0, &[5], &[3]);
        assert!(give(&root, "tika", both));
        scan(1, &[], &[]);
        scan(1, &[4], &[2]);
        take_back(&root, "tika");
        assert_eq!(left(), [(json!(4), false), (json!(2), false)]);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_later_gift_leaves_the_one_before_it_given() {
        let root = make_temp_root("backpack-later-gift");
        let count = |fish: u64| drop(read(&root, ACCOUNT, json!({
            "planting": { "unknown": 0, "items": [cell("30104", Some(5), 0)] }, "creatures": { "unknown": 0, "items": [cell("41001", Some(fish), 1)] },
        })).unwrap());
        let left = || {
            let view = told_of(&root, ACCOUNT).unwrap();
            [held(&view, "30104"), held(&view, "41001")]
        };
        let both = json!({ "30104": 1, "41001": 1 });
        count(3);
        give(&root, "isaki", both.clone());
        count(3);
        // Taken from the same things, which says nothing about the gift before they were counted.
        give(&root, "tika", both.clone());
        take_back(&root, "isaki");
        assert_eq!(left(), [json!([4]), json!([2, 0, 0])]);
        // To the same neighbor on the next day, and something else.
        give(&root, "tika", json!({ "41001": 1 }));
        take_back(&root, "tika");
        assert_eq!(left(), [json!([4]), json!([2, 0, 0])]);
        assert!([stored(&root, "planting"), stored(&root, INGREDIENTS)].iter().all(|section| section.get("given").is_none()));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn what_was_given_of_a_thing_nobody_could_count_is_remembered_until_somebody_does() {
        let root = make_temp_root("backpack-given-unread");
        let scan = |began: &str| {
            let found = json!({
                "planting": { "cells": 4, "unknown": 0, "items": [cell("30104", None, 0), cell("50130", None, 0), cell("30161", Some(1), 0), cell("30161", None, 0)] },
                "creatures": { "cells": 1, "unknown": 0, "items": [cell("41001", None, 2)] },
            });
            let mut scan = Found::now(ACCOUNT, true, Map::from_iter([("results".to_string(), found)]));
            scan.since = began.into();
            keep_scan(&root, scan).unwrap();
        };
        let ids = ["30104", "50130", "30161", "41001"];
        // How many there surely are nobody can say of any, but that there is one; and whether that one was given away.
        let given = || {
            let items = told_of(&root, ACCOUNT).unwrap()["inventory"]["items"].take();
            assert!(ids.iter().all(|id| items[id]["levels"].as_array().is_some_and(|levels| levels.iter().any(|level| level["unread"] == true))), "{items}");
            ids.map(|id| items[id]["given"] == true)
        };
        let everything = || json!({ "30104": 1, "50130": 1, "30161": 1, "41001": 1 });
        const LATER: &str = "9999-12-31T00:00:00Z";
        scan(LATER);
        let sections = || ["planting", "creatures", INGREDIENTS].map(|name| stored(&root, name));
        let before = sections();
        assert_eq!(given(), [false; 4]);
        assert!(give(&root, "tika", everything()));
        // One of the apples was counted, and that one went.
        assert_eq!(given(), [true, true, false, true]);
        assert!(give(&root, "isaki", everything()));
        assert_eq!(given(), [true; 4]);
        take_back(&root, "isaki");
        assert_eq!(given(), [true, true, false, true]);
        take_back(&root, "tika");
        assert_eq!(sections(), before);
        // Given on another day it is gone, whatever becomes of the next gift.
        give(&root, "tika", json!({ "30104": 1 }));
        give(&root, "tika", json!({ "41001": 1 }));
        take_back(&root, "tika");
        assert_eq!(given(), [true, false, false, false]);
        // A scan that was under way when it was given may have seen it before that, and one that began later has not.
        give(&root, "tika", everything());
        scan("2026-01-01T00:00:00Z");
        assert_eq!(given(), [true, true, false, true]);
        scan(LATER);
        assert_eq!(given(), [false; 4]);
        give(&root, "tika", everything());
        edit(&root, json!({ "30104": [3], "41001": [null, 2, null] })).unwrap();
        take_back(&root, "tika");
        let view = told_of(&root, ACCOUNT).unwrap();
        assert_eq!([held(&view, "30104"), held(&view, "41001")], [json!([3]), json!([0, 2, 0])]);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_gift_during_a_scan_comes_back_after_it() {
        let root = make_temp_root("backpack-given-meanwhile");
        let tabs = |began: &str| {
            let found = json!({ "planting": { "cells": 1, "unknown": 0, "items": [cell("30104", Some(5), 0)] }, "creatures": { "cells": 1, "unknown": 0, "items": [cell("41001", Some(3), 1)] } });
            let mut scan = Found::now(ACCOUNT, true, Map::from_iter([("results".to_string(), found)]));
            scan.since = began.into();
            keep_scan(&root, scan).unwrap();
            let view = told_of(&root, ACCOUNT).unwrap();
            [held(&view, "30104"), held(&view, "41001")]
        };
        tabs("9999-12-31T00:00:00Z");
        give(&root, "tika", json!({ "30104": 1, "41001": 1 }));
        assert_eq!(tabs("2026-01-01T00:00:00Z"), [json!([4]), json!([2, 0, 0])]);
        take_back(&root, "tika");
        assert_eq!(tabs("2026-01-01T00:00:00Z"), [json!([5]), json!([3, 0, 0])]);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_backpack_that_nothing_is_taken_from_is_left_alone() {
        let root = make_temp_root("backpack-left-alone");
        std::fs::create_dir_all(FILES.dir(&root).join("CN")).unwrap();
        std::fs::write(backpack_path(&root, ACCOUNT), "{}").unwrap();
        assert_eq!(Exchange::with(&root, ACCOUNT).finish(|| Ok(())), Ok(()));
        assert!(Exchange::with(&root, ACCOUNT).take("tika", &Map::new()).is_err());
        assert_eq!(std::fs::read_to_string(backpack_path(&root, ACCOUNT)).unwrap(), "{}");
        for no_receipt in [json!(null), json!(false), json!([]), json!({ "from": 1 }), json!({ "from": "CN:../x" })] {
            assert!(Receipt::kept(&no_receipt).is_none(), "{no_receipt}");
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_number_typed_in_during_a_scan_stands_whatever_tab_the_scan_read_it_on() {
        let root = make_temp_root("backpack-typed-meanwhile");
        edit(&root, json!({ "30104": [3] })).unwrap();
        let tab = |count: u64| json!({ "cells": 1, "unknown": 0, "items": [cell("30104", Some(count), 0)] });
        for (began, left) in [("2026-01-01T00:00:00Z", 3), ("9999-12-31T00:00:00Z", 6)] {
            let fields = Map::from_iter([("results".to_string(), json!({ "consumables": tab(7), "planting": tab(6) }))]);
            let mut scan = Found::now(ACCOUNT, true, fields);
            scan.since = began.into();
            keep_scan(&root, scan).unwrap();
            assert_eq!(held(&told_of(&root, ACCOUNT).unwrap(), "30104"), json!([left]), "since {began}");
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_thing_on_several_cells_is_added_up_unless_one_could_not_be_read() {
        let root = make_temp_root("backpack-cells");
        for (one, other) in [(Some(26), Some(2)), (Some(26), None), (None, Some(2))] {
            save_cells(&root, json!({ "furniture": { "unknown": 0, "items": [cell("1", one, 0), cell("1", other, 0)] } }));
            let sum = one.zip(other).map(|(one, other)| one + other);
            assert_eq!(stored(&root, "furniture")["items"], json!({ "1": sum }));
        }
        let after = save_cells(&root, json!({ "creatures": { "unknown": 1, "items": [
            cell("41001", Some(4), 3), cell("41001", Some(99), 1), cell("41001", Some(12), 1), cell("41002", Some(5), 1),
            cell("41002", None, 2), cell("41006", Some(7), 0), cell("44062", Some(2), 1), cell("44062", Some(1), 2),
        ] } }));
        assert_eq!(after["items"], json!({ "41001": [111, 0, 4], "41002": [5, 0, 0] }));
        assert_eq!(after["unresolved"], json!([
            { "rank": 0, "stars": 2, "count": null, "material": "41002" },
            { "rank": 0, "stars": 0, "count": 7, "material": "41006" },
        ]));
        // Fireflies are no ingredient.
        assert_eq!(stored(&root, "creatures")["items"], json!({ "44062": 3 }));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_thing_that_no_list_has_leaves_a_tab_in_doubt_where_the_lists_have_everything() {
        let root = make_temp_root("backpack-unlisted");
        let before = json!({ "creatures": { "unknown": 0, "items": [cell("41011", Some(6), 1)] }, "planting": { "unknown": 0, "items": [] } });
        save_cells(&root, before);
        // Review of #1606: in a game in 繁體中文 the card of 罗非鱼 says 吳郭魚, which no list has.
        let after = save_cells(&root, json!({
            "others": { "unknown": 0, "items": [cell("201016", Some(3), 0), unlisted()] },
            "furniture": { "unknown": 1, "items": [cell("1101", Some(1), 0), unlisted()] },
            "creatures": { "unknown": 0, "items": [cell("41001", Some(4), 3), unlisted()] },
            "planting": { "unknown": 1, "items": [cell("120110", Some(32), 0), unlisted()] },
        }));
        let doubts = ["others", "furniture", "creatures", "planting"].map(|tab| stored(&root, tab)["unknown"].clone());
        assert_eq!(doubts, [0, 2, 1, 2].map(|n| json!(n)));
        // It may be the one that was counted before, or any other that was not seen.
        assert_eq!(after["items"], json!({ "41001": [0, 0, 4], "120110": [32] }));
        assert_eq!((&after["carried"], &after["coverage"]), (&json!({ "41011": [6, 0, 0] }), &json!("partial")));
        let unknown = &told_of(&root, ACCOUNT).unwrap()["inventory"]["unknown"];
        assert_eq!((&unknown["41002"], &unknown["50130"]), (&json!([1, 2, 3]), &json!([0])));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn ingredients_still_in_the_old_place_are_moved_and_malformed_ones_refused() {
        let root = make_temp_root("backpack-old-ingredients");
        let path = root.join("config/cuisine/CN/500000001.json");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let old = json!({
            "schema_version": 1, "cooking_level": 7, "recipes": {},
            "inventory": { "items": { "41001": [5, 1, 0], "50130": [18] }, "source": "scan" },
        });
        std::fs::write(&path, serde_json::to_vec(&old).unwrap()).unwrap();
        for bad in [
            json!({ "consumables": { "unknown": 0, "items": [{ "id": "41001", "name": "", "count": 3 }] } }),
            json!({ "consumables": { "unknown": 0, "items": [cell("x", Some(1), 0)] } }),
            json!({ "consumables": { "unknown": 0, "items": [cell("41001", Some(1), 4)] } }),
            json!({ "consumables": { "unknown": 0, "items": [cell("41001", Some(0), 1)] } }),
            json!({ "consumables": { "items": [cell("41001", Some(1), 1)] } }),
            json!({ "consumables": { "unknown": 0 } }),
        ] {
            assert!(read(&root, ACCOUNT, bad.clone()).is_err(), "{bad}");
        }
        assert!(!backpack_path(&root, ACCOUNT).exists());
        let view = save(&root, json!({ "consumables": { "items": {}, "unknown": 0 } })).unwrap();
        assert_eq!([held(&view, "41001"), held(&view, "50130")], [json!([5, 1, 0]), json!([18])]);
        assert_eq!(stored(&root, INGREDIENTS), Value::Null);
        let after = save_cells(&root, json!({ "consumables": { "unknown": 0, "items": [cell("41001", Some(7), 1)] } }));
        assert_eq!(after["items"], json!({ "41001": [7, 0, 0], "50130": [18] }));
        let own: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        assert!(own.get("inventory").is_none() && own["cooking_level"] == 7);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_malformed_scan_is_refused_and_a_broken_section_reads_as_never_scanned() {
        let root = make_temp_root("backpack-bad-scan");
        for bad in [
            json!({ "ingredients": { "items": {}, "unknown": 0 } }),
            json!({ "furniture": { "items": { "1": 0 }, "unknown": 0 } }),
            json!({ "furniture": { "items": { "x": 1 }, "unknown": 0 } }),
            json!({ "furniture": { "items": {}, "unknown": -1 } }),
            json!({ "furniture": { "items": {} } }),
            json!({ "clothing": { "items": { "1": 1 }, "unknown": 0 }, "furniture": {} }),
        ] {
            assert!(save(&root, bad).is_err());
        }
        for (cells, more) in [(1, json!({})), (0, json!({ "furniture": { "cells": 0, "unknown": 0, "items": [], "rows": 0 } }))] {
            let mut results = json!({ "others": { "cells": cells, "unknown": 0, "items": [] } });
            results.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
            let fields = Map::from_iter([("results".to_string(), results)]);
            assert!(keep_scan(&root, Found::now(ACCOUNT, true, fields)).is_err(), "a cell or a field that nobody accounts for");
        }
        assert!(!backpack_path(&root, ACCOUNT).exists());
        put_section(&root, ACCOUNT, "furniture", &json!({ "items": 3 }), "2026-01-01T00:00:00Z");
        let view = told_of(&root, ACCOUNT).unwrap();
        assert_eq!((&view["inventory"]["looks"], &view["inventory"]["unreadable"]), (&json!({}), &json!(["furniture"])));
        let view = save(&root, json!({ "furniture": { "items": { "1": 1 }, "unknown": 9 } })).unwrap();
        assert_eq!(held(&view, "1"), json!([1]));
        // A broken inventory leaves everything else readable, and says nothing about any ingredient.
        put_section(&root, ACCOUNT, INGREDIENTS, &json!({ "items": 3 }), "2026-01-01T00:00:00Z");
        let view = told_of(&root, ACCOUNT).unwrap();
        assert_eq!(held(&view, "1"), json!([1]));
        assert_eq!((&view["inventory"]["complete"], &view["inventory"]["unknown"]["50130"]), (&json!(false), &json!([0])));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_scan_is_saved_whole_or_not_at_all() {
        let root = make_temp_root("backpack-whole");
        save(&root, json!({ "furniture": { "items": { "1101": 8 }, "unknown": 0 } })).unwrap();
        let tabs = json!({
            "furniture": { "unknown": 0, "items": [cell("1101", Some(3), 0)] },
            "creatures": { "unknown": 0, "items": [cell("41001", Some(1), 1), cell("41003", None, 1)] },
        });
        let scan = || read(&root, ACCOUNT, tabs.clone());
        // With what is recorded already it would be more than can be read again.
        let nameless = json!({ "rank": 0, "stars": 0, "count": null });
        put_section(&root, ACCOUNT, INGREDIENTS, &json!({ "items": {}, "unresolved": vec![nameless; 4096] }), "2026-01-01T00:00:00Z");
        refused(&root, scan, NOT_READABLE);
        put_section(&root, ACCOUNT, INGREDIENTS, &json!({ "items": {} }), "2026-01-01T00:00:00Z");
        #[cfg(windows)]
        {
            let _held = crate::hold(&backpack_path(&root, ACCOUNT));
            refused(&root, scan, "无法保存背包记录。");
        }
        let view = scan().unwrap();
        assert_eq!([held(&view, "1101"), held(&view, "41001")], [json!([3]), json!([1, 0, 0])]);
        std::fs::remove_dir_all(root).unwrap();
    }

    /// The numbers of the tabs are another matter: they are saved, and the receipt names the ingredients.
    #[test]
    fn ingredients_whose_record_does_not_read_stay_as_they_are_when_a_scan_saw_some() {
        let root = make_temp_root("backpack-kept-broken");
        let cooking = crate::account_files::COOKING.path(&root, ACCOUNT);
        std::fs::create_dir_all(cooking.parent().unwrap()).unwrap();
        let tabs = || json!({ "furniture": { "unknown": 0, "items": [cell("1101", Some(3), 0)] }, "creatures": { "unknown": 0, "items": [cell("41001", Some(1), 1)] } });
        let kept = |in_backpack: Value| {
            let mut scanned = tabs();
            for tab in scanned.as_object_mut().unwrap().values_mut() {
                tab["cells"] = json!(1);
            }
            let kept = keep_scan(&root, Found::now(ACCOUNT, true, Map::from_iter([("results".to_string(), scanned)]))).unwrap();
            assert_eq!(json!(kept)["unsaved"], json!(["ingredients"]));
            assert_eq!((stored(&root, "furniture")["items"].clone(), stored(&root, INGREDIENTS)), (json!({ "1101": 3 }), in_backpack));
        };
        // A cooking record of a form that nobody knows: they may still be in there.
        std::fs::write(&cooking, r#"{"schema_version": 2}"#).unwrap();
        kept(Value::Null);
        assert_eq!(std::fs::read_to_string(&cooking).unwrap(), r#"{"schema_version": 2}"#);
        std::fs::remove_file(&cooking).unwrap();
        put_section(&root, ACCOUNT, INGREDIENTS, &json!({ "items": 3 }), "2026-01-01T00:00:00Z");
        kept(json!({ "items": 3 }));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_scan_that_saw_nothing_leaves_no_file() {
        let root = make_temp_root("backpack-no-tabs");
        let fields = Map::from_iter([("results".to_string(), json!({}))]);
        assert_eq!(keep_scan(&root, Found::now(ACCOUNT, true, fields)), Err(NotKept::Nothing));
        assert!(!backpack_path(&root, ACCOUNT).exists());
        std::fs::remove_dir_all(root).unwrap();
    }

    fn edit(root: &Path, changes: Value) -> Result<Value, String> {
        edit_of(root, ACCOUNT, changes)
    }

    #[test]
    fn an_edit_that_could_not_be_read_again_is_refused_and_changes_nothing() {
        let root = make_temp_root("backpack-edit-unreadable");
        edit(&root, json!({ "30104": [4], "30161": [12] })).unwrap();
        let both = |levels: Value| edit(&root, json!({ "30104": [9], "41002": levels }));
        // An ingredient has three star levels or none.
        for levels in [json!([5, null]), json!([null, 5]), json!([5, 1]), json!([null]), json!([]), json!([1, 2, 3, 4])] {
            refused(&root, || both(levels), "库存数量无效。");
        }
        // Each stack without stars may be at either level that is left open: too many to be read again.
        let starless = json!({ "rank": 0, "stars": 0, "count": null, "material": "41002" });
        let many = json!({ "items": { "41002": [7, 0, 0] }, "unresolved": vec![starless; 2100] });
        put_section(&root, ACCOUNT, INGREDIENTS, &many, "2026-01-01T00:00:00Z");
        refused(&root, || both(json!([null, 2, null])), NOT_READABLE);
        assert_eq!(held(&edit(&root, json!({ "41002": [1, 2, 3] })).unwrap(), "41002"), json!([1, 2, 3]));
        // Nor can a tab with more things than it may hold.
        let many: Map<String, Value> = (1..=4097).map(|id| (format!("9{id:06}"), json!([1]))).collect();
        refused(&root, || edit(&root, Value::Object(many)), NOT_READABLE);
        std::fs::remove_dir_all(root).unwrap();
    }

    /// The same stories as in `ingredients`, through the file.
    #[test]
    fn what_an_edit_saved_is_what_the_next_read_gives() {
        let stories = include_str!("../../../../../tests/fixtures/cooking/inventory_events.json");
        let mut typed = 0;
        for story in serde_json::from_str::<Vec<Value>>(stories).unwrap() {
            let mut before = story["start"].clone();
            for step in story["steps"].as_array().unwrap() {
                if step.get("typed").is_some() {
                    let root = make_temp_root("backpack-edit-read");
                    if !before.is_null() {
                        put_section(&root, ACCOUNT, INGREDIENTS, &before, "2026-01-01T00:00:00Z");
                    }
                    let saved = edit(&root, step["typed"].clone()).unwrap();
                    assert_eq!(told_of(&root, ACCOUNT).unwrap(), saved, "{}", story["says"]);
                    assert_eq!(saved["inventory"]["unreadable"], json!([]), "{}", story["says"]);
                    assert_eq!(stored(&root, INGREDIENTS)["items"], step["stored"]["items"], "{}", story["says"]);
                    std::fs::remove_dir_all(root).unwrap();
                    typed += 1;
                }
                before = step["stored"].clone();
            }
        }
        assert!(typed > 8, "{typed}");
    }

    /// The ingredients of an earlier version are in the cooking record until the backpack has them. That write counts; the rest can wait.
    #[cfg(windows)]
    #[test]
    fn ingredients_are_saved_although_their_earlier_place_cannot_be_cleared() {
        type Change<'a> = &'a dyn Fn(&Path) -> Value;
        let scan = |root: &Path| read(root, ACCOUNT, json!({ "consumables": { "unknown": 0, "items": [cell("30161", Some(7), 0)] } })).unwrap();
        let number = |root: &Path| edit(root, json!({ "30161": [7] })).unwrap();
        let level = |root: &Path| cook(root, json!({ "cooking_level": 4 })).unwrap();
        for (change, next) in [(&scan as Change, &number as Change), (&number, &level)] {
            let root = make_temp_root("backpack-earlier-held");
            let (path, record) = earlier_record(&root);
            let held_open = crate::hold(&path);
            let both = |view: &Value| assert_eq!([held(view, "30161"), held(view, "41001")], [json!([7]), json!([1, 0, 2])]);
            both(&change(&root));
            // Both files have them now, and only the backpack is asked.
            assert_eq!(json_at(&path), record);
            both(&told_of(&root, ACCOUNT).unwrap());
            // A level is in that file itself, so it is not saved.
            assert!(cook(&root, json!({ "cooking_level": 5 })).is_err());
            assert_eq!(json_at(&path), record);
            both(&told_of(&root, ACCOUNT).unwrap());
            drop(held_open);
            // The next change to either record clears it.
            next(&root);
            assert!(json_at(&path).get("inventory").is_none() && json_at(&path)["cooking_level"] == 4);
            both(&told_of(&root, ACCOUNT).unwrap());
            std::fs::remove_dir_all(root).unwrap();
        }
    }

    #[cfg(windows)]
    #[test]
    fn an_edit_of_a_tab_and_of_ingredients_is_saved_as_one() {
        let root = make_temp_root("backpack-edit-one");
        let (path, _) = earlier_record(&root);
        // What cannot be cleared there waits, and nothing else does.
        let earlier = crate::hold(&path);
        let view = edit(&root, json!({ "30104": [4], "41002": [1, 0, 2] })).unwrap();
        assert_eq!([held(&view, "30104"), held(&view, "41002"), held(&view, "41001")], [json!([4]), json!([1, 0, 2]), json!([1, 0, 2])]);
        let backpack = crate::hold(&backpack_path(&root, ACCOUNT));
        refused(&root, || edit(&root, json!({ "30104": [5], "41002": null })), "无法保存背包记录。");
        assert_eq!(told_of(&root, ACCOUNT).unwrap(), view);
        drop((earlier, backpack));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_number_entered_by_hand_stays_until_the_next_scan() {
        let root = make_temp_root("backpack-edit");
        let scan =
            |items: Value, unknown: u32| json!({ "planting": { "items": items, "unknown": unknown } });
        save(&root, scan(json!({ "1": 5, "2": null, "4": 6 }), 1)).unwrap();
        save(&root, scan(json!({ "1": 5, "2": null }), 1)).unwrap();
        date(&root, "planting", "2026-01-01T00:00:00Z");
        let changes = json!({ "1": [0], "2": [7], "4": [8], "5": [0], "41001": [1, 0, 2] });
        let view = edit(&root, changes).unwrap();
        let section = stored(&root, "planting");
        assert_eq!(section["items"], json!({ "2": 7, "4": 8 }));
        // The scan keeps its time and what it said of the other cells.
        assert_eq!(section["updated_at"], "2026-01-01T00:00:00Z");
        assert_eq!(section["unknown"], 1);
        assert_eq!(section["source"], "scan");
        assert!(section.get("carried").is_none() && section.get("carried_at").is_none());
        let edited: Vec<_> = section["edited"].as_object().unwrap().keys().collect();
        assert_eq!(edited, ["1", "2", "4", "5"]);
        assert_eq!(stored(&root, INGREDIENTS)["items"], json!({ "41001": [1, 0, 2] }));
        let typed = |id: &str| view["inventory"]["items"][id]["levels"][0].clone();
        assert_eq!(typed("2"), json!({ "count": 7, "sure": true, "typed": true, "at": section["edited"]["2"] }));
        assert_eq!(typed("5"), json!({ "count": 0, "sure": true, "typed": true, "at": section["edited"]["5"] }));
        assert_eq!(told_of(&root, ACCOUNT).unwrap(), view);
        save(&root, scan(json!({ "1": 3 }), 0)).unwrap();
        let section = stored(&root, "planting");
        assert_eq!(section["items"], json!({ "1": 3 }));
        assert!(section.get("edited").is_none());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_number_goes_where_a_scan_would_put_it_and_none_is_a_number_too() {
        let root = make_temp_root("backpack-edit-place");
        // Wood, two insects, and two ingredients, of which there are three star levels and one.
        let view = edit(&root, json!({ "30104": [8], "44053": [2], "44062": [0], "41019": [0, 0, 0], "50195": [5] })).unwrap();
        assert_eq!(stored(&root, "planting")["items"], json!({ "30104": 8 }));
        assert_eq!(stored(&root, "creatures")["items"], json!({ "44053": 2 }));
        assert_eq!(stored(&root, INGREDIENTS)["items"], json!({ "41019": [0, 0, 0], "50195": [5] }));
        assert_eq!((held(&view, "41019"), held(&view, "44062")), (json!([0, 0, 0]), json!([0])));
        assert_eq!([&view["inventory"]["unknown"]["41019"], &view["inventory"]["unknown"]["44062"]], [&Value::Null; 2]);
        // Typed numbers are no scan of any tab.
        let looks: Vec<&String> = view["inventory"]["looks"].as_object().unwrap().keys().collect();
        assert_eq!(looks, [INGREDIENTS]);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn what_was_recorded_before_an_account_was_known_is_mentioned_and_left_alone() {
        let root = make_temp_root("backpack-before-account");
        assert_eq!(told_of(&root, ACCOUNT).unwrap()["before_account"], false);
        let entered = json!({ "30104": [4] });
        let view = edit_of(&root, "default", entered.clone()).unwrap();
        assert_eq!(view["before_account"], false);
        let path = backpack_path(&root, "default");
        let kept = std::fs::read(&path).unwrap();
        let view = told_of(&root, ACCOUNT).unwrap();
        assert_eq!((&view["inventory"]["items"], &view["before_account"]), (&json!({}), &json!(true)));
        let view = edit(&root, entered).unwrap();
        assert_eq!(view["before_account"], true);
        assert_eq!(std::fs::read(&path).unwrap(), kept);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_section_entered_by_hand_does_not_pass_for_a_scan() {
        let root = make_temp_root("backpack-edit-first");
        for bad in [
            json!({ "x": [1] }),
            json!({ "x": null }),
            json!({ "1": [-1] }),
            json!({ "1": [1_000_000] }),
            json!({ "1": 1 }),
            json!({ "1": [1, 2] }),
            json!({ "1": [1], "41001": 3 }),
        ] {
            assert!(edit(&root, bad).is_err());
        }
        assert!(!backpack_path(&root, ACCOUNT).exists());
        edit(&root, json!({ "1": [4] })).unwrap();
        let section = stored(&root, "planting");
        assert_eq!((&section["source"], &section["items"]), (&json!("manual"), &json!({ "1": 4 })));
        let scan = json!({ "planting": { "items": { "2": 1 }, "unknown": 1 } });
        let view = save(&root, scan).unwrap();
        let section = stored(&root, "planting");
        assert_eq!((&section["source"], &section["carried"]), (&json!("scan"), &json!({ "1": 4 })));
        // It is still known to be a number that was typed in, and when.
        assert_eq!(view["inventory"]["items"]["1"]["levels"], json!([
            { "count": 0, "sure": false, "old": 4, "typed": true, "at": section["carried_at"] },
        ]));
        // Nor do ingredients entered here, or the star levels of one that were left open.
        edit(&root, json!({ "41001": [5, null, null] })).unwrap();
        let ingredients = stored(&root, INGREDIENTS);
        assert_eq!(ingredients["items"], json!({ "41001": [5, 0, 0] }));
        assert_eq!(ingredients["unread_levels"], json!({ "41001": [2, 3] }));
        assert_eq!(ingredients["coverage"], "partial");
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_backpack_in_an_unknown_format_is_not_overwritten() {
        let root = make_temp_root("backpack-scan-format");
        let path = backpack_path(&root, ACCOUNT);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, br#"{"schema_version": 2, "sections": {}}"#).unwrap();
        let before = std::fs::read(&path).unwrap();
        assert!(told_of(&root, ACCOUNT).is_err());
        assert!(save(&root, json!({ "furniture": { "items": {}, "unknown": 0 } })).is_err());
        assert_eq!(std::fs::read(&path).unwrap(), before);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn typing_changes_one_ingredient_and_keeps_the_rest() {
        let root = make_temp_root("backpack-one-ingredient");
        let scan = json!({ "items": { "41001": [3, 0, 1], "30161": [12] }, "source": "scan", "updated_at": "2026-12-01T08:00:00Z" });
        put_section(&root, ACCOUNT, INGREDIENTS, &scan, "2026-12-01T08:00:00Z");
        edit(&root, json!({ "41001": [3, 2, 1], "30161": null, "41002": [0, 0, 4] })).unwrap();
        let typed = stored(&root, INGREDIENTS);
        assert_eq!(typed["items"], json!({ "41001": [3, 2, 1], "41002": [0, 0, 4] }));
        assert_eq!(typed["source"], "manual");
        assert!(typed["updated_at"].is_string());
        for bad in [
            json!({ "41001": [] }),
            json!({ "41001": [1, 2, 3, 4] }),
            json!({ "41001": [-1] }),
            json!({ "41001": [1_000_000] }),
            json!({ "41001": [null, null, null] }),
            json!({ "41001": [1, null] }),
        ] {
            assert!(edit(&root, bad.clone()).is_err(), "{bad}");
        }
        assert_eq!(stored(&root, INGREDIENTS), typed);
        // Null forgets anything else as well: nobody knows any more whether there is some.
        let known = |view: &Value| (held(view, "30104"), view["inventory"]["unknown"].get("30104").cloned());
        assert_eq!(known(&edit(&root, json!({ "30104": [0] })).unwrap()), (json!([0]), None));
        assert_eq!(known(&edit(&root, json!({ "30104": null })).unwrap()), (json!([]), Some(json!([0]))));
        std::fs::remove_dir_all(root).unwrap();
    }

    /// Two pages show what was there before either was used. The client sends only what was typed in on a page, and reads the same cases for
    /// that (`client/tests/materialStock.test.ts`).
    #[test]
    fn numbers_typed_in_on_two_pages_that_were_not_read_again_both_stay() {
        let cases = include_str!("../../../../../tests/fixtures/cooking/stale_page_edits.json");
        for case in serde_json::from_str::<Vec<Value>>(cases).unwrap() {
            let root = make_temp_root("backpack-stale-pages");
            put_section(&root, ACCOUNT, INGREDIENTS, &case["ingredients"], "2026-12-23T07:00:00Z");
            for entered in case["entered"].as_array().unwrap() {
                edit(&root, entered.clone()).unwrap();
            }
            let items = told_of(&root, ACCOUNT).unwrap()["inventory"]["items"].take();
            for (id, known) in case["known"].as_object().unwrap() {
                let levels = items[id]["levels"].as_array().unwrap().iter();
                let told: Vec<Value> = levels.map(|level| if level["sure"] == true { level["count"].clone() } else { Value::Null }).collect();
                assert_eq!(json!(told), *known, "{}: {id}", case["says"]);
            }
            std::fs::remove_dir_all(root).unwrap();
        }
    }

    #[test]
    fn a_list_begun_by_hand_does_not_pass_for_a_complete_one() {
        let root = make_temp_root("backpack-begun-by-hand");
        // Nobody looked for the other ingredients: they are not known, rather than none.
        edit(&root, json!({ "50195": [5] })).unwrap();
        assert_eq!(stored(&root, INGREDIENTS)["coverage"], "partial");
        // A look at the whole list was one at the others, and a number corrected afterwards takes nothing from it.
        put_section(&root, ACCOUNT, INGREDIENTS, &json!({ "items": { "50195": [4] }, "source": "scan" }), "2026-12-01T08:00:00Z");
        edit(&root, json!({ "30161": [5] })).unwrap();
        assert!(stored(&root, INGREDIENTS).get("coverage").is_none());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_typed_number_takes_the_place_of_what_a_partial_scan_carried_or_missed_for_it() {
        let root = make_temp_root("backpack-edit-partial");
        let nameless = json!({ "rank": 1, "stars": 2, "count": null });
        let scan = json!({
            "items": { "41001": [0, 4, 0] }, "source": "scan", "coverage": "partial", "updated_at": "2026-12-02T08:00:00Z",
            "unresolved": [{ "rank": 0, "stars": 3, "count": null, "material": "41001" }, nameless],
            "carried": { "41001": [3, 0, 1], "30161": [12] }, "carried_at": "2026-12-01T08:00:00Z",
        });
        put_section(&root, ACCOUNT, INGREDIENTS, &scan, "2026-12-02T08:00:00Z");
        let view = edit(&root, json!({ "41001": [1, 4, 2] })).unwrap();
        let left = stored(&root, INGREDIENTS);
        assert_eq!((&left["items"]["41001"], &left["carried"]), (&json!([1, 4, 2]), &json!({ "30161": [12] })));
        assert_eq!((&left["unresolved"], &left["coverage"]), (&json!([nameless]), &json!("partial")));
        assert_eq!(left["carried_at"], "2026-12-01T08:00:00Z");
        assert_eq!(told_of(&root, ACCOUNT).unwrap(), view);
        // The last old number goes with its time. The scan still did not cover the list.
        edit(&root, json!({ "30161": null })).unwrap();
        let left = stored(&root, INGREDIENTS);
        assert!(["carried", "carried_at"].iter().all(|field| left.get(*field).is_none()) && left["coverage"] == "partial");
        std::fs::remove_dir_all(root).unwrap();
    }

    /// A cooking record from before there was a backpack, with its ingredients in it.
    fn earlier_record(root: &Path) -> (std::path::PathBuf, Value) {
        let path = crate::account_files::COOKING.path(root, ACCOUNT);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let record = json!({
            "schema_version": 1, "cooking_level": 4, "recipes": {}, "collected": null, "collected_recipes": null, "updated_at": "2026-12-01T08:00:00Z",
            "inventory": { "items": { "41001": [1, 0, 2] }, "source": "scan", "updated_at": "2026-12-01T08:00:00Z" },
        });
        std::fs::write(&path, record.to_string()).unwrap();
        (path, record)
    }

    fn json_at(path: &Path) -> Value {
        serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
    }

    #[test]
    fn ingredients_from_before_the_backpack_move_in_with_the_first_change_to_either_record() {
        let by_a_level = |root: &Path| drop(cook(root, json!({ "cooking_level": 5 })).unwrap());
        let by_a_number = |root: &Path| drop(edit(root, json!({ "30161": [7] })).unwrap());
        for (change, level, items) in [
            (&by_a_level as &dyn Fn(&Path), 5, json!({ "41001": [1, 0, 2] })),
            (&by_a_number, 4, json!({ "30161": [7], "41001": [1, 0, 2] })),
        ] {
            let root = make_temp_root("backpack-earlier");
            let (path, record) = earlier_record(&root);
            // Looking, or a change of anything else, leaves them there.
            for view in [told_of(&root, ACCOUNT).unwrap(), edit(&root, json!({ "30104": [1] })).unwrap()] {
                assert_eq!(held(&view, "41001"), json!([1, 0, 2]));
            }
            assert_eq!((json_at(&path), stored(&root, INGREDIENTS)), (record, Value::Null));
            change(&root);
            let own = json_at(&path);
            assert!(own.get("inventory").is_none() && own["cooking_level"] == level, "{own}");
            assert_eq!(stored(&root, INGREDIENTS)["items"], items);
            std::fs::remove_dir_all(root).unwrap();
        }
    }

    #[test]
    fn the_backpack_wins_over_ingredients_left_in_the_earlier_place() {
        // A move cut short after its first half: the backpack is written, the cooking record not yet.
        let root = make_temp_root("backpack-cut-short");
        let (path, _) = earlier_record(&root);
        let newer = json!({ "items": { "41001": [9] }, "source": "scan", "updated_at": null });
        put_section(&root, ACCOUNT, INGREDIENTS, &newer, "2026-12-02T00:00:00Z");
        assert_eq!(held(&told_of(&root, ACCOUNT).unwrap(), "41001"), json!([9]));
        cook(&root, json!({ "cooking_level": 5 })).unwrap();
        assert_eq!((stored(&root, INGREDIENTS), json_at(&path).get("inventory").cloned()), (newer, None));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn ingredients_that_make_no_sense_in_the_earlier_place_are_neither_moved_nor_written_over() {
        for left in [json!({ "items": { "41001": [-1] } }), json!({ "items": {}, "unresolved": [123] })] {
            let root = make_temp_root("backpack-earlier-broken");
            let (path, mut record) = earlier_record(&root);
            record["inventory"] = left;
            std::fs::write(&path, record.to_string()).unwrap();
            assert_eq!(told_of(&root, ACCOUNT).unwrap()["inventory"]["unreadable"], json!([INGREDIENTS]));
            // The rest of that file can be read, and is not written: they would be gone.
            assert_eq!(AccountRecord::cooking.read(&root, Some(ACCOUNT)).unwrap()["cooking_level"], 4);
            assert!(cook(&root, json!({ "cooking_level": 1 })).is_err());
            assert!(edit(&root, json!({ "41001": [1, 0, 0] })).is_err());
            assert_eq!(json_at(&path), record);
            // A look at the whole list says all there is.
            assert_eq!(stove(&root, true, json!({ "30161": [7] }), json!([])), saved());
            assert_eq!(held(&told_of(&root, ACCOUNT).unwrap(), "30161"), json!([7]));
            assert_eq!(json_at(&path).get("inventory"), None);
            std::fs::remove_dir_all(root).unwrap();
        }
    }

    #[test]
    fn the_mushroom_without_a_price_is_an_ingredient_however_it_got_here() {
        let root = make_temp_root("backpack-mushroom");
        edit(&root, json!({ "50138": [5] })).unwrap();
        assert_eq!(stored(&root, INGREDIENTS)["items"], json!({ "50138": [5] }));
        let after = save_cells(&root, json!({ "planting": { "unknown": 0, "items": [cell("50138", Some(3), 0)] } }));
        assert_eq!((&after["items"], &stored(&root, "planting")["items"]), (&json!({ "50138": [3] }), &json!({})));
        // It was used up.
        let after = save_cells(&root, json!({ "planting": { "unknown": 0, "items": [] } }));
        assert_eq!(after["items"], json!({}));
        std::fs::remove_dir_all(root).unwrap();
    }

    // ── the list of ingredients at the stove ────────────────────────────────
    const BEFORE: &str = "2026-12-01T08:00:00Z";

    fn stove(root: &Path, whole: bool, items: Value, unresolved: Value) -> Result<Kept, NotKept> {
        let fields = json!({ "whole": whole, "items": items, "unresolved": unresolved });
        keep_ingredients(root, Found::now(ACCOUNT, true, fields.as_object().unwrap().clone()))
    }

    fn saved() -> Result<Kept, NotKept> {
        Ok(Kept::whole(ACCOUNT, true))
    }

    #[test]
    fn what_a_whole_list_does_not_show_is_gone_and_what_a_part_does_not_show_is_an_old_number() {
        let root = make_temp_root("stove-whole");
        put_section(&root, ACCOUNT, "furniture", &json!({ "items": { "1": 2 }, "unknown": 0, "updated_at": BEFORE }), BEFORE);
        let unresolved = json!([{ "rank": 1, "stars": 2, "count": null }, { "rank": null, "stars": 0, "count": null }, { "rank": 0, "stars": 0, "count": 3, "material": "41002" }]);
        assert_eq!(stove(&root, true, json!({ "41002": [5, 2, 1], "30161": [7] }), json!([])), saved());
        assert_eq!(stove(&root, false, json!({ "41002": [0, 4, 0] }), unresolved.clone()), saved());
        let part = stored(&root, INGREDIENTS);
        assert_eq!((&part["items"], &part["carried"], &part["coverage"]), (&json!({ "41002": [0, 4, 0] }), &json!({ "30161": [7], "41002": [5, 0, 1] }), &json!("partial")));
        assert_eq!(part["unresolved"].as_array().unwrap().len(), unresolved.as_array().unwrap().len());
        assert_eq!(stove(&root, true, json!({ "41002": [0, 4, 0] }), json!([])), saved());
        let whole = stored(&root, INGREDIENTS);
        assert_eq!(whole["items"], json!({ "41002": [0, 4, 0] }));
        assert!(["carried", "coverage", "unresolved"].iter().all(|field| whole.get(*field).is_none()));
        // It is about nothing else: not the other tabs, nor the cooking record.
        assert_eq!(stored(&root, "furniture")["items"], json!({ "1": 2 }));
        assert!(!crate::account_files::COOKING.path(&root, ACCOUNT).exists());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_part_of_the_list_without_any_stack_says_nothing_and_a_whole_one_says_that_there_is_none() {
        let root = make_temp_root("stove-nothing");
        stove(&root, true, json!({ "30161": [7] }), json!([])).unwrap();
        let before = stored(&root, INGREDIENTS);
        assert_eq!(stove(&root, false, json!({}), json!([])), Err(NotKept::Nothing));
        assert_eq!(stored(&root, INGREDIENTS), before);
        assert_eq!(stove(&root, true, json!({}), json!([])), saved());
        assert_eq!(stored(&root, INGREDIENTS)["items"], json!({}));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_look_at_the_whole_list_puts_right_an_inventory_that_does_not_read_and_a_part_does_not() {
        let root = make_temp_root("stove-broken");
        let seen = || json!({ "30161": [7] });
        let broken = json!({ "items": { "x": [1] }, "updated_at": BEFORE });
        put_section(&root, ACCOUNT, INGREDIENTS, &broken, BEFORE);
        assert!(stove(&root, false, seen(), json!([])).is_err());
        assert_eq!(stored(&root, INGREDIENTS), broken);
        assert_eq!(stove(&root, true, seen(), json!([])), saved());
        assert_eq!(held(&told_of(&root, ACCOUNT).unwrap(), "30161"), json!([7]));
        // A file of another version stays as it is: the backpack, and the cooking record, where they may have been before.
        let later = r#"{"schema_version": 9, "inventory": "of a later version"}"#;
        std::fs::write(backpack_path(&root, ACCOUNT), later).unwrap();
        assert!(stove(&root, true, seen(), json!([])).is_err());
        assert_eq!(std::fs::read_to_string(backpack_path(&root, ACCOUNT)).unwrap(), later);
        std::fs::remove_file(backpack_path(&root, ACCOUNT)).unwrap();
        let cooking = crate::account_files::COOKING.path(&root, ACCOUNT);
        std::fs::create_dir_all(cooking.parent().unwrap()).unwrap();
        std::fs::write(&cooking, later).unwrap();
        assert!(stove(&root, false, seen(), json!([])).is_err());
        assert_eq!(stove(&root, true, seen(), json!([])), saved());
        assert_eq!(held(&told_of(&root, ACCOUNT).unwrap(), "30161"), json!([7]));
        assert_eq!(std::fs::read_to_string(cooking).unwrap(), later);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_scan_at_the_stove_that_makes_no_sense_changes_nothing() {
        let root = make_temp_root("stove-nonsense");
        for (items, unresolved) in [
            (json!({ "fish": [1] }), json!([])),
            (json!({ "41002": [1, 2, 3, 4] }), json!([])),
            (json!({}), json!([{ "rank": 4 }])),
            (json!({}), json!(["bad"])),
            (json!([]), json!([])),
        ] {
            assert!(stove(&root, true, items.clone(), unresolved.clone()).is_err(), "{items}, {unresolved}");
        }
        assert!(!backpack_path(&root, ACCOUNT).exists());
        std::fs::remove_dir_all(root).unwrap();
    }
}

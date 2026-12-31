//! What one account has collected, as it is marked in the handbooks: creatures, crops, flowers, furniture and outfits, and in
//! the same way the neighbors it has met, the islets it has visited and those whose chest it has opened. The dishes are in
//! its cooking record, where a task that cooks adds what it has just learned.
//!
//! Stored in `config/marks` (`account_files`). The desktop and web clients edit it, and a scan of the backpack marks what it
//! saw (`see`). The agent reads the file by itself, for which ingredients an account surely has not collected (`agent/shared/marks.py`).
//!
//! A handbook goes by a short name of its own, a thing by its id in the game or by a short name of ours. Which things there
//! are the clients know. One that they do not know was marked by a later version: it does not count there, and it stays here.
//!
//! A mark says since when it is there: one that is younger than a look at the album may not have been in the album then. And a
//! handbook says whether a thing without a mark is not collected (`whole`). With marks that are only what somebody happened to
//! see nobody knows that, and whoever goes by it rules out what is there. The game shows some handbooks page by page: what stands
//! for a page (`creature/fish`) counts for the things on it, else what stands for the handbook.
//!
//! A change has any of these, by the grounds there are for it:
//!
//! - `ticked`: the player marked or unmarked it on a page, `{"<handbook>": {"<thing>": true | false}}`. A handbook that begins
//!   with it is whole.
//! - `seen`: a task saw it in the game, `{"<handbook>": ["<thing>"]}`. That unmarks nothing, and a handbook that begins with it
//!   is not whole.
//! - `whole`: `{"<handbook>": true | false}`. True: the game showed all there is of it, and every name was recognized. False: it
//!   said that more is collected than is marked, so nobody knows any more of a thing without a mark.
//! - `old`: the list of a handbook that a browser has kept from before each account had its own, `{"<handbook>": {"things": ["<thing>"],
//!   "whole": true | false}}`. An account takes the list of a handbook once, from whichever browser (`old_lists`). It only adds to what is
//!   there: a handbook that has begun stays as whole as it is, and what the player has unmarked by then stays unmarked.
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::LazyLock;

use serde::Deserialize;
use serde_json::{json, Map, Value};

pub(super) use super::account_files::MARKS as FILES;
use super::account_files::{now, LockedFiles};
use super::entries::{as_it_stands, Entries, Form, Part};
use super::materials::{Material, MATERIALS};
use super::reading::{Found, NotKept};

pub(super) const FORM: Form =
    Form { version: 1, parts: &[MARKS, WHOLE, OLD_LISTS], whole: false, from_earlier: |file| file, told: as_it_stands };
/// `{"<handbook>": {"<thing>": since when it is marked}}`
const MARKS: Part = Part {
    name: "marks",
    depth: 2,
    read: |names, since| (names.iter().all(|name| valid_name(name)) && since.is_string()).then(|| since.clone()),
};
/// `{"<handbook>": whether a thing without a mark is not collected}`. Without an entry nobody has marked anything in it yet.
const WHOLE: Part = Part {
    name: "whole",
    depth: 1,
    read: |names, whole| (valid_name(names[0]) && whole.is_boolean()).then(|| whole.clone()),
};
/// `{"<handbook>": since when the account has the old list of it, or ["<thing>"] as long as it has not}`: those are the things that
/// the player has unmarked and the list must not bring back. It is kept here and not in the browser, for several can have such a list.
const OLD_LISTS: Part = Part {
    name: "old_lists",
    depth: 1,
    read: |names, kept| {
        let is_things = || kept.as_array().is_some_and(|things| things.iter().all(|thing| thing.as_str().is_some_and(valid_name)));
        (valid_name(names[0]) && (kept.is_string() || is_things())).then(|| kept.clone())
    },
};
const INVALID_CHANGE: &str = "收集标记的内容无效。";
const MAX_LEN: usize = 64;
const MAX_HANDBOOKS: usize = 64;
const MAX_THINGS: usize = 8192;

fn valid_name(name: &str) -> bool {
    (1..=MAX_LEN).contains(&name.len()) && !name.chars().any(char::is_control)
}

/// How a handbook begins; one that has begun stays what it is.
fn begin(entries: &mut Entries, handbook: &str, whole: bool) {
    if entries.get(&[WHOLE.name, handbook]).is_none() {
        entries.set(&[WHOLE.name, handbook], Some(json!(whole)));
    }
}

/// Mark a thing, unless it is marked already: then it stays marked since that time. Returns whether the mark is new.
fn mark(entries: &mut Entries, handbook: &str, thing: &str, stamp: &str) -> bool {
    let path = [MARKS.name, handbook, thing];
    let new = entries.get(&path).is_none();
    if new {
        entries.set(&path, Some(json!(stamp)));
    }
    new
}

/// Returns how many marks are new.
fn mark_seen(entries: &mut Entries, handbook: &str, things: &BTreeSet<String>, stamp: &str) -> usize {
    if !things.is_empty() {
        begin(entries, handbook, false);
    }
    things.iter().filter(|thing| mark(entries, handbook, thing, stamp)).count()
}

/// What the old list of a handbook must not bring back; `None` once the account has it.
fn not_to_come_back(entries: &Entries, handbook: &str) -> Option<BTreeSet<String>> {
    match entries.get(&[OLD_LISTS.name, handbook]) {
        Some(Value::Array(things)) => Some(things.iter().filter_map(Value::as_str).map(str::to_string).collect()),
        Some(_) => None,
        None => Some(BTreeSet::new()),
    }
}

fn unmark(entries: &mut Entries, handbook: &str, things: &BTreeSet<&String>, stamp: &str) {
    for thing in things {
        entries.set(&[MARKS.name, handbook, thing], None);
        entries.touch(&[MARKS.name, handbook, thing], stamp);
    }
    if let Some(mut unmarked) = not_to_come_back(entries, handbook).filter(|_| !things.is_empty()) {
        unmarked.extend(things.iter().map(|thing| thing.to_string()));
        entries.set(&[OLD_LISTS.name, handbook], Some(json!(unmarked)));
    }
}

/// The list of a handbook from before each account had its own.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct OldList {
    things: BTreeSet<String>,
    whole: bool,
}

/// The account has the list from then on, and takes no other one.
fn take(entries: &mut Entries, handbook: &str, list: &OldList, stamp: &str) {
    let Some(unmarked) = not_to_come_back(entries, handbook) else {
        return;
    };
    if list.whole {
        begin(entries, handbook, true);
    }
    mark_seen(entries, handbook, &(&list.things - &unmarked), stamp);
    entries.set(&[OLD_LISTS.name, handbook], Some(json!(stamp)));
}

/// Apply `ticked`, `seen`, `old` and `whole`. What a change does not mention stays as it was, so two clients that mark different
/// things keep each other's.
pub(super) fn update(locked: &LockedFiles, key: &str, entries: &mut Entries, changes: &Map<String, Value>) -> Result<(), String> {
    #[derive(Deserialize, Default)]
    #[serde(deny_unknown_fields, default)]
    struct Changes {
        ticked: BTreeMap<String, BTreeMap<String, bool>>,
        seen: BTreeMap<String, BTreeSet<String>>,
        old: BTreeMap<String, OldList>,
        whole: BTreeMap<String, bool>,
    }
    let Changes { ticked, seen, old, whole } =
        Changes::deserialize(Value::Object(changes.clone())).map_err(|_| INVALID_CHANGE)?;
    let things = ticked.values().flat_map(BTreeMap::keys).chain(seen.values().chain(old.values().map(|list| &list.things)).flatten());
    let marked = || ticked.keys().chain(seen.keys()).chain(old.keys());
    if !marked().chain(whole.keys()).chain(things).all(|name| valid_name(name)) {
        return Err(INVALID_CHANGE.into());
    }
    let stamp = now();
    for (handbook, things) in ticked.iter().filter(|(_, things)| !things.is_empty()) {
        begin(entries, handbook, true);
        for thing in things.iter().filter(|(_, on)| **on).map(|(thing, _)| thing) {
            mark(entries, handbook, thing, &stamp);
        }
        unmark(entries, handbook, &things.iter().filter(|(_, on)| !**on).map(|(thing, _)| thing).collect(), &stamp);
    }
    for (handbook, things) in &seen {
        mark_seen(entries, handbook, things, &stamp);
    }
    for (handbook, list) in &old {
        take(entries, handbook, list, &stamp);
    }
    for (handbook, all) in &whole {
        entries.set(&[WHOLE.name, handbook], Some(json!(all)));
    }
    let too_many = |handbook: &String| {
        let unmarked = not_to_come_back(entries, handbook).map_or(0, |things| things.len());
        entries.count(&[MARKS.name, handbook]).max(unmarked) > MAX_THINGS
    };
    let handbooks = entries.count(&[WHOLE.name]).max(entries.count(&[OLD_LISTS.name]));
    if handbooks > MAX_HANDBOOKS || marked().any(too_many) {
        return Err("收集标记太多了。".into());
    }
    FILES.save(locked, key, &entries.file(&FORM, &stamp))
}

/// The furniture and the outfits that a tab of the backpack shows, by the handbook that has them.
static LIVING: LazyLock<BTreeMap<&'static str, BTreeSet<u64>>> = LazyLock::new(|| {
    serde_json::from_str(include_str!("../../../../src/data/handbook/livingTabs.json"))
        .expect("invalid list of furniture and outfits")
});
/// The neighbors' version of an outfit is another thing, with a number so much above that of the player's own
/// (`catalog/neighborVersion.ts` of the client). No handbook has it.
const FOR_NEIGHBORS: u64 = 1_100_000;

/// The handbook in which a thing is marked when it is seen in the backpack. The crops and the flowers have one, too: whether
/// having one says that it is collected nobody has decided yet.
fn handbook_of(id: &str) -> Option<&'static str> {
    if MATERIALS.get(id).and_then(Material::tab) == Some("creatures") {
        return Some("creature");
    }
    let id = id.parse().ok().filter(|id| *id < FOR_NEIGHBORS)?;
    LIVING.iter().find(|(_, ids)| ids.contains(&id)).map(|(handbook, _)| *handbook)
}

/// Mark what a scan saw in the backpack, by id: it is collected, also when nobody could read how many there are. One that the player
/// has unmarked since it began stays so. Returns how many marks are new: none of a scan that was marked already.
pub(super) fn see(root: &Path, scan: &Found, things: BTreeSet<String>) -> Result<usize, NotKept> {
    let mut seen: BTreeMap<&str, BTreeSet<String>> = BTreeMap::new();
    for thing in things {
        if let Some(handbook) = handbook_of(&thing) {
            seen.entry(handbook).or_default().insert(thing);
        }
    }
    if seen.is_empty() {
        return Ok(0);
    }
    let new = scan.open(root, &FILES, &FORM)?.put(|locked, key, entries, at| {
        for (handbook, things) in &mut seen {
            let unmarked = entries.touched.get(MARKS.name).and_then(|marks| marks.get(handbook));
            things.retain(|thing| unmarked.is_none_or(|unmarked| unmarked.get(thing).is_none()));
        }
        let new = seen.iter().map(|(handbook, things)| mark_seen(entries, handbook, things, at)).sum();
        FILES.save(locked, key, &entries.file(&FORM, at)).map(|()| new)
    })?;
    Ok(new.unwrap_or(0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::account_records::AccountRecord;
    use crate::make_temp_root;

    const ACCOUNT: &str = "CN:100000001";
    const OTHER: &str = "CN:100000002";
    const LONG_AGO: &str = "2026-01-01T00:00:00Z";

    /// What is told of the marks, without whose they are.
    fn marks(mut told: Value) -> Value {
        told.as_object_mut().unwrap().retain(|name, _| name != "account_key" && name != "accounts");
        told
    }

    fn change(root: &Path, key: &str, changes: Value) -> Result<Value, String> {
        AccountRecord::marks.update(root, key, changes.as_object().unwrap()).map(marks)
    }

    fn told(root: &Path, key: &str) -> Value {
        AccountRecord::marks.read(root, Some(key)).map(marks).unwrap()
    }

    /// The names of what is marked in a handbook.
    fn marked(told: &Value, handbook: &str) -> Vec<String> {
        told["marks"][handbook].as_object().into_iter().flat_map(Map::keys).cloned().collect()
    }

    /// As if everything had been marked long ago.
    fn date(root: &Path, key: &str) {
        let path = FILES.path(root, key);
        let mut file: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        for things in file["marks"].as_object_mut().unwrap().values_mut() {
            things.as_object_mut().unwrap().values_mut().for_each(|since| *since = json!(LONG_AGO));
        }
        std::fs::write(path, file.to_string()).unwrap();
    }

    fn scan(account: &str) -> Found {
        Found::now(account, true, Map::new())
    }

    fn ids(things: &[u64]) -> BTreeSet<String> {
        things.iter().map(u64::to_string).collect()
    }

    #[test]
    fn a_mark_says_since_when_it_is_there_and_marking_it_again_changes_nothing() {
        let root = make_temp_root("marks-since");
        change(&root, ACCOUNT, json!({ "ticked": { "creature": { "41002": true, "41006": true } } })).unwrap();
        date(&root, ACCOUNT);
        let seen = json!({ "ticked": { "creature": { "41002": true, "41009": true } }, "seen": { "creature": ["41006", "41010"] } });
        let now = change(&root, ACCOUNT, seen).unwrap();
        assert_eq!(marked(&now, "creature"), ["41002", "41006", "41009", "41010"]);
        let since = |thing: &str| now["marks"]["creature"][thing].as_str().unwrap().to_string();
        assert_eq!([since("41002"), since("41006")], [LONG_AGO; 2]);
        assert!(since("41009").as_str() > LONG_AGO && since("41010").as_str() > LONG_AGO);
        // Unmarked and marked again, it is there since then.
        change(&root, ACCOUNT, json!({ "ticked": { "creature": { "41002": false } } })).unwrap();
        let again = change(&root, ACCOUNT, json!({ "ticked": { "creature": { "41002": true } } })).unwrap();
        assert!(again["marks"]["creature"]["41002"].as_str() > Some(LONG_AGO));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_thing_without_a_mark_is_not_collected_only_where_the_player_or_the_game_said_so() {
        let root = make_temp_root("marks-whole");
        let whole = |changes: Value| change(&root, ACCOUNT, changes).unwrap()["whole"].clone();
        // Begun by the player, and by a task that happened to see one thing. The other one that comes later changes neither.
        assert_eq!(whole(json!({ "ticked": { "creature": { "41002": true } } })), json!({ "creature": true }));
        assert_eq!(whole(json!({ "seen": { "creature": ["41006"], "crop": ["30220"], "flower": [] } })), json!({ "creature": true, "crop": false }));
        assert_eq!(whole(json!({ "ticked": { "crop": { "30214": true }, "flower": {} } })), json!({ "creature": true, "crop": false }));
        // The game showed all of the crops, and that there is no flower.
        let all = json!({ "seen": { "crop": ["30215"] }, "whole": { "crop": true, "flower": true } });
        assert_eq!(whole(all), json!({ "creature": true, "crop": true, "flower": true }));
        // It says that there is one more, and nobody could read which. The other pages of the creatures stay as they are.
        let more = json!({ "whole": { "crop": false, "creature/fish": false } });
        assert_eq!(whole(more), json!({ "creature": true, "creature/fish": false, "crop": false, "flower": true }));
        // Everything unmarked by hand is a list as well: of nothing.
        let nothing = change(&root, OTHER, json!({ "ticked": { "flower": { "daisy:white": false } } })).unwrap();
        assert_eq!(nothing, json!({ "marks": {}, "whole": { "flower": true }, "old_lists": { "flower": ["daisy:white"] } }));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn an_account_takes_the_old_list_of_a_handbook_once_from_whichever_browser() {
        let root = make_temp_root("marks-old");
        let list = |things: Value, whole: bool| json!({ "things": things, "whole": whole });
        // Nothing was ever marked in it, or all was unmarked: the player kept this list himself, and it is whole.
        let desktop = json!({ "old": { "creature": list(json!(["41002", "41006"]), true), "crop": list(json!([]), true), "islet": list(json!(["heartsea"]), false) } });
        let now = change(&root, ACCOUNT, desktop.clone()).unwrap();
        assert_eq!((marked(&now, "creature"), marked(&now, "islet")), (vec!["41002".to_string(), "41006".into()], vec!["heartsea".into()]));
        assert_eq!(now["whole"], json!({ "creature": true, "crop": true, "islet": false }));
        // What the player unmarks since then stays unmarked, though the same browser asks again, or another one with a list of its own.
        change(&root, ACCOUNT, json!({ "ticked": { "creature": { "41002": false }, "islet": { "heartsea": false } }, "whole": { "crop": false } })).unwrap();
        for browser in [desktop, json!({ "old": { "creature": list(json!(["41002", "41010"]), true), "islet": list(json!(["heartsea"]), false) } })] {
            let again = change(&root, ACCOUNT, browser).unwrap();
            assert_eq!((marked(&again, "creature"), marked(&again, "islet")), (vec!["41006".to_string()], vec![]));
            assert_eq!(again["whole"], json!({ "creature": true, "crop": false, "islet": false }));
        }
        // Of a handbook that the first browser had no list of, the account takes the one there is, and so does another account.
        let furniture = json!({ "old": { "furniture": list(json!(["1101"]), false) } });
        assert_eq!(marked(&change(&root, ACCOUNT, furniture.clone()).unwrap(), "furniture"), ["1101"]);
        assert_eq!(marked(&change(&root, OTHER, furniture).unwrap(), "furniture"), ["1101"]);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn an_old_list_that_comes_late_changes_nothing_of_what_the_account_has_by_then() {
        let root = make_temp_root("marks-old-late");
        change(&root, ACCOUNT, json!({ "seen": { "creature": ["41006", "41009"], "crop": ["30214"] }, "whole": { "creature/fish": true, "crop": true } })).unwrap();
        change(&root, ACCOUNT, json!({ "ticked": { "creature": { "41009": false }, "flower": { "daisy:white": false } } })).unwrap();
        date(&root, ACCOUNT);
        let old = json!({ "old": {
            "creature": { "things": ["41002", "41006", "41009"], "whole": true },
            "crop": { "things": ["30215"], "whole": false },
            "flower": { "things": ["daisy:white", "daisy:yellow"], "whole": false },
        } });
        let now = change(&root, ACCOUNT, old).unwrap();
        assert_eq!(["creature", "crop", "flower"].map(|handbook| marked(&now, handbook).join(" ")), ["41002 41006", "30214 30215", "daisy:yellow"]);
        assert_eq!(now["marks"]["creature"]["41006"], LONG_AGO);
        assert_eq!(now["whole"], json!({ "creature": false, "creature/fish": true, "crop": true, "flower": true }));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn an_old_list_that_could_not_be_saved_is_still_to_be_taken() {
        let root = make_temp_root("marks-old-unsaved");
        let old = json!({ "old": { "furniture": { "things": ["1101"], "whole": false } } });
        // Something stands where the file is to be.
        std::fs::create_dir_all(FILES.path(&root, ACCOUNT).join("x")).unwrap();
        assert!(change(&root, ACCOUNT, old.clone()).is_err());
        std::fs::remove_dir_all(FILES.path(&root, ACCOUNT)).unwrap();
        assert_eq!(told(&root, ACCOUNT)["old_lists"], json!({}));
        assert_eq!(marked(&change(&root, ACCOUNT, old).unwrap(), "furniture"), ["1101"]);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn what_a_scan_saw_in_the_backpack_is_marked_for_its_account_in_the_handbook_that_has_it() {
        let root = make_temp_root("marks-scan");
        change(&root, ACCOUNT, json!({ "ticked": { "creature": { "41002": true } } })).unwrap();
        change(&root, OTHER, json!({ "ticked": { "furniture": { "1101": true } } })).unwrap();
        date(&root, ACCOUNT);
        // 草鱼, 三色锦鲤 and 萤火虫; 布艺小方凳; 露草斗笠 and its version for neighbors; 番茄; 碎木; something no list has.
        let things = ids(&[41002, 41001, 44062, 1128, 60313, 1_160_313, 30220, 30104, 999_999]);
        let first = scan(ACCOUNT);
        assert_eq!(see(&root, &first, things.clone()), Ok(4));
        let now = told(&root, ACCOUNT);
        assert_eq!(now["whole"], json!({ "clothing": false, "creature": true, "furniture": false }));
        assert_eq!(["creature", "furniture", "clothing"].map(|handbook| marked(&now, handbook).join(" ")), ["41001 41002 44062", "1128", "60313"]);
        assert_eq!((&now["marks"]["creature"]["41002"], now["marks"].get("crop")), (&json!(LONG_AGO), None));
        assert_eq!(marked(&told(&root, OTHER), "furniture"), ["1101"]);
        // Handed over again, because the host went down before it had written the receipt.
        change(&root, ACCOUNT, json!({ "ticked": { "furniture": { "1128": false } } })).unwrap();
        assert_eq!(see(&root, &first, things.clone()), Ok(0));
        assert!(marked(&told(&root, ACCOUNT), "furniture").is_empty());
        // One from before the host started that is older than what the player did says nothing against it.
        let left_over = Found { left_at: Some(LONG_AGO.into()), ..scan(ACCOUNT) };
        assert_eq!(see(&root, &left_over, things.clone()), Err(NotKept::Outdated));
        // The next scan sees it once more.
        assert_eq!(see(&root, &scan(ACCOUNT), things), Ok(1));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_scan_that_saw_nothing_of_a_handbook_leaves_no_trace() {
        let root = make_temp_root("marks-nothing");
        assert_eq!(see(&root, &scan(ACCOUNT), ids(&[30104, 1_160_313])), Ok(0));
        assert!(!FILES.dir(&root).exists());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn what_is_marked_in_a_handbook_is_what_it_has() {
        let ids = |file: &str, list: &str| -> BTreeSet<String> {
            let items = serde_json::from_str::<Value>(file).unwrap()[list].take();
            items.as_array().unwrap().iter().map(|item| item["id"].to_string().replace('"', "")).collect()
        };
        let seen = || MATERIALS.keys().cloned().chain(LIVING.values().flatten().map(u64::to_string));
        let marked = |handbook: &str| -> BTreeSet<String> { seen().filter(|id| handbook_of(id) == Some(handbook)).collect() };
        assert_eq!(marked("creature"), ids(include_str!("../../../../src/data/handbook/creatures.json"), "creatures"));
        // No tab shows a hairstyle, or the look of a tool.
        for (handbook, file, some) in [
            ("furniture", include_str!("../../../../src/data/handbook/furniture.json"), 1000),
            ("clothing", include_str!("../../../../src/data/handbook/clothing.json"), 600),
        ] {
            let marked = marked(handbook);
            assert!(marked.len() > some && marked.is_subset(&ids(file, "items")), "{handbook}: {}", marked.len());
        }
    }

    #[test]
    fn bad_changes_are_refused_and_nothing_is_written() {
        let root = make_temp_root("marks-bad");
        change(&root, ACCOUNT, json!({ "ticked": { "creature": { "41002": true } } })).unwrap();
        let before = std::fs::read(FILES.path(&root, ACCOUNT)).unwrap();
        for bad in [
            json!({ "ticked": { "creature": { "41002": null } } }),
            json!({ "ticked": { "creature": ["41002"] } }),
            json!({ "ticked": { "": { "41002": true } } }),
            json!({ "ticked": { "creature": { "": true } } }),
            // A task that saw some things knows nothing of the others.
            json!({ "seen": { "creature": { "41002": false } } }),
            json!({ "seen": { "creature": ["\n"] } }),
            json!({ "whole": ["creature"] }),
            json!({ "whole": { "creature": null } }),
            json!({ "whole": { "": true } }),
            json!({ "marks": { "creature": { "41002": LONG_AGO } } }),
            json!({ "old": { "creature": ["41006"] } }),
            json!({ "old": { "creature": { "things": ["41006"] } } }),
            json!({ "old": { "creature": { "things": ["\n"], "whole": false } } }),
        ] {
            assert!(change(&root, ACCOUNT, bad.clone()).is_err(), "{bad}");
        }
        assert_eq!(std::fs::read(FILES.path(&root, ACCOUNT)).unwrap(), before);
        std::fs::remove_dir_all(root).unwrap();
    }
}

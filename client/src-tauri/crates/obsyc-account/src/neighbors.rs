//! What one account knows about its neighbors: which of their gift preferences it has found out, who
//! moved in, and who was given something on which day.
//!
//! Stored in `config/neighbors` (`account_files`). The desktop and web clients edit it, by hand and
//! with what a scan of the game read.
//!
//! A thing is known by its id in the game (`"30109"`), as in the other records: the game may give it
//! another name, and two things can have the same. A tag has no id and is known by its name, `"#绿色"`.
//!
//! A change has any of these: `found`, the preferences found out; `settled`, whether somebody moved
//! in; `sent`, the last gift, or null to undo it. `sent` has the game's `day` and the `gift`. It may
//! have `learned`, the preference this gift found out, `bought`, when it counts among what can be
//! bought on that day, and `uses`, item id to how many were used up. Those come off the same
//! account's `backpack`, and `taken` keeps the receipt. Undoing it takes the preference back, unless
//! it was known before or somebody looked it up since, and hands that in: the things go back into the
//! backpack they came out of, whoever has the record by now, and what was counted again since stays as
//! it is. All files are saved, or none.
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::LazyLock;

use serde::Deserialize;
use serde_json::{json, Map, Value};

pub(super) use super::account_files::NEIGHBORS as FILES;
use super::account_files::{now, shown_beside, LockedFiles};
use super::backpack::{Exchange, Receipt};
use super::entries::{as_it_stands, Entries, Form, Part};
use super::materials::valid_material_id;
use super::reading::{Found, Kept, NotKept};

pub(super) const FORM: Form =
    Form { version: 1, parts: &[FOUND, SETTLED, SENT], whole: false, from_earlier: from_names, told: as_it_stands };
/// `{"<neighbor>": {"love" | "like" | "dislike": {"<thing or tag>": whether it was found out}}}`
const FOUND: Part = Part {
    name: "found",
    depth: 3,
    read: |names, known| {
        let valid = valid_id(names[0]) && KINDS.contains(&names[1]) && valid_gift(names[2]) && known.is_boolean();
        valid.then(|| known.clone())
    },
};
/// `{"<neighbor>": whether they moved in}`
const SETTLED: Part = Part {
    name: "settled",
    depth: 1,
    read: |names, settled| (valid_id(names[0]) && settled.is_boolean()).then(|| settled.clone()),
};
/// `{"<neighbor>": their last gift}`
const SENT: Part = Part {
    name: "sent",
    depth: 1,
    read: |names, sent| {
        let taken = |field: &str, receipt: &Value| field == "taken" && Receipt::kept(receipt).is_some();
        (valid_id(names[0]) && valid_sent(sent, taken)).then(|| sent.clone())
    },
};
const KINDS: [&str; 3] = ["love", "like", "dislike"];
const INVALID_CHANGE: &str = "友邻记录的内容无效。";
const MAX_NEIGHBORS: usize = 128;
const MAX_GIFTS: usize = 64;
const MAX_LEN: usize = 40;

fn valid_id(id: &str) -> bool {
    (1..=MAX_LEN).contains(&id.len())
        && id
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

/// What a neighbor likes or dislikes: the id of a thing, or a tag as the game writes it.
fn valid_gift(key: &str) -> bool {
    match key.strip_prefix('#') {
        Some(tag) => (1..=MAX_LEN).contains(&tag.chars().count()) && !tag.chars().any(char::is_control),
        None => valid_material_id(key),
    }
}

/// The last gift: `"day"`, that of the game (`"2026-12-23"`), and `"gift"`, the id of the thing, or null when
/// that is not known. What noting it changed is kept with it, to be undone later and on any device:
/// `"learned"`, the preference it showed (`{"kind", "key"}`), as long as nothing but this gift says that it is
/// found out, and `"taken"`, the receipt of the backpack. `"bought": true` says that it was one of the day's purchases.
///
/// To note one, `"uses"` says instead what it takes, `{"<item id>": n}`. `valid_items` accepts the one
/// or the other.
fn valid_sent(value: &Value, valid_items: fn(&str, &Value) -> bool) -> bool {
    let day = value["day"].as_str().unwrap_or_default();
    let digits = |part: &str| part.bytes().all(|b| b.is_ascii_digit());
    let dated = day.len() == 10 && {
        let parts: Vec<_> = day.split('-').collect();
        parts.len() == 3 && parts[0].len() == 4 && parts[1].len() == 2 && parts.into_iter().all(digits)
    };
    dated
        && value.get("gift").is_some()
        && value.as_object().is_some_and(|sent| {
            sent.iter().all(|(field, value)| match field.as_str() {
                "day" => true,
                "gift" => value.is_null() || value.as_str().is_some_and(valid_material_id),
                "learned" => {
                    KINDS.iter().any(|kind| value["kind"] == *kind)
                        && value["key"].as_str().is_some_and(valid_gift)
                        && value.as_object().is_some_and(|learned| learned.len() == 2)
                }
                "bought" => value == &json!(true),
                field => valid_items(field, value),
            })
        })
}

fn valid_uses(value: &Value) -> bool {
    value.as_object().is_some_and(|items| {
        items.len() <= MAX_GIFTS
            && items
                .iter()
                .all(|(id, count)| valid_material_id(id) && count.as_u64().is_some_and(|n| n > 0))
    })
}

/// Whether the preference that a gift showed is found out already.
fn knows(entries: &Entries, id: &str, sent: &Value) -> bool {
    let learned = sent["learned"]["kind"].as_str().zip(sent["learned"]["key"].as_str());
    learned.is_some_and(|(kind, gift)| entries.get(&[FOUND.name, id, kind, gift]) == Some(&json!(true)))
}

/// Say whether the preference that a gift showed is found out.
fn set_learned(entries: &mut Entries, id: &str, sent: &Value, found: bool) {
    let learned = &sent["learned"];
    if let Some((kind, gift)) = learned["kind"].as_str().zip(learned["key"].as_str()) {
        entries.set(&[FOUND.name, id, kind, gift], Some(json!(found)));
    }
}

/// Somebody looked these up or ticked them. That does not depend on a gift which showed one of them before, so undoing the gift
/// leaves it as it is.
fn looked_up(entries: &mut Entries, found: &Map<String, Value>) {
    for (id, kinds) in found {
        let Some(mut sent) = entries.get(&[SENT.name, id]).and_then(Value::as_object).cloned() else { continue };
        let learned = sent.get("learned").and_then(|it| it["kind"].as_str().zip(it["key"].as_str()));
        if learned.is_some_and(|(kind, gift)| kinds[kind].get(gift).is_some()) {
            sent.remove("learned");
            entries.set(&[SENT.name, id], Some(Value::Object(sent)));
        }
    }
}

/// Note a gift, or undo the last one with null.
fn set_sent(entries: &mut Entries, backpack: &mut Exchange, id: &str, value: &Value) -> Result<(), String> {
    // The same one noted twice, as by a second click or on another device, is one gift. Undone and noted again it would take two: nothing
    // goes back once the backpack was counted in between.
    let same = |last: &Value| ["day", "gift", "bought"].iter().all(|field| last[*field] == value[*field]);
    if entries.get(&[SENT.name, id]).is_some_and(same) {
        return Ok(());
    }
    // Of two on one day the later one stands alone.
    let undone = |last: &&Value| value.is_null() || last["day"] == value["day"];
    let last = entries.get(&[SENT.name, id]).filter(undone).cloned();
    entries.set(&[SENT.name, id], None);
    if let Some(last) = last {
        set_learned(entries, id, &last, false);
        if let Some(receipt) = Receipt::kept(&last["taken"]) {
            backpack.put_back(id, &receipt)?;
        }
    }
    let Some(mut sent) = value.as_object().cloned() else {
        return Ok(());
    };
    if knows(entries, id, value) {
        sent.remove("learned"); // not from this gift, so it stays known when that is undone
    }
    set_learned(entries, id, value, true);
    if let Some(Value::Object(uses)) = sent.remove("uses") {
        if let Some(receipt) = backpack.take(id, &uses)? {
            sent.insert("taken".to_string(), receipt.into_kept());
        }
    }
    entries.set(&[SENT.name, id], Some(Value::Object(sent)));
    Ok(())
}

/// Name -> id of the things on the lists of the handbook.
static THINGS: LazyLock<BTreeMap<String, String>> = LazyLock::new(|| {
    #[derive(Deserialize)]
    struct Listed {
        gifts: BTreeMap<String, Vec<Gift>>,
    }
    #[derive(Deserialize)]
    #[serde(rename_all = "camelCase")]
    struct Gift {
        name: String,
        item_id: Option<u64>,
    }
    let neighbors: Vec<Listed> = serde_json::from_str(include_str!("../../../../src/data/handbook/neighbors.json"))
        .expect("invalid list of neighbors");
    let gifts = neighbors.into_iter().flat_map(|listed| listed.gifts.into_values().flatten());
    gifts.filter_map(|gift| Some((gift.name, gift.item_id?.to_string()))).collect()
});

/// A file as development versions wrote it before the record was first released, with names for things and tags
/// alike. What was given is told on that day only, so nobody misses a name that is not on the lists.
fn from_names(mut file: Value) -> Value {
    let key = |name: &str| match THINGS.get(name) {
        Some(id) => id.clone(),
        None if valid_gift(name) => name.to_string(),
        None => format!("#{name}"),
    };
    fn all(group: Option<&mut Value>) -> impl Iterator<Item = &mut Value> {
        group.and_then(Value::as_object_mut).into_iter().flat_map(Map::values_mut)
    }
    for gifts in all(file.get_mut("found")).flat_map(|kinds| all(Some(kinds))).filter_map(Value::as_object_mut) {
        *gifts = std::mem::take(gifts).into_iter().map(|(name, known)| (key(&name), known)).collect();
    }
    for sent in all(file.get_mut("sent")) {
        if let Some(name) = sent["learned"]["name"].as_str().map(key) {
            sent["learned"] = json!({ "kind": sent["learned"]["kind"], "key": name });
        }
        if let Some(name) = sent["gift"].as_str().filter(|gift| !valid_material_id(gift)) {
            sent["gift"] = json!(THINGS.get(name));
        }
    }
    file
}

/// Apply `{"found": {neighbor id: {kind: {thing or tag: true | false | null}}}, "settled": {neighbor id: true |
/// false | null}, "sent": {neighbor id: gift (`valid_sent`) | null}}`: everything is set or forgotten on
/// its own, so what a change does not mention stays as it was.
pub(super) fn update(locked: &LockedFiles, key: &str, entries: &mut Entries, changes: &Map<String, Value>) -> Result<(), String> {
    #[derive(Deserialize, Default)]
    #[serde(deny_unknown_fields, default)]
    struct Changes {
        found: Map<String, Value>,
        settled: Map<String, Value>,
        sent: Map<String, Value>,
    }
    let Changes { found, settled, sent } =
        Changes::deserialize(Value::Object(changes.clone())).map_err(|_| INVALID_CHANGE)?;
    let uses = |field: &str, items: &Value| field == "uses" && valid_uses(items);
    if !sent.iter().all(|(id, gift)| valid_id(id) && (gift.is_null() || valid_sent(gift, uses))) {
        return Err(INVALID_CHANGE.into());
    }
    let at = now();
    entries.by_hand(&at, &[FOUND.name, SETTLED.name]);
    let whose = shown_beside(locked.root, key);
    let mut backpack = Exchange::with(locked.root, &whose);
    for (id, gift) in &sent {
        set_sent(entries, &mut backpack, id, gift)?;
    }
    note(entries, &found, &settled, sent.keys())?;
    backpack.finish(|| FILES.save(locked, key, &entries.file(&FORM, &at)))
}

/// Note what was found out and who moved in. `others`: whose entries changed as well, so that they are counted.
fn note<'a>(
    entries: &mut Entries,
    found: &'a Map<String, Value>,
    settled: &Map<String, Value>,
    others: impl Iterator<Item = &'a String>,
) -> Result<(), String> {
    entries.change(&SETTLED, settled).ok_or(INVALID_CHANGE)?;
    entries.change(&FOUND, found).ok_or(INVALID_CHANGE)?;
    looked_up(entries, found);
    if FORM.parts.iter().any(|part| entries.count(&[part.name]) > MAX_NEIGHBORS) {
        return Err(format!("最多记 {MAX_NEIGHBORS} 位友邻。"));
    }
    let mut kinds = found.keys().chain(others).flat_map(|id| KINDS.map(|kind| (id, kind)));
    if kinds.any(|(id, kind)| entries.count(&[FOUND.name, id, kind]) > MAX_GIFTS) {
        return Err(format!("一位友邻最多记 {MAX_GIFTS} 条喜好。"));
    }
    Ok(())
}

/// What 「扫描喜好」 found, in the form of a change: what could not be told is left out.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Scanned {
    results: Map<String, Value>,
    settled: Map<String, Value>,
}

/// Take in what a scan found.
///
/// The game never hides a preference again. So when it did not show whose it is, and has one locked that the
/// record says was found out before the scan began, somebody else is signed in. When it did, the record is wrong.
pub(super) fn keep_scan(root: &Path, mut scan: Found) -> Result<Kept, NotKept> {
    let Scanned { results, settled } = scan.read()?;
    if results.is_empty() {
        return Err(NotKept::Nothing);
    }
    let mut record = scan.open(root, &FILES, &FORM)?;
    record.put(|locked, key, entries, at| {
        let (results, settled) = (entries.untouched(&FOUND, results), entries.untouched(&SETTLED, settled));
        if !scan.certain && hides_again(&results, entries) {
            return Err(NotKept::Mismatch);
        }
        note(entries, &results, &settled, [].iter())?;
        Ok(FILES.save(locked, key, &entries.file(&FORM, at))?)
    })?;
    record.kept()
}

/// Whether one that `known` has as found out is not, according to `results`.
fn hides_again(results: &Map<String, Value>, known: &Entries) -> bool {
    let kinds = results.iter().flat_map(|(id, kinds)| kinds.as_object().into_iter().flatten().map(move |(kind, gifts)| (id, kind, gifts)));
    let mut gifts = kinds.flat_map(|(id, kind, gifts)| gifts.as_object().into_iter().flatten().map(move |(gift, found)| ([id, kind, gift], found)));
    gifts.any(|([id, kind, gift], found)| found == false && known.get(&[FOUND.name, id, kind, gift]) == Some(&json!(true)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::account_files::{BACKPACK, COOKING};
    use crate::account_records::AccountRecord;
    use crate::backpack::{put_section, section};
    use crate::make_temp_root;

    const ACCOUNT: &str = "CN:100000001";
    const OTHER: &str = "CN:100000002";
    const INGREDIENTS: &str = "ingredients";

    /// Without the accounts there are to choose from.
    fn known(mut told: Value) -> Value {
        told.as_object_mut().unwrap().remove("accounts");
        told
    }

    fn change(root: &Path, key: &str, changes: Value) -> Result<Value, String> {
        AccountRecord::neighbors.update(root, key, changes.as_object().unwrap()).map(known)
    }

    fn update(root: &Path, key: &str, changes: Value) -> Result<Value, String> {
        change(root, key, json!({ "found": changes }))
    }

    fn scanned(root: &Path, key: &str, certain: bool, results: Value) -> Result<Kept, NotKept> {
        let fields = json!({ "results": results, "settled": { "heyu": true } }).as_object().unwrap().clone();
        keep_scan(root, Found::now(key, certain, fields))
    }

    #[test]
    fn a_scan_adds_to_the_account_it_read_unless_somebody_else_is_signed_in() {
        let root = make_temp_root("neighbors-scan");
        update(&root, ACCOUNT, json!({ "heyu": { "love": { "2010075": true, "2417": false } } })).unwrap();
        // The game never hides again what it has shown. Without a UID nobody can say whose this is.
        let hidden = json!({ "heyu": { "love": { "2010075": false, "2289": true } } });
        assert_eq!(scanned(&root, ACCOUNT, false, hidden.clone()), Err(NotKept::Mismatch));
        assert_eq!(read(&root)["found"], json!({ "heyu": { "love": { "2010075": true, "2417": false } } }));
        let more = json!({ "heyu": { "love": { "2417": true } }, "tika": { "like": { "#白色": false } } });
        assert_eq!(scanned(&root, ACCOUNT, false, more), Ok(Kept::whole(ACCOUNT, true)));
        // With one it is the record that is wrong.
        assert_eq!(scanned(&root, ACCOUNT, true, hidden.clone()), Ok(Kept::whole(ACCOUNT, true)));
        let seen = read(&root);
        assert_eq!(seen["found"], json!({
            "heyu": { "love": { "2010075": false, "2417": true, "2289": true } }, "tika": { "like": { "#白色": false } },
        }));
        assert_eq!(seen["settled"], json!({ "heyu": true }));
        assert_eq!(scanned(&root, ACCOUNT, true, json!({})), Err(NotKept::Nothing));
        // The client goes on showing the account that plays.
        let index = root.join("config/accounts/index.json");
        std::fs::create_dir_all(index.parent().unwrap()).unwrap();
        std::fs::write(index, json!({ "active_game_account": ACCOUNT }).to_string()).unwrap();
        assert_eq!(scanned(&root, OTHER, true, hidden), Ok(Kept::whole(OTHER, false)));
        assert_eq!(read(&root)["account_key"], ACCOUNT);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn what_was_changed_by_hand_while_the_scan_was_under_way_stands() {
        let root = make_temp_root("neighbors-scan-meanwhile");
        let scan = |since: &str, certain: bool| {
            let results = json!({ "heyu": { "love": { "2010075": true, "2289": false, "2417": true } } });
            let fields = json!({ "results": results, "settled": { "heyu": true, "tika": true } }).as_object().unwrap().clone();
            keep_scan(&root, Found { since: since.into(), ..Found::now(ACCOUNT, certain, fields) })?;
            let seen = read(&root);
            Ok::<_, NotKept>((seen["found"]["heyu"]["love"].clone(), seen["settled"].clone()))
        };
        // Taken back, found out by a gift, and moved away.
        let gift = json!({ "tika": { "day": "2026-12-23", "gift": null, "learned": { "kind": "like", "key": "#白色" } } });
        change(&root, ACCOUNT, json!({ "found": { "heyu": { "love": { "2010075": false, "2289": true } } }, "settled": { "heyu": false }, "sent": gift })).unwrap();
        for certain in [false, true] {
            let left = (json!({ "2010075": false, "2289": true, "2417": true }), json!({ "heyu": false, "tika": true }));
            assert_eq!(scan(STAMP, certain), Ok(left));
        }
        assert_eq!(scan("9999-12-31T00:00:00Z", false), Err(NotKept::Mismatch));
        assert_eq!(scan("9999-12-31T00:00:00Z", true), Ok((json!({ "2010075": true, "2289": false, "2417": true }), json!({ "heyu": true, "tika": true }))));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn what_a_page_notes_while_a_scan_waits_to_be_saved_counts() {
        let root = make_temp_root("neighbors-scan-waits");
        // The page has the lock already when the scan comes, and has not saved yet.
        let locked = FILES.lock(&root).unwrap();
        std::thread::scope(|threads| {
            let kept = threads.spawn(|| scanned(&root, ACCOUNT, false, json!({ "heyu": { "love": { "2010075": false } } })));
            std::thread::sleep(std::time::Duration::from_millis(100));
            let known = json!({ "heyu": { "love": { "2010075": true } } });
            FILES.save(&locked, ACCOUNT, &json!({ "schema_version": 1, "found": known })).unwrap();
            drop(locked);
            assert_eq!(kept.join().unwrap(), Err(NotKept::Mismatch));
            assert_eq!(read(&root)["found"], known);
        });
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn the_first_scan_makes_its_account_the_one_that_is_shown() {
        let root = make_temp_root("neighbors-scan-first");
        update(&root, "default", json!({ "tika": { "like": { "#白色": true } } })).unwrap();
        let found = json!({ "heyu": { "love": { "2010075": true } } });
        let saved = || Ok(Kept::whole(ACCOUNT, true));
        // Nothing had told the client of this account before.
        assert_eq!(scanned(&root, ACCOUNT, true, found.clone()), saved());
        let both = json!({ "heyu": { "love": { "2010075": true } }, "tika": { "like": { "#白色": true } } });
        assert_eq!((&read(&root)["account_key"], &read(&root)["found"]), (&json!(ACCOUNT), &both));
        // The game did not show the account, and the client knows it by now.
        assert_eq!(scanned(&root, "default", false, found.clone()), saved());
        // A record that cannot be read is neither compared with nor written over.
        std::fs::write(FILES.path(&root, ACCOUNT), "{}").unwrap();
        assert!([true, false].into_iter().all(|certain| scanned(&root, ACCOUNT, certain, found.clone()).is_err()));
        assert_eq!(std::fs::read_to_string(FILES.path(&root, ACCOUNT)).unwrap(), "{}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_scan_that_is_refused_takes_over_nothing() {
        let root = make_temp_root("neighbors-scan-refused");
        update(&root, "default", json!({ "heyu": { "love": { "2010075": true } } })).unwrap();
        let before = std::fs::read(FILES.path(&root, "default")).unwrap();
        let scan = |certain: bool, broke_off: bool, results: Value| {
            let fields = json!({ "results": results, "settled": {} }).as_object().unwrap().clone();
            keep_scan(&root, Found { broke_off, ..Found::now(ACCOUNT, certain, fields) })
        };
        let hidden = json!({ "heyu": { "love": { "2010075": false } } });
        assert_eq!(scan(false, true, hidden.clone()), Err(NotKept::Unsure));
        assert_eq!(scan(false, false, hidden), Err(NotKept::Mismatch));
        assert_eq!(scan(true, false, json!({ "heyu": { "hate": { "2010075": true } } })), Err(INVALID_CHANGE.into()));
        // What does not read in a report is not told: it may be anything, a UID as well.
        assert_eq!(scan(true, false, json!(ACCOUNT)), Err("扫描报告格式无效。".into()));
        assert_eq!(std::fs::read(FILES.path(&root, "default")).unwrap(), before);
        assert!(!FILES.path(&root, ACCOUNT).exists());
        assert_eq!(scan(true, false, json!({ "heyu": { "love": { "2289": true } } })), Ok(Kept::whole(ACCOUNT, true)));
        assert_eq!(read(&root)["found"], json!({ "heyu": { "love": { "2010075": true, "2289": true } } }));
        assert!(!FILES.path(&root, "default").exists());
        let _ = std::fs::remove_dir_all(&root);
    }

    fn read(root: &Path) -> Value {
        known(AccountRecord::neighbors.read(root, None).unwrap())
    }

    #[test]
    fn a_change_leaves_alone_what_it_does_not_mention() {
        let root = make_temp_root("neighbors");
        assert_eq!(read(&root), json!({ "account_key": "default", "found": {}, "settled": {}, "sent": {} }));
        let scan = json!({ "heyu": { "love": { "2289": true, "2010075": false }, "dislike": { "#荤菜": true } } });
        update(&root, "default", scan).unwrap();
        update(&root, "default", json!({ "heyu": { "love": { "2010075": true, "2289": null } } })).unwrap();
        let found = json!({ "heyu": { "love": { "2010075": true }, "dislike": { "#荤菜": true } } });
        assert_eq!(read(&root)["found"], found);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_file_with_names_from_before_the_first_release_is_read_and_written_with_ids() {
        let root = make_temp_root("neighbors-names");
        let path = FILES.path(&root, ACCOUNT);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        // 辣椒 is a tag here, and a thing as well. The chair was only good for its colour, and is on no list.
        let file = json!({
            "schema_version": 1, "updated_at": STAMP, "settled": { "yunguo": true },
            "found": {
                "yunguo": { "love": { "竹子": true, "苹果": false }, "like": { "绿色": true } },
                "manna": { "dislike": { "辣椒": true, "浅黄循环回收箱": false } },
            },
            "sent": {
                "yunguo": { "day": "2026-12-23", "gift": "竹子", "bought": true, "learned": { "kind": "love", "name": "竹子" }, "taken": { "planting": { "30109": 1 } } },
                "tika": { "day": "2026-12-23", "gift": "布艺小方凳", "learned": { "kind": "like", "name": "绿色" } },
                "heyu": { "day": "2026-12-23", "gift": null },
            },
        });
        std::fs::write(&path, file.to_string()).unwrap();
        let mut found = json!({
            "yunguo": { "love": { "30109": true, "30161": false }, "like": { "#绿色": true } },
            "manna": { "dislike": { "#辣椒": true, "1637": false } },
        });
        let sent = json!({
            "yunguo": { "day": "2026-12-23", "gift": "30109", "bought": true, "learned": { "kind": "love", "key": "30109" }, "taken": { "planting": { "30109": 1 } } },
            "tika": { "day": "2026-12-23", "gift": null, "learned": { "kind": "like", "key": "#绿色" } },
            "heyu": { "day": "2026-12-23", "gift": null },
        });
        let seen = read(&root);
        assert_eq!((&seen["found"], &seen["sent"], &seen["settled"]), (&found, &sent, &json!({ "yunguo": true })));
        // Undone, what a gift showed is hidden again.
        change(&root, ACCOUNT, json!({ "sent": { "heyu": null, "tika": null } })).unwrap();
        found["tika"] = json!({ "like": { "#绿色": false } });
        let stored: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        assert_eq!((&stored["found"], &stored["sent"]), (&found, &json!({ "yunguo": sent["yunguo"] })));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_neighbor_nothing_is_recorded_of_is_not_in_the_record() {
        let root = make_temp_root("neighbors-nothing");
        // A scan reports every kind, also one it could tell nothing in.
        let scan = json!({
            "heyu": { "love": { "2289": true }, "like": {}, "dislike": {} },
            "tika": { "love": {}, "like": {}, "dislike": {} },
            "harpeno": {},
        });
        let seen = update(&root, ACCOUNT, scan).unwrap();
        assert_eq!(seen["found"], json!({ "heyu": { "love": { "2289": true } } }));
        // The same after the last mark was taken back.
        update(&root, ACCOUNT, json!({ "heyu": { "love": { "2289": null } } })).unwrap();
        assert_eq!(read(&root)["found"], json!({}));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn who_moved_in_and_who_was_given_something_are_kept_apart() {
        let root = make_temp_root("neighbors-sent");
        let change = |changes: Value| change(&root, ACCOUNT, changes);
        let sent = json!({ "day": "2026-12-23", "gift": "30109", "bought": true });
        let found = json!({ "heyu": { "love": { "2289": true } } });
        change(json!({ "found": found, "settled": { "heyu": true, "harpeno": false } })).unwrap();
        change(json!({ "sent": { "heyu": sent, "tika": { "day": "2026-12-23", "gift": null } } })).unwrap();
        let seen = change(json!({ "sent": { "tika": null }, "settled": { "harpeno": null } })).unwrap();
        assert_eq!(seen["settled"], json!({ "heyu": true }));
        assert_eq!(seen["sent"], json!({ "heyu": sent }));
        assert_eq!(seen["found"], found);
        for bad in [
            json!({ "sent": { "heyu": { "day": "today", "gift": null } } }),
            json!({ "sent": { "heyu": { "day": "2026-12-23" } } }),
            json!({ "sent": { "heyu": { "day": "2026-12-23", "gift": "竹子" } } }),
            json!({ "sent": { "heyu": { "day": "2026-12-23", "gift": null, "note": 1 } } }),
            json!({ "sent": { "heyu": { "day": "2026-12-23", "gift": null, "bought": false } } }),
            json!({ "sent": { "heyu": { "day": "2026-12-23", "gift": "30109", "uses": { "../x": 1 } } } }),
            json!({ "sent": { "heyu": { "day": "2026-12-23", "gift": "30109", "uses": { "30109": 0 } } } }),
            json!({ "sent": { "heyu": { "day": "2026-12-23", "gift": "30109", "taken": { "planting": { "30109": 1 } } } } }),
            json!({ "sent": { "heyu": { "day": "2026-12-23", "gift": "30109", "learned": { "kind": "hate", "key": "30109" } } } }),
            json!({ "settled": { "heyu": "yes" } }),
        ] {
            assert!(change(bad.clone()).is_err(), "{bad}");
        }
        assert_eq!(change(json!({})).unwrap(), seen);
        let _ = std::fs::remove_dir_all(&root);
    }

    const STAMP: &str = "2026-01-01T00:00:00Z";

    /// What the account has in one section of its backpack, as a scan leaves it.
    fn pack(root: &Path, key: &str, name: &str, items: Value) {
        let section = json!({ "items": items, "unknown": 0, "source": "scan", "updated_at": STAMP });
        put_section(root, key, name, &section, STAMP);
    }

    fn packed(root: &Path, key: &str, name: &str) -> Value {
        section(root, key, name)
    }

    fn gift(day: &str, more: Value) -> Value {
        let mut gift = json!({ "day": day, "gift": "30109" });
        gift.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        json!({ "sent": { "yunguo": gift } })
    }

    /// Out of whose backpack the last gift was taken, by its receipt.
    fn taken_from(seen: &Value) -> Value {
        seen["sent"]["yunguo"]["taken"]["from"].clone()
    }

    #[test]
    fn a_gift_goes_out_of_the_backpack_and_comes_back_when_it_is_undone() {
        let root = make_temp_root("neighbors-gift");
        let other = OTHER;
        for key in [ACCOUNT, other] {
            pack(&root, key, "planting", json!({ "30109": 2, "30104": 5 }));
            update(&root, key, json!({ "yunguo": { "love": { "30109": false }, "like": { "#绿色": true } } })).unwrap();
        }
        let given = json!({ "learned": { "kind": "love", "key": "30109" }, "uses": { "30109": 1 } });
        let seen = change(&root, ACCOUNT, gift("2026-12-23", given.clone())).unwrap();
        assert_eq!(seen["found"]["yunguo"], json!({ "love": { "30109": true }, "like": { "#绿色": true } }));
        assert_eq!(taken_from(&seen), ACCOUNT);
        assert_eq!(packed(&root, ACCOUNT, "planting")["items"], json!({ "30109": 1, "30104": 5 }));
        // A second click, or one on another device, takes no second one.
        change(&root, ACCOUNT, gift("2026-12-23", given.clone())).unwrap();
        assert_eq!(packed(&root, ACCOUNT, "planting")["items"], json!({ "30109": 1, "30104": 5 }));
        // All it takes to undo it is in the file, and the other account has no part in it.
        change(&root, other, gift("2026-12-23", json!({ "uses": { "30104": 5 } }))).unwrap();
        let undone = change(&root, ACCOUNT, json!({ "sent": { "yunguo": null } })).unwrap();
        assert_eq!((&undone["sent"], &undone["found"]["yunguo"]["love"]), (&json!({}), &json!({ "30109": false })));
        assert_eq!(packed(&root, ACCOUNT, "planting")["items"], json!({ "30109": 2, "30104": 5 }));
        assert_eq!(packed(&root, other, "planting")["items"], json!({ "30109": 2 }));
        // What was given on another day is gone, whatever is noted today.
        change(&root, ACCOUNT, gift("2026-12-23", given.clone())).unwrap();
        change(&root, ACCOUNT, gift("2026-12-24", given)).unwrap();
        assert_eq!(packed(&root, ACCOUNT, "planting")["items"], json!({ "30104": 5 }));
        change(&root, ACCOUNT, json!({ "sent": { "yunguo": null } })).unwrap();
        assert_eq!(packed(&root, ACCOUNT, "planting")["items"], json!({ "30109": 1, "30104": 5 }));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_gift_goes_out_of_the_backpack_that_the_page_shows_beside_the_neighbors() {
        let root = make_temp_root("neighbors-beside");
        let given = gift("2026-12-23", json!({ "uses": { "30109": 1 } }));
        let left = |key: &str| packed(&root, key, "planting")["items"].take();
        // Typed in before any account was known; then a scan of the neighbors has read one.
        pack(&root, "default", "planting", json!({ "30109": 2 }));
        update(&root, ACCOUNT, json!({ "yunguo": {} })).unwrap();
        assert_eq!(read(&root)["account_key"], "default");
        change(&root, "default", given.clone()).unwrap();
        assert_eq!(left("default"), json!({ "30109": 1 }));
        assert_eq!(taken_from(&read(&root)), "default");
        change(&root, "default", json!({ "sent": { "yunguo": null } })).unwrap();
        assert_eq!(left("default"), json!({ "30109": 2 }));
        // Once the account has a backpack of its own, that is the one.
        pack(&root, ACCOUNT, "planting", json!({ "30109": 5 }));
        assert_eq!(read(&root)["account_key"], ACCOUNT);
        change(&root, ACCOUNT, given).unwrap();
        assert_eq!([left(ACCOUNT), left("default")], [json!({ "30109": 4 }), json!({ "30109": 2 })]);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn an_undone_gift_goes_back_into_the_backpack_it_came_out_of() {
        for once_more in [false, true] {
            let root = make_temp_root("neighbors-came-from");
            let given = gift("2026-12-23", json!({ "uses": { "30109": 1 } }));
            let left = || [ACCOUNT, "default"].map(|key| packed(&root, key, "planting")["items"]["30109"].clone());
            // Nobody was known when the gift was noted. Then an account takes over what is known of the neighbors, and has a backpack of its own.
            pack(&root, "default", "planting", json!({ "30109": 3 }));
            change(&root, "default", given).unwrap();
            sign_in(&root, ACCOUNT);
            assert_eq!(read(&root)["account_key"], ACCOUNT);
            pack(&root, ACCOUNT, "planting", json!({ "30109": 5 }));
            assert_eq!(left(), [5, 2]);
            if once_more {
                // Another gift on the same day is one instead of that, and comes out of the account's own.
                change(&root, ACCOUNT, gift("2026-12-23", json!({ "gift": "2010075", "uses": { "30109": 1 } }))).unwrap();
                assert_eq!(left(), [4, 3]);
            }
            undo(&root).unwrap();
            assert_eq!(left(), [5, 3], "{once_more}");
            let _ = std::fs::remove_dir_all(&root);
        }
    }

    #[cfg(windows)]
    #[test]
    fn a_gift_that_is_in_two_backpacks_changes_both_or_neither() {
        let root = make_temp_root("neighbors-two-backpacks");
        let given = gift("2026-12-23", json!({ "uses": { "30109": 1 } }));
        pack(&root, "default", "planting", json!({ "30109": 3 }));
        change(&root, "default", given).unwrap();
        sign_in(&root, ACCOUNT);
        read(&root);
        pack(&root, ACCOUNT, "planting", json!({ "30109": 5 }));
        let paths = [BACKPACK.path(&root, ACCOUNT), BACKPACK.path(&root, "default"), FILES.path(&root, ACCOUNT)];
        let files = || paths.each_ref().map(|path| std::fs::read(path).unwrap());
        let before = files();
        let instead = gift("2026-12-23", json!({ "gift": "2010075", "uses": { "30109": 1 } }));
        for path in &paths {
            let _held = crate::hold(path);
            assert!(change(&root, ACCOUNT, instead.clone()).is_err());
            assert!(files() == before, "{}", path.display());
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    /// As a version wrote them that noted what was taken here and nothing in the backpack, or only that something was.
    #[test]
    fn a_receipt_of_an_earlier_version_puts_nothing_back_and_costs_nothing() {
        let earlier = json!({ "planting": { "30109": 1 }, "ingredients": { "50130": [1] }, "at": LATER });
        let with_account = json!({ "planting": { "30109": 1 }, "at": LATER, "from": ACCOUNT });
        for taken in [earlier, with_account, json!(true)] {
            let root = make_temp_root("neighbors-old-receipt");
            let planting = json!({ "items": { "30109": 5 }, "unknown": 0, "source": "scan", "updated_at": STAMP, "edited": { "30109": STAMP } });
            put_section(&root, ACCOUNT, "planting", &planting, STAMP);
            let before = std::fs::read(BACKPACK.path(&root, ACCOUNT)).unwrap();
            let learned = json!({ "kind": "love", "key": "30109" });
            let sent = json!({ "yunguo": { "day": "2026-12-23", "gift": "30109", "learned": learned, "taken": taken } });
            let path = FILES.path(&root, ACCOUNT);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, json!({ "schema_version": 1, "found": { "yunguo": { "love": { "30109": true } } }, "sent": sent }).to_string()).unwrap();
            assert_eq!(read(&root)["sent"], sent);
            let undone = undo(&root).unwrap();
            assert_eq!((&undone["sent"], &undone["found"]["yunguo"]["love"]["30109"]), (&json!({}), &json!(false)));
            assert!(std::fs::read(BACKPACK.path(&root, ACCOUNT)).unwrap() == before, "{taken}");
            let _ = std::fs::remove_dir_all(&root);
        }
    }

    #[test]
    fn a_receipt_that_names_no_account_is_none() {
        let sent = |from: &str| json!({ "day": "2026-12-23", "gift": "30109", "taken": { "planting": { "30109": 1 }, "from": from } });
        let reads = |from: &str| (SENT.read)(&["yunguo"], &sent(from)).is_some();
        assert_eq!(["default", ACCOUNT, "", "CN:../x", "../x"].map(reads), [true, true, false, false, false]);
    }

    #[test]
    fn the_same_thing_for_two_neighbors_at_once_is_two_pieces() {
        let root = make_temp_root("neighbors-two");
        pack(&root, ACCOUNT, "furniture", json!({ "1": 3 }));
        let given = json!({ "day": "2026-12-23", "gift": "1", "uses": { "1": 1 } });
        std::thread::scope(|scope| {
            for id in ["isaki", "tika"] {
                let changes = json!({ "sent": { id: given } });
                scope.spawn(|| change(&root, ACCOUNT, changes).unwrap());
            }
        });
        assert_eq!(packed(&root, ACCOUNT, "furniture")["items"], json!({ "1": 1 }));
        let seen = change(&root, ACCOUNT, json!({ "sent": { "isaki": null } })).unwrap();
        assert_eq!(seen["sent"].as_object().unwrap().keys().collect::<Vec<_>>(), ["tika"]);
        assert_eq!(packed(&root, ACCOUNT, "furniture")["items"], json!({ "1": 2 }));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_gift_takes_only_what_was_counted_and_leaves_the_rest_of_the_scan_alone() {
        let root = make_temp_root("neighbors-uncounted");
        pack(&root, ACCOUNT, "furniture", json!({ "1": null, "2": 1 }));
        pack(&root, ACCOUNT, "planting", json!({ "7": 3 }));
        pack(&root, ACCOUNT, "consumables", json!({ "7": 3 }));
        let unread = json!({ "rank": 1, "stars": 0, "count": null, "material": "50130" });
        let inventory = json!({
            "items": { "50130": [2], "41001": [1, 0, 2], "41002": [0, 3, 0] }, "source": "scan", "updated_at": STAMP,
            "coverage": "partial", "unresolved": [unread], "unread_levels": { "41002": [1, 3] },
            "carried": { "41001": [0, 4, 0] }, "carried_at": STAMP,
        });
        put_section(&root, ACCOUNT, INGREDIENTS, &inventory, STAMP);
        let parts = || ["furniture", "planting", "consumables", INGREDIENTS].map(|name| packed(&root, ACCOUNT, name));
        let before = parts();
        // Something made: more than there is of 2 and 9, one of 1 whatever there is, the lowest stars first.
        let uses = json!({ "1": 1, "2": 4, "7": 1, "9": 1, "50130": 1, "41001": 2, "41002": 1 });
        change(&root, ACCOUNT, gift("2026-12-23", json!({ "uses": uses }))).unwrap();
        let furniture = packed(&root, ACCOUNT, "furniture");
        assert_eq!((&furniture["items"], &furniture["used"]), (&json!({ "1": null }), &json!({ "1": 1 })));
        // It is on two tabs, and one stock.
        let there = || AccountRecord::backpack.read(&root, Some(ACCOUNT)).unwrap()["inventory"]["items"]["7"]["levels"][0]["count"].clone();
        assert_eq!(there(), 2);
        let mut left = inventory.clone();
        left["items"] = json!({ "50130": [1], "41001": [0, 0, 1], "41002": [0, 2, 0] });
        let went = |counts: Value| json!({ "yunguo": { "counts": counts, "unread": 0 } });
        left["given"] = json!({ "50130": went(json!([1])), "41001": went(json!([1, 0, 1])), "41002": went(json!([0, 1, 0])) });
        assert_eq!(packed(&root, ACCOUNT, INGREDIENTS), left);
        change(&root, ACCOUNT, json!({ "sent": { "yunguo": null } })).unwrap();
        for (now, before) in parts().iter().zip(before) {
            assert_eq!(now["items"], before["items"]);
        }
        assert_eq!(there(), 3);
        assert_eq!(packed(&root, ACCOUNT, INGREDIENTS), inventory);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn nothing_goes_back_into_what_was_scanned_since() {
        let root = make_temp_root("neighbors-scanned");
        pack(&root, ACCOUNT, "planting", json!({ "30109": 2 }));
        let given = gift("2026-12-23", json!({ "uses": { "30109": 1 } }));
        change(&root, ACCOUNT, given).unwrap();
        pack(&root, ACCOUNT, "planting", json!({ "30109": 2 }));
        change(&root, ACCOUNT, json!({ "sent": { "yunguo": null } })).unwrap();
        assert_eq!(packed(&root, ACCOUNT, "planting")["items"], json!({ "30109": 2 }));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_gift_noted_twice_takes_one_also_when_the_backpack_was_scanned_in_between() {
        let root = make_temp_root("neighbors-twice");
        pack(&root, ACCOUNT, "planting", json!({ "30109": 3, "30104": 5 }));
        update(&root, ACCOUNT, json!({ "yunguo": { "love": { "30109": false } } })).unwrap();
        let given = gift("2026-12-23", json!({ "learned": { "kind": "love", "key": "30109" }, "uses": { "30109": 1 } }));
        let left = || packed(&root, ACCOUNT, "planting")["items"].clone();
        let noted = change(&root, ACCOUNT, given.clone()).unwrap();
        // The scan sees two, and a page that has not heard of the gift notes it again.
        pack(&root, ACCOUNT, "planting", json!({ "30109": 2, "30104": 5 }));
        assert_eq!(change(&root, ACCOUNT, given.clone()).unwrap(), noted);
        assert_eq!(left(), json!({ "30109": 2, "30104": 5 }));
        // Something else on that day is given instead, and the next day is another gift.
        let seen = change(&root, ACCOUNT, gift("2026-12-23", json!({ "gift": "30104", "uses": { "30104": 1 } }))).unwrap();
        assert_eq!((&seen["sent"]["yunguo"]["gift"], &seen["found"]["yunguo"]["love"]), (&json!("30104"), &json!({ "30109": false })));
        assert_eq!(left(), json!({ "30109": 2, "30104": 4 }));
        for day in ["2026-12-23", "2026-12-24"] {
            change(&root, ACCOUNT, gift(day, json!({ "uses": { "30109": 1 } }))).unwrap();
        }
        assert_eq!(left(), json!({ "30104": 5 }));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_gift_that_is_not_noted_takes_nothing() {
        let root = make_temp_root("neighbors-refused");
        pack(&root, ACCOUNT, "planting", json!({ "30109": 2 }));
        let many: Map<String, Value> = (0..MAX_NEIGHBORS).map(|n| (format!("n{n}"), json!(true))).collect();
        change(&root, ACCOUNT, json!({ "settled": many })).unwrap();
        let mut changes = gift("2026-12-23", json!({ "uses": { "30109": 1 } }));
        changes["settled"] = json!({ "one-more": true });
        assert!(change(&root, ACCOUNT, changes).is_err());
        assert_eq!(packed(&root, ACCOUNT, "planting")["items"], json!({ "30109": 2 }));
        assert_eq!(read(&root)["sent"], json!({}));
        // With a backpack that cannot be read, only what takes nothing out of it is noted.
        std::fs::write(BACKPACK.path(&root, ACCOUNT), "{}").unwrap();
        assert!(change(&root, ACCOUNT, gift("2026-12-23", json!({ "uses": { "30109": 1 } }))).is_err());
        change(&root, ACCOUNT, gift("2026-12-23", json!({}))).unwrap();
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Later than any gift that is noted here.
    const LATER: &str = "2999-01-01T00:00:00Z";

    fn undo(root: &Path) -> Result<Value, String> {
        change(root, ACCOUNT, json!({ "sent": { "yunguo": null } }))
    }

    /// The backpack, what is known of the neighbors, and the cooking record, byte for byte.
    fn files(root: &Path) -> [Option<Vec<u8>>; 3] {
        [BACKPACK, FILES, COOKING].map(|files| std::fs::read(files.path(root, ACCOUNT)).ok())
    }

    #[test]
    fn what_two_places_both_have_stays_one_stock_when_a_gift_is_undone() {
        // Where it was counted again before that, without the gift.
        let all = ["planting", "consumables", INGREDIENTS];
        for places in [&all[..0], &all[..1], &all[1..2], &all[2..], &all[..]] {
            let root = make_temp_root("neighbors-both");
            let read = |name: &str, at: &str| {
                let items = if name == INGREDIENTS { json!({ "30161": [5], "50130": [4] }) } else { json!({ "7": 5, "30161": 5 }) };
                put_section(&root, ACCOUNT, name, &json!({ "items": items, "unknown": 0, "source": "scan", "updated_at": at }), at);
            };
            let both = || {
                let there = AccountRecord::backpack.read(&root, Some(ACCOUNT)).unwrap()["inventory"]["items"].take();
                ["7", "30161"].map(|id| there[id]["levels"][0]["count"].clone())
            };
            all.iter().for_each(|name| read(name, STAMP));
            change(&root, ACCOUNT, gift("2026-12-23", json!({ "uses": { "7": 2, "30161": 2 } }))).unwrap();
            // Of two tabs one counts, and what is cooked with is in its own list, whatever a tab said of it once.
            let given = all.map(|name| packed(&root, ACCOUNT, name)["given"].as_object().map(|given| given.keys().cloned().collect::<Vec<_>>()));
            assert_eq!(given, [Some(vec!["7".into()]), None, Some(vec!["30161".into()])]);
            assert_eq!(both(), [3, 3]);
            places.iter().for_each(|name| read(name, LATER));
            undo(&root).unwrap();
            assert_eq!(both(), [5, 5], "{places:?}");
            let _ = std::fs::remove_dir_all(&root);
        }
    }

    #[test]
    fn an_undone_gift_never_makes_more_than_can_be_recorded() {
        let root = make_temp_root("neighbors-most");
        let full = || {
            let planting = json!({ "items": { "30109": 999_999 }, "unknown": 0, "source": "scan", "updated_at": STAMP, "edited": { "30109": STAMP } });
            put_section(&root, ACCOUNT, "planting", &planting, STAMP);
            put_section(&root, ACCOUNT, INGREDIENTS, &json!({ "items": { "50130": [999_999] }, "source": "scan", "updated_at": STAMP }), STAMP);
        };
        let left = || ["planting", INGREDIENTS].map(|name| packed(&root, ACCOUNT, name)["items"].take());
        full();
        change(&root, ACCOUNT, gift("2026-12-23", json!({ "uses": { "30109": 1, "50130": 1 } }))).unwrap();
        assert_eq!(left(), [json!({ "30109": 999_998 }), json!({ "50130": [999_998] })]);
        // Typed in and read again, by a clock that is behind.
        full();
        undo(&root).unwrap();
        assert_eq!(left(), [json!({ "30109": 999_999 }), json!({ "50130": [999_999] })]);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_gift_that_stays_noted_costs_nothing_that_was_counted_since() {
        let root = make_temp_root("neighbors-stays");
        let many: Map<String, Value> = (0..MAX_NEIGHBORS).map(|n| (format!("n{n}"), json!(true))).collect();
        change(&root, ACCOUNT, json!({ "settled": many })).unwrap();
        pack(&root, ACCOUNT, "planting", json!({ "30109": 2 }));
        change(&root, ACCOUNT, gift("2026-12-23", json!({ "uses": { "30109": 1 } }))).unwrap();
        pack(&root, ACCOUNT, "planting", json!({ "30109": 1 }));
        let before = files(&root);
        let changes = json!({ "sent": { "yunguo": null }, "settled": { "one-more": true } });
        assert!(change(&root, ACCOUNT, changes).is_err());
        assert!(files(&root) == before);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_gift_is_noted_and_taken_out_or_neither() {
        let root = make_temp_root("neighbors-neither");
        let uses = gift("2026-12-23", json!({ "uses": { "30109": 1, "50130": 1 } }));
        // The ingredients never were in the backpack, and there is none yet.
        let earlier = COOKING.path(&root, ACCOUNT);
        std::fs::create_dir_all(earlier.parent().unwrap()).unwrap();
        let old = json!({ "schema_version": 1, "recipes": {}, "inventory": { "items": { "50130": [2] }, "source": "scan" } });
        std::fs::write(&earlier, old.to_string()).unwrap();
        // Neither read nor written: there is a folder in its place.
        let refused = |path: std::path::PathBuf, why: &str| {
            std::fs::create_dir_all(&path).unwrap();
            let before = files(&root);
            assert_eq!(change(&root, ACCOUNT, uses.clone()).unwrap_err(), why);
            assert!(files(&root) == before, "{why}");
            std::fs::remove_dir(&path).unwrap();
        };
        let backpack = BACKPACK.path(&root, ACCOUNT);
        refused(FILES.path(&root, ACCOUNT), "无法保存友邻记录。");
        assert!(!backpack.exists());
        refused(backpack, "无法保存背包记录。");
        pack(&root, ACCOUNT, "planting", json!({ "30109": 2 }));
        refused(FILES.path(&root, ACCOUNT), "无法保存友邻记录。");
        change(&root, ACCOUNT, uses.clone()).unwrap();
        assert_eq!(packed(&root, ACCOUNT, "planting")["items"], json!({ "30109": 1 }));
        assert_eq!(packed(&root, ACCOUNT, INGREDIENTS)["items"], json!({ "50130": [1] }));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(windows)]
    #[test]
    fn a_gift_is_undone_and_put_back_or_neither() {
        let root = make_temp_root("neighbors-undone-neither");
        pack(&root, ACCOUNT, "planting", json!({ "30109": 2 }));
        put_section(&root, ACCOUNT, INGREDIENTS, &json!({ "items": { "41001": [3, 0, 0], "50130": [2] }, "source": "scan", "updated_at": STAMP }), STAMP);
        change(&root, ACCOUNT, gift("2026-12-23", json!({ "uses": { "30109": 1, "41001": 1, "50130": 1 } }))).unwrap();
        // One of them was read since, by itself.
        AccountRecord::backpack.update(&root, ACCOUNT, json!({ "41001": [7, null, null] }).as_object().unwrap()).unwrap();
        let before = files(&root);
        for path in [FILES, BACKPACK].map(|files| files.path(&root, ACCOUNT)) {
            let _held = crate::hold(&path);
            assert!(undo(&root).is_err());
            assert!(files(&root) == before, "{}", path.display());
        }
        undo(&root).unwrap();
        assert_eq!(packed(&root, ACCOUNT, "planting")["items"], json!({ "30109": 2 }));
        assert_eq!(packed(&root, ACCOUNT, INGREDIENTS)["items"], json!({ "41001": [7, 0, 0], "50130": [2] }));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn what_was_known_before_a_gift_is_still_known_after_it_is_undone() {
        let root = make_temp_root("neighbors-known");
        let given = gift("2026-12-23", json!({ "learned": { "kind": "love", "key": "30109" } }));
        let found = |seen: Value| seen["found"]["yunguo"].clone();
        for (before, after) in [(json!(true), json!(true)), (json!(false), json!(false)), (json!(null), json!(false))] {
            update(&root, ACCOUNT, json!({ "yunguo": { "love": { "30109": before } } })).unwrap();
            // Twice, as on a page that has not heard of the first one.
            change(&root, ACCOUNT, given.clone()).unwrap();
            assert_eq!(found(change(&root, ACCOUNT, given.clone()).unwrap()), json!({ "love": { "30109": true } }));
            assert_eq!(found(undo(&root).unwrap()), json!({ "love": { "30109": after } }), "{before}");
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn what_somebody_looked_up_after_a_gift_stays_when_it_is_undone() {
        let root = make_temp_root("neighbors-looked-up");
        let given = || gift("2026-12-23", json!({ "learned": { "kind": "love", "key": "30109" } }));
        let love = |seen: &Value| seen["found"]["yunguo"]["love"]["30109"].clone();
        for ticked in [json!(true), json!(false), json!(null)] {
            update(&root, ACCOUNT, json!({ "yunguo": { "love": { "30109": false } } })).unwrap();
            change(&root, ACCOUNT, given()).unwrap();
            // Another one, the same thing in another list, and another neighbor say nothing about it.
            let others = json!({ "yunguo": { "love": { "30161": true }, "like": { "30109": true } }, "tika": { "love": { "30109": true } } });
            assert_eq!(love(&update(&root, ACCOUNT, others).unwrap()), true);
            assert_eq!(love(&undo(&root).unwrap()), false);
            change(&root, ACCOUNT, given()).unwrap();
            update(&root, ACCOUNT, json!({ "yunguo": { "love": { "30109": ticked } } })).unwrap();
            assert_eq!(love(&undo(&root).unwrap()), ticked);
        }
        // A scan that began before the gift may have seen what the gift showed, or not yet: it says nothing about it.
        for (since, left) in [("2026-01-01T00:00:00Z", false), ("9999-12-31T00:00:00Z", true)] {
            update(&root, ACCOUNT, json!({ "yunguo": { "love": { "30109": false } } })).unwrap();
            change(&root, ACCOUNT, given()).unwrap();
            let fields = json!({ "results": { "yunguo": { "love": { "30109": true } } }, "settled": {} }).as_object().unwrap().clone();
            keep_scan(&root, Found { since: since.into(), ..Found::now(ACCOUNT, true, fields) }).unwrap();
            assert_eq!(love(&undo(&root).unwrap()), left, "{since}");
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    fn sign_in(root: &Path, key: &str) {
        let index = root.join("config/accounts/index.json");
        std::fs::create_dir_all(index.parent().unwrap()).unwrap();
        std::fs::write(index, json!({ "active_game_account": key }).to_string()).unwrap();
    }

    #[test]
    fn the_first_account_a_scan_reads_takes_over_what_was_ticked_before() {
        // Nothing says which account is active until some task of the game has written it down.
        let root = make_temp_root("neighbors-account");
        update(&root, "default", json!({ "tika": { "like": { "#绿色": true } } })).unwrap();
        update(&root, ACCOUNT, json!({ "heyu": { "like": { "#白色": true } } })).unwrap();
        let both = json!({ "heyu": { "like": { "#白色": true } }, "tika": { "like": { "#绿色": true } } });
        let seen = read(&root);
        assert_eq!((&seen["account_key"], &seen["found"]), (&json!(ACCOUNT), &both));
        assert!(!FILES.path(&root, "default").exists());
        // The second account starts with a record of its own.
        sign_in(&root, OTHER);
        assert_eq!(read(&root)["found"], json!({}));
        sign_in(&root, ACCOUNT);
        assert_eq!(read(&root)["found"], both);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn what_was_ticked_for_one_of_two_accounts_is_given_to_neither() {
        let root = make_temp_root("neighbors-whose");
        std::fs::create_dir_all(root.join("config/backpack/CN")).unwrap();
        for uid in ["100000001", "100000002"] {
            std::fs::write(root.join(format!("config/backpack/CN/{uid}.json")), "{}").unwrap();
        }
        let ticked = json!({ "tika": { "like": { "#绿色": true } } });
        update(&root, "default", ticked.clone()).unwrap();
        update(&root, ACCOUNT, json!({ "heyu": { "like": { "#白色": true } } })).unwrap();
        sign_in(&root, OTHER);
        let seen = read(&root);
        assert_eq!((&seen["account_key"], &seen["found"]), (&json!(OTHER), &json!({})));
        // It stays a record of its own, and a change made there stays there.
        let seen = update(&root, "default", json!({ "tika": { "like": { "#蓝色": true } } })).unwrap();
        assert_eq!(seen["account_key"], "default");
        assert_eq!(seen["found"], json!({ "tika": { "like": { "#绿色": true, "#蓝色": true } } }));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn of_several_accounts_the_active_one_is_shown() {
        let root = make_temp_root("neighbors-several");
        let other = OTHER;
        update(&root, "default", json!({ "tika": { "like": { "#绿色": true } } })).unwrap();
        std::fs::create_dir_all(root.join("config/backpack/CN")).unwrap();
        std::fs::write(root.join("config/backpack/CN/100000001.json"), "{}").unwrap();
        update(&root, other, json!({ "heyu": { "like": { "#白色": true } } })).unwrap();
        // As long as nobody can say who plays, it is the one whose backpack and cooking record the pages show.
        let seen = read(&root);
        assert_eq!((&seen["account_key"], &seen["found"]), (&json!(ACCOUNT), &json!({})));
        // Whose the record without an account is stays open, so it stays where it is, and can be asked for.
        let seen = AccountRecord::neighbors.read(&root, Some("default")).unwrap();
        assert_eq!(seen["found"]["tika"]["like"]["#绿色"], true);
        let listed: Vec<&Value> = seen["accounts"].as_array().unwrap().iter().map(|account| &account["key"]).collect();
        assert_eq!(listed, [ACCOUNT, other, "default"]);
        sign_in(&root, other);
        assert_eq!(read(&root)["found"]["heyu"]["like"]["#白色"], true);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn bad_changes_and_bad_files_are_refused_and_nothing_is_written() {
        let root = make_temp_root("neighbors-bad");
        update(&root, ACCOUNT, json!({ "heyu": { "like": { "#白色": true } } })).unwrap();
        let path = FILES.path(&root, ACCOUNT);
        let before = std::fs::read(&path).unwrap();
        let many: Map<String, Value> =
            (0..MAX_GIFTS).map(|n| (format!("#标签{n}"), json!(true))).collect();
        for changes in [
            json!({ "../x": { "like": { "#白色": true } } }),
            json!({ "heyu": { "hate": { "#白色": true } } }),
            json!({ "heyu": { "like": { "": true } } }),
            // By its name neither a tag nor a thing.
            json!({ "heyu": { "like": { "白色": true } } }),
            json!({ "heyu": { "love": { "地三鲜": true } } }),
            json!({ "heyu": { "like": { "#白色": 1 } } }),
            json!({ "heyu": { "like": ["#白色"] } }),
            json!({ "heyu": { "like": many } }),
        ] {
            assert!(update(&root, ACCOUNT, changes.clone()).is_err(), "{changes}");
        }
        assert!(change(&root, ACCOUNT, json!({ "bond": {} })).is_err());
        assert!(update(&root, "CN:../x", json!({})).is_err());
        assert_eq!(std::fs::read(&path).unwrap(), before);
        for text in [r#"{"schema_version": 2, "found": {}}"#, r#"{"schema_version": 1, "found": ["heyu"]}"#] {
            std::fs::write(&path, text).unwrap();
            assert!(update(&root, ACCOUNT, json!({ "tika": {} })).is_err(), "{text}");
            assert_eq!(std::fs::read_to_string(&path).unwrap(), text);
        }
        let _ = std::fs::remove_dir_all(&root);
    }
}

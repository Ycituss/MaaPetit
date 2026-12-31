//! Files as the releases wrote them (`tests/fixtures/saved`), and as today's cases say they are written, which is what the
//! next release adds there (`scripts/saved_files.py`). Players have such files, so whatever changes here goes on reading
//! them, and nothing that stands in them is lost, neither now nor when they are saved again. The agent and the pages have
//! such a test for what they read (`tests/test_saved_files.py`, `client/tests/savedFiles.test.ts`).
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::future::Future;
use std::path::{Path, PathBuf};

use obsyc_account::{get_account_record, keep_reports_left_over, update_account_record, AccountRecord, Taken};
use serde_json::{json, Map, Value};

/// What a client gets in other words, or not at all: the format, who wrote a part last, what the scans saw of a list and
/// left open there, the colour and the stars of a stack that was not read, which scan was taken in last and what was changed by hand
/// since, what gifts took of a number, and in the cooking record which ingredients were collected: that the marks say now, and until there are any the agent reads it itself.
const OTHERWISE: [&str; 12] =
    ["schema_version", "source", "looks", "coverage", "unread_levels", "rank", "stars", "last_scan", "touched", "given", "used", "collected"];

/// Files that one player has together, by their path.
type Files = BTreeMap<String, Value>;

fn wait<T>(call: impl Future<Output = Result<T, impl ToString>>) -> Result<T, String> {
    tokio::runtime::Builder::new_current_thread().build().unwrap().block_on(call).map_err(|error| error.to_string())
}

fn entries(folder: &Path) -> Vec<PathBuf> {
    fs::read_dir(folder).into_iter().flatten().flatten().map(|entry| entry.path()).collect()
}

fn json_at(path: &Path) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

/// Every JSON file below a folder, by its path in there.
fn files(folder: &Path, place: &str) -> Files {
    let below = |path: PathBuf| {
        let place = format!("{place}{}", path.file_name().unwrap().to_str().unwrap());
        match path.extension() {
            None => files(&path, &format!("{place}/")),
            Some(kind) if kind == "json" => Files::from([(place, json_at(&path))]),
            Some(_) => Files::new(),
        }
    };
    entries(folder).into_iter().flat_map(below).collect()
}

/// The files that a case speaks of. A story of the inventory says only what stands of it in the backpack, and what is
/// `left_out` stands for a later version.
fn in_cases(case: &Value, found: &mut Vec<Files>) {
    match case {
        _ if case["answers"].get("left_out").is_some() => {}
        Value::Array(parts) => parts.iter().for_each(|part| in_cases(part, found)),
        Value::Object(parts) => {
            for (name, part) in parts {
                match (name.as_str(), part) {
                    ("stored" | "found", Value::Array(file)) => {
                        found.push(Files::from([(file[0].as_str().unwrap().into(), file[1].clone())]));
                    }
                    ("stored", section) => {
                        let backpack = json!({ "schema_version": 1, "sections": { "ingredients": section }, "updated_at": null });
                        found.push(Files::from([("config/backpack/CN/500000001.json".into(), backpack)]));
                    }
                    _ => in_cases(part, found),
                }
            }
        }
        _ => {}
    }
}

/// What the clients are told of a record of an account, in answer to a question or to a change that changes nothing.
fn told(folder: &str, account: &str, saved_again: bool) -> Result<Value, String> {
    let (name, account) = match (folder, account) {
        ("cuisine", "ingredient_groups") => ("ingredient_groups", "default"),
        ("cuisine", _) => ("cooking", account),
        _ => (folder, account),
    };
    let record = |name: &str| -> AccountRecord { serde_json::from_value(json!(name)).unwrap() };
    let read = |name: &str| wait(get_account_record(record(name), Some(account.to_string()), false));
    let told = if saved_again { wait(update_account_record(|| {}, record(name), account.to_string(), Map::new()))? } else { read(name)? };
    // Up to v0.3.0-beta.4 the ingredients stood there as well. The clients hear of them with the backpack, wherever they are now.
    Ok(if name == "cooking" { json!([told, read("backpack")?]) } else { told })
}

/// An id or a name, not a word of the format or a time.
fn is_thing(text: &str) -> bool {
    text.starts_with(|first: char| !first.is_ascii() || first.is_ascii_digit() || first == '#') && !text.ends_with('Z')
}

type Said = BTreeSet<(String, String)>;

/// Every thing in it, and every number and word together with the thing it stands under. How that is called, and how deep it
/// stands, does not matter: a later version may arrange it anew.
fn collect(value: &Value, under: &str, but: &[&str], all: &mut Said) {
    match value {
        Value::Object(fields) => {
            for (name, field) in fields.iter().filter(|(name, _)| !but.contains(&name.as_str())) {
                let thing = is_thing(name);
                if thing {
                    all.insert((String::new(), name.clone()));
                }
                collect(field, if thing { name } else { under }, but, all);
            }
        }
        Value::Array(items) => items.iter().for_each(|item| collect(item, under, but, all)),
        Value::String(text) if is_thing(text) => drop(all.insert((String::new(), text.clone()))),
        Value::String(text) if !text.ends_with('Z') => drop(all.insert((under.to_string(), text.clone()))),
        Value::Number(number) => drop(all.insert((under.to_string(), number.to_string()))),
        _ => {}
    }
}

/// The dishes by their names of today: the game has renamed some since they were saved.
fn by_names_of_today(content: &Value) -> Value {
    let renamed: BTreeMap<String, String> =
        serde_json::from_str(include_str!("../../../../../resource/data/cuisine_renamed.json")).unwrap();
    let rename = |text: String, (old, new): (&String, &String)| text.replace(&format!("\"{old}\""), &format!("\"{new}\""));
    serde_json::from_str(&renamed.iter().fold(content.to_string(), rename)).unwrap()
}

fn said(value: &Value, but: &[&str]) -> Said {
    let mut all = Said::new();
    collect(value, "", but, &mut all);
    all
}

#[test]
fn what_a_release_saved_is_read_and_nothing_of_it_is_lost() {
    let fixtures = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../../../tests/fixtures"));
    let home: PathBuf = std::env::temp_dir().join(format!("obsyc-saved-files-{}", std::process::id()));
    obsyc_storage::set_runtime_dirs(None, Some(home.clone()));
    let mut players: Vec<(String, Files)> =
        entries(&fixtures.join("saved")).iter().map(|release| (format!("{:?}", release.file_name().unwrap()), files(release, ""))).collect();
    for cases in ["records", "tasks", "cooking"].map(|kind| files(&fixtures.join(kind), "")) {
        for (case, content) in cases {
            let mut found = Vec::new();
            in_cases(&content, &mut found);
            players.extend(found.into_iter().map(|files| (case.clone(), files)));
        }
    }
    let mut seen = BTreeSet::new();
    for (whose, files) in players {
        let _ = fs::remove_dir_all(&home);
        for (file, content) in files.iter().filter(|(file, _)| file.contains('/')) {
            fs::create_dir_all(home.join(file).parent().unwrap()).unwrap();
            fs::write(home.join(file), content.to_string()).unwrap();
        }
        // The report that a scan of a release left there is none of today.
        assert_eq!(keep_reports_left_over(), Taken::default(), "{whose}");
        for (file, content) in files.iter().filter_map(|(file, content)| Some((file.strip_prefix("config/")?, content))) {
            let Some((folder, name)) = file.trim_end_matches(".json").split_once('/') else {
                continue;
            };
            let account = name.replace("CN/", "CN:");
            fs::write(home.join("config/account_state.json"), json!({ "current_uid": account }).to_string()).unwrap();
            let saved = said(&by_names_of_today(content), &OTHERWISE);
            for again in [false, true] {
                let place = format!("{whose} {file}, {}", if again { "saved again" } else { "read" });
                let told = told(folder, &account, again).unwrap_or_else(|error| panic!("{place}: {error}"));
                let lost: Vec<_> = saved.difference(&said(&told, &[])).cloned().collect();
                assert_eq!(lost, [], "{place}: this is not told any more");
            }
            seen.insert(folder.to_string());
        }
    }
    let _ = fs::remove_dir_all(&home);
    assert!(["backpack", "cuisine", "marks", "neighbors", "wishlist"].iter().all(|folder| seen.contains(*folder)), "{seen:?}");
}

//! What a record of an account is made of: entries, each under the names that lead to it, such as `wishes/<item id>`,
//! `found/<neighbor>/<kind>/<thing>` or `recipes/<dish>`. A record says which parts it has and how one of their entries is
//! read (`Form`). How they come out of its file and go back is the same for every record (`Entries`).
//!
//! An entry that this version cannot read costs nobody the others: the file is damaged in one place, or somebody came
//! back from a later version that knows more. It is not shown, and every change puts it back into the file as it was,
//! unless something was set in its place. The clients are told how many there are (`left_out`). A file of a later form is
//! refused as a whole, and so is one that holds something else.
//!
//! Two are stricter. The ingredient groups are refused as a whole for one bad entry (`Form::whole`), and so are the ingredients
//! in the backpack: without it a group would read as deleted and a count as nothing owned, and cooking goes by both. On the
//! other tabs of the backpack a cell that does not read is one that nobody recognized (`tab`).
use std::path::Path;

use serde_json::{json, Map, Value};

/// What stands in the file of a record beside its parts.
const NO_PARTS: [&str; 4] = ["schema_version", "updated_at", "last_scan", "touched"];

/// What the clients get of a record, by name.
pub(crate) type Told = Map<String, Value>;

/// The file of a record: `{"schema_version", <a part>: {<name>: ...}, ..., "updated_at"}`, and `"last_scan"` once one was
/// taken in (`Entries::last_scan`) and `"touched"` once the player changed something (`Entries::touched`).
pub(crate) struct Form {
    /// A version that does not know the number leaves the file alone. A new part, or something new in an entry, needs no
    /// other number.
    pub version: u64,
    pub parts: &'static [Part],
    /// The parts are read as a whole or not at all: the file is refused when one is missing, or has an entry that does not read.
    pub whole: bool,
    /// Makes a file of today out of one that an earlier version wrote. What was released once is read for good
    /// (`tests/fixtures/saved`).
    pub from_earlier: fn(Value) -> Value,
    /// What the clients get of the entries: what stands in them (`as_it_stands`), or what follows from it. The folder that
    /// `config` is in and the account are for a record that says something of another one, too.
    pub told: fn(&Form, &Entries, &Path, &str) -> Result<Told, String>,
}

/// Every part, and in `left_out` how much could not be read, if there is any.
pub(crate) fn as_it_stands(form: &Form, entries: &Entries, _: &Path, _: &str) -> Result<Told, String> {
    let mut told = entries.parts(form);
    if entries.left_out() > 0 {
        told.insert("left_out".into(), json!(entries.left_out()));
    }
    Ok(told)
}

pub(crate) struct Part {
    pub name: &'static str,
    /// How many names lead to an entry; 0 when the part is one by itself.
    pub depth: usize,
    /// The entry with these names as it is kept, `None` when it cannot be read.
    pub read: fn(&[&str], &Value) -> Option<Value>,
}

/// What a record holds. A path is the name of a part and the names in it.
#[derive(Default)]
pub(crate) struct Entries {
    known: Map<String, Value>,
    /// What cannot be read, with its path.
    left: Vec<(Vec<String>, Value)>,
    /// When it was saved last.
    pub updated_at: Option<String>,
    /// The session of the scan that was taken in last (`scan_reports`). It is saved with what that found, so whoever sees
    /// the one has the other.
    pub last_scan: Option<String>,
    /// When something was changed by the player, or with what he noted, last: `{<name>: ... time}` under the names that lead to it. It says
    /// so of what he took away as well, and of what kept the time of its reading, where the entry itself cannot. A scan leaves all of it
    /// alone that is from after it began (`Found::open`), and what is from before that is dropped with the scan.
    pub touched: Map<String, Value>,
    /// The time of the change that is being made and the parts to note it in, once it is known to be the player's (`by_hand`).
    by_hand: Option<(String, &'static [&'static str])>,
}

impl Entries {
    /// `None` for a file of another form.
    pub(crate) fn read(form: &Form, file: &Value) -> Option<Self> {
        let file = (form.from_earlier)(file.clone());
        if file.get("schema_version")?.as_u64()? != form.version {
            return None;
        }
        let text = |name: &str| file[name].as_str().map(str::to_string);
        let touched = file["touched"].as_object().cloned().unwrap_or_default();
        let mut entries = Self { updated_at: text("updated_at"), last_scan: text("last_scan"), touched, ..Self::default() };
        if form.whole && form.parts.iter().any(|part| file.get(part.name).is_none()) {
            return None;
        }
        for (name, stored) in file.as_object()? {
            match form.parts.iter().find(|part| part.name == name) {
                Some(part) if part.depth == 0 => entries.take(part, &[part.name], stored),
                Some(part) => entries.take_in(part, &mut vec![part.name], stored.as_object()?),
                None if NO_PARTS.contains(&name.as_str()) => {}
                None => entries.leave(&[name], stored),
            }
        }
        let is_part = |(path, _): &(Vec<String>, Value)| form.parts.iter().any(|part| part.name == path[0]);
        (!form.whole || !entries.left.iter().any(is_part)).then_some(entries)
    }

    fn take_in<'a>(&mut self, part: &Part, path: &mut Vec<&'a str>, stored: &'a Map<String, Value>) {
        for (name, value) in stored {
            path.push(name);
            if path.len() > part.depth {
                self.take(part, path, value);
            } else {
                match value.as_object() {
                    Some(group) => self.take_in(part, path, group),
                    None => self.leave(path, value),
                }
            }
            path.pop();
        }
    }

    fn take(&mut self, part: &Part, path: &[&str], stored: &Value) {
        match (part.read)(&path[1..], stored) {
            Some(entry) => self.set(path, Some(entry)),
            None => self.leave(path, stored),
        }
    }

    fn leave(&mut self, path: &[&str], stored: &Value) {
        self.left.push((path.iter().map(|name| name.to_string()).collect(), stored.clone()));
    }

    pub(crate) fn get(&self, path: &[&str]) -> Option<&Value> {
        let (part, names) = path.split_first()?;
        names.iter().try_fold(self.known.get(*part)?, |group, name| group.get(name))
    }

    /// How many names there are right below a path.
    pub(crate) fn count(&self, path: &[&str]) -> usize {
        self.get(path).and_then(Value::as_object).map_or(0, Map::len)
    }

    /// Set an entry, or forget it, and with it whatever stood in its place and could not be read.
    pub(crate) fn set(&mut self, path: &[&str], entry: Option<Value>) {
        self.left.retain(|(stood, _)| !stood.iter().zip(path).all(|(there, here)| there == here));
        put(&mut self.known, path, entry);
        if let Some((at, _)) = self.by_hand.clone().filter(|(_, scanned)| scanned.contains(&path[0])) {
            self.touch(path, &at);
        }
    }

    /// Whatever is set or forgotten from now on the player changes, at this time. `scanned`: the parts that a scan fills as well.
    pub(crate) fn by_hand(&mut self, at: &str, scanned: &'static [&'static str]) {
        self.by_hand = Some((at.to_string(), scanned));
    }

    /// Note that this was changed by the player, for what a record sets in another way than by its entries.
    pub(crate) fn touch(&mut self, path: &[&str], at: &str) {
        put(&mut self.touched, path, Some(json!(at)));
    }

    /// Of what was touched, go on with this alone.
    pub(crate) fn keep_touched(&mut self, stands: impl Fn(&str) -> bool) {
        fn keep(touched: &mut Map<String, Value>, stands: &dyn Fn(&str) -> bool) {
            touched.retain(|_, below| match below {
                Value::Object(below) => {
                    keep(below, stands);
                    !below.is_empty()
                }
                at => at.as_str().is_some_and(stands),
            });
        }
        keep(&mut self.touched, &stands);
    }

    /// What a scan found in a part, `{<name>: ... entry}`, without what was touched since it began.
    pub(crate) fn untouched(&self, part: &Part, found: Map<String, Value>) -> Map<String, Value> {
        fn without(found: Map<String, Value>, touched: &Value, depth: usize) -> Map<String, Value> {
            let untouched = |(name, found): (String, Value)| match (touched.get(&name), found) {
                (None, found) => Some((name, found)),
                (Some(touched), Value::Object(below)) if depth > 1 => Some((name, without(below, touched, depth - 1).into())),
                (Some(_), found) => (depth > 1).then_some((name, found)), // a group that is none, for `change` to refuse
            };
            found.into_iter().filter_map(untouched).collect()
        }
        match self.touched.get(part.name) {
            Some(touched) => without(found, touched, part.depth),
            None => found,
        }
    }

    /// Set or forget what `changes` names in a part, `{<name>: ... entry | null}`, each on its own, so what it does not
    /// mention stays as it was. `None` when something in it is no entry; the record is not to be saved then.
    pub(crate) fn change(&mut self, part: &Part, changes: &Map<String, Value>) -> Option<()> {
        self.change_below(part, &mut vec![part.name], changes)
    }

    fn change_below<'a>(&mut self, part: &Part, path: &mut Vec<&'a str>, changes: &'a Map<String, Value>) -> Option<()> {
        for (name, change) in changes {
            path.push(name);
            if path.len() > part.depth {
                let entry = if change.is_null() { None } else { Some((part.read)(&path[1..], change)?) };
                self.set(path, entry);
            } else {
                self.change_below(part, path, change.as_object()?)?;
            }
            path.pop();
        }
        Some(())
    }

    /// The file it is saved as at this time.
    pub(crate) fn file(&self, form: &Form, stamp: &str) -> Value {
        let mut file = self.parts(form);
        for (path, stored) in &self.left {
            let path: Vec<&str> = path.iter().map(String::as_str).collect();
            put(&mut file, &path, Some(stored.clone()));
        }
        if let Some(scan) = &self.last_scan {
            file.insert("last_scan".into(), json!(scan));
        }
        if !self.touched.is_empty() {
            file.insert("touched".into(), json!(self.touched));
        }
        file.insert("schema_version".into(), json!(form.version));
        file.insert("updated_at".into(), json!(stamp));
        Value::Object(file)
    }

    pub(crate) fn left_out(&self) -> usize {
        self.left.len()
    }

    /// Every part. Without an entry it is empty, or null when it would be one by itself.
    pub(crate) fn parts(&self, form: &Form) -> Map<String, Value> {
        let nothing = |part: &Part| if part.depth == 0 { Value::Null } else { json!({}) };
        let known = |part: &Part| self.known.get(part.name).cloned().unwrap_or_else(|| nothing(part));
        form.parts.iter().map(|part| (part.name.to_string(), known(part))).collect()
    }
}

/// Put something at a path, or take it away, and with it every group that has nothing in it then.
fn put(group: &mut Map<String, Value>, path: &[&str], value: Option<Value>) {
    let Some((name, below)) = path.split_first() else {
        return;
    };
    let value = if below.is_empty() {
        value
    } else {
        let mut inner = match group.remove(*name) {
            Some(Value::Object(inner)) => inner,
            _ => Map::new(),
        };
        put(&mut inner, below, value);
        (!inner.is_empty()).then_some(Value::Object(inner))
    };
    match value {
        Some(value) => group.insert(name.to_string(), value),
        None => group.remove(*name),
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whose it is, what grows in which bed, and which beds are locked.
    const GARDEN: Form = Form {
        version: 2,
        whole: false,
        told: as_it_stands,
        parts: &[
            Part { name: "owner", depth: 0, read: |_, owner| (owner.is_null() || owner.is_string()).then(|| owner.clone()) },
            Part { name: "beds", depth: 2, read: |_, plant| Some(json!(plant.as_str()?.trim())).filter(|plant| plant != "") },
            Part { name: "locked", depth: 1, read: |names, locked| (names[0] != "?" && locked.is_boolean()).then(|| locked.clone()) },
        ],
        from_earlier: |mut file| {
            if file["schema_version"] == 1 {
                file["schema_version"] = json!(2);
                file["beds"] = file["plots"].take();
                file.as_object_mut().unwrap().remove("plots");
            }
            file
        },
    };

    fn read(file: Value) -> Option<Entries> {
        Entries::read(&GARDEN, &file)
    }

    fn told(entries: &Entries) -> Value {
        Value::Object(as_it_stands(&GARDEN, entries, Path::new(""), "").unwrap())
    }

    fn change(entries: &mut Entries, part: &str, changes: Value) -> Option<()> {
        entries.change(GARDEN.parts.iter().find(|known| known.name == part).unwrap(), changes.as_object().unwrap())
    }

    /// The file but for the time.
    fn saved(entries: &Entries) -> Value {
        let mut file = entries.file(&GARDEN, "today");
        assert_eq!(file.as_object_mut().unwrap().remove("updated_at"), Some(json!("today")));
        file
    }

    #[test]
    fn one_entry_that_does_not_read_costs_nobody_the_others_and_goes_back_into_the_file() {
        let file = json!({
            "schema_version": 2, "updated_at": "2026-12-25T00:00:00Z", "owner": ["Mia", "Ben"],
            "beds": { "north": { "a": "rose", "b": 7 }, "south": "flooded", "west": { "c": { "graft": "lily" } } },
            "locked": { "north": true, "?": true, "south": 1 },
            "bees": ["Mia"],
        });
        let mut entries = read(file.clone()).unwrap();
        let shown = json!({ "owner": null, "beds": { "north": { "a": "rose" } }, "locked": { "north": true }, "left_out": 7 });
        assert_eq!(told(&entries), shown);
        let mut expected = file;
        expected.as_object_mut().unwrap().remove("updated_at");
        assert_eq!(saved(&entries), expected);
        // What is set in its place is there from now on.
        change(&mut entries, "beds", json!({ "north": { "b": " tulip " }, "south": { "d": "iris" } })).unwrap();
        change(&mut entries, "locked", json!({ "south": false, "north": null })).unwrap();
        expected["beds"]["north"]["b"] = json!("tulip");
        expected["beds"]["south"] = json!({ "d": "iris" });
        expected["locked"] = json!({ "?": true, "south": false });
        assert_eq!((saved(&entries), entries.left_out()), (expected, 4));
        entries.set(&["owner"], Some(json!("Mia")));
        assert_eq!((&saved(&entries)["owner"], entries.get(&["owner"])), (&json!("Mia"), Some(&json!("Mia"))));
    }

    #[test]
    fn a_change_sets_and_forgets_single_entries_and_nothing_else_is_one() {
        let mut entries = Entries::default();
        assert_eq!(saved(&entries), json!({ "schema_version": 2, "owner": null, "beds": {}, "locked": {} }));
        change(&mut entries, "beds", json!({ "north": { "a": "rose", "b": "lily" }, "south": { "c": "iris" } })).unwrap();
        change(&mut entries, "beds", json!({ "north": { "a": null, "z": null }, "south": { "c": null }, "west": {} })).unwrap();
        assert_eq!(told(&entries), json!({ "owner": null, "beds": { "north": { "b": "lily" } }, "locked": {} }));
        assert_eq!(entries.get(&["beds", "north", "b"]), Some(&json!("lily")));
        assert_eq!([entries.count(&["beds"]), entries.count(&["beds", "north"]), entries.count(&["beds", "south"])], [1, 1, 0]);
        for (part, bad) in [("beds", json!({ "north": { "a": 7 } })), ("beds", json!({ "north": "rose" })), ("beds", json!({ "north": null })), ("locked", json!({ "?": true }))] {
            assert_eq!(change(&mut entries, part, bad.clone()), None, "{bad}");
        }
    }

    #[test]
    fn what_the_player_changed_is_known_by_its_time_also_when_he_took_it_away_and_a_scan_leaves_it_alone() {
        let mut entries = read(json!({ "schema_version": 2, "owner": "Mia", "beds": { "north": { "a": "rose", "b": "lily" } } })).unwrap();
        change(&mut entries, "beds", json!({ "south": { "c": "iris" } })).unwrap();
        assert_eq!(saved(&entries).get("touched"), None, "a scan did that");
        entries.by_hand("noon", &["beds"]);
        change(&mut entries, "locked", json!({ "north": true })).unwrap();
        change(&mut entries, "beds", json!({ "north": { "a": null } })).unwrap();
        entries.by_hand("one", &["beds", "owner"]);
        entries.set(&["owner"], None);
        let touched = json!({ "beds": { "north": { "a": "noon" } }, "owner": "one" });
        assert_eq!(saved(&entries)["touched"], touched);
        let mut entries = read(saved(&entries)).unwrap();
        assert_eq!((Value::Object(entries.touched.clone()), entries.left_out()), (touched, 0));
        let beds = |entries: &Entries, found: Value| Value::Object(entries.untouched(&GARDEN.parts[1], found.as_object().unwrap().clone()));
        let found = json!({ "north": { "a": "tulip", "b": "tulip" }, "south": { "c": "tulip" } });
        assert_eq!(beds(&entries, found.clone()), json!({ "north": { "b": "tulip" }, "south": { "c": "tulip" } }));
        assert_eq!(beds(&entries, json!({ "north": 7 })), json!({ "north": 7 }), "no group, and still to be refused");
        // Touched before the scan began.
        entries.keep_touched(|at| at == "one");
        assert_eq!((beds(&entries, found.clone()), &saved(&entries)["touched"]), (found, &json!({ "owner": "one" })));
    }

    #[test]
    fn a_form_that_is_read_as_a_whole_refuses_a_file_for_one_entry_but_not_for_what_a_later_version_adds() {
        let strict = Form { whole: true, ..GARDEN };
        let read = |beds: Value| Entries::read(&strict, &json!({ "schema_version": 2, "owner": null, "beds": beds, "locked": {}, "bees": ["Mia"] }));
        assert_eq!(read(json!({ "north": { "a": "rose" } })).unwrap().left_out(), 1);
        assert!(read(json!({ "north": { "a": "rose", "b": 7 } })).is_none());
        assert!(Entries::read(&strict, &json!({ "schema_version": 2, "owner": null, "locked": {} })).is_none(), "the beds are missing");
    }

    #[test]
    fn a_file_of_another_form_is_refused_and_one_of_an_earlier_version_is_read() {
        for other in [json!({ "schema_version": 3, "beds": {} }), json!({ "beds": {} }), json!({ "schema_version": 2, "beds": [] }), json!([]), json!("roses")] {
            assert!(read(other.clone()).is_none(), "{other}");
        }
        let entries = read(json!({ "schema_version": 1, "plots": { "north": { "a": "rose" } } })).unwrap();
        assert_eq!(saved(&entries), json!({ "schema_version": 2, "owner": null, "beds": { "north": { "a": "rose" } }, "locked": {} }));
    }
}

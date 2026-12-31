//! One tab of the backpack: how many of each thing on it a scan (扫描背包) read or the player typed in.
//!
//! The same rules as for the `ingredients`, which are not in here even when the tab shows them, with one
//! place to look: the tab itself. A tab nobody scanned has only what was typed in and says nothing about
//! the rest.
//!
//! Two tabs can show one thing, and it is the same thing all the same. How many there are is then for
//! `which_tab_counts` to say, and for nobody else.
use std::collections::{BTreeMap, BTreeSet};

use serde_json::{json, Map, Value};

use super::given::{self, Gifts};
use super::number::{which_tab_counts, Level, Number, Shown, Summary, Touched, MAX_COUNT};
use crate::materials::{valid_material_id, Material, MATERIALS};

const MAX_ITEMS: usize = 4096;

/// By name (`materials::tabs`); one that is missing was never scanned, and nothing was typed in there.
pub(super) type Tabs = BTreeMap<&'static str, Tab>;

/// Everything that some tab has a number of, or shows without one. Of two tabs that have it, both name it.
pub(super) fn things(tabs: &Tabs) -> impl Iterator<Item = &String> {
    tabs.values().flat_map(|tab| tab.numbers.keys())
}

/// How many there are of a thing that is no ingredient, and the tab that says so.
pub(super) fn number_of<'a>(tabs: &'a Tabs, id: &str) -> Option<(&'static str, &'a Number)> {
    let home = MATERIALS.get(id).and_then(Material::tab);
    // A clean look at the tab that shows all of its kind did not show it: whatever another tab said before is over.
    let gone = home.and_then(|home| tabs.get(home)).filter(|tab| tab.whole() && !tab.numbers.contains_key(id));
    let shown = tabs.iter().filter_map(|(name, tab)| Some((*name, tab.numbers.get(id)?)));
    let shown = shown.filter(|(_, number)| gone.is_none_or(|gone| number.at.as_ref() >= Some(&gone.at)));
    which_tab_counts(shown.map(|(name, number)| Shown { tab: (name, number), number, home: home == Some(name) }))
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct Tab {
    /// By the handbook's id. Another tab may have another number of the same thing, so nobody else sees this one (`number_of`).
    numbers: BTreeMap<String, Number>,
    /// Cells that nobody recognized when it was scanned; `None` when it never was.
    unknown: Option<u64>,
    /// The list was seen from its top to its end when it was scanned.
    to_its_end: bool,
    /// When it was scanned, else when something was typed in first.
    at: String,
    /// What this version does not understand, by the field it stands in: an entry of a table that makes no sense, or all of
    /// a field that a later version has put there. It stays in the file until something takes its place.
    left: Map<String, Value>,
}

const TABLES: [&str; 4] = ["items", "carried", "edited", "read_at"];
const FIELDS: [&str; 5] = ["unknown", "whole", "source", "updated_at", "carried_at"];

impl Tab {
    pub(super) fn typed_first(at: &str) -> Self {
        Self { numbers: BTreeMap::new(), unknown: None, to_its_end: true, at: at.to_string(), left: Map::new() }
    }

    /// The tab after a scan that read `found`. A thing counted `before` and not seen now may still be there as long as there
    /// are cells that were not recognized, or the list was not seen `to_its_end`: its number is then an old one. Of those at
    /// most `MAX_ITEMS` stay, the newer ones first: with more, the whole tab would read as broken.
    pub(super) fn scanned(
        before: Option<Self>,
        found: BTreeMap<String, Option<u64>>,
        unknown: u64,
        to_its_end: bool,
        at: &str,
    ) -> Self {
        let mut numbers: BTreeMap<String, Number> =
            found.into_iter().map(|(id, count)| (id, Number::read(count, at))).collect();
        let before = before.filter(|_| unknown > 0 || !to_its_end).map_or_else(BTreeMap::new, |tab| tab.numbers);
        let (old, stood): (Vec<_>, Vec<_>) = before.into_iter().partition(|(_, number)| number.old);
        let unseen = stood.into_iter().chain(old).filter(|(id, number)| number.count != Some(0) && !numbers.contains_key(id));
        let kept: Vec<_> = unseen.take(MAX_ITEMS).collect();
        numbers.extend(kept.into_iter().map(|(id, number)| (id, number.into_old())));
        Self { numbers, unknown: Some(unknown), to_its_end, at: at.to_string(), left: Map::new() }
    }

    pub(super) fn put(&mut self, id: &str, number: Number) {
        self.numbers.insert(id.to_string(), number);
        for table in self.left.values_mut().filter_map(Value::as_object_mut) {
            table.remove(id);
        }
    }

    /// Nothing is recorded of it from then on. Returns whether anything was.
    pub(super) fn forget(&mut self, id: &str) -> bool {
        self.numbers.remove(id).is_some()
    }

    /// Give so many of a thing to `who` (`Number::give`). Returns whether any went. One that was read counts as typed in from then on, so
    /// that it is recorded also when nothing is left of it.
    pub(super) fn give(&mut self, who: &str, id: &str, units: u64, at: &str) -> bool {
        let Some(mut number) = self.numbers.get(id).filter(|number| !number.old).cloned() else {
            return false;
        };
        if number.give(who, units) == 0 {
            return false;
        }
        if number.count.is_some() && !number.typed {
            number = Number { typed: true, at: Some(at.to_string()), ..number };
        }
        self.put(id, number);
        true
    }

    /// Do this to every number. Returns those it changed: of which things, and that they stand (`Touched`).
    pub(super) fn each(&mut self, change: impl Fn(&mut Number) -> bool) -> Touched {
        let changed = self.numbers.iter_mut().filter_map(|(id, number)| change(number).then_some((id, number.old)));
        changed.map(|(id, old)| (id.clone(), if old { BTreeSet::new() } else { BTreeSet::from([0]) })).collect()
    }

    /// Cells whose entry does not read: nobody can say what is in them, as with one that was not recognized.
    fn unread_cells(&self) -> u64 {
        self.left.get("items").and_then(Value::as_object).map_or(0, |cells| cells.len() as u64)
    }

    /// What it did not show is not there.
    pub(super) fn whole(&self) -> bool {
        self.to_its_end && self.unknown == Some(0) && self.unread_cells() == 0
    }

    /// The last scan; `None` when it never was scanned.
    pub(super) fn last_look(&self) -> Option<Summary> {
        let unknown = self.unknown? + self.unread_cells();
        let mut summary = Summary { at: Some(self.at.clone()), unknown, whole: self.to_its_end, found: 0, unread: 0, old: 0 };
        for level in self.numbers.values().map(|number| Level::new(Some(number), false)) {
            summary.found += usize::from(level.count > 0 || level.unread);
            summary.unread += usize::from(level.unread);
            summary.old += usize::from(level.old.is_some());
        }
        Some(summary)
    }

    /// `{"items": {"<id>": n | null}, "unknown", "source", "updated_at"}`: null is a thing whose number could
    /// not be read. `"whole": false` is only there when the list was not seen to its end. `"carried"` has the old numbers, and `"carried_at"` when the oldest of them was read;
    /// `"edited"` the time of each number typed in, `"read_at"` that of the other old ones that are not from
    /// `carried_at`. A number that was typed in and is in neither table is 0. The source of a tab that was
    /// never scanned is `"manual"`. What gifts took is there as well (`given`).
    ///
    /// `None` when the tab makes no sense as a whole: then nobody knows what is on it until it is scanned again, and until
    /// then nothing else is written there. One entry that makes none costs only itself (`left`).
    pub(super) fn parse(section: &Value) -> Option<Self> {
        let at = section["updated_at"].as_str()?.to_string();
        let unknown = section["unknown"].as_u64().filter(|n| *n <= MAX_COUNT)?;
        let mut left = section.as_object()?.clone();
        left.retain(|name, _| !TABLES.iter().chain(&FIELDS).chain(&given::FIELDS).any(|known| known == name));
        let mut table = |name: &str, reads: fn(&Value) -> bool| {
            let entries = section.get(name).map_or(Some(Map::new()), |table| table.as_object().cloned())?;
            let entries = entries.into_iter();
            let (entries, others): (Map<_, _>, Map<_, _>) = entries.partition(|(id, value)| valid_material_id(id) && reads(value));
            if !others.is_empty() {
                left.insert(name.to_string(), Value::Object(others));
            }
            Some(entries).filter(|entries| entries.len() <= MAX_ITEMS)
        };
        let is_count = |count: &Value| count.is_null() || count.as_u64().is_some_and(|n| (1..=MAX_COUNT).contains(&n));
        let (edited, read_at) = (table("edited", Value::is_string)?, table("read_at", Value::is_string)?);
        let (carried, items) = (table("carried", is_count)?, section.get("items").and_then(|_| table("items", is_count))?);
        let mut numbers = BTreeMap::new();
        for (id, _) in &edited {
            numbers.insert(id.clone(), Number::typed(0, ""));
        }
        let carried_at = if section.get("carried").is_some() { section["carried_at"].as_str()? } else { "" };
        for (table, old, usual) in [(carried, true, carried_at), (items, false, at.as_str())] {
            for (id, count) in table {
                let typed = edited.contains_key(&id);
                let at = read_at.get(&id).filter(|_| old).and_then(Value::as_str).unwrap_or(usual);
                numbers.insert(id, Number { typed, old, ..Number::read(count.as_u64(), at) });
            }
        }
        for (id, number) in &mut numbers {
            if let Some(at) = edited.get(id).and_then(Value::as_str) {
                number.at = Some(at.to_string());
            }
        }
        let gifts = Gifts::of(section);
        for (id, number) in &mut numbers {
            match number.count {
                Some(_) => number.given = gifts.of_count(id, 0),
                None => (number.given, number.used) = (gifts.unread(id).given, gifts.unread(id).used),
            }
        }
        let unknown = (section["source"] != "manual").then_some(unknown);
        let to_its_end = section.get("whole") != Some(&json!(false));
        Some(Self { numbers, unknown, to_its_end, at, left })
    }

    pub(super) fn section(&self) -> Value {
        let source = if self.unknown.is_some() { "scan" } else { "manual" };
        let old = self.numbers.values().filter(|number| number.old);
        let carried_at = old.filter_map(|number| number.at.as_ref()).min();
        let mut section = json!({
            "items": {}, "unknown": self.unknown.unwrap_or(0), "source": source, "updated_at": self.at,
        });
        if !self.to_its_end {
            section["whole"] = json!(false);
        }
        for (id, number) in &self.numbers {
            if number.old {
                section["carried"][id] = json!(number.count);
                section["carried_at"] = json!(carried_at);
            } else if number.count != Some(0) {
                section["items"][id] = json!(number.count);
            }
            if number.typed {
                section["edited"][id] = json!(number.at);
            } else if number.old && number.at.as_ref() != carried_at {
                section["read_at"][id] = json!(number.at);
            }
        }
        let mut gifts = Gifts::default();
        for (id, number) in &self.numbers {
            match number.count {
                Some(_) => gifts.note(id, &[Some(number)], None),
                None => gifts.note(id, &[], Some(number)),
            }
        }
        gifts.write(&mut section);
        for (name, field) in &self.left {
            match field.as_object().filter(|_| TABLES.contains(&name.as_str())) {
                Some(entries) => entries.iter().for_each(|(id, entry)| section[name][id] = entry.clone()),
                None => section[name] = field.clone(),
            }
        }
        section
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_a_list_did_not_show_before_its_end_was_seen_is_not_gone() {
        let first = Tab::scanned(None, BTreeMap::from([("1".into(), Some(5))]), 0, true, "2026-01-01T00:00:00Z");
        let part = Tab::scanned(Some(first), BTreeMap::from([("2".into(), Some(3))]), 0, false, "2026-01-02T00:00:00Z");
        let section = part.section();
        assert_eq!((&section["whole"], &section["unknown"], &section["carried"]), (&json!(false), &json!(0), &json!({ "1": 5 })));
        assert!(!part.whole() && !part.last_look().unwrap().whole);
        assert_eq!(Tab::parse(&section), Some(part.clone()));
        let whole = Tab::scanned(Some(part), BTreeMap::from([("2".into(), Some(3))]), 0, true, "2026-01-03T00:00:00Z");
        assert_eq!((whole.whole(), whole.section().get("whole"), whole.section().get("carried")), (true, None, None));
    }

    #[test]
    fn no_more_is_carried_than_a_section_may_hold() {
        let items = |from: usize, to: usize| (from..to).map(|id| (id.to_string(), json!(1))).collect::<Map<_, _>>();
        let previous = json!({
            "items": items(1, 3001), "updated_at": "2026-01-02T00:00:00Z", "unknown": 1,
            "carried": items(3001, 6001), "carried_at": "2026-01-01T00:00:00Z",
        });
        let previous = Tab::parse(&previous);
        assert!(previous.is_some());
        let tab = Tab::scanned(previous, BTreeMap::new(), 1, true, "2026-01-03T00:00:00Z");
        let kept = tab.section()["carried"].clone();
        assert_eq!(kept.as_object().unwrap().len(), MAX_ITEMS);
        assert_eq!(Tab::parse(&tab.section()), Some(tab));
        assert!((1..3001).all(|id| kept.get(id.to_string()).is_some()), "the newer ones first");
    }

    #[test]
    fn what_is_written_reads_the_same() {
        let first = Tab::scanned(None, BTreeMap::from([("1".into(), Some(5)), ("2".into(), None), ("3".into(), Some(1))]), 2, true, "2026-01-01T00:00:00Z");
        let mut second = Tab::scanned(Some(first), BTreeMap::from([("3".into(), Some(4))]), 1, true, "2026-01-02T00:00:00Z");
        second.put("4", Number::typed(0, "2026-01-03T00:00:00Z"));
        second.put("5", Number::typed(7, "2026-01-03T00:00:00Z"));
        let mut third = Tab::scanned(Some(second), BTreeMap::new(), 1, true, "2026-01-04T00:00:00Z");
        third.put("6", Number::typed(2, "2026-01-05T00:00:00Z"));
        let mut typed = Tab::typed_first("2026-01-06T00:00:00Z");
        typed.put("1", Number::typed(3, "2026-01-07T00:00:00Z"));
        for tab in [third, typed] {
            assert_eq!(Tab::parse(&tab.section()), Some(tab));
        }
    }

    #[test]
    fn what_gifts_took_is_written_down_with_the_numbers_and_costs_none_when_it_makes_no_sense() {
        let mut tab = Tab::scanned(None, BTreeMap::from([("1".into(), Some(5)), ("2".into(), None), ("3".into(), Some(1))]), 0, true, "2026-01-01T00:00:00Z");
        let mut give = |id: &str, units: u64| tab.give("tika", id, units, "2026-01-08T00:00:00Z");
        assert_eq!([give("1", 2), give("2", 1), give("3", 4), give("4", 1)], [true, true, true, false]);
        let section = tab.section();
        assert_eq!((&section["items"], &section["used"]), (&json!({ "1": 3, "2": null }), &json!({ "2": 1 })));
        assert_eq!(section["given"], json!({
            "1": { "tika": { "counts": [2], "unread": 0 } }, "2": { "tika": { "counts": [], "unread": 1 } }, "3": { "tika": { "counts": [1], "unread": 0 } },
        }));
        assert_eq!(Tab::parse(&section), Some(tab));
        for nonsense in [json!({ "given": { "1": 1 }, "used": 3 }), json!({ "given": { "1": { "tika": { "counts": [-1], "unread": 0 } } } })] {
            let mut damaged = section.clone();
            damaged.as_object_mut().unwrap().extend(nonsense.as_object().unwrap().clone());
            let number = Tab::parse(&damaged).unwrap().numbers.remove("1").unwrap();
            assert_eq!((number.count, number.given.len()), (Some(3), 0), "{nonsense}");
        }
    }

    #[test]
    fn one_entry_that_makes_no_sense_costs_only_itself_and_stays_in_the_file() {
        let section = json!({
            "items": { "1": 5, "2": "many", "x": 1 }, "unknown": 0, "source": "scan", "updated_at": "2026-01-01T00:00:00Z",
            "edited": { "1": 3 }, "shelf": "a later version knows",
        });
        let mut tab = Tab::parse(&section).unwrap();
        assert_eq!((tab.numbers["1"].count, tab.whole()), (Some(5), false), "nobody can say what the other two are");
        assert_eq!(tab.last_look().unwrap().unknown, 2);
        assert_eq!(tab.section(), section);
        tab.put("2", Number::typed(7, "2026-01-02T00:00:00Z"));
        let typed = tab.section();
        assert_eq!((&typed["items"], &typed["shelf"]), (&json!({ "1": 5, "2": 7, "x": 1 }), &section["shelf"]));
        // What a new scan found is all there is.
        let scanned = Tab::scanned(Some(tab), BTreeMap::new(), 0, true, "2026-01-03T00:00:00Z").section();
        assert_eq!(scanned, json!({ "items": {}, "unknown": 0, "source": "scan", "updated_at": "2026-01-03T00:00:00Z" }));
        for broken in [json!({}), json!({ "items": [], "unknown": 0, "updated_at": "" }), json!({ "unknown": 0, "updated_at": "" })] {
            assert_eq!(Tab::parse(&broken), None, "{broken}");
        }
    }
}

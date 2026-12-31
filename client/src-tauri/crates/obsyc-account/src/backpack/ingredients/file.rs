//! The section of a backpack that has the ingredients, for this and every other version.
use std::collections::{BTreeMap, BTreeSet};

use serde_json::{json, Map, Value};

use super::super::given::Gifts;
use super::{Ingredients, Look, Number, MAX_COUNT, MAX_STARS};
use crate::materials::{valid_material_id, MAX_MATERIALS, STOVE};

/// Background rank of an ingredient stack: 0 white, 1 blue, 2 purple, 3 gold.
const MAX_RANK: u64 = 3;
const MAX_NAME_CHARS: usize = 32;

type Counts = BTreeMap<String, Vec<u64>>;
type Times = BTreeMap<String, Vec<Option<String>>>;

impl Look {
    fn parse(value: &Value) -> Option<Self> {
        Some(Self {
            place: value["place"].as_str()?.to_string(),
            at: value["at"].as_str().map(str::to_string),
            whole: value["whole"].as_bool()?,
        })
    }

    /// What a section without looks says: the list at the stove was the last to be looked at, when the section was
    /// last changed, and seen whole unless the section is partial.
    fn unsaid(at: Option<String>, partial: bool) -> Self {
        Self { place: STOVE.to_string(), at, whole: !partial }
    }
}

impl Ingredients {
    /// The section, written by any version; `None` when it makes no sense.
    ///
    /// `{"items": {"<material id>": [count per star level]}, "source", "updated_at"}`, and only when they
    /// say something:
    /// - `"unresolved"`, stacks seen but not fully read (`clean_unresolved`);
    /// - `"coverage": "partial"`, `"unread_levels"` (`{"<material id>": [star level]}`, whose zeros in `items`
    ///   are placeholders), `"carried"` (old numbers, shaped like `items`) and `"carried_at"` (when the
    ///   oldest of them was read): the conclusions a version goes by that knows no looks;
    /// - `"looks": [{"place", "at", "whole"}]`, the oldest first (`Look::unsaid`);
    /// - `"read_at"` and `"edited"`, `{"<material id>": [time per star level | null]}`, of the numbers that are
    ///   not from the last look at their place or, of the old ones, from `carried_at`;
    /// - what gifts took (`given`).
    pub(in crate::backpack) fn parse(section: &Value) -> Option<Self> {
        let said = |name: &str| section.get(name).filter(|said| !said.is_null());
        let rows = |name: &str| match said(name) {
            Some(rows) => rows.as_array().filter(|rows| rows.len() <= MAX_MATERIALS).map(|rows| Some(rows.as_slice())),
            None => Some(None),
        };
        let partial = match said("coverage").map(Value::as_str) {
            None | Some(Some("full")) => false,
            Some(Some("partial")) => true,
            _ => return None,
        };
        let updated_at = section["updated_at"].as_str().map(str::to_string);
        let mut found = Self {
            stacks: rows("unresolved")?.unwrap_or_default().iter().map(clean_unresolved).collect::<Option<_>>()?,
            looks: match rows("looks")? {
                Some(looks) => looks.iter().map(Look::parse).collect::<Option<_>>()?,
                None => vec![Look::unsaid(updated_at.clone(), partial)],
            },
            by_hand: section["source"] != "scan",
            updated_at,
            numbers: BTreeMap::new(),
            uncounted: BTreeMap::new(),
        };
        let table = |name: &str| said(name).filter(|_| partial);
        let items = clean_counts(section.get("items")?)?;
        let unread = table("unread_levels").map_or_else(|| Some(Counts::new()), |table| clean_unread_levels(table, &items))?;
        let carried = table("carried").map_or_else(|| Some(Counts::new()), clean_counts)?;
        let times = |name: &str| said(name).map_or_else(|| Some(Times::new()), clean_times);
        let (read_at, edited) = (times("read_at")?, times("edited")?);
        let gifts = Gifts::of(section);
        let number = |id: &str, level: usize, count: u64, usual: Option<&str>| {
            let own = |times: &Times| times.get(id)?.get(level)?.clone();
            let typed = own(&edited);
            let at = typed.clone().or_else(|| own(&read_at)).or_else(|| usual.map(str::to_string));
            Number { at, typed: typed.is_some(), given: gifts.of_count(id, level), ..Number::read(Some(count), "") }
        };
        for (id, counts) in items {
            let usual = found.usual_time(&id);
            let is_unread = |level: usize| unread.get(&id).is_some_and(|stars| stars.contains(&(level as u64 + 1)));
            let levels = counts.into_iter().enumerate();
            let numbers = levels.map(|(level, count)| (!is_unread(level)).then(|| number(&id, level, count, usual)));
            let numbers = numbers.collect();
            found.put(id, numbers);
        }
        for (id, counts) in carried {
            let numbers = found.numbers.entry(id.clone()).or_insert_with(|| vec![None; counts.len()]);
            if numbers.len() == counts.len() {
                for (level, count) in counts.into_iter().enumerate().filter(|(_, count)| *count > 0) {
                    if numbers[level].as_ref().is_none_or(|stands| stands.count == Some(0)) {
                        numbers[level] = Some(number(&id, level, count, section["carried_at"].as_str()).into_old());
                    }
                }
            }
        }
        found.numbers.retain(|_, numbers| numbers.iter().any(Option::is_some));
        found.uncounted = gifts.used().map(|id| (id.clone(), gifts.unread(id))).collect();
        found.drop_uncounted();
        Some(found)
    }

    /// What `parse` reads.
    pub(in crate::backpack) fn section(&self) -> Value {
        let partial = !self.complete();
        let old = self.numbers.values().flatten().flatten().filter(|number| number.old);
        let carried_at = old.filter_map(|number| number.at.as_deref()).min();
        let counts = |old: bool| {
            self.table(|_, numbers| {
                let count = |number: &Option<Number>| number.as_ref().filter(|number| number.old == old)?.count;
                let any = numbers.iter().flatten().any(|number| number.old == old);
                any.then(|| numbers.iter().map(|number| json!(count(number).unwrap_or(0))).collect())
            })
        };
        let unread = self.table(|_, numbers| {
            let stands = numbers.iter().flatten().any(|number| !number.old);
            let unread = (1..).zip(numbers).filter(|(_, number)| number.is_none()).map(|(star, _): (u64, _)| json!(star));
            Some(unread.collect()).filter(|unread: &Vec<Value>| stands && !unread.is_empty())
        });
        let times = |typed: bool| {
            self.table(|id, numbers| {
                let own = |number: &Option<Number>| {
                    let number = number.as_ref().filter(|number| number.typed == typed)?;
                    let usual = if number.old { carried_at } else { self.usual_time(id) };
                    number.at.clone().filter(|at| typed || Some(at.as_str()) != usual)
                };
                let times: Vec<Option<String>> = numbers.iter().map(own).collect();
                times.iter().any(Option::is_some).then(|| times.into_iter().map(|at| json!(at)).collect())
            })
        };
        let mut section = json!({
            "items": counts(false), "source": if self.by_hand { "manual" } else { "scan" }, "updated_at": self.updated_at,
        });
        for (name, table) in [("unread_levels", unread), ("carried", counts(true)), ("read_at", times(false)), ("edited", times(true))] {
            if !table.is_empty() {
                section[name] = Value::Object(table);
            }
        }
        if section.get("carried").is_some() {
            section["carried_at"] = json!(carried_at);
        }
        if !self.stacks.is_empty() {
            section["unresolved"] = json!(self.stacks);
        }
        if partial {
            section["coverage"] = json!("partial");
        }
        if self.looks != [Look::unsaid(self.updated_at.clone(), partial)] {
            let look = |look: &Look| json!({ "place": look.place, "at": look.at, "whole": look.whole });
            section["looks"] = self.looks.iter().map(look).collect();
        }
        let mut gifts = Gifts::default();
        for id in self.numbers.keys().chain(self.uncounted.keys()) {
            let numbers = self.numbers.get(id).into_iter().flatten().map(Option::as_ref);
            gifts.note(id, &numbers.collect::<Vec<_>>(), self.uncounted.get(id));
        }
        gifts.write(&mut section);
        section
    }

    /// A row for every ingredient that `row` says something about.
    fn table(&self, row: impl Fn(&str, &[Option<Number>]) -> Option<Vec<Value>>) -> Map<String, Value> {
        self.numbers.iter().filter_map(|(id, numbers)| Some((id.clone(), json!(row(id, numbers)?)))).collect()
    }
}

fn valid_counts(value: &Value) -> Option<Vec<u64>> {
    let counts = value.as_array().filter(|c| (1..=MAX_STARS).contains(&c.len()))?;
    counts.iter().map(|c| c.as_u64().filter(|n| *n <= MAX_COUNT)).collect()
}

/// Counts per material: `{"<material id>": [count per star]}`; materials without star levels
/// have a single count.
pub(super) fn clean_counts(value: &Value) -> Option<Counts> {
    let items = value.as_object().filter(|items| items.len() <= MAX_MATERIALS)?;
    let row = |(id, counts): (&String, &Value)| Some((id.clone(), valid_counts(counts).filter(|_| valid_material_id(id))?));
    items.iter().map(row).collect()
}

fn clean_times(value: &Value) -> Option<Times> {
    let time = |value: &Value| (value.is_null() || value.is_string()).then(|| value.as_str().map(str::to_string));
    let row = |(id, times): (&String, &Value)| Some((id.clone(), times.as_array()?.iter().map(time).collect::<Option<_>>()?));
    value.as_object()?.iter().map(row).collect()
}

/// Star levels nobody looked at: `{"<material id>": [star level]}`. Their counts in `items` are 0.
fn clean_unread_levels(value: &Value, items: &Counts) -> Option<Counts> {
    let levels = clean_counts(value)?;
    let valid = |(id, stars): (&String, &Vec<u64>)| {
        let counts = items.get(id).filter(|counts| counts.len() == MAX_STARS);
        let is_placeholder = |star: &u64| counts.and_then(|counts| counts.get((*star as usize).checked_sub(1)?)) == Some(&0);
        stars.iter().collect::<BTreeSet<_>>().len() == stars.len() && stars.iter().all(is_placeholder)
    };
    levels.iter().all(valid).then_some(levels)
}

/// A stack the scan saw but did not fully read: `{"rank": 0-3|null, "stars": 0-3, "count": n|null}`,
/// plus `"material"` when the ingredient was named but its count not read, or `"name"` when the
/// name has no material id. A null rank is a slot where no stack was found at all. Anything but
/// an object is refused: every field is optional, so it would otherwise read as a missed slot.
pub(super) fn clean_unresolved(value: &Value) -> Option<Value> {
    let value = value.as_object()?;
    let number = |name: &str, most: u64| match value.get(name) {
        None | Some(Value::Null) => Some(None),
        Some(number) => Some(Some(number.as_u64().filter(|n| *n <= most)?)),
    };
    let mut clean = json!({
        "rank": number("rank", MAX_RANK)?,
        "stars": number("stars", MAX_STARS as u64)?.unwrap_or(0),
        "count": number("count", MAX_COUNT)?,
    });
    if let Some(material) = value.get("material").filter(|m| !m.is_null()) {
        let material = material.as_str().filter(|id| valid_material_id(id))?;
        clean["material"] = json!(material);
    }
    if let Some(at) = value.get("at").and_then(Value::as_str) {
        clean["at"] = json!(at);
    }
    if let Some(name) = value.get("name").filter(|n| !n.is_null()) {
        let name = name.as_str().filter(|n| {
            !n.is_empty() && n.chars().count() <= MAX_NAME_CHARS && !n.chars().any(char::is_control)
        })?;
        clean["name"] = json!(name);
    }
    Some(clean)
}

/// Counts entered for one material: one without star levels, else one for each and at least one of them;
/// `None` for a level that was not touched.
pub(super) fn entered_counts(value: &Value) -> Option<Vec<Option<u64>>> {
    let levels = value.as_array().filter(|levels| [1, MAX_STARS].contains(&levels.len()))?;
    let count = |level: &Value| match level {
        Value::Null => Some(None),
        count => count.as_u64().filter(|n| *n <= MAX_COUNT).map(Some),
    };
    let levels: Option<Vec<Option<u64>>> = levels.iter().map(count).collect();
    levels.filter(|levels| levels.iter().any(Option::is_some))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_section_that_makes_no_sense_is_refused() {
        let unread = |stars: Value| json!({ "items": { "41002": [34, 0, 0] }, "coverage": "partial", "unread_levels": { "41002": stars } });
        assert!(Ingredients::parse(&unread(json!([2, 3]))).is_some());
        for invalid in [
            unread(json!([1])),
            unread(json!([0])),
            unread(json!([2, 2])),
            unread(json!([4])),
            json!({ "items": {}, "looks": {} }),
            json!({ "items": {}, "looks": [{ "place": "stove", "at": null }] }),
            json!({ "items": {}, "looks": ["stove"] }),
            json!({ "items": {}, "read_at": 3 }),
            json!({ "items": {}, "edited": { "41002": [3] } }),
            json!({ "items": { "41001": [1, 2, 3, 4] } }),
            json!({ "items": { "fish": [1] } }),
            json!({ "items": {}, "coverage": "most" }),
            json!({ "items": {}, "coverage": "partial", "carried": { "x": [1] } }),
            json!({ "items": {}, "unresolved": {} }),
            json!({ "items": {}, "unresolved": [123] }),
            json!({ "items": {}, "unresolved": [null] }),
            json!({ "items": {}, "unresolved": [[0, 0, null]] }),
            json!({ "items": {}, "unresolved": [{ "rank": 4, "stars": 0 }] }),
            json!({ "items": {}, "unresolved": [{ "rank": 0, "stars": 4 }] }),
            json!({ "items": {}, "unresolved": [{ "rank": 0, "material": "fish" }] }),
            json!({ "items": {}, "unresolved": [{ "rank": 0, "name": "" }] }),
        ] {
            assert!(Ingredients::parse(&invalid).is_none(), "{invalid}");
        }
    }

    #[test]
    fn what_an_earlier_version_wrote_is_written_the_same() {
        let complete = json!({ "items": { "41001": [1, 2, 3] }, "source": "scan", "updated_at": "2026-12-01T08:00:00Z" });
        let partial = json!({
            "items": { "41001": [0, 4, 0] }, "source": "scan", "updated_at": "2026-12-02T08:00:00Z", "coverage": "partial",
            "unresolved": [
                { "rank": 1, "stars": 2, "count": null },
                { "rank": null, "stars": 0, "count": null },
                { "rank": 0, "stars": 3, "count": null, "material": "41001" },
                { "rank": 2, "stars": 0, "count": 5, "name": "怪鱼" },
            ],
            "carried": { "41001": [3, 0, 1], "30161": [12] }, "carried_at": "2026-12-01T08:00:00Z",
        });
        for section in [complete, partial] {
            assert_eq!(Ingredients::parse(&section).unwrap().section(), section);
        }
        // Old numbers mean nothing in a complete list.
        let full = json!({ "items": {}, "source": "scan", "updated_at": null, "coverage": "full", "carried": { "30161": [1] } });
        assert_eq!(Ingredients::parse(&full).unwrap().section(), json!({ "items": {}, "source": "scan", "updated_at": null }));
    }
}

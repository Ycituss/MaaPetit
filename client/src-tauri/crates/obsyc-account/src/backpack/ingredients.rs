//! What an account has of each ingredient, and how sure that is.
//!
//! Recorded is what was seen and typed in: a number for each star level, when that was, and for
//! every place that shows all of a category of ingredients (`materials::PLACES`) when somebody last
//! looked there and whether anything stayed open. What follows from it is worked out here when
//! somebody asks. The last look at its place decides:
//!
//! - a number read or typed in since that look stands;
//! - what a look that left nothing open did not show is not there;
//! - after a look that left something open, what it did not show is an old number, or not known.
//!
//! Looks are kept in their order, and old numbers apart from those that stand, so nothing depends
//! on the computer's clock: the times only say how old a number is. There is one exception. Within
//! the few minutes of one look, what was typed in, given away or taken off the list while it was under way
//! is newer than what it read, and stands (`Touched`).
//!
//! What a look makes of the numbers is said here alone. The agent changes them for what cooking reads in a slot and what it
//! uses up, and works out what follows from them as well (`shared/inventory.py`): both read the cases in
//! `tests/fixtures/cooking/inventory_events.json`. A client is told what follows (`View`) and decides
//! nothing. How it is written down is in `file`; it is one part of the `inventory`.
use std::collections::{BTreeMap, BTreeSet};

use serde::Serialize;
use serde_json::{json, Map, Value};

use super::number::{which_tab_counts, Level, Number, Shown, Summary, Touched, MAX_COUNT};
use crate::materials::{valid_material_id, Material, MATERIALS, MAX_MATERIALS, PLACES, STOVE};

mod file;

const MAX_STARS: usize = 3;

#[derive(Serialize)]
pub(super) struct Item {
    /// One for each star level, the lowest first; one for a thing without.
    pub levels: Vec<Level>,
    /// A stack of it was seen whose stars nobody could read: there may be more at any level.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub starless: bool,
    /// Of what nobody could count some was given away: nobody knows whether there still is any.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub given: bool,
}

/// What a client is told. A material that is neither in `items` nor in `unknown` is not there.
#[derive(Serialize)]
pub(super) struct View {
    /// By id, everything there is a number of or that was seen.
    pub items: BTreeMap<String, Item>,
    /// What may be there all the same, also what is no ingredient: the star levels, 0 for a material without.
    pub unknown: BTreeMap<String, Vec<usize>>,
    /// The stacks at the stove that nobody recognized, and how many could not be read in all.
    unrecognized: Vec<Value>,
    unread_stacks: usize,
    /// The last look at every ingredient left nothing open.
    complete: bool,
    /// How the ingredients were changed last, `"scan"` or `"manual"`, and when.
    source: &'static str,
    updated_at: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
struct Look {
    place: String,
    at: Option<String>,
    /// Nothing stayed open: what this look did not show is not there.
    whole: bool,
}

/// All there is of the ingredient can be seen at the place. The stove lists whatever can be in the inventory.
fn shown_at(place: &str, id: &str) -> bool {
    place == STOVE || MATERIALS.get(id).is_some_and(|material| material.shown_at(place))
}

impl Look {
    fn shows(&self, id: &str) -> bool {
        shown_at(&self.place, id)
    }
}

/// What a scan read of one ingredient.
#[derive(Clone, Default)]
pub(super) struct Reading {
    /// A number for each star level; empty when no stack of it could be read.
    pub counts: Vec<u64>,
    /// The stacks that could not, as in `Ingredients`.
    pub stacks: Vec<Value>,
}

impl Reading {
    /// How many there are in all; `None` when a stack could not be read.
    pub(super) fn total(&self) -> Option<u64> {
        self.stacks.is_empty().then(|| self.counts.iter().sum())
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct Ingredients {
    /// By material id, one for each star level; `None` is not known.
    numbers: BTreeMap<String, Vec<Option<Number>>>,
    /// Seen but not read: `{"rank", "stars", "count"}`, with `"material"` when it was recognized, and `"at"` where no
    /// look says when that was.
    stacks: Vec<Value>,
    /// The stacks of an ingredient as one number that nobody could read, as long as they are there and some of it was given away.
    uncounted: BTreeMap<String, Number>,
    /// The last one at each place, the oldest first.
    looks: Vec<Look>,
    /// What changed it last, and when.
    by_hand: bool,
    updated_at: Option<String>,
}

/// What happened.
impl Ingredients {
    /// Somebody went through what `place` shows. `whole`: nothing stayed open.
    fn look(&mut self, place: &str, whole: bool, found: &BTreeMap<String, Reading>, at: &str) {
        let look = Look { place: place.to_string(), at: Some(at.to_string()), whole };
        let listed = self.numbers.keys().filter(|id| look.shows(id));
        let ids: BTreeSet<String> = listed.chain(found.keys()).cloned().collect();
        for id in ids {
            let counts = found.get(&id).map(|reading| &reading.counts).filter(|counts| !counts.is_empty());
            let mut before = self.numbers.remove(&id).unwrap_or_default();
            if let Some(counts) = counts.filter(|counts| counts.len() != before.len()) {
                before = vec![None; counts.len()];
            }
            let levels = before.into_iter().enumerate();
            self.put(id, levels.map(|(level, before)| after_look(before, counts.map(|counts| counts[level]), whole, at)).collect());
        }
        // What a look could not read says something only as long as it is the last one. Of a stack that it cannot
        // name only the stove's list says so much.
        self.stacks.retain(|stack| match stack["material"].as_str() {
            None => place != STOVE,
            Some(id) => !look.shows(id),
        });
        self.drop_uncounted();
        self.stacks.extend(found.values().flat_map(|reading| reading.stacks.iter().cloned()));
        self.looks.retain(|look| look.place != place);
        self.looks.push(look);
        self.drop_outdated_looks();
    }

    /// A look says nothing any more once all it showed was looked at again, and neither do the stacks
    /// that nobody recognized in it.
    fn drop_outdated_looks(&mut self) {
        let last: Vec<Look> = PLACES[STOVE].iter().filter_map(|category| self.last_look_at(category).cloned()).collect();
        self.looks.retain(|look| last.contains(look));
        if !self.looks.iter().any(|look| look.place == STOVE) {
            self.stacks.retain(|stack| stack["material"].is_string());
        }
    }

    /// What was given away of stacks says nothing any more when these are gone.
    fn drop_uncounted(&mut self) {
        let stacks = &self.stacks;
        self.uncounted.retain(|id, number| number.used > 0 && stacks.iter().any(|stack| stack["material"] == *id));
    }

    /// Put in what a scan read on some tabs of the backpack: the names of those that show all of a category,
    /// each with whether nothing stayed open there, and what was read, wherever it was. What was `touched` since the scan
    /// began stays as it is (`leave`).
    pub(super) fn scan(&mut self, tabs: &[(&str, bool)], mut found: BTreeMap<String, Reading>, touched: &Touched, at: &str) {
        let touched: Vec<_> = touched.iter().map(|(id, levels)| (id, levels, self.only(id))).collect();
        for (tab, whole) in tabs {
            let (here, elsewhere) = found.into_iter().partition(|(id, _)| shown_at(tab, id));
            found = elsewhere;
            self.look(tab, *whole, &here, at);
        }
        // Seen on a tab that shows only part of its category: that says how many there are, and nothing of others.
        // No look has the time of a stack there, so it keeps its own. The list has one row for an ingredient, whatever
        // tab it was read on, so what stands there is taken for the word of the tab that shows all of its category.
        for (id, reading) in found {
            let (recorded, read) = (self.in_one(&id), Number::read(reading.total(), at));
            let recorded = recorded.as_ref().map(|number| Shown { tab: false, number, home: true });
            if which_tab_counts(recorded.into_iter().chain([Shown { tab: true, number: &read, home: false }])) == Some(false) {
                continue;
            }
            self.remove(&id);
            self.stacks.extend(reading.stacks.into_iter().map(|mut stack| {
                stack["at"] = json!(at);
                stack
            }));
            self.put(id, reading.counts.into_iter().map(|count| Some(Number::read(Some(count), at))).collect());
        }
        for (id, levels, stood) in touched {
            self.leave(id, levels, stood);
        }
        self.by_hand = false;
        self.updated_at = Some(at.to_string());
    }

    /// Leave these star levels of an ingredient as they `stood`, with a stack there that nobody could count, whatever a scan has read there
    /// meanwhile. One that was taken off the list stays off it.
    fn leave(&mut self, id: &str, levels: &BTreeSet<usize>, stood: Self) {
        if stood.numbers.is_empty() && stood.stacks.is_empty() {
            return self.remove(id);
        }
        let size = stood.size(id);
        let mut numbers = self.numbers.get(id).cloned().unwrap_or_else(|| self.unlisted(id, size));
        if numbers.len() != size {
            if levels.len() < size {
                return; // the scan read another number of levels
            }
            numbers = vec![None; size];
        }
        for level in levels.iter().filter(|level| **level < size) {
            numbers[*level] = stood.numbers.get(id).and_then(|numbers| numbers[*level].clone());
        }
        self.numbers.remove(id);
        self.put(id.to_string(), numbers);
        self.close_levels(id, &(1..).take(size).filter(|star| !levels.contains(&(star - 1))).collect::<Vec<_>>());
        let was_there = |stack: &Value| stack["stars"].as_u64().is_none_or(|star| star == 0 || levels.contains(&(star as usize - 1)));
        let stacks: Vec<Value> = stood.stacks.into_iter().filter(was_there).collect();
        if !stacks.is_empty() {
            self.stacks.extend(stacks);
            self.uncounted.extend(stood.uncounted);
        }
    }

    /// Put in what a scan of the list at the stove read, in the form of a section: `items`, how many there are at each star level,
    /// and `unresolved`, the stacks that it could not read, some of them without a name.
    pub(super) fn scan_stove(&mut self, whole: bool, items: Map<String, Value>, unresolved: Vec<Value>, touched: &Touched, at: &str) -> Result<(), String> {
        let counts = file::clean_counts(&Value::Object(items));
        let stacks: Option<Vec<Value>> = unresolved.iter().map(file::clean_unresolved).collect();
        let (counts, stacks) = counts.zip(stacks.filter(|stacks| stacks.len() <= MAX_MATERIALS)).ok_or("库存扫描结果格式无效。")?;
        let mut found: BTreeMap<String, Reading> = counts.into_iter().map(|(id, counts)| (id, Reading { counts, stacks: Vec::new() })).collect();
        let (named, nameless): (Vec<Value>, Vec<Value>) = stacks.into_iter().partition(|stack| stack["material"].is_string());
        for stack in named {
            found.entry(stack["material"].as_str().unwrap_or_default().into()).or_default().stacks.push(stack);
        }
        self.scan(&[(STOVE, whole)], found, touched, at);
        self.stacks.extend(nameless);
        Ok(())
    }

    /// The star levels of an ingredient as one number: of those that stand or, without any, of the old ones. Whatever is
    /// recorded is from before, so it needs no time.
    fn in_one(&self, id: &str) -> Option<Number> {
        let (old, stand): (Vec<_>, Vec<_>) = self.numbers.get(id)?.iter().flatten().partition(|number| number.old);
        let (old, numbers) = if stand.is_empty() { (true, old) } else { (false, stand) };
        let count = numbers.iter().map(|number| number.count).sum::<Option<u64>>().filter(|_| !numbers.is_empty())?;
        Some(Number { count: Some(count), old, ..Number::unread() })
    }

    /// Numbers typed in: `{"<material id>": [count per star level] | null}`, where a null in the place of a
    /// count is a level that was not touched and null instead of all takes the ingredient out.
    pub(super) fn type_in(&mut self, changes: &Value, at: &str) -> Result<(), String> {
        let changes = changes.as_object().ok_or("库存修改格式无效。")?;
        for (id, change) in changes {
            if !valid_material_id(id) {
                return Err("材料编号无效。".into());
            }
            if change.is_null() {
                self.remove(id);
                continue;
            }
            let entered = file::entered_counts(change).ok_or("库存数量无效。")?;
            let numbers = entered.into_iter().map(|count| Some(Number::typed(count?, at))).collect();
            self.enter(id, numbers).ok_or("库存数量无效。")?;
        }
        if self.numbers.len() > MAX_MATERIALS {
            return Err("库存材料过多。".into());
        }
        self.by_hand = true;
        self.updated_at = Some(at.to_string());
        Ok(())
    }

    /// Put in the numbers of some levels and leave the others open. `None`, and nothing is changed, when some are left open and
    /// the ingredient is recorded with another number of them.
    fn enter(&mut self, id: &str, entered: Vec<Option<Number>>) -> Option<()> {
        let still_open: Vec<usize> = (1..).zip(&entered).filter(|(_, number)| number.is_none()).map(|(star, _)| star).collect();
        let recorded = self.numbers.get(id).filter(|numbers| numbers.len() == entered.len()).cloned();
        if recorded.is_none() && self.numbers.contains_key(id) && !still_open.is_empty() {
            return None;
        }
        let recorded = recorded.unwrap_or_else(|| self.unlisted(id, entered.len()));
        self.numbers.insert(id.to_string(), entered.into_iter().zip(recorded).map(|(entered, recorded)| entered.or(recorded)).collect());
        self.close_levels(id, &still_open);
        Some(())
    }

    /// Nothing is unread of an ingredient but at the levels that are still open. A stack whose stars were not read may be at any of them.
    fn close_levels(&mut self, id: &str, still_open: &[usize]) {
        let at_open_levels = |stack: Value| -> Vec<Value> {
            if stack["material"] != id {
                return vec![stack];
            }
            let levels = still_open.iter().filter(|star| stack["stars"] == 0 || stack["stars"] == **star);
            let at = |star: &usize| {
                let mut stack = stack.clone();
                stack["stars"] = json!(star);
                stack
            };
            levels.map(at).collect()
        };
        self.stacks = std::mem::take(&mut self.stacks).into_iter().flat_map(at_open_levels).collect();
        self.drop_uncounted();
    }

    /// The numbers of an ingredient without any: none of it, when the last look says so.
    fn unlisted(&self, id: &str, levels: usize) -> Vec<Option<Number>> {
        let look = self.last_look_for(id).filter(|look| look.whole);
        vec![look.map(|look| Number { at: look.at.clone(), ..Number::read(Some(0), "") }); levels]
    }

    fn remove(&mut self, id: &str) {
        self.numbers.remove(id);
        self.stacks.retain(|stack| stack["material"] != id);
        self.uncounted.remove(id);
    }

    /// What is recorded of this one.
    fn only(&self, id: &str) -> Self {
        let stacks = self.stacks.iter().filter(|stack| stack["material"] == id);
        Self {
            numbers: self.numbers.get_key_value(id).map(|(id, numbers)| (id.clone(), numbers.clone())).into_iter().collect(),
            stacks: stacks.cloned().collect(),
            uncounted: self.uncounted.get_key_value(id).map(|(id, number)| (id.clone(), number.clone())).into_iter().collect(),
            ..Self::default()
        }
    }

    fn put(&mut self, id: String, numbers: Vec<Option<Number>>) {
        if numbers.iter().any(Option::is_some) {
            self.numbers.insert(id, numbers);
        }
    }

    /// Give so many of an ingredient to `who`: the lowest star level that has some goes first, and never more than there is on record,
    /// which may be older than the game. What the numbers do not have comes out of the stacks that nobody could count. Old numbers are
    /// only used without any that stands and without such a stack; they stay old, and say nothing any more once they are used up.
    ///
    /// Returns `None` when none went, else the star levels whose number stands and is another one now, all of them when the stacks have less.
    pub(super) fn give(&mut self, who: &str, id: &str, units: u64) -> Option<BTreeSet<usize>> {
        let has_stack = self.stacks.iter().any(|stack| stack["material"] == id);
        let mut numbers = self.numbers.remove(id).unwrap_or_default();
        let all_old = !has_stack && numbers.iter().flatten().all(|number| number.old);
        let (mut left, mut touched) = (units, BTreeSet::new());
        for (level, slot) in numbers.iter_mut().enumerate() {
            let Some(number) = slot.as_mut().filter(|number| number.old == all_old) else { continue };
            let went = number.give(who, left);
            left -= went;
            if went > 0 && !all_old {
                touched.insert(level);
            }
            if all_old && number.count == Some(0) {
                *slot = None;
            }
        }
        self.put(id.to_string(), numbers);
        if has_stack && left > 0 {
            left -= self.uncounted.entry(id.to_string()).or_insert_with(Number::unread).give(who, left);
            touched.extend(0..self.size(id));
        }
        (left < units).then_some(touched)
    }

    /// Do this to every number, the stacks of an ingredient that nobody could count being one as well. Returns those it changed, as `give` does.
    pub(super) fn each(&mut self, change: impl Fn(&mut Number) -> bool) -> Touched {
        let mut changed = Touched::new();
        for (id, numbers) in &mut self.numbers {
            for (level, number) in numbers.iter_mut().enumerate() {
                let Some(number) = number else { continue };
                if change(number) {
                    changed.entry(id.clone()).or_default().extend((!number.old).then_some(level));
                }
            }
        }
        let uncounted: Vec<String> = self.uncounted.iter_mut().filter_map(|(id, number)| change(number).then(|| id.clone())).collect();
        for id in uncounted {
            let levels = 0..self.size(&id);
            changed.entry(id).or_default().extend(levels);
        }
        self.drop_uncounted();
        changed
    }
}

/// What becomes of the number of one star level after a look that read `count` there; `None`: it did not
/// show the ingredient. When it did, a level it read nothing for has none, unless it could not tell
/// and there were some: one cell that nobody recognized is no reason to doubt every level of all
/// that was seen.
fn after_look(before: Option<Number>, count: Option<u64>, whole: bool, at: &str) -> Option<Number> {
    if count.is_some_and(|count| count > 0) {
        return Some(Number::read(count, at));
    }
    let left_open = before.filter(|number| !whole && number.count != Some(0));
    left_open.map(Number::into_old).or_else(|| count.map(|_| Number::read(Some(0), at)))
}

/// What follows from it.
impl Ingredients {
    fn last_look_at(&self, category: &String) -> Option<&Look> {
        self.looks.iter().rev().find(|look| PLACES.get(&look.place).is_some_and(|shown| shown.contains(category)))
    }

    fn last_look_for(&self, id: &str) -> Option<&Look> {
        self.looks.iter().rev().find(|look| look.shows(id))
    }

    /// When something that is there was seen, unless it has a time of its own.
    fn usual_time(&self, id: &str) -> Option<&str> {
        self.last_look_for(id).map_or(&self.updated_at, |look| &look.at).as_deref()
    }

    /// The last look left nothing open, whatever the ingredient: what is not listed is not there.
    fn complete(&self) -> bool {
        PLACES[STOVE].iter().all(|category| self.last_look_at(category).is_some_and(|look| look.whole))
    }

    /// How many star levels an ingredient has, one without any.
    fn size(&self, id: &str) -> usize {
        self.numbers.get(id).map_or_else(|| MATERIALS.get(id).map_or(1, Material::levels), Vec::len)
    }

    fn item(&self, id: &str) -> Item {
        let known = MATERIALS.get(id);
        let numbers = self.numbers.get(id);
        let size = self.size(id);
        let look = self.last_look_for(id);
        let own: Vec<&Value> = self.stacks.iter().filter(|stack| stack["material"] == id).collect();
        // The stove's list was looked at last and has a stack of its colour that nobody recognized, or a gap.
        let nameless = |stack: &&Value| {
            stack["material"].is_null() && (stack["rank"].is_null() || known.is_some_and(|material| stack["rank"] == material.rank))
        };
        let nameless: Vec<&Value> = match look {
            Some(look) if look.place == STOVE => self.stacks.iter().filter(nameless).collect(),
            _ => Vec::new(),
        };
        let starless = size > 1 && own.iter().any(|stack| stack["stars"] == 0);
        let level = |level: usize| {
            let number = numbers.and_then(|numbers| numbers[level].as_ref());
            let known = Level::new(number, look.is_some_and(|look| look.whole));
            let unread = own.iter().any(|stack| size == 1 || stack["stars"] == level + 1);
            let own_time = own.iter().filter_map(|stack| stack["at"].as_str()).max();
            let seen_at = own_time.or_else(|| self.usual_time(id)).filter(|_| unread || starless).map(str::to_string);
            let maybe = nameless.iter().any(|stack| stack["stars"] == 0 || size > 1 && stack["stars"] == level + 1);
            Level { sure: known.sure && !unread, unread, maybe, at: known.at.or(seen_at), ..known }
        };
        Item { levels: (0..size).map(level).collect(), starless, given: self.uncounted.contains_key(id) }
    }

    /// Everything there is a number of, or that was seen.
    fn listed(&self) -> BTreeMap<String, Item> {
        let seen = self.stacks.iter().filter_map(|stack| stack["material"].as_str());
        let ids: BTreeSet<&str> = self.numbers.keys().map(String::as_str).chain(seen).collect();
        ids.into_iter().map(|id| (id.to_string(), self.item(id))).collect()
    }

    fn unrecognized(&self) -> Vec<Value> {
        self.stacks.iter().filter(|stack| stack["material"].is_null()).cloned().collect()
    }

    pub(super) fn view(&self) -> View {
        let items = self.listed();
        let mut unknown = BTreeMap::new();
        for (id, material) in MATERIALS.iter().filter(|(id, _)| !items.contains_key(*id)) {
            if !material.is_ingredient() {
                unknown.insert(id.clone(), vec![0]);
                continue;
            }
            let levels = self.item(id).levels;
            let first = usize::from(levels.len() > 1);
            let open = (first..).zip(&levels).filter(|(_, level)| !level.sure || level.maybe);
            let open: Vec<usize> = open.map(|(star, _)| star).collect();
            if !open.is_empty() {
                unknown.insert(id.clone(), open);
            }
        }
        View {
            items,
            unknown,
            unrecognized: self.unrecognized(),
            unread_stacks: self.stacks.len(),
            complete: self.complete(),
            source: if self.by_hand { "manual" } else { "scan" },
            updated_at: self.updated_at.clone(),
        }
    }

    /// What there is since the last look anywhere, or since the last change when only a tab that shows a part of them
    /// was ever scanned. `None` before anything was recorded.
    pub(super) fn last_look(&self) -> Option<Summary> {
        let listed = self.listed();
        if listed.is_empty() && self.looks.is_empty() {
            return None;
        }
        let at = self.looks.last().map_or(&self.updated_at, |look| &look.at).clone();
        let mut summary = Summary { at, unknown: self.unrecognized().len() as u64, whole: true, found: 0, unread: 0, old: 0 };
        for Item { levels, starless, .. } in listed.into_values() {
            if starless || levels.iter().any(|level| level.count > 0 || level.unread) {
                summary.found += 1;
                summary.unread += usize::from(starless || levels.iter().any(|level| !level.sure));
            } else if levels.iter().any(|level| level.old.is_some()) {
                summary.old += 1;
            }
        }
        Some(summary)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cases() -> Vec<Value> {
        let cases = include_str!("../../../../../../tests/fixtures/cooking/inventory_events.json");
        serde_json::from_str(cases).unwrap()
    }

    /// As the cases write it.
    fn says(level: &Level) -> String {
        match level {
            Level { sure: true, maybe: false, count, .. } => count.to_string(),
            Level { count: 1.., .. } => format!("{}+", level.count),
            Level { unread: true, .. } => "some".into(),
            Level { old: Some(old), .. } => format!("was {}", json!(old)),
            _ => "?".into(),
        }
    }

    fn readings(step: &Value) -> BTreeMap<String, Reading> {
        let mut found: BTreeMap<String, Reading> = BTreeMap::new();
        for (id, counts) in step["found"].as_object().into_iter().flatten() {
            found.entry(id.clone()).or_default().counts = serde_json::from_value(counts.clone()).unwrap();
        }
        for stack in step["unread"].as_array().into_iter().flatten().filter(|stack| stack["material"].is_string()) {
            found.entry(stack["material"].as_str().unwrap().into()).or_default().stacks.push(stack.clone());
        }
        found
    }

    /// The agent reads the same cases (`tests/test_cooking_inventory_events.py`).
    #[test]
    fn a_stack_without_a_number_keeps_the_time_it_was_seen_where_no_look_has_it() {
        let unread = || {
            let stacks = vec![json!({ "rank": 0, "stars": 0, "count": null, "material": "120110" })];
            BTreeMap::from([("120110".to_string(), Reading { counts: vec![0], stacks })])
        };
        let (before, now) = ("2026-12-01T08:00:00Z", "2026-12-02T08:00:00Z");
        let mut have = Ingredients::default();
        have.scan(&[("planting", true)], unread(), &Touched::new(), before);
        assert_eq!(have.item("120110").levels[0].at.as_deref(), Some(before));
        // On 消耗品, which shows only some of its kind: the last look at the others was a day earlier.
        have.scan(&[], unread(), &Touched::new(), now);
        assert_eq!(have.item("120110").levels[0].at.as_deref(), Some(now));
    }

    #[test]
    fn what_follows_from_what_happened() {
        for story in cases() {
            let mut stored = story.get("start").cloned();
            let mut touches: Vec<(&str, &String, BTreeSet<usize>)> = Vec::new();
            for step in story["steps"].as_array().unwrap() {
                let says_so = format!("{} at {}", story["says"], step["at"]);
                let at = step["at"].as_str().unwrap();
                let mut now = stored.as_ref().map_or_else(Ingredients::default, |stored| Ingredients::parse(stored).unwrap());
                let mut played = true;
                let mut touched = Touched::new();
                for (_, id, levels) in touches.iter().filter(|(touched_at, ..)| step["since"].as_str().is_some_and(|since| since <= *touched_at)) {
                    touched.entry(id.to_string()).or_default().extend(levels);
                }
                if step["look"] == STOVE {
                    let (items, unread) = (step["found"].as_object().unwrap().clone(), step["unread"].as_array().cloned().unwrap_or_default());
                    now.scan_stove(step["whole"] == true, items, unread, &touched, at).unwrap();
                } else if let Some(place) = step["look"].as_str() {
                    now.scan(&[(place, step["whole"] == true)], readings(step), &touched, at);
                } else if step.get("typed").is_some() {
                    now.type_in(&step["typed"], at).unwrap();
                    for (id, change) in step["typed"].as_object().unwrap() {
                        let entered = |level: &usize| change.is_null() || change[level].is_u64();
                        touches.push((at, id, (0..MAX_STARS).filter(entered).collect()));
                    }
                } else if let Some((who, gift)) = step["gift"].as_object().and_then(|gift| gift.iter().next()) {
                    for (id, units) in gift.as_object().unwrap() {
                        assert!(now.give(who, id, units.as_u64().unwrap()).is_some(), "{says_so}");
                    }
                } else if let Some(who) = step["undone"].as_str() {
                    assert!(!now.each(|number| number.take_back(who)).is_empty(), "{says_so}");
                } else if step.get("taken").is_some() {
                    let before = now.clone();
                    let mut taken = Map::new();
                    for (id, units) in step["used"].as_object().unwrap() {
                        if let Some(levels) = now.give("yunguo", id, units["0"].as_u64().unwrap()) {
                            taken.insert(id.clone(), now.section()["given"][id]["yunguo"]["counts"].clone());
                            touches.push((at, id, levels));
                        }
                    }
                    assert_eq!(json!(taken), step["taken"], "{says_so}");
                    let mut undone = now.clone();
                    undone.each(|number| number.take_back("yunguo"));
                    assert_eq!(undone, before, "{says_so}");
                    // What was used up some other way is as good as a gift that is not undone.
                    now.each(|number| number.settle("yunguo"));
                } else {
                    played = false; // the agent's own: a list of one ingredient, a use from a known level
                }
                if played {
                    assert_eq!(now.section(), step["stored"], "{says_so}");
                }
                stored = Some(step["stored"].clone());
                let now = Ingredients::parse(&step["stored"]).unwrap();
                assert_eq!(now.section(), step["stored"], "{says_so}");
                assert_eq!(now.complete(), step["complete"] == true, "{says_so}");
                for (id, known) in step["knows"].as_object().unwrap() {
                    let Item { levels, starless, .. } = now.item(id);
                    let levels = levels.into_iter().map(|level| Level { sure: level.sure && !starless, unread: level.unread || starless, ..level });
                    let told: Vec<String> = levels.map(|level| says(&level)).collect();
                    assert_eq!(json!(told), *known, "{says_so}: {id}");
                }
                for (id, times) in step["times"].as_object().into_iter().flatten() {
                    let time = |level: &Level| level.at.as_ref().map(|at| at.clone() + if level.typed { " typed" } else { "" });
                    let told: Vec<Option<String>> = now.item(id).levels.iter().map(time).collect();
                    assert_eq!(json!(told), *times, "{says_so}: {id}");
                }
            }
        }
    }
}

//! What one account has: how many there are of each thing and how sure that is, whatever kind of thing it is. All of it is
//! looked for, typed in, scanned and taken out by its id.
//!
//! An ingredient has a number for each star level in one list, which the list at the stove and the tabs of the backpack fill
//! alike (`ingredients`). Everything else is recorded with the tab that showed it (`tab`). Which of the two a thing is, is asked
//! in `apart` alone: whoever wants to know of a thing how many there are does not have to know.
//!
//! In which file it stands is for `backpack` to say.
use std::collections::{BTreeMap, BTreeSet};

use serde_json::{json, Map, Value};

use super::ingredients::{Ingredients, Item, Reading};
use super::number::{which_tab_counts, Level, Number, Shown, Summary, Touched, MAX_COUNT};
use super::tab::{number_of, things, Tab, Tabs};
use crate::materials::{tabs, valid_material_id, Material, MATERIALS};
use crate::reading::Unsaved;

/// The part that has the ingredients. The others have the names of the `tabs`.
pub(super) const INGREDIENTS: &str = "ingredients";
const BAD_CHANGE: &str = "背包修改格式无效。";
const BAD_TAB: &str = "背包里这一栏的记录读不出来，没有改。再扫描一次这一栏就能恢复。";

pub(super) struct Inventory {
    tabs: Tabs,
    /// The tabs whose record makes no sense: nobody knows what is on them until they are scanned again.
    broken: Vec<&'static str>,
    /// `None` before any was recorded, and why, when their record makes no sense.
    ingredients: Result<Option<Ingredients>, String>,
    /// The parts that are other than they were read.
    changed: BTreeSet<&'static str>,
    /// What was typed in, given away or taken back. A scan touches nothing.
    pub touched: Touched,
}

/// What a scan saw on one tab.
pub(super) struct Seen {
    /// What was recognized, by id.
    pub things: BTreeMap<String, Reading>,
    /// How many cells may be something that was counted before.
    pub doubt: u64,
    /// The list was seen from its top to its end.
    pub to_its_end: bool,
}

type Things<T> = Vec<(String, T)>;

/// The ingredients among these things, and everything else.
fn apart<T>(things: impl IntoIterator<Item = (String, T)>) -> (Things<T>, Things<T>) {
    things.into_iter().partition(|(id, _)| MATERIALS.get(id).is_some_and(Material::is_ingredient))
}

fn touch(touched: &mut Touched, id: &str, levels: BTreeSet<usize>) {
    touched.entry(id.to_string()).or_default().extend(levels);
}

impl Inventory {
    /// What is recorded under the names of the tabs, and the ingredients. One part that makes no sense costs nobody the others.
    pub(super) fn read(recorded: &Map<String, Value>, ingredients: Result<Option<Ingredients>, String>) -> Self {
        let (mut read, mut broken) = (Tabs::new(), Vec::new());
        for name in tabs() {
            match recorded.get(name).filter(|part| !part.is_null()).map(Tab::parse) {
                Some(Some(tab)) => drop(read.insert(name, tab)),
                Some(None) => broken.push(name),
                None => {}
            }
        }
        Self { tabs: read, broken, ingredients, changed: BTreeSet::new(), touched: Touched::new() }
    }

    pub(super) fn ingredients_mut(&mut self) -> Result<&mut Option<Ingredients>, String> {
        let ingredients = self.ingredients.as_mut().map_err(|reason| reason.clone())?;
        self.changed.insert(INGREDIENTS);
        Ok(ingredients)
    }

    /// Whether this can be read again when it is recorded as that part.
    pub(super) fn reads(name: &str, section: &Value) -> bool {
        section.is_null() || if name == INGREDIENTS { Ingredients::parse(section).is_some() } else { Tab::parse(section).is_some() }
    }

    /// The parts that changed, as they are recorded. The others are to stay as they stand in the file.
    pub(super) fn changed(&self) -> BTreeMap<&'static str, Value> {
        let ingredients = || self.ingredients.as_ref().ok()?.as_ref().map(Ingredients::section);
        let part = |name: &str| if name == INGREDIENTS { ingredients() } else { self.tabs.get(name).map(Tab::section) };
        self.changed.iter().map(|name| (*name, part(name).unwrap_or(Value::Null))).collect()
    }

    /// What a client is told: the ingredients (`Ingredients::view`) with everything else, and under `"looks"` the last scan
    /// of each tab, and of the ingredients wherever they were seen. A tab that is missing there was never scanned, or is one of
    /// those that could not be read, `"unreadable"`.
    pub(super) fn view(&self) -> Value {
        let nothing = Ingredients::default();
        let ingredients = self.ingredients.as_ref().ok().and_then(Option::as_ref).unwrap_or(&nothing);
        let mut view = ingredients.view();
        for id in things(&self.tabs) {
            view.unknown.remove(id);
            if let Some((_, number)) = number_of(&self.tabs, id) {
                view.items.entry(id.clone()).or_insert_with(|| Item { levels: vec![Level::new(Some(number), false)], starless: false, given: number.used > 0 });
            }
        }
        let seen_whole = |material: &Material| material.tab().and_then(|name| self.tabs.get(name)).is_some_and(Tab::whole);
        view.unknown.retain(|id, _| MATERIALS.get(id).is_none_or(|material| material.is_ingredient() || !seen_whole(material)));
        let tabs = self.tabs.iter().map(|(name, tab)| (*name, tab.last_look()));
        let looks = tabs.chain([(INGREDIENTS, ingredients.last_look())]);
        let looks: BTreeMap<&str, Summary> = looks.filter_map(|(name, look)| Some((name, look?))).collect();
        let unreadable = self.broken.iter().copied().chain(self.ingredients.is_err().then_some(INGREDIENTS));
        let mut view = json!(view);
        view["looks"] = json!(looks);
        view["unreadable"] = unreadable.collect();
        view
    }

    /// Put in what the player typed, `{"<id>": [count per star level] | null}`. A null in the place of a count is a level that was
    /// not touched. Null instead of all forgets what is recorded of the thing: to say that there is none, the counts are 0.
    pub(super) fn type_in(&mut self, changes: &Map<String, Value>, at: &str) -> Result<(), String> {
        for (id, change) in changes {
            let entered = |counts: &Vec<Value>| (0..).zip(counts).filter(|(_, count)| !count.is_null()).map(|(level, _)| level).collect();
            let all = || (0..MATERIALS.get(id).map_or(1, Material::levels)).collect();
            touch(&mut self.touched, id, change.as_array().map_or_else(all, entered));
        }
        let (ingredients, others) = apart(changes.clone());
        for (id, change) in others {
            if !valid_material_id(&id) {
                return Err(BAD_CHANGE.into());
            }
            if change.is_null() {
                self.forget(&id);
                continue;
            }
            let count = change.as_array().filter(|counts| counts.len() == 1).and_then(|counts| counts[0].as_u64());
            let count = count.filter(|n| *n <= MAX_COUNT).ok_or(BAD_CHANGE)?;
            if self.broken.contains(&self.place_of(&id)) {
                return Err(BAD_TAB.into()); // a number there would take the place of all that nobody could read
            }
            self.put_on_tab(self.place_of(&id), &id, Number::typed(count, at));
        }
        if !ingredients.is_empty() {
            self.ingredients_mut()?.get_or_insert_default().type_in(&Value::Object(ingredients.into_iter().collect()), at)?;
        }
        Ok(())
    }

    /// Where a number that is typed in goes: to the tab that shows all things of its kind, else to the one that has it.
    fn place_of(&self, id: &str) -> &'static str {
        let home = MATERIALS.get(id).and_then(Material::tab);
        home.or_else(|| Some(number_of(&self.tabs, id)?.0)).unwrap_or("planting")
    }

    /// It is the last number from then on, so it counts, whatever another tab has.
    fn put_on_tab(&mut self, place: &'static str, id: &str, number: Number) {
        let at = number.at.clone().unwrap_or_default();
        self.tabs.entry(place).or_insert_with(|| Tab::typed_first(&at)).put(id, number);
        self.changed.insert(place);
    }

    fn forget(&mut self, id: &str) {
        let had = self.tabs.iter_mut().filter_map(|(name, tab)| tab.forget(id).then_some(*name));
        self.changed.extend(had);
    }

    /// Take in what a scan saw on these tabs. The others stay as they are, and so does what was `touched` since it began: that is newer
    /// than anything it read, on whatever tab. Returns the parts that could not take in what was seen, because what is known of them
    /// already does not read.
    pub(super) fn scan(&mut self, seen: BTreeMap<&'static str, Seen>, touched: &Touched, at: &str) -> Vec<Unsaved> {
        let stand = touched.keys().filter_map(|id| number_of(&self.tabs, id).map(|(name, number)| (id, name, number.clone())));
        let stand: Vec<(&String, &'static str, Number)> = stand.collect();
        let scanned: Vec<&str> = seen.keys().copied().collect();
        // The tabs that show all of a category of ingredients, each with whether nothing stayed open there.
        let mut looks: Vec<(&str, bool)> = Vec::new();
        let mut shown: BTreeMap<String, Vec<(&str, Reading, Number)>> = BTreeMap::new();
        for (name, Seen { things, doubt, to_its_end }) in seen {
            if MATERIALS.values().any(|material| material.is_ingredient() && material.shown_at(name)) {
                looks.push((name, to_its_end && doubt == 0));
            }
            let (ingredients, others) = apart(things);
            let others = others.into_iter().filter(|(id, _)| !touched.contains_key(id));
            let others = others.map(|(id, reading)| (id, reading.total())).collect();
            let before = self.tabs.remove(name);
            self.tabs.insert(name, Tab::scanned(before, others, doubt, to_its_end, at));
            self.broken.retain(|broken| *broken != name);
            self.changed.insert(name);
            for (id, reading) in ingredients {
                let number = Number::read(reading.total(), at);
                shown.entry(id).or_default().push((name, reading, number));
            }
        }
        for (id, name, number) in stand {
            // A look at the tab that shows all of its kind says more than any other tab, so it has to stand there.
            let home = MATERIALS.get(id).and_then(Material::tab).filter(|home| scanned.contains(home));
            self.put_on_tab(home.unwrap_or(name), id, number);
        }
        let found = shown.into_iter().filter_map(|(id, shown)| {
            let home = MATERIALS.get(&id).and_then(Material::tab);
            let shown = shown.iter().map(|(name, reading, number)| Shown { tab: reading, number, home: home == Some(*name) });
            let reading = which_tab_counts(shown)?.clone();
            Some((id, reading))
        });
        let found: BTreeMap<String, Reading> = found.collect();
        if looks.is_empty() && found.is_empty() {
            return Vec::new();
        }
        match self.ingredients_mut() {
            Ok(ingredients) => ingredients.get_or_insert_default().scan(&looks, found, touched, at),
            Err(_) => return vec![Unsaved::Ingredients],
        }
        Vec::new()
    }

    /// Take in what a scan of the list of all ingredients at the stove saw (`Ingredients::scan_stove`). Of the `whole` list nothing is left
    /// open that was known before, so it puts right a record of them that makes no sense.
    pub(super) fn scan_stove(&mut self, whole: bool, items: Map<String, Value>, unresolved: Vec<Value>, touched: &Touched, at: &str) -> Result<(), String> {
        if whole && self.ingredients.is_err() {
            self.ingredients = Ok(None);
        }
        self.ingredients_mut()?.get_or_insert_default().scan_stove(whole, items, unresolved, touched, at)
    }

    /// Give things to `who`, `{"<id>": n}`: never more than there is, and of a thing that nobody could count as many as were given
    /// (`Number::give`). The gift before this one stays given. Returns whether anything went.
    pub(super) fn give(&mut self, who: &str, wanted: &Map<String, Value>, at: &str) -> bool {
        self.each(|number| number.settle(who));
        let wanted = wanted.iter().filter_map(|(id, units)| Some((id.clone(), units.as_u64()?.min(MAX_COUNT))));
        let (ingredients, others) = apart(wanted);
        let mut any = false;
        for (id, units) in others {
            let Some((name, _)) = number_of(&self.tabs, &id) else { continue };
            if self.tabs.get_mut(name).unwrap().give(who, &id, units, at) {
                self.changed.insert(name);
                touch(&mut self.touched, &id, BTreeSet::from([0]));
                any = true;
            }
        }
        if let Ok(Some(listed)) = &mut self.ingredients {
            for (id, units) in ingredients {
                if let Some(levels) = listed.give(who, &id, units) {
                    self.changed.insert(INGREDIENTS);
                    touch(&mut self.touched, &id, levels);
                    any = true;
                }
            }
        }
        any
    }

    /// What the last gift to `who` took is there again, but for what was counted anew since (`Number::given`).
    pub(super) fn take_back(&mut self, who: &str) {
        for (id, levels) in self.each(|number| number.take_back(who)) {
            touch(&mut self.touched, &id, levels);
        }
    }

    /// Do this to every number there is. Returns those it changed (`Ingredients::each`).
    fn each(&mut self, change: impl Fn(&mut Number) -> bool) -> Touched {
        let tabs = self.tabs.iter_mut().map(|(name, tab)| (*name, tab.each(&change)));
        let ingredients = self.ingredients.as_mut().ok().and_then(Option::as_mut).map(|listed| (INGREDIENTS, listed.each(&change)));
        let mut touched = Touched::new();
        for (name, changed) in tabs.chain(ingredients).filter(|(_, changed)| !changed.is_empty()) {
            self.changed.insert(name);
            changed.into_iter().for_each(|(id, levels)| touch(&mut touched, &id, levels));
        }
        touched
    }
}

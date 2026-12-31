//! How a section of the backpack writes down what gifts took of its numbers. The tabs and the ingredients do it alike, in two
//! fields that are only there when they say something:
//! - `"given"`, `{"<id>": {"<neighbor>": {"counts": [n, ...], "unread": n}}}`: what the last gift to a neighbor took of each
//!   count of a thing, one or one per star level, and of the pieces whose number nobody could read (`Number::given`);
//! - `"used"`, `{"<id>": n}`: how many of those pieces were given away in all (`Number::used`).
//!
//! A field that is missing or makes no sense says that nothing was taken: then nothing goes back.
use std::collections::BTreeMap;

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::number::Number;

pub(super) const FIELDS: [&str; 2] = ["given", "used"];

#[derive(Default)]
pub(super) struct Gifts {
    given: BTreeMap<String, BTreeMap<String, Went>>,
    used: BTreeMap<String, u64>,
}

#[derive(Default, Serialize, Deserialize)]
struct Went {
    counts: Vec<u64>,
    unread: u64,
}

impl Gifts {
    pub(super) fn of(section: &Value) -> Self {
        fn field<T: Default + DeserializeOwned>(section: &Value, name: &str) -> T {
            section.get(name).and_then(|field| T::deserialize(field).ok()).unwrap_or_default()
        }
        let [given, used] = FIELDS;
        Self { given: field(section, given), used: field(section, used) }
    }

    /// By neighbor, what was taken of one count of a thing.
    pub(super) fn of_count(&self, id: &str, level: usize) -> BTreeMap<String, u64> {
        self.gone(id, |went| went.counts.get(level).copied())
    }

    /// The pieces of a thing whose number nobody could read, with what was taken of them.
    pub(super) fn unread(&self, id: &str) -> Number {
        let used = self.used.get(id).copied().unwrap_or(0);
        Number { given: self.gone(id, |went| Some(went.unread)), used, ..Number::unread() }
    }

    fn gone(&self, id: &str, of: impl Fn(&Went) -> Option<u64>) -> BTreeMap<String, u64> {
        let gifts = self.given.get(id).into_iter().flatten();
        gifts.filter_map(|(who, went)| Some((who.clone(), of(went).filter(|n| *n > 0)?))).collect()
    }

    /// The things that have such pieces of which some were taken.
    pub(super) fn used(&self) -> impl Iterator<Item = &String> {
        self.used.keys()
    }

    /// Note what was taken of a thing: of its counts, and of the pieces whose number nobody could read.
    pub(super) fn note(&mut self, id: &str, counts: &[Option<&Number>], unread: Option<&Number>) {
        for who in counts.iter().flatten().copied().chain(unread).flat_map(|number| number.given.keys()) {
            let of = |number: Option<&Number>| number.and_then(|number| number.given.get(who)).copied().unwrap_or(0);
            let went = Went { counts: counts.iter().map(|number| of(*number)).collect(), unread: of(unread) };
            self.given.entry(id.to_string()).or_default().insert(who.clone(), went);
        }
        if let Some(unread) = unread.filter(|unread| unread.used > 0) {
            self.used.insert(id.to_string(), unread.used);
        }
    }

    pub(super) fn write(self, section: &mut Value) {
        let [given, used] = FIELDS;
        if !self.given.is_empty() {
            section[given] = json!(self.given);
        }
        if !self.used.is_empty() {
            section[used] = json!(self.used);
        }
    }
}

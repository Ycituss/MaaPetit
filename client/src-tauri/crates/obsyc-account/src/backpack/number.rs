//! A number of the inventory: how many there are of a thing, and how sure that is.
//!
//! It stands below everything that keeps numbers, the `ingredients` and the tabs of the backpack (`tab`) alike, and knows
//! nothing of either. Two places can show one thing: which of them counts is said here, and nowhere else.
use std::collections::{BTreeMap, BTreeSet};

use serde::Serialize;

pub(super) const MAX_COUNT: u64 = 999_999;

/// What somebody changed other than by a look: by id the star levels whose number was typed in, or something taken out of it or put
/// back, or all of them when the thing was taken off the list. The lowest is 0, and a thing without levels has no other.
pub(super) type Touched = BTreeMap<String, BTreeSet<usize>>;

/// How many there are of one star level, or of a thing without levels. What was used since it was
/// read is off the count.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Number {
    /// `None`: it is there, but nobody could read how many. Never of an ingredient.
    pub count: Option<u64>,
    /// When it was read or typed in.
    pub at: Option<String>,
    pub typed: bool,
    /// The last look at its place did not show it, and could not tell.
    pub old: bool,
    /// By neighbor, what the last gift took of it, and only that can go back. Whoever reads or types in a number makes a new one: it
    /// is without the gifts before it already, and has none of them here. So no time has to be compared.
    pub given: BTreeMap<String, u64>,
    /// How many were given away in all of pieces that nobody could count. How many there are nobody knows, as before, but not
    /// that there still is one.
    pub used: u64,
}

impl Number {
    pub(super) fn read(count: Option<u64>, at: &str) -> Self {
        Self { count, at: Some(at.to_string()), typed: false, old: false, given: BTreeMap::new(), used: 0 }
    }

    /// Pieces that nobody could count, where something else says when they were seen.
    pub(super) fn unread() -> Self {
        Self { at: None, ..Self::read(None, "") }
    }

    pub(super) fn typed(count: u64, at: &str) -> Self {
        Self { typed: true, ..Self::read(Some(count), at) }
    }

    pub(super) fn into_old(self) -> Self {
        Self { old: true, ..self }
    }

    /// Give so many to `who`, as far as there are any. Returns how many went. This is no new number, so it keeps its time.
    pub(super) fn give(&mut self, who: &str, units: u64) -> u64 {
        let went = self.count.map_or(units, |count| units.min(count));
        match &mut self.count {
            Some(count) => *count -= went,
            None => self.used = self.used.saturating_add(went),
        }
        if went > 0 {
            self.given.insert(who.to_string(), went);
        }
        went
    }

    /// What the last gift to `who` took is there again. Returns whether it took any.
    pub(super) fn take_back(&mut self, who: &str) -> bool {
        let Some(units) = self.given.remove(who) else {
            return false;
        };
        match &mut self.count {
            Some(count) => *count = count.saturating_add(units).min(MAX_COUNT),
            None => self.used = self.used.saturating_sub(units),
        }
        true
    }

    /// What the last gift to `who` took does not come back any more: another one follows. Returns whether it took any.
    pub(super) fn settle(&mut self, who: &str) -> bool {
        self.given.remove(who).is_some()
    }
}

/// What is known of one star level, or of a thing without levels.
#[derive(Serialize)]
pub(super) struct Level {
    /// Surely there.
    pub count: u64,
    /// And no more than that, as far as the looks and what was read can tell.
    pub sure: bool,
    /// How many there were before the last look, which could not tell; null when nobody could read that.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub old: Option<Option<u64>>,
    /// A stack was seen whose number nobody could read.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub unread: bool,
    /// A stack that nobody recognized may be this, or more of it.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub maybe: bool,
    /// When the number, or the old one, was read or typed in, or the stack seen.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub at: Option<String>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub typed: bool,
}

impl Level {
    /// `none`: without a number there is none.
    pub(super) fn new(number: Option<&Number>, none: bool) -> Self {
        let stands = number.filter(|number| !number.old);
        let count = stands.and_then(|number| number.count);
        Self {
            count: count.unwrap_or(0),
            sure: count.is_some() || (number.is_none() && none),
            old: number.filter(|number| number.old).map(|number| number.count),
            unread: stands.is_some_and(|number| number.count.is_none()),
            maybe: false,
            at: number.and_then(|number| number.at.clone()),
            typed: number.is_some_and(|number| number.typed),
        }
    }
}

/// What the last scan left known of the things it is about.
#[derive(Serialize)]
pub(super) struct Summary {
    pub at: Option<String>,
    /// Cells that nobody recognized.
    pub unknown: u64,
    /// The list was seen from its top to its end. Only said where it was not.
    #[serde(skip_serializing_if = "Clone::clone")]
    pub whole: bool,
    /// Things that are there, and those of them whose number is not certain.
    pub found: usize,
    pub unread: usize,
    /// Things with only an old number.
    pub old: usize,
}

/// A thing on a tab.
pub(super) struct Shown<'a, T> {
    /// The tab, or what it says of the thing.
    pub tab: T,
    pub number: &'a Number,
    /// This tab shows all things of its kind (`Material::tab`), others only some.
    pub home: bool,
}

/// Which tab counts for a thing that several of them show.
///
/// The one with the number that was read or typed in last, and of two from one scan the one that shows all things of its
/// kind. A tab where nobody could read the number says only that there is some. It counts when no tab has a number, or
/// when it was scanned after a last number that is an old one or says that there is none.
pub(super) fn which_tab_counts<'a, T>(shown: impl IntoIterator<Item = Shown<'a, T>>) -> Option<T> {
    let (counted, unread): (Vec<_>, Vec<_>) = shown.into_iter().partition(|shown| shown.number.count.is_some());
    let last = |shown: Vec<Shown<'a, T>>| shown.into_iter().max_by_key(|shown| (&shown.number.at, shown.number.typed, shown.home));
    let doubted = |number: &Number, seen: &Number| (number.old || number.count == Some(0)) && seen.at > number.at;
    match (last(counted), last(unread)) {
        (Some(counted), Some(unread)) if doubted(counted.number, unread.number) => Some(unread.tab),
        (counted, unread) => counted.or(unread).map(|shown| shown.tab),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_a_gift_took_goes_back_to_the_number_it_took_it_from() {
        let mut number = Number::read(Some(4), "2026-02-02T00:00:00Z");
        assert_eq!([("isaki", 1), ("tika", 9), ("heyu", 1)].map(|(who, units)| number.give(who, units)), [1, 3, 0]);
        assert_eq!((number.count, number.at.as_deref()), (Some(0), Some("2026-02-02T00:00:00Z")));
        assert_eq!(["tika", "tika", "heyu"].map(|who| number.take_back(who)), [true, false, false]);
        assert_eq!((number.settle("isaki"), number.take_back("isaki"), number.count), (true, false, Some(3)));
        // More again, and nobody said that they were counted.
        number.give("tika", 1);
        number.count = Some(MAX_COUNT);
        assert_eq!((number.take_back("tika"), number.count), (true, Some(MAX_COUNT)));
        let mut unread = Number::unread();
        assert_eq!([("isaki", 1), ("tika", 2)].map(|(who, units)| unread.give(who, units)), [1, 2]);
        assert_eq!((unread.settle("isaki"), unread.take_back("tika")), (true, true));
        assert_eq!((unread.count, unread.used), (None, 1));
    }
}

//! The game's materials, as far as a record of what an account has goes by them: their star levels,
//! and which places of the game show all there is of one, the tabs of the backpack among them. The
//! agent reads the same two files (`shared/materials.py`).
use std::collections::{BTreeMap, BTreeSet};
use std::sync::LazyLock;

use serde::Deserialize;

/// No list of materials in a record is longer.
pub(crate) const MAX_MATERIALS: usize = 4096;
/// The list of all ingredients in free cooking.
pub(crate) const STOVE: &str = "stove";

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct Material {
    id: u64,
    category: String,
    /// Background rank: 0 white, 1 blue, 2 purple, 3 gold.
    #[serde(rename = "quality")]
    pub rank: u64,
    sell_prices: Vec<u64>,
    #[serde(default)]
    cooking_tags: Vec<String>,
}

impl Material {
    /// It is cooked with, so it has a number for each star level.
    pub(crate) fn is_ingredient(&self) -> bool {
        !self.cooking_tags.is_empty()
    }

    /// How many star levels are counted apart: 1 for what has none, and for what is no ingredient.
    pub(crate) fn levels(&self) -> usize {
        if self.is_ingredient() { self.sell_prices.len() } else { 1 }
    }

    /// All there is of it can be seen at the place.
    pub(crate) fn shown_at(&self, place: &str) -> bool {
        PLACES.get(place).is_some_and(|categories| categories.contains(&self.category))
    }

    /// The tab of the backpack that shows all of it.
    pub(crate) fn tab(&self) -> Option<&'static str> {
        tabs().find(|tab| self.shown_at(tab))
    }
}

/// By id.
pub(crate) static MATERIALS: LazyLock<BTreeMap<String, Material>> = LazyLock::new(|| {
    #[derive(Deserialize)]
    struct Table {
        items: Vec<Material>,
    }
    let table: Table =
        serde_json::from_str(include_str!("../../../../../resource/data/material_prices.json"))
            .expect("invalid table of materials");
    let by_id = |material: Material| (material.id.to_string(), material);
    table.items.into_iter().chain([king_oyster_mushroom()]).map(by_id).collect()
});

/// 杏鲍菇 is cooked with and grows where the other mushrooms do, but the table of prices has no row for it.
fn king_oyster_mushroom() -> Material {
    let cooking_tags = vec!["mushroom".to_string()];
    Material { id: 50138, category: "forage".into(), rank: 0, sell_prices: vec![2], cooking_tags }
}

/// Place -> the kinds of things it shows all of: the categories of the materials, or the furniture or the outfits. None where our
/// lists do not have everything that can be there.
pub(crate) static PLACES: LazyLock<BTreeMap<String, BTreeSet<String>>> = LazyLock::new(|| {
    serde_json::from_str(include_str!("../../../../../resource/data/item_places.json"))
        .expect("invalid table of places")
});

/// The tabs of the backpack, under their names in its record: all places but the stove.
pub(crate) fn tabs() -> impl Iterator<Item = &'static str> {
    PLACES.keys().map(String::as_str).filter(|place| *place != STOVE)
}

/// Whether our lists have everything that the tab shows.
pub(crate) fn lists_all_of(tab: &str) -> bool {
    PLACES.get(tab).is_some_and(|kinds| !kinds.is_empty())
}

pub(crate) fn valid_material_id(id: &str) -> bool {
    !id.is_empty() && id.len() <= 10 && id.bytes().all(|b| b.is_ascii_digit())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_material_is_shown_by_one_tab_and_every_ingredient_at_the_stove() {
        for (id, material) in MATERIALS.iter() {
            assert!(valid_material_id(id) && [1, 3].contains(&material.levels()), "{id}");
            assert_eq!(tabs().filter(|tab| material.shown_at(tab)).count(), 1, "{id}");
            assert!(material.shown_at(STOVE) || !material.is_ingredient(), "{id}");
        }
        let of = |id: &str| MATERIALS.get(id).map(|material| (material.tab(), material.is_ingredient()));
        assert_eq!(of("41002"), Some((Some("creatures"), true)));
        assert_eq!(of("30104"), Some((Some("planting"), false)));
        assert_eq!(of("50138"), Some((Some("planting"), true)));
        assert_eq!(of("30032"), None);
    }
}

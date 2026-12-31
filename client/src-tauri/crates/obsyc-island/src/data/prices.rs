use super::{n, s, tr};
use serde_json::{json, Value};

struct Row {
    name: String,
    icon_key: String,
    rarity: &'static str,
    rank: u8,
    count: u64,
    radiant: u64,
    cook: u64,
    unit: f64,
    max_price: Option<f64>,
    total: Option<f64>,
}

pub(super) struct SpeciesProjection {
    pub income: String,
    pub rows: Vec<String>,
    pub entries: Vec<Value>,
    pub counts: [u64; 4], // [radiant, gold, purple, normal]
    pub gold_total: u64,
    pub purple_total: u64,
    pub kinds: usize,
}
pub(super) fn number(v: u64, lang: &str) -> String {
    let sep = if lang == "vi-VN" { '.' } else { ',' };
    let text = v.to_string();
    let mut result = String::new();
    for (i, c) in text.chars().enumerate() {
        if i != 0 && (text.len() - i).is_multiple_of(3) {
            result.push(sep)
        }
        result.push(c)
    }
    result
}
pub(super) fn canonical_key(c: &Value, name: &str) -> String {
    let key = name.trim();
    if key.is_empty() {
        return String::new();
    }
    let normalized: String = key
        .chars()
        .map(|ch| {
            c["variants"][ch.to_string()]
                .as_str()
                .and_then(|v| v.chars().next())
                .unwrap_or(ch)
        })
        .collect();
    c["aliases"][&normalized]
        .as_str()
        .unwrap_or(&normalized)
        .to_owned()
}
pub(super) fn lookup<'a>(c: &'a Value, name: &str) -> &'a Value {
    let key = name.trim();
    if let Some(item) = c["prices"].get(key) {
        return item;
    }
    let normalized: String = key
        .chars()
        .map(|ch| {
            c["variants"][ch.to_string()]
                .as_str()
                .and_then(|v| v.chars().next())
                .unwrap_or(ch)
        })
        .collect();
    &c["prices"][c["aliases"][&normalized].as_str().unwrap_or(&normalized)]
}
fn items_in<'a>(doc: &'a Value, field: &str) -> impl Iterator<Item = (&'a String, &'a Value)> {
    doc[field]
        .as_object()
        .into_iter()
        .flatten()
        .filter(|(_, qty)| qty.as_u64().unwrap_or_default() > 0)
}
pub(super) fn lookup_shore<'a>(c: &'a Value, name: &str) -> &'a Value {
    let key = name.trim();
    if let Some(item) = c["shorePrices"].get(key) {
        return item;
    }
    let normalized: String = key
        .chars()
        .map(|ch| {
            c["variants"][ch.to_string()]
                .as_str()
                .and_then(|v| v.chars().next())
                .unwrap_or(ch)
        })
        .collect();
    &c["shorePrices"][&normalized]
}
pub(super) fn history(doc: &Value, c: &Value) -> f64 {
    items_in(doc, "fish")
        .map(|(name, q)| {
            (n(lookup(c, name), "book") * 0.8 * q.as_f64().unwrap_or_default()).round()
        })
        .sum()
}
pub(super) fn history_shore(doc: &Value, c: &Value) -> f64 {
    items_in(doc, "species")
        .filter_map(|(name, q)| {
            let qty = q.as_u64()?;
            let radiant = qty.min(doc["radiant_species"][name].as_u64().unwrap_or_default());
            shore_value(lookup_shore(c, name), c, qty, radiant).2
        })
        .sum()
}

fn shore_value(item: &Value, c: &Value, qty: u64, radiant: u64) -> (f64, Option<f64>, Option<f64>) {
    let regular = qty - radiant;
    let sell = if c["sellRadiant"] == true { radiant } else { 0 };
    let weighted: f64 = (0..3)
        .map(|i: usize| {
            item["prices"][i].as_f64().unwrap_or_default()
                * c["weights"][i].as_f64().unwrap_or_default()
        })
        .sum();
    let book = n(item, "book");
    let unit = if weighted > 0. { weighted } else { book };
    let max_price = item["prices"][2].as_f64().or_else(|| (book > 0.).then_some(book));
    let total = max_price.filter(|_| regular + sell > 0)
        .map(|price| regular as f64 * unit + sell as f64 * price);
    (unit, max_price, total)
}
pub(super) fn rarity_counts(doc: &Value, day: &Value, c: &Value, beach: bool) -> (f64, f64) {
    let (field, rarity_field) = if beach {
        ("species", "species_rarity")
    } else {
        ("fish", "fish_rarity")
    };
    let mut gold = 0.;
    let mut purple = 0.;
    for (name, q) in items_in(doc, field) {
        let qty = q.as_f64().unwrap_or_default();
        if qty <= 0. {
            continue;
        }
        let item = if beach {
            lookup_shore(c, name)
        } else {
            lookup(c, name)
        };
        match item["rarity"]
            .as_str()
            .or(doc[rarity_field][name].as_str())
            .or(day[rarity_field][name].as_str())
            .unwrap_or_default()
        {
            "gold" => gold += qty,
            "purple" => purple += qty,
            _ => {}
        }
    }
    (gold.max(n(doc, "gold_rarity_catches")), purple.max(n(doc, "purple_catches")))
}
#[cfg(test)]
pub(super) fn estimate(doc: &Value, day: &Value, c: &Value) -> (String, Vec<String>) {
    let proj = estimate_fish_panel(doc, day, c);
    (proj.income, proj.rows)
}

fn split_entries(rows: &[Row], c: &Value, lang: &str) -> (Vec<Value>, [u64; 4]) {
    let mut radiant_entries = vec![];
    let mut regular_entries = vec![];
    let mut counts = [0u64; 4]; // [radiant, gold, purple, normal]
    let sell_radiant = c["sellRadiant"] == true;
    for r in rows {
        let regular = r.count.saturating_sub(r.radiant);
        if r.radiant > 0 {
            counts[0] += r.radiant;
            let rev = if sell_radiant {
                r.max_price
                    .map(|p| format!("≈{}", number((r.radiant as f64 * p).round() as u64, lang)))
                    .unwrap_or_else(|| "—".into())
            } else {
                "—".into()
            };
            radiant_entries.push(json!({
                "name": r.name,
                "icon_key": r.icon_key,
                "rarity": r.rarity,
                "radiant": true,
                "count": r.radiant,
                "revenue": rev,
            }));
        }
        if regular > 0 {
            match r.rarity {
                "gold" => counts[1] += regular,
                "purple" => counts[2] += regular,
                _ => counts[3] += regular,
            }
            let regular_total = r.total.map(|tot| {
                if r.radiant > 0 && sell_radiant {
                    (tot - r.radiant as f64 * r.max_price.unwrap_or_default()).max(0.)
                } else {
                    tot
                }
            });
            let rev = regular_total
                .map(|v| format!("≈{}", number(v.round() as u64, lang)))
                .unwrap_or_else(|| "—".into());
            regular_entries.push(json!({
                "name": r.name,
                "icon_key": r.icon_key,
                "rarity": r.rarity,
                "radiant": false,
                "count": regular,
                "revenue": rev,
            }));
        }
    }
    radiant_entries.extend(regular_entries);
    radiant_entries.truncate(512);
    (radiant_entries, counts)
}

pub(super) fn estimate_fish_panel(doc: &Value, day: &Value, c: &Value) -> SpeciesProjection {
    let mut rows = vec![];
    let mut priced = false;
    let lang = s(c, "lang");
    for (name, q) in items_in(doc, "fish") {
        let item = lookup(c, name);
        let qty = q.as_u64().unwrap_or_default();
        let rarity_str = item["rarity"]
            .as_str()
            .or(doc["fish_rarity"][name].as_str())
            .or(day["fish_rarity"][name].as_str())
            .unwrap_or_default();
        let (rarity, rank) = match rarity_str {
            "gold" => ("gold", 0),
            "purple" => ("purple", 1),
            _ => ("normal", 2),
        };
        let radiant = qty.min(doc["radiant_fish"][name].as_u64().unwrap_or_default());
        let regular = qty - radiant;
        let sell = if c["sellRadiant"] == true { radiant } else { 0 };
        let unit = (0..3)
            .map(|i: usize| {
                item["prices"][i].as_f64().unwrap_or_default()
                    * c["weights"][i].as_f64().unwrap_or_default()
            })
            .sum::<f64>();
        let max_price = item["prices"][2].as_f64();
        let total = max_price.and_then(|max| {
            if regular + sell == 0 {
                return None;
            }
            priced = true;
            Some(regular as f64 * unit + sell as f64 * max)
        });
        let cook = if item["soup"] == true && (rank == 2 || c["all"] == true) {
            regular
        } else {
            0
        };
        rows.push(Row {
            name: item["name"].as_str().unwrap_or(name).to_owned(),
            icon_key: canonical_key(c, name),
            rarity,
            rank,
            count: qty,
            radiant,
            cook,
            unit,
            max_price,
            total,
        });
    }
    if rows.iter().map(|r| r.cook as u128).sum::<u128>() % 2 == 1 {
        if let Some(low) = rows
            .iter_mut()
            .filter(|r| r.cook > 0)
            .min_by(|a, b| a.unit.total_cmp(&b.unit))
        {
            low.cook -= 1;
        }
    }
    let mut sum = 0.;
    for row in &mut rows {
        if let Some(v) = &mut row.total {
            *v += row.cook as f64 * row.unit * (n(c, "multiplier").clamp(1., 5.) - 1.);
            sum += *v;
        }
    }
    rows.sort_by(|a, b| {
        a.rank
            .cmp(&b.rank)
            .then(b.count.cmp(&a.count))
            .then_with(|| {
                b.total
                    .partial_cmp(&a.total)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
    });
    let kinds = rows.len();
    let gold_total: u64 = rows
        .iter()
        .filter(|r| r.rarity == "gold")
        .map(|r| r.count)
        .sum();
    let purple_total: u64 = rows
        .iter()
        .filter(|r| r.rarity == "purple")
        .map(|r| r.count)
        .sum();
    let (entries, counts) = split_entries(&rows, c, lang);
    let legacy_rows = rows
        .into_iter()
        .take(512)
        .map(|r| {
            format!(
                "{}   ·   × {}{}",
                r.name,
                r.count,
                r.total
                    .map(|v| format!("   ·   ≈{}", number(v.round() as u64, lang)))
                    .unwrap_or_default()
            )
        })
        .collect();
    SpeciesProjection {
        income: if priced {
            format!("≈{}", number(sum.round() as u64, lang))
        } else {
            tr(c, "unpriced").to_owned()
        },
        rows: legacy_rows,
        entries,
        counts,
        gold_total,
        purple_total,
        kinds,
    }
}

pub(super) fn estimate_shore_panel(doc: &Value, day: &Value, c: &Value) -> SpeciesProjection {
    let mut rows = vec![];
    let mut priced = false;
    let mut sum = 0.;
    let lang = s(c, "lang");
    for (name, q) in items_in(doc, "species") {
        let item = lookup_shore(c, name);
        let qty = q.as_u64().unwrap_or_default();
        let rarity_str = item["rarity"]
            .as_str()
            .or(doc["species_rarity"][name].as_str())
            .or(day["species_rarity"][name].as_str())
            .unwrap_or_default();
        let (rarity, rank) = match rarity_str {
            "gold" => ("gold", 0),
            "purple" => ("purple", 1),
            _ => ("normal", 2),
        };
        let radiant = qty.min(doc["radiant_species"][name].as_u64().unwrap_or_default());
        let (unit, max_price, total) = shore_value(item, c, qty, radiant);
        if let Some(value) = total {
            priced = true;
            sum += value;
        }
        let display = item["name"]
            .as_str()
            .or(c["names"][name].as_str())
            .unwrap_or(name)
            .to_owned();
        rows.push(Row {
            name: display,
            icon_key: canonical_key(c, name),
            rarity,
            rank,
            count: qty,
            radiant,
            cook: 0,
            unit,
            max_price,
            total,
        });
    }
    rows.sort_by(|a, b| {
        a.rank
            .cmp(&b.rank)
            .then(b.count.cmp(&a.count))
            .then_with(|| {
                b.total
                    .partial_cmp(&a.total)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
    });
    let kinds = rows.len();
    let gold_total: u64 = rows
        .iter()
        .filter(|r| r.rarity == "gold")
        .map(|r| r.count)
        .sum();
    let purple_total: u64 = rows
        .iter()
        .filter(|r| r.rarity == "purple")
        .map(|r| r.count)
        .sum();
    let (entries, counts) = split_entries(&rows, c, lang);
    let legacy_rows = rows
        .into_iter()
        .take(512)
        .map(|r| {
            format!(
                "{}   ·   × {}{}",
                r.name,
                r.count,
                r.total
                    .map(|v| format!("   ·   ≈{}", number(v.round() as u64, lang)))
                    .unwrap_or_default()
            )
        })
        .collect();
    SpeciesProjection {
        income: if priced {
            format!("≈{}", number(sum.round() as u64, lang))
        } else {
            tr(c, "unpriced").to_owned()
        },
        rows: legacy_rows,
        entries,
        counts,
        gold_total,
        purple_total,
        kinds,
    }
}

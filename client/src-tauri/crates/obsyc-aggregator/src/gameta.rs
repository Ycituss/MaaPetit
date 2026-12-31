//! Multi-server Community Market adapter for gameta.gg (Asia / US / EU / CHT).
//!
//! Fetches public JSON feeds from `https://gameta.gg/petit-planet/api/*` through
//! `AggregatorState` protections (concurrency semaphore, single-flight dedup,
//! exponential backoff, stale fallback, LRU cache, and status counters) and
//! normalizes them into the `AggregatorListData` / `AggregatorItem` contract.

use super::{
    bounded_text, market_window, AggregatorEndpoint, AggregatorError, AggregatorFetchRequest,
    AggregatorFetchResponse, AggregatorState, Normalized,
};
use futures_util::future::{join_all, BoxFuture, Shared};
use serde_json::{json, Value};
use std::{
    collections::{BTreeSet, HashMap, VecDeque},
    sync::{Arc, OnceLock},
};

pub(super) const GAMETA_ORIGIN: &str = "https://gameta.gg";
const RAW_CACHE_CAPACITY: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum GametaRawKind {
    Market,
    GlennCatalog,
    GlennItem,
    Listings,
    Requests,
}

impl GametaRawKind {
    pub(super) fn matches_endpoint(self, endpoint: AggregatorEndpoint) -> bool {
        match self {
            Self::Market => matches!(
                endpoint,
                AggregatorEndpoint::VegetablePreset
                    | AggregatorEndpoint::VegetablePrices
                    | AggregatorEndpoint::VegetableExport
            ),
            Self::GlennCatalog | Self::GlennItem => endpoint == AggregatorEndpoint::ShopItems,
            Self::Listings => endpoint == AggregatorEndpoint::ConsignmentItems,
            Self::Requests => endpoint == AggregatorEndpoint::WantedItems,
        }
    }
}

#[derive(Clone)]
pub(super) struct GametaRawEntry {
    pub(super) kind: GametaRawKind,
    pub(super) fetched_at: i64,
    pub(super) expires_at: i64,
    pub(super) cooldown_until: i64,
    pub(super) value: Value,
}

#[derive(Clone)]
pub(super) struct GametaRawResult {
    pub(super) entry: GametaRawEntry,
    pub(super) from_cache: bool,
    pub(super) stale: bool,
    pub(super) degraded_reason: Option<String>,
    pub(super) upstream_status: Option<u16>,
}

pub(super) type RawFlight = Shared<BoxFuture<'static, Result<GametaRawResult, AggregatorError>>>;

#[derive(Default)]
pub(super) struct GametaRawCache {
    entries: HashMap<String, GametaRawEntry>,
    lru: VecDeque<String>,
}

impl GametaRawCache {
    pub(super) fn get_fresh(
        &mut self,
        key: &str,
        now: i64,
    ) -> Option<GametaRawEntry> {
        let valid = self
            .entries
            .get(key)
            .is_some_and(|e| now < e.expires_at);
        if !valid {
            return None;
        }
        self.lru.retain(|k| k != key);
        self.lru.push_back(key.to_owned());
        self.entries.get(key).cloned()
    }

    pub(super) fn get_stale(&self, key: &str) -> Option<GametaRawEntry> {
        self.entries.get(key).cloned()
    }

    pub(super) fn insert(&mut self, key: String, entry: GametaRawEntry, now: i64) {
        self.lru.retain(|k| k != &key);
        self.lru.push_back(key.clone());
        self.entries.insert(key, entry);
        if self.entries.len() > RAW_CACHE_CAPACITY {
            self.entries.retain(|_, v| v.expires_at > now);
            self.lru.retain(|k| self.entries.contains_key(k));
        }
        while self.entries.len() > RAW_CACHE_CAPACITY {
            if let Some(evicted) = self.lru.pop_front() {
                self.entries.remove(&evicted);
            } else {
                break;
            }
        }
    }

    pub(super) fn clear_all(&mut self) {
        self.entries.clear();
        self.lru.clear();
    }

    pub(super) fn clear_for_endpoints(&mut self, endpoints: &[AggregatorEndpoint]) {
        self.entries
            .retain(|_, v| !endpoints.iter().any(|e| v.kind.matches_endpoint(*e)));
        self.lru.retain(|k| self.entries.contains_key(k));
    }

}

pub(super) struct GametaRawRequest<'a> {
    pub(super) path: &'a str,
    pub(super) kind: GametaRawKind,
    pub(super) ttl_ms: i64,
    pub(super) force_refresh: bool,
    pub(super) window_key: &'a str,
}

struct FetchOutcome {
    data: Value,
    from_cache: bool,
    stale: bool,
    degraded_reason: Option<String>,
    upstream_status: Option<u16>,
    fetched_at: i64,
    expires_at: i64,
    cooldown_until: i64,
}

impl FetchOutcome {
    fn from_raw(raw: &GametaRawResult, data: Value) -> Self {
        Self {
            data,
            from_cache: raw.from_cache,
            stale: raw.stale,
            degraded_reason: raw.degraded_reason.clone(),
            upstream_status: raw.upstream_status,
            fetched_at: raw.entry.fetched_at,
            expires_at: raw.entry.expires_at,
            cooldown_until: raw.entry.cooldown_until,
        }
    }

    fn static_empty(data: Value, now: i64, ttl_ms: i64) -> Self {
        Self {
            data,
            from_cache: true,
            stale: false,
            degraded_reason: None,
            upstream_status: Some(200),
            fetched_at: now,
            expires_at: now + ttl_ms,
            cooldown_until: now,
        }
    }
}

fn item_names_map() -> &'static HashMap<u64, String> {
    static MAP: OnceLock<HashMap<u64, String>> = OnceLock::new();
    MAP.get_or_init(|| {
        let raw: HashMap<String, String> =
            serde_json::from_str(include_str!("../../../../src/data/gametaItemNames.json"))
                .unwrap_or_default();
        raw.into_iter()
            .filter_map(|(k, v)| k.parse::<u64>().ok().map(|id| (id, v)))
            .collect()
    })
}

pub(super) fn resolve_item_name(id: u64) -> String {
    item_names_map()
        .get(&id)
        .cloned()
        .unwrap_or_else(|| format!("#{id}"))
}

fn json_id_str(val: Option<&Value>) -> Option<String> {
    match val {
        Some(Value::String(s)) => {
            let trimmed = s.trim();
            (!trimmed.is_empty()).then(|| trimmed.to_owned())
        }
        Some(Value::Number(n)) => Some(n.to_string()),
        _ => None,
    }
}

pub(super) fn search_item_catalog(search: &str, limit: usize) -> Value {
    let terms = split_search_terms(search);
    if terms.is_empty() || limit == 0 {
        return json!({ "items": [] });
    }
    let mut matched: Vec<(u8, u64, &str)> = item_names_map()
        .iter()
        .filter_map(|(&id, name)| glenn_search_rank(id, name, &terms).map(|rank| (rank, id, name.as_str())))
        .collect();
    matched.sort_by_key(|(rank, id, _)| (*rank, *id));
    let items: Vec<Value> = matched
        .into_iter()
        .take(limit)
        .map(|(_, id, name)| {
            json!({
                "id": id.to_string(),
                "itemName": name,
            })
        })
        .collect();
    json!({ "items": items })
}

fn split_search_terms(search: &str) -> Vec<String> {
    search
        .trim()
        .split('|')
        .map(|term| term.trim().to_lowercase())
        .filter(|term| !term.is_empty())
        .collect()
}

pub(super) fn matches_search_terms(haystack: &str, search: &str) -> bool {
    let terms = split_search_terms(search);
    if terms.is_empty() {
        return true;
    }
    let hay = haystack.to_lowercase();
    terms.iter().any(|term| hay.contains(term.as_str()))
}

/// Rank a Glenn's Goods item against search terms:
/// 0 = exact name or `#id` / `id` match, 1 = prefix match, 2 = substring match.
pub(super) fn glenn_search_rank(id: u64, name: &str, terms: &[String]) -> Option<u8> {
    if terms.is_empty() {
        return Some(2);
    }
    let name_lower = name.to_lowercase();
    let id_hash = format!("#{id}");
    let id_plain = id.to_string();
    if terms
        .iter()
        .any(|t| name_lower == *t || id_hash == *t || id_plain == *t)
    {
        return Some(0);
    }
    if terms.iter().any(|t| name_lower.starts_with(t.as_str())) {
        return Some(1);
    }
    if terms
        .iter()
        .any(|t| name_lower.contains(t.as_str()) || id_hash.contains(t.as_str()))
    {
        return Some(2);
    }
    None
}

pub(super) fn paginate(items: Vec<Value>, page: usize, limit: usize) -> Value {
    let total = items.len();
    let total_pages = if total == 0 {
        0
    } else {
        total.div_ceil(limit.max(1))
    };
    let start = page.saturating_sub(1).saturating_mul(limit);
    let sliced: Vec<Value> = if start >= total {
        Vec::new()
    } else {
        items.into_iter().skip(start).take(limit).collect()
    };
    json!({
        "items": sliced,
        "pagination": {
            "page": page,
            "limit": limit,
            "total": total,
            "totalPages": total_pages,
        }
    })
}

pub(super) fn extract_market_rows(
    market: &Value,
    crop_filter: &str,
    search: &str,
    sort_asc: bool,
) -> (Vec<String>, Vec<Value>) {
    let planets = market
        .get("planets")
        .and_then(|v| v.as_array())
        .map(Vec::as_slice)
        .unwrap_or(&[]);

    let mut all_crops = BTreeSet::new();
    let mut rows: Vec<(i64, Value)> = Vec::new();

    for planet in planets {
        if planet.get("current").and_then(|v| v.as_bool()) != Some(true) {
            continue;
        }
        let Some(gm) = planet.get("greenmarket") else {
            continue;
        };
        if gm.get("open").and_then(|v| v.as_bool()) == Some(false) {
            continue;
        }
        let Some(crops) = gm.get("crops").and_then(|v| v.as_array()) else {
            continue;
        };
        let code = planet
            .get("code")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim();
        let pid = planet
            .get("id")
            .and_then(|v| v.as_str())
            .unwrap_or(code);
        let planet_name = planet
            .get("planet")
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
            .or_else(|| {
                planet
                    .get("name")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty())
            })
            .unwrap_or(code);

        let mut crop_entries: Vec<(String, i64, Option<i64>)> = Vec::new();
        for c in crops {
            let Some(cid) = c.get("item_id").and_then(|v| v.as_u64()) else {
                continue;
            };
            let coin = c.get("coin").and_then(|v| v.as_i64()).unwrap_or(0);
            let pct = c.get("pct").and_then(|v| v.as_i64());
            if coin <= 0 {
                continue;
            }
            let cname = resolve_item_name(cid);
            all_crops.insert(cname.clone());
            crop_entries.push((cname, coin, pct));
        }
        if crop_entries.is_empty() {
            continue;
        }

        let filtered: Vec<(String, i64, Option<i64>)> = if crop_filter.is_empty() {
            crop_entries
        } else {
            crop_entries
                .into_iter()
                .filter(|(name, _, _)| name == crop_filter)
                .collect()
        };
        if filtered.is_empty() {
            continue;
        }

        let mut best_coin = 0_i64;
        let mut best_name = String::new();
        let mut crops_json = Vec::with_capacity(filtered.len());
        let mut search_blob = format!("{code} {planet_name}");
        for (cname, coin, pct) in &filtered {
            let mut crop = json!({ "crop": cname, "price": coin });
            if let Some(pct) = pct {
                crop["pct"] = json!(pct);
            }
            crops_json.push(crop);
            search_blob.push(' ');
            search_blob.push_str(cname);
            if *coin > best_coin {
                best_coin = *coin;
                best_name = cname.clone();
            }
        }

        if !matches_search_terms(&search_blob, search) {
            continue;
        }

        let crops_data = serde_json::to_string(&crops_json).unwrap_or_else(|_| "[]".into());
        rows.push((
            best_coin,
            json!({
                "id": format!("gm-{pid}"),
                "star_code": code,
                "author_name": planet_name,
                "related_name": best_name,
                "related_value": best_coin,
                "price": best_coin,
                "crops_data": crops_data,
                "status": "active",
            }),
        ));
    }

    if sort_asc {
        rows.sort_by_key(|(price, _)| *price);
    } else {
        rows.sort_by_key(|(price, _)| std::cmp::Reverse(*price));
    }

    let items = rows.into_iter().map(|(_, v)| v).collect();
    (all_crops.into_iter().collect(), items)
}

pub(super) fn extract_consignment_rows(raw: &Value, search: &str) -> Vec<Value> {
    let listings = raw
        .get("listings")
        .and_then(|v| v.as_array())
        .map(Vec::as_slice)
        .unwrap_or(&[]);

    let mut items: Vec<Value> = Vec::new();
    let mut seen_ids: HashMap<String, usize> = HashMap::new();
    for (idx, entry) in listings.iter().enumerate() {
        let is_sold = !matches!(entry.get("sold"), None | Some(Value::Null) | Some(Value::Bool(false)));
        if is_sold {
            continue;
        }
        let Some(item_id) = entry.get("item").and_then(|v| v.as_u64()) else {
            continue;
        };
        let name = resolve_item_name(item_id);
        let code = entry.get("code").and_then(|v| v.as_str()).unwrap_or("").trim();
        let author = entry
            .get("name")
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
            .or_else(|| {
                entry
                    .get("planet")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty())
            })
            .unwrap_or(code);
        let hay = format!("{name} {code} {author} #{item_id}");
        if !matches_search_terms(&hay, search) {
            continue;
        }
        let id = json_id_str(entry.get("id"))
            .or_else(|| (!code.is_empty()).then(|| code.to_owned()))
            .unwrap_or_else(|| idx.to_string());
        let base_id = match entry.get("slot").and_then(|v| v.as_u64()) {
            Some(slot) => format!("rack-{id}-s{slot}"),
            None => format!("rack-{id}"),
        };
        let seen = seen_ids.entry(base_id.clone()).or_insert(0);
        *seen += 1;
        let unique_id = if *seen == 1 {
            base_id
        } else {
            format!("{base_id}-{seen}")
        };
        let count = entry.get("n").and_then(|v| v.as_i64()).unwrap_or(1);
        let price = entry.get("price").and_then(|v| v.as_i64());
        let added = entry
            .get("added")
            .or_else(|| entry.get("checked"))
            .and_then(|v| v.as_str())
            .unwrap_or("");
        items.push(json!({
            "id": unique_id,
            "item_name": name,
            "item_count": count,
            "price": price,
            "star_code": code,
            "author_name": author,
            "created_at": added,
            "status": "active",
        }));
    }
    items
}

pub(super) fn extract_wanted_rows(raw: &Value, search: &str) -> Vec<Value> {
    let requests = raw
        .get("requests")
        .and_then(|v| v.as_array())
        .map(Vec::as_slice)
        .unwrap_or(&[]);

    let mut items: Vec<Value> = Vec::new();
    let mut seen_ids: HashMap<String, usize> = HashMap::new();
    for (idx, entry) in requests.iter().enumerate() {
        let want = entry
            .get("want")
            .and_then(|v| v.as_array())
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let Some(first) = want.first().and_then(|v| v.as_array()) else {
            continue;
        };
        let Some(first_id) = first.first().and_then(|v| v.as_u64()) else {
            continue;
        };
        let first_qty = first.get(1).and_then(|v| v.as_i64()).unwrap_or(1);
        let first_name = resolve_item_name(first_id);

        let mut extra_parts: Vec<String> = Vec::new();
        for pair in want.iter().skip(1) {
            if let Some(arr) = pair.as_array() {
                if let Some(iid) = arr.first().and_then(|v| v.as_u64()) {
                    let qty = arr.get(1).and_then(|v| v.as_i64()).unwrap_or(1);
                    extra_parts.push(format!("{} ×{}", resolve_item_name(iid), qty));
                }
            }
        }

        let uid = entry.get("uid").and_then(|v| v.as_str()).unwrap_or("").trim();
        let author = entry
            .get("name")
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(uid);
        let hay = format!("{first_name} #{first_id} {} {uid} {author}", extra_parts.join(" "));
        if !matches_search_terms(&hay, search) {
            continue;
        }

        let give = entry.get("give");
        let give_kind = give
            .and_then(|g| g.get("kind"))
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let price = if give_kind == "dough" {
            give.and_then(|g| g.get("n")).and_then(|v| v.as_i64())
        } else {
            None
        };

        let notes = extra_parts.join(", ");
        let id = json_id_str(entry.get("id"))
            .or_else(|| (!uid.is_empty()).then(|| uid.to_owned()))
            .unwrap_or_else(|| idx.to_string());
        let base_id = format!("req-{id}");
        let seen = seen_ids.entry(base_id.clone()).or_insert(0);
        *seen += 1;
        let unique_id = if *seen == 1 {
            base_id
        } else {
            format!("{base_id}-{seen}")
        };
        let at = entry.get("at").and_then(|v| v.as_str()).unwrap_or("");
        items.push(json!({
            "id": unique_id,
            "item_name": first_name,
            "item_count": first_qty,
            "price": price,
            "author_uid": uid,
            "author_name": author,
            "notes": notes,
            "created_at": at,
            "status": "active",
        }));
    }
    items
}

pub(super) fn match_glenn_catalog_items(
    glenn_items: &[Value],
    search: &str,
) -> Vec<(u64, String, i64, i64)> {
    let terms = split_search_terms(search);
    let mut matched: Vec<(u8, i64, u64, String, i64)> = Vec::new();
    for entry in glenn_items {
        let Some(id) = entry.get("id").and_then(|v| v.as_u64()) else {
            continue;
        };
        let name = resolve_item_name(id);
        let Some(rank) = glenn_search_rank(id, &name, &terms) else {
            continue;
        };
        let price = entry.get("price").and_then(|v| v.as_i64()).unwrap_or(0);
        let count = entry.get("n").and_then(|v| v.as_i64()).unwrap_or(0);
        matched.push((rank, count, id, name, price));
    }
    // Exact matches (rank 0) and prefix matches (rank 1) always sort ahead of substring matches (rank 2).
    matched.sort_by_key(|(rank, count, id, _, _)| (*rank, *count, *id));
    matched
        .into_iter()
        .map(|(_, count, id, name, price)| (id, name, price, count))
        .collect()
}

struct GametaCtx<'a> {
    server: &'a str,
    search: String,
    crop: String,
    sort_asc: bool,
    force: bool,
    window: String,
    n: &'a Normalized,
}

async fn fetch_vegetable_preset(
    state: &Arc<AggregatorState>,
    ctx: &GametaCtx<'_>,
) -> Result<FetchOutcome, AggregatorError> {
    let path = format!("/petit-planet/api/planets/market?server={}", ctx.server);
    let raw = state
        .fetch_gameta_raw(GametaRawRequest {
            path: &path,
            kind: GametaRawKind::Market,
            ttl_ms: 90_000,
            force_refresh: ctx.force,
            window_key: &ctx.window,
        })
        .await?;
    let (crops, _) = extract_market_rows(&raw.entry.value, "", "", false);
    Ok(FetchOutcome::from_raw(
        &raw,
        json!({ "crops": crops, "locked": false }),
    ))
}

async fn fetch_vegetable_prices(
    state: &Arc<AggregatorState>,
    ctx: &GametaCtx<'_>,
) -> Result<FetchOutcome, AggregatorError> {
    let path = format!("/petit-planet/api/planets/market?server={}", ctx.server);
    let raw = state
        .fetch_gameta_raw(GametaRawRequest {
            path: &path,
            kind: GametaRawKind::Market,
            ttl_ms: 90_000,
            force_refresh: ctx.force,
            window_key: &ctx.window,
        })
        .await?;
    let (_, items) = extract_market_rows(&raw.entry.value, &ctx.crop, &ctx.search, ctx.sort_asc);
    Ok(FetchOutcome::from_raw(
        &raw,
        paginate(items, ctx.n.page, ctx.n.limit),
    ))
}

async fn fetch_vegetable_export(
    state: &Arc<AggregatorState>,
    ctx: &GametaCtx<'_>,
) -> Result<FetchOutcome, AggregatorError> {
    let path = format!("/petit-planet/api/planets/market?server={}", ctx.server);
    let raw = state
        .fetch_gameta_raw(GametaRawRequest {
            path: &path,
            kind: GametaRawKind::Market,
            ttl_ms: 90_000,
            force_refresh: ctx.force,
            window_key: &ctx.window,
        })
        .await?;
    let (_, items) = extract_market_rows(&raw.entry.value, &ctx.crop, &ctx.search, false);
    let lines: Vec<String> = items
        .into_iter()
        .take(20)
        .map(|item| {
            let crop = item
                .get("related_name")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let price = item
                .get("related_value")
                .and_then(|v| v.as_i64())
                .unwrap_or(0);
            let code = item
                .get("star_code")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            format!("{crop}: {price} · {code}")
        })
        .collect();
    let mut outcome = FetchOutcome::from_raw(&raw, json!({ "text": lines.join("\n") }));
    outcome.expires_at = outcome.expires_at.min(outcome.fetched_at + 30_000);
    Ok(outcome)
}

async fn fetch_shop_items(
    state: &Arc<AggregatorState>,
    ctx: &GametaCtx<'_>,
) -> Result<FetchOutcome, AggregatorError> {
    let catalog_path = format!("/petit-planet/api/planets/glenn?server={}", ctx.server);
    let catalog_raw = state
        .fetch_gameta_raw(GametaRawRequest {
            path: &catalog_path,
            kind: GametaRawKind::GlennCatalog,
            ttl_ms: 120_000,
            force_refresh: ctx.force,
            window_key: &ctx.window,
        })
        .await?;
    let glenn_items = catalog_raw
        .entry
        .value
        .get("items")
        .and_then(|v| v.as_array())
        .map(Vec::as_slice)
        .unwrap_or(&[]);

    if ctx.search.is_empty() {
        let mut catalog_rows: Vec<(i64, Value)> = Vec::new();
        for entry in glenn_items {
            let Some(id) = entry.get("id").and_then(|v| v.as_u64()) else {
                continue;
            };
            let price = entry.get("price").and_then(|v| v.as_i64()).unwrap_or(0);
            let planet_count = entry.get("n").and_then(|v| v.as_i64()).unwrap_or(0);
            let name = resolve_item_name(id);
            catalog_rows.push((
                planet_count,
                json!({
                    "id": format!("glenn-cat-{id}"),
                    "item_name": name,
                    "price": price,
                    "item_count": planet_count,
                    "author_name": format!("{} ({})", ctx.server.to_uppercase(), planet_count),
                    "gameta_catalog_item": true,
                    "status": "active",
                }),
            ));
        }
        catalog_rows.sort_by_key(|(count, _)| *count);
        let items = catalog_rows.into_iter().map(|(_, v)| v).collect();
        return Ok(FetchOutcome::from_raw(
            &catalog_raw,
            paginate(items, ctx.n.page, ctx.n.limit),
        ));
    }

    let mut matched = match_glenn_catalog_items(glenn_items, &ctx.search);
    // A catalog drill-down requests one exact item and pages through all its sellers.
    let exact_id = ctx.search.strip_prefix('#').and_then(|s| s.parse::<u64>().ok());
    if let Some(id) = exact_id {
        matched.retain(|entry| entry.0 == id);
    }
    let mut seller_cards: Vec<Value> = Vec::new();
    let mut all_from_cache = catalog_raw.from_cache;
    let mut any_stale = catalog_raw.stale;
    let mut degraded_reason = catalog_raw.degraded_reason.clone();
    let mut upstream_status = catalog_raw.upstream_status;
    let mut fetched_at = catalog_raw.entry.fetched_at;
    let mut expires_at = catalog_raw.entry.expires_at;
    let mut cooldown_until = catalog_raw.entry.cooldown_until;

    let top_matches: Vec<(u64, String, i64, i64)> = matched.into_iter().take(4).collect();
    let attempted = top_matches.len();
    let mut succeeded = 0_usize;
    let mut last_error: Option<AggregatorError> = None;

    // Fetch up to 4 top-ranked Glenn items concurrently (bounded by `upstream_semaphore`).
    let results = join_all(top_matches.iter().map(|(id, _, _, _)| {
        let item_path = format!(
            "/petit-planet/api/planets/glenn/item?server={}&id={id}",
            ctx.server
        );
        let window = ctx.window.as_str();
        let force = ctx.force;
        async move {
            state
                .fetch_gameta_raw(GametaRawRequest {
                    path: &item_path,
                    kind: GametaRawKind::GlennItem,
                    ttl_ms: 120_000,
                    force_refresh: force,
                    window_key: window,
                })
                .await
        }
    }))
    .await;

    for ((id, name, default_price, _), seller_result) in top_matches.into_iter().zip(results) {
        match seller_result {
            Ok(seller_raw) => {
                succeeded += 1;
                all_from_cache &= seller_raw.from_cache;
                if seller_raw.stale {
                    any_stale = true;
                    if degraded_reason.is_none() {
                        degraded_reason = seller_raw.degraded_reason.clone();
                    }
                    upstream_status = seller_raw.upstream_status;
                }
                if !seller_raw.from_cache {
                    fetched_at = fetched_at.max(seller_raw.entry.fetched_at);
                }
                cooldown_until = cooldown_until.max(seller_raw.entry.cooldown_until);
                expires_at = expires_at.min(seller_raw.entry.expires_at);

                if let Some(sellers) = seller_raw
                    .entry
                    .value
                    .get("sellers")
                    .and_then(|v| v.as_array())
                {
                    let limit = if exact_id.is_some() { sellers.len() } else { 30 };
                    for (idx, seller) in sellers.iter().take(limit).enumerate() {
                        let code = seller
                            .get("code")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .trim();
                        let sid = json_id_str(seller.get("id"))
                            .or_else(|| (!code.is_empty()).then(|| code.to_owned()))
                            .unwrap_or_else(|| idx.to_string());
                        let price = seller
                            .get("price")
                            .and_then(|v| v.as_i64())
                            .unwrap_or(default_price);
                        seller_cards.push(json!({
                            "id": format!("glenn-{id}-{sid}"),
                            "item_name": name,
                            "price": price,
                            "item_count": 1,
                            "star_code": code,
                            "author_name": format!("gameta · {}", ctx.server.to_uppercase()),
                            "status": "active",
                        }));
                    }
                }
            }
            Err(err) => {
                last_error = Some(err);
            }
        }
    }

    if attempted > 0 && succeeded == 0 {
        return Err(last_error.unwrap_or_else(|| AggregatorError::upstream(503, 0)));
    }

    Ok(FetchOutcome {
        data: paginate(seller_cards, ctx.n.page, ctx.n.limit),
        from_cache: all_from_cache,
        stale: any_stale,
        degraded_reason,
        upstream_status,
        fetched_at,
        expires_at,
        cooldown_until,
    })
}

async fn fetch_consignment_items(
    state: &Arc<AggregatorState>,
    ctx: &GametaCtx<'_>,
) -> Result<FetchOutcome, AggregatorError> {
    let path = format!("/petit-planet/api/trading/listings?server={}", ctx.server);
    let raw = state
        .fetch_gameta_raw(GametaRawRequest {
            path: &path,
            kind: GametaRawKind::Listings,
            ttl_ms: 90_000,
            force_refresh: ctx.force,
            window_key: &ctx.window,
        })
        .await?;
    let items = extract_consignment_rows(&raw.entry.value, &ctx.search);
    Ok(FetchOutcome::from_raw(
        &raw,
        paginate(items, ctx.n.page, ctx.n.limit),
    ))
}

async fn fetch_wanted_items(
    state: &Arc<AggregatorState>,
    ctx: &GametaCtx<'_>,
) -> Result<FetchOutcome, AggregatorError> {
    let path = format!("/petit-planet/api/trading/requests?server={}", ctx.server);
    let raw = state
        .fetch_gameta_raw(GametaRawRequest {
            path: &path,
            kind: GametaRawKind::Requests,
            ttl_ms: 90_000,
            force_refresh: ctx.force,
            window_key: &ctx.window,
        })
        .await?;
    let items = extract_wanted_rows(&raw.entry.value, &ctx.search);
    Ok(FetchOutcome::from_raw(
        &raw,
        paginate(items, ctx.n.page, ctx.n.limit),
    ))
}

pub(super) async fn fetch_gameta(
    state: &Arc<AggregatorState>,
    request: &AggregatorFetchRequest,
    n: &Normalized,
    server: &str,
) -> Result<AggregatorFetchResponse, AggregatorError> {
    let endpoint = n.endpoint;
    let now = state.now();
    let ctx = GametaCtx {
        server,
        search: bounded_text(&request.search, 64),
        crop: bounded_text(&request.crop, 32),
        sort_asc: request.order.as_deref() == Some("asc"),
        force: request.force_refresh == Some(true),
        window: market_window(n.source, endpoint, now),
        n,
    };

    let outcome = match endpoint {
        AggregatorEndpoint::VegetablePreset => fetch_vegetable_preset(state, &ctx).await?,
        AggregatorEndpoint::VegetablePrices => fetch_vegetable_prices(state, &ctx).await?,
        AggregatorEndpoint::VegetableExport => fetch_vegetable_export(state, &ctx).await?,
        AggregatorEndpoint::ShopItems => fetch_shop_items(state, &ctx).await?,
        AggregatorEndpoint::ConsignmentItems => fetch_consignment_items(state, &ctx).await?,
        AggregatorEndpoint::WantedItems => fetch_wanted_items(state, &ctx).await?,
        AggregatorEndpoint::FeaturedFlowers => {
            FetchOutcome::static_empty(paginate(Vec::new(), n.page, n.limit), now, 120_000)
        }
        AggregatorEndpoint::ShopHot => {
            FetchOutcome::static_empty(json!({ "searched": [], "copied": [] }), now, 120_000)
        }
        AggregatorEndpoint::ShopItemCatalog => {
            FetchOutcome::static_empty(search_item_catalog(&ctx.search, n.limit), now, 300_000)
        }
        AggregatorEndpoint::MyPosts => {
            FetchOutcome::static_empty(json!({ "items": [] }), now, 0)
        }
        AggregatorEndpoint::WantedOffers => {
            FetchOutcome::static_empty(json!({ "offers": [] }), now, 0)
        }
    };

    let source = if outcome.stale {
        "stale_fallback"
    } else if outcome.from_cache {
        "memory_cache"
    } else {
        "network_fresh"
    };

    Ok(AggregatorFetchResponse {
        endpoint,
        cache_key: n.key.clone(),
        source: source.into(),
        stale: outcome.stale,
        degraded_reason: outcome.degraded_reason,
        fetched_at: outcome.fetched_at,
        expires_at: outcome.expires_at,
        cooldown_until: outcome.cooldown_until,
        etag: None,
        upstream_status: outcome.upstream_status,
        window_key: ctx.window,
        data: outcome.data,
    })
}

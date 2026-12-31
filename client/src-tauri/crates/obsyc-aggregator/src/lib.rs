//! Aggregator requests, icon retrieval and persistent caching.

//! Controlled aggregation. IPC and HTTP share this process-local cache host.
use chrono::{DateTime, NaiveDateTime, Utc};
use futures_util::{future::{BoxFuture, FutureExt, Shared}, StreamExt};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, HashMap, VecDeque},
    io::Read,
    path::PathBuf,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, OnceLock,
    },
    time::Duration,
};
use tokio::sync::{Mutex, Semaphore};

mod gameta;

const ORIGIN: &str = "https://xbgd.sanha2333.cn";
const CAPACITY: usize = 120;
const CATALOG_CAPACITY: usize = 32;
const COOLDOWN: i64 = 8_000;
const MAX_BYTES: usize = 16 * 1024 * 1024;
const SNAPSHOT_BYTES: usize = 1536 * 1024;
const SNAPSHOT_ENTRIES: usize = 32;
const ICON_BYTES: usize = 2 * 1024 * 1024;
/// 成批下载时同时下的张数，比 `icon_semaphore` 少一张，页面上的图标不用等。
const ICON_DOWNLOADS: usize = 3;
const ICON_FAILURES: usize = 9;
const ICON_ORIGIN: &str = "https://patchwiki.biligame.com/images/xbgd/";
/// Upper bound per channel; batch publishes share one token, so this is rarely reached.
const MY_POSTS_TOKENS_PER_GROUP: usize = 200;

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AggregatorEndpoint {
    #[default]
    ShopItems,
    ShopHot,
    ShopItemCatalog,
    VegetablePreset,
    VegetablePrices,
    VegetableExport,
    FeaturedFlowers,
    ConsignmentItems,
    WantedItems,
    WantedOffers,
    MyPosts,
}
impl AggregatorEndpoint {
    pub fn name(self) -> &'static str {
        match self {
            Self::ShopItems => "shop_items",
            Self::ShopHot => "shop_hot",
            Self::ShopItemCatalog => "shop_item_catalog",
            Self::VegetablePreset => "vegetable_preset",
            Self::VegetablePrices => "vegetable_prices",
            Self::VegetableExport => "vegetable_export",
            Self::FeaturedFlowers => "featured_flowers",
            Self::ConsignmentItems => "consignment_items",
            Self::WantedItems => "wanted_items",
            Self::WantedOffers => "wanted_offers",
            Self::MyPosts => "my_posts",
        }
    }
    fn path(self) -> &'static str {
        match self {
            Self::ShopItems => "/api/shop/shop/items",
            Self::ShopHot => "/api/shop/shop/items/hot",
            Self::ShopItemCatalog => "/api/shop/item-catalog/search",
            Self::VegetablePreset => "/api/admin/vegetable-preset/public",
            Self::VegetablePrices => "/api/tickets",
            Self::VegetableExport => "/api/tickets/vegetable-prices/export",
            Self::FeaturedFlowers => "/api/featured-flowers",
            Self::ConsignmentItems => "/api/shop/consignment/items",
            Self::WantedItems => "/api/shop/wanted/items",
            Self::WantedOffers => "/api/shop/wanted/items",
            Self::MyPosts => "/api/my-posts",
        }
    }
    fn parse(s: &str) -> Result<Self, AggregatorError> {
        serde_json::from_value(json!(s)).map_err(|_| AggregatorError::invalid("Unknown endpoint"))
    }
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AggregatorSource {
    #[default]
    Cn,
    GametaAsia,
    GametaUs,
    GametaEu,
    GametaCht,
}
impl AggregatorSource {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Cn => "cn",
            Self::GametaAsia => "gameta_asia",
            Self::GametaUs => "gameta_us",
            Self::GametaEu => "gameta_eu",
            Self::GametaCht => "gameta_cht",
        }
    }
    pub(crate) fn gameta_server(self) -> Option<&'static str> {
        match self {
            Self::Cn => None,
            Self::GametaAsia => Some("asia"),
            Self::GametaUs => Some("us"),
            Self::GametaEu => Some("eu"),
            Self::GametaCht => Some("cht"),
        }
    }
}

/// Omitted for the original per-listing feed used by notifications and detailed filters.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "camelCase", deny_unknown_fields)]
pub enum ShopQuery {
    Products {
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        filters: BTreeMap<String, String>,
    },
    Sellers { name: String, offset: u32 },
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct AggregatorFetchRequest {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shop: Option<ShopQuery>,
    pub endpoint: AggregatorEndpoint,
    pub page: Option<i64>,
    pub limit: Option<i64>,
    pub search: Option<String>,
    pub crop: Option<String>,
    pub flower: Option<String>,
    pub sort: Option<String>,
    pub order: Option<String>,
    pub habitat: Option<bool>,
    pub cursor: Option<String>,
    pub days: Option<i64>,
    pub force_refresh: Option<bool>,
    pub id: Option<String>,
    pub owner_token: Option<String>,
    /// Only for `my_posts`: owner tokens this device holds, grouped like the site expects.
    pub owner_tokens: Option<AggregatorOwnerTokens>,
    /// Data source: `"cn"` (default xbgd.sanha2333.cn) or `"gameta_asia"` / `"gameta_us"` / `"gameta_eu"` / `"gameta_cht"`.
    #[serde(default)]
    pub source: Option<AggregatorSource>,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct AggregatorOwnerTokens {
    #[serde(default)]
    pub tickets: Vec<String>,
    #[serde(default)]
    pub shop: Vec<String>,
    #[serde(default)]
    pub wanted: Vec<String>,
    #[serde(default)]
    pub consignment: Vec<String>,
    #[serde(default)]
    pub featured_flowers: Vec<String>,
}
impl AggregatorOwnerTokens {
    fn is_empty(&self) -> bool {
        self.groups().iter().all(|group| group.is_empty())
    }
    fn groups(&self) -> [&Vec<String>; 5] {
        [&self.tickets, &self.shop, &self.wanted, &self.consignment, &self.featured_flowers]
    }
}
/// Trim, drop empties and duplicates, and bound every group before anything leaves the process.
fn normalize_owner_tokens(tokens: &AggregatorOwnerTokens) -> Result<AggregatorOwnerTokens, AggregatorError> {
    let group = |values: &Vec<String>| -> Result<Vec<String>, AggregatorError> {
        let mut out: Vec<String> = Vec::new();
        for value in values {
            let value = value.trim();
            if value.is_empty() {
                continue;
            }
            if value.len() > 512 {
                return Err(AggregatorError::invalid("Invalid owner token"));
            }
            if !out.iter().any(|v| v == value) {
                if out.len() >= MY_POSTS_TOKENS_PER_GROUP {
                    return Err(AggregatorError::invalid("Too many owner tokens"));
                }
                out.push(value.to_owned());
            }
        }
        Ok(out)
    };
    Ok(AggregatorOwnerTokens {
        tickets: group(&tokens.tickets)?,
        shop: group(&tokens.shop)?,
        wanted: group(&tokens.wanted)?,
        consignment: group(&tokens.consignment)?,
        featured_flowers: group(&tokens.featured_flowers)?,
    })
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AggregatorFetchResponse {
    pub endpoint: AggregatorEndpoint,
    pub cache_key: String,
    pub source: String,
    pub stale: bool,
    pub degraded_reason: Option<String>,
    pub fetched_at: i64,
    pub expires_at: i64,
    pub cooldown_until: i64,
    pub etag: Option<String>,
    pub upstream_status: Option<u16>,
    pub window_key: String,
    pub data: Value,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AggregatorCacheStatus {
    memory_entries: usize,
    disk_entries: usize,
    in_flight_requests: usize,
    backoff_until: Option<i64>,
    total_upstream_requests: u64,
    total_cache_hits: u64,
    total_not_modified_hits: u64,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AggregatorError {
    pub code: String,
    pub message: String,
    pub retry_after_ms: i64,
    #[serde(skip)]
    pub status: u16,
}
impl AggregatorError {
    fn invalid(message: &str) -> Self {
        Self {
            code: "INVALID_REQUEST".into(),
            message: message.into(),
            retry_after_ms: 0,
            status: 400,
        }
    }
    // Never expose URLs, request parameters or arbitrary upstream text in the client.
    fn transport(error: reqwest::Error) -> Self {
        use std::error::Error;

        let mut reason = if error.is_timeout() {
            "NETWORK_TIMEOUT"
        } else if error.is_connect() {
            "NETWORK_CONNECT"
        } else {
            "NETWORK_INTERRUPTED"
        };
        let mut cause = error.source();
        while let Some(err) = cause {
            let detail = err.to_string().to_ascii_lowercase();
            if detail.contains("dns") || detail.contains("lookup address") {
                reason = "NETWORK_DNS";
                break;
            }
            if detail.contains("certificate") || detail.contains("tls handshake") {
                reason = "NETWORK_TLS";
                break;
            }
            if let Some(io) = err.downcast_ref::<std::io::Error>() {
                match io.kind() {
                    std::io::ErrorKind::ConnectionRefused => reason = "NETWORK_REFUSED",
                    std::io::ErrorKind::TimedOut => reason = "NETWORK_TIMEOUT",
                    _ => {}
                }
            }
            cause = err.source();
        }
        Self { message: reason.into(), ..Self::upstream(503, 0) }
    }

    fn upstream(status: u16, retry: i64) -> Self {
        Self {
            code: if status == 429 {
                "RATE_LIMITED"
            } else {
                "UPSTREAM_UNAVAILABLE"
            }
            .into(),
            message: format!("Aggregator upstream unavailable ({status})"),
            retry_after_ms: retry,
            status: if status == 429 { 429 } else { 502 },
        }
    }
    fn rejected(status: u16) -> Self {
        if status == 429 || status >= 500 {
            return Self::upstream(status, 0);
        }
        Self {
            code: "MUTATION_REJECTED".into(),
            message: format!("Operation rejected ({status})"),
            retry_after_ms: 0,
            status: if (400..500).contains(&status) { status } else { 502 },
        }
    }
}

struct Normalized {
    path: &'static str,
    endpoint: AggregatorEndpoint,
    source: AggregatorSource,
    query: BTreeMap<String, String>,
    key: String,
    page: usize,
    limit: usize,
    habitat: bool,
    search: String,
    ttl: i64,
}
fn bounded_text(s: &Option<String>, max: usize) -> String {
    s.as_deref()
        .unwrap_or("")
        .trim()
        .chars()
        .take(max)
        .collect()
}
const MAX_PAGE: i64 = 1000;
const DEFAULT_MAX_LIMIT: i64 = 50;

fn normalize(r: &AggregatorFetchRequest) -> Result<Normalized, AggregatorError> {
    let e = r.endpoint;
    let source = r.source.unwrap_or_default();
    let page = r.page.unwrap_or(1).clamp(1, MAX_PAGE) as usize;
    let limit = r
        .limit
        .unwrap_or(match e {
            AggregatorEndpoint::ShopHot => 10,
            AggregatorEndpoint::ShopItemCatalog => 8,
            AggregatorEndpoint::VegetablePrices | AggregatorEndpoint::FeaturedFlowers => 30,
            _ => 24,
        })
        .clamp(
            1,
            if matches!(
                e,
                AggregatorEndpoint::ShopHot | AggregatorEndpoint::ShopItemCatalog
            ) {
                20
            } else if matches!(r.shop, Some(ShopQuery::Products { .. }))
                || (source == AggregatorSource::Cn && e == AggregatorEndpoint::VegetablePrices)
            {
                100
            } else if source != AggregatorSource::Cn
                && matches!(e, AggregatorEndpoint::ShopItems | AggregatorEndpoint::VegetablePrices)
            {
                // Gameta returns the entire catalog or market. Pagination happens locally.
                1000
            } else {
                DEFAULT_MAX_LIMIT
            },
        ) as usize;
    let habitat = e == AggregatorEndpoint::ShopItems && r.habitat == Some(true);
    let search = bounded_text(&r.search, 64).to_lowercase();
    let mut q = BTreeMap::new();
    if !matches!(
        e,
        AggregatorEndpoint::VegetablePreset
            | AggregatorEndpoint::ShopHot
            | AggregatorEndpoint::ShopItemCatalog
            | AggregatorEndpoint::VegetableExport
            | AggregatorEndpoint::WantedOffers
            | AggregatorEndpoint::MyPosts
    ) {
        q.insert(
            "page".into(),
            if habitat {
                "1".into()
            } else {
                page.to_string()
            },
        );
        q.insert(
            "limit".into(),
            if habitat && matches!(r.shop, Some(ShopQuery::Products { .. })) {
                "100".into()
            } else if habitat {
                "50".into()
            } else {
                limit.to_string()
            },
        );
    }
    let mut text = |name: &str, v: &Option<String>, max| {
        let s = bounded_text(v, max);
        if !s.is_empty() {
            q.insert(name.into(), s);
        }
    };
    match e {
        AggregatorEndpoint::ShopItems if !habitat => text("search", &r.search, 64),
        AggregatorEndpoint::ShopItemCatalog => {
            let keyword = bounded_text(&r.search, 64);
            if keyword.is_empty() {
                return Err(AggregatorError::invalid("Search keyword required"));
            }
            q.insert("q".into(), keyword);
            q.insert("limit".into(), limit.to_string());
        }
        AggregatorEndpoint::WantedItems => {
            text("search", &r.search, 64)
        }
        AggregatorEndpoint::ConsignmentItems => {
            text("search", &r.search, 64);
            text("cursor", &r.cursor, 128);
        }
        AggregatorEndpoint::FeaturedFlowers => text("flower", &r.flower, 32),
        AggregatorEndpoint::VegetablePrices => {
            text("crop", &r.crop, 32);
            if source.gameta_server().is_some() {
                text("search", &r.search, 64);
            }
        }
        _ => {}
    }
    if habitat {
        q.insert("habitat".into(), "1".into());
    }
    let mut path = e.path();
    if let Some(shop) = &r.shop {
        if source != AggregatorSource::Cn || e != AggregatorEndpoint::ShopItems {
            return Err(AggregatorError::invalid("Expected CN shop request"));
        }
        match shop {
            ShopQuery::Products { filters } => {
                q.insert("groupBy".into(), "item".into());
                for (key, value) in filters {
                    if !matches!(key.as_str(), "cat" | "sub" | "type" | "color" | "material" | "style" | "quality")
                        || value.trim().is_empty() || value.chars().count() > 64
                    {
                        return Err(AggregatorError::invalid("Invalid shop filter"));
                    }
                    q.insert(key.clone(), value.trim().into());
                }
            }
            ShopQuery::Sellers { name, offset } => {
                let name = name.trim();
                if habitat || name.is_empty() || name.chars().count() > 64 {
                    return Err(AggregatorError::invalid("Invalid seller lookup"));
                }
                // Seller lookups use offsets but share the regular listing depth budget.
                if i64::from(*offset) >= MAX_PAGE * DEFAULT_MAX_LIMIT {
                    return Err(AggregatorError::invalid("Seller offset out of range"));
                }
                path = "/api/shop/shop/items/star-codes";
                q.clear();
                q.insert("name".into(), name.into());
                q.insert("offset".into(), offset.to_string());
                q.insert("limit".into(), limit.to_string());
            }
        }
    }
    if e == AggregatorEndpoint::ShopHot {
        q.insert("days".into(), r.days.unwrap_or(7).clamp(1, 30).to_string());
        q.insert("limit".into(), limit.to_string());
    }
    if e == AggregatorEndpoint::VegetablePrices {
        let sort = r.sort.as_deref().unwrap_or("price");
        let order = r.order.as_deref().unwrap_or("desc");
        if !["price", "created_at"].contains(&sort) || !["desc", "asc"].contains(&order) {
            return Err(AggregatorError::invalid("Invalid sort/order"));
        }
        q.insert("type".into(), "vegetable_price".into());
        q.insert("sort".into(), sort.into());
        q.insert("order".into(), order.into());
    }
    let ttl = match e {
        AggregatorEndpoint::VegetablePreset => 900_000,
        AggregatorEndpoint::ShopHot => 600_000,
        AggregatorEndpoint::ShopItemCatalog => 300_000,
        AggregatorEndpoint::FeaturedFlowers | AggregatorEndpoint::ConsignmentItems | AggregatorEndpoint::WantedItems => 180_000,
        AggregatorEndpoint::ShopItems if habitat => 300_000,
        AggregatorEndpoint::ShopItems => 120_000,
        AggregatorEndpoint::VegetablePrices => 90_000,
        AggregatorEndpoint::VegetableExport => 30_000,
        AggregatorEndpoint::WantedOffers | AggregatorEndpoint::MyPosts => 0,
    };
    let source_prefix = if source == AggregatorSource::Cn {
        String::new()
    } else {
        format!("{}:", source.as_str())
    };
    let key = format!(
        "{source_prefix}{}:{}",
        e.name(),
        serde_json::to_string(&q).map_err(|_| AggregatorError::invalid("Invalid query"))?
    );
    Ok(Normalized {
        path,
        endpoint: e,
        source,
        query: q,
        key,
        page,
        limit,
        habitat,
        search,
        ttl,
    })
}

fn now_ms() -> i64 {
    Utc::now().timestamp_millis()
}
/// Reject damaged legacy windows before deciding whether their receipts have expired.
pub fn valid_publication_window(endpoint: AggregatorEndpoint, window: &str) -> bool {
    let day = match endpoint {
        AggregatorEndpoint::ShopItems => window,
        AggregatorEndpoint::VegetablePrices => match window.split_once('#') {
            Some((day, "12" | "20")) => day,
            _ => return false,
        },
        _ => return window.is_empty(),
    };
    chrono::NaiveDate::parse_from_str(day, "%Y-%m-%d")
        .is_ok_and(|date| date.to_string() == day)
}

/// Host-side validity window for receipts and management operations.
pub fn publication_window(endpoint: AggregatorEndpoint) -> String {
    window_key(endpoint, now_ms())
}
// Window labels are server-local. The CN publication clock uses UTC+8.
fn market_window(source: AggregatorSource, endpoint: AggregatorEndpoint, now: i64) -> String {
    let hours = obsyc_game_time::server_hours(source.gameta_server());
    window_key(endpoint, now + (hours - 8) * 3_600_000)
}

fn window_key(e: AggregatorEndpoint, now: i64) -> String {
    let start = window_start_ms(e, now);
    if start == 0 {
        return String::new();
    }
    let local = DateTime::<Utc>::from_timestamp_millis(start + 8 * 3_600_000);
    local
        .map(|d| {
            if e == AggregatorEndpoint::ShopItems {
                d.format("%Y-%m-%d").to_string()
            } else {
                d.format("%Y-%m-%d#%H").to_string()
            }
        })
        .unwrap_or_default()
}
fn window_start_ms(e: AggregatorEndpoint, now: i64) -> i64 {
    let local = now + 8 * 3_600_000;
    let day = local.div_euclid(86_400_000) * 86_400_000;
    let hour = local.rem_euclid(86_400_000) / 3_600_000;
    let start = match e {
        AggregatorEndpoint::ShopItems => {
            day + 6 * 3_600_000 - if hour < 6 { 86_400_000 } else { 0 }
        }
        AggregatorEndpoint::VegetablePrices
        | AggregatorEndpoint::VegetablePreset
        | AggregatorEndpoint::VegetableExport => {
            if hour >= 20 {
                day + 20 * 3_600_000
            } else if hour >= 12 {
                day + 12 * 3_600_000
            } else {
                day - 86_400_000 + 20 * 3_600_000
            }
        }
        _ => return 0,
    };
    start - 8 * 3_600_000
}
fn window_error() -> AggregatorError {
    AggregatorError {
        code: "WINDOW_RESET".into(),
        message: "Current window has no synchronized data; refresh required".into(),
        retry_after_ms: 0,
        status: 503,
    }
}
fn item_timestamp(item: &Value) -> Option<i64> {
    ["published_at", "created_at"]
        .iter()
        .filter_map(|key| item.get(key).and_then(Value::as_str))
        .find_map(|s| {
            DateTime::parse_from_rfc3339(s)
                .ok()
                .map(|d| d.timestamp_millis())
                .or_else(|| {
                    ["%Y-%m-%d %H:%M:%S%.f", "%Y-%m-%dT%H:%M:%S%.f"]
                        .iter()
                        .find_map(|fmt| {
                            NaiveDateTime::parse_from_str(s, fmt)
                                .ok()
                                .map(|d| d.and_utc().timestamp_millis() - 8 * 3_600_000)
                        })
                })
        })
}
fn filter_window_items(e: AggregatorEndpoint, data: &mut Value, now: i64) {
    if !matches!(
        e,
        AggregatorEndpoint::VegetablePrices | AggregatorEndpoint::ShopItems
    ) {
        return;
    }
    let start = window_start_ms(e, now);
    if let Some(items) = data.get_mut("items").and_then(Value::as_array_mut) {
        let before = items.len();
        items.retain(|v| item_timestamp(v).is_none_or(|t| t >= start));
        let removed = before - items.len();
        if removed > 0 {
            if let Some(p) = data.get_mut("pagination").and_then(Value::as_object_mut) {
                let total = p
                    .get("total")
                    .and_then(Value::as_u64)
                    .unwrap_or(before as u64)
                    .saturating_sub(removed as u64);
                p.insert("total".into(), json!(total));
                if let Some(limit) = p.get("limit").and_then(Value::as_u64).filter(|v| *v > 0) {
                    p.insert("totalPages".into(), json!(total.div_ceil(limit)));
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AggregatorAction {
    CreateShopItemsBatch,
    CloseShopItem,
    CreateVegetablePrice,
    DeleteVegetablePrice,
    CreateFeaturedFlowers,
    CreateConsignmentItemsBatch,
    DeleteConsignmentItem,
    MarkConsignmentSoldOut,
    CreateWantedItem,
    CloseWantedItem,
    OfferWantedHelp,
    WithdrawWantedOffer,
    ClaimWantedOffer,
    LikeItem,
    TrackShopHotKeyword,
}
#[derive(Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct AggregatorMutateRequest {
    pub action: AggregatorAction,
    pub id: Option<String>,
    pub data: Value,
}
#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AggregatorMutateResponse {
    pub action: AggregatorAction,
    pub data: Value,
    pub upstream_status: u16,
    pub owner_token: Option<String>,
}
struct Mutation {
    method: reqwest::Method,
    path: String,
    body: Value,
    invalidate: Vec<AggregatorEndpoint>,
    allow_owner_token: bool,
}
fn valid_id(id: &str) -> Result<&str, AggregatorError> {
    if id.is_empty()
        || id.len() > 64
        || !id
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || c == b'_' || c == b'-')
    {
        return Err(AggregatorError::invalid("Invalid resource id"));
    }
    Ok(id)
}
fn field_text(
    data: &Value,
    key: &str,
    max: usize,
    required: bool,
) -> Result<String, AggregatorError> {
    let value = match data.get(key) {
        Some(Value::String(s)) => s.trim(),
        None | Some(Value::Null) if !required => "",
        _ => return Err(AggregatorError::invalid("Invalid text field")),
    };
    if (required && value.is_empty()) || value.chars().count() > max {
        return Err(AggregatorError::invalid("Text field out of bounds"));
    }
    Ok(value.into())
}
fn token(data: &Value, key: &str) -> Result<String, AggregatorError> {
    field_text(data, key, 512, true)
}
fn star_code(data: &Value) -> Result<String, AggregatorError> {
    let raw = field_text(data, "starCode", 128, true)?;
    let code: String = raw
        .chars()
        .filter(char::is_ascii_alphanumeric)
        .map(|c| c.to_ascii_uppercase())
        .take(8)
        .collect();
    if code.len() != 8 || !code.bytes().any(|c| c.is_ascii_alphabetic()) {
        return Err(AggregatorError::invalid("Invalid star code"));
    }
    Ok(code)
}
fn uid(data: &Value, key: &str) -> Result<String, AggregatorError> {
    let uid = field_text(data, key, 9, false)?;
    if !uid.is_empty() && (uid.len() != 9 || !uid.bytes().all(|c| c.is_ascii_digit())) {
        return Err(AggregatorError::invalid("Invalid game UID"));
    }
    Ok(uid)
}
fn item_count(data: &Value) -> Result<u64, AggregatorError> {
    data.get("itemCount")
        .and_then(Value::as_u64)
        .filter(|v| *v > 0)
        .ok_or_else(|| AggregatorError::invalid("Invalid item count"))
}
fn crop_range(name: &str) -> (f64, f64) {
    match name {
        "小麦" | "辣椒" | "水稻" => (6.0, 24.0),
        "番茄" | "菠萝" | "卷心菜" | "玉米" | "土豆" | "甜瓜" | "胡萝卜" | "茄子" | "黄瓜"
        | "草莓" => (12.0, 48.0),
        _ => (0.0, 48.0),
    }
}
fn list<'a>(data: &'a Value, key: &str) -> Result<&'a Vec<Value>, AggregatorError> {
    data.get(key)
        .and_then(Value::as_array)
        .filter(|v| !v.is_empty() && v.len() <= 50)
        .ok_or_else(|| AggregatorError::invalid("Batch must contain 1 to 50 items"))
}
fn normalize_mutation(r: &AggregatorMutateRequest) -> Result<Mutation, AggregatorError> {
    use AggregatorAction::*;
    use AggregatorEndpoint::*;
    if let Some(id) = &r.id {
        valid_id(id)?;
    }
    if !r.data.is_object() {
        return Err(AggregatorError::invalid("Mutation data must be an object"));
    }
    let d = &r.data;
    let id = || valid_id(r.id.as_deref().unwrap_or(""));
    let (method, path, body, invalidate, allow_owner_token) = match r.action {
        CreateShopItemsBatch => {
            let mut names = Vec::new();
            for name in list(d, "itemNames")? {
                let s = name
                    .as_str()
                    .ok_or_else(|| AggregatorError::invalid("Invalid item name"))?
                    .trim();
                if s.is_empty() || s.chars().count() > 15 {
                    return Err(AggregatorError::invalid("Item name out of bounds"));
                }
                if !names.contains(&s) {
                    names.push(s);
                }
            }
            (
                reqwest::Method::POST,
                "/api/shop/shop/items/batch".into(),
                json!({"starCode":star_code(d)?,"authorName":field_text(d,"authorName",15,false)?,"authorUid":uid(d,"authorUid")?,"itemNames":names,"authorClientToken":token(d,"authorClientToken")?}),
                vec![ShopItems],
                true,
            )
        }
        CreateVegetablePrice => {
            if d.get("type").and_then(Value::as_str) != Some("vegetable_price") {
                return Err(AggregatorError::invalid("Invalid ticket type"));
            }
            let a = &d["additionalData"];
            let crop = field_text(a, "cropName", 32, true)?;
            let price = a
                .get("price")
                .and_then(Value::as_f64)
                .ok_or_else(|| AggregatorError::invalid("Invalid crop price"))?;
            let (min, max) = crop_range(&crop);
            if !price.is_finite()
                || price < min
                || price > max
                || a.get("unit").and_then(Value::as_str) != Some("碎钱")
            {
                return Err(AggregatorError::invalid("Crop price out of range"));
            }
            (
                reqwest::Method::POST,
                "/api/tickets".into(),
                json!({"type":"vegetable_price","title":field_text(d,"title",200,true)?,"content":field_text(d,"content",4000,false)?,"authorName":field_text(d,"authorName",15,false)?,"starCode":star_code(d)?,"gameUid":uid(d,"gameUid")?,"additionalData":{"cropName":crop,"price":price,"unit":"碎钱"},"authorClientToken":token(d,"authorClientToken")?}),
                vec![VegetablePrices, VegetableExport],
                true,
            )
        }
        CreateFeaturedFlowers => {
            let items=list(d,"items")?.iter().map(|item|Ok(json!({"flower":field_text(item,"flower",32,true)?,"starCode":star_code(item)?}))).collect::<Result<Vec<_>,AggregatorError>>()?;
            (
                reqwest::Method::POST,
                "/api/featured-flowers".into(),
                json!({"items":items}),
                vec![FeaturedFlowers],
                true,
            )
        }
        CreateConsignmentItemsBatch => {
            let items=list(d,"items")?.iter().map(|item|Ok(json!({"starCode":star_code(item)?,"authorUid":uid(item,"authorUid")?,"authorName":field_text(item,"authorName",15,false)?,"itemName":field_text(item,"itemName",15,true)?,"itemCount":item_count(item)?}))).collect::<Result<Vec<_>,AggregatorError>>()?;
            (
                reqwest::Method::POST,
                "/api/shop/consignment/items/batch".into(),
                json!({"items":items,"authorClientToken":token(d,"authorClientToken")?}),
                vec![ConsignmentItems],
                true,
            )
        }
        CreateWantedItem => (
            reqwest::Method::POST,
            "/api/shop/wanted/items".into(),
            json!({"starCode":star_code(d)?,"authorUid":uid(d,"authorUid")?,"authorName":field_text(d,"authorName",15,false)?,"itemName":field_text(d,"itemName",15,true)?,"itemCount":item_count(d)?,"miyoushePost":field_text(d,"miyoushePost",2048,false)?,"clientToken":token(d,"clientToken")?,"authorClientToken":token(d,"authorClientToken")?}),
            vec![WantedItems],
            true,
        ),
        CloseShopItem => (
            reqwest::Method::POST,
            format!("/api/shop/shop/items/{}/close", id()?),
            json!({"ownerToken":token(d,"ownerToken")?}),
            vec![ShopItems],
            false,
        ),
        DeleteVegetablePrice => (
            reqwest::Method::DELETE,
            format!("/api/tickets/{}", id()?),
            json!({"ownerToken":token(d,"ownerToken")?}),
            vec![VegetablePrices, VegetableExport],
            false,
        ),
        DeleteConsignmentItem => (
            reqwest::Method::POST,
            format!("/api/shop/consignment/items/{}/delete", id()?),
            json!({"ownerToken":token(d,"ownerToken")?}),
            vec![ConsignmentItems],
            false,
        ),
        MarkConsignmentSoldOut => (
            reqwest::Method::POST,
            format!("/api/shop/consignment/items/{}/sold-out", id()?),
            json!({"clientToken":token(d,"clientToken")?}),
            vec![ConsignmentItems],
            false,
        ),
        CloseWantedItem => (
            reqwest::Method::POST,
            format!("/api/shop/wanted/items/{}/close", id()?),
            json!({"ownerToken":token(d,"ownerToken")?}),
            vec![WantedItems],
            false,
        ),
        OfferWantedHelp => (
            reqwest::Method::POST,
            format!("/api/shop/wanted/items/{}/offer", id()?),
            json!({"starCode":star_code(d)?,"uid":uid(d,"uid")?,"name":field_text(d,"name",15,false)?,"note":field_text(d,"note",500,false)?,"clientToken":token(d,"clientToken")?}),
            vec![WantedItems],
            false,
        ),
        WithdrawWantedOffer => (
            reqwest::Method::POST,
            format!("/api/shop/wanted/items/{}/offer/withdraw", id()?),
            json!({"clientToken":token(d,"clientToken")?}),
            vec![WantedItems],
            false,
        ),
        ClaimWantedOffer => {
            let offer = field_text(d, "offerId", 64, true)?;
            valid_id(&offer)?;
            (
                reqwest::Method::POST,
                format!("/api/shop/wanted/items/{}/claim", id()?),
                json!({"ownerToken":token(d,"ownerToken")?,"offerId":offer}),
                vec![WantedItems],
                false,
            )
        }
        LikeItem => {
            let target = field_text(d, "targetType", 20, true)?;
            let item_id =
                r.id.as_deref()
                    .or_else(|| d.get("id").and_then(Value::as_str))
                    .unwrap_or("");
            valid_id(item_id)?;
            let (path, endpoint) = match target.as_str() {
                "shop" => (format!("/api/shop/items/shop/{item_id}/like"), ShopItems),
                "consignment" => (
                    format!("/api/shop/items/consignment/{item_id}/like"),
                    ConsignmentItems,
                ),
                "wanted" => (
                    format!("/api/shop/items/wanted/{item_id}/like"),
                    WantedItems,
                ),
                "vegetable_price" => (format!("/api/tickets/{item_id}/like"), VegetablePrices),
                _ => return Err(AggregatorError::invalid("Invalid like target")),
            };
            (
                reqwest::Method::POST,
                path,
                json!({"likerToken":token(d,"likerToken")?}),
                if endpoint == VegetablePrices {
                    vec![endpoint, VegetableExport]
                } else {
                    vec![endpoint]
                },
                false,
            )
        }
        TrackShopHotKeyword => {
            if d.get("type").and_then(Value::as_str) != Some("search") {
                return Err(AggregatorError::invalid("Invalid tracking type"));
            }
            (
                reqwest::Method::POST,
                "/api/shop/shop/items/hot/track".into(),
                json!({"keyword":field_text(d,"keyword",64,true)?,"type":"search"}),
                vec![],
                false,
            )
        }
    };
    Ok(Mutation {
        method,
        path,
        body,
        invalidate,
        allow_owner_token,
    })
}
fn sanitize_write(value: &mut Value, allow_owner_token: bool) {
    match value {
        Value::Object(map) => {
            map.retain(|key, _| {
                !key.to_ascii_lowercase().ends_with("token")
                    || (allow_owner_token && key == "ownerToken")
            });
            for child in map.values_mut() {
                sanitize_write(child, allow_owner_token);
            }
        }
        Value::Array(a) => {
            for child in a {
                sanitize_write(child, allow_owner_token);
            }
        }
        _ => {}
    }
}
fn export_text(body: &[u8]) -> Result<Value, AggregatorError> {
    match serde_json::from_slice::<Value>(body) {
        Ok(value) => {
            if value.get("success").and_then(Value::as_bool) == Some(false) {
                return Err(AggregatorError::upstream(502, 0));
            }
            value
                .pointer("/data/text")
                .or_else(|| value.get("text"))
                .or_else(|| value.get("data").filter(|v| v.is_string()))
                .and_then(Value::as_str)
                .map(|s| json!({"text":s}))
                .ok_or_else(|| AggregatorError::upstream(502, 0))
        }
        Err(_) => Ok(json!({"text":String::from_utf8_lossy(body)})),
    }
}

fn sanitize(value: &mut Value) {
    match value {
        Value::Object(map) => {
            map.retain(|k, _| {
                let k = k.to_ascii_lowercase();
                k != "ownertoken" && !k.ends_with("_token") && !k.ends_with("token")
            });
            if let Some(p) = map.get_mut("pagination").and_then(Value::as_object_mut) {
                let total = p
                    .get("total")
                    .and_then(|v| {
                        v.as_f64()
                            .or_else(|| v.as_str().and_then(|s| s.parse().ok()))
                    })
                    .filter(|n| n.is_finite() && *n >= 0.0)
                    .unwrap_or(0.0);
                p.insert(
                    "total".into(),
                    json!(total.min(9_007_199_254_740_991.0) as u64),
                );
            }
            for v in map.values_mut() {
                sanitize(v);
            }
        }
        Value::Array(a) => {
            for v in a {
                sanitize(v);
            }
        }
        _ => {}
    }
}
fn normalize_body(e: AggregatorEndpoint, mut body: Value) -> Result<Value, AggregatorError> {
    if body.get("success").and_then(Value::as_bool) == Some(false) {
        return Err(AggregatorError::upstream(502, 15_000));
    }
    sanitize(&mut body);
    if e == AggregatorEndpoint::VegetablePreset {
        let crops = body
            .get("data")
            .filter(|v| v.is_array())
            .cloned()
            .or_else(|| body.pointer("/data/crops").cloned())
            .unwrap_or_else(|| json!([]));
        return Ok(
            json!({"crops":crops,"locked":body.get("locked").or_else(||body.pointer("/data/locked")).and_then(Value::as_bool).unwrap_or(false)}),
        );
    }
    let mut data = body.get("data").cloned().unwrap_or(body);
    if e == AggregatorEndpoint::VegetablePrices {
        if let Some(m) = data.as_object_mut() {
            if !m.contains_key("items") {
                if let Some(t) = m.get("tickets").cloned() {
                    m.insert("items".into(), t);
                }
            }
            m.remove("tickets");
        }
    }
    Ok(data)
}
fn present(mut response: AggregatorFetchResponse, n: &Normalized) -> AggregatorFetchResponse {
    if n.habitat {
        if let Some(items) = response.data.get("items").and_then(Value::as_array) {
            let items: Vec<_> = items.iter().filter(|item| n.search.is_empty() || ["item_name", "author_name", "star_code", "author_uid", "catalog_category", "notes"].iter().any(|key| item.get(key).and_then(Value::as_str).is_some_and(|s| s.to_lowercase().contains(&n.search)))).collect();
            let total = items.len();
            let start = (n.page - 1) * n.limit;
            let slice: Vec<_> = items.into_iter().skip(start).take(n.limit).cloned().collect();
            response.data["items"] = json!(slice);
            response.data["pagination"] = json!({"page":n.page,"limit":n.limit,"total":total,"totalPages":total.div_ceil(n.limit)});
        }
    }
    response
}

#[derive(Clone, Deserialize, Serialize)]
struct CacheEntry {
    response: AggregatorFetchResponse,
    #[serde(skip)]
    disk: bool,
}
type Flight = Shared<BoxFuture<'static, Result<AggregatorFetchResponse, AggregatorError>>>;
#[derive(Default)]
struct BackoffState {
    failures: u32,
    until: i64,
    status: u16,
}
impl BackoffState {
    fn is_active(&self, now: i64) -> bool {
        self.until > now
    }
    fn reset(&mut self) {
        self.failures = 0;
        self.until = 0;
    }
    fn record_failure(&mut self, status: u16, retry_after_ms: i64, now: i64) -> i64 {
        if self.is_active(now) {
            // Another concurrent in-flight request already entered backoff for this burst;
            // honor any longer Retry-After without double-escalating the failure counter.
            let candidate_until = now.saturating_add(retry_after_ms);
            if candidate_until > self.until {
                self.until = candidate_until;
                self.status = status;
            }
            return (self.until - now).max(0);
        }
        let delay = retry_after_ms.max(15_000_i64 * (1_i64 << self.failures.min(3)));
        self.failures = (self.failures + 1).min(4);
        self.until = now.saturating_add(delay);
        self.status = status;
        delay
    }
}

#[derive(Default)]
struct Inner {
    entries: HashMap<String, CacheEntry>,
    lru: VecDeque<String>,
    flights: HashMap<String, (u64, Flight)>,
    gameta_raw: gameta::GametaRawCache,
    gameta_raw_flights: HashMap<String, (u64, gameta::GametaRawKind, gameta::RawFlight)>,
    sequence: u64,
    generation: u64,
    endpoint_generations: HashMap<&'static str, u64>,
    cn_backoff: BackoffState,
    gameta_backoff: BackoffState,
    total_upstream_requests: u64,
    total_cache_hits: u64,
    total_not_modified_hits: u64,
    disk_entries: usize,
    dirty: bool,
    persist_scheduled: bool,
    #[cfg(test)]
    disk_writes: usize,
}
impl Inner {
    fn backoff_for(&self, source: AggregatorSource) -> &BackoffState {
        if source == AggregatorSource::Cn {
            &self.cn_backoff
        } else {
            &self.gameta_backoff
        }
    }
}
fn cache_key_matches_endpoint(key: &str, endpoint: AggregatorEndpoint) -> bool {
    let prefix = format!("{}:", endpoint.name());
    if key.starts_with(&prefix) {
        return true;
    }
    key.split_once(':')
        .is_some_and(|(_, rest)| rest.starts_with(&prefix))
}
fn gameta_kind_generation(inner: &Inner, kind: gameta::GametaRawKind) -> (u64, u64) {
    let ep_gen = match kind {
        gameta::GametaRawKind::Market => {
            inner
                .endpoint_generations
                .get("vegetable_preset")
                .copied()
                .unwrap_or(0)
                + inner
                    .endpoint_generations
                    .get("vegetable_prices")
                    .copied()
                    .unwrap_or(0)
                + inner
                    .endpoint_generations
                    .get("vegetable_export")
                    .copied()
                    .unwrap_or(0)
        }
        gameta::GametaRawKind::GlennCatalog | gameta::GametaRawKind::GlennItem => inner
            .endpoint_generations
            .get("shop_items")
            .copied()
            .unwrap_or(0),
        gameta::GametaRawKind::Listings => inner
            .endpoint_generations
            .get("consignment_items")
            .copied()
            .unwrap_or(0),
        gameta::GametaRawKind::Requests => inner
            .endpoint_generations
            .get("wanted_items")
            .copied()
            .unwrap_or(0),
    };
    (inner.generation, ep_gen)
}
fn purge_windows(inner: &mut Inner, now: i64) -> bool {
    let mut dirty = false;
    for endpoint in [
        AggregatorEndpoint::ShopItems,
        AggregatorEndpoint::VegetablePrices,
        AggregatorEndpoint::VegetablePreset,
        AggregatorEndpoint::VegetableExport,
    ] {
        let current = window_key(endpoint, now);
        // Flights already include the source's window. Only explicit invalidation
        // should bump the generation shared by all regions of an endpoint.
        let us = market_window(AggregatorSource::GametaUs, endpoint, now);
        let eu = market_window(AggregatorSource::GametaEu, endpoint, now);
        inner.entries.retain(|key, entry| {
            let expected = if key.starts_with("gameta_us:") {
                &us
            } else if key.starts_with("gameta_eu:") {
                &eu
            } else {
                &current
            };
            let keep = entry.response.endpoint != endpoint || &entry.response.window_key == expected;
            dirty |= !keep;
            keep
        });
    }
    // Token-scoped reads must never survive a snapshot, even if a file was hand-edited.
    inner.entries.retain(|_, entry| {
        let keep = !matches!(
            entry.response.endpoint,
            AggregatorEndpoint::WantedOffers | AggregatorEndpoint::MyPosts
        );
        dirty |= !keep;
        keep
    });
    inner.lru.retain(|k| inner.entries.contains_key(k));
    dirty
}
fn persistable(entry: &CacheEntry) -> bool {
    if matches!(
        entry.response.endpoint,
        AggregatorEndpoint::WantedOffers
            | AggregatorEndpoint::MyPosts
            | AggregatorEndpoint::ShopItemCatalog
    ) {
        return false;
    }
    // Only persist default CN responses; external source keys carry a `<source>:` prefix.
    let Some((head, query)) = entry.response.cache_key.split_once(':') else {
        return false;
    };
    if head != entry.response.endpoint.name() {
        return false;
    }
    let Ok(query) = serde_json::from_str::<BTreeMap<String, String>>(query) else {
        return false;
    };
    !query.contains_key("search")
        && !query.contains_key("cursor")
        && !query.contains_key("offset")
        && query
            .get("page")
            .is_none_or(|p| p.parse::<usize>().is_ok_and(|p| p <= 2))
}
fn snapshot_candidates(inner: &Inner) -> Vec<CacheEntry> {
    inner.lru.iter().rev().filter_map(|k| inner.entries.get(k)).filter(|e| persistable(e)).take(SNAPSHOT_ENTRIES).cloned().collect()
}
fn read_file_bounded(path: &std::path::Path, max: usize) -> std::io::Result<Vec<u8>> {
    let file = std::fs::File::open(path)?;
    if file.metadata()?.len() > max as u64 { return Err(std::io::Error::other("Cache file too large")); }
    let mut bytes = Vec::new(); file.take(max as u64 + 1).read_to_end(&mut bytes)?;
    if bytes.len() > max { return Err(std::io::Error::other("Cache file too large")); }
    Ok(bytes)
}
fn atomic_write(path: &std::path::Path, bytes: &[u8]) -> std::io::Result<()> {
    static TEMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let parent = path.parent().ok_or_else(|| std::io::Error::other("Missing cache directory"))?;
    std::fs::create_dir_all(parent)?;
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let temp = path.with_extension(format!("{}.{}.tmp", std::process::id(), seq));
    let result = std::fs::write(&temp, bytes).and_then(|_| std::fs::rename(&temp, path));
    if result.is_err() { let _ = std::fs::remove_file(temp); }
    result
}
fn write_snapshot(dir: &std::path::Path, entries: Vec<CacheEntry>) -> std::io::Result<usize> {
    // Serialize only off the async/cache-lock path and never exceed the byte cap.
    let mut output = vec![b'[']; let mut count = 0;
    for entry in entries.into_iter().take(SNAPSHOT_ENTRIES).rev() {
        let bytes = serde_json::to_vec(&entry)?;
        if output.len() + bytes.len() + usize::from(count > 0) + 1 > SNAPSHOT_BYTES { continue; }
        if count > 0 { output.push(b','); } output.extend(bytes); count += 1;
    }
    output.push(b']'); atomic_write(&dir.join("snapshot.json"), &output)?; Ok(count)
}
async fn flush_snapshot(inner: Arc<Mutex<Inner>>, writer: Arc<Mutex<()>>, directory: PathBuf) {
    let _writer = writer.lock().await;
    let candidates = {
        let mut i = inner.lock().await;
        if !i.dirty { return; }
        i.dirty = false; snapshot_candidates(&i)
    };
    match tokio::task::spawn_blocking(move || write_snapshot(&directory, candidates)).await {
        Ok(Ok(count)) => {
            let mut i = inner.lock().await; i.disk_entries = count;
            #[cfg(test)] { i.disk_writes += 1; }
        }
        _ => { inner.lock().await.dirty = true; log::warn!("Aggregator cache snapshot unavailable; using memory cache"); }
    }
}
#[derive(Clone, Debug)]
pub struct AggregatorIcon { pub bytes: Vec<u8>, pub mime_type: &'static str }
type IconFlight = Shared<BoxFuture<'static, Result<Arc<AggregatorIcon>, AggregatorError>>>;
const ICON_MANIFEST_RAW: &str = include_str!("../../../../src/data/aggregatorWikiIcons.json");
/// 「扫描背包」要的其他物品图标。分开放：聚合站按上面那份清单里的名字从帖子里找物品。
const BAG_ICON_MANIFEST_RAW: &str = include_str!("../../../../src/data/bagWikiIcons.json");
fn icon_paths() -> &'static HashMap<String, String> {
    static PATHS: OnceLock<HashMap<String, String>> = OnceLock::new();
    PATHS.get_or_init(|| {
        let mut paths: HashMap<String, String> = serde_json::from_str(BAG_ICON_MANIFEST_RAW).unwrap_or_default();
        paths.extend(serde_json::from_str::<HashMap<String, String>>(ICON_MANIFEST_RAW).unwrap_or_default());
        paths
    })
}
/// 两份清单合在一起，和图标存在一处，清单变了才知道哪些要重新下载。
fn icon_manifest() -> &'static [u8] {
    static MANIFEST: OnceLock<Vec<u8>> = OnceLock::new();
    MANIFEST.get_or_init(|| {
        let sorted: std::collections::BTreeMap<_, _> = icon_paths().iter().collect();
        serde_json::to_vec(&sorted).unwrap_or_default()
    })
}
const ICON_MANIFEST_BYTES: usize = 2 * 1024 * 1024;
const LEGACY_STALE_ICONS: &[&str] = &[
    "鳇鱼.png", "鳄雀鳝.png", "鳕鱼.png", "红纹鳜.png", "蓝鳍金枪鱼.png",
    "多宝鱼.png", "黄鳍金枪鱼.png", "鞭尾魟.png", "写鲤.png", "狮鲆.png",
];
fn is_safe_icon_name(name: &str) -> bool {
    let reserved = name.split('.').next().unwrap_or("").to_ascii_uppercase();
    !name.is_empty() && !name.contains("..") && !name.ends_with(['.', ' '])
        && !name.chars().any(|c| c.is_control() || "/\\<>:\"|?*".contains(c))
        && !["CON", "PRN", "AUX", "NUL", "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9", "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9"].contains(&reserved.as_str())
}
fn write_icon_manifest(icons_dir: &std::path::Path) -> bool {
    atomic_write(&icons_dir.join("manifest.json"), icon_manifest()).is_ok()
}
fn prune_stale_cached_icons(dir: &std::path::Path) -> bool {
    let icons_dir = dir.join("icons");
    if !icons_dir.is_dir() { return false; }
    let manifest_path = icons_dir.join("manifest.json");
    let raw = read_file_bounded(&manifest_path, ICON_MANIFEST_BYTES).ok();
    if raw.as_deref() == Some(icon_manifest()) {
        return true;
    }
    let parsed = raw
        .as_deref()
        .and_then(|bytes| serde_json::from_slice::<HashMap<String, String>>(bytes).ok());
    if let Some(previous) = parsed {
        let current = icon_paths();
        for (name, old_rel) in &previous {
            if current.get(name) != Some(old_rel) && is_safe_icon_name(name) {
                if let Some(ext) = old_rel.rsplit('.').next() {
                    if matches!(ext, "png" | "webp" | "jpg" | "jpeg") {
                        let _ = std::fs::remove_file(icons_dir.join(format!("{name}.{ext}")));
                    }
                }
            }
        }
    } else {
        for file in LEGACY_STALE_ICONS {
            let _ = std::fs::remove_file(icons_dir.join(file));
        }
    }
    write_icon_manifest(&icons_dir)
}
fn icon_path(name: &str) -> Result<(&'static str, &'static str), AggregatorError> {
    static PATH: OnceLock<regex::Regex> = OnceLock::new();
    if !is_safe_icon_name(name) {
        return Err(AggregatorError::invalid("Invalid icon name"));
    }
    let rel = icon_paths().get(name).ok_or_else(|| AggregatorError::invalid("Unknown icon name"))?;
    let pattern = PATH.get_or_init(|| regex::Regex::new(r"^[0-9a-f]/[0-9a-f]{2}/[A-Za-z0-9_-]+\.(?:png|webp|jpe?g)$").expect("constant icon path pattern"));
    if !pattern.is_match(rel) { return Err(AggregatorError::invalid("Invalid icon path")); }
    let ext = rel.rsplit('.').next().ok_or_else(|| AggregatorError::invalid("Invalid icon extension"))?;
    Ok((rel, ext))
}
/// BWIKI 图标清单里有没有这个名字。
pub fn has_wiki_icon(name: &str) -> bool { icon_path(name).is_ok() }
fn icon_mime(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") { Some("image/png") }
    else if bytes.starts_with(b"\xff\xd8\xff") { Some("image/jpeg") }
    else if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" { Some("image/webp") }
    else { None }
}
pub struct AggregatorState {
    client: reqwest::Client,
    directory: Option<PathBuf>,
    inner: Arc<Mutex<Inner>>,
    snapshot_writer: Arc<Mutex<()>>,
    upstream_semaphore: Semaphore,
    icon_semaphore: Semaphore,
    icon_flights: Mutex<HashMap<String, IconFlight>>,
    icon_manifest_ready: Arc<std::sync::atomic::AtomicBool>,
    active: AtomicUsize,
    #[cfg(test)]
    origin: String,
    #[cfg(test)]
    gameta_origin: String,
    #[cfg(test)]
    icon_origin: String,
    #[cfg(test)]
    clock: std::sync::atomic::AtomicI64,
}
impl AggregatorState {
    pub fn new(directory: Option<PathBuf>) -> Result<Self, String> {
        let client = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .pool_max_idle_per_host(2)
            .pool_idle_timeout(Duration::from_secs(30))
            .no_gzip()
            .timeout(Duration::from_secs(20))
            .connect_timeout(Duration::from_secs(8))
            .build()
            .map_err(|e| e.to_string())?;
        let mut inner = Inner::default();
        let mut dirty = false;
        if let Some(dir) = &directory {
            // Bounded, sanitized snapshots are cache only; corrupt files are ignored.
            if let Ok(bytes) = read_file_bounded(&dir.join("snapshot.json"), SNAPSHOT_BYTES) {
                if let Ok(entries) = serde_json::from_slice::<Vec<CacheEntry>>(&bytes) {
                    inner.disk_entries = entries.len();
                    dirty |= entries.len() > SNAPSHOT_ENTRIES;
                    for mut entry in entries.into_iter().rev().take(SNAPSHOT_ENTRIES).rev() {
                        if !persistable(&entry) { dirty = true; continue; }
                        let previous = entry.response.data.clone();
                        sanitize(&mut entry.response.data);
                        dirty |= previous != entry.response.data;
                        if window_start_ms(entry.response.endpoint, now_ms()) == 0
                            && !entry.response.window_key.is_empty()
                        {
                            entry.response.window_key.clear();
                            dirty = true;
                        }
                        entry.disk = true;
                        let key = entry.response.cache_key.clone();
                        inner.lru.retain(|k| k != &key);
                        inner.lru.push_back(key.clone());
                        inner.entries.insert(key, entry);
                    }
                }
            }
        }
        dirty |= purge_windows(&mut inner, now_ms());
        // Startup is the only synchronous disk phase; no cache mutex exists yet.
        if dirty {
            if let Some(dir) = &directory {
                if let Ok(count) = write_snapshot(dir, snapshot_candidates(&inner)) { inner.disk_entries = count; }
            }
        }
        let icon_manifest_ready = directory.as_deref().is_some_and(prune_stale_cached_icons);
        let state = Self {
            client,
            directory,
            inner: Arc::new(Mutex::new(inner)),
            snapshot_writer: Arc::new(Mutex::new(())),
            upstream_semaphore: Semaphore::new(2),
            icon_semaphore: Semaphore::new(4),
            icon_flights: Mutex::new(HashMap::new()),
            icon_manifest_ready: Arc::new(std::sync::atomic::AtomicBool::new(icon_manifest_ready)),
            active: AtomicUsize::new(0),
            #[cfg(test)]
            origin: ORIGIN.into(),
            #[cfg(test)]
            gameta_origin: gameta::GAMETA_ORIGIN.into(),
            #[cfg(test)]
            icon_origin: ICON_ORIGIN.into(),
            #[cfg(test)]
            clock: std::sync::atomic::AtomicI64::new(0),
        };
        Ok(state)
    }
    pub(crate) fn now(&self) -> i64 {
        #[cfg(test)]
        {
            let n = self.clock.load(Ordering::Relaxed);
            if n != 0 {
                return n;
            }
        }
        now_ms()
    }
    fn origin(&self) -> &str {
        #[cfg(test)]
        {
            &self.origin
        }
        #[cfg(not(test))]
        {
            ORIGIN
        }
    }
    fn gameta_origin(&self) -> &str {
        #[cfg(test)]
        {
            &self.gameta_origin
        }
        #[cfg(not(test))]
        {
            gameta::GAMETA_ORIGIN
        }
    }
    fn persist(&self, inner: &mut Inner) {
        let Some(directory) = self.directory.clone() else { return; };
        inner.dirty = true;
        if inner.persist_scheduled { return; }
        inner.persist_scheduled = true;
        let cache = self.inner.clone(); let writer = self.snapshot_writer.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_secs(5)).await;
            cache.lock().await.persist_scheduled = false;
            flush_snapshot(cache, writer, directory).await;
        });
    }
    async fn persist_now(&self) {
        if let Some(directory) = self.directory.clone() {
            flush_snapshot(self.inner.clone(), self.snapshot_writer.clone(), directory).await;
        }
    }
    pub async fn status(&self) -> AggregatorCacheStatus {
        let mut i = self.inner.lock().await;
        if purge_windows(&mut i, self.now()) {
            i.dirty = true; drop(i); self.persist_now().await; i = self.inner.lock().await;
        }
        let now = self.now();
        let active_backoff = i.cn_backoff.until.max(i.gameta_backoff.until);
        AggregatorCacheStatus {
            memory_entries: i.entries.len(), disk_entries: i.disk_entries,
            in_flight_requests: self.active.load(Ordering::Relaxed),
            backoff_until: (active_backoff > now).then_some(active_backoff),
            total_upstream_requests: i.total_upstream_requests,
            total_cache_hits: i.total_cache_hits, total_not_modified_hits: i.total_not_modified_hits,
        }
    }
    pub async fn clear(&self, endpoint: Option<String>) -> Result<AggregatorCacheStatus, AggregatorError> {
        let endpoints = endpoint.as_deref().map(AggregatorEndpoint::parse).transpose()?;
        self.clear_endpoints(&endpoints.into_iter().collect::<Vec<_>>()).await;
        Ok(self.status().await)
    }
    async fn clear_endpoints(&self, endpoints: &[AggregatorEndpoint]) {
        let mut i = self.inner.lock().await;
        if endpoints.is_empty() {
            i.generation += 1;
            i.entries.clear();
            i.flights.clear();
            i.gameta_raw.clear_all();
            i.gameta_raw_flights.clear();
        } else {
            for endpoint in endpoints {
                *i.endpoint_generations.entry(endpoint.name()).or_default() += 1;
            }
            i.entries
                .retain(|_, v| !endpoints.contains(&v.response.endpoint));
            i.flights
                .retain(|k, _| !endpoints.iter().any(|e| cache_key_matches_endpoint(k, *e)));
            i.gameta_raw.clear_for_endpoints(endpoints);
            i.gameta_raw_flights
                .retain(|_, (_, kind, _)| !endpoints.iter().any(|e| kind.matches_endpoint(*e)));
        }
        let keys: std::collections::HashSet<_> = i.entries.keys().cloned().collect();
        i.lru.retain(|k| keys.contains(k));
        i.dirty = true;
        drop(i);
        self.persist_now().await;
    }
    pub async fn get_icon(self: &Arc<Self>, name: &str) -> Result<Arc<AggregatorIcon>, AggregatorError> {
        let (rel, ext) = icon_path(name)?;
        let mut flights = self.icon_flights.lock().await;
        let flight = if let Some(flight) = flights.get(name) { flight.clone() } else {
            let host = self.clone(); let name = name.to_owned(); let key = name.clone();
            let (tx, rx) = tokio::sync::oneshot::channel();
            tokio::spawn(async move {
                let result = host.load_icon(&name, rel, ext).await;
                host.icon_flights.lock().await.remove(&name);
                let _ = tx.send(result);
            });
            let flight = async move { rx.await.unwrap_or_else(|_| Err(AggregatorError::upstream(503, 0))) }.boxed().shared();
            flights.insert(key, flight.clone()); flight
        };
        drop(flights); flight.await
    }
    /// 这些图标里有几张已经存在本机。
    pub async fn count_saved_icons(&self, names: &'static [String]) -> usize {
        let Some(directory) = self.directory.as_ref().map(|d| d.join("icons")) else { return 0 };
        tokio::task::spawn_blocking(move || {
            let saved: std::collections::HashSet<std::ffi::OsString> = std::fs::read_dir(directory)
                .map(|entries| entries.flatten().map(|entry| entry.file_name()).collect())
                .unwrap_or_default();
            names.iter()
                .filter(|name| icon_path(name).is_ok_and(|(_, ext)| saved.contains(std::ffi::OsStr::new(&format!("{name}.{ext}")))))
                .count()
        }).await.unwrap_or(0)
    }
    /// 把这些图标都存到本机，已经有的不再下载。返回没拿到的张数；连着 `ICON_FAILURES` 张都拿不到时不再试剩下的。
    pub async fn save_icons(self: &Arc<Self>, names: &'static [String]) -> Result<(), usize> {
        let requests: Vec<_> = names.iter().map(|name| async move {
            // 只在内存里、没能存到本机的不算数。
            self.get_icon(name).await.is_ok() && self.has_saved_icon(name).await
        }).collect();
        let mut icons = futures_util::stream::iter(requests).buffer_unordered(ICON_DOWNLOADS);
        let (mut saved, mut in_a_row) = (0, 0);
        while let Some(icon) = icons.next().await {
            if icon { saved += 1; in_a_row = 0; } else { in_a_row += 1; }
            if in_a_row == ICON_FAILURES { break; }
        }
        if saved == names.len() { Ok(()) } else { Err(names.len() - saved) }
    }
    async fn has_saved_icon(&self, name: &str) -> bool {
        let Some(directory) = &self.directory else { return false };
        let Ok((_, ext)) = icon_path(name) else { return false };
        let path = directory.join("icons").join(format!("{name}.{ext}"));
        tokio::task::spawn_blocking(move || path.is_file()).await.unwrap_or(false)
    }
    async fn load_icon(&self, name: &str, rel: &str, ext: &str) -> Result<Arc<AggregatorIcon>, AggregatorError> {
        let path = self.directory.as_ref().map(|d| d.join("icons").join(format!("{name}.{ext}")));
        if let Some(local) = path.clone() {
            if let Ok(Ok(bytes)) = tokio::task::spawn_blocking(move || read_file_bounded(&local, ICON_BYTES)).await {
                if let Some(mime_type) = icon_mime(&bytes) { return Ok(Arc::new(AggregatorIcon { bytes, mime_type })); }
            }
        }
        let _permit = self.icon_semaphore.acquire().await.map_err(|_| AggregatorError::upstream(503, 0))?;
        #[cfg(test)] let origin = &self.icon_origin;
        #[cfg(not(test))] let origin = ICON_ORIGIN;
        let response = self.client.get(format!("{origin}{rel}")).send().await.map_err(|_| AggregatorError::upstream(503, 0))?;
        if !response.status().is_success() { return Err(AggregatorError::upstream(response.status().as_u16(), 0)); }
        let bytes = read_limited_body(response, ICON_BYTES).await?;
        let mime_type = icon_mime(&bytes).ok_or_else(|| AggregatorError::upstream(502, 0))?;
        if let Some(path) = path {
            let local = bytes.clone();
            let manifest_ready = self.icon_manifest_ready.clone();
            if !matches!(
                tokio::task::spawn_blocking(move || {
                    let res = atomic_write(&path, &local);
                    if res.is_ok()
                        && manifest_ready
                            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                            .is_ok()
                    {
                        if let Some(icons_dir) = path.parent() {
                            if !write_icon_manifest(icons_dir) {
                                manifest_ready.store(false, Ordering::Release);
                            }
                        }
                    }
                    res
                })
                .await,
                Ok(Ok(()))
            ) {
                log::warn!("Aggregator icon cache write unavailable; serving icon from memory");
            }
        }
        Ok(Arc::new(AggregatorIcon { bytes, mime_type }))
    }
    pub async fn mutate(
        &self,
        request: AggregatorMutateRequest,
    ) -> Result<AggregatorMutateResponse, AggregatorError> {
        self.mutate_authorized(request, || true).await
    }

    pub async fn mutate_authorized(
        &self,
        request: AggregatorMutateRequest,
        authorized: impl FnOnce() -> bool,
    ) -> Result<AggregatorMutateResponse, AggregatorError> {
        let mutation = normalize_mutation(&request)?;
        let _permit = self.upstream_semaphore.acquire().await.map_err(|_| AggregatorError::upstream(503, 0))?;
        if !authorized() {return Err(AggregatorError::invalid("Publication authorization expired"));}
        // No automatic mutation retries. Never log bodies, tokens, or upstream URLs.
        let response = self
            .client
            .request(
                mutation.method,
                format!("{}{}", self.origin(), mutation.path),
            )
            .header(reqwest::header::ACCEPT_ENCODING, "gzip")
            .json(&mutation.body)
            .send()
            .await
            .map_err(|_| AggregatorError::upstream(503, 0))?;
        let status = response.status().as_u16();
        if !(200..300).contains(&status) {
            return Err(AggregatorError::rejected(status));
        }
        let bytes = read_bounded_body(response).await?;
        let mut body = if bytes.is_empty() {
            json!({"success":true})
        } else {
            serde_json::from_slice::<Value>(&bytes)
                .map_err(|_| AggregatorError::upstream(502, 0))?
        };
        if body.get("success").and_then(Value::as_bool) == Some(false) {
            return Err(AggregatorError::rejected(400));
        }
        sanitize_write(&mut body, mutation.allow_owner_token);
        let owner_token = body
            .get("ownerToken")
            .and_then(Value::as_str)
            .map(str::to_owned);
        let data = body.get("data").cloned().unwrap_or(body);
        // Removing entries also removes their cooldown and ETag. A follow-up fetch
        // immediately observes the write instead of hitting an eight-second guard.
        if !mutation.invalidate.is_empty() { self.clear_endpoints(&mutation.invalidate).await; }
        Ok(AggregatorMutateResponse {
            action: request.action,
            data,
            upstream_status: status,
            owner_token,
        })
    }
    async fn fetch_offers(
        &self,
        request: AggregatorFetchRequest,
        n: Normalized,
    ) -> Result<AggregatorFetchResponse, AggregatorError> {
        let id = valid_id(request.id.as_deref().unwrap_or(""))?;
        let owner = request
            .owner_token
            .as_deref()
            .filter(|s| !s.is_empty() && s.len() <= 512)
            .ok_or_else(|| AggregatorError::invalid("Owner token required"))?;
        let _permit = self.upstream_semaphore.acquire().await.map_err(|_| AggregatorError::upstream(503, 0))?;
        {
            self.inner.lock().await.total_upstream_requests += 1;
        }
        let response = self
            .client
            .get(format!(
                "{}/api/shop/wanted/items/{id}/offers",
                self.origin()
            ))
            .header(reqwest::header::ACCEPT_ENCODING, "gzip")
            .query(&[("ownerToken", owner)])
            .send()
            .await
            .map_err(|_| AggregatorError::upstream(503, 0))?;
        let status = response.status().as_u16();
        if !(200..300).contains(&status) {
            return Err(AggregatorError::upstream(status, 0));
        }
        let body = read_bounded_body(response).await?;
        let data = normalize_body(
            n.endpoint,
            serde_json::from_slice(&body).map_err(|_| AggregatorError::upstream(502, 0))?,
        )?;
        let now = self.now();
        Ok(AggregatorFetchResponse {
            endpoint: n.endpoint,
            cache_key: format!("wanted_offers:{id}"),
            source: "network_fresh".into(),
            stale: false,
            degraded_reason: None,
            fetched_at: now,
            expires_at: now,
            cooldown_until: now,
            etag: None,
            upstream_status: Some(status),
            window_key: String::new(),
            data,
        })
    }
    /// Lists posts the caller owns. Tokens go only to the site that issued them; the
    /// result is never cached, persisted or counted against the shared backoff.
    async fn fetch_my_posts(
        &self,
        request: AggregatorFetchRequest,
        n: Normalized,
    ) -> Result<AggregatorFetchResponse, AggregatorError> {
        let tokens = normalize_owner_tokens(&request.owner_tokens.unwrap_or_default())?;
        let now = self.now();
        let mut response = AggregatorFetchResponse {
            endpoint: n.endpoint,
            cache_key: n.endpoint.name().into(),
            source: "network_fresh".into(),
            stale: false,
            degraded_reason: None,
            fetched_at: now,
            expires_at: now,
            cooldown_until: now,
            etag: None,
            upstream_status: None,
            window_key: String::new(),
            data: json!({"items": []}),
        };
        if tokens.is_empty() {
            return Ok(response);
        }
        let _permit = self.upstream_semaphore.acquire().await.map_err(|_| AggregatorError::upstream(503, 0))?;
        {
            self.inner.lock().await.total_upstream_requests += 1;
        }
        let upstream = self
            .client
            .post(format!("{}{}", self.origin(), n.path))
            .header(reqwest::header::ACCEPT_ENCODING, "gzip")
            .json(&json!({ "tokens": tokens }))
            .send()
            .await
            .map_err(|_| AggregatorError::upstream(503, 0))?;
        let status = upstream.status().as_u16();
        if !(200..300).contains(&status) {
            return Err(AggregatorError::upstream(status, 0));
        }
        let body = read_bounded_body(upstream).await?;
        let data = normalize_body(
            n.endpoint,
            serde_json::from_slice(&body).map_err(|_| AggregatorError::upstream(502, 0))?,
        )?;
        let items = data.get("items").filter(|v| v.is_array()).cloned().unwrap_or_else(|| json!([]));
        response.upstream_status = Some(status);
        response.fetched_at = self.now();
        response.data = json!({ "items": items });
        Ok(response)
    }
    pub async fn fetch(
        self: &Arc<Self>,
        request: AggregatorFetchRequest,
    ) -> Result<AggregatorFetchResponse, AggregatorError> {
        let n = normalize(&request)?;
        let now = self.now();
        let mut i = self.inner.lock().await;
        if purge_windows(&mut i, now) {
            i.dirty = true; drop(i); self.persist_now().await; i = self.inner.lock().await;
        }
        if n.endpoint == AggregatorEndpoint::WantedOffers {
            drop(i);
            if n.source.gameta_server().is_some() {
                return Ok(AggregatorFetchResponse {
                    endpoint: n.endpoint,
                    cache_key: n.key,
                    source: "memory_cache".into(),
                    stale: false,
                    degraded_reason: None,
                    fetched_at: now,
                    expires_at: now,
                    cooldown_until: now,
                    etag: None,
                    upstream_status: Some(200),
                    window_key: String::new(),
                    data: json!({ "offers": [] }),
                });
            }
            return self.fetch_offers(request, n).await;
        }
        if n.endpoint == AggregatorEndpoint::MyPosts {
            drop(i);
            if n.source.gameta_server().is_some() {
                return Ok(AggregatorFetchResponse {
                    endpoint: n.endpoint,
                    cache_key: n.key,
                    source: "memory_cache".into(),
                    stale: false,
                    degraded_reason: None,
                    fetched_at: now,
                    expires_at: now,
                    cooldown_until: now,
                    etag: None,
                    upstream_status: Some(200),
                    window_key: String::new(),
                    data: json!({ "items": [] }),
                });
            }
            return self.fetch_my_posts(request, n).await;
        }
        let cached = i.entries.get(&n.key).cloned();
        let backoff = i.backoff_for(n.source);
        if backoff.is_active(now) && (n.source == AggregatorSource::Cn || cached.is_some()) {
            let status = backoff.status;
            let retry_ms = backoff.until - now;
            i.total_cache_hits += u64::from(cached.is_some());
            return fallback(cached, AggregatorError::upstream(status, retry_ms))
                .map(|r| present(r, &n));
        }
        if let Some(ref c) = cached {
            if (request.force_refresh != Some(true) && now < c.response.expires_at)
                || now < c.response.cooldown_until
            {
                i.total_cache_hits += 1;
                i.lru.retain(|k| k != &n.key);
                i.lru.push_back(n.key.clone());
                let mut r = c.response.clone();
                r.source = if c.disk { "disk_cache" } else { "memory_cache" }.into();
                r.stale = now >= r.expires_at;
                return Ok(present(r, &n));
            }
        }
        let flight_key = format!("{}:{}", n.key, market_window(n.source, n.endpoint, now));
        let flight = if let Some((_, f)) = i.flights.get(&flight_key) {
            f.clone()
        } else {
            i.sequence += 1;
            let id = i.sequence;
            let generation = (
                i.generation,
                i.endpoint_generations
                    .get(n.endpoint.name())
                    .copied()
                    .unwrap_or(0),
            );
            let host = self.clone();
            let req = request.clone();
            let key = flight_key.clone();
            let (sender, receiver) = tokio::sync::oneshot::channel();
            // The host finishes even if every IPC/HTTP caller disconnects. The stored
            // receiver does not own an Arc back to the host, so cancellation cannot
            // leave a reference cycle or a permanently counted in-flight request.
            tokio::spawn(async move {
                let result = host.perform(req, cached, generation).await;
                let mut inner = host.inner.lock().await;
                if inner
                    .flights
                    .get(&key)
                    .is_some_and(|(current, _)| *current == id)
                {
                    inner.flights.remove(&key);
                }
                let _ = sender.send(result);
            });
            let flight = async move {
                receiver
                    .await
                    .unwrap_or_else(|_| Err(AggregatorError::upstream(503, 15_000)))
            }
            .boxed()
            .shared();
            i.flights.insert(flight_key, (id, flight.clone()));
            flight
        };
        drop(i);
        let result = flight.await;
        result.and_then(|r| {
            if r.window_key == market_window(n.source, n.endpoint, self.now()) {
                Ok(present(r, &n))
            } else {
                Err(window_error())
            }
        })
    }
    pub(crate) async fn fetch_gameta_raw(
        self: &Arc<Self>,
        req: gameta::GametaRawRequest<'_>,
    ) -> Result<gameta::GametaRawResult, AggregatorError> {
        let now = self.now();
        let flight_key = format!("{}:{}", req.path, req.window_key);
        let mut i = self.inner.lock().await;
        if i.gameta_backoff.is_active(now) {
            let status = i.gameta_backoff.status;
            let retry_ms = i.gameta_backoff.until - now;
            if let Some(stale) = i.gameta_raw.get_stale(&flight_key) {
                i.total_cache_hits += 1;
                let err = AggregatorError::upstream(status, retry_ms);
                return Ok(gameta::GametaRawResult {
                    entry: stale,
                    from_cache: true,
                    stale: true,
                    degraded_reason: Some(err.message),
                    upstream_status: Some(err.status),
                });
            }
            return Err(AggregatorError::upstream(status, retry_ms));
        }
        if !req.force_refresh {
            if let Some(entry) = i.gameta_raw.get_fresh(&flight_key, now) {
                i.total_cache_hits += 1;
                return Ok(gameta::GametaRawResult {
                    entry,
                    from_cache: true,
                    stale: false,
                    degraded_reason: None,
                    upstream_status: Some(200),
                });
            }
        } else if let Some(entry) = i.gameta_raw.get_stale(&flight_key) {
            if now < entry.cooldown_until {
                i.total_cache_hits += 1;
                let stale = now >= entry.expires_at;
                return Ok(gameta::GametaRawResult {
                    entry,
                    from_cache: true,
                    stale,
                    degraded_reason: None,
                    upstream_status: Some(200),
                });
            }
        }

        let stale_backup = i.gameta_raw.get_stale(&flight_key);
        let flight = if let Some((_, _, existing)) = i.gameta_raw_flights.get(&flight_key) {
            existing.clone()
        } else {
            i.sequence += 1;
            let id = i.sequence;
            let generation = gameta_kind_generation(&i, req.kind);
            let host = self.clone();
            let path = req.path.to_owned();
            let key = flight_key.clone();
            let kind = req.kind;
            let ttl_ms = req.ttl_ms;
            let (sender, receiver) = tokio::sync::oneshot::channel();
            tokio::spawn(async move {
                let result = host
                    .perform_gameta_raw(&path, kind, ttl_ms, &key, stale_backup, generation)
                    .await;
                let mut inner = host.inner.lock().await;
                if inner
                    .gameta_raw_flights
                    .get(&key)
                    .is_some_and(|(current, _, _)| *current == id)
                {
                    inner.gameta_raw_flights.remove(&key);
                }
                let _ = sender.send(result);
            });
            let flight = async move {
                receiver
                    .await
                    .unwrap_or_else(|_| Err(AggregatorError::upstream(503, 15_000)))
            }
            .boxed()
            .shared();
            i.gameta_raw_flights
                .insert(flight_key, (id, req.kind, flight.clone()));
            flight
        };
        drop(i);
        flight.await
    }
    async fn perform_gameta_raw(
        &self,
        path: &str,
        kind: gameta::GametaRawKind,
        ttl_ms: i64,
        cache_key: &str,
        stale_backup: Option<gameta::GametaRawEntry>,
        generation: (u64, u64),
    ) -> Result<gameta::GametaRawResult, AggregatorError> {
        let _permit = self
            .upstream_semaphore
            .acquire()
            .await
            .map_err(|_| AggregatorError::upstream(503, 0))?;
        {
            let now = self.now();
            let mut i = self.inner.lock().await;
            if i.gameta_backoff.is_active(now) {
                let status = i.gameta_backoff.status;
                let retry_ms = i.gameta_backoff.until - now;
                let err = AggregatorError::upstream(status, retry_ms);
                if let Some(stale) = stale_backup {
                    i.total_cache_hits += 1;
                    return Ok(gameta::GametaRawResult {
                        entry: stale,
                        from_cache: true,
                        stale: true,
                        degraded_reason: Some(err.message),
                        upstream_status: Some(err.status),
                    });
                }
                return Err(err);
            }
            i.total_upstream_requests += 1;
        }
        self.active.fetch_add(1, Ordering::Relaxed);
        let fetched = async {
            let resp = self
                .client
                .get(format!("{}{path}", self.gameta_origin()))
                .header(reqwest::header::USER_AGENT, "Mozilla/5.0")
                .header(reqwest::header::ACCEPT_ENCODING, "gzip")
                .send()
                .await
                .map_err(AggregatorError::transport)?;
            let status = resp.status().as_u16();
            let now = self.now();
            if !resp.status().is_success() {
                let retry = resp
                    .headers()
                    .get(reqwest::header::RETRY_AFTER)
                    .and_then(|v| v.to_str().ok())
                    .map(|s| retry_after(s, now))
                    .unwrap_or(0);
                return Err(AggregatorError::upstream(status, retry));
            }
            let body = read_bounded_body(resp).await?;
            let parsed: Value =
                serde_json::from_slice(&body).map_err(|_| AggregatorError::upstream(502, 0))?;
            Ok((status, now, parsed))
        }
        .await;
        self.active.fetch_sub(1, Ordering::Relaxed);

        let mut i = self.inner.lock().await;
        match fetched {
            Ok((status, now, value)) => {
                i.gameta_backoff.reset();
                let entry = gameta::GametaRawEntry {
                    kind,
                    fetched_at: now,
                    expires_at: now + ttl_ms,
                    cooldown_until: now + COOLDOWN,
                    value,
                };
                if gameta_kind_generation(&i, kind) == generation {
                    i.gameta_raw.insert(cache_key.to_owned(), entry.clone(), now);
                }
                Ok(gameta::GametaRawResult {
                    entry,
                    from_cache: false,
                    stale: false,
                    degraded_reason: None,
                    upstream_status: Some(status),
                })
            }
            Err(mut e) => {
                if e.status == 429 || e.status >= 500 {
                    let now = self.now();
                    e.retry_after_ms = i
                        .gameta_backoff
                        .record_failure(e.status, e.retry_after_ms, now);
                }
                if let Some(stale) = stale_backup {
                    Ok(gameta::GametaRawResult {
                        entry: stale,
                        from_cache: true,
                        stale: true,
                        degraded_reason: Some(e.message),
                        upstream_status: Some(e.status),
                    })
                } else {
                    Err(e)
                }
            }
        }
    }
    fn store_memory_entry(&self, i: &mut Inner, n: &Normalized, r: &AggregatorFetchResponse) {
        let entry = CacheEntry {
            response: r.clone(),
            disk: false,
        };
        let should_persist = r.source != "network_304" && persistable(&entry);
        i.lru.retain(|k| k != &n.key);
        i.lru.push_back(n.key.clone());
        i.entries.insert(n.key.clone(), entry);
        if n.endpoint == AggregatorEndpoint::ShopItemCatalog {
            let catalog_count = i
                .entries
                .values()
                .filter(|e| e.response.endpoint == AggregatorEndpoint::ShopItemCatalog)
                .count();
            let mut excess = catalog_count.saturating_sub(CATALOG_CAPACITY);
            while excess > 0 {
                let Some(pos) = i.lru.iter().position(|k| {
                    i.entries.get(k).is_some_and(|e| {
                        e.response.endpoint == AggregatorEndpoint::ShopItemCatalog
                    })
                }) else {
                    break;
                };
                if let Some(k) = i.lru.remove(pos) {
                    i.entries.remove(&k);
                }
                excess -= 1;
            }
        }
        while i.entries.len() > CAPACITY {
            if let Some(k) = i.lru.pop_front() {
                i.entries.remove(&k);
            }
        }
        if should_persist {
            self.persist(i);
        }
    }
    async fn perform(
        self: &Arc<Self>,
        request: AggregatorFetchRequest,
        cached: Option<CacheEntry>,
        generation: (u64, u64),
    ) -> Result<AggregatorFetchResponse, AggregatorError> {
        let n = normalize(&request)?;
        let requested_window = market_window(n.source, n.endpoint, self.now());
        let cached = cached.filter(|c| c.response.window_key == requested_window);
        if let Some(server) = n.source.gameta_server() {
            let result = gameta::fetch_gameta(self, &request, &n, server).await;
            let mut i = self.inner.lock().await;
            if requested_window != market_window(n.source, n.endpoint, self.now()) {
                return Err(window_error());
            }
            let cached = cached.filter(|c| c.response.window_key == requested_window);
            return match result {
                Ok(r) => {
                    if !r.stale
                        && (
                            i.generation,
                            i.endpoint_generations
                                .get(n.endpoint.name())
                                .copied()
                                .unwrap_or(0),
                        ) == generation
                    {
                        self.store_memory_entry(&mut i, &n, &r);
                    }
                    Ok(r)
                }
                Err(e) => fallback(cached, e),
            };
        }
        let _permit = self.upstream_semaphore.acquire().await.map_err(|_| AggregatorError::upstream(503, 0))?;
        self.active.fetch_add(1, Ordering::Relaxed);
        {
            self.inner.lock().await.total_upstream_requests += 1;
        }
        let mut req = self
            .client
            .get(format!("{}{}", self.origin(), n.path))
            .header(reqwest::header::ACCEPT_ENCODING, "gzip")
            .query(&n.query);
        // ETag is valid only for the same normalized query AND reset window.
        if let Some(etag) = cached.as_ref().and_then(|c| c.response.etag.as_ref()) {
            req = req.header(reqwest::header::IF_NONE_MATCH, etag);
        }
        let result = self.read_response(req, cached.as_ref(), &n).await;
        self.active.fetch_sub(1, Ordering::Relaxed);
        let mut i = self.inner.lock().await;
        if requested_window != market_window(n.source, n.endpoint, self.now()) {
            return Err(window_error());
        }
        let cached = cached.filter(|c| c.response.window_key == requested_window);
        match result {
            Ok(r) => {
                i.cn_backoff.reset();
                if r.source == "network_304" {
                    i.total_not_modified_hits += 1;
                }
                if (
                    i.generation,
                    i.endpoint_generations
                        .get(n.endpoint.name())
                        .copied()
                        .unwrap_or(0),
                ) == generation
                {
                    self.store_memory_entry(&mut i, &n, &r);
                }
                Ok(r)
            }
            Err(mut e) => {
                if e.status == 429
                    || (e.status >= 500 && n.endpoint != AggregatorEndpoint::ShopItemCatalog)
                {
                    let now = self.now();
                    e.retry_after_ms = i
                        .cn_backoff
                        .record_failure(e.status, e.retry_after_ms, now);
                }
                fallback(cached, e)
            }
        }
    }
    async fn read_response(
        &self,
        req: reqwest::RequestBuilder,
        cached: Option<&CacheEntry>,
        n: &Normalized,
    ) -> Result<AggregatorFetchResponse, AggregatorError> {
        let resp = req
            .send()
            .await
            .map_err(AggregatorError::transport)?;
        let status = resp.status().as_u16();
        let now = self.now();
        let etag = resp
            .headers()
            .get(reqwest::header::ETAG)
            .and_then(|v| v.to_str().ok())
            .map(str::to_owned);
        if status == 304 {
            let mut r = cached
                .ok_or_else(|| AggregatorError::upstream(502, 0))?
                .response
                .clone();
            r.source = "network_304".into();
            r.stale = false;
            r.degraded_reason = None;
            r.upstream_status = Some(304);
            r.fetched_at = now;
            r.expires_at = now + n.ttl;
            r.cooldown_until = now + COOLDOWN;
            r.window_key = window_key(n.endpoint, now);
            if etag.is_some() {
                r.etag = etag;
            }
            return Ok(r);
        }
        if !resp.status().is_success() {
            let retry = resp
                .headers()
                .get(reqwest::header::RETRY_AFTER)
                .and_then(|v| v.to_str().ok())
                .map(|s| retry_after(s, now))
                .unwrap_or(0);
            return Err(AggregatorError::upstream(status, retry));
        }
        // Bound body size, including chunked responses, before JSON parsing.
        let body = read_bounded_body(resp).await?;
        let mut data = if n.endpoint == AggregatorEndpoint::VegetableExport {
            export_text(&body)?
        } else {
            normalize_body(
                n.endpoint,
                serde_json::from_slice(&body).map_err(|_| AggregatorError::upstream(502, 0))?,
            )?
        };
        filter_window_items(n.endpoint, &mut data, now);
        Ok(AggregatorFetchResponse {
            endpoint: n.endpoint,
            cache_key: n.key.clone(),
            source: "network_fresh".into(),
            stale: false,
            degraded_reason: None,
            fetched_at: now,
            expires_at: now + n.ttl,
            cooldown_until: now + COOLDOWN,
            etag,
            upstream_status: Some(status),
            window_key: window_key(n.endpoint, now),
            data,
        })
    }
}
fn decode_gzip(bytes: &[u8], max: usize) -> Result<Vec<u8>, AggregatorError> {
    let decoder = flate2::read::GzDecoder::new(bytes);
    let mut body = Vec::new();
    decoder.take(max as u64 + 1).read_to_end(&mut body).map_err(|_| AggregatorError::upstream(502, 0))?;
    if body.len() > max { return Err(AggregatorError::upstream(502, 0)); }
    Ok(body)
}
async fn read_bounded_body(response: reqwest::Response) -> Result<Vec<u8>, AggregatorError> {
    read_limited_body(response, MAX_BYTES).await
}
async fn read_limited_body(mut response: reqwest::Response, max: usize) -> Result<Vec<u8>, AggregatorError> {
    let gzip = response.headers().get(reqwest::header::CONTENT_ENCODING).and_then(|s| s.to_str().ok()).is_some_and(|s| s.eq_ignore_ascii_case("gzip"));
    let mut body = Vec::new();
    while let Some(chunk) = response.chunk().await.map_err(AggregatorError::transport)? {
        if body.len() + chunk.len() > max { return Err(AggregatorError::upstream(502, 0)); }
        body.extend_from_slice(&chunk);
    }
    if gzip { tokio::task::spawn_blocking(move || decode_gzip(&body, max)).await.map_err(|_| AggregatorError::upstream(502, 0))? } else { Ok(body) }
}
fn retry_after(s: &str, now: i64) -> i64 {
    s.parse::<i64>()
        .ok()
        .map(|n| n.saturating_mul(1000).max(0))
        .or_else(|| {
            DateTime::parse_from_rfc2822(s)
                .ok()
                .map(|d| (d.timestamp_millis() - now).max(0))
        })
        .unwrap_or(0)
}
fn fallback(
    cached: Option<CacheEntry>,
    e: AggregatorError,
) -> Result<AggregatorFetchResponse, AggregatorError> {
    if let Some(c) = cached {
        let mut r = c.response;
        r.source = "stale_fallback".into();
        r.stale = true;
        r.degraded_reason = Some(e.message);
        r.upstream_status = Some(e.status);
        Ok(r)
    } else {
        Err(e)
    }
}

#[cfg(test)]
mod tests;

//! Online redeem-code catalog (with local cache + built-in fallback) and UID-scoped redemption state.
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::Duration;

use chrono::{DateTime, FixedOffset, NaiveDate, NaiveDateTime, TimeZone, Utc};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use super::account_rules::{active_key, normalize_account_key, uid_files, unread, valid_account_key};
use obsyc_storage::{get_app_data_dir, get_exe_directory, read_json, write_atomic};

pub const REDEEM_CODES_API_URL: &str = "https://petiti-planet.holyfox.net/api/codes";
const CACHE_TTL_SECS: i64 = 10 * 60;
const HTTP_TIMEOUT_SECS: u64 = 8;
const MAX_RESPONSE_BYTES: usize = 512 * 1024;
const CACHE_SCHEMA_VERSION: u64 = 1;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct RedeemCodeEntry {
    pub code: String,
    #[serde(default)]
    pub reward: String,
    #[serde(default)]
    pub all_rewards: String,
    #[serde(default)]
    pub expires_at: String,
}

#[derive(Clone, Debug)]
struct CatalogSnapshot {
    author: String,
    codes: Vec<RedeemCodeEntry>,
    source: String,
    fetched_at: Option<String>,
    stale: bool,
    error: Option<String>,
}

/// Persistent outcomes take precedence over catalog expiry.
#[derive(Clone, Copy, Debug, Serialize)]
#[serde(rename_all = "lowercase")]
enum RecordStatus {
    /// The account has claimed this reward.
    Redeemed,
    /// The game rejected this code.
    Invalid,
}

/// One account's recorded redemption attempt.
#[derive(Clone, Debug)]
struct CodeRecord {
    /// Outcome reported by the game or set manually.
    status: RecordStatus,
    message: String,
    updated_at: Option<String>,
}

fn server_offset() -> FixedOffset {
    FixedOffset::east_opt(8 * 3600).expect("UTC+8 fixed offset is valid")
}

fn now_server_rfc3339() -> String {
    Utc::now()
        .with_timezone(&server_offset())
        .format("%Y-%m-%dT%H:%M:%S%:z")
        .to_string()
}

fn parse_rfc3339_ts(raw: Option<&str>) -> Option<i64> {
    let text = raw?.trim();
    if text.is_empty() {
        return None;
    }
    DateTime::parse_from_rfc3339(text)
        .ok()
        .map(|dt| dt.timestamp())
}

pub(crate) fn parse_expires_at_utc(raw: &str) -> Option<DateTime<Utc>> {
    let text = raw.trim();
    if text.is_empty() {
        return None;
    }
    let offset = server_offset();
    for fmt in [
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y/%m/%d %H:%M:%S",
        "%Y/%m/%d %H:%M",
    ] {
        if let Ok(naive) = NaiveDateTime::parse_from_str(text, fmt) {
            if let Some(dt) = offset.from_local_datetime(&naive).single() {
                return Some(dt.with_timezone(&Utc));
            }
        }
    }
    for fmt in ["%Y-%m-%d", "%Y/%m/%d"] {
        if let Ok(date) = NaiveDate::parse_from_str(text, fmt) {
            if let Some(naive) = date.and_hms_opt(23, 59, 59) {
                if let Some(dt) = offset.from_local_datetime(&naive).single() {
                    return Some(dt.with_timezone(&Utc));
                }
            }
        }
    }
    if let Ok(dt) = DateTime::parse_from_rfc3339(text) {
        return Some(dt.with_timezone(&Utc));
    }
    None
}

pub(crate) fn is_code_expired_at(expires_at: &str, now_utc: DateTime<Utc>) -> bool {
    parse_expires_at_utc(expires_at).is_some_and(|exp| now_utc > exp)
}

pub(crate) fn parse_catalog_value(value: &Value) -> (String, Vec<RedeemCodeEntry>) {
    let author = value
        .get("author")
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("")
        .to_string();

    let raw_codes = match value {
        Value::Object(map) => map.get("codes").and_then(Value::as_array),
        Value::Array(arr) => Some(arr),
        _ => None,
    };

    let Some(items) = raw_codes else {
        return (author, Vec::new());
    };

    let mut seen = BTreeSet::new();
    let mut entries = Vec::new();
    for item in items {
        let entry = match item {
            Value::String(code) => RedeemCodeEntry {
                code: code.trim().to_string(),
                reward: String::new(),
                all_rewards: String::new(),
                expires_at: String::new(),
            },
            Value::Object(obj) => RedeemCodeEntry {
                code: obj
                    .get("code")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .unwrap_or("")
                    .to_string(),
                reward: obj
                    .get("reward")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .unwrap_or("")
                    .to_string(),
                all_rewards: obj
                    .get("all_rewards")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .unwrap_or("")
                    .to_string(),
                expires_at: obj
                    .get("expires_at")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .unwrap_or("")
                    .to_string(),
            },
            _ => continue,
        };
        if entry.code.is_empty() || !seen.insert(entry.code.clone()) {
            continue;
        }
        entries.push(entry);
    }

    (author, entries)
}

fn cache_path(root: &Path) -> PathBuf {
    root.join("config/redeem_codes_cache.json")
}

fn builtin_path(exe_dir: &Path) -> PathBuf {
    exe_dir.join("resource/data/redeem_codes.json")
}

fn read_cached_catalog(root: &Path) -> Option<CatalogSnapshot> {
    let doc = read_json(&cache_path(root)).ok().flatten()?;
    let (author, codes) = parse_catalog_value(&doc);
    if codes.is_empty() {
        return None;
    }
    let fetched_at = doc
        .get("fetched_at")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    Some(CatalogSnapshot {
        author,
        codes,
        source: "cache".to_string(),
        fetched_at,
        stale: false,
        error: None,
    })
}

fn read_builtin_catalog(exe_dir: &Path) -> CatalogSnapshot {
    let doc = read_json(&builtin_path(exe_dir))
        .ok()
        .flatten()
        .unwrap_or(Value::Null);
    let (author, codes) = parse_catalog_value(&doc);
    let fetched_at = doc
        .get("updated_at")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    CatalogSnapshot {
        author,
        codes,
        source: "builtin".to_string(),
        fetched_at,
        stale: true,
        error: None,
    }
}

fn save_catalog_cache(root: &Path, author: &str, codes: &[RedeemCodeEntry], fetched_at: &str) {
    let payload = json!({
        "schema_version": CACHE_SCHEMA_VERSION,
        "source_url": REDEEM_CODES_API_URL,
        "author": author,
        "fetched_at": fetched_at,
        "codes": codes,
    });
    if let Ok(bytes) = serde_json::to_vec_pretty(&payload) {
        let _ = write_atomic(&cache_path(root), bytes);
    }
}

fn is_cache_fresh(snapshot: &CatalogSnapshot, now_ts: i64) -> bool {
    parse_rfc3339_ts(snapshot.fetched_at.as_deref())
        .is_some_and(|fetched_ts| now_ts.saturating_sub(fetched_ts) < CACHE_TTL_SECS)
}

async fn fetch_remote_catalog(user_agent: &str) -> Result<(String, Vec<RedeemCodeEntry>), String> {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(HTTP_TIMEOUT_SECS))
        .user_agent(user_agent)
        .build()
        .map_err(|e| format!("无法创建网络客户端：{e}"))?;

    let resp = client
        .get(REDEEM_CODES_API_URL)
        .header(reqwest::header::ACCEPT, "application/json")
        .send()
        .await
        .map_err(|e| format!("请求兑换码接口失败：{e}"))?;

    if !resp.status().is_success() {
        return Err(format!("兑换码接口返回异常状态：{}", resp.status()));
    }

    let bytes = resp
        .bytes()
        .await
        .map_err(|e| format!("读取兑换码响应失败：{e}"))?;
    if bytes.len() > MAX_RESPONSE_BYTES {
        return Err("兑换码接口响应超出大小限制。".to_string());
    }

    let text = String::from_utf8_lossy(&bytes);
    let parsed: Value = serde_json::from_str(text.trim_start_matches('\u{feff}'))
        .map_err(|_| "兑换码接口 JSON 格式无效。".to_string())?;
    let (author, codes) = parse_catalog_value(&parsed);
    if codes.is_empty() {
        return Err("兑换码接口返回列表为空。".to_string());
    }
    Ok((author, codes))
}

async fn resolve_catalog(
    root: &Path,
    exe_dir: &Path,
    force_refresh: bool,
    user_agent: &str,
) -> CatalogSnapshot {
    let cached = {
        let root = root.to_path_buf();
        tokio::task::spawn_blocking(move || read_cached_catalog(&root))
            .await
            .ok()
            .flatten()
    };
    let now_ts = Utc::now().timestamp();

    if !force_refresh {
        if let Some(ref c) = cached {
            if is_cache_fresh(c, now_ts) {
                return c.clone();
            }
        }
    }

    match fetch_remote_catalog(user_agent).await {
        Ok((author, codes)) => {
            let fetched_at = now_server_rfc3339();
            let root = root.to_path_buf();
            let author_cache = author.clone();
            let codes_cache = codes.clone();
            let fetched_at_cache = fetched_at.clone();
            let _ = tokio::task::spawn_blocking(move || {
                save_catalog_cache(&root, &author_cache, &codes_cache, &fetched_at_cache);
            })
            .await;
            CatalogSnapshot {
                author,
                codes,
                source: "remote".to_string(),
                fetched_at: Some(fetched_at),
                stale: false,
                error: None,
            }
        }
        Err(err) => {
            if let Some(mut c) = cached {
                c.stale = true;
                c.error = Some(err);
                return c;
            }
            let exe_dir = exe_dir.to_path_buf();
            let mut fallback = tokio::task::spawn_blocking(move || read_builtin_catalog(&exe_dir))
                .await
                .unwrap_or_else(|_| CatalogSnapshot {
                    author: String::new(),
                    codes: Vec::new(),
                    source: "builtin".to_string(),
                    fetched_at: None,
                    stale: true,
                    error: None,
                });
            fallback.stale = true;
            fallback.error = Some(err);
            fallback
        }
    }
}

fn extract_bucket_records(bucket: &Value) -> BTreeMap<String, CodeRecord> {
    let mut records = BTreeMap::new();
    let Some(obj) = bucket.as_object() else {
        return records;
    };
    if let Some(list) = obj.get("redeemed_codes").and_then(Value::as_array) {
        for item in list {
            if let Some(code) = item.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                records.insert(
                    code.to_string(),
                    CodeRecord {
                        status: RecordStatus::Redeemed,
                        message: String::new(),
                        updated_at: None,
                    },
                );
            }
        }
    }
    if let Some(map) = obj.get("redeemed_records").and_then(Value::as_object) {
        for (raw_code, rec) in map {
            let code = raw_code.trim();
            if code.is_empty() {
                continue;
            }
            let status = match rec.get("status").and_then(Value::as_str) {
                Some("invalid") => RecordStatus::Invalid,
                _ => RecordStatus::Redeemed,
            };
            let message = rec
                .get("message")
                .and_then(Value::as_str)
                .map(str::trim)
                .unwrap_or("")
                .to_string();
            let updated_at = rec
                .get("updated_at")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            records.insert(
                code.to_string(),
                CodeRecord {
                    status,
                    message,
                    updated_at,
                },
            );
        }
    }
    records
}

fn bucket_updated_at(bucket: &Value) -> Option<String> {
    let obj = bucket.as_object()?;
    for field in ["redeem_updated_at", "last_seen_at", "updated_at"] {
        if let Some(val) = obj
            .get(field)
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return Some(val.to_string());
        }
    }
    None
}

fn latest_timestamp(a: Option<String>, b: Option<String>) -> Option<String> {
    match (a, b) {
        (Some(x), Some(y)) => {
            let tx = parse_rfc3339_ts(Some(&x)).unwrap_or(i64::MIN);
            let ty = parse_rfc3339_ts(Some(&y)).unwrap_or(i64::MIN);
            if ty > tx {
                Some(y)
            } else {
                Some(x)
            }
        }
        (Some(x), None) => Some(x),
        (None, Some(y)) => Some(y),
        (None, None) => None,
    }
}

struct DiscoveredAccounts {
    active_key: Option<String>,
    records_by_key: BTreeMap<String, BTreeMap<String, CodeRecord>>,
    updated_by_key: BTreeMap<String, Option<String>>,
    ordered_keys: Vec<String>,
}

fn discover_accounts(root: &Path) -> DiscoveredAccounts {
    let mut records_by_key: BTreeMap<String, BTreeMap<String, CodeRecord>> = BTreeMap::new();
    let mut updated_by_key: BTreeMap<String, Option<String>> = BTreeMap::new();

    // 1. The account in use + `config/accounts/CN/*.json`
    let active_key = active_key(root);
    let mut keys = uid_files(&root.join("config/accounts/CN"));
    keys.extend(active_key.clone());

    // 2. `config/fishing_stats/CN/*.json` (cross-system UID discovery)
    let fishing = root.join("config/fishing_stats/CN");
    for key in uid_files(&fishing) {
        let path = fishing.join(format!("{}.json", &key[3..]));
        let fish_updated = read_json(&path).ok().flatten().and_then(|v| {
            v.get("updated_at")
                .and_then(Value::as_str)
                .map(str::to_string)
        });
        updated_by_key.insert(key.clone(), fish_updated);
        keys.insert(key);
    }

    // 3. `config/account_state.json` (redeem state)
    let mut default_has_records = false;
    if let Ok(Some(state)) = read_json(&root.join("config/account_state.json")) {
        if let Some(accounts) = state.get("accounts").and_then(Value::as_object) {
            for (raw_key, bucket) in accounts {
                let norm = normalize_account_key(raw_key);
                let bucket_recs = extract_bucket_records(bucket);
                if norm == "default" && !bucket_recs.is_empty() {
                    default_has_records = true;
                }
                let slot = records_by_key.entry(norm.clone()).or_default();
                for (code, rec) in bucket_recs {
                    slot.insert(code, rec);
                }
                let updated = bucket_updated_at(bucket);
                let up_slot = updated_by_key.entry(norm.clone()).or_insert(None);
                *up_slot = latest_timestamp(up_slot.take(), updated);
                if norm.starts_with("CN:") {
                    keys.insert(norm);
                }
            }
        }
    }

    if keys.is_empty()
        || default_has_records
        || root.join("config/fishing_stats/default.json").is_file()
    {
        keys.insert("default".to_string());
    }

    let mut ordered_keys: Vec<String> = keys.into_iter().collect();
    ordered_keys.sort_by(|a, b| {
        let a_default = u8::from(a == "default");
        let b_default = u8::from(b == "default");
        if a_default != b_default {
            return a_default.cmp(&b_default);
        }
        let a_active = u8::from(active_key.as_deref() == Some(a.as_str()));
        let b_active = u8::from(active_key.as_deref() == Some(b.as_str()));
        if a_active != b_active {
            return b_active.cmp(&a_active);
        }
        let ta =
            parse_rfc3339_ts(updated_by_key.get(a).and_then(|v| v.as_deref())).unwrap_or(i64::MIN);
        let tb =
            parse_rfc3339_ts(updated_by_key.get(b).and_then(|v| v.as_deref())).unwrap_or(i64::MIN);
        tb.cmp(&ta).then_with(|| a.cmp(b))
    });

    DiscoveredAccounts {
        active_key,
        records_by_key,
        updated_by_key,
        ordered_keys,
    }
}

fn build_state_response(
    root: &Path,
    catalog: CatalogSnapshot,
    requested_key: Option<String>,
    now_utc: DateTime<Utc>,
) -> Value {
    let mut discovered = discover_accounts(root);
    let selected_key = requested_key
        .as_deref()
        .map(str::trim)
        .filter(|k| !k.is_empty() && (*k == "default" || valid_account_key(k)))
        .map(str::to_string)
        .unwrap_or_else(|| {
            discovered
                .active_key
                .clone()
                .or_else(|| discovered.ordered_keys.first().cloned())
                .unwrap_or_else(|| "default".to_string())
        });

    if !discovered.ordered_keys.contains(&selected_key) {
        discovered.ordered_keys.push(selected_key.clone());
    }

    let empty_records = BTreeMap::new();
    let selected_records = discovered
        .records_by_key
        .get(&selected_key)
        .unwrap_or(&empty_records);
    let catalog_code_set: BTreeSet<&str> = catalog.codes.iter().map(|e| e.code.as_str()).collect();

    // Stable display order within each status, shared by the web and desktop clients.
    let mut available = Vec::new();
    let mut redeemed = Vec::new();
    let mut invalid = Vec::new();
    let mut expired = Vec::new();
    let mut active_catalog_codes = Vec::new();
    for entry in &catalog.codes {
        let is_expired = is_code_expired_at(&entry.expires_at, now_utc);
        if !is_expired {
            active_catalog_codes.push(entry);
        }
        let record = selected_records.get(&entry.code);
        let (bucket, status) = match record.map(|r| r.status) {
            Some(RecordStatus::Redeemed) => (&mut redeemed, "redeemed"),
            Some(RecordStatus::Invalid) => (&mut invalid, "invalid"),
            None if is_expired => (&mut expired, "expired"),
            None => (&mut available, "available"),
        };
        bucket.push(json!({
            "code": entry.code,
            "reward": entry.reward,
            "all_rewards": entry.all_rewards,
            "expires_at": entry.expires_at,
            "is_expired": is_expired,
            "status": status,
            "redeemed_at": record.and_then(|r| r.updated_at.as_deref()),
            "record_message": record.map(|r| r.message.as_str()).unwrap_or(""),
        }));
    }
    let total_active_count = active_catalog_codes.len();

    let mut accounts = Vec::new();
    for key in &discovered.ordered_keys {
        let recs = discovered.records_by_key.get(key);
        let redeemed_active = active_catalog_codes
            .iter()
            .filter(|entry| recs.is_some_and(|m| m.contains_key(&entry.code)))
            .count();
        let label = key
            .strip_prefix("CN:")
            .map(|uid| format!("UID {uid}"))
            .unwrap_or_else(|| "默认记录".to_string());
        accounts.push(json!({
            "key": key,
            "uid": key.strip_prefix("CN:"),
            "label": label,
            "redeemed_count": redeemed_active,
            "total_active_count": total_active_count,
            "updated_at": discovered.updated_by_key.get(key).cloned().flatten(),
            "is_active": discovered.active_key.as_deref() == Some(key.as_str()),
        }));
    }

    let summary = json!({
        "available": available.len(),
        "redeemed": redeemed.len(),
        "invalid": invalid.len(),
        "expired": expired.len(),
        "activeTotal": total_active_count,
        "total": catalog.codes.len(),
    });
    available.reserve(catalog.codes.len() - available.len());
    available.extend(redeemed);
    available.extend(invalid);
    available.extend(expired);

    let custom_redeemed: Vec<Value> = selected_records
        .iter()
        .filter(|(code, _)| !catalog_code_set.contains(code.as_str()))
        .map(|(code, rec)| {
            json!({
                "code": code,
                "status": rec.status,
                "redeemed_at": rec.updated_at,
                "record_message": rec.message,
            })
        })
        .collect();

    let mut response = json!({
        "selected_key": selected_key,
        "active_key": discovered.active_key,
        "accounts": accounts,
        "catalog": {
            "author": catalog.author,
            "source": catalog.source,
            "fetched_at": catalog.fetched_at,
            "stale": catalog.stale,
            "error": catalog.error,
        },
        "custom_redeemed": custom_redeemed,
    });
    response["summary"] = summary;
    response["codes"] = Value::Array(available);
    response
}

fn update_code_status_file(
    root: &Path,
    account_key: Option<String>,
    code: &str,
    redeemed: bool,
) -> Result<String, String> {
    let clean_code = code.trim();
    if clean_code.is_empty() || clean_code.len() > 64 || clean_code.chars().any(|c| c.is_control())
    {
        return Err("兑换码格式无效。".to_string());
    }
    let target_key = match account_key.as_deref().map(str::trim) {
        Some(raw) if !raw.is_empty() => {
            if raw == "default" || valid_account_key(raw) {
                raw.to_string()
            } else {
                return Err("无效的账号标识。".to_string());
            }
        }
        _ => "default".to_string(),
    };

    let config_dir = root.join("config");
    std::fs::create_dir_all(&config_dir).map_err(|_| "无法创建配置目录。".to_string())?;
    let lock = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(config_dir.join("account_state.lock"))
        .map_err(|_| "无法打开账号状态锁文件。".to_string())?;
    lock.lock()
        .map_err(|_| "无法锁定账号状态文件。".to_string())?;

    let state_path = config_dir.join("account_state.json");
    let mut state = read_json(&state_path)
        .map_err(|error| unread("账号状态", error))?
        .filter(Value::is_object)
        .unwrap_or_else(|| json!({ "current_uid": Value::Null, "accounts": {} }));

    let state_obj = state
        .as_object_mut()
        .ok_or_else(|| "账号状态格式无效。".to_string())?;
    if !state_obj.get("accounts").is_some_and(Value::is_object) {
        state_obj.insert("accounts".to_string(), json!({}));
    }
    let accounts_obj = state_obj
        .get_mut("accounts")
        .and_then(Value::as_object_mut)
        .ok_or_else(|| "账号表格式无效。".to_string())?;

    // Manual edits don't change current_uid. Leave progress and other journals at their original key.
    let mut merged_legacy = BTreeMap::new();
    if let Some(bare_uid) = target_key.strip_prefix("CN:") {
        if let Some(legacy_bucket) = accounts_obj.get_mut(bare_uid) {
            merged_legacy = extract_bucket_records(legacy_bucket);
            if let Some(fields) = legacy_bucket.as_object_mut() {
                for field in ["redeemed_codes", "redeemed_records", "redeem_updated_at"] {
                    fields.remove(field);
                }
                if fields.is_empty() {
                    accounts_obj.remove(bare_uid);
                }
            }
        }
    }

    if !accounts_obj.get(&target_key).is_some_and(Value::is_object) {
        accounts_obj.insert(target_key.clone(), json!({}));
    }
    let bucket_obj = accounts_obj
        .get_mut(&target_key)
        .and_then(Value::as_object_mut)
        .ok_or_else(|| "账号桶格式无效。".to_string())?;

    let mut done_list: Vec<String> = bucket_obj
        .get("redeemed_codes")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(str::trim))
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();

    let mut records_map: Map<String, Value> = bucket_obj
        .get("redeemed_records")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();

    for (legacy_code, legacy_rec) in merged_legacy {
        if !done_list.iter().any(|c| c == &legacy_code) {
            done_list.push(legacy_code.clone());
        }
        records_map.entry(legacy_code).or_insert_with(|| {
            json!({
                "status": legacy_rec.status,
                "message": legacy_rec.message,
                "updated_at": legacy_rec.updated_at,
            })
        });
    }

    let now_iso = now_server_rfc3339();
    if redeemed {
        if !done_list.iter().any(|c| c == clean_code) {
            done_list.push(clean_code.to_string());
        }
        records_map.insert(
            clean_code.to_string(),
            json!({
                "status": "redeemed",
                "message": "手动标记已兑换",
                "updated_at": now_iso,
            }),
        );
    } else {
        done_list.retain(|c| c != clean_code);
        records_map.remove(clean_code);
    }

    bucket_obj.insert("redeemed_codes".to_string(), json!(done_list));
    bucket_obj.insert("redeemed_records".to_string(), Value::Object(records_map));
    bucket_obj.insert("redeem_updated_at".to_string(), json!(now_iso));

    let bytes = serde_json::to_vec_pretty(&state).map_err(|_| "账号状态编码失败。".to_string())?;
    write_atomic(&state_path, bytes).map_err(|_| "无法保存账号状态文件。".to_string())?;
    Ok(target_key)
}

/// 获取兑换码目录与当前账号兑换状态的核心实现（不依赖 Tauri）。
pub async fn get_redeem_codes_state(
    user_agent: &str,
    account_key: Option<String>,
    force_refresh: Option<bool>,
) -> Result<Value, String> {
    let root = get_app_data_dir()?;
    let exe_dir = get_exe_directory()?;
    let catalog =
        resolve_catalog(&root, &exe_dir, force_refresh.unwrap_or(false), user_agent).await;
    let now_utc = Utc::now();
    tokio::task::spawn_blocking(move || build_state_response(&root, catalog, account_key, now_utc))
        .await
        .map_err(|e| e.to_string())
}

/// 更新指定账号的兑换码状态并通过事件总线广播变更的核心实现（不依赖 Tauri）。
pub async fn set_redeem_code_status(
    on_change: impl FnOnce(),
    account_key: Option<String>,
    code: String,
    redeemed: bool,
) -> Result<Value, String> {
    let root = get_app_data_dir()?;
    let exe_dir = get_exe_directory()?;
    let root_write = root.clone();
    let target_key = tokio::task::spawn_blocking(move || {
        update_code_status_file(&root_write, account_key, &code, redeemed)
    })
    .await
    .map_err(|e| e.to_string())??;

    let now_utc = Utc::now();
    let result = tokio::task::spawn_blocking(move || {
        let catalog = read_cached_catalog(&root).unwrap_or_else(|| read_builtin_catalog(&exe_dir));
        build_state_response(&root, catalog, Some(target_key), now_utc)
    })
    .await
    .map_err(|e| e.to_string())?;
    on_change();
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::make_temp_root;

    #[test]
    fn parses_api_and_legacy_catalog_payloads() {
        let api_val = json!({
            "author": "MortalCat",
            "codes": [
                {"code": "XBGD1204", "reward": "奇物海哨*10", "all_rewards": "", "expires_at": "2027-01-03 10:00"},
                {"code": "XBGD1204", "reward": "dup", "all_rewards": "", "expires_at": ""},
                {"code": "XBGD666", "reward": "碎钱*50", "all_rewards": "", "expires_at": ""}
            ]
        });
        let (author, entries) = parse_catalog_value(&api_val);
        assert_eq!(author, "MortalCat");
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].code, "XBGD1204");
        assert_eq!(entries[0].reward, "奇物海哨*10");
        assert_eq!(entries[0].expires_at, "2027-01-03 10:00");

        let legacy = json!({"codes": ["CODEA", "CODEB", "CODEA"]});
        let (_, legacy_entries) = parse_catalog_value(&legacy);
        assert_eq!(legacy_entries.len(), 2);
        assert_eq!(legacy_entries[1].code, "CODEB");
    }

    #[test]
    fn evaluates_utc8_expiry_accurately() {
        // 2027-01-03 10:00 UTC+8 == 2027-01-03 02:00 UTC
        let before = DateTime::parse_from_rfc3339("2027-01-03T01:59:59Z")
            .unwrap()
            .with_timezone(&Utc);
        let after = DateTime::parse_from_rfc3339("2027-01-03T02:00:01Z")
            .unwrap()
            .with_timezone(&Utc);
        assert!(!is_code_expired_at("", after));
        assert!(!is_code_expired_at("2027-01-03 10:00", before));
        assert!(is_code_expired_at("2027-01-03 10:00", after));
    }

    #[test]
    fn groups_codes_stably_and_counts_expiry_independently_of_records() {
        let root = make_temp_root("summary");
        std::fs::create_dir_all(root.join("config")).unwrap();
        std::fs::write(
            root.join("config/account_state.json"),
            r#"{"accounts":{"default":{"redeemed_codes":["R1","R2"],"redeemed_records":{"I1":{"status":"invalid"}}}}}"#,
        )
        .unwrap();
        let codes = ["R1", "E1", "A1", "I1", "A2", "R2"]
            .into_iter()
            .map(|code| RedeemCodeEntry {
                code: code.into(),
                reward: String::new(),
                all_rewards: String::new(),
                expires_at: match code {
                    "E1" | "R2" => "2025-01-01 00:00".into(),
                    _ => String::new(),
                },
            })
            .collect();
        let catalog = CatalogSnapshot {
            author: String::new(),
            codes,
            source: "remote".into(),
            fetched_at: None,
            stale: false,
            error: None,
        };
        let now = "2026-12-11T12:00:00Z".parse().unwrap();
        let response = build_state_response(&root, catalog, Some("default".into()), now);
        let codes = response["codes"].as_array().unwrap();
        assert!(codes
            .iter()
            .map(|item| item["code"].as_str().unwrap())
            .eq(["A1", "A2", "R1", "R2", "I1", "E1"]));
        assert_eq!(
            response["summary"],
            json!({
                "available": 2, "redeemed": 2, "invalid": 1, "expired": 1,
                "activeTotal": 4, "total": 6,
            })
        );
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn manual_redemption_preserves_other_progress_for_the_legacy_uid() {
        let root = make_temp_root("legacy-progress");
        let path = root.join("config/account_state.json");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let progress = json!({"2026-12-07": {"mail": {"status": "done"}}});
        let state = json!({
            "current_uid": "100000001",
            "accounts": {
                "100000001": {
                    "redeemed_codes": ["OLD"],
                    "redeemed_records": {"OLD": {"status": "redeemed"}},
                    "daily_progress": progress,
                }
            }
        });
        std::fs::write(&path, state.to_string()).unwrap();
        let key = Some("CN:100000001".to_string());
        update_code_status_file(&root, key.clone(), "OLD", false).unwrap();
        update_code_status_file(&root, key, "NEW", true).unwrap();

        let saved = read_json(&path).unwrap().unwrap();
        let active = saved["current_uid"].as_str().unwrap();
        assert_eq!(saved["accounts"][active]["daily_progress"], progress);
        let accounts = &saved["accounts"];
        assert!(accounts[active].get("redeemed_codes").is_none());
        assert!(accounts[active].get("redeemed_records").is_none());
        assert_eq!(accounts["CN:100000001"]["redeemed_codes"], json!(["NEW"]));
        assert!(accounts["CN:100000001"]["redeemed_records"].get("OLD").is_none());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn the_account_in_use_comes_first_and_every_account_file_is_listed() {
        let root = make_temp_root("accounts");
        let write = |name: &str, text: &str| {
            let path = root.join("config").join(name);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, text).unwrap();
        };
        for name in ["100000003.json", "100000002.json", "x.json", "9.bak"] {
            write(&format!("accounts/CN/{name}"), "{}");
        }
        write("account_state.json", r#"{"current_uid":"100000004"}"#);
        let listed = |index: &str| {
            write("accounts/index.json", index);
            let found = discover_accounts(&root);
            (found.active_key.unwrap(), found.ordered_keys)
        };
        // The agent's own state is asked only when the index names nobody.
        let (active, keys) = listed(r#"{"active_game_account":"100000003"}"#);
        assert_eq!(active, "CN:100000003");
        assert_eq!(keys, ["CN:100000003", "CN:100000002"]);
        for index in [r#"{"active_game_account":"default"}"#, "{"] {
            let (active, keys) = listed(index);
            assert_eq!(active, "CN:100000004");
            assert_eq!(keys, ["CN:100000004", "CN:100000002", "CN:100000003"]);
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn discovers_multi_account_union_and_updates_status() {
        let root = make_temp_root("multi");
        std::fs::create_dir_all(root.join("config/fishing_stats/CN")).unwrap();
        std::fs::create_dir_all(root.join("config")).unwrap();

        std::fs::write(
            root.join("config/fishing_stats/CN/100000001.json"),
            r#"{"schema_version":1,"updated_at":"2026-12-11T10:00:00+08:00","days":{}}"#,
        )
        .unwrap();
        std::fs::write(
            root.join("config/account_state.json"),
            r#"{"current_uid":"CN:200000002","accounts":{"200000002":{"redeemed_codes":["XBGD1204"]},"default":{"redeemed_codes":["LEGACY1"]}}}"#,
        )
        .unwrap();

        let catalog = CatalogSnapshot {
            author: "MortalCat".into(),
            codes: vec![
                RedeemCodeEntry {
                    code: "XBGD1204".into(),
                    reward: "奇物海哨*10".into(),
                    all_rewards: String::new(),
                    expires_at: "2027-01-03 10:00".into(),
                },
                RedeemCodeEntry {
                    code: "XBGD666".into(),
                    reward: "碎钱*50".into(),
                    all_rewards: String::new(),
                    expires_at: String::new(),
                },
            ],
            source: "remote".into(),
            fetched_at: Some("2026-12-11T12:00:00+08:00".into()),
            stale: false,
            error: None,
        };

        let now = DateTime::parse_from_rfc3339("2026-12-11T12:00:00Z")
            .unwrap()
            .with_timezone(&Utc);
        let resp = build_state_response(&root, catalog.clone(), None, now);
        assert_eq!(resp["selected_key"], "CN:200000002");
        let account_keys: Vec<&str> = resp["accounts"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|v| v["key"].as_str())
            .collect();
        assert_eq!(
            account_keys,
            vec!["CN:200000002", "CN:100000001", "default"]
        );
        assert_eq!(resp["codes"][0]["code"], "XBGD666");
        assert_eq!(resp["codes"][1]["code"], "XBGD1204");
        assert_eq!(resp["codes"][1]["status"], "redeemed");

        // Toggle XBGD666 on CN:100000001
        let updated_key =
            update_code_status_file(&root, Some("CN:100000001".into()), "XBGD666", true).unwrap();
        assert_eq!(updated_key, "CN:100000001");
        let resp2 = build_state_response(&root, catalog.clone(), Some("CN:100000001".into()), now);
        assert_eq!(resp2["codes"][0]["status"], "available");
        assert_eq!(resp2["codes"][1]["status"], "redeemed");

        // Unmark XBGD666
        update_code_status_file(&root, Some("CN:100000001".into()), "XBGD666", false).unwrap();
        let resp3 = build_state_response(&root, catalog, Some("CN:100000001".into()), now);
        assert_eq!(resp3["codes"][1]["status"], "available");

        let _ = std::fs::remove_dir_all(&root);
    }
}

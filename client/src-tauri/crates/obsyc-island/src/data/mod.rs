//! Read-only projection. No account identifiers or ledger documents in the output.
use obsyc_game_time::{game_day, server_hours};
use chrono::{DateTime, Duration, Timelike, Utc};
use serde_json::{json, Value};
mod analysis;
pub mod live;
mod prices;

// Keep existing filter indices stable when adding new fishing modes.
pub const FISHING_FILTERS: [(&str, &str); 7] = [
    ("", "全部"),
    ("coastal", "海岸"),
    ("bazaar_bridge", "街市"),
    ("inland_lake", "鱼塘"),
    ("spot", "定点"),
    ("assist", "常驻"),
    ("six_ponds", "六池"),
];

#[derive(Default, serde::Serialize, Debug, Clone, Copy, PartialEq, Eq)]
pub struct Selection {
    pub tab: u8,
    pub mode: u8,
    pub b: u64,
    pub scope: u32,
    pub goal: u8,
    pub view: u32,
    pub today: bool,
}

fn latest_catch<'a>(doc: &'a Value, daily: &'a Value, today: bool) -> &'a Value {
    let recorded = |v: &Value| !s(v, "name").is_empty() || !s(v, "time").is_empty();
    if recorded(&doc["last_catch"]) || !today {
        return &doc["last_catch"];
    }
    daily["sessions"]
        .as_array()
        .into_iter()
        .flatten()
        .rev()
        .map(|row| &row["last_catch"])
        .find(|lc| recorded(lc))
        .unwrap_or(&doc["last_catch"])
}
fn n(v: &Value, k: &str) -> f64 {
    v[k].as_f64().unwrap_or_default().max(0.)
}
fn s<'a>(v: &'a Value, k: &str) -> &'a str {
    v[k].as_str().unwrap_or_default()
}
fn tr<'a>(w: &'a Value, k: &str) -> &'a str {
    s(w, k)
}
fn rate(c: f64, d: f64) -> f64 {
    if d >= 30. {
        (36000. * c / d).round() / 10.
    } else {
        0.
    }
}
fn stamp(row: &Value, day: &str, offset: i64) -> (i64, String) {
    if let Ok(t) = DateTime::parse_from_rfc3339(s(row, "started_at")) {
        (
            t.timestamp_millis(),
            (t.with_timezone(&Utc) + Duration::hours(offset))
                .format("%m-%d %H:%M")
                .to_string(),
        )
    } else {
        (0, format!("{} --:--", day.get(5..).unwrap_or(day)))
    }
}
fn version(row: &Value) -> String {
    let raw = s(row, "app_version").trim().trim_start_matches(['v', 'V']);
    if raw.is_empty() {
        String::new()
    } else {
        format!("v{raw}")
    }
}
pub fn owned_task<'a>(doc: &'a Value, run: &str, task: Option<u64>) -> Option<&'a Value> {
    let rows = doc["sessions"].as_array()?;
    rows.iter()
        .rev()
        .find(|r| {
            s(&r["meta"], "obsyc_run_id") == run
                && task.is_none_or(|id| r["meta"]["obsyc_task_id"] == id)
        })
        .or_else(|| {
            let mut live = rows.iter().filter(|r| r["status"] == "running");
            let a = live.next()?;
            let owner = s(&a["meta"], "obsyc_run_id");
            (live.next().is_none() && a["meta"]["obsyc_task_id"].is_null()
                && (owner == run || (owner.is_empty() && n(a, "revision") == 0.)))
            .then_some(a)
        })
}
fn pick<'a>(days: &'a Value, day: &str, run: Option<&str>, task: Option<u64>) -> Option<(&'a str, &'a Value)> {
    let docs = days.as_object()?;
    if let Some(run) = run {
        let (k, doc) = docs.get_key_value(day)?;
        return Some((k, owned_task(doc, run, task)?));
    }
    docs.iter()
        .flat_map(|(k, d)| {
            d["sessions"]
                .as_array()
                .into_iter()
                .flatten()
                .map(move |r| (k.as_str(), r))
        })
        .filter(|(_, r)| n(r, "casts") > 0. || n(r, "catches") > 0.)
        .max_by_key(|(k, r)| (r["status"] == "running", *k == day, s(r, "started_at")))
}
fn hourly(doc: &Value, today: bool, offset: i64) -> Vec<[f64; 5]> {
    hourly_with(doc, today, false, offset)
}

fn hourly_with(doc: &Value, today: bool, beachcombing: bool, offset: i64) -> Vec<[f64; 5]> {
    let mut bins = [[0.; 3]; 24];
    let buckets = |v: &Value| {
        v["hourly"]
            .as_object()
            .into_iter()
            .flatten()
            .filter_map(|(k, b)| {
                let h = k.parse::<usize>().ok()?;
                (h < 24).then_some((h, n(b, "catches"), n(b, "active_secs")))
            })
            .collect::<Vec<_>>()
    };
    let daily = buckets(doc);
    for &(h, c, d) in &daily {
        bins[h] = [c, d, 0.]
    }
    let rows: Vec<_> = if today {
        doc["sessions"].as_array().into_iter().flatten().collect()
    } else {
        vec![doc]
    };
    for row in rows {
        let mut hours = buckets(row);
        // Daily buckets aggregate only sessions written with hourly support.
        let add_hours = daily.is_empty() || hours.is_empty();
        if hours.is_empty() {
            let mut left = n(row, "duration_secs").min(86400.);
            let mut hits = n(row, "catches");
            let Ok(start) = DateTime::parse_from_rfc3339(s(row, "started_at")) else {
                continue;
            };
            let mut at = start.timestamp() + offset * 3600;
            if left == 0. && hits > 0. {
                hours.push((at.rem_euclid(86400) as usize / 3600, hits, 0.));
            }
            while left > 0. {
                let d = left.min((3600 - at.rem_euclid(3600)) as f64);
                let c = (hits * d / left).round().min(hits);
                hours.push((at.rem_euclid(86400) as usize / 3600, c, d));
                left -= d;
                hits -= c;
                at += d as i64;
            }
        }
        let weight = |c: f64, d: f64| if d > 0. { d } else { c };
        let sum = hours.iter().map(|&(_, c, d)| weight(c, d)).sum::<f64>();
        let fails = if beachcombing {
            n(&row["meta"], "unconfirmed")
        } else {
            n(row, "escaped") + n(row, "timeouts")
        };
        let mut remaining = fails;
        for (i, &(h, c, d)) in hours.iter().enumerate() {
            if add_hours {
                bins[h][0] += c;
                bins[h][1] += d
            }
            let part = if i + 1 == hours.len() {
                remaining
            } else {
                (fails * weight(c, d) / sum.max(1.)).round().min(remaining)
            };
            bins[h][2] += part;
            remaining -= part;
        }
    }
    let (mut hits, mut seconds) = (0., 0.);
    (6..30)
        .filter_map(|i| {
            let h = i % 24;
            let [c, d, f] = bins[h];
            if c + d == 0. {
                return None;
            }
            hits += c;
            seconds += d;
            Some([h as f64, rate(c, d), rate(hits, seconds), c, f])
        })
        .collect()
}
fn delta(days: &Value, row: &Value) -> String {
    let speed = rate(n(row, "catches"), n(row, "duration_secs"));
    if speed <= 0. {
        return String::new();
    }
    let mut sum = [[0.; 2]; 2];
    for other in days
        .as_object()
        .into_iter()
        .flatten()
        .flat_map(|(_, v)| v["sessions"].as_array().into_iter().flatten())
    {
        let (d, c) = (n(other, "duration_secs"), n(other, "catches"));
        if std::ptr::eq(other, row) || d < 30. || c <= 0. {
            continue;
        }
        let idx = usize::from(row["mode"] != other["mode"]);
        sum[idx][0] += c;
        sum[idx][1] += d;
    }
    let [hits, d] = if sum[0][0] > 0. { sum[0] } else { sum[1] };
    if hits == 0. {
        return String::new();
    }
    let diff = ((speed * d / (hits * 3600.) - 1.) * 1000.).round() / 10.;
    format!("较均{}{diff:.1}%", if diff > 0. { "+" } else { "" })
}
pub fn project(
    response: &Value,
    c: &Value,
    sel: Selection,
    run: Option<&str>,
    active: bool,
    now: DateTime<Utc>,
) -> Value {
    let w = &c["words"];
    let l = |k: &str| s(w, k);
    let today = sel.today;
    let server = c["gameServer"].as_str();
    let offset = server_hours(server);
    let day = game_day(now, server);
    let days = &response["stats"]["days"];
    let selected = pick(days, &day, run, c["ownerTask"].as_u64());
    let days = if run.is_some() && selected.is_none() {
        &Value::Null
    } else {
        days
    };
    let (dk, row) = selected.unwrap_or((&day, &Value::Null));
    let daily = &days[if today { &day } else { dk }];
    let doc = if today { daily } else { row };
    let summary = if today { &daily["summary"] } else { doc };
    let hits = n(summary, "catches") as u64;
    let casts = n(summary, "casts") as u64;
    let sp = prices::estimate_fish_panel(doc, daily, c);
    let income = sp.income;
    let mut rows = sp.rows;
    if rows.is_empty() {
        rows.push(l(if today { "emptyToday" } else { "emptySession" }).into())
    }
    let hourly = hourly(doc, today, offset);
    let hour = (now + Duration::hours(offset)).hour();
    let at = |h: u32| hourly.iter().find(|v| v[0] == h as f64).map(|v| v[1]);
    let seconds = n(row, "duration_secs").round() as u64;
    let primary = if today {
        let running = daily["sessions"]
            .as_array()
            .and_then(|rows| rows.iter().rev().find(|r| r["status"] == "running"));
        let modes = &summary["by_mode"];
        if let Some(session) = running {
            modes.get(s(session, "mode")).unwrap_or(session)
        } else {
            modes
                .as_object()
                .and_then(|m| m.values().max_by_key(|v| n(v, "catches") as u64))
                .unwrap_or(summary)
        }
    } else {
        row
    };
    let base = rate(n(primary, "catches"), n(primary, "duration_secs"));
    let actual = if today {
        at((hour + 23) % 24).unwrap_or(base)
    } else {
        base
    };
    let estimated = if today {
        at(hour).unwrap_or(base)
    } else {
        at(hour)
            .filter(|_| dk == day)
            .or_else(|| hourly.last().map(|x| x[1]))
            .unwrap_or(base)
    };
    let speed = |a: f64| {
        format!(
            "{}{}",
            if a > 0. {
                format!("{a:.1}")
            } else {
                "—".into()
            },
            l("perHour")
        )
    };
    let mode = l(match s(row, "mode") {
        "coastal" => "modeShortCoastal",
        "bazaar_bridge" => "modeShortBridge",
        "inland_lake" => "modeShortLake",
        "six_ponds" => "modeShortSixPonds",
        "assist" => "modeShortAssist",
        _ => "modeShortSpot",
    });
    let title = if today {
        format!(
            "今日累计 · {}场",
            summary["sessions"]
                .as_u64()
                .unwrap_or_else(|| daily["sessions"].as_array().map_or(0, |v| v.len() as u64))
        )
    } else if row.is_null() {
        "本次自动化待开始".into()
    } else {
        let stamp = stamp(row, dk, offset).1;
        let time = if dk == day {
            stamp.split_whitespace().last().unwrap_or("--:--")
        } else {
            &stamp
        };
        let duration = if seconds >= 3600 {
            format!("{}:{:02}", seconds / 3600, seconds % 3600 / 60)
        } else if seconds >= 60 {
            l("durationMinutes").replace("{{count}}", &(seconds / 60).to_string())
        } else {
            l("durationSeconds").replace("{{count}}", &seconds.to_string())
        };
        format!("{mode} · {time} · {duration}")
    };
    let trend = &hourly[hourly.len().saturating_sub(10)..];
    let last = latest_catch(doc, daily, today);
    let raw = s(last, "name");
    let item = prices::lookup(c, raw);
    let name = item["name"].as_str().unwrap_or(raw);
    let rare = last["radiant"] == true
        || matches!(
            last["rarity"].as_str().or(item["rarity"].as_str()),
            Some("purple" | "gold")
        );
    let detail = if active {
        format!(
            "{}  {}",
            l("liveWaitingFrame").replace("{{mode}}", mode),
            if casts == 0 {
                l("liveConnecting").into()
            } else {
                l("castOrdinal").replace("{{n}}", &casts.to_string())
            }
        )
    } else {
        let hint = if s(last, "name").is_empty() {
            l("liveIdleHint").to_string()
        } else {
            l("liveLastCatch").replace("{{name}}", name).replace(
                "{{time}}",
                &DateTime::parse_from_rfc3339(s(last, "time"))
                    .map(|v| {
                        (v.to_utc() + Duration::hours(offset))
                            .format("%H:%M")
                            .to_string()
                    })
                    .unwrap_or_else(|_| "--:--".into()),
            )
        };
        format!(
            "{}  {}",
            hint,
            l("liveCatchCount").replace("{{count}}", &hits.to_string())
        )
    };
    let last_time = DateTime::parse_from_rfc3339(s(last, "time"))
        .map(|v| (v.to_utc() + Duration::hours(offset)).format("%H:%M").to_string())
        .unwrap_or_default();
    let last_rarity = last["rarity"]
        .as_str()
        .or(item["rarity"].as_str())
        .unwrap_or("normal");
    let total_sep: u64 = sp.counts.iter().sum();
    let species_total = total_sep.max(hits);
    let escaped = n(summary, "escaped") as u64;
    let timeouts = n(summary, "timeouts") as u64;
    let catch_rate = if casts > 0 {
        format!("{:.1}%", ((hits as f64 / casts as f64) * 100.).min(100.))
    } else {
        "—".into()
    };
    let word_or = |k: &str, fb: &'static str| {
        let v = l(k);
        if v.is_empty() { fb } else { v }
    };
    let meta = word_or("speciesMeta", "{{kinds}} 种 · {{total}} 条")
        .replace("{{kinds}}", &sp.kinds.to_string())
        .replace("{{total}}", &species_total.to_string());
    let summary_text = word_or("missSummary", "上鱼率 {{rate}} · 跑鱼 {{escaped}} · 超时 {{timeouts}}")
        .replace("{{rate}}", &catch_rate)
        .replace("{{escaped}}", &escaped.to_string())
        .replace("{{timeouts}}", &timeouts.to_string());
    let species_panel = json!({
        "title": word_or(if today { "speciesToday" } else { "speciesSession" }, if today { "今日渔获鱼种" } else { "本次渔获鱼种" }),
        "meta": meta,
        "empty": word_or(if today { "emptyToday" } else { "emptySession" }, "暂无上鱼记录"),
        "empty_filter": word_or("emptyFilter", "这个筛选下没有渔获"),
        "radiant_badge": word_or("radiant", "焕彩"),
        "latest_badge": word_or("latest", "最新"),
        "latest_time": last_time,
        "latest_name": name,
        "latest_icon_key": prices::canonical_key(c, raw),
        "latest_rarity": last_rarity,
        "latest_radiant": last["radiant"] == true,
        "summary": summary_text,
        "filters": [
            word_or("filterAll", "全部").to_owned(),
            word_or("filterRadiant", "焕彩 {{count}}").replace("{{count}}", &sp.counts[0].to_string()),
            word_or("filterGold", "金 {{count}}").replace("{{count}}", &sp.counts[1].to_string()),
            word_or("filterPurple", "紫 {{count}}").replace("{{count}}", &sp.counts[2].to_string()),
        ],
        "counts": sp.counts,
        "total_catches": species_total,
        "radiant_total": sp.counts[0].max(n(summary, "radiant_catches") as u64),
        "gold_total": sp.gold_total.max(n(summary, "gold_rarity_catches") as u64),
        "purple_total": sp.purple_total.max(n(summary, "purple_catches") as u64),
        "filter": 0,
        "items": sp.entries,
    });
    json!({"scene":"fish","width":484,"height":115,"opacity":0.94,"theme":c["theme"],"today":today,"locked":false,"show_dot":false,"danger":false,
 "session":title,"version":version(row),"delta":delta(days,row),"more":c["more"],"status":l(if active{"liveFishing"}else{"liveIdle"}),"detail":detail,
 "accent":if active{0x38bdf8}else{0x94a3b8},"progress":if active{0.35}else{0.},
 "labels":[l("caughtLabel"),l("actualEfficiency"),l("estimatedEfficiency"),l("estimatedIncome")],
 "values":[format!("{}{}",prices::number(hits,s(c,"lang")),l("countUnit")),speed(actual),speed(estimated),income],
 "tabs":[{"title":l(if today{"speciesToday"}else{"speciesSession"}),"rows":rows}],
 "speciesPanel": species_panel,
 "catchNotice":{"owner":format!("{}:{}",today,s(row,"started_at")),"count":hits,"label":if rare{name}else{""},"rarity":last["rarity"].as_str().or(item["rarity"].as_str()).unwrap_or("normal"),"radiant":last["radiant"]==true},
 "trendTitle":l("trendTitle"),"trendEmpty":l("trendEmpty"),"perHour":l("perHour"),"countUnit":word_or("countUnit", "条"),"trend":trend,"trendLabels":[l("seriesActual"),l("seriesEst"),l("seriesCatches"),l("seriesFails")],"analysis":analysis::panel(days,c,sel)})
}

fn pick_shore<'a>(days: &'a Value, day: &str, run: Option<&str>, task: Option<u64>) -> Option<(&'a str, &'a Value)> {
    let docs = days.as_object()?;
    if let Some(run) = run {
        let (k, doc) = docs.get_key_value(day)?;
        return Some((k, owned_task(doc, run, task)?));
    }
    docs.iter()
        .flat_map(|(k, d)| {
            d["sessions"]
                .as_array()
                .into_iter()
                .flatten()
                .map(move |r| (k.as_str(), r))
        })
        .filter(|(_, r)| {
            s(r, "mode") == "beachcombing" || n(r, "catches") > 0. || r["status"] == "running"
        })
        .max_by_key(|(k, r)| {
            (
                r["status"] == "running",
                s(r, "mode") == "beachcombing",
                *k == day,
                s(r, "started_at"),
            )
        })
}

pub fn project_beachcombing(
    response: &Value,
    c: &Value,
    sel: Selection,
    run: Option<&str>,
    active: bool,
    now: DateTime<Utc>,
) -> Value {
    let w = &c["words"];
    let l = |k: &str| s(w, k);
    let or_word = |k: &str, fallback: &'static str| {
        let text = l(k);
        if text.is_empty() {
            fallback
        } else {
            text
        }
    };
    let today = sel.today;
    let server = c["gameServer"].as_str();
    let offset = server_hours(server);
    let day = game_day(now, server);
    let days = &response["stats"]["kinds"]["shore"]["days"];
    let selected = pick_shore(days, &day, run, c["ownerTask"].as_u64());
    let days = if run.is_some() && selected.is_none() {
        &Value::Null
    } else {
        days
    };
    let (dk, row) = selected.unwrap_or((&day, &Value::Null));
    let daily = &days[if today { &day } else { dk }];
    let doc = if today { daily } else { row };
    let summary = if today { &daily["summary"] } else { doc };
    let hits = n(summary, "catches") as u64;
    let attempts = n(&row["meta"], "attempts") as u64;
    let max_catches = n(&row["meta"], "max_catches") as u64;
    let sp = prices::estimate_shore_panel(doc, daily, c);
    let income = sp.income;
    let mut rows = sp.rows;
    if rows.is_empty() {
        rows.push(
            or_word(
                if today {
                    "beachEmptyToday"
                } else {
                    "beachEmptySession"
                },
                if today {
                    "今日暂无赶海记录，开始自动赶海后将实时展示"
                } else {
                    "本次暂无赶海记录，开始自动赶海后将实时展示"
                },
            )
            .into(),
        )
    }
    let hourly = hourly_with(doc, today, true, offset);
    let hour = (now + Duration::hours(offset)).hour();
    let at = |h: u32| hourly.iter().find(|v| v[0] == h as f64).map(|v| v[1]);
    let seconds = n(row, "duration_secs").round() as u64;
    let primary = if today {
        let running = daily["sessions"].as_array().and_then(|rows| {
            rows.iter()
                .rev()
                .find(|r| r["status"] == "running" && s(r, "mode") == "beachcombing")
        });
        if let Some(session) = running {
            session
        } else {
            summary
        }
    } else {
        row
    };
    let base = rate(n(primary, "catches"), n(primary, "duration_secs"));
    let actual = if today {
        at((hour + 23) % 24).unwrap_or(base)
    } else {
        base
    };
    let estimated = if today {
        at(hour).unwrap_or(base)
    } else {
        at(hour)
            .filter(|_| dk == day)
            .or_else(|| hourly.last().map(|x| x[1]))
            .unwrap_or(base)
    };
    let per_hour = or_word("perHour", "/时");
    let speed = |a: f64| {
        format!(
            "{}{per_hour}",
            if a > 0. {
                format!("{a:.1}")
            } else {
                "—".into()
            }
        )
    };
    let mode = match s(row, "mode") {
        "assist" => or_word("beachModeAssist", "常驻"),
        _ => or_word("beachModeAuto", "赶海"),
    };
    let title = if today {
        format!(
            "今日累计 · {}场",
            summary["sessions"]
                .as_u64()
                .unwrap_or_else(|| daily["sessions"].as_array().map_or(0, |v| v.len() as u64))
        )
    } else if row.is_null() {
        or_word("beachPendingStart", "本次赶海待开始").into()
    } else {
        let stamp = stamp(row, dk, offset).1;
        let time = if dk == day {
            stamp.split_whitespace().last().unwrap_or("--:--")
        } else {
            &stamp
        };
        let duration = if seconds >= 3600 {
            format!("{}:{:02}", seconds / 3600, seconds % 3600 / 60)
        } else if seconds >= 60 {
            or_word("durationMinutes", "{{count}}分")
                .replace("{{count}}", &(seconds / 60).to_string())
        } else {
            or_word("durationSeconds", "{{count}}秒").replace("{{count}}", &seconds.to_string())
        };
        format!("{mode} · {time} · {duration}")
    };
    let trend = &hourly[hourly.len().saturating_sub(10)..];
    let last = latest_catch(doc, daily, today);
    let raw = s(last, "name");
    let item = prices::lookup_shore(c, raw);
    let name = item["name"]
        .as_str()
        .or(c["names"][raw].as_str())
        .unwrap_or(raw);
    let rare = last["radiant"] == true
        || matches!(
            last["rarity"].as_str().or(item["rarity"].as_str()),
            Some("purple" | "gold")
        );
    let unit = w
        .get("beachCountUnit")
        .and_then(Value::as_str)
        .unwrap_or("只");
    let detail = if active {
        let right = if max_catches > 0 {
            format!("{}/{max_catches}{unit}", n(row, "catches") as u64)
        } else if attempts > 0 {
            or_word("beachClampOrdinal", "第 {{n}} 钳").replace("{{n}}", &attempts.to_string())
        } else {
            or_word("liveConnecting", "连接中").into()
        };
        format!(
            "{}  {right}",
            or_word("beachLiveWaitingFrame", "{{mode}}挂机中 · 等待下一帧实时遥测")
                .replace("{{mode}}", mode)
        )
    } else {
        let hint = if raw.is_empty() {
            or_word(
                "beachLiveIdleHint",
                "开始自动赶海后将实时展示巡逻、追捕、举钳预警与出钳状态",
            )
            .to_string()
        } else {
            or_word("beachLiveLastCatch", "最近赶海 {{time}} · {{name}}")
                .replace("{{name}}", name)
                .replace(
                    "{{time}}",
                    &DateTime::parse_from_rfc3339(s(last, "time"))
                        .map(|v| {
                            (v.to_utc() + Duration::hours(offset))
                                .format("%H:%M")
                                .to_string()
                        })
                        .unwrap_or_else(|_| "--:--".into()),
                )
        };
        format!("{hint}  {hits}{unit}")
    };
    let progress = if !active {
        0.0
    } else if max_catches > 0 {
        (n(row, "catches") / max_catches as f64).clamp(0.08, 1.0)
    } else {
        0.35
    };
    let last_time = DateTime::parse_from_rfc3339(s(last, "time"))
        .map(|v| (v.to_utc() + Duration::hours(offset)).format("%H:%M").to_string())
        .unwrap_or_default();
    let last_rarity = last["rarity"]
        .as_str()
        .or(item["rarity"].as_str())
        .unwrap_or("normal");
    let total_sep: u64 = sp.counts.iter().sum();
    let species_total = total_sep.max(hits);
    let (raw_attempts, rate_hits, sum_unconfirmed) = if today {
        daily["sessions"]
            .as_array()
            .into_iter()
            .flatten()
            .fold((0u64, 0u64, 0u64), |(a, h, u), r| {
                let ma = n(&r["meta"], "attempts") as u64;
                let mu = n(&r["meta"], "unconfirmed") as u64;
                let rh = if ma > 0 { n(r, "catches") as u64 } else { 0 };
                (a + ma, h + rh, u + mu)
            })
    } else {
        (attempts, hits, n(&row["meta"], "unconfirmed") as u64)
    };
    let capture_rate = if raw_attempts > 0 {
        let denom = raw_attempts.max(rate_hits);
        format!(
            "{:.1}%",
            ((rate_hits as f64 / denom as f64) * 100.).min(100.)
        )
    } else {
        "—".into()
    };
    let meta = or_word("beachSpeciesMeta", "{{kinds}} 种 · {{total}} 只")
        .replace("{{kinds}}", &sp.kinds.to_string())
        .replace("{{total}}", &species_total.to_string());
    let summary_text = or_word("beachMissSummary", "捕获率 {{rate}} · 未确认 {{unconfirmed}}")
        .replace("{{rate}}", &capture_rate)
        .replace("{{unconfirmed}}", &sum_unconfirmed.to_string());
    let species_panel = json!({
        "title": or_word(
            if today { "beachSpeciesToday" } else { "beachSpeciesSession" },
            if today { "今日赶海物种" } else { "本次赶海物种" }
        ),
        "meta": meta,
        "empty": or_word(
            if today { "beachEmptyToday" } else { "beachEmptySession" },
            if today { "今日暂无赶海记录，开始自动赶海后将实时展示" } else { "本次暂无赶海记录，开始自动赶海后将实时展示" }
        ),
        "empty_filter": or_word("emptyFilter", "这个筛选下没有收获"),
        "radiant_badge": or_word("radiant", "焕彩"),
        "latest_badge": or_word("latest", "最新"),
        "latest_time": last_time,
        "latest_name": name,
        "latest_icon_key": prices::canonical_key(c, raw),
        "latest_rarity": last_rarity,
        "latest_radiant": last["radiant"] == true,
        "summary": summary_text,
        "filters": [
            or_word("filterAll", "全部").to_owned(),
            or_word("filterRadiant", "焕彩 {{count}}").replace("{{count}}", &sp.counts[0].to_string()),
            or_word("filterGold", "金 {{count}}").replace("{{count}}", &sp.counts[1].to_string()),
            or_word("filterPurple", "紫 {{count}}").replace("{{count}}", &sp.counts[2].to_string()),
        ],
        "counts": sp.counts,
        "total_catches": species_total,
        "radiant_total": sp.counts[0].max(n(summary, "radiant_catches") as u64),
        "gold_total": sp.gold_total.max(n(summary, "gold_rarity_catches") as u64),
        "purple_total": sp.purple_total.max(n(summary, "purple_catches") as u64),
        "filter": 0,
        "items": sp.entries,
    });
    json!({
        "scene": "beachcombing",
        "width": 484,
        "height": 115,
        "opacity": 0.94,
        "theme": c["theme"],
        "today": today,
        "locked": false,
        "show_dot": false,
        "danger": false,
        "session": title,
        "version": version(row),
        "delta": delta(days, row),
        "more": c["more"],
        "status": or_word(if active { "beachLiveRunning" } else { "liveIdle" }, if active { "赶海运行中" } else { "待机中" }),
        "detail": detail,
        "accent": if active { 0x2dd4bf } else { 0x94a3b8 },
        "progress": progress,
        "labels": [
            or_word("beachCaughtLabel", "已赶海数"),
            or_word("actualEfficiency", "实际效率"),
            or_word("estimatedEfficiency", "预估效率"),
            or_word("estimatedIncome", "预计收益")
        ],
        "values": [
            format!("{}{unit}", prices::number(hits, s(c, "lang"))),
            speed(actual),
            speed(estimated),
            income
        ],
        "tabs": [{
            "title": or_word(
                if today { "beachSpeciesToday" } else { "beachSpeciesSession" },
                if today { "今日赶海物种" } else { "本次赶海物种" }
            ),
            "rows": rows
        }],
        "speciesPanel": species_panel,
        "catchNotice": {
            "owner": format!("beach:{}:{}", today, s(row, "started_at")),
            "count": hits,
            "label": if rare { name } else { "" },
            "rarity": last_rarity,
            "radiant": last["radiant"] == true
        },
        "trendTitle": or_word("trendTitle", "每小时走势"),
        "trendEmpty": or_word("beachTrendEmpty", "开始自动赶海后，会画出每小时效率与收获曲线。"),
        "perHour": per_hour,
        "countUnit": unit,
        "trend": trend,
        "trendLabels": [
            or_word("seriesActual", "实际效率"),
            or_word("seriesEst", "预估效率"),
            or_word("beachSeriesCatches", "收获数"),
            or_word("beachSeriesUnconfirmed", "未确认")
        ],
        "analysis": analysis::panel_beachcombing(days, c, sel)
    })
}

impl Selection {
    pub fn change(&mut self, index: usize) {
        self.change_for(index, FISHING_FILTERS.len() as u8);
    }

    pub fn change_for(&mut self, index: usize, mode_count: u8) {
        let count = mode_count.max(1);
        match (self.tab, index) {
            (_, 0..=3) => self.tab = index as u8,
            (3, 4) => {
                self.scope = self.scope.wrapping_add(1);
                self.view = 0;
            }
            (3, 5) => self.goal ^= 1,
            (3, 6) => self.view = self.view.wrapping_add(1),
            (1 | 2, 4) => {
                self.mode = (self.mode.min(count - 1) + 1) % count;
                self.b = 0;
            }

            _ => {}
        }
    }
}

#[cfg(test)]
mod tests;

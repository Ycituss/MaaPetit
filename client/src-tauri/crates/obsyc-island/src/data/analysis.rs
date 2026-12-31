use super::{n, prices, rate, s, stamp, Selection, FISHING_FILTERS};
use serde_json::{json, Value};
use std::collections::HashSet;

struct Sample<'a> {
    row: &'a Value,
    mode: &'a str,
    at: i64,
    key: u64,
    title: String,
    version: String,
    catches: f64,
    casts: f64,
    seconds: f64,
    fail: f64,
    speed: f64,
    revenue: f64,
    gold: f64,
    purple: f64,
}
impl Sample<'_> {
    fn pair(&self) -> Value {
        json!({
            "catches": self.catches,
            "casts": self.casts,
            "failures": self.fail,
            "durationSecs": self.seconds,
            "estimatedRevenue": self.revenue,
            "cph": self.speed,
            "goldCatches": self.gold,
            "purpleCatches": self.purple
        })
    }
}
fn version_key(v: &str) -> ([u32; 3], bool, &str, u32) {
    let (base, pre) = v.split_once('-').unwrap_or((v, ""));
    let mut parts = base.trim_start_matches('v').split('.');
    let (suffix, num) = pre.rsplit_once('.').unwrap_or((pre, "0"));
    (
        std::array::from_fn(|_| parts.next().and_then(|s| s.parse().ok()).unwrap_or(0)),
        pre.is_empty(),
        suffix,
        num.parse().unwrap_or(0),
    )
}
fn versions(items: &[Sample]) -> Vec<Value> {
    let mut groups = std::collections::BTreeMap::new();
    for i in items {
        let a = groups.entry(&i.version).or_insert([0.; 12]);
        a[0] += 1.;
        a[1] += i.catches;
        a[2] += i.casts;
        // Untracked resident catches count towards totals, not attempt-based rates.
        if i.casts > 0. {
            a[3] += i.fail;
            a[11] += i.catches;
        }
        a[4] += i.seconds;
        if i.seconds >= 30. && i.catches > 0. {
            a[5] += i.catches;
            a[6] += i.seconds
        }
        if i.seconds >= 30. && i.revenue > 0. {
            a[7] += i.revenue;
            a[8] += i.seconds
        }
        a[9] += i.gold;
        a[10] += i.purple;
    }
    let mut groups: Vec<_> = groups.into_iter().collect();
    groups.sort_by(|a, b| version_key(b.0).cmp(&version_key(a.0)));
    groups.into_iter().map(|(v, a)| json!({
        "title": if v.is_empty() { "历史未标记版本" } else { v },
        "count": a[0] as u64, "catches": a[1] as u64, "casts": a[2] as u64,
        "failures": a[3] as u64, "seconds": a[4], "validCatches": a[5],
        "validSeconds": a[6], "revenue": a[7], "revenueSeconds": a[8],
        "goldCatches": a[9], "purpleCatches": a[10], "rateCatches": a[11]
    })).collect()
}
pub(super) fn panel(days: &Value, c: &Value, sel: Selection) -> Value {
    let tab = sel.tab;
    if tab == 0 {
        return Value::Null;
    }
    let mode = if tab == 3 {
        0
    } else {
        usize::from(sel.mode).min(FISHING_FILTERS.len() - 1)
    };
    let (filter, label) = FISHING_FILTERS[mode];
    let filters = [label];
    let mut items = vec![];
    for (day, doc) in days.as_object().into_iter().flatten() {
        for row in doc["sessions"].as_array().into_iter().flatten() {
            let m = match s(row, "mode") {
                m if FISHING_FILTERS[1..].iter().any(|(key, _)| *key == m) => m,
                _ => "spot",
            };
            let catches = n(row, "catches");
            let casts = n(row, "casts");
            if (mode != 0 && filter != m) || casts + catches == 0. {
                continue;
            }
            let seconds = n(row, "duration_secs");
            let (at, title) = stamp(row, day, super::server_hours(c["gameServer"].as_str()));
            let (gold, purple) = if tab == 3 {
                (0., 0.)
            } else {
                prices::rarity_counts(row, doc, c, false)
            };
            items.push(Sample {
                row,
                mode: m,
                at,
                title,
                version: super::version(row),
                catches,
                casts,
                seconds,
                fail: n(row, "escaped") + n(row, "timeouts"),
                speed: rate(catches, seconds),
                revenue: if tab == 3 {
                    0.
                } else {
                    prices::history(row, c)
                },
                gold,
                purple,
                key: 0,
            });
        }
    }
    items.sort_by_key(|i| std::cmp::Reverse(i.at));
    if tab == 3 {
        return strategy(&items, sel);
    }
    let count = items.len();
    if count == 0 {
        return json!({"tab":tab,"filters":filters,"rows":["暂无可对比场次"]});
    }
    if tab == 2 {
        return json!({"tab":tab,"filters":filters,"mode":mode,"versions":versions(&items),"rows":[]});
    }
    let mut used = HashSet::new();
    let mut selected = 1;
    let mut best = 1;
    for (i, item) in items.iter_mut().enumerate().skip(1).rev() {
        let mut key = if item.at > 0 {
            item.at as u64
        } else {
            (count - i) as u64
        };
        while !used.insert(key) {
            key += 1
        }
        item.key = key;
        if key == sel.b {
            selected = i
        }
    }
    for i in 2..count {
        if items[i].speed > items[best].speed {
            best = i
        }
    }
    let mut hits = 0.;
    let mut secs = 0.;
    for item in &items {
        if item.seconds >= 30. && item.catches > 0. {
            hits += item.catches;
            secs += item.seconds
        }
    }
    let recent:Vec<_>=items.iter().take(8).enumerate().rev().map(|(i,a)|json!({"key":a.key,"time":a.title.split_whitespace().last(),"cph":a.speed,"selected":i==selected})).collect();
    let mut result = json!({"tab":tab,"filters":filters,"history":{"count":count,"mode":mode,"average":rate(hits,secs),"best":if best!=selected{items[best].key}else{0},"recent":recent,"names":[]},"rows":[]});
    if let Some(b) = items.get(selected) {
        let a = &items[0];
        result["history"]["names"] = json!([[a.title, a.version], [b.title, b.version]]);
        result["pair"] = json!([a.pair(), b.pair()]);
    } else {
        result["rows"] = json!(["需至少两场记录才能对比"])
    }
    result
}

#[derive(Default)]
struct Group {
    name: String,
    count: u64,
    casts: u64,
    catches: f64,
    secs: f64,
}
impl Group {
    fn add(&mut self, i: &Sample) {
        self.count += 1;
        self.casts += i.casts as u64;
        self.catches += i.catches;
        self.secs += i.seconds
    }
    fn score(&self, goal: bool) -> f64 {
        if goal {
            (self.catches * 1000. / self.casts.max(1) as f64)
                .round()
                .min(1000.)
                / 10.
        } else {
            rate(self.catches, self.secs)
        }
    }
}
fn strategy(items: &[Sample], sel: Selection) -> Value {
    let mut scopes = Vec::new();
    let mut scope_ids = Vec::new();
    let mut samples = vec![];
    for i in items {
        // Keep the original coastal (1–3) and pond (4–6) IDs stable.
        let (scene, offset) = match i.mode {
            "coastal" => ("海岸", 0),
            "inland_lake" => ("鱼塘", 3),
            "six_ponds" => ("双排六池", 6),
            _ => continue,
        };
        if s(i.row, "status") == "running" || i.seconds < 30. || i.casts < 1. {
            continue;
        }
        let m = &i.row["meta"];
        // Zero follows the latest scope. A click binds to the place and target,
        // independent of the order in which sessions finish.
        let (quality, target) = match s(m, "target_quality") {
            "all" => (1, "全部鱼影"),
            "gold_priority" => (2, "金边优先"),
            "gold_only" => (3, "仅金边"),
            _ => continue,
        };
        let route = if i.mode != "coastal" {
            match s(m, "patrol_strategy") {
                "white_line" => "白线寻路",
                "white_line_legacy" => "白线寻路（旧版）",
                "water_edge" => "水岸寻路（白线保底）",
                "inner_bank" => "分段环塘内岸",
                "six_ponds" => "双排六池塘",
                _ => "",
            }
        } else {
            ""
        };
        let cast = match s(m, "cast_strategy") {
            "predictive_flick" => "预判快瞄",
            "flick_cast" => "直推快瞄",
            "adaptive_flick" => "甩狙 2.0",
            "center_recheck" => "落点复核微调",
            "independent_reticle" => "独立标定瞄准",
            _ => "",
        };
        if route.is_empty() && cast.is_empty() {
            continue;
        }
        let id = offset + quality;
        let index = scope_ids.iter().position(|&v| v == id).unwrap_or_else(|| {
            scope_ids.push(id);
            scopes.push(format!("{scene} · {target}"));
            scopes.len() - 1
        });
        samples.push((index, i, route, cast));
    }
    if scopes.is_empty() {
        return json!({"tab":3,"filters":[],"rows":["还没有可分析的策略记录","在鱼塘、六池或海岸完成至少 30 秒的抛竿钓鱼后查看。"]});
    }
    let scope = scope_ids.iter().position(|&id| id == sel.scope).unwrap_or(0);
    let pond = samples.iter().any(|(index, item, _, _)| {
        *index == scope && matches!(item.mode, "inland_lake" | "six_ponds")
    });
    let goal = sel.goal != 0;
    let mut groups: [Vec<Group>; 5] = Default::default();
    let mut overall = Group::default();
    for (_, i, route, cast) in samples.into_iter().filter(|x| x.0 == scope) {
        overall.add(i);
        let pair = [route, cast]
            .into_iter()
            .filter(|x| !x.is_empty())
            .collect::<Vec<_>>()
            .join(" × ");
        let joint = if pond && (route.is_empty() || cast.is_empty()) {
            String::new()
        } else {
            pair.clone()
        };
        for (idx, name) in [
            format!("{} · {pair}", i.title),
            i.version.clone(),
            route.into(),
            cast.into(),
            joint,
        ]
        .into_iter()
        .enumerate()
        {
            if name.is_empty() {
                continue;
            }
            let g = &mut groups[idx];
            if idx != 0 {
                if let Some(a) = g.iter_mut().find(|a| a.name == name) {
                    a.add(i);
                    continue;
                }
            }
            let mut a = Group {
                name,
                ..Default::default()
            };
            a.add(i);
            g.push(a);
        }
    }
    for group in &mut groups {
        group.sort_by(|a, b| b.score(goal).total_cmp(&a.score(goal)))
    }
    let views = if pond {
        vec!["总览", "寻路", "抛竿", "搭配"]
    } else {
        vec!["总览", "抛竿"]
    };
    let view = sel.view as usize % views.len();
    let value = |a: &Group| format!("{:.1}{}", a.score(goal), if goal { "%" } else { " 条/时" });
    let rows: Vec<_> = if view == 0 {
        groups
            .iter()
            .enumerate()
            .filter_map(|(idx, g)| {
                if !pond && idx == 4 {
                    return None;
                }
                let a = g.first()?;
                Some(json!([
                    (["单场", "版本", "寻路", "抛竿", "搭配"][idx]),
                    a.name,
                    format!("{}场", a.count),
                    value(a)
                ]))
            })
            .collect()
    } else {
        groups[if pond { view + 1 } else { 3 }]
            .iter()
            .map(|a| {
                json!([
                    if a.count >= 2 && a.casts >= 20 && a.secs >= 600. {
                        "达标"
                    } else {
                        "样本少"
                    },
                    a.name,
                    format!("{}场 · {}竿", a.count, a.casts),
                    value(a)
                ])
            })
            .collect()
    };
    let candidates:Vec<_>=groups[4].iter().map(|a|json!({"name":a.name,"count":a.count,"attempts":a.casts,"seconds":a.secs,"score":a.score(goal)})).collect();
    json!({"tab":3,"rows":[],"filters":[scopes[scope]],"strategy":{
        "scopes":scopes,"scope_ids":scope_ids,"scope":scope,"views":views,"view":view,"rows":rows,
        "minimum":{"sessions":2,"casts":20,"seconds":600},"pond":pond,"rate":goal,
        "count":overall.count,"average":overall.score(goal),"candidates":candidates
    }})
}

pub(super) fn panel_beachcombing(days: &Value, c: &Value, sel: Selection) -> Value {
    let tab = sel.tab;
    if tab == 0 {
        return Value::Null;
    }
    let modes = ["全部", "自动", "常驻"];
    let mode = if tab == 3 {
        0
    } else {
        usize::from(sel.mode.min(2))
    };
    let filter = ["", "beachcombing", "assist"][mode];
    let filters = [modes[mode]];
    let mut items = vec![];
    for (day, doc) in days.as_object().into_iter().flatten() {
        for row in doc["sessions"].as_array().into_iter().flatten() {
            let m = match s(row, "mode") {
                "beachcombing" => "beachcombing",
                _ => "assist",
            };
            let catches = n(row, "catches");
            let attempts = n(&row["meta"], "attempts");
            let seconds = n(row, "duration_secs");
            if (mode != 0 && filter != m) || (catches == 0. && attempts == 0. && seconds < 30.) {
                continue;
            }
            let (at, title) = stamp(row, day, super::server_hours(c["gameServer"].as_str()));
            let (gold, purple) = if tab == 3 {
                (0., 0.)
            } else {
                prices::rarity_counts(row, doc, c, true)
            };
            items.push(Sample {
                row,
                mode: m,
                at,
                title,
                version: super::version(row),
                catches,
                casts: attempts,
                seconds,
                fail: n(&row["meta"], "unconfirmed"),
                speed: rate(catches, seconds),
                revenue: if tab == 3 {
                    0.
                } else {
                    prices::history_shore(row, c)
                },
                gold,
                purple,
                key: 0,
            });
        }
    }
    items.sort_by_key(|i| std::cmp::Reverse(i.at));
    if tab == 3 {
        return strategy_beachcombing(&items, sel);
    }
    let count = items.len();
    if count == 0 {
        return json!({"tab":tab,"filters":filters,"rows":["暂无可对比的赶海场次"]});
    }
    if tab == 2 {
        return json!({"tab":tab,"filters":filters,"mode":mode,"modes":modes,"versions":versions(&items),"rows":[]});
    }
    let mut used = HashSet::new();
    let mut selected = 1;
    let mut best = 1;
    for (i, item) in items.iter_mut().enumerate().skip(1).rev() {
        let mut key = if item.at > 0 {
            item.at as u64
        } else {
            (count - i) as u64
        };
        while !used.insert(key) {
            key += 1
        }
        item.key = key;
        if key == sel.b {
            selected = i
        }
    }
    for i in 2..count {
        if items[i].speed > items[best].speed {
            best = i
        }
    }
    let mut hits = 0.;
    let mut secs = 0.;
    for item in &items {
        if item.seconds >= 30. && item.catches > 0. {
            hits += item.catches;
            secs += item.seconds
        }
    }
    let recent: Vec<_> = items
        .iter()
        .take(8)
        .enumerate()
        .rev()
        .map(|(i, a)| {
            json!({
                "key": a.key,
                "time": a.title.split_whitespace().last(),
                "cph": a.speed,
                "selected": i == selected
            })
        })
        .collect();
    let mut result = json!({
        "tab": tab,
        "filters": filters,
        "history": {
            "count": count,
            "mode": mode,
            "average": rate(hits, secs),
            "best": if best != selected { items[best].key } else { 0 },
            "recent": recent,
            "names": [],
            "unit": "只/时",
            "modes": modes
        },
        "rows": []
    });
    if let Some(b) = items.get(selected) {
        let a = &items[0];
        result["history"]["names"] = json!([[a.title, a.version], [b.title, b.version]]);
        result["pair"] = json!([a.pair(), b.pair()]);
    } else {
        result["rows"] = json!(["需至少两场赶海记录才能对比"])
    }
    result
}

fn strategy_beachcombing(items: &[Sample], sel: Selection) -> Value {
    let mut scopes = Vec::new();
    let mut scope_ids = Vec::new();
    let mut samples = vec![];
    for i in items {
        if i.mode != "beachcombing" || s(i.row, "status") == "running" || i.seconds < 30. {
            continue;
        }
        let m = &i.row["meta"];
        let dir = match s(m, "patrol_direction") {
            "ccw" => "逆时针",
            "cw" => "顺时针",
            "auto" => "自动方向",
            _ => "",
        };
        let conf = m["confidence_percent"]
            .as_u64()
            .filter(|v| *v > 0)
            .map(|v| format!("阈值 {v}%"))
            .unwrap_or_default();
        if dir.is_empty() && conf.is_empty() {
            continue;
        }
        let (id, scope_name) = match s(m, "target_mode") {
            "lobster" => (1, "海岸赶海 · 龙虾"),
            "langoustine" => (2, "海岸赶海 · 海螯虾"),
            "small" => (3, "海岸赶海 · 小海鲜"),
            _ => (4, "海岸赶海 · 全部"),
        };
        let index = scopes
            .iter()
            .position(|v| v == scope_name)
            .unwrap_or_else(|| {
                scope_ids.push(id);
                scopes.push(scope_name.to_owned());
                scopes.len() - 1
            });
        samples.push((index, i, dir.to_owned(), conf));
    }
    if scopes.is_empty() {
        return json!({
            "tab": 3,
            "filters": [],
            "rows": ["还没有可分析的赶海策略记录", "完成至少 30 秒的自动赶海后查看。"]
        });
    }
    let scope = scope_ids.iter().position(|&id| id == sel.scope).unwrap_or(0);
    let goal = sel.goal != 0;
    let mut groups: [Vec<Group>; 5] = Default::default();
    let mut overall = Group::default();
    for (_, i, dir, conf) in samples.into_iter().filter(|x| x.0 == scope) {
        overall.add(i);
        let pair = [dir.as_str(), conf.as_str()]
            .into_iter()
            .filter(|x| !x.is_empty())
            .collect::<Vec<_>>()
            .join(" × ");
        let joint = if dir.is_empty() || conf.is_empty() {
            String::new()
        } else {
            pair.clone()
        };
        for (idx, name) in [
            format!("{} · {pair}", i.title),
            i.version.clone(),
            dir,
            conf,
            joint,
        ]
        .into_iter()
        .enumerate()
        {
            if name.is_empty() {
                continue;
            }
            let g = &mut groups[idx];
            if idx != 0 {
                if let Some(a) = g.iter_mut().find(|a| a.name == name) {
                    a.add(i);
                    continue;
                }
            }
            let mut a = Group {
                name,
                ..Default::default()
            };
            a.add(i);
            g.push(a);
        }
    }
    for group in &mut groups {
        group.sort_by(|a, b| b.score(goal).total_cmp(&a.score(goal)))
    }
    let views = vec!["总览", "方向", "阈值", "搭配"];
    let view = sel.view as usize % views.len();
    let value = |a: &Group| format!("{:.1}{}", a.score(goal), if goal { "%" } else { " 只/时" });
    let rows: Vec<_> = if view == 0 {
        groups
            .iter()
            .enumerate()
            .filter_map(|(idx, g)| {
                let a = g.first()?;
                Some(json!([
                    (["单场", "版本", "方向", "阈值", "搭配"][idx]),
                    a.name,
                    format!("{}场", a.count),
                    value(a)
                ]))
            })
            .collect()
    } else {
        groups[view + 1]
            .iter()
            .map(|a| {
                json!([
                    if a.count >= 2 && a.casts >= 10 && a.secs >= 600. {
                        "达标"
                    } else {
                        "样本少"
                    },
                    a.name,
                    format!("{}场 · {}钳", a.count, a.casts),
                    value(a)
                ])
            })
            .collect()
    };
    let candidates: Vec<_> = groups[4]
        .iter()
        .map(|a| {
            json!({
                "name": a.name,
                "count": a.count,
                "attempts": a.casts,
                "seconds": a.secs,
                "score": a.score(goal)
            })
        })
        .collect();
    json!({
        "tab": 3,
        "rows": [],
        "filters": [scopes[scope]],
        "strategy": {
            "scopes": scopes,
            "scope_ids": scope_ids,
            "scope": scope,
            "views": views,
            "view": view,
            "rows": rows,
            "minimum": {"sessions": 2, "casts": 10, "seconds": 600},
            "pond": true,
            "beachcombing": true,
            "rate": goal,
            "count": overall.count,
            "average": overall.score(goal),
            "candidates": candidates
        }
    })
}

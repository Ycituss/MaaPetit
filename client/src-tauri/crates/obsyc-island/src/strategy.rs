//! Rank observed combinations only. A pair of independent winners is not a sample.
use crate::StrategyPanel;
use serde::Deserialize;

#[derive(Deserialize)]
struct Limits {
    sessions: u32,
    casts: u32,
    seconds: f64,
}

#[derive(Deserialize)]
struct Candidate {
    name: String,
    count: u32,
    attempts: u32,
    seconds: f64,
    score: f64,
}

#[derive(Deserialize)]
struct Strategy {
    minimum: Limits,
    pond: bool,
    #[serde(default)]
    beachcombing: bool,
    rate: bool,
    count: u32,
    average: f64,
    candidates: Vec<Candidate>,
    #[serde(flatten)]
    panel: StrategyPanel,
}

pub fn recommend(data: &serde_json::Value, offset: &mut usize) -> Option<StrategyPanel> {
    let Strategy {
        minimum: m,
        pond,
        beachcombing,
        rate,
        count,
        average,
        mut candidates,
        mut panel,
    } = Strategy::deserialize(data).ok()?;
    candidates.retain(|r| r.count >= m.sessions && r.attempts >= m.casts && r.seconds >= m.seconds);
    candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
    let unit = if rate {
        "%"
    } else if beachcombing {
        " 只/时"
    } else {
        " 条/时"
    };
    let attempt_unit = if beachcombing { "钳" } else { "竿" };
    let title = if beachcombing {
        "赶海搭配推荐"
    } else if pond {
        "搭配推荐"
    } else {
        "抛竿推荐"
    };
    let (winner, score, detail) = match candidates.as_slice() {
        [first, second, ..] if first.score > second.score => {
            let gap = if rate { " 个百分点" } else { unit };
            (
                first.name.clone(),
                format!("{:.1}{unit}", first.score),
                format!(
                    "{} 场 · {} {attempt_unit} · 比达标次名高 {:.1}{gap}",
                    first.count,
                    first.attempts,
                    first.score - second.score
                ),
            )
        }
        [_, _, ..] => (
            "暂无明确推荐 · 达标策略成绩相同".into(),
            String::new(),
            String::new(),
        ),
        _ => (
            "暂无明确推荐 · 至少需要两组达标策略".into(),
            String::new(),
            String::new(),
        ),
    };
    panel.goal = usize::from(rate);
    panel.goal_labels = if beachcombing {
        ["效率".into(), "捕获率".into()]
    } else {
        ["效率".into(), "上鱼率".into()]
    };
    let goal = if rate {
        if beachcombing {
            "捕获率优先"
        } else {
            "上鱼率优先"
        }
    } else {
        "效率优先"
    };
    panel.header = [
        format!("{title} · {goal}"),
        format!("历史 {count} 场 · 均值 {average:.1}{unit}"),
        winner,
        score,
        detail,
    ];
    panel.minimum = if beachcombing {
        format!(
            "推荐门槛为每组至少 {} 场、{} 钳、{} 分钟。跨版本统计已结束且满 30 秒的自动赶海场次。",
            m.sessions,
            m.casts,
            m.seconds / 60.
        )
    } else {
        format!(
            "推荐门槛为每组至少 {} 场、{} 竿、{} 分钟。跨版本统计已结束、满 30 秒且有抛竿的场次。",
            m.sessions,
            m.casts,
            m.seconds / 60.
        )
    };
    panel.count = panel.rows.len();
    *offset = (*offset).min(panel.count.saturating_sub(5));
    panel.offset = *offset;
    panel.rows = panel.rows.into_iter().skip(*offset).take(5).collect();
    Some(panel)
}

#[test]
fn recommendation_requires_two_distinct_eligible_scores() {
    use serde_json::json;
    let row = |name, seconds, score| json!({"name":name,"count":2,"attempts":20,"seconds":seconds,"score":score});
    let mut data = json!({"minimum":{"sessions":2,"casts":20,"seconds":600},"pond":true,"rate":false,
        "count":6,"average":50,"candidates":[row("short",599,110),row("first",600,80)]});
    assert!(recommend(&data, &mut 0).unwrap().header[2].contains("至少"));
    data["candidates"]
        .as_array_mut()
        .unwrap()
        .push(row("second", 600, 80));
    assert!(recommend(&data, &mut 0).unwrap().header[2].contains("相同"));
    data["candidates"][2] = row("second", 600, 90);
    assert!(recommend(&data, &mut 0).unwrap().header[2].starts_with("second"));
}

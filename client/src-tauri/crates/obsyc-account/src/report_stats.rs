use chrono::{DateTime, Utc};
use serde_json::Value;
use std::collections::BTreeMap;

#[derive(Clone, Copy)]
pub enum FishingMetric {
    Duration,
    Gold,
    Purple,
    GoldEdge,
    Radiant,
    New,
    Escaped,
    Timeouts,
    Eats,
    Unidentified,
}

impl FishingMetric {
    fn key(self) -> &'static str {
        match self {
            Self::Duration => "duration_secs",
            Self::Gold => "gold_rarity_catches",
            Self::Purple => "purple_catches",
            Self::GoldEdge => "gold_catches",
            Self::Radiant => "radiant_catches",
            Self::New => "new_catches",
            Self::Escaped => "escaped",
            Self::Timeouts => "timeouts",
            Self::Eats => "eats",
            Self::Unidentified => "unidentified_catches",
        }
    }
}

#[derive(Clone, Copy)]
pub enum FishingStop {
    CatchLimit { count: std::num::NonZeroU64 },
    Manual,
    Stamina,
    FoodDepleted,
    FoodUnassigned,
    CoopEnergy,
    TimeLimit { minutes: std::num::NonZeroU64 },
    NoCatch { minutes: std::num::NonZeroU64 },
}

#[derive(Debug)]
pub(super) struct SessionStats<'a> {
    copies: Vec<&'a Value>,
}

/// Aggregated facts from a verified set of journal sessions. No raw journal text is exposed.
pub struct FishingReportStats {
    counts: (u64, u64),
    sessions: usize,
    metrics: BTreeMap<&'static str, (Option<u64>, usize)>,
    names: [BTreeMap<String, u64>; 3],
    recognition: (usize, usize),
    stop: Option<FishingStop>,
}

impl<'a> SessionStats<'a> {
    pub(super) fn new(entry: &'a Value) -> Self {
        Self {
            copies: vec![entry],
        }
    }

    pub(super) fn add_copy(&mut self, entry: &'a Value) {
        self.copies.push(entry);
    }

    fn agreed(&self, key: &str) -> Option<&Value> {
        let value = &self.copies[0][key];
        self.copies
            .iter()
            .all(|copy| &copy[key] == value)
            .then_some(value)
    }
}

const METRICS: [FishingMetric; 10] = [
    FishingMetric::Duration,
    FishingMetric::Gold,
    FishingMetric::Purple,
    FishingMetric::GoldEdge,
    FishingMetric::Radiant,
    FishingMetric::New,
    FishingMetric::Escaped,
    FishingMetric::Timeouts,
    FishingMetric::Eats,
    FishingMetric::Unidentified,
];

impl FishingReportStats {
    pub(super) fn aggregate<'a>(
        sessions: impl IntoIterator<Item = ((u64, u64), &'a SessionStats<'a>)>,
    ) -> Option<Self> {
        let mut result = Self {
            counts: (0, 0),
            sessions: 0,
            metrics: BTreeMap::new(),
            names: Default::default(),
            recognition: (0, 0),
            stop: None,
        };
        for ((casts, catches), stats) in sessions {
            result.counts.0 = result.counts.0.checked_add(casts)?;
            result.counts.1 = result.counts.1.checked_add(catches)?;
            result.sessions += 1;
            let recognition = stats.agreed("record_harvest").and_then(Value::as_bool);
            for metric in METRICS {
                if matches!(metric, FishingMetric::Unidentified) && recognition != Some(true) {
                    continue;
                }
                if let Some(value) = stats.agreed(metric.key()).and_then(Value::as_u64) {
                    let (sum, recorded) =
                        result.metrics.entry(metric.key()).or_insert((Some(0), 0));
                    *sum = sum.and_then(|total| total.checked_add(value));
                    *recorded += 1;
                }
            }
            match recognition {
                Some(true) => {
                    result.recognition.0 += 1;
                    result.add_names(stats, catches)?;
                }
                Some(false) => result.recognition.1 += 1,
                None => (),
            }
        }
        Some(result)
    }

    pub(super) fn set_final_reason<'a>(
        &mut self,
        sessions: impl IntoIterator<Item = &'a SessionStats<'a>>,
    ) {
        self.stop = final_reason(sessions);
    }

    fn add_names(&mut self, stats: &SessionStats<'_>, catches: u64) -> Option<()> {
        if let (Some(fish), Some(rarity)) = (
            stats.agreed("fish").and_then(Value::as_object),
            stats.agreed("fish_rarity"),
        ) {
            for (name, count) in fish {
                if !is_safe_fish_name(name) {
                    continue;
                }
                let tier = match rarity[name.as_str()].as_str() {
                    Some("gold") => 0,
                    Some("purple") => 1,
                    _ => continue,
                };
                if let Some(count) = count.as_u64().filter(|count| (1..=catches).contains(count)) {
                    let sum = self.names[tier].entry(name.to_owned()).or_default();
                    *sum = sum.checked_add(count)?;
                }
            }
        }
        if let Some(radiant) = stats.agreed("radiant_fish").and_then(Value::as_object) {
            for (name, count) in radiant {
                if !is_safe_fish_name(name) {
                    continue;
                }
                if let Some(count) = count.as_u64().filter(|count| (1..=catches).contains(count)) {
                    let sum = self.names[2].entry(name.to_owned()).or_default();
                    *sum = sum.checked_add(count)?;
                }
            }
        }
        Some(())
    }

    pub fn counts(&self) -> (u64, u64) {
        self.counts
    }
    pub fn sessions(&self) -> usize {
        self.sessions
    }
    pub fn metric(&self, metric: FishingMetric) -> Option<(u64, usize)> {
        let &(sum, recorded) = self.metrics.get(metric.key())?;
        Some((sum?, recorded))
    }
    pub fn recognition(&self) -> (usize, usize) {
        self.recognition
    }
    pub fn stop(&self) -> Option<FishingStop> {
        self.stop
    }

    pub fn rare_names(&self, tier: FishingMetric) -> Vec<(&str, u64)> {
        let names = match tier {
            FishingMetric::Gold => &self.names[0],
            FishingMetric::Purple => &self.names[1],
            FishingMetric::Radiant => &self.names[2],
            _ => return Vec::new(),
        };
        let mut names: Vec<_> = names
            .iter()
            .map(|(name, &count)| (name.as_str(), count))
            .collect();
        names.sort_unstable_by_key(|&(name, count)| (std::cmp::Reverse(count), name));
        names
    }
}

fn is_safe_fish_name(name: &str) -> bool {
    // Rarity comes from the agent's classified journal. Accept only short
    // Han display names, which cannot contain markup, URLs or account IDs.
    !name.is_empty()
        && name.chars().count() <= 24
        && name.chars().all(|c| matches!(c, '\u{3400}'..='\u{9fff}'))
}

fn final_reason<'a>(
    sessions: impl IntoIterator<Item = &'a SessionStats<'a>>,
) -> Option<FishingStop> {
    let mut latest = None;
    let mut last = None;
    for session in sessions {
        // An end time can also be synthesized when a stale live session is
        // reconciled. Only an actual settlement can establish the final order.
        if !matches!(session.agreed("status")?.as_str()?, "completed" | "stopped") {
            return None;
        }
        let end = session.agreed("ended_at")?.as_str()?.parse::<DateTime<Utc>>().ok()?;
        if latest.is_none_or(|prior| end > prior) {
            latest = Some(end);
            last = Some(session);
        } else if latest == Some(end) {
            last = None;
        }
    }
    confirmed_stop(last?)
}

fn confirmed_stop(stats: &SessionStats<'_>) -> Option<FishingStop> {
    if stats
        .copies
        .iter()
        .any(|copy| copy.get("reason_code").is_some() || copy.get("reason_value").is_some())
    {
        let parameter = || std::num::NonZeroU64::new(stats.agreed("reason_value")?.as_u64()?);
        let code = stats.agreed("reason_code")?.as_str()?;
        if !matches!(code, "catch_limit" | "time_limit" | "no_catch")
            && stats.copies.iter().any(|copy| copy.get("reason_value").is_some())
        {
            return None;
        }
        let reason = match code {
            "manual" => FishingStop::Manual,
            "stamina" => FishingStop::Stamina,
            "food_depleted" => FishingStop::FoodDepleted,
            "food_unassigned" => FishingStop::FoodUnassigned,
            "coop_energy" => FishingStop::CoopEnergy,
            "catch_limit" => FishingStop::CatchLimit {
                count: parameter()?,
            },
            "time_limit" => FishingStop::TimeLimit {
                minutes: parameter()?,
            },
            "no_catch" => FishingStop::NoCatch {
                minutes: parameter()?,
            },
            _ => return None,
        };
        return Some(reason);
    }
    let stop = match stats.agreed("stop_reason")?.as_str()? {
        "手动停止" => FishingStop::Manual,
        "体力耗尽" => FishingStop::Stamina,
        "快捷栏已无食物" => FishingStop::FoodDepleted,
        "快捷栏未配置食物" => FishingStop::FoodUnassigned,
        "联机生机值已耗尽" => FishingStop::CoopEnergy,
        reason => {
            // FishingStopController records these fixed labels with the policy's integer minutes.
            if let Some(minutes) = reason.strip_prefix("已达到 ").and_then(|s| s.strip_suffix(" 分钟")) {
                if !minutes.bytes().all(|byte| byte.is_ascii_digit()) {
                    return None;
                }
                FishingStop::TimeLimit {
                    minutes: minutes.parse().ok()?,
                }
            } else {
                let minutes = reason
                    .strip_prefix("连续 ")
                    .and_then(|s| s.strip_suffix(" 分钟未有鱼获"))?;
                if !minutes.bytes().all(|byte| byte.is_ascii_digit()) {
                    return None;
                }
                FishingStop::NoCatch {
                    minutes: minutes.parse().ok()?,
                }
            }
        }
    };
    Some(stop)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn only_an_unambiguous_last_session_can_supply_a_reason() {
        let early = json!({"status":"completed","ended_at":"2026-12-16T01:00:00Z","stop_reason":"体力耗尽"});
        let mut late = json!({"status":"completed","ended_at":"2026-12-16T02:00:00Z","stop_reason":"changed",
            "reason_code":"catch_limit","reason_value":7});
        let read = |a: &Value, b: &Value| {
            let first = SessionStats::new(a);
            let second = SessionStats::new(b);
            final_reason([&first, &second])
        };
        for result in [read(&early, &late), read(&late, &early)] {
            assert!(matches!(result, Some(FishingStop::CatchLimit { count }) if count.get() == 7));
        }
        assert!(read(&early, &early).is_none());
        assert!(read(&early, &json!({})).is_none());
        late["reason_code"] = json!("unknown");
        late["stop_reason"] = json!("手动停止");
        assert!(read(&early, &late).is_none());
        late["reason_code"] = json!("time_limit");
        let mut copies = SessionStats::new(&late);
        let mut other = late.clone();
        other["reason_value"] = json!(8);
        copies.add_copy(&other);
        assert!(confirmed_stop(&copies).is_none());
    }

    #[test]
    fn malformed_structured_values_never_fall_back_to_the_legacy_label() {
        for value in [json!("3"), json!(false), json!(-1), json!(0), json!(1.5), Value::Null] {
            for code in [
                "catch_limit",
                "time_limit",
                "no_catch",
                "manual",
                "stamina",
                "coop_energy",
                "food_depleted",
                "food_unassigned",
            ] {
                let entry = json!({"reason_code": code, "reason_value": value, "stop_reason":"手动停止"});
                assert!(confirmed_stop(&SessionStats::new(&entry)).is_none());
            }
        }
    }

    #[test]
    fn legacy_food_stops_require_an_exact_label_and_no_structured_reason() {
        for label in ["快捷栏已无食物", "快捷栏未配置食物"] {
            let mut row = json!({"stop_reason": label});
            assert!(confirmed_stop(&SessionStats::new(&row)).is_some());
            row["reason_code"] = json!("unknown");
            assert!(confirmed_stop(&SessionStats::new(&row)).is_none());
            let extra = json!({"stop_reason": format!("{label} private diagnostic")});
            assert!(confirmed_stop(&SessionStats::new(&extra)).is_none());
        }
    }

    #[test]
    fn time_limit_requires_a_positive_integer_and_confirmed_settlement() {
        let entry = |reason: &str| {
            json!({
                "status":"completed", "ended_at":"2026-12-16T10:21:56+08:00",
                "stop_reason":reason,
            })
        };
        let recorded = entry("已达到 3 分钟");
        let mut stats = SessionStats::new(&recorded);
        assert!(
            matches!(confirmed_stop(&stats), Some(FishingStop::TimeLimit { minutes }) if minutes.get() == 3)
        );

        let conflicting = entry("已达到 4 分钟");
        stats.add_copy(&conflicting);
        assert!(confirmed_stop(&stats).is_none());
        for reason in [
            "已达到 0 分钟",
            "已达到 +3 分钟",
            "已达到 3 分钟\n额外文本",
            "已达到 18446744073709551616 分钟",
        ] {
            assert!(confirmed_stop(&SessionStats::new(&entry(reason))).is_none());
        }
        let unfinished = json!({"status":"completed","stop_reason":"已达到 3 分钟"});
        assert!(final_reason([&SessionStats::new(&unfinished)]).is_none());
    }

    #[test]
    fn aggregates_eats_and_safe_radiant_fish_names() {
        let entry = json!({
            "casts": 10, "catches": 8, "eats": 2,
            "radiant_catches": 1, "record_harvest": true,
            "radiant_fish": {"金鳟": 1, "bad*name": 1}
        });
        let session = SessionStats::new(&entry);
        let stats = FishingReportStats::aggregate([((10, 8), &session)]).unwrap();
        assert_eq!(stats.metric(FishingMetric::Eats), Some((2, 1)));
        assert_eq!(stats.metric(FishingMetric::Radiant), Some((1, 1)));
        assert_eq!(stats.rare_names(FishingMetric::Radiant), vec![("金鳟", 1)]);
    }

    #[test]
    fn no_catch_stop_accepts_structured_code_and_exact_legacy_label() {
        let structured = json!({
            "status": "completed",
            "ended_at": "2026-12-16T10:21:56+08:00",
            "reason_code": "no_catch",
            "reason_value": 5,
            "stop_reason": "连续 5 分钟未有鱼获"
        });
        assert!(matches!(
            confirmed_stop(&SessionStats::new(&structured)),
            Some(FishingStop::NoCatch { minutes }) if minutes.get() == 5
        ));

        let legacy = json!({
            "status": "stopped",
            "ended_at": "2026-12-16T10:21:56+08:00",
            "stop_reason": "连续 10 分钟未有鱼获"
        });
        assert!(matches!(
            confirmed_stop(&SessionStats::new(&legacy)),
            Some(FishingStop::NoCatch { minutes }) if minutes.get() == 10
        ));

        for bad in [
            "连续 0 分钟未有鱼获",
            "连续 +5 分钟未有鱼获",
            "连续 5 分钟未有鱼获 额外诊断",
        ] {
            let entry = json!({"stop_reason": bad});
            assert!(confirmed_stop(&SessionStats::new(&entry)).is_none());
        }
    }
}

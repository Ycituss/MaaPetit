//! Session drawer. Keep the same rounding and minimum bar size as fishingComparison.ts.
use serde::Deserialize;

#[derive(Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
struct Session {
    catches: f64,
    casts: f64,
    failures: f64,
    duration_secs: f64,
    estimated_revenue: f64,
    // The shared stats offset uses JS toFixed(1) for this rate, not Math.round.
    cph: f64,
    #[serde(default)]
    gold_catches: f64,
    #[serde(default)]
    purple_catches: f64,
}

fn tenth(value: f64) -> f64 {
    // JS Math.round rounds ties toward positive infinity, including negative deltas.
    let scaled = value * 10.;
    let floor = scaled.floor();
    (if scaled - floor >= 0.5 {
        floor + 1.
    } else {
        floor
    }) / 10.
}

impl Session {
    fn metrics(&self) -> [Option<f64>; 8] {
        let rate = |n, d: f64| (d > 0.).then(|| tenth(n / d * 100.).min(100.));
        let revenue = (self.duration_secs >= 30. && self.estimated_revenue > 0.)
            .then(|| (self.estimated_revenue / (self.duration_secs / 3600.)).round());
        [
            (self.duration_secs >= 30.).then_some(self.cph),
            rate(self.catches, self.casts),
            rate(self.failures, self.casts),
            revenue,
            rate(self.gold_catches, self.catches),
            rate(self.purple_catches, self.catches),
            Some(self.catches),
            Some(tenth(self.duration_secs / 60.)),
        ]
    }
}

use crate::{Metric, VersionCard, VersionList};
type Comparison = Vec<Metric>;

// One numeric pair per open drawer. Telemetry refreshes do not change the pair.
#[derive(Default)]
pub struct Cache(Option<([Session; 2], bool, Comparison)>);

impl Cache {
    pub fn project(&mut self, value: &serde_json::Value) -> Option<Comparison> {
        self.project_for(value, false)
    }

    pub fn project_for(
        &mut self,
        value: &serde_json::Value,
        beachcombing: bool,
    ) -> Option<Comparison> {
        let Ok(pair) = <[Session; 2]>::deserialize(value) else {
            self.0 = None;
            return None;
        };
        if let Some((previous, prev_beach, result)) = &self.0 {
            if previous == &pair && *prev_beach == beachcombing {
                return Some(result.clone());
            }
        }
        let result = compare(&pair, beachcombing);
        self.0 = Some((pair, beachcombing, result.clone()));
        Some(result)
    }
}

fn compare([a, b]: &[Session; 2], beachcombing: bool) -> Comparison {
    let labels = if beachcombing {
        ["效率", "捕获率", "未确认率", "时均收益", "出金率", "出紫率", "收获数", "耗时"]
    } else {
        ["效率", "上鱼率", "失败率", "时均收益", "出金率", "出紫率", "上鱼数", "耗时"]
    };
    let count_unit = if beachcombing { "只" } else { "条" };
    labels
        .into_iter()
        .zip(a.metrics())
        .zip(b.metrics())
        .enumerate()
        .map(|(i, ((label, left), right))| {
            let (a, b) = (left.unwrap_or_default(), right.unwrap_or_default());
            let rate = matches!(i, 1 | 2 | 4 | 5);
            let comparable = left.is_some() && right.is_some() && (rate || b > 0.);
            let change = if !comparable {
                0.
            } else if rate {
                tenth(a - b)
            } else {
                tenth((a - b) / b * 100.)
            };
            let delta = if !comparable {
                "—".into()
            } else {
                let unit = if rate { "pt" } else { "%" };
                let sign = if change > 0. { "+" } else { "" };
                format!("{sign}{change:.1}{unit}")
            };
            let peak = a.max(b).max(0.0001);
            let bars = [a, b].map(|n| {
                if n > 0. {
                    (n / peak * 100.).round().max(8.) as f32
                } else {
                    0.
                }
            });
            let values = [left, right].map(|v| v.map_or_else(|| "—".into(), |v| match i {
                0 => format!("{v:.1}/时"),
                1 | 2 | 4 | 5 => format!("{v:.1}%"),
                3 if v > 0. => format!("≈{v:.0}"),
                3 => "—".to_owned(),
                6 => format!("{v:.0}{count_unit}"),
                _ => format!("{v:.1}分"),
            }));
            Metric {
                label,
                values,
                bars,
                delta,
                improvement: if i == 2 { -change } else { change },
            }
        })
        .collect()
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Group {
    title: String,
    count: usize,
    catches: f64,
    #[serde(default)]
    rate_catches: Option<f64>,
    casts: f64,
    failures: f64,
    seconds: f64,
    valid_catches: f64,
    valid_seconds: f64,
    revenue: f64,
    revenue_seconds: f64,
    #[serde(default)]
    gold_catches: f64,
    #[serde(default)]
    purple_catches: f64,
}

impl Group {
    fn efficiency(&self) -> f64 {
        if self.valid_seconds >= 30. {
            tenth(self.valid_catches / (self.valid_seconds / 3600.))
        } else {
            0.
        }
    }
}

// Keep just the four visible cards; a fifth group supplies the next-version delta.
#[derive(Default)]
pub struct Versions {
    cached: Option<(serde_json::Value, usize, bool, VersionList)>,
}

impl Versions {
    pub fn visible(&mut self, data: &serde_json::Value, offset: &mut usize) -> Option<VersionList> {
        self.visible_for(data, offset, false, Vec::new())
    }

    pub fn visible_for(
        &mut self,
        data: &serde_json::Value,
        offset: &mut usize,
        beachcombing: bool,
        modes: Vec<String>,
    ) -> Option<VersionList> {
        let count = data.as_array()?.len();
        if count == 0 {
            return None;
        }

        *offset = (*offset).min(count.saturating_sub(4));
        if let Some((source, previous, prev_beach, result)) = &self.cached {
            if *previous == *offset && *prev_beach == beachcombing && source == data {
                return Some(result.clone());
            }
        }
        let groups = Vec::<Group>::deserialize(data).ok()?;
        let mut peak = 0.;
        let mut best = None;
        for (i, g) in groups.iter().enumerate() {
            if g.efficiency() > peak {
                peak = g.efficiency();
                best = Some(i);
            }
        }
        let (count_unit, rate_label, fail_label) = if beachcombing {
            ("只", "捕获率", "未确认率")
        } else {
            ("条", "上鱼率", "失败率")
        };
        let cards = groups
            .iter()
            .enumerate()
            .skip(*offset)
            .take(4)
            .map(|(i, g)| {
                let speed = g.efficiency();
                let rate = |n| {
                    if g.casts > 0. {
                        tenth(n / g.casts * 100.).min(100.)
                    } else {
                        0.
                    }
                };
                let income = if g.revenue_seconds >= 30. {
                    (g.revenue / (g.revenue_seconds / 3600.)).round()
                } else {
                    0.
                };
                let previous = groups.get(i + 1).map(Group::efficiency).unwrap_or_default();
                VersionCard {
                    title: g.title.chars().take(64).collect(),
                    summary: format!(
                        "{} 场 · {} {count_unit} · {:.0} 分",
                        g.count,
                        g.catches,
                        (g.seconds / 60.).round()
                    ),
                    rate: if speed > 0. {
                        format!("{speed:.1}/时")
                    } else {
                        "—".into()
                    },
                    detail: {
                        let percent = |v| if g.casts > 0. { format!("{:.1}%", rate(v)) } else { "—".into() };
                        let income = if g.revenue_seconds >= 30. { format!("≈{income:.0}") } else { "—".into() };
                        let base_detail = format!(
                            "{rate_label} {}  {fail_label} {}  时均 {income}",
                            percent(g.rate_catches.unwrap_or(g.catches)),
                            percent(g.failures)
                        );
                        if g.catches > 0. && (g.gold_catches > 0. || g.purple_catches > 0.) {
                            let gp = tenth(g.gold_catches / g.catches * 100.).min(100.);
                            let pp = tenth(g.purple_catches / g.catches * 100.).min(100.);
                            format!("{base_detail}  出金 {gp:.1}% · 出紫 {pp:.1}%")
                        } else {
                            base_detail
                        }
                    },
                    fraction: if speed > 0. {
                        (speed / peak).max(0.1) as f32
                    } else {
                        0.04
                    },
                    best: count > 1 && best == Some(i),
                    delta: (speed > 0. && previous > 0.)
                        .then(|| tenth((speed - previous) / previous * 100.)),
                }
            })
            .collect();
        let result = VersionList {
            cards,
            count,
            offset: *offset,
            modes,
        };
        self.cached = Some((data.clone(), *offset, beachcombing, result.clone()));
        Some(result)
    }
}

#[test]
fn version_cards_scroll_one_at_a_time_and_keep_first_best() {
    let data = serde_json::Value::Array(
        [20, 20, 15, 12, 10]
            .map(|n| {
                serde_json::json!({
                    "title":"v1","count":2,"catches":n,"casts":25,"failures":2,"seconds":600,
                    "validCatches":n,"validSeconds":600,"revenue":100,"revenueSeconds":300
                })
            })
            .into(),
    );
    let mut cache = Versions::default();
    let mut offset = 0;
    let first = cache.visible(&data, &mut offset).unwrap();
    assert!(first.cards[0].best && !first.cards[1].best);
    assert_eq!(first.cards[0].rate, "120.0/时");
    assert_eq!(first.cards[3].delta, Some(20.));
    offset = 99;
    let last = cache.visible(&data, &mut offset).unwrap();
    assert_eq!(last.offset, 1);
    assert_eq!(last.cards[0].rate, first.cards[1].rate);
    assert_eq!(last.cards[3].delta, None);
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn pair_uses_points_for_rates_and_relative_percent_elsewhere() {
        let sample = |catches, casts, failures, duration, revenue, cph, gold, purple| {
            json!({
                "catches":catches,"casts":casts,"failures":failures,"durationSecs":duration,
                "estimatedRevenue":revenue,"cph":cph,"goldCatches":gold,"purpleCatches":purple
            })
        };
        let a = sample(8, 10, 2, 300, 1, 96, 2, 4);
        let b = sample(10, 20, 0, 300, 100, 120, 1, 2);
        let mut cache = Cache::default();
        let rows = cache.project(&json!([a, b])).unwrap();
        assert_eq!(cache.project(&json!([a, b])), Some(rows.clone()));
        assert_eq!(rows.len(), 8);
        assert!(rows[0].delta.ends_with("-20.0%"));
        assert!(rows[1].delta.ends_with("30.0pt"));
        assert!(rows[2].delta.ends_with("20.0pt"));
        assert_eq!(rows[3].bars, [8., 100.]);
        assert_eq!(rows[4].label, "出金率");
        assert_eq!(rows[4].values, ["25.0%", "10.0%"]);
        assert_eq!(rows[4].delta, "+15.0pt");
        assert_eq!(rows[5].label, "出紫率");
        assert_eq!(rows[5].values, ["50.0%", "20.0%"]);
        assert_eq!(rows[5].delta, "+30.0pt");
        assert_eq!(rows[6].bars, [80., 100.]);
        assert!(rows[7].delta.ends_with("0.0%"));
        let rows = cache
            .project(&json!([a, sample(0, 0, 0, 29, 100, 0, 0, 0)]))
            .unwrap();
        assert!(rows[3].delta.ends_with('—'));
        assert_eq!(rows[3].bars, [100., 0.]);
        let short = sample(1, 0, 0, 29, 100, 0, 0, 0);
        let rows = cache.project_for(&json!([short, b]), true).unwrap();
        for row in &rows[..4] {
            assert_eq!(row.values[0], "—");
            assert_eq!(row.delta, "—");
            assert_eq!(row.improvement, 0.);
        }
        let valid = sample(0, 1, 0, 30, 0, 0, 0, 0);
        let rows = cache.project(&json!([valid, b])).unwrap();
        assert_eq!(rows[1].values[0], "0.0%");
        assert_eq!(rows[3].delta, "—");
        assert_eq!(tenth(-1.25), -1.2);
        assert!(cache.project(&json!([a])).is_none());
        assert!(cache.0.is_none());
    }
}

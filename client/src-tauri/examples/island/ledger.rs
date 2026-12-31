//! Rust subscriber for the isolated fishing replay. No Tauri window, JS or ledger writes.
use obsyc_obsyc::{CoreEvent, EventBus, EventSink, HarvestSessionEvent, Replay};
use serde_json::{json, Value};
use std::sync::{Arc, Mutex};

const INSTANCE: &str = "baseline";
const SESSION: &str = "coastal-0123456789";

#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct Snapshot {
    pub revision: u64,
    pub catches: u64,
    pub casts: u64,
    duration: u64,
    hour: Option<(u64, u64)>,
    revenue: Option<u64>,
}

// This fixture is deliberately limited to one non-radiant species and
// default settings. Vitest verifies the input against estimateFishingProfit.
fn fixture_revenue(row: &Value) -> Option<u64> {
    static PRICE: std::sync::OnceLock<Value> = std::sync::OnceLock::new();
    let price = PRICE
        .get_or_init(|| serde_json::from_str(include_str!("price.json")).expect("fixture price"));
    let fish = row["fish"].as_object()?;
    let n = fish.get(price["species"].as_str()?)?.as_u64()?;
    if n == 0
        || fish.len() != 1
        || row["catches"].as_u64()? != n
        || row["radiant_catches"].as_u64().unwrap_or(0) != 0
        || row["radiant_fish"]
            .as_object()
            .is_some_and(|m| !m.is_empty())
    {
        return None;
    }
    let unit = price["unitWeighted"].as_f64()?;
    let gain = price["soupMultiplier"].as_f64()? - 1.0;
    Some((n as f64 * unit + (n - n % 2) as f64 * unit * gain).round() as u64)
}

fn rate(count: u64, seconds: u64) -> String {
    if seconds < 30 || count == 0 {
        return "—/时".into();
    }
    let tenths = (count as f64 / (seconds as f64 / 3600.) * 10.).round();
    if tenths == 0. {
        return "—/时".into();
    }
    format!("{:.1}/时", tenths / 10.)
}

fn grouped(n: u64) -> String {
    let digits = n.to_string();
    let mut text = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            text.push(',');
        }
        text.push(c);
    }
    text
}

impl Snapshot {
    pub fn values(self) -> [String; 4] {
        let actual = rate(self.catches, self.duration);
        let estimate = self
            .hour
            .map_or_else(|| actual.clone(), |(n, secs)| rate(n, secs));
        [
            format!("{}条", grouped(self.catches)),
            actual,
            estimate,
            self.revenue
                .map_or_else(|| "—".into(), |v| format!("≈{}", grouped(v))),
        ]
    }
}

fn read(doc: &Value, day: &str) -> Option<Snapshot> {
    if doc["selected_key"] != "default" {
        return None;
    }
    let mut rows = doc["stats"]["days"][day]["sessions"]
        .as_array()?
        .iter()
        .filter(|row| row["meta"]["obsyc_run_id"] == super::RUN && row["session_id"] == SESSION);
    let row = rows.next()?;
    if rows.next().is_some() {
        return None;
    }
    let hour_key = (chrono::Utc::now() + chrono::Duration::hours(8))
        .format("%H")
        .to_string();
    let hour = row["hourly"].as_object().and_then(|hours| {
        let slot = hours.get(&hour_key).or_else(|| {
            hours
                .iter()
                .filter_map(|(k, v)| {
                    let h: u8 = k.parse().ok()?;
                    (h < 24).then(|| ((h + 18) % 24, v))
                })
                .max_by_key(|(order, _)| *order)
                .map(|(_, v)| v)
        })?;
        Some((slot["catches"].as_u64()?, slot["active_secs"].as_u64()?))
    });
    let snapshot = Snapshot {
        duration: row["duration_secs"].as_u64().unwrap_or(0),
        hour,
        revenue: fixture_revenue(row),
        revision: row["revision"].as_u64()?,
        catches: row["catches"].as_u64()?,
        casts: row["casts"].as_u64()?,
    };
    (snapshot.revision > 0).then_some(snapshot)
}

// The upstream Replay already validates v1, stable event IDs and sequence numbers.
// The event callback only records a watermark. Never do disk I/O under the event lock.
struct Inbox {
    day: String,
    latest: Mutex<Option<(String, u64)>>,
}
impl Inbox {
    fn observe(&self, event: &HarvestSessionEvent) {
        let data = &event.data;
        if event.instance_id != INSTANCE
            || event.run_id != super::RUN
            || data.scene != "fish"
            || data.day_key != self.day
            || data.session_id != SESSION
        {
            return;
        }
        let mut latest = self.latest.lock().unwrap_or_else(|e| e.into_inner());
        let (account, revision) = latest.get_or_insert_with(|| (data.account_ref.clone(), 0));
        if account == &data.account_ref {
            *revision = (*revision).max(data.revision);
        }
    }
}
impl EventSink for Inbox {
    fn emit(&self, event: &CoreEvent) -> bool {
        if let CoreEvent::HarvestSessionCommitted(data) = event {
            self.observe(data);
        }
        true
    }
}

pub struct Driver {
    runtime: tokio::runtime::Runtime,
    inbox: Arc<Inbox>,
    replay: Replay,
    bus: EventBus,
    pub snapshot: Snapshot,
    pub visible: bool,
    seq: u8,
    reads: u32,
}

impl Driver {
    pub fn new() -> Self {
        // UTC+8 with the 06:00 service reset. Pin the replay to one server day.
        let day = (chrono::Utc::now() + chrono::Duration::hours(2))
            .date_naive()
            .to_string();
        let inbox = Arc::new(Inbox {
            day,
            latest: Mutex::new(None),
        });
        Self {
            runtime: tokio::runtime::Builder::new_current_thread().enable_all().build().expect("replay runtime"),
            bus: EventBus::with_sink(32, inbox.clone()),
            inbox,
            replay: Replay::new(INSTANCE, super::RUN),
            snapshot: Snapshot::default(),
            visible: false,
            seq: 0,
            reads: 0,
        }
    }
    fn refresh(&mut self, minimum: u64) -> Result<(), String> {
        let doc = self.runtime.block_on(obsyc_account::get_fishing_stats_readonly(
            "default".into(),
        ))
        .map_err(|_| "cannot read replay ledger")?;
        self.reads += 1;
        let next =
            read(&doc, &self.inbox.day).ok_or("missing or ambiguous run in replay ledger")?;
        if next.revision < minimum.max(self.snapshot.revision) {
            return Err("stale replay ledger".into());
        }
        self.snapshot = next;
        Ok(())
    }
    pub fn apply(&mut self, line: &str) -> Result<(), String> {
        match line {
            "open" if self.seq == 0 => {
                self.seq = 1;
                self.visible = true;
                self.refresh(1)?;
            }
            "hide" if self.visible => {
                self.visible = false;
                self.seq = 2;
            }
            "show" if self.seq == 2 => {
                self.visible = true;
                self.seq = 3;
                self.refresh(1)?;
            }
            "stop" if self.seq != 0 => {
                self.seq = 4;
                self.refresh(1)?;
            }
            "close" if self.seq != 0 => {
                self.seq = 0;
                self.visible = false;
            }
            "open" | "hide" | "show" | "stop" | "close" => {
                return Err("invalid replay transition".into())
            }
            _ => {
                self.replay.feed(line, &self.bus);
                let revision = self
                    .inbox
                    .latest
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .as_ref()
                    .map_or(0, |(_, rev)| *rev);
                if self.visible && self.seq != 4 && revision > self.snapshot.revision {
                    self.refresh(revision)?;
                }
            }
        }
        Ok(())
    }
    pub fn active(&self) -> bool {
        self.seq != 4 && self.seq != 0
    }
    pub fn report(&self) -> Value {
        let s = if self.visible {
            self.snapshot
        } else {
            Snapshot::default()
        };
        json!({"seq":self.seq,"visible":self.visible,"active":self.active(),
            "revision":s.revision,"catches":s.catches,"casts":s.casts,"reads":self.reads,"values":s.values()})
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rates_and_price_follow_session_rules() {
        let row = json!({"fish":{"蓝带荷包鱼":101},"catches":101});
        let mut s = Snapshot {
            catches: 101,
            duration: 3600,
            hour: Some((2, 30)),
            revenue: fixture_revenue(&row),
            ..Default::default()
        };
        assert_eq!(s.values(), ["101条", "101.0/时", "240.0/时", "≈2,039"]);
        s.hour = Some((2, 29));
        assert_eq!(s.values()[2], "—/时");
        s.hour = None;
        assert_eq!(s.values()[2], "101.0/时");
        assert_eq!(
            fixture_revenue(&json!({"fish":{"蓝带荷包鱼":101},"catches":101,"radiant_catches":1})),
            None
        );
        assert_eq!(
            fixture_revenue(&json!({"fish":{"other":101},"catches":101})),
            None
        );
    }
    #[test]
    fn projection_requires_the_exact_owned_session_and_day() {
        let row = json!({"meta":{"obsyc_run_id":super::super::RUN},"session_id":SESSION,"revision":104,"catches":71,"casts":87});
        let mut doc = json!({"selected_key":"default","stats":{"days":{"day":{"sessions":[row]}}}});
        assert_eq!(
            read(&doc, "day"),
            Some(Snapshot {
                revision: 104,
                catches: 71,
                casts: 87,
                ..Default::default()
            })
        );
        assert_eq!(read(&doc, "previous"), None);
        for key in ["session_id", "meta", "revision", "catches", "casts"] {
            let mut other = doc.clone();
            other["stats"]["days"]["day"]["sessions"][0][key] = Value::Null;
            assert_eq!(read(&other, "day"), None);
        }
        doc["stats"]["days"]["day"]["sessions"] = json!([row, row]);
        assert_eq!(read(&doc, "day"), None);
    }
}

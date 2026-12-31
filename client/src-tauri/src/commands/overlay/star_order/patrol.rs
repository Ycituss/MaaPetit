//! Short, per-patrol mailbox. Only the fishing loop can claim the request and use its controller.
use super::{now, HOUR};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::time::Duration;

#[derive(Deserialize, Serialize, Clone)]
pub(super) struct Order {
    price: u32,
    name: String,
    dish: String,
    fee: Option<u16>,
    minutes: Option<u16>,
    stock: Option<u32>,
}

#[derive(Deserialize)]
struct Report {
    hour: u64,
    patrol: String,
    status: String,
    remaining: Option<u8>,
    #[serde(default)]
    orders: Vec<Order>,
}

#[derive(Serialize, Clone)]
pub(super) struct Quote {
    pub hour: u64,
    remaining: u8,
    orders: Vec<Order>,
    partial: bool,
}

pub(super) enum Outcome {
    Basic,
    Quiet,
    Matched(Quote),
}

impl Report {
    fn filter(mut self, owner: &str, hour: u64, minimum: u32) -> Outcome {
        if self.patrol != owner || self.hour != hour {
            return Outcome::Quiet;
        }
        if self.status == "none" && self.remaining == Some(0) {
            return Outcome::Quiet;
        }
        let Some(remaining @ 1..=3) = self.remaining else {
            return Outcome::Quiet;
        };
        if !matches!(self.status.as_str(), "ok" | "partial") {
            return Outcome::Quiet;
        }
        let partial = self.status == "partial";
        self.orders.retain(|o| (minimum..=1000).contains(&o.price));
        self.orders.sort_by_key(|o| std::cmp::Reverse(o.price));
        for order in &mut self.orders {
            for text in [&mut order.name, &mut order.dish] {
                *text = text
                    .chars()
                    .filter(|c| c.is_alphanumeric() || *c == '·')
                    .take(24)
                    .collect();
            }
        }
        if self.orders.is_empty() {
            return Outcome::Quiet;
        }
        Outcome::Matched(Quote {
            hour,
            remaining,
            orders: self.orders,
            partial,
        })
    }
}

// Read the same local account selection as the stats panel. No game capture for a clock reminder.
fn exhausted(config: &std::path::Path, day: &str) -> bool {
    use obsyc_storage::read_json;
    let Ok(Some(quota)) = read_json(&config.join("star-order-quota.json")) else {
        return false;
    };
    if quota["day"].as_str() != Some(day) {
        return false;
    }
    let active = |path: &str, key: &str| {
        read_json(&config.join(path)).ok().flatten().and_then(|v| {
            v[key]
                .as_str()
                .map(str::trim)
                .filter(|id| !id.is_empty() && *id != "default")
                .map(str::to_owned)
        })
    };
    let Some(account) = active("accounts/index.json", "active_game_account")
        .or_else(|| active("account_state.json", "current_uid"))
        .or_else(|| quota["lastAccount"].as_str().map(str::to_owned))
    else {
        return false;
    };
    let uid = account.strip_prefix("CN:").unwrap_or(&account);
    (6..=32).contains(&uid.len())
        && uid.bytes().all(|c| c.is_ascii_digit())
        && quota[format!("CN:{uid}")].as_bool() == Some(true)
}

pub(super) fn basic() -> Outcome {
    if obsyc_storage::get_app_data_dir().is_ok_and(|root| {
        let dir = root.join("config");
        let config = obsyc_storage::read_json(&dir.join("mxu-Obsyc.json")).ok().flatten();
        let server = config.as_ref().map(obsyc_config::game_server);
        let day = obsyc_game_time::game_day(chrono::Utc::now(), server);
        exhausted(&dir, &day)
    }) {
        Outcome::Quiet
    } else {
        Outcome::Basic
    }
}

struct Request(PathBuf);
impl Drop for Request {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
        let _ = std::fs::remove_file(self.0.with_extension("json"));
    }
}

pub(super) async fn query(hour: u64, minimum: u32) -> Outcome {
    let Ok(root) = obsyc_storage::get_app_data_dir() else {
        return Outcome::Quiet;
    };
    let dir = root.join("cache/star-orders");
    let owner = match std::fs::read_to_string(dir.join("patrol")) {
        Ok(owner) => owner,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return basic(),
        Err(_) => return Outcome::Quiet,
    };
    if owner.len() != 32 || !owner.bytes().all(|c| c.is_ascii_hexdigit()) {
        return Outcome::Quiet;
    }
    if !dir.join(format!("{owner}.live")).is_file() {
        return basic();
    }
    let request = Request(dir.join(&owner));
    let result = request.0.with_extension("json");
    let _ = std::fs::remove_file(&result);
    if std::fs::write(&request.0, hour.to_string()).is_err() {
        return Outcome::Quiet;
    }
    // Leave time to send the answer within the existing 60s subscription window.
    while now()
        .as_secs()
        .checked_sub(hour * HOUR)
        .is_some_and(|s| s < 54)
    {
        tokio::time::sleep(Duration::from_millis(400)).await;
        if std::fs::read_to_string(dir.join("patrol")).ok().as_ref() != Some(&owner) {
            break;
        }
        if let Ok(bytes) = std::fs::read(&result) {
            if let Ok(report) = serde_json::from_slice::<Report>(&bytes) {
                return report.filter(&owner, hour, minimum);
            }
            break;
        }
    }
    Outcome::Quiet
}

#[cfg(test)]
mod tests {
    use super::*;
    fn result(status: &str, remaining: u8) -> Report {
        Report {
            hour: 1,
            patrol: "pond".into(),
            status: status.into(),
            remaining: Some(remaining),
            orders: vec![
                Order {
                    price: 600,
                    fee: Some(15),
                    minutes: Some(50),
                    stock: None,
                    name: "鹤玉".into(),
                    dish: "接单后揭晓".into(),
                },
                Order {
                    price: 150,
                    fee: None,
                    minutes: None,
                    stock: Some(0),
                    name: "云果".into(),
                    dish: "海鲜粥".into(),
                },
            ],
        }
    }
    #[test]
    fn all_filtered_orders_are_retained_including_zero_stock() {
        let mut report = result("ok", 1);
        let cheap = report.orders[1].clone();
        report.orders.extend(vec![cheap; 12]);
        report.orders.reverse();
        let Outcome::Matched(quote) = report.filter("pond", 1, 150) else {
            panic!()
        };
        assert_eq!(quote.orders.len(), 14);
        assert_eq!(quote.orders[0].price, 600);
        assert_eq!(quote.orders[1].stock, Some(0));
    }
    #[test]
    fn clock_guard_observes_account_and_game_day() {
        let scratch = tempfile::tempdir().unwrap();
        let dir = scratch.path();
        std::fs::create_dir_all(dir.join("accounts")).unwrap();
        std::fs::write(
            dir.join("star-order-quota.json"),
            r#"{"day":"2026-12-21","lastAccount":"CN:123456","CN:123456":true}"#,
        )
        .unwrap();
        assert!(exhausted(dir, "2026-12-21"));
        assert!(!exhausted(dir, "2026-12-22"));
        for placeholder in ["", "default"] {
            std::fs::write(
                dir.join("accounts/index.json"),
                serde_json::json!({"active_game_account":placeholder}).to_string(),
            )
            .unwrap();
            assert!(exhausted(dir, "2026-12-21"));
        }
        std::fs::write(
            dir.join("account_state.json"),
            r#"{"current_uid":"CN:234567"}"#,
        )
        .unwrap();
        assert!(!exhausted(dir, "2026-12-21"));
        std::fs::write(
            dir.join("accounts/index.json"),
            r#"{"active_game_account":"CN:234567"}"#,
        )
        .unwrap();
        assert!(!exhausted(dir, "2026-12-21"));
    }
    #[test]
    fn only_accept_confirmed_quotes_for_this_patrol() {
        assert!(matches!(
            result("failed", 1).filter("pond", 1, 600),
            Outcome::Quiet
        ));
        assert!(matches!(
            result("partial", 1).filter("pond", 1, 600),
            Outcome::Matched(_)
        ));
        let Outcome::Matched(quote) = result("ok", 1).filter("pond", 1, 600) else {
            panic!()
        };
        assert_eq!(quote.orders.len(), 1);
        assert_eq!(quote.orders[0].dish, "接单后揭晓");
        assert!(matches!(
            result("none", 0).filter("pond", 1, 600),
            Outcome::Quiet
        ));
        assert!(matches!(
            result("ok", 1).filter("pond", 1, 800),
            Outcome::Quiet
        ));
        assert!(matches!(
            result("partial", 1).filter("pond", 1, 800),
            Outcome::Quiet
        ));
        assert!(matches!(
            result("ok", 1).filter("other", 1, 600),
            Outcome::Quiet
        ));
        assert!(matches!(
            result("ok", 1).filter("pond", 2, 600),
            Outcome::Quiet
        ));
    }
}

//! Local-time scheduling. A durable claim precedes dispatch, so a restart
//! never replays an already submitted minute, including a repeated DST hour.
pub(crate) mod deadline;

use chrono::{DateTime, Datelike, Local, NaiveDateTime, TimeDelta};
use obsyc_config::AppConfigState;
use serde_json::Value;
use std::{collections::BTreeMap, path::Path, sync::Arc};

/// One occurrence of the first enabled policy matching an instance.
#[derive(Clone, Debug, serde::Serialize)]
pub struct Trigger {
    /// Saved instance key.
    pub instance: Box<str>,
    /// Display label.
    pub policy: Box<str>,
    /// Local civil minute for user-facing reports.
    pub slot: Box<str>,
    /// Frozen local cutoff for this occurrence only.
    #[serde(skip)]
    pub deadline: Option<NaiveDateTime>,
}

fn matching<'a>(instance: &'a Value, day: u32, time: &str) -> Option<(&'a str, &'a Value)> {
    instance["schedulePolicies"]
        .as_array()?
        .iter()
        .find_map(|policy| {
            if policy["enabled"] == true
                && policy["weekdays"].as_array()?.iter().any(|v| v == day)
                && policy["times"].as_array()?.iter().any(|v| v == time)
            {
                Some((policy["name"].as_str()?, &policy["endTimes"][time]))
            } else {
                None
            }
        })
}

/// Resolve a launch target using the same preference order in either host.
pub fn startup(config: &Value, autostart: bool, requested: Option<&str>) -> Option<Box<str>> {
    let settings = &config["settings"];
    if !autostart && settings["autoRunOnLaunch"] != true {
        return None;
    }
    let instances = config["instances"].as_array()?;
    let named = if let Some(name) = requested {
        let mut matches = instances.iter().filter(|i| i["name"] == name);
        let first = matches.next();
        if matches.next().is_some() {
            // Neither tab order nor the saved fallback identifies the requested queue.
            log::warn!("Multiple instances match --instance. Skipping automatic startup.");
            return None;
        }
        first
    } else {
        None
    };
    let target = named.or_else(|| {
        instances
            .iter()
            .find(|i| i["id"] == settings["autoStartInstanceId"])
    })?;
    Some(target["id"].as_str()?.into())
}

/// A separate advisory lock survives atomic replacement of the journal.
/// Reject an unreadable journal instead of potentially executing twice.
fn claim(data: &Path, now: DateTime<Local>, due: &mut Vec<Trigger>) -> Result<(), String> {
    let dir = data.join("config");
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let lock = std::fs::File::options()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(dir.join("schedule.lock"))
        .map_err(|e| e.to_string())?;
    lock.try_lock().map_err(|e| e.to_string())?;
    let path = dir.join("schedule.json");
    let mut claims: BTreeMap<String, i64> = match std::fs::read(&path) {
        Ok(bytes) => serde_json::from_slice(&bytes).map_err(|e| e.to_string())?,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => BTreeMap::new(),
        Err(e) => return Err(e.to_string()),
    };
    claims.retain(|_, at| *at >= (now - TimeDelta::hours(48)).timestamp());
    due.retain(|trigger| {
        let key = format!("{}:{}", trigger.instance, trigger.slot);
        if claims.contains_key(&key) {
            return false;
        }
        claims.insert(key, now.timestamp());
        true
    });
    if !due.is_empty() {
        obsyc_storage::write_atomic(
            &path,
            serde_json::to_vec(&claims).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn due(config: &Value, now: DateTime<Local>) -> Vec<Trigger> {
    let time = now.format("%H:%M").to_string();
    let day = now.weekday().num_days_from_sunday();
    config["instances"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|instance| {
            let (policy, end) = matching(instance, day, &time)?;
            Some(Trigger {
                instance: instance["id"].as_str()?.into(),
                policy: policy.into(),
                deadline: end
                    .as_str()
                    .and_then(|s| deadline::resolve(now.naive_local(), s)),
                slot: now.format("%Y-%m-%d %H:%M").to_string().into(),
            })
        })
        .collect()
}

/// Only the current local minute is eligible. Never catch up stale actions after sleep.
pub async fn run(config: Arc<AppConfigState>, mut dispatch: impl FnMut(Trigger)) {
    let mut checked = None;
    loop {
        let now = Local::now();
        let snapshot = config.snapshot();
        let stamp = (now.timestamp().div_euclid(60), snapshot.revision);
        if checked != Some(stamp) {
            let mut ready = due(&snapshot.value, now);
            if ready.is_empty() {
                checked = Some(stamp);
            } else {
                match claim(config.data(), now, &mut ready) {
                    Ok(()) => {
                        checked = Some(stamp);
                        for trigger in ready {
                            dispatch(trigger);
                        }
                    }
                    Err(err) => log::error!("Schedule claim failed: {err}"),
                }
            }
        }
        tokio::time::sleep(std::time::Duration::from_secs(1)).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn startup_never_uses_tab_order_or_the_default_to_break_a_name_tie() {
        let mut config = json!({
            "settings": {"autoRunOnLaunch": true, "autoStartInstanceId": "b"},
            "instances": [
                {"id": "a", "name": "日常"},
                {"id": "b", "name": "日常"},
                {"id": "c", "name": "日常 2"}
            ]
        });
        for _ in 0..2 {
            assert_eq!(startup(&config, true, Some("日常")), None);
            assert_eq!(startup(&config, true, Some("日常 2")).as_deref(), Some("c"));
            assert_eq!(
                startup(&config, true, Some("missing")).as_deref(),
                Some("b")
            );
            assert_eq!(startup(&config, false, None).as_deref(), Some("b"));
            config["instances"].as_array_mut().unwrap().reverse();
        }
        config["settings"] = json!({});
        assert_eq!(startup(&config, true, Some("日常")), None);
        assert_eq!(startup(&config, false, None), None);
    }

    #[test]
    fn deadlines_follow_the_matched_start_and_survive_later_policy_edits() {
        use chrono::TimeZone;
        let midnight = Local.with_ymd_and_hms(2026, 12, 21, 0, 0, 45).unwrap();
        let mut config = json!({"instances":[{"id":"a","schedulePolicies":[{
            "name":"night", "enabled":true, "weekdays":[1],
            "times":["00:00","08:00","23:00"],
            "endTimes":{"00:00":"03:50","23:00":"01:00"}
        }]}]});
        let first = due(&config, midnight);
        let date = midnight.date_naive();
        assert_eq!(
            due(&config, midnight + TimeDelta::hours(8))[0].deadline,
            None
        );
        assert_eq!(
            due(&config, midnight + TimeDelta::hours(23))[0].deadline,
            date.succ_opt().unwrap().and_hms_opt(1, 0, 0)
        );
        let end = &mut config["instances"][0]["schedulePolicies"][0]["endTimes"]["00:00"];
        *end = json!("00:00");
        assert_eq!(due(&config, midnight)[0].deadline, None);
        config["instances"][0]["schedulePolicies"] = json!([]);
        assert!(due(&config, midnight).is_empty());
        assert_eq!(first[0].deadline, date.and_hms_opt(3, 50, 0));
    }

    #[test]
    fn first_policy_wins_across_restarts_and_expired_claims_are_pruned() {
        let now = DateTime::from_timestamp(1_800_000_000, 0).unwrap().with_timezone(&Local);
        let root = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
        let mut policy = json!({"enabled":true,"name":"first","weekdays":[now.weekday().num_days_from_sunday()],"times":[now.format("%H:%M").to_string()]});
        let first = policy.clone();
        policy["name"] = json!("second");
        let config = json!({"instances":[{"id":"a:b","schedulePolicies":[null,first,policy]}]});
        let mut candidates = due(&config, now);
        assert_eq!(candidates.len(), 1);
        assert_eq!(&*candidates[0].policy, "first");
        assert!(due(&config, now + TimeDelta::minutes(1)).is_empty());
        let mut retry = candidates.clone();
        claim(&root, now, &mut candidates).unwrap();
        claim(&root, now, &mut retry).unwrap();
        assert!(retry.is_empty());
        claim(&root, now + TimeDelta::hours(49), &mut candidates).unwrap();
        assert_eq!(candidates.len(), 1);
        std::fs::remove_dir_all(root).unwrap();
    }
}

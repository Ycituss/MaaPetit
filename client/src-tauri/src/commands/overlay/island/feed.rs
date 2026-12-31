//! One outstanding read per business host. The popup never waits for disk.
use super::super::fishing::FishingOverlayOptions;
use chrono::Utc;
use obsyc_island::data::{self, Selection};
use serde_json::Value;
use std::{
    sync::{
        atomic::{AtomicU64, Ordering},
        mpsc::{self, Receiver},
        Arc,
    },
    time::{Duration, Instant},
};

pub(crate) static REVISION: AtomicU64 = AtomicU64::new(0);

fn read(
    scene: &str,
    run: Option<&str>,
    task: Option<u64>,
    server: Option<&str>,
) -> Result<Value, String> {
    let day = obsyc_game_time::game_day(Utc::now(), server);
    if scene == "beachcombing" {
        let keys = obsyc_account::island_harvest_keys()?;
        let single = keys.len() == 1;
        for key in keys {
            let Ok(doc) = obsyc_account::build_harvest_stats_readonly(&key) else {
                continue;
            };
            let Some(id) = run else {
                return Ok(doc);
            };
            if data::owned_task(&doc["stats"]["kinds"]["shore"]["days"][&day], id, task)
                .is_some_and(|row| single || row["meta"]["obsyc_run_id"] == id)
            {
                return Ok(doc);
            }
        }
        return if run.is_some() {
            Ok(Value::Null)
        } else {
            Err("harvest ledger unavailable".into())
        };
    }
    let keys = obsyc_account::island_fishing_keys()?;
    // Only a single ledger can safely supply an untagged legacy session.
    let single = keys.len() == 1;
    for key in keys {
        let Ok(doc) = obsyc_account::build_fishing_stats_readonly(&key) else {
            continue;
        };
        let Some(id) = run else {
            return Ok(doc);
        };
        if data::owned_task(&doc["stats"]["days"][&day], id, task)
            .is_some_and(|row| single || row["meta"]["obsyc_run_id"] == id)
        {
            return Ok(doc);
        }
    }
    if run.is_some() {
        Ok(Value::Null)
    } else {
        Err("ledger unavailable".into())
    }
}
struct ResultFrame {
    epoch: u64,
    ledger: Arc<Value>,
    frame: Option<Value>,
    selection: Selection,
}
#[derive(Default)]
pub(in crate::commands::overlay) struct Feed {
    epoch: u64,
    scene: String,
    run: Option<String>,
    task: Option<u64>,
    day: String,
    active: bool,
    config: Option<Arc<Value>>,
    selection: Option<Selection>,
    last_read: Option<Instant>,
    hour: i64,
    revision: u64,
    ledger: Option<Arc<Value>>,
    frame: Option<Value>,
    pending: Option<Receiver<ResultFrame>>,
    telemetry: Option<Value>,
    sequence: u64,
    retry: Option<Instant>,
}
impl Feed {
    pub fn pending(&self) -> bool {
        self.pending.is_some()
    }
    pub fn clear(&mut self) {
        if self.config.is_some() {
            *self = Self {
                epoch: self.epoch.wrapping_add(1),
                pending: self.pending.take(),
                ..Default::default()
            };
        }
    }
    pub fn telemetry(&self) -> Option<&Value> {
        self.telemetry.as_ref()
    }
    fn settling(&self, o: &FishingOverlayOptions, same_source: bool) -> bool {
        same_source
            && !o.fishing_active
            && o.fishing_run_id.is_none()
            && self.run.is_some()
            && (self.active || self.retry.is_some() || self.pending.is_some())
    }
    pub fn update(
        &mut self,
        o: &FishingOverlayOptions,
        sel: Selection,
        config: &Value,
        config_changed: bool,
    ) -> Option<&Value> {
        let now = Instant::now();
        let scene = config["scene"].as_str().unwrap_or("fish");
        let day = obsyc_game_time::game_day(Utc::now(), o.game_server.as_deref());
        let same_source = self.scene == scene
            && self.day == day
            && self.config.as_ref().is_some_and(|c| {
                c["gameServer"].as_str() == o.game_server.as_deref()
                    && c["ownerInstance"] == config["ownerInstance"]
            });
        // Keep the just-finished owner only until the final delayed read has returned.
        let settling = self.settling(o, same_source);
        let (run, task) = if settling {
            (self.run.as_deref(), self.task)
        } else {
            (o.fishing_run_id.as_deref(), config["ownerTask"].as_u64())
        };
        let same_owner = same_source && self.run.as_deref() == run && self.task == task;
        let changed = !same_owner || self.active != o.fishing_active;
        if changed {
            let owner = run.map(str::to_owned);
            let retained = if same_owner { self.frame.take() } else { None };
            self.clear();
            self.scene = scene.to_owned();
            self.frame = retained;
            self.run = owner;
            self.task = task;
            self.day = day;
            self.active = o.fishing_active;
            self.sequence = super::super::debug::latest_island_state(None).0;
            if settling {
                self.retry = Some(now + Duration::from_millis(750))
            }
        }
        if changed || config_changed {
            let mut snapshot = config.clone();
            snapshot["gameServer"] = serde_json::json!(o.game_server);
            snapshot["ownerTask"] = serde_json::json!(self.task);
            if changed || self.config.as_deref() != Some(&snapshot) {
                self.epoch = self.epoch.wrapping_add(1);
                self.config = Some(Arc::new(snapshot));
                self.selection = None;
            }
        }
        let (seq, packet) = super::super::debug::latest_island_state(Some(self.sequence));
        if seq != self.sequence {
            self.sequence = seq;
            if self.active {
                if packet
                    .as_ref()
                    .is_none_or(|p| matches_owner(p, config["ownerInstance"].as_str(), self.task))
                {
                    self.telemetry = packet;
                }
            } else {
                self.telemetry = None;
            }
        } else if !self.active {
            self.telemetry = None;
        }
        if let Some(rx) = self.pending.as_ref() {
            match rx.try_recv() {
                Ok(r) => {
                    self.pending = None;
                    if r.epoch == self.epoch {
                        self.ledger = Some(r.ledger);
                        self.selection = Some(r.selection);
                        if sel == r.selection {
                            if r.frame.is_some() {
                                self.frame = r.frame
                            }
                        } else {
                            self.selection = None
                        }
                    }
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.pending = None;
                    self.last_read = None;
                }
                Err(mpsc::TryRecvError::Empty) => return self.frame.as_ref(),
            }
        }
        let revision = REVISION.load(Ordering::Acquire);
        let retry = self.retry.is_some_and(|t| t <= now);
        let hour = Utc::now().timestamp().div_euclid(3600);
        let refresh = hour != self.hour
            || retry
            || revision != self.revision
            || self.last_read.is_none_or(|at| {
                at.elapsed() >= Duration::from_secs(if self.active { 2 } else { 5 })
            });
        if refresh || self.selection != Some(sel) {
            let same = hour == self.hour && self.selection == Some(sel) && self.frame.is_some();
            let prev = self.ledger.clone();
            let scene = self.scene.clone();
            let run = self.run.clone();
            let active = self.active;
            let c = self.config.clone()?;
            let epoch = self.epoch;
            let (tx, rx) = mpsc::sync_channel(1);

            tauri::async_runtime::spawn_blocking(move || {
                let doc = if active && run.is_none() {
                    Some(Arc::new(Value::Null))
                } else if refresh {
                    read(&scene, run.as_deref(), task, c["gameServer"].as_str())
                        .map(Arc::new)
                        .ok()
                } else {
                    None
                };
                let unchanged = same && doc.as_ref().is_none_or(|d| Some(d) == prev.as_ref());
                let ledger = doc.or(prev).unwrap_or_default();
                let frame = (!unchanged).then(|| {
                    if scene == "beachcombing" {
                        data::project_beachcombing(
                            &ledger,
                            &c,
                            sel,
                            run.as_deref(),
                            active,
                            Utc::now(),
                        )
                    } else {
                        data::project(&ledger, &c, sel, run.as_deref(), active, Utc::now())
                    }
                });
                let _ = tx.send(ResultFrame {
                    epoch,
                    ledger,
                    frame,
                    selection: sel,
                });
            });
            self.pending = Some(rx);
            if refresh {
                self.hour = hour;
                self.revision = revision;
                self.last_read = Some(now);
                if retry {
                    self.retry = None
                }
            }
        }
        self.frame.as_ref()
    }
}

fn matches_owner(packet: &Value, instance: Option<&str>, task: Option<u64>) -> bool {
    !matches!((instance, packet["instance"].as_str()), (Some(a), Some(b)) if a != b)
        && !matches!((task, packet["task_id"].as_u64()), (Some(a), Some(b)) if a != b)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn changing_owners_discards_the_old_frame_even_with_a_read_in_flight() {
        for (run, instance, task) in [("b", "first", 1), ("a", "second", 1), ("a", "first", 2)] {
            let (_tx, rx) = mpsc::sync_channel(1);
            let mut feed = Feed {
                scene: "fish".into(),
                run: Some("a".into()),
                task: Some(1),
                day: obsyc_game_time::game_day(Utc::now(), None),
                active: true,
                config: Some(Arc::new(json!({"ownerInstance":"first"}))),
                frame: Some(json!({"values":["previous session"]})),
                pending: Some(rx),
                ..Default::default()
            };
            let o = FishingOverlayOptions {
                fishing_run_id: Some(run.into()),
                fishing_active: true,
                ..Default::default()
            };
            let c = json!({"scene":"fish", "ownerInstance":instance, "ownerTask":task});
            assert!(feed.update(&o, Selection::default(), &c, true).is_none());
            assert!(feed.epoch > 0 && feed.ledger.is_none());
        }
    }

    #[test]
    fn idle_owner_expires_after_final_read_or_source_change() {
        let c = json!({"scene":"fish", "ownerInstance":"first"});
        let mut feed = Feed {
            scene: "fish".into(),
            run: Some("ended".into()),
            task: Some(1),
            day: obsyc_game_time::game_day(Utc::now(), None),
            active: true,
            config: Some(Arc::new(c.clone())),
            frame: Some(json!({"values":["last catch"]})),
            ..Default::default()
        };
        let o = FishingOverlayOptions::default();
        let (_tx, rx) = mpsc::sync_channel(1);
        feed.pending = Some(rx);
        assert!(feed.update(&o, Selection::default(), &c, true).is_some());
        assert!(feed.retry.is_some());
        assert_eq!(feed.run.as_deref(), Some("ended"));
        assert!(!feed.settling(&o, false));
        feed.retry = None;
        assert!(feed.settling(&o, true));
        feed.pending = None;
        assert!(!feed.settling(&o, true));
    }

    #[test]
    fn ignores_telemetry_from_other_instances_or_tasks() {
        let packet = json!({"instance":"first", "task_id":3});
        assert!(matches_owner(&packet, Some("first"), Some(3)));
        assert!(!matches_owner(&packet, Some("second"), Some(3)));
        assert!(!matches_owner(&packet, Some("first"), Some(4)));
    }
}

//! Private Agent stdout protocol. The reservation owns identity and revision cursors;
//! neither stale pipe readers nor the incoming JSON can select another run.
use crate::events::{CoreEvent, EventBus, HarvestSessionData, HarvestSessionEvent};
use crate::island_trace::{self as trace, Source, Stage};
use serde::Deserialize;
use std::collections::VecDeque;
use std::sync::{Mutex, Weak};

const PREFIX: &str = "__OBSYC_HARVEST_SESSION_V1__";
const MAX_BYTES: usize = 2048;
const MAX_SESSIONS: usize = 128;
const JS_SAFE_INTEGER: u64 = (1 << 53) - 1;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Message {
    v: u8,
    event_id: String,
    kind: String,
    occurred_at: String,
    data: HarvestSessionData,
    #[serde(default)]
    timing: Option<trace::Timing>,
}

impl Message {
    fn valid(&self) -> bool {
        let data = &self.data;
        let Some((mode, suffix)) = data.session_id.split_once('-') else {
            return false;
        };
        let scene = match mode {
            "spot" | "assist" | "coastal" | "inland_lake" | "bazaar_bridge" | "six_ponds" => "fish",
            "insect" | "shore" => mode,
            _ => return false,
        };
        self.v == 1
            && self.kind == "harvest.session_committed"
            && data.scene == scene
            && suffix.len() == 10
            && suffix.bytes().all(|b| b.is_ascii_hexdigit())
            && (1..=JS_SAFE_INTEGER).contains(&data.revision)
            && self.event_id == format!("{}:{}", data.session_id, data.revision)
            && chrono::DateTime::parse_from_rfc3339(&self.occurred_at).is_ok()
            && data.day_key.len() == 10
            && chrono::NaiveDate::parse_from_str(&data.day_key, "%Y-%m-%d").is_ok()
            && data
                .account_ref
                .strip_prefix("acct-")
                .is_some_and(|s| s.len() == 16 && s.bytes().all(|b| b.is_ascii_hexdigit()))
            && matches!(
                (data.reason.as_str(), data.status.as_str()),
                ("catch" | "progress" | "upgrade" | "correction", "running")
                    | (
                        "finish" | "rollover" | "correction",
                        "completed" | "stopped" | "interrupted"
                    )
            )
            && data.stats.contains_key("catches")
            && data.stats.iter().all(|(key, &value)| {
                value <= JS_SAFE_INTEGER
                    && matches!(
                        key.as_str(),
                        "catches"
                            | "casts"
                            | "gold_catches"
                            | "purple_catches"
                            | "gold_rarity_catches"
                            | "radiant_catches"
                            | "new_catches"
                            | "unidentified_catches"
                            | "eats"
                            | "escaped"
                            | "timeouts"
                            | "red_pauses"
                            | "duration_secs"
                    )
            })
    }
}

pub(crate) struct Run {
    instance_id: String,
    run_id: String,
    key: uuid::Uuid,
    // None retires the run even if a pipe reader still holds an Arc.
    publication: Mutex<Option<Cursors>>,
}

#[derive(Default)]
struct Cursors {
    entries: VecDeque<(String, u64)>,
}

impl Run {
    pub(crate) fn new(instance: &str, run: &str) -> Self {
        Self {
            instance_id: instance.into(),
            run_id: run.into(),
            key: uuid::Uuid::new_v4(),
            publication: Mutex::new(Some(Cursors::default())),
        }
    }

    pub(crate) fn account_key(&self) -> String {
        self.key.simple().to_string()
    }

    pub(crate) fn retire(&self) {
        self.publication
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
    }
}

impl Cursors {
    fn accept(&mut self, data: &HarvestSessionData) -> Option<bool> {
        let key = format!(
            "{}:{}:{}:{}",
            data.account_ref, data.day_key, data.scene, data.session_id
        );
        let cursors = &mut self.entries;
        let previous = if let Some(index) = cursors.iter().position(|(k, _)| *k == key) {
            if cursors[index].1 >= data.revision {
                return None;
            }
            cursors.remove(index)?.1
        } else {
            if cursors.len() == MAX_SESSIONS {
                cursors.pop_front();
            }
            0
        };
        cursors.push_back((key, data.revision));
        // A first observation above 1 also needs an authoritative read.
        Some(data.revision > previous + 1)
    }
}

/// Return true for the whole reserved namespace, including invalid/future messages.
pub(crate) fn consume(line: &str, run: &Weak<Run>, bus: &EventBus) -> bool {
    if !line.starts_with("__OBSYC_HARVEST_SESSION_") {
        return false;
    }
    let received = trace::enabled().then(trace::now_us);
    let Some(raw) = line.strip_prefix(PREFIX).filter(|s| s.len() <= MAX_BYTES) else {
        return true;
    };
    let Some(run) = run.upgrade() else {
        return true;
    };
    let Ok(msg) = serde_json::from_str::<Message>(raw) else {
        return true;
    };
    if !msg.valid() {
        return true;
    }
    // Serialize the snapshot and its legacy hint as a pair with cursor changes
    // and retirement. This is a per-reservation lock, not the instances lock.
    let Ok(mut publication) = run.publication.lock() else {
        return true;
    };
    let Some(cursors) = publication.as_mut() else {
        return true;
    };
    let id = Some(msg.data.session_id.as_str());
    let revision = msg.data.revision;
    let Some(gap) = cursors.accept(&msg.data) else {
        trace::mark(Source::Host, Stage::Duplicate, id, revision, 0);
        return true;
    };
    if let Some(at) = received {
        trace::record(Source::Host, Stage::Receive, id, revision, at, msg.timing);
        if gap {
            trace::mark(Source::Host, Stage::Gap, id, revision, at);
        }
    }
    let journal = if msg.data.scene == "fish" {
        CoreEvent::FishingCommitHint {
            scope: format!(
                "{}:{}:{}:{}",
                run.run_id, msg.data.account_ref, msg.data.day_key, msg.data.session_id
            ),
        }
    } else {
        CoreEvent::HarvestStatsChanged
    };
    bus.emit(CoreEvent::HarvestSessionCommitted(Box::new(
        HarvestSessionEvent {
            instance_id: run.instance_id.clone(),
            run_id: run.run_id.clone(),
            gap,
            v: msg.v,
            event_id: msg.event_id,
            kind: msg.kind,
            occurred_at: msg.occurred_at,
            data: msg.data,
        },
    )));
    // Existing desktop and Web clients re-read their selected account, also on a gap.
    bus.emit(journal);
    drop(publication);
    true
}

/// Only the isolated benchmark can feed synthetic lines into this private reader.
#[cfg(feature = "island-replay")]
pub struct Replay(std::sync::Arc<Run>);

#[cfg(feature = "island-replay")]
impl Replay {
    pub fn new(instance: &str, run: &str) -> Self {
        Self(std::sync::Arc::new(Run::new(instance, run)))
    }
    pub fn feed(&self, line: &str, bus: &EventBus) {
        consume(line, &std::sync::Arc::downgrade(&self.0), bus);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::events::EventSink;
    use serde_json::{json, Value};
    use std::sync::Arc;

    fn fixture() -> Value {
        serde_json::from_str(include_str!(
            "../../../../../tests/fixtures/harvest_commit.json"
        ))
        .unwrap()
    }

    fn line(mut msg: Value, revision: u64) -> String {
        msg["data"]["revision"] = json!(revision);
        msg["event_id"] = json!(format!(
            "{}:{revision}",
            msg["data"]["session_id"].as_str().unwrap()
        ));
        format!("{PREFIX}{msg}")
    }

    #[derive(Default)]
    struct Sink(Mutex<Vec<Value>>);
    impl EventSink for Sink {
        fn emit(&self, event: &CoreEvent) -> bool {
            if let CoreEvent::HarvestSessionCommitted(payload) = event {
                self.0.lock().unwrap().push(json!(payload));
            }
            true
        }
    }

    #[test]
    fn six_pond_commits_emit_the_fish_snapshot_and_refresh_hint() {
        let run = Arc::new(Run::new("instance", "run"));
        let pipe = Arc::downgrade(&run);
        let bus = EventBus::new(8);
        let mut rx = bus.subscribe();
        let mut msg = fixture();
        msg["data"]["session_id"] = json!("six_ponds-0123456789");

        // A mismatched scene must not publish or advance the revision cursor.
        msg["data"]["scene"] = json!("shore");
        consume(&line(msg.clone(), 1), &pipe, &bus);
        assert!(rx.try_recv().is_err());
        msg["data"]["scene"] = json!("fish");
        let first = line(msg, 1);
        consume(&first, &pipe, &bus);
        let Ok(CoreEvent::HarvestSessionCommitted(event)) = rx.try_recv() else {
            panic!("missing six-pond harvest snapshot")
        };
        assert_eq!(event.data.session_id, "six_ponds-0123456789");
        assert_eq!(event.data.scene, "fish");
        assert_eq!(event.data.revision, 1);
        assert!(!event.gap);
        let Ok(CoreEvent::FishingCommitHint { scope }) = rx.try_recv() else {
            panic!("missing six-pond journal refresh")
        };
        assert_eq!(scope, format!("run:{}:{}:{}", event.data.account_ref, event.data.day_key, event.data.session_id));

        consume(&first, &pipe, &bus);
        assert!(rx.try_recv().is_err());
    }

    #[test]
    fn timing_is_private_and_cannot_inject_extra_fields() {
        let run = Arc::new(Run::new("instance", "run"));
        let bus = EventBus::new(8);
        let mut rx = bus.subscribe();
        let mut msg = fixture();
        msg["timing"] = json!({"recognition_us":10, "confirmed_us":20, "written_us":30, "sent_us":40});
        consume(&line(msg.clone(), 1), &Arc::downgrade(&run), &bus);
        let event = rx.try_recv().unwrap();
        let payload = json!(event.to_ws_event().unwrap());
        assert_eq!(payload["payload"]["data"]["revision"], 1);
        assert!(!payload.to_string().contains("timing"));
        rx.try_recv().unwrap();
        msg["timing"]["account_key"] = json!("not allowed");
        consume(&line(msg, 2), &Arc::downgrade(&run), &bus);
        assert!(rx.try_recv().is_err());
    }

    #[test]
    fn replay_filters_duplicate_and_late_versions_and_marks_gaps() {
        let run = Arc::new(Run::new("instance", "run"));
        let sink = Arc::new(Sink::default());
        let bus = EventBus::with_sink(16, sink.clone());
        let mut rx = bus.subscribe();
        let mut radiant = bus.agent_events();
        for version in [101, 102, 102, 104, 103] {
            assert!(consume(
                &line(fixture(), version),
                &Arc::downgrade(&run),
                &bus
            ));
        }
        for (idx, (revision, gap)) in [(101, true), (102, false), (104, true)]
            .into_iter()
            .enumerate()
        {
            let ws = json!(rx.try_recv().unwrap().to_ws_event().unwrap());
            assert_eq!(ws["type"], "harvest-session-committed");
            let payload = &ws["payload"];
            assert_eq!(payload, &sink.0.lock().unwrap()[idx]);
            assert_eq!(payload["instance_id"], "instance");
            assert_eq!(payload["run_id"], "run");
            assert_eq!(payload["gap"], gap);
            assert_eq!(payload["data"]["revision"], revision);
            assert_eq!(payload["data"]["stats"]["catches"], 3);
            let hint = rx.try_recv().unwrap();
            assert!(matches!(hint, CoreEvent::FishingCommitHint { .. }));
            assert_eq!(
                json!(hint.to_ws_event().unwrap()),
                json!({"type": "fishing-stats-changed"})
            );
        }
        assert!(rx.try_recv().is_err());
        assert!(radiant.try_recv().is_err());
    }

    #[test]
    fn streams_are_scoped_and_retired_pipes_cannot_publish() {
        let run = Arc::new(Run::new("instance", "run"));
        let pipe = Arc::downgrade(&run);
        let bus = EventBus::new(16);
        let mut rx = bus.subscribe();
        for scene in ["shore", "insect"] {
            let mut msg = fixture();
            msg["data"]["scene"] = json!(scene);
            msg["data"]["session_id"] = json!(format!("{scene}-0123456789"));
            for (field, value) in [
                ("reason", "catch"),
                ("account_ref", "acct-0123456789abcdef"),
                ("day_key", "2026-12-21"),
            ] {
                msg["data"][field] = json!(value);
                assert!(consume(&line(msg.clone(), 1), &pipe, &bus));
                let Ok(CoreEvent::HarvestSessionCommitted(event)) = rx.try_recv() else {
                    panic!("missing snapshot")
                };
                assert!(!event.gap);
                assert!(matches!(rx.try_recv(), Ok(CoreEvent::HarvestStatsChanged)));
            }
        }
        let reader = pipe.upgrade().unwrap();
        run.retire();
        drop(run);
        assert!(consume(&line(fixture(), 101), &pipe, &bus));
        drop(reader);
        assert!(consume(&line(fixture(), 102), &pipe, &bus));
        assert!(rx.try_recv().is_err());
        let next = Arc::new(Run::new("instance", "another"));
        let mut msg = fixture();
        msg["data"]["status"] = json!("stopped");
        msg["data"]["reason"] = json!("finish");
        consume(&line(msg, 1), &Arc::downgrade(&next), &bus);
        let Ok(CoreEvent::HarvestSessionCommitted(event)) = rx.try_recv() else {
            panic!("missing stop")
        };
        assert_eq!(event.run_id, "another");
    }

    #[test]
    fn concurrent_readers_cannot_overtake_a_blocked_publication() {
        use std::{sync::Barrier, thread};
        struct BlockingSink(Barrier);
        impl EventSink for BlockingSink {
            fn emit(&self, event: &CoreEvent) -> bool {
                if matches!(event, CoreEvent::HarvestSessionCommitted(e) if e.data.revision == 101)
                {
                    self.0.wait();
                    self.0.wait();
                }
                true
            }
        }
        let sink = Arc::new(BlockingSink(Barrier::new(2)));
        let bus = EventBus::with_sink(8, sink.clone());
        let mut rx = bus.subscribe();
        let run = Arc::new(Run::new("i", "r"));
        let pipe = Arc::downgrade(&run);
        thread::scope(|scope| {
            scope.spawn(|| consume(&line(fixture(), 101), &pipe, &bus));
            sink.0.wait();
            let serialized = run.publication.try_lock().is_err();
            scope.spawn(|| consume(&line(fixture(), 102), &pipe, &bus));
            sink.0.wait();
            assert!(serialized);
        });
        for revision in [101, 102] {
            let Ok(CoreEvent::HarvestSessionCommitted(e)) = rx.try_recv() else {
                panic!("missing commit")
            };
            assert_eq!(e.data.revision, revision);
            let hint = rx.try_recv().unwrap();
            assert!(matches!(hint, CoreEvent::FishingCommitHint { .. }));
            assert_eq!(
                json!(hint.to_ws_event().unwrap()),
                json!({"type": "fishing-stats-changed"})
            );
        }
    }

    #[test]
    fn malformed_private_lines_are_consumed_without_emission_or_cursor_changes() {
        let run = Arc::new(Run::new("i", "r"));
        let pipe = Arc::downgrade(&run);
        let bus = EventBus::new(32);
        let mut rx = bus.subscribe();
        assert!(!consume("ordinary output", &pipe, &bus));
        assert!(!consume("__OBSYC_EVENT_V1__{}", &pipe, &bus));
        assert!(consume("__OBSYC_HARVEST_SESSION_V2__bad", &pipe, &bus));
        assert!(consume(
            &format!("{PREFIX}{}", "x".repeat(MAX_BYTES + 1)),
            &pipe,
            &bus
        ));
        for (pointer, invalid) in [
            ("/v", json!(2)),
            ("/kind", json!("other")),
            ("/event_id", json!("other:1")),
            ("/occurred_at", json!("now")),
            ("/data/day_key", json!("2026-02-30")),
            ("/data/revision", json!(0)),
            ("/data/account_ref", json!("CN:invalid")),
            ("/data/scene", json!("shore")),
            ("/data/status", json!("completed")),
            ("/data/stats", json!({"catches": 1, "uid": 1})),
            ("/data/stats/catches", json!(-1)),
        ] {
            let mut msg = fixture();
            *msg.pointer_mut(pointer).unwrap() = invalid;
            assert!(consume(&format!("{PREFIX}{msg}"), &pipe, &bus));
        }
        let mut forged = fixture();
        forged["instance_id"] = json!("other");
        assert!(consume(&format!("{PREFIX}{forged}"), &pipe, &bus));
        assert!(rx.try_recv().is_err());
        assert!(run
            .publication
            .lock()
            .unwrap()
            .as_ref()
            .unwrap()
            .entries
            .is_empty());
    }
}

//! The task or explicit settings select the scene. Packets and ledger events
//! can only refresh that scene within the selected run and instance.
use super::super::fishing::FishingOverlayOptions;
use chrono::{DateTime, Utc};
use obsyc_game_time::game_day;
use obsyc_obsyc::{HarvestSessionEvent, EXPLORATION_INSTANCE_ID};
use serde_json::{json, Value};
use std::{
    collections::VecDeque,
    sync::{
        mpsc::{self, Receiver},
        Mutex,
    },
};

enum Event {
    Packet(Value),
    Commit(Box<HarvestSessionEvent>),
}
static QUEUE: Mutex<VecDeque<Event>> = Mutex::new(VecDeque::new());
fn enqueue(e: Event) {
    let mut q = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if q.len() >= 32 {
        q.pop_front();
    }
    q.push_back(e);
    drop(q);
    super::super::fishing::model::wake_harvest();
}
pub(crate) fn packet(value: Value) {
    enqueue(Event::Packet(value))
}
pub(crate) fn commit(event: &HarvestSessionEvent) {
    if matches!(event.data.scene.as_str(), "fish" | "insect" | "shore") {
        enqueue(Event::Commit(Box::new(event.clone())))
    }
}

#[derive(Clone, PartialEq, Eq)]
struct Target {
    run: String,
    day: String,
    scene: String,
    id: String,
    revision: u64,
}
type Reply = (Target, Result<Option<(String, Value)>, String>);
#[derive(Default)]
pub(in crate::commands::overlay) struct Resident {
    account: Option<String>,
    scene: String,
    instance: Option<String>,
    run: String,
    day: String,
    at: i64,
    current: Value,
    target: Option<Target>,
    history: VecDeque<(String, u64)>,
    pending: Option<Receiver<Reply>>,
    next: i64,
    derived: Option<FishingOverlayOptions>,
    dirty: bool,
}
impl Resident {
    pub fn standby(&self) -> bool {
        self.derived
            .as_ref()
            .is_some_and(|o| !o.visible && o.watch_harvest)
    }
    pub fn queued() -> bool {
        !QUEUE.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
    }
    fn show(&mut self, next: Value) {
        if next != self.current {
            self.current = next;
            self.dirty = true
        }
    }
    fn reset(&mut self) {
        self.target = None;
        self.show(Value::Null)
    }
    fn remember(&mut self, id: &str, revision: u64) {
        self.history.retain(|(name, _)| name != id);
        if self.history.len() >= 64 {
            self.history.pop_front();
        }
        self.history.push_back((id.into(), revision));
    }
    fn previous(&self, id: &str) -> u64 {
        self.history
            .iter()
            .find(|(name, _)| name == id)
            .map_or(0, |x| x.1)
    }
    fn packet(&mut self, v: Value, now: i64) {
        let Some(at) = v["at"].as_i64() else { return };
        if at <= self.at
            || at > now + 5_000_000
            || at <= now - 30_000_000
            || v.get("runId").is_some_and(|id| *id != self.run)
            || v.get("dayKey").is_some_and(|d| *d != self.day)
        {
            return;
        }
        let scene = match v["scene"].as_str() {
            Some("idle") => {
                self.at = at;
                self.reset();
                return;
            }
            Some("fish") => {
                self.at = at;
                self.target = None;
                self.show(json!({"scene":"fish"}));
                return;
            }
            Some(sc @ ("insect" | "shore")) => sc,
            _ => return,
        };
        if v["sessionId"]
            .as_str()
            .is_some_and(|id| self.previous(id) == u64::MAX)
        {
            return;
        }
        if v["caught"] == false {
            self.at = at;
            if self.current["scene"] == scene
                && v["sessionId"] != "empty"
                && (self.current["caught"] == true || self.target.is_some())
            {
                return;
            }
            self.target = None;
            self.show(json!({"scene":scene,"caught":false}));
            return;
        }
        if v["caught"] != true
            || v["name"].as_str().is_none_or(|x| x.chars().count() > 100)
            || [
                "catches",
                "species",
                "gold",
                "purple",
                "radiant",
                "discoveries",
            ]
            .iter()
            .any(|k| v[*k].as_u64().is_none())
            || v["top"].as_array().is_none_or(|r| {
                r.len() > 4
                    || r.iter().any(|x| {
                        x.as_array().is_none_or(|a| a.len() != 2)
                            || x[0].as_str().is_none_or(|s| s.chars().count() > 100)
                            || x[1].as_u64().is_none()
                    })
            })
        {
            return;
        }
        if let Some(rev) = v.get("revision") {
            let (Some(rev), Some(id)) = (rev.as_u64(), v["sessionId"].as_str()) else {
                return;
            };
            let previous = self.previous(id);
            let current = self.target.as_ref().is_some_and(|t| t.id == id && t.scene == scene);
            if rev == 0 || id.is_empty() || id.len() > 160 || rev < previous
                || (rev == previous && !current) {
                return;
            }
            self.remember(id, rev);
            self.target = Some(Target {
                run: self.run.clone(),
                day: self.day.clone(),
                scene: scene.into(),
                id: id.into(),
                revision: rev,
            });
            self.next = 0;
        } else {
            self.target = None
        }
        self.at = at;
        self.show(v)
    }
    fn committed(&mut self, e: &HarvestSessionEvent, now: i64) {
        let d = &e.data;
        if self.run.is_empty()
            || e.run_id != self.run
            || e.instance_id != self.instance.as_deref().unwrap_or(EXPLORATION_INSTANCE_ID)
            || d.day_key != self.day
            || !matches!(d.scene.as_str(), "fish" | "insect" | "shore")
        {
            return;
        }
        let same = self
            .target
            .as_ref()
            .is_some_and(|t| t.scene == d.scene && t.id == d.session_id);
        let previous = self.previous(&d.session_id);
        if d.revision < previous || (d.status == "running" && d.revision == previous) {
            return;
        }
        if d.status != "running" {
            self.remember(&d.session_id, u64::MAX);
            if same {
                self.reset()
            }
            return;
        }
        if d.reason != "catch" && !same {
            return;
        }
        let Ok(stamp) = DateTime::parse_from_rfc3339(&e.occurred_at) else {
            return;
        };
        let at = stamp.timestamp_micros();
        if at > now + 5_000_000
            || now - at >= 30_000_000
            || (d.reason == "catch"
                && (at < self.at - 1000 || (self.current.is_null() && at <= self.at)))
        {
            return;
        }
        if d.reason == "catch" {
            self.at = self.at.max(at)
        }
        self.remember(&d.session_id, d.revision);
        if d.scene == "fish" {
            self.target = None;
            self.show(json!({"scene":"fish"}));
            return;
        }
        if !same {
            self.show(json!({"scene":d.scene,"caught":false}))
        }
        self.target = Some(Target {
            run: self.run.clone(),
            day: self.day.clone(),
            scene: d.scene.clone(),
            id: d.session_id.clone(),
            revision: d.revision,
        });
        self.next = 0;
    }
    fn accept(&mut self, t: Target, row: Value) {
        if self.target.as_ref() != Some(&t) {
            return;
        }
        if row.is_null() {
            self.remember(&t.id, t.revision);
            self.reset();
            return;
        }
        if row["status"] != "running"
            && row["revision"].as_u64().unwrap_or(t.revision) >= t.revision
        {
            self.remember(&t.id, u64::MAX);
            self.reset();
            return;
        }
        let rev = row["revision"].as_u64().unwrap_or(0);
        if rev < t.revision {
            return;
        }
        let mut top: Vec<_> = row["species"]
            .as_object()
            .into_iter()
            .flatten()
            .map(|(k, v)| (k, v.as_u64().unwrap_or(0)))
            .collect();
        top.sort_by_key(|x| std::cmp::Reverse(x.1));
        let species = top.len();
        top.truncate(4);
        self.remember(&t.id, rev);
        self.show(json!({"scene":t.scene,"caught":true,"name":row["last_catch"]["name"].as_str().unwrap_or_default(),
 "catches":row["catches"].as_u64().unwrap_or(0),"species":species,"gold":row["gold_rarity_catches"].as_u64().unwrap_or(0),
 "purple":row["purple_catches"].as_u64().unwrap_or(0),"radiant":row["radiant_catches"].as_u64().unwrap_or(0),
 "discoveries":row["new_catches"].as_u64().unwrap_or(0),"top":top}));
        self.target = Some(Target { revision: rev, ..t });
    }
    fn expire(&mut self, now: i64) {
        if !self.current.is_null() && now - self.at >= 30_000_000 {
            self.reset()
        }
    }
    fn poll(&mut self, now: i64) {
        if let Some(rx) = self.pending.as_ref() {
            match rx.try_recv() {
                Ok((t, result)) => {
                    self.pending = None;
                    if self.target.as_ref() == Some(&t) {
                        match result {
                            Ok(Some((key, row))) => {
                                self.account = Some(key);
                                self.accept(t, row);
                            }
                            Ok(None) => {
                                self.account = None;
                                self.accept(t, Value::Null);
                            }
                            // A transient read failure does not mean the ledger was cleared.
                            Err(_) => {}
                        }
                    }
                }
                Err(mpsc::TryRecvError::Empty) => return,
                Err(mpsc::TryRecvError::Disconnected) => self.pending = None,
            }
        }
        if now >= self.next {
            if let Some(t) = self.target.clone() {
                let (tx, rx) = mpsc::sync_channel(1);
                self.pending = Some(rx);
                self.next = now + 2_000_000;
                let preferred = self.account.clone();
                tauri::async_runtime::spawn_blocking(move || {
                    let result = obsyc_account::island_harvest_session(
                        preferred.as_deref(),
                        &t.scene,
                        &t.day,
                        &t.run,
                        &t.id,
                    );
                    let _ = tx.send((t, result));
                });
            }
        }
    }
    fn consume(&mut self, event: Event, now: i64) {
        match event {
            // UDP is exclusively a resident-assist source, never a workflow source.
            Event::Packet(v)
                if self.instance.is_none()
                    && !self.run.is_empty()
                    && v["runId"] == self.run
                    && (self.scene == "auto" || v["scene"] == self.scene || v["scene"] == "idle") =>
            {
                self.packet(v, now)
            }
            Event::Commit(e)
                if (self.scene == "auto" || e.data.scene == self.scene)
                    && e.run_id == self.run
                    && self
                        .instance
                        .as_deref()
                        .map_or(e.instance_id == EXPLORATION_INSTANCE_ID, |id| e.instance_id == id) =>
            {
                self.committed(&e, now)
            }
            _ => {}
        }
    }

    pub fn update<'a>(
        &'a mut self,
        o: &'a FishingOverlayOptions,
        changed: bool,
    ) -> (&'a FishingOverlayOptions, bool) {
        let requested = o.island_scene.as_deref().unwrap_or("fish");
        let fixed_harvest = requested == "insect"
            || (requested == "shore"
                && o.native_summary
                    .as_ref()
                    .is_none_or(|c| c["scene"] != "beachcombing"));
        let listen = o.watch_harvest && !o.fishing_active && !o.preview;
        if !listen && !fixed_harvest {
            if self.derived.is_some() {
                *self = Self::default()
            }
            return (o, changed);
        }
        let now = Utc::now();
        let day = game_day(now, o.game_server.as_deref());
        let now = now.timestamp_micros();
        let run = if listen {
            o.fishing_run_id.as_deref().unwrap_or_default()
        } else {
            ""
        };
        if self.run != run
            || self.day != day
            || self.scene != requested
            || self.instance != o.harvest_instance
        {
            *self = Self {
                run: run.into(),
                scene: requested.into(),
                instance: o.harvest_instance.clone(),
                day,
                at: now - 5_000_000,
                dirty: true,
                ..Self::default()
            }
        }
        if listen {
            let events = std::mem::take(&mut *QUEUE.lock().unwrap_or_else(|e| e.into_inner()));
            for event in events {
                self.consume(event, now);
            }
            // A workflow can go minutes between catches. Its owner ends it explicitly.
            if self.instance.is_none() {
                self.expire(now);
            }
            self.poll(now);
        }
        let rebuild = changed || self.dirty;
        if rebuild {
            let mut derived = o.clone();
            let v = &self.current;
            derived.visible |= !v.is_null();
            derived.fishing_active = v["scene"] == "fish";
            if derived.fishing_active {
                if let Some(mut c) = o.native_summary.clone() {
                    c["scene"] = json!("fish");
                    derived.native_summary = Some(c);
                }
            } else {
                derived.fishing_run_id = None
            }
            let active_harvest = matches!(v["scene"].as_str(), Some("insect" | "shore"));
            if active_harvest || (fixed_harvest && derived.visible) {
                // Preview, always-on, and active harvest flows must never fall through to a fishing frame.
                let empty;
                let v = if active_harvest {
                    v
                } else {
                    empty = json!({"scene":requested,"caught":false,"waiting":true});
                    &empty
                };
                derived.harvest = Some(v.clone());
                if let Some(c) = o.native_summary.as_ref() {
                    derived.native_summary = Some(summary(v, c))
                }
            }
            self.derived = Some(derived);
            self.dirty = false;
        }
        (self.derived.as_ref().unwrap_or(o), rebuild)
    }
}
fn summary(v: &Value, c: &Value) -> Value {
    let scene = v["scene"].as_str().unwrap_or_default();
    let name = |x: &Value| {
        let raw = x.as_str().unwrap_or_default();
        c["names"][raw].as_str().unwrap_or(raw).to_owned()
    };
    let caught = v["caught"] == true;
    let waiting = v["waiting"] == true;
    let latest = if waiting {
        c["harvestBase"]["waiting"]
            .as_str()
            .unwrap_or("—")
            .to_owned()
    } else if caught {
        name(&v["name"])
    } else {
        c["attempt"].as_str().unwrap_or_default().into()
    };
    let rank: Vec<_> = v["top"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|x| name(&x[0]))
        .collect();
    let mut base = c["harvestBase"].clone();
    if waiting {
        base["attempt"] = json!(latest);
    }
    base["status"] = json!("");
    base["scene"] = json!(scene);
    base["session"] = json!(format!(
        "{} · {latest}",
        c[scene].as_str().unwrap_or_default()
    ));
    base["rankNames"] = json!(rank);
    if caught {
        base["status"] = json!(c["newCount"]
            .as_str()
            .unwrap_or_default()
            .replace("{{n}}", &v["discoveries"].to_string()))
    }
    base
}

#[cfg(test)]
mod tests {
    use super::*;
    use obsyc_obsyc::HarvestSessionData;
    // Each listening update drains the process-wide event queue.
    static QUEUE_TEST: Mutex<()> = Mutex::new(());
    const NOW: i64 = 1_800_000_000_000_000;
    fn fixture() -> Resident {
        Resident {
            run: "run".into(),
            day: "day".into(),
            ..Default::default()
        }
    }
    fn packet(at: i64, rev: u64) -> Value {
        json!({"scene":"shore","at":at,"caught":true,"name":"海星","catches":rev,"species":1,"top":[["海星",rev]],"gold":0,"purple":0,"radiant":0,"discoveries":0,"sessionId":"star","runId":"run","dayKey":"day","revision":rev})
    }
    fn commit(at: i64, rev: u64) -> HarvestSessionEvent {
        HarvestSessionEvent {
            run_id: "run".into(),
            gap: false,
            v: 1,
            event_id: format!("star:{rev}"),
            kind: "harvest".into(),
            occurred_at: DateTime::from_timestamp_micros(at).unwrap().to_rfc3339(),
            instance_id: EXPLORATION_INSTANCE_ID.into(),
            data: HarvestSessionData {
                account_ref: "opaque".into(),
                day_key: "day".into(),
                session_id: "star".into(),
                revision: rev,
                scene: "shore".into(),
                reason: "catch".into(),
                status: "running".into(),
                stats: Default::default(),
            },
        }
    }
    #[test]
    fn workflow_only_accepts_its_own_scene_run_and_instance() {
        let mut r = fixture();
        r.scene = "shore".into();
        r.instance = Some("flow".into());
        // UDP packets are resident-only and must be ignored when bound to a workflow instance.
        r.consume(Event::Packet(packet(NOW, 1)), NOW);
        assert!(r.current.is_null());
        let mut foreign_packet = packet(NOW, 1);
        foreign_packet["runId"] = json!("other");
        r.consume(Event::Packet(foreign_packet), NOW);
        let mut e = commit(NOW, 1);
        r.consume(Event::Commit(Box::new(e.clone())), NOW);
        assert!(r.current.is_null());
        e.instance_id = "flow".into();
        e.run_id = "other".into();
        r.consume(Event::Commit(Box::new(e.clone())), NOW);
        assert!(r.current.is_null());
        e.run_id = "run".into();
        r.consume(Event::Commit(Box::new(e)), NOW);
        assert_eq!(r.current["scene"], "shore");
        assert!(r.target.is_some());
    }

    #[test]
    fn auto_mode_switches_on_first_event_and_resets_for_next_scene() {
        let _guard = QUEUE_TEST.lock().unwrap_or_else(|e| e.into_inner());
        let mut r = Resident::default();
        let o = FishingOverlayOptions {
            island_scene: Some("auto".into()),
            watch_harvest: true,
            visible: false,
            fishing_run_id: Some("run-auto".into()),
            native_summary: Some(json!({"scene":"fish","harvestBase":{"waiting":"waiting"}})),
            ..Default::default()
        };
        let (v, _) = r.update(&o, true);
        assert!(!v.visible);
        assert!(v.harvest.is_none());
        assert!(r.standby());

        let now = Utc::now();
        let day = game_day(now, None);
        let ts = now.timestamp_micros();
        enqueue(Event::Packet(json!({
            "scene":"shore","at":ts,"caught":true,"name":"海星","catches":1,"species":1,
            "top":[["海星",1]],"gold":0,"purple":0,"radiant":0,"discoveries":1,
            "sessionId":"s1","runId":"run-auto","dayKey":day,"revision":1
        })));
        let (v, rebuilt) = r.update(&o, false);
        assert!(rebuilt);
        assert!(v.visible);
        assert_eq!(v.harvest.as_ref().unwrap()["scene"], "shore");
        assert_eq!(v.native_summary.as_ref().unwrap()["scene"], "shore");
        assert!(!r.standby());

        enqueue(Event::Packet(json!({
            "scene":"idle","at":ts + 1,"runId":"run-auto","dayKey":day
        })));
        let (v, rebuilt) = r.update(&o, false);
        assert!(rebuilt);
        assert!(!v.visible);
        assert!(v.harvest.is_none());
        assert_eq!(v.native_summary.as_ref().unwrap()["scene"], "fish");
        assert!(r.standby());
        assert_eq!(r.scene, "auto");

        enqueue(Event::Packet(json!({
            "scene":"insect","at":ts + 2,"caught":true,"name":"蝴蝶","catches":2,"species":1,
            "top":[["蝴蝶",2]],"gold":0,"purple":0,"radiant":0,"discoveries":0,
            "sessionId":"s2","runId":"run-auto","dayKey":day,"revision":1
        })));
        let (v, rebuilt) = r.update(&o, false);
        assert!(rebuilt);
        assert!(v.visible);
        assert_eq!(v.harvest.as_ref().unwrap()["scene"], "insect");
        assert_eq!(v.native_summary.as_ref().unwrap()["scene"], "insect");
    }

    #[test]
    fn fixed_scene_standby_waits_hidden_until_matching_event() {
        let _guard = QUEUE_TEST.lock().unwrap_or_else(|e| e.into_inner());
        let mut r = Resident::default();
        let o = FishingOverlayOptions {
            island_scene: Some("insect".into()),
            watch_harvest: true,
            visible: false,
            fishing_run_id: Some("run-fixed".into()),
            native_summary: Some(json!({"scene":"fish","harvestBase":{"waiting":"waiting"}})),
            ..Default::default()
        };
        let (v, _) = r.update(&o, true);
        assert!(!v.visible);
        assert!(v.harvest.is_none());
        assert!(r.standby());

        let now = Utc::now();
        let day = game_day(now, None);
        let ts = now.timestamp_micros();
        enqueue(Event::Packet(json!({
            "scene":"shore","at":ts,"caught":true,"name":"海星","catches":1,"species":1,
            "top":[["海星",1]],"gold":0,"purple":0,"radiant":0,"discoveries":0,
            "sessionId":"s-shore","runId":"run-fixed","dayKey":day,"revision":1
        })));
        let (v, rebuilt) = r.update(&o, false);
        assert!(!rebuilt);
        assert!(!v.visible);
        assert!(r.standby());

        enqueue(Event::Packet(json!({
            "scene":"insect","at":ts + 1,"caught":true,"name":"蝴蝶","catches":1,"species":1,
            "top":[["蝴蝶",1]],"gold":0,"purple":0,"radiant":0,"discoveries":0,
            "sessionId":"s-insect","runId":"run-fixed","dayKey":day,"revision":1
        })));
        let (v, rebuilt) = r.update(&o, false);
        assert!(rebuilt);
        assert!(v.visible);
        assert_eq!(v.native_summary.as_ref().unwrap()["scene"], "insect");
        assert!(!r.standby());
    }

    #[test]
    fn pinned_scene_rejects_other_activity_and_late_commits() {
        let mut r = fixture();
        r.scene = "insect".into();
        r.consume(
            Event::Packet(json!({"scene":"insect","caught":false,"runId":"run","at":NOW})),
            NOW,
        );
        r.consume(Event::Packet(packet(NOW + 1, 1)), NOW + 1);
        r.consume(Event::Commit(Box::new(commit(NOW + 2, 1))), NOW + 2);
        assert_eq!(r.current["scene"], "insect");
        assert!(r.target.is_none());
    }

    #[test]
    fn fixed_scene_preview_and_always_show_waiting_without_fish() {
        let mut r = Resident::default();
        for (scene, preview) in [("shore", true), ("insect", false)] {
            let o = FishingOverlayOptions {
                island_scene: Some(scene.into()),
                visible: true,
                preview,
                native_summary: Some(json!({"scene":"fish","harvestBase":{"waiting":"waiting"}})),
                ..Default::default()
            };
            let (v, _) = r.update(&o, true);
            assert_eq!(v.native_summary.as_ref().unwrap()["scene"], scene);
            assert_eq!(v.harvest.as_ref().unwrap()["waiting"], true);
            assert!(!v.fishing_active);
        }
    }

    #[test]
    fn malformed_late_and_foreign_packets_do_not_switch_scene() {
        let mut r = fixture();
        for field in [
            "runId",
            "dayKey",
            "name",
            "top",
            "catches",
            "gold",
            "purple",
            "discoveries",
            "species",
            "radiant",
        ] {
            let mut p = packet(NOW, 1);
            p[field] = Value::Null;
            r.packet(p, NOW);
            assert!(r.current.is_null(), "{field}");
        }
        r.packet(packet(NOW - 30_000_000, 1), NOW);
        r.packet(packet(NOW + 5_000_001, 1), NOW);
        assert!(r.current.is_null());
        r.packet(packet(NOW, 3), NOW);
        r.packet(packet(NOW + 1, 2), NOW);
        assert_eq!(r.current["catches"], 3);
        r.packet(json!({"scene":"shore","caught":false,"at":NOW+2}), NOW);
        assert_eq!(r.current["catches"], 3);
        r.packet(
            json!({"scene":"shore","caught":false,"at":NOW+3,"sessionId":"empty"}),
            NOW,
        );
        assert_eq!(r.current["caught"], false);
    }
    #[test]
    fn missing_ledger_clears_only_the_matching_card_and_account() {
        let mut r = fixture();
        r.committed(&commit(NOW, 2), NOW);
        r.account = Some("cached".into());
        r.next = NOW + 1;
        let target = r.target.clone().unwrap();
        let (tx, rx) = mpsc::sync_channel(1);
        r.pending = Some(rx);
        tx.send((
            Target {
                revision: 1,
                ..target.clone()
            },
            Ok(None),
        ))
        .unwrap();
        r.poll(NOW);
        assert_eq!(r.account.as_deref(), Some("cached"));
        assert!(!r.current.is_null());

        let (tx, rx) = mpsc::sync_channel(1);
        r.pending = Some(rx);
        tx.send((target, Ok(None))).unwrap();
        r.poll(NOW);
        assert!(r.target.is_none());
        assert!(r.account.is_none());
        assert!(r.current.is_null());
    }
    #[test]
    fn cleared_revision_cannot_be_replayed_but_a_new_catch_is_accepted() {
        let mut r = fixture();
        r.packet(packet(NOW, 3), NOW);
        r.accept(r.target.clone().unwrap(), Value::Null);
        r.packet(packet(NOW + 1, 3), NOW + 1);
        assert!(r.current.is_null());
        r.packet(packet(NOW + 2, 4), NOW + 2);
        assert_eq!(r.current["catches"], 4);
        r.packet(packet(NOW + 3, 4), NOW + 3);
        assert_eq!(r.at, NOW + 3);
    }

    #[test]
    fn recovery_cannot_steal_new_scene_or_revive_idle() {
        let mut r = fixture();
        r.committed(&commit(NOW, 2), NOW);
        let old = r.target.clone().unwrap();
        assert_eq!(r.current["caught"], false);
        r.packet(json!({"scene":"insect","at":NOW+2,"caught":false}), NOW);
        r.accept(old, json!({"revision":2,"status":"running","catches":10}));
        assert_eq!(r.current["scene"], "insect");
        r.packet(json!({"scene":"idle","at":NOW+3}), NOW);
        r.committed(&commit(NOW, 3), NOW);
        assert!(r.current.is_null());
    }
    #[test]
    fn correction_does_not_extend_lifetime_and_stop_clears() {
        let mut r = fixture();
        r.packet(packet(NOW, 1), NOW);
        let mut event = commit(NOW + 1000, 2);
        event.data.reason = "correction".into();
        r.committed(&event, NOW + 1000);
        assert_eq!(r.at, NOW);
        r.accept(
            r.target.clone().unwrap(),
            json!({"status":"running","revision":2,"catches":2,"species":{"海星":1,"贝壳":2}}),
        );
        assert_eq!(r.current["catches"], 2);
        assert_eq!(r.current["top"][0][0], "贝壳");
        let mut stop = commit(NOW + 2000, 3);
        stop.data.status = "finished".into();
        r.committed(&stop, NOW + 2000);
        assert!(r.current.is_null());
        assert!(r.target.is_none());
        r.packet(packet(NOW + 3000, 3), NOW + 3000);
        assert!(r.current.is_null());
    }
    #[test]
    fn handles_same_millisecond_without_lowering_watermark() {
        let mut r = fixture();
        r.packet(json!({"at":NOW+999,"scene":"fish"}), NOW);
        r.committed(&commit(NOW, 1), NOW);
        assert_eq!(r.at, NOW + 999);
        assert_eq!(r.current["scene"], "shore");
        r.accept(r.target.clone().unwrap(), Value::Null);
        assert!(r.target.is_none());
        assert!(r.current.is_null());
    }
    #[test]
    fn closed_and_expired_snapshots_stop_recovery() {
        let mut r = fixture();
        r.packet(packet(NOW, 3), NOW);
        r.accept(
            r.target.clone().unwrap(),
            json!({"status":"finished","revision":4}),
        );
        assert!(r.current.is_null());
        r.packet(packet(NOW + 1, 5), NOW + 1);
        assert!(r.current.is_null());
        assert_eq!(r.previous("star"), u64::MAX);
        r.packet(json!({"scene":"insect","caught":false,"at":NOW+1}), NOW + 1);
        assert!(!r.current.is_null());
        r.expire(NOW + 30_000_001);
        assert!(r.current.is_null());
        assert!(r.target.is_none());
    }
}

#[test]
fn attempt_is_a_complete_capsule() {
    let config = json!({"attempt":"attempt","harvestBase":{"width":484,"height":115,"theme":"dark","opacity":0.9,"today":false,"locked":false,"show_dot":false,"danger":false,"version":"","delta":"","labels":["","","",""],"values":["","","",""],"detail":"","progress":0,"accent":0}});
    for scene in ["shore", "insect"] {
        let v = summary(&json!({"scene":scene,"caught":false}), &config);
        let frame: obsyc_island::Capsule = serde_json::from_value(v).unwrap();
        assert_eq!(frame.status, "");
        assert!(frame.session.contains("attempt"));
    }
}

//! Final reports are built from native task statuses, never from callback arrival order.
use crate::{
    automatic_targets::{notification, Plan},
    delivery_history::Source,
    history::{Outcome, Record, Trigger},
    report::{ReportOutcome, RunReport},
};
use obsyc_config::{AppConfigState, FishingScene};
use obsyc_obsyc::TaskStatus;
use serde_json::Value;

mod automatic;
pub(super) use automatic::AutomaticDelivery;
#[cfg(test)]
pub(super) use automatic::dispatch;

struct FishingEvidence {
    run: String,
    tasks: Vec<i64>,
}

#[derive(Clone, Copy)]
enum Report {
    Final(Outcome),
    Progress(FishingScene),
    TreeChopping,
}

/// No paths, arguments, arbitrary user labels, or raw native errors in outbound reports.
pub(super) struct Summary {
    report: Option<RunReport>,
    result: Report,
    trigger: Trigger,
    run_id: Option<uuid::Uuid>,
    fishing: Option<FishingEvidence>,
}

impl Summary {
    pub(super) fn final_run(
        record: &Record,
        submitted: Option<&obsyc_obsyc::SubmittedJobs>,
    ) -> Self {
        Self::summarize(record, |id| submitted.and_then(|jobs| jobs.lookup(id)))
    }

    fn summarize(
        record: &Record,
        lookup: impl Fn(i64) -> Option<(usize, Option<obsyc_obsyc::BuiltinTask>)>,
    ) -> Self {
        use crate::report::ReportJob;
        let outcome = match record.outcome {
            Outcome::Completed => Some(ReportOutcome::Completed),
            Outcome::Failed => Some(ReportOutcome::Failed),
            Outcome::Stopped => Some(ReportOutcome::Stopped),
            Outcome::Rejected => Some(ReportOutcome::Rejected),
            Outcome::Skipped => None,
        };
        let report = outcome.map(|outcome| {
            let mut succeeded = Vec::new();
            let mut failed = Vec::new();
            for (index, (id, status)) in record.tasks.iter().enumerate() {
                let (position, task) = lookup(*id).unwrap_or((index + 1, None));
                match status {
                    TaskStatus::Succeeded => succeeded.push(ReportJob::new(position, task)),
                    TaskStatus::Failed => failed.push(ReportJob::new(position, task)),
                    _ => (),
                }
            }
            RunReport::new(
                outcome,
                record.run.trigger,
                record.run.started_at,
                record.finished_at,
            )
            .with_jobs(record.expected, succeeded, failed)
        });
        Self {
            report,
            result: Report::Final(record.outcome),
            trigger: record.run.trigger,
            run_id: uuid::Uuid::parse_str(record.run.id()).ok(),
            fishing: None,
        }
    }
}

impl Summary {
    pub(super) fn tree_progress(
        run: &crate::history::Run,
        minutes: u64,
        count: Option<obsyc_obsyc::TreeCount>,
    ) -> Self {
        Self {
            report: Some(RunReport::new(
                ReportOutcome::TreeChopping(minutes, count),
                run.trigger,
                0,
                0,
            )),
            result: Report::TreeChopping,
            trigger: run.trigger,
            run_id: uuid::Uuid::parse_str(run.id()).ok(),
            fishing: None,
        }
    }

    /// A progress timer belongs to one running fishing task.
    pub(super) fn progress(
        mode: FishingScene,
        start: i64,
        run: &crate::history::Run,
        task: Option<i64>,
    ) -> Self {
        Self {
            report: Some(RunReport::new(
                match mode {
                    FishingScene::Coast => ReportOutcome::Coastal,
                    FishingScene::Pond => ReportOutcome::InlandLake,
                    FishingScene::Bazaar => ReportOutcome::BazaarBridge,
                    FishingScene::SixPond => ReportOutcome::SixPond,
                },
                run.trigger,
                start,
                chrono::Utc::now().timestamp_millis(),
            )),
            result: Report::Progress(mode),
            trigger: run.trigger,
            run_id: uuid::Uuid::parse_str(run.id()).ok(),
            fishing: task.map(|task| FishingEvidence {
                run: run.id().into(),
                tasks: vec![task],
            }),
        }
    }

    pub(super) fn final_fishing_evidence(
        &mut self,
        record: &Record,
        evidence: &crate::history::RunEvidence,
    ) {
        self.fishing = None;
        if !evidence.fishing_complete
            || evidence.expected != evidence.tasks.len() + evidence.unsubmitted_on_stop
            || evidence.fishing_tasks.is_empty()
        {
            return;
        }

        // A stopped queue retains Pending jobs, which never opened a journal.
        // Keep failed jobs in scope and reject missing or ambiguous native evidence.
        let statuses: std::collections::HashMap<_, _> =
            evidence.tasks.iter().map(|(id, status)| (*id, status)).collect();
        if statuses.len() != evidence.tasks.len() {
            return;
        }
        let mut tasks = Vec::new();
        for id in &evidence.fishing_tasks {
            match statuses.get(id) {
                Some(TaskStatus::Pending) if record.outcome == Outcome::Stopped => continue,
                Some(TaskStatus::Failed | TaskStatus::Succeeded) => tasks.push(*id),
                _ => return,
            }
        }
        if !tasks.is_empty() {
            self.fishing = Some(FishingEvidence {
                run: record.run.id().into(),
                tasks,
            });
        }
    }

    async fn fishing_stats(
        &self,
        root: &std::path::Path,
        delivery: &Value,
    ) -> Option<obsyc_account::FishingReportStats> {
        if delivery["includeFishingStats"] == false {
            return None;
        }
        let evidence = self.fishing.as_ref()?;
        let mode = match self.result {
            Report::Progress(mode) => Some(mode.journal()),
            Report::Final(_) | Report::TreeChopping => None,
        };
        obsyc_account::fishing_report_stats(root, &evidence.run, &evidence.tasks, mode).await
    }

    pub(super) fn plan(&self, config: &AppConfigState) -> Option<Plan> {
        if matches!(self.result, Report::Final(Outcome::Skipped)) {
            return None;
        }
        self.report.as_ref()?;
        Plan::capture(config, &config.snapshot(), self.preference())
    }

    fn preference(&self) -> Option<&'static str> {
        match self.result {
            Report::Progress(_) | Report::TreeChopping => None,
            Report::Final(Outcome::Completed) => Some("sendWhenComplete"),
            Report::Final(Outcome::Stopped) => Some("sendWhenStopped"),
            Report::Final(Outcome::Failed | Outcome::Rejected) => Some("sendWhenError"),
            Report::Final(Outcome::Skipped) => None,
        }
    }

    fn source(&self) -> Source {
        match self.result {
            Report::Final(Outcome::Completed) => Source::Completed,
            Report::Final(Outcome::Stopped) => Source::Stopped,
            Report::Final(Outcome::Rejected)
                if matches!(self.trigger, Trigger::Schedule | Trigger::Startup) =>
            {
                Source::StartFailed
            }
            Report::Final(_) => Source::Failed,
            Report::Progress(_) => Source::FishingProgress,
            Report::TreeChopping => Source::TreeChoppingProgress,
        }
    }

    pub(super) async fn send(self, config: &AppConfigState, plan: Plan) {
        self.send_if_current(config, plan, |_| true).await;
    }

    pub(super) async fn send_if_current(
        self,
        config: &AppConfigState,
        plan: Plan,
        current: impl Fn(&obsyc_config::Snapshot) -> bool + Send + Sync + 'static,
    ) {
        self.send_using(config, plan, current, Self::fishing_stats)
            .await;
    }

    async fn send_using(
        self,
        config: &AppConfigState,
        plan: Plan,
        is_current: impl Fn(&obsyc_config::Snapshot) -> bool + Send + Sync + 'static,
        load: impl AsyncFnOnce(
            &Self,
            &std::path::Path,
            &Value,
        ) -> Option<obsyc_account::FishingReportStats>,
    ) {
        let Some(report) = self.report.as_ref() else {
            return;
        };
        let stats = async {
            let snapshot = config.snapshot();
            match self.result {
                Report::TreeChopping => None,
                _ => load(&self, config.data(), &notification(&snapshot)["delivery"]).await,
            }
        };
        AutomaticDelivery::new(plan, self.source(), self.run_id)
            .submit(config, is_current, stats, |stats, snapshot, markdown| {
                let delivery = &notification(snapshot)["delivery"];
                report.render_delivery(
                    &chrono::Local,
                    snapshot.value["settings"]["language"].as_str(),
                    delivery["detailLevel"] != "compact",
                    delivery["includeFishingStats"] != false,
                    stats.as_ref(),
                    markdown,
                )
            })
            .await;
    }
}

#[derive(Default)]
struct Catches(std::collections::VecDeque<(String, String)>);

/// Resident assist keeps local history but never sends external notifications.
pub(super) fn external_notifications(id: &str) -> bool {
    id != obsyc_obsyc::EXPLORATION_INSTANCE_ID
}

impl Catches {
    fn message(
        &mut self,
        settings: &Value,
        event: obsyc_obsyc::AgentEventPayload,
    ) -> Option<(String, String)> {
        let mode = event.data.mode.as_str();
        if !external_notifications(&event.instance_id)
            || event.kind != "fishing.radiant_catch"
            || !matches!(mode, "coastal" | "inland_lake")
        {
            return None;
        }
        let key = (event.instance_id, event.event_id);
        if self.0.contains(&key) {
            return None;
        }
        if self.0.len() == 128 {
            self.0.pop_front();
        }
        self.0.push_back(key);
        let (title, fallback, coastal_place, pond_place, six_place) = match settings["language"].as_str() {
            Some("en-US") => (
                "Radiant Catch",
                "Radiant fish",
                "Coastal Patrol",
                "Pond Auto-Fishing",
                "Six-Pond Fishing",
            ),
            Some("zh-TW") => ("煥彩魚獲", "煥彩魚", "海岸巡邏", "魚塘自動釣魚", "雙排六池釣魚"),
            Some("ja-JP") => ("輝く魚獲", "輝く魚", "海岸巡回", "池の自動釣り", "2列6池の自動釣り"),
            Some("ko-KR") => (
                "빛나는 어획",
                "빛나는 물고기",
                "해안 순찰",
                "연못 자동 낚시",
                "두 줄 연못 6개 자동 낚시",
            ),
            Some("vi-VN") => (
                "Cá Rực Rỡ",
                "Cá Rực Rỡ",
                "Tuần tra bờ biển",
                "Tự động câu cá ở ao",
                "Câu cá ở hai hàng sáu ao",
            ),
            _ => ("焕彩鱼获", "焕彩鱼", "海岸巡逻", "鱼塘自动钓鱼", "双排六池钓鱼"),
        };
        let place = match (mode, event.data.route.as_deref()) {
            ("inland_lake", Some("six_ponds")) => six_place,
            ("inland_lake", _) => pond_place,
            _ => coastal_place,
        };
        // Agent text also enters Markdown and webhook templates.
        let fish = event
            .data
            .fish_name
            .as_deref()
            .map(str::trim)
            .filter(|s| {
                !s.is_empty() && s.chars().all(|c| c.is_alphanumeric() || " -·".contains(c))
            })
            .unwrap_or(fallback);
        Some((format!("✨ {title} ✨"), format!("{fish} · {place}")))
    }
}

pub(super) async fn radiant(
    config: &AppConfigState,
    events: &mut tokio::sync::broadcast::Receiver<obsyc_obsyc::AgentEventPayload>,
) {
    let (tx, rx) = tokio::sync::mpsc::channel(32);
    tokio::join!(collect_catches(config, events, tx), deliver_catches(config, rx));
}

struct PendingCatch {
    plan: Plan,
    title: String,
    body: String,
}

async fn collect_catches(
    config: &AppConfigState,
    events: &mut tokio::sync::broadcast::Receiver<obsyc_obsyc::AgentEventPayload>,
    queue: tokio::sync::mpsc::Sender<PendingCatch>,
) -> u64 {
    use tokio::sync::mpsc::error::TrySendError;
    let mut dropped = 0;
    use tokio::sync::broadcast::error::RecvError;
    let mut catches = Catches::default();
    loop {
        let event = match events.recv().await {
            Ok(event) => event,
            Err(RecvError::Closed) => return dropped,
            Err(RecvError::Lagged(count)) => {
                log::warn!("Missed {count} agent notifications");
                continue;
            }
        };
        let snapshot = config.snapshot();
        let settings = &snapshot.value["settings"];
        let Some((title, body)) = catches.message(settings, event) else {
            continue;
        };
        if let Some(plan) = Plan::capture(config, &snapshot, Some("sendOnRadiantCatch")) {
            match queue.try_send(PendingCatch { plan, title, body }) {
                Ok(()) => {}
                Err(TrySendError::Closed(_)) => return dropped,
                Err(TrySendError::Full(_)) => {
                    dropped += 1;
                    log::warn!("Radiant catch queue full, dropped total={dropped}");
                }
            }
        }
    }
}

async fn deliver_catches(
    config: &AppConfigState,
    mut queue: tokio::sync::mpsc::Receiver<PendingCatch>,
) {
    while let Some(PendingCatch { plan, title, body }) = queue.recv().await {
        AutomaticDelivery::new(plan, Source::RadiantCatch, None)
            .submit(
                config,
                |_| true,
                std::future::ready((title, body)),
                |(title, body), _, markdown| {
                    // Radiant titles already carry their own decoration.
                    let qq = markdown.then(|| obsyc_notification::report_markdown(&title, &body));
                    (title, body, qq)
                },
            )
            .await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::history::{Run, Trigger};
    use serde_json::json;

    #[tokio::test]
    async fn headless_catches_deduplicate() {
        use obsyc_obsyc::{AgentEventPayload, CoreEvent, EventBus, RadiantCatchData};
        let bus = EventBus::new(1);
        let mut events = bus.agent_events();
        let event = AgentEventPayload {
            v: 1,
            event_id: "catch-1".into(),
            instance_id: "one".into(),
            kind: "fishing.radiant_catch".into(),
            occurred_at: "now".into(),
            data: RadiantCatchData {
                route: None,
                mode: "coastal".into(),
                fish_name: Some("青鱼".into()),
                cast_index: Some(3),
            },
        };
        let mut assist = event.clone();
        assist.instance_id = obsyc_obsyc::EXPLORATION_INSTANCE_ID.into();
        assert!(Catches::default().message(&json!({}), assist).is_none());
        bus.emit(CoreEvent::AgentEvent(event.clone()));
        bus.emit(CoreEvent::FishingStatsChanged);
        let mut catches = Catches::default();
        let settings = json!({"language":"en-US"});
        assert_eq!(
            catches.message(&settings, events.try_recv().unwrap()),
            Some(("✨ Radiant Catch ✨".into(), "青鱼 · Coastal Patrol".into()))
        );
        assert!(catches.message(&settings, event).is_none());
    }

    #[test]
    fn inland_lake_radiant_messages_use_pond_place_by_language() {
        use obsyc_obsyc::{AgentEventPayload, RadiantCatchData};
        let mut catches = Catches::default();
        let cases = [
            ("en-US", "✨ Radiant Catch ✨", "鲤鱼 · Pond Auto-Fishing"),
            ("zh-TW", "✨ 煥彩魚獲 ✨", "鲤鱼 · 魚塘自動釣魚"),
            ("ja-JP", "✨ 輝く魚獲 ✨", "鲤鱼 · 池の自動釣り"),
            ("ko-KR", "✨ 빛나는 어획 ✨", "鲤鱼 · 연못 자동 낚시"),
            ("vi-VN", "✨ Cá Rực Rỡ ✨", "鲤鱼 · Tự động câu cá ở ao"),
            ("zh-CN", "✨ 焕彩鱼获 ✨", "鲤鱼 · 鱼塘自动钓鱼"),
            ("unknown", "✨ 焕彩鱼获 ✨", "鲤鱼 · 鱼塘自动钓鱼"),
        ];
        for (index, (language, title, body)) in cases.into_iter().enumerate() {
            let event = AgentEventPayload {
                v: 1,
                event_id: format!("inland-{index}"),
                instance_id: "one".into(),
                kind: "fishing.radiant_catch".into(),
                occurred_at: "now".into(),
                data: RadiantCatchData {
                    route: None,
                    mode: "inland_lake".into(),
                    fish_name: Some("鲤鱼".into()),
                    cast_index: Some(4),
                },
            };
            assert_eq!(
                catches.message(&json!({ "language": language }), event),
                Some((title.into(), body.into()))
            );
        }
        let unknown_mode = AgentEventPayload {
            v: 1,
            event_id: "bad-mode".into(),
            instance_id: "one".into(),
            kind: "fishing.radiant_catch".into(),
            occurred_at: "now".into(),
            data: RadiantCatchData {
                route: None,
                mode: "spot".into(),
                fish_name: Some("鲤鱼".into()),
                cast_index: Some(4),
            },
        };
        assert!(catches
            .message(&json!({ "language": "zh-CN" }), unknown_mode)
            .is_none());
    }

    #[test]
    fn six_pond_radiant_messages_use_localized_route_and_keep_other_places() {
        use obsyc_obsyc::{AgentEventPayload, RadiantCatchData};
        for (language, mode, route, place) in [
            ("zh-CN", "inland_lake", "six_ponds", "双排六池钓鱼"),
            ("zh-TW", "inland_lake", "six_ponds", "雙排六池釣魚"),
            ("en-US", "inland_lake", "six_ponds", "Six-Pond Fishing"),
            ("ja-JP", "inland_lake", "six_ponds", "2列6池の自動釣り"),
            ("ko-KR", "inland_lake", "six_ponds", "두 줄 연못 6개 자동 낚시"),
            ("vi-VN", "inland_lake", "six_ponds", "Câu cá ở hai hàng sáu ao"),
            ("zh-CN", "inland_lake", "future_route", "鱼塘自动钓鱼"),
            ("zh-CN", "coastal", "six_ponds", "海岸巡逻"),
        ] {
            let event = AgentEventPayload {
                v: 1,
                event_id: "six-1".into(),
                instance_id: "one".into(),
                kind: "fishing.radiant_catch".into(),
                occurred_at: "now".into(),
                data: RadiantCatchData {
                    mode: mode.into(),
                    route: Some(route.into()),
                    fish_name: Some("鲤鱼".into()),
                    cast_index: Some(4),
                },
            };
            let (_, body) = Catches::default()
                .message(&json!({ "language": language }), event)
                .expect("valid catch");
            assert_eq!(body, format!("鲤鱼 · {place}"));
        }
    }

    #[test]
    fn radiant_messages_fall_back_when_fish_name_is_missing() {
        use obsyc_obsyc::{AgentEventPayload, RadiantCatchData};
        let mut catches = Catches::default();
        let cases = [
            (
                "en-US",
                "coastal",
                "✨ Radiant Catch ✨",
                "Radiant fish · Coastal Patrol",
            ),
            (
                "en-US",
                "inland_lake",
                "✨ Radiant Catch ✨",
                "Radiant fish · Pond Auto-Fishing",
            ),
            (
                "zh-TW",
                "inland_lake",
                "✨ 煥彩魚獲 ✨",
                "煥彩魚 · 魚塘自動釣魚",
            ),
            (
                "ja-JP",
                "inland_lake",
                "✨ 輝く魚獲 ✨",
                "輝く魚 · 池の自動釣り",
            ),
            (
                "ko-KR",
                "inland_lake",
                "✨ 빛나는 어획 ✨",
                "빛나는 물고기 · 연못 자동 낚시",
            ),
            (
                "vi-VN",
                "inland_lake",
                "✨ Cá Rực Rỡ ✨",
                "Cá Rực Rỡ · Tự động câu cá ở ao",
            ),
            (
                "zh-CN",
                "inland_lake",
                "✨ 焕彩鱼获 ✨",
                "焕彩鱼 · 鱼塘自动钓鱼",
            ),
            ("unknown", "coastal", "✨ 焕彩鱼获 ✨", "焕彩鱼 · 海岸巡逻"),
        ];
        for (index, (language, mode, title, body)) in cases.into_iter().enumerate() {
            let event = AgentEventPayload {
                v: 1,
                event_id: format!("missing-name-{index}"),
                instance_id: "one".into(),
                kind: "fishing.radiant_catch".into(),
                occurred_at: "now".into(),
                data: RadiantCatchData {
                    route: None,
                    mode: mode.into(),
                    fish_name: None,
                    cast_index: Some(1),
                },
            };
            assert_eq!(
                catches.message(&json!({ "language": language }), event),
                Some((title.into(), body.into()))
            );
        }
    }

    #[test]
    fn inland_lake_catches_deduplicate_by_instance_and_event_id() {
        use obsyc_obsyc::{AgentEventPayload, RadiantCatchData};
        let mut catches = Catches::default();
        let settings = json!({"language":"zh-CN"});
        let event = AgentEventPayload {
            v: 1,
            event_id: "inland-dup".into(),
            instance_id: "one".into(),
            kind: "fishing.radiant_catch".into(),
            occurred_at: "now".into(),
            data: RadiantCatchData {
                route: None,
                mode: "inland_lake".into(),
                fish_name: Some("鲤鱼".into()),
                cast_index: Some(4),
            },
        };
        assert_eq!(
            catches.message(&settings, event.clone()),
            Some(("✨ 焕彩鱼获 ✨".into(), "鲤鱼 · 鱼塘自动钓鱼".into()))
        );
        assert!(catches.message(&settings, event.clone()).is_none());
        let mut next_cast = event;
        next_cast.event_id = "inland-dup-2".into();
        assert_eq!(
            catches.message(&settings, next_cast),
            Some(("✨ 焕彩鱼获 ✨".into(), "鲤鱼 · 鱼塘自动钓鱼".into()))
        );
    }

    #[tokio::test]
    async fn radiant_delivery_reaches_only_the_enabled_local_webhook() {
        use axum::{routing::post, Json, Router};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/", listener.local_addr().unwrap());
        let (tx, mut rx) = tokio::sync::mpsc::channel(2);
        let router = Router::new().route(
            "/",
            post(move |Json(message): Json<Value>| async move {
                tx.send(message).await.unwrap();
            }),
        );
        let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
        let section = json!({"delivery":{"enable":true},"configs":[
            {"type":"customWebhook","id":"disabled","enabled":false,"url":url,"body":r#"{"text":"disabled"}"#},
            {"type":"customWebhook","id":"channel","url":url,"body":r#"{"title":"{title}","text":"{content}"}"#}
        ]});
        use obsyc_obsyc::{AgentEventPayload, CoreEvent, EventBus, RadiantCatchData};
        let root = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
        let config = AppConfigState::open(&root, &root);
        config
            .commit(
                0,
                json!({
                    "version":"1.0","instances":[],
                    "settings":{"externalNotification":section},
                }),
            )
            .unwrap();
        crate::automatic_targets::approve_local_receivers(&config);
        let bus = EventBus::new(1);
        let mut events = bus.agent_events();
        bus.emit(CoreEvent::AgentEvent(AgentEventPayload {
            v: 1,
            event_id: "catch".into(),
            instance_id: "one".into(),
            kind: "fishing.radiant_catch".into(),
            occurred_at: "now".into(),
            data: RadiantCatchData {
                route: None,
                mode: "coastal".into(),
                fish_name: Some("青鱼".into()),
                cast_index: Some(3),
            },
        }));
        drop(bus);
        radiant(&config, &mut events).await;
        drop(config);
        std::fs::remove_dir_all(root).unwrap();
        server.abort();
        assert_eq!(
            rx.try_recv().unwrap(),
            json!({"title":"✨ 焕彩鱼获 ✨","text":"青鱼 · 海岸巡逻"})
        );
        assert!(rx.try_recv().is_err());
    }

    #[tokio::test]
    async fn radiant_delivers_inland_lake_once_and_respects_switch_off() {
        use axum::{routing::post, Json, Router};
        use obsyc_obsyc::{AgentEventPayload, CoreEvent, EventBus, RadiantCatchData};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/", listener.local_addr().unwrap());
        let (tx, mut rx) = tokio::sync::mpsc::channel(4);
        let router = Router::new().route(
            "/",
            post(move |Json(message): Json<Value>| async move {
                tx.send(message).await.unwrap();
            }),
        );
        let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
        let root = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
        let config = AppConfigState::open(&root, &root);
        let commit = |send_catch: bool| {
            config
                .commit(
                    config.snapshot().revision,
                    json!({
                        "version":"1.0","instances":[],
                        "settings":{
                            "language":"zh-CN",
                            "externalNotification":{
                                "delivery":{"enable":true,"sendOnRadiantCatch":send_catch},
                                "configs":[{"type":"customWebhook","id":"channel","url":url,
                                    "body":r#"{"title":"{title}","text":"{content}"}"#}]
                            }
                        },
                    }),
                )
                .unwrap();
        };
        let event = AgentEventPayload {
            v: 1,
            event_id: "inland-delivery".into(),
            instance_id: "one".into(),
            kind: "fishing.radiant_catch".into(),
            occurred_at: "now".into(),
            data: RadiantCatchData {
                route: None,
                mode: "inland_lake".into(),
                fish_name: Some("鲤鱼".into()),
                cast_index: Some(4),
            },
        };
        let emit = || {
            let bus = EventBus::new(1);
            let events = bus.agent_events();
            bus.emit(CoreEvent::AgentEvent(event.clone()));
            bus.emit(CoreEvent::AgentEvent(event.clone()));
            drop(bus);
            events
        };

        commit(true);
        crate::automatic_targets::approve_local_receivers(&config);
        let mut events = emit();
        radiant(&config, &mut events).await;
        assert_eq!(
            rx.try_recv().unwrap(),
            json!({"title":"✨ 焕彩鱼获 ✨","text":"鲤鱼 · 鱼塘自动钓鱼"})
        );
        assert!(rx.try_recv().is_err());

        // Stall the consumer until after the original channel has been replaced.
        let (queue, pending) = tokio::sync::mpsc::channel(1);
        let bus = EventBus::new(8);
        let mut events = bus.agent_events();
        let mut second = event.clone();
        second.event_id = "second".into();
        for item in [event.clone(), event.clone(), second] {
            bus.emit(CoreEvent::AgentEvent(item));
        }
        drop(bus);
        assert_eq!(collect_catches(&config, &mut events, queue).await, 1);
        let snapshot = config.snapshot();
        let mut next = snapshot.value.as_ref().clone();
        next["settings"]["externalNotification"]["configs"][0] = json!({
            "type":"customWebhook", "id":"replacement", "url":url, "body":"{}"
        });
        config.commit(snapshot.revision, next).unwrap();
        deliver_catches(&config, pending).await;
        assert!(rx.try_recv().is_err());

        commit(false);
        let mut events = emit();
        radiant(&config, &mut events).await;
        assert!(rx.try_recv().is_err());

        drop(config);
        std::fs::remove_dir_all(root).unwrap();
        server.abort();
    }

    #[tokio::test]
    async fn named_failures_send_once_per_run_in_both_layouts() {
        use axum::{routing::post, Json, Router};
        use obsyc_obsyc::BuiltinTask;
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/", listener.local_addr().unwrap());
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let router = Router::new().route(
            "/",
            post(move |Json(message): Json<Value>| async move {
                tx.send(message).await.unwrap();
            }),
        );
        let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
        let root = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
        let config = AppConfigState::open(&root, &root);
        let mut record = Run::new("private-instance", Trigger::Manual).finish(Err(Outcome::Failed));
        record.expected = 8;
        record.tasks = [91, 23, 32, 9, 4, 2, 1]
            .map(|id| (id, TaskStatus::Failed))
            .into();
        // Position 1 was never admitted. Only submitted identities can supply a name.
        let lookup = |id| match id {
            91 => Some((2, BuiltinTask::named("claim_mail"))),
            23 => Some((3, BuiltinTask::named("claim_mail"))),
            32 => Some((4, None)),
            9 => Some((5, BuiltinTask::named("tree_chopping"))),
            4 => Some((6, None)),
            _ => None,
        };
        for detail in ["compact", "detailed"] {
            config.commit(config.snapshot().revision,json!({"version":"1.0","instances":[],"settings":{
                "language":"zh-CN","externalNotification":{"delivery":{"enable":true,"sendWhenError":true,"detailLevel":detail},
                "configs":[42,"bad",[],null,{"type":"customWebhook","id":"local","url":url,"body":r#"{"text":"{content}"}"#}]}
            }})).unwrap();
            crate::automatic_targets::approve_local_receivers(&config);
            let summary = Summary::summarize(&record, lookup);
            let plan = summary.plan(&config).unwrap();
            summary.send(&config, plan).await;
            let payload = rx.try_recv().unwrap();
            let body = payload["text"].as_str().unwrap();
            assert!(
                body.contains(
                    "#2 领取飞件箱、#3 领取飞件箱、#4、#5 自动砍树、#6（另 2 项）"
                ),
                "{body}"
            );
            assert!(!body.contains("private-instance"));
            assert!(rx.try_recv().is_err());
        }
        record.outcome = Outcome::Stopped;
        let stopped = Summary::summarize(&record, lookup);
        assert!(stopped.plan(&config).is_none());
        assert!(stopped
            .report
            .unwrap()
            .render(&chrono::Utc, Some("en-US"), true, false, None)
            .1
            .contains("#5 Auto Tree Chopping"));
        record.outcome = Outcome::Rejected;
        assert!(!Summary::summarize(&record, lookup)
            .report
            .unwrap()
            .render(&chrono::Utc, None, true, false, None)
            .1
            .contains("#2"));
        server.abort();
        drop(config);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn named_successes_preserve_builtin_labels_and_fallback_positions() {
        use obsyc_obsyc::BuiltinTask;
        let mut record = Run::new("private-instance", Trigger::Manual).finish(Err(Outcome::Stopped));
        record.expected = 3;
        record.tasks = [
            (101, TaskStatus::Succeeded),
            (102, TaskStatus::Succeeded),
            (103, TaskStatus::Failed),
        ]
        .into();
        let lookup = |id| match id {
            101 => Some((1, BuiltinTask::named("fishing_coastal"))),
            102 => Some((2, None)),
            103 => Some((3, BuiltinTask::named("claim_mail"))),
            _ => None,
        };
        let report = Summary::summarize(&record, lookup).report.unwrap();
        for detailed in [false, true] {
            let (_, zh) = report.render(&chrono::Utc, Some("zh-CN"), detailed, false, None);
            assert!(zh.contains("#1 海岸巡逻自动钓鱼、#2"), "{zh}");
            assert!(zh.contains("#3 领取飞件箱"), "{zh}");
            assert!(!zh.contains("private-instance"), "{zh}");
            let (_, en) = report.render(&chrono::Utc, Some("en-US"), detailed, false, None);
            assert!(en.contains("#1 Coastal Patrol Auto-Fishing, #2"), "{en}");
            assert!(en.contains("#3 Claim Mailbox"), "{en}");
        }
    }

    #[test]
    fn stopped_and_rejected_runs_use_distinct_preferences() {
        for outcome in [
            Outcome::Completed,
            Outcome::Stopped,
            Outcome::Failed,
            Outcome::Rejected,
        ] {
            let record = Run::new("one", Trigger::Manual).finish(Err(outcome));
            let report = Summary::final_run(&record, None);
            let enabled = |delivery| {
                crate::automatic_targets::allows(&json!({"delivery":delivery}), report.preference())
            };
            assert!(!enabled(json!({"enable":false})));
            assert_eq!(
                enabled(
                    json!({"enable":true,"sendWhenComplete":false,"sendWhenError":false,"sendWhenStopped":true})
                ),
                outcome == Outcome::Stopped
            );
            assert_eq!(
                enabled(json!({"enable":true,"sendWhenComplete":true,"sendWhenError":false})),
                outcome == Outcome::Completed
            );
            assert_eq!(
                enabled(json!({"enable":true,"sendWhenComplete":false,"sendWhenError":true})),
                matches!(outcome, Outcome::Failed | Outcome::Rejected)
            );
        }
    }

    #[test]
    fn bazaar_interval_is_opt_in_and_bounded() {
        let mut task = json!({"taskName":"fishing_bazaar_bridge","optionValues":{}});
        assert!(obsyc_config::progress_interval(&task).is_none());
        task["optionValues"]["BazaarFishing_IntervalNotify"]["value"] = json!(true);
        assert_eq!(
            obsyc_config::progress_interval(&task),
            Some((
                obsyc_config::ProgressKind::Fishing(FishingScene::Bazaar),
                std::time::Duration::from_secs(1800)
            ))
        );
        for input in [
            json!("0"),
            json!("10000"),
            json!("1.5"),
            json!(" 30"),
            json!(30),
            Value::Null,
        ] {
            task["optionValues"]["BazaarFishing_IntervalMinutes"]["values"]["minutes"] = input;
            assert!(obsyc_config::progress_interval(&task).is_none());
        }
        for minutes in [1, 9999] {
            task["optionValues"]["BazaarFishing_IntervalMinutes"]["values"]["minutes"] =
                json!(minutes.to_string());
            assert_eq!(
                obsyc_config::progress_interval(&task),
                Some((
                    obsyc_config::ProgressKind::Fishing(FishingScene::Bazaar),
                    std::time::Duration::from_secs(60 * minutes)
                ))
            );
        }
        task["optionValues"]["BazaarFishing_IntervalNotify"]["value"] = json!(false);
        assert!(obsyc_config::progress_interval(&task).is_none());
    }

    #[tokio::test]
    async fn stopped_run_counts_only_started_fishing_across_game_days() {
        use crate::history::RunEvidence;

        let root = tempfile::tempdir().unwrap();
        let ledger = root.path().join("config/fishing_stats");
        std::fs::create_dir_all(&ledger).unwrap();
        std::fs::File::create(ledger.join("store.lock")).unwrap();
        // A manual stop can leave the active job Succeeded and the rest Pending.
        let mut evidence = RunEvidence {
            tasks: vec![(1, TaskStatus::Succeeded)],
            expected: 9,
            fishing_tasks: (1..=9).collect(),
            fishing_complete: true,
            stopped: true,
            ..Default::default()
        };
        evidence.tasks.extend((2..=9).map(|id| (id, TaskStatus::Pending)));
        let record = Run::new("six", Trigger::Manual).finish(Ok(&evidence));
        let row = |id: &str, status: &str, casts: u64, catches: u64| {
            json!({
                "session_id":id, "mode":"six_ponds", "status":status,
                "casts":casts, "catches":catches,
                "meta":{"obsyc_run_id":record.run.id(), "obsyc_task_id":1}
            })
        };
        std::fs::write(
            ledger.join("default.json"),
            json!({"schema_version":1, "days":{
                "2026-12-29":{"sessions":[row("first", "completed", 517, 498)]},
                "2026-12-30":{"sessions":[row("second", "stopped", 2569, 2473)]}
            }}).to_string(),
        )
        .unwrap();
        let mut summary = Summary::final_run(&record, Some(&evidence.submitted));
        summary.final_fishing_evidence(&record, &evidence);
        let stats = summary.fishing_stats(root.path(), &json!({})).await.unwrap();
        assert_eq!(stats.sessions(), 2);
        assert_eq!(stats.counts(), (3086, 2971));
        let (title, body, markdown) = summary.report.as_ref().unwrap().render_delivery(
            &chrono::Utc, Some("zh-CN"), true, true, Some(&stats), true,
        );
        assert!(title.contains("已停止"), "{title}");
        assert!(body.contains("渔获 2971 / 抛竿 3086"), "{body}");
        let qq = markdown.unwrap();
        assert!(qq.contains("**渔获 2971** / 抛竿 3086"), "{qq}");
    }

    #[tokio::test]
    async fn continuation_reports_keep_previous_catches_only_for_proven_pre_post_cancellation() {
        use crate::history::RunEvidence;
        use obsyc_obsyc::SubmissionError::{CancelledBeforePost, Failed};

        let root = tempfile::tempdir().unwrap();
        let ledger = root.path().join("config/fishing_stats");
        std::fs::create_dir_all(&ledger).unwrap();
        std::fs::File::create(ledger.join("store.lock")).unwrap();
        for (error, stop, outcome, keep) in [
            (CancelledBeforePost, true, Outcome::Stopped, true),
            (Failed("native post failed".into()), false, Outcome::Failed, false),
            (Failed("native post failed".into()), true, Outcome::Stopped, false),
            (Failed("MXU_PRE_ACTION_CANCELLED".into()), true, Outcome::Stopped, false),
        ] {
            let mut evidence = RunEvidence {
                tasks: vec![(7, TaskStatus::Succeeded)],
                expected: 1,
                fishing_tasks: vec![7],
                fishing_complete: true,
                ..Default::default()
            };
            evidence.record_submission_error(2, &error, stop);
            let record = Run::new("six", Trigger::Manual).finish(Ok(&evidence));
            assert_eq!(record.outcome, outcome);
            assert_eq!(record.expected, 3);
            std::fs::write(
                ledger.join("default.json"),
                json!({"schema_version":1, "days":{"today":{"sessions":[{
                    "session_id":"six", "mode":"six_ponds", "status":"completed",
                    "casts":14, "catches":12, "meta":{"obsyc_run_id":record.run.id(), "obsyc_task_id":7}
                }]}}}).to_string(),
            )
            .unwrap();
            let mut summary = Summary::final_run(&record, None);
            summary.final_fishing_evidence(&record, &evidence);
            let stats = summary.fishing_stats(root.path(), &json!({})).await;
            assert_eq!(stats.as_ref().map(|s| s.counts()), keep.then_some((14, 12)));
            let (_, body, markdown) = summary.report.as_ref().unwrap().render_delivery(
                &chrono::Utc, Some("zh-CN"), true, true, stats.as_ref(), true,
            );
            assert_eq!(body.contains("渔获 12 / 抛竿 14"), keep);
            assert_eq!(markdown.unwrap().contains("**渔获 12** / 抛竿 14"), keep);
        }
    }

    #[test]
    fn stopped_report_only_exempts_proven_unstarted_jobs() {
        use crate::history::RunEvidence;
        let mut evidence = RunEvidence {
            tasks: vec![(1, TaskStatus::Succeeded), (2, TaskStatus::Pending)],
            expected: 2,
            fishing_tasks: vec![1, 2],
            fishing_complete: true,
            stopped: true,
            ..Default::default()
        };
        let selected = |jobs: &RunEvidence| {
            let record = Run::new("six", Trigger::Manual).finish(Ok(jobs));
            let mut summary = Summary::final_run(&record, Some(&jobs.submitted));
            summary.final_fishing_evidence(&record, jobs);
            summary.fishing.map(|scope| scope.tasks)
        };
        // Continuations cancelled before submission cannot have a journal.
        evidence.skip_continuations(3);
        assert_eq!(selected(&evidence), Some(vec![1]));
        evidence.tasks[0].1 = TaskStatus::Pending;
        assert_eq!(selected(&evidence), None);
        evidence.tasks[0].1 = TaskStatus::Succeeded;
        evidence.tasks[1].1 = TaskStatus::Failed;
        assert_eq!(selected(&evidence), Some(vec![1, 2]));
        evidence.tasks[1].1 = TaskStatus::Running;
        assert_eq!(selected(&evidence), None);
        evidence.tasks[1].1 = TaskStatus::Pending;
        evidence.fishing_complete = false;
        assert_eq!(selected(&evidence), None);
        evidence.fishing_complete = true;
        evidence.expected += 1; // a failed native submission, not a skipped continuation
        assert_eq!(selected(&evidence), None);
        evidence.expected -= 1;
        evidence.fishing_tasks.push(77);
        assert_eq!(selected(&evidence), None);
        evidence.fishing_tasks.pop();
        evidence.tasks[1].0 = 1;
        assert_eq!(selected(&evidence), None);
    }

    #[tokio::test]
    async fn final_reports_count_owned_six_pond_sessions_and_require_complete_records() {
        use crate::history::RunEvidence;

        let root = tempfile::tempdir().unwrap();
        let ledger = root.path().join("config/fishing_stats");
        std::fs::create_dir_all(&ledger).unwrap();
        std::fs::File::create(ledger.join("store.lock")).unwrap();
        for (status, mixed, outcome) in [
            ("completed", false, Outcome::Completed),
            ("completed", true, Outcome::Completed),
            ("stopped", true, Outcome::Stopped),
            ("interrupted", true, Outcome::Failed),
        ] {
            let run = Run::new("six", Trigger::Manual);
            let mut evidence = RunEvidence {
                tasks: vec![(7, TaskStatus::Succeeded), (8, TaskStatus::Succeeded)],
                fishing_tasks: vec![7],
                fishing_complete: true,
                stopped: outcome == Outcome::Stopped,
                failed: outcome == Outcome::Failed,
                ..Default::default()
            };
            // Job 8 tested the route only. It has no ledger row.
            if mixed {
                evidence.tasks.push((9, TaskStatus::Succeeded));
                evidence.fishing_tasks.push(9);
            }
            evidence.expected = evidence.tasks.len();
            let record = run.finish(Ok(&evidence));
            assert_eq!(record.outcome, outcome);
            let row = |id: &str, task: i64, mode: &str, owner: &str, status: &str, caught: u64| {
                json!({
                    "session_id":id, "mode":mode, "status":status,
                    "casts":caught + 1, "catches":caught,
                    "meta":{"obsyc_run_id":owner, "obsyc_task_id":task}
                })
            };
            let rows = [
                row("six", 7, "six_ponds", record.run.id(), status, 24),
                row("pond", 9, "inland_lake", record.run.id(), "completed", 8),
                row("old", 7, "six_ponds", "prior-run", "completed", 99),
            ];
            std::fs::write(
                ledger.join("default.json"),
                json!({"schema_version":1, "days":{"today":{"sessions":rows}}}).to_string(),
            )
            .unwrap();
            let mut summary = Summary::final_run(&record, Some(&evidence.submitted));
            summary.final_fishing_evidence(&record, &evidence);
            let stats = summary.fishing_stats(root.path(), &json!({})).await.unwrap();
            let expected = if mixed { (34, 32) } else { (25, 24) };
            assert_eq!(stats.counts(), expected);
            assert_eq!(stats.sessions(), evidence.fishing_tasks.len());
            let (_, body) = summary.report.as_ref().unwrap().render(
                &chrono::Utc, Some("zh-CN"), true, true, Some(&stats),
            );
            assert!(body.contains(&format!("渔获 {} / 抛竿 {}", expected.1, expected.0)), "{body}");
            assert!(summary
                .fishing_stats(root.path(), &json!({"includeFishingStats":false}))
                .await
                .is_none());

            // A real fishing task with no record must not yield a partial total.
            evidence.fishing_tasks.push(8);
            summary.final_fishing_evidence(&record, &evidence);
            assert!(summary.fishing_stats(root.path(), &json!({})).await.is_none());
        }
    }

    #[tokio::test]
    async fn final_webhook_uses_owned_counts_and_still_sends_without_statistics() {
        use axum::{routing::post, Json, Router};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/", listener.local_addr().unwrap());
        let (tx, mut rx) = tokio::sync::mpsc::channel(4);
        let router = Router::new().route(
            "/",
            post(move |Json(message): Json<Value>| async move {
                tx.send(message).await.unwrap();
            }),
        );
        let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });

        let root = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
        let ledger = root.join("config/fishing_stats");
        std::fs::create_dir_all(ledger.join("CN")).unwrap();
        std::fs::File::create(ledger.join("store.lock")).unwrap();
        let journal = |run, casts| {
            json!({
                "schema_version": 1,
                "days": {"today":{"sessions":[{
                    "session_id": "segment", "mode":"coastal", "status":"completed",
                    "casts":casts, "catches":1, "meta":{"obsyc_run_id":run,"obsyc_task_id":7}
                }]}}
            })
        };
        std::fs::write(
            ledger.join("default.json"),
            journal("other-run", 999).to_string(),
        )
        .unwrap();
        std::fs::write(
            ledger.join("CN/123456789.json"),
            journal("owned-run", 3).to_string(),
        )
        .unwrap();

        let config = AppConfigState::open(&root, &root);
        let record = Run::new("one", Trigger::Manual).finish(Err(Outcome::Completed));
        let mut revision = 0;
        let mut main_report = None;
        for (run, include, busy, counts) in [
            ("owned-run", true, false, Some("Catches 1 / Casts 3")),
            ("missing-run", true, false, None),
            ("owned-run", false, false, None),
            ("owned-run", true, true, None),
        ] {
            let lock = busy.then(|| {
                let lock = std::fs::OpenOptions::new()
                    .read(true)
                    .write(true)
                    .open(ledger.join("store.lock"))
                    .unwrap();
                lock.lock().unwrap();
                lock
            });
            revision = config
                .commit(
                    revision,
                    json!({
                        "version":"1.0", "instances":[], "settings":{
                            "language":"en-US",
                            "externalNotification":{
                                "delivery":{"enable":true,"includeFishingStats":include},
                                "configs":[{"type":"customWebhook","id":"local","url":url,
                                    "body":r#"{"title":"{title}","text":"{content}"}"#}]
                            }
                        }
                    }),
                )
                .unwrap();
            crate::automatic_targets::approve_local_receivers(&config);
            let mut report = Summary::final_run(&record, None);
            report.fishing = Some(FishingEvidence {
                run: run.into(),
                tasks: vec![7],
            });
            let plan = report.plan(&config).unwrap();
            report.send(&config, plan).await;
            let message = rx.try_recv().unwrap();
            drop(lock);
            assert!(message["title"]
                .as_str()
                .unwrap()
                .starts_with("Completed · Manual · "));
            let mut lines = message["text"].as_str().unwrap().lines();
            let main = lines.next().unwrap();
            assert!(main.contains("about"));
            assert_eq!(main, &*main_report.get_or_insert_with(|| main.to_owned()));
            let appendix: Vec<_> = lines.collect();
            assert_eq!(appendix.last(), Some(&"Regards, Obsyc"));
            if let Some(counts) = counts {
                assert!(appendix.iter().any(|line| line.contains(counts)));
            } else {
                assert_eq!(appendix, ["", "Regards, Obsyc"]);
            }
        }

        server.abort();
        assert!(rx.try_recv().is_err());
        drop(config);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[tokio::test]
    async fn bazaar_progress_and_final_share_owned_counts_across_local_receivers() {
        use axum::{extract::OriginalUri, routing::post, Json, Router};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let router = Router::new().fallback(post(
            move |uri: OriginalUri, Json(body): Json<Value>| async move {
                tx.send((uri.path().to_owned(), body)).unwrap();
            },
        ));
        let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
        let root = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
        let ledger = root.join("config/fishing_stats");
        std::fs::create_dir_all(&ledger).unwrap();
        std::fs::File::create(ledger.join("store.lock")).unwrap();
        let run = Run::new("bazaar", Trigger::Manual);
        let active = obsyc_account::track_fishing_run(run.id());
        let write_ledger = |status: &str, catches: u64| {
            let row = |id: &str, mode: &str, status: &str, owner: &str, job: i64, catches: u64| {
                json!({
                    "session_id": id, "mode": mode, "status": status, "casts": catches + 1,
                    "catches": catches, "meta":{"obsyc_run_id":owner,"obsyc_task_id":job}
                })
            };
            let sessions = [
                row("bazaar", "bazaar_bridge", status, run.id(), 7, catches),
                row("prior-run", "bazaar_bridge", "running", "other", 7, 99),
                row("other-job", "bazaar_bridge", "running", run.id(), 8, 98),
            ];
            std::fs::write(
                ledger.join("default.json"),
                json!({
                    "schema_version":1,"days":{"today":{"sessions":sessions}}
                })
                .to_string(),
            )
            .unwrap();
        };
        let config = AppConfigState::open(&root, &root);
        let settings = |include: bool| {
            json!({
                "version":"1.0", "instances":[], "settings":{
                    "language":"en-US", "externalNotification":{
                        "delivery":{"enable":true,"sendWhenComplete":true,"includeFishingStats":include},
                        "configs": [
                            {"type":"customWebhook","id":"one","url":format!("{base}/one"),
                                "body":r#"{"title":"{title}","text":"{content}"}"#},
                            {"type":"customWebhook","id":"two","url":format!("{base}/two"),
                                "body":r#"{"title":"{title}","text":"{content}"}"#},
                            {"type":"customWebhook","id":"off","enabled":false,"url":format!("{base}/off")}
                        ]
                    }
                }
            })
        };
        let mut expect_delivery = |heading: &str, content: Option<&str>| {
            let (first, message) = rx.try_recv().unwrap();
            let (second, copy) = rx.try_recv().unwrap();
            assert_eq!(
                std::collections::BTreeSet::from([first.as_str(), second.as_str()]),
                std::collections::BTreeSet::from(["/one", "/two"])
            );
            assert_eq!(message, copy);
            assert!(message["title"].as_str().unwrap().starts_with(heading));
            let body = message["text"].as_str().unwrap();
            if let Some(content) = content {
                assert!(body.contains(content), "{body}");
            } else {
                assert!(
                    !body.contains("Casts") && !body.contains("temporarily unavailable"),
                    "{body}"
                );
            }
            assert!(rx.try_recv().is_err());
        };
        let revision = config.commit(0, settings(true)).unwrap();
        crate::automatic_targets::approve_local_receivers(&config);
        let progress =
            |job| Summary::progress(FishingScene::Bazaar, run.started_at, &run, job);
        let heading = "Galactic Bazaar Bridge fishing progress";
        write_ledger("running", 4);
        let summary = progress(Some(7));
        let plan = summary.plan(&config).unwrap();
        summary.send(&config, plan).await;
        expect_delivery(heading, Some("Catches 4 / Casts 5"));

        let summary = progress(Some(42));
        let plan = summary.plan(&config).unwrap();
        summary.send(&config, plan).await;
        expect_delivery(heading, Some("temporarily unavailable"));

        let revision = config.commit(revision, settings(false)).unwrap();
        let summary = progress(Some(7));
        let plan = summary.plan(&config).unwrap();
        summary.send(&config, plan).await;
        expect_delivery(heading, None);

        for running in [false, true] {
            let tree = Summary::tree_progress(&run, 30, Some(obsyc_obsyc::TreeCount::Points(47)));
            let plan = tree.plan(&config).unwrap();
            tree.send_using(
                &config,
                plan,
                move |_| running,
                async |_, _, _| panic!("unexpected ledger read"),
            )
            .await;
        }
        expect_delivery(
            "Auto tree chopping progress",
            Some("Task still running · Timer: 30 min\nChopping points completed: 47"),
        );

        config.commit(revision, settings(true)).unwrap();
        use std::sync::atomic::{AtomicBool, Ordering};
        let alive = std::sync::Arc::new(AtomicBool::new(true));
        let status = alive.clone();
        let summary = progress(Some(7));
        let plan = summary.plan(&config).unwrap();
        summary
            .send_using(
                &config,
                plan,
                move |_| status.load(Ordering::SeqCst),
                async |summary, root, delivery| {
                    let stats = summary.fishing_stats(root, delivery).await;
                    assert!(stats.is_some());
                    alive.store(false, Ordering::SeqCst);
                    stats
                },
            )
            .await;

        write_ledger("completed", 5);
        let run_id = run.id().to_owned();
        drop(active);
        let record = run.finish(Err(Outcome::Completed));
        let mut summary = Summary::final_run(&record, None);
        summary.fishing = Some(FishingEvidence {
            run: run_id,
            tasks: vec![7],
        });
        let plan = summary.plan(&config).unwrap();
        summary.send(&config, plan).await;
        expect_delivery("Completed", Some("Catches 5 / Casts 6"));
        server.abort();
        drop(config);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[tokio::test]
    async fn fishing_interval_must_still_belong_to_the_run_after_stats_and_at_submission() {
        use crate::runner::ProgressInterval;
        use axum::{routing::post, Router};
        use std::sync::{
            atomic::{AtomicBool, Ordering},
            Arc,
        };

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let router = Router::new().route("/", post(move || async move { tx.send(()).unwrap() }));
        let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
        let root = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
        let config = AppConfigState::open(&root, &root);
        let save = |value| config.commit(config.snapshot().revision, value).unwrap();
        for (name, prefix, mode) in [
            ("fishing_coastal", "CoastalFishing", FishingScene::Coast),
            (
                "fishing_inland_lake",
                "InlandLakeFishing",
                FishingScene::Pond,
            ),
            (
                "fishing_bazaar_bridge",
                "BazaarFishing",
                FishingScene::Bazaar,
            ),
            ("six_fishing", "SixFishing", FishingScene::SixPond),
        ] {
            let toggle = format!("{prefix}_IntervalNotify");
            let input = format!("{prefix}_IntervalMinutes");
            let mut task = json!({"id":"fish","taskName":name,"optionValues":{}});
            task["optionValues"][&toggle] = json!({"value":true});
            task["optionValues"][&input] = json!({"values":{"minutes":"10"}});
            let settings = json!({
                "version":"1.0","instances":[{"id":"test","tasks":[task]}],
                "settings":{"externalNotification":{
                    "delivery":{"enable":true},
                    "configs":[{"type":"customWebhook","id":"stable","url":url,"body":"{}"}]
                }}
            });
            let run = Run::new("test", Trigger::Manual);
            for change in [
                "unchanged",
                "off",
                "period",
                "off_on",
                "period_restored",
                "other_task",
                "recreated",
                "stopped",
                "queue_only",
            ] {
                save(settings.clone());
                crate::automatic_targets::approve_local_receivers(&config);
                let interval =
                    ProgressInterval::capture(&config.snapshot(), "test", "fish").unwrap();
                let running = Arc::new(AtomicBool::new(true));
                let owner = running.clone();
                let current = interval.guard("test", "fish", move || owner.load(Ordering::SeqCst));
                let summary = Summary::progress(mode, run.started_at, &run, Some(7));
                let plan = summary.plan(&config).unwrap();
                summary
                    .send_using(&config, plan, current, async |_, _, _| {
                        // The report owns the old run while this statistics read is pending.
                        let mut next = settings.clone();
                        let tasks = &mut next["instances"][0]["tasks"];
                        match change {
                            "off" | "off_on" => {
                                tasks[0]["optionValues"][&toggle]["value"] = json!(false)
                            }
                            "period" | "period_restored" => {
                                tasks[0]["optionValues"][&input]["values"]["minutes"] = json!("20");
                            }
                            "other_task" => tasks[0]["id"] = json!("other"),
                            "recreated" => *tasks = json!([]),
                            "stopped" => running.store(false, Ordering::SeqCst),
                            "queue_only" => tasks[0]["enabled"] = json!(false),
                            _ => {}
                        }
                        save(next);
                        if matches!(change, "off_on" | "period_restored" | "recreated") {
                            save(settings.clone());
                        }
                        None
                    })
                    .await;
                if matches!(change, "unchanged" | "queue_only") {
                    assert_eq!(rx.try_recv(), Ok(()), "{name} {change}");
                }
                assert!(rx.try_recv().is_err(), "{name} {change}: unexpected POST");
            }

            // The stats and resolution checks passed. Revoke while the prepared
            // target is queued. It must not submit even after an immediate undo.
            let snapshot = config.snapshot();
            let permit = ProgressInterval::capture(&snapshot, "test", "fish")
                .unwrap()
                .guard("test", "fish", || true);
            let targets = Plan::capture(&config, &snapshot, None)
                .unwrap()
                .resolve(&config, &snapshot, permit);
            assert_eq!(targets.len(), 1);
            let mut off = settings.clone();
            off["instances"][0]["tasks"][0]["optionValues"][&toggle]["value"] = json!(false);
            save(off);
            save(settings);
            let result = dispatch(targets, "progress".into(), "old".into(), None).await;
            assert_eq!(
                serde_json::to_value(&result[0]).unwrap()["status"],
                "not_attempted"
            );
            assert!(rx.try_recv().is_err(), "{name}: revoked after resolution");
        }
        server.abort();
        drop(config);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[tokio::test]
    async fn changed_receivers_and_preferences_are_rechecked_after_reading() {
        use axum::{extract::OriginalUri, routing::post, Json, Router};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let router = Router::new().fallback(post(
            move |uri: OriginalUri, Json(body): Json<Value>| async move {
                tx.send((uri.path().to_owned(), body)).unwrap();
            },
        ));
        let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
        let root = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
        let config = AppConfigState::open(&root, &root);
        let config_value = |swapped: bool| {
            json!({
                "version":"1.0","instances":[],"settings":{
                    "language":"en-US",
                    "externalNotification":{
                        "delivery":{"enable":true,"includeFishingStats":!swapped,"detailLevel":if swapped { "compact" } else { "detailed" }},
                        "configs":[{"type":"customWebhook","id":"stable","url":format!("{base}/stable"),
                            "body":r#"{"title":"{title}","text":"{content}"}"#},
                            {"type":"customWebhook","id":"changed","url":format!("{base}/{}", if swapped { "replacement" } else { "old" }),
                            "body":r#"{"text":"{content}"}"#}]
                    }
                }
            })
        };
        let revision = config.commit(0, config_value(false)).unwrap();
        crate::automatic_targets::approve_local_receivers(&config);
        let run = Run::new("test", Trigger::Manual);
        let summary = Summary::progress(FishingScene::Pond, run.started_at, &run, Some(1));
        let plan = summary.plan(&config).unwrap();
        summary
            .send_using(
                &config,
                plan,
                |_| true,
                async |_, _, delivery| {
                    assert_eq!(delivery["includeFishingStats"], true);
                    let next = config.commit(revision, config_value(true)).unwrap();
                    // Reverting the address must not resurrect the original recipient.
                    let mut reverted = config_value(false);
                    reverted["settings"]["externalNotification"]["delivery"]
                        ["includeFishingStats"] = json!(false);
                    config.commit(next, reverted).unwrap();
                    None
                },
            )
            .await;
        let (recipient, message) = rx.try_recv().unwrap();
        assert_eq!(recipient, "/stable");
        let body = message["text"].as_str().unwrap();
        assert!(!body.contains("temporarily unavailable"));
        assert!(rx.try_recv().is_err());
        server.abort();
        drop(config);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[tokio::test]
    async fn missing_evidence_and_disabled_statistics_leave_the_report_enabled() {
        let record = Run::new("one", Trigger::Manual).finish(Err(Outcome::Completed));
        let mut report = Summary::final_run(&record, None);
        let delivery = json!({"enable":true});
        assert!(report
            .fishing_stats(std::path::Path::new(""), &delivery)
            .await
            .is_none());
        report.fishing = Some(FishingEvidence {
            run: "test".into(),
            tasks: vec![41],
        });
        let delivery = json!({"enable":true,"includeFishingStats":false});
        assert!(report
            .fishing_stats(std::path::Path::new(""), &delivery)
            .await
            .is_none());
    }
}

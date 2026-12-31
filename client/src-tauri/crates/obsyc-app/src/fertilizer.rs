//! A single host-owned bucket survives assist stops, WebView reloads and restarts.
use super::{
    automatic_targets::Plan, bot::i18n::Lang, delivery::AutomaticDelivery, delivery_history::Source,
};
use chrono::{DateTime, Local, Utc};
use obsyc_config::{AppConfigState, Snapshot};
use obsyc_obsyc::{CoreEvent, EventBus, FertilizerStart};
use serde::{Deserialize, Serialize};
use std::{
    path::PathBuf,
    sync::{Arc, Mutex},
    time::Duration,
};

// AppConfigState already holds the exclusive process lease for this data directory.
static WRITER: Mutex<()> = Mutex::new(());

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Timer {
    id: String,
    bags: u16,
    minutes: u16,
    started_at: i64,
    due_at: i64,
    handled: bool,
    // Keep a tombstone so a delayed duplicate cannot undo a cancellation.
    cleared: bool,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TimerView {
    #[serde(flatten)]
    timer: Timer,
    host_now: i64,
}

impl Timer {
    fn valid(&self) -> bool {
        self.id.len() == 32
            && self.id.bytes().all(|b| b.is_ascii_hexdigit())
            && (self.bags == 2 || (10..=75).contains(&self.bags) && self.bags.is_multiple_of(5))
            && self.minutes == self.bags.max(10) * 16
            && self.started_at > 0
            && self
                .started_at
                .checked_add(i64::from(self.minutes) * 60_000)
                == Some(self.due_at)
            && DateTime::from_timestamp_millis(self.due_at).is_some()
    }

    fn message(&self, lang: Option<&str>) -> (String, String) {
        let bags = self.bags;
        let h = self.minutes / 60;
        let m = self.minutes % 60;
        let due = DateTime::from_timestamp_millis(self.due_at)
            .unwrap()
            .with_timezone(&Local);
        let at = due.format("%m-%d %H:%M");
        let (title, body) = match Lang::from_preference(lang.unwrap_or("system")) {
            Lang::ZhTw => ("配肥完成提醒", format!("預計 {bags} 份肥料已製作完成，記得前往領取！\n配肥耗時 {h} 小時 {m} 分鐘 · 預計完成 {at}")),
            Lang::En => ("Fertilizer ready", format!("{bags} bags should be ready to collect.\nDuration {h}h {m}m · Expected completion {at}")),
            Lang::Ja => ("肥料の完成通知", format!("肥料{bags}袋がそろそろ受け取れます。\n所要時間 {h}時間{m}分 · 完成予定 {at}")),
            Lang::Ko => ("비료 제작 완료 알림", format!("비료 {bags}포를 수령할 시간입니다.\n소요 시간 {h}시간 {m}분 · 완료 예정 {at}")),
            Lang::Vi => ("Phân bón đã sẵn sàng", format!("Đã đến lúc thu {bags} túi phân bón.\nThời gian ủ {h} giờ {m} phút · Dự kiến hoàn thành {at}")),
            Lang::ZhCn => ("配肥完成提醒", format!("预计 {bags} 份肥料已制作完成，记得前往领取！\n配肥耗时 {h} 小时 {m} 分钟 · 预计完成 {at}")),
        };
        (title.into(), body)
    }
}

fn path(config: &AppConfigState) -> PathBuf {
    config.data().join("config/fertilizer-timer.json")
}

fn read(config: &AppConfigState) -> Result<Option<Timer>, String> {
    // Let a valid new batch replace malformed JSON. Propagate actual I/O errors.
    obsyc_storage::read_json_with(&path(config), |s| Ok(serde_json::from_str::<Timer>(s).ok()))
        .map(|timer| timer.flatten().filter(Timer::valid))
}

fn active(config: &AppConfigState) -> Result<Option<Timer>, String> {
    Ok(read(config)?.filter(|t| !t.cleared))
}

pub fn get(config: &AppConfigState) -> Result<Option<TimerView>, String> {
    Ok(active(config)?.map(|timer| TimerView {
        timer,
        host_now: Utc::now().timestamp_millis(),
    }))
}

fn write(config: &AppConfigState, timer: &Timer) -> Result<(), String> {
    let json = serde_json::to_vec(timer).map_err(|e| e.to_string())?;
    obsyc_storage::write_atomic(&path(config), json).map_err(|e| e.to_string())
}

pub fn clear(config: &AppConfigState, events: &EventBus, id: &str) -> Result<(), String> {
    let lock = WRITER.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(mut timer) = active(config)?.filter(|t| t.id == id) {
        timer.cleared = true;
        write(config, &timer)?;
        drop(lock);
        events.emit(CoreEvent::FertilizerTimerChanged);
    }
    Ok(())
}

fn start(config: &AppConfigState, event: &FertilizerStart, now: i64) -> Result<bool, String> {
    if !(now - 30_000..=now + 2_000).contains(&event.started_at) {
        return Ok(false);
    }
    let timer = Timer {
        id: event.id.clone(),
        bags: event.bags,
        minutes: event.minutes,
        started_at: event.started_at,
        due_at: event.started_at + i64::from(event.minutes) * 60_000,
        handled: false,
        cleared: false,
    };
    let _lock = WRITER.lock().unwrap_or_else(|e| e.into_inner());
    if !timer.valid()
        || read(config)?.is_some_and(|old| old.id == timer.id || old.started_at >= timer.started_at)
    {
        return Ok(false);
    }
    write(config, &timer)?;
    Ok(true)
}

// Claim once before any network I/O, including on wake and when notifications are disabled.
fn claim(config: &AppConfigState, now: i64) -> Result<Option<Timer>, String> {
    let _lock = WRITER.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut timer) = active(config)?.filter(|t| !t.handled && now >= t.due_at) else {
        return Ok(None);
    };
    timer.handled = true;
    write(config, &timer)?;
    Ok(Some(timer))
}

fn notify(config: Arc<AppConfigState>, timer: Timer, snapshot: Snapshot) {
    if !snapshot.allows_fertilizer_at(timer.due_at) {
        return;
    }
    let revision = snapshot.fertilizer_reminder_revision();
    let (title, body) = timer.message(snapshot.value["settings"]["language"].as_str());
    let state = Arc::downgrade(&config);
    let current = move |latest: &Snapshot| {
        latest.allows_fertilizer_at(timer.due_at)
            && latest.fertilizer_reminder_revision() == revision
            && state
                .upgrade()
                .is_some_and(|host| matches!(active(&host), Ok(Some(t)) if t.id == timer.id))
    };
    tokio::spawn(async move {
        let _ = tokio::task::spawn_blocking(obsyc_notification::desktop::refresh_enabled).await;
        let Some(plan) = Plan::capture(&config, &snapshot, None) else {
            return;
        };
        AutomaticDelivery::new(plan, Source::FertilizerReady, None)
            .send_text(&config, current, title, body)
            .await;
    });
}

fn check_timer(
    config: &Arc<AppConfigState>,
    events: &EventBus,
    pending: &mut Option<FertilizerStart>,
    wait_for_desktop: bool,
) -> Result<Option<i64>, String> {
    let now = Utc::now().timestamp_millis();
    if let Some(event) = pending {
        if start(config, event, now)? {
            events.emit(CoreEvent::FertilizerTimerChanged);
        }
        *pending = None;
    }
    let Some(timer) = active(config)?.filter(|t| !t.handled) else {
        return Ok(None);
    };
    if timer.due_at > now {
        return Ok(Some(timer.due_at));
    }
    let snapshot = config.snapshot();
    // The main WebView restores the saved ClawBot binding after the host clock starts.
    // Keep the batch unclaimed until that first transaction settles or startup times out.
    if wait_for_desktop
        && snapshot.allows_fertilizer_at(timer.due_at)
        && obsyc_notification::weixin::snapshot().is_ok_and(|view| view["version"] == 0)
    {
        return Ok(Some(now + 500));
    }
    if let Some(due) = claim(config, now)? {
        events.emit(CoreEvent::FertilizerTimerChanged);
        notify(config.clone(), due, snapshot);
    }
    Ok(None)
}

pub(super) async fn run(config: Arc<AppConfigState>, events: Arc<EventBus>) {
    let mut starts = events.fertilizer_starts();
    let mut pending = starts.borrow_and_update().clone();
    let startup = tokio::time::Instant::now();
    loop {
        let wait_for_desktop = events.has_sink()
            && option_env!("VITE_CLAWBOT_LAB") != Some("1")
            && startup.elapsed() < Duration::from_secs(30);
        let deadline = check_timer(&config, &events, &mut pending, wait_for_desktop)
            .unwrap_or_else(|e| {
                log::warn!("Fertilizer timer storage: {e}");
                Some(Utc::now().timestamp_millis() + 5_000)
            });
        // Check the wall clock after suspend, without polling storage or an idle bucket.
        tokio::select! {
            biased;
            result = starts.changed() => {
                if result.is_err() { return; }
                pending = starts.borrow_and_update().clone();
            }
            _ = async {
                if let Some(at) = deadline {
                    while Utc::now().timestamp_millis() < at {
                        tokio::time::sleep(Duration::from_millis(500)).await;
                    }
                }
            }, if deadline.is_some() => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn event(now: i64) -> FertilizerStart {
        serde_json::from_value(
            json!({"kind":"fertilizer.started", "id":uuid::Uuid::new_v4().simple().to_string(),
            "bags":50, "minutes":800, "startedAt":now}),
        )
        .unwrap()
    }

    #[test]
    fn invalid_record_can_be_replaced_and_queries_use_host_time() {
        let dir = tempfile::tempdir().unwrap();
        let config = AppConfigState::open(dir.path(), dir.path());
        let now = Utc::now().timestamp_millis();
        assert!(start(&config, &event(now), now).unwrap());
        std::fs::write(path(&config), b"{invalid").unwrap();
        assert!(get(&config).unwrap().is_none());
        let batch = event(now + 1);
        assert!(start(&config, &batch, now + 1).unwrap());
        let view = get(&config).unwrap().unwrap();
        let data = serde_json::to_value(&view).unwrap();
        assert_eq!(data["id"], batch.id);
        assert!(data["hostNow"].as_i64().unwrap() >= now);
        assert_eq!(view.timer.message(Some("zh-Hant")).0, "配肥完成提醒");
        assert_eq!(view.timer.message(Some("en-GB")).0, "Fertilizer ready");
        assert_eq!(view.timer.message(None), view.timer.message(Some("system")));
    }

    #[test]
    fn re_enabling_after_expiry_cannot_authorize_a_missed_timer() {
        let settings = |reminder, automatic| {
            json!({"version":"1.0", "instances":[], "settings":{
                "exploration":{"AssistFertilizerReminder":reminder},
                "externalNotification":{"delivery":{"enable":automatic}}
            }})
        };
        for muted in [settings(false, true), settings(true, false)] {
            let dir = tempfile::tempdir().unwrap();
            let config = Arc::new(AppConfigState::open(dir.path(), dir.path()));
            let bus = EventBus::new(4);
            let now = Utc::now().timestamp_millis();
            let started = now - 48_001_000;
            config.commit(0, muted).unwrap();
            assert!(start(&config, &event(started), started).unwrap());
            config.commit(1, settings(true, true)).unwrap();
            let snapshot = config.snapshot();
            assert!(!snapshot.allows_fertilizer_at(now - 1000));
            assert!(snapshot.allows_fertilizer_at(now + 60_000));
            // A stale UI save and a restart before the timer worker wakes up
            // must both preserve the host's re-enable time.
            let mut stale = settings(true, true);
            stale["settings"]["fertilizerReminderEnabledSince"] = json!(0);
            config.commit(2, stale).unwrap();
            drop(config);
            let config = Arc::new(AppConfigState::open(dir.path(), dir.path()));
            let snapshot = config.snapshot();
            assert!(!snapshot.allows_fertilizer_at(now - 1000));
            assert!(snapshot.allows_fertilizer_at(now + 60_000));
            assert_eq!(check_timer(&config, &bus, &mut None, true).unwrap(), None);
            assert!(active(&config).unwrap().unwrap().handled);
        }
    }

    #[test]
    fn replacement_clear_and_replay_are_ordered_by_click() {
        let dir = tempfile::tempdir().unwrap();
        let config = AppConfigState::open(dir.path(), dir.path());
        let bus = EventBus::new(4);
        let now = 1_800_000_000_000;
        let first = event(now);
        let second = event(now + 1000);
        let mut bad = event(now);
        bad.bags = 17;
        assert!(!start(&config, &bad, now).unwrap());
        assert!(!start(&config, &first, now + 31_000).unwrap());
        assert!(start(&config, &first, now).unwrap());
        assert!(!start(&config, &first, now).unwrap());
        assert!(start(&config, &second, now + 1000).unwrap());
        assert!(!start(&config, &first, now + 1000).unwrap());
        clear(&config, &bus, &first.id).unwrap();
        assert_eq!(active(&config).unwrap().unwrap().id, second.id);
        clear(&config, &bus, &second.id).unwrap();
        assert!(!start(&config, &second, now + 1000).unwrap());
        assert!(get(&config).unwrap().is_none());
    }

    #[tokio::test]
    async fn overdue_on_restart_is_claimed_once_even_when_muted() {
        use axum::{routing::post, Router};
        use tokio::time::timeout;
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/", listener.local_addr().unwrap());
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let router = Router::new().route(
            "/",
            post(move |body: String| async move {
                tx.send(body).unwrap();
            }),
        );
        let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
        let settings = |on| {
            json!({"version":"1.0","instances":[],"settings":{
                "language":"zh-CN", "exploration":{"AssistFertilizerReminder":on},
                "externalNotification":{"delivery":{"enable":true},"configs":[
                    {"id":"one","type":"customWebhook","url":url,"body":r#"{"text":"{content}"}"#},
                    {"id":"two","type":"customWebhook","url":url,"body":r#"{"text":"{content}"}"#}
                ]}
            }})
        };
        let dir = tempfile::tempdir().unwrap();
        let open = || Arc::new(AppConfigState::open(dir.path(), dir.path()));
        let now = Utc::now().timestamp_millis() - 49_000_000;
        // Simulate a previously enabled installation upgrading with an offline batch.
        let config_dir = dir.path().join("config");
        std::fs::create_dir_all(&config_dir).unwrap();
        std::fs::write(config_dir.join("mxu.json"), settings(true).to_string()).unwrap();
        let config = open();
        config.commit(0, settings(true)).unwrap();
        crate::automatic_targets::approve_local_receivers(&config);
        assert_eq!(
            config.web_config()["config"]["settings"]["exploration"],
            json!({"AssistFertilizerReminder":true})
        );
        assert!(start(&config, &event(now), now).unwrap());
        assert!(claim(&config, now + 48_000_000 - 1).unwrap().is_none());
        drop(config);
        let config = open();
        let bus = Arc::new(EventBus::new(4));
        let task = tokio::spawn(run(config.clone(), bus.clone()));
        for _ in 0..2 {
            let message = timeout(Duration::from_secs(5), rx.recv())
                .await
                .unwrap()
                .unwrap();
            assert!(message.contains("50") && message.contains("13 小时 20 分钟"));
        }
        assert!(claim(&config, Utc::now().timestamp_millis())
            .unwrap()
            .is_none());
        let history = serde_json::to_value(crate::notification_delivery_history(&config)).unwrap();
        assert_eq!(history["automatic"][0]["source"], "fertilizerReady");
        task.abort();
        let rev = config
            .commit(config.snapshot().revision, settings(false))
            .unwrap();
        assert!(start(&config, &event(now + 1), now + 1).unwrap());
        let mut changes = bus.subscribe();
        let task = tokio::spawn(run(config.clone(), bus));
        timeout(Duration::from_secs(2), changes.recv())
            .await
            .unwrap()
            .unwrap();
        config.commit(rev, settings(true)).unwrap();
        assert!(active(&config).unwrap().unwrap().handled);
        assert!(claim(&config, Utc::now().timestamp_millis())
            .unwrap()
            .is_none());
        assert!(rx.try_recv().is_err());
        task.abort();
        server.abort();
    }
}

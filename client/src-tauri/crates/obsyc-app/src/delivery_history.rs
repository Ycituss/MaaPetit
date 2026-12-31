//! Host-local receipt history. Only typed delivery evidence enters the query model.
use obsyc_config::AppConfigState;
use obsyc_notification::{ChannelDeliveryResult, DeliveryEvidence, NotificationConfig};
use serde::Serialize;
use std::{
    collections::{hash_map::RandomState, HashMap, VecDeque},
    hash::BuildHasher,
    path::{Path, PathBuf},
    sync::{LazyLock, Mutex, MutexGuard},
};
use uuid::Uuid;

const MAX_REQUESTS_PER_LIST: usize = 100;
const MAX_CHANNELS_PER_REQUEST: usize = 64;
const MAX_HISTORY_SCOPES: usize = 64;
static KEY: LazyLock<RandomState> = LazyLock::new(RandomState::new);
static HISTORY: LazyLock<Mutex<History>> = LazyLock::new(Default::default);

fn lock_history() -> MutexGuard<'static, History> {
    HISTORY.lock().unwrap_or_else(|error| error.into_inner())
}

#[derive(Clone, Copy, Serialize)]
#[serde(rename_all = "camelCase")]
pub(super) enum Source {
    Completed,
    Failed,
    Stopped,
    StartFailed,
    FishingProgress,
    TreeChoppingProgress,
    RadiantCatch,
    FishingNoCatch,
    Shopping,
    VegetablePrice,
    StarOrder,
    FertilizerReady,
    Test,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "camelCase")]
enum ChannelKind {
    CustomWebhook,
    QqBot,
    SystemNotification,
    ServerChanMax,
    Telegram,
    Bark,
    ClawbotLive,
    Other,
}

impl From<&str> for ChannelKind {
    fn from(kind: &str) -> Self {
        match kind {
            "customWebhook" => Self::CustomWebhook,
            "qqBot" => Self::QqBot,
            "systemNotification" => Self::SystemNotification,
            "telegram" => Self::Telegram,
            "bark" => Self::Bark,
            "serverChanMax" => Self::ServerChanMax,
            "clawbotLive" => Self::ClawbotLive,
            _ => Self::Other,
        }
    }
}

#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct Channel {
    id: String,
    #[serde(rename = "type")]
    kind: ChannelKind,
    #[serde(flatten)]
    evidence: Option<DeliveryEvidence>,
}

impl Channel {
    fn new(scope: &Path, id: &str, kind: &str) -> Self {
        let kind = ChannelKind::from(kind);
        Self {
            id: format!("{:016x}", KEY.hash_one((scope, id, kind))),
            kind,
            evidence: None,
        }
    }
}

#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct Entry {
    request_id: String,
    source: Source,
    run_id: Option<String>,
    started_at: i64,
    finished_at: Option<i64>,
    channels: Vec<Channel>,
    omitted_channels: usize,
}

#[derive(Default)]
struct ScopeHistory {
    automatic: VecDeque<Entry>,
    tests: VecDeque<Entry>,
    last_touch: u64,
}

#[derive(Default)]
struct History {
    scopes: HashMap<PathBuf, ScopeHistory>,
    clock: u64,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DeliveryHistorySnapshot {
    automatic: Vec<Entry>,
    tests: Vec<Entry>,
}

impl History {
    fn touch_scope(&mut self, scope: &Path) -> &mut ScopeHistory {
        self.clock = self.clock.saturating_add(1);
        let tick = self.clock;
        if !self.scopes.contains_key(scope) && self.scopes.len() >= MAX_HISTORY_SCOPES {
            if let Some(oldest) = self
                .scopes
                .iter()
                .min_by_key(|(_, bucket)| bucket.last_touch)
                .map(|(path, _)| path.clone())
            {
                self.scopes.remove(&oldest);
            }
        }
        let bucket = self.scopes.entry(scope.to_owned()).or_default();
        bucket.last_touch = tick;
        bucket
    }

    fn insert(&mut self, scope: &Path, entry: Entry) {
        let bucket = self.touch_scope(scope);
        let list = if matches!(entry.source, Source::Test) {
            &mut bucket.tests
        } else {
            &mut bucket.automatic
        };
        list.push_front(entry);
        list.truncate(MAX_REQUESTS_PER_LIST);
    }

    fn finish(
        &mut self,
        scope: &Path,
        request_id: &str,
        now: i64,
        results: Option<&[ChannelDeliveryResult]>,
    ) {
        let Some(bucket) = self.scopes.get_mut(scope) else {
            return;
        };
        let Some(entry) = bucket
            .automatic
            .iter_mut()
            .chain(&mut bucket.tests)
            .find(|entry| entry.request_id == request_id)
        else {
            return;
        };
        if entry.finished_at.is_some() {
            return;
        }
        for result in results.into_iter().flatten() {
            let (id, kind, evidence) = result.evidence();
            let delivered = Channel::new(scope, id, kind);
            if let Some(channel) = entry.channels.iter_mut().find(|channel| {
                channel.id == delivered.id
                    && channel.kind == delivered.kind
                    && channel.evidence.is_none()
            }) {
                channel.evidence = Some(evidence);
            }
        }
        for (index, channel) in entry.channels.iter_mut().enumerate() {
            let evidence = channel.evidence.get_or_insert_with(|| {
                if results.is_some() {
                    DeliveryEvidence::not_attempted()
                } else {
                    DeliveryEvidence::interrupted()
                }
            });
            log::info!(
                "notification_delivery request_id={} channel_index={} kind={:?} evidence={}",
                entry.request_id, index, channel.kind, evidence.diagnostic()
            );
        }
        entry.finished_at = Some(now);
    }

    fn snapshot(&self, scope: &Path) -> DeliveryHistorySnapshot {
        match self.scopes.get(scope) {
            Some(bucket) => DeliveryHistorySnapshot {
                automatic: bucket.automatic.iter().cloned().collect(),
                tests: bucket.tests.iter().cloned().collect(),
            },
            None => DeliveryHistorySnapshot {
                automatic: Vec::new(),
                tests: Vec::new(),
            },
        }
    }
}

struct Pending<'a> {
    scope: &'a Path,
    id: String,
    recorded: bool,
}

impl Pending<'_> {
    fn finish(&mut self, results: Option<&[ChannelDeliveryResult]>) {
        if self.recorded {
            {
                let mut history = lock_history();
                history.finish(
                    self.scope,
                    &self.id,
                    chrono::Utc::now().timestamp_millis(),
                    results,
                );
            }
            self.recorded = false;
        }
    }
}

impl Drop for Pending<'_> {
    fn drop(&mut self) {
        self.finish(None);
    }
}

/// Reserve the original recipient set before awaiting the delivery future.
pub(super) async fn track<'a, T: AsRef<[ChannelDeliveryResult]>>(
    config: &AppConfigState,
    request_id: Uuid,
    source: Source,
    run_id: Option<Uuid>,
    recipients: impl Iterator<Item = (&'a str, &'a str)>,
    send: impl std::future::Future<Output = T>,
) -> T {
    let scope = config.data();
    let mut recipients = recipients;
    let channels = recipients
        .by_ref()
        .take(MAX_CHANNELS_PER_REQUEST)
        .map(|(id, kind)| Channel::new(scope, id, kind))
        .collect::<Vec<_>>();
    let mut pending = Pending {
        scope,
        id: request_id.to_string(),
        recorded: false,
    };
    if !channels.is_empty() {
        {
            let mut history = lock_history();
            history.insert(
                scope,
                Entry {
                    request_id: pending.id.clone(),
                    source,
                    run_id: run_id.map(|id| id.to_string()),
                    started_at: chrono::Utc::now().timestamp_millis(),
                    finished_at: None,
                    channels,
                    omitted_channels: recipients.count(),
                },
            );
            pending.recorded = true;
        }
    }
    let result = send.await;
    pending.finish(Some(result.as_ref()));
    result
}

pub fn notification_delivery_history(config: &AppConfigState) -> DeliveryHistorySnapshot {
    lock_history().snapshot(config.data())
}

/// The caller authorizes the explicit test before entering this shared host path.
pub async fn test_notification(
    state: &AppConfigState,
    config: NotificationConfig,
    locale: Option<String>,
) -> ChannelDeliveryResult {
    let language = crate::report::report_locale(locale.as_deref(), sys_locale::get_locale);
    let request = Uuid::new_v4();
    let id = config.id.clone();
    let kind = config.kind.clone();
    let [receipt] = track(
        state,
        request,
        Source::Test,
        None,
        std::iter::once((id.as_str(), kind.as_str())),
        async {
            [obsyc_notification::test_on_host(Some(state), config, Some(language.into())).await]
        },
    )
    .await;
    receipt
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(scope: &Path, source: Source) -> Entry {
        Entry {
            request_id: Uuid::new_v4().to_string(),
            source,
            run_id: None,
            started_at: 1,
            finished_at: None,
            omitted_channels: 0,
            channels: vec![Channel::new(
                scope,
                "https://secret.invalid/token",
                "customWebhook",
            )],
        }
    }

    #[test]
    fn late_receipts_update_only_the_original_request() {
        let scope = Path::new("first");
        let other = Path::new("other");
        let mut history = History::default();
        let older = request(scope, Source::Completed);
        let newer = request(scope, Source::Stopped);
        let (older_id, newer_id) = (older.request_id.clone(), newer.request_id.clone());
        history.insert(scope, older);
        history.insert(scope, newer);
        history.insert(scope, request(scope, Source::Test));
        history.finish(other, &older_id, 2, Some(&[]));
        assert!(history.snapshot(scope).automatic[1].finished_at.is_none());
        history.finish(scope, &older_id, 3, Some(&[]));
        // A late interruption must not overwrite an already settled request.
        history.finish(scope, &older_id, 4, None);
        let snapshot = history.snapshot(scope);
        assert_eq!(snapshot.automatic[0].request_id, newer_id);
        assert!(snapshot.automatic[0].finished_at.is_none());
        assert_eq!(snapshot.automatic[1].finished_at, Some(3));
        assert_eq!(snapshot.tests.len(), 1);
        let json = serde_json::to_value(snapshot).unwrap();
        assert_eq!(
            json["automatic"][1]["channels"][0]["status"],
            "not_attempted"
        );
        assert!(!json.to_string().contains("secret.invalid"));
    }

    #[tokio::test]
    async fn history_reports_channels_beyond_its_capacity() {
        let path = std::env::temp_dir().join(Uuid::new_v4().to_string());
        let config = AppConfigState::open(&path, &path);
        let ids = (0..MAX_CHANNELS_PER_REQUEST + 1)
            .map(|i| i.to_string())
            .collect::<Vec<_>>();
        track(
            &config,
            Uuid::new_v4(),
            Source::Completed,
            None,
            ids.iter().map(|id| (id.as_str(), "customWebhook")),
            async { Vec::<ChannelDeliveryResult>::new() },
        )
        .await;
        let history = serde_json::to_value(notification_delivery_history(&config)).unwrap();
        assert_eq!(history["automatic"][0]["omittedChannels"], 1);
        assert_eq!(
            history["automatic"][0]["channels"]
                .as_array()
                .unwrap()
                .len(),
            MAX_CHANNELS_PER_REQUEST
        );
    }

    #[test]
    fn interrupted_requests_are_unknown() {
        let scope = Path::new("host");
        let mut history = History::default();
        let entry = request(scope, Source::Test);
        let id = entry.request_id.clone();
        history.insert(scope, entry);
        history.finish(scope, &id, 2, None);
        let json = serde_json::to_value(history.snapshot(scope)).unwrap();
        assert_eq!(json["tests"][0]["channels"][0]["status"], "unknown");
    }

    #[test]
    fn evicted_results_do_not_reenter_history() {
        let scope = Path::new("host");
        let mut history = History::default();
        let evicted = request(scope, Source::Shopping);
        let id = evicted.request_id.clone();
        history.insert(scope, evicted);
        for _ in 0..MAX_REQUESTS_PER_LIST {
            history.insert(scope, request(scope, Source::Shopping));
        }
        history.finish(scope, &id, 2, Some(&[]));
        let snapshot = history.snapshot(scope);
        assert_eq!(snapshot.automatic.len(), MAX_REQUESTS_PER_LIST);
        assert!(!snapshot
            .automatic
            .iter()
            .any(|entry| entry.request_id == id));
    }

    #[tokio::test]
    async fn server_chan_max_history_keeps_typed_kind_and_hides_key() {
        let path = std::env::temp_dir().join(Uuid::new_v4().to_string());
        let config = AppConfigState::open(&path, &path);
        let key = "scx-123456-not-valid";
        let target: NotificationConfig = serde_json::from_value(serde_json::json!({
            "id":"scm-target","type":"serverChanMax","sendKey": key
        }))
        .unwrap();
        let results = track(
            &config,
            Uuid::new_v4(),
            Source::Shopping,
            None,
            std::iter::once(("scm-target", "serverChanMax")),
            async move {
                obsyc_notification::send_external_notifications_v2(
                    vec![target],
                    "购物提醒".into(),
                    "正文".into(),
                )
                .await
            },
        )
        .await;
        assert_eq!(results.len(), 1);
        assert!(!results[0].accepted());
        let history = serde_json::to_value(notification_delivery_history(&config)).unwrap();
        let channel = &history["automatic"][0]["channels"][0];
        assert_eq!(channel["type"], "serverChanMax");
        assert_eq!(channel["status"], "failed");
        assert_eq!(channel["safeErrorCode"], "invalid_config");
        let text = history.to_string();
        assert!(!text.contains(key));
        assert!(!text.contains("scm-target"));
        drop(config);
    }

    #[test]
    fn separate_host_scopes_do_not_evict_each_other() {
        let host_a = Path::new("host-a");
        let host_b = Path::new("host-b");
        let mut history = History::default();
        for _ in 0..MAX_REQUESTS_PER_LIST {
            history.insert(host_a, request(host_a, Source::Completed));
            history.insert(host_a, request(host_a, Source::Test));
        }
        for _ in 0..MAX_REQUESTS_PER_LIST {
            history.insert(host_b, request(host_b, Source::Completed));
            history.insert(host_b, request(host_b, Source::Test));
        }
        assert_eq!(history.snapshot(host_a).automatic.len(), MAX_REQUESTS_PER_LIST);
        assert_eq!(history.snapshot(host_a).tests.len(), MAX_REQUESTS_PER_LIST);
        assert_eq!(history.snapshot(host_b).automatic.len(), MAX_REQUESTS_PER_LIST);
        assert_eq!(history.snapshot(host_b).tests.len(), MAX_REQUESTS_PER_LIST);
    }
}

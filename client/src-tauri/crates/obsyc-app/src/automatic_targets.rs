use obsyc_config::{notification_preference, AppConfigState, ChannelGrant, Snapshot};
use obsyc_notification::NotificationConfig;
use serde_json::Value;
use std::sync::Arc;

pub(super) type Target = (NotificationConfig, obsyc_config::NotificationGuard);

#[derive(Clone, Copy)]
struct Switches {
    preference: Option<&'static str>,
    enabled_at: u64,
    event_at: Option<u64>,
}

pub(super) struct Plan {
    approvals: obsyc_config::WebhookApprovals,
    switches: Switches,
    channels: Vec<(ChannelGrant, String)>,
    desktop: Option<NotificationConfig>,
    weixin: Option<NotificationConfig>,
}

#[derive(Clone, serde::Serialize)]
pub(super) struct Recipient {
    id: String,
    #[serde(rename = "type")]
    kind: String,
}

impl Recipient {
    pub(super) fn identity(&self) -> (&str, &str) {
        (&self.id, &self.kind)
    }
}

impl Plan {
    pub(super) fn capture(
        config: &AppConfigState,
        snapshot: &Snapshot,
        preference: Option<&'static str>,
    ) -> Option<Self> {
        Self::capture_with_weixin(
            config,
            snapshot,
            preference,
            obsyc_notification::weixin::automatic_recipient,
        )
    }

    fn capture_with_weixin(
        config: &AppConfigState,
        snapshot: &Snapshot,
        preference: Option<&'static str>,
        weixin: impl FnOnce() -> Option<NotificationConfig>,
    ) -> Option<Self> {
        let notification = notification(snapshot);
        if !allows(notification, preference) {
            return None;
        }
        let weixin = weixin();
        let channels: Vec<_> = snapshot
            .notification_channels()
            .grants()
            .filter_map(|(grant, raw)| {
                let target = channel(grant.receipt_id(), raw, config.loaded_project_name())?;
                Some((grant, target.kind))
            })
            .collect();
        let desktop = obsyc_notification::desktop::automatic();
        if desktop.is_none() && channels.is_empty() && weixin.is_none() {
            return None;
        }
        Some(Self {
            approvals: snapshot.webhook_approvals(),
            switches: Switches {
                preference,
                enabled_at: snapshot.notification_switch_revision("enable"),
                event_at: preference.map(|key| snapshot.notification_switch_revision(key)),
            },
            desktop,
            channels,
            weixin,
        })
    }

    pub(super) fn recipients(&self) -> Vec<Recipient> {
        self.channels
            .iter()
            .map(|(grant, kind)| Recipient {
                id: grant.receipt_id(),
                kind: kind.clone(),
            })
            .chain(
                self.desktop
                    .iter()
                    .chain(&self.weixin)
                    .map(|target| Recipient {
                        id: target.id.clone(),
                        kind: target.kind.clone(),
                    }),
            )
            .collect()
    }

    pub(super) fn resolve(
        self,
        config: &AppConfigState,
        snapshot: &Snapshot,
        current: impl Fn(&Snapshot) -> bool + Send + Sync + 'static,
    ) -> Vec<Target> {
        self.resolve_with_weixin(
            config,
            snapshot,
            obsyc_notification::weixin::automatic_recipient,
            current,
        )
    }

    fn resolve_with_weixin(
        self,
        config: &AppConfigState,
        snapshot: &Snapshot,
        weixin: impl FnOnce() -> Option<NotificationConfig>,
        current: impl Fn(&Snapshot) -> bool + Send + Sync + 'static,
    ) -> Vec<Target> {
        let switches = self.switches;
        if !switches.enabled(snapshot) {
            return Vec::new();
        }
        // Resolve in plan order. Only grants captured before the event can
        // yield a target, even if accounts have since been added or reordered.
        let channels = snapshot.notification_channels();
        let opened: Vec<_> = self
            .channels
            .into_iter()
            .filter_map(|(grant, _)| {
                let raw = channels.resolve(&grant)?;
                let target = channel(grant.receipt_id(), raw, config.loaded_project_name())?;
                Some((grant, target))
            })
            .collect();
        let binding = weixin().filter(|target| Some(target) == self.weixin.as_ref());
        let desktop = self.desktop.filter(obsyc_notification::desktop::current);
        // Reading credentials and live bindings can block. Check again after
        // opening, and at every actual submission, including after edit/undo.
        let latest = config.snapshot();
        if !switches.enabled(&latest) {
            return Vec::new();
        }
        let channels = latest.notification_channels();
        let current = Arc::new(current);
        opened
            .into_iter()
            .filter(|(grant, _)| channels.resolve(grant).is_some())
            .map(|(grant, target)| (Some(grant), target))
            .chain(desktop.map(|target| (None, target)))
            .chain(binding.map(|target| (None, target)))
            .map(|(grant, target)| {
                let current = Arc::clone(&current);
                let guard = config.notification_guard_with_approvals(
                    self.approvals.clone(),
                    move |snapshot| {
                        switches.enabled(snapshot)
                            && grant.as_ref().is_none_or(|grant| {
                                snapshot.notification_channels().resolve(grant).is_some()
                            })
                            && current(snapshot)
                    },
                );
                (target, guard)
            })
            .collect()
    }
}

impl Switches {
    fn enabled(&self, snapshot: &Snapshot) -> bool {
        allows(notification(snapshot), self.preference)
            && self.enabled_at == snapshot.notification_switch_revision("enable")
            && self.event_at
                == self
                    .preference
                    .map(|key| snapshot.notification_switch_revision(key))
    }
}

pub(super) fn notification(snapshot: &Snapshot) -> &Value {
    &snapshot.value["settings"]["externalNotification"]
}

pub(super) fn allows(notification: &Value, preference: Option<&str>) -> bool {
    let delivery = &notification["delivery"];
    notification_preference(delivery, "enable")
        && preference.is_none_or(|key| notification_preference(delivery, key))
}

fn channel(id: String, raw: &Value, project: Option<&str>) -> Option<NotificationConfig> {
    // Only legacy transports default to enabled when the flag is absent.
    if raw["enabled"] == false
        || (matches!(raw["type"].as_str(), Some("telegram" | "bark")) && raw["enabled"] != true)
    {
        return None;
    }
    let mut opened = obsyc_config::notification(project.unwrap_or_default(), raw).ok()?;
    // Open with the original AAD first. The projected ID is only for receipts.
    opened
        .as_object_mut()?
        .insert("id".into(), Value::String(id));
    let target: NotificationConfig = serde_json::from_value(opened).ok()?;
    target.valid_automatic_destination().then_some(target)
}

#[cfg(test)]
pub(crate) fn approve_local_receivers(config: &AppConfigState) {
    let snapshot = config.snapshot();
    for (grant, raw) in snapshot.notification_channels().grants() {
        let Some(target) = channel(grant.receipt_id(), raw, config.loaded_project_name()) else {
            continue;
        };
        if target.kind == "customWebhook" {
            let url = target.url.unwrap();
            assert!(url.starts_with("http://127.0.0.1:"));
            let spec = obsyc_config::WebhookSpec::new(
                target.id,
                url,
                target.headers.unwrap_or_default(),
                target.body.unwrap(),
            );
            config.private_webhook_access(&spec, Some(true)).unwrap();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    // App tests can model receipt identity but cannot mint an automatic grant.
    fn weixin_fixture(id: &str) -> NotificationConfig {
        serde_json::from_value(json!({"id":id,"type":"clawbotLive"})).unwrap()
    }

    #[test]
    fn weixin_plans_preserve_opaque_ids_and_reject_missing_or_replaced_targets() {
        let root = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
        let config = AppConfigState::open(&root, &root);
        config
            .commit(
                0,
                json!({
                    "version":"1.0","instances":[],
                    "settings":{"externalNotification":{"delivery":{"enable":true}}},
                }),
            )
            .unwrap();
        let snapshot = config.snapshot();
        for preference in [
            None,
            Some("sendOnRadiantCatch"),
            Some("sendWhenComplete"),
            Some("sendWhenError"),
        ] {
            let collect = |after: Option<&str>| {
                let plan = Plan::capture_with_weixin(&config, &snapshot, preference, || {
                    Some(weixin_fixture("bound:b"))
                })
                .unwrap();
                assert_eq!(plan.recipients()[0].identity(), ("bound:b", "clawbotLive"));
                plan.resolve_with_weixin(&config, &snapshot, || after.map(weixin_fixture), |_| true)
            };
            let accepted = collect(Some("bound:b"));
            assert_eq!(accepted.len(), 1);
            assert_eq!(accepted[0].0.kind, "clawbotLive");
            assert_eq!(accepted[0].0.id, "bound:b");
            assert!(collect(Some("bound:a")).is_empty());
            assert!(collect(None).is_empty());
        }
        drop(config);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn malformed_channels_are_ineligible() {
        for raw in [json!(42), json!("bad"), json!([]), Value::Null] {
            assert!(channel("__legacy_channel_idx_0__".into(), &raw, Some("Obsyc")).is_none());
        }
    }

    #[test]
    fn locked_header_and_disabled_channel_are_ineligible() {
        let mut raw = json!({"id":"a","type":"customWebhook","url":"enc:v1:JSwhXT11e2YjMSIsJCUqYEQjFwA8DBA=","body":"{}"});
        assert_eq!(
            channel("a".into(), &raw, Some("Obsyc"))
                .unwrap()
                .url
                .as_deref(),
            Some("https://example.invalid")
        );
        raw["headers"] = json!("enc:v1:!!");
        assert!(channel("a".into(), &raw, Some("Obsyc")).is_none());
        raw["headers"] = json!("X-Test: sample");
        raw["enabled"] = json!(false);
        assert!(channel("a".into(), &raw, Some("Obsyc")).is_none());
    }

    #[test]
    fn revocation_during_destination_lookup_wins_over_a_stale_snapshot() {
        let root = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
        let config = AppConfigState::open(&root, &root);
        let settings = |enabled| {
            json!({
                "version":"1.0", "instances":[],
                "settings":{"externalNotification":{
                    "delivery":{"enable":true},
                    "configs":[
                        {"id":"a","enabled":enabled,"type":"customWebhook","url":"http://127.0.0.1:1","body":"{}"},
                        {"id":"b","type":"customWebhook","url":"http://127.0.0.1:2","body":"{}"}
                    ]
                }}
            })
        };
        let rev = config.commit(0, settings(true)).unwrap();
        let snapshot = config.snapshot();
        let plan = Plan::capture_with_weixin(&config, &snapshot, None, || None).unwrap();
        // Hold the binding lookup open across two writes. Synchronize on
        // their completion rather than assuming a particular storage latency.
        let targets = std::thread::scope(|scope| {
            let (begin, started) = std::sync::mpsc::sync_channel(0);
            let (done, committed) = std::sync::mpsc::sync_channel(0);
            let writer = &config;
            scope.spawn(move || {
                started.recv().unwrap();
                let rev = writer.commit(rev, settings(false)).unwrap();
                writer.commit(rev, settings(true)).unwrap();
                done.send(()).unwrap();
            });
            plan.resolve_with_weixin(
                &config,
                &snapshot,
                || {
                    begin.send(()).unwrap();
                    committed.recv().unwrap();
                    None
                },
                |_| true,
            )
        });
        assert_eq!(
            targets
                .iter()
                .map(|(c, _)| c.id.as_str())
                .collect::<Vec<_>>(),
            ["b"]
        );
        drop(config);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn telegram_requires_opt_in_and_does_not_restore_an_old_topic_grant() {
        let root = tempfile::tempdir().unwrap();
        let config = AppConfigState::open(root.path(), root.path());
        let mut raw = json!({"type":"telegram", "id":"tg", "botToken":"654321:synthetic-test-token-here",
                              "chatId":"-7654321", "messageThreadId":"23"});
        assert!(channel("tg".into(), &raw, None).is_none());
        raw["enabled"] = json!(true);
        assert!(channel("tg".into(), &raw, None).is_some());
        let settings = |item: Value| json!({"version":"1.0", "instances":[],
            "settings":{"externalNotification":{"delivery":{"enable":true},"configs":[item]}}});
        let rev = config.commit(0, settings(raw.clone())).unwrap();
        let plan = Plan::capture_with_weixin(&config, &config.snapshot(), None, || None).unwrap();
        let mut changed = raw.clone();
        changed["messageThreadId"] = json!("24");
        let rev = config.commit(rev, settings(changed)).unwrap();
        config.commit(rev, settings(raw)).unwrap();
        assert!(plan.resolve_with_weixin(&config, &config.snapshot(), || None, |_| true).is_empty());
    }

    #[test]
    fn bark_requires_opt_in_and_does_not_restore_an_old_grant_after_changes() {
        let root = tempfile::tempdir().unwrap();
        let config = AppConfigState::open(root.path(), root.path());
        let mut raw = json!({"type":"bark", "id":"bk", "deviceKey":"SyntheticBarkDeviceKey22",
                              "group":"Obsyc", "level":"timeSensitive"});
        assert!(channel("bk".into(), &raw, None).is_none());
        raw["enabled"] = json!(true);
        assert!(channel("bk".into(), &raw, None).is_some());
        let settings = |item: Value| json!({"version":"1.0", "instances":[],
            "settings":{"externalNotification":{"delivery":{"enable":true},"configs":[item]}}});
        let rev = config.commit(0, settings(raw.clone())).unwrap();
        let plan = Plan::capture_with_weixin(&config, &config.snapshot(), None, || None).unwrap();
        let mut changed = raw.clone();
        changed["level"] = json!("passive");
        let rev = config.commit(rev, settings(changed)).unwrap();
        config.commit(rev, settings(raw)).unwrap();
        assert!(plan.resolve_with_weixin(&config, &config.snapshot(), || None, |_| true).is_empty());
    }

    #[tokio::test]
    async fn mixed_grants_keep_the_original_recipients_but_only_submit_authorized_targets() {
        use crate::delivery_history::{notification_delivery_history, track, Source};
        use axum::{routing::post, Router};

        let root = tempfile::tempdir().unwrap();
        let config = AppConfigState::open(root.path(), root.path());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let settings = json!({
            "version":"1.0", "instances":[],
            "settings":{"externalNotification":{
                "delivery":{"enable":true},
                "configs":[
                    {"id":"private-qq","type":"qqBot","appId":"bot","appSecret":"private-secret","userOpenid":"private-user"},
                    {"id":"private-max","type":"serverChanMax","sendKey":"scx-310529-Ab3Ab3Ab3Ab3Ab3Ab3Ab3Ab3"},
                    {"id":"private-tele","type":"telegram","enabled":true,"botToken":"123456:private-telegram-sentinel","chatId":"-100234567890","messageThreadId":"7186"},
                    {"id":"private-bark","type":"bark","enabled":true,"deviceKey":"PrivateBarkSentinelKey22","group":"Obsyc","level":"timeSensitive"},
                    {"id":"private-hook","type":"customWebhook","url":url,"body":"{}"}
                ]
            }}
        });
        let rev = config.commit(0, settings.clone()).unwrap();
        approve_local_receivers(&config);
        let mut plan = Plan::capture_with_weixin(&config, &config.snapshot(), None, || {
            Some(weixin_fixture("private-wx"))
        })
        .unwrap();
        // A test permit must never authorize automatic delivery. The actual desktop
        // grant is exercised by the isolated host in tests/desktop.rs.
        plan.desktop = Some(obsyc_notification::desktop::sample());
        let recipients = plan.recipients();
        assert!(recipients
            .iter()
            .any(|r| r.identity() == ("private-wx", "clawbotLive")));

        // Restoring the original credentials must not revive an outstanding grant.
        let mut rotated = settings.clone();
        let channels = &mut rotated["settings"]["externalNotification"]["configs"];
        channels[0]["appSecret"] = json!("private-replacement");
        channels[1]["sendKey"] = json!("scx-314159-Qw8Er7Ty6Ui5Op4As3Df2Gh1");
        channels[2]["chatId"] = json!("-100234567891");
        channels[3]["deviceKey"] = json!("ReplacedBarkSentinelKey22");
        let rev = config.commit(rev, rotated).unwrap();
        config.commit(rev, settings).unwrap();
        let targets = plan.resolve_with_weixin(
            &config,
            &config.snapshot(),
            || Some(weixin_fixture("replacement-wx")),
            |_| true,
        );
        assert_eq!(targets.len(), 1);
        assert_eq!(targets[0].0.kind, "customWebhook");
        assert_eq!(targets[0].0.url.as_deref(), Some(url.as_str()));

        let router = Router::new().route("/", post(|| async { "ok" }));
        let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
        let request = uuid::Uuid::new_v4();
        let results = track(
            &config,
            request,
            Source::Shopping,
            None,
            recipients.iter().map(Recipient::identity),
            crate::delivery::dispatch(targets, "private-title".into(), "private-body".into(), None),
        )
        .await;
        server.abort();
        assert_eq!(results.len(), 1);
        assert!(results[0].accepted());
        let history = serde_json::to_value(notification_delivery_history(&config)).unwrap();
        assert_eq!(history["tests"], json!([]));
        let entry = &history["automatic"][0];
        assert_eq!(entry["requestId"], request.to_string());
        assert_eq!(entry["source"], "shopping");
        let mut outcomes = entry["channels"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| (c["type"].as_str().unwrap(), c["status"].as_str().unwrap()))
            .collect::<Vec<_>>();
        outcomes.sort_unstable();
        assert_eq!(
            outcomes,
            [
                ("bark", "not_attempted"),
                ("clawbotLive", "not_attempted"),
                ("customWebhook", "accepted"),
                ("qqBot", "not_attempted"),
                ("serverChanMax", "not_attempted"),
                ("systemNotification", "not_attempted"),
                ("telegram", "not_attempted"),
            ]
        );
        let serialized = history.to_string();
        for sensitive in ["private-", "scx-", "127.0.0.1", "-100234567890", "PrivateBarkSentinel"] {
            assert!(!serialized.contains(sensitive));
        }
    }

    #[tokio::test]
    async fn private_webhook_tests_and_automatic_delivery_require_the_same_local_approval() {
        use axum::{routing::post, Router};
        let dir = tempfile::tempdir().unwrap();
        let host = AppConfigState::open(dir.path(), dir.path());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/notify", listener.local_addr().unwrap());
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let api = Router::new().fallback(post(move || async move {
            tx.send(()).unwrap();
        }));
        let server = tokio::spawn(async move { axum::serve(listener, api).await.unwrap() });
        let hook = json!({"id":"local", "type":"customWebhook", "url":url, "body":"{}"});
        host.commit(
            0,
            json!({"version":"1.0","instances":[],
                "settings":{"externalNotification":{"delivery":{"enable":true},"configs":[hook]}}
            }),
        )
        .unwrap();
        let sample =
            |value| crate::test_notification(&host, serde_json::from_value(value).unwrap(), None);
        let automatic = || {
            let snapshot = host.snapshot();
            let targets = Plan::capture_with_weixin(&host, &snapshot, None, || None)
                .unwrap()
                .resolve_with_weixin(&host, &snapshot, || None, |_| true);
            crate::delivery::dispatch(targets, "test".into(), "ok".into(), None)
        };
        assert!(!sample(hook.clone()).await.accepted());
        assert!(!automatic().await[0].accepted());
        assert!(rx.try_recv().is_err());
        approve_local_receivers(&host);
        let queued = Plan::capture_with_weixin(&host, &host.snapshot(), None, || None).unwrap();
        let spec = obsyc_config::WebhookSpec::new(
            "local".into(),
            url.clone(),
            String::new(),
            "{}".into(),
        );
        host.private_webhook_access(&spec, Some(false)).unwrap();
        approve_local_receivers(&host);
        let old = queued.resolve_with_weixin(&host, &host.snapshot(), || None, |_| true);
        assert!(
            !crate::delivery::dispatch(old, "test".into(), "old".into(), None).await[0].accepted()
        );
        assert!(rx.try_recv().is_err());
        assert!(sample(hook.clone()).await.accepted());
        assert!(automatic().await[0].accepted());
        rx.try_recv().unwrap();
        rx.try_recv().unwrap();
        for (field, value) in [
            ("id", "other"),
            ("headers", "X-Other: 1"),
            ("body", "[]"),
            ("url", &format!("{url}/other")),
        ] {
            let mut draft = hook.clone();
            draft[field] = json!(value);
            assert!(!sample(draft).await.accepted(), "{field}");
        }
        assert!(rx.try_recv().is_err());
        server.abort();
    }

    #[tokio::test]
    async fn queued_targets_keep_only_their_original_grants_at_submission() {
        use axum::{extract::OriginalUri, response::Redirect, routing::post, Router};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let router = Router::new()
            .route(
                "/redirect",
                post(|| async { Redirect::temporary("/other") }),
            )
            .fallback(post(move |uri: OriginalUri| async move {
                tx.send(uri.path().to_owned()).unwrap();
            }));
        let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
        let root = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
        let config = Arc::new(AppConfigState::open(&root, &root));
        let hook = |id: &str| json!({"id":id,"type":"customWebhook","url":format!("{base}/{id}"),"body":"{}"});
        let settings = json!({
            "version":"1.0","instances":[],
            "settings":{"externalNotification":{
                "delivery":{"enable":true,"sendOnRadiantCatch":true},
                "configs":[hook("a"), hook("b")]
            }}
        });
        let save = |value| config.commit(config.snapshot().revision, value).unwrap();
        for (edit, expected) in [
            ("unchanged", vec!["/a", "/b"]),
            ("off", vec![]),
            ("off_on", vec![]),
            ("event_off_on", vec![]),
            ("disable_a", vec!["/b"]),
            ("replace_restore", vec!["/b"]),
            ("rename_add", vec!["/a", "/b"]),
        ] {
            save(settings.clone());
            approve_local_receivers(&config);
            let snapshot = config.snapshot();
            let plan =
                Plan::capture_with_weixin(&config, &snapshot, Some("sendOnRadiantCatch"), || None)
                    .unwrap();
            let targets = plan.resolve_with_weixin(&config, &snapshot, || None, |_| true);
            // The original targets are already prepared. Do not resolve again.
            let mut next = settings.clone();
            let notification = &mut next["settings"]["externalNotification"];
            match edit {
                "off" | "off_on" => notification["delivery"]["enable"] = json!(false),
                "event_off_on" => notification["delivery"]["sendOnRadiantCatch"] = json!(false),
                "disable_a" => notification["configs"][0]["enabled"] = json!(false),
                "replace_restore" => notification["configs"][0]["url"] = json!(format!("{base}/x")),
                "rename_add" => {
                    notification["configs"][0]["name"] = json!("renamed");
                    notification["configs"]
                        .as_array_mut()
                        .unwrap()
                        .push(hook("new"));
                }
                _ => {}
            }
            save(next);
            if matches!(edit, "off_on" | "event_off_on" | "replace_restore") {
                save(settings.clone());
            }
            let results =
                crate::delivery::dispatch(targets, "test".into(), "ok".into(), None).await;
            assert_eq!(results.len(), 2);
            for result in results {
                let (id, _, evidence) = result.evidence();
                let receipt = serde_json::to_value(evidence).unwrap();
                if expected.contains(&format!("/{id}").as_str()) {
                    assert!(result.accepted(), "{edit} {id}");
                } else {
                    assert_eq!(receipt["status"], "not_attempted", "{edit} {id}");
                    assert_eq!(receipt["currentSegment"]["state"], "not_started");
                }
            }
            let mut seen = Vec::new();
            while let Ok(path) = rx.try_recv() {
                seen.push(path);
            }
            seen.sort();
            assert_eq!(seen, expected, "{edit}");
        }
        let mut redirect = settings.clone();
        redirect["settings"]["externalNotification"]["configs"] = json!([hook("redirect")]);
        save(redirect);
        approve_local_receivers(&config);
        let snapshot = config.snapshot();
        let targets = Plan::capture_with_weixin(&config, &snapshot, None, || None)
            .unwrap()
            .resolve_with_weixin(&config, &snapshot, || None, |_| true);
        let results = crate::delivery::dispatch(targets, "test".into(), "ok".into(), None).await;
        let receipt = serde_json::to_value(&results[0]).unwrap();
        assert_eq!(receipt["safeErrorCode"], "webhook_http_error");
        assert!(
            rx.try_recv().is_err(),
            "a redirect must not replay the POST"
        );
        let sample = serde_json::from_value(hook("other")).unwrap();
        let manual = crate::test_notification(&config, sample, None).await;
        let receipt = serde_json::to_value(manual).unwrap();
        assert_eq!(receipt["safeErrorCode"], "private_webhook_denied");
        assert_eq!(receipt["currentSegment"]["state"], "not_started");
        assert!(rx.try_recv().is_err());
        server.abort();
        drop(config);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn final_check_observes_saves_during_the_runtime_probe() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let root = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
        let config = Arc::new(AppConfigState::open(&root, &root));
        for revoke in [false, true] {
            let host = Arc::clone(&config);
            let probes = AtomicUsize::new(0);
            let guard = config.notification_guard(move |snapshot| {
                if snapshot.value["settings"]["revoked"] == true {
                    return false;
                }
                let probe = probes.fetch_add(1, Ordering::Relaxed);
                if probe < 3 {
                    let value = json!({
                        "version":"1.0","instances":[],
                        "settings":{"name":probe,"revoked":revoke}
                    });
                    host.commit(snapshot.revision, value).unwrap();
                }
                true
            });
            assert_eq!(guard.try_start(|| true, || true), (!revoke).then_some(true));
        }
        let guard = config.notification_guard(|_| true);
        assert!(guard.try_start(|| false, || ()).is_none());
        drop(config);
        assert!(guard.try_start(|| true, || ()).is_none());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn total_and_event_switch_changes_invalidate_only_related_plans() {
        let root = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
        let config = AppConfigState::open(&root, &root);
        let settings = |enable, catch| {
            json!({
                "version":"1.0", "instances":[],
                "settings":{"externalNotification":{
                    "delivery":{"enable":enable,"sendOnRadiantCatch":catch},
                    "configs":[{"id":"hook","type":"customWebhook","url":"http://127.0.0.1:1","body":"{}"}]
                }}
            })
        };
        let rev = config.commit(0, settings(true, true)).unwrap();
        let snapshot = config.snapshot();
        let catch = Plan::capture(&config, &snapshot, Some("sendOnRadiantCatch")).unwrap();
        let progress = Plan::capture(&config, &snapshot, None).unwrap();
        let rev = config.commit(rev, settings(true, false)).unwrap();
        let rev = config.commit(rev, settings(true, true)).unwrap();
        let snapshot = config.snapshot();
        assert!(catch.resolve(&config, &snapshot, |_| true).is_empty());
        assert_eq!(progress.resolve(&config, &snapshot, |_| true).len(), 1);
        let progress = Plan::capture(&config, &snapshot, None).unwrap();
        let rev = config.commit(rev, settings(false, true)).unwrap();
        assert!(Plan::capture(&config, &config.snapshot(), None).is_none());
        config.commit(rev, settings(true, true)).unwrap();
        assert!(progress
            .resolve(&config, &config.snapshot(), |_| true)
            .is_empty());
        drop(config);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn server_chan_max_destination_requires_valid_key_and_tracks_revision() {
        let root = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
        let config = AppConfigState::open(&root, &root);
        let key = "scx-310529-Ab3Ab3Ab3Ab3Ab3Ab3Ab3Ab3";
        let replacement = "scx-314159-Qw8Er7Ty6Ui5Op4As3Df2Gh1";
        let settings = |key: &str| {
            json!({
                "version":"1.0", "instances":[],
                "settings":{"externalNotification":{
                    "delivery":{"enable":true},
                    "configs":[
                        {"id":"scm","type":"serverChanMax","enabled":true,"sendKey":key},
                        {"id":"bad","type":"serverChanMax","enabled":true,"sendKey":"bad-key"},
                        {"id":"off","type":"serverChanMax","enabled":false,"sendKey":key}
                    ]
                }}
            })
        };
        let rev = config.commit(0, settings(key)).unwrap();
        let snapshot = config.snapshot();
        let plan = Plan::capture_with_weixin(&config, &snapshot, None, || None).unwrap();
        let targets = plan.resolve_with_weixin(&config, &snapshot, || None, |_| true);
        assert_eq!(targets.len(), 1);
        assert_eq!(targets[0].0.id, "scm");
        assert_eq!(targets[0].0.kind, "serverChanMax");
        assert_eq!(targets[0].0.send_key.as_deref(), Some(key));

        let stale = Plan::capture_with_weixin(&config, &snapshot, None, || None).unwrap();
        config.commit(rev, settings(replacement)).unwrap();
        assert!(stale
            .resolve_with_weixin(&config, &config.snapshot(), || None, |_| true)
            .is_empty());
        drop(config);
        std::fs::remove_dir_all(root).unwrap();

        let root = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
        let config = AppConfigState::open(&root, &root);
        config
            .commit(
                0,
                json!({
                    "version":"1.0", "instances":[],
                    "settings":{"externalNotification":{
                        "delivery":{"enable":true},
                        "configs":[
                            {"id":"bad","type":"serverChanMax","enabled":true,"sendKey":"bad-key"},
                            {"id":"off","type":"serverChanMax","enabled":false,"sendKey":key}
                        ]
                    }}
                }),
            )
            .unwrap();
        let snapshot = config.snapshot();
        assert!(Plan::capture_with_weixin(&config, &snapshot, None, || None).is_none());
        drop(config);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[tokio::test]
    async fn history_limit_does_not_reduce_or_reorder_planned_channels() {
        use crate::delivery_history::{notification_delivery_history, track, Source};
        use axum::{http::Uri, Router};
        use std::sync::Mutex;

        let root = tempfile::tempdir().unwrap();
        let config = AppConfigState::open(root.path(), root.path());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let config_for = |slots: Vec<usize>| {
            let configs: Vec<_> = slots
                .iter()
                .map(|i| {
                    json!({
                        "id":format!("slot-{i}"), "type":"customWebhook",
                        "url":format!("http://{address}/{i}"), "body":"{}"
                    })
                })
                .collect();
            json!({
                "version":"1.0", "instances":[],
                "settings":{"externalNotification":{"delivery":{"enable":true},"configs":configs}}
            })
        };
        let rev = config.commit(0, config_for((0..64).collect())).unwrap();
        approve_local_receivers(&config);
        let extra = weixin_fixture("wx-extra");
        let mut plan = Plan::capture_with_weixin(&config, &config.snapshot(), None, || {
            Some(extra.clone())
        })
        .unwrap();
        plan.desktop = None;
        let recipients = plan.recipients();
        // A display reorder preserves existing explicit grants.
        config
            .commit(rev, config_for((0..64).rev().collect()))
            .unwrap();
        let targets =
            plan.resolve_with_weixin(&config, &config.snapshot(), || Some(extra.clone()), |_| {
                true
            });
        assert_eq!(recipients.len(), 65);
        assert_eq!(targets.len(), 65);
        for (index, (recipient, (target, _))) in recipients[..64]
            .iter()
            .zip(&targets[..64])
            .enumerate()
        {
            assert_eq!(recipient.id, format!("slot-{index}"));
            assert_eq!(target.id, recipient.id);
        }
        assert_eq!(recipients[64].id, "wx-extra");
        assert_eq!(targets[64].0.id, "wx-extra");

        let received = Arc::new(Mutex::new(Vec::new()));
        let log = received.clone();
        let router = Router::new().fallback(move |uri: Uri| {
            log.lock()
                .unwrap()
                .push(uri.path()[1..].parse::<usize>().unwrap());
            async { "ok" }
        });
        let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
        let results = track(
            &config,
            uuid::Uuid::new_v4(),
            Source::Shopping,
            None,
            recipients.iter().map(Recipient::identity),
            crate::delivery::dispatch(targets, "title".into(), "body".into(), None),
        )
        .await;
        server.abort();
        assert_eq!(results.len(), 65);
        assert!(results[..64].iter().all(|r| r.accepted()));
        let mut paths = received.lock().unwrap().clone();
        paths.sort_unstable();
        assert_eq!(paths, (0..64).collect::<Vec<_>>());
        let history = serde_json::to_value(notification_delivery_history(&config)).unwrap();
        let entry = &history["automatic"][0];
        assert_eq!(entry["omittedChannels"], 1);
        assert_eq!(entry["channels"].as_array().unwrap().len(), 64);
    }
}

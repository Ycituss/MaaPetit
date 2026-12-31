use obsyc_app::*;
use obsyc_config::AppConfigState;
use obsyc_notification::desktop::{self, Capability, Desktop, Outcome};
use serde_json::json;
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

static SHOWS: AtomicUsize = AtomicUsize::new(0);
static MODE: AtomicUsize = AtomicUsize::new(0);
struct Mock;
impl Desktop for Mock {
    fn capability(&self) -> Capability {
        if MODE.load(SeqCst) == 4 {
            Capability::Pending
        } else if MODE.load(SeqCst) == 1 {
            Capability::Denied
        } else {
            Capability::Ready
        }
    }
    fn register(&self) -> Result<(), &'static str> {
        Ok(())
    }
    fn save(&self, enabled: bool) -> Result<(), &'static str> {
        if !enabled && MODE.load(SeqCst) == 6 {
            return Err("Save failed");
        }
        Ok(())
    }
    fn show(&self, _: &str, _: &str, _: bool, authorize: &mut dyn FnMut() -> bool) -> Outcome {
        if MODE.load(SeqCst) == 3 {
            return Outcome::Unavailable;
        }
        if MODE.load(SeqCst) == 5 {
            desktop::settings(Some(false), false).unwrap();
        }
        if !authorize() {
            return Outcome::Revoked;
        }
        SHOWS.fetch_add(1, SeqCst);
        match MODE.load(SeqCst) {
            2 => Outcome::Unconfirmed,
            3 => Outcome::Unavailable,
            _ => Outcome::Accepted,
        }
    }
}
fn start(config: &AppConfigState) -> String {
    let plan = begin_subscription_notification(config, SubscriptionKind::Shopping).unwrap();
    serde_json::to_value(plan).unwrap()["token"]
        .as_str()
        .unwrap()
        .into()
}
async fn finish(config: &AppConfigState, token: &str) -> serde_json::Value {
    let result = serde_json::to_value(
        submit_subscription_notification(
            config,
            token,
            "private-title".into(),
            "private-body".into(),
        )
        .await,
    )
    .unwrap();
    cancel_subscription_notification(token);
    result
}
#[tokio::test]
async fn desktop_is_local_revocable_and_independent() {
    let root = tempfile::tempdir().unwrap();
    let config = AppConfigState::open(root.path(), root.path());
    assert!(desktop::automatic().is_none());
    let forged = json!({"type":"systemNotification","id":"desktop","desktop":"Test"});
    let settings = |enable: bool, configs: serde_json::Value| json!({"version":"1.0","instances":[],"settings":{"externalNotification":{"delivery":{"enable":enable},"configs":configs}}});
    let rev = config.commit(0, settings(false, json!([forged]))).unwrap();
    let imported = || serde_json::from_value(forged.clone()).unwrap();
    assert!(!test_notification(&config, imported(), None)
        .await
        .accepted());
    desktop::install(Mock, false);
    MODE.store(4, SeqCst);
    assert!(desktop::settings(Some(true), false).unwrap().0);
    assert!(desktop::automatic().is_none());
    assert!(test_notification(&config, desktop::sample(), None)
        .await
        .accepted());
    desktop::settings(Some(false), false).unwrap();
    MODE.store(0, SeqCst);
    assert!(test_notification(&config, desktop::sample(), None)
        .await
        .accepted());
    assert!(!test_notification(
        &config,
        serde_json::from_value(forged.clone()).unwrap(),
        None
    )
    .await
    .accepted());
    let rev = config
        .commit(rev, settings(true, json!([forged.clone()])))
        .unwrap();
    assert!(!subscription_notification_available(&config));
    desktop::settings(Some(true), false).unwrap();
    assert!(desktop::current(&desktop::automatic().unwrap()));
    assert!(!desktop::current(&desktop::sample()));
    let batch = obsyc_notification::send_external_notifications_v2(
        vec![imported()],
        "private-title".into(),
        "private-body".into(),
    )
    .await;
    assert!(!batch[0].accepted());
    let token = start(&config);
    desktop::settings(Some(false), false).unwrap();
    desktop::settings(Some(true), false).unwrap();
    assert_eq!(finish(&config, &token).await, json!([]));
    let token = start(&config);
    MODE.store(1, SeqCst);
    assert!(!subscription_notification_available(&config));
    MODE.store(0, SeqCst);
    assert_eq!(finish(&config, &token).await, json!([]));
    for (mode, status) in [(0, "accepted"), (2, "unknown"), (3, "failed")] {
        MODE.store(mode, SeqCst);
        assert_eq!(finish(&config, &start(&config)).await[0]["status"], status);
    }
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move {
        axum::serve(
            listener,
            axum::Router::new().route("/", axum::routing::post(|| async { "ok" })),
        )
        .await
        .unwrap()
    });
    config
        .commit(
            rev,
            settings(
                true,
                json!([{"id":"shop","type":"customWebhook","url":url,"body":r#"{"title":"{title}","content":"{content}"}"#}]),
            ),
        )
        .unwrap();
    let spec = obsyc_config::WebhookSpec::new(
        "shop".into(), url.to_string(), String::new(), r#"{"title":"{title}","content":"{content}"}"#.into(),
    );
    config.private_webhook_access(&spec, Some(true)).unwrap();
    let mixed = finish(&config, &start(&config)).await;
    assert_eq!(mixed[0]["status"], "accepted");
    assert_eq!(mixed[1]["status"], "failed");
    assert_eq!(mixed[1]["currentSegment"]["state"], "not_started");
    let before = SHOWS.load(SeqCst);
    MODE.store(5, SeqCst);
    let revoked = finish(&config, &start(&config)).await;
    assert_eq!(revoked[0]["status"], "accepted");
    assert_eq!(revoked[1]["status"], "not_attempted");
    assert_eq!(SHOWS.load(SeqCst), before);
    MODE.store(6, SeqCst);
    desktop::settings(Some(true), false).unwrap();
    assert!(desktop::settings(Some(false), false).is_err());
    assert!(!desktop::settings(None, false).unwrap().0);
    assert!(desktop::automatic().is_none());
    server.abort();
    let history = serde_json::to_value(notification_delivery_history(&config)).unwrap();
    let automatic = history["automatic"].as_array().unwrap();
    for (entry, desktop_status) in [(&automatic[0], "not_attempted"), (&automatic[1], "failed")] {
        let channels = entry["channels"].as_array().unwrap();
        assert_eq!(channels.len(), 2);
        assert_eq!(channels[0]["type"], "customWebhook");
        assert_eq!(channels[0]["status"], "accepted");
        assert_eq!(channels[1]["type"], "systemNotification");
        assert_eq!(channels[1]["status"], desktop_status);
    }
    assert!(!history.to_string().contains("private-"));
}

//! Shared submission and settlement for automatic events. The producer owns
//! admission, including whether a stale event should enter history at all.
use crate::{
    automatic_targets::{Plan, Target},
    delivery_history::{self, Source},
};
use obsyc_config::{AppConfigState, Snapshot};
use obsyc_notification::{ChannelDeliveryResult, NotificationConfig};
use uuid::Uuid;

/// A single-use request owns the grant captured at the event, never a fresh plan.
/// Register history before awaiting any statistics so a dropped future is settled.
pub(crate) struct AutomaticDelivery {
    plan: Plan,
    source: Source,
    run_id: Option<Uuid>,
    request_id: Uuid,
}

impl AutomaticDelivery {
    pub(crate) fn new(plan: Plan, source: Source, run_id: Option<Uuid>) -> Self {
        Self {
            plan,
            source,
            run_id,
            request_id: Uuid::new_v4(),
        }
    }

    pub(crate) fn reserved(plan: Plan, source: Source, request_id: Uuid) -> Self {
        Self {
            plan,
            source,
            run_id: None,
            request_id,
        }
    }

    pub(crate) async fn send_text(
        self,
        config: &AppConfigState,
        current: impl Fn(&Snapshot) -> bool + Send + Sync + 'static,
        title: String,
        body: String,
    ) -> Vec<ChannelDeliveryResult> {
        self.submit(
            config,
            current,
            std::future::ready((title, body)),
            |(title, body), _, _| (title, body, None),
        )
        .await
    }

    pub(super) async fn submit<T>(
        self,
        config: &AppConfigState,
        current: impl Fn(&Snapshot) -> bool + Send + Sync + 'static,
        prepare: impl std::future::Future<Output = T>,
        render: impl FnOnce(T, &Snapshot, bool) -> (String, String, Option<String>),
    ) -> Vec<ChannelDeliveryResult> {
        let recipients = self.plan.recipients();
        delivery_history::track(
            config,
            self.request_id,
            self.source,
            self.run_id,
            recipients.iter().map(|target| target.identity()),
            async {
                let facts = prepare.await;
                let snapshot = config.snapshot();
                if !current(&snapshot) {
                    return Vec::new();
                }
                // resolve carries this same predicate into each segment's start guard.
                let targets = self.plan.resolve(config, &snapshot, current);
                if targets.is_empty() {
                    return Vec::new();
                }
                let markdown = targets.iter().any(|(target, _)| uses_qq_markdown(target));
                let (title, body, qq) = render(facts, &snapshot, markdown);
                if title.trim().is_empty() || body.trim().is_empty() {
                    return Vec::new();
                }
                dispatch(targets, title, body, qq).await
            },
        )
        .await
    }
}

fn uses_qq_markdown(target: &NotificationConfig) -> bool {
    target.kind == "qqBot" && target.format.as_deref() == Some("markdown")
}

fn prepare_qq_markdown<'a>(
    channels: impl IntoIterator<Item = &'a mut NotificationConfig>,
    title: &str,
    body: &str,
    mut markdown: Option<String>,
) {
    for target in channels
        .into_iter()
        .filter(|target| uses_qq_markdown(target))
    {
        let rendered = markdown.get_or_insert_with(|| {
            obsyc_notification::report_markdown(&format!("🔔 {title}"), body)
        });
        target.qq_markdown = Some(rendered.clone());
    }
}

pub(crate) async fn dispatch(
    mut channels: Vec<Target>,
    title: String,
    body: String,
    qq_markdown: Option<String>,
) -> Vec<ChannelDeliveryResult> {
    prepare_qq_markdown(
        channels.iter_mut().map(|(target, _)| target),
        &title,
        &body,
        qq_markdown,
    );
    obsyc_notification::send_automatic_notifications(channels, title, body).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use tokio::sync::{mpsc, oneshot};

    #[test]
    fn only_markdown_targets_receive_decorated_notices_once() {
        let mut channels: Vec<obsyc_notification::NotificationConfig> =
            serde_json::from_value(json!([
                {"type":"qqBot","format":"markdown","id":"first"},
                {"type":"qqBot","format":"markdown","id":"second"},
                {"type":"qqBot","format":"plain","id":"plain"},
                {"type":"customWebhook","id":"hook"}
            ]))
            .unwrap();
        for (title, supplied, expected) in [
            ("[Alert]", None, "**🔔 \\[Alert\\]**\n\nJob #1"),
            (
                "✨ Catch ✨",
                Some(obsyc_notification::report_markdown(
                    "✨ Catch ✨",
                    "Job #1",
                )),
                "**✨ Catch ✨**\n\nJob #1",
            ),
            ("Run", Some("**✅ Run**".to_string()), "**✅ Run**"),
        ] {
            prepare_qq_markdown(&mut channels, title, "Job #1", supplied);
            for target in &channels[..2] {
                assert_eq!(target.qq_markdown.as_deref(), Some(expected));
            }
            assert!(
                channels[2..]
                    .iter()
                    .all(|target| target.qq_markdown.is_none())
            );
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Case {
        Delivered,
        MissingStats,
        Cancelled,
        RevokedAfterRender,
        NoTargets,
        Mixed,
        Interrupted,
        InFlight,
    }

    fn history(config: &AppConfigState) -> serde_json::Value {
        let view = serde_json::to_value(crate::notification_delivery_history(config)).unwrap();
        assert_eq!(view["tests"], json!([]));
        assert_eq!(view["automatic"].as_array().unwrap().len(), 1);
        view["automatic"][0].clone()
    }

    async fn exercise(
        source: Source,
        case: Case,
        url: &str,
        held: &mut mpsc::UnboundedReceiver<oneshot::Sender<()>>,
    ) {
        use std::sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
        };

        let root = tempfile::tempdir().unwrap();
        let config = AppConfigState::open(root.path(), root.path());
        let destination = if case == Case::InFlight {
            format!("{url}/hold")
        } else {
            url.to_owned()
        };
        let settings = |enabled| {
            json!({
                "version":"1.0", "instances":[],
                "settings":{"externalNotification":{
                    "delivery":{"enable":enabled},
                    "configs":[
                        {"id":"original","type":"customWebhook","url":destination,
                         "body":r#"{"text":"{content}"}"#},
                        {"id":"rejected","type":"customWebhook","url":format!("{url}/reject"),
                         "body":"{}", "enabled":case == Case::Mixed}
                    ]
                }}
            })
        };
        let rev = config.commit(0, settings(true)).unwrap();
        crate::automatic_targets::approve_local_receivers(&config);
        let plan = Plan::capture(&config, &config.snapshot(), None).unwrap();
        let (run_id, reserved) = match source {
            Source::Shopping | Source::VegetablePrice | Source::StarOrder => {
                (None, Some(Uuid::new_v4()))
            }
            Source::RadiantCatch => (None, None),
            _ => (Some(Uuid::new_v4()), None),
        };
        let delivery = match reserved {
            Some(id) => AutomaticDelivery::reserved(plan, source, id),
            None => AutomaticDelivery::new(plan, source, run_id),
        };
        let request_id = reserved.unwrap_or(delivery.request_id);
        let live = Arc::new(AtomicBool::new(true));
        let guard = live.clone();
        let prepared = async {
            // History must already own the original recipients while facts are pending.
            let entry = history(&config);
            assert_eq!(entry["requestId"], request_id.to_string());
            assert!(entry["finishedAt"].is_null());
            match case {
                Case::Interrupted => std::future::pending().await,
                Case::NoTargets => {
                    config.commit(rev, settings(false)).unwrap();
                    assert!(Plan::capture(&config, &config.snapshot(), None).is_none());
                }
                Case::Cancelled => live.store(false, Ordering::SeqCst),
                _ => {}
            }
            (case != Case::MissingStats).then_some("stats")
        };
        let mut pending = Box::pin(delivery.submit(
            &config,
            move |_| guard.load(Ordering::SeqCst),
            prepared,
            |facts, _, markdown| {
                assert!(!matches!(case, Case::Cancelled | Case::NoTargets));
                assert!(!markdown);
                if case == Case::RevokedAfterRender {
                    live.store(false, Ordering::SeqCst);
                }
                ("title".into(), facts.unwrap_or("fallback").into(), None)
            },
        ));
        if case == Case::Interrupted {
            assert!(futures_util::poll!(pending.as_mut()).is_pending());
            drop(pending);
        } else if case == Case::InFlight {
            let reply = tokio::select! {
                signal = held.recv() => signal.unwrap(),
                _ = &mut pending => panic!("delivery ended before the receiver replied"),
            };
            assert!(history(&config)["finishedAt"].is_null());
            drop(pending);
            let _ = reply.send(());
        } else {
            let results = pending.await;
            let expected = match case {
                Case::Cancelled | Case::NoTargets => (0, 0),
                Case::RevokedAfterRender => (1, 0),
                Case::Mixed => (2, 1),
                _ => (1, 1),
            };
            assert_eq!(
                (
                    results.len(),
                    results.iter().filter(|r| r.accepted()).count()
                ),
                expected
            );
        }
        let entry = history(&config);
        assert_eq!(entry["requestId"], request_id.to_string());
        assert_eq!(entry["source"], json!(source));
        assert_eq!(entry["runId"], json!(run_id.map(|id| id.to_string())));
        assert!(entry["finishedAt"].is_number());
        let mut statuses: Vec<_> = entry["channels"]
            .as_array()
            .unwrap()
            .iter()
            .map(|channel| channel["status"].as_str().unwrap())
            .collect();
        statuses.sort_unstable();
        match case {
            Case::Mixed => assert_eq!(statuses, ["accepted", "failed"]),
            Case::Interrupted | Case::InFlight => {
                assert_eq!(statuses, ["unknown"]);
                assert_eq!(entry["channels"][0]["safeErrorCode"], "interrupted");
            }
            Case::Cancelled | Case::NoTargets | Case::RevokedAfterRender => {
                assert_eq!(statuses, ["not_attempted"]);
            }
            _ => assert_eq!(statuses, ["accepted"]),
        }
    }

    #[tokio::test]
    async fn every_automatic_source_settles_the_original_request_once() {
        use axum::{Json, Router, http::StatusCode, routing::post};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let (tx, mut messages) = mpsc::unbounded_channel();
        let (hold, mut held) = mpsc::unbounded_channel();
        let router = Router::new()
            .route(
                "/",
                post(move |Json(message): Json<serde_json::Value>| async move {
                    tx.send(message).unwrap();
                }),
            )
            .route(
                "/hold",
                post(move |Json(body): Json<serde_json::Value>| async move {
                    assert_eq!(body, json!({"text":"stats"}));
                    let (resume, reply) = oneshot::channel();
                    hold.send(resume).unwrap();
                    let _ = reply.await;
                }),
            )
            .route("/reject", post(|| async { StatusCode::BAD_REQUEST }));
        let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
        for source in [
            Source::Completed,
            Source::Failed,
            Source::Stopped,
            Source::StartFailed,
            Source::FishingProgress,
            Source::TreeChoppingProgress,
            Source::RadiantCatch,
            Source::FishingNoCatch,
            Source::Shopping,
            Source::VegetablePrice,
            Source::StarOrder,
        ] {
            for case in [
                Case::Delivered,
                Case::MissingStats,
                Case::Cancelled,
                Case::RevokedAfterRender,
                Case::NoTargets,
                Case::Mixed,
                Case::Interrupted,
                Case::InFlight,
            ] {
                exercise(source, case, &url, &mut held).await;
                let expected = match case {
                    Case::Delivered | Case::Mixed => Some(json!({"text":"stats"})),
                    Case::MissingStats => Some(json!({"text":"fallback"})),
                    _ => None,
                };
                assert_eq!(
                    messages.try_recv().ok(),
                    expected,
                    "{} {case:?}",
                    json!(source)
                );
                assert!(messages.try_recv().is_err());
            }
        }
        server.abort();
    }
}

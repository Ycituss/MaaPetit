//! The batch owns deadlines, task cancellation and ordered receipts. Each
//! transport receives only its own fields and the shared submission permit.
use super::submission::{before_deadline, Deadline, DeliveryProgress, Failure, Progress};
use super::{
    bark::Bark,
    qq::{send_qq_bot, Qq, QQ_SERVICE},
    serverchan_max::{send_server_chan_max, ServerChanMax},
    telegram::Telegram,
    webhook::{send_webhook, Webhook},
    weixin, ChannelDeliveryResult, DeliveryCode, NotificationConfig, MAX_BATCH_CHANNELS,
    MAX_CONTENT_BYTES, MAX_TITLE_BYTES, QQ_SEND_DEADLINE_SECS,
};
use obsyc_config::NotificationGuard;
use std::{future::Future, sync::Arc, time::Duration};

impl From<NotificationConfig> for Webhook {
    fn from(c: NotificationConfig) -> Self {
        Self {
            id: c.id,
            url: c.url.unwrap_or_default(),
            headers: c.headers.unwrap_or_default(),
            body: c.body.unwrap_or_default(),
        }
    }
}

impl From<NotificationConfig> for Qq {
    fn from(c: NotificationConfig) -> Self {
        Self {
            app_id: c.app_id.unwrap_or_default(),
            app_secret: c.app_secret.unwrap_or_default(),
            user_openid: c.user_openid.unwrap_or_default(),
            markdown: (c.format.as_deref() == Some("markdown"))
                .then(|| c.qq_markdown.unwrap_or_default()),
        }
    }
}

impl From<NotificationConfig> for ServerChanMax {
    fn from(c: NotificationConfig) -> Self {
        Self {
            send_key: c.send_key.unwrap_or_default(),
        }
    }
}

enum Target {
    Webhook(Webhook),
    Qq(Qq),
    Desktop(super::desktop::Permit),
    ServerChanMax(ServerChanMax),
    Telegram(Telegram),
    Bark(Bark),
    Weixin(String, Option<weixin::Permit>),
}

impl Target {
    fn prepare(config: NotificationConfig) -> Result<Self, Failure> {
        if [
            config.url.as_deref(),
            config.headers.as_deref(),
            config.body.as_deref(),
            config.app_secret.as_deref(),
            config.send_key.as_deref(),
            Some(config.bot_token.as_str()),
            Some(config.chat_id.as_str()),
            Some(config.message_thread_id.as_str()),
            Some(config.device_key.as_str()),
            Some(config.group.as_str()),
            Some(config.level.as_str()),
        ]
        .into_iter()
        .flatten()
        .any(obsyc_config::has_sealed_prefix)
        {
            return Err((
                DeliveryCode::InvalidConfig,
                "通知渠道包含尚未解密的锁定密文，无法在当前账户发送".into(),
            ));
        }
        match config.kind.as_str() {
            "customWebhook" => Ok(Self::Webhook(config.into())),
            "qqBot" => Ok(Self::Qq(config.into())),
            "systemNotification" => config
                .desktop
                .map(Self::Desktop)
                .ok_or((DeliveryCode::InvalidConfig, "Missing desktop permit".into())),
            "telegram" => config.telegram().map(Self::Telegram),
            "bark" => config.bark().map(Self::Bark),
            "serverChanMax" => Ok(Self::ServerChanMax(config.into())),
            "clawbotLive" => Ok(Self::Weixin(config.id, config.weixin)),
            _ => Err((DeliveryCode::InvalidConfig, "不支持的通知渠道类型".into())),
        }
    }

    async fn send(
        self,
        message: &Message,
        deadline: Deadline,
        progress: &Progress,
    ) -> Result<(), Failure> {
        let Message {
            title,
            content,
            manual,
        } = message;
        match self {
            Self::Webhook(hook) => send_webhook(&hook, title, content, deadline, progress).await,
            Self::Qq(qq) => {
                let end =
                    deadline.min(Deadline::now() + Duration::from_secs(QQ_SEND_DEADLINE_SECS));
                send_qq_bot(&qq, title, content, end, progress, *manual, QQ_SERVICE).await
            }
            Self::Desktop(permit) => {
                super::desktop::send(permit, title, content, *manual, deadline, progress).await
            }
            Self::Telegram(bot) => bot.send(title, content, deadline, progress).await,
            Self::Bark(bark) => bark.send(title, content, deadline, progress).await,
            Self::ServerChanMax(scm) => {
                send_server_chan_max(&scm, title, content, deadline, progress).await
            }
            Self::Weixin(id, permit) => {
                weixin::deliver(&id, permit, title, content, *manual, deadline, progress).await
            }
        }
    }
}

struct Message {
    title: String,
    content: String,
    manual: bool,
}

fn reject_batch(
    configs: Vec<(NotificationConfig, Option<NotificationGuard>)>,
    message: &str,
) -> Vec<ChannelDeliveryResult> {
    configs
        .into_iter()
        .map(|(config, guard)| {
            let mut progress = DeliveryProgress::shared(guard);
            let inner = Arc::get_mut(&mut progress).expect("unique progress");
            let guard = inner.get_mut().unwrap();
            guard.finish(Err((DeliveryCode::InvalidConfig, message.to_string())));
            guard.snapshot(&config.id, &config.kind, false)
        })
        .collect()
}

pub(super) async fn deliver_batch(
    configs: impl IntoIterator<Item = (NotificationConfig, Option<NotificationGuard>)>,
    title: String,
    content: String,
    manual: bool,
    deadline: Deadline,
) -> Vec<ChannelDeliveryResult> {
    let configs: Vec<_> = configs.into_iter().collect();
    // Existing host-authorized channels may exceed the new creation limit.
    // Keep their grants, deadline and bounded execution, even for legacy batches.
    if configs.len() > MAX_BATCH_CHANNELS && configs.iter().any(|(_, guard)| guard.is_none()) {
        return reject_batch(configs, "通知渠道数量超过上限");
    }
    if title.len() > MAX_TITLE_BYTES || content.len() > MAX_CONTENT_BYTES {
        return reject_batch(configs, "通知标题或正文超过长度上限");
    }
    let message = Arc::new(Message {
        title,
        content,
        manual,
    });
    let jobs = configs.into_iter().map(|(config, guard)| {
        let message = Arc::clone(&message);
        let id = config.id.clone();
        let kind = config.kind.clone();
        // Direct IPC batches carry caller-supplied text and no host grant.
        let target = if matches!(kind.as_str(), "telegram" | "bark") && !manual && guard.is_none() {
            Err(super::submission::interrupted())
        } else {
            Target::prepare(config)
        };
        Job {
            id,
            kind,
            guard,
            send: move |progress: Progress| async move {
                target?.send(&message, deadline, &progress).await
            },
        }
    });
    execute(jobs, deadline).await
}

pub(super) struct Job<F> {
    pub(super) id: String,
    pub(super) kind: String,
    pub(super) guard: Option<NotificationGuard>,
    pub(super) send: F,
}

/// Cap simultaneously executing channel transports per batch so large channel
/// lists cannot exhaust sockets or TLS handshakes at once.
const MAX_CONCURRENT_CHANNELS: usize = 8;

pub(super) async fn execute<F, Fut>(
    jobs: impl IntoIterator<Item = Job<F>>,
    deadline: Deadline,
) -> Vec<ChannelDeliveryResult>
where
    F: FnOnce(Progress) -> Fut + Send + 'static,
    Fut: Future<Output = Result<(), Failure>> + Send + 'static,
{
    execute_with_limit(jobs, deadline, MAX_CONCURRENT_CHANNELS).await
}

async fn execute_with_limit<F, Fut>(
    jobs: impl IntoIterator<Item = Job<F>>,
    deadline: Deadline,
    max_concurrent: usize,
) -> Vec<ChannelDeliveryResult>
where
    F: FnOnce(Progress) -> Fut + Send + 'static,
    Fut: Future<Output = Result<(), Failure>> + Send + 'static,
{
    let started = Deadline::now();
    let semaphore = Arc::new(tokio::sync::Semaphore::new(max_concurrent.max(1)));
    let mut tasks = tokio::task::JoinSet::new();
    let entries: Vec<_> = jobs
        .into_iter()
        .map(
            |Job {
                 id,
                 kind,
                 guard,
                 send,
             }| {
                let progress = DeliveryProgress::shared(guard);
                let task = progress.clone();
                let permits = Arc::clone(&semaphore);
                tasks.spawn(async move {
                    let outcome = if Deadline::now() >= deadline {
                        Err((DeliveryCode::Deadline, "通知发送总超时".into()))
                    } else {
                        match before_deadline(deadline, permits.acquire_owned()).await {
                            Ok(Ok(_permit)) => {
                                if Deadline::now() >= deadline {
                                    Err((DeliveryCode::Deadline, "通知发送总超时".into()))
                                } else {
                                    send(task.clone()).await
                                }
                            }
                            Ok(Err(_)) | Err(_) => {
                                Err((DeliveryCode::Deadline, "通知发送总超时".into()))
                            }
                        }
                    };
                    task.lock().unwrap_or_else(|error| error.into_inner()).finish(outcome);
                });
                (id, kind, progress)
            },
        )
        .collect();
    let timed_out = before_deadline(deadline, async {
        while tasks.join_next().await.is_some() {}
    })
    .await
    .is_err();
    if timed_out {
        tasks.shutdown().await;
    }
    entries
        .into_iter()
        .enumerate()
        .map(|(index, (id, kind, progress))| {
            let progress = progress.lock().unwrap_or_else(|error| error.into_inner());
            let result = progress.snapshot(&id, &kind, timed_out);
            log::debug!(
                "notification_transport channel_index={} elapsed_ms={} evidence={}",
                index,
                started.elapsed().as_millis(),
                result.evidence().2.diagnostic()
            );
            result
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{submission::submit, DeliveryPhase, DeliveryStatus};

    #[tokio::test]
    async fn deliver_batch_rejects_oversized_channel_count_and_payload_before_sending() {
        let deadline = Deadline::now() + Duration::from_secs(10);
        let configs: Vec<_> = (0..(MAX_BATCH_CHANNELS + 1))
            .map(|i| {
                (
                    NotificationConfig {
                        id: format!("c-{i}"),
                        kind: "customWebhook".into(),
                        url: Some("https://example.com/hook".into()),
                        body: Some("{}".into()),
                        ..Default::default()
                    },
                    None,
                )
            })
            .collect();
        let results = deliver_batch(configs, "ok".into(), "ok".into(), false, deadline).await;
        assert_eq!(results.len(), MAX_BATCH_CHANNELS + 1);
        assert!(results
            .iter()
            .all(|r| r.status == DeliveryStatus::Failed
                && r.safe_error_code == Some(DeliveryCode::InvalidConfig)));

        let oversized_body = "x".repeat(5 * 1024 * 1024);
        let single = vec![(
            NotificationConfig {
                id: "c-0".into(),
                kind: "customWebhook".into(),
                url: Some("https://example.com/hook".into()),
                body: Some("{}".into()),
                ..Default::default()
            },
            None,
        )];
        let results = deliver_batch(single, "ok".into(), oversized_body, false, deadline).await;
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].status, DeliveryStatus::Failed);
        assert_eq!(results[0].safe_error_code, Some(DeliveryCode::InvalidConfig));
        assert_eq!(results[0].accepted_segments, 0);
    }

    #[tokio::test]
    async fn segmented_transports_reject_excessive_segments_before_network() {
        let deadline = Deadline::now() + Duration::from_secs(10);
        let qq = NotificationConfig {
            id: "qq-seg".into(),
            kind: "qqBot".into(),
            app_id: Some("100001".into()),
            app_secret: Some("secret".into()),
            user_openid: Some("ABCDEF0123456789".into()),
            ..Default::default()
        };
        let bark = NotificationConfig {
            id: "bark-seg".into(),
            kind: "bark".into(),
            device_key: "ABCDEFGHIJKLMNOPQRSTUV".into(),
            ..Default::default()
        };
        let telegram = NotificationConfig {
            id: "tg-seg".into(),
            kind: "telegram".into(),
            bot_token: "123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi".into(),
            chat_id: "123456789".into(),
            ..Default::default()
        };
        let huge_segments = "a".repeat(70 * 1024);
        let results = deliver_batch(
            [(qq, None), (bark, None), (telegram, None)],
            "title".into(),
            huge_segments,
            true,
            deadline,
        )
        .await;
        assert_eq!(results.len(), 3);
        for result in results {
            assert_eq!(result.status, DeliveryStatus::Failed);
            assert_eq!(result.safe_error_code, Some(DeliveryCode::InvalidConfig));
            assert_eq!(result.accepted_segments, 0);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn new_transport_can_stall_without_erasing_another_receipt() {
        let deadline = Deadline::now() + Duration::from_secs(60);
        let jobs = ["stalled", "accepted"].map(|id| Job {
            id: id.into(),
            kind: "fixture".into(),
            guard: None,
            send: move |progress: Progress| async move {
                progress
                    .lock()
                    .unwrap()
                    .prepare(1, 1, DeliveryPhase::Connect);
                submit(
                    &progress,
                    deadline,
                    || true,
                    || async {
                        if id == "stalled" {
                            std::future::pending::<()>().await;
                        }
                    },
                )
                .await?;
                progress.lock().unwrap().accept();
                Ok(())
            },
        });
        let results = execute(jobs, deadline).await;
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].legacy.id, "stalled");
        assert_eq!(results[0].status, DeliveryStatus::Unknown);
        assert_eq!(results[1].legacy.id, "accepted");
        assert_eq!(results[1].status, DeliveryStatus::Accepted);
        assert_eq!(results[1].accepted_segments, 1);
    }

    #[tokio::test(start_paused = true)]
    async fn execute_bounds_concurrent_channels_and_preserves_order() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let active = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let deadline = Deadline::now() + Duration::from_secs(60);
        let jobs = (0..24usize).map(|idx| {
            let active = Arc::clone(&active);
            let peak = Arc::clone(&peak);
            Job {
                id: format!("ch-{idx}"),
                kind: "fixture".into(),
                guard: None,
                send: move |progress: Progress| async move {
                    let now = active.fetch_add(1, Ordering::SeqCst) + 1;
                    peak.fetch_max(now, Ordering::SeqCst);
                    progress
                        .lock()
                        .unwrap()
                        .prepare(1, 1, DeliveryPhase::Connect);
                    tokio::time::sleep(Duration::from_millis(10)).await;
                    progress.lock().unwrap().accept();
                    active.fetch_sub(1, Ordering::SeqCst);
                    Ok(())
                },
            }
        });
        let results = execute_with_limit(jobs, deadline, 4).await;
        assert_eq!(results.len(), 24);
        assert_eq!(peak.load(Ordering::SeqCst), 4);
        for (idx, result) in results.iter().enumerate() {
            assert_eq!(result.legacy.id, format!("ch-{idx}"));
            assert_eq!(result.status, DeliveryStatus::Accepted);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn queued_channels_past_deadline_report_not_attempted_without_starting() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let started = Arc::new(AtomicUsize::new(0));
        let deadline = Deadline::now() + Duration::from_secs(5);
        let jobs = (0..6usize).map(|idx| {
            let started = Arc::clone(&started);
            Job {
                id: format!("ch-{idx}"),
                kind: "fixture".into(),
                guard: None,
                send: move |progress: Progress| async move {
                    started.fetch_add(1, Ordering::SeqCst);
                    progress
                        .lock()
                        .unwrap()
                        .prepare(1, 1, DeliveryPhase::Connect);
                    submit(
                        &progress,
                        deadline,
                        || true,
                        || async {
                            std::future::pending::<()>().await;
                        },
                    )
                    .await?;
                    Ok(())
                },
            }
        });
        let results = execute_with_limit(jobs, deadline, 2).await;
        assert_eq!(started.load(Ordering::SeqCst), 2);
        for result in &results[..2] {
            assert_eq!(result.status, DeliveryStatus::Unknown);
        }
        for result in &results[2..] {
            assert_eq!(result.status, DeliveryStatus::NotAttempted);
            assert_eq!(result.safe_error_code, Some(DeliveryCode::Deadline));
        }
    }
}

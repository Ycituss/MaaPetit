//! IPC checks window access, rate and UTF-8 bytes (1 KiB title, 64 KiB body).
//! The executor independently bounds concurrent deliveries within each batch.
use obsyc_notification::{weixin, NotificationConfig};
use std::{
    collections::VecDeque,
    sync::{LazyLock, Mutex},
    time::{Duration, Instant},
};
pub(super) fn require_weixin_access(label: &str, live: bool) -> Result<(), weixin::Fault> {
    if label != "main" || !live {
        return Err(weixin::Fault::DesktopOnly);
    }
    Ok(())
}

/// Direct notification IPC limits: aligned with delivery history's 64-channel cap.
const MAX_DIRECT_NOTIFICATION_CHANNELS: usize = 64;
pub(super) const MAX_DIRECT_NOTIFICATION_TITLE_BYTES: usize = 1024;
pub(super) const MAX_DIRECT_NOTIFICATION_CONTENT_BYTES: usize = 64 * 1024;
const DIRECT_NOTIFICATION_RATE_WINDOW: Duration = Duration::from_secs(60);
const DIRECT_NOTIFICATION_MAX_REQUESTS: usize = 12;

struct NotificationIpcRateLimiter {
    max_requests: usize,
    window: Duration,
    timestamps: Mutex<VecDeque<Instant>>,
}

struct DirectNotificationRequest<'a> {
    label: &'a str,
    configs: &'a [NotificationConfig],
    title: &'a str,
    content: &'a str,
    allow_offline_lab: bool,
}

impl NotificationIpcRateLimiter {
    fn new(max_requests: usize, window: Duration) -> Self {
        Self {
            max_requests,
            window,
            timestamps: Mutex::new(VecDeque::with_capacity(max_requests)),
        }
    }

    fn try_acquire(&self, now: Instant) -> Result<(), &'static str> {
        let mut guard = self
            .timestamps
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        while let Some(&front) = guard.front() {
            if now.saturating_duration_since(front) >= self.window {
                guard.pop_front();
            } else {
                break;
            }
        }
        if guard.len() >= self.max_requests {
            return Err("Notification rate limit exceeded");
        }
        guard.push_back(now);
        Ok(())
    }

    fn guard(
        &self,
        request: DirectNotificationRequest<'_>,
        clawbot_live: bool,
        now: Instant,
    ) -> Result<(), &'static str> {
        require_notification_window(request.label, request.configs, clawbot_live)?;
        validate_direct_notification_batch(request.configs, request.title, request.content)?;
        // Purely local ClawbotLab offline fixtures in v2 test make no network calls.
        if request.allow_offline_lab
            && request.configs.len() == 1
            && request.configs[0].kind == "clawbotOffline"
        {
            return Ok(());
        }
        self.try_acquire(now)
    }
}

static DIRECT_NOTIFICATION_LIMITER: LazyLock<NotificationIpcRateLimiter> = LazyLock::new(|| {
    NotificationIpcRateLimiter::new(
        DIRECT_NOTIFICATION_MAX_REQUESTS,
        DIRECT_NOTIFICATION_RATE_WINDOW,
    )
});

fn require_notification_window(
    label: &str,
    configs: &[NotificationConfig],
    clawbot_live: bool,
) -> Result<(), &'static str> {
    if label != "main" {
        return Err("Main window required");
    }
    if configs.iter().any(|c| c.kind == "systemNotification") {
        return Err("Desktop command required");
    }
    if configs.iter().any(|c| c.kind == "clawbotLive") {
        require_weixin_access(label, clawbot_live).map_err(weixin::Fault::hint)?;
    }
    Ok(())
}

fn validate_direct_notification_batch(
    configs: &[NotificationConfig],
    title: &str,
    content: &str,
) -> Result<(), &'static str> {
    if configs.len() > MAX_DIRECT_NOTIFICATION_CHANNELS {
        return Err("Too many notification channels");
    }
    if title.len() > MAX_DIRECT_NOTIFICATION_TITLE_BYTES
        || content.len() > MAX_DIRECT_NOTIFICATION_CONTENT_BYTES
        || configs.iter().any(|config| {
            config.kind == "qqBot"
                && config.format.as_deref() == Some("markdown")
                && config
                    .qq_markdown
                    .as_ref()
                    .is_some_and(|text| text.len() > MAX_DIRECT_NOTIFICATION_CONTENT_BYTES)
        })
    {
        return Err("Notification content too large");
    }
    Ok(())
}

pub(super) fn check_direct_notification_ipc(
    window: &tauri::WebviewWindow,
    configs: &[NotificationConfig],
    title: &str,
    content: &str,
    allow_offline_lab: bool,
) -> Result<(), &'static str> {
    DIRECT_NOTIFICATION_LIMITER.guard(
        DirectNotificationRequest {
            label: window.label(),
            configs,
            title,
            content,
            allow_offline_lab,
        },
        option_env!("VITE_CLAWBOT_LAB") != Some("1"),
        Instant::now(),
    )
}

#[cfg(test)]
mod notification_ipc_tests {
    use super::*;

    fn sample_config(kind: &str) -> NotificationConfig {
        serde_json::from_value(serde_json::json!({
            "id": "ch",
            "type": kind,
        }))
        .unwrap()
    }

    #[test]
    fn qq_markdown_is_limited_by_encoded_bytes() {
        let mut config = sample_config("qqBot");
        config.format = Some("markdown".into());
        let mut body = "鱼".repeat(MAX_DIRECT_NOTIFICATION_CONTENT_BYTES / 3);
        body.push('a');
        config.qq_markdown = Some(body);
        assert!(validate_direct_notification_batch(std::slice::from_ref(&config), "", "").is_ok());
        config.qq_markdown.as_mut().unwrap().push('b');
        assert_eq!(
            validate_direct_notification_batch(&[config], "", ""),
            Err("Notification content too large")
        );
    }

    #[test]
    fn weixin_requires_main_window_and_rejects_lab() {
        assert!(require_weixin_access("main", true).is_ok());
        assert!(require_weixin_access("main", false).is_err());
        assert!(require_weixin_access("overlay", true).is_err());
    }

    #[test]
    fn notification_ipc_requires_main_window_and_blocks_auxiliary_windows() {
        for kind in [
            "customWebhook",
            "qqBot",
            "serverChanMax",
            "telegram",
            "bark",
            "clawbotLive",
            "clawbotOffline",
        ] {
            let configs = [sample_config(kind)];
            assert!(
                require_notification_window("main", &configs, true).is_ok(),
                "{kind}"
            );
            for aux in [
                "debug-overlay",
                "minimap",
                "radiant",
                "fishing",
                "star-order-bell",
                "overlay",
            ] {
                assert_eq!(
                    require_notification_window(aux, &configs, true),
                    Err("Main window required"),
                    "{aux}/{kind}"
                );
            }
        }
        assert_eq!(
            require_notification_window("main", &[sample_config("systemNotification")], true),
            Err("Desktop command required")
        );
        assert!(
            require_notification_window("main", &[sample_config("clawbotLive")], false).is_err()
        );
    }

    #[test]
    fn direct_notification_batch_enforces_channel_and_payload_limits() {
        let max_configs: Vec<_> = (0..MAX_DIRECT_NOTIFICATION_CHANNELS)
            .map(|_| sample_config("customWebhook"))
            .collect();
        let max_title = "a".repeat(MAX_DIRECT_NOTIFICATION_TITLE_BYTES);
        let max_content = "b".repeat(MAX_DIRECT_NOTIFICATION_CONTENT_BYTES);
        assert!(validate_direct_notification_batch(&max_configs, &max_title, &max_content).is_ok());

        let too_many: Vec<_> = (0..=MAX_DIRECT_NOTIFICATION_CHANNELS)
            .map(|_| sample_config("customWebhook"))
            .collect();
        assert_eq!(
            validate_direct_notification_batch(&too_many, "", ""),
            Err("Too many notification channels")
        );
        assert_eq!(
            validate_direct_notification_batch(
                &[sample_config("customWebhook")],
                &"a".repeat(MAX_DIRECT_NOTIFICATION_TITLE_BYTES + 1),
                ""
            ),
            Err("Notification content too large")
        );
        assert_eq!(
            validate_direct_notification_batch(
                &[sample_config("customWebhook")],
                "",
                &"b".repeat(MAX_DIRECT_NOTIFICATION_CONTENT_BYTES + 1)
            ),
            Err("Notification content too large")
        );
    }

    #[test]
    fn notification_ipc_rate_limiter_enforces_sliding_window() {
        let limiter = NotificationIpcRateLimiter::new(12, Duration::from_secs(60));
        let start = Instant::now();
        for _ in 0..6 {
            assert!(limiter.try_acquire(start).is_ok());
        }
        let mid = start + Duration::from_secs(30);
        for _ in 0..6 {
            assert!(limiter.try_acquire(mid).is_ok());
        }
        assert_eq!(
            limiter.try_acquire(start + Duration::from_secs(40)),
            Err("Notification rate limit exceeded")
        );
        assert_eq!(
            limiter.try_acquire(start + Duration::from_secs(59)),
            Err("Notification rate limit exceeded")
        );
        // First 6 expire at +60s while the second 6 remain in the window.
        let after_first = start + Duration::from_secs(60);
        for _ in 0..6 {
            assert!(limiter.try_acquire(after_first).is_ok());
        }
        assert_eq!(
            limiter.try_acquire(after_first + Duration::from_secs(5)),
            Err("Notification rate limit exceeded")
        );
        // Second 6 expire at +90s.
        assert!(limiter.try_acquire(start + Duration::from_secs(90)).is_ok());
    }

    #[test]
    fn rejected_calls_and_offline_lab_do_not_consume_network_quota() {
        let limiter = NotificationIpcRateLimiter::new(2, Duration::from_secs(60));
        let now = Instant::now();
        let hook = [sample_config("customWebhook")];
        let offline = [sample_config("clawbotOffline")];
        let oversized_content = "x".repeat(MAX_DIRECT_NOTIFICATION_CONTENT_BYTES + 1);

        // Rejected auxiliary window and oversized payloads must not consume main quota.
        assert_eq!(
            limiter.guard(
                DirectNotificationRequest {
                    label: "debug-overlay",
                    configs: &hook,
                    title: "t",
                    content: "c",
                    allow_offline_lab: false,
                },
                true,
                now
            ),
            Err("Main window required")
        );
        assert_eq!(
            limiter.guard(
                DirectNotificationRequest {
                    label: "main",
                    configs: &hook,
                    title: "t",
                    content: &oversized_content,
                    allow_offline_lab: false,
                },
                true,
                now
            ),
            Err("Notification content too large")
        );
        // Offline lab fixtures still require main window and skip network quota only on v2 test.
        assert_eq!(
            limiter.guard(
                DirectNotificationRequest {
                    label: "overlay",
                    configs: &offline,
                    title: "",
                    content: "",
                    allow_offline_lab: true,
                },
                false,
                now
            ),
            Err("Main window required")
        );
        for _ in 0..5 {
            assert!(limiter
                .guard(
                    DirectNotificationRequest {
                        label: "main",
                        configs: &offline,
                        title: "",
                        content: "",
                        allow_offline_lab: true,
                    },
                    false,
                    now
                )
                .is_ok());
        }
        // Main window still has its full quota of 2 network requests.
        let main_hook = || DirectNotificationRequest {
            label: "main",
            configs: &hook,
            title: "t",
            content: "c",
            allow_offline_lab: false,
        };
        assert!(limiter.guard(main_hook(), true, now).is_ok());
        assert!(limiter.guard(main_hook(), true, now).is_ok());
        assert_eq!(
            limiter.guard(main_hook(), true, now),
            Err("Notification rate limit exceeded")
        );
        // Direct batch endpoints also rate-limit clawbotOffline.
        assert_eq!(
            limiter.guard(
                DirectNotificationRequest {
                    label: "main",
                    configs: &offline,
                    title: "",
                    content: "",
                    allow_offline_lab: false,
                },
                false,
                now
            ),
            Err("Notification rate limit exceeded")
        );
    }
}

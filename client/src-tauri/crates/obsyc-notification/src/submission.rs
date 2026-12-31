//! Own the lifecycle of a single destination, including every segment.
//! Adapters prepare a request and interpret its reply. Only submit() may
//! transition a live request from not_started to in_flight.
use super::{
    report_reqwest_error, ChannelDeliveryResult, CurrentSegment, DeliveryCode, DeliveryPhase,
    DeliveryStatus, NotificationChannelResult, NotificationOperation, RequestStage, SegmentState,
    CHANNEL_TIMEOUT_SECS,
};
use std::{
    sync::{Arc, Mutex},
    time::Duration,
};

pub(super) type Failure = (DeliveryCode, String);
pub(super) type Deadline = tokio::time::Instant;
pub(super) type Progress = Arc<Mutex<DeliveryProgress>>;

#[derive(Default)]
pub(super) struct DeliveryProgress {
    guard: Option<obsyc_config::NotificationGuard>,
    phase: DeliveryPhase,
    accepted: usize,
    total: Option<usize>,
    segment: CurrentSegment,
    failure: Option<Failure>,
}

pub(super) fn interrupted() -> Failure {
    (DeliveryCode::Interrupted, "通知授权或事件已失效".into())
}

fn authorize(
    guard: Option<&obsyc_config::NotificationGuard>,
    deadline: Deadline,
    mark: impl FnOnce() -> Result<(), Failure>,
) -> Result<(), Failure> {
    let in_time = || Deadline::now() < deadline;
    let result = match guard {
        Some(guard) => guard.try_start(in_time, mark),
        None => in_time().then(mark),
    };
    result.unwrap_or_else(|| {
        if in_time() {
            Err(interrupted())
        } else {
            Err((DeliveryCode::Deadline, "通知投递超时".into()))
        }
    })
}

impl DeliveryProgress {
    pub(super) fn shared(guard: Option<obsyc_config::NotificationGuard>) -> Progress {
        Arc::new(Mutex::new(Self {
            guard,
            ..Default::default()
        }))
    }

    /// Synthetic receipts have no transport, host or authorization.
    pub(super) fn simulated_response() -> Self {
        let mut progress = Self::default();
        progress.prepare(1, 1, DeliveryPhase::Response);
        progress.segment.state = SegmentState::InFlight;
        progress
    }

    /// An event grant alone never authorizes access to a private network.
    pub(super) fn bind_webhook(
        &mut self,
        spec: &obsyc_config::WebhookSpec,
        deadline: Deadline,
    ) -> Result<bool, Failure> {
        let allowed = self
            .guard
            .as_mut()
            .is_some_and(|guard| guard.bind_webhook(spec));
        authorize(self.guard.as_ref(), deadline, || Ok(()))?;
        Ok(allowed)
    }

    pub(super) fn prepare(&mut self, index: usize, total: usize, phase: DeliveryPhase) {
        self.total = Some(total);
        self.phase = phase;
        self.segment = CurrentSegment {
            index: Some(index),
            state: SegmentState::NotStarted,
        };
    }

    /// Start each segment from not_started. A revoked QQ target must not even
    /// request a new token. The separate final check still covers the wait.
    pub(super) fn prepare_token(
        &mut self,
        index: usize,
        total: usize,
        deadline: Deadline,
    ) -> Result<(), Failure> {
        self.prepare(index, total, DeliveryPhase::Token);
        authorize(self.guard.as_ref(), deadline, || Ok(()))
    }

    /// No network future is polled while marking a segment as submitted.
    pub(super) fn begin_send(
        &mut self,
        deadline: Deadline,
        current: impl FnOnce() -> bool,
    ) -> Result<(), Failure> {
        authorize(self.guard.as_ref(), deadline, || {
            if !current() {
                return Err(interrupted());
            }
            self.phase = DeliveryPhase::Send;
            self.segment.state = SegmentState::InFlight;
            Ok(())
        })
    }

    fn response_received(&mut self) {
        debug_assert_eq!(self.segment.state, SegmentState::InFlight);
        self.phase = DeliveryPhase::Response;
    }

    pub(super) fn connecting(&mut self) {
        self.phase = DeliveryPhase::Connect;
    }

    pub(super) fn record_failure(&mut self, code: DeliveryCode, message: String) {
        // Only explicit rejections resolve an in-flight segment. A lost
        // response must remain unknown to prevent unsafe automatic retries.
        if matches!(
            code,
            DeliveryCode::QqRejected
                | DeliveryCode::WebhookHttpError
                | DeliveryCode::TelegramRejected
                | DeliveryCode::TelegramRateLimited
                | DeliveryCode::BarkRejected
                | DeliveryCode::BarkRateLimited
                | DeliveryCode::ServerChanMaxRejected
                | DeliveryCode::ServerChanMaxRateLimited
                | DeliveryCode::WeixinRevoked
                | DeliveryCode::WeixinRejected
        ) {
            self.segment.state = SegmentState::Rejected;
        }
        self.failure = Some((code, message));
    }

    pub(super) fn finish(&mut self, result: Result<(), Failure>) {
        if let Err((code, message)) = result {
            self.record_failure(code, message);
        }
    }

    pub(super) fn accept(&mut self) {
        self.accepted += 1;
        self.segment.state = SegmentState::Accepted;
        if self.total == Some(self.accepted) {
            self.phase = DeliveryPhase::Finished;
        }
    }

    pub(super) fn snapshot(&self, id: &str, kind: &str, timed_out: bool) -> ChannelDeliveryResult {
        let mut current_segment = self.segment;
        let status = if current_segment.state == SegmentState::InFlight {
            current_segment.state = SegmentState::Unknown;
            DeliveryStatus::Unknown
        } else if self.total == Some(self.accepted) && self.accepted > 0 {
            DeliveryStatus::Accepted
        } else if self.accepted > 0 {
            DeliveryStatus::Partial
        } else if self.failure.as_ref().is_some_and(|(code, _)| {
            !matches!(code, DeliveryCode::Deadline | DeliveryCode::Interrupted)
        }) {
            DeliveryStatus::Failed
        } else {
            DeliveryStatus::NotAttempted
        };
        let error = match status {
            DeliveryStatus::Accepted => None,
            DeliveryStatus::Unknown => {
                let detail = match &self.failure {
                    Some((
                        DeliveryCode::WeixinUnconfirmed
                        | DeliveryCode::TelegramUnconfirmed
                        | DeliveryCode::BarkUnavailable
                        | DeliveryCode::BarkUnconfirmed
                        | DeliveryCode::ServerChanMaxUnavailable
                        | DeliveryCode::ServerChanMaxUnconfirmed,
                        detail,
                    )) => detail.as_str(),
                    _ => "",
                };
                Some(format!(
                    "{detail}投递结果未知，请先确认是否收到，以免重复发送。"
                ))
            }
            DeliveryStatus::Partial => {
                let mut summary =
                    format!("部分受理（{} 段）。请先核对已收到的内容。", self.accepted);
                if let Some((
                    DeliveryCode::QqRejected
                    | DeliveryCode::TelegramRejected
                    | DeliveryCode::TelegramRateLimited
                    | DeliveryCode::BarkRejected
                    | DeliveryCode::BarkRateLimited
                    | DeliveryCode::ServerChanMaxRejected
                    | DeliveryCode::ServerChanMaxRateLimited,
                    detail,
                )) = &self.failure
                {
                    summary.push_str(detail);
                }
                Some(summary)
            }
            DeliveryStatus::NotAttempted => Some("投递已截止或中止，尚未发起消息请求。".into()),
            DeliveryStatus::Failed => self.failure.as_ref().map(|(_, message)| message.clone()),
        };
        let safe_error_code = (status != DeliveryStatus::Accepted).then(|| {
            self.failure
                .as_ref()
                .map(|(code, _)| *code)
                .unwrap_or(if timed_out {
                    DeliveryCode::Deadline
                } else {
                    DeliveryCode::Interrupted
                })
        });
        ChannelDeliveryResult {
            legacy: NotificationChannelResult {
                id: id.to_owned(),
                kind: kind.to_owned(),
                success: status == DeliveryStatus::Accepted,
                error,
            },
            status,
            phase: self.phase,
            accepted_segments: self.accepted,
            total_segments: self.total,
            current_segment,
            safe_error_code,
        }
    }
}

pub(super) async fn before_deadline<F: std::future::Future>(
    deadline: Deadline,
    future: F,
) -> Result<F::Output, Failure> {
    let timeout = || (DeliveryCode::Deadline, "通知投递超时".to_string());
    if Deadline::now() >= deadline {
        return Err(timeout());
    }
    let result = tokio::time::timeout_at(deadline, future).await;
    if Deadline::now() >= deadline {
        return Err(timeout());
    }
    result.map_err(|_| timeout())
}

pub(super) fn request_deadline(deadline: Deadline) -> Deadline {
    deadline.min(Deadline::now() + Duration::from_secs(CHANNEL_TIMEOUT_SECS))
}

/// Delay even constructing the send future until the host commits to this
/// segment. Neither the progress lock nor the config lock spans an await.
pub(super) async fn submit<F: std::future::Future>(
    progress: &Progress,
    deadline: Deadline,
    current: impl FnOnce() -> bool,
    send: impl FnOnce() -> F,
) -> Result<F::Output, Failure> {
    before_deadline(deadline, async {
        progress
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .begin_send(deadline, current)?;
        let reply = send().await;
        progress
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .response_received();
        Ok(reply)
    })
    .await?
}

pub(super) async fn send_request(
    operation: NotificationOperation,
    client: &reqwest::Client,
    request: reqwest::Request,
    deadline: Deadline,
    progress: &Progress,
) -> Result<reqwest::Response, Failure> {
    submit(progress, deadline, || true, || client.execute(request))
        .await?
        .map_err(|error| {
            report_reqwest_error(operation, RequestStage::RequestSend, &error, None);
            (DeliveryCode::RequestFailed, "消息请求结果未知".into())
        })
}

fn base_client_builder(builder: reqwest::ClientBuilder) -> reqwest::ClientBuilder {
    #[cfg(test)]
    let builder = builder.no_proxy();
    // One submission covers one destination, even for a manual test.
    builder
        .retry(reqwest::retry::never())
        .redirect(reqwest::redirect::Policy::none())
}

pub(super) fn delivery_client(
    builder: reqwest::ClientBuilder,
    operation: NotificationOperation,
) -> Result<reqwest::Client, Failure> {
    base_client_builder(builder).build().map_err(|error| {
        (
            DeliveryCode::ClientInit,
            report_reqwest_error(operation, RequestStage::ClientBuild, &error, None),
        )
    })
}

static SHARED_FIXED_CLIENT: std::sync::LazyLock<Result<reqwest::Client, String>> =
    std::sync::LazyLock::new(|| {
        base_client_builder(reqwest::Client::builder())
            .build()
            .map_err(|error| error.to_string())
    });

/// Shared connection-pooling HTTP client for fixed official notification endpoints
/// (Telegram, Bark, ServerChan Max, QQ). Custom Webhooks must not use this helper
/// because they pin DNS resolution per destination via `resolve_to_addrs`.
pub(super) fn shared_fixed_client(
    operation: NotificationOperation,
) -> Result<reqwest::Client, Failure> {
    match &*SHARED_FIXED_CLIENT {
        Ok(client) => Ok(client.clone()),
        Err(_) => delivery_client(reqwest::Client::builder(), operation),
    }
}

#[derive(Debug)]
pub(crate) enum BoundedReadError {
    Timeout(Failure),
    Read(reqwest::Error),
    Oversized,
}

async fn read_bounded_inner(
    response: &mut reqwest::Response,
    max_bytes: usize,
    deadline: Option<Deadline>,
) -> Result<Vec<u8>, BoundedReadError> {
    if response.content_length().is_some_and(|len| len > max_bytes as u64) {
        return Err(BoundedReadError::Oversized);
    }
    let mut bytes = Vec::new();
    loop {
        let chunk = match deadline {
            Some(end) => before_deadline(end, response.chunk())
                .await
                .map_err(BoundedReadError::Timeout)?
                .map_err(BoundedReadError::Read)?,
            None => response.chunk().await.map_err(BoundedReadError::Read)?,
        };
        let Some(chunk) = chunk else {
            break;
        };
        if chunk.len() > max_bytes.saturating_sub(bytes.len()) {
            return Err(BoundedReadError::Oversized);
        }
        bytes.extend_from_slice(&chunk);
    }
    Ok(bytes)
}

/// Stream a response body up to `max_bytes` under an optional absolute deadline,
/// bounding both declared Content-Length and chunked/decompressed streams.
pub(crate) async fn read_bounded_optional(
    mut response: reqwest::Response,
    max_bytes: usize,
    deadline: Option<Deadline>,
) -> Result<Vec<u8>, BoundedReadError> {
    read_bounded_inner(&mut response, max_bytes, deadline).await
}

/// Stream a response body up to `max_bytes` under the caller's absolute deadline.
/// Does not trust `Content-Length`, so chunked or inflated responses obey the same bound.
pub(super) async fn read_bounded(
    response: &mut reqwest::Response,
    end: Deadline,
    max_bytes: usize,
) -> Result<Vec<u8>, BoundedReadError> {
    read_bounded_inner(response, max_bytes, Some(end)).await
}

#[cfg(test)]
mod bounded_read_tests {
    use super::*;
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
    use tokio::net::TcpListener;

    async fn fetch_from_raw(raw_http: &'static [u8], max_bytes: usize) -> Result<Vec<u8>, BoundedReadError> {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut reader = BufReader::new(&mut socket);
            let mut line = String::new();
            while reader.read_line(&mut line).await.unwrap_or(0) > 0 {
                if line == "\r\n" || line == "\n" {
                    break;
                }
                line.clear();
            }
            let _ = socket.write_all(raw_http).await;
            let _ = socket.shutdown().await;
        });
        let client = delivery_client(reqwest::Client::builder(), NotificationOperation::Bark).unwrap();
        let mut resp = client.get(format!("http://{addr}/")).send().await.unwrap();
        let out = read_bounded(&mut resp, Deadline::now() + Duration::from_secs(5), max_bytes).await;
        let _ = server.await;
        out
    }

    #[tokio::test]
    async fn read_bounded_accepts_exact_limit_and_rejects_oversized_chunked_body() {
        let exact = fetch_from_raw(
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n4\r\nabcd\r\n4\r\nefgh\r\n0\r\n\r\n",
            8,
        )
        .await;
        assert_eq!(exact.ok().as_deref(), Some(b"abcdefgh".as_slice()));

        let oversized = fetch_from_raw(
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n4\r\nabcd\r\n5\r\nefghi\r\n0\r\n\r\n",
            8,
        )
        .await;
        assert!(matches!(oversized, Err(BoundedReadError::Oversized)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn non_accepted_snapshots_always_carry_typed_ascii_error_codes() {
        let mut failed = DeliveryProgress::default();
        failed.finish(Err((DeliveryCode::InvalidConfig, "配置错误".into())));
        let snap = failed.snapshot("id", "customWebhook", false);
        assert_eq!(snap.status, DeliveryStatus::Failed);
        assert_eq!(snap.safe_error_code, Some(DeliveryCode::InvalidConfig));

        let not_attempted = DeliveryProgress::default().snapshot("id", "customWebhook", true);
        assert_eq!(not_attempted.status, DeliveryStatus::NotAttempted);
        assert_eq!(not_attempted.safe_error_code, Some(DeliveryCode::Deadline));

        let unknown = DeliveryProgress::simulated_response().snapshot("id", "clawbotLive", false);
        assert_eq!(unknown.status, DeliveryStatus::Unknown);
        assert_eq!(unknown.safe_error_code, Some(DeliveryCode::Interrupted));

        let mut accepted = DeliveryProgress::default();
        accepted.prepare(1, 1, DeliveryPhase::Connect);
        accepted.accept();
        let ok = accepted.snapshot("id", "customWebhook", false);
        assert_eq!(ok.status, DeliveryStatus::Accepted);
        assert_eq!(ok.safe_error_code, None);
    }

    #[test]
    fn delivery_codes_serialize_as_ascii_snake_case() {
        let all = [
            DeliveryCode::PrivateWebhookDenied,
            DeliveryCode::InvalidConfig,
            DeliveryCode::InvalidUrl,
            DeliveryCode::ClientInit,
            DeliveryCode::TokenFailed,
            DeliveryCode::Deadline,
            DeliveryCode::RequestFailed,
            DeliveryCode::WebhookHttpError,
            DeliveryCode::TelegramRejected,
            DeliveryCode::TelegramRateLimited,
            DeliveryCode::TelegramUnconfirmed,
            DeliveryCode::BarkRejected,
            DeliveryCode::BarkRateLimited,
            DeliveryCode::BarkUnavailable,
            DeliveryCode::BarkUnconfirmed,
            DeliveryCode::ServerChanMaxRejected,
            DeliveryCode::ServerChanMaxRateLimited,
            DeliveryCode::ServerChanMaxUnavailable,
            DeliveryCode::ServerChanMaxUnconfirmed,
            DeliveryCode::QqRejected,
            DeliveryCode::QqResponseUnconfirmed,
            DeliveryCode::WeixinCandidate,
            DeliveryCode::WeixinTooLong,
            DeliveryCode::WeixinRevoked,
            DeliveryCode::WeixinChanged,
            DeliveryCode::WeixinRejected,
            DeliveryCode::DesktopUnavailable,
            DeliveryCode::DesktopUnconfirmed,
            DeliveryCode::WeixinUnconfirmed,
            DeliveryCode::ResponseReadFailed,
            DeliveryCode::Interrupted,
        ];
        for code in all {
            let serialized = serde_json::to_value(code).unwrap();
            let text = serialized.as_str().unwrap();
            assert!(
                !text.is_empty()
                    && text
                        .bytes()
                        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_'),
                "invalid serialized DeliveryCode: {text}"
            );
        }
    }
}

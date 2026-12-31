//! Server酱 Max（专属 SendKey 推送接口）。
//!
//! 官方文档：https://doc.max.ft07.com/api/send/ 、/api/errors-and-limits/ 、/quickstart/
//! SendKey 严格区分大小写，格式为 scx-<uid>-<24 位字母数字>，专属地址为
//! https://<uid>.max.ft07.com/v1/send，Authorization: Bearer <SendKey>。
//! 受理依据：HTTP 200 且 JSON 对象的 pushid 与 message_id 为相同的十进制字符串，无错误信号。
//!
//! `/v1/send` 没有幂等键，已发出的请求可能已经受理。因此任何阶段都不自动重试：
//! HTTP 5xx 不读响应体，直接保留未知状态（`server_chan_max_unavailable`）；
//! 进入 Send 阶段后的网络错误/超时，以及 2xx 响应体读取失败/超时同样保留未知状态；
//! 400/401/403 明确拒绝不重试；429 读取 Retry-After 后直接报错不重试。
//! 任何日志或错误信息都不回显 SendKey、URL 或响应正文。

use std::time::Duration;

use serde::Deserialize;

use super::submission::{
    shared_fixed_client, read_bounded, send_request, BoundedReadError, Deadline, Failure, Progress,
};
use super::{
    report_reqwest_error, DeliveryCode, DeliveryPhase, NotificationOperation, RequestStage,
    CHANNEL_TIMEOUT_SECS,
};

const SERVERCHAN_MAX_TOKEN_LEN: usize = 24;
const SERVERCHAN_MAX_UID_MAX_LEN: usize = 20;
const TITLE_MAX_CHARS: usize = 100;
const BODY_MAX_BYTES: usize = 32 * 1024;
const RECEIPT_MAX_BYTES: usize = 16 * 1024;

pub(super) struct ServerChanMax {
    pub(super) send_key: String,
}

/// 从 `scx-<uid>-<24 位字母数字>` 中提取纯数字 UID；失败信息绝不回显原始 SendKey。
pub(super) fn server_chan_max_uid(send_key: &str) -> Result<&str, String> {
    let error = || "Server酱 Max SendKey 格式无效，应为 scx-<uid>-<24 位字母数字>".to_string();
    let key = send_key.trim();
    let rest = key.strip_prefix("scx-").ok_or_else(error)?;
    let (uid, token) = rest.split_once('-').ok_or_else(error)?;
    if uid.is_empty()
        || uid.len() > SERVERCHAN_MAX_UID_MAX_LEN
        || !uid.bytes().all(|byte| byte.is_ascii_digit())
        || token.len() != SERVERCHAN_MAX_TOKEN_LEN
        || !token.bytes().all(|byte| byte.is_ascii_alphanumeric())
    {
        return Err(error());
    }
    Ok(uid)
}

pub(super) fn server_chan_max_endpoint(uid: &str) -> String {
    format!("https://{uid}.max.ft07.com/v1/send")
}

// The title uses Unicode scalar values, but the body limit counts UTF-8 bytes.
// Always emit one segment, including for a title-only notification.
fn split_body(mut text: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    while text.len() > BODY_MAX_BYTES {
        let (part, rest) = text.split_at(text.floor_char_boundary(BODY_MAX_BYTES));
        parts.push(part);
        text = rest;
    }
    parts.push(text);
    parts
}

fn segment_suffix(index: usize, total: usize) -> String {
    if total == 1 {
        String::new()
    } else {
        format!(" [{index}/{total}]")
    }
}

fn server_chan_max_request(
    client: &reqwest::Client,
    endpoint: &str,
    send_key: &str,
    title: &str,
    content: &str,
) -> Result<reqwest::Request, String> {
    let payload = serde_json::json!({ "title": title, "desp": content });
    client
        .post(endpoint)
        .bearer_auth(send_key)
        .json(&payload)
        .build()
        .map_err(|_| "Server酱 Max 请求配置无效".to_string())
}

// Named fields reject duplicate receipt keys, matching QqReceipt.
#[derive(Deserialize)]
struct ServerChanMaxReceipt {
    pushid: String,
    message_id: String,
    code: Option<i64>,
    error: Option<serde_json::Value>,
}

pub(super) fn server_chan_max_confirms_acceptance(body: &[u8]) -> bool {
    // Named struct derives also accept positional JSON arrays such as
    // `["401","402"]`. Require an object so only a real receipt can confirm.
    if body
        .iter()
        .copied()
        .find(|byte| !byte.is_ascii_whitespace())
        != Some(b'{')
    {
        return false;
    }
    let Ok(receipt) = serde_json::from_slice::<ServerChanMaxReceipt>(body) else {
        return false;
    };
    receipt.error.is_none()
        && receipt.code.is_none_or(|code| code == 0)
        && receipt.pushid == receipt.message_id
        && !receipt.pushid.is_empty()
        && receipt.pushid.bytes().all(|byte| byte.is_ascii_digit())
}

// Do not rely on Content-Length. A chunked or inflated response must obey
// the same bound, and each read shares the request's original deadline.
async fn read_receipt(mut response: reqwest::Response, end: Deadline) -> Result<Vec<u8>, Failure> {
    let status = response.status().as_u16();
    read_bounded(&mut response, end, RECEIPT_MAX_BYTES)
        .await
        .map_err(|err| match err {
            BoundedReadError::Timeout(failure) => failure,
            BoundedReadError::Read(error) => {
                report_reqwest_error(
                    NotificationOperation::ServerChanMax,
                    RequestStage::ResponseRead,
                    &error,
                    Some(status),
                );
                (
                    DeliveryCode::ResponseReadFailed,
                    "无法读取 Server酱 Max 响应".to_string(),
                )
            }
            BoundedReadError::Oversized => (
                DeliveryCode::ServerChanMaxUnconfirmed,
                "Server酱 Max 响应过大，无法确认受理。".to_string(),
            ),
        })
}

/// 只返回白名单中的错误码，避免把服务端任意文本写入日志或用户提示。
pub(super) fn server_chan_max_error_code(body: &[u8]) -> Option<&'static str> {
    let value = serde_json::from_slice::<serde_json::Value>(body).ok()?;
    let code = value
        .get("error")
        .and_then(serde_json::Value::as_str)
        .or_else(|| value.get("code").and_then(serde_json::Value::as_str))?;
    match code {
        "invalid_title" => Some("invalid_title"),
        "invalid_body" => Some("invalid_body"),
        "invalid_key" => Some("invalid_key"),
        "host_mismatch" => Some("host_mismatch"),
        "key_disabled" => Some("key_disabled"),
        "banned" => Some("banned"),
        "forbidden" => Some("forbidden"),
        "rate_limited" => Some("rate_limited"),
        "too_many_requests" => Some("too_many_requests"),
        _ => None,
    }
}

fn server_chan_max_retry_after(headers: &reqwest::header::HeaderMap) -> Option<u64> {
    headers
        .get(reqwest::header::RETRY_AFTER)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.trim().parse::<u64>().ok())
}

fn server_chan_max_rejection_message(status: u16, code: Option<&'static str>) -> String {
    match (status, code) {
        (400, Some("invalid_title")) => {
            "Server酱 Max 拒绝了请求：标题无效（HTTP 400）。".to_string()
        }
        (400, Some("invalid_body")) => {
            "Server酱 Max 拒绝了请求：正文超过 32 KB 或请求体无效（HTTP 400）。".to_string()
        }
        (401, _) => "Server酱 Max SendKey 无效或已删除，请检查 SendKey（HTTP 401）。".to_string(),
        (403, Some("host_mismatch")) => {
            "Server酱 Max 拒绝了请求：SendKey 与请求域名不匹配（HTTP 403）。".to_string()
        }
        (403, Some("key_disabled")) => "Server酱 Max SendKey 已停用（HTTP 403）。".to_string(),
        (403, Some("banned")) => "Server酱 Max 账号已封禁（HTTP 403）。".to_string(),
        (403, Some("forbidden")) => "Server酱 Max 拒绝了请求（HTTP 403 forbidden）。".to_string(),
        (status, Some(code)) => {
            format!("Server酱 Max 拒绝了请求（HTTP {status}，{code}）。")
        }
        (status, None) => format!("Server酱 Max 拒绝了请求（HTTP {status}）。"),
    }
}

fn server_chan_max_rate_limited_message(retry_after: Option<u64>) -> String {
    match retry_after {
        Some(seconds) if seconds > 0 => {
            format!("Server酱 Max 请求过于频繁，请在 {seconds} 秒后重试（HTTP 429）。")
        }
        _ => "Server酱 Max 请求过于频繁，请稍后重试（HTTP 429）。".to_string(),
    }
}

pub(super) async fn send_server_chan_max(
    config: &ServerChanMax,
    title: &str,
    content: &str,
    deadline: Deadline,
    progress: &Progress,
) -> Result<(), Failure> {
    let send_key = config.send_key.trim();
    let uid =
        server_chan_max_uid(send_key).map_err(|error| (DeliveryCode::InvalidConfig, error))?;
    let endpoint = server_chan_max_endpoint(uid);
    send_server_chan_max_to(send_key, &endpoint, title, content, deadline, progress).await
}

pub(super) struct ServerChanMaxDelivery<'a> {
    pub(super) send_key: &'a str,
    pub(super) endpoint: &'a str,
    pub(super) title: &'a str,
    pub(super) content: &'a str,
    pub(super) deadline: Deadline,
    pub(super) progress: &'a Progress,
}

impl ServerChanMaxDelivery<'_> {
    pub(super) async fn send(&self, request_timeout: Duration) -> Result<(), Failure> {
        let mut title = self.title;
        if title.trim().is_empty() {
            return Err((
                DeliveryCode::InvalidConfig,
                "Server酱 Max 标题不能为空".to_string(),
            ));
        }
        // Reserve the widest suffix. Retain the full original title in the
        // body if it would be truncated, then count the actual parts again.
        let mut parts = split_body(self.content);
        let longest = segment_suffix(parts.len(), parts.len());
        let extended;
        if title.chars().count() + longest.len() > TITLE_MAX_CHARS {
            extended = format!("{}\n\n{}", self.title, self.content);
            parts = split_body(&extended);
            // Avoid a whitespace-only preview if the first 100 characters are padding.
            title = title.trim_start();
        }
        let total = parts.len();
        if total > super::MAX_SEGMENTS_PER_MESSAGE {
            return Err((
                DeliveryCode::InvalidConfig,
                "通知内容过长，分段数超过上限".to_string(),
            ));
        }
        let operation = NotificationOperation::ServerChanMax;
        let client = shared_fixed_client(operation)?;
        for (offset, part) in parts.into_iter().enumerate() {
            let index = offset + 1;
            self.progress
                .lock()
                .unwrap()
                .prepare(index, total, DeliveryPhase::Connect);
            let suffix = segment_suffix(index, total);
            let mut heading: String = title.chars().take(TITLE_MAX_CHARS - suffix.len()).collect();
            heading.push_str(&suffix);
            let request =
                server_chan_max_request(&client, self.endpoint, self.send_key, &heading, part)
                    .map_err(|error| (DeliveryCode::InvalidConfig, error))?;
            // send_request obtains a fresh permit on every iteration. A later
            // rejection or lost reply must never replay an accepted prefix.
            let request_end = self.deadline.min(Deadline::now() + request_timeout);
            let response =
                send_request(operation, &client, request, request_end, self.progress).await?;
            self.handle_response(response, request_end).await?;
            self.progress.lock().unwrap().accept();
        }
        Ok(())
    }

    async fn handle_response(
        &self,
        response: reqwest::Response,
        request_end: Deadline,
    ) -> Result<(), Failure> {
        let status = response.status();
        let status_code = status.as_u16();
        let retry_after = server_chan_max_retry_after(response.headers());

        if status_code == 429 {
            log::warn!(
                "serverchan_max_rate_limited http_status=429 retry_after={}",
                retry_after.map_or_else(|| "-".to_string(), |seconds| seconds.to_string())
            );
            let message = server_chan_max_rate_limited_message(retry_after);
            self.progress
                .lock()
                .unwrap()
                .record_failure(DeliveryCode::ServerChanMaxRateLimited, message.clone());
            return Err((DeliveryCode::ServerChanMaxRateLimited, message));
        }
        if status_code == 401 {
            log::warn!("serverchan_max_rejected http_status=401 error_code=-");
            let message = server_chan_max_rejection_message(401, None);
            self.progress
                .lock()
                .unwrap()
                .record_failure(DeliveryCode::ServerChanMaxRejected, message.clone());
            return Err((DeliveryCode::ServerChanMaxRejected, message));
        }
        if status.is_client_error() {
            // Record the header-confirmed rejection before awaiting the body so
            // batch-deadline cancellation cannot turn it into an unknown result.
            let fallback = server_chan_max_rejection_message(status_code, None);
            self.progress
                .lock()
                .unwrap()
                .record_failure(DeliveryCode::ServerChanMaxRejected, fallback.clone());
            let Ok(body) = read_receipt(response, request_end).await else {
                log::warn!("serverchan_max_rejected http_status={status_code} error_code=-");
                return Err((DeliveryCode::ServerChanMaxRejected, fallback));
            };
            let code = server_chan_max_error_code(&body);
            log::warn!(
                "serverchan_max_rejected http_status={status_code} error_code={}",
                code.unwrap_or("-")
            );
            return Err((
                DeliveryCode::ServerChanMaxRejected,
                server_chan_max_rejection_message(status_code, code),
            ));
        }
        if status.is_server_error() {
            // `/v1/send` has no idempotency key and 5xx does not prove the request
            // was rejected before acceptance. Do not read the body or retry.
            log::warn!("serverchan_max_unavailable http_status={status_code}");
            return Err((
                DeliveryCode::ServerChanMaxUnavailable,
                format!("Server酱 Max 服务暂时不可用（HTTP {status_code}）。"),
            ));
        }
        if status.is_success() {
            if status_code == 200 {
                let body = read_receipt(response, request_end).await?;
                if server_chan_max_confirms_acceptance(&body) {
                    return Ok(());
                }
                log::warn!("serverchan_max_unconfirmed http_status=200");
                return Err((
                    DeliveryCode::ServerChanMaxUnconfirmed,
                    "Server酱 Max 未返回有效受理凭据。".to_string(),
                ));
            }
            log::warn!("serverchan_max_unconfirmed http_status={status_code}");
            return Err((
                DeliveryCode::ServerChanMaxUnconfirmed,
                format!("Server酱 Max 返回 HTTP {status_code}，未提供有效受理凭据。"),
            ));
        }
        log::warn!("serverchan_max_unexpected_status http_status={status_code}");
        let message = format!("Server酱 Max 返回了未预期的 HTTP {status_code}。");
        self.progress
            .lock()
            .unwrap()
            .record_failure(DeliveryCode::ServerChanMaxRejected, message.clone());
        Err((DeliveryCode::ServerChanMaxRejected, message))
    }
}

pub(super) async fn send_server_chan_max_to(
    send_key: &str,
    endpoint: &str,
    title: &str,
    content: &str,
    deadline: Deadline,
    progress: &Progress,
) -> Result<(), Failure> {
    ServerChanMaxDelivery {
        send_key,
        endpoint,
        title,
        content,
        deadline,
        progress,
    }
    .send(Duration::from_secs(CHANNEL_TIMEOUT_SECS))
    .await
}

//! Outbound-only Bark push API for the fixed official endpoint (`https://api.day.app/push`).
//!
//! Sends `device_key` inside the JSON POST body so the credential never enters the URL path,
//! proxy logs or diagnostics. Each segment stays conservatively within Apple APNs' 4096-byte
//! UTF-8 JSON payload limit. Because `/push` has no idempotency key, redirects and retries are
//! disabled and HTTP 5xx or ambiguous replies remain `unknown`.

use super::submission::{
    shared_fixed_client, read_bounded, request_deadline, send_request, BoundedReadError, Deadline,
    Failure, Progress,
};
use super::{
    report_reqwest_error, DeliveryCode, DeliveryPhase, NotificationOperation, RequestStage,
};
use serde::Deserialize;
use serde_json::json;

const API: &str = "https://api.day.app";
const OPERATION: NotificationOperation = NotificationOperation::Bark;
const DEVICE_KEY_MIN_LEN: usize = 8;
const DEVICE_KEY_MAX_LEN: usize = 128;
const GROUP_MAX_CHARS: usize = 64;
const GROUP_MAX_BYTES: usize = 192;
const TITLE_MAX_CHARS: usize = 100;
const TITLE_MAX_JSON_BYTES: usize = 240;
/// Conservative JSON-escaped byte budget per segment so the full APNs payload
/// (aps envelope + title + body + group/thread-id + level + sound) stays well below 4096 bytes.
const BODY_MAX_JSON_BYTES: usize = 2400;
const RECEIPT_MAX_BYTES: usize = 16 * 1024;

pub(super) struct Bark {
    device_key: String,
    group: Option<String>,
    level: Option<&'static str>,
}

fn invalid() -> Failure {
    (
        DeliveryCode::InvalidConfig,
        "请检查 Bark Device Key、分组与通知级别。".into(),
    )
}

impl Bark {
    pub(super) fn parse(device_key: &str, group: &str, level: &str) -> Result<Self, Failure> {
        let key = device_key.trim();
        if !(DEVICE_KEY_MIN_LEN..=DEVICE_KEY_MAX_LEN).contains(&key.len())
            || key.eq_ignore_ascii_case("push")
            || !key
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
        {
            return Err(invalid());
        }
        let group = match group.trim() {
            "" => None,
            raw => {
                if raw.bytes().any(|b| b.is_ascii_control())
                    || raw.chars().count() > GROUP_MAX_CHARS
                    || raw.len() > GROUP_MAX_BYTES
                {
                    return Err(invalid());
                }
                Some(raw.to_owned())
            }
        };
        let level = match level {
            "" | "active" => None,
            "timeSensitive" => Some("timeSensitive"),
            "passive" => Some("passive"),
            "critical" => Some("critical"),
            _ => return Err(invalid()),
        };
        Ok(Self {
            device_key: key.to_owned(),
            group,
            level,
        })
    }

    pub(super) async fn send(
        &self,
        title: &str,
        body: &str,
        end: Deadline,
        progress: &Progress,
    ) -> Result<(), Failure> {
        self.send_to(API, title, body, end, progress).await
    }

    #[cfg(test)]
    pub(super) async fn send_loopback(
        &self,
        addr: std::net::SocketAddr,
        title: &str,
        body: &str,
        end: Deadline,
        progress: &Progress,
    ) -> Result<(), Failure> {
        assert!(addr.ip().is_loopback());
        self.send_to(&format!("http://{addr}"), title, body, end, progress)
            .await
    }

    async fn send_to(
        &self,
        api: &str,
        title: &str,
        body: &str,
        end: Deadline,
        progress: &Progress,
    ) -> Result<(), Failure> {
        if title.trim().is_empty() && body.trim().is_empty() {
            return Err(invalid());
        }
        let segments = build_segments(title, body);
        let total = segments.len();
        if total > super::MAX_SEGMENTS_PER_MESSAGE {
            return Err((
                DeliveryCode::InvalidConfig,
                "通知内容过长，分段数超过上限".into(),
            ));
        }
        let client = shared_fixed_client(OPERATION)?;
        let url = format!("{api}/push");

        for (offset, (heading, part)) in segments.into_iter().enumerate() {
            let index = offset + 1;
            progress
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .prepare(index, total, DeliveryPhase::Connect);

            let mut payload = json!({
                "device_key": self.device_key,
                "body": part,
            });
            if !heading.trim().is_empty() {
                payload["title"] = json!(heading);
            }
            if let Some(group) = &self.group {
                payload["group"] = json!(group);
            }
            if let Some(level) = self.level {
                payload["level"] = json!(level);
            }

            let request = client
                .post(&url)
                .json(&payload)
                .build()
                .map_err(|_| invalid())?;
            let deadline = request_deadline(end);
            let response = send_request(OPERATION, &client, request, deadline, progress).await?;
            self.confirm(response, deadline, progress).await?;
            progress.lock().unwrap_or_else(|e| e.into_inner()).accept();
        }
        Ok(())
    }

    async fn confirm(
        &self,
        response: reqwest::Response,
        end: Deadline,
        progress: &Progress,
    ) -> Result<(), Failure> {
        let status = response.status();
        let status_code = status.as_u16();
        let retry_after = retry_after_seconds(response.headers());

        if status_code == 429 {
            log::warn!(
                "bark_rate_limited http_status=429 retry_after={}",
                retry_after.map_or_else(|| "-".to_string(), |s| s.to_string())
            );
            let failure = rate_limited(retry_after, "HTTP 429");
            progress
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .record_failure(failure.0, failure.1.clone());
            return Err(failure);
        }
        if status.is_client_error() || status.is_redirection() {
            log::warn!("bark_rejected http_status={status_code}");
            let failure = rejected(status_code);
            progress
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .record_failure(failure.0, failure.1.clone());
            return Err(failure);
        }
        if status.is_server_error() {
            // `/push` has no idempotency key and 5xx cannot prove APNs did not accept the message.
            log::warn!("bark_unavailable http_status={status_code}");
            return Err((
                DeliveryCode::BarkUnavailable,
                format!("Bark 服务暂时不可用（HTTP {status_code}）。"),
            ));
        }
        if status != reqwest::StatusCode::OK {
            log::warn!("bark_unconfirmed http_status={status_code}");
            return Err(unconfirmed());
        }

        let bytes = read_receipt(response, end).await?;
        match verify_receipt(&bytes, retry_after) {
            Ok(()) => Ok(()),
            Err(failure) => {
                match failure.0 {
                    DeliveryCode::BarkRateLimited => {
                        log::warn!(
                            "bark_rate_limited http_status=200 retry_after={}",
                            retry_after.map_or_else(|| "-".to_string(), |s| s.to_string())
                        );
                        progress
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .record_failure(failure.0, failure.1.clone());
                    }
                    DeliveryCode::BarkRejected => {
                        log::warn!("bark_rejected http_status=200");
                        progress
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .record_failure(failure.0, failure.1.clone());
                    }
                    _ => {
                        log::warn!("bark_unconfirmed http_status=200");
                    }
                }
                Err(failure)
            }
        }
    }
}

#[derive(Deserialize)]
struct BarkReceipt {
    code: i64,
    message: String,
    timestamp: i64,
}

fn verify_receipt(bytes: &[u8], retry_after: Option<u64>) -> Result<(), Failure> {
    // Reject positional JSON arrays; require a JSON object with non-duplicate fields.
    if bytes
        .iter()
        .copied()
        .find(|byte| !byte.is_ascii_whitespace())
        != Some(b'{')
    {
        return Err(unconfirmed());
    }
    let receipt: BarkReceipt = serde_json::from_slice(bytes).map_err(|_| unconfirmed())?;
    if receipt.code == 200
        && receipt.message.trim().eq_ignore_ascii_case("success")
        && receipt.timestamp > 0
    {
        return Ok(());
    }
    if receipt.code == 429 {
        return Err(rate_limited(retry_after, "错误码 429"));
    }
    if (400..500).contains(&receipt.code) {
        return Err(rejected_code(receipt.code as u16));
    }
    Err(unconfirmed())
}

async fn read_receipt(mut response: reqwest::Response, end: Deadline) -> Result<Vec<u8>, Failure> {
    let status = response.status().as_u16();
    read_bounded(&mut response, end, RECEIPT_MAX_BYTES)
        .await
        .map_err(|err| match err {
            BoundedReadError::Timeout(failure) => failure,
            BoundedReadError::Read(error) => {
                report_reqwest_error(OPERATION, RequestStage::ResponseRead, &error, Some(status));
                (
                    DeliveryCode::ResponseReadFailed,
                    "无法读取 Bark 响应".to_string(),
                )
            }
            BoundedReadError::Oversized => unconfirmed(),
        })
}

fn retry_after_seconds(headers: &reqwest::header::HeaderMap) -> Option<u64> {
    headers
        .get(reqwest::header::RETRY_AFTER)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.trim().parse::<u64>().ok())
}

fn rate_limited(retry_after: Option<u64>, label: &str) -> Failure {
    let message = match retry_after {
        Some(seconds) if seconds > 0 => {
            format!("Bark 请求过于频繁，请在 {seconds} 秒后重试（{label}）。")
        }
        _ => format!("Bark 请求过于频繁，请稍后重试（{label}）。"),
    };
    (DeliveryCode::BarkRateLimited, message)
}

fn rejection_reason(code: u16) -> &'static str {
    match code {
        400 | 401 | 403 | 404 => "请检查 Device Key 是否正确。",
        413 => "消息内容过长。",
        _ => "请检查 Bark 配置。",
    }
}

fn rejected(code: u16) -> Failure {
    (
        DeliveryCode::BarkRejected,
        format!("Bark 拒绝了请求（HTTP {code}）。{}", rejection_reason(code)),
    )
}

fn rejected_code(code: u16) -> Failure {
    (
        DeliveryCode::BarkRejected,
        format!("Bark 拒绝了请求（错误码 {code}）。{}", rejection_reason(code)),
    )
}

fn unconfirmed() -> Failure {
    (
        DeliveryCode::BarkUnconfirmed,
        "Bark 未返回有效受理凭据。".to_string(),
    )
}

fn json_escaped_char_len(ch: char) -> usize {
    match ch {
        '"' | '\\' | '\x08' | '\x0c' | '\n' | '\r' | '\t' => 2,
        c if (c as u32) < 0x20 => 6,
        c => c.len_utf8(),
    }
}

fn json_escaped_len(text: &str) -> usize {
    text.chars().map(json_escaped_char_len).sum()
}

fn split_body(text: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut start = 0;
    let mut used = 0;
    for (offset, ch) in text.char_indices() {
        let width = json_escaped_char_len(ch);
        if used + width > BODY_MAX_JSON_BYTES {
            parts.push(&text[start..offset]);
            start = offset;
            used = 0;
        }
        used += width;
    }
    parts.push(&text[start..]);
    parts
}

fn segment_suffix(index: usize, total: usize) -> String {
    if total == 1 {
        String::new()
    } else {
        format!(" [{index}/{total}]")
    }
}

fn truncate_title(title: &str, max_chars: usize, max_json_bytes: usize) -> String {
    let mut result = String::new();
    let mut bytes = 0;
    for (chars, ch) in title.chars().enumerate() {
        let width = json_escaped_char_len(ch);
        if chars >= max_chars || bytes + width > max_json_bytes {
            break;
        }
        result.push(ch);
        bytes += width;
    }
    result
}

fn build_segments(title: &str, body: &str) -> Vec<(String, String)> {
    // Bark `/push` expects a non-empty body; promote title-only messages into body.
    if body.trim().is_empty() {
        let parts = split_body(title.trim());
        let total = parts.len();
        return parts
            .into_iter()
            .enumerate()
            .map(|(offset, part)| {
                let heading = segment_suffix(offset + 1, total).trim_start().to_owned();
                (heading, part.to_owned())
            })
            .collect();
    }
    let clean_title = if title.trim().is_empty() { "" } else { title };
    let mut parts = split_body(body);
    let longest = segment_suffix(parts.len(), parts.len());
    let mut heading_src = clean_title;
    let extended;
    if !clean_title.is_empty()
        && (clean_title.chars().count() + longest.len() > TITLE_MAX_CHARS
            || json_escaped_len(clean_title) + longest.len() > TITLE_MAX_JSON_BYTES)
    {
        extended = format!("{clean_title}\n\n{body}");
        parts = split_body(&extended);
        heading_src = clean_title.trim_start();
    }
    let total = parts.len();
    parts
        .into_iter()
        .enumerate()
        .map(|(offset, part)| {
            let suffix = segment_suffix(offset + 1, total);
            let mut heading = if heading_src.is_empty() {
                String::new()
            } else {
                truncate_title(
                    heading_src,
                    TITLE_MAX_CHARS.saturating_sub(suffix.len()),
                    TITLE_MAX_JSON_BYTES.saturating_sub(suffix.len()),
                )
            };
            if !suffix.is_empty() {
                if heading.is_empty() {
                    heading = suffix.trim_start().to_owned();
                } else {
                    heading.push_str(&suffix);
                }
            }
            (heading, part.to_owned())
        })
        .collect()
}

//! Outbound-only Telegram Bot API. The token belongs in the fixed HTTPS path,
//! never in diagnostics. See https://core.telegram.org/bots/api#sendmessage.
use super::submission::{
    shared_fixed_client, read_bounded, request_deadline, send_request, BoundedReadError, Deadline,
    Failure, Progress,
};
use super::{DeliveryCode, DeliveryPhase, NotificationOperation};
use serde::Deserialize;
use serde_json::json;
use std::collections::HashSet;

const API: &str = "https://api.telegram.org";
const OPERATION: NotificationOperation = NotificationOperation::Telegram;

pub(super) struct Telegram {
    token: String,
    chat: i64,
    topic: Option<i32>,
}

fn invalid() -> Failure {
    (
        DeliveryCode::InvalidConfig,
        "请检查 Telegram Bot Token、聊天 ID 和话题 ID。".into(),
    )
}

impl Telegram {
    pub(super) fn parse(token: &str, chat_id: &str, thread_id: &str) -> Result<Self, Failure> {
        let token = token.trim();
        let (bot, secret) = token.split_once(':').ok_or_else(invalid)?;
        if !(1..=20).contains(&bot.len())
            || bot.starts_with('0')
            || !bot.bytes().all(|b| b.is_ascii_digit())
            || !(20..=128).contains(&secret.len())
            || !secret
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
        {
            return Err(invalid());
        }
        let id = chat_id.trim();
        let chat = id.parse::<i64>().map_err(|_| invalid())?;
        if chat == 0 || chat.unsigned_abs() >= 1 << 52 || chat.to_string() != id {
            return Err(invalid());
        }
        let topic = match thread_id.trim() {
            "" => None,
            raw => Some(
                raw.parse::<i32>()
                    .ok()
                    .filter(|v| *v > 0 && v.to_string() == raw)
                    .ok_or_else(invalid)?,
            ),
        };
        Ok(Self {
            token: token.into(),
            chat,
            topic,
        })
    }

    pub(super) async fn send(
        &self,
        title: &str,
        body: &str,
        end: Deadline,
        progress: &Progress,
    ) -> Result<(), Failure> {
        self.send_to(API, &format!("{title}\n{body}"), end, progress)
            .await
    }

    #[cfg(test)]
    pub(super) async fn send_loopback(
        &self,
        addr: std::net::SocketAddr,
        text: &str,
        end: Deadline,
        progress: &Progress,
    ) -> Result<(), Failure> {
        assert!(addr.ip().is_loopback());
        self.send_to(&format!("http://{addr}"), text, end, progress)
            .await
    }

    async fn send_to(
        &self,
        api: &str,
        text: &str,
        end: Deadline,
        progress: &Progress,
    ) -> Result<(), Failure> {
        let client = shared_fixed_client(OPERATION)?;
        let url = format!("{api}/bot{}/sendMessage", self.token);
        let parts = split_text(text);
        if parts.is_empty() {
            return Err(invalid());
        }
        if parts.len() > super::MAX_SEGMENTS_PER_MESSAGE {
            return Err((
                DeliveryCode::InvalidConfig,
                "通知内容过长，分段数超过上限".into(),
            ));
        }
        // Message IDs are unique within one chat. A replay cannot confirm a later part.
        let mut accepted_ids = HashSet::new();
        for (index, part) in parts.iter().enumerate() {
            progress
                .lock()
                .unwrap()
                .prepare(index + 1, parts.len(), DeliveryPhase::Connect);
            let mut payload = json!({
                "chat_id": self.chat, "text": part,
                "link_preview_options": {"is_disabled": true}
            });
            if let Some(topic) = self.topic {
                payload["message_thread_id"] = json!(topic);
            }
            let request = client
                .post(&url)
                .json(&payload)
                .build()
                .map_err(|_| invalid())?;
            let deadline = request_deadline(end);
            let response = send_request(OPERATION, &client, request, deadline, progress).await?;
            let message_id = self.confirm(response, deadline).await?;
            if !accepted_ids.insert(message_id) {
                return Err(unconfirmed());
            }
            progress.lock().unwrap().accept();
        }
        Ok(())
    }

    async fn confirm(
        &self,
        mut response: reqwest::Response,
        end: Deadline,
    ) -> Result<i64, Failure> {
        let status = response.status();
        if status.is_client_error() || status.is_redirection() {
            return Err(rejected(status.as_u16()));
        }
        if status != reqwest::StatusCode::OK {
            return Err(unconfirmed());
        }
        // Message can echo the whole text and entity metadata. Bound decoded
        // bytes even for chunked replies, using the original request deadline.
        let bytes = read_bounded(&mut response, end, 64 * 1024)
            .await
            .map_err(|err| match err {
                BoundedReadError::Timeout(failure) => failure,
                BoundedReadError::Read(_) | BoundedReadError::Oversized => unconfirmed(),
            })?;
        self.receipt(&bytes)
    }

    fn receipt(&self, bytes: &[u8]) -> Result<i64, Failure> {
        // Named fields reject duplicate evidence. Serde structs also accept
        // positional arrays, so verify the object shape at all three levels.
        let shape: serde_json::Value = serde_json::from_slice(bytes).map_err(|_| unconfirmed())?;
        if !shape.is_object() || (shape["ok"] == true && !shape["result"]["chat"].is_object()) {
            return Err(unconfirmed());
        }
        let reply: Reply = serde_json::from_slice(bytes).map_err(|_| unconfirmed())?;
        match (reply.ok, reply.error_code, reply.result) {
            (false, code, None) => Err(rejected(code.unwrap_or_default())),
            (true, None, Some(message))
                if message.message_id > 0
                    && message.chat.id == self.chat
                    && self
                        .topic
                        .is_none_or(|id| message.message_thread_id == Some(id)) =>
            {
                Ok(message.message_id)
            }
            _ => Err(unconfirmed()),
        }
    }
}

#[derive(Deserialize)]
struct Reply {
    ok: bool,
    error_code: Option<u16>,
    result: Option<Message>,
}

#[derive(Deserialize)]
struct Message {
    message_id: i64,
    chat: Chat,
    message_thread_id: Option<i32>,
}

#[derive(Deserialize)]
struct Chat {
    id: i64,
}

fn rejected(code: u16) -> Failure {
    if code == 429 {
        return (
            DeliveryCode::TelegramRateLimited,
            "Telegram 请求过于频繁，请稍后重试。".into(),
        );
    }
    let reason = match code {
        401 | 404 => "请检查 Bot Token。",
        403 => "请检查机器人发言权限。",
        _ => "请检查聊天和话题 ID 以及机器人权限。",
    };
    (
        DeliveryCode::TelegramRejected,
        format!("Telegram 拒绝了请求。{reason}"),
    )
}

fn unconfirmed() -> Failure {
    (
        DeliveryCode::TelegramUnconfirmed,
        "Telegram 未返回有效受理凭据。".into(),
    )
}

// Count UTF-16 units conservatively and keep scalar boundaries intact.
fn split_text(text: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut start = 0;
    let mut units = 0;
    for (offset, ch) in text.char_indices() {
        if units + ch.len_utf16() > 4096 {
            parts.push(&text[start..offset]);
            start = offset;
            units = 0;
        }
        units += ch.len_utf16();
    }
    parts.push(&text[start..]);
    parts.retain(|part| !part.trim().is_empty());
    parts
}

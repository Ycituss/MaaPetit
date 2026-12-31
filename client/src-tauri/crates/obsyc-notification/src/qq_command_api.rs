//! QQ Bot API helpers for the inbound command gateway.
//!
//! Message evidence and endpoint construction are shared with automatic sends.
//! Retry and fallback decisions belong to the inbound command gateway.

use super::qq_protocol::{messages_url, MessageResponse, ReceiptDecision, API_BASE};
use super::submission::{read_bounded_optional, BoundedReadError};
use super::QQ_USER_AGENT;
use std::time::Duration;

const QQ_GATEWAY_MAX_BYTES: usize = 16 * 1024;
const QQ_REPLY_MAX_BYTES: usize = 64 * 1024;

fn client() -> Result<reqwest::Client, String> {
    let builder = reqwest::Client::builder()
        .timeout(Duration::from_secs(15))
        .retry(reqwest::retry::never())
        .redirect(reqwest::redirect::Policy::none())
        .user_agent(QQ_USER_AGENT);
    #[cfg(test)]
    let builder = builder.no_proxy();
    builder
        .build()
        .map_err(|_| "创建 QQ 请求客户端失败".to_string())
}

/// Validate a QQ Bot WebSocket gateway URL before attaching credentials or connecting.
///
/// Only `wss://` on official QQ bot domains (`*.sgroup.qq.com` / `*.bots.qq.com`)
/// with standard TLS port 443 and without userinfo or control bytes is allowed.
pub fn validate_qq_gateway_url(raw: &str) -> Result<String, &'static str> {
    if raw.is_empty() || raw.trim() != raw || raw.bytes().any(|b| b.is_ascii_control()) {
        return Err("无效的 QQ 网关地址");
    }
    let parsed = reqwest::Url::parse(raw).map_err(|_| "无效的 QQ 网关地址")?;
    if parsed.scheme() != "wss"
        || !parsed.username().is_empty()
        || parsed.password().is_some()
        || parsed.fragment().is_some()
    {
        return Err("QQ 网关地址不在允许范围内");
    }
    if !matches!(parsed.port(), None | Some(443)) {
        return Err("QQ 网关地址端口不在允许范围内");
    }
    let Some(host) = parsed.host_str() else {
        return Err("QQ 网关地址主机不在允许范围内");
    };
    let bare = host.trim_matches(['[', ']']);
    if bare.parse::<std::net::IpAddr>().is_ok() {
        return Err("QQ 网关地址主机不在允许范围内");
    }
    let host = bare.to_ascii_lowercase();
    let allowed = !host.starts_with('.')
        && !host.ends_with('.')
        && !host.contains("..")
        && (host == "sgroup.qq.com"
            || host.ends_with(".sgroup.qq.com")
            || host == "bots.qq.com"
            || host.ends_with(".bots.qq.com"));
    if !allowed {
        return Err("QQ 网关地址域名不在官方白名单内");
    }
    Ok(parsed.into())
}

/// Whether the caller can retry with a simpler message format after a failure.
///
/// Only a confirmed rejection means the request was not accepted. Timeouts,
/// transport errors and malformed receipts stay `Unknown` so a caller never
/// sends a duplicate fallback message after an ambiguous request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum QqSendFailure {
    Auth { http: u16, code: Option<i64> },
    Rejected { http: u16, code: Option<i64> },
    Unknown { http: Option<u16>, reason: &'static str },
}

impl QqSendFailure {
    pub fn is_auth(&self) -> bool {
        matches!(self, Self::Auth { .. })
    }

    pub fn allows_fallback(&self) -> bool {
        matches!(self, Self::Rejected { .. })
    }

    pub fn safe_message(&self) -> String {
        match self {
            Self::Auth { http, code } => format!(
                "QQ 令牌无效或已过期（HTTP {http}{}）",
                code.map(|code| format!("，错误码 {code}")).unwrap_or_default()
            ),
            Self::Rejected { http, code } => format!(
                "QQ 拒绝发送（HTTP {http}{}）",
                code.map(|code| format!("，错误码 {code}")).unwrap_or_default()
            ),
            Self::Unknown { reason, .. } => format!("QQ 发送结果未确认：{reason}"),
        }
    }
}

/// Shared access-token cache lookup (may return a still-valid cached token).
pub async fn qq_access_token(app_id: &str, app_secret: &str) -> Result<std::sync::Arc<str>, String> {
    crate::qq_bot_access_token(app_id, app_secret).await
}

/// Drop the cached token after an authentication failure.
pub fn qq_invalidate_token(token: &std::sync::Arc<str>) {
    crate::qq_bot_invalidate_token(token);
}

pub enum PairingFailure {
    Rejected,
    Network,
}

/// Verify new credentials without reading or populating the delivery cache.
pub async fn pairing_token(app_id: &str, app_secret: &str) -> Result<std::sync::Arc<str>, PairingFailure> {
    super::qq::qq_access_token(
        &client().map_err(|_| PairingFailure::Network)?,
        super::qq::QQ_SERVICE.token_url,
        app_id,
        app_secret,
        true,
    )
    .await
    .map_err(|error| {
        if error.rejected { PairingFailure::Rejected } else { PairingFailure::Network }
    })
}

/// Resolve the WebSocket gateway URL for the bot.
pub async fn qq_gateway_url(token: &std::sync::Arc<str>) -> Result<String, String> {
    qq_gateway_url_from(API_BASE, token).await
}

async fn qq_gateway_url_from(base: &str, token: &std::sync::Arc<str>) -> Result<String, String> {
    let response = client()?
        .get(format!("{base}/gateway"))
        .header("Authorization", format!("QQBot {token}"))
        .send()
        .await
        .map_err(|_| "获取 QQ 网关地址失败：网络请求失败".to_string())?;
    let status = response.status();
    if matches!(
        status,
        reqwest::StatusCode::UNAUTHORIZED | reqwest::StatusCode::FORBIDDEN
    ) {
        crate::qq_bot_invalidate_token(token);
    }
    if !status.is_success() {
        return Err(format!("获取 QQ 网关地址失败（HTTP {}）", status.as_u16()));
    }
    let body = read_bounded_optional(response, QQ_GATEWAY_MAX_BYTES, None)
        .await
        .map_err(|error| match error {
            BoundedReadError::Oversized => "获取 QQ 网关地址失败：响应体过大".to_string(),
            BoundedReadError::Timeout(_) => "获取 QQ 网关地址失败：读取超时".to_string(),
            BoundedReadError::Read(_) => "读取 QQ 网关响应失败".to_string(),
        })?;
    let value: serde_json::Value =
        serde_json::from_slice(&body).map_err(|_| "解析 QQ 网关响应失败".to_string())?;
    let raw = value
        .get("url")
        .and_then(|v| v.as_str())
        .filter(|u| !u.is_empty())
        .ok_or_else(|| format!("获取 QQ 网关地址失败（HTTP {}）", status.as_u16()))?;
    validate_qq_gateway_url(raw).map_err(str::to_string)
}

/// Send one C2C reply segment.
///
/// `content` / `markdown` must already fit one QQ message; callers use the
/// shared `qq_bot_text_chunks` / `qq_bot_markdown_chunks` helpers.
/// Returns `Ok(())` only for a 2xx response with a receipt that confirms
/// acceptance, using the same evidence as automatic notifications.
pub struct QqReplyRequest<'a> {
    pub token: &'a std::sync::Arc<str>,
    pub app_id: &'a str,
    pub openid: &'a str,
    pub msg_id: Option<&'a str>,
    pub seq: u64,
    pub content: &'a str,
    pub markdown: Option<&'a str>,
    pub keyboard_rows: Option<serde_json::Value>,
}

pub async fn qq_send_reply(request: QqReplyRequest<'_>) -> Result<(), QqSendFailure> {
    send_reply_to(request, API_BASE).await
}

pub(super) async fn send_reply_to(
    request: QqReplyRequest<'_>,
    base: &str,
) -> Result<(), QqSendFailure> {
    let QqReplyRequest {
        token,
        app_id,
        openid,
        msg_id,
        seq,
        content,
        markdown,
        keyboard_rows,
    } = request;
    let mut payload = serde_json::json!({
        "msg_seq": seq,
        "msg_type": if markdown.is_some() { 2 } else { 0 },
    });
    if let Some(id) = msg_id.filter(|id| !id.is_empty()) {
        payload["msg_id"] = serde_json::Value::String(id.to_string());
    }
    if let Some(md) = markdown {
        payload["markdown"] = serde_json::json!({ "content": md });
        if let Some(rows) = keyboard_rows {
            payload["keyboard"] = serde_json::json!({ "content": { "rows": rows } });
        }
    } else {
        payload["content"] = serde_json::Value::String(content.to_string());
    }

    let request = client()
        .map_err(|_| QqSendFailure::Unknown {
            http: None,
            reason: "客户端初始化失败",
        })?
        .post(messages_url(base, openid))
        .header("Authorization", format!("QQBot {token}"))
        .header("X-Union-Appid", app_id)
        .json(&payload);

    let response = request.send().await.map_err(|error| QqSendFailure::Unknown {
        http: None,
        reason: if error.is_timeout() {
            "请求超时"
        } else {
            "网络请求失败"
        },
    })?;
    let status = response.status();
    let http = status.as_u16();
    let body = read_bounded_optional(response, QQ_REPLY_MAX_BYTES, None)
        .await
        .map_err(|error| QqSendFailure::Unknown {
            http: Some(http),
            reason: match error {
                BoundedReadError::Oversized => "响应体过大",
                BoundedReadError::Timeout(_) => "读取响应超时",
                BoundedReadError::Read(_) => "读取响应失败",
            },
        })?;
    match MessageResponse::parse(status, &body).decision {
        ReceiptDecision::Accepted => Ok(()),
        ReceiptDecision::Auth(code) => {
            crate::qq_bot_invalidate_token(token);
            log::warn!("QQ command reply auth failed http={http} qq_code={code:?}");
            Err(QqSendFailure::Auth { http, code })
        }
        ReceiptDecision::Rejected(code) => {
            log::warn!("QQ command reply rejected http={http} qq_code={code:?}");
            Err(QqSendFailure::Rejected { http, code })
        }
        ReceiptDecision::Unknown(reason) => {
            log::warn!("QQ command reply unconfirmed http={http} qq_code=None reason={reason}");
            Err(QqSendFailure::Unknown {
                http: Some(http),
                reason,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[test]
    fn shared_chunk_helpers_do_not_drop_text() {
        let text = "a".repeat(9000);
        let chunks = crate::qq_bot_text_chunks(&text);
        assert!(chunks.len() > 1);
        assert!(chunks.iter().all(|chunk| chunk.chars().count() <= 3800));
        let markdown = "line\n".repeat(900);
        let chunks = crate::qq_bot_markdown_chunks(&markdown).unwrap();
        assert!(chunks.len() > 1);
        assert!(chunks.iter().all(|chunk| !chunk.is_empty()));
    }

    #[test]
    fn gateway_url_allowlist_accepts_official_wss_and_rejects_untrusted_targets() {
        for valid in [
            "wss://api.sgroup.qq.com/websocket",
            "wss://sandbox.api.sgroup.qq.com/websocket",
            "wss://sgroup.qq.com/websocket",
            "wss://bots.qq.com/ws",
            "wss://API.SGROUP.QQ.COM:443/websocket?v=1",
        ] {
            assert!(validate_qq_gateway_url(valid).is_ok(), "{valid}");
        }

        for rejected in [
            "",
            " wss://api.sgroup.qq.com/websocket",
            "wss://api.sgroup.qq.com/websocket\n",
            "ws://api.sgroup.qq.com/websocket",
            "https://api.sgroup.qq.com/websocket",
            "ws://127.0.0.1:8080/ws",
            "wss://127.0.0.1/ws",
            "wss://[::1]/ws",
            "wss://169.254.169.254/latest/meta-data/",
            "wss://0x7f000001/ws",
            "wss://evil.example/websocket",
            "wss://fakesgroup.qq.com/websocket",
            "wss://api.sgroup.qq.com.evil.example/websocket",
            "wss://api.sgroup.qq.com@evil.example/websocket",
            "wss://user:pass@api.sgroup.qq.com/websocket",
            "wss://api.sgroup.qq.com:8443/websocket",
            "wss://api.sgroup.qq.com./websocket",
            "wss://api.sgroup.qq.com/websocket#frag",
        ] {
            assert!(validate_qq_gateway_url(rejected).is_err(), "{rejected}");
        }
    }

    async fn serve_once(response: Vec<u8>) -> (String, tokio::task::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 2048];
            let _ = socket.read(&mut buf).await;
            let _ = socket.write_all(&response).await;
            let _ = socket.shutdown().await;
        });
        (format!("http://{addr}"), handle)
    }

    fn chunked_body(chunks: &[&[u8]]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n",
        );
        for chunk in chunks {
            out.extend_from_slice(format!("{:x}\r\n", chunk.len()).as_bytes());
            out.extend_from_slice(chunk);
            out.extend_from_slice(b"\r\n");
        }
        out.extend_from_slice(b"0\r\n\r\n");
        out
    }

    #[tokio::test]
    async fn gateway_url_fetch_validates_host_and_bounds_chunked_response() {
        let token: std::sync::Arc<str> = "mock-token".into();

        // Valid official gateway URL passes.
        let body = br#"{"url":"wss://api.sgroup.qq.com/websocket"}"#;
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        )
        .into_bytes()
        .into_iter()
        .chain(body.iter().copied())
        .collect();
        let (base, server) = serve_once(resp).await;
        assert_eq!(
            qq_gateway_url_from(&base, &token).await.unwrap(),
            "wss://api.sgroup.qq.com/websocket"
        );
        server.await.unwrap();

        // Untrusted gateway URL returned by API is rejected.
        for bad_url in ["ws://127.0.0.1:9000/ws", "wss://evil.example/ws"] {
            let body = serde_json::json!({ "url": bad_url }).to_string();
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            )
            .into_bytes();
            let (base, server) = serve_once(resp).await;
            assert!(qq_gateway_url_from(&base, &token).await.is_err(), "{bad_url}");
            server.await.unwrap();
        }

        // Oversized chunked gateway response is aborted and rejected.
        let piece = vec![b' '; 4096];
        let resp = chunked_body(&[&piece, &piece, &piece, &piece, b"x"]);
        let (base, server) = serve_once(resp).await;
        assert!(qq_gateway_url_from(&base, &token).await.is_err());
        server.await.unwrap();
    }

    #[tokio::test]
    async fn command_reply_oversized_chunked_response_stays_unknown_without_fallback() {
        let piece = vec![b' '; 16 * 1024];
        let resp = chunked_body(&[&piece, &piece, &piece, &piece, b"x"]);
        let (base, server) = serve_once(resp).await;
        let token: std::sync::Arc<str> = "mock-token".into();
        let err = send_reply_to(
            QqReplyRequest {
                token: &token,
                app_id: "123",
                openid: "user",
                msg_id: None,
                seq: 1,
                content: "hi",
                markdown: None,
                keyboard_rows: None,
            },
            &base,
        )
        .await
        .unwrap_err();
        assert!(!err.allows_fallback());
        assert_eq!(
            err,
            QqSendFailure::Unknown {
                http: Some(200),
                reason: "响应体过大",
            }
        );
        server.await.unwrap();
    }
}

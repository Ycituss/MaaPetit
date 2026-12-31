mod destination;

use super::submission::{
    before_deadline, delivery_client, request_deadline, send_request, Deadline, Failure, Progress,
};
use super::{
    report_reqwest_error, status_error, DeliveryCode, DeliveryPhase, NotificationOperation,
    RequestStage,
};
use reqwest::header::{
    HeaderMap, HeaderName, HeaderValue, CONTENT_LENGTH, CONTENT_TYPE, HOST, TRANSFER_ENCODING,
};
use std::time::Duration;

fn http_url(input: &str) -> Result<reqwest::Url, String> {
    let url = input.trim();
    let invalid = || "地址需要以 http:// 或 https:// 开头并包含有效主机".to_owned();
    if !(url.starts_with("https://") || url.starts_with("http://"))
        || url.bytes().any(|byte| byte.is_ascii_control())
    {
        return Err(invalid());
    }
    reqwest::Url::parse(url)
        .ok()
        .filter(reqwest::Url::has_host)
        .ok_or_else(invalid)
}

pub(super) fn valid_destination(url: &str, headers: &str, body: &str) -> bool {
    http_url(url).is_ok()
        && parse_custom_headers(headers).is_ok()
        && render_custom_body(body, "", "", "").is_ok()
}

pub(super) struct Webhook {
    pub id: String,
    pub url: String,
    pub headers: String,
    pub body: String,
}

/// 把标题 / 内容嵌入 JSON 字符串字面量时的转义：用 serde_json 生成字符串表示再去掉外层引号，
/// 覆盖引号、反斜杠、Tab、CR、LF 及其他控制字符，且保留原始换行语义（\r 不丢弃）。
pub(super) fn escape_json_string(value: &str) -> String {
    let serialized = serde_json::to_string(value).unwrap_or_else(|_| "\"\"".to_string());
    serialized
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .unwrap_or("")
        .to_string()
}

/// Walk the original JSON string tokens. A decoded property name followed by
/// a colon is still a key even if a later duplicate would hide its subtree.
/// Copy non-string tokens verbatim so large numbers, spacing and order survive.
pub(super) fn render_custom_body(
    template: &str,
    title: &str,
    content: &str,
    time: &str,
) -> Result<String, String> {
    let invalid = || "请求体模板不是合法 JSON，占位符必须位于 JSON 字符串值内".to_owned();
    // A token outside a string is never valid JSON, even for numeric inputs.
    serde_json::from_str::<serde_json::Value>(template).map_err(|_| invalid())?;
    let values = [
        ("{title}", escape_json_string(title)),
        ("{content}", escape_json_string(content)),
        ("{time}", escape_json_string(time)),
    ];
    let mut output = String::with_capacity(template.len());
    let mut rest = template;
    while let Some(start) = rest.find('"') {
        output.push_str(&rest[..start]);
        rest = &rest[start..];
        let mut token = serde_json::Deserializer::from_str(rest).into_iter::<String>();
        let decoded = token.next().and_then(Result::ok).ok_or_else(invalid)?;
        let (raw, tail) = rest.split_at(token.byte_offset());
        if tail.trim_start().starts_with(':') {
            if values.iter().any(|(name, _)| decoded.contains(name)) {
                return Err("请求体模板中的占位符不能位于 JSON 键名中".to_owned());
            }
            output.push_str(raw);
        } else {
            // Only literal placeholders in the author's template expand.
            // Escaped braces and text inserted by a previous match are data.
            append_value(&mut output, raw, &values);
        }
        rest = tail;
    }
    output.push_str(rest);
    Ok(output)
}

fn append_value(output: &mut String, mut raw: &str, values: &[(&str, String)]) {
    while let Some(index) = raw.find('{') {
        output.push_str(&raw[..index]);
        raw = &raw[index..];
        if let Some((name, value)) = values.iter().find(|(name, _)| raw.starts_with(name)) {
            output.push_str(value);
            raw = &raw[name.len()..];
        } else {
            output.push('{');
            raw = &raw[1..];
        }
    }
    output.push_str(raw);
}

/// Header names are case-insensitive. Report only the line, never its contents.
pub(super) fn parse_custom_headers(headers: &str) -> Result<HeaderMap, String> {
    let mut parsed = HeaderMap::new();
    for (index, line) in headers.lines().enumerate() {
        let line_no = index + 1;
        if line.trim().is_empty() {
            continue;
        }
        let (name, value) = line
            .split_once(':')
            .ok_or_else(|| format!("请求头第 {line_no} 行格式无效（应为「名称: 值」）"))?;
        let name = HeaderName::from_bytes(name.trim().as_bytes())
            .map_err(|_| format!("请求头第 {line_no} 行名称无效"))?;
        if [HOST, CONTENT_LENGTH, TRANSFER_ENCODING].contains(&name) {
            return Err(format!("请求头第 {line_no} 行由客户端管理"));
        }
        if parsed.contains_key(&name) {
            return Err(format!("请求头第 {line_no} 行名称重复"));
        }
        let value = value.trim();
        if !value.is_ascii() {
            return Err(format!("请求头第 {line_no} 行的值无效"));
        }
        let value =
            HeaderValue::from_str(value).map_err(|_| format!("请求头第 {line_no} 行的值无效"))?;
        parsed
            .try_insert(name, value)
            .map_err(|_| "请求头数量过多".to_string())?;
    }
    Ok(parsed)
}

async fn custom_webhook_request(
    config: &Webhook,
    title: &str,
    content: &str,
    private_access: bool,
) -> Result<(reqwest::Client, reqwest::Request), Failure> {
    let invalid = |error| (DeliveryCode::InvalidConfig, error);
    let url = http_url(&config.url).map_err(|error| (DeliveryCode::InvalidUrl, error))?;
    let mut headers = parse_custom_headers(&config.headers).map_err(invalid)?;
    if !headers.contains_key(CONTENT_TYPE) {
        headers
            .try_insert(CONTENT_TYPE, HeaderValue::from_static("application/json"))
            .map_err(|_| invalid("请求头数量过多".into()))?;
    }
    let now = chrono::Local::now().format("%Y-%m-%d %H:%M:%S").to_string();
    let body = render_custom_body(&config.body, title, content, &now).map_err(invalid)?;
    let builder = destination::connection(&url, private_access).await?;
    let client = delivery_client(builder, NotificationOperation::CustomWebhook)?;
    let request = client
        .post(url)
        .headers(headers)
        .body(body)
        .build()
        .map_err(|_| invalid("Webhook 请求配置无效".to_string()))?;
    Ok((client, request))
}

pub(super) async fn send_webhook(
    config: &Webhook,
    title: &str,
    content: &str,
    deadline: Deadline,
    progress: &Progress,
) -> Result<(), Failure> {
    let operation = NotificationOperation::CustomWebhook;
    let deadline = request_deadline(deadline);
    let spec = obsyc_config::WebhookSpec::new(
        config.id.clone(),
        config.url.clone(),
        config.headers.clone(),
        config.body.clone(),
    );
    let private_access = progress
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .bind_webhook(&spec, deadline)?;
    let (client, request) = before_deadline(
        deadline,
        custom_webhook_request(config, title, content, private_access),
    )
    .await??;
    {
        let mut progress = progress.lock().unwrap_or_else(|e| e.into_inner());
        progress.prepare(1, 1, DeliveryPhase::Connect);
    }
    let response = send_request(operation, &client, request, deadline, progress).await?;
    let mut progress = progress.lock().unwrap_or_else(|e| e.into_inner());
    if response.status().is_success() {
        progress.accept();
        Ok(())
    } else {
        // A Webhook rejection is scoped to HTTP status, independently of downstream delivery.
        Err((
            DeliveryCode::WebhookHttpError,
            status_error(response.status()),
        ))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QueueWebhookError {
    InvalidUrl,
    PrivateDenied,
    ClientInit,
    Timeout,
    Redirect(u16),
    HttpStatus(u16),
    RequestFailed,
}

async fn send_queue_webhook_get_with_builder(
    url: reqwest::Url,
    builder: reqwest::ClientBuilder,
    deadline: Deadline,
) -> Result<u16, QueueWebhookError> {
    let client = delivery_client(builder, NotificationOperation::QueueWebhook)
        .map_err(|_| QueueWebhookError::ClientInit)?;
    let request = client
        .get(url)
        .build()
        .map_err(|_| QueueWebhookError::InvalidUrl)?;
    let response = tokio::time::timeout_at(deadline, client.execute(request))
        .await
        .map_err(|_| QueueWebhookError::Timeout)?
        .map_err(|error| {
            report_reqwest_error(
                NotificationOperation::QueueWebhook,
                RequestStage::RequestSend,
                &error,
                None,
            );
            QueueWebhookError::RequestFailed
        })?;
    let status = response.status();
    // Never buffer arbitrary response bodies for fire-and-check queue webhooks.
    drop(response);
    if status.is_success() {
        Ok(status.as_u16())
    } else if status.is_redirection() {
        Err(QueueWebhookError::Redirect(status.as_u16()))
    } else {
        Err(QueueWebhookError::HttpStatus(status.as_u16()))
    }
}

/// Queue Webhook GET reuses the notification destination SSRF checks without
/// local private-network consent: public http/https only, DNS-pinned direct
/// connection, no proxy, no redirects, no retries, and 2xx required.
pub async fn send_queue_webhook_get(
    url: &str,
    timeout: Duration,
) -> Result<u16, QueueWebhookError> {
    let parsed = http_url(url).map_err(|_| QueueWebhookError::InvalidUrl)?;
    let deadline = tokio::time::Instant::now() + timeout;
    let builder = tokio::time::timeout_at(deadline, destination::connection(&parsed, false))
        .await
        .map_err(|_| QueueWebhookError::Timeout)?
        .map_err(|(code, _)| match code {
            DeliveryCode::PrivateWebhookDenied => QueueWebhookError::PrivateDenied,
            _ => QueueWebhookError::InvalidUrl,
        })?;
    send_queue_webhook_get_with_builder(parsed, builder, deadline).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    #[tokio::test]
    async fn public_test_allows_normal_headers_but_owns_authority_and_framing() {
        let mut config = Webhook {
            id: "sample".into(),
            url: "https://1.1.1.1:8443/notify".into(),
            headers: "X-Test: value".into(),
            body: "{}".into(),
        };
        let (_, request) = custom_webhook_request(&config, "", "", false)
            .await
            .unwrap();
        assert_eq!(request.url().as_str(), config.url);
        assert_eq!(request.headers()["x-test"], "value");
        for name in ["hOsT", "Content-Length", "Transfer-Encoding"] {
            config.headers = format!("{name}: private");
            let (code, message) = custom_webhook_request(&config, "", "", false)
                .await
                .unwrap_err();
            assert!(matches!(code, DeliveryCode::InvalidConfig));
            assert!(!message.contains("private"));
        }
    }

    #[tokio::test]
    async fn shared_webhook_contract_covers_planning_and_request_preparation() {
        let fixture: Value =
            serde_json::from_str(include_str!("../../../../tests/webhookContract.json")).unwrap();
        let title = fixture["title"].as_str().unwrap();
        let content = fixture["content"].as_str().unwrap();
        let time = fixture["time"].as_str().unwrap();
        for row in fixture["cases"].as_array().unwrap() {
            let name = row["name"].as_str().unwrap();
            let config = Webhook {
                id: "fixture".into(),
                url: row["url"]
                    .as_str()
                    .unwrap_or("https://1.1.1.1/private-detail")
                    .into(),
                headers: row["headers"].as_str().unwrap_or("").into(),
                body: row["body"].as_str().unwrap_or("{}").into(),
            };
            let issue = row["issue"].as_str();
            assert_eq!(
                valid_destination(&config.url, &config.headers, &config.body),
                issue.is_none(),
                "{name}"
            );
            let request = custom_webhook_request(&config, title, content, true).await;
            if let Some(issue) = issue {
                let (code, message) = request.expect_err(name);
                let expected = if issue == "badUrl" {
                    DeliveryCode::InvalidUrl
                } else {
                    DeliveryCode::InvalidConfig
                };
                assert_eq!(code, expected, "{name}");
                assert!(!message.contains("private-detail"), "{name}");
                if issue == "badBody" {
                    assert!(
                        render_custom_body(&config.body, "3", content, time).is_err(),
                        "{name}"
                    );
                }
            } else {
                let (_, request) = request.expect(name);
                assert_eq!(request.headers().get_all(CONTENT_TYPE).iter().count(), 1);
                let body = render_custom_body(&config.body, title, content, time).unwrap();
                assert_eq!(
                    serde_json::from_str::<Value>(&body).unwrap(),
                    row["expected"],
                    "{name}"
                );
            }
        }
    }

    #[test]
    fn preserves_raw_json_and_escapes_each_input_once() {
        let template = r#"{ "number":9007199254740993, "time":"{time}", "n":1.200e+2 }"#;
        let result = render_custom_body(template, "", "", "\"{title}\r\n").unwrap();
        assert_eq!(
            result,
            r#"{ "number":9007199254740993, "time":"\"{title}\r\n", "n":1.200e+2 }"#
        );
        let nested = |n| format!("{}0{}", "[".repeat(n), "]".repeat(n));
        assert!(valid_destination(
            "https://example.invalid",
            "",
            &nested(127)
        ));
        assert!(!valid_destination(
            "https://example.invalid",
            "",
            &nested(128)
        ));
    }

    #[tokio::test]
    async fn queue_webhook_rejects_invalid_metadata_and_private_destinations() {
        use tokio::net::TcpListener;

        let timeout = Duration::from_secs(2);
        for url in [
            "",
            "   ",
            "not-a-url",
            "file:///etc/passwd",
            "ftp://1.1.1.1/file",
            "https://",
            "http://example.com/\nheader",
            "http://169.254.169.254/latest/meta-data/",
            "http://[fd00:ec2::254]/latest/meta-data/",
            "http://168.63.129.16/machine",
            "http://0.0.0.0/",
            "http://100.100.100.200/",
        ] {
            assert_eq!(
                send_queue_webhook_get(url, timeout).await,
                Err(QueueWebhookError::InvalidUrl),
                "{url}"
            );
        }

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        for url in [
            format!("http://{addr}/notify"),
            "http://127.0.0.1:1/notify".to_string(),
            "http://[::1]:1/notify".to_string(),
            "http://100.64.0.1/notify".to_string(),
            "http://[::ffff:100.64.0.1]/notify".to_string(),
            "http://10.1.2.3/notify".to_string(),
            "http://172.16.0.1/notify".to_string(),
            "http://192.168.1.1/notify".to_string(),
            "http://[fd00::1]/notify".to_string(),
            "http://[::ffff:127.0.0.1]/notify".to_string(),
            "http://0x7f000001/notify".to_string(),
        ] {
            assert_eq!(
                send_queue_webhook_get(&url, timeout).await,
                Err(QueueWebhookError::PrivateDenied),
                "{url}"
            );
        }
        assert!(
            tokio::time::timeout(Duration::from_millis(50), listener.accept())
                .await
                .is_err(),
            "local listener must never be contacted by unapproved queue webhook"
        );
    }

    #[tokio::test]
    async fn queue_webhook_enforces_2xx_blocks_redirects_and_times_out() {
        use std::net::SocketAddr;
        use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
        use tokio::net::TcpListener;

        let host = "webhook.invalid";
        let origin = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = origin.local_addr().unwrap();
        let sink = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let sink_addr = sink.local_addr().unwrap();

        let cases = [
            (200u16, Ok(200)),
            (204u16, Ok(204)),
            (301u16, Err(QueueWebhookError::Redirect(301))),
            (302u16, Err(QueueWebhookError::Redirect(302))),
            (307u16, Err(QueueWebhookError::Redirect(307))),
            (308u16, Err(QueueWebhookError::Redirect(308))),
            (404u16, Err(QueueWebhookError::HttpStatus(404))),
            (503u16, Err(QueueWebhookError::HttpStatus(503))),
        ];

        for (status, expected) in cases {
            let reply = async {
                let (mut socket, _) = origin.accept().await.unwrap();
                let mut lines = BufReader::new(&mut socket).lines();
                let request_line = lines.next_line().await.unwrap().unwrap();
                assert_eq!(request_line, "GET /queue-hook HTTP/1.1");
                let mut authority = None;
                while let Some(line) = lines.next_line().await.unwrap() {
                    if line.is_empty() {
                        break;
                    }
                    if let Some(value) = line.to_ascii_lowercase().strip_prefix("host: ") {
                        authority = Some(value.to_owned());
                    }
                }
                assert_eq!(authority.unwrap(), format!("{host}:{}", addr.port()));
                let response = format!(
                    "HTTP/1.1 {status} Fixture\r\nLocation: http://{sink_addr}/redirected\r\nConnection: close\r\nContent-Length: 0\r\n\r\n"
                );
                socket.write_all(response.as_bytes()).await.unwrap();
            };
            let url = reqwest::Url::parse(&format!("http://{host}:{}/queue-hook", addr.port()))
                .unwrap();
            let builder = destination::direct_connection(host, &[SocketAddr::new(addr.ip(), 0)]);
            let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
            let run = send_queue_webhook_get_with_builder(url, builder, deadline);
            tokio::select! {
                _ = sink.accept() => panic!("redirect reached sink listener for status {status}"),
                (result, ()) = async { tokio::join!(run, reply) } => {
                    assert_eq!(result, expected, "status {status}");
                }
            }
        }

        // Slow server triggers Timeout instead of hanging.
        let slow = async {
            let (_socket, _) = origin.accept().await.unwrap();
            tokio::time::sleep(Duration::from_millis(400)).await;
        };
        let url =
            reqwest::Url::parse(&format!("http://{host}:{}/slow", addr.port())).unwrap();
        let builder = destination::direct_connection(host, &[SocketAddr::new(addr.ip(), 0)]);
        let deadline = tokio::time::Instant::now() + Duration::from_millis(80);
        let (result, ()) = tokio::join!(
            send_queue_webhook_get_with_builder(url, builder, deadline),
            slow
        );
        assert_eq!(result, Err(QueueWebhookError::Timeout));
    }
}

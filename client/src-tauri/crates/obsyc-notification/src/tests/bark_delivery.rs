use super::*;
use serde_json::{json, Value};
use std::io::Write;

const KEY: &str = "SyntheticBarkDeviceKey22";
const OK: &str = r#"{"code":200,"message":"success","timestamp":1725659426}"#;

fn config() -> NotificationConfig {
    serde_json::from_value(json!({
        "type": "bark",
        "id": "bk",
        "deviceKey": KEY,
        "group": "Obsyc",
        "level": "timeSensitive"
    }))
    .unwrap()
}

#[test]
fn arbitrary_ipc_text_never_authorizes_bark() {
    let legacy = run_async(test_external_notification(
        delivery_config("bark"),
        "title".into(),
        "custom".into(),
    ));
    assert!(legacy.unwrap_err().contains("发送测试"));
    let direct = run_async(send_external_notifications_v2(
        vec![delivery_config("bark")],
        "title".into(),
        "custom".into(),
    ));
    assert_eq!(direct[0].status, DeliveryStatus::NotAttempted);
    assert_eq!(direct[0].safe_error_code, Some(DeliveryCode::Interrupted));
    let fixed = run_async(test_external_notification_v2(
        delivery_config("bark"),
        None,
    ));
    assert_eq!(fixed.safe_error_code, Some(DeliveryCode::InvalidConfig));
}

#[test]
fn rejects_non_string_and_invalid_bark_fields() {
    let raw = json!({"type":"bark","id":"bk","deviceKey":KEY});
    let target: NotificationConfig = serde_json::from_value(raw.clone()).unwrap();
    assert!(target.valid_automatic_destination());

    for key in ["deviceKey", "group", "level"] {
        for invalid in [Value::Null, json!(42), json!({})] {
            let mut broken = raw.clone();
            broken[key] = invalid;
            assert!(serde_json::from_value::<NotificationConfig>(broken).is_err());
        }
    }

    for invalid_key in [
        "",
        "short",
        "push",
        "PUSH",
        "https://api.day.app/SyntheticBarkDeviceKey22",
        "Synthetic/BarkKey",
        "enc:v2:locked",
    ] {
        let mut target = config();
        target.device_key = invalid_key.into();
        assert!(!target.valid_automatic_destination(), "{invalid_key}");
    }

    for invalid_level in ["urgent", "high", "ACTIVE", " timeSensitive ", "enc:v2:locked"] {
        let mut target = config();
        target.level = invalid_level.into();
        assert!(!target.valid_automatic_destination(), "{invalid_level}");
    }
    for valid_level in ["", "active", "timeSensitive", "passive", "critical"] {
        let mut target = config();
        target.level = valid_level.into();
        assert!(target.valid_automatic_destination(), "{valid_level}");
    }

    let mut bad_group = config();
    bad_group.group = "line1\nline2".into();
    assert!(!bad_group.valid_automatic_destination());
    bad_group.group = "组".repeat(65);
    assert!(!bad_group.valid_automatic_destination());
    bad_group.group = "组".repeat(64);
    assert!(bad_group.valid_automatic_destination());
}

fn exchange(
    cfg: &NotificationConfig,
    title: &str,
    body: &str,
    replies: &[(u16, &str)],
    progress: Progress,
    revoke: Option<&AtomicBool>,
) -> (ChannelDeliveryResult, Vec<Value>) {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let target = cfg.bark().unwrap();
    let requests = std::thread::scope(|scope| {
        let server = scope.spawn(|| {
            let mut requests = Vec::new();
            for (code, reply_body) in replies {
                let mut stream = accept_with_timeout(listener.try_clone().unwrap()).unwrap();
                let raw = String::from_utf8(read_full_http_request(&mut stream)).unwrap();
                assert!(raw.starts_with("POST /push HTTP/"));
                let (head, payload) = raw.split_once("\r\n\r\n").unwrap();
                assert!(!head.contains(KEY));
                let data: Value = serde_json::from_str(payload).unwrap();
                assert_eq!(data["device_key"], KEY);
                requests.push(data);
                if let Some(active) = revoke {
                    active.store(false, Ordering::SeqCst);
                }
                if *code != 0 {
                    write!(
                        stream,
                        "HTTP/1.1 {code} Test\r\nLocation: http://{addr}/redirect\r\nRetry-After: 30\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{reply_body}",
                        reply_body.len()
                    )
                    .unwrap();
                }
            }
            requests
        });
        run_async(async {
            let result = target
                .send_loopback(
                    addr,
                    title,
                    body,
                    Deadline::now() + Duration::from_secs(5),
                    &progress,
                )
                .await;
            progress.lock().unwrap().finish(result);
        });
        server.join().unwrap()
    });
    listener.set_nonblocking(true).unwrap();
    assert_eq!(
        listener.accept().unwrap_err().kind(),
        std::io::ErrorKind::WouldBlock,
        "unexpected retry or redirect"
    );
    let result = progress.lock().unwrap().snapshot("bk", "bark", false);
    let serialized = serde_json::to_string(&result).unwrap();
    for secret in [KEY, "private-error", "/push"] {
        assert!(!serialized.contains(secret));
    }
    (result, requests)
}

#[test]
fn sends_chunked_unicode_within_apns_budget_and_omits_default_level() {
    let mut cfg = config();
    cfg.level = "active".into();
    cfg.group = "  Obsyc  ".into();
    let long_body = format!("{}🐟\n\"quoted\"\\path", "星".repeat(1000));
    let (result, requests) = exchange(
        &cfg,
        "测试标题",
        &long_body,
        &[(200, OK), (200, OK)],
        Progress::default(),
        None,
    );
    assert_eq!(result.status, DeliveryStatus::Accepted);
    assert_eq!(result.accepted_segments, 2);
    assert_eq!(result.total_segments, Some(2));
    assert_eq!(requests[0]["title"], "测试标题 [1/2]");
    assert_eq!(requests[1]["title"], "测试标题 [2/2]");
    assert_eq!(requests[0]["group"], "Obsyc");
    assert!(requests[0].get("level").is_none());
    let reassembled: String = requests
        .iter()
        .map(|r| r["body"].as_str().unwrap())
        .collect();
    assert_eq!(reassembled, long_body);
    assert!(requests
        .iter()
        .all(|r| serde_json::to_string(r).unwrap().len() < 3600));
}

#[test]
fn preserves_overlong_title_in_body_and_includes_explicit_level() {
    let cfg = config();
    let long_title = "标".repeat(120);
    let (result, requests) = exchange(
        &cfg,
        &long_title,
        "正文内容",
        &[(200, OK)],
        Progress::default(),
        None,
    );
    assert_eq!(result.status, DeliveryStatus::Accepted);
    assert_eq!(requests[0]["level"], "timeSensitive");
    assert_eq!(requests[0]["group"], "Obsyc");
    assert!(requests[0]["body"].as_str().unwrap().starts_with(&long_title));
    assert!(requests[0]["body"].as_str().unwrap().ends_with("正文内容"));
}

#[test]
fn promotes_title_only_messages_into_body_and_omits_whitespace_title() {
    let cfg = config();
    let (result, requests) = exchange(
        &cfg,
        "仅标题通知",
        "   ",
        &[(200, OK)],
        Progress::default(),
        None,
    );
    assert_eq!(result.status, DeliveryStatus::Accepted);
    assert_eq!(requests[0]["body"], "仅标题通知");
    assert!(requests[0].get("title").is_none());

    let (result, requests) = exchange(
        &cfg,
        "   ",
        "仅正文内容",
        &[(200, OK)],
        Progress::default(),
        None,
    );
    assert_eq!(result.status, DeliveryStatus::Accepted);
    assert_eq!(requests[0]["body"], "仅正文内容");
    assert!(requests[0].get("title").is_none());
}

#[test]
fn surfaces_retry_after_and_keeps_response_timeout_unknown() {
    let cfg = config();
    let (result, _) = exchange(&cfg, "测试", "正文", &[(429, "")], Progress::default(), None);
    assert_eq!(result.status, DeliveryStatus::Failed);
    assert_eq!(result.safe_error_code, Some(DeliveryCode::BarkRateLimited));
    let http_err = result.legacy.error.as_deref().unwrap_or("");
    assert!(http_err.contains("30 秒"));
    assert!(http_err.contains("HTTP 429"));

    let (result, _) = exchange(
        &cfg,
        "测试",
        "正文",
        &[(200, r#"{"code":429,"message":"rate limit","timestamp":1725659426}"#)],
        Progress::default(),
        None,
    );
    assert_eq!(result.status, DeliveryStatus::Failed);
    assert_eq!(result.safe_error_code, Some(DeliveryCode::BarkRateLimited));
    let code_err = result.legacy.error.as_deref().unwrap_or("");
    assert!(code_err.contains("30 秒"));
    assert!(code_err.contains("错误码 429"));
    assert!(!code_err.contains("HTTP 429"));

    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let target = cfg.bark().unwrap();
    let progress = Progress::default();
    let (tx, rx) = std::sync::mpsc::channel::<()>();
    std::thread::scope(|scope| {
        let server = scope.spawn(move || {
            let mut stream = accept_with_timeout(listener).unwrap();
            let _ = read_full_http_request(&mut stream);
            write!(stream, "HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\n{{\"code\":200").unwrap();
            let _ = rx.recv_timeout(Duration::from_secs(2));
        });
        run_async(async {
            let result = target
                .send_loopback(
                    addr,
                    "测试",
                    "正文",
                    Deadline::now() + Duration::from_millis(150),
                    &progress,
                )
                .await;
            progress.lock().unwrap().finish(result);
        });
        let _ = tx.send(());
        server.join().unwrap();
    });
    let result = progress.lock().unwrap().snapshot("bk", "bark", false);
    assert_eq!(result.status, DeliveryStatus::Unknown);
    assert_eq!(result.safe_error_code, Some(DeliveryCode::Deadline));
}

#[test]
fn rejects_redirects_and_client_errors_and_keeps_5xx_or_ambiguous_unknown() {
    let oversized = " ".repeat(16 * 1024 + 1) + OK;
    let cfg = config();
    for (code, body, expected, status) in [
        (307, "", DeliveryCode::BarkRejected, DeliveryStatus::Failed),
        (308, "", DeliveryCode::BarkRejected, DeliveryStatus::Failed),
        (400, KEY, DeliveryCode::BarkRejected, DeliveryStatus::Failed),
        (401, "private-error", DeliveryCode::BarkRejected, DeliveryStatus::Failed),
        (403, "private-error", DeliveryCode::BarkRejected, DeliveryStatus::Failed),
        (404, KEY, DeliveryCode::BarkRejected, DeliveryStatus::Failed),
        (413, "", DeliveryCode::BarkRejected, DeliveryStatus::Failed),
        (429, "", DeliveryCode::BarkRateLimited, DeliveryStatus::Failed),
        (
            200,
            r#"{"code":400,"message":"private-error","timestamp":1725659426}"#,
            DeliveryCode::BarkRejected,
            DeliveryStatus::Failed,
        ),
        (
            200,
            r#"{"code":429,"message":"rate limit","timestamp":1725659426}"#,
            DeliveryCode::BarkRateLimited,
            DeliveryStatus::Failed,
        ),
        (500, OK, DeliveryCode::BarkUnavailable, DeliveryStatus::Unknown),
        (503, "", DeliveryCode::BarkUnavailable, DeliveryStatus::Unknown),
        (204, "", DeliveryCode::BarkUnconfirmed, DeliveryStatus::Unknown),
        (200, "{}", DeliveryCode::BarkUnconfirmed, DeliveryStatus::Unknown),
        (
            200,
            r#"[200,"success",1725659426]"#,
            DeliveryCode::BarkUnconfirmed,
            DeliveryStatus::Unknown,
        ),
        (
            200,
            r#"{"code":200,"message":"ok","timestamp":1725659426}"#,
            DeliveryCode::BarkUnconfirmed,
            DeliveryStatus::Unknown,
        ),
        (
            200,
            r#"{"code":200,"message":"success","timestamp":0}"#,
            DeliveryCode::BarkUnconfirmed,
            DeliveryStatus::Unknown,
        ),
        (
            200,
            r#"{"code":400,"code":200,"message":"success","timestamp":1725659426}"#,
            DeliveryCode::BarkUnconfirmed,
            DeliveryStatus::Unknown,
        ),
        (200, oversized.as_str(), DeliveryCode::BarkUnconfirmed, DeliveryStatus::Unknown),
        (0, "", DeliveryCode::RequestFailed, DeliveryStatus::Unknown),
    ] {
        let (result, _) = exchange(&cfg, "测试", "正文", &[(code, body)], Progress::default(), None);
        assert_eq!(result.safe_error_code, Some(expected), "code={code} body={body}");
        assert_eq!(result.status, status, "code={code} body={body}");
    }
}

#[test]
fn keeps_confirmed_prefix_on_revocation_rejection_or_5xx() {
    let cfg = config();
    let long_body = "a".repeat(5200);
    with_notification_host(|host| {
        let (progress, active) = revocable_delivery(host);
        let (result, requests) = exchange(&cfg, "测试", &long_body, &[(200, OK)], progress, Some(&active));
        assert_eq!(requests.len(), 1);
        assert_eq!(result.accepted_segments, 1);
        assert_eq!(result.total_segments, Some(3));
        assert_eq!(result.status, DeliveryStatus::Partial);
        assert_eq!(result.current_segment.state, SegmentState::NotStarted);
    });

    for (code, reply, expected_status) in [
        (429, "", DeliveryStatus::Partial),
        (400, "", DeliveryStatus::Partial),
        (502, "", DeliveryStatus::Unknown),
        (200, "{}", DeliveryStatus::Unknown),
    ] {
        let (result, _) = exchange(
            &cfg,
            "测试",
            &long_body,
            &[(200, OK), (code, reply)],
            Progress::default(),
            None,
        );
        assert_eq!(result.accepted_segments, 1);
        assert_eq!(result.total_segments, Some(3));
        assert_eq!(result.status, expected_status);
    }
}

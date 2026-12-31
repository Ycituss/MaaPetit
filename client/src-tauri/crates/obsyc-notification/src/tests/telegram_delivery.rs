use super::*;
use serde_json::{json, Value};
use std::io::Write;

const TOKEN: &str = "123456:synthetic-test-token-only";
const OK: &str =
    r#"{"ok":true,"result":{"message_id":7,"chat":{"id":-1234},"message_thread_id":17}}"#;

fn config() -> NotificationConfig {
    serde_json::from_value(json!({"type":"telegram", "id":"tg", "botToken":TOKEN,
        "chatId":"-1234", "messageThreadId":"17"}))
    .unwrap()
}

#[test]
fn arbitrary_ipc_text_never_authorizes_telegram() {
    // Use incomplete credentials so a regression cannot reach the real API.
    let legacy = run_async(test_external_notification(
        delivery_config("telegram"),
        "title".into(),
        "custom".into(),
    ));
    assert!(legacy.unwrap_err().contains("发送测试"));
    let direct = run_async(send_external_notifications_v2(
        vec![delivery_config("telegram")],
        "title".into(),
        "custom".into(),
    ));
    assert_eq!(direct[0].status, DeliveryStatus::NotAttempted);
    assert_eq!(direct[0].safe_error_code, Some(DeliveryCode::Interrupted));
    let fixed = run_async(test_external_notification_v2(
        delivery_config("telegram"),
        None,
    ));
    assert_eq!(fixed.safe_error_code, Some(DeliveryCode::InvalidConfig));
}

#[test]
fn rejects_non_string_destinations_instead_of_falling_back_to_the_whole_chat() {
    let mut raw = json!({"type":"telegram","id":"tg","botToken":TOKEN,"chatId":"-1234"});
    for topic in [None, Some("")] {
        if let Some(id) = topic {
            raw["messageThreadId"] = json!(id);
        }
        let target: NotificationConfig = serde_json::from_value(raw.clone()).unwrap();
        assert!(target.valid_automatic_destination());
    }
    for key in ["botToken", "chatId", "messageThreadId"] {
        for invalid in [Value::Null, json!(17), json!({})] {
            let mut broken = raw.clone();
            broken[key] = invalid;
            assert!(serde_json::from_value::<NotificationConfig>(broken).is_err());
        }
    }
}

#[test]
fn validates_destination_before_building_the_bot_url() {
    let mut target = config();
    assert!(target.valid_automatic_destination());
    target.message_thread_id.clear();
    target.chat_id = "1234567890123".into();
    assert!(target.valid_automatic_destination());
    for invalid in ["0", "+23", "@a_channel", "4503599627370496", ""] {
        target.chat_id = invalid.into();
        assert!(!target.valid_automatic_destination());
    }
    for invalid in ["0", "-1", "2147483648", "enc:v2:locked"] {
        let mut target = config();
        target.message_thread_id = invalid.into();
        assert!(!target.valid_automatic_destination());
    }
    for invalid in [
        "",
        "123:bad",
        "123:synthetic-test-token-only/evil",
        "enc:v2:locked",
    ] {
        let mut target = config();
        target.bot_token = invalid.into();
        assert!(!target.valid_automatic_destination());
    }
}

// Synchronize revocation with the first complete request, before issuing its reply.
fn exchange(
    text: &str,
    replies: &[(u16, &str)],
    progress: Progress,
    revoke: Option<&AtomicBool>,
) -> (ChannelDeliveryResult, Vec<Value>) {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let target = config().telegram().unwrap();
    let requests = std::thread::scope(|scope| {
        let server = scope.spawn(|| {
            let mut requests = Vec::new();
            for (code, body) in replies {
                let mut stream = accept_with_timeout(listener.try_clone().unwrap()).unwrap();
                let raw = String::from_utf8(read_full_http_request(&mut stream)).unwrap();
                assert!(raw.starts_with(&format!("POST /bot{TOKEN}/sendMessage HTTP/")));
                let (_, payload) = raw.split_once("\r\n\r\n").unwrap();
                let data: Value = serde_json::from_str(payload).unwrap();
                assert_eq!(data["chat_id"], -1234);
                assert_eq!(data["message_thread_id"], 17);
                assert_eq!(data["link_preview_options"]["is_disabled"], true);
                assert!(data.get("parse_mode").is_none());
                assert!(!payload.contains(TOKEN));
                requests.push(data);
                if let Some(active) = revoke {
                    active.store(false, Ordering::SeqCst);
                }
                if *code != 0 {
                    write!(stream,"HTTP/1.1 {code} Test\r\nLocation: http://{addr}/redirect\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",body.len()).unwrap();
                }
            }
            requests
        });
        run_async(async {
            let result = target
                .send_loopback(
                    addr,
                    text,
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
    let result = progress.lock().unwrap().snapshot("tg", "telegram", false);
    let serialized = serde_json::to_string(&result).unwrap();
    for secret in [TOKEN, "-1234", "private-error", "sendMessage"] {
        assert!(!serialized.contains(secret));
    }
    (result, requests)
}

#[test]
fn sends_plain_unicode_and_checks_each_segment() {
    let text = format!("{}🚀<ok> *plain*\n下一行", "界".repeat(4095));
    let second = OK.replace(":7", ":8");
    let (result, requests) = exchange(
        &text,
        &[(200, OK), (200, &second)],
        Progress::default(),
        None,
    );
    assert_eq!(result.status, DeliveryStatus::Accepted);
    assert_eq!(result.accepted_segments, 2);
    assert_eq!(
        requests
            .iter()
            .map(|r| r["text"].as_str().unwrap())
            .collect::<String>(),
        text
    );
    assert!(requests
        .iter()
        .all(|r| r["text"].as_str().unwrap().encode_utf16().count() <= 4096));
}

#[test]
fn rejects_redirects_and_throttling_and_does_not_retry_lost_or_ambiguous_replies() {
    let oversized = " ".repeat(65537) + OK;
    for (code, body, expected) in [
        (307, "", DeliveryCode::TelegramRejected),
        (308, "", DeliveryCode::TelegramRejected),
        (401, TOKEN, DeliveryCode::TelegramRejected),
        (404, TOKEN, DeliveryCode::TelegramRejected),
        (403, "private-error", DeliveryCode::TelegramRejected),
        (429, "", DeliveryCode::TelegramRateLimited),
        (
            200,
            r#"{"ok":false,"error_code":429,"description":"private-error"}"#,
            DeliveryCode::TelegramRateLimited,
        ),
        (
            200,
            r#"{"ok":false,"error_code":400}"#,
            DeliveryCode::TelegramRejected,
        ),
        (200, oversized.as_str(), DeliveryCode::TelegramUnconfirmed),
        (503, OK, DeliveryCode::TelegramUnconfirmed),
        (200, "{}", DeliveryCode::TelegramUnconfirmed),
        (0, "", DeliveryCode::RequestFailed),
    ] {
        let (result, _) = exchange("plain", &[(code, body)], Progress::default(), None);
        assert_eq!(result.safe_error_code, Some(expected));
        let rejected = matches!(
            expected,
            DeliveryCode::TelegramRejected | DeliveryCode::TelegramRateLimited
        );
        assert_eq!(
            result.status,
            if rejected {
                DeliveryStatus::Failed
            } else {
                DeliveryStatus::Unknown
            }
        );
    }
}

#[test]
fn a_replayed_first_receipt_cannot_confirm_the_third_part() {
    let second = OK.replace(":7", ":8");
    let (result, requests) = exchange(
        &"a".repeat(13000),
        &[(200, OK), (200, &second), (200, OK)],
        Progress::default(),
        None,
    );
    assert_eq!(requests.len(), 3);
    assert_eq!(result.status, DeliveryStatus::Unknown);
    assert_eq!(result.accepted_segments, 2);
    assert_eq!(
        result.safe_error_code,
        Some(DeliveryCode::TelegramUnconfirmed)
    );
}

#[test]
fn keeps_confirmed_prefix_on_revocation_rejection_or_mismatched_receipt() {
    let text = "a".repeat(9000);
    with_notification_host(|host| {
        let (progress, active) = revocable_delivery(host);
        let (result, _) = exchange(&text, &[(200, OK)], progress, Some(&active));
        assert_eq!(result.accepted_segments, 1);
        assert_eq!(result.status, DeliveryStatus::Partial);
        assert_eq!(result.current_segment.state, SegmentState::NotStarted);
    });
    let second = OK.replace(":7", ":8");
    for (code, reply) in [
        (429, String::new()),
        (200, OK.to_owned()),
        (200, second.replace("-1234", "-1235")),
        (200, second.replace("17", "18")),
        (200, second.replace(":8", ":0")),
        (200, second.replace("\"ok\"", "\"ok\":false,\"ok\"")),
        (200, second.replace("\"ok\"", "\"error_code\":429,\"ok\"")),
        (200, second.replace("{\"id\":-1234}", "[-1234]")),
    ] {
        let (result, _) = exchange(
            &text,
            &[(200, OK), (code, &reply)],
            Progress::default(),
            None,
        );
        assert_eq!(result.accepted_segments, 1);
        assert_eq!(result.total_segments, Some(3));
        assert_eq!(
            result.status,
            if code == 429 {
                DeliveryStatus::Partial
            } else {
                DeliveryStatus::Unknown
            }
        );
    }
}

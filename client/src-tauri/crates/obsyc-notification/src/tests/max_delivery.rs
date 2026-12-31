//! Loopback tests for ServerChan Max. Each reply corresponds to one authorized
//! request. Once delivery returns, any queued connection is an unexpected retry.
use super::*;
use std::io::{Read, Write};

fn serverchan_max_config(send_key: &str) -> NotificationConfig {
    serde_json::from_value(serde_json::json!({
        "id": "serverchan-max",
        "type": "serverChanMax",
        "sendKey": send_key,
    }))
    .unwrap()
}

fn serverchan_max_response(status_line: &str, headers: &str, body: &str) -> String {
    format!(
        "HTTP/1.1 {status_line}\r\n{headers}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
}

fn serverchan_max_test_key() -> String {
    format!("scx-475415-{}", "Ab3".repeat(8))
}

fn serverchan_max_truncated_response(
    status_line: &str,
    headers: &str,
    partial_body: &str,
    declared_length: usize,
) -> String {
    format!(
        "HTTP/1.1 {status_line}\r\n{headers}Content-Length: {declared_length}\r\nConnection: close\r\n\r\n{partial_body}"
    )
}

enum Reply<'a> {
    Send(&'a str),
    HoldOpen(&'a str),
    RevokeThenSend(&'a AtomicBool, &'a str),
}

fn deliver(
    title: &str,
    content: &str,
    progress: Progress,
    replies: &[Reply<'_>],
    request_timeout: Duration,
) -> (ChannelDeliveryResult, Vec<String>) {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let endpoint = format!("http://{}/v1/send", listener.local_addr().unwrap());
    let key = serverchan_max_test_key();
    let config = serverchan_max_config(&key);
    let requests = std::thread::scope(|scope| {
        let server = scope.spawn(|| {
            let mut requests = Vec::new();
            for reply in replies {
                let mut stream = accept_with_timeout(listener.try_clone().unwrap())
                    .expect("missing ServerChan Max request");
                let request = String::from_utf8(read_full_http_request(&mut stream)).unwrap();
                assert!(request.contains(&format!("Bearer {key}")));
                requests.push(request);
                let bytes = match reply {
                    Reply::RevokeThenSend(active, response) => {
                        active.store(false, Ordering::SeqCst);
                        response
                    }
                    Reply::HoldOpen(response) | Reply::Send(response) => response,
                };
                stream.write_all(bytes.as_bytes()).unwrap();
                if matches!(reply, Reply::HoldOpen(_)) {
                    assert_eq!(stream.read(&mut [0]).unwrap(), 0, "client must close");
                }
            }
            requests
        });
        run_async(async {
            let result = serverchan_max::ServerChanMaxDelivery {
                send_key: &key,
                endpoint: &endpoint,
                title,
                content,
                deadline: Deadline::now() + Duration::from_secs(5),
                progress: &progress,
            }
            .send(request_timeout)
            .await;
            progress.lock().unwrap().finish(result);
        });
        server.join().unwrap()
    });
    listener.set_nonblocking(true).unwrap();
    assert_eq!(
        listener.accept().unwrap_err().kind(),
        std::io::ErrorKind::WouldBlock,
        "unexpected retry or segment"
    );
    let result = progress
        .lock()
        .unwrap()
        .snapshot(&config.id, &config.kind, false);
    assert!(!result
        .legacy
        .error
        .as_deref()
        .unwrap_or_default()
        .contains(&key));
    (result, requests)
}

fn run_serverchan_max_exchange(response: &str) -> (ChannelDeliveryResult, String) {
    let (result, mut requests) = deliver(
        "Test title",
        "Test body",
        Progress::default(),
        &[Reply::Send(response)],
        Duration::from_secs(4),
    );
    (result, requests.pop().unwrap())
}

#[test]
fn serverchan_max_key_parsing_derives_endpoint_and_validates_destination() {
    use serverchan_max::{server_chan_max_endpoint, server_chan_max_uid};

    let key = serverchan_max_test_key();
    let token = key.rsplit_once('-').unwrap().1;
    assert_eq!(token.len(), 24);
    assert_eq!(server_chan_max_uid(&key), Ok("475415"));
    assert_eq!(server_chan_max_uid(&format!("  {key}  ")), Ok("475415"));
    assert_eq!(server_chan_max_uid(&format!("scx-1-{token}")), Ok("1"));
    let uid_20 = "1".repeat(20);
    assert_eq!(
        server_chan_max_uid(&format!("scx-{uid_20}-{token}")),
        Ok(uid_20.as_str())
    );
    assert_eq!(
        server_chan_max_endpoint("475415"),
        "https://475415.max.ft07.com/v1/send"
    );
    let too_short = format!("scx-475415-{}", &token[..23]);
    let too_long = format!("scx-475415-{token}x");
    let bad_char = format!("scx-475415-{}_", &token[..23]);
    let invalid_keys = vec![
        String::new(),
        format!("sct-203059-{}", "NmTe".repeat(6)),
        format!("SCX-167461-{}", "JeIh".repeat(6)),
        format!("scx-myi-{}", "KzXg".repeat(6)),
        "scx-475415-".to_string(),
        format!("scx--{token}"),
        "scx-475415-abc-def".to_string(),
        "scx-475415-abc_def".to_string(),
        format!("scx-{}-{token}", "1".repeat(21)),
        too_short,
        too_long,
        bad_char,
    ];
    for invalid in &invalid_keys {
        let error = server_chan_max_uid(invalid).unwrap_err();
        assert!(error.contains("SendKey 格式无效"));
        if invalid.len() >= 4 {
            assert!(!error.contains(invalid), "error leaked key: {error}");
        }
    }
    let valid = serverchan_max_config(&key);
    assert!(valid.valid_automatic_destination());
    assert!(!serverchan_max_config("").valid_automatic_destination());
    assert!(!serverchan_max_config("scx-475415-bad-key").valid_automatic_destination());
    for invalid in &invalid_keys {
        assert!(!serverchan_max_config(invalid).valid_automatic_destination());
    }
    assert!(!delivery_config("serverChanMax").valid_automatic_destination());
}

#[test]
fn serverchan_max_rejects_blank_title_before_network() {
    for title in ["", "   "] {
        let (result, _) = deliver(
            title,
            "body",
            Progress::default(),
            &[],
            Duration::from_secs(1),
        );
        assert_eq!(result.status, DeliveryStatus::Failed);
        assert_eq!(result.safe_error_code, Some(DeliveryCode::InvalidConfig));
        assert!(result.legacy.error.unwrap().contains("标题"));
    }
}

#[test]
fn serverchan_max_receipt_requires_matching_decimal_ids_without_errors() {
    use serverchan_max::server_chan_max_confirms_acceptance;

    for accepted in [
        r#"{"pushid":"401","message_id":"401"}"#,
        r#"  {"pushid":"401","message_id":"401","code":0,"extra":123}"#,
    ] {
        assert!(
            server_chan_max_confirms_acceptance(accepted.as_bytes()),
            "{accepted}"
        );
    }
    for rejected in [
        "",
        "not json",
        r#"["401","401"]"#,
        r#"{"pushid":"401","message_id":"402"}"#,
        r#"{"pushid":"abc","message_id":"abc"}"#,
        r#"{"pushid":"-1","message_id":"-1"}"#,
        r#"{"pushid":401,"message_id":401}"#,
        r#"{"pushid":"","message_id":""}"#,
        r#"{"pushid":"401","message_id":"401","code":1}"#,
        r#"{"pushid":"401","message_id":"401","error":"invalid_key"}"#,
        r#"  ["401","402"]"#,
        r#"{"pushid":"401"}"#,
        r#"{"message_id":"402"}"#,
        r#"{"pushid":"","message_id":"402"}"#,
        r#"{"pushid":"   ","message_id":"402"}"#,
        r#"{"pushid":"401","message_id":""}"#,
        r#"{"pushid":"401","pushid":"401","message_id":"401"}"#,
        r#"{"pushid":"401","message_id":"401","message_id":"401"}"#,
    ] {
        assert!(
            !server_chan_max_confirms_acceptance(rejected.as_bytes()),
            "{rejected}"
        );
    }
}

#[test]
fn serverchan_max_posts_bearer_key_as_json_to_v1_send() {
    let key = serverchan_max_test_key();
    let response = serverchan_max_response(
        "200 OK",
        "Content-Type: application/json\r\n",
        r#"{"pushid":"401","message_id":"401"}"#,
    );
    let (result, request) = run_serverchan_max_exchange(&response);
    assert_eq!(result.status, DeliveryStatus::Accepted);
    assert!(result.legacy.success);
    assert!(result.legacy.error.is_none());
    assert_eq!(result.accepted_segments, 1);
    assert_eq!(result.total_segments, Some(1));
    assert_eq!(result.phase, DeliveryPhase::Finished);
    assert!(request.starts_with("POST /v1/send HTTP/1.1\r\n"));
    let (head, body) = request.split_once("\r\n\r\n").unwrap();
    let lower = head.to_ascii_lowercase();
    assert!(head.contains(&format!("Bearer {key}")), "{head}");
    assert!(lower.contains("content-type: application/json"));
    let body: serde_json::Value = serde_json::from_str(body).unwrap();
    assert_eq!(body["title"], "Test title");
    assert_eq!(body["desp"], "Test body");
}

#[test]
fn serverchan_max_missing_receipt_and_other_2xx_stay_unknown_with_detail() {
    let key = serverchan_max_test_key();
    for (status, body, expected_detail) in [
        ("200 OK", r#"{"pushid":"401"}"#, "有效受理凭据"),
        ("200 OK", r#"["401","402"]"#, "有效受理凭据"),
        (
            "202 Accepted",
            r#"{"pushid":"401","message_id":"401"}"#,
            "HTTP 202",
        ),
        ("204 No Content", "", "HTTP 204"),
    ] {
        let response = serverchan_max_response(status, "Content-Type: application/json\r\n", body);
        let (result, request) = run_serverchan_max_exchange(&response);
        assert!(request.contains(&key));
        assert_eq!(
            result.status,
            DeliveryStatus::Unknown,
            "{status}: {result:?}"
        );
        assert!(!result.legacy.success);
        assert_eq!(result.current_segment.state, SegmentState::Unknown);
        assert_eq!(
            result.safe_error_code,
            Some(DeliveryCode::ServerChanMaxUnconfirmed)
        );
        let error = result.legacy.error.unwrap();
        assert!(error.contains(expected_detail), "{status}: {error}");
        assert!(error.contains("投递结果未知"), "{status}: {error}");
        assert!(!error.contains(&key));
    }
}

#[test]
fn serverchan_max_classifies_explicit_rejections_without_leaking_key() {
    use serverchan_max::server_chan_max_error_code;

    let key = serverchan_max_test_key();
    let cases = [
        (
            "400 Bad Request",
            r#"{"error":"invalid_title"}"#,
            "标题无效",
        ),
        ("400 Bad Request", r#"{"code":"invalid_body"}"#, "32 KB"),
        (
            "401 Unauthorized",
            r#"{"error":"invalid_key"}"#,
            "SendKey 无效",
        ),
        (
            "403 Forbidden",
            r#"{"error":"host_mismatch"}"#,
            "域名不匹配",
        ),
        ("403 Forbidden", r#"{"error":"key_disabled"}"#, "已停用"),
        ("403 Forbidden", r#"{"error":"banned"}"#, "封禁"),
        ("403 Forbidden", r#"{"error":"forbidden"}"#, "forbidden"),
        ("404 Not Found", "missing", "HTTP 404"),
    ];
    for (status, response_body, expected) in cases {
        let response =
            serverchan_max_response(status, "Content-Type: application/json\r\n", response_body);
        let (result, request) = run_serverchan_max_exchange(&response);
        assert!(request.contains(&key));
        assert_eq!(
            result.status,
            DeliveryStatus::Failed,
            "{status}: {result:?}"
        );
        assert_eq!(result.current_segment.state, SegmentState::Rejected);
        assert_eq!(
            result.safe_error_code,
            Some(DeliveryCode::ServerChanMaxRejected)
        );
        let error = result.legacy.error.unwrap();
        assert!(error.contains(expected), "{status}: {error}");
        assert!(!error.contains(&key), "error leaked key: {error}");
    }
    assert_eq!(
        server_chan_max_error_code(br#"{"error":"banned"}"#),
        Some("banned")
    );
    assert_eq!(
        server_chan_max_error_code(br#"{"code":"key_disabled"}"#),
        Some("key_disabled")
    );
    assert_eq!(
        server_chan_max_error_code(br#"{"error":"secret-looking"}"#),
        None
    );
}

#[test]
fn serverchan_max_429_reports_retry_after_without_retrying() {
    let key = serverchan_max_test_key();
    let response = serverchan_max_response(
        "429 Too Many Requests",
        "Retry-After: 17\r\nContent-Type: application/json\r\n",
        r#"{"error":"too_many_requests","scope":"sendkey"}"#,
    );
    let (result, request) = run_serverchan_max_exchange(&response);
    assert!(request.contains(&key));
    assert_eq!(result.status, DeliveryStatus::Failed);
    assert_eq!(result.current_segment.state, SegmentState::Rejected);
    assert_eq!(
        result.safe_error_code,
        Some(DeliveryCode::ServerChanMaxRateLimited)
    );
    let error = result.legacy.error.unwrap();
    assert!(error.contains("17 秒"), "{error}");
    assert!(error.contains("429"), "{error}");
    assert!(!error.contains(&key));

    for (headers, expected) in [
        ("Content-Type: application/json\r\n", "稍后重试"),
        (
            "Retry-After: 0\r\nContent-Type: application/json\r\n",
            "稍后重试",
        ),
    ] {
        let response = serverchan_max_response("429 Too Many Requests", headers, "");
        let (result, _) = run_serverchan_max_exchange(&response);
        assert_eq!(result.status, DeliveryStatus::Failed);
        assert_eq!(
            result.safe_error_code,
            Some(DeliveryCode::ServerChanMaxRateLimited)
        );
        let error = result.legacy.error.unwrap();
        assert!(error.contains(expected), "{error}");
        if headers.contains("Retry-After: 0") {
            assert!(!error.contains("0 秒"), "{error}");
        }
    }
}

#[test]
fn serverchan_max_5xx_returns_unknown_without_waiting_for_body_or_retrying() {
    for (status, code) in [
        ("500 Internal Server Error", "500"),
        ("502 Bad Gateway", "502"),
        ("503 Service Unavailable", "503"),
        ("504 Gateway Timeout", "504"),
    ] {
        let partial =
            serverchan_max_truncated_response(status, "Content-Type: text/plain\r\n", "", 1024);
        // Only send headers. The client must return Unavailable and close
        // the connection, rather than timing out while reading the body.
        let (result, _) = deliver(
            "Test title",
            "Test body",
            Progress::default(),
            &[Reply::HoldOpen(&partial)],
            Duration::from_secs(4),
        );
        assert_eq!(
            result.status,
            DeliveryStatus::Unknown,
            "{status}: {result:?}"
        );
        assert_eq!(
            result.current_segment.state,
            SegmentState::Unknown,
            "{status}"
        );
        assert_eq!(
            result.safe_error_code,
            Some(DeliveryCode::ServerChanMaxUnavailable),
            "{status}"
        );
        let error = result.legacy.error.unwrap();
        assert!(error.contains(&format!("HTTP {code}")), "{status}: {error}");
        assert!(error.contains("投递结果未知"), "{status}: {error}");
    }
}

#[test]
fn serverchan_max_never_replays_a_request_without_a_complete_receipt() {
    let partial = serverchan_max_truncated_response(
        "200 OK",
        "Content-Type: application/json\r\n",
        r#"{"pushid":"401""#,
        64,
    );
    for (reply, expected) in [
        (Reply::Send(""), DeliveryCode::RequestFailed),
        (Reply::Send(&partial), DeliveryCode::ResponseReadFailed),
        (Reply::HoldOpen(&partial), DeliveryCode::Deadline),
        (Reply::HoldOpen(""), DeliveryCode::Deadline),
    ] {
        let (result, _) = deliver(
            "Test title",
            "Test body",
            Progress::default(),
            &[reply],
            Duration::from_millis(500),
        );
        assert_eq!(result.status, DeliveryStatus::Unknown);
        assert_eq!(result.current_segment.state, SegmentState::Unknown);
        assert_eq!(result.safe_error_code, Some(expected));
        assert!(result.legacy.error.unwrap().contains("投递结果未知"));
    }
}

#[test]
fn serverchan_max_does_not_retry_body_read_failure_for_4xx_or_429() {
    let cases = [
        (
            "400 Bad Request",
            "Content-Type: application/json\r\n",
            DeliveryCode::ServerChanMaxRejected,
            "HTTP 400",
        ),
        (
            "401 Unauthorized",
            "Content-Type: application/json\r\n",
            DeliveryCode::ServerChanMaxRejected,
            "SendKey 无效",
        ),
        (
            "403 Forbidden",
            "Content-Type: application/json\r\n",
            DeliveryCode::ServerChanMaxRejected,
            "HTTP 403",
        ),
        (
            "429 Too Many Requests",
            "Retry-After: 17\r\nContent-Type: application/json\r\n",
            DeliveryCode::ServerChanMaxRateLimited,
            "17 秒",
        ),
        (
            "429 Too Many Requests",
            "Retry-After: 0\r\nContent-Type: application/json\r\n",
            DeliveryCode::ServerChanMaxRateLimited,
            "稍后重试",
        ),
    ];
    for (status_line, headers, expected_code, expected_message) in cases {
        let truncated =
            serverchan_max_truncated_response(status_line, headers, r#"{"error":"x""#, 64);
        let (result, _) = run_serverchan_max_exchange(&truncated);
        assert_eq!(
            result.status,
            DeliveryStatus::Failed,
            "{status_line}: {result:?}"
        );
        assert_eq!(result.current_segment.state, SegmentState::Rejected);
        assert_eq!(result.safe_error_code, Some(expected_code));
        let error = result.legacy.error.unwrap();
        assert!(error.contains(expected_message), "{status_line}: {error}");
    }
}

#[test]
fn serverchan_max_batch_deadline_keeps_explicit_rejection_while_reading_body() {
    for (status_line, expected_message) in [
        ("400 Bad Request", "HTTP 400"),
        ("403 Forbidden", "HTTP 403"),
    ] {
        let key = serverchan_max_test_key();
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let mut stream = accept_with_timeout(listener).expect("missing ServerChan Max request");
            let request =
                String::from_utf8_lossy(&read_full_http_request(&mut stream)).into_owned();
            let partial = serverchan_max_truncated_response(
                status_line,
                "Content-Type: application/json\r\n",
                r#"{"error":"x""#,
                64,
            );
            stream.write_all(partial.as_bytes()).unwrap();
            stream.flush().unwrap();
            stream
                .set_read_timeout(Some(Duration::from_secs(2)))
                .unwrap();
            assert_eq!(stream.read(&mut [0]).unwrap(), 0);
            request
        });
        let endpoint = format!("http://{address}/v1/send");
        let task_key = key.clone();
        let results = run_async(async move {
            let outer_deadline = Deadline::now() + Duration::from_millis(200);
            let inner_deadline = Deadline::now() + Duration::from_secs(5);
            let job = executor::Job {
                id: "serverchan-max".into(),
                kind: "serverChanMax".into(),
                guard: None,
                send: move |progress: Progress| async move {
                    serverchan_max::ServerChanMaxDelivery {
                        send_key: &task_key,
                        endpoint: &endpoint,
                        title: "Test title",
                        content: "Test body",
                        deadline: inner_deadline,
                        progress: &progress,
                    }
                    .send(Duration::from_secs(5))
                    .await
                },
            };
            executor::execute([job], outer_deadline).await
        });
        let request = server.join().unwrap();
        assert!(request.contains(&key));
        assert_eq!(results.len(), 1);
        let result = &results[0];
        assert_eq!(
            result.status,
            DeliveryStatus::Failed,
            "{status_line}: {result:?}"
        );
        assert_eq!(result.current_segment.state, SegmentState::Rejected);
        assert_eq!(
            result.safe_error_code,
            Some(DeliveryCode::ServerChanMaxRejected)
        );
        let error = result.legacy.error.as_deref().unwrap();
        assert!(error.contains(expected_message), "{status_line}: {error}");
        assert!(!error.contains(&key));
    }
}

#[test]
fn serverchan_max_invalid_key_fails_before_network_and_never_echoes_key() {
    let key = "scx-123456-not-valid";
    let config = serverchan_max_config(key);
    let scm = serverchan_max::ServerChanMax {
        send_key: key.to_string(),
    };
    let progress = Progress::default();
    run_async(async {
        let result = serverchan_max::send_server_chan_max(
            &scm,
            "Test title",
            "Test body",
            Deadline::now() + Duration::from_secs(5),
            &progress,
        )
        .await;
        progress.lock().unwrap().finish(result);
    });
    let result = progress
        .lock()
        .unwrap()
        .snapshot(&config.id, &config.kind, false);
    assert_eq!(result.status, DeliveryStatus::Failed);
    assert_eq!(result.safe_error_code, Some(DeliveryCode::InvalidConfig));
    let error = result.legacy.error.unwrap();
    assert!(error.contains("SendKey 格式无效"));
    assert!(!error.contains(key));
}

#[test]
fn serverchan_max_sealed_send_key_is_rejected_before_network() {
    let config = serverchan_max_config("enc:v2:sealed-value");
    let results = run_async(deliver_batch(
        [(config, None)],
        "Test title".into(),
        "Test body".into(),
        true,
        Deadline::now() + Duration::from_secs(5),
    ));
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].status, DeliveryStatus::Failed);
    assert_eq!(
        results[0].safe_error_code,
        Some(DeliveryCode::InvalidConfig)
    );
    assert!(!results[0]
        .legacy
        .error
        .as_deref()
        .unwrap()
        .contains("sealed-value"));
}

fn acceptance(id: u64) -> String {
    serverchan_max_response(
        "200 OK",
        "Content-Type: application/json\r\n",
        &format!(r#"{{"pushid":"{id}","message_id":"{id}"}}"#),
    )
}

#[test]
fn serverchan_max_splits_unicode_and_preserves_title_and_body_at_boundaries() {
    let title = "标题".repeat(50);
    let exact = "🐟".repeat(8 * 1024);
    let oversized = format!("{}末尾", "🐟".repeat(8 * 1024));
    let long_title = format!("{title}🌳");
    let replies: Vec<_> = (1..=10).map(acceptance).collect();
    let nine_parts = exact.repeat(9);
    let needs_suffix_space = "鱼".repeat(95);
    for (heading, content, total, preserve) in [
        (" 单段", "", 1, false),
        (&title, &exact, 1, false),
        (&long_title, "说明", 1, true),
        ("短标题", &oversized, 2, false),
        (&title, &oversized, 2, true),
        (&long_title, &exact, 2, true),
        (&needs_suffix_space, &nine_parts, 10, true),
    ] {
        let script: Vec<_> = replies[..total]
            .iter()
            .map(|reply| Reply::Send(reply))
            .collect();
        let (result, requests) = deliver(
            heading,
            content,
            Progress::default(),
            &script,
            Duration::from_secs(4),
        );
        assert_eq!(result.status, DeliveryStatus::Accepted);
        assert_eq!(result.accepted_segments, total);
        assert_eq!(result.total_segments, Some(total));
        assert_eq!(result.current_segment.index, Some(total));
        assert_eq!(result.phase, DeliveryPhase::Finished);
        let mut joined = String::new();
        for (offset, request) in requests.iter().enumerate() {
            let (_, json) = request.split_once("\r\n\r\n").unwrap();
            let payload: serde_json::Value = serde_json::from_str(json).unwrap();
            let part = payload["desp"].as_str().unwrap();
            assert!(part.len() <= 32 * 1024);
            joined.push_str(part);
            let suffix = match total {
                1 => String::new(),
                _ => format!(" [{}/{total}]", offset + 1),
            };
            let mut expected = heading.chars().take(100 - suffix.len()).collect::<String>();
            expected.push_str(&suffix);
            assert_eq!(payload["title"], expected);
        }
        if preserve {
            assert_eq!(joined, format!("{heading}\n\n{content}"));
        } else {
            assert_eq!(joined, content);
        }
    }
}

#[test]
fn serverchan_max_revocation_before_first_receipt_stops_next_submission() {
    with_notification_host(|host| {
        let (progress, active) = revocable_delivery(host);
        let (result, _) = deliver(
            "标题",
            &"a".repeat(32 * 1024 + 1),
            progress,
            &[Reply::RevokeThenSend(&active, &acceptance(1))],
            Duration::from_secs(4),
        );
        assert_eq!(result.status, DeliveryStatus::Partial);
        assert_eq!(result.total_segments, Some(2));
        assert_eq!(result.accepted_segments, 1);
        assert_eq!(result.current_segment.index, Some(2));
        assert_eq!(result.current_segment.state, SegmentState::NotStarted);
        assert_eq!(result.safe_error_code, Some(DeliveryCode::Interrupted));
    });
}

#[test]
fn serverchan_max_stops_after_second_segment_rejection_or_uncertainty() {
    let rejected = serverchan_max_response("401 Unauthorized", "", "");
    let limited = serverchan_max_response("429 Too Many Requests", "Retry-After: 17\r\n", "");
    let conflicting = serverchan_max_response("200 OK", "", r#"{"pushid":"2","message_id":"3"}"#);
    for (reply, code, detail) in [
        (
            rejected.as_str(),
            DeliveryCode::ServerChanMaxRejected,
            "HTTP 401",
        ),
        (&limited, DeliveryCode::ServerChanMaxRateLimited, "17 秒"),
        (
            &conflicting,
            DeliveryCode::ServerChanMaxUnconfirmed,
            "投递结果未知",
        ),
        ("", DeliveryCode::RequestFailed, "投递结果未知"),
    ] {
        let (result, _) = deliver(
            "标题",
            &"a".repeat(64 * 1024 + 1),
            Progress::default(),
            &[Reply::Send(&acceptance(1)), Reply::Send(reply)],
            Duration::from_secs(4),
        );
        assert_eq!(result.total_segments, Some(3));
        assert_eq!(result.accepted_segments, 1);
        assert_eq!(result.current_segment.index, Some(2));
        assert_eq!(result.safe_error_code, Some(code));
        assert!(result.legacy.error.unwrap().contains(detail));
        if matches!(
            code,
            DeliveryCode::ServerChanMaxRejected | DeliveryCode::ServerChanMaxRateLimited
        ) {
            assert_eq!(result.status, DeliveryStatus::Partial);
            assert_eq!(result.current_segment.state, SegmentState::Rejected);
        } else {
            assert_eq!(result.status, DeliveryStatus::Unknown);
            assert_eq!(result.current_segment.state, SegmentState::Unknown);
        }
    }
}

#[test]
fn serverchan_max_bounds_chunked_receipts_without_losing_4xx_evidence() {
    let receipt = r#"{"pushid":"1","message_id":"1"}"#;
    let padding = " ".repeat(16 * 1024 - receipt.len());
    for (status, tail, expected) in [
        ("200 OK", "", DeliveryStatus::Accepted),
        ("200 OK", " ", DeliveryStatus::Unknown),
        ("403 Forbidden", " ", DeliveryStatus::Failed),
    ] {
        let response = format!(
            "HTTP/1.1 {status}\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n{:x}\r\n{padding}\r\n{:x}\r\n{receipt}{tail}\r\n0\r\n\r\n",
            padding.len(),receipt.len()+tail.len()
        );
        let (result, _) = run_serverchan_max_exchange(&response);
        assert_eq!(result.status, expected);
        if expected == DeliveryStatus::Unknown {
            assert_eq!(
                result.safe_error_code,
                Some(DeliveryCode::ServerChanMaxUnconfirmed)
            );
        }
    }
}

#[test]
fn serverchan_max_never_forwards_a_redirect() {
    let sink = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let target = sink.local_addr().unwrap();
    let redirect = serverchan_max_response(
        "307 Temporary Redirect",
        &format!("Location: http://{target}/v1/send\r\n"),
        "",
    );
    let (result, _) = run_serverchan_max_exchange(&redirect);
    assert_eq!(result.status, DeliveryStatus::Failed);
    sink.set_nonblocking(true).unwrap();
    assert_eq!(
        sink.accept().unwrap_err().kind(),
        std::io::ErrorKind::WouldBlock
    );
}

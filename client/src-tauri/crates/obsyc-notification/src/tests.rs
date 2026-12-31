use super::*;
use super::qq::{
    chunk_text, markdown_chunks, qq_payload, split_markdown_lines,
    QQ_MARKDOWN_LIMIT, QQ_TEXT_CHUNK_LIMIT,
};
use super::submission::{before_deadline, Progress};
use std::sync::atomic::{AtomicBool, Ordering};
use super::webhook::{escape_json_string, render_custom_body, parse_custom_headers};

#[test]
fn markdown_escape_keeps_midline_hashes_and_escapes_block_markers() {
    assert_eq!(markdown_escape("Job #1 & #2 (ok)"), "Job #1 & #2 (ok)");
    assert_eq!(markdown_escape("12-16 · 09:00–09:30"), "12-16 · 09:00–09:30");
    assert_eq!(
        markdown_escape("# heading\n  > quote\n- item\n[a] *b* _c_ `d`"),
        "\\# heading\n  \\> quote\n\\- item\n\\[a\\] \\*b\\* \\_c\\_ \\`d\\`"
    );
    assert_eq!(
        report_markdown("[Report] *today*", "# Title\nJob #1"),
        "**\\[Report\\] \\*today\\***\n\n\\# Title\nJob #1"
    );
}

#[test]
fn plain_test_notifications_keep_the_source_in_every_locale() {
    for locale in ["zh-CN", "zh-TW", "en-US", "ja-JP", "ko-KR", "vi-VN"] {
        for kind in ["customWebhook", "qqBot", "telegram", "bark"] {
            let mut config = delivery_config(kind);
            let date = chrono::NaiveDate::from_ymd_opt(2024, 2, 29).unwrap();
            let (title, body) = test_message(&mut config, Some(locale), date);
            assert!(title.starts_with("02-29"));
            assert!(body.contains("Obsyc"));
            assert!(config.qq_markdown.is_none());
        }
    }
}

#[test]
fn test_title_uses_the_local_calendar_day() {
    let instant = chrono::DateTime::parse_from_rfc3339("2025-12-31T23:30:00Z").unwrap();
    for (hours, expected) in [(-8, "12-31"), (8, "01-01")] {
        let zone = chrono::FixedOffset::east_opt(hours * 3600).unwrap();
        let date = instant.with_timezone(&zone).date_naive();
        let (title, _) = test_message(&mut delivery_config("qqBot"), Some("en-US"), date);
        assert!(title.starts_with(expected));
    }
}

#[test]
fn qq_shopping_markdown_preserves_all_ten_item_and_code_pairs() {
    let body = (1..=10)
        .map(|n| format!("[物品{n}]\n星空码：CODE{n}"))
        .collect::<Vec<_>>()
        .join("\n\n");
    let markdown = report_markdown("🔔 购物提醒", &body);
    let chunks = markdown_chunks(&markdown).unwrap();
    assert_eq!(chunks.len(), 1);
    let payload = qq_payload(true, chunks[0].clone());
    let mut paragraphs = payload["markdown"]["content"]
        .as_str()
        .unwrap()
        .split("\n\n");
    assert_eq!(paragraphs.next(), Some("**🔔 购物提醒**"));
    for n in 1..=10 {
        let expected = format!("\\[物品{n}\\]  \n星空码：CODE{n}");
        assert_eq!(paragraphs.next(), Some(expected.as_str()));
    }
    assert_eq!(paragraphs.next(), None);
}

#[test]
fn markdown_keeps_paragraphs_inside_messages_only() {
    let body = "\n标题\n\n🎣 钓鱼小结\n用时\n\nObsyc敬上\n";
    assert_eq!(
        markdown_chunks(body).unwrap(),
        ["标题\n\n🎣 钓鱼小结  \n用时\n\nObsyc敬上"]
    );
    let full = "x".repeat(1800);
    assert_eq!(markdown_chunks(&full).unwrap(), [full.as_str()]);
    assert!(markdown_chunks(&format!("{full}\n\n🎣 钓鱼小结")).is_err());
    let first = "🐟".repeat(896);
    let chunks = markdown_chunks(&format!("{first}\n\n🎣 钓鱼小结")).unwrap();
    assert_eq!(
        chunks,
        [
            format!("（1/2）  \n{first}"),
            "（2/2）  \n🎣 钓鱼小结".into()
        ]
    );
    assert_eq!(
        markdown_chunks(&format!("{}\n\nA", "x".repeat(1797)))
            .unwrap()
            .len(),
        1
    );
}

#[test]
fn qq_formats_and_line_boundaries() {
    let plain = qq_payload(false, "test".into());
    assert_eq!(plain["msg_type"], 0);
    assert_eq!(plain["content"], "test");
    assert!(plain.get("markdown").is_none());
    let body = format!("**{}**\n{}", "🐟".repeat(800), "x".repeat(201));
    let chunks = markdown_chunks(&body).unwrap();
    assert_eq!(chunks.len(), 2);
    assert_eq!(chunks[0], format!("（1/2）  \n**{}**", "🐟".repeat(800)));
    assert_eq!(chunks[1], format!("（2/2）  \n{}", "x".repeat(201)));
    let md = qq_payload(true, chunks[0].clone());
    assert_eq!(md["msg_type"], 2);
    assert_eq!(md["markdown"]["content"], chunks[0]);
    assert!(md.get("content").is_none());
    assert!(markdown_chunks(&"🐟".repeat(901)).is_err());
}

#[test]
fn markdown_recounts_prefixes_when_nine_segments_become_ten() {
    let mut lines = vec!["🐟".repeat(895); 8];
    lines.extend(["a".repeat(900), "b".repeat(897)]);
    let body = lines.join("\n");
    assert_eq!(
        split_markdown_lines(&body, QQ_MARKDOWN_LIMIT)
            .unwrap()
            .len(),
        9
    );
    let chunks = markdown_chunks(&body).unwrap();
    assert_eq!(chunks.len(), 10);
    for (i, chunk) in chunks.iter().enumerate() {
        assert!(chunk.encode_utf16().count() <= QQ_MARKDOWN_LIMIT);
        assert_eq!(*chunk, format!("（{}/10）  \n{}", i + 1, lines[i]));
    }
}

fn delivery_config(kind: &str) -> NotificationConfig {
    serde_json::from_value(serde_json::json!({ "id": "channel", "type": kind })).unwrap()
}

#[test]
fn weixin_rejection_and_missing_ack_have_distinct_feedback() {
    let config = delivery_config("clawbotLive");
    for (code, status) in [
        (DeliveryCode::WeixinCandidate, DeliveryStatus::Unknown),
        (DeliveryCode::WeixinRejected, DeliveryStatus::Failed),
        (DeliveryCode::WeixinUnconfirmed, DeliveryStatus::Unknown),
    ] {
        let mut progress = DeliveryProgress::simulated_response();
        progress.finish(Err((code, "fixture".into())));
        let result = progress.snapshot(&config.id, &config.kind, false);
        assert_eq!(result.status, status);
        check_diagnostic(&result);
        if !matches!(code, DeliveryCode::WeixinCandidate) {
            assert!(result.legacy.error.unwrap().contains("fixture"));
        }
    }
}

#[test]
fn expired_weixin_consent_never_reports_a_broken_binding_or_an_in_flight_send() {
    let config = delivery_config("clawbotLive");
    let mut progress = DeliveryProgress::default();
    progress.prepare(1, 1, DeliveryPhase::Connect);
    let result = progress.begin_send(Deadline::now() + Duration::from_secs(1), || false);
    progress.finish(result);
    let receipt = progress.snapshot(&config.id, &config.kind, false);
    assert_eq!(receipt.status, DeliveryStatus::NotAttempted);
    assert_eq!(receipt.current_segment.state, SegmentState::NotStarted);
    assert!(matches!(
        receipt.safe_error_code,
        Some(DeliveryCode::Interrupted)
    ));
}

#[test]
fn public_weixin_ids_and_deserialized_permits_cannot_authorize_reports() {
    for id in ["receipt", "receipt:0", "receipt:2"] {
        let config: NotificationConfig = serde_json::from_value(serde_json::json!({
            "type": "clawbotLive", "id": id, "weixin": true, "permit": true,
        })).unwrap();
        let receipts = run_async(send_external_notifications_v2(
            vec![config], "report".into(), "fixture".into(),
        ));
        let (actual, kind, evidence) = receipts[0].evidence();
        assert_eq!((actual, kind), (id, "clawbotLive"));
        assert_eq!(evidence.status, DeliveryStatus::NotAttempted);
        assert_eq!(evidence.current_segment.state, SegmentState::NotStarted);
        assert!(matches!(evidence.safe_error_code, Some(DeliveryCode::Interrupted)));
    }
}

#[test]
fn legacy_test_cannot_supply_arbitrary_weixin_content() {
    let result = run_async(test_external_notification(
        delivery_config("clawbotLive"), "title".into(), "custom content".into(),
    ));
    assert_eq!(result.unwrap_err(), "请使用微信渠道的发送测试按钮。");
}

#[test]
fn legacy_test_always_uses_fixed_sample_and_strips_caller_markdown() {
    let date = chrono::NaiveDate::from_ymd_opt(2026, 12, 24).unwrap();
    for kind in ["customWebhook", "qqBot", "serverChanMax"] {
        let mut cfg = delivery_config(kind);
        cfg.qq_markdown = Some("attacker-supplied-markdown".into());
        let (prepared, title, content) = prepare_legacy_test(cfg, date).unwrap();
        assert_eq!(title, "12-24：测试通知");
        assert!(content.contains("这是一条示意通知"));
        assert!(prepared.qq_markdown.is_none());
    }
    let mut qq_md = delivery_config("qqBot");
    qq_md.format = Some("markdown".into());
    qq_md.qq_markdown = Some("attacker-supplied-markdown".into());
    let (prepared, _, _) = prepare_legacy_test(qq_md, date).unwrap();
    let md = prepared.qq_markdown.expect("fixed markdown sample");
    assert!(md.contains("测试样例") && !md.contains("attacker-supplied-markdown"));

    assert_eq!(
        run_async(test_external_notification(
            delivery_config("systemNotification"),
            "attacker-title".into(),
            "attacker-body".into(),
        ))
        .unwrap_err(),
        "Desktop command required"
    );

    // Legacy test still never grants private webhook access.
    let private_hook = NotificationConfig {
        url: Some("http://127.0.0.1/private".into()),
        body: Some("{}".into()),
        ..delivery_config("customWebhook")
    };
    let err = run_async(test_external_notification(
        private_hook,
        "attacker-title".into(),
        "attacker-body".into(),
    ))
    .unwrap_err();
    assert!(!err.contains("attacker") && !err.contains("127.0.0.1"));
}

#[test]
fn qq_token_send_and_portal_reject_oversized_chunked_responses() {
    use std::io::{Read, Write};

    fn chunked(pieces: &[&[u8]]) -> Vec<u8> {
        let mut out = Vec::from(
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n".as_slice(),
        );
        for piece in pieces {
            out.extend_from_slice(format!("{:x}\r\n", piece.len()).as_bytes());
            out.extend_from_slice(piece);
            out.extend_from_slice(b"\r\n");
        }
        out.extend_from_slice(b"0\r\n\r\n");
        out
    }

    // 1. QQ portal request rejects both oversized Content-Length and oversized chunked body.
    for response in [
        format!(
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            QQ_PORTAL_MAX_BYTES + 1
        )
        .into_bytes(),
        chunked(&[&vec![b'a'; 32 * 1024], &vec![b'b'; 32 * 1024], b"x"]),
    ] {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut buf = [0u8; 1024];
            let _ = stream.read(&mut buf);
            let _ = stream.write_all(&response);
        });
        let client = build_http_client(NotificationOperation::QqBindStart, CHANNEL_TIMEOUT_SECS, false).unwrap();
        let err = run_async(qq_portal_request_to(
            &base,
            client,
            NotificationOperation::QqBindStart,
            "/lite/create_bind_task",
            serde_json::json!({}),
            None,
        ))
        .unwrap_err();
        assert!(err.contains("响应过大"), "{err}");
        server.join().unwrap();
    }

    // 2. QQ access token rejects oversized chunked response without marking credentials rejected.
    {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let token_url = format!("http://{}/token", listener.local_addr().unwrap());
        let response = chunked(&[&vec![b' '; 8 * 1024], &vec![b' '; 8 * 1024], b"x"]);
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut buf = [0u8; 1024];
            let _ = stream.read(&mut buf);
            let _ = stream.write_all(&response);
        });
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let err = run_async(qq::qq_access_token(&client, &token_url, "1", "s", true)).unwrap_err();
        assert!(!err.rejected);
        assert!(err.message.contains("响应过大"));
        server.join().unwrap();
    }

    // 3. QQ send receipt exceeding 64 KiB stays Unknown (QqResponseUnconfirmed) with no retry.
    {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let oversized = chunked(&[&vec![b' '; 32 * 1024], &vec![b' '; 32 * 1024], b"x"]);
        let server = std::thread::spawn(move || {
            let mut token = accept_with_timeout(listener.try_clone().unwrap()).unwrap();
            let _ = read_full_http_request(&mut token);
            let body = r#"{"access_token":"tok","expires_in":3600}"#;
            write!(
                token,
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            )
            .unwrap();
            drop(token);

            let mut msg = accept_with_timeout(listener.try_clone().unwrap()).unwrap();
            let _ = read_full_http_request(&mut msg);
            let _ = msg.write_all(&oversized);
        });
        let progress = DeliveryProgress::shared(None);
        let cfg = qq::Qq {
            app_id: "1".into(),
            app_secret: "s".into(),
            user_openid: "u".into(),
            markdown: None,
        };
        let service = qq::QqService {
            token_url: &format!("{base}/token"),
            api_url: &base,
        };
        let outcome = run_async(qq::send_qq_bot(
            &cfg,
            "t",
            "c",
            Deadline::now() + Duration::from_secs(10),
            &progress,
            true,
            service,
        ));
        progress.lock().unwrap().finish(outcome);
        let receipt = progress.lock().unwrap().snapshot("qq", "qqBot", false);
        assert_eq!(receipt.status, DeliveryStatus::Unknown);
        assert_eq!(
            receipt.safe_error_code,
            Some(DeliveryCode::QqResponseUnconfirmed)
        );
        server.join().unwrap();
    }
}

#[test]
fn clawbot_offline_cases_never_claim_delivery() {
    let cases: Vec<serde_json::Value> = serde_json::from_str(include_str!(
        "../../../../../tests/fixtures/clawbot/delivery.json"
    )).unwrap();
    for case in cases {
        let mut config = delivery_config("clawbotOffline");
        config.id = case["id"].as_str().unwrap().to_owned();
        let result = run_async(test_external_notification_v2(config, None));
        let json = serde_json::to_value(result).unwrap();
        assert_eq!(json["status"], case["expected"]);
        assert_eq!(json["success"], false);
        assert_eq!(json["acceptedSegments"], 0);
    }
    let invalid = offline_clawbot_test(&delivery_config("clawbotOffline"));
    assert_eq!(invalid.status, DeliveryStatus::Failed);
}

#[test]
fn delivery_snapshot_keeps_legacy_shape_and_prioritizes_in_flight() {
    let config = delivery_config("qqBot");
    let mut progress = DeliveryProgress::default();
    progress.prepare(1, 2, DeliveryPhase::Response);
    progress.accept();
    progress.prepare(2, 2, DeliveryPhase::Token);
    assert_eq!(
        progress.snapshot(&config.id, &config.kind, true).status,
        DeliveryStatus::Partial
    );

    progress
        .begin_send(Deadline::now() + Duration::from_secs(1), || true)
        .unwrap();
    let result = progress.snapshot(&config.id, &config.kind, true);
    assert_eq!(result.status, DeliveryStatus::Unknown);
    assert_eq!(result.accepted_segments, 1);
    assert_eq!(result.current_segment.state, SegmentState::Unknown);
    assert_eq!(
        serde_json::to_value(&result.legacy).unwrap(),
        serde_json::json!({
            "id": "channel", "type": "qqBot", "success": false,
            "error": "投递结果未知，请先确认是否收到，以免重复发送。"
        })
    );
    let wire = serde_json::to_value(&result).unwrap();
    assert_eq!(wire["acceptedSegments"], 1);
    assert_eq!(wire["totalSegments"], 2);
    assert_eq!(
        wire["currentSegment"],
        serde_json::json!({ "index": 2, "state": "unknown" })
    );
    assert_eq!(wire["safeErrorCode"], "deadline");
    check_diagnostic(&result);

    progress.accept();
    assert_eq!(
        progress.snapshot(&config.id, &config.kind, true).status,
        DeliveryStatus::Accepted
    );
}

#[test]
fn expired_deadline_never_polls_a_request() {
    run_async(async {
        let result =
            before_deadline(Deadline::now(), async { panic!("expired request started") }).await;
        assert!(matches!(result, Err((DeliveryCode::Deadline, _))));
        let result = deliver_batch(
            [(delivery_config("qqBot"), None)],
            "test".into(),
            "test".into(),
            false,
            Deadline::now(),
        )
        .await;
        assert_eq!(result[0].status, DeliveryStatus::NotAttempted);
    });
}

#[test]
fn unguarded_webhooks_reject_private_destinations_before_submission() {
    run_async(async {
        for host in ["127.0.0.1", "2130706433", "[::1]", "[::ffff:127.0.0.1]", "localhost"] {
            let config = NotificationConfig {
                url: Some(format!("http://{host}/secret")),
                body: Some("{}".into()),
                ..delivery_config("customWebhook")
            };
            let result = test_external_notification_v2(config.clone(), None).await;
            assert_eq!(result.status, DeliveryStatus::Failed, "{host}");
            assert_eq!(result.current_segment.state, SegmentState::NotStarted);
            assert!(matches!(result.safe_error_code, Some(DeliveryCode::PrivateWebhookDenied)));
            assert!(!result.legacy.error.unwrap().contains("secret"));
            let batch = send_external_notifications_v2(vec![config], "t".into(), "c".into()).await;
            assert!(matches!(batch[0].safe_error_code, Some(DeliveryCode::PrivateWebhookDenied)));
        }
    });
}

#[test]
fn validates_channel_config_before_sending() {
    run_async(async {
        let mut webhook = delivery_config("customWebhook");
        webhook.url = Some("http://".into());
        let results = send_external_notifications_v2(
            vec![delivery_config("qqBot"), webhook, delivery_config("legacyWebhook")],
            "test".into(),
            "test".into(),
        )
        .await;
        for result in &results {
            assert_eq!(result.status, DeliveryStatus::Failed);
            assert!(matches!(result.phase, DeliveryPhase::Validation));
        }
        assert!(matches!(
            results[0].safe_error_code,
            Some(DeliveryCode::InvalidConfig)
        ));
        assert!(matches!(
            results[1].safe_error_code,
            Some(DeliveryCode::InvalidUrl)
        ));
        assert!(matches!(results[2].safe_error_code, Some(DeliveryCode::InvalidConfig)));
    });
}

fn with_notification_host<T>(check: impl FnOnce(&obsyc_config::AppConfigState) -> T) -> T {
    let mut nonce = [0u8; 16];
    getrandom::getrandom(&mut nonce).unwrap();
    let root = std::env::temp_dir().join(format!("notify-revoke-{}", u128::from_le_bytes(nonce)));
    std::fs::create_dir(&root).unwrap();
    let host = obsyc_config::AppConfigState::open(&root, &root);
    let result = check(&host);
    drop(host);
    std::fs::remove_dir_all(root).unwrap();
    result
}

fn revocable_delivery(host: &obsyc_config::AppConfigState) -> (Progress, Arc<AtomicBool>) {
    let active = Arc::new(AtomicBool::new(true));
    let permission = Arc::clone(&active);
    let progress = DeliveryProgress::shared(Some(
        host.notification_guard(move |_| permission.load(Ordering::SeqCst)),
    ));
    (progress, active)
}

mod qq_session;

fn authorize_fixtures(host: &obsyc_config::AppConfigState, configs: &[NotificationConfig]) {
    let channels: Vec<_> = configs.iter().map(|c| serde_json::json!({
        "id": c.id, "type": "customWebhook", "url": c.url, "headers": c.headers.as_deref().unwrap_or_default(), "body": c.body,
    })).collect();
    host.commit(0, serde_json::json!({"version":"1.0","instances":[],
        "settings":{"externalNotification":{"configs":channels}}
    })).unwrap();
    for c in configs {
        let spec = obsyc_config::WebhookSpec::new(
            c.id.clone(), c.url.clone().unwrap(), c.headers.clone().unwrap_or_default(), c.body.clone().unwrap(),
        );
        host.private_webhook_access(&spec, Some(true)).unwrap();
    }
}

#[test]
fn batch_deadline_keeps_completed_webhook_and_drops_in_flight_request() {
    use std::io::{Read, Write};
    let slow = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let fast = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let configs = [&slow, &fast].map(|socket| NotificationConfig {
        id: socket.local_addr().unwrap().to_string(),
        url: Some(format!("http://{}/notify", socket.local_addr().unwrap())),
        body: Some(r#"{"content":"{content}"}"#.into()),
        ..delivery_config("customWebhook")
    });
    let slow_server = std::thread::spawn(move || {
        let mut socket = accept_with_timeout(slow).expect("slow webhook request");
        assert!(read_full_http_request(&mut socket).starts_with(b"POST /notify "));
        socket.set_nonblocking(false).unwrap();
        socket
            .set_read_timeout(Some(Duration::from_secs(3)))
            .unwrap();
        assert_eq!(
            socket.read(&mut [0]).unwrap(),
            0,
            "batch must drop the pending request"
        );
    });
    let fast_server = std::thread::spawn(move || {
        let mut socket = accept_with_timeout(fast).expect("fast webhook request");
        read_full_http_request(&mut socket);
        socket
            .write_all(b"HTTP/1.1 204 No Content\r\nConnection: close\r\n\r\n")
            .unwrap();
    });
    let results = with_notification_host(|host| {
        authorize_fixtures(host, &configs);
        run_async(deliver_batch(
            configs.map(|config| (config, Some(host.notification_guard(|_| true)))),
            "test".into(),
            "a b".into(),
            false,
            Deadline::now() + Duration::from_secs(1),
        ))
    });
    slow_server.join().unwrap();
    fast_server.join().unwrap();
    assert_eq!(results[0].status, DeliveryStatus::Unknown);
    assert_eq!(results[1].status, DeliveryStatus::Accepted);
}

#[test]
fn escape_preserves_chinese_and_quotes() {
    assert_eq!(escape_json_string("标题\"测试\""), "标题\\\"测试\\\"");
}

#[test]
fn escape_backslash_not_doubled_wrongly() {
    assert_eq!(escape_json_string("a\\b"), "a\\\\b");
}

#[test]
fn escape_keeps_cr_and_lf_semantics() {
    // CRLF 应转义为 \r\n 字面量，而不是丢弃 \r
    assert_eq!(escape_json_string("a\r\nb"), "a\\r\\nb");
    assert_eq!(escape_json_string("a\nb"), "a\\nb");
}

#[test]
fn escape_tab_and_control_chars() {
    assert_eq!(escape_json_string("a\tb"), "a\\tb");
    assert_eq!(escape_json_string("a\u{1}b"), "a\\u0001b");
}

#[test]
fn render_body_valid_json_with_special_chars() {
    let body = render_custom_body(
        "{\"title\":\"{title}\",\"content\":\"{content}\"}",
        "含\"引号\"",
        "第一行\r\n第二行\t制表",
        "2026-12-07 15:00:00",
    )
    .expect("应生成合法 JSON");
    let value: serde_json::Value = serde_json::from_str(&body).expect("应可解析");
    assert_eq!(value["title"], "含\"引号\"");
    assert_eq!(value["content"], "第一行\r\n第二行\t制表");
}

#[test]
fn render_body_rejects_placeholder_outside_string() {
    let result = render_custom_body("{\"count\":{title}}", "3", "x", "t");
    assert!(result.is_err());
}

#[test]
fn render_body_rejects_invalid_template() {
    let result = render_custom_body("not json {title}", "x", "y", "t");
    assert!(result.is_err());
}

#[test]
fn headers_parse_ok_and_skip_blank_lines() {
    let parsed =
        parse_custom_headers("Authorization: Bearer xxx\n\nX-Env: prod").expect("应解析成功");
    assert_eq!(parsed.len(), 2);
}

#[test]
fn headers_reject_line_without_colon() {
    assert!(parse_custom_headers("Authorization Bearer xxx").is_err());
}

#[test]
fn headers_reject_duplicate_names_case_insensitive() {
    assert!(parse_custom_headers("X-Token: a\nx-token: b").is_err());
}

#[test]
fn qq_secret_decrypt_roundtrip() {
    use aes_gcm::aead::{Aead, KeyInit};
    use aes_gcm::{Aes256Gcm, Key, Nonce};
    use base64::{engine::general_purpose::STANDARD, Engine};

    let key = [3u8; 32];
    let nonce = Nonce::from_slice(&[7u8; 12]);
    let cipher = Aes256Gcm::new(Key::<Aes256Gcm>::from_slice(&key));
    let combined = cipher
        .encrypt(nonce, b"test-client-secret".as_ref())
        .expect("加密应成功");
    let mut raw = nonce.to_vec();
    raw.extend_from_slice(&combined);
    let encoded = STANDARD.encode(raw);
    assert_eq!(
        decrypt_qq_client_secret(&encoded, &key).expect("解密应成功"),
        "test-client-secret"
    );
    // 密钥错误时必须失败而不是返回乱码
    assert!(decrypt_qq_client_secret(&encoded, &[9u8; 32]).is_err());
}

#[test]
fn chunk_text_short_text_unchanged() {
    assert_eq!(
        chunk_text("一小段文字", 3800),
        vec!["一小段文字".to_string()]
    );
}

#[test]
fn chunk_text_long_text_lossless() {
    let text = "第一行日志\n".repeat(500) + &"尾".repeat(100);
    let chunks = chunk_text(&text, 100);
    assert!(chunks.len() > 1);
    assert!(chunks.iter().all(|c| c.chars().count() <= 100));
    assert_eq!(chunks.concat(), text);
}

#[test]
fn render_body_does_not_re_substitute_inserted_values() {
    // 标题里恰好含有 {time} 字样时不得被二次替换
    let body = render_custom_body(
        "{\"t\":\"{title}\",\"c\":\"{content}\"}",
        "标题 {time} 字面量",
        "正文",
        "2026-12-07 12:00:00",
    )
    .expect("渲染应成功");
    let parsed: serde_json::Value = serde_json::from_str(&body).expect("应为合法 JSON");
    assert_eq!(parsed["t"], "标题 {time} 字面量");
    assert_eq!(parsed["c"], "正文");
}

#[test]
fn render_body_rejects_placeholder_in_key() {
    assert!(render_custom_body("{\"{title}\":\"x\"}", "t", "c", "now").is_err());
}

fn run_async<F: std::future::Future>(future: F) -> F::Output {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("测试运行时创建失败")
        .block_on(future)
}

/// 限时接受一个连接，避免客户端提前失败时测试线程永久阻塞在 accept 上。
fn accept_with_timeout(listener: std::net::TcpListener) -> Option<std::net::TcpStream> {
    listener.set_nonblocking(true).ok()?;
    let timeout = Duration::from_secs(5);
    let stream = run_async(async {
        let listener = tokio::net::TcpListener::from_std(listener).ok()?;
        let (socket, _) = tokio::time::timeout(timeout, listener.accept()).await.ok()?.ok()?;
        socket.into_std().ok()
    })?;
    stream.set_nonblocking(false).ok()?;
    stream.set_read_timeout(Some(timeout)).ok()?;
    stream.set_write_timeout(Some(timeout)).ok()?;
    Some(stream)
}

/// 读取完整 HTTP 请求（含按 Content-Length 声明的正文），用于确认服务端已收到请求。
fn read_full_http_request(stream: &mut std::net::TcpStream) -> Vec<u8> {
    use std::io::Read;

    let mut data = Vec::new();
    let mut buffer = [0u8; 1024];
    loop {
        let read = match stream.read(&mut buffer) {
            Ok(read) => read,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(error) => panic!("读取请求失败: {error}"),
        };
        if read == 0 {
            break;
        }
        data.extend_from_slice(&buffer[..read]);
        if let Some(header_end) = data.windows(4).position(|window| window == b"\r\n\r\n") {
            let headers = String::from_utf8_lossy(&data[..header_end]).to_ascii_lowercase();
            let content_length = headers
                .lines()
                .find_map(|line| line.strip_prefix("content-length:"))
                .and_then(|value| value.trim().parse::<usize>().ok())
                .unwrap_or(0);
            if data.len() >= header_end + 4 + content_length {
                break;
            }
        }
    }
    data
}

#[test]
fn custom_post_keeps_headers_and_expands_json_strings_once() {
    use std::io::Write;

    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let server = std::thread::spawn(move || {
        let mut stream = accept_with_timeout(listener).expect("missing POST request");
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let request = String::from_utf8(read_full_http_request(&mut stream)).unwrap();
        stream
            .write_all(b"HTTP/1.1 204 No Content\r\nConnection: close\r\n\r\n")
            .unwrap();
        request
    });
    let config: NotificationConfig = serde_json::from_value(serde_json::json!({
        "id": "mock",
        "type": "customWebhook",
        "url": format!("http://{address}/notify"),
        "headers": "X-Existing: old-value\nContent-Type: application/json",
        "body": r#"{"__MXU_PH_TITLE__":"{title}","content":"{content}","time":"{time}"}"#,
    }))
    .unwrap();
    let title = "\"header\" 🦀";
    let content = "line one\nline two\\{time} {title} {content}";
    with_notification_host(|host| {
        authorize_fixtures(host, std::slice::from_ref(&config));
        let results = run_async(send_automatic_notifications(
            vec![(config, host.notification_guard(|_| true))],
            title.into(),
            content.into(),
        ));
        assert_eq!(results.len(), 1);
        let receipt = serde_json::to_value(&results[0]).unwrap();
        assert_eq!(receipt["id"], "mock");
        assert_eq!(receipt["type"], "customWebhook");
        assert_eq!(receipt["status"], "accepted");
        assert_eq!(receipt["acceptedSegments"], 1);
        assert_eq!(receipt["currentSegment"]["state"], "accepted");
    });

    let request = server.join().unwrap();
    let (headers, body) = request.split_once("\r\n\r\n").unwrap();
    assert!(headers.starts_with("POST /notify HTTP/1.1\r\n"));
    assert_eq!(headers.to_ascii_lowercase().matches("\r\ncontent-type:").count(), 1);
    assert!(headers
        .to_ascii_lowercase()
        .contains("\r\nx-existing: old-value"));
    let body: serde_json::Value = serde_json::from_str(body).unwrap();
    assert_eq!(body["__MXU_PH_TITLE__"], title);
    assert_eq!(body["content"], content);
    assert!(body["time"]
        .as_str()
        .is_some_and(|time| !time.is_empty() && time != "{time}"));
}

fn test_diagnostic(
    operation: NotificationOperation,
    stage: RequestStage,
    is_timeout: bool,
    is_connect: bool,
    is_request: bool,
) -> NetworkDiagnostic {
    NetworkDiagnostic {
        operation,
        stage,
        is_timeout,
        is_connect,
        is_request,
        io_kind: None,
        os_error: None,
        http_status: None,
    }
}

#[test]
fn network_error_messages_are_actionable_and_do_not_claim_tls() {
    let timeout = test_diagnostic(
        NotificationOperation::QqBindPoll,
        RequestStage::RequestSend,
        true,
        false,
        false,
    );
    assert_eq!(timeout.user_message(), "请求超时，请检查网络后重试。");

    let connect = test_diagnostic(
        NotificationOperation::QqBindStart,
        RequestStage::RequestSend,
        false,
        true,
        false,
    );
    assert_eq!(
        connect.user_message(),
        "无法建立网络连接，请检查网络或代理设置。"
    );

    // 连接失败可能是 DNS、TCP、TLS、代理等任一原因，提示不得推断为证书问题。
    for diagnostic in [&timeout, &connect] {
        let message = diagnostic.user_message();
        assert!(!message.contains("证书"));
        assert!(!message.contains("TLS"));
        assert!(!message.contains("SSL"));
    }

    let read = test_diagnostic(
        NotificationOperation::QqSend,
        RequestStage::ResponseRead,
        false,
        false,
        true,
    );
    assert_eq!(
        read.user_message(),
        "读取服务响应失败，具体诊断信息已记录到日志。"
    );

    let unknown = test_diagnostic(
        NotificationOperation::CustomWebhook,
        RequestStage::RequestSend,
        false,
        false,
        false,
    );
    assert_eq!(
        unknown.user_message(),
        "请求发送失败，具体诊断信息已记录到日志。"
    );

    let build = test_diagnostic(
        NotificationOperation::CustomWebhook,
        RequestStage::ClientBuild,
        false,
        false,
        false,
    );
    assert_eq!(
        build.user_message(),
        "无法初始化网络请求，具体诊断信息已记录到日志。"
    );
}

#[test]
fn diagnostic_log_line_is_whitelisted_and_has_status() {
    let diagnostic = NetworkDiagnostic {
        operation: NotificationOperation::QqSend,
        stage: RequestStage::ResponseRead,
        is_timeout: false,
        is_connect: false,
        is_request: true,
        io_kind: Some("UnexpectedEof".to_string()),
        os_error: Some(10054),
        http_status: Some(503),
    };
    assert_eq!(
        diagnostic.log_line(7),
        "notification_network_error operation=qq_send stage=response_read is_timeout=false is_connect=false is_request=true io_kind=UnexpectedEof os_error=10054 http_status=503 suppressed=7"
    );
}

#[test]
fn unknown_request_error_uses_generic_prompt() {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(2))
        .no_proxy()
        .build()
        .expect("构建客户端失败");
    // 相对 URL 无法构造请求，但既不是超时也不是连接失败，必须保留为未知原因。
    let error = run_async(async { client.get("not-a-valid-url").send().await })
        .expect_err("非法 URL 应失败");
    let diagnostic = NetworkDiagnostic::from_reqwest(
        NotificationOperation::CustomWebhook,
        RequestStage::RequestSend,
        &error,
        None,
    );
    assert!(!diagnostic.is_timeout);
    assert!(!diagnostic.is_connect);
    assert_eq!(
        diagnostic.user_message(),
        "请求发送失败，具体诊断信息已记录到日志。"
    );
    let line = diagnostic.log_line(0);
    assert!(line.contains("stage=request_send"));
    assert!(line.contains("is_timeout=false"));
    assert!(line.contains("is_connect=false"));
    assert!(!line.contains("not-a-valid-url"));
}

#[test]
fn local_connect_failure_uses_connect_prompt_without_leaking_url() {
    // Keep the port bound but never listen. A concurrent webhook fixture must
    // not claim it between address selection and the connection attempt.
    // Windows 上拒绝连接可能耗时约 2 秒，所以请求超时留足余量；connect_timeout 单独限制建连。
    let socket = tokio::net::TcpSocket::new_v4().unwrap();
    socket.bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let addr = socket.local_addr().unwrap();

    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(10))
        .connect_timeout(Duration::from_secs(5))
        .no_proxy()
        .build()
        .expect("构建客户端失败");
    let error = run_async(async {
        client
            .get(format!(
                "http://{addr}/super-secret-token?openid=secret-openid"
            ))
            .send()
            .await
    })
    .expect_err("本地关闭端口应连接失败");

    let diagnostic = NetworkDiagnostic::from_reqwest(
        NotificationOperation::QqBindStart,
        RequestStage::RequestSend,
        &error,
        None,
    );
    assert!(
        diagnostic.is_connect,
        "本地连接失败应标记 is_connect: {}",
        diagnostic.log_line(0)
    );
    assert!(!diagnostic.is_timeout, "不应把连接失败标记为超时");
    assert_eq!(
        diagnostic.user_message(),
        "无法建立网络连接，请检查网络或代理设置。"
    );
    let line = diagnostic.log_line(0);
    assert!(line.contains("stage=request_send"));
    assert!(!line.contains("super-secret-token"));
    assert!(!line.contains("secret-openid"));
    assert!(!line.contains(&format!("{addr}")));
    assert!(!line.contains("证书"));
    assert!(!line.contains("TLS"));
}

#[test]
fn local_timeout_is_classified_as_timeout() {
    use std::io::Read;

    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("绑定本地端口失败");
    let addr = listener.local_addr().expect("读取本地端口失败");
    let server = std::thread::spawn(move || {
        let mut stream = accept_with_timeout(listener).expect("timeout request");
        assert!(read_full_http_request(&mut stream).starts_with(b"GET "));
        assert_eq!(stream.read(&mut [0]).unwrap(), 0, "client must close on timeout");
    });

    let client = reqwest::Client::builder()
        .timeout(Duration::from_millis(100))
        .no_proxy()
        .build()
        .expect("构建客户端失败");
    let error = run_async(async {
        client
            .get(format!("http://{addr}/super-secret-token"))
            .send()
            .await
    })
    .expect_err("服务端不响应应超时");
    server.join().expect("服务线程失败");

    let diagnostic = NetworkDiagnostic::from_reqwest(
        NotificationOperation::QqToken,
        RequestStage::RequestSend,
        &error,
        None,
    );
    assert!(diagnostic.is_timeout, "应标记 is_timeout");
    assert_eq!(diagnostic.user_message(), "请求超时，请检查网络后重试。");
    let line = diagnostic.log_line(0);
    assert!(line.contains("operation=qq_token"));
    assert!(!line.contains("super-secret-token"));
}

#[test]
fn qq_send_timeout_after_full_request_is_uncertain() {
    use std::io::Read;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("绑定本地端口失败");
    let addr = listener.local_addr().expect("读取本地端口失败");
    let accepted = Arc::new(AtomicUsize::new(0));
    let accepted_server = accepted.clone();
    let server = std::thread::spawn(move || {
        if let Some(mut stream) = accept_with_timeout(listener) {
            accepted_server.fetch_add(1, Ordering::SeqCst);
            let request = read_full_http_request(&mut stream);
            assert!(
                String::from_utf8_lossy(&request).contains("super-secret-body"),
                "服务端应在超时前收到完整请求"
            );
            assert_eq!(stream.read(&mut [0]).unwrap(), 0, "client must abandon the request");
        }
    });

    let client = reqwest::Client::builder()
        .timeout(Duration::from_millis(300))
        .no_proxy()
        .build()
        .expect("构建客户端失败");
    let error = run_async(async {
        client
            .post(format!("http://{addr}/v2/users/secret-openid/messages"))
            .header("Authorization", "QQBot super-secret-token")
            .json(&serde_json::json!({ "content": "super-secret-body" }))
            .send()
            .await
    })
    .expect_err("服务端延迟响应应超时");
    server.join().expect("服务线程失败");
    assert_eq!(accepted.load(Ordering::SeqCst), 1, "超时后不得自动重发");

    assert!(error.is_timeout());
}

#[test]
fn truncated_response_is_classified_as_response_read() {
    use std::io::{Read, Write};

    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("绑定本地端口失败");
    let addr = listener.local_addr().expect("读取本地端口失败");
    let server = std::thread::spawn(move || {
        if let Some(mut stream) = accept_with_timeout(listener) {
            let mut request = [0u8; 1024];
            let _ = stream.read(&mut request);
            let _ = stream.write_all(
                b"HTTP/1.1 200 OK\r\nContent-Length: 20\r\nConnection: close\r\n\r\nshort",
            );
            let _ = stream.flush();
        }
    });

    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(2))
        .no_proxy()
        .build()
        .expect("构建客户端失败");
    let status = run_async(async {
        let response = client
            .post(format!("http://{addr}/super-secret-path"))
            .header("Authorization", "Bearer super-secret-header")
            .body("super-secret-body")
            .send()
            .await
            .expect("响应头应成功");
        let status = response.status().as_u16();
        let error = response.text().await.expect_err("截断的响应体应读取失败");
        (status, error)
    });
    server.join().expect("服务线程失败");

    let diagnostic = NetworkDiagnostic::from_reqwest(
        NotificationOperation::CustomWebhook,
        RequestStage::ResponseRead,
        &status.1,
        Some(status.0),
    );
    assert!(!diagnostic.is_timeout);
    assert!(!diagnostic.is_connect);
    assert_eq!(
        diagnostic.user_message(),
        "读取服务响应失败，具体诊断信息已记录到日志。"
    );
    let line = diagnostic.log_line(0);
    assert!(line.contains("stage=response_read"));
    assert!(line.contains("http_status=200"));
    for secret in [
        "super-secret-path",
        "super-secret-header",
        "super-secret-body",
    ] {
        assert!(!line.contains(secret), "日志不应包含 {secret}");
        assert!(!diagnostic.user_message().contains(secret));
    }
}

#[test]
fn poll_log_throttle_limits_repeats_and_respects_reset() {
    let start = Instant::now();
    let mut throttle = PollErrorLogThrottle::default();
    assert_eq!(throttle.allow(start), Some(0));
    assert_eq!(throttle.allow(start + Duration::from_secs(1)), None);
    assert_eq!(throttle.allow(start + Duration::from_secs(2)), None);
    // 到达间隔后放行一条摘要，并带上此前被抑制的 2 条。
    assert_eq!(throttle.allow(start + Duration::from_secs(30)), Some(2));
    assert_eq!(throttle.allow(start + Duration::from_secs(31)), None);

    throttle.reset();
    assert_eq!(throttle.allow(start + Duration::from_secs(31)), Some(0));
}

#[test]
fn poll_log_throttle_is_isolated_per_session() {
    let start = Instant::now();
    let session_a = Mutex::new(PollErrorLogThrottle::default());
    let session_b = Mutex::new(PollErrorLogThrottle::default());

    // 两个会话各自的首条失败都必须可见，不能互相压制。
    assert_eq!(session_a.lock().unwrap().allow(start), Some(0));
    assert_eq!(session_b.lock().unwrap().allow(start), Some(0));
    assert_eq!(
        session_a
            .lock()
            .unwrap()
            .allow(start + Duration::from_secs(1)),
        None
    );
    assert_eq!(
        session_b
            .lock()
            .unwrap()
            .allow(start + Duration::from_secs(1)),
        None
    );

    // A 恢复只重置 A；B 的持续失败仍保持静默，不会被 A 的成功意外放行。
    reset_poll_error_log_throttle(&session_a);
    assert_eq!(
        session_a
            .lock()
            .unwrap()
            .allow(start + Duration::from_secs(2)),
        Some(0)
    );
    assert_eq!(
        session_b
            .lock()
            .unwrap()
            .allow(start + Duration::from_secs(2)),
        None
    );

    // B 到达间隔后仍输出自己的摘要，包含此前被抑制的条数。
    assert_eq!(
        session_b
            .lock()
            .unwrap()
            .allow(start + Duration::from_secs(30)),
        Some(2)
    );
}

#[test]
#[ignore = "manual: point OBSYC_TLS_TEST_ENDPOINT at a local HTTPS server with an untrusted certificate"]
fn tls_failure_is_not_misreported_as_certificate_error() {
    let endpoint = std::env::var("OBSYC_TLS_TEST_ENDPOINT")
        .expect("请设置 OBSYC_TLS_TEST_ENDPOINT 指向使用不受信任证书的本地 HTTPS 服务");
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(5))
        .no_proxy()
        .build()
        .expect("构建客户端失败");
    let error = run_async(async { client.get(&endpoint).send().await })
        .expect_err("不受信任证书应导致 TLS 失败");

    let diagnostic = NetworkDiagnostic::from_reqwest(
        NotificationOperation::QqBindStart,
        RequestStage::RequestSend,
        &error,
        None,
    );
    let line = diagnostic.log_line(0);
    assert!(line.contains("stage=request_send"));
    // 平台无法可靠区分证书、握手、代理等具体 TLS 原因时，只能保留为未知 / 连接失败，
    // 提示与日志都不得声称是证书问题。
    assert!(!diagnostic.user_message().contains("证书"));
    assert!(!diagnostic.user_message().contains("TLS"));
    assert!(!line.contains("证书"));
    assert!(!line.contains("TLS"));
    assert!(!line.contains("https://"));
    eprintln!("TLS diagnostic (sanitized): {line}");
}

#[test]
fn weixin_length_uses_unicode_scalars_including_title_and_separator() {
    assert!(!weixin::too_long("🐟".repeat(1800).chars()));
    let mut config = delivery_config("clawbotLive");
    config.id = "private-binding".into();
    let receipts = run_async(send_external_notifications_v2(
        vec![config], "题".into(), "🐟".repeat(1799),
    ));
    let wire = serde_json::to_value(&receipts[0]).unwrap();
    assert_eq!(wire["status"], "failed");
    assert_eq!(wire["phase"], "validation");
    assert_eq!(wire["currentSegment"]["state"], "not_started");
    assert_eq!(wire["safeErrorCode"], "weixin_too_long");
    check_diagnostic(&receipts[0]);
    assert_eq!(wire["success"], false);
}

fn check_diagnostic(result: &ChannelDeliveryResult) {
    let line = result.evidence().2.diagnostic();
    let safe: serde_json::Value = serde_json::from_str(&line).unwrap();
    let wire = serde_json::to_value(result).unwrap();
    assert_eq!(wire["success"], wire["status"] == "accepted");
    assert_eq!(safe.as_object().unwrap().len(), 6);
    for key in ["status", "phase", "acceptedSegments", "totalSegments", "currentSegment", "safeErrorCode"] {
        assert_eq!(safe[key], wire[key]);
    }
    for forbidden in ["private-binding", "fixture", "private-body", "unique.invalid", "Authorization", "Bearer"] {
        assert!(!line.contains(forbidden));
    }
}

#[test]
fn explicit_second_rejection_preserves_first_acceptance_in_diagnostics() {
    let mut progress = DeliveryProgress::default();
    progress.prepare(1, 2, DeliveryPhase::Response);
    progress.accept();
    progress.prepare(2, 2, DeliveryPhase::Response);
    progress.finish(Err((
        DeliveryCode::QqRejected,
        "private-body https://unique.invalid Authorization: Bearer token".into(),
    )));
    let result = progress.snapshot("fixture", "qqBot", false);
    let wire = serde_json::to_value(&result).unwrap();
    assert_eq!(wire["status"], "partial");
    assert_eq!(wire["acceptedSegments"], 1);
    assert_eq!(wire["currentSegment"]["state"], "rejected");
    check_diagnostic(&result);
}

mod bark_delivery;
mod max_delivery;
mod telegram_delivery;

use super::*;
use crate::qq::{send_qq_bot, QqService};

// Multi-segment mock sessions share the single process-wide QQ token cache.
static MOCK_QQ_SESSION: Mutex<()> = Mutex::new(());

#[test]
fn qq_mock_covers_receipt_and_stops_on_ambiguous_response() {
    let _session = MOCK_QQ_SESSION.lock().unwrap();
    use std::io::Write;
    let cases: &[(&str, u16, &[u8], DeliveryStatus)] = &[
        (
            "receipt",
            200,
            br#"{"id":"mock-id","timestamp":"1710000000"}"#,
            DeliveryStatus::Accepted,
        ),
        ("empty", 200, b"", DeliveryStatus::Unknown),
        ("invalid", 200, b"invalid JSON", DeliveryStatus::Unknown),
        (
            "missing",
            200,
            br#"{"timestamp":1710000000}"#,
            DeliveryStatus::Unknown,
        ),
        ("auth", 401, br#"{"code":11200}"#, DeliveryStatus::Failed),
        ("auth_empty", 401, b"", DeliveryStatus::Failed),
        ("forbidden", 403, b"", DeliveryStatus::Failed),
        (
            "auth_with_invalid_id",
            200,
            br#"{"id":123,"code":"11201"}"#,
            DeliveryStatus::Failed,
        ),
        (
            "friend",
            400,
            br#"{"code":40054004}"#,
            DeliveryStatus::Failed,
        ),
        (
            "friend_after_receipt",
            400,
            br#"{"code":40054004}"#,
            DeliveryStatus::Partial,
        ),
        (
            "conflicting_code",
            200,
            br#"{"id":"mock-id","timestamp":"1710000000","code":0,"retcode":11200}"#,
            DeliveryStatus::Unknown,
        ),
        (
            "malformed_code",
            200,
            br#"{"id":"mock-id","timestamp":"1710000000","code":{}}"#,
            DeliveryStatus::Unknown,
        ),
        (
            "duplicate_code",
            200,
            br#"{"id":"mock-id","timestamp":"1710000000","code":11200,"code":0}"#,
            DeliveryStatus::Unknown,
        ),
        (
            "invalid_utf8",
            200,
            b"{\"id\":\"\xff\",\"timestamp\":\"1710000000\"}",
            DeliveryStatus::Unknown,
        ),
        ("url", 400, br#"{"code":40054010}"#, DeliveryStatus::Failed),
        ("url_after_receipt", 400, br#"{"code":40054010}"#, DeliveryStatus::Partial),
        (
            "duplicate_id",
            401,
            br#"{"id":"a","id":"b","code":401}"#,
            DeliveryStatus::Unknown,
        ),
        (
            "mixed_auth",
            200,
            br#"{"code":401,"errno":12}"#,
            DeliveryStatus::Unknown,
        ),
        (
            "limited_auth",
            429,
            br#"{"code":11200}"#,
            DeliveryStatus::Unknown,
        ),
        (
            "server_auth",
            503,
            br#"{"code":401}"#,
            DeliveryStatus::Unknown,
        ),
        (
            "timeout_auth",
            408,
            br#"{"code":11201}"#,
            DeliveryStatus::Unknown,
        ),
        (
            "redirect_auth",
            302,
            br#"{"code":401}"#,
            DeliveryStatus::Unknown,
        ),
        ("token_failure", 403, b"", DeliveryStatus::Failed),
    ];
    for (markdown, &(case, status, body, expected)) in [false, true]
        .into_iter()
        .flat_map(|md| cases.iter().map(move |case| (md, case)))
    {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let server = std::thread::spawn(move || {
            let mut token =
                accept_with_timeout(listener.try_clone().unwrap()).expect("token request");
            assert!(read_full_http_request(&mut token).starts_with(b"POST /token "));
            let (token_status, token_body) = if case == "token_failure" {
                (403, "{}")
            } else {
                (200, r#"{"access_token":"mock-token","expires_in":3600}"#)
            };
            write!(token, "HTTP/1.1 {token_status} Mock\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{token_body}", token_body.len()).unwrap();
            drop(token);

            let requests = match expected {
                DeliveryStatus::Accepted | DeliveryStatus::Partial => 2,
                _ if case == "token_failure" => 0,
                _ => 1,
            };
            for index in 0..requests {
                let mut request = accept_with_timeout(listener.try_clone().unwrap())
                    .expect("message request");
                let message = read_full_http_request(&mut request);
                assert!(message.starts_with(b"POST /v2/users/mock-user/messages "));
                let raw = std::str::from_utf8(&message)
                    .unwrap()
                    .split_once("\r\n\r\n")
                    .unwrap()
                    .1;
                let payload: serde_json::Value = serde_json::from_str(raw).unwrap();
                assert_eq!(payload["msg_type"], if markdown { 2 } else { 0 });
                if markdown {
                    let text = payload["markdown"]["content"].as_str().unwrap();
                    assert!(text.encode_utf16().count() <= QQ_MARKDOWN_LIMIT);
                    assert!(text.ends_with(if index == 0 { "first" } else { "second" }));
                    assert!(payload.get("content").is_none());
                }
                let (status, body) = if matches!(case, "friend_after_receipt" | "url_after_receipt") && index == 0 {
                    (
                        200,
                        br#"{"id":"mock-id","timestamp":"1710000000"}"#.as_slice(),
                    )
                } else {
                    (status, body)
                };
                write!(
                    request,
                    "HTTP/1.1 {status} Mock\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                )
                .unwrap();
                request.write_all(body).unwrap();
            }
            listener.set_nonblocking(true).unwrap();
            (listener, case)
        });
        let service = QqService {
            token_url: &format!("{url}/token"),
            api_url: &url,
        };
        let config = NotificationConfig {
            format: markdown.then(|| "markdown".into()),
            qq_markdown: markdown.then(|| format!("{}first\nsecond", "x".repeat(1787))),
            app_id: Some(format!("mock-{case}-{markdown}")),
            app_secret: Some("mock-secret".into()),
            user_openid: Some("mock-user".into()),
            ..delivery_config("qqBot")
        };
        let long_message = "a".repeat(QQ_TEXT_CHUNK_LIMIT + 1);
        // A confirmed receipt advances the batch; ambiguity stops replay and the next segment.
        let content = long_message.as_str();
        let progress = Progress::default();
        run_async(async {
            let result = send_qq_bot(
                &qq::Qq::from(config.clone()),
                "test",
                content,
                Deadline::now() + Duration::from_secs(3),
                &progress,
                false,
                service,
            )
            .await;
            progress.lock().unwrap().finish(result);
        });
        let (listener, case) = server.join().unwrap();
        assert!(
            matches!(listener.accept(), Err(error) if error.kind() == std::io::ErrorKind::WouldBlock)
        );
        let result = progress.lock().unwrap().snapshot(&config.id, &config.kind, false);
        assert_eq!(result.status, expected, "{case}");
        if matches!(case, "friend" | "friend_after_receipt") {
            assert_eq!(result.current_segment.state, SegmentState::Rejected);
            assert!(result.legacy.error.as_deref().unwrap().contains("添加机器人为好友"));
            assert!(matches!(
                result.safe_error_code,
                Some(DeliveryCode::QqRejected)
            ));
        }
        if matches!(case, "url" | "url_after_receipt") {
            assert_eq!(result.current_segment.state, SegmentState::Rejected);
            assert!(result.legacy.error.as_deref().unwrap().contains("40054010"));
            assert!(matches!(
                result.safe_error_code,
                Some(DeliveryCode::QqRejected)
            ));
        }
        if matches!(case, "forbidden" | "auth_empty") {
            assert_eq!(result.current_segment.state, SegmentState::Rejected);
            assert!(matches!(
                result.safe_error_code,
                Some(DeliveryCode::QqRejected)
            ));
        }
        if matches!(
            case,
            "auth"
                | "auth_empty"
                | "auth_with_invalid_id"
                | "conflicting_code"
                | "forbidden"
                | "mixed_auth"
                | "limited_auth"
                | "server_auth"
                | "timeout_auth"
        ) {
            assert!(!qq::has_cached_token_for(
                service.token_url,
                config.app_id.as_deref().unwrap(),
                "mock-secret",
            ));
        }
    }
}

#[test]
fn qq_revocation_during_token_or_first_reply_stops_the_next_submission() {
    let _session = MOCK_QQ_SESSION.lock().unwrap();
    with_notification_host(check_qq_revocation);
}

fn check_qq_revocation(host: &obsyc_config::AppConfigState) {
    use std::io::Write;

    for (stage, expected, index, state) in [
        (
            "token",
            DeliveryStatus::NotAttempted,
            1,
            SegmentState::NotStarted,
        ),
        (
            "accepted",
            DeliveryStatus::Partial,
            2,
            SegmentState::NotStarted,
        ),
        ("lost", DeliveryStatus::Unknown, 1, SegmentState::Unknown),
    ] {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let (progress, active) = revocable_delivery(host);
        let server = std::thread::spawn(move || {
            let reply = |mut stream: std::net::TcpStream, body: &str| {
                write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                )
                .unwrap();
            };
            let mut token = accept_with_timeout(listener.try_clone().unwrap()).unwrap();
            assert!(read_full_http_request(&mut token).starts_with(b"POST /token "));
            if stage == "token" {
                active.store(false, Ordering::SeqCst);
            }
            reply(token, r#"{"access_token":"mock-token","expires_in":3600}"#);
            if stage != "token" {
                let mut first = accept_with_timeout(listener.try_clone().unwrap()).unwrap();
                assert!(read_full_http_request(&mut first)
                    .starts_with(b"POST /v2/users/mock/messages "));
                // The sender cannot observe a receipt until after this revocation.
                active.store(false, Ordering::SeqCst);
                if stage == "accepted" {
                    reply(first, r#"{"id":"mock-id","timestamp":"1710000000"}"#);
                }
            }
            listener.set_nonblocking(true).unwrap();
            listener
        });
        let config = NotificationConfig {
            app_id: Some(format!("mock-revoke-{stage}")),
            app_secret: Some("mock-secret".into()),
            user_openid: Some("mock".into()),
            ..delivery_config("qqBot")
        };
        run_async(async {
            let result = send_qq_bot(
                &qq::Qq::from(config.clone()),
                "test",
                &"a".repeat(QQ_TEXT_CHUNK_LIMIT + 1),
                Deadline::now() + Duration::from_secs(3),
                &progress,
                false,
                QqService {
                    token_url: &format!("{url}/token"),
                    api_url: &url,
                },
            )
            .await;
            progress.lock().unwrap().finish(result);
        });
        let listener = server.join().unwrap();
        assert!(matches!(listener.accept(), Err(e) if e.kind() == std::io::ErrorKind::WouldBlock));
        let result = progress.lock().unwrap().snapshot(&config.id, &config.kind, false);
        assert_eq!(result.status, expected, "{stage}");
        assert_eq!(result.accepted_segments, usize::from(stage == "accepted"));
        assert_eq!(result.current_segment.index, Some(index));
        assert_eq!(result.current_segment.state, state);
    }
}

#[test]
fn token_deadline_leaves_message_unattempted() {
    let _session = MOCK_QQ_SESSION.lock().unwrap();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let server = std::thread::spawn(move || {
        use std::io::Read;
        let mut socket =
            accept_with_timeout(listener.try_clone().unwrap()).expect("token request");
        assert!(read_full_http_request(&mut socket).starts_with(b"POST /token "));
        socket.set_nonblocking(false).unwrap();
        socket
            .set_read_timeout(Some(Duration::from_secs(3)))
            .unwrap();
        assert_eq!(
            socket.read(&mut [0]).unwrap(),
            0,
            "deadline closes token request"
        );
        listener.set_nonblocking(true).unwrap();
        assert!(
            matches!(listener.accept(), Err(err) if err.kind() == std::io::ErrorKind::WouldBlock)
        );
    });
    let config = NotificationConfig {
        app_id: Some("mock-token-timeout".into()),
        app_secret: Some("mock-secret".into()),
        user_openid: Some("mock-user".into()),
        ..delivery_config("qqBot")
    };
    let progress = Progress::default();
    run_async(async {
        let service = QqService {
            token_url: &format!("{url}/token"),
            api_url: &url,
        };
        let result = send_qq_bot(
            &qq::Qq::from(config.clone()),
            "test",
            "test",
            Deadline::now() + Duration::from_secs(1),
            &progress,
            false,
            service,
        )
        .await;
        progress.lock().unwrap().finish(result);
    });
    server.join().unwrap();
    let result = progress.lock().unwrap().snapshot(&config.id, &config.kind, false);
    assert_eq!(result.status, DeliveryStatus::NotAttempted);
    assert!(matches!(result.phase, DeliveryPhase::Token));
    assert!(matches!(
        result.safe_error_code,
        Some(DeliveryCode::Deadline)
    ));
}

#[test]
fn qq_rotation_and_manual_checks_are_isolated() {
    use std::io::Write;
    let _session = MOCK_QQ_SESSION.lock().unwrap();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/token", listener.local_addr().unwrap());
    let server = std::thread::spawn(move || {
        for (secret, status) in [
            ("old", 200), ("wrong", 403), ("old", 403), ("offline", 503), ("pair", 200), ("new", 200),
        ] {
            let mut stream = accept_with_timeout(listener.try_clone().unwrap()).unwrap();
            let request = String::from_utf8(read_full_http_request(&mut stream)).unwrap();
            assert!(request.contains(&format!(r#""clientSecret":"{secret}""#)));
            let body = r#"{"access_token":"same-token","expires_in":3600}"#;
            write!(stream, "HTTP/1.1 {status} Mock\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
        }
    });
    run_async(async {
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let get = |secret, manual| qq::qq_access_token(&client, &url, "one", secret, manual);
        let old = get("old", false).await.unwrap();
        for (secret, manual) in [("wrong", false), ("old", true)] {
            let error = get(secret, manual).await.unwrap_err();
            assert!(error.rejected);
            assert!(!error.message.contains(secret) && !error.message.contains("same-token"));
        }
        assert!(!get("offline", true).await.unwrap_err().rejected);
        let paired = get("pair", true).await.unwrap();
        assert!(!std::sync::Arc::ptr_eq(&old, &paired));
        assert!(std::sync::Arc::ptr_eq(&old, &get("old", false).await.unwrap()));
        let new = get("new", false).await.unwrap();
        qq_bot_invalidate_token(&old);
        assert!(std::sync::Arc::ptr_eq(&new, &get("new", false).await.unwrap()));
        qq_bot_invalidate_token(&new);
        assert!(!qq::has_cached_token_for(&url, "one", "old"));
        assert!(!qq::has_cached_token_for(&url, "one", "new"));
    });
    server.join().unwrap();
}

#[test]
fn command_reply_only_allows_recovery_with_clear_evidence() {
    use crate::qq_command_api::{send_reply_to, QqReplyRequest, QqSendFailure};
    use std::io::Write;

    #[derive(Debug, PartialEq)]
    enum Recovery {
        Accepted,
        Refresh,
        Fallback,
        Stop,
    }
    use Recovery::*;

    for (http, body, expected) in [
        (200, r#"{"id":"m","timestamp":1}"#, Accepted),
        (200, r#"{"code":40054004}"#, Fallback),
        (403, r#"{"code":"11200"}"#, Refresh),
        (401, "", Refresh),
        (400, r#"{"id":"m","code":40054004}"#, Stop),
        (200, r#"{"id":"m","code":401}"#, Stop),
        (400, r#"{"code":1,"errno":2}"#, Stop),
        (401, r#"{"id":"a","id":"b","code":401}"#, Stop),
        (429, r#"{"code":11201}"#, Stop),
        (503, r#"{"code":401}"#, Stop),
        (403, "private fixture", Stop),
        (400, "truncated", Stop),
    ] {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let server = std::thread::spawn(move || {
            let mut socket = accept_with_timeout(listener.try_clone().unwrap()).unwrap();
            let request = read_full_http_request(&mut socket);
            assert!(request.starts_with(b"POST /v2/users/mock%2Fuser/messages "));
            let len = body.len() + usize::from(body == "truncated");
            write!(
                socket,
                "HTTP/1.1 {http} Mock\r\nContent-Length: {len}\r\nConnection: close\r\n\r\n{body}"
            )
            .unwrap();
            listener
        });
        let token = std::sync::Arc::from("mock-token");
        let reply = run_async(send_reply_to(
            QqReplyRequest {
                token: &token,
                app_id: "mock-app",
                openid: "mock/user",
                msg_id: Some("original"),
                seq: 1,
                content: "",
                markdown: Some("sample"),
                keyboard_rows: None,
            },
            &url,
        ));
        let listener = server.join().unwrap();
        listener.set_nonblocking(true).unwrap();
        assert!(matches!(listener.accept(), Err(e) if e.kind() == std::io::ErrorKind::WouldBlock));
        let actual = match reply {
            Ok(()) => Accepted,
            Err(err) if err.is_auth() => Refresh,
            Err(err) if err.allows_fallback() => Fallback,
            Err(err) => {
                assert!(matches!(err, QqSendFailure::Unknown { .. }));
                assert!(!err.safe_message().contains("private fixture"));
                Stop
            }
        };
        assert_eq!(actual, expected, "HTTP {http} {body}");
    }
}

#[tokio::test]
async fn qq_token_cache_is_multi_slot_and_coalesces_concurrent_fetches() {
    use crate::qq::qq_access_token;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let hits = Arc::new(AtomicUsize::new(0));
    let (first_accepted_tx, first_accepted_rx) = tokio::sync::oneshot::channel();
    let (release_first_tx, release_first_rx) = tokio::sync::oneshot::channel();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/token", listener.local_addr().unwrap());
    let server_hits = Arc::clone(&hits);
    let server = tokio::spawn(async move {
        let mut first_accepted_tx = Some(first_accepted_tx);
        let mut release_first_rx = Some(release_first_rx);
        for index in 0..2 {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 1024];
            let _ = stream.read(&mut buf).await;
            server_hits.fetch_add(1, Ordering::SeqCst);
            if index == 0 {
                let _ = first_accepted_tx.take().unwrap().send(());
                let _ = release_first_rx.take().unwrap().await;
            }
            let body = format!(
                r#"{{"access_token":"tok-slot-{index}","expires_in":3600}}"#
            );
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(resp.as_bytes()).await;
        }
    });

    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    // 1) Two concurrent fetches for App A must coalesce into a single HTTP request.
    let client1 = client.clone();
    let url1 = url.clone();
    let task_a1 = tokio::spawn(async move {
        qq_access_token(&client1, &url1, "app-a-sf", "secret-a", false).await
    });
    first_accepted_rx.await.unwrap();

    let mut fut_a2 = Box::pin(qq_access_token(
        &client, &url, "app-a-sf", "secret-a", false,
    ));
    tokio::select! {
        biased;
        res = &mut fut_a2 => panic!("concurrent caller must wait on singleflight lock, got {res:?}"),
        _ = std::future::ready(()) => {}
    }

    let _ = release_first_tx.send(());
    let a1 = task_a1.await.unwrap().unwrap();
    let a2 = fut_a2.await.unwrap();
    assert!(Arc::ptr_eq(&a1, &a2));
    assert_eq!(hits.load(Ordering::SeqCst), 1);

    // 2) Fetching App B populates a second slot without evicting App A.
    let b1 = qq_access_token(&client, &url, "app-b-sf", "secret-b", false)
        .await
        .unwrap();
    assert_ne!(a1, b1);
    assert_eq!(hits.load(Ordering::SeqCst), 2);

    // 3) App A is still cached (no 3rd HTTP request).
    let a3 = qq_access_token(&client, &url, "app-a-sf", "secret-a", false)
        .await
        .unwrap();
    assert!(Arc::ptr_eq(&a3, &a1));
    assert_eq!(hits.load(Ordering::SeqCst), 2);

    server.await.unwrap();
}

#[tokio::test]
async fn qq_bot_access_token_enforces_total_timeout_on_hung_headers_and_body_and_recovers() {
    use crate::qq::qq_bot_access_token_at;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/token", listener.local_addr().unwrap());
    let release_hung = Arc::new(tokio::sync::Notify::new());
    let server_release = Arc::clone(&release_hung);
    let server = tokio::spawn(async move {
        // 0) Hang before sending response headers.
        let (mut hung_hdr, _) = listener.accept().await.unwrap();
        let mut buf = [0u8; 1024];
        let _ = hung_hdr.read(&mut buf).await;
        let hold0 = Arc::clone(&server_release);
        let holder0 = tokio::spawn(async move {
            hold0.notified().await;
            drop(hung_hdr);
        });

        // 1) Recovery response after hung headers timeout.
        let (mut ok_hdr, _) = listener.accept().await.unwrap();
        let _ = ok_hdr.read(&mut buf).await;
        let body = r#"{"access_token":"recovered-hdr","expires_in":3600}"#;
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let _ = ok_hdr.write_all(resp.as_bytes()).await;

        // 2) Send 200 headers and partial body, then hang mid-body.
        let (mut hung_body, _) = listener.accept().await.unwrap();
        let _ = hung_body.read(&mut buf).await;
        let _ = hung_body
            .write_all(
                b"HTTP/1.1 200 OK\r\nContent-Length: 64\r\nConnection: close\r\n\r\n{\"access_to",
            )
            .await;
        let _ = hung_body.flush().await;
        let hold2 = Arc::clone(&server_release);
        let holder2 = tokio::spawn(async move {
            hold2.notified().await;
            drop(hung_body);
        });

        // 3) Recovery response after hung body timeout.
        let (mut ok_body, _) = listener.accept().await.unwrap();
        let _ = ok_body.read(&mut buf).await;
        let body = r#"{"access_token":"recovered-body","expires_in":3600}"#;
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let _ = ok_body.write_all(resp.as_bytes()).await;

        let _ = holder0.await;
        let _ = holder2.await;
    });

    // Hung response headers must time out within budget and leave cache empty.
    let err = qq_bot_access_token_at(&url, "app-timeout-hdr", "secret-hdr", Duration::from_millis(120))
        .await
        .unwrap_err();
    assert!(err.contains("请求超时"), "unexpected error: {err}");
    assert!(!qq::has_cached_token_for(&url, "app-timeout-hdr", "secret-hdr"));

    // Subsequent request for the same credentials recovers cleanly and caches token.
    let tok = qq_bot_access_token_at(&url, "app-timeout-hdr", "secret-hdr", Duration::from_secs(2))
        .await
        .unwrap();
    assert_eq!(tok.as_ref(), "recovered-hdr");
    assert!(qq::has_cached_token_for(&url, "app-timeout-hdr", "secret-hdr"));

    // Hung response body after 200 headers must also time out within total budget.
    let err = qq_bot_access_token_at(&url, "app-timeout-body", "secret-body", Duration::from_millis(120))
        .await
        .unwrap_err();
    assert!(err.contains("请求超时"), "unexpected error: {err}");
    assert!(!qq::has_cached_token_for(&url, "app-timeout-body", "secret-body"));

    // Subsequent request for the same credentials recovers cleanly and caches token.
    let tok = qq_bot_access_token_at(&url, "app-timeout-body", "secret-body", Duration::from_secs(2))
        .await
        .unwrap();
    assert_eq!(tok.as_ref(), "recovered-body");
    assert!(qq::has_cached_token_for(&url, "app-timeout-body", "secret-body"));

    release_hung.notify_waiters();
    server.await.unwrap();
}

#[tokio::test]
async fn qq_token_singleflight_timeout_covers_lock_wait_and_recovers_after_cancellation() {
    use crate::qq::qq_bot_access_token_at;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let hits = Arc::new(AtomicUsize::new(0));
    let (req1_accepted_tx, req1_accepted_rx) = tokio::sync::oneshot::channel();
    let release_hung = Arc::new(tokio::sync::Notify::new());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/token", listener.local_addr().unwrap());
    let server_hits = Arc::clone(&hits);
    let server_release = Arc::clone(&release_hung);
    let server = tokio::spawn(async move {
        // 0) First caller hangs indefinitely while holding the per-credential lock.
        let (mut hung_stream, _) = listener.accept().await.unwrap();
        let mut buf = [0u8; 1024];
        let _ = hung_stream.read(&mut buf).await;
        server_hits.fetch_add(1, Ordering::SeqCst);
        let _ = req1_accepted_tx.send(());
        let hold = Arc::clone(&server_release);
        let holder = tokio::spawn(async move {
            hold.notified().await;
            drop(hung_stream);
        });

        // 1) After cancellation, the waiting caller issues a fresh request and succeeds.
        let (mut ok_stream, _) = listener.accept().await.unwrap();
        let _ = ok_stream.read(&mut buf).await;
        server_hits.fetch_add(1, Ordering::SeqCst);
        let body = r#"{"access_token":"recovered-after-cancel","expires_in":3600}"#;
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let _ = ok_stream.write_all(resp.as_bytes()).await;

        let _ = holder.await;
    });

    // Caller 1 acquires the singleflight lock and stalls on request 0.
    let url1 = url.clone();
    let task1 = tokio::spawn(async move {
        qq_bot_access_token_at(&url1, "app-cancel-sf", "secret-cancel", Duration::from_secs(5))
            .await
    });
    req1_accepted_rx.await.unwrap();
    assert_eq!(hits.load(Ordering::SeqCst), 1);

    // Caller 2 for the same credentials must time out while waiting on the lock within its own budget.
    let wait_err = qq_bot_access_token_at(
        &url,
        "app-cancel-sf",
        "secret-cancel",
        Duration::from_millis(100),
    )
    .await
    .unwrap_err();
    assert!(wait_err.contains("请求超时"), "unexpected error: {wait_err}");
    assert_eq!(hits.load(Ordering::SeqCst), 1);

    // Caller 3 queues on the same credential lock; cancelling Caller 1 must release it immediately.
    let mut fut3 = Box::pin(qq_bot_access_token_at(
        &url,
        "app-cancel-sf",
        "secret-cancel",
        Duration::from_secs(5),
    ));
    tokio::select! {
        biased;
        res = &mut fut3 => panic!("caller 3 must wait on singleflight lock, got {res:?}"),
        _ = std::future::ready(()) => {}
    }

    task1.abort();
    let _ = task1.await;

    let recovered = fut3.await.unwrap();
    assert_eq!(recovered.as_ref(), "recovered-after-cancel");
    assert_eq!(hits.load(Ordering::SeqCst), 2);
    assert!(qq::has_cached_token_for(&url, "app-cancel-sf", "secret-cancel"));

    release_hung.notify_waiters();
    server.await.unwrap();
}

use super::*;
use axum::{
    extract::State,
    http::{HeaderMap, StatusCode},
    response::IntoResponse,
    routing::any,
    Json, Router,
};
use std::sync::{atomic::AtomicU16, Mutex as StdMutex};

#[derive(Default)]
struct Mock {
    calls: AtomicUsize,
    status: AtomicU16,
    body: StdMutex<Value>,
    headers: StdMutex<Vec<HeaderMap>>,
    requests: StdMutex<Vec<(String, String, Value)>>,
    retry: StdMutex<String>,
    blocked: std::sync::atomic::AtomicBool,
    release: tokio::sync::Notify,
}
async fn handle(
    State(m): State<Arc<Mock>>,
    method: axum::http::Method,
    uri: axum::http::Uri,
    headers: HeaderMap,
    body: axum::body::Bytes,
) -> axum::response::Response {
    m.calls.fetch_add(1, Ordering::Relaxed);
    m.requests.lock().unwrap().push((
        method.to_string(),
        uri.to_string(),
        serde_json::from_slice(&body).unwrap_or(Value::Null),
    ));
    m.headers.lock().unwrap().push(headers.clone());
    if m.blocked.load(Ordering::Relaxed) {
        m.release.notified().await;
    }
    let status = m.status.load(Ordering::Relaxed);
    if status != 200 {
        return (
            StatusCode::from_u16(status).unwrap(),
            [("retry-after", m.retry.lock().unwrap().clone())],
        )
            .into_response();
    }
    if headers
        .get("if-none-match")
        .is_some_and(|v| v == "\"fixture-v1\"")
    {
        return StatusCode::NOT_MODIFIED.into_response();
    }
    if uri.path() == "/api/tickets/vegetable-prices/export" {
        return (
            [("etag", "\"fixture-v1\"")],
            Json(json!({"text":"fixture export"})),
        )
            .into_response();
    }
    (
        [("etag", "\"fixture-v1\"")],
        Json(m.body.lock().unwrap().clone()),
    )
        .into_response()
}
fn runtime(f: impl std::future::Future<Output = ()>) {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap()
        .block_on(f)
}
async fn fixture(directory: Option<PathBuf>) -> (Arc<AggregatorState>, Arc<Mock>) {
    let m = Arc::new(Mock {
        status: AtomicU16::new(200),
        body: StdMutex::new(
            json!({"data":{"items":[{"id":1,"owner_token":"fixture-secret"}],"pagination":{"total":"1"}}}),
        ),
        ..Mock::default()
    });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let origin = format!("http://{}", listener.local_addr().unwrap());
    let app = Router::new().fallback(any(handle)).with_state(m.clone());
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    let mut s = AggregatorState::new(directory).unwrap();
    s.origin = origin.clone();
    s.icon_origin = format!("{origin}/icons/");
    s.client = reqwest::Client::builder()
        .no_proxy()
        .no_gzip()
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .unwrap();
    // Keep generic TTL fixtures safely inside the current shop window. Dedicated
    // boundary tests set exact reset instants themselves; wall-clock 05:59 must
    // not accidentally turn an ETag/TTL test into a daily-reset test.
    s.clock.store(
        window_start_ms(AggregatorEndpoint::ShopItems, now_ms()) + 3_600_000,
        Ordering::Relaxed,
    );
    (Arc::new(s), m)
}
fn request(e: AggregatorEndpoint) -> AggregatorFetchRequest {
    AggregatorFetchRequest {
        endpoint: e,
        ..Default::default()
    }
}
fn advance(s: &AggregatorState, ms: i64) {
    s.clock.fetch_add(ms, Ordering::Relaxed);
}

#[test]
fn whitelist_normalization_and_dto() {
    assert!(serde_json::from_value::<AggregatorFetchRequest>(
        json!({"endpoint":"https://evil.test"})
    )
    .is_err());
    assert!(serde_json::from_value::<AggregatorFetchRequest>(
        json!({"endpoint":"shop_items","url":"evil"})
    )
    .is_err());
    assert!(serde_json::from_value::<AggregatorFetchRequest>(json!({})).is_err());
    let r = AggregatorFetchRequest {
        endpoint: AggregatorEndpoint::ShopItems,
        page: Some(2000),
        limit: Some(99),
        search: Some("字".repeat(80)),
        crop: Some("ignored".into()),
        ..Default::default()
    };
    let n = normalize(&r).unwrap();
    assert_eq!(n.page, 1000);
    assert_eq!(n.limit, 50);
    assert_eq!(n.query["search"].chars().count(), 64);
    assert!(!n.query.contains_key("crop"));
    assert_eq!(
        normalize(&request(AggregatorEndpoint::VegetablePreset))
            .unwrap()
            .ttl,
        900_000
    );
    assert_eq!(
        normalize(&request(AggregatorEndpoint::ShopHot))
            .unwrap()
            .ttl,
        600_000
    );
    assert_eq!(
        normalize(&request(AggregatorEndpoint::FeaturedFlowers))
            .unwrap()
            .ttl,
        180_000
    );
    assert_eq!(
        normalize(&request(AggregatorEndpoint::WantedItems))
            .unwrap()
            .ttl,
        180_000
    );
    assert_eq!(
        normalize(&request(AggregatorEndpoint::ShopItems))
            .unwrap()
            .ttl,
        120_000
    );
    assert_eq!(
        normalize(&AggregatorFetchRequest {
            habitat: Some(true),
            ..request(AggregatorEndpoint::ShopItems)
        })
        .unwrap()
        .ttl,
        300_000
    );
    assert_eq!(
        normalize(&request(AggregatorEndpoint::VegetablePrices))
            .unwrap()
            .ttl,
        90_000
    );
}
#[test]
fn sanitization_and_shapes() {
    let body = json!({"data":{"items":[{"owner_token":"x","nested":{"access_token":"x","safe":1}}],"tickets":[1],"pagination":{"total":"12.9"}}});
    let data = normalize_body(AggregatorEndpoint::VegetablePrices, body).unwrap();
    assert_eq!(data["pagination"]["total"], 12);
    assert!(data.get("tickets").is_none());
    assert!(data["items"][0].get("owner_token").is_none());
    assert_eq!(data["items"][0]["nested"], json!({"safe":1}));
    assert_eq!(
        normalize_body(
            AggregatorEndpoint::VegetablePreset,
            json!({"data":["辣椒"],"locked":true})
        )
        .unwrap(),
        json!({"crops":["辣椒"],"locked":true})
    );
}
#[test]
fn exact_utc8_window_boundaries() {
    let e = AggregatorEndpoint::VegetablePrices;
    let time = |s: &str| DateTime::parse_from_rfc3339(s).unwrap().timestamp_millis();
    assert_eq!(
        window_key(e, time("2026-12-08T05:59:59+08:00")),
        "2026-12-07#20"
    );
    assert_eq!(
        window_key(e, time("2026-12-08T06:00:00+08:00")),
        "2026-12-07#20"
    );
    assert_eq!(
        window_key(e, time("2026-12-08T12:00:00+08:00")),
        "2026-12-08#12"
    );
    assert_eq!(
        window_key(e, time("2026-12-08T20:00:00+08:00")),
        "2026-12-08#20"
    );
    assert_eq!(
        window_key(
            AggregatorEndpoint::ShopItems,
            time("2026-12-08T05:59:59+08:00")
        ),
        "2026-12-07"
    );
}
#[test]
fn ttl_cooldown_and_etag_304() {
    runtime(async {
        let (s, m) = fixture(None).await;
        let mut r = request(AggregatorEndpoint::ShopItems);
        let first = s.fetch(r.clone()).await.unwrap();
        assert_eq!(first.source, "network_fresh");
        assert_eq!(first.expires_at - first.fetched_at, 120_000);
        r.force_refresh = Some(true);
        assert_eq!(s.fetch(r.clone()).await.unwrap().source, "memory_cache");
        assert_eq!(m.calls.load(Ordering::Relaxed), 1);
        advance(&s, 8000);
        let renewed = s.fetch(r.clone()).await.unwrap();
        assert_eq!(renewed.source, "network_304");
        assert_eq!(renewed.data, first.data);
        assert_eq!(s.status().await.total_not_modified_hits, 1);
        assert_eq!(
            m.headers.lock().unwrap()[1]["if-none-match"],
            "\"fixture-v1\""
        );
        r.force_refresh = None;
        advance(&s, 120_000);
        assert_eq!(s.fetch(r).await.unwrap().source, "network_304");
        assert_eq!(s.status().await.total_upstream_requests, 3);
    });
}

#[test]
fn cancelled_caller_and_clear_during_flight_are_collected() {
    runtime(async {
        let (s, m) = fixture(None).await;
        m.blocked.store(true, Ordering::Relaxed);
        let host = s.clone();
        let caller =
            tokio::spawn(
                async move { host.fetch(request(AggregatorEndpoint::ShopItems)).await },
            );
        tokio::time::timeout(Duration::from_secs(2), async {
            while m.calls.load(Ordering::Relaxed) == 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        caller.abort();
        s.clear(None).await.unwrap();
        m.release.notify_one();
        tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                if s.active.load(Ordering::Relaxed) == 0
                    && s.inner.lock().await.flights.is_empty()
                {
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        assert_eq!(s.status().await.memory_entries, 0);
        m.blocked.store(false, Ordering::Relaxed);
        assert_eq!(
            s.fetch(request(AggregatorEndpoint::ShopItems))
                .await
                .unwrap()
                .source,
            "network_fresh"
        );
        assert_eq!(m.calls.load(Ordering::Relaxed), 2);
    });
}

#[test]
fn selective_clear_preserves_other_endpoint_in_flight() {
    runtime(async {
        let (s, m) = fixture(None).await;
        m.blocked.store(true, Ordering::Relaxed);
        let host = s.clone();
        let caller =
            tokio::spawn(
                async move { host.fetch(request(AggregatorEndpoint::WantedItems)).await },
            );
        tokio::time::timeout(Duration::from_secs(5), async {
            while m.calls.load(Ordering::Relaxed) == 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        s.clear(Some("shop_items".into())).await.unwrap();
        m.release.notify_one();
        caller.await.unwrap().unwrap();
        assert_eq!(s.status().await.memory_entries, 1);
        assert_eq!(
            s.fetch(request(AggregatorEndpoint::WantedItems))
                .await
                .unwrap()
                .source,
            "memory_cache"
        );
    });
}
#[test]
fn concurrent_single_flight_and_habitat_local_pages() {
    runtime(async {
        let (s, m) = fixture(None).await;
        *m.body.lock().unwrap() = json!({"data":{"items":(1..=75).map(|id|json!({"id":id})).collect::<Vec<_>>(),"pagination":{"total":"75"}}});
        let r = AggregatorFetchRequest {
            habitat: Some(true),
            limit: Some(20),
            ..request(AggregatorEndpoint::ShopItems)
        };
        m.blocked.store(true, Ordering::Relaxed);
        let requests = futures_util::future::join_all((0..12).map(|_| s.fetch(r.clone())));
        tokio::pin!(requests);
        // Poll every caller while the upstream response is held back.
        assert!(futures_util::poll!(&mut requests).is_pending());
        m.blocked.store(false, Ordering::Relaxed);
        m.release.notify_one();
        for response in requests.await {
            assert_eq!(response.unwrap().data["items"].as_array().unwrap().len(), 20);
        }
        let mut page2 = r;
        page2.page = Some(2);
        page2.limit = Some(25);
        let second = s.fetch(page2).await.unwrap();
        assert_eq!(second.data["items"][0]["id"], 26);
        assert_eq!(second.data["pagination"]["total"], 75);
        assert_eq!(m.calls.load(Ordering::Relaxed), 1);
    });
}
#[test]
fn window_rollover_invalidates_fresh_entry() {
    runtime(async {
        let (s, m) = fixture(None).await;
        let boundary = DateTime::parse_from_rfc3339("2026-12-08T12:00:00+08:00")
            .unwrap()
            .timestamp_millis();
        s.clock.store(boundary - 1000, Ordering::Relaxed);
        let r = request(AggregatorEndpoint::VegetablePrices);
        let old = s.fetch(r.clone()).await.unwrap();
        advance(&s, 1000);
        let new = s.fetch(r).await.unwrap();
        assert_ne!(old.window_key, new.window_key);
        assert_eq!(new.source, "network_fresh");
        assert_eq!(m.calls.load(Ordering::Relaxed), 2);
        assert!(m.headers.lock().unwrap()[1].get("if-none-match").is_none());
    });
}
#[test]
fn retry_after_exponential_backoff_and_stale() {
    runtime(async {
        let (s, m) = fixture(None).await;
        let r = request(AggregatorEndpoint::WantedItems);
        s.fetch(r.clone()).await.unwrap();
        advance(&s, 180_000);
        m.status.store(429, Ordering::Relaxed);
        *m.retry.lock().unwrap() = "45".into();
        let stale = s.fetch(r.clone()).await.unwrap();
        assert!(stale.stale);
        assert_eq!(stale.source, "stale_fallback");
        assert!(stale.degraded_reason.is_some());
        assert_eq!(s.status().await.backoff_until, Some(s.now() + 45_000));
        s.fetch(r.clone()).await.unwrap();
        assert_eq!(m.calls.load(Ordering::Relaxed), 2);
        let err = s
            .fetch(request(AggregatorEndpoint::ShopHot))
            .await
            .unwrap_err();
        assert_eq!(err.status, 429);
        advance(&s, 45_000);
        m.status.store(503, Ordering::Relaxed);
        *m.retry.lock().unwrap() = String::new();
        s.fetch(r.clone()).await.unwrap();
        assert_eq!(s.status().await.backoff_until, Some(s.now() + 30_000));
        advance(&s, 30_000);
        s.fetch(r.clone()).await.unwrap();
        assert_eq!(s.status().await.backoff_until, Some(s.now() + 60_000));
        advance(&s, 60_000);
        s.fetch(r.clone()).await.unwrap();
        assert_eq!(s.status().await.backoff_until, Some(s.now() + 120_000));
        advance(&s, 120_000);
        m.status.store(200, Ordering::Relaxed);
        assert_eq!(s.fetch(r).await.unwrap().source, "network_304");
        assert!(s.status().await.backoff_until.is_none());
        assert_eq!(
            retry_after(
                "Tue, 08 Dec 2026 04:00:00 GMT",
                DateTime::parse_from_rfc3339("2026-12-08T03:59:00Z")
                    .unwrap()
                    .timestamp_millis()
            ),
            60_000
        );
    });
}
#[test]
fn disk_restart_lru_and_clear() {
    runtime(async {
        let dir = std::env::temp_dir().join(format!(
            "obsyc-aggregator-test-{}-{}",
            std::process::id(),
            now_ms()
        ));
        let (s, _) = fixture(Some(dir.clone())).await;
        let r = request(AggregatorEndpoint::ShopItems);
        s.fetch(r.clone()).await.unwrap();
        s.persist_now().await;
        let (restarted, _) = fixture(Some(dir.clone())).await;
        assert_eq!(restarted.fetch(r).await.unwrap().source, "disk_cache");
        assert_eq!(restarted.status().await.disk_entries, 1);
        assert!(restarted.clear(Some("evil".into())).await.is_err());
        restarted.clear(None).await.unwrap();
        assert_eq!(restarted.status().await.disk_entries, 0);
        for page in 1..=121 {
            s.fetch(AggregatorFetchRequest {
                page: Some(page),
                ..request(AggregatorEndpoint::ShopItems)
            })
            .await
            .unwrap();
        }
        s.persist_now().await;
        assert_eq!(s.status().await.memory_entries, 120);
        // Ephemeral deep pages (page > 2) stay in RAM LRU but are skipped on disk;
        // page 1 was evicted by the 120-entry LRU so only page 2 survives on disk.
        assert_eq!(s.status().await.disk_entries, 1);
        let bytes = std::fs::read_to_string(dir.join("snapshot.json")).unwrap();
        assert!(!bytes.contains("fixture-secret"));
        assert!(!s.inner.lock().await.entries.contains_key(
            &normalize(&request(AggregatorEndpoint::ShopItems))
                .unwrap()
                .key
        ));
        std::fs::remove_dir_all(dir).unwrap();
    });
}

fn mutation_cases() -> Vec<(AggregatorAction, Value, &'static str, &'static str)> {
    use AggregatorAction::*;
    let identity = json!({"starCode":"ab12cd34","authorName":"fixture","authorUid":"123456789","authorClientToken":"fixture-client"});
    vec![
        (
            CreateShopItemsBatch,
            json!({"starCode":"ab12cd34","authorName":"fixture","authorUid":"123456789","itemNames":["one","two","one"],"authorClientToken":"fixture-client","ignored":"remove"}),
            "POST",
            "/api/shop/shop/items/batch",
        ),
        (
            CloseShopItem,
            json!({"ownerToken":"fixture-owner"}),
            "POST",
            "/api/shop/shop/items/item_1/close",
        ),
        (
            CreateVegetablePrice,
            json!({"type":"vegetable_price","title":"fixture","content":"","authorName":"fixture","starCode":"AB12CD34","gameUid":"123456789","additionalData":{"cropName":"小麦","price":24,"unit":"碎钱"},"authorClientToken":"fixture-client"}),
            "POST",
            "/api/tickets",
        ),
        (
            DeleteVegetablePrice,
            json!({"ownerToken":"fixture-owner"}),
            "DELETE",
            "/api/tickets/item_1",
        ),
        (
            CreateFeaturedFlowers,
            json!({"items":[{"flower":"rose","starCode":"AB12CD34"}]}),
            "POST",
            "/api/featured-flowers",
        ),
        (
            CreateConsignmentItemsBatch,
            json!({"items":[{"starCode":"AB12CD34","authorName":"fixture","authorUid":"123456789","itemName":"one","itemCount":2}],"authorClientToken":"fixture-client"}),
            "POST",
            "/api/shop/consignment/items/batch",
        ),
        (
            DeleteConsignmentItem,
            json!({"ownerToken":"fixture-owner"}),
            "POST",
            "/api/shop/consignment/items/item_1/delete",
        ),
        (
            MarkConsignmentSoldOut,
            json!({"clientToken":"fixture-client"}),
            "POST",
            "/api/shop/consignment/items/item_1/sold-out",
        ),
        (
            CreateWantedItem,
            {
                let mut d = identity.clone();
                d["itemName"] = json!("one");
                d["itemCount"] = json!(2);
                d["clientToken"] = json!("fixture-client");
                d
            },
            "POST",
            "/api/shop/wanted/items",
        ),
        (
            CloseWantedItem,
            json!({"ownerToken":"fixture-owner"}),
            "POST",
            "/api/shop/wanted/items/item_1/close",
        ),
        (
            OfferWantedHelp,
            json!({"starCode":"AB12CD34","uid":"123456789","name":"fixture","note":"","clientToken":"fixture-client"}),
            "POST",
            "/api/shop/wanted/items/item_1/offer",
        ),
        (
            WithdrawWantedOffer,
            json!({"clientToken":"fixture-client"}),
            "POST",
            "/api/shop/wanted/items/item_1/offer/withdraw",
        ),
        (
            ClaimWantedOffer,
            json!({"ownerToken":"fixture-owner","offerId":"offer-1"}),
            "POST",
            "/api/shop/wanted/items/item_1/claim",
        ),
        (
            LikeItem,
            json!({"targetType":"shop","id":"item_1","likerToken":"fixture-like"}),
            "POST",
            "/api/shop/items/shop/item_1/like",
        ),
        (
            TrackShopHotKeyword,
            json!({"keyword":"fixture","type":"search"}),
            "POST",
            "/api/shop/shop/items/hot/track",
        ),
    ]
}
#[test]
fn mutation_errors_preserve_categories_without_retrying_or_leaking_details() {
    runtime(async {
        for (status, code, expected_status) in [
            (400, "MUTATION_REJECTED", 400),
            (403, "MUTATION_REJECTED", 403),
            (429, "RATE_LIMITED", 429),
            (500, "UPSTREAM_UNAVAILABLE", 502),
            (503, "UPSTREAM_UNAVAILABLE", 502),
            (200, "MUTATION_REJECTED", 400),
        ] {
            let (s, m) = fixture(None).await;
            m.status.store(status, Ordering::Relaxed);
            *m.body.lock().unwrap() = json!({"success":false,"message":"private-token"});
            let error = s.mutate(AggregatorMutateRequest {
                action: AggregatorAction::CreateShopItemsBatch,
                id: None,
                data: mutation_cases()[0].1.clone(),
            }).await.unwrap_err();
            assert_eq!(error.code, code, "status {status}");
            assert_eq!(error.status, expected_status, "status {status}");
            assert!(!serde_json::to_string(&error).unwrap().contains("private-token"));
            assert_eq!(m.calls.load(Ordering::Relaxed), 1);
        }
    });
}
#[test]
fn all_fifteen_mutations_are_loopback_only_validated_and_invalidate_precisely() {
    runtime(async {
        let (s, m) = fixture(None).await;
        let endpoints = [
            AggregatorEndpoint::ShopItems,
            AggregatorEndpoint::VegetablePrices,
            AggregatorEndpoint::VegetableExport,
            AggregatorEndpoint::FeaturedFlowers,
            AggregatorEndpoint::ConsignmentItems,
            AggregatorEndpoint::WantedItems,
            AggregatorEndpoint::ShopHot,
        ];
        for (action, data, method, path) in mutation_cases() {
            for endpoint in endpoints {
                s.fetch(request(endpoint)).await.unwrap();
            }
            let mutation_request = AggregatorMutateRequest {
                action,
                id: Some("item_1".into()),
                data,
            };
            let normalized = normalize_mutation(&mutation_request).unwrap();
            *m.body.lock().unwrap() = json!({"success":true,"data":{"id":"new-id","ownerToken":"new-owner-fixture","owner_token":"never-read","nested":{"access_token":"secret","clientToken":"secret"}}});
            let result = s.mutate(mutation_request).await.unwrap();
            let last = m.requests.lock().unwrap().last().unwrap().clone();
            assert_eq!(last.0, method);
            assert_eq!(last.1, path);
            assert!(last.2.get("ignored").is_none());
            if action == AggregatorAction::CreateShopItemsBatch {
                assert_eq!(last.2["starCode"], "AB12CD34");
                assert_eq!(last.2["itemNames"], json!(["one", "two"]));
            }
            assert_eq!(
                result.data.get("ownerToken").is_some(),
                normalized.allow_owner_token
            );
            assert!(result.data.get("owner_token").is_none());
            assert_eq!(result.data["nested"], json!({}));
            let inner = s.inner.lock().await;
            for endpoint in endpoints {
                assert_eq!(
                    inner
                        .entries
                        .values()
                        .any(|c| c.response.endpoint == endpoint),
                    !normalized.invalidate.contains(&endpoint),
                    "{action:?}/{endpoint:?}"
                );
            }
            drop(inner);
            // Subsequent read is immediate despite the previous request's cooldown.
            for endpoint in normalized.invalidate {
                assert_eq!(
                    s.fetch(request(endpoint)).await.unwrap().source,
                    "network_fresh"
                );
            }
        }
        for target in ["consignment", "wanted", "vegetable_price"] {
            let r = AggregatorMutateRequest {
                action: AggregatorAction::LikeItem,
                id: Some("item_1".into()),
                data: json!({"targetType":target,"likerToken":"fixture"}),
            };
            let expected = if target == "vegetable_price" {
                "/api/tickets/item_1/like".to_owned()
            } else {
                format!("/api/shop/items/{target}/item_1/like")
            };
            s.mutate(r).await.unwrap();
            assert_eq!(m.requests.lock().unwrap().last().unwrap().1, expected);
        }
    });
}
#[test]
fn mutations_reject_path_traversal_and_invalid_fields_before_network() {
    runtime(async {
        let (s, m) = fixture(None).await;
        for id in [
            "../item",
            "a/b",
            "a?x=1",
            "a#x",
            "%2f",
            "..",
            "",
            &"x".repeat(65),
        ] {
            for (action, data, _, _) in mutation_cases() {
                assert!(s
                    .mutate(AggregatorMutateRequest {
                        action,
                        id: Some(id.into()),
                        data
                    })
                    .await
                    .is_err());
            }
            assert!(s
                .fetch(AggregatorFetchRequest {
                    endpoint: AggregatorEndpoint::WantedOffers,
                    id: Some(id.into()),
                    owner_token: Some("fixture".into()),
                    ..Default::default()
                })
                .await
                .is_err());
        }
        for (field, value) in [
            ("starCode", json!("12345678")),
            ("authorUid", json!("123")),
            ("authorName", json!("x".repeat(16))),
            ("itemNames", json!([])),
        ] {
            let mut d = mutation_cases()[0].1.clone();
            d[field] = value;
            assert!(s
                .mutate(AggregatorMutateRequest {
                    action: AggregatorAction::CreateShopItemsBatch,
                    id: None,
                    data: d
                })
                .await
                .is_err());
        }
        for (crop, min, max) in [
            ("小麦", 6.0, 24.0),
            ("辣椒", 6.0, 24.0),
            ("水稻", 6.0, 24.0),
            ("番茄", 12.0, 48.0),
            ("未知", 0.0, 48.0),
        ] {
            for price in [min - 1.0, max + 1.0] {
                let mut d = mutation_cases()[2].1.clone();
                d["additionalData"]["cropName"] = json!(crop);
                d["additionalData"]["price"] = json!(price);
                assert!(normalize_mutation(&AggregatorMutateRequest {
                    action: AggregatorAction::CreateVegetablePrice,
                    id: None,
                    data: d
                })
                .is_err());
            }
        }
        assert_eq!(m.calls.load(Ordering::Relaxed), 0);
    });
}
#[test]
fn wanted_offers_are_uncached_and_never_persist_tokens() {
    runtime(async {
        let dir = std::env::temp_dir().join(format!(
            "aggregator-offers-test-{}-{}",
            std::process::id(),
            now_ms()
        ));
        let (s, m) = fixture(Some(dir.clone())).await;
        *m.body.lock().unwrap() = json!({"data":{"offers":[{"id":"offer","owner_token":"secret","ownerToken":"secret","nested":{"clientToken":"secret"}}]}});
        let r = AggregatorFetchRequest {
            endpoint: AggregatorEndpoint::WantedOffers,
            id: Some("safe-id".into()),
            owner_token: Some("caller-fixture".into()),
            ..Default::default()
        };
        for _ in 0..2 {
            let result = s.fetch(r.clone()).await.unwrap();
            assert_eq!(result.source, "network_fresh");
            assert!(result.etag.is_none());
            assert_eq!(result.cache_key, "wanted_offers:safe-id");
            assert!(!serde_json::to_string(&result).unwrap().contains("secret"));
        }
        assert_eq!(m.calls.load(Ordering::Relaxed), 2);
        assert_eq!(s.status().await.memory_entries, 0);
        assert_eq!(s.status().await.disk_entries, 0);
        assert!(!dir.join("snapshot.json").exists());
        assert_eq!(
            m.requests.lock().unwrap()[0].1,
            "/api/shop/wanted/items/safe-id/offers?ownerToken=caller-fixture"
        );
    });
}
fn my_posts_request(tokens: Value) -> AggregatorFetchRequest {
    serde_json::from_value(json!({"endpoint":"my_posts","ownerTokens":tokens})).unwrap()
}
#[test]
fn my_posts_sends_grouped_tokens_once_and_never_caches_them() {
    runtime(async {
        let dir = std::env::temp_dir().join(format!(
            "aggregator-my-posts-test-{}-{}",
            std::process::id(),
            now_ms()
        ));
        let (s, m) = fixture(Some(dir.clone())).await;
        *m.body.lock().unwrap() = json!({"success":true,"data":{"items":[{"id":"post-1","type":"gelian_shop","title":"fixture","ownerToken":"secret","nested":{"owner_token":"secret"}}],"matchedByStarCode":false}});
        let r = my_posts_request(json!({
            "tickets":[" ticket-owner ","ticket-owner",""],
            "shop":["shop-owner"],
            "consignment":["consignment-owner"],
            "featuredFlowers":["flower-owner"]
        }));
        for _ in 0..2 {
            let result = s.fetch(r.clone()).await.unwrap();
            assert_eq!(result.source, "network_fresh");
            assert_eq!(result.cache_key, "my_posts");
            assert!(result.etag.is_none());
            assert_eq!(result.data["items"][0]["id"], "post-1");
            assert!(result.data.get("matchedByStarCode").is_none());
            assert!(!serde_json::to_string(&result).unwrap().contains("secret"));
        }
        assert_eq!(m.calls.load(Ordering::Relaxed), 2);
        let (method, path, body) = m.requests.lock().unwrap()[0].clone();
        assert_eq!((method.as_str(), path.as_str()), ("POST", "/api/my-posts"));
        assert_eq!(
            body,
            json!({"tokens":{"tickets":["ticket-owner"],"shop":["shop-owner"],"wanted":[],"consignment":["consignment-owner"],"featuredFlowers":["flower-owner"]}})
        );
        assert_eq!(s.status().await.memory_entries, 0);
        assert!(!dir.join("snapshot.json").exists());
    });
}
#[test]
fn my_posts_without_tokens_skips_the_network() {
    runtime(async {
        let (s, m) = fixture(None).await;
        for tokens in [json!({}), json!({"shop":["  "],"wanted":[]})] {
            let result = s.fetch(my_posts_request(tokens)).await.unwrap();
            assert_eq!(result.data, json!({"items":[]}));
        }
        let result = s.fetch(request(AggregatorEndpoint::MyPosts)).await.unwrap();
        assert_eq!(result.data, json!({"items":[]}));
        assert_eq!(m.calls.load(Ordering::Relaxed), 0);
    });
}
#[test]
fn my_posts_rejects_bad_tokens_before_network_and_skips_backoff() {
    runtime(async {
        let (s, m) = fixture(None).await;
        assert!(serde_json::from_value::<AggregatorFetchRequest>(
            json!({"endpoint":"my_posts","ownerTokens":{"evil":["x"]}})
        )
        .is_err());
        let too_many: Vec<String> = (0..=MY_POSTS_TOKENS_PER_GROUP).map(|i| format!("owner-{i}")).collect();
        for tokens in [json!({"shop":["x".repeat(513)]}), json!({"wanted":too_many})] {
            let error = s.fetch(my_posts_request(tokens)).await.unwrap_err();
            assert_eq!(error.code, "INVALID_REQUEST");
        }
        assert_eq!(m.calls.load(Ordering::Relaxed), 0);
        m.status.store(500, Ordering::Relaxed);
        let error = s.fetch(my_posts_request(json!({"shop":["owner"]}))).await.unwrap_err();
        assert_eq!(error.code, "UPSTREAM_UNAVAILABLE");
        assert!(s.status().await.backoff_until.is_none());
    });
}
#[test]
fn reset_purges_disk_memory_and_denies_old_stale_under_backoff() {
    runtime(async {
        for boundary in [
            "2026-12-08T12:00:00+08:00",
            "2026-12-08T20:00:00+08:00",
            "2026-12-08T06:00:00+08:00",
        ] {
            let endpoint = if boundary.contains("06:00") {
                AggregatorEndpoint::ShopItems
            } else {
                AggregatorEndpoint::VegetablePrices
            };
            let dir = std::env::temp_dir().join(format!(
                "aggregator-reset-test-{}-{}",
                std::process::id(),
                now_ms()
            ));
            let (s, m) = fixture(Some(dir.clone())).await;
            let time = DateTime::parse_from_rfc3339(boundary)
                .unwrap()
                .timestamp_millis();
            s.clock.store(time - 1000, Ordering::Relaxed);
            s.fetch(request(endpoint)).await.unwrap();
            {
                let mut inner = s.inner.lock().await;
                inner.cn_backoff.until = time + 60_000;
                inner.cn_backoff.status = 429;
            }
            s.clock.store(time, Ordering::Relaxed);
            assert_eq!(s.status().await.memory_entries, 0);
            assert_eq!(s.status().await.disk_entries, 0);
            assert!(s.fetch(request(endpoint)).await.is_err());
            assert_eq!(m.calls.load(Ordering::Relaxed), 1);
            {
                s.inner.lock().await.cn_backoff.until = 0;
            }
            m.status.store(503, Ordering::Relaxed);
            assert!(s.fetch(request(endpoint)).await.is_err());
            assert!(m
                .headers
                .lock()
                .unwrap()
                .last()
                .unwrap()
                .get("if-none-match")
                .is_none());
            std::fs::remove_dir_all(dir).unwrap();
        }
    });
}
#[test]
fn startup_rewrites_old_window_snapshots_but_preserves_rolling_channels() {
    let dir = std::env::temp_dir().join(format!(
        "aggregator-start-test-{}-{}",
        std::process::id(),
        now_ms()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let entries: Vec<_> = [
        AggregatorEndpoint::ShopItems,
        AggregatorEndpoint::VegetablePrices,
        AggregatorEndpoint::VegetablePreset,
        AggregatorEndpoint::VegetableExport,
        AggregatorEndpoint::ConsignmentItems,
        AggregatorEndpoint::WantedItems,
        AggregatorEndpoint::FeaturedFlowers,
    ]
    .iter()
    .map(|&endpoint| CacheEntry {
        response: AggregatorFetchResponse {
            endpoint,
            cache_key: normalize(&request(endpoint)).unwrap().key,
            source: "memory_cache".into(),
            stale: false,
            degraded_reason: None,
            fetched_at: 0,
            expires_at: i64::MAX,
            cooldown_until: 0,
            etag: Some("old-etag".into()),
            upstream_status: Some(200),
            window_key: if window_key(endpoint, now_ms()).is_empty() {
                String::new()
            } else {
                "old".into()
            },
            data: json!({"items":[]}),
        },
        disk: false,
    })
    .collect();
    std::fs::write(
        dir.join("snapshot.json"),
        serde_json::to_vec(&entries).unwrap(),
    )
    .unwrap();
    let host = AggregatorState::new(Some(dir.clone())).unwrap();
    assert_eq!(host.inner.try_lock().unwrap().entries.len(), 3);
    let stored: Vec<CacheEntry> =
        serde_json::from_slice(&std::fs::read(dir.join("snapshot.json")).unwrap()).unwrap();
    assert_eq!(stored.len(), 3);
    std::fs::remove_dir_all(dir).unwrap();
}
#[test]
fn window_timestamp_guard_filters_strictly_earlier_preserving_exact_boundary() {
    let now = DateTime::parse_from_rfc3339("2026-12-08T12:00:00+08:00")
        .unwrap()
        .timestamp_millis();
    let mut data = json!({"items":[{"id":1,"published_at":"2026-12-08T11:59:59+08:00"},{"id":2,"published_at":"2026-12-08T12:00:00+08:00"},{"id":3,"created_at":"2026-12-08 11:59:59"},{"id":4,"created_at":"2026-12-08 12:00:00"},{"id":5,"published_at":"bad","created_at":"2026-12-08T04:00:00Z"},{"id":6,"created_at":"bad"}],"pagination":{"total":6,"limit":30}});
    filter_window_items(AggregatorEndpoint::VegetablePrices, &mut data, now);
    assert_eq!(
        data["items"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v["id"].as_i64().unwrap())
            .collect::<Vec<_>>(),
        vec![2, 4, 5, 6]
    );
    assert_eq!(data["pagination"]["total"], 4);
    assert_eq!(window_key(AggregatorEndpoint::ConsignmentItems, now), "");
    assert_eq!(window_key(AggregatorEndpoint::WantedItems, now), "");
    assert_eq!(
        normalize(&request(AggregatorEndpoint::VegetableExport))
            .unwrap()
            .ttl,
        30_000
    );
}
#[test]
fn export_shapes_do_not_echo_raw_sensitive_json() {
    assert_eq!(
        export_text(b"plain text").unwrap(),
        json!({"text":"plain text"})
    );
    assert_eq!(
        export_text(br#"{"success":true,"data":{"text":"share"},"owner_token":"secret"}"#)
            .unwrap(),
        json!({"text":"share"})
    );
    assert_eq!(
        export_text(br#"{"data":"share"}"#).unwrap(),
        json!({"text":"share"})
    );
    assert!(export_text(br#"{"owner_token":"secret"}"#).is_err());
    assert!(export_text(br#"{"success":false,"text":"bad"}"#).is_err());
}
#[test]
fn top_level_created_token_is_returned_but_never_in_snapshot() {
    runtime(async {
        let dir = std::env::temp_dir().join(format!(
            "aggregator-owner-test-{}-{}",
            std::process::id(),
            now_ms()
        ));
        let (s, m) = fixture(Some(dir.clone())).await;
        s.fetch(request(AggregatorEndpoint::ShopItems))
            .await
            .unwrap();
        *m.body.lock().unwrap() = json!({"success":true,"ownerToken":"new-caller-owner","owner_token":"never","data":[{"id":"created"}]});
        let (action, data, _, _) = mutation_cases().remove(0);
        let r = s
            .mutate(AggregatorMutateRequest {
                action,
                id: None,
                data,
            })
            .await
            .unwrap();
        assert_eq!(r.owner_token.as_deref(), Some("new-caller-owner"));
        let snapshot = std::fs::read_to_string(dir.join("snapshot.json")).unwrap();
        assert!(!snapshot.contains("new-caller-owner"));
        assert!(!snapshot.contains("never"));
        assert_eq!(s.status().await.memory_entries, 0);
        std::fs::remove_dir_all(dir).unwrap();
    });
}
#[test]
fn in_flight_previous_window_is_never_returned_or_cached() {
    runtime(async {
        let (s, m) = fixture(None).await;
        let boundary = DateTime::parse_from_rfc3339("2026-12-08T20:00:00+08:00")
            .unwrap()
            .timestamp_millis();
        s.clock.store(boundary - 1, Ordering::Relaxed);
        m.blocked.store(true, Ordering::Relaxed);
        let host = s.clone();
        let call = tokio::spawn(async move {
            host.fetch(request(AggregatorEndpoint::VegetablePrices))
                .await
        });
        tokio::time::timeout(Duration::from_secs(5), async {
            while m.calls.load(Ordering::Relaxed) == 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        s.clock.store(boundary, Ordering::Relaxed);
        assert_eq!(s.status().await.memory_entries, 0);
        m.release.notify_one();
        assert_eq!(call.await.unwrap().unwrap_err().code, "WINDOW_RESET");
        assert_eq!(s.status().await.memory_entries, 0);
    });
}
#[test]
fn io_bounds_zero_status_read_zero_304_write_coalesced_mutate_and_snapshot_cap() {
    runtime(async {
        let dir = std::env::temp_dir().join(format!(
            "aggregator-io-test-{}-{}",
            std::process::id(),
            now_ms()
        ));
        let (s, m) = fixture(Some(dir.clone())).await;
        let r = request(AggregatorEndpoint::ShopItems);
        s.fetch(r.clone()).await.unwrap();
        s.persist_now().await;
        let writes_after_initial = s.inner.lock().await.disk_writes;
        assert_eq!(writes_after_initial, 1);
        // Delete snapshot on disk and verify status() reads memory only (0 disk IO).
        std::fs::remove_file(dir.join("snapshot.json")).unwrap();
        assert_eq!(s.status().await.disk_entries, 1);
        // 304 Not Modified must not mark dirty or trigger disk writes.
        advance(&s, 120_000);
        assert_eq!(s.fetch(r).await.unwrap().source, "network_304");
        s.persist_now().await;
        assert_eq!(s.inner.lock().await.disk_writes, writes_after_initial);
        assert!(!dir.join("snapshot.json").exists());
        // Search queries stay in memory but are never persisted to disk.
        s.fetch(AggregatorFetchRequest {
            search: Some("电话亭".into()),
            ..request(AggregatorEndpoint::ShopItems)
        })
        .await
        .unwrap();
        s.persist_now().await;
        assert_eq!(s.status().await.disk_entries, 1);
        // Multi-endpoint mutation invalidates both endpoints in ONE coalesced disk write.
        let before_mutate = s.inner.lock().await.disk_writes;
        *m.body.lock().unwrap() = json!({"success":true,"data":{"id":"veg-1"}});
        let (_, veg_data, _, _) = mutation_cases().remove(2);
        s.mutate(AggregatorMutateRequest {
            action: AggregatorAction::CreateVegetablePrice,
            id: None,
            data: veg_data,
        })
        .await
        .unwrap();
        assert_eq!(s.inner.lock().await.disk_writes, before_mutate + 1);
        let _ = std::fs::remove_dir_all(dir);
    });
}
#[test]
fn gzip_bounded_decode_and_bomb_rejection() {
    use flate2::{write::GzEncoder, Compression};
    use std::io::Write;
    let payload = br#"{"ok":true,"msg":"hello gzip"}"#;
    let mut enc = GzEncoder::new(Vec::new(), Compression::default());
    enc.write_all(payload).unwrap();
    let compressed = enc.finish().unwrap();
    assert_eq!(decode_gzip(&compressed, 1024).unwrap(), payload);
    // Reject gzip payloads expanding past the byte cap (anti-zip-bomb).
    let mut big = GzEncoder::new(Vec::new(), Compression::best());
    big.write_all(&vec![b'A'; 4096]).unwrap();
    let bomb = big.finish().unwrap();
    assert!(decode_gzip(&bomb, 512).is_err());
}
#[test]
fn habitat_local_search_reuses_cached_dataset_without_network() {
    runtime(async {
        let (s, m) = fixture(None).await;
        *m.body.lock().unwrap() = json!({"data":{"items":[
            {"id":1,"item_name":"红色电话亭","author_name":"甲","catalog_category":"家具"},
            {"id":2,"item_name":"塔法花树种子","author_name":"乙","catalog_category":"种子"},
            {"id":3,"item_name":"蓝色电话亭","author_name":"丙","catalog_category":"家具"}
        ],"pagination":{"total":"3"}}});
        let base = AggregatorFetchRequest {
            habitat: Some(true),
            ..request(AggregatorEndpoint::ShopItems)
        };
        assert_eq!(s.fetch(base.clone()).await.unwrap().data["items"].as_array().unwrap().len(), 3);
        let searched = s
            .fetch(AggregatorFetchRequest {
                search: Some("电话亭".into()),
                ..base
            })
            .await
            .unwrap();
        assert_eq!(searched.source, "memory_cache");
        assert_eq!(searched.data["items"].as_array().unwrap().len(), 2);
        assert_eq!(searched.data["pagination"]["total"], 2);
        assert_eq!(m.calls.load(Ordering::Relaxed), 1);
    });
}
#[test]
fn local_icon_cache_single_flight_disk_hit_and_traversal_rejection() {
    runtime(async {
        let dir = std::env::temp_dir().join(format!(
            "aggregator-icon-test-{}-{}",
            std::process::id(),
            now_ms()
        ));
        let png = b"\x89PNG\r\n\x1a\nfake-png-payload".to_vec();
        let calls = Arc::new(AtomicUsize::new(0));
        let fail = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let release = Arc::new(tokio::sync::Notify::new());
        let gate = release.clone();
        let c2 = calls.clone();
        let f2 = fail.clone();
        let p2 = png.clone();
        let app = Router::new().fallback(any(move || {
            let gate = gate.clone();
            let c = c2.clone();
            let f = f2.clone();
            let p = p2.clone();
            async move {
                if c.fetch_add(1, Ordering::Relaxed) == 0 {
                    gate.notified().await;
                }
                if f.load(Ordering::Relaxed) {
                    return StatusCode::INTERNAL_SERVER_ERROR.into_response();
                }
                ([(axum::http::header::CONTENT_TYPE, "image/png")], p).into_response()
            }
        }));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap(); });
        let mut state = AggregatorState::new(Some(dir.clone())).unwrap();
        state.icon_origin = format!("http://{addr}/");
        state.client = reqwest::Client::builder().no_proxy().no_gzip().build().unwrap();
        let state = Arc::new(state);
        // Reject invalid / traversal / unknown icon names before any IO.
        for bad in ["", "../辣椒", "a/b", "CON", "不存在的物品名"] {
            assert!(state.get_icon(bad).await.is_err());
        }
        assert_eq!(calls.load(Ordering::Relaxed), 0);
        // 6 concurrent callers single-flight into 1 download and persist locally by name.
        let icons = futures_util::future::join_all((0..6).map(|_| state.get_icon("塔法花树种子")));
        tokio::pin!(icons);
        assert!(futures_util::poll!(&mut icons).is_pending());
        release.notify_one();
        for icon in icons.await {
            let icon = icon.unwrap();
            assert_eq!(icon.mime_type, "image/png");
            assert_eq!(icon.bytes, png);
        }
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert!(dir.join("icons").join("塔法花树种子.png").is_file());
        // Even when upstream icon server fails with 500, subsequent call hits local disk!
        fail.store(true, Ordering::Relaxed);
        let local_hit = state.get_icon("塔法花树种子").await.unwrap();
        assert_eq!(local_hit.bytes, png);
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        // A batch keeps what is there, fetches the rest, and gives up when nothing answers any more.
        let few: &'static [String] = Vec::leak(["塔法花树种子", "花野栖居舞台", "三角簇眉"].map(String::from).to_vec());
        assert_eq!(state.count_saved_icons(few).await, 1);
        assert_eq!(state.save_icons(few).await, Err(2));
        fail.store(false, Ordering::Relaxed);
        assert_eq!(state.save_icons(few).await, Ok(()));
        assert_eq!(state.count_saved_icons(few).await, 3);
        assert_eq!(calls.load(Ordering::Relaxed), 5);
        fail.store(true, Ordering::Relaxed);
        let many: &'static [String] = Vec::leak(icon_paths().keys().filter(|name| has_wiki_icon(name)).take(200).cloned().collect());
        assert!(state.save_icons(many).await.is_err());
        assert!(calls.load(Ordering::Relaxed) < 5 + 3 * ICON_FAILURES);
        // Icons that arrive but cannot be written are not saved: it gives up as well.
        fail.store(false, Ordering::Relaxed);
        let blocked = dir.join("blocked");
        std::fs::create_dir_all(&blocked).unwrap();
        std::fs::write(blocked.join("icons"), b"in the way").unwrap();
        let mut state = AggregatorState::new(Some(blocked)).unwrap();
        state.icon_origin = format!("http://{addr}/");
        state.client = reqwest::Client::builder().no_proxy().no_gzip().build().unwrap();
        let state = Arc::new(state);
        let before = calls.load(Ordering::Relaxed);
        assert_eq!(state.save_icons(many).await, Err(many.len()));
        assert!(calls.load(Ordering::Relaxed) - before < 3 * ICON_FAILURES);
        let _ = std::fs::remove_dir_all(dir);
    });
}

#[test]
fn startup_prunes_stale_cached_icons_across_legacy_and_manifest_updates() {
    let dir = std::env::temp_dir().join(format!("obsyc-agg-icon-prune-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let icons_dir = dir.join("icons");
    std::fs::create_dir_all(&icons_dir).unwrap();
    // 1. Pre-manifest upgrade: legacy wrong creature sprites are pruned while valid sprites stay.
    std::fs::write(icons_dir.join("鳄雀鳝.png"), b"old-gar").unwrap();
    std::fs::write(icons_dir.join("红纹鳜.png"), b"old-perch").unwrap();
    std::fs::write(icons_dir.join("塔法花树种子.png"), b"valid-seed").unwrap();
    let _ = AggregatorState::new(Some(dir.clone())).unwrap();
    assert!(!icons_dir.join("鳄雀鳝.png").exists());
    assert!(!icons_dir.join("红纹鳜.png").exists());
    assert!(icons_dir.join("塔法花树种子.png").is_file());
    assert!(icons_dir.join("manifest.json").is_file());

    // 2. Subsequent manifest diff: only entries whose mapped CDN path changed (with allowed image extension) are pruned.
    std::fs::write(icons_dir.join("鳕鱼.png"), b"old-cod").unwrap();
    std::fs::write(icons_dir.join("keep.txt"), b"do-not-delete").unwrap();
    let mut old_manifest = icon_paths().clone();
    old_manifest.insert("鳕鱼".into(), "6/60/old_cod_path_for_test.png".into());
    old_manifest.insert("keep".into(), "0/00/tampered.txt".into());
    std::fs::write(
        icons_dir.join("manifest.json"),
        serde_json::to_vec(&old_manifest).unwrap(),
    )
    .unwrap();
    let state = AggregatorState::new(Some(dir.clone())).unwrap();
    assert!(!icons_dir.join("鳕鱼.png").exists());
    assert!(icons_dir.join("keep.txt").is_file());
    assert!(icons_dir.join("塔法花树种子.png").is_file());
    assert!(state.icon_manifest_ready.load(Ordering::Acquire));
    assert_eq!(
        std::fs::read(icons_dir.join("manifest.json")).unwrap(),
        icon_manifest()
    );
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn concurrent_cold_start_icon_downloads_write_manifest_once_without_tmp_collision() {
    runtime(async {
        let png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR".to_vec();
        let dir = std::env::temp_dir().join(format!(
            "obsyc-agg-icon-cold-{}-{}",
            std::process::id(),
            now_ms()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let payload = png.clone();
        let app = Router::new().fallback(any(move || {
            let payload = payload.clone();
            async move { ([(axum::http::header::CONTENT_TYPE, "image/png")], payload).into_response() }
        }));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

        let mut state = AggregatorState::new(Some(dir.clone())).unwrap();
        assert!(!state.icon_manifest_ready.load(Ordering::Acquire));
        state.icon_origin = format!("http://{addr}/");
        state.client = reqwest::Client::builder().no_proxy().no_gzip().build().unwrap();
        let state = Arc::new(state);

        let names = ["鳄雀鳝", "红纹鳜", "鳕鱼", "鳇鱼"];
        let results = futures_util::future::join_all(names.iter().map(|n| state.get_icon(n))).await;
        for res in results {
            let icon = res.unwrap();
            assert_eq!(icon.mime_type, "image/png");
            assert_eq!(icon.bytes, png);
        }
        assert!(state.icon_manifest_ready.load(Ordering::Acquire));
        let icons_dir = dir.join("icons");
        assert_eq!(
            std::fs::read(icons_dir.join("manifest.json")).unwrap(),
            icon_manifest()
        );
        for entry in std::fs::read_dir(&icons_dir).unwrap() {
            let name = entry.unwrap().file_name().to_string_lossy().into_owned();
            assert!(!name.ends_with(".tmp"), "stray temp file left behind: {name}");
        }
        let _ = std::fs::remove_dir_all(dir);
    });
}

#[test]
fn shop_item_catalog_requires_keyword_and_stays_memory_only() {
    let empty = request(AggregatorEndpoint::ShopItemCatalog);
    assert!(normalize(&empty).is_err());

    let mut req = request(AggregatorEndpoint::ShopItemCatalog);
    req.search = Some("  贝雷帽  ".into());
    req.limit = Some(99);
    let normalized = normalize(&req).expect("catalog search should normalize");
    assert_eq!(normalized.endpoint.path(), "/api/shop/item-catalog/search");
    assert_eq!(normalized.query.get("q").map(String::as_str), Some("贝雷帽"));
    assert_eq!(normalized.query.get("limit").map(String::as_str), Some("20"));
    assert!(!normalized.query.contains_key("page"));
    assert_eq!(normalized.ttl, 300_000);

    let entry = CacheEntry {
        response: AggregatorFetchResponse {
            endpoint: AggregatorEndpoint::ShopItemCatalog,
            cache_key: normalized.key,
            source: "network_fresh".into(),
            stale: false,
            degraded_reason: None,
            fetched_at: 1,
            expires_at: 300_001,
            cooldown_until: 8_001,
            etag: None,
            upstream_status: Some(200),
            window_key: String::new(),
            data: json!({"items": [{"id": "1", "itemName": "棕色贝雷帽"}]}),
        },
        disk: false,
    };
    assert!(!persistable(&entry));
}

#[test]
fn gameta_source_enum_validation_and_normalization() {
    for valid in ["cn", "gameta_asia", "gameta_us", "gameta_eu", "gameta_cht"] {
        let parsed: AggregatorFetchRequest =
            serde_json::from_value(json!({"endpoint": "shop_items", "source": valid}))
                .expect("valid source must deserialize");
        assert_eq!(parsed.source.unwrap().as_str(), valid);
    }
    let omitted: AggregatorFetchRequest =
        serde_json::from_value(json!({"endpoint": "shop_items"})).unwrap();
    assert_eq!(omitted.source, None);
    let null_source: AggregatorFetchRequest =
        serde_json::from_value(json!({"endpoint": "shop_items", "source": null})).unwrap();
    assert_eq!(null_source.source, None);

    for invalid in ["", " ", " gameta_asia ", "gameta_asia ", "invalid", "CN"] {
        assert!(
            serde_json::from_value::<AggregatorFetchRequest>(
                json!({"endpoint": "shop_items", "source": invalid})
            )
            .is_err(),
            "invalid source {invalid:?} must be rejected"
        );
    }

    let req = AggregatorFetchRequest {
        endpoint: AggregatorEndpoint::VegetablePrices,
        source: Some(AggregatorSource::GametaAsia),
        search: Some("瓜".repeat(80)),
        limit: Some(1200),
        ..Default::default()
    };
    let normalized = normalize(&req).unwrap();
    assert!(normalized.key.starts_with("gameta_asia:vegetable_prices:"));
    assert_eq!(normalized.query["search"].chars().count(), 64);
    assert_eq!(normalized.limit, 1000);
    let cn = AggregatorFetchRequest { source: None, ..req };
    assert_eq!(normalize(&cn).unwrap().limit, 100);

    let entry = CacheEntry {
        response: AggregatorFetchResponse {
            endpoint: AggregatorEndpoint::ShopItems,
            cache_key: "gameta_asia:shop_items:{\"limit\":\"24\",\"page\":\"1\"}".into(),
            source: "network_fresh".into(),
            stale: false,
            degraded_reason: None,
            fetched_at: 1,
            expires_at: 120_001,
            cooldown_until: 8_001,
            etag: None,
            upstream_status: Some(200),
            window_key: String::new(),
            data: json!({"items": []}),
        },
        disk: false,
    };
    assert!(!persistable(&entry), "gameta entries must never persist to CN disk cache");
}

#[test]
fn gameta_extract_market_rows_filters_sorts_and_searches() {
    let market = json!({
        "planets": [
            {
                "id": "p1", "code": "AAAA1111", "planet": "Sun", "current": true,
                "greenmarket": { "open": true, "crops": [
                    { "item_id": 30220, "coin": 45, "pct": 180 },
                    { "item_id": 30215, "coin": 0, "pct": 0 }
                ]}
            },
            {
                "id": "p2", "code": "BBBB2222", "planet": "Moon", "current": true,
                "greenmarket": { "open": true, "crops": [
                    { "item_id": 30220, "coin": 32, "pct": 130 },
                    { "item_id": 120082, "coin": 22, "pct": -10 }
                ]}
            },
            {
                "id": "p3", "code": "CCCC3333", "planet": "Closed", "current": true,
                "greenmarket": { "open": false, "crops": [{ "item_id": 30220, "coin": 48, "pct": 200 }] }
            },
            {
                "id": "p4", "code": "DDDD4444", "planet": "Stale", "current": false,
                "greenmarket": { "open": true, "crops": [{ "item_id": 30220, "coin": 48, "pct": 200 }] }
            }
        ]
    });

    let (crops, desc_rows) = gameta::extract_market_rows(&market, "", "", false);
    assert_eq!(crops, vec!["番茄".to_string(), "辣椒".to_string()]);
    assert_eq!(desc_rows.len(), 2);
    assert_eq!(desc_rows[0]["star_code"], "AAAA1111");
    assert_eq!(desc_rows[0]["price"], 45);
    assert!(desc_rows[0].get("notes").is_none());
    assert_eq!(desc_rows[1]["star_code"], "BBBB2222");

    let (_, asc_rows) = gameta::extract_market_rows(&market, "番茄", "", true);
    assert_eq!(asc_rows.len(), 2);
    assert_eq!(asc_rows[0]["star_code"], "BBBB2222");
    assert_eq!(asc_rows[1]["star_code"], "AAAA1111");

    let (_, multi_search) = gameta::extract_market_rows(&market, "", "不存在|辣椒", false);
    assert_eq!(multi_search.len(), 1);
    assert_eq!(multi_search[0]["star_code"], "BBBB2222");
    let crops: Value = serde_json::from_str(multi_search[0]["crops_data"].as_str().unwrap()).unwrap();
    assert_eq!(crops, json!([
        { "crop": "番茄", "price": 32, "pct": 130 },
        { "crop": "辣椒", "price": 22, "pct": -10 }
    ]));

    let (_, pepper_only) = gameta::extract_market_rows(&market, "辣椒", "", false);
    assert_eq!(pepper_only.len(), 1);
    let filtered: Value = serde_json::from_str(pepper_only[0]["crops_data"].as_str().unwrap()).unwrap();
    assert_eq!(filtered, json!([crops[1]]));
}

#[test]
fn gameta_glenn_search_prioritizes_exact_match_and_id_over_substrings() {
    // 30161 = "苹果"; 30225/50193/50260/50261/61366 all contain "苹果" as a substring
    // and intentionally have smaller planet counts (`n`) than 30161.
    let items = vec![
        json!({"id": 30225, "price": 100, "n": 1}),
        json!({"id": 50193, "price": 100, "n": 2}),
        json!({"id": 50260, "price": 100, "n": 3}),
        json!({"id": 50261, "price": 100, "n": 4}),
        json!({"id": 61366, "price": 100, "n": 5}),
        json!({"id": 30161, "price": 120, "n": 99}),
    ];
    let ranked = gameta::match_glenn_catalog_items(&items, "苹果");
    assert_eq!(ranked.len(), 6);
    assert_eq!(
        ranked[0].0, 30161,
        "exact name match must sort first ahead of rarer substring matches"
    );

    let by_id = gameta::match_glenn_catalog_items(&items, "#30161");
    assert_eq!(by_id.len(), 1);
    assert_eq!(by_id[0].0, 30161);
}

#[test]
fn gameta_consignment_handles_sold_false_and_wanted_maps_dough_and_extras() {
    let raw_listings = json!({
        "listings": [
            {"id": "1", "item": 30220, "code": "AA11BB22", "name": "Alice", "n": 3, "price": 500, "sold": null, "added": "2026-12-16T01:00:00Z"},
            {"id": "2", "item": 30215, "code": "CC33DD44", "planet": "WheatStar", "n": 5, "price": 200, "sold": false, "checked": "2026-12-16T02:00:00Z"},
            {"id": "3", "item": 30220, "code": "EE55FF66", "name": "SoldBool", "sold": true},
            {"id": "4", "item": 30220, "code": "GG77HH88", "name": "SoldTs", "sold": "2026-12-16T03:00:00Z"}
        ]
    });
    let listings = gameta::extract_consignment_rows(&raw_listings, "");
    assert_eq!(listings.len(), 2);
    assert_eq!(listings[0]["id"], "rack-1");
    assert_eq!(listings[1]["id"], "rack-2");
    assert_eq!(listings[1]["author_name"], "WheatStar");

    // Multi-slot listings from the same planet share `id` on gameta.gg; each slot must get a unique record ID.
    let multi_slot = json!({
        "listings": [
            {"id": "planetA", "slot": 0, "item": 30220, "code": "ASIA-AAA11111", "name": "Hana", "n": 5, "price": 36},
            {"id": "planetA", "slot": 1, "item": 30215, "code": "ASIA-AAA11111", "name": "Hana", "n": 5, "price": 36},
            {"id": "planetA", "slot": 1, "item": 30136, "code": "ASIA-AAA11111", "name": "Hana", "n": 2, "price": 30}
        ]
    });
    let slotted = gameta::extract_consignment_rows(&multi_slot, "");
    assert_eq!(slotted.len(), 3);
    assert_eq!(slotted[0]["id"], "rack-planetA-s0");
    assert_eq!(slotted[1]["id"], "rack-planetA-s1");
    assert_eq!(slotted[2]["id"], "rack-planetA-s1-2");

    let raw_requests = json!({
        "requests": [
            {
                "id": "w1", "uid": "123456789", "name": "Bob", "at": "2026-12-16T04:00:00Z",
                "want": [[30220, 4], [30215, 2]],
                "give": {"kind": "dough", "n": 800}
            },
            {
                "id": "w2", "uid": "987654321", "name": "", "at": "2026-12-16T05:00:00Z",
                "want": [[120082, 1]],
                "give": {"kind": "item", "n": 1}
            }
        ]
    });
    let wanted = gameta::extract_wanted_rows(&raw_requests, "");
    assert_eq!(wanted.len(), 2);
    assert_eq!(wanted[0]["item_name"], "番茄");
    assert_eq!(wanted[0]["item_count"], 4);
    assert_eq!(wanted[0]["price"], 800);
    assert_eq!(wanted[0]["notes"], "小麦 ×2");
    assert_eq!(wanted[1]["author_name"], "987654321");
    assert!(wanted[1]["price"].is_null());
}

#[derive(Default)]
struct GametaMock {
    calls: StdMutex<Vec<String>>,
    glenn_item_status: AtomicU16,
    market_status: AtomicU16,
}

async fn gameta_mock_fixture() -> (Arc<AggregatorState>, Arc<GametaMock>) {
    let mock = Arc::new(GametaMock {
        glenn_item_status: AtomicU16::new(200),
        market_status: AtomicU16::new(200),
        ..GametaMock::default()
    });
    let state_mock = mock.clone();
    let app = Router::new().fallback(any(
        move |uri: axum::http::Uri| {
            let m = state_mock.clone();
            async move {
                let full = uri.to_string();
                m.calls.lock().unwrap().push(full.clone());
                let path = uri.path();
                let query = uri.query().unwrap_or("");
                if path == "/api/shop/shop/items" {
                    return Json(json!({
                        "items": [{"item_name": "小麦种子", "codes": []}],
                        "grouped": true,
                        "pagination": {"total": 1, "page": 1, "limit": 100}
                    })).into_response();
                }
                if path == "/petit-planet/api/planets/glenn" {
                    return Json(json!({
                        "items": [
                            {"id": 30225, "price": 100, "n": 1},
                            {"id": 50193, "price": 100, "n": 2},
                            {"id": 50260, "price": 100, "n": 3},
                            {"id": 50261, "price": 100, "n": 4},
                            {"id": 61366, "price": 100, "n": 5},
                            {"id": 30161, "price": 120, "n": 99}
                        ]
                    }))
                    .into_response();
                }
                if path == "/petit-planet/api/planets/glenn/item" {
                    let st = m.glenn_item_status.load(Ordering::Relaxed);
                    if st != 200 {
                        return StatusCode::from_u16(st).unwrap().into_response();
                    }
                    let id = query
                        .split('&')
                        .find_map(|kv| kv.strip_prefix("id="))
                        .unwrap_or("0");
                    if id == "50260" {
                        let sellers: Vec<_> = (0..68)
                            .map(|i| json!({"id": i, "code": format!("CD{i:06}")}))
                            .collect();
                        return Json(json!({"sellers": sellers})).into_response();
                    }
                    return Json(json!({
                        "sellers": [{"id": format!("s-{id}"), "code": format!("CD{id}AA"), "price": 125}]
                    }))
                    .into_response();
                }
                if path == "/petit-planet/api/planets/market" {
                    let st = m.market_status.load(Ordering::Relaxed);
                    if st != 200 {
                        return StatusCode::from_u16(st).unwrap().into_response();
                    }
                    return Json(json!({
                        "planets": [{
                            "id": "m1", "code": "MK12AB34", "planet": "Harvest", "current": true,
                            "greenmarket": {"open": true, "crops": [{"item_id": 30220, "coin": 44, "pct": 183}]}
                        }]
                    }))
                    .into_response();
                }
                StatusCode::NOT_FOUND.into_response()
            }
        },
    ));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let origin = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    let mut s = AggregatorState::new(None).unwrap();
    s.origin = origin.clone();
    s.gameta_origin = origin;
    s.client = reqwest::Client::builder()
        .no_proxy()
        .no_gzip()
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .unwrap();
    s.clock.store(
        window_start_ms(AggregatorEndpoint::ShopItems, now_ms()) + 3_600_000,
        Ordering::Relaxed,
    );
    (Arc::new(s), mock)
}

#[test]
fn switching_shop_regions_reuses_each_regions_cache() {
    use AggregatorSource::{Cn, GametaAsia, GametaUs};
    runtime(async {
        let (s, mock) = gameta_mock_fixture().await;
        for (source, expected) in [
            (Cn, "network_fresh"),
            (GametaUs, "network_fresh"),
            (Cn, "memory_cache"),
            (GametaAsia, "network_fresh"),
            (GametaUs, "memory_cache"),
            (GametaAsia, "memory_cache"),
        ] {
            let response = s
                .fetch(AggregatorFetchRequest {
                    endpoint: AggregatorEndpoint::ShopItems,
                    source: Some(source),
                    shop: (source == Cn).then_some(ShopQuery::Products { filters: Default::default() }),
                    limit: Some(if source == Cn { 100 } else { 1000 }),
                    ..Default::default()
                })
                .await
                .unwrap();
            assert_eq!(response.source, expected, "{source:?}");
            advance(&s, 10_000);
        }
        assert_eq!(mock.calls.lock().unwrap().len(), 3);
    });
}

#[test]
fn cn_shop_reset_preserves_in_flight_us_results() {
    runtime(async {
        let (s, _) = gameta_mock_fixture().await;
        let boundary = DateTime::parse_from_rfc3339("2026-12-08T22:00:00Z")
            .unwrap()
            .timestamp_millis();
        s.clock.store(boundary - 1, Ordering::Relaxed);
        let permits = s.upstream_semaphore.acquire_many(2).await.unwrap();
        let mut req = request(AggregatorEndpoint::ShopItems);
        req.source = Some(AggregatorSource::GametaUs);
        let host = s.clone();
        let first = req.clone();
        let task = tokio::spawn(async move { host.fetch(first).await });
        tokio::time::timeout(Duration::from_secs(5), async {
            while s.inner.lock().await.gameta_raw_flights.is_empty() {
                tokio::task::yield_now().await;
            }
        }).await.unwrap();
        s.clock.store(boundary, Ordering::Relaxed);
        s.status().await;
        drop(permits);
        let result = task.await.unwrap().unwrap();
        assert_eq!(s.fetch(req.clone()).await.unwrap().source, "memory_cache");
        // 06:00 US server time starts a new day for both the page and raw cache.
        s.clock.store(boundary + 13 * 3_600_000, Ordering::Relaxed);
        let fresh = s.fetch(req).await.unwrap();
        assert_ne!(fresh.window_key, result.window_key);
        assert_eq!(fresh.source, "network_fresh");
    });
}

#[test]
fn snapshot_skips_seller_offsets_even_on_the_first_page() {
    runtime(async {
        let (s, _) = fixture(None).await;
        let mut req = request(AggregatorEndpoint::ShopItems);
        req.shop = Some(ShopQuery::Products { filters: Default::default() });
        let products = s.fetch(req.clone()).await.unwrap();
        assert!(persistable(&CacheEntry { response: products, disk: false }));
        for offset in [0, 12] {
            req.shop = Some(ShopQuery::Sellers { name: "apple".into(), offset });
            let sellers = s.fetch(req.clone()).await.unwrap();
            assert!(!persistable(&CacheEntry { response: sellers, disk: false }));
        }
    });
}

#[test]
fn gameta_state_cache_cooldown_dedup_clear_and_stats() {
    runtime(async {
        let (s, mock) = gameta_mock_fixture().await;
        let t0 = s.now();

        // Page 1 fetches from upstream once and sets cooldown = t0 + COOLDOWN.
        let p1 = s
            .fetch(AggregatorFetchRequest {
                endpoint: AggregatorEndpoint::ShopItems,
                source: Some(AggregatorSource::GametaAsia),
                page: Some(1),
                limit: Some(2),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(p1.source, "network_fresh");
        assert_eq!(p1.fetched_at, t0);
        assert_eq!(p1.cooldown_until, t0 + COOLDOWN);
        assert_eq!(p1.data["items"].as_array().unwrap().len(), 2);
        assert_eq!(p1.data["pagination"]["total"], 6);

        // Advance past cooldown (10s) and switch to page 2: must hit raw cache,
        // keep original fetched_at/cooldown_until (not re-lock refresh for 8s!),
        // and update status counters.
        advance(&s, 10_000);
        let p2 = s
            .fetch(AggregatorFetchRequest {
                endpoint: AggregatorEndpoint::ShopItems,
                source: Some(AggregatorSource::GametaAsia),
                page: Some(2),
                limit: Some(2),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(p2.source, "memory_cache");
        assert_eq!(p2.fetched_at, t0);
        assert_eq!(p2.cooldown_until, t0 + COOLDOWN);
        let status = s.status().await;
        assert_eq!(status.total_upstream_requests, 1);
        assert_eq!(status.total_cache_hits, 1);

        // Concurrent VegetablePreset + VegetablePrices share a single raw /market request.
        let (preset, prices) = tokio::join!(
            s.fetch(AggregatorFetchRequest {
                endpoint: AggregatorEndpoint::VegetablePreset,
                source: Some(AggregatorSource::GametaAsia),
                ..Default::default()
            }),
            s.fetch(AggregatorFetchRequest {
                endpoint: AggregatorEndpoint::VegetablePrices,
                source: Some(AggregatorSource::GametaAsia),
                ..Default::default()
            })
        );
        assert_eq!(preset.unwrap().data["crops"], json!(["番茄"]));
        assert_eq!(prices.unwrap().data["items"].as_array().unwrap().len(), 1);
        let market_calls = mock
            .calls
            .lock()
            .unwrap()
            .iter()
            .filter(|u| u.starts_with("/petit-planet/api/planets/market"))
            .count();
        assert_eq!(market_calls, 1, "concurrent preset+prices must deduplicate raw market fetch");

        // Endpoint-scoped clear(Some("shop_items")) must clear Glenn cache without clearing Market.
        s.clear(Some("shop_items".into())).await.unwrap();
        let after_clear_shop = s
            .fetch(AggregatorFetchRequest {
                endpoint: AggregatorEndpoint::ShopItems,
                source: Some(AggregatorSource::GametaAsia),
                page: Some(1),
                limit: Some(2),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(after_clear_shop.source, "network_fresh");
        let after_clear_market = s
            .fetch(AggregatorFetchRequest {
                endpoint: AggregatorEndpoint::VegetablePrices,
                source: Some(AggregatorSource::GametaAsia),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(after_clear_market.source, "memory_cache");
    });
}

#[test]
fn gameta_glenn_item_pages_include_sellers_beyond_the_search_preview() {
    runtime(async {
        let (s, _mock) = gameta_mock_fixture().await;
        let page = s
            .fetch(AggregatorFetchRequest {
                endpoint: AggregatorEndpoint::ShopItems,
                source: Some(AggregatorSource::GametaAsia),
                search: Some("#50260".into()),
                page: Some(2),
                limit: Some(50),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(page.data["pagination"]["total"], 68);
        assert_eq!(page.data["items"][17]["star_code"], "CD000067");
    });
}

#[test]
fn gameta_glenn_search_exact_match_error_propagation_and_stale_fallback() {
    runtime(async {
        let (s, mock) = gameta_mock_fixture().await;

        // Exact match 30161 ("苹果") must be fetched even with 5 rarer substring matches.
        let ok = s
            .fetch(AggregatorFetchRequest {
                endpoint: AggregatorEndpoint::ShopItems,
                source: Some(AggregatorSource::GametaAsia),
                search: Some("苹果".into()),
                ..Default::default()
            })
            .await
            .unwrap();
        let items = ok.data["items"].as_array().unwrap();
        assert!(
            items.iter().any(|item| item["id"] == "glenn-30161-s-30161"),
            "exact-matched item 30161 must not be truncated out of top 4 seller lookups"
        );

        // If all /planets/glenn/item calls fail on a fresh search, propagate the error instead of 200 empty.
        s.clear(None).await.unwrap();
        mock.glenn_item_status.store(503, Ordering::Relaxed);
        let err = s
            .fetch(AggregatorFetchRequest {
                endpoint: AggregatorEndpoint::ShopItems,
                source: Some(AggregatorSource::GametaAsia),
                search: Some("苹果".into()),
                ..Default::default()
            })
            .await
            .unwrap_err();
        assert_eq!(err.code, "UPSTREAM_UNAVAILABLE");

        // Stale fallback + backoff on /planets/market after TTL expires and upstream returns 503.
        s.clear(None).await.unwrap();
        // Reset backoff by advancing past backoff window.
        advance(&s, 60_000);
        let fresh = s
            .fetch(AggregatorFetchRequest {
                endpoint: AggregatorEndpoint::VegetablePrices,
                source: Some(AggregatorSource::GametaAsia),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(fresh.source, "network_fresh");
        advance(&s, 100_000);
        mock.market_status.store(503, Ordering::Relaxed);
        let stale = s
            .fetch(AggregatorFetchRequest {
                endpoint: AggregatorEndpoint::VegetablePrices,
                source: Some(AggregatorSource::GametaAsia),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(stale.source, "stale_fallback");
        assert!(stale.stale);
        assert!(s.status().await.backoff_until.is_some());
    });
}

#[test]
fn cn_and_gameta_backoff_are_isolated() {
    runtime(async {
        let (cn_state, cn_mock) = fixture(None).await;
        let (gameta_state, gameta_mock) = gameta_mock_fixture().await;
        // Share a single AggregatorState pointing at both mock CN and mock gameta origins.
        let mut combined = AggregatorState::new(None).unwrap();
        combined.origin = cn_state.origin.clone();
        combined.gameta_origin = gameta_state.gameta_origin.clone();
        combined.client = reqwest::Client::builder()
            .no_proxy()
            .no_gzip()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .unwrap();
        combined.clock.store(
            window_start_ms(AggregatorEndpoint::VegetablePrices, now_ms()) + 3_600_000,
            Ordering::Relaxed,
        );
        let state = Arc::new(combined);

        // 1. Gameta 503 enters gameta backoff, but CN must remain immediately usable
        //    and CN success must NOT clear gameta's active backoff.
        gameta_mock.market_status.store(503, Ordering::Relaxed);
        let gm_err = state
            .fetch(AggregatorFetchRequest {
                endpoint: AggregatorEndpoint::VegetablePrices,
                source: Some(AggregatorSource::GametaAsia),
                ..Default::default()
            })
            .await
            .unwrap_err();
        assert_eq!(gm_err.code, "UPSTREAM_UNAVAILABLE");

        let cn_ok = state
            .fetch(AggregatorFetchRequest {
                endpoint: AggregatorEndpoint::VegetablePrices,
                source: Some(AggregatorSource::Cn),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(cn_ok.source, "network_fresh");
        assert_eq!(cn_mock.calls.load(Ordering::Relaxed), 1);
        let gm_calls_before = gameta_mock.calls.lock().unwrap().len();
        assert!(state
            .fetch(AggregatorFetchRequest {
                endpoint: AggregatorEndpoint::VegetablePrices,
                source: Some(AggregatorSource::GametaAsia),
                ..Default::default()
            })
            .await
            .is_err());
        assert_eq!(
            gameta_mock.calls.lock().unwrap().len(),
            gm_calls_before,
            "CN success must not wipe gameta's backoff window"
        );

        // 2. Advance past gameta backoff, break CN with 503, and verify gameta still succeeds
        //    without clearing CN's active backoff.
        advance(&state, 60_000);
        gameta_mock.market_status.store(200, Ordering::Relaxed);
        cn_mock.status.store(503, Ordering::Relaxed);
        let cn_err = state
            .fetch(AggregatorFetchRequest {
                endpoint: AggregatorEndpoint::ConsignmentItems,
                source: Some(AggregatorSource::Cn),
                ..Default::default()
            })
            .await
            .unwrap_err();
        assert_eq!(cn_err.code, "UPSTREAM_UNAVAILABLE");

        let gm_ok = state
            .fetch(AggregatorFetchRequest {
                endpoint: AggregatorEndpoint::VegetablePrices,
                source: Some(AggregatorSource::GametaAsia),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(gm_ok.source, "network_fresh");

        let cn_calls_before = cn_mock.calls.load(Ordering::Relaxed);
        assert!(state
            .fetch(AggregatorFetchRequest {
                endpoint: AggregatorEndpoint::WantedItems,
                source: Some(AggregatorSource::Cn),
                ..Default::default()
            })
            .await
            .is_err());
        assert_eq!(
            cn_mock.calls.load(Ordering::Relaxed),
            cn_calls_before,
            "gameta success must not wipe CN's backoff window"
        );
    });
}

#[test]
fn gameta_shop_item_catalog_searches_embedded_names_without_network() {
    runtime(async {
        let (s, mock) = gameta_mock_fixture().await;
        let res = s
            .fetch(AggregatorFetchRequest {
                endpoint: AggregatorEndpoint::ShopItemCatalog,
                source: Some(AggregatorSource::GametaAsia),
                search: Some("苹果".into()),
                limit: Some(5),
                ..Default::default()
            })
            .await
            .unwrap();
        let items = res.data["items"].as_array().unwrap();
        assert!(!items.is_empty());
        assert!(items.len() <= 5);
        assert_eq!(items[0]["itemName"], "苹果");
        assert_eq!(items[0]["id"], "30161");
        assert!(
            mock.calls.lock().unwrap().is_empty(),
            "gameta catalog autocomplete must use embedded names with zero network calls"
        );
    });
}

#[test]
fn shop_products_and_sellers_share_reset_and_invalidation_but_not_cached_pages() {
    let mut r = request(AggregatorEndpoint::ShopItems);
    let raw = normalize(&r).unwrap();
    r.limit = Some(1000);
    r.shop = Some(ShopQuery::Products { filters: Default::default() });
    let products = normalize(&r).unwrap();
    assert_eq!(products.query["groupBy"], "item");
    assert_eq!(products.query["limit"], "100");
    assert_ne!(raw.key, products.key);
    r.shop = Some(ShopQuery::Products { filters: [("cat".into(), "家具".into())].into() });
    let filtered = normalize(&r).unwrap();
    assert_eq!(filtered.query["cat"], "家具");
    assert_ne!(filtered.key, products.key);
    r.shop = Some(ShopQuery::Products { filters: [("limit".into(), "500".into())].into() });
    assert!(normalize(&r).is_err());
    r.shop = Some(ShopQuery::Sellers { name: "灌木围栏".into(), offset: 12 });
    r.limit = Some(20);
    let sellers = normalize(&r).unwrap();
    assert_eq!(sellers.path, "/api/shop/shop/items/star-codes");
    assert_eq!(sellers.query["offset"], "12");
    assert_eq!(sellers.query["name"], "灌木围栏");
    assert!(!sellers.query.contains_key("page"));
    assert_ne!(products.key, sellers.key);
    let mut deep = r.clone();
    deep.shop = Some(ShopQuery::Sellers { name: "apple".into(), offset: u32::MAX });
    assert!(normalize(&deep).is_err());
    r.source = Some(AggregatorSource::GametaUs);
    assert!(normalize(&r).is_err());
}

#[test]
fn queued_mutate_authorized_aborts_after_revocation_without_upstream_call() {
    runtime(async {
        let (s, m) = fixture(None).await;
        let p1 = s.upstream_semaphore.acquire().await.unwrap();
        let p2 = s.upstream_semaphore.acquire().await.unwrap();
        let allowed = Arc::new(std::sync::atomic::AtomicBool::new(true));
        let started = Arc::new(tokio::sync::Notify::new());

        let s_task = Arc::clone(&s);
        let allowed_task = Arc::clone(&allowed);
        let started_task = Arc::clone(&started);
        let handle = tokio::spawn(async move {
            started_task.notify_one();
            s_task
                .mutate_authorized(
                    AggregatorMutateRequest {
                        action: AggregatorAction::TrackShopHotKeyword,
                        id: None,
                        data: json!({"keyword": "apple", "type": "search"}),
                    },
                    move || allowed_task.load(Ordering::SeqCst),
                )
                .await
        });

        started.notified().await;
        tokio::task::yield_now().await;
        allowed.store(false, Ordering::SeqCst);
        drop((p1, p2));

        let err = handle.await.unwrap().unwrap_err();
        assert_eq!(err.code, "INVALID_REQUEST");
        assert!(err.message.contains("expired"));
        assert_eq!(m.calls.load(Ordering::Relaxed), 0);
    });
}

#[tokio::test]
async fn disconnected_market_does_not_expose_request_parameters() {
    let socket = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let address = socket.local_addr().unwrap();
    drop(socket);
    let failure = reqwest::Client::builder().no_proxy().build().unwrap()
        .get(format!("http://{address}/?search=private"))
        .send().await.unwrap_err();
    let error = AggregatorError::transport(failure);
    assert_eq!(error.code, "UPSTREAM_UNAVAILABLE");
    assert_eq!(error.message, "NETWORK_REFUSED");
}

#[test]
fn server_windows_follow_each_regions_reset() {
    let time = DateTime::parse_from_rfc3339("2026-12-08T11:00:00Z").unwrap().timestamp_millis();
    let us = AggregatorSource::GametaUs;
    let eu = AggregatorSource::GametaEu;
    assert_eq!(market_window(us, AggregatorEndpoint::ShopItems, time - 1), "2026-12-07");
    assert_eq!(market_window(us, AggregatorEndpoint::ShopItems, time), "2026-12-08");
    assert_eq!(market_window(us, AggregatorEndpoint::VegetablePrices, time), "2026-12-07#20");
    assert_eq!(market_window(eu, AggregatorEndpoint::VegetablePrices, time), "2026-12-08#12");
}

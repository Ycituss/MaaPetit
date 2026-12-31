use super::*;
use obsyc_aggregator::{
    AggregatorAction::{self, *},
    AggregatorFetchRequest, AggregatorFetchResponse, AggregatorMutateRequest,
    AggregatorMutateResponse, AggregatorState,
};
use serde_json::Value;

impl Records {
    fn resolve(
        &self,
        endpoint: AggregatorEndpoint,
        id: Option<&str>,
        handle: &str,
    ) -> Result<String, AggregatorError> {
        self.secrets
            .owners
            .get(endpoint.name())
            .and_then(|g| {
                g.tokens.iter().find(|(key, token)| {
                    id.is_none_or(|v| v == key.as_str())
                        && self.handles.get(*token).is_some_and(|v| v == handle)
                })
            })
            .map(|(_, t)| t.clone())
            .ok_or_else(|| error(UNAVAILABLE))
    }

    fn authorize(&self, request: &mut AggregatorMutateRequest) -> Result<(), AggregatorError> {
        let client = self
            .secrets
            .client_token
            .as_ref()
            .ok_or_else(|| error(UNAVAILABLE))?;
        for key in ["clientToken", "authorClientToken", "likerToken"] {
            if let Some(field) = request.data.get_mut(key) {
                if field
                    .as_str()
                    .is_none_or(|v| self.handles.get(client).is_none_or(|h| h != v))
                {
                    return Err(error(UNAVAILABLE));
                }
                *field = Value::String(client.clone());
            }
        }
        if let Some(field) = request.data.get_mut("ownerToken") {
            let id = request.id.as_deref().ok_or_else(|| error(UNAVAILABLE))?;
            *field = Value::String(self.resolve(
                channel(request.action),
                Some(id),
                field.as_str().unwrap_or(""),
            )?);
        }
        Ok(())
    }
}

fn channel(action: AggregatorAction) -> AggregatorEndpoint {
    match action {
        CreateShopItemsBatch | CloseShopItem | TrackShopHotKeyword => ShopItems,
        CreateVegetablePrice | DeleteVegetablePrice => VegetablePrices,
        CreateFeaturedFlowers => FeaturedFlowers,
        CreateConsignmentItemsBatch | DeleteConsignmentItem | MarkConsignmentSoldOut => {
            ConsignmentItems
        }
        CreateWantedItem | CloseWantedItem | ClaimWantedOffer | WithdrawWantedOffer
        | OfferWantedHelp => WantedItems,
        LikeItem => ShopItems,
    }
}

pub async fn fetch(
    host: &std::sync::Arc<AggregatorState>,
    source: &str,
    mut request: AggregatorFetchRequest,
) -> Result<AggregatorFetchResponse, AggregatorError> {
    if request.owner_token.is_some() || request.owner_tokens.is_some() {
        if !matches!(
            request.source,
            None | Some(obsyc_aggregator::AggregatorSource::Cn)
        ) {
            return Err(error(UNAVAILABLE));
        }
        transaction(source, |records| {
            if let Some(token) = &mut request.owner_token {
                let id = request.id.as_deref().ok_or_else(|| error(UNAVAILABLE))?;
                *token = records.resolve(WantedItems, Some(id), token)?;
            }
            if let Some(groups) = &mut request.owner_tokens {
                for (endpoint, group) in [
                    (ShopItems, &mut groups.shop),
                    (VegetablePrices, &mut groups.tickets),
                    (FeaturedFlowers, &mut groups.featured_flowers),
                    (WantedItems, &mut groups.wanted),
                    (ConsignmentItems, &mut groups.consignment),
                ] {
                    if group.len() > 200 {
                        return Err(error(UNAVAILABLE));
                    }
                    for token in group {
                        *token = records.resolve(endpoint, None, token)?;
                    }
                }
            }
            Ok(())
        })?;
    }
    host.fetch(request).await
}

fn strip(value: &mut Value) {
    match value {
        Value::Array(values) => values.iter_mut().for_each(strip),
        Value::Object(map) => {
            map.remove("ownerToken");
            map.values_mut().for_each(strip);
        }
        _ => {}
    }
}

// Accept the same receipt shapes as the page. Remove even unrecognized nested owner fields.
fn collect(value: &mut Value, shared: Option<&str>, tokens: &mut Tokens) {
    match value {
        Value::Array(list) => {
            for child in list {
                collect(child, shared, tokens)
            }
        }
        Value::Object(map) => {
            let token = map.remove("ownerToken");
            let own = token.as_ref().and_then(Value::as_str).or(shared);
            if let (Some(id), Some(t)) = (map.get("id"), own) {
                let key = id
                    .as_str()
                    .map(str::to_owned)
                    .unwrap_or_else(|| id.to_string());
                if valid_id(&key) && valid_token(t) {
                    tokens.insert(key, t.into());
                }
            }
            for (key, child) in map {
                let inherited = if matches!(key.as_str(), "item" | "items" | "created" | "ticket") {
                    own
                } else {
                    None
                };
                if matches!(key.as_str(), "item" | "items" | "created" | "ticket") {
                    collect(child, inherited, tokens);
                } else {
                    strip(child);
                }
            }
        }
        _ => {}
    }
}

fn attach(value: &mut Value, group: &Group) {
    match value {
        Value::Array(list) => {
            for child in list {
                attach(child, group)
            }
        }
        Value::Object(map) => {
            if let Some(id) = map.get("id") {
                let key = id
                    .as_str()
                    .map(str::to_owned)
                    .unwrap_or_else(|| id.to_string());
                if let Some(token) = group.tokens.get(&key) {
                    map.insert("ownerToken".into(), Value::String(token.clone()));
                }
            }
            for child in map.values_mut() {
                attach(child, group)
            }
        }
        _ => {}
    }
}

struct AuthCheck<A> {
    authorized: A,
    endpoint: AggregatorEndpoint,
    window: String,
}

impl<A: FnOnce() -> bool> AuthCheck<A> {
    fn check(self) -> bool {
        (self.authorized)() && publication_window(self.endpoint) == self.window
    }
}

async fn mutate_with<A, F, Fut>(
    root: &std::path::Path,
    source: &str,
    mut request: AggregatorMutateRequest,
    authorized: A,
    execute: F,
) -> Result<AggregatorMutateResponse, AggregatorError>
where
    A: FnOnce() -> bool,
    F: FnOnce(AggregatorMutateRequest, AuthCheck<A>) -> Fut,
    Fut: std::future::Future<Output = Result<AggregatorMutateResponse, AggregatorError>>,
{
    let endpoint = channel(request.action);
    let window = publication_window(endpoint);
    let id = request.id.clone();
    transaction_in(root, source, |records| records.authorize(&mut request))?;
    let expected = request
        .data
        .get("itemNames")
        .or_else(|| request.data.get("items"))
        .and_then(Value::as_array)
        .map_or(1, Vec::len);
    let auth = AuthCheck {
        authorized,
        endpoint,
        window: window.clone(),
    };
    let mut result = execute(request, auth).await?;
    let mut received = Tokens::new();
    collect(
        &mut result.data,
        result.owner_token.take().as_deref(),
        &mut received,
    );
    let remove = matches!(
        result.action,
        CloseShopItem | DeleteVegetablePrice | DeleteConsignmentItem | CloseWantedItem
    );
    let create = matches!(
        result.action,
        CreateShopItemsBatch
            | CreateVegetablePrice
            | CreateFeaturedFlowers
            | CreateConsignmentItemsBatch
            | CreateWantedItem
    );
    if !remove && !create {
        return Ok(result);
    }
    let incomplete = create && received.len() != expected;
    if create && received.is_empty() {
        return Err(error(ACCEPTED));
    }
    transaction_in(root, source, |records| {
        if records.active(endpoint).window_key != window {
            return Err(error(ACCEPTED));
        }
        if remove {
            let key = id.ok_or_else(|| error(ACCEPTED))?;
            records.removed.insert(format!("{}/{key}", endpoint.name()));
            records.active(endpoint).tokens.remove(&key);
        }
        for (key, token) in received {
            if !records
                .removed
                .contains(&format!("{}/{key}", endpoint.name()))
            {
                records.active(endpoint).tokens.insert(key, token);
            }
        }
        let snapshot = records.snapshot();
        if create {
            attach(&mut result.data, &snapshot.owners[endpoint.name()]);
        }
        Ok(())
    })
    .map_err(|_| error(ACCEPTED))?;
    if incomplete {
        return Err(error(ACCEPTED));
    }
    Ok(result)
}

pub async fn mutate(
    host: &AggregatorState,
    source: &str,
    request: AggregatorMutateRequest,
    authorized: impl FnOnce() -> bool,
) -> Result<AggregatorMutateResponse, AggregatorError> {
    if request.action == TrackShopHotKeyword {
        return host.mutate_authorized(request, authorized).await;
    }
    let root = obsyc_storage::get_app_data_dir().map_err(|_| error(UNAVAILABLE))?;
    mutate_with(&root, source, request, authorized, |req, auth| async move {
        host.mutate_authorized(req, move || auth.check()).await
    })
    .await
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn scoped_handles_survive_retry_but_cannot_restore_deleted_posts() {
        let mut r = Records::default();
        let legacy = || {
            serde_json::from_value(json!({"clientToken":"fake-client","owners":{
                "wanted_items":{"windowKey":"","tokens":{"a":"fake-owner","b":"fake-owner"}}
            }}))
            .unwrap()
        };
        r.import(legacy()).unwrap();
        let first = r.snapshot();
        let handle = &first.owners["wanted_items"].tokens["a"];
        assert!(!serde_json::to_string(&first).unwrap().contains("fake-"));
        assert_eq!(
            r.resolve(WantedItems, Some("a"), handle).unwrap(),
            "fake-owner"
        );
        assert!(r.resolve(ShopItems, Some("a"), handle).is_err());
        assert!(r.resolve(WantedItems, Some("c"), handle).is_err());
        assert!(Records::default()
            .resolve(WantedItems, Some("a"), handle)
            .is_err());
        r.active(WantedItems).tokens.remove("a");
        r.removed.insert("wanted_items/a".into());
        r.import(legacy()).unwrap();
        assert!(r.resolve(WantedItems, Some("a"), handle).is_err());
        assert_eq!(r.snapshot().owners["wanted_items"].tokens["b"], *handle);
    }

    #[test]
    fn invalid_windows_and_null_identity_are_not_discarded() {
        assert!(serde_json::from_value::<Snapshot>(json!({"clientToken":null})).is_err());
        for key in ["", "0000", "2020-02-31", "2025-01-01#12"] {
            let legacy = serde_json::from_value(
                json!({"owners":{"shop_items":{"windowKey":key,"tokens":{"a":"value"}}}}),
            )
            .unwrap();
            assert!(Records::default().import(legacy).is_err());
        }
        let legacy = serde_json::from_value(
            json!({"owners":{"shop_items":{"windowKey":"2000-01-01","tokens":{"a":"value"}}}}),
        )
        .unwrap();
        let mut r = Records::default();
        r.import(legacy).unwrap();
        assert!(r.active(ShopItems).tokens.is_empty());
    }

    #[test]
    fn nested_receipts_are_stripped_and_shared_by_id() {
        let mut data = json!({"items":[{"id":"a"},{"id":"b","ownerToken":"individual"}],"other":{"ownerToken":"unexpected"}});
        let mut receipts = Tokens::new();
        collect(&mut data, Some("shared"), &mut receipts);
        assert!(!data.to_string().contains("ownerToken"));
        assert_eq!(receipts["a"], "shared");
        assert_eq!(receipts["b"], "individual");
    }

    #[tokio::test]
    async fn lease_revocation_blocks_queued_mutation_before_upstream_send() {
        let dir = tempfile::tempdir().unwrap();
        let sessions = std::sync::Arc::new(crate::session::Sessions::default());
        let lease = sessions.issue_test_lease("browser");
        let source = lease.publication_scope();
        let snapshot = prepare_in(dir.path(), &source, Snapshot::default()).unwrap();
        let client_handle = snapshot.client_token.unwrap();

        let queued = std::sync::Arc::new(tokio::sync::Notify::new());
        let release = std::sync::Arc::new(tokio::sync::Notify::new());
        let sent = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));

        let queued_exec = std::sync::Arc::clone(&queued);
        let release_exec = std::sync::Arc::clone(&release);
        let sent_exec = std::sync::Arc::clone(&sent);

        let request = AggregatorMutateRequest {
            action: CreateShopItemsBatch,
            id: None,
            data: json!({
                "authorClientToken": client_handle,
                "itemNames": ["apple"]
            }),
        };

        let mutation = mutate_with(
            dir.path(),
            &source,
            request,
            || lease.active(),
            move |_req, auth| async move {
                queued_exec.notify_one();
                release_exec.notified().await;
                if !auth.check() {
                    return Err(AggregatorError {
                        code: "INVALID_REQUEST".into(),
                        message: "Publication authorization expired".into(),
                        retry_after_ms: 0,
                        status: 400,
                    });
                }
                sent_exec.store(true, std::sync::atomic::Ordering::SeqCst);
                Ok(AggregatorMutateResponse {
                    action: CreateShopItemsBatch,
                    data: json!({"items": [{"id": "post-1", "ownerToken": "real-owner"}]}),
                    upstream_status: 200,
                    owner_token: None,
                })
            },
        );

        let revoke = async {
            queued.notified().await;
            sessions.revoke("all").unwrap();
            release.notify_one();
        };

        let (result, ()) = tokio::join!(mutation, revoke);
        let err = result.unwrap_err();
        assert_eq!(err.code, "INVALID_REQUEST");
        assert!(!sent.load(std::sync::atomic::Ordering::SeqCst));
        let after = prepare_in(dir.path(), &source, Snapshot::default()).unwrap();
        assert!(after.owners["shop_items"].tokens.is_empty());
    }

    #[tokio::test]
    async fn incomplete_partial_receipt_persists_before_returning_publication_accepted() {
        let dir = tempfile::tempdir().unwrap();
        let source = "desktop";
        let snapshot = prepare_in(dir.path(), source, Snapshot::default()).unwrap();
        let client_handle = snapshot.client_token.unwrap();
        let real_client = {
            let file = PublicationFile::lock(dir.path(), source).unwrap();
            let records: Records = serde_json::from_str(&file.read().unwrap().unwrap()).unwrap();
            records.secrets.client_token.unwrap()
        };
        assert_ne!(client_handle, real_client);

        let request = AggregatorMutateRequest {
            action: CreateShopItemsBatch,
            id: None,
            data: json!({
                "authorClientToken": client_handle,
                "itemNames": ["apple", "banana"]
            }),
        };

        let err = mutate_with(
            dir.path(),
            source,
            request,
            || true,
            move |req, auth| async move {
                assert!(auth.check());
                assert_eq!(req.data["authorClientToken"], real_client);
                Ok(AggregatorMutateResponse {
                    action: CreateShopItemsBatch,
                    data: json!({
                        "items": [{"id": "post-1", "ownerToken": "real-owner-1"}]
                    }),
                    upstream_status: 200,
                    owner_token: None,
                })
            },
        )
        .await
        .unwrap_err();

        assert_eq!(err.code, "PUBLICATION_ACCEPTED");
        assert_eq!(err.status, 409);

        let stored_records: Records = {
            let file = PublicationFile::lock(dir.path(), source).unwrap();
            serde_json::from_str(&file.read().unwrap().unwrap()).unwrap()
        };
        assert_eq!(
            stored_records.secrets.owners["shop_items"]
                .tokens
                .get("post-1")
                .map(String::as_str),
            Some("real-owner-1")
        );
        let refreshed = prepare_in(dir.path(), source, Snapshot::default()).unwrap();
        let handle = refreshed.owners["shop_items"]
            .tokens
            .get("post-1")
            .expect("partial receipt handle must be persisted");
        assert_ne!(handle, "real-owner-1");
    }

    #[tokio::test]
    async fn deleted_record_is_not_resurrected_by_stale_retry_or_legacy_import() {
        let dir = tempfile::tempdir().unwrap();
        let source = "desktop";
        let window = publication_window(ShopItems);
        let legacy = || {
            serde_json::from_value::<Snapshot>(json!({
                "clientToken": "real-client-token-0123456789",
                "owners": {
                    "shop_items": {
                        "windowKey": window,
                        "tokens": {
                            "post-1": "real-owner-1",
                            "post-2": "real-owner-2"
                        }
                    }
                }
            }))
            .unwrap()
        };
        let initial = prepare_in(dir.path(), source, legacy()).unwrap();
        let client_handle = initial.client_token.unwrap();
        let handle_1 = initial.owners["shop_items"].tokens["post-1"].clone();
        let handle_2 = initial.owners["shop_items"].tokens["post-2"].clone();

        mutate_with(
            dir.path(),
            source,
            AggregatorMutateRequest {
                action: CloseShopItem,
                id: Some("post-1".into()),
                data: json!({"ownerToken": &handle_1}),
            },
            || true,
            move |req, auth| async move {
                assert!(auth.check());
                assert_eq!(req.data["ownerToken"], "real-owner-1");
                Ok(AggregatorMutateResponse {
                    action: CloseShopItem,
                    data: json!({"success": true}),
                    upstream_status: 200,
                    owner_token: None,
                })
            },
        )
        .await
        .unwrap();

        let retry = mutate_with(
            dir.path(),
            source,
            AggregatorMutateRequest {
                action: CreateShopItemsBatch,
                id: None,
                data: json!({
                    "authorClientToken": client_handle,
                    "itemNames": ["apple", "pear"]
                }),
            },
            || true,
            move |_req, auth| async move {
                assert!(auth.check());
                Ok(AggregatorMutateResponse {
                    action: CreateShopItemsBatch,
                    data: json!({
                        "items": [
                            {"id": "post-1", "ownerToken": "stale-owner-1"},
                            {"id": "post-3", "ownerToken": "real-owner-3"}
                        ]
                    }),
                    upstream_status: 200,
                    owner_token: None,
                })
            },
        )
        .await
        .unwrap();
        assert!(retry.data["items"][0].get("ownerToken").is_none());
        assert!(retry.data["items"][1]["ownerToken"].is_string());

        let after_legacy = prepare_in(dir.path(), source, legacy()).unwrap();
        assert!(!after_legacy.owners["shop_items"]
            .tokens
            .contains_key("post-1"));
        assert_eq!(after_legacy.owners["shop_items"].tokens["post-2"], handle_2);
        assert!(after_legacy.owners["shop_items"]
            .tokens
            .contains_key("post-3"));

        let err = mutate_with(
            dir.path(),
            source,
            AggregatorMutateRequest {
                action: CloseShopItem,
                id: Some("post-1".into()),
                data: json!({"ownerToken": &handle_1}),
            },
            || true,
            |_req, _auth| async { unreachable!("deleted handle must fail authorization") },
        )
        .await
        .unwrap_err();
        assert_eq!(err.code, "PUBLICATION_STORE");
    }
}

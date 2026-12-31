//! Aggregator HTTP endpoints.
pub mod publication;
use super::*;

fn aggregator_http_error(error: AggregatorError) -> axum::response::Response {
    (
        StatusCode::from_u16(error.status).unwrap_or(StatusCode::BAD_GATEWAY),
        Json(serde_json::json!({"error":error})),
    )
        .into_response()
}
pub(super) async fn aggregator_fetch(
    lease: session::Lease,
    State(state): State<WebState>,
    payload: Result<Json<AggregatorFetchRequest>, axum::extract::rejection::JsonRejection>,
) -> axum::response::Response {
    let request = match payload {Ok(Json(r))=>r,Err(_)=>return (StatusCode::BAD_REQUEST,Json(serde_json::json!({"error":{"code":"INVALID_REQUEST","message":"Invalid aggregator request","retryAfterMs":0}}))).into_response()};
    let source = lease.publication_scope();
    let response = tokio::select! {
        biased;
        _ = lease.expired() => return StatusCode::UNAUTHORIZED.into_response(),
        value = publication::fetch(&state.aggregator, &source, request) => value,
    };
    match response {
        Ok(r) => Json(r).into_response(),
        Err(e) => aggregator_http_error(e),
    }
}
pub(super) async fn aggregator_status(State(state): State<Host>) -> impl IntoResponse {
    Json(state.aggregator.status().await)
}
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct AggregatorIconQuery {
    name: String,
    #[serde(default)]
    #[allow(dead_code)]
    v: Option<String>,
}
pub(super) async fn aggregator_icon(
    State(state): State<WebState>,
    Query(query): Query<AggregatorIconQuery>,
) -> axum::response::Response {
    match state.aggregator.get_icon(&query.name).await {
        Ok(icon) => (
            [
                (header::CONTENT_TYPE, icon.mime_type),
                (header::CACHE_CONTROL, "public, max-age=31536000, immutable"),
                (header::X_CONTENT_TYPE_OPTIONS, "nosniff"),
            ],
            icon.bytes.clone(),
        )
            .into_response(),
        Err(error) => aggregator_http_error(error),
    }
}
pub(super) async fn aggregator_mutate(
    lease: session::Lease,
    State(state): State<WebState>,
    headers: HeaderMap,
    payload: Result<Json<AggregatorMutateRequest>, axum::extract::rejection::JsonRejection>,
) -> axum::response::Response {
    if !aggregator_mutation_origin_allowed(&headers) {
        return (StatusCode::FORBIDDEN,Json(serde_json::json!({"error":{"code":"INVALID_ORIGIN","message":"Cross-origin mutation rejected","retryAfterMs":0}}))).into_response();
    }
    let request=match payload {Ok(Json(r))=>r,Err(_)=>return (StatusCode::BAD_REQUEST,Json(serde_json::json!({"error":{"code":"INVALID_REQUEST","message":"Invalid mutation request","retryAfterMs":0}}))).into_response()};
    if !lease.active() {return StatusCode::UNAUTHORIZED.into_response();}
    match publication::mutate(&state.aggregator, &lease.publication_scope(),request, || lease.active()).await {
        Ok(r) => Json(r).into_response(),
        Err(e) => aggregator_http_error(e),
    }
}
pub(super) async fn aggregator_prepare(
    lease: session::Lease,
    headers: HeaderMap,
    Json(legacy): Json<publication::Snapshot>,
) -> axum::response::Response {
    if !aggregator_mutation_origin_allowed(&headers) { return StatusCode::FORBIDDEN.into_response(); }
    if !lease.active() {return StatusCode::UNAUTHORIZED.into_response();}
    match publication::prepare(&lease.publication_scope(),legacy) {
        Ok(r)=>Json(r).into_response(),
        Err(e)=>aggregator_http_error(e),
    }
}

fn aggregator_mutation_origin_allowed(headers: &HeaderMap) -> bool {
    let Some(origin) = headers.get(header::ORIGIN).and_then(|v| v.to_str().ok()) else {
        return true;
    };
    let Some(host) = headers.get(header::HOST).and_then(|v| v.to_str().ok()) else {
        return false;
    };
    let Ok(uri) = origin.parse::<axum::http::Uri>() else {
        return false;
    };
    let Some(scheme) = uri.scheme_str() else {
        return false;
    };
    if !matches!(scheme, "http" | "https") {
        return false;
    }
    let default_port = if scheme == "https" { 443 } else { 80 };
    let expected = format!("{}://{}", scheme, super::normalize_authority(host, default_port));
    if super::normalize_origin(origin) == expected {
        return true;
    }
    #[cfg(debug_assertions)]
    if uri.scheme_str() == Some("http") && uri.port_u16() == Some(1420) {
        return host
            .parse::<axum::http::uri::Authority>()
            .ok()
            .is_some_and(|backend| {
                uri.host()
                    .is_some_and(|h| h.eq_ignore_ascii_case(backend.host()))
            });
    }
    false
}

#[cfg(test)]
mod aggregator_route_tests {
    use super::*;
    #[test]
    fn new_mutation_route_rejects_unrelated_browser_origins() {
        let mut headers = HeaderMap::new();
        headers.insert(header::HOST, "localhost:12701".parse().unwrap());
        assert!(aggregator_mutation_origin_allowed(&headers));
        for origin in [
            "https://evil.example",
            "null",
            "file://",
            "http://localhost.evil:12701",
        ] {
            headers.insert(header::ORIGIN, origin.parse().unwrap());
            assert!(!aggregator_mutation_origin_allowed(&headers));
        }
        headers.insert(header::ORIGIN, "http://localhost:12701".parse().unwrap());
        assert!(aggregator_mutation_origin_allowed(&headers));
        #[cfg(debug_assertions)]
        {
            headers.insert(header::ORIGIN, "http://localhost:1420".parse().unwrap());
            assert!(aggregator_mutation_origin_allowed(&headers));
        }
    }

    #[test]
    fn mutation_origin_normalizes_default_ports() {
        let mut headers = HeaderMap::new();
        headers.insert(header::HOST, "obsyc.example.com:443".parse().unwrap());
        headers.insert(header::ORIGIN, "https://obsyc.example.com".parse().unwrap());
        assert!(aggregator_mutation_origin_allowed(&headers));
        headers.insert(header::HOST, "obsyc.example.com".parse().unwrap());
        headers.insert(header::ORIGIN, "https://obsyc.example.com:443".parse().unwrap());
        assert!(aggregator_mutation_origin_allowed(&headers));
    }

    #[test]
    fn icon_query_accepts_optional_version_and_rejects_unknown_fields() {
        let plain: AggregatorIconQuery = serde_json::from_str(r#"{"name":"鳄雀鳝"}"#).unwrap();
        assert_eq!(plain.name, "鳄雀鳝");
        assert!(plain.v.is_none());
        let versioned: AggregatorIconQuery =
            serde_json::from_str(r#"{"name":"鳄雀鳝","v":"ntnh81cn"}"#).unwrap();
        assert_eq!(versioned.v.as_deref(), Some("ntnh81cn"));
        assert!(serde_json::from_str::<AggregatorIconQuery>(
            r#"{"name":"鳄雀鳝","extra":"1"}"#
        )
        .is_err());
    }
}
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct AggregatorClearRequest {
    endpoint: Option<String>,
}
pub(super) async fn aggregator_clear(
    State(state): State<Host>,
    body: axum::body::Bytes,
) -> axum::response::Response {
    let endpoint = if body.is_empty() {
        None
    } else {
        match serde_json::from_slice::<AggregatorClearRequest>(&body) {
            Ok(request) => request.endpoint,
            Err(_) => return (StatusCode::BAD_REQUEST, Json(serde_json::json!({"error":{"code":"INVALID_REQUEST","message":"Invalid clear request","retryAfterMs":0}}))).into_response(),
        }
    };
    match state.aggregator.clear(endpoint).await {
        Ok(r) => Json(r).into_response(),
        Err(e) => aggregator_http_error(e),
    }
}

//! Serve manifest-backed item images without starting the optional web server.
use obsyc_aggregator::AggregatorState;
use std::sync::Arc;
use tauri::http::StatusCode;
use tauri::{http, Manager, UriSchemeContext, UriSchemeResponder, Wry};

pub fn serve(
    context: UriSchemeContext<'_, Wry>,
    request: http::Request<Vec<u8>>,
    responder: UriSchemeResponder,
) {
    let state = context
        .app_handle()
        .try_state::<Arc<AggregatorState>>()
        .map(|s| s.inner().clone());
    tauri::async_runtime::spawn(async move {
        let response = match state {
            _ if request.method() != http::Method::GET => Err(StatusCode::METHOD_NOT_ALLOWED),
            Some(state) => image(&state, request.uri()).await,
            None => Err(StatusCode::SERVICE_UNAVAILABLE),
        };
        responder.respond(response.unwrap_or_else(|status| {
            http::Response::builder()
                .status(status)
                .header(http::header::CACHE_CONTROL, "no-store")
                .body(Vec::new())
                .expect("static error response")
        }));
    });
}

async fn image(
    state: &Arc<AggregatorState>,
    uri: &http::Uri,
) -> Result<http::Response<Vec<u8>>, StatusCode> {
    let url = tauri::Url::parse(&uri.to_string()).map_err(|_| StatusCode::BAD_REQUEST)?;
    let (_, name) = url
        .query_pairs()
        .find(|(key, _)| key == "name")
        .ok_or(StatusCode::BAD_REQUEST)?;
    let icon = state
        .get_icon(&name)
        .await
        .map_err(|err| match err.status {
            400 | 404 => StatusCode::NOT_FOUND,
            429 | 503 => StatusCode::SERVICE_UNAVAILABLE,
            _ => StatusCode::BAD_GATEWAY,
        })?;
    http::Response::builder()
        .header(http::header::CONTENT_TYPE, icon.mime_type)
        .header(
            http::header::CACHE_CONTROL,
            "public, max-age=31536000, immutable",
        )
        .header(http::header::X_CONTENT_TYPE_OPTIONS, "nosniff")
        .body(icon.bytes.clone())
        .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)
}

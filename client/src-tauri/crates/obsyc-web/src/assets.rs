//! Assets HTTP endpoints.
use super::*;

/// Serve validated bytes only, never a document in the UI origin.
fn media(result: std::io::Result<obsyc_assets::Asset>) -> axum::response::Response {
    match result {
        Ok(asset) => (
            [
                (header::CONTENT_TYPE, asset.mime),
                (header::X_CONTENT_TYPE_OPTIONS, "nosniff"),
                (
                    header::CONTENT_SECURITY_POLICY,
                    "default-src 'none'; sandbox",
                ),
            ],
            asset.bytes,
        )
            .into_response(),
        Err(_) => StatusCode::NOT_FOUND.into_response(),
    }
}

#[derive(serde::Deserialize)]
pub(super) struct Background {
    name: Option<String>,
}

/// Browser preference overrides the host default only with a content address.
pub(super) async fn get_background_image(
    State(state): State<WebState>,
    Query(query): Query<Background>,
) -> axum::response::Response {
    if let Some(name) = query.name {
        if !name.split_once('.').is_some_and(|(hash, ext)| {
            hash.len() == 64
                && hash.bytes().all(|b| b.is_ascii_hexdigit())
                && matches!(ext, "png" | "jpg" | "webp" | "gif" | "bmp" | "ico")
        }) {
            return StatusCode::NOT_FOUND.into_response();
        }
        return media(obsyc_assets::background(state.app_config.data(), &name));
    }
    let snapshot = state.app_config.snapshot();
    media(obsyc_assets::background(
        state.app_config.data(),
        snapshot.value["settings"]["backgroundImage"]
            .as_str()
            .unwrap_or_default(),
    ))
}

#[derive(serde::Deserialize)]
pub(super) struct AssetQuery {
    path: String,
}
pub(super) async fn project_asset(
    State(state): State<WebState>,
    Query(query): Query<AssetQuery>,
) -> impl IntoResponse {
    media(obsyc_assets::project(
        state.app_config.base(),
        &query.path,
    ))
}

/// Bound reads locally without increasing the JSON request limit on other endpoints.
pub(super) async fn upload(
    State(state): State<WebState>,
    request: Request,
) -> axum::response::Response {
    let Ok(bytes) =
        axum::body::to_bytes(request.into_body(), obsyc_assets::LIMIT as usize).await
    else {
        return StatusCode::PAYLOAD_TOO_LARGE.into_response();
    };
    match tokio::task::spawn_blocking(move || {
        obsyc_assets::store(state.app_config.data(), &bytes)
    })
    .await
    {
        Ok(Ok(name)) => Json(name).into_response(),
        Ok(Err(error)) if error.kind() == std::io::ErrorKind::PermissionDenied => {
            StatusCode::UNSUPPORTED_MEDIA_TYPE.into_response()
        }
        _ => StatusCode::INTERNAL_SERVER_ERROR.into_response(),
    }
}

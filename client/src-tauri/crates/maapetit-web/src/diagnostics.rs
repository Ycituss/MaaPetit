//! Host-owned storage operations. Client paths and file exclusions are never trusted.
use super::*;
use serde_json::{json, Value};

/// Only return aggregate byte counts.
pub(super) async fn usage() -> impl IntoResponse {
    maapetit_core::get_storage_usage(None)
        .await
        .map(Json)
        .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)
}

#[derive(serde::Deserialize)]
pub(super) struct Confirmation {
    confirmed: bool,
}

/// Keep exclusion until cleanup finishes even if a paired device disconnects.
async fn clean(state: WebState, confirmed: bool, cache: bool) -> Result<Json<Value>, StatusCode> {
    if !confirmed {
        return Err(StatusCode::BAD_REQUEST);
    }
    tokio::spawn(async move {
        if !matches!(
            maapetit_maa::try_begin_update_install(&state.maa_state),
            Ok(true)
        ) {
            return Err(StatusCode::CONFLICT);
        }
        let result = if cache {
            maapetit_core::cleanup_cache_artifacts(None, Some(true), true)
                .await
                .map(|report| json!(report))
        } else {
            maapetit_core::clear_log_files(&state.maa_state, Some("maapetitd.log".into()), true)
                .map(|count| json!(count))
        };
        let _ = maapetit_maa::end_update_install(&state.maa_state);
        result
            .map(Json)
            .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)
    })
    .await
    .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?
}

/// Limit cache cleanup to host-managed artifacts.
pub(super) async fn cleanup(
    State(state): State<WebState>,
    Json(request): Json<Confirmation>,
) -> impl IntoResponse {
    clean(state, request.confirmed, true).await
}

/// Clear inactive log files only after explicit confirmation.
pub(super) async fn logs(
    State(state): State<WebState>,
    Json(request): Json<Confirmation>,
) -> impl IntoResponse {
    clean(state, request.confirmed, false).await
}

pub(super) async fn directml_adapters() -> impl IntoResponse {
    maapetit_core::directml::directml_adapters()
        .await
        .map(Json)
        .map_err(|_| StatusCode::SERVICE_UNAVAILABLE)
}

pub(super) async fn inference_benchmark(
    Json(request): Json<maapetit_core::benchmark::InferenceBenchmarkRequest>,
) -> impl IntoResponse {
    match maapetit_core::benchmark::run_inference_benchmark(request).await {
        Ok(report) => Json(report).into_response(),
        Err(error) => {
            let status = StatusCode::from_u16(error.status_code())
                .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
            (status, error.message().to_string()).into_response()
        }
    }
}

/// Win32 input requires an unlocked interactive session.
pub(super) async fn locked() -> Json<bool> {
    Json(maapetit_core::is_workstation_locked())
}

#[derive(serde::Deserialize)]
pub(super) struct Draw {
    enabled: bool,
}

/// Diagnostic images are written by the framework to its own debug directory.
pub(super) async fn draw(
    State(state): State<WebState>,
    Json(request): Json<Draw>,
) -> impl IntoResponse {
    state.maa_state.library.set_save_draw(request.enabled)
        .map(Json)
        .map_err(|_| StatusCode::CONFLICT)
}

/// Return the latest cached integrity report, running an initial Fast check if not yet populated.
pub(super) async fn integrity() -> Result<Json<maapetit_core::integrity::IntegrityReport>, StatusCode> {
    if let Some(report) = maapetit_core::integrity::IntegrityState::shared().cached() {
        return Ok(Json(report));
    }
    tokio::task::spawn_blocking(maapetit_core::integrity::get_or_check_fast_runtime)
        .await
        .map(Json)
        .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)
}

/// Run an explicit Full integrity check and notify connected clients if the outcome changed.
pub(super) async fn recheck_integrity(
    State(state): State<WebState>,
) -> Result<Json<maapetit_core::integrity::IntegrityReport>, StatusCode> {
    let events = state.events.clone();
    tokio::task::spawn_blocking(move || maapetit_core::integrity::run_explicit_recheck(&events))
        .await
        .map(Json)
        .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)
}

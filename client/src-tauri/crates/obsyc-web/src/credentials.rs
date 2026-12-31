//! Write-only OS credentials. Never serialize the supplied value or store errors.
use super::{inside::withheld, *};

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Set {
    kind: String,
    value: String,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Remove {
    kind: String,
}

/// Platform vaults can block, so run outside the HTTP executor.
async fn vault<T: serde::Serialize + Send + 'static, E: IntoResponse + Send + 'static>(
    operation: impl FnOnce() -> Result<T, E> + Send + 'static,
) -> impl IntoResponse {
    match tokio::task::spawn_blocking(operation).await {
        Ok(Ok(status)) => Json(status).into_response(),
        Ok(Err(status)) => status.into_response(),
        Err(_) => StatusCode::SERVICE_UNAVAILABLE.into_response(),
    }
}

/// Return metadata only.
pub(super) async fn status(State(state): State<Host>) -> impl IntoResponse {
    vault(move || {
        obsyc_config::credential_status(&state.app_config)
            .map_err(withheld(StatusCode::SERVICE_UNAVAILABLE))
    })
    .await
}

/// Replace a named credential in the host vault.
pub(super) async fn set(
    access: session::Access,
    State(state): State<WebState>,
    Json(change): Json<Set>,
) -> impl IntoResponse {
    vault(move || {
        access.manage()?;
        obsyc_config::set_credential(
            |revision| emit_config_changed(&state.events, revision, None),
            &state.app_config,
            change.kind,
            change.value,
        )
        .map_err(|_| StatusCode::SERVICE_UNAVAILABLE)
    })
    .await
}

/// Delete a named credential and its saved suffix.
pub(super) async fn remove(
    access: session::Access,
    State(state): State<WebState>,
    Json(change): Json<Remove>,
) -> impl IntoResponse {
    vault(move || {
        access.manage()?;
        obsyc_config::delete_credential(
            |revision| emit_config_changed(&state.events, revision, None),
            &state.app_config,
            change.kind,
        )
        .map_err(|_| StatusCode::SERVICE_UNAVAILABLE)
    })
    .await
}

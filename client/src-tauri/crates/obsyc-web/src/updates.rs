//! The browser chooses a release, never the executable, URL, commands or paths.
use super::*;

/// Only publish the available version and whether installation is supported.
pub(super) async fn check(State(state): State<WebState>) -> impl IntoResponse {
    obsyc_update::portable::check(&state.app_config)
        .await
        .map(|offer| Json(offer.map(|v| v.describe())))
        .map_err(|_| StatusCode::BAD_GATEWAY)
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Selection {
    version: String,
}

/// Hold the same exclusion used by desktop installation and task submission.
/// The installation survives a browser disconnect.
pub(super) async fn install(
    State(state): State<WebState>,
    Json(selection): Json<Selection>,
) -> StatusCode {
    tokio::spawn(async move {
        if !matches!(
            obsyc_obsyc::try_begin_update_install(&state.obsyc_state),
            Ok(true)
        ) {
            return StatusCode::CONFLICT;
        }
        if let Err(error) =
            obsyc_update::portable::install(&state.app_config, &selection.version).await
        {
            log::error!("Portable update failed: {error}");
            let _ = obsyc_obsyc::end_update_install(&state.obsyc_state);
            return StatusCode::BAD_GATEWAY;
        }
        tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(750)).await;
            state.restart.notify_one();
        });
        StatusCode::ACCEPTED
    })
    .await
    .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR)
}

/// Replace the complete URL. Never merge credentials from an old destination.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct ProxyChange {
    revision: u64,
    url: Option<String>,
}

/// Only paired sessions can change network preferences. No proxy data is returned.
pub(super) async fn proxy(
    access: session::Access,
    State(state): State<WebState>,
    Json(change): Json<ProxyChange>,
) -> Result<Json<u64>, StatusCode> {
    access.manage()?;
    let snapshot = state.app_config.snapshot();
    if snapshot.revision != change.revision {
        return Err(StatusCode::CONFLICT);
    }
    let mut config = (*snapshot.value).clone();
    if let Some(raw) = change.url {
        let url = reqwest::Url::parse(&raw).map_err(|_| StatusCode::BAD_REQUEST)?;
        if raw.len() > 2048
            || !matches!(url.scheme(), "http" | "https" | "socks5" | "socks5h")
            || url.host().is_none()
            || url.port_or_known_default().is_none()
            || !matches!(url.path(), "" | "/")
            || url.query().is_some()
            || url.fragment().is_some()
        {
            return Err(StatusCode::BAD_REQUEST);
        }
        config["settings"]["proxy"] = serde_json::json!({"url":raw});
    } else if let Some(settings) = config["settings"].as_object_mut() {
        settings.remove("proxy");
    }
    let revision =
        state
            .app_config
            .commit(change.revision, config)
            .map_err(|error| match error {
                obsyc_config::CommitError::Conflict { .. } => StatusCode::CONFLICT,
                _ => StatusCode::INTERNAL_SERVER_ERROR,
            })?;
    emit_config_changed(&state.events, revision, None);
    Ok(Json(revision))
}

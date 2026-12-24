//! Project HTTP endpoints.
use super::{inside::withheld, *};

/// GET /api/interface
/// 返回已处理的 interface.json 内容、翻译文件及路径信息
pub(super) async fn get_interface(State(state): State<WebState>) -> impl IntoResponse {
    let project = &state.app_config;
    let pi = project.interface();
    let translations = project.translations();
    let base_path = project.base();
    match pi {
        Some(interface) => Json(serde_json::json!({
            "interface": interface,
            "translations": translations,
            "basePath": base_path,
            "dataPath": "",
            "webServerPort": state.actual_port,
            "effectivePublicOrigin": state.public_origin,
            "publicOriginSource": state.public_origin_source,
            "backendOS": std::env::consts::OS,
            "backendArch": std::env::consts::ARCH,
        }))
        .into_response(),
        None => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({ "error": "interface.json 尚未加载" })),
        )
            .into_response(),
    }
}

/// GET /api/config
/// 返回带版本的远程可见字段。
pub(super) async fn get_config(State(state): State<WebState>) -> impl IntoResponse {
    Json(state.app_config.web_config())
}

/// Commit the explicitly editable fields only.
pub(super) async fn put_config(
    access: session::Access,
    State(state): State<WebState>,
    Json(change): Json<maapetit_config::ConfigChange>,
) -> impl IntoResponse {
    let id = change
        .change
        .clone()
        .filter(|id| id.len() <= 96 && id.bytes().all(|b| b.is_ascii_hexdigit() || b == b':'));
    let local = match access.check() {
        Ok(local) => local,
        Err(code) => return code.into_response(),
    };
    match state.app_config.apply_web_with_access(change, local) {
        Ok(receipt) => {
            maapetit_app::apply_capture_settings(&state.app_config);
            emit_config_changed(&state.events, receipt.revision, id);
            Json(receipt).into_response()
        }
        Err(error) => {
            use maapetit_config::CommitError;
            let status = match error {
                CommitError::Conflict { .. } => StatusCode::CONFLICT,
                CommitError::Invalid(_) => StatusCode::UNPROCESSABLE_ENTITY,
                CommitError::Persistence => StatusCode::INTERNAL_SERVER_ERROR,
            };
            (status, Json(error)).into_response()
        }
    }
}

/// Check bindings only. Browser requests never resolve launcher paths.
pub(super) async fn preflight(
    State(state): State<WebState>,
    Json(movement): Json<serde_json::Value>,
) -> impl IntoResponse {
    Json(maapetit_app::preflight::reminders(
        state
            .app_config
            .project()
            .map_or(&serde_json::Value::Null, |p| p.options),
        &movement,
        &[],
    ))
}

/// Return only run timing, task identifiers and statuses.
pub(super) async fn history(State(state): State<Host>) -> impl IntoResponse {
    match tokio::task::spawn_blocking(move || {
        maapetit_app::history::records(state.app_config.data())
    })
    .await
    {
        Ok(Ok(records)) => Json(records).into_response(),
        Ok(Err(error)) => withheld(StatusCode::INTERNAL_SERVER_ERROR)(error).into_response(),
        Err(error) => withheld(StatusCode::INTERNAL_SERVER_ERROR)(error).into_response(),
    }
}

/// Only catalog IDs can select older versions.
#[derive(serde::Deserialize)]
pub(super) struct Export {
    backup: Option<String>,
}

pub(super) async fn backups(State(state): State<Host>) -> impl IntoResponse {
    Json(state.app_config.backup_names())
}
pub(super) async fn backup(State(state): State<Host>) -> impl IntoResponse {
    state
        .app_config
        .backup()
        .map(Json)
        .map_err(withheld(StatusCode::INTERNAL_SERVER_ERROR))
}
pub(super) async fn export(
    State(state): State<Host>,
    Json(request): Json<Export>,
) -> impl IntoResponse {
    state
        .app_config
        .export_config(request.backup.as_deref())
        .map(Json)
        .map_err(withheld(StatusCode::NOT_FOUND))
}

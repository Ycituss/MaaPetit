//! Logs HTTP endpoints.
use super::*;
use obsyc_core::feedback;

pub(super) async fn feedback_nodes(
    Query(query): Query<feedback::Failure>,
) -> Json<Vec<feedback::Node>> {
    Json(feedback::read_nodes(query).await)
}

/// GET /api/logs — 获取所有实例的运行日志
pub(super) async fn get_all_logs(State(state): State<Host>) -> impl IntoResponse {
    obsyc_obsyc::get_all_logs(&state.obsyc_state)
        .map(Json)
        .map_err(|error| (StatusCode::INTERNAL_SERVER_ERROR, error))
}

/// POST /api/logs/:id — 推送一条运行日志
pub(super) async fn push_log(
    State(state): State<WebState>,
    axum::extract::Path(instance_id): axum::extract::Path<String>,
    Json(entry): Json<obsyc_obsyc::LogEntryDto>,
) -> impl IntoResponse {
    match state.obsyc_state.log_buffer.lock() {
        Ok(mut buffer) => {
            buffer.push(&instance_id, entry);
            StatusCode::NO_CONTENT.into_response()
        }
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    }
}

/// DELETE /api/logs/:id — 清空指定实例的运行日志
pub(super) async fn clear_instance_logs(
    State(state): State<WebState>,
    axum::extract::Path(instance_id): axum::extract::Path<String>,
) -> impl IntoResponse {
    match state.obsyc_state.log_buffer.lock() {
        Ok(mut buffer) => {
            buffer.clear_instance(&instance_id);
            StatusCode::NO_CONTENT.into_response()
        }
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    }
}

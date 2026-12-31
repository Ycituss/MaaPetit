//! Browser adapters for explicit notification tests and new QQ bindings.
use super::*;
use obsyc_app::qq_botkey;
use obsyc_notification as notify;

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Test {
    config: notify::NotificationConfig,
    locale: Option<String>,
}

/// Test only a newly supplied complete channel, never substitute stored secrets.
pub(super) async fn test(State(state): State<WebState>, Json(request): Json<Test>) -> impl IntoResponse {
    if matches!(request.config.kind.as_str(), "clawbotLive" | "systemNotification") {
        return StatusCode::FORBIDDEN.into_response();
    }
    Json(obsyc_app::test_notification(&state.app_config, request.config, request.locale).await).into_response()
}

pub(super) async fn history(State(state): State<WebState>) -> impl IntoResponse {
    Json(obsyc_app::notification_delivery_history(&state.app_config))
}

/// Begin a new scan-to-bind session.
pub(super) async fn start() -> impl IntoResponse {
    notify::qq_bind_start()
        .await
        .map(Json)
        .map_err(|_| StatusCode::BAD_GATEWAY)
}

#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct Binding {
    session_id: String,
}

/// Poll the new binding using the short-lived identifier issued by the provider.
pub(super) async fn poll(Json(binding): Json<Binding>) -> impl IntoResponse {
    notify::qq_bind_poll(binding.session_id)
        .await
        .map(Json)
        .map_err(|_| StatusCode::BAD_GATEWAY)
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct BotKeyRequest {
    credentials: qq_botkey::Credentials,
}

pub(super) async fn botkey_start(
    lease: session::Lease,
    State(state): State<WebState>,
    Json(request): Json<BotKeyRequest>,
) -> impl IntoResponse {
    Json(qq_botkey::start_until(state.app_config, request.credentials, lease.expired()))
}

pub(super) async fn botkey_poll(Json(binding): Json<Binding>) -> impl IntoResponse {
    Json(qq_botkey::poll(&binding.session_id))
}

pub(super) async fn botkey_cancel(Json(binding): Json<Binding>) -> impl IntoResponse {
    Json(qq_botkey::cancel(&binding.session_id).await)
}

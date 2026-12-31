//! Short-lived QQ C2C pairing. Only the initiating client can commit the result.
mod gateway;
mod session;

use obsyc_config::AppConfigState;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

pub(crate) use session::GatewayLease;

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Credentials {
    app_id: String,
    app_secret: String,
}

#[derive(Serialize)]
#[serde(
    tag = "state",
    rename_all = "camelCase",
    rename_all_fields = "camelCase"
)]
pub enum Start {
    Connecting { session_id: String, code: String },
    Invalid,
    Conflict,
    Busy,
}

#[derive(Serialize, Debug, PartialEq)]
#[serde(
    tag = "state",
    rename_all = "camelCase",
    rename_all_fields = "camelCase"
)]
pub enum Status {
    Connecting,
    Waiting { remaining_ms: u64 },
    Bound { user_openid: String },
    Auth,
    Network,
    Conflict,
    Expired,
    Cancelled,
}

fn command_owner(config: &AppConfigState, app_id: &str) -> bool {
    let snapshot = config.snapshot();
    let delivery = &snapshot.value["settings"]["externalNotification"]["delivery"];
    obsyc_config::bot_commands_enabled(delivery)
        && snapshot
            .notification_channels()
            .qq_command()
            .is_some_and(|channel| {
                channel["appId"].as_str().map(str::trim) == Some(app_id)
                    && channel["userOpenid"]
                        .as_str()
                        .is_some_and(|id| !id.trim().is_empty())
            })
}

pub fn start(config: Arc<AppConfigState>, credentials: Credentials) -> Start {
    start_until(config, credentials, std::future::pending())
}

/// Web adapters pass the initiating device's revocation signal.
pub fn start_until(
    config: Arc<AppConfigState>,
    credentials: Credentials,
    revoked: impl std::future::Future<Output = ()> + Send + 'static,
) -> Start {
    let app_id = credentials.app_id.trim();
    let secret = credentials.app_secret.trim();
    if app_id.is_empty()
        || app_id.len() > 32
        || !app_id.bytes().all(|b| b.is_ascii_digit())
        || secret.is_empty()
        || secret.len() > 512
        || !secret.bytes().all(|b| b.is_ascii_graphic() && b != b':')
    {
        return Start::Invalid;
    }
    if command_owner(&config, app_id) {
        return Start::Conflict;
    }
    let Some(lease) = GatewayLease::acquire(app_id) else {
        return Start::Conflict;
    };
    session::begin(config, lease, secret.to_owned(), revoked)
}

pub fn poll(session_id: &str) -> Status {
    session::poll(session_id)
}

pub async fn cancel(session_id: &str) -> Status {
    session::cancel(session_id).await;
    Status::Cancelled
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[tokio::test]
    async fn start_rejects_conflicts_and_cancel_releases_the_connecting_task() {
        let dir = tempfile::tempdir().unwrap();
        let config = Arc::new(AppConfigState::open(dir.path(), dir.path()));
        config.save_config(0, json!({
            "version":"1.0","instances":[],
            "settings":{"externalNotification":{
                "delivery":{"botCommands":true},
                "configs":[{"type":"qqBot","id":"primary","appId":"3456","userOpenid":"owner"}]
            }}
        })).unwrap();
        let attempt = |id: &str| {
            start(
                config.clone(),
                Credentials {
                    app_id: id.into(),
                    app_secret: "local-test-secret".into(),
                },
            )
        };
        assert!(matches!(attempt("abc"), Start::Invalid));
        assert!(matches!(attempt("3456"), Start::Conflict));
        // Cancel before yielding on the single-thread runtime so no network I/O starts.
        let start = serde_json::to_value(attempt("4567")).unwrap();
        assert!(!start.to_string().contains("local-test-secret"));
        let id = start["sessionId"].as_str().unwrap();
        assert_eq!(poll(id), Status::Connecting);
        assert!(matches!(attempt("4567"), Start::Conflict));
        assert_eq!(cancel(id).await, Status::Cancelled);
        assert_eq!(poll(id), Status::Expired);
        let Start::Connecting { session_id, .. } = attempt("4567") else {
            panic!("cancellation returned before the gateway lease was released");
        };
        assert_eq!(cancel(&session_id).await, Status::Cancelled);
    }

    #[tokio::test]
    async fn revoked_web_session_releases_its_gateway_before_authentication() {
        let dir = tempfile::tempdir().unwrap();
        let config = Arc::new(AppConfigState::open(dir.path(), dir.path()));
        let credentials = Credentials {
            app_id: "5928".into(),
            app_secret: "test".into(),
        };
        let Start::Connecting { session_id, .. } =
            start_until(config, credentials, std::future::ready(()))
        else {
            panic!("expected a new session");
        };
        tokio::task::yield_now().await;
        assert_eq!(poll(&session_id), Status::Expired);
        assert!(GatewayLease::acquire("5928").is_some());
    }
}

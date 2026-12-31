//! Shared project configuration, backup recovery and credential migration.
mod app_config;
mod market_region;
mod channel_fields;
mod channel_index;
pub use channel_index::{ChannelGrant, NotificationChannels, MAX_NOTIFICATION_CHANNELS};
mod error;
mod future_channels;
mod keychain;
mod redact;
mod renamed_tasks;
pub use error::CommitError;
mod progress;
pub use progress::{notification_task, progress_interval, progress_options, FishingScene, ProgressKind};
mod notification_revisions;
pub use notification_revisions::{bot_commands_enabled, preference as notification_preference};
mod config_secrets;
mod credential;
pub use config_secrets::publication::PublicationFile;

pub use app_config::{
    AppConfigState, CommitReceipt, ConfigRecoveryNotice, NotificationGuard, NotificationHost, Project,
    Snapshot, WebhookApprovals, WebhookSpec,
};
pub use credential::{
    credential_status, delete_credential, get_credential_if_configured, migrate_legacy_at_startup,
    set_credential, CredentialKind, CredentialReceipt, CredentialStatus, MigrationReport,
};

mod web;
pub use config_secrets::{
    action_arguments, has_sealed_prefix, input_secret, notification, reject_sealed_payload,
};
pub use web::ConfigChange;

pub use app_config::{parse_jsonc, read_interface_project_name};
pub use credential::{clear_os_credentials,preview_os_credentials};

/// Parse a local time in exactly the form matched by the scheduler.
pub fn schedule_time(value: &str) -> Option<chrono::NaiveTime> {
    let time = chrono::NaiveTime::parse_from_str(value, "%H:%M").ok()?;
    (time.format("%H:%M").to_string() == value).then_some(time)
}

impl AppConfigState {
    /// A desktop form can omit a locked field. Check the saved task before running it.
    pub fn check_task_secrets(
        &self,
        instance: &str,
        selected: &[Option<&str>],
    ) -> Result<(), String> {
        use config_secrets::{ConfigContainer::Instances, LockedSecretScope::*};
        let status = config_secrets::inspect_locked(
            self.loaded_project_name().unwrap_or_default(),
            &self.snapshot().value,
        );
        for entry in status.locked_secrets {
            let blocked = match entry.scope {
                GlobalPasswordOption { .. } => true,
                SpecialTask {
                    container: Instances,
                    instance_id,
                    task_id,
                    ..
                }
                | PasswordOption {
                    container: Instances,
                    instance_id,
                    task_id,
                    ..
                } => {
                    instance_id == instance
                        && selected.iter().any(|id| id.is_none_or(|id| id == task_id))
                }
                _ => false,
            };
            if blocked {
                return Err("当前任务包含锁定的配置，请先解锁或重置".into());
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod credential_boundaries;

/// Resolve older profiles that only stored the community provider.
fn configured_server(config: &serde_json::Value) -> Option<&str> {
    let settings = &config["settings"];
    match settings["gameServer"].as_str() {
        Some(server @ ("cn" | "asia" | "us" | "eu" | "cht")) => Some(server),
        _ => match settings["aggregatorSource"].as_str() {
            Some("cn") => Some("cn"),
            Some("gameta_asia") => Some("asia"),
            Some("gameta_us") => Some("us"),
            Some("gameta_eu") => Some("eu"),
            Some("gameta_cht") => Some("cht"),
            _ => None,
        },
    }
}

pub fn game_server(config: &serde_json::Value) -> &str {
    configured_server(config).unwrap_or("cn")
}

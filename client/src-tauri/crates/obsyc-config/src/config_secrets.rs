//! Desktop-only plaintext boundary. The OS store holds one verified 256-bit key per
//! project, so large templates and old snapshots don't need separate credentials.
mod crypto;
mod fields;
mod locations;
mod locked;
pub(crate) mod proxy;
pub(crate) mod publication;
mod reconcile;
mod seal;

use crate::channel_fields::SECRET_FIELDS as EXTERNAL_NOTIFICATION_SECRET_FIELDS;
use crate::keychain::CredentialStore;
use crate::redact::remove_legacy_webhooks;
pub(super) use crypto::json_contains_sealed_prefix;
use crypto::{decrypt_legacy_secret, legacy_key, ConfigCipher};
pub use crypto::{has_sealed_prefix, reject_sealed_payload, Operation};
#[cfg(test)]
use locked::reset_locked_with_store;
use locked::{
    apply_reset_locked_with_snapshot, inspect_locked_with_store, open_lenient_with_store,
    prepare_reset_locked_with_store,
};
#[cfg(test)]
use reconcile::seal_preserving_locked_with_store;
use reconcile::{seal_preserving_locked_with_store_and_view, SealPreservingOutcome};
pub(super) use seal::{Change, Prepared, ProjectKey};
use serde_json::{Value, Value::String as JsonString};
use std::collections::HashSet;
use std::fmt::{Display, Formatter, Result as FmtResult};
use ConfigContainer::{Instances, RecentlyClosed};
use Operation::{Open, Seal};
#[cfg(test)]
use Operation::MigrateStored;
use SecretErrorKind::{
    DecryptFailed, KeyMissing, LockedDeleteForbidden, MalformedCiphertext, MixedKeyRejected,
    StaleDegradedView, StoreUnavailable,
};

const PREFIX: &str = "enc:v2:";
pub const LEGACY_PREACTION_KEY: &str = "__legacy_preaction__";
pub const LEGACY_PREACTION_INDEX_PREFIX: &str = "__legacy_preaction_idx_";
const LEGACY_CHANNEL_INDEX_PREFIX: &str = "__legacy_channel_idx_";

pub(super) const INVALID: &str = "无法验证配置密文，请检查系统凭据库或恢复原配置";
const UNAVAILABLE: &str = "系统凭据库中的配置密钥不可用";
const MIXED_KEY_MSG: &str =
    "当前配置包含其他账户加密的敏感项，无法混合写入新密钥；请先删除锁定项或重置已锁定的加密配置";
const LOCKED_DELETE_MSG: &str = "WebUI 无权删除包含其他账户加密配置的项，请在桌面端操作";
const STALE_DEGRADED_MSG: &str =
    "系统凭据库已恢复，请重新加载配置后再保存，避免覆盖已恢复的加密凭据";

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub enum SecretErrorKind {
    KeyMissing,
    StoreUnavailable,
    DecryptFailed,
    MalformedCiphertext,
    MixedKeyRejected,
    LockedDeleteForbidden,
    StaleDegradedView,
}

impl SecretErrorKind {
    pub fn as_code(self) -> &'static str {
        match self {
            KeyMissing => "keyMissing",
            StoreUnavailable => "storeUnavailable",
            DecryptFailed => "decryptFailed",
            MalformedCiphertext => "malformedCiphertext",
            MixedKeyRejected => "mixedKeyRejected",
            LockedDeleteForbidden => "lockedDeleteForbidden",
            StaleDegradedView => "staleDegradedView",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SecretError {
    pub kind: SecretErrorKind,
    pub message: String,
}

impl SecretError {
    pub fn new(kind: SecretErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
        }
    }

    pub fn mixed_key_rejected() -> Self {
        Self::new(MixedKeyRejected, MIXED_KEY_MSG)
    }

    pub fn locked_delete_forbidden() -> Self {
        Self::new(LockedDeleteForbidden, LOCKED_DELETE_MSG)
    }

    pub fn stale_degraded_view() -> Self {
        Self::new(StaleDegradedView, STALE_DEGRADED_MSG)
    }
}

impl Display for SecretError {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.write_str(&self.message)
    }
}

impl From<SecretError> for String {
    fn from(value: SecretError) -> Self {
        value.message
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub enum ConfigContainer {
    Instances,
    RecentlyClosed,
}

impl ConfigContainer {
    pub(super) fn key(self) -> &'static str {
        match self {
            Instances => "instances",
            RecentlyClosed => "recentlyClosed",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, serde::Serialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum LockedSecretScope {
    Proxy,
    ExternalNotification {
        #[serde(rename = "channelId")]
        channel_id: String,
        index: usize,
    },
    SpecialTask {
        container: ConfigContainer,
        #[serde(rename = "instanceId")]
        instance_id: String,
        #[serde(rename = "taskId")]
        task_id: String,
        entry: String,
        #[serde(rename = "optionKey")]
        option_key: String,
    },
    PreAction {
        container: ConfigContainer,
        #[serde(rename = "instanceId")]
        instance_id: String,
        #[serde(rename = "actionKey")]
        action_key: String,
        #[serde(rename = "legacyWithoutId")]
        legacy_without_id: bool,
        index: usize,
    },
    PasswordOption {
        container: ConfigContainer,
        #[serde(rename = "instanceId")]
        instance_id: String,
        #[serde(rename = "taskId")]
        task_id: String,
        #[serde(rename = "optionKey")]
        option_key: String,
    },
    GlobalPasswordOption {
        #[serde(rename = "optionKey")]
        option_key: String,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LockedSecretEntry {
    pub scope: LockedSecretScope,
    pub field: String,
    pub reason: SecretErrorKind,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SecretLockStatus {
    pub locked_secrets: Vec<LockedSecretEntry>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub store_error: Option<String>,
}

#[derive(Clone, Debug, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct OpenConfigResponse {
    pub config: Value,
    pub locked_secrets: Vec<LockedSecretEntry>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub store_error: Option<String>,
}

pub(crate) fn inspect_locked(project: &str, config: &Value) -> SecretLockStatus {
    inspect_locked_with_store(store(), project, config)
}

pub(crate) fn open_lenient(project: &str, config: Value) -> OpenConfigResponse {
    open_lenient_with_store(store(), project, config)
}

fn transform_with_store(
    store: &dyn CredentialStore,
    project: &str,
    config: &mut Value,
    operation: Operation,
) -> Result<(), SecretError> {
    remove_legacy_webhooks(config);
    let empty_skips = HashSet::new();
    ConfigCipher::new(store, project, operation, &empty_skips, false).walk(config, "", "")
}

pub(super) fn transform(project: &str, config: &mut Value, op: Operation) -> Result<(), String> {
    transform_with_store(store(), project, config, op).map_err(String::from)
}

/// Open one saved input without expanding the rest of the snapshot.
pub fn input_secret(
    project: &str,
    option: &str,
    name: &str,
    encoded: &str,
) -> Result<String, String> {
    if !encoded.starts_with(PREFIX) {
        return decrypt_legacy_secret(
            encoded,
            &format!("{}-{option}-{name}", legacy_key("MXU-INPUT", project)),
        );
    }
    open_field(project, encoded, &locations::input_aad(option, name))
}

/// Read arguments from a locally registered preparation action.
pub fn action_arguments(project: &str, args: &str) -> Result<String, String> {
    open_field(project, args, locations::PRE_ACTION_ARGS_AAD)
}

/// Authenticate a field using the same context used at commit.
fn open_field(project: &str, text: &str, context: &str) -> Result<String, String> {
    let mut field = JsonString(text.to_owned());
    ConfigCipher::new(store(), project, Open, &HashSet::new(), false)
        .field(&mut field, context, "")?;
    match field {
        JsonString(s) => Ok(s),
        _ => Err(INVALID.into()),
    }
}

/// Decrypt only the channel selected for delivery.
pub fn notification(project: &str, channel: &Value) -> Result<Value, String> {
    let mut copy = serde_json::json!({"externalNotification":{"configs":[channel]}});
    // Pre-discriminator snapshots still need their URL opened for migration.
    // They cannot deserialize as a delivery target without a type.
    if channel.get("type").is_some() {
        crate::channel_fields::stored(channel).ok_or(INVALID)?;
        crate::channel_fields::validate(channel)?;
    }
    transform(project, &mut copy, Open)?;
    Ok(copy["externalNotification"]["configs"][0].take())
}

/// Use the platform store in production and isolate test keys from user accounts.
fn store() -> &'static dyn CredentialStore {
    #[cfg(test)]
    {
        use crate::credential::tests::MemoryStore;
        use std::sync::LazyLock;
        static KEYS: LazyLock<MemoryStore> = LazyLock::new(Default::default);
        &*KEYS
    }
    #[cfg(not(test))]
    {
        use crate::keychain::OsCredentialStore;
        &OsCredentialStore
    }
}

#[cfg(test)]
mod tests {
    use super::seal::protect_inputs;
    use super::*;
    use crate::CommitError::Invalid;
    use base64::{engine::general_purpose::STANDARD, Engine};
    use serde_json::json;
    use Change::Replace;
    use Operation::{MigrateStored, Seal};

    #[test]
    fn missing_or_replaced_project_key_cannot_silently_rekey_a_live_snapshot() {
        let pin = ProjectKey::default();
        let config = json!({"preActions":[{"args":"private"}]});
        let saved = pin
            .prepare("isolated", None, &json!({}), Replace(config))
            .unwrap();
        store().delete("config-v2:isolated").unwrap();
        assert!(pin
            .prepare("isolated", None, &saved.config, Replace(json!({})))
            .is_err());
        assert!(store().get("config-v2:isolated").unwrap().is_none());
        store()
            .set("config-v2:isolated", &STANDARD.encode([0u8; 32]))
            .unwrap();
        assert!(pin
            .prepare("isolated", None, &saved.config, Replace(json!({})))
            .is_err());
    }

    #[test]
    fn closed_instances_use_the_same_input_protection_and_errors() {
        let pi = json!({"option":{"login":{"inputs":[{"name":"pin","password":true}]}}});
        let mut config = json!({"recentlyClosed":[{"tasks":[{"optionValues":{
            "login":{"values":{"pin":"sample"}}
        }}]}]});
        let skips = HashSet::new();
        let cipher = |locked| ConfigCipher::new(store(), "closed", Seal, &skips, locked);
        assert!(matches!(
            protect_inputs(&mut cipher(true), &pi, &mut config.clone()),
            Err(Invalid("mixedKeyRejected"))
        ));
        protect_inputs(&mut cipher(false), &pi, &mut config).unwrap();
        let login = &config["recentlyClosed"][0]["tasks"][0]["optionValues"]["login"];
        assert_eq!(login["values"]["pin"], "");
        assert!(login["encryptedValues"]["pin"]
            .as_str()
            .unwrap()
            .starts_with(PREFIX));
    }

    #[test]
    fn migrates_legacy_inputs_and_notifications_once() {
        let key = b"MXU-INPUT-Obsyc-login-pin";
        let bytes: Vec<_> = b"sample".iter().zip(key).map(|(a, b)| a ^ b).collect();
        let encoded = STANDARD.encode(bytes);
        let mut saved = json!({"globalOptionValues":{"login":{"encryptedValues":{"pin":encoded}}},
            "settings":{"externalNotification":{"configs":[{"id":"channel","url":"enc:v1:JSwhXT11e2YjMSIsJCUqYEQjFwA8DBA="}]}}});
        transform("Obsyc", &mut saved, MigrateStored).unwrap();
        let sealed = saved.clone();
        transform("Obsyc", &mut saved, MigrateStored).unwrap();
        assert_eq!(saved, sealed);
        let pin = saved["globalOptionValues"]["login"]["encryptedValues"]["pin"]
            .as_str()
            .unwrap();
        assert!(pin.starts_with(PREFIX));
        assert_eq!(
            input_secret("Obsyc", "login", "pin", pin).unwrap(),
            "sample"
        );
        assert!(input_secret("Obsyc", "other", "pin", pin).is_err());
        let target = &saved["settings"]["externalNotification"]["configs"][0];
        assert_eq!(
            notification("Obsyc", target).unwrap()["url"],
            "https://example.invalid"
        );
    }

    #[test]
    fn malformed_destination_cannot_be_persisted_or_opened_for_delivery() {
        let pin = ProjectKey::default();
        for key in ["botToken", "chatId", "messageThreadId"] {
            for invalid in [Value::Null, json!(12345), json!({"id":"private"})] {
                let mut channel = json!({"id":"tg", "type":"telegram"});
                channel[key] = invalid;
                assert!(notification("telegram-invalid", &channel).is_err());
                let config = json!({"settings":{"externalNotification":{"configs":[channel]}}});
                assert!(pin.prepare("telegram-invalid", None, &json!({}), Replace(config)).is_err());
            }
        }
        for key in ["deviceKey", "group", "level"] {
            for invalid in [Value::Null, json!(12345), json!({"id":"private"})] {
                let mut channel = json!({"id":"bk", "type":"bark"});
                channel[key] = invalid;
                assert!(notification("bark-invalid", &channel).is_err());
                let config = json!({"settings":{"externalNotification":{"configs":[channel]}}});
                assert!(pin.prepare("bark-invalid", None, &json!({}), Replace(config)).is_err());
            }
        }
        let bad_level = json!({"id":"bk", "type":"bark", "deviceKey":"SyntheticBarkDeviceKey22", "level":"urgent"});
        assert!(notification("bark-invalid", &bad_level).is_err());
    }

    #[test]
    fn bark_device_key_is_sealed_and_only_decrypted_for_delivery() {
        let pin = ProjectKey::default();
        let key = "SyntheticBarkDeviceKey22";
        let config = json!({"settings":{"externalNotification":{"delivery":{"enable":true},"configs":[{
            "id":"bk","type":"bark","enabled":true,"deviceKey":key,"group":"Obsyc","level":"timeSensitive"
        }]}}});
        let saved = pin
            .prepare("bark-secret-isolated", None, &json!({}), Replace(config))
            .unwrap();
        let stored = &saved.config["settings"]["externalNotification"]["configs"][0];
        let sealed = stored["deviceKey"].as_str().unwrap();
        assert!(sealed.starts_with(PREFIX));
        assert!(!sealed.contains(key));
        assert_eq!(
            notification("bark-secret-isolated", stored).unwrap()["deviceKey"],
            key
        );
        assert!(notification("another-project", stored).is_err());
    }

    #[test]
    fn serverchan_max_send_key_is_sealed_and_only_decrypted_for_delivery() {
        let pin = ProjectKey::default();
        let key = "scx-310529-Ab3Ab3Ab3Ab3Ab3Ab3Ab3Ab3";
        let config = json!({"settings":{"externalNotification":{"delivery":{"enable":true},"configs":[{
            "id":"scm","type":"serverChanMax","sendKey":key
        }]}}});
        let saved = pin
            .prepare(
                "serverchan-max-secret-isolated",
                None,
                &json!({}),
                Replace(config),
            )
            .unwrap();
        let stored = &saved.config["settings"]["externalNotification"]["configs"][0];
        let sealed = stored["sendKey"].as_str().unwrap();
        assert!(sealed.starts_with(PREFIX));
        assert!(!sealed.contains(key));
        assert_eq!(
            notification("serverchan-max-secret-isolated", stored).unwrap()["sendKey"],
            key
        );
        assert!(notification("another-project", stored).is_err());
    }
}

#[cfg(test)]
mod compatibility;

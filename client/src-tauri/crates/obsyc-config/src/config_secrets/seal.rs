//! Pin the project key and protect password inputs in the same transaction.
use super::{
    apply_reset_locked_with_snapshot, json_contains_sealed_prefix, prepare_reset_locked_with_store,
    seal_preserving_locked_with_store_and_view, store, ConfigCipher,
    ConfigContainer::{Instances, RecentlyClosed},
    Operation,
    Operation::{MigrateStored, Seal},
    SealPreservingOutcome, SecretLockStatus, INVALID,
};
use crate::{keychain::normalize_project, CommitError, CommitError::Invalid};
use serde_json::{Map, Value, Value::String as JsonString};
use std::{collections::HashSet, sync::OnceLock};
use Change::{Desktop, Replace, ResetLocked};

fn has_known_ciphertext(config: &Value) -> bool {
    use crate::future_channels::{has_hidden_values, mask};
    if has_hidden_values(&config["settings"]["externalNotification"]) {
        let mut known = config.clone();
        mask(&mut known);
        json_contains_sealed_prefix(&known)
    } else {
        json_contains_sealed_prefix(config)
    }
}

pub(crate) enum Change {
    Replace(Value),
    Desktop { config: Value, degraded: bool },
    ResetLocked,
}
pub(crate) struct Prepared {
    pub config: Value,
    pub status: SecretLockStatus,
    pub backup_required: bool,
}

#[derive(Default)]
pub(crate) struct ProjectKey(OnceLock<String>);
impl ProjectKey {
    pub(crate) fn migrate(
        &self,
        project: &str,
        pi: Option<&Value>,
        config: &mut Value,
    ) -> Result<(), String> {
        crate::future_channels::discard_runtime(config);
        let result = self
            .seal(project, pi, config, config.clone(), MigrateStored, None)
            .map_err(|err| err.to_string())?;
        *config = result.config;
        Ok(())
    }

    pub(crate) fn prepare(
        &self,
        project: &str,
        pi: Option<&Value>,
        baseline: &Value,
        change: Change,
    ) -> Result<Prepared, CommitError> {
        let (mut config, desktop) = match change {
            Replace(value) => (value, None),
            Desktop { config, degraded } => (config, Some(degraded)),
            ResetLocked => {
                let store = store();
                let locked = prepare_reset_locked_with_store(store, project, baseline)?;
                if !locked.has_locked_v2 {
                    return Err(Invalid("没有锁定的配置，请重新加载"));
                }
                let mut config = baseline.clone();
                apply_reset_locked_with_snapshot(store, project, &mut config, &locked);
                self.migrate(project, pi, &mut config)?;
                return Ok(Prepared {
                    config,
                    status: Default::default(),
                    backup_required: true,
                });
            }
        };
        crate::future_channels::preserve(baseline, &mut config)?;
        let result = self.seal(project, pi, baseline, config, Seal, desktop)?;
        Ok(Prepared {
            config: result.config,
            status: result.status,
            backup_required: result.deleted_locked_secrets || result.had_legacy_coexisting,
        })
    }

    fn seal(
        &self,
        project: &str,
        pi: Option<&Value>,
        baseline: &Value,
        config: Value,
        operation: Operation,
        desktop: Option<bool>,
    ) -> Result<SealPreservingOutcome, CommitError> {
        if let Some(channels) = config["settings"]["externalNotification"]["configs"].as_array() {
            for channel in channels {
                crate::channel_fields::validate(channel).map_err(Invalid)?;
            }
        }
        let account = format!("config-v2:{}", normalize_project(project));
        if let Some(pin) = self.0.get() {
            if store().get(&account)?.as_ref() != Some(pin) {
                return Err(Invalid(INVALID));
            }
        }
        let mut outcome = seal_preserving_locked_with_store_and_view(
            store(),
            project,
            baseline,
            config,
            operation,
            desktop.is_some(),
            desktop.unwrap_or(false),
        )
        .map_err(|err| Invalid(err.kind.as_code()))?;
        if let Some(pi) = pi {
            let skips = HashSet::new();
            let mut cipher = ConfigCipher::new(
                store(),
                project,
                Seal,
                &skips,
                !outcome.status.locked_secrets.is_empty(),
            );
            protect_inputs(&mut cipher, pi, &mut outcome.config)?;
        }
        if outcome.status.locked_secrets.is_empty() && has_known_ciphertext(&outcome.config)
        {
            let key = store().get(&account)?.ok_or(Invalid(INVALID))?;
            if self.0.get_or_init(|| key.clone()) != &key {
                return Err(Invalid(INVALID));
            }
        }
        Ok(outcome)
    }
}
/// Move old plaintext password values into authenticated storage, including global options.
pub(super) fn protect_inputs(
    cipher: &mut ConfigCipher<'_>,
    pi: &Value,
    config: &mut Value,
) -> Result<(), CommitError> {
    let Some(options) = pi["option"].as_object() else {
        return Ok(());
    };
    fn visit(
        cipher: &mut ConfigCipher<'_>,
        options: &Map<String, Value>,
        values: &mut Value,
    ) -> Result<(), CommitError> {
        for (key, saved) in values.as_object_mut().into_iter().flatten() {
            let Some(def) = options.get(key) else {
                continue;
            };
            for input in def["inputs"]
                .as_array()
                .into_iter()
                .flatten()
                .filter(|v| v["password"] == true)
            {
                let name = input["name"].as_str().ok_or(Invalid(INVALID))?;
                if !saved["values"][name]
                    .as_str()
                    .is_some_and(|v| !v.is_empty())
                {
                    continue;
                }
                let mut text = saved["values"][name].take();
                cipher
                    .field(&mut text, &super::locations::input_aad(key, name), "")
                    .map_err(|err| Invalid(err.kind.as_code()))?;
                saved["values"][name] = JsonString(String::new());
                if !saved["encryptedValues"].is_null() && !saved["encryptedValues"].is_object() {
                    return Err(Invalid(INVALID));
                }
                saved["encryptedValues"][name] = text;
            }
        }
        Ok(())
    }
    if let Some(global) = config.get_mut("globalOptionValues") {
        visit(cipher, options, global)?
    }
    for container in [Instances, RecentlyClosed] {
        for instance in config
            .get_mut(container.key())
            .and_then(Value::as_array_mut)
            .into_iter()
            .flatten()
        {
            for task in instance
                .get_mut("tasks")
                .and_then(Value::as_array_mut)
                .into_iter()
                .flatten()
            {
                if let Some(values) = task.get_mut("optionValues") {
                    visit(cipher, options, values)?
                }
            }
        }
    }
    Ok(())
}

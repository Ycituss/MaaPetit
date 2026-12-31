//! Traverse the persisted schema separately from the cipher and lock reconciliation.
use super::{
    crypto::{decrypt_legacy_secret, legacy_key, ConfigCipher},
    locations::{input_aad, notification_aad, special_task_field, PRE_ACTION_ARGS_AAD},
    proxy,
    Operation::{MigrateStored, Open},
    SecretError,
    SecretErrorKind::MalformedCiphertext,
    Value, EXTERNAL_NOTIFICATION_SECRET_FIELDS, INVALID, PREFIX,
};
use serde_json::Value::{Array, Object, String as JsonString};

impl ConfigCipher<'_> {
    pub(super) fn walk(
        &mut self,
        value: &mut Value,
        parent: &str,
        path: &str,
    ) -> Result<(), SecretError> {
        if path.is_empty() && proxy::protected_url(value).is_some() {
            self.field(
                &mut value["settings"]["proxy"]["url"],
                proxy::AAD,
                proxy::PATH,
            )?;
        }
        match value {
            Array(items) => {
                for (idx, item) in items.iter_mut().enumerate() {
                    let child_path = format!("{path}/{idx}");
                    self.walk(item, parent, &child_path)?;
                }
            }
            Object(map) => {
                if let Some(channels) = map
                    .get_mut("externalNotification")
                    .and_then(|v| v.get_mut("configs"))
                    .and_then(Value::as_array_mut)
                {
                    for (idx, channel) in channels.iter_mut().enumerate() {
                        if crate::future_channels::opaque(channel) {
                            continue;
                        }
                        let id = channel["id"].as_str().unwrap_or_default().to_owned();
                        for field in EXTERNAL_NOTIFICATION_SECRET_FIELDS {
                            let field_path =
                                format!("{path}/externalNotification/configs/{idx}/{field}");
                            if let Some(secret) = channel.get_mut(field) {
                                if let Some(payload) = secret
                                    .as_str()
                                    .and_then(|text| text.strip_prefix("enc:v1:"))
                                {
                                    let key = legacy_key("MXU-NOTIFICATION", self.project);
                                    *secret =
                                        JsonString(decrypt_legacy_secret(payload, &key).map_err(
                                            |_| SecretError::new(MalformedCiphertext, INVALID),
                                        )?);
                                }
                                self.field(
                                    secret,
                                    &notification_aad(&id, field),
                                    &field_path,
                                )?;
                            }
                        }
                    }
                }
                if let Some(Object(mut inputs)) = map.remove("encryptedValues") {
                    for (name, secret) in &mut inputs {
                        let field_path = format!("{path}/encryptedValues/{name}");
                        if self.skip_paths.contains(&field_path) {
                            continue;
                        }
                        if self.operation == Open
                            && !secret.as_str().is_some_and(|s| s.starts_with(PREFIX))
                        {
                            continue;
                        }
                        if self.operation == MigrateStored {
                            if let Some(legacy) = secret.as_str().filter(|s| !s.starts_with(PREFIX))
                            {
                                if self.forbid_new_encryption {
                                    return Err(SecretError::mixed_key_rejected());
                                }
                                let key = format!(
                                    "{}-{parent}-{name}",
                                    legacy_key("MXU-INPUT", self.project)
                                );
                                *secret =
                                    JsonString(decrypt_legacy_secret(legacy, &key).map_err(
                                        |_| SecretError::new(MalformedCiphertext, INVALID),
                                    )?);
                            }
                        }
                        self.field(secret, &input_aad(parent, name), &field_path)?;
                        if self.operation == Open {
                            let values =
                                map.entry("values").or_insert_with(|| serde_json::json!({}));
                            values
                                .as_object_mut()
                                .ok_or_else(|| SecretError::new(MalformedCiphertext, INVALID))?
                                .insert(name.clone(), secret.take());
                        }
                    }
                    inputs.retain(|_, secret| !secret.is_null());
                    if !inputs.is_empty() {
                        map.insert("encryptedValues".into(), Object(inputs));
                    }
                }
                if let Some(name) = special_task_field(parent) {
                    let field_path = format!("{path}/values/{name}");
                    if let Some(field) = map.get_mut("values").and_then(|v| v.get_mut(name)) {
                        self.field(field, parent, &field_path)?;
                    }
                }
                for (name, child) in map {
                    let child_path = format!("{path}/{name}");
                    match name.as_str() {
                        "args" if matches!(parent, "preAction" | "preActions") => {
                            self.field(child, PRE_ACTION_ARGS_AAD, &child_path)?
                        }
                        "externalNotification" | "encryptedValues" => (),
                        _ => self.walk(child, name, &child_path)?,
                    }
                }
            }
            _ => (),
        }
        Ok(())
    }
}

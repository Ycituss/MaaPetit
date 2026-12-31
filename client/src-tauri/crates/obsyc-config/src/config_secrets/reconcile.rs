//! Save-time locked-field backfill and single-KEK preservation.
use super::{
    crypto::ConfigCipher,
    locations::{
        parse_legacy_channel_index, preaction_key_for_array, special_task_field, FieldAddress,
        LogicalSecretKey,
    },
    locked::{inspect_locked_with_store, scan_locked_snapshot_with_slot, LockedSnapshot},
    proxy,
    ConfigContainer::{Instances, RecentlyClosed},
    Operation,
    Operation::Seal,
    SecretError, SecretLockStatus, EXTERNAL_NOTIFICATION_SECRET_FIELDS, LEGACY_PREACTION_KEY,
};
use crate::keychain::CredentialStore;
use crate::redact::remove_legacy_webhooks;
use serde_json::{Value, Value::String as JsonString};
use std::collections::{HashMap, HashSet};
use LogicalSecretKey::{
    ExternalNotification as ExternalNotificationKey,
    GlobalPasswordOption as GlobalPasswordOptionKey, PasswordOption as PasswordOptionKey,
    PreAction as PreActionKey, SpecialTask as SpecialTaskKey,
};

/// Result of sealing while preserving locked `enc:v2:` ciphertexts.
#[derive(Debug)]
pub(super) struct SealPreservingOutcome {
    pub(super) config: Value,
    pub(super) status: SecretLockStatus,
    pub(super) deleted_locked_secrets: bool,
    pub(super) had_legacy_coexisting: bool,
}

/// Seal or migrate `incoming` while preserving any locked `enc:v2:` secrets from `baseline`
/// and enforcing the single-KEK invariant.
#[cfg(test)]
pub(super) fn seal_preserving_locked_with_store(
    store: &dyn CredentialStore,
    project: &str,
    baseline: &Value,
    incoming: Value,
    operation: Operation,
    allow_delete_locked: bool,
) -> Result<SealPreservingOutcome, SecretError> {
    seal_preserving_locked_with_store_and_view(
        store,
        project,
        baseline,
        incoming,
        operation,
        allow_delete_locked,
        false,
    )
}

fn backfill_encrypted_input(
    opt_val: &mut Value,
    input_name: &str,
    raw_value: String,
    matched_key: LogicalSecretKey,
    address: FieldAddress,
    matched_keys: &mut HashSet<LogicalSecretKey>,
    skip_paths: &mut HashSet<String>,
) -> Result<(), SecretError> {
    let current_enc = opt_val
        .get("encryptedValues")
        .and_then(|e| e.get(input_name))
        .and_then(Value::as_str)
        .unwrap_or_default();
    let current_plain = opt_val
        .get("values")
        .and_then(|v| v.get(input_name))
        .and_then(Value::as_str)
        .unwrap_or_default();
    if !current_plain.is_empty() || (!current_enc.is_empty() && current_enc != raw_value) {
        return Err(SecretError::mixed_key_rejected());
    }
    if let Some(opt_obj) = opt_val.as_object_mut() {
        let enc_map = opt_obj
            .entry("encryptedValues")
            .or_insert_with(|| serde_json::json!({}));
        if let Some(enc_obj) = enc_map.as_object_mut() {
            enc_obj.insert(input_name.to_owned(), JsonString(raw_value));
            matched_keys.insert(matched_key);
            skip_paths.insert(address.skip_path());
        }
    }
    Ok(())
}

fn backfill_notifications(
    baseline: &Value,
    incoming: &mut Value,
    legacy_slots: &HashMap<usize, usize>,
    snap: &LockedSnapshot,
    matched_keys: &mut HashSet<LogicalSecretKey>,
    skip_paths: &mut HashSet<String>,
) -> Result<(), SecretError> {
    // Never collapse two locked records onto the same explicit key.
    let mut explicit = HashSet::new();
    if let Some(channels) = baseline
        .pointer("/settings/externalNotification/configs")
        .and_then(Value::as_array)
    {
        for id in channels
            .iter()
            .filter_map(|c| c["id"].as_str())
            .filter(|s| !s.is_empty())
        {
            if !explicit.insert(id)
                && snap.records.keys().any(|key| {
                    matches!(key, ExternalNotificationKey { channel_id, .. } if channel_id == id)
                })
            {
                return Err(SecretError::mixed_key_rejected());
            }
        }
    }
    let Some(channels) = incoming
        .pointer_mut("/settings/externalNotification/configs")
        .and_then(Value::as_array_mut)
    else {
        return Ok(());
    };
    for (idx, channel) in channels.iter_mut().enumerate() {
        if crate::future_channels::opaque(channel) {
            continue;
        }
        let raw_channel_id = channel["id"].as_str().unwrap_or_default().to_string();
        let (channel_id, empty_id_index) = if let Some(orig_idx) =
            legacy_slots.get(&idx).copied().or_else(|| {
                parse_legacy_channel_index(&raw_channel_id)
                    .filter(|_| !explicit.contains(raw_channel_id.as_str()))
            }) {
            if let Some(obj) = channel.as_object_mut() {
                obj.insert("id".into(), JsonString(String::new()));
            }
            (String::new(), Some(orig_idx))
        } else {
            let empty_idx = raw_channel_id.is_empty().then_some(idx);
            (raw_channel_id, empty_idx)
        };
        for field in EXTERNAL_NOTIFICATION_SECRET_FIELDS {
            let key = ExternalNotificationKey {
                channel_id: channel_id.clone(),
                empty_id_index,
                field: field.to_owned(),
            };
            let Some((matched_key, rec)) = snap.lookup(&key) else {
                continue;
            };
            if matched_keys.contains(&matched_key) {
                return Err(SecretError::mixed_key_rejected());
            }
            let current = channel
                .get(field)
                .and_then(Value::as_str)
                .unwrap_or_default();
            if current.is_empty() || current == rec.raw_value {
                if let Some(obj) = channel.as_object_mut() {
                    obj.insert(field.to_owned(), JsonString(rec.raw_value.clone()));
                    matched_keys.insert(matched_key);
                    skip_paths.insert(
                        FieldAddress::ExternalNotification { index: idx, field }.skip_path(),
                    );
                }
            } else {
                return Err(SecretError::mixed_key_rejected());
            }
        }
    }
    Ok(())
}

fn backfill_containers(
    incoming: &mut Value,
    snap: &LockedSnapshot,
    matched_keys: &mut HashSet<LogicalSecretKey>,
    skip_paths: &mut HashSet<String>,
) -> Result<(), SecretError> {
    for container in [Instances, RecentlyClosed] {
        let Some(instances) = incoming
            .get_mut(container.key())
            .and_then(Value::as_array_mut)
        else {
            continue;
        };
        for (inst_idx, inst) in instances.iter_mut().enumerate() {
            let instance_id = inst["id"].as_str().unwrap_or_default().to_string();

            if let Some(pre_action) = inst.get_mut("preAction").and_then(Value::as_object_mut) {
                let key = PreActionKey {
                    container,
                    instance_id: instance_id.clone(),
                    action_key: LEGACY_PREACTION_KEY.to_owned(),
                };
                if let Some((matched_key, rec)) = snap.lookup(&key) {
                    let current = pre_action
                        .get("args")
                        .and_then(Value::as_str)
                        .unwrap_or_default();
                    if current.is_empty() || current == rec.raw_value {
                        pre_action.insert("args".into(), JsonString(rec.raw_value.clone()));
                        matched_keys.insert(matched_key);
                        skip_paths.insert(
                            FieldAddress::PreActionSingular {
                                container,
                                inst_idx,
                            }
                            .skip_path(),
                        );
                    } else {
                        return Err(SecretError::mixed_key_rejected());
                    }
                }
            }

            if let Some(actions) = inst.get_mut("preActions").and_then(Value::as_array_mut) {
                for (act_idx, action) in actions.iter_mut().enumerate() {
                    let (action_key, _) = preaction_key_for_array(action, act_idx);
                    let key = PreActionKey {
                        container,
                        instance_id: instance_id.clone(),
                        action_key,
                    };
                    if let Some((matched_key, rec)) = snap.lookup(&key) {
                        let current = action
                            .get("args")
                            .and_then(Value::as_str)
                            .unwrap_or_default();
                        if current.is_empty() || current == rec.raw_value {
                            if let Some(obj) = action.as_object_mut() {
                                obj.insert("args".into(), JsonString(rec.raw_value.clone()));
                                matched_keys.insert(matched_key);
                                skip_paths.insert(
                                    FieldAddress::PreActionArray {
                                        container,
                                        inst_idx,
                                        act_idx,
                                    }
                                    .skip_path(),
                                );
                            }
                        } else {
                            return Err(SecretError::mixed_key_rejected());
                        }
                    }
                }
            }

            let Some(tasks) = inst.get_mut("tasks").and_then(Value::as_array_mut) else {
                continue;
            };
            for (task_idx, task) in tasks.iter_mut().enumerate() {
                let task_id = task["id"].as_str().unwrap_or_default().to_string();
                let mut pw_by_opt: HashMap<(String, String), (LogicalSecretKey, String)> =
                    HashMap::new();
                for (k, rec) in &snap.records {
                    if let PasswordOptionKey {
                        container: rec_container,
                        instance_id: rid,
                        task_id: rtid,
                        option_key: rok,
                        input_name,
                    } = k
                    {
                        if rid == &instance_id && rtid == &task_id {
                            let pair = (rok.clone(), input_name.clone());
                            if *rec_container == container || !pw_by_opt.contains_key(&pair) {
                                pw_by_opt.insert(pair, (k.clone(), rec.raw_value.clone()));
                            }
                        }
                    }
                }
                if !pw_by_opt.is_empty() {
                    if let Some(task_obj) = task.as_object_mut() {
                        let opts_val = task_obj
                            .entry("optionValues")
                            .or_insert_with(|| serde_json::json!({}));
                        if let Some(opts_map) = opts_val.as_object_mut() {
                            for (opt_key, _) in pw_by_opt.keys() {
                                opts_map.entry(opt_key.clone()).or_insert_with(
                                    || serde_json::json!({ "type": "input", "values": {} }),
                                );
                            }
                        }
                    }
                }
                let Some(opts) = task.get_mut("optionValues").and_then(Value::as_object_mut) else {
                    continue;
                };
                for (opt_key, opt_val) in opts {
                    if let Some(field) = special_task_field(opt_key) {
                        let key = SpecialTaskKey {
                            container,
                            instance_id: instance_id.clone(),
                            task_id: task_id.clone(),
                            option_key: opt_key.clone(),
                            field: field.to_owned(),
                        };
                        if let Some((matched_key, rec)) = snap.lookup(&key) {
                            let current = opt_val
                                .get("values")
                                .and_then(|v| v.get(field))
                                .and_then(Value::as_str)
                                .unwrap_or_default();
                            if current.is_empty() || current == rec.raw_value {
                                if let Some(opt_obj) = opt_val.as_object_mut() {
                                    let vals = opt_obj
                                        .entry("values")
                                        .or_insert_with(|| serde_json::json!({}));
                                    if let Some(vals_obj) = vals.as_object_mut() {
                                        vals_obj.insert(
                                            field.to_owned(),
                                            JsonString(rec.raw_value.clone()),
                                        );
                                        matched_keys.insert(matched_key);
                                        skip_paths.insert(
                                            FieldAddress::SpecialTask {
                                                container,
                                                inst_idx,
                                                task_idx,
                                                option_key: opt_key.clone(),
                                                field,
                                            }
                                            .skip_path(),
                                        );
                                    }
                                }
                            } else {
                                return Err(SecretError::mixed_key_rejected());
                            }
                        }
                    }
                    let matching_pw_keys: Vec<(LogicalSecretKey, String, String)> = pw_by_opt
                        .iter()
                        .filter(|((rok, _), _)| rok == opt_key)
                        .map(|((_, input_name), (k, raw_value))| {
                            (k.clone(), input_name.clone(), raw_value.clone())
                        })
                        .collect();
                    for (matched_key, input_name, raw_value) in matching_pw_keys {
                        let address = FieldAddress::TaskPasswordOption {
                            container,
                            inst_idx,
                            task_idx,
                            option_key: opt_key.clone(),
                            input_name: input_name.clone(),
                        };
                        backfill_encrypted_input(
                            opt_val,
                            &input_name,
                            raw_value,
                            matched_key,
                            address,
                            matched_keys,
                            skip_paths,
                        )?;
                    }
                }
            }
        }
    }
    Ok(())
}

fn backfill_global_options(
    incoming: &mut Value,
    snap: &LockedSnapshot,
    matched_keys: &mut HashSet<LogicalSecretKey>,
    skip_paths: &mut HashSet<String>,
) -> Result<(), SecretError> {
    let global_pw_records: Vec<(LogicalSecretKey, String, String, String)> = snap
        .records
        .iter()
        .filter_map(|(k, rec)| match k {
            GlobalPasswordOptionKey {
                option_key,
                input_name,
            } => Some((
                k.clone(),
                option_key.clone(),
                input_name.clone(),
                rec.raw_value.clone(),
            )),
            _ => None,
        })
        .collect();
    if global_pw_records.is_empty() {
        return Ok(());
    }
    let Some(root_obj) = incoming.as_object_mut() else {
        return Ok(());
    };
    let global_val = root_obj
        .entry("globalOptionValues")
        .or_insert_with(|| serde_json::json!({}));
    let Some(global_opts) = global_val.as_object_mut() else {
        return Ok(());
    };
    for (matched_key, opt_key, input_name, raw_value) in global_pw_records {
        let opt_val = global_opts
            .entry(opt_key.clone())
            .or_insert_with(|| serde_json::json!({ "type": "input", "values": {} }));
        let address = FieldAddress::GlobalPasswordOption {
            option_key: opt_key.clone(),
            input_name: input_name.clone(),
        };
        backfill_encrypted_input(
            opt_val,
            &input_name,
            raw_value,
            matched_key,
            address,
            matched_keys,
            skip_paths,
        )?;
    }
    Ok(())
}

pub(super) fn seal_preserving_locked_with_store_and_view(
    store: &dyn CredentialStore,
    project: &str,
    baseline: &Value,
    mut incoming: Value,
    operation: Operation,
    allow_delete_locked: bool,
    client_in_degraded_view: bool,
) -> Result<SealPreservingOutcome, SecretError> {
    remove_legacy_webhooks(&mut incoming);
    // Consume the original slot only at the desktop save boundary. A user
    // supplied ID that looks like an old placeholder still owns its own AAD.
    let mut legacy_slots = HashMap::new();
    if let Some(channels) = incoming
        .pointer_mut("/settings/externalNotification/configs")
        .and_then(Value::as_array_mut)
    {
        for (index, channel) in channels.iter_mut().enumerate() {
            if crate::future_channels::opaque(channel) {
                continue;
            }
            let slot = channel
                .as_object_mut()
                .and_then(|c| c.remove("legacyChannelIndex"));
            if let Some(slot) = slot
                .and_then(|v| v.as_u64())
                .filter(|_| channel["id"] == "")
            {
                legacy_slots.insert(index, slot as usize);
            }
        }
    }
    let (snap, slot) = scan_locked_snapshot_with_slot(store, project, baseline);
    if !snap.has_locked_v2 {
        if client_in_degraded_view
            && operation == Seal
            && (snap.decrypted_v2_count > 0 || snap.has_legacy_candidates)
        {
            return Err(SecretError::stale_degraded_view());
        }
        let empty_skips = HashSet::new();
        let mut cipher =
            ConfigCipher::with_cipher_slot(store, project, operation, &empty_skips, false, slot);
        cipher.walk(&mut incoming, "", "")?;
        return Ok(SealPreservingOutcome {
            config: incoming,
            status: SecretLockStatus::default(),
            deleted_locked_secrets: false,
            had_legacy_coexisting: false,
        });
    }

    let mut skip_paths: HashSet<String> = HashSet::new();
    let mut matched_keys: HashSet<LogicalSecretKey> = HashSet::new();

    if let Some(record) = snap.records.get(&LogicalSecretKey::Proxy) {
        let supplied = incoming
            .pointer(proxy::PATH)
            .and_then(Value::as_str)
            .unwrap_or_default();
        if supplied == record.raw_value || (supplied.is_empty() && !record.is_legacy_coexisting) {
            if !record.is_legacy_coexisting && supplied.is_empty() && !allow_delete_locked {
                return Err(SecretError::locked_delete_forbidden());
            }
            incoming["settings"]["proxy"] = baseline["settings"]["proxy"].clone();
            skip_paths.insert(FieldAddress::Proxy.skip_path());
            matched_keys.insert(LogicalSecretKey::Proxy);
        } else if !record.is_legacy_coexisting {
            return Err(SecretError::mixed_key_rejected());
        }
    }

    backfill_notifications(
        baseline,
        &mut incoming,
        &legacy_slots,
        &snap,
        &mut matched_keys,
        &mut skip_paths,
    )?;
    backfill_containers(&mut incoming, &snap, &mut matched_keys, &mut skip_paths)?;
    backfill_global_options(&mut incoming, &snap, &mut matched_keys, &mut skip_paths)?;

    let deleted_any_locked_v2 = snap
        .records
        .iter()
        .any(|(k, rec)| !rec.is_legacy_coexisting && !matched_keys.contains(k));
    if !allow_delete_locked && deleted_any_locked_v2 {
        return Err(SecretError::locked_delete_forbidden());
    }

    let has_remaining_locked_v2 = snap
        .records
        .iter()
        .any(|(k, rec)| !rec.is_legacy_coexisting && matched_keys.contains(k));

    let mut cipher = ConfigCipher::with_cipher_slot(
        store,
        project,
        operation,
        &skip_paths,
        has_remaining_locked_v2,
        slot,
    );
    cipher.walk(&mut incoming, "", "")?;

    let post_status = if has_remaining_locked_v2 {
        inspect_locked_with_store(store, project, &incoming)
    } else {
        SecretLockStatus::default()
    };

    Ok(SealPreservingOutcome {
        config: incoming,
        status: post_status,
        deleted_locked_secrets: deleted_any_locked_v2,
        had_legacy_coexisting: snap.has_legacy_coexisting,
    })
}

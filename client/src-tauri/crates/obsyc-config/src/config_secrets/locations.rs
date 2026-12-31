//! Shared secret field locations used by scanning, masking, locked-field merging and reset.
use super::{
    proxy, ConfigContainer,
    ConfigContainer::{Instances, RecentlyClosed},
    LockedSecretScope,
    LockedSecretScope::{
        ExternalNotification as ExternalNotificationScope,
        GlobalPasswordOption as GlobalPasswordOptionScope, PasswordOption as PasswordOptionScope,
        PreAction as PreActionScope, SpecialTask as SpecialTaskScope,
    },
    EXTERNAL_NOTIFICATION_SECRET_FIELDS, LEGACY_CHANNEL_INDEX_PREFIX,
    LEGACY_PREACTION_INDEX_PREFIX, LEGACY_PREACTION_KEY,
};
use serde_json::{
    Value,
    Value::{Bool, String as JsonString},
};
use LogicalSecretKey::{
    ExternalNotification as ExternalNotificationKey,
    GlobalPasswordOption as GlobalPasswordOptionKey, PasswordOption as PasswordOptionKey,
    PreAction as PreActionKey, SpecialTask as SpecialTaskKey,
};

pub(super) const PRE_ACTION_ARGS_AAD: &str = "preActions:args";

pub(super) fn notification_aad(channel_id: &str, field: &str) -> String {
    format!("notification:{channel_id}:{field}")
}

pub(super) fn input_aad(option: &str, name: &str) -> String {
    format!("input:{option}:{name}")
}

pub(super) fn parse_legacy_channel_index(id: &str) -> Option<usize> {
    id.strip_prefix(LEGACY_CHANNEL_INDEX_PREFIX)?
        .strip_suffix("__")?
        .parse()
        .ok()
}

pub(super) fn preaction_key_for_array(action: &Value, index: usize) -> (String, bool) {
    match action
        .get("id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        Some(id) => (id.to_string(), false),
        None => (format!("{LEGACY_PREACTION_INDEX_PREFIX}{index}__"), true),
    }
}

pub(super) fn special_task_field(option_key: &str) -> Option<&'static str> {
    match option_key {
        "__MXU_WEBHOOK_OPTION__" => Some("url"),
        "__MXU_LAUNCH_OPTION__" => Some("args"),
        _ => None,
    }
}

pub(super) fn special_task_entry(option_key: &str) -> &'static str {
    match option_key {
        "__MXU_WEBHOOK_OPTION__" => "MXU_WEBHOOK",
        "__MXU_LAUNCH_OPTION__" => "MXU_LAUNCH",
        _ => "",
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) enum LogicalSecretKey {
    Proxy,
    ExternalNotification {
        channel_id: String,
        /// Only used when channel_id is empty (missing id on disk)
        empty_id_index: Option<usize>,
        field: String,
    },
    SpecialTask {
        container: ConfigContainer,
        instance_id: String,
        task_id: String,
        option_key: String,
        field: String,
    },
    PreAction {
        container: ConfigContainer,
        instance_id: String,
        action_key: String,
    },
    PasswordOption {
        container: ConfigContainer,
        instance_id: String,
        task_id: String,
        option_key: String,
        input_name: String,
    },
    GlobalPasswordOption {
        option_key: String,
        input_name: String,
    },
}

impl LogicalSecretKey {
    pub(super) fn other_container(&self) -> Option<Self> {
        let flip = |c: ConfigContainer| match c {
            Instances => RecentlyClosed,
            RecentlyClosed => Instances,
        };
        match self {
            SpecialTaskKey {
                container,
                instance_id,
                task_id,
                option_key,
                field,
            } => Some(SpecialTaskKey {
                container: flip(*container),
                instance_id: instance_id.clone(),
                task_id: task_id.clone(),
                option_key: option_key.clone(),
                field: field.clone(),
            }),
            PreActionKey {
                container,
                instance_id,
                action_key,
            } => Some(PreActionKey {
                container: flip(*container),
                instance_id: instance_id.clone(),
                action_key: action_key.clone(),
            }),
            PasswordOptionKey {
                container,
                instance_id,
                task_id,
                option_key,
                input_name,
            } => Some(PasswordOptionKey {
                container: flip(*container),
                instance_id: instance_id.clone(),
                task_id: task_id.clone(),
                option_key: option_key.clone(),
                input_name: input_name.clone(),
            }),
            _ => None,
        }
    }
}

/// Typed address of a single secret slot inside a config document.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum FieldAddress {
    Proxy,
    ExternalNotification {
        index: usize,
        field: &'static str,
    },
    PreActionSingular {
        container: ConfigContainer,
        inst_idx: usize,
    },
    PreActionArray {
        container: ConfigContainer,
        inst_idx: usize,
        act_idx: usize,
    },
    SpecialTask {
        container: ConfigContainer,
        inst_idx: usize,
        task_idx: usize,
        option_key: String,
        field: &'static str,
    },
    TaskPasswordOption {
        container: ConfigContainer,
        inst_idx: usize,
        task_idx: usize,
        option_key: String,
        input_name: String,
    },
    GlobalPasswordOption {
        option_key: String,
        input_name: String,
    },
}

fn instance_mut(
    config: &mut Value,
    container: ConfigContainer,
    inst_idx: usize,
) -> Option<&mut Value> {
    config
        .get_mut(container.key())?
        .as_array_mut()?
        .get_mut(inst_idx)
}

fn task_option_mut<'a>(
    config: &'a mut Value,
    container: ConfigContainer,
    inst_idx: usize,
    task_idx: usize,
    option_key: &str,
) -> Option<&'a mut Value> {
    instance_mut(config, container, inst_idx)?
        .get_mut("tasks")?
        .as_array_mut()?
        .get_mut(task_idx)?
        .get_mut("optionValues")?
        .get_mut(option_key)
}

fn notification_channel_mut(config: &mut Value, index: usize) -> Option<&mut Value> {
    config
        .get_mut("settings")?
        .get_mut("externalNotification")?
        .get_mut("configs")?
        .as_array_mut()?
        .get_mut(index)
}

impl FieldAddress {
    /// Path format shared with `ConfigCipher::walk` skip checks.
    pub(super) fn skip_path(&self) -> String {
        match self {
            Self::Proxy => proxy::PATH.to_owned(),
            Self::ExternalNotification { index, field } => {
                format!("/settings/externalNotification/configs/{index}/{field}")
            }
            Self::PreActionSingular { container, inst_idx } => {
                format!("/{}/{inst_idx}/preAction/args", container.key())
            }
            Self::PreActionArray {
                container,
                inst_idx,
                act_idx,
            } => format!("/{}/{inst_idx}/preActions/{act_idx}/args", container.key()),
            Self::SpecialTask {
                container,
                inst_idx,
                task_idx,
                option_key,
                field,
            } => format!(
                "/{}/{inst_idx}/tasks/{task_idx}/optionValues/{option_key}/values/{field}",
                container.key()
            ),
            Self::TaskPasswordOption {
                container,
                inst_idx,
                task_idx,
                option_key,
                input_name,
            } => format!(
                "/{}/{inst_idx}/tasks/{task_idx}/optionValues/{option_key}/encryptedValues/{input_name}",
                container.key()
            ),
            Self::GlobalPasswordOption {
                option_key,
                input_name,
            } => format!("/globalOptionValues/{option_key}/encryptedValues/{input_name}"),
        }
    }

    /// Blank a locked field for a degraded desktop open view.
    pub(super) fn mask_in(&self, config: &mut Value) {
        match self {
            Self::Proxy => {
                if let Some(slot) = config
                    .get_mut("settings")
                    .and_then(|s| s.get_mut("proxy"))
                    .and_then(|p| p.get_mut("url"))
                {
                    *slot = JsonString(String::new());
                }
            }
            Self::ExternalNotification { index, field } => {
                if let Some(slot) =
                    notification_channel_mut(config, *index).and_then(|c| c.get_mut(*field))
                {
                    *slot = JsonString(String::new());
                }
            }
            Self::PreActionSingular {
                container,
                inst_idx,
            } => {
                if let Some(slot) = instance_mut(config, *container, *inst_idx)
                    .and_then(|i| i.get_mut("preAction"))
                    .and_then(|a| a.get_mut("args"))
                {
                    *slot = JsonString(String::new());
                }
            }
            Self::PreActionArray {
                container,
                inst_idx,
                act_idx,
            } => {
                if let Some(slot) = instance_mut(config, *container, *inst_idx)
                    .and_then(|i| i.get_mut("preActions"))
                    .and_then(Value::as_array_mut)
                    .and_then(|a| a.get_mut(*act_idx))
                    .and_then(|a| a.get_mut("args"))
                {
                    *slot = JsonString(String::new());
                }
            }
            Self::SpecialTask {
                container,
                inst_idx,
                task_idx,
                option_key,
                field,
            } => {
                if let Some(slot) =
                    task_option_mut(config, *container, *inst_idx, *task_idx, option_key)
                        .and_then(|o| o.get_mut("values"))
                        .and_then(|v| v.get_mut(*field))
                {
                    *slot = JsonString(String::new());
                }
            }
            Self::TaskPasswordOption {
                container,
                inst_idx,
                task_idx,
                option_key,
                input_name,
            } => {
                if let Some(opt) =
                    task_option_mut(config, *container, *inst_idx, *task_idx, option_key)
                {
                    mask_encrypted_input(opt, input_name);
                }
            }
            Self::GlobalPasswordOption {
                option_key,
                input_name,
            } => {
                if let Some(opt) = config
                    .get_mut("globalOptionValues")
                    .and_then(|o| o.get_mut(option_key))
                {
                    mask_encrypted_input(opt, input_name);
                }
            }
        }
    }

    /// Clear a locked v2 field in place during explicit reset.
    pub(super) fn reset_in(&self, config: &mut Value) {
        match self {
            Self::Proxy => {
                if let Some(settings) = config.get_mut("settings").and_then(Value::as_object_mut) {
                    settings.remove("proxy");
                }
            }
            Self::ExternalNotification { index, field } => {
                if let Some(channel) = notification_channel_mut(config, *index) {
                    let policy = crate::channel_fields::stored(channel);
                    if let Some(slot) = channel.get_mut(*field) {
                        *slot = JsonString(String::new());
                    }
                    if policy
                        .as_ref()
                        .is_none_or(|fields| fields.requires_reset(field))
                    {
                        if let Some(obj) = channel.as_object_mut() {
                            obj.insert("enabled".into(), Bool(false));
                        }
                    }
                }
            }
            Self::PreActionSingular { .. }
            | Self::PreActionArray { .. }
            | Self::SpecialTask { .. } => self.mask_in(config),
            Self::TaskPasswordOption {
                container,
                inst_idx,
                task_idx,
                option_key,
                input_name,
            } => {
                if let Some(opt) =
                    task_option_mut(config, *container, *inst_idx, *task_idx, option_key)
                {
                    reset_encrypted_input(opt, input_name);
                }
            }
            Self::GlobalPasswordOption {
                option_key,
                input_name,
            } => {
                if let Some(opt) = config
                    .get_mut("globalOptionValues")
                    .and_then(|o| o.get_mut(option_key))
                {
                    reset_encrypted_input(opt, input_name);
                }
            }
        }
    }
}

fn mask_encrypted_input(opt_val: &mut Value, input_name: &str) {
    if let Some(enc_map) = opt_val
        .get_mut("encryptedValues")
        .and_then(Value::as_object_mut)
    {
        enc_map.remove(input_name);
    }
    if let Some(vals) = opt_val.get_mut("values").and_then(Value::as_object_mut) {
        vals.insert(input_name.to_owned(), JsonString(String::new()));
    }
}

fn reset_encrypted_input(opt_val: &mut Value, input_name: &str) {
    let empty = opt_val
        .get_mut("encryptedValues")
        .and_then(Value::as_object_mut)
        .is_some_and(|enc_map| {
            enc_map.remove(input_name);
            enc_map.is_empty()
        });
    if empty {
        if let Some(obj) = opt_val.as_object_mut() {
            obj.remove("encryptedValues");
        }
    }
}

/// One located secret field in canonical traversal order.
pub(super) struct SecretLocation {
    pub(super) key: LogicalSecretKey,
    pub(super) scope: LockedSecretScope,
    pub(super) field: String,
    pub(super) aad: String,
    pub(super) raw: String,
    pub(super) address: FieldAddress,
}

/// Collect every protected credential field in deterministic order across all config scopes.
pub(super) fn collect(config: &Value) -> Vec<SecretLocation> {
    let mut locations = Vec::new();
    if let Some(raw) = proxy::protected_url(config) {
        locations.push(SecretLocation {
            key: LogicalSecretKey::Proxy,
            scope: LockedSecretScope::Proxy,
            field: "url".to_owned(),
            aad: proxy::AAD.to_owned(),
            raw: raw.to_owned(),
            address: FieldAddress::Proxy,
        });
    }
    collect_notifications(config, &mut locations);
    for container in [Instances, RecentlyClosed] {
        collect_container(config, container, &mut locations);
    }
    collect_global_options(config, &mut locations);
    locations
}

fn collect_notifications(config: &Value, out: &mut Vec<SecretLocation>) {
    let Some(channels) = config
        .pointer("/settings/externalNotification/configs")
        .and_then(Value::as_array)
    else {
        return;
    };
    for (idx, channel) in channels.iter().enumerate() {
        if crate::future_channels::opaque(channel) {
            continue;
        }
        let channel_id = channel["id"].as_str().unwrap_or_default().to_string();
        let empty_id_index = channel_id.is_empty().then_some(idx);
        for field in EXTERNAL_NOTIFICATION_SECRET_FIELDS {
            if let Some(raw) = channel.get(field).and_then(Value::as_str) {
                out.push(SecretLocation {
                    key: ExternalNotificationKey {
                        channel_id: channel_id.clone(),
                        empty_id_index,
                        field: field.to_owned(),
                    },
                    scope: ExternalNotificationScope {
                        channel_id: channel_id.clone(),
                        index: idx,
                    },
                    field: field.to_owned(),
                    aad: notification_aad(&channel_id, field),
                    raw: raw.to_owned(),
                    address: FieldAddress::ExternalNotification { index: idx, field },
                });
            }
        }
    }
}

fn collect_container(config: &Value, container: ConfigContainer, out: &mut Vec<SecretLocation>) {
    let Some(instances) = config.get(container.key()).and_then(Value::as_array) else {
        return;
    };
    for (inst_idx, inst) in instances.iter().enumerate() {
        let instance_id = inst["id"].as_str().unwrap_or_default().to_string();
        if let Some(raw) = inst.pointer("/preAction/args").and_then(Value::as_str) {
            out.push(SecretLocation {
                key: PreActionKey {
                    container,
                    instance_id: instance_id.clone(),
                    action_key: LEGACY_PREACTION_KEY.to_owned(),
                },
                scope: PreActionScope {
                    container,
                    instance_id: instance_id.clone(),
                    action_key: LEGACY_PREACTION_KEY.to_owned(),
                    legacy_without_id: true,
                    index: 0,
                },
                field: "args".to_owned(),
                aad: PRE_ACTION_ARGS_AAD.to_owned(),
                raw: raw.to_owned(),
                address: FieldAddress::PreActionSingular {
                    container,
                    inst_idx,
                },
            });
        }
        for (act_idx, action) in inst["preActions"]
            .as_array()
            .into_iter()
            .flatten()
            .enumerate()
        {
            let Some(raw) = action.get("args").and_then(Value::as_str) else {
                continue;
            };
            let (action_key, legacy_without_id) = preaction_key_for_array(action, act_idx);
            out.push(SecretLocation {
                key: PreActionKey {
                    container,
                    instance_id: instance_id.clone(),
                    action_key: action_key.clone(),
                },
                scope: PreActionScope {
                    container,
                    instance_id: instance_id.clone(),
                    action_key,
                    legacy_without_id,
                    index: act_idx,
                },
                field: "args".to_owned(),
                aad: PRE_ACTION_ARGS_AAD.to_owned(),
                raw: raw.to_owned(),
                address: FieldAddress::PreActionArray {
                    container,
                    inst_idx,
                    act_idx,
                },
            });
        }
        for (task_idx, task) in inst["tasks"].as_array().into_iter().flatten().enumerate() {
            let task_id = task["id"].as_str().unwrap_or_default().to_string();
            for (opt_key, opt_val) in task["optionValues"].as_object().into_iter().flatten() {
                if let Some(field) = special_task_field(opt_key) {
                    if let Some(raw) = opt_val
                        .get("values")
                        .and_then(|v| v.get(field))
                        .and_then(Value::as_str)
                    {
                        out.push(SecretLocation {
                            key: SpecialTaskKey {
                                container,
                                instance_id: instance_id.clone(),
                                task_id: task_id.clone(),
                                option_key: opt_key.clone(),
                                field: field.to_owned(),
                            },
                            scope: SpecialTaskScope {
                                container,
                                instance_id: instance_id.clone(),
                                task_id: task_id.clone(),
                                entry: special_task_entry(opt_key).to_owned(),
                                option_key: opt_key.clone(),
                            },
                            field: field.to_owned(),
                            aad: opt_key.clone(),
                            raw: raw.to_owned(),
                            address: FieldAddress::SpecialTask {
                                container,
                                inst_idx,
                                task_idx,
                                option_key: opt_key.clone(),
                                field,
                            },
                        });
                    }
                }
                for (input_name, secret) in
                    opt_val["encryptedValues"].as_object().into_iter().flatten()
                {
                    if let Some(raw) = secret.as_str() {
                        out.push(SecretLocation {
                            key: PasswordOptionKey {
                                container,
                                instance_id: instance_id.clone(),
                                task_id: task_id.clone(),
                                option_key: opt_key.clone(),
                                input_name: input_name.clone(),
                            },
                            scope: PasswordOptionScope {
                                container,
                                instance_id: instance_id.clone(),
                                task_id: task_id.clone(),
                                option_key: opt_key.clone(),
                            },
                            field: input_name.clone(),
                            aad: input_aad(opt_key, input_name),
                            raw: raw.to_owned(),
                            address: FieldAddress::TaskPasswordOption {
                                container,
                                inst_idx,
                                task_idx,
                                option_key: opt_key.clone(),
                                input_name: input_name.clone(),
                            },
                        });
                    }
                }
            }
        }
    }
}

fn collect_global_options(config: &Value, out: &mut Vec<SecretLocation>) {
    for (opt_key, opt_val) in config["globalOptionValues"]
        .as_object()
        .into_iter()
        .flatten()
    {
        for (input_name, secret) in opt_val["encryptedValues"].as_object().into_iter().flatten() {
            if let Some(raw) = secret.as_str() {
                out.push(SecretLocation {
                    key: GlobalPasswordOptionKey {
                        option_key: opt_key.clone(),
                        input_name: input_name.clone(),
                    },
                    scope: GlobalPasswordOptionScope {
                        option_key: opt_key.clone(),
                    },
                    field: input_name.clone(),
                    aad: input_aad(opt_key, input_name),
                    raw: raw.to_owned(),
                    address: FieldAddress::GlobalPasswordOption {
                        option_key: opt_key.clone(),
                        input_name: input_name.clone(),
                    },
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn shared_locations_cover_all_scopes_for_scan_mask_and_reset() {
        let sample = json!({
            "settings": {
                "proxy": { "url": "http://u:p@localhost:8080" },
                "externalNotification": {
                    "configs": [
                        { "id": "qq", "type": "qqBot", "enabled": true, "appSecret": "enc:v2:a" }
                    ]
                }
            },
            "instances": [{
                "id": "i1",
                "preAction": { "args": "enc:v2:b" },
                "preActions": [{ "id": "p1", "args": "enc:v2:c" }],
                "tasks": [{
                    "id": "t1",
                    "optionValues": {
                        "__MXU_WEBHOOK_OPTION__": { "values": { "url": "enc:v2:d" } },
                        "login/auth": {
                            "values": { "pin~1": "" },
                            "encryptedValues": { "pin~1": "enc:v2:e" }
                        }
                    }
                }]
            }],
            "globalOptionValues": {
                "global": { "values": { "tok": "" }, "encryptedValues": { "tok": "enc:v2:f" } }
            }
        });

        let locs = collect(&sample);
        assert_eq!(locs.len(), 7);
        assert!(matches!(locs[0].address, FieldAddress::Proxy));
        assert!(matches!(
            locs[1].address,
            FieldAddress::ExternalNotification {
                index: 0,
                field: "appSecret"
            }
        ));
        assert_eq!(
            locs[5].address.skip_path(),
            "/instances/0/tasks/0/optionValues/login/auth/encryptedValues/pin~1"
        );

        let mut masked = sample.clone();
        for loc in &locs {
            loc.address.mask_in(&mut masked);
        }
        assert_eq!(masked["settings"]["proxy"]["url"], "");
        assert_eq!(
            masked["settings"]["externalNotification"]["configs"][0]["appSecret"],
            ""
        );
        assert_eq!(masked["instances"][0]["preAction"]["args"], "");
        assert_eq!(masked["instances"][0]["preActions"][0]["args"], "");
        assert_eq!(
            masked["instances"][0]["tasks"][0]["optionValues"]["__MXU_WEBHOOK_OPTION__"]["values"]
                ["url"],
            ""
        );
        assert!(
            masked["instances"][0]["tasks"][0]["optionValues"]["login/auth"]["encryptedValues"]
                .get("pin~1")
                .is_none()
        );
        assert_eq!(
            masked["instances"][0]["tasks"][0]["optionValues"]["login/auth"]["values"]["pin~1"],
            ""
        );
        assert!(masked["globalOptionValues"]["global"]["encryptedValues"]
            .get("tok")
            .is_none());

        let mut reset = sample;
        for loc in &locs {
            loc.address.reset_in(&mut reset);
        }
        assert!(reset["settings"].get("proxy").is_none());
        assert_eq!(
            reset["settings"]["externalNotification"]["configs"][0]["enabled"],
            false
        );
        assert!(
            reset["instances"][0]["tasks"][0]["optionValues"]["login/auth"]
                .get("encryptedValues")
                .is_none()
        );
        assert!(reset["globalOptionValues"]["global"]
            .get("encryptedValues")
            .is_none());
    }
}

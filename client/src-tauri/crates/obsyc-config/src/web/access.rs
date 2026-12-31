//! The same input declarations govern the web projection, edits and credential retention.
use super::{select, CommitError, Invalid};
use serde_json::{json, Map, Value, Value::Object};

fn input_definitions(def: &Value) -> impl Iterator<Item = &Value> {
    ["inputs", "hotkeys"]
        .into_iter()
        .flat_map(|k| def[k].as_array().into_iter().flatten())
}

/// A missing type denotes a select in ProjectInterface v2.
fn option_view(def: &Value, value: &Value) -> Option<Value> {
    let kind = def["type"].as_str().unwrap_or("select");
    if value["type"] != kind {
        return None;
    }
    let view = match kind {
        "select" => select(value, &["type", "caseName"]),
        "checkbox" => select(value, &["type", "caseNames"]),
        "switch" => select(value, &["type", "value"]),
        "input" | "hotkey" => {
            let mut input = select(value, &["type"]);
            let mut fields = Map::new();
            for field in input_definitions(def) {
                if field["password"] == true
                    || matches!(
                        field["input_type"].as_str(),
                        Some("file" | "directory" | "folder")
                    )
                {
                    continue;
                }
                if let Some(name) = field["name"].as_str() {
                    if let Some(text) = value["values"][name].as_str() {
                        fields.insert(name.to_owned(), json!(text));
                    }
                }
            }
            input["values"] = Object(fields);
            input
        }
        _ => return None,
    };
    Some(view)
}

pub(super) fn options(values: &Value, project: Option<&Value>) -> Value {
    Object(
        values
            .as_object()
            .into_iter()
            .flatten()
            .filter_map(|(key, value)| {
                let def = project?["option"].get(key)?;
                Some((key.clone(), option_view(def, value)?))
            })
            .collect(),
    )
}

/// Preserve password, encrypted and path fields omitted from a client snapshot.
pub(super) fn merge_options(
    target: &mut Value,
    options: &Value,
    project: Option<&Value>,
) -> Result<(), CommitError> {
    if !target.is_object() {
        *target = json!({});
    }
    for (key, value) in options.as_object().into_iter().flatten() {
        let Some(def) = project.and_then(|pi| pi["option"].get(key)) else {
            continue;
        };
        let value = option_view(def, value).ok_or(Invalid("选项类型与项目声明不符"))?;
        if let Some(fields) = value["values"].as_object() {
            if !target[key].is_object() {
                target[key] = json!({});
            }
            target[key]["type"] = value["type"].clone();
            if !target[key]["values"].is_object() {
                target[key]["values"] = json!({});
            }
            for (name, text) in fields {
                target[key]["values"][name] = text.clone();
            }
        } else {
            target[key] = value;
        }
    }
    Ok(())
}

// Compare the merged host state, never client-supplied flags or masked values.
// Keep binding identities with their secrets so replacement and deletion are both covered.
pub(super) fn unchanged(previous: &Value, incoming: &Value, project: Option<&Value>) -> bool {
    protected_settings(previous, project) == protected_settings(incoming, project)
}

/// Non-loopback Web clients may keep or disable Bot query/control switches,
/// never turn them on remotely.
pub(super) fn bot_privileges_escalated(previous: &Value, incoming: &Value) -> bool {
    let prev_delivery = &previous["settings"]["externalNotification"]["delivery"];
    let next_delivery = &incoming["settings"]["externalNotification"]["delivery"];
    let prev_commands = crate::bot_commands_enabled(prev_delivery);
    let next_commands = crate::bot_commands_enabled(next_delivery);
    let prev_control = prev_delivery["botControl"].as_bool().unwrap_or(false);
    let next_control = next_delivery["botControl"].as_bool().unwrap_or(false);
    (!prev_commands && next_commands) || (!prev_control && next_control)
}

fn protected_settings(config: &Value, project: Option<&Value>) -> Bindings {
    let mut bindings = std::collections::BTreeMap::new();
    record_channels(
        &mut bindings,
        &config["settings"]["externalNotification"]["configs"],
    );
    record_protected_inputs(
        &mut bindings,
        &config["globalOptionValues"],
        project,
        &["global".into()],
    );
    for instance in config["instances"].as_array().into_iter().flatten() {
        let owner = instance["id"].to_string();
        record_actions(&mut bindings, &owner, instance);
        for task in instance["tasks"].as_array().into_iter().flatten() {
            let path = [
                "task".into(),
                owner.clone(),
                task["id"].to_string(),
                task["taskName"].to_string(),
            ];
            record_protected_inputs(&mut bindings, &task["optionValues"], project, &path);
        }
    }
    bindings
}

fn record_channels(bindings: &mut Bindings, channels: &Value) {
    for (index, channel) in channels
        .as_array()
        .into_iter()
        .flatten()
        .filter(|item| crate::channel_fields::stored(item).is_some())
        .enumerate()
    {
        let mut stored = channel.clone();
        if let Some(fields) = stored.as_object_mut() {
            fields.remove("enabled");
            fields.remove("format");
            if fields.get("type").and_then(Value::as_str) == Some("bark")
                && matches!(
                    fields.get("level"),
                    Some(Value::String(level)) if matches!(level.as_str(), "" | "active")
                )
            {
                // Omitted, empty and explicit "active" are identical Bark defaults;
                // canonicalize so LAN saves are not blocked after client normalization.
                fields.remove("level");
            }
        }
        let id = channel["id"]
            .as_str()
            .filter(|v| !v.is_empty())
            .map(|id| format!("id:{id}"))
            .unwrap_or_else(|| format!("legacy:{index}"));
        bindings.insert(vec!["channel".into(), id], stored);
    }
}

fn record_actions(bindings: &mut Bindings, owner: &str, instance: &Value) {
    if let Some(args) = instance["preAction"]["args"]
        .as_str()
        .filter(|v| !v.is_empty())
    {
        bindings.insert(
            vec!["preAction".into(), owner.to_owned()],
            Value::String(args.into()),
        );
    }
    for (index, action) in instance["preActions"]
        .as_array()
        .into_iter()
        .flatten()
        .enumerate()
    {
        if action["args"].as_str().is_some_and(|s| !s.is_empty()) {
            let id = action["id"]
                .as_str()
                .filter(|v| !v.is_empty())
                .map(|id| format!("id:{id}"))
                .unwrap_or_else(|| format!("legacy:{index}"));
            bindings.insert(
                vec!["action".into(), owner.to_owned(), id],
                action["args"].clone(),
            );
        }
    }
}

type Bindings = std::collections::BTreeMap<Vec<String>, Value>;

fn record_protected_inputs(
    bindings: &mut Bindings,
    values: &Value,
    project: Option<&Value>,
    path: &[String],
) {
    for (key, option) in values.as_object().into_iter().flatten() {
        let mut record = |field: &str, value: &Value| {
            let mut location = path.to_vec();
            location.extend([key.clone(), field.into()]);
            bindings.insert(location, value.clone());
        };
        if let Some(encrypted) = option
            .get("encryptedValues")
            .filter(|v| v.as_object().is_some_and(|m| !m.is_empty()))
        {
            record("encryptedValues", encrypted);
        }
        let inputs = project.and_then(|p| p["option"].get(key));
        for (field, value) in option["values"].as_object().into_iter().flatten() {
            if matches!(
                (key.as_str(), field.as_str()),
                ("__MXU_LAUNCH_OPTION__", "args") | ("__MXU_WEBHOOK_OPTION__", "url")
            ) || inputs.is_some_and(|defs| {
                input_definitions(defs).any(|f| f["name"] == *field && f["password"] == true)
            }) {
                record(&format!("values/{field}"), value);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::protected_settings;
    use serde_json::json;
    #[test]
    fn lan_can_toggle_but_not_remove_redirect_or_replace_a_channel() {
        let mut state = json!({"settings":{"externalNotification":{"configs":[{"type":"customWebhook","id":"a","url":"fixture"}]}}});
        let original = protected_settings(&state, None);
        let path = "/settings/externalNotification/configs/0";
        state.pointer_mut(path).unwrap()["enabled"] = json!(false);
        assert_eq!(original, protected_settings(&state, None));
        for key in ["id", "url", "headers", "body"] {
            let mut changed = state.clone();
            changed.pointer_mut(path).unwrap()[key] = json!("replacement");
            assert_ne!(original, protected_settings(&changed, None));
        }
        assert_ne!(original, protected_settings(&json!({}), None));
    }

    #[test]
    fn lan_can_toggle_bark_but_not_change_key_group_or_level() {
        let mut state = json!({"settings":{"externalNotification":{"configs":[{
            "type":"bark","id":"bk","enabled":true,
            "deviceKey":"SyntheticBarkDeviceKey22","group":"Obsyc","level":"active"
        }]}}});
        let original = protected_settings(&state, None);
        let path = "/settings/externalNotification/configs/0";
        state.pointer_mut(path).unwrap()["enabled"] = json!(false);
        assert_eq!(original, protected_settings(&state, None));
        for (key, value) in [
            ("deviceKey", "ReplacementBarkKey2233"),
            ("group", "Other"),
            ("level", "critical"),
        ] {
            let mut changed = state.clone();
            changed.pointer_mut(path).unwrap()[key] = json!(value);
            assert_ne!(original, protected_settings(&changed, None), "{key}");
        }
    }

    #[test]
    fn lan_allows_bark_default_level_normalization_without_allowing_level_changes() {
        for initial_level in [None, Some(""), Some("active")] {
            let dir = tempfile::tempdir().unwrap();
            let store = crate::AppConfigState::open(dir.path(), dir.path());
            let mut channel = json!({
                "type": "bark",
                "id": "bk",
                "enabled": true,
                "deviceKey": "SyntheticBarkDeviceKey22",
                "group": "Obsyc"
            });
            if let Some(level) = initial_level {
                channel["level"] = json!(level);
            }
            store
                .save_config(
                    0,
                    json!({
                        "version": "1.0",
                        "instances": [],
                        "settings": { "externalNotification": { "configs": [channel] } }
                    }),
                )
                .unwrap();

            // Simulate frontend normalization filling omitted/empty level with "active"
            // during an unrelated LAN edit (toggling enabled / changing a setting).
            let mut view = store.web_config();
            view["config"]["settings"]["confirmBeforeDelete"] = json!(true);
            view["config"]["settings"]["externalNotification"]["configs"][0]["enabled"] =
                json!(false);
            view["config"]["settings"]["externalNotification"]["configs"][0]["level"] =
                json!("active");
            store
                .apply_web_with_access(serde_json::from_value(view).unwrap(), false)
                .unwrap();
            assert_eq!(
                store.snapshot().value["settings"]["confirmBeforeDelete"],
                true
            );
            assert_eq!(
                store.snapshot().value["settings"]["externalNotification"]["configs"][0]["enabled"],
                false
            );

            // LAN must still reject escalating to a non-default level.
            let mut escalated = store.web_config();
            escalated["config"]["settings"]["externalNotification"]["configs"][0]["level"] =
                json!("critical");
            assert!(matches!(
                store.apply_web_with_access(serde_json::from_value(escalated).unwrap(), false),
                Err(crate::CommitError::Invalid(
                    "请在宿主或通过本机回环管理凭证"
                ))
            ));
        }

        // LAN must also reject downgrading a non-default level back to "active".
        let dir = tempfile::tempdir().unwrap();
        let store = crate::AppConfigState::open(dir.path(), dir.path());
        store
            .save_config(
                0,
                json!({
                    "version": "1.0",
                    "instances": [],
                    "settings": { "externalNotification": { "configs": [{
                        "type": "bark",
                        "id": "bk",
                        "enabled": true,
                        "deviceKey": "SyntheticBarkDeviceKey22",
                        "level": "timeSensitive"
                    }] } }
                }),
            )
            .unwrap();
        let mut downgraded = store.web_config();
        downgraded["config"]["settings"]["externalNotification"]["configs"][0]["level"] =
            json!("active");
        assert!(matches!(
            store.apply_web_with_access(serde_json::from_value(downgraded).unwrap(), false),
            Err(crate::CommitError::Invalid(
                "请在宿主或通过本机回环管理凭证"
            ))
        ));
    }

    #[test]
    fn deleting_an_instance_with_legacy_secrets_requires_management() {
        let dir = tempfile::tempdir().unwrap();
        let store = crate::AppConfigState::open(dir.path(), dir.path());
        store.save_config(0,json!({"version":"1.0","settings":{},"instances":[{"id":"a","tasks":[],"preAction":{"args":"synthetic"}},{"id":"b","tasks":[]}]})).unwrap();
        let change = serde_json::from_value(
            json!({"revision":1,"config":{"settings":{},"instances":[{"id":"b","tasks":[]}]}}),
        )
        .unwrap();
        assert!(matches!(
            store.apply_web_with_access(change, false),
            Err(crate::CommitError::Invalid(
                "请在宿主或通过本机回环管理凭证"
            ))
        ));
        assert_eq!(store.snapshot().revision, 1);
    }

    #[test]
    fn legacy_input_values_and_special_options_bind_to_their_task() {
        let project = json!({"option":{"login":{"inputs":[{"name":"pwd","password":true}]}}});
        let config = json!({"instances":[{"id":"a","tasks":[{"id":"b","optionValues":{
            "login":{"values":{"pwd":"fixture","ordinary":"x"}},
            "__MXU_WEBHOOK_OPTION__":{"values":{"url":"fixture"}},
            "__MXU_LAUNCH_OPTION__":{"values":{"args":"fixture"}}
        }}]}]});
        assert_eq!(protected_settings(&config, Some(&project)).len(), 3);
    }
}

use crate::channel_fields::{stored, DELIVERY_FIELDS};
use crate::CommitError::{self, Invalid};
use serde_json::Value;

const PATH: &str = "/settings/externalNotification";
const UNSAFE: &str = "存在当前版本无法安全写回的通知渠道，请使用新版客户端";

fn runtime_only(channel: &Value) -> bool {
    matches!(
        channel["type"].as_str(),
        Some("systemNotification" | "clawbotLive" | "clawbotOffline")
    )
}

pub(crate) fn opaque(channel: &Value) -> bool {
    !runtime_only(channel)
        && matches!(channel["type"].as_str(), Some(kind) if !matches!(kind, "" | "legacyWebhook"))
        && stored(channel).is_none()
}

// Null placeholders keep the original indices of legacy channels without
// exposing future schemas to clients or to the current credential codec.
pub(crate) fn hidden_slot(channel: &Value) -> bool {
    channel.is_null() || runtime_only(channel) || opaque(channel)
}

// The editor drops placeholders. Its compact array positions are not
// necessarily the persisted indices used for synthetic IDs and lock scopes.
pub(crate) fn visible_slots(config: &Value) -> Option<Vec<usize>> {
    let channels = config.pointer(PATH)?.get("configs")?.as_array()?;
    let slots: Vec<_> = channels
        .iter()
        .enumerate()
        .filter_map(|(index, channel)| stored(channel).map(|_| index))
        .collect();
    slots.iter().copied().ne(0..slots.len()).then_some(slots)
}

fn editable_delivery(key: &str) -> bool {
    key == "qqCommands" || DELIVERY_FIELDS.contains(&key)
}

fn hidden_delivery(delivery: &Value) -> impl Iterator<Item = (&String, &Value)> {
    delivery
        .as_object()
        .into_iter()
        .flatten()
        .filter(|(key, _)| !editable_delivery(key))
}

pub(crate) fn has_hidden_values(notification: &Value) -> bool {
    notification["configs"]
        .as_array()
        .is_some_and(|items| items.iter().any(opaque))
        || hidden_delivery(&notification["delivery"]).next().is_some()
}

pub(crate) fn mask(config: &mut Value) {
    clear_slots(config, hidden_slot);
    if let Some(fields) = config
        .pointer_mut("/settings/externalNotification/delivery")
        .and_then(Value::as_object_mut)
    {
        fields.retain(|key, _| editable_delivery(key));
    }
}

pub(crate) fn discard_runtime(config: &mut Value) {
    clear_slots(config, runtime_only);
}

fn clear_slots(config: &mut Value, hidden: impl Fn(&Value) -> bool) {
    if let Some(items) = config
        .pointer_mut("/settings/externalNotification/configs")
        .and_then(Value::as_array_mut)
    {
        for channel in items {
            if hidden(channel) {
                *channel = Value::Null;
            }
        }
    }
}

pub(crate) fn preserve(saved: &Value, next: &mut Value) -> Result<(), CommitError> {
    // Never let a persisted runtime target claim a permit or a future slot.
    discard_runtime(next);
    let previous = &saved["settings"]["externalNotification"];
    let old = previous["configs"]
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or_default();
    if !has_hidden_values(previous) {
        if next["settings"]["externalNotification"]["configs"]
            .as_array()
            .is_some_and(|items| items.iter().any(opaque))
        {
            return Err(Invalid(UNSAFE));
        }
        return Ok(());
    }
    if saved["version"] != next["version"] {
        return Err(Invalid(UNSAFE));
    }
    let notification = next
        .pointer_mut(PATH)
        .filter(|v| v.is_object())
        .ok_or(Invalid(UNSAFE))?;
    // Runtime permissions (including Weixin Bot control) are independent
    // of the visible channel list. Only the host owns unrecognised fields.
    for (key, value) in hidden_delivery(&previous["delivery"]) {
        let delivery = &mut notification["delivery"];
        if delivery.is_null() {
            *delivery = serde_json::json!({});
        }
        delivery
            .as_object_mut()
            .ok_or(Invalid(UNSAFE))?
            .insert(key.clone(), value.clone());
    }
    if !old.iter().any(opaque) && notification.get("configs").is_none() {
        return Ok(());
    }
    let channels = notification
        .get_mut("configs")
        .and_then(Value::as_array_mut)
        .ok_or(Invalid(UNSAFE))?;
    if channels == old {
        return Ok(());
    }
    if channels.iter().any(opaque) {
        return Err(Invalid(UNSAFE));
    }
    channels.retain(|item| !item.is_null() && item["type"] != "legacyWebhook");
    for (index, item) in old.iter().enumerate().filter(|(_, item)| hidden_slot(item)) {
        // A cleared runtime slot can precede an opaque channel whose identity
        // depends on its index. Restore the gap, never the runtime target.
        if !opaque(item) {
            channels.insert(index.min(channels.len()), Value::Null);
            continue;
        }
        let id = item["id"].as_str().filter(|id| !id.is_empty());
        if id.is_some_and(|id| channels.iter().any(|other| other["id"] == id))
            || (id.is_none() && index > channels.len())
        {
            return Err(Invalid(UNSAFE));
        }
        channels.insert(index.min(channels.len()), item.clone());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::AppConfigState;
    use serde_json::{json, Value};

    fn open_fixture(notification: &Value) -> (tempfile::TempDir, AppConfigState) {
        let root = tempfile::tempdir().unwrap();
        std::fs::create_dir(root.path().join("config")).unwrap();
        let data = json!({"version":"1.0","instances":[],"settings":{"externalNotification":notification}});
        std::fs::write(root.path().join("config/mxu.json"), data.to_string()).unwrap();
        let state = AppConfigState::acquire(root.path(), root.path()).unwrap();
        (root, state)
    }

    #[test]
    fn hidden_channels_do_not_undo_explicit_runtime_revocation() {
        let future = json!({"type":"future","enabled":true,"url":"enc:v2:opaque"});
        for web in [false, true] {
            let (_dir, state) = open_fixture(&json!({
                "delivery":{"enable":true,"botCommands":true,"botControl":true,
                            "sendWhenComplete":true,"futureFlag":{"private":1}},
                "configs":[future]
            }));
            let mut form = if web {
                state.web_config()
            } else {
                state.desktop_config().unwrap()
            };
            let notification = &mut form["config"]["settings"]["externalNotification"];
            notification["configs"] = json!([]);
            notification["delivery"] = json!({"enable":false,"botCommands":false,
                                               "botControl":false,"sendWhenComplete":false});
            if web {
                state
                    .apply_web(serde_json::from_value(form).unwrap())
                    .unwrap();
            } else {
                state
                    .save_desktop(state.snapshot().revision, form["config"].take(), false)
                    .unwrap();
            }
            let saved = &state.snapshot().value["settings"]["externalNotification"];
            assert_eq!(saved["configs"], json!([future]));
            assert_eq!(
                saved["delivery"],
                json!({"enable":false,"botCommands":false,
                "botControl":false,"sendWhenComplete":false,"futureFlag":{"private":1}})
            );
            assert!(!state.web_config().to_string().contains("private"));
        }
    }

    #[test]
    fn hidden_delivery_fields_survive_without_a_future_channel() {
        let (_dir, state) = open_fixture(&json!({
            "delivery":{"enable":true,"futureKey":"enc:v2:opaque","qqCommands":true},
            "configs":[]
        }));
        let mut form = state.desktop_config().unwrap()["config"].take();
        assert!(!form.to_string().contains("opaque"));
        form["settings"]["externalNotification"]["delivery"] =
            json!({"enable":true,"botCommands":false});
        let reply = state
            .save_desktop(state.snapshot().revision, form, false)
            .unwrap();
        assert!(serde_json::to_value(reply)
            .unwrap()
            .get("notificationChannelSlots")
            .is_none());
        assert_eq!(
            state.snapshot().value["settings"]["externalNotification"]["delivery"],
            json!({"enable":true,"botCommands":false,"futureKey":"enc:v2:opaque"})
        );
    }

    #[test]
    fn two_filtered_saves_follow_the_committed_legacy_slot() {
        let future = json!({"type":"future","url":"enc:v2:opaque"});
        for web in [false, true] {
            let (_dir, state) = open_fixture(&json!({"configs":[
                future, {"type":"customWebhook","id":"remove"}, {"type":"customWebhook","id":""}
            ]}));
            let mut slot = 2;
            for enabled in [true, false] {
                let config = json!({"version":"1.0","instances":[],"settings":{"externalNotification":{
                    "configs":[{"type":"customWebhook","id":"","legacyChannelIndex":slot,"enabled":enabled}]
                }}});
                let revision = state.snapshot().revision;
                let receipt = if web {
                    let request = json!({"revision":revision,"config":config});
                    state
                        .apply_web(serde_json::from_value(request).unwrap())
                        .unwrap()
                } else {
                    state.save_desktop(revision, config, false).unwrap()
                };
                let reply = serde_json::to_value(receipt).unwrap();
                assert_eq!(reply["notificationChannelSlots"], json!([1]));
                assert!(!reply.to_string().contains("opaque"));
                slot = reply["notificationChannelSlots"][0].as_u64().unwrap();
                assert_eq!(
                    state.snapshot().value["settings"]["externalNotification"]["configs"],
                    json!([future,{"type":"customWebhook","id":"","enabled":enabled}])
                );
            }
        }
    }

    #[test]
    fn runtime_targets_never_block_an_unrelated_edit_or_restore_a_grant() {
        for kind in ["systemNotification", "clawbotLive", "clawbotOffline"] {
            let forged = json!({"type":kind,"id":"desktop","desktop":"Test"});
            assert!(!super::opaque(&forged));
            assert!(crate::notification("", &forged).is_err());
            let saved =
                json!({"version":"1.0","settings":{"externalNotification":{"configs":[forged]}}});
            let mut next = saved.clone();
            super::preserve(&saved, &mut next).unwrap();
            assert_eq!(
                next["settings"]["externalNotification"]["configs"],
                json!([null])
            );
            super::preserve(
                &saved,
                &mut json!({"version":"1.0","settings":{"theme":"dark"}}),
            )
            .unwrap();
        }
    }

    #[test]
    fn web_placeholders_are_tied_to_hidden_slots_in_the_saved_revision() {
        let future = json!({"type":"future","opaque":"private","url":"enc:v2:hidden"});
        let known = json!({"type":"customWebhook","enabled":false});
        let (_dir, state) = open_fixture(&json!({
            "configs":[{"type":"systemNotification"},future,known]
        }));
        let web = state.web_config();
        let visible = &web["config"]["settings"]["externalNotification"]["configs"];
        assert_eq!(
            visible,
            &json!([null,null,{
                "type":"customWebhook","enabled":false,"id":"","legacyChannelIndex":2
            }])
        );
        for invalid in [
            json!([null, null, null]),
            json!([null, null, visible[2], null]),
            json!([null,null,{"type":"customWebhook","id":"","legacyChannelIndex":1}]),
        ] {
            let mut forged = web.clone();
            forged["config"]["settings"]["externalNotification"]["configs"] = invalid;
            assert!(state
                .apply_web(serde_json::from_value(forged).unwrap())
                .is_err());
        }
        state
            .apply_web(serde_json::from_value(web).unwrap())
            .unwrap();
        assert_eq!(
            state.snapshot().value["settings"]["externalNotification"]["configs"],
            json!([null, future, known])
        );
    }

    #[test]
    fn older_host_round_trips_hidden_slots_without_opening_future_secrets() {
        for mixed in [false, true] {
            let hidden = json!({"type":"future","id":"private","enabled":true,"url":"enc:v2:unreadable","opaque":"secret"});
            let mut channels = vec![hidden.clone()];
            if mixed {
                channels.insert(
                    0,
                    json!({"type":"customWebhook","id":"one","enabled":false}),
                );
            }
            let stored = json!({"delivery":{"enable":true},"configs":channels});
            let (dir, state) = open_fixture(&stored);
            assert!(!state.web_config().to_string().contains("private"));
            let mut form = state.desktop_config().unwrap()["config"].take();
            assert!(!form.to_string().contains("private"));
            let notify = &mut form["settings"]["externalNotification"];
            notify["configs"]
                .as_array_mut()
                .unwrap()
                .retain(|v| !v.is_null());
            form["settings"]["theme"] = json!("dark");
            let revision = state.snapshot().revision;
            state.save_desktop(revision, form.clone(), false).unwrap();
            assert!(state.save_desktop(revision, form.clone(), false).is_err());
            drop(state);
            let state = AppConfigState::acquire(dir.path(), dir.path()).unwrap();
            assert_eq!(
                state.snapshot().value["settings"]["externalNotification"],
                stored
            );
            assert!(crate::notification("", &hidden).is_err());
            // Both direct Web API clients and clients filtering the hidden
            // placeholders must be able to save an unrelated setting.
            let mut direct = state.web_config();
            direct["config"]["settings"]["confirmBeforeDelete"] = json!(true);
            state
                .apply_web(serde_json::from_value(direct).unwrap())
                .unwrap();
            assert_eq!(
                state.snapshot().value["settings"]["confirmBeforeDelete"],
                true
            );
            assert_eq!(
                state.snapshot().value["settings"]["externalNotification"]["configs"],
                stored["configs"]
            );
            let mut web = state.web_config();
            web["config"]["settings"]["externalNotification"]["configs"]
                .as_array_mut()
                .unwrap()
                .retain(|item| !item.is_null());
            state
                .apply_web(serde_json::from_value(web).unwrap())
                .unwrap();
            assert_eq!(
                state.snapshot().value["settings"]["externalNotification"]["configs"],
                stored["configs"]
            );
            let mut forged = form.clone();
            forged["settings"]["externalNotification"]["configs"] =
                json!([{"type":"customWebhook","id":"private"}]);
            assert!(state.commit(state.snapshot().revision, forged).is_err());
            form["settings"]["externalNotification"]["configs"] = json!([]);
            state
                .save_desktop(state.snapshot().revision, form, false)
                .unwrap();
            assert_eq!(
                state.snapshot().value["settings"]["externalNotification"]["configs"],
                json!([hidden])
            );
        }
    }
}

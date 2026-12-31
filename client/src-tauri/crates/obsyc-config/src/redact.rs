use serde_json::Value;

/// Drop retired GET channels before touching the keychain, including unreadable v2 URLs.
pub(super) fn remove_legacy_webhooks(config: &mut Value) -> usize {
    let Some(settings) = config.get_mut("settings").and_then(Value::as_object_mut) else {
        return 0;
    };
    let mut removed = usize::from(settings.remove("runResultWebhook").is_some());
    let Some(notification) = settings.get_mut("externalNotification") else {
        return removed;
    };
    if let Some(channels) = notification
        .get_mut("configs")
        .and_then(Value::as_array_mut)
    {
        let before = channels.len();
        channels.retain(|channel| channel["type"] != "legacyWebhook");
        removed += before - channels.len();
        if removed > 0 && channels.is_empty() {
            if let Some(delivery) = notification
                .get_mut("delivery")
                .and_then(Value::as_object_mut)
            {
                delivery.insert("enable".into(), Value::Bool(false));
            }
        }
    }
    removed
}

/// 从配置中删除旧版凭据字段（备份/导出脱敏使用）。
///
/// 返回删除的字段数量。保留 `credentialStorage` / `credentialVersion` 等非敏感元数据，
/// 但 `*Last4`、`*Configured` 也一并删除，避免备份泄露凭据是否存在及其尾号。
pub(super) fn strip_credential_fields(value: &mut Value) -> usize {
    remove_legacy_webhooks(value) + scrub_fields(value, "", false)
}

// Keep envelope candidates with the version prefix for local rollback. Legacy XOR, plaintext secrets,
// channel identifiers and unknown/future channel fields never go into backups.
fn scrub_fields(value: &mut Value, parent: &str, notification_field: bool) -> usize {
    match value {
        Value::Object(map) => {
            if notification_field && parent == "configs"
                || (parent.is_empty()
                    && map
                        .get("type")
                        .and_then(Value::as_str)
                        .and_then(crate::channel_fields::stored_kind)
                        .is_some())
            {
                return scrub_notification_channel(map);
            }
            if notification_field && parent == "delivery" {
                return scrub_notification_delivery(map);
            }
            let mut removed = 0;
            map.retain(|key, child| {
                let text = child.as_str().unwrap_or_default();
                let empty_string = child.as_str().is_some_and(str::is_empty);
                let sensitive = parent == "encryptedValues"
                    || key == "args"
                    || crate::channel_fields::SECRET_FIELDS.contains(&key.as_str())
                        && (key != "url" || parent != "proxy" || text.contains('@'));
                if key == "runResultWebhook"
                    || is_credential_key(key)
                    || sensitive && !empty_string && !text.starts_with("enc:v2:")
                {
                    removed += 1;
                    return false;
                }
                removed += scrub_fields(child, key, parent == "externalNotification");
                true
            });
            removed
        }
        Value::Array(items) => items.iter_mut().map(|v| scrub_fields(v, parent, notification_field)).sum(),
        _ => 0,
    }
}

/// Positive whitelist projection for notification channels in backups:
/// - Known channels keep only whitelisted non-sensitive metadata and version-prefixed `enc:v2:`
///   envelopes for their own secret fields.
/// - Identifiers (`appId`, `userOpenid`, `group`, `name`) and unknown/future channel fields
///   are always removed.
/// - Any channel that loses fields (including a Telegram topic or unknown fields) is forced
///   to `enabled: false` so restoring the backup requires explicit review/rebinding.
fn scrub_notification_channel(map: &mut serde_json::Map<String, Value>) -> usize {
    let kind = map
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    let mut removed = 0usize;
    let mut stripped_sensitive = false;

    map.retain(|key, child| {
        if crate::channel_fields::backup_allowed_plain(&kind, key, child) {
            return true;
        }
        let sealed = child.as_str().is_some_and(|s| s.starts_with("enc:v2:"));
        if sealed && crate::channel_fields::backup_allowed_sealed(&kind, key) {
            return true;
        }
        removed += 1;
        let empty_string = child.as_str().is_some_and(str::is_empty);
        if !empty_string || (kind == "telegram" && key == "messageThreadId") {
            stripped_sensitive = true;
        }
        false
    });

    if stripped_sensitive {
        map.insert("enabled".into(), Value::Bool(false));
    }
    removed
}

/// Positive whitelist projection for `settings.externalNotification.delivery` in backups.
fn scrub_notification_delivery(map: &mut serde_json::Map<String, Value>) -> usize {
    let mut removed = 0usize;
    map.retain(|key, value| {
        let allowed = match key.as_str() {
            "detailLevel" => matches!(value.as_str(), Some("compact" | "detailed")),
            "qqCommands" => value.is_boolean(),
            name => value.is_boolean() && crate::channel_fields::DELIVERY_FIELDS.contains(&name),
        };
        if !allowed {
            removed += 1;
        }
        allowed
    });
    removed
}

#[test]
fn delivery_projection_is_scoped_and_typed() {
    use serde_json::json;
    let mut value = json!({"delivery":{"keep":1},"configs":[{"keep":1}],
        "externalNotification":{"delivery":{"qqCommands":{"token":"secret"},"detailLevel":"secret","enable":true}}});
    scrub_fields(&mut value, "", false);
    assert_eq!(value["delivery"]["keep"], 1);
    assert_eq!(value["configs"][0]["keep"], 1);
    assert_eq!(value["externalNotification"]["delivery"], json!({"enable":true}));
}

fn is_credential_key(key: &str) -> bool {
    let normalized: String = key
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect();
    matches!(
        normalized.as_str(),
        "cdk"
            | "cdkencrypted"
            | "cdklast4"
            | "cdkconfigured"
            | "githubpat"
            | "githubpatencrypted"
            | "githubpatlast4"
            | "githubpatconfigured"
    )
}

#[cfg(test)]
mod tests {
    use super::strip_credential_fields;
    use serde_json::json;

    #[test]
    fn legacy_webhook_without_enabled_is_disabled_when_redaction_strips_fields() {
        let mut config = json!({"settings":{"externalNotification":{"configs":[{
            "type":"customWebhook", "url":"enc:v2:opaque", "headers":"private"
        }]}}});
        strip_credential_fields(&mut config);
        let channel = &config["settings"]["externalNotification"]["configs"][0];
        assert_eq!(channel["enabled"], false);
        assert_eq!(channel["url"], "enc:v2:opaque");
        assert!(channel.get("headers").is_none());
    }

    #[test]
    fn backup_redaction_projects_unknown_and_known_channels_by_whitelist() {
        let mut config = json!({
            "version": "1.0",
            "instances": [],
            "settings": {
                "externalNotification": {
                    "delivery": {
                        "enable": true,
                        "sendWhenComplete": true,
                        "futureSecret": "plain-delivery-secret"
                    },
                    "configs": [
                        {
                            "id": "future-1",
                            "type": "future",
                            "enabled": true,
                            "token": "plain-future-token",
                            "apiKey": "plain-api-key",
                            "sealed": "enc:v2:opaque-future"
                        },
                        {
                            "id": "qq-1",
                            "type": "qqBot",
                            "name": "My QQ",
                            "enabled": true,
                            "format": "markdown",
                            "appId": "102938475",
                            "appSecret": "enc:v2:qq-secret",
                            "userOpenid": "OPENID_PRIVATE_123"
                        },
                        {
                            "id": "bk-1",
                            "type": "bark",
                            "name": "Phone",
                            "enabled": true,
                            "deviceKey": "enc:v2:bark-key",
                            "group": "PrivateGroup",
                            "level": "timeSensitive"
                        },
                        {
                            "id": "wh-1",
                            "type": "customWebhook",
                            "enabled": true,
                            "url": "enc:v2:wh-url",
                            "headers": "enc:v2:wh-headers",
                            "body": "enc:v2:wh-body"
                        }
                    ]
                }
            }
        });

        assert!(strip_credential_fields(&mut config) > 0);
        let serialized = config.to_string();
        for forbidden in [
            "plain-delivery-secret",
            "plain-future-token",
            "plain-api-key",
            "opaque-future",
            "My QQ",
            "102938475",
            "OPENID_PRIVATE_123",
            "Phone",
            "PrivateGroup",
        ] {
            assert!(!serialized.contains(forbidden), "leaked: {forbidden}");
        }

        let configs = &config["settings"]["externalNotification"]["configs"];
        assert_eq!(
            configs[0],
            json!({"id": "future-1", "type": "future", "enabled": false})
        );
        assert_eq!(
            configs[1],
            json!({"id": "qq-1", "type": "qqBot", "enabled": false, "format": "markdown", "appSecret": "enc:v2:qq-secret"})
        );
        assert_eq!(
            configs[2],
            json!({"id": "bk-1", "type": "bark", "enabled": false, "deviceKey": "enc:v2:bark-key", "level": "timeSensitive"})
        );
        // Unmodified sealed webhook retains enabled=true and its local enc:v2 envelopes.
        assert_eq!(
            configs[3],
            json!({"id": "wh-1", "type": "customWebhook", "enabled": true, "url": "enc:v2:wh-url", "headers": "enc:v2:wh-headers", "body": "enc:v2:wh-body"})
        );
        assert_eq!(
            config["settings"]["externalNotification"]["delivery"],
            json!({"enable": true, "sendWhenComplete": true})
        );
    }
}

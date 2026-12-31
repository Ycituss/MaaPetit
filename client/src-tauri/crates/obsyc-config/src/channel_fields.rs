//! Only persisted channels may supply editable connection fields. Desktop
//! permits and Weixin sessions belong to their runtime adapters.
use serde_json::Value;

pub(crate) const SECRET_FIELDS: [&str; 9] = [
    "url",
    "headers",
    "body",
    "appSecret",
    "sendKey",
    "botToken",
    "chatId",
    "messageThreadId",
    "deviceKey",
];

/// No free-form payloads, URLs, identifiers or secrets in the browser snapshot.
pub(crate) const DELIVERY_FIELDS: &[&str] = &[
    "enable",
    "sendWhenComplete",
    "sendWhenError",
    "sendWhenStopped",
    "sendOnRadiantCatch",
    "radiantWhale",
    "detailLevel",
    "includeFishingStats",
    "botCommands",
    "botControl",
];

pub(crate) struct Fields {
    pub primary: &'static str,
    pub editable: &'static [&'static str],
    pub replace_together: bool,
}

impl Fields {
    // Losing even an optional topic changes the recipient. Never fall back
    // to the whole chat when resetting a locked Telegram destination.
    pub fn requires_reset(&self, field: &str) -> bool {
        self.primary == field || self.replace_together && self.editable.contains(&field)
    }
}

// A missing topic is deliberate. Null or a numeric ID must never be silently
// dropped by the string-only credential codec or change the recipient.
pub(crate) fn validate(channel: &Value) -> Result<(), &'static str> {
    if let Some(fields) = stored(channel).filter(|fields| fields.replace_together) {
        if fields.editable.iter().any(|&key| {
            channel.get(key).is_some_and(|value| !value.is_string())
        }) {
            return Err("通知渠道凭据和目标必须为字符串");
        }
    }
    if channel["type"].as_str() == Some("bark") {
        for key in ["deviceKey", "group", "level"] {
            if channel.get(key).is_some_and(|value| !value.is_string()) {
                return Err("通知渠道凭据和目标必须为字符串");
            }
        }
        if let Some(group) = channel.get("group").and_then(Value::as_str) {
            let group = group.trim();
            if !group.is_empty()
                && (group.bytes().any(|b| b.is_ascii_control())
                    || group.chars().count() > 64
                    || group.len() > 192)
            {
                return Err("无效的 Bark 消息分组");
            }
        }
        if let Some(level) = channel.get("level").and_then(Value::as_str) {
            if !matches!(
                level,
                "" | "active" | "timeSensitive" | "passive" | "critical"
            ) {
                return Err("无效的 Bark 通知级别");
            }
        }
    }
    Ok(())
}

pub(crate) fn stored_kind(kind: &str) -> Option<Fields> {
    Some(match kind {
        "customWebhook" => Fields {
            primary: "url",
            replace_together: false,
            editable: &["url", "headers", "body"],
        },
        "qqBot" => Fields {
            primary: "appSecret",
            replace_together: false,
            editable: &["appId", "appSecret", "userOpenid", "format"],
        },
        "serverChanMax" => Fields {
            primary: "sendKey",
            replace_together: false,
            editable: &["sendKey"],
        },
        "telegram" => Fields {
            primary: "botToken",
            replace_together: true,
            editable: &["botToken", "chatId", "messageThreadId"],
        },
        "bark" => Fields {
            primary: "deviceKey",
            replace_together: false,
            editable: &["deviceKey", "group", "level"],
        },
        _ => return None,
    })
}

pub(crate) fn stored(channel: &Value) -> Option<Fields> {
    stored_kind(channel["type"].as_str()?)
}

/// Positive allowlist of non-sensitive plaintext fields that may survive backup redaction.
/// Identifiers (`appId`, `userOpenid`, `group`, `name`) and unknown channel fields are excluded.
pub(crate) fn backup_allowed_plain(channel_type: &str, key: &str, value: &Value) -> bool {
    match key {
        "id" | "type" => value.is_string(),
        "enabled" => value.is_boolean(),
        "format" if channel_type == "qqBot" => {
            matches!(value.as_str(), Some("plain" | "markdown"))
        }
        "level" if channel_type == "bark" => {
            matches!(
                value.as_str(),
                Some("" | "active" | "timeSensitive" | "passive" | "critical")
            )
        }
        _ => false,
    }
}

/// Whether `key` is a known secret field for `channel_type` whose authenticated `enc:v2:`
/// envelope may remain in local backups for same-machine rollback.
pub(crate) fn backup_allowed_sealed(channel_type: &str, key: &str) -> bool {
    stored_kind(channel_type)
        .is_some_and(|fields| SECRET_FIELDS.contains(&key) && fields.editable.contains(&key))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn runtime_grants_cannot_be_restored_from_persisted_channels() {
        for kind in ["systemNotification", "clawbotLive", "clawbotOffline", "future"] {
            let item = json!({"type":kind,"id":"desktop","enabled":true,"desktop":true});
            assert!(stored(&item).is_none());
            assert!(crate::notification("", &item).is_err());
        }
    }

    #[test]
    fn every_primary_credential_is_editable_and_protected() {
        for kind in ["customWebhook", "qqBot", "serverChanMax", "telegram", "bark"] {
            let fields = stored(&json!({"type":kind})).unwrap();
            assert!(fields.editable.contains(&fields.primary));
            assert!(SECRET_FIELDS.contains(&fields.primary));
        }
    }
}

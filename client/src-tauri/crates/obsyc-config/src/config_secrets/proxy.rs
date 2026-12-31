//! Keep proxy endpoint and credentials encrypted as a single authenticated value.
use super::{has_sealed_prefix, open_field, Value};

pub(super) const PATH: &str = "/settings/proxy/url";
pub(super) const AAD: &str = "settings:proxy:url";

pub(super) fn protected_url(config: &Value) -> Option<&str> {
    config
        .pointer(PATH)?
        .as_str()
        .filter(|s| s.contains('@') || has_sealed_prefix(s))
}

pub(crate) fn resolve(project: &str, config: &Value) -> Result<Option<String>, String> {
    let Some(field) = config.pointer(PATH) else {
        return Ok(None);
    };
    if field.is_null() {
        return Ok(None);
    }
    let raw = field.as_str().ok_or(super::INVALID)?.trim();
    if raw.is_empty() {
        return Ok(None);
    }
    if raw.contains('@') {
        return Err("代理认证尚未完成迁移，请恢复原账户凭据或重置锁定项".into());
    }
    let opened = open_field(project, raw, AAD)?;
    let trimmed = opened.trim();
    if trimmed.is_empty() {
        Ok(None)
    } else {
        Ok(Some(trimmed.to_owned()))
    }
}

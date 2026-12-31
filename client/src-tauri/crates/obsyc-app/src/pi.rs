//! ProjectInterface environment for all saved runs.
use obsyc_obsyc::{get_version, ObsycState};
use serde_json::Value;
use std::collections::HashMap;

/// Map BCP 47 preferences to the project's translation keys.
pub(super) fn language(preference: Option<&str>) -> &'static str {
    let system;
    let locale = match preference {
        None | Some("system") => {
            system = sys_locale::get_locale().unwrap_or_default();
            &system
        }
        Some(locale) => locale,
    };
    let mut parts = locale.split(['-', '_']);
    match parts.next() {
        Some("zh") if parts.any(|part| part == "TW" || part == "Hant") => "zh_tw",
        Some("zh") => "zh_cn",
        Some("vi") => "vi_vn",
        Some("ko") => "ko_kr",
        Some("ja") => "ja_jp",
        _ => "en_us",
    }
}

/// Resolve translated leaves, keeping untranslated keys readable like the interactive client.
fn translate(value: &mut Value, translations: &Value) {
    match value {
        Value::String(text) => {
            if let Some(key) = text.strip_prefix('$') {
                *text = translations[key].as_str().unwrap_or(key).to_owned();
            }
        }
        Value::Array(items) => items.iter_mut().for_each(|v| translate(v, translations)),
        Value::Object(fields) => fields.values_mut().for_each(|v| translate(v, translations)),
        _ => {}
    }
}

/// Resolve controller and resource against the exact snapshot that compiled the queue.
pub(super) fn environment(
    obsyc: &ObsycState,
    locale: &str,
    translations: &Value,
    controller: &Value,
    resource: &Value,
    project_version: Option<&str>,
) -> Result<HashMap<String, String>, String> {
    let resolved = |definition: &Value| {
        let mut value = definition.clone();
        translate(&mut value, translations);
        value.to_string()
    };
    let mut version = get_version(obsyc)?;
    if !version.starts_with('v') {
        version.insert(0, 'v');
    }
    let mut env = HashMap::from([
        ("PI_INTERFACE_VERSION".into(), "v2.10.1".into()),
        ("PI_CLIENT_NAME".into(), "MXU".into()),
        ("PI_CLIENT_VERSION".into(), env!("CARGO_PKG_VERSION").into()),
        ("PI_CLIENT_OBSYCFW_VERSION".into(), version),
        ("PI_CLIENT_LANGUAGE".into(), locale.into()),
        ("PI_CONTROLLER".into(), resolved(controller)),
        ("PI_RESOURCE".into(), resolved(resource)),
    ]);
    if let Some(version) = project_version {
        env.insert("PI_VERSION".into(), version.into());
    }
    Ok(env)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn localize_nested_project_fields() {
        assert_eq!(language(Some("vi-VN")), "vi_vn");
        assert_eq!(language(Some("zh-Hant-TW")), "zh_tw");
        assert_eq!(language(Some("fr-FR")), "en_us");
        let mut data = json!({"label":"$title","items":["$missing", 2, "plain"]});
        translate(&mut data, &json!({"title":"Tiếng Việt"}));
        assert_eq!(
            data,
            json!({"label":"Tiếng Việt","items":["missing", 2, "plain"]})
        );
    }
}

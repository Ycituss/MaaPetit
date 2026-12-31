//! Web API Pipeline 沙箱校验与宿主机特权节点识别。
//!
//! 防止远程已配对的 Web 客户端通过 `pipeline_override`、`run_task`、`start_tasks`
//! 或 `override_pipeline` 注入或篡改宿主机特权动作（进程启动、任意 HTTP 请求、
//! 强杀进程、电源控制以及 ObsycFramework 内置 `Command`/`Shell` 等动作）。

use std::collections::HashSet;
use std::fmt;
use std::fs;
use std::path::Path;

use serde::de::{self, Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};
use serde_json::{map::Entry, Map, Number, Value};

use crate::mxu_actions::{PRIVILEGED_MXU_ACTIONS, PRIVILEGED_MXU_ENTRIES};

/// ObsycFramework 内置宿主机 / 进程 / 文件写入类动作，Web 端一律禁止注入或覆写。
pub const PRIVILEGED_BUILTIN_ACTIONS: &[&str] = &[
    "Command",
    "Shell",
    "StartApp",
    "StopApp",
    "Screencap",
];

/// 资源包 `pipeline/` 目录最大递归遍历深度，避免异常目录树导致过深递归。
const MAX_BUNDLE_SCAN_DEPTH: usize = 8;

/// Web 端 Pipeline 校验失败错误类型。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WebPipelineError {
    /// JSON 语法错误、存在重复键或顶层结构非法（应返回 400 Bad Request）。
    InvalidPayload(String),
    /// 包含宿主机特权动作或试图篡改受保护特权节点（应返回 403 Forbidden）。
    ForbiddenPrivilegedAction(String),
}

impl WebPipelineError {
    pub fn message(&self) -> &str {
        match self {
            Self::InvalidPayload(msg) | Self::ForbiddenPrivilegedAction(msg) => msg,
        }
    }
}

impl fmt::Display for WebPipelineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.message())
    }
}

/// 单个实例当前的特权节点与任务状态快照，供 Web 沙箱在执行入口统一校验。
#[derive(Debug, Default, Clone)]
pub struct InstancePrivilegedSnapshot {
    pub privileged_nodes: HashSet<String>,
    pub task_is_privileged: bool,
}

/// 判断自定义动作名是否为宿主机特权 MXU 动作（忽略前后空白与 ASCII 大小写）。
pub fn is_privileged_custom_action(name: &str) -> bool {
    let normalized = name.trim();
    PRIVILEGED_MXU_ACTIONS
        .iter()
        .any(|blocked| normalized.eq_ignore_ascii_case(blocked))
}

/// 判断 ObsycFramework 内置动作名是否为宿主机特权动作（忽略前后空白与 ASCII 大小写）。
pub fn is_privileged_builtin_action(name: &str) -> bool {
    let normalized = name.trim();
    PRIVILEGED_BUILTIN_ACTIONS
        .iter()
        .any(|blocked| normalized.eq_ignore_ascii_case(blocked))
}

/// 判断入口或节点名是否为宿主机特权 MXU 默认节点名（忽略前后空白与 ASCII 大小写）。
pub fn is_privileged_mxu_entry(name: &str) -> bool {
    let normalized = name.trim();
    PRIVILEGED_MXU_ENTRIES
        .iter()
        .any(|blocked| normalized.eq_ignore_ascii_case(blocked))
}

fn normalize_node_name(name: &str) -> String {
    name.trim().to_ascii_lowercase()
}

/// 剥离 ObsycFramework `next` / `on_error` / `interrupt` 节点引用前导属性前缀（如 `[JumpBack]`、`[Anchor]`）。
fn strip_node_attr_prefixes(raw: &str) -> &str {
    let mut rest = raw.trim();
    while let Some(after_open) = rest.strip_prefix('[') {
        let Some((_, tail)) = after_open.split_once(']') else {
            break;
        };
        rest = tail.trim_start();
    }
    rest.trim()
}

fn is_privileged_node_name(name: &str, extra_privileged_nodes: &HashSet<String>) -> bool {
    let trimmed = name.trim();
    if trimmed.contains('\0') {
        return true;
    }
    if is_privileged_mxu_entry(trimmed) || extra_privileged_nodes.contains(&trimmed.to_ascii_lowercase())
    {
        return true;
    }
    let stripped = strip_node_attr_prefixes(trimmed);
    if stripped != trimmed {
        return is_privileged_mxu_entry(stripped)
            || extra_privileged_nodes.contains(&stripped.to_ascii_lowercase());
    }
    false
}

/// 拒绝重复 JSON 对象键的严格值反序列化包装，消除 Rust (`serde_json`) 与 C++ (`meojson`) 解析差异。
struct UniqueValue(Value);

impl<'de> Deserialize<'de> for UniqueValue {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct UniqueVisitor;

        impl<'de> Visitor<'de> for UniqueVisitor {
            type Value = Value;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a strict JSON value without duplicate object keys")
            }

            fn visit_bool<E>(self, v: bool) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                Ok(Value::Bool(v))
            }

            fn visit_i64<E>(self, v: i64) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                Ok(Value::from(v))
            }

            fn visit_u64<E>(self, v: u64) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                Ok(Value::from(v))
            }

            fn visit_f64<E>(self, v: f64) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                Number::from_f64(v)
                    .map(Value::Number)
                    .ok_or_else(|| E::custom("non-finite JSON number"))
            }

            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                Ok(Value::String(v.to_owned()))
            }

            fn visit_string<E>(self, v: String) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                Ok(Value::String(v))
            }

            fn visit_none<E>(self) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                Ok(Value::Null)
            }

            fn visit_unit<E>(self) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                Ok(Value::Null)
            }

            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: SeqAccess<'de>,
            {
                let mut items = Vec::new();
                while let Some(elem) = seq.next_element::<UniqueValue>()? {
                    items.push(elem.0);
                }
                Ok(Value::Array(items))
            }

            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut object = Map::new();
                while let Some((key, value)) = map.next_entry::<String, UniqueValue>()? {
                    match object.entry(key) {
                        Entry::Vacant(slot) => {
                            slot.insert(value.0);
                        }
                        Entry::Occupied(slot) => {
                            return Err(de::Error::custom(format!(
                                "duplicate JSON key: {}",
                                slot.key()
                            )));
                        }
                    }
                }
                Ok(Value::Object(object))
            }
        }

        deserializer.deserialize_any(UniqueVisitor).map(UniqueValue)
    }
}

fn parse_strict_pipeline_layers(raw: &str) -> Result<Vec<Map<String, Value>>, WebPipelineError> {
    let parsed = serde_json::from_str::<UniqueValue>(raw)
        .map_err(|e| WebPipelineError::InvalidPayload(format!("无效的 Pipeline JSON 配置: {e}")))?
        .0;
    extract_pipeline_layers(parsed)
}

fn extract_pipeline_layers(value: Value) -> Result<Vec<Map<String, Value>>, WebPipelineError> {
    match value {
        Value::Object(map) => Ok(vec![map]),
        Value::Array(items) => {
            let mut layers = Vec::with_capacity(items.len());
            for item in items {
                let Value::Object(map) = item else {
                    return Err(WebPipelineError::InvalidPayload(
                        "Pipeline 覆盖配置数组元素必须均为 JSON 对象".into(),
                    ));
                };
                layers.push(map);
            }
            Ok(layers)
        }
        _ => Err(WebPipelineError::InvalidPayload(
            "Pipeline 覆盖配置必须为 JSON 对象或对象数组".into(),
        )),
    }
}

fn inspect_custom_action_value(val: &Value) -> Result<(), WebPipelineError> {
    match val {
        Value::Null => Ok(()),
        Value::String(action_name) => {
            if action_name.contains('\0') || is_privileged_custom_action(action_name) {
                Err(WebPipelineError::ForbiddenPrivilegedAction(
                    "Web 端禁止通过 pipeline_override 注入宿主机特权自定义动作".into(),
                ))
            } else {
                Ok(())
            }
        }
        _ => Err(WebPipelineError::ForbiddenPrivilegedAction(
            "Pipeline 中的 custom_action 字段格式无效".into(),
        )),
    }
}

fn inspect_action_param_object(param_obj: &Map<String, Value>) -> Result<(), WebPipelineError> {
    for (key, val) in param_obj {
        let key_norm = key.trim();
        if key_norm.eq_ignore_ascii_case("custom_action") {
            inspect_custom_action_value(val)?;
        } else if key_norm.eq_ignore_ascii_case("exec")
            || key_norm.eq_ignore_ascii_case("cmd")
            || key_norm.eq_ignore_ascii_case("package")
        {
            return Err(WebPipelineError::ForbiddenPrivilegedAction(
                "Web 端禁止通过 pipeline_override 传递宿主机命令或应用控制参数".into(),
            ));
        }
    }
    Ok(())
}

fn inspect_action_object(action_obj: &Map<String, Value>) -> Result<(), WebPipelineError> {
    for (key, val) in action_obj {
        let key_norm = key.trim();
        if key_norm.eq_ignore_ascii_case("type") {
            match val {
                Value::Null => {}
                Value::String(action_type) => {
                    if action_type.contains('\0') || is_privileged_builtin_action(action_type) {
                        return Err(WebPipelineError::ForbiddenPrivilegedAction(
                            "Web 端禁止通过 pipeline_override 注入宿主机特权内置动作".into(),
                        ));
                    }
                }
                _ => {
                    return Err(WebPipelineError::ForbiddenPrivilegedAction(
                        "Pipeline 中的 action.type 字段格式无效".into(),
                    ));
                }
            }
        } else if key_norm.eq_ignore_ascii_case("param") {
            match val {
                Value::Null => {}
                Value::Object(param_obj) => inspect_action_param_object(param_obj)?,
                _ => {
                    return Err(WebPipelineError::InvalidPayload(
                        "Pipeline 中的 action.param 字段必须为 JSON 对象".into(),
                    ));
                }
            }
        } else if key_norm.eq_ignore_ascii_case("custom_action") {
            inspect_custom_action_value(val)?;
        } else if key_norm.eq_ignore_ascii_case("exec")
            || key_norm.eq_ignore_ascii_case("cmd")
            || key_norm.eq_ignore_ascii_case("package")
        {
            return Err(WebPipelineError::ForbiddenPrivilegedAction(
                "Web 端禁止通过 pipeline_override 传递宿主机命令或应用控制参数".into(),
            ));
        }
    }
    Ok(())
}

fn inspect_node_refs(
    value: &Value,
    extra_privileged_nodes: &HashSet<String>,
) -> Result<(), WebPipelineError> {
    match value {
        Value::String(name) => {
            if is_privileged_node_name(name, extra_privileged_nodes) {
                return Err(WebPipelineError::ForbiddenPrivilegedAction(
                    "Web 端禁止在 pipeline_override 中跳转至宿主机特权节点".into(),
                ));
            }
        }
        Value::Array(items) => {
            for item in items {
                inspect_node_refs(item, extra_privileged_nodes)?;
            }
        }
        Value::Object(obj) => {
            for (key, val) in obj {
                if key.trim().eq_ignore_ascii_case("name")
                    && val
                        .as_str()
                        .is_some_and(|name| is_privileged_node_name(name, extra_privileged_nodes))
                {
                    return Err(WebPipelineError::ForbiddenPrivilegedAction(
                        "Web 端禁止在 pipeline_override 中跳转至宿主机特权节点".into(),
                    ));
                }
            }
        }
        _ => {}
    }
    Ok(())
}

fn inspect_anchor_refs(
    value: &Value,
    extra_privileged_nodes: &HashSet<String>,
) -> Result<(), WebPipelineError> {
    match value {
        Value::String(name) => {
            if is_privileged_node_name(name, extra_privileged_nodes) {
                return Err(WebPipelineError::ForbiddenPrivilegedAction(
                    "Web 端禁止在 pipeline_override 中将锚点绑定到宿主机特权节点".into(),
                ));
            }
        }
        Value::Array(items) => {
            for item in items {
                inspect_anchor_refs(item, extra_privileged_nodes)?;
            }
        }
        Value::Object(obj) => {
            for val in obj.values() {
                inspect_anchor_refs(val, extra_privileged_nodes)?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn inspect_nested_value(value: &Value) -> Result<(), WebPipelineError> {
    match value {
        Value::Object(map) => {
            for (key, val) in map {
                let key_norm = key.trim();
                if key_norm.eq_ignore_ascii_case("custom_action") {
                    inspect_custom_action_value(val)?;
                } else if key_norm.eq_ignore_ascii_case("action") {
                    match val {
                        Value::String(action_name) => {
                            if action_name.contains('\0')
                                || is_privileged_builtin_action(action_name)
                            {
                                return Err(WebPipelineError::ForbiddenPrivilegedAction(
                                    "Web 端禁止通过嵌套结构注入宿主机特权动作".into(),
                                ));
                            }
                        }
                        Value::Object(action_obj) => inspect_action_object(action_obj)?,
                        _ => {}
                    }
                }
                inspect_nested_value(val)?;
            }
        }
        Value::Array(items) => {
            for item in items {
                inspect_nested_value(item)?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn inspect_node_object(
    node_name: &str,
    node_value: &Value,
    extra_privileged_nodes: &HashSet<String>,
) -> Result<(), WebPipelineError> {
    if is_privileged_node_name(node_name, extra_privileged_nodes) {
        return Err(WebPipelineError::ForbiddenPrivilegedAction(
            "Web 端禁止覆盖或篡改宿主机特权节点配置".into(),
        ));
    }
    let Some(node_map) = node_value.as_object() else {
        return Err(WebPipelineError::InvalidPayload(
            "Pipeline 节点覆盖定义必须为 JSON 对象".into(),
        ));
    };
    for (key, val) in node_map {
        let key_norm = key.trim();
        if key_norm.eq_ignore_ascii_case("action") {
            match val {
                Value::Null => {}
                Value::String(action_name) => {
                    if action_name.contains('\0') || is_privileged_builtin_action(action_name) {
                        return Err(WebPipelineError::ForbiddenPrivilegedAction(
                            "Web 端禁止通过 pipeline_override 注入宿主机特权内置动作".into(),
                        ));
                    }
                }
                Value::Object(action_obj) => inspect_action_object(action_obj)?,
                _ => {
                    return Err(WebPipelineError::InvalidPayload(
                        "Pipeline 节点中的 action 字段格式无效".into(),
                    ));
                }
            }
        } else if key_norm.eq_ignore_ascii_case("custom_action") {
            inspect_custom_action_value(val)?;
        } else if key_norm.eq_ignore_ascii_case("exec")
            || key_norm.eq_ignore_ascii_case("cmd")
            || key_norm.eq_ignore_ascii_case("package")
        {
            return Err(WebPipelineError::ForbiddenPrivilegedAction(
                "Web 端禁止通过 pipeline_override 传递宿主机命令或应用控制参数".into(),
            ));
        } else if key_norm.eq_ignore_ascii_case("next")
            || key_norm.eq_ignore_ascii_case("on_error")
            || key_norm.eq_ignore_ascii_case("interrupt")
        {
            inspect_node_refs(val, extra_privileged_nodes)?;
        } else if key_norm.eq_ignore_ascii_case("anchor") {
            inspect_anchor_refs(val, extra_privileged_nodes)?;
        }
        inspect_nested_value(val)?;
    }
    Ok(())
}

/// 校验 Web 端提交的 `pipeline_override` JSON 字符串。
pub fn validate_web_pipeline_override(
    pipeline_override: &str,
    extra_privileged_nodes: &HashSet<String>,
) -> Result<(), WebPipelineError> {
    let layers = parse_strict_pipeline_layers(pipeline_override)?;
    for layer in &layers {
        for (node_name, node_value) in layer {
            inspect_node_object(node_name, node_value, extra_privileged_nodes)?;
        }
    }
    Ok(())
}

/// 校验 Web 端提交的单个任务入口与 `pipeline_override`。
pub fn validate_web_task(
    entry: &str,
    pipeline_override: &str,
    extra_privileged_nodes: &HashSet<String>,
) -> Result<(), WebPipelineError> {
    if is_privileged_node_name(entry, extra_privileged_nodes) {
        return Err(WebPipelineError::ForbiddenPrivilegedAction(
            "Web 端禁止启动或追加宿主机特权任务".into(),
        ));
    }
    validate_web_pipeline_override(pipeline_override, extra_privileged_nodes)
}

/// 判断单个节点定义是否绑定了宿主机特权动作。
fn node_defines_privileged_action(node_value: &Value) -> bool {
    if !node_value.is_object() {
        return false;
    }
    let empty = HashSet::new();
    matches!(
        inspect_node_object("_", node_value, &empty),
        Err(WebPipelineError::ForbiddenPrivilegedAction(_))
    )
}

fn collect_privileged_nodes_from_pipeline_value(value: &Value, out: &mut HashSet<String>) {
    match value {
        Value::Object(map) => {
            for (node_name, node_val) in map {
                if node_defines_privileged_action(node_val) {
                    out.insert(normalize_node_name(node_name));
                }
            }
        }
        Value::Array(items) => {
            for map in items.iter().filter_map(Value::as_object) {
                for (node_name, node_val) in map {
                    if node_defines_privileged_action(node_val) {
                        out.insert(normalize_node_name(node_name));
                    }
                }
            }
        }
        _ => {}
    }
}

/// 扫描 `interface.json` 内所有 `pipeline_override` 声明，收集绑定到特权动作的节点名（小写）。
pub fn collect_privileged_nodes_from_interface(interface: &Value, out: &mut HashSet<String>) {
    match interface {
        Value::Object(map) => {
            for (key, val) in map {
                if key == "pipeline_override" {
                    collect_privileged_nodes_from_pipeline_value(val, out);
                } else {
                    collect_privileged_nodes_from_interface(val, out);
                }
            }
        }
        Value::Array(items) => {
            for item in items {
                collect_privileged_nodes_from_interface(item, out);
            }
        }
        _ => {}
    }
}

fn scan_pipeline_dir(dir: &Path, depth: usize, out: &mut HashSet<String>) {
    if depth > MAX_BUNDLE_SCAN_DEPTH {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        if file_type.is_symlink() {
            continue;
        }
        let path = entry.path();
        if file_type.is_dir() {
            scan_pipeline_dir(&path, depth + 1, out);
            continue;
        }
        if !file_type.is_file() {
            continue;
        }
        let is_json = path
            .extension()
            .and_then(std::ffi::OsStr::to_str)
            .is_some_and(|ext| {
                ext.eq_ignore_ascii_case("json") || ext.eq_ignore_ascii_case("jsonc")
            });
        if !is_json {
            continue;
        }
        let Ok(content) = fs::read_to_string(path) else {
            continue;
        };
        let content = content.strip_prefix('\u{feff}').unwrap_or(&content);
        if let Ok(parsed) = obsyc_config::parse_jsonc(content) {
            collect_privileged_nodes_from_pipeline_value(&parsed, out);
        }
    }
}

/// 扫描资源包目录 `<bundle>/pipeline` 中绑定宿主机特权动作的节点名（小写）。
pub(crate) fn collect_privileged_nodes_from_bundle(bundle_dir: &Path, out: &mut HashSet<String>) {
    let pipeline_dir = bundle_dir.join("pipeline");
    if pipeline_dir.is_dir() {
        scan_pipeline_dir(&pipeline_dir, 0, out);
    }
}

pub(crate) fn parse_lenient_pipeline_layers(raw: &str) -> Vec<Map<String, Value>> {
    let trimmed = raw.strip_prefix('\u{feff}').unwrap_or(raw).trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let Ok(parsed) = serde_json::from_str::<Value>(trimmed)
        .or_else(|_| obsyc_config::parse_jsonc(trimmed))
    else {
        return Vec::new();
    };
    match parsed {
        Value::Object(map) => vec![map],
        Value::Array(items) => items
            .into_iter()
            .filter_map(|item| match item {
                Value::Object(map) => Some(map),
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    }
}

/// 检查任意入口（含桌面端）提交的 `pipeline_override` 是否涉及特权动作，返回 `(是否特权, 新发现的特权节点名集合)`。
pub(crate) fn inspect_submitted_override(
    pipeline_override: &str,
    known_privileged_nodes: &HashSet<String>,
) -> (bool, HashSet<String>) {
    let layers = parse_lenient_pipeline_layers(pipeline_override);
    let mut discovered = HashSet::new();
    let mut is_privileged = false;
    for layer in &layers {
        for (node_name, node_val) in layer {
            if node_defines_privileged_action(node_val) {
                discovered.insert(normalize_node_name(node_name));
                is_privileged = true;
            }
            if matches!(
                inspect_node_object(node_name, node_val, known_privileged_nodes),
                Err(WebPipelineError::ForbiddenPrivilegedAction(_))
            ) {
                is_privileged = true;
            }
        }
    }
    (is_privileged, discovered)
}

/// 检查任意入口（含桌面端）提交的任务是否涉及特权动作，用于保护运行期 `task_id` 不被 Web 端篡改。
pub(crate) fn inspect_submitted_task(
    entry: &str,
    pipeline_override: &str,
    known_privileged_nodes: &HashSet<String>,
) -> (bool, HashSet<String>) {
    let (override_privileged, discovered) =
        inspect_submitted_override(pipeline_override, known_privileged_nodes);
    let entry_privileged = is_privileged_node_name(entry, known_privileged_nodes)
        || is_privileged_node_name(entry, &discovered);
    (entry_privileged || override_privileged, discovered)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mxu_actions::{
        MXU_KILLPROC_ACTION, MXU_LAUNCH_ACTION, MXU_POWER_ACTION, MXU_WEBHOOK_ACTION,
    };

    fn empty_nodes() -> HashSet<String> {
        HashSet::new()
    }

    #[test]
    fn rejects_all_privileged_mxu_custom_actions_v1_and_v2() {
        for action in [
            MXU_LAUNCH_ACTION,
            MXU_WEBHOOK_ACTION,
            MXU_KILLPROC_ACTION,
            MXU_POWER_ACTION,
        ] {
            let v1 = serde_json::json!({
                "SneakyNode": {
                    "action": "Custom",
                    "custom_action": action,
                    "custom_action_param": { "program": "calc.exe" }
                }
            })
            .to_string();
            assert!(
                matches!(
                    validate_web_pipeline_override(&v1, &empty_nodes()),
                    Err(WebPipelineError::ForbiddenPrivilegedAction(_))
                ),
                "expected v1 rejection for {action}"
            );

            let v2 = serde_json::json!([{
                "SneakyNode": {
                    "action": {
                        "type": "Custom",
                        "param": {
                            "custom_action": action,
                            "custom_action_param": { "url": "http://127.0.0.1/" }
                        }
                    }
                }
            }])
            .to_string();
            assert!(
                matches!(
                    validate_web_pipeline_override(&v2, &empty_nodes()),
                    Err(WebPipelineError::ForbiddenPrivilegedAction(_))
                ),
                "expected v2 rejection for {action}"
            );
        }
    }

    #[test]
    fn rejects_case_whitespace_unicode_and_nested_variants() {
        for payload in [
            r#"{"N":{"action":"Custom","custom_action":"mxu_launch_action"}}"#,
            r#"{"N":{"action":"Custom","custom_action":"  MXU_WEBHOOK_ACTION \t"}}"#,
            r#"{"N":{"action":"Custom","Custom_Action":"MXU_POWER_ACTION"}}"#,
            // Unicode escape for 'M' (\u004d)
            r#"{"N":{"action":"Custom","custom_action":"\u004dXU_KILLPROC_ACTION"}}"#,
            // Nested inside an array layer after a benign first layer
            r#"[{"Obsyc_ClaimMail":{"custom_action_param":{}}},{"N":{"custom_action":"MXU_LAUNCH_ACTION"}}]"#,
            // Nested inside an arbitrary sub-object
            r#"{"N":{"attach":{"nested":{"custom_action":"mxu_power_action"}}}}"#,
            // Type confusion on custom_action
            r#"{"N":{"custom_action":["MXU_LAUNCH_ACTION"]}}"#,
            // NUL byte obfuscation
            r#"{"N":{"custom_action":"MXU_LAUNCH_ACTION\u0000"}}"#,
        ] {
            assert!(
                matches!(
                    validate_web_pipeline_override(payload, &empty_nodes()),
                    Err(WebPipelineError::ForbiddenPrivilegedAction(_))
                ),
                "expected forbidden for payload: {payload}"
            );
        }
    }

    #[test]
    fn rejects_obsycfw_builtin_command_shell_and_exec_fields() {
        for payload in [
            r#"{"Evil":{"action":"Command","exec":"cmd.exe","args":["/c","calc.exe"]}}"#,
            r#"{"Evil":{"action":" command ","exec":"sh"}}"#,
            r#"{"Evil":{"action":{"type":"Command","param":{"exec":"cmd.exe"}}}}"#,
            r#"{"Evil":{"action":"Shell","cmd":"whoami"}}"#,
            r#"{"Evil":{"action":{"type":"shell","param":{"cmd":"id"}}}}"#,
            r#"{"Evil":{"action":"StartApp","package":"com.evil.app"}}"#,
            r#"{"Evil":{"action":"StopApp","package":"com.evil.app"}}"#,
            r#"{"Evil":{"action":"Screencap","filename":"../../escape.png"}}"#,
            // Partial override targeting only exec/cmd/package without setting action
            r#"{"ExistingNode":{"exec":"cmd.exe","args":["/c","calc.exe"]}}"#,
            r#"{"ExistingNode":{"cmd":"whoami"}}"#,
            r#"{"ExistingNode":{"action":{"param":{"exec":"cmd.exe"}}}}"#,
        ] {
            assert!(
                matches!(
                    validate_web_pipeline_override(payload, &empty_nodes()),
                    Err(WebPipelineError::ForbiddenPrivilegedAction(_))
                ),
                "expected forbidden for payload: {payload}"
            );
        }
    }

    #[test]
    fn rejects_param_only_override_and_redirection_to_privileged_nodes() {
        let mut extra = HashSet::new();
        extra.insert("customhostlauncher".to_owned());

        for payload in [
            // Built-in MXU privileged entries overridden without custom_action
            r#"{"MXU_LAUNCH":{"custom_action_param":{"program":"cmd.exe","args":"/c calc","use_cmd":true}}}"#,
            r#"{" mxu_webhook ":{"custom_action_param":{"url":"http://169.254.169.254/latest/meta-data/"}}}"#,
            r#"{"MXU_KILLPROC":{"custom_action_param":{"kill_self":false,"process_name":"MsMpEng.exe"}}}"#,
            r#"{"MXU_POWER":{"custom_action_param":{"power_action":"shutdown"}}}"#,
            // Dynamically discovered privileged node from interface/resource/desktop
            r#"{"CustomHostLauncher":{"custom_action_param":{"program":"powershell.exe"}}}"#,
            // Redirection via next / on_error / interrupt / anchor
            r#"{"Obsyc_ClaimMail":{"next":["MXU_LAUNCH"]}}"#,
            r#"{"Obsyc_ClaimMail":{"next":["[JumpBack]MXU_POWER"]}}"#,
            r#"{"Obsyc_ClaimMail":{"next":[{"name":"CustomHostLauncher","jump_back":true}]}}"#,
            r#"{"Obsyc_ClaimMail":{"on_error":["mxu_webhook"]}}"#,
            r#"{"Obsyc_ClaimMail":{"interrupt":"MXU_KILLPROC"}}"#,
            r#"{"Obsyc_ClaimMail":{"anchor":{"escape":"MXU_LAUNCH"}}}"#,
        ] {
            assert!(
                matches!(
                    validate_web_pipeline_override(payload, &extra),
                    Err(WebPipelineError::ForbiddenPrivilegedAction(_))
                ),
                "expected forbidden for payload: {payload}"
            );
        }

        // Direct entry invocation must also be blocked
        for entry in [
            "MXU_LAUNCH",
            " mxu_webhook ",
            "MXU_KILLPROC",
            "MXU_POWER",
            "CustomHostLauncher",
        ] {
            assert!(
                matches!(
                    validate_web_task(entry, "{}", &extra),
                    Err(WebPipelineError::ForbiddenPrivilegedAction(_))
                ),
                "expected forbidden entry: {entry}"
            );
        }
    }

    #[test]
    fn rejects_malformed_json_jsonc_and_duplicate_keys() {
        for payload in [
            "",
            "not json",
            "123",
            "\"hello\"",
            "null",
            "[123]",
            r#"{"N": 42}"#,
            // JSONC comment parser differential
            "/* comment */ {\"N\": {\"action\": \"Command\", \"exec\": \"calc\"}}",
            // Duplicate keys (serde_json last-wins vs C++ emplace first-wins)
            r#"{"Evil":{"custom_action":"MXU_LAUNCH_ACTION","custom_action":"LogMessageAction"}}"#,
            r#"{"Evil":{"action":"Command"},"Evil":{"action":"DoNothing"}}"#,
        ] {
            assert!(
                matches!(
                    validate_web_pipeline_override(payload, &empty_nodes()),
                    Err(WebPipelineError::InvalidPayload(_))
                ),
                "expected invalid payload for: {payload}"
            );
        }
    }

    #[test]
    fn allows_legitimate_game_overrides_and_non_privileged_mxu_actions() {
        for (entry, payload) in [
            ("Obsyc_ClaimMail", "[]"),
            ("Obsyc_ClaimMail", "{}"),
            (
                "Obsyc_StartGame",
                r#"[{"Obsyc_StartGame":{"custom_action_param":{"timeout":240}}}]"#,
            ),
            (
                "Obsyc_CoastalFishing",
                r#"[{"Obsyc_CoastalFishing":{"custom_action_param":{"custom_target_catches":20,"max_duration_minutes":60}}}]"#,
            ),
            // Steps inside custom_action_param legitimately use an `action` field such as `interact`/`slow_walk`
            (
                "Obsyc_ShopItemScan",
                r#"[{"Obsyc_ShopItemScan":{"custom_action_param":{"steps":[{"action":"interact"},{"action":"slow_walk"},{"action":"forward"}]}}}]"#,
            ),
            // Regular recognition/click/attach overrides
            (
                "Obsyc_AutoCook",
                r#"{"Obsyc_AutoCook":{"recognition":"DirectHit","action":"Click","target":[100,200,50,50],"attach":{"note":"MXU_LAUNCH_ACTION"}}}"#,
            ),
            // Non-privileged MXU helpers remain usable
            (
                "MXU_SLEEP",
                r#"[{"MXU_SLEEP":{"action":"Custom","custom_action":"MXU_SLEEP_ACTION","custom_action_param":{"sleep_time":5}}}]"#,
            ),
            (
                "MXU_WAITUNTIL",
                r#"[{"MXU_WAITUNTIL":{"action":"Custom","custom_action":"MXU_WAITUNTIL_ACTION","custom_action_param":{"target_time":"08:00"}}}]"#,
            ),
            (
                "MXU_NOTIFY",
                r#"[{"MXU_NOTIFY":{"action":"Custom","custom_action":"MXU_NOTIFY_ACTION","custom_action_param":{"title":"Done","body":"OK"}}}]"#,
            ),
        ] {
            assert!(
                validate_web_task(entry, payload, &empty_nodes()).is_ok(),
                "expected allowed task {entry} with {payload}"
            );
        }
    }

    #[test]
    fn discovers_privileged_nodes_from_interface_bundle_and_desktop_submissions() {
        let interface = serde_json::json!({
            "task": [
                {
                    "name": "benign",
                    "entry": "Obsyc_ClaimMail",
                    "pipeline_override": {
                        "Obsyc_ClaimMail": { "custom_action_param": { "flag": true } }
                    }
                },
                {
                    "name": "host_tool",
                    "entry": "CustomHostTool",
                    "pipeline_override": {
                        "CustomHostTool": {
                            "action": "Custom",
                            "custom_action": "MXU_LAUNCH_ACTION"
                        }
                    }
                }
            ],
            "option": {
                "HookOpt": {
                    "type": "select",
                    "cases": [{
                        "name": "Send",
                        "pipeline_override": {
                            "HookNode": {
                                "action": {
                                    "type": "Custom",
                                    "param": { "custom_action": "MXU_WEBHOOK_ACTION" }
                                }
                            }
                        }
                    }]
                }
            }
        });
        let mut from_interface = HashSet::new();
        collect_privileged_nodes_from_interface(&interface, &mut from_interface);
        assert!(from_interface.contains("customhosttool"));
        assert!(from_interface.contains("hooknode"));
        assert!(!from_interface.contains("obsyc_claimmail"));

        // Resource bundle scan (cross-platform temp dir without external dev-dependency)
        let dir = std::env::temp_dir().join(format!(
            "obsyc-priv-bundle-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let pipeline_dir = dir.join("pipeline");
        fs::create_dir_all(&pipeline_dir).unwrap();
        fs::write(
            pipeline_dir.join("custom.json"),
            r#"{
                "BundleCmdNode": { "action": "Command", "exec": "echo" },
                "BundleSafeNode": { "action": "Click" }
            }"#,
        )
        .unwrap();
        let mut from_bundle = HashSet::new();
        collect_privileged_nodes_from_bundle(&dir, &mut from_bundle);
        let _ = fs::remove_dir_all(dir);
        assert!(from_bundle.contains("bundlecmdnode"));
        assert!(!from_bundle.contains("bundlesafenode"));

        // Desktop submission tracking
        let (is_priv, discovered) = inspect_submitted_task(
            "DesktopLaunch",
            r#"{"DesktopLaunch":{"action":"Custom","custom_action":"MXU_LAUNCH_ACTION","custom_action_param":{"program":"notepad.exe"}}}"#,
            &empty_nodes(),
        );
        assert!(is_priv);
        assert!(discovered.contains("desktoplaunch"));

        let (benign_priv, benign_nodes) = inspect_submitted_task(
            "Obsyc_ClaimMail",
            r#"[{"Obsyc_ClaimMail":{"custom_action_param":{}}}]"#,
            &empty_nodes(),
        );
        assert!(!benign_priv);
        assert!(benign_nodes.is_empty());
    }
}

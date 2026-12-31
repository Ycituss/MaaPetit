//! The session under which a task reports what it found (`layers/l4/task_report.py`): by it the page that shows a report, and the
//! host that puts it into the records (`obsyc-account/src/scan_reports.rs`), tell it from all others.
//!
//! A page gives one to the task that it starts. Out of the queue or from a schedule a task comes without. Its node says that it takes
//! one (`"custom_action_param": { "session": "" }` in `resource/pipeline`), and it gets it here, where every task is started.
use std::borrow::Cow;

use obsyc_framework::resource::Resource;
use serde_json::{json, Map, Value};

use crate::pipeline_guard::parse_lenient_pipeline_layers;

/// The parameters of a task, as whoever started it gave them: the last layer that has some takes the place of all before it.
fn given(entry: &str, layers: &[Map<String, Value>]) -> Option<Map<String, Value>> {
    layers.iter().rev().find_map(|layer| layer.get(entry)?.get("custom_action_param")?.as_object().cloned())
}

pub(crate) fn session_of(entry: &str, pipeline_override: &str) -> Option<String> {
    let params = given(entry, &parse_lenient_pipeline_layers(pipeline_override))?;
    params.get("session")?.as_str().filter(|session| !session.is_empty()).map(str::to_owned)
}

/// What to start a task with: the same, or with a session of its own when it takes one and came without.
pub(crate) fn with_session<'a>(resource: &Resource, entry: &str, pipeline_override: &'a str) -> Cow<'a, str> {
    if session_of(entry, pipeline_override).is_some() {
        return Cow::Borrowed(pipeline_override);
    }
    // Asked for a node that it does not have, the framework notes an error in its log.
    let known = resource.node_list().is_ok_and(|nodes| nodes.iter().any(|node| node == entry));
    let node = known.then(|| resource.get_node_data(entry).ok().flatten()).flatten();
    let started = node.and_then(|node| with_new_session(entry, &node, pipeline_override));
    started.map_or(Cow::Borrowed(pipeline_override), Cow::Owned)
}

/// `node`: as the framework has it. `None` when its task takes no session.
fn with_new_session(entry: &str, node: &str, pipeline_override: &str) -> Option<String> {
    let node: Value = serde_json::from_str(node).ok()?;
    let own = node.pointer("/action/param/custom_action_param")?.as_object().filter(|own| own.contains_key("session"))?;
    let mut layers = parse_lenient_pipeline_layers(pipeline_override);
    let mut params = given(entry, &layers).unwrap_or_else(|| own.clone());
    params.insert("session".into(), json!(uuid::Uuid::new_v4().simple().to_string()));
    layers.push(Map::from_iter([(entry.to_owned(), json!({ "custom_action_param": params }))]));
    serde_json::to_string(&layers).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// As the framework answers (`tests/test_task_end_order.py` asks it).
    fn node(params: Value) -> String {
        json!({ "action": { "param": { "custom_action": "scan", "custom_action_param": params }, "type": "Custom" }, "timeout": 900 }).to_string()
    }

    #[test]
    fn a_task_that_takes_a_session_and_comes_without_gets_one_of_its_own() {
        let takes_one = node(json!({ "session": "" }));
        let start = |entry: &str, given: &str| with_new_session(entry, &takes_one, given).unwrap();
        for given in ["", "[]", "{}", r#"[{ "Other": { "custom_action_param": { "session": "of another" } } }]"#] {
            let (first, second) = (session_of("Scan", &start("Scan", given)).unwrap(), session_of("Scan", &start("Scan", given)).unwrap());
            assert!(first.len() == 32 && first.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) && first != second, "{given}: {first}");
        }
        // What was chosen for it stays, as the last layer has it.
        let started = start("Scan", r#"[{ "Scan": { "custom_action_param": { "speed": 1, "tabs": ["fish"] } } }, { "Scan": { "timeout": 5, "custom_action_param": { "speed": 2, "session": "" } } }]"#);
        let layers = parse_lenient_pipeline_layers(&started);
        let params = given("Scan", &layers).unwrap();
        assert_eq!((params.get("speed"), params.get("tabs"), &layers[1]["Scan"]["timeout"]), (Some(&json!(2)), None, &json!(5)));
    }

    #[test]
    fn a_task_that_takes_none_or_has_one_is_started_as_it_came() {
        for takes_none in [node(json!({})), node(Value::Null), "{}".into(), "no node".into()] {
            assert_eq!(with_new_session("Mail", &takes_none, "[]"), None, "{takes_none}");
        }
        let given = r#"[{ "Scan": { "custom_action_param": { "session": "of the page" } } }, { "Scan": { "timeout": 5 } }]"#;
        assert_eq!(session_of("Scan", given).as_deref(), Some("of the page"));
        assert_eq!((session_of("Mail", given), session_of("Scan", r#"[{ "Scan": { "custom_action_param": { "session": "" } } }]"#)), (None, None));
    }
}

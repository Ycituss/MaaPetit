//! Tasks merged into another one. Saved flows follow when the file is read, so the desktop,
//! browsers (which only see declared options) and scheduled runs all work with current names.
use serde_json::{json, Map, Value};

const OLD_AUTO_COOK: &str = "auto_cook_next";

pub(crate) fn migrate(config: &mut Value) {
    for scope in ["instances", "recentlyClosed"] {
        let flows = config.get_mut(scope).and_then(Value::as_array_mut);
        for flow in flows.into_iter().flatten() {
            let tasks = flow.get_mut("tasks").and_then(Value::as_array_mut);
            for task in tasks.into_iter().flatten().filter_map(Value::as_object_mut) {
                merge_auto_cook(task);
            }
        }
    }
}

/// The experimental refactored Auto-Cooking became Auto-Cooking itself. Its options keep their
/// values under the published prefix; its own portion count is now one way to set the cooking
/// limit. Left out, blank or 0 it meant no limit. Anything else is kept as it was: a count goes
/// on as that limit, and what is not one is refused before a run until it is corrected, for no
/// limit would use up the ingredients. Shared flows are read by the client, which does the same
/// (`client/src/tasks/autoCookMigration.ts`).
fn merge_auto_cook(task: &mut Map<String, Value>) {
    if task.get("taskName").and_then(Value::as_str) != Some(OLD_AUTO_COOK) {
        return;
    }
    task.insert("taskName".into(), json!("auto_cook"));
    let Some(options) = task.get_mut("optionValues").and_then(Value::as_object_mut) else {
        return;
    };
    let mut renamed: Map<String, Value> = std::mem::take(options)
        .into_iter()
        .map(|(key, value)| match key.strip_prefix("AutoCookNext_") {
            Some(name) => (format!("AutoCook_{name}"), value),
            None => (key, value),
        })
        .collect();
    let portions = match renamed.remove("AutoCook_SelectedPortions") {
        Some(option) => match &option["values"]["portions"] {
            Value::Null => String::new(),
            Value::String(text) => text.clone(),
            other => other.to_string(), // an input holds text: a number stays that number
        },
        None => String::new(),
    };
    if !matches!(portions.trim(), "" | "0") {
        renamed.insert(
            "AutoCook_SelectedPortions".into(),
            json!({"type": "input", "values": {"portions": portions}}),
        );
        renamed.insert(
            "AutoCook_MaxRounds".into(),
            json!({"type": "select", "caseName": "portions"}),
        );
    }
    *options = renamed;
}

#[cfg(test)]
mod tests {
    use super::migrate;
    use crate::AppConfigState;
    use serde_json::{json, Value};

    fn select(case: &str) -> Value {
        json!({"type": "select", "caseName": case})
    }

    /// The same table as in `client/tests/autoCookMigration.test.ts`.
    #[test]
    fn only_a_left_out_blank_or_zero_portion_count_means_no_limit() {
        let limit = |options: Value| {
            let mut config = json!({"instances": [{"tasks": [
                {"taskName": "auto_cook_next", "optionValues": options}]}]});
            migrate(&mut config);
            config["instances"][0]["tasks"][0]["optionValues"].clone()
        };
        assert_eq!(limit(json!({})), json!({}));
        for none in [json!(null), json!(""), json!("  "), json!("0"), json!(" 0 "), json!(0)] {
            let old = json!({"type": "input", "values": {"portions": none}});
            assert_eq!(limit(json!({"AutoCookNext_SelectedPortions": old})), json!({}));
        }
        for (old, kept) in [
            (json!("1"), "1"), (json!("999"), "999"), (json!(7), "7"),
            (json!("-1"), "-1"), (json!("abc"), "abc"), (json!("2.5"), "2.5"), (json!("1e2"), "1e2"),
            (json!("1000"), "1000"), (json!("007"), "007"), (json!(-1), "-1"), (json!(true), "true"),
            (json!(["5"]), "[\"5\"]"),
        ] {
            let old = json!({"type": "input", "values": {"portions": old}});
            assert_eq!(
                limit(json!({"AutoCookNext_SelectedPortions": old})),
                json!({"AutoCook_MaxRounds": select("portions"),
                    "AutoCook_SelectedPortions": {"type": "input", "values": {"portions": kept}}})
            );
        }
    }

    #[test]
    fn a_saved_flow_of_the_experimental_task_keeps_its_settings_everywhere() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../..");
        let data = std::env::temp_dir().join(format!("obsyc-renamed-{}", std::process::id()));
        let file = data.join("config/mxu-Obsyc.json");
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        let plan = r#"[{"recipe":"时鱼汤","portions":8}]"#;
        let old = json!({"version": "1.0", "settings": {}, "instances": [{"id": "i", "name": "做菜", "tasks": [
            {"id": "plan", "taskName": "auto_cook_next", "customName": "晚饭", "enabled": true, "optionValues": {
                "AutoCookNext_Scope": select("plan"),
                "AutoCookNext_Plan": {"type": "input", "values": {"plan": plan}},
                "AutoCookNext_MaxQuality": select("purple"),
                "AutoCookNext_SelectedPortions": {"type": "input", "values": {"portions": "0"}}}},
            {"id": "seven", "taskName": "auto_cook_next", "enabled": true, "optionValues": {
                "AutoCookNext_SelectedPortions": {"type": "input", "values": {"portions": "7"}}}},
            {"id": "rounds", "taskName": "auto_cook", "enabled": true, "optionValues": {
                "AutoCook_MaxRounds": select("custom"),
                "AutoCook_CustomRounds": {"type": "input", "values": {"rounds": "37"}}}}]}],
            "recentlyClosed": [{"id": "c", "name": "旧的", "tasks": [{"id": "x", "taskName": "auto_cook_next"}]}]});
        std::fs::write(&file, old.to_string()).unwrap();

        let store = AppConfigState::acquire(&root, &data).unwrap();
        let saved = store.snapshot().value.clone();
        let tasks = &saved["instances"][0]["tasks"];
        assert_eq!(tasks[0]["taskName"], "auto_cook");
        assert_eq!(tasks[0]["customName"], "晚饭");
        assert_eq!(
            tasks[0]["optionValues"],
            json!({"AutoCook_Scope": select("plan"), "AutoCook_MaxQuality": select("purple"),
                "AutoCook_Plan": {"type": "input", "values": {"plan": plan}}})
        );
        assert_eq!(tasks[1]["optionValues"]["AutoCook_MaxRounds"], select("portions"));
        assert_eq!(
            tasks[1]["optionValues"]["AutoCook_SelectedPortions"]["values"]["portions"],
            "7"
        );
        assert_eq!(tasks[2], old["instances"][0]["tasks"][2]); // the published task stays as saved
        assert_eq!(saved["recentlyClosed"][0]["tasks"][0]["taskName"], "auto_cook");
        // A browser sees declared options only: the plan must be there under its new name.
        let view = store.web_config();
        let seen = &view["config"]["instances"][0]["tasks"][0];
        assert_eq!(seen["optionValues"]["AutoCook_Scope"]["caseName"], "plan");
        assert_eq!(seen["optionValues"]["AutoCook_Plan"]["values"]["plan"], plan);
        drop(store);
        // Written back, so the next start reads the current names.
        let written = std::fs::read_to_string(&file).unwrap();
        assert!(!written.contains("auto_cook_next") && !written.contains("AutoCookNext_"));
        std::fs::remove_dir_all(data).unwrap();
    }
}

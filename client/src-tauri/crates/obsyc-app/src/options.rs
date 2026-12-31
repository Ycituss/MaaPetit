//! Resolve saved Obsyc options in project, resource, controller and task order.
use obsyc_obsyc::TaskConfig;
use serde_json::{json, Value};
use std::collections::HashMap;

pub(super) fn items(value: &Value) -> &[Value] {
    value.as_array().map(Vec::as_slice).unwrap_or_default()
}

/// A task can narrow its controller and resource scope.
fn compatible(item: &Value, controller: &Value, resource: &Value) -> bool {
    [("controller", controller), ("resource", resource)]
        .into_iter()
        .all(|(key, definition)| {
            let allowed = items(&item[key]);
            allowed.is_empty() || allowed.contains(&definition["name"])
        })
}

/// Merge nested custom action parameters before Obsyc's shallow node replacement.
fn merge(current: &mut Value, new: &Value) {
    if let (Some(object), Some(fields)) = (current.as_object_mut(), new.as_object()) {
        for (key, value) in fields {
            merge(object.entry(key).or_insert(Value::Null), value);
        }
    } else {
        current.clone_from(new);
    }
}

fn substitute(value: &mut Value, inputs: &HashMap<String, Value>) {
    match value {
        Value::String(text) => {
            if let Some(replacement) = inputs.get(text) {
                value.clone_from(replacement);
                return;
            }
            let mut rest = text.as_str();
            let mut out = String::new();
            while let Some((before, after)) = rest.split_once('{') {
                out.push_str(before);
                let Some((name, tail)) = after.split_once('}') else {
                    out.push('{');
                    rest = after;
                    break;
                };
                let token = format!("{{{name}}}");
                match inputs.get(&token) {
                    Some(Value::String(s)) => out.push_str(s),
                    Some(v) => out.push_str(&v.to_string()),
                    None => out.push_str(&token),
                }
                rest = tail;
            }
            out.push_str(rest);
            *text = out;
        }
        Value::Object(map) => {
            for node in map.values_mut() {
                substitute(node, inputs);
            }
        }
        Value::Array(list) => {
            for node in list {
                substitute(node, inputs);
            }
        }
        _ => {}
    }
}

/// Canonical task name and entry point for launching/re-entering the game.
pub(crate) const START_GAME_TASK_NAME: &str = "start_game";
pub(crate) const START_GAME_ENTRY: &str = "Obsyc_StartGame";

pub(crate) fn canonical_task_name(name: &str) -> &str {
    match name {
        "__MXU_PRETASK__start_game" | "__MXU_PRETASK__start_game_macos" => START_GAME_TASK_NAME,
        other => other,
    }
}

pub(crate) fn is_start_game_task_name(name: &str) -> bool {
    canonical_task_name(name) == START_GAME_TASK_NAME
}

pub(crate) fn is_start_game_task_config(task: &TaskConfig) -> bool {
    task.entry == START_GAME_ENTRY
        || task
            .task_name
            .as_deref()
            .is_some_and(is_start_game_task_name)
}

/// Launch parameters resolved from a single `start_game` queue entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct LaunchSpec {
    pub path: String,
    pub timeout: u16,
    pub selected_task_id: Option<String>,
}

/// One contiguous pipeline execution segment sharing a single connected controller.
pub(super) struct Segment {
    pub launch: Option<LaunchSpec>,
    pub tasks: Vec<TaskConfig>,
}

/// Preparation and native submission use the same resolved, segmented queue.
pub(super) struct Queue {
    pub segments: Vec<Segment>,
}

impl Queue {
    pub(super) fn first_launch(&self) -> Option<&LaunchSpec> {
        self.segments.first().and_then(|segment| segment.launch.as_ref())
    }

    pub(super) fn total_tasks(&self) -> usize {
        self.segments.iter().map(|segment| segment.tasks.len()).sum()
    }

    pub(super) fn all_tasks(&self) -> impl Iterator<Item = &TaskConfig> {
        self.segments.iter().flat_map(|segment| segment.tasks.iter())
    }

    pub(super) fn all_tasks_mut(&mut self) -> impl Iterator<Item = &mut TaskConfig> {
        self.segments
            .iter_mut()
            .flat_map(|segment| segment.tasks.iter_mut())
    }
}

/// Borrow immutable declarations while compiling a single instance.
pub(super) struct Options<'a> {
    pub project: obsyc_config::Project<'a>,
    pub controller: &'a Value,
    pub resource: &'a Value,
    pub global: &'a Value,
}
impl Options<'_> {
    pub(super) fn enabled(&self, saved: &Value) -> bool {
        self.controller["name"]
            .as_str()
            .and_then(|key| saved["enabledByController"][key].as_bool())
            .unwrap_or(saved["enabled"] == true)
    }

    fn collect(
        &self,
        keys: &Value,
        values: &Value,
        out: &mut Vec<Value>,
        depth: u8,
    ) -> Result<(), String> {
        if depth > 32 {
            return Err("嵌套选项过深".into());
        }
        for key in items(keys) {
            let key = key.as_str().ok_or("无效选项名称")?;
            let option = &self.project.options[key];
            if !compatible(option, self.controller, self.resource) {
                continue;
            }
            let saved = &values[key];
            let default = &option["default_case"];
            match option["type"].as_str().unwrap_or("select") {
                "input" => {
                    let mut parameters = HashMap::new();
                    let required = option["min_filled"].as_u64();
                    let mut filled = 0;
                    for input in items(&option["inputs"]) {
                        let name = input["name"].as_str().ok_or("输入项缺少名称")?;
                        let secret = saved["encryptedValues"][name]
                            .as_str()
                            .map(|encoded| {
                                obsyc_config::input_secret(self.project.name, key, name, encoded)
                                    .map_err(|_| format!("无法读取 {key}.{name}"))
                            })
                            .transpose()?;
                        let text = secret
                            .as_deref()
                            .or_else(|| saved["values"][name].as_str())
                            .or_else(|| input["default"].as_str())
                            .unwrap_or_default();
                        let trimmed = text.trim();
                        if !trimmed.is_empty() {
                            filled += 1;
                        }
                        let value = match input["pipeline_type"].as_str() {
                            // A partially filled group uses zero for each unused limit.
                            Some("int") if trimmed.is_empty() && required.is_some() => json!(0),
                            Some("int") => {
                                let number = if trimmed.is_empty() {
                                    input["default"].as_str().unwrap_or_default().trim()
                                } else {
                                    trimmed
                                };
                                json!(number
                                    .parse::<i64>()
                                    .map_err(|_| format!("无效整数 {key}.{name}"))?)
                            }
                            Some("bool") => json!(matches!(
                                text.to_ascii_lowercase().as_str(),
                                "1" | "true" | "yes" | "y"
                            )),
                            _ => json!(text),
                        };
                        parameters.insert(format!("{{{name}}}"), value);
                    }
                    if required.is_some_and(|min| filled < min) {
                        return Err(format!("选项 {key} 填写项不足"));
                    }
                    if let Some(template) = option.get("pipeline_override") {
                        let mut node = template.clone();
                        substitute(&mut node, &parameters);
                        out.push(node);
                    }
                }
                "checkbox" => {
                    let selected = saved.get("caseNames").unwrap_or(default);
                    for case in items(&option["cases"]) {
                        if items(selected).contains(&case["name"]) {
                            out.extend(case.get("pipeline_override").cloned());
                        }
                    }
                }
                "switch" | "select" => {
                    let cases = items(&option["cases"]);
                    let choice = if let Some(on) = saved["value"].as_bool() {
                        Some(if on { "Yes" } else { "No" })
                    } else {
                        saved["caseName"]
                            .as_str()
                            .or_else(|| default.as_str())
                            .or_else(|| cases.first()?.get("name")?.as_str())
                    };
                    let case = cases
                        .iter()
                        .find(|c| c["name"].as_str() == choice)
                        .ok_or_else(|| format!("无效选项 {key}"))?;
                    out.extend(case.get("pipeline_override").cloned());
                    self.collect(&case["option"], values, out, depth + 1)?;
                }
                other => return Err(format!("不支持的选项类型 {other}")),
            }
        }
        Ok(())
    }

    /// Resolve only project-declared tasks. Unknown actions require local attention.
    pub fn compile(&self, instance: &Value, selected: Option<&[String]>) -> Result<Queue, String> {
        let mut segments: Vec<Segment> = Vec::new();
        let mut total = 0usize;
        let background = self.global["FocusLostBehavior"]["caseName"]
            .as_str()
            .or_else(|| self.project.options["FocusLostBehavior"]["default_case"].as_str())
            == Some("Background");
        let mut remaining = selected.map(|ids| {
            ids.iter()
                .map(String::as_str)
                .collect::<std::collections::HashSet<_>>()
        });
        if selected.map(<[String]>::len) != remaining.as_ref().map(|ids| ids.len()) {
            return Err("重复选择任务".into());
        }
        for saved in items(&instance["tasks"]) {
            let raw_name = saved["taskName"].as_str().ok_or("缺少任务名")?;
            let canonical = canonical_task_name(raw_name);
            // A single task or the first task of a manual suffix may be unchecked.
            if let Some(ids) = &mut remaining {
                if !saved["id"].as_str().is_some_and(|id| ids.remove(id)) {
                    continue;
                }
            } else if !self.enabled(saved) {
                continue;
            }
            if background
                && !raw_name.starts_with("__MXU_")
                && !matches!(
                    canonical,
                    "start_game"
                        | "claim_mail"
                        | "claim_events"
                        | "claim_footprints"
                        | "claim_encyclopedia"
                        | "redeem_codes"
                        | "close_game"
                )
            {
                continue;
            }
            let is_start_game = canonical == START_GAME_TASK_NAME;
            let pre_task = if is_start_game {
                None
            } else {
                raw_name.strip_prefix("__MXU_PRETASK__")
            };
            let lookup_name = pre_task.unwrap_or(canonical);
            let definitions = if pre_task.is_some() {
                self.project.pre_tasks
            } else {
                self.project.tasks
            };
            let def = definitions
                .iter()
                .find(|v| v["name"] == lookup_name)
                .or_else(|| {
                    is_start_game
                        .then(|| self.project.pre_tasks.iter().find(|v| v["name"] == lookup_name))
                        .flatten()
                })
                .ok_or_else(|| format!("需要桌面端处理的任务 {raw_name}"))?;
            if pre_task.is_some() {
                return Err(format!("未知预任务 {raw_name}"));
            }
            if !compatible(def, self.controller, self.resource) {
                continue;
            }
            let mut overrides = Vec::new();
            overrides.extend(def.get("pipeline_override").cloned());
            self.collect(self.project.global, self.global, &mut overrides, 0)?;
            for scope in [self.resource, self.controller, def] {
                self.collect(&scope["option"], &saved["optionValues"], &mut overrides, 0)?;
            }
            let mut parameters = HashMap::<String, Value>::new();
            for item in &mut overrides {
                let nodes = item.as_object_mut().ok_or("无效的任务覆盖项")?;
                for (name, node) in nodes {
                    if let Some(params) = node.get_mut("custom_action_param") {
                        let merged = parameters.entry(name.clone()).or_default();
                        merge(merged, params);
                        params.clone_from(merged);
                    }
                }
            }
            let entry = def["entry"].as_str().ok_or("缺少入口")?;
            let selected_task_id = saved["id"].as_str().map(str::to_owned);
            let config = TaskConfig {
                entry: entry.to_owned(),
                task_name: Some(canonical.to_owned()),
                selected_task_id: selected_task_id.clone(),
                pipeline_override: serde_json::to_string(&overrides).map_err(|e| e.to_string())?,
                options: None,
            };
            if is_start_game {
                let seconds = parameters
                    .get(entry)
                    .and_then(|params| params.get("timeout"));
                let timeout = match seconds {
                    None => 900,
                    Some(value) => value
                        .as_u64()
                        .and_then(|n| u16::try_from(n).ok())
                        .filter(|t| (30..=900).contains(t))
                        .ok_or("无效启动等待时间")?,
                };
                let path = saved["optionValues"]["StartGameProgram"]["values"]["path"]
                    .as_str()
                    .unwrap_or_default()
                    .to_owned();
                segments.push(Segment {
                    launch: Some(LaunchSpec {
                        path,
                        timeout,
                        selected_task_id,
                    }),
                    tasks: vec![config],
                });
            } else if let Some(last) = segments.last_mut() {
                last.tasks.push(config);
            } else {
                segments.push(Segment {
                    launch: None,
                    tasks: vec![config],
                });
            }
            total += 1;
        }
        if selected.is_some_and(|ids| ids.len() != total) {
            return Err("所选任务已变化或不兼容".into());
        }
        Ok(Queue { segments })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fishing_limits_allow_either_input_but_require_one() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../..");
        let store = obsyc_config::AppConfigState::open(
            &root,
            &std::env::temp_dir().join("obsyc-empty-fixture"),
        );
        let pi = store.project().unwrap();
        let options = Options {
            project: pi,
            controller: &pi.controllers[0],
            resource: &pi.resources[0],
            global: &Value::Null,
        };
        for prefix in ["CoastalFishing", "InlandLakeFishing"] {
            let key = format!("{prefix}_CustomStopLimits");
            for (count, minutes) in [("7", ""), ("", "9"), ("", ""), ("bad", "1")] {
                let mut nodes = Vec::new();
                let saved = json!({&key:{"values":{"target_catches":count,"max_duration_minutes":minutes}}});
                let result = options.collect(&json!([key]), &saved, &mut nodes, 0);
                if count == "bad" || (count.is_empty() && minutes.is_empty()) {
                    assert!(result.is_err());
                    continue;
                }
                result.unwrap();
                let params = &nodes[0][format!("Obsyc_{prefix}")]["custom_action_param"];
                assert_eq!(
                    params["custom_target_catches"],
                    count.parse::<u64>().unwrap_or(0)
                );
                assert_eq!(
                    params["custom_max_duration_minutes"],
                    minutes.parse::<u64>().unwrap_or(0)
                );
            }
        }
    }

    #[test]
    fn directml_device_merges_with_the_switch_only_while_enabled() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../..");
        let store = obsyc_config::AppConfigState::open(
            &root,
            &std::env::temp_dir().join("obsyc-empty-fixture"),
        );
        let pi = store.project().unwrap();
        let compile = |global: Value| {
            let options = Options {
                project: pi,
                controller: &pi.controllers[0],
                resource: &pi.resources[0],
                global: &global,
            };
            let instance = json!({"tasks":[{"id":"fish","enabled":true,"taskName":"fishing_coastal"}]});
            let queue = options.compile(&instance, None).unwrap();
            let task = queue.all_tasks().next().unwrap();
            let overrides: Vec<Value> = serde_json::from_str(&task.pipeline_override).unwrap();
            overrides.iter().rev().find_map(|node| node.get("Obsyc_DirectMLAcceleration"))
                .unwrap()["custom_action_param"].clone()
        };
        let mut global = json!({"DirectMLAcceleration":{"type":"switch","value":true}});
        assert_eq!(compile(global.clone()), json!({"enabled":true,"device":"auto"}));
        global["DirectMLDevice"] = json!({"type":"input","values":{"device":"gpu-id"}});
        assert_eq!(compile(global.clone()), json!({"enabled":true,"device":"gpu-id"}));
        global["DirectMLAcceleration"]["value"] = json!(false);
        assert_eq!(compile(global), json!({"enabled":false}));
    }

    #[test]
    fn real_project_defaults_compile_with_imported_global_options() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../..");
        let store = obsyc_config::AppConfigState::open(
            &root,
            &std::env::temp_dir().join("obsyc-empty-fixture"),
        );
        let pi = store.project().unwrap();
        assert!(!items(pi.global).is_empty());
        let options = Options {
            project: pi,
            controller: &pi.controllers[0],
            resource: &pi.resources[0],
            global: &Value::Null,
        };
        let instance = json!({"tasks":[
            {"id":"launch", "enabled":true, "taskName":"__MXU_PRETASK__start_game"},
            {"id":"manual", "enabled":false, "taskName":"fishing_coastal"}
        ]});
        let manual = options
            .compile(&instance, Some(&["manual".into()]))
            .unwrap();
        assert_eq!(manual.first_launch(), None);
        assert_eq!(manual.total_tasks(), 1);
        assert!(options.compile(&instance, Some(&["gone".into()])).is_err());
        assert!(options
            .compile(&instance, Some(&["manual".into(), "manual".into()]))
            .is_err());
        assert_eq!(options.compile(&instance, None).unwrap().total_tasks(), 1);
        let tasks = pi
            .tasks
            .iter()
            .map(|def| json!({"taskName":def["name"],"enabled":true}))
            .collect::<Vec<_>>();
        let legacy_pretask = options
            .compile(
                &json!({"tasks":[{"id":"sg0","taskName":"__MXU_PRETASK__start_game","enabled":true,
                "optionValues":{"StartGameTimeout":{"values":{"seconds":""}}}}]}),
                None,
            )
            .unwrap();
        assert_eq!(legacy_pretask.segments.len(), 1);
        assert_eq!(legacy_pretask.segments[0].tasks[0].entry, "Obsyc_StartGame");
        assert_eq!(legacy_pretask.segments[0].tasks[0].task_name.as_deref(), Some("start_game"));
        assert_eq!(legacy_pretask.first_launch().map(|l| l.timeout), Some(900));
        let custom = options
            .compile(
                &json!({"tasks":[{"id":"sg1","taskName":"start_game",
            "enabled":true,"optionValues":{"StartGameTimeout":{"values":{"seconds":"120"}}}}]}),
                None,
            )
            .unwrap();
        assert_eq!(custom.first_launch().map(|l| l.timeout), Some(120));
        let restart_flow = options
            .compile(
                &json!({"tasks":[
                    {"id":"t1","taskName":"claim_mail","enabled":true},
                    {"id":"t2","taskName":"close_game","enabled":true},
                    {"id":"t3","taskName":"start_game","enabled":true,
                     "optionValues":{"StartGameProgram":{"values":{"path":"C:/Launcher/launcher.exe"}},
                                     "StartGameTimeout":{"values":{"seconds":"180"}}}},
                    {"id":"t4","taskName":"fishing_coastal","enabled":true}
                ]}),
                None,
            )
            .unwrap();
        assert_eq!(restart_flow.segments.len(), 2);
        assert_eq!(restart_flow.first_launch(), None);
        assert_eq!(
            restart_flow.segments[0]
                .tasks
                .iter()
                .map(|t| t.task_name.as_deref().unwrap())
                .collect::<Vec<_>>(),
            vec!["claim_mail", "close_game"]
        );
        assert_eq!(
            restart_flow.segments[1].launch,
            Some(LaunchSpec {
                path: "C:/Launcher/launcher.exe".into(),
                timeout: 180,
                selected_task_id: Some("t3".into()),
            })
        );
        assert_eq!(
            restart_flow.segments[1]
                .tasks
                .iter()
                .map(|t| t.task_name.as_deref().unwrap())
                .collect::<Vec<_>>(),
            vec!["start_game", "fishing_coastal"]
        );
        let planned = options.compile(&json!({"tasks":tasks}), None).unwrap();
        assert!(planned
            .all_tasks()
            .any(|t| t.pipeline_override.contains("max_quality")));
    }
}

//! Command parsing, authorization checks and command replies.
//!
//! This module deliberately has no network or channel code: both QQ and WeChat
//! loops call `plan` and execute the returned action.

use std::sync::Arc;

use chrono::{DateTime, Utc};
use obsyc_account::{read_today_fishing_summary, TodayFishingSummary};
use obsyc_config::AppConfigState;
use obsyc_obsyc::{self as obsyc, ObsycState};
use serde_json::{json, Value};

use super::auth::Denial;
use super::i18n::Lang;
use super::note;

#[derive(Clone, Copy)]
pub enum StatsKind {
    Progress,
    Summary,
}

impl StatsKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Progress => "progress",
            Self::Summary => "summary",
        }
    }
}

pub enum CommandAction {
    Reply {
        text: String,
        keyboard: bool,
    },
    Start {
        id: String,
        name: String,
    },
    Stats(StatsKind),
}

/// Only slash-prefixed messages are commands; ordinary chat is ignored.
pub fn is_command_message(content: &str) -> bool {
    let text = content.trim_start();
    text.starts_with('/') || text.starts_with('／')
}

/// Normalize a command message into its command name and argument remainder.
fn split_command(content: &str) -> (String, String) {
    let text = content.trim().trim_start_matches(['/', '／']);
    let mut parts = text.splitn(2, char::is_whitespace);
    let name = parts.next().unwrap_or("").to_lowercase();
    let arg = parts.next().unwrap_or("").trim().to_string();
    (name, arg)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Command {
    Menu,
    Start,
    Stop,
    Status,
    StatsProgress,
    StatsSummary,
    Unknown,
}

fn parse_name(name: &str) -> Command {
    match name {
        "菜单" | "自动流菜单" | "menu" | "帮助" | "help" | "?" | "選單" | "メニュー" | "메뉴" => {
            Command::Menu
        }
        "开始" | "开始自动流" | "启动" | "start" | "sart" | "開始" | "開始自動流" | "시작" => {
            Command::Start
        }
        "停止" | "停止自动流" | "结束" | "stop" | "終了" | "停止自動流" | "중지" => Command::Stop,
        "状态" | "status" | "狀態" | "ステータス" | "상태" => Command::Status,
        "钓鱼进度" | "进度" | "钓鱼" | "fish" | "fishing" | "釣魚進度" | "釣り進捗" | "낚시"
        | "진행" => Command::StatsProgress,
        "钓鱼小结" | "小结" | "今日小结" | "当天小结" | "钓鱼统计" | "summary" | "釣魚小結"
        | "釣り小結" | "요약" => Command::StatsSummary,
        _ => Command::Unknown,
    }
}

/// Command category for logs; never includes the original message or arguments.
pub fn command_kind(content: &str) -> &'static str {
    let (name, _) = split_command(content);
    match parse_name(&name) {
        Command::Menu => "menu",
        Command::Start => "start",
        Command::Stop => "stop",
        Command::Status => "status",
        Command::StatsProgress => "stats-progress",
        Command::StatsSummary => "stats-summary",
        Command::Unknown => "unknown",
    }
}

pub fn instances(config: &AppConfigState) -> Vec<(String, String)> {
    let snapshot = config.snapshot();
    let mut result = Vec::new();
    if let Some(list) = snapshot.value["instances"].as_array() {
        for item in list {
            let id = item["id"].as_str().unwrap_or_default().to_string();
            let name = item["name"].as_str().unwrap_or(&id).to_string();
            if !id.is_empty() {
                result.push((id, name));
            }
        }
    }
    result
}

pub(crate) fn is_running(obsyc_state: &ObsycState, id: &str) -> bool {
    obsyc::get_instance_state(obsyc_state, id).is_ok_and(|state| state.is_running)
}

fn running_label(obsyc_state: &ObsycState, id: &str, lang: Lang) -> &'static str {
    if is_running(obsyc_state, id) {
        lang.running()
    } else {
        lang.idle()
    }
}

/// Parse a 1-based instance index; non-numeric values return None.
fn resolve_instance_index(arg: &str, len: usize, lang: Lang) -> Option<Result<usize, String>> {
    let index = arg.parse::<usize>().ok()?;
    if index == 0 {
        return Some(Err(lang.index_from_one(len)));
    }
    if index > len {
        return Some(Err(lang.index_out_of_range(arg, len)));
    }
    Some(Ok(index - 1))
}

fn pick_instance(config: &AppConfigState, arg: &str, lang: Lang) -> Result<(String, String), String> {
    let list = instances(config);
    if list.is_empty() {
        return Err(lang.no_instances().to_string());
    }
    if !arg.is_empty() {
        if let Some(result) = resolve_instance_index(arg, list.len(), lang) {
            return result.map(|index| list[index].clone());
        }
        let mut matches = list.into_iter().filter(|(id, name)| id == arg || name == arg);
        let found = matches.next().ok_or_else(|| lang.instance_not_found(arg))?;
        if matches.next().is_some() {
            return Err(lang.instance_ambiguous().into());
        }
        return Ok(found);
    }
    let snapshot = config.snapshot();
    if let Some(active) = snapshot.value["lastActiveInstanceId"].as_str() {
        if let Some(found) = list.iter().find(|(id, _)| id == active) {
            return Ok(found.clone());
        }
    }
    Ok(list[0].clone())
}

fn button(lang: Lang, label: &str, data: &str) -> Value {
    json!({
        "id": format!("{}-{}", label.chars().map(|c| c as u32).sum::<u32>(), data.len()),
        "render_data": {"label": label, "visited_label": label, "style": 1},
        "action": {
            "type": 2,
            "permission": {"type": 2},
            "data": data,
            "enter": true,
            "reply": false,
            "unsupport_tips": lang.upgrade_qq_tips(),
        }
    })
}

pub fn keyboard(config: &AppConfigState) -> Value {
    let lang = Lang::from_config(config);
    let allow_control = super::channel::control_enabled(config);
    let list = instances(config);
    let mut rows = Vec::new();
    let count = list.len().min(6);
    if allow_control && count > 0 {
        let start_buttons: Vec<_> = (0..count)
            .map(|index| {
                button(
                    lang,
                    &lang.button_start(index + 1),
                    &format!("/开始自动流 {}", index + 1),
                )
            })
            .collect();
        for chunk in start_buttons.chunks(3) {
            rows.push(json!({"buttons": chunk}));
        }
        let stop_buttons: Vec<_> = (0..count)
            .map(|index| {
                button(
                    lang,
                    &lang.button_stop_index(index + 1),
                    &format!("/停止自动流 {}", index + 1),
                )
            })
            .collect();
        for chunk in stop_buttons.chunks(3) {
            rows.push(json!({"buttons": chunk}));
        }
        // QQ keyboards allow at most 5 rows; pack query + stats on one row when 4..=6 flows use 4 control rows.
        if count > 3 {
            rows.push(json!({"buttons": [
                button(lang, lang.button_status(), "/状态"),
                button(lang, lang.button_menu(), "/菜单"),
                button(lang, lang.button_progress(), "/钓鱼进度"),
                button(lang, lang.button_summary(), "/钓鱼小结"),
            ]}));
            return Value::Array(rows);
        }
    }
    rows.push(json!({"buttons": [
        button(lang, lang.button_status(), "/状态"),
        button(lang, lang.button_menu(), "/菜单"),
    ]}));
    rows.push(json!({"buttons": [
        button(lang, lang.button_progress(), "/钓鱼进度"),
        button(lang, lang.button_summary(), "/钓鱼小结"),
    ]}));
    Value::Array(rows)
}

fn menu_text(config: &AppConfigState, obsyc_state: &ObsycState, lang: Lang) -> String {
    let allow_control = super::channel::control_enabled(config);
    let mut lines = vec![
        lang.menu_header().to_string(),
        format!("{} — {}", lang.cmd_menu(), lang.desc_menu()),
        format!("{} — {}", lang.cmd_status(), lang.desc_status()),
    ];
    if allow_control {
        lines.push(format!("{} — {}", lang.cmd_start_example(), lang.desc_start()));
        lines.push(format!("{} — {}", lang.cmd_stop(), lang.desc_stop()));
    }
    lines.push(format!("{} — {}", lang.cmd_progress(), lang.desc_progress()));
    lines.push(format!("{} — {}", lang.cmd_summary(), lang.desc_summary()));
    if !allow_control {
        lines.push(lang.menu_control_disabled_note().to_string());
    }
    lines.push("".into());
    lines.push(lang.flows_header().to_string());
    for (index, (id, name)) in instances(config).iter().enumerate() {
        lines.push(format!(
            "{}. {} — {}",
            index + 1,
            name,
            running_label(obsyc_state, id, lang)
        ));
    }
    lines.join("\n")
}

fn current_game_day(config: &AppConfigState, now: DateTime<Utc>) -> String {
    let snapshot = config.snapshot();
    obsyc_game_time::game_day(now, Some(obsyc_config::game_server(&snapshot.value)))
}

fn format_today_fishing_line(summary: TodayFishingSummary, lang: Lang) -> String {
    match summary {
        TodayFishingSummary::Count(count) => lang.status_today_fishing_count(count),
        TodayFishingSummary::NoRecords | TodayFishingSummary::NoAccount => {
            lang.status_today_fishing_none().to_string()
        }
        TodayFishingSummary::MultipleAccounts => lang.status_today_fishing_multiple().to_string(),
        TodayFishingSummary::Unavailable => lang.status_today_fishing_unavailable().to_string(),
    }
}

fn status_text_at(
    config: &AppConfigState,
    obsyc_state: &ObsycState,
    lang: Lang,
    now: DateTime<Utc>,
) -> String {
    let mut lines = vec![lang.status_header().to_string()];
    for (index, (id, name)) in instances(config).iter().enumerate() {
        lines.push(format!(
            "{}. {} — {}",
            index + 1,
            name,
            running_label(obsyc_state, id, lang)
        ));
    }
    let today = current_game_day(config, now);
    let summary = read_today_fishing_summary(config.data(), None, &today);
    lines.push(String::new());
    lines.push(format_today_fishing_line(summary, lang));
    lines.join("\n")
}

fn status_text(config: &AppConfigState, obsyc_state: &ObsycState, lang: Lang) -> String {
    status_text_at(config, obsyc_state, lang, Utc::now())
}

/// Be conservative when the controller or project is missing: a permission
/// check failure must never silently downgrade to "no administrator needed".
fn needs_admin(config: &AppConfigState, instance_id: &str) -> bool {
    let snapshot = config.snapshot();
    let Some(instance) = snapshot.value["instances"]
        .as_array()
        .and_then(|list| list.iter().find(|item| item["id"] == instance_id))
    else {
        return true;
    };
    let Some(controller_name) = instance["controllerName"].as_str() else {
        return true;
    };
    let Some(project) = config.project() else {
        return true;
    };
    let Some(controller) = project
        .controllers
        .iter()
        .find(|controller| controller["name"] == controller_name)
    else {
        return true;
    };
    controller["permission_required"] == true
}

fn denial_text(denial: Denial, lang: Lang) -> String {
    match denial {
        Denial::ControlDisabled => lang.control_disabled(),
        _ => lang.authorization_changed(),
    }
    .into()
}

enum ActiveRunLookup {
    ReadFailed,
    Uninitialized,
    Idle,
    Running(String),
}

fn lookup_active_run(obsyc_state: &ObsycState, id: &str) -> ActiveRunLookup {
    let Ok(states) = obsyc::get_all_states(obsyc_state) else {
        return ActiveRunLookup::ReadFailed;
    };
    let Some(state) = states.instances.get(id) else {
        return ActiveRunLookup::Uninitialized;
    };
    match &state.active_run {
        Some(active) => ActiveRunLookup::Running(active.id.clone()),
        None => ActiveRunLookup::Idle,
    }
}

fn stop_instance(
    arg: &str,
    config: &AppConfigState,
    obsyc_state: &ObsycState,
    lang: Lang,
    authorize_control: &impl Fn() -> Result<(), Denial>,
) -> String {
    stop_instance_with(
        arg,
        config,
        lang,
        authorize_control,
        |id| lookup_active_run(obsyc_state, id),
        |id, run_id| obsyc::stop_task(obsyc_state, id, run_id).map(|_| ()),
    )
}

fn stop_instance_with(
    arg: &str,
    config: &AppConfigState,
    lang: Lang,
    authorize_control: &impl Fn() -> Result<(), Denial>,
    lookup_active: impl FnOnce(&str) -> ActiveRunLookup,
    stop_fn: impl FnOnce(&str, &str) -> Result<(), String>,
) -> String {
    let revision = config.snapshot().revision;
    let (id, name) = match pick_instance(config, arg, lang) {
        Ok(found) => found,
        Err(error) => return format!("❌ {error}"),
    };
    let run_id = match lookup_active(&id) {
        ActiveRunLookup::ReadFailed => return lang.read_state_failed().to_string(),
        ActiveRunLookup::Uninitialized => return lang.instance_not_initialized(&name),
        ActiveRunLookup::Idle => return lang.not_running(&name),
        ActiveRunLookup::Running(run_id) => run_id,
    };
    // Recheck authorization and instance existence right before issuing stop,
    // mirroring the start path's revalidation window.
    if let Err(denial) = authorize_control() {
        return denial_text(denial, lang);
    }
    if config.snapshot().revision != revision
        && !instances(config).iter().any(|(cur_id, _)| cur_id == &id)
    {
        return format!("❌ {}", lang.instance_not_found(&name));
    }
    match stop_fn(&id, &run_id) {
        Ok(()) => lang.stop_sent(&name),
        Err(error) => {
            note(&format!("stop command failed: {error}"));
            lang.stop_failed(&name)
        }
    }
}

/// Parse and plan a command. Start commands return a `Start` action only after
/// the host-side checks pass; the channel layer then queues the actual request.
pub(super) fn plan(
    content: &str,
    config: &Arc<AppConfigState>,
    obsyc_state: &Arc<ObsycState>,
    authorize_control: impl Fn() -> Result<(), Denial>,
) -> CommandAction {
    let lang = Lang::from_config(config);
    let (name, arg) = split_command(content);
    let command = parse_name(&name);
    if matches!(command, Command::Start | Command::Stop) {
        if let Err(denial) = authorize_control() {
            return CommandAction::Reply {
                text: denial_text(denial, lang),
                keyboard: false,
            };
        }
    }
    match command {
        Command::Menu => CommandAction::Reply {
            text: menu_text(config, obsyc_state, lang),
            keyboard: true,
        },
        Command::Status => CommandAction::Reply {
            text: status_text(config, obsyc_state, lang),
            keyboard: true,
        },
        Command::Start => match pick_instance(config, &arg, lang) {
            Err(error) => CommandAction::Reply {
                text: format!("❌ {error}"),
                keyboard: false,
            },
            Ok((id, name)) => {
                if is_running(obsyc_state, &id) {
                    CommandAction::Reply {
                        text: lang.already_running(&name),
                        keyboard: false,
                    }
                } else if needs_admin(config, &id) && !obsyc_core::is_elevated() {
                    CommandAction::Reply {
                        text: lang.start_permission(&name),
                        keyboard: false,
                    }
                } else {
                    CommandAction::Start { id, name }
                }
            }
        },
        Command::Stop => CommandAction::Reply {
            text: stop_instance(&arg, config, obsyc_state, lang, &authorize_control),
            keyboard: false,
        },
        Command::StatsProgress => CommandAction::Stats(StatsKind::Progress),
        Command::StatsSummary => CommandAction::Stats(StatsKind::Summary),
        Command::Unknown => CommandAction::Reply {
            text: lang.unknown_command().into(),
            keyboard: false,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn command_messages_require_slash_prefix() {
        for text in ["/菜单", "／菜单", "  /start", "／钓鱼小结"] {
            assert!(is_command_message(text), "{text}");
        }
        for text in ["菜单", "开始", "停止", "start", "stop", "", "   ", "你好/菜单"] {
            assert!(!is_command_message(text), "{text}");
        }
    }

    #[test]
    fn command_kind_does_not_need_arguments() {
        assert_eq!(command_kind("/菜单"), "menu");
        assert_eq!(command_kind("／开始自动流 2"), "start");
        assert_eq!(command_kind("/sart"), "start");
        assert_eq!(command_kind("/stop"), "stop");
        assert_eq!(command_kind("/状态"), "status");
        assert_eq!(command_kind("/钓鱼进度"), "stats-progress");
        assert_eq!(command_kind("/낚시"), "stats-progress");
        assert_eq!(command_kind("/钓鱼统计"), "stats-summary");
        assert_eq!(command_kind("/unknown-argument-secret"), "unknown");
    }

    #[test]
    fn localized_hint_commands_are_recognized() {
        for text in [
            "/選單", "/開始自動流", "/釣魚小結", "/メニュー", "/메뉴", "/menu",
        ] {
            assert_ne!(command_kind(text), "unknown", "{text}");
        }
    }

    #[test]
    fn split_command_keeps_spaces_in_instance_names() {
        assert_eq!(split_command("/开始自动流 钓鱼 一号"), ("开始自动流".into(), "钓鱼 一号".into()));
        assert_eq!(split_command("／start   2"), ("start".into(), "2".into()));
    }

    #[test]
    fn fullwidth_slashes_in_flow_names_are_literal() {
        assert_eq!(
            split_command("／start 日常／一"),
            ("start".into(), "日常／一".into())
        );
    }

    #[test]
    fn control_commands_require_an_unambiguous_target() {
        let dir = tempfile::tempdir().unwrap();
        let config = Arc::new(AppConfigState::open(dir.path(), dir.path()));
        config
            .save_config(
                0,
                json!({
                    "version": "1.0",
                    "instances": [
                        {"id": "a", "name": "Daily copy"},
                        {"id": "b", "name": "Daily copy"},
                        {"id": "c", "name": "a"},
                        {"id": "d", "name": "Night shift"},
                        {"id": "solo", "name": "solo"},
                        {"id": "numeric", "name": "1"}
                    ],
                    "lastActiveInstanceId": "b",
                    "settings": {
                        "language": "en-US",
                        "externalNotification": {
                            "delivery": {"botCommands": true, "botControl": true}
                        }
                    }
                }),
            )
            .unwrap();
        let state = Arc::new(ObsycState::default());
        for command in ["/start", "/stop"] {
            for arg in ["Daily copy", "a"] {
                let input = format!("{command} {arg}");
                let CommandAction::Reply { text, keyboard } = plan(&input, &config, &state, || Ok(())) else {
                    panic!("expected a disambiguation reply for {input}");
                };
                assert_eq!(text, format!("❌ {}", Lang::En.instance_ambiguous()));
                assert!(!keyboard);
            }
        }
        for (arg, id) in [
            ("1", "a"),
            ("2", "b"),
            ("b", "b"),
            ("Night shift", "d"),
            ("solo", "solo"),
            ("", "b"),
        ] {
            assert_eq!(pick_instance(&config, arg, Lang::En).unwrap().0, id);
        }
        assert_eq!(
            pick_instance(&config, "missing", Lang::En).unwrap_err(),
            Lang::En.instance_not_found("missing")
        );
    }

    #[test]
    fn instance_index_is_one_based() {
        assert_eq!(resolve_instance_index("1", 3, Lang::ZhCn), Some(Ok(0)));
        assert_eq!(resolve_instance_index("3", 3, Lang::ZhCn), Some(Ok(2)));
        assert!(resolve_instance_index("0", 3, Lang::ZhCn).unwrap().is_err());
        assert!(resolve_instance_index("4", 3, Lang::ZhCn).unwrap().is_err());
        assert!(resolve_instance_index("name", 3, Lang::ZhCn).is_none());
        assert!(resolve_instance_index("", 3, Lang::ZhCn).is_none());
        assert!(resolve_instance_index("0", 3, Lang::En)
            .unwrap()
            .unwrap_err()
            .contains("start at 1"));
    }

    #[test]
    fn old_and_new_command_switch_agree() {
        // Missing switch defaults to disabled (opt-in).
        assert!(!crate::bot::channel::commands_enabled_value(&json!({})));
        assert!(crate::bot::channel::commands_enabled_value(&json!({"qqCommands": true})));
        assert!(!crate::bot::channel::commands_enabled_value(&json!({"qqCommands": false})));
        assert!(crate::bot::channel::commands_enabled_value(
            &json!({"botCommands": true, "qqCommands": false})
        ));
        assert!(!crate::bot::channel::commands_enabled_value(
            &json!({"botCommands": false, "qqCommands": true})
        ));
        // Separate remote start/stop switch defaults off and requires query switch too.
        assert!(!crate::bot::channel::control_enabled_value(&json!({})));
        assert!(!crate::bot::channel::control_enabled_value(&json!({"botCommands": true})));
        assert!(!crate::bot::channel::control_enabled_value(&json!({"botControl": true})));
        assert!(!crate::bot::channel::control_enabled_value(
            &json!({"botCommands": false, "botControl": true})
        ));
        assert!(crate::bot::channel::control_enabled_value(
            &json!({"botCommands": true, "botControl": true})
        ));
    }

    #[test]
    fn query_only_mode_blocks_start_and_stop_and_hides_control_buttons() {
        let dir = std::env::temp_dir().join(format!("obsyc-bot-query-only-{}", uuid::Uuid::new_v4()));
        let store = Arc::new(AppConfigState::open(&dir, &dir));
        store
            .save_config(
                0,
                json!({
                    "version": "1.0",
                    "instances": [{"id": "inst-1", "name": "Flow 1"}],
                    "settings": {
                        "language": "zh-CN",
                        "externalNotification": {
                            "delivery": {"enable": true, "botCommands": true, "botControl": false},
                            "configs": []
                        }
                    }
                }),
            )
            .unwrap();
        let obsyc_state = Arc::new(ObsycState::default());
        let requester = crate::bot::channel::ReplyTarget::Weixin {
            binding_id: "test".into(),
            context_token: "context".into(),
            grant: crate::bot::auth::Grant::weixin(&store.snapshot()),
        };
        let authorize = || crate::bot::channel::control_permission(&store, &requester);
        match plan("/start 1", &store, &obsyc_state, authorize) {
            CommandAction::Reply { text, keyboard } => {
                assert!(text.contains("远程启停控制未开启"), "{text}");
                assert!(!keyboard);
            }
            _ => panic!("expected start to be blocked when botControl is false"),
        }
        match plan("/stop", &store, &obsyc_state, authorize) {
            CommandAction::Reply { text, keyboard } => {
                assert!(text.contains("远程启停控制未开启"), "{text}");
                assert!(!keyboard);
            }
            _ => panic!("expected stop to be blocked when botControl is false"),
        }
        assert!(matches!(plan("/钓鱼小结", &store, &obsyc_state, authorize), CommandAction::Stats(StatsKind::Summary)));
        let kb = keyboard(&store).to_string();
        assert!(!kb.contains("/开始自动流"), "{kb}");
        assert!(!kb.contains("/停止自动流"), "{kb}");
        assert!(kb.contains("/钓鱼小结"), "{kb}");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn status_text_includes_today_fishing_count_empty_and_error_states() {
        use chrono::TimeZone;

        let dir = tempfile::tempdir().unwrap();
        let store = Arc::new(AppConfigState::open(dir.path(), dir.path()));
        store
            .save_config(
                0,
                json!({
                    "version": "1.0",
                    "instances": [{"id": "inst-1", "name": "日常钓鱼"}],
                    "settings": {
                        "language": "zh-CN",
                        "gameServer": "cn",
                        "externalNotification": {
                            "delivery": {"enable": true, "botCommands": true},
                            "configs": []
                        }
                    }
                }),
            )
            .unwrap();
        let obsyc_state = Arc::new(ObsycState::default());
        // 2026-12-16 04:00 UTC == 2026-12-16 12:00 UTC+8 -> game day 2026-12-16
        let now = Utc.with_ymd_and_hms(2026, 12, 16, 4, 0, 0).unwrap();

        // 1. No account / no records yet
        let empty_zh = status_text_at(&store, &obsyc_state, Lang::ZhCn, now);
        assert!(empty_zh.contains("今日钓鱼：暂无记录"), "{empty_zh}");
        let empty_en = status_text_at(&store, &obsyc_state, Lang::En, now);
        assert!(empty_en.contains("Today's fishing: no records yet"), "{empty_en}");

        // 2. Single account with today's catches across two sessions (and yesterday ignored)
        let uid = "100000001";
        let ledger_path = dir.path().join("config/fishing_stats/CN").join(format!("{uid}.json"));
        std::fs::create_dir_all(ledger_path.parent().unwrap()).unwrap();
        std::fs::write(
            &ledger_path,
            json!({
                "schema_version": 1,
                "scope": "fishing_stats",
                "account_key": format!("CN:{uid}"),
                "days": {
                    "2026-12-15": {"sessions": [{"catches": 99}]},
                    "2026-12-16": {"sessions": [{"catches": 12}, {"catches": 7}]}
                }
            })
            .to_string(),
        )
        .unwrap();
        let with_count = status_text_at(&store, &obsyc_state, Lang::ZhCn, now);
        assert!(with_count.contains("今日钓鱼：19 条"), "{with_count}");
        let with_count_ja = status_text_at(&store, &obsyc_state, Lang::Ja, now);
        assert!(with_count_ja.contains("本日の釣果：19 匹"), "{with_count_ja}");

        // 3. Before 06:00 server time (2026-12-15 21:00 UTC == 2026-12-16 05:00 UTC+8 -> game day 2026-12-15)
        let before_reset = Utc.with_ymd_and_hms(2026, 12, 15, 21, 0, 0).unwrap();
        let prev_day = status_text_at(&store, &obsyc_state, Lang::ZhCn, before_reset);
        assert!(prev_day.contains("今日钓鱼：99 条"), "{prev_day}");

        // 4. Corrupt ledger -> read failure wording (distinct from no records)
        std::fs::write(&ledger_path, "{broken-json").unwrap();
        let failed = status_text_at(&store, &obsyc_state, Lang::ZhCn, now);
        assert!(failed.contains("今日钓鱼：读取失败"), "{failed}");

        // 5. Multiple accounts without active selection -> multiple accounts hint
        std::fs::write(
            &ledger_path,
            json!({"schema_version": 1, "account_key": format!("CN:{uid}"), "days": {}}).to_string(),
        )
        .unwrap();
        let uid2 = "100000002";
        std::fs::write(
            dir.path().join("config/fishing_stats/CN").join(format!("{uid2}.json")),
            json!({"schema_version": 1, "account_key": format!("CN:{uid2}"), "days": {}}).to_string(),
        )
        .unwrap();
        let multi = status_text_at(&store, &obsyc_state, Lang::ZhCn, now);
        assert!(multi.contains("存在多个账号"), "{multi}");
    }

    #[test]
    fn keyboard_numbers_stop_buttons_per_instance_within_five_rows() {
        for count in [1usize, 2, 6] {
            let dir = tempfile::tempdir().unwrap();
            let store = AppConfigState::open(dir.path(), dir.path());
            let instances: Vec<_> = (1..=count)
                .map(|idx| json!({"id": format!("inst-{idx}"), "name": format!("Flow {idx}")}))
                .collect();
            store
                .save_config(
                    0,
                    json!({
                        "version": "1.0",
                        "instances": instances,
                        "settings": {
                            "language": "zh-CN",
                            "externalNotification": {
                                "delivery": {"botCommands": true, "botControl": true},
                                "configs": []
                            }
                        }
                    }),
                )
                .unwrap();
            let kb = keyboard(&store);
            let rows = kb.as_array().unwrap();
            assert!(rows.len() <= 5, "count={count} rows={}", rows.len());
            let buttons: Vec<_> = rows
                .iter()
                .flat_map(|row| row["buttons"].as_array().unwrap().iter())
                .collect();
            for idx in 1..=count {
                let start_cmd = format!("/开始自动流 {idx}");
                let stop_cmd = format!("/停止自动流 {idx}");
                assert!(
                    buttons.iter().any(|b| b["action"]["data"] == start_cmd),
                    "missing {start_cmd}"
                );
                assert!(
                    buttons.iter().any(|b| b["action"]["data"] == stop_cmd),
                    "missing {stop_cmd}"
                );
            }
            // No unnumbered bare stop button that could stop an unintended flow.
            assert!(
                !buttons.iter().any(|b| b["action"]["data"] == "/停止自动流"),
                "unexpected unnumbered stop button"
            );
        }
    }

    #[test]
    fn stop_rechecks_control_authorization_before_calling_stop_task() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        let dir = tempfile::tempdir().unwrap();
        let store = Arc::new(AppConfigState::open(dir.path(), dir.path()));
        store
            .save_config(
                0,
                json!({
                    "version": "1.0",
                    "instances": [
                        {"id": "inst-1", "name": "Flow 1"},
                        {"id": "inst-2", "name": "Flow 2"}
                    ],
                    "settings": {
                        "language": "en-US",
                        "externalNotification": {
                            "delivery": {"botCommands": true, "botControl": true},
                            "configs": []
                        }
                    }
                }),
            )
            .unwrap();

        // Simulate revocation happening between initial plan check and stop execution.
        let calls = AtomicUsize::new(0);
        let stopped = AtomicBool::new(false);
        let auth = || {
            if calls.fetch_add(1, Ordering::SeqCst) == 0 {
                Ok(())
            } else {
                Err(Denial::ControlDisabled)
            }
        };
        // First call succeeds (plan entry check), second call fails (pre-stop recheck).
        assert!(auth().is_ok());
        let reply = stop_instance_with(
            "2",
            &store,
            Lang::En,
            &auth,
            |id| {
                assert_eq!(id, "inst-2");
                ActiveRunLookup::Running("run-42".into())
            },
            |_, _| {
                stopped.store(true, Ordering::SeqCst);
                Ok(())
            },
        );
        assert!(!stopped.load(Ordering::SeqCst), "revoked stop must not run");
        assert_eq!(reply, Lang::En.control_disabled());

        // When still authorized, numbered stop targets the exact requested instance.
        let mut stopped_target = None;
        let ok_auth = || Ok(());
        let reply = stop_instance_with(
            "2",
            &store,
            Lang::En,
            &ok_auth,
            |_| ActiveRunLookup::Running("run-42".into()),
            |id, run| {
                stopped_target = Some((id.to_owned(), run.to_owned()));
                Ok(())
            },
        );
        assert_eq!(
            stopped_target,
            Some(("inst-2".to_owned(), "run-42".to_owned()))
        );
        assert_eq!(reply, Lang::En.stop_sent("Flow 2"));
    }
}

//! Channel bindings, validation and reply delivery shared by Bot commands.

use obsyc_config::{AppConfigState, Snapshot};
use obsyc_notification::qq_command_api::{self, QqSendFailure};
use obsyc_notification::NotificationConfig;
use obsyc_notification::{next_qq_msg_seq, qq_bot_markdown_chunks, qq_bot_text_chunks};
use serde_json::Value;

use super::auth::{Denial, Grant, Purpose};
use super::note;

#[derive(Clone, PartialEq, Eq)]
pub struct Target {
    id: String,
    grant: Grant,
    pub app_id: String,
    pub app_secret: String,
    pub openid: String,
    pub markdown: bool,
}

/// Where an asynchronous result (stats, start result or timeout) must go.
#[derive(Clone)]
pub enum ReplyTarget {
    Qq {
        target: Target,
        msg_id: String,
    },
    Weixin {
        binding_id: String,
        context_token: String,
        grant: Grant,
    },
}

impl ReplyTarget {
    pub fn from_qq(target: &Target, msg_id: &str) -> Self {
        Self::Qq {
            target: target.clone(),
            msg_id: msg_id.to_string(),
        }
    }
}

fn resolve_qq(snapshot: &Snapshot, project: &str) -> Result<Target, &'static str> {
    const INCOMPLETE: &str = "首个启用的 QQ 机器人配置不完整，请检查应用凭据和私聊收件人";
    let raw = snapshot
        .notification_channels()
        .qq_command()
        .ok_or("未找到具有唯一渠道 ID 的首选 QQ 机器人，请检查是否启用、ID 是否缺失或重复")?;
    let opened = obsyc_config::notification(project, raw)
        .map_err(|_| "无法读取首个启用的 QQ 机器人凭据，请检查凭据库")?;
    let channel: NotificationConfig = serde_json::from_value(opened).map_err(|_| INCOMPLETE)?;
    if !channel.has_qq_credentials() {
        return Err(INCOMPLETE);
    }
    Ok(Target {
        id: channel.id,
        app_id: channel.app_id.ok_or(INCOMPLETE)?,
        app_secret: channel.app_secret.ok_or(INCOMPLETE)?,
        openid: channel.user_openid.ok_or(INCOMPLETE)?,
        markdown: channel.format.as_deref() == Some("markdown"),
        grant: Grant::qq(snapshot),
    })
}

/// Which query switch value wins when both the new and legacy keys exist.
/// Missing values default to disabled (explicit opt-in).
pub fn commands_enabled_value(delivery: &Value) -> bool {
    obsyc_config::bot_commands_enabled(delivery)
}

/// Whether remote start/stop control is explicitly enabled.
/// Requires the Bot command gateway switch (`botCommands`) to be enabled too.
pub fn control_enabled_value(delivery: &Value) -> bool {
    commands_enabled_value(delivery) && delivery["botControl"].as_bool().unwrap_or(false)
}

/// The shared Bot query switch (QQ and WeChat).
pub fn commands_enabled(config: &AppConfigState) -> bool {
    let snapshot = config.snapshot();
    commands_enabled_value(&snapshot.value["settings"]["externalNotification"]["delivery"])
}

/// Whether remote start/stop commands are allowed (requires both switches on).
pub fn control_enabled(config: &AppConfigState) -> bool {
    let snapshot = config.snapshot();
    control_enabled_value(&snapshot.value["settings"]["externalNotification"]["delivery"])
}

/// Select the owner before opening its credentials. Check again after an OS
/// store lookup, which may have blocked while another configuration was saved.
pub(super) fn first_qq_target(config: &AppConfigState) -> Result<Target, &'static str> {
    let snapshot = config.snapshot();
    if !commands_enabled_value(&snapshot.value["settings"]["externalNotification"]["delivery"]) {
        return Err(Denial::QueryDisabled.reason());
    }
    let target = resolve_qq(&snapshot, config.loaded_project_name().unwrap_or_default())?;
    if !target.grant.retained(Grant::qq(&config.snapshot()), Purpose::Query) {
        return Err(Denial::GrantChanged.reason());
    }
    Ok(target)
}

impl Target {
    fn matches(&self, now: &Self, purpose: Purpose) -> bool {
        self.grant.retained(now.grant, purpose)
            && self.id == now.id
            && self.app_id == now.app_id
            && self.app_secret == now.app_secret
            && self.openid == now.openid
    }
}

/// Reuse the connection only for its owner. Capture the control grant anew for
/// each incoming message so a later opt-in cannot authorize an older command.
/// A disabled query switch is a clean pause, including during a keychain read.
pub(super) fn current_qq(
    config: &AppConfigState,
    target: &Target,
) -> Result<Option<Target>, &'static str> {
    match first_qq_target(config) {
        Ok(current) if target.matches(&current, Purpose::Query) => Ok(Some(current)),
        _ if !commands_enabled(config) => Ok(None),
        _ => Err("QQ 机器人配置或绑定已变更，重连"),
    }
}

pub fn target_valid(config: &AppConfigState, target: &ReplyTarget) -> Result<(), String> {
    validate(config, target, Purpose::Query)
}

pub fn target_valid_for_control(
    config: &AppConfigState,
    target: &ReplyTarget,
) -> Result<(), String> {
    control_permission(config, target).map_err(|denial| denial.reason().into())
}

pub(super) fn control_permission(config: &AppConfigState, target: &ReplyTarget) -> Result<(), Denial> {
    authorize(config, target, Purpose::Control, obsyc_notification::weixin::binding_valid)
}

fn validate(config: &AppConfigState, target: &ReplyTarget, purpose: Purpose) -> Result<(), String> {
    authorize(config, target, purpose, obsyc_notification::weixin::binding_valid)
        .map_err(|denial| denial.reason().into())
}

pub(super) fn authorize(
    config: &AppConfigState,
    target: &ReplyTarget,
    purpose: Purpose,
    binding_valid: impl FnOnce(&str) -> bool,
) -> Result<(), Denial> {
    let snapshot = config.snapshot();
    let retained = |current: &Snapshot| match target {
        ReplyTarget::Qq { target, .. } => target.grant.retained(Grant::qq(current), purpose),
        ReplyTarget::Weixin { grant, .. } => grant.retained(Grant::weixin(current), purpose),
    };
    if !retained(&snapshot) {
        return Err(Denial::GrantChanged);
    }
    let delivery = &snapshot.value["settings"]["externalNotification"]["delivery"];
    if purpose != Purpose::ClaimedReceipt && !commands_enabled_value(delivery) {
        return Err(Denial::QueryDisabled);
    }
    if purpose == Purpose::Control && !control_enabled_value(delivery) {
        return Err(Denial::ControlDisabled);
    }
    match target {
        ReplyTarget::Qq { target, .. } => {
            let current = resolve_qq(&snapshot, config.loaded_project_name().unwrap_or_default());
            if !current.is_ok_and(|now| target.matches(&now, purpose)) {
                return Err(Denial::QqChanged);
            }
        }
        ReplyTarget::Weixin { binding_id, .. } => {
            if !binding_valid(binding_id) {
                return Err(Denial::WeixinChanged);
            }
        }
    }
    retained(&config.snapshot()).then_some(()).ok_or(Denial::GrantChanged)
}

struct SegmentError {
    failure: QqSendFailure,
    accepted: usize,
}

fn escape_qq_line(value: &str) -> String {
    let mut escaped = String::with_capacity(value.len());
    for c in value.chars() {
        // QQ renders escaped parentheses as inline LaTeX. Keep them literal;
        // others remain escaped for QQ Markdown.
        if c.is_ascii_punctuation() && c != '(' && c != ')' {
            escaped.push('\\');
        }
        escaped.push(c);
    }
    escaped
}

/// Retry one authentication failure with a fresh token; never loop forever.
fn should_refresh(failure: &QqSendFailure, refreshed: bool) -> bool {
    failure.is_auth() && !refreshed
}

struct QqChunkRequest<'a> {
    token: &'a mut std::sync::Arc<str>,
    target: &'a Target,
    msg_id: Option<&'a str>,
    chunks: &'a [String],
    markdown: bool,
    keyboard: Option<Value>,
    check: &'a (dyn Fn() -> bool + Send + Sync),
}

async fn send_qq_segments(request: QqChunkRequest<'_>) -> Result<(), SegmentError> {
    let QqChunkRequest {
        token,
        target,
        msg_id,
        chunks,
        markdown,
        keyboard,
        check,
    } = request;
    for (index, chunk) in chunks.iter().enumerate() {
        let mut refreshed = false;
        loop {
            if !check() {
                return Err(SegmentError {
                    failure: QqSendFailure::Unknown {
                        http: None,
                        reason: "授权或绑定已变更",
                    },
                    accepted: index,
                });
            }
            let seq = next_qq_msg_seq();
            let keyboard = if markdown && chunks.len() == 1 {
                keyboard.clone()
            } else {
                None
            };
            match qq_command_api::qq_send_reply(qq_command_api::QqReplyRequest {
                token,
                app_id: &target.app_id,
                openid: &target.openid,
                msg_id,
                seq,
                content: chunk,
                markdown: markdown.then_some(chunk.as_str()),
                keyboard_rows: keyboard,
            })
            .await
            {
                Ok(()) => break,
                Err(failure) if should_refresh(&failure, refreshed) => {
                    match qq_command_api::qq_access_token(&target.app_id, &target.app_secret).await {
                        Ok(fresh) => {
                            *token = fresh;
                            refreshed = true;
                            note("QQ access token expired; retrying reply with a fresh token");
                        }
                        Err(_) => {
                            return Err(SegmentError { failure, accepted: index });
                        }
                    }
                }
                Err(failure) => return Err(SegmentError { failure, accepted: index }),
            }
        }
    }
    Ok(())
}

async fn send_qq_chunks(request: QqChunkRequest<'_>) -> Result<(), QqSendFailure> {
    let total = request.chunks.len();
    send_qq_segments(request).await.map_err(|error| {
        if error.accepted > 0 {
            note(&format!(
                "QQ reply partial: accepted {} of {} segments",
                error.accepted, total
            ));
        }
        error.failure
    })
}

pub struct QqReply<'a> {
    pub token: &'a mut std::sync::Arc<str>,
    pub target: &'a Target,
    pub msg_id: &'a str,
    pub text: &'a str,
    pub markdown_override: Option<&'a str>,
    pub keyboard: Option<Value>,
    pub check: &'a (dyn Fn() -> bool + Send + Sync),
}

/// Send a command reply. `markdown_override` lets the stats path supply its
/// own Markdown body; otherwise a bold title is added to `text`.
///
/// Fallbacks are attempted only after a confirmed rejection and only before
/// any segment was accepted, so an ambiguous timeout never duplicates text.
pub async fn send_qq_reply(request: QqReply<'_>) -> Result<(), QqSendFailure> {
    let QqReply {
        token,
        target,
        msg_id,
        text,
        markdown_override,
        keyboard,
        check,
    } = request;
    let msg_id = (!msg_id.is_empty()).then_some(msg_id);
    if target.markdown {
        let markdown = match markdown_override {
            Some(markdown) => markdown.to_string(),
            None => {
                let mut lines = text.lines();
                let title = escape_qq_line(lines.next().unwrap_or("Obsyc"));
                let rest = lines.map(escape_qq_line).collect::<Vec<_>>().join("\n");
                if rest.is_empty() {
                    format!("**{title}**")
                } else {
                    format!("**{title}**\n{rest}")
                }
            }
        };
        match qq_bot_markdown_chunks(&markdown) {
            Ok(chunks) => {
                let with_keyboard = keyboard.clone();
                match send_qq_chunks(QqChunkRequest {
                    token: &mut *token,
                    target,
                    msg_id,
                    chunks: &chunks,
                    markdown: true,
                    keyboard: with_keyboard,
                    check,
                })
                .await
                {
                    Ok(()) => return Ok(()),
                    Err(failure)
                        if failure.allows_fallback() && chunks.len() == 1 && keyboard.is_some() =>
                    {
                        // A confirmed rejection means the Markdown+keyboard message
                        // was not accepted; retry once without the keyboard first.
                        match send_qq_chunks(QqChunkRequest {
                            token: &mut *token,
                            target,
                            msg_id,
                            chunks: &chunks,
                            markdown: true,
                            keyboard: None,
                            check,
                        })
                        .await
                        {
                            Ok(()) => return Ok(()),
                            Err(plain_failure) if plain_failure.allows_fallback() => {
                                return send_plain(
                                    &mut *token,
                                    target,
                                    msg_id,
                                    text,
                                    check,
                                )
                                .await;
                            }
                            Err(failure) => return Err(failure),
                        }
                    }
                    Err(failure) if failure.allows_fallback() && chunks.len() == 1 => {
                        return send_plain(
                            &mut *token,
                            target,
                            msg_id,
                            text,
                            check,
                        )
                        .await;
                    }
                    Err(failure) => return Err(failure),
                }
            }
            Err(_) => {
                return send_plain(&mut *token, target, msg_id, text, check).await;
            }
        }
    }
    send_plain(&mut *token, target, msg_id, text, check).await
}

async fn send_plain(
    token: &mut std::sync::Arc<str>,
    target: &Target,
    msg_id: Option<&str>,
    text: &str,
    check: &(dyn Fn() -> bool + Send + Sync),
) -> Result<(), QqSendFailure> {
    let chunks = qq_bot_text_chunks(text);
    send_qq_chunks(QqChunkRequest {
        token,
        target,
        msg_id,
        chunks: &chunks,
        markdown: false,
        keyboard: None,
        check,
    })
    .await
}

async fn deliver_target_message(
    target: &ReplyTarget,
    text: &str,
    markdown: Option<&str>,
    check: &(dyn Fn() -> bool + Send + Sync),
) -> Result<(), String> {
    match target {
        ReplyTarget::Qq { target, msg_id } => {
            let mut token = token_for(target).await?;
            send_qq_reply(QqReply {
                token: &mut token,
                target,
                msg_id,
                text,
                markdown_override: markdown,
                keyboard: None,
                check,
            })
            .await
            .map_err(|error| error.safe_message())
        }
        ReplyTarget::Weixin {
            binding_id,
            context_token,
            ..
        } => {
            obsyc_notification::weixin::reply_command_checked(
                binding_id,
                context_token,
                text,
                check,
            )
            .await
        }
    }
}

/// Send an asynchronous result (stats, start result or timeout) to the original
/// requester after re-checking the current switch, binding and authorization.
pub async fn send_target_message(
    config: &AppConfigState,
    target: &ReplyTarget,
    text: &str,
    markdown: Option<&str>,
) -> Result<(), String> {
    target_valid(config, target)?;
    let check = || target_valid(config, target).is_ok();
    deliver_target_message(target, text, markdown, &check).await
}

/// Send an asynchronous result for a remote-control request that has not yet
/// been execution-claimed (requires both query and control authorization).
pub async fn send_control_target_message(
    config: &AppConfigState,
    target: &ReplyTarget,
    text: &str,
    markdown: Option<&str>,
) -> Result<(), String> {
    target_valid_for_control(config, target)?;
    let check = || target_valid_for_control(config, target).is_ok();
    deliver_target_message(target, text, markdown, &check).await
}

/// Final receipt for an execution-claimed start. The target binding must still
/// exist, but a later switch-off/on must not erase the fact that the task was
/// already submitted.
pub async fn send_claimed_target_message(
    config: &AppConfigState,
    target: &ReplyTarget,
    text: &str,
    markdown: Option<&str>,
) -> Result<(), String> {
    validate(config, target, Purpose::ClaimedReceipt)?;
    let check = || validate(config, target, Purpose::ClaimedReceipt).is_ok();
    deliver_target_message(target, text, markdown, &check).await
}

/// Get an access token through the shared cache; kept here for the QQ loop.
pub async fn token_for(target: &Target) -> Result<std::sync::Arc<str>, String> {
    qq_command_api::qq_access_token(&target.app_id, &target.app_secret).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn config_with_switch(dir: &std::path::Path, bot_commands: bool) -> (AppConfigState, u64) {
        let store = AppConfigState::open(dir, dir);
        let revision = store
            .save_config(
                0,
                json!({
                    "version":"1.0",
                    "instances":[],
                    "settings":{"externalNotification":{
                        "delivery":{"enable":true,"botCommands":bot_commands},
                        "configs":[]
                    }}
                }),
            )
            .unwrap();
        (store, revision)
    }

    #[test]
    fn config_change_and_switch_off_on_invalidate_pending_targets() {
        let dir = std::env::temp_dir().join(format!("obsyc-bot-epoch-{}", uuid::Uuid::new_v4()));
        let (store, revision) = config_with_switch(&dir, true);
        let epoch = Grant::weixin(&store.snapshot());
        let old = ReplyTarget::Weixin {
            binding_id: "b".into(),
            context_token: "c".into(),
            grant: epoch,
        };
        // Off then back on between two observations: the old epoch must not
        // become valid again even though no read sampled the intermediate state.
        let _revision = store
            .save_config(revision, json!({"version":"1.0","instances":[],"settings":{"externalNotification":{"delivery":{"enable":true,"botCommands":false},"configs":[]}}}))
            .unwrap();
        let _ = store
            .save_config(_revision, json!({"version":"1.0","instances":[],"settings":{"externalNotification":{"delivery":{"enable":true,"botCommands":true},"configs":[]}}}))
            .unwrap();
        let current_epoch = Grant::weixin(&store.snapshot());
        let error = target_valid(&store, &old).unwrap_err();
        assert!(error.contains("授权已变更"), "{error}");

        let current = ReplyTarget::Weixin {
            binding_id: "b".into(),
            context_token: "c".into(),
            grant: current_epoch,
        };
        let error = target_valid(&store, &current).unwrap_err();
        assert!(error.contains("绑定"), "{error}");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn control_switch_off_blocks_remote_control_while_keeping_queries() {
        let dir = std::env::temp_dir().join(format!("obsyc-bot-control-{}", uuid::Uuid::new_v4()));
        let (store, _revision) = config_with_switch(&dir, true);
        let epoch = Grant::weixin(&store.snapshot());
        let target = ReplyTarget::Weixin {
            binding_id: "b".into(),
            context_token: "c".into(),
            grant: epoch,
        };
        // Query check passes switch gate (fails only on missing live WeChat binding).
        let query_error = target_valid(&store, &target).unwrap_err();
        assert!(query_error.contains("绑定"), "{query_error}");
        // Control check rejects when `botControl` is not enabled.
        let control_error = target_valid_for_control(&store, &target).unwrap_err();
        assert!(control_error.contains("远程启停控制已关闭"), "{control_error}");
        assert!(commands_enabled(&store));
        assert!(!control_enabled(&store));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn switch_off_message_wins_for_current_epoch() {
        let dir = std::env::temp_dir().join(format!("obsyc-bot-switch-{}", uuid::Uuid::new_v4()));
        let (store, _revision) = config_with_switch(&dir, false);
        let epoch = Grant::weixin(&store.snapshot());
        let target = ReplyTarget::Weixin {
            binding_id: "b".into(),
            context_token: "c".into(),
            grant: epoch,
        };
        let error = target_valid(&store, &target).unwrap_err();
        assert!(error.contains("已关闭"), "{error}");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn pausing_queries_is_a_clean_disconnect_while_a_missing_owner_requires_reconnect() {
        let dir = tempfile::tempdir().unwrap();
        let (store, revision) = config_with_switch(dir.path(), false);
        let target = resolve_qq(&snapshot(vec![qq("owner", "local-fixture")]), "").unwrap();
        assert!(matches!(current_qq(&store, &target), Ok(None)));
        let mut config = (*store.snapshot().value).clone();
        config["settings"]["externalNotification"]["delivery"]["botCommands"] = json!(true);
        store.save_config(revision, config).unwrap();
        assert!(current_qq(&store, &target).is_err());
    }

    #[test]
    fn reordering_qq_channels_invalidates_the_previous_connection() {
        let a = qq("first", "same");
        let b = qq("second", "same");
        let first = resolve_qq(&snapshot(vec![a.clone(), b.clone()]), "").unwrap();
        let moved = resolve_qq(&snapshot(vec![b, a]), "").unwrap();
        assert!(!first.matches(&moved, Purpose::Query));
        let changed = resolve_qq(&snapshot(vec![qq("first", "rotated")]), "").unwrap();
        assert!(!first.matches(&changed, Purpose::Control));
    }

    fn qq(id: &str, secret: &str) -> Value {
        json!({"type":"qqBot","id":id,"appId":"a","appSecret":secret,"userOpenid":"u"})
    }

    fn snapshot(configs: Vec<Value>) -> Snapshot {
        Snapshot::from(json!({"settings":{"externalNotification":{"configs":configs}}}))
    }

    #[test]
    fn invalid_owner_and_unreadable_credentials_have_safe_diagnostics() {
        for (owner, expected) in [
            (qq("", "private-fixture"), "唯一渠道 ID"),
            (qq("repeated", "private-fixture"), "唯一渠道 ID"),
            (qq("test-id", "enc:v1:private-fixture"), "凭据库"),
            (qq("test-id", " "), "配置不完整"),
        ] {
            let state = snapshot(vec![owner, qq("repeated", "backup-secret")]);
            let message = resolve_qq(&state, "").err().unwrap();
            assert!(message.contains(expected), "{message}");
            assert!(!message.contains("private-fixture"));
            assert!(!message.contains("backup-secret"));
            assert!(!message.contains("test-id"));
        }
    }

    #[test]
    fn no_fallback_to_another_account_on_an_invalid_primary_binding() {
        for owner in [
            qq("primary", " "),
            qq("primary", "enc:v1:bad"),
            qq("", "valid"),
            qq("secondary", "valid"),
            json!({"type":"qqBot","appId":"a","appSecret":"s","userOpenid":"u"}),
        ] {
            let state = snapshot(vec![owner, qq("secondary", "valid")]);
            assert!(resolve_qq(&state, "").is_err());
        }
        let state = snapshot(vec![
            qq("primary", "valid"),
            json!({"type":"customWebhook","id":"primary","enabled":false}),
            qq("secondary", "valid"),
        ]);
        assert!(resolve_qq(&state, "").is_err());
    }

    #[test]
    fn query_and_control_grants_are_checked_independently_of_push() {
        let dir = std::env::temp_dir().join(format!("obsyc-bot-scope-{}", uuid::Uuid::new_v4()));
        let (store, mut revision) = config_with_switch(&dir, true);
        let mut save = |commands: bool, control: bool, automatic: bool| {
            revision = store.save_config(revision, json!({
                "version":"1.0","instances":[],
                "settings":{"externalNotification":{
                    "delivery":{"enable":automatic,"botCommands":commands,"botControl":control},
                    "configs":[]
                }}
            })).unwrap();
            Grant::qq(&store.snapshot())
        };
        let initial = save(true, true, false);
        let push_on = save(true, true, true);
        assert!(initial.retained(push_on, Purpose::Control));
        let readonly = save(true, false, true);
        assert!(initial.retained(readonly, Purpose::Query));
        assert!(!initial.retained(readonly, Purpose::Control));
        let restored = save(true, true, true);
        assert!(!initial.retained(restored, Purpose::Control));
        let stopped = save(false, true, true);
        assert!(!initial.retained(stopped, Purpose::Query));
        assert!(initial.retained(stopped, Purpose::ClaimedReceipt));
        assert!(!commands_enabled(&store));
        assert!(!control_enabled(&store));
        drop(store);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn auth_failure_refreshes_token_only_once() {
        let auth = QqSendFailure::Auth {
            http: 401,
            code: Some(11244),
        };
        assert!(should_refresh(&auth, false));
        assert!(!should_refresh(&auth, true));
        let rejected = QqSendFailure::Rejected {
            http: 400,
            code: Some(1),
        };
        assert!(!should_refresh(&rejected, false));
        let unknown = QqSendFailure::Unknown {
            http: None,
            reason: "timeout",
        };
        assert!(!should_refresh(&unknown, false));
    }

    #[test]
    fn qq_markdown_lines_escape_user_content() {
        assert_eq!(escape_qq_line("a*b_c"), "a\\*b\\_c");
        assert_eq!(escape_qq_line("中文"), "中文");
        assert_eq!(escape_qq_line("(可选)"), "(可选)");
    }
}

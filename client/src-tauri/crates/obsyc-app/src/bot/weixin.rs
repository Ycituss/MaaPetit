//! WeChat ClawBot command loop (inbound authentication and dispatch).

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use obsyc_config::AppConfigState;
use obsyc_obsyc::ObsycState;
use obsyc_notification::weixin;
use obsyc_storage::write_atomic;
use serde::{Deserialize, Serialize};

use super::auth::{Grant, Purpose};
use super::channel::{self, commands_enabled, ReplyTarget};
use super::command::{self, CommandAction};
use super::seen;
use super::{note, start, stats, StartNotifier, StatNotifier};

const DISABLED_POLL_INTERVAL: Duration = Duration::from_secs(2);
const MAX_INBOUND_AGE_MS: i64 = 180_000;
const CURSOR_FILENAME: &str = "bot-weixin-cursor.json";

#[derive(Serialize, Deserialize)]
struct PersistedCursor {
    binding_id: String,
    cursor: String,
}

/// Cursor and binding identity for the long-poll loop.
///
/// A changed binding must clear the cursor and discard the current batch;
/// otherwise the next poll can replay messages from the previous binding.
/// The cursor is committed and persisted only after a batch finishes handling.
#[derive(Default)]
struct CursorState {
    cursor: String,
    binding: Option<String>,
    path: Option<PathBuf>,
}

impl CursorState {
    fn load(data_dir: &Path) -> Self {
        let path = data_dir.join("config").join(CURSOR_FILENAME);
        let mut state = Self {
            cursor: String::new(),
            binding: None,
            path: Some(path.clone()),
        };
        let bytes = match std::fs::read(&path) {
            Ok(bytes) => bytes,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return state,
            Err(_) => {
                log::warn!("weixin cursor file unreadable; falling back to empty cursor");
                return state;
            }
        };
        match serde_json::from_slice::<PersistedCursor>(&bytes) {
            Ok(saved) if !saved.binding_id.is_empty() && !saved.cursor.is_empty() => {
                state.binding = Some(saved.binding_id);
                state.cursor = saved.cursor;
            }
            Ok(_) => {}
            Err(_) => {
                log::warn!("weixin cursor file corrupt; falling back to empty cursor");
            }
        }
        state
    }

    /// Validate binding ownership before processing a batch without advancing
    /// the stored cursor yet.
    fn prepare_batch(&mut self, binding_id: &str) -> bool {
        if self.binding.as_deref() != Some(binding_id) {
            let changed = self.binding.is_some();
            self.binding = Some(binding_id.to_owned());
            if changed {
                self.cursor.clear();
                self.clear_persisted();
                return false;
            }
        }
        true
    }

    /// Advance and persist the cursor only after the batch has been processed.
    fn commit_cursor(&mut self, binding_id: &str, cursor: &str) {
        if self.binding.as_deref() != Some(binding_id) || cursor.is_empty() {
            return;
        }
        if self.cursor == cursor {
            return;
        }
        self.cursor = cursor.to_owned();
        self.persist();
    }

    fn reset(&mut self) {
        self.cursor.clear();
        self.binding = None;
        self.clear_persisted();
    }

    fn persist(&self) {
        let (Some(path), Some(binding_id)) = (&self.path, &self.binding) else {
            return;
        };
        if self.cursor.is_empty() {
            return;
        }
        let record = PersistedCursor {
            binding_id: binding_id.clone(),
            cursor: self.cursor.clone(),
        };
        if let Ok(data) = serde_json::to_vec(&record) {
            if let Err(err) = write_atomic(path, data) {
                log::warn!("weixin cursor write failed: {err}");
            }
        }
    }

    fn clear_persisted(&self) {
        if let Some(path) = &self.path {
            let _ = std::fs::remove_file(path);
        }
    }
}

fn now_unix_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .ok()
        .and_then(|d| i64::try_from(d.as_millis()).ok())
        .unwrap_or(0)
}

fn is_fresh_message(timestamp_ms: Option<i64>, now_ms: i64) -> bool {
    let Some(ts) = timestamp_ms else {
        return true;
    };
    now_ms.saturating_sub(ts) <= MAX_INBOUND_AGE_MS
}

fn binding_lost(state: &CursorState, valid: impl Fn(&str) -> bool) -> bool {
    state.binding.as_deref().is_some_and(|binding| !valid(binding))
}

// The poll may outlive a control setting change. Its query permission and
// binding must survive, but control belongs to the batch at receipt time.
fn received_grant(poll: Grant, snapshot: &obsyc_config::Snapshot) -> Option<Grant> {
    let current = Grant::weixin(snapshot);
    let delivery = &snapshot.value["settings"]["externalNotification"]["delivery"];
    (poll.retained(current, Purpose::Query) && channel::commands_enabled_value(delivery))
        .then_some(current)
}

pub async fn run(
    config: Arc<AppConfigState>,
    obsyc_state: Arc<ObsycState>,
    on_start: StartNotifier,
    on_stats: StatNotifier,
) {
    let mut state = CursorState::load(config.data());
    let mut connected_noted = false;
    let mut last_error = String::new();
    loop {
        if !commands_enabled(&config) {
            if connected_noted {
                note("weixin command gateway paused (Bot command query switch is off)");
            }
            // Keep the persisted cursor when the same binding stays active so
            // toggling the switch off and on does not replay stale history.
            if binding_lost(&state, |key| weixin::cursor_binding().is_none_or(|(_, owner)| owner == key)) {
                state.reset();
            }
            connected_noted = false;
            last_error.clear();
            tokio::time::sleep(DISABLED_POLL_INTERVAL).await;
            continue;
        }
        let poll = Grant::weixin(&config.snapshot());
        let Some((session, owner)) = weixin::cursor_binding() else {
            // Restore may not have loaded the vault yet. Never poll with an unowned cursor.
            tokio::time::sleep(DISABLED_POLL_INTERVAL).await;
            continue;
        };
        if binding_lost(&state, |key| key == owner) {
            state.reset();
        }
        match weixin::poll_commands(&state.cursor, Some(&session)).await {
            Ok(None) => {
                if binding_lost(&state, |key| weixin::cursor_binding().is_none_or(|(_, owner)| owner == key)) {
                    state.reset();
                }
                connected_noted = false;
                tokio::time::sleep(Duration::from_secs(15)).await;
            }
            Ok(Some(update)) => {
                let Some(grant) = received_grant(poll, &config.snapshot()) else {
                    connected_noted = false;
                    continue;
                };
                if !state.prepare_batch(&owner) {
                    connected_noted = false;
                    continue;
                }
                last_error.clear();
                if !connected_noted {
                    connected_noted = true;
                    note("weixin command gateway connected");
                }
                if !weixin::binding_valid(&update.binding_id) {
                    state.reset();
                    connected_noted = false;
                    continue;
                }
                let mut completed_batch = true;
                for message in update.messages {
                    if !commands_enabled(&config) {
                        completed_batch = false;
                        connected_noted = false;
                        break;
                    }
                    let text = message.text.trim();
                    // 只响应斜杠指令，普通聊天/历史校验码直接忽略
                    if !command::is_command_message(text) {
                        continue;
                    }
                    if !is_fresh_message(message.timestamp_ms, now_unix_ms()) {
                        log::debug!("weixin command gateway: stale command ignored");
                        continue;
                    }
                    let Some(claim) = seen::claim_inbound(
                        config.data(),
                        "weixin",
                        &message.id,
                        &owner,
                        text,
                    ) else {
                        log::debug!("weixin command gateway: duplicate message ignored");
                        continue;
                    };
                    note(&format!("weixin received command: {}", command::command_kind(text)));
                    let target = ReplyTarget::Weixin {
                        binding_id: update.binding_id.clone(),
                        context_token: message.context_token.clone(),
                        grant,
                    };
                    if channel::target_valid(&config, &target).is_err() {
                        claim.release();
                        state.reset();
                        completed_batch = false;
                        connected_noted = false;
                        break;
                    }
                    // Avoid re-entering the session lock inside the transport guard.
                    let check = || grant.retained(Grant::weixin(&config.snapshot()), Purpose::Query);
                    let authorize = || channel::control_permission(&config, &target);
                    match command::plan(text, &config, &obsyc_state, authorize) {
                        CommandAction::Reply { text: reply, .. } => {
                            claim.commit();
                            if let Err(error) = weixin::reply_command_checked(
                                &update.binding_id,
                                &message.context_token,
                                &reply,
                                &check,
                            )
                            .await
                            {
                                note(&format!("weixin reply failed: {error}"));
                            }
                        }
                        CommandAction::Start { id, name } => {
                            let reply = start::queue_start(
                                Arc::clone(&config),
                                Arc::clone(&obsyc_state),
                                target,
                                &id,
                                &name,
                                &on_start,
                            )
                            .await;
                            claim.commit();
                            if let Err(error) = weixin::reply_command_checked(
                                &update.binding_id,
                                &message.context_token,
                                &reply,
                                &check,
                            )
                            .await
                            {
                                note(&format!("weixin start acknowledgement failed: {error}"));
                            }
                        }
                        CommandAction::Stats(kind) => {
                            claim.commit();
                            stats::request_stats(
                                Arc::clone(&config),
                                kind.as_str(),
                                target,
                                &on_stats,
                            )
                            .await;
                        }
                    }
                }
                if completed_batch {
                    state.commit_cursor(&owner, &update.cursor);
                }
            }
            Err(error) => {
                connected_noted = false;
                // Rebind/unlink/suspension must drop the old cursor before any
                // retry; keep it for the same binding on transient errors so a
                // network blip does not replay history.
                if binding_lost(&state, |key| weixin::cursor_binding().is_none_or(|(_, owner)| owner == key)) {
                    state.reset();
                    last_error.clear();
                    continue;
                }
                if error != last_error {
                    note(&format!("weixin command gateway: {error}"));
                    last_error = error;
                }
                tokio::time::sleep(Duration::from_secs(10)).await;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use super::super::auth::Denial;
    use super::super::i18n::Lang;
    use obsyc_notification::weixin::CommandUpdate;
    use serde_json::json;

    fn settings(query: bool, control: bool) -> serde_json::Value {
        json!({
            "version": "1.0",
            "instances": [],
            "settings": {
                "language": "en-US",
                "externalNotification": {
                    "delivery": {"botCommands": query, "botControl": control},
                    "configs": []
                }
            }
        })
    }

    #[test]
    fn control_enabled_during_poll_applies_to_both_commands_but_never_renews_a_queued_grant() {
        let dir = tempfile::tempdir().unwrap();
        let config = Arc::new(AppConfigState::open(dir.path(), dir.path()));
        let first = config.save_config(0, settings(true, false)).unwrap();
        let poll = Grant::weixin(&config.snapshot());
        let enabled = config.save_config(first, settings(true, true)).unwrap();
        let target = ReplyTarget::Weixin {
            binding_id: "owner".into(),
            context_token: "context".into(),
            grant: received_grant(poll, &config.snapshot()).unwrap(),
        };
        let state = Arc::new(ObsycState::default());
        let permission = |owner: &str| {
            channel::authorize(&config, &target, Purpose::Control, |id| id == owner)
        };
        let check_reply = |owner: &str, expected: &str| {
            for text in ["/start", "/stop"] {
                let CommandAction::Reply { text: reply, keyboard } =
                    command::plan(text, &config, &state, || permission(owner))
                else {
                    panic!("unexpected action for {text}");
                };
                assert_eq!(reply, expected, "{text}");
                assert!(!keyboard);
            }
        };
        // Empty flows reach instance selection without operating the client.
        check_reply("owner", &format!("❌ {}", Lang::En.no_instances()));
        check_reply("new-owner", Lang::En.authorization_changed());
        let off = config.save_config(enabled, settings(true, false)).unwrap();
        config.save_config(off, settings(true, true)).unwrap();
        assert_eq!(permission("owner"), Err(Denial::GrantChanged));
        check_reply("owner", Lang::En.authorization_changed());
    }

    #[test]
    fn toggling_queries_discards_the_outstanding_poll_even_after_reopening() {
        let dir = tempfile::tempdir().unwrap();
        let config = AppConfigState::open(dir.path(), dir.path());
        let first = config.save_config(0, settings(true, true)).unwrap();
        let poll = Grant::weixin(&config.snapshot());
        let off = config.save_config(first, settings(false, true)).unwrap();
        assert!(received_grant(poll, &config.snapshot()).is_none());
        config.save_config(off, settings(true, true)).unwrap();
        assert!(received_grant(poll, &config.snapshot()).is_none());
    }

    fn update(binding: &str, cursor: &str) -> CommandUpdate {
        CommandUpdate {
            messages: Vec::new(),
            cursor: cursor.to_string(),
            binding_id: binding.to_string(),
        }
    }

    #[test]
    fn binding_change_discards_batch_and_resets_cursor() {
        let mut state = CursorState::default();
        let u1 = update("a", "cursor-a");
        assert!(state.prepare_batch(&u1.binding_id));
        state.commit_cursor(&u1.binding_id, &u1.cursor);
        assert_eq!(state.cursor, "cursor-a");

        let u2 = update("b", "cursor-b");
        assert!(!state.prepare_batch(&u2.binding_id));
        assert_eq!(state.cursor, "");

        let u3 = update("b", "cursor-b2");
        assert!(state.prepare_batch(&u3.binding_id));
        state.commit_cursor(&u3.binding_id, &u3.cursor);
        assert_eq!(state.cursor, "cursor-b2");
    }

    #[test]
    fn empty_cursor_keeps_previous_position() {
        let mut state = CursorState::default();
        assert!(state.prepare_batch("a"));
        state.commit_cursor("a", "cursor-a");
        assert!(state.prepare_batch("a"));
        state.commit_cursor("a", "");
        assert_eq!(state.cursor, "cursor-a");
    }

    #[test]
    fn transient_error_keeps_cursor_but_rebind_clears_it() {
        let mut state = CursorState::default();
        assert!(state.prepare_batch("a"));
        state.commit_cursor("a", "cursor-a");
        assert!(!binding_lost(&state, |binding| binding == "a"));
        assert!(binding_lost(&state, |binding| binding == "b"));
        state.reset();
        assert_eq!(state.cursor, "");
    }

    #[test]
    fn reset_forces_a_fresh_binding_after_disconnect() {
        let mut state = CursorState::default();
        assert!(state.prepare_batch("a"));
        state.commit_cursor("a", "cursor-a");
        state.reset();
        assert_eq!(state.cursor, "");
        assert!(state.binding.is_none());
        assert!(state.prepare_batch("a"));
        state.commit_cursor("a", "cursor-b");
        assert_eq!(state.cursor, "cursor-b");
    }

    #[test]
    fn cursor_persists_only_after_commit_and_recovers_from_corrupt_file() {
        let dir = tempfile::tempdir().unwrap();
        let mut state = CursorState::load(dir.path());
        assert!(state.prepare_batch("bind-1"));
        // Before commit, nothing is persisted yet.
        assert_eq!(CursorState::load(dir.path()).cursor, "");

        state.commit_cursor("bind-1", "cur-1");
        let reloaded = CursorState::load(dir.path());
        assert_eq!(reloaded.binding.as_deref(), Some("bind-1"));
        assert_eq!(reloaded.cursor, "cur-1");

        // Rebind clears the persisted file.
        let mut rebound = reloaded;
        assert!(!rebound.prepare_batch("bind-2"));
        assert_eq!(CursorState::load(dir.path()).cursor, "");

        // Corrupt cursor file safely falls back to empty cursor.
        let path = dir.path().join("config").join(CURSOR_FILENAME);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, b"corrupt{").unwrap();
        let recovered = CursorState::load(dir.path());
        assert_eq!(recovered.cursor, "");
        assert!(recovered.binding.is_none());
    }

    #[test]
    fn freshness_filter_rejects_stale_commands_and_accepts_recent_ones() {
        let now = 1_735_000_000_000i64;
        assert!(is_fresh_message(None, now));
        assert!(is_fresh_message(Some(now), now));
        assert!(is_fresh_message(Some(now - MAX_INBOUND_AGE_MS), now));
        assert!(!is_fresh_message(Some(now - MAX_INBOUND_AGE_MS - 1), now));
    }
}

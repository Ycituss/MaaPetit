//! Remote start requests and delayed result feedback.
use super::channel::{self, send_claimed_target_message, send_control_target_message, ReplyTarget};
use super::command;
use super::i18n::Lang;
use super::pending::{PendingTable, Rejected, Update};
use super::{note, StartNotifier};
use obsyc_config::AppConfigState;
use obsyc_obsyc::ObsycState;
use std::sync::{Arc, LazyLock};
use std::time::Duration;

const START_PENDING_TTL: Duration = Duration::from_secs(120);
const START_PENDING_LIMIT: usize = 8;
const EXPIRED: &str = "启动请求已过期";
const CLAIMED: &str = "启动请求已认领";

struct PendingStart {
    instance_id: String,
    target: ReplyTarget,
    name: String,
    execution_claimed: bool,
}

impl PendingStart {
    async fn reply(&self, config: &AppConfigState, text: &str) -> Result<(), String> {
        if self.execution_claimed {
            send_claimed_target_message(config, &self.target, text, None).await
        } else {
            send_control_target_message(config, &self.target, text, None).await
        }
    }
}

static PENDING_STARTS: LazyLock<PendingTable<PendingStart>> =
    LazyLock::new(|| PendingTable::new(START_PENDING_LIMIT, START_PENDING_TTL));

/// Queue a remote start request. Returns the immediate acknowledgement text.
pub async fn queue_start(
    config: Arc<AppConfigState>,
    obsyc_state: Arc<ObsycState>,
    target: ReplyTarget,
    id: &str,
    name: &str,
    on_start: &StartNotifier,
) -> String {
    let lang = Lang::from_config(&config);
    if let Err(error) = channel::target_valid_for_control(&config, &target) {
        note(&format!("start request rejected: {error}"));
        return lang.start_emit_failed().to_string();
    }

    let timeout = match PENDING_STARTS.enqueue(
        PendingStart {
            instance_id: id.to_owned(),
            target,
            name: name.to_owned(),
            execution_claimed: false,
        },
        |pending| pending.instance_id == id,
        |request_id| on_start(id.to_owned(), request_id),
    ) {
        Ok(timeout) => timeout,
        Err(err) => {
            note(&format!("start request rejected: {err:?}"));
            return match err {
                Rejected::Busy => lang.start_in_progress(),
                Rejected::Full => lang.start_queue_full(),
                Rejected::Unavailable | Rejected::EmitFailed => lang.start_emit_failed(),
            }
            .to_owned();
        }
    };
    let ack = lang.start_ack(name);
    tokio::spawn(async move {
        let Some(pending) = timeout.wait().await else {
            return;
        };
        note("start request timed out waiting for the desktop");
        let lang = Lang::from_config(&config);
        let text = if command::is_running(&obsyc_state, &pending.instance_id) {
            lang.start_timeout_running(&pending.name)
        } else {
            lang.start_timeout(&pending.name)
        };
        if let Err(error) = pending.reply(&config, &text).await {
            note(&format!("start timeout reply dropped: {error}"));
        }
    });
    ack
}

/// The desktop may check more than once during preflight.
pub fn validate_start_request(config: &AppConfigState, request_id: &str) -> Result<(), String> {
    check_start(
        &PENDING_STARTS,
        request_id,
        Stage::Preflight,
        |instance, target| authorized(config, instance, target),
    )
}

/// The execution grant is single use. A claimed request retains its final
/// receipt even if control is disabled before the desktop reports back.
pub fn claim_start_request(config: &AppConfigState, request_id: &str) -> Result<(), String> {
    check_start(
        &PENDING_STARTS,
        request_id,
        Stage::Execution,
        |instance, target| authorized(config, instance, target),
    )?;
    note("start request execution claimed");
    Ok(())
}

enum Stage {
    Preflight,
    Execution,
}

fn authorized(config: &AppConfigState, instance: &str, target: &ReplyTarget) -> Result<(), String> {
    let exists = || {
        command::instances(config)
            .iter()
            .any(|(id, _)| id == instance)
    };
    let revision = config.snapshot().revision;
    if !exists() {
        return Err("找不到实例".into());
    }
    channel::target_valid_for_control(config, target)?;
    // An instance can be removed while a binding is being read without
    // changing the original requester's channel grant.
    if config.snapshot().revision != revision && !exists() {
        return Err("找不到实例".into());
    }
    Ok(())
}

fn check_start(
    requests: &PendingTable<PendingStart>,
    id: &str,
    stage: Stage,
    authorize: impl FnOnce(&str, &ReplyTarget) -> Result<(), String>,
) -> Result<(), String> {
    let (instance, target) = requests
        .update_live(id, |p| {
            Update::Keep((!p.execution_claimed).then(|| (p.instance_id.clone(), p.target.clone())))
        })
        .ok_or(EXPIRED)?
        .ok_or(CLAIMED)?;
    // Binding validation can call the OS credential store. Never block the
    // queue or apply a stale failure to another callback's execution grant.
    let result = authorize(&instance, &target);
    requests
        .update_live(id, |p| {
            if p.execution_claimed {
                return Update::Keep(Err(CLAIMED.into()));
            }
            if let Err(reason) = result {
                return Update::Cancel(Err(reason));
            }
            p.execution_claimed = matches!(stage, Stage::Execution);
            Update::Keep(Ok(()))
        })
        .ok_or(EXPIRED)?
}

pub async fn complete_start(
    config: &Arc<AppConfigState>,
    request_id: &str,
    status: &str,
    reason: Option<&str>,
) -> Result<(), String> {
    let pending = PENDING_STARTS.complete(request_id).ok_or(EXPIRED)?;
    let text = Lang::from_config(config).start_result(&pending.name, status, reason);
    if let Err(error) = pending.reply(config, &text).await {
        note(&format!("start result dropped: {error}"));
        return Err(error);
    }
    note(&format!("start result sent: {status}"));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures_util::FutureExt;
    use serde_json::json;

    fn pending(instance: &str) -> PendingStart {
        PendingStart {
            instance_id: instance.to_owned(),
            target: ReplyTarget::Weixin {
                binding_id: "b".into(),
                context_token: "c".into(),
                grant: super::super::auth::Grant::weixin(&obsyc_config::Snapshot::default()),
            },
            name: "n".into(),
            execution_claimed: false,
        }
    }

    fn table() -> PendingTable<PendingStart> {
        PendingTable::new(START_PENDING_LIMIT, START_PENDING_TTL)
    }

    fn enqueue<'a>(
        table: &'a PendingTable<PendingStart>,
        instance: &str,
    ) -> (String, crate::bot::pending::Timeout<'a, PendingStart>) {
        let mut id = String::new();
        let timer = table
            .enqueue(
                pending(instance),
                |p| p.instance_id == instance,
                |request| {
                    id = request;
                    true
                },
            )
            .unwrap();
        (id, timer)
    }

    #[tokio::test(start_paused = true)]
    async fn late_start_checks_cannot_consume_the_timeout_receipt() {
        for stage in [Stage::Preflight, Stage::Execution] {
            let table = table();
            let (id, timeout) = enqueue(&table, "i");
            tokio::time::advance(Duration::from_secs(120)).await;
            assert_eq!(
                check_start(&table, &id, stage, |_, _| unreachable!()).unwrap_err(),
                EXPIRED
            );
            assert!(table.complete(&id).is_none());
            assert_eq!(
                timeout.wait().now_or_never().flatten().unwrap().instance_id,
                "i"
            );
            assert!(table.complete(&id).is_none());
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_late_denial_cannot_erase_an_execution_claim() {
        let table = table();
        let (id, timeout) = enqueue(&table, "i");
        tokio::time::advance(Duration::from_millis(119_999)).await;
        for _ in 0..2 {
            check_start(&table, &id, Stage::Preflight, |_, _| Ok(())).unwrap();
        }
        let stale = check_start(&table, &id, Stage::Preflight, |_, _| {
            check_start(&table, &id, Stage::Execution, |_, _| Ok(())).unwrap();
            Err("late failure".into())
        });
        assert_eq!(stale.unwrap_err(), CLAIMED);
        assert_eq!(
            check_start(&table, &id, Stage::Execution, |_, _| unreachable!()).unwrap_err(),
            CLAIMED
        );
        assert!(table.complete(&id).unwrap().execution_claimed);
        assert!(table.complete(&id).is_none());
        assert!(matches!(timeout.wait().now_or_never(), Some(None)));
    }

    #[tokio::test(start_paused = true)]
    async fn authorization_finishing_at_the_deadline_cannot_start_or_cancel_the_timeout() {
        let table = Arc::new(table());
        let (id, timeout) = enqueue(&table, "i");
        let requests = table.clone();
        let (entered, started) = tokio::sync::oneshot::channel();
        let (release, wait) = std::sync::mpsc::channel();
        let check = tokio::task::spawn_blocking(move || {
            check_start(&requests, &id, Stage::Execution, |_, _| {
                entered.send(()).unwrap();
                wait.recv().unwrap();
                Ok(())
            })
        });
        started.await.unwrap();
        tokio::time::advance(Duration::from_secs(120)).await;
        release.send(()).unwrap();
        assert_eq!(check.await.unwrap().unwrap_err(), EXPIRED);
        assert!(
            !timeout
                .wait()
                .now_or_never()
                .flatten()
                .unwrap()
                .execution_claimed
        );
    }

    #[tokio::test(start_paused = true)]
    async fn completion_during_authorization_prevents_late_execution() {
        let table = table();
        let (id, timeout) = enqueue(&table, "i");
        let result = check_start(&table, &id, Stage::Execution, |_, _| {
            assert!(table.complete(&id).is_some());
            Ok(())
        });
        assert_eq!(result.unwrap_err(), EXPIRED);
        assert!(matches!(timeout.wait().now_or_never(), Some(None)));
    }

    #[tokio::test(start_paused = true)]
    async fn invalid_instance_or_disabled_control_releases_the_slot() {
        let dir = tempfile::tempdir().unwrap();
        let config = AppConfigState::open(dir.path(), dir.path());
        config.save_config(0,json!({
            "version":"1.0","instances":[{"id":"i","name":"Flow"}],
            "settings":{"externalNotification":{"delivery":{"botCommands":true,"botControl":false}}}
        })).unwrap();
        let table = table();
        for (instance, reason) in [("missing", "找不到实例"), ("i", "远程启停控制已关闭")]
        {
            for stage in [Stage::Preflight, Stage::Execution] {
                let mut start = pending(instance);
                if let ReplyTarget::Weixin { grant, .. } = &mut start.target {
                    *grant = super::super::auth::Grant::weixin(&config.snapshot());
                }
                let mut id = String::new();
                let timeout = table
                    .enqueue(
                        start,
                        |_| false,
                        |request| {
                            id = request;
                            true
                        },
                    )
                    .unwrap();
                let error = check_start(&table, &id, stage, |id, target| {
                    authorized(&config, id, target)
                })
                .unwrap_err();
                assert!(error.contains(reason), "{error}");
                assert!(matches!(timeout.wait().now_or_never(), Some(None)));
                assert!(table.complete(&id).is_none());
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn start_limit_and_instance_exclusion_follow_live_requests_only() {
        let table = table();
        let (id, timeout) = enqueue(&table, "a");
        assert!(matches!(
            table.enqueue(pending("a"), |p| p.instance_id == "a", |_| unreachable!()),
            Err(Rejected::Busy)
        ));
        check_start(&table, &id, Stage::Execution, |_, _| Ok(())).unwrap();
        tokio::time::advance(Duration::from_secs(120)).await;
        let mut rest = vec![enqueue(&table, "a")];
        for i in 0..6 {
            rest.push(enqueue(&table, &format!("other-{i}")));
        }
        // Expiry does not silently evict the old request to make room.
        assert!(matches!(
            table.enqueue(pending("overflow"), |_| false, |_| unreachable!()),
            Err(Rejected::Full)
        ));
        assert!(
            timeout
                .wait()
                .now_or_never()
                .flatten()
                .unwrap()
                .execution_claimed
        );
        rest.push(enqueue(&table, "replacement"));
        for (id, wait) in rest {
            assert!(table.complete(&id).is_some());
            assert!(matches!(wait.wait().now_or_never(), Some(None)));
        }
    }
}

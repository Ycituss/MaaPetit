use super::{qq_poll_result, QqBindPollResult, QqBindSession, QQ_BIND_TTL};
use std::sync::Mutex;

struct Binding {
    id: String,
    session: Option<QqBindSession>,
    failures: u8,
}

static BINDING: Mutex<Option<Binding>> = Mutex::new(None);

impl Binding {
    fn starting(id: String) -> Self {
        Self {
            id,
            session: None,
            failures: 0,
        }
    }

    fn install(&mut self, id: &str, session: QqBindSession) -> Result<(), String> {
        if self.id != id || self.session.is_some() {
            return Err("绑定会话已替换".into());
        }
        self.session = Some(session);
        Ok(())
    }

    fn current(&mut self, id: &str, now: tokio::time::Instant) -> Option<&QqBindSession> {
        if self.id != id {
            return None;
        }
        if now.duration_since(self.session.as_ref()?.created_at) >= QQ_BIND_TTL {
            self.session = None;
        }
        self.session.as_ref()
    }

    fn finish(
        &mut self,
        id: &str,
        reply: Result<QqBindPollResult, String>,
        now: tokio::time::Instant,
    ) -> QqBindPollResult {
        if self.current(id, now).is_none() {
            return qq_poll_result("expired", None);
        }
        let result = match reply {
            Ok(result) => {
                self.failures = 0;
                result
            }
            Err(error) => {
                self.failures += 1;
                qq_poll_result(
                    if self.failures >= 3 {
                        "error"
                    } else {
                        "waiting"
                    },
                    Some(error),
                )
            }
        };
        if !matches!(result.state.as_str(), "waiting" | "scanned") {
            self.session = None;
        }
        result
    }
}

fn binding() -> Result<std::sync::MutexGuard<'static, Option<Binding>>, String> {
    BINDING.lock().map_err(|_| "绑定会话锁定失败".to_string())
}

pub(super) fn reserve(id: String) -> Result<(), String> {
    *binding()? = Some(Binding::starting(id));
    Ok(())
}

pub(super) fn install(id: &str, session: QqBindSession) -> Result<(), String> {
    binding()?
        .as_mut()
        .ok_or("绑定会话已取消")?
        .install(id, session)
}

type PollRequest = (String, std::sync::Arc<Mutex<super::PollErrorLogThrottle>>);

pub(super) fn poll(id: &str) -> Result<Option<PollRequest>, String> {
    Ok(binding()?
        .as_mut()
        .and_then(|active| active.current(id, tokio::time::Instant::now()))
        .map(|session| (session.task_id.clone(), session.poll_error_log.clone())))
}

pub(super) fn complete(
    id: &str,
    response: Result<serde_json::Value, String>,
) -> Result<QqBindPollResult, String> {
    let mut slot = binding()?;
    let Some(active) = slot.as_mut() else {
        return Ok(qq_poll_result("expired", None));
    };
    let now = tokio::time::Instant::now();
    let Some(session) = active.current(id, now) else {
        return Ok(qq_poll_result("expired", None));
    };
    let reply = response.map(|value| {
        super::reset_poll_error_log_throttle(&session.poll_error_log);
        super::parse_bound(value, session.aes_key)
    });
    Ok(active.finish(id, reply, now))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::time::Instant;

    fn session(created_at: Instant) -> QqBindSession {
        QqBindSession {
            task_id: "task".into(),
            aes_key: [0; 32],
            created_at,
            poll_error_log: Default::default(),
        }
    }

    #[tokio::test(start_paused = true)]
    async fn replacement_while_poll_is_in_flight_preserves_the_new_task() {
        let now = Instant::now();
        reserve("first".into()).unwrap();
        install("first", session(now)).unwrap();
        let (release, resume) = tokio::sync::oneshot::channel();
        let (started, ready) = tokio::sync::oneshot::channel();
        let pending = tokio::spawn(async move {
            assert!(poll("first").unwrap().is_some());
            started.send(()).unwrap();
            resume.await.unwrap();
            complete("first", Ok(serde_json::json!({"data":{"status":2}}))).unwrap()
        });
        ready.await.unwrap();
        reserve("second".into()).unwrap();
        install("second", session(now)).unwrap();
        release.send(()).unwrap();
        assert_eq!(pending.await.unwrap().state, "expired");
        assert!(poll("second").unwrap().is_some());
        let denied = complete("second", Ok(serde_json::json!({"code":403}))).unwrap();
        assert_eq!(denied.state, "error");
        assert!(denied.message.unwrap().contains("重新扫码"));
        assert!(poll("second").unwrap().is_none());
    }

    #[tokio::test(start_paused = true)]
    async fn late_start_and_poll_cannot_replace_or_claim_a_new_binding() {
        let now = Instant::now();
        let mut active = Binding::starting("b".into());
        assert!(active.install("a", session(now)).is_err());
        active.install("b", session(now)).unwrap();
        let success = || {
            let mut reply = qq_poll_result("bound", None);
            reply.app_secret = Some("marker".into());
            Ok(reply)
        };
        assert!(active.finish("a", success(), now).app_secret.is_none());
        assert_eq!(active.finish("b", success(), now).state, "bound");
        assert!(active.finish("b", success(), now).app_secret.is_none());
    }

    #[test]
    fn authorization_denials_have_actionable_messages_without_server_content() {
        for code in [401, 403] {
            let denied = super::super::parse_bound(
                serde_json::json!({"code": code, "message": "private-response"}),
                [0; 32],
            );
            let message = denied.message.unwrap();
            assert!(message.contains(&code.to_string()));
            assert!(message.contains("重新扫码"));
            assert!(!message.contains("private-response"));
        }
    }

    #[tokio::test(start_paused = true)]
    async fn expiry_and_repeated_errors_end_polling() {
        let now = Instant::now();
        let mut active = Binding::starting("a".into());
        active.install("a", session(now)).unwrap();
        tokio::time::advance(QQ_BIND_TTL).await;
        assert_eq!(
            active
                .finish("a", Ok(qq_poll_result("bound", None)), Instant::now())
                .state,
            "expired"
        );
        let mut active = Binding::starting("b".into());
        active.install("b", session(now)).unwrap();
        for state in ["waiting", "waiting", "error", "expired"] {
            assert_eq!(active.finish("b", Err("network".into()), now).state, state);
        }
        let mut active = Binding::starting("c".into());
        active.install("c", session(now)).unwrap();
        let denied = super::super::parse_bound(serde_json::json!({"code":403}), [0; 32]);
        assert_eq!(active.finish("c", Ok(denied), now).state, "error");
        assert!(active.session.is_none());
    }
}

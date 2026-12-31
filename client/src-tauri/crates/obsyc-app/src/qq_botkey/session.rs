use super::{command_owner, gateway, Start, Status};
use obsyc_config::AppConfigState;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::Duration;
use tokio::task::JoinHandle;
use tokio::time::{sleep_until, timeout_at, Instant};
use uuid::Uuid;

const CONNECT_TIMEOUT: Duration = Duration::from_secs(40);
const PAIR_TTL: Duration = Duration::from_secs(300);
const RESULT_TTL: Duration = Duration::from_secs(30);
// Background tabs can throttle polling to once per minute.
const POLL_TTL: Duration = Duration::from_secs(90);
static GATEWAYS: LazyLock<Mutex<HashSet<String>>> = LazyLock::new(Default::default);

/// Held for the lifetime of either a command or pairing connection, including setup.
pub(crate) struct GatewayLease(String);

impl GatewayLease {
    pub(crate) fn acquire(app_id: &str) -> Option<Self> {
        let id = app_id.trim().to_owned();
        if !GATEWAYS.lock().ok()?.insert(id.clone()) {
            return None;
        }
        Some(Self(id))
    }
}

impl Drop for GatewayLease {
    fn drop(&mut self) {
        if let Ok(mut active) = GATEWAYS.lock() {
            active.remove(&self.0);
        }
    }
}

struct Session {
    task: JoinHandle<()>,
    deadline: Instant,
    last_poll: Instant,
    status: Status,
}

static SESSIONS: LazyLock<Mutex<HashMap<String, Session>>> = LazyLock::new(Default::default);

fn code() -> String {
    // The first four UUID v4 bytes are all random. Reject the incomplete final range.
    loop {
        let value = Uuid::new_v4().as_fields().0;
        if value < 4_200_000_000 {
            return format!("{:08}", value % 100_000_000);
        }
    }
}

pub(super) fn begin(
    config: Arc<AppConfigState>,
    lease: GatewayLease,
    secret: String,
    revoked: impl std::future::Future<Output = ()> + Send + 'static,
) -> Start {
    let mut sessions = SESSIONS.lock().unwrap();
    if sessions.len() >= 8 {
        return Start::Busy;
    }
    let session_id = Uuid::new_v4().to_string();
    let code = code();
    let deadline = Instant::now() + CONNECT_TIMEOUT;
    let id = session_id.clone();
    let pairing = run(config, lease, secret, id.clone(), code.clone(), deadline);
    let task = tokio::spawn(async move {
        tokio::select! {
            biased;
            _ = revoked => { SESSIONS.lock().unwrap().remove(&id); }
            _ = pairing => {}
        }
    });
    sessions.insert(
        session_id.clone(),
        Session {
            task,
            deadline,
            last_poll: Instant::now(),
            status: Status::Connecting,
        },
    );
    Start::Connecting { session_id, code }
}

async fn run(
    config: Arc<AppConfigState>,
    lease: GatewayLease,
    secret: String,
    id: String,
    code: String,
    deadline: Instant,
) {
    let pairing = async {
        let mut gateway = timeout_at(deadline, gateway::connect(&lease.0, secret))
            .await
            .map_err(|_| Status::Network)??;
        let expires = Instant::now() + PAIR_TTL;
        {
            let mut sessions = SESSIONS.lock().unwrap();
            let session = sessions.get_mut(&id).ok_or(Status::Cancelled)?;
            session.deadline = expires;
            session.status = Status::Waiting { remaining_ms: 0 };
        }
        let mut check = tokio::time::interval(Duration::from_secs(1));
        let receive = gateway.receive(&code);
        tokio::pin!(receive);
        loop {
            tokio::select! {
                _ = sleep_until(expires) => return Err(Status::Expired),
                _ = check.tick() => {
                    if !is_followed(&id) { return Err(Status::Expired); }
                    if command_owner(&config, &lease.0) { return Err(Status::Conflict); }
                }
                result = &mut receive => return result,
            }
        }
    };
    let result = pairing.await;
    drop(code);
    drop(lease);
    let cleanup = Instant::now() + RESULT_TTL;
    {
        let mut sessions = SESSIONS.lock().unwrap();
        let Some(session) = sessions.get_mut(&id) else {
            return;
        };
        session.status = if Instant::now() >= session.deadline {
            if session.status == Status::Connecting {
                Status::Network
            } else {
                Status::Expired
            }
        } else {
            match result {
                Ok(user_openid) => Status::Bound { user_openid },
                Err(error) => error,
            }
        };
        session.deadline = cleanup;
    }
    sleep_until(cleanup).await;
    SESSIONS.lock().unwrap().remove(&id);
}

fn is_followed(id: &str) -> bool {
    SESSIONS
        .lock()
        .unwrap()
        .get(id)
        .is_some_and(|session| session.last_poll.elapsed() < POLL_TTL)
}

pub(super) fn poll(id: &str) -> Status {
    let mut sessions = SESSIONS.lock().unwrap();
    let Some(session) = sessions.get_mut(id) else {
        return Status::Expired;
    };
    session.last_poll = Instant::now();
    let remaining = session.deadline.saturating_duration_since(Instant::now());
    if !remaining.is_zero() {
        match session.status {
            Status::Connecting => return Status::Connecting,
            Status::Waiting { .. } => {
                return Status::Waiting {
                    remaining_ms: remaining.as_millis() as u64,
                }
            }
            _ => {}
        }
    }
    let session = sessions.remove(id).unwrap();
    session.task.abort();
    if remaining.is_zero() {
        if session.status == Status::Connecting {
            Status::Network
        } else {
            Status::Expired
        }
    } else {
        session.status
    }
}

pub(super) async fn cancel(id: &str) {
    // Drop the map lock before waiting. The gateway lease lives in the task
    // and must be released before the client can retry the same AppID.
    let session = SESSIONS.lock().unwrap().remove(id);
    if let Some(session) = session {
        session.task.abort();
        let _ = session.task.await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_attempts_cannot_release_another_gateways_lease() {
        let owner = GatewayLease::acquire("123").unwrap();
        assert!(GatewayLease::acquire(" 123 ").is_none());
        assert!(GatewayLease::acquire("123").is_none());
        drop(owner);
        assert!(GatewayLease::acquire("123").is_some());
    }

    #[tokio::test(start_paused = true)]
    async fn one_time_results_and_expiry_are_scoped_to_the_session() {
        let id = Uuid::new_v4().to_string();
        let insert = |status| {
            SESSIONS.lock().unwrap().insert(
                id.clone(),
                Session {
                    status,
                    task: tokio::spawn(std::future::pending::<()>()),
                    last_poll: Instant::now(),
                    deadline: Instant::now() + PAIR_TTL,
                },
            );
        };
        insert(Status::Waiting { remaining_ms: 0 });
        assert_eq!(
            serde_json::to_value(poll(&id)).unwrap(),
            serde_json::json!({"state":"waiting","remainingMs":300000})
        );
        cancel("unrelated").await;
        tokio::time::advance(Duration::from_secs(60)).await;
        assert!(matches!(poll(&id), Status::Waiting { .. }));
        tokio::time::advance(Duration::from_secs(60)).await;
        assert!(is_followed(&id));
        SESSIONS.lock().unwrap().get_mut(&id).unwrap().status = Status::Bound {
            user_openid: "recipient".into(),
        };
        assert_eq!(
            serde_json::to_value(poll(&id)).unwrap(),
            serde_json::json!({"state":"bound","userOpenid":"recipient"})
        );
        assert_eq!(poll(&id), Status::Expired);
        insert(Status::Connecting);
        cancel(&id).await;
        assert_eq!(poll(&id), Status::Expired);
        insert(Status::Waiting { remaining_ms: 0 });
        tokio::time::advance(POLL_TTL).await;
        assert!(!is_followed(&id));
        tokio::time::advance(PAIR_TTL - POLL_TTL).await;
        assert_eq!(poll(&id), Status::Expired);
        let digits = code();
        assert!(digits.len() == 8 && digits.bytes().all(|n| n.is_ascii_digit()));
    }
}

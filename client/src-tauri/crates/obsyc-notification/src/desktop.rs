//! Only a desktop host can mint a permit. Wire configs never carry one.
use super::submission::{interrupted, Deadline, Failure, Progress};
use super::{DeliveryCode, DeliveryPhase, NotificationConfig};
use std::sync::{Mutex, OnceLock};
use std::{sync::mpsc, time::Duration};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Permit {
    Test,
    Automatic(u64),
}

#[derive(Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub enum Capability {
    Unsupported,
    Unregistered,
    Pending,
    Denied,
    Unavailable,
    Ready,
}

pub trait Desktop: Sync + Send {
    fn capability(&self) -> Capability;
    fn register(&self) -> Result<(), &'static str>;
    fn save(&self, enabled: bool) -> Result<(), &'static str>;
    fn show(
        &self,
        title: &str,
        body: &str,
        manual: bool,
        authorize: &mut dyn FnMut() -> bool,
    ) -> Outcome;
}
pub enum Outcome {
    Revoked,
    Accepted,
    Unconfirmed,
    Unavailable,
}

#[derive(Default)]
struct Consent {
    enabled: bool,
    revision: u64,
    last: Option<Capability>,
    request: u64,
}
static HOST: OnceLock<Box<dyn Desktop>> = OnceLock::new();
static CONSENT: Mutex<Consent> = Mutex::new(Consent {
    enabled: false,
    revision: 0,
    last: None,
    request: 0,
});
pub fn install(host: impl Desktop + 'static, enabled: bool) {
    let mut state = CONSENT.lock().unwrap();
    if HOST.set(Box::new(host)).is_ok() {
        state.enabled = enabled;
        drop(state);
        if enabled {
            refresh();
        }
    }
}
impl Consent {
    fn observe(&mut self, capability: Capability) -> Option<Permit> {
        if self.last.replace(capability) != Some(capability) {
            self.revision += 1;
        }
        (self.enabled && capability == Capability::Ready)
            .then_some(Permit::Automatic(self.revision))
    }
    fn change(&mut self, enabled: bool) {
        if self.enabled != enabled {
            self.enabled = enabled;
            self.revision += 1;
        }
    }
}
// A stuck Windows call occupies at most one worker. Never let Show starve status queries.
type Work = Box<dyn FnOnce() + Send>;
fn enqueue(
    queue: &'static OnceLock<mpsc::SyncSender<Work>>,
    work: Work,
) -> Result<(), &'static str> {
    queue
        .get_or_init(|| {
            let (tx, rx) = mpsc::sync_channel::<Work>(4);
            std::thread::spawn(move || {
                for job in rx {
                    job()
                }
            });
            tx
        })
        .try_send(work)
        .map_err(|_| "Desktop busy")
}
static CONTROL: OnceLock<mpsc::SyncSender<Work>> = OnceLock::new();
static SHOW: OnceLock<mpsc::SyncSender<Work>> = OnceLock::new();

pub fn settings(change: Option<bool>, test: bool) -> Result<(bool, Capability), &'static str> {
    let Some(host) = HOST.get() else {
        return Ok((false, Capability::Unsupported));
    };
    let (tx, rx) = mpsc::sync_channel(1);
    let wait = Duration::from_millis(if test || change.is_some() { 2000 } else { 250 });
    let until = std::time::Instant::now() + wait;
    let request = {
        let mut state = CONSENT.lock().unwrap();
        if change.is_some() {
            state.request += 1;
        }
        if change == Some(false) {
            state.change(false);
        }
        state.request
    };
    enqueue(
        &CONTROL,
        Box::new(move || {
            let result = (|| {
                if std::time::Instant::now() >= until {
                    return Err("Desktop busy");
                }
                if test || change == Some(true) {
                    host.register()?;
                }
                let capability = host.capability();
                if std::time::Instant::now() >= until {
                    return Err("Desktop busy");
                }
                if let Some(enabled) = change {
                    if !enabled || matches!(capability, Capability::Ready | Capability::Pending) {
                        if CONSENT.lock().unwrap().request != request {
                            return Err("Desktop setting changed");
                        }
                        host.save(enabled)?;
                        let mut state = CONSENT.lock().unwrap();
                        if enabled
                            && (state.request != request || std::time::Instant::now() >= until)
                        {
                            drop(state);
                            host.save(false)?;
                            return Err("Desktop setting changed");
                        }
                        state.change(enabled);
                    }
                }
                let mut state = CONSENT.lock().unwrap();
                state.observe(capability);
                Ok((state.enabled, capability))
            })();
            let _ = tx.send(result);
        }),
    )?;
    rx.recv_timeout(wait).map_err(|_| "Desktop busy")?
}
fn target(permit: Permit) -> NotificationConfig {
    let mut config: NotificationConfig =
        serde_json::from_value(serde_json::json!({"type":"systemNotification","id":"desktop"}))
            .unwrap();
    config.desktop = Some(permit);
    config
}
pub fn sample() -> NotificationConfig {
    target(Permit::Test)
}
pub fn refresh_enabled() {
    if CONSENT.lock().unwrap().enabled {
        let _ = settings(None, false);
    }
}

fn refresh() {
    let Some(host) = HOST.get() else { return };
    let _ = enqueue(
        &CONTROL,
        Box::new(move || {
            let capability = host.capability();
            CONSENT.lock().unwrap().observe(capability);
        }),
    );
}

// Plan capture and resolution run on async executors. Use the last observed
// grant here; the SHOW worker must still recheck it immediately before Show.
pub fn automatic() -> Option<NotificationConfig> {
    let state = CONSENT.lock().unwrap();
    if !state.enabled {
        return None;
    }
    if state.last != Some(Capability::Ready) {
        drop(state);
        refresh();
        return None;
    }
    let revision = state.revision;
    drop(state);
    Some(target(Permit::Automatic(revision)))
}
pub fn current(config: &NotificationConfig) -> bool {
    automatic().is_some_and(|next| next.desktop == config.desktop)
}
fn expired() -> Failure {
    (DeliveryCode::Deadline, "本机通知投递超时".into())
}

fn before_show(end: Deadline, show: impl FnOnce() -> Outcome) -> Result<Outcome, Failure> {
    if Deadline::now() >= end {
        return Err(expired());
    }
    let result = show();
    if matches!(result, Outcome::Revoked) && Deadline::now() >= end {
        return Err(expired());
    }
    Ok(result)
}

pub(super) async fn send(
    permit: Permit,
    title: &str,
    body: &str,
    manual: bool,
    deadline: Deadline,
    progress: &Progress,
) -> Result<(), Failure> {
    let unavailable = || (DeliveryCode::DesktopUnavailable, "本机通知暂不可用".into());
    let host = HOST.get().ok_or_else(unavailable)?;
    let end = deadline.min(Deadline::now() + Duration::from_secs(5));
    let (title, body) = (title.to_owned(), body.to_owned());
    let (tx, rx) = tokio::sync::oneshot::channel();
    let pending = progress.clone();
    progress
        .lock()
        .unwrap()
        .prepare(1, 1, DeliveryPhase::Connect);
    enqueue(
        &SHOW,
        Box::new(move || {
            if tx.is_closed() {
                return;
            }
            let mut authorize = || {
                let cap = host.capability();
                let mut state = CONSENT.lock().unwrap();
                let allowed = state.observe(cap);
                let valid = if manual {
                    permit == Permit::Test && matches!(cap, Capability::Ready | Capability::Pending)
                } else {
                    allowed == Some(permit)
                };
                valid
                    && pending
                        .lock()
                        .unwrap()
                        .begin_send(end, || !tx.is_closed())
                        .is_ok()
            };
            let result = before_show(end, || host.show(&title, &body, manual, &mut authorize));
            let _ = tx.send(result);
        }),
    )
    .map_err(|_| unavailable())?;
    match tokio::time::timeout_at(end, rx)
        .await
        .map_err(|_| expired())?
        .map_err(|_| unavailable())??
    {
        Outcome::Accepted => {
            progress.lock().unwrap().accept();
            Ok(())
        }
        Outcome::Revoked => Err(interrupted()),
        Outcome::Unconfirmed => Err((
            DeliveryCode::DesktopUnconfirmed,
            "本机通知受理结果未知".into(),
        )),
        Outcome::Unavailable => Err(unavailable()),
    }
}

#[test]
fn expired_queue_entry_never_calls_show_and_reports_deadline() {
    let result = before_show(Deadline::now(), || panic!("expired entry reached Show"));
    let mut progress = super::submission::DeliveryProgress::default();
    progress.prepare(1, 1, DeliveryPhase::Connect);
    progress.finish(result.map(|_| ()));
    let receipt = progress.snapshot("desktop", "systemNotification", false);
    assert!(matches!(
        receipt.status,
        super::DeliveryStatus::NotAttempted
    ));
    assert!(matches!(
        receipt.safe_error_code,
        Some(DeliveryCode::Deadline)
    ));
}

use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

pub(crate) struct Lifecycle {
    requests: Mutex<Requests>,
    transition: Arc<Mutex<()>>,
}

struct Requests {
    latest: u64,
    exiting: bool,
}

impl Lifecycle {
    pub(crate) fn new() -> Self {
        Self {
            requests: Mutex::new(Requests {
                latest: 0,
                exiting: false,
            }),
            transition: Arc::new(Mutex::new(())),
        }
    }

    /// Publish consent and its sequence together, without waiting for an SDK transition.
    pub(crate) fn request(&self, publish: impl FnOnce()) -> Option<u64> {
        let mut requests = self.requests.lock().unwrap();
        if requests.exiting {
            return None;
        }
        publish();
        requests.latest += 1;
        Some(requests.latest)
    }

    pub(crate) fn reconcile<C>(
        &self,
        sequence: u64,
        desired_config: impl FnOnce() -> Option<C>,
        is_active: impl FnOnce() -> bool,
        apply: impl FnOnce(Option<C>),
    ) {
        let _transition = self
            .transition
            .lock()
            .unwrap_or_else(|err| err.into_inner());
        let config = {
            let requests = self.requests.lock().unwrap();
            if requests.exiting || requests.latest != sequence {
                return;
            }
            desired_config()
        };
        if config.is_some() != is_active() {
            apply(config);
        }
    }

    pub(crate) fn exit(&self, timeout: Duration, finish: impl FnOnce() + Send + 'static) {
        let started = Instant::now();
        {
            let mut requests = self.requests.lock().unwrap();
            if requests.exiting {
                return;
            }
            // Invalidate queued requests before handing off to the shutdown thread.
            requests.exiting = true;
        }

        // A settings change may already be dropping the Sentry transport. Include
        // that wait in the same budget and never join the worker after a timeout.
        let transition = Arc::clone(&self.transition);
        let (done, completion) = mpsc::channel();
        if let Err(err) = thread::Builder::new()
            .name("telemetry-shutdown".into())
            .spawn(move || {
                let _transition = transition.lock().unwrap_or_else(|err| err.into_inner());
                finish();
                let _ = done.send(());
            })
        {
            log::warn!("[telemetry] 无法启动退出收尾线程: {err}");
            return;
        }
        match completion.recv_timeout(timeout.saturating_sub(started.elapsed())) {
            Ok(()) => {}
            Err(mpsc::RecvTimeoutError::Timeout) => {
                log::warn!("[telemetry] 退出收尾超过 {timeout:?}，不再等待");
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                log::warn!("[telemetry] 退出收尾线程异常结束");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    const TIMEOUT: Duration = Duration::from_secs(5);
    const EXIT_BUDGET: Duration = Duration::from_millis(50);

    #[test]
    fn latest_request_wins_when_workers_run_out_of_order() {
        let lifecycle = Lifecycle::new();
        let desired = Cell::new(None);
        let active = Cell::new(None);
        let first = lifecycle.request(|| desired.set(Some("old"))).unwrap();
        let second = lifecycle.request(|| desired.set(None)).unwrap();
        let latest = lifecycle.request(|| desired.set(Some("latest"))).unwrap();

        lifecycle.reconcile(
            latest,
            || desired.get(),
            || active.get().is_some(),
            |config| active.set(config),
        );
        for stale in [first, second] {
            lifecycle.reconcile::<&str>(
                stale,
                || panic!("stale request read config"),
                || active.get().is_some(),
                |_| panic!("stale request applied"),
            );
        }
        assert_eq!(active.get(), Some("latest"));
    }

    #[test]
    fn skips_redundant_start_and_stop() {
        let lifecycle = Lifecycle::new();
        let off = lifecycle.request(|| {}).unwrap();
        let on = lifecycle.request(|| {}).unwrap();
        lifecycle.reconcile(off, || None::<()>, || true, |_| panic!("intermediate stop"));
        lifecycle.reconcile(on, || Some(()), || true, |_| panic!("duplicate start"));

        let off = lifecycle.request(|| {}).unwrap();
        lifecycle.reconcile(off, || None::<()>, || false, |_| panic!("duplicate stop"));
    }

    #[test]
    fn publishes_new_consent_during_an_in_flight_transition() {
        let lifecycle = Lifecycle::new();
        let active = Mutex::new(false);
        let first = lifecycle.request(|| {}).unwrap();
        let (started, wait_for_start) = mpsc::channel();
        let (resume, wait_for_resume) = mpsc::channel();

        thread::scope(|scope| {
            let active = &active;
            let lifecycle = &lifecycle;
            let worker = scope.spawn(move || {
                lifecycle.reconcile(
                    first,
                    || Some(()),
                    || false,
                    |_| {
                        started.send(()).unwrap();
                        wait_for_resume.recv_timeout(TIMEOUT).unwrap();
                        *active.lock().unwrap() = true;
                    },
                );
            });
            wait_for_start.recv().unwrap();
            let desired = Cell::new(Some(()));
            let latest = lifecycle.request(|| desired.set(None)).unwrap();
            assert_eq!(desired.get(), None);
            resume.send(()).unwrap();
            worker.join().unwrap();

            lifecycle.reconcile(
                latest,
                || desired.get(),
                || *active.lock().unwrap(),
                |config| {
                    *active.lock().unwrap() = config.is_some();
                },
            );
        });
        assert!(!*active.lock().unwrap());
    }

    #[test]
    fn exit_waits_for_normal_shutdown_off_the_calling_thread() {
        let lifecycle = Lifecycle::new();
        let (finished, result) = mpsc::channel();
        lifecycle.exit(TIMEOUT, move || {
            finished.send(thread::current().id()).unwrap();
        });
        assert_ne!(result.try_recv().unwrap(), thread::current().id());
    }

    #[test]
    fn exit_does_not_wait_indefinitely_or_start_a_second_shutdown() {
        let lifecycle = Lifecycle::new();
        let (resume, blocked) = mpsc::channel();
        let (finished, result) = mpsc::channel();
        lifecycle.exit(EXIT_BUDGET, move || {
            let _ = finished.send(blocked.recv_timeout(TIMEOUT));
        });

        // Simulate a second exit notification while the transport is still stuck.
        let (duplicate, repeated) = mpsc::channel();
        lifecycle.exit(EXIT_BUDGET, move || duplicate.send(()).unwrap());
        let _ = resume.send(());
        assert_eq!(result.recv_timeout(TIMEOUT), Ok(Ok(())));
        assert_eq!(repeated.try_recv(), Err(mpsc::TryRecvError::Disconnected));
    }

    #[test]
    fn exit_times_out_without_overtaking_an_active_transition_or_accepting_new_requests() {
        let lifecycle = Lifecycle::new();
        let first = lifecycle.request(|| {}).unwrap();
        let (started, wait_for_start) = mpsc::channel();
        let (resume, wait_for_resume) = mpsc::channel();
        let (transitions, order) = mpsc::channel();

        thread::scope(|scope| {
            let lifecycle = &lifecycle;
            let init = transitions.clone();
            scope.spawn(move || {
                lifecycle.reconcile(
                    first,
                    || Some(()),
                    || false,
                    |_| {
                        started.send(()).unwrap();
                        wait_for_resume.recv_timeout(TIMEOUT).unwrap();
                        init.send("init").unwrap();
                    },
                );
            });
            wait_for_start.recv_timeout(TIMEOUT).unwrap();
            let queued = lifecycle.request(|| {}).unwrap();
            lifecycle.exit(EXIT_BUDGET, move || transitions.send("exit").unwrap());
            assert_eq!(order.try_recv(), Err(mpsc::TryRecvError::Empty));
            assert_eq!(lifecycle.request(|| panic!("published during exit")), None);
            resume.send(()).unwrap();
            lifecycle.reconcile::<()>(
                queued,
                || panic!("read config during exit"),
                || false,
                |_| panic!("started after exit"),
            );
        });
        assert_eq!(order.recv_timeout(TIMEOUT).unwrap(), "init");
        assert_eq!(order.recv_timeout(TIMEOUT).unwrap(), "exit");
    }
}

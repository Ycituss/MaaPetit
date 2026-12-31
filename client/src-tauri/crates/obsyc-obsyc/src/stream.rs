use std::{
    collections::HashMap,
    time::{Duration, Instant},
};
use tokio::task::JoinHandle;

pub(crate) const TTL: Duration = Duration::from_secs(30);
const MIN_INTERVAL: Duration = Duration::from_millis(100);

struct Subscriber {
    interval: Duration,
    updated: Instant,
}

pub(crate) struct Stream {
    subscribers: HashMap<String, Subscriber>,
    worker: JoinHandle<()>,
}

impl Drop for Stream {
    fn drop(&mut self) {
        self.worker.abort();
    }
}

impl Stream {
    pub(crate) fn interval(&mut self, now: Instant) -> Option<Duration> {
        self.subscribers
            .retain(|_, sub| now.duration_since(sub.updated) < TTL);
        self.subscribers.values().map(|sub| sub.interval).min()
    }
}

impl Stream {
    pub(crate) fn new(worker: JoinHandle<()>) -> Self {
        Self {
            subscribers: HashMap::new(),
            worker,
        }
    }

    pub(crate) fn renew(&mut self, id: String, interval: Duration, now: Instant) {
        self.subscribers.insert(
            id,
            Subscriber {
                interval: interval.max(MIN_INTERVAL),
                updated: now,
            },
        );
    }

    pub(crate) fn unsubscribe(&mut self, id: &str) -> bool {
        self.subscribers.remove(id);
        self.subscribers.is_empty()
    }

    pub(crate) fn owns(&self, id: tokio::task::Id) -> bool {
        self.worker.id() == id
    }
}

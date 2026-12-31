//! One owner per desktop request. A late callback leaves the result for the
//! timeout path. Finishing early drops the sender and wakes the waiting task.
use std::collections::{hash_map::Entry, HashMap};
use std::sync::Mutex;
use std::time::Duration;
use tokio::sync::oneshot;
use tokio::time::{timeout_at, Instant};
use uuid::Uuid;

#[derive(Debug, PartialEq, Eq)]
pub(super) enum Rejected {
    Busy,
    Full,
    Unavailable,
    EmitFailed,
}

struct Pending<T> {
    value: T,
    deadline: Instant,
    _cancel_on_drop: oneshot::Sender<()>,
}

pub(super) struct PendingTable<T> {
    entries: Mutex<HashMap<String, Pending<T>>>,
    capacity: usize,
    ttl: Duration,
}

#[must_use = "each admitted request needs a timeout handler"]
pub(super) struct Timeout<'a, T> {
    table: &'a PendingTable<T>,
    id: String,
    deadline: Instant,
    done: oneshot::Receiver<()>,
}

impl<T> Timeout<'_, T> {
    pub(super) async fn wait(self) -> Option<T> {
        if timeout_at(self.deadline, self.done).await.is_ok() {
            return None;
        }
        self.table.claim(&self.id, Owner::Timeout)
    }
}

enum Owner {
    Completion,
    Timeout,
}

pub(super) enum Update<R> {
    Keep(R),
    Cancel(R),
}

impl<T> PendingTable<T> {
    pub(super) fn new(capacity: usize, ttl: Duration) -> Self {
        Self {
            entries: Mutex::new(HashMap::new()),
            capacity,
            ttl,
        }
    }

    /// Reserve before dispatch so the desktop can respond synchronously. The
    /// caller waits on the returned deadline to handle its own timeout message.
    pub(super) fn enqueue(
        &self,
        value: T,
        conflicts: impl Fn(&T) -> bool,
        emit: impl FnOnce(String) -> bool,
    ) -> Result<Timeout<'_, T>, Rejected> {
        let id = Uuid::new_v4().simple().to_string();
        let (cancel, done) = oneshot::channel();
        let deadline = {
            let mut entries = self.entries.lock().map_err(|_| Rejected::Unavailable)?;
            let now = Instant::now();
            if entries
                .values()
                .any(|p| p.deadline > now && conflicts(&p.value))
            {
                return Err(Rejected::Busy);
            }
            if entries.len() >= self.capacity {
                return Err(Rejected::Full);
            }
            let Entry::Vacant(slot) = entries.entry(id.clone()) else {
                return Err(Rejected::Unavailable);
            };
            let deadline = now + self.ttl;
            slot.insert(Pending {
                value,
                deadline,
                _cancel_on_drop: cancel,
            });
            deadline
        };

        if !emit(id.clone()) {
            let mut entries = self.entries.lock().map_err(|_| Rejected::Unavailable)?;
            if entries.remove(&id).is_some() {
                return Err(Rejected::EmitFailed);
            }
            // A synchronous result has already taken responsibility.
        }
        Ok(Timeout {
            table: self,
            id,
            deadline,
            done,
        })
    }

    pub(super) fn complete(&self, id: &str) -> Option<T> {
        self.claim(id, Owner::Completion)
    }

    fn claim(&self, id: &str, owner: Owner) -> Option<T> {
        let mut entries = self.entries.lock().ok()?;
        let expired = Instant::now() >= entries.get(id)?.deadline;
        if expired != matches!(owner, Owner::Timeout) {
            return None;
        }
        entries.remove(id).map(|p| p.value)
    }

    /// The closure is synchronous and holds the table lock. Copy the data
    /// needed for slow checks first, then apply the result in a second visit.
    pub(super) fn update_live<R>(
        &self,
        id: &str,
        change: impl FnOnce(&mut T) -> Update<R>,
    ) -> Option<R> {
        let mut entries = self.entries.lock().ok()?;
        let pending = entries.get_mut(id)?;
        if Instant::now() >= pending.deadline {
            return None;
        }
        match change(&mut pending.value) {
            Update::Keep(result) => Some(result),
            Update::Cancel(result) => {
                entries.remove(id);
                Some(result)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures_util::FutureExt;

    #[tokio::test(start_paused = true)]
    async fn synchronous_completion_owns_the_receipt_even_if_emit_reports_failure() {
        let table = PendingTable::new(1, Duration::from_secs(10));
        let timeout = table
            .enqueue(
                7,
                |_| false,
                |id| {
                    assert_eq!(table.complete(&id), Some(7));
                    assert_eq!(table.complete(&id), None);
                    false
                },
            )
            .unwrap();
        assert_eq!(timeout.wait().now_or_never(), Some(None));
    }

    #[tokio::test(start_paused = true)]
    async fn failed_emit_releases_slot_without_scheduling_a_timeout() {
        let table = PendingTable::new(1, Duration::from_secs(1));
        let failed = table.enqueue(1, |_| false, |_| false);
        assert!(matches!(failed, Err(Rejected::EmitFailed)));
        let next = table.enqueue(2, |_| false, |_| true).unwrap();
        tokio::time::advance(Duration::from_secs(1)).await;
        assert_eq!(next.wait().now_or_never(), Some(Some(2)));
    }

    #[tokio::test(start_paused = true)]
    async fn competing_callbacks_cannot_both_complete_a_request() {
        let table = PendingTable::new(1, Duration::from_secs(60));
        let mut id = String::new();
        let timeout = table
            .enqueue(
                7,
                |_| false,
                |request| {
                    id = request;
                    true
                },
            )
            .unwrap();
        let runtime = tokio::runtime::Handle::current();
        let gate = std::sync::Barrier::new(2);
        let (a, b) = std::thread::scope(|scope| {
            let a = scope.spawn(|| {
                let _context = runtime.enter();
                gate.wait();
                table.complete(&id)
            });
            gate.wait();
            let b = table.complete(&id);
            (a.join().unwrap(), b)
        });
        assert_eq!([a, b].into_iter().flatten().collect::<Vec<_>>(), [7]);
        assert_eq!(timeout.wait().now_or_never(), Some(None));
    }
}

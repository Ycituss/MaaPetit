//! A read never opens the vault, clears pairing or changes an authorization.
use super::{random, ActiveBinding, Result};
use serde_json::{json, Value};
use std::sync::{Mutex, OnceLock};

type Listener = Box<dyn Fn(Value) + Send + Sync>;
static LISTENER: OnceLock<Listener> = OnceLock::new();
static VIEW: Mutex<Option<View>> = Mutex::new(None);

struct View {
    host: String,
    version: u64,
    binding: Value,
    error: Option<super::Fault>,
}

impl View {
    fn wire(&self) -> Value {
        json!({
            "host": self.host,
            "version": self.version,
            "binding": self.binding,
            "errorCode": self.error,
            "error": self.error.map(super::Fault::hint)
        })
    }
}

pub fn observe<F: Fn(Value) + Send + Sync + 'static>(make_listener: impl FnOnce() -> F) {
    LISTENER.get_or_init(|| Box::new(make_listener()));
}

fn access(f: impl FnOnce(&mut View)) -> Result<Value> {
    let mut view = VIEW.lock().map_err(|_| super::Fault::Changed)?;
    if view.is_none() {
        *view = Some(View {
            host: random()?,
            version: 0,
            binding: Value::Null,
            error: None,
        });
    }
    let state = view.as_mut().ok_or(super::Fault::Changed)?;
    f(state);
    Ok(state.wire())
}

pub fn snapshot() -> Result<Value> {
    access(|_| {})
}

pub(super) fn record(active: Option<&ActiveBinding>, error: Option<super::Fault>) -> Option<Value> {
    access(|view| {
        view.version += 1;
        view.binding = active.map_or(
            Value::Null,
            |a| json!({"id":a.id,"automatic":a.automatic,"recipient":a.recipient}),
        );
        view.error = error;
    })
    .ok()
}

pub(super) fn publish(value: Value) {
    if let Some(listener) = LISTENER.get() {
        listener(value);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_do_not_advance_or_recover_a_paused_session() {
        let paused = record(None, Some(super::super::Fault::Revoked)).unwrap();
        assert_eq!(paused["errorCode"], "revoked");
        assert_eq!(paused["error"], super::super::Fault::Revoked.hint());
        assert_eq!(snapshot().unwrap(), paused);
        let cleared = record(None, None).unwrap();
        assert_eq!(paused["host"], cleared["host"]);
        assert!(paused["version"].as_u64().unwrap() < cleared["version"].as_u64().unwrap());
        assert_eq!(cleared, snapshot().unwrap());
        assert!(cleared["binding"].is_null());
    }
}

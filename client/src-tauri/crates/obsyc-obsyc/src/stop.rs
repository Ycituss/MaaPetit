pub const EXPLORATION_INSTANCE_ID: &str = "obsyc-exploration";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum StopReason {
    #[default]
    User,
    /// Temporary release for settings, daily work or an update.
    ExplorationRestart,
    PreparationFailed,
    PreparationCancelled,
    #[serde(skip)]
    Expired,
    #[serde(skip)]
    Exit,
}

/// The first accepted stop belongs to this run, even after the instance is reused.
#[derive(Default, Clone)]
pub struct StopSignal(std::sync::Arc<std::sync::OnceLock<StopReason>>);

impl StopSignal {
    pub(crate) fn set(&self, reason: StopReason) {
        let _ = self.0.set(reason);
    }

    pub fn reason(&self) -> Option<StopReason> {
        self.0.get().copied()
    }

    pub(crate) fn exit_requested(&self) -> bool {
        self.reason() == Some(StopReason::Exit)
    }

    pub fn requested(&self) -> bool {
        self.reason().is_some()
    }
}

#[cfg(test)]
mod stop_tests {
    use super::*;
    #[test]
    fn old_observers_cannot_consume_the_next_stop() {
        let first = StopSignal::default();
        let observer = first.clone();
        first.set(crate::StopReason::User);
        let second = StopSignal::default();
        assert!(!second.requested());
        first.set(crate::StopReason::User);
        assert!(observer.requested());
        second.set(crate::StopReason::User);
        assert!(second.requested());
    }
}

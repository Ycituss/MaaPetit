use std::sync::OnceLock;

pub(crate) struct HardwareInfo {
    pub(crate) cpu: String,
    pub(crate) cpu_cores: u32,
    pub(crate) memory_total_mb: u64,
    pub(crate) gpu: String,
    pub(crate) os: String,
}

static HARDWARE_INFO: OnceLock<HardwareInfo> = OnceLock::new();

pub(crate) fn cached_hardware(collect: impl FnOnce() -> HardwareInfo) -> &'static HardwareInfo {
    HARDWARE_INFO.get_or_init(collect)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::thread;

    #[test]
    fn collects_hardware_once_across_threads() {
        let collections = AtomicUsize::new(0);
        let collect = || {
            collections.fetch_add(1, Ordering::Relaxed);
            HardwareInfo {
                cpu: "test CPU".into(),
                cpu_cores: 8,
                memory_total_mb: 8192,
                gpu: "test GPU".into(),
                os: "test OS".into(),
            }
        };
        let (first, second) = thread::scope(|scope| {
            let other = scope.spawn(|| cached_hardware(collect));
            (cached_hardware(collect), other.join().unwrap())
        });

        assert_eq!(collections.load(Ordering::Relaxed), 1);
        assert!(std::ptr::eq(first, second));
        assert_eq!(
            (
                &*first.cpu,
                first.cpu_cores,
                first.memory_total_mb,
                &*first.gpu,
                &*first.os
            ),
            ("test CPU", 8, 8192, "test GPU", "test OS")
        );
    }
}

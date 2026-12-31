//! 无头守护进程日志器：同时输出到 `stderr` 与 `{data_dir}/debug/obsycd.log`。
//!
//! 仅依赖 `log` 与 `chrono`（均已在 workspace `Cargo.lock` 中），不引入额外日志框架依赖。

use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::sync::{Mutex, OnceLock};

/// 全局静态守护进程日志器实例（避免额外堆分配及 `log/std` 特性依赖）。
static LOGGER: OnceLock<DaemonLogger> = OnceLock::new();

/// 同时写入 `stderr` 与可选日志文件的 [`log::Log`] 实现。
struct DaemonLogger {
    /// 允许输出的最高日志级别。
    level: log::LevelFilter,
    /// 追加模式打开的日志文件；若磁盘目录不可写则退化为仅 `stderr` 输出。
    file: Option<Mutex<File>>,
}

impl DaemonLogger {
    /// 构造日志器；若无法创建或打开日志文件，会向 `stderr` 打印告警并退化为仅标准错误输出。
    fn new(log_path: &Path, level: log::LevelFilter) -> Self {
        let file = match open_log_file(log_path) {
            Ok(f) => Some(Mutex::new(f)),
            Err(err) => {
                eprintln!(
                    "obsycd: warning: failed to open log file {}: {err}",
                    log_path.display()
                );
                None
            }
        };
        Self { level, file }
    }

    /// 格式化并写入单条日志记录到目标流（供单元测试及 `log::Log` 复用）。
    fn write_record(&self, record: &log::Record<'_>, write_stderr: bool) {
        let timestamp = chrono::Local::now().format("%Y-%m-%d %H:%M:%S%.3f");
        let line = format!(
            "[{timestamp}][{}][{}] {}\n",
            record.level(),
            record.target(),
            record.args()
        );
        let bytes = line.as_bytes();

        if write_stderr {
            let stderr = std::io::stderr();
            let mut lock = stderr.lock();
            let _ = lock.write_all(bytes);
        }

        if let Some(file) = &self.file {
            let mut guard = file.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let _ = guard.write_all(bytes);
        }
    }
}

impl log::Log for DaemonLogger {
    fn enabled(&self, metadata: &log::Metadata<'_>) -> bool {
        metadata.level() <= self.level
    }

    fn log(&self, record: &log::Record<'_>) {
        if !self.enabled(record.metadata()) {
            return;
        }
        self.write_record(record, true);
    }

    fn flush(&self) {
        let _ = std::io::stderr().flush();
        if let Some(file) = &self.file {
            let mut guard = file.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let _ = guard.flush();
        }
    }
}

/// 确保父目录存在并以追加模式打开日志文件。
fn open_log_file(log_path: &Path) -> std::io::Result<File> {
    if let Some(parent) = log_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    OpenOptions::new().create(true).append(true).open(log_path)
}

/// 安装全局守护进程日志器；仅首次调用生效。
pub fn init(log_path: &Path, level: log::LevelFilter) {
    let logger = DaemonLogger::new(log_path, level);
    if LOGGER.set(logger).is_err() {
        eprintln!("obsycd: warning: logger already initialized");
        return;
    }
    if let Some(installed) = LOGGER.get() {
        match log::set_logger(installed) {
            Ok(()) => log::set_max_level(level),
            Err(err) => {
                eprintln!("obsycd: warning: failed to install logger: {err}");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use log::Log;

    #[test]
    fn daemon_logger_creates_parent_dir_and_appends_formatted_lines() {
        let unique = format!(
            "obsycd-logger-test-{}-{}",
            std::process::id(),
            chrono::Local::now().timestamp_nanos_opt().unwrap_or_default()
        );
        let root = std::env::temp_dir().join(unique);
        let log_path = root.join("debug").join("obsycd.log");

        let logger = DaemonLogger::new(&log_path, log::LevelFilter::Info);
        assert!(logger.enabled(&log::Metadata::builder().level(log::Level::Info).build()));
        assert!(!logger.enabled(&log::Metadata::builder().level(log::Level::Debug).build()));

        logger.write_record(
            &log::Record::builder()
                .args(format_args!("daemon started on port {}", 19876))
                .level(log::Level::Info)
                .target("obsycd")
                .build(),
            false,
        );
        logger.flush();

        let contents = fs::read_to_string(&log_path).expect("log file should be readable");
        assert!(contents.contains("[INFO][obsycd] daemon started on port 19876"));

        let _ = fs::remove_dir_all(&root);
    }
}

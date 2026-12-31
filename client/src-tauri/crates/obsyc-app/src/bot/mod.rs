//! Inbound Bot command gateway.
//!
//! Responsibilities are split so automatic notifications and Bot commands can
//! evolve independently:
//! - `qq` / `weixin`: inbound transport, authentication and dispatch
//! - `command`: command parsing, permissions and menu/status text
//! - `start` / `stats`: request ownership, timeout and delayed results
//! - `channel`: binding validation and shared reply delivery
//!
//! 维护说明、前后端契约和新增功能步骤见同目录 `README.MD`。

use std::sync::Arc;

pub mod auth;
pub mod channel;
pub mod command;
pub mod i18n;
mod pending;
pub mod start;
pub mod stats;
pub mod qq;
pub mod seen;
pub mod weixin;

/// Callback used to ask the desktop UI to switch to an instance and start it.
/// Parameters: instance id, request id. Returns whether the event was emitted.
pub type StartNotifier = Arc<dyn Fn(String, String) -> bool + Send + Sync>;

/// Callback asking the desktop UI to produce a fishing report.
/// Parameters: kind ("progress"/"summary"), request id. Returns whether the event was emitted.
pub type StatNotifier = Arc<dyn Fn(&'static str, String) -> bool + Send + Sync>;

pub use qq::run as run_qq;
pub use start::{claim_start_request, complete_start, validate_start_request};
pub use stats::complete_stats;
pub use weixin::run as run_weixin;

/// Record one sanitized gateway diagnostic through the standard application log.
///
/// Only command categories and safe diagnostics are passed here. Newlines and
/// control characters are sanitized so one event cannot forge extra log lines.
pub(crate) fn note(line: &str) {
    let safe = line
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .take(500)
        .collect::<String>();
    log::info!("QQ command gateway: {safe}");
}

//! Telemetry lifecycle, task evidence and diagnostic uploads.
mod diagnostic_images;
mod diagnostic_upload;
mod task_diagnostics;
mod telemetry;

use serde::{Deserialize, Serialize};

pub use diagnostic_images::{game_areas, uid_cover_bounds, uid_mask_bounds};
pub use telemetry::{
    begin_posting, capture_library_load_failure, init_at_startup, on_app_exit, on_node_event,
    on_run_cancelled, on_run_failed, on_run_finished, on_run_start, on_run_start_failed,
    on_task_finished, on_task_start, set_integrity_tags, telemetry_init, telemetry_set_enabled,
    PostingGuard, TaskMeta, TelemetryInitConfig, TELEMETRY_EXIT_TIMEOUT,
};

/// 当前 controller 描述（前端传入，仅用于遥测埋点）
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ControllerInfo {
    /// interface 中的 controller 名，如 `Win32-Front`
    #[serde(default)]
    pub name: Option<String>,
    /// controller 类型，如 `Win32`/`Adb`
    #[serde(default, rename = "type")]
    pub type_name: Option<String>,
}

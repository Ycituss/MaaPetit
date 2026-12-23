//! Host integration and lifecycle for desktop and daemon.
mod commands;
pub mod benchmark;
pub mod directml;
pub mod integrity;
pub mod single_instance;

pub use commands::file_ops::{
    check_exe_path, cleanup_expired_logs, clear_log_files, export_island_report, export_logs, get_cwd,
    get_data_dir, feedback, get_exe_dir, local_file_exists, read_local_file, read_local_file_base64,
    resolve_local_file_path, set_executable, ExportClientContext,
};
pub use commands::storage_cleanup::{
    cleanup_cache_artifacts, clear_unused_webview2_runtime, enforce_log_size_budgets_at,
    get_storage_usage, run_pre_window_cleanup, trim_log_budgets, CacheCleanupResult, CleanupStats,
    StorageUsageReport,
};
#[cfg(windows)]
pub use commands::storage_cleanup::{set_webview_data_dir, webview_data_dir};
#[cfg(windows)]
pub use commands::system::migrate_legacy_autostart;
pub use commands::system::{
    autostart_disable, autostart_enable, autostart_is_enabled, cleanup_core_before_exit, get_arch,
    get_os, get_replace_pid, get_start_instance, get_system_info_with_runtime,
    get_webview2_dir, has_quit_after_run_flag, init_cli, maybe_run_maintenance_cli, is_autostart, is_elevated,
    is_workstation_locked, set_mouse_hotkeys,
    MouseHotkeyBinding,
};
pub use commands::types::{SystemInfo, WebView2DirInfo};
pub use commands::process::{get_process_path_from_hwnd, run_action, run_and_wait, run_pretask};

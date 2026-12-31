//! ObsycFramework runtime, agents, callbacks and task lifecycle.

mod submitted;
pub use submitted::{BuiltinTask, SubmittedJobs};
mod agent;
mod harvest_events;
pub mod island_trace;
#[cfg(feature = "island-replay")]
pub use harvest_events::Replay;
mod no_catch;
mod tree_count;
pub use tree_count::TreeCount;
pub use no_catch::{FishingScene, NoCatch};
mod commands;
mod events;
mod stop;
pub use stop::{StopReason, StopSignal, EXPLORATION_INSTANCE_ID};
mod mxu_actions;
mod pipeline_guard;
mod screenshot_service;
mod session;
mod stream;
pub use mxu_actions::{
    MXU_KILLPROC_ACTION, MXU_LAUNCH_ACTION, MXU_POWER_ACTION, MXU_WEBHOOK_ACTION,
    PRIVILEGED_MXU_ACTIONS, PRIVILEGED_MXU_ENTRIES,
};
pub use pipeline_guard::{
    collect_privileged_nodes_from_interface, is_privileged_builtin_action,
    is_privileged_custom_action, is_privileged_mxu_entry, validate_web_pipeline_override,
    validate_web_task, InstancePrivilegedSnapshot, WebPipelineError, PRIVILEGED_BUILTIN_ACTIONS,
};
pub use screenshot_service::{screenshot_subscribe, screenshot_unsubscribe};

pub use commands::discovery::{AdbDevice, GamescopeInstance, Win32Window};
pub use commands::library_diagnostics::FailureNotice;
pub use commands::library_path::obsyc_library_filename;
#[cfg(windows)]
pub use commands::obsyc_agent::child_process_job;
pub use commands::obsyc_agent::{
    resolve_agent_exec_path, stop_agent, terminate_agent_processes,
};
pub use commands::obsyc_core::{
    is_radiant_stopped,
    radiant_target,
    check_version, connect_controller, create_instance, destroy_instance, destroy_resource,
    get_cached_image, get_connection_status, get_resource_hash, get_task_status, get_version, init,
    instance_privileged_snapshot, is_resource_loaded, is_running, load_resource, matches_resource,
    override_pipeline, post_click, post_screencap, release_controller, request_stop, run_task,
    set_hdr_capture_settings, set_resource_dir, stop_scheduled_task, stop_task,
    ReleaseControllerOutcome, StopOutcome,
};
pub use commands::obsyc_library::{check_vcredist_missing, configure_logging};
pub use commands::run::{
    end_update_install, is_update_installing, reset_cast_aim_calibration,
    reset_flick_calibration, try_begin_update_install, verify_update_restart, AdmissionError,
    Reservation, SubmissionError, TaskGroup,
};
pub use commands::state::{acquire_window_hold, release_window_hold};
pub use commands::state::{
    clear_instance_logs, get_all_logs, get_all_states, get_instance_state, log_to_stdout, push_log,
};
pub use commands::state::{
    diagnose_win32_windows, find_adb_devices, find_gamescope_instances, find_win32_windows,
    find_wlroots_sockets,
};
pub use commands::toolkit::{
    get_macos_permissions, request_macos_permissions, request_macos_permissions_sync,
    MacOSPermissionSettings, MacOSPermissions,
};
pub use commands::types::{
    ActiveRun, AgentConfig, AllInstanceStates, ConnectionStatus, ControllerConfig, InstanceState,
    LogEntryDto, ObsycState, Prepared, RunPhase, RunTrigger, TaskConfig, TaskStart, TaskStatus,
    VersionCheckResult,
};
pub use commands::utils::{emit_callback_event, emit_config_changed, emit_state_changed};
pub use events::{
    AgentEventPayload, AgentOutputEvent, HarvestSessionData, HarvestSessionEvent, RadiantCatchData,
    CoreEvent, EventBus, EventSink, FertilizerStart, ObsycCallbackEvent, StateChangedEvent,
};

pub use commands::{obsyc_core::capture_frame_size, shop_ocr};

#[cfg(test)]
pub(crate) use commands::obsyc_core::stop_from_action;

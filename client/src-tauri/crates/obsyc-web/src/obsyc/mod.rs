//! Instance ownership, task execution and capture are registered together.
//! Authentication is applied once by the parent router.
use super::*;

mod captures;
mod instances;
mod tasks;

protected_routes! {
    pub(super) fn routes, ENDPOINTS for Host;
    get "/obsyc/state" => instances::get_obsyc_state,
    get "/obsyc/devices" => instances::get_adb_devices,
    get "/obsyc/windows" => instances::get_win32_windows,
    get "/obsyc/macos-permissions" => instances::get_macos_permissions,
    get "/obsyc/wlroots-sockets" => instances::get_wlroots_sockets,
    get "/obsyc/gamescope-instances" => instances::get_gamescope_instances,
    put "/obsyc/instances/:id" => instances::create_instance,
    delete "/obsyc/instances/:id" => instances::destroy_instance,
    post "/obsyc/instances/:id/disconnect" => instances::release_controller,
    post "/obsyc/instances/:id/window-hold" => instances::acquire_window_hold,
    delete "/obsyc/instances/:id/window-hold/:hold_id" => instances::release_window_hold,
    delete "/obsyc/instances/:id/resource" => instances::release_resource,
    post "/obsyc/instances/:id/tasks/stop" => tasks::stop_task,
    post "/obsyc/instances/:id/click" => tasks::post_click,
    post "/obsyc/instances/:id/screenshot/subscribe" => captures::screenshot_subscribe,
    post "/obsyc/instances/:id/screenshot/unsubscribe" => captures::screenshot_unsubscribe,
}
// A browser alone asks for these. The desktop may start any program and load any files, so it has commands of its own.
protected_routes! {
    pub(super) fn browser_routes, BROWSER_ENDPOINTS for WebState;
    get "/obsyc/initialized" => instances::get_obsyc_initialized,
    post "/obsyc/macos-permissions" => instances::request_macos_permissions,
    post "/obsyc/instances/:id/connect" => instances::connect_controller,
    post "/obsyc/instances/:id/resource/load" => instances::load_resource,
    post "/obsyc/instances/:id/tasks/run" => tasks::run_task,
    post "/obsyc/instances/:id/prepare" => tasks::prepare,
    post "/obsyc/instances/:id/tasks/start" => tasks::start_tasks,
    post "/obsyc/instances/:id/tasks/:task_id/pipeline" => tasks::override_pipeline,
    post "/obsyc/instances/:id/tasks/renew" => tasks::renew,
    post "/obsyc/instances/:id/tasks/begin" => tasks::begin_manual,
    post "/obsyc/instances/:id/screenshot" => captures::get_screenshot,
}

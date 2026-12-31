//! Execute the state machine’s decisions on Tauri windows and acknowledge completed effects.
use super::super::{
    build_size_result, log_geometry_debug, mouse_guard_armed, resolve_desktop_overlay_anchor,
    resolve_overlay_anchor, sanitize_scale,
    win32_overlay::{configure_overlay_window, focus_game_window, hide_window, show_no_activate},
    window_origin_px,
    HitArea::Header,
    Measurement, OverlayAnchor, OverlaySizeResult,
};
use super::{
    model::{
        begin_drag, cancel_drag, claim_coordinator, create_failed, created, desktop_anchor_request,
        destroyed, drag_id, finish_drag, may_focus_game, measure, shutdown, snapshot, sync,
        Effect::{Create, Destroy, Hide, Idle, Place},
        Plan, Poll, DEFAULT_HEIGHT_LOGICAL, DEFAULT_WIDTH_LOGICAL,
    },
    FishingOverlayDragResult, FishingOverlayOptions,
};
use obsyc_obsyc::island_trace::{self as trace, Source, Stage};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::thread::Builder as ThreadBuilder;
use std::time::Instant;
use tauri::{
    AppHandle, Emitter, Manager, PhysicalPosition, PhysicalSize, WebviewUrl::App, WebviewWindow,
    WebviewWindowBuilder, WindowEvent::Destroyed,
};

pub const OVERLAY_WINDOW_LABEL: &str = super::super::FISHING_OVERLAY_WINDOW_LABEL;
const OVERLAY_LAYOUT_EVENT: &str = "fishing-overlay-layout";
static NEXT_SYNC_SESSION_ID: AtomicU64 = AtomicU64::new(1);

fn resolve_anchor_for_fishing(
    window: Option<&WebviewWindow>,
    override_desktop_point: Option<(i32, i32)>,
) -> OverlayAnchor {
    if let Some(saved_pt) = desktop_anchor_request() {
        resolve_desktop_overlay_anchor(window, override_desktop_point.or(saved_pt))
    } else {
        resolve_overlay_anchor(window)
    }
}
fn create_overlay_window_for_coordinator(app: &AppHandle) {
    #[allow(unused_mut)]
    let mut builder = WebviewWindowBuilder::new(
        app,
        OVERLAY_WINDOW_LABEL,
        App("index.html?window=fishing-overlay".into()),
    )
    .title("Obsyc Fishing Overlay")
    .inner_size(DEFAULT_WIDTH_LOGICAL, DEFAULT_HEIGHT_LOGICAL)
    .decorations(false)
    .always_on_top(true)
    .skip_taskbar(true)
    .shadow(false)
    .resizable(false)
    .focused(false)
    .focusable(false)
    .visible(false);

    #[cfg(not(target_os = "macos"))]
    {
        builder = builder.transparent(true);
    }

    #[cfg(target_os = "windows")]
    if let Some(data_dir) = obsyc_core::webview_data_dir() {
        builder = builder.data_directory(data_dir.to_path_buf());
    }

    if obsyc_obsyc::island_trace::enabled() {
        builder = builder.initialization_script(crate::island_trace::INIT);
    }
    let window = match builder.build() {
        Ok(w) => w,
        Err(err) => {
            let backoff = create_failed(Instant::now());
            log::warn!(
                "fishing_overlay: create window failed (retry in {}ms): {err}",
                backoff.as_millis()
            );
            return;
        }
    };

    crate::island_trace::track(&window, obsyc_obsyc::island_trace::Source::Island);
    let Some(id) = created() else {
        let _ = window.destroy();
        return;
    };
    window.on_window_event(move |event| {
        if matches!(event, Destroyed) {
            destroyed(id);
        }
    });

    let _ = window.set_ignore_cursor_events(true);
}

fn trace_visibility(visible: bool) {
    trace::mark(Source::Island, if visible { Stage::Show } else { Stage::Hide }, None, 0, 0);
}

fn apply_plan(mut plan: Plan<'_>, window: &WebviewWindow, applied_capture: &mut Option<bool>) {
    if !plan.is_current() {
        return;
    }
    match plan.effect() {
        Hide => {
            if !hide_window(window) {
                return;
            }
        }
        Place {
            show,
            anti_capture,
            resize,
            position,
        } => {
            if show || *applied_capture != Some(anti_capture) {
                let applied = configure_overlay_window(window, "fishing_overlay", anti_capture);
                if anti_capture && !applied {
                    *applied_capture = None;
                    let notify = plan.capture_failed(Instant::now());
                    if !plan.is_current() {
                        return;
                    }
                    let hidden = hide_window(window);
                    if notify {
                        let _ = window
                            .app_handle()
                            .emit("fishing-overlay-capture-failed", ());
                    }
                    if !hidden {
                        let _ = window.destroy();
                        return;
                    }
                    plan.complete(
                        trace_visibility,
                        |_| false,
                        |config| window.emit("fishing-overlay-config", config).is_ok(),
                    );
                    return;
                }
                *applied_capture = Some(anti_capture);
            }
            if let Some((w, h)) = resize {
                if window
                    .set_size(PhysicalSize::new(w.max(1), h.max(1)))
                    .is_err()
                {
                    return;
                }
            }
            if let Some((x, y)) = position {
                if window.set_position(PhysicalPosition::new(x, y)).is_err() {
                    return;
                }
            }
            if show && (!plan.is_current() || !show_no_activate(window)) {
                return;
            }
        }
        _ => return,
    }
    plan.complete(
        trace_visibility,
        |event| window.emit(OVERLAY_LAYOUT_EVENT, event).is_ok(),
        |config| window.emit("fishing-overlay-config", config).is_ok(),
    );
}

fn ensure_coordinator_running(app: &AppHandle) {
    let Some(mut guard) = claim_coordinator() else {
        return;
    };
    let app_handle = app.clone();
    let _ = ThreadBuilder::new()
        .name("obsyc-fishing-overlay".into())
        .spawn(move || {
            let mut applied_capture = None;
            let mut last_ignore: Option<bool> = None;
            let mut last_island_telemetry = false;
            let mut tick: u32 = 0;
            #[cfg(windows)]
            let mut z_order = super::super::z_order::Tracker::default();

            #[cfg(windows)]
            let mut host = super::super::island::Host::default();
            #[cfg(windows)]
            let mut request = super::model::NativeRequest::default();
            #[cfg(windows)]
            let mut feed = super::super::island::feed::Feed::default();
            #[cfg(windows)]
            let mut resident = super::super::island::resident::Resident::default();
            loop {
                let existing = app_handle.get_webview_window(OVERLAY_WINDOW_LABEL);
                let window_exists = existing.is_some();

                #[cfg(windows)]
                if !window_exists {
                    if let Some(telemetry) = super::super::island::business::tick(&mut host, &app_handle, &mut request, &mut feed, &mut resident) {
                        if telemetry != last_island_telemetry {
                            super::super::debug::set_fishing_island_telemetry_consumer(&app_handle, telemetry);
                            last_island_telemetry = telemetry;
                        }
                        if resident.standby() {
                            request.wait_for_harvest();
                            continue;
                        }
                        std::thread::sleep(std::time::Duration::from_millis(
                            if feed.pending() && !host.cooling_down() { 10 } else { 55 },
                        ));
                        continue;
                    }
                }

                let reconciled = guard.should_poll(window_exists, tick);
                if reconciled {
                    let scale = existing
                        .as_ref()
                        .and_then(|w| w.scale_factor().ok())
                        .map(sanitize_scale)
                        .unwrap_or(1.0);
                    let native_visible = existing.as_ref().and_then(|w| w.is_visible().ok());
                    let anchor_state = resolve_anchor_for_fishing(existing.as_ref(), None);

                    let plan = guard.plan(
                        window_exists,
                        native_visible,
                        anchor_state,
                        scale,
                        Instant::now(),
                    );
                    match plan.effect() {
                        Idle => {}
                        Destroy => {
                            if let Some(window) = existing.as_ref() {
                                let _ = window.destroy();
                            }
                            last_ignore = None;
                        }
                        Create => {
                            applied_capture = None;
                            create_overlay_window_for_coordinator(&app_handle);
                            last_ignore = None;
                        }
                        Hide | Place { .. } => {
                            if let Some(window) = existing.as_ref() {
                                apply_plan(plan, window, &mut applied_capture);
                            }
                        }
                    }
                }
                // 每 ~55ms 更新一次智能鼠标穿透状态（仅窗口存活且可见时）
                let live_window = if !reconciled {
                    existing
                } else {
                    app_handle.get_webview_window(OVERLAY_WINDOW_LABEL)
                };

                let Some(Poll {
                    can_poll_cursor,
                    dragging,
                    locked,
                    island_telemetry_active,
                    header_px,
                    cursor_dirty,
                    wait_duration,
                }) = guard.next_poll(live_window.is_some(), Instant::now())
                else {
                    if last_island_telemetry {
                        super::super::debug::set_fishing_island_telemetry_consumer(
                            &app_handle,
                            false,
                        );
                    }
                    break;
                };

                if island_telemetry_active != last_island_telemetry {
                    super::super::debug::set_fishing_island_telemetry_consumer(
                        &app_handle,
                        island_telemetry_active,
                    );
                    last_island_telemetry = island_telemetry_active;
                }

                if cursor_dirty {
                    last_ignore = None;
                }

                #[cfg(windows)]
                if let Some(window) = live_window.as_ref() {
                    z_order.update(window, can_poll_cursor && !dragging);
                }

                if can_poll_cursor {
                    if let Some(window) = live_window.as_ref() {
                        Header.update(window, dragging, locked, header_px, &mut last_ignore);
                    }
                }

                tick = tick.wrapping_add(1);

                guard.wait(wait_duration, live_window.is_some());
            }
        });
}

/// 关闭并销毁悬浮窗（应用退出或重启时调用，绝不阻塞主事件循环）
pub fn destroy_overlay(app: &AppHandle) {
    shutdown();
    super::super::debug::set_fishing_island_telemetry_consumer(app, false);
    if let Some(window) = app.get_webview_window(OVERLAY_WINDOW_LABEL) {
        let _ = window.destroy();
    }
}

/// 为主窗口同步队列分配单调递增的同步会话 ID，避免前端重载后 `syncSeq` 归零被旧状态拒绝
#[tauri::command]
pub fn begin_fishing_overlay_sync_session() -> u64 {
    NEXT_SYNC_SESSION_ID.fetch_add(1, Relaxed)
}

/// 主窗口同步悬浮窗开关、显示状态、位置与外观参数（非阻塞写入期望态并唤醒单一协调线程）
#[tauri::command]
pub async fn sync_fishing_overlay(
    app: AppHandle,
    options: FishingOverlayOptions,
) -> Result<(), String> {
    // 悬浮窗依赖 Windows 的 WDA 截图排除、游戏窗口探测与 Win32 命中测试；非 Windows 平台不创建窗口。
    if !cfg!(target_os = "windows") {
        return Ok(());
    }

    let Some(needs_coordinator) = sync(options) else {
        return Ok(());
    };

    // The coordinator also owns the subscription cache. Unsubscribing here can
    // lose a disable/enable pair between ticks and leave telemetry off forever.
    if needs_coordinator || app.get_webview_window(OVERLAY_WINDOW_LABEL).is_some() {
        ensure_coordinator_running(&app);
    }
    Ok(())
}

/// 悬浮窗启动完成后拉取当前配置快照（携带单调 `config_seq` 防旧快照覆盖新事件）
#[tauri::command]
pub fn get_fishing_overlay_config() -> FishingOverlayOptions {
    snapshot()
}

/// 悬浮窗根据自然 CSS 尺寸与有效像素倍率精确调整原生窗口物理尺寸，并由协调线程重新锚定
#[tauri::command]
pub async fn fishing_overlay_set_size(
    app: AppHandle,
    width: f64,
    height: f64,
    header_height: Option<f64>,
    pixel_ratio: Option<f64>,
) -> Result<OverlaySizeResult, String> {
    let window = app.get_webview_window(OVERLAY_WINDOW_LABEL);
    let anchor = resolve_anchor_for_fishing(window.as_ref(), None).rect();
    let measurement =
        Measurement::read_with_anchor(window.as_ref(), anchor, width, height, header_height, pixel_ratio);
    let scale = measurement.scale;

    let (resolved, changed) = measure(measurement);

    if changed {
        log_geometry_debug("fishing_overlay", resolved, scale);
    }

    if window.is_some() {
        ensure_coordinator_running(&app);
    }

    Ok(build_size_result(resolved, scale))
}

/// 开始鼠标拖动悬浮窗：记录拖动来源与生命周期代次，暂停自动锚定并保持交互（鼠标守护激活时不解除穿透）
#[tauri::command]
pub async fn fishing_overlay_begin_drag(app: AppHandle) -> Result<(), String> {
    let window = app.get_webview_window(OVERLAY_WINDOW_LABEL);
    let anchor_state = resolve_anchor_for_fishing(window.as_ref(), None);
    let started = begin_drag(anchor_state);
    if started && !mouse_guard_armed() {
        if let Some(window) = window {
            let _ = window.set_ignore_cursor_events(false);
        }
    }
    Ok(())
}

/// 结束鼠标拖动：仅起止均属于同一生命周期的有效游戏锚点拖动才持久化游戏相对偏移；预览拖动仅保留临时偏移
#[tauri::command]
pub async fn fishing_overlay_finish_drag(
    app: AppHandle,
) -> Result<Option<FishingOverlayDragResult>, String> {
    let Some(id) = drag_id() else {
        return Ok(None);
    };
    let Some(window) = app.get_webview_window(OVERLAY_WINDOW_LABEL) else {
        cancel_drag(id);
        return Ok(None);
    };

    #[cfg(windows)]
    if !super::super::wait_for_drag_end(&window, || drag_id() == Some(id)).await {
        cancel_drag(id);
        return Ok(None);
    }

    let scale = sanitize_scale(window.scale_factor().unwrap_or(1.0));
    let (origin_x, origin_y) = match window_origin_px(&window) {
        Ok(pos) => pos,
        Err(err) => {
            cancel_drag(id);
            return Err(err);
        }
    };
    let drop_center = window
        .inner_size()
        .map(|sz| {
            (
                origin_x + (sz.width as i32) / 2,
                origin_y + (sz.height as i32) / 2,
            )
        })
        .unwrap_or((origin_x, origin_y));
    let anchor_state = resolve_anchor_for_fishing(Some(&window), Some(drop_center));

    let (persist_result, layout_event) = finish_drag(id, anchor_state, scale, (origin_x, origin_y));
    if let Some(event) = layout_event {
        let _ = window.emit(OVERLAY_LAYOUT_EVENT, &event);
    }

    if let Some(result) = persist_result {
        let _ = app.emit("fishing-overlay-position-changed", &result);
        if result.placement_mode != "desktop" {
            focus_game_window();
        }
        return Ok(Some(result));
    }

    Ok(None)
}

/// 点击抬头展开/收起或锁穿透后，仅在非预览态下将前台焦点归还游戏窗口，防止触发挂机失焦暂停
#[tauri::command]
pub fn fishing_overlay_focus_game() -> bool {
    if !may_focus_game() {
        return false;
    }
    focus_game_window()
}

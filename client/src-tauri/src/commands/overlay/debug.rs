//! 独立调试信息悬浮窗（Debug HUD Overlay）管理与本地 UDP 遥测接收模块
//!
//! 职责：
//! 1. 按需创建/销毁无边框透明置顶副窗口 `debug-overlay`（与钓鱼数据悬浮窗完全独立，关闭时零开销）；
//! 2. Windows 下默认排除桌面捕获，可单独关闭防截屏以供录屏或远程查看。
//! 3. 开启时在 `127.0.0.1:0` 启动非阻塞本地 UDP 遥测接收线程，写入 `debug/debug_hud_endpoint.json`
//!    供 Python Agent 零阻塞推送高频状态与 `detail=True` 详细日志；关闭或退出时自动清理端点文件；
//! 4. 内存维护最新状态快照与有界日志环形缓冲（最多 200 条），任务停止/异常时自动保留最后一帧供排障；
//! 5. Per-Monitor DPI 感知的游戏窗口锚定与智能鼠标穿透（仅抬头栏交互；按住 Alt 时全窗可交互以便滚动日志；
//!    `mouse_guard` 激活期间强制全窗穿透）。

use std::collections::VecDeque;
use std::net::UdpSocket;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Emitter, Manager, PhysicalPosition, WebviewUrl, WebviewWindow};

use super::{
    apply_physical_size_if_needed, build_layout_event, build_size_result, compute_anchor_position,
    compute_custom_drag_offset, default_anti_capture, log_geometry_debug, resolve_anchor_rect, resolve_desktop_overlay_anchor,
    rects_overlap, sanitize_scale, work_area_for_point, OverlayAnchor,
    win32_overlay, window_origin_px, HitArea, Measurement, OverlayGeometryState, OverlaySizeLimits,
    OverlaySizeResult, ScreenRect,
};

pub const OVERLAY_WINDOW_LABEL: &str = "debug-overlay";
const OVERLAY_LAYOUT_EVENT: &str = "debug-overlay-layout";
const ENDPOINT_FILENAME: &str = "debug_hud_endpoint.json";
const DEFAULT_POSITION: &str = "top-left";
const DEFAULT_WIDTH_LOGICAL: f64 = 460.0;
const DEFAULT_HEIGHT_LOGICAL: f64 = 42.0;
const TRACKER_POLL_MS: u64 = 55;
const MAX_BUFFERED_LOGS: usize = 200;

const DEBUG_SIZE_LIMITS: OverlaySizeLimits = OverlaySizeLimits {
    min_css_width: 38.0,
    max_css_width: 1200.0,
    min_css_height: 28.0,
    max_css_height: 1600.0,
    min_header_css_height: 20.0,
    max_header_css_height: 120.0,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DebugOverlayOptions {
    pub enabled: bool,
    pub visible: bool,
    #[serde(default = "default_position")]
    pub position: String,
    #[serde(default)]
    pub custom_x: Option<f64>,
    #[serde(default)]
    pub custom_y: Option<f64>,
    #[serde(default)]
    pub collapsed: bool,
    #[serde(default)]
    pub click_through_locked: bool,
    #[serde(default = "default_anti_capture")]
    pub anti_capture: bool,
    #[serde(default = "default_opacity")]
    pub opacity: f64,
    #[serde(default = "default_header_height")]
    pub header_height: f64,
    #[serde(default = "default_show_detail_logs")]
    pub show_detail_logs: bool,
    #[serde(default)]
    pub island: bool,
    #[serde(default)]
    pub desktop: bool,
    #[serde(default)]
    pub glass_theme: Option<String>,
    #[serde(default)]
    pub island_mode: Option<String>,
    #[serde(default = "default_max_log_lines")]
    pub max_log_lines: usize,
    #[serde(default)]
    pub task_running: bool,
    #[serde(default)]
    pub language: Option<String>,
}

fn default_position() -> String {
    DEFAULT_POSITION.to_string()
}

fn default_opacity() -> f64 {
    0.86
}

fn default_header_height() -> f64 {
    36.0
}

fn default_show_detail_logs() -> bool {
    true
}

fn default_max_log_lines() -> usize {
    60
}

impl Default for DebugOverlayOptions {
    fn default() -> Self {
        Self {
            enabled: false,
            visible: false,
            position: default_position(),
            custom_x: None,
            custom_y: None,
            collapsed: false,
            click_through_locked: false,
            anti_capture: default_anti_capture(),
            opacity: default_opacity(),
            header_height: default_header_height(),
            show_detail_logs: default_show_detail_logs(),
            island: false,
            desktop: false,
            glass_theme: None,
            island_mode: None,
            max_log_lines: default_max_log_lines(),
            task_running: false,
            language: None,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DebugOverlayDragResult {
    pub desktop: bool,
    pub position: String,
    pub custom_x: f64,
    pub custom_y: f64,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DebugOverlaySnapshot {
    pub udp_port: Option<u16>,
    pub latest_state: Option<serde_json::Value>,
    pub logs: Vec<serde_json::Value>,
}

struct TelemetryBuffer {
    udp_port: Option<u16>,
    udp_stop: Option<Arc<AtomicBool>>,
    udp_generation: u64,
    state_revision: u64,
    active_generation: Option<u64>,
    diagnostics_consumer: bool,
    debug_consumer: bool,
    island_consumer: bool,
    latest_state: Option<serde_json::Value>,
    logs: VecDeque<serde_json::Value>,
}

#[cfg(windows)]
pub(super) fn latest_island_state(after: Option<u64>) -> (u64, Option<serde_json::Value>) {
    let buffer = lock_telemetry();
    let changed = after.is_some_and(|seq| seq != buffer.state_revision);
    (buffer.state_revision, if changed { buffer.latest_state.clone() } else { None })
}

impl Default for TelemetryBuffer {
    fn default() -> Self {
        Self {
            udp_port: None,
            udp_stop: None,
            udp_generation: 0,
            state_revision: 0,
            active_generation: None,
            diagnostics_consumer: false,
            debug_consumer: false,
            island_consumer: false,
            latest_state: None,
            logs: VecDeque::with_capacity(MAX_BUFFERED_LOGS),
        }
    }
}

impl TelemetryBuffer {
    fn any_consumer_active(&self) -> bool {
        self.diagnostics_consumer || self.debug_consumer || self.island_consumer
    }
}

struct OverlayState {
    options: DebugOverlayOptions,
    geometry: OverlayGeometryState,
    dragging: bool,
    drag_seq: u64,
    hidden_by_minimize: bool,
    applied_anti_capture: Option<bool>,
    tracker_stop: Option<Arc<AtomicBool>>,
    last_anchor: Option<ScreenRect>,
    last_placed: Option<(i32, i32)>,
}

impl Default for OverlayState {
    fn default() -> Self {
        Self {
            options: DebugOverlayOptions::default(),
            geometry: OverlayGeometryState::new(
                DEFAULT_WIDTH_LOGICAL,
                DEFAULT_HEIGHT_LOGICAL,
                default_header_height(),
            ),
            dragging: false,
            drag_seq: 0,
            hidden_by_minimize: false,
            applied_anti_capture: None,
            tracker_stop: None,
            last_anchor: None,
            last_placed: None,
        }
    }
}

impl OverlayState {
    fn begin_drag(&mut self) {
        self.drag_seq = self.drag_seq.wrapping_add(1);
        self.dragging = true;
    }

    fn drag_id(&self) -> Option<u64> {
        self.dragging.then_some(self.drag_seq)
    }

    // A pending finish can outlive this gesture, even on the same window.
    fn end_drag(&mut self, id: u64) -> bool {
        if self.drag_id() != Some(id) {
            return false;
        }
        self.dragging = false;
        true
    }
}

static OVERLAY_STATE: OnceLock<Mutex<OverlayState>> = OnceLock::new();
static TELEMETRY_STATE: OnceLock<Mutex<TelemetryBuffer>> = OnceLock::new();

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TelemetryConsumer {
    Diagnostics,
    DebugOverlay,
    FishingIsland,
}

fn update_telemetry_consumer_locked(
    buf: &mut TelemetryBuffer,
    consumer: TelemetryConsumer,
    active: bool,
    endpoint_path: Option<&Path>,
) -> bool {
    match consumer {
        TelemetryConsumer::Diagnostics => buf.diagnostics_consumer = active,
        TelemetryConsumer::DebugOverlay => buf.debug_consumer = active,
        TelemetryConsumer::FishingIsland => buf.island_consumer = active,
    }
    if buf.any_consumer_active() {
        true
    } else {
        deactivate_udp_session(buf, endpoint_path);
        false
    }
}

pub(crate) fn diagnostics(app: &AppHandle, active: bool) {
    set_telemetry_consumer(app, TelemetryConsumer::Diagnostics, active);
}

fn set_telemetry_consumer(app: &AppHandle, consumer: TelemetryConsumer, active: bool) {
    let effective = cfg!(target_os = "windows") && active;
    let ep_path = endpoint_file_path();
    let should_run = {
        let mut tb = lock_telemetry();
        update_telemetry_consumer_locked(&mut tb, consumer, effective, ep_path.as_deref())
    };
    if should_run {
        ensure_udp_receiver_running(app);
    }
}

/// 供钓鱼灵动岛共享本地 UDP 遥测流：即使未开启调试信息浮窗，灵动岛仍可实时显示收线/瞄准/巡逻/抛竿状态。
pub(super) fn set_fishing_island_telemetry_consumer(app: &AppHandle, active: bool) {
    set_telemetry_consumer(app, TelemetryConsumer::FishingIsland, active);
}

fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

fn lock_state() -> MutexGuard<'static, OverlayState> {
    lock_unpoisoned(OVERLAY_STATE.get_or_init(|| Mutex::new(OverlayState::default())))
}

fn lock_telemetry() -> MutexGuard<'static, TelemetryBuffer> {
    lock_unpoisoned(TELEMETRY_STATE.get_or_init(|| Mutex::new(TelemetryBuffer::default())))
}

fn apply_synced_options(st: &mut OverlayState, mut options: DebugOverlayOptions) {
    // 保留前端实测抬头高度，避免 sync_debug_overlay 每次以默认 36px 覆写实测热区。
    if st.geometry.has_measured_size {
        options.header_height = st.geometry.last_request.header_css_height;
    }
    if st.options.desktop != options.desktop || !options.enabled || !options.visible {
        st.dragging = false;
        st.last_placed = None;
    }
    st.options = options;
}

fn endpoint_file_path() -> Option<PathBuf> {
    obsyc_storage::get_app_data_dir()
        .ok()
        .map(|d| d.join("debug").join(ENDPOINT_FILENAME))
}

fn write_endpoint_file_at(path: &Path, port: u16, generation: u64) {
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let updated_at = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0);
    let payload = serde_json::json!({
        "host": "127.0.0.1",
        "port": port,
        "pid": std::process::id(),
        "generation": generation,
        "updated_at": updated_at,
    });
    let Ok(text) = serde_json::to_string(&payload) else {
        return;
    };
    let tmp = path.with_extension(format!("json.{generation}.tmp"));
    if std::fs::write(&tmp, text.as_bytes()).is_ok() && std::fs::rename(&tmp, path).is_err() {
        let _ = std::fs::write(path, text.as_bytes());
        let _ = std::fs::remove_file(&tmp);
    }
}

fn remove_endpoint_file_at(path: &Path) {
    let _ = std::fs::remove_file(path);
}

fn activate_udp_session(
    buf: &mut TelemetryBuffer,
    port: u16,
    stop_flag: Arc<AtomicBool>,
    endpoint_path: Option<&Path>,
) -> u64 {
    let next_gen = buf.udp_generation.wrapping_add(1).max(1);
    buf.udp_generation = next_gen;
    buf.active_generation = Some(next_gen);
    buf.udp_port = Some(port);
    buf.udp_stop = Some(stop_flag);
    if let Some(path) = endpoint_path {
        write_endpoint_file_at(path, port, next_gen);
    }
    next_gen
}

fn deactivate_udp_session(buf: &mut TelemetryBuffer, endpoint_path: Option<&Path>) -> bool {
    if let Some(flag) = buf.udp_stop.take() {
        flag.store(true, Ordering::Release);
    }
    let had_active = buf.active_generation.take().is_some();
    buf.udp_port = None;
    if had_active {
        if let Some(path) = endpoint_path {
            remove_endpoint_file_at(path);
        }
    }
    had_active
}

/// 仅当退出线程对应的代际仍是当前活动会话时才清理端点文件，
/// 防止快速关闭再重开时旧接收线程（最长 200ms 超时后退出）误删新会话的 endpoint 文件。
fn cleanup_exited_udp_session(
    buf: &mut TelemetryBuffer,
    generation: u64,
    endpoint_path: Option<&Path>,
) -> bool {
    if buf.active_generation != Some(generation) {
        return false;
    }
    buf.active_generation = None;
    buf.udp_port = None;
    buf.udp_stop = None;
    if let Some(path) = endpoint_path {
        remove_endpoint_file_at(path);
    }
    true
}

fn push_log_entry(buf: &mut TelemetryBuffer, entry: serde_json::Value) {
    if buf.logs.len() >= MAX_BUFFERED_LOGS {
        buf.logs.pop_front();
    }
    buf.logs.push_back(entry);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PacketKind {
    Harvest,
    State,
    Log,
    Ignored,
}

fn ingest_udp_packet(
    buf: &mut TelemetryBuffer,
    raw: &[u8],
) -> (PacketKind, Option<serde_json::Value>) {
    let Ok(val) = serde_json::from_slice::<serde_json::Value>(raw) else {
        return (PacketKind::Ignored, None);
    };
    let kind = val.get("kind").and_then(|v| v.as_str()).unwrap_or("");
    match kind {
        "harvest" => (PacketKind::Harvest, Some(val)),
        "state" => {
            buf.state_revision = buf.state_revision.wrapping_add(1);
            buf.latest_state = Some(val.clone());
            (PacketKind::State, Some(val))
        }
        "log" => {
            push_log_entry(buf, val.clone());
            (PacketKind::Log, Some(val))
        }
        _ => (PacketKind::Ignored, None),
    }
}

fn ensure_udp_receiver_running(app: &AppHandle) {
    let ep_path = endpoint_file_path();
    {
        let tb = lock_telemetry();
        if let (Some(stop), Some(port), Some(active_gen)) =
            (&tb.udp_stop, tb.udp_port, tb.active_generation)
        {
            if !stop.load(Ordering::Acquire) {
                if let Some(path) = ep_path.as_deref() {
                    if !path.exists() {
                        write_endpoint_file_at(path, port, active_gen);
                    }
                }
                return;
            }
        }
    }

    let socket = match UdpSocket::bind("127.0.0.1:0") {
        Ok(s) => s,
        Err(err) => {
            log::warn!("debug_overlay: failed to bind local UDP receiver: {err}");
            return;
        }
    };
    let Ok(local_addr) = socket.local_addr() else {
        return;
    };
    let port = local_addr.port();
    let _ = socket.set_read_timeout(Some(Duration::from_millis(200)));

    let stop_flag = Arc::new(AtomicBool::new(false));
    let generation = {
        let mut tb = lock_telemetry();
        // 在同一把锁内双检活跃消费者与已有会话，彻底消除 bind 期间关闭消费者导致的 TOCTOU 泄漏。
        if !tb.any_consumer_active() {
            return;
        }
        if let Some(existing_stop) = &tb.udp_stop {
            if !existing_stop.load(Ordering::Acquire) && tb.active_generation.is_some() {
                return;
            }
        }
        activate_udp_session(&mut tb, port, stop_flag.clone(), ep_path.as_deref())
    };

    let app_handle = app.clone();
    let spawned = std::thread::Builder::new()
        .name("obsyc-debug-hud-udp".into())
        .spawn(move || {
            let mut recv_buf = [0u8; 8192];
            while !stop_flag.load(Ordering::Acquire) {
                match socket.recv_from(&mut recv_buf) {
                    Ok((n, _addr)) if n > 0 => {
                        let (kind, parsed, send_debug, send_island) = {
                            let mut tb = lock_telemetry();
                            let (kind, parsed) = ingest_udp_packet(&mut tb, &recv_buf[..n]);
                            (kind, parsed, tb.debug_consumer && !crate::debug_trace::island_visible(), tb.island_consumer)
                        };
                        if let Some(payload) = parsed {
                            // Tauri v2 中 `WebviewWindow::emit` 默认广播给所有 WebView；
                            // 这里使用 `emit_to` 按窗口标签定向投递，避免双窗同开时重复触发双倍渲染。
                            match kind {
                                PacketKind::Harvest => {
                                    if send_island {
                                        #[cfg(windows)]
                                        super::island::resident::packet(payload);
                                    }
                                    // Ephemeral scene data does not belong in debug traces.
                                    continue;
                                }
                                PacketKind::State => {
                                    if send_debug
                                        && app_handle
                                            .get_webview_window(OVERLAY_WINDOW_LABEL)
                                            .is_some()
                                    {
                                        let _ = app_handle.emit_to(
                                            OVERLAY_WINDOW_LABEL,
                                            "debug-overlay-telemetry",
                                            &payload,
                                        );
                                    }
                                }
                                PacketKind::Log => {
                                    if send_debug
                                        && app_handle
                                            .get_webview_window(OVERLAY_WINDOW_LABEL)
                                            .is_some()
                                    {
                                        let _ = app_handle.emit_to(
                                            OVERLAY_WINDOW_LABEL,
                                            "debug-overlay-log",
                                            &payload,
                                        );
                                    }
                                }
                                PacketKind::Ignored => {}
                            }
                            crate::debug_trace::push(payload);
                        }
                    }
                    Ok(_) => {}
                    Err(err)
                        if matches!(
                            err.kind(),
                            std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                        ) => {}
                    Err(_) => {
                        std::thread::sleep(Duration::from_millis(50));
                    }
                }
            }
            let mut tb = lock_telemetry();
            cleanup_exited_udp_session(&mut tb, generation, endpoint_file_path().as_deref());
        });

    if spawned.is_err() {
        let mut tb = lock_telemetry();
        cleanup_exited_udp_session(&mut tb, generation, ep_path.as_deref());
    }
}

pub(super) fn compute_debug_anchor_position(
    anchor: ScreenRect,
    width_px: i32,
    height_px: i32,
    scale: f64,
    options: &DebugOverlayOptions,
) -> (i32, i32) {
    // Desktop coordinates are the physical top centre, stable across orb/card sizes.
    if options.desktop && options.position == "custom" {
        if let Some((x, y)) = options.custom_x.zip(options.custom_y) {
            return (
                (x.round() as i32).saturating_sub(width_px / 2)
                    .clamp(anchor.left, (anchor.right - width_px).max(anchor.left)),
                (y.round() as i32).clamp(anchor.top, (anchor.bottom - height_px).max(anchor.top)),
            );
        }
    }
    compute_anchor_position(
        anchor,
        width_px,
        height_px,
        scale,
        options.position.as_str(),
        DEFAULT_POSITION,
        options.custom_x,
        options.custom_y,
    )
}

fn obscures_game(game: Option<ScreenRect>, (left, top): (i32, i32), width: i32, height: i32) -> bool {
    game.is_some_and(|rect| rects_overlap(rect, ScreenRect {
        left, top, right: left + width, bottom: top + height,
    }))
}

fn reposition_overlay_window(window: &WebviewWindow, force: bool) {
    let scale = sanitize_scale(window.scale_factor().unwrap_or(1.0));
    let (desktop, point) = {
        let st = lock_state();
        let o = &st.options;
        (o.desktop, o.custom_x.zip(o.custom_y).filter(|_| o.position == "custom")
            .map(|(x,y)| (x.round() as i32, y.round() as i32)))
    };
    let (anchor, minimized, game) = if desktop {
        let OverlayAnchor::DesktopFree { work_area, game_foreground_rect } =
            resolve_desktop_overlay_anchor(Some(window), point) else { return };
        (work_area, false, game_foreground_rect)
    } else {
        let (rect, minimized) = resolve_anchor_rect(Some(window));
        (rect, minimized, None)
    };

    let (should_hide, resize_target, target_pos, layout_event) = {
        let mut st = lock_state();
        if !st.options.enabled || !st.options.visible {
            return;
        }
        if st.dragging || st.options.desktop != desktop {
            return;
        }
        if minimized {
            if !st.hidden_by_minimize {
                st.hidden_by_minimize = true;
                (true, None, None, None)
            } else {
                (false, None, None, None)
            }
        } else {
            let was_hidden = st.hidden_by_minimize;
            st.hidden_by_minimize = false;
            let outcome = st
                .geometry
                .recompute_for_anchor(DEBUG_SIZE_LIMITS, anchor, scale);
            let width_px = st.geometry.width_px();
            let height_px = st.geometry.height_px();
            let pos =
                compute_debug_anchor_position(anchor, width_px, height_px, scale, &st.options);
            let moved = force
                || was_hidden
                || outcome.size_changed
                || st.last_anchor != Some(anchor)
                || st.last_placed != Some(pos);
            st.last_anchor = Some(anchor);
            let resize = if outcome.size_changed {
                Some((outcome.resolved.width_px, outcome.resolved.height_px))
            } else {
                None
            };
            let layout = if st.geometry.has_measured_size
                && (outcome.size_changed
                    || outcome.fit_scale_changed
                    || outcome.scale_factor_changed)
            {
                Some(build_layout_event(
                    outcome.resolved,
                    scale,
                    outcome.scale_factor_changed,
                ))
            } else {
                None
            };
            if obscures_game(game, pos, width_px, height_px) {
                st.hidden_by_minimize = true;
                (!was_hidden || force, None, None, layout)
            } else if moved {
                st.last_placed = Some(pos);
                (false, resize, Some((pos, was_hidden)), layout)
            } else {
                (false, resize, None, layout)
            }
        }
    };

    if should_hide {
        win32_overlay::hide_window(window);
    }

    if let Some((w_px, h_px)) = resize_target {
        apply_physical_size_if_needed(window, w_px, h_px, true);
    }

    if let Some(((x, y), was_hidden)) = target_pos {
        let _ = window.set_position(PhysicalPosition::new(x, y));
        if was_hidden || force {
            win32_overlay::show_no_activate(window);
        }
    }

    if let Some(event) = layout_event {
        let _ = window.emit(OVERLAY_LAYOUT_EVENT, &event);
    }
}

fn stop_tracker_locked(st: &mut OverlayState) {
    if let Some(flag) = st.tracker_stop.take() {
        flag.store(true, Ordering::Release);
    }
}

fn ensure_tracker_running(app: &AppHandle) {
    let stop_flag = {
        let mut st = lock_state();
        if let Some(existing) = &st.tracker_stop {
            if !existing.load(Ordering::Acquire) {
                return;
            }
        }
        let flag = Arc::new(AtomicBool::new(false));
        st.tracker_stop = Some(flag.clone());
        flag
    };

    let app_handle = app.clone();
    std::thread::Builder::new()
        .name("obsyc-debug-overlay".into())
        .spawn(move || {
            let mut last_ignore: Option<bool> = None;
            let mut tick: u32 = 0;
            #[cfg(windows)]
            let mut z_order = super::z_order::Tracker::default();

            // Rapid hide/show can overlap the old tracker's last tick. Serialize
            // owners through teardown, never while holding the options lock.
            static TRACKER_OWNER: Mutex<()> = Mutex::new(());
            let _owner = lock_unpoisoned(&TRACKER_OWNER);
            #[cfg(windows)]
            let mut host = super::island::Host::default();
            while !stop_flag.load(Ordering::Acquire) {
                let (enabled, visible, dragging, locked, header_px, mut hidden_by_min, _island) = {
                    let st = lock_state();
                    (
                        st.options.enabled,
                        st.options.visible,
                        st.dragging,
                        st.options.click_through_locked,
                        st.geometry.header_height_px(),
                        st.hidden_by_minimize,
                        st.options.island,
                    )
                };

                if !enabled || !visible {
                    break;
                }

                #[cfg(windows)]
                if _island {
                    if let Some(old) = app_handle.get_webview_window(OVERLAY_WINDOW_LABEL) {
                        win32_overlay::hide_window(&old);
                        let _ = old.destroy();
                    } else {
                        let options = lock_state().options.clone();
                        if options.enabled && options.visible && options.island {
                            super::island::diagnostics::tick(&mut host, &options, &app_handle);
                        } else {
                            host.hide();
                        }
                    }
                    std::thread::sleep(Duration::from_millis(TRACKER_POLL_MS));
                    continue;
                } else {
                    host.hide();
                }
                #[cfg(windows)]
                if app_handle.get_webview_window(OVERLAY_WINDOW_LABEL).is_none() {
                    let options = lock_state().options.clone();
                    if !options.enabled || !options.visible || stop_flag.load(Ordering::Acquire) { break; }
                    if options.island { continue; }
                    match create_overlay_window(&app_handle, &options) {
                        Ok(window) => {
                            if stop_flag.load(Ordering::Acquire) {
                                let _ = window.destroy();
                                break;
                            }
                            let _ = window.emit("debug-overlay-options", &options);
                            reposition_overlay_window(&window, true);
                        }
                        Err(_) => {
                            std::thread::sleep(Duration::from_millis(500));
                            continue;
                        }
                    }
                }
                // Hidden windows have no hit testing or Z-order work between anchor checks.
                let check_anchor = tick.is_multiple_of(4) && !dragging;
                tick = tick.wrapping_add(1);
                if hidden_by_min && !check_anchor {
                    std::thread::sleep(Duration::from_millis(TRACKER_POLL_MS));
                    continue;
                }
                let Some(window) = app_handle.get_webview_window(OVERLAY_WINDOW_LABEL) else {
                    break;
                };
                if check_anchor {
                    reposition_overlay_window(&window, false);
                    hidden_by_min = lock_state().hidden_by_minimize;
                }

                #[cfg(windows)]
                z_order.update(&window, !hidden_by_min && !dragging);

                // 每 ~55ms 更新智能鼠标穿透状态：
                // - mouse_guard 激活期间强制穿透，绝不拦截后台/前台模拟点击；
                // - 按住 Alt 且光标位于调试窗任意区域时允许交互（方便滚动日志或临时解锁）；
                // - 未锁定时仅抬头栏允许点击与拖动（直接使用已下发的物理抬头高度），日志主体始终穿透。
                if !hidden_by_min {
                    HitArea::Log.update(&window, dragging, locked, header_px, &mut last_ignore);
                }

                std::thread::sleep(Duration::from_millis(TRACKER_POLL_MS));
            }
        })
        .ok();
}

fn create_overlay_window(
    app: &AppHandle,
    options: &DebugOverlayOptions,
) -> Result<WebviewWindow, String> {
    #[allow(unused_mut)]
    let mut builder = tauri::WebviewWindowBuilder::new(
        app,
        OVERLAY_WINDOW_LABEL,
        WebviewUrl::App("index.html?window=debug-overlay".into()),
    )
    .title("Obsyc Debug Overlay")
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

    let window = builder
        .build()
        .map_err(|e| format!("创建调试悬浮窗失败: {e}"))?;

    crate::island_trace::track(&window, obsyc_obsyc::island_trace::Source::Debug);
    if !win32_overlay::configure_overlay_window(&window, "debug_overlay", options.anti_capture)
        && options.anti_capture {
        let _ = window.destroy();
        return Err("debug capture protection unavailable".into());
    }
    let _ = window.set_ignore_cursor_events(true);

    // Initial display goes through the same overlap check as subsequent moves.
    lock_state().applied_anti_capture = Some(options.anti_capture);
    Ok(window)
}

/// 关闭并销毁调试悬浮窗及本地 UDP 遥测接收器（应用退出或总开关关闭时调用）
pub fn destroy_overlay(app: &AppHandle) {
    {
        let mut st = lock_state();
        stop_tracker_locked(&mut st);
        st.options.enabled = false;
        st.options.visible = false;
        st.geometry.reset();
        st.dragging = false;
        st.hidden_by_minimize = false;
        st.applied_anti_capture = None;
        st.last_anchor = None;
        st.last_placed = None;
    }
    set_telemetry_consumer(app, TelemetryConsumer::DebugOverlay, false);
    if let Some(window) = app.get_webview_window(OVERLAY_WINDOW_LABEL) {
        let _ = window.destroy();
    }
}

/// 同步独立调试悬浮窗的配置与显示状态（必须为 async，避免在 Windows WebView2 主线程回调中建窗死锁）
#[tauri::command]
pub async fn sync_debug_overlay(
    app: AppHandle,
    options: DebugOverlayOptions,
) -> Result<(), String> {
    // 悬浮窗依赖 Windows 的 WDA 截图排除与 Win32 命中测试；非 Windows 平台不创建窗口也不启动 UDP 接收。
    if !cfg!(target_os = "windows") {
        destroy_overlay(&app);
        return Ok(());
    }

    let should_exist = options.enabled;
    let should_show = options.enabled && options.visible;

    let (effective_options, need_affinity_update) = {
        let mut st = lock_state();
        apply_synced_options(&mut st, options.clone());
        if !should_show {
            stop_tracker_locked(&mut st);
            st.hidden_by_minimize = false;
            st.last_placed = None;
        }
        let need_affinity_update = st.applied_anti_capture != Some(st.options.anti_capture);
        (st.options.clone(), need_affinity_update)
    };

    crate::debug_trace::set_island(should_exist && effective_options.island);
    if !should_exist {
        destroy_overlay(&app);
        return Ok(());
    }

    set_telemetry_consumer(&app, TelemetryConsumer::DebugOverlay, true);

    if !should_show {
        if let Some(window) = app.get_webview_window(OVERLAY_WINDOW_LABEL) {
            win32_overlay::hide_window(&window);
        }
        return Ok(());
    }

    #[cfg(windows)]
    if effective_options.island || app.get_webview_window(OVERLAY_WINDOW_LABEL).is_none() {
        ensure_tracker_running(&app);
        return Ok(());
    }

    let window = if let Some(existing) = app.get_webview_window(OVERLAY_WINDOW_LABEL) {
        if need_affinity_update {
            let applied = win32_overlay::configure_overlay_window(
                &existing,
                "debug_overlay",
                effective_options.anti_capture,
            );
            if !applied && effective_options.anti_capture {
                win32_overlay::hide_window(&existing);
                let _ = existing.destroy();
                return Err("debug capture protection unavailable".into());
            }
            let mut st = lock_state();
            st.applied_anti_capture = Some(effective_options.anti_capture);
        }
        existing
    } else {
        create_overlay_window(&app, &effective_options)?
    };

    let _ = window.set_focusable(false);
    let _ = window.emit("debug-overlay-options", &effective_options);

    reposition_overlay_window(&window, true);
    ensure_tracker_running(&app);
    Ok(())
}

/// 由调试悬浮窗页面根据自然 CSS 尺寸与有效像素倍率更新原生窗口物理尺寸
#[tauri::command]
pub async fn set_debug_overlay_size(
    app: AppHandle,
    width: f64,
    height: f64,
    header_height: Option<f64>,
    pixel_ratio: Option<f64>,
) -> Result<OverlaySizeResult, String> {
    let window = app.get_webview_window(OVERLAY_WINDOW_LABEL);
    let measurement = Measurement::read(window.as_ref(), width, height, header_height, pixel_ratio);
    let scale = measurement.scale;

    let (resolved, changed) = {
        let mut st = lock_state();
        let header = st.options.header_height;
        let (resolved, changed) = measurement.apply(&mut st.geometry, DEBUG_SIZE_LIMITS, header);
        st.options.header_height = resolved.header_css_height;
        (resolved, changed)
    };

    if changed {
        log_geometry_debug("debug_overlay", resolved, scale);
    }

    if let Some(window) = window {
        apply_physical_size_if_needed(&window, resolved.width_px, resolved.height_px, changed);
        reposition_overlay_window(&window, true);
    }

    Ok(build_size_result(resolved, scale))
}

/// 开始手动拖动调试悬浮窗（挂起自动定位）
#[tauri::command]
pub async fn debug_overlay_drag_start(app: AppHandle) -> Result<(), String> {
    {
        let mut st = lock_state();
        if !st.options.enabled || !st.options.visible {
            return Ok(());
        }
        st.begin_drag();
    }
    if let Some(window) = app.get_webview_window(OVERLAY_WINDOW_LABEL) {
        let _ = window.set_ignore_cursor_events(false);
    }
    Ok(())
}

/// 结束手动拖动，回算相对游戏客户区（或目标显示器工作区）左上角的逻辑坐标偏移并通知主窗口持久化
#[tauri::command]
pub async fn debug_overlay_drag_end(
    app: AppHandle,
) -> Result<Option<DebugOverlayDragResult>, String> {
    let Some(id) = lock_state().drag_id() else {
        return Ok(None);
    };
    let Some(window) = app.get_webview_window(OVERLAY_WINDOW_LABEL) else {
        lock_state().end_drag(id);
        return Ok(None);
    };

    #[cfg(windows)]
    if !super::wait_for_drag_end(&window, || lock_state().drag_id() == Some(id)).await {
        lock_state().end_drag(id);
        return Ok(None);
    }

    let scale = sanitize_scale(window.scale_factor().unwrap_or(1.0));
    let (origin_x, origin_y) = window_origin_px(&window).inspect_err(|_| {
        lock_state().end_drag(id);
    })?;
    let (desktop, half_width) = {
        let st = lock_state();
        if st.drag_id() != Some(id) {
            return Ok(None);
        }
        (st.options.desktop, st.geometry.width_px() / 2)
    };
    let anchor = if desktop {
        work_area_for_point(origin_x + half_width, origin_y)
    } else {
        resolve_anchor_rect(Some(&window)).0
    };

    let (rel_x, rel_y, resize_target, layout_event) = {
        let mut st = lock_state();
        if st.options.desktop != desktop || !st.end_drag(id) {
            return Ok(None);
        }
        let outcome = st
            .geometry
            .recompute_for_anchor(DEBUG_SIZE_LIMITS, anchor, scale);
        let width_px = st.geometry.width_px();
        let height_px = st.geometry.height_px();
        let (rx, ry) = if desktop {
            let left = origin_x.clamp(anchor.left, (anchor.right - width_px).max(anchor.left));
            let top = origin_y.clamp(anchor.top, (anchor.bottom - height_px).max(anchor.top));
            (f64::from(left + width_px / 2), f64::from(top))
        } else {
            compute_custom_drag_offset(anchor, origin_x, origin_y, width_px, height_px, scale)
        };
        st.options.position = "custom".to_string();
        st.options.custom_x = Some(rx);
        st.options.custom_y = Some(ry);
        st.last_anchor = Some(anchor);
        st.last_placed = Some((origin_x, origin_y));
        let resize = if outcome.size_changed {
            Some((outcome.resolved.width_px, outcome.resolved.height_px))
        } else {
            None
        };
        let layout = if st.geometry.has_measured_size
            && (outcome.size_changed || outcome.fit_scale_changed || outcome.scale_factor_changed)
        {
            Some(build_layout_event(
                outcome.resolved,
                scale,
                outcome.scale_factor_changed,
            ))
        } else {
            None
        };
        (rx, ry, resize, layout)
    };

    if let Some((w_px, h_px)) = resize_target {
        apply_physical_size_if_needed(&window, w_px, h_px, true);
    }
    if let Some(event) = layout_event {
        let _ = window.emit(OVERLAY_LAYOUT_EVENT, &event);
    }

    let result = DebugOverlayDragResult {
        desktop,
        position: "custom".to_string(),
        custom_x: rel_x,
        custom_y: rel_y,
    };
    let _ = app.emit("debug-overlay-position-changed", &result);
    Ok(Some(result))
}

/// 查询当前调试悬浮窗配置（供副窗口初始化加载）
#[tauri::command]
pub fn get_debug_overlay_options() -> DebugOverlayOptions {
    lock_state().options.clone()
}

/// 查询当前最新遥测状态与缓存日志（供副窗口冷启动瞬间回填）
#[tauri::command]
pub fn get_debug_overlay_snapshot() -> DebugOverlaySnapshot {
    let tb = lock_telemetry();
    DebugOverlaySnapshot {
        udp_port: tb.udp_port,
        latest_state: tb.latest_state.clone(),
        logs: tb.logs.iter().cloned().collect(),
    }
}

/// 接收主窗口转发的运行日志（info / warning / error / focus）并同步到调试悬浮窗
#[tauri::command]
pub fn push_debug_overlay_ui_log(app: AppHandle, entry: serde_json::Value) {
    if !cfg!(target_os = "windows") {
        return;
    }
    let enabled = lock_state().options.enabled;
    if !enabled {
        return;
    }
    if crate::debug_trace::island_visible() {
        return;
    }
    {
        let mut tb = lock_telemetry();
        push_log_entry(&mut tb, entry.clone());
    }
    if let Some(window) = app.get_webview_window(OVERLAY_WINDOW_LABEL) {
        let _ = window.emit("debug-overlay-log", &entry);
    }
}

/// 清空调试悬浮窗内存日志缓冲
#[tauri::command]
pub fn clear_debug_overlay_logs(app: AppHandle) {
    {
        let mut tb = lock_telemetry();
        tb.logs.clear();
    }
    if let Some(window) = app.get_webview_window(OVERLAY_WINDOW_LABEL) {
        let _ = window.emit("debug-overlay-logs-cleared", ());
    }
}

#[cfg(test)]
mod tests {
    use super::super::OverlayGeometryRequest;
    use super::*;

    #[test]
    fn capture_protection_defaults_on_and_accepts_explicit_opt_out() {
        let mut payload = serde_json::json!({"enabled": true, "visible": true});
        let legacy: DebugOverlayOptions = serde_json::from_value(payload.clone()).unwrap();
        assert!(legacy.anti_capture);
        payload["antiCapture"] = false.into();
        let updated: DebugOverlayOptions = serde_json::from_value(payload).unwrap();
        assert!(!updated.anti_capture);
    }

    #[test]
    fn desktop_preserves_centre_and_avoids_foreground_game() {
        let work = ScreenRect { left: -1920, top: -200, right: 0, bottom: 850 };
        let opts = DebugOverlayOptions {
            desktop: true, position: "custom".into(), custom_x: Some(-700.0), custom_y: Some(-80.0),
            ..Default::default()
        };
        let card = compute_debug_anchor_position(work, 590, 420, 1.5, &opts);
        assert_eq!(card, (-995, -80));
        assert_eq!(compute_debug_anchor_position(work, 38, 38, 1.0, &opts), (-719, -80));
        assert!(obscures_game(Some(work), card, 590, 420));
        assert!(!obscures_game(None, card, 590, 420));
        assert!(!obscures_game(Some(work), (0, 0), 590, 420));
        let primary = ScreenRect { left: 0, top: 0, right: 1920, bottom: 1080 };
        assert_eq!(compute_debug_anchor_position(primary, 590, 420, 1.0, &opts), (0, 0));
    }

    #[test]
    fn computes_all_six_presets_and_custom_clamping() {
        let anchor = ScreenRect {
            left: 100,
            top: 50,
            right: 1380,
            bottom: 770,
        };
        let mut opts = DebugOverlayOptions::default();

        // 默认 top-left
        assert_eq!(
            compute_debug_anchor_position(anchor, 460, 260, 1.0, &opts),
            (112, 62)
        );

        opts.position = "top-right".into();
        assert_eq!(
            compute_debug_anchor_position(anchor, 460, 260, 1.0, &opts),
            (908, 62)
        );

        opts.position = "bottom-left".into();
        assert_eq!(
            compute_debug_anchor_position(anchor, 460, 260, 1.0, &opts),
            (112, 498)
        );

        opts.position = "bottom-right".into();
        assert_eq!(
            compute_debug_anchor_position(anchor, 460, 260, 1.0, &opts),
            (908, 498)
        );

        opts.position = "top-center".into();
        assert_eq!(
            compute_debug_anchor_position(anchor, 460, 260, 1.0, &opts),
            (510, 62)
        );

        opts.position = "bottom-center".into();
        assert_eq!(
            compute_debug_anchor_position(anchor, 460, 260, 1.0, &opts),
            (510, 498)
        );

        opts.position = "custom".into();
        opts.custom_x = Some(2000.0);
        opts.custom_y = Some(1500.0);
        assert_eq!(
            compute_debug_anchor_position(anchor, 460, 260, 1.0, &opts),
            (920, 510)
        );
    }

    #[test]
    fn only_the_current_visible_drag_can_finish_once() {
        let mut st = OverlayState::default();
        let options = DebugOverlayOptions {
            enabled: true,
            visible: true,
            ..Default::default()
        };
        apply_synced_options(&mut st, options.clone());
        st.begin_drag();
        let first = st.drag_id().unwrap();
        st.begin_drag();
        let second = st.drag_id().unwrap();
        assert!(!st.end_drag(first));
        apply_synced_options(&mut st, options.clone());
        assert!(st.end_drag(second));
        assert!(!st.end_drag(second));

        for changed in [
            DebugOverlayOptions {
                desktop: true,
                ..options.clone()
            },
            DebugOverlayOptions {
                enabled: false,
                ..options.clone()
            },
            DebugOverlayOptions {
                visible: false,
                ..options.clone()
            },
        ] {
            st.begin_drag();
            let id = st.drag_id().unwrap();
            apply_synced_options(&mut st, changed);
            apply_synced_options(&mut st, options.clone());
            assert!(!st.end_drag(id));
        }
    }

    #[test]
    fn sync_options_preserves_measured_header_height_and_hitbox() {
        let mut st = OverlayState::default();
        let anchor = ScreenRect {
            left: 0,
            top: 0,
            right: 1920,
            bottom: 1040,
        };
        st.geometry.apply_measurement(
            OverlayGeometryRequest {
                css_width: 460.0,
                css_height: 540.0,
                header_css_height: 40.0,
                pixel_ratio: 1.5,
            },
            DEBUG_SIZE_LIMITS,
            anchor,
            1.25,
        );
        assert_eq!(st.geometry.header_height_px(), 60);

        apply_synced_options(
            &mut st,
            DebugOverlayOptions {
                enabled: true,
                visible: true,
                header_height: 36.0,
                ..Default::default()
            },
        );
        assert_eq!(st.options.header_height, 40.0);
        assert_eq!(st.geometry.header_height_px(), 60);
    }

    #[test]
    fn harvest_does_not_replace_fishing_telemetry() {
        let mut buf = TelemetryBuffer::default();
        let (kind, _) = ingest_udp_packet(&mut buf, br#"{"kind":"harvest","scene":"insect"}"#);
        assert_eq!(kind, PacketKind::Harvest);
        assert!(buf.latest_state.is_none());
        assert!(buf.logs.is_empty());
    }

    #[test]
    fn ingests_udp_state_and_bounds_log_ring_buffer() {
        let mut buf = TelemetryBuffer::default();
        let (k1, v1) = ingest_udp_packet(&mut buf, b"not-json");
        assert_eq!(k1, PacketKind::Ignored);
        assert!(v1.is_none());

        let (k2, v2) = ingest_udp_packet(
            &mut buf,
            br#"{"v":1,"kind":"state","phase":"reeling","running":true}"#,
        );
        assert_eq!(k2, PacketKind::State);
        assert!(v2.is_some());
        assert_eq!(
            buf.latest_state
                .as_ref()
                .and_then(|s| s.get("phase"))
                .and_then(|v| v.as_str()),
            Some("reeling")
        );

        for i in 0..(MAX_BUFFERED_LOGS + 25) {
            let pkt = format!(r#"{{"v":1,"kind":"log","seq":{i},"message":"msg-{i}"}}"#);
            let (kind, _) = ingest_udp_packet(&mut buf, pkt.as_bytes());
            assert_eq!(kind, PacketKind::Log);
        }
        assert_eq!(buf.logs.len(), MAX_BUFFERED_LOGS);
        assert_eq!(
            buf.logs
                .front()
                .and_then(|v| v.get("seq"))
                .and_then(|v| v.as_u64()),
            Some(25)
        );
    }

    #[test]
    fn udp_generation_guards_endpoint_file_against_stale_thread_cleanup() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "obsyc-debug-overlay-test-{}-{unique}",
            std::process::id()
        ));
        let ep_path = dir.join(ENDPOINT_FILENAME);

        let mut buf = TelemetryBuffer::default();
        let stop1 = Arc::new(AtomicBool::new(false));
        let gen1 = activate_udp_session(&mut buf, 51001, stop1.clone(), Some(&ep_path));
        assert!(ep_path.exists());
        let first_doc: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&ep_path).unwrap()).unwrap();
        assert_eq!(first_doc["port"].as_u64(), Some(51001));
        assert_eq!(first_doc["generation"].as_u64(), Some(gen1));

        // 模拟快速关闭再重开：停用会话 1 并立即启动会话 2（此时旧线程 1 尚未从 recv_from 醒来）
        assert!(deactivate_udp_session(&mut buf, Some(&ep_path)));
        assert!(stop1.load(Ordering::Acquire));
        assert!(!ep_path.exists());

        let stop2 = Arc::new(AtomicBool::new(false));
        let gen2 = activate_udp_session(&mut buf, 51002, stop2.clone(), Some(&ep_path));
        assert!(gen2 > gen1);
        assert!(ep_path.exists());

        // 旧线程 1 延迟 200ms 后退出：不得误删会话 2 的 endpoint 文件或清空其端口状态
        assert!(!cleanup_exited_udp_session(&mut buf, gen1, Some(&ep_path)));
        assert!(ep_path.exists());
        assert_eq!(buf.udp_port, Some(51002));
        assert_eq!(buf.active_generation, Some(gen2));
        let second_doc: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&ep_path).unwrap()).unwrap();
        assert_eq!(second_doc["port"].as_u64(), Some(51002));
        assert_eq!(second_doc["generation"].as_u64(), Some(gen2));

        // 若活动线程 2 自身异常退出，则应正常清理属于自己的 endpoint 文件
        assert!(cleanup_exited_udp_session(&mut buf, gen2, Some(&ep_path)));
        assert!(!ep_path.exists());
        assert_eq!(buf.udp_port, None);
        assert_eq!(buf.active_generation, None);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn diagnostics_survive_both_overlay_windows_closing() {
        let mut buf = TelemetryBuffer::default();
        assert!(update_telemetry_consumer_locked(&mut buf, TelemetryConsumer::Diagnostics, true, None));
        for consumer in [TelemetryConsumer::DebugOverlay, TelemetryConsumer::FishingIsland] {
            assert!(update_telemetry_consumer_locked(&mut buf, consumer, true, None));
            assert!(update_telemetry_consumer_locked(&mut buf, consumer, false, None));
        }
        assert!(!update_telemetry_consumer_locked(&mut buf, TelemetryConsumer::Diagnostics, false, None));
    }

    #[test]
    fn shared_udp_consumers_deactivate_only_when_both_stop_regardless_of_order() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "obsyc-debug-consumers-test-{}-{unique}",
            std::process::id()
        ));
        let ep_path = dir.join(ENDPOINT_FILENAME);

        let mut buf = TelemetryBuffer::default();
        assert!(!buf.any_consumer_active());

        // 开启两个消费者并激活 UDP 会话
        assert!(update_telemetry_consumer_locked(
            &mut buf,
            TelemetryConsumer::DebugOverlay,
            true,
            Some(&ep_path),
        ));
        assert!(update_telemetry_consumer_locked(
            &mut buf,
            TelemetryConsumer::FishingIsland,
            true,
            Some(&ep_path),
        ));
        let stop = Arc::new(AtomicBool::new(false));
        activate_udp_session(&mut buf, 51010, stop.clone(), Some(&ep_path));
        assert!(ep_path.exists());

        // 先停调试浮窗：灵动岛仍在消费，会话与端点文件保持活动
        assert!(update_telemetry_consumer_locked(
            &mut buf,
            TelemetryConsumer::DebugOverlay,
            false,
            Some(&ep_path),
        ));
        assert!(!stop.load(Ordering::Acquire));
        assert!(ep_path.exists());
        assert!(buf.active_generation.is_some());

        // 再停灵动岛：无活跃消费者，立即停用会话并删除端点文件
        assert!(!update_telemetry_consumer_locked(
            &mut buf,
            TelemetryConsumer::FishingIsland,
            false,
            Some(&ep_path),
        ));
        assert!(stop.load(Ordering::Acquire));
        assert!(!ep_path.exists());
        assert!(buf.active_generation.is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn lock_unpoisoned_recovers_state_after_panic_without_touching_globals() {
        let local = Mutex::new(OverlayState::default());
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut guard = lock_unpoisoned(&local);
            guard.dragging = true;
            panic!("simulate poisoned local overlay mutex");
        }))
        .is_err());
        assert!(local.lock().is_err());

        let mut recovered = lock_unpoisoned(&local);
        assert!(recovered.dragging);
        recovered.dragging = false;
        assert!(!recovered.dragging);
    }
}

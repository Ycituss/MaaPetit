//! 独立透明悬浮窗（钓鱼日报 / 调试悬浮窗）共享的 DPI 缩放、几何布局与 Win32 辅助模块
//!
//! 职责：
//! 1. 统一把前端自然 CSS 尺寸与实际渲染倍率 (`pixel_ratio`) 换算为原生窗口物理像素，
//!    避免 `LogicalSize` 与 WebView2 有效渲染倍率（如系统文本放大、自定义缩放、异 DPI 跨屏）失配；
//! 2. 仅在真实可用物理区域确实放不下时计算等比 `fit_scale` 适配，并在可用区域恢复后自动回到 `1.0`；
//! 3. 用已应用的物理宽高与物理抬头高度驱动锚定定位、拖动偏移与标题栏鼠标命中热区，
//!    避免物理像素沿用旧逻辑上限或被周期性配置同步覆写；
//! 4. 封装 Per-Monitor DPI 感知的游戏窗口探测、显示器工作区解析、截图排除与穿透辅助。

#[cfg(windows)]
pub(crate) mod island;
pub(super) mod debug;
pub(crate) use debug::diagnostics;
pub(super) mod fishing;
pub(super) mod radiant;
pub(super) mod star_order;
#[cfg(windows)]
pub(super) mod story_auction;
#[cfg(windows)]
pub(in crate::commands) mod z_order;

pub(crate) fn close(app: &AppHandle) {
    #[cfg(windows)]
    story_auction::close(app);
    radiant::close(app);
    star_order::close(app);
    destroy_fishing_overlay(app);
    destroy_debug_overlay(app);
}

use debug::destroy_overlay as destroy_debug_overlay;
use fishing::window::destroy_overlay as destroy_fishing_overlay;
use serde::Serialize;
use tauri::{AppHandle, PhysicalSize, WebviewWindow};
use win32_overlay::{
    cursor_in_header, cursor_in_window,
    desktop_work_area_preferring_non_game, is_alt_pressed, probe_game_window, window_rect,
    work_area_for_point, work_area_for_window,
};
use HitArea::{Header, Log};
use OverlayAnchor::{DesktopFree, GameActive, GameMinimized, GameNotReady, NoGameWindow};

pub(crate) const FISHING_OVERLAY_WINDOW_LABEL: &str = "fishing-overlay";

const OVERLAY_ANCHOR_MARGIN_LOGICAL: f64 = 12.0;
const MIN_OVERLAY_FIT_SCALE: f64 = 0.35;
const MIN_PIXEL_RATIO: f64 = 0.5;
const MAX_PIXEL_RATIO: f64 = 8.0;

fn default_anti_capture() -> bool {
    true
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ScreenRect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

impl ScreenRect {
    fn width(self) -> i32 {
        (self.right - self.left).max(1)
    }

    fn height(self) -> i32 {
        (self.bottom - self.top).max(1)
    }
}

/// 逻辑（CSS）维度的合法范围约束。
///
/// 注意：只约束物理换算前的自然 CSS 维度，绝不用逻辑上限去截断高分屏/文本放大后的物理像素。
#[derive(Debug, Clone, Copy)]
struct OverlaySizeLimits {
    pub min_css_width: f64,
    pub max_css_width: f64,
    pub min_css_height: f64,
    pub max_css_height: f64,
    pub min_header_css_height: f64,
    pub max_header_css_height: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct OverlayGeometryRequest {
    pub css_width: f64,
    pub css_height: f64,
    pub header_css_height: f64,
    pub pixel_ratio: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct ResolvedOverlayGeometry {
    pub css_width: f64,
    pub css_height: f64,
    pub header_css_height: f64,
    pub pixel_ratio: f64,
    pub fit_scale: f64,
    pub width_px: u32,
    pub height_px: u32,
    pub header_height_px: u32,
    pub available_width_px: u32,
    pub available_height_px: u32,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub(in crate::commands) struct OverlaySizeResult {
    pub applied_width_px: u32,
    pub applied_height_px: u32,
    pub applied_header_height_px: u32,
    pub available_width_px: u32,
    pub available_height_px: u32,
    pub fit_scale: f64,
    pub window_scale_factor: f64,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
struct OverlayLayoutEvent {
    pub applied_width_px: u32,
    pub applied_height_px: u32,
    pub applied_header_height_px: u32,
    pub available_width_px: u32,
    pub available_height_px: u32,
    pub fit_scale: f64,
    pub window_scale_factor: f64,
    pub resync_requested: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct AnchorRecomputeOutcome {
    pub resolved: ResolvedOverlayGeometry,
    pub size_changed: bool,
    pub fit_scale_changed: bool,
    pub scale_factor_changed: bool,
}

/// 独立保存的悬浮窗测量与物理几何状态，与用户配置选项解耦，防止 `sync_*_overlay` 覆写实测尺寸与抬头高度。
#[derive(Debug, Clone)]
struct OverlayGeometryState {
    default_css_width: f64,
    default_css_height: f64,
    default_header_css_height: f64,
    pub has_measured_size: bool,
    pub last_request: OverlayGeometryRequest,
    pub resolved: ResolvedOverlayGeometry,
    pub last_scale_factor: Option<f64>,
}

impl OverlayGeometryState {
    fn new(
        default_css_width: f64,
        default_css_height: f64,
        default_header_css_height: f64,
    ) -> Self {
        let req = OverlayGeometryRequest {
            css_width: default_css_width,
            css_height: default_css_height,
            header_css_height: default_header_css_height,
            pixel_ratio: 1.0,
        };
        let resolved = ResolvedOverlayGeometry {
            css_width: default_css_width,
            css_height: default_css_height,
            header_css_height: default_header_css_height,
            pixel_ratio: 1.0,
            fit_scale: 1.0,
            width_px: default_css_width.ceil().max(1.0) as u32,
            height_px: default_css_height.ceil().max(1.0) as u32,
            header_height_px: default_header_css_height.ceil().max(1.0) as u32,
            available_width_px: 1920,
            available_height_px: 1040,
        };
        Self {
            default_css_width,
            default_css_height,
            default_header_css_height,
            has_measured_size: false,
            last_request: req,
            resolved,
            last_scale_factor: None,
        }
    }

    fn reset(&mut self) {
        *self = Self::new(
            self.default_css_width,
            self.default_css_height,
            self.default_header_css_height,
        );
    }

    fn apply_measurement(
        &mut self,
        req: OverlayGeometryRequest,
        limits: OverlaySizeLimits,
        available: ScreenRect,
        window_scale_factor: f64,
    ) -> (ResolvedOverlayGeometry, bool) {
        let next = resolve_overlay_geometry(req, limits, available);
        let changed = !self.has_measured_size
            || self.resolved.width_px != next.width_px
            || self.resolved.height_px != next.height_px
            || self.resolved.header_height_px != next.header_height_px
            || (self.resolved.fit_scale - next.fit_scale).abs() > 1e-4;

        self.has_measured_size = true;
        self.last_request = OverlayGeometryRequest {
            css_width: next.css_width,
            css_height: next.css_height,
            header_css_height: next.header_css_height,
            pixel_ratio: next.pixel_ratio,
        };
        self.resolved = next;
        self.last_scale_factor = Some(sanitize_scale(window_scale_factor));
        (next, changed)
    }

    fn recompute_for_anchor(
        &mut self,
        limits: OverlaySizeLimits,
        available: ScreenRect,
        window_scale_factor: f64,
    ) -> AnchorRecomputeOutcome {
        let safe_scale = sanitize_scale(window_scale_factor);
        let scale_factor_changed = self
            .last_scale_factor
            .is_some_and(|prev| (prev - safe_scale).abs() > 0.01);
        self.last_scale_factor = Some(safe_scale);

        let req = if self.has_measured_size {
            self.last_request
        } else {
            OverlayGeometryRequest {
                css_width: self.default_css_width,
                css_height: self.default_css_height,
                header_css_height: self.default_header_css_height,
                pixel_ratio: safe_scale,
            }
        };

        let next = resolve_overlay_geometry(req, limits, available);
        let size_changed =
            self.resolved.width_px != next.width_px || self.resolved.height_px != next.height_px;
        let fit_scale_changed = (self.resolved.fit_scale - next.fit_scale).abs() > 1e-4;
        self.resolved = next;

        AnchorRecomputeOutcome {
            resolved: next,
            size_changed,
            fit_scale_changed,
            scale_factor_changed,
        }
    }

    fn header_height_px(&self) -> i32 {
        self.resolved.header_height_px.max(1) as i32
    }

    fn width_px(&self) -> i32 {
        self.resolved.width_px.max(1) as i32
    }

    fn height_px(&self) -> i32 {
        self.resolved.height_px.max(1) as i32
    }
}

fn sanitize_f64(value: f64, fallback: f64) -> f64 {
    if value.is_finite() {
        value
    } else {
        fallback
    }
}

fn sanitize_scale(scale: f64) -> f64 {
    sanitize_f64(scale, 1.0).clamp(MIN_PIXEL_RATIO, MAX_PIXEL_RATIO)
}

fn resolve_overlay_geometry(
    req: OverlayGeometryRequest,
    limits: OverlaySizeLimits,
    available: ScreenRect,
) -> ResolvedOverlayGeometry {
    let css_w = sanitize_f64(req.css_width, limits.min_css_width)
        .clamp(limits.min_css_width, limits.max_css_width);
    let css_h = sanitize_f64(req.css_height, limits.min_css_height)
        .clamp(limits.min_css_height, limits.max_css_height);
    let header_css_h = sanitize_f64(req.header_css_height, limits.min_header_css_height)
        .clamp(limits.min_header_css_height, limits.max_header_css_height)
        .min(css_h);
    let pixel_ratio = sanitize_scale(req.pixel_ratio);

    let avail_w = available.width().max(1) as u32;
    let avail_h = available.height().max(1) as u32;

    let desired_w_f = css_w * pixel_ratio;
    let desired_h_f = css_h * pixel_ratio;
    let desired_w_px = desired_w_f.ceil().max(1.0) as u32;
    let desired_h_px = desired_h_f.ceil().max(1.0) as u32;

    let (fit_scale, width_px, height_px) = if desired_w_px <= avail_w && desired_h_px <= avail_h {
        (1.0, desired_w_px, desired_h_px)
    } else {
        // 仅在可用物理区域确实放不下时才等比缩小，且保证向上取整后也不越出可用区域。
        let scale_w = (avail_w as f64) / desired_w_f.max(1.0);
        let scale_h = (avail_h as f64) / desired_h_f.max(1.0);
        let mut fit = scale_w.min(scale_h).clamp(MIN_OVERLAY_FIT_SCALE, 1.0);

        if (desired_w_f * fit).ceil() as u32 > avail_w && avail_w > 1 {
            fit = fit.min(((avail_w - 1) as f64 / desired_w_f).max(MIN_OVERLAY_FIT_SCALE));
        }
        if (desired_h_f * fit).ceil() as u32 > avail_h && avail_h > 1 {
            fit = fit.min(((avail_h - 1) as f64 / desired_h_f).max(MIN_OVERLAY_FIT_SCALE));
        }

        let w_px = ((desired_w_f * fit).ceil().max(1.0) as u32).min(avail_w);
        let h_px = ((desired_h_f * fit).ceil().max(1.0) as u32).min(avail_h);
        (fit, w_px, h_px)
    };

    let header_height_px =
        ((header_css_h * fit_scale * pixel_ratio).ceil().max(1.0) as u32).min(height_px);

    ResolvedOverlayGeometry {
        css_width: css_w,
        css_height: css_h,
        header_css_height: header_css_h,
        pixel_ratio,
        fit_scale,
        width_px,
        height_px,
        header_height_px,
        available_width_px: avail_w,
        available_height_px: avail_h,
    }
}

fn build_size_result(
    resolved: ResolvedOverlayGeometry,
    window_scale_factor: f64,
) -> OverlaySizeResult {
    OverlaySizeResult {
        applied_width_px: resolved.width_px,
        applied_height_px: resolved.height_px,
        applied_header_height_px: resolved.header_height_px,
        available_width_px: resolved.available_width_px,
        available_height_px: resolved.available_height_px,
        fit_scale: resolved.fit_scale,
        window_scale_factor: sanitize_scale(window_scale_factor),
    }
}

fn build_layout_event(
    resolved: ResolvedOverlayGeometry,
    window_scale_factor: f64,
    resync_requested: bool,
) -> OverlayLayoutEvent {
    OverlayLayoutEvent {
        applied_width_px: resolved.width_px,
        applied_height_px: resolved.height_px,
        applied_header_height_px: resolved.header_height_px,
        available_width_px: resolved.available_width_px,
        available_height_px: resolved.available_height_px,
        fit_scale: resolved.fit_scale,
        window_scale_factor: sanitize_scale(window_scale_factor),
        resync_requested,
    }
}

/// 仅记录纯数值几何诊断，不输出窗口标题、路径、账号或 UID 等隐私信息。
fn log_geometry_debug(label: &str, resolved: ResolvedOverlayGeometry, window_scale_factor: f64) {
    let safe_scale = sanitize_scale(window_scale_factor);
    if (resolved.pixel_ratio - safe_scale).abs() > 0.02 || resolved.fit_scale < 0.999 {
        log::debug!(
            "{label}: css={:.1}x{:.1} hdr={:.1} dpr={:.3} win_scale={:.3} fit={:.3} -> phys={}x{} hdr_px={} avail={}x{}",
            resolved.css_width,
            resolved.css_height,
            resolved.header_css_height,
            resolved.pixel_ratio,
            safe_scale,
            resolved.fit_scale,
            resolved.width_px,
            resolved.height_px,
            resolved.header_height_px,
            resolved.available_width_px,
            resolved.available_height_px,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_anchor_position(
    anchor: ScreenRect,
    width_px: i32,
    height_px: i32,
    scale: f64,
    position: &str,
    default_position: &str,
    custom_x: Option<f64>,
    custom_y: Option<f64>,
) -> (i32, i32) {
    let safe_scale = sanitize_scale(scale);
    let margin = (OVERLAY_ANCHOR_MARGIN_LOGICAL * safe_scale).round() as i32;
    let max_x = (anchor.right - width_px).max(anchor.left);
    let max_y = (anchor.bottom - height_px).max(anchor.top);

    let effective_pos = match position {
        "top-left" | "top-right" | "bottom-left" | "bottom-right" | "top-center"
        | "bottom-center" | "custom" => position,
        _ => default_position,
    };

    let (raw_x, raw_y) = match effective_pos {
        "top-left" => (anchor.left + margin, anchor.top + margin),
        "bottom-left" => (anchor.left + margin, anchor.bottom - height_px - margin),
        "bottom-right" => (
            anchor.right - width_px - margin,
            anchor.bottom - height_px - margin,
        ),
        "top-center" => (
            anchor.left + (anchor.width() - width_px) / 2,
            anchor.top + margin,
        ),
        "bottom-center" => (
            anchor.left + (anchor.width() - width_px) / 2,
            anchor.bottom - height_px - margin,
        ),
        "custom" => {
            if let (Some(cx), Some(cy)) = (custom_x, custom_y) {
                (
                    anchor.left + (sanitize_f64(cx, 0.0) * safe_scale).round() as i32,
                    anchor.top + (sanitize_f64(cy, 0.0) * safe_scale).round() as i32,
                )
            } else if default_position == "top-left" {
                (anchor.left + margin, anchor.top + margin)
            } else {
                (anchor.right - width_px - margin, anchor.top + margin)
            }
        }
        // top-right
        _ => (anchor.right - width_px - margin, anchor.top + margin),
    };

    (
        raw_x.clamp(anchor.left, max_x),
        raw_y.clamp(anchor.top, max_y),
    )
}

fn compute_custom_drag_offset(
    anchor: ScreenRect,
    origin_x: i32,
    origin_y: i32,
    width_px: i32,
    height_px: i32,
    scale: f64,
) -> (f64, f64) {
    let safe_scale = sanitize_scale(scale);
    let max_x = (anchor.right - width_px).max(anchor.left);
    let max_y = (anchor.bottom - height_px).max(anchor.top);
    let clamped_x = origin_x.clamp(anchor.left, max_x);
    let clamped_y = origin_y.clamp(anchor.top, max_y);
    (
        ((clamped_x - anchor.left) as f64 / safe_scale).round(),
        ((clamped_y - anchor.top) as f64 / safe_scale).round(),
    )
}

/// 当目标物理尺寸与窗口当前实际物理尺寸不一致时，下发 `PhysicalSize`。
///
/// 即使逻辑缓存未变，若 `tao` 在 `WM_DPICHANGED`（如关闭「拖动时显示窗口内容」）时跳过了原生缩放，
/// 仍会通过比较 `window.inner_size()` 补发精确物理尺寸。
fn apply_physical_size_if_needed(
    window: &WebviewWindow,
    width_px: u32,
    height_px: u32,
    force: bool,
) {
    let target = PhysicalSize::new(width_px.max(1), height_px.max(1));
    let actual_matches = window
        .inner_size()
        .map(|sz| sz.width == target.width && sz.height == target.height)
        .unwrap_or(false);
    if force || !actual_matches {
        let _ = window.set_size(target);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OverlayAnchor {
    GameActive(ScreenRect),
    GameMinimized(ScreenRect),
    GameNotReady(ScreenRect),
    NoGameWindow(ScreenRect),
    DesktopFree {
        work_area: ScreenRect,
        game_foreground_rect: Option<ScreenRect>,
    },
}

impl OverlayAnchor {
    fn rect(self) -> ScreenRect {
        match self {
            GameActive(rect)
            | GameMinimized(rect)
            | GameNotReady(rect)
            | NoGameWindow(rect)
            | DesktopFree {
                work_area: rect, ..
            } => rect,
        }
    }
}

fn rects_overlap(a: ScreenRect, b: ScreenRect) -> bool {
    a.left < b.right && b.left < a.right && a.top < b.bottom && b.top < a.bottom
}

fn resolve_overlay_anchor(window: Option<&WebviewWindow>) -> OverlayAnchor {
    if let Some(game) = probe_game_window() {
        if game.minimized {
            return GameMinimized(work_area_for_window(window));
        }
        if let Some(rect) = game.client_rect {
            return GameActive(rect);
        }
        // 游戏窗口存在但客户区尚未就绪（如启动过渡期 < 320x200），单独标记以便钓鱼窗隐藏而调试窗保留工作区回退
        return GameNotReady(work_area_for_window(window));
    }
    NoGameWindow(work_area_for_window(window))
}

/// 电脑桌面自由放置模式的锚点解析：
/// - 若存在已保存的桌面自定义绝对坐标（或刚结束拖动时的落点），使用该点所属（或最近）显示器的工作区；
/// - 否则使用桌面工作区（多屏下优先选择非游戏窗口所在的副屏工作区）；
/// - 同时记录游戏窗口处于前台时的客户区矩形，便于在不重叠时常驻、重叠前台游戏画面时自动避让隐藏。
fn resolve_desktop_overlay_anchor(
    window: Option<&WebviewWindow>,
    custom_point: Option<(i32, i32)>,
) -> OverlayAnchor {
    // Custom placement already selects a monitor. Only the foreground window
    // can obscure the game, so no need to enumerate every top-level window.
    if let Some((px, py)) = custom_point {
        return DesktopFree {
            work_area: work_area_for_point(px, py),
            game_foreground_rect: win32_overlay::foreground_game_rect(),
        };
    }
    let game = probe_game_window();
    let game_foreground_rect = game
        .as_ref()
        .filter(|g| !g.minimized && g.is_foreground)
        .and_then(|g| g.client_rect);
    let game_hwnd = game.as_ref().and_then(|g| (g.hwnd != 0).then_some(g.hwnd));
    let work_area = desktop_work_area_preferring_non_game(window, game_hwnd);
    DesktopFree {
        work_area,
        game_foreground_rect,
    }
}

fn anchor_to_debug_rect(anchor: OverlayAnchor) -> (ScreenRect, bool) {
    match anchor {
        GameActive(rect) => (rect, false),
        GameMinimized(work) => (work, true),
        GameNotReady(work) | NoGameWindow(work) | DesktopFree { work_area: work, .. } => {
            (work, false)
        }
    }
}

fn resolve_anchor_rect(window: Option<&WebviewWindow>) -> (ScreenRect, bool) {
    anchor_to_debug_rect(resolve_overlay_anchor(window))
}

// Tao posts WM_NCLBUTTONDOWN. startDragging can return before Windows even
// enters the move loop. Never hold the overlay state lock across an await.
#[cfg(windows)]
async fn wait_for_drag_end(window: &WebviewWindow, is_current: impl Fn() -> bool) -> bool {
    use std::time::{Duration, Instant};
    use winsafe::{co, GetAsyncKeyState, GetGUIThreadInfo, GetSystemMetrics, HWND};

    let hwnd = match window.hwnd() {
        // SAFETY: Tauri owns this HWND. We only query its thread and compare handles.
        Ok(raw) => unsafe { HWND::from_ptr(raw.0) },
        Err(_) => return false,
    };
    let (thread, _) = hwnd.GetWindowThreadProcessId();
    if thread == 0 {
        return false;
    }
    // GetAsyncKeyState uses physical buttons even when Windows swaps them.
    let primary = if GetSystemMetrics(co::SM::SWAPBUTTON) != 0 {
        co::VK::RBUTTON
    } else {
        co::VK::LBUTTON
    };
    let mut last_active = Instant::now();
    while is_current() {
        let pressed = GetAsyncKeyState(primary);
        let Ok(info) = GetGUIThreadInfo(thread) else {
            return false;
        };
        if pressed || info.hwndMoveSize == hwnd {
            last_active = Instant::now();
        } else if info.hwndCapture != hwnd {
            return true;
        } else if last_active.elapsed() >= Duration::from_secs(2) {
            // Capture can precede the move loop. If capture alone sticks after
            // a failed start, abandon the gesture without saving a partial move.
            return false;
        }
        tokio::time::sleep(Duration::from_millis(16)).await;
    }
    false
}

fn window_origin_px(window: &WebviewWindow) -> Result<(i32, i32), String> {
    if let Some(rect) = window_rect(window) {
        return Ok((rect.left, rect.top));
    }
    let outer = window
        .outer_position()
        .map_err(|e| format!("读取悬浮窗位置失败: {e}"))?;
    Ok((outer.x, outer.y))
}

#[cfg(any(windows, test))]
fn matches_game_window(class_name: &str, title: &str) -> bool {
    if !matches!(class_name, "UnityWndClass" | "UnrealWindow") {
        return false;
    }
    let title = title.trim();
    if title == "星布谷地" {
        return true;
    }
    // 与 interface.json 的 Petit\s*Planet 一致，仅允许两个单词之间出现可选空白。
    let Some((first, rest)) = title.split_at_checked("Petit".len()) else {
        return false;
    };
    first.eq_ignore_ascii_case("Petit") && rest.trim_start().eq_ignore_ascii_case("Planet")
}

#[cfg(test)]
mod game_window_tests {
    use super::matches_game_window;

    #[test]
    fn accepts_domestic_and_international_game_titles() {
        for class in ["UnityWndClass", "UnrealWindow"] {
            for title in [
                "星布谷地",
                "PetitPlanet",
                "Petit Planet",
                "  PETIT \t planet  ",
                "petitplanet",
            ] {
                assert!(matches_game_window(class, title), "{class}: {title:?}");
            }
        }
    }

    #[test]
    fn rejects_unrelated_windows_and_partial_titles() {
        assert!(!matches_game_window("OtherWindow", "PetitPlanet"));
        for title in [
            "",
            "Petit",
            "PetitPlanet Launcher",
            "Pe titPlanet",
            "星布谷地启动器",
        ] {
            assert!(!matches_game_window("UnityWndClass", title), "{title:?}");
        }
    }
}

#[cfg(target_os = "windows")]
mod win32_overlay {
    use super::{matches_game_window, ScreenRect};
    use std::ffi::c_void;
    use tauri::WebviewWindow;

    const WDA_NONE: u32 = 0;
    const WDA_EXCLUDEFROMCAPTURE: u32 = 0x0000_0011;
    const SPI_GETWORKAREA: u32 = 0x0030;
    const MONITOR_DEFAULTTONEAREST: u32 = 2;
    const VK_MENU: i32 = 0x12;
    const DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2: isize = -4;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct Rect {
        left: i32,
        top: i32,
        right: i32,
        bottom: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct Point {
        x: i32,
        y: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct MonitorInfo {
        cb_size: u32,
        _rc_monitor: Rect,
        rc_work: Rect,
        _dw_flags: u32,
    }

    impl Default for MonitorInfo {
        fn default() -> Self {
            Self {
                cb_size: size_of::<Self>() as u32,
                _rc_monitor: Rect::default(),
                rc_work: Rect::default(),
                _dw_flags: 0,
            }
        }
    }

    #[link(name = "user32")]
    extern "system" {
        fn SetWindowDisplayAffinity(hwnd: *mut c_void, dw_affinity: u32) -> i32;
        fn EnumWindows(
            lp_enum_func: unsafe extern "system" fn(*mut c_void, isize) -> i32,
            lparam: isize,
        ) -> i32;
        fn IsWindowVisible(hwnd: *mut c_void) -> i32;
        fn IsIconic(hwnd: *mut c_void) -> i32;
        fn GetClassNameW(hwnd: *mut c_void, lp_class_name: *mut u16, n_max_count: i32) -> i32;
        fn GetWindowTextLengthW(hwnd: *mut c_void) -> i32;
        fn GetWindowTextW(hwnd: *mut c_void, lp_string: *mut u16, n_max_count: i32) -> i32;
        fn GetClientRect(hwnd: *mut c_void, lp_rect: *mut Rect) -> i32;
        fn GetWindowRect(hwnd: *mut c_void, lp_rect: *mut Rect) -> i32;
        fn ClientToScreen(hwnd: *mut c_void, lp_point: *mut Point) -> i32;
        fn GetCursorPos(lp_point: *mut Point) -> i32;
        fn GetAsyncKeyState(v_key: i32) -> i16;
        fn SystemParametersInfoW(
            ui_action: u32,
            ui_param: u32,
            pv_param: *mut c_void,
            f_win_ini: u32,
        ) -> i32;
        fn MonitorFromWindow(hwnd: *mut c_void, dw_flags: u32) -> *mut c_void;
        fn MonitorFromPoint(pt: Point, dw_flags: u32) -> *mut c_void;
        fn EnumDisplayMonitors(
            hdc: *mut c_void,
            lprc_clip: *const Rect,
            lpfn_enum: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut Rect, isize) -> i32,
            dw_data: isize,
        ) -> i32;
        fn GetMonitorInfoW(hmonitor: *mut c_void, lpmi: *mut MonitorInfo) -> i32;
        fn GetForegroundWindow() -> *mut c_void;
        fn SetForegroundWindow(hwnd: *mut c_void) -> i32;
        fn SetThreadDpiAwarenessContext(dpi_context: isize) -> isize;
    }

    struct PerMonitorDpiGuard(isize);

    impl PerMonitorDpiGuard {
        fn enter() -> Self {
            let prev =
                unsafe { SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2) };
            Self(prev)
        }
    }

    impl Drop for PerMonitorDpiGuard {
        fn drop(&mut self) {
            if self.0 != 0 {
                unsafe {
                    SetThreadDpiAwarenessContext(self.0);
                }
            }
        }
    }

    pub struct GameWindowAnchor {
        pub hwnd: usize,
        pub minimized: bool,
        pub is_foreground: bool,
        pub client_rect: Option<ScreenRect>,
    }

    unsafe extern "system" fn find_game_window_cb(hwnd: *mut c_void, lparam: isize) -> i32 {
        find_game_window_cb_guarded(hwnd, lparam)
    }

    fn find_game_window_cb_guarded(hwnd: *mut c_void, lparam: isize) -> i32 {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
            find_game_window_cb_inner(hwnd, lparam)
        }))
        .unwrap_or(1)
    }

    unsafe fn find_game_window_cb_inner(hwnd: *mut c_void, lparam: isize) -> i32 {
        if hwnd.is_null() || lparam == 0 {
            return 1;
        }
        if IsWindowVisible(hwnd) == 0 {
            return 1;
        }
        let mut class_buf = [0u16; 128];
        let class_len = GetClassNameW(hwnd, class_buf.as_mut_ptr(), class_buf.len() as i32);
        if class_len <= 0 {
            return 1;
        }
        let class = &class_buf[..class_len as usize];
        let class_name = if class.iter().copied().eq("UnityWndClass".encode_utf16()) {
            "UnityWndClass"
        } else if class.iter().copied().eq("UnrealWindow".encode_utf16()) {
            "UnrealWindow"
        } else {
            return 1;
        };
        let title_len = GetWindowTextLengthW(hwnd);
        if title_len <= 0 || title_len > 256 {
            return 1;
        }
        let mut title_buf = [0u16; 257];
        let copied = GetWindowTextW(hwnd, title_buf.as_mut_ptr(), title_buf.len() as i32);
        if copied <= 0 {
            return 1;
        }
        let title = String::from_utf16_lossy(&title_buf[..copied as usize]);
        if !matches_game_window(class_name, &title) {
            return 1;
        }

        let out = &mut *(lparam as *mut Option<GameWindowAnchor>);
        let minimized = IsIconic(hwnd) != 0;
        let client_rect = if minimized {
            None
        } else {
            let mut crect = Rect::default();
            let mut top_left = Point::default();
            if GetClientRect(hwnd, &mut crect) != 0
                && ClientToScreen(hwnd, &mut top_left) != 0
                && crect.right - crect.left >= 320
                && crect.bottom - crect.top >= 200
            {
                Some(ScreenRect {
                    left: top_left.x,
                    top: top_left.y,
                    right: top_left.x + (crect.right - crect.left),
                    bottom: top_left.y + (crect.bottom - crect.top),
                })
            } else {
                None
            }
        };

        *out = Some(GameWindowAnchor {
            hwnd: hwnd as usize,
            minimized,
            is_foreground: GetForegroundWindow() == hwnd,
            client_rect,
        });
        0
    }

    pub(super) fn probe_game_window() -> Option<GameWindowAnchor> {
        let _dpi = PerMonitorDpiGuard::enter();
        let mut found: Option<GameWindowAnchor> = None;
        unsafe {
            EnumWindows(
                find_game_window_cb,
                (&mut found as *mut Option<GameWindowAnchor>) as isize,
            );
        }
        found
    }

    pub(super) fn foreground_game_rect() -> Option<ScreenRect> {
        let _dpi = PerMonitorDpiGuard::enter();
        let mut found: Option<GameWindowAnchor> = None;
        let foreground = unsafe { GetForegroundWindow() };
        find_game_window_cb_guarded(
            foreground,
            (&mut found as *mut Option<GameWindowAnchor>) as isize,
        );
        found
            .filter(|game| !game.minimized && game.is_foreground)
            .and_then(|game| game.client_rect)
    }

    fn primary_work_area() -> ScreenRect {
        let _dpi = PerMonitorDpiGuard::enter();
        let mut rect = Rect::default();
        let ok = unsafe {
            SystemParametersInfoW(
                SPI_GETWORKAREA,
                0,
                (&mut rect as *mut Rect).cast::<c_void>(),
                0,
            )
        };
        if ok != 0 && rect.right > rect.left && rect.bottom > rect.top {
            ScreenRect {
                left: rect.left,
                top: rect.top,
                right: rect.right,
                bottom: rect.bottom,
            }
        } else {
            ScreenRect {
                left: 0,
                top: 0,
                right: 1920,
                bottom: 1040,
            }
        }
    }

    fn monitor_work_area(hmon: *mut c_void) -> Option<ScreenRect> {
        if hmon.is_null() {
            return None;
        }
        let mut info = MonitorInfo::default();
        let ok = unsafe { GetMonitorInfoW(hmon, &mut info) };
        if ok != 0
            && info.rc_work.right > info.rc_work.left
            && info.rc_work.bottom > info.rc_work.top
        {
            Some(ScreenRect {
                left: info.rc_work.left,
                top: info.rc_work.top,
                right: info.rc_work.right,
                bottom: info.rc_work.bottom,
            })
        } else {
            None
        }
    }

    /// 返回包含物理坐标 `(x, y)` 的显示器工作区；若该副屏已拔除，自动回退到最近的可用显示器。
    pub(super) fn work_area_for_point(x: i32, y: i32) -> ScreenRect {
        let _dpi = PerMonitorDpiGuard::enter();
        let hmon = unsafe { MonitorFromPoint(Point { x, y }, MONITOR_DEFAULTTONEAREST) };
        monitor_work_area(hmon).unwrap_or_else(primary_work_area)
    }

    struct NonGameMonitorSearch {
        game_monitor: *mut c_void,
        found_work_area: Option<ScreenRect>,
    }

    unsafe extern "system" fn find_non_game_monitor_cb(
        hmon: *mut c_void,
        _hdc: *mut c_void,
        _lprc: *mut Rect,
        lparam: isize,
    ) -> i32 {
        find_non_game_monitor_cb_guarded(hmon, lparam)
    }

    fn find_non_game_monitor_cb_guarded(hmon: *mut c_void, lparam: isize) -> i32 {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
            find_non_game_monitor_cb_inner(hmon, lparam)
        }))
        .unwrap_or(1)
    }

    unsafe fn find_non_game_monitor_cb_inner(hmon: *mut c_void, lparam: isize) -> i32 {
        if hmon.is_null() || lparam == 0 {
            return 1;
        }
        let state = &mut *(lparam as *mut NonGameMonitorSearch);
        if hmon != state.game_monitor {
            if let Some(work) = monitor_work_area(hmon) {
                state.found_work_area = Some(work);
                return 0;
            }
        }
        1
    }

    /// 电脑桌面预设定位：多屏且检测到游戏窗口时，优先返回非游戏所在显示器的工作区；否则回退到当前/主显示器工作区。
    pub(super) fn desktop_work_area_preferring_non_game(
        window: Option<&WebviewWindow>,
        game_hwnd: Option<usize>,
    ) -> ScreenRect {
        if let Some(gh) = game_hwnd.filter(|&h| h != 0) {
            let _dpi = PerMonitorDpiGuard::enter();
            let game_mon = unsafe { MonitorFromWindow(gh as *mut c_void, MONITOR_DEFAULTTONEAREST) };
            if !game_mon.is_null() {
                let mut search = NonGameMonitorSearch {
                    game_monitor: game_mon,
                    found_work_area: None,
                };
                unsafe {
                    EnumDisplayMonitors(
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        find_non_game_monitor_cb,
                        (&mut search as *mut NonGameMonitorSearch) as isize,
                    );
                }
                if let Some(work) = search.found_work_area {
                    return work;
                }
            }
        }
        work_area_for_window(window)
    }

    /// 优先返回悬浮窗当前所在显示器的工作区，兼容多屏异 DPI 下拖动或无游戏窗口时的正确边界。
    pub(super) fn work_area_for_window(window: Option<&WebviewWindow>) -> ScreenRect {
        if let Some(win) = window {
            let _dpi = PerMonitorDpiGuard::enter();
            if let Ok(raw_hwnd) = win.hwnd() {
                if !raw_hwnd.0.is_null() {
                    let hmon = unsafe { MonitorFromWindow(raw_hwnd.0, MONITOR_DEFAULTTONEAREST) };
                    if let Some(work) = monitor_work_area(hmon) {
                        return work;
                    }
                }
            }
        }
        primary_work_area()
    }

    pub(super) fn configure_overlay_window(
        window: &WebviewWindow,
        log_prefix: &str,
        anti_capture: bool,
    ) -> bool {
        let Ok(raw_hwnd) = window.hwnd() else {
            return false;
        };
        let hwnd = raw_hwnd.0;
        if hwnd.is_null() {
            return false;
        }
        unsafe {
            // 扩展窗口样式（WS_EX_NOACTIVATE / WS_EX_TRANSPARENT / VISIBLE）完全交由 Tauri/tao
            // 自身的 WindowState 维护，避免 set_ignore_cursor_events 与原生状态失步。
            let affinity = if anti_capture { WDA_EXCLUDEFROMCAPTURE } else { WDA_NONE };
            let ok = SetWindowDisplayAffinity(hwnd, affinity);
            if ok == 0 {
                log::warn!(
                    "{log_prefix}: SetWindowDisplayAffinity({affinity:#x}) failed: {}",
                    std::io::Error::last_os_error()
                );
            }
            ok != 0
        }
    }

    // Keep the event channel alive while the overlay is parked. Never suspend the
    // WebView: the next scene/config update may be what makes the window visible.
    fn set_memory_target(window: &WebviewWindow, hidden: bool) {
        use webview2_com::Microsoft::Web::WebView2::Win32::{
            ICoreWebView2_19, COREWEBVIEW2_MEMORY_USAGE_TARGET_LEVEL_LOW,
            COREWEBVIEW2_MEMORY_USAGE_TARGET_LEVEL_NORMAL,
        };
        use windows::core::Interface;

        if !matches!(
            window.label(),
            super::FISHING_OVERLAY_WINDOW_LABEL | super::debug::OVERLAY_WINDOW_LABEL
        ) {
            return;
        }

        // SAFETY: Tauri runs the callback on the WebView's owning thread. COM
        // interfaces stay in this callback. Older runtimes may lack revision 19.
        let _ = window.with_webview(move |webview| unsafe {
            let Ok(core) = webview.controller().CoreWebView2() else {
                return;
            };
            if let Ok(view) = core.cast::<ICoreWebView2_19>() {
                let _ = view.SetMemoryUsageTargetLevel(if hidden {
                    COREWEBVIEW2_MEMORY_USAGE_TARGET_LEVEL_LOW
                } else {
                    COREWEBVIEW2_MEMORY_USAGE_TARGET_LEVEL_NORMAL
                });
            }
        });
    }

    /// 返回 `true` 表示窗口当前已可见，或显示请求已成功提交给事件循环（实际显隐由后续 `is_visible()` 持续校验）。
    pub(super) fn show_no_activate(window: &WebviewWindow) -> bool {
        if window.is_visible().unwrap_or(false) {
            return true;
        }
        let shown = window.show().is_ok();
        if shown {
            set_memory_target(window, false);
        }
        shown
    }

    /// 返回 `true` 表示窗口当前已隐藏，或隐藏请求已成功提交给事件循环（实际显隐由后续 `is_visible()` 持续校验）。
    pub(super) fn hide_window(window: &WebviewWindow) -> bool {
        if !window.is_visible().unwrap_or(true) {
            return true;
        }
        let hidden = window.hide().is_ok();
        if hidden {
            set_memory_target(window, true);
        }
        hidden
    }

    pub(super) fn window_rect(window: &WebviewWindow) -> Option<ScreenRect> {
        let _dpi = PerMonitorDpiGuard::enter();
        let raw_hwnd = window.hwnd().ok()?;
        let mut rect = Rect::default();
        let ok = unsafe { GetWindowRect(raw_hwnd.0, &mut rect) };
        if ok != 0 {
            Some(ScreenRect {
                left: rect.left,
                top: rect.top,
                right: rect.right,
                bottom: rect.bottom,
            })
        } else {
            None
        }
    }

    pub(super) fn cursor_in_window(window: &WebviewWindow) -> bool {
        let _dpi = PerMonitorDpiGuard::enter();
        let Some(rect) = window_rect(window) else {
            return false;
        };
        let mut pt = Point::default();
        if unsafe { GetCursorPos(&mut pt) } == 0 {
            return false;
        }
        pt.x >= rect.left && pt.x <= rect.right && pt.y >= rect.top && pt.y <= rect.bottom
    }

    pub(super) fn cursor_in_header(window: &WebviewWindow, header_height_px: i32) -> bool {
        let _dpi = PerMonitorDpiGuard::enter();
        let Some(rect) = window_rect(window) else {
            return false;
        };
        let mut pt = Point::default();
        if unsafe { GetCursorPos(&mut pt) } == 0 {
            return false;
        }
        let header_bottom = (rect.top + header_height_px.max(1)).min(rect.bottom);
        pt.x >= rect.left && pt.x <= rect.right && pt.y >= rect.top && pt.y <= header_bottom
    }

    pub(super) fn is_alt_pressed() -> bool {
        unsafe { (GetAsyncKeyState(VK_MENU) as u16 & 0x8000) != 0 }
    }

    pub(super) fn focus_game_window() -> bool {
        let Some(anchor) = probe_game_window() else {
            return false;
        };
        if anchor.minimized || anchor.hwnd == 0 {
            return false;
        }
        unsafe { SetForegroundWindow(anchor.hwnd as *mut c_void) != 0 }
    }
}

#[cfg(not(target_os = "windows"))]
mod win32_overlay {
    use super::ScreenRect;
    use tauri::WebviewWindow;

    pub struct GameWindowAnchor {
        pub hwnd: usize,
        pub minimized: bool,
        pub is_foreground: bool,
        pub client_rect: Option<ScreenRect>,
    }

    pub(super) fn foreground_game_rect() -> Option<ScreenRect> {
        None
    }

    pub(super) fn probe_game_window() -> Option<GameWindowAnchor> {
        None
    }

    pub(super) fn work_area_for_point(_x: i32, _y: i32) -> ScreenRect {
        ScreenRect {
            left: 0,
            top: 0,
            right: 1920,
            bottom: 1040,
        }
    }

    pub(super) fn desktop_work_area_preferring_non_game(
        window: Option<&WebviewWindow>,
        _game_hwnd: Option<usize>,
    ) -> ScreenRect {
        work_area_for_window(window)
    }

    pub(super) fn work_area_for_window(window: Option<&WebviewWindow>) -> ScreenRect {
        if let Some(win) = window {
            if let Ok(Some(monitor)) = win.current_monitor() {
                let work = monitor.work_area();
                if work.size.width > 0 && work.size.height > 0 {
                    return ScreenRect {
                        left: work.position.x,
                        top: work.position.y,
                        right: work.position.x + work.size.width as i32,
                        bottom: work.position.y + work.size.height as i32,
                    };
                }
            }
        }
        ScreenRect {
            left: 0,
            top: 0,
            right: 1920,
            bottom: 1040,
        }
    }

    pub(super) fn configure_overlay_window(
        _window: &WebviewWindow,
        _log_prefix: &str,
        _anti_capture: bool,
    ) -> bool {
        true
    }

    /// 返回 `true` 表示窗口当前已可见，或显示请求已成功提交给事件循环（实际显隐由后续 `is_visible()` 持续校验）。
    pub(super) fn show_no_activate(window: &WebviewWindow) -> bool {
        if window.is_visible().unwrap_or(false) {
            return true;
        }
        window.show().is_ok()
    }

    /// 返回 `true` 表示窗口当前已隐藏，或隐藏请求已成功提交给事件循环（实际显隐由后续 `is_visible()` 持续校验）。
    pub(super) fn hide_window(window: &WebviewWindow) -> bool {
        if !window.is_visible().unwrap_or(true) {
            return true;
        }
        window.hide().is_ok()
    }

    pub(super) fn window_rect(_window: &WebviewWindow) -> Option<ScreenRect> {
        None
    }

    pub(super) fn cursor_in_window(_window: &WebviewWindow) -> bool {
        false
    }

    pub(super) fn cursor_in_header(_window: &WebviewWindow, _header_height_px: i32) -> bool {
        true
    }

    pub(super) fn is_alt_pressed() -> bool {
        false
    }

    pub(super) fn focus_game_window() -> bool {
        false
    }
}

/// Only the Windows host can take exclusive ownership of mouse input.
fn mouse_guard_armed() -> bool {
    #[cfg(windows)]
    {
        use obsyc_platform::mouse_guard_is_armed;
        mouse_guard_is_armed()
    }
    #[cfg(not(windows))]
    {
        false
    }
}

/// Only classic WebViews use hit areas. Native popups handle their own input.
enum HitArea {
    Header,
    Log,
}

impl HitArea {
    fn update(
        self,
        window: &WebviewWindow,
        dragging: bool,
        locked: bool,
        header: i32,
        last: &mut Option<bool>,
    ) {
        let interactive = !mouse_guard_armed()
            && (dragging
                || match self {
                    Header => (!locked || is_alt_pressed()) && cursor_in_header(window, header),
                    Log => {
                        (is_alt_pressed() && cursor_in_window(window))
                            || (!locked && cursor_in_header(window, header))
                    }
                });
        let ignore = !interactive;
        if *last != Some(ignore) && window.set_ignore_cursor_events(ignore).is_ok() {
            *last = Some(ignore);
        }
    }
}

/// Read the window before locking overlay state. Only commit the measurement under the lock.
struct Measurement {
    scale: f64,
    anchor: ScreenRect,
    width: f64,
    height: f64,
    header: Option<f64>,
    ratio: Option<f64>,
}

impl Measurement {
    fn read(
        window: Option<&WebviewWindow>,
        width: f64,
        height: f64,
        header: Option<f64>,
        ratio: Option<f64>,
    ) -> Self {
        Self::read_with_anchor(
            window,
            resolve_overlay_anchor(window).rect(),
            width,
            height,
            header,
            ratio,
        )
    }

    fn read_with_anchor(
        window: Option<&WebviewWindow>,
        anchor: ScreenRect,
        width: f64,
        height: f64,
        header: Option<f64>,
        ratio: Option<f64>,
    ) -> Self {
        Self {
            scale: window
                .and_then(|w| w.scale_factor().ok())
                .map(sanitize_scale)
                .unwrap_or(1.0),
            anchor,
            width,
            height,
            header,
            ratio,
        }
    }

    fn apply(
        &self,
        geometry: &mut OverlayGeometryState,
        limits: OverlaySizeLimits,
        header: f64,
    ) -> (ResolvedOverlayGeometry, bool) {
        let fallback = if geometry.has_measured_size {
            geometry.last_request.header_css_height
        } else {
            header
        };
        geometry.apply_measurement(
            OverlayGeometryRequest {
                css_width: self.width,
                css_height: self.height,
                header_css_height: self.header.unwrap_or(fallback),
                pixel_ratio: self.ratio.unwrap_or(self.scale),
            },
            limits,
            self.anchor,
            self.scale,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEST_LIMITS: OverlaySizeLimits = OverlaySizeLimits {
        min_css_width: 220.0,
        max_css_width: 1200.0,
        min_css_height: 28.0,
        max_css_height: 1600.0,
        min_header_css_height: 20.0,
        max_header_css_height: 120.0,
    };

    #[test]
    fn resolves_high_dpi_and_text_scale_without_logical_ceiling_truncation() {
        // 1920x1040 work area, Windows 125% + Accessibility text 120% => effective ratio 1.5
        let area = ScreenRect {
            left: 0,
            top: 0,
            right: 1920,
            bottom: 1040,
        };
        let resolved = resolve_overlay_geometry(
            OverlayGeometryRequest {
                css_width: 548.0,
                css_height: 580.0,
                header_css_height: 36.0,
                pixel_ratio: 1.5,
            },
            TEST_LIMITS,
            area,
        );

        // Old logical clamps (760/680) would have clipped 822x870.
        assert_eq!(resolved.fit_scale, 1.0);
        assert_eq!(resolved.width_px, 822);
        assert_eq!(resolved.height_px, 870);
        assert_eq!(resolved.header_height_px, 54);
    }

    #[test]
    fn resolves_custom_fractional_scale_and_4k_200_percent() {
        let area_4k = ScreenRect {
            left: 0,
            top: 0,
            right: 3840,
            bottom: 2100,
        };
        let resolved_4k = resolve_overlay_geometry(
            OverlayGeometryRequest {
                css_width: 548.0,
                css_height: 600.0,
                header_css_height: 36.0,
                pixel_ratio: 2.0,
            },
            TEST_LIMITS,
            area_4k,
        );
        assert_eq!(resolved_4k.fit_scale, 1.0);
        assert_eq!(resolved_4k.width_px, 1096);
        assert_eq!(resolved_4k.height_px, 1200);
        assert_eq!(resolved_4k.header_height_px, 72);

        // Custom 135% * 115% text scale = 1.5525
        let resolved_custom = resolve_overlay_geometry(
            OverlayGeometryRequest {
                css_width: 548.0,
                css_height: 560.4,
                header_css_height: 36.2,
                pixel_ratio: 1.5525,
            },
            TEST_LIMITS,
            area_4k,
        );
        assert_eq!(resolved_custom.fit_scale, 1.0);
        assert_eq!(resolved_custom.width_px, 851);
        assert_eq!(resolved_custom.height_px, 871);
        assert_eq!(resolved_custom.header_height_px, 57);
    }

    #[test]
    fn proportionally_fits_tiny_available_area_and_recovers_when_area_grows() {
        let mut geom = OverlayGeometryState::new(548.0, 40.0, 36.0);
        let tiny_game = ScreenRect {
            left: 100,
            top: 80,
            right: 100 + 1280,
            bottom: 80 + 720,
        };

        // Expanded panel 548x580 at 1.5x => 822x870, taller than 720px game window
        let (fitted, changed) = geom.apply_measurement(
            OverlayGeometryRequest {
                css_width: 548.0,
                css_height: 580.0,
                header_css_height: 36.0,
                pixel_ratio: 1.5,
            },
            TEST_LIMITS,
            tiny_game,
            1.25,
        );
        assert!(changed);
        assert!(fitted.fit_scale < 1.0 && fitted.fit_scale >= MIN_OVERLAY_FIT_SCALE);
        assert!(fitted.width_px <= 1280);
        assert!(fitted.height_px <= 720);
        assert!(fitted.header_height_px < 54 && fitted.header_height_px >= 20);

        // Game window grows to 1920x1080 -> fit_scale recovers back to 1.0 cleanly
        let large_game = ScreenRect {
            left: 0,
            top: 0,
            right: 1920,
            bottom: 1080,
        };
        let outcome = geom.recompute_for_anchor(TEST_LIMITS, large_game, 1.25);
        assert!(outcome.size_changed);
        assert!(outcome.fit_scale_changed);
        assert_eq!(outcome.resolved.fit_scale, 1.0);
        assert_eq!(outcome.resolved.width_px, 822);
        assert_eq!(outcome.resolved.height_px, 870);
        assert_eq!(outcome.resolved.header_height_px, 54);
    }

    #[test]
    fn anchor_positioning_and_custom_drag_use_physical_size_decoupled_from_win_scale() {
        // Window scale_factor=1.25, actual physical overlay width=822 (DPR=1.5), height=840
        let anchor = ScreenRect {
            left: 100,
            top: 50,
            right: 100 + 1920,
            bottom: 50 + 1080,
        };
        // Margin = round(12 * 1.25) = 15
        let pos = compute_anchor_position(
            anchor,
            822,
            840,
            1.25,
            "bottom-right",
            "top-right",
            None,
            None,
        );
        assert_eq!(pos, (2020 - 822 - 15, 1130 - 840 - 15));
        assert!(pos.0 + 822 <= anchor.right);
        assert!(pos.1 + 840 <= anchor.bottom);

        // Dragging near right/bottom edge clamps within anchor and round-trips via scale
        let (cx, cy) = compute_custom_drag_offset(anchor, 1500, 500, 822, 840, 1.25);
        let restored = compute_anchor_position(
            anchor,
            822,
            840,
            1.25,
            "custom",
            "top-right",
            Some(cx),
            Some(cy),
        );
        assert!(restored.0 + 822 <= anchor.right);
        assert!(restored.1 + 840 <= anchor.bottom);
        assert!((restored.0 - 1198).abs() <= 1);
        assert!((restored.1 - 290).abs() <= 1);
    }

    #[test]
    fn detects_scale_factor_change_across_monitors() {
        let mut geom = OverlayGeometryState::new(460.0, 42.0, 36.0);
        let area = ScreenRect {
            left: 0,
            top: 0,
            right: 1920,
            bottom: 1040,
        };
        geom.apply_measurement(
            OverlayGeometryRequest {
                css_width: 460.0,
                css_height: 520.0,
                header_css_height: 36.0,
                pixel_ratio: 1.25,
            },
            TEST_LIMITS,
            area,
            1.25,
        );

        let same_scale = geom.recompute_for_anchor(TEST_LIMITS, area, 1.25);
        assert!(!same_scale.scale_factor_changed);

        let moved_monitor = geom.recompute_for_anchor(TEST_LIMITS, area, 1.5);
        assert!(moved_monitor.scale_factor_changed);
    }

    #[test]
    fn debug_anchor_mapping_preserves_work_area_fallback_for_not_ready_and_absent_game() {
        let game_rect = ScreenRect {
            left: 100,
            top: 80,
            right: 1380,
            bottom: 800,
        };
        let work_rect = ScreenRect {
            left: 0,
            top: 0,
            right: 1920,
            bottom: 1040,
        };

        assert_eq!(
            anchor_to_debug_rect(GameActive(game_rect)),
            (game_rect, false)
        );
        assert_eq!(
            anchor_to_debug_rect(GameMinimized(work_rect)),
            (work_rect, true)
        );
        assert_eq!(
            anchor_to_debug_rect(GameNotReady(work_rect)),
            (work_rect, false)
        );
        assert_eq!(
            anchor_to_debug_rect(NoGameWindow(work_rect)),
            (work_rect, false)
        );
    }
}

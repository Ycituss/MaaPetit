//! Pointer messages belong to the popup thread. Never send synthetic input to the game.
use super::*;
use serde_json::json;
use tauri::{AppHandle, Emitter};
use windows::Win32::UI::Input::KeyboardAndMouse::{
    GetAsyncKeyState, GetCapture, ReleaseCapture, SetCapture, VK_LBUTTON,
};

pub(super) use obsyc_island::input::{hit, Action};

use obsyc_island::data::Selection as Analysis;

type TraceSnapshot = (Vec<std::sync::Arc<serde_json::Value>>, u64);

#[derive(Default)]
pub(super) struct Input {
    down: Option<(POINT, (i32, i32), Action)>,
    pub drag: Option<(i32, i32)>,
    pub expanded: bool,
    pub extra: bool,
    pub menu: bool,
    away_since: Option<std::time::Instant>,
    wheel: i32,
    pub scroll_hover: bool,
    fishing_active: bool,
    pub(super) analysis: Analysis,
    pub species_filter: u8,
    pub hover: Option<std::time::Instant>,
    pub leave: Option<std::time::Instant>,
    pub collapse_mode: String,
    pub auto: bool,
    pub suppress_hover: bool,
    pub offset: usize,
    pub point: Option<usize>,
    pub hidden: u8,

    pub selection: Option<(String, String)>,
    pub filters: super::filters::Filters,
    pub issues: bool,
    pub replay: bool,
    pub export: Option<std::sync::mpsc::Receiver<bool>>,
    pub exported: Option<bool>,
    pub frozen: Option<TraceSnapshot>,
    pub pending: Option<Action>,
    pub scene: String,
    pub rare: super::business::RareNotice,
}

impl Input {
    pub(super) fn clear_transient(&mut self) {
        self.filters.close_editor();
        self.menu = false;
        self.point = None;
        self.selection = None;
        self.scroll_hover = false;
        self.wheel = 0;
        self.hover = None;
        self.leave = None;
        self.suppress_hover = false;
    }

    pub(super) fn collapse(&mut self) {
        self.clear_transient();
        self.expanded = false;
        self.auto = false;
        self.offset = 0;
    }

    pub(super) fn sync_collapse_mode(&mut self, mode: &str) {
        if self.collapse_mode == mode {
            return;
        }
        self.collapse_mode = mode.to_owned();
        self.hover = None;
        self.leave = None;
        self.suppress_hover = false;
        if mode != "pinned-header" && self.auto {
            self.collapse();
        }
        match mode {
            "hover-only" | "hover" => {
                if !self.expanded {
                    // v0.3.0-beta.2 parity: hover-only starts collapsed as a dot until hovered.
                    self.away_since = std::time::Instant::now()
                        .checked_sub(std::time::Duration::from_secs(1))
                        .or_else(|| Some(std::time::Instant::now()));
                }
            }
            "never" | "pinned-header" => {
                self.away_since = None;
            }
            _ => {
                self.away_since = Some(std::time::Instant::now());
            }
        }
    }

    pub(super) fn sync_fishing(
        &mut self,
        active: bool,
        expand: bool,
        locked: bool,
        collapse_mode: &str,
    ) {
        let pinned_header = collapse_mode == "pinned-header";
        if locked && pinned_header {
            // v0.3.0-beta.2 parity: only pinned-header forces collapse on click-through lock;
            // never / auto-dot / hover-only keep an expanded drawer & honor auto-expand on fishing.
            self.collapse();
        } else if active && !self.fishing_active && expand {
            self.expanded = true;
            self.auto = false;
            self.hover = None;
            self.leave = None;
            self.away_since = None;
            self.offset = 0;
        }
        self.fishing_active = active;
    }
}

#[test]
fn auto_collapse_dismisses_menu_and_resets_transient_selection() {
    let mut host = Host::default();
    host.input.expanded = true;
    host.input.update(Action::More);
    host.input.point = Some(3);
    host.input.selection = Some(("old".into(), String::new()));
    host.input.away_since = Some(std::time::Instant::now() - std::time::Duration::from_secs(6));
    let mut frame = Capsule::default();
    host.apply_collapse(&mut frame, "auto-dot", 5);
    assert!(frame.compact() && !host.input.expanded);
    assert!(!host.input.menu && host.input.point.is_none() && host.input.selection.is_none());
}

#[test]
fn locking_the_pinned_header_closes_the_menu_and_resets_hover() {
    let mut input = Input::default();
    input.update(Action::Expand);
    input.update(Action::More);
    input.sync_fishing(false, false, true, "pinned-header");
    assert!(!input.expanded && !input.menu && !input.suppress_hover);
}

#[test]
fn auto_expand_only_on_start_and_respect_manual_collapse() {
    let mut input = Input::default();
    input.sync_fishing(true, true, false, "never");
    assert!(input.expanded);
    input.expanded = false;
    input.sync_fishing(true, true, false, "never");
    assert!(!input.expanded);
    // In pinned-header mode, lock blocks hover/auto expand just like v0.3.0-beta.2.
    input.sync_fishing(false, true, false, "pinned-header");
    input.sync_fishing(true, true, true, "pinned-header");
    assert!(!input.expanded);
    input.sync_fishing(true, true, false, "pinned-header");
    assert!(!input.expanded);
    input.sync_fishing(false, true, false, "pinned-header");
    input.sync_fishing(true, true, false, "pinned-header");
    assert!(input.expanded);
    // In never mode, click-through lock keeps auto-expand working (v0.3.0-beta.2 parity).
    input.expanded = false;
    input.sync_fishing(false, true, true, "never");
    input.sync_fishing(true, true, true, "never");
    assert!(input.expanded);
}

impl Input {
    // The frame was composed before pumping the previous popup's messages.
    // Keep a pressed dot under the cursor until its click or drag completes.
    pub(super) fn hold_dot(&self, last: Option<&(Capsule, (i32, i32))>) -> bool {
        (self.down.is_some() || matches!(self.pending, Some(Action::Drag(..))))
            && last.is_some_and(|(frame, _)| frame.compact())
    }

    pub fn compact(&self, mode: &str, seconds: u32, locked: bool) -> bool {
        if !locked && self.down.is_some() {
            return false;
        }
        let delay = match mode {
            "hover-only" | "hover" => {
                if self.expanded {
                    return false;
                }
                std::time::Duration::from_millis(650)
            }
            // v0.3.0-beta.2 parity: auto-dot collapses both pill and expanded drawer after idle.
            "auto-dot" | "auto" => std::time::Duration::from_secs(seconds.max(5) as u64),
            _ => return false,
        };
        self.away_since.is_some_and(|t| t.elapsed() >= delay)
    }

    pub fn update(&mut self, a: Action) {
        if a == Action::Ignore {
            return;
        }
        if a == Action::More {
            self.menu = !self.menu;
            self.auto = false;
            return;
        }
        self.menu = false;
        if matches!(
            a,
            Action::Filter(_)
                | Action::Expand
                | Action::Replay
                | Action::Issues
                | Action::Scroll(_)
                | Action::Freeze
        ) {
            self.selection = None;
        }
        match a {
            Action::Inspect(_) => self.auto = false,
            Action::Expand => {
                if self.expanded {
                    self.filters = Default::default();
                    self.frozen = None;
                    self.issues = false;
                    self.replay = false;
                }
                self.expanded = !self.expanded;
                self.suppress_hover = true;
                self.hover = None;
                self.auto = false;
                self.offset = 0;
            }
            Action::Extra => {
                self.extra = !self.extra;
                self.auto = false;
            }
            Action::StrategyScope(_) | Action::StrategyGoal(_) | Action::StrategyView(_) => {
                match a {
                    Action::StrategyScope(i) => {
                        self.analysis.scope = i;
                        self.analysis.view = 0;
                    }
                    Action::StrategyGoal(i) => self.analysis.goal = i,
                    Action::StrategyView(i) => self.analysis.view = i,
                    _ => unreachable!(),
                }
                self.offset = 0;
                self.auto = false;
            }
            Action::Mode(mode) => {
                self.analysis.mode = mode;
                self.analysis.b = 0;
                self.auto = false;
                self.offset = 0;
            }
            Action::Compare(key) => {
                self.analysis.b = key;
                self.offset = 0;
                self.auto = false;
            }
            Action::Analysis(i) => {
                let modes = if self.scene == "beachcombing" {
                    3
                } else {
                    obsyc_island::data::FISHING_FILTERS.len() as u8
                };
                self.analysis.change_for(i, modes);
                self.offset = 0;
                self.auto = false;
            }
            Action::Series(i) => {
                self.auto = false;
                self.hidden ^= 1 << i;
            }
            Action::SpeciesFilter(i) => {
                self.auto = false;
                self.species_filter = i.min(3);
                self.offset = 0;
            }
            Action::Start => self.offset = 0,
            Action::Scope(today) => {
                self.analysis.today = today;
                self.offset = 0;
            }
            Action::Thumb(_) => {}
            Action::Scroll(n) if self.expanded => {
                self.offset = self.offset.saturating_add_signed(n as isize)
            }
            Action::Scroll(_) => {}
            Action::Filter(index) => {
                self.auto = false;
                self.offset = 0;
                self.filters.action = Some(index);
                if index == 4 {
                    self.frozen = None;
                    self.issues = false;
                    self.replay = false;
                }
            }
            Action::Issues => {
                self.auto = false;
                self.issues = !self.issues;
                self.offset = 0;
            }
            Action::Replay => {
                self.auto = false;
                self.replay = !self.replay;
                self.offset = 0;
            }
            Action::Export => {
                if self.export.is_none() {
                    self.pending = Some(a);
                }
            }
            Action::Freeze => {
                self.auto = false;
                if self.filters.archive.is_some() {
                    self.filters = Default::default();
                    self.frozen = None;
                    self.offset = 0;
                    return;
                }
                self.frozen = if self.frozen.is_some() {
                    None
                } else {
                    Some(crate::debug_trace::snapshot())
                };
                self.offset = 0;
            }
            other => self.pending = Some(other),
        }
    }

    pub fn cancel(&mut self, hwnd: HWND) {
        self.down = None;
        self.drag = None;
        // SAFETY: capture is released only by its owner.
        unsafe {
            if GetCapture() == hwnd {
                let _ = ReleaseCapture();
            }
        }
    }

    pub fn pump(
        &mut self,
        hwnd: HWND,
        last: Option<&(Capsule, (i32, i32))>,
        locked: bool,
        allow_hover_expand: bool,
    ) -> Result<()> {
        let allowed =
            last.is_some() && (!locked || win32_overlay::is_alt_pressed()) && !mouse_guard_armed();
        // SAFETY: hwnd belongs to this thread. SS_NOTIFY on the STATIC popup
        // permits hit testing, WS_EX_TRANSPARENT restores full pass-through.
        unsafe {
            let style = GetWindowLongW(hwnd, GWL_EXSTYLE) as u32;
            let next = if allowed {
                style & !WS_EX_TRANSPARENT.0
            } else {
                style | WS_EX_TRANSPARENT.0
            };
            if style != next {
                SetWindowLongW(hwnd, GWL_EXSTYLE, next as i32);
                if GetWindowLongW(hwnd, GWL_EXSTYLE) as u32 != next {
                    return Err(E_FAIL.into());
                }
            }
            if !allowed {
                self.cancel(hwnd);
            }
            // Hover only expands the pinned summary. A clicked drawer stays open.
            let mut mouse = POINT::default();
            let inside = allowed
                && GetCursorPos(&mut mouse).is_ok()
                && last.is_some_and(|(f, (x, y))| {
                    (*x..x.saturating_add(f.width as i32)).contains(&mouse.x)
                        && (*y..y.saturating_add(f.height as i32)).contains(&mouse.y)
                });
            if inside {
                self.away_since = None;
            } else {
                self.away_since.get_or_insert_with(std::time::Instant::now);
            }
            self.scroll_hover = matches!(self.down, Some((_, _, Action::Thumb(_))))
                || last.filter(|_| inside).is_some_and(|(f, (x, y))| {
                    if f.compact() || f.width == 0 {
                        return false;
                    }
                    let scale = 484. / f.width as f32;
                    f.drawer
                        .as_ref()
                        .and_then(|d| d.scrollbar())
                        .is_some_and(|t| {
                            let v = (mouse.y - y) as f32 * scale;
                            (mouse.x - x) as f32 * scale >= 466.
                                && (t.thumb..=t.thumb + t.length).contains(&v)
                        })
                });
            self.point = last.filter(|_| inside).and_then(|(f, (x, y))| {
                if f.compact() || f.width == 0 {
                    return None;
                }
                let drawer = f.drawer.as_ref()?;
                if !drawer.controls.first().is_some_and(|c| c.1) {
                    return None;
                }
                let n = drawer.trend.len().checked_sub(1)?;
                let scale = 484. / f.width as f64;
                let u = (mouse.x - x) as f64 * scale;
                let v = (mouse.y - y) as f64 * scale - drawer.top as f64;
                ((40.0..=444.0).contains(&u) && (68.0..=179.0).contains(&v))
                    .then(|| (((u - 58.) / 368.).clamp(0., 1.) * n as f64).round() as usize)
            });
            if !allow_hover_expand {
                self.hover = None;
                self.leave = None;
                if !inside && self.down.is_none() {
                    self.suppress_hover = false;
                }
            } else if !inside && self.down.is_none() {
                self.suppress_hover = false;
                self.hover = None;
                if self.auto {
                    let left = self.leave.get_or_insert_with(std::time::Instant::now);
                    if left.elapsed().as_millis() >= 480 {
                        self.collapse();
                    }
                } else {
                    self.leave = None;
                }
            } else if inside {
                self.leave = None;
                if !self.suppress_hover && self.down.is_none() && !self.expanded {
                    let start = self.hover.get_or_insert_with(std::time::Instant::now);
                    if start.elapsed().as_millis() >= 220 {
                        self.auto = true;
                        self.expanded = true;
                    }
                }
            }
            self.filters.keyboard(hwnd, allowed)?;
            let mut msg = MSG::default();
            for _ in 0..64 {
                if !PeekMessageW(&mut msg, Some(hwnd), 0, 0, PM_REMOVE).as_bool() {
                    break;
                }
                if msg.hwnd != hwnd {
                    let _ = TranslateMessage(&msg);
                    DispatchMessageW(&msg);
                    continue;
                }
                let Some((f, pos)) = last else {
                    DispatchMessageW(&msg);
                    continue;
                };
                let p = msg.pt;
                let logical_w = if f.compact() { 44. } else { 484. };
                let scale = (f.width.max(1) as f64) / logical_w;
                let x = ((p.x - pos.0) as f64 / scale) as i32;
                let y = ((p.y - pos.1) as f64 / scale) as i32;
                match msg.message {
                    WM_LBUTTONDOWN | WM_LBUTTONDBLCLK if allowed => {
                        self.down = Some((p, *pos, hit(f, x, y)));
                        self.drag = None;
                        SetCapture(hwnd);
                    }
                    WM_MOUSEMOVE | WM_LBUTTONUP if allowed && self.down.is_some() => {
                        if let Some((start, origin, pressed)) = self.down {
                            if let Action::Thumb(grab) = pressed {
                                if let Some(t) = f.drawer.as_ref().and_then(|d| d.scrollbar()) {
                                    let track = (t.height - t.length).max(1.);
                                    self.offset = (((y - grab) as f32 - t.top)
                                        / track
                                        * t.max as f32)
                                        .round()
                                        .clamp(0., t.max as f32)
                                        as usize;
                                    self.selection = None;
                                }
                                if msg.message == WM_LBUTTONUP {
                                    self.cancel(hwnd);
                                }
                                continue;
                            }
                            let delta = (p.x - start.x, p.y - start.y);
                            if self.drag.is_some() || delta.0.abs().max(delta.1.abs()) >= 4 {
                                self.drag = Some((origin.0 + delta.0, origin.1 + delta.1));
                            }
                            if msg.message == WM_LBUTTONUP {
                                let action = self
                                    .drag
                                    .map_or_else(|| hit(f, x, y), |(a, b)| Action::Drag(a, b));
                                self.cancel(hwnd);
                                if matches!(action, Action::Drag(..)) || pressed == action {
                                    if let (Action::Inspect(i), Some(drawer)) = (action, &f.drawer)
                                    {
                                        if let Some((label, _)) = drawer.rows.get(i) {
                                            self.selection = Some((
                                                label.clone(),
                                                drawer.details.get(i).cloned().unwrap_or_default(),
                                            ));
                                        }
                                    }
                                    self.update(action);
                                }
                            }
                        }
                    }
                    WM_MOUSEWHEEL if allowed => {
                        if let Some(t) = f.drawer.as_ref().and_then(|d| d.scrollbar()) {
                            self.wheel -= (msg.wParam.0 >> 16) as i16 as i32;
                            let steps = self.wheel / 120;
                            self.wheel %= 120;
                            if steps != 0 {
                                self.update(Action::Scroll(steps));
                                self.offset = self.offset.min(t.max);
                            }
                        }
                    }
                    WM_CANCELMODE => self.cancel(hwnd),
                    _ => {
                        DispatchMessageW(&msg);
                    }
                }
            }
            if self.down.is_some()
                && (GetCapture() != hwnd || GetAsyncKeyState(VK_LBUTTON.0 as i32) >= 0)
            {
                if let Some((x, y)) = self.drag.filter(|_| GetCapture() == hwnd) {
                    self.pending = Some(Action::Drag(x, y));
                }
                self.cancel(hwnd);
            }
        }
        Ok(())
    }
}

pub(super) fn desktop_drop(x: i32, y: i32, w: i32, h: i32, debug: bool) -> (f64, f64) {
    let area = super::super::work_area_for_point(x + w / 2, y + h / 2);
    let left = x.clamp(area.left, (area.right - w).max(area.left));
    let top = y.clamp(area.top, (area.bottom - h).max(area.top));
    ((left + if debug { w / 2 } else { 0 }) as f64, top as f64)
}

impl Host {
    pub(super) fn send(&mut self, app: &AppHandle, debug: bool, desktop: bool, anchor: ScreenRect) {
        if self.input.pending == Some(Action::Export) && debug {
            return;
        }
        let Some(a) = self.input.pending.take() else {
            return;
        };
        let Some((frame, _)) = &self.last else {
            return;
        };
        let prefix = if debug { "debug" } else { "fishing" };
        let (event, payload) = match a {
            Action::Lock => ("lock", json!({"clickThroughLocked":!frame.locked})),
            Action::Drag(x, y) => {
                let w = frame.width as i32;
                let h = frame.height as i32;
                let (cx, cy) = if desktop {
                    desktop_drop(x, y, w, h, debug)
                } else {
                    super::super::compute_custom_drag_offset(anchor, x, y, w, h, self.scale)
                };
                if !debug {
                    let width = if desktop { w as f64 } else { w as f64 / self.scale };
                    if self.placement.drop_at((cx, cy), width) {
                        return;
                    }
                }
                (
                    "position",
                    json!({"desktop":desktop,"placementMode":if desktop {"desktop"}else{"game"},"position":"custom","customX":cx,"customY":cy}),
                )
            }
            _ => return,
        };
        let _ = app.emit_to(
            "main",
            &format!("{prefix}-overlay-{event}-changed"),
            payload,
        );
    }
}

#[test]
fn dot_stays_compact_through_drag_release() {
    let last = (Capsule { width: 44, height: 44, show_dot: true, ..Default::default() }, (0, 0));
    let mut input = Input::default();
    assert!(!input.hold_dot(Some(&last)));
    input.down = Some((POINT::default(), (0, 0), Action::Expand));
    assert!(input.hold_dot(Some(&last)));
    input.down = None;
    input.update(Action::Drag(40, 60));
    assert!(input.hold_dot(Some(&last)));
    assert!(!input.hold_dot(None));
}

#[test]
fn analysis_coalesces_clicks_without_losing_window_actions() {
    let mut input = Input::default();
    for action in [
        Action::Lock,
        Action::Analysis(1),
        Action::Compare(1),
        Action::Compare(2),
        Action::Scope(true),
    ] {
        input.update(action);
    }
    assert_eq!(input.pending, Some(Action::Lock));
    assert!(input.analysis.today);
    assert_eq!(input.analysis.b, 2);
    for _ in obsyc_island::data::FISHING_FILTERS {
        input.update(Action::Analysis(4));
    }
    assert_eq!((input.analysis.mode, input.analysis.b), (0, 0));
    for i in [3, 5, 6, 4] {
        input.update(Action::Analysis(i));
    }
    assert_eq!(
        serde_json::to_value(input.analysis).unwrap(),
        json!({
            "tab":3, "mode":0, "b":0, "scope":1, "goal":1, "view":0, "today":true
        })
    );
    input.offset = 3;
    input.update(Action::SpeciesFilter(2));
    assert_eq!(input.species_filter, 2);
    assert_eq!(input.offset, 0);
}

#[test]
fn compact_only_after_idle_and_matches_beta2_collapse_modes() {
    let mut input = Input::default();
    assert!(!input.compact("hover-only", 15, false));
    input.away_since = Some(std::time::Instant::now() - std::time::Duration::from_secs(6));
    assert!(input.compact("hover-only", 15, false));
    assert!(input.compact("hover", 15, false));
    assert!(input.compact("auto-dot", 5, false));
    assert!(!input.compact("auto", 15, false));
    assert!(!input.compact("never", 5, false));
    assert!(!input.compact("pinned-header", 5, false));
    assert!(input.compact("hover", 5, true));
    assert!(input.compact("auto-dot", 5, true));
    input.offset = 42;
    input.update(Action::Ignore);
    assert_eq!(input.offset, 42);
    // hover-only stays open while expanded, whereas auto-dot collapses expanded drawer too (v0.3.0-beta.2 parity).
    input.expanded = true;
    assert!(!input.compact("hover", 5, false));
    assert!(input.compact("auto-dot", 5, false));
    // Switching to hover-only starts in dot state when collapsed; switching to never wakes immediately.
    input.expanded = false;
    input.sync_collapse_mode("hover-only");
    assert!(input.compact("hover-only", 15, false));
    input.sync_collapse_mode("never");
    assert!(!input.compact("never", 15, false));
    input.update(Action::More);
    assert!(input.menu && input.pending.is_none());
    input.offset = 10;
    input.update(Action::Start);
    assert!(!input.menu && input.offset == 0);
}

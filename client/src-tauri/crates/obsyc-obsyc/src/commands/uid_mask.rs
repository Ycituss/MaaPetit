//! One desktop UID cover over the game window: the one a task holds (including preparation),
//! or, with no task running, the game window found on the desktop, so the UID stays covered
//! the whole time the game is open. It is a solid colour or a mosaic (`uid_mask_style`), as
//! the settings ask.
use super::toolkit::first_desktop_window;
use super::types::{ControllerConfig, ObsycState};
use super::uid_mask_style::{
    cover_style, mosaic_grid, mosaic_tiles, CoverStyle, Rgb, BLACK, GAME_CLASS_REGEX,
    GAME_WINDOW_REGEX,
};
use obsyc_config::AppConfigState;
use regex::Regex;
use std::{
    cell::RefCell,
    sync::{mpsc, Arc, LazyLock},
    time::{Duration, Instant},
};
use windows::{
    core::{w, Result, HRESULT},
    Win32::{
        Foundation::{COLORREF, HWND, LPARAM, LRESULT, POINT, RECT, WPARAM},
        Graphics::Dwm::{DwmGetWindowAttribute, DWMWA_CLOAKED},
        Graphics::Gdi::{
            BeginPaint, BitBlt, ClientToScreen, CreateCompatibleBitmap, CreateCompatibleDC,
            DeleteDC, DeleteObject, EndPaint, FillRect, GetDC, GetPixel, GetStockObject,
            InvalidateRect, ReleaseDC, SelectObject, SetDCBrushColor, BLACK_BRUSH, CLR_INVALID,
            DC_BRUSH, HBRUSH, HDC, PAINTSTRUCT, SRCCOPY,
        },
        System::LibraryLoader::GetModuleHandleW,
        UI::{
            HiDpi::{SetThreadDpiAwarenessContext, DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2},
            WindowsAndMessaging::*,
        },
    },
};

const FRAME: Duration = Duration::from_millis(32);
// Resident Assist checks for the end of a queue once a second. Keep the same
// popup while it hands off the window or resumes after a short queue.
const HANDOFF: Duration = Duration::from_millis(1500);
// How often the mosaic looks again at the colours beside the cover: every frame, so it follows
// the scene without a visible lag (a few pixels copied off the screen each time).
const MOSAIC_SAMPLE: Duration = FRAME;
// The mosaic's colours are read this far outside the cover, never inside it.
const EDGE_GAP: i32 = 3;
// With no task running, how often to look for the game window on the desktop.
const GAME_SEARCH: Duration = Duration::from_secs(1);

fn enabled(config: &serde_json::Value) -> bool {
    config["globalOptionValues"]["TaskUidMask"]["value"]
        .as_bool()
        .unwrap_or(true)
}

impl ObsycState {
    /// Desktop and daemon both start the host scheduler. No polling when idle.
    pub fn watch_uid_mask(self: &Arc<Self>, config: &Arc<AppConfigState>) {
        let (tx, rx) = mpsc::sync_channel(1);
        if self.uid_mask.set(tx).is_err() {
            return;
        }
        let state = Arc::downgrade(self);
        let config = Arc::downgrade(config);
        let worker = std::thread::Builder::new()
            .name("uid-mask".into())
            .spawn(move || {
                // SAFETY: DPI awareness and the message queue belong to this dedicated thread.
                unsafe { SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2) };
                let mut mask = Mask::default();
                let mut game = GameFinder::default();
                let mut last_error = None;
                loop {
                    let Some(state) = state.upgrade() else { break };
                    let Some(config) = config.upgrade() else {
                        break;
                    };
                    if state.runs.is_closed() {
                        break;
                    }
                    let snapshot = config.snapshot();
                    let show = enabled(&snapshot.value);
                    let style = cover_style(&snapshot.value);
                    drop(snapshot);
                    let target = match state.uid_target(show) {
                        // No task holds the game: cover it wherever it is open on the desktop.
                        Target::Idle if show => {
                            game.find(Instant::now()).map_or(Target::Idle, Target::Game)
                        }
                        target => target,
                    };
                    let mut delay = FRAME;
                    if !show {
                        mask = Mask::default();
                        last_error = None;
                    } else if let Err(error) = mask.sync(target, Instant::now()) {
                        delay = Duration::from_secs(1);
                        if new_failure(&mut last_error, error.code()) {
                            log::warn!("Cannot display UID cover: {error}");
                        }
                        mask = Mask::default();
                    } else {
                        mask.paint(style, Instant::now());
                        if target != Target::Busy {
                            last_error = None;
                        }
                    }
                    // Do not keep the host or its configuration lock file alive while asleep.
                    drop(state);
                    drop(config);
                    if !show {
                        // The cover is off: sleep until the settings change (every save wakes
                        // the cover) or a task starts.
                        if rx.recv().is_err() {
                            break;
                        }
                    } else if mask.window.is_some() {
                        // A window thread must service synchronous messages even between frames.
                        // SAFETY: No kernel handles, only this thread's message queue.
                        unsafe {
                            MsgWaitForMultipleObjectsEx(
                                None,
                                FRAME.as_millis() as u32,
                                QS_ALLINPUT,
                                MWMO_INPUTAVAILABLE,
                            );
                        }
                        pump_messages();
                    } else if target == Target::Idle {
                        // The game is not open: look for it again a second later, or at a task's
                        // start or a change of the settings.
                        if let Err(mpsc::RecvTimeoutError::Disconnected) =
                            rx.recv_timeout(GAME_SEARCH)
                        {
                            break;
                        }
                    } else if let Err(mpsc::RecvTimeoutError::Disconnected) = rx.recv_timeout(delay)
                    {
                        break;
                    }
                }
            });
        if let Err(error) = worker {
            log::warn!("Cannot start UID cover: {error}");
        }
    }

    pub fn wake_uid_mask(&self) {
        if let Some(tx) = self.uid_mask.get() {
            // Coalesce notifications. The worker always reads the latest reservation.
            let _ = tx.try_send(());
        }
    }

    fn uid_target(&self, show: bool) -> Target {
        let Ok(instances) = self.instances.try_lock() else {
            return Target::Busy;
        };
        let Some(active) = instances
            .values()
            .find(|instance| instance.active_run.is_some())
        else {
            return Target::Idle;
        };
        if !show {
            return Target::Preparing;
        }
        let (Some(ControllerConfig::Win32 { handle, .. }), Some(controller)) =
            (&active.controller_config, &active.controller)
        else {
            return Target::Preparing;
        };
        let handle = *handle;
        let controller = controller.clone();
        drop(instances);
        if handle != 0 && controller.connected() {
            Target::Game(handle)
        } else {
            Target::Preparing
        }
    }
}

/// The game window on the desktop, for when no task holds it: kept while it lives, otherwise
/// looked for at most once per `GAME_SEARCH`.
#[derive(Default)]
struct GameFinder {
    handle: Option<u64>,
    searched: Option<Instant>,
}

impl GameFinder {
    fn find(&mut self, now: Instant) -> Option<u64> {
        if let Some(handle) = self.handle {
            // SAFETY: IsWindow accepts stale handles, including a game closed since.
            if unsafe { IsWindow(Some(HWND(handle as _))) }.as_bool() {
                return Some(handle);
            }
            self.handle = None;
        }
        if self
            .searched
            .is_some_and(|at| now.duration_since(at) < GAME_SEARCH)
        {
            return None;
        }
        self.searched = Some(now);
        // The patterns are compiled once, not on every search.
        static GAME: LazyLock<Option<(Regex, Regex)>> = LazyLock::new(|| {
            Some((
                Regex::new(GAME_CLASS_REGEX).ok()?,
                Regex::new(GAME_WINDOW_REGEX).ok()?,
            ))
        });
        self.handle = GAME
            .as_ref()
            .and_then(|(class, window)| first_desktop_window(class, window));
        self.handle
    }
}

fn new_failure(previous: &mut Option<HRESULT>, code: HRESULT) -> bool {
    previous.replace(code) != Some(code)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Target {
    Idle,
    Preparing,
    Busy,
    Game(u64),
}

#[derive(Default)]
struct Mask {
    window: Option<Window>,
    last_connected: Option<Instant>,
}

impl Mask {
    fn sync(&mut self, target: Target, now: Instant) -> Result<()> {
        match target {
            Target::Game(handle) => {
                let game = HWND(handle as _);
                // SAFETY: IsWindow accepts stale handles, including a game closed mid-run.
                if !unsafe { IsWindow(Some(game)) }.as_bool() {
                    self.window = None;
                    return Ok(());
                }
                self.last_connected = Some(now);
                if self
                    .window
                    .as_ref()
                    .is_none_or(|w| w.game != game || !w.alive())
                {
                    self.window = Some(Window::new(game)?);
                }
            }
            Target::Idle | Target::Preparing => {
                if self
                    .last_connected
                    .is_none_or(|seen| now.duration_since(seen) >= HANDOFF)
                {
                    self.window = None;
                }
            }
            Target::Busy => {} // Never flicker just because another thread is using the instance table.
        }
        if let Some(window) = &mut self.window {
            if window.alive() {
                window.position()?;
            } else {
                self.window = None;
            }
        }
        Ok(())
    }

    /// Give the shown cover the style the settings ask for.
    fn paint(&mut self, style: CoverStyle, now: Instant) {
        if let Some(window) = &mut self.window {
            window.refresh(style, now);
        }
    }
}

/// What the cover paints, read by `window_proc` on the cover's own thread.
#[derive(Default)]
struct Paint {
    style: CoverStyle,
    columns: usize,
    rows: usize,
    tiles: Vec<Rgb>,
}

thread_local! {
    static PAINT: RefCell<Paint> = RefCell::new(Paint::default());
}

fn colorref([red, green, blue]: Rgb) -> COLORREF {
    COLORREF(u32::from(red) | u32::from(green) << 8 | u32::from(blue) << 16)
}

/// Fill the cover's client area: one colour, or the mosaic's tiles.
fn paint(hwnd: HWND, hdc: HDC) {
    let mut area = RECT::default();
    // SAFETY: Our own window and a local RECT.
    if unsafe { GetClientRect(hwnd, &mut area) }.is_err() {
        return;
    }
    // The DC's own brush takes each colour in turn: no brush is made or deleted per tile.
    // SAFETY: A stock object, never deleted.
    let brush = HBRUSH(unsafe { GetStockObject(DC_BRUSH) }.0);
    let fill = |rect: &RECT, color: Rgb| {
        // SAFETY: This paint's DC, and the stock DC brush.
        unsafe {
            if SetDCBrushColor(hdc, colorref(color)).0 != CLR_INVALID {
                FillRect(hdc, rect, brush);
            }
        }
    };
    PAINT.with_borrow(|paint| match paint.style {
        CoverStyle::Solid(color) => fill(&area, color),
        CoverStyle::Mosaic
            if paint.tiles.len() != paint.columns * paint.rows || paint.tiles.is_empty() =>
        {
            fill(&area, BLACK)
        }
        CoverStyle::Mosaic => {
            let (width, height) = (area.right - area.left, area.bottom - area.top);
            let (columns, rows) = (paint.columns as i32, paint.rows as i32);
            for (index, &color) in paint.tiles.iter().enumerate() {
                let (column, row) = (index as i32 % columns, index as i32 / columns);
                let tile = RECT {
                    left: area.left + width * column / columns,
                    top: area.top + height * row / rows,
                    right: area.left + width * (column + 1) / columns,
                    bottom: area.top + height * (row + 1) / rows,
                };
                fill(&tile, color);
            }
        }
    });
}

/// Colours just left of the cover, one per mosaic row, read off the screen `EDGE_GAP` pixels
/// outside its `bounds`: never a pixel under the cover, nor the key hints just above it.
fn sample_edges(bounds: (i32, i32, i32, i32), rows: usize) -> Option<Vec<Rgb>> {
    let (x, y, _, height) = bounds;
    let (copy_width, copy_height) = (EDGE_GAP + 1, height);
    // SAFETY: Every DC and bitmap made here is released here; only the screen is read.
    unsafe {
        let screen = GetDC(None);
        if screen.is_invalid() {
            return None;
        }
        let memory = CreateCompatibleDC(Some(screen));
        let bitmap = CreateCompatibleBitmap(screen, copy_width, copy_height);
        let mut edge = None;
        if !memory.is_invalid() && !bitmap.is_invalid() {
            let previous = SelectObject(memory, bitmap.into());
            // The copy starts one pixel further left, so its column 1 is EDGE_GAP left of it.
            if BitBlt(
                memory,
                0,
                0,
                copy_width,
                copy_height,
                Some(screen),
                x - EDGE_GAP - 1,
                y,
                SRCCOPY,
            )
            .is_ok()
            {
                let pixel = |px: i32, py: i32| {
                    let value = GetPixel(memory, px, py).0;
                    (value != CLR_INVALID).then_some([
                        (value & 0xff) as u8,
                        (value >> 8 & 0xff) as u8,
                        (value >> 16 & 0xff) as u8,
                    ])
                };
                edge = (0..rows as i32)
                    .map(|row| pixel(1, (2 * row + 1) * height / (2 * rows as i32)))
                    .collect();
            }
            let _ = SelectObject(memory, previous);
        }
        if !bitmap.is_invalid() {
            let _ = DeleteObject(bitmap.into());
        }
        if !memory.is_invalid() {
            let _ = DeleteDC(memory);
        }
        ReleaseDC(None, screen);
        edge
    }
}

fn pump_messages() {
    let mut msg = MSG::default();
    // SAFETY: Only service the calling thread's queue, with a valid MSG buffer.
    unsafe {
        while PeekMessageW(&mut msg, None, 0, 0, PM_REMOVE).as_bool() {
            let _ = TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }
}

// Hidden game helpers and windows on another monitor cannot cover the game.
// Using them as insertion points can fail with ERROR_ACCESS_DENIED when they
// belong to an elevated process.
fn visible_above(game: HWND) -> Result<Option<HWND>> {
    let mut area = RECT::default();
    // SAFETY: The destination is a local RECT, and the game may close at any time.
    unsafe { GetWindowRect(game, &mut area)? };
    let mut current = game;
    // Bound even a constantly changing Z order by the session's USER handle limit.
    // A stable desktop can have thousands of hidden windows above the game.
    let mut checkpoint = game;
    for step in 1u32..=65_536 {
        // SAFETY: These window queries accept handles from other processes.
        unsafe {
            let Ok(next) = GetWindow(current, GW_HWNDPREV) else {
                return Ok(None);
            };
            if next == game || next == checkpoint {
                break;
            }
            let mut rect = RECT::default();
            if IsWindowVisible(next).as_bool()
                && !IsIconic(next).as_bool()
                && GetWindowRect(next, &mut rect).is_ok()
                && rect.left < area.right
                && rect.right > area.left
                && rect.top < area.bottom
                && rect.bottom > area.top
            {
                return Ok(Some(next));
            }
            // Brent's cycle detection: check progressively longer stretches
            // without allocating or making additional Win32 calls per frame.
            if step.is_power_of_two() {
                checkpoint = next;
            }
            current = next;
        }
    }
    Err(windows::core::Error::from(
        windows::Win32::Foundation::ERROR_RETRY.to_hresult(),
    ))
}

struct Window {
    game: HWND,
    hwnd: HWND,
    bounds: Option<(i32, i32, i32, i32)>,
    style: Option<CoverStyle>,
    // When and where the mosaic last read the colours around the cover.
    sampled: Option<(Instant, (i32, i32, i32, i32))>,
}

// The windows crate wraps DefWindowProcW in a Rust ABI function.
unsafe extern "system" fn window_proc(hwnd: HWND, msg: u32, w: WPARAM, l: LPARAM) -> LRESULT {
    match msg {
        // WM_PAINT fills every pixel: skip the class brush, which would flash black first.
        WM_ERASEBKGND => LRESULT(1),
        WM_PAINT => {
            let mut ps = PAINTSTRUCT::default();
            // SAFETY: Our own window, painted on its own thread with a local PAINTSTRUCT.
            unsafe {
                let hdc = BeginPaint(hwnd, &mut ps);
                if !hdc.is_invalid() {
                    paint(hwnd, hdc);
                }
                let _ = EndPaint(hwnd, &ps);
            }
            LRESULT(0)
        }
        _ => unsafe { DefWindowProcW(hwnd, msg, w, l) },
    }
}

impl Window {
    fn new(game: HWND) -> Result<Self> {
        const CLASS: windows::core::PCWSTR = w!("ObsycUidMask");
        static REGISTERED: LazyLock<Result<()>> = LazyLock::new(|| {
            // SAFETY: class name, default procedure and stock brush live for the whole process.
            unsafe {
                let class = WNDCLASSW {
                    lpfnWndProc: Some(window_proc),
                    hInstance: GetModuleHandleW(None)?.into(),
                    hbrBackground: HBRUSH(GetStockObject(BLACK_BRUSH).0),
                    lpszClassName: CLASS,
                    ..Default::default()
                };
                if RegisterClassW(&class) == 0 {
                    return Err(windows::core::Error::from_win32());
                }
            }
            Ok(())
        });
        REGISTERED.clone()?;
        // SAFETY: All operations run on the creating thread. Keep the popup unowned
        // so Windows never attaches our input queue to the game's UI thread.
        unsafe {
            let hwnd = CreateWindowExW(
                WS_EX_NOACTIVATE | WS_EX_LAYERED | WS_EX_TOOLWINDOW | WS_EX_TRANSPARENT,
                CLASS,
                w!(""),
                WS_POPUP,
                0,
                0,
                1,
                1,
                None,
                None,
                Some(GetModuleHandleW(None)?.into()),
                None,
            )?;
            // A new cover paints black until it reads the settings: never a previous cover's
            // tiles (the paint state belongs to this thread, not to the window).
            PAINT.with_borrow_mut(|paint| *paint = Paint::default());
            let window = Self {
                game,
                hwnd,
                bounds: None,
                style: None,
                sampled: None,
            };
            SetLayeredWindowAttributes(hwnd, COLORREF(0), 255, LWA_ALPHA)?;
            Ok(window)
        }
    }

    fn alive(&self) -> bool {
        // SAFETY: Either handle may have become stale since the previous frame.
        unsafe { IsWindow(Some(self.hwnd)).as_bool() && IsWindow(Some(self.game)).as_bool() }
    }

    fn position(&mut self) -> Result<()> {
        let mut area = RECT::default();
        let mut origin = POINT::default();
        let mut cloaked = 0u32;
        // SAFETY: Output buffers are local. Windows on other virtual desktops can
        // still have WS_VISIBLE, so also check the compositor's visibility flag.
        unsafe {
            let _ = DwmGetWindowAttribute(
                self.game,
                DWMWA_CLOAKED,
                (&raw mut cloaked).cast(),
                size_of::<u32>() as u32,
            );
            if cloaked != 0
                || IsIconic(self.game).as_bool()
                || !IsWindowVisible(self.game).as_bool()
            {
                self.hide();
                return Ok(());
            }
            GetClientRect(self.game, &mut area)?;
            ClientToScreen(self.game, &mut origin).ok()?;
        }
        let [x, y, right, bottom] = obsyc_telemetry::uid_cover_bounds(
            area.right.max(0) as u32,
            area.bottom.max(0) as u32,
        )
        .map_err(|_| windows::core::Error::from(windows::Win32::Foundation::E_INVALIDARG))?;
        if x >= right || y >= bottom {
            self.hide();
            return Ok(());
        }
        let bounds = (
            origin.x + x as i32,
            origin.y + y as i32,
            (right - x) as i32,
            (bottom - y) as i32,
        );
        // SAFETY: Only reposition our own popup. Follow the game's place in the
        // Z order even when Alt-Tab changes it without changing the client rectangle.
        unsafe {
            let topmost = |hwnd| GetWindowLongW(hwnd, GWL_EXSTYLE) as u32 & WS_EX_TOPMOST.0 != 0;
            let flags = SWP_NOACTIVATE | SWP_NOOWNERZORDER;
            // HWND_TOP can leave a non-activating popup behind the foreground
            // game. While it has focus, raise only our cover. On focus loss
            // immediately return to the game's own band and visible Z order.
            let foreground = GetForegroundWindow() == self.game;
            let game_topmost = topmost(self.game);
            let cover_topmost = foreground || game_topmost;
            if topmost(self.hwnd) != cover_topmost {
                let band = if cover_topmost {
                    HWND_TOPMOST
                } else {
                    HWND_NOTOPMOST
                };
                SetWindowPos(
                    self.hwnd,
                    Some(band),
                    0,
                    0,
                    0,
                    0,
                    flags | SWP_NOMOVE | SWP_NOSIZE,
                )?;
            }
            // A topmost cover already sits above a normal foreground game.
            // Do not reorder unrelated topmost windows in this case.
            let above = visible_above(self.game)?;
            let in_place = (foreground && !game_topmost) || above == Some(self.hwnd);
            if in_place && self.bounds == Some(bounds) && IsWindowVisible(self.hwnd).as_bool() {
                return Ok(());
            }
            let mut flags = flags | SWP_SHOWWINDOW;
            let after = if in_place {
                flags |= SWP_NOZORDER;
                None
            } else {
                // HWND_TOP keeps the popup in its own band when the adjacent
                // window is topmost but the game is not.
                Some(
                    above
                        .filter(|&h| topmost(h) == game_topmost)
                        .unwrap_or(HWND_TOP),
                )
            };
            SetWindowPos(
                self.hwnd, after, bounds.0, bounds.1, bounds.2, bounds.3, flags,
            )?;
            self.bounds = Some(bounds);
        }
        Ok(())
    }

    /// Follow the style in the settings; for the mosaic, re-read the colours around the cover
    /// now and then and when it moves, and repaint when anything changed.
    fn refresh(&mut self, style: CoverStyle, now: Instant) {
        let Some(bounds) = self.bounds else { return };
        let mut changed = self.style != Some(style);
        self.style = Some(style);
        let mut tiles = None;
        if style == CoverStyle::Mosaic
            && (changed
                || self.sampled.is_none_or(|(at, area)| {
                    area != bounds || now.duration_since(at) >= MOSAIC_SAMPLE
                }))
        {
            self.sampled = Some((now, bounds));
            let (columns, rows) = mosaic_grid(bounds.2, bounds.3);
            if let Some(left) = sample_edges(bounds, rows) {
                tiles = Some((columns, rows, mosaic_tiles(&left, columns, rows)));
            }
        }
        PAINT.with_borrow_mut(|paint| {
            paint.style = style;
            if let Some((columns, rows, tiles)) = tiles {
                if (paint.columns, paint.rows) != (columns, rows) || paint.tiles != tiles {
                    (paint.columns, paint.rows, paint.tiles) = (columns, rows, tiles);
                    changed = true;
                }
            }
        });
        if changed {
            // SAFETY: Our own window, on its own thread.
            unsafe {
                let _ = InvalidateRect(Some(self.hwnd), None, false);
            }
        }
    }

    fn hide(&mut self) {
        if self.bounds.take().is_some() {
            // SAFETY: Called on the thread that created the window.
            unsafe {
                let _ = ShowWindow(self.hwnd, SW_HIDE);
            }
        }
    }
}

impl Drop for Window {
    fn drop(&mut self) {
        // SAFETY: The popup is created and destroyed on the same thread.
        unsafe {
            let _ = DestroyWindow(self.hwnd);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn task_setting_is_opt_out_even_for_existing_profiles() {
        assert!(enabled(&json!({})));
        assert!(enabled(&json!({"globalOptionValues": {}})));
        for value in [true, false] {
            assert_eq!(
                enabled(
                    &json!({"globalOptionValues":{"TaskUidMask":{"type":"switch","value":value}}})
                ),
                value
            );
        }
    }

    #[test]
    fn repeated_failures_warn_only_on_change_or_after_recovery() {
        use windows::Win32::Foundation::{E_ACCESSDENIED, E_INVALIDARG};
        let mut previous = None;
        assert!(new_failure(&mut previous, E_ACCESSDENIED));
        assert!(!new_failure(&mut previous, E_ACCESSDENIED));
        assert!(new_failure(&mut previous, E_INVALIDARG));
        previous = None;
        assert!(new_failure(&mut previous, E_INVALIDARG));
    }

    #[test]
    fn no_cover_for_unconnected_or_idle_instances() {
        let state = Arc::new(ObsycState::default());
        let events = crate::EventBus::new(8);
        for trigger in [
            crate::RunTrigger::Manual,
            crate::RunTrigger::Startup,
            crate::RunTrigger::Schedule,
        ] {
            let run = crate::ActiveRun {
                id: "run".into(),
                trigger,
                started_at: 0,
                policy: None,
            };
            let reservation = crate::Reservation::acquire(&state, "test", run, &events).unwrap();
            assert!(state.uid_target(true) == Target::Preparing);
            drop(reservation);
            assert!(state.uid_target(true) == Target::Idle);
        }
    }

    #[test]
    fn cover_tracks_client_and_survives_same_window_handoff() -> Result<()> {
        // Offscreen top-level window, independent of any real game or monitor layout.
        unsafe {
            let game = CreateWindowExW(
                WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW,
                w!("STATIC"),
                w!(""),
                WS_POPUP,
                -12000,
                -9000,
                1280,
                720,
                None,
                None,
                None,
                None,
            )?;
            let _ = ShowWindow(game, SW_SHOWNOACTIVATE);
            // Over ssh Windows does not show the desktop itself, and so no window on it. Never skip
            // in CI: a skipped test counts as passed here.
            if !IsWindowVisible(GetDesktopWindow()).as_bool()
                && std::env::var_os("GITHUB_ACTIONS").is_none()
            {
                eprintln!("skip UID cover window test: no desktop that shows windows (ssh)");
                DestroyWindow(game)?;
                return Ok(());
            }
            assert!(IsWindowVisible(game).as_bool());
            let now = Instant::now();
            let mut mask = Mask::default();
            let target = Target::Game(game.0 as u64);
            mask.sync(target, now)?;
            let bar = mask.window.as_ref().unwrap().hwnd;
            assert!(GetWindow(bar, GW_OWNER).is_err());
            assert_eq!(visible_above(game)?, Some(bar));
            let styles = WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW;
            assert_eq!(GetWindowLongW(bar, GWL_EXSTYLE) as u32 & styles.0, styles.0);
            // The bar sits on the cover the policy gives for the client area (its own numbers are
            // pinned by the telemetry tests); here only the placement on the window is checked.
            for (width, height) in [
                (1280, 720),
                (1920, 1080),
                (3840, 2160),
                (1920, 1200),
                (2560, 1080),
                (3440, 1440),
                (5120, 1440),
                (1600, 1200),
                (2160, 1440),
            ] {
                let (x, y) = (-14000 + height, -10000);
                SetWindowPos(
                    game,
                    None,
                    x,
                    y,
                    width,
                    height,
                    SWP_NOZORDER | SWP_NOACTIVATE,
                )?;
                mask.sync(target, now)?;
                pump_messages();
                let mut rect = RECT::default();
                GetWindowRect(bar, &mut rect)?;
                let [left, top, right, bottom] =
                    obsyc_telemetry::uid_cover_bounds(width as u32, height as u32).unwrap();
                assert_eq!(
                    (rect.left, rect.top, rect.right, rect.bottom),
                    (
                        x + left as i32,
                        y + top as i32,
                        x + right as i32,
                        y + bottom as i32
                    )
                );
                assert!(IsWindowVisible(bar).as_bool());
            }
            // Simulate another application moving between the popup and the game.
            let other = CreateWindowExW(
                WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW,
                w!("STATIC"),
                w!(""),
                WS_POPUP,
                -12000,
                -9000,
                640,
                480,
                None,
                None,
                None,
                None,
            )?;
            // A hidden helper inserted between the game and its cover must
            // not become the anchor or cause a redundant Z-order change.
            SetWindowPos(
                other,
                Some(bar),
                0,
                0,
                0,
                0,
                SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE,
            )?;
            assert_eq!(GetWindow(game, GW_HWNDPREV)?, other);
            mask.sync(target, now)?;
            assert_eq!(GetWindow(game, GW_HWNDPREV)?, other);
            assert_eq!(visible_above(game)?, Some(bar));
            // A visible but disjoint window is also irrelevant to the cover.
            SetWindowPos(
                other,
                Some(bar),
                -18000,
                -9000,
                640,
                480,
                SWP_NOACTIVATE | SWP_SHOWWINDOW,
            )?;
            mask.sync(target, now)?;
            assert_eq!(GetWindow(game, GW_HWNDPREV)?, other);
            assert_eq!(visible_above(game)?, Some(bar));
            let mut cover_rect = RECT::default();
            GetWindowRect(bar, &mut cover_rect)?;
            // Keep a long chain of hidden helpers between the visible window and
            // the game. The cover still belongs immediately below that window.
            let mut helpers = Vec::new();
            for _ in 0..512 {
                let helper = Window::new(game)?;
                SetWindowPos(
                    helper.hwnd,
                    Some(other),
                    0,
                    0,
                    0,
                    0,
                    SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE,
                )?;
                helpers.push(helper);
            }
            SetWindowPos(
                other,
                Some(bar),
                cover_rect.left,
                cover_rect.top,
                640,
                480,
                SWP_NOACTIVATE,
            )?;
            mask.sync(target, now)?;
            assert!(IsWindowVisible(bar).as_bool());
            assert_eq!(visible_above(game)?, Some(bar));
            assert_eq!(visible_above(bar)?, Some(other));
            drop(helpers);
            DestroyWindow(other)?;
            for band in [HWND_TOPMOST, HWND_NOTOPMOST] {
                SetWindowPos(
                    game,
                    Some(band),
                    0,
                    0,
                    0,
                    0,
                    SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE,
                )?;
                mask.sync(target, now)?;
                // Windows may decline to raise a background process. The mask
                // must match the game's actual band, even when the request was ignored.
                assert_eq!(
                    GetWindowLongW(bar, GWL_EXSTYLE) as u32 & WS_EX_TOPMOST.0,
                    GetWindowLongW(game, GWL_EXSTYLE) as u32 & WS_EX_TOPMOST.0
                );
                assert_eq!(visible_above(game)?, Some(bar));
            }

            let _ = ShowWindow(game, SW_SHOWMINNOACTIVE);
            mask.sync(target, now)?;
            assert!(!IsWindowVisible(bar).as_bool());
            let _ = ShowWindow(game, SW_SHOWNOACTIVATE);
            mask.sync(target, now)?;
            assert!(IsWindowVisible(bar).as_bool());
            let _ = ShowWindow(game, SW_HIDE);
            mask.sync(target, now)?;
            assert!(!IsWindowVisible(bar).as_bool());
            let _ = ShowWindow(game, SW_SHOWNOACTIVATE);
            mask.sync(target, now)?;
            mask.sync(Target::Idle, now + Duration::from_millis(100))?;
            mask.sync(Target::Preparing, now + Duration::from_secs(1))?;
            mask.sync(target, now + Duration::from_secs(1))?;
            assert_eq!(mask.window.as_ref().unwrap().hwnd, bar);
            assert!(IsWindowVisible(bar).as_bool());
            mask.sync(Target::Idle, now + Duration::from_secs(1) + HANDOFF)?;
            assert!(!IsWindow(Some(bar)).as_bool());
            mask.sync(target, now + Duration::from_secs(3))?;
            DestroyWindow(game)?;
            mask.sync(target, now + Duration::from_secs(4))?;
            assert!(mask.window.is_none());
        }
        Ok(())
    }
}

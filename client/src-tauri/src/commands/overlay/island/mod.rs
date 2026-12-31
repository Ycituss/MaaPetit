//! Each coordinator owns its own Win32 popup. No shared HWND, event bus or ledger.
use super::{mouse_guard_armed, win32_overlay, ScreenRect};
#[cfg(test)]
use windows::Win32::UI::HiDpi::GetDpiForWindow;
use windows::{
    core::Result,
    Win32::{
        Foundation::{E_FAIL, HWND, POINT},
        UI::WindowsAndMessaging::*,
    },
};

pub(super) mod business;
use obsyc_island::{self as native, comparison, window::Popup, Capsule};
pub(super) mod diagnostics;
mod filters;
mod icons;
pub(crate) mod resident;
pub(crate) mod feed;
mod input;
mod placement;

#[derive(Default)]
pub(super) struct Host {
    popup: Option<Popup>,
    last: Option<(Capsule, (i32, i32))>,
    protected: Option<bool>,
    retry_at: Option<std::time::Instant>,
    retry_count: u32,
    basic: bool,
    rebuild_attempted: bool,
    input: input::Input,
    placement: placement::Placement,
    comparison: comparison::Cache,
    versions: comparison::Versions,
    icons: icons::IconCache,
    z_order: super::z_order::Tracker,
    scale: f64,
}

impl Drop for Host {
    fn drop(&mut self) {
        self.release_surface();
    }
}

impl Host {
    pub(super) fn sync_placement(&mut self, o: &super::fishing::FishingOverlayOptions) -> bool {
        if !self.placement.sync(o) {
            return false;
        }
        // Clear pointer capture, open menus, search editors and hover state before recomposing.
        if let Some(popup) = &self.popup {
            self.input.cancel(popup.hwnd());
        }
        self.input.clear_transient();
        self.input.pending = None;
        self.last = None;
        true
    }

    // Release on device failure or temporary loss of the game anchor.
    // Preserve analysis, paging and frozen history, never stale pointer actions.
    fn release_surface(&mut self) {
        // Destroy the owned search edit before its parent HWND.
        self.input.clear_transient();
        if let Some(popup) = self.popup.take() {
            self.input.cancel(popup.hwnd());
        }
        self.input.pending = None;
        self.comparison = Default::default();
        self.versions = Default::default();
        self.z_order = Default::default();
        self.last = None;
        self.protected = None;
    }

    fn presentation_failed(&mut self) {
        self.release_surface();
        if self.rebuild_attempted {
            self.suspend();
        } else {
            self.rebuild_attempted = true;
        }
    }

    pub(super) fn backoff_seconds(&self) -> u64 {
        1u64 << self.retry_count.min(5)
    }

    pub(super) fn suspend(&mut self) {
        self.release_surface();
        // A device reset or capture-affinity failure can outlive two ticks.
        // Stay hidden between probes, retaining the selected drawer and lock.
        let seconds = self.backoff_seconds();
        self.retry_count = self.retry_count.saturating_add(1);
        self.retry_at = Some(std::time::Instant::now() + std::time::Duration::from_secs(seconds));
        log::warn!("Native island presentation failed repeatedly; retrying in {seconds}s");
    }
    pub(super) fn cooling_down(&self) -> bool {
        self.retry_at.is_some()
    }
    pub(super) fn available(&mut self) -> bool {
        if let Some(deadline) = self.retry_at {
            if std::time::Instant::now() < deadline {
                return false;
            }
            self.retry_at = None;
            self.rebuild_attempted = false;
        }
        true
    }
    pub(super) fn wake_if_suspended(&mut self) {
        if self.retry_at.is_some() {
            self.retry_at = None;
            self.rebuild_attempted = false;
        }
    }
    pub(super) fn hide(&mut self) {
        self.release_surface();
        self.retry_at = None;
        self.retry_count = 0;
        self.basic = false;
        self.rebuild_attempted = false;
        self.input = Default::default();
        self.placement.end_preview();
    }

    fn switch_scene(&mut self, scene: &str) {
        if self.input.scene == scene {
            return;
        }
        if let Some(popup) = &self.popup {
            self.input.cancel(popup.hwnd());
        }
        self.input.filters.close_editor();
        // Never hit-test queued pointer messages against the old drawer.
        self.last = None;
        self.rebuild_attempted = false;
        self.input = Default::default();
        self.comparison = Default::default();
        self.versions = Default::default();
        self.input.scene = scene.to_owned();
        if matches!(scene, "fish" | "beachcombing") {
            self.input.update(input::Action::Scope(false));
        }
    }

    fn drawer(
        &mut self,
        frame: &mut Capsule,
        controls: Vec<(String, bool)>,
        rows: Vec<(String, bool)>,
        debug: bool,
        more: &str,
    ) {
        const LIMIT: usize = 8;
        let count = rows.len();
        self.input.offset = self.input.offset.min(count.saturating_sub(LIMIT));
        let visible: Vec<_> = rows
            .into_iter()
            .skip(self.input.offset)
            .take(LIMIT)
            .collect();
        let top = frame.height;
        frame.height += 60 + visible.len() as u32 * 23;
        frame.drawer = Some(native::Drawer {
            top,
            debug,
            controls,
            rows: visible,
            offset: self.input.offset,
            count,
            capacity: LIMIT,
            more: more.to_owned(),
            ..Default::default()
        });
    }
    fn apply_collapse(&mut self, frame: &mut Capsule, mode: &str, seconds: u32) {
        if self.input.compact(mode, seconds, frame.locked) {
            if matches!(mode, "auto-dot" | "auto") {
                self.input.collapse();
            }
            Self::make_dot(frame);
        }
    }

    fn make_dot(frame: &mut Capsule) {
        frame.width = 44;
        frame.height = 44;
        frame.show_dot = true;
        frame.drawer = None;
        frame.shimmer = 0.;
    }

    pub(super) fn sanitize_basic(frame: &mut Capsule) {
        frame.height = 44;
        frame.width = 484;
        frame.drawer = None;
        frame.locked = true;
        frame.shimmer = 0.0;
    }

    pub(super) fn show(
        &mut self,
        mut frame: Capsule,
        anchor: ScreenRect,
        avoid: Option<ScreenRect>,
        protect: bool,
        allow_hover_expand: bool,
        position: impl Fn(i32, i32, f64) -> (i32, i32),
    ) -> Result<()> {
        if self.basic {
            Self::sanitize_basic(&mut frame);
        }
        let mut logical_width = if frame.compact() { 44 } else { 484 };
        // Transient tiny or zero game rects during fullscreen/windowed transitions
        // should temporarily hide the surface without burning the retry budget.
        let fits = |width: i32, height: i32| {
            // Fitting the long side may leave the other side too small to render.
            let fit = (anchor.width() as f64 / width as f64)
                .min(anchor.height() as f64 / height as f64);
            (height as f64 * fit).round() >= 32.
                && (width == 44 || (width as f64 * fit).round() >= 120.)
        };
        if anchor.width() < 120 || anchor.height() < 32 || !fits(logical_width, frame.height as i32) {
            self.release_surface();
            return Ok(());
        }
        let (x, y) = position(logical_width, frame.height as i32, 1.);
        // SAFETY: standard STATIC class, no custom callback. All operations, including
        // message dispatch and teardown, execute on the coordinator owning this popup.
        unsafe {
            if self.popup.is_none() {
                self.popup = Some(Popup::new(x, y)?);
            }
            let popup = self.popup.as_ref().ok_or(E_FAIL)?;
            let hwnd = popup.hwnd();
            self.input.pump(
                hwnd,
                self.last.as_ref().filter(|_| !self.basic),
                frame.locked,
                allow_hover_expand,
            )?;
            if !self.basic && self.input.hold_dot(self.last.as_ref()) {
                Self::make_dot(&mut frame);
                logical_width = 44;
            }
            if let Some(drawer) = frame.drawer.as_mut() {
                drawer.scroll_hover = self.input.scroll_hover;
                drawer.menu = self.input.menu;
            }
            if !IsWindow(Some(hwnd)).as_bool() {
                return Err(E_FAIL.into());
            }
            if self.protected != Some(protect) {
                popup.protect(protect)?;
                self.protected = Some(protect);
                self.last = None;
            }
            let drag = self.input.drag.or(match self.input.pending {
                Some(input::Action::Drag(x, y)) => Some((x, y)),
                _ => None,
            });
            let scale =
                popup.scale_at(drag.unwrap_or((x, y)), logical_width, frame.height as i32)?;
            self.scale = scale;
            let fit = scale
                .min(anchor.width() as f64 / logical_width as f64)
                .min(anchor.height() as f64 / frame.height as f64)
                .min(2048. / frame.height as f64);
            frame.width = (logical_width as f64 * fit).round() as u32;
            frame.height = (frame.height as f64 * fit).round() as u32;
            if !frame.valid() {
                return Err(E_FAIL.into());
            }
            let (width, height) = (frame.width as i32, frame.height as i32);
            let pos = drag.unwrap_or_else(|| position(width, height, scale));
            let area = ScreenRect {
                left: pos.0,
                top: pos.1,
                right: pos.0.saturating_add(width),
                bottom: pos.1.saturating_add(height),
            };
            if avoid.is_some_and(|game| super::rects_overlap(game, area)) {
                let _ = ShowWindow(hwnd, SW_HIDE);
                self.z_order = Default::default();
                self.last = None;
                self.input.cancel(hwnd);
                self.input.clear_transient();
                self.input.pending = None;
                return Ok(());
            }
            if !self.last.as_ref().is_some_and(|(old, _)| old == &frame) {
                let position = POINT { x: pos.0, y: pos.1 };
                if self.basic {
                    native::present_basic(hwnd, &frame, position)?;
                } else if let Ok(pixels) = native::render(&frame) {
                    native::present_at(hwnd, &frame, &pixels, position)?;
                } else {
                    // Rebuild once. A repeated paint failure degrades to GDI on
                    // the next tick. Affinity failures never enter this branch.
                    if self.rebuild_attempted {
                        self.basic = true;
                        self.rebuild_attempted = false;
                        log::warn!("Native island paint unavailable, using read-only status");
                    }
                    return Err(E_FAIL.into());
                }
            }
            popup.show_at(pos, self.last.as_ref().is_none_or(|(_, p)| *p != pos))?;
            self.z_order
                .update_hwnd("native_island", hwnd.0 as usize, area, true);
            self.rebuild_attempted = false;
            self.retry_count = 0;
            self.last = Some((frame, pos));
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests;

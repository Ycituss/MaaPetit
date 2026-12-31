//! Single-owner Win32 popup. Dropping the owner hides and destroys its HWND.
use windows::{
    core::{w, Result},
    Win32::{
        Foundation::{E_FAIL, HWND, POINT},
        UI::{HiDpi::GetDpiForWindow, WindowsAndMessaging::*},
    },
};

pub struct Popup(HWND);

impl Popup {
    pub fn new(x: i32, y: i32) -> Result<Self> {
        // SAFETY: built-in STATIC class with no user callback or borrowed state.
        unsafe {
            Ok(Self(CreateWindowExW(
                WS_EX_LAYERED | WS_EX_NOACTIVATE | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW,
                w!("STATIC"),
                w!("Obsyc Island"),
                WS_POPUP | WINDOW_STYLE(0x100), // SS_NOTIFY
                x,
                y,
                1,
                1,
                None,
                None,
                None,
                None,
            )?))
        }
    }

    pub fn hwnd(&self) -> HWND {
        self.0
    }

    pub fn protect(&self, protect: bool) -> Result<()> {
        // SAFETY: never expose a frame before the requested affinity is applied.
        unsafe {
            let _ = ShowWindow(self.0, SW_HIDE);
            SetWindowDisplayAffinity(
                self.0,
                if protect {
                    WDA_EXCLUDEFROMCAPTURE
                } else {
                    WDA_NONE
                },
            )
        }
    }

    pub fn scale_at(
        &self,
        origin: (i32, i32),
        logical_width: i32,
        logical_height: i32,
    ) -> Result<f64> {
        // SAFETY: the monitor is queried synchronously, with a window DPI fallback.
        unsafe {
            // The HWND can still report the previous monitor on the first frame
            // after reconnect. Resolve the destination before allocating a bitmap.
            use windows::Win32::{
                Graphics::Gdi::{MonitorFromPoint, MONITOR_DEFAULTTONEAREST},
                UI::HiDpi::{GetDpiForMonitor, MDT_EFFECTIVE_DPI},
            };
            let (left, top) = origin;
            let center = POINT {
                x: left.saturating_add(logical_width / 2),
                y: top.saturating_add(logical_height / 2),
            };
            let target = MonitorFromPoint(center, MONITOR_DEFAULTTONEAREST);
            // Windows can reassign an HWND to the surviving monitor before it
            // sends WM_DPICHANGED, so matching monitor handles are insufficient.
            let (mut dx, mut dy) = (0, 0);
            let dpi = if GetDpiForMonitor(target, MDT_EFFECTIVE_DPI, &mut dx, &mut dy).is_ok()
                && (48..=768).contains(&dx)
            {
                dx
            } else {
                GetDpiForWindow(self.0)
            };
            if !(48..=768).contains(&dpi) {
                return Err(E_FAIL.into());
            }
            let scale = dpi as f64 / 96.;
            Ok(scale)
        }
    }

    pub fn show_at(&self, pos: (i32, i32), moved: bool) -> Result<()> {
        // SAFETY: this thread owns the popup, and showing it must not activate it.
        unsafe {
            // An iconic popup can still have both WS_VISIBLE and WS_EX_TOPMOST.
            // SW_RESTORE would activate the overlay and interrupt the game.
            let minimized = IsIconic(self.0).as_bool();
            let hidden = !IsWindowVisible(self.0).as_bool();
            let not_topmost =
                GetWindowLongW(self.0, GWL_EXSTYLE) as u32 & WS_EX_TOPMOST.0 == 0;
            if minimized || hidden {
                let _ = ShowWindow(self.0, SW_SHOWNOACTIVATE);
            }
            if moved || minimized || hidden || not_topmost {
                SetWindowPos(
                    self.0,
                    Some(HWND_TOPMOST),
                    pos.0,
                    pos.1,
                    0,
                    0,
                    SWP_NOSIZE | SWP_NOACTIVATE | SWP_SHOWWINDOW,
                )?;
            }
        }
        Ok(())
    }
}

impl Drop for Popup {
    fn drop(&mut self) {
        // SAFETY: hide first even if destruction fails.
        unsafe {
            let _ = ShowWindow(self.0, SW_HIDE);
            let _ = DestroyWindow(self.0);
        }
    }
}

#[test]
#[ignore = "requires an interactive Windows desktop"]
fn restores_topmost_without_moving_or_activating() {
    let popup = Popup::new(20, 20).unwrap();
    let hwnd = popup.hwnd();
    // SAFETY: only the test-owned popup is reordered.
    unsafe {
        let foreground = GetForegroundWindow();
        popup.show_at((20, 20), true).unwrap();
        SetWindowPos(
            hwnd,
            Some(HWND_NOTOPMOST),
            0,
            0,
            0,
            0,
            SWP_NOSIZE | SWP_NOMOVE | SWP_NOACTIVATE,
        )
        .unwrap();
        assert_eq!(
            GetWindowLongW(hwnd, GWL_EXSTYLE) as u32 & WS_EX_TOPMOST.0,
            0
        );
        popup.show_at((20, 20), false).unwrap();
        assert_ne!(
            GetWindowLongW(hwnd, GWL_EXSTYLE) as u32 & WS_EX_TOPMOST.0,
            0
        );
        assert_eq!(GetForegroundWindow(), foreground);
    }
}

#[test]
#[ignore = "requires an interactive Windows desktop"]
fn restores_minimized_popup_without_activation() {
    let popup = Popup::new(20, 20).unwrap();
    // SAFETY: the minimized window belongs to this test.
    unsafe {
        let foreground = GetForegroundWindow();
        popup.show_at((20, 20), true).unwrap();
        let _ = ShowWindow(popup.hwnd(), SW_SHOWMINNOACTIVE);
        assert!(IsIconic(popup.hwnd()).as_bool());
        popup.show_at((20, 20), false).unwrap();
        assert!(!IsIconic(popup.hwnd()).as_bool());
        assert_eq!(GetForegroundWindow(), foreground);
    }
}

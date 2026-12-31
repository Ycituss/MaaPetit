//! Dedicated Win32 surface for the synthetic fixture. No WebviewWindowBuilder.
use crate::ledger::Snapshot;
use obsyc_island::{present_at, render, window::Popup, Capsule};
use windows::{
    core::Result,
    Win32::{
        Foundation::{E_FAIL, POINT},
        UI::{HiDpi::GetDpiForWindow, WindowsAndMessaging::*},
    },
};

#[derive(Default)]
pub struct Surface {
    window: Option<Popup>,
    last: Option<(Snapshot, bool, u32)>,
    pub draws: u32,
}

impl Surface {
    pub fn visible(&self) -> bool {
        self.window
            .as_ref()
            .is_some_and(|w| unsafe { IsWindowVisible(w.hwnd()).as_bool() })
    }
    pub fn close(&mut self) {
        self.window.take();
        self.last = None;
    }
    pub fn update(&mut self, visible: bool, active: bool, data: Snapshot) -> Result<()> {
        // SAFETY: all HWND operations happen serially on the owner thread.
        unsafe {
            if !visible {
                if let Some(window) = &self.window {
                    let _ = ShowWindow(window.hwnd(), SW_HIDE);
                }
                self.last = None;
                return Ok(());
            }
            if self.window.is_none() {
                let window = Popup::new(0, 0)?;
                window.protect(true)?;
                self.window = Some(window);
            }
            let hwnd = self.window.as_ref().ok_or(E_FAIL)?.hwnd();
            let dpi = GetDpiForWindow(hwnd);
            if !(48..=768).contains(&dpi) {
                return Err(E_FAIL.into());
            }
            if self.last == Some((data, active, dpi)) && self.visible() {
                return Ok(());
            }
            let width = (484 * dpi + 48) / 96;
            let height = (115 * dpi + 48) / 96;
            let frame = Capsule {
                drawer: None,
                panel: None,
                width,
                height,
                theme: "dark".into(),
                opacity: 0.94,
                today: false,
                locked: true,
                show_dot: false,
                danger: false,
                session: "海岸钓鱼 · 回放".into(),
                version: String::new(),
                delta: String::new(),
                labels: ["已钓鱼数", "实际效率", "预估效率", "预计收益"].map(String::from),
                values: data.values(),
                status: if active { "钓鱼中" } else { "已停止" }.into(),
                detail: format!("抛竿 {} 次", data.casts),
                progress: 0.,
                accent: 0x38bdf8,
                ..Default::default()
            };
            let pixels = render(&frame)?;
            let x = (GetSystemMetrics(SM_CXSCREEN) - width as i32).max(0) / 2;
            present_at(hwnd, &frame, &pixels, POINT { x, y: 0 })?;
            self.window.as_ref().ok_or(E_FAIL)?.show_at((x, 0), true)?;
            if !self.visible() {
                return Err(E_FAIL.into());
            }
            self.last = Some((data, active, dpi));
            self.draws += 1;
            Ok(())
        }
    }
}

pub fn pump() {
    // SAFETY: dispatch only on the thread owning the replay popup.
    unsafe {
        let mut msg = MSG::default();
        for _ in 0..64 {
            if !PeekMessageW(&mut msg, None, 0, 0, PM_REMOVE).as_bool() {
                break;
            }
            let _ = TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }
}

// Create the message queue before the reader can publish the first command.
pub fn owner() -> u32 {
    pump();
    unsafe { windows::Win32::System::Threading::GetCurrentThreadId() }
}
pub fn wake(id: u32) {
    // The queue may already be full, in which case its owner is awake.
    unsafe {
        let _ = PostThreadMessageW(id, WM_APP, Default::default(), Default::default());
    }
}
pub fn wait() -> Result<()> {
    // The reader posts after sending and after dropping the sender. A wake
    // racing try_recv stays in the queue until this thread consumes it.
    unsafe { WaitMessage() }
}

//! Shared Direct2D raster and protected popup presentation.
#[path = "paint.rs"]
mod paint;

pub use paint::decode_icon_bytes;

use crate::Capsule;
use windows::{
    core::Result,
    Win32::{
        Foundation::{COLORREF, HWND, POINT, SIZE},
        Graphics::Gdi::*,
        UI::WindowsAndMessaging::*,
    },
};

// A temporary top-down DIB. Never keep an HDC or a selected bitmap across calls.
pub fn present_at(hwnd: HWND, frame: &Capsule, pixels: &[u8], position: POINT) -> Result<()> {
    present_dib(hwnd, frame, Some(pixels), position)
}

// Device-independent, read-only status when Direct2D/DirectWrite cannot start.
// Use the same protected popup, never a second window or an unprotected DC.
pub fn present_basic(hwnd: HWND, frame: &Capsule, position: POINT) -> Result<()> {
    present_dib(hwnd, frame, None, position)
}

fn present_dib(hwnd: HWND, frame: &Capsule, pixels: Option<&[u8]>, position: POINT) -> Result<()> {
    if !frame.valid() {
        return Err(windows::Win32::Foundation::E_FAIL.into());
    }
    let (cx, cy) = (frame.width as i32, frame.height as i32);
    let info = BITMAPINFO {
        bmiHeader: BITMAPINFOHEADER {
            biSize: size_of::<BITMAPINFOHEADER>() as u32,
            biWidth: cx,
            biHeight: -cy,
            biPlanes: 1,
            biBitCount: 32,
            biCompression: BI_RGB.0,
            ..Default::default()
        },
        ..Default::default()
    };
    // SAFETY: validated dimensions bound the DIB size. The bitmap owns bits until
    // DeleteObject, and UpdateLayeredWindow copies the data synchronously.
    unsafe {
        let mut bits = std::ptr::null_mut();
        let bitmap = CreateDIBSection(None, &info, DIB_RGB_COLORS, &mut bits, None, 0)?;
        let dc = CreateCompatibleDC(None);
        let result = (|| {
            if bits.is_null()
                || dc.is_invalid()
                || pixels.is_some_and(|p| p.len() != (cx * cy * 4) as usize)
            {
                return Err(windows::core::Error::from_win32());
            }
            let old = SelectObject(dc, bitmap.into());
            if old.is_invalid() {
                return Err(windows::core::Error::from_win32());
            }
            if let Some(pixels) = pixels {
                std::ptr::copy_nonoverlapping(pixels.as_ptr(), bits.cast(), pixels.len());
            } else {
                let count = (cx * cy) as usize;
                std::slice::from_raw_parts_mut(bits.cast::<u32>(), count).fill(0xff172438);
                let _ = SetBkMode(dc, TRANSPARENT);
                let _ = SetTextColor(dc, COLORREF(0xffffff));
                let mut area = windows::Win32::Foundation::RECT {
                    left: 6,
                    top: 0,
                    right: cx - 6,
                    bottom: cy,
                };
                let mut label = format!(
                    "{}   {}   {}",
                    frame.session,
                    frame.status,
                    frame.values.join("   ")
                );
                if let Some(assist) = &frame.resident_assist {
                    label = format!("{}   {label}", assist.text);
                }
                let mut label: Vec<u16> = label.encode_utf16().collect();
                let drawn = DrawTextW(
                    dc,
                    &mut label,
                    &mut area,
                    DT_SINGLELINE | DT_VCENTER | DT_END_ELLIPSIS | DT_NOPREFIX,
                );
                let flushed = GdiFlush().as_bool();
                if !flushed || drawn == 0 {
                    SelectObject(dc, old);
                    return Err(windows::Win32::Foundation::E_FAIL.into());
                }
                for pixel in std::slice::from_raw_parts_mut(bits.cast::<u32>(), count) {
                    *pixel |= 0xff000000;
                }
            }
            let blend = BLENDFUNCTION {
                BlendOp: AC_SRC_OVER as u8,
                BlendFlags: 0,
                SourceConstantAlpha: 255,
                AlphaFormat: AC_SRC_ALPHA as u8,
            };
            let outcome = UpdateLayeredWindow(
                hwnd,
                None,
                Some(&position),
                Some(&SIZE { cx, cy }),
                Some(dc),
                Some(&POINT::default()),
                COLORREF(0),
                Some(&blend),
                ULW_ALPHA,
            );
            SelectObject(dc, old);
            outcome
        })();
        if !dc.is_invalid() {
            let _ = DeleteDC(dc);
        }
        let _ = DeleteObject(bitmap.into());
        result
    }
}

pub fn render(frame: &Capsule) -> Result<Vec<u8>> {
    // Fault injection is confined to opt-in builds. The device case fails after
    // the first successful paint so the cleanup path owns an existing surface.
    #[cfg(feature = "island-replay")]
    {
        use std::sync::atomic::{AtomicBool, Ordering};
        static STARTED: AtomicBool = AtomicBool::new(false);
        let fault = std::env::var("OBSYC_CAPSULE_FAULT").unwrap_or_default();
        if fault == "init" || (fault == "device" && STARTED.load(Ordering::Relaxed)) {
            return Err(windows::Win32::Foundation::E_FAIL.into());
        }
        let pixels = paint::paint(frame)?;
        STARTED.store(true, Ordering::Relaxed);
        Ok(pixels)
    }
    #[cfg(not(feature = "island-replay"))]
    paint::paint(frame)
}

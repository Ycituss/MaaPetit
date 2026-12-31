//! A short-lived, noninteractive effect. Never reuse the draggable fishing window.
use obsyc_obsyc::ObsycState;
use std::sync::Arc;
use tauri::{Manager, State, WebviewWindow};

const LABEL: &str = "radiant-catch";

pub(super) fn close(app: &tauri::AppHandle) {
    if let Some(effect) = app.get_webview_window(LABEL) {
        let _ = effect.hide();
        let _ = effect.destroy();
    }
}

#[cfg(windows)]
struct Playback;

#[cfg(windows)]
static PLAYING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[cfg(windows)]
impl Drop for Playback {
    fn drop(&mut self) {
        PLAYING.store(false, std::sync::atomic::Ordering::Release);
    }
}

#[tauri::command]
pub async fn show_radiant_catch(
    window: WebviewWindow,
    state: State<'_, Arc<ObsycState>>,
    instance_id: String,
    fish: String,
    detail: String,
    whale: bool,
) -> Result<bool, String> {
    if window.label() != "main" || fish.chars().count() > 40 || detail.len() > 256 {
        return Err("Invalid radiant effect request".into());
    }
    #[cfg(windows)]
    {
        use tokio::sync::Notify;
        let Some(target) = obsyc_obsyc::radiant_target(&state, &instance_id) else {
            return Ok(obsyc_obsyc::is_radiant_stopped(&state, &instance_id));
        };
        let app = window.app_handle();
        let Some(rect) = native::foreground_rect(target.0) else {
            return Ok(false);
        };
        if PLAYING.swap(true, std::sync::atomic::Ordering::Acquire) {
            return Ok(false);
        }
        let _playback = Playback;
        let ready = Arc::new(Notify::new());
        let loaded = ready.clone();
        let finished = Arc::new(Notify::new());
        let completed = finished.clone();
        let data = serde_json::to_string(&(fish, detail, whale)).map_err(|e| e.to_string())?;
        let mut builder = tauri::WebviewWindowBuilder::new(
            app,
            LABEL,
            tauri::WebviewUrl::App("radiant.html".into()),
        )
        .initialization_script(format!("window.radiantCatch = {data};"))
        .on_page_load(move |_, payload| {
            if payload.event() == tauri::webview::PageLoadEvent::Finished {
                loaded.notify_one();
            }
        })
        .on_document_title_changed(move |_, title| {
            if title == "radiant-finished" {
                completed.notify_one();
            }
        })
        .decorations(false)
        .shadow(false)
        .skip_taskbar(true)
        .resizable(false)
        .transparent(true)
        .visible(false)
        .focused(false)
        .focusable(false)
        .always_on_top(true);
        if let Some(data_dir) = obsyc_core::webview_data_dir() {
            builder = builder.data_directory(data_dir.to_path_buf());
        }
        let effect = builder.build().map_err(|e| e.to_string())?;
        let result = native::play(&effect, rect, &ready, &finished, || {
            obsyc_obsyc::radiant_target(&state, &instance_id) == Some(target)
                && native::foreground_rect(target.0) == Some(rect)
        })
        .await;
        let _ = effect.hide();
        let _ = effect.destroy();
        result.map_err(|e| e.to_string())
    }
    #[cfg(not(windows))]
    {
        let _ = (instance_id, state, whale);
        Ok(false)
    }
}

#[cfg(windows)]
mod native {
    use super::super::{win32_overlay::probe_game_window, ScreenRect};
    use std::{
        ffi::c_void,
        time::{Duration, Instant},
    };
    use tauri::{PhysicalPosition, PhysicalSize, WebviewWindow};

    #[link(name = "user32")]
    extern "system" {
        fn GetWindowDisplayAffinity(hwnd: *mut c_void, affinity: *mut u32) -> i32;
        fn GetWindowLongW(hwnd: *mut c_void, index: i32) -> i32;
    }

    pub(super) fn foreground_rect(handle: u64) -> Option<ScreenRect> {
        let game = probe_game_window()?;
        if game.hwnd as u64 != handle || game.minimized || !game.is_foreground {
            return None;
        }
        game.client_rect
    }

    fn isolated(affinity: u32, style: i32) -> bool {
        const EXCLUDED: u32 = 0x11;
        const TRANSPARENT_NOACTIVATE: i32 = 0x20 | 0x08000000 | 0x00080000;
        affinity == EXCLUDED && style & TRANSPARENT_NOACTIVATE == TRANSPARENT_NOACTIVATE
    }

    #[test]
    fn requires_capture_exclusion_and_both_input_guards() {
        assert!(isolated(0x11, 0x08080020));
        assert!(!isolated(0x11, 0x08000020));
        assert!(!isolated(0, 0x08080020));
        assert!(!isolated(1, 0x08080020));
        assert!(!isolated(0x11, 0x08080000));
        assert!(!isolated(0x11, 0x00080020));
    }

    fn protected(window: &WebviewWindow) -> bool {
        let Ok(hwnd) = window.hwnd() else {
            return false;
        };
        let mut affinity = 0;
        // Verify the applied bits, not just successful submission to the UI thread.
        unsafe {
            GetWindowDisplayAffinity(hwnd.0, &mut affinity) != 0
                && isolated(affinity, GetWindowLongW(hwnd.0, -20))
        }
    }

    pub(super) async fn play(
        window: &WebviewWindow,
        rect: ScreenRect,
        ready: &tokio::sync::Notify,
        finished: &tokio::sync::Notify,
        current: impl Fn() -> bool,
    ) -> tauri::Result<bool> {
        if tokio::time::timeout(Duration::from_secs(5), ready.notified())
            .await
            .is_err()
        {
            return Ok(false);
        }
        window.set_position(PhysicalPosition::new(rect.left, rect.top))?;
        window.set_size(PhysicalSize::new(rect.width() as u32, rect.height() as u32))?;
        window.set_ignore_cursor_events(true)?;
        window.set_content_protected(true)?;
        if !protected(window) || !current() {
            log::debug!("Skipping radiant effect: capture or foreground guard failed");
            return Ok(false);
        }
        window.show()?;
        window.eval("window.startRadiant()")?;
        let started = Instant::now();
        // The island animation owns the lifetime. This deadline only covers a
        // stalled or crashed renderer, not the WebView cold start.
        while started.elapsed() < Duration::from_secs(11) {
            if tokio::time::timeout(Duration::from_millis(80), finished.notified())
                .await
                .is_ok()
            {
                return Ok(true);
            }
            if !current() || !protected(window) {
                return Ok(true);
            }
        }
        Ok(true)
    }
}

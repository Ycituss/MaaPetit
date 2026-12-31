use super::super::win32_overlay::{
    configure_overlay_window, foreground_game_rect, show_no_activate,
};
use std::{sync::Arc, time::Duration};
use tauri::{AppHandle, Manager, WebviewUrl, WebviewWindow, WebviewWindowBuilder};
use tokio::sync::{Mutex, Notify};

const LABEL: &str = "story-auction-preview";
const FAILED: &str = "story preview unavailable";
static SESSION: Mutex<Option<tauri::async_runtime::JoinHandle<()>>> = Mutex::const_new(None);

pub(crate) fn close(app: &AppHandle) {
    if let Some(window) = app.get_webview_window(LABEL) {
        let _ = window.destroy();
    }
}

pub(super) async fn dismiss(main: &WebviewWindow) {
    let mut timer = SESSION.lock().await;
    if let Some(task) = timer.take() {
        task.abort();
    }
    close(main.app_handle());
}

async fn create(app: &AppHandle) -> Result<WebviewWindow, &'static str> {
    let ready = Arc::new(Notify::new());
    let loaded = ready.clone();
    // The blank local document never loads the application or any remote assets.
    let mut builder = WebviewWindowBuilder::new(
        app,
        LABEL,
        WebviewUrl::External("about:blank".parse().map_err(|_| FAILED)?),
    )
    .on_page_load(move |_, payload| {
        if payload.event() == tauri::webview::PageLoadEvent::Finished {
            loaded.notify_one();
        }
    })
    .visible(false)
    .focused(false)
    .focusable(false)
    .decorations(false)
    .shadow(false)
    .transparent(true)
    .resizable(false)
    .skip_taskbar(true)
    .always_on_top(true);
    if let Ok(data) = obsyc_storage::get_app_data_dir() {
        builder = builder.data_directory(data.join("cache/webview_data"));
    }
    let window = builder.build().map_err(|_| FAILED)?;
    window.set_ignore_cursor_events(true).map_err(|_| FAILED)?;
    configure_overlay_window(&window, "story_auction", true);
    tokio::time::timeout(Duration::from_secs(2), ready.notified())
        .await
        .map_err(|_| FAILED)?;
    Ok(window)
}

fn render(label: &str, text: &str, position: u32, total: u32) -> String {
    let template = serde_json::json!(include_str!("preview.html"));
    let message = serde_json::json!([label, text.chars().take(100).collect::<String>()]);
    // Only the fixed local template is HTML. Insert both user strings as plain text.
    format!(
        r#"(() => {{
        document.body.innerHTML = {template};
        const [label, text] = {message};
        document.querySelector('span').textContent = label;
        document.querySelector('b').textContent = '{position} / {total}';
        document.querySelector('p').textContent = text || '\u00a0';
        document.querySelector('div').style.width = (100 * {position} / {total}) + '%';
        if (!text) document.querySelector('header').style.color = '#ffbd87';
    }})()"#
    )
}

pub(super) async fn show(
    main: &WebviewWindow,
    label: String,
    text: String,
    position: u32,
    total: u32,
) -> Result<(), &'static str> {
    if total == 0 || position > total || label.len() > 256 {
        return Err(FAILED);
    }
    let mut timer = SESSION.lock().await;
    if foreground_game_rect().is_none() {
        return Ok(());
    }
    let app = main.app_handle();
    let window = match app.get_webview_window(LABEL) {
        Some(window) => window,
        None => create(app).await.inspect_err(|_| close(app))?,
    };
    if let Some(task) = timer.take() {
        task.abort();
        let _ = task.await;
    }
    let Some(area) = foreground_game_rect() else {
        let _ = window.hide();
        return Ok(());
    };
    let width = (area.width() * 2 / 5).clamp(280, 720).min(area.width());
    let x = area.left + (area.width() - width) / 2;
    let y = area.top + area.height() / 12;
    window
        .set_position(tauri::PhysicalPosition::new(x, y))
        .and_then(|_| window.set_size(tauri::PhysicalSize::new(width as u32, (width / 4) as u32)))
        .and_then(|_| window.eval(render(&label, &text, position, total)))
        .map_err(|_| {
            close(app);
            FAILED
        })?;
    if !show_no_activate(&window) {
        close(app);
        return Err(FAILED);
    }
    *timer = Some(tauri::async_runtime::spawn(async move {
        for _ in 0..20 {
            tokio::time::sleep(Duration::from_millis(100)).await;
            if foreground_game_rect().is_none() {
                break;
            }
        }
        let _ = window.hide();
    }));
    Ok(())
}

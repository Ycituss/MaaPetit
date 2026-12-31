//! Desktop clock. Only a running fishing patrol may inspect the order screen.
mod chime;
mod patrol;

use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex, Weak,
};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tauri::{async_runtime::JoinHandle, AppHandle, Emitter, Manager, WebviewWindow};

struct Timer {
    settings: Settings,
    worker: JoinHandle<()>,
    generation: Arc<()>,
    hour: Option<u64>,
}

static TIMER: Mutex<Option<Timer>> = Mutex::new(None);

fn valid(generation: &Weak<()>, hour: u64, time: Duration) -> bool {
    generation.strong_count() > 0 && time.as_secs() / HOUR == hour && time.as_secs() % HOUR < 60
}

pub(in crate::commands) fn claim() -> Option<impl Fn() -> bool + Send + Sync> {
    let mut timer = TIMER.lock().ok()?;
    let active = timer.as_mut()?;
    let generation = Arc::downgrade(&active.generation);
    let hour = active.hour.take()?;
    Some(move || valid(&generation, hour, now()))
}

#[derive(Clone, PartialEq, Eq, serde::Deserialize)]
struct QuietPeriod {
    from: u32,
    until: u32,
}

impl QuietPeriod {
    fn contains(&self, hour: u32) -> bool {
        if self.from <= self.until {
            (self.from..self.until).contains(&hour)
        } else {
            hour >= self.from || hour < self.until
        }
    }
}

#[derive(Clone, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct Settings {
    fishing: bool,
    minimum: u32,
    quiet: bool,
    #[serde(flatten)]
    first: QuietPeriod,
    #[serde(default)]
    extra_quiet: Vec<QuietPeriod>,
}

impl Settings {
    fn silent(&self, hour: u32) -> bool {
        self.quiet
            && (self.first.contains(hour) || self.extra_quiet.iter().any(|p| p.contains(hour)))
    }
}
static MUTED: AtomicBool = AtomicBool::new(false);
const HOUR: u64 = 3600;
const BELL_LABEL: &str = "star-order-bell";

fn now() -> Duration {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
}

fn next_delay(t: Duration) -> Duration {
    // Recheck the wall clock after sleep, without polling the game.
    (Duration::from_secs((t.as_secs() / HOUR + 1) * HOUR) - t).min(Duration::from_secs(60))
}

fn take_hour(previous: &mut u64, t: Duration) -> Option<u64> {
    let hour = t.as_secs() / HOUR;
    if hour <= *previous {
        return None;
    }
    *previous = hour;
    // Do not replay stale alerts after a long machine sleep.
    (t.as_secs() % HOUR < 60).then_some(hour)
}

#[tauri::command]
pub(crate) fn sync_star_order_reminder(
    window: WebviewWindow,
    enabled: bool,
    muted: bool,
    settings: Settings,
) {
    if window.label() != "main" || !cfg!(windows) {
        return;
    }
    MUTED.store(muted, Ordering::Relaxed);
    if !enabled {
        stop_timer();
        return;
    }
    let mut timer = TIMER.lock().unwrap_or_else(|e| e.into_inner());
    if timer
        .as_ref()
        .is_some_and(|active| active.settings != settings)
    {
        if let Some(old) = timer.take() {
            old.worker.abort();
        }
    }
    timer.get_or_insert_with(|| {
        let generation = Arc::new(());
        let worker = tauri::async_runtime::spawn(schedule(
            window.app_handle().clone(),
            Arc::downgrade(&generation),
            settings.clone(),
        ));
        Timer {
            worker,
            generation,
            hour: None,
            settings,
        }
    });
}

fn stop_timer() {
    let worker = TIMER.lock().unwrap_or_else(|e| e.into_inner()).take();
    if let Some(worker) = worker {
        worker.worker.abort();
    }
}

pub(super) fn close(app: &AppHandle) {
    stop_timer();
    // On shutdown the runtime may stop before the cancelled task drops its Bell.
    if let Some(window) = app.get_webview_window(BELL_LABEL) {
        let _ = window.destroy();
    }
}

async fn schedule(app: AppHandle, generation: Weak<()>, settings: Settings) {
    use chrono::Timelike;
    let mut previous = now().as_secs() / HOUR;
    loop {
        tokio::time::sleep(next_delay(now())).await;
        let Some(hour) = take_hour(&mut previous, now()) else {
            continue;
        };
        if settings.silent(chrono::Local::now().hour()) {
            continue;
        }
        let outcome = if settings.fishing {
            patrol::query(hour, settings.minimum).await
        } else {
            patrol::basic()
        };
        if matches!(outcome, patrol::Outcome::Quiet) || !valid(&generation, hour, now()) {
            continue;
        }
        // Only a confirmed alert may reserve the official single-use notification.
        {
            let mut timer = TIMER.lock().unwrap_or_else(|e| e.into_inner());
            let Some(active) = timer
                .as_mut()
                .filter(|t| generation.ptr_eq(&Arc::downgrade(&t.generation)))
            else {
                return;
            };
            active.hour = Some(hour);
        }
        match outcome {
            patrol::Outcome::Quiet => continue,
            patrol::Outcome::Matched(report) => {
                let _ = app.emit_to("main", "star-order-quote", report);
            }
            patrol::Outcome::Basic => {
                let _ = app.emit_to("main", "star-order-hour", hour);
            }
        }
        log::info!(
            "StarDash reminder triggered, muted={}",
            MUTED.load(Ordering::Relaxed)
        );
        #[cfg(windows)]
        let bell = show_bell(&app, None).await.unwrap_or_else(|err| {
            log::warn!("StarDash bell: {err}");
            None
        });
        if !MUTED.load(Ordering::Relaxed) {
            tauri::async_runtime::spawn_blocking(|| {
                if let Err(err) = chime::play(70) {
                    log::warn!("StarDash chime: {err}");
                }
            });
        }
        #[cfg(windows)]
        if let Err(err) = follow_game(&app, bell, now()).await {
            log::warn!("StarDash bell: {err}");
        }
    }
}

// Top-left phone HUD. A transparent 60px square contains the initial 44px
// bell and its smaller badge. No need to move the native window to animate.
#[cfg(any(windows, test))]
fn bell_rect(area: super::ScreenRect) -> (i32, i32, u32) {
    let scale = (area.width() as f64 / 1280.).min(area.height() as f64 / 720.);
    (
        area.left + (26. * scale).round() as i32,
        area.top + (9. * scale).round() as i32,
        (60. * scale).round().max(1.) as u32,
    )
}

#[cfg(any(windows, test))]
fn badge_active(shown: Duration, t: Duration) -> bool {
    t.checked_sub(shown)
        .is_some_and(|age| age < Duration::from_secs(60))
}

#[cfg(windows)]
struct Bell {
    window: WebviewWindow,
    placed: Option<(i32, i32, u32)>,
}

#[cfg(windows)]
impl Bell {
    fn place(&mut self, area: super::ScreenRect) -> tauri::Result<()> {
        let rect = bell_rect(area);
        if self.placed != Some(rect) {
            let (x, y, size) = rect;
            // Crossing monitors can change DPI and resize the window during the move.
            self.window
                .set_position(tauri::PhysicalPosition::new(x, y))?;
            self.window.set_size(tauri::PhysicalSize::new(size, size))?;
            self.placed = Some(rect);
        }
        Ok(())
    }
}

#[cfg(windows)]
impl Drop for Bell {
    fn drop(&mut self) {
        let _ = self.window.destroy();
    }
}

#[cfg(windows)]
// None means the game lost focus or the original badge expired. Only those
// cases may keep waiting. WebView failures propagate to stop the restore loop.
async fn show_bell(
    app: &AppHandle,
    restore_since: Option<Duration>,
) -> tauri::Result<Option<Bell>> {
    use super::win32_overlay::{configure_overlay_window, foreground_game_rect, show_no_activate};
    use tauri::{WebviewUrl, WebviewWindowBuilder};
    // A standalone inline SVG page, only while the game is actually visible.
    if foreground_game_rect().is_none() {
        return Ok(None);
    }
    // Start both beats after WebView2 loads, never hold up audio indefinitely.
    let ready = std::sync::Arc::new(tokio::sync::Notify::new());
    let loaded = ready.clone();
    let mut builder =
        WebviewWindowBuilder::new(app, BELL_LABEL, WebviewUrl::App("star-order.html".into()))
            .on_page_load(move |_, payload| {
                if payload.event() == tauri::webview::PageLoadEvent::Finished {
                    loaded.notify_one();
                }
            })
            .title("Obsyc StarDash")
            .visible(false)
            .focused(false)
            .focusable(false)
            .decorations(false)
            .shadow(false)
            .resizable(false)
            .transparent(true)
            .always_on_top(true)
            .skip_taskbar(true)
            .inner_size(36., 36.);
    if let Some(data_dir) = obsyc_core::webview_data_dir() {
        builder = builder.data_directory(data_dir.to_path_buf());
    }
    let mut bell = Bell {
        window: builder.build()?,
        placed: None,
    };
    bell.window.set_ignore_cursor_events(true)?;
    configure_overlay_window(&bell.window, "star_order", true);
    if tokio::time::timeout(Duration::from_secs(2), ready.notified())
        .await
        .is_err()
    {
        return Err(std::io::Error::new(
            std::io::ErrorKind::TimedOut,
            "StarDash bell load timed out",
        )
        .into());
    }
    let Some(area) = foreground_game_rect() else {
        return Ok(None);
    };
    if restore_since.is_some_and(|shown| !badge_active(shown, now())) {
        return Ok(None);
    }
    bell.place(area)?;
    if !show_no_activate(&bell.window) {
        if foreground_game_rect().is_none() {
            return Ok(None);
        }
        return Err(std::io::Error::other("Cannot display star order bell").into());
    }
    if restore_since.is_none() {
        bell.window
            .eval("document.documentElement.classList.add('ringing')")?;
    }
    Ok(Some(bell))
}

#[cfg(windows)]
async fn follow_game(
    app: &AppHandle,
    mut bell: Option<Bell>,
    shown: Duration,
) -> tauri::Result<()> {
    use super::win32_overlay::foreground_game_rect;
    let mut z_order = super::z_order::Tracker::default();
    while badge_active(shown, now()) {
        if let Some(area) = foreground_game_rect() {
            if bell.is_none() {
                bell = show_bell(app, Some(shown)).await?;
            } else if let Some(b) = bell.as_mut() {
                b.place(area)?;
            }
            if let Some(b) = bell.as_mut() {
                z_order.update(&b.window, true);
            }
        } else if bell.take().is_some() {
            z_order = super::z_order::Tracker::default();
        }
        tokio::time::sleep(Duration::from_millis(if bell.is_some() {
            500
        } else {
            1000
        }))
        .await;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stopping_twice_cancels_the_sleeping_timer_and_clears_its_slot() {
        let (mut tx, rx) = tokio::sync::oneshot::channel::<()>();
        let worker = tauri::async_runtime::spawn(async move { tx.closed().await });
        *TIMER.lock().unwrap() = Some(Timer {
            worker,
            generation: Arc::new(()),
            hour: Some(1),
            settings: serde_json::from_str(
                r#"{"fishing":true,"minimum":600,"quiet":false,"from":23,"until":8}"#,
            )
            .unwrap(),
        });
        assert!(claim().is_some());
        assert!(claim().is_none());
        stop_timer();
        stop_timer();
        assert!(TIMER.lock().unwrap().is_none());
        tauri::async_runtime::block_on(async {
            assert!(tokio::time::timeout(Duration::from_secs(2), rx)
                .await
                .expect("timer task was not cancelled")
                .is_err());
        });
    }

    #[test]
    fn at_most_once_and_no_replay_on_resume_or_clock_rollback() {
        let mut last = 17;
        assert_eq!(
            next_delay(Duration::from_millis(18 * 3600000 - 5)),
            Duration::from_millis(5)
        );
        for (second, expected) in [
            (18 * HOUR, Some(18)),
            (18 * HOUR + 1, None),
            (17 * HOUR, None),
            (19 * HOUR + 59, Some(19)),
            (20 * HOUR + 60, None),
            (21 * HOUR + 1, Some(21)),
            (24 * HOUR, Some(24)),
        ] {
            assert_eq!(take_hour(&mut last, Duration::from_secs(second)), expected);
        }
    }
    #[test]
    fn multiple_quiet_periods_cover_the_union_only_while_enabled() {
        let mut prefs: Settings = serde_json::from_str(
            r#"{
          "fishing":true, "minimum":600, "quiet":true, "from":23, "until":8,
          "extraQuiet":[{"from":12,"until":14},{"from":13,"until":15},
                        {"from":22,"until":2},{"from":18,"until":18}]
        }"#,
        )
        .unwrap();
        for hour in 0..24 {
            assert_eq!(
                prefs.silent(hour),
                matches!(hour, 0..=7 | 12..=14 | 22..=23),
                "hour {hour}"
            );
        }
        prefs.quiet = false;
        assert!(!(0..24).any(|hour| prefs.silent(hour)));
    }

    #[test]
    fn quiet_hours_respect_their_end_boundaries() {
        let mut prefs: Settings = serde_json::from_str(
            r#"{"fishing":true,"minimum":600,"quiet":true,"from":23,"until":8}"#,
        )
        .unwrap();
        for h in [23, 0, 7] {
            assert!(prefs.silent(h));
        }
        for h in [8, 22] {
            assert!(!prefs.silent(h));
        }
        prefs.first.from = 12;
        prefs.first.until = 14;
        assert!(prefs.silent(12));
        assert!(!prefs.silent(14));
    }

    #[test]
    fn badge_expires_one_minute_after_a_delayed_quote_without_restarting_on_focus() {
        let shown = Duration::from_secs(6 * HOUR + 42);
        assert!(badge_active(shown, shown));
        assert!(badge_active(shown, shown + Duration::from_millis(59_999)));
        assert!(!badge_active(shown, shown + Duration::from_secs(60)));
        assert!(!badge_active(shown, shown + Duration::from_secs(61)));
        assert!(!badge_active(shown, shown - Duration::from_secs(1)));
    }

    #[test]
    fn focus_loss_during_reload_does_not_change_the_original_deadline() {
        let start = Duration::from_secs(42);
        for (elapsed, active) in [(0, true), (8, true), (10, true), (59, true), (60, false)] {
            assert_eq!(
                badge_active(start, start + Duration::from_secs(elapsed)),
                active
            );
        }
    }

    #[test]
    fn bell_follows_game_client_origin_and_hud_scale() {
        for (w, h, x, y, size) in [
            (1280, 720, 26, 9, 60),
            (1920, 1080, 39, 14, 90),
            (2560, 1440, 52, 18, 120),
            (2560, 1600, 52, 18, 120),
            (3440, 1440, 52, 18, 120),
        ] {
            let r = super::super::ScreenRect {
                left: -900,
                top: 42,
                right: w - 900,
                bottom: h + 42,
            };
            assert_eq!(bell_rect(r), (x - 900, y + 42, size));
        }
    }
}

#[test]
fn submission_window_is_bound_to_the_original_timer() {
    let timer = Arc::new(());
    let grant = Arc::downgrade(&timer);
    let at = |seconds| valid(&grant, 1, Duration::from_secs(HOUR + seconds));
    assert!(at(59));
    assert!(!at(60));
    assert!(!at(HOUR));
    drop(timer);
    let _replacement = Arc::new(());
    assert!(!at(59));
}

//! Desktop-only bridge. The diagnostic API accepts no free-form log messages.
use obsyc_obsyc::island_trace::{self as trace, Source, Stage};
use tauri::{WebviewWindow, WindowEvent};

pub const INIT: &str = "window.__OBSYC_ISLAND_TRACE__ = true;";

pub fn track(window: &WebviewWindow, source: Source) {
    if !trace::enabled() {
        return;
    }
    trace::mark(source, Stage::Create, None, 0, 0);
    window.on_window_event(move |event| {
        if matches!(event, WindowEvent::Destroyed) {
            trace::mark(source, Stage::Destroy, None, 0, 0);
        }
    });
}

#[tauri::command]
pub fn island_trace_mark(
    source: Source,
    stage: Stage,
    session: Option<String>,
    revision: u64,
    at_us: u64,
) {
    if trace::enabled()
        && session.as_ref().is_none_or(|s| s.len() <= 64)
        && matches!(source, Source::Island | Source::Stats | Source::Resident)
        && matches!(
            stage,
            Stage::Read
                | Stage::Coalesced
                | Stage::Unchanged
                | Stage::Recovery
                | Stage::Timeout
                | Stage::Commit
                | Stage::Frame
                | Stage::Fish
                | Stage::Insect
                | Stage::Shore
        )
    {
        trace::mark(source, stage, session.as_deref(), revision, at_us);
    }
}

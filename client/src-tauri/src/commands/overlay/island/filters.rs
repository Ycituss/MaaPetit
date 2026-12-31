//! Native debug tools. File I/O never runs on the popup thread.
use super::*;
use serde_json::Value;
use std::sync::{
    mpsc::{sync_channel, Receiver},
    Arc,
};
use windows::core::w;
use windows::Win32::UI::Input::KeyboardAndMouse::{GetFocus, SetFocus};
type Archive = (usize, usize, Vec<Arc<Value>>);

struct Editor(HWND, HWND, HWND);

impl Drop for Editor {
    fn drop(&mut self) {
        // Restore only when focus still belongs to the explicitly opened editor.
        unsafe {
            if GetForegroundWindow() == self.1
                && self.2 != self.1
                && IsWindow(Some(self.2)).as_bool()
            {
                let _ = SetForegroundWindow(self.2);
            }
            let _ = DestroyWindow(self.0);
        }
    }
}

#[derive(Default)]
pub(super) struct Filters {
    pub archive: Option<Archive>,
    loading: Option<Receiver<std::result::Result<Archive, ()>>>,
    failed: bool,
    source: String,
    instance: String,
    query: String,
    edit: Option<Editor>,
    previous: String,
    search_cache:
        std::cell::RefCell<std::collections::HashMap<usize, (std::sync::Weak<Value>, bool)>>,
    pub action: Option<usize>,
}

fn cycle(current: &mut String, events: &[Arc<Value>], key: &str) {
    let choices: std::collections::BTreeSet<_> = events
        .iter()
        .filter_map(|e| {
            e[key]
                .as_str()
                .or_else(|| (key == "source").then_some("HUD"))
        })
        .collect();
    *current = choices
        .into_iter()
        .find(|s| *s > current.as_str())
        .unwrap_or_default()
        .to_string();
}

impl Filters {
    pub(super) fn close_editor(&mut self) {
        self.edit = None;
        self.action = None;
    }

    pub fn matches(&self, e: &Arc<Value>) -> bool {
        if (!self.source.is_empty() && e["source"].as_str().unwrap_or("HUD") != self.source)
            || (!self.instance.is_empty() && e["instance"] != self.instance)
        {
            return false;
        }
        if self.query.trim().is_empty() {
            return true;
        }
        // Retain only the match bit. A weak reference prevents allocator address reuse.
        let key = Arc::as_ptr(e) as usize;
        let mut cache = self.search_cache.borrow_mut();
        if let Some((_, found)) = cache.get(&key) {
            return *found;
        }
        if cache.len() >= 4096 {
            cache.retain(|_, (e, _)| e.strong_count() > 0);
        }
        let mut fields = e.to_string().to_lowercase();
        if let Some(at) = e["at"]
            .as_i64()
            .and_then(chrono::DateTime::from_timestamp_millis)
        {
            fields.push_str(
                &at.with_timezone(&chrono::Local)
                    .format(" %H:%M:%S%.3f")
                    .to_string(),
            );
        }
        let found = self
            .query
            .split_whitespace()
            .all(|term| fields.contains(&term.to_lowercase()));
        if cache.len() < 4096 {
            cache.insert(key, (Arc::downgrade(e), found));
        }
        found
    }

    pub fn labels(&self, zh: bool) -> Vec<String> {
        let tr = |a: &str, b: &str| if zh { a.to_owned() } else { b.to_owned() };
        vec![
            if self.loading.is_some() {
                "…".into()
            } else if self.failed {
                tr("读取失败", "Failed")
            } else if let Some((i, n, _)) = &self.archive {
                if *n == 0 {
                    tr("暂无归档", "Empty")
                } else {
                    format!("{} {}/{}", tr("归档", "Saved"), i + 1, n)
                }
            } else {
                tr("归档回放", "Archive")
            },
            if self.instance.is_empty() {
                tr("全部实例", "Instances")
            } else {
                self.instance.clone()
            },
            if self.source.is_empty() {
                tr("全部来源", "Sources")
            } else {
                self.source.clone()
            },
            if self.edit.is_some() {
                format!("{}▏", self.query)
            } else if self.query.is_empty() {
                tr("搜索…", "Search…")
            } else {
                self.query.clone()
            },
            tr("重置 / 实时", "Reset / Live"),
        ]
    }

    pub fn poll(&mut self, live: &[Arc<Value>]) {
        if let Some(rx) = &self.loading {
            match rx.try_recv() {
                Ok(Ok(data)) => {
                    self.archive = Some(data);
                    self.loading = None;
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {}
                _ => {
                    self.failed = true;
                    self.loading = None;
                }
            }
        }
        let data = self.archive.as_ref().map_or(live, |a| a.2.as_slice());
        if self.action == Some(3) {
            return;
        }
        match self.action.take() {
            Some(0) if self.loading.is_none() => {
                self.failed = false;
                let index = self.archive.as_ref().map_or(0, |a| (a.0 + 1) % a.1.max(1));
                let (tx, rx) = sync_channel(1);
                self.loading = Some(rx);
                tauri::async_runtime::spawn_blocking(move || {
                    let _ = tx.send(read_archive(index));
                });
            }
            Some(1) => cycle(&mut self.instance, data, "instance"),
            Some(2) => cycle(&mut self.source, data, "source"),
            Some(4) => *self = Self::default(),
            _ => {}
        }
    }

    // A system EDIT child supplies IME, paste and selection only after an explicit click.
    // The layered parent draws the text and retains its capture protection.
    pub fn keyboard(&mut self, hwnd: HWND, allowed: bool) -> Result<()> {
        // SAFETY: both handles belong to this thread. No global key hooks.
        unsafe {
            if !allowed {
                self.edit = None;
                self.action = None;
                return Ok(());
            }
            if self.action == Some(3) {
                self.action = None;
                self.previous = self.query.clone();
                let child = CreateWindowExW(
                    WINDOW_EX_STYLE(0),
                    w!("EDIT"),
                    &windows::core::HSTRING::from(self.query.as_str()),
                    WS_CHILD | WS_VISIBLE | WINDOW_STYLE(0x80),
                    0,
                    0,
                    1,
                    1,
                    Some(hwnd),
                    None,
                    None,
                    None,
                )?;
                self.edit = Some(Editor(child, hwnd, GetForegroundWindow()));
                SendMessageW(
                    child,
                    0x00c5,
                    Some(windows::Win32::Foundation::WPARAM(120)),
                    None,
                );
                let _ = SetForegroundWindow(hwnd);
                let _ = SetFocus(Some(child));
                SendMessageW(
                    child,
                    0xb1,
                    Some(windows::Win32::Foundation::WPARAM(0)),
                    Some(windows::Win32::Foundation::LPARAM(-1)),
                );
            }
            if let Some(edit) = &self.edit {
                let mut msg = MSG::default();
                let mut end = false;
                let mut cancel = false;
                for _ in 0..64 {
                    if !PeekMessageW(&mut msg, Some(edit.0), 0, 0, PM_REMOVE).as_bool() {
                        break;
                    }
                    if msg.message == WM_KEYDOWN && matches!(msg.wParam.0, 13 | 27) {
                        cancel = msg.wParam.0 == 27;
                        end = true;
                        break;
                    }
                    let _ = TranslateMessage(&msg);
                    DispatchMessageW(&msg);
                }
                let mut buf = [0u16; 121];
                let len = GetWindowTextW(edit.0, &mut buf);
                let query = if cancel {
                    self.previous.clone()
                } else {
                    String::from_utf16_lossy(&buf[..len as usize])
                };
                if self.query != query {
                    self.query = query;
                    self.search_cache.get_mut().clear();
                }
                if end || GetFocus() != edit.0 {
                    self.edit = None;
                }
            }
        }
        Ok(())
    }
}

fn read_archive(index: usize) -> std::result::Result<Archive, ()> {
    read_from(crate::debug_incidents::directory().ok_or(())?, index)
}
fn read_from(dir: &std::path::Path, index: usize) -> std::result::Result<Archive, ()> {
    use crate::debug_incidents::{inventory, now};
    let list = inventory(dir, now(), false).map_err(|_| ())?;
    if list.is_empty() {
        return Ok((0, 0, vec![]));
    }
    let i = index % list.len();
    let events = crate::debug_incidents::read_events(dir, &list, &list[i].1)
        .map_err(|_| ())?
        .into_iter()
        .map(Arc::new)
        .collect();
    Ok((i, list.len(), events))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires an interactive Windows desktop"]
    fn live_native_search() {
        let mut host = Host::default();
        let rect = super::super::super::work_area_for_point(0, 0);
        let f = diagnostics::make_frame(&Default::default(), &[], 0);
        host.show(f, rect, None, true, true, |_, _, _| (rect.left, rect.top))
            .unwrap();
        let hwnd = host.popup.as_ref().unwrap().hwnd();
        let filters = &mut host.input.filters;
        filters.action = Some(3);
        filters.keyboard(hwnd, true).unwrap();
        let edit = filters
            .edit
            .as_ref()
            .expect("explicit search must focus EDIT")
            .0;
        // SAFETY: only the test-owned edit control receives fixture text.
        unsafe {
            SetWindowTextW(edit, w!("抛竿 Cast")).unwrap();
        }
        filters.keyboard(hwnd, true).unwrap();
        assert_eq!(filters.query, "抛竿 Cast");
        filters.keyboard(hwnd, false).unwrap();
        assert!(!unsafe { IsWindow(Some(edit)).as_bool() });
        host.hide();
    }

    #[test]
    fn archive_skips_expired_unrelated_and_torn_rows() {
        let dir = tempfile::tempdir().unwrap();
        let now = crate::debug_incidents::now();
        let row = r#"{"cursor":1,"at":5}"#;
        for name in [
            format!("incident-{now}-1-2.jsonl"),
            "incident-1-2-3.jsonl".into(),
            "other.jsonl".into(),
        ] {
            std::fs::write(dir.path().join(name), format!("{row}\n{{")).unwrap();
        }
        let (i, n, events) = read_from(dir.path(), 4).unwrap();
        assert_eq!((i, n, events.len()), (0, 1, 1));
        assert_eq!(events[0]["cursor"], 1);
    }
    #[test]
    fn combines_query_with_instance_and_source() {
        let e = Arc::new(
            serde_json::json!({"instance":"test","source":"Obsyc","task_id":15,"node":"Cast"}),
        );
        let mut f = Filters {
            query: "15 cast".into(),
            ..Default::default()
        };
        assert!(f.matches(&e));
        f.instance = "another".into();
        assert!(!f.matches(&e));
        f.instance.clear();
        f.source = "Agent".into();
        assert!(!f.matches(&e));
        f.action = Some(4);
        f.poll(&[]);
        assert!(f.matches(&e) && f.query.is_empty());
    }
}

use super::super::{
    debug::{compute_debug_anchor_position, DebugOverlayOptions},
    resolve_anchor_rect, resolve_desktop_overlay_anchor, OverlayAnchor,
};
use super::{input::Action, Host};
use obsyc_island::{Capsule, Panel};
use serde_json::Value;

fn is_issue(event: &Value) -> bool {
    event["outcome"] != "stopped"
        && (crate::debug_incidents::is_failure(event)
            || matches!(event["level"].as_str(), Some("warn" | "warning"))
            || event["message"]
                .as_str()
                .is_some_and(|m| m.ends_with(".Failed"))
            || event["truncated"] == true
            || event["error"].as_str().is_some_and(|s| !s.is_empty()))
}

fn node(e: &Value) -> Option<&str> {
    ["node", "name", "entry", "action"]
        .iter()
        .find_map(|key| e[*key].as_str().filter(|s| !s.is_empty()))
}
fn family(e: &Value) -> Option<&str> {
    e["message"]
        .as_str()?
        .rsplit_once('.')
        .map(|(family, _)| family)
}
fn matches_success(e: &Value, failed: &Value) -> bool {
    node(failed).is_some()
        && node(e) == node(failed)
        && ["instance", "source", "kind", "action"]
            .iter()
            .all(|k| e[*k] == failed[*k])
        && (e["source"] != "Obsyc" || family(e) == family(failed))
        && !is_issue(e)
        && e["outcome"] != "stopped"
        && (e["message"]
            .as_str()
            .is_some_and(|m| m.ends_with(".Succeeded"))
            || e["level"] == "success"
            || e["outcome"] == "completed")
}

fn event_path(e: &Value) -> String {
    let time = e["at"]
        .as_i64()
        .and_then(chrono::DateTime::from_timestamp_millis)
        .map(|t| {
            t.with_timezone(&chrono::Local)
                .format("%H:%M:%S%.3f")
                .to_string()
        })
        .unwrap_or_default();
    let task = e["task_id"]
        .as_u64()
        .map(|id| format!("#{id}"))
        .unwrap_or_default();
    [
        time.as_str(),
        e["instance"].as_str().unwrap_or_default(),
        task.as_str(),
        node(e).unwrap_or_default(),
    ]
    .into_iter()
    .filter(|s| !s.is_empty())
    .collect::<Vec<_>>()
    .join("  /  ")
    .chars()
    .take(160)
    .collect()
}

fn describe(event: &Value) -> (String, bool) {
    let issue = is_issue(event);
    let text = ["source", "message", "node", "name", "action", "error"]
        .iter()
        .filter_map(|k| event[*k].as_str())
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join(" · ");
    (text.chars().take(210).collect(), issue)
}

fn frame(o: &DebugOverlayOptions) -> Capsule {
    let (events, count) = crate::debug_trace::island_tail(o.max_log_lines);
    make_frame(o, &events, count)
}
pub(super) fn make_frame(
    o: &DebugOverlayOptions,
    events: &[std::sync::Arc<Value>],
    count: usize,
) -> Capsule {
    let zh = o.language.as_deref().unwrap_or("zh").starts_with("zh");
    let full = o.island_mode.as_deref().unwrap_or("full") == "full";
    let rows: Vec<_> = if full {
        events
            .iter()
            .take(o.max_log_lines.min(9))
            .map(|e| describe(e))
            .collect()
    } else {
        vec![]
    };
    let (detail, danger) = events.first().map(|e| describe(e)).unwrap_or_else(|| {
        (
            if zh {
                "等待遥测"
            } else {
                "Waiting for telemetry"
            }
            .into(),
            false,
        )
    });
    let status = if zh {
        format!("实时监控    ·    事件 {count}")
    } else {
        format!("Live    ·    Events {count}")
    };
    Capsule {
        height: 76 + 22 * rows.len() as u32,
        theme: o.glass_theme.clone().unwrap_or_else(|| "dark".into()),
        opacity: (o.opacity as f32).clamp(0.45, 0.95),
        locked: o.click_through_locked,
        session: if zh {
            "调试灵动岛"
        } else {
            "Debug Island"
        }
        .into(),
        detail,
        danger,
        status,
        accent: if danger { 0xfb7185 } else { 0x10b981 },
        panel: Some(Panel::Debug { rows }),
        ..Default::default()
    }
}

pub(in crate::commands::overlay) fn tick(
    host: &mut Host,
    o: &DebugOverlayOptions,
    app: &tauri::AppHandle,
) {
    if !host.available() {
        return;
    }
    let (rect, avoid) = if o.desktop {
        let point = o
            .custom_x
            .zip(o.custom_y)
            .filter(|_| o.position == "custom")
            .map(|(x, y)| (x.round() as i32, y.round() as i32));
        let OverlayAnchor::DesktopFree {
            work_area,
            game_foreground_rect,
        } = resolve_desktop_overlay_anchor(None, point)
        else {
            host.release_surface();
            return;
        };
        (work_area, game_foreground_rect)
    } else {
        let (r, minimized) = resolve_anchor_rect(None);
        if minimized {
            host.release_surface();
            return;
        }
        (r, None)
    };
    let mode = o.island_mode.as_deref().unwrap_or("full");
    host.input.sync_collapse_mode(mode);
    if !host.input.expanded && host.input.pending == Some(Action::Export) {
        host.input.pending = None;
    }
    let mut f = if host.input.expanded {
        let live;
        let (events, gaps) = if let Some(events) = host.input.frozen.as_ref() {
            events
        } else {
            live = crate::debug_trace::snapshot();
            &live
        };
        host.input.filters.poll(events);
        let (events, gaps) = host
            .input
            .filters
            .archive
            .as_ref()
            .map_or((events, *gaps), |a| (&a.2, 0));
        let current: Vec<_> = events.iter().rev().take(1).cloned().collect();
        let mut f = make_frame(o, &current, events.len());
        f.height = 76;
        f.panel = Some(Panel::Debug { rows: Vec::new() });
        let zh = o.language.as_deref().unwrap_or("zh").starts_with("zh");
        let tr = |cn: &str, en: &str| if zh { cn.to_owned() } else { en.to_owned() };
        let frozen = host.input.frozen.is_some();
        let archived = host.input.filters.archive.is_some();
        if archived || frozen {
            let mode = if archived {
                tr("归档回放", "Archive")
            } else {
                tr("已冻结", "Frozen")
            };
            f.status = format!("{mode}    ·    {}", events.len());
        }
        if let Some(rx) = host.input.export.as_ref() {
            match rx.try_recv() {
                Err(std::sync::mpsc::TryRecvError::Empty) => {}
                result => {
                    host.input.exported = Some(matches!(result, Ok(true)));
                    host.input.export = None;
                }
            }
        }
        let label = if host.input.export.is_some() {
            tr("导出中", "Saving")
        } else {
            match host.input.exported {
                Some(true) => tr("已导出", "Saved"),
                Some(false) => tr("导出失败", "Failed"),
                None => tr("导出", "Export"),
            }
        };
        let controls = vec![
            (
                if archived {
                    tr("返回实时", "Live")
                } else if frozen {
                    tr("恢复", "Resume")
                } else {
                    tr("冻结", "Freeze")
                },
                frozen || archived,
            ),
            (tr("异常", "Issues"), host.input.issues),
            (tr("失败回放", "Failures"), host.input.replay),
            (label, host.input.export.is_some()),
        ];
        let mut rows = Vec::new();
        let mut details = Vec::new();
        // Build index references first. Do not format 2048 offscreen entries every tick.
        let indices: Vec<_> = events
            .iter()
            .enumerate()
            .rev()
            .filter(|(_, e)| {
                (!host.input.replay || crate::debug_incidents::is_failure(e))
                    && (!host.input.issues || is_issue(e))
                    && host.input.filters.matches(e)
            })
            .map(|(i, _)| i)
            .collect();
        if host.input.pending == Some(Action::Export) {
            host.input.pending = None;
            if !indices.is_empty() && host.input.export.is_none() {
                let selection: Vec<_> = indices.iter().rev().map(|&i| events[i].clone()).collect();
                let (tx, rx) = std::sync::mpsc::sync_channel(1);
                host.input.export = Some(rx);
                tauri::async_runtime::spawn_blocking(move || {
                    let entries = selection.iter().map(|item| item.as_ref().clone()).collect();
                    let _ = tx.send(crate::debug_export::build_export(entries, gaps).is_ok());
                });
            } else {
                host.input.exported = Some(false);
            }
        }
        let limit = if host.input.replay { 2 } else { 8 };

        host.input.offset = host.input.offset.min(indices.len().saturating_sub(limit));
        let offset = host.input.offset;
        for &idx in indices.iter().skip(offset).take(limit) {
            let e = &events[idx];
            if host.input.replay {
                for item in &events[idx.saturating_sub(2)..idx] {
                    if e["instance"].is_string()
                        && item["instance"] == e["instance"]
                        && e["task_id"].is_number()
                        && item["task_id"] == e["task_id"]
                    {
                        details.push(event_path(item));
                        rows.push(describe(item));
                    }
                }
            }
            details.push(event_path(e));
            let (text, issue) = describe(e);
            rows.push((format!("#{}  {}", e["cursor"], text), issue));
            if host.input.replay {
                if let Some(ok) = events[..idx]
                    .iter()
                    .rev()
                    .find(|prior| matches_success(prior, e))
                {
                    details.push(event_path(ok));
                    rows.push((
                        format!(
                            "{} #{}  {}",
                            tr("上次成功", "Last success"),
                            ok["cursor"],
                            describe(ok).0
                        ),
                        false,
                    ));
                } else {
                    details.push(String::new());
                    rows.push((
                        tr("缓存内无同节点成功记录", "No matching success in cache"),
                        false,
                    ));
                }
            }
        }
        if rows.is_empty() {
            rows.push((tr("暂无匹配事件", "No matching events"), false));
        }
        let total = events.len();
        host.drawer(&mut f, controls, rows, true, &tr("更多", "More"));
        f.height = 438;
        host.input.offset = offset;
        if let Some(drawer) = &mut f.drawer {
            drawer.details = details;
            drawer.selection = host.input.selection.clone().or_else(|| {
                drawer.rows.first().map(|r| {
                    (
                        r.0.clone(),
                        drawer.details.first().cloned().unwrap_or_default(),
                    )
                })
            });
            drawer.filters = host.input.filters.labels(zh);
            drawer.count = indices.len();
            drawer.capacity = limit;
            drawer.offset = offset;
            drawer.status = format!("{} / {}", indices.len(), total);
        }
        f
    } else {
        frame(o)
    };
    host.apply_collapse(&mut f, mode, 15);
    if host
        .show(f, rect, avoid, o.anti_capture, true, |w, h, s| {
            compute_debug_anchor_position(rect, w, h, s, o)
        })
        .is_err()
    {
        host.presentation_failed();
    }
    host.send(app, true, o.desktop, rect);
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn compare_is_instance_and_operation_specific() {
        let failure = json!({"instance":"a","node":"cast","source":"Obsyc","message":"Node.Recognition.Failed"});
        let ok = json!({"instance":"a","node":"cast","source":"Obsyc","message":"Node.Recognition.Succeeded"});
        assert!(is_issue(&failure));
        assert!(matches_success(&ok, &failure));
        for (k, v) in [
            ("instance", "b"),
            ("node", "other"),
            ("source", "Agent"),
            ("message", "Node.Action.Succeeded"),
            ("outcome", "stopped"),
            ("action", "other"),
        ] {
            let mut mismatch = ok.clone();
            mismatch[k] = json!(v);
            assert!(!matches_success(&mismatch, &failure));
        }
    }
}

use super::super::{
    fishing::{model, FishingOverlayOptions},
    resolve_desktop_overlay_anchor, resolve_overlay_anchor, OverlayAnchor,
};
use super::Host;
use obsyc_island::{harvest::harvest_panel, strategy, Capsule, Panel};

fn numbers<const N: usize>(v: &serde_json::Value, start: usize, count: usize) -> Vec<[f32; N]> {
    v.as_array()
        .into_iter()
        .flatten()
        .skip(start)
        .take(count)
        .map(|r| std::array::from_fn(|i| r[i].as_f64().unwrap_or_default().clamp(0., 1e8) as f32))
        .collect()
}

#[cfg(test)]
pub(super) fn frame(o: &FishingOverlayOptions) -> Option<Capsule> {
    from_source(o, o.native_summary.as_ref()?).map(|(f, _)| f)
}

#[cfg(test)]
pub(super) fn compose_for_test(
    host: &mut Host,
    o: &FishingOverlayOptions,
    f: Capsule,
    data: &serde_json::Value,
) -> Option<Capsule> {
    compose(host, None, o, f, data, Vec::new())
}

fn is_rich_scene(scene: &str) -> bool {
    matches!(scene, "fish" | "beachcombing")
}

fn from_source(
    o: &FishingOverlayOptions,
    input: &serde_json::Value,
) -> Option<(Capsule, Vec<String>)> {
    let mut f: Capsule = serde::Deserialize::deserialize(input).ok()?;
    f.resident_assist = o
        .native_summary
        .as_ref()
        .and_then(|summary| summary.get("residentAssist"))
        .and_then(|assist| serde::Deserialize::deserialize(assist).ok());
    f.height = 115;
    f.opacity = (o.opacity as f32).clamp(0.45, 0.95);
    f.locked = o.click_through_locked;
    let mut rows = Vec::new();
    if let Some(h) = o.harvest.as_ref().filter(|_| !o.fishing_active) {
        if !matches!(h["scene"].as_str(), Some("insect" | "shore"))
            || h.get("scene")? != input.get("scene")?
        {
            return None;
        }
        let (metrics, names) = harvest_panel(h, input)?;
        rows = names;
        f.accent = if h["scene"] == "shore" {
            0x38bdf8
        } else {
            0x10b981
        };
        f.height = if metrics.is_empty() { 42 } else { 82 };
        f.panel = Some(Panel::Harvest { metrics });
    } else if !is_rich_scene(input["scene"].as_str().unwrap_or_default()) {
        return None;
    }
    Some((f, rows))
}

pub(in crate::commands::overlay) fn tick(
    host: &mut Host,
    app: &tauri::AppHandle,
    request: &mut model::NativeRequest,
    feed: &mut super::feed::Feed,
    resident: &mut super::resident::Resident,
) -> Option<bool> {
    let Some((o, changed)) = request.current() else {
        *resident = Default::default();
        feed.clear();
        host.hide();
        return None;
    };
    let (o, changed) = resident.update(o, changed);
    if !o.visible {
        feed.clear();
        host.hide();
        return Some(o.watch_harvest);
    }
    if changed {
        host.wake_if_suspended();
    }
    if !host.available() {
        return Some(o.watch_harvest);
    }
    let Some(config) = o.native_summary.as_ref() else {
        feed.clear();
        host.hide();
        return Some(o.watch_harvest);
    };
    let scene = config["scene"].as_str().unwrap_or_default();
    let rich = is_rich_scene(scene);
    let data = if rich {
        host.switch_scene(scene);
        let Some(frame) = feed.update(o, host.input.analysis, config, changed) else {
            host.release_surface();
            return Some(true);
        };
        frame
    } else {
        feed.clear();
        config
    };
    host.sync_placement(o);
    let Some(mut f) =
        from_source(o, data).and_then(|(f, rows)| compose(host, Some(app), o, f, data, rows))
    else {
        // Incomplete snapshots can occur while changing account or scene.
        host.release_surface();
        return Some(o.watch_harvest);
    };
    let anchors = host.placement.anchors();
    let anchor = if o.is_desktop_mode() {
        let point = o
            .desktop_custom_x
            .zip(o.desktop_custom_y)
            .filter(|_| o.position == "custom")
            .map(|(x, y)| (x.round() as i32, y.round() as i32));
        resolve_desktop_overlay_anchor(None, point)
    } else {
        resolve_overlay_anchor(None)
    };
    let (rect, avoid) = match anchor {
        OverlayAnchor::DesktopFree {
            work_area,
            game_foreground_rect,
        } => (work_area, desktop_avoid(o.preview, game_foreground_rect)),
        OverlayAnchor::GameActive(r) => (r, None),
        other if o.preview => (super::super::anchor_to_debug_rect(other).0, None),
        _ => {
            host.release_surface();
            return Some(o.watch_harvest);
        }
    };
    let compact = host.input.compact(
        &o.island_collapse_mode,
        o.island_auto_collapse_sec,
        f.locked,
    );
    if let Some((label, accent)) = host
        .input
        .rare
        .update(&data["catchNotice"], compact && o.island_rare_catch_toast)
    {
        f.detail = label.to_owned();
        f.status = "★".into();
        f.accent = accent;
        f.progress = 0.;
        f.drawer = None;
        f.height = 115 + f.assist_height();
    } else {
        if rich && o.fishing_active {
            if let Some(packet) = feed.telemetry() {
                obsyc_island::data::live::apply(&mut f, packet, &config["words"]);
            }
        }
        host.apply_collapse(&mut f, &o.island_collapse_mode, o.island_auto_collapse_sec);
    }
    let allow_hover_expand = o.island_collapse_mode == "pinned-header";
    f.shimmer = if !host.basic && f.progress > 0. && f.progress < 1. && !f.compact() && f.drawer.is_none() {
        static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        let ms = EPOCH
            .get_or_init(std::time::Instant::now)
            .elapsed()
            .as_millis() as u64;
        shimmer_phase(f.progress, false, false, ms)
    } else {
        0.0
    };
    if host
        .show(
            f,
            rect,
            avoid,
            o.anti_capture,
            allow_hover_expand,
            |w, h, s| anchors.position(o, rect, w, h, s),
        )
        .is_err()
    {
        host.presentation_failed();
    }
    if let Some((frame, _)) = &host.last {
        host.placement.measured(frame.width, host.scale);
    }
    host.send(app, false, o.is_desktop_mode(), rect);
    Some(o.watch_harvest || (host.last.is_some() && o.harvest.is_none()))
}

pub(super) fn shimmer_phase(progress: f32, compact: bool, expanded: bool, elapsed_ms: u64) -> f32 {
    if progress > 0. && progress < 1. && !compact && !expanded {
        // Quantized 2.2s ColorOS-style flowing shimmer phase (~11fps),
        // stopped at 0%/100%, in compact mode, and when the drawer is expanded (static glow).
        ((elapsed_ms % 2200) * 24 / 2200) as f32 / 24.0
    } else {
        0.0
    }
}

pub(super) fn desktop_avoid(
    preview: bool,
    game_foreground_rect: Option<super::super::ScreenRect>,
) -> Option<super::super::ScreenRect> {
    (!preview).then_some(game_foreground_rect).flatten()
}

fn compose(
    host: &mut Host,
    app: Option<&tauri::AppHandle>,
    o: &FishingOverlayOptions,
    mut f: Capsule,
    data: &serde_json::Value,
    rows: Vec<String>,
) -> Option<Capsule> {
    {
        let scene = data["scene"].as_str().unwrap_or_default();
        host.switch_scene(scene);
        host.input.sync_collapse_mode(&o.island_collapse_mode);
        host.input.sync_fishing(
            o.fishing_active,
            scene == "fish" && o.island_auto_expand_on_fishing,
            f.locked,
            &o.island_collapse_mode,
        );
        let source = data;
        if host.input.expanded {
            let rich = is_rich_scene(scene);
            let beach = scene == "beachcombing";
            let analysis = &source["analysis"];
            let tab = if rich {
                analysis["tab"].as_u64().unwrap_or(0).min(3) as usize
            } else {
                0
            };
            if tab != 2 {
                host.versions = Default::default();
            }
            let harvest_tabs;
            let tabs = if rich {
                &source["tabs"]
            } else {
                harvest_tabs =
                    serde_json::json!([{"title":source["metricLabels"][0], "rows":rows}]);
                &harvest_tabs
            };
            let controls = if rich {
                ["实时趋势", "场次对比", "版本对比", "策略分析"]
                    .iter()
                    .enumerate()
                    .map(|(i, label)| (label.to_string(), i == tab))
                    .collect()
            } else {
                tabs.as_array()
                    .into_iter()
                    .flatten()
                    .take(1)
                    .filter_map(|t| Some((t["title"].as_str()?.to_owned(), true)))
                    .collect()
            };
            let pair = if tab == 1 {
                host.comparison.project_for(&analysis["pair"], beach)
            } else {
                host.comparison = Default::default();
                None
            };
            let (rows, metrics) = if let Some(pair) = pair {
                (Vec::new(), pair)
            } else {
                let rows = if tab == 0 {
                    &tabs[0]["rows"]
                } else {
                    &analysis["rows"]
                }
                .as_array()
                .into_iter()
                .flatten()
                .take(512)
                .filter_map(|r| Some((r.as_str()?.chars().take(160).collect(), false)))
                .collect();
                (rows, Vec::new())
            };
            let offset = host.input.offset;
            host.drawer(
                &mut f,
                controls,
                rows,
                false,
                source["more"].as_str().unwrap_or("…"),
            );
            if matches!(tab, 2 | 3) {
                host.input.offset = offset;
            }
            if let Some(drawer) = f.drawer.as_mut().filter(|_| rich) {
                if tab == 0 {
                    let labels = |key: &str, limit: usize| {
                        source[key]
                            .as_array()
                            .into_iter()
                            .flatten()
                            .take(limit)
                            .map(|s| s.as_str().unwrap_or_default().chars().take(100).collect())
                            .collect()
                    };
                    drawer.trend_title = source["trendTitle"].as_str().unwrap_or_default().into();
                    drawer.trend_empty = source["trendEmpty"].as_str().unwrap_or_default().into();
                    drawer.unit = source["perHour"].as_str().unwrap_or_default().into();
                    drawer.count_unit = source["countUnit"]
                        .as_str()
                        .unwrap_or(if beach { "只" } else { "条" })
                        .into();
                    drawer.trend_labels = labels("trendLabels", 4);
                    drawer.trend = numbers(&source["trend"], 0, 10);
                    drawer.hidden = host.input.hidden;
                    drawer.point = host.input.point;
                    drawer.filters = vec![tabs[0]["title"]
                        .as_str()
                        .unwrap_or(if beach { "物种" } else { "鱼种" })
                        .to_owned()];
                    if let Ok(mut sp) =
                        serde_json::from_value::<obsyc_island::SpeciesPanel>(source["speciesPanel"].clone())
                    {
                        let active_filter = host.input.species_filter.min(3);
                        sp.filter = active_filter;
                        sp.items.retain(|item| match active_filter {
                            1 => item.radiant,
                            2 => !item.radiant && item.rarity == "gold",
                            3 => !item.radiant && item.rarity == "purple",
                            _ => true,
                        });
                        sp.total_rows = sp.items.len().div_ceil(2);
                        host.input.offset = offset.min(sp.total_rows.saturating_sub(5));
                        sp.offset = host.input.offset;
                        sp.items = sp
                            .items
                            .into_iter()
                            .skip(sp.offset * 2)
                            .take(10)
                            .map(|mut entry| {
                                entry.icon = host.icons.resolve(app, &entry.icon_key, &entry.name);
                                entry
                            })
                            .collect();
                        if !sp.latest_name.is_empty() {
                            sp.latest_icon =
                                host.icons.resolve(app, &sp.latest_icon_key, &sp.latest_name);
                        }
                        drawer.species = Some(sp);
                        f.height = 542;
                    } else {
                        f.height += 188;
                    }
                } else {
                    drawer.filters = analysis["filters"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .take(3)
                        .filter_map(|s| Some(s.as_str()?.chars().take(50).collect()))
                        .collect();
                    drawer.metrics = metrics;
                    if tab == 1 {
                        drawer.history = serde::Deserialize::deserialize(&analysis["history"]).ok();
                        f.height = if host.input.extra { 664 } else { 520 };
                    } else if tab == 2 {
                        let modes = analysis["modes"]
                            .as_array()
                            .into_iter()
                            .flatten()
                            .filter_map(|v| v.as_str().map(str::to_owned))
                            .collect();
                        drawer.versions = host.versions.visible_for(
                            &analysis["versions"],
                            &mut host.input.offset,
                            beach,
                            modes,
                        );
                        if drawer.versions.is_some() {
                            f.height = 520;
                            drawer.mode = analysis["mode"].as_u64().unwrap_or_default() as usize;
                        }
                    } else if tab == 3 {
                        drawer.strategy =
                            strategy::recommend(&analysis["strategy"], &mut host.input.offset);
                        f.height = if drawer.strategy.is_some() { 464 } else { 438 };
                    } else {
                        f.height += 32;
                    }
                }
                f.height = f.height.max(438);
            }
        } else {
            host.comparison = Default::default();
            host.versions = Default::default();
        }
    }
    let assist_height = f.assist_height();
    f.height += assist_height;
    if let Some(drawer) = &mut f.drawer {
        drawer.top += assist_height;
    }
    Some(f)
}

#[test]
fn current_assist_survives_cached_projections_and_live_updates() {
    use obsyc_island::data;
    use serde_json::json;

    let now = chrono::Utc::now();
    let config = json!({"theme":"dark", "more":"更多", "words":{}});
    for scene in ["fish", "beachcombing"] {
        let project = if scene == "fish" {
            data::project
        } else {
            data::project_beachcombing
        };
        let source = project(&json!({}), &config, Default::default(), None, true, now);
        let mut host = Host::default();
        host.switch_scene(scene);
        host.input.expanded = true;
        for (status, text) in [
            ("disabled", "未开启"),
            ("enabled", "已开启"),
            ("paused", "任务中暂停"),
        ] {
            let options = FishingOverlayOptions {
                fishing_active: true,
                native_summary: Some(json!({"residentAssist":{"status":status, "text":text}})),
                ..Default::default()
            };
            let (base, rows) = from_source(&options, &source).unwrap();
            assert_eq!(base.detail, source["detail"]);
            let mut frame = compose(&mut host, None, &options, base, &source, rows).unwrap();
            let category = if scene == "fish" { "fishing" } else { scene };
            data::live::apply(&mut frame, &json!({"category":category}), &config["words"]);
            assert_eq!(frame.resident_assist.as_ref().unwrap().text, text);
            assert_eq!(frame.drawer.as_ref().unwrap().top, 135);
            assert_eq!(frame.height, 562);
            assert!(frame.valid());
        }
    }
}

#[test]
fn session_drawer_uses_exact_logical_height() {
    let o = FishingOverlayOptions {
        native_summary: Some(serde_json::json!({"scene":"fish","analysis":{"tab":1}})),
        ..Default::default()
    };
    let mut host = Host::default();
    host.switch_scene("fish");
    host.input.expanded = true;
    for (extra, expected) in [(false, 520), (true, 664)] {
        host.input.extra = extra;
        let frame = compose(
            &mut host,
            None,
            &o,
            Capsule {
                height: 115,
                ..Default::default()
            },
            o.native_summary.as_ref().unwrap(),
            vec![],
        )
        .unwrap();
        assert_eq!(frame.height, expected);
    }
}

#[derive(Default)]
pub(super) struct RareNotice {
    last: Option<(String, u64)>,
    since: Option<std::time::Instant>,
}

impl RareNotice {
    fn update<'a>(&mut self, event: &'a serde_json::Value, enabled: bool) -> Option<(&'a str, u32)> {
        let (Some(owner), Some(count)) = (event["owner"].as_str(), event["count"].as_u64()) else {
            *self = Self::default();
            return None;
        };
        let label = event["label"].as_str().filter(|s| !s.is_empty());
        if !enabled || label.is_none() {
            self.since = None;
        }
        if self
            .last
            .as_ref()
            .is_none_or(|(k, n)| k != owner || count != *n)
        {
            self.since = (enabled
                && label.is_some()
                && self
                    .last
                    .as_ref()
                    .is_some_and(|(k, n)| k == owner && count > *n))
            .then(std::time::Instant::now);
            self.last = Some((owner.into(), count));
        }
        let accent = if event["radiant"] == true {
            0xe879f9
        } else if event["rarity"] == "purple" {
            0xa855f7
        } else {
            0xf59e0b
        };
        label
            .filter(|_| {
                self.since
                    .is_some_and(|start| start.elapsed().as_millis() < 2800)
            })
            .map(|l| (l, accent))
    }
}

#[test]
fn rare_notice_tracks_only_new_catches_in_the_same_session() {
    let mut state = RareNotice::default();
    let mut e = serde_json::json!({"owner":"a","count":1,"label":"fish","rarity":"gold","radiant":false});
    assert_eq!(state.update(&e, true), None);
    e["count"] = 2.into();
    assert_eq!(state.update(&e, true), Some(("fish", 0xf59e0b)));
    assert_eq!(state.update(&e, false), None);
    assert_eq!(state.update(&e, true), None);
    e["owner"] = "b".into();
    e["count"] = 4.into();
    assert_eq!(state.update(&e, true), None);
    e["count"] = 5.into();
    e["radiant"] = true.into();
    assert_eq!(state.update(&e, true), Some(("fish", 0xe879f9)));
}

//! Hit testing in logical coordinates, independent of the platform event loop.
use crate::Capsule;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Action {
    Lock,
    Expand,
    More,
    Scope(bool),
    Start,
    Ignore,
    Analysis(usize),
    Mode(u8),
    StrategyScope(u32),
    StrategyGoal(u8),
    StrategyView(u32),
    Compare(u64),
    Extra,
    Series(u8),
    SpeciesFilter(u8),
    Filter(usize),
    Inspect(usize),
    Scroll(i32),
    Thumb(i32),
    Drag(i32, i32),
    Freeze,
    Issues,
    Replay,
    Export,
}

pub fn hit(f: &Capsule, x: i32, y: i32) -> Action {
    if f.compact() {
        return Action::Expand;
    }
    if let Some(drawer) = &f.drawer {
        if drawer.menu {
            let height = (f.height as f64 * 484. / f.width as f64).round() as i32;
            let top = height - 66;
            return if (152..466).contains(&x) && (top..top + 32).contains(&y) {
                match ((x - 152) * 4 / 314).clamp(0, 3) {
                    0 => Action::Start,
                    1 => Action::Lock,
                    2 => Action::Expand,
                    _ => Action::More,
                }
            } else {
                Action::More
            };
        }
        if let Some(track) = drawer
            .scrollbar()
            .filter(|t| x >= 466 && (t.top..=t.top + t.height).contains(&(y as f32)))
        {
            let grab = if (track.thumb..track.thumb + track.length).contains(&(y as f32)) {
                y as f32 - track.thumb
            } else {
                track.length / 2.
            };
            return Action::Thumb(grab.round() as i32);
        }
        let row = y - drawer.top as i32;
        if row >= 0 {
            if drawer.debug && row >= 64 {
                return Action::Inspect(((row - 69).max(0) / 23) as usize);
            }
            if drawer.debug && (32..64).contains(&row) {
                return Action::Filter(((x - 15).clamp(0, 453) * 5 / 454) as usize);
            }
            if !drawer.debug && drawer.controls.len() == 4 {
                if row < 36 {
                    return Action::Analysis(((x - 15).clamp(0, 453) / 114) as usize);
                }
                if let Some(s) = &drawer.strategy {
                    if (43..75).contains(&row) {
                        if (382..470).contains(&x) {
                            return Action::StrategyGoal(u8::from(x >= 426));
                        }
                        if (15..375).contains(&x) && !s.scopes.is_empty() {
                            let width = (360 / s.scopes.len() as i32).min(96);
                            if width > 0 && (x - 15) / width < s.scopes.len() as i32 {
                                let slot = ((x - 15) / width) as usize;
                                return Action::StrategyScope(s.scope_ids.get(slot).copied().unwrap_or(slot as u32));
                            }
                        }
                    }
                    if (150..179).contains(&row) && x >= 15 && (x - 15) / 40 < s.views.len() as i32
                    {
                        return Action::StrategyView(((x - 15) / 40) as u32);
                    }
                    if row >= 314 && x >= 418 {
                        return Action::More;
                    }
                    return Action::Ignore;
                }
                if let Some(versions) = &drawer.versions {
                    let height = (f.height as f64 * 484. / f.width as f64).round() as i32;
                    if (399..471).contains(&x) && (height - 29..height - 5).contains(&y) {
                        return Action::More;
                    }
                    let count = if versions.modes.is_empty() {
                        crate::data::FISHING_FILTERS.len() as i32
                    } else {
                        versions.modes.len() as i32
                    };
                    let step = crate::mode_chip_step(count);
                    let start = 468 - step * count;
                    return if (39..69).contains(&row) && (start..468).contains(&x) {
                        Action::Mode(((x - start) / step) as u8)
                    } else {
                        Action::Ignore
                    };
                }
                if let Some(history) = &drawer.history {
                    let count = if history.modes.is_empty() {
                        crate::data::FISHING_FILTERS.len() as i32
                    } else {
                        history.modes.len() as i32
                    };
                    let step = crate::mode_chip_step(count);
                    let start = 468 - step * count;
                    if (39..69).contains(&row) && (start..468).contains(&x) {
                        return Action::Mode(((x - start) / step) as u8);
                    }
                    if (98..198).contains(&row) && (23..461).contains(&x) {
                        let slot = (x - 23) as usize * history.recent.len() / 438;
                        if let Some(bar) = history.recent.get(slot).filter(|b| b.key != 0) {
                            return Action::Compare(bar.key);
                        }
                    }
                    if (207..236).contains(&row) && x >= 390 && history.best != 0 {
                        return Action::Compare(history.best);
                    }
                    if row
                        >= (f.height as f64 * 484. / f.width as f64).round() as i32
                            - drawer.top as i32
                            - 30
                        && x >= 400
                    {
                        return Action::More;
                    }
                    if !drawer.metrics.is_empty()
                        && (39..69).contains(&row)
                        && (158..252).contains(&x)
                    {
                        return Action::Extra;
                    }
                    return Action::Ignore;
                }
                if row
                    >= (f.height as f64 * 484. / f.width as f64).round() as i32
                        - drawer.top as i32
                        - 28
                {
                    return if x >= 399 {
                        Action::More
                    } else {
                        Action::Ignore
                    };
                }
                if drawer.controls[0].1 {
                    if (49..66).contains(&row) && (134..470).contains(&x) && (x - 134) % 84 < 79 {
                        return Action::Series(((x - 134) / 84) as u8);
                    }
                    if (36..191).contains(&row) {
                        return Action::Ignore;
                    }
                }
                if drawer.species.is_some() {
                    if (195..221).contains(&row) {
                        if (224..268).contains(&x) {
                            return Action::SpeciesFilter(0);
                        }
                        if (271..333).contains(&x) {
                            return Action::SpeciesFilter(1);
                        }
                        if (336..394).contains(&x) {
                            return Action::SpeciesFilter(2);
                        }
                        if (397..460).contains(&x) {
                            return Action::SpeciesFilter(3);
                        }
                    }
                    if (191..392).contains(&row) {
                        return Action::Ignore;
                    }
                }
                if !drawer.controls[0].1 && row < 67 && !drawer.filters.is_empty() {
                    return Action::Analysis(
                        4 + ((x - 15).clamp(0, 453) as usize * drawer.filters.len() / 454),
                    );
                }
                return Action::Expand;
            }
            return if row >= 32 {
                Action::Expand
            } else if x >= 398 {
                Action::More
            } else if x >= 314 {
                Action::Start
            } else if drawer.debug {
                match x {
                    0..=84 => Action::Freeze,
                    85..=161 => Action::Issues,
                    162..=238 => Action::Replay,
                    _ => Action::Export,
                }
            } else {
                Action::Start
            };
        }
    }
    let lock_y = if f.panel.is_some() { 17 } else { 50 };
    if (417..447).contains(&x) && (y - lock_y).abs() <= 15 {
        return Action::Lock;
    }
    if f.panel.is_none() && (12..94).contains(&x) && (5..32).contains(&y) {
        return Action::Scope(x >= 53);
    }
    Action::Expand
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Drawer, SpeciesPanel};

    #[test]
    fn clicking_tab0_trend_chart_area_ignores_instead_of_collapsing() {
        let mut frame = Capsule {
            width: 484,
            height: 520,
            theme: "dark".into(),
            opacity: 0.9,
            ..Default::default()
        };
        frame.drawer = Some(Drawer {
            top: 115,
            controls: vec![
                ("实时趋势".into(), true),
                ("场次对比".into(), false),
                ("版本对比".into(), false),
                ("策略分析".into(), false),
            ],
            species: Some(SpeciesPanel::default()),
            ..Default::default()
        });
        // row = y - 115 = 120 -> inside Tab 0 trend chart (68..191)
        assert_eq!(hit(&frame, 200, 235), Action::Ignore);
        // Legend toggle still works on row = 50
        assert_eq!(hit(&frame, 150, 165), Action::Series(0));
        assert_eq!(hit(&frame, 60, 170), Action::Ignore);
        assert_eq!(hit(&frame, 215, 170), Action::Ignore);
        assert_eq!(hit(&frame, 469, 170), Action::Ignore);
        // Species filter pill still works on row = 205
        assert_eq!(hit(&frame, 240, 320), Action::SpeciesFilter(0));
    }

    #[test]
    fn floating_bottom_right_menu_pill_maps_all_four_actions_without_covering_tabs() {
        let mut frame = Capsule {
            width: 484,
            height: 542,
            theme: "dark".into(),
            opacity: 0.94,
            ..Default::default()
        };
        frame.drawer = Some(Drawer {
            top: 115,
            menu: true,
            controls: vec![
                ("实时趋势".into(), true),
                ("场次对比".into(), false),
                ("版本对比".into(), false),
                ("策略分析".into(), false),
            ],
            ..Default::default()
        });
        let menu_y = 542 - 50; // inside [height - 66, height - 34)
        assert_eq!(hit(&frame, 180, menu_y), Action::Start);
        assert_eq!(hit(&frame, 260, menu_y), Action::Lock);
        assert_eq!(hit(&frame, 340, menu_y), Action::Expand);
        assert_eq!(hit(&frame, 430, menu_y), Action::More);
        // Clicking outside dismisses the menu
        assert_eq!(hit(&frame, 80, menu_y), Action::More);
        assert_eq!(hit(&frame, 200, 130), Action::More);
    }
}

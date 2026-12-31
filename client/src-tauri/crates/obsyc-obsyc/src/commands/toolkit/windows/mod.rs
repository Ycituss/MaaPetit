//! Only matched windows and diagnostic summaries leave this module.
use super::desktop_windows;
use log::info;
#[cfg(windows)]
use log::warn;
use obsyc_framework::toolkit::DesktopWindow;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
#[cfg(windows)]
use win32::{describe_hwnd, describe_monitors, enumerate_all_windows};
use window_diagnostics::mismatch_reason;
#[cfg(windows)]
mod win32;
mod window_diagnostics;
/// The first visible top-level window matching both patterns, from Win32 alone (no
/// ObsycToolkit): cheap enough for the UID cover to look for the game once a second.
#[cfg(windows)]
pub(in crate::commands) fn first_desktop_window(
    class_re: &Regex,
    window_re: &Regex,
) -> Option<u64> {
    let candidates = enumerate_all_windows().ok()?;
    select_matching_desktop_windows(&candidates, Some(class_re), Some(window_re))
        .first()
        .map(|(_, window)| window.handle)
}

#[cfg(windows)]
pub(in crate::commands) fn describe_target(handle: u64) -> String {
    format!("{} ({})", describe_hwnd(handle), describe_monitors())
}

/// Win32 窗口信息
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Win32Window {
    pub handle: u64,
    pub class_name: String,
    pub window_name: String,
}

#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
#[derive(Debug, Clone)]
struct DesktopWindowCandidate {
    handle: u64,
    class_name: String,
    window_name: String,
    visible: bool,
    iconic: bool,
    cloaked: bool,
    client_width: i32,
    client_height: i32,
    window_rect: Option<[i32; 4]>,
    primary_monitor: Option<bool>,
    from_enum_windows: bool,
}

impl From<DesktopWindow> for DesktopWindowCandidate {
    fn from(w: DesktopWindow) -> Self {
        Self {
            handle: w.hwnd as u64,
            class_name: w.class_name,
            window_name: w.window_name,
            visible: true,
            iconic: false,
            cloaked: false,
            client_width: 0,
            client_height: 0,
            window_rect: None,
            primary_monitor: None,
            from_enum_windows: false,
        }
    }
}

pub(in crate::commands) fn find_windows(
    class_regex: Option<String>,
    window_regex: Option<String>,
) -> Result<Vec<Win32Window>, String> {
    discover_desktop_windows(class_regex, window_regex, false).map(|(windows, _)| windows)
}

pub(in crate::commands) fn diagnose_windows(
    class_regex: Option<String>,
    window_regex: Option<String>,
) -> Result<&'static str, String> {
    discover_desktop_windows(class_regex, window_regex, true).map(|(_, reason)| reason)
}

fn select_matching_desktop_windows<'a>(
    candidates: &'a [DesktopWindowCandidate],
    class_re: Option<&Regex>,
    window_re: Option<&Regex>,
) -> Vec<(usize, &'a DesktopWindowCandidate)> {
    let mut matched: Vec<(usize, &DesktopWindowCandidate)> = candidates
        .iter()
        .enumerate()
        .filter(|(_, w)| {
            if !w.visible {
                return false;
            }
            if let Some(re) = class_re {
                if !re.is_match(&w.class_name) {
                    return false;
                }
            }
            if let Some(re) = window_re {
                if !re.is_match(&w.window_name) {
                    return false;
                }
            }
            true
        })
        .collect();

    // 优先把可见、未跨虚拟桌面隐藏、未最小化且具备正常客户区尺寸的真实游戏窗口排在最前
    matched.sort_by(|(idx_a, a), (idx_b, b)| {
        let area_a = i64::from(a.client_width.max(0)) * i64::from(a.client_height.max(0));
        let area_b = i64::from(b.client_width.max(0)) * i64::from(b.client_height.max(0));
        let usable_a = a.client_width >= 320 && a.client_height >= 180;
        let usable_b = b.client_width >= 320 && b.client_height >= 180;

        a.cloaked
            .cmp(&b.cloaked)
            .then_with(|| a.iconic.cmp(&b.iconic))
            .then_with(|| usable_b.cmp(&usable_a))
            .then_with(|| area_b.cmp(&area_a))
            .then_with(|| idx_a.cmp(idx_b))
    });

    matched
}

#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
fn collect_near_miss_windows<'a>(
    candidates: &'a [DesktopWindowCandidate],
    class_re: Option<&Regex>,
    window_re: Option<&Regex>,
) -> Vec<&'a DesktopWindowCandidate> {
    candidates
        .iter()
        .filter(|w| {
            let class_hit = class_re.is_some_and(|re| re.is_match(&w.class_name));
            let title_hit = window_re.is_some_and(|re| re.is_match(&w.window_name));
            let class_lower = w.class_name.to_ascii_lowercase();
            let title_lower = w.window_name.to_ascii_lowercase();
            let keyword_hit = class_lower.contains("unity")
                || class_lower.contains("unreal")
                || title_lower.contains("petit")
                || w.window_name.contains("星布谷地");
            class_hit || title_hit || keyword_hit
        })
        .take(12)
        .collect()
}

#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
fn merge_window_candidates(
    primary: Vec<DesktopWindowCandidate>,
    fallback_toolkit: Vec<DesktopWindowCandidate>,
) -> Vec<DesktopWindowCandidate> {
    let mut merged = Vec::with_capacity(primary.len() + fallback_toolkit.len());
    let mut seen = HashSet::with_capacity(primary.len() + fallback_toolkit.len());
    for item in primary.into_iter().chain(fallback_toolkit) {
        if item.handle != 0 && seen.insert(item.handle) {
            merged.push(item);
        }
    }
    merged
}

/// Exclude macOS built-in system/utility bundles (e.g. Finder folders named "星布谷地")
/// and Obsyc itself when scanning by title without an explicit class_regex.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn is_ignored_macos_window_class(class_name: &str) -> bool {
    let lower = class_name.trim().to_ascii_lowercase();
    lower.starts_with("com.apple.") || lower == "org.obsyc.desktop"
}

fn discover_desktop_windows(
    class_regex: Option<String>,
    window_regex: Option<String>,
    diagnostics: bool,
) -> Result<(Vec<Win32Window>, &'static str), String> {
    let class_re = class_regex.as_ref().and_then(|r| Regex::new(r).ok());
    let window_re = window_regex.as_ref().and_then(|r| Regex::new(r).ok());

    #[cfg(target_os = "windows")]
    let (all_candidates, enum_count, toolkit_count) = {
        let enum_res = enumerate_all_windows();
        let toolkit_res = desktop_windows();

        let enum_list = match enum_res {
            Ok(list) => list,
            Err(err) => {
                warn!("Win32 EnumWindows failed, falling back to Toolkit only: {err}");
                Vec::new()
            }
        };
        let toolkit_list: Vec<DesktopWindowCandidate> = match toolkit_res {
            Ok(list) => list.into_iter().map(DesktopWindowCandidate::from).collect(),
            Err(err) => {
                if enum_list.is_empty() {
                    return Err(err);
                }
                warn!("Toolkit::find_desktop_windows failed, using EnumWindows results: {err}");
                Vec::new()
            }
        };
        let ec = enum_list.len();
        let tc = toolkit_list.len();
        (merge_window_candidates(enum_list, toolkit_list), ec, tc)
    };

    #[cfg(not(target_os = "windows"))]
    let all_candidates: Vec<DesktopWindowCandidate> = {
        let windows = desktop_windows()?;

        windows
            .into_iter()
            .filter(|#[cfg_attr(not(target_os = "macos"), allow(unused_variables))] w| {
                #[cfg(target_os = "macos")]
                if class_re.is_none() && is_ignored_macos_window_class(&w.class_name) {
                    return false;
                }
                true
            })
            .map(DesktopWindowCandidate::from)
            .collect()
    };

    let matched =
        select_matching_desktop_windows(&all_candidates, class_re.as_ref(), window_re.as_ref());

    let result_windows: Vec<Win32Window> = matched
        .iter()
        .map(|(_, w)| Win32Window {
            handle: w.handle,
            class_name: w.class_name.clone(),
            window_name: w.window_name.clone(),
        })
        .collect();

    if diagnostics {
        let reason = match (class_re.as_ref(), window_re.as_ref()) {
            (Some(class), Some(title)) if result_windows.is_empty() => {
                mismatch_reason(all_candidates.iter().filter(|window| window.visible).map(
                    |window| {
                        (
                            class.is_match(&window.class_name),
                            title.is_match(&window.window_name),
                        )
                    },
                ))
            }
            _ => "noWindowsHint",
        };
        return Ok((result_windows, reason));
    }

    #[cfg(target_os = "windows")]
    {
        if result_windows.is_empty() {
            let near_misses =
                collect_near_miss_windows(&all_candidates, class_re.as_ref(), window_re.as_ref());
            let near_summary: Vec<String> = near_misses
                    .iter()
                    .map(|w| {
                        format!(
                            "0x{:X}(class={:?}, title={:?}, vis={}, iconic={}, cloaked={}, client={}x{}, primary={:?})",
                            w.handle,
                            w.class_name,
                            w.window_name,
                            w.visible,
                            w.iconic,
                            w.cloaked,
                            w.client_width,
                            w.client_height,
                            w.primary_monitor
                        )
                    })
                    .collect();
            warn!(
                    "find_win32_windows: 0 matched window(s) (enum_total={}, toolkit_total={}, {}, class_regex={:?}, window_regex={:?}, near_misses=[{}])",
                    enum_count,
                    toolkit_count,
                    describe_monitors(),
                    class_regex,
                    window_regex,
                    near_summary.join("; ")
                );
        } else {
            let matched_summary: Vec<String> = matched
                    .iter()
                    .map(|(_, w)| {
                        format!(
                            "0x{:X}(title={:?}, client={}x{}, iconic={}, cloaked={}, primary={:?}, src={})",
                            w.handle,
                            w.window_name,
                            w.client_width,
                            w.client_height,
                            w.iconic,
                            w.cloaked,
                            w.primary_monitor,
                            if w.from_enum_windows { "EnumWindows" } else { "Toolkit" }
                        )
                    })
                    .collect();
            info!(
                "find_win32_windows: {} window(s) (enum_total={}, toolkit_total={}, {}): [{}]",
                result_windows.len(),
                enum_count,
                toolkit_count,
                describe_monitors(),
                matched_summary.join("; ")
            );
        }
    }

    #[cfg(not(target_os = "windows"))]
    info!("find_win32_windows: {} window(s)", result_windows.len());

    Ok((result_windows, "noWindowsHint"))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn merges_enum_windows_and_toolkit_without_duplicates() {
        let enum_list = vec![
            DesktopWindowCandidate {
                handle: 0x1001,
                class_name: "UnityWndClass".into(),
                window_name: "星布谷地".into(),
                visible: true,
                iconic: false,
                cloaked: false,
                client_width: 1920,
                client_height: 1080,
                window_rect: Some([-1920, 0, 0, 1080]),
                primary_monitor: Some(false),
                from_enum_windows: true,
            },
            DesktopWindowCandidate {
                handle: 0x2002,
                class_name: "Chrome_WidgetWin_1".into(),
                window_name: "Browser".into(),
                visible: true,
                iconic: false,
                cloaked: false,
                client_width: 1200,
                client_height: 800,
                window_rect: Some([0, 0, 1200, 800]),
                primary_monitor: Some(true),
                from_enum_windows: true,
            },
        ];
        // 模拟 ObsycToolkit GetTopWindow 断链漏掉副屏 0x1001，仅返回 0x2002 与一个额外句柄 0x3003
        let toolkit_list = vec![
            DesktopWindowCandidate {
                handle: 0x2002,
                class_name: "Chrome_WidgetWin_1".into(),
                window_name: "Browser".into(),
                visible: true,
                iconic: false,
                cloaked: false,
                client_width: 0,
                client_height: 0,
                window_rect: Some([0, 0, 0, 0]),
                primary_monitor: None,
                from_enum_windows: false,
            },
            DesktopWindowCandidate {
                handle: 0x3003,
                class_name: "UnityWndClass".into(),
                window_name: "PetitPlanet".into(),
                visible: true,
                iconic: false,
                cloaked: false,
                client_width: 0,
                client_height: 0,
                window_rect: Some([0, 0, 0, 0]),
                primary_monitor: None,
                from_enum_windows: false,
            },
        ];

        let merged = merge_window_candidates(enum_list, toolkit_list);
        assert_eq!(merged.len(), 3);
        assert_eq!(merged[0].handle, 0x1001);
        assert!(merged[0].from_enum_windows);
        assert_eq!(merged[1].handle, 0x2002);
        assert!(merged[1].from_enum_windows);
        assert_eq!(merged[2].handle, 0x3003);
        assert!(!merged[2].from_enum_windows);
    }

    #[test]
    fn prefers_visible_full_size_secondary_monitor_game_window() {
        let class_re = Regex::new("^(UnityWndClass|UnrealWindow)$").unwrap();
        let window_re = Regex::new(r"^\s*(Petit\s*Planet|星布谷地)\s*$").unwrap();

        let candidates = vec![
            // 隐形 Unity 辅助窗口（不可见应被过滤）
            DesktopWindowCandidate {
                handle: 0x10,
                class_name: "UnityWndClass".into(),
                window_name: "星布谷地".into(),
                visible: false,
                iconic: false,
                cloaked: false,
                client_width: 1280,
                client_height: 720,
                window_rect: Some([0, 0, 1280, 720]),
                primary_monitor: Some(true),
                from_enum_windows: true,
            },
            // 位于其他虚拟桌面的 cloaked 窗口
            DesktopWindowCandidate {
                handle: 0x11,
                class_name: "UnityWndClass".into(),
                window_name: "星布谷地".into(),
                visible: true,
                iconic: false,
                cloaked: true,
                client_width: 1920,
                client_height: 1080,
                window_rect: Some([0, 0, 1920, 1080]),
                primary_monitor: Some(true),
                from_enum_windows: true,
            },
            // 0x0 占位子窗
            DesktopWindowCandidate {
                handle: 0x12,
                class_name: "UnityWndClass".into(),
                window_name: "星布谷地".into(),
                visible: true,
                iconic: false,
                cloaked: false,
                client_width: 0,
                client_height: 0,
                window_rect: Some([0, 0, 0, 0]),
                primary_monitor: Some(true),
                from_enum_windows: true,
            },
            // 最小化窗口
            DesktopWindowCandidate {
                handle: 0x13,
                class_name: "UnityWndClass".into(),
                window_name: "PetitPlanet".into(),
                visible: true,
                iconic: true,
                cloaked: false,
                client_width: 0,
                client_height: 0,
                window_rect: Some([-32000, -32000, -31840, -31972]),
                primary_monitor: Some(false),
                from_enum_windows: true,
            },
            // 位于左侧副屏（负坐标）的真实 1920x1080 游戏窗口
            DesktopWindowCandidate {
                handle: 0x14,
                class_name: "UnityWndClass".into(),
                window_name: "星布谷地".into(),
                visible: true,
                iconic: false,
                cloaked: false,
                client_width: 1920,
                client_height: 1080,
                window_rect: Some([-1920, 0, 0, 1080]),
                primary_monitor: Some(false),
                from_enum_windows: true,
            },
        ];

        let matched =
            select_matching_desktop_windows(&candidates, Some(&class_re), Some(&window_re));
        let handles: Vec<u64> = matched.iter().map(|(_, w)| w.handle).collect();
        assert_eq!(handles, vec![0x14, 0x12, 0x13, 0x11]);
    }

    #[test]
    fn collects_near_miss_candidates_for_zero_match_diagnostics() {
        let class_re = Regex::new("^(UnityWndClass|UnrealWindow)$").unwrap();
        let window_re = Regex::new(r"^\s*(Petit\s*Planet|星布谷地)\s*$").unwrap();

        let candidates = vec![
            DesktopWindowCandidate {
                handle: 0x21,
                class_name: "Chrome_WidgetWin_1".into(),
                window_name: "HoYoPlay".into(),
                visible: true,
                iconic: false,
                cloaked: false,
                client_width: 1280,
                client_height: 720,
                window_rect: Some([0, 0, 1280, 720]),
                primary_monitor: Some(true),
                from_enum_windows: true,
            },
            DesktopWindowCandidate {
                handle: 0x22,
                class_name: "UnityWndClass".into(),
                window_name: "星布谷地".into(),
                visible: false,
                iconic: false,
                cloaked: false,
                client_width: 1920,
                client_height: 1080,
                window_rect: Some([-1920, 0, 0, 1080]),
                primary_monitor: Some(false),
                from_enum_windows: true,
            },
            DesktopWindowCandidate {
                handle: 0x23,
                class_name: "Qt5152QWindowIcon".into(),
                window_name: "PetitPlanet Launcher".into(),
                visible: true,
                iconic: false,
                cloaked: false,
                client_width: 1280,
                client_height: 720,
                window_rect: Some([0, 0, 1280, 720]),
                primary_monitor: Some(true),
                from_enum_windows: true,
            },
        ];

        assert!(
            select_matching_desktop_windows(&candidates, Some(&class_re), Some(&window_re))
                .is_empty()
        );
        let near = collect_near_miss_windows(&candidates, Some(&class_re), Some(&window_re));
        let handles: Vec<u64> = near.iter().map(|w| w.handle).collect();
        assert_eq!(handles, vec![0x22, 0x23]);
    }

    #[test]
    fn macos_window_filter_excludes_apple_system_apps_and_self() {
        assert!(is_ignored_macos_window_class("com.apple.finder"));
        assert!(is_ignored_macos_window_class("com.apple.Safari"));
        assert!(is_ignored_macos_window_class("org.obsyc.desktop"));
        assert!(!is_ignored_macos_window_class(
            "com.lo7ted.macgacha.game.petit-planet-cn"
        ));
        assert!(!is_ignored_macos_window_class("com.mihoyo.PetitPlanet"));
        assert!(!is_ignored_macos_window_class(""));
    }
}

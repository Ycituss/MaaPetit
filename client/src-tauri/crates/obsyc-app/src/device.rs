//! Host prerequisites and fresh device discovery for a single preparation.
use crate::options::items;
use obsyc_obsyc::{self as obsyc, ControllerConfig, ObsycState, StopSignal};
use serde_json::{json, Value};
use std::{future::Future, sync::Arc, time::Duration};
use tokio::time::{sleep, timeout};

fn desktop(kind: &Value, locked: impl FnOnce() -> bool) -> Result<(), String> {
    match kind.as_str() {
        Some("Linux" | "WlRoots" | "Adb" | "PlayCover" | "MacOS") => Ok(()),
        _ if locked() => Err("检测到电脑处于锁屏状态，请先解锁后再运行任务".into()),
        _ => Ok(()),
    }
}

pub(super) fn check(controller: &Value) -> Result<(), String> {
    desktop(&controller["type"], obsyc_core::is_workstation_locked)?;
    if controller["permission_required"] == true && !obsyc_core::is_elevated() {
        return Err("当前控制器需要管理员权限".into());
    }
    Ok(())
}

pub(super) async fn ready(
    obsyc: &Arc<ObsycState>,
    controller: &Value,
    device: &Value,
    settings: &Value,
    reconnect: bool,
    stop: &StopSignal,
) -> Result<ControllerConfig, String> {
    let delay = reconnect.then(|| {
        Duration::from_secs(
            settings["preActionConnectDelaySec"]
                .as_u64()
                .unwrap_or(5)
                .min(300),
        )
    });
    let win32_compat = settings["win32CaptureCompatibility"] == true;
    wait_for_device(
        delay,
        || stop.requested() || obsyc.runs.is_closed(),
        || discover(Arc::clone(obsyc), controller, device, win32_compat),
    )
    .await
}

/// Only absence is transient. Refresh the handle after settling because launchers
/// may replace their initial window with the game window.
async fn wait_for_device<T, F: Future<Output = Result<Option<T>, String>>>(
    delay: Option<Duration>,
    stopped: impl Fn() -> bool,
    mut probe: impl FnMut() -> F,
) -> Result<T, String> {
    let search = async {
        loop {
            let Some(found) = probe().await? else {
                if delay.is_none() {
                    return Err("未发现匹配的游戏窗口或设备".into());
                }
                sleep(Duration::from_secs(1)).await;
                continue;
            };
            let Some(settle) = delay.filter(|d| !d.is_zero()) else {
                return Ok(found);
            };
            sleep(settle).await;
            if let Some(current) = probe().await? {
                return Ok(current);
            }
        }
    };
    let cancelled = async {
        while !stopped() {
            sleep(Duration::from_millis(100)).await;
        }
    };
    tokio::select! {
        biased;
        () = cancelled => Err("MXU_PRE_ACTION_CANCELLED".into()),
        result = timeout(Duration::from_secs(300) + delay.unwrap_or_default(), search) =>
            result.map_err(|_| "等待游戏窗口或设备就绪超时".to_string())?,
    }
}

fn win32_screencap_order(win: &Value, compat: bool) -> Result<(u64, Vec<u64>), &'static str> {
    if compat {
        return Ok((8, vec![32, 16]));
    }
    let capture = |name: &Value| match name.as_str() {
        Some("FramePool") => Ok(2),
        Some("GDI") => Ok(1),
        Some("DXGI_DesktopDup_Window") => Ok(8),
        Some("PrintWindow") => Ok(16),
        Some("ScreenDC") => Ok(32),
        _ => Err("未知截图方式"),
    };
    let primary = capture(&win["screencap"])?;
    let fallbacks = items(&win["screencap_fallbacks"])
        .iter()
        .map(capture)
        .collect::<Result<_, _>>()?;
    Ok((primary, fallbacks))
}

/// Discover fresh handles on every reconnect. Never persist an HWND or PipeWire node.
async fn discover(
    obsyc: Arc<ObsycState>,
    definition: &Value,
    device: &Value,
    win32_compat: bool,
) -> Result<Option<ControllerConfig>, String> {
    let side = definition["display_short_side"]
        .as_i64()
        .and_then(|n| i32::try_from(n).ok());
    match definition["type"].as_str() {
        Some("Win32") => {
            let win = &definition["win32"];
            let windows = obsyc::find_win32_windows(
                obsyc,
                win["class_regex"].as_str().map(str::to_owned),
                win["window_regex"].as_str().map(str::to_owned),
            )
            .await?;
            let mut candidates = windows.iter().filter(|v| {
                device["windowName"]
                    .as_str()
                    .is_none_or(|s| s.is_empty() || s == v.window_name)
            });
            let Some(window) = candidates.next() else {
                return Ok(None);
            };
            if candidates.next().is_some() {
                return Err("多个窗口匹配，无法自动选择".into());
            }
            let (screencap_method, screencap_fallbacks) =
                win32_screencap_order(win, win32_compat)?;
            let input = |name: &Value| match name.as_str() {
                Some("Seize") => Ok(1),
                Some("SendMessage") => Ok(2),
                Some("PostMessage") => Ok(4),
                _ => Err("未知输入方式"),
            };
            Ok(Some(ControllerConfig::Win32 {
                handle: window.handle,
                screencap_method,
                screencap_fallbacks,
                mouse_method: input(&win["mouse"])?,
                keyboard_method: input(&win["keyboard"])?,
                display_short_side: side,
                hdr_mode: None,
                hdr_brightness: None,
                hdr_proxy: None,
            }))
        }
        Some("MacOS") => {
            let macos = &definition["macos"];
            let windows = obsyc::find_win32_windows(
                obsyc,
                None,
                macos["title_regex"].as_str().map(str::to_owned),
            )
            .await?;
            let mut candidates = windows.iter().filter(|v| {
                device["windowName"]
                    .as_str()
                    .is_none_or(|s| s.is_empty() || s == v.window_name)
            });
            let Some(window) = candidates.next() else {
                return Ok(None);
            };
            if candidates.next().is_some() {
                return Err("多个窗口匹配，无法自动选择".into());
            }
            let screencap = match macos["screencap"].as_str().unwrap_or("ScreenCaptureKit") {
                "ScreenCaptureKit" => 1,
                _ => return Err("未知截图方式".into()),
            };
            let input = match macos["input"].as_str().unwrap_or("GlobalEvent") {
                "GlobalEvent" => 1,
                "PostToPid" => 2,
                _ => return Err("未知输入方式".into()),
            };
            Ok(Some(ControllerConfig::MacOS {
                handle: window.handle,
                screencap_method: screencap,
                input_method: input,
                display_short_side: side,
            }))
        }
        Some("Linux") if definition["linux"]["pipewire_source"] == "Gamescope" => {
            let mut instances = obsyc::find_gamescope_instances(obsyc).await?;
            let display = device["gamescopeDisplayNo"].as_u64();
            instances.retain(|instance| {
                instance.pipewire_node_id != 0
                    && !instance.eis_socket_path.is_empty()
                    && display.is_none_or(|n| n == u64::from(instance.display_no))
            });
            if instances.is_empty() {
                return Ok(None);
            }
            let [target] = instances.as_slice() else {
                return Err("需要唯一的 Gamescope 实例".into());
            };
            serde_json::from_value(json!({"type":"Linux","screencap_method":4,"input_method":4,"pipewire_source":"Gamescope","pw_node_id":target.pipewire_node_id,"eis_socket_path":target.eis_socket_path,"use_win32_vk_code":definition["linux"]["use_win32_vk_code"],"display_short_side":side})).map(Some).map_err(|e|e.to_string())
        }
        _ => Err("控制器需要交互式连接".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{cell::Cell, future::ready};

    #[test]
    fn win32_compat_skips_frame_pool_and_preserves_configured_order_when_disabled() {
        let win = json!({
            "screencap": "FramePool",
            "screencap_fallbacks": ["DXGI_DesktopDup_Window", "ScreenDC", "PrintWindow"]
        });
        assert_eq!(win32_screencap_order(&win, false), Ok((2, vec![8, 32, 16])));
        assert_eq!(win32_screencap_order(&win, true), Ok((8, vec![32, 16])));
    }

    #[test]
    fn locked_desktop_blocks_interactive_input_only() {
        for kind in ["Win32", "Gamepad"] {
            assert!(desktop(&json!(kind), || true).is_err());
            assert!(desktop(&json!(kind), || false).is_ok());
        }
        for kind in ["Linux", "Adb", "PlayCover", "MacOS", "WlRoots"] {
            desktop(&json!(kind), || panic!("non-Windows probe")).unwrap();
        }
    }

    #[tokio::test(start_paused = true)]
    async fn delayed_window_is_rediscovered_after_settling() {
        let start = tokio::time::Instant::now();
        let mut count = 0;
        let handle = wait_for_device(
            Some(Duration::from_secs(5)),
            || false,
            || {
                count += 1;
                ready(Ok((count >= 3).then_some(count)))
            },
        )
        .await
        .unwrap();
        assert_eq!(handle, 4);
        assert_eq!(start.elapsed(), Duration::from_secs(7));
    }

    #[tokio::test(start_paused = true)]
    async fn stop_interrupts_search_and_settling_and_ambiguity_is_fatal() {
        for found in [None, Some(1)] {
            let called = Cell::new(false);
            let result = wait_for_device(
                Some(Duration::from_secs(5)),
                || called.get(),
                || {
                    assert!(!called.replace(true));
                    ready(Ok(found))
                },
            )
            .await;
            assert_eq!(result.unwrap_err(), "MXU_PRE_ACTION_CANCELLED");
        }
        let error = wait_for_device::<(), _>(
            Some(Duration::ZERO),
            || false,
            || ready(Err("ambiguous".into())),
        )
        .await;
        assert_eq!(error.unwrap_err(), "ambiguous");
    }
}

//! 按目标窗口所在显示器查询 Windows HDR 状态与真实 SDR 参考白（`white_nits`）。
//!
//! 关键设计：
//! 1. 使用 `MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST)` 锁定游戏所在屏幕，避免多屏误判；
//! 2. 优先调用 Win11 24H2 新增的 `DISPLAYCONFIG_DEVICE_INFO_GET_ADVANCED_COLOR_INFO_2`（`type = 15`），
//!    仅当 `activeColorMode == 2` 时判定为 HDR，彻底排除 Win11 SDR 自动色彩管理（ACM，`mode == 1`）；
//! 3. 旧系统自动回退 `DISPLAYCONFIG_DEVICE_INFO_GET_ADVANCED_COLOR_INFO`（`type = 9`）；
//! 4. 读取 `DISPLAYCONFIG_DEVICE_INFO_GET_SDR_WHITE_LEVEL`（`type = 11`），失败回退 `203.0 nit`。

use super::{
    parse_advanced_color_info_2, parse_advanced_color_info_v1, sdr_white_level_to_nits,
    DEFAULT_SDR_WHITE_NITS,
};
use std::mem::{size_of, zeroed};
use windows::Win32::Devices::Display::{
    DisplayConfigGetDeviceInfo, GetDisplayConfigBufferSizes, QueryDisplayConfig,
    DISPLAYCONFIG_DEVICE_INFO_GET_ADVANCED_COLOR_INFO,
    DISPLAYCONFIG_DEVICE_INFO_GET_SDR_WHITE_LEVEL, DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME,
    DISPLAYCONFIG_DEVICE_INFO_HEADER, DISPLAYCONFIG_DEVICE_INFO_TYPE,
    DISPLAYCONFIG_GET_ADVANCED_COLOR_INFO, DISPLAYCONFIG_MODE_INFO, DISPLAYCONFIG_PATH_INFO,
    DISPLAYCONFIG_SDR_WHITE_LEVEL, DISPLAYCONFIG_SOURCE_DEVICE_NAME, QDC_ONLY_ACTIVE_PATHS,
};
use windows::Win32::Foundation::{ERROR_INSUFFICIENT_BUFFER, HWND, LUID, WIN32_ERROR};
use windows::Win32::Graphics::Gdi::{
    GetMonitorInfoW, MonitorFromWindow, HMONITOR, MONITORINFOEXW, MONITOR_DEFAULTTONEAREST,
};

/// `DISPLAYCONFIG_DEVICE_INFO_GET_ADVANCED_COLOR_INFO_2`（`windows-0.61.3` 尚未生成该枚举常量）。
const DEVICE_INFO_GET_ADVANCED_COLOR_INFO_2: i32 = 15;
const ERROR_SUCCESS_CODE: i32 = 0;

/// Win11 24H2 `wingdi.h` `DISPLAYCONFIG_GET_ADVANCED_COLOR_INFO_2`（精确 36 字节布局）。
#[repr(C)]
#[derive(Clone, Copy)]
struct DisplayConfigGetAdvancedColorInfo2 {
    header: DISPLAYCONFIG_DEVICE_INFO_HEADER, // 20 bytes
    value: u32,                               // offset 20
    color_encoding: i32,                      // offset 24
    bits_per_color_channel: u32,              // offset 28
    active_color_mode: i32,                   // offset 32: 0=SDR, 1=WCG(ACM), 2=HDR
}

/// 目标窗口所在显示器的 HDR 查询结果。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MonitorHdrInfo {
    pub monitor_handle: isize,
    pub is_hdr: bool,
    pub is_acm_only: bool,
    pub white_nits: f32,
}

impl MonitorHdrInfo {
    pub fn fallback_sdr(monitor_handle: isize) -> Self {
        Self {
            monitor_handle,
            is_hdr: false,
            is_acm_only: false,
            white_nits: DEFAULT_SDR_WHITE_NITS,
        }
    }
}

/// 轻量获取窗口当前所在显示器的 `HMONITOR` 句柄（用于低频缓存的跨屏移动快速检测）。
pub fn window_monitor_handle(hwnd: isize) -> isize {
    if hwnd == 0 {
        return 0;
    }
    let hmon: HMONITOR =
        unsafe { MonitorFromWindow(HWND(hwnd as *mut _), MONITOR_DEFAULTTONEAREST) };
    hmon.0 as isize
}

/// 查询目标窗口所在显示器的 HDR/ACM 状态及 SDR 参考白亮度。
pub fn query_window_hdr_info(hwnd: isize) -> MonitorHdrInfo {
    let hmon_raw = window_monitor_handle(hwnd);
    if hmon_raw == 0 {
        return MonitorHdrInfo::fallback_sdr(0);
    }

    let Some(device_name) = get_monitor_device_name(HMONITOR(hmon_raw as *mut _)) else {
        return MonitorHdrInfo::fallback_sdr(hmon_raw);
    };
    let Some(paths) = query_active_display_paths() else {
        return MonitorHdrInfo::fallback_sdr(hmon_raw);
    };

    for path in &paths {
        let Some(src_name) =
            get_source_device_name(path.sourceInfo.adapterId, path.sourceInfo.id)
        else {
            continue;
        };
        if !wide_cstr_eq(&device_name, &src_name) {
            continue;
        }
        let target_adapter = path.targetInfo.adapterId;
        let target_id = path.targetInfo.id;
        let (is_hdr, is_acm_only) = query_target_color_state(target_adapter, target_id);
        let white_nits = query_target_sdr_white_nits(target_adapter, target_id);
        return MonitorHdrInfo {
            monitor_handle: hmon_raw,
            is_hdr,
            is_acm_only,
            white_nits,
        };
    }

    MonitorHdrInfo::fallback_sdr(hmon_raw)
}

fn get_monitor_device_name(hmon: HMONITOR) -> Option<[u16; 32]> {
    let mut info: MONITORINFOEXW = unsafe { zeroed() };
    info.monitorInfo.cbSize = size_of::<MONITORINFOEXW>() as u32;
    let ok = unsafe { GetMonitorInfoW(hmon, &mut info.monitorInfo) };
    if ok.as_bool() {
        Some(info.szDevice)
    } else {
        None
    }
}

fn query_active_display_paths() -> Option<Vec<DISPLAYCONFIG_PATH_INFO>> {
    // 显示拓扑热插拔时缓冲区大小可能在两次调用间变化，按 Win32 文档最多重试 3 次。
    for _ in 0..3 {
        let mut path_count = 0u32;
        let mut mode_count = 0u32;
        let sz_err: WIN32_ERROR = unsafe {
            GetDisplayConfigBufferSizes(QDC_ONLY_ACTIVE_PATHS, &mut path_count, &mut mode_count)
        };
        if sz_err.0 != 0 || path_count == 0 {
            return None;
        }
        let mut paths = vec![DISPLAYCONFIG_PATH_INFO::default(); path_count as usize];
        let mut modes = vec![DISPLAYCONFIG_MODE_INFO::default(); mode_count as usize];
        let q_err: WIN32_ERROR = unsafe {
            QueryDisplayConfig(
                QDC_ONLY_ACTIVE_PATHS,
                &mut path_count,
                paths.as_mut_ptr(),
                &mut mode_count,
                modes.as_mut_ptr(),
                None,
            )
        };
        if q_err.0 == 0 {
            paths.truncate(path_count as usize);
            return Some(paths);
        }
        if q_err != ERROR_INSUFFICIENT_BUFFER {
            return None;
        }
    }
    None
}

fn get_source_device_name(adapter_id: LUID, source_id: u32) -> Option<[u16; 32]> {
    let mut req = DISPLAYCONFIG_SOURCE_DEVICE_NAME {
        header: DISPLAYCONFIG_DEVICE_INFO_HEADER {
            r#type: DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME,
            size: size_of::<DISPLAYCONFIG_SOURCE_DEVICE_NAME>() as u32,
            adapterId: adapter_id,
            id: source_id,
        },
        ..Default::default()
    };
    let rc = unsafe { DisplayConfigGetDeviceInfo(&mut req.header) };
    if rc == ERROR_SUCCESS_CODE {
        Some(req.viewGdiDeviceName)
    } else {
        None
    }
}

fn query_target_color_state(adapter_id: LUID, target_id: u32) -> (bool, bool) {
    // 优先查 type = 15（Win11 24H2+），准确区分 HDR (2) 与 ACM (1)。
    let mut info2 = DisplayConfigGetAdvancedColorInfo2 {
        header: DISPLAYCONFIG_DEVICE_INFO_HEADER {
            r#type: DISPLAYCONFIG_DEVICE_INFO_TYPE(DEVICE_INFO_GET_ADVANCED_COLOR_INFO_2),
            size: size_of::<DisplayConfigGetAdvancedColorInfo2>() as u32,
            adapterId: adapter_id,
            id: target_id,
        },
        value: 0,
        color_encoding: 0,
        bits_per_color_channel: 0,
        active_color_mode: 0,
    };
    let rc2 = unsafe { DisplayConfigGetDeviceInfo(&mut info2.header) };
    if rc2 == ERROR_SUCCESS_CODE {
        return parse_advanced_color_info_2(info2.active_color_mode);
    }

    // 回退旧版 type = 9（Win10 / Win11 <= 23H2）。
    let mut info1 = DISPLAYCONFIG_GET_ADVANCED_COLOR_INFO {
        header: DISPLAYCONFIG_DEVICE_INFO_HEADER {
            r#type: DISPLAYCONFIG_DEVICE_INFO_GET_ADVANCED_COLOR_INFO,
            size: size_of::<DISPLAYCONFIG_GET_ADVANCED_COLOR_INFO>() as u32,
            adapterId: adapter_id,
            id: target_id,
        },
        ..Default::default()
    };
    let rc1 = unsafe { DisplayConfigGetDeviceInfo(&mut info1.header) };
    if rc1 == ERROR_SUCCESS_CODE {
        let flags = unsafe { info1.Anonymous.value };
        return (parse_advanced_color_info_v1(flags), false);
    }
    (false, false)
}

fn query_target_sdr_white_nits(adapter_id: LUID, target_id: u32) -> f32 {
    let mut req = DISPLAYCONFIG_SDR_WHITE_LEVEL {
        header: DISPLAYCONFIG_DEVICE_INFO_HEADER {
            r#type: DISPLAYCONFIG_DEVICE_INFO_GET_SDR_WHITE_LEVEL,
            size: size_of::<DISPLAYCONFIG_SDR_WHITE_LEVEL>() as u32,
            adapterId: adapter_id,
            id: target_id,
        },
        ..Default::default()
    };
    let rc = unsafe { DisplayConfigGetDeviceInfo(&mut req.header) };
    if rc == ERROR_SUCCESS_CODE {
        sdr_white_level_to_nits(req.SDRWhiteLevel)
    } else {
        DEFAULT_SDR_WHITE_NITS
    }
}

fn wide_cstr_eq(a: &[u16; 32], b: &[u16; 32]) -> bool {
    let la = a.iter().position(|&c| c == 0).unwrap_or(a.len());
    let lb = b.iter().position(|&c| c == 0).unwrap_or(b.len());
    a[..la] == b[..lb]
}

/// 目标窗口的 PMv2 物理像素几何信息（同时保留 DWM 可见外框与 `GetWindowRect` 外框）。
#[derive(Debug, Clone, Copy)]
pub struct WindowGeometry {
    pub dwm_rect: Option<[i32; 4]>,
    pub window_rect: Option<[i32; 4]>,
    pub client_origin: [i32; 2],
    pub client_size: [i32; 2],
}

type SetThreadDpiAwarenessContextFn =
    unsafe extern "system" fn(*mut std::ffi::c_void) -> *mut std::ffi::c_void;
/// `DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2`（Win10 1703+，`(DPI_AWARENESS_CONTEXT)-4`）。
const DPI_AWARENESS_CONTEXT_PMV2: isize = -4;

struct ThreadDpiGuard {
    prev: *mut std::ffi::c_void,
    setter: Option<SetThreadDpiAwarenessContextFn>,
}

impl ThreadDpiGuard {
    fn enter_pmv2() -> Self {
        use std::sync::OnceLock;
        static SETTER: OnceLock<Option<SetThreadDpiAwarenessContextFn>> = OnceLock::new();
        let setter = *SETTER.get_or_init(|| unsafe {
            // 动态解析避免新增 windows 特性或改动 Cargo.lock，并兼容 Win10 1703 之前的系统；
            // 仅从 System32 加载 `user32.dll` 防劫持，`forget` 保证函数指针在进程生命周期内有效。
            let lib = super::shader::load_system_dll("user32.dll").ok()?;
            let sym = lib
                .get::<SetThreadDpiAwarenessContextFn>(b"SetThreadDpiAwarenessContext\0")
                .ok()?;
            let ptr = *sym;
            std::mem::forget(lib);
            Some(ptr)
        });
        let prev = match setter {
            Some(f) => unsafe { f(DPI_AWARENESS_CONTEXT_PMV2 as *mut std::ffi::c_void) },
            None => std::ptr::null_mut(),
        };
        Self { prev, setter }
    }
}

impl Drop for ThreadDpiGuard {
    fn drop(&mut self) {
        if !self.prev.is_null() {
            if let Some(f) = self.setter {
                unsafe {
                    let _ = f(self.prev);
                }
            }
        }
    }
}

pub fn query_window_geometry(hwnd: HWND) -> Result<WindowGeometry, &'static str> {
    use std::ffi::c_void;
    use windows::Win32::Foundation::{POINT, RECT};
    use windows::Win32::Graphics::Dwm::{DwmGetWindowAttribute, DWMWA_EXTENDED_FRAME_BOUNDS};
    use windows::Win32::Graphics::Gdi::ClientToScreen;
    use windows::Win32::UI::WindowsAndMessaging::{GetClientRect, GetWindowRect};

    // ObsycFramework 后台采集线程可能处于 Unaware/System-aware 上下文，临时切到 PMv2
    // 确保外框、客户区与 WGC ContentSize 均在同一物理像素坐标系下计算。
    let _dpi_guard = ThreadDpiGuard::enter_pmv2();

    let mut dwm_rc = RECT::default();
    let dwm_rect = unsafe {
        DwmGetWindowAttribute(
            hwnd,
            DWMWA_EXTENDED_FRAME_BOUNDS,
            &mut dwm_rc as *mut RECT as *mut c_void,
            size_of::<RECT>() as u32,
        )
    }
    .is_ok()
    .then_some([dwm_rc.left, dwm_rc.top, dwm_rc.right, dwm_rc.bottom]);

    let mut win_rc = RECT::default();
    let window_rect = unsafe { GetWindowRect(hwnd, &mut win_rc) }
        .is_ok()
        .then_some([win_rc.left, win_rc.top, win_rc.right, win_rc.bottom]);

    if dwm_rect.is_none() && window_rect.is_none() {
        return Err("无法读取窗口外框矩形");
    }
    let mut cli_rc = RECT::default();
    if unsafe { GetClientRect(hwnd, &mut cli_rc) }.is_err() {
        return Err("无法读取客户区尺寸");
    }
    let mut origin = POINT { x: 0, y: 0 };
    if !unsafe { ClientToScreen(hwnd, &mut origin) }.as_bool() {
        return Err("ClientToScreen 失败");
    }
    let (cw, ch) = (cli_rc.right - cli_rc.left, cli_rc.bottom - cli_rc.top);
    if cw <= 0 || ch <= 0 {
        return Err("客户区尺寸为零");
    }
    Ok(WindowGeometry {
        dwm_rect,
        window_rect,
        client_origin: [origin.x, origin.y],
        client_size: [cw, ch],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn advanced_color_info_2_layout_matches_win11_sdk() {
        assert_eq!(size_of::<DISPLAYCONFIG_DEVICE_INFO_HEADER>(), 20);
        assert_eq!(size_of::<DisplayConfigGetAdvancedColorInfo2>(), 36);
    }

    #[test]
    fn zero_hwnd_returns_sdr_fallback() {
        let info = query_window_hdr_info(0);
        assert_eq!(info.monitor_handle, 0);
        assert!(!info.is_hdr);
        assert!(!info.is_acm_only);
        assert!((info.white_nits - DEFAULT_SDR_WHITE_NITS).abs() < 1e-4);
    }
}

use std::ptr::null;
use std::ptr::null_mut;

use super::DesktopWindowCandidate;
use std::ffi::c_void;
use std::mem::size_of;

const MONITOR_DEFAULTTONEAREST: u32 = 2;
const MONITORINFOF_PRIMARY: u32 = 1;
const DWMWA_CLOAKED: u32 = 14;
const DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2: isize = -4;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Rect {
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MonitorInfo {
    cb_size: u32,
    rc_monitor: Rect,
    rc_work: Rect,
    dw_flags: u32,
}

impl Default for MonitorInfo {
    fn default() -> Self {
        Self {
            cb_size: size_of::<MonitorInfo>() as u32,
            rc_monitor: Rect::default(),
            rc_work: Rect::default(),
            dw_flags: 0,
        }
    }
}

#[link(name = "user32")]
extern "system" {
    fn EnumWindows(cb: unsafe extern "system" fn(*mut c_void, isize) -> i32, lparam: isize) -> i32;
    fn EnumDisplayMonitors(
        hdc: *mut c_void,
        lprc_clip: *const Rect,
        cb: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut Rect, isize) -> i32,
        dw_data: isize,
    ) -> i32;
    fn IsWindow(hwnd: *mut c_void) -> i32;
    fn IsWindowVisible(hwnd: *mut c_void) -> i32;
    fn IsIconic(hwnd: *mut c_void) -> i32;
    fn GetClassNameW(hwnd: *mut c_void, lp_class_name: *mut u16, n_max_count: i32) -> i32;
    fn GetWindowTextLengthW(hwnd: *mut c_void) -> i32;
    fn GetWindowTextW(hwnd: *mut c_void, lp_string: *mut u16, n_max_count: i32) -> i32;
    fn GetWindowRect(hwnd: *mut c_void, lp_rect: *mut Rect) -> i32;
    fn GetClientRect(hwnd: *mut c_void, lp_rect: *mut Rect) -> i32;
    fn MonitorFromWindow(hwnd: *mut c_void, dw_flags: u32) -> *mut c_void;
    fn GetMonitorInfoW(hmonitor: *mut c_void, lpmi: *mut MonitorInfo) -> i32;
    fn SetThreadDpiAwarenessContext(dpi_context: isize) -> isize;
}

#[link(name = "dwmapi")]
extern "system" {
    fn DwmGetWindowAttribute(
        hwnd: *mut c_void,
        dw_attribute: u32,
        pv_attribute: *mut c_void,
        cb_attribute: u32,
    ) -> i32;
}

struct PerMonitorDpiGuard {
    prev: isize,
}

impl PerMonitorDpiGuard {
    fn enter() -> Self {
        let prev =
            unsafe { SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2) };
        Self { prev }
    }
}

impl Drop for PerMonitorDpiGuard {
    fn drop(&mut self) {
        if self.prev != 0 {
            unsafe {
                let _ = SetThreadDpiAwarenessContext(self.prev);
            }
        }
    }
}

unsafe fn is_cloaked(hwnd: *mut c_void) -> bool {
    let mut cloaked: u32 = 0;
    let hr = DwmGetWindowAttribute(
        hwnd,
        DWMWA_CLOAKED,
        (&mut cloaked as *mut u32).cast::<c_void>(),
        size_of::<u32>() as u32,
    );
    hr == 0 && cloaked != 0
}

unsafe fn monitor_info_for_hwnd(hwnd: *mut c_void) -> Option<(bool, Rect)> {
    let hmon = MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST);
    if hmon.is_null() {
        return None;
    }
    let mut mi = MonitorInfo::default();
    if GetMonitorInfoW(hmon, &mut mi) == 0 {
        return None;
    }
    Some(((mi.dw_flags & MONITORINFOF_PRIMARY) != 0, mi.rc_monitor))
}

unsafe fn read_window_candidate(hwnd: *mut c_void) -> DesktopWindowCandidate {
    let mut class_buf = [0u16; 256];
    let class_len = GetClassNameW(hwnd, class_buf.as_mut_ptr(), class_buf.len() as i32);
    let class_name = if class_len > 0 {
        String::from_utf16_lossy(&class_buf[..class_len as usize])
    } else {
        String::new()
    };

    let title_len = GetWindowTextLengthW(hwnd);
    let window_name = if title_len > 0 {
        let cap = (title_len as usize).saturating_add(1).min(1024);
        let mut title_buf = vec![0u16; cap];
        let copied = GetWindowTextW(hwnd, title_buf.as_mut_ptr(), cap as i32);
        if copied > 0 {
            String::from_utf16_lossy(&title_buf[..copied as usize])
        } else {
            String::new()
        }
    } else {
        String::new()
    };

    let mut wrect = Rect::default();
    let window_rect = if GetWindowRect(hwnd, &mut wrect) != 0 {
        Some([wrect.left, wrect.top, wrect.right, wrect.bottom])
    } else {
        None
    };

    let mut crect = Rect::default();
    let (client_width, client_height) = if GetClientRect(hwnd, &mut crect) != 0 {
        (crect.right - crect.left, crect.bottom - crect.top)
    } else {
        (0, 0)
    };

    let primary_monitor = monitor_info_for_hwnd(hwnd).map(|(is_primary, _)| is_primary);

    DesktopWindowCandidate {
        handle: hwnd as usize as u64,
        class_name,
        window_name,
        visible: IsWindowVisible(hwnd) != 0,
        iconic: IsIconic(hwnd) != 0,
        cloaked: is_cloaked(hwnd),
        client_width,
        client_height,
        window_rect,
        primary_monitor,
        from_enum_windows: true,
    }
}

unsafe extern "system" fn enum_windows_cb(hwnd: *mut c_void, lparam: isize) -> i32 {
    enum_windows_cb_guarded(hwnd, lparam)
}

fn enum_windows_cb_guarded(hwnd: *mut c_void, lparam: isize) -> i32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
        enum_windows_cb_inner(hwnd, lparam)
    }))
    .unwrap_or(1)
}

unsafe fn enum_windows_cb_inner(hwnd: *mut c_void, lparam: isize) -> i32 {
    if hwnd.is_null() || lparam == 0 {
        return 1;
    }
    let out = &mut *(lparam as *mut Vec<DesktopWindowCandidate>);
    out.push(read_window_candidate(hwnd));
    1
}

unsafe extern "system" fn enum_monitors_cb(
    hmon: *mut c_void,
    _hdc: *mut c_void,
    _rect: *mut Rect,
    lparam: isize,
) -> i32 {
    enum_monitors_cb_guarded(hmon, lparam)
}

fn enum_monitors_cb_guarded(hmon: *mut c_void, lparam: isize) -> i32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
        enum_monitors_cb_inner(hmon, lparam)
    }))
    .unwrap_or(1)
}

unsafe fn enum_monitors_cb_inner(hmon: *mut c_void, lparam: isize) -> i32 {
    if hmon.is_null() || lparam == 0 {
        return 1;
    }
    let out = &mut *(lparam as *mut Vec<(bool, [i32; 4])>);
    let mut mi = MonitorInfo::default();
    if GetMonitorInfoW(hmon, &mut mi) != 0 {
        out.push((
            (mi.dw_flags & MONITORINFOF_PRIMARY) != 0,
            [
                mi.rc_monitor.left,
                mi.rc_monitor.top,
                mi.rc_monitor.right,
                mi.rc_monitor.bottom,
            ],
        ));
    }
    1
}

/// 使用原子化的 Win32 `EnumWindows` 枚举全部显示器上的顶层窗口（规避 GetTopWindow/GetNextWindow Z-order 断链）。
pub(super) fn enumerate_all_windows() -> Result<Vec<DesktopWindowCandidate>, String> {
    let _dpi_guard = PerMonitorDpiGuard::enter();
    let mut windows = Vec::with_capacity(256);
    let ok = unsafe {
        EnumWindows(
            enum_windows_cb,
            (&mut windows as *mut Vec<DesktopWindowCandidate>) as isize,
        )
    };
    if ok == 0 {
        return Err("Win32 EnumWindows failed".to_string());
    }
    Ok(windows)
}

/// 采集当前全部活跃显示器的物理坐标拓扑，用于双屏排障日志。
pub(super) fn describe_monitors() -> String {
    let _dpi_guard = PerMonitorDpiGuard::enter();
    let mut monitors: Vec<(bool, [i32; 4])> = Vec::new();
    unsafe {
        let _ = EnumDisplayMonitors(
            null_mut(),
            null(),
            enum_monitors_cb,
            (&mut monitors as *mut Vec<(bool, [i32; 4])>) as isize,
        );
    }
    if monitors.is_empty() {
        return "monitors=unknown".to_string();
    }
    let parts: Vec<String> = monitors
        .iter()
        .enumerate()
        .map(|(idx, (is_primary, r))| {
            let role = if *is_primary { "primary" } else { "secondary" };
            format!(
                "#{idx}({role}: {}x{} @ [{},{},{},{}])",
                r[2] - r[0],
                r[3] - r[1],
                r[0],
                r[1],
                r[2],
                r[3]
            )
        })
        .collect();
    format!("monitors({}): [{}]", monitors.len(), parts.join(", "))
}

/// 采集目标窗口句柄在多屏中的坐标与状态摘要。
pub(super) fn describe_hwnd(handle: u64) -> String {
    if handle == 0 {
        return "hwnd=0x0(null)".to_string();
    }
    let _dpi_guard = PerMonitorDpiGuard::enter();
    let hwnd = handle as usize as *mut c_void;
    unsafe {
        if IsWindow(hwnd) == 0 {
            return format!("hwnd=0x{handle:X}(invalid)");
        }
        let c = read_window_candidate(hwnd);
        let mon_desc = match monitor_info_for_hwnd(hwnd) {
            Some((is_primary, mr)) => {
                let role = if is_primary { "primary" } else { "secondary" };
                format!("{role}[{},{},{},{}]", mr.left, mr.top, mr.right, mr.bottom)
            }
            None => "unknown".to_string(),
        };
        format!(
                "hwnd=0x{handle:X} class={:?} title={:?} visible={} iconic={} cloaked={} client={}x{} rect={:?} monitor={}",
                c.class_name,
                c.window_name,
                c.visible,
                c.iconic,
                c.cloaked,
                c.client_width,
                c.client_height,
                c.window_rect,
                mon_desc
            )
    }
}

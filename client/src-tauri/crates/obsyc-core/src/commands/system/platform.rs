use super::*;

/// 获取宿主机架构（macOS 上优先识别真实硬件架构，避免 Rosetta 误判）
fn detect_host_arch() -> String {
    #[cfg(target_os = "macos")]
    {
        use std::ffi::CString;
        use std::ptr;

        // SAFETY: The CString and integer output remain live and size matches the output storage.
        unsafe {
            let name = CString::new("hw.optional.arm64").expect("valid sysctl name");
            let mut value: libc::c_int = 0;
            let mut size = std::mem::size_of::<libc::c_int>() as libc::size_t;

            if libc::sysctlbyname(
                name.as_ptr(),
                &mut value as *mut _ as *mut libc::c_void,
                &mut size,
                ptr::null_mut(),
                0,
            ) == 0
            {
                return if value == 1 {
                    "arm64".to_string()
                } else {
                    "x86_64".to_string()
                };
            }
        }
    }

    std::env::consts::ARCH.to_string()
}

/// 检查当前进程是否以管理员权限运行
pub fn is_elevated() -> bool {
    #[cfg(windows)]
    {
        use winsafe::co::{TOKEN, TOKEN_INFORMATION_CLASS};
        use winsafe::{TokenInfo, HPROCESS};

        if let Ok(token_handle) = HPROCESS::GetCurrentProcess().OpenProcessToken(TOKEN::QUERY) {
            let result = token_handle.GetTokenInformation(TOKEN_INFORMATION_CLASS::Elevation);
            if let Ok(TokenInfo::Elevation(elevation)) = result {
                elevation.TokenIsElevated()
            } else {
                false
            }
        } else {
            false
        }
    }

    #[cfg(not(windows))]
    {
        // 非 Windows 平台：检查是否为 root
        // SAFETY: geteuid takes no arguments and has no caller preconditions.
        unsafe { libc::geteuid() == 0 }
    }
}

/// 将 `WTSINFOEX_LEVEL1_W.SessionFlags` 映射为是否锁屏；未知值返回 `None` 以改用兜底检测。
#[cfg(windows)]
fn locked_from_session_flags(flags: i32) -> Option<bool> {
    use windows::Win32::System::RemoteDesktop::{WTS_SESSIONSTATE_LOCK, WTS_SESSIONSTATE_UNLOCK};

    match flags as u32 {
        WTS_SESSIONSTATE_LOCK => Some(true),
        WTS_SESSIONSTATE_UNLOCK => Some(false),
        _ => None,
    }
}

/// 通过本地会话管理器读取当前会话的锁屏状态。
///
/// 在 OK-Manager 等隔离/子会话中，`OpenInputDesktop` 可能失败，但会话本身并未锁屏；
/// `WTSSessionInfoEx` 的 `SessionFlags` 直接反映会话的锁定状态，不依赖输入桌面句柄。
#[cfg(windows)]
fn query_local_session_locked() -> Option<bool> {
    use windows::Win32::System::RemoteDesktop::{
        WTSFreeMemory, WTSQuerySessionInformationW, WTSINFOEXW, WTSSessionInfoEx,
        WTS_CURRENT_SESSION,
    };

    let mut buffer = windows::core::PWSTR::null();
    let mut bytes_returned = 0u32;
    // SAFETY: 输出指针都指向本栈帧内有效变量；成功后 buffer 由系统分配，长度由 bytes_returned 给出。
    let ok = unsafe {
        WTSQuerySessionInformationW(
            None,
            WTS_CURRENT_SESSION,
            WTSSessionInfoEx,
            &mut buffer,
            &mut bytes_returned,
        )
    }
    .is_ok();
    let result = if ok
        && !buffer.0.is_null()
        && bytes_returned as usize >= std::mem::size_of::<WTSINFOEXW>()
    {
        // SAFETY: 缓冲区长度已核对；WTSINFOEXW 为仅含基础数据的 C 结构。
        let info = unsafe { (buffer.0 as *const WTSINFOEXW).read_unaligned() };
        if info.Level == 1 {
            // SAFETY: Level == 1 时 Data 中的有效成员为 WTSInfoExLevel1。
            let flags = unsafe { info.Data.WTSInfoExLevel1.SessionFlags };
            locked_from_session_flags(flags)
        } else {
            None
        }
    } else {
        None
    };
    if ok && !buffer.0.is_null() {
        // SAFETY: buffer 来自 WTSQuerySessionInformationW，只能由 WTSFreeMemory 释放。
        unsafe { WTSFreeMemory(buffer.0 as *mut core::ffi::c_void) };
    }
    result
}

/// 检查当前 Windows 工作站是否处于锁屏状态（仅 Windows 生效，其他平台恒为 false）
///
/// 优先查询本地会话管理器的会话锁屏状态，避免在隔离/子会话中
/// `OpenInputDesktop` 失败导致误判；查询不可用时回退到输入桌面检测。
pub fn is_workstation_locked() -> bool {
    #[cfg(windows)]
    {
        if let Some(locked) = query_local_session_locked() {
            return locked;
        }

        use winsafe::co::DESKTOP_RIGHTS;
        use winsafe::HDESK;

        HDESK::OpenInputDesktop(None, false, DESKTOP_RIGHTS::READOBJECTS).is_err()
    }

    #[cfg(not(windows))]
    {
        false
    }
}

/// 获取系统架构
pub fn get_arch() -> String {
    detect_host_arch()
}

/// 获取操作系统类型
pub fn get_os() -> String {
    std::env::consts::OS.to_string()
}

/// 获取系统信息（无 Tauri 依赖，由调用方传入宿主运行时版本标识）
pub fn get_system_info_with_runtime(tauri_version: String) -> SystemInfo {
    // 获取操作系统名称
    let os = std::env::consts::OS.to_string();

    // 获取操作系统版本
    let info = os_info::get();
    let os_version = format!("{} {}", info.os_type(), info.version());

    // 获取系统架构
    let arch = detect_host_arch();

    SystemInfo {
        os,
        os_version,
        arch,
        tauri_version,
    }
}

/// 获取系统信息（无 Tauri 依赖，使用 `utils::runtime_version()` 作为运行时版本标识）
pub fn get_system_info_core() -> SystemInfo {
    get_system_info_with_runtime(obsyc_platform::runtime_version())
}

/// 获取当前使用的 WebView2 目录
pub fn get_webview2_dir() -> WebView2DirInfo {
    if let Ok(folder) = std::env::var("WEBVIEW2_BROWSER_EXECUTABLE_FOLDER") {
        WebView2DirInfo {
            path: folder,
            system: false,
        }
    } else {
        // 没有设置自定义目录，使用系统 WebView2
        WebView2DirInfo {
            path: String::new(),
            system: true,
        }
    }
}

#[cfg(windows)]
// SAFETY: This declaration matches the Win32 SHORT WINAPI GetAsyncKeyState(int) ABI.
unsafe extern "system" {
    fn GetAsyncKeyState(vkey: i32) -> i16;
}

#[cfg(windows)]
pub(super) fn mouse_key_down(vk: i32) -> bool {
    // SAFETY: GetAsyncKeyState accepts an integer virtual key and retains no references.
    unsafe { (GetAsyncKeyState(vk) as u16) & 0x8000 != 0 }
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;

    #[test]
    fn session_flags_distinguish_lock_from_unknown() {
        assert_eq!(locked_from_session_flags(0), Some(true));
        assert_eq!(locked_from_session_flags(1), Some(false));
        assert_eq!(locked_from_session_flags(-1), None);
        assert_eq!(locked_from_session_flags(2), None);
    }
}

//! Native operations shared by discovery and controller creation.
#[cfg(target_os = "macos")]
use libc::sysctlbyname;
#[cfg(target_os = "macos")]
use log::warn;
use obsyc_framework::common::LinuxControllerConfig;
#[cfg(any(target_os = "macos", target_os = "linux"))]
use obsyc_framework::obsyc_version;
#[cfg(target_os = "macos")]
use obsyc_framework::toolkit::MacOSPermission;
use obsyc_framework::{
    controller::Controller,
    toolkit::{DesktopWindow, GamescopeInstance, PortalHelper, Toolkit},
};
#[cfg(any(target_os = "macos", target_os = "linux", test))]
use semver::Version;
use std::panic::catch_unwind;
use std::panic::AssertUnwindSafe;
use std::sync::Arc;
#[cfg(target_os = "macos")]
use std::{io::Error as IoError, panic::UnwindSafe, ptr::null_mut, str::from_utf8};
#[cfg(target_os = "macos")]
use MacOSPermission::{Accessibility, ScreenCapture};

use super::types::ObsycState;

/// Linux 控制器所需的最小 ObsycFramework 版本（libei 输入 / gamescope 发现 / Portal 辅助）
#[cfg(any(target_os = "linux", test))]
const MIN_LINUX_OBSYCFW_VERSION: &str = "5.13.0-beta.3";

#[cfg(target_os = "macos")]
const MIN_MACOS_OBSYCFW_VERSION: &str = "5.10.0-beta.1";

#[cfg(target_os = "macos")]
const MIN_MACOS_VERSION_MAJOR: u64 = 14;

#[cfg(target_os = "macos")]
pub(super) fn macos_window_id(handle: u64) -> Result<u32, String> {
    u32::try_from(handle)
        .map_err(|_| format!("Invalid macOS window handle '{handle}': value exceeds u32::MAX"))
}

#[cfg(target_os = "macos")]
fn macos_system_version_supported(current: &str) -> Result<bool, String> {
    let normalized = current.trim();
    if normalized.is_empty() {
        return Err("macOS version is empty".to_string());
    }

    let mut components = normalized.split('.');
    let major_component = components
        .next()
        .ok_or_else(|| format!("macOS version has no components: '{normalized}'"))?;
    let major: u64 = major_component.parse().map_err(|e| {
        format!("invalid macOS major version '{major_component}' in '{normalized}': {e}")
    })?;

    for component in components {
        if component.is_empty() {
            return Err(format!("empty macOS version component in '{normalized}'"));
        }
        let _: u64 = component.parse().map_err(|e| {
            format!("invalid macOS version component '{component}' in '{normalized}': {e}")
        })?;
    }

    Ok(major >= MIN_MACOS_VERSION_MAJOR)
}

#[cfg(target_os = "macos")]
fn current_macos_system_version() -> Result<String, String> {
    const OS_PRODUCT_VERSION: &[u8] = b"kern.osproductversion\0";
    let mut buffer = [0_u8; 32];
    let mut size = buffer.len();

    // SAFETY: OS_PRODUCT_VERSION is NUL-terminated, buffer is valid for `size` bytes,
    // and this is a read-only sysctl call with no new value supplied.
    let result = unsafe {
        sysctlbyname(
            OS_PRODUCT_VERSION.as_ptr().cast(),
            buffer.as_mut_ptr().cast(),
            &mut size,
            null_mut(),
            0,
        )
    };
    if result != 0 {
        return Err(IoError::last_os_error().to_string());
    }
    if size == 0 || size > buffer.len() {
        return Err(format!("invalid kern.osproductversion size: {size}"));
    }

    let end = buffer[..size]
        .iter()
        .position(|byte| *byte == 0)
        .unwrap_or(size);
    if end == 0 {
        return Err("kern.osproductversion returned an empty value".to_string());
    }

    from_utf8(&buffer[..end])
        .map(str::to_owned)
        .map_err(|e| format!("invalid kern.osproductversion value: {e}"))
}

#[cfg(target_os = "macos")]
fn ensure_macos_system_version() -> Result<(), String> {
    let current = current_macos_system_version().map_err(|e| {
        format!(
            "MACOS_VERSION_REQUIRED: current=unknown, minimum={MIN_MACOS_VERSION_MAJOR}.0, error={e}"
        )
    })?;

    match macos_system_version_supported(&current) {
        Ok(true) => Ok(()),
        Ok(false) => Err(format!(
            "MACOS_VERSION_REQUIRED: current={current}, minimum={MIN_MACOS_VERSION_MAJOR}.0"
        )),
        Err(e) => {
            warn!("Failed to parse macOS system version '{current}': {e}");
            Err(format!(
                "MACOS_VERSION_DETECTION_FAILED: current={current}, error={e}"
            ))
        }
    }
}

#[cfg(target_os = "macos")]
fn macos_obsycfw_version_supported(current: &str) -> bool {
    let Ok(current) = Version::parse(current.trim().trim_start_matches('v')) else {
        return false;
    };
    let Ok(minimum) = Version::parse(MIN_MACOS_OBSYCFW_VERSION) else {
        return false;
    };

    current >= minimum
}

#[cfg(target_os = "macos")]
fn catch_macos_obsycfw_ffi<T>(api: &str, call: impl FnOnce() -> T + UnwindSafe) -> Result<T, String> {
    catch_unwind(call).map_err(|_| {
        format!(
            "MACOS_OBSYCFW_VERSION_REQUIRED: {api} unavailable, minimum=v{MIN_MACOS_OBSYCFW_VERSION}"
        )
    })
}

#[cfg(target_os = "macos")]
fn ensure_macos_obsycfw_version() -> Result<(), String> {
    let current = catch_macos_obsycfw_ffi("ObsycVersion", || obsyc_version().to_string())?;

    if macos_obsycfw_version_supported(&current) {
        Ok(())
    } else {
        Err(format!(
            "MACOS_OBSYCFW_VERSION_REQUIRED: current={current}, minimum=v{MIN_MACOS_OBSYCFW_VERSION}"
        ))
    }
}

#[cfg(any(target_os = "linux", test))]
fn linux_obsycfw_version_supported(current: &str) -> bool {
    let Ok(current) = Version::parse(current.trim().trim_start_matches('v')) else {
        return false;
    };
    let Ok(minimum) = Version::parse(MIN_LINUX_OBSYCFW_VERSION) else {
        return false;
    };

    current >= minimum
}

#[cfg(target_os = "linux")]
fn ensure_linux_obsycfw_version() -> Result<(), String> {
    let current = obsyc_version().to_string();
    if linux_obsycfw_version_supported(&current) {
        Ok(())
    } else {
        Err(format!(
            "LINUX_OBSYCFW_VERSION_REQUIRED: current={current}, minimum=v{MIN_LINUX_OBSYCFW_VERSION}"
        ))
    }
}

#[cfg(not(target_os = "linux"))]
fn ensure_linux_obsycfw_version() -> Result<(), String> {
    Ok(())
}

/// `CompositeLibrary` 对 `libObsycToolkit` 是静默可选加载；缺库时直接调用 FFI shim 会 panic。
/// 这里统一转成可读错误，避免整个客户端进程被终止。
fn catch_toolkit_ffi<T>(api: &str, call: impl FnOnce() -> T) -> Result<T, String> {
    catch_unwind(AssertUnwindSafe(call)).map_err(|_| {
        format!("{api} 调用失败：ObsycFramework 工具库不可用（缺少 libObsycToolkit 或其依赖库）。")
    })
}

#[cfg(target_os = "macos")]
fn check_macos_permission(
    permission: MacOSPermission,
    name: &str,
    action: &str,
) -> Result<bool, String> {
    catch_macos_obsycfw_ffi("ObsycToolkitMacOSCheckPermission", || {
        Toolkit::macos_check_permission(permission)
    })?
    .map_err(|e| format!("MACOS_PERMISSIONS_REQUIRED: failed to {action} {name}: {e}"))
}

#[cfg(target_os = "macos")]
fn ensure_macos_requirements(require_accessibility: bool) -> Result<(), String> {
    ensure_macos_system_version()?;
    ensure_macos_obsycfw_version()?;

    let permissions = [
        (ScreenCapture, "ScreenCapture", true),
        (Accessibility, "Accessibility", require_accessibility),
    ];
    let mut missing = Vec::new();

    for (permission, name, required) in permissions {
        if !required {
            continue;
        }

        let granted = check_macos_permission(permission, name, "check")?;

        if granted {
            continue;
        }

        let request_error = catch_macos_obsycfw_ffi("ObsycToolkitMacOSRequestPermission", || {
            Toolkit::macos_request_permission(permission)
        })
        .and_then(|result| result.map_err(|e| e.to_string()))
        .err();
        if let Some(e) = &request_error {
            warn!("Failed to request macOS {name} permission: {e}");
        }

        let granted = check_macos_permission(permission, name, "recheck")?;
        if !granted {
            if let Some(e) = request_error {
                if e.starts_with("MACOS_OBSYCFW_VERSION_REQUIRED") {
                    return Err(e);
                }
            }
            missing.push(name);
        }
    }

    if missing.is_empty() {
        Ok(())
    } else {
        Err(format!("MACOS_PERMISSIONS_REQUIRED: {}", missing.join(",")))
    }
}

#[derive(serde::Serialize)]
pub struct MacOSPermissions {
    screen_capture: bool,
    accessibility: bool,
}

#[derive(Clone, Copy, serde::Deserialize)]
pub enum MacOSPermissionSettings {
    ScreenCapture,
    Accessibility,
}

pub fn get_macos_permissions(state: &ObsycState) -> Result<MacOSPermissions, String> {
    #[cfg(target_os = "macos")]
    {
        state.library.ensure_loaded()?;
        ensure_macos_system_version()?;
        ensure_macos_obsycfw_version()?;
        Ok(MacOSPermissions {
            screen_capture: check_macos_permission(
                ScreenCapture,
                "ScreenCapture",
                "check",
            )?,
            accessibility: check_macos_permission(
                Accessibility,
                "Accessibility",
                "check",
            )?,
        })
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = state;
        Err("MACOS_UNSUPPORTED_PLATFORM".to_string())
    }
}

pub fn request_macos_permissions_sync(
    state: &ObsycState,
    settings: Option<MacOSPermissionSettings>,
) -> Result<MacOSPermissions, String> {
    #[cfg(target_os = "macos")]
    {
        // Register both permissions before directing the user to System Settings.
        get_macos_permissions(state)?;
        for (permission, name) in [
            (Accessibility, "Accessibility"),
            (ScreenCapture, "ScreenCapture"),
        ] {
            if !check_macos_permission(permission, name, "check")? {
                catch_macos_obsycfw_ffi("ObsycToolkitMacOSRequestPermission", || {
                    Toolkit::macos_request_permission(permission)
                })?
                .map_err(|e| e.to_string())?;
            }
        }
        // Request returning false means pending/denied, never a grant.
        let permissions = get_macos_permissions(state)?;
        let target = settings.or(if !permissions.screen_capture {
            Some(MacOSPermissionSettings::ScreenCapture)
        } else if !permissions.accessibility {
            Some(MacOSPermissionSettings::Accessibility)
        } else {
            None
        });
        if let Some(target) = target {
            let permission = match target {
                MacOSPermissionSettings::ScreenCapture => ScreenCapture,
                MacOSPermissionSettings::Accessibility => Accessibility,
            };
            let opened =
                catch_macos_obsycfw_ffi("ObsycToolkitMacOSRevealPermissionSettings", || {
                    Toolkit::macos_reveal_permission_settings(permission)
                })?
                .map_err(|e| e.to_string())?;
            if !opened {
                return Err("Could not open macOS permission settings".to_string());
            }
        }
        Ok(permissions)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (state, settings);
        Err("MACOS_UNSUPPORTED_PLATFORM".to_string())
    }
}

pub async fn request_macos_permissions(
    state: Arc<ObsycState>,
    settings: Option<MacOSPermissionSettings>,
) -> Result<MacOSPermissions, String> {
    tokio::task::spawn_blocking(move || request_macos_permissions_sync(&state, settings))
        .await
        .map_err(|e| e.to_string())?
}

pub(super) fn create_macos_controller(
    handle: u64,
    screencap_method: u64,
    input_method: u64,
) -> Result<Controller, String> {
    #[cfg(target_os = "macos")]
    {
        let window_id = macos_window_id(handle)?;
        ensure_macos_requirements(input_method != 0)?;
        catch_macos_obsycfw_ffi("ObsycMacOSControllerCreate", || {
            Controller::new_macos(window_id, screencap_method, input_method)
        })?
        .map_err(|e| e.to_string())
    }

    #[cfg(not(target_os = "macos"))]
    {
        let _ = (handle, screencap_method, input_method);
        Err("MACOS_UNSUPPORTED_PLATFORM".to_string())
    }
}

fn desktop_windows() -> Result<Vec<DesktopWindow>, String> {
    #[cfg(target_os = "macos")]
    {
        ensure_macos_requirements(false)?;
        catch_macos_obsycfw_ffi(
            "ObsycToolkitDesktopWindowFindAll",
            Toolkit::find_desktop_windows,
        )?
        .map_err(|e| e.to_string())
    }

    #[cfg(not(target_os = "macos"))]
    catch_toolkit_ffi("ObsycToolkitDesktopWindowList", Toolkit::find_desktop_windows)?
        .map_err(|e| e.to_string())
}

pub(super) fn wlroots_sockets() -> Result<Vec<String>, String> {
    // Linux 平台上，Toolkit::find_desktop_windows 返回项中的 window_name
    // 即为可用的 wayland socket 名称。
    let windows = catch_toolkit_ffi("ObsycToolkitDesktopWindowList", Toolkit::find_desktop_windows)
        .and_then(|result| result.map_err(|e| e.to_string()))?;

    let mut result_sockets = Vec::new();
    for w in windows {
        let socket = w.window_name.trim();
        if !socket.is_empty() {
            result_sockets.push(socket.to_string());
        }
    }

    Ok(result_sockets)
}

/// Portal and gamescope APIs are only available on supported framework versions.
pub(super) struct LinuxToolkit(());
impl LinuxToolkit {
    pub(super) fn load() -> Result<Self, String> {
        ensure_linux_obsycfw_version()?;
        Ok(Self(()))
    }

    pub(super) fn portal(&self) -> Result<PortalHelper, String> {
        catch_toolkit_ffi("ObsycToolkitPortalHelperCreate", PortalHelper::new)?
            .map_err(|e| e.to_string())
    }

    pub(super) fn controller(&self, config: &LinuxControllerConfig) -> Result<Controller, String> {
        Controller::new_linux(config).map_err(|e| e.to_string())
    }

    pub(super) fn gamescope_instances(&self) -> Result<Vec<GamescopeInstance>, String> {
        catch_toolkit_ffi(
            "ObsycToolkitFindGamescopeInstances",
            Toolkit::find_gamescope_instances,
        )?
        .map_err(|e| e.to_string())
    }
}
mod windows;
#[cfg(windows)]
pub(super) use windows::{describe_target, first_desktop_window};
pub use windows::Win32Window;
pub(super) use windows::{diagnose_windows, find_windows};
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn toolkit_panics_become_readable_errors() {
        let result: Result<(), String> =
            catch_toolkit_ffi("ObsycToolkitDesktopWindowList", || panic!("boom"));
        let error = result.unwrap_err();
        assert!(error.contains("ObsycToolkitDesktopWindowList"));
        assert!(error.contains("libObsycToolkit"));
        assert_eq!(catch_toolkit_ffi("ok", || 7), Ok(7));
    }

    #[test]
    fn linux_version_gate_accepts_supported_and_rejects_old() {
        assert!(linux_obsycfw_version_supported("5.14.2"));
        assert!(linux_obsycfw_version_supported("v5.13.0-beta.3"));
        assert!(!linux_obsycfw_version_supported("5.12.1"));
        assert!(!linux_obsycfw_version_supported("garbage"));
    }
}

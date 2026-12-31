//! Device discovery and configuration utilities.

use serde::{Deserialize, Serialize};

use crate::{ObsycError, ObsycResult, common, sys};
use std::ffi::{CStr, CString};
use std::path::{Path, PathBuf};
use std::sync::Once;

/// Information about a connected ADB device.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdbDevice {
    /// Device display name.
    pub name: String,
    /// Path to the ADB executable.
    pub adb_path: PathBuf,
    /// Device address (e.g., "127.0.0.1:5555").
    pub address: String,
    /// Supported screencap methods (bitflags).
    pub screencap_methods: u64,
    /// Supported input methods (bitflags).
    pub input_methods: u64,
    /// Device configuration as JSON.
    pub config: serde_json::Value,
}

/// Information about a desktop window (Win32).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DesktopWindow {
    /// Window handle (HWND).
    pub hwnd: usize,
    /// Window class name.
    pub class_name: String,
    /// Window title.
    pub window_name: String,
}

/// A gamescope instance discovered from the session.
///
/// Combines the display number, PipeWire capture node and libei (EIS) socket of
/// a single gamescope instance into one model.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GamescopeInstance {
    /// Display number (`n` in `gamescope-<n>`).
    pub display_no: u32,
    /// PipeWire node ID. Usable as `pw_node_id` in
    /// [`crate::common::LinuxControllerConfig`]. `0` means no capture node.
    pub pipewire_node_id: u32,
    /// EIS socket path. Usable as `eis_socket_path` in
    /// [`crate::common::LinuxControllerConfig`]. Empty when no EIS socket exists.
    pub eis_socket_path: String,
}

/// macOS system permission types used by toolkit helpers.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MacOSPermission {
    /// Screen recording / screen capture permission.
    ScreenCapture = sys::ObsycMacOSPermissionEnum_ObsycMacOSPermissionScreenCapture as i32,
    /// Accessibility permission for input simulation.
    Accessibility = sys::ObsycMacOSPermissionEnum_ObsycMacOSPermissionAccessibility as i32,
}

/// Toolkit utilities for device discovery and configuration.
pub struct Toolkit;

static AGENT_SERVER_INIT_OPTION_WARNING: Once = Once::new();

impl Toolkit {
    #[inline]
    fn unsupported(api: &str) -> ObsycError {
        ObsycError::UnsupportedInAgentServer(api.to_string())
    }

    fn maybe_warn_init_option_in_agent_server() {
        if std::env::var_os("OBSYC_RUST_WARN_AGENTSERVER_TOOLKIT_INIT").is_none() {
            return;
        }

        AGENT_SERVER_INIT_OPTION_WARNING.call_once(|| {
            eprintln!(
                "Warning: Toolkit::init_option is deprecated in AgentServer; only log_dir is applied."
            );
        });
    }

    /// Initialize OBSYC framework options.
    ///
    /// # Arguments
    /// * `user_path` - Path to user data directory
    /// * `default_config` - Default configuration JSON string
    pub fn init_option(user_path: &str, default_config: &str) -> ObsycResult<()> {
        if crate::is_agent_server_context() {
            let _ = default_config;
            Self::maybe_warn_init_option_in_agent_server();
            let log_dir = Path::new(user_path).join("debug");
            return crate::configure_logging(log_dir.to_string_lossy().as_ref());
        }

        let c_path = CString::new(user_path)?;
        let c_config = CString::new(default_config)?;
        let ret = unsafe { sys::ObsycToolkitConfigInitOption(c_path.as_ptr(), c_config.as_ptr()) };
        common::check_bool(ret)
    }

    /// Find connected ADB devices.
    ///
    /// Scans for all known Android emulators and connected ADB devices.
    ///
    /// # Returns
    /// List of discovered ADB devices with their configurations.
    pub fn find_adb_devices() -> ObsycResult<Vec<AdbDevice>> {
        if crate::is_agent_server_context() {
            return Err(Self::unsupported("Toolkit::find_adb_devices"));
        }
        Self::find_adb_devices_impl(None)
    }

    /// Find connected ADB devices using a specific ADB binary.
    ///
    /// # Arguments
    /// * `adb_path` - Path to the ADB binary to use for discovery
    ///
    /// # Returns
    /// List of discovered ADB devices with their configurations.
    pub fn find_adb_devices_with_adb(adb_path: &str) -> ObsycResult<Vec<AdbDevice>> {
        if crate::is_agent_server_context() {
            return Err(Self::unsupported("Toolkit::find_adb_devices_with_adb"));
        }
        Self::find_adb_devices_impl(Some(adb_path))
    }

    fn find_adb_devices_impl(specified_adb: Option<&str>) -> ObsycResult<Vec<AdbDevice>> {
        let list = unsafe { sys::ObsycToolkitAdbDeviceListCreate() };
        if list.is_null() {
            return Err(ObsycError::NullPointer);
        }

        let _guard = AdbDeviceListGuard(list);

        unsafe {
            let ret = if let Some(adb_path) = specified_adb {
                let c_path = CString::new(adb_path)?;
                sys::ObsycToolkitAdbDeviceFindSpecified(c_path.as_ptr(), list)
            } else {
                sys::ObsycToolkitAdbDeviceFind(list)
            };
            common::check_bool(ret)?;

            let count = sys::ObsycToolkitAdbDeviceListSize(list);
            let mut devices = Vec::with_capacity(count as usize);

            for i in 0..count {
                let device_ptr = sys::ObsycToolkitAdbDeviceListAt(list, i);
                if device_ptr.is_null() {
                    continue;
                }

                let name = CStr::from_ptr(sys::ObsycToolkitAdbDeviceGetName(device_ptr))
                    .to_string_lossy()
                    .into_owned();

                let adb_path_str = CStr::from_ptr(sys::ObsycToolkitAdbDeviceGetAdbPath(device_ptr))
                    .to_string_lossy()
                    .into_owned();

                let address = CStr::from_ptr(sys::ObsycToolkitAdbDeviceGetAddress(device_ptr))
                    .to_string_lossy()
                    .into_owned();

                let screencap_methods =
                    sys::ObsycToolkitAdbDeviceGetScreencapMethods(device_ptr) as u64;
                let input_methods = sys::ObsycToolkitAdbDeviceGetInputMethods(device_ptr) as u64;

                let config_str =
                    CStr::from_ptr(sys::ObsycToolkitAdbDeviceGetConfig(device_ptr)).to_string_lossy();
                let config = serde_json::from_str(&config_str).unwrap_or(serde_json::Value::Null);

                devices.push(AdbDevice {
                    name,
                    adb_path: PathBuf::from(adb_path_str),
                    address,
                    screencap_methods,
                    input_methods,
                    config,
                });
            }
            Ok(devices)
        }
    }

    /// Find all desktop windows (Win32 only).
    ///
    /// # Returns
    /// List of visible desktop windows.
    pub fn find_desktop_windows() -> ObsycResult<Vec<DesktopWindow>> {
        if crate::is_agent_server_context() {
            return Err(Self::unsupported("Toolkit::find_desktop_windows"));
        }

        let list = unsafe { sys::ObsycToolkitDesktopWindowListCreate() };
        if list.is_null() {
            return Err(ObsycError::NullPointer);
        }

        let _guard = DesktopWindowListGuard(list);

        unsafe {
            let ret = sys::ObsycToolkitDesktopWindowFindAll(list);
            common::check_bool(ret)?;

            let count = sys::ObsycToolkitDesktopWindowListSize(list);
            let mut windows = Vec::with_capacity(count as usize);

            for i in 0..count {
                let win_ptr = sys::ObsycToolkitDesktopWindowListAt(list, i);
                if win_ptr.is_null() {
                    continue;
                }

                let hwnd = sys::ObsycToolkitDesktopWindowGetHandle(win_ptr) as usize;

                let class_name = CStr::from_ptr(sys::ObsycToolkitDesktopWindowGetClassName(win_ptr))
                    .to_string_lossy()
                    .into_owned();

                let window_name =
                    CStr::from_ptr(sys::ObsycToolkitDesktopWindowGetWindowName(win_ptr))
                        .to_string_lossy()
                        .into_owned();

                windows.push(DesktopWindow {
                    hwnd,
                    class_name,
                    window_name,
                });
            }
            Ok(windows)
        }
    }

    /// Check whether the current process has the specified macOS permission.
    pub fn macos_check_permission(permission: MacOSPermission) -> ObsycResult<bool> {
        if crate::is_agent_server_context() {
            return Err(Self::unsupported("Toolkit::macos_check_permission"));
        }

        let ret =
            unsafe { sys::ObsycToolkitMacOSCheckPermission(permission as sys::ObsycMacOSPermission) };
        Ok(ret != 0)
    }

    /// Request the specified macOS permission from the system.
    ///
    /// A successful return means the request API call succeeded. It does not
    /// necessarily mean the user has already granted the permission.
    pub fn macos_request_permission(permission: MacOSPermission) -> ObsycResult<bool> {
        if crate::is_agent_server_context() {
            return Err(Self::unsupported("Toolkit::macos_request_permission"));
        }

        let ret =
            unsafe { sys::ObsycToolkitMacOSRequestPermission(permission as sys::ObsycMacOSPermission) };
        Ok(ret != 0)
    }

    /// Open the corresponding macOS settings page for the permission.
    pub fn macos_reveal_permission_settings(permission: MacOSPermission) -> ObsycResult<bool> {
        if crate::is_agent_server_context() {
            return Err(Self::unsupported(
                "Toolkit::macos_reveal_permission_settings",
            ));
        }

        let ret = unsafe {
            sys::ObsycToolkitMacOSRevealPermissionSettings(permission as sys::ObsycMacOSPermission)
        };
        Ok(ret != 0)
    }

    /// Find gamescope instances on the session.
    ///
    /// Each instance bundles a display number, a PipeWire capture node and an
    /// EIS socket. The `pipewire_node_id` / `eis_socket_path` can be passed to
    /// [`crate::common::LinuxControllerConfig`] to capture and control a
    /// gamescope window directly, without going through the ScreenCast portal.
    ///
    /// Returns an empty list when gamescope is not running, and on non-Linux
    /// platforms (where the underlying C API returns no instances).
    pub fn find_gamescope_instances() -> ObsycResult<Vec<GamescopeInstance>> {
        if crate::is_agent_server_context() {
            return Err(Self::unsupported("Toolkit::find_gamescope_instances"));
        }

        let list = unsafe { sys::ObsycToolkitGamescopeInstanceListCreate() };
        if list.is_null() {
            return Err(ObsycError::NullPointer);
        }

        let _guard = GamescopeInstanceListGuard(list);

        unsafe {
            common::check_bool(sys::ObsycToolkitGamescopeInstanceFindAll(list))?;

            let count = sys::ObsycToolkitGamescopeInstanceListSize(list);
            let mut instances = Vec::with_capacity(count as usize);

            for i in 0..count {
                let instance_ptr = sys::ObsycToolkitGamescopeInstanceListAt(list, i);
                if instance_ptr.is_null() {
                    continue;
                }

                let display_no = sys::ObsycToolkitGamescopeInstanceGetDisplayNo(instance_ptr);
                let pipewire_node_id =
                    sys::ObsycToolkitGamescopeInstanceGetPipeWireNodeId(instance_ptr);
                let eis_socket_path =
                    sys::ObsycToolkitGamescopeInstanceGetEisSocketPath(instance_ptr);
                if eis_socket_path.is_null() {
                    return Err(ObsycError::NullPointer);
                }
                let eis_socket_path = CStr::from_ptr(eis_socket_path)
                    .to_string_lossy()
                    .into_owned();

                instances.push(GamescopeInstance {
                    display_no,
                    pipewire_node_id,
                    eis_socket_path,
                });
            }
            Ok(instances)
        }
    }
}

struct AdbDeviceListGuard(*mut sys::ObsycToolkitAdbDeviceList);
impl Drop for AdbDeviceListGuard {
    fn drop(&mut self) {
        unsafe { sys::ObsycToolkitAdbDeviceListDestroy(self.0) }
    }
}

struct DesktopWindowListGuard(*mut sys::ObsycToolkitDesktopWindowList);
impl Drop for DesktopWindowListGuard {
    fn drop(&mut self) {
        unsafe { sys::ObsycToolkitDesktopWindowListDestroy(self.0) }
    }
}

struct GamescopeInstanceListGuard(*mut sys::ObsycToolkitGamescopeInstanceList);
impl Drop for GamescopeInstanceListGuard {
    fn drop(&mut self) {
        unsafe { sys::ObsycToolkitGamescopeInstanceListDestroy(self.0) }
    }
}

/// XDG Desktop Portal ScreenCast helper (Linux only).
///
/// Opens a ScreenCast portal session to obtain a PipeWire stream, whose FD and
/// node ID can be handed to [`crate::controller::Controller::new_linux`] via
/// [`crate::common::LinuxControllerConfig`]'s `pw_socket_fd` / `pw_node_id`.
///
/// On non-Linux platforms, [`PortalHelper::new`] returns
/// [`ObsycError::NullPointer`] because the underlying C API is unavailable there.
pub struct PortalHelper {
    handle: *mut sys::ObsycToolkitPortalHelper,
}

impl PortalHelper {
    /// Create a new portal helper.
    pub fn new() -> ObsycResult<Self> {
        let handle = unsafe { sys::ObsycToolkitPortalHelperCreate() };
        if handle.is_null() {
            return Err(ObsycError::NullPointer);
        }
        Ok(Self { handle })
    }

    /// Open the ScreenCast portal stream (create DBus session, select sources,
    /// and start the stream).
    pub fn open_stream(&self) -> ObsycResult<()> {
        common::check_bool(unsafe { sys::ObsycToolkitPortalHelperOpenStream(self.handle) })
    }

    /// Whether the portal session is persistent (i.e. can be restored later).
    pub fn get_persist(&self) -> bool {
        unsafe { sys::ObsycToolkitPortalHelperGetPersist(self.handle) != 0 }
    }

    /// Set whether the portal session should persist for later restoration.
    pub fn set_persist(&self, enable: bool) {
        unsafe { sys::ObsycToolkitPortalHelperSetPersist(self.handle, enable as sys::ObsycBool) };
    }

    /// The PipeWire socket FD, or `-1` if the stream has not been opened yet.
    pub fn get_pipewire_fd(&self) -> i32 {
        unsafe { sys::ObsycToolkitPortalHelperGetPipeWireFD(self.handle) }
    }

    /// The PipeWire node ID, or `0` if the stream has not been opened yet.
    pub fn get_pipewire_node_id(&self) -> u32 {
        unsafe { sys::ObsycToolkitPortalHelperGetPipeWireNodeID(self.handle) }
    }

    /// The restore token used to restore a persistent session.
    ///
    /// Returns an empty string when no token is available.
    pub fn get_restore_token(&self) -> String {
        let ptr = unsafe { sys::ObsycToolkitPortalHelperGetRestoreToken(self.handle) };
        if ptr.is_null() {
            return String::new();
        }
        unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned()
    }

    /// Set the restore token to restore a previous portal session.
    pub fn set_restore_token(&self, token: &str) -> ObsycResult<()> {
        let c_token = CString::new(token)?;
        unsafe { sys::ObsycToolkitPortalHelperSetRestoreToken(self.handle, c_token.as_ptr()) };
        Ok(())
    }
}

impl Drop for PortalHelper {
    fn drop(&mut self) {
        unsafe { sys::ObsycToolkitPortalHelperDestroy(self.handle) };
    }
}

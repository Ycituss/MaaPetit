//! Device controller for input, screen capture, and app management.

use crate::{ObsycError, ObsycResult, common, sys};
use serde::Serialize;
use std::collections::HashMap;
use std::ffi::CString;
use std::os::raw::c_void;
#[cfg(feature = "dynamic")]
use std::panic::AssertUnwindSafe;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

/// Device controller interface.
///
/// Handles interaction with the target device, including:
/// - Input events (click, swipe, key press)
/// - Screen capture
/// - App management (start/stop)
/// - Connection management
///
/// See also: [`AdbControllerBuilder`] for advanced ADB configuration.
#[derive(Clone)]
pub struct Controller {
    inner: Arc<ControllerInner>,
}

struct ControllerInner {
    handle: NonNull<sys::ObsycController>,
    owns_handle: bool,
    _retained_handles: Vec<Arc<ControllerInner>>,
    callbacks: Mutex<HashMap<sys::ObsycSinkId, usize>>,
    event_sinks: Mutex<HashMap<sys::ObsycSinkId, usize>>,
}

unsafe impl Send for ControllerInner {}
unsafe impl Sync for ControllerInner {}

// Controller is Send/Sync because it holds Arc<ControllerInner> which is Send/Sync
unsafe impl Send for Controller {}
unsafe impl Sync for Controller {}

impl std::fmt::Debug for Controller {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Controller")
            .field("handle", &self.inner.handle)
            .finish()
    }
}

impl Controller {
    /// Create a new ADB controller for Android device control.
    ///
    /// # Arguments
    /// * `adb_path` - Path to the ADB executable
    /// * `address` - Device address (e.g., "127.0.0.1:5555" or "emulator-5554")
    /// * `config` - JSON configuration string for advanced options
    /// * `agent_path` - Path to ObsycAgent binary; pass `""` to use current directory (may return `Err` if resolution fails).
    #[cfg(feature = "adb")]
    pub fn new_adb(
        adb_path: &str,
        address: &str,
        config: &str,
        agent_path: &str,
    ) -> ObsycResult<Self> {
        Self::create_adb(
            adb_path,
            address,
            sys::ObsycAdbScreencapMethod_Default as sys::ObsycAdbScreencapMethod,
            sys::ObsycAdbInputMethod_Default as sys::ObsycAdbInputMethod,
            config,
            agent_path,
        )
    }

    /// Resolves to the current directory if the string is empty; otherwise, uses it as-is. Returns Err if parsing fails.
    #[cfg(feature = "adb")]
    fn resolve_agent_path(agent_path: &str) -> ObsycResult<String> {
        if !agent_path.is_empty() {
            return Ok(agent_path.to_string());
        }
        let cur = std::env::current_dir().map_err(|e| {
            ObsycError::InvalidArgument(format!("agent_path empty and current_dir failed: {}", e))
        })?;
        let s = cur.to_str().ok_or_else(|| {
            ObsycError::InvalidArgument(
                "agent_path empty and current directory is not valid UTF-8".to_string(),
            )
        })?;
        Ok(s.to_string())
    }

    #[cfg(feature = "adb")]
    pub(crate) fn create_adb(
        adb_path: &str,
        address: &str,
        screencap_method: sys::ObsycAdbScreencapMethod,
        input_method: sys::ObsycAdbInputMethod,
        config: &str,
        agent_path: &str,
    ) -> ObsycResult<Self> {
        let path = Self::resolve_agent_path(agent_path)?;
        let c_adb = CString::new(adb_path)?;
        let c_addr = CString::new(address)?;
        let c_cfg = CString::new(config)?;
        let c_agent = CString::new(path.as_str())?;

        let handle = unsafe {
            sys::ObsycAdbControllerCreate(
                c_adb.as_ptr(),
                c_addr.as_ptr(),
                screencap_method,
                input_method,
                c_cfg.as_ptr(),
                c_agent.as_ptr(),
            )
        };

        if let Some(ptr) = NonNull::new(handle) {
            Ok(Self::new_owned(ptr))
        } else {
            Err(ObsycError::FrameworkError(-1))
        }
    }

    /// Create a new Win32 controller for Windows window control.
    #[cfg(feature = "win32")]
    pub fn new_win32(
        hwnd: *mut c_void,
        screencap_method: sys::ObsycWin32ScreencapMethod,
        mouse_method: sys::ObsycWin32InputMethod,
        keyboard_method: sys::ObsycWin32InputMethod,
    ) -> ObsycResult<Self> {
        let handle = unsafe {
            sys::ObsycWin32ControllerCreate(hwnd, screencap_method, mouse_method, keyboard_method)
        };

        Self::from_handle(handle)
    }

    /// Create a new macOS controller for native macOS window control.
    ///
    /// # Arguments
    /// * `window_id` - Target `CGWindowID` (use `0` for desktop)
    /// * `screencap_method` - macOS screenshot method
    /// * `input_method` - macOS input method
    pub fn new_macos(
        window_id: u32,
        screencap_method: sys::ObsycMacOSScreencapMethod,
        input_method: sys::ObsycMacOSInputMethod,
    ) -> ObsycResult<Self> {
        let handle =
            unsafe { sys::ObsycMacOSControllerCreate(window_id, screencap_method, input_method) };

        Self::from_handle(handle)
    }

    /// Create a new Android native controller.
    ///
    /// The config is serialized to JSON and passed to
    /// `ObsycAndroidNativeControllerCreate`. You can pass either a
    /// [`common::AndroidNativeControllerConfig`] value or any other serializable
    /// type that matches the expected JSON schema.
    pub fn new_android_native<T: Serialize>(config: &T) -> ObsycResult<Self> {
        let config_json = serde_json::to_string(config).map_err(|e| {
            ObsycError::InvalidConfig(format!(
                "Failed to serialize Android native controller config: {}",
                e
            ))
        })?;
        let c_config = CString::new(config_json)?;

        #[cfg(feature = "dynamic")]
        let handle = std::panic::catch_unwind(AssertUnwindSafe(|| unsafe {
            sys::ObsycAndroidNativeControllerCreate(c_config.as_ptr())
        }))
        .map_err(|_| {
            ObsycError::InvalidArgument(
                "Android native controller is not available in this ObsycFramework build".to_string(),
            )
        })?;

        #[cfg(not(feature = "dynamic"))]
        let handle = unsafe { sys::ObsycAndroidNativeControllerCreate(c_config.as_ptr()) };

        Self::from_handle(handle)
    }

    /// Create a new PlayCover controller for iOS app control on macOS.

    pub fn new_playcover(address: &str, uuid: &str) -> ObsycResult<Self> {
        let c_addr = CString::new(address)?;
        let c_uuid = CString::new(uuid)?;
        let handle = unsafe { sys::ObsycPlayCoverControllerCreate(c_addr.as_ptr(), c_uuid.as_ptr()) };

        Self::from_handle(handle)
    }

    /// Create a new controller for native Linux applications.
    ///
    /// The config is serialized to JSON and passed to `ObsycLinuxControllerCreate`.
    /// You can pass either a [`common::LinuxControllerConfig`] value or any other
    /// serializable type that matches the expected JSON schema.
    ///
    /// The underlying controller is only available on Linux.
    pub fn new_linux<T: Serialize>(config: &T) -> ObsycResult<Self> {
        let config_json = serde_json::to_string(config).map_err(|e| {
            ObsycError::InvalidConfig(format!(
                "Failed to serialize Linux controller config: {}",
                e
            ))
        })?;
        let c_config = CString::new(config_json)?;
        let handle = unsafe { sys::ObsycLinuxControllerCreate(c_config.as_ptr()) };

        Self::from_handle(handle)
    }

    /// Create a new WlRoots controller for apps running in wlroots compositor on Linux.
    ///
    /// # Arguments
    /// * `wlr_socket_path` - Wayland socket path
    #[allow(deprecated)]
    #[deprecated(note = "Use `Controller::new_linux` instead")]
    pub fn new_wlroots(wlr_socket_path: &str) -> ObsycResult<Self> {
        Self::new_wlroots_with_vk_code(wlr_socket_path, false)
    }

    /// Create a new WlRoots controller for apps running in wlroots compositor on Linux.
    ///
    /// # Arguments
    /// * `wlr_socket_path` - Wayland socket path
    /// * `use_win32_vk_code` - Interpret key codes as Win32 Virtual-Key codes and translate
    ///   them to Linux evdev codes internally when set to `true`
    #[deprecated(note = "Use `Controller::new_linux` instead")]
    pub fn new_wlroots_with_vk_code(
        wlr_socket_path: &str,
        use_win32_vk_code: bool,
    ) -> ObsycResult<Self> {
        let c_path = CString::new(wlr_socket_path)?;
        let handle = unsafe {
            sys::ObsycWlRootsControllerCreate(c_path.as_ptr(), use_win32_vk_code as sys::ObsycBool)
        };

        Self::from_handle(handle)
    }

    /// Create a new KWin / Linux Wayland controller.
    ///
    /// Despite its name, this controller works with any Wayland compositor that implements
    /// the XDG Screencast Portal (e.g. GNOME), provided the kernel supports uinput.
    ///
    /// Screencap is provided by PipeWire / xdg-desktop-portal and input is simulated
    /// through `/dev/uinput`.
    ///
    /// # Arguments
    /// * `device_node` - The uinput device node path (e.g. `/dev/uinput`)
    /// * `screen_width` - The screen width in pixels
    /// * `screen_height` - The screen height in pixels
    ///
    /// # Notes
    /// * Requires PipeWire 1.0+ and xdg-desktop-portal.
    /// * Requires user authorization via the screen sharing dialog (xdg-desktop-portal).
    /// * Requires write permission to `/dev/uinput` (typically via the `input` group).
    ///
    /// Only available on Linux: the underlying `ObsycKWinControllerCreate` symbol is
    /// not exported by the Windows/macOS builds of ObsycFramework.
    #[cfg(target_os = "linux")]
    #[allow(deprecated)]
    #[deprecated(note = "Use `Controller::new_linux` instead")]
    pub fn new_kwin(device_node: &str, screen_width: i32, screen_height: i32) -> ObsycResult<Self> {
        Self::new_kwin_with_vk_code(device_node, screen_width, screen_height, false)
    }

    /// Create a new KWin / Linux Wayland controller.
    ///
    /// Same as [`new_kwin`](Self::new_kwin), but lets you control how key codes are
    /// interpreted.
    ///
    /// # Arguments
    /// * `device_node` - The uinput device node path (e.g. `/dev/uinput`)
    /// * `screen_width` - The screen width in pixels
    /// * `screen_height` - The screen height in pixels
    /// * `use_win32_vk_code` - Interpret key codes as Win32 Virtual-Key codes and translate
    ///   them to Linux evdev codes internally when set to `true`
    #[cfg(target_os = "linux")]
    #[deprecated(note = "Use `Controller::new_linux` instead")]
    pub fn new_kwin_with_vk_code(
        device_node: &str,
        screen_width: i32,
        screen_height: i32,
        use_win32_vk_code: bool,
    ) -> ObsycResult<Self> {
        let c_node = CString::new(device_node)?;
        let handle = unsafe {
            sys::ObsycKWinControllerCreate(
                c_node.as_ptr(),
                screen_width,
                screen_height,
                use_win32_vk_code as sys::ObsycBool,
            )
        };

        Self::from_handle(handle)
    }

    /// Create a custom controller with user-defined callbacks.
    #[cfg(feature = "custom")]
    pub fn new_custom<T: crate::custom_controller::CustomControllerCallback + 'static>(
        callback: T,
    ) -> ObsycResult<Self> {
        let boxed: Box<Box<dyn crate::custom_controller::CustomControllerCallback>> =
            Box::new(Box::new(callback));
        let cb_ptr = Box::into_raw(boxed) as *mut c_void;
        let callbacks = crate::custom_controller::get_callbacks();
        let handle =
            unsafe { sys::ObsycCustomControllerCreate(callbacks as *const _ as *mut _, cb_ptr) };

        NonNull::new(handle).map(Self::new_owned).ok_or_else(|| {
            unsafe {
                let _ = Box::from_raw(
                    cb_ptr as *mut Box<dyn crate::custom_controller::CustomControllerCallback>,
                );
            }
            ObsycError::FrameworkError(-1)
        })
    }

    /// Helper to create controller from raw handle.
    fn from_handle(handle: *mut sys::ObsycController) -> ObsycResult<Self> {
        if let Some(ptr) = NonNull::new(handle) {
            Ok(Self::new_owned(ptr))
        } else {
            Err(ObsycError::FrameworkError(-1))
        }
    }

    fn new_owned(handle: NonNull<sys::ObsycController>) -> Self {
        Self::new_with_retained(handle, Vec::new())
    }

    fn new_with_retained(
        handle: NonNull<sys::ObsycController>,
        retained_handles: Vec<Arc<ControllerInner>>,
    ) -> Self {
        Self {
            inner: Arc::new(ControllerInner {
                handle,
                owns_handle: true,
                _retained_handles: retained_handles,
                callbacks: Mutex::new(HashMap::new()),
                event_sinks: Mutex::new(HashMap::new()),
            }),
        }
    }

    /// Post a click action at the specified coordinates.
    pub fn post_click(&self, x: i32, y: i32) -> ObsycResult<common::ObsycId> {
        let id = unsafe { sys::ObsycControllerPostClick(self.inner.handle.as_ptr(), x, y) };
        Ok(id)
    }

    /// Post a screenshot capture request.
    pub fn post_screencap(&self) -> ObsycResult<common::ObsycId> {
        let id = unsafe { sys::ObsycControllerPostScreencap(self.inner.handle.as_ptr()) };
        Ok(id)
    }

    /// Post a click action with contact and pressure parameters.
    ///
    /// # Arguments
    /// * `x`, `y` - Click coordinates
    /// * `contact` - Contact/finger index (for multi-touch)
    /// * `pressure` - Touch pressure (1 = normal)
    pub fn post_click_v2(
        &self,
        x: i32,
        y: i32,
        contact: i32,
        pressure: i32,
    ) -> ObsycResult<common::ObsycId> {
        let id = unsafe {
            sys::ObsycControllerPostClickV2(self.inner.handle.as_ptr(), x, y, contact, pressure)
        };
        Ok(id)
    }

    /// Post a swipe action from one point to another.
    ///
    /// # Arguments
    /// * `x1`, `y1` - Start coordinates
    /// * `x2`, `y2` - End coordinates
    /// * `duration` - Swipe duration in milliseconds
    pub fn post_swipe(
        &self,
        x1: i32,
        y1: i32,
        x2: i32,
        y2: i32,
        duration: i32,
    ) -> ObsycResult<common::ObsycId> {
        let id = unsafe {
            sys::ObsycControllerPostSwipe(self.inner.handle.as_ptr(), x1, y1, x2, y2, duration)
        };
        Ok(id)
    }

    /// Post a key click action.
    ///
    /// # Arguments
    /// * `keycode` - Virtual key code (ADB keycode for Android, VK for Win32)
    pub fn post_click_key(&self, keycode: i32) -> ObsycResult<common::ObsycId> {
        let id = unsafe { sys::ObsycControllerPostClickKey(self.inner.handle.as_ptr(), keycode) };
        Ok(id)
    }

    /// Alias for [`post_click_key`](Self::post_click_key).
    #[deprecated(note = "Use post_click_key instead")]
    pub fn post_press(&self, keycode: i32) -> ObsycResult<common::ObsycId> {
        self.post_click_key(keycode)
    }

    /// Post a text input action.
    ///
    /// # Arguments
    /// * `text` - Text to input
    pub fn post_input_text(&self, text: &str) -> ObsycResult<common::ObsycId> {
        let c_text = CString::new(text)?;
        let id =
            unsafe { sys::ObsycControllerPostInputText(self.inner.handle.as_ptr(), c_text.as_ptr()) };
        Ok(id)
    }

    /// Post a shell command execution on controllers that support shell access.
    ///
    /// # Arguments
    /// * `cmd` - Shell command to execute
    /// * `timeout` - Timeout in milliseconds
    pub fn post_shell(&self, cmd: &str, timeout: i64) -> ObsycResult<common::ObsycId> {
        let c_cmd = CString::new(cmd)?;
        let id = unsafe {
            sys::ObsycControllerPostShell(self.inner.handle.as_ptr(), c_cmd.as_ptr(), timeout)
        };
        Ok(id)
    }

    /// Post a touch down event.
    ///
    /// # Arguments
    /// * `contact` - Contact/finger index
    /// * `x`, `y` - Touch coordinates
    /// * `pressure` - Touch pressure
    pub fn post_touch_down(
        &self,
        contact: i32,
        x: i32,
        y: i32,
        pressure: i32,
    ) -> ObsycResult<common::ObsycId> {
        let id = unsafe {
            sys::ObsycControllerPostTouchDown(self.inner.handle.as_ptr(), contact, x, y, pressure)
        };
        Ok(id)
    }

    /// Post a touch move event.
    ///
    /// # Arguments
    /// * `contact` - Contact/finger index
    /// * `x`, `y` - New touch coordinates
    /// * `pressure` - Touch pressure
    pub fn post_touch_move(
        &self,
        contact: i32,
        x: i32,
        y: i32,
        pressure: i32,
    ) -> ObsycResult<common::ObsycId> {
        let id = unsafe {
            sys::ObsycControllerPostTouchMove(self.inner.handle.as_ptr(), contact, x, y, pressure)
        };
        Ok(id)
    }

    /// Post a touch up event.
    ///
    /// # Arguments
    /// * `contact` - Contact/finger index to release
    pub fn post_touch_up(&self, contact: i32) -> ObsycResult<common::ObsycId> {
        let id = unsafe { sys::ObsycControllerPostTouchUp(self.inner.handle.as_ptr(), contact) };
        Ok(id)
    }

    /// Post a relative movement action on controllers that support it.
    ///
    /// # Arguments
    /// * `dx` - Relative horizontal movement offset
    /// * `dy` - Relative vertical movement offset
    pub fn post_relative_move(&self, dx: i32, dy: i32) -> ObsycResult<common::ObsycId> {
        let id = unsafe { sys::ObsycControllerPostRelativeMove(self.inner.handle.as_ptr(), dx, dy) };
        Ok(id)
    }

    /// Returns the underlying raw controller handle.
    #[inline]
    pub fn raw(&self) -> *mut sys::ObsycController {
        self.inner.handle.as_ptr()
    }

    // === Connection ===

    /// Post a connection request to the device.
    ///
    /// Returns a job ID that can be used with [`wait`](Self::wait) to block until connected.
    pub fn post_connection(&self) -> ObsycResult<common::ObsycId> {
        let id = unsafe { sys::ObsycControllerPostConnection(self.inner.handle.as_ptr()) };
        Ok(id)
    }

    /// Returns `true` if the controller is connected to the device.
    pub fn connected(&self) -> bool {
        unsafe { sys::ObsycControllerConnected(self.inner.handle.as_ptr()) != 0 }
    }

    /// Gets the unique identifier (UUID) of the connected device.
    pub fn uuid(&self) -> ObsycResult<String> {
        let buffer = crate::buffer::ObsycStringBuffer::new()?;
        let ret = unsafe { sys::ObsycControllerGetUuid(self.inner.handle.as_ptr(), buffer.as_ptr()) };
        if ret != 0 {
            Ok(buffer.to_string())
        } else {
            Err(ObsycError::FrameworkError(0))
        }
    }

    /// Gets the controller information as a JSON value.
    ///
    /// Returns controller-specific information including type, constructor parameters
    /// and current state. The returned JSON always contains a "type" field.
    pub fn info(&self) -> ObsycResult<serde_json::Value> {
        let buffer = crate::buffer::ObsycStringBuffer::new()?;
        let ret = unsafe { sys::ObsycControllerGetInfo(self.inner.handle.as_ptr(), buffer.as_ptr()) };
        if ret != 0 {
            serde_json::from_str(&buffer.to_string()).map_err(|e| {
                ObsycError::InvalidArgument(format!("Failed to parse controller info: {}", e))
            })
        } else {
            Err(ObsycError::FrameworkError(0))
        }
    }

    /// Gets the device screen resolution as (width, height).
    pub fn resolution(&self) -> ObsycResult<(i32, i32)> {
        let mut width: i32 = 0;
        let mut height: i32 = 0;
        let ret = unsafe {
            sys::ObsycControllerGetResolution(self.inner.handle.as_ptr(), &mut width, &mut height)
        };
        if ret != 0 {
            Ok((width, height))
        } else {
            Err(ObsycError::FrameworkError(0))
        }
    }

    // === Swipe V2 ===

    /// Post a swipe action with contact and pressure parameters.
    ///
    /// # Arguments
    /// * `x1`, `y1` - Start coordinates
    /// * `x2`, `y2` - End coordinates
    /// * `duration` - Swipe duration in milliseconds
    /// * `contact` - Contact/finger index
    /// * `pressure` - Touch pressure
    pub fn post_swipe_v2(
        &self,
        x1: i32,
        y1: i32,
        x2: i32,
        y2: i32,
        duration: i32,
        contact: i32,
        pressure: i32,
    ) -> ObsycResult<common::ObsycId> {
        let id = unsafe {
            sys::ObsycControllerPostSwipeV2(
                self.inner.handle.as_ptr(),
                x1,
                y1,
                x2,
                y2,
                duration,
                contact,
                pressure,
            )
        };
        Ok(id)
    }

    // === Key control ===

    /// Post a key down event.
    pub fn post_key_down(&self, keycode: i32) -> ObsycResult<common::ObsycId> {
        let id = unsafe { sys::ObsycControllerPostKeyDown(self.inner.handle.as_ptr(), keycode) };
        Ok(id)
    }

    /// Post a key up event.
    pub fn post_key_up(&self, keycode: i32) -> ObsycResult<common::ObsycId> {
        let id = unsafe { sys::ObsycControllerPostKeyUp(self.inner.handle.as_ptr(), keycode) };
        Ok(id)
    }

    // === App control ===

    /// Start an application.
    ///
    /// # Arguments
    /// * `intent` - Package name or activity (ADB), app identifier (Win32)
    pub fn post_start_app(&self, intent: &str) -> ObsycResult<common::ObsycId> {
        let c_intent = CString::new(intent)?;
        let id = unsafe {
            sys::ObsycControllerPostStartApp(self.inner.handle.as_ptr(), c_intent.as_ptr())
        };
        Ok(id)
    }

    /// Stop an application.
    ///
    /// # Arguments
    /// * `intent` - Package name (ADB)
    pub fn post_stop_app(&self, intent: &str) -> ObsycResult<common::ObsycId> {
        let c_intent = CString::new(intent)?;
        let id =
            unsafe { sys::ObsycControllerPostStopApp(self.inner.handle.as_ptr(), c_intent.as_ptr()) };
        Ok(id)
    }

    // === Scroll ===

    /// Post a scroll action on controllers that support it.
    ///
    /// # Arguments
    /// * `dx` - Horizontal scroll delta (positive = right)
    /// * `dy` - Vertical scroll delta (positive = down)
    pub fn post_scroll(&self, dx: i32, dy: i32) -> ObsycResult<common::ObsycId> {
        let id = unsafe { sys::ObsycControllerPostScroll(self.inner.handle.as_ptr(), dx, dy) };
        Ok(id)
    }

    // === Inactive ===

    /// Post an inactive request to the controller.
    ///
    /// For Win32 controllers, this restores window position (removes topmost) and unblocks user input.
    /// For other controllers, this is a no-op that always succeeds.
    pub fn post_inactive(&self) -> ObsycResult<common::ObsycId> {
        let id = unsafe { sys::ObsycControllerPostInactive(self.inner.handle.as_ptr()) };
        Ok(id)
    }

    // === Image ===

    /// Gets the most recently captured screenshot.
    pub fn cached_image(&self) -> ObsycResult<crate::buffer::ObsycImageBuffer> {
        let buffer = crate::buffer::ObsycImageBuffer::new()?;
        let ret =
            unsafe { sys::ObsycControllerCachedImage(self.inner.handle.as_ptr(), buffer.as_ptr()) };
        if ret != 0 {
            Ok(buffer)
        } else {
            Err(ObsycError::FrameworkError(0))
        }
    }

    // === Shell output ===

    /// Gets the output from the most recent shell command.
    pub fn shell_output(&self) -> ObsycResult<String> {
        let buffer = crate::buffer::ObsycStringBuffer::new()?;
        let ret = unsafe {
            sys::ObsycControllerGetShellOutput(self.inner.handle.as_ptr(), buffer.as_ptr())
        };
        if ret != 0 {
            Ok(buffer.to_string())
        } else {
            Err(ObsycError::FrameworkError(0))
        }
    }

    // === Status ===

    /// Gets the status of a controller operation.
    pub fn status(&self, ctrl_id: common::ObsycId) -> common::ObsycStatus {
        let s = unsafe { sys::ObsycControllerStatus(self.inner.handle.as_ptr(), ctrl_id) };
        common::ObsycStatus(s)
    }

    /// Blocks until a controller operation completes.
    pub fn wait(&self, ctrl_id: common::ObsycId) -> common::ObsycStatus {
        let s = unsafe { sys::ObsycControllerWait(self.inner.handle.as_ptr(), ctrl_id) };
        common::ObsycStatus(s)
    }

    // === Screenshot options ===

    /// Sets the target long side for screenshot scaling.
    pub fn set_screenshot_target_long_side(&self, long_side: i32) -> ObsycResult<()> {
        let mut val = long_side;
        let ret = unsafe {
            sys::ObsycControllerSetOption(
                self.inner.handle.as_ptr(),
                sys::ObsycCtrlOptionEnum_ObsycCtrlOption_ScreenshotTargetLongSide as i32,
                &mut val as *mut _ as *mut c_void,
                std::mem::size_of::<i32>() as u64,
            )
        };
        common::check_bool(ret)
    }

    /// Sets the target short side for screenshot scaling.
    pub fn set_screenshot_target_short_side(&self, short_side: i32) -> ObsycResult<()> {
        let mut val = short_side;
        let ret = unsafe {
            sys::ObsycControllerSetOption(
                self.inner.handle.as_ptr(),
                sys::ObsycCtrlOptionEnum_ObsycCtrlOption_ScreenshotTargetShortSide as i32,
                &mut val as *mut _ as *mut c_void,
                std::mem::size_of::<i32>() as u64,
            )
        };
        common::check_bool(ret)
    }

    /// Sets whether to use raw (unscaled) screenshot resolution.
    pub fn set_screenshot_use_raw_size(&self, enable: bool) -> ObsycResult<()> {
        let mut val: u8 = if enable { 1 } else { 0 };
        let ret = unsafe {
            sys::ObsycControllerSetOption(
                self.inner.handle.as_ptr(),
                sys::ObsycCtrlOptionEnum_ObsycCtrlOption_ScreenshotUseRawSize as i32,
                &mut val as *mut _ as *mut c_void,
                std::mem::size_of::<u8>() as u64,
            )
        };
        common::check_bool(ret)
    }

    /// Sets the interpolation method used when resizing screenshots.
    ///
    /// Values correspond to OpenCV interpolation flags:
    /// 0 = INTER_NEAREST
    /// 1 = INTER_LINEAR
    /// 2 = INTER_CUBIC
    /// 3 = INTER_AREA
    /// 4 = INTER_LANCZOS4
    pub fn set_screenshot_resize_method(&self, method: i32) -> ObsycResult<()> {
        let mut val = method;
        let ret = unsafe {
            sys::ObsycControllerSetOption(
                self.inner.handle.as_ptr(),
                sys::ObsycCtrlOptionEnum_ObsycCtrlOption_ScreenshotResizeMethod as i32,
                &mut val as *mut _ as *mut c_void,
                std::mem::size_of::<i32>() as u64,
            )
        };
        common::check_bool(ret)
    }

    /// Sets whether to enable mouse-lock-follow mode.
    ///
    /// For Win32 controllers, useful for TPS/FPS games that lock the mouse
    /// to their window while running in the background.
    pub fn set_mouse_lock_follow(&self, enable: bool) -> ObsycResult<()> {
        let mut val: u8 = if enable { 1 } else { 0 };
        let ret = unsafe {
            sys::ObsycControllerSetOption(
                self.inner.handle.as_ptr(),
                sys::ObsycCtrlOptionEnum_ObsycCtrlOption_MouseLockFollow as i32,
                &mut val as *mut _ as *mut c_void,
                std::mem::size_of::<u8>() as u64,
            )
        };
        common::check_bool(ret)
    }

    /// Configure background managed key domain for Win32 controllers.
    ///
    /// Must be set before connection. After setting, matching ClickKey / LongPressKey / KeyDown / KeyUp
    /// operations automatically route through the background guardian path.
    /// Only supported by Win32 controllers; other controllers will fail.
    ///
    /// Pass an empty slice to clear managed keys.
    pub fn set_background_managed_keys(&self, keys: &[i32]) -> ObsycResult<()> {
        let ret = unsafe {
            sys::ObsycControllerSetOption(
                self.inner.handle.as_ptr(),
                sys::ObsycCtrlOptionEnum_ObsycCtrlOption_BackgroundManagedKeys as i32,
                keys.as_ptr() as *mut c_void,
                std::mem::size_of_val(keys) as u64,
            )
        };
        common::check_bool(ret)
    }

    // === New controller types ===

    pub fn new_dbg(read_path: &str) -> ObsycResult<Self> {
        let c_read = CString::new(read_path)?;
        let handle = unsafe { sys::ObsycDbgControllerCreate(c_read.as_ptr()) };
        Self::from_handle(handle)
    }

    /// Create a replay controller for replaying recorded controller operations.
    pub fn new_replay(recording_path: &str) -> ObsycResult<Self> {
        let c_recording = CString::new(recording_path)?;
        let handle = unsafe { sys::ObsycReplayControllerCreate(c_recording.as_ptr()) };
        Self::from_handle(handle)
    }

    /// Create a record controller that wraps another controller and records all operations.
    pub fn new_record(inner: &Controller, recording_path: &str) -> ObsycResult<Self> {
        let c_recording = CString::new(recording_path)?;
        let handle = unsafe { sys::ObsycRecordControllerCreate(inner.raw(), c_recording.as_ptr()) };

        if let Some(ptr) = NonNull::new(handle) {
            Ok(Self::new_with_retained(ptr, vec![Arc::clone(&inner.inner)]))
        } else {
            Err(ObsycError::FrameworkError(-1))
        }
    }

    /// Create a virtual gamepad controller (Windows only).
    #[cfg(feature = "win32")]
    pub fn new_gamepad(
        hwnd: *mut c_void,
        gamepad_type: crate::common::GamepadType,
        screencap_method: crate::common::Win32ScreencapMethod,
    ) -> ObsycResult<Self> {
        let handle = unsafe {
            sys::ObsycGamepadControllerCreate(hwnd, gamepad_type as u64, screencap_method.bits())
        };
        Self::from_handle(handle)
    }

    // === EventSink ===

    /// Returns sink_id for later removal. Callback lifetime managed by caller.
    pub fn add_sink<F>(&self, callback: F) -> ObsycResult<sys::ObsycSinkId>
    where
        F: Fn(&str, &str) + Send + Sync + 'static,
    {
        let (cb_fn, cb_arg) = crate::callback::EventCallback::new(callback);
        let sink_id =
            unsafe { sys::ObsycControllerAddSink(self.inner.handle.as_ptr(), cb_fn, cb_arg) };
        if sink_id != 0 {
            self.inner
                .callbacks
                .lock()
                .unwrap()
                .insert(sink_id, cb_arg as usize);
            Ok(sink_id)
        } else {
            unsafe { crate::callback::EventCallback::drop_callback(cb_arg) };
            Err(ObsycError::FrameworkError(0))
        }
    }

    /// Register a strongly-typed event sink.
    ///
    /// This method registers an implementation of the [`EventSink`](crate::event_sink::EventSink) trait
    /// to receive structured notifications from this controller.
    ///
    /// # Arguments
    /// * `sink` - The event sink implementation (must be boxed).
    ///
    /// # Returns
    /// A `ObsycSinkId` which can be used to manually remove the sink later via [`remove_sink`](Self::remove_sink).
    /// The sink will be automatically unregistered and dropped when the `Controller` is dropped.
    pub fn add_event_sink(
        &self,
        sink: Box<dyn crate::event_sink::EventSink>,
    ) -> ObsycResult<sys::ObsycSinkId> {
        let handle_id = self.inner.handle.as_ptr() as crate::common::ObsycId;
        let (cb, arg) = crate::callback::EventCallback::new_sink(handle_id, sink);
        let id = unsafe { sys::ObsycControllerAddSink(self.inner.handle.as_ptr(), cb, arg) };
        if id > 0 {
            self.inner
                .event_sinks
                .lock()
                .unwrap()
                .insert(id, arg as usize);
            Ok(id)
        } else {
            unsafe { crate::callback::EventCallback::drop_sink(arg) };
            Err(ObsycError::FrameworkError(0))
        }
    }

    pub fn remove_sink(&self, sink_id: sys::ObsycSinkId) {
        unsafe { sys::ObsycControllerRemoveSink(self.inner.handle.as_ptr(), sink_id) };
        if let Some(ptr) = self.inner.callbacks.lock().unwrap().remove(&sink_id) {
            unsafe { crate::callback::EventCallback::drop_callback(ptr as *mut c_void) };
        } else if let Some(ptr) = self.inner.event_sinks.lock().unwrap().remove(&sink_id) {
            unsafe { crate::callback::EventCallback::drop_sink(ptr as *mut c_void) };
        }
    }

    pub fn clear_sinks(&self) {
        unsafe { sys::ObsycControllerClearSinks(self.inner.handle.as_ptr()) };
        let mut callbacks = self.inner.callbacks.lock().unwrap();
        for (_, ptr) in callbacks.drain() {
            unsafe { crate::callback::EventCallback::drop_callback(ptr as *mut c_void) };
        }
        let mut event_sinks = self.inner.event_sinks.lock().unwrap();
        for (_, ptr) in event_sinks.drain() {
            unsafe { crate::callback::EventCallback::drop_sink(ptr as *mut c_void) };
        }
    }
}

impl Drop for ControllerInner {
    fn drop(&mut self) {
        unsafe {
            if self.owns_handle {
                sys::ObsycControllerClearSinks(self.handle.as_ptr());
                let mut callbacks = self.callbacks.lock().unwrap();
                for (_, ptr) in callbacks.drain() {
                    crate::callback::EventCallback::drop_callback(ptr as *mut c_void);
                }
                let mut event_sinks = self.event_sinks.lock().unwrap();
                for (_, ptr) in event_sinks.drain() {
                    crate::callback::EventCallback::drop_sink(ptr as *mut c_void);
                }
                sys::ObsycControllerDestroy(self.handle.as_ptr());
            }
        }
    }
}

/// Builder for ADB controller configuration.
///
/// Provides a fluent API for configuring ADB controllers with sensible defaults.
#[cfg(feature = "adb")]
pub struct AdbControllerBuilder {
    adb_path: String,
    address: String,
    screencap_methods: sys::ObsycAdbScreencapMethod,
    input_methods: sys::ObsycAdbInputMethod,
    config: String,
    agent_path: String,
}

#[cfg(feature = "adb")]
impl AdbControllerBuilder {
    /// Create a new builder with required ADB path and device address.
    pub fn new(adb_path: &str, address: &str) -> Self {
        Self {
            adb_path: adb_path.to_string(),
            address: address.to_string(),
            screencap_methods: sys::ObsycAdbScreencapMethod_Default as sys::ObsycAdbScreencapMethod,
            input_methods: sys::ObsycAdbInputMethod_Default as sys::ObsycAdbInputMethod,
            config: "{}".to_string(),
            agent_path: String::new(),
        }
    }

    /// Set the screencap methods to use.
    pub fn screencap_methods(mut self, methods: sys::ObsycAdbScreencapMethod) -> Self {
        self.screencap_methods = methods;
        self
    }

    /// Set the input methods to use.
    pub fn input_methods(mut self, methods: sys::ObsycAdbInputMethod) -> Self {
        self.input_methods = methods;
        self
    }

    /// Set additional configuration as JSON.
    pub fn config(mut self, config: &str) -> Self {
        self.config = config.to_string();
        self
    }

    /// Set the path to ObsycAgentBinary.
    pub fn agent_path(mut self, path: &str) -> Self {
        self.agent_path = path.to_string();
        self
    }

    /// Build the controller with the configured options.
    pub fn build(self) -> ObsycResult<Controller> {
        Controller::create_adb(
            &self.adb_path,
            &self.address,
            self.screencap_methods,
            self.input_methods,
            &self.config,
            &self.agent_path,
        )
    }
}

/// A borrowed reference to a Controller.
///
/// This is a non-owning view that can be used for read-only operations.
/// It does NOT call destroy when dropped and should only be used while
/// the underlying Controller is still alive.
pub struct ControllerRef<'a> {
    handle: *mut sys::ObsycController,
    _marker: std::marker::PhantomData<&'a ()>,
}

impl<'a> std::fmt::Debug for ControllerRef<'a> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ControllerRef")
            .field("handle", &self.handle)
            .finish()
    }
}

impl<'a> ControllerRef<'a> {
    pub(crate) fn from_ptr(handle: *mut sys::ObsycController) -> Option<Self> {
        if handle.is_null() {
            None
        } else {
            Some(Self {
                handle,
                _marker: std::marker::PhantomData,
            })
        }
    }

    /// Check if connected.
    pub fn connected(&self) -> bool {
        unsafe { sys::ObsycControllerConnected(self.handle) != 0 }
    }

    /// Get device UUID.
    pub fn uuid(&self) -> ObsycResult<String> {
        let buffer = crate::buffer::ObsycStringBuffer::new()?;
        let ret = unsafe { sys::ObsycControllerGetUuid(self.handle, buffer.as_ptr()) };
        if ret != 0 {
            Ok(buffer.to_string())
        } else {
            Err(ObsycError::FrameworkError(0))
        }
    }

    /// Get controller information as a JSON value.
    pub fn info(&self) -> ObsycResult<serde_json::Value> {
        let buffer = crate::buffer::ObsycStringBuffer::new()?;
        let ret = unsafe { sys::ObsycControllerGetInfo(self.handle, buffer.as_ptr()) };
        if ret != 0 {
            serde_json::from_str(&buffer.to_string()).map_err(|e| {
                ObsycError::InvalidArgument(format!("Failed to parse controller info: {}", e))
            })
        } else {
            Err(ObsycError::FrameworkError(0))
        }
    }

    /// Get device resolution.
    pub fn resolution(&self) -> ObsycResult<(i32, i32)> {
        let mut width: i32 = 0;
        let mut height: i32 = 0;
        let ret = unsafe { sys::ObsycControllerGetResolution(self.handle, &mut width, &mut height) };
        if ret != 0 {
            Ok((width, height))
        } else {
            Err(ObsycError::FrameworkError(0))
        }
    }

    /// Get operation status.
    pub fn status(&self, ctrl_id: common::ObsycId) -> common::ObsycStatus {
        let s = unsafe { sys::ObsycControllerStatus(self.handle, ctrl_id) };
        common::ObsycStatus(s)
    }

    /// Wait for operation to complete.
    pub fn wait(&self, ctrl_id: common::ObsycId) -> common::ObsycStatus {
        let s = unsafe { sys::ObsycControllerWait(self.handle, ctrl_id) };
        common::ObsycStatus(s)
    }

    /// Get cached screenshot.
    pub fn cached_image(&self) -> ObsycResult<crate::buffer::ObsycImageBuffer> {
        let buffer = crate::buffer::ObsycImageBuffer::new()?;
        let ret = unsafe { sys::ObsycControllerCachedImage(self.handle, buffer.as_ptr()) };
        if ret != 0 {
            Ok(buffer)
        } else {
            Err(ObsycError::FrameworkError(0))
        }
    }

    /// Get raw handle.
    pub fn raw(&self) -> *mut sys::ObsycController {
        self.handle
    }
}

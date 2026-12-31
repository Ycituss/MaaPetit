//! Windows idle-sleep inhibition for a submitted queue, not a permanent power-plan change.
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use windows::core::PWSTR;
use windows::Win32::Foundation::HANDLE;
use windows::Win32::System::Power::{
    PowerClearRequest, PowerCreateRequest, PowerRequestDisplayRequired, PowerRequestSystemRequired,
    PowerSetRequest,
};
use windows::Win32::System::SystemServices::POWER_REQUEST_CONTEXT_VERSION;
use windows::Win32::System::Threading::{
    POWER_REQUEST_CONTEXT_SIMPLE_STRING, REASON_CONTEXT, REASON_CONTEXT_0,
};

/// One successful system request and an optional display request, released together.
pub(super) struct TaskPower {
    handle: OwnedHandle,
    display: bool,
}

impl TaskPower {
    /// Failure to inhibit sleep must not reject an already submitted task.
    pub(super) fn for_queue(mode: Option<&str>) -> Option<Self> {
        if mode == Some("Off") {
            return None;
        }
        Self::acquire(mode == Some("Display"))
            .map_err(|error| log::warn!("Cannot inhibit Windows idle sleep: {error}"))
            .ok()
    }

    /// Retain the request handle until the queue stops or completes.
    fn acquire(display: bool) -> windows::core::Result<Self> {
        let mut reason: Vec<u16> = "Obsyc task queue is running\0".encode_utf16().collect();
        let context = REASON_CONTEXT {
            Version: POWER_REQUEST_CONTEXT_VERSION,
            Flags: POWER_REQUEST_CONTEXT_SIMPLE_STRING,
            Reason: REASON_CONTEXT_0 {
                SimpleReasonString: PWSTR(reason.as_mut_ptr()),
            },
        };
        // SAFETY: reason is NUL-terminated and live for PowerCreateRequest. The returned
        // handle is uniquely owned, and closed even if the first request fails.
        let raw = unsafe { PowerCreateRequest(&context)? };
        let handle = unsafe { OwnedHandle::from_raw_handle(raw.0) };
        unsafe { PowerSetRequest(raw, PowerRequestSystemRequired)? };
        let display = display
            && unsafe { PowerSetRequest(raw, PowerRequestDisplayRequired) }
                .map_err(|err| log::warn!("Cannot keep display on: {err}"))
                .is_ok();
        Ok(Self { handle, display })
    }
}

impl Drop for TaskPower {
    fn drop(&mut self) {
        let raw = HANDLE(self.handle.as_raw_handle());
        // SAFETY: OwnedHandle stays open through Drop; clear only successful requests.
        unsafe {
            if self.display {
                let _ = PowerClearRequest(raw, PowerRequestDisplayRequired);
            }
            let _ = PowerClearRequest(raw, PowerRequestSystemRequired);
        }
    }
}

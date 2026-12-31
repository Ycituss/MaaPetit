//! Persistent macOS ScreenCaptureKit (`SCStream`) CustomController proxy.
//!
//! ObsycFramework's built-in macOS `ScreenCaptureKit` capture performs a one-shot
//! screenshot per `post_screencap()` call (~160-190ms). Wrapping the native
//! `MacOSController` with a persistent 30 FPS `SCStream` reduces each
//! `post_screencap()` to a <1ms BGR24 memory copy into `ObsycImageBufferSetRawData`,
//! while delegating connection, UUID, and all input calls to the inner controller
//! and falling back transparently to native screencap if the stream fails.

use obsyc_framework::agent_client::AgentClient;
use obsyc_framework::buffer::ObsycImageBuffer;
use obsyc_framework::common::{ObsycId, ObsycStatus};
use obsyc_framework::controller::Controller;
use obsyc_framework::resource::Resource;
use obsyc_framework::sys;
use obsyc_framework::tasker::Tasker;
use obsyc_framework::callback::EventCallback;
use std::collections::HashMap;
use std::ffi::{c_char, c_void, CStr};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const CV_8UC3: i32 = 16;
const FIRST_FRAME_TIMEOUT_MS: i32 = 1500;
const STREAM_RETRY_COOLDOWN: Duration = Duration::from_secs(3);

#[repr(C)]
struct ObsycSCStream {
    _private: [u8; 0],
}

extern "C" {
    fn obsyc_scstream_create(window_id: u32, target_short_side: i32) -> *mut ObsycSCStream;
    fn obsyc_scstream_copy_latest(
        stream: *mut ObsycSCStream,
        dst: *mut u8,
        dst_cap: usize,
        out_w: *mut i32,
        out_h: *mut i32,
        out_needed: *mut usize,
        timeout_ms: i32,
    ) -> i32;
    fn obsyc_scstream_destroy(stream: *mut ObsycSCStream);
}

struct ScStreamCapturer {
    raw: NonNull<ObsycSCStream>,
    short_side: i32,
}

unsafe impl Send for ScStreamCapturer {}

impl ScStreamCapturer {
    fn new(window_id: u32, short_side: i32) -> Option<Self> {
        let ptr = unsafe { obsyc_scstream_create(window_id, short_side) };
        NonNull::new(ptr).map(|raw| Self { raw, short_side })
    }

    fn copy_latest_bgr(&self, bgr_buf: &mut Vec<u8>) -> Result<(i32, i32), i32> {
        let mut w: i32 = 0;
        let mut h: i32 = 0;
        let mut needed: usize = 0;
        let rc = unsafe {
            obsyc_scstream_copy_latest(
                self.raw.as_ptr(),
                if bgr_buf.is_empty() {
                    std::ptr::null_mut()
                } else {
                    bgr_buf.as_mut_ptr()
                },
                bgr_buf.len(),
                &mut w,
                &mut h,
                &mut needed,
                FIRST_FRAME_TIMEOUT_MS,
            )
        };
        if rc == 1 {
            bgr_buf.truncate(needed);
            return Ok((w, h));
        }
        if rc == 2 && needed > 0 {
            bgr_buf.resize(needed, 0);
            let rc2 = unsafe {
                obsyc_scstream_copy_latest(
                    self.raw.as_ptr(),
                    bgr_buf.as_mut_ptr(),
                    bgr_buf.len(),
                    &mut w,
                    &mut h,
                    &mut needed,
                    0,
                )
            };
            if rc2 == 1 {
                bgr_buf.truncate(needed);
                return Ok((w, h));
            }
            return Err(rc2);
        }
        Err(rc)
    }
}

impl Drop for ScStreamCapturer {
    fn drop(&mut self) {
        unsafe {
            obsyc_scstream_destroy(self.raw.as_ptr());
        }
    }
}

struct CaptureState {
    capturer: Option<ScStreamCapturer>,
    bgr_buf: Vec<u8>,
    retry_after: Option<Instant>,
}

struct MacProxyContext {
    window_id: u32,
    screencap_method: u64,
    input_method: u64,
    target_short_side: AtomicI32,
    inner: Controller,
    capture: Mutex<CaptureState>,
}

impl MacProxyContext {
    fn build_info_json(&self) -> String {
        serde_json::json!({
            "type": "macos",
            "window_id": self.window_id,
            "screencap_method": self.screencap_method,
            "input_method": self.input_method,
            "macos_scstream": true,
        })
        .to_string()
    }

    fn screencap_into(&self, out_buf: *mut sys::ObsycImageBuffer) -> bool {
        if out_buf.is_null() {
            return false;
        }
        let want_short_side = self.target_short_side.load(Ordering::Relaxed);
        if let Ok(mut st) = self.capture.lock() {
            if let Some(cap) = st.capturer.as_ref() {
                if cap.short_side != want_short_side {
                    st.capturer = None;
                    st.bgr_buf.clear();
                }
            }
            let can_try = st
                .retry_after
                .is_none_or(|until| Instant::now() >= until);
            if st.capturer.is_none() && can_try {
                match ScStreamCapturer::new(self.window_id, want_short_side) {
                    Some(cap) => {
                        log::info!(
                            "macOS SCStream persistent capture started: window_id={}, short_side={}",
                            self.window_id,
                            want_short_side
                        );
                        st.capturer = Some(cap);
                        st.retry_after = None;
                    }
                    None => {
                        log::warn!(
                            "macOS SCStream start failed for window_id={}, falling back to ObsycFramework screencap",
                            self.window_id
                        );
                        st.retry_after = Some(Instant::now() + STREAM_RETRY_COOLDOWN);
                    }
                }
            }
            let CaptureState {
                capturer,
                bgr_buf,
                retry_after,
            } = &mut *st;
            if let Some(cap) = capturer.as_ref() {
                match cap.copy_latest_bgr(bgr_buf) {
                    Ok((w, h)) if w > 0 && h > 0 && bgr_buf.len() == (w as usize) * (h as usize) * 3 => {
                        let ok = unsafe {
                            sys::ObsycImageBufferSetRawData(
                                out_buf,
                                bgr_buf.as_ptr() as *mut c_void,
                                w,
                                h,
                                CV_8UC3,
                            )
                        };
                        if ok != 0 {
                            return true;
                        }
                    }
                    Ok(_) => {
                        log::warn!("macOS SCStream returned invalid frame dimensions; resetting stream");
                        *capturer = None;
                        bgr_buf.clear();
                        *retry_after = Some(Instant::now() + STREAM_RETRY_COOLDOWN);
                    }
                    Err(code) => {
                        log::warn!(
                            "macOS SCStream capture error (rc={}); falling back to native screencap",
                            code
                        );
                        *capturer = None;
                        bgr_buf.clear();
                        *retry_after = Some(Instant::now() + STREAM_RETRY_COOLDOWN);
                    }
                }
            }
        }
        self.screencap_inner_raw(out_buf)
    }

    fn screencap_inner_raw(&self, out_buf: *mut sys::ObsycImageBuffer) -> bool {
        let Ok(id) = self.inner.post_screencap() else {
            return false;
        };
        if !self.inner.wait(id).succeeded() {
            return false;
        }
        let Ok(img) = self.inner.cached_image() else {
            return false;
        };
        unsafe {
            let raw = sys::ObsycImageBufferGetRawData(img.as_ptr());
            let w = sys::ObsycImageBufferWidth(img.as_ptr());
            let h = sys::ObsycImageBufferHeight(img.as_ptr());
            let ty = sys::ObsycImageBufferType(img.as_ptr());
            if raw.is_null() || w <= 0 || h <= 0 {
                return false;
            }
            sys::ObsycImageBufferSetRawData(out_buf, raw, w, h, ty) != 0
        }
    }
}

#[inline]
fn ffi_bool(trans_arg: *mut c_void, f: impl FnOnce(&MacProxyContext) -> bool) -> sys::ObsycBool {
    if trans_arg.is_null() {
        return 0;
    }
    let ok = catch_unwind(AssertUnwindSafe(|| {
        let ctx = unsafe { &*(trans_arg as *const MacProxyContext) };
        f(ctx)
    }))
    .unwrap_or(false);
    u8::from(ok)
}

#[inline]
fn wait_inner(ctrl: &Controller, res: obsyc_framework::ObsycResult<ObsycId>) -> bool {
    res.map(|id| ctrl.wait(id).succeeded()).unwrap_or(false)
}

#[inline]
fn cstr_lossy(ptr: *const c_char) -> String {
    if ptr.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(ptr).to_string_lossy().into_owned() }
    }
}

#[inline]
fn write_str_buf(buf: *mut sys::ObsycStringBuffer, text: &str) -> bool {
    if buf.is_null() {
        return false;
    }
    unsafe {
        sys::ObsycStringBufferSetEx(buf, text.as_ptr() as *const c_char, text.len() as u64) != 0
    }
}

unsafe extern "C" fn cb_connect(arg: *mut c_void) -> sys::ObsycBool {
    ffi_bool(arg, |ctx| {
        if !ctx.inner.connected() && !wait_inner(&ctx.inner, ctx.inner.post_connection()) {
            return false;
        }
        if !ctx.inner.connected() {
            return false;
        }
        // Warm up inner controller resolution once so delegated click coordinates map accurately.
        if ctx.inner.resolution().map_or(true, |(w, h)| w <= 0 || h <= 0)
            && !wait_inner(&ctx.inner, ctx.inner.post_screencap())
        {
            log::warn!("macOS SCStream 代理连接预热截屏失败，将在后续采集中重试");
        }
        true
    })
}

unsafe extern "C" fn cb_connected(arg: *mut c_void) -> sys::ObsycBool {
    ffi_bool(arg, |ctx| ctx.inner.connected())
}

unsafe extern "C" fn cb_request_uuid(
    arg: *mut c_void,
    buf: *mut sys::ObsycStringBuffer,
) -> sys::ObsycBool {
    ffi_bool(arg, |ctx| {
        let uuid = ctx
            .inner
            .uuid()
            .ok()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| ctx.window_id.to_string());
        write_str_buf(buf, &uuid)
    })
}

unsafe extern "C" fn cb_get_features(_arg: *mut c_void) -> sys::ObsycControllerFeature {
    0
}

unsafe extern "C" fn cb_start_app(intent: *const c_char, arg: *mut c_void) -> sys::ObsycBool {
    ffi_bool(arg, |ctx| {
        wait_inner(&ctx.inner, ctx.inner.post_start_app(&cstr_lossy(intent)))
    })
}

unsafe extern "C" fn cb_stop_app(intent: *const c_char, arg: *mut c_void) -> sys::ObsycBool {
    ffi_bool(arg, |ctx| {
        wait_inner(&ctx.inner, ctx.inner.post_stop_app(&cstr_lossy(intent)))
    })
}

unsafe extern "C" fn cb_screencap(
    arg: *mut c_void,
    buf: *mut sys::ObsycImageBuffer,
) -> sys::ObsycBool {
    ffi_bool(arg, |ctx| ctx.screencap_into(buf))
}

unsafe extern "C" fn cb_click(x: i32, y: i32, arg: *mut c_void) -> sys::ObsycBool {
    ffi_bool(arg, |ctx| wait_inner(&ctx.inner, ctx.inner.post_click(x, y)))
}

unsafe extern "C" fn cb_swipe(
    x1: i32,
    y1: i32,
    x2: i32,
    y2: i32,
    dur: i32,
    arg: *mut c_void,
) -> sys::ObsycBool {
    ffi_bool(arg, |ctx| {
        wait_inner(&ctx.inner, ctx.inner.post_swipe(x1, y1, x2, y2, dur))
    })
}

unsafe extern "C" fn cb_touch_down(
    c: i32,
    x: i32,
    y: i32,
    p: i32,
    arg: *mut c_void,
) -> sys::ObsycBool {
    ffi_bool(arg, |ctx| {
        wait_inner(&ctx.inner, ctx.inner.post_touch_down(c, x, y, p))
    })
}

unsafe extern "C" fn cb_touch_move(
    c: i32,
    x: i32,
    y: i32,
    p: i32,
    arg: *mut c_void,
) -> sys::ObsycBool {
    ffi_bool(arg, |ctx| {
        wait_inner(&ctx.inner, ctx.inner.post_touch_move(c, x, y, p))
    })
}

unsafe extern "C" fn cb_touch_up(c: i32, arg: *mut c_void) -> sys::ObsycBool {
    ffi_bool(arg, |ctx| wait_inner(&ctx.inner, ctx.inner.post_touch_up(c)))
}

unsafe extern "C" fn cb_click_key(vk: i32, arg: *mut c_void) -> sys::ObsycBool {
    ffi_bool(arg, |ctx| wait_inner(&ctx.inner, ctx.inner.post_click_key(vk)))
}

unsafe extern "C" fn cb_input_text(text: *const c_char, arg: *mut c_void) -> sys::ObsycBool {
    ffi_bool(arg, |ctx| {
        wait_inner(&ctx.inner, ctx.inner.post_input_text(&cstr_lossy(text)))
    })
}

unsafe extern "C" fn cb_key_down(vk: i32, arg: *mut c_void) -> sys::ObsycBool {
    ffi_bool(arg, |ctx| wait_inner(&ctx.inner, ctx.inner.post_key_down(vk)))
}

unsafe extern "C" fn cb_key_up(vk: i32, arg: *mut c_void) -> sys::ObsycBool {
    ffi_bool(arg, |ctx| wait_inner(&ctx.inner, ctx.inner.post_key_up(vk)))
}

unsafe extern "C" fn cb_scroll(dx: i32, dy: i32, arg: *mut c_void) -> sys::ObsycBool {
    ffi_bool(arg, |ctx| wait_inner(&ctx.inner, ctx.inner.post_scroll(dx, dy)))
}

unsafe extern "C" fn cb_relative_move(dx: i32, dy: i32, arg: *mut c_void) -> sys::ObsycBool {
    ffi_bool(arg, |ctx| {
        wait_inner(&ctx.inner, ctx.inner.post_relative_move(dx, dy))
    })
}

unsafe extern "C" fn cb_shell(
    cmd: *const c_char,
    timeout: i64,
    arg: *mut c_void,
    buf: *mut sys::ObsycStringBuffer,
) -> sys::ObsycBool {
    ffi_bool(arg, |ctx| {
        if !wait_inner(&ctx.inner, ctx.inner.post_shell(&cstr_lossy(cmd), timeout)) {
            return false;
        }
        write_str_buf(buf, &ctx.inner.shell_output().unwrap_or_default())
    })
}

unsafe extern "C" fn cb_inactive(arg: *mut c_void) -> sys::ObsycBool {
    ffi_bool(arg, |ctx| wait_inner(&ctx.inner, ctx.inner.post_inactive()))
}

unsafe extern "C" fn cb_get_info(
    arg: *mut c_void,
    buf: *mut sys::ObsycStringBuffer,
) -> sys::ObsycBool {
    ffi_bool(arg, |ctx| write_str_buf(buf, &ctx.build_info_json()))
}

static MACOS_CUSTOM_CALLBACKS: sys::ObsycCustomControllerCallbacks =
    sys::ObsycCustomControllerCallbacks {
        connect: Some(cb_connect),
        connected: Some(cb_connected),
        request_uuid: Some(cb_request_uuid),
        get_features: Some(cb_get_features),
        start_app: Some(cb_start_app),
        stop_app: Some(cb_stop_app),
        screencap: Some(cb_screencap),
        click: Some(cb_click),
        swipe: Some(cb_swipe),
        touch_down: Some(cb_touch_down),
        touch_move: Some(cb_touch_move),
        touch_up: Some(cb_touch_up),
        click_key: Some(cb_click_key),
        input_text: Some(cb_input_text),
        key_down: Some(cb_key_down),
        key_up: Some(cb_key_up),
        scroll: Some(cb_scroll),
        relative_move: Some(cb_relative_move),
        shell: Some(cb_shell),
        inactive: Some(cb_inactive),
        get_info: Some(cb_get_info),
    };

/// RAII handle owning both the `ObsycController*` custom controller and `MacProxyContext`.
pub struct MacOSStreamControllerHandle {
    handle: NonNull<sys::ObsycController>,
    ctx_ptr: *mut MacProxyContext,
    callbacks: Mutex<HashMap<sys::ObsycSinkId, usize>>,
}

unsafe impl Send for MacOSStreamControllerHandle {}
unsafe impl Sync for MacOSStreamControllerHandle {}

impl MacOSStreamControllerHandle {
    pub fn wrap(
        inner: Controller,
        window_id: u32,
        screencap_method: u64,
        input_method: u64,
        target_short_side: i32,
    ) -> Result<Arc<Self>, String> {
        if target_short_side > 0 {
            let _ = inner.set_screenshot_target_short_side(target_short_side);
        }
        let ctx = Box::new(MacProxyContext {
            window_id,
            screencap_method,
            input_method,
            target_short_side: AtomicI32::new(target_short_side),
            inner,
            capture: Mutex::new(CaptureState {
                capturer: None,
                bgr_buf: Vec::new(),
                retry_after: None,
            }),
        });
        let ctx_ptr = Box::into_raw(ctx);
        let raw_ctrl = unsafe {
            sys::ObsycCustomControllerCreate(
                &MACOS_CUSTOM_CALLBACKS as *const sys::ObsycCustomControllerCallbacks
                    as *mut sys::ObsycCustomControllerCallbacks,
                ctx_ptr as *mut c_void,
            )
        };
        let Some(handle) = NonNull::new(raw_ctrl) else {
            unsafe {
                drop(Box::from_raw(ctx_ptr));
            }
            return Err("ObsycCustomControllerCreate 返回空句柄".to_string());
        };
        Ok(Arc::new(Self {
            handle,
            ctx_ptr,
            callbacks: Mutex::new(HashMap::new()),
        }))
    }

    pub fn connected(&self) -> bool {
        unsafe { sys::ObsycControllerConnected(self.handle.as_ptr()) != 0 }
    }

    pub fn post_connection(&self) -> Result<ObsycId, String> {
        Ok(unsafe { sys::ObsycControllerPostConnection(self.handle.as_ptr()) })
    }

    pub fn wait(&self, id: ObsycId) -> ObsycStatus {
        let raw = unsafe { sys::ObsycControllerWait(self.handle.as_ptr(), id) };
        ObsycStatus::from(raw)
    }

    pub fn post_click(&self, x: i32, y: i32) -> Result<ObsycId, String> {
        Ok(unsafe { sys::ObsycControllerPostClick(self.handle.as_ptr(), x, y) })
    }

    pub fn post_screencap(&self) -> Result<ObsycId, String> {
        Ok(unsafe { sys::ObsycControllerPostScreencap(self.handle.as_ptr()) })
    }

    pub fn cached_image(&self) -> Result<ObsycImageBuffer, String> {
        let buffer = ObsycImageBuffer::new().map_err(|e| e.to_string())?;
        let ret =
            unsafe { sys::ObsycControllerCachedImage(self.handle.as_ptr(), buffer.as_ptr()) };
        if ret != 0 {
            Ok(buffer)
        } else {
            Err("ObsycControllerCachedImage 失败".to_string())
        }
    }

    pub fn set_screenshot_target_short_side(&self, short_side: i32) -> Result<(), String> {
        unsafe {
            (*self.ctx_ptr)
                .target_short_side
                .store(short_side, Ordering::Relaxed);
            if short_side > 0 {
                let _ = (*self.ctx_ptr)
                    .inner
                    .set_screenshot_target_short_side(short_side);
            }
        }
        let mut val = short_side;
        let ret = unsafe {
            sys::ObsycControllerSetOption(
                self.handle.as_ptr(),
                sys::ObsycCtrlOptionEnum_ObsycCtrlOption_ScreenshotTargetShortSide as i32,
                &mut val as *mut i32 as *mut c_void,
                std::mem::size_of::<i32>() as u64,
            )
        };
        if ret != 0 {
            Ok(())
        } else {
            Err("设置 macOS CustomController ScreenshotTargetShortSide 失败".to_string())
        }
    }

    pub fn add_sink<F>(&self, callback: F) -> Result<sys::ObsycSinkId, String>
    where
        F: Fn(&str, &str) + Send + Sync + 'static,
    {
        let (cb_fn, cb_arg) = EventCallback::new(callback);
        let sink_id = unsafe { sys::ObsycControllerAddSink(self.handle.as_ptr(), cb_fn, cb_arg) };
        if sink_id == 0 {
            unsafe {
                EventCallback::drop_callback(cb_arg);
            }
            return Err("ObsycControllerAddSink 返回 0".to_string());
        }
        if let Ok(mut map) = self.callbacks.lock() {
            map.insert(sink_id, cb_arg as usize);
        }
        Ok(sink_id)
    }

    pub fn bind_tasker(&self, tasker: &Tasker, resource: &Resource) -> Result<(), String> {
        tasker.bind_resource(resource).map_err(|e| e.to_string())?;
        let ret = unsafe { sys::ObsycTaskerBindController(tasker.raw(), self.handle.as_ptr()) };
        if ret != 0 {
            Ok(())
        } else {
            Err("ObsycTaskerBindController 失败".to_string())
        }
    }

    pub fn register_agent_sinks(
        &self,
        client: &mut AgentClient,
        resource: Resource,
        tasker: Tasker,
    ) -> Result<(), String> {
        client
            .register_resource_sink(resource)
            .map_err(|e| e.to_string())?;
        let ret = unsafe {
            sys::ObsycAgentClientRegisterControllerSink(client.raw(), self.handle.as_ptr())
        };
        if ret == 0 {
            return Err("ObsycAgentClientRegisterControllerSink 失败".to_string());
        }
        client
            .register_tasker_sink(tasker)
            .map_err(|e| e.to_string())
    }
}

impl Drop for MacOSStreamControllerHandle {
    fn drop(&mut self) {
        // Destroy C++ ObsycController first (stops worker thread & callbacks), then free context.
        unsafe {
            sys::ObsycControllerClearSinks(self.handle.as_ptr());
            if let Ok(mut map) = self.callbacks.lock() {
                for (_, ptr) in map.drain() {
                    EventCallback::drop_callback(ptr as *mut c_void);
                }
            }
            sys::ObsycControllerDestroy(self.handle.as_ptr());
            drop(Box::from_raw(self.ctx_ptr));
        }
    }
}

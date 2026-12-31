//! `ObsycCustomControllerCallbacks` 的 21 个 C FFI trampoline 封装。
//!
//! 所有回调均由 `catch_unwind` 兜底，严禁 Rust panic 跨 FFI 边界引发 UB。

use super::controller_proxy::ProxyContext;
use obsyc_framework::common::ObsycId;
use obsyc_framework::controller::Controller;
use obsyc_framework::sys;
use std::ffi::{c_char, c_void, CStr};
use std::panic::{catch_unwind, AssertUnwindSafe};

#[inline]
fn ffi_bool(trans_arg: *mut c_void, f: impl FnOnce(&ProxyContext) -> bool) -> sys::ObsycBool {
    if trans_arg.is_null() {
        return 0;
    }
    let ok = catch_unwind(AssertUnwindSafe(|| {
        let ctx = unsafe { &*(trans_arg as *const ProxyContext) };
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
        // 预热检查内层原生分辨率，确保后续 1:1 透传点击/滑动前句柄与客户区尺寸已就绪。
        if ctx
            .inner
            .resolution()
            .map_or(true, |(w, h)| w <= 0 || h <= 0)
            && !wait_inner(&ctx.inner, ctx.inner.post_screencap())
        {
            log::warn!("HDR 代理连接预热截屏失败，将在后续采集中重试");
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
        ctx.inner
            .uuid()
            .ok()
            .is_some_and(|u| write_str_buf(buf, &u))
    })
}
unsafe extern "C" fn cb_get_features(_arg: *mut c_void) -> sys::ObsycControllerFeature {
    // 保持 NO_SCALING_TOUCH_POINTS=0：外层把 720p 逻辑坐标还原为原生客户区像素后，1:1 交给 raw-size 内层。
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
unsafe extern "C" fn cb_screencap(arg: *mut c_void, buf: *mut sys::ObsycImageBuffer) -> sys::ObsycBool {
    ffi_bool(arg, |ctx| ctx.screencap_into(buf))
}
unsafe extern "C" fn cb_click(x: i32, y: i32, arg: *mut c_void) -> sys::ObsycBool {
    ffi_bool(arg, |ctx| {
        wait_inner(&ctx.inner, ctx.inner.post_click(x, y))
    })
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
    ffi_bool(arg, |ctx| {
        wait_inner(&ctx.inner, ctx.inner.post_touch_up(c))
    })
}
unsafe extern "C" fn cb_click_key(vk: i32, arg: *mut c_void) -> sys::ObsycBool {
    ffi_bool(arg, |ctx| {
        wait_inner(&ctx.inner, ctx.inner.post_click_key(vk))
    })
}
unsafe extern "C" fn cb_input_text(text: *const c_char, arg: *mut c_void) -> sys::ObsycBool {
    ffi_bool(arg, |ctx| {
        wait_inner(&ctx.inner, ctx.inner.post_input_text(&cstr_lossy(text)))
    })
}
unsafe extern "C" fn cb_key_down(vk: i32, arg: *mut c_void) -> sys::ObsycBool {
    ffi_bool(arg, |ctx| {
        wait_inner(&ctx.inner, ctx.inner.post_key_down(vk))
    })
}
unsafe extern "C" fn cb_key_up(vk: i32, arg: *mut c_void) -> sys::ObsycBool {
    ffi_bool(arg, |ctx| wait_inner(&ctx.inner, ctx.inner.post_key_up(vk)))
}
unsafe extern "C" fn cb_scroll(dx: i32, dy: i32, arg: *mut c_void) -> sys::ObsycBool {
    ffi_bool(arg, |ctx| {
        wait_inner(&ctx.inner, ctx.inner.post_scroll(dx, dy))
    })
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
unsafe extern "C" fn cb_get_info(arg: *mut c_void, buf: *mut sys::ObsycStringBuffer) -> sys::ObsycBool {
    ffi_bool(arg, |ctx| write_str_buf(buf, &ctx.build_info_json()))
}

static CUSTOM_CALLBACKS: sys::ObsycCustomControllerCallbacks =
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

use obsyc_framework::agent_client::AgentClient;
use obsyc_framework::buffer::ObsycImageBuffer;
use obsyc_framework::callback::EventCallback;
use obsyc_framework::common::ObsycStatus;
use obsyc_framework::resource::Resource;
use obsyc_framework::tasker::Tasker;
use std::collections::HashMap;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

/// 拥有底层 `ObsycController*` 与 `Box<ProxyContext>` 生命周期的安全句柄。
pub struct HdrControllerHandle {
    handle: NonNull<sys::ObsycController>,
    ctx_ptr: *mut ProxyContext,
    callbacks: Mutex<HashMap<sys::ObsycSinkId, usize>>,
}

unsafe impl Send for HdrControllerHandle {}
unsafe impl Sync for HdrControllerHandle {}

impl HdrControllerHandle {
    /// 包装一个原生 `Win32Controller`。调用方应保持 `inner` 未设目标短边（本函数强制启用 raw size）。
    pub fn wrap(inner: Controller, hwnd: u64, screencap_method: u64) -> Result<Arc<Self>, String> {
        // 强制内层保持原生 1:1 客户区坐标，避免外层缩放后再被内层二次缩放。
        inner
            .set_screenshot_use_raw_size(true)
            .map_err(|e| format!("设置内层 Win32 控制器 raw size 失败: {e}"))?;

        let ctx = Box::new(ProxyContext::new(inner, hwnd, screencap_method));
        let ctx_ptr = Box::into_raw(ctx);
        let raw_ctrl = unsafe {
            sys::ObsycCustomControllerCreate(
                &CUSTOM_CALLBACKS as *const sys::ObsycCustomControllerCallbacks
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
        let ret = unsafe { sys::ObsycControllerCachedImage(self.handle.as_ptr(), buffer.as_ptr()) };
        if ret != 0 {
            Ok(buffer)
        } else {
            Err("ObsycControllerCachedImage 失败".to_string())
        }
    }

    pub fn set_screenshot_target_short_side(&self, short_side: i32) -> Result<(), String> {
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
            Err("设置 CustomController ScreenshotTargetShortSide 失败".to_string())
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
        self.callbacks
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(sink_id, cb_arg as usize);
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

/// 按 `ClearSinks -> ObsycControllerDestroy -> 释放 sink 回调 -> 释放 ProxyContext` 顺序执行析构，
/// 确保 C++ 工作线程完全停止且无在途回调后再回收 Rust 回调与上下文内存，并在互斥锁中毒时仍完整回收。
fn teardown_controller<FClear, FDestroy, FDropCb, FDropCtx>(
    clear_sinks: FClear,
    destroy_controller: FDestroy,
    callbacks: &Mutex<HashMap<sys::ObsycSinkId, usize>>,
    mut drop_callback: FDropCb,
    drop_context: FDropCtx,
) where
    FClear: FnOnce(),
    FDestroy: FnOnce(),
    FDropCb: FnMut(usize),
    FDropCtx: FnOnce(),
{
    clear_sinks();
    destroy_controller();
    let mut map = callbacks.lock().unwrap_or_else(|e| e.into_inner());
    for (_, ptr) in map.drain() {
        drop_callback(ptr);
    }
    drop(map);
    drop_context();
}

impl Drop for HdrControllerHandle {
    fn drop(&mut self) {
        // 严格按 ClearSinks -> ObsycControllerDestroy -> 释放 sink 回调 -> 释放 ProxyContext 顺序销毁：
        // 先彻底停止 C++ 工作线程与在途事件派发，再回收全部 Rust 回调 Box 与上下文，防止 UAF。
        let handle = self.handle.as_ptr();
        let ctx_ptr = self.ctx_ptr;
        teardown_controller(
            || unsafe {
                sys::ObsycControllerClearSinks(handle);
            },
            || unsafe {
                sys::ObsycControllerDestroy(handle);
            },
            &self.callbacks,
            |ptr| unsafe {
                EventCallback::drop_callback(ptr as *mut c_void);
            },
            || unsafe {
                drop(Box::from_raw(ctx_ptr));
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn teardown_controller_destroys_cpp_before_dropping_callbacks_and_context() {
        let callbacks =
            Mutex::new(HashMap::<sys::ObsycSinkId, usize>::from([(1, 0x1000), (2, 0x2000)]));
        let events = Mutex::new(Vec::<String>::new());

        teardown_controller(
            || events.lock().unwrap().push("clear_sinks".to_string()),
            || events.lock().unwrap().push("destroy_controller".to_string()),
            &callbacks,
            |ptr| events.lock().unwrap().push(format!("drop_cb:{ptr:#x}")),
            || events.lock().unwrap().push("drop_context".to_string()),
        );

        let log = events.lock().unwrap();
        assert_eq!(log.len(), 5);
        assert_eq!(log[0], "clear_sinks");
        assert_eq!(log[1], "destroy_controller");
        assert!(log[2].starts_with("drop_cb:"));
        assert!(log[3].starts_with("drop_cb:"));
        assert_ne!(log[2], log[3]);
        assert_eq!(log[4], "drop_context");
        assert!(callbacks.lock().unwrap().is_empty());
    }

    #[test]
    fn teardown_controller_drains_callbacks_when_mutex_is_poisoned() {
        let callbacks = Mutex::new(HashMap::<sys::ObsycSinkId, usize>::from([(7, 0x7000)]));
        assert!(catch_unwind(AssertUnwindSafe(|| {
            let _guard = callbacks.lock().unwrap_or_else(|e| e.into_inner());
            panic!("simulate poisoned callbacks mutex");
        }))
        .is_err());
        assert!(callbacks.lock().is_err());

        let events = Mutex::new(Vec::<&'static str>::new());
        teardown_controller(
            || events.lock().unwrap().push("clear_sinks"),
            || events.lock().unwrap().push("destroy_controller"),
            &callbacks,
            |ptr| {
                assert_eq!(ptr, 0x7000);
                events.lock().unwrap().push("drop_cb");
            },
            || events.lock().unwrap().push("drop_context"),
        );

        assert_eq!(
            *events.lock().unwrap(),
            vec!["clear_sinks", "destroy_controller", "drop_cb", "drop_context"]
        );
        assert!(callbacks
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_empty());
    }
}

//! 基于 `obsyc_framework::sys::ObsycCustomControllerCreate` 的零 PNG 编解码 HDR 代理控制器。
//!
//! 关键设计：
//! 1. **零编解码**：直接使用 `ObsycImageBufferSetRawData(..., CV_8UC3=16)`（FP16 路径）与
//!    `ObsycImageBufferGetRawData -> SetRawData`（SDR 透传路径），绕过高层 `CustomControllerCallback` 的强制 PNG 编解码；
//! 2. **零二次缩放**：内层 `inner: Win32Controller` 强制启用 `set_screenshot_use_raw_size(true)`（原生 1:1 客户区坐标），
//!    仅在外层 `CustomController` 设置 `set_screenshot_target_short_side(display_short_side)`；
//! 3. **零内存泄漏 / 零 UAF**：`HdrControllerHandle::drop` 严格按
//!    `ClearSinks -> ObsycControllerDestroy -> 释放 sink 回调 -> drop(Box::from_raw(ctx_ptr))` 顺序释放；
//! 4. **零 FFI panic UB**：所有 `extern "C"` trampoline 均用 `catch_unwind` 兜底。

use super::display::{query_window_hdr_info, window_monitor_handle, MonitorHdrInfo};
use super::wgc_capture::{CaptureError, WgcHdrCapturer};
use super::{compute_exposure_scale, global_config, HdrCaptureMode};
use obsyc_framework::controller::Controller;
use obsyc_framework::sys;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(test)]
use std::sync::Arc;
use std::sync::Mutex;
use std::time::{Duration, Instant};

const CV_8UC3: i32 = 16;
const HDR_QUERY_INTERVAL: Duration = Duration::from_secs(1);
const TRANSIENT_RESET_THRESHOLD: u32 = 5;
const DEVICE_LOST_COOLDOWN: Duration = Duration::from_secs(5);
const FATAL_BACKOFF_FIRST: Duration = Duration::from_secs(30);
const FATAL_BACKOFF_SECOND: Duration = Duration::from_secs(60);
const WARN_LOG_INTERVAL: Duration = Duration::from_secs(5);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ErrorKind {
    Transient,
    WindowUnavailable,
    DeviceLost,
    Fatal,
}

impl From<&CaptureError> for ErrorKind {
    fn from(err: &CaptureError) -> Self {
        match err {
            CaptureError::Transient(_) => Self::Transient,
            CaptureError::WindowUnavailable(_) => Self::WindowUnavailable,
            CaptureError::DeviceLost(_) => Self::DeviceLost,
            CaptureError::Fatal(_) => Self::Fatal,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FailureDecision {
    drop_capturer: bool,
    summary: &'static str,
}

/// 按错误类型分流的退避状态机：
/// - `Transient` 保留帧池仅本帧回退 8-bit，连续 >=5 次后释放重建；
/// - `WindowUnavailable` 立即释放帧池且不进长退避；
/// - `DeviceLost` 释放帧池并冷却 5s；
/// - `Fatal` 释放帧池并指数退避（30s -> 60s -> 暂停，直至 HDR 模式或显示器 HMONITOR 变更）。
#[derive(Debug, Default)]
struct ErrorBackoffState {
    transient_streak: u32,
    fatal_failures: u32,
    fatal_paused: bool,
    cooldown_until: Option<Instant>,
    last_mode: Option<HdrCaptureMode>,
    last_monitor: Option<isize>,
}

impl ErrorBackoffState {
    fn sync_context(&mut self, mode: HdrCaptureMode, monitor_handle: isize) -> bool {
        let changed = self.last_mode.is_some_and(|m| m != mode)
            || self.last_monitor.is_some_and(|h| h != monitor_handle);
        self.last_mode = Some(mode);
        self.last_monitor = Some(monitor_handle);
        if changed {
            let was_paused_or_backing_off =
                self.fatal_paused || self.fatal_failures > 0 || self.cooldown_until.is_some();
            self.transient_streak = 0;
            self.fatal_failures = 0;
            self.fatal_paused = false;
            self.cooldown_until = None;
            return was_paused_or_backing_off;
        }
        false
    }

    fn is_blocked(&self, now: Instant) -> bool {
        self.fatal_paused || self.cooldown_until.is_some_and(|until| now < until)
    }

    fn on_success(&mut self) {
        self.transient_streak = 0;
        self.fatal_failures = 0;
        self.fatal_paused = false;
        self.cooldown_until = None;
    }

    fn on_failure(&mut self, kind: ErrorKind, now: Instant) -> FailureDecision {
        match kind {
            ErrorKind::Transient => {
                self.transient_streak = self.transient_streak.saturating_add(1);
                if self.transient_streak >= TRANSIENT_RESET_THRESHOLD {
                    self.transient_streak = 0;
                    FailureDecision {
                        drop_capturer: true,
                        summary: "连续瞬态失败达到 5 次，已释放帧池待下帧重建",
                    }
                } else {
                    FailureDecision {
                        drop_capturer: false,
                        summary: "保留帧池，仅本帧回退 8-bit",
                    }
                }
            }
            ErrorKind::WindowUnavailable => {
                self.transient_streak = 0;
                self.cooldown_until = None;
                FailureDecision {
                    drop_capturer: true,
                    summary: "窗口暂不可用，已释放帧池（无长退避）",
                }
            }
            ErrorKind::DeviceLost => {
                self.transient_streak = 0;
                self.cooldown_until = Some(now + DEVICE_LOST_COOLDOWN);
                FailureDecision {
                    drop_capturer: true,
                    summary: "D3D11 设备丢失，已释放帧池（冷却 5s）",
                }
            }
            ErrorKind::Fatal => {
                self.transient_streak = 0;
                self.fatal_failures = self.fatal_failures.saturating_add(1);
                match self.fatal_failures {
                    1 => {
                        self.cooldown_until = Some(now + FATAL_BACKOFF_FIRST);
                        FailureDecision {
                            drop_capturer: true,
                            summary: "致命错误，已释放帧池（退避 30s）",
                        }
                    }
                    2 => {
                        self.cooldown_until = Some(now + FATAL_BACKOFF_SECOND);
                        FailureDecision {
                            drop_capturer: true,
                            summary: "连续致命错误，已释放帧池（退避 60s）",
                        }
                    }
                    _ => {
                        self.fatal_paused = true;
                        self.cooldown_until = None;
                        FailureDecision {
                            drop_capturer: true,
                            summary: "连续致命错误，已暂停 WGC 直到 HDR 模式或显示器变更",
                        }
                    }
                }
            }
        }
    }
}

/// 将 `last_info` 拆出 `capture` 互斥锁：`build_info_json` 仅锁轻量 `last_info`，
/// 避免在 WGC 截屏/初始化等待期间阻塞状态查询；锁序固定为 `capture -> last_info`。
struct SplitCaptureState<S> {
    hwnd: u64,
    last_info: Mutex<MonitorHdrInfo>,
    capture: Mutex<S>,
    hdr_tonemap_active: AtomicBool,
}

impl<S> SplitCaptureState<S> {
    fn new(hwnd: u64, init_info: MonitorHdrInfo, state: S) -> Self {
        Self {
            hwnd,
            last_info: Mutex::new(init_info),
            capture: Mutex::new(state),
            hdr_tonemap_active: AtomicBool::new(false),
        }
    }

    fn read_info(&self) -> MonitorHdrInfo {
        self.last_info
            .lock()
            .ok()
            .map(|g| *g)
            .unwrap_or_else(|| MonitorHdrInfo::fallback_sdr(0))
    }

    fn publish_info(&self, info: MonitorHdrInfo) {
        if let Ok(mut g) = self.last_info.lock() {
            *g = info;
        }
    }
}

impl SplitCaptureState<CaptureState> {
    fn refresh_hdr_info(&self, st: &mut CaptureState) -> MonitorHdrInfo {
        let now = Instant::now();
        let cur_mon = window_monitor_handle(self.hwnd as isize);
        let stale = match st.last_info_at {
            None => true,
            Some(t) => {
                now.duration_since(t) >= HDR_QUERY_INTERVAL
                    || cur_mon != st.cached_info.monitor_handle
            }
        };
        if stale {
            let info = query_window_hdr_info(self.hwnd as isize);
            if st.last_info_at.is_some()
                && (info.is_hdr != st.cached_info.is_hdr
                    || info.monitor_handle != st.cached_info.monitor_handle
                    || (info.white_nits - st.cached_info.white_nits).abs() > 1.0)
            {
                log::info!(
                    "HDR 显示器状态更新: hwnd=0x{:X}, is_hdr={}, acm_only={}, white_nits={:.1}",
                    self.hwnd,
                    info.is_hdr,
                    info.is_acm_only,
                    info.white_nits
                );
            }
            st.cached_info = info;
            st.last_info_at = Some(now);
            self.publish_info(info);
        }
        st.cached_info
    }

    fn warn_throttled(st: &mut CaptureState, summary: &str, msg: &str) {
        let now = Instant::now();
        let should_log = st
            .last_warn_at
            .is_none_or(|t| now.duration_since(t) >= WARN_LOG_INTERVAL);
        if should_log {
            st.last_warn_at = Some(now);
            log::warn!("HDR WGC 采集异常（{summary}）: {msg}");
        }
    }

    fn capture_hdr(&self, out_buf: *mut sys::ObsycImageBuffer) -> bool {
        let mode = global_config().mode();
        let brightness = global_config().brightness();

        if let Ok(mut st) = self.capture.lock() {
            let info = self.refresh_hdr_info(&mut st);
            if st.backoff.sync_context(mode, info.monitor_handle) {
                log::info!(
                    "HDR WGC: 模式或显示器变更，已重置退避/暂停状态 (mode={}, monitor=0x{:X})",
                    mode.as_str(),
                    info.monitor_handle
                );
            }
            let want_hdr = match mode {
                HdrCaptureMode::Off => false,
                HdrCaptureMode::Force => true,
                HdrCaptureMode::Auto => info.is_hdr,
            };
            if !want_hdr {
                if st.capturer.take().is_some() {
                    log::info!(
                        "HDR WGC: 切回 SDR 透传，已释放 FP16 帧池 (mode={})",
                        mode.as_str()
                    );
                }
                st.bgr_buf.clear();
                st.backoff.transient_streak = 0;
            } else if !st.backoff.is_blocked(Instant::now()) {
                let exposure = compute_exposure_scale(info.white_nits, brightness);
                match self.try_wgc_capture(&mut st, exposure, out_buf) {
                    Ok(()) => {
                        st.backoff.on_success();
                        self.hdr_tonemap_active.store(true, Ordering::Relaxed);
                        return true;
                    }
                    Err(err) => {
                        let decision = st.backoff.on_failure(ErrorKind::from(&err), Instant::now());
                        if decision.drop_capturer {
                            st.capturer = None;
                            st.bgr_buf.clear();
                        }
                        Self::warn_throttled(&mut st, decision.summary, &err.to_string());
                    }
                }
            }
            self.hdr_tonemap_active.store(false, Ordering::Relaxed);
        } else {
            self.hdr_tonemap_active.store(false, Ordering::Relaxed);
        }
        false
    }

    fn try_wgc_capture(
        &self,
        st: &mut CaptureState,
        exposure: f32,
        out_buf: *mut sys::ObsycImageBuffer,
    ) -> Result<(), CaptureError> {
        if st.capturer.is_none() {
            let cap = WgcHdrCapturer::new(self.hwnd as isize)?;
            log::info!(
                "HDR WGC FP16 帧池已就绪: hwnd=0x{:X}, white_nits={:.1}, exposure={:.3}",
                self.hwnd,
                st.cached_info.white_nits,
                exposure
            );
            st.capturer = Some(cap);
        }
        let CaptureState {
            capturer, bgr_buf, ..
        } = st;
        let cap = capturer.as_mut().expect("capturer initialized");
        let (w, h) = cap.capture_bgr(exposure, bgr_buf)?;
        let expected_len = (w as usize).saturating_mul(h as usize).saturating_mul(3);
        if w == 0 || h == 0 || bgr_buf.len() != expected_len {
            return Err(CaptureError::Transient("BGR 缓冲尺寸校验失败".into()));
        }
        let ok = unsafe {
            sys::ObsycImageBufferSetRawData(
                out_buf,
                bgr_buf.as_ptr() as *mut c_void,
                w as i32,
                h as i32,
                CV_8UC3,
            )
        };
        if ok != 0 {
            Ok(())
        } else {
            Err(CaptureError::Transient(
                "ObsycImageBufferSetRawData 写入失败".into(),
            ))
        }
    }
}

struct CaptureState {
    capturer: Option<WgcHdrCapturer>,
    bgr_buf: Vec<u8>,
    cached_info: MonitorHdrInfo,
    last_info_at: Option<Instant>,
    backoff: ErrorBackoffState,
    last_warn_at: Option<Instant>,
}

pub(super) struct ProxyContext {
    screencap_method: u64,
    pub(super) inner: Controller,
    state: SplitCaptureState<CaptureState>,
}

impl ProxyContext {
    pub(super) fn new(inner: Controller, hwnd: u64, screencap_method: u64) -> Self {
        let init_info = query_window_hdr_info(hwnd as isize);
        Self {
            screencap_method,
            inner,
            state: SplitCaptureState::new(
                hwnd,
                init_info,
                CaptureState {
                    capturer: None,
                    bgr_buf: Vec::new(),
                    cached_info: init_info,
                    last_info_at: Some(Instant::now()),
                    backoff: ErrorBackoffState::default(),
                    last_warn_at: None,
                },
            ),
        }
    }

    pub(super) fn screencap_into(&self, out_buf: *mut sys::ObsycImageBuffer) -> bool {
        if out_buf.is_null() {
            return false;
        }
        self.state.capture_hdr(out_buf) || self.screencap_inner_raw(out_buf)
    }

    /// 零 PNG 编解码透传内层原生 `Win32Controller` 截屏裸像素。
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
            let ptr = sys::ObsycImageBufferGetRawData(img.as_ptr());
            let w = sys::ObsycImageBufferWidth(img.as_ptr());
            let h = sys::ObsycImageBufferHeight(img.as_ptr());
            let ty = sys::ObsycImageBufferType(img.as_ptr());
            if ptr.is_null() || w <= 0 || h <= 0 {
                return false;
            }
            sys::ObsycImageBufferSetRawData(out_buf, ptr, w, h, ty) != 0
        }
    }

    pub(super) fn build_info_json(&self) -> String {
        let mode = global_config().mode();
        let brightness = global_config().brightness();
        let info = self.state.read_info();
        // `ObsycControllerGetInfo` 会将 `type` 覆写为 `"custom"`，因此务必保留整数 `hwnd` 与 `screencap_method`。
        serde_json::json!({
            "hwnd": self.state.hwnd,
            "screencap_method": self.screencap_method,
            "hdr_mode": mode.as_str(),
            "hdr_tonemap": self.state.hdr_tonemap_active.load(Ordering::Relaxed),
            "hdr_monitor_active": info.is_hdr,
            "hdr_white_nits": info.white_nits,
            "hdr_brightness": brightness,
            "hdr_acm_only": info.is_acm_only,
        })
        .to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transient_keeps_capturer_until_threshold_and_resets_on_success() {
        let mut st = ErrorBackoffState::default();
        let t0 = Instant::now();
        st.sync_context(HdrCaptureMode::Auto, 100);

        for i in 1..TRANSIENT_RESET_THRESHOLD {
            let d = st.on_failure(ErrorKind::Transient, t0);
            assert!(!d.drop_capturer, "transient #{i} should keep capturer");
            assert!(!st.is_blocked(t0));
        }
        // 第 5 次连续瞬态失败释放重建，无长退避
        let d5 = st.on_failure(ErrorKind::Transient, t0);
        assert!(d5.drop_capturer);
        assert!(!st.is_blocked(t0));

        // 成功后清零计数
        assert!(!st.on_failure(ErrorKind::Transient, t0).drop_capturer);
        assert!(!st.on_failure(ErrorKind::Transient, t0).drop_capturer);
        st.on_success();
        for _ in 1..TRANSIENT_RESET_THRESHOLD {
            assert!(!st.on_failure(ErrorKind::Transient, t0).drop_capturer);
        }
    }

    #[test]
    fn window_unavailable_has_no_cooldown_and_device_lost_waits_5s() {
        let mut st = ErrorBackoffState::default();
        let t0 = Instant::now();
        st.sync_context(HdrCaptureMode::Auto, 100);

        let d_unavail = st.on_failure(ErrorKind::WindowUnavailable, t0);
        assert!(d_unavail.drop_capturer);
        assert!(!st.is_blocked(t0));

        let d_lost = st.on_failure(ErrorKind::DeviceLost, t0);
        assert!(d_lost.drop_capturer);
        assert!(st.is_blocked(t0 + Duration::from_secs(4)));
        assert!(!st.is_blocked(t0 + Duration::from_secs(5)));
    }

    #[test]
    fn fatal_exponential_backoff_pauses_and_resets_on_mode_or_monitor_change() {
        let mut st = ErrorBackoffState::default();
        let t0 = Instant::now();
        st.sync_context(HdrCaptureMode::Auto, 100);

        // 第 1 次 Fatal: 30s
        assert!(st.on_failure(ErrorKind::Fatal, t0).drop_capturer);
        assert!(st.is_blocked(t0 + Duration::from_secs(29)));
        assert!(!st.is_blocked(t0 + Duration::from_secs(30)));

        // 第 2 次 Fatal: 60s
        let t1 = t0 + Duration::from_secs(30);
        assert!(st.on_failure(ErrorKind::Fatal, t1).drop_capturer);
        assert!(st.is_blocked(t1 + Duration::from_secs(59)));
        assert!(!st.is_blocked(t1 + Duration::from_secs(60)));

        // 第 3 次 Fatal: 暂停直至模式或显示器变更
        let t2 = t1 + Duration::from_secs(60);
        assert!(st.on_failure(ErrorKind::Fatal, t2).drop_capturer);
        assert!(st.fatal_paused);
        assert!(st.is_blocked(t2 + Duration::from_secs(3600)));

        // 同模式同显示器不复位
        assert!(!st.sync_context(HdrCaptureMode::Auto, 100));
        assert!(st.is_blocked(t2 + Duration::from_secs(3600)));

        // 切换 HDR 模式立即复位
        assert!(st.sync_context(HdrCaptureMode::Force, 100));
        assert!(!st.fatal_paused);
        assert!(!st.is_blocked(t2));

        // 再次触发暂停后，切换显示器 HMONITOR 立即复位
        for _ in 0..3 {
            st.on_failure(ErrorKind::Fatal, t2);
        }
        assert!(st.fatal_paused);
        assert!(st.sync_context(HdrCaptureMode::Force, 200));
        assert!(!st.fatal_paused);
        assert!(!st.is_blocked(t2));
    }

    #[test]
    fn split_capture_state_reads_last_info_without_blocking_on_capture_mutex() {
        let init = MonitorHdrInfo {
            monitor_handle: 42,
            is_hdr: true,
            is_acm_only: false,
            white_nits: 240.0,
        };
        let hub = Arc::new(SplitCaptureState::new(0, init, ()));
        // 模拟截屏线程长期持有 capture 锁
        let _cap_guard = hub.capture.lock().unwrap();

        let hub_reader = Arc::clone(&hub);
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let info = hub_reader.read_info();
            let _ = tx.send(info);
        });
        let got = rx
            .recv_timeout(Duration::from_millis(500))
            .expect("read_info 不应被 capture 锁阻塞");
        assert_eq!(got.monitor_handle, 42);
        assert!(got.is_hdr);
        assert!((got.white_nits - 240.0).abs() < 1e-4);
    }
}

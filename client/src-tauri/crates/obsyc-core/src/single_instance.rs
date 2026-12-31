//! 同目录单实例保护与跨权限唤醒原语。
//!
//! 设计目标：
//! - **目录级隔离**：基于规范化后的 `data_dir` 哈希作用域，既阻止同目录多开引起的日志写断、
//!   配置覆盖与 WebView2 缓存冲突，又允许不同安装目录及兜底更新目录并行运行；
//! - **Windows 跨权限无 UAC 唤醒**：以单内核对象 Named Pipe（`FILE_FLAG_FIRST_PIPE_INSTANCE` +
//!   当前用户 SID DACL + Medium IL SACL）合一承担互斥锁与 IPC，普通权限双击图标可直接唤醒
//!   管理员实例并经 `AllowSetForegroundWindow` 置顶，无需重复弹 UAC 且不受 UIPI 拦截；
//! - **应用内重启交接**：支持 `--replace-pid` / `OBSYC_REPLACE_PID` 等待旧进程退出后再抢锁，
//!   避免 `restart_app` 与 `restart_as_admin` 发生自拦截或取消 UAC 后丢失锁。

use std::path::Path;
use std::sync::{Arc, Mutex};

use sha2::{Digest, Sha256};

/// 应用内重启交接命令行参数名（隐藏内部参数）。
pub const REPLACE_PID_ARG: &str = "--replace-pid";
/// 应用内重启交接环境变量名（用于 `app_handle.restart()` 传递旧 PID）。
pub const REPLACE_PID_ENV: &str = "OBSYC_REPLACE_PID";

const PAYLOAD_SHOW: u8 = b'S';
const PAYLOAD_AUTOSTART: u8 = b'A';
const REPLACE_WAIT_TIMEOUT_MS: u32 = 8_000;

/// 收到同目录其他实例的唤醒请求后应执行的动作。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WakeAction {
    /// 显示并聚焦主窗口（常规双击启动）。
    ShowMainWindow,
    /// 第二实例携带 `--autostart` 静默启动，保持已有实例当前可见状态。
    IgnoreAutostart,
}

impl WakeAction {
    fn from_autostart(autostart: bool) -> Self {
        if autostart {
            Self::IgnoreAutostart
        } else {
            Self::ShowMainWindow
        }
    }

    fn to_byte(self) -> u8 {
        match self {
            Self::ShowMainWindow => PAYLOAD_SHOW,
            Self::IgnoreAutostart => PAYLOAD_AUTOSTART,
        }
    }

    fn from_byte(byte: u8) -> Self {
        if byte == PAYLOAD_AUTOSTART {
            Self::IgnoreAutostart
        } else {
            Self::ShowMainWindow
        }
    }
}

/// 尝试获取同目录单实例锁的结果。
pub enum AcquireOutcome {
    /// 成功成为当前目录的唯一运行实例。
    Acquired(InstanceGuard),
    /// 已有同目录实例在运行，已完成唤醒交接，当前进程应直接退出。
    HandedOff,
}

type WakeCallback = Arc<dyn Fn(WakeAction) + Send + Sync>;

/// 单锁唤醒状态机：避免注册回调与监听线程并发时的 TOCTOU 丢唤醒/双触发，
/// 并确保所有用户回调严格在释放锁之后执行。
enum WakeSlot {
    Pending(Option<WakeAction>),
    Registered(WakeCallback),
}

struct WakeDispatcher {
    slot: Mutex<WakeSlot>,
    #[cfg(test)]
    pending_ready: std::sync::Condvar,
}

impl WakeDispatcher {
    fn new() -> Self {
        Self {
            slot: Mutex::new(WakeSlot::Pending(None)),
            #[cfg(test)]
            pending_ready: std::sync::Condvar::new(),
        }
    }

    fn dispatch(&self, action: WakeAction) {
        let callback = {
            let mut guard = self
                .slot
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            match &mut *guard {
                WakeSlot::Registered(cb) => Some(Arc::clone(cb)),
                WakeSlot::Pending(pending) => {
                    // ShowMainWindow 优先级高于 IgnoreAutostart，绝不被后者覆盖。
                    if *pending != Some(WakeAction::ShowMainWindow) {
                        *pending = Some(action);
                    }
                    #[cfg(test)]
                    self.pending_ready.notify_all();
                    None
                }
            }
        };
        if let Some(cb) = callback {
            cb(action);
        }
    }

    #[cfg(test)]
    fn wait_until_pending(&self) {
        let guard = self
            .slot
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        // 只在“没等到”时才会触发 5 秒看门狗，用它防止 CI 永久挂死；正常路径纯事件驱动。
        let (guard, _waited) = self
            .pending_ready
            .wait_timeout_while(guard, std::time::Duration::from_secs(5), |slot| {
                matches!(slot, WakeSlot::Pending(None))
            })
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        // 只看槽位终态：超时与 notify 同时发生时槽位已被填充，不算失败。
        assert!(
            !matches!(*guard, WakeSlot::Pending(None)),
            "wake request never reached the pending slot within 5s"
        );
    }

    fn set_handler(&self, handler: WakeCallback) {
        let pending = {
            let mut guard = self
                .slot
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let prev = std::mem::replace(&mut *guard, WakeSlot::Registered(Arc::clone(&handler)));
            match prev {
                WakeSlot::Pending(action) => action,
                WakeSlot::Registered(_) => None,
            }
        };
        if let Some(action) = pending {
            handler(action);
        }
    }
}

/// 同目录单实例 RAII 守卫。
///
/// 持有底层内核锁与唤醒监听线程；`release()` 幂等，`Drop` 时自动调用 `release()`。
pub struct InstanceGuard {
    dispatcher: Arc<WakeDispatcher>,
    inner: Mutex<Option<platform::GuardInner>>,
    startup_warnings: Mutex<Vec<String>>,
}

impl InstanceGuard {
    fn new(
        dispatcher: Arc<WakeDispatcher>,
        inner: platform::GuardInner,
        startup_warnings: Vec<String>,
    ) -> Self {
        Self {
            dispatcher,
            inner: Mutex::new(Some(inner)),
            startup_warnings: Mutex::new(startup_warnings),
        }
    }

    fn noop(startup_warnings: Vec<String>) -> Self {
        Self {
            dispatcher: Arc::new(WakeDispatcher::new()),
            inner: Mutex::new(None),
            startup_warnings: Mutex::new(startup_warnings),
        }
    }

    /// 在全局日志器（如 `tauri_plugin_log`）初始化完成后补发启动期暂存的告警。
    pub fn flush_startup_warnings(&self) {
        let warnings = {
            let mut guard = self
                .startup_warnings
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            std::mem::take(&mut *guard)
        };
        for msg in warnings {
            log::warn!("{}", msg);
        }
    }

    /// 注册唤醒回调；若在注册前已收到过唤醒请求，注册完成后立即在锁外补发一次。
    pub fn set_wake_handler<F>(&self, handler: F)
    where
        F: Fn(WakeAction) + Send + Sync + 'static,
    {
        self.dispatcher.set_handler(Arc::new(handler));
    }

    /// 幂等释放单实例锁并同步停止监听线程（退出或重启前调用）。
    pub fn release(&self) {
        let taken = {
            let mut guard = self
                .inner
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.take()
        };
        if let Some(inner) = taken {
            inner.shutdown();
        }
    }
}

impl Drop for InstanceGuard {
    fn drop(&mut self) {
        self.release();
    }
}

/// 若当前进程通过重启交接参数或环境变量启动，等待被替换的旧 PID 退出（带上限超时）。
pub fn wait_for_replaced_process(replace_pid: Option<u32>) {
    let Some(pid) = replace_pid else {
        return;
    };
    if pid == 0 || pid == std::process::id() {
        return;
    }
    platform::wait_for_pid_exit(pid, REPLACE_WAIT_TIMEOUT_MS);
}

/// 在全局日志器尚未就绪的早退路径上留下可诊断记录（stderr + 独立诊断文件，避免与 `mxu-tauri.log` 竞争）。
fn record_early_diagnostic(data_dir: &Path, message: &str) {
    eprintln!("[single_instance] {}", message);
    let logs_dir = data_dir.join("debug");
    if std::fs::create_dir_all(&logs_dir).is_ok() {
        let log_path = logs_dir.join("single-instance.log");
        if let Ok(mut file) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(log_path)
        {
            use std::io::Write;
            let _ = writeln!(file, "[pid={}] {}", std::process::id(), message);
        }
    }
}

/// 提权前快速探测：若同目录已有实例在运行，发送唤醒信号（Windows 同时调用
/// `AllowSetForegroundWindow` 移交前台焦点权限）并返回 `true`；否则返回 `false`。
pub fn try_notify_existing(data_dir: &Path, autostart: bool) -> bool {
    let mut warnings = Vec::new();
    let identity = platform::ScopeIdentity::resolve(&mut warnings);
    let dir_hash = directory_scope_hash_with_salt(data_dir, identity.salt());
    let action = WakeAction::from_autostart(autostart);
    // 这条路径没有 InstanceGuard 可以挂告警，直接落诊断文件。
    for warning in &warnings {
        record_early_diagnostic(data_dir, warning);
    }
    match platform::try_notify_existing(&dir_hash, action) {
        platform::NotifyOutcome::Sent => true,
        platform::NotifyOutcome::NotRunning => false,
        platform::NotifyOutcome::Failed(err) => {
            record_early_diagnostic(data_dir, &err);
            false
        }
    }
}

/// 正式获取同目录单实例锁并启动唤醒监听线程；若锁已被占用则唤醒已有实例并返回 `HandedOff`。
///
/// 若因平台 I/O 异常无法建立单实例机制，暂存告警并降级放行（fail-open），避免阻断正常启动；
/// 调用方应在全局日志器就绪后调用 [`InstanceGuard::flush_startup_warnings`] 补发启动期告警。
pub fn acquire(data_dir: &Path, autostart: bool) -> AcquireOutcome {
    let mut warnings = Vec::new();
    let identity = platform::ScopeIdentity::resolve(&mut warnings);
    let dir_hash = directory_scope_hash_with_salt(data_dir, identity.salt());
    let action = WakeAction::from_autostart(autostart);
    let dispatcher = Arc::new(WakeDispatcher::new());
    match platform::acquire(&dir_hash, &identity, action, Arc::clone(&dispatcher), &mut warnings) {
        platform::PlatformAcquire::Acquired(inner) => {
            AcquireOutcome::Acquired(InstanceGuard::new(dispatcher, inner, warnings))
        }
        platform::PlatformAcquire::HandedOff(diag) => {
            if let Some(msg) = diag {
                record_early_diagnostic(data_dir, &msg);
            }
            AcquireOutcome::HandedOff
        }
        platform::PlatformAcquire::Degraded(err) => {
            warnings.push(format!(
                "Single instance lock unavailable, continuing without lock: {}",
                err
            ));
            AcquireOutcome::Acquired(InstanceGuard::noop(warnings))
        }
    }
}

fn normalize_dir_for_hash(path: &Path) -> String {
    let resolved = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    normalize_path_string(&resolved.to_string_lossy(), cfg!(windows))
}

fn normalize_path_string(raw: &str, windows_rules: bool) -> String {
    if windows_rules {
        let stripped = raw
            .strip_prefix(r"\\?\UNC\")
            .map(|rest| format!(r"\\{rest}"))
            .or_else(|| raw.strip_prefix(r"\\?\").map(str::to_owned))
            .unwrap_or_else(|| raw.to_owned());
        let unified = stripped.replace('/', r"\");
        let trimmed = unified.trim_end_matches('\\');
        if trimmed.len() == 2 && trimmed.ends_with(':') {
            format!("{}\\", trimmed.to_ascii_lowercase())
        } else {
            trimmed.to_ascii_lowercase()
        }
    } else {
        let trimmed = raw.trim_end_matches('/');
        if trimmed.is_empty() {
            "/".to_string()
        } else {
            trimmed.to_string()
        }
    }
}

fn directory_scope_hash_with_salt(data_dir: &Path, salt: &str) -> String {
    let normalized = normalize_dir_for_hash(data_dir);
    let mut hasher = Sha256::new();
    hasher.update(normalized.as_bytes());
    // 目录 + 当前用户：Windows 命名管道 DACL 只放行创建者，混入用户标识可避免共享安装目录下
    // 其他系统账户被 ERROR_ACCESS_DENIED 挡死而无法启动（Unix 运行目录本身已按 UID 隔离）。
    // 目录与用户标识之间补一个 0 字节分隔；不写字面 NUL，避免 Git/grep 把本源文件当成二进制。
    hasher.update([0u8]);
    hasher.update(salt.as_bytes());
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(16);
    for byte in &digest[..8] {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{byte:02x}");
    }
    hex
}

#[cfg(windows)]
pub fn directory_key(data_dir: &Path) -> String {
    directory_scope_hash_with_salt(data_dir, "webview2-profile")
}

#[cfg(test)]
fn directory_scope_hash(data_dir: &Path) -> String {
    let mut warnings = Vec::new();
    let identity = platform::ScopeIdentity::resolve(&mut warnings);
    directory_scope_hash_with_salt(data_dir, identity.salt())
}

#[cfg(windows)]
mod platform {
    use super::{WakeAction, WakeDispatcher};
    use std::ffi::{c_void, OsStr};
    use std::os::windows::ffi::OsStrExt;
    use std::ptr;
    use std::sync::Arc;
    use std::thread::JoinHandle;

    const INVALID_HANDLE_VALUE: *mut c_void = -1isize as *mut c_void;
    const PIPE_ACCESS_DUPLEX: u32 = 0x0000_0003;
    const FILE_FLAG_FIRST_PIPE_INSTANCE: u32 = 0x0008_0000;
    const FILE_FLAG_OVERLAPPED: u32 = 0x4000_0000;
    const PIPE_TYPE_BYTE: u32 = 0x0000_0000;
    const PIPE_READMODE_BYTE: u32 = 0x0000_0000;
    const PIPE_WAIT: u32 = 0x0000_0000;
    const PIPE_REJECT_REMOTE_CLIENTS: u32 = 0x0000_0008;

    const GENERIC_READ: u32 = 0x8000_0000;
    const GENERIC_WRITE: u32 = 0x4000_0000;
    const OPEN_EXISTING: u32 = 3;
    const SYNCHRONIZE: u32 = 0x0010_0000;
    const TOKEN_QUERY: u32 = 0x0008;
    const TOKEN_USER_CLASS: u32 = 1;
    const SDDL_REVISION_1: u32 = 1;

    const ERROR_FILE_NOT_FOUND: u32 = 2;
    const ERROR_ACCESS_DENIED: u32 = 5;
    const ERROR_BROKEN_PIPE: u32 = 109;
    const ERROR_PIPE_BUSY: u32 = 231;
    const ERROR_NO_DATA: u32 = 232;
    const ERROR_PIPE_CONNECTED: u32 = 535;
    const ERROR_IO_PENDING: u32 = 997;
    const ERROR_PIPE_NOT_CONNECTED: u32 = 233;
    /// WaitNamedPipeW 的“不等待”超时值，只用于探测管道是否存在。
    const NMPWAIT_NOWAIT: u32 = 1;

    const WAIT_OBJECT_0: u32 = 0;
    const INFINITE: u32 = 0xFFFF_FFFF;

    const READ_TIMEOUT_MS: u32 = 2_000;
    const CONNECT_WAIT_MS: u32 = 1_000;

    #[repr(C)]
    struct Overlapped {
        internal: usize,
        internal_high: usize,
        offset: u32,
        offset_high: u32,
        h_event: *mut c_void,
    }

    impl Overlapped {
        fn with_event(event: *mut c_void) -> Self {
            Self {
                internal: 0,
                internal_high: 0,
                offset: 0,
                offset_high: 0,
                h_event: event,
            }
        }
    }

    #[repr(C)]
    struct SecurityAttributes {
        n_length: u32,
        lp_security_descriptor: *mut c_void,
        b_inherit_handle: i32,
    }

    #[repr(C)]
    struct SidAndAttributes {
        sid: *mut c_void,
        attributes: u32,
    }

    #[repr(C)]
    struct TokenUser {
        user: SidAndAttributes,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateNamedPipeW(
            lp_name: *const u16,
            dw_open_mode: u32,
            dw_pipe_mode: u32,
            n_max_instances: u32,
            n_out_buffer_size: u32,
            n_in_buffer_size: u32,
            n_default_time_out: u32,
            lp_security_attributes: *const SecurityAttributes,
        ) -> *mut c_void;
        fn ConnectNamedPipe(h_named_pipe: *mut c_void, lp_overlapped: *mut Overlapped) -> i32;
        fn DisconnectNamedPipe(h_named_pipe: *mut c_void) -> i32;
        fn WaitNamedPipeW(lp_named_pipe_name: *const u16, n_time_out: u32) -> i32;
        fn GetNamedPipeServerProcessId(pipe: *mut c_void, server_pid: *mut u32) -> i32;
        fn CreateFileW(
            lp_file_name: *const u16,
            dw_desired_access: u32,
            dw_share_mode: u32,
            lp_security_attributes: *const SecurityAttributes,
            dw_creation_disposition: u32,
            dw_flags_and_attributes: u32,
            h_template_file: *mut c_void,
        ) -> *mut c_void;
        fn ReadFile(
            h_file: *mut c_void,
            lp_buffer: *mut u8,
            n_number_of_bytes_to_read: u32,
            lp_number_of_bytes_read: *mut u32,
            lp_overlapped: *mut Overlapped,
        ) -> i32;
        fn WriteFile(
            h_file: *mut c_void,
            lp_buffer: *const u8,
            n_number_of_bytes_to_write: u32,
            lp_number_of_bytes_written: *mut u32,
            lp_overlapped: *mut Overlapped,
        ) -> i32;
        fn CancelIoEx(h_file: *mut c_void, lp_overlapped: *mut Overlapped) -> i32;
        fn GetOverlappedResult(
            h_file: *mut c_void,
            lp_overlapped: *mut Overlapped,
            lp_number_of_bytes_transferred: *mut u32,
            b_wait: i32,
        ) -> i32;
        fn CreateEventW(
            lp_event_attributes: *mut c_void,
            b_manual_reset: i32,
            b_initial_state: i32,
            lp_name: *const u16,
        ) -> *mut c_void;
        fn SetEvent(h_event: *mut c_void) -> i32;
        fn ResetEvent(h_event: *mut c_void) -> i32;
        fn WaitForSingleObject(h_handle: *mut c_void, dw_milliseconds: u32) -> u32;
        fn WaitForMultipleObjects(
            n_count: u32,
            lp_handles: *const *mut c_void,
            b_wait_all: i32,
            dw_milliseconds: u32,
        ) -> u32;
        fn OpenProcess(
            dw_desired_access: u32,
            b_inherit_handle: i32,
            dw_process_id: u32,
        ) -> *mut c_void;
        fn GetCurrentProcess() -> *mut c_void;
        fn CloseHandle(h_object: *mut c_void) -> i32;
        fn LocalFree(h_mem: *mut c_void) -> *mut c_void;
        fn GetLastError() -> u32;
    }

    #[link(name = "advapi32")]
    extern "system" {
        fn OpenProcessToken(
            process_handle: *mut c_void,
            desired_access: u32,
            token_handle: *mut *mut c_void,
        ) -> i32;
        fn GetTokenInformation(
            token_handle: *mut c_void,
            token_information_class: u32,
            token_information: *mut c_void,
            token_information_length: u32,
            return_length: *mut u32,
        ) -> i32;
        fn ConvertSidToStringSidW(sid: *mut c_void, string_sid: *mut *mut u16) -> i32;
        fn ConvertStringSecurityDescriptorToSecurityDescriptorW(
            string_security_descriptor: *const u16,
            string_sd_revision: u32,
            security_descriptor: *mut *mut c_void,
            security_descriptor_size: *mut u32,
        ) -> i32;
    }

    #[link(name = "user32")]
    extern "system" {
        fn AllowSetForegroundWindow(dw_process_id: u32) -> i32;
    }

    struct OwnedHandle(*mut c_void);

    // SAFETY: Win32 内核对象句柄（Pipe / Event / Process）可在线程间安全转移所有权。
    unsafe impl Send for OwnedHandle {}

    impl OwnedHandle {
        fn from_raw(raw: *mut c_void) -> Option<Self> {
            if raw.is_null() || raw == INVALID_HANDLE_VALUE {
                None
            } else {
                Some(Self(raw))
            }
        }

        fn raw(&self) -> *mut c_void {
            self.0
        }
    }

    impl Drop for OwnedHandle {
        fn drop(&mut self) {
            unsafe {
                let _ = CloseHandle(self.0);
            }
        }
    }

    struct EventHandle(OwnedHandle);

    // SAFETY: Win32 Event 内核对象句柄支持跨线程并发调用 SetEvent / WaitForMultipleObjects，
    // 且底层 CloseHandle 仅在最后一个 Arc<EventHandle> 释放时执行。
    unsafe impl Sync for EventHandle {}

    impl EventHandle {
        fn raw(&self) -> *mut c_void {
            self.0.raw()
        }
    }

    struct LocalAllocPtr(*mut c_void);

    impl Drop for LocalAllocPtr {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    let _ = LocalFree(self.0);
                }
            }
        }
    }

    pub enum NotifyOutcome {
        Sent,
        NotRunning,
        Failed(String),
    }

    pub enum PlatformAcquire {
        Acquired(GuardInner),
        HandedOff(Option<String>),
        Degraded(String),
    }

    pub struct ScopeIdentity {
        sid: Option<String>,
    }

    impl ScopeIdentity {
        pub fn resolve(warnings: &mut Vec<String>) -> Self {
            let sid = current_user_sid_string();
            if sid.is_none() {
                warnings.push(
                    "Single instance: failed to read the current user SID; falling back to a folder-only scope"
                        .to_string(),
                );
            }
            Self { sid }
        }

        pub fn salt(&self) -> &str {
            self.sid.as_deref().unwrap_or("")
        }
    }

    pub struct GuardInner {
        shutdown_event: Arc<EventHandle>,
        worker: Option<JoinHandle<()>>,
    }

    impl GuardInner {
        pub fn shutdown(mut self) {
            unsafe {
                let _ = SetEvent(self.shutdown_event.raw());
            }
            if let Some(handle) = self.worker.take() {
                let _ = handle.join();
            }
        }
    }

    fn encode_wide(s: impl AsRef<OsStr>) -> Vec<u16> {
        s.as_ref().encode_wide().chain(std::iter::once(0)).collect()
    }

    fn pipe_name_wide(dir_hash: &str) -> Vec<u16> {
        encode_wide(format!(r"\\.\pipe\Obsyc-SI-{dir_hash}"))
    }

    fn current_user_sid_string() -> Option<String> {
        let mut raw_token: *mut c_void = ptr::null_mut();
        let ok = unsafe { OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut raw_token) };
        if ok == 0 {
            return None;
        }
        let token = OwnedHandle::from_raw(raw_token)?;

        let mut needed: u32 = 0;
        unsafe {
            let _ = GetTokenInformation(
                token.raw(),
                TOKEN_USER_CLASS,
                ptr::null_mut(),
                0,
                &mut needed,
            );
        }
        if needed == 0 {
            return None;
        }

        let word_len = (needed as usize).div_ceil(std::mem::size_of::<usize>());
        let mut buf = vec![0usize; word_len];
        let buf_bytes = (buf.len() * std::mem::size_of::<usize>()) as u32;
        let ok = unsafe {
            GetTokenInformation(
                token.raw(),
                TOKEN_USER_CLASS,
                buf.as_mut_ptr() as *mut c_void,
                buf_bytes,
                &mut needed,
            )
        };
        if ok == 0 || (needed as usize) < std::mem::size_of::<TokenUser>() {
            return None;
        }

        let sid = unsafe { std::ptr::read_unaligned(buf.as_ptr() as *const TokenUser).user.sid };
        if sid.is_null() {
            return None;
        }

        let mut sid_wide: *mut u16 = ptr::null_mut();
        if unsafe { ConvertSidToStringSidW(sid, &mut sid_wide) } == 0 || sid_wide.is_null() {
            return None;
        }
        let _sid_guard = LocalAllocPtr(sid_wide as *mut c_void);

        let mut len = 0usize;
        unsafe {
            while *sid_wide.add(len) != 0 {
                len += 1;
            }
            Some(String::from_utf16_lossy(std::slice::from_raw_parts(
                sid_wide, len,
            )))
        }
    }

    /// 构造仅允许当前用户（Medium 及以上 IL）、SYSTEM、Administrators 访问管道的安全描述符。
    fn build_pipe_security_descriptor(user_sid: Option<&str>) -> Option<LocalAllocPtr> {
        let user_sid = user_sid?;
        let sddl =
            format!("D:(A;;GA;;;SY)(A;;GA;;;BA)(A;;GRGW;;;{user_sid})S:(ML;;NW;;;ME)");
        let sddl_wide = encode_wide(sddl);
        let mut sd: *mut c_void = ptr::null_mut();
        let ok = unsafe {
            ConvertStringSecurityDescriptorToSecurityDescriptorW(
                sddl_wide.as_ptr(),
                SDDL_REVISION_1,
                &mut sd,
                ptr::null_mut(),
            )
        };
        if ok != 0 && !sd.is_null() {
            Some(LocalAllocPtr(sd))
        } else {
            None
        }
    }

    pub fn wait_for_pid_exit(pid: u32, timeout_ms: u32) {
        let raw = unsafe { OpenProcess(SYNCHRONIZE, 0, pid) };
        let Some(handle) = OwnedHandle::from_raw(raw) else {
            return;
        };
        unsafe {
            let _ = WaitForSingleObject(handle.raw(), timeout_ms);
        }
    }

    enum NotifyAttempt {
        Sent,
        NotFound,
        AccessDenied,
        Busy,
        OtherError(u32),
    }

    fn try_notify_once(pipe_wide: &[u16], action: WakeAction) -> NotifyAttempt {
        let raw = unsafe {
            CreateFileW(
                pipe_wide.as_ptr(),
                GENERIC_READ | GENERIC_WRITE,
                0,
                ptr::null(),
                OPEN_EXISTING,
                0,
                ptr::null_mut(),
            )
        };
        let Some(handle) = OwnedHandle::from_raw(raw) else {
            let err = unsafe { GetLastError() };
            return match err {
                ERROR_FILE_NOT_FOUND => NotifyAttempt::NotFound,
                ERROR_ACCESS_DENIED => NotifyAttempt::AccessDenied,
                // 233 = ERROR_PIPE_NOT_CONNECTED：服务端正好处在 Disconnect -> Connect 的间隙，
                // 属于瞬时状态，按 Busy 重试而不是当成“没人运行”。
                ERROR_PIPE_BUSY | ERROR_PIPE_NOT_CONNECTED => NotifyAttempt::Busy,
                other => NotifyAttempt::OtherError(other),
            };
        };

        let mut server_pid: u32 = 0;
        if unsafe { GetNamedPipeServerProcessId(handle.raw(), &mut server_pid) } != 0
            && server_pid != 0
        {
            unsafe {
                let _ = AllowSetForegroundWindow(server_pid);
            }
        }

        let payload = [action.to_byte()];
        let mut written: u32 = 0;
        let write_ok = unsafe {
            WriteFile(
                handle.raw(),
                payload.as_ptr(),
                1,
                &mut written,
                ptr::null_mut(),
            )
        };
        if write_ok != 0 && written != 1 {
            // 同步句柄上写 1 字节不可能短写；真出现说明连接状态异常，交给上层重试。
            return NotifyAttempt::Busy;
        }
        if write_ok == 0 {
            // GetLastError 必须早于 CloseHandle：关句柄会覆盖线程的 last-error。
            let err = unsafe { GetLastError() };
            drop(handle);
            return match err {
                ERROR_BROKEN_PIPE | ERROR_NO_DATA | ERROR_PIPE_NOT_CONNECTED => {
                    if notify_target_gone(pipe_wide) {
                        NotifyAttempt::NotFound
                    } else {
                        NotifyAttempt::Busy
                    }
                }
                other => NotifyAttempt::OtherError(other),
            };
        }

        // 不调用 FlushFileBuffers：字节模式管道写入的内核缓冲区在客户端关闭句柄后依然可读，
        // 而同步句柄上的 FlushFileBuffers 会一直阻塞到服务端读完，服务端一旦卡住就会把第二次
        // 启动的进程挂死在“无窗口也无日志”的状态里。
        NotifyAttempt::Sent
    }

    /// 唤醒字节写成功后再确认管道对象仍存在：若旧实例刚关闭服务端管道句柄进入退出尾声，
    /// 及时退回外层重抢锁，避免新旧实例一起消失。
    /// NMPWAIT_NOWAIT 不阻塞、也不占用连接实例，只做存在性探测。
    fn notify_target_gone(pipe_wide: &[u16]) -> bool {
        if unsafe { WaitNamedPipeW(pipe_wide.as_ptr(), NMPWAIT_NOWAIT) } != 0 {
            return false;
        }
        unsafe { GetLastError() == ERROR_FILE_NOT_FOUND }
    }

    fn sent_outcome(pipe_wide: &[u16]) -> NotifyOutcome {
        if notify_target_gone(pipe_wide) {
            NotifyOutcome::NotRunning
        } else {
            NotifyOutcome::Sent
        }
    }

    pub fn try_notify_existing(dir_hash: &str, action: WakeAction) -> NotifyOutcome {
        let pipe_wide = pipe_name_wide(dir_hash);
        match try_notify_once(&pipe_wide, action) {
            NotifyAttempt::Sent => sent_outcome(&pipe_wide),
            NotifyAttempt::Busy => {
                if unsafe { WaitNamedPipeW(pipe_wide.as_ptr(), CONNECT_WAIT_MS) } != 0 {
                    match try_notify_once(&pipe_wide, action) {
                        NotifyAttempt::Sent => sent_outcome(&pipe_wide),
                        NotifyAttempt::NotFound => NotifyOutcome::NotRunning,
                        NotifyAttempt::AccessDenied => NotifyOutcome::Failed(
                            "Single instance pipe access denied (possible cross-account elevated instance)"
                                .to_string(),
                        ),
                        NotifyAttempt::Busy => NotifyOutcome::Failed(
                            "Single instance pipe remained busy after wait".to_string(),
                        ),
                        NotifyAttempt::OtherError(err) => NotifyOutcome::Failed(format!(
                            "Single instance notify retry failed with win32 error {err}"
                        )),
                    }
                } else {
                    let err = unsafe { GetLastError() };
                    if err == ERROR_FILE_NOT_FOUND {
                        NotifyOutcome::NotRunning
                    } else {
                        NotifyOutcome::Failed(format!(
                            "WaitNamedPipeW failed with win32 error {err}"
                        ))
                    }
                }
            }
            NotifyAttempt::AccessDenied => NotifyOutcome::Failed(
                "Single instance pipe access denied (possible cross-account elevated instance)"
                    .to_string(),
            ),
            NotifyAttempt::NotFound => NotifyOutcome::NotRunning,
            NotifyAttempt::OtherError(err) => NotifyOutcome::Failed(format!(
                "Single instance notify failed with win32 error {err}"
            )),
        }
    }

    fn cancel_and_reclaim_overlapped(pipe: *mut c_void, overlapped: &mut Overlapped) {
        unsafe {
            let _ = CancelIoEx(pipe, overlapped);
            let mut transferred: u32 = 0;
            // 必须 bWait = 1，等待内核彻底归还栈上 OVERLAPPED 所有权后才允许离开作用域。
            let _ = GetOverlappedResult(pipe, overlapped, &mut transferred, 1);
        }
    }

    enum ReadWake {
        Byte(u8),
        NoData,
        Shutdown,
    }

    /// 异步读取单字节唤醒载荷。
    fn read_wake_byte(
        pipe: *mut c_void,
        io_event: *mut c_void,
        shutdown_event: *mut c_void,
    ) -> ReadWake {
        unsafe {
            let _ = ResetEvent(io_event);
        }
        let mut overlapped = Overlapped::with_event(io_event);
        let mut buf = [0u8; 1];

        // Overlapped ReadFile 规范要求 lpNumberOfBytesRead 传 NULL，统一由 GetOverlappedResult 获取字节数。
        let ok = unsafe { ReadFile(pipe, buf.as_mut_ptr(), 1, ptr::null_mut(), &mut overlapped) };
        if ok != 0 {
            let mut transferred: u32 = 0;
            let res = unsafe { GetOverlappedResult(pipe, &mut overlapped, &mut transferred, 1) };
            return if res != 0 && transferred == 1 {
                ReadWake::Byte(buf[0])
            } else {
                ReadWake::NoData
            };
        }

        let err = unsafe { GetLastError() };
        if err != ERROR_IO_PENDING {
            return ReadWake::NoData;
        }

        let handles = [shutdown_event, io_event];
        let wait = unsafe { WaitForMultipleObjects(2, handles.as_ptr(), 0, READ_TIMEOUT_MS) };
        if wait == WAIT_OBJECT_0 {
            cancel_and_reclaim_overlapped(pipe, &mut overlapped);
            return ReadWake::Shutdown;
        }
        if wait == WAIT_OBJECT_0 + 1 {
            let mut transferred: u32 = 0;
            let res = unsafe { GetOverlappedResult(pipe, &mut overlapped, &mut transferred, 1) };
            return if res != 0 && transferred == 1 {
                ReadWake::Byte(buf[0])
            } else {
                ReadWake::NoData
            };
        }
        cancel_and_reclaim_overlapped(pipe, &mut overlapped);
        ReadWake::NoData
    }

    fn run_listener(
        pipe: OwnedHandle,
        io_event: OwnedHandle,
        shutdown_event: Arc<EventHandle>,
        dispatcher: Arc<WakeDispatcher>,
    ) {
        let handles = [shutdown_event.raw(), io_event.raw()];
        loop {
            unsafe {
                let _ = ResetEvent(io_event.raw());
            }
            let mut overlapped = Overlapped::with_event(io_event.raw());
            let connected = unsafe { ConnectNamedPipe(pipe.raw(), &mut overlapped) };

            if connected == 0 {
                let err = unsafe { GetLastError() };
                match err {
                    // 客户端连接后立即关闭时 ConnectNamedPipe 会报 ERROR_NO_DATA，管道仍然可用，
                    // 必须继续监听而不是退出，否则一次瞬态失败会永久失去单实例保护。
                    ERROR_PIPE_CONNECTED | ERROR_NO_DATA => {}
                    ERROR_IO_PENDING => {
                        let wait =
                            unsafe { WaitForMultipleObjects(2, handles.as_ptr(), 0, INFINITE) };
                        if wait != WAIT_OBJECT_0 + 1 {
                            cancel_and_reclaim_overlapped(pipe.raw(), &mut overlapped);
                            break;
                        }
                        let mut transferred: u32 = 0;
                        if unsafe {
                            GetOverlappedResult(pipe.raw(), &mut overlapped, &mut transferred, 1)
                        } == 0
                        {
                            let err = unsafe { GetLastError() };
                            if err != ERROR_NO_DATA {
                                unsafe {
                                    let _ = DisconnectNamedPipe(pipe.raw());
                                }
                                continue;
                            }
                        }
                    }
                    other => {
                        log::error!(
                            "Single instance listener stopped by ConnectNamedPipe error {}; same-folder protection is disabled until restart",
                            other
                        );
                        break;
                    }
                }
            }

            let outcome = read_wake_byte(pipe.raw(), io_event.raw(), shutdown_event.raw());
            unsafe {
                let _ = DisconnectNamedPipe(pipe.raw());
            }
            match outcome {
                ReadWake::Shutdown => break,
                ReadWake::Byte(byte) => dispatcher.dispatch(WakeAction::from_byte(byte)),
                ReadWake::NoData => {}
            }
        }
    }

    pub fn acquire(
        dir_hash: &str,
        identity: &ScopeIdentity,
        action: WakeAction,
        dispatcher: Arc<WakeDispatcher>,
        warnings: &mut Vec<String>,
    ) -> PlatformAcquire {
        let pipe_wide = pipe_name_wide(dir_hash);
        let sd_guard = build_pipe_security_descriptor(identity.sid.as_deref());
        let sa = SecurityAttributes {
            n_length: std::mem::size_of::<SecurityAttributes>() as u32,
            lp_security_descriptor: sd_guard.as_ref().map_or(ptr::null_mut(), |g| g.0),
            b_inherit_handle: 0,
        };
        if sd_guard.is_none() {
            warnings.push(
                "Single instance: failed to build cross-IL SDDL, falling back to default DACL"
                    .to_string(),
            );
        }

        let mut acquired_pipe = None;
        for round in 0..3 {
            let raw_pipe = unsafe {
                CreateNamedPipeW(
                    pipe_wide.as_ptr(),
                    PIPE_ACCESS_DUPLEX | FILE_FLAG_FIRST_PIPE_INSTANCE | FILE_FLAG_OVERLAPPED,
                    PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS,
                    1,
                    64,
                    64,
                    0,
                    &sa,
                )
            };
            if let Some(pipe) = OwnedHandle::from_raw(raw_pipe) {
                acquired_pipe = Some(pipe);
                break;
            }

            let err = unsafe { GetLastError() };
            if err != ERROR_ACCESS_DENIED && err != ERROR_PIPE_BUSY {
                return PlatformAcquire::Degraded(format!(
                    "CreateNamedPipeW failed: win32 error {err}"
                ));
            }

            // 另一同目录实例可能刚抢先创建了管道，也可能恰在此刻退出释放管道。
            let mut saw_not_found = false;
            let mut last_detail: Option<String> = None;
            for _ in 0..5 {
                match try_notify_once(&pipe_wide, action) {
                    NotifyAttempt::Sent => {
                        if notify_target_gone(&pipe_wide) {
                            // 唤醒已送达但目标随后消失（正在退出）：退到外层重抢锁。
                            saw_not_found = true;
                            break;
                        }
                        return PlatformAcquire::HandedOff(None);
                    }
                    NotifyAttempt::AccessDenied => {
                        return PlatformAcquire::HandedOff(Some(
                            "Single instance lock held by inaccessible instance (error 5)"
                                .to_string(),
                        ));
                    }
                    NotifyAttempt::Busy => {
                        let _ = unsafe { WaitNamedPipeW(pipe_wide.as_ptr(), 200) };
                    }
                    NotifyAttempt::NotFound => {
                        // 旧实例刚关闭管道（WaitNamedPipeW 对不存在的管道会立刻返回 FALSE），
                        // 跳出通知循环并重试 CreateNamedPipeW 接管，避免双双退出。
                        saw_not_found = true;
                        break;
                    }
                    NotifyAttempt::OtherError(code) => {
                        last_detail = Some(format!("win32 error {code}"));
                        break;
                    }
                }
            }

            if saw_not_found {
                if round < 2 {
                    // 旧实例可能正在释放管道名，给一点时间再抢，避免紧循环空转后误判。
                    std::thread::sleep(std::time::Duration::from_millis(
                        20 * (round as u64 + 1),
                    ));
                    continue;
                }
                // 连续多轮 CreateNamedPipeW 失败但管道始终不存在，属于受限环境而非已有实例，按契约 fail-open。
                return PlatformAcquire::Degraded(format!(
                    "CreateNamedPipeW failed with win32 error {err} while pipe does not exist"
                ));
            }

            let detail = last_detail.unwrap_or_else(|| "pipe remained busy".to_string());
            return PlatformAcquire::HandedOff(Some(format!(
                "Single instance: pipe name is taken but the existing instance could not be woken ({detail}); exiting to avoid a second instance"
            )));
        }
        let Some(pipe) = acquired_pipe else {
            return PlatformAcquire::Degraded("CreateNamedPipeW exhausted retry rounds".to_string());
        };

        let Some(io_event) =
            OwnedHandle::from_raw(unsafe { CreateEventW(ptr::null_mut(), 1, 0, ptr::null()) })
        else {
            return PlatformAcquire::Degraded("CreateEventW(io_event) failed".to_string());
        };
        let Some(shutdown_event) =
            OwnedHandle::from_raw(unsafe { CreateEventW(ptr::null_mut(), 1, 0, ptr::null()) })
                .map(EventHandle)
        else {
            return PlatformAcquire::Degraded("CreateEventW(shutdown_event) failed".to_string());
        };
        let shutdown_event = Arc::new(shutdown_event);
        let worker_shutdown = Arc::clone(&shutdown_event);

        match std::thread::Builder::new()
            .name("obsyc-single-instance".to_string())
            .spawn(move || run_listener(pipe, io_event, worker_shutdown, dispatcher))
        {
            Ok(worker) => PlatformAcquire::Acquired(GuardInner {
                shutdown_event,
                worker: Some(worker),
            }),
            Err(err) => PlatformAcquire::Degraded(format!("spawn listener failed: {err}")),
        }
    }
}

#[cfg(unix)]
mod platform {
    use super::{WakeAction, WakeDispatcher};
    use std::fs::{File, OpenOptions};
    use std::io::{ErrorKind, Read, Write};
    use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt, PermissionsExt};
    use std::os::unix::io::{AsRawFd, FromRawFd, OwnedFd};
    use std::os::unix::net::{UnixListener, UnixStream};
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::thread::JoinHandle;
    use std::time::{Duration, Instant};

    const IO_TIMEOUT: Duration = Duration::from_secs(2);

    pub enum NotifyOutcome {
        Sent,
        NotRunning,
        Failed(String),
    }

    pub enum PlatformAcquire {
        Acquired(GuardInner),
        HandedOff(Option<String>),
        Degraded(String),
    }

    pub struct ScopeIdentity {
        salt: String,
    }

    impl ScopeIdentity {
        pub fn resolve(_warnings: &mut Vec<String>) -> Self {
            Self {
                salt: format!("uid-{}", current_uid()),
            }
        }

        pub fn salt(&self) -> &str {
            &self.salt
        }
    }

    pub struct GuardInner {
        shutdown_write: OwnedFd,
        worker: Option<JoinHandle<()>>,
        sock_path: PathBuf,
        // 保持 .lock 文件句柄存活直至 shutdown 完成，且绝不删除 .lock 文件避免 inode 分裂。
        _lock_file: File,
    }

    impl GuardInner {
        pub fn shutdown(mut self) {
            let byte = [1u8];
            unsafe {
                let _ = libc::write(
                    self.shutdown_write.as_raw_fd(),
                    byte.as_ptr() as *const libc::c_void,
                    1,
                );
            }
            if let Some(handle) = self.worker.take() {
                let _ = handle.join();
            }
            let _ = std::fs::remove_file(&self.sock_path);
        }
    }

    fn current_uid() -> u32 {
        unsafe { libc::geteuid() }
    }

    // macOS sockaddr_un.sun_path 上限为 104 字节（含 NUL），保留安全余量。
    const MAX_SOCK_PATH_BYTES: usize = 99;

    fn is_safe_user_dir(path: &Path, uid: u32, require_private_mode: bool) -> bool {
        let Ok(meta) = std::fs::symlink_metadata(path) else {
            return false;
        };
        if !meta.file_type().is_dir() || meta.uid() != uid {
            return false;
        }
        if require_private_mode && (meta.mode() & 0o077) != 0 {
            return false;
        }
        true
    }

    fn ensure_private_user_dir(dir: &Path, uid: u32) -> Result<PathBuf, String> {
        if !dir.exists() {
            let mut builder = std::fs::DirBuilder::new();
            builder.mode(0o700);
            if let Err(err) = builder.create(dir) {
                if err.kind() != ErrorKind::AlreadyExists {
                    return Err(format!("create runtime dir {:?} failed: {}", dir, err));
                }
            }
        }
        if !is_safe_user_dir(dir, uid, true) {
            return Err(format!(
                "runtime dir {:?} failed owner/permission verification",
                dir
            ));
        }
        Ok(dir.to_path_buf())
    }

    fn sock_path_fits(base: &Path, dir_hash: &str) -> bool {
        base.join(format!("mp-{dir_hash}.sock"))
            .as_os_str()
            .len()
            <= MAX_SOCK_PATH_BYTES
    }

    fn runtime_dir(dir_hash: &str) -> Result<PathBuf, String> {
        let uid = current_uid();
        if let Some(xdg) = std::env::var_os("XDG_RUNTIME_DIR") {
            let xdg_path = PathBuf::from(xdg);
            if is_safe_user_dir(&xdg_path, uid, false) && sock_path_fits(&xdg_path, dir_hash) {
                return Ok(xdg_path);
            }
        }

        let temp_candidate = std::env::temp_dir().join(format!("mp-{uid}"));
        if sock_path_fits(&temp_candidate, dir_hash) {
            if let Ok(dir) = ensure_private_user_dir(&temp_candidate, uid) {
                return Ok(dir);
            }
        }

        let fallback = PathBuf::from(format!("/tmp/mp-{uid}"));
        ensure_private_user_dir(&fallback, uid)
    }

    pub(super) fn lock_and_sock_paths(dir_hash: &str) -> Result<(PathBuf, PathBuf), String> {
        let base = runtime_dir(dir_hash)?;
        Ok((
            base.join(format!("mp-{dir_hash}.lock")),
            base.join(format!("mp-{dir_hash}.sock")),
        ))
    }

    fn make_cloexec_pipe() -> Result<(OwnedFd, OwnedFd), String> {
        let mut fds = [0i32; 2];
        if unsafe { libc::pipe(fds.as_mut_ptr()) } != 0 {
            return Err(format!("pipe() failed: {}", std::io::Error::last_os_error()));
        }
        for fd in fds {
            unsafe {
                let flags = libc::fcntl(fd, libc::F_GETFD);
                if flags >= 0 {
                    let _ = libc::fcntl(fd, libc::F_SETFD, flags | libc::FD_CLOEXEC);
                }
            }
        }
        // SAFETY: pipe() 成功返回两个新打开的独占文件描述符。
        unsafe { Ok((OwnedFd::from_raw_fd(fds[0]), OwnedFd::from_raw_fd(fds[1]))) }
    }

    pub fn wait_for_pid_exit(pid: u32, timeout_ms: u32) {
        if pid > i32::MAX as u32 {
            return;
        }
        let target = pid as libc::pid_t;
        let deadline = Instant::now() + Duration::from_millis(u64::from(timeout_ms));
        while Instant::now() < deadline {
            let rc = unsafe { libc::kill(target, 0) };
            if rc != 0 {
                let err = std::io::Error::last_os_error().raw_os_error();
                // 只有 ESRCH（进程已不存在）才算退出；EPERM 表示进程仍存活只是无权探测，
                // 必须继续等到超时，避免重启交接在旧实例尚未释放锁时提前抢锁。
                if err == Some(libc::ESRCH) {
                    return;
                }
            }
            std::thread::sleep(Duration::from_millis(25));
        }
    }

    fn send_wake_to_socket(sock_path: &Path, action: WakeAction) -> Result<(), ErrorKind> {
        let mut stream = UnixStream::connect(sock_path).map_err(|e| e.kind())?;
        let _ = stream.set_write_timeout(Some(IO_TIMEOUT));
        stream.write_all(&[action.to_byte()]).map_err(|e| e.kind())
    }

    /// 唤醒字节写成功后再连一次：旧实例可能已经停止监听但 socket 文件还没被清理，
    /// 此时若直接退出，新旧实例会一起消失。
    fn sock_target_gone(sock_path: &Path) -> bool {
        match UnixStream::connect(sock_path) {
            Ok(stream) => {
                drop(stream);
                false
            }
            Err(err) => matches!(err.kind(), ErrorKind::NotFound | ErrorKind::ConnectionRefused),
        }
    }

    pub fn try_notify_existing(dir_hash: &str, action: WakeAction) -> NotifyOutcome {
        let Ok((_, sock_path)) = lock_and_sock_paths(dir_hash) else {
            return NotifyOutcome::NotRunning;
        };
        match send_wake_to_socket(&sock_path, action) {
            Ok(()) => {
                if sock_target_gone(&sock_path) {
                    NotifyOutcome::NotRunning
                } else {
                    NotifyOutcome::Sent
                }
            }
            Err(ErrorKind::NotFound | ErrorKind::ConnectionRefused) => NotifyOutcome::NotRunning,
            Err(
                ErrorKind::BrokenPipe | ErrorKind::ConnectionReset | ErrorKind::ConnectionAborted,
            ) => NotifyOutcome::NotRunning,
            Err(kind) => NotifyOutcome::Failed(format!(
                "Single instance unix notify failed: {:?}",
                kind
            )),
        }
    }

    fn run_listener(
        listener: UnixListener,
        shutdown_read: OwnedFd,
        dispatcher: Arc<WakeDispatcher>,
    ) {
        let _ = listener.set_nonblocking(true);
        let mut pfds = [
            libc::pollfd {
                fd: listener.as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            },
            libc::pollfd {
                fd: shutdown_read.as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            },
        ];

        'outer: loop {
            pfds[0].revents = 0;
            pfds[1].revents = 0;
            let rc = unsafe { libc::poll(pfds.as_mut_ptr(), 2, -1) };
            if rc < 0 {
                let err = std::io::Error::last_os_error();
                if err.kind() == ErrorKind::Interrupted {
                    continue;
                }
                break;
            }
            if (pfds[1].revents
                & (libc::POLLIN | libc::POLLHUP | libc::POLLERR | libc::POLLNVAL))
                != 0
            {
                break;
            }
            if (pfds[0].revents & (libc::POLLERR | libc::POLLHUP | libc::POLLNVAL)) != 0 {
                log::error!(
                    "Single instance unix listener poll error (revents={}); stopping listener",
                    pfds[0].revents
                );
                break;
            }
            if (pfds[0].revents & libc::POLLIN) != 0 {
                loop {
                    match listener.accept() {
                        Ok((mut stream, _)) => {
                            let _ = stream.set_nonblocking(false);
                            let _ = stream.set_read_timeout(Some(IO_TIMEOUT));
                            let mut buf = [0u8; 1];
                            if stream.read_exact(&mut buf).is_ok() {
                                dispatcher.dispatch(WakeAction::from_byte(buf[0]));
                            }
                        }
                        Err(err) if err.kind() == ErrorKind::WouldBlock => break,
                        Err(err)
                            if matches!(
                                err.kind(),
                                ErrorKind::Interrupted
                                    | ErrorKind::ConnectionAborted
                                    | ErrorKind::ConnectionReset
                            ) =>
                        {
                            continue;
                        }
                        Err(err) => {
                            log::error!("Single instance unix listener accept failed: {}", err);
                            break 'outer;
                        }
                    }
                }
            }
        }
    }

    pub fn acquire(
        dir_hash: &str,
        _identity: &ScopeIdentity,
        action: WakeAction,
        dispatcher: Arc<WakeDispatcher>,
        _warnings: &mut Vec<String>,
    ) -> PlatformAcquire {
        let (lock_path, sock_path) = match lock_and_sock_paths(dir_hash) {
            Ok(paths) => paths,
            Err(err) => return PlatformAcquire::Degraded(err),
        };

        let lock_file = match OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .mode(0o600)
            .open(&lock_path)
        {
            Ok(file) => file,
            Err(err) => {
                return PlatformAcquire::Degraded(format!(
                    "open lock file {:?} failed: {}",
                    lock_path, err
                ));
            }
        };

        // OpenOptionsExt::mode 只在新建时生效；对旧版本遗留的 0644 锁文件再收紧一次。
        let _ = std::fs::set_permissions(&lock_path, std::fs::Permissions::from_mode(0o600));

        let mut locked = false;
        for round in 0..3 {
            let flock_rc =
                unsafe { libc::flock(lock_file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
            if flock_rc == 0 {
                locked = true;
                break;
            }

            let err = std::io::Error::last_os_error();
            if err.kind() != ErrorKind::WouldBlock {
                return PlatformAcquire::Degraded(format!("flock failed: {}", err));
            }

            // 另一进程刚持锁可能尚未完成 bind，或恰在此刻退出释放锁。
            let mut saw_missing_sock = false;
            let mut woke_but_gone = false;
            let mut last_err: Option<ErrorKind> = None;
            for attempt in 0..5 {
                match send_wake_to_socket(&sock_path, action) {
                    Ok(()) => {
                        if sock_target_gone(&sock_path) {
                            // 唤醒已送达但目标随后消失（正在退出）：退到外层重抢锁。
                            woke_but_gone = true;
                            saw_missing_sock = true;
                            break;
                        }
                        return PlatformAcquire::HandedOff(None);
                    }
                    Err(kind @ (ErrorKind::NotFound | ErrorKind::ConnectionRefused)) => {
                        last_err = Some(kind);
                        if attempt < 4 {
                            std::thread::sleep(Duration::from_millis(50));
                        } else {
                            saw_missing_sock = true;
                        }
                    }
                    Err(
                        kind @ (ErrorKind::BrokenPipe
                        | ErrorKind::ConnectionReset
                        | ErrorKind::ConnectionAborted),
                    ) => {
                        // 连接建好了却写不进去：对端在握手途中退出，与 Windows 的断管等价。
                        last_err = Some(kind);
                        saw_missing_sock = true;
                        break;
                    }
                    Err(kind) => {
                        last_err = Some(kind);
                        break;
                    }
                }
            }

            if saw_missing_sock && round < 2 {
                // 留一点时间让旧进程完成 GuardInner 析构释放 flock，避免无退避紧循环。
                std::thread::sleep(Duration::from_millis(20 * (round as u64 + 1)));
                continue;
            }
            return PlatformAcquire::HandedOff(Some(if woke_but_gone {
                "Single instance: the running instance was woken but exited before the handoff completed"
                    .to_string()
            } else {
                format!(
                    "Single instance: lock is held but the existing instance could not be woken ({:?}); exiting to avoid a second instance",
                    last_err
                )
            }));
        }
        if !locked {
            return PlatformAcquire::Degraded("flock exhausted retry rounds".to_string());
        }

        // 已持有排他锁，安全清理可能因上次崩溃遗留的失效 socket 文件。
        let _ = std::fs::remove_file(&sock_path);
        let listener = match UnixListener::bind(&sock_path) {
            Ok(l) => l,
            Err(err) => {
                return PlatformAcquire::Degraded(format!(
                    "bind unix socket {:?} failed: {}",
                    sock_path, err
                ));
            }
        };
        let _ = std::fs::set_permissions(&sock_path, std::fs::Permissions::from_mode(0o600));

        let (shutdown_read, shutdown_write) = match make_cloexec_pipe() {
            Ok(pair) => pair,
            Err(err) => {
                let _ = std::fs::remove_file(&sock_path);
                return PlatformAcquire::Degraded(err);
            }
        };

        match std::thread::Builder::new()
            .name("obsyc-single-instance".to_string())
            .spawn(move || run_listener(listener, shutdown_read, dispatcher))
        {
            Ok(worker) => PlatformAcquire::Acquired(GuardInner {
                shutdown_write,
                worker: Some(worker),
                sock_path,
                _lock_file: lock_file,
            }),
            Err(err) => {
                let _ = std::fs::remove_file(&sock_path);
                PlatformAcquire::Degraded(format!("spawn listener failed: {err}"))
            }
        }
    }
}

#[cfg(not(any(windows, unix)))]
mod platform {
    use super::{WakeAction, WakeDispatcher};
    use std::sync::Arc;

    pub enum NotifyOutcome {
        Sent,
        NotRunning,
        Failed(String),
    }

    pub enum PlatformAcquire {
        Acquired(GuardInner),
        HandedOff(Option<String>),
        Degraded(String),
    }

    pub struct ScopeIdentity;

    impl ScopeIdentity {
        pub fn resolve(_warnings: &mut Vec<String>) -> Self {
            Self
        }

        pub fn salt(&self) -> &str {
            ""
        }
    }

    pub struct GuardInner;

    impl GuardInner {
        pub fn shutdown(self) {}
    }

    pub fn wait_for_pid_exit(_pid: u32, _timeout_ms: u32) {}
    pub fn try_notify_existing(_dir_hash: &str, _action: WakeAction) -> NotifyOutcome {
        NotifyOutcome::NotRunning
    }
    pub fn acquire(
        _dir_hash: &str,
        _identity: &ScopeIdentity,
        _action: WakeAction,
        _dispatcher: Arc<WakeDispatcher>,
        _warnings: &mut Vec<String>,
    ) -> PlatformAcquire {
        PlatformAcquire::Degraded("unsupported platform".to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::mpsc;

    static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

    fn fresh_temp_dir(label: &str) -> PathBuf {
        let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "obsyc-si-test-{label}-{}-{seq}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn recv_wake(rx: &mpsc::Receiver<WakeAction>) -> WakeAction {
        rx.recv_timeout(std::time::Duration::from_secs(5))
            .expect("wake action must be delivered within 5s")
    }

    #[test]
    fn directory_hash_is_stable_and_normalized() {
        let dir_a = fresh_temp_dir("hash-a");
        let dir_b = fresh_temp_dir("hash-b");

        assert_eq!(directory_scope_hash(&dir_a), directory_scope_hash(&dir_a));
        assert_ne!(directory_scope_hash(&dir_a), directory_scope_hash(&dir_b));
        assert_eq!(directory_scope_hash(&dir_a).len(), 16);

        assert_eq!(
            normalize_path_string(r"\\?\C:\Games\Obsyc\", true),
            normalize_path_string(r"c:/games/obsyc", true)
        );
        assert_eq!(
            normalize_path_string("/opt/Obsyc/", false),
            normalize_path_string("/opt/Obsyc", false)
        );

        let _ = std::fs::remove_dir_all(&dir_a);
        let _ = std::fs::remove_dir_all(&dir_b);
    }

    #[test]
    fn wake_dispatcher_preserves_show_priority_and_delivers_outside_lock() {
        let dispatcher = Arc::new(WakeDispatcher::new());
        dispatcher.dispatch(WakeAction::ShowMainWindow);
        // IgnoreAutostart must not overwrite a pending ShowMainWindow.
        dispatcher.dispatch(WakeAction::IgnoreAutostart);

        let (tx, rx) = mpsc::channel();
        let d_clone = Arc::clone(&dispatcher);
        dispatcher.set_handler(Arc::new(move |action| {
            // Re-entering dispatcher inside callback verifies the lock was released first.
            if action == WakeAction::ShowMainWindow {
                drop(d_clone.slot.try_lock().expect("callback must run unlocked"));
            }
            tx.send(action).unwrap();
        }));

        assert_eq!(recv_wake(&rx), WakeAction::ShowMainWindow);

        dispatcher.dispatch(WakeAction::IgnoreAutostart);
        assert_eq!(recv_wake(&rx), WakeAction::IgnoreAutostart);

        // Reverse order: ShowMainWindow must upgrade a pending IgnoreAutostart.
        let dispatcher_rev = WakeDispatcher::new();
        dispatcher_rev.dispatch(WakeAction::IgnoreAutostart);
        dispatcher_rev.dispatch(WakeAction::ShowMainWindow);
        let (tx_rev, rx_rev) = mpsc::channel();
        dispatcher_rev.set_handler(Arc::new(move |action| {
            tx_rev.send(action).unwrap();
        }));
        assert_eq!(recv_wake(&rx_rev), WakeAction::ShowMainWindow);
    }

    #[test]
    fn same_dir_notifies_and_hands_off_while_different_dirs_coexist() {
        let dir_a = fresh_temp_dir("coexist-a");
        let dir_b = fresh_temp_dir("coexist-b");

        let guard_a = match acquire(&dir_a, false) {
            AcquireOutcome::Acquired(g) => g,
            AcquireOutcome::HandedOff => panic!("first acquire on dir_a should succeed"),
        };
        let guard_b = match acquire(&dir_b, false) {
            AcquireOutcome::Acquired(g) => g,
            AcquireOutcome::HandedOff => panic!("acquire on distinct dir_b should succeed"),
        };

        let (tx, rx) = mpsc::channel();
        guard_a.set_wake_handler(move |action| {
            tx.send(action).unwrap();
        });

        assert!(try_notify_existing(&dir_a, false));
        assert_eq!(recv_wake(&rx), WakeAction::ShowMainWindow);

        assert!(try_notify_existing(&dir_a, true));
        assert_eq!(recv_wake(&rx), WakeAction::IgnoreAutostart);

        // Concurrent acquire on the same directory must hand off and wake guard_a.
        assert!(matches!(acquire(&dir_a, false), AcquireOutcome::HandedOff));
        assert_eq!(recv_wake(&rx), WakeAction::ShowMainWindow);

        // Idempotent release allows immediate re-acquisition.
        guard_a.release();
        guard_a.release();
        assert!(!try_notify_existing(&dir_a, false));

        let guard_a2 = match acquire(&dir_a, false) {
            AcquireOutcome::Acquired(g) => g,
            AcquireOutcome::HandedOff => panic!("re-acquire after release should succeed"),
        };
        guard_a2.release();
        guard_b.release();

        cleanup_test_lock_file(&dir_a);
        cleanup_test_lock_file(&dir_b);
        let _ = std::fs::remove_dir_all(&dir_a);
        let _ = std::fs::remove_dir_all(&dir_b);
    }

    fn cleanup_test_lock_file(dir: &Path) {
        #[cfg(unix)]
        {
            let hash = directory_scope_hash(dir);
            if let Ok((lock_path, _)) = platform::lock_and_sock_paths(&hash) {
                let _ = std::fs::remove_file(lock_path);
            }
        }
        #[cfg(not(unix))]
        {
            let _ = dir;
        }
    }

    #[test]
    fn pending_wake_before_handler_registration_is_delivered_on_attach() {
        let dir = fresh_temp_dir("pending-wake");
        let guard = match acquire(&dir, false) {
            AcquireOutcome::Acquired(g) => g,
            AcquireOutcome::HandedOff => panic!("first acquire should succeed"),
        };

        assert!(try_notify_existing(&dir, false));
        // 确定性等待监听线程将唤醒写入 Pending 槽后再挂载回调，真正覆盖 Pending -> Registered 补发路径。
        guard.dispatcher.wait_until_pending();

        let (tx, rx) = mpsc::channel();
        guard.set_wake_handler(move |action| {
            let _ = tx.send(action);
        });
        assert_eq!(recv_wake(&rx), WakeAction::ShowMainWindow);

        guard.release();
        cleanup_test_lock_file(&dir);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// 真实跨进程验证：用同一个测试二进制的另一个进程发唤醒字节 / 抢锁，
    /// 覆盖 in-process 单测碰不到的 Win32 管道与 Unix socket 系统调用路径。
    #[test]
    fn cross_process_wake_and_handoff() {
        const CHILD_MODE_ENV: &str = "OBSYC_SI_TEST_CHILD_MODE";
        const CHILD_DIR_ENV: &str = "OBSYC_SI_TEST_CHILD_DIR";

        if let Ok(mode) = std::env::var(CHILD_MODE_ENV) {
            let dir = PathBuf::from(std::env::var(CHILD_DIR_ENV).expect("child dir env"));
            match mode.as_str() {
                "notify" => std::process::exit(if try_notify_existing(&dir, false) { 0 } else { 7 }),
                "acquire" => match acquire(&dir, false) {
                    AcquireOutcome::HandedOff => std::process::exit(0),
                    AcquireOutcome::Acquired(guard) => {
                        guard.release();
                        std::process::exit(8);
                    }
                },
                _ => std::process::exit(9),
            }
        }

        let dir = fresh_temp_dir("cross-process");
        let guard = match acquire(&dir, false) {
            AcquireOutcome::Acquired(g) => g,
            AcquireOutcome::HandedOff => panic!("first acquire should succeed"),
        };
        let (tx, rx) = mpsc::channel();
        guard.set_wake_handler(move |action| {
            let _ = tx.send(action);
        });

        let run_child = |mode: &str| {
            let out = std::process::Command::new(std::env::current_exe().expect("test binary path"))
                .args([
                    "--exact",
                    "single_instance::tests::cross_process_wake_and_handoff",
                ])
                .env(CHILD_MODE_ENV, mode)
                .env(CHILD_DIR_ENV, &dir)
                .output()
                .expect("spawn test child process");
            assert!(
                out.status.success(),
                "child mode={mode} failed: status={:?}, stdout={}, stderr={}",
                out.status,
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr),
            );
        };

        run_child("notify");
        assert_eq!(recv_wake(&rx), WakeAction::ShowMainWindow);

        run_child("acquire");
        assert_eq!(recv_wake(&rx), WakeAction::ShowMainWindow);

        guard.release();
        assert!(!try_notify_existing(&dir, false));
        cleanup_test_lock_file(&dir);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn wait_for_replaced_process_ignores_noop_and_exited_pids() {
        wait_for_replaced_process(None);
        wait_for_replaced_process(Some(0));
        wait_for_replaced_process(Some(std::process::id()));
        wait_for_replaced_process(Some(u32::MAX));

        #[cfg(unix)]
        {
            let mut child = std::process::Command::new("true").spawn().unwrap();
            let dead_pid = child.id();
            let _ = child.wait().unwrap();
            wait_for_replaced_process(Some(dead_pid));
        }
    }
}

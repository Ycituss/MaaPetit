//! 凭据键名安全校验、敏感缓冲区清零与 RAII 堆内存守卫。
//!
//! 本模块不依赖平台 FFI，可在所有目标平台编译并通过离线单元测试。

use std::ptr;
use std::sync::atomic::{compiler_fence, Ordering};

/// Windows Credential Manager 单个 Generic 凭据负载上限（`CRED_MAX_CREDENTIAL_BLOB_SIZE = 5 * 512`）。
#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
pub(crate) const MAX_BLOB_BYTES: usize = 5 * 512;

/// `service` 标识的最大 UTF-16 码元长度（留足余量给 `/{account}` 与 `/*` 过滤模式）。
pub(crate) const MAX_SERVICE_UTF16_LEN: usize = 128;

/// 完整凭据目标名（`{service}/{account}`）的最大 UTF-16 码元长度。
pub(crate) const MAX_TARGET_NAME_UTF16_LEN: usize = 512;

/// 校验凭据服务名：禁止空串、首尾空白、通配符（`*`/`?`）、路径分隔符（`/`/`\`）、空字节/控制字符及超长值。
pub(crate) fn validate_service(service: &str) -> Result<(), String> {
    if service.trim().is_empty() {
        return Err("凭据服务名不能为空".to_string());
    }
    if service.trim() != service {
        return Err("凭据服务名不能包含首尾空白字符".to_string());
    }
    for ch in service.chars() {
        if ch.is_control() {
            return Err("凭据服务名不能包含空字节或控制字符".to_string());
        }
        if matches!(ch, '*' | '?' | '/' | '\\') {
            return Err(format!("凭据服务名包含非法字符 '{ch}'"));
        }
    }
    let utf16_len = service.encode_utf16().count();
    if utf16_len > MAX_SERVICE_UTF16_LEN {
        return Err(format!(
            "凭据服务名长度 {utf16_len} 超过上限 {MAX_SERVICE_UTF16_LEN}"
        ));
    }
    Ok(())
}

/// 校验凭据账户名：兼容既有业务键名（如 `mirrorchyan-cdk:Obsyc`、`clawbot:v1:<hex>`、含 `-`/`_`/`:`/`.`/`/` 的键），
/// 同时拒绝空串/纯空白、通配符（`*`/`?`）、空字节/控制字符及超长值。
pub(crate) fn validate_account(account: &str) -> Result<(), String> {
    if account.trim().is_empty() {
        return Err("凭据账户名不能为空".to_string());
    }
    for ch in account.chars() {
        if ch.is_control() {
            return Err("凭据账户名不能包含空字节或控制字符".to_string());
        }
        if matches!(ch, '*' | '?') {
            return Err(format!("凭据账户名包含非法通配符 '{ch}'"));
        }
    }
    let utf16_len = account.encode_utf16().count();
    if utf16_len > MAX_TARGET_NAME_UTF16_LEN {
        return Err(format!(
            "凭据账户名长度 {utf16_len} 超过上限 {MAX_TARGET_NAME_UTF16_LEN}"
        ));
    }
    Ok(())
}

/// 拼装并校验 Windows Credential Manager 目标名（`{service}/{account}`）。
#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
pub(crate) fn build_target_name(service: &str, account: &str) -> Result<String, String> {
    validate_service(service)?;
    validate_account(account)?;
    let target = format!("{service}/{account}");
    let utf16_len = target.encode_utf16().count();
    if utf16_len > MAX_TARGET_NAME_UTF16_LEN {
        return Err(format!(
            "凭据目标名长度 {utf16_len} 超过上限 {MAX_TARGET_NAME_UTF16_LEN}"
        ));
    }
    Ok(target)
}

/// 拼装并校验 `CredEnumerateW` 使用的前缀过滤串（`{service}/*`）。
#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
pub(crate) fn build_enumerate_filter(service: &str) -> Result<String, String> {
    validate_service(service)?;
    Ok(format!("{service}/*"))
}

/// 校验写入 Windows Credential Manager 的凭据字节长度，避免空内容、超限截断或 `u32` 溢出。
#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
pub(crate) fn validate_secret_blob_len(bytes: &[u8]) -> Result<u32, String> {
    if bytes.is_empty() {
        return Err("凭据内容为空，拒绝写入系统凭据库".to_string());
    }
    if bytes.len() > MAX_BLOB_BYTES {
        return Err(format!(
            "凭据长度 {} 字节超过 Windows Credential Manager 上限 {} 字节",
            bytes.len(),
            MAX_BLOB_BYTES
        ));
    }
    u32::try_from(bytes.len()).map_err(|_| {
        format!(
            "凭据长度 {} 字节超出 Windows Credential Manager 长度字段上限",
            bytes.len()
        )
    })
}

/// 使用 `write_volatile` + `compiler_fence(SeqCst)` 清零原始字节区间，防止编译器优化消除清零写操作。
///
/// # Safety
/// 当 `len > 0` 且 `ptr` 非空时，`ptr` 必须指向至少 `len` 字节有效、已分配且可写的内存。
#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
pub(crate) unsafe fn zeroize_raw_bytes(ptr: *mut u8, len: usize) {
    if ptr.is_null() || len == 0 {
        return;
    }
    for offset in 0..len {
        ptr::write_volatile(ptr.add(offset), 0);
    }
    compiler_fence(Ordering::SeqCst);
}

/// 清零可变字节切片，防止敏感明文残留在栈或堆内存中。
#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
pub(crate) fn zeroize_bytes(buf: &mut [u8]) {
    if buf.is_empty() {
        return;
    }
    // SAFETY: `buf` 是独占可变切片，其底层指针在 `buf.len()` 字节范围内有效且可写。
    unsafe {
        zeroize_raw_bytes(buf.as_mut_ptr(), buf.len());
    }
}

/// 托管敏感明文字节的 RAII 缓冲区，在 `Drop` 时强制清零整个缓冲区。
#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
pub(crate) struct ZeroizingBytes {
    buf: Vec<u8>,
}

#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
impl ZeroizingBytes {
    pub(crate) fn from_slice(src: &[u8]) -> Self {
        Self { buf: src.to_vec() }
    }

    pub(crate) fn as_mut_ptr(&mut self) -> *mut u8 {
        self.buf.as_mut_ptr()
    }
}

impl Drop for ZeroizingBytes {
    fn drop(&mut self) {
        zeroize_bytes(&mut self.buf);
    }
}

/// 通用 RAII 凭据堆内存守卫：在作用域结束、提前返回或 panic 展开时，
/// 按“先清零敏感负载、再释放底层堆指针”的顺序执行且仅释放一次。
#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
pub(crate) struct CredAllocGuard<T, W, F>
where
    W: FnOnce(*mut T),
    F: FnOnce(*mut T),
{
    ptr: *mut T,
    wipe: Option<W>,
    free: Option<F>,
}

#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
impl<T, W, F> CredAllocGuard<T, W, F>
where
    W: FnOnce(*mut T),
    F: FnOnce(*mut T),
{
    /// 接管非空堆指针 `ptr` 的所有权；若 `ptr` 为空则返回 `None`。
    ///
    /// # Safety
    /// 若 `ptr` 非空，它必须在守卫整个生命周期内保持有效，且 `wipe` 与 `free` 可安全作用于 `ptr`。
    pub(crate) unsafe fn new(ptr: *mut T, wipe: W, free: F) -> Option<Self> {
        if ptr.is_null() {
            return None;
        }
        Some(Self {
            ptr,
            wipe: Some(wipe),
            free: Some(free),
        })
    }

    pub(crate) fn as_ptr(&self) -> *mut T {
        self.ptr
    }
}

impl<T, W, F> Drop for CredAllocGuard<T, W, F>
where
    W: FnOnce(*mut T),
    F: FnOnce(*mut T),
{
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            if let Some(wipe) = self.wipe.take() {
                wipe(self.ptr);
            }
            if let Some(free) = self.free.take() {
                free(self.ptr);
            }
            self.ptr = ptr::null_mut();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::{Cell, RefCell};
    use std::panic::{catch_unwind, AssertUnwindSafe};

    #[test]
    fn accepts_real_business_credential_targets() {
        let valid_accounts = [
            "mirrorchyan-cdk:Obsyc",
            "github-pat:Obsyc",
            "config-v2:Obsyc",
            "config-v2:default",
            "clawbot:v1:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
            "test-12345-1700000000000000000",
            "obsyc/sub-key_1.0:prod",
            "mirrorchyan-cdk:My Project 2.0",
            "mirrorchyan-cdk:星布谷地",
        ];

        for account in valid_accounts {
            let target = build_target_name("com.obsyc.mxu", account)
                .unwrap_or_else(|err| panic!("expected '{account}' to be valid, got: {err}"));
            assert_eq!(target, format!("com.obsyc.mxu/{account}"));
        }

        assert_eq!(
            build_enumerate_filter("com.obsyc.mxu").as_deref(),
            Ok("com.obsyc.mxu/*")
        );
        assert_eq!(
            build_enumerate_filter("com.obsyc.mxu.test").as_deref(),
            Ok("com.obsyc.mxu.test/*")
        );

        // 恰好达到上限的组合目标名应放行
        let service = "com.obsyc.mxu";
        let max_account = "a".repeat(MAX_TARGET_NAME_UTF16_LEN - service.len() - 1);
        assert!(build_target_name(service, &max_account).is_ok());
    }

    #[test]
    fn rejects_wildcards_nul_control_blank_and_overlong_targets() {
        let invalid_accounts = [
            "",
            "   ",
            "*",
            "mirrorchyan-cdk:*",
            "github-pat:foo?bar",
            "config-v2:a\0b",
            "config-v2:a\nb",
            "config-v2:a\rb",
            "config-v2:a\tb",
            "config-v2:\x1b[31m",
            "config-v2:\x7f",
        ];
        for account in invalid_accounts {
            assert!(
                validate_account(account).is_err(),
                "account {account:?} must be rejected"
            );
            assert!(
                build_target_name("com.obsyc.mxu", account).is_err(),
                "target with account {account:?} must be rejected"
            );
        }

        let invalid_services = [
            "",
            "   ",
            " com.obsyc.mxu",
            "com.obsyc.mxu ",
            "com.obsyc.*",
            "com.obsyc.?",
            "com.obsyc/sub",
            r"com.obsyc\sub",
            "com.obsyc\0mxu",
            "com.obsyc\nmxu",
        ];
        for service in invalid_services {
            assert!(
                validate_service(service).is_err(),
                "service {service:?} must be rejected"
            );
            assert!(
                build_target_name(service, "mirrorchyan-cdk:Obsyc").is_err(),
                "target with service {service:?} must be rejected"
            );
            assert!(
                build_enumerate_filter(service).is_err(),
                "filter with service {service:?} must be rejected"
            );
        }

        let overlong_service = "s".repeat(MAX_SERVICE_UTF16_LEN + 1);
        assert!(validate_service(&overlong_service).is_err());

        let overlong_account = "a".repeat(MAX_TARGET_NAME_UTF16_LEN + 1);
        assert!(validate_account(&overlong_account).is_err());

        // 单项未超限但拼装后超过目标名总上限时应拒绝
        let service = "com.obsyc.mxu";
        let combined_overflow = "a".repeat(MAX_TARGET_NAME_UTF16_LEN - service.len());
        assert!(validate_account(&combined_overflow).is_ok());
        assert!(build_target_name(service, &combined_overflow).is_err());
    }

    #[test]
    fn validates_secret_blob_length_bounds() {
        assert!(validate_secret_blob_len(b"").is_err());
        assert_eq!(validate_secret_blob_len(b"x"), Ok(1));

        let exact_max = vec![b'k'; MAX_BLOB_BYTES];
        assert_eq!(validate_secret_blob_len(&exact_max), Ok(MAX_BLOB_BYTES as u32));

        let over_max = vec![b'k'; MAX_BLOB_BYTES + 1];
        assert!(validate_secret_blob_len(&over_max).is_err());
    }

    #[test]
    fn zeroize_bytes_clears_entire_buffer() {
        let mut empty: [u8; 0] = [];
        zeroize_bytes(&mut empty);

        let mut secret = b"ghp_sensitive_token_value".to_vec();
        zeroize_bytes(&mut secret);
        assert!(secret.iter().all(|&b| b == 0));

        let mut managed = ZeroizingBytes::from_slice(b"temporary-secret");
        assert!(!managed.as_mut_ptr().is_null());
        drop(managed);
    }

    #[test]
    fn cred_alloc_guard_zeroizes_before_free_on_drop_and_panic() {
        // 1) 正常退出作用域：先清零缓冲区，再调用释放器一次
        let mut fake_buf = b"top-secret-token-1234".to_vec();
        let events = RefCell::new(Vec::<&'static str>::new());
        let free_count = Cell::new(0usize);
        let observed_all_zero_at_free = Cell::new(false);

        let len = fake_buf.len();
        let ptr = fake_buf.as_mut_ptr();
        {
            let wipe = |p: *mut u8| {
                events.borrow_mut().push("wipe");
                // SAFETY: `p` 指向 `fake_buf` 的 `len` 字节可写内存。
                unsafe { zeroize_raw_bytes(p, len) };
            };
            let free = |p: *mut u8| {
                events.borrow_mut().push("free");
                free_count.set(free_count.get() + 1);
                // SAFETY: `p` 仍指向 `fake_buf`，此时应已完成清零。
                let slice = unsafe { std::slice::from_raw_parts(p.cast_const(), len) };
                observed_all_zero_at_free.set(slice.iter().all(|&b| b == 0));
            };
            // SAFETY: `fake_buf` 存活至整个测试结束，模拟释放器仅校验并记录而不释放 Vec。
            let guard = unsafe { CredAllocGuard::new(ptr, wipe, free) }
                .expect("non-null pointer should create guard");
            assert_eq!(guard.as_ptr(), ptr);
            assert!(events.borrow().is_empty());
        }

        assert_eq!(events.borrow().as_slice(), &["wipe", "free"][..]);
        assert_eq!(free_count.get(), 1);
        assert!(observed_all_zero_at_free.get());
        assert!(fake_buf.iter().all(|&b| b == 0));

        // 2) panic 展开路径：同样必须先清零再释放，且仅释放一次
        let mut panic_buf = b"panic-secret-5678".to_vec();
        let panic_events = RefCell::new(Vec::<&'static str>::new());
        let panic_len = panic_buf.len();
        let panic_ptr = panic_buf.as_mut_ptr();

        let unwind_result = catch_unwind(AssertUnwindSafe(|| {
            let wipe = |p: *mut u8| {
                panic_events.borrow_mut().push("wipe");
                // SAFETY: `p` 指向 `panic_buf` 的 `panic_len` 字节可写内存。
                unsafe { zeroize_raw_bytes(p, panic_len) };
            };
            let free = |_p: *mut u8| {
                panic_events.borrow_mut().push("free");
            };
            // SAFETY: `panic_buf` 存活至 `catch_unwind` 返回后，模拟释放器不释放底层 Vec。
            let guard = unsafe { CredAllocGuard::new(panic_ptr, wipe, free) }
                .expect("non-null pointer should create guard");
            assert_eq!(guard.as_ptr(), panic_ptr);
            assert!(panic_events.borrow().is_empty());
            panic!("simulated panic while credential buffer is live");
        }));

        assert!(unwind_result.is_err());
        assert_eq!(panic_events.borrow().as_slice(), &["wipe", "free"][..]);
        assert!(panic_buf.iter().all(|&b| b == 0));
    }

    #[test]
    fn cred_alloc_guard_zeroizes_multiple_entries_like_enumerate() {
        struct FakeCred {
            blob: *mut u8,
            blob_len: usize,
        }

        let mut secret_a = b"secret-alpha".to_vec();
        let mut secret_b = b"secret-beta-99".to_vec();
        let len_a = secret_a.len();
        let len_b = secret_b.len();
        let mut cred_a = FakeCred {
            blob: secret_a.as_mut_ptr(),
            blob_len: len_a,
        };
        let mut cred_b = FakeCred {
            blob: secret_b.as_mut_ptr(),
            blob_len: len_b,
        };
        let mut entries: [*mut FakeCred; 3] = [&mut cred_a, ptr::null_mut(), &mut cred_b];
        let entry_count = entries.len();
        let arr_ptr = entries.as_mut_ptr();
        let free_count = Cell::new(0usize);

        {
            let wipe = |array: *mut *mut FakeCred| {
                let ptrs = unsafe { std::slice::from_raw_parts(array.cast_const(), entry_count) };
                for &item in ptrs {
                    if !item.is_null() {
                        let (blob, blob_len) = unsafe { ((*item).blob, (*item).blob_len) };
                        unsafe { zeroize_raw_bytes(blob, blob_len) };
                    }
                }
            };
            let free = |_array: *mut *mut FakeCred| {
                free_count.set(free_count.get() + 1);
            };
            // SAFETY: `entries` 及其指向的 `FakeCred` / 字节缓冲区存活至守卫丢弃之后。
            let _guard = unsafe { CredAllocGuard::new(arr_ptr, wipe, free) }
                .expect("non-null array pointer should create guard");
        }

        assert_eq!(free_count.get(), 1);
        assert!(secret_a.iter().all(|&b| b == 0));
        assert!(secret_b.iter().all(|&b| b == 0));
    }

    #[test]
    fn cred_alloc_guard_returns_none_for_null_pointer() {
        let calls = Cell::new(0usize);
        // SAFETY: 空指针路径直接返回 `None`，不会解引用或调用回调。
        let guard = unsafe {
            CredAllocGuard::new(
                ptr::null_mut::<u8>(),
                |_: *mut u8| calls.set(calls.get() + 1),
                |_: *mut u8| calls.set(calls.get() + 1),
            )
        };
        assert!(guard.is_none());
        assert_eq!(calls.get(), 0);
    }
}

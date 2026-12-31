//! Windows Credential Manager（DPAPI 保护）实现。
//!
//! 使用 `CredWriteW` / `CredReadW` / `CredDeleteW` / `CredEnumerateW` 存取 Generic 凭据。
//! 凭据由 Windows 用当前用户 DPAPI 主密钥加密后落盘，进程无法直接读取凭据文件。

use std::collections::BTreeSet;
use std::ffi::c_void;

use windows::core::{PCWSTR, PWSTR};
use windows::Win32::Security::Credentials::{
    CredDeleteW, CredEnumerateW, CredFree, CredReadW, CredWriteW, CREDENTIALW,
    CRED_PERSIST_LOCAL_MACHINE, CRED_TYPE_GENERIC,
};

use crate::guard::{
    build_enumerate_filter, build_target_name, validate_secret_blob_len, zeroize_bytes,
    zeroize_raw_bytes, CredAllocGuard, ZeroizingBytes,
};

/// HRESULT_FROM_WIN32(ERROR_NOT_FOUND)
const ERROR_NOT_FOUND_HRESULT: i32 = 0x8007_0490u32 as i32;

/// Windows Credential Manager 是系统组件，恒可用；写入失败必须暴露。
#[cfg(test)]
pub fn is_available() -> bool {
    true
}

fn wide(value: &str) -> Vec<u16> {
    value.encode_utf16().chain(std::iter::once(0)).collect()
}

fn map_error(action: &str, error: windows::core::Error) -> String {
    format!("系统凭据库不可用（{action}失败）：{error}")
}

/// 清零单个 `CREDENTIALW` 结构体指向的明文负载缓冲区。
fn wipe_credential_blob(credential: *mut CREDENTIALW) {
    if credential.is_null() {
        return;
    }
    // SAFETY: 调用方确保 `credential` 指向由 Credential Manager 分配的有效 `CREDENTIALW`。
    let (blob_ptr, blob_size) =
        unsafe { ((*credential).CredentialBlob, (*credential).CredentialBlobSize) };
    if blob_ptr.is_null() || blob_size == 0 {
        return;
    }
    if let Ok(len) = usize::try_from(blob_size) {
        // SAFETY: `CredentialBlob` 由 Credential Manager 分配在进程堆中，长度至少为 `blob_size` 字节且可写。
        unsafe { zeroize_raw_bytes(blob_ptr, len) };
    }
}

/// 清零 `CredEnumerateW` 返回数组中每条凭据的明文负载缓冲区。
fn wipe_credential_array(arr_ptr: *mut *mut CREDENTIALW, count: usize) {
    if arr_ptr.is_null() || count == 0 {
        return;
    }
    // SAFETY: `CredEnumerateW` 成功时 `arr_ptr` 指向包含 `count` 个 `CREDENTIALW` 指针的有效数组。
    let entries = unsafe { std::slice::from_raw_parts(arr_ptr.cast_const(), count) };
    for &entry_ptr in entries {
        wipe_credential_blob(entry_ptr);
    }
}

/// 释放由 `CredReadW` / `CredEnumerateW` 分配的 Windows 堆指针。
fn free_cred_ptr<T>(ptr: *mut T) {
    if !ptr.is_null() {
        // SAFETY: 指针由 `CredReadW` 或 `CredEnumerateW` 分配，且在 RAII 守卫中仅释放一次。
        unsafe {
            CredFree(ptr.cast::<c_void>().cast_const());
        }
    }
}

pub fn set(service: &str, account: &str, secret: &str) -> Result<(), String> {
    let target_str = build_target_name(service, account)?;
    let bytes = secret.as_bytes();
    let blob_size = validate_secret_blob_len(bytes)?;

    let mut target = wide(&target_str);
    let mut user = wide("Obsyc");
    let mut blob = ZeroizingBytes::from_slice(bytes);

    let credential = CREDENTIALW {
        Type: CRED_TYPE_GENERIC,
        TargetName: PWSTR(target.as_mut_ptr()),
        CredentialBlobSize: blob_size,
        CredentialBlob: blob.as_mut_ptr(),
        Persist: CRED_PERSIST_LOCAL_MACHINE,
        UserName: PWSTR(user.as_mut_ptr()),
        ..Default::default()
    };

    // SAFETY: credential 及其指向的 UTF-16/字节缓冲区在本调用期间均有效。
    let result = unsafe { CredWriteW(&credential, 0) }.map_err(|e| map_error("写入", e));
    drop(blob);
    result
}

pub fn get(service: &str, account: &str) -> Result<Option<String>, String> {
    let target_str = build_target_name(service, account)?;
    let target = wide(&target_str);
    let mut raw: *mut CREDENTIALW = std::ptr::null_mut();

    // SAFETY: target 以 NUL 结尾；成功后 raw 由 Credential Manager 分配，交由 RAII 守卫清零并 CredFree。
    match unsafe {
        CredReadW(
            PCWSTR(target.as_ptr()),
            CRED_TYPE_GENERIC,
            None,
            &mut raw as *mut *mut CREDENTIALW,
        )
    } {
        Ok(()) => {}
        Err(error) if error.code().0 == ERROR_NOT_FOUND_HRESULT => return Ok(None),
        Err(error) => return Err(map_error("读取", error)),
    }

    // SAFETY: CredReadW 成功时 raw 指向有效的 CREDENTIALW，由守卫在 Drop 时先清零再释放一次。
    let Some(guard) =
        (unsafe { CredAllocGuard::new(raw, wipe_credential_blob, free_cred_ptr) })
    else {
        return Err("系统凭据库返回了空凭据指针".to_string());
    };

    // SAFETY: guard 持有 CredReadW 返回的有效 CREDENTIALW 指针，且在本作用域内保持有效。
    let secret = unsafe {
        let credential = &*guard.as_ptr();
        if credential.CredentialBlob.is_null() || credential.CredentialBlobSize == 0 {
            return Err("系统凭据库中的凭据内容为空".to_string());
        }
        let blob_len = usize::try_from(credential.CredentialBlobSize)
            .ok()
            .filter(|&len| len <= isize::MAX as usize)
            .ok_or_else(|| "系统凭据库返回的凭据长度非法".to_string())?;
        let bytes = std::slice::from_raw_parts(credential.CredentialBlob.cast_const(), blob_len);
        String::from_utf8(bytes.to_vec()).map_err(|err| {
            let mut invalid = err.into_bytes();
            zeroize_bytes(&mut invalid);
            "系统凭据库中的凭据不是合法 UTF-8".to_string()
        })?
    };

    Ok(Some(secret))
}

pub fn delete(service: &str, account: &str) -> Result<(), String> {
    let target_str = build_target_name(service, account)?;
    let target = wide(&target_str);
    // SAFETY: target 以 NUL 结尾。
    match unsafe { CredDeleteW(PCWSTR(target.as_ptr()), CRED_TYPE_GENERIC, None) } {
        Ok(()) => Ok(()),
        Err(error) if error.code().0 == ERROR_NOT_FOUND_HRESULT => Ok(()),
        Err(error) => Err(map_error("删除", error)),
    }
}

pub fn list_accounts(service: &str) -> Result<Vec<String>, String> {
    let filter_str = build_enumerate_filter(service)?;
    let filter = wide(&filter_str);
    let prefix = format!("{service}/");
    let mut count: u32 = 0;
    let mut creds: *mut *mut CREDENTIALW = std::ptr::null_mut();

    // SAFETY: filter 以 NUL 结尾；非空 filter 时 flags 必须为 None（0），
    // 成功后由 Credential Manager 分配 creds 数组指针，交由 RAII 守卫清零并 CredFree。
    match unsafe { CredEnumerateW(PCWSTR(filter.as_ptr()), None, &mut count, &mut creds) } {
        Ok(()) => {}
        Err(error) if error.code().0 == ERROR_NOT_FOUND_HRESULT => return Ok(Vec::new()),
        Err(error) => return Err(map_error("列举", error)),
    }

    let entry_count = count as usize;
    // SAFETY: CredEnumerateW 成功时 creds 指向包含 entry_count 个 CREDENTIALW 指针的数组，
    // 仅需对外层数组指针调用一次 CredFree。
    let Some(guard) = (unsafe {
        CredAllocGuard::new(
            creds,
            move |arr_ptr: *mut *mut CREDENTIALW| wipe_credential_array(arr_ptr, entry_count),
            free_cred_ptr,
        )
    }) else {
        return Ok(Vec::new());
    };

    if entry_count == 0 {
        return Ok(Vec::new());
    }

    let mut accounts = BTreeSet::new();
    // SAFETY: guard 持有 CredEnumerateW 返回的有效指针数组（entry_count > 0）。
    let entries = unsafe { std::slice::from_raw_parts(guard.as_ptr().cast_const(), entry_count) };
    for &entry_ptr in entries {
        if entry_ptr.is_null() {
            continue;
        }
        // SAFETY: CredEnumerateW 返回数组中的非空元素指向有效的 CREDENTIALW，
        // 且非空 TargetName 是指向 NUL 结尾宽字符串的有效指针。
        let target = unsafe {
            let credential = &*entry_ptr;
            if credential.Type != CRED_TYPE_GENERIC || credential.TargetName.is_null() {
                continue;
            }
            credential.TargetName.to_string()
        };
        let Ok(target) = target else {
            continue;
        };
        if let Some(account) = target.strip_prefix(&prefix).filter(|s| !s.is_empty()) {
            accounts.insert(account.to_string());
        }
    }

    Ok(accounts.into_iter().collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::guard::MAX_BLOB_BYTES;

    #[test]
    fn windows_entry_points_reject_wildcards_nul_and_oversized_blobs() {
        assert!(set("com.obsyc.mxu", "bad*key", "secret").is_err());
        assert!(get("com.obsyc.mxu", "bad?key").is_err());
        assert!(delete("com.obsyc.mxu", "bad\0key").is_err());
        assert!(list_accounts("com.obsyc.*").is_err());
        assert!(list_accounts("com.obsyc/sub").is_err());

        let oversized = "x".repeat(MAX_BLOB_BYTES + 1);
        assert!(set("com.obsyc.mxu", "valid:Obsyc", &oversized).is_err());
    }
}

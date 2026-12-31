//! 平台原生系统凭据库实现。
//!
//! 只负责“按 account 存取一段 UTF-8 secret”，不包含业务语义。
//! 任何平台不可用时都返回明确错误，调用方禁止回退到文件/XOR/明文。

mod guard;

#[cfg(target_os = "windows")]
mod windows;

#[cfg(target_os = "macos")]
mod macos;

#[cfg(target_os = "linux")]
mod linux;

#[cfg(not(any(target_os = "windows", target_os = "macos", target_os = "linux")))]
mod unsupported;

#[cfg(target_os = "windows")]
use windows as platform;

#[cfg(target_os = "macos")]
use macos as platform;

#[cfg(target_os = "linux")]
use linux as platform;

#[cfg(not(any(target_os = "windows", target_os = "macos", target_os = "linux")))]
use unsupported as platform;

/// 凭据服务名。账户名由上层拼装（`kind:project`）。
const SERVICE: &str = "com.obsyc.mxu";

pub fn list_accounts() -> Result<Vec<String>, String> {
    guard::validate_service(SERVICE)?;
    platform::list_accounts(SERVICE)
}

pub fn set(account: &str, secret: &str) -> Result<(), String> {
    guard::validate_account(account)?;
    platform::set(SERVICE, account, secret)
}

pub fn get(account: &str) -> Result<Option<String>, String> {
    guard::validate_account(account)?;
    platform::get(SERVICE, account)
}

pub fn delete(account: &str) -> Result<(), String> {
    guard::validate_account(account)?;
    platform::delete(SERVICE, account)
}

#[cfg(test)]
mod tests {
    use super::platform;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn public_api_rejects_invalid_account_names_before_touching_os_store() {
        for bad in ["", "   ", "*", "a*b", "a?b", "a\0b", "a\nb"] {
            assert!(super::set(bad, "secret").is_err(), "set({bad:?}) must fail");
            assert!(super::get(bad).is_err(), "get({bad:?}) must fail");
            assert!(super::delete(bad).is_err(), "delete({bad:?}) must fail");
        }
    }

    #[test]
    fn os_store_roundtrip() {
        let account = format!(
            "test-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let service = "com.obsyc.mxu.test";

        if !platform::is_available() {
            // 仅在平台确实没有可用凭据库时跳过；Windows/macOS 恒可用，
            // 因此写入失败会直接让测试失败，而不是伪装成通过。
            eprintln!("skip OS credential store test: no available platform store");
            return;
        }
        platform::set(service, &account, "secret-value-1234")
            .expect("OS credential store is available but write failed");
        assert_eq!(
            platform::get(service, &account).unwrap().as_deref(),
            Some("secret-value-1234")
        );
        platform::delete(service, &account).unwrap();
        assert_eq!(platform::get(service, &account).unwrap(), None);
    }
}

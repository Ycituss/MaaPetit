use obsyc_credentials as store;

pub trait CredentialStore {
    fn list_accounts(&self) -> Result<Vec<String>, String>;
    fn set(&self, account: &str, secret: &str) -> Result<(), String>;
    fn get(&self, account: &str) -> Result<Option<String>, String>;
    fn delete(&self, account: &str) -> Result<(), String>;
}

/// 操作系统凭据库。
pub struct OsCredentialStore;

impl CredentialStore for OsCredentialStore {
    fn list_accounts(&self) -> Result<Vec<String>, String> {
        store::list_accounts()
    }
    fn set(&self, account: &str, secret: &str) -> Result<(), String> {
        store::set(account, secret)
    }

    fn get(&self, account: &str) -> Result<Option<String>, String> {
        store::get(account)
    }

    fn delete(&self, account: &str) -> Result<(), String> {
        store::delete(account)
    }
}

pub(super) fn normalize_project(project: &str) -> String {
    let trimmed = project.trim();
    if trimmed.is_empty() {
        "default".to_string()
    } else {
        trimmed.to_string()
    }
}

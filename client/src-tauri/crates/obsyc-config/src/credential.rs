//! CDK / GitHub PAT 的统一系统凭据库服务。
//!
//! 设计目标：
//! - 完整 secret 只写入 OS 凭据库（Windows Credential Manager、macOS Keychain、
//!   Linux Secret Service），配置文件/备份/导出中只保留 `*Last4` 等非敏感元数据；
//! - 旧版 XOR+Base64 字段仅在启动迁移时读取，迁移成功后才从配置中删除；
//! - 凭据库不可用时明确报错，绝不回退到 XOR、明文或配置文件存储。

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use base64::Engine;
use serde::Serialize;
use serde_json::{json, Value};

use super::app_config::AppConfigState;
use super::keychain::{normalize_project, CredentialStore, OsCredentialStore};

/// 元数据版本。后续若更换存储后端/账户命名，可据此迁移。
pub const CREDENTIAL_VERSION: u32 = 1;

const CDK_ACCOUNT_PREFIX: &str = "mirrorchyan-cdk";
const GITHUB_PAT_ACCOUNT_PREFIX: &str = "github-pat";
const LEGACY_CDK_KEY: &str = "MXU-CDK";
const LEGACY_GITHUB_PAT_KEY: &str = "MXU-GITHUB-PAT";

/// 支持的两类凭据。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CredentialKind {
    Cdk,
    GithubPat,
}

impl CredentialKind {
    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "cdk" | "CDK" | "mirrorchyan-cdk" | "mirrorchyanCdk" => Ok(Self::Cdk),
            "githubPat" | "github_pat" | "github-pat" | "pat" | "GithubPat" => Ok(Self::GithubPat),
            other => Err(format!("未知的凭据类型：{other}")),
        }
    }

    fn account(self, project: &str) -> String {
        let prefix = match self {
            Self::Cdk => CDK_ACCOUNT_PREFIX,
            Self::GithubPat => GITHUB_PAT_ACCOUNT_PREFIX,
        };
        format!("{prefix}:{}", normalize_project(project))
    }

    fn legacy_plain_field(self) -> &'static str {
        match self {
            Self::Cdk => "cdk",
            Self::GithubPat => "githubPat",
        }
    }

    fn legacy_encrypted_field(self) -> &'static str {
        match self {
            Self::Cdk => "cdkEncrypted",
            Self::GithubPat => "githubPatEncrypted",
        }
    }

    fn last4_field(self) -> &'static str {
        match self {
            Self::Cdk => "cdkLast4",
            Self::GithubPat => "githubPatLast4",
        }
    }

    fn configured_field(self) -> &'static str {
        match self {
            Self::Cdk => "cdkConfigured",
            Self::GithubPat => "githubPatConfigured",
        }
    }

    fn legacy_key(self, project: &str) -> String {
        let base = match self {
            Self::Cdk => LEGACY_CDK_KEY,
            Self::GithubPat => LEGACY_GITHUB_PAT_KEY,
        };
        match project.trim() {
            "" => base.to_string(),
            project => format!("{base}-{project}"),
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Cdk => "MirrorChyan CDK",
            Self::GithubPat => "GitHub PAT",
        }
    }
}

/// 系统凭据清理报告：区分枚举命中的账户与兜底尝试删除的已知键。
#[derive(Debug, Default, PartialEq, Eq)]
pub struct ClearCredentialsReport {
    pub enumerated_deleted: Vec<String>,
    pub fallback_attempted: Vec<String>,
    pub failed: Vec<(String, String)>,
}

/// Both preview and execution use the same account selection. Only counts cross the CLI boundary.
struct CleanupPlan {
    enumerated: std::collections::BTreeSet<String>,
    fallback: Vec<String>,
    list_error: Option<String>,
}

impl CleanupPlan {
    fn inspect(store: &dyn CredentialStore, project: Option<&str>) -> Self {
        let project = project.map(normalize_project);
        let (accounts, list_error) = match store.list_accounts() {
            Ok(items) => (items, None),
            Err(error) => (Vec::new(), Some(error)),
        };
        let enumerated: std::collections::BTreeSet<_> = accounts
            .into_iter()
            .filter(|account| {
                project.as_ref().is_none_or(|name| {
                    account
                        .split_once(':')
                        .is_some_and(|(_, scope)| scope == name)
                })
            })
            .collect();
        let fallback = project
            .into_iter()
            .flat_map(|name| {
                [
                    format!("mirrorchyan-cdk:{name}"),
                    format!("github-pat:{name}"),
                    format!("config-v2:{name}"),
                ]
            })
            .filter(|account| !enumerated.contains(account))
            .collect();
        Self {
            enumerated,
            fallback,
            list_error,
        }
    }

    fn apply(self, store: &dyn CredentialStore) -> Result<ClearCredentialsReport, String> {
        let mut report = ClearCredentialsReport::default();
        let mut errors: Vec<_> = self
            .list_error
            .map(|e| format!("list_accounts: {e}"))
            .into_iter()
            .collect();
        for (accounts, completed) in [
            (
                self.enumerated.into_iter().collect::<Vec<_>>(),
                &mut report.enumerated_deleted,
            ),
            (self.fallback, &mut report.fallback_attempted),
        ] {
            for account in accounts {
                match store.delete(&account) {
                    Ok(()) => completed.push(account),
                    Err(err) => {
                        errors.push(format!("{account}: {err}"));
                        report.failed.push((account, err));
                    }
                }
            }
        }
        if errors.is_empty() {
            Ok(report)
        } else {
            Err(format!("清理系统凭据失败：{}", errors.join("；")))
        }
    }
}

/// Counts are advisory. A failed enumeration never means there are no matching entries.
pub fn preview_os_credentials(project: Option<&str>) -> Result<(usize, usize), String> {
    let plan = CleanupPlan::inspect(&OsCredentialStore, project);
    if plan.list_error.is_some() {
        return Err("Credential inventory unavailable".into());
    }
    Ok((plan.enumerated.len(), plan.fallback.len()))
}

pub(crate) fn clear_credentials(
    store: &dyn CredentialStore,
    project: Option<&str>,
) -> Result<ClearCredentialsReport, String> {
    CleanupPlan::inspect(store, project).apply(store)
}

/// 使用操作系统原生凭据库清理凭据条目。
pub fn clear_os_credentials(project: Option<&str>) -> Result<ClearCredentialsReport, String> {
    clear_credentials(&OsCredentialStore, project)
}

/// 前端可见的凭据状态，只含非敏感元数据。
#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CredentialStatus {
    /// `os` 表示系统凭据库可用；`unavailable` 表示不可用（此时 error 有值）。
    pub storage: String,
    pub available: bool,
    pub cdk_configured: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cdk_last4: Option<String>,
    pub github_pat_configured: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub github_pat_last4: Option<String>,
    pub credential_version: u32,
    /// 配置中仍存在旧版明文/密文字段，等待迁移。
    pub legacy_pending: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct MigrationReport {
    pub migrated: Vec<CredentialKind>,
}

/// 项目名（来自 interface.json）。缺失时回退到 default，保证账户名稳定。
pub fn project_name(state: &AppConfigState) -> String {
    state
        .project_name
        .clone()
        .unwrap_or_else(|| "default".to_string())
}

/// 只取末四位；按字符而不是字节截取，避免非 ASCII 边界 panic。
///
/// 长度不超过 8 个字符的凭据不生成末四位：短凭据的“末四位”几乎等于完整
/// 凭据，写入配置元数据会重新引入泄露面。调用方仍通过 configured 标记展示
/// “已配置”。
fn last4(secret: &str) -> Option<String> {
    let chars: Vec<char> = secret.chars().collect();
    if chars.len() <= 8 {
        return None;
    }
    let start = chars.len() - 4;
    Some(chars[start..].iter().collect())
}

/// 旧版加密算法：Base64(XOR(utf8, key))。仅用于迁移读取，禁止用于新写入。
pub fn decrypt_legacy_secret(encrypted: &str, key: &str) -> Result<String, String> {
    if encrypted.is_empty() {
        return Ok(String::new());
    }
    let decoded = base64::engine::general_purpose::STANDARD
        .decode(encrypted.as_bytes())
        .map_err(|e| format!("旧版 CDK/PAT 密文不是合法 Base64：{e}"))?;
    // 旧前端 `secretCrypto.ts` 用 `new TextEncoder().encode(key)`（UTF-8）
    // 生成密钥字节；这里必须保持 UTF-8，不能用 UTF-16 截断，
    // 否则含非 ASCII 字符的项目名会迁移解密失败。
    let key_bytes: Vec<u8> = key.as_bytes().to_vec();
    if key_bytes.is_empty() {
        return Err("旧版加密密钥为空".to_string());
    }
    let plain: Vec<u8> = decoded
        .iter()
        .enumerate()
        .map(|(i, byte)| byte ^ key_bytes[i % key_bytes.len()])
        .collect();
    String::from_utf8(plain).map_err(|_| "旧版 CDK/PAT 解密结果不是合法 UTF-8".to_string())
}

/// 从 mirrorChyan 设置对象中读取旧版 secret。
///
/// 与旧前端保持一致：明文字段优先；否则读取密文字段并解密。
/// 解密失败返回 Err——调用方必须保留旧字段，不能让用户数据静默丢失。
fn legacy_secret(
    settings: &Value,
    kind: CredentialKind,
    project: &str,
) -> Result<Option<String>, String> {
    let plain = settings
        .get(kind.legacy_plain_field())
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    if !plain.is_empty() {
        return Ok(Some(plain.to_string()));
    }

    let encrypted = settings
        .get(kind.legacy_encrypted_field())
        .and_then(Value::as_str)
        .unwrap_or("");
    if encrypted.is_empty() {
        return Ok(None);
    }

    let key = kind.legacy_key(project);
    let decrypted = decrypt_legacy_secret(encrypted, &key)?;
    let trimmed = decrypted.trim();
    if trimmed.is_empty() {
        Ok(None)
    } else {
        Ok(Some(trimmed.to_string()))
    }
}

fn has_legacy_fields(settings: &Value) -> bool {
    [CredentialKind::Cdk, CredentialKind::GithubPat]
        .into_iter()
        .any(|kind| {
            settings
                .get(kind.legacy_plain_field())
                .and_then(Value::as_str)
                .map(|v| !v.trim().is_empty())
                .unwrap_or(false)
                || settings
                    .get(kind.legacy_encrypted_field())
                    .and_then(Value::as_str)
                    .map(|v| !v.is_empty())
                    .unwrap_or(false)
        })
}

fn mirror_chyan_settings(config: &Value) -> Option<&Value> {
    config
        .get("settings")
        .and_then(|s| s.get("mirrorChyan"))
        .filter(|v| v.is_object())
}

fn ensure_mirror_chyan_settings(config: &mut Value) -> &mut Value {
    if !config.is_object() {
        *config = json!({});
    }
    let root = config.as_object_mut().expect("config must be an object");
    let settings = root.entry("settings").or_insert_with(|| json!({}));
    if !settings.is_object() {
        *settings = json!({});
    }
    let settings_obj = settings
        .as_object_mut()
        .expect("settings must be an object");
    let mirror = settings_obj
        .entry("mirrorChyan")
        .or_insert_with(|| json!({ "channel": "stable" }));
    if !mirror.is_object() {
        *mirror = json!({ "channel": "stable" });
    }
    mirror
}

/// 更新单个凭据的非敏感元数据，同时清除该凭据的旧版字段。
fn apply_metadata(
    settings: &mut Value,
    kind: CredentialKind,
    configured: bool,
    last: Option<&str>,
) {
    if !settings.is_object() {
        *settings = json!({});
    }
    let obj = settings
        .as_object_mut()
        .expect("settings must be an object");

    obj.remove(kind.legacy_plain_field());
    obj.remove(kind.legacy_encrypted_field());
    obj.insert(kind.configured_field().to_string(), json!(configured));
    match last {
        Some(value) if configured => {
            obj.insert(kind.last4_field().to_string(), json!(value));
        }
        _ => {
            obj.remove(kind.last4_field());
        }
    }
    obj.insert("credentialStorage".to_string(), json!("os"));
    obj.insert("credentialVersion".to_string(), json!(CREDENTIAL_VERSION));
}

/// 迁移旧配置：写 OS 凭据库并回读验证，全部成功后才修改内存中的配置。
///
/// 失败时 `config` 保持不变（旧字段仍可用于下次重试），已写入的凭据不会被删除。
pub fn migrate_legacy_config(
    config: &mut Value,
    project: &str,
    store: &dyn CredentialStore,
) -> Result<MigrationReport, String> {
    let settings = match mirror_chyan_settings(config) {
        Some(settings) => settings.clone(),
        None => return Ok(MigrationReport::default()),
    };

    let mut found: Vec<(CredentialKind, String)> = Vec::new();
    for kind in [CredentialKind::Cdk, CredentialKind::GithubPat] {
        if let Some(secret) = legacy_secret(&settings, kind, project)? {
            found.push((kind, secret));
        }
    }

    if found.is_empty() {
        return Ok(MigrationReport::default());
    }

    let account = |kind: CredentialKind| kind.account(project);

    // 先全部写入并回读验证。任何一步失败都不修改配置。
    for (kind, secret) in &found {
        let account = account(*kind);
        store
            .set(&account, secret)
            .map_err(|e| format!("迁移 {} 到系统凭据库失败：{e}", kind.label()))?;
        match store.get(&account) {
            Ok(Some(stored)) if stored == *secret => {}
            Ok(_) => {
                return Err(format!(
                    "迁移 {} 后回读校验失败，已保留旧配置字段",
                    kind.label()
                ))
            }
            Err(e) => {
                return Err(format!(
                    "迁移 {} 后回读失败（{}），已保留旧配置字段",
                    kind.label(),
                    e
                ))
            }
        }
    }

    // 以凭据库的实际内容为准生成元数据（兼容此前已存在的凭据以及 <= 8 字符不记录末四位的短凭据）。
    let mut meta_by_kind: HashMap<CredentialKind, (bool, Option<String>)> = HashMap::new();
    for kind in [CredentialKind::Cdk, CredentialKind::GithubPat] {
        let secret = store
            .get(&account(kind))
            .map_err(|e| format!("读取 {} 迁移结果失败：{e}", kind.label()))?;
        let configured = secret.as_deref().is_some_and(|s| !s.trim().is_empty());
        let last = if configured {
            secret.as_deref().and_then(last4)
        } else {
            None
        };
        meta_by_kind.insert(kind, (configured, last));
    }

    let settings = ensure_mirror_chyan_settings(config);
    for kind in [CredentialKind::Cdk, CredentialKind::GithubPat] {
        let (configured, ref last) = meta_by_kind[&kind];
        apply_metadata(settings, kind, configured, last.as_deref());
    }

    Ok(MigrationReport {
        migrated: found.into_iter().map(|(kind, _)| kind).collect(),
    })
}

/// 应用启动时执行迁移并清理历史备份。
///
/// 返回值只用于日志；迁移失败不会阻止应用启动，但不会删除任何旧凭据。
pub fn migrate_legacy_at_startup(
    state: &AppConfigState,
    data_dir: &Path,
) -> Result<MigrationReport, String> {
    let project = project_name(state);
    let migration = (|| -> Result<MigrationReport, String> {
        let snapshot = state.snapshot();
        let mut config = (*snapshot.value).clone();
        let report = migrate_legacy_config(&mut config, &project, &OsCredentialStore)?;

        if !report.migrated.is_empty() {
            state.save_config(snapshot.revision, config)?;
            log::info!(
                "Credential migration: moved {} legacy secret(s) to OS credential store",
                report.migrated.len()
            );
        }
        Ok(report)
    })();

    // 无论迁移成功与否都清理历史备份中的旧凭据字段：
    // 备份里残留的明文/密文本身就是泄露面，且不影响失败回滚。
    match scrub_backup_directory(data_dir) {
        Ok(count) if count > 0 => {
            log::info!("Credential migration: scrubbed {count} config backup file(s)");
        }
        Ok(_) => {}
        Err(e) => log::warn!("Credential migration: failed to scrub config backups: {e}"),
    }

    migration
}

fn backup_dir(data_dir: &Path) -> PathBuf {
    data_dir.join("cache").join("config_backup")
}

/// 扫描并脱敏备份目录下所有 JSON 备份。无法解析的文件保持原样。
pub fn scrub_backup_directory(data_dir: &Path) -> Result<usize, String> {
    let dir = backup_dir(data_dir);
    let entries = match std::fs::read_dir(&dir) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(0),
        Err(error) => return Err(format!("读取备份目录失败：{error}")),
    };

    let mut scrubbed = 0;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        let Ok(content) = std::fs::read_to_string(&path) else {
            continue;
        };
        let Ok(mut value) = serde_json::from_str::<Value>(&content) else {
            continue;
        };
        if super::redact::strip_credential_fields(&mut value) == 0 {
            continue;
        }
        let Ok(redacted) = serde_json::to_string_pretty(&value) else {
            continue;
        };
        // 使用同目录临时文件 + rename，避免写一半留下损坏备份。
        let tmp = path.with_extension("json.tmp");
        if let Err(error) = std::fs::write(&tmp, redacted) {
            log::warn!("Credential migration: failed to write {:?}: {error}", tmp);
            continue;
        }
        if let Err(error) = std::fs::rename(&tmp, &path) {
            log::warn!(
                "Credential migration: failed to replace {:?}: {error}",
                path
            );
            let _ = std::fs::remove_file(&tmp);
            continue;
        }
        scrubbed += 1;
    }
    Ok(scrubbed)
}

fn metadata_from_config(config: &Value) -> (bool, Option<String>, bool, Option<String>, u32) {
    let settings = mirror_chyan_settings(config);
    let get_bool = |key: &str| {
        settings
            .and_then(|s| s.get(key))
            .and_then(Value::as_bool)
            .unwrap_or(false)
    };
    let get_string = |key: &str| {
        settings
            .and_then(|s| s.get(key))
            .and_then(Value::as_str)
            .map(|v| v.to_string())
    };
    (
        get_bool("cdkConfigured"),
        get_string("cdkLast4"),
        get_bool("githubPatConfigured"),
        get_string("githubPatLast4"),
        settings
            .and_then(|s| s.get("credentialVersion"))
            .and_then(Value::as_u64)
            .map(|v| v as u32)
            .unwrap_or(0),
    )
}

/// 生成凭据状态。以凭据库实际内容为准，元数据仅用于凭据库不可用时的降级展示。
pub fn status_from_config(
    config: &Value,
    project: &str,
    store: &dyn CredentialStore,
) -> CredentialStatus {
    let (meta_cdk, meta_cdk_last4, meta_pat, meta_pat_last4, version) =
        metadata_from_config(config);
    let legacy_pending = mirror_chyan_settings(config)
        .map(has_legacy_fields)
        .unwrap_or(false);

    let mut errors: Vec<String> = Vec::new();
    let mut read = |kind: CredentialKind| match store.get(&kind.account(project)) {
        Ok(secret) => Ok(secret),
        Err(error) => {
            errors.push(format!("{}：{error}", kind.label()));
            Err(())
        }
    };

    let cdk = read(CredentialKind::Cdk);
    let pat = read(CredentialKind::GithubPat);
    let available = errors.is_empty();

    let (cdk_configured, cdk_last4) = match cdk {
        Ok(Some(secret)) => (true, last4(&secret)),
        Ok(None) => (false, None),
        Err(()) => (meta_cdk, meta_cdk_last4),
    };
    let (pat_configured, pat_last4) = match pat {
        Ok(Some(secret)) => (true, last4(&secret)),
        Ok(None) => (false, None),
        Err(()) => (meta_pat, meta_pat_last4),
    };

    CredentialStatus {
        storage: if available { "os" } else { "unavailable" }.to_string(),
        available,
        cdk_configured,
        cdk_last4,
        github_pat_configured: pat_configured,
        github_pat_last4: pat_last4,
        credential_version: if version == 0 {
            CREDENTIAL_VERSION
        } else {
            version
        },
        legacy_pending,
        error: if errors.is_empty() {
            None
        } else {
            Some(errors.join("；"))
        },
    }
}

/// Rust 侧读取完整凭据（get_credential）的唯一入口。
///
/// 故意不注册为 Tauri IPC 命令：前端只需要“是否已配置/末四位”，
/// 把完整 secret 暴露给 WebView 会重新引入 XSS/扩展窃取风险。
/// GitHub / MirrorChyan 请求由 Rust 在出站前调用本函数取凭据。
pub fn get_credential(
    state: &AppConfigState,
    kind: CredentialKind,
) -> Result<Option<String>, String> {
    let project = project_name(state);
    OsCredentialStore.get(&kind.account(&project))
}

/// 只在“配置里声明过该凭据”时才访问系统凭据库。
///
/// 这样 Linux 没有 Secret Service 时，匿名调用 GitHub API 不会被误伤；
/// 而真正配置过 PAT 的用户会得到明确的凭据库错误，而不是静默降级成匿名请求。
pub fn get_credential_if_configured(
    state: &AppConfigState,
    kind: CredentialKind,
) -> Result<Option<String>, String> {
    let meta_expected = {
        let config = state.snapshot().value;
        let Some(settings) = config
            .get("settings")
            .and_then(|s| s.get("mirrorChyan"))
            .and_then(|m| m.as_object())
        else {
            return Ok(None);
        };
        let (configured_key, plain_key, cipher_key, last4_key) = match kind {
            CredentialKind::Cdk => ("cdkConfigured", "cdk", "cdkEncrypted", "cdkLast4"),
            CredentialKind::GithubPat => (
                "githubPatConfigured",
                "githubPat",
                "githubPatEncrypted",
                "githubPatLast4",
            ),
        };
        settings.get(configured_key).and_then(|v| v.as_bool()) == Some(true)
            || settings
                .get(plain_key)
                .and_then(|v| v.as_str())
                .is_some_and(|s| !s.trim().is_empty())
            || settings
                .get(cipher_key)
                .and_then(|v| v.as_str())
                .is_some_and(|s| !s.trim().is_empty())
            || settings.get(last4_key).and_then(|v| v.as_str()).is_some()
    };

    // 以系统凭据库的实际内容为准，而不是只看配置元数据：
    // 备份会删除 cdkConfigured/githubPatConfigured 等元数据，但系统凭据库里的
    // 凭据仍然存在。若只依赖元数据，恢复备份后虽然凭据还在，却不会被使用。
    match get_credential(state, kind) {
        Ok(Some(secret)) if !secret.trim().is_empty() => Ok(Some(secret)),
        Ok(_) => Ok(None),
        // 凭据库不可用时，只有配置曾声明过凭据才报错；
        // 否则匿名 GitHub 请求不应被 Linux 无 Secret Service 等环境误伤。
        Err(error) if meta_expected => Err(error),
        Err(_) => Ok(None),
    }
}

/// Use the revision returned by the write, even if a different client has since saved.
#[derive(Serialize)]
pub struct CredentialReceipt {
    pub revision: u64,
    #[serde(flatten)]
    pub status: CredentialStatus,
}

fn persist_metadata(
    state: &AppConfigState,
    kind: CredentialKind,
    configured: bool,
    last: Option<&str>,
) -> Result<u64, String> {
    let snapshot = state.snapshot();
    let mut config = (*snapshot.value).clone();
    let settings = ensure_mirror_chyan_settings(&mut config);
    apply_metadata(settings, kind, configured, last);
    let revision = state.save_config(snapshot.revision, config)?;

    let dir = state.data();
    if let Err(error) = scrub_backup_directory(dir) {
        log::warn!("Credential: failed to scrub backups after metadata update: {error}");
    }
    Ok(revision)
}

/// 写入/更新凭据（无 Tauri 依赖）。写入后立即回读校验，失败则回滚旧值并报错。
pub fn set_credential(
    on_change: impl FnOnce(u64),
    state: &AppConfigState,
    kind: String,
    value: String,
) -> Result<CredentialReceipt, String> {
    let kind = CredentialKind::parse(&kind)?;
    let secret = value.trim();
    if secret.is_empty() {
        return Err("凭据内容为空；如需清除请调用清除操作".to_string());
    }

    let project = project_name(state);
    let account = kind.account(&project);
    let previous = OsCredentialStore.get(&account).ok().flatten();

    OsCredentialStore.set(&account, secret)?;
    match OsCredentialStore.get(&account) {
        Ok(Some(stored)) if stored == secret => {}
        Ok(_) => {
            restore_previous(&account, previous.as_deref());
            return Err(format!("{} 写入后回读校验失败", kind.label()));
        }
        Err(error) => {
            restore_previous(&account, previous.as_deref());
            return Err(format!("{} 写入后回读失败：{error}", kind.label()));
        }
    }

    let revision =
        persist_metadata(state, kind, true, last4(secret).as_deref()).map_err(|error| {
            restore_previous(&account, previous.as_deref());
            format!(
                "{} 已写入系统凭据库，但配置元数据保存失败，已回滚凭据：{error}",
                kind.label()
            )
        })?;

    on_change(revision);
    Ok(CredentialReceipt {
        revision,
        status: status_from_config(&state.snapshot().value, &project, &OsCredentialStore),
    })
}

/// 删除凭据并清除元数据（无 Tauri 依赖）；删除失败时不修改配置，避免“看起来已清除”。
pub fn delete_credential(
    on_change: impl FnOnce(u64),
    state: &AppConfigState,
    kind: String,
) -> Result<CredentialReceipt, String> {
    let kind = CredentialKind::parse(&kind)?;
    let project = project_name(state);
    let account = kind.account(&project);
    let previous = OsCredentialStore.get(&account).ok().flatten();

    OsCredentialStore.delete(&account)?;

    let revision = persist_metadata(state, kind, false, None).map_err(|error| {
        if let Some(old) = previous {
            let _ = OsCredentialStore.set(&account, &old);
        }
        format!(
            "{} 删除后配置元数据保存失败，已尝试恢复凭据：{error}",
            kind.label()
        )
    })?;

    on_change(revision);
    Ok(CredentialReceipt {
        revision,
        status: status_from_config(&state.snapshot().value, &project, &OsCredentialStore),
    })
}

/// 查询凭据状态（无 Tauri 依赖，只返回非敏感元数据）。
pub fn credential_status(state: &AppConfigState) -> Result<CredentialStatus, String> {
    let config = state.snapshot().value;
    Ok(status_from_config(
        &config,
        &project_name(state),
        &OsCredentialStore,
    ))
}

fn restore_previous(account: &str, previous: Option<&str>) {
    match previous {
        Some(old) => {
            if let Err(error) = OsCredentialStore.set(account, old) {
                log::error!("Credential: failed to restore previous secret: {error}");
            }
        }
        None => {
            if let Err(error) = OsCredentialStore.delete(account) {
                log::error!("Credential: failed to delete new secret during rollback: {error}");
            }
        }
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use std::sync::Mutex;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[derive(Default)]
    pub(crate) struct MemoryStore {
        entries: Mutex<HashMap<String, String>>,
        fail_set: bool,
        fail_get: bool,
        fail_list: bool,
        fail_delete_accounts: Mutex<Vec<String>>,
    }

    impl CredentialStore for MemoryStore {
        fn set(&self, account: &str, secret: &str) -> Result<(), String> {
            if self.fail_set {
                return Err("测试：凭据库不可用".to_string());
            }
            self.entries
                .lock()
                .unwrap()
                .insert(account.to_string(), secret.to_string());
            Ok(())
        }

        fn get(&self, account: &str) -> Result<Option<String>, String> {
            if self.fail_get {
                return Err("测试：凭据库不可用".to_string());
            }
            Ok(self.entries.lock().unwrap().get(account).cloned())
        }

        fn delete(&self, account: &str) -> Result<(), String> {
            if self
                .fail_delete_accounts
                .lock()
                .unwrap()
                .iter()
                .any(|item| item == account)
            {
                return Err(format!("测试：删除 {account} 失败"));
            }
            self.entries.lock().unwrap().remove(account);
            Ok(())
        }

        fn list_accounts(&self) -> Result<Vec<String>, String> {
            if self.fail_list {
                return Err("测试：列举凭据失败".to_string());
            }
            let mut keys: Vec<String> = self.entries.lock().unwrap().keys().cloned().collect();
            keys.sort();
            Ok(keys)
        }
    }

    fn encrypt_legacy(plaintext: &str, key: &str) -> String {
        let key_bytes: Vec<u8> = key.as_bytes().to_vec();
        let bytes: Vec<u8> = plaintext
            .as_bytes()
            .iter()
            .enumerate()
            .map(|(i, byte)| byte ^ key_bytes[i % key_bytes.len()])
            .collect();
        base64::engine::general_purpose::STANDARD.encode(bytes)
    }

    #[test]
    fn legacy_decrypt_matches_old_frontend_algorithm() {
        let key = "MXU-CDK-ObsycEnd";
        let encrypted = encrypt_legacy("CDK-TEST-1234", key);
        assert_eq!(
            decrypt_legacy_secret(&encrypted, key).unwrap(),
            "CDK-TEST-1234"
        );
        assert!(decrypt_legacy_secret("not-base64!!", key).is_err());
    }

    #[test]
    fn legacy_decrypt_uses_utf8_key_for_non_ascii_project() {
        // 由旧前端 `new TextEncoder().encode('MXU-CDK-测试')` + XOR 生成的固定向量。
        assert_eq!(
            decrypt_legacy_secret("DhweAKXxwMVJIKbZnaZ5", "MXU-CDK-测试").unwrap(),
            "CDK-测试-1234"
        );
    }

    #[test]
    fn migration_moves_both_secrets_and_strips_legacy_fields() {
        let project = "ObsycEnd";
        let cdk = "CDK-TEST-1234";
        let pat = "ghp_test_abcd";
        let cdk_encrypted = encrypt_legacy(cdk, &CredentialKind::Cdk.legacy_key(project));
        let mut config = json!({
            "version": "1.0",
            "instances": [],
            "settings": {
                "mirrorChyan": {
                    "cdk": "",
                    "cdkEncrypted": cdk_encrypted,
                    "githubPat": pat,
                    "githubPatEncrypted": "",
                    "channel": "stable"
                }
            }
        });
        let store = MemoryStore::default();

        let report = migrate_legacy_config(&mut config, project, &store).unwrap();
        assert_eq!(
            report.migrated,
            vec![CredentialKind::Cdk, CredentialKind::GithubPat]
        );

        let settings = &config["settings"]["mirrorChyan"];
        assert!(settings.get("cdk").is_none());
        assert!(settings.get("cdkEncrypted").is_none());
        assert!(settings.get("githubPat").is_none());
        assert!(settings.get("githubPatEncrypted").is_none());
        assert_eq!(settings["cdkConfigured"], json!(true));
        assert_eq!(settings["cdkLast4"], json!("1234"));
        assert_eq!(settings["githubPatConfigured"], json!(true));
        assert_eq!(settings["githubPatLast4"], json!("abcd"));
        assert_eq!(settings["credentialStorage"], json!("os"));
        assert_eq!(settings["credentialVersion"], json!(CREDENTIAL_VERSION));

        assert_eq!(
            store
                .get(&CredentialKind::Cdk.account(project))
                .unwrap()
                .as_deref(),
            Some(cdk)
        );
        assert_eq!(
            store
                .get(&CredentialKind::GithubPat.account(project))
                .unwrap()
                .as_deref(),
            Some(pat)
        );
    }

    #[test]
    fn migration_failure_keeps_legacy_fields_and_existing_secret() {
        let project = "ObsycEnd";
        let encrypted = encrypt_legacy("CDK-NEW-9999", &CredentialKind::Cdk.legacy_key(project));
        let mut config = json!({
            "settings": {
                "mirrorChyan": { "cdkEncrypted": encrypted, "channel": "stable" }
            }
        });
        let before = config.clone();

        let failing = MemoryStore {
            fail_set: true,
            ..Default::default()
        };
        failing.entries.lock().unwrap().insert(
            CredentialKind::Cdk.account(project),
            "CDK-OLD-0000".to_string(),
        );

        assert!(migrate_legacy_config(&mut config, project, &failing).is_err());
        assert_eq!(config, before);
        assert_eq!(
            failing
                .get(&CredentialKind::Cdk.account(project))
                .unwrap()
                .as_deref(),
            Some("CDK-OLD-0000")
        );
    }

    #[test]
    fn status_reports_last4_and_legacy_pending_without_secret() {
        let project = "ObsycEnd";
        let config = json!({
            "settings": {
                "mirrorChyan": {
                    "cdkEncrypted": "abc",
                    "githubPatConfigured": true,
                    "githubPatLast4": "7777"
                }
            }
        });
        let store = MemoryStore::default();
        store
            .set(&CredentialKind::Cdk.account(project), "CDK-SECRET-4321")
            .unwrap();
        store
            .set(
                &CredentialKind::GithubPat.account(project),
                "PAT-SECRET-7777",
            )
            .unwrap();

        let status = status_from_config(&config, project, &store);
        assert!(status.available);
        assert!(status.cdk_configured);
        assert_eq!(status.cdk_last4.as_deref(), Some("4321"));
        assert!(status.github_pat_configured);
        assert_eq!(status.github_pat_last4.as_deref(), Some("7777"));
        assert!(status.legacy_pending);
        assert_eq!(status.storage, "os");

        // 状态对象只能包含“是否配置/末四位”，绝不能包含完整 secret。
        let encoded = serde_json::to_string(&status).unwrap();
        assert!(!encoded.contains("CDK-SECRET"));
        assert!(!encoded.contains("PAT-SECRET"));
    }

    #[test]
    fn status_reports_unavailable_store_without_panicking() {
        let store = MemoryStore {
            fail_get: true,
            ..Default::default()
        };
        let status = status_from_config(&json!({}), "ObsycEnd", &store);
        assert!(!status.available);
        assert_eq!(status.storage, "unavailable");
        assert!(status.error.is_some());
        assert!(!status.cdk_configured);
    }

    #[test]
    fn backup_scrub_removes_credentials_but_keeps_other_settings() {
        let dir = std::env::temp_dir().join(format!(
            "mxu-credential-test-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let backup_dir = dir.join("cache").join("config_backup");
        std::fs::create_dir_all(&backup_dir).unwrap();
        let backup = backup_dir.join("mxu-ObsycEnd-20260101-000000.json");
        std::fs::write(
            &backup,
            serde_json::to_string_pretty(&json!({
                "version": "1.0",
                "instances": [],
                "settings": {
                    "theme": "dark",
                    "mirrorChyan": {
                        "cdk": "CDK-PLAIN",
                        "cdkEncrypted": "CDK-CIPHER",
                        "cdkLast4": "1234",
                        "githubPat": "ghp_plain",
                        "githubPatEncrypted": "ghp_cipher",
                        "githubPatLast4": "abcd",
                        "channel": "beta"
                    }
                }
            }))
            .unwrap(),
        )
        .unwrap();
        let invalid = backup_dir.join("mxu-ObsycEnd-20260102-000000.json");
        std::fs::write(&invalid, "{not json").unwrap();

        let count = scrub_backup_directory(&dir).unwrap();
        assert_eq!(count, 1);

        let sanitized: Value =
            serde_json::from_str(&std::fs::read_to_string(&backup).unwrap()).unwrap();
        let settings = &sanitized["settings"];
        assert_eq!(settings["theme"], json!("dark"));
        assert_eq!(settings["mirrorChyan"]["channel"], json!("beta"));
        for key in [
            "cdk",
            "cdkEncrypted",
            "cdkLast4",
            "githubPat",
            "githubPatEncrypted",
            "githubPatLast4",
        ] {
            assert!(
                settings["mirrorChyan"].get(key).is_none(),
                "{key} should be scrubbed"
            );
        }
        assert_eq!(std::fs::read_to_string(&invalid).unwrap(), "{not json");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn short_credentials_do_not_get_last4_metadata() {
        assert_eq!(last4("1234"), None);
        assert_eq!(last4("12345678"), None);
        assert_eq!(last4("123456789").as_deref(), Some("6789"));
    }

    #[test]
    fn short_secret_migration_sets_configured_true_without_last4() {
        let project = "Obsyc";
        let mut config = json!({
            "settings": {
                "mirrorChyan": {
                    "cdk": "SHORT-8!",
                    "channel": "beta"
                }
            }
        });
        let store = MemoryStore::default();
        let report = migrate_legacy_config(&mut config, project, &store).unwrap();
        assert_eq!(report.migrated, vec![CredentialKind::Cdk]);

        let mirror = &config["settings"]["mirrorChyan"];
        assert_eq!(mirror["cdkConfigured"], true);
        assert!(mirror.get("cdkLast4").is_none());
        assert_eq!(mirror["githubPatConfigured"], false);
        assert!(mirror.get("cdk").is_none());
    }
    #[test]
    fn preview_matches_execution_without_reading_or_deleting_values() {
        let store = MemoryStore {
            fail_get: true,
            ..Default::default()
        };
        for key in [
            "config-v2:Obsyc",
            "github-pat:Obsyc",
            "config-v2:Other",
            "clawbot:v1:fixture",
            "config-v2:Obsyc-publication-fixture",
        ] {
            store.set(key, "synthetic").unwrap();
        }
        let before = store.list_accounts().unwrap();
        let plan = CleanupPlan::inspect(&store, Some(" Obsyc "));
        assert_eq!(plan.enumerated.len(), 2);
        assert_eq!(plan.fallback, ["mirrorchyan-cdk:Obsyc"]);
        assert_eq!(
            CleanupPlan::inspect(&store, None).enumerated.len(),
            before.len()
        );
        assert_eq!(store.list_accounts().unwrap(), before);
        let expected = plan.enumerated.iter().cloned().collect::<Vec<_>>();
        assert_eq!(plan.apply(&store).unwrap().enumerated_deleted, expected);
        assert_eq!(store.list_accounts().unwrap().len(), 3);
    }

    #[test]
    fn clear_credentials_for_project_removes_v2_key_and_preserves_other_projects() {
        let store = MemoryStore::default();
        store.set("mirrorchyan-cdk:Obsyc", "cdk").unwrap();
        store.set("github-pat:Obsyc", "pat").unwrap();
        store.set("config-v2:Obsyc", "kek").unwrap();
        store.set("future-kind:Obsyc", "extra").unwrap();
        store.set("config-v2:OtherProject", "other-kek").unwrap();
        store
            .set("mirrorchyan-cdk:OtherProject", "other-cdk")
            .unwrap();

        let report = clear_credentials(&store, Some("  Obsyc ")).unwrap();
        assert_eq!(
            report.enumerated_deleted,
            vec![
                "config-v2:Obsyc",
                "future-kind:Obsyc",
                "github-pat:Obsyc",
                "mirrorchyan-cdk:Obsyc",
            ]
        );
        assert!(report.fallback_attempted.is_empty());
        assert!(report.failed.is_empty());
        assert_eq!(store.get("config-v2:Obsyc").unwrap(), None);
        assert_eq!(
            store.get("config-v2:OtherProject").unwrap().as_deref(),
            Some("other-kek")
        );
        assert_eq!(
            store
                .get("mirrorchyan-cdk:OtherProject")
                .unwrap()
                .as_deref(),
            Some("other-cdk")
        );
    }

    #[test]
    fn clear_credentials_for_project_runs_fallbacks_even_when_list_fails() {
        let store = MemoryStore {
            fail_list: true,
            ..Default::default()
        };
        store.set("mirrorchyan-cdk:Obsyc", "cdk").unwrap();
        store.set("github-pat:Obsyc", "pat").unwrap();
        store.set("config-v2:Obsyc", "kek").unwrap();
        store.set("config-v2:OtherProject", "keep").unwrap();

        let err = clear_credentials(&store, Some("Obsyc")).unwrap_err();
        assert!(err.contains("list_accounts"));
        assert_eq!(store.get("mirrorchyan-cdk:Obsyc").unwrap(), None);
        assert_eq!(store.get("github-pat:Obsyc").unwrap(), None);
        assert_eq!(store.get("config-v2:Obsyc").unwrap(), None);
        assert_eq!(
            store.get("config-v2:OtherProject").unwrap().as_deref(),
            Some("keep")
        );
    }

    #[test]
    fn clear_credentials_all_continues_past_single_failure() {
        let store = MemoryStore::default();
        store.set("a:Obsyc", "1").unwrap();
        store.set("b:Obsyc", "2").unwrap();
        store.set("c:Other", "3").unwrap();
        store
            .fail_delete_accounts
            .lock()
            .unwrap()
            .push("b:Obsyc".to_string());

        let err = clear_credentials(&store, None).unwrap_err();
        assert!(err.contains("b:Obsyc"));
        assert_eq!(store.get("a:Obsyc").unwrap(), None);
        assert_eq!(store.get("b:Obsyc").unwrap().as_deref(), Some("2"));
        assert_eq!(store.get("c:Other").unwrap(), None);
    }
}

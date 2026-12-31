//! 应用配置状态
//!
//! 为 HTTP 服务器提供 interface.json 和配置文件的内存缓存，
//! 与现有 ObsycState 并列，由 `app.manage()` 注入。

mod webhook_access;
pub use webhook_access::{WebhookApprovals, WebhookSpec};

use std::{
    cmp::Reverse,
    collections::{HashMap, HashSet},
    fs::{create_dir_all, read, read_dir, read_to_string, remove_file, rename, write, File},
    io::{
        Error as IoError,
        ErrorKind::{InvalidData, NotFound, PermissionDenied, WouldBlock},
        Result as IoResult,
    },
    path::{Path, PathBuf},
    sync::{Arc, Mutex, PoisonError},
    thread::sleep,
    time::{Duration, Instant},
};
#[cfg(test)]
use std::{env::temp_dir, fs::remove_dir_all, process::id as process_id};

use super::{
    config_secrets::{
        open_lenient, Change,
        Change::{Desktop, Replace, ResetLocked},
        Prepared, ProjectKey, SecretLockStatus, INVALID,
    },
    redact::strip_credential_fields,
};
use crate::CommitError;
use chrono::{Duration as ChronoDuration, Local, NaiveDateTime};
use obsyc_storage::write_atomic;
use serde_json::{
    from_slice as parse_json_bytes, from_str as parse_json, to_string_pretty, to_value,
    Error as JsonError, Result as JsonResult, Value, Value::Array,
};
use CommitError::{Conflict, Invalid};
use ConfigRecoveryKind::{Reset, Restored};

/// The lock indicators and revision describe the same persisted edit.
#[derive(serde::Serialize)]
pub struct CommitReceipt {
    pub revision: u64,
    /// Persisted positions in editor order. Omitted for a contiguous list.
    #[serde(rename = "notificationChannelSlots", skip_serializing_if = "Option::is_none")]
    notification_channel_slots: Option<Vec<usize>>,
    #[serde(flatten)]
    pub(crate) status: SecretLockStatus,
}

/// Borrow only the declarations used by the host. The frontend also receives the original JSON.
#[derive(Clone, Copy)]
pub struct Project<'a> {
    pub name: &'a str,
    pub options: &'a Value,
    pub global: &'a Value,
    pub controllers: &'a [Value],
    pub resources: &'a [Value],
    pub version: Option<&'a str>,
    pub sentry: &'a Value,
    pub tasks: &'a [Value],
    pub pre_tasks: &'a [Value],
    pub agents: Option<&'a Value>,
}

/// A coherent view of a committed configuration.
#[derive(Clone, Default)]
pub struct Snapshot {
    /// Generation within this process.
    pub revision: u64,
    /// Immutable contents shared with readers.
    pub value: Arc<Value>,
    notification: crate::notification_revisions::NotificationRevisions,
    webhooks: Option<WebhookApprovals>,
}

impl From<Value> for Snapshot {
    fn from(value: Value) -> Self {
        Self {
            revision: 0,
            notification: crate::notification_revisions::NotificationRevisions::initial(&value),
            webhooks: Default::default(),
            value: Arc::new(value),
        }
    }
}

impl Snapshot {
    pub fn webhook_approvals(&self) -> WebhookApprovals {
        self.webhooks.clone().unwrap_or_default()
    }

    pub fn notification_channels(&self) -> crate::NotificationChannels<'_> {
        self.notification.channels(&self.value)
    }

    pub fn fertilizer_reminder_revision(&self) -> u64 {
        self.notification.fertilizer
    }

    pub fn allows_fertilizer_at(&self, due_at: i64) -> bool {
        self.notification.allows_fertilizer_at(&self.value, due_at)
    }

    pub fn no_catch_revision(&self, instance: &str, task: &str) -> u64 {
        self.notification.no_catch(instance, task)
    }

    pub fn progress_interval_revision(&self, instance: &str, task: &str) -> u64 {
        self.notification.progress_interval(instance, task)
    }

    pub fn notification_switch_revision(&self, key: &str) -> u64 {
        self.notification.switch(key)
    }

    pub fn qq_binding_revision(&self) -> u64 {
        self.notification.primary_qq()
    }

    pub fn bot_query_revision(&self) -> u64 {
        self.notification.query()
    }

    pub fn bot_control_revision(&self) -> u64 {
        self.notification.control()
    }
}

/// 备份目录（位于 `{data_path}/cache/` 下）
const BACKUP_SUBDIR: &str = "config_backup";
/// 备份文件名与 `.corrupt-` 后缀共用的时间戳格式
const BACKUP_TIMESTAMP_FORMAT: &str = "%Y%m%d-%H%M%S";
/// 滚动备份最小间隔：距上一份备份不足 1 天则跳过本次备份
const BACKUP_MIN_INTERVAL_SECS: i64 = 24 * 60 * 60;
/// 备份池保留份数。
///
/// 按份数而非天数裁剪：按天数会在长期不使用后把备份池清空到 0 份，
/// 而自愈完全依赖这个池里还有候选可用。
const BACKUP_KEEP_COUNT: usize = 10;

/// 配置损坏自愈的结果类型
#[derive(Clone, Copy, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ConfigRecoveryKind {
    /// 已从某份备份恢复
    Restored,
    /// 没有可用备份，已重置为默认配置
    Reset,
}

/// 配置损坏后的自愈结果，供前端提示用户
#[derive(Clone, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ConfigRecoveryNotice {
    pub kind: ConfigRecoveryKind,
    /// kind 为 Restored 时，被采用的那份备份的时间（用于展示）
    #[serde(skip_serializing_if = "Option::is_none")]
    pub backup_time: Option<String>,
}

/// Process-local identity of a single open configuration, independent of the
/// data directory and revision. A weak reference cannot prolong the host lifetime.
#[derive(Clone)]
pub struct NotificationHost(std::sync::Weak<Mutex<Snapshot>>);

impl NotificationHost {
    pub fn is_open(&self) -> bool {
        self.0.strong_count() > 0
    }
}

impl PartialEq for NotificationHost {
    fn eq(&self, other: &Self) -> bool {
        self.0.ptr_eq(&other.0)
    }
}

impl Eq for NotificationHost {}

impl std::hash::Hash for NotificationHost {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        // The allocation is reserved while any weak key exists.
        std::ptr::hash(self.0.as_ptr(), state);
    }
}

/// Read-only permission for one prepared recipient. Holding a queued operation
/// must not keep its host (or its configuration) alive.
pub struct NotificationGuard {
    host: NotificationHost,
    approvals: WebhookApprovals,
    webhook: Option<webhook_access::Permit>,
    allowed: Box<dyn Fn(&Snapshot) -> bool + Send + Sync>,
}

impl NotificationGuard {
    /// Check native task/session state without the config lock. Commit only
    /// against that same generation. The callback must only mark local progress.
    pub fn try_start<T>(
        &self,
        within_deadline: impl Fn() -> bool,
        mark: impl FnOnce() -> T,
    ) -> Option<T> {
        let state = self.host.0.upgrade()?;
        // Retry a concurrent save against the latest snapshot. An unrelated
        // edit (including a rename) must not invalidate the original recipient.
        while within_deadline() {
            let snapshot = state.lock().ok()?.clone();
            if !(self.allowed)(&snapshot) {
                return None;
            }
            let current = state.lock().ok()?;
            if self.webhook.as_ref().is_some_and(|permit| !permit.current(&current)) {
                return None;
            }
            if current.revision == snapshot.revision {
                return within_deadline().then(mark);
            }
        }
        None
    }
}

/// 应用配置状态（供 HTTP server 使用）
pub struct AppConfigState {
    /// Kept open across recovery, migration and all writes. OS releases it on exit.
    _writer: Option<File>,
    /// 已加载（含 import 合并、注释剥离）的 interface.json 内容
    interface: Option<Value>,
    /// Imported translations for this project.
    translations: HashMap<String, Value>,
    /// Read-only project directory.
    base: PathBuf,
    /// Writable configuration root.
    data: PathBuf,
    /// Original project name before imports.
    pub(crate) project_name: Option<String>,
    /// 当前 MXU 配置（原始 JSON，启动时从磁盘加载，变更时写回）
    config: Arc<Mutex<Snapshot>>,
    /// Preserve unreadable credentials until the key is restored and the host reopened.
    blocked: bool,
    key: ProjectKey,
    /// 配置损坏自愈的结果，等前端取走后清空
    recovery_notice: Mutex<Option<ConfigRecoveryNotice>>,
    /// 下一次允许尝试滚动备份的时刻，仅作为廉价的提前返回缓存
    next_backup_allowed_at: Mutex<Option<NaiveDateTime>>,
}

impl AppConfigState {
    /// Consume the startup recovery notice once, across all clients.
    pub fn take_recovery_notice(&self) -> Result<Option<ConfigRecoveryNotice>, String> {
        Ok(self
            .recovery_notice
            .lock()
            .map_err(|e| e.to_string())?
            .take())
    }

    /// 从 exe 目录加载 interface.json（含 import 处理）及翻译文件，写入内存
    fn load_interface(&mut self, exe_dir: &Path) {
        let interface_path = exe_dir.join("interface.json");

        if !interface_path.exists() {
            log::warn!(
                "AppConfigState: interface.json not found at {:?}",
                interface_path
            );
            return;
        }

        let content = match read_to_string(&interface_path) {
            Ok(c) => c,
            Err(e) => {
                log::error!("AppConfigState: failed to read interface.json: {}", e);
                return;
            }
        };

        let mut interface: Value = match parse_jsonc(&content) {
            Ok(v) => v,
            Err(e) => {
                log::error!("AppConfigState: failed to parse interface.json: {}", e);
                return;
            }
        };

        // 提取项目名称
        let project_name = extract_project_name(&interface);
        log::info!(
            "AppConfigState: loaded interface for project: {:?}",
            project_name
        );

        // 处理 import 字段（将额外文件合并到主 interface）
        process_imports(&mut interface, exe_dir);

        // 加载翻译文件
        let translations = load_translations(&interface, exe_dir);

        self.interface = Some(interface);
        self.translations = translations;
        self.project_name = project_name;
    }

    /// Load the complete project before publishing it to either host.
    pub fn open(base: &Path, data: &Path) -> Self {
        Self::load(base, data, None)
    }

    /// Acquire ownership before recovery can replace an unreadable configuration.
    pub fn acquire(base: &Path, data: &Path) -> IoResult<Self> {
        Self::acquire_with_timeout(base, data, Duration::ZERO)
    }

    /// A successor waits for the previous host to relinquish the writer.
    /// Only contention is retryable. Recovery and loading happen once, under the lock.
    pub fn acquire_with_timeout(base: &Path, data: &Path, timeout: Duration) -> IoResult<Self> {
        let start = Instant::now();
        Self::acquire_writer(base, data, || {
            let remaining = timeout.saturating_sub(start.elapsed());
            if remaining.is_zero() {
                return false;
            }
            sleep(remaining.min(Duration::from_millis(50)));
            true
        })
    }

    fn acquire_writer(base: &Path, data: &Path, mut retry: impl FnMut() -> bool) -> IoResult<Self> {
        use std::fs::TryLockError::{Error as LockError, WouldBlock as LockBusy};
        let directory = data.join("config");
        create_dir_all(&directory)?;
        let writer = File::options()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(directory.join("host.lock"))?;
        loop {
            match writer.try_lock() {
                Ok(()) => break,
                Err(LockError(error)) => return Err(error),
                Err(LockBusy) if retry() => continue,
                Err(LockBusy) => {
                    return Err(IoError::new(
                        WouldBlock,
                        format!("Another Obsyc host owns {}", directory.display()),
                    ));
                }
            }
        }
        Ok(Self::load(base, data, Some(writer)))
    }

    /// Load immutable project metadata and the current data generation.
    fn load(base: &Path, data: &Path, writer: Option<File>) -> Self {
        let mut state = Self {
            _writer: writer,
            base: base.into(),
            data: data.into(),
            interface: None,
            translations: HashMap::new(),
            project_name: None,
            config: Arc::default(),
            blocked: false,
            key: Default::default(),
            recovery_notice: Mutex::default(),
            next_backup_allowed_at: Mutex::default(),
        };
        state.load_interface(base);
        state.load_config(data);
        state.load_webhook_access();
        state
    }

    pub fn project(&self) -> Option<Project<'_>> {
        fn list(value: &Value) -> &[Value] {
            value.as_array().map(Vec::as_slice).unwrap_or_default()
        }
        let pi = self.interface.as_ref()?;
        Some(Project {
            name: self.loaded_project_name().unwrap_or_default(),
            options: &pi["option"],
            global: &pi["global_option"],
            controllers: list(&pi["controller"]),
            resources: list(&pi["resource"]),
            version: pi["version"].as_str(),
            sentry: &pi["telemetry"]["sentry"],
            tasks: list(&pi["task"]),
            pre_tasks: list(&pi["pretask"]),
            agents: pi.get("agent"),
        })
    }

    /// Project definition, absent if loading failed.
    pub fn interface(&self) -> Option<&Value> {
        self.interface.as_ref()
    }
    /// Project translations.
    pub fn translations(&self) -> &HashMap<String, Value> {
        &self.translations
    }
    /// Resource directory.
    pub fn base(&self) -> &Path {
        &self.base
    }
    /// Translation dictionary for the selected project locale.
    pub fn translation_for(&self, locale: &str) -> &Value {
        self.translations.get(locale).unwrap_or(&Value::Null)
    }

    /// Persistent data directory.
    pub fn data(&self) -> &Path {
        &self.data
    }

    /// Reject stale authenticated form values after another client changes or clears the proxy.
    pub fn desktop_update_proxy(
        &self,
        supplied: Option<String>,
        official_asset: bool,
    ) -> Result<Option<String>, String> {
        let saved = self.update_proxy()?;
        let supplied = supplied
            .map(|value| value.trim().to_owned())
            .filter(|value| !value.is_empty());
        // Some download routes (e.g. MirrorChyan CDN) intentionally omit the
        // proxy. Resolve first so an unavailable key cannot look like this opt-out.
        if supplied.is_some() && supplied != saved {
            return Err("代理配置已更改，请保存并重新加载后再试".into());
        }
        Ok(if official_asset { saved } else { supplied })
    }

    /// A locked proxy must stop the update before direct or system fallback.
    pub fn update_proxy(&self) -> Result<Option<String>, String> {
        self.ensure_available()?;
        super::config_secrets::proxy::resolve(
            self.project_name.as_deref().unwrap_or_default(),
            &self.snapshot().value,
        )
    }

    fn ensure_available(&self) -> Result<(), String> {
        if self.blocked {
            return Err(INVALID.into());
        }
        Ok(())
    }

    /// Return editable values only to the local desktop. Never publish this copy.
    pub fn desktop_config(&self) -> Result<Value, String> {
        self.ensure_available()?;
        let snapshot = self.snapshot();
        let opened = open_lenient(
            self.project_name.as_deref().unwrap_or_default(),
            (*snapshot.value).clone(),
        );
        let mut response = to_value(opened).map_err(|e| e.to_string())?;
        response["revision"] = snapshot.revision.into();
        Ok(response)
    }

    /// Commit the form against the generation from which its lock indicators were derived.
    pub fn save_desktop(
        &self,
        revision: u64,
        config: Value,
        degraded: bool,
    ) -> Result<CommitReceipt, CommitError> {
        self.write_revision(revision, Desktop { config, degraded })
    }

    pub fn reset_locked(&self, revision: u64) -> Result<u64, CommitError> {
        self.write_revision(revision, ResetLocked)
            .map(|r| r.revision)
    }

    /// Legacy inputs are encoded differently from new desktop submissions.
    fn seal_loaded(&self, config: &mut Value) -> Result<(), String> {
        let project = self.project_name.as_deref().unwrap_or_default();
        self.key.migrate(project, self.interface(), config)
    }

    fn initialize_game_server(&self, config: &mut Value) {
        if self._writer.is_some() {
            initialize_game_server(config, crate::market_region::detect);
        }
    }

    /// Read configuration during construction.
    fn load_config(&mut self, data_dir: &Path) {
        let project_name = &self.project_name;
        let config_filename = make_config_filename(project_name.as_deref());
        let config_path = data_dir.join("config").join(&config_filename);

        if config_path.exists() {
            match read_to_string(&config_path) {
                Ok(content) => {
                    if is_corrupt_content(&content) {
                        log::error!("AppConfigState: config is corrupt (empty or all-NUL bytes)");
                    } else {
                        match parse_json(&content) {
                            Ok(mut config) if is_valid_mxu_config(&config) => {
                                let original = config.clone();
                                crate::renamed_tasks::migrate(&mut config);
                                if let Err(error) = self.seal_loaded(&mut config) {
                                    log::error!("Configuration unavailable: {error}");
                                    self.blocked = true;
                                    return;
                                }
                                self.initialize_game_server(&mut config);
                                if config != original && self._writer.is_some() {
                                    if let Err(error) = to_string_pretty(&config)
                                        .map_err(|e| e.to_string())
                                        .and_then(|text| atomic_write_config(&config_path, &text))
                                    {
                                        log::error!("Cannot persist configuration migration: {error}");
                                        self.blocked = true;
                                    }
                                }
                                log::info!("AppConfigState: config loaded from {:?}", config_path);
                                *self.config.lock().unwrap_or_else(PoisonError::into_inner) =
                                    Snapshot::from(config);
                                return;
                            }
                            Ok(_) => {
                                log::error!("AppConfigState: config structure is invalid");
                            }
                            Err(e) => {
                                log::error!("AppConfigState: failed to parse config: {}", e);
                            }
                        }
                    }
                }
                Err(e) => {
                    log::error!("AppConfigState: failed to read config: {}", e);
                }
            }

            // 文件存在但不可用：尝试从备份自愈。
            // 文件不存在时不做恢复，那是全新安装或用户主动移走了配置。
            if let Some(recovered) =
                self.try_recover_config(data_dir, &config_filename, &config_path)
            {
                *self.config.lock().unwrap_or_else(PoisonError::into_inner) =
                    Snapshot::from(recovered);
                return;
            }
        } else {
            log::info!(
                "AppConfigState: config file not found at {:?}, using default",
                config_path
            );
        }

        let mut config = default_config();
        // Never overwrite a damaged or inaccessible profile with first-run defaults.
        if self._writer.is_some() && matches!(config_path.try_exists(), Ok(false)) {
            self.initialize_game_server(&mut config);
            if let Err(error) = atomic_write_config(&config_path, &config.to_string()) {
                log::warn!("Cannot persist initial game server: {error}");
            }
        }
        *self.config.lock().unwrap_or_else(PoisonError::into_inner) = Snapshot::from(config);
    }

    /// 配置损坏时尝试从备份池恢复，成功返回恢复出的配置。
    ///
    /// 按时间从新到旧逐个校验，取第一份有效的。必须能继续往前退——同一次崩溃很可能
    /// 把最新那份备份也一起打成全零。
    fn try_recover_config(
        &mut self,
        data_path: &Path,
        config_filename: &str,
        config_path: &Path,
    ) -> Option<Value> {
        // 保留损坏文件，便于事后排查与提 issue
        if config_path.exists() {
            let corrupt_path = config_path.with_file_name(format!(
                "{}.corrupt-{}",
                config_filename,
                Local::now().format(BACKUP_TIMESTAMP_FORMAT)
            ));
            match rename(config_path, &corrupt_path) {
                Ok(()) => log::warn!("AppConfigState: kept corrupt config at {:?}", corrupt_path),
                Err(e) => log::warn!("AppConfigState: failed to keep corrupt config: {}", e),
            }
        }

        for backup in list_backups_newest_first(data_path, config_filename) {
            let content = match read_to_string(&backup.path) {
                Ok(c) => c,
                Err(e) => {
                    log::warn!(
                        "AppConfigState: backup {} unreadable, trying an older one: {}",
                        backup.name,
                        e
                    );
                    continue;
                }
            };

            if is_corrupt_content(&content) {
                log::warn!(
                    "AppConfigState: backup {} is corrupt, trying an older one",
                    backup.name
                );
                continue;
            }

            let mut parsed = match parse_json(&content) {
                Ok(v) if is_valid_mxu_config(&v) => v,
                _ => {
                    log::warn!(
                        "AppConfigState: backup {} is invalid, trying an older one",
                        backup.name
                    );
                    continue;
                }
            };

            crate::renamed_tasks::migrate(&mut parsed);
            if let Err(error) = self.seal_loaded(&mut parsed) {
                log::error!("Backup credentials unavailable: {error}");
                self.blocked = true;
                return None;
            }
            self.initialize_game_server(&mut parsed);
            let content = to_string_pretty(&parsed).ok()?;
            // 写回磁盘，让随后读盘的前端直接拿到好文件；写失败也仍然可以用内存里这份
            if let Err(e) = atomic_write_config(config_path, &content) {
                log::error!("AppConfigState: failed to restore config to disk: {}", e);
            }

            *self.recovery_notice.lock().unwrap() = Some(ConfigRecoveryNotice {
                kind: Restored,
                backup_time: Some(format_backup_display_time(backup.time)),
            });
            log::info!(
                "AppConfigState: config restored from backup {}",
                backup.name
            );
            return Some(parsed);
        }

        *self.recovery_notice.lock().unwrap() = Some(ConfigRecoveryNotice {
            kind: Reset,
            backup_time: None,
        });
        log::error!("AppConfigState: no usable backup, config will be reset to default");
        None
    }

    /// 滚动备份：把磁盘上的当前配置（即上一代内容）复制进备份池。
    ///
    /// 备份旧文件而不是即将写入的新内容——旧文件写入更早、数据大概率已经落盘，
    /// 拿来当备份更可靠。当前文件本身已损坏时跳过，避免把损坏内容灌进备份池。
    ///
    /// 间隔的权威来源是备份目录里最新那份的文件名时间戳。只靠内存变量的话每次启动
    /// 都会归零，用户一天开关几次程序就会各备份一次，1 天的间隔约束等于失效。
    fn rolling_backup(&self, data_path: &Path, config_filename: &str, config_path: &Path) {
        let now = Local::now().naive_local();
        let interval = ChronoDuration::seconds(BACKUP_MIN_INTERVAL_SECS);

        if let Some(allowed_at) = *self.next_backup_allowed_at.lock().unwrap() {
            if now < allowed_at {
                return;
            }
        }

        let backups = list_backups_newest_first(data_path, config_filename);
        let newest = backups.first();

        if let Some(newest) = newest {
            if now.signed_duration_since(newest.time) < interval {
                *self.next_backup_allowed_at.lock().unwrap() = Some(newest.time + interval);
                return;
            }
        }

        // 还没有配置文件可备份
        let Ok(content) = read_to_string(config_path) else {
            return;
        };

        let usable = !is_corrupt_content(&content)
            && parse_json(&content)
                .map(|v| is_valid_mxu_config(&v))
                .unwrap_or(false);
        if !usable {
            log::warn!("AppConfigState: current config is unusable, skipping rolling backup");
            return;
        }

        // 与最新一份备份内容相同时没有备份价值；推迟下次尝试，避免每次保存都重复读盘
        if let Some(newest) = newest {
            if read_to_string(&newest.path).ok().as_deref() == Some(content.as_str()) {
                *self.next_backup_allowed_at.lock().unwrap() = Some(now + interval);
                return;
            }
        }

        match write_backup(data_path, config_filename, &content) {
            Ok(name) => {
                *self.next_backup_allowed_at.lock().unwrap() = Some(now + interval);
                log::info!("AppConfigState: rolling backup written {}", name);
                prune_backups(data_path, config_filename);
            }
            Err(e) => {
                log::warn!(
                    "AppConfigState: rolling backup failed (save continues): {}",
                    e
                );
            }
        }
    }

    /// Compatibility boundary for host commands that return display errors.
    pub fn save_config(&self, revision: u64, config: Value) -> Result<u64, String> {
        self.commit(revision, config)
            .map_err(|error| error.to_string())
    }

    /// 保存配置到磁盘并更新内存
    pub fn commit(&self, revision: u64, config: Value) -> Result<u64, CommitError> {
        self.write_revision(revision, Replace(config))
            .map(|r| r.revision)
    }

    pub(crate) fn write_revision(
        &self,
        revision: u64,
        change: Change,
    ) -> Result<CommitReceipt, CommitError> {
        let mut current = self.config.lock().map_err(|e| e.to_string())?;
        if current.revision != revision {
            return Err(Conflict {
                actual: current.revision,
            });
        }
        if let Replace(config) | Desktop { config, .. } = &change {
            if !is_valid_mxu_config(config) {
                return Err(Invalid("配置结构无效"));
            }
        }
        if self.blocked {
            return Err(Invalid(INVALID));
        }
        let project = self.project_name.as_deref().unwrap_or_default();
        let Prepared {
            mut config,
            status,
            backup_required,
        } = self
            .key
            .prepare(project, self.interface(), &current.value, change)?;
        let current_channels = current.value["settings"]["externalNotification"]["configs"]
            .as_array()
            .map_or(0, Vec::len);
        let incoming_channels = config["settings"]["externalNotification"]["configs"]
            .as_array()
            .map_or(0, Vec::len);
        if incoming_channels > crate::MAX_NOTIFICATION_CHANNELS
            && (current_channels <= crate::MAX_NOTIFICATION_CHANNELS
                || incoming_channels > current_channels)
        {
            return Err(Invalid("通知渠道数量超过上限（最多 64 个）"));
        }
        // Older clients can save unrelated edits without either region field.
        if crate::configured_server(&config).is_none() {
            if let Some(server) = crate::configured_server(&current.value) {
                config["settings"]["gameServer"] = Value::from(server);
            }
        }
        let next = revision.checked_add(1).ok_or(Invalid("版本已耗尽"))?;
        let data_path = &self.data;
        let project_name = &self.project_name;
        let config_filename = make_config_filename(project_name.as_deref());
        let config_dir = Path::new(&data_path).join("config");

        if !config_dir.exists() {
            create_dir_all(&config_dir).map_err(|e| format!("创建配置目录失败: {}", e))?;
        }

        let config_path = config_dir.join(&config_filename);

        // 防止空实例列表覆盖已有非空配置（与前端 stores/configFile.ts 保持一致）
        let new_instances_empty = config
            .get("instances")
            .and_then(|v| v.as_array())
            .map(|a| a.is_empty())
            .unwrap_or(true);

        if new_instances_empty && config_path.exists() {
            if let Ok(existing_content) = read_to_string(&config_path) {
                let existing: JsonResult<Value> = parse_json(&existing_content);
                if let Ok(existing) = existing {
                    let existing_non_empty = existing
                        .get("instances")
                        .and_then(|v| v.as_array())
                        .map(|a| !a.is_empty())
                        .unwrap_or(false);
                    if existing_non_empty {
                        log::error!(
                            "AppConfigState: refusing to overwrite non-empty config with empty instances"
                        );
                        return Err(Invalid("拒绝用空实例列表覆盖已有配置"));
                    }
                }
            }
        }

        // 滚动备份：把磁盘上的上一代配置存进备份池。
        // 内含 1 天间隔判定，绝大多数保存会在这里直接返回。
        if backup_required {
            let content = to_string_pretty(&*current.value).map_err(|e| e.to_string())?;
            write_backup(data_path, &config_filename, &content).map_err(|e| e.to_string())?;
        } else {
            self.rolling_backup(Path::new(&data_path), &config_filename, &config_path);
        }

        let notification = current
            .notification
            .advance(&current.value, &config, project, next);
        notification.persist_fertilizer_since(&mut config);
        let content = to_string_pretty(&config).map_err(|e| format!("序列化配置失败: {}", e))?;

        let mut updated = Snapshot {
            revision: next,
            webhooks: Default::default(),
            notification,
            value: Arc::new(config),
        };
        self.prune_webhook_access(&mut current, &updated)?;
        updated.webhooks = current.webhooks.clone();
        atomic_write_config(&config_path, &content)?;
        *current = updated;
        Ok(CommitReceipt {
            revision: next,
            notification_channel_slots: crate::future_channels::visible_slots(&current.value),
            status,
        })
    }

    /// Names are looked up only in the host-generated catalog. No caller path is joined.
    pub fn backup_names(&self) -> Vec<String> {
        list_backups_newest_first(
            self.data(),
            &make_config_filename(self.project_name.as_deref()),
        )
        .into_iter()
        .take(BACKUP_KEEP_COUNT)
        .map(|entry| entry.name)
        .collect()
    }

    /// Create a user-requested backup independently of the daily rolling interval.
    pub fn backup(&self) -> IoResult<String> {
        let name = make_config_filename(self.project_name.as_deref());
        let content = to_string_pretty(&*self.snapshot().value)?;
        let created = write_backup(self.data(), &name, &content)?;
        prune_backups(self.data(), &name);
        Ok(created)
    }

    /// Read a known regular file inside the canonical backup directory.
    pub(crate) fn read_backup(&self, id: &str) -> IoResult<Value> {
        let name = make_config_filename(self.project_name.as_deref());
        let found = list_backups_newest_first(self.data(), &name)
            .into_iter()
            .find(|v| v.name == id)
            .ok_or(NotFound)?;
        let expected = backup_dir(&self.data().canonicalize()?).join(id);
        if found.path.canonicalize()? != expected || !found.path.is_file() {
            return Err(PermissionDenied.into());
        }
        let mut config: Value = parse_json_bytes(&read(expected)?)?;
        if !is_valid_mxu_config(&config) {
            return Err(InvalidData.into());
        }
        crate::renamed_tasks::migrate(&mut config);
        Ok(config)
    }

    pub fn notification_host(&self) -> NotificationHost {
        NotificationHost(Arc::downgrade(&self.config))
    }

    pub fn notification_guard(
        &self,
        allowed: impl Fn(&Snapshot) -> bool + Send + Sync + 'static,
    ) -> NotificationGuard {
        self.notification_guard_with_approvals(self.snapshot().webhook_approvals(), allowed)
    }

    pub fn notification_guard_with_approvals(
        &self,
        approvals: WebhookApprovals,
        allowed: impl Fn(&Snapshot) -> bool + Send + Sync + 'static,
    ) -> NotificationGuard {
        NotificationGuard {
            host: self.notification_host(),
            approvals,
            webhook: None,
            allowed: Box::new(allowed),
        }
    }

    /// Take a snapshot without holding the lock during serialization or callbacks.
    pub fn snapshot(&self) -> Snapshot {
        self.config
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

// ============================================================================
// 内部辅助函数
// ============================================================================

/// 原子写入配置文件：先写到临时文件并落盘，再 rename 覆盖正式文件。
/// 与前端 stores/configFile.ts 保持一致，避免进程在写入中途被杀时把配置文件截断为 0 字节。
fn atomic_write_config(config_path: &Path, content: &str) -> Result<(), String> {
    write_atomic(config_path, content).map_err(|e| format!("写入配置文件失败: {}", e))
}

fn initialize_game_server(config: &mut Value, detect: impl FnOnce() -> &'static str) {
    if crate::configured_server(config).is_none() {
        config["settings"]["gameServer"] = Value::from(detect());
    }
}

fn default_config() -> Value {
    serde_json::json!({
        "version": "1.0",
        "instances": [],
        "settings": {
            "theme": "system",
            "language": "system"
        }
    })
}

/// 判断读到的配置内容是否已损坏。
///
/// 断电 / 蓝屏后 NTFS 会保留文件长度但把数据读成全 0（文件大小走 journal 落了盘，
/// 数据没落盘）。NUL 是合法 UTF-8，`read_to_string` 不会失败，所以这种「等长全零」
/// 必须显式识别出来。空文件同样视为损坏。
fn is_corrupt_content(content: &str) -> bool {
    content.chars().all(|c| c == '\0' || c.is_whitespace())
}

/// 判断 JSON 是否是结构上可用的 MXU 配置（与前端 `isValidMxuConfig` 保持一致）
fn is_valid_mxu_config(value: &Value) -> bool {
    value.get("version").and_then(|v| v.as_str()).is_some()
        && value.get("instances").and_then(|v| v.as_array()).is_some()
        && value.get("settings").and_then(|v| v.as_object()).is_some()
}

struct BackupEntry {
    name: String,
    path: PathBuf,
    time: NaiveDateTime,
}

fn backup_dir(data_path: &Path) -> PathBuf {
    data_path.join("cache").join(BACKUP_SUBDIR)
}

/// 备份文件名前缀，例如 `mxu-ObsycEnd-`
fn make_backup_prefix(config_filename: &str) -> String {
    format!(
        "{}-",
        config_filename
            .strip_suffix(".json")
            .unwrap_or(config_filename)
    )
}

fn parse_backup_timestamp(filename: &str, prefix: &str) -> Option<NaiveDateTime> {
    let stem = filename.strip_prefix(prefix)?.strip_suffix(".json")?;
    let stem = match stem.rsplit_once('-') {
        Some((ts, suffix))
            if ts.len() == 15
                && !suffix.is_empty()
                && suffix.bytes().all(|b| b.is_ascii_digit()) =>
        {
            ts
        }
        _ => stem,
    };
    NaiveDateTime::parse_from_str(stem, "%Y%m%d-%H%M%S%.f").ok()
}

/// 供前端展示的备份时间
fn format_backup_display_time(time: NaiveDateTime) -> String {
    time.format("%Y-%m-%d %H:%M").to_string()
}

/// 列出该项目的所有备份，按时间从新到旧排序
fn list_backups_newest_first(data_path: &Path, config_filename: &str) -> Vec<BackupEntry> {
    let dir = backup_dir(data_path);
    let prefix = make_backup_prefix(config_filename);

    let Ok(entries) = read_dir(&dir) else {
        return Vec::new();
    };

    let mut backups: Vec<BackupEntry> = entries
        .filter_map(|entry| entry.ok())
        .filter_map(|entry| {
            let name = entry.file_name().to_string_lossy().to_string();
            let time = parse_backup_timestamp(&name, &prefix)?;
            Some(BackupEntry {
                path: dir.join(&name),
                name,
                time,
            })
        })
        .collect();

    backups.sort_by_key(|b| Reverse(b.time));
    backups
}

/// 把内容写入备份池，返回备份文件名。
///
/// 备份是凭据泄露的高风险路径：写入前统一删除 CDK/PAT 明文、密文与末四位元数据，
/// 恢复配置时不会把旧凭据重新带回配置文件。
fn write_backup(data_path: &Path, config_filename: &str, content: &str) -> Result<String, IoError> {
    let dir = backup_dir(data_path);
    create_dir_all(&dir)?;

    let name = format!(
        "{}{}.json",
        make_backup_prefix(config_filename),
        Local::now().format("%Y%m%d-%H%M%S%.6f")
    );
    write(dir.join(&name), sanitize_backup_content(content)?)?;
    Ok(name)
}

/// Never copy input text that could not be inspected into a backup.
fn sanitize_backup_content(content: &str) -> JsonResult<String> {
    let mut value = parse_json(content)?;
    strip_credential_fields(&mut value);
    to_string_pretty(&value)
}

/// 按份数裁剪备份池，只保留最近 `BACKUP_KEEP_COUNT` 份
fn prune_backups(data_path: &Path, config_filename: &str) {
    let backups = list_backups_newest_first(data_path, config_filename);
    for stale in backups.iter().skip(BACKUP_KEEP_COUNT) {
        match remove_file(&stale.path) {
            Ok(()) => log::info!("AppConfigState: removed old backup {}", stale.name),
            Err(e) => log::warn!(
                "AppConfigState: failed to remove old backup {}: {}",
                stale.name,
                e
            ),
        }
    }
}

fn make_config_filename(project_name: Option<&str>) -> String {
    match project_name {
        Some(name) => {
            let sanitized: String = name
                .chars()
                .map(|c| {
                    if c == '/' || c == '\\' || c == '.' || c == ':' {
                        '_'
                    } else {
                        c
                    }
                })
                .collect();
            format!("mxu-{}.json", sanitized)
        }
        None => "mxu.json".to_string(),
    }
}

/// 加载 interface.json 中声明的翻译文件
fn load_translations(interface: &Value, base_dir: &Path) -> HashMap<String, Value> {
    let mut translations = HashMap::new();

    let languages = match interface.get("languages").and_then(|v| v.as_object()) {
        Some(l) => l.clone(),
        None => return translations,
    };

    for (lang, rel_path) in &languages {
        let rel_path_str = match rel_path.as_str() {
            Some(s) => s,
            None => continue,
        };
        let lang_path = base_dir.join(rel_path_str);
        if lang_path.exists() {
            match read_to_string(&lang_path) {
                Ok(content) => match parse_jsonc(&content) {
                    Ok(value) => {
                        translations.insert(lang.clone(), value);
                    }
                    Err(e) => {
                        log::warn!("AppConfigState: parse translation [{}] failed: {}", lang, e);
                    }
                },
                Err(e) => {
                    log::warn!("AppConfigState: read translation [{}] failed: {}", lang, e);
                }
            }
        }
    }

    translations
}

/// 处理 interface.json 中的 `import` 字段，将额外文件合并到主 interface
fn process_imports(interface: &mut Value, base_dir: &Path) {
    let imports: Vec<String> = match interface.get("import").and_then(|v| v.as_array()) {
        Some(arr) => arr
            .iter()
            .filter_map(|v| v.as_str().map(|s| s.to_string()))
            .collect(),
        None => return,
    };

    for rel_path in &imports {
        let full_path = base_dir.join(rel_path);
        match read_to_string(&full_path) {
            Ok(content) => match parse_jsonc(&content) {
                Ok(imported) => {
                    merge_imported(interface, &imported);
                    log::info!("AppConfigState: merged import {:?}", rel_path);
                }
                Err(e) => {
                    log::warn!("AppConfigState: parse import {:?} failed: {}", rel_path, e);
                }
            },
            Err(e) => {
                log::warn!("AppConfigState: read import {:?} failed: {}", rel_path, e);
            }
        }
    }
}

/// 将导入的内容合并到主 interface（与 interfaceLoader.ts 的 mergeImported 行为一致）
fn merge_imported(interface: &mut Value, imported: &Value) {
    // Project-wide options participate in every invocation, including unattended runs.
    if let Some(options) = imported["global_option"].as_array() {
        if interface["global_option"].is_null() {
            interface["global_option"] = serde_json::json!([]);
        }
        if let Some(target) = interface["global_option"].as_array_mut() {
            target.extend(options.iter().cloned());
        }
    }
    // 合并 task 数组（追加到末尾）
    if let Some(tasks) = imported.get("task").and_then(|v| v.as_array()) {
        if let Some(arr) = interface.get_mut("task").and_then(|v| v.as_array_mut()) {
            arr.extend(tasks.iter().cloned());
        } else {
            interface["task"] = Array(tasks.to_vec());
        }
    }

    // 合并 option 对象（后导入覆盖先导入）
    if let Some(options) = imported.get("option").and_then(|v| v.as_object()) {
        if let Some(main_opts) = interface.get_mut("option").and_then(|v| v.as_object_mut()) {
            for (k, v) in options {
                main_opts.insert(k.clone(), v.clone());
            }
        } else {
            interface["option"] = imported["option"].clone();
        }
    }

    // 合并 preset 数组（追加到末尾）
    if let Some(presets) = imported.get("preset").and_then(|v| v.as_array()) {
        if let Some(arr) = interface.get_mut("preset").and_then(|v| v.as_array_mut()) {
            arr.extend(presets.iter().cloned());
        } else {
            interface["preset"] = Array(presets.to_vec());
        }
    }

    // MXU 扩展：合并 setting 数组（追加到末尾，保持导入顺序）
    if let Some(settings) = imported.get("setting").and_then(|v| v.as_array()) {
        if let Some(arr) = interface.get_mut("setting").and_then(|v| v.as_array_mut()) {
            arr.extend(settings.iter().cloned());
        } else {
            interface["setting"] = Array(settings.to_vec());
        }
    }

    // 合并 group 数组（按 name 去重，先定义优先）
    if let Some(groups) = imported.get("group").and_then(|v| v.as_array()) {
        let existing_names: HashSet<String> = interface
            .get("group")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|g| {
                        g.get("name")
                            .and_then(|n| n.as_str())
                            .map(|s| s.to_string())
                    })
                    .collect()
            })
            .unwrap_or_default();

        let new_groups: Vec<Value> = groups
            .iter()
            .filter(|g| {
                !g.get("name")
                    .and_then(|n| n.as_str())
                    .map(|name| existing_names.contains(name))
                    .unwrap_or(false)
            })
            .cloned()
            .collect();

        if !new_groups.is_empty() {
            if let Some(arr) = interface.get_mut("group").and_then(|v| v.as_array_mut()) {
                arr.extend(new_groups);
            } else {
                interface["group"] = Array(new_groups);
            }
        }
    }

    // v2.7.0: 合并 pretask（单对象视为一项，按导入顺序追加为有序列表）
    let imported_pretasks = normalize_external_task(imported.get("pretask"));
    if !imported_pretasks.is_empty() {
        let mut merged = normalize_external_task(interface.get("pretask"));
        merged.extend(imported_pretasks);
        interface["pretask"] = Array(merged);
    }
}

/// 将 pretask 字段（单对象或数组）标准化为 Vec，未定义则返回空 Vec。
fn normalize_external_task(value: Option<&Value>) -> Vec<Value> {
    match value {
        Some(Array(arr)) => arr.clone(),
        Some(v) if v.is_object() => vec![v.clone()],
        _ => Vec::new(),
    }
}

/// 解析 JSONC（带注释的 JSON），去除 `//` 和 `/* */` 注释后用 serde_json 解析
pub fn parse_jsonc(content: &str) -> Result<Value, JsonError> {
    let stripped = strip_jsonc_comments(content);
    parse_json(&stripped)
}

/// 去除 JSONC 中的注释，保留字符串内的斜杠字符
fn strip_jsonc_comments(content: &str) -> String {
    let mut result = String::with_capacity(content.len());
    let mut chars = content.chars().peekable();
    let mut in_string = false;
    let mut escape_next = false;

    while let Some(ch) = chars.next() {
        if escape_next {
            result.push(ch);
            escape_next = false;
            continue;
        }

        if in_string {
            match ch {
                '\\' => {
                    result.push(ch);
                    escape_next = true;
                }
                '"' => {
                    result.push(ch);
                    in_string = false;
                }
                _ => result.push(ch),
            }
            continue;
        }

        match ch {
            '"' => {
                result.push(ch);
                in_string = true;
            }
            '/' => match chars.peek() {
                Some('/') => {
                    chars.next(); // consume second '/'
                    for c in chars.by_ref() {
                        if c == '\n' {
                            result.push('\n');
                            break;
                        }
                    }
                }
                Some('*') => {
                    chars.next(); // consume '*'
                    loop {
                        match chars.next() {
                            Some('*') if chars.peek() == Some(&'/') => {
                                chars.next(); // consume '/'
                                break;
                            }
                            None => break,
                            _ => {}
                        }
                    }
                }
                _ => result.push(ch),
            },
            _ => result.push(ch),
        }
    }

    result
}

#[cfg(test)]
mod server_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn configured_profiles_skip_host_detection() {
        for (settings, expected) in [
            (json!({"gameServer":"cn","aggregatorSource":"gameta_us"}), "cn"),
            (json!({"gameServer":"eu","aggregatorSource":"auto"}), "eu"),
            (json!({"aggregatorSource":"cn"}), "cn"),
            (json!({"gameServer":"bad","aggregatorSource":"gameta_us"}), "us"),
        ] {
            let mut config = default_config();
            config["settings"] = settings;
            initialize_game_server(&mut config, || panic!("unexpected host detection"));
            assert_eq!(crate::game_server(&config), expected);
        }
    }

    #[test]
    fn automatic_market_becomes_a_single_host_choice() {
        for source in [None, Some("auto"), Some("unknown")] {
            let mut config = default_config();
            if let Some(source) = source {
                config["settings"]["aggregatorSource"] = Value::from(source);
            }
            initialize_game_server(&mut config, || "cht");
            initialize_game_server(&mut config, || panic!("detected twice"));
            assert_eq!(config["settings"]["gameServer"], "cht");
        }
    }

    #[test]
    fn legacy_saves_preserve_the_clock_but_can_supply_a_market() {
        let dir = tempfile::tempdir().unwrap();
        let store = AppConfigState::acquire(dir.path(), dir.path()).unwrap();
        let mut explicit = default_config();
        explicit["settings"]["gameServer"] = json!("eu");
        store.commit(0, explicit).unwrap();
        store.commit(1, default_config()).unwrap();
        assert_eq!(crate::game_server(&store.snapshot().value), "eu");
        let mut legacy = default_config();
        legacy["settings"]["aggregatorSource"] = json!("gameta_asia");
        store.commit(2, legacy).unwrap();
        assert_eq!(crate::game_server(&store.snapshot().value), "asia");
    }

    #[test]
    fn fresh_profile_persists_the_same_server_for_desktop_and_web() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let store = AppConfigState::acquire(root, root).unwrap();
        let server = store.snapshot().value["settings"]["gameServer"].clone();
        assert!(server.is_string());
        assert_eq!(store.web_config()["config"]["settings"]["gameServer"], server);
        drop(store);
        let reopened = AppConfigState::open(root, root);
        assert_eq!(reopened.snapshot().value["settings"]["gameServer"], server);
    }
}

#[cfg(test)]
mod backup_sanitize_tests {
    use super::sanitize_backup_content;

    #[test]
    fn backup_sanitize_removes_all_credential_fields() {
        let content = r#"{
          "settings": {
            "mirrorChyan": {
              "channel": "beta",
              "cdk": "cdk-secret",
              "cdkEncrypted": "cdk-cipher",
              "cdkLast4": "1234",
              "cdkConfigured": true,
              "githubPat": "ghp_secret",
              "githubPatEncrypted": "pat-cipher",
              "githubPatLast4": "7890",
              "githubPatConfigured": true
            },
            "proxy": { "url": "http://127.0.0.1:7897" }
          }
        }"#;

        let sanitized = sanitize_backup_content(content).unwrap();
        assert!(!sanitized.contains("cdk-secret"));
        assert!(!sanitized.contains("cdk-cipher"));
        assert!(!sanitized.contains("1234"));
        assert!(!sanitized.contains("ghp_secret"));
        assert!(!sanitized.contains("pat-cipher"));
        assert!(!sanitized.contains("7890"));
        assert!(sanitized.contains("\"channel\": \"beta\""));
        assert!(sanitized.contains("http://127.0.0.1:7897"));
    }

    #[test]
    fn backup_sanitize_rejects_unparsable_content() {
        assert!(sanitize_backup_content("not json").is_err());
    }
}

#[cfg(test)]
mod transaction_tests {
    use super::*;

    #[test]
    fn sealed_snapshot_survives_reopen_and_rejects_corrupt_envelopes() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let state = AppConfigState::acquire(root, root).unwrap();
        let mut config = default_config();
        config["settings"]["externalNotification"] = serde_json::json!({"configs":[{"id":"demo","type":"customWebhook","url":"private-sample"}]});
        state.commit(0, config).unwrap();
        let sealed = state.snapshot();
        assert!(!sealed.value.to_string().contains("private-sample"));
        assert!(sealed.value.to_string().contains("enc:v2:"));
        assert!(!state.web_config().to_string().contains("enc:v2:"));
        drop(state);
        let state = AppConfigState::acquire(root, root).unwrap();
        let reopened = state.snapshot();
        assert_eq!(reopened.value, sealed.value);
        let channels = reopened.notification_channels();
        let (grant, raw) = channels.grants().next().unwrap();
        assert_eq!(grant.receipt_id(), "demo");
        assert_eq!(channels.resolve(&grant), Some(raw));
        assert_eq!(
            state.desktop_config().unwrap()["config"]["settings"]["externalNotification"]
                ["configs"][0]["url"],
            "private-sample"
        );
        let mut tampered = (*sealed.value).clone();
        tampered["settings"]["externalNotification"]["configs"][0]["id"] = "other".into();
        assert!(state.commit(0, tampered.clone()).is_err());
        let unchanged = state.snapshot();
        assert_eq!(unchanged.revision, 0);
        assert_eq!(unchanged.notification_channels().resolve(&grant), Some(raw));
        drop(state);
        let path = root.join("config").join(make_config_filename(None));
        use serde_json::to_vec;
        let bytes = to_vec(&tampered).unwrap();
        write(&path, &bytes).unwrap();
        let blocked = AppConfigState::acquire(root, root).unwrap();
        let view = blocked.desktop_config().unwrap();
        assert_eq!(view["lockedSecrets"].as_array().unwrap().len(), 1);
        assert!(!view.to_string().contains("enc:v2:"));
        assert!(blocked.commit(0, default_config()).is_err());
        assert_eq!(read(&path).unwrap(), bytes);
        let mut edited = view["config"].clone();
        edited["settings"]["language"] = "en-US".into();
        blocked.save_desktop(0, edited, true).unwrap();
        assert_eq!(
            blocked.snapshot().value["settings"]["externalNotification"],
            tampered["settings"]["externalNotification"]
        );
        let backups = blocked.backup_names().len();
        blocked.reset_locked(1).unwrap();
        assert!(blocked.backup_names().len() > backups);
        assert!(!blocked.snapshot().value.to_string().contains("enc:v2:"));
        drop(blocked);
    }

    #[test]
    fn proxy_routes_preserve_opt_out_and_reject_stale_or_locked_values() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let state = AppConfigState::acquire(root, root).unwrap();
        assert_eq!(state.update_proxy().unwrap(), None);

        let mut plain_config = default_config();
        plain_config["settings"]["proxy"] = serde_json::json!({"url": serde_json::Value::Null});
        state.commit(0, plain_config).unwrap();
        assert_eq!(state.update_proxy().unwrap(), None);

        let mut blank_config = default_config();
        blank_config["settings"]["proxy"] = serde_json::json!({"url": "   "});
        state.commit(1, blank_config).unwrap();
        assert_eq!(state.update_proxy().unwrap(), None);

        let mut unauth_config = default_config();
        let plain_url = "http://localhost:8080";
        unauth_config["settings"]["proxy"] = serde_json::json!({"url": plain_url});
        state.commit(2, unauth_config).unwrap();
        assert_eq!(state.update_proxy().unwrap().as_deref(), Some(plain_url));
        assert_eq!(state.desktop_update_proxy(None, false).unwrap(), None);
        assert_eq!(
            state.desktop_update_proxy(None, true).unwrap().as_deref(),
            Some(plain_url)
        );

        let mut config = default_config();
        let url = "http://user:dummy@localhost:8080";
        config["settings"]["proxy"] = serde_json::json!({"url": format!("  {url}  ")});
        state.commit(3, config).unwrap();
        assert_eq!(state.update_proxy().unwrap().as_deref(), Some(url));
        assert_eq!(state.desktop_update_proxy(None, false).unwrap(), None);
        assert_eq!(
            state
                .desktop_update_proxy(Some(format!(" {url} ")), false)
                .unwrap()
                .as_deref(),
            Some(url)
        );
        assert!(state
            .desktop_update_proxy(Some("http://elsewhere:80".into()), false)
            .is_err());
        assert_eq!(
            state.desktop_update_proxy(None, true).unwrap().as_deref(),
            Some(url)
        );
        let updated_url = "http://user:dummy@another:9000";
        let mut edit = state.desktop_config().unwrap()["config"].take();
        edit["settings"]["proxy"]["url"] = updated_url.into();
        state.save_desktop(4, edit, false).unwrap();
        assert_eq!(state.update_proxy().unwrap().as_deref(), Some(updated_url));
        let mut stored = (*state.snapshot().value).clone();
        assert!(!stored.to_string().contains("dummy"));
        assert!(!state.web_config().to_string().contains("enc:v2:"));
        state.commit(5, default_config()).unwrap();
        assert!(state
            .desktop_update_proxy(Some(updated_url.into()), false)
            .is_err());
        drop(state);

        stored["settings"]["proxy"]["url"] = serde_json::json!("enc:v2:damaged");
        let path = root.join("config").join(make_config_filename(None));
        stored["settings"]["externalNotification"] = serde_json::json!({"configs":[
            {"type":"qqBot","id":"qq","appSecret":"enc:v2:unavailable"}
        ]});
        let mut legacy = stored.clone();
        legacy["settings"]["proxy"]["url"] = url.into();
        write(&path, serde_json::to_vec(&legacy).unwrap()).unwrap();
        let mixed = AppConfigState::acquire(root, root).unwrap();
        assert!(mixed.update_proxy().is_err());
        drop(mixed);
        write(&path, serde_json::to_vec(&stored).unwrap()).unwrap();
        let locked = AppConfigState::acquire(root, root).unwrap();
        assert!(locked.update_proxy().is_err());
        assert!(locked.desktop_update_proxy(None, false).is_err());
        assert!(locked.desktop_update_proxy(None, true).is_err());
        assert!(locked
            .desktop_update_proxy(Some(url.into()), false)
            .is_err());
        let mut locked_edit = locked.desktop_config().unwrap()["config"].take();
        locked_edit["settings"]["proxy"]["url"] = "http://user:other@another:9000".into();
        assert!(matches!(
            locked.save_desktop(0, locked_edit, true),
            Err(CommitError::Invalid(_))
        ));
        drop(locked);

        write(
            &path,
            serde_json::to_vec(&serde_json::json!({
                "version": "1.0",
                "settings": {
                    "externalNotification": {
                        "configs": [{"type": "customWebhook", "id": "bad", "url": "enc:v1:!!!"}]
                    }
                },
                "instances": []
            }))
            .unwrap(),
        )
        .unwrap();
        let blocked = AppConfigState::acquire(root, root).unwrap();
        assert!(blocked.blocked);
        assert!(blocked.update_proxy().is_err());
        assert!(blocked.desktop_update_proxy(None, false).is_err());
    }

    #[test]
    fn concurrent_edits_commit_only_one_generation() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let state = AppConfigState::open(root, root);
        use std::thread::scope;
        scope(|scope| {
            let edit = |v| {
                let mut config = default_config();
                config["marker"] = serde_json::json!(v);
                config["settings"]["externalNotification"] = serde_json::json!({
                    "configs":[{"type":"qqBot","id":format!("channel-{v}")}]
                });
                state.save_config(0, config)
            };
            let a = scope.spawn(move || edit(1));
            let b = edit(2);
            assert_ne!(a.join().unwrap().is_ok(), b.is_ok());
        });
        let current = state.snapshot();
        assert_eq!(current.revision, 1);
        let reopened = AppConfigState::open(root, root).snapshot();
        assert_eq!(current.value, reopened.value);
        let winner = format!("channel-{}", current.value["marker"]);
        for snapshot in [&current, &reopened] {
            let channels = snapshot.notification_channels();
            let mut grants = channels.grants();
            let (grant, raw) = grants.next().unwrap();
            assert_eq!(grant.receipt_id(), winner);
            assert_eq!(channels.qq_command(), Some(raw));
            assert!(grants.next().is_none());
        }
    }
}

#[cfg(test)]
mod ownership {
    use super::*;

    #[test]
    fn successor_waits_for_the_writer_and_then_excludes_other_hosts() {
        let dir = temp_dir().join(format!("obsyc-restart-{}", process_id()));
        let first = AppConfigState::acquire(&dir, &dir).unwrap();
        assert!(matches!(
            AppConfigState::acquire(&dir, &dir),
            Err(error) if error.kind() == WouldBlock
        ));
        let mut owner = Some(first);
        let next = AppConfigState::acquire_writer(&dir, &dir, || owner.take().is_some()).unwrap();
        assert!(
            owner.is_none(),
            "the successor must encounter the existing writer"
        );
        assert!(AppConfigState::acquire(&dir, &dir).is_err());
        drop(next);
        remove_dir_all(dir).unwrap();
    }

    #[test]
    fn writer_excludes_a_second_host_until_drop() {
        let dir = temp_dir().join(format!("obsyc-writer-{}", process_id()));
        let first = AppConfigState::acquire(&dir, &dir).unwrap();
        assert!(AppConfigState::acquire(&dir, &dir).is_err());
        drop(first);
        drop(AppConfigState::acquire(&dir, &dir).unwrap());
        remove_dir_all(dir).unwrap();
    }

    #[test]
    fn commit_rejects_oversized_notification_channel_list() {
        let dir = temp_dir().join(format!(
            "obsyc-channel-limit-commit-{}-{}",
            process_id(),
            Local::now().timestamp_micros()
        ));
        let store = AppConfigState::open(&dir, &dir);
        let make_config = |count: usize| {
            let configs: Vec<Value> = (0..count)
                .map(|i| {
                    serde_json::json!({
                        "id": format!("hook-{i}"),
                        "type": "customWebhook",
                        "url": format!("https://example.com/{i}"),
                        "body": "{}"
                    })
                })
                .collect();
            serde_json::json!({
                "version": "1.0",
                "instances": [],
                "settings": {
                    "externalNotification": {
                        "delivery": {"enable": true},
                        "configs": configs
                    }
                }
            })
        };
        assert!(matches!(
            store.commit(0, make_config(500)),
            Err(CommitError::Invalid(_))
        ));
        assert!(matches!(
            store.commit(0, make_config(crate::MAX_NOTIFICATION_CHANNELS + 1)),
            Err(CommitError::Invalid(_))
        ));
        assert_eq!(store.snapshot().revision, 0);
        let rev = store
            .commit(0, make_config(crate::MAX_NOTIFICATION_CHANNELS))
            .unwrap();
        assert_eq!(rev, 1);
        drop(store);
        remove_dir_all(dir).unwrap();
    }
}

fn extract_project_name(interface: &Value) -> Option<String> {
    interface
        .get("name")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

/// 从指定目录的 `interface.json` 读取项目名称（支持 JSONC 注释，trim 并过滤空串）。
pub fn read_interface_project_name(dir: &Path) -> Option<String> {
    let content = read_to_string(dir.join("interface.json")).ok()?;
    let interface: Value = parse_jsonc(&content).ok()?;
    extract_project_name(&interface)
}

impl AppConfigState {
    pub fn loaded_project_name(&self) -> Option<&str> {
        self.project_name.as_deref()
    }
}

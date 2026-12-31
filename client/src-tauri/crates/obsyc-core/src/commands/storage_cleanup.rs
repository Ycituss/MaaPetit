//! 本地存储空间统计与分层自动清理模块
//!
//! 负责：
//! 1. 启动前（WebView2 创建窗口之前）精准清理可重建的浏览器磁盘缓存与旧崩溃转储，绝不触碰 Local Storage / Cookies / IndexedDB 等用户状态；
//! 2. `debug/`、`logs/`、`debug_exports/` 的按天过期清理 + 分区容量上限裁剪（从旧到新，保留近期现场与当前日志）；
//! 3. `cache/` 目录下孤立更新包、过期 `.downloading`、残留 `update_extract`、旧 `VC_redist` 安装包及过期 ETag 缓存的回收；
//! 4. 存储空间分类统计与未使用的独立 WebView2 运行时手动清理。

use serde::Serialize;
use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use obsyc_obsyc::ObsycState;
use obsyc_storage::get_app_data_dir;
use std::sync::{Arc, Mutex, OnceLock};

pub const DEBUG_DIR: &str = "debug";
pub const LOGS_DIR: &str = "logs";
pub const DEBUG_EXPORTS_DIR: &str = "debug_exports";
pub const CACHE_DIR: &str = "cache";

/// `debug/vision/`（调试图像）容量软上限：300 MB
pub const VISION_MAX_BYTES: u64 = 300 * 1024 * 1024;
/// `debug/vision/` 近期保护窗口：60 秒（识别绘图不参与失败诊断采集，缩短保护期以防 `saveDraw` 挂机期间暴涨）
pub const VISION_RECENT_GRACE_SECS: u64 = 60;
/// `debug/on_error/`（失败现场截图与记录）容量软上限：150 MB
pub const ON_ERROR_MAX_BYTES: u64 = 150 * 1024 * 1024;
/// `debug/on_error/` 裁剪时至少保留的最新失败现场组数
pub const ON_ERROR_MIN_KEEP_GROUPS: usize = 20;
/// `debug/`（不含 vision/on_error）与 `logs/` 合计容量软上限：100 MB
pub const OTHER_LOGS_MAX_BYTES: u64 = 100 * 1024 * 1024;
/// `debug_exports/`（历史导出压缩包）容量软上限：150 MB
pub const DEBUG_EXPORTS_MAX_BYTES: u64 = 150 * 1024 * 1024;
/// `debug_exports/` 裁剪时至少保留的最新导出次数
pub const DEBUG_EXPORTS_MIN_KEEP_ENTRIES: usize = 2;
/// 活跃 `debug/obsycfw.log` 触发安全轮转的单文件阈值：48 MB（低于 `OTHER_LOGS_MAX_BYTES` 一半，便于保留最新一份备份）
pub const ACTIVE_OBSYCFW_LOG_ROTATE_BYTES: u64 = 48 * 1024 * 1024;
/// 自动清理的近期保护窗口：最近 10 分钟内修改的文件跳过，避免影响正在进行的排查或诊断上报
pub const RECENT_FILE_GRACE_SECS: u64 = 10 * 60;

pub const ROTATE_STAGING_DIR_NAME: &str = ".rotate_staging";
static ACTIVE_LOG_ROTATE_LOCK: OnceLock<Mutex<()>> = OnceLock::new();
static LOG_CLEANUP_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

/// 串行化日志清理入口（启动异步预算裁剪、定时清理、容量裁剪与手动清空），
/// 防止多线程同时扫描同一批旧文件时因 `NotFound` 漏扣减而突破最小保留下限。
pub fn lock_log_cleanup() -> std::sync::MutexGuard<'static, ()> {
    LOG_CLEANUP_LOCK
        .get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// WebView2 纯缓存自动清理触发阈值：150 MB
pub const WEBVIEW_AUTO_PRUNE_THRESHOLD_BYTES: u64 = 150 * 1024 * 1024;
/// WebView2 纯缓存自动清理周期：7 天
pub const WEBVIEW_AUTO_PRUNE_INTERVAL_SECS: u64 = 7 * 86_400;
/// `pearpal-webview` 纯缓存自动清理触发阈值：50 MB
pub const PEARPAL_WEBVIEW_PRUNE_THRESHOLD_BYTES: u64 = 50 * 1024 * 1024;
/// Crashpad 崩溃转储容量上限：30 MB
pub const CRASHPAD_MAX_BYTES: u64 = 30 * 1024 * 1024;
/// Crashpad 崩溃转储最长保留：7 天
pub const CRASHPAD_MAX_AGE_SECS: u64 = 7 * 86_400;

/// 孤立下载临时文件 / 未安装更新包宽限期：24 小时
pub const STALE_DOWNLOAD_AGE_SECS: u64 = 24 * 3600;
/// `VC_redist` 安装包自动保留期：7 天
pub const STALE_VCREDIST_AGE_SECS: u64 = 7 * 86_400;
/// ETag 文本缓存过期时间：30 天
pub const STALE_ETAG_CACHE_AGE_SECS: u64 = 30 * 86_400;

const WEBVIEW_DATA_SUBDIR: &str = "webview_data";
const PEARPAL_WEBVIEW_SUBDIR: &str = "pearpal-webview";
const WEBVIEW_RUNTIME_SUBDIR: &str = "webview2_runtime";
const WEBVIEW_LAST_CLEANUP_MARKER: &str = ".webview_cache_last_cleanup";
const WEBVIEW_PURGE_NEXT_LAUNCH_MARKER: &str = ".webview_cache_purge_on_next_launch";
const ETAG_INDEX_FILE: &str = "etag-index.json";

#[cfg(windows)]
static WEBVIEW_DATA_DIR: OnceLock<PathBuf> = OnceLock::new();

#[cfg(windows)]
pub fn set_webview_data_dir(path: PathBuf) {
    let _ = WEBVIEW_DATA_DIR.set(path);
}

#[cfg(windows)]
pub fn webview_data_dir() -> Option<&'static Path> {
    WEBVIEW_DATA_DIR.get().map(PathBuf::as_path)
}

fn main_webview_dir(cache_dir: &Path) -> PathBuf {
    #[cfg(windows)]
    if let Some(path) = webview_data_dir() {
        return path.to_path_buf();
    }
    cache_dir.join(WEBVIEW_DATA_SUBDIR)
}

/// WebView2 数据目录内可安全删除并自动重建的无状态缓存子目录白名单。
/// 明确排除 Local Storage / IndexedDB / Cookies / Network / Preferences / Session Storage。
const WEBVIEW_REBUILDABLE_CACHE_DIRS: &[&str] = &[
    "EBWebView/Default/Cache",
    "EBWebView/Default/Code Cache",
    "EBWebView/Default/GPUCache",
    "EBWebView/Default/DawnCache",
    "EBWebView/Default/DawnWebGPUCache",
    "EBWebView/Default/DawnGraphiteCache",
    "EBWebView/Default/Service Worker/CacheStorage",
    "EBWebView/GrShaderCache",
    "EBWebView/GraphiteDawnCache",
    "EBWebView/ShaderCache",
];

const WEBVIEW_CRASHPAD_REPORTS_REL: &str = "EBWebView/Crashpad/reports";

#[derive(Debug, Clone, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CleanupStats {
    pub deleted_files: u64,
    pub freed_bytes: u64,
}

#[derive(Debug, Clone, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CacheCleanupResult {
    pub deleted_files: u64,
    pub freed_bytes: u64,
    pub webview_cleanup_scheduled: bool,
}

#[derive(Debug, Clone, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct StorageUsageReport {
    /// 包括调试事件存档和导出包的日志总占用
    pub logs_bytes: u64,
    /// `debug/vision/` 占用
    pub vision_bytes: u64,
    /// `debug/on_error/` 占用
    pub on_error_bytes: u64,
    /// 可安全清理的本地缓存总占用（WebView2 缓存 + 孤立安装包/临时文件/old/update_extract/ETag 缓存）
    pub cache_bytes: u64,
    /// WebView2 数据目录总占用（含浏览器缓存与用户状态）
    pub webview_total_bytes: u64,
    /// WebView2 中可安全清理的纯缓存占用
    pub webview_cache_bytes: u64,
    /// 独立 WebView2 运行时目录（`cache/webview2_runtime`）占用
    pub webview_runtime_bytes: u64,
    /// 本次启动是否正在使用独立 WebView2 运行时
    pub webview_runtime_in_use: bool,
    /// 是否已预约在下次重启时清理 WebView2 缓存
    pub webview_cleanup_scheduled: bool,
}

#[derive(Debug, Clone)]
struct FileEntry {
    path: PathBuf,
    size: u64,
    modified: SystemTime,
}

fn is_symlink(path: &Path) -> bool {
    std::fs::symlink_metadata(path)
        .map(|m| m.file_type().is_symlink())
        .unwrap_or(false)
}

fn dir_size_bytes(root: &Path) -> u64 {
    if !root.exists() || is_symlink(root) {
        return 0;
    }
    if root.is_file() {
        return std::fs::metadata(root).map(|m| m.len()).unwrap_or(0);
    }
    let Ok(entries) = std::fs::read_dir(root) else {
        return 0;
    };
    let mut total = 0_u64;
    for entry in entries.flatten() {
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_symlink() {
            continue;
        }
        let path = entry.path();
        if ft.is_dir() {
            total = total.saturating_add(dir_size_bytes(&path));
        } else if ft.is_file() {
            total = total.saturating_add(entry.metadata().map(|m| m.len()).unwrap_or(0));
        }
    }
    total
}

fn collect_files_recursive(dir: &Path, skip_subdir_names: &[&str], out: &mut Vec<FileEntry>) {
    if !dir.is_dir() || is_symlink(dir) {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_symlink() {
            continue;
        }
        let path = entry.path();
        if ft.is_dir() {
            if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                if name == ROTATE_STAGING_DIR_NAME || skip_subdir_names.contains(&name) {
                    continue;
                }
            }
            collect_files_recursive(&path, &[], out);
        } else if ft.is_file() {
            let Ok(meta) = entry.metadata() else {
                continue;
            };
            let modified = meta.modified().unwrap_or(UNIX_EPOCH);
            out.push(FileEntry {
                path,
                size: meta.len(),
                modified,
            });
        }
    }
}

fn remove_file_counted(path: &Path, size_hint: u64, stats: &mut CleanupStats) {
    if is_symlink(path) {
        return;
    }
    match std::fs::remove_file(path) {
        Ok(()) => {
            stats.deleted_files = stats.deleted_files.saturating_add(1);
            stats.freed_bytes = stats.freed_bytes.saturating_add(size_hint);
        }
        Err(e) => {
            log::debug!("跳过无法删除的文件 [{}]: {}", path.display(), e);
        }
    }
}

fn clear_dir_contents_counted(dir: &Path, stats: &mut CleanupStats) {
    if !dir.is_dir() || is_symlink(dir) {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_symlink() {
            continue;
        }
        let path = entry.path();
        if ft.is_dir() {
            clear_dir_contents_counted(&path, stats);
            let _ = std::fs::remove_dir(&path);
        } else if ft.is_file() {
            let size = entry.metadata().map(|m| m.len()).unwrap_or(0);
            remove_file_counted(&path, size, stats);
        }
    }
}

fn remove_dir_tree_counted(dir: &Path, stats: &mut CleanupStats) {
    if !dir.exists() || is_symlink(dir) {
        return;
    }
    if dir.is_file() {
        let size = std::fs::metadata(dir).map(|m| m.len()).unwrap_or(0);
        remove_file_counted(dir, size, stats);
        return;
    }
    clear_dir_contents_counted(dir, stats);
    let _ = std::fs::remove_dir(dir);
}

/// 递归删除 `dir` 下的空子目录（保留 `dir` 自身）。
pub fn remove_empty_subdirs(dir: &Path) {
    if !dir.is_dir() || is_symlink(dir) {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_symlink() || !ft.is_dir() {
            continue;
        }
        let path = entry.path();
        if path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|name| name == ROTATE_STAGING_DIR_NAME)
        {
            continue;
        }
        remove_empty_subdirs(&path);
        let _ = std::fs::remove_dir(&path);
    }
}

fn is_within_grace(modified: SystemTime, now: SystemTime, grace_secs: u64) -> bool {
    let Some(cutoff) = now.checked_sub(Duration::from_secs(grace_secs)) else {
        return false;
    };
    modified >= cutoff
}

fn matches_excluded_name(path: &Path, exclude_file_name: Option<&str>) -> bool {
    let Some(excluded) = exclude_file_name else {
        return false;
    };
    path.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|name| name == excluded)
}

/// 判断是否为已轮转完成的 ObsycFramework 历史备份日志（如 `obsycfw.bak.2026.12.11-22.57.38.335.log`）。
/// 这类文件已不再被任何进程写入，在总容量超标时可优先回收。
pub fn is_rotated_obsycfw_backup(path: &Path) -> bool {
    path.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|name| {
            let lower = name.to_ascii_lowercase();
            lower.starts_with("obsycfw.bak.") && lower.ends_with(".log")
        })
}

fn is_obsycfw_log_filename(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.starts_with("obsycfw") && lower.ends_with(".log")
}

/// 将 `staging_dir` 中非 `obsycfw*.log` 的意外文件/子目录迁回 `debug_dir`，避免极短切换窗口内丢失现场。
fn rescue_non_obsycfw_entries(staging_dir: &Path, debug_dir: &Path) {
    let Ok(entries) = std::fs::read_dir(staging_dir) else {
        return;
    };
    for entry in entries.flatten() {
        let src = entry.path();
        let Some(name) = src.file_name() else {
            continue;
        };
        if let Some(name_str) = name.to_str() {
            if src.is_file() && is_obsycfw_log_filename(name_str) {
                continue;
            }
        }
        let dst = debug_dir.join(name);
        if src.is_dir() && dst.is_dir() {
            rescue_non_obsycfw_entries(&src, &dst);
            let _ = std::fs::remove_dir(&src);
        } else if !dst.exists() {
            let _ = std::fs::rename(&src, &dst);
        }
    }
}

fn next_rotated_backup_path(debug_dir: &Path) -> PathBuf {
    let stamp = chrono::Local::now().format("%Y.%m.%d-%H.%M.%S%.3f");
    let primary = debug_dir.join(format!("obsycfw.bak.{stamp}.log"));
    if !primary.exists() {
        return primary;
    }
    for seq in 1..=99_u32 {
        let candidate = debug_dir.join(format!("obsycfw.bak.{stamp}.{seq}.log"));
        if !candidate.exists() {
            return candidate;
        }
    }
    primary
}

/// 计算轮转临时目录路径：放在 `debug_dir` 同级的父目录下（`<data_dir>/.rotate_staging`），
/// 而不是 `debug_dir` 内部。
///
/// ObsycFramework 的 `Logger::start_logging(log_dir)` 会启动一个 detached 后台 C++ 线程遍历
/// `std::filesystem::recursive_directory_iterator(log_dir, ec)`，但 range-for 的 `operator++()`
/// 不带 `error_code` 且无异常捕获；若 `.rotate_staging` 位于 `debug_dir` 内并在切回 `debug_dir`
/// 后立即被删除，该后台线程会抛出未捕获的 `filesystem_error` 并直接 `abort()`（`SIGABRT`）。
fn rotate_staging_dir_for(debug_dir: &Path) -> PathBuf {
    debug_dir
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or(debug_dir)
        .join(ROTATE_STAGING_DIR_NAME)
}

/// 通过短暂切换到同级临时目录释放文件锁并轮转活跃 `obsycfw.log`（Windows 路径，全平台可测）。
#[cfg_attr(unix, allow(dead_code))]
fn rotate_obsycfw_log_via_staging<F>(
    debug_dir: &Path,
    min_bytes: u64,
    mut set_log_dir: F,
) -> Result<bool, String>
where
    F: FnMut(&Path) -> Result<(), String>,
{
    let active_log = debug_dir.join("obsycfw.log");
    let Ok(meta) = std::fs::metadata(&active_log) else {
        return Ok(false);
    };
    if !meta.is_file() || meta.len() < min_bytes {
        return Ok(false);
    }

    let staging_dir = rotate_staging_dir_for(debug_dir);
    std::fs::create_dir_all(&staging_dir)
        .map_err(|e| format!("创建日志轮转临时目录失败 [{}]: {}", staging_dir.display(), e))?;

    // 1. 切换到临时目录，促使 ObsycFramework 释放 `debug/obsycfw.log` 的文件句柄
    if let Err(err) = set_log_dir(&staging_dir) {
        let _ = std::fs::remove_dir_all(&staging_dir);
        return Err(err);
    }

    // 2. 重命名已解锁的旧 `obsycfw.log` 为 `obsycfw.bak.<时间戳>.log`
    let backup_path = next_rotated_backup_path(debug_dir);
    let rename_result = std::fs::rename(&active_log, &backup_path);

    // 3. 无论重命名是否成功，必须切回 `debug_dir`，让框架打开全新的 `debug/obsycfw.log`
    let restore_result = set_log_dir(debug_dir);

    // 4. 仅在确认已切回 `debug_dir` 后再迁回产物并删除临时目录，避免恢复失败时删掉仍在写入的目录
    restore_result?;
    rescue_non_obsycfw_entries(&staging_dir, debug_dir);
    let mut ignored = CleanupStats::default();
    remove_dir_tree_counted(&staging_dir, &mut ignored);

    match rename_result {
        Ok(()) => Ok(true),
        Err(err) => {
            log::debug!(
                "轮转活跃 obsycfw.log 重命名失败 [{} -> {}]: {}",
                active_log.display(),
                backup_path.display(),
                err
            );
            Ok(false)
        }
    }
}

/// 在不重启进程的前提下轮转活跃 `debug_dir/obsycfw.log`。
///
/// - Unix（macOS/Linux）：POSIX 允许直接重命名打开中的文件，先原地重命名为
///   `obsycfw.bak.<时间戳>.log`，再调用一次 `set_log_dir(debug_dir)` 让框架关闭旧 fd 并打开新文件；
///   全程不创建/删除 `.rotate_staging` 子目录，彻底避免与 ObsycFramework 后台日志清理线程竞态。
/// - Windows：通过同级 `.rotate_staging` 临时目录释放文件句柄后再重命名并切回 `debug_dir`。
pub fn rotate_obsycfw_log_in_dir<F>(
    debug_dir: &Path,
    min_bytes: u64,
    #[cfg_attr(not(unix), allow(unused_mut))] mut set_log_dir: F,
) -> Result<bool, String>
where
    F: FnMut(&Path) -> Result<(), String>,
{
    #[cfg(unix)]
    {
        let active_log = debug_dir.join("obsycfw.log");
        let Ok(meta) = std::fs::metadata(&active_log) else {
            return Ok(false);
        };
        if !meta.is_file() || meta.len() < min_bytes {
            return Ok(false);
        }

        let backup_path = next_rotated_backup_path(debug_dir);
        if let Err(err) = std::fs::rename(&active_log, &backup_path) {
            log::debug!(
                "轮转活跃 obsycfw.log 重命名失败 [{} -> {}]: {}",
                active_log.display(),
                backup_path.display(),
                err
            );
            return Ok(false);
        }

        set_log_dir(debug_dir)?;
        Ok(true)
    }

    #[cfg(not(unix))]
    {
        rotate_obsycfw_log_via_staging(debug_dir, min_bytes, set_log_dir)
    }
}

/// 当 ObsycFramework 动态库已加载且主进程 `debug/obsycfw.log` 达到 `min_bytes` 时安全轮转之。
pub fn rotate_active_obsycfw_log_if_oversized(
    state: &ObsycState,
    debug_dir: &Path,
    min_bytes: u64,
) -> bool {
    if state.library.ensure_loaded().is_err() {
        return false;
    }
    let lock = ACTIVE_LOG_ROTATE_LOCK.get_or_init(|| Mutex::new(()));
    let Ok(_guard) = lock.lock() else {
        return false;
    };

    match rotate_obsycfw_log_in_dir(debug_dir, min_bytes, obsyc_obsyc::configure_logging) {
        Ok(rotated) => {
            if rotated {
                log::info!("已自动轮转超大的活跃 ObsycFramework 日志 [{}]", debug_dir.display());
            }
            rotated
        }
        Err(err) => {
            log::warn!("轮转活跃 ObsycFramework 日志失败: {}", err);
            false
        }
    }
}

fn read_unix_timestamp(path: &Path) -> Option<u64> {
    std::fs::read_to_string(path)
        .ok()?
        .trim()
        .parse::<u64>()
        .ok()
}

fn write_unix_timestamp(path: &Path, now: SystemTime) {
    let secs = now
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let _ = std::fs::write(path, secs.to_string());
}

fn webview_cache_bytes_in(webview_dir: &Path) -> u64 {
    if !webview_dir.is_dir() || is_symlink(webview_dir) {
        return 0;
    }
    let mut total = 0_u64;
    for rel in WEBVIEW_REBUILDABLE_CACHE_DIRS {
        total = total.saturating_add(dir_size_bytes(&webview_dir.join(rel)));
    }
    total = total.saturating_add(dir_size_bytes(
        &webview_dir.join(WEBVIEW_CRASHPAD_REPORTS_REL),
    ));
    total
}

fn prune_crashpad_reports(reports_dir: &Path, force_all: bool, now: SystemTime, stats: &mut CleanupStats) {
    if !reports_dir.is_dir() || is_symlink(reports_dir) {
        return;
    }
    if force_all {
        clear_dir_contents_counted(reports_dir, stats);
        return;
    }
    let mut files = Vec::new();
    collect_files_recursive(reports_dir, &[], &mut files);
    let age_cutoff = now
        .checked_sub(Duration::from_secs(CRASHPAD_MAX_AGE_SECS))
        .unwrap_or(UNIX_EPOCH);

    let mut remaining = Vec::new();
    for file in files {
        if file.modified < age_cutoff {
            remove_file_counted(&file.path, file.size, stats);
        } else {
            remaining.push(file);
        }
    }

    let mut total: u64 = remaining.iter().map(|f| f.size).sum();
    if total > CRASHPAD_MAX_BYTES {
        remaining.sort_by_key(|f| f.modified);
        for file in remaining {
            if total <= CRASHPAD_MAX_BYTES {
                break;
            }
            remove_file_counted(&file.path, file.size, stats);
            total = total.saturating_sub(file.size);
        }
    }
}

/// 清理单个 WebView2 数据目录内的白名单缓存子目录。
/// 调用者必须确保对应 WebView2 进程当前未占用该目录（例如窗口创建之前）。
pub fn prune_webview_cache_dir(
    webview_dir: &Path,
    threshold_bytes: u64,
    interval_expired: bool,
    force: bool,
    now: SystemTime,
) -> CleanupStats {
    let mut stats = CleanupStats::default();
    if !webview_dir.is_dir() || is_symlink(webview_dir) {
        return stats;
    }

    let reports_dir = webview_dir.join(WEBVIEW_CRASHPAD_REPORTS_REL);
    prune_crashpad_reports(&reports_dir, force, now, &mut stats);

    let cache_size = webview_cache_bytes_in(webview_dir);
    let should_prune = force || cache_size > threshold_bytes || (interval_expired && cache_size > 0);
    if !should_prune {
        return stats;
    }

    for rel in WEBVIEW_REBUILDABLE_CACHE_DIRS {
        let target = webview_dir.join(rel);
        if target.is_dir() && !is_symlink(&target) {
            clear_dir_contents_counted(&target, &mut stats);
        }
    }

    stats
}

/// 启动前（创建 WebView2 窗口前）同步执行的快速缓存清理。
/// 此时主窗口 WebView2 与美鸭梨登录窗口均未打开，不会遇到文件占用锁。
pub fn run_pre_window_cleanup(data_dir: &Path) -> CleanupStats {
    run_pre_window_cleanup_at(data_dir, SystemTime::now())
}

pub fn run_pre_window_cleanup_at(data_dir: &Path, now: SystemTime) -> CleanupStats {
    let cache_dir = data_dir.join(CACHE_DIR);
    let main_webview_dir = main_webview_dir(&cache_dir);
    prune_startup_webview_cache(&cache_dir, &main_webview_dir, now)
}

fn prune_startup_webview_cache(
    cache_dir: &Path,
    main_webview_dir: &Path,
    now: SystemTime,
) -> CleanupStats {
    let mut total = CleanupStats::default();
    let marker_dir = main_webview_dir.parent().unwrap_or(cache_dir);
    if !marker_dir.is_dir() || is_symlink(marker_dir) {
        return total;
    }

    let purge_marker = marker_dir.join(WEBVIEW_PURGE_NEXT_LAUNCH_MARKER);
    let force_purge = purge_marker.is_file();

    let last_marker = marker_dir.join(WEBVIEW_LAST_CLEANUP_MARKER);
    let now_secs = now
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let last_secs = read_unix_timestamp(&last_marker);

    let interval_expired = match last_secs {
        Some(ts) => now_secs.saturating_sub(ts) >= WEBVIEW_AUTO_PRUNE_INTERVAL_SECS,
        None => {
            // 首次引入清理标记时，如果已有 webview_data 且距创建/修改超过 7 天也视为到期
            main_webview_dir
                .metadata()
                .and_then(|m| m.modified())
                .ok()
                .and_then(|m| now.duration_since(m).ok())
                .is_some_and(|age| age.as_secs() >= WEBVIEW_AUTO_PRUNE_INTERVAL_SECS)
        }
    };

    let main_stats = prune_webview_cache_dir(
        main_webview_dir,
        WEBVIEW_AUTO_PRUNE_THRESHOLD_BYTES,
        interval_expired,
        force_purge,
        now,
    );
    total.deleted_files = total.deleted_files.saturating_add(main_stats.deleted_files);
    total.freed_bytes = total.freed_bytes.saturating_add(main_stats.freed_bytes);

    if marker_dir == cache_dir {
        let pearpal_stats = prune_webview_cache_dir(
            &cache_dir.join(PEARPAL_WEBVIEW_SUBDIR),
            PEARPAL_WEBVIEW_PRUNE_THRESHOLD_BYTES,
            interval_expired,
            force_purge,
            now,
        );
        total.deleted_files = total
            .deleted_files
            .saturating_add(pearpal_stats.deleted_files);
        total.freed_bytes = total.freed_bytes.saturating_add(pearpal_stats.freed_bytes);
    }

    if force_purge {
        let _ = std::fs::remove_file(&purge_marker);
    }
    if force_purge || interval_expired || total.deleted_files > 0 || last_secs.is_none() {
        write_unix_timestamp(&last_marker, now);
    }

    total
}

/// 按容量上限从旧到新裁剪指定文件集合。
///
/// 第一轮严格遵守 `grace_secs` 近期保护期；
/// 若开启 `allow_rotated_backup_override` 且第一轮结束后仍超过容量上限，
/// 则在第二轮中按从旧到新清理已轮转的 `obsycfw.bak.*.log`（已不再被写入，避免重启后 10 分钟内或连续轮转时突破预算）。
fn trim_files_to_budget(
    mut files: Vec<FileEntry>,
    max_bytes: u64,
    exclude_file_name: Option<&str>,
    grace_secs: u64,
    allow_rotated_backup_override: bool,
    now: SystemTime,
    stats: &mut CleanupStats,
) {
    let mut total_bytes: u64 = files.iter().map(|f| f.size).sum();
    if total_bytes <= max_bytes {
        return;
    }
    files.sort_by_key(|f| f.modified);
    let mut deferred_rotated_backups = Vec::new();
    for file in files {
        if total_bytes <= max_bytes {
            break;
        }
        if matches_excluded_name(&file.path, exclude_file_name) {
            continue;
        }
        if is_within_grace(file.modified, now, grace_secs) {
            if allow_rotated_backup_override && is_rotated_obsycfw_backup(&file.path) {
                deferred_rotated_backups.push(file);
            }
            continue;
        }
        let before = stats.deleted_files;
        remove_file_counted(&file.path, file.size, stats);
        if stats.deleted_files > before {
            total_bytes = total_bytes.saturating_sub(file.size);
        }
    }

    if allow_rotated_backup_override && total_bytes > max_bytes {
        for file in deferred_rotated_backups {
            if total_bytes <= max_bytes {
                break;
            }
            let before = stats.deleted_files;
            remove_file_counted(&file.path, file.size, stats);
            if stats.deleted_files > before {
                total_bytes = total_bytes.saturating_sub(file.size);
            }
        }
    }
}

/// 按导出项（顶层子目录或文件）从旧到新裁剪 `debug_exports/`，至少保留最新 `min_keep_entries` 份导出。
fn trim_debug_exports_to_budget(
    exports_dir: &Path,
    max_bytes: u64,
    min_keep_entries: usize,
    now: SystemTime,
    stats: &mut CleanupStats,
) {
    if !exports_dir.is_dir() || is_symlink(exports_dir) {
        return;
    }
    let Ok(entries) = std::fs::read_dir(exports_dir) else {
        return;
    };

    let mut bundles: Vec<(SystemTime, u64, PathBuf)> = Vec::new();
    for entry in entries.flatten() {
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_symlink() {
            continue;
        }
        let path = entry.path();
        if ft.is_dir() {
            let mut inner = Vec::new();
            collect_files_recursive(&path, &[], &mut inner);
            let size: u64 = inner.iter().map(|f| f.size).sum();
            let newest = inner
                .iter()
                .map(|f| f.modified)
                .max()
                .or_else(|| entry.metadata().and_then(|m| m.modified()).ok())
                .unwrap_or(UNIX_EPOCH);
            bundles.push((newest, size, path));
        } else if ft.is_file() {
            let Ok(meta) = entry.metadata() else {
                continue;
            };
            let newest = meta.modified().unwrap_or(UNIX_EPOCH);
            bundles.push((newest, meta.len(), path));
        }
    }

    let mut total_bytes: u64 = bundles.iter().map(|(_, size, _)| *size).sum();
    if total_bytes <= max_bytes {
        return;
    }

    bundles.sort_by_key(|(newest, _, _)| *newest);
    let mut remaining = bundles.len();
    for (newest, size, path) in bundles {
        if total_bytes <= max_bytes || remaining <= min_keep_entries {
            break;
        }
        if is_within_grace(newest, now, RECENT_FILE_GRACE_SECS) {
            continue;
        }
        let before_bytes = stats.freed_bytes;
        remove_dir_tree_counted(&path, stats);
        let freed = stats.freed_bytes.saturating_sub(before_bytes);
        if !path.exists() {
            total_bytes = total_bytes.saturating_sub(size.max(freed));
            remaining = remaining.saturating_sub(1);
        } else {
            total_bytes = total_bytes.saturating_sub(freed);
        }
    }
}

/// 按文件 stem 将 `on_error/` 分组裁剪，保证同一次失败的 `.jpg` 与 `.json` 同生共死，
/// 且至少保留最近 `min_keep_groups` 组现场。
fn trim_on_error_groups_to_budget(
    on_error_dir: &Path,
    max_bytes: u64,
    min_keep_groups: usize,
    now: SystemTime,
    stats: &mut CleanupStats,
) {
    let mut files = Vec::new();
    collect_files_recursive(on_error_dir, &[], &mut files);
    let mut total_bytes: u64 = files.iter().map(|f| f.size).sum();
    if total_bytes <= max_bytes {
        return;
    }

    let mut groups: BTreeMap<String, Vec<FileEntry>> = BTreeMap::new();
    for file in files {
        let key = file
            .path
            .file_stem()
            .and_then(|s| s.to_str())
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| file.path.to_string_lossy().to_string());
        groups.entry(key).or_default().push(file);
    }

    let mut ordered_groups: Vec<(SystemTime, Vec<FileEntry>)> = groups
        .into_values()
        .map(|items| {
            let newest = items
                .iter()
                .map(|f| f.modified)
                .max()
                .unwrap_or(UNIX_EPOCH);
            (newest, items)
        })
        .collect();

    ordered_groups.sort_by_key(|(newest, _)| *newest);

    let mut remaining_groups = ordered_groups.len();
    for (newest, items) in ordered_groups {
        if total_bytes <= max_bytes || remaining_groups <= min_keep_groups {
            break;
        }
        if is_within_grace(newest, now, RECENT_FILE_GRACE_SECS) {
            continue;
        }
        let mut group_freed = 0_u64;
        let mut all_removed = true;
        for file in items {
            let before = stats.deleted_files;
            remove_file_counted(&file.path, file.size, stats);
            if stats.deleted_files > before {
                group_freed = group_freed.saturating_add(file.size);
            } else {
                all_removed = false;
            }
        }
        total_bytes = total_bytes.saturating_sub(group_freed);
        if all_removed {
            remaining_groups = remaining_groups.saturating_sub(1);
        }
    }
}

/// 仅执行分区容量上限兜底与空目录回收（不按天删除），供空闲时高频触发以防止单日日志暴涨。
pub fn enforce_log_size_budgets_at(
    data_dir: &Path,
    exclude_file_name: Option<&str>,
    now: SystemTime,
) -> CleanupStats {
    enforce_log_size_budgets_with_options(data_dir, exclude_file_name, now, true)
}

pub(crate) fn enforce_log_size_budgets_with_options(
    data_dir: &Path,
    exclude_file_name: Option<&str>,
    now: SystemTime,
    prune_debug_empty_subdirs: bool,
) -> CleanupStats {
    let _guard = lock_log_cleanup();
    enforce_log_size_budgets_unlocked(
        data_dir,
        exclude_file_name,
        now,
        prune_debug_empty_subdirs,
    )
}

fn enforce_log_size_budgets_unlocked(
    data_dir: &Path,
    exclude_file_name: Option<&str>,
    now: SystemTime,
    prune_debug_empty_subdirs: bool,
) -> CleanupStats {
    let mut stats = CleanupStats::default();
    let debug_dir = data_dir.join(DEBUG_DIR);
    let logs_dir = data_dir.join(LOGS_DIR);
    let exports_dir = data_dir.join(DEBUG_EXPORTS_DIR);

    let vision_dir = debug_dir.join("vision");
    let mut vision_files = Vec::new();
    collect_files_recursive(&vision_dir, &[], &mut vision_files);
    trim_files_to_budget(
        vision_files,
        VISION_MAX_BYTES,
        exclude_file_name,
        VISION_RECENT_GRACE_SECS,
        false,
        now,
        &mut stats,
    );

    let on_error_dir = debug_dir.join("on_error");
    trim_on_error_groups_to_budget(
        &on_error_dir,
        ON_ERROR_MAX_BYTES,
        ON_ERROR_MIN_KEEP_GROUPS,
        now,
        &mut stats,
    );

    let mut other_log_files = Vec::new();
    collect_files_recursive(&debug_dir, &["vision", "on_error"], &mut other_log_files);
    collect_files_recursive(&logs_dir, &[], &mut other_log_files);
    trim_files_to_budget(
        other_log_files,
        OTHER_LOGS_MAX_BYTES,
        exclude_file_name,
        RECENT_FILE_GRACE_SECS,
        true,
        now,
        &mut stats,
    );

    trim_debug_exports_to_budget(
        &exports_dir,
        DEBUG_EXPORTS_MAX_BYTES,
        DEBUG_EXPORTS_MIN_KEEP_ENTRIES,
        now,
        &mut stats,
    );

    // 若本轮刚刚调用过 `configure_logging(debug_dir)`，跳过 `debug/` 空目录删除，
    // 避免与 ObsycFramework 后台 detached `remove_old_files(debug_dir)` 线程的
    // `recursive_directory_iterator::operator++()` 发生竞态触发 SIGABRT。
    if prune_debug_empty_subdirs {
        remove_empty_subdirs(&debug_dir);
    }
    for root in [&logs_dir, &exports_dir] {
        remove_empty_subdirs(root);
    }

    stats
}

/// 按时间保留策略 + 分区容量上限清理日志与调试产物。
///
/// - `retention_days == 0`：跳过按天删除，仅执行分区容量上限兜底；
/// - `retention_days` 为 `7 | 14 | 30 | 90`：先删超期文件，再执行分区容量上限兜底。
#[cfg(test)]
fn cleanup_logs_with_policy_at(
    data_dir: &Path,
    retention_days: u32,
    exclude_file_name: Option<&str>,
    now: SystemTime,
) -> CleanupStats {
    cleanup_logs_with_policy_with_options(data_dir, retention_days, exclude_file_name, now, true)
}

pub(crate) fn cleanup_logs_with_policy_with_options(
    data_dir: &Path,
    retention_days: u32,
    exclude_file_name: Option<&str>,
    now: SystemTime,
    prune_debug_empty_subdirs: bool,
) -> CleanupStats {
    let _guard = lock_log_cleanup();
    let mut stats = CleanupStats::default();
    let debug_dir = data_dir.join(DEBUG_DIR);
    let logs_dir = data_dir.join(LOGS_DIR);
    let exports_dir = data_dir.join(DEBUG_EXPORTS_DIR);

    // 1. 按天过期清理（仅 retention_days > 0）
    if retention_days > 0 {
        let cutoff = now
            .checked_sub(Duration::from_secs(u64::from(retention_days) * 86_400))
            .unwrap_or(UNIX_EPOCH);
        for root in [&debug_dir, &logs_dir, &exports_dir] {
            let mut files = Vec::new();
            collect_files_recursive(root, &[], &mut files);
            for file in files {
                if matches_excluded_name(&file.path, exclude_file_name) {
                    continue;
                }
                if is_within_grace(file.modified, now, RECENT_FILE_GRACE_SECS) {
                    continue;
                }
                if file.modified < cutoff {
                    remove_file_counted(&file.path, file.size, &mut stats);
                }
            }
        }
    }

    // 2. 分区容量上限兜底 + 回收空子目录（始终执行）
    let budget_stats = enforce_log_size_budgets_unlocked(
        data_dir,
        exclude_file_name,
        now,
        prune_debug_empty_subdirs,
    );
    stats.deleted_files = stats
        .deleted_files
        .saturating_add(budget_stats.deleted_files);
    stats.freed_bytes = stats.freed_bytes.saturating_add(budget_stats.freed_bytes);

    stats
}

fn is_archive_filename(name_lower: &str) -> bool {
    name_lower.ends_with(".zip")
        || name_lower.ends_with(".tar.gz")
        || name_lower.ends_with(".tgz")
}

fn is_vcredist_filename(name_lower: &str) -> bool {
    name_lower.starts_with("vc_redist") && name_lower.ends_with(".exe")
}

fn normalize_for_compare(path: &Path) -> PathBuf {
    std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

fn paths_match(a: &Path, b: &Path) -> bool {
    let na = normalize_for_compare(a);
    let nb = normalize_for_compare(b);
    #[cfg(windows)]
    {
        na.to_string_lossy()
            .eq_ignore_ascii_case(&nb.to_string_lossy())
    }
    #[cfg(not(windows))]
    {
        na == nb
    }
}

/// 清理 `cache/etag-index.json` 中过期（或手动触发时的全部）条目及其对应文本文件。
fn prune_etag_cache(cache_dir: &Path, force_manual: bool, now: SystemTime, stats: &mut CleanupStats) {
    let index_path = cache_dir.join(ETAG_INDEX_FILE);
    if !index_path.is_file() || is_symlink(&index_path) {
        return;
    }
    let Ok(content) = std::fs::read_to_string(&index_path) else {
        return;
    };
    let Ok(mut root) = serde_json::from_str::<serde_json::Value>(&content) else {
        return;
    };
    let Some(entries) = root.get_mut("entries").and_then(|v| v.as_object_mut()) else {
        return;
    };

    let now_ms = now
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64;
    let max_age_ms = STALE_ETAG_CACHE_AGE_SECS * 1000;

    let mut keys_to_remove = Vec::new();
    let mut files_to_remove = HashSet::new();

    for (url, entry) in entries.iter() {
        let ts = entry.get("timestamp").and_then(|v| v.as_u64()).unwrap_or(0);
        let expired = force_manual || now_ms.saturating_sub(ts) >= max_age_ms;
        if expired {
            keys_to_remove.push(url.clone());
            if let Some(filename) = entry.get("filename").and_then(|v| v.as_str()) {
                // 仅允许单层文件名，避免路径穿越
                if !filename.contains('/') && !filename.contains('\\') && !filename.contains("..") {
                    files_to_remove.insert(filename.to_string());
                }
            }
        }
    }

    if keys_to_remove.is_empty() {
        return;
    }

    for key in &keys_to_remove {
        entries.remove(key);
    }
    for filename in files_to_remove {
        let target = cache_dir.join(filename);
        if target.is_file() {
            let size = std::fs::metadata(&target).map(|m| m.len()).unwrap_or(0);
            remove_file_counted(&target, size, stats);
        }
    }

    if let Ok(serialized) = serde_json::to_string_pretty(&root) {
        let _ = std::fs::write(&index_path, serialized);
    }
}

/// 清理 `cache/` 中的孤立下载包、临时文件、过期 ETag 缓存与 `old/`、`update_extract/`。
///
/// - 绝不触碰 `config_backup/`、`webview2_runtime/`、`webview_data/` 内的用户状态；
/// - `pending_update_path` 若提供，对应更新压缩包始终保留；
/// - `force_manual == true` 时会额外写入“下次启动强制清理 WebView2 缓存”的预约标记。
pub fn cleanup_cache_artifacts_at(
    data_dir: &Path,
    pending_update_path: Option<&Path>,
    force_manual: bool,
    pearpal_window_open: bool,
    now: SystemTime,
) -> CacheCleanupResult {
    let mut stats = CleanupStats::default();
    let cache_dir = data_dir.join(CACHE_DIR);
    let main_webview_dir = main_webview_dir(&cache_dir);
    let marker_dir = main_webview_dir.parent().unwrap_or(&cache_dir);
    let webview_cleanup_scheduled = if force_manual
        && marker_dir.is_dir()
        && !is_symlink(marker_dir)
        && webview_cache_bytes_in(&main_webview_dir) > 0
    {
        let marker = marker_dir.join(WEBVIEW_PURGE_NEXT_LAUNCH_MARKER);
        write_unix_timestamp(&marker, now);
        marker.is_file()
    } else {
        false
    };
    if !cache_dir.is_dir() || is_symlink(&cache_dir) {
        return CacheCleanupResult {
            webview_cleanup_scheduled,
            ..Default::default()
        };
    }

    // 1. 兜底清理 cache/old/
    let old_dir = cache_dir.join("old");
    if old_dir.is_dir() && !is_symlink(&old_dir) {
        remove_dir_tree_counted(&old_dir, &mut stats);
    }

    // 2. 清理残留的 cache/update_extract/
    let extract_dir = cache_dir.join("update_extract");
    if extract_dir.is_dir() && !is_symlink(&extract_dir) {
        let stale = force_manual
            || extract_dir
                .metadata()
                .and_then(|m| m.modified())
                .ok()
                .and_then(|m| now.duration_since(m).ok())
                .is_some_and(|age| age.as_secs() >= STALE_DOWNLOAD_AGE_SECS);
        if stale {
            remove_dir_tree_counted(&extract_dir, &mut stats);
        }
    }

    // 3. 扫描 cache/ 根目录下的孤立下载文件与安装包
    if let Ok(entries) = std::fs::read_dir(&cache_dir) {
        for entry in entries.flatten() {
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if ft.is_symlink() || !ft.is_file() {
                continue;
            }
            let path = entry.path();
            if let Some(pending) = pending_update_path {
                if paths_match(&path, pending) {
                    continue;
                }
            }
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            let name_lower = name.to_ascii_lowercase();
            let Ok(meta) = entry.metadata() else {
                continue;
            };
            let age_secs = meta
                .modified()
                .ok()
                .and_then(|m| now.duration_since(m).ok())
                .map(|d| d.as_secs())
                .unwrap_or(0);

            let should_delete = if name_lower.ends_with(".downloading")
                || is_archive_filename(&name_lower)
            {
                force_manual || age_secs >= STALE_DOWNLOAD_AGE_SECS
            } else if is_vcredist_filename(&name_lower) {
                force_manual || age_secs >= STALE_VCREDIST_AGE_SECS
            } else {
                false
            };

            if should_delete {
                remove_file_counted(&path, meta.len(), &mut stats);
            }
        }
    }

    // 4. ETag 文本缓存裁剪
    prune_etag_cache(&cache_dir, force_manual, now, &mut stats);

    // 5. 若美鸭梨登录窗口未打开，清理其浏览器缓存
    if !pearpal_window_open {
        let pearpal_stats = prune_webview_cache_dir(
            &cache_dir.join(PEARPAL_WEBVIEW_SUBDIR),
            PEARPAL_WEBVIEW_PRUNE_THRESHOLD_BYTES,
            false,
            force_manual,
            now,
        );
        stats.deleted_files = stats
            .deleted_files
            .saturating_add(pearpal_stats.deleted_files);
        stats.freed_bytes = stats.freed_bytes.saturating_add(pearpal_stats.freed_bytes);
    }

    CacheCleanupResult {
        deleted_files: stats.deleted_files,
        freed_bytes: stats.freed_bytes,
        webview_cleanup_scheduled,
    }
}

fn cache_artifacts_bytes(cache_dir: &Path, pending_update_path: Option<&Path>) -> u64 {
    if !cache_dir.is_dir() || is_symlink(cache_dir) {
        return 0;
    }
    let mut total = 0_u64;
    total = total.saturating_add(dir_size_bytes(&cache_dir.join("old")));
    total = total.saturating_add(dir_size_bytes(&cache_dir.join("update_extract")));

    // ETag 缓存记录文件大小
    let index_path = cache_dir.join(ETAG_INDEX_FILE);
    if let Ok(content) = std::fs::read_to_string(&index_path) {
        if let Ok(root) = serde_json::from_str::<serde_json::Value>(&content) {
            if let Some(entries) = root.get("entries").and_then(|v| v.as_object()) {
                for entry in entries.values() {
                    if let Some(filename) = entry.get("filename").and_then(|v| v.as_str()) {
                        if !filename.contains('/')
                            && !filename.contains('\\')
                            && !filename.contains("..")
                        {
                            total = total.saturating_add(dir_size_bytes(&cache_dir.join(filename)));
                        }
                    }
                }
            }
        }
    }

    if let Ok(entries) = std::fs::read_dir(cache_dir) {
        for entry in entries.flatten() {
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if ft.is_symlink() || !ft.is_file() {
                continue;
            }
            let path = entry.path();
            if let Some(pending) = pending_update_path {
                if paths_match(&path, pending) {
                    continue;
                }
            }
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            let name_lower = name.to_ascii_lowercase();
            if name_lower.ends_with(".downloading")
                || is_archive_filename(&name_lower)
                || is_vcredist_filename(&name_lower)
            {
                total = total.saturating_add(entry.metadata().map(|m| m.len()).unwrap_or(0));
            }
        }
    }

    total
}

fn is_local_webview2_runtime_in_use(data_dir: &Path) -> bool {
    let Ok(folder) = std::env::var("WEBVIEW2_BROWSER_EXECUTABLE_FOLDER") else {
        return false;
    };
    if folder.trim().is_empty() {
        return false;
    }
    let runtime_dir = data_dir.join(CACHE_DIR).join(WEBVIEW_RUNTIME_SUBDIR);
    paths_match(Path::new(&folder), &runtime_dir)
}

pub fn compute_storage_usage(
    data_dir: &Path,
    pending_update_path: Option<&Path>,
) -> StorageUsageReport {
    let debug_dir = data_dir.join(DEBUG_DIR);
    let logs_dir = data_dir.join(LOGS_DIR);
    let exports_dir = data_dir.join(DEBUG_EXPORTS_DIR);
    let cache_dir = data_dir.join(CACHE_DIR);

    let vision_bytes = dir_size_bytes(&debug_dir.join("vision"));
    let on_error_bytes = dir_size_bytes(&debug_dir.join("on_error"));
    let logs_bytes = dir_size_bytes(&debug_dir)
        .saturating_add(dir_size_bytes(&data_dir.join("debug-island-errors")))
        .saturating_add(dir_size_bytes(&logs_dir))
        .saturating_add(dir_size_bytes(&exports_dir));

    let main_webview_dir = main_webview_dir(&cache_dir);
    let pearpal_webview_dir = cache_dir.join(PEARPAL_WEBVIEW_SUBDIR);
    let webview_total_bytes = dir_size_bytes(&main_webview_dir)
        .saturating_add(dir_size_bytes(&pearpal_webview_dir));
    let webview_cache_bytes = webview_cache_bytes_in(&main_webview_dir)
        .saturating_add(webview_cache_bytes_in(&pearpal_webview_dir));
    let artifacts_bytes = cache_artifacts_bytes(&cache_dir, pending_update_path);
    let cache_bytes = webview_cache_bytes.saturating_add(artifacts_bytes);

    let webview_runtime_bytes = dir_size_bytes(&cache_dir.join(WEBVIEW_RUNTIME_SUBDIR));
    let webview_runtime_in_use = is_local_webview2_runtime_in_use(data_dir);
    let webview_cleanup_scheduled = main_webview_dir
        .parent()
        .unwrap_or(&cache_dir)
        .join(WEBVIEW_PURGE_NEXT_LAUNCH_MARKER)
        .is_file();

    StorageUsageReport {
        logs_bytes,
        vision_bytes,
        on_error_bytes,
        cache_bytes,
        webview_total_bytes,
        webview_cache_bytes,
        webview_runtime_bytes,
        webview_runtime_in_use,
        webview_cleanup_scheduled,
    }
}

/// 仅按分区容量上限裁剪超标日志与调试产物（无 Tauri 依赖，不受按天保留策略影响）。
pub async fn trim_log_budgets(
    state: Arc<ObsycState>,
    exclude_file_name: Option<String>,
) -> Result<CleanupStats, String> {
    let data_dir = get_app_data_dir()?;
    tokio::task::spawn_blocking(move || {
        let debug_dir = data_dir.join(DEBUG_DIR);
        let rotated = rotate_active_obsycfw_log_if_oversized(
            &state,
            &debug_dir,
            ACTIVE_OBSYCFW_LOG_ROTATE_BYTES,
        );
        enforce_log_size_budgets_with_options(
            &data_dir,
            exclude_file_name.as_deref(),
            SystemTime::now(),
            !rotated,
        )
    })
    .await
    .map_err(|e| e.to_string())
}

/// 查询当前本地日志与缓存空间占用统计（无 Tauri 依赖）。
pub async fn get_storage_usage(
    pending_update_path: Option<String>,
) -> Result<StorageUsageReport, String> {
    let data_dir = get_app_data_dir()?;
    tokio::task::spawn_blocking(move || {
        let pending = pending_update_path
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from);
        compute_storage_usage(&data_dir, pending.as_deref())
    })
    .await
    .map_err(|e| e.to_string())
}

/// 清理 `cache/` 目录中的孤立下载文件与可重建缓存（无 Tauri 依赖）。
pub async fn cleanup_cache_artifacts(
    pending_update_path: Option<String>,
    force_manual: Option<bool>,
    pearpal_window_open: bool,
) -> Result<CacheCleanupResult, String> {
    let data_dir = get_app_data_dir()?;
    let manual = force_manual.unwrap_or(false);

    tokio::task::spawn_blocking(move || {
        let pending = pending_update_path
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from);
        cleanup_cache_artifacts_at(
            &data_dir,
            pending.as_deref(),
            manual,
            pearpal_window_open,
            SystemTime::now(),
        )
    })
    .await
    .map_err(|e| e.to_string())
}

/// 手动删除当前未使用的独立 WebView2 运行时目录（无 Tauri 依赖）。
pub async fn clear_unused_webview2_runtime(confirmed: bool) -> Result<CleanupStats, String> {
    if !confirmed {
        return Err("请在设置中确认删除未使用的 WebView2 运行时".to_string());
    }
    let data_dir = get_app_data_dir()?;
    if is_local_webview2_runtime_in_use(&data_dir) {
        return Err("当前正在使用该 WebView2 运行时，无法删除".to_string());
    }
    tokio::task::spawn_blocking(move || {
        let runtime_dir = data_dir.join(CACHE_DIR).join(WEBVIEW_RUNTIME_SUBDIR);
        let mut stats = CleanupStats::default();
        remove_dir_tree_counted(&runtime_dir, &mut stats);
        stats
    })
    .await
    .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::{self, File};
    use std::io::Write;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static TEST_COUNTER: AtomicUsize = AtomicUsize::new(0);

    fn temp_root(label: &str) -> PathBuf {
        let n = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "obsyc_storage_cleanup_{}_{}_{}",
            label,
            std::process::id(),
            n
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_sized_file(path: &Path, size: usize, age_secs: u64, now: SystemTime) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        let mut file = File::create(path).unwrap();
        if size > 0 {
            file.write_all(&vec![b'x'; size]).unwrap();
        }
        let mtime = now
            .checked_sub(Duration::from_secs(age_secs))
            .unwrap_or(UNIX_EPOCH);
        file.set_modified(mtime).unwrap();
    }

    #[test]
    fn pre_window_cleanup_only_deletes_whitelist_caches_and_preserves_user_state() {
        let root = temp_root("webview_whitelist");
        let now = SystemTime::now();
        let webview = root.join("cache/webview_data");

        // 可重建缓存目录
        let http_cache = webview.join("EBWebView/Default/Cache/data_0");
        let code_cache = webview.join("EBWebView/Default/Code Cache/js/chunk");
        let gpu_cache = webview.join("EBWebView/Default/GPUCache/index");
        let crash_old = webview.join("EBWebView/Crashpad/reports/old.dmp");
        write_sized_file(&http_cache, 1024, 3600, now);
        write_sized_file(&code_cache, 2048, 3600, now);
        write_sized_file(&gpu_cache, 512, 3600, now);
        write_sized_file(&crash_old, 4096, 10 * 86_400, now);

        // 绝不能删除的用户状态目录
        let local_storage = webview.join("EBWebView/Default/Local Storage/leveldb/000001.ldb");
        let cookies = webview.join("EBWebView/Default/Network/Cookies");
        let prefs = webview.join("EBWebView/Default/Preferences");
        write_sized_file(&local_storage, 256, 30 * 86_400, now);
        write_sized_file(&cookies, 256, 30 * 86_400, now);
        write_sized_file(&prefs, 128, 30 * 86_400, now);

        // 写入强制预约标记，触发启动前清理
        write_unix_timestamp(&root.join("cache").join(WEBVIEW_PURGE_NEXT_LAUNCH_MARKER), now);

        let stats = run_pre_window_cleanup_at(&root, now);
        assert_eq!(stats.deleted_files, 4);
        assert!(!http_cache.exists());
        assert!(!code_cache.exists());
        assert!(!gpu_cache.exists());
        assert!(!crash_old.exists());
        // 用户状态完好无损
        assert!(local_storage.exists());
        assert!(cookies.exists());
        assert!(prefs.exists());
        // 预约标记已被消费，时间戳标记已更新
        assert!(!root.join("cache").join(WEBVIEW_PURGE_NEXT_LAUNCH_MARKER).exists());
        assert!(root.join("cache").join(WEBVIEW_LAST_CLEANUP_MARKER).exists());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn fallback_webview_cleanup_leaves_portable_cache_and_marker_alone() {
        let root = temp_root("webview_fallback");
        let now = SystemTime::now();
        let cache_dir = root.join("cache");
        let fallback_dir = root.join("local");
        let main_webview_dir = fallback_dir.join(WEBVIEW_DATA_SUBDIR);
        let cache_file = "EBWebView/Default/Cache/data_0";
        let fallback_cache = main_webview_dir.join(cache_file);
        let portable_cache = cache_dir.join(WEBVIEW_DATA_SUBDIR).join(cache_file);
        let pearpal_cache = cache_dir.join(PEARPAL_WEBVIEW_SUBDIR).join(cache_file);
        let cookies = main_webview_dir.join("EBWebView/Default/Network/Cookies");
        for path in [&fallback_cache, &portable_cache, &pearpal_cache, &cookies] {
            write_sized_file(path, 1, 0, now);
        }
        let fallback_marker = fallback_dir.join(WEBVIEW_PURGE_NEXT_LAUNCH_MARKER);
        let portable_marker = cache_dir.join(WEBVIEW_PURGE_NEXT_LAUNCH_MARKER);
        write_unix_timestamp(&fallback_marker, now);
        write_unix_timestamp(&portable_marker, now);

        let stats = prune_startup_webview_cache(&cache_dir, &main_webview_dir, now);
        assert_eq!(stats.deleted_files, 1);
        assert!(!fallback_cache.exists());
        assert!(!fallback_marker.exists());
        assert!(cookies.exists());
        assert!(portable_cache.exists());
        assert!(pearpal_cache.exists());
        assert!(portable_marker.exists());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn logs_policy_expires_old_files_respects_grace_and_current_log() {
        let root = temp_root("logs_expiry");
        let now = SystemTime::now();

        let old_log = root.join("debug/2026-01-01-1.log");
        let current_log = root.join("debug/2026-12-07-1.log");
        let recent_error = root.join("debug/on_error/recent.jpg");
        let old_startup = root.join("logs/startup/20260101/report.json");

        write_sized_file(&old_log, 100, 10 * 86_400, now);
        write_sized_file(&current_log, 100, 10 * 86_400, now);
        write_sized_file(&recent_error, 100, 120, now); // 2 分钟前，在 10 分钟保护期内
        write_sized_file(&old_startup, 100, 10 * 86_400, now);

        let stats = cleanup_logs_with_policy_at(&root, 7, Some("2026-12-07-1.log"), now);
        assert_eq!(stats.deleted_files, 2);
        assert!(!old_log.exists());
        assert!(!old_startup.exists());
        // 空子目录被回收，顶层 logs/ 保留
        assert!(!root.join("logs/startup/20260101").exists());
        assert!(root.join("logs").is_dir());
        // 当前日志和近期现场保留
        assert!(current_log.exists());
        assert!(recent_error.exists());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn on_error_budget_keeps_paired_files_and_minimum_group_count() {
        let root = temp_root("on_error_groups");
        let now = SystemTime::now();
        let dir = root.join("debug/on_error");

        // 创建 25 组，每组 .jpg + .json 共 100 字节
        for i in 0..25_u64 {
            let age = (100 - i) * 600; // i=0 最旧，i=24 最新，均超过 10 分钟保护期
            let stem = format!("err_{i:02}");
            write_sized_file(&dir.join(format!("{stem}.jpg")), 80, age, now);
            write_sized_file(&dir.join(format!("{stem}.json")), 20, age, now);
        }

        let mut stats = CleanupStats::default();
        // 预算设为 1000 字节（10 组），但 min_keep_groups = 20，所以应只删最旧的 5 组（10 个文件）
        trim_on_error_groups_to_budget(&dir, 1000, 20, now, &mut stats);
        assert_eq!(stats.deleted_files, 10);
        for i in 0..5 {
            assert!(!dir.join(format!("err_{i:02}.jpg")).exists());
            assert!(!dir.join(format!("err_{i:02}.json")).exists());
        }
        for i in 5..25 {
            assert!(dir.join(format!("err_{i:02}.jpg")).exists());
            assert!(dir.join(format!("err_{i:02}.json")).exists());
        }

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn cache_cleanup_preserves_pending_update_and_config_backup() {
        let root = temp_root("cache_orphans");
        let now = SystemTime::now();
        let cache = root.join("cache");

        let pending_zip = cache.join("Obsyc-v0.1.20.zip");
        let stale_zip = cache.join("Obsyc-v0.1.18.zip");
        let fresh_downloading = cache.join("Obsyc-v0.1.21.zip.downloading");
        let stale_downloading = cache.join("old.zip.downloading");
        let old_vcredist = cache.join("VC_redist.x64.exe");
        let config_backup = cache.join("config_backup/mxu-Obsyc-20261201.json");
        let runtime_file = cache.join("webview2_runtime/msedgewebview2.exe");
        let stale_etag_data = cache.join("abc123_notice");
        let fresh_etag_data = cache.join("def456_notice");

        write_sized_file(&pending_zip, 500, 48 * 3600, now);
        write_sized_file(&stale_zip, 500, 48 * 3600, now);
        write_sized_file(&fresh_downloading, 300, 60, now);
        write_sized_file(&stale_downloading, 300, 48 * 3600, now);
        write_sized_file(&old_vcredist, 400, 10 * 86_400, now);
        write_sized_file(&config_backup, 200, 30 * 86_400, now);
        write_sized_file(&runtime_file, 1000, 30 * 86_400, now);
        write_sized_file(&stale_etag_data, 100, 40 * 86_400, now);
        write_sized_file(&fresh_etag_data, 100, 60, now);

        let now_ms = now.duration_since(UNIX_EPOCH).unwrap().as_millis() as u64;
        let etag_index = serde_json::json!({
            "version": "1.0",
            "entries": {
                "https://example.com/old": {
                    "etag": "\"1\"",
                    "filename": "abc123_notice",
                    "timestamp": now_ms.saturating_sub(40 * 86_400 * 1000)
                },
                "https://example.com/new": {
                    "etag": "\"2\"",
                    "filename": "def456_notice",
                    "timestamp": now_ms.saturating_sub(60 * 1000)
                }
            }
        });
        fs::write(
            cache.join(ETAG_INDEX_FILE),
            serde_json::to_string_pretty(&etag_index).unwrap(),
        )
        .unwrap();

        let res = cleanup_cache_artifacts_at(&root, Some(&pending_zip), false, false, now);
        assert!(res.deleted_files >= 4);
        assert!(!res.webview_cleanup_scheduled);
        // 应被清理的孤立文件
        assert!(!stale_zip.exists());
        assert!(!stale_downloading.exists());
        assert!(!old_vcredist.exists());
        assert!(!stale_etag_data.exists());
        // 应被保护的文件
        assert!(pending_zip.exists());
        assert!(fresh_downloading.exists());
        assert!(config_backup.exists());
        assert!(runtime_file.exists());
        assert!(fresh_etag_data.exists());

        // 验证手动清理会预约下次重启清理 WebView2 缓存，同时仍保护待安装更新包
        write_sized_file(
            &cache.join("webview_data/EBWebView/Default/Cache/f_000001"),
            2048,
            60,
            now,
        );
        let manual = cleanup_cache_artifacts_at(&root, Some(&pending_zip), true, false, now);
        assert!(manual.webview_cleanup_scheduled);
        assert!(pending_zip.exists());
        assert!(!fresh_downloading.exists());
        assert!(!fresh_etag_data.exists());
        assert!(config_backup.exists());
        assert!(runtime_file.exists());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn retention_zero_still_enforces_vision_budget_without_expiring_normal_logs() {
        let root = temp_root("retention_zero_budget");
        let now = SystemTime::now();

        let old_log = root.join("debug/old.log");
        write_sized_file(&old_log, 100, 60 * 86_400, now);

        // 用 trim_files_to_budget 直接验证容量裁剪 + retention=0 保留普通旧日志
        let stats = cleanup_logs_with_policy_at(&root, 0, None, now);
        assert_eq!(stats.deleted_files, 0);
        assert!(old_log.exists());

        let mut vision_files = vec![
            FileEntry {
                path: root.join("debug/vision/a.png"),
                size: 600,
                modified: now - Duration::from_secs(3600),
            },
            FileEntry {
                path: root.join("debug/vision/b.png"),
                size: 600,
                modified: now - Duration::from_secs(1800),
            },
        ];
        for f in &vision_files {
            write_sized_file(&f.path, f.size as usize, 3600, now);
        }
        // 更新 b.png 为更新一点
        write_sized_file(&vision_files[1].path, 600, 1800, now);
        vision_files[0].modified = fs::metadata(&vision_files[0].path).unwrap().modified().unwrap();
        vision_files[1].modified = fs::metadata(&vision_files[1].path).unwrap().modified().unwrap();

        let mut trim_stats = CleanupStats::default();
        trim_files_to_budget(
            vision_files,
            700,
            None,
            VISION_RECENT_GRACE_SECS,
            false,
            now,
            &mut trim_stats,
        );
        assert_eq!(trim_stats.deleted_files, 1);
        assert!(!root.join("debug/vision/a.png").exists());
        assert!(root.join("debug/vision/b.png").exists());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn budget_trim_prunes_agent_and_root_logs_without_age_expiry() {
        let root = temp_root("budget_trim_only");
        let now = SystemTime::now();

        let old_small = root.join("debug/2026-01-01-1.log");
        let agent_old_bak = root.join("debug/agent/obsycfw.bak.1.log");
        let root_old_bak = root.join("debug/obsycfw.bak.1.log");
        let recent_bak = root.join("debug/agent/obsycfw.bak.2.log");

        // 单独调用容量裁剪时，未超预算的 60 天老日志不应被按天过期删除
        write_sized_file(&old_small, 128, 60 * 86_400, now);
        let under = enforce_log_size_budgets_at(&root, None, now);
        assert_eq!(under.deleted_files, 0);
        assert!(old_small.exists());

        // 通过 trim_files_to_budget 验证递归收集到 debug/agent/ 下的备份并按从旧到新裁剪且优先遵守 10 分钟宽限期
        write_sized_file(&agent_old_bak, 600, 3600, now);
        write_sized_file(&root_old_bak, 600, 1800, now);
        write_sized_file(&recent_bak, 600, 120, now);

        let mut other_log_files = Vec::new();
        collect_files_recursive(
            &root.join(DEBUG_DIR),
            &["vision", "on_error", ROTATE_STAGING_DIR_NAME],
            &mut other_log_files,
        );
        let mut stats = CleanupStats::default();
        // 总计 1928 字节；预算 1400 时删掉最旧的 agent_old_bak（600 字节）后剩余 1328 <= 1400，
        // 从而保留当前日志 old_small、较新的 root_old_bak 与 10 分钟保护期内的 recent_bak。
        trim_files_to_budget(
            other_log_files,
            1400,
            Some("2026-01-01-1.log"),
            RECENT_FILE_GRACE_SECS,
            true,
            now,
            &mut stats,
        );

        assert_eq!(stats.deleted_files, 1);
        assert!(old_small.exists());
        assert!(!agent_old_bak.exists());
        assert!(root_old_bak.exists());
        assert!(recent_bak.exists());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn recent_rotated_obsycfw_backups_are_pruned_when_still_over_budget() {
        let root = temp_root("recent_rotated_bak");
        let now = SystemTime::now();

        let active_log = root.join("debug/obsycfw.log");
        let recent_normal = root.join("debug/2026-12-12-1.log");
        let recent_bak_1 = root.join("debug/obsycfw.bak.2026.12.12-00.01.00.000.log");
        let recent_bak_2 = root.join("debug/agent/obsycfw.bak.2026.12.12-00.05.00.000.log");

        // 全部都在 10 分钟保护期内，但总大小超过预算 1000 字节
        write_sized_file(&active_log, 300, 30, now);
        write_sized_file(&recent_normal, 200, 30, now);
        write_sized_file(&recent_bak_1, 600, 240, now);
        write_sized_file(&recent_bak_2, 400, 60, now);

        let mut files = Vec::new();
        collect_files_recursive(&root.join(DEBUG_DIR), &["vision", "on_error"], &mut files);
        let mut stats = CleanupStats::default();
        trim_files_to_budget(
            files,
            1000,
            Some("2026-12-12-1.log"),
            RECENT_FILE_GRACE_SECS,
            true,
            now,
            &mut stats,
        );

        // 删掉最旧的近期轮转备份 recent_bak_1（600B）后剩余 900B <= 1000B；活跃日志与较新备份均保留
        assert_eq!(stats.deleted_files, 1);
        assert!(!recent_bak_1.exists());
        assert!(recent_bak_2.exists());
        assert!(active_log.exists());
        assert!(recent_normal.exists());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn vision_budget_uses_short_grace_window() {
        let root = temp_root("vision_short_grace");
        let now = SystemTime::now();

        let older_img = root.join("debug/vision/old.png");
        let fresh_img = root.join("debug/vision/fresh.png");
        write_sized_file(&older_img, 600, 120, now); // 2 分钟前：大于 60s 保护期
        write_sized_file(&fresh_img, 600, 15, now); // 15 秒前：仍在 60s 保护期内

        let mut files = Vec::new();
        collect_files_recursive(&root.join("debug/vision"), &[], &mut files);
        let mut stats = CleanupStats::default();
        trim_files_to_budget(
            files,
            700,
            None,
            VISION_RECENT_GRACE_SECS,
            false,
            now,
            &mut stats,
        );

        assert_eq!(stats.deleted_files, 1);
        assert!(!older_img.exists());
        assert!(fresh_img.exists());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn debug_exports_budget_keeps_minimum_recent_bundles() {
        let root = temp_root("exports_budget");
        let now = SystemTime::now();
        let exports = root.join(DEBUG_EXPORTS_DIR);

        write_sized_file(&exports.join("exp_1/exp_1.zip"), 600, 7200, now);
        write_sized_file(&exports.join("exp_2/exp_2.zip"), 600, 3600, now);
        write_sized_file(&exports.join("exp_3/exp_3.zip"), 600, 1800, now);

        let mut stats = CleanupStats::default();
        trim_debug_exports_to_budget(&exports, 800, 2, now, &mut stats);

        assert_eq!(stats.deleted_files, 1);
        assert!(!exports.join("exp_1").exists());
        assert!(exports.join("exp_2/exp_2.zip").exists());
        assert!(exports.join("exp_3/exp_3.zip").exists());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn rotate_obsycfw_log_via_staging_places_staging_outside_debug_dir_and_rescues_artifacts() {
        let root = temp_root("rotate_obsycfw_staging");
        let debug_dir = root.join(DEBUG_DIR);
        let active_log = debug_dir.join("obsycfw.log");
        write_sized_file(&active_log, 2048, 0, SystemTime::now());

        let mut calls: Vec<PathBuf> = Vec::new();
        let rotated = rotate_obsycfw_log_via_staging(&debug_dir, 1024, |dir| {
            calls.push(dir.to_path_buf());
            // 模拟框架在新目录打开 obsycfw.log，并极巧在 staging 窗口写入了一张 on_error 截图
            fs::create_dir_all(dir).unwrap();
            fs::write(dir.join("obsycfw.log"), b"new-log").unwrap();
            if dir.ends_with(ROTATE_STAGING_DIR_NAME) {
                let err_dir = dir.join("on_error");
                fs::create_dir_all(&err_dir).unwrap();
                fs::write(err_dir.join("sample.jpg"), b"img").unwrap();
            }
            Ok(())
        })
        .unwrap();

        assert!(rotated);
        assert_eq!(calls.len(), 2);
        assert!(calls[0].ends_with(ROTATE_STAGING_DIR_NAME));
        assert!(
            !calls[0].starts_with(&debug_dir),
            "staging dir must live outside debug_dir to avoid ObsycFramework recursive_directory_iterator SIGABRT"
        );
        assert_eq!(calls[1], debug_dir);
        assert!(!calls[0].exists());
        assert!(!debug_dir.join(ROTATE_STAGING_DIR_NAME).exists());
        assert!(debug_dir.join("on_error/sample.jpg").is_file());
        assert_eq!(fs::read(&active_log).unwrap(), b"new-log");

        let backups: Vec<_> = fs::read_dir(&debug_dir)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .filter(|p| is_rotated_obsycfw_backup(p))
            .collect();
        assert_eq!(backups.len(), 1);
        assert_eq!(fs::metadata(&backups[0]).unwrap().len(), 2048);

        let _ = fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn rotate_obsycfw_log_in_dir_on_unix_rotates_in_place_without_staging_dir() {
        let root = temp_root("rotate_obsycfw_unix");
        let debug_dir = root.join(DEBUG_DIR);
        let active_log = debug_dir.join("obsycfw.log");
        write_sized_file(&active_log, 2048, 0, SystemTime::now());

        let mut calls: Vec<PathBuf> = Vec::new();
        let rotated = rotate_obsycfw_log_in_dir(&debug_dir, 1024, |dir| {
            calls.push(dir.to_path_buf());
            fs::write(dir.join("obsycfw.log"), b"new-log").unwrap();
            Ok(())
        })
        .unwrap();

        assert!(rotated);
        assert_eq!(calls, vec![debug_dir.clone()]);
        assert!(!debug_dir.join(ROTATE_STAGING_DIR_NAME).exists());
        assert!(!root.join(ROTATE_STAGING_DIR_NAME).exists());
        assert_eq!(fs::read(&active_log).unwrap(), b"new-log");

        let backups: Vec<_> = fs::read_dir(&debug_dir)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .filter(|p| is_rotated_obsycfw_backup(p))
            .collect();
        assert_eq!(backups.len(), 1);
        assert_eq!(fs::metadata(&backups[0]).unwrap().len(), 2048);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn enforce_log_size_budgets_defers_debug_empty_subdir_pruning_when_requested() {
        let root = temp_root("defer_debug_empty_subdirs");
        let now = SystemTime::now();
        let empty_debug_subdir = root.join(DEBUG_DIR).join("on_error").join("empty_slot");
        let empty_logs_subdir = root.join(LOGS_DIR).join("empty_logs_slot");
        fs::create_dir_all(&empty_debug_subdir).unwrap();
        fs::create_dir_all(&empty_logs_subdir).unwrap();

        let _ = enforce_log_size_budgets_with_options(&root, None, now, false);
        assert!(empty_debug_subdir.is_dir());
        assert!(!empty_logs_subdir.exists());

        let _ = enforce_log_size_budgets_with_options(&root, None, now, true);
        assert!(!empty_debug_subdir.exists());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn collect_files_recursive_skips_nested_rotate_staging_dirs() {
        let root = temp_root("skip_nested_staging");
        let now = SystemTime::now();
        let debug_dir = root.join(DEBUG_DIR);

        let root_staging = debug_dir.join(ROTATE_STAGING_DIR_NAME).join("obsycfw.log");
        let agent_staging = debug_dir
            .join("agent")
            .join(ROTATE_STAGING_DIR_NAME)
            .join("obsycfw.log");
        let agent_log = debug_dir.join("agent").join("obsycfw.log");
        write_sized_file(&root_staging, 100, 3600, now);
        write_sized_file(&agent_staging, 100, 3600, now);
        write_sized_file(&agent_log, 100, 3600, now);

        let mut files = Vec::new();
        collect_files_recursive(&debug_dir, &["vision", "on_error"], &mut files);
        assert_eq!(files.len(), 1);
        assert_eq!(files[0].path, agent_log);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn rotate_obsycfw_log_via_staging_preserves_staging_if_restore_fails_and_recovers_on_rename_err() {
        let root = temp_root("rotate_obsycfw_edges");
        let debug_dir = root.join(DEBUG_DIR);
        let staging_dir = rotate_staging_dir_for(&debug_dir);
        let active_log = debug_dir.join("obsycfw.log");
        write_sized_file(&active_log, 2048, 0, SystemTime::now());

        // 1. 重命名失败时（例如活动文件在切换期间消失或被占用）应切回 debug_dir、清理 staging 并返回 Ok(false)
        let mut calls = Vec::new();
        let rotated = rotate_obsycfw_log_via_staging(&debug_dir, 1024, |dir| {
            calls.push(dir.to_path_buf());
            if dir.ends_with(ROTATE_STAGING_DIR_NAME) {
                let _ = fs::remove_file(&active_log);
            }
            Ok(())
        })
        .unwrap();
        assert!(!rotated);
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[1], debug_dir);
        assert!(!staging_dir.exists());

        // 2. 切回 debug_dir 失败时，不应删掉框架仍可能指向的 staging 目录
        write_sized_file(&active_log, 2048, 0, SystemTime::now());
        let err = rotate_obsycfw_log_via_staging(&debug_dir, 1024, |dir| {
            if dir == debug_dir {
                Err("restore failed".to_string())
            } else {
                Ok(())
            }
        });
        assert!(err.is_err());
        assert!(staging_dir.is_dir());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn log_cleanup_entries_serialize_via_process_lock() {
        let root = temp_root("cleanup_lock_serial");
        let now = SystemTime::now();
        write_sized_file(&root.join("debug/sample.log"), 64, 3600, now);

        let guard = lock_log_cleanup();
        let (tx, rx) = std::sync::mpsc::channel();
        let root_clone = root.clone();
        let worker = std::thread::spawn(move || {
            let _ = enforce_log_size_budgets_at(&root_clone, None, now);
            let _ = tx.send(());
        });

        // 持锁期间另一线程必须阻塞等待，不能并发进入清理逻辑
        assert!(rx.recv_timeout(Duration::from_millis(80)).is_err());
        drop(guard);
        assert!(rx.recv_timeout(Duration::from_secs(2)).is_ok());
        worker.join().unwrap();

        let _ = fs::remove_dir_all(&root);
    }
}

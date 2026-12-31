//! 更新安装相关命令
//!
//! 提供解压、增量/全量更新、文件移动等功能

use log::{info, warn};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use super::project_patch::checked_join;
use super::types::ChangesJson;

/// `cache/old` 中在创建新批次前保留的近期 `update-*` 历史批次上限，
/// 既可避免增量更新失败回退全量更新时误删刚备份的旧文件，又可防止长期不重启导致磁盘膨胀。
const MAX_RETAINED_UPDATE_BATCHES: usize = 2;
static BACKUP_BATCH_SEQ: AtomicU64 = AtomicU64::new(1);

/// 检测路径是否为符号链接或 Windows NTFS 目录联接（junction），绝不跟随链接目标。
pub(super) fn is_symlink_or_junction(path: &Path, file_type: &std::fs::FileType) -> bool {
    if file_type.is_symlink() {
        return true;
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
        if file_type.is_dir()
            && std::fs::symlink_metadata(path).is_ok_and(|meta| {
                (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0
                    && std::fs::read_link(path).is_ok()
            })
        {
            return true;
        }
    }
    #[cfg(not(windows))]
    let _ = path;
    false
}

/// 删除符号链接或 Windows 目录联接本身（绝不跟随进入目标目录）。
fn remove_symlink_entry(path: &Path) -> std::io::Result<()> {
    #[cfg(windows)]
    {
        match std::fs::remove_file(path) {
            Ok(()) => Ok(()),
            Err(file_err) => std::fs::remove_dir(path).map_err(|_| file_err),
        }
    }
    #[cfg(not(windows))]
    {
        std::fs::remove_file(path)
    }
}

/// 校验并规范化归档内相对路径：
/// 仅允许普通路径段与 `.`，严格拒绝 `..`、根目录、驱动器前缀、空字节和反斜杠穿越。
fn sanitize_archive_relative_path(raw: &Path) -> Result<PathBuf, String> {
    let mut clean = PathBuf::new();
    for component in raw.components() {
        match component {
            Component::CurDir => {}
            Component::Normal(part) => {
                let text = part.to_string_lossy();
                if text.is_empty() || text.contains('\0') || text.contains('\\') {
                    return Err(format!("更新包文件路径无效：{}", raw.display()));
                }
                clean.push(part);
            }
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(format!("更新包文件路径无效：{}", raw.display()));
            }
        }
    }
    Ok(clean)
}

/// 判断 ZIP 条目的 POSIX mode 位是否属于被禁止的特殊文件类型（符号链接、FIFO、设备节点、Socket 等）。
fn is_disallowed_zip_unix_mode(unix_mode: Option<u32>) -> bool {
    let Some(mode) = unix_mode else {
        return false;
    };
    let file_type = mode & 0o170000;
    // 0 表示未写入 POSIX 文件类型位（如 DOS/Windows 打包的 ZIP）；
    // 否则仅允许普通文件 (S_IFREG=0o100000) 和目录 (S_IFDIR=0o040000)。
    file_type != 0 && file_type != 0o100000 && file_type != 0o040000
}

/// 解析已存在的顶层目录规范真实路径（允许顶层根目录本身为 Scoop `current/` 或跨盘 NTFS junction 等合法链接），
/// 并将符号链接/目录联接的严格拦截施加在根目录内部所有子路径上。
fn resolve_existing_root_dir(dir: &Path, label: &str) -> Result<PathBuf, String> {
    let canonical = std::fs::canonicalize(dir)
        .map_err(|e| format!("无法解析{label} [{}]: {}", dir.display(), e))?;
    let meta = std::fs::symlink_metadata(&canonical)
        .map_err(|e| format!("无法检查{label} [{}]: {}", canonical.display(), e))?;
    if !meta.file_type().is_dir() {
        return Err(format!("{label}不是目录 [{}]", canonical.display()));
    }
    Ok(canonical)
}

/// 解析或创建顶层目录的规范真实路径：
/// - 顶层目录不存在时自动创建；
/// - 顶层目录本身若为合法符号链接/目录联接则解析为真实根目录，悬空链接或指向文件则报错。
fn resolve_or_create_root_dir(dir: &Path, label: &str) -> Result<PathBuf, String> {
    if let Err(err) = std::fs::symlink_metadata(dir) {
        if err.kind() == std::io::ErrorKind::NotFound {
            std::fs::create_dir_all(dir)
                .map_err(|e| format!("无法创建{label} [{}]: {}", dir.display(), e))?;
        }
    }
    resolve_existing_root_dir(dir, label)
}

/// 确保目标根目录存在且为真实目录（非符号链接/目录联接）。
fn ensure_safe_real_dir(dir: &Path, label: &str) -> Result<(), String> {
    match std::fs::symlink_metadata(dir) {
        Ok(meta) => {
            if is_symlink_or_junction(dir, &meta.file_type()) {
                return Err(format!("{label}不能是符号链接 [{}]", dir.display()));
            }
            if !meta.file_type().is_dir() {
                return Err(format!("{label}不是目录 [{}]", dir.display()));
            }
            Ok(())
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            std::fs::create_dir_all(dir)
                .map_err(|e| format!("无法创建{label} [{}]: {}", dir.display(), e))?;
            let meta = std::fs::symlink_metadata(dir)
                .map_err(|e| format!("无法检查{label} [{}]: {}", dir.display(), e))?;
            if is_symlink_or_junction(dir, &meta.file_type()) || !meta.file_type().is_dir() {
                return Err(format!("{label}无效或为符号链接 [{}]", dir.display()));
            }
            Ok(())
        }
        Err(err) => Err(format!("无法检查{label} [{}]: {}", dir.display(), err)),
    }
}

/// 逐级检查并创建 `dest_root` 内的相对目录，阻止任何已存在的符号链接/目录联接造成穿透写。
fn ensure_safe_child_dir(dest_root: &Path, rel_dir: &Path) -> Result<PathBuf, String> {
    let mut current = dest_root.to_path_buf();
    for component in rel_dir.components() {
        let Component::Normal(part) = component else {
            return Err(format!("更新包目录路径无效：{}", rel_dir.display()));
        };
        current.push(part);
        match std::fs::symlink_metadata(&current) {
            Ok(meta) => {
                if is_symlink_or_junction(&current, &meta.file_type()) {
                    return Err(format!("路径包含符号链接，拒绝写入 [{}]", current.display()));
                }
                if !meta.file_type().is_dir() {
                    return Err(format!("父路径不是目录 [{}]", current.display()));
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                std::fs::create_dir(&current)
                    .map_err(|e| format!("无法创建目录 [{}]: {}", current.display(), e))?;
            }
            Err(err) => {
                return Err(format!("无法检查目录 [{}]: {}", current.display(), err));
            }
        }
    }
    Ok(current)
}

/// 确保解压落盘目标文件本身不是已存在的符号链接或目录。
fn ensure_safe_extract_file_target(outpath: &Path) -> Result<(), String> {
    match std::fs::symlink_metadata(outpath) {
        Ok(meta) => {
            if is_symlink_or_junction(outpath, &meta.file_type()) {
                return Err(format!("解压目标文件是符号链接 [{}]", outpath.display()));
            }
            if meta.file_type().is_dir() {
                return Err(format!("解压目标路径已是目录 [{}]", outpath.display()));
            }
            Ok(())
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(format!(
            "无法检查解压目标文件 [{}]: {}",
            outpath.display(),
            err
        )),
    }
}

/// 解压压缩文件到指定目录，支持 zip 和 tar.gz/tgz 格式
pub fn extract_zip(zip_path: String, dest_dir: String) -> Result<(), String> {
    info!("extract_zip called: {} -> {}", zip_path, dest_dir);

    let path_lower = zip_path.to_lowercase();

    // 根据文件扩展名判断格式
    if path_lower.ends_with(".tar.gz") || path_lower.ends_with(".tgz") {
        extract_tar_gz(&zip_path, &dest_dir)
    } else {
        extract_zip_file(&zip_path, &dest_dir)
    }
}

/// 安全解压 ZIP 文件：仅允许普通文件与目录，拒绝符号链接、特殊文件、路径穿越及目标目录内的符号链接穿透。
fn extract_zip_file(zip_path: &str, dest_dir: &str) -> Result<(), String> {
    let file = std::fs::File::open(zip_path)
        .map_err(|e| format!("无法打开 ZIP 文件 [{}]: {}", zip_path, e))?;

    let mut archive =
        zip::ZipArchive::new(file).map_err(|e| format!("无法解析 ZIP 文件: {}", e))?;

    let dest_root = Path::new(dest_dir);
    ensure_safe_real_dir(dest_root, "解压目标目录")?;

    for i in 0..archive.len() {
        let mut file = archive
            .by_index(i)
            .map_err(|e| format!("无法读取 ZIP 条目 {}: {}", i, e))?;

        if file.is_symlink() || is_disallowed_zip_unix_mode(file.unix_mode()) {
            return Err(format!(
                "更新包包含不允许的符号链接或特殊文件条目：{}",
                file.name()
            ));
        }

        // 禁止原始条目名携带任何 `..` 路径段，避免归档借规范化隐藏穿越意图。
        if Path::new(file.name())
            .components()
            .any(|c| c == Component::ParentDir)
        {
            return Err(format!("更新包文件路径无效：{}", file.name()));
        }

        let enclosed = file
            .enclosed_name()
            .ok_or_else(|| format!("更新包文件路径无效：{}", file.name()))?;
        let rel_path = sanitize_archive_relative_path(&enclosed)?;

        let is_dir_entry = file.is_dir()
            || file
                .unix_mode()
                .is_some_and(|m| (m & 0o170000) == 0o040000);
        if is_dir_entry {
            if !rel_path.as_os_str().is_empty() {
                ensure_safe_child_dir(dest_root, &rel_path)?;
            }
        } else {
            if rel_path.as_os_str().is_empty() {
                return Err(format!("更新包文件路径无效：{}", file.name()));
            }
            let safe_parent = match rel_path.parent() {
                Some(parent_rel) if !parent_rel.as_os_str().is_empty() => {
                    ensure_safe_child_dir(dest_root, parent_rel)?
                }
                _ => dest_root.to_path_buf(),
            };
            let file_name = rel_path
                .file_name()
                .ok_or_else(|| format!("更新包文件路径无效：{}", file.name()))?;
            let outpath = safe_parent.join(file_name);
            ensure_safe_extract_file_target(&outpath)?;

            let mut outfile = std::fs::File::create(&outpath)
                .map_err(|e| format!("无法创建文件 [{}]: {}", outpath.display(), e))?;
            std::io::copy(&mut file, &mut outfile)
                .map_err(|e| format!("无法写入文件 [{}]: {}", outpath.display(), e))?;
        }
    }

    info!("extract_zip success");
    Ok(())
}

/// 安全解压 tar.gz/tgz 文件：逐条目校验路径和类型，仅允许普通文件与目录，
/// 拒绝符号链接、硬链接、设备节点等特殊条目及路径穿越。
fn extract_tar_gz(tar_path: &str, dest_dir: &str) -> Result<(), String> {
    use flate2::read::GzDecoder;
    use tar::{Archive, EntryType};

    let file = std::fs::File::open(tar_path)
        .map_err(|e| format!("无法打开 tar.gz 文件 [{}]: {}", tar_path, e))?;

    let gz = GzDecoder::new(file);
    let mut archive = Archive::new(gz);

    let dest_root = Path::new(dest_dir);
    ensure_safe_real_dir(dest_root, "解压目标目录")?;

    let entries = archive
        .entries()
        .map_err(|e| format!("无法读取 tar.gz 条目列表: {}", e))?;

    for entry_result in entries {
        let mut entry = entry_result.map_err(|e| format!("无法读取 tar.gz 条目: {}", e))?;
        let entry_type = entry.header().entry_type();

        // PAX 全局扩展头仅承载元数据（例如 git archive 生成的 pax_global_header），不创建磁盘文件。
        if entry_type == EntryType::XGlobalHeader {
            continue;
        }

        let raw_path = entry
            .path()
            .map_err(|e| format!("无法读取 tar.gz 条目路径: {}", e))?
            .into_owned();

        match entry_type {
            EntryType::Directory => {
                let rel_path = sanitize_archive_relative_path(&raw_path)?;
                if !rel_path.as_os_str().is_empty() {
                    ensure_safe_child_dir(dest_root, &rel_path)?;
                }
            }
            EntryType::Regular | EntryType::Continuous => {
                let rel_path = sanitize_archive_relative_path(&raw_path)?;
                if rel_path.as_os_str().is_empty() {
                    return Err(format!("更新包文件路径无效：{}", raw_path.display()));
                }
                let safe_parent = match rel_path.parent() {
                    Some(parent_rel) if !parent_rel.as_os_str().is_empty() => {
                        ensure_safe_child_dir(dest_root, parent_rel)?
                    }
                    _ => dest_root.to_path_buf(),
                };
                let file_name = rel_path
                    .file_name()
                    .ok_or_else(|| format!("更新包文件路径无效：{}", raw_path.display()))?;
                let outpath = safe_parent.join(file_name);
                ensure_safe_extract_file_target(&outpath)?;

                let mut outfile = std::fs::File::create(&outpath)
                    .map_err(|e| format!("无法创建文件 [{}]: {}", outpath.display(), e))?;
                std::io::copy(&mut entry, &mut outfile)
                    .map_err(|e| format!("无法写入文件 [{}]: {}", outpath.display(), e))?;

                #[cfg(unix)]
                if let Ok(mode) = entry.header().mode() {
                    use std::os::unix::fs::PermissionsExt;
                    // 仅保留常规读写执行权限（屏蔽 setuid/setgid/sticky 位），并保证属主可读写。
                    let safe_mode = (mode & 0o777) | 0o600;
                    let _ = std::fs::set_permissions(
                        &outpath,
                        std::fs::Permissions::from_mode(safe_mode),
                    );
                }
            }
            other => {
                return Err(format!(
                    "更新包包含不允许的条目类型 ({:?})：{}",
                    other,
                    raw_path.display()
                ));
            }
        }
    }

    info!("extract_tar_gz success");
    Ok(())
}

fn read_changes_json(extract_dir: &Path) -> Result<Option<ChangesJson>, String> {
    let changes_path = extract_dir.join("changes.json");
    match std::fs::symlink_metadata(&changes_path) {
        Ok(meta) => {
            if is_symlink_or_junction(&changes_path, &meta.file_type())
                || !meta.file_type().is_file()
            {
                return Err("changes.json 不是普通文件".to_string());
            }
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(format!("无法检查 changes.json: {}", err)),
    }

    let content = std::fs::read_to_string(&changes_path)
        .map_err(|e| format!("无法读取 changes.json: {}", e))?;

    let changes: ChangesJson =
        serde_json::from_str(&content).map_err(|e| format!("无法解析 changes.json: {}", e))?;

    Ok(Some(changes))
}

/// 检查解压目录中是否存在 changes.json（增量包标识）
pub fn check_changes_json(extract_dir: String) -> Result<Option<ChangesJson>, String> {
    read_changes_json(Path::new(&extract_dir))
}

/// 递归清理目录内容，逐个删除文件和空目录，返回 (成功数, 失败数)。
/// 遇到符号链接或 Windows 目录联接时仅删除链接本身，绝不跟随进入外部目标目录。
pub fn cleanup_dir_contents(dir: &Path) -> (usize, usize) {
    let Ok(meta) = std::fs::symlink_metadata(dir) else {
        return (0, 0);
    };
    if is_symlink_or_junction(dir, &meta.file_type()) {
        return match remove_symlink_entry(dir) {
            Ok(()) => (1, 0),
            Err(_) => (0, 1),
        };
    }
    if !meta.file_type().is_dir() {
        return (0, 0);
    }

    let mut deleted = 0;
    let mut failed = 0;

    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(file_type) = entry.file_type() else {
                failed += 1;
                continue;
            };
            if is_symlink_or_junction(&path, &file_type) {
                match remove_symlink_entry(&path) {
                    Ok(()) => deleted += 1,
                    Err(_) => failed += 1,
                }
            } else if file_type.is_dir() {
                // 递归清理真实子目录
                let (d, f) = cleanup_dir_contents(&path);
                deleted += d;
                failed += f;
                // 尝试删除空目录
                if std::fs::remove_dir(&path).is_ok() {
                    deleted += 1;
                }
            } else {
                // 删除普通文件
                match std::fs::remove_file(&path) {
                    Ok(()) => deleted += 1,
                    Err(_) => failed += 1,
                }
            }
        }
    }

    // 尝试删除根目录本身
    let _ = std::fs::remove_dir(dir);

    (deleted, failed)
}

fn allocate_unique_backup_path(dir: &Path, file_name: &std::ffi::OsStr) -> PathBuf {
    let initial = dir.join(file_name);
    if std::fs::symlink_metadata(&initial).is_err() {
        return initial;
    }
    let base_name = file_name.to_string_lossy();
    for i in 1..=999 {
        let candidate = dir.join(format!("{base_name}.bak{i:03}"));
        if std::fs::symlink_metadata(&candidate).is_err() {
            return candidate;
        }
    }
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let seq = BACKUP_BATCH_SEQ.fetch_add(1, Ordering::Relaxed);
    dir.join(format!("{base_name}.bak-{stamp}-{seq}"))
}

fn move_to_old_in_dir(source: &Path, old_dir: &Path) -> Result<Option<PathBuf>, String> {
    match std::fs::symlink_metadata(source) {
        Ok(_) => {}
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => {
            return Err(format!(
                "无法检查待备份路径 [{}]: {}",
                source.display(),
                err
            ));
        }
    }

    // 严禁在每次移动时清空 old_dir，避免同一次更新中后备份的文件销毁先前已备份的旧文件；
    // 通过唯一文件名后缀保证多次移动共存，历史残留由启动清理与批次回收统一处理。
    ensure_safe_real_dir(old_dir, "备份目录")?;

    let file_name = source
        .file_name()
        .ok_or_else(|| format!("无法获取文件名: {}", source.display()))?;
    let dest = allocate_unique_backup_path(old_dir, file_name);

    std::fs::rename(source, &dest).map_err(|e| {
        format!(
            "无法移动 [{}] -> [{}]: {}",
            source.display(),
            dest.display(),
            e
        )
    })?;

    info!("Moved to old: {} -> {}", source.display(), dest.display());
    Ok(Some(dest))
}

fn allocate_unique_batch_dir(old_root: &Path) -> Result<PathBuf, String> {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    for _ in 0..1024 {
        let seq = BACKUP_BATCH_SEQ.fetch_add(1, Ordering::Relaxed);
        let candidate = old_root.join(format!("update-{secs:012}-{seq:06}"));
        if std::fs::symlink_metadata(&candidate).is_err() {
            return Ok(candidate);
        }
    }
    Err(format!(
        "无法在 [{}] 中分配唯一的更新备份目录",
        old_root.display()
    ))
}

fn prune_stale_update_batches(old_root: &Path, keep_recent: usize) {
    let Ok(entries) = std::fs::read_dir(old_root) else {
        return;
    };
    let mut batches: Vec<(String, PathBuf)> = Vec::new();
    for entry in entries.flatten() {
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        let path = entry.path();
        if is_symlink_or_junction(&path, &file_type) || !file_type.is_dir() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with("update-") {
            batches.push((name, path));
        }
    }
    if batches.len() <= keep_recent {
        return;
    }
    batches.sort();
    let prune_count = batches.len() - keep_recent;
    for (_, path) in batches.into_iter().take(prune_count) {
        let (deleted, failed) = cleanup_dir_contents(&path);
        if deleted > 0 || failed > 0 {
            info!(
                "Pruned old update backup batch {}: {} deleted, {} failed",
                path.display(),
                deleted,
                failed
            );
        }
    }
}

/// 单次更新的隔离备份会话：
/// 同一次增量/全量更新中所有被移除或覆盖的旧文件均保存在同一个 `cache/old/update-<ts>-<seq>` 批次目录中
/// （并优先保留其在安装目录下的相对路径），更新中途失败时所有先前旧文件仍可完整追溯恢复。
struct BackupSession {
    old_root: PathBuf,
    target_root: Option<PathBuf>,
    batch_dir: Option<PathBuf>,
}

impl BackupSession {
    fn new(old_root: PathBuf, target_root: Option<PathBuf>) -> Self {
        Self {
            old_root,
            target_root,
            batch_dir: None,
        }
    }

    fn ensure_batch_dir(&mut self) -> Result<&Path, String> {
        if self.batch_dir.is_none() {
            ensure_safe_real_dir(&self.old_root, "备份根目录")?;
            prune_stale_update_batches(&self.old_root, MAX_RETAINED_UPDATE_BATCHES);
            let batch = allocate_unique_batch_dir(&self.old_root)?;
            std::fs::create_dir(&batch)
                .map_err(|e| format!("无法创建更新备份批次目录 [{}]: {}", batch.display(), e))?;
            self.batch_dir = Some(batch);
        }
        Ok(self.batch_dir.as_deref().expect("batch_dir initialized"))
    }

    fn backup(&mut self, source: &Path) -> Result<Option<PathBuf>, String> {
        match std::fs::symlink_metadata(source) {
            Ok(_) => {}
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(err) => {
                return Err(format!(
                    "无法检查待备份路径 [{}]: {}",
                    source.display(),
                    err
                ));
            }
        }

        let relative_under_target = self
            .target_root
            .as_deref()
            .and_then(|root| source.strip_prefix(root).ok())
            .and_then(|rel| sanitize_archive_relative_path(rel).ok())
            .filter(|rel| !rel.as_os_str().is_empty());

        let batch_dir = self.ensure_batch_dir()?.to_path_buf();
        let dest_parent = match relative_under_target.as_deref().and_then(Path::parent) {
            Some(rel_parent) if !rel_parent.as_os_str().is_empty() => {
                ensure_safe_child_dir(&batch_dir, rel_parent)?
            }
            _ => batch_dir,
        };
        move_to_old_in_dir(source, &dest_parent)
    }
}

/// 将文件或目录移动到程序目录下的 cache/old 文件夹，保留已有备份并处理重名冲突
/// 供前端调用，统一文件移动逻辑
pub fn move_file_to_old(file_path: String) -> Result<(), String> {
    let path = Path::new(&file_path);
    move_to_old_folder(path)
}

/// 将文件或目录移动到程序目录下的 cache/old 文件夹，保留已有备份并处理重名冲突（内部函数）
pub fn move_to_old_folder(source: &Path) -> Result<(), String> {
    match std::fs::symlink_metadata(source) {
        Ok(_) => {}
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(err) => {
            return Err(format!(
                "无法检查待备份路径 [{}]: {}",
                source.display(),
                err
            ));
        }
    }

    // 统一移动到 exe_dir/cache/old（不清空已有备份，避免单次更新中多文件备份互毁）
    let exe_dir = obsyc_storage::get_exe_directory()?;
    let old_dir = exe_dir.join("cache").join("old");
    move_to_old_in_dir(source, &old_dir)?;
    Ok(())
}

/// 删除文件、符号链接（仅删链接本身）或真实目录（不跟随外部符号链接）
fn remove_path(path: &Path) -> std::io::Result<()> {
    let meta = std::fs::symlink_metadata(path)?;
    let file_type = meta.file_type();
    if is_symlink_or_junction(path, &file_type) {
        remove_symlink_entry(path)
    } else if file_type.is_dir() {
        std::fs::remove_dir_all(path)
    } else {
        std::fs::remove_file(path)
    }
}

pub(crate) fn ensure_mutable_installation(target: &Path) -> Result<(), String> {
    #[cfg(target_os = "macos")]
    if target
        .ancestors()
        .any(|path| path.extension().is_some_and(|ext| ext == "app"))
    {
        return Err("macOS 应用包需要通过 DMG 整体替换，请下载 macOS 完整安装包。".to_string());
    }
    let _ = target;
    Ok(())
}

/// 应用增量更新：将 deleted 中的文件移动到隔离的 old 批次目录，然后复制新文件
/// 即使移动旧文件失败，也会继续复制新文件，确保程序可用
pub fn apply_incremental_update(
    extract_dir: String,
    target_dir: String,
    deleted_files: Vec<String>,
    deleted_dirs: Option<Vec<String>>,
) -> Result<(), String> {
    let old_root = obsyc_storage::get_exe_directory()?
        .join("cache")
        .join("old");
    apply_incremental_update_with_old_dir(
        Path::new(&extract_dir),
        Path::new(&target_dir),
        &old_root,
        deleted_files,
        deleted_dirs,
    )
}

fn apply_incremental_update_with_old_dir(
    extract_path: &Path,
    target_path: &Path,
    old_root: &Path,
    deleted_files: Vec<String>,
    deleted_dirs: Option<Vec<String>>,
) -> Result<(), String> {
    info!("apply_incremental_update called");
    info!(
        "extract_dir: {}, target_dir: {}",
        extract_path.display(),
        target_path.display()
    );
    info!("deleted_files: {:?}", deleted_files);

    ensure_mutable_installation(target_path)?;
    let extract_root = resolve_existing_root_dir(extract_path, "更新解压目录")?;
    let target_root = resolve_or_create_root_dir(target_path, "更新目标目录")?;
    ensure_mutable_installation(&target_root)?;

    // Validate all declared paths before mutating the installation, including
    // directories supplied by MirrorChyan's incremental manifest.
    let changes =
        read_changes_json(&extract_root)?.ok_or_else(|| "增量包缺少 changes.json".to_string())?;
    for name in changes
        .added
        .iter()
        .chain(&changes.modified)
        .chain(&changes.deleted)
        .chain(&changes.added_dir)
        .chain(&changes.deleted_dir)
    {
        checked_join(&target_root, name)?;
    }
    let removed: Vec<_> = deleted_files
        .into_iter()
        .chain(deleted_dirs.unwrap_or_default())
        .map(|name| checked_join(&target_root, &name))
        .collect::<Result<_, _>>()?;
    let mut move_errors: Vec<String> = Vec::new();
    let mut backup = BackupSession::new(old_root.to_path_buf(), Some(target_root.clone()));

    // 1. 尝试将 deleted 中列出的文件移动到本次更新隔离批次目录（失败时兜底直接删除）
    for file_path in removed {
        if let Ok(meta) = std::fs::symlink_metadata(&file_path) {
            if is_symlink_or_junction(&file_path, &meta.file_type()) {
                return Err(format!(
                    "更新目标路径包含符号链接 [{}]",
                    file_path.display()
                ));
            }
            if let Err(e) = backup.backup(&file_path) {
                warn!("移动旧文件失败（将继续更新）: {}", e);
                move_errors.push(e);
                // 兜底：即使无法备份到 old，也要确保 deleted 文件被删除
                let remove_result = remove_path(&file_path);
                if let Err(remove_err) = remove_result {
                    warn!(
                        "兜底删除失败（可能残留旧文件）: {} -> {}",
                        file_path.display(),
                        remove_err
                    );
                } else {
                    info!("已兜底删除 deleted 文件: {}", file_path.display());
                }
            }
        }
    }

    // Empty added directories may exist only in the manifest.
    for name in &changes.added_dir {
        let path = checked_join(&target_root, name)?;
        std::fs::create_dir_all(&path)
            .map_err(|error| format!("无法创建更新目录 {}：{error}", path.display()))?;
    }

    // 2. 复制新包内容到目标目录（覆盖）- 这一步必须执行
    copy_dir_contents_with_backup(
        &extract_root,
        &target_root,
        Some(&["changes.json"]),
        Some(&mut backup),
    )?;

    if !move_errors.is_empty() {
        info!(
            "apply_incremental_update completed with {} move warnings",
            move_errors.len()
        );
    } else {
        info!("apply_incremental_update success");
    }
    Ok(())
}

/// 应用全量更新：将与新包根目录同名的文件夹/文件移动到隔离的 old 批次目录，然后复制新文件
/// 即使移动旧文件失败，也会继续复制新文件，确保程序可用
pub fn apply_full_update(extract_dir: String, target_dir: String) -> Result<(), String> {
    let old_root = obsyc_storage::get_exe_directory()?
        .join("cache")
        .join("old");
    apply_full_update_with_old_dir(Path::new(&extract_dir), Path::new(&target_dir), &old_root)
}

fn apply_full_update_with_old_dir(
    extract_path: &Path,
    target_path: &Path,
    old_root: &Path,
) -> Result<(), String> {
    info!("apply_full_update called");
    info!(
        "extract_dir: {}, target_dir: {}",
        extract_path.display(),
        target_path.display()
    );

    ensure_mutable_installation(target_path)?;
    let extract_root = resolve_existing_root_dir(extract_path, "更新解压目录")?;
    let target_root = resolve_or_create_root_dir(target_path, "更新目标目录")?;
    ensure_mutable_installation(&target_root)?;
    let mut move_errors: Vec<String> = Vec::new();
    let mut backup = BackupSession::new(old_root.to_path_buf(), Some(target_root.clone()));

    // 1. 获取解压目录中的根级条目
    let mut entries = Vec::new();
    for entry in
        std::fs::read_dir(&extract_root).map_err(|e| format!("无法读取解压目录: {}", e))?
    {
        let entry = entry.map_err(|e| format!("无法读取解压目录条目: {}", e))?;
        let file_type = entry
            .file_type()
            .map_err(|e| format!("无法读取解压目录条目类型: {}", e))?;
        if is_symlink_or_junction(&entry.path(), &file_type) {
            return Err(format!(
                "更新源目录包含不允许的符号链接 [{}]",
                entry.path().display()
            ));
        }
        entries.push(entry);
    }

    // 2. 尝试将目标目录中与新包同名的文件/文件夹移动到本次更新隔离批次目录（失败不阻断）
    for entry in &entries {
        let name = entry.file_name();
        let target_item = target_root.join(&name);

        // 跳过 changes.json
        if name == "changes.json" {
            continue;
        }

        if let Ok(meta) = std::fs::symlink_metadata(&target_item) {
            if is_symlink_or_junction(&target_item, &meta.file_type()) {
                return Err(format!(
                    "目标目录包含符号链接，拒绝替换 [{}]",
                    target_item.display()
                ));
            }
            if let Err(e) = backup.backup(&target_item) {
                warn!("移动旧文件失败（将继续更新）: {}", e);
                move_errors.push(e);
                // 兜底：全量更新若无法备份旧目录，直接删除后再复制，避免残留已移除文件
                if let Err(remove_err) = remove_path(&target_item) {
                    warn!(
                        "全量更新兜底删除失败（可能残留旧文件）: {} -> {}",
                        target_item.display(),
                        remove_err
                    );
                } else {
                    info!("全量更新已兜底删除旧条目: {}", target_item.display());
                }
            }
        }
    }

    // 3. 复制新包内容到目标目录 - 这一步必须执行
    copy_dir_contents_with_backup(
        &extract_root,
        &target_root,
        Some(&["changes.json"]),
        Some(&mut backup),
    )?;

    if !move_errors.is_empty() {
        info!(
            "apply_full_update completed with {} move warnings",
            move_errors.len()
        );
    } else {
        info!("apply_full_update success");
    }
    if let Ok(content) = std::fs::read_to_string(target_root.join("interface.json")) {
        if let Some(version) = installed_interface_version(&content) {
            if let Err(error) = super::installer::sync_version(&target_root, &version) {
                warn!("Unable to synchronize installer version: {error}");
            }
        }
    }
    Ok(())
}

fn installed_interface_version(content: &str) -> Option<String> {
    serde_json::from_str::<serde_json::Value>(content.trim_start_matches('\u{feff}'))
        .ok()?
        .get("version")?
        .as_str()
        .map(str::to_owned)
}

/// 复制单个普通文件，先校验源与目标均非符号链接并备份已存在的目标文件；
/// 若移动旧文件失败，兜底删除后再复制。
fn copy_file_with_backup(
    src: &Path,
    dst: &Path,
    backup: Option<&mut BackupSession>,
) -> Result<(), String> {
    let src_meta = std::fs::symlink_metadata(src)
        .map_err(|e| format!("无法读取源文件信息 [{}]: {}", src.display(), e))?;
    if is_symlink_or_junction(src, &src_meta.file_type()) || !src_meta.file_type().is_file() {
        return Err(format!(
            "拒绝复制符号链接或非普通文件 [{}]",
            src.display()
        ));
    }

    match std::fs::symlink_metadata(dst) {
        Ok(dst_meta) => {
            if is_symlink_or_junction(dst, &dst_meta.file_type()) {
                return Err(format!("目标路径是符号链接，拒绝覆盖 [{}]", dst.display()));
            }
            let backup_result = match backup {
                Some(session) => session.backup(dst).map(|_| ()),
                None => move_to_old_folder(dst),
            };
            if let Err(e) = backup_result {
                warn!("移动旧文件到 old 目录失败，将直接覆盖: {}", e);
                if let Err(del_err) = remove_path(dst) {
                    warn!("删除旧文件也失败: {}，尝试直接覆盖", del_err);
                }
            }
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(err) => {
            return Err(format!("无法检查目标文件 [{}]: {}", dst.display(), err));
        }
    }

    std::fs::copy(src, dst).map_err(|e| {
        format!(
            "无法复制文件 [{}] -> [{}]: {}",
            src.display(),
            dst.display(),
            e
        )
    })?;

    Ok(())
}

/// 递归复制目录内容（不包含根目录本身），严格拒绝源或目标中的符号链接/目录联接。
fn copy_dir_contents_with_backup(
    src_path: &Path,
    dst_path: &Path,
    skip_files: Option<&[&str]>,
    mut backup: Option<&mut BackupSession>,
) -> Result<(), String> {
    let src_meta = std::fs::symlink_metadata(src_path)
        .map_err(|e| format!("无法读取源目录信息 [{}]: {}", src_path.display(), e))?;
    if is_symlink_or_junction(src_path, &src_meta.file_type()) || !src_meta.file_type().is_dir() {
        return Err(format!(
            "源路径不是真实目录或包含符号链接 [{}]",
            src_path.display()
        ));
    }
    ensure_safe_real_dir(dst_path, "目标目录")?;

    for entry in std::fs::read_dir(src_path)
        .map_err(|e| format!("无法读取目录 [{}]: {}", src_path.display(), e))?
    {
        let entry = entry.map_err(|e| format!("无法读取目录条目: {}", e))?;
        let file_name = entry.file_name();
        let file_name_str = file_name.to_string_lossy();

        // 检查是否需要跳过
        if skip_files.is_some_and(|skip| skip.iter().any(|s| *s == file_name_str)) {
            continue;
        }

        let src_item = entry.path();
        let dst_item = dst_path.join(&file_name);
        let file_type = entry
            .file_type()
            .map_err(|e| format!("无法读取条目类型 [{}]: {}", src_item.display(), e))?;

        if is_symlink_or_junction(&src_item, &file_type) {
            return Err(format!(
                "更新源目录包含不允许的符号链接 [{}]",
                src_item.display()
            ));
        }
        if file_type.is_dir() {
            copy_dir_recursive_with_backup(&src_item, &dst_item, backup.as_deref_mut())?;
        } else if file_type.is_file() {
            copy_file_with_backup(&src_item, &dst_item, backup.as_deref_mut())?;
        } else {
            return Err(format!(
                "更新源目录包含不支持的特殊文件 [{}]",
                src_item.display()
            ));
        }
    }

    Ok(())
}

/// 递归复制整个目录（拒绝跟随符号链接/目录联接）。
fn copy_dir_recursive_with_backup(
    src: &Path,
    dst: &Path,
    mut backup: Option<&mut BackupSession>,
) -> Result<(), String> {
    let src_meta = std::fs::symlink_metadata(src)
        .map_err(|e| format!("无法读取源目录信息 [{}]: {}", src.display(), e))?;
    if is_symlink_or_junction(src, &src_meta.file_type()) || !src_meta.file_type().is_dir() {
        return Err(format!(
            "源路径不是真实目录或包含符号链接 [{}]",
            src.display()
        ));
    }

    // 若目标位置原是普通文件（而非目录），先备份或移除后再建目录；若是符号链接则直接拒绝。
    if let Ok(dst_meta) = std::fs::symlink_metadata(dst) {
        if is_symlink_or_junction(dst, &dst_meta.file_type()) {
            return Err(format!("目标目录是符号链接，拒绝写入 [{}]", dst.display()));
        }
        if !dst_meta.file_type().is_dir() {
            let backup_result = match backup.as_deref_mut() {
                Some(session) => session.backup(dst).map(|_| ()),
                None => move_to_old_folder(dst),
            };
            if let Err(e) = backup_result {
                warn!("移动同名旧文件失败，将直接删除以便创建目录: {}", e);
                remove_path(dst)
                    .map_err(|del_err| format!("无法替换旧文件 [{}]: {}", dst.display(), del_err))?;
            }
        }
    }
    ensure_safe_real_dir(dst, "目标目录")?;

    for entry in
        std::fs::read_dir(src).map_err(|e| format!("无法读取目录 [{}]: {}", src.display(), e))?
    {
        let entry = entry.map_err(|e| format!("无法读取目录条目: {}", e))?;
        let src_item = entry.path();
        let dst_item = dst.join(entry.file_name());
        let file_type = entry
            .file_type()
            .map_err(|e| format!("无法读取条目类型 [{}]: {}", src_item.display(), e))?;

        if is_symlink_or_junction(&src_item, &file_type) {
            return Err(format!(
                "更新源目录包含不允许的符号链接 [{}]",
                src_item.display()
            ));
        }
        if file_type.is_dir() {
            copy_dir_recursive_with_backup(&src_item, &dst_item, backup.as_deref_mut())?;
        } else if file_type.is_file() {
            copy_file_with_backup(&src_item, &dst_item, backup.as_deref_mut())?;
        } else {
            return Err(format!(
                "更新源目录包含不支持的特殊文件 [{}]",
                src_item.display()
            ));
        }
    }

    Ok(())
}

/// 更新完成后清理残留产物：
/// 1. 删除 target_dir/changes.json（增量包标识，更新后无需保留）
/// 2. 删除 cache_dir 下所有 *.downloading 临时文件
pub fn cleanup_update_artifacts(target_dir: String, cache_dir: String) -> Result<(), String> {
    // 删除 target_dir/changes.json（不跟随符号链接）
    let changes_path = Path::new(&target_dir).join("changes.json");
    if std::fs::symlink_metadata(&changes_path).is_ok_and(|meta| {
        meta.file_type().is_file() && !is_symlink_or_junction(&changes_path, &meta.file_type())
    }) {
        match std::fs::remove_file(&changes_path) {
            Ok(()) => info!("已删除 changes.json: {}", changes_path.display()),
            Err(e) => warn!("删除 changes.json 失败（忽略）: {}", e),
        }
    }

    // 删除 cache_dir 下所有 *.downloading 普通文件（不跟随符号链接）
    let cache_path = Path::new(&cache_dir);
    if std::fs::symlink_metadata(cache_path).is_ok_and(|meta| {
        meta.file_type().is_dir() && !is_symlink_or_junction(cache_path, &meta.file_type())
    }) {
        if let Ok(entries) = std::fs::read_dir(cache_path) {
            for entry in entries.flatten() {
                let path = entry.path();
                let Ok(file_type) = entry.file_type() else {
                    continue;
                };
                if !file_type.is_file() || is_symlink_or_junction(&path, &file_type) {
                    continue;
                }
                let name = entry.file_name().to_string_lossy().into_owned();
                if name.ends_with(".downloading") {
                    match std::fs::remove_file(&path) {
                        Ok(()) => info!("已删除临时下载文件: {}", path.display()),
                        Err(e) => warn!("删除临时下载文件失败（忽略）: {}", e),
                    }
                }
            }
        }
    }

    Ok(())
}

/// 清理临时解压目录（不跟随符号链接进入外部目录）
pub fn cleanup_extract_dir(extract_dir: String) -> Result<(), String> {
    info!("cleanup_extract_dir: {}", extract_dir);

    let path = Path::new(&extract_dir);
    match std::fs::symlink_metadata(path) {
        Ok(_) => {
            remove_path(path).map_err(|e| format!("无法清理目录 [{}]: {}", extract_dir, e))?;
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(err) => {
            return Err(format!("无法检查解压目录 [{}]: {}", extract_dir, err));
        }
    }

    Ok(())
}

/// 兜底更新：当正常更新失败时，将新文件解压到 v版本号 文件夹
/// 并复制 config 文件夹，让用户可以临时使用新版本
pub fn fallback_update(
    extract_dir: String,
    target_dir: String,
    new_version: String,
) -> Result<String, String> {
    info!(
        "fallback_update called: extract_dir={}, target_dir={}, new_version={}",
        extract_dir, target_dir, new_version
    );

    let target_path = Path::new(&target_dir);
    ensure_mutable_installation(target_path)?;
    let extract_root = resolve_existing_root_dir(Path::new(&extract_dir), "更新解压目录")?;
    let target_root = resolve_or_create_root_dir(target_path, "更新目标目录")?;
    ensure_mutable_installation(&target_root)?;

    // 创建 v版本号 文件夹（如 v1.2.3）
    let version_folder_name = format!("v{}", new_version.trim_start_matches('v'));
    let fallback_dir = target_path.join(&version_folder_name);

    // 如果已存在同名文件夹，加后缀
    let mut final_fallback_dir = fallback_dir.clone();
    let mut suffix = 0;
    while std::fs::symlink_metadata(&final_fallback_dir).is_ok() {
        suffix += 1;
        final_fallback_dir = target_path.join(format!("{}-{}", version_folder_name, suffix));
    }

    info!("创建兜底目录: {}", final_fallback_dir.display());

    // 创建兜底目录
    std::fs::create_dir_all(&final_fallback_dir).map_err(|e| format!("无法创建兜底目录: {}", e))?;

    // 复制解压的新文件到兜底目录
    copy_dir_contents_with_backup(
        &extract_root,
        &final_fallback_dir,
        Some(&["changes.json"]),
        None,
    )?;

    // 复制 config 文件夹（如果存在且为真实目录，不跟随符号链接）
    let config_src = target_root.join("config");
    if std::fs::symlink_metadata(&config_src).is_ok_and(|meta| {
        meta.file_type().is_dir() && !is_symlink_or_junction(&config_src, &meta.file_type())
    }) {
        let config_dst = final_fallback_dir.join("config");
        if let Err(e) = copy_dir_recursive_with_backup(&config_src, &config_dst, None) {
            warn!("复制 config 文件夹失败: {}", e);
        } else {
            info!("已复制 config 文件夹到兜底目录");
        }
    }

    let result_path = final_fallback_dir.to_str().unwrap_or("").to_string();
    info!("fallback_update success: {}", result_path);

    Ok(result_path)
}

#[cfg(test)]
pub(super) fn create_dir_link(target: &Path, link: &Path) -> bool {
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(target, link).is_ok()
    }
    #[cfg(windows)]
    {
        if std::os::windows::fs::symlink_dir(target, link).is_ok() {
            return true;
        }
        std::process::Command::new("cmd")
            .args(["/C", "mklink", "/J"])
            .arg(link)
            .arg(target)
            .status()
            .is_ok_and(|status| status.success())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn installed_version_accepts_utf8_bom_and_plain_json() {
        for content in [
            r#"{"version":"0.2.2"}"#,
            "\u{feff}{\"version\":\"0.2.2\"}\r\n",
        ] {
            assert_eq!(
                installed_interface_version(content).as_deref(),
                Some("0.2.2")
            );
        }
        for content in ["not-json", r#"{"version":null}"#, r#"{"version":123}"#] {
            assert_eq!(installed_interface_version(content), None);
        }
    }

    #[test]
    fn extract_zip_allows_normal_entries_and_rejects_traversal_and_symlinks() {
        use zip::write::SimpleFileOptions;

        let temp = tempfile::tempdir().unwrap();

        // 1. 正常 ZIP 解压成功
        let ok_zip = temp.path().join("ok.zip");
        {
            let file = std::fs::File::create(&ok_zip).unwrap();
            let mut writer = zip::ZipWriter::new(file);
            writer
                .add_directory("sub/", SimpleFileOptions::default())
                .unwrap();
            writer
                .start_file("sub/hello.txt", SimpleFileOptions::default())
                .unwrap();
            writer.write_all(b"hello").unwrap();
            writer.finish().unwrap();
        }
        let ok_dest = temp.path().join("ok_dest");
        extract_zip(
            ok_zip.to_string_lossy().into_owned(),
            ok_dest.to_string_lossy().into_owned(),
        )
        .expect("normal zip should extract");
        assert_eq!(
            std::fs::read_to_string(ok_dest.join("sub").join("hello.txt")).unwrap(),
            "hello"
        );

        // 2. 包含 `../` 路径穿越的 ZIP 必须拒绝
        let traversal_zip = temp.path().join("traversal.zip");
        {
            let file = std::fs::File::create(&traversal_zip).unwrap();
            let mut writer = zip::ZipWriter::new(file);
            writer
                .start_file("../evil.txt", SimpleFileOptions::default())
                .unwrap();
            writer.write_all(b"pwn").unwrap();
            writer.finish().unwrap();
        }
        let traversal_dest = temp.path().join("traversal_dest");
        assert!(extract_zip(
            traversal_zip.to_string_lossy().into_owned(),
            traversal_dest.to_string_lossy().into_owned(),
        )
        .is_err());
        assert!(!temp.path().join("evil.txt").exists());

        // 3. 包含符号链接条目的 ZIP 必须拒绝
        let symlink_zip = temp.path().join("symlink.zip");
        {
            let file = std::fs::File::create(&symlink_zip).unwrap();
            let mut writer = zip::ZipWriter::new(file);
            writer
                .add_symlink("evil_link", "../outside.txt", SimpleFileOptions::default())
                .unwrap();
            writer.finish().unwrap();
        }
        let symlink_dest = temp.path().join("symlink_dest");
        assert!(extract_zip(
            symlink_zip.to_string_lossy().into_owned(),
            symlink_dest.to_string_lossy().into_owned(),
        )
        .is_err());
        assert!(std::fs::symlink_metadata(symlink_dest.join("evil_link")).is_err());

        // 4. 解压目标目录中预置符号链接/目录联接时必须拒绝穿透写入外部目录
        let outside = temp.path().join("zip_outside");
        std::fs::create_dir_all(&outside).unwrap();
        let link_dest = temp.path().join("zip_link_dest");
        std::fs::create_dir_all(&link_dest).unwrap();
        if create_dir_link(&outside, &link_dest.join("sub")) {
            assert!(extract_zip(
                ok_zip.to_string_lossy().into_owned(),
                link_dest.to_string_lossy().into_owned(),
            )
            .is_err());
            assert!(!outside.join("hello.txt").exists());
        }
    }

    #[test]
    fn extract_tar_gz_allows_normal_entries_and_rejects_traversal_symlinks_and_hardlinks() {
        use flate2::write::GzEncoder;
        use flate2::Compression;

        let temp = tempfile::tempdir().unwrap();

        // 1. 正常 tar.gz（含 ./ 根目录与子目录）解压成功
        let ok_tar = temp.path().join("ok.tar.gz");
        {
            let file = std::fs::File::create(&ok_tar).unwrap();
            let gz = GzEncoder::new(file, Compression::default());
            let mut builder = tar::Builder::new(gz);

            let mut dir_header = tar::Header::new_gnu();
            dir_header.set_entry_type(tar::EntryType::Directory);
            dir_header.set_size(0);
            dir_header.set_mode(0o755);
            builder
                .append_data(&mut dir_header, "sub", std::io::empty())
                .unwrap();

            let payload = b"tar-ok";
            let mut file_header = tar::Header::new_gnu();
            file_header.set_entry_type(tar::EntryType::Regular);
            file_header.set_size(payload.len() as u64);
            file_header.set_mode(0o644);
            builder
                .append_data(&mut file_header, "sub/file.txt", &payload[..])
                .unwrap();

            let gz = builder.into_inner().unwrap();
            gz.finish().unwrap();
        }
        let ok_dest = temp.path().join("tar_ok_dest");
        extract_zip(
            ok_tar.to_string_lossy().into_owned(),
            ok_dest.to_string_lossy().into_owned(),
        )
        .expect("normal tar.gz should extract");
        assert_eq!(
            std::fs::read_to_string(ok_dest.join("sub").join("file.txt")).unwrap(),
            "tar-ok"
        );

        // 2. 包含 `../evil.txt` 路径穿越的 tar.gz 必须拒绝
        let traversal_tar = temp.path().join("traversal.tar.gz");
        {
            let file = std::fs::File::create(&traversal_tar).unwrap();
            let gz = GzEncoder::new(file, Compression::default());
            let mut builder = tar::Builder::new(gz);

            let payload = b"pwn";
            let mut header = tar::Header::new_gnu();
            header.set_entry_type(tar::EntryType::Regular);
            header.set_size(payload.len() as u64);
            header.set_mode(0o644);
            let evil_name = b"../tar_evil.txt";
            header.as_mut_bytes()[..evil_name.len()].copy_from_slice(evil_name);
            header.set_cksum();
            builder.append(&header, &payload[..]).unwrap();

            let gz = builder.into_inner().unwrap();
            gz.finish().unwrap();
        }
        let traversal_dest = temp.path().join("tar_traversal_dest");
        assert!(extract_zip(
            traversal_tar.to_string_lossy().into_owned(),
            traversal_dest.to_string_lossy().into_owned(),
        )
        .is_err());
        assert!(!temp.path().join("tar_evil.txt").exists());

        // 3. 包含符号链接与硬链接的 tar.gz 必须拒绝
        for (filename, entry_type) in [
            ("symlink.tar.gz", tar::EntryType::Symlink),
            ("hardlink.tar.gz", tar::EntryType::Link),
        ] {
            let link_tar = temp.path().join(filename);
            {
                let file = std::fs::File::create(&link_tar).unwrap();
                let gz = GzEncoder::new(file, Compression::default());
                let mut builder = tar::Builder::new(gz);

                let mut header = tar::Header::new_gnu();
                header.set_entry_type(entry_type);
                header.set_size(0);
                header.set_mode(0o777);
                builder
                    .append_link(&mut header, "evil_link", "../outside.txt")
                    .unwrap();

                let gz = builder.into_inner().unwrap();
                gz.finish().unwrap();
            }
            let dest = temp.path().join(format!("dest_{filename}"));
            assert!(
                extract_zip(
                    link_tar.to_string_lossy().into_owned(),
                    dest.to_string_lossy().into_owned(),
                )
                .is_err(),
                "{filename} should be rejected"
            );
        }

        // 4. 目标目录中预置符号链接/目录联接时必须拒绝穿透写入
        let outside = temp.path().join("tar_outside");
        std::fs::create_dir_all(&outside).unwrap();
        let link_dest = temp.path().join("tar_link_dest");
        std::fs::create_dir_all(&link_dest).unwrap();
        if create_dir_link(&outside, &link_dest.join("sub")) {
            assert!(extract_zip(
                ok_tar.to_string_lossy().into_owned(),
                link_dest.to_string_lossy().into_owned(),
            )
            .is_err());
            assert!(!outside.join("file.txt").exists());
        }
    }

    #[test]
    fn cleanup_and_copy_do_not_follow_external_symlinks() {
        let temp = tempfile::tempdir().unwrap();
        let outside = temp.path().join("outside");
        std::fs::create_dir_all(&outside).unwrap();
        let secret = outside.join("keep.txt");
        std::fs::write(&secret, b"important").unwrap();

        // 1. cleanup_dir_contents 遇到子目录符号链接时仅删除链接本身，绝不删外部文件
        let work_dir = temp.path().join("cleanup_work");
        std::fs::create_dir_all(&work_dir).unwrap();
        std::fs::write(work_dir.join("normal.txt"), b"temp").unwrap();
        let child_link = work_dir.join("escape_dir");
        if create_dir_link(&outside, &child_link) {
            let (deleted, failed) = cleanup_dir_contents(&work_dir);
            assert!(deleted >= 2);
            assert_eq!(failed, 0);
            assert!(std::fs::symlink_metadata(&child_link).is_err());
            assert_eq!(std::fs::read_to_string(&secret).unwrap(), "important");
        }

        // 2. cleanup_dir_contents 直接作用于顶层符号链接时同样不触碰外部目标
        let top_link = temp.path().join("top_escape");
        if create_dir_link(&outside, &top_link) {
            let (deleted, failed) = cleanup_dir_contents(&top_link);
            assert_eq!((deleted, failed), (1, 0));
            assert!(std::fs::symlink_metadata(&top_link).is_err());
            assert_eq!(std::fs::read_to_string(&secret).unwrap(), "important");
        }

        // 3. copy_dir_contents_with_backup 拒绝源目录中的符号链接
        let src_with_link = temp.path().join("copy_src_link");
        let dst_dir = temp.path().join("copy_dst");
        std::fs::create_dir_all(&src_with_link).unwrap();
        std::fs::create_dir_all(&dst_dir).unwrap();
        if create_dir_link(&outside, &src_with_link.join("linked")) {
            assert!(copy_dir_contents_with_backup(&src_with_link, &dst_dir, None, None).is_err());
            assert!(!dst_dir.join("linked").join("keep.txt").exists());
        }

        // 4. copy_dir_contents_with_backup 拒绝目标目录中的预置符号链接
        let clean_src = temp.path().join("copy_clean_src");
        std::fs::create_dir_all(clean_src.join("sub")).unwrap();
        std::fs::write(clean_src.join("sub").join("keep.txt"), b"overwritten").unwrap();
        let dst_with_link = temp.path().join("copy_dst_link");
        std::fs::create_dir_all(&dst_with_link).unwrap();
        if create_dir_link(&outside, &dst_with_link.join("sub")) {
            assert!(
                copy_dir_contents_with_backup(&clean_src, &dst_with_link, None, None).is_err()
            );
            assert_eq!(std::fs::read_to_string(&secret).unwrap(), "important");
        }
    }

    #[test]
    fn move_to_old_and_updates_preserve_all_backed_up_files() {
        let temp = tempfile::tempdir().unwrap();
        let old_root = temp.path().join("cache").join("old");

        // 1. 连续多次 move_to_old_in_dir（含同名冲突）必须全部保留，不能互相覆盖销毁
        let src_a = temp.path().join("dir_a");
        let src_b = temp.path().join("dir_b");
        std::fs::create_dir_all(&src_a).unwrap();
        std::fs::create_dir_all(&src_b).unwrap();
        let f1 = src_a.join("first.txt");
        let f2 = src_a.join("second.txt");
        let f3 = src_b.join("first.txt");
        std::fs::write(&f1, b"v1-first").unwrap();
        std::fs::write(&f2, b"v1-second").unwrap();
        std::fs::write(&f3, b"v2-first").unwrap();

        let moved1 = move_to_old_in_dir(&f1, &old_root).unwrap().unwrap();
        let moved2 = move_to_old_in_dir(&f2, &old_root).unwrap().unwrap();
        let moved3 = move_to_old_in_dir(&f3, &old_root).unwrap().unwrap();

        assert_eq!(std::fs::read_to_string(&moved1).unwrap(), "v1-first");
        assert_eq!(std::fs::read_to_string(&moved2).unwrap(), "v1-second");
        assert_eq!(std::fs::read_to_string(&moved3).unwrap(), "v2-first");
        assert_ne!(moved1, moved3);

        // 2. 全量更新替换多个根级条目时，单次更新内所有旧文件均完整保留在同一 update-* 批次目录中
        let full_target = temp.path().join("full_target");
        let full_extract = temp.path().join("full_extract");
        let full_old = temp.path().join("full_old");
        std::fs::create_dir_all(full_target.join("res")).unwrap();
        std::fs::create_dir_all(full_extract.join("res")).unwrap();
        std::fs::write(full_target.join("a.bin"), b"old-a").unwrap();
        std::fs::write(full_target.join("b.bin"), b"old-b").unwrap();
        std::fs::write(full_target.join("res").join("c.dat"), b"old-c").unwrap();
        std::fs::write(full_extract.join("a.bin"), b"new-a").unwrap();
        std::fs::write(full_extract.join("b.bin"), b"new-b").unwrap();
        std::fs::write(full_extract.join("res").join("c.dat"), b"new-c").unwrap();

        apply_full_update_with_old_dir(&full_extract, &full_target, &full_old).unwrap();

        assert_eq!(
            std::fs::read_to_string(full_target.join("a.bin")).unwrap(),
            "new-a"
        );
        assert_eq!(
            std::fs::read_to_string(full_target.join("b.bin")).unwrap(),
            "new-b"
        );
        let batches: Vec<_> = std::fs::read_dir(&full_old)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .collect();
        assert_eq!(batches.len(), 1);
        let batch = &batches[0];
        assert_eq!(std::fs::read_to_string(batch.join("a.bin")).unwrap(), "old-a");
        assert_eq!(std::fs::read_to_string(batch.join("b.bin")).unwrap(), "old-b");
        assert_eq!(
            std::fs::read_to_string(batch.join("res").join("c.dat")).unwrap(),
            "old-c"
        );

        // 3. 增量更新删除 + 覆盖多个子目录同名文件时，相对路径与全部旧文件均完整保留
        let inc_target = temp.path().join("inc_target");
        let inc_extract = temp.path().join("inc_extract");
        let inc_old = temp.path().join("inc_old");
        std::fs::create_dir_all(inc_target.join("p1")).unwrap();
        std::fs::create_dir_all(inc_target.join("p2")).unwrap();
        std::fs::create_dir_all(inc_extract.join("p1")).unwrap();
        std::fs::create_dir_all(inc_extract.join("p2")).unwrap();
        std::fs::write(inc_target.join("del1.txt"), b"old-del1").unwrap();
        std::fs::write(inc_target.join("del2.txt"), b"old-del2").unwrap();
        std::fs::write(inc_target.join("p1").join("same.txt"), b"old-p1").unwrap();
        std::fs::write(inc_target.join("p2").join("same.txt"), b"old-p2").unwrap();
        std::fs::write(inc_extract.join("p1").join("same.txt"), b"new-p1").unwrap();
        std::fs::write(inc_extract.join("p2").join("same.txt"), b"new-p2").unwrap();
        std::fs::write(
            inc_extract.join("changes.json"),
            r#"{"added":[],"deleted":["del1.txt","del2.txt"],"modified":["p1/same.txt","p2/same.txt"]}"#,
        )
        .unwrap();

        apply_incremental_update_with_old_dir(
            &inc_extract,
            &inc_target,
            &inc_old,
            vec!["del1.txt".to_string(), "del2.txt".to_string()],
            None,
        )
        .unwrap();

        assert!(!inc_target.join("del1.txt").exists());
        assert!(!inc_target.join("del2.txt").exists());
        assert_eq!(
            std::fs::read_to_string(inc_target.join("p1").join("same.txt")).unwrap(),
            "new-p1"
        );
        assert_eq!(
            std::fs::read_to_string(inc_target.join("p2").join("same.txt")).unwrap(),
            "new-p2"
        );
        let inc_batches: Vec<_> = std::fs::read_dir(&inc_old)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .collect();
        assert_eq!(inc_batches.len(), 1);
        let inc_batch = &inc_batches[0];
        assert_eq!(
            std::fs::read_to_string(inc_batch.join("del1.txt")).unwrap(),
            "old-del1"
        );
        assert_eq!(
            std::fs::read_to_string(inc_batch.join("del2.txt")).unwrap(),
            "old-del2"
        );
        assert_eq!(
            std::fs::read_to_string(inc_batch.join("p1").join("same.txt")).unwrap(),
            "old-p1"
        );
        assert_eq!(
            std::fs::read_to_string(inc_batch.join("p2").join("same.txt")).unwrap(),
            "old-p2"
        );

        // 4. 连续多次全量更新后，历史 update-* 批次数量应受保留上限约束，不会无限累积
        for round in 0..4 {
            std::fs::write(full_extract.join("a.bin"), format!("round-{round}")).unwrap();
            apply_full_update_with_old_dir(&full_extract, &full_target, &full_old).unwrap();
        }
        let retained_batches: Vec<_> = std::fs::read_dir(&full_old)
            .unwrap()
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().starts_with("update-"))
            .collect();
        assert_eq!(retained_batches.len(), MAX_RETAINED_UPDATE_BATCHES + 1);
    }

    #[test]
    fn updates_allow_symlinked_top_level_root_but_block_inner_symlinks() {
        let temp = tempfile::tempdir().unwrap();
        let real_target = temp.path().join("real_install");
        let top_link = temp.path().join("scoop_current");
        let outside = temp.path().join("outside");
        std::fs::create_dir_all(real_target.join("sub")).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::write(real_target.join("a.bin"), b"old-a").unwrap();
        std::fs::write(real_target.join("del.txt"), b"old-del").unwrap();
        std::fs::write(real_target.join("sub").join("data.txt"), b"old-data").unwrap();
        let outside_secret = outside.join("keep.txt");
        std::fs::write(&outside_secret, b"safe").unwrap();

        if !create_dir_link(&real_target, &top_link) {
            return;
        }

        // 1. 顶层安装目录为符号链接/NTFS junction 时，全量更新可正常解析并完成替换与备份
        let full_extract = temp.path().join("full_extract");
        let full_old = temp.path().join("full_old");
        std::fs::create_dir_all(&full_extract).unwrap();
        std::fs::write(full_extract.join("a.bin"), b"full-new-a").unwrap();
        apply_full_update_with_old_dir(&full_extract, &top_link, &full_old)
            .expect("full update through top-level junction/symlink should succeed");
        assert_eq!(
            std::fs::read_to_string(real_target.join("a.bin")).unwrap(),
            "full-new-a"
        );

        // 2. 顶层安装目录为符号链接/NTFS junction 时，增量更新同样可正常运行
        let inc_extract = temp.path().join("inc_extract");
        let inc_old = temp.path().join("inc_old");
        std::fs::create_dir_all(inc_extract.join("sub")).unwrap();
        std::fs::write(inc_extract.join("sub").join("data.txt"), b"inc-new-data").unwrap();
        std::fs::write(
            inc_extract.join("changes.json"),
            r#"{"added":[],"deleted":["del.txt"],"modified":["sub/data.txt"]}"#,
        )
        .unwrap();
        apply_incremental_update_with_old_dir(
            &inc_extract,
            &top_link,
            &inc_old,
            vec!["del.txt".to_string()],
            None,
        )
        .expect("incremental update through top-level junction/symlink should succeed");
        assert!(!real_target.join("del.txt").exists());
        assert_eq!(
            std::fs::read_to_string(real_target.join("sub").join("data.txt")).unwrap(),
            "inc-new-data"
        );

        // 3. 即使经由合法顶层链接进入，目标根目录内部的子目录符号链接/junction 仍必须严格拦截
        let inner_link = real_target.join("escape");
        if create_dir_link(&outside, &inner_link) {
            let full_escape_extract = temp.path().join("full_escape_extract");
            std::fs::create_dir_all(full_escape_extract.join("escape")).unwrap();
            std::fs::write(
                full_escape_extract.join("escape").join("keep.txt"),
                b"tampered",
            )
            .unwrap();
            assert!(
                apply_full_update_with_old_dir(&full_escape_extract, &top_link, &full_old)
                    .is_err()
            );
            assert_eq!(std::fs::read_to_string(&outside_secret).unwrap(), "safe");

            let inc_escape_extract = temp.path().join("inc_escape_extract");
            std::fs::create_dir_all(inc_escape_extract.join("escape")).unwrap();
            std::fs::write(
                inc_escape_extract.join("escape").join("keep.txt"),
                b"tampered",
            )
            .unwrap();
            std::fs::write(
                inc_escape_extract.join("changes.json"),
                r#"{"added":[],"deleted":[],"modified":["escape/keep.txt"]}"#,
            )
            .unwrap();
            assert!(apply_incremental_update_with_old_dir(
                &inc_escape_extract,
                &top_link,
                &inc_old,
                Vec::new(),
                None,
            )
            .is_err());
            assert_eq!(std::fs::read_to_string(&outside_secret).unwrap(), "safe");
        }
    }
}

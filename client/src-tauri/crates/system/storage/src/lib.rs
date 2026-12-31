//! Runtime directory resolution and file I/O shared by desktop and daemon.
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// 运行时项目基础目录覆盖（由无头宿主在启动时按 `--base-dir` 注入）。
static BASE_DIR_OVERRIDE: OnceLock<PathBuf> = OnceLock::new();

/// 运行时应用数据目录覆盖（由无头宿主在启动时按 `--data-dir` 注入）。
static DATA_DIR_OVERRIDE: OnceLock<PathBuf> = OnceLock::new();

/// 设置运行时项目基础目录与数据目录覆盖（每项仅首次调用生效）。
///
/// 供无头守护进程在启动早期将 `--base-dir` / `--data-dir` 注入核心路径决议；
/// 桌面端不调用本函数，继续使用平台默认目录解析。
pub fn set_runtime_dirs(base_dir: Option<PathBuf>, data_dir: Option<PathBuf>) {
    if let Some(dir) = base_dir {
        let _ = BASE_DIR_OVERRIDE.set(normalize_runtime_dir(&dir));
    }
    if let Some(dir) = data_dir {
        let _ = DATA_DIR_OVERRIDE.set(normalize_runtime_dir(&dir));
    }
}

/// 决议单个运行时目录：优先返回已注入覆盖路径，否则执行默认回退逻辑。
fn resolve_dir_with_override<F>(
    override_dir: Option<&std::path::Path>,
    fallback: F,
) -> Result<PathBuf, String>
where
    F: FnOnce() -> Result<PathBuf, String>,
{
    match override_dir {
        Some(dir) => Ok(dir.to_path_buf()),
        None => fallback(),
    }
}

/// 规范化运行时目录覆盖路径，保留非 UTF-8 字节并避免将 `.` 折叠为空路径。
fn normalize_runtime_dir(path: &std::path::Path) -> PathBuf {
    let normalized = normalize_path_ref(path);
    if normalized.as_os_str().is_empty() && !path.as_os_str().is_empty() {
        PathBuf::from(".")
    } else {
        normalized
    }
}

/// 获取默认应用数据目录（未设置覆盖时的平台约定路径）。
fn default_app_data_dir() -> Result<PathBuf, String> {
    #[cfg(target_os = "macos")]
    {
        let home = std::env::var("HOME").map_err(|_| "无法获取 HOME 环境变量".to_string())?;
        let path = PathBuf::from(home)
            .join("Library")
            .join("Application Support")
            .join("MXU");
        Ok(path)
    }

    #[cfg(not(target_os = "macos"))]
    {
        // Windows/Linux 保持便携式，使用基础目录（默认 exe 所在目录）
        get_exe_directory()
    }
}

/// 获取应用数据目录
/// - 若宿主已注入覆盖路径（如 `obsycd --data-dir`），优先返回覆盖路径
/// - macOS: ~/Library/Application Support/MXU/
/// - Windows/Linux: exe 所在目录（保持便携式部署）
pub fn get_app_data_dir() -> Result<PathBuf, String> {
    resolve_dir_with_override(
        DATA_DIR_OVERRIDE.get().map(PathBuf::as_path),
        default_app_data_dir,
    )
}

/// 规范化 `Path`：移除冗余的 `.`、折叠 `..`，保留非 UTF-8 路径字节。
fn normalize_path_ref(path: &std::path::Path) -> PathBuf {
    use std::path::Component;

    let mut components = Vec::new();

    for component in path.components() {
        match component {
            // 跳过当前目录标记 "."
            Component::CurDir => {}
            // 处理父目录 ".."：如果栈顶是普通目录则弹出，否则保留
            Component::ParentDir => {
                if matches!(components.last(), Some(Component::Normal(_))) {
                    components.pop();
                } else {
                    components.push(component);
                }
            }
            // 保留其他组件（Prefix、RootDir、Normal）
            _ => components.push(component),
        }
    }

    // 重建路径
    components.into_iter().collect()
}

/// 规范化路径：移除冗余的 `.`、处理 `..`、统一分隔符
/// 使用 Path::components() 解析，不需要路径实际存在
pub fn normalize_path(path: &str) -> PathBuf {
    normalize_path_ref(std::path::Path::new(path))
}

/// 获取日志目录（应用数据目录下的 debug 子目录）
pub fn get_logs_dir() -> PathBuf {
    get_app_data_dir()
        .unwrap_or_else(|_| {
            // 回退到 exe 目录
            let exe_path = std::env::current_exe().unwrap_or_default();
            exe_path
                .parent()
                .unwrap_or(std::path::Path::new("."))
                .to_path_buf()
        })
        .join("debug")
}

/// 获取默认项目基础目录（未设置覆盖时的开发/发布约定路径）。
fn default_exe_directory() -> Result<PathBuf, String> {
    #[cfg(debug_assertions)]
    {
        // Lets a debug build run against a separate home, such as sample data for screenshots.
        if let Some(home) = std::env::var_os("OBSYC_DEV_HOME") {
            return Ok(normalize_path(&PathBuf::from(home).to_string_lossy()));
        }
        // The storage crate is one level below crates/system.
        let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../../..");
        Ok(normalize_path(&repo_root.to_string_lossy()))
    }
    #[cfg(not(debug_assertions))]
    {
        let exe_path = std::env::current_exe().map_err(|e| format!("获取 exe 路径失败: {}", e))?;
        exe_path
            .parent()
            .map(|p| {
                #[cfg(target_os = "macos")]
                if p.file_name().is_some_and(|name| name == "MacOS") {
                    if let Some(contents) = p.parent() {
                        let runtime = contents.join("Resources/runtime");
                        if runtime.is_dir() {
                            return runtime;
                        }
                    }
                }
                p.to_path_buf()
            })
            .ok_or_else(|| "无法获取 exe 所在目录".to_string())
    }
}

/// 获取项目基础目录（默认 exe 所在目录；若宿主通过 `set_runtime_dirs` 注入覆盖则优先返回覆盖路径）
pub fn get_exe_directory() -> Result<PathBuf, String> {
    resolve_dir_with_override(
        BASE_DIR_OVERRIDE.get().map(PathBuf::as_path),
        default_exe_directory,
    )
}

/// 原子写入文件：先写入同目录 `.tmp` 临时文件并落盘 (`sync_all`)，再原子重命名覆盖目标文件。
pub fn write_atomic(path: &std::path::Path, bytes: impl AsRef<[u8]>) -> Result<(), std::io::Error> {
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let pid = std::process::id();
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_name = match path.file_name().and_then(|n| n.to_str()) {
        Some(name) => format!("{name}.{pid}.{seq}.tmp"),
        None => format!("write.{pid}.{seq}.tmp"),
    };
    let tmp_path = path.with_file_name(tmp_name);
    let write_res = (|| -> Result<(), std::io::Error> {
        let mut file = std::fs::File::create(&tmp_path)?;
        file.write_all(bytes.as_ref())?;
        file.sync_all()?;
        drop(file);
        std::fs::rename(&tmp_path, path)?;
        Ok(())
    })();
    if write_res.is_err() {
        let _ = std::fs::remove_file(&tmp_path);
    }
    write_res
}

/// Read a possibly BOM-prefixed JSON document with the shared 64 MiB limit.
///
/// The error only says what is wrong, for it can be shown to a player and stand in a log. Which file that is only the caller can say in
/// words that mean something to him.
pub fn read_json(path: &Path) -> Result<Option<Value>, String> {
    read_json_with(path, |text| serde_json::from_str(text))
}

/// Use a selective decoder without duplicating the file-size, BOM and error handling.
pub fn read_json_with<T>(
    path: &Path,
    decode: impl FnOnce(&str) -> serde_json::Result<T>,
) -> Result<Option<T>, String> {
    if !path.is_file() {
        return Ok(None);
    }
    if std::fs::metadata(path).map_err(|e| e.to_string())?.len() > 64 * 1024 * 1024 {
        return Err("数据文件超过 64 MiB。".into());
    }
    let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    decode(text.trim_start_matches('\u{feff}'))
        .map(Some)
        .map_err(|_| "JSON 格式无效。".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn resolve_dir_with_override_prefers_override_without_calling_fallback() {
        let overridden = Path::new("/srv/obsyc/custom");
        let resolved = resolve_dir_with_override(Some(overridden), || {
            Err("fallback should not be invoked when override is set".to_string())
        })
        .expect("override should take precedence");

        assert_eq!(resolved, overridden);
    }

    #[test]
    fn resolve_dir_with_override_uses_fallback_when_unset() {
        let resolved =
            resolve_dir_with_override(None, || Ok(PathBuf::from("/opt/obsyc/default")))
                .expect("fallback should resolve when override is unset");
        assert_eq!(resolved, PathBuf::from("/opt/obsyc/default"));

        let err = resolve_dir_with_override(None, || Err("missing default dir".to_string()));
        assert_eq!(err, Err("missing default dir".to_string()));
    }

    #[test]
    fn normalize_runtime_dir_collapses_dots_and_preserves_current_dir() {
        assert_eq!(
            normalize_runtime_dir(Path::new("/srv/app/./sub/../data")),
            PathBuf::from("/srv/app/data")
        );
        assert_eq!(normalize_runtime_dir(Path::new(".")), PathBuf::from("."));
    }

    #[test]
    fn why_a_file_does_not_read_does_not_say_which_one_it_is() {
        let dir = std::env::temp_dir().join(format!("obsyc-read-json-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for name in ["index.json", "100000001.json"] {
            std::fs::write(dir.join(name), "{").unwrap();
            assert_eq!(read_json(&dir.join(name)).unwrap_err(), "JSON 格式无效。");
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn write_atomic_handles_concurrent_writes_without_tmp_collision() {
        use std::sync::atomic::{AtomicU64, Ordering};
        use std::sync::{Arc, Barrier};

        static SEQ: AtomicU64 = AtomicU64::new(1);
        let dir = std::env::temp_dir().join(format!(
            "obsyc-write-atomic-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let target = Arc::new(dir.join("mxu-Obsyc.json"));
        let workers = 8usize;
        let barrier = Arc::new(Barrier::new(workers));
        let mut handles = Vec::with_capacity(workers);

        for idx in 0..workers {
            let target = Arc::clone(&target);
            let barrier = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                let payload = format!("{{\"worker\":{idx}}}");
                barrier.wait();
                for _ in 0..5 {
                    write_atomic(&target, &payload).unwrap();
                }
            }));
        }
        for handle in handles {
            handle.join().unwrap();
        }

        let final_content = std::fs::read_to_string(target.as_ref()).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&final_content).unwrap();
        assert!(parsed.get("worker").and_then(|v| v.as_u64()).is_some());

        let leftover_tmps: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
            .collect();
        assert!(leftover_tmps.is_empty(), "leftover tmp files: {leftover_tmps:?}");

        let _ = std::fs::remove_dir_all(&dir);
    }
}

//! ObsycFramework 动态库加载及可信状态，所有加载入口共用同一把锁。

use log::info;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use super::library_diagnostics::{self, FailureNotice};
use super::library_path::obsyc_library_filename;

/// Serialize SDK loading and failure reporting without borrowing unrelated instances.
#[derive(Default)]
pub struct Library(std::sync::Mutex<LibraryState>);

struct LoadedLibrary {
    path: PathBuf,
    version: String,
}

#[derive(Default)]
struct LibraryState {
    loaded: Option<LoadedLibrary>,
    last_error: Option<String>,
    failure_notice: Option<FailureNotice>,
    failure_reported: bool,
}

fn load_failed(library: &mut LibraryState, path: Option<&Path>, error: String) -> String {
    let message = match path {
        Some(path) => format!(
            "Failed to load ObsycFramework from {}: {}",
            path.display(),
            error
        ),
        None => format!("Failed to locate ObsycFramework: {}", error),
    };
    log::error!("{}", message);
    let failure = library_diagnostics::diagnose(path, &error);
    log::error!("ObsycFramework load diagnostics: {}", failure.details);
    set_vcredist_missing(failure.notice.recovery == "install_vcredist");
    library.last_error = Some(failure.notice.message.clone());
    library.failure_notice = Some(failure.notice.clone());
    if !library.failure_reported {
        library.failure_reported =
            obsyc_telemetry::capture_library_load_failure(path, &error, &failure.details);
    }
    failure.notice.message
}

fn not_loaded_error(library: &LibraryState) -> String {
    library
        .last_error
        .clone()
        .unwrap_or_else(|| "ObsycFramework library not loaded".to_string())
}

/// 标记是否检测到可能缺少 VC++ 运行库
static VCREDIST_MISSING: AtomicBool = AtomicBool::new(false);

/// 设置 VC++ 运行库缺失标记 (供内部调用)
fn set_vcredist_missing(missing: bool) {
    VCREDIST_MISSING.store(missing, Ordering::SeqCst);
}

/// 检查是否检测到 VC++ 运行库缺失（检查后自动清除标记）
pub fn check_vcredist_missing() -> bool {
    let missing = VCREDIST_MISSING.swap(false, Ordering::SeqCst);
    if missing {
        info!("VC++ runtime missing detected, notifying frontend");
    }
    missing
}

/// Reopen the native log after rotating files. The caller holds the rotation lock.
pub fn configure_logging(dir: &Path) -> Result<(), String> {
    std::panic::catch_unwind(|| obsyc_framework::configure_logging(&dir.to_string_lossy()))
        .map_err(|_| "ObsycGlobalSetOption(LogDir) panic".to_string())?
        .map_err(|error| error.to_string())
}

impl Library {
    pub fn load(&self, path: Option<PathBuf>) -> Result<String, String> {
        let mut library = self.0.lock().map_err(|e| e.to_string())?;
        if let Some(loaded) = &library.loaded {
            log::debug!("ObsycFramework already loaded from {:?}", loaded.path);
            return Ok(loaded.version.clone());
        }

        let path = match path
            .map(Ok)
            .unwrap_or_else(super::library_path::get_obsycfw_dir)
        {
            Ok(path) => path,
            Err(error) => return Err(load_failed(&mut library, None, error)),
        };
        let dll_path = if path.is_file()
            || path
                .file_name()
                .is_some_and(|name| name == obsyc_library_filename())
        {
            path
        } else {
            path.join(obsyc_library_filename())
        };

        #[cfg(windows)]
        if let Some(directory) = dll_path.parent() {
            if let Err(error) = winsafe::SetDllDirectory(Some(&directory.to_string_lossy())) {
                log::warn!("SetDllDirectoryW failed for {:?}: {}", directory, error);
            }
        }

        if let Err(error) = obsyc_framework::load_library(&dll_path) {
            return Err(load_failed(&mut library, Some(&dll_path), error));
        }

        // 只有动态库成功加载后才能调用 FFI，并提交可供查询的状态。
        let version = obsyc_framework::obsyc_version().to_string();
        log::info!(
            "ObsycFramework loaded from {:?}, version: {}",
            dll_path,
            version
        );
        library.loaded = Some(LoadedLibrary {
            path: dll_path,
            version: version.clone(),
        });
        library.last_error = None;
        library.failure_notice = None;
        set_vcredist_missing(false);
        Ok(version)
    }

    pub fn failure_notice(&self) -> Result<Option<FailureNotice>, String> {
        let library = self.0.lock().map_err(|e| e.to_string())?;
        Ok(library.failure_notice.clone())
    }

    /// 状态查询只读缓存，不调用尚未加载的动态库。
    pub fn initialized_version(&self) -> Result<Option<String>, String> {
        let library = self.0.lock().map_err(|e| e.to_string())?;
        Ok(library.loaded.as_ref().and_then(|loaded| {
            if loaded.version.is_empty() || loaded.version == "unknown" {
                None
            } else {
                Some(loaded.version.clone())
            }
        }))
    }

    /// 绑定在动态库未加载时调用任何 FFI 都会 panic；不依赖已有 Obsyc 对象的入口须先经此检查。
    pub fn ensure_loaded(&self) -> Result<(), String> {
        let library = self.0.lock().map_err(|e| e.to_string())?;
        if library.loaded.is_some() {
            Ok(())
        } else {
            Err(not_loaded_error(&library))
        }
    }

    pub fn version(&self) -> Result<String, String> {
        let library = self.0.lock().map_err(|e| e.to_string())?;
        match &library.loaded {
            Some(loaded) if !loaded.version.is_empty() && loaded.version != "unknown" => {
                Ok(loaded.version.clone())
            }
            Some(_) => Err("ObsycFramework version unavailable".to_string()),
            None => Err(not_loaded_error(&library)),
        }
    }

    /// 设置全局选项 - 保存调试图像（无 Tauri 依赖）
    pub fn set_save_draw(&self, enabled: bool) -> Result<bool, String> {
        self.ensure_loaded()?;
        obsyc_framework::set_save_draw(enabled)
            .map(|_| {
                info!("保存调试图像: {}", if enabled { "启用" } else { "禁用" });
                true
            })
            .map_err(|e| format!("设置保存调试图像失败: {}", e))
    }
}

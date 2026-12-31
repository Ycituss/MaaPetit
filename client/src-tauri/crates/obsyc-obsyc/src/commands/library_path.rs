use obsyc_storage::get_exe_directory;
use std::path::PathBuf;

#[cfg(debug_assertions)]
fn find_venv_obsycfw_dir(root: &std::path::Path, library: &str) -> Option<PathBuf> {
    for venv in [".venv", "venv"] {
        #[cfg(windows)]
        {
            let candidate = root.join(venv).join("Lib/site-packages/obsyc/bin");
            if candidate.join(library).is_file() {
                return Some(candidate);
            }
        }
        #[cfg(not(windows))]
        if let Ok(entries) = std::fs::read_dir(root.join(venv).join("lib")) {
            for entry in entries.flatten() {
                let candidate = entry.path().join("site-packages/obsyc/bin");
                if candidate.join(library).is_file() {
                    return Some(candidate);
                }
            }
        }
    }
    None
}

/// 获取可执行文件所在目录下的 obsycfw 子目录；
/// debug 构建下若缺少主动态库，按约定回退到 `.venv` 中 `uv sync` 安装的 `obsyc/bin`。
pub fn get_obsycfw_dir() -> Result<PathBuf, String> {
    let exe_dir = get_exe_directory()?;
    let default_dir = exe_dir.join("obsycfw");
    #[cfg(debug_assertions)]
    {
        let library = obsyc_library_filename();
        if !default_dir.join(library).is_file() {
            if let Some(venv_bin) = find_venv_obsycfw_dir(&exe_dir, library) {
                return Ok(venv_bin);
            }
        }
    }
    Ok(default_dir)
}

/// ObsycFramework 在当前平台的主动态库文件名。
pub fn obsyc_library_filename() -> &'static str {
    #[cfg(windows)]
    return "ObsycFramework.dll";
    #[cfg(target_os = "macos")]
    return "libObsycFramework.dylib";
    #[cfg(target_os = "linux")]
    return "libObsycFramework.so";
}

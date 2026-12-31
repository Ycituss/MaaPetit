use std::{
    env, fs,
    io::Write,
    path::{Component, Path, PathBuf},
};

use winsafe::{co::MB, prelude::*, HWND};

pub(super) fn select(install_dir: &Path) -> Result<PathBuf, String> {
    let local_app_data = env::var_os("LOCALAPPDATA").map(PathBuf::from);
    let program_files = ["ProgramFiles", "ProgramFiles(x86)", "ProgramW6432"]
        .into_iter()
        .filter_map(env::var_os)
        .map(PathBuf::from)
        .filter(|path| path.is_absolute())
        .collect::<Vec<_>>();
    select_in(install_dir, local_app_data.as_deref(), &program_files)
}

fn select_in(
    install_dir: &Path,
    local_app_data: Option<&Path>,
    program_files: &[PathBuf],
) -> Result<PathBuf, String> {
    let portable = install_dir.join("cache").join("webview_data");
    // 提权后的主进程能写入 Program Files，但 WebView2 子进程可能无法写入。
    let resolved = fs::canonicalize(install_dir).unwrap_or_else(|_| install_dir.to_path_buf());
    if !is_program_files(install_dir, program_files) && !is_program_files(&resolved, program_files)
    {
        match probe(&portable) {
            Ok(()) => return Ok(portable),
            Err(error) => eprintln!(
                "Portable WebView2 data directory {}: {error}",
                portable.display()
            ),
        }
    }

    let local_app_data = local_app_data
        .filter(|path| path.is_absolute())
        .ok_or_else(|| format!("{}: LOCALAPPDATA is unavailable", portable.display()))?;
    // 并行运行的安装实例需要独立的数据目录，避免争用同一份浏览器配置。
    let key = obsyc_core::single_instance::directory_key(&resolved);
    let fallback = local_app_data
        .join("Obsyc")
        .join("WebView2")
        .join(key)
        .join("webview_data");
    probe(&fallback).map_err(|error| format!("{}: {error}", fallback.display()))?;
    Ok(fallback)
}

fn is_program_files(path: &Path, roots: &[PathBuf]) -> bool {
    let first_dir = path.components().find_map(|component| match component {
        Component::Normal(name) => Some(name.to_string_lossy()),
        _ => None,
    });
    if first_dir.is_some_and(|name| {
        name.eq_ignore_ascii_case("Program Files")
            || name.eq_ignore_ascii_case("Program Files (x86)")
    }) {
        return true;
    }

    roots.iter().any(|root| {
        let root = fs::canonicalize(root).unwrap_or_else(|_| root.clone());
        let mut path_components = path.components();
        root.components().all(|component| {
            path_components.next().is_some_and(|next| {
                next.as_os_str()
                    .to_string_lossy()
                    .eq_ignore_ascii_case(&component.as_os_str().to_string_lossy())
            })
        })
    })
}

fn probe(path: &Path) -> std::io::Result<()> {
    fs::create_dir_all(path)?;
    let mut probe = tempfile::Builder::new()
        .prefix(".write-test-")
        .tempfile_in(path)?;
    probe.write_all(b"WebView2")?;
    probe.close()
}

pub(super) fn report_startup_error(detail: &str) {
    log::error!("WebView2 startup failed: {detail}");
    eprintln!("WebView2 startup failed: {detail}");
    if !obsyc_core::is_autostart() {
        let message = format!(
            "无法启动 WebView2。请确认数据目录可写，关闭 Obsyc 后重试。\n\nWebView2 could not start. Check that its data directory is writable, then restart Obsyc.\n\n{detail}"
        );
        let _ = HWND::NULL.MessageBox(&message, "Obsyc", MB::OK | MB::ICONERROR);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retains_portable_profile_and_cleans_up_write_probe() {
        let install = tempfile::tempdir().unwrap();
        let portable = install.path().join("cache/webview_data");
        fs::create_dir_all(&portable).unwrap();
        fs::write(portable.join("existing"), b"profile").unwrap();

        assert_eq!(select_in(install.path(), None, &[]).unwrap(), portable);
        assert_eq!(fs::read(portable.join("existing")).unwrap(), b"profile");
        assert_eq!(fs::read_dir(&portable).unwrap().count(), 1);
    }

    #[test]
    fn program_files_and_blocked_portable_paths_use_isolated_profiles() {
        let root = tempfile::tempdir().unwrap();
        let local = root.path().join("local");
        let program_files = root.path().join("program files (x86)");
        let protected = program_files.join("Obsyc");
        let roots = [program_files];
        let blocked = root.path().join("blocked");
        fs::create_dir_all(&protected).unwrap();
        fs::create_dir_all(blocked.join("cache")).unwrap();
        fs::write(blocked.join("cache/webview_data"), b"not a directory").unwrap();

        let protected_profile = select_in(&protected, Some(&local), &roots).unwrap();
        let blocked_profile = select_in(&blocked, Some(&local), &[]).unwrap();
        assert!(protected_profile.starts_with(&local));
        assert!(blocked_profile.starts_with(&local));
        assert_ne!(protected_profile, blocked_profile);
        assert!(!protected.join("cache/webview_data").exists());
        assert_eq!(
            select_in(&protected, Some(&local), &roots).unwrap(),
            protected_profile
        );
        assert!(select_in(&blocked, None, &[]).is_err());
    }

    #[test]
    fn recognizes_protected_and_custom_program_files_roots() {
        let roots = [PathBuf::from(r"C:\Custom Apps")];
        assert!(is_program_files(
            Path::new(r"E:\PROGRAM FILES\Obsyc"),
            &roots
        ));
        assert!(is_program_files(
            Path::new(r"c:\custom apps\Obsyc"),
            &roots
        ));
        assert!(!is_program_files(
            Path::new(r"C:\Custom Apps Backup\Obsyc"),
            &roots
        ));
        assert!(!is_program_files(
            Path::new(r"D:\Portable\Program Files\Obsyc"),
            &roots
        ));
    }
}

#![forbid(unsafe_code)]

use super::*;

/// 拒绝盘符根、UNC 根、相对路径与含 `.`/`..` 的路径，避免维护 CLI 把整盘 MXU* 项当成“当前安装”。
pub(super) fn is_unsafe_install_dir(path: &Path) -> bool {
    use std::path::Component;
    if !path.is_absolute() {
        return true;
    }
    let mut has_normal = false;
    for component in path.components() {
        match component {
            Component::Normal(_) => has_normal = true,
            Component::CurDir | Component::ParentDir => return true,
            Component::Prefix(_) | Component::RootDir => {}
        }
    }
    !has_normal
}

pub(super) const EXIT_OK: i32 = 0;
pub(super) const EXIT_RUNTIME_ERROR: i32 = 1;
#[cfg_attr(not(windows), allow(dead_code))]
pub(super) const EXIT_ELEVATION_SKIPPED: i32 = 2;
pub(super) const EXIT_CLI_USAGE: i32 = 64;

const MAINTENANCE_FLAGS: &[&str] = &[
    "--uninstall-cleanup",
    "--delete-schtasks-elevated",
    "--clear-credentials",
    "--preview-credential-cleanup",
];

#[derive(Debug, Parser)]
#[command(
    name = "Obsyc",
    about = "Obsyc maintenance CLI (uninstall cleanup & credential management)"
)]
struct MaintenanceCli {
    /// Clean up autostart Run keys, scheduled tasks, and optionally credentials for an installation directory
    #[arg(long)]
    uninstall_cleanup: bool,

    /// Internal elevated sub-mode: delete scheduled tasks belonging to --install-dir
    #[arg(long)]
    delete_schtasks_elevated: bool,

    /// Clear OS credential store entries (all entries standalone, or scoped to --project)
    #[arg(long)]
    clear_credentials: bool,

    /// Inspect the matching scope without changing any local or remote credentials
    #[arg(long, conflicts_with_all = ["clear_credentials","uninstall_cleanup","delete_schtasks_elevated"])]
    preview_credential_cleanup: bool,

    /// Target installation directory (required for --uninstall-cleanup and --delete-schtasks-elevated)
    #[arg(long)]
    install_dir: Option<PathBuf>,

    /// Explicit project name fallback for credential cleanup
    #[arg(long)]
    project: Option<String>,

    /// Skip UAC elevation when scheduled tasks require admin privileges (returns exit code 2 if tasks exist)
    #[arg(long)]
    no_elevation: bool,
}

fn has_maintenance_flag(args: &[OsString]) -> bool {
    args.iter().skip(1).any(|arg| {
        let s = arg.to_string_lossy();
        MAINTENANCE_FLAGS.iter().any(|flag| {
            s == *flag || (s.starts_with(flag) && s.as_bytes().get(flag.len()) == Some(&b'='))
        })
    })
}

/// 跨平台维护 CLI 入口（在 `init_cli()` 与 GUI/WebView2 初始化之前调用）。
///
/// 仅当命令行包含维护白名单标志时才接管解析与执行，返回 `Some(exit_code)`；
/// 普通 GUI 启动参数（含 `--autostart`、`-i`、`-q`、`-h`）直接返回 `None`。
pub fn maybe_run_maintenance_cli() -> Option<i32> {
    let args: Vec<OsString> = std::env::args_os().collect();
    maybe_run_maintenance_cli_from_args(&args)
}

pub(super) fn maybe_run_maintenance_cli_from_args(args: &[OsString]) -> Option<i32> {
    if !has_maintenance_flag(args) {
        return None;
    }

    let cli = match MaintenanceCli::try_parse_from(args) {
        Ok(parsed) => parsed,
        Err(err) => {
            use clap::error::ErrorKind;
            if matches!(
                err.kind(),
                ErrorKind::DisplayHelp | ErrorKind::DisplayVersion
            ) {
                let _ = err.print();
                return Some(EXIT_OK);
            }
            maintenance_note!("{err}");
            return Some(EXIT_CLI_USAGE);
        }
    };

    Some(execute_maintenance_cli(&cli))
}

pub(super) fn resolve_uninstall_project_name(
    install_dir: &Path,
    cli_project: Option<&str>,
) -> Option<String> {
    if let Some(name) = obsyc_config::read_interface_project_name(install_dir) {
        return Some(name);
    }
    cli_project
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

fn execute_maintenance_cli(cli: &MaintenanceCli) -> i32 {
    if cli.uninstall_cleanup && cli.delete_schtasks_elevated {
        maintenance_note!(
            "--uninstall-cleanup and --delete-schtasks-elevated cannot be used together"
        );
        return EXIT_CLI_USAGE;
    }

    if cli.delete_schtasks_elevated {
        if cli.clear_credentials {
            maintenance_note!(
                "--delete-schtasks-elevated cannot be combined with --clear-credentials"
            );
            return EXIT_CLI_USAGE;
        }
        let Some(install_dir) = cli
            .install_dir
            .as_deref()
            .filter(|p| !p.as_os_str().is_empty())
        else {
            maintenance_note!("--delete-schtasks-elevated requires a non-empty --install-dir");
            return EXIT_CLI_USAGE;
        };
        if is_unsafe_install_dir(install_dir) {
            maintenance_note!(
                "--delete-schtasks-elevated requires a valid non-root absolute --install-dir"
            );
            return EXIT_CLI_USAGE;
        }
        return run_delete_schtasks_elevated(install_dir);
    }

    if cli.uninstall_cleanup {
        let Some(install_dir) = cli
            .install_dir
            .as_deref()
            .filter(|p| !p.as_os_str().is_empty())
        else {
            maintenance_note!("--uninstall-cleanup requires a non-empty --install-dir");
            return EXIT_CLI_USAGE;
        };
        if is_unsafe_install_dir(install_dir) {
            maintenance_note!(
                "--uninstall-cleanup requires a valid non-root absolute --install-dir"
            );
            return EXIT_CLI_USAGE;
        }
        return run_uninstall_cleanup(
            install_dir,
            cli.project.as_deref(),
            cli.clear_credentials,
            cli.no_elevation,
        );
    }

    if cli.clear_credentials || cli.preview_credential_cleanup {
        if let Some(raw) = cli.project.as_deref() {
            let project = raw.trim();
            if project.is_empty() {
                maintenance_note!(
                    "--clear-credentials received an empty --project; refusing to clear every project"
                );
                return EXIT_CLI_USAGE;
            }
            return credential_action(Some(project), cli.preview_credential_cleanup);
        }
        if let Some(install_dir) = cli.install_dir.as_deref() {
            if install_dir.to_string_lossy().trim().is_empty() || is_unsafe_install_dir(install_dir)
            {
                maintenance_note!(
                    "--clear-credentials requires a valid non-root absolute --install-dir"
                );
                return EXIT_CLI_USAGE;
            }
            let Some(project) = resolve_uninstall_project_name(install_dir, None) else {
                maintenance_note!(
                    "--clear-credentials could not determine the project from interface.json; pass --project explicitly"
                );
                return EXIT_CLI_USAGE;
            };
            return credential_action(Some(&project), cli.preview_credential_cleanup);
        }
        return credential_action(None, cli.preview_credential_cleanup);
    }

    EXIT_CLI_USAGE
}

fn credential_action(project: Option<&str>, preview: bool) -> i32 {
    let scope = if project.is_some() {
        "the selected project across all installations"
    } else {
        "ALL projects and directory bindings under this service"
    };
    maintenance_note!("Scope: {scope} for the current OS user. Removing config keys can lock other copies and historical backups. Remote tokens and paired devices are not revoked.");
    if preview {
        maintenance_note!("Preview only. Nothing will be removed.");
        return match obsyc_config::preview_os_credentials(project) {
            Ok((matched, fallback)) => {
                maintenance_note!("Matched {matched} stored entries. Cleanup also attempts {fallback} known keys not listed. Other installations cannot be counted.");
                EXIT_OK
            }
            Err(_) => {
                maintenance_note!(
                    "Credential inventory unavailable. Counts unknown. Nothing removed."
                );
                EXIT_RUNTIME_ERROR
            }
        };
    }
    match obsyc_config::clear_os_credentials(project) {
        Ok(report) => {
            maintenance_note!(
                "Cleared {} enumerated and {} fallback credential entries",
                report.enumerated_deleted.len(),
                report.fallback_attempted.len()
            );
            EXIT_OK
        }
        Err(err) => {
            maintenance_note!("Failed to clear credentials: {err}");
            EXIT_RUNTIME_ERROR
        }
    }
}

fn run_uninstall_cleanup(
    install_dir: &Path,
    cli_project: Option<&str>,
    clear_credentials: bool,
    no_elevation: bool,
) -> i32 {
    let mut exit_code = EXIT_OK;

    #[cfg(windows)]
    {
        let install_dir_str = install_dir.to_string_lossy();
        if let Err(err) = cleanup_hkcu_run_keys_for_install_dir(&install_dir_str) {
            maintenance_note!("Failed to clean HKCU Run keys: {err}");
            exit_code = EXIT_RUNTIME_ERROR;
        }

        match cleanup_schtasks_for_uninstall(install_dir, no_elevation) {
            Ok(EXIT_OK) => {}
            Ok(EXIT_ELEVATION_SKIPPED) => {
                if exit_code == EXIT_OK {
                    exit_code = EXIT_ELEVATION_SKIPPED;
                }
            }
            Ok(other) => {
                if exit_code == EXIT_OK {
                    exit_code = other;
                }
            }
            Err(err) => {
                maintenance_note!("Failed to clean scheduled tasks: {err}");
                exit_code = EXIT_RUNTIME_ERROR;
            }
        }
    }

    #[cfg(not(windows))]
    {
        let _ = no_elevation;
    }

    if clear_credentials {
        match resolve_uninstall_project_name(install_dir, cli_project) {
            Some(project) => {
                if let Err(err) = obsyc_config::clear_os_credentials(Some(&project)) {
                    maintenance_note!("Failed to clear credentials for project '{project}': {err}");
                    exit_code = EXIT_RUNTIME_ERROR;
                }
            }
            None => {
                maintenance_note!(
                    "Warning: skipping credential cleanup because project name could not be determined from interface.json or --project"
                );
                exit_code = EXIT_RUNTIME_ERROR;
            }
        }
    }

    exit_code
}

fn run_delete_schtasks_elevated(install_dir: &Path) -> i32 {
    #[cfg(windows)]
    {
        let install_dir_str = install_dir.to_string_lossy();
        match delete_owned_mxu_tasks(&install_dir_str) {
            Ok(_) => EXIT_OK,
            Err(err) => {
                maintenance_note!("Failed to delete scheduled tasks: {err}");
                EXIT_RUNTIME_ERROR
            }
        }
    }

    #[cfg(not(windows))]
    {
        let _ = install_dir;
        EXIT_OK
    }
}

#[cfg(test)]
mod preview_tests {
    use super::MaintenanceCli;
    use clap::{error::ErrorKind, Parser};

    #[test]
    fn preview_refuses_every_destructive_mode_at_parse_time() {
        for switch in [
            "--clear-credentials",
            "--uninstall-cleanup",
            "--delete-schtasks-elevated",
        ] {
            let result = MaintenanceCli::try_parse_from([
                "Obsyc",
                "--preview-credential-cleanup",
                switch,
            ]);
            assert_eq!(result.unwrap_err().kind(), ErrorKind::ArgumentConflict);
        }
    }
}

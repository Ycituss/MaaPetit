// Prevents additional console window on Windows in release, DO NOT REMOVE!!
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

#[cfg(target_os = "windows")]
mod webview2;

fn main() {
    obsyc_web::publication::run_agent_store();
    #[cfg(target_os = "windows")]
    if let Some(code) = obsyc_platform::run_mouse_guard_cli() {
        std::process::exit(code);
    }

    if let Some(code) = mxu_lib::maybe_run_maintenance_cli() {
        std::process::exit(code);
    }

    let cli = mxu_lib::init_cli();

    // 若本次启动由应用内重启（restart_app / restart_as_admin）拉起，先等待旧进程退出再探测单实例锁。
    let replace_pid = obsyc_core::get_replace_pid();
    // 单线程启动早期清理交接环境变量，避免被后续 Agent / 外部动作子进程继承。
    if std::env::var_os(obsyc_core::single_instance::REPLACE_PID_ENV).is_some() {
        std::env::remove_var(obsyc_core::single_instance::REPLACE_PID_ENV);
    }
    obsyc_core::single_instance::wait_for_replaced_process(replace_pid);

    // 提权与 WebView2 检测前快速探测：若同目录已有实例在运行，直接跨权限唤醒并退出，避免重复弹 UAC。
    if let Ok(data_dir) = obsyc_storage::get_app_data_dir() {
        if obsyc_core::single_instance::try_notify_existing(&data_dir, cli.autostart) {
            std::process::exit(0);
        }
    }

    #[cfg(target_os = "windows")]
    {
        if let Ok(webview2_runtime_dir) = webview2::get_webview2_runtime_dir() {
            if webview2_runtime_dir.join("msedgewebview2.exe").is_file() {
                std::env::set_var("WEBVIEW2_BROWSER_EXECUTABLE_FOLDER", &webview2_runtime_dir);
            }
        }

        // 已有本地运行时时跳过检测，否则检测系统安装或自动下载
        if std::env::var_os("WEBVIEW2_BROWSER_EXECUTABLE_FOLDER").is_none()
            && !webview2::ensure_webview2()
        {
            std::process::exit(1);
        }

        // 启动时自动请求管理员权限：如果当前不是管理员，则自提权重启并退出当前进程
        // 说明：用户在 UAC 对话框中取消时，ShellExecuteEx 会返回 Err，此时继续以普通权限启动。
        // 调试模式下不请求管理员权限，方便开发调试
        if !cfg!(debug_assertions) && !mxu_lib::is_elevated() {
            let exe_path = match std::env::current_exe() {
                Ok(p) => p,
                Err(_) => {
                    // 获取路径失败就按普通权限继续
                    mxu_lib::run();
                    return;
                }
            };

            use winsafe::co::{SEE_MASK, SW};
            use winsafe::{ShellExecuteEx, SHELLEXECUTEINFO};

            let params = format_windows_args(
                std::env::args_os()
                    .skip(1)
                    .map(|arg| arg.to_string_lossy().into_owned()),
            );
            let result = ShellExecuteEx(&SHELLEXECUTEINFO {
                file: &exe_path.to_string_lossy(),
                parameters: params.as_deref(),
                verb: Option::from("runas"),
                show: SW::SHOWNORMAL,
                mask: SEE_MASK::NOASYNC | SEE_MASK::FLAG_NO_UI,
                ..Default::default()
            });

            if result.is_ok() {
                // 新的管理员进程已启动，退出当前普通权限进程
                std::process::exit(0);
            }
        }
    }

    mxu_lib::run()
}

/// 按 Windows `CommandLineToArgvW` / MSVC CRT 规则转义单个命令行参数。
#[cfg(any(target_os = "windows", test))]
fn quote_windows_arg(arg: &str) -> String {
    if arg.is_empty() {
        return "\"\"".to_string();
    }
    if !arg.contains([' ', '\t', '\n', '\x0b', '"']) {
        return arg.to_string();
    }

    let mut out = String::with_capacity(arg.len() + 2);
    out.push('"');
    let mut backslashes = 0usize;
    for ch in arg.chars() {
        match ch {
            '\\' => backslashes += 1,
            '"' => {
                out.extend(std::iter::repeat_n('\\', backslashes * 2 + 1));
                backslashes = 0;
                out.push('"');
            }
            _ => {
                out.extend(std::iter::repeat_n('\\', backslashes));
                backslashes = 0;
                out.push(ch);
            }
        }
    }
    out.extend(std::iter::repeat_n('\\', backslashes * 2));
    out.push('"');
    out
}

/// 将参数序列拼装为 Windows `ShellExecuteEx` 参数字符串；无参数时返回 `None`。
#[cfg(any(target_os = "windows", test))]
fn format_windows_args<I, S>(args: I) -> Option<String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut iter = args.into_iter();
    let first = iter.next()?;
    let mut cmdline = quote_windows_arg(first.as_ref());
    for arg in iter {
        cmdline.push(' ');
        cmdline.push_str(&quote_windows_arg(arg.as_ref()));
    }
    Some(cmdline)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_windows_args_returns_none_when_empty() {
        assert_eq!(format_windows_args(std::iter::empty::<&str>()), None);
    }

    #[test]
    fn format_windows_args_preserves_simple_flags() {
        assert_eq!(
            format_windows_args(["--autostart", "--quit-after-run"]),
            Some("--autostart --quit-after-run".to_string())
        );
    }

    #[test]
    fn format_windows_args_quotes_values_with_whitespace() {
        assert_eq!(
            format_windows_args(["--instance", "日常 刷图", "--quit-after-run"]),
            Some("--instance \"日常 刷图\" --quit-after-run".to_string())
        );
        assert_eq!(
            format_windows_args(["--instance", ""]),
            Some("--instance \"\"".to_string())
        );
        assert_eq!(quote_windows_arg("a\tb"), "\"a\tb\"");
        assert_eq!(quote_windows_arg("a\nb"), "\"a\nb\"");
        assert_eq!(quote_windows_arg("a\x0bb"), "\"a\x0bb\"");
    }

    #[test]
    fn quote_windows_arg_escapes_quotes_backslashes_and_empty() {
        assert_eq!(quote_windows_arg(""), "\"\"");
        assert_eq!(quote_windows_arg(r#"a"b"#), r#""a\"b""#);
        assert_eq!(quote_windows_arg(r#""quoted""#), r#""\"quoted\"""#);
        assert_eq!(quote_windows_arg(r"C:\dir\"), r"C:\dir\");
        assert_eq!(quote_windows_arg(r"C:\my dir\"), r#""C:\my dir\\""#);
        assert_eq!(quote_windows_arg(r#"C:\dir\"x"#), r#""C:\dir\\\"x""#);
        assert_eq!(quote_windows_arg(r#"C:\dir\\"x"#), r#""C:\dir\\\\\"x""#);
    }
}

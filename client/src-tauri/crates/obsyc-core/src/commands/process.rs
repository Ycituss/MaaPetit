//! Child launch, cancellation and reaping for the host.
use log::info;
use std::{path::Path, time::Duration};
/// 运行程序并等待其退出
pub async fn run_and_wait(file_path: String) -> Result<i32, String> {
    info!("run_and_wait: {}", file_path);

    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        use std::process::Command;
        let status = Command::new(&file_path)
            .creation_flags(0x0800_0000)
            .status()
            .map_err(|e| format!("Failed to run file: {}", e))?;

        let exit_code = status.code().unwrap_or(-1);
        info!("run_and_wait finished with exit code: {}", exit_code);
        Ok(exit_code)
    }

    #[cfg(not(windows))]
    {
        let _ = file_path;
        Err("run_and_wait is only supported on Windows".to_string())
    }
}

/// 根据窗口句柄获取对应进程的可执行文件路径
pub fn get_process_path_from_hwnd(hwnd: u64) -> Result<String, String> {
    #[cfg(windows)]
    {
        use winsafe::co::{PROCESS, PROCESS_NAME};
        use winsafe::{HPROCESS, HWND};

        if hwnd == 0 {
            return Err("Invalid window handle (null)".to_string());
        }

        let hwnd = unsafe { HWND::from_ptr(hwnd as *mut _) };
        let (_, pid) = hwnd.GetWindowThreadProcessId();

        if pid == 0 {
            return Err("PID is 0".to_string());
        }

        let process = HPROCESS::OpenProcess(PROCESS::QUERY_LIMITED_INFORMATION, false, pid)
            .map_err(|e| format!("OpenProcess failed: {}", e))?;

        let path = process
            .QueryFullProcessImageName(PROCESS_NAME::WIN32)
            .map_err(|e| format!("QueryFullProcessImageName failed: {}", e))?;

        info!(
            "get_process_path_from_hwnd: hwnd={} pid={} path={}",
            hwnd, pid, path
        );
        Ok(path)
    }

    #[cfg(not(windows))]
    {
        let _ = hwnd;
        Err("This command is only available on Windows".to_string())
    }
}

/// 执行前置动作（无 Tauri 依赖）
pub async fn run_action(
    stop: obsyc_obsyc::StopSignal,
    instance_id: String,
    program: String,
    args: String,
    cwd: Option<String>,
    wait_for_exit: bool,
    use_cmd: Option<bool>,
) -> Result<i32, String> {
    let use_cmd = use_cmd.unwrap_or(false);

    obsyc_config::reject_sealed_payload(&program)?;
    obsyc_config::reject_sealed_payload(&args)?;

    info!(
        "run_action: instance_id={}, wait={}, use_cmd={}",
        instance_id, wait_for_exit, use_cmd
    );

    // 使用 shell 语义解析参数至数组（支持引号）
    let args_vec: Vec<String> = if args.trim().is_empty() {
        vec![]
    } else {
        shell_words::split(&args).map_err(|e| format!("Failed to parse args: {}", e))?
    };

    let cmd = obsyc_platform::build_launch_command(&program, &args_vec, use_cmd);

    let policy = if wait_for_exit {
        Wait::DetachOnStop
    } else {
        Wait::Detached
    };
    launch(cmd, &program, cwd.as_deref(), policy, stop).await
}

/// 执行 PI v2.7.0 pretask（预任务）外部程序核心实现（无 Tauri 依赖），在连接 Controller 前调用。
///
/// 与 `run_action` 不同：`args` 直接以数组形式传入，不做 shell 分词，从而完整保留
/// 由 option 序列化得到的单行紧凑 JSON 参数（含引号、花括号）。始终等待进程退出，
/// 等待期间只观察本轮运行的取消信号。
pub async fn run_pretask(
    stop: obsyc_obsyc::StopSignal,
    instance_id: String,
    program: String,
    args: Vec<String>,
    cwd: Option<String>,
    cancel_on_stop: Option<bool>,
) -> Result<i32, String> {
    info!(
        "run_pretask: instance_id={}, argument_count={}",
        instance_id,
        args.len()
    );
    obsyc_config::reject_sealed_payload(&program)?;
    for arg in &args {
        obsyc_config::reject_sealed_payload(arg)?;
    }

    // Windows 下相对可执行路径会相对“父进程当前目录”解析，而非下方设置的 `current_dir`，
    // 因此必须先基于 cwd 把相对 exec（如 `agent/go-service`）拼成绝对路径，复用 Agent
    // 启动时相同的解析逻辑，避免出现“系统找不到指定的路径 (os error 3)”。
    let resolved_program = match cwd {
        Some(ref dir) => obsyc_obsyc::resolve_agent_exec_path(&program, dir)
            .to_string_lossy()
            .into_owned(),
        None => program.clone(),
    };

    #[cfg_attr(not(any(windows, target_os = "macos")), allow(unused_mut))]
    let mut cmd = obsyc_platform::build_launch_command(&resolved_program, &args, false);
    #[cfg(target_os = "macos")]
    cmd.env("OBSYC_DATA_DIR", obsyc_storage::get_app_data_dir()?);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }

    let policy = if cancel_on_stop.unwrap_or(false) {
        Wait::KillOnStop
    } else {
        Wait::DetachOnStop
    };
    launch(cmd, &program, cwd.as_deref(), policy, stop).await
}

enum Wait {
    Detached,
    DetachOnStop,
    KillOnStop,
}

fn reap(mut child: std::process::Child) {
    std::thread::spawn(move || {
        let _ = child.wait();
    });
}

async fn launch(
    mut cmd: std::process::Command,
    program: &str,
    cwd: Option<&str>,
    policy: Wait,
    stop: obsyc_obsyc::StopSignal,
) -> Result<i32, String> {
    if let Some(dir) = cwd
        .map(Path::new)
        .or_else(|| Path::new(program).parent().filter(|dir| dir.exists()))
    {
        cmd.current_dir(dir);
    }
    if stop.requested() {
        return Err("MXU_PRE_ACTION_CANCELLED".into());
    }
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Failed to run {program}: {e}"))?;
    if matches!(policy, Wait::Detached) {
        reap(child);
        return Ok(0);
    }
    loop {
        if let Some(status) = child
            .try_wait()
            .map_err(|e| format!("Failed to wait for {program}: {e}"))?
        {
            return Ok(status.code().unwrap_or(-1));
        }
        if stop.requested() {
            if matches!(policy, Wait::KillOnStop) {
                // The launcher owns only the prerequisite, never the game it opened.
                let _ = child.kill();
            }
            reap(child);
            return Err("MXU_PRE_ACTION_CANCELLED".into());
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

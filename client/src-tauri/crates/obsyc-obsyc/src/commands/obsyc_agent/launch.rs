#![forbid(unsafe_code)]

use super::*;

/// 判断给定 child_exec 是否是“裸命令名”（仅包含单个普通组件且不含路径分隔符）。
///
/// 例如 `python` / `node` / `git` 返回 true，`./agent.py` / `subdir/tool` 返回 false。
fn is_bare_command(child_exec: &str, path: &Path) -> bool {
    // `python/`、`python\` 这类带分隔符输入应视为路径而非裸命令。
    if child_exec.contains('/') || child_exec.contains('\\') {
        return false;
    }

    let mut components = path.components();
    matches!(components.next(), Some(Component::Normal(_))) && components.next().is_none()
}

/// child_exec 的解析类别。
enum ChildExecKind {
    Empty,
    BareCommand,
    RelativePath,
    AbsoluteOrPrefixedPath,
}

/// 对 child_exec 做一次统一分类，供后续路径解析逻辑复用。
fn classify_child_exec(child_exec: &str) -> ChildExecKind {
    if child_exec.is_empty() {
        return ChildExecKind::Empty;
    }

    let path = Path::new(child_exec);
    let first = path.components().next();

    if is_bare_command(child_exec, path) {
        return ChildExecKind::BareCommand;
    }

    // 根目录路径（如 /usr/bin/python 或 \Windows\System32）不拼接 cwd。
    if matches!(first, Some(Component::RootDir)) {
        return ChildExecKind::AbsoluteOrPrefixedPath;
    }

    // Windows 盘符前缀（如 C:python.exe / C:\Python\python.exe）不拼接 cwd
    if matches!(first, Some(Component::Prefix(_))) {
        return ChildExecKind::AbsoluteOrPrefixedPath;
    }

    // 其余都视作相对路径（如 ./x、../x、subdir/x）。
    ChildExecKind::RelativePath
}

/// 解析 agent 可执行入口路径：
/// - 空字符串 child_exec -> 原样返回（不拼接 cwd、不做规范化）
/// - 裸命令名（如 `python` / `node`）-> 原样返回，由系统 PATH 解析
/// - 相对路径型 child_exec -> 先基于 cwd 拼接，再通过 `normalize_path` 规范化
/// - 绝对路径 / 带盘符前缀路径 -> 不拼接 cwd，但会通过 `normalize_path` 规范化
///
/// 供 Agent 启动与 pretask 执行共用，确保相对入口的解析行为一致：Windows 下相对
/// 可执行路径会相对“父进程当前目录”而非子进程 `current_dir` 解析，因此必须在拼好
/// 绝对路径后再交给 `Command`，否则会出现“系统找不到指定的路径 (os error 3)”。
fn resolve_child_exec_path(child_exec: &str, cwd: &str) -> PathBuf {
    match classify_child_exec(child_exec) {
        // 空字符串由上层提前校验；这里保守返回原值，避免误拼 cwd。
        ChildExecKind::Empty => PathBuf::from(child_exec),
        // 裸命令名（例如 python / node）直接走 PATH，不做路径规范化。
        ChildExecKind::BareCommand => PathBuf::from(child_exec),
        ChildExecKind::RelativePath => {
            let joined = Path::new(cwd).join(child_exec);
            normalize_path(&joined.to_string_lossy())
        }
        ChildExecKind::AbsoluteOrPrefixedPath => normalize_path(child_exec),
    }
}

/// 判断 child_exec 是否指向 Windows 便携包内置 Python（例如 `./python/python.exe`）。
///
/// 该路径只在 Windows 发布包中存在；Linux/macOS 上需要解析到本机解释器。
#[cfg(not(windows))]
fn is_windows_bundled_python_exec(child_exec: &str) -> bool {
    if !matches!(classify_child_exec(child_exec), ChildExecKind::RelativePath) {
        return false;
    }
    let Some(name) = Path::new(child_exec)
        .file_name()
        .and_then(|name| name.to_str())
    else {
        return false;
    };
    let lower = name.to_ascii_lowercase();
    lower.starts_with("python") && lower.ends_with(".exe")
}

#[cfg(not(windows))]
pub(super) fn resolve_agent_exec_path_with_env(
    child_exec: &str,
    cwd: &str,
    env_python: Option<&str>,
) -> PathBuf {
    let resolved = resolve_child_exec_path(child_exec, cwd);
    if !is_windows_bundled_python_exec(child_exec) || resolved.is_file() {
        return resolved;
    }
    if let Some(value) = env_python.map(str::trim).filter(|value| !value.is_empty()) {
        return resolve_child_exec_path(value, cwd);
    }
    let root = Path::new(cwd);
    for candidate in [
        "python/bin/python3",
        "python/bin/python",
        ".venv/bin/python3",
        "venv/bin/python3",
    ] {
        let path = root.join(candidate);
        if path.is_file() {
            return path;
        }
    }
    PathBuf::from("python3")
}

/// 解析 Agent 与预任务共用的解释器。
///
/// 在 `child_exec` 指向
/// Windows 便携包内置 Python 且该路径不存在时，依次回退到：
/// `OBSYC_PYTHON` → `cwd/python/bin/python3` → `cwd/python/bin/python`
/// → `cwd/.venv/bin/python3` → `cwd/venv/bin/python3` → PATH 中的 `python3`。
/// 自定义路径与裸命令保持原样透传。
#[cfg(not(windows))]
pub fn resolve_agent_exec_path(child_exec: &str, cwd: &str) -> PathBuf {
    let env_python = std::env::var("OBSYC_PYTHON").ok();
    resolve_agent_exec_path_with_env(child_exec, cwd, env_python.as_deref())
}

/// Agent 与预任务在 Windows release 构建中使用配置的可执行文件；
/// debug 构建在缺少便携包 `./python/python.exe` 时按约定回退到 `.venv/Scripts/python.exe`。
#[cfg(windows)]
pub fn resolve_agent_exec_path(child_exec: &str, cwd: &str) -> PathBuf {
    let resolved = resolve_child_exec_path(child_exec, cwd);
    #[cfg(debug_assertions)]
    if !resolved.is_file()
        && matches!(classify_child_exec(child_exec), ChildExecKind::RelativePath)
        && is_python_executable(&resolved)
    {
        let root = Path::new(cwd);
        for candidate in [".venv/Scripts/python.exe", "venv/Scripts/python.exe"] {
            let path = normalize_path(&root.join(candidate).to_string_lossy());
            if path.is_file() {
                return path;
            }
        }
    }
    resolved
}

/// Windows Application Control policy rejection (Smart App Control).
///
/// `CreateProcess` returns this when an executable is blocked as untrusted.
/// Typical message: "An Application Control policy has blocked this file."
#[cfg(windows)]
const WINDOWS_ERROR_APPLICATION_CONTROL_BLOCKED: i32 = 4551;

fn agent_spawn_hint_tag(error: &std::io::Error) -> Option<&'static str> {
    if error.kind() == std::io::ErrorKind::NotFound {
        return Some(" [[hint:spawn_file_not_found]]");
    }
    #[cfg(windows)]
    if error.raw_os_error() == Some(WINDOWS_ERROR_APPLICATION_CONTROL_BLOCKED) {
        return Some(" [[hint:spawn_app_control]]");
    }
    None
}

/// Agent 连接默认超时（毫秒）。ObsycFramework 里 `-1` 表示无限等待，会让任务永久卡在启动阶段。
pub(super) const DEFAULT_AGENT_CONNECT_TIMEOUT_MS: i64 = 60_000;

// Killing an unconnected child does not interrupt ObsycFramework's socket poll.
// Wait for the bundled server outside the SDK, then bound only the final IPC exchange.
pub(super) fn wait_for_agent_ready(
    ready: &std::sync::mpsc::Receiver<()>,
    stop: &crate::StopSignal,
    budget: Duration,
) -> Result<i64, &'static str> {
    let start = Instant::now();
    loop {
        if stop.requested() {
            return Err("MXU_PRE_ACTION_CANCELLED");
        }
        let remaining = budget.saturating_sub(start.elapsed());
        if remaining.is_zero() {
            return Err("等待 Agent 服务就绪超时");
        }
        match ready.recv_timeout(remaining.min(Duration::from_millis(50))) {
            Ok(()) => {
                let left = budget.saturating_sub(start.elapsed());
                return Ok(left.as_millis().clamp(1, 2_000) as i64);
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue,
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                return Err("Agent 在服务就绪前已关闭输出");
            }
        }
    }
}

/// 运行时自检超时：加载依赖 DLL 是毫秒级操作，10 秒足以覆盖冷启动与安全软件首次扫描。
const AGENT_RUNTIME_PROBE_TIMEOUT: Duration = Duration::from_secs(10);

/// 把 `agent.timeout` 收敛成有限值：未配置（`None`）、无限等待（`-1`）以及 `0`/其他非正值
/// 一律回落到默认超时，避免把非法配置直接透传给底层变成无限等待。
pub(super) fn effective_connect_timeout(configured: Option<i64>) -> i64 {
    match configured {
        Some(ms) if ms > 0 => ms,
        _ => DEFAULT_AGENT_CONNECT_TIMEOUT_MS,
    }
}

/// 只有内置 Python（`python.exe` / `python3.12.exe`）才做运行时自检，自定义 `child_exec` 不干预。
#[cfg(windows)]
pub(super) fn is_python_executable(exec_path: &Path) -> bool {
    let Some(name) = exec_path.file_name().and_then(|name| name.to_str()) else {
        return false;
    };
    let lower = name.to_ascii_lowercase();
    lower.starts_with("python") && lower.ends_with(".exe")
}

/// Python 解释器（Windows 便携包或 Unix 系统解释器）才做运行时自检。
///
/// Unix 上接受 `python` / `python3` / `python3.12`，拒绝 `python3.so`、`python3.dll`
/// 这类同名库文件与 `python3.12-config` 这类脚本。
#[cfg(not(windows))]
pub(super) fn is_python_executable(exec_path: &Path) -> bool {
    let Some(name) = exec_path.file_name().and_then(|name| name.to_str()) else {
        return false;
    };
    let lower = name.to_ascii_lowercase();
    let Some(rest) = lower.strip_prefix("python") else {
        return false;
    };
    rest.is_empty()
        || rest
            .split('.')
            .all(|part| !part.is_empty() && part.chars().all(|ch| ch.is_ascii_digit()))
}

/// 自检失败时单独落一份日志，避免与子进程输出日志互相覆盖。
fn write_runtime_probe_log(agent_index: usize, exec_path: &Path, cwd: &str, detail: &str) {
    let log_dir = get_logs_dir();
    // 首次启动（尚未创建过任何日志）时目录可能不存在，先确保可写再落盘。
    let _ = std::fs::create_dir_all(&log_dir);
    let path = log_dir.join(format!("mxu-agent-{}-probe.log", agent_index));
    let mut content = String::new();
    content.push_str(&format!("exec={:?} cwd={}\n", exec_path, cwd));
    content.push_str(detail);
    content.push('\n');
    let _ = std::fs::write(&path, content);
}

/// 对内置解释器做一次最小探活：`python -c "import sys;sys.stdout.write(sys.version)"`。
///
/// 依赖 DLL 缺失时 `CreateProcess` 仍会成功返回，但子进程随即以加载器错误退出（常见 `0xC0000135`），
/// stdout / stderr 都是空的；若继续 `AgentClient::connect`，只会无限等待且日志里一个字都没有。
pub(super) fn probe_agent_runtime(
    exec_path: &Path,
    cwd: &str,
    stop: &crate::StopSignal,
) -> Result<(), String> {
    if stop.requested() {
        return Err("MXU_PRE_ACTION_CANCELLED".into());
    }
    #[cfg(windows)]
    let mut probe = {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x08000000;
        let mut command = Command::new(exec_path);
        command.creation_flags(CREATE_NO_WINDOW);
        command
    };

    #[cfg(not(windows))]
    let mut probe = Command::new(exec_path);

    probe
        .args(["-c", "import sys;sys.stdout.write(sys.version)"])
        .current_dir(cwd)
        .env("PYTHONIOENCODING", "utf-8")
        .env("PYTHONUTF8", "1")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = probe
        .spawn()
        .map_err(|err| format!("无法执行 {}：{}", exec_path.display(), err))?;

    // 先并发排空两条管道：如果等子进程结束再读取，损坏环境在初始化 site 时向 stderr
    // 刷出大量警告/堆栈会写满管道缓冲区，让子进程卡在写入上，最终被误判为「被安全软件拦截」。
    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();
    let stdout_reader = thread::spawn(move || read_probe_pipe(stdout_pipe));
    let stderr_reader = thread::spawn(move || read_probe_pipe(stderr_pipe));

    let started = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {
                if stop.requested() || started.elapsed() >= AGENT_RUNTIME_PROBE_TIMEOUT {
                    let _ = child.kill();
                    let _ = child.wait();
                    let _ = stdout_reader.join();
                    let _ = stderr_reader.join();
                    if stop.requested() {
                        return Err("MXU_PRE_ACTION_CANCELLED".into());
                    }
                    let timeout_msg = if cfg!(windows) {
                        format!(
                            "内置 Python 自检超时（{} 秒无响应），可能被安全软件拦截",
                            AGENT_RUNTIME_PROBE_TIMEOUT.as_secs()
                        )
                    } else {
                        format!(
                            "Python 解释器自检超时（{} 秒无响应）",
                            AGENT_RUNTIME_PROBE_TIMEOUT.as_secs()
                        )
                    };
                    return Err(timeout_msg);
                }
                thread::sleep(Duration::from_millis(10));
            }
            Err(err) => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = stdout_reader.join();
                let _ = stderr_reader.join();
                return Err(format!("Python 解释器自检失败：{}", err));
            }
        }
    };

    let stdout = stdout_reader.join().unwrap_or_default();
    let stderr = stderr_reader.join().unwrap_or_default();
    classify_runtime_probe(status.code(), status.success(), &stdout, &stderr)
}

/// 读完一条子进程管道：进程退出后写端关闭，`read_to_end` 自然返回。
fn read_probe_pipe<R: Read>(pipe: Option<R>) -> String {
    let Some(mut pipe) = pipe else {
        return String::new();
    };
    let mut buffer = Vec::new();
    let _ = pipe.read_to_end(&mut buffer);
    String::from_utf8_lossy(&buffer).into_owned()
}

/// `Option<i32>` 的 `{:?}` 会打印成 `Some(1)`，面向用户统一成纯数字或「未知」。
fn describe_exit_code(exit_code: Option<i32>) -> String {
    exit_code.map_or_else(|| "未知".to_string(), |code| code.to_string())
}

/// stderr 常以 `Traceback (most recent call last):` 开头，真正的结论在最后一行；
/// 优先取最后一条像异常的行（`XxxError: ...`），否则退回最后一行非空内容。
fn summarize_probe_stderr(stderr: &str, stdout: &str) -> String {
    let last_non_empty = |text: &str| {
        text.lines()
            .rev()
            .map(str::trim)
            .find(|line| !line.is_empty())
            .map(str::to_string)
    };

    if let Some(line) = stderr
        .lines()
        .rev()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .find(|line| looks_like_exception(line))
    {
        return line.to_string();
    }
    if let Some(line) = last_non_empty(stderr) {
        return line;
    }
    stdout.trim().to_string()
}

/// 判断一行是否形如 `ImportError: No module named 'obsyc'` / `SystemExit: 1`。
fn looks_like_exception(line: &str) -> bool {
    let Some((kind, _)) = line.split_once(':') else {
        return false;
    };
    let kind = kind.trim();
    kind.chars()
        .next()
        .is_some_and(|ch| ch.is_ascii_uppercase())
        && (kind.ends_with("Error") || kind.ends_with("Exception") || kind.ends_with("Exit"))
}

/// 解释器自检结果判定，单独拆出便于单测覆盖。
pub(super) fn classify_runtime_probe(
    exit_code: Option<i32>,
    success: bool,
    stdout: &str,
    stderr: &str,
) -> Result<(), String> {
    let stdout = stdout.trim();
    let stderr = stderr.trim();

    // 零输出 + 非 0 退出码 = 典型的依赖库加载失败，读不到任何 Python 层报错。
    if stdout.is_empty() && stderr.is_empty() {
        let hint = if cfg!(windows) {
            "常见原因是解压不完整或依赖 DLL 被安全软件隔离"
        } else {
            "请确认解释器可执行，且依赖的 .so 库可被动态链接器找到"
        };
        return Err(match exit_code {
            Some(code) => format!(
                "Python 解释器无法启动（退出码 {}，十六进制 0x{:08X}）：{}",
                code, code as u32, hint
            ),
            None => format!("Python 解释器无法启动且没有任何输出：{}", hint),
        });
    }

    if !success {
        let detail = summarize_probe_stderr(stderr, stdout);
        let label = if cfg!(windows) {
            "内置 Python 运行时自检失败"
        } else {
            "Python 解释器自检失败"
        };
        return Err(format!(
            "{}（退出码 {}）：{}",
            label,
            describe_exit_code(exit_code),
            truncate_for_log(&detail, 300)
        ));
    }

    Ok(())
}

/// Owned inputs moved together to the blocking agent launcher.
pub(super) struct AgentLaunch {
    pub(super) harvest: std::sync::Weak<crate::harvest_events::Run>,
    pub(super) tree_counts: tokio::sync::watch::Sender<Option<crate::tree_count::Snapshot>>,
    pub(super) timeouts: tokio::sync::watch::Sender<Option<crate::NoCatch>>,
    pub(super) events: Arc<EventBus>,
    pub(super) agent: AgentConfig,
    pub(super) agent_index: usize,
    pub(super) stop: crate::StopSignal,
    pub(super) instance_id: String,
    pub(super) cwd: String,
    pub(super) tcp_compat_mode: bool,
    pub(super) resource: Resource,
    pub(super) controller: ManagedController,
    pub(super) tasker: BoundTasker,
    pub(super) pi_envs: Arc<HashMap<String, String>>,
}

/// 启动单个 Agent 子进程并完成连接
pub(super) async fn start_single_agent(launch: AgentLaunch) -> Result<Agent, String> {
    let AgentLaunch {
        harvest,
        tree_counts,
        timeouts,
        events,
        agent,
        agent_index,
        stop,
        instance_id,
        cwd,
        tcp_compat_mode,
        resource,
        controller,
        tasker,
        pi_envs,
    } = launch;
    info!("[agent#{}] Starting agent: {:?}", agent_index, agent);

    // 将整个启动过程移入 spawn_blocking，避免阻塞 async runtime 线程
    tokio::task::spawn_blocking(move || {
        let create_client = || -> Result<AgentClient, String> {
            if tcp_compat_mode {
                debug!("[agent#{}] Creating TCP agent client...", agent_index);
                AgentClient::create_tcp(0).or_else(|e| {
                    warn!(
                        "[agent#{}] TCP compat mode requested but failed: {}, falling back to default (IPC)",
                        agent_index, e
                    );
                    AgentClient::new(None)
                }).map_err(|e| e.to_string())
            } else {
                debug!("[agent#{}] Creating default agent client...", agent_index);
                AgentClient::new(None).map_err(|e| e.to_string())
            }
        };
        // ObsycAgentClient 动态库缺失时 FFI shim 会 panic；转换为可读错误而不是终止进程。
        let mut client = std::panic::catch_unwind(std::panic::AssertUnwindSafe(create_client))
            .map_err(|_| {
                format!(
                    "启动任务失败：Agent 客户端不可用，请确认 ObsycFramework 动态库（libObsycAgentClient）及其依赖完整（agent #{}）。",
                    agent_index
                )
            })??;

        if let Err(e) = client.bind(resource.clone()) {
            warn!("[agent#{}] Failed to bind resource: {}", agent_index, e);
            return Err(e.to_string());
        }

        let socket_id = client
            .identifier()
            .ok_or_else(|| format!("Failed to get identifier for agent #{}", agent_index))?;
        info!("[agent#{}] Agent socket_id: {}", agent_index, socket_id);

        // 启动子进程
        let mut args = agent.child_args.clone().unwrap_or_default();
        args.push(socket_id.clone());

        let child_exec = agent.child_exec.trim();
        if child_exec.is_empty() {
            return Err(format!(
                "Failed to spawn agent #{}: child_exec is empty",
                agent_index
            ));
        }

        let exec_path = resolve_agent_exec_path(child_exec, &cwd);

        // 内置 Python 缺依赖 DLL 时，CreateProcess 会“成功”但子进程立刻退出且零输出，
        // 后续 socket 握手只能无限等待。这里先探活一次，把「不可用」变成可读错误。
        if is_python_executable(&exec_path) {
            if let Err(detail) = probe_agent_runtime(&exec_path, &cwd, &stop) {
                if stop.requested() {
                    return Err("MXU_PRE_ACTION_CANCELLED".into());
                }
                write_runtime_probe_log(agent_index, &exec_path, &cwd, &detail);
                let guidance = if cfg!(windows) {
                    "请重新解压完整安装包（不要用增量包覆盖），并确认安全软件没有隔离 python 目录。"
                } else {
                    "请确认 child_exec 指向可执行的 Python 解释器，且已安装 agent 所需的 Python 依赖。"
                };
                return Err(format!("启动任务失败：{}。{}", detail, guidance));
            }
            debug!(
                "[agent#{}] Built-in Python runtime probe passed",
                agent_index
            );
        }

        info!(
            "[agent#{}] Spawning process: {:?} {:?} in {}",
            agent_index, exec_path, args, cwd
        );

        #[cfg(windows)]
        let mut cmd = {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x08000000;
            let mut c = Command::new(&exec_path);
            c.creation_flags(CREATE_NO_WINDOW);
            c
        };

        #[cfg(not(windows))]
        let mut cmd = Command::new(&exec_path);

        #[cfg(windows)]
        cmd.env("OBSYC_VIDEO_CHANNEL", crate::ObsycState::video_channel(&instance_id));

        let notify_ready = is_python_executable(&exec_path)
            && args.windows(2).any(|pair| pair[0] == "-m" && pair[1] == "obsyc.agent");
        if notify_ready {
            cmd.env("OBSYC_NOTIFY_READY", "1");
        }
        cmd.args(&args)
            .current_dir(&cwd)
            .env("PYTHONIOENCODING", "utf-8")
            .env("PYTHONUTF8", "1")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        cmd.env("OBSYC_DEBUG_INSTANCE", &instance_id);
        cmd.env("OBSYC_DATA_DIR", obsyc_storage::get_app_data_dir()?);
        if let Ok(host) = std::env::current_exe() {
            cmd.env("OBSYC_PUBLISH_HOST", host);
        }

        #[cfg(windows)]
        if let Some(guard_channel) = obsyc_platform::ensure_mouse_guard_channel() {
            cmd.env("OBSYC_MOUSE_GUARD_CHANNEL", guard_channel);
        }

        // PI v2.5.0: 仅允许注入 PI_* 环境变量，避免覆盖宿主进程关键环境。
        let mut injected_count = 0usize;
        for (key, value) in pi_envs.iter() {
            if !key.starts_with("PI_") {
                warn!(
                    "[agent#{}] Skipping non-PI_ env key from pi_envs: {}",
                    agent_index, key
                );
                continue;
            }

            cmd.env(key, value);
            injected_count += 1;
        }
        if injected_count > 0 {
            info!(
                "[agent#{}] Injected {} PI_* env vars (requested: {})",
                agent_index,
                injected_count,
                pi_envs.len()
            );
        } else if !pi_envs.is_empty() {
            warn!(
                "[agent#{}] No PI_* env vars were injected ({} entries provided)",
                agent_index,
                pi_envs.len()
            );
        }

        if stop.requested() {
            return Err("MXU_PRE_ACTION_CANCELLED".into());
        }
        let child = cmd.spawn().map_err(|e| {
            let mut msg = format!(
                "Failed to spawn agent #{}: {} (path: {:?})",
                agent_index, e, exec_path
            );
            if let Some(tag) = agent_spawn_hint_tag(&e) {
                msg.push_str(tag);
            }
            msg
        })?;

        #[cfg(windows)]
        job_object::assign_child(&child);
        let pid = child.id();
        let (mut process, stdout, stderr) = Process::attach(child);

        // agent 日志文件路径（延迟创建：仅在有实际输出时才打开文件）
        let log_filename = format!("mxu-agent-{}-{}.log", agent_index, pid);
        let agent_log_path = Arc::new(get_logs_dir().join(&log_filename));
        let log_file = Arc::new(Mutex::new(AgentLog::default()));
        let event_bus = events.clone();
        let output = output(events, instance_id.clone());
        let recent_output = recent_output_new();
        let event_instance_id = instance_id.clone();

        let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel(1);
        // 在单独线程中读取 stdout
        if let Some(stdout) = stdout {
            let lf = log_file.clone();
            let lf_path = agent_log_path.clone();
            let output = output.clone();
            let recent = recent_output.clone();
            thread::spawn(move || {
                let mut reader = BufReader::new(stdout);
                let mut buffer = Vec::new();
                loop {
                    buffer.clear();
                    match reader.read_until(b'\n', &mut buffer) {
                        Ok(0) => break,
                        Ok(_) => {
                            let line = String::from_utf8_lossy(&buffer);
                            let clean_line = line.trim_end();
                            if notify_ready && clean_line == "OBSYC_AGENT_READY" {
                                let _ = ready_tx.try_send(());
                                continue;
                            }
                            // Consume even malformed private messages before logging or forwarding stdout.
                            if crate::harvest_events::consume(clean_line, &harvest, &event_bus)
                                || crate::tree_count::consume(clean_line, &tree_counts)
                                || crate::no_catch::consume(clean_line, &timeouts)
                                || event_bus.consume_fertilizer(clean_line, &event_instance_id)
                                || event_bus.consume_records_written(clean_line)
                            {
                                continue;
                            }
                            // Transient label status and flower counts belong to the UI only.
                            // Keep even malformed snapshots out of logs and connection diagnostics.
                            if clean_line.contains("__OBSYC_LABELS_V1__") {
                                if clean_line.starts_with("__OBSYC_LABELS_V1__") && clean_line.len() <= 16 * 1024 {
                                    let _ = output.send(("stdout", clean_line.to_owned()));
                                }
                                continue;
                            }
                            append_agent_log(&lf, lf_path.as_ref(), &format!("[stdout] {clean_line}"));

                            match parse_agent_event_line(clean_line) {
                                Ok(Some(mut event)) => {
                                    event.instance_id = event_instance_id.clone();
                                    emit_agent_event(&event_bus, event);
                                    continue;
                                }
                                Ok(None) => {}
                                Err(err) => {
                                    debug!("[agent#{}] Ignored client event: {}", agent_index, err);
                                }
                            }
                            info!(target: "agent", "[agent#{}][stdout] {}", agent_index, clean_line);
                            let _ = output.send(("stdout", clean_line.to_owned()));
                            push_recent_output(&recent, "stdout", clean_line);
                        }
                        Err(_) => break,
                    }
                }
            });
        }

        // Stderr thread
        if let Some(stderr) = stderr {
            let lf = log_file.clone();
            let lf_path = agent_log_path.clone();
            let output = output.clone();
            let recent = recent_output.clone();
            thread::spawn(move || {
                let mut reader = BufReader::new(stderr);
                let mut buffer = Vec::new();
                loop {
                    buffer.clear();
                    match reader.read_until(b'\n', &mut buffer) {
                        Ok(0) => break,
                        Ok(_) => {
                            let line = String::from_utf8_lossy(&buffer);
                            let clean_line = line.trim_end();
                            append_agent_log(&lf, lf_path.as_ref(), &format!("[stderr] {clean_line}"));

                            warn!(target: "agent", "[agent#{}][stderr] {}", agent_index, clean_line);
                            let _ = output.send(("stderr", clean_line.to_owned()));
                            push_recent_output(&recent, "stderr", clean_line);
                        }
                        Err(_) => break,
                    }
                }
            });
        }

        drop(output);

        // 设置连接超时：`-1` 在 ObsycFramework 中等于无限等待，会让任务永久卡在启动阶段。
        let connect_timeout = effective_connect_timeout(agent.timeout);
        let handshake_ms = if notify_ready {
            wait_for_agent_ready(&ready_rx, &stop, Duration::from_millis(connect_timeout as u64))
                .map_err(|reason| {
                    if stop.requested() {
                        return "MXU_PRE_ACTION_CANCELLED".to_string();
                    }
                    let detail = format!("{reason} (pid={pid}, timeout_ms={connect_timeout}) {}", recent_output_tail(&recent_output));
                    append_agent_log(&log_file, agent_log_path.as_ref(), &format!("[ready-failure] {detail}"));
                    detail
                })?
        } else {
            connect_timeout
        };
        if let Err(e) = client.set_timeout(handshake_ms) {
            error!(
                "[agent#{}] Failed to set connect timeout ({}ms): {}",
                agent_index, handshake_ms, e
            );
            return Err(format!(
                "无法为 agent 设置连接超时（{}ms）：{}",
                handshake_ms, e
            ));
        }

        info!(
            "[agent#{}] Connecting to agent... (timeout={}ms)",
            agent_index, handshake_ms
        );

        if stop.requested() {
            return Err("MXU_PRE_ACTION_CANCELLED".into());
        }
        let connected = process.handshake(&stop, || client.connect());
        if stop.requested() {
            if connected.is_ok() {
                let _ = client.disconnect();
            }
            return Err("MXU_PRE_ACTION_CANCELLED".into());
        }
        if let Err(e) = connected {
            let exit_hint = match process.status() {
                Ok(Some(status)) => match status.code() {
                    Some(code) => format!(
                        "；agent 子进程已退出（退出码 {}，十六进制 0x{:08X}），说明它在建立连接前就结束了",
                        code, code as u32
                    ),
                    None => "；agent 子进程已退出（无退出码）".to_string(),
                },
                Ok(None) => "；agent 子进程仍在运行，但未能完成 socket 握手".to_string(),
                Err(err) => format!("；无法查询 agent 子进程状态：{}", err),
            };
            let tail = recent_output_tail(&recent_output);
            error!(
                "[agent#{}] Connection failed: {}{}",
                agent_index, e, exit_hint
            );
            if !tail.is_empty() {
                warn!(
                    "[agent#{}] Recent agent output before failure: {}",
                    agent_index, tail
                );
            }
            append_agent_log(
                &log_file,
                agent_log_path.as_ref(),
                &format!(
                    "[connect-failure] error={} timeout_ms={}{} recent_output={}",
                    e, handshake_ms, exit_hint, tail
                ),
            );
            return Err(format!("{}{}", e, exit_hint));
        }

        // Restore the configured timeout for long-running action RPCs.
        if handshake_ms != connect_timeout {
            if let Err(e) = client.set_timeout(connect_timeout) {
                let _ = client.disconnect();
                return Err(format!("恢复 Agent 运行超时失败：{e}"));
            }
        }
        info!("[agent#{}] Connected successfully!", agent_index);
        append_agent_log(
            &log_file,
            agent_log_path.as_ref(),
            &format!("[connected] pid={} timeout_ms={}", pid, connect_timeout),
        );

        // 先绑定 ManagedController RAII 守卫再注册 sink，确保即使半途失败也严格先销毁 client。
        let mut bound_client = BoundAgentClient::new(client, controller.clone());
        if let Err(e) =
            controller.register_agent_sinks(&mut bound_client, resource, tasker.inner().clone())
        {
            error!("[agent#{}] Failed to register sinks: {}", agent_index, e);
            let _ = bound_client.disconnect();
            drop(bound_client);
            return Err(e.to_string());
        }

        Ok(Agent::new(bound_client, process))
    }).await.map_err(|e| e.to_string())?
}

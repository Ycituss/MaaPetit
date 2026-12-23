//! Host-side bridge to the bundled offline inference benchmark (`python -m maapetit.benchmark_worker`).

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    fmt,
    io::Read,
    path::Path,
    process::{Command, Stdio},
    sync::atomic::{AtomicBool, Ordering},
    thread,
    time::{Duration, Instant},
};

pub const DEFAULT_ITERATIONS: u32 = 20;
pub const DEFAULT_WARMUP: u32 = 3;
const MAX_ITERATIONS: u32 = 100;
const MAX_WARMUP: u32 = 20;
const BENCHMARK_TIMEOUT: Duration = Duration::from_secs(180);

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct InferenceBenchmarkRequest {
    #[serde(default)]
    pub backend: Option<String>,
    #[serde(default)]
    pub iterations: Option<u32>,
    #[serde(default)]
    pub warmup: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BenchmarkError {
    InvalidRequest(String),
    Busy(String),
    Timeout(String),
    Execution(String),
}

impl BenchmarkError {
    pub fn status_code(&self) -> u16 {
        match self {
            Self::InvalidRequest(_) => 400,
            Self::Busy(_) => 409,
            Self::Timeout(_) => 504,
            Self::Execution(_) => 500,
        }
    }

    pub fn message(&self) -> &str {
        match self {
            Self::InvalidRequest(message)
            | Self::Busy(message)
            | Self::Timeout(message)
            | Self::Execution(message) => message,
        }
    }
}

impl fmt::Display for BenchmarkError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.message())
    }
}

impl std::error::Error for BenchmarkError {}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ResolvedRequest {
    backend: String,
    iterations: u32,
    warmup: u32,
}

static RUNNING: AtomicBool = AtomicBool::new(false);

struct RunGuard;

impl RunGuard {
    fn acquire() -> Result<Self, BenchmarkError> {
        if RUNNING.swap(true, Ordering::AcqRel) {
            return Err(BenchmarkError::Busy(
                "已有推理性能测试正在运行，请等待当前测试完成。".to_string(),
            ));
        }
        Ok(Self)
    }
}

impl Drop for RunGuard {
    fn drop(&mut self) {
        RUNNING.store(false, Ordering::Release);
    }
}

fn resolve_request(request: InferenceBenchmarkRequest) -> Result<ResolvedRequest, BenchmarkError> {
    let backend = request
        .backend
        .unwrap_or_else(|| "cpu".to_string())
        .trim()
        .to_ascii_lowercase();
    if !matches!(backend.as_str(), "cpu" | "directml" | "both") {
        return Err(BenchmarkError::InvalidRequest(
            "未知的推理后端，可选值为 cpu、directml 或 both。".to_string(),
        ));
    }
    #[cfg(not(windows))]
    if backend == "directml" || backend == "both" {
        return Err(BenchmarkError::InvalidRequest(
            "DirectML 后端仅支持 Windows。".to_string(),
        ));
    }
    let iterations = request
        .iterations
        .unwrap_or(DEFAULT_ITERATIONS)
        .clamp(1, MAX_ITERATIONS);
    let warmup = request.warmup.unwrap_or(DEFAULT_WARMUP).min(MAX_WARMUP);
    Ok(ResolvedRequest {
        backend,
        iterations,
        warmup,
    })
}

fn benchmark_args(root: &Path, request: &ResolvedRequest) -> Vec<String> {
    vec![
        "-m".to_string(),
        "maapetit.benchmark_worker".to_string(),
        "--root".to_string(),
        root.to_string_lossy().into_owned(),
        "--backend".to_string(),
        request.backend.clone(),
        "--iterations".to_string(),
        request.iterations.to_string(),
        "--warmup".to_string(),
        request.warmup.to_string(),
    ]
}

fn report_from_value(value: Value) -> Result<Value, String> {
    if let Some(message) = value.get("error").and_then(Value::as_str) {
        return Err(message.to_string());
    }
    Ok(value)
}

fn parse_report(stdout: &[u8]) -> Result<Value, String> {
    let text = String::from_utf8_lossy(stdout);
    let trimmed = text.trim();
    // Prefer a single-line JSON payload from the end, so noisy stdout lines that
    // happen to contain braces cannot corrupt the report.
    for line in trimmed
        .lines()
        .rev()
        .map(str::trim)
        .filter(|line| !line.is_empty())
    {
        if let Ok(value) = serde_json::from_str::<Value>(line) {
            return report_from_value(value);
        }
    }
    let json_text = match (trimmed.find('{'), trimmed.rfind('}')) {
        (Some(start), Some(end)) if end >= start => &trimmed[start..=end],
        _ => trimmed,
    };
    let value: Value = serde_json::from_str(json_text)
        .map_err(|error| format!("无法解析基准测试输出：{error}"))?;
    report_from_value(value)
}

fn sanitize_message(message: &str, root: &Path) -> String {
    let raw = root.to_string_lossy();
    let mut variants = vec![raw.to_string()];
    if raw.contains('\\') {
        variants.push(raw.replace('\\', "/"));
    }
    if raw.contains('/') {
        variants.push(raw.replace('/', "\\"));
    }
    variants.sort_by_key(|value| std::cmp::Reverse(value.len()));
    let mut text = message.to_string();
    for variant in variants {
        if !variant.is_empty() {
            text = text.replace(&variant, ".");
        }
    }
    text
}

/// Bare commands such as `python3` are resolved through `PATH` by `Command::spawn`.
fn python_command_is_usable(python: &Path) -> bool {
    python.components().count() <= 1 || python.is_file()
}

fn run_blocking(request: ResolvedRequest) -> Result<Value, BenchmarkError> {
    let root = maapetit_storage::get_exe_directory()
        .map_err(|_| BenchmarkError::Execution("无法定位 MaaPetit 运行目录。".to_string()))?;
    if !root.join("resource").is_dir() {
        return Err(BenchmarkError::Execution(
            "找不到 MaaPetit 资源目录。".to_string(),
        ));
    }
    let python =
        maapetit_maa::resolve_agent_exec_path("./python/python.exe", &root.to_string_lossy());
    if !python_command_is_usable(&python) {
        return Err(BenchmarkError::Execution(
            "找不到内置 Python 解释器。".to_string(),
        ));
    }

    let mut command = Command::new(&python);
    command
        .args(benchmark_args(&root, &request))
        .current_dir(&root)
        .env("MAAPETIT_ROOT", &root)
        .env("PYTHONUTF8", "1")
        .env("PYTHONIOENCODING", "utf-8")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }

    let mut child = command.spawn().map_err(|error| {
        BenchmarkError::Execution(sanitize_message(
            &format!("无法启动推理性能测试：{error}"),
            &root,
        ))
    })?;
    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();
    let stdout_reader = thread::spawn(move || {
        let mut buffer = Vec::new();
        if let Some(mut pipe) = stdout_pipe {
            let _ = pipe.read_to_end(&mut buffer);
        }
        buffer
    });
    let stderr_reader = thread::spawn(move || {
        let mut buffer = Vec::new();
        if let Some(mut pipe) = stderr_pipe {
            let _ = pipe.read_to_end(&mut buffer);
        }
        buffer
    });

    let started = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {
                if started.elapsed() >= BENCHMARK_TIMEOUT {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(BenchmarkError::Timeout(
                        "推理性能测试超时（超过 180 秒），请关闭游戏或其他占用程序后重试。"
                            .to_string(),
                    ));
                }
                thread::sleep(Duration::from_millis(40));
            }
            Err(error) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(BenchmarkError::Execution(sanitize_message(
                    &format!("等待推理性能测试失败：{error}"),
                    &root,
                )));
            }
        }
    };
    let stdout = stdout_reader.join().unwrap_or_default();
    let stderr = stderr_reader.join().unwrap_or_default();
    if !status.success() {
        let stderr_text = String::from_utf8_lossy(&stderr);
        let stdout_text = String::from_utf8_lossy(&stdout);
        let detail = stderr_text
            .trim()
            .lines()
            .chain(stdout_text.trim().lines())
            .rev()
            .find(|line| !line.trim().is_empty())
            .unwrap_or("未知错误");
        return Err(BenchmarkError::Execution(sanitize_message(
            &format!(
                "推理性能测试失败（退出码 {}）：{detail}",
                status.code().unwrap_or(-1)
            ),
            &root,
        )));
    }
    parse_report(&stdout)
        .map_err(|message| BenchmarkError::Execution(sanitize_message(&message, &root)))
}

/// Run the bundled offline benchmark and return its JSON report.
pub async fn run_inference_benchmark(
    request: InferenceBenchmarkRequest,
) -> Result<Value, BenchmarkError> {
    let resolved = resolve_request(request)?;
    tokio::task::spawn_blocking(move || {
        // Keep the guard inside the blocking task: cancelling/dropping the async
        // future must not release the lock while the child process is still running.
        let _guard = RunGuard::acquire()?;
        run_blocking(resolved)
    })
    .await
    .map_err(|error| BenchmarkError::Execution(format!("推理性能测试任务异常：{error}")))?
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_and_clamping_are_safe() {
        let resolved = resolve_request(InferenceBenchmarkRequest::default()).unwrap();
        assert_eq!(resolved.backend, "cpu");
        assert_eq!(resolved.iterations, DEFAULT_ITERATIONS);
        assert_eq!(resolved.warmup, DEFAULT_WARMUP);

        let clamped = resolve_request(InferenceBenchmarkRequest {
            backend: Some(" CPU ".into()),
            iterations: Some(0),
            warmup: Some(999),
        })
        .unwrap();
        assert_eq!(clamped.backend, "cpu");
        assert_eq!(clamped.iterations, 1);
        assert_eq!(clamped.warmup, MAX_WARMUP);
    }

    #[test]
    fn rejects_unknown_backend() {
        let error = resolve_request(InferenceBenchmarkRequest {
            backend: Some("metal".into()),
            ..Default::default()
        })
        .unwrap_err();
        assert!(
            matches!(error, BenchmarkError::InvalidRequest(ref message) if message.contains("未知的推理后端"))
        );
        assert_eq!(error.status_code(), 400);
    }

    #[cfg(not(windows))]
    #[test]
    fn rejects_directml_outside_windows() {
        let error = resolve_request(InferenceBenchmarkRequest {
            backend: Some("both".into()),
            ..Default::default()
        })
        .unwrap_err();
        assert!(
            matches!(error, BenchmarkError::InvalidRequest(ref message) if message.contains("仅支持 Windows"))
        );
        assert_eq!(error.status_code(), 400);
    }

    #[test]
    fn run_guard_reports_busy_then_releases() {
        let guard = RunGuard::acquire().unwrap();
        let busy = RunGuard::acquire().err().unwrap();
        assert!(matches!(busy, BenchmarkError::Busy(_)));
        assert_eq!(busy.status_code(), 409);
        drop(guard);
        let again = RunGuard::acquire().unwrap();
        drop(again);
    }

    #[test]
    fn args_use_internal_worker_module() {
        let args = benchmark_args(
            Path::new("/tmp/MaaPetit"),
            &ResolvedRequest {
                backend: "both".into(),
                iterations: 12,
                warmup: 2,
            },
        );
        assert_eq!(args[0..3], ["-m", "maapetit.benchmark_worker", "--root"]);
        assert!(args.contains(&"both".to_string()));
        assert_eq!(args[args.len() - 2], "--warmup");
        assert_eq!(args[args.len() - 1], "2");
    }

    #[test]
    fn parse_report_handles_messages_and_rejects_error_payload() {
        let value = parse_report(br#"{"schema_version":1,"backends":{}}"#).unwrap();
        assert_eq!(value["schema_version"], 1);
        assert!(parse_report(br#"{"error":"ONNX Runtime unavailable"}"#).is_err());
        assert!(parse_report(b"not json").is_err());
        let prefixed = parse_report(b"noise before\n{\"schema_version\":1}\nnoise after").unwrap();
        assert_eq!(prefixed["schema_version"], 1);
        let with_noisy_braces =
            parse_report(b"noise {not json}\n{\"schema_version\":2}\nnoise {bad}").unwrap();
        assert_eq!(with_noisy_braces["schema_version"], 2);
    }

    #[test]
    fn bare_python_commands_skip_file_check() {
        assert!(python_command_is_usable(Path::new("python3")));
        assert!(!python_command_is_usable(Path::new(
            "/definitely/missing/python3"
        )));
    }

    #[test]
    fn sanitizes_host_root_from_messages() {
        let root = Path::new("/srv/MaaPetit");
        let message = sanitize_message(
            "failed to load /srv/MaaPetit/resource/model/demo.onnx",
            root,
        );
        assert!(!message.contains("/srv/MaaPetit"));
        assert!(message.contains("./resource/model/demo.onnx"));
    }
}

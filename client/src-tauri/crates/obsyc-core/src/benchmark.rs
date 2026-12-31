//! Host-side bridge to the bundled offline inference benchmark (`python -m obsyc.benchmark_worker`).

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
    #[serde(default)]
    pub device: Option<String>,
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

    pub fn code(&self) -> &'static str {
        match self {
            Self::InvalidRequest(_) => "invalid_request",
            Self::Busy(_) => "busy",
            Self::Timeout(_) => "timeout",
            Self::Execution(_) => "execution_failed",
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
    device: Option<String>,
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
    let device = request
        .device
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty() && !value.eq_ignore_ascii_case("auto"))
        .map(str::to_string);
    if let Some(value) = &device {
        if value.len() > 128
            || value
                .chars()
                .any(|ch| ch.is_control() || ch.is_whitespace())
        {
            return Err(BenchmarkError::InvalidRequest(
                "推理设备参数无效。".to_string(),
            ));
        }
    }
    Ok(ResolvedRequest {
        backend,
        iterations,
        warmup,
        device,
    })
}

fn benchmark_args(root: &Path, request: &ResolvedRequest) -> Vec<String> {
    let mut args = vec![
        "-m".to_string(),
        "obsyc.benchmark_worker".to_string(),
        "--root".to_string(),
        root.to_string_lossy().into_owned(),
        "--backend".to_string(),
        request.backend.clone(),
        "--iterations".to_string(),
        request.iterations.to_string(),
        "--warmup".to_string(),
        request.warmup.to_string(),
    ];
    if let Some(device) = &request.device {
        args.push("--dml-device".to_string());
        args.push(device.clone());
    }
    args
}

fn model_error_summary(code: &str) -> &'static str {
    match code {
        "model_missing" => "找不到模型文件。",
        "model_empty" => "模型文件为空。",
        "invalid_iterations" | "invalid_warmup" => "测试参数无效。",
        "ort_unavailable" => "ONNX Runtime 不可用或模型会话创建失败。",
        "session_failed" => "模型会话创建失败，详情见本机日志。",
        _ => "模型推理失败，详情见本机日志。",
    }
}

/// Replace per-model `error` strings with controlled summaries keyed by
/// `error_code`, so raw worker/Python exception text can never reach clients.
fn sanitize_report_errors(value: &mut Value) {
    let Some(backends) = value.get_mut("backends").and_then(Value::as_object_mut) else {
        return;
    };
    for backend in backends.values_mut() {
        let Some(models) = backend.get_mut("models").and_then(Value::as_array_mut) else {
            continue;
        };
        for model in models {
            let Some(model) = model.as_object_mut() else {
                continue;
            };
            if model.get("ok").and_then(Value::as_bool) == Some(true) {
                continue;
            }
            let code = model
                .get("error_code")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string();
            model.insert(
                "error".to_string(),
                Value::String(model_error_summary(&code).to_string()),
            );
        }
    }
}

fn report_from_value(mut value: Value) -> Result<Value, String> {
    if let Some(message) = value.get("error").and_then(Value::as_str) {
        return Err(message.to_string());
    }
    sanitize_report_errors(&mut value);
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

/// Bare commands such as `python3` are resolved through `PATH` by `Command::spawn`.
fn python_command_is_usable(python: &Path) -> bool {
    python.components().count() <= 1 || python.is_file()
}

fn run_blocking(request: ResolvedRequest) -> Result<Value, BenchmarkError> {
    let root = obsyc_storage::get_exe_directory().map_err(|error| {
        log::warn!("[benchmark] 无法定位运行目录: {error}");
        BenchmarkError::Execution("无法定位 Obsyc 运行目录，详情见本机日志。".to_string())
    })?;
    if !root.join("resource").is_dir() {
        log::warn!(
            "[benchmark] 找不到资源目录: {}",
            root.join("resource").display()
        );
        return Err(BenchmarkError::Execution(
            "找不到 Obsyc 资源目录，请检查安装文件是否完整。".to_string(),
        ));
    }
    let python =
        obsyc_obsyc::resolve_agent_exec_path("./python/python.exe", &root.to_string_lossy());
    if !python_command_is_usable(&python) {
        log::warn!("[benchmark] 找不到 Python 解释器: {}", python.display());
        return Err(BenchmarkError::Execution(
            "找不到可用的 Python 解释器，请检查安装文件或环境配置。".to_string(),
        ));
    }

    let mut command = Command::new(&python);
    command
        .args(benchmark_args(&root, &request))
        .current_dir(&root)
        .env("OBSYC_ROOT", &root)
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
        log::warn!("[benchmark] 无法启动推理性能测试: {error}");
        BenchmarkError::Execution(
            "无法启动推理性能测试，请检查运行环境，详情见本机日志。".to_string(),
        )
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
                    log::warn!("[benchmark] 推理性能测试超时，终止子进程");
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
                log::warn!("[benchmark] 等待推理性能测试进程失败: {error}");
                let _ = child.kill();
                let _ = child.wait();
                return Err(BenchmarkError::Execution(
                    "推理性能测试执行失败，详情见本机日志。".to_string(),
                ));
            }
        }
    };
    let stdout = stdout_reader.join().unwrap_or_default();
    let stderr = stderr_reader.join().unwrap_or_default();
    if !status.success() {
        let code = status.code().unwrap_or(-1);
        log::warn!(
            "[benchmark] 子进程退出码 {code}; stdout={}; stderr={}",
            String::from_utf8_lossy(&stdout).trim(),
            String::from_utf8_lossy(&stderr).trim(),
        );
        return Err(BenchmarkError::Execution(format!(
            "推理性能测试执行失败（退出码 {code}），详情见本机日志。"
        )));
    }
    let stderr_text = String::from_utf8_lossy(&stderr);
    if !stderr_text.trim().is_empty() {
        // Per-model exception detail stays in the host log only.
        log::warn!("[benchmark] worker stderr: {}", stderr_text.trim());
    }
    parse_report(&stdout).map_err(|message| {
        log::warn!("[benchmark] 解析基准测试输出失败: {message}");
        BenchmarkError::Execution("无法解析推理性能测试结果，详情见本机日志。".to_string())
    })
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
    .map_err(|error| {
        log::warn!("[benchmark] 阻塞任务异常: {error}");
        BenchmarkError::Execution("推理性能测试任务异常，详情见本机日志。".to_string())
    })?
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
            ..Default::default()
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
            Path::new("/tmp/Obsyc"),
            &ResolvedRequest {
                backend: "both".into(),
                iterations: 12,
                warmup: 2,
                device: None,
            },
        );
        assert_eq!(args[0..3], ["-m", "obsyc.benchmark_worker", "--root"]);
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
    fn device_option_is_validated_and_forwarded() {
        // CPU is accepted on every platform, so this device validation test runs cross-platform.
        let resolved = resolve_request(InferenceBenchmarkRequest {
            backend: Some("cpu".into()),
            device: Some("  gpu-id-123  ".into()),
            ..Default::default()
        })
        .unwrap();
        assert_eq!(resolved.device.as_deref(), Some("gpu-id-123"));
        let args = benchmark_args(Path::new("/tmp/Obsyc"), &resolved);
        let index = args.iter().position(|arg| arg == "--dml-device").unwrap();
        assert_eq!(args[index + 1], "gpu-id-123");

        let auto = resolve_request(InferenceBenchmarkRequest {
            backend: Some("cpu".into()),
            device: Some("auto".into()),
            ..Default::default()
        })
        .unwrap();
        assert_eq!(auto.device, None);

        let invalid = resolve_request(InferenceBenchmarkRequest {
            backend: Some("cpu".into()),
            device: Some("bad device".into()),
            ..Default::default()
        })
        .unwrap_err();
        assert!(matches!(invalid, BenchmarkError::InvalidRequest(_)));
        assert_eq!(invalid.status_code(), 400);
    }

    #[cfg(windows)]
    #[test]
    fn directml_device_option_is_validated_and_forwarded() {
        for backend in ["directml", "both"] {
            let resolved = resolve_request(InferenceBenchmarkRequest {
                backend: Some(backend.into()),
                device: Some("  gpu-id-123  ".into()),
                ..Default::default()
            })
            .unwrap();
            assert_eq!(resolved.backend, backend);
            assert_eq!(resolved.device.as_deref(), Some("gpu-id-123"));
            let args = benchmark_args(Path::new("C:/Obsyc"), &resolved);
            let index = args.iter().position(|arg| arg == "--dml-device").unwrap();
            assert_eq!(args[index + 1], "gpu-id-123");

            let auto = resolve_request(InferenceBenchmarkRequest {
                backend: Some(backend.into()),
                device: Some("auto".into()),
                ..Default::default()
            })
            .unwrap();
            assert_eq!(auto.device, None);
        }
    }

    #[test]
    fn nested_model_errors_become_controlled_summaries() {
        let report = r#"{
            "schema_version": 1,
            "backends": {
                "cpu": {
                    "models": [
                        {
                            "key": "fish_det",
                            "ok": false,
                            "error_code": "inference_failed",
                            "error": "RuntimeError: failed at C:////Users////O'Neil\\AppData\\Local\\Temp\\model.onnx"
                        },
                        {
                            "key": "inland_seg_v7",
                            "ok": false,
                            "error_code": "session_failed",
                            "error": "ValueError: 无法打开/home/alice/model.onnx"
                        },
                        {
                            "key": "reticle_cls",
                            "ok": true,
                            "actual_backend": "ort:cpu"
                        }
                    ]
                }
            }
        }"#;
        let parsed = parse_report(report.as_bytes()).unwrap();
        let models = parsed["backends"]["cpu"]["models"].as_array().unwrap();
        assert_eq!(models[0]["error"], "模型推理失败，详情见本机日志。");
        assert!(!models[0]["error"].as_str().unwrap().contains("O'Neil"));
        assert_eq!(models[1]["error"], "模型会话创建失败，详情见本机日志。");
        assert!(!models[1]["error"].as_str().unwrap().contains("/home/alice"));
        assert!(models[2].get("error").is_none());

        let unknown =
            parse_report(br#"{"backends":{"cpu":{"models":[{"ok":false,"error":"C:/secret"}]}}}"#)
                .unwrap();
        assert_eq!(
            unknown["backends"]["cpu"]["models"][0]["error"],
            "模型推理失败，详情见本机日志。"
        );
    }

    #[test]
    fn errors_expose_stable_codes_and_safe_messages() {
        let errors = [
            BenchmarkError::InvalidRequest("invalid".into()),
            BenchmarkError::Busy("busy".into()),
            BenchmarkError::Timeout("timeout".into()),
            BenchmarkError::Execution("failed".into()),
        ];
        assert_eq!(
            errors.map(|error| (error.code(), error.status_code())),
            [
                ("invalid_request", 400),
                ("busy", 409),
                ("timeout", 504),
                ("execution_failed", 500),
            ]
        );
    }
}

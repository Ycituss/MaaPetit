//! `maapetitd` — 无 Tauri 依赖的 MaaPetit 无头守护进程入口。
//!
//! 职责：
//! - 解析命令行参数与本地配置文件，决议运行目录和 HTTP/WS 服务器设置；
//! - 初始化日志、凭据迁移、遥测、`AppConfigState`、`MaaState`、`EventBus` 与 `AggregatorState`；
//! - 尝试加载 MaaFramework 动态库（缺失时降级继续，仍提供 HTTP/WS 管理面）；
//! - 监听进程退出信号（Windows Ctrl-C / Unix Ctrl-C & SIGTERM）并优雅关闭监听端口与子进程。

mod logger;

use maapetit_web::WebSettings;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;

use clap::{Parser, ValueEnum};
use maapetit_aggregator::AggregatorState;
use maapetit_config::AppConfigState;
use maapetit_core as runtime;
use maapetit_maa::{EventBus, MaaState};

/// 领域事件总线广播通道容量。
const EVENT_BUS_CAPACITY: usize = 256;

/// 命令行日志级别参数，直接映射到 [`log::LevelFilter`]。
#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
enum LogLevel {
    /// Only error messages
    Error,
    /// Warnings and errors
    Warn,
    /// Informational messages, warnings, and errors
    Info,
    /// Debug and higher verbosity messages
    Debug,
    /// All trace-level diagnostic messages
    Trace,
}

impl From<LogLevel> for log::LevelFilter {
    fn from(value: LogLevel) -> Self {
        match value {
            LogLevel::Error => Self::Error,
            LogLevel::Warn => Self::Warn,
            LogLevel::Info => Self::Info,
            LogLevel::Debug => Self::Debug,
            LogLevel::Trace => Self::Trace,
        }
    }
}

/// `maapetitd` 命令行参数定义。
#[derive(Parser, Debug)]
#[command(name = "maapetitd", version, about = "MaaPetit headless daemon")]
struct Cli {
    /// Project base directory containing `interface.json`
    #[arg(long, value_name = "PATH")]
    base_dir: Option<PathBuf>,

    /// Data directory containing `config/` and `debug/` (defaults to `--base-dir` when provided)
    #[arg(long, value_name = "PATH")]
    data_dir: Option<PathBuf>,

    /// HTTP/WS server port override (defaults to config `settings.webServerPort` > 12701)
    #[arg(long, value_name = "U16", value_parser = clap::value_parser!(u16).range(1..))]
    port: Option<u16>,

    /// Listen on all IPv4 interfaces over unencrypted HTTP. Use only on a trusted LAN.
    #[arg(long)]
    allow_lan: bool,

    /// Disable HTTP/WS server
    #[arg(long)]
    no_web: bool,

    /// Read one exact saved Webhook spec as JSON from stdin, update local consent and exit.
    #[arg(long, value_parser = ["allow", "revoke"])]
    private_webhook: Option<String>,

    /// Log level (`error|warn|info|debug|trace`)
    #[arg(long, value_enum, value_name = "LEVEL", default_value_t = LogLevel::Info)]
    log_level: LogLevel,
}

/// 决议后的项目基础目录与数据目录。
#[derive(Debug, Clone, PartialEq, Eq)]
struct RuntimeDirs {
    /// 包含 `interface.json` 的项目基础目录。
    base_dir: PathBuf,
    /// 包含 `config/`、`cache/`、`debug/` 的数据目录。
    data_dir: PathBuf,
}

/// 根据命令行参数与默认回退函数决议运行目录。
///
/// 规则：
/// - `--base-dir` 显式提供时直接使用，否则调用 `default_base_dir`；
/// - `--data-dir` 显式提供时直接使用；未提供但给出了 `--base-dir` 时沿用 `--base-dir`；
///   两者均未提供时调用 `default_data_dir`。
fn resolve_dirs<Fb, Fd>(
    cli_base_dir: Option<&Path>,
    cli_data_dir: Option<&Path>,
    default_base_dir: Fb,
    default_data_dir: Fd,
) -> Result<RuntimeDirs, String>
where
    Fb: FnOnce() -> Result<PathBuf, String>,
    Fd: FnOnce() -> Result<PathBuf, String>,
{
    let base_dir = match cli_base_dir {
        Some(path) => path.to_path_buf(),
        None => default_base_dir()?,
    };
    let data_dir = match cli_data_dir {
        Some(path) => path.to_path_buf(),
        None => match cli_base_dir {
            Some(base) => base.to_path_buf(),
            None => default_data_dir()?,
        },
    };
    Ok(RuntimeDirs { base_dir, data_dir })
}

/// 合并命令行覆盖项、配置文件项与内置默认值，决议 Web 服务器启动参数。
///
/// 优先级：CLI 参数 > 配置文件 `settings.*` > 默认值。
/// 无头守护进程默认启用 HTTP/WS 服务器，除非显式传入 `--no-web`。
fn resolve_web_settings(cli: &Cli, config: &serde_json::Value) -> WebSettings {
    let desktop = WebSettings::desktop(config);
    WebSettings {
        enabled: !cli.no_web,
        port: cli.port.unwrap_or(desktop.port),
        allow_lan: cli.allow_lan,
        public_origin: desktop.public_origin,
        public_origin_source: desktop.public_origin_source,
    }
}

/// 等待进程退出信号（Windows 监听 Ctrl-C；Unix 同时监听 Ctrl-C 与 SIGTERM）。
async fn wait_for_shutdown_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{signal, SignalKind};

        let (tx, mut rx) = tokio::sync::mpsc::channel::<&'static str>(2);
        let ctrl_tx = tx.clone();
        tokio::spawn(async move {
            match tokio::signal::ctrl_c().await {
                Ok(()) => {
                    let _ = ctrl_tx.send("Ctrl-C").await;
                }
                Err(err) => {
                    log::error!("Failed to listen for Ctrl-C signal: {err}");
                }
            }
        });

        match signal(SignalKind::terminate()) {
            Ok(mut sigterm) => {
                tokio::spawn(async move {
                    if sigterm.recv().await.is_some() {
                        let _ = tx.send("SIGTERM").await;
                    }
                });
            }
            Err(err) => {
                log::warn!("Failed to install SIGTERM handler, falling back to Ctrl-C: {err}");
            }
        }

        if let Some(kind) = rx.recv().await {
            log::info!("Received {kind} signal, shutting down");
        }
    }

    #[cfg(windows)]
    {
        if let Ok(mut signal) = tokio::signal::windows::ctrl_break() {
            tokio::select! {
                _=signal.recv()=>log::info!("Received Ctrl-Break"),
                _=tokio::signal::ctrl_c()=>log::info!("Received Ctrl-C"),
            }
            return;
        }
    }
    #[cfg(not(unix))]
    {
        match tokio::signal::ctrl_c().await {
            Ok(()) => log::info!("Received Ctrl-C signal, shutting down"),
            Err(err) => log::error!("Failed to listen for Ctrl-C signal: {err}"),
        }
    }
}

/// 在 Tokio 运行时内启动可选 HTTP/WS 服务并等待退出信号完成有序收尾。
async fn serve_until_shutdown(
    app_config: Arc<AppConfigState>,
    maa_state: Arc<MaaState>,
    events: Arc<EventBus>,
    aggregator: Arc<AggregatorState>,
    web_settings: WebSettings,
) -> Result<bool, String> {
    let integrity_events = events.clone();
    tokio::task::spawn_blocking(move || {
        let report = runtime::integrity::run_startup_check(&integrity_events);
        log::info!("Daemon startup integrity check: {}", report.summary());
    });
    let result = async {
        let startup = maapetit_app::schedule::startup(&app_config.snapshot().value,false,None);
        let clock=maapetit_app::unattended(app_config.clone(),maa_state.clone(),events.clone(),startup,||{});
        if !web_settings.enabled {
            tokio::select!{()=clock=>return Err("Scheduler exited unexpectedly".into()),()=wait_for_shutdown_signal()=>{}}
            return Ok(false);
        }
        if web_settings.allow_lan {
            eprintln!("Warning: LAN HTTP is unencrypted. Pairing codes, sessions and screenshots may be intercepted. Use only on a trusted network.");
        }
        let mut server = maapetit_web::WebServer::bind(
            web_settings,
            false,
            app_config,
            maa_state.clone(),
            events,
            aggregator,
        )
        .await
        .map_err(|e| e.to_string())?
        .spawn();
        let restart=server.restart_requested();
        tokio::select! {
            ()=restart=>server.stop().await.map(|()|true).map_err(|e|e.to_string()),
            ()=clock=>Err("Scheduler exited unexpectedly".into()),
            result=server.serve_terminal(|code|eprintln!("MaaPetit pairing code (10 min): {code}"))=>Err(format!("Web service terminated unexpectedly: {result:?}")),
            ()=wait_for_shutdown_signal()=>server.stop().await.map(|()|false).map_err(|e|e.to_string()),
        }
    }
    .await;
    maapetit_app::shutdown(&maa_state).await;
    tokio::task::spawn_blocking(move || {
        runtime::cleanup_core_before_exit(Some(&maa_state));
        maapetit_telemetry::on_app_exit();
    })
    .await
    .map_err(|e| e.to_string())?;
    result
}

/// 初始化核心状态并运行守护进程主循环。
fn run(cli: &Cli, dirs: &RuntimeDirs) -> Result<(), String> {
    maapetit_storage::set_runtime_dirs(Some(dirs.base_dir.clone()), Some(dirs.data_dir.clone()));
    maapetit_platform::set_user_agent_runtime("Headless");

    log::info!(
        "Starting maapetitd {} (base_dir={}, data_dir={})",
        env!("CARGO_PKG_VERSION"),
        dirs.base_dir.display(),
        dirs.data_dir.display()
    );

    let app_config = Arc::new(
        AppConfigState::acquire(&dirs.base_dir, &dirs.data_dir).map_err(|e| e.to_string())?,
    );
    if let Some(action) = &cli.private_webhook {
        let spec = serde_json::from_reader(std::io::stdin().lock())
            .map_err(|_| "Expected Webhook JSON with id, url, headers and body on stdin")?;
        let enabled = app_config.private_webhook_access(&spec, Some(action == "allow"))?;
        eprintln!("Private Webhook access: {enabled}");
        return Ok(());
    }
    match maapetit_config::migrate_legacy_at_startup(&app_config, &dirs.data_dir) {
        Ok(report) if !report.migrated.is_empty() => {
            log::info!("Credential migration: migrated {:?}", report.migrated);
        }
        Ok(_) => {}
        Err(err) => {
            log::error!("Credential migration failed (legacy fields preserved): {err}");
        }
    }

    maapetit_telemetry::init_at_startup(&app_config);

    let web_settings = {
        let config = app_config.snapshot().value;
        resolve_web_settings(cli, &config)
    };

    let maa_state = Arc::new(MaaState::default());
    let events = Arc::new(EventBus::new(EVENT_BUS_CAPACITY));
    let aggregator = Arc::new(
        AggregatorState::new(Some(dirs.data_dir.join("cache").join("aggregator")))
            .map_err(|err| format!("Failed to initialize aggregator state: {err}"))?,
    );

    match maa_state.library.load(None) {
        Ok(version) => log::info!("MaaFramework loaded, version: {version}"),
        Err(err) => {
            log::error!(
                "MaaFramework startup initialization failed (continuing without DLL): {err}"
            );
        }
    }

    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|err| format!("Failed to build Tokio runtime: {err}"))?;

    let restart = runtime.block_on(serve_until_shutdown(
        app_config,
        maa_state,
        events,
        aggregator,
        web_settings,
    ))?;
    drop(runtime);
    if restart {
        let executable = dirs
            .base_dir
            .join(format!("maapetitd{}", std::env::consts::EXE_SUFFIX));
        std::process::Command::new(executable)
            .args(std::env::args_os().skip(1))
            .spawn()
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// 进程入口：Windows 下优先拦截鼠标守护子进程命令，随后解析 CLI 并启动无头守护进程。
fn main() -> ExitCode {
    maapetit_web::publication::run_agent_store();
    #[cfg(target_os = "windows")]
    if let Some(code) = maapetit_platform::run_mouse_guard_cli() {
        std::process::exit(code);
    }

    let cli = Cli::parse();
    let dirs = match resolve_dirs(
        cli.base_dir.as_deref(),
        cli.data_dir.as_deref(),
        maapetit_storage::get_exe_directory,
        maapetit_storage::get_app_data_dir,
    ) {
        Ok(dirs) => dirs,
        Err(err) => {
            eprintln!("maapetitd: failed to resolve directories: {err}");
            return ExitCode::FAILURE;
        }
    };

    let log_path = dirs.data_dir.join("debug").join("maapetitd.log");
    logger::init(&log_path, cli.log_level.into());

    let code = match run(&cli, &dirs) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            log::error!("maapetitd exited with error: {err}");
            ExitCode::FAILURE
        }
    };
    log::logger().flush();
    code
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn headless_host_ignores_portable_marker_and_imported_desktop_channel() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("desktop-notification.enabled"), "enabled").unwrap();
        let config = AppConfigState::open(dir.path(), dir.path());
        config.commit(0, json!({
            "version":"1.0","instances":[],
            "settings":{"externalNotification":{
                "delivery":{"enable":true,"systemNotification":true},
                "configs":[{"id":"desktop","type":"systemNotification","enabled":true}]
            }}
        })).unwrap();
        assert!(!maapetit_app::subscription_notification_available(&config));
        assert!(maapetit_app::begin_subscription_notification(
            &config, maapetit_app::SubscriptionKind::Shopping
        ).is_none());
    }

    fn parse_cli(args: &[&str]) -> Cli {
        Cli::try_parse_from(args).expect("CLI arguments should parse cleanly")
    }

    #[test]
    fn resolve_web_settings_uses_defaults_when_cli_and_config_empty() {
        let cli = parse_cli(&["maapetitd"]);
        let resolved = resolve_web_settings(&cli, &json!({}));

        assert_eq!(
            resolved,
            WebSettings {
                enabled: true,
                port: maapetit_web::DEFAULT_PORT,
                allow_lan: false,
                public_origin: None,
                public_origin_source: "none",
            }
        );
    }

    #[test]
    fn resolve_web_settings_reads_config_values_and_ignores_desktop_web_disabled_flag() {
        let cli = parse_cli(&["maapetitd"]);
        let config = json!({
            "settings": {
                "webServerEnabled": false,
                "webServerPort": 18080,
                "allowLanAccess": true
            }
        });

        let resolved = resolve_web_settings(&cli, &config);
        assert_eq!(
            resolved,
            WebSettings {
                enabled: true,
                port: 18080,
                allow_lan: false,
                public_origin: None,
                public_origin_source: "none",
            }
        );
    }

    #[test]
    fn resolve_web_settings_prefers_cli_overrides_over_config() {
        let cli = parse_cli(&["maapetitd", "--port", "19876", "--allow-lan", "--no-web"]);
        let config = json!({
            "settings": {
                "webServerPort": 18080,
                "allowLanAccess": false
            }
        });

        let resolved = resolve_web_settings(&cli, &config);
        assert_eq!(
            resolved,
            WebSettings {
                enabled: false,
                port: 19876,
                allow_lan: true,
                public_origin: None,
                public_origin_source: "none",
            }
        );
    }

    #[test]
    fn resolve_web_settings_rejects_invalid_config_ports() {
        let cli = parse_cli(&["maapetitd"]);

        for invalid in [json!(0), json!(70000), json!(-1), json!("12701")] {
            let config = json!({ "settings": { "webServerPort": invalid } });
            let resolved = resolve_web_settings(&cli, &config);
            assert_eq!(resolved.port, maapetit_web::DEFAULT_PORT);
        }
    }

    #[test]
    fn cli_rejects_zero_port_and_parses_log_levels() {
        assert!(Cli::try_parse_from(["maapetitd", "--port", "0"]).is_err());

        let cli = parse_cli(&["maapetitd", "--log-level", "debug"]);
        assert_eq!(
            log::LevelFilter::from(cli.log_level),
            log::LevelFilter::Debug
        );
    }

    #[test]
    fn resolve_dirs_uses_defaults_when_no_flags_passed() {
        let dirs = resolve_dirs(
            None,
            None,
            || Ok(PathBuf::from("/opt/maapetit")),
            || Ok(PathBuf::from("/var/lib/maapetit")),
        )
        .expect("default dirs should resolve");

        assert_eq!(
            dirs,
            RuntimeDirs {
                base_dir: PathBuf::from("/opt/maapetit"),
                data_dir: PathBuf::from("/var/lib/maapetit"),
            }
        );
    }

    #[test]
    fn resolve_dirs_defaults_data_dir_to_base_dir_when_base_dir_is_explicit() {
        let dirs = resolve_dirs(
            Some(Path::new("/srv/project")),
            None,
            || Err("default_base_dir should not be called".to_string()),
            || Err("default_data_dir should not be called".to_string()),
        )
        .expect("explicit base_dir should supply data_dir");

        assert_eq!(
            dirs,
            RuntimeDirs {
                base_dir: PathBuf::from("/srv/project"),
                data_dir: PathBuf::from("/srv/project"),
            }
        );
    }

    #[test]
    fn resolve_dirs_respects_explicit_data_dir_with_default_or_explicit_base_dir() {
        let with_default_base = resolve_dirs(
            None,
            Some(Path::new("/tmp/data")),
            || Ok(PathBuf::from("/srv/default-base")),
            || Err("default_data_dir should not be called".to_string()),
        )
        .expect("explicit data_dir with default base_dir should resolve");

        assert_eq!(
            with_default_base,
            RuntimeDirs {
                base_dir: PathBuf::from("/srv/default-base"),
                data_dir: PathBuf::from("/tmp/data"),
            }
        );

        let both_explicit = resolve_dirs(
            Some(Path::new("/srv/base")),
            Some(Path::new("/tmp/data")),
            || Err("default_base_dir should not be called".to_string()),
            || Err("default_data_dir should not be called".to_string()),
        )
        .expect("explicit base_dir and data_dir should resolve");

        assert_eq!(
            both_explicit,
            RuntimeDirs {
                base_dir: PathBuf::from("/srv/base"),
                data_dir: PathBuf::from("/tmp/data"),
            }
        );
    }

    #[test]
    fn resolve_dirs_propagates_default_lookup_errors() {
        let base_err = resolve_dirs(
            None,
            None,
            || Err("no exe dir".to_string()),
            || Ok(PathBuf::from("/var/data")),
        );
        assert_eq!(base_err, Err("no exe dir".to_string()));

        let data_err = resolve_dirs(
            None,
            None,
            || Ok(PathBuf::from("/opt/base")),
            || Err("no data dir".to_string()),
        );
        assert_eq!(data_err, Err("no data dir".to_string()));
    }
}

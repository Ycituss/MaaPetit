#![forbid(unsafe_code)]

use super::*;

static CLI: OnceLock<Cli> = OnceLock::new();

#[derive(Parser)]
#[command(
    disable_help_flag = true,
    disable_version_flag = true,
    disable_help_subcommand = true,
    ignore_errors = true
)]
pub struct Cli {
    #[arg(long)]
    pub autostart: bool,
    #[arg(long, hide = true)]
    pub wait_for_host: bool,
    #[arg(short = 'h', long)]
    pub help: bool,
    #[arg(short = 'i', long = "instance")]
    pub instance: Option<String>,
    #[arg(short = 'q', long = "quit-after-run")]
    pub quit_after_run: bool,
    #[arg(long = "replace-pid", hide = true)]
    pub replace_pid: Option<u32>,
}

pub fn init_cli() -> &'static Cli {
    CLI.get_or_init(|| {
        let cli = Cli::parse();
        if cli.help {
            #[cfg(windows)]
            let attach = winsafe::AttachConsole(winsafe::PidParent::Parent);

            print!("{}", get_cli_help_text());

            use std::io::Write;
            let _ = std::io::stdout().flush();

            #[cfg(windows)]
            if attach.is_ok() {
                let _ = winsafe::FreeConsole();
            };

            std::process::exit(0);
        }
        cli
    })
}

fn get_cli_help_text() -> String {
    let exe_name = std::env::current_exe()
        .ok()
        .and_then(|path| {
            path.file_name()
                .map(|name| name.to_string_lossy().into_owned())
        })
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| "mxu".to_string());

    format!(
        "\
MXU 命令行参数

用法:
  {exe_name} [参数]

参数:
  -h, --help
      显示本帮助并退出

  --autostart
      以开机自启动模式运行，并触发自动执行逻辑
      通常由 MXU 创建的系统自启动任务自动传入

  -i, --instance <实例名>
      指定自动执行时使用的实例名
      仅在 --autostart 模式下生效
      重名时跳过本次自动执行，未找到时沿用设置中的默认实例
      也支持 -i=<实例名> 与 --instance=<实例名> 写法

  -q, --quit-after-run
      当本次启动实际触发自动执行后，在任务完成时自动退出

示例:
  {exe_name} --autostart --instance \"日常任务\"
  {exe_name} --autostart -i \"日常任务\" --quit-after-run
"
    )
}

/// 检查本次启动是否来自开机自启动（通过 --autostart 参数判断）
pub fn is_autostart() -> bool {
    init_cli().autostart
}

/// 获取命令行 -i/--instance 参数指定的启动实例名称
pub fn get_start_instance() -> Option<String> {
    init_cli().instance.clone()
}

/// 检查命令行是否包含 -q/--quit-after-run 参数（任务完成后关闭自身）
pub fn has_quit_after_run_flag() -> bool {
    init_cli().quit_after_run
}

/// 获取应用内重启交接时传入的旧进程 PID（环境变量优先，命令行 `--replace-pid` 兜底）。
///
/// `AppHandle::restart()` 会原样复用当前进程的 argv，`restart_as_admin` 传过的
/// `--replace-pid` 因此会一代代继承成陈旧 PID；环境变量每次重启都会重写，优先级更高。
pub fn get_replace_pid() -> Option<u32> {
    std::env::var(crate::single_instance::REPLACE_PID_ENV)
        .ok()
        .and_then(|raw| raw.trim().parse::<u32>().ok())
        .or(init_cli().replace_pid)
}

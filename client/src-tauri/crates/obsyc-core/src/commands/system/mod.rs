//! 系统相关命令
//!
//! 提供权限检查、系统信息查询、全局选项设置等功能

use super::types::SystemInfo;
use super::types::WebView2DirInfo;
use clap::Parser;
#[cfg(windows)]
use log::warn;
use obsyc_obsyc::EventBus;
use obsyc_obsyc::ObsycState;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
#[cfg(windows)]
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::sync::OnceLock;
use std::time::Duration;

/// 维护 CLI 的诊断输出。
///
/// Windows release 构建是 windows_subsystem = "windows"，没有控制台；
/// eprintln! 在 stderr 写入失败时会 panic，从而中断卸载清理。
/// 这里显式忽略写入错误，保证清理流程始终执行完毕。
macro_rules! maintenance_note {
    ($($arg:tt)*) => {{
        use std::io::Write;
        let _ = writeln!(std::io::stderr(), $($arg)*);
    }};
}

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

mod cli;
pub use cli::*;

mod maintenance;
pub use maintenance::*;

mod autostart;
pub use autostart::*;

mod platform;
pub use platform::*;

#[cfg(windows)]
mod windows_tasks;
#[cfg(windows)]
use windows_tasks::*;

mod shutdown;
pub use shutdown::*;

mod hotkeys;
pub use hotkeys::*;

#[cfg(test)]
mod tests;

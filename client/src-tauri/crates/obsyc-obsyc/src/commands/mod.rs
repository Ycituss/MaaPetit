//! Obsyc 核心业务命令与运行时服务模块（无 Tauri 依赖）

pub(crate) mod library_path;
pub(crate) mod types;
pub(crate) mod utils;

pub(crate) mod discovery;
pub(crate) mod library_diagnostics;
pub(crate) mod obsyc_agent;
pub(crate) mod obsyc_core;
pub(crate) mod obsyc_library;
pub(crate) mod run;
pub(crate) mod state;
pub(crate) mod toolkit;
pub(crate) mod window_hold;

#[cfg(windows)]
mod task_power;
#[cfg(windows)]
mod uid_mask;
mod uid_mask_style;

pub mod shop_ocr;

//! 下载相关命令
//!
//! 提供流式文件下载功能，支持进度回调和取消

use log::{error, info, warn};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use super::types::GitHubRelease;
use super::update_mirrors::{self, AssetIntegrity, IntegritySource};
use obsyc_config::AppConfigState;
use obsyc_config::CredentialKind;
use reqwest::header::{ACCEPT, AUTHORIZATION};

use super::types::{DownloadProgressEvent, DownloadResult};
use super::update::move_to_old_folder;
use obsyc_platform::build_user_agent;

mod proxy;
pub(crate) use proxy::*;

mod github;
pub use github::*;

mod transfer;
pub use transfer::*;

#[cfg(test)]
mod tests;

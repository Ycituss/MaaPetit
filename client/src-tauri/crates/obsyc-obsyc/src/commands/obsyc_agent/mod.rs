//! Agent 相关命令
//!
//! 提供 ObsycFramework Agent 启动和管理功能

use log::{debug, error, info, warn};
use std::collections::{HashMap, VecDeque};
use std::fs::OpenOptions;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread;

use crate::events::{AgentEventPayload, RadiantCatchData};
use chrono::Local;
use serde::Deserialize;

use crate::events::{CoreEvent, EventBus};
use obsyc_framework::agent_client::AgentClient;
use obsyc_framework::resource::Resource;
use obsyc_framework::tasker::Tasker;
use obsyc_hdr::{BoundAgentClient, BoundTasker, ManagedController};

use super::types::{AgentConfig, ObsycState, TaskStart};
use super::utils::{emit_instance_callback, handle_task_callback};
use crate::agent::{Agent, Process};
use obsyc_storage::{get_logs_dir, normalize_path};
use regex::Regex;
use std::sync::LazyLock;
use std::time::{Duration, Instant};

#[cfg(windows)]
mod job_object;
#[cfg(windows)]
pub use job_object::child_process_job;

mod events;
use events::*;

mod launch;
pub use launch::*;

mod lifecycle;
pub use lifecycle::*;

#[cfg(test)]
mod tests;

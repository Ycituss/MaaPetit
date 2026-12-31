//! The lock file that keeps the desktop client, the web server and the agent from writing one
//! folder of records at the same time.
use std::{fs::File, path::Path};

/// Hold the lock file at `path` until the returned file is dropped. Its folder must exist; `name`
/// is what the records are called in an error.
pub(crate) fn lock_file(path: &Path, name: &str) -> Result<File, String> {
    let lock = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(path)
        .map_err(|_| format!("无法打开{name}锁文件。"))?;
    lock.lock().map_err(|_| format!("无法锁定{name}。"))?;
    Ok(lock)
}

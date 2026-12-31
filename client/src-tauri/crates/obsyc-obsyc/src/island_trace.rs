//! Local, opt-in diagnostics. No account IDs, raw session IDs, game text or paths on disk.
use serde::{Deserialize, Serialize};
use std::{
    collections::hash_map::RandomState,
    fs::{self, File, OpenOptions},
    hash::BuildHasher,
    io::Write,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicU64, Ordering},
        mpsc, Arc, Mutex, OnceLock,
    },
};

const LIMIT: u64 = 4 * 1024 * 1024;
static TRACE: OnceLock<Trace> = OnceLock::new();

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Stage {
    Receive,
    Duplicate,
    Gap,
    Read,
    Coalesced,
    Unchanged,
    Recovery,
    Timeout,
    Commit,
    Frame,
    Fish,
    Insect,
    Shore,
    Show,
    Hide,
    Shutdown,
    Create,
    Destroy,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Source {
    Host,
    Island,
    Stats,
    Resident,
    Debug,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Timing {
    pub recognition_us: Option<u64>,
    pub confirmed_us: Option<u64>,
    pub written_us: u64,
    pub sent_us: u64,
}

#[derive(Serialize)]
struct Sample {
    source: Source,
    stage: Stage,
    at_us: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    session: Option<String>,
    revision: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    timing: Option<Timing>,
    dropped: u64,
}

struct Trace {
    tx: Mutex<Option<mpsc::SyncSender<Sample>>>,
    done: Mutex<mpsc::Receiver<()>>,
    salt: RandomState,
    dropped: Arc<AtomicU64>,
}

pub fn enabled() -> bool {
    TRACE.get().is_some()
}

pub fn start(directory: &Path) -> std::io::Result<()> {
    if std::env::var_os("OBSYC_ISLAND_DIAGNOSTICS").as_deref() != Some("1".as_ref()) || enabled()
    {
        return Ok(());
    }
    fs::create_dir_all(directory)?;
    let path = directory.join("island-timeline.jsonl");
    let file = File::create(&path)?;
    let (tx, rx) = mpsc::sync_channel(1024);
    let (finished, done) = mpsc::channel();
    let dropped = Arc::new(AtomicU64::new(0));
    let total = dropped.clone();
    std::thread::Builder::new()
        .name("island-trace".into())
        .spawn(move || {
            if write_trace(path, file, rx, &total).is_err() {
                log::warn!("Island diagnostics stopped after a write failure");
            }
            let _ = finished.send(());
        })?;
    let _ = TRACE.set(Trace {
        tx: Mutex::new(Some(tx)),
        done: Mutex::new(done),
        salt: RandomState::new(),
        dropped,
    });
    Ok(())
}

/// Disconnect producers, drain queued samples and wait only at process exit.
pub fn shutdown() {
    let Some(trace) = TRACE.get() else { return };
    let sender = trace
        .tx
        .lock()
        .unwrap_or_else(|err| err.into_inner())
        .take();
    if sender.is_none() {
        return;
    }
    drop(sender);
    if let Ok(done) = trace.done.lock() {
        let _ = done.recv_timeout(std::time::Duration::from_millis(250));
    }
}

fn write_trace(
    path: PathBuf,
    mut file: File,
    rx: mpsc::Receiver<Sample>,
    dropped: &AtomicU64,
) -> std::io::Result<()> {
    let mut size = 0;
    let end = std::iter::once_with(|| Sample {
        source: Source::Host,
        stage: Stage::Shutdown,
        session: None,
        revision: 0,
        at_us: now_us(),
        timing: None,
        dropped: dropped.load(Ordering::Relaxed),
    });
    for sample in rx.into_iter().chain(end) {
        let mut bytes = serde_json::to_vec(&sample)?;
        bytes.push(b'\n');
        if size + bytes.len() as u64 > LIMIT {
            drop(file);
            fs::rename(&path, path.with_extension("previous.jsonl"))?;
            file = OpenOptions::new()
                .create_new(true)
                .write(true)
                .open(&path)?;
            size = 0;
        }
        file.write_all(&bytes)?;
        size += bytes.len() as u64;
    }
    Ok(())
}

pub fn now_us() -> u64 {
    chrono::Utc::now().timestamp_micros() as u64
}

pub fn mark(source: Source, stage: Stage, session: Option<&str>, revision: u64, at_us: u64) {
    record(source, stage, session, revision, at_us, None);
}

pub(crate) fn record(
    source: Source,
    stage: Stage,
    session: Option<&str>,
    revision: u64,
    at_us: u64,
    timing: Option<Timing>,
) {
    let Some(trace) = TRACE.get() else { return };
    let sample = Sample {
        source,
        stage,
        at_us: if at_us == 0 { now_us() } else { at_us },
        session: session.map(|id| format!("{:016x}", trace.salt.hash_one(id))),
        revision,
        timing,
        dropped: trace.dropped.load(Ordering::Relaxed),
    };
    // Never wait for the disk writer or for a full queue.
    let Ok(sender) = trace.tx.lock() else { return };
    let Some(tx) = sender.as_ref() else { return };
    if tx.try_send(sample).is_err() {
        trace.dropped.fetch_add(1, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn final_marker_follows_queued_records_and_includes_tail_drops() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.jsonl");
        let (tx, rx) = mpsc::sync_channel(1);
        let sample = || Sample {
            source: Source::Island,
            stage: Stage::Fish,
            session: None,
            revision: 0,
            at_us: 1,
            timing: None,
            dropped: 0,
        };
        assert!(tx.try_send(sample()).is_ok());
        let dropped = AtomicU64::new(0);
        if tx.try_send(sample()).is_err() {
            dropped.fetch_add(1, Ordering::Relaxed);
        }
        drop(tx);
        write_trace(path.clone(), File::create(&path).unwrap(), rx, &dropped).unwrap();
        let rows: Vec<serde_json::Value> = fs::read_to_string(path)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0]["stage"], "fish");
        assert_eq!(rows[1]["stage"], "shutdown");
        assert_eq!(rows[1]["dropped"], 1);
    }
}

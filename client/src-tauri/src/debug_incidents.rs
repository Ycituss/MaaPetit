//! Only error snapshots and their immediate aftermath cross the disk boundary.
use serde_json::{json, Value};
use std::{
    collections::{HashMap, VecDeque},
    fs::{self, OpenOptions},
    io::{self, BufRead, BufReader, BufWriter, Write},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::{self, SyncSender},
        Arc, OnceLock,
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

const DAY: u64 = 86_400_000;
const TAIL: u64 = 10_000;
const INCIDENT_BYTES: usize = 4 * 1024 * 1024;
const ARCHIVE_BYTES: u64 = 64 * 1024 * 1024;
static DIR: OnceLock<PathBuf> = OnceLock::new();
enum Job {
    Append(Batch),
    Flush(mpsc::Sender<()>),
    Clear(mpsc::Sender<io::Result<u64>>),
}

static TX: OnceLock<SyncSender<Job>> = OnceLock::new();
static FAILED: AtomicBool = AtomicBool::new(false);

pub(crate) fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

struct Batch {
    name: String,
    events: Vec<Arc<Value>>,
    create: bool,
}
struct Active {
    name: String,
    until: u64,
    bytes: usize,
    task: Option<u64>,
}
#[derive(Default)]
pub(super) struct Capture {
    active: HashMap<String, Active>,
}

pub(crate) fn is_failure(e: &Value) -> bool {
    if e["outcome"] == "stopped" {
        return false;
    }
    let msg = e["message"].as_str().unwrap_or_default();
    e["level"] == "error"
        || msg == "Tasker.Task.Failed"
        || matches!(
            e["outcome"].as_str(),
            Some("failed" | "timeout" | "exception" | "network_failed")
        )
        || (e["source"] == "Agent"
            && (msg.contains("[ERROR]")
                || msg.contains("[ERR]")
                || msg.starts_with("Traceback (most recent call last)")))
}

impl Capture {
    fn batch(&mut self, entries: &VecDeque<(usize, Arc<Value>)>) -> Option<Batch> {
        let (size, e) = entries.back()?;
        let at = e["at"].as_u64()?;
        let instance = e["instance"].as_str().unwrap_or_default();
        let task = e["task_id"].as_u64();
        self.active.retain(|_, a| a.until >= at);
        if e["message"] == "Tasker.Task.Starting" {
            self.active.remove(instance);
        }
        if let Some(active) = self.active.get_mut(instance) {
            if task.is_none() || active.task.is_none() || active.task == task {
                if active.bytes + size + 1 > INCIDENT_BYTES {
                    self.active.remove(instance);
                    FAILED.store(true, Ordering::Relaxed);
                    if !is_failure(e) {
                        return None;
                    }
                } else {
                    if active.task.is_none() {
                        active.task = task;
                    }
                    active.bytes += size + 1;
                    if is_failure(e) {
                        active.until = at + TAIL;
                    }
                    return Some(Batch {
                        name: active.name.clone(),
                        events: vec![e.clone()],
                        create: false,
                    });
                }
            }
        }
        if !is_failure(e) {
            return None;
        }
        let name = format!(
            "incident-{at}-{}-{}.jsonl",
            std::process::id(),
            e["cursor"].as_u64()?
        );
        let mut events = Vec::new();
        let mut bytes = 0;
        for (len, v) in entries.iter().rev() {
            if v["instance"] != e["instance"] {
                continue;
            }
            let id = v["task_id"].as_u64();
            if task.is_none() && at.saturating_sub(v["at"].as_u64().unwrap_or_default()) > 30000 {
                break;
            }
            if id.is_none() || id == task || task.is_none() {
                bytes += len + 1;
                events.push(v.clone());
            }
            if v["message"] == "Tasker.Task.Starting" {
                break;
            }
        }
        events.reverse();
        self.active.insert(
            instance.into(),
            Active {
                name: name.clone(),
                until: at + TAIL,
                bytes,
                task,
            },
        );
        Some(Batch {
            name,
            events,
            create: true,
        })
    }

    pub(super) fn record(&mut self, entries: &VecDeque<(usize, Arc<Value>)>) {
        if let Some(tx) = TX.get() {
            if let Some(batch) = self.batch(entries) {
                if tx.try_send(Job::Append(batch)).is_err() {
                    FAILED.store(true, Ordering::Relaxed);
                }
            }
        }
    }
}

// Don't persist tokens, player identifiers, user paths or arbitrary OCR payloads.
fn has_word(text: &str, word: &str) -> bool {
    text.match_indices(word).any(|(i, _)| {
        let before = text[..i].chars().next_back();
        let after = text[i + word.len()..].chars().next();
        !before.is_some_and(|c| c.is_ascii_alphanumeric())
            && !after.is_some_and(|c| c.is_ascii_alphanumeric())
    })
}

fn sanitize(value: &mut Value) {
    match value {
        Value::Object(obj) => {
            obj.retain(|k, _| {
                let key = k.to_ascii_lowercase();
                ![
                    "token",
                    "password",
                    "authorization",
                    "clipboard",
                    "ocr",
                    "star_code",
                    "cookie",
                    "secret",
                ]
                .iter()
                .any(|word| key.contains(word))
                    && !has_word(&key.replace('_', " "), "uid")
            });
            for v in obj.values_mut() {
                sanitize(v);
            }
        }
        Value::Array(a) => {
            for v in a {
                sanitize(v)
            }
        }
        Value::String(s) => {
            let lower = s.to_lowercase();
            if [
                "token",
                "bearer ",
                "authorization",
                "cookie",
                "password",
                "secret",
                "星空码",
                "兑换码",
                "clipboard",
                "users\\",
                "/users/",
                "/home/",
                "api_key",
                "api-key",
            ]
            .iter()
            .any(|word| lower.contains(word))
                || has_word(&lower, "uid")
            {
                *s = "[redacted]".into();
            }
        }
        _ => {}
    }
}

fn write_batch(dir: &Path, mut batch: Batch) -> io::Result<u64> {
    if dir.is_symlink() {
        return Err(io::ErrorKind::InvalidInput.into());
    }
    fs::create_dir_all(dir)?;
    let path = dir.join(batch.name);
    if !batch.create && !fs::symlink_metadata(&path)?.file_type().is_file() {
        return Err(io::ErrorKind::InvalidData.into());
    }
    let file = OpenOptions::new()
        .append(true)
        .create_new(batch.create)
        .open(path)?;
    // Bound repeated failures even if the same task never settles.
    let before = file.metadata()?.len();
    if before >= INCIDENT_BYTES as u64 {
        return Err(io::ErrorKind::FileTooLarge.into());
    }
    let mut out = BufWriter::new(file);
    for e in &mut batch.events {
        let event = Arc::make_mut(e);
        sanitize(event);
        serde_json::to_writer(&mut out, event)?;
        out.write_all(b"\n")?;
    }
    out.flush()?;
    Ok(out.get_ref().metadata()?.len().saturating_sub(before))
}

fn timestamp(name: &str) -> Option<u64> {
    let mut parts = name
        .strip_prefix("incident-")?
        .strip_suffix(".jsonl")?
        .split('-');
    let at = parts.next()?.parse().ok()?;
    parts.next()?.parse::<u32>().ok()?;
    parts.next()?.parse::<u64>().ok()?;
    parts.next().is_none().then_some(at)
}

pub(crate) fn inventory(dir: &Path, at: u64, clean: bool) -> io::Result<Vec<(u64, String)>> {
    let mut list = Vec::new();
    if dir.is_symlink() {
        return Err(io::ErrorKind::InvalidInput.into());
    }
    if !dir.exists() {
        return Ok(list);
    }
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();
        let Some(start) = timestamp(&name) else {
            continue;
        };
        if !entry.file_type()?.is_file() {
            continue;
        }
        if at.saturating_sub(start) >= DAY {
            if clean && fs::remove_file(entry.path()).is_err() {
                FAILED.store(true, Ordering::Relaxed);
            }
        } else {
            list.push((start, name));
        }
    }
    list.sort_unstable_by(|a, b| b.cmp(a));
    if clean {
        let mut bytes = 0;
        let mut keep = 0;
        for (_, name) in &list {
            let path = dir.join(name);
            bytes += path.metadata()?.len();
            if bytes > ARCHIVE_BYTES {
                fs::remove_file(path)?;
            } else {
                keep += 1;
            }
        }
        list.truncate(keep);
    }
    Ok(list)
}

pub(crate) fn directory() -> Option<&'static Path> {
    DIR.get().map(PathBuf::as_path)
}

pub(crate) fn flush() -> bool {
    let (tx, rx) = mpsc::channel();
    TX.get().is_some_and(|q| q.try_send(Job::Flush(tx)).is_ok())
        && rx.recv_timeout(Duration::from_secs(2)).is_ok()
        && !FAILED.load(Ordering::Relaxed)
}

fn remove_incidents(dir: &Path) -> io::Result<u64> {
    let files = inventory(dir, 0, false)?;
    for (_, name) in &files {
        fs::remove_file(dir.join(name))?;
    }
    FAILED.store(false, Ordering::Relaxed);
    Ok(files.len() as u64)
}

pub(super) fn clear() -> Result<u64, String> {
    let (tx, rx) = mpsc::channel();
    let err = || "无法清理错误上下文".to_owned();
    TX.get()
        .ok_or_else(err)?
        .try_send(Job::Clear(tx))
        .map_err(|_| err())?;
    rx.recv_timeout(Duration::from_secs(3))
        .map_err(|_| err())?
        .map_err(|_| err())
}
pub(super) fn start(dir: PathBuf) {
    if DIR.set(dir.clone()).is_err() {
        return;
    }
    let (tx, rx) = mpsc::sync_channel(128);
    let _ = TX.set(tx);
    let started = std::thread::Builder::new()
        .name("debug-incident-writer".into())
        .spawn(move || {
            let mut sweep = Instant::now();
            let mut written = 0;
            loop {
                if Instant::now() >= sweep {
                    if inventory(&dir, now(), true).is_err() {
                        FAILED.store(true, Ordering::Relaxed);
                    }
                    written = 0;
                    sweep = Instant::now() + Duration::from_secs(60);
                }
                match rx.recv_timeout(sweep.saturating_duration_since(Instant::now())) {
                    Ok(Job::Flush(done)) => {
                        let _ = done.send(());
                    }
                    Ok(Job::Clear(done)) => {
                        let _ = done.send(remove_incidents(&dir));
                    }
                    Ok(Job::Append(batch)) => {
                        match write_batch(&dir, batch) {
                            Ok(bytes) => {
                                written += bytes;
                                FAILED.store(false, Ordering::Relaxed);
                            }
                            Err(_) => FAILED.store(true, Ordering::Relaxed),
                        }
                        if written >= INCIDENT_BYTES as u64 {
                            sweep = Instant::now();
                        }
                    }
                    Err(mpsc::RecvTimeoutError::Timeout) => {}
                    Err(_) => break,
                }
            }
        });
    if started.is_err() {
        FAILED.store(true, Ordering::Relaxed);
    }
}

/// Only read files selected by the current, unexpired inventory. Both renderers
/// use the writer's byte budget and tolerate a partially written last line.
pub(crate) fn read_events(dir: &Path, list: &[(u64, String)], name: &str) -> io::Result<Vec<Value>> {
    use std::io::Read;
    if !list.iter().any(|(_, k)| k == name) {
        return Err(io::Error::new(io::ErrorKind::NotFound, "expired"));
    }
    let file = fs::File::open(dir.join(name))?;
    let mut events = Vec::new();
    for line in BufReader::new(file.take(INCIDENT_BYTES as u64)).lines() {
        let Ok(line) = line else { break };
        let Ok(e) = serde_json::from_str::<Value>(&line) else { continue };
        if e["cursor"].is_u64() && e["at"].is_u64() {
            events.push(e);
        }
    }
    Ok(events)
}

#[tauri::command]
pub(crate) async fn debug_incidents(
    window: tauri::Window,
    id: Option<String>,
) -> Result<Value, String> {
    if window.label() != "debug-overlay" {
        return Err("debug overlay only".into());
    }
    let dir = DIR.get().ok_or("unavailable")?.clone();
    tauri::async_runtime::spawn_blocking(move || -> Result<Value, String> {
        let list = inventory(&dir, now(), false).map_err(|e| e.to_string())?;
        if let Some(name) = id {
            let events = read_events(&dir, &list, &name).map_err(|e|e.to_string())?;
            return Ok(json!(events));
        }
        Ok(json!({"items":list,"failed":FAILED.load(Ordering::Relaxed)}))
    })
    .await
    .map_err(|e| e.to_string())?
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn task_failure_keeps_normal_lines_without_inventory_in_saved_context() {
        let mut capture = Capture::default();
        let mut entries = VecDeque::new();
        let batch = "ready\n__OBSYC_LABELS_V1__{\"stock\":{\"青月季株\":106}}\nretry";
        let mut event = crate::debug_trace::agent_entry("a", "mixed", batch).unwrap();
        event["at"] = json!(100);
        event["cursor"] = json!(1);
        entries.push_back((10, Arc::new(event)));
        assert!(capture.batch(&entries).is_none());
        let error = json!({"cursor":2,"at":101,"instance":"a","message":"Tasker.Task.Failed"});
        entries.push_back((10, Arc::new(error)));
        let incident = capture.batch(&entries).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(&incident.name);
        write_batch(dir.path(), incident).unwrap();
        let text = fs::read_to_string(path).unwrap();
        assert!(text.contains("ready") && text.contains("retry"));
        assert!(!text.contains("__OBSYC_LABELS") && !text.contains("青月季株"));
    }

    #[test]
    fn archive_budget_keeps_newest_and_skips_unrelated_files() {
        let dir = tempfile::tempdir().unwrap();
        let old = dir.path().join("incident-1-2-3.jsonl");
        fs::File::create(&old)
            .unwrap()
            .set_len(ARCHIVE_BYTES)
            .unwrap();
        let new = dir.path().join("incident-2-2-4.jsonl");
        fs::write(&new, "{}").unwrap();
        let list = inventory(dir.path(), 3, true).unwrap();
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].0, 2);
        assert!(new.exists() && !old.exists());
    }

    #[test]
    fn repeated_failures_extend_tail_but_a_new_task_stops_it() {
        let mut capture = Capture::default();
        let mut q = VecDeque::new();
        let mut add = |at, task, message| {
            q.push_back((10, Arc::new(json!({"cursor": at, "at": at, "instance": "a", "task_id": task, "message": message}))));
            capture.batch(&q)
        };
        let start = add(1, 7, "Tasker.Task.Failed").unwrap();
        assert!(add(2, 8, "other").is_none());
        assert_eq!(add(9000, 7, "Tasker.Task.Failed").unwrap().name, start.name);
        assert_eq!(add(16000, 7, "recover").unwrap().name, start.name);
        assert!(add(19001, 7, "late").is_none());
        assert!(add(20000, 7, "Tasker.Task.Failed").unwrap().create);
        assert!(add(20001, 8, "Tasker.Task.Starting").is_none());
        assert!(add(20002, 8, "next").is_none());
    }

    #[test]
    fn errors_only_scoped_context_and_expiry() {
        let mut capture = Capture::default();
        let mut q = VecDeque::new();
        for i in 0..4 {
            q.push_back((0,Arc::new(json!({"cursor":i,"task_id":4,"at":100+i,"instance":if i==1{"b"}else{"a"},"message":if i==2{"Node.Recognition.Failed"}else{"ok"}}))));
            assert!(capture.batch(&q).is_none());
        }
        q.push_back((0,Arc::new(json!({"cursor":4,"task_id":4,"instance":"a","at":104,"level":"error","message":"token=private"}))));
        let first = capture.batch(&q).unwrap();
        assert_eq!(first.events.len(), 4);
        let dir = std::env::temp_dir().join(format!("mp-island-{}-{}", std::process::id(), now()));
        let path = dir.join(&first.name);
        write_batch(&dir, first).unwrap();
        q.push_back((
            0,
            Arc::new(json!({"cursor":5,"instance":"a","at":108,"message":"cleanup"})),
        ));
        write_batch(&dir, capture.batch(&q).unwrap()).unwrap();
        let content = fs::read_to_string(&path).unwrap();
        assert!(!content.contains("private"));
        assert!(content.contains("cleanup"));
        let other = dir.join("keep.jsonl");
        fs::write(&other, "keep").unwrap();
        assert_eq!(inventory(&dir, DAY + 103, true).unwrap().len(), 1);
        assert!(inventory(&dir, DAY + 104, true).unwrap().is_empty());
        assert!(!path.exists() && other.exists());
        fs::write(dir.join("incident-888-9-2.jsonl"), "{}").unwrap();
        assert_eq!(remove_incidents(&dir).unwrap(), 1);
        assert!(other.exists());
        fs::remove_file(other).unwrap();
        fs::remove_dir(dir).unwrap();
    }
}

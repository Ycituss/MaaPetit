#![forbid(unsafe_code)]

use super::*;

const CLIENT_EVENT_PREFIX: &str = "__OBSYC_EVENT_V1__";
const MAX_CLIENT_EVENT_BYTES: usize = 8 * 1024;

#[derive(Deserialize)]
struct RawAgentEvent {
    v: u8,
    event_id: String,
    kind: String,
    occurred_at: String,
    data: RadiantCatchData,
}

pub(super) fn parse_agent_event_line(line: &str) -> Result<Option<AgentEventPayload>, String> {
    let Some(encoded) = line.strip_prefix(CLIENT_EVENT_PREFIX) else {
        return Ok(None);
    };
    if encoded.len() > MAX_CLIENT_EVENT_BYTES {
        return Err("client event exceeds size limit".to_string());
    }

    let raw: RawAgentEvent =
        serde_json::from_str(encoded).map_err(|err| format!("invalid client event JSON: {err}"))?;
    if raw.v != 1 {
        return Err(format!("unsupported client event version: {}", raw.v));
    }
    if raw.kind != "fishing.radiant_catch" {
        return Err(format!("unsupported client event kind: {}", raw.kind));
    }
    if !matches!(raw.data.mode.as_str(), "coastal" | "inland_lake") {
        return Err(format!("unsupported radiant-catch mode: {}", raw.data.mode));
    }
    if raw.event_id.is_empty()
        || raw.event_id.len() > 64
        || !raw
            .event_id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-')
    {
        return Err("invalid client event id".to_string());
    }
    if raw.occurred_at.is_empty() || raw.occurred_at.len() > 64 {
        return Err("invalid client event timestamp".to_string());
    }
    if raw
        .data
        .fish_name
        .as_ref()
        .is_some_and(|name| name.chars().count() > 40)
    {
        return Err("client event fish name is too long".to_string());
    }

    Ok(Some(AgentEventPayload {
        v: raw.v,
        event_id: raw.event_id,
        kind: raw.kind,
        occurred_at: raw.occurred_at,
        instance_id: String::new(),
        data: raw.data,
    }))
}

/// One bounded queue per agent. Closing both pipes drains the last batch.
type Line = (&'static str, String);

pub(super) fn output(
    events: Arc<EventBus>,
    instance_id: String,
) -> std::sync::mpsc::SyncSender<Line> {
    let (tx, rx) = std::sync::mpsc::sync_channel(256);
    thread::spawn(move || {
        while let Some((stream, text)) = batch(&rx, Duration::from_millis(1)) {
            emit_agent_output(&events, &instance_id, stream, &text);
        }
    });
    tx
}

pub(super) fn batch(rx: &std::sync::mpsc::Receiver<Line>, window: Duration) -> Option<Line> {
    let (mut stream, mut text) = rx.recv().ok()?;
    let deadline = Instant::now() + window;
    while let Some(remaining) = deadline.checked_duration_since(Instant::now()) {
        let Ok((source, line)) = rx.recv_timeout(remaining) else {
            break;
        };
        if source != stream {
            stream = "mixed";
        }
        text.push('\n');
        text.push_str(&line);
    }
    Some((stream, text))
}

/// 发送 Agent 输出事件（经统一事件总线分发到 WebSocket 与可选桌面宿主）
fn emit_agent_output(events: &EventBus, instance_id: &str, stream: &str, line: &str) {
    let clean_line = strip_ansi_escapes(line);
    events.emit(CoreEvent::AgentOutput {
        instance_id: instance_id.to_string(),
        stream: stream.to_string(),
        line: clean_line,
    });
}

/// 发送 Agent 结构化业务事件（经统一事件总线分发到 WebSocket 与可选桌面宿主）
pub(super) fn emit_agent_event(events: &EventBus, event: AgentEventPayload) {
    events.emit(CoreEvent::AgentEvent(event));
}

/// 移除 ANSI 转义序列
static ANSI_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\x1b\[[0-9;?]*[A-Za-z]|\x1b\][^\x07]*\x07?").unwrap());

fn strip_ansi_escapes(s: &str) -> String {
    ANSI_RE.replace_all(s, "").into_owned()
}

/// 仅在连接失败时随错误一起带出的「最近输出」行数。
pub(super) const RECENT_OUTPUT_LINES: usize = 6;

type RecentOutput = Arc<Mutex<VecDeque<String>>>;

/// 按字符数截断，避免把整段堆栈写进错误提示或日志。
pub(super) fn truncate_for_log(text: &str, max_chars: usize) -> String {
    let mut chars = text.chars();
    let truncated: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{}…", truncated)
    } else {
        truncated
    }
}

pub(super) fn recent_output_new() -> RecentOutput {
    Arc::new(Mutex::new(VecDeque::new()))
}

pub(super) fn push_recent_output(recent: &RecentOutput, stream: &str, line: &str) {
    if let Ok(mut guard) = recent.lock() {
        guard.push_back(format!("[{}] {}", stream, truncate_for_log(line, 200)));
        while guard.len() > RECENT_OUTPUT_LINES {
            guard.pop_front();
        }
    }
}

pub(super) fn recent_output_tail(recent: &RecentOutput) -> String {
    match recent.lock() {
        Ok(guard) => guard.iter().cloned().collect::<Vec<_>>().join(" | "),
        Err(_) => String::new(),
    }
}

// stdout, stderr and connection diagnostics share one writer per process.
const AGENT_LOG_BYTES: u64 = 8 * 1024 * 1024;

#[derive(Default)]
pub(super) struct AgentLog {
    file: Option<std::fs::File>,
    written: u64,
}

impl AgentLog {
    fn append(&mut self, path: &Path, line: &str, cap: u64) -> std::io::Result<()> {
        if self.file.is_none() {
            let file = OpenOptions::new().create(true).append(true).open(path)?;
            self.written = file.metadata()?.len();
            self.file = Some(file);
        }
        let size = line.len() as u64;
        if size > cap {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "oversized log line",
            ));
        }
        if self.written.saturating_add(size) > cap {
            // Close our own handle before renaming on Windows. On failure retry on
            // the next write without appending beyond the configured budget.
            self.file.take();
            std::fs::rename(path, path.with_extension("previous.log"))?;
            self.file = Some(OpenOptions::new().create_new(true).write(true).open(path)?);
            self.written = 0;
        }
        let result = self.file.as_mut().unwrap().write_all(line.as_bytes());
        if result.is_ok() {
            self.written += size;
        } else {
            self.file.take();
        }
        result
    }
}

pub(super) fn append_agent_log(log_file: &Arc<Mutex<AgentLog>>, path: &Path, line: &str) {
    if let Ok(mut guard) = log_file.lock() {
        let timestamp = Local::now().format("%Y-%m-%d %H:%M:%S");
        let text = if line.len() > 65536 {
            format!(
                "{} {}… [truncated]\n",
                timestamp,
                &line[..line.floor_char_boundary(65536)]
            )
        } else {
            format!("{} {}\n", timestamp, line)
        };
        let _ = guard.append(path, &text, AGENT_LOG_BYTES);
    }
}

#[test]
fn agent_log_keeps_only_previous_and_current_segments() {
    let dir = std::env::temp_dir().join(format!(
        "obsyc-log-{}-{}",
        std::process::id(),
        Local::now().timestamp_nanos_opt().unwrap()
    ));
    std::fs::create_dir(&dir).unwrap();
    let path = dir.join("agent.log");
    std::fs::write(&path, "1234").unwrap();
    let mut writer = AgentLog::default();
    for part in ["56", "中文", "a"] {
        writer.append(&path, part, 6).unwrap();
    }
    drop(writer);
    let backup = path.with_extension("previous.log");
    assert_eq!(std::fs::read_to_string(&backup).unwrap(), "中文");
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "a");
    std::fs::remove_file(backup).unwrap();
    std::fs::remove_file(path).unwrap();
    std::fs::remove_dir(dir).unwrap();
}

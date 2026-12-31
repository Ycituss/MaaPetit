//! 仅在打开失败反馈时读取框架日志。原始 details 可能包含配置和截图，不返回给界面。
use chrono::NaiveDateTime;
use serde::{Deserialize, Serialize};
use std::io::{BufRead, Read, Seek, SeekFrom};
use std::path::Path;

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Failure {
    task_id: i64,
    started_at: i64,
    failed_at: i64,
    node: String,
}

#[derive(Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct Node {
    timestamp: i64,
    task_id: i64,
    event: String,
    name: String,
}

#[derive(Deserialize)]
struct Details {
    task_id: i64,
    #[serde(default)]
    name: String,
    node_details: Option<Hit>,
}

#[derive(Deserialize)]
struct Hit {
    name: Option<String>,
}

pub async fn read_nodes(query: Failure) -> Vec<Node> {
    if query.task_id <= 0 || query.started_at > query.failed_at || query.node.is_empty() {
        return vec![];
    }
    tokio::task::spawn_blocking(move || {
        let dir = obsyc_storage::get_logs_dir();
        // Agent 和宿主可能重复记录同一批事件，只取能确认归属的一份。
        for file in ["agent/obsycfw.log", "obsycfw.log"] {
            if let Some(nodes) = from_tail(&dir.join(file), &query) {
                return nodes;
            }
        }
        vec![]
    })
    .await
    .unwrap_or_default()
}

fn from_tail(path: &Path, query: &Failure) -> Option<Vec<Node>> {
    const LIMIT: u64 = 512 * 1024;
    let metadata = path.symlink_metadata().ok()?;
    if !metadata.is_file() {
        return None;
    }
    // 将跳过半行也纳入读取限额，避免超长单行或并发写入使跳行越过本次快照。
    let mut file = super::open_log_tail(path, 0).ok()?;
    let size = file.get_ref().metadata().ok()?.len();
    file.seek(SeekFrom::Start(size.saturating_sub(LIMIT)))
        .ok()?;
    let mut reader = file.take(size.min(LIMIT));
    if size > LIMIT {
        reader.skip_until(b'\n').ok()?;
    }
    let mut tail = Vec::new();
    reader.read_to_end(&mut tail).ok()?;
    select_nodes(&String::from_utf8_lossy(&tail), query)
}

// [本地时间][INF][Px进程][Tx线程] ... [msg=Node.Action.Failed] [details={...}]
fn record(line: &str) -> Option<(i64, (&str, &str), &str)> {
    let mut parts = line.splitn(5, ']');
    let stamp = parts.next()?.strip_prefix('[')?;
    let _level = parts.next()?;
    let pid = parts.next()?.strip_prefix("[Px")?;
    let thread = parts.next()?.strip_prefix("[Tx")?;
    let time = NaiveDateTime::parse_from_str(stamp, "%Y-%m-%d %H:%M:%S%.f")
        .ok()?
        .and_local_timezone(chrono::Local)
        .single()?
        .timestamp_millis();
    Some((time, (pid, thread), parts.next()?))
}

fn event(body: &str) -> Option<(&str, Details)> {
    let (_, data) = body.split_once("!!!OnEventNotify!!! [handle=true] [msg=")?;
    let (msg, json) = data.split_once("] [details=")?;
    let mut d: Details = serde_json::from_str(json.trim_end().strip_suffix(']')?).ok()?;
    // 和反馈中的失败阶段一致：动作失败用实际命中节点，识别失败用搜索节点。
    if msg.starts_with("Node.PipelineNode.") {
        if let Some(hit) = d
            .node_details
            .take()
            .and_then(|hit| hit.name)
            .filter(|s| !s.is_empty())
        {
            d.name = hit;
        }
    }
    Some((msg, d))
}

fn select_nodes(text: &str, query: &Failure) -> Option<Vec<Node>> {
    // Agent 退出前不一定收到 Tasker.Task.Failed，以同编号、同节点的终止事件定位。
    let mut matches = text
        .lines()
        .enumerate()
        .filter(|(_, line)| line.contains("[msg=Node.PipelineNode.Failed]"))
        .filter_map(|(index, line)| {
            let (at, stream, body) = record(line)?;
            let (msg, d) = event(body)?;
            (msg == "Node.PipelineNode.Failed"
                && at.abs_diff(query.failed_at) <= 2000
                && d.task_id == query.task_id
                && d.name == query.node)
                .then_some((index, at, stream))
        });
    // 同一毫秒可能多次失败，以最后一次匹配的实际行号为界。
    let (mut last, mut end, stream) = matches.next()?;
    for (index, at, other) in matches {
        if other != stream {
            return None;
        }
        last = index;
        end = at;
    }

    let mut nodes = std::collections::VecDeque::new();
    let mut parent_active = false;
    let mut contexts = Vec::new();
    for (index, line) in text.lines().enumerate().take(last + 1).filter(|(_, line)| {
        line.contains("!!!OnEventNotify!!!") || line.contains("ObsycContextRunTask")
    }) {
        let Some((timestamp, key, body)) = record(line) else {
            continue;
        };
        if key != stream || timestamp > end || timestamp < query.started_at.saturating_sub(2000) {
            continue;
        }
        // Context.run_task 使用独立编号，只有同一执行流中明确的嵌套调用才接受子节点。
        // Windows 记录裸函数名，其他平台可能包含返回类型和参数。
        if body.contains("[ObsycContext.cpp]")
            && (body.contains("[ObsycContextRunTask]") || body.contains("ObsycContextRunTask("))
        {
            if body.trim_end().ends_with("| enter") && parent_active {
                let entry = body
                    .split_once("[entry=")
                    .and_then(|(_, s)| s.split_once(']'))
                    .map(|(entry, _)| entry);
                contexts.push((entry, None));
            } else if body.contains("| leave") {
                contexts.pop();
            }
            continue;
        }
        let Some((msg, d)) = event(body) else {
            continue;
        };
        if msg.starts_with("Tasker.Task.") {
            nodes.clear();
            parent_active = false;
            contexts.clear();
            continue;
        }
        let Some((kind, status)) = msg.rsplit_once('.') else {
            continue;
        };
        if !matches!(
            kind,
            "Node.PipelineNode" | "Node.Recognition" | "Node.Action" | "Node.NextList"
        ) || !matches!(status, "Starting" | "Succeeded" | "Failed")
            || d.name.is_empty()
            || d.name.len() > 160
            || !d
                .name
                .chars()
                .all(|c| c.is_alphanumeric() || "_.-".contains(c))
        {
            continue;
        }
        if d.task_id == query.task_id {
            parent_active = matches!(msg, "Node.Action.Starting" | "Node.Recognition.Starting");
            contexts.clear();
        } else {
            let Some((entry, child)) = contexts.last_mut() else {
                continue;
            };
            if child.is_none()
                && msg == "Node.PipelineNode.Starting"
                && *entry == Some(d.name.as_str())
            {
                *child = Some(d.task_id);
            }
            if *child != Some(d.task_id) {
                continue;
            }
        }
        let node = Node {
            timestamp,
            task_id: d.task_id,
            event: msg.to_owned(),
            name: d.name,
        };
        if nodes.back() != Some(&node) {
            if nodes.len() == 25 {
                nodes.pop_front();
            }
            nodes.push_back(node);
        }
        if index == last {
            return Some(nodes.into());
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    const PREFIX: &str = "[2026-12-15 19:43:38.373][INF][Px41][Tx20]";
    const ENTER: &str = "[ObsycContext.cpp][ObsycTaskId ObsycContextRunTask(...)] [entry=Child] | enter";
    const LEAVE: &str = "[ObsycContext.cpp][ObsycTaskId ObsycContextRunTask(...)] | leave, 123ms";

    fn failure() -> Failure {
        let at = record(PREFIX).unwrap().0;
        Failure {
            task_id: 81,
            started_at: at,
            failed_at: at + 1000,
            node: "Fish".into(),
        }
    }

    fn line(msg: &str, id: i64, name: &str) -> String {
        let details = serde_json::json!({"task_id":id,"name":name,"focus":"private","details":{"token":"secret"}});
        format!("{PREFIX}[EventDispatcher.hpp] !!!OnEventNotify!!! [handle=true] [msg={msg}] [details={details}] \n")
    }

    #[test]
    fn accepts_only_confirmed_children_and_does_not_return_raw_details() {
        let mut log = line("Node.Action.Starting", 81, "Fish");
        log += &line("Node.PipelineNode.Starting", 82, "Other");
        log += &format!("{PREFIX}{ENTER}\n");
        log += &line("Node.PipelineNode.Starting", 82, "Other");
        log += &line("Node.PipelineNode.Starting", 83, "Child");
        log += &line("Node.Action.Starting", 83, "Child").replace("Tx20", "Tx21");
        log += &line("Node.Action.Starting", 83, "Child").replace("Px41", "Px42");
        log += &line("Node.Action.Starting", 83, "Child");
        log += &line("Node.Action.Starting", 83, "Child");
        log += &format!("{PREFIX}{LEAVE}\n");
        log += &line("Node.Action.Succeeded", 83, "Child");
        log += &line("Node.Action.Failed", 81, "/private/log");
        log += &line("Node.PipelineNode.Failed", 81, "Fish");
        log += &line("Node.Action.Starting", 81, "Later");
        let nodes = select_nodes(&log, &failure()).unwrap();
        assert_eq!(
            nodes.iter().map(|n| n.task_id).collect::<Vec<_>>(),
            [81, 83, 83, 81]
        );
        let data = serde_json::to_string(&nodes).unwrap();
        assert!(!data.contains("private") && !data.contains("secret") && !data.contains("Other"));
    }

    #[test]
    fn follows_windows_context_markers_without_a_function_signature() {
        let mut log = line("Node.Action.Starting", 81, "Fish");
        let marker = "[ObsycContext.cpp][L10][ObsycContextRunTask]";
        log += &format!("{PREFIX}{marker} [entry=Child] | enter\n");
        log += &line("Node.PipelineNode.Starting", 82, "Child");
        log += &format!("{PREFIX}{marker} | leave, 12ms\n");
        log += &line("Node.Action.Starting", 82, "Unrelated");
        log += &line("Node.PipelineNode.Failed", 81, "Fish");
        let nodes = select_nodes(&log, &failure()).unwrap();
        assert_eq!(
            nodes.iter().map(|n| n.task_id).collect::<Vec<_>>(),
            [81, 82, 81]
        );
    }

    #[test]
    fn stops_at_the_last_matching_failure_in_the_same_millisecond() {
        let failed = line("Node.PipelineNode.Failed", 81, "Fish");
        let log = failed.clone()
            + &line("Node.Action.Starting", 81, "Retry")
            + &failed
            + &line("Node.Action.Starting", 81, "Later");
        let nodes = select_nodes(&log, &failure()).unwrap();
        assert_eq!(
            nodes.iter().map(|n| n.name.as_str()).collect::<Vec<_>>(),
            ["Fish", "Retry", "Fish"]
        );
    }

    #[test]
    fn uses_hit_node_and_resumes_parent_after_nested_task() {
        let mut log = line("Node.Action.Starting", 81, "Fish");
        log += &format!("{PREFIX}{ENTER}\n");
        log += &line("Node.PipelineNode.Starting", 82, "Child");
        log += &line("Node.Action.Starting", 82, "Child");
        log += &format!("{PREFIX}{ENTER}\n");
        log += &line("Node.PipelineNode.Starting", 83, "Child");
        log += &format!("{PREFIX}{LEAVE}\n");
        log += &line("Node.Action.Succeeded", 82, "Child");
        log += &format!("{PREFIX}{LEAVE}\n");
        log += &line("Node.PipelineNode.Failed", 81, "Search").replace(
            r#""name":"Search""#,
            r#""name":"Search","node_details":{"name":"Fish"}"#,
        );
        let nodes = select_nodes(&log, &failure()).unwrap();
        assert_eq!(
            nodes.iter().map(|n| n.task_id).collect::<Vec<_>>(),
            [81, 82, 82, 83, 82, 81]
        );
        assert_eq!(nodes.last().unwrap().name, "Fish");
    }

    #[test]
    fn rejects_missing_stale_and_ambiguous_failures() {
        let log = line("Node.PipelineNode.Failed", 81, "Fish");
        assert!(select_nodes("incomplete", &failure()).is_none());
        assert!(select_nodes(&log.replace("Fish", "Other"), &failure()).is_none());
        assert!(select_nodes(&log.replace("19:43", "19:40"), &failure()).is_none());
        assert!(select_nodes(&line("Node.PipelineNode.Failed", 82, "Fish"), &failure()).is_none());
        assert!(
            select_nodes(&format!("{log}{}", log.replace("Px41", "Px42")), &failure()).is_none()
        );
    }

    #[test]
    fn keeps_only_the_last_25_events_in_this_task() {
        let mut log = line("Node.Action.Starting", 81, "Previous");
        log += &line("Tasker.Task.Starting", 81, "");
        for i in 0..30 {
            log += &line("Node.Recognition.Starting", 81, &format!("Reel{i}"));
        }
        log += &line("Node.PipelineNode.Failed", 81, "Fish");
        let nodes = select_nodes(&log, &failure()).unwrap();
        assert_eq!(nodes.len(), 25);
        assert_eq!(nodes[0].name, "Reel6");
    }
}

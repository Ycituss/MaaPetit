//! 统一领域事件总线（不依赖 Tauri）
//!
//! 取代原先分散在各处的 `tauri::AppHandle::emit` 与 `WsBroadcast` 双轨广播：
//! - 核心业务模块只依赖 `EventBus`，完全脱离 `tauri`；
//! - WebSocket 客户端通过 `subscribe()` 订阅并转换 `WsEvent`；
//! - Tauri 桌面壳通过 `EventSink` 将 `CoreEvent` 同步桥接到 `AppHandle::emit`；
//! - Headless 守护进程直接使用 `EventBus::new(capacity)` 即可。

use std::sync::Arc;

use serde::{Deserialize, Serialize};
use tokio::sync::broadcast;

/// Obsyc回调事件
#[derive(Clone, Serialize, Deserialize, Debug, Eq, PartialEq)]
pub struct ObsycCallbackEvent {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instance_id: Option<String>,
    pub message: String,
    pub details: String,
}

/// 实例状态变更事件（用于 Tauri WebView 端监听）
#[derive(Clone, Serialize, Deserialize)]
pub struct StateChangedEvent {
    pub instance_id: String,
    pub kind: String,
}

/// Agent 输出事件载荷
#[derive(Clone, serde::Serialize)]
pub struct AgentOutputEvent {
    pub instance_id: String,
    pub stream: String,
    pub line: String,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct RadiantCatchData {
    pub mode: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub route: Option<String>,
    pub fish_name: Option<String>,
    pub cast_index: Option<u64>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct HarvestSessionData {
    pub account_ref: String,
    pub day_key: String,
    pub session_id: String,
    pub revision: u64,
    pub scene: String,
    pub reason: String,
    pub status: String,
    pub stats: std::collections::BTreeMap<String, u64>,
}

#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub struct HarvestSessionEvent {
    pub run_id: String,
    pub gap: bool,
    pub v: u8,
    pub event_id: String,
    pub kind: String,
    pub occurred_at: String,
    pub instance_id: String,
    pub data: HarvestSessionData,
}

#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub struct AgentEventPayload {
    pub v: u8,
    pub event_id: String,
    pub kind: String,
    pub occurred_at: String,
    pub instance_id: String,
    pub data: RadiantCatchData,
}



/// 通过 WebSocket 推送给浏览器客户端的事件线格式。
///
/// JSON 格式与前端 `wsService.ts` 保持兼容：`{ "type": "obsyc-callback", "payload": { ... } }`。
#[derive(Clone, Serialize, Debug, PartialEq, Eq)]
#[serde(tag = "type", content = "payload")]
pub enum WsEvent {
    /// Obsyc 框架回调（对应 Tauri `obsyc-callback` 事件）。
    #[serde(rename = "obsyc-callback")]
    ObsycCallback(ObsycCallbackEvent),

    /// Agent 子进程输出（对应 Tauri `obsyc-agent-output` 事件）。
    #[serde(rename = "obsyc-agent-output")]
    AgentOutput {
        instance_id: String,
        stream: String,
        line: String,
    },

    /// Structured business event emitted by the Python agent.
    #[serde(rename = "obsyc-agent-event")]
    AgentEvent(AgentEventPayload),

    #[serde(rename = "harvest-session-committed")]
    HarvestSessionCommitted(Box<HarvestSessionEvent>),

    /// Account journals are re-read by subscribers with their own account filters.
    #[serde(rename = "fishing-stats-changed")]
    FishingStatsChanged,
    /// Harvest reports changed.
    #[serde(rename = "harvest-stats-changed")]
    HarvestStatsChanged,
    /// Redemption records changed.
    #[serde(rename = "redeem-codes-changed")]
    RedeemCodesChanged,
    #[serde(rename = "fertilizer-timer-changed")]
    FertilizerTimerChanged,
    /// A record of the host changed, on a page or by what a scan found (`obsyc_account::AccountRecord`).
    #[serde(rename = "account-record-changed")]
    AccountRecordChanged,
    /// The agent wrote records itself, or a task of it has ended: it may also have been the game of another account.
    #[serde(rename = "records-written")]
    RecordsWritten,
    /// Local runtime integrity status changed.
    #[serde(rename = "integrity-changed")]
    IntegrityChanged,

    /// 配置被某个客户端修改，其它客户端需重新拉取。
    #[serde(rename = "config-changed")]
    ConfigChanged {
        revision: u64,
        change: Option<String>,
    },

    /// Obsyc 实例状态变更（连接状态、任务状态等）。
    #[serde(rename = "state-changed")]
    StateChanged { instance_id: String, kind: String },
}

/// 核心层发出的全部领域事件。
#[derive(Clone, Debug)]
pub enum CoreEvent {
    /// ObsycFramework 原始回调事件。
    ObsycCallback(ObsycCallbackEvent),
    /// Agent 子进程 stdout/stderr 批处理输出。
    AgentOutput {
        instance_id: String,
        stream: String,
        line: String,
    },
    /// Structured business event emitted by the Python agent.
    AgentEvent(AgentEventPayload),
    /// A versioned resident harvest snapshot written successfully by the Agent.
    HarvestSessionCommitted(Box<HarvestSessionEvent>),
    /// 用户配置发生变更。
    ConfigChanged {
        revision: u64,
        change: Option<String>,
    },
    /// 实例运行时状态变更。
    StateChanged { instance_id: String, kind: String },
    /// `MXU_KILLPROC` 触发的自停请求。
    ExitAfterRun { instance_id: String },
    /// 钓鱼统计文件更新。
    FishingStatsChanged,
    /// The overlay can coalesce commits from one scope without invalidating slow reads.
    FishingCommitHint { scope: String },
    /// 常驻收获统计文件更新。
    HarvestStatsChanged,
    /// 兑换码状态更新。
    RedeemCodesChanged,
    FertilizerTimerChanged,
    /// 主机端存的记录更新：在页面上改的，或者一次扫描读到的。
    AccountRecordChanged,
    /// 智能体自己写了记录，或者它的一个任务结束了：游戏里也可能换了账号。
    RecordsWritten,
    /// 客户端完整性校验状态更新。
    IntegrityChanged,
    /// 全局鼠标快捷键触发。
    MouseHotkey { action: String },
}

impl CoreEvent {
    /// 转换为对外 WebSocket 推送事件；无需推送到 WebSocket 的事件返回 `None`。
    pub fn to_ws_event(&self) -> Option<WsEvent> {
        match self {
            Self::ObsycCallback(event) => Some(WsEvent::ObsycCallback(event.clone())),
            Self::AgentOutput {
                instance_id,
                stream,
                line,
            } => Some(WsEvent::AgentOutput {
                instance_id: instance_id.clone(),
                stream: stream.clone(),
                line: line.clone(),
            }),
            Self::AgentEvent(payload) => Some(WsEvent::AgentEvent(payload.clone())),
            Self::HarvestSessionCommitted(payload) => {
                Some(WsEvent::HarvestSessionCommitted(payload.clone()))
            }
            Self::ConfigChanged { revision, change } => Some(WsEvent::ConfigChanged {
                revision: *revision,
                change: change.clone(),
            }),
            Self::StateChanged { instance_id, kind } => Some(WsEvent::StateChanged {
                instance_id: instance_id.clone(),
                kind: kind.clone(),
            }),
            Self::FishingStatsChanged | Self::FishingCommitHint { .. } => Some(WsEvent::FishingStatsChanged),
            Self::HarvestStatsChanged => Some(WsEvent::HarvestStatsChanged),
            Self::RedeemCodesChanged => Some(WsEvent::RedeemCodesChanged),
            Self::FertilizerTimerChanged => Some(WsEvent::FertilizerTimerChanged),
            Self::AccountRecordChanged => Some(WsEvent::AccountRecordChanged),
            Self::RecordsWritten => Some(WsEvent::RecordsWritten),
            Self::IntegrityChanged => Some(WsEvent::IntegrityChanged),
            Self::ExitAfterRun { .. } | Self::MouseHotkey { .. } => None,
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct FertilizerStart {
    kind: String,
    pub id: String,
    pub started_at: i64,
    pub bags: u16,
    pub minutes: u16,
}

/// 外部宿主事件接收器（例如 Tauri 桌面壳将其桥接到 `AppHandle::emit`）。
pub trait EventSink: Send + Sync + 'static {
    /// 同步分发单条核心事件，返回分发是否成功（仅用于需要确认投递的调用点）。
    fn emit(&self, event: &CoreEvent) -> bool;
}

/// 统一事件总线：同时服务于 WebSocket 广播订阅与可选宿主同步接收器。
pub struct EventBus {
    sender: broadcast::Sender<CoreEvent>,
    agent: broadcast::Sender<AgentEventPayload>,
    fertilizer: tokio::sync::watch::Sender<Option<FertilizerStart>>,
    sink: Option<Arc<dyn EventSink>>,
}

impl EventBus {
    /// 创建纯无头事件总线（仅内部 broadcast，不挂载桌面宿主接收器）。
    pub fn new(capacity: usize) -> Self {
        let (sender, _) = broadcast::channel(capacity);
        Self {
            sender,
            agent: broadcast::channel(128).0,
            fertilizer: tokio::sync::watch::channel(None).0,
            sink: None,
        }
    }

    /// 创建带外部接收器的事件总线（供 Tauri 桌面壳或测试挂载）。
    pub fn with_sink(capacity: usize, sink: Arc<dyn EventSink>) -> Self {
        let (sender, _) = broadcast::channel(capacity);
        Self {
            sender,
            agent: broadcast::channel(128).0,
            fertilizer: tokio::sync::watch::channel(None).0,
            sink: Some(sink),
        }
    }

    // Keep the latest batch separate from log traffic. Only persisted changes reach clients.
    pub(crate) fn consume_fertilizer(&self, line: &str, instance: &str) -> bool {
        let Some(raw) = line.strip_prefix("__OBSYC_FERTILIZER_V1__") else {
            return false;
        };
        if instance == crate::EXPLORATION_INSTANCE_ID && raw.len() <= 256 {
            if let Ok(start) = serde_json::from_str::<FertilizerStart>(raw) {
                if start.kind == "fertilizer.started" {
                    self.fertilizer.send_replace(Some(start));
                }
            }
        }
        true
    }

    /// The agent wrote a record of an account (`shared/account_files.py`), and its task goes on: the pages
    /// that show one read it again.
    pub(crate) fn consume_records_written(&self, line: &str) -> bool {
        let written = line == "__OBSYC_RECORDS_V1__";
        if written {
            self.emit(CoreEvent::RecordsWritten);
        }
        written
    }

    pub fn fertilizer_starts(&self) -> tokio::sync::watch::Receiver<Option<FertilizerStart>> {
        self.fertilizer.subscribe()
    }

    /// 订阅核心事件流（WebSocket 连接与后台消费者使用）。
    pub fn subscribe(&self) -> broadcast::Receiver<CoreEvent> {
        self.sender.subscribe()
    }

    /// 发布事件到广播通道及可选外部接收器；返回外部接收器是否投递成功（无接收器时为 `true`）。
    pub fn emit(&self, event: CoreEvent) -> bool {
        if let CoreEvent::AgentEvent(payload) = &event {
            let _ = self.agent.send(payload.clone());
        }
        let sink_ok = self.sink.as_ref().is_none_or(|sink| sink.emit(&event));
        // 无活跃订阅者时 send 返回 Err，这是正常情况，忽略即可。
        let _ = self.sender.send(event);
        sink_ok
    }

    /// Keep low-volume notifications independent of native callback and log bursts.
    pub fn agent_events(&self) -> broadcast::Receiver<AgentEventPayload> {
        self.agent.subscribe()
    }

    /// 是否有挂载外部接收器（例如桌面端 WebView 宿主）。
    pub fn has_sink(&self) -> bool {
        self.sink.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    #[test]
    fn only_resident_fertilizer_events_reach_the_clock() {
        let bus = EventBus::new(4);
        let starts = bus.fertilizer_starts();
        let line = r#"__OBSYC_FERTILIZER_V1__{"kind":"fertilizer.started","startedAt":1800000000000,"id":"1234567890abcdef1234567890abcdef","bags":50,"minutes":800}"#;
        assert!(bus.consume_fertilizer(line, "other"));
        assert!(bus.consume_fertilizer("__OBSYC_FERTILIZER_V1__bad", crate::EXPLORATION_INSTANCE_ID));
        assert!(starts.borrow().is_none());
        assert!(bus.consume_fertilizer(line, crate::EXPLORATION_INSTANCE_ID));
        assert_eq!(starts.borrow().as_ref().unwrap().minutes, 800);
    }

    #[test]
    fn the_pages_hear_of_a_record_the_agent_wrote_while_its_task_goes_on() {
        let bus = EventBus::new(4);
        let mut events = bus.subscribe();
        assert!(!bus.consume_records_written("已扣掉用掉的食材"));
        assert!(bus.consume_records_written("__OBSYC_RECORDS_V1__"));
        assert!(matches!(events.try_recv(), Ok(CoreEvent::RecordsWritten)));
    }

    struct RecordingSink(Mutex<Vec<String>>);

    impl EventSink for RecordingSink {
        fn emit(&self, event: &CoreEvent) -> bool {
            let tag = match event {
                CoreEvent::ObsycCallback(event) => format!("cb:{}", event.message),
                CoreEvent::AgentOutput { instance_id, .. } => format!("agent:{instance_id}"),
                CoreEvent::AgentEvent(payload) => {
                    format!("agent-event:{}:{}", payload.instance_id, payload.event_id)
                }
                CoreEvent::HarvestSessionCommitted(payload) => {
                    format!("harvest:{}:{}", payload.instance_id, payload.event_id)
                }
                CoreEvent::ConfigChanged { .. } => "config".to_string(),
                CoreEvent::StateChanged { kind, .. } => format!("state:{kind}"),
                CoreEvent::ExitAfterRun { instance_id } => format!("self-stop:{instance_id}"),
                CoreEvent::FishingStatsChanged | CoreEvent::FishingCommitHint { .. } => "fishing".to_string(),
                CoreEvent::HarvestStatsChanged => "harvest".to_string(),
                CoreEvent::RedeemCodesChanged => "redeem".to_string(),
                CoreEvent::FertilizerTimerChanged => "fertilizer".to_string(),
                CoreEvent::RecordsWritten => "records".to_string(),
                CoreEvent::AccountRecordChanged => "account-record".to_string(),
                CoreEvent::IntegrityChanged => "integrity".to_string(),
                CoreEvent::MouseHotkey { action } => format!("hotkey:{action}"),
            };
            self.0.lock().unwrap().push(tag);
            true
        }
    }

    #[test]
    fn event_bus_fans_out_to_subscribers_and_sink() {
        let sink = Arc::new(RecordingSink(Mutex::new(Vec::new())));
        let bus = EventBus::with_sink(16, sink.clone());
        let mut rx = bus.subscribe();

        assert!(bus.emit(CoreEvent::StateChanged {
            instance_id: "inst-1".to_string(),
            kind: "task-started".to_string(),
        }));
        assert!(bus.emit(CoreEvent::ExitAfterRun {
            instance_id: "inst-1".to_string(),
        }));

        let first = rx.try_recv().unwrap();
        assert_eq!(
            first.to_ws_event(),
            Some(WsEvent::StateChanged {
                instance_id: "inst-1".to_string(),
                kind: "task-started".to_string(),
            })
        );
        let second = rx.try_recv().unwrap();
        assert_eq!(second.to_ws_event(), None);

        assert_eq!(
            *sink.0.lock().unwrap(),
            vec!["state:task-started", "self-stop:inst-1"]
        );
    }

    #[test]
    fn ws_event_serializes_with_expected_tagged_json() {
        let json = serde_json::to_value(WsEvent::ConfigChanged {
            revision: 2,
            change: Some("client:1".into()),
        })
        .unwrap();
        assert_eq!(
            json,
            serde_json::json!({ "type": "config-changed","payload":{"revision":2,"change":"client:1"} })
        );

        let cb = serde_json::to_value(WsEvent::ObsycCallback(ObsycCallbackEvent {
            instance_id: None,
            message: "Tasker.Task.Succeeded".to_string(),
            details: "{}".to_string(),
        }))
        .unwrap();
        assert_eq!(
            cb,
            serde_json::json!({
                "type": "obsyc-callback",
                "payload": { "message": "Tasker.Task.Succeeded", "details": "{}" }
            })
        );
    }

    #[test]
    fn task_callback_keeps_source_and_raw_details_on_both_transports() {
        let bus = EventBus::new(1);
        let mut rx = bus.subscribe();
        let details = r#"{"task_id":101}"#;
        crate::commands::utils::emit_instance_callback(
            &bus,
            "tab-b",
            "Tasker.Task.Failed",
            details,
        );
        let event = rx.try_recv().unwrap();
        let CoreEvent::ObsycCallback(payload) = &event else {
            panic!("expected task callback");
        };
        let expected = serde_json::json!({
            "instance_id": "tab-b", "message": "Tasker.Task.Failed", "details": details
        });
        assert_eq!(serde_json::to_value(payload).unwrap(), expected);
        let ws = serde_json::to_value(event.to_ws_event().unwrap()).unwrap();
        assert_eq!(ws["payload"], expected);
    }

    #[test]
    fn agent_event_has_a_single_payload_layer() {


        let event = AgentEventPayload {
            v: 1,
            event_id: "catch-1".into(),
            kind: "fishing.radiant_catch".into(),
            occurred_at: "2026-12-12T16:08:01+08:00".into(),
            instance_id: "obsyc".into(),
            data: RadiantCatchData {
                route: None,
                mode: "coastal".into(),
                fish_name: Some("青鱼".into()),
                cast_index: Some(12),
            },
        };
        let expected = serde_json::json!({ "type": "obsyc-agent-event", "payload": event });
        let ws_event = CoreEvent::AgentEvent(event.clone())
            .to_ws_event()
            .expect("agent event should forward to WebSocket");
        assert_eq!(ws_event, WsEvent::AgentEvent(event));
        let actual = serde_json::to_value(ws_event).unwrap();
        assert_eq!(actual, expected);
    }
}

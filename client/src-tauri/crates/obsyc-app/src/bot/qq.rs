//! QQ Bot WebSocket gateway (inbound authentication and dispatch).

use std::sync::Arc;
use std::time::Duration;

use futures_util::{SinkExt, StreamExt};
use obsyc_config::AppConfigState;
use obsyc_obsyc::ObsycState;
use obsyc_notification::qq_command_api;
use serde_json::{json, Value};
use tokio::sync::mpsc;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::http::HeaderValue;
use tokio_tungstenite::tungstenite::Message;

use super::channel::{
    self, commands_enabled, send_qq_reply, QqReply, ReplyTarget, Target,
};
use super::command::{self, CommandAction};
use super::seen;
use super::{note, start, stats, StartNotifier, StatNotifier};

const QQ_INTENTS_GROUP_AND_C2C: u32 = 1 << 25;
const QQ_REPLY_QUEUE_CAPACITY: usize = 16;
const CONFIG_CHECK_INTERVAL: Duration = Duration::from_secs(2);
const HEARTBEAT_MIN_MS: u64 = 5_000;
const HEARTBEAT_MAX_MS: u64 = 60_000;
const MAX_MISSED_HEARTBEAT_ACKS: u8 = 2;
const BACKOFF_BASE_MS: u64 = 2_000;
const BACKOFF_MAX_MS: u64 = 60_000;

#[derive(Clone, Debug, PartialEq, Eq)]
struct ResumeState {
    session_id: String,
    last_seq: i64,
}

#[derive(Default)]
struct ReconnectBackoff {
    failures: u32,
}

impl ReconnectBackoff {
    fn reset(&mut self) {
        self.failures = 0;
    }

    fn next_delay_with_jitter(&mut self, jitter_unit: f64) -> Duration {
        let shift = self.failures.min(5);
        self.failures = self.failures.saturating_add(1);
        let base_ms = BACKOFF_BASE_MS
            .saturating_mul(1u64 << shift)
            .min(BACKOFF_MAX_MS);
        // Apply 0..=25% positive jitter so reconnect attempts desynchronize without shrinking below base.
        let jitter_ratio = jitter_unit.clamp(0.0, 1.0) * 0.25;
        let extra_ms = (base_ms as f64 * jitter_ratio) as u64;
        Duration::from_millis(base_ms.saturating_add(extra_ms).min(BACKOFF_MAX_MS))
    }

    fn next_delay(&mut self) -> Duration {
        let id = uuid::Uuid::new_v4();
        let bytes = id.as_bytes();
        let sample = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        let unit = f64::from(sample) / f64::from(u32::MAX);
        self.next_delay_with_jitter(unit)
    }
}

fn clamp_heartbeat_interval(ms: u64) -> Duration {
    Duration::from_millis(ms.clamp(HEARTBEAT_MIN_MS, HEARTBEAT_MAX_MS))
}

fn handshake_payload(token: &str, resume: Option<&ResumeState>) -> Value {
    match resume {
        Some(state) => json!({
            "op": 6,
            "d": {
                "token": format!("QQBot {token}"),
                "session_id": state.session_id,
                "seq": state.last_seq,
            }
        }),
        None => json!({
            "op": 2,
            "d": {
                "token": format!("QQBot {token}"),
                "intents": QQ_INTENTS_GROUP_AND_C2C,
                "shard": [0, 1],
                "properties": {"$os": "windows", "$browser": "obsyc", "$device": "obsyc"},
            }
        }),
    }
}

struct QqReplyJob {
    msg_id: String,
    text: String,
    keyboard: Option<Value>,
    label: &'static str,
}

struct ReplyWorkerGuard(tokio::task::JoinHandle<()>);

impl Drop for ReplyWorkerGuard {
    fn drop(&mut self) {
        self.0.abort();
    }
}

/// Enqueue a bounded reply without blocking the gateway loop (heartbeat and
/// stop commands must keep running while a slow HTTP send is in flight).
fn enqueue_reply(sender: &mpsc::Sender<QqReplyJob>, job: QqReplyJob) -> bool {
    match sender.try_send(job) {
        Ok(()) => true,
        Err(mpsc::error::TrySendError::Full(job)) => {
            note(&format!("QQ reply queue full; dropped {}", job.label));
            false
        }
        Err(mpsc::error::TrySendError::Closed(_)) => {
            note("QQ reply queue closed");
            false
        }
    }
}

async fn run_reply_worker(
    mut rx: mpsc::Receiver<QqReplyJob>,
    config: Arc<AppConfigState>,
    target: Target,
    mut token: std::sync::Arc<str>,
) {
    while let Some(job) = rx.recv().await {
        let QqReplyJob {
            msg_id,
            text,
            keyboard,
            label,
        } = job;
        let check = || matches!(channel::current_qq(&config, &target), Ok(Some(_)));
        match send_qq_reply(QqReply {
            token: &mut token,
            target: &target,
            msg_id: &msg_id,
            text: &text,
            markdown_override: None,
            keyboard,
            check: &check,
        })
        .await
        {
            Ok(()) => note(&format!("{label} sent")),
            Err(error) => note(&format!("{label} failed: {}", error.safe_message())),
        }
    }
}

/// Run the QQ command gateway forever, reconnecting on configuration changes.
pub async fn run(
    config: Arc<AppConfigState>,
    obsyc_state: Arc<ObsycState>,
    on_start: StartNotifier,
    on_stats: StatNotifier,
) {
    let mut last_key: Option<Target> = None;
    let mut last_problem = None;
    let mut disabled_noted = false;
    let mut resume_state: Option<ResumeState> = None;
    let mut backoff = ReconnectBackoff::default();
    loop {
        if !commands_enabled(&config) {
            if last_key.is_some() || !disabled_noted {
                disabled_noted = true;
                note("QQ command gateway paused (Bot command query switch is off)");
            }
            last_key = None;
            last_problem = None;
            resume_state = None;
            backoff.reset();
            tokio::time::sleep(CONFIG_CHECK_INTERVAL).await;
            continue;
        }
        disabled_noted = false;
        let target = match channel::first_qq_target(&config) {
            Ok(target) => {
                last_problem = None;
                target
            }
            Err(problem) => {
                if !commands_enabled(&config) {
                    continue;
                }
                if last_problem != Some(problem) {
                    last_problem = Some(problem);
                    note(problem);
                }
                resume_state = None;
                backoff.reset();
                tokio::time::sleep(Duration::from_secs(20)).await;
                continue;
            }
        };
        if last_key.as_ref() != Some(&target) {
            note("starting QQ command gateway");
            last_key = Some(target.clone());
            resume_state = None;
            backoff.reset();
        }
        let mut session_established = false;
        match run_gateway(
            &config,
            &obsyc_state,
            &target,
            &on_start,
            &on_stats,
            &mut resume_state,
            &mut session_established,
        )
        .await
        {
            Ok(()) => {
                // Clean disconnect requested because the switch was turned off.
                last_key = None;
                resume_state = None;
                backoff.reset();
                continue;
            }
            Err(error) => {
                note(&format!("stopped: {error}"));
            }
        }
        if session_established {
            backoff.reset();
        }
        tokio::time::sleep(backoff.next_delay()).await;
    }
}

fn build_gateway_request(
    gateway: &str,
    token: &str,
) -> Result<tokio_tungstenite::tungstenite::handshake::client::Request, String> {
    let validated = qq_command_api::validate_qq_gateway_url(gateway)?;
    let mut request = validated
        .as_str()
        .into_client_request()
        .map_err(|_| "无效的 QQ 网关地址".to_string())?;
    let mut header = HeaderValue::from_str(&format!("QQBot {token}"))
        .map_err(|_| "无效的 QQ Authorization 头".to_string())?;
    header.set_sensitive(true);
    request.headers_mut().insert("Authorization", header);
    Ok(request)
}

async fn run_gateway(
    config: &Arc<AppConfigState>,
    obsyc_state: &Arc<ObsycState>,
    target: &Target,
    on_start: &StartNotifier,
    on_stats: &StatNotifier,
    resume_state: &mut Option<ResumeState>,
    session_established: &mut bool,
) -> Result<(), String> {
    let _connection = crate::qq_botkey::GatewayLease::acquire(&target.app_id)
        .ok_or("QQ 网关正在配对，稍后重试")?;
    let token = channel::token_for(target).await?;
    let gateway = qq_command_api::qq_gateway_url(&token).await?;
    let request = build_gateway_request(&gateway, &token)?;
    let mut config_tick = tokio::time::interval(CONFIG_CHECK_INTERVAL);
    config_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    let connect = tokio::time::timeout(Duration::from_secs(15), tokio_tungstenite::connect_async(request));
    tokio::pin!(connect);
    let (ws, _) = loop {
        tokio::select! {
            result = &mut connect => break result
                .map_err(|_| "连接 QQ 网关超时")?
                .map_err(|_| "连接 QQ 网关失败")?,
            _ = config_tick.tick() => {
                if channel::current_qq(config, target)?.is_none() {
                    return Ok(());
                }
            }
        }
    };
    drive_gateway_stream(
        ws,
        config,
        obsyc_state,
        target,
        token,
        on_start,
        on_stats,
        resume_state,
        session_established,
        clamp_heartbeat_interval,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn drive_gateway_stream<S>(
    ws: tokio_tungstenite::WebSocketStream<S>,
    config: &Arc<AppConfigState>,
    obsyc_state: &Arc<ObsycState>,
    target: &Target,
    token: std::sync::Arc<str>,
    on_start: &StartNotifier,
    on_stats: &StatNotifier,
    resume_state: &mut Option<ResumeState>,
    session_established: &mut bool,
    heartbeat_policy: fn(u64) -> Duration,
) -> Result<(), String>
where
    S: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin,
{
    let (mut write, mut read) = ws.split();
    note("connected");

    let mut config_tick = tokio::time::interval(CONFIG_CHECK_INTERVAL);
    config_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    let mut heartbeat_interval = Duration::from_secs(30);
    let heartbeat = tokio::time::sleep(heartbeat_interval);
    tokio::pin!(heartbeat);
    let mut awaiting_ack = false;
    let mut missed_acks: u8 = 0;
    let mut pending_resume = None;
    let mut last_seq: Option<i64> = resume_state.as_ref().map(|s| s.last_seq);
    let (reply_tx, reply_rx) = mpsc::channel(QQ_REPLY_QUEUE_CAPACITY);
    let _worker = ReplyWorkerGuard(tokio::spawn(run_reply_worker(
        reply_rx,
        Arc::clone(config),
        target.clone(),
        token.clone(),
    )));

    loop {
        tokio::select! {
            message = read.next() => {
                let Some(message) = message else { break };
                let message = message.map_err(|_| "QQ 网关读取失败".to_string())?;
                match message {
                    Message::Text(text) => {
                        let Ok(payload) = serde_json::from_str::<Value>(&text) else { continue };
                        match payload["op"].as_i64() {
                            Some(10) => {
                                if let Some(ms) = payload["d"]["heartbeat_interval"].as_u64() {
                                    heartbeat_interval = heartbeat_policy(ms);
                                }
                                let interval = heartbeat_interval;
                                heartbeat.as_mut().reset(tokio::time::Instant::now() + interval);
                                awaiting_ack = false;
                                missed_acks = 0;
                                if channel::current_qq(config, target)?.is_none() {
                                    return Ok(());
                                }
                                // Consume the ticket until RESUMED confirms it. Any other exit forces Identify.
                                pending_resume = resume_state.take();
                                let handshake = handshake_payload(&token, pending_resume.as_ref());
                                write.send(Message::Text(handshake.to_string())).await
                                    .map_err(|_| "QQ 网关握手失败".to_string())?;
                            }
                            Some(11) => {
                                awaiting_ack = false;
                                missed_acks = 0;
                            }
                            Some(0) => {
                                if let Some(seq) = payload["s"].as_i64() {
                                    last_seq = Some(seq);
                                    if let Some(state) = resume_state.as_mut() {
                                        state.last_seq = seq;
                                    }
                                }
                                match payload["t"].as_str() {
                                    Some("READY") => {
                                        *session_established = true;
                                        if let Some(session_id) = payload["d"]["session_id"]
                                            .as_str()
                                            .filter(|id| !id.trim().is_empty())
                                        {
                                            *resume_state = Some(ResumeState {
                                                session_id: session_id.to_owned(),
                                                last_seq: last_seq.unwrap_or(0),
                                            });
                                        }
                                        continue;
                                    }
                                    Some("RESUMED") => {
                                        if let Some(mut ticket) = pending_resume.take() {
                                            ticket.last_seq = last_seq.unwrap_or(ticket.last_seq);
                                            *resume_state = Some(ticket);
                                        }
                                        *session_established = true;
                                        continue;
                                    }
                                    Some("C2C_MESSAGE_CREATE") => {}
                                    _ => continue,
                                }
                                // 换绑/删除渠道后旧连接在心跳前也可能收到消息，先确认身份仍有效
                                let Some(authorized) = channel::current_qq(config, target)? else {
                                    return Ok(());
                                };
                                let event = &payload["d"];
                                let content = event["content"].as_str().unwrap_or("");
                                let author = event["author"]["user_openid"].as_str()
                                    .or_else(|| event["author"]["id"].as_str())
                                    .unwrap_or("");
                                if author != target.openid.as_str() {
                                    log::debug!("QQ command gateway: ignoring message from another user");
                                    continue;
                                }
                                if !command::is_command_message(content) {
                                    // 普通私聊不解析、不记录、不回复
                                    continue;
                                }
                                let msg_id = event["id"].as_str().unwrap_or("");
                                let Some(claim) = seen::claim_inbound(
                                    config.data(),
                                    "qq",
                                    msg_id,
                                    &target.openid,
                                    content,
                                ) else {
                                    log::debug!("QQ command gateway: duplicate message ignored");
                                    continue;
                                };
                                note(&format!("received command: {}", command::command_kind(content)));
                                let reply_target = ReplyTarget::from_qq(&authorized, msg_id);
                                let authorize = || channel::control_permission(config, &reply_target);
                                let is_stop = command::command_kind(content) == "stop";
                                match command::plan(content, config, obsyc_state, authorize) {
                                    CommandAction::Reply { text, keyboard } => {
                                        let keyboard = keyboard.then(|| command::keyboard(config));
                                        let queued = enqueue_reply(&reply_tx, QqReplyJob {
                                            msg_id: msg_id.to_string(),
                                            text,
                                            keyboard,
                                            label: "reply",
                                        });
                                        if queued || is_stop {
                                            claim.commit();
                                        } else {
                                            claim.release();
                                        }
                                    }
                                    CommandAction::Start { id, name } => {
                                        let reply = start::queue_start(
                                            Arc::clone(config),
                                            Arc::clone(obsyc_state),
                                            reply_target,
                                            &id,
                                            &name,
                                            on_start,
                                        ).await;
                                        claim.commit();
                                        enqueue_reply(&reply_tx, QqReplyJob {
                                            msg_id: msg_id.to_string(),
                                            text: reply,
                                            keyboard: None,
                                            label: "start acknowledgement",
                                        });
                                    }
                                    CommandAction::Stats(kind) => {
                                        claim.commit();
                                        stats::request_stats(
                                            Arc::clone(config),
                                            kind.as_str(),
                                            reply_target,
                                            on_stats,
                                        ).await;
                                    }
                                }
                            }
                            Some(1) => {
                                let heartbeat_payload = json!({"op": 1, "d": last_seq});
                                write.send(Message::Text(heartbeat_payload.to_string())).await
                                    .map_err(|_| "QQ 网关心跳失败".to_string())?;
                                awaiting_ack = true;
                                let interval = heartbeat_interval;
                                heartbeat.as_mut().reset(tokio::time::Instant::now() + interval);
                            }
                            Some(7) => return Err("QQ 网关要求重连".into()),
                            Some(9) => {
                                // Clear resume state so the next reconnect falls back to a fresh op 2 Identify.
                                let resumable = payload["d"].as_bool().unwrap_or(false);
                                if !resumable {
                                    *resume_state = None;
                                    qq_command_api::qq_invalidate_token(&token);
                                }
                                return Err("QQ 网关会话无效".into());
                            }
                            _ => {}
                        }
                    }
                    Message::Ping(data) => {
                        write.send(Message::Pong(data)).await.map_err(|_| "QQ 网关 Pong 失败".to_string())?;
                    }
                    Message::Close(_) => return Err("QQ 网关关闭了连接".into()),
                    _ => {}
                }
            }
            _ = config_tick.tick() => {
                if channel::current_qq(config, target)?.is_none() {
                    return Ok(());
                }
            }
            _ = &mut heartbeat => {
                if channel::current_qq(config, target)?.is_none() {
                    return Ok(());
                }
                if awaiting_ack {
                    missed_acks = missed_acks.saturating_add(1);
                    if missed_acks >= MAX_MISSED_HEARTBEAT_ACKS {
                        return Err("QQ 网关连续未收到心跳 ACK，主动重连".into());
                    }
                }
                let heartbeat_payload = json!({"op": 1, "d": last_seq});
                if write.send(Message::Text(heartbeat_payload.to_string())).await.is_err() {
                    return Err("QQ 网关心跳失败".into());
                }
                awaiting_ack = true;
                let interval = heartbeat_interval;
                heartbeat.as_mut().reset(tokio::time::Instant::now() + interval);
            }
        }
    }
    Err("QQ 网关断开".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn job(id: &str) -> QqReplyJob {
        QqReplyJob {
            msg_id: id.into(),
            text: id.into(),
            keyboard: None,
            label: "reply",
        }
    }

    #[test]
    fn reply_queue_is_bounded_and_fifo() {
        let (tx, mut rx) = mpsc::channel(2);
        assert!(enqueue_reply(&tx, job("a")));
        assert!(enqueue_reply(&tx, job("b")));
        assert!(!enqueue_reply(&tx, job("c")));

        assert_eq!(rx.try_recv().unwrap().msg_id, "a");
        assert_eq!(rx.try_recv().unwrap().msg_id, "b");
        assert!(rx.try_recv().is_err());
    }

    #[test]
    fn heartbeat_interval_is_clamped_and_backoff_grows_then_resets() {
        assert_eq!(clamp_heartbeat_interval(100), Duration::from_secs(5));
        assert_eq!(clamp_heartbeat_interval(30_000), Duration::from_secs(30));
        assert_eq!(clamp_heartbeat_interval(999_999), Duration::from_secs(60));

        let mut backoff = ReconnectBackoff::default();
        assert_eq!(backoff.next_delay_with_jitter(0.0), Duration::from_secs(2));
        assert_eq!(backoff.next_delay_with_jitter(0.0), Duration::from_secs(4));
        assert_eq!(backoff.next_delay_with_jitter(0.0), Duration::from_secs(8));
        assert_eq!(backoff.next_delay_with_jitter(0.0), Duration::from_secs(16));
        assert_eq!(backoff.next_delay_with_jitter(0.0), Duration::from_secs(32));
        assert_eq!(backoff.next_delay_with_jitter(0.0), Duration::from_secs(60));
        assert_eq!(backoff.next_delay_with_jitter(1.0), Duration::from_secs(60));
        backoff.reset();
        assert_eq!(backoff.next_delay_with_jitter(1.0), Duration::from_millis(2_500));
    }

    fn test_config_and_target() -> (tempfile::TempDir, Arc<AppConfigState>, Target) {
        let dir = tempfile::tempdir().unwrap();
        let config = Arc::new(AppConfigState::open(dir.path(), dir.path()));
        config
            .save_config(
                0,
                json!({
                    "version": "1.0",
                    "instances": [],
                    "settings": {
                        "externalNotification": {
                            "delivery": {"botCommands": true, "botControl": false},
                            "configs": [{
                                "id": "qq-1",
                                "type": "qqBot",
                                "enabled": true,
                                "appId": "1001",
                                "appSecret": "secret",
                                "userOpenid": "openid-1"
                            }]
                        }
                    }
                }),
            )
            .unwrap();
        let target = channel::first_qq_target(&config).unwrap();
        (dir, config, target)
    }

    #[tokio::test]
    async fn mock_gateway_disconnects_after_two_missed_op11_acks() {
        use tokio::net::TcpListener;
        use tokio_tungstenite::accept_async;

        let (_dir, config, target) = test_config_and_target();
        let obsyc_state = Arc::new(ObsycState::default());
        let on_start: StartNotifier = Arc::new(|_, _| true);
        let on_stats: StatNotifier = Arc::new(|_, _| true);

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("ws://{}", listener.local_addr().unwrap());

        let server = tokio::spawn(async move {
            let mut ws = accept_async(listener.accept().await.unwrap().0)
                .await
                .unwrap();
            ws.send(Message::Text(
                json!({"op": 10, "d": {"heartbeat_interval": 40}}).to_string(),
            ))
            .await
            .unwrap();
            let identify = ws.next().await.unwrap().unwrap();
            let v: Value = serde_json::from_str(identify.to_text().unwrap()).unwrap();
            assert_eq!(v["op"], 2);
            // Receive 2 heartbeats without replying op 11; client should disconnect on the 3rd tick.
            for _ in 0..2 {
                let beat = ws.next().await.unwrap().unwrap();
                let b: Value = serde_json::from_str(beat.to_text().unwrap()).unwrap();
                assert_eq!(b["op"], 1);
            }
            // Wait briefly for client to drop.
            let _ = tokio::time::timeout(Duration::from_secs(2), ws.next()).await;
        });

        let (ws, _) = tokio_tungstenite::connect_async(&url).await.unwrap();
        let mut resume_state = None;
        let mut established = false;
        let err = drive_gateway_stream(
            ws,
            &config,
            &obsyc_state,
            &target,
            "tok".into(),
            &on_start,
            &on_stats,
            &mut resume_state,
            &mut established,
            Duration::from_millis,
        )
        .await
        .unwrap_err();
        assert!(err.contains("心跳 ACK"), "{err}");
        server.await.unwrap();
    }

    #[tokio::test]
    async fn mock_gateway_resumes_with_op6_and_falls_back_to_identify_on_op9() {
        check_rejected_resume(true).await;
        check_rejected_resume(false).await;
    }

    async fn check_rejected_resume(explicit: bool) {
        use tokio::net::TcpListener;
        use tokio_tungstenite::accept_async;

        let (_dir, config, target) = test_config_and_target();
        let obsyc_state = Arc::new(ObsycState::default());
        let on_start: StartNotifier = Arc::new(|_, _| true);
        let on_stats: StatNotifier = Arc::new(|_, _| true);

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("ws://{}", listener.local_addr().unwrap());

        let server = tokio::spawn(async move {
            // Connection 1: op 2 Identify -> READY(session_id="sess-1", s=7) -> op 7 Reconnect
            {
                let mut ws = accept_async(listener.accept().await.unwrap().0)
                    .await
                    .unwrap();
                ws.send(Message::Text(
                    json!({"op": 10, "d": {"heartbeat_interval": 30000}}).to_string(),
                ))
                .await
                .unwrap();
                let msg = ws.next().await.unwrap().unwrap();
                let v: Value = serde_json::from_str(msg.to_text().unwrap()).unwrap();
                assert_eq!(v["op"], 2);
                ws.send(Message::Text(
                    json!({"op": 0, "t": "READY", "s": 7, "d": {"session_id": "sess-1"}})
                        .to_string(),
                ))
                .await
                .unwrap();
                ws.send(Message::Text(json!({"op": 7}).to_string()))
                    .await
                    .unwrap();
            }
            // Connection 2: op 6 Resume(sess-1, seq=7) -> op 9 Invalid Session (resumable=false)
            {
                let mut ws = accept_async(listener.accept().await.unwrap().0)
                    .await
                    .unwrap();
                ws.send(Message::Text(
                    json!({"op": 10, "d": {"heartbeat_interval": 30000}}).to_string(),
                ))
                .await
                .unwrap();
                let msg = ws.next().await.unwrap().unwrap();
                let v: Value = serde_json::from_str(msg.to_text().unwrap()).unwrap();
                assert_eq!(v["op"], 6);
                assert_eq!(v["d"]["session_id"], "sess-1");
                assert_eq!(v["d"]["seq"], 7);
                ws.send(if explicit { Message::Text(json!({"op": 9, "d": false}).to_string()) } else { Message::Close(None) })
                    .await
                    .unwrap();
            }
            // Connection 3: falls back to op 2 Identify
            {
                let mut ws = accept_async(listener.accept().await.unwrap().0)
                    .await
                    .unwrap();
                ws.send(Message::Text(
                    json!({"op": 10, "d": {"heartbeat_interval": 30000}}).to_string(),
                ))
                .await
                .unwrap();
                let msg = ws.next().await.unwrap().unwrap();
                let v: Value = serde_json::from_str(msg.to_text().unwrap()).unwrap();
                assert_eq!(v["op"], 2);
                ws.send(Message::Text(
                    json!({"op": 0, "t": "READY", "s": 1, "d": {"session_id": "sess-2"}})
                        .to_string(),
                ))
                .await
                .unwrap();
                ws.send(Message::Close(None)).await.unwrap();
            }
        });

        let mut resume_state = None;
        for expected_established in [true, false, true] {
            let (ws, _) = tokio_tungstenite::connect_async(&url).await.unwrap();
            let mut established = false;
            let _ = drive_gateway_stream(
                ws,
                &config,
                &obsyc_state,
                &target,
                "tok".into(),
                &on_start,
                &on_stats,
                &mut resume_state,
                &mut established,
                clamp_heartbeat_interval,
            )
            .await;
            assert_eq!(established, expected_established);
        }
        assert_eq!(
            resume_state,
            Some(ResumeState {
                session_id: "sess-2".into(),
                last_seq: 1,
            })
        );
        server.await.unwrap();
    }

    #[test]
    fn gateway_request_rejects_untrusted_urls_before_attaching_token() {
        let ok = build_gateway_request("wss://api.sgroup.qq.com/websocket", "secret-token")
            .expect("official gateway should pass");
        let auth = ok.headers().get("Authorization").unwrap();
        assert!(auth.is_sensitive());
        assert_eq!(auth.to_str().unwrap(), "QQBot secret-token");

        for rejected in [
            "ws://127.0.0.1:8080/ws",
            "wss://127.0.0.1/ws",
            "wss://evil.example/ws",
            "wss://api.sgroup.qq.com@evil.example/ws",
            "wss://api.sgroup.qq.com.evil.example/ws",
            "wss://api.sgroup.qq.com:8443/websocket",
        ] {
            assert!(
                build_gateway_request(rejected, "secret-token").is_err(),
                "{rejected}"
            );
        }
    }
}

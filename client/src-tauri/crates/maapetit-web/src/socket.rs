//! Socket HTTP endpoints.
use super::*;

/// GET /api/ws
/// WebSocket 升级入口；每个客户端连接后各自获得一个 broadcast Receiver
pub(super) async fn ws_upgrade(
    ws: WebSocketUpgrade,
    lease: session::Lease,
    State(state): State<WebState>,
    headers: HeaderMap,
) -> impl IntoResponse {
    let public_origin = state.public_origin.as_deref();
    let public_host = request_host_matches_public(
        headers.get(header::HOST).and_then(|v| v.to_str().ok()),
        public_origin,
    );
    match headers.get(header::ORIGIN) {
        Some(origin) => {
            if !is_allowed_origin_value(
                origin,
                &headers,
                state.actual_port,
                state.allow_lan_access,
                public_origin,
            ) {
                return StatusCode::FORBIDDEN.into_response();
            }
        }
        // WebSocket upgrades on the public Host must prove their Origin explicitly.
        None if public_host => return StatusCode::FORBIDDEN.into_response(),
        None => {}
    }

    ws.on_upgrade(move |socket| async move {
        tokio::select! {biased; ()=lease.expired()=>{}, ()=handle_ws_connection(socket,state)=>{}}
    })
    .into_response()
}

/// 每个 WebSocket 连接的处理循环
///
/// - 将 broadcast channel 中的事件序列化为 JSON 文本帧后发送
/// - 每 30 秒发送一次 Ping 保活
/// - 客户端断开或发送 Close 帧后退出
async fn handle_ws_connection(mut socket: WebSocket, state: WebState) {
    let mut rx = state.events.subscribe();
    let mut ping_interval = tokio::time::interval(std::time::Duration::from_secs(30));
    // 跳过第一次立即触发
    ping_interval.tick().await;

    loop {
        tokio::select! {
            // 从事件总线收到事件后筛选并转发给 WebSocket 客户端
            result = rx.recv() => {
                match result {
                    Ok(event) => {
                        if let Some(ws_event) = event.to_ws_event() {
                            match serde_json::to_string(&ws_event) {
                                Ok(json) => {
                                    if socket.send(Message::Text(json)).await.is_err() {
                                        break; // 客户端已断开
                                    }
                                }
                                Err(e) => {
                                    log::warn!("WS: failed to serialize event: {}", e);
                                }
                            }
                        }
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Lagged(n)) => {
                        // 消费过慢，跳过了 n 条消息
                        log::warn!("WS client lagged, skipped {} events", n);
                        // Reconnect pulls the complete snapshot instead of leaving stale clients.
                        break;
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Closed) => {
                        break; // 广播器已关闭（应用退出）
                    }
                }
            }
            // 发送心跳 Ping
            _ = ping_interval.tick() => {
                if socket.send(Message::Ping(vec![])).await.is_err() {
                    break;
                }
            }
            // 接收客户端消息（主要用于检测断开）
            msg = socket.recv() => {
                match msg {
                    Some(Ok(Message::Close(_))) | None => break,
                    Some(Ok(Message::Pong(_))) => {} // 忽略 Pong
                    Some(Ok(_)) => {}                // 忽略其他客户端消息
                    Some(Err(_)) => break,
                }
            }
        }
    }
}

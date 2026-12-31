use super::Status;
use futures_util::{SinkExt, StreamExt};
use obsyc_notification::qq_command_api;
use serde_json::{json, Value};
use std::time::Duration;
use tokio::net::TcpStream;
use tokio::time::{interval_at, Instant, Interval, MissedTickBehavior};
use tokio_tungstenite::tungstenite::{client::IntoClientRequest, http::HeaderValue, Message};
use tokio_tungstenite::{connect_async, MaybeTlsStream, WebSocketStream};

type Socket = WebSocketStream<MaybeTlsStream<TcpStream>>;

pub(super) struct Gateway {
    socket: Socket,
    heartbeat: Interval,
    sequence: Option<i64>,
    awaiting_ack: bool,
}

pub(super) async fn connect(app_id: &str, secret: String) -> Result<Gateway, Status> {
    let token = qq_command_api::pairing_token(app_id, &secret)
        .await
        .map_err(|error| match error {
            qq_command_api::PairingFailure::Rejected => Status::Auth,
            qq_command_api::PairingFailure::Network => Status::Network,
        })?;
    drop(secret);
    let url = qq_command_api::qq_gateway_url(&token)
        .await
        .map_err(|_| Status::Network)?;
    connect_validated(&url, &token).await
}

async fn connect_validated(url: &str, token: &str) -> Result<Gateway, Status> {
    let url = qq_command_api::validate_qq_gateway_url(url).map_err(|_| Status::Network)?;
    identify(&url, token).await
}

async fn identify(url: &str, token: &str) -> Result<Gateway, Status> {
    let mut request = url.into_client_request().map_err(|_| Status::Network)?;
    let auth = format!("QQBot {token}");
    let mut header = HeaderValue::from_str(&auth).map_err(|_| Status::Auth)?;
    header.set_sensitive(true);
    request.headers_mut().insert("Authorization", header);
    let (mut socket, _) = connect_async(request).await.map_err(|_| Status::Network)?;
    let hello = read_event(&mut socket).await?;
    let millis = hello["d"]["heartbeat_interval"]
        .as_u64()
        .filter(|ms| (1000..=120_000).contains(ms))
        .ok_or(Status::Network)?;
    if hello["op"] != 10 {
        return Err(Status::Network);
    }
    let identify = json!({"op": 2, "d": {
        "token": auth, "intents": 1 << 25, "shard": [0, 1],
        "properties": {"$os": "windows", "$browser": "obsyc", "$device": "obsyc"}
    }});
    socket
        .send(Message::Text(identify.to_string()))
        .await
        .map_err(|_| Status::Network)?;
    let period = Duration::from_millis(millis);
    let mut heartbeat = interval_at(Instant::now() + period, period);
    heartbeat.set_missed_tick_behavior(MissedTickBehavior::Delay);
    let mut gateway = Gateway {
        socket,
        heartbeat,
        sequence: None,
        awaiting_ack: false,
    };
    while gateway.next_dispatch().await?["t"] != "READY" {}
    Ok(gateway)
}

async fn read_event(socket: &mut Socket) -> Result<Value, Status> {
    loop {
        match socket.next().await {
            Some(Ok(Message::Text(text))) => {
                return serde_json::from_str(&text).map_err(|_| Status::Network)
            }
            Some(Ok(Message::Ping(_))) => socket.flush().await.map_err(|_| Status::Network)?,
            Some(Ok(Message::Pong(_))) => continue,
            _ => return Err(Status::Network),
        }
    }
}

impl Gateway {
    async fn next_dispatch(&mut self) -> Result<Value, Status> {
        loop {
            tokio::select! {
                _ = self.heartbeat.tick() => {
                    if self.awaiting_ack { return Err(Status::Network); }
                }
                reply = read_event(&mut self.socket) => {
                    let payload = reply?;
                    match payload["op"].as_i64() {
                        Some(0) => {
                            self.sequence = payload["s"].as_i64().or(self.sequence);
                            return Ok(payload);
                        }
                        Some(1) => self.heartbeat.reset(),
                        Some(7) => return Err(Status::Network),
                        Some(9) => return Err(Status::Auth),
                        Some(11) => { self.awaiting_ack = false; continue; }
                        _ => continue,
                    }
                }
            }
            let beat = json!({"op": 1, "d": self.sequence});
            self.socket
                .send(Message::Text(beat.to_string()))
                .await
                .map_err(|_| Status::Network)?;
            self.awaiting_ack = true;
        }
    }

    pub(super) async fn receive(&mut self, code: &str) -> Result<String, Status> {
        loop {
            let event = self.next_dispatch().await?;
            if event["t"] == "C2C_MESSAGE_CREATE" && event["d"]["content"] == code {
                if let Some(id) = event["d"]["author"]["user_openid"]
                    .as_str()
                    .filter(|id| !id.trim().is_empty())
                {
                    return Ok(id.to_owned());
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::net::TcpListener;
    use tokio_tungstenite::accept_async;

    #[tokio::test]
    async fn waits_for_ready_and_matches_only_the_exact_private_message() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("ws://{}", listener.local_addr().unwrap());
        let server = async {
            let mut ws = accept_async(listener.accept().await.unwrap().0)
                .await
                .unwrap();
            let frame = |event: Value| Message::Text(event.to_string());
            ws.send(frame(json!({"op":10,"d":{"heartbeat_interval":30000}})))
                .await
                .unwrap();
            let message = ws.next().await.unwrap().unwrap();
            let auth: Value = serde_json::from_str(message.to_text().unwrap()).unwrap();
            assert_eq!(auth["op"], 2);
            assert_eq!(auth["d"]["token"], "QQBot mock");
            assert_eq!(auth["d"]["intents"], 1 << 25);
            ws.send(frame(json!({"op":0,"t":"READY","s":42})))
                .await
                .unwrap();
            ws.send(frame(json!({"op":1}))).await.unwrap();
            let beat = ws.next().await.unwrap().unwrap();
            assert_eq!(
                serde_json::from_str::<Value>(beat.to_text().unwrap()).unwrap(),
                json!({"op":1,"d":42})
            );
            ws.send(frame(json!({"op":11}))).await.unwrap();
            for (kind, content, user) in [
                ("GROUP_AT_MESSAGE_CREATE", "01234567", "wrong"),
                ("C2C_MESSAGE_CREATE", " 01234567", "wrong"),
                ("C2C_MESSAGE_CREATE", "01234567", ""),
                ("C2C_MESSAGE_CREATE", "01234567", "recipient"),
            ] {
                ws.send(frame(
                    json!({"op":0,"t":kind,"d":{"author":{"user_openid":user},"content":content}}),
                ))
                .await
                .unwrap();
            }
        };
        let client = async {
            let mut gateway = identify(&url, "mock").await.unwrap();
            assert_eq!(
                gateway.receive("01234567").await.as_deref(),
                Ok("recipient")
            );
        };
        tokio::time::timeout(Duration::from_secs(5), async {
            tokio::join!(server, client);
        })
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn connect_validated_rejects_local_and_third_party_urls_before_connecting() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let local_ws = format!("ws://{}", listener.local_addr().unwrap());
        for url in [local_ws.as_str(), "wss://evil.example/websocket"] {
            assert!(matches!(
                connect_validated(url, "secret-token").await,
                Err(Status::Network)
            ));
        }
        assert!(
            tokio::time::timeout(Duration::from_millis(50), listener.accept())
                .await
                .is_err(),
            "local websocket listener must never receive a connection or token"
        );
    }
}

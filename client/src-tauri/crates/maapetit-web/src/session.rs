//! One-use pairing secrets and revocable browser sessions.
use super::*;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    io,
    path::PathBuf,
    sync::Mutex,
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use subtle::ConstantTimeEq;
use tokio::{sync::watch, time::Instant};

/// Revocation interrupts live sockets and outstanding preparations.
#[derive(Clone)]
pub(super) struct Lease {
    device_id: String,
    revoked: watch::Receiver<()>,
    renewal: watch::Sender<Option<(String, Instant)>>,
}
impl Lease {
    pub(super) fn active(&self) -> bool {
        matches!(self.revoked.has_changed(), Ok(false))
    }

    pub(super) fn publication_scope(&self) -> String {
        format!("web/{}", self.device_id)
    }

    pub fn renew(&self, run: String) {
        self.renewal.send_replace(Some((run, Instant::now())));
    }

    pub async fn preparation_expired(self, run: String) {
        // Background tabs can throttle timers to once a minute.
        const TTL: Duration = Duration::from_secs(90);
        let mut heartbeat = self.renewal.subscribe();
        let mut deadline = Instant::now() + TTL;
        let expired = self.expired();
        tokio::pin!(expired);
        loop {
            tokio::select! {
                ()=&mut expired=>return,
                ()=tokio::time::sleep_until(deadline)=>return,
                update=heartbeat.changed()=>{
                    if update.is_err(){return;}
                    if let Some((id,at))=&*heartbeat.borrow_and_update(){
                        if id==&run && *at<deadline {deadline=*at+TTL;}
                    }
                }
            }
        }
    }

    /// Sender drop revokes all open sockets for this session.
    pub async fn expired(mut self) {
        let _ = self.revoked.changed().await;
    }
}
/// An authenticated session may use settings. Only direct loopback may replace secrets.
#[derive(Clone)]
pub(super) struct Access {
    local: bool,
    revoked: watch::Receiver<()>,
}

impl Access {
    fn new(request: &Request, lease: &Lease, public_origin: Option<&str>) -> Self {
        let headers = request.headers();
        let peer = request
            .extensions()
            .get::<axum::extract::ConnectInfo<SocketAddr>>();
        let host = headers.get(header::HOST).and_then(|h| h.to_str().ok());
        // Fail closed when the request Host overlaps the configured public origin:
        // public traffic must never inherit loopback local-management privileges.
        let overlaps_public = crate::request_host_matches_public(host, public_origin);
        let local = peer.is_some_and(|addr| addr.0.ip().is_loopback())
            && host
                .and_then(|h| h.parse::<axum::http::uri::Authority>().ok())
                .is_some_and(|h| is_loopback_host(h.host()))
            && !overlaps_public
            && !headers.keys().any(|name| {
                matches!(name.as_str(), "forwarded" | "via" | "x-real-ip")
                    || name.as_str().starts_with("x-forwarded-")
            });
        Self {
            local,
            revoked: lease.revoked.clone(),
        }
    }

    pub(super) fn check(&self) -> Result<bool, StatusCode> {
        if matches!(self.revoked.has_changed(), Ok(false)) {
            Ok(self.local)
        } else {
            Err(StatusCode::UNAUTHORIZED)
        }
    }

    pub(super) fn manage(&self) -> Result<(), StatusCode> {
        self.check()?.then_some(()).ok_or(StatusCode::FORBIDDEN)
    }
}

/// A handler takes these as they are. The web service alone has them, so whoever asks for one does not compile on a list for the desktop's
/// pages as well (`inside`).
macro_rules! of_the_pairing {
    ($($part:ty),+) => {$(
        #[axum::async_trait]
        impl axum::extract::FromRequestParts<WebState> for $part {
            type Rejection = StatusCode;
            async fn from_request_parts(parts: &mut axum::http::request::Parts, _: &WebState) -> Result<Self, StatusCode> {
                parts.extensions.get().cloned().ok_or(StatusCode::UNAUTHORIZED)
            }
        }
    )+};
}
of_the_pairing!(Lease, Access);

/// Only the owning host may issue a new pairing code.
#[derive(Default)]
pub(super) struct Sessions {
    path: Option<PathBuf>,
    registry: Mutex<Registry>,
    /// Wakes the terminal host to provide the next one-use pairing code.
    redeemed: tokio::sync::Notify,
}

#[derive(Default)]
struct Registry {
    pair: Option<(String, Instant)>,
    active: BTreeMap<String, Active>,
    failures: u8,
    cooldown: Option<Instant>,
    closed: bool,
}

/// Internal revocation key is independent of the bearer credential.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct Active {
    id: String,
    device: String,
    paired_at: u64,
    #[serde(skip, default = "revocation")]
    tx: watch::Sender<()>,
    #[serde(skip, default = "heartbeat")]
    renewal: watch::Sender<Option<(String, Instant)>>,
}

fn revocation() -> watch::Sender<()> {
    watch::channel(()).0
}
fn heartbeat() -> watch::Sender<Option<(String, Instant)>> {
    watch::channel(None).0
}

// Only a verifier of the random 256-bit credential belongs on disk.
fn verifier(key: &str) -> String {
    format!("{:x}", Sha256::digest(key.as_bytes()))
}

/// Desktop snapshot. The pairing secret is only returned once by pair_web.
#[derive(Default, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionSnapshot {
    pub devices: Vec<SessionInfo>,
    pub pairing_seconds_left: Option<u64>,
}

/// Non-secret device metadata for authenticated administration.
#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionInfo {
    id: String,
    device: String,
    current: bool,
    paired_at: u64,
}

/// Randomness comes from the operating system.
fn secret() -> String {
    use rand::RngCore;
    let mut bytes = [0u8; 32];
    rand::rngs::OsRng.fill_bytes(&mut bytes);
    use base64::Engine;
    base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(bytes)
}
impl Sessions {
    pub(super) fn open(path: PathBuf) -> io::Result<Self> {
        let active = match std::fs::read(&path) {
            Ok(bytes) => serde_json::from_slice(&bytes).map_err(|err| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("{}: {err}", path.display()),
                )
            })?,
            Err(err) if err.kind() == io::ErrorKind::NotFound => BTreeMap::new(),
            Err(err) => return Err(err),
        };
        Ok(Self {
            path: Some(path),
            registry: Mutex::new(Registry {
                active,
                ..Registry::default()
            }),
            redeemed: Default::default(),
        })
    }

    // Serialize mutations with shutdown. Publish only after a successful atomic replacement.
    fn update(
        &self,
        state: &mut Registry,
        change: impl FnOnce(&mut BTreeMap<String, Active>),
    ) -> io::Result<()> {
        if state.closed {
            return Err(io::Error::other("Web service stopped"));
        }
        let mut next = state.active.clone();
        change(&mut next);
        if let Some(path) = &self.path {
            maapetit_storage::write_atomic(path, serde_json::to_vec(&next)?)?;
        }
        state.active = next;
        Ok(())
    }

    /// Invalidate the previous unused code.
    pub fn issue(&self) -> String {
        let code = secret();
        self.registry
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .pair = Some((code.clone(), Instant::now() + Duration::from_secs(600)));
        code
    }
    /// Wait until the current pairing code has been redeemed.
    pub(super) async fn wait_redeemed(&self) {
        self.redeemed.notified().await;
    }

    /// Close existing sockets and deny further requests during shutdown.
    pub fn close(&self) {
        let mut state = self
            .registry
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.closed = true;
        state.pair = None;
        state.active.clear();
    }
    /// List paired devices without disclosing credentials or verifiers.
    pub(super) fn list(&self, caller: Option<&str>) -> SessionSnapshot {
        let state = self
            .registry
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let now = Instant::now();
        let caller = caller.map(verifier);
        let mut visible: Vec<_> = state
            .active
            .iter()
            .map(|(key, v)| SessionInfo {
                id: v.id.clone(),
                device: v.device.clone(),
                current: Some(key) == caller.as_ref(),
                paired_at: v.paired_at,
            })
            .collect();
        visible.sort_by_key(|v| v.paired_at);
        SessionSnapshot {
            devices: visible,
            pairing_seconds_left: state.pair.as_ref().and_then(|(_, until)| {
                until.checked_duration_since(now).map(|time| time.as_secs())
            }),
        }
    }
    /// Dropping the sender also closes existing WebSocket leases.
    pub(super) fn revoke(&self, id: &str) -> io::Result<()> {
        let mut state = self
            .registry
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.update(&mut state, |active| {
            active.retain(|_, v| id != "all" && v.id != id)
        })
    }

    fn revoke_as(&self, id: &str, actor: &Access) -> Result<(), RevokeError> {
        let mut state = self
            .registry
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Err(status) = actor.manage() {
            return Err(RevokeError::Denied(status));
        }
        self.update(&mut state, |active| {
            active.retain(|_, v| id != "all" && v.id != id)
        })
        .map_err(RevokeError::Storage)
    }
    fn redeem(&self, code: &str, device: &str) -> Result<String, StatusCode> {
        let mut state = self
            .registry
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state
            .cooldown
            .is_some_and(|deadline| deadline > Instant::now())
        {
            return Err(StatusCode::UNAUTHORIZED);
        }
        let (expected, until) = state.pair.as_ref().ok_or(StatusCode::UNAUTHORIZED)?;
        let now = Instant::now();
        if state.closed || now >= *until || !bool::from(expected.as_bytes().ct_eq(code.as_bytes()))
        {
            state.failures += 1;
            if state.failures >= 10 {
                state.failures = 0;
                state.cooldown = Some(now + Duration::from_secs(5));
            }
            return Err(StatusCode::UNAUTHORIZED);
        }
        state.failures = 0;
        state.cooldown = None;
        let session = secret();
        self.update(&mut state, |active| {
            active.insert(
                verifier(&session),
                Active {
                    id: secret(),
                    device: device.chars().take(128).collect(),
                    paired_at: SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .unwrap_or_default()
                        .as_secs(),
                    tx: revocation(),
                    renewal: heartbeat(),
                },
            );
        })
        .map_err(storage_error)?;
        state.pair = None;
        self.redeemed.notify_one();
        Ok(session)
    }
    fn logout_key(&self, key: &str) -> io::Result<()> {
        let mut registry = self
            .registry
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.update(&mut registry, |active| {
            active.remove(&verifier(key));
        })
    }
    fn lease(&self, key: &str) -> Option<Lease> {
        let state = self
            .registry
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let active = state.active.get(&verifier(key))?;
        Some(Lease {
            device_id: active.id.clone(),
            revoked: active.tx.subscribe(),
            renewal: active.renewal.clone(),
        })
    }

    #[cfg(test)]
    pub(crate) fn issue_test_lease(&self, device: &str) -> Lease {
        let code = self.issue();
        let key = self.redeem(&code, device).unwrap();
        self.lease(&key).unwrap()
    }
}

enum RevokeError {
    Denied(StatusCode),
    Storage(io::Error),
}

fn storage_error(error: io::Error) -> StatusCode {
    log::error!("Could not save paired Web devices: {error}");
    StatusCode::INTERNAL_SERVER_ERROR
}

/// Non-browser clients can present the same revocable session as a bearer credential.
fn credential(headers: &HeaderMap) -> Option<&str> {
    if let Some(value) = headers.get(header::AUTHORIZATION) {
        return value.to_str().ok()?.strip_prefix("Bearer ");
    }
    headers
        .get_all(header::COOKIE)
        .iter()
        .filter_map(|value| value.to_str().ok())
        .flat_map(|value| value.split(';'))
        .find_map(|s| s.trim().strip_prefix("maapetit_session="))
}
/// Reject requests before any business extractor runs.
pub(super) async fn require(
    State(state): State<WebState>,
    mut request: Request,
    next: Next,
) -> axum::response::Response {
    let key = credential(request.headers());
    let Some(lease) = key.and_then(|key| state.sessions.lease(key)) else {
        return StatusCode::UNAUTHORIZED.into_response();
    };
    let access = Access::new(&request, &lease, state.public_origin.as_deref());
    let path = request.uri().path();
    let is_revoke = path == "/sessions/revoke";
    let management = is_revoke
        || matches!(
            path,
            "/credentials/set"
                | "/credentials/remove"
                | "/updates/proxy"
                | "/notifications/test"
                | "/notifications/qq/start"
                | "/notifications/qq/poll"
                | "/notifications/qq/botkey/start"
                | "/notifications/qq/botkey/poll"
                | "/notifications/qq/botkey/cancel"
        );
    if management {
        if let Err(status) = access.manage() {
            return status.into_response();
        }
    }
    let sensitive =
        (management && !is_revoke) || (path == "/config" && request.method() != Method::GET);
    request.extensions_mut().insert(access);
    let cancellation = lease.clone();
    request.extensions_mut().insert(lease);
    let mut response = if sensitive {
        tokio::select! {
            biased;
            _ = cancellation.expired() => return StatusCode::UNAUTHORIZED.into_response(),
            result = next.run(request) => result,
        }
    } else {
        next.run(request).await
    };

    response
        .headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    response
}
/// Pairing is deliberately separate from protected business routes.
pub(super) async fn login(
    State(state): State<WebState>,
    headers: HeaderMap,
    Json(code): Json<String>,
) -> axum::response::Response {
    let secure = cookie_secure(&headers, state.public_origin.as_deref());
    let device = headers
        .get(header::USER_AGENT)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("API")
        .to_owned();
    let sessions = state.sessions.clone();
    match tokio::task::spawn_blocking(move || sessions.redeem(&code, &device)).await {
        Ok(Ok(key)) => (
            StatusCode::NO_CONTENT,
            [
                (header::SET_COOKIE, cookie(&key, secure)),
                (header::CACHE_CONTROL, HeaderValue::from_static("no-store")),
            ],
        )
            .into_response(),
        Ok(Err(status)) => status.into_response(),
        Err(err) => {
            log::error!("Web session pairing task failed: {err}");
            StatusCode::INTERNAL_SERVER_ERROR.into_response()
        }
    }
}

/// Refresh the browser cookie without turning bearer authentication into a cookie.
pub(super) async fn browser_heartbeat(
    State(state): State<WebState>,
    headers: HeaderMap,
) -> axum::response::Response {
    let secure = cookie_secure(&headers, state.public_origin.as_deref());
    let mut response = Json(serde_json::json!({ "ok": true })).into_response();
    if !headers.contains_key(header::AUTHORIZATION) {
        if let Some(key) = credential(&headers) {
            response
                .headers_mut()
                .insert(header::SET_COOKIE, cookie(key, secure));
        }
    }
    response
}

/// Mark the session cookie `Secure` only for requests that actually arrived through the
/// configured HTTPS public origin. A reverse proxy terminates TLS before forwarding to
/// loopback over plain HTTP, so `public_origin` alone cannot describe every request:
/// direct LAN/loopback HTTP clients must still receive a usable cookie.
fn cookie_secure(headers: &HeaderMap, public_origin: Option<&str>) -> bool {
    let Some(public) = public_origin else {
        return false;
    };
    let Ok(uri) = public.parse::<axum::http::Uri>() else {
        return false;
    };
    if uri.scheme_str() != Some("https") {
        return false;
    }
    let Some(public_host) = uri.authority().map(|a| super::normalize_authority(a.as_str(), 443)) else {
        return false;
    };
    let host_matches = |host: &str| super::normalize_authority(host, 443) == public_host;
    if headers
        .get(header::HOST)
        .and_then(|v| v.to_str().ok())
        .is_some_and(host_matches)
    {
        return true;
    }
    headers
        .get(header::ORIGIN)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|origin| super::normalize_origin(origin) == super::normalize_origin(public))
}

// Browser retention rolls forward with use. The host has no time-based device expiry.
fn cookie(key: &str, secure: bool) -> HeaderValue {
    let suffix = if secure { "; Secure" } else { "" };
    let mut value = HeaderValue::from_str(&format!(
        "maapetit_session={key}; HttpOnly; SameSite=Strict; Path=/api; Max-Age=31536000{suffix}"
    ))
    .expect("URL-safe credential");
    value.set_sensitive(true);
    value
}

fn expire_cookie(secure: bool) -> HeaderValue {
    let suffix = if secure { "; Secure" } else { "" };
    let mut value = HeaderValue::from_str(&format!(
        "maapetit_session=; HttpOnly; SameSite=Strict; Path=/api; Max-Age=0{suffix}"
    ))
    .expect("URL-safe credential");
    value.set_sensitive(true);
    value
}

/// List active browsers, including the caller.
pub(super) async fn list(State(state): State<WebState>, headers: HeaderMap) -> impl IntoResponse {
    Json(state.sessions.list(credential(&headers)).devices)
}

#[derive(serde::Deserialize)]
pub(super) struct Revocation {
    id: String,
}

/// Remove one device or all sessions without issuing a new credential.
pub(super) async fn revoke(
    State(state): State<WebState>,
    access: Access,
    lease: Lease,
    request: Request,
) -> axum::response::Response {
    use axum::extract::FromRequest;
    let target = tokio::select! {
        biased;
        _ = lease.expired() => return StatusCode::UNAUTHORIZED.into_response(),
        parsed = Json::<Revocation>::from_request(request, &state) => match parsed {
            Ok(Json(target)) => target,
            Err(rejection) => return rejection.into_response(),
        },
    };
    let sessions = state.sessions.clone();
    match tokio::task::spawn_blocking(move || sessions.revoke_as(&target.id, &access)).await {
        Ok(Ok(())) => StatusCode::NO_CONTENT.into_response(),
        Ok(Err(RevokeError::Denied(status))) => status.into_response(),
        Ok(Err(RevokeError::Storage(err))) => storage_error(err).into_response(),
        Err(err) => {
            log::error!("Web session revocation task failed: {err}");
            StatusCode::INTERNAL_SERVER_ERROR.into_response()
        }
    }
}

/// Revoke the current browser session, including upgraded connections.
pub(super) async fn logout(
    State(state): State<WebState>,
    headers: HeaderMap,
) -> axum::response::Response {
    let Some(key) = credential(&headers).map(str::to_owned) else {
        return StatusCode::UNAUTHORIZED.into_response();
    };
    let secure = cookie_secure(&headers, state.public_origin.as_deref());
    let sessions = state.sessions.clone();
    match tokio::task::spawn_blocking(move || sessions.logout_key(&key)).await {
        Ok(Ok(())) => (
            StatusCode::NO_CONTENT,
            [(header::SET_COOKIE, expire_cookie(secure))],
        )
            .into_response(),
        Ok(Err(err)) => storage_error(err).into_response(),
        Err(err) => {
            log::error!("Web session logout task failed: {err}");
            StatusCode::INTERNAL_SERVER_ERROR.into_response()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use tower::ServiceExt;

    #[tokio::test(start_paused = true)]
    async fn pairing_survives_restart_but_codes_and_revoked_devices_do_not() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("devices.json");
        let open = || Sessions::open(path.clone()).unwrap();
        let original = open();
        let first = original.redeem(&original.issue(), "first").unwrap();
        let second = original.redeem(&original.issue(), "second").unwrap();
        let unused = original.issue();
        let stored = std::fs::read_to_string(&path).unwrap();
        for secret in [&first, &second, &unused] {
            assert!(!stored.contains(secret));
        }
        let lease = original.lease(&first).unwrap();
        tokio::time::advance(Duration::from_secs(86400)).await;
        assert!(original.lease(&first).is_some());
        let pending = original.issue();
        original.close();
        lease.expired().await;
        let restored = open();
        assert!(restored.redeem(&pending, "third").is_err());
        assert!(restored.lease(&first).is_some());
        let id = restored
            .list(Some(&first))
            .devices
            .into_iter()
            .find(|row| row.current)
            .unwrap()
            .id;
        restored.revoke(&id).unwrap();
        restored.close();
        let next = open();
        assert!(next.lease(&first).is_none());
        assert!(next.lease(&second).is_some());
        next.revoke("all").unwrap();
        assert!(open().list(None).devices.is_empty());
    }

    #[test]
    fn failed_write_keeps_code_and_does_not_claim_revocation() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("devices.json");
        let sessions = Sessions::open(path.clone()).unwrap();
        let code = sessions.issue();
        std::fs::create_dir(&path).unwrap();
        assert_eq!(
            sessions.redeem(&code, "browser"),
            Err(StatusCode::INTERNAL_SERVER_ERROR)
        );
        assert!(sessions.list(None).devices.is_empty());
        std::fs::remove_dir(&path).unwrap();
        let key = sessions.redeem(&code, "browser").unwrap();
        std::fs::rename(&path, dir.path().join("saved")).unwrap();
        std::fs::create_dir(path).unwrap();
        assert!(sessions.revoke("all").is_err());
        assert!(sessions.lease(&key).is_some());
    }

    #[tokio::test(start_paused = true)]
    async fn only_the_original_session_and_run_extend_preparation() {
        let sessions = Sessions::default();
        let connect = || {
            let key = sessions.redeem(&sessions.issue(), "test").unwrap();
            sessions.lease(&key).unwrap()
        };
        let owner = connect();
        let other = connect();
        let start = Instant::now();
        let timeout = owner.clone().preparation_expired("run".into());
        let heartbeat = async {
            tokio::time::sleep(Duration::from_secs(60)).await;
            owner.renew("run".into());
            tokio::time::sleep(Duration::from_secs(60)).await;
            owner.renew("previous".into());
            other.renew("run".into());
        };
        tokio::join!(timeout, heartbeat);
        assert_eq!(start.elapsed().as_secs(), 150);
    }

    #[tokio::test]
    async fn lan_http_pairing_accepts_default_port_and_issues_a_browser_cookie() {
        let sessions = Arc::new(Sessions::default());
        let mut state = state(sessions.clone());
        state.allow_lan_access = true;
        state.actual_port = 80;
        let request = axum::http::Request::post("/api/session/pair")
            .header("host", "192.168.1.50")
            .header("origin", "http://192.168.1.50")
            .header("content-type", "application/json")
            .body(Body::from(
                serde_json::to_string(&sessions.issue()).unwrap(),
            ))
            .unwrap();
        let response = router(state).oneshot(request).await.unwrap();
        assert_eq!(response.status(), StatusCode::NO_CONTENT);
        let cookie = response.headers()["set-cookie"].to_str().unwrap();
        assert!(cookie.contains("HttpOnly; SameSite=Strict; Path=/api"));
        assert!(!cookie.contains("Secure"));
    }

    #[tokio::test]
    async fn paired_webhook_test_rejects_loopback_before_submission() {
        let sessions = Arc::new(Sessions::default());
        let key = sessions.redeem(&sessions.issue(), "browser").unwrap();
        let mut host = state(sessions);
        let dir = tempfile::tempdir().unwrap();
        host.app_config = Arc::new(AppConfigState::open(dir.path(), dir.path()));
        let sink = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        sink.set_nonblocking(true).unwrap();
        let mut payload = serde_json::json!({"config": {
            "type": "customWebhook", "id": "sample", "body": "{}",
            "url": format!("http://{}/private", sink.local_addr().unwrap())
        }});
        host.app_config.commit(0, serde_json::json!({"version":"1.0","instances":[],
            "settings":{"externalNotification":{"configs":[payload["config"]]}}
        })).unwrap();
        payload["config"]["privateAccess"] = serde_json::json!(true);
        payload["config"]["guard"] = serde_json::json!(true);
        let request = axum::http::Request::post("/api/notifications/test")
            .header("host", "127.0.0.1:12701")
            .header("origin", "http://127.0.0.1:12701")
            .header("cookie", format!("maapetit_session={key}"))
            .header("content-type", "application/json")
            .body(Body::from(payload.to_string()))
            .unwrap();
        let response = router(host).oneshot(request).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(response.into_body(), 4096).await.unwrap();
        let receipt: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(receipt["safeErrorCode"], "private_webhook_denied");
        assert_eq!(receipt["currentSegment"]["state"], "not_started");
        assert!(!receipt.to_string().contains("/private"));
        assert_eq!(
            sink.accept().unwrap_err().kind(),
            std::io::ErrorKind::WouldBlock
        );
    }

    #[tokio::test]
    async fn paired_browser_cannot_test_or_grant_desktop_delivery() {
        let sessions = Arc::new(Sessions::default());
        let key = sessions.redeem(&sessions.issue(), "browser").unwrap();
        let mut host = state(sessions);
        let dir = tempfile::tempdir().unwrap();
        host.app_config = Arc::new(AppConfigState::open(dir.path(), dir.path()));
        let config = host.app_config.clone();
        let api = router(host);
        let request = axum::http::Request::builder()
            .method("POST")
            .uri("/api/notifications/test")
            .header("host", "127.0.0.1:12701")
            .header("origin", "http://127.0.0.1:12701")
            .header("cookie", format!("maapetit_session={key}"))
            .header("content-type", "application/json")
            .body(Body::from(
                r#"{"config":{"type":"systemNotification","id":"desktop","desktop":"Test"}}"#,
            ))
            .unwrap();
        let response = api.clone().oneshot(request).await.unwrap();
        assert_eq!(response.status(), StatusCode::FORBIDDEN);
        let history = maapetit_app::notification_delivery_history(&config);
        assert_eq!(
            serde_json::to_value(history).unwrap(),
            serde_json::json!({"automatic":[],"tests":[]})
        );

        // A headless failure is still a valid receipt. The browser gets only evidence.
        maapetit_app::test_notification(&config, maapetit_notification::desktop::sample(), None)
            .await;
        let read = axum::http::Request::builder()
            .uri("/api/notifications/history")
            .header("host", "127.0.0.1:12701")
            .header("cookie", format!("maapetit_session={key}"))
            .body(Body::empty())
            .unwrap();
        let response = api.oneshot(read).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(response.into_body(), 4096)
            .await
            .unwrap();
        let value: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        let channel = &value["tests"][0]["channels"][0];
        assert_eq!(channel["type"], "systemNotification");
        assert_eq!(channel["status"], "failed");
        assert_ne!(channel["id"], "desktop");
        for field in ["title", "body", "content", "error"] {
            assert!(channel.get(field).is_none());
        }
    }

    #[tokio::test]
    async fn reverse_proxy_public_origin_passes_pairing_and_api_but_blocks_forged_origins() {
        let sessions = Arc::new(Sessions::default());
        let mut host = state(sessions.clone());
        host.public_origin = Some("https://maa.example.com".to_owned());
        let api = router(host);

        // 1) 配对：Cloudflare 隧道转发后 Host/Origin 为公网域名，端口 443
        let pair = axum::http::Request::post("/api/session/pair")
            .header("host", "maa.example.com")
            .header("origin", "https://maa.example.com")
            .header("sec-fetch-site", "same-origin")
            .header("content-type", "application/json")
            .body(Body::from(serde_json::to_string(&sessions.issue()).unwrap()))
            .unwrap();
        let resp = api.clone().oneshot(pair).await.unwrap();
        assert_eq!(resp.status(), StatusCode::NO_CONTENT);
        let cookie = resp.headers()["set-cookie"].to_str().unwrap().to_owned();
        assert!(cookie.contains("Secure"), "HTTPS public origin must set Secure cookie");
        let key = cookie
            .split(';')
            .next()
            .unwrap()
            .strip_prefix("maapetit_session=")
            .unwrap()
            .to_owned();

        // 2) 业务 API：使用配对得到的 cookie 访问
        let get = |host: &str, origin: &str, fetch_site: &str, key: &str| {
            axum::http::Request::builder()
                .method("GET")
                .uri("/api/notifications/history")
                .header("host", host)
                .header("origin", origin)
                .header("sec-fetch-site", fetch_site)
                .header("cookie", format!("maapetit_session={key}"))
                .body(Body::empty())
                .unwrap()
        };
        let resp = api
            .clone()
            .oneshot(get("maa.example.com", "https://maa.example.com", "same-origin", &key))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        // 3) 伪造来源与跨站 Fetch Metadata 均被拒
        for (host, origin, site) in [
            ("evil.example", "https://evil.example", "same-origin"),
            ("maa.example.com", "https://evil.example", "same-origin"),
            ("127.0.0.1:12701", "https://maa.example.com", "same-origin"),
            ("maa.example.com", "http://127.0.0.1:12701", "same-origin"),
            ("maa.example.com", "https://maa.example.com", "same-site"),
            ("maa.example.com", "https://maa.example.com", "cross-site"),
            ("127.0.0.1:12701", "http://127.0.0.1:12701", "same-site"),
            ("maa.example.com", "tauri://localhost", "same-origin"),
            ("maa.example.com", "http://tauri.localhost", "same-origin"),
        ] {
            let resp = api.clone().oneshot(get(host, origin, site, &key)).await.unwrap();
            assert_eq!(resp.status(), StatusCode::FORBIDDEN, "{host} {origin} {site}");
        }

        // Public Host state-changing writes without Origin must be rejected.
        let public_write = axum::http::Request::post("/api/session/pair")
            .header("host", "maa.example.com")
            .header("sec-fetch-site", "same-origin")
            .header("content-type", "application/json")
            .body(Body::from(serde_json::to_string(&sessions.issue()).unwrap()))
            .unwrap();
        let resp = api.clone().oneshot(public_write).await.unwrap();
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);

        // Public Host same-origin GET without Origin (e.g. heartbeat) stays compatible.
        let public_get = axum::http::Request::get("/api/heartbeat")
            .header("host", "maa.example.com")
            .header("cookie", format!("maapetit_session={key}"))
            .body(Body::empty())
            .unwrap();
        let resp = api.clone().oneshot(public_get).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        // 4) 本机直连不受影响（保留 sec-fetch-site 同源检查）
        let resp = api
            .clone()
            .oneshot(get("127.0.0.1:12701", "http://127.0.0.1:12701", "same-origin", &key))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        // 5) WebSocket 升级走同一套校验：用真实连接确认反代域名可 101 升级
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let mut ws_state = state(sessions.clone());
        ws_state.public_origin = Some("https://maa.example.com".to_owned());
        let server = tokio::spawn(async move {
            axum::serve(
                listener,
                router(ws_state).into_make_service_with_connect_info::<SocketAddr>(),
            )
            .await
        });
        let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
        let upgrade = format!(
            "GET /api/ws HTTP/1.1\r\nHost: maa.example.com\r\nOrigin: https://maa.example.com\r\nCookie: maapetit_session={key}\r\nConnection: Upgrade\r\nUpgrade: websocket\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n"
        );
        stream.write_all(upgrade.as_bytes()).await.unwrap();
        let mut response = [0u8; 256];
        let read = stream.read(&mut response).await.unwrap();
        let head = String::from_utf8_lossy(&response[..read]);
        assert!(head.starts_with("HTTP/1.1 101"), "unexpected WS response: {head}");

        // A WebSocket upgrade on the public Host without Origin must be rejected.
        let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
        let upgrade = format!(
            "GET /api/ws HTTP/1.1\r\nHost: maa.example.com\r\nCookie: maapetit_session={key}\r\nConnection: Upgrade\r\nUpgrade: websocket\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n"
        );
        stream.write_all(upgrade.as_bytes()).await.unwrap();
        let mut response = [0u8; 256];
        let read = stream.read(&mut response).await.unwrap();
        let head = String::from_utf8_lossy(&response[..read]);
        assert!(head.starts_with("HTTP/1.1 403"), "unexpected WS response: {head}");
        server.abort();
    }

    #[tokio::test]
    async fn public_reverse_proxy_session_has_no_local_management_privileges() {
        let sessions = Arc::new(Sessions::default());
        let mut state = state(sessions.clone());
        state.public_origin = Some("https://maa.example.com".to_owned());
        let api = router(state);

        // Pair through the trusted public Host/Origin to obtain a normal public session.
        let pair = axum::http::Request::post("/api/session/pair")
            .header("host", "maa.example.com")
            .header("origin", "https://maa.example.com")
            .header("sec-fetch-site", "same-origin")
            .header("content-type", "application/json")
            .extension(axum::extract::ConnectInfo(
                "127.0.0.1:43210".parse::<SocketAddr>().unwrap(),
            ))
            .body(Body::from(serde_json::to_string(&sessions.issue()).unwrap()))
            .unwrap();
        let resp = api.clone().oneshot(pair).await.unwrap();
        assert_eq!(resp.status(), StatusCode::NO_CONTENT);
        let cookie = resp
            .headers()
            .get(header::SET_COOKIE)
            .unwrap()
            .to_str()
            .unwrap();
        let key = cookie
            .split(';')
            .next()
            .unwrap()
            .trim_start_matches("maapetit_session=")
            .to_owned();
        let lease = sessions.lease(&key).unwrap();

        let public_request = |method: Method, path: &str, peer: &str| {
            axum::http::Request::builder()
                .method(method)
                .uri(format!("/api{path}"))
                .header("host", "maa.example.com")
                .header("origin", "https://maa.example.com")
                .header("sec-fetch-site", "same-origin")
                .header("cookie", format!("maapetit_session={key}"))
                .header("content-type", "application/json")
                .extension(axum::extract::ConnectInfo(
                    peer.parse::<SocketAddr>().unwrap(),
                ))
                .body(Body::from("{}"))
                .unwrap()
        };

        // #1772 local-management routes: BotKey, credentials, device revocation, Bot switches.
        for path in [
            "/credentials/set",
            "/credentials/remove",
            "/updates/proxy",
            "/notifications/test",
            "/notifications/qq/start",
            "/notifications/qq/poll",
            "/notifications/qq/botkey/start",
            "/notifications/qq/botkey/poll",
            "/notifications/qq/botkey/cancel",
            "/sessions/revoke",
        ] {
            // A reverse proxy on loopback must not elevate a public session.
            for peer in ["127.0.0.1:43210", "192.0.2.1:80"] {
                let resp = api
                    .clone()
                    .oneshot(public_request(Method::POST, path, peer))
                    .await
                    .unwrap();
                assert_eq!(resp.status(), StatusCode::FORBIDDEN, "path={path} peer={peer}");
            }
        }

        // Config commits from a public session are non-local, so #1772 blocks Bot escalation.
        let req = public_request(Method::PUT, "/config", "127.0.0.1:43210");
        let access = Access::new(&req, &lease, Some("https://maa.example.com"));
        assert_eq!(access.check(), Ok(false));
    }

    #[tokio::test]
    async fn public_config_commit_and_loopback_overlap_cannot_escalate_bot_privileges() {
        use maapetit_config::AppConfigState;

        let dir = tempfile::tempdir().unwrap();
        let app_config = Arc::new(AppConfigState::open(dir.path(), dir.path()));
        let sessions = Arc::new(Sessions::default());
        let code = sessions.issue();
        let key = sessions.redeem(&code, "browser").unwrap();
        let lease = sessions.lease(&key).unwrap();

        let make_api = |public_origin: Option<&str>| {
            let mut state = state(sessions.clone());
            state.app_config = app_config.clone();
            state.public_origin = public_origin.map(str::to_owned);
            router(state)
        };
        let commit = |revision: u64, host: &str, origin: &str, peer: &str| {
            axum::http::Request::put("/api/config")
                .header("host", host)
                .header("origin", origin)
                .header("sec-fetch-site", "same-origin")
                .header("cookie", format!("maapetit_session={key}"))
                .header("content-type", "application/json")
                .extension(axum::extract::ConnectInfo(
                    peer.parse::<SocketAddr>().unwrap(),
                ))
                .body(Body::from(
                    serde_json::json!({
                        "revision": revision,
                        "config": {
                            "settings": {
                                "externalNotification": {
                                    "delivery": {"botCommands": true, "botControl": true},
                                    "configs": []
                                }
                            },
                            "instances": []
                        }
                    })
                    .to_string(),
                ))
                .unwrap()
        };
        let bot_delivery = || {
            app_config.snapshot().value["settings"]["externalNotification"]["delivery"].clone()
        };

        // Real public-session PUT /api/config through a loopback reverse proxy must be
        // rejected and leave Bot switches untouched.
        let public_api = make_api(Some("https://maa.example.com"));
        let resp = public_api
            .clone()
            .oneshot(commit(
                0,
                "maa.example.com",
                "https://maa.example.com",
                "127.0.0.1:43210",
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(app_config.snapshot().revision, 0);
        assert_ne!(bot_delivery()["botCommands"], true);
        assert_ne!(bot_delivery()["botControl"], true);

        // Boundary: a configured public origin overlapping loopback is fail-closed even
        // when the request Host really is that loopback address.
        let overlap_api = make_api(Some("http://127.0.0.1:12701"));
        let req = commit(0, "127.0.0.1:12701", "http://127.0.0.1:12701", "127.0.0.1:43210");
        assert_eq!(
            Access::new(&req, &lease, Some("http://127.0.0.1:12701")).check(),
            Ok(false)
        );
        let resp = overlap_api.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(app_config.snapshot().revision, 0);

        // Normal loopback management still works when no public origin is configured.
        let local_api = make_api(None);
        let req = commit(0, "127.0.0.1:12701", "http://127.0.0.1:12701", "127.0.0.1:43210");
        assert_eq!(Access::new(&req, &lease, None).check(), Ok(true));
        let resp = local_api.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(app_config.snapshot().revision, 1);
        assert_eq!(bot_delivery()["botCommands"], true);
    }

    #[tokio::test]
    async fn public_https_origin_does_not_add_secure_to_lan_http_cookies() {
        let sessions = Arc::new(Sessions::default());
        let mut state = state(sessions.clone());
        state.allow_lan_access = true;
        state.public_origin = Some("https://maa.example.com".to_owned());
        let api = router(state);

        // LAN HTTP pairing must not receive a Secure cookie that the browser discards.
        let code = sessions.issue();
        let lan_pair = axum::http::Request::post("/api/session/pair")
            .header("host", "192.168.1.50:12701")
            .header("origin", "http://192.168.1.50:12701")
            .header("content-type", "application/json")
            .body(Body::from(serde_json::to_string(&code).unwrap()))
            .unwrap();
        let resp = api.clone().oneshot(lan_pair).await.unwrap();
        assert_eq!(resp.status(), StatusCode::NO_CONTENT);
        let lan_cookie = resp.headers()["set-cookie"].to_str().unwrap().to_owned();
        assert!(lan_cookie.contains("HttpOnly; SameSite=Strict; Path=/api"));
        assert!(!lan_cookie.contains("Secure"), "{lan_cookie}");
        let lan_key = lan_cookie
            .split(';')
            .next()
            .unwrap()
            .strip_prefix("maapetit_session=")
            .unwrap()
            .to_owned();

        // LAN heartbeat keeps the cookie usable and does not turn it into Secure.
        let lan_heartbeat = axum::http::Request::get("/api/heartbeat")
            .header("host", "192.168.1.50:12701")
            .header("cookie", format!("maapetit_session={lan_key}"))
            .body(Body::empty())
            .unwrap();
        let resp = api.clone().oneshot(lan_heartbeat).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert!(!resp.headers()["set-cookie"]
            .to_str()
            .unwrap()
            .contains("Secure"));

        // HTTPS public origin still receives a Secure cookie on pairing/heartbeat/logout.
        let code = sessions.issue();
        let public_pair = axum::http::Request::post("/api/session/pair")
            .header("host", "maa.example.com")
            .header("origin", "https://maa.example.com")
            .header("content-type", "application/json")
            .body(Body::from(serde_json::to_string(&code).unwrap()))
            .unwrap();
        let resp = api.clone().oneshot(public_pair).await.unwrap();
        assert_eq!(resp.status(), StatusCode::NO_CONTENT);
        let public_cookie = resp.headers()["set-cookie"].to_str().unwrap().to_owned();
        assert!(public_cookie.contains("Secure"), "{public_cookie}");
        let public_key = public_cookie
            .split(';')
            .next()
            .unwrap()
            .strip_prefix("maapetit_session=")
            .unwrap()
            .to_owned();
        let public_heartbeat = axum::http::Request::get("/api/heartbeat")
            .header("host", "maa.example.com")
            .header("cookie", format!("maapetit_session={public_key}"))
            .body(Body::empty())
            .unwrap();
        let resp = api.clone().oneshot(public_heartbeat).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert!(resp.headers()["set-cookie"]
            .to_str()
            .unwrap()
            .contains("Secure"));

        let lan_logout = axum::http::Request::delete("/api/session")
            .header("host", "192.168.1.50:12701")
            .header("cookie", format!("maapetit_session={lan_key}"))
            .body(Body::empty())
            .unwrap();
        let resp = api.clone().oneshot(lan_logout).await.unwrap();
        assert_eq!(resp.status(), StatusCode::NO_CONTENT);
        assert!(!resp.headers()["set-cookie"]
            .to_str()
            .unwrap()
            .contains("Secure"));
        let public_logout = axum::http::Request::delete("/api/session")
            .header("host", "maa.example.com")
            .header("origin", "https://maa.example.com")
            .header("cookie", format!("maapetit_session={public_key}"))
            .body(Body::empty())
            .unwrap();
        let resp = api.oneshot(public_logout).await.unwrap();
        assert_eq!(resp.status(), StatusCode::NO_CONTENT);
        assert!(resp.headers()["set-cookie"]
            .to_str()
            .unwrap()
            .contains("Secure"));
    }

    #[tokio::test]
    async fn notification_history_requires_a_live_session_and_is_read_only() {
        let sessions = Arc::new(Sessions::default());
        let key = sessions.redeem(&sessions.issue(), "browser").unwrap();
        let api = router(state(sessions.clone()));
        let request = |method, origin| {
            axum::http::Request::builder()
                .method(method)
                .uri("/api/notifications/history")
                .header("host", "127.0.0.1:12701")
                .header("origin", origin)
                .header("cookie", format!("maapetit_session={key}"))
                .body(Body::empty())
                .unwrap()
        };
        let valid = "http://127.0.0.1:12701";
        let response = api.clone().oneshot(request("GET", valid)).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.headers()["cache-control"], "no-store");
        let body = axum::body::to_bytes(response.into_body(), 1024)
            .await
            .unwrap();
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&body).unwrap(),
            serde_json::json!({"automatic": [], "tests": []})
        );
        let response = api.clone().oneshot(request("POST", valid)).await.unwrap();
        assert_eq!(response.status(), StatusCode::METHOD_NOT_ALLOWED);
        let response = api
            .clone()
            .oneshot(request("GET", "https://invalid.test"))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::FORBIDDEN);
        sessions.revoke("all").unwrap();
        let response = api.oneshot(request("GET", valid)).await.unwrap();
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn http2_reaches_session_authentication() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let sessions = Arc::new(Sessions::default());
        let key = sessions.redeem(&sessions.issue(), "browser").unwrap();
        let mut state = state(sessions);
        state.actual_port = addr.port();
        state.allow_lan_access = true;
        let server = tokio::spawn(async move { axum::serve(listener, router(state)).await });
        let client = reqwest::Client::builder()
            .no_proxy()
            .http2_prior_knowledge()
            .timeout(std::time::Duration::from_secs(5))
            .build()
            .unwrap();
        let url = format!("http://{addr}/api/heartbeat");
        let response = client.get(&url).send().await.unwrap();
        assert_eq!(response.version(), reqwest::Version::HTTP_2);
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
        let response = client
            .get(url)
            .header("cookie", format!("maapetit_session={key}"))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        server.abort();
    }

    #[tokio::test]
    async fn management_needs_real_loopback_and_a_live_lease() {
        let sessions = Arc::new(Sessions::default());
        let key = sessions.redeem(&sessions.issue(), "browser").unwrap();
        let api = super::router(state(sessions.clone()));
        let lease = sessions.lease(&key).unwrap();
        let request = |ip: &str, forwarded: bool, path: &str| {
            let mut builder = axum::http::Request::builder()
                .method("POST")
                .uri(format!("/api{path}"))
                .header("host", "127.0.0.1:12701")
                .header("cookie", format!("maapetit_session={key}"))
                .header("content-type", "application/json")
                .extension(axum::extract::ConnectInfo(
                    ip.parse::<SocketAddr>().unwrap(),
                ));
            if forwarded {
                builder = builder.header("x-forwarded-for", "127.0.0.1");
            }
            builder.body(Body::from("{}")).unwrap()
        };
        for path in [
            "/credentials/set",
            "/credentials/remove",
            "/updates/proxy",
            "/notifications/test",
            "/notifications/qq/start",
            "/notifications/qq/poll",
            "/notifications/qq/botkey/start",
            "/notifications/qq/botkey/poll",
            "/notifications/qq/botkey/cancel",
            "/sessions/revoke",
        ] {
            for (ip, forwarded) in [("192.0.2.1:80", false), ("127.0.0.1:80", true)] {
                let response = api
                    .clone()
                    .oneshot(request(ip, forwarded, path))
                    .await
                    .unwrap();
                assert_eq!(response.status(), StatusCode::FORBIDDEN, "{path}");
            }
        }
        let local = request("127.0.0.1:80", false, "/credentials/set");
        let pending = Access::new(&local, &lease, None);
        assert!(pending.manage().is_ok());
        assert_eq!(
            api.clone().oneshot(local).await.unwrap().status(),
            StatusCode::UNPROCESSABLE_ENTITY
        );
        sessions.logout_key(&key).unwrap();
        assert_eq!(pending.manage(), Err(StatusCode::UNAUTHORIZED));
        let other = sessions.redeem(&sessions.issue(), "other").unwrap();
        assert!(matches!(
            sessions.revoke_as("all", &pending),
            Err(RevokeError::Denied(StatusCode::UNAUTHORIZED))
        ));
        assert!(sessions.lease(&other).is_some());
        assert_eq!(
            api.clone()
                .oneshot(request("127.0.0.1:80", false, "/credentials/set"))
                .await
                .unwrap()
                .status(),
            StatusCode::UNAUTHORIZED
        );

        let revoke_all = axum::http::Request::builder()
            .method("POST")
            .uri("/api/sessions/revoke")
            .header("host", "127.0.0.1:12701")
            .header("cookie", format!("maapetit_session={other}"))
            .header("content-type", "application/json")
            .extension(axum::extract::ConnectInfo(
                "127.0.0.1:80".parse::<SocketAddr>().unwrap(),
            ))
            .body(Body::from(r#"{"id":"all"}"#))
            .unwrap();
        assert_eq!(
            api.clone().oneshot(revoke_all).await.unwrap().status(),
            StatusCode::NO_CONTENT
        );
        assert!(sessions.lease(&other).is_none());
        let after_revoke = axum::http::Request::builder()
            .method("GET")
            .uri("/api/sessions")
            .header("host", "127.0.0.1:12701")
            .header("cookie", format!("maapetit_session={other}"))
            .extension(axum::extract::ConnectInfo(
                "127.0.0.1:80".parse::<SocketAddr>().unwrap(),
            ))
            .body(Body::empty())
            .unwrap();
        assert_eq!(
            api.oneshot(after_revoke).await.unwrap().status(),
            StatusCode::UNAUTHORIZED
        );
    }

    // In-process requests skip the listener. Model the same loopback peer as the test host.
    fn router(host: WebState) -> Router {
        super::router(host).layer(axum::Extension(axum::extract::ConnectInfo(
            SocketAddr::from(([127, 0, 0, 1], 12701)),
        )))
    }

    fn state(sessions: Arc<Sessions>) -> WebState {
        WebState {
            restart: Arc::default(),
            sessions,
            actual_port: 12701,
            allow_lan_access: false,
            public_origin: None,
            public_origin_source: "none",
            app_config: Arc::new(AppConfigState::open(
                std::path::Path::new("missing"),
                std::path::Path::new("missing"),
            )),
            maa_state: Arc::default(),
            events: Arc::new(EventBus::new(16)),
            aggregator: Arc::new(AggregatorState::new(None).unwrap()),
        }
    }

    #[tokio::test]
    async fn http2_uses_authority_and_all_cookie_fields() {
        let sessions = Arc::new(Sessions::default());
        let key = sessions.redeem(&sessions.issue(), "browser").unwrap();
        let mut state = state(sessions);
        state.allow_lan_access = true;
        let api = router(state);
        let request = |host: Option<&str>| {
            let mut builder = axum::http::Request::builder()
                .version(axum::http::Version::HTTP_2)
                .uri("https://127.0.0.1:12701/api/heartbeat")
                .header("origin", "https://127.0.0.1:12701")
                .header("cookie", "other=1")
                .header("cookie", format!("maapetit_session={key}"));
            if let Some(host) = host {
                builder = builder.header("host", host);
            }
            builder.body(Body::empty()).unwrap()
        };
        let response = api.clone().oneshot(request(None)).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response.headers()["access-control-allow-origin"],
            "https://127.0.0.1:12701"
        );
        let response = api.oneshot(request(Some("localhost:12701"))).await.unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn pairing_is_single_use_and_revocation_ends_leases() {
        let sessions = Arc::new(Sessions::default());
        let api = router(state(sessions.clone()));
        for (method, path) in every_endpoint() {
            let route = path
                .replace(":id", "test")
                .replace(":task_id", "42")
                .replace(":hold_id", "42");
            let request = axum::http::Request::builder()
                .method(method.to_ascii_uppercase().as_str())
                .uri(format!("/api{route}"))
                .header("host", "127.0.0.1:12701")
                .body(Body::empty())
                .unwrap();
            assert_eq!(
                api.clone().oneshot(request).await.unwrap().status(),
                StatusCode::UNAUTHORIZED,
                "{route}"
            );
        }
        let code = sessions.issue();
        assert!(sessions.list(None).pairing_seconds_left.is_some());
        let key = sessions.redeem(&code, "browser").unwrap();
        tokio::time::timeout(Duration::from_secs(1), sessions.wait_redeemed())
            .await
            .unwrap();
        assert!(sessions.list(None).pairing_seconds_left.is_none());
        assert!(sessions.redeem(&code, "browser").is_err());
        let lease = sessions.lease(&key).unwrap();
        for path in [
            "/api/local-file?path=interface.json",
            "/api/restart-as-admin",
        ] {
            let request = axum::http::Request::builder()
                .uri(path)
                .header("host", "127.0.0.1:12701")
                .header("cookie", format!("maapetit_session={key}"))
                .body(Body::empty())
                .unwrap();
            assert_eq!(
                api.clone().oneshot(request).await.unwrap().status(),
                StatusCode::NOT_FOUND
            );
        }
        let request = axum::http::Request::builder()
            .method("DELETE")
            .uri("/api/session")
            .header("host", "127.0.0.1:12701")
            .header("cookie", format!("maapetit_session={key}"))
            .body(Body::empty())
            .unwrap();
        assert_eq!(
            api.oneshot(request).await.unwrap().status(),
            StatusCode::NO_CONTENT
        );
        tokio::time::timeout(Duration::from_secs(1), lease.expired())
            .await
            .unwrap();
        assert!(sessions.lease(&key).is_none());
    }

    #[tokio::test]
    async fn revoke_one_device_without_disclosing_keys_or_disconnecting_neighbors() {
        let sessions = Sessions::default();
        let first = sessions.redeem(&sessions.issue(), "one").unwrap();
        let second = sessions.redeem(&sessions.issue(), "two").unwrap();
        let visible = sessions.list(Some(&first)).devices;
        assert!(!serde_json::to_string(&visible).unwrap().contains(&first));
        let lease = sessions.lease(&first).unwrap();
        sessions
            .revoke(&visible.iter().find(|v| v.current).unwrap().id)
            .unwrap();
        tokio::time::timeout(Duration::from_secs(1), lease.expired())
            .await
            .unwrap();
        assert!(sessions.lease(&first).is_none());
        assert!(sessions.lease(&second).is_some());
        sessions.revoke("all").unwrap();
        assert!(sessions.list(None).devices.is_empty());
    }
}

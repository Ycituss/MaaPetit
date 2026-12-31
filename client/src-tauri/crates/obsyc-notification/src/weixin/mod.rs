//! Opt-in, desktop-only iLink verification. Only confirmed sessions enter the system credential store.
mod delivery;
mod status;
pub use status::Fault;
mod vault;
use base64::{engine::general_purpose::STANDARD, Engine};
pub(super) use delivery::deliver;
use serde_json::{json, Value};
use std::{
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Mutex, Weak,
    },
    time::{Duration, Instant},
};
use tokio::sync::oneshot;

const ROOT: &str = "https://ilinkai.weixin.qq.com";
type Result<T> = std::result::Result<T, Fault>;

fn random() -> Result<String> {
    let mut bytes = [0u8; 16];
    getrandom::getrandom(&mut bytes).map_err(|_| Fault::Entropy)?;
    Ok(format!("{:032x}", u128::from_le_bytes(bytes)))
}
fn field<'a>(v: &'a Value, k: &str) -> Result<&'a str> {
    v[k].as_str()
        .filter(|s| !s.trim().is_empty())
        .ok_or(Fault::Invalid)
}
fn metadata() -> Value {
    json!({"channel_version":concat!("3.0.0-beta-1/Obsyc-",env!("CARGO_PKG_VERSION")),
 "bot_agent":concat!("Obsyc/",env!("CARGO_PKG_VERSION"))})
}
// The iLink application header is stable across Obsyc releases.
const APP_ID: &str = "bot";

fn request(path: &str, get: bool) -> Result<reqwest::RequestBuilder> {
    let client = reqwest::Client::builder()
        .https_only(true)
        .redirect(reqwest::redirect::Policy::none())
        .retry(reqwest::retry::never())
        .connect_timeout(Duration::from_secs(8))
        .timeout(Duration::from_secs(36))
        .build()
        .map_err(|_| Fault::Network)?;
    let url = format!("{ROOT}/ilink/bot/{path}");
    let r = if get {
        client.get(url)
    } else {
        let mut n = [0u8; 4];
        getrandom::getrandom(&mut n).map_err(|_| Fault::Network)?;
        client
            .post(url)
            .header("AuthorizationType", "ilink_bot_token")
            .header(
                "X-WECHAT-UIN",
                STANDARD.encode(u32::from_le_bytes(n).to_string()),
            )
    };
    Ok(r.header("iLink-App-Id", APP_ID)
        .header("iLink-App-ClientVersion", "196608"))
}
fn transport_error(e: reqwest::Error) -> Fault {
    if e.is_timeout() && !e.is_connect() {
        Fault::PollTimeout
    } else {
        Fault::Network
    }
}

async fn response(req: reqwest::RequestBuilder) -> Result<Value> {
    let r = req.send().await.map_err(transport_error)?;
    if !r.status().is_success() {
        return Err(Fault::Http);
    }
    let v = read_json(r).await?;
    check_response(&v)?;
    Ok(v)
}

async fn read_json(mut r: reqwest::Response) -> Result<Value> {
    let mut bytes = Vec::new();
    while let Some(data) = r.chunk().await.map_err(transport_error)? {
        if bytes.len() + data.len() > 1024 * 1024 {
            return Err(Fault::Oversize);
        }
        bytes.extend_from_slice(&data);
    }
    serde_json::from_slice(&bytes).map_err(|_| Fault::Malformed)
}

fn check_response(v: &Value) -> Result<()> {
    if v["ret"] == -14 || v["errcode"] == -14 {
        return Err(Fault::Revoked);
    }
    if !v.is_object()
        || ["ret", "errcode"]
            .iter()
            .any(|k| v.get(*k).is_some_and(|n| n != 0))
    {
        return Err(Fault::Rejected);
    }
    Ok(())
}

#[derive(Clone, Default)]
struct Session {
    id: String,
    qr: String,
    token: String,
    owner: String,
    bot: String,
    challenge: String,
    cursor: String,
    failures: u8,
    context: String,
    until: Option<Instant>,
    pin: bool,
    scanned: bool,
}
// Dropping a pending verification closes its receiver and aborts the network wait.
struct Pending {
    session: Session,
    poll: Option<oneshot::Sender<()>>,
}

impl Pending {
    fn new(session: Session) -> Self {
        Self {
            session,
            poll: None,
        }
    }
}

/// Only the active binding owns a strong reference. Copies carried by a plan
/// or pending request cannot extend the grant, even through an off/on cycle.
#[derive(Clone, Debug)]
pub(super) struct Permit(Weak<()>);

impl Permit {
    fn current(&self) -> bool {
        self.0.strong_count() > 0
    }
}

impl PartialEq for Permit {
    fn eq(&self, other: &Self) -> bool {
        self.0.ptr_eq(&other.0)
    }
}

impl Eq for Permit {}

struct ActiveBinding {
    recipient: String,
    automatic: bool,
    // Prepared requests only borrow the current grant. Revocation, replacement
    // or unlink drops its sole owner without blocking on the credentials lock.
    consent: Arc<()>,
    id: String,
    identity: [u8; 32],
}

// Changing the active handle invalidates any outstanding verification.
#[derive(Default)]
struct Sessions {
    active: Option<ActiveBinding>,
    pending: Option<Pending>,
}
static STATE: Mutex<Sessions> = Mutex::new(Sessions {
    active: None,
    pending: None,
});

/// Monotonic authorization/binding generation observed by pending Bot requests.
static BINDING_EPOCH: AtomicU64 = AtomicU64::new(0);

fn bump_binding_epoch() {
    BINDING_EPOCH.fetch_add(1, Ordering::Relaxed);
}

pub fn binding_epoch() -> u64 {
    BINDING_EPOCH.load(Ordering::Relaxed)
}

mod view;
pub use view::{observe, snapshot};

// Never block the UI or an async worker on a credential service or its session lock.
async fn transaction<T: Send + 'static>(
    operation: impl FnOnce(&mut Sessions) -> Result<T> + Send + 'static,
) -> Result<T> {
    tokio::task::spawn_blocking(move || {
        let mut state = STATE.lock().map_err(|_| Fault::Changed)?;
        let epoch = binding_epoch();
        let grant = state.active.as_ref().map(|active| active.automatic);
        let result = operation(&mut state);
        let change = if epoch != binding_epoch()
            || grant != state.active.as_ref().map(|active| active.automatic)
        {
            view::record(state.active.as_ref(), result.as_ref().err().copied())
        } else {
            None
        };
        drop(state);
        if let Some(change) = change {
            view::publish(change);
        }
        result
    })
    .await
    .map_err(|_| Fault::Changed)?
}

impl Sessions {
    fn check_target(&self, replace_id: Option<&str>) -> Result<()> {
        if self.active.as_ref().map(|active| active.id.as_str()) != replace_id {
            return Err(Fault::Expired);
        }
        Ok(())
    }

    fn expire_pending(&mut self, now: Instant) {
        if self
            .pending
            .as_ref()
            .is_some_and(|p| p.session.expired(now))
        {
            self.pending = None;
        }
    }

    fn begin_poll(&mut self, id: &str) -> Result<(Session, oneshot::Receiver<()>)> {
        self.expire_pending(Instant::now());
        let pending = self
            .pending
            .as_mut()
            .filter(|p| p.session.id == id)
            .ok_or(Fault::Expired)?;
        if pending.poll.as_ref().is_some_and(|tx| !tx.is_closed()) {
            return Err(Fault::Busy);
        }
        let (tx, rx) = oneshot::channel();
        pending.poll = Some(tx);
        Ok((pending.session.clone(), rx))
    }

    fn commit_poll(&mut self, session: Session) -> Result<()> {
        if session.expired(Instant::now())
            || !self
                .pending
                .as_ref()
                .is_some_and(|p| p.session.id == session.id)
        {
            return Err(Fault::Expired);
        }
        self.pending = Some(Pending::new(session));
        Ok(())
    }

    fn cancel(&mut self, id: &str) {
        if self.pending.as_ref().is_some_and(|p| p.session.id == id) {
            self.pending = None;
        }
    }

    fn activate(&mut self, id: String, binding: &vault::Binding) -> Value {
        self.pending = None;
        bump_binding_epoch();
        self.active = Some(ActiveBinding {
            recipient: masked_owner(&binding.owner),
            automatic: binding.automatic,
            consent: Arc::new(()),
            id: id.clone(),
            identity: binding.identity(),
        });
        json!({"id":id,"automatic":binding.automatic,"recipient":masked_owner(&binding.owner)})
    }

    // A failed write may have left the vault at PENDING_WRITE. Retire the
    // old handle before the transaction publishes its next snapshot.
    fn finish_write(&mut self, result: Result<()>) -> Result<()> {
        if result.is_err() {
            *self = Self::default();
            bump_binding_epoch();
        }
        result
    }

    fn confirm(
        &mut self,
        id: String,
        save: impl FnOnce(&vault::Binding) -> Result<()>,
    ) -> Result<Value> {
        let s = self
            .pending
            .as_ref()
            .map(|p| &p.session)
            .filter(|s| s.id == id && !s.context.is_empty() && !s.expired(Instant::now()))
            .ok_or(Fault::Expired)?;
        let binding = vault::Binding::new(
            s.token.clone(),
            s.owner.clone(),
            s.bot.clone(),
            s.context.clone(),
            false,
        )?;
        self.finish_write(save(&binding))?;
        Ok(self.activate(id, &binding))
    }
}

fn masked_owner(owner: &str) -> String {
    let local = owner.split('@').next().unwrap_or_default();
    if local.len() >= 8 && local.is_ascii() {
        let tail = &local[local.len() - 4..];
        if tail
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
        {
            return format!("••••{tail}");
        }
    }
    use sha2::{Digest, Sha256};
    let hash = Sha256::digest(owner.as_bytes());
    format!("指纹 {:02X}{:02X}{:02X}", hash[0], hash[1], hash[2])
}
static START: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

impl Session {
    fn expired(&self, now: Instant) -> bool {
        self.until.is_some_and(|t| now >= t)
    }
}

impl Sessions {
    fn restore(&mut self) -> Result<Value> {
        *self = Self::default();
        bump_binding_epoch();
        let saved = vault::with_local(vault::Vault::load)?;
        let Some(binding) = saved else {
            return Ok(Value::Null);
        };
        let id = random()?;
        Ok(self.activate(id, &binding))
    }

    // Serialize handle validation and credential access with unlink and rebind.
    // Never retain the state lock while waiting on the network.
    fn with_binding<T>(
        &mut self,
        id: &str,
        operation: impl FnOnce(&vault::Vault, vault::Binding) -> Result<T>,
    ) -> Result<T> {
        let active = self
            .active
            .as_ref()
            .filter(|active| active.id == id)
            .ok_or(Fault::Changed)?;
        let loaded = vault::with_held(|store| {
            let binding = store.verified(&active.identity)?;
            Ok(operation(store, binding))
        });
        match loaded {
            Ok(result) => result,
            Err(_) => {
                *self = Self::default();
                bump_binding_epoch();
                Err(Fault::Changed)
            }
        }
    }
}
pub async fn start(replace_id: Option<String>) -> Result<Value> {
    let _guard = START.try_lock().map_err(|_| Fault::Busy)?;
    let replace_id = transaction(move |state| {
        state.check_target(replace_id.as_deref())?;
        if let Some(active) = &state.active {
            vault::with_held(|store| store.verified(&active.identity))?;
        } else if vault::with_local(vault::Vault::load)?.is_some() {
            return Err(Fault::Changed);
        }
        Ok(replace_id)
    })
    .await?;
    Session::start(replace_id).await
}

impl Session {
    async fn start(replace_id: Option<String>) -> Result<Value> {
        let id = random()?;
        let mut s = Self {
            id: id.clone(),
            until: Some(Instant::now() + Duration::from_secs(300)),
            ..Default::default()
        };
        let v = response(
            request("get_bot_qrcode?bot_type=3", false)?.json(&json!({"local_token_list":[]})),
        )
        .await?;
        s.qr = field(&v, "qrcode")?.into();
        let content = field(&v, "qrcode_img_content")?;
        let svg = qrcode::QrCode::new(content.as_bytes())
            .map_err(|_| Fault::Invalid)?
            .render::<qrcode::render::svg::Color>()
            .min_dimensions(240, 240)
            .build();
        transaction(move |state| {
            state.check_target(replace_id.as_deref())?;
            state.pending = Some(Pending::new(s));
            Ok(())
        })
        .await?;
        Ok(json!({"id":id,"image":format!("data:image/svg+xml;base64,{}",STANDARD.encode(svg))}))
    }

    fn scan_status(&mut self, reply: Result<Value>) -> Result<Value> {
        // A PIN submission must never be replayed after a lost response.
        let submitted_pin = std::mem::take(&mut self.pin);
        let status = if self.scanned { "scaned" } else { "wait" };
        match reply {
            Ok(value) => {
                self.failures = 0;
                self.bind(&value)
            }
            Err(Fault::PollTimeout) if !submitted_pin => Ok(json!({
                "stage":status, "noteCode":"retry", "note":"本次状态查询超时，正在继续等待微信确认，请勿重复扫码。"
            })),
            Err(Fault::Network) if !submitted_pin && self.failures < 3 => {
                self.failures += 1;
                Ok(
                    json!({"stage":status,"noteCode":"retry","note":"电脑与微信服务的连接暂时中断，正在重新查询扫码状态。"}),
                )
            }
            Err(e) => Err(e),
        }
    }

    fn bind(&mut self, v: &Value) -> Result<Value> {
        let status = field(v, "status")?;
        match status {
            "wait" => Ok(
                json!({"stage":"wait","noteCode":"retry","note":"微信服务尚未确认扫码。若手机已报错，请取消本次绑定，保留原有连接。"}),
            ),
            "scaned" => {
                self.scanned = true;
                Ok(json!({"stage":"scaned"}))
            }
            "need_verifycode" | "confirmed_but_need_verifycode" => {
                self.pin = true;
                Ok(json!({"stage":"pin"}))
            }
            "confirmed" => {
                if !matches!(
                    field(v, "baseurl")?,
                    "https://ilinkai.weixin.qq.com" | "https://ilinkai.weixin.qq.com/"
                ) {
                    return Err(Fault::UntrustedHost);
                }
                self.owner = field(v, "ilink_user_id")?.into();
                self.bot = field(v, "ilink_bot_id")?.into();
                self.token = field(v, "bot_token")?.into();
                self.qr.clear();
                self.challenge = format!("Obsyc-{}", &random()?[..12]);
                Ok(json!({"stage":"context","challenge":self.challenge}))
            }
            "expired" => Err(Fault::Expired),
            "verify_code_blocked" => Err(Fault::PinLocked),
            "binded_redirect" => Err(Fault::BoundElsewhere),
            "scaned_but_redirect" => Err(Fault::Redirect),
            _ => Err(Fault::UnknownStep),
        }
    }

    fn activation<'a>(&self, m: &'a Value) -> Result<&'a str> {
        if m.get("group_id").is_some_and(|g| g != "") {
            return Err(Fault::Group);
        }
        if m["message_type"] != 1 || m["from_user_id"] != self.owner || m["to_user_id"] != self.bot
        {
            return Err(Fault::WrongOwner);
        }
        let items = m["item_list"].as_array().ok_or(Fault::TextRequired)?;
        if self.challenge.is_empty()
            || items.len() != 1
            || items[0]["type"] != 1
            || items[0]["text_item"]["text"].as_str().map(str::trim)
                != Some(self.challenge.as_str())
        {
            return Err(Fault::Mismatch);
        }
        field(m, "context_token").map_err(|_| Fault::ContextRequired)
    }

    fn waiting(&self, note: Option<Fault>) -> Value {
        let (code, message) = match note {
            None => (None, ""),
            Some(Fault::PollTimeout) => (Some("retry"), "仍在等待微信消息，无需重新扫码。"),
            Some(Fault::Network) => (Some("retry"), "网络暂时中断，正在重试接收。"),
            Some(fault) => (Some("wrong_chat"), fault.hint()),
        };
        json!({"stage":"context","challenge":self.challenge,"noteCode":code,"note":message})
    }

    // getupdates may omit zero-valued ret, empty msgs and an unchanged cursor.
    // Only this read-only poll may resume after timeout. Never replay a PIN or send.
    fn receive(&mut self, reply: Result<Value>) -> Result<Value> {
        let batch = match reply {
            Ok(v) => v,
            Err(Fault::PollTimeout) => return Ok(self.waiting(Some(Fault::PollTimeout))),
            Err(Fault::Network) if self.failures < 3 => {
                self.failures += 1;
                return Ok(self.waiting(Some(Fault::Network)));
            }
            Err(e) => return Err(e),
        };
        self.failures = 0;
        let messages = match batch.get("msgs") {
            None | Some(Value::Null) => &[][..],
            Some(Value::Array(items)) => items.as_slice(),
            _ => return Err(Fault::MalformedBatch),
        };
        let mut note = None;
        for message in messages {
            match self.activation(message) {
                Ok(ctx) => {
                    self.context = ctx.into();
                    self.challenge.clear();
                    self.cursor.clear();
                    return Ok(json!({"stage":"verify"}));
                }
                Err(reason) => note = Some(reason),
            }
        }
        if let Ok(cursor) = field(&batch, "get_updates_buf") {
            self.cursor = cursor.into();
        }
        Ok(self.waiting(note))
    }
}

pub async fn poll(id: String, pin: Option<String>) -> Result<Value> {
    let (mut session, mut cancelled) = transaction(move |state| state.begin_poll(&id)).await?;
    let out = tokio::select! {
        biased;
        _ = &mut cancelled => return Err(Fault::Expired),
        result = session.poll(pin) => result?,
    };
    transaction(move |state| state.commit_poll(session)).await?;
    Ok(out)
}

impl Session {
    async fn poll(&mut self, pin: Option<String>) -> Result<Value> {
        if !self.context.is_empty() {
            return Err(Fault::AwaitConfirmation);
        }
        let out = if self.token.is_empty() {
            let mut req = request("get_qrcode_status", true)?.query(&[("qrcode", &self.qr)]);
            if self.pin {
                let code = pin
                    .filter(|p| {
                        (1..=12).contains(&p.len()) && p.bytes().all(|n| n.is_ascii_digit())
                    })
                    .ok_or(Fault::InvalidPin)?;
                req = req.query(&[("verify_code", code)]);
            }
            self.scan_status(response(req).await)?
        } else {
            let reply = response(
                request("getupdates", false)?
                    .bearer_auth(&self.token)
                    .json(&json!({"base_info":metadata(),"get_updates_buf":self.cursor})),
            )
            .await;
            self.receive(reply)?
        };
        Ok(out)
    }
}
pub async fn confirm(id: String) -> Result<Value> {
    transaction(move |state| {
        let replacing = state.active.as_ref().map(|active| active.identity);
        let result = state.confirm(id.clone(), |binding| {
            if let Some(identity) = replacing {
                return vault::with_held(|store| {
                    store.verified(&identity)?;
                    store.save(binding)
                });
            }
            vault::with_local(|store| {
                if store.load()?.is_some() {
                    return Err(Fault::Changed);
                }
                store.save(binding)
            })
        });
        // Only a candidate that expired before writing can leave the original binding intact.
        if result == Err(Fault::Expired) {
            state.cancel(&id);
            return Ok(json!({ "code": "candidate_expired" }));
        }
        result
    })
    .await
}

pub async fn clear(id: String) -> Result<()> {
    transaction(move |state| {
        state.cancel(&id);
        Ok(())
    })
    .await
}

pub async fn restore() -> Result<Value> {
    let _guard = START.try_lock().map_err(|_| Fault::Pairing)?;
    transaction(Sessions::restore).await
}

impl ActiveBinding {
    fn set_consent(&mut self, enabled: bool) {
        if self.automatic != enabled {
            self.consent = Arc::new(());
            self.automatic = enabled;
        }
    }

    fn permit(&self) -> Permit {
        Permit(Arc::downgrade(&self.consent))
    }

    fn automatic_target(&self) -> Option<crate::NotificationConfig> {
        self.automatic.then(|| crate::NotificationConfig {
            id: self.id.clone(),
            kind: "clawbotLive".into(),
            weixin: Some(self.permit()),
            ..Default::default()
        })
    }

    fn matches(&self, id: &str, permit: Option<&Permit>) -> bool {
        self.id == id && permit.is_none_or(|grant| *grant == self.permit())
    }
}

/// The ID correlates history. Only this adapter can attach the automatic grant.
pub fn automatic_recipient() -> Option<crate::NotificationConfig> {
    if option_env!("VITE_CLAWBOT_LAB") == Some("1") {
        return None;
    }
    STATE.lock().ok()?.active.as_ref()?.automatic_target()
}

pub async fn set_automatic(id: String, enabled: bool) -> Result<()> {
    transaction(move |state| {
        let write = state.with_binding(&id, |store, mut binding| {
            binding.automatic = enabled;
            Ok(store.save(&binding))
        })?;
        state.finish_write(write)?;
        state
            .active
            .as_mut()
            .ok_or(Fault::Changed)?
            .set_consent(enabled);
        Ok(())
    })
    .await
}

pub async fn unlink() -> Result<()> {
    transaction(|state| {
        *state = Sessions::default();
        bump_binding_epoch();
        vault::unlink()
    })
    .await
}

pub(super) fn too_long(mut text: impl Iterator<Item = char>) -> bool {
    text.nth(WEIXIN_REPLY_LIMIT).is_some()
}

impl Sessions {
    fn delivery_permit(&self, id: &str, permit: Option<Permit>, manual: bool) -> Result<Permit> {
        // Manual delivery is the desktop-only fixed sample. It never grants
        // permission to send arbitrary reports or reuse the ID as a permit.
        if manual {
            return self
                .active
                .as_ref()
                .filter(|a| a.id == id)
                .map(ActiveBinding::permit)
                .ok_or(Fault::Changed);
        }
        permit
            .filter(|grant| {
                self.active
                    .as_ref()
                    .is_some_and(|active| active.automatic && active.matches(id, Some(grant)))
            })
            .ok_or(Fault::ConsentExpired)
    }
}

async fn prepare(
    id: String,
    permit: Option<Permit>,
    text: String,
    manual: bool,
) -> Result<(reqwest::RequestBuilder, Permit)> {
    transaction(move |state| {
        let grant = state.delivery_permit(&id, permit, manual)?;
        let request = state.with_binding(&id, |_, binding| binding.text_request(&text, manual))?;
        Ok((request, grant))
    })
    .await
}

impl vault::Binding {
    fn text_request(&self, text: &str, manual: bool) -> Result<reqwest::RequestBuilder> {
        if !manual && !self.automatic {
            return Err(Fault::Disabled);
        }
        if too_long(text.chars()) {
            return Err(Fault::TooLong);
        }
        Ok(request("sendmessage", false)?
            .bearer_auth(&self.token)
            .json(&json!({
                "base_info": metadata(),
                "msg": {
                    "from_user_id": "", "to_user_id": self.owner, "client_id": random()?,
                    "message_type": 2, "message_state": 2, "context_token": self.context,
                    "item_list": [{"type": 1, "text_item": {"text": text}}]
                }
            })))
    }
}

#[derive(Debug, PartialEq)]
pub(super) enum SendOutcome {
    Candidate,
    Revoked,
    Rejected(i32),
    Unknown(String),
}

fn classify(reply: Result<Value>) -> SendOutcome {
    let value = match reply {
        Ok(value) => value,
        Err(Fault::PollTimeout) => return SendOutcome::Unknown("读取微信响应超时。".into()),
        Err(Fault::Network) => return SendOutcome::Unknown("读取微信响应时连接中断。".into()),
        Err(_) => return SendOutcome::Unknown("无法解析微信响应。".into()),
    };
    match check_response(&value) {
        Err(Fault::Revoked) => return SendOutcome::Revoked,
        // 实测 sendmessage 成功时只返回 {"message_id": ...}（没有 ret/errcode）
        Ok(())
            if value["ret"] == 0
                || value["errcode"] == 0
                || value["message_id"]
                    .as_str()
                    .is_some_and(|id| !id.trim().is_empty()) =>
        {
            return SendOutcome::Candidate
        }
        _ => (),
    }
    // Never expose server-supplied error text or arbitrary JSON to the UI.
    for key in ["errcode", "ret"] {
        if let Some(code) = value[key].as_i64().and_then(|n| i32::try_from(n).ok()) {
            if code != 0 {
                return SendOutcome::Rejected(code);
            }
        }
    }
    SendOutcome::Unknown("微信响应缺少有效的投递状态。".into())
}

async fn send(id: &str, req: reqwest::RequestBuilder, grant: Option<&Permit>) -> SendOutcome {
    let outcome = match req.send().await {
        Ok(r) if r.status().is_success() => classify(read_json(r).await),
        Ok(r) => SendOutcome::Unknown(format!("微信接口返回 HTTP {}。", r.status().as_u16())),
        Err(e) if e.is_timeout() => SendOutcome::Unknown("微信请求超时。".into()),
        Err(e) if e.is_connect() => SendOutcome::Unknown("无法连接微信服务。".into()),
        Err(_) => SendOutcome::Unknown("微信请求未完成。".into()),
    };
    if outcome == SendOutcome::Revoked {
        suspend_active(id, grant).await;
    }
    outcome
}

/// 服务端判定会话失效时，与自动通知发送路径一致地暂停本地绑定。
async fn suspend_active(id: &str, grant: Option<&Permit>) {
    let grant = grant.cloned();
    let id = id.to_owned();
    let suspended = transaction(move |state| {
        if let Some(active) = state
            .active
            .as_ref()
            .filter(|active| active.matches(&id, grant.as_ref()))
        {
            let identity = active.identity;
            *state = Sessions::default();
            bump_binding_epoch();
            vault::with_held(|store| {
                store.verified(&identity)?;
                store.suspend()
            })?;
            return Err(Fault::Revoked);
        }
        Ok(())
    })
    .await;
    if suspended.is_err() && suspended != Err(Fault::Revoked) {
        log::warn!("微信会话已失效，无法保存暂停状态，请解除本地绑定");
    }
}

/// 微信 ClawBot 指令通道：当前绑定凭据（正在绑定/验证时暂不轮询）。
async fn active_bot() -> std::result::Result<Option<(String, String, String, String)>, String> {
    transaction(|state| {
        state.expire_pending(Instant::now());
        if state.pending.is_some() {
            return Ok(None);
        }
        let Some(active) = state.active.as_ref() else {
            return Ok(None);
        };
        let identity = active.identity;
        let id = active.id.clone();
        let binding = match vault::with_held(|store| store.verified(&identity)) {
            Ok(binding) => binding,
            Err(_) => {
                // 与 with_binding 一致：凭据已失效时清空活动绑定和挂起验证。
                *state = Sessions::default();
                bump_binding_epoch();
                return Err(Fault::Changed);
            }
        };
        Ok(Some((id, binding.token, binding.owner, binding.bot)))
    })
    .await
    .map_err(|e| e.to_string())
}

pub struct CommandMessage {
    /// Stable message-level identity for duplicate replay suppression. Empty
    /// when the service omits one; never fall back to the session-level token.
    pub id: String,
    pub text: String,
    pub context_token: String,
    /// Optional server-side creation timestamp in Unix milliseconds for freshness filtering.
    pub timestamp_ms: Option<i64>,
}

pub struct CommandUpdate {
    pub messages: Vec<CommandMessage>,
    pub cursor: String,
    /// 接收这批消息时活动绑定的 ID；回复前用它确认绑定没有换过人。
    pub binding_id: String,
}

fn expected_binding_matches(expected: Option<&str>, actual: &str) -> bool {
    expected.is_none_or(|expected| expected == actual)
}

/// 长轮询微信 getupdates，返回绑定用户的私聊文本消息。没有绑定/正在重新绑定时返回 None。
/// `expected_binding` is the binding that owns `cursor`; checking it in the same
/// credential transaction prevents sending A's cursor with B's token after a
/// rebind during backoff.
pub async fn poll_commands(
    cursor: &str,
    expected_binding: Option<&str>,
) -> std::result::Result<Option<CommandUpdate>, String> {
    let Some((binding_id, token, owner, bot)) = active_bot().await? else {
        return Ok(None);
    };
    if !expected_binding_matches(expected_binding, &binding_id) {
        return Err(Fault::Changed.to_string());
    }
    let reply = response(
        request("getupdates", false)
            .map_err(|e| e.to_string())?
            .bearer_auth(&token)
            .json(&json!({"base_info": metadata(), "get_updates_buf": cursor})),
    )
    .await;
    let batch = match reply {
        Ok(value) => value,
        Err(Fault::PollTimeout) => {
            return Ok(Some(CommandUpdate {
                messages: Vec::new(),
                cursor: cursor.to_string(),
                binding_id,
            }))
        }
        Err(Fault::Revoked) => {
            suspend_active(&binding_id, None).await;
            return Err(Fault::Revoked.to_string());
        }
        Err(error) => return Err(error.to_string()),
    };
    let messages = command_messages(&batch, &owner, &bot);
    let next_cursor = next_cursor(cursor, &batch);
    Ok(Some(CommandUpdate {
        messages,
        cursor: next_cursor,
        binding_id,
    }))
}

/// 空游标可能是服务端未推进，不能覆盖本地已有游标，否则会重放历史消息。
fn next_cursor(current: &str, batch: &Value) -> String {
    batch["get_updates_buf"]
        .as_str()
        .filter(|cursor| !cursor.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| current.to_string())
}

fn message_id(message: &Value) -> String {
    for key in ["message_id", "msg_id", "client_id"] {
        let Some(value) = message.get(key) else {
            continue;
        };
        if let Some(id) = value.as_str() {
            if !id.trim().is_empty() {
                return id.to_string();
            }
        } else if let Some(id) = value.as_i64() {
            return id.to_string();
        } else if let Some(id) = value.as_u64() {
            return id.to_string();
        }
    }
    String::new()
}

fn message_timestamp_ms(message: &Value) -> Option<i64> {
    for key in [
        "create_time_ms",
        "create_time",
        "timestamp",
        "send_time_ms",
        "send_time",
    ] {
        let Some(value) = message.get(key) else {
            continue;
        };
        let raw = value
            .as_i64()
            .or_else(|| value.as_u64().and_then(|v| i64::try_from(v).ok()))
            .or_else(|| value.as_str()?.trim().parse::<i64>().ok());
        let Some(raw) = raw else {
            continue;
        };
        if raw >= 1_000_000_000_000 {
            return Some(raw);
        }
        if raw >= 1_000_000_000 {
            return raw.checked_mul(1_000);
        }
    }
    None
}

fn command_messages(batch: &Value, owner: &str, bot: &str) -> Vec<CommandMessage> {
    let mut messages = Vec::new();
    if let Some(items) = batch["msgs"].as_array() {
        for message in items {
            if message.get("group_id").is_some_and(|g| g != "") {
                continue;
            }
            if message["message_type"] != 1 {
                continue;
            }
            if message["from_user_id"].as_str() != Some(owner)
                || message["to_user_id"].as_str() != Some(bot)
            {
                continue;
            }
            let Some(context_token) = message["context_token"]
                .as_str()
                .filter(|token| !token.is_empty())
            else {
                continue;
            };
            let mut parts = Vec::new();
            if let Some(list) = message["item_list"].as_array() {
                for item in list {
                    if item["type"] == 1 {
                        if let Some(text) = item["text_item"]["text"].as_str() {
                            parts.push(text);
                        }
                    }
                }
            }
            if parts.is_empty() {
                continue;
            }
            let id = message_id(message);
            let timestamp_ms = message_timestamp_ms(message);
            messages.push(CommandMessage {
                id,
                text: parts.join("\n"),
                context_token: context_token.to_string(),
                timestamp_ms,
            });
        }
    }
    messages
}

/// Snapshot the transient poll guard and persistent cursor owner under one lock.
pub fn cursor_binding() -> Option<(String, String)> {
    let state = STATE.lock().ok()?;
    let active = state.active.as_ref()?;
    Some((active.id.clone(), format!("{:02x?}", active.identity)))
}

/// 当前活动绑定的 opaque ID（仅用于变更检测，不暴露给 UI）。
pub fn active_binding_id() -> Option<String> {
    STATE
        .lock()
        .ok()
        .and_then(|state| state.active.as_ref().map(|active| active.id.clone()))
}

/// 当前活动绑定是否仍是这个 ID（异步指令/统计回复前用于拒绝换绑后的旧请求）。
pub fn binding_valid(binding_id: &str) -> bool {
    STATE.lock().ok().is_some_and(|mut state| {
        state.expire_pending(Instant::now());
        state.pending.is_none()
            && state
                .active
                .as_ref()
                .is_some_and(|active| active.id == binding_id)
    })
}

/// 回复一条微信私聊消息（使用该消息的 context_token，且仅当绑定的仍是接收时那个）。
pub async fn reply_command(
    binding_id: &str,
    context_token: &str,
    text: &str,
) -> std::result::Result<(), String> {
    let allowed = || true;
    reply_command_checked(binding_id, context_token, text, &allowed).await
}

/// Chunked reply with a per-chunk authorization/binding check. The check is
/// evaluated before each segment so a disabled switch, rebind or config
/// revision change stops the unsent remainder.
pub async fn reply_command_checked(
    binding_id: &str,
    context_token: &str,
    text: &str,
    allowed: &(dyn Fn() -> bool + Send + Sync),
) -> std::result::Result<(), String> {
    if context_token.is_empty() {
        return Err("微信消息缺少会话上下文".into());
    }
    let Some((id, token, owner, _bot)) = active_bot().await? else {
        return Err("微信未绑定".into());
    };
    if id != binding_id {
        return Err("微信绑定已变更".into());
    }
    let chunks = reply_chunks(text);
    let total = chunks.len();
    for (index, chunk) in chunks.iter().enumerate() {
        if !binding_valid(binding_id) {
            return Err(if total > 1 {
                format!("微信绑定已变更（已接受 {index}/{total} 段）")
            } else {
                "微信绑定已变更".into()
            });
        }
        if !allowed() {
            return Err(if total > 1 {
                format!("Bot 指令授权已变更（已接受 {index}/{total} 段）")
            } else {
                "Bot 指令授权已变更".into()
            });
        }
        let req = request("sendmessage", false)
            .map_err(|e| e.to_string())?
            .bearer_auth(&token)
            .json(&json!({
                "base_info": metadata(),
                "msg": {
                    "from_user_id": "", "to_user_id": owner,
                    "client_id": random().map_err(|e| e.to_string())?,
                    "message_type": 2, "message_state": 2,
                    "context_token": context_token,
                    "item_list": [{"type": 1, "text_item": {"text": chunk}}]
                }
            }));
        match send(&id, req, None).await {
            SendOutcome::Candidate => {}
            SendOutcome::Revoked => return Err("微信会话已失效".into()),
            SendOutcome::Rejected(code) => {
                return Err(if total > 1 {
                    format!("微信拒绝（{code}），已接受 {index}/{total} 段")
                } else {
                    format!("微信拒绝（{code}）")
                });
            }
            SendOutcome::Unknown(message) => {
                return Err(if total > 1 {
                    format!("{message}（已接受 {index}/{total} 段）")
                } else {
                    message
                });
            }
        }
    }
    Ok(())
}

const WEIXIN_REPLY_LIMIT: usize = 1800;

/// 长回复按行边界分段，避免静默截断；每段使用同一 context_token 顺序发送。
fn reply_chunks(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    if chars.len() <= WEIXIN_REPLY_LIMIT {
        return vec![text.to_string()];
    }
    let mut chunks = Vec::new();
    let mut start = 0;
    while start < chars.len() {
        let mut end = (start + WEIXIN_REPLY_LIMIT).min(chars.len());
        if end < chars.len() {
            if let Some(pos) = chars[start..end].iter().rposition(|&c| c == '\n') {
                if pos > WEIXIN_REPLY_LIMIT / 2 {
                    end = start + pos + 1;
                }
            }
        }
        chunks.push(chars[start..end].iter().collect());
        start = end;
    }
    chunks
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binding_requires_valid_host_and_all_identifiers() {
        let mut s = Session::default();
        let good = json!({"status":"confirmed","baseurl":ROOT,"ilink_user_id":"owner","ilink_bot_id":"bot","bot_token":"fixture"});
        for key in ["ilink_user_id", "ilink_bot_id", "bot_token", "baseurl"] {
            let mut bad = good.clone();
            bad.as_object_mut().unwrap().remove(key);
            assert!(s.bind(&bad).is_err());
        }
        for host in [
            "https://ilinkai.weixin.qq.com.invalid",
            "http://ilinkai.weixin.qq.com",
            "https://ilinkai.weixin.qq.com:444",
        ] {
            let mut bad = good.clone();
            bad["baseurl"] = json!(host);
            assert!(s.bind(&bad).is_err());
        }
        let out = s.bind(&good).unwrap();
        assert_eq!(out["stage"], "context");
        assert!(!out.to_string().contains("fixture"));
        assert!(s.context.is_empty());
    }

    #[test]
    fn only_matching_challenge_can_prepare_confirmation() {
        let s = Session {
            owner: "owner".into(),
            bot: "bot".into(),
            challenge: "code".into(),
            ..Default::default()
        };
        let good = json!({"from_user_id":"owner","to_user_id":"bot","message_type":1,"context_token":"fixture",
            "item_list":[{"type":1,"text_item":{"text":"code"}}]});
        assert_eq!(s.activation(&good), Ok("fixture"));
        for key in [
            "from_user_id",
            "to_user_id",
            "message_type",
            "context_token",
            "item_list",
        ] {
            let mut bad = good.clone();
            bad.as_object_mut().unwrap().remove(key);
            assert!(s.activation(&bad).is_err());
        }
        for key in ["group_id", "from_user_id", "to_user_id"] {
            let mut bad = good.clone();
            bad[key] = json!("other");
            assert!(s.activation(&bad).is_err());
        }
        let mut bad = good;
        bad["item_list"][0]["text_item"]["text"] = json!("wrong");
        assert!(s.activation(&bad).is_err());
    }

    #[test]
    fn scan_queries_survive_timeouts_without_replaying_a_pin() {
        let mut session = Session::default();
        assert_eq!(
            session.scan_status(Err(Fault::PollTimeout)).unwrap()["stage"],
            "wait"
        );
        for _ in 0..3 {
            assert_eq!(
                session.scan_status(Err(Fault::Network)).unwrap()["stage"],
                "wait"
            );
        }
        assert_eq!(
            session.scan_status(Err(Fault::Network)),
            Err(Fault::Network)
        );
        session.scan_status(Ok(json!({"status":"scaned"}))).unwrap();
        assert_eq!(
            session.scan_status(Err(Fault::PollTimeout)).unwrap()["stage"],
            "scaned"
        );
        assert_eq!(
            session.scan_status(Err(Fault::Network)).unwrap()["stage"],
            "scaned"
        );
        assert_eq!(
            session.scan_status(Err(Fault::Revoked)),
            Err(Fault::Revoked)
        );
        for error in [Fault::Network, Fault::PollTimeout] {
            session
                .scan_status(Ok(json!({"status":"need_verifycode"})))
                .unwrap();
            assert_eq!(session.scan_status(Err(error)), Err(error));
        }
    }

    #[test]
    fn empty_polls_keep_cursor_and_a_reply_needs_no_new_cursor() {
        let mut s = Session {
            owner: "owner".into(),
            bot: "bot".into(),
            challenge: "code".into(),
            cursor: "old".into(),
            ..Default::default()
        };
        for batch in [
            json!({}),
            json!({"ret":0,"msgs":[],"get_updates_buf":""}),
            json!({"msgs":null}),
        ] {
            assert_eq!(s.receive(Ok(batch)).unwrap()["stage"], "context");
            assert_eq!(s.cursor, "old");
        }
        assert_eq!(
            s.receive(Err(Fault::PollTimeout)).unwrap()["stage"],
            "context"
        );
        let msg = json!({"from_user_id":"owner","to_user_id":"bot","message_type":1,"context_token":"fixture",
            "item_list":[{"type":1,"text_item":{"text":" code\n"}}]});
        let out = s.receive(Ok(json!({"msgs":[{},msg]}))).unwrap();
        assert_eq!(out, json!({"stage":"verify"}));
        assert_eq!(s.context, "fixture");
        assert!(s.cursor.is_empty() && s.challenge.is_empty());
    }

    #[test]
    fn only_transient_receive_errors_retry_and_never_confirm() {
        let mut s = Session::default();
        for _ in 0..3 {
            assert!(s.receive(Err(Fault::Network)).is_ok());
        }
        assert!(s.receive(Err(Fault::Network)).is_err());
        for bad in [
            json!({"ret":-14}),
            json!({"ret":0,"errcode":42}),
            json!({"ret":"0"}),
            json!([]),
        ] {
            assert!(check_response(&bad).is_err());
        }
        let out = s
            .receive(Ok(
                json!({"msgs":[{"group_id":"group"}],"get_updates_buf":"next"}),
            ))
            .unwrap();
        assert_eq!(s.cursor, "next");
        assert_eq!(out["noteCode"], "wrong_chat");
        for fault in [Fault::PollTimeout, Fault::Network] {
            assert_eq!(s.receive(Err(fault)).unwrap()["noteCode"], "retry");
        }
        assert!(s.receive(Ok(json!({}))).unwrap()["noteCode"].is_null());
        assert!(s.context.is_empty());
    }

    #[test]
    fn unsupported_transitions_stop_without_forwarding() {
        let mut s = Session::default();
        for status in [
            "expired",
            "verify_code_blocked",
            "binded_redirect",
            "scaned_but_redirect",
            "unknown",
        ] {
            assert!(s.bind(&json!({"status":status})).is_err());
        }
        for status in ["need_verifycode", "confirmed_but_need_verifycode"] {
            assert_eq!(s.bind(&json!({"status":status})).unwrap()["stage"], "pin");
        }
        assert!(matches!(
            Sessions::default().with_binding("no-session", |_, _| Ok(())),
            Err(Fault::Changed)
        ));
    }

    #[test]
    fn only_explicit_expiry_suspends_delivery() {
        let reply = |v: Value| classify(Ok(v));
        assert_eq!(reply(json!({"ret": -14})), SendOutcome::Revoked);
        assert_eq!(
            reply(json!({"ret": 0, "errcode": -14})),
            SendOutcome::Revoked
        );
        assert_eq!(reply(json!({"ret": 0})), SendOutcome::Candidate);
        assert_eq!(
            reply(json!({"ret": -1, "errcode": 42, "errmsg":"private"})),
            SendOutcome::Rejected(42)
        );
        assert_eq!(reply(json!({"ret": -3})), SendOutcome::Rejected(-3));
        for v in [json!({}), json!({"ret":0,"errcode":"private"})] {
            assert!(
                matches!(reply(v), SendOutcome::Unknown(detail) if !detail.contains("private"))
            );
        }
        assert!(matches!(
            classify(Err(Fault::Network)),
            SendOutcome::Unknown(_)
        ));
    }

    #[test]
    fn disabled_binding_rejects_reports_and_only_allows_manual_samples() {
        let binding = vault::Binding::new(
            "fixture".into(),
            "owner".into(),
            "bot".into(),
            "context".into(),
            false,
        )
        .unwrap();
        assert!(matches!(
            binding.text_request("report", false),
            Err(Fault::Disabled)
        ));
        assert!(binding.text_request(&"字".repeat(1801), true).is_err());
        let req = binding
            .text_request("sample", true)
            .unwrap()
            .build()
            .unwrap();
        let body: Value = serde_json::from_slice(req.body().unwrap().as_bytes().unwrap()).unwrap();
        assert_eq!(body["msg"]["to_user_id"], "owner");
        assert_eq!(body["msg"]["context_token"], "context");
    }

    #[test]
    fn all_endpoints_use_bot_and_identify_obsyc() {
        for (path, get) in [
            ("get_bot_qrcode?bot_type=3", false),
            ("get_qrcode_status", true),
            ("getupdates", false),
            ("sendmessage", false),
        ] {
            let req = request(path, get);
            let req = req.unwrap().build().unwrap();
            assert_eq!(req.headers()["ilink-app-id"], "bot");
            assert_eq!(req.headers()["ilink-app-clientversion"], "196608");
            assert!(!req.headers().contains_key("authorization"));
        }
        assert!(metadata()["bot_agent"]
            .as_str()
            .unwrap()
            .starts_with("Obsyc/"));
    }

    #[test]
    fn polling_has_no_bearer_or_post_headers() {
        let get = request("get_qrcode_status", true).unwrap().build().unwrap();
        assert_eq!(get.url().host_str(), Some("ilinkai.weixin.qq.com"));
        for key in ["authorization", "authorizationtype", "x-wechat-uin"] {
            assert!(!get.headers().contains_key(key));
        }
        assert_eq!(get.headers()["ilink-app-id"], APP_ID);
        assert_ne!(metadata()["bot_agent"], "OpenClaw");
    }

    #[test]
    fn automatic_delivery_requires_the_current_consent_even_for_the_same_binding() {
        let binding = ActiveBinding {
            consent: Arc::new(()),
            automatic: true,
            id: "receipt:has:colons".into(),
            recipient: String::new(),
            identity: [0; 32],
        };
        let mut state = Sessions {
            active: Some(binding),
            pending: None,
        };
        let original = state.active.as_ref().unwrap().automatic_target().unwrap();
        let id = &original.id;
        let permit = state
            .delivery_permit(id, original.weixin.clone(), false)
            .unwrap();
        state.active.as_mut().unwrap().set_consent(true);
        assert!(permit.current());
        assert_eq!(
            Some(original.clone()),
            state.active.as_ref().unwrap().automatic_target()
        );
        for forged_id in [id.clone(), format!("{id}:0"), format!("{id}:2")] {
            let forged: crate::NotificationConfig = serde_json::from_value(json!({
                "type":"clawbotLive", "id":forged_id, "weixin":true, "permit":"0"
            }))
            .unwrap();
            assert_eq!(
                state.delivery_permit(&forged.id, forged.weixin, false),
                Err(Fault::ConsentExpired)
            );
        }
        state.active.as_mut().unwrap().set_consent(false);
        assert!(state.active.as_ref().unwrap().automatic_target().is_none());
        assert!(!permit.current());
        let sample = state.delivery_permit(id, None, true).unwrap();
        state.active.as_mut().unwrap().set_consent(true);
        assert!(!sample.current());
        assert_eq!(
            state.delivery_permit(id, original.weixin.clone(), false),
            Err(Fault::ConsentExpired)
        );
        let resumed = state.active.as_ref().unwrap();
        assert!(!resumed.matches(id, Some(&permit)));
        let new = resumed.automatic_target().unwrap();
        assert_eq!(new.id, original.id);
        assert_ne!(new, original);
        let live = state.delivery_permit(id, new.weixin, false).unwrap();
        assert!(resumed.matches(id, Some(&live)));
        drop(state.active.take());
        assert!(!live.current());
        assert_eq!(state.delivery_permit(id, None, true), Err(Fault::Changed));
    }

    #[test]
    fn replacing_requires_the_current_handle_and_explicit_confirmation() {
        let mut state = Sessions {
            active: Some(ActiveBinding {
                consent: Arc::new(()),
                automatic: false,
                id: "old".into(),
                recipient: String::new(),
                identity: [0; 32],
            }),
            pending: None,
        };
        assert!(state.check_target(None).is_err());
        assert!(state.check_target(Some("other")).is_err());
        state.check_target(Some("old")).unwrap();
        let next = Session {
            id: "new".into(),
            token: "fixture".into(),
            owner: "testuser1234@im.wechat".into(),
            bot: "bot".into(),
            context: "context".into(),
            ..Default::default()
        };
        state.pending = Some(Pending::new(next.clone()));
        state.cancel("new");
        assert!(state.confirm("new".into(), |_| panic!()).is_err());
        state.check_target(Some("old")).unwrap();
        state.pending = Some(Pending::new(next.clone()));
        state.cancel("stale");
        let before = binding_epoch();
        assert_eq!(
            state.confirm("new".into(), |_| Err(Fault::Storage)),
            Err(Fault::Storage)
        );
        assert!(state.active.is_none() && state.pending.is_none());
        assert_ne!(binding_epoch(), before);
        state.pending = Some(Pending::new(next));
        let result = state.confirm("new".into(), |_| Ok(())).unwrap();
        assert_eq!(
            result,
            json!({"id":"new","automatic":false,"recipient":"••••1234"})
        );
        assert!(state.pending.is_none());
        assert!(state.check_target(Some("old")).is_err());
        assert!(masked_owner("short@im.wechat").starts_with("指纹 "));
    }

    #[test]
    fn cursor_binding_must_match_the_current_credential_binding() {
        assert!(expected_binding_matches(None, "a"));
        assert!(expected_binding_matches(Some("a"), "a"));
        assert!(!expected_binding_matches(Some("a"), "b"));
    }

    #[tokio::test(start_paused = true)]
    async fn expired_pending_does_not_block_command_polling() {
        let deadline = tokio::time::Instant::now().into_std() + Duration::from_secs(300);
        for offset in [Duration::ZERO, Duration::from_nanos(1)] {
            let mut state = Sessions {
                pending: Some(Pending::new(Session {
                    id: "old".into(),
                    until: Some(deadline),
                    ..Default::default()
                })),
                ..Default::default()
            };
            state.expire_pending(deadline - Duration::from_nanos(1));
            assert!(state.pending.is_some());
            state.expire_pending(deadline + offset);
            assert!(state.pending.is_none());
        }
    }

    #[test]
    fn cancelling_poll_releases_wait_and_rejects_late_results() {
        let mut state = Sessions::default();
        let start = |id: &str| {
            Pending::new(Session {
                id: id.into(),
                ..Session::default()
            })
        };
        state.pending = Some(start("old"));
        let (old, mut cancel) = state.begin_poll("old").unwrap();
        assert!(state.begin_poll("old").is_err());
        state.cancel("other");
        assert!(matches!(
            cancel.try_recv(),
            Err(oneshot::error::TryRecvError::Empty)
        ));
        state.cancel("old");
        assert!(matches!(
            cancel.try_recv(),
            Err(oneshot::error::TryRecvError::Closed)
        ));
        state.pending = Some(start("new"));
        let (new, _cancel) = state.begin_poll("new").unwrap();
        assert!(state.commit_poll(old).is_err());
        state.commit_poll(new).unwrap();
        assert!(state.begin_poll("new").is_ok());
    }

    #[test]
    fn command_polling_keeps_cursor_and_filters_messages() {
        assert_eq!(
            next_cursor("old", &json!({"get_updates_buf": "new"})),
            "new"
        );
        assert_eq!(next_cursor("old", &json!({"get_updates_buf": ""})), "old");
        assert_eq!(next_cursor("old", &json!({})), "old");

        let batch = json!({
            "msgs": [
                {"message_type": 1, "from_user_id": "owner", "to_user_id": "bot",
                 "context_token": "ctx", "item_list": [{"type": 1, "text_item": {"text": "/menu"}}]},
                {"message_type": 1, "group_id": "g", "from_user_id": "owner", "to_user_id": "bot",
                 "context_token": "group", "item_list": [{"type": 1, "text_item": {"text": "group"}}]},
                {"message_type": 1, "from_user_id": "other", "to_user_id": "bot",
                 "context_token": "other", "item_list": [{"type": 1, "text_item": {"text": "other"}}]},
                {"message_type": 1, "from_user_id": "owner", "to_user_id": "bot",
                 "context_token": "", "item_list": [{"type": 1, "text_item": {"text": "no ctx"}}]},
                {"message_type": 2, "from_user_id": "owner", "to_user_id": "bot",
                 "context_token": "image", "item_list": []}
            ]
        });
        let messages = command_messages(&batch, "owner", "bot");
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].text, "/menu");
        assert_eq!(messages[0].context_token, "ctx");
        assert_eq!(messages[0].id, "");

        let with_id = json!({
            "msgs": [{"message_id": "m-1", "message_type": 1, "from_user_id": "owner",
                "to_user_id": "bot", "context_token": "ctx",
                "item_list": [{"type": 1, "text_item": {"text": "/menu"}}]}]
        });
        assert_eq!(command_messages(&with_id, "owner", "bot")[0].id, "m-1");

        let fallback_fields = json!({
            "msgs": [
                {"message_id": "", "msg_id": "m-2", "create_time": 1_735_000_000, "message_type": 1, "from_user_id": "owner",
                 "to_user_id": "bot", "context_token": "ctx",
                 "item_list": [{"type": 1, "text_item": {"text": "/menu"}}]},
                {"message_id": 12345, "create_time_ms": 1_735_000_000_500i64, "message_type": 1, "from_user_id": "owner",
                 "to_user_id": "bot", "context_token": "ctx",
                 "item_list": [{"type": 1, "text_item": {"text": "/menu"}}]}
            ]
        });
        let parsed = command_messages(&fallback_fields, "owner", "bot");
        assert_eq!(parsed[0].id, "m-2");
        assert_eq!(parsed[0].timestamp_ms, Some(1_735_000_000_000));
        assert_eq!(parsed[1].id, "12345");
        assert_eq!(parsed[1].timestamp_ms, Some(1_735_000_000_500));
    }

    #[test]
    fn reply_text_is_split_without_silent_truncation() {
        let text = "a".repeat(WEIXIN_REPLY_LIMIT + 5);
        let chunks = reply_chunks(&text);
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks.concat(), text);
        assert_eq!(reply_chunks("short"), vec!["short".to_string()]);

        let lines = (0..300)
            .map(|i| format!("line-{i:03}"))
            .collect::<Vec<_>>()
            .join("\n");
        let chunks = reply_chunks(&lines);
        assert!(chunks.len() > 1);
        assert_eq!(chunks.concat(), lines);
        assert!(chunks
            .iter()
            .all(|chunk| chunk.chars().count() <= WEIXIN_REPLY_LIMIT));
    }

    #[test]
    fn successful_send_with_only_message_id_is_accepted() {
        assert_eq!(
            classify(Ok(json!({"message_id": "m"}))),
            SendOutcome::Candidate
        );
        assert!(matches!(
            classify(Ok(json!({"message_id": ""}))),
            SendOutcome::Unknown(_)
        ));
    }
}

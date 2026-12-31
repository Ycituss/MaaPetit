//! Notification delivery, channel configuration and QQ binding.

//! 外部通知发送（移植自 OBSYC 外部通知设置的发送层设计）
//!
//! 每个渠道实现同一个 `send` 入口，分发命令并发逐渠道发送、隔离失败：
//! 单个渠道出错不影响其他渠道，结果逐条按配置顺序返回前端。
//! 各渠道的地址 / 令牌常内嵌密钥，错误信息一律不带 URL，
//! 也不回显请求头与请求体内容。
//!
//! 批次、QQ 渠道和单请求使用单调时钟的绝对截止。协调器在所有任务退出后汇总投递进度。
//!
//! QQ 渠道走腾讯官方为 OpenClaw 生态提供的「扫码绑定个人机器人」通道（见 qq_bot 一节）：
//! 普通开放平台机器人的主动推送已于 2025-04-21 下线，但扫码绑定的个人机器人对绑定者
//! （须先加为 QQ 好友）主动私聊是该通道的设计能力，AUTO-MAS 的同名渠道即按此实现。

pub mod desktop;
mod bark;
mod executor;
mod qq;
mod qq_binding;
mod qq_protocol;
mod serverchan_max;
mod submission;
mod telegram;
mod webhook;
pub use qq::{
    next_qq_msg_seq, qq_bot_access_token, qq_bot_invalidate_token, qq_bot_markdown_chunks,
    qq_bot_text_chunks,
};
pub use webhook::{send_queue_webhook_get, QueueWebhookError};
use executor::deliver_batch;
use submission::{Deadline, DeliveryProgress};

pub mod weixin;
pub mod qq_command_api;

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

/// 单次 HTTP 请求超时（秒）：约束每一次 HTTP 请求，而非整个渠道的累计耗时
const CHANNEL_TIMEOUT_SECS: u64 = 15;
/// 批量发送总超时（秒）：到期后未完成的渠道任务被统一取消，不会后台继续发送
const TOTAL_TIMEOUT_SECS: u64 = 60;
/// QQ 分段发送的渠道内部截止（秒）：须小于批量总超时，超限的分段直接放弃
const QQ_SEND_DEADLINE_SECS: u64 = 45;
/// 单次批量投递的渠道上限（与 64 个持久化渠道 + 系统通知 + 微信运行时渠道对齐）
pub const MAX_BATCH_CHANNELS: usize = 66;
/// 单次通知标题字节上限（4 KiB）
pub const MAX_TITLE_BYTES: usize = 4 * 1024;
/// 单次通知正文字节上限（512 KiB，对应 16 段 × 32 KiB）
pub const MAX_CONTENT_BYTES: usize = 512 * 1024;
/// 单条消息在单一渠道内允许的最大分段发送次数
pub const MAX_SEGMENTS_PER_MESSAGE: usize = 16;
/// 绑定轮询失败日志的最小间隔（秒）：轮询每 2.5 秒一次，持续失败时只保留首条与
/// 周期性摘要，避免刷屏；恢复或重新发起绑定会重置，保证后续失败仍可诊断。
const QQ_BIND_POLL_ERROR_LOG_INTERVAL: Duration = Duration::from_secs(30);
/// 错误链遍历上限：避免异常 source 链成环时阻塞（标准错误链通常只有几层）。
const ERROR_SOURCE_CHAIN_LIMIT: usize = 16;

/// 网络诊断日志里的操作白名单。只记录固定枚举，不把 URL、会话 id 等运行期数据带进日志。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NotificationOperation {
    QqBindStart,
    QqBindPoll,
    QqToken,
    QqSend,
    CustomWebhook,
    QueueWebhook,
    ServerChanMax,
    Telegram,
    Bark,
}

impl NotificationOperation {
    fn as_str(self) -> &'static str {
        match self {
            Self::QqBindStart => "qq_bind_start",
            Self::QqBindPoll => "qq_bind_poll",
            Self::QqToken => "qq_token",
            Self::QqSend => "qq_send",
            Self::CustomWebhook => "custom_webhook",
            Self::QueueWebhook => "queue_webhook",
            Self::Telegram => "telegram",
            Self::Bark => "bark",
            Self::ServerChanMax => "serverchan_max",
        }
    }
}

/// 请求所处阶段：用于区分「连接都没建立」与「已收到响应但读取失败」。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RequestStage {
    ClientBuild,
    RequestSend,
    ResponseRead,
}

impl RequestStage {
    fn as_str(self) -> &'static str {
        match self {
            Self::ClientBuild => "client_build",
            Self::RequestSend => "request_send",
            Self::ResponseRead => "response_read",
        }
    }
}

/// 从 reqwest 错误中提取的结构化诊断信息。
///
/// 安全约束：不保存 / 输出 `reqwest::Error` 的 Debug、Display 或完整 source 链。
/// 只保留固定枚举与布尔标记；io 错误仅取 `ErrorKind`（固定枚举）和数字 errno。
/// `request_send` 阶段可能包含 DNS、TCP、TLS、代理等任何一种失败，因此不能仅凭
/// `is_connect` 推断为证书问题；本结构刻意不提供该结论。
#[derive(Debug, Clone)]
struct NetworkDiagnostic {
    operation: NotificationOperation,
    stage: RequestStage,
    is_timeout: bool,
    is_connect: bool,
    is_request: bool,
    io_kind: Option<String>,
    os_error: Option<i32>,
    http_status: Option<u16>,
}

impl NetworkDiagnostic {
    fn from_reqwest(
        operation: NotificationOperation,
        stage: RequestStage,
        error: &reqwest::Error,
        http_status: Option<u16>,
    ) -> Self {
        let (io_kind, os_error) = io_error_fields(error);
        Self {
            operation,
            stage,
            is_timeout: error.is_timeout(),
            is_connect: error.is_connect(),
            is_request: error.is_request(),
            io_kind,
            os_error,
            http_status,
        }
    }

    /// 面向用户的提示：可操作、不泄露底层文本，也不把连接失败推断成 TLS/证书错误。
    fn user_message(&self) -> &'static str {
        if self.is_timeout {
            return "请求超时，请检查网络后重试。";
        }
        if self.is_connect {
            return "无法建立网络连接，请检查网络或代理设置。";
        }
        match self.stage {
            RequestStage::ResponseRead => "读取服务响应失败，具体诊断信息已记录到日志。",
            RequestStage::ClientBuild => "无法初始化网络请求，具体诊断信息已记录到日志。",
            RequestStage::RequestSend => "请求发送失败，具体诊断信息已记录到日志。",
        }
    }

    /// 单行白名单日志。字段顺序固定，便于反馈者按字段贴回；不含任何 URL / 头 / 正文 /
    /// 凭据 / 错误 Display。
    fn log_line(&self, suppressed: u32) -> String {
        format!(
            "notification_network_error operation={} stage={} is_timeout={} is_connect={} is_request={} io_kind={} os_error={} http_status={} suppressed={suppressed}",
            self.operation.as_str(),
            self.stage.as_str(),
            self.is_timeout,
            self.is_connect,
            self.is_request,
            self.io_kind.as_deref().unwrap_or("-"),
            self.os_error
                .map_or_else(|| "-".to_string(), |value| value.to_string()),
            self.http_status
                .map_or_else(|| "-".to_string(), |value| value.to_string()),
        )
    }

    fn emit(&self) {
        log::warn!("{}", self.log_line(0));
    }

    /// 绑定轮询专用：每个会话独立限频，避免多个绑定流程互相压制或互相重置。
    fn emit_throttled(&self, throttle: &Mutex<PollErrorLogThrottle>) {
        let suppressed = match throttle.lock() {
            Ok(mut throttle) => match throttle.allow(Instant::now()) {
                Some(suppressed) => suppressed,
                None => return,
            },
            // 限频状态异常时宁可多记一条，也不要丢失诊断。
            Err(_) => 0,
        };
        log::warn!("{}", self.log_line(suppressed));
    }
}

#[derive(Debug, Default)]
struct PollErrorLogThrottle {
    last_emitted: Option<Instant>,
    suppressed: u32,
}

impl PollErrorLogThrottle {
    /// 返回本次允许输出时应附带的被抑制条数；返回 None 表示本次应静默。
    fn allow(&mut self, now: Instant) -> Option<u32> {
        if let Some(last) = self.last_emitted {
            if now
                .checked_duration_since(last)
                .is_some_and(|elapsed| elapsed < QQ_BIND_POLL_ERROR_LOG_INTERVAL)
            {
                self.suppressed = self.suppressed.saturating_add(1);
                return None;
            }
        }
        self.last_emitted = Some(now);
        Some(std::mem::take(&mut self.suppressed))
    }

    fn reset(&mut self) {
        self.last_emitted = None;
        self.suppressed = 0;
    }
}

fn reset_poll_error_log_throttle(throttle: &Mutex<PollErrorLogThrottle>) {
    if let Ok(mut throttle) = throttle.lock() {
        throttle.reset();
    }
}

/// 只从错误链中提取明确的类型化字段：`std::io::Error` 的 kind 与 errno。
/// 不读取 / 记录 io 错误的 Display 文本，因为它可能包含地址等运行期信息。
fn io_error_fields(error: &reqwest::Error) -> (Option<String>, Option<i32>) {
    let mut source = std::error::Error::source(error);
    for _ in 0..ERROR_SOURCE_CHAIN_LIMIT {
        let Some(current) = source else {
            break;
        };
        if let Some(io_error) = current.downcast_ref::<std::io::Error>() {
            return (
                Some(format!("{:?}", io_error.kind())),
                io_error.raw_os_error(),
            );
        }
        source = current.source();
    }
    (None, None)
}

/// 记录一条脱敏诊断并返回用户提示。所有 reqwest 错误都应在调用 `to_string()` 前经过这里。
fn report_reqwest_error(
    operation: NotificationOperation,
    stage: RequestStage,
    error: &reqwest::Error,
    http_status: Option<u16>,
) -> String {
    let diagnostic = NetworkDiagnostic::from_reqwest(operation, stage, error, http_status);
    diagnostic.emit();
    diagnostic.user_message().to_string()
}

fn report_reqwest_error_throttled(
    operation: NotificationOperation,
    stage: RequestStage,
    error: &reqwest::Error,
    http_status: Option<u16>,
    throttle: &Mutex<PollErrorLogThrottle>,
) -> String {
    let diagnostic = NetworkDiagnostic::from_reqwest(operation, stage, error, http_status);
    diagnostic.emit_throttled(throttle);
    diagnostic.user_message().to_string()
}

/// 前端外部通知配置（与 TS `ExternalNotificationConfig` 联合类型对应，扁平结构 + type 判别）
#[derive(Debug, Clone, Default, Deserialize, PartialEq, Eq)]
pub struct NotificationConfig {
    #[serde(skip)]
    weixin: Option<weixin::Permit>,
    #[serde(skip)]
    desktop: Option<desktop::Permit>,
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    // customWebhook
    pub url: Option<String>,
    pub headers: Option<String>,
    pub body: Option<String>,
    // qqBot（扫码绑定后回填）
    #[serde(rename = "appId")]
    pub app_id: Option<String>,
    #[serde(rename = "appSecret")]
    pub app_secret: Option<String>,
    #[serde(rename = "userOpenid")]
    pub user_openid: Option<String>,
    pub format: Option<String>,
    #[serde(rename = "qqMarkdown")]
    pub qq_markdown: Option<String>,
    // serverChanMax（SendKey 落盘加密）
    #[serde(rename = "sendKey")]
    pub send_key: Option<String>,
    #[serde(default, rename = "botToken")]
    pub bot_token: String,
    #[serde(default, rename = "chatId")]
    pub chat_id: String,
    #[serde(default, rename = "messageThreadId")]
    pub message_thread_id: String,
    // bark（固定官方端点 https://api.day.app/push，Device Key 落盘加密）
    #[serde(default, rename = "deviceKey")]
    pub device_key: String,
    #[serde(default)]
    pub group: String,
    #[serde(default)]
    pub level: String,
}

/// 单个渠道的发送结果
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct NotificationChannelResult {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub success: bool,
    pub error: Option<String>,
}

const QQ_PORTAL_MAX_BYTES: usize = 64 * 1024;

fn build_http_client(
    operation: NotificationOperation,
    timeout_secs: u64,
    https_only: bool,
) -> Result<reqwest::Client, String> {
    let builder = reqwest::Client::builder()
        .timeout(Duration::from_secs(timeout_secs))
        .https_only(https_only)
        .retry(reqwest::retry::never())
        .redirect(reqwest::redirect::Policy::none());
    #[cfg(test)]
    let builder = builder.no_proxy();
    builder
        .build()
        .map_err(|error| report_reqwest_error(operation, RequestStage::ClientBuild, &error, None))
}

fn http_client(
    operation: NotificationOperation,
    timeout_secs: u64,
) -> Result<reqwest::Client, String> {
    build_http_client(operation, timeout_secs, true)
}

/// Escape report text so QQ Markdown shows it literally.
///
/// Inline markers are always escaped. Block markers (`#`, `+`, `-`, `>`) only
/// take effect at the start of a line, so `#2` inside a sentence stays readable.
pub fn markdown_escape(text: &str) -> String {
    let mut result = String::with_capacity(text.len());
    let mut line_start = true;
    for character in text.chars() {
        if (line_start && "#+->".contains(character)) || "\\*_{}[]!|<`~".contains(character) {
            result.push('\\');
        }
        result.push(character);
        line_start = character == '\n' || (line_start && character == ' ');
    }
    result
}

/// Adapt a plain report without interpreting data as Markdown.
pub fn report_markdown(title: &str, body: &str) -> String {
    format!("**{}**\n\n{}", markdown_escape(title), markdown_escape(body))
}

impl NotificationConfig {
    /// Credential completeness only. The caller separately checks consent for
    /// the intended operation (automatic delivery or incoming commands).
    pub fn has_qq_credentials(&self) -> bool {
        self.kind == "qqBot"
            && [&self.app_id, &self.app_secret, &self.user_openid]
                .into_iter()
                .all(|field| field.as_deref().is_some_and(|s| !s.trim().is_empty()))
    }

    fn telegram(&self) -> Result<telegram::Telegram, submission::Failure> {
        telegram::Telegram::parse(&self.bot_token, &self.chat_id, &self.message_thread_id)
    }

    fn bark(&self) -> Result<bark::Bark, submission::Failure> {
        bark::Bark::parse(&self.device_key, &self.group, &self.level)
    }

    pub fn valid_automatic_destination(&self) -> bool {
        match self.kind.as_str() {
            "customWebhook" => webhook::valid_destination(
                self.url.as_deref().unwrap_or_default(),
                self.headers.as_deref().unwrap_or_default(),
                self.body.as_deref().unwrap_or_default(),
            ),
            "qqBot" => self.has_qq_credentials(),
            "telegram" => self.telegram().is_ok(),
            "bark" => self.bark().is_ok(),
            "serverChanMax" => {
                serverchan_max::server_chan_max_uid(self.send_key.as_deref().unwrap_or("")).is_ok()
            }
            _ => false,
        }
    }
}

fn status_error(status: reqwest::StatusCode) -> String {
    format!("服务返回 {}", status.as_u16())
}

// ---------- QQ 官方机器人（OpenClaw 扫码绑定个人机器人，C2C 私聊） ----------
//
// 机制（与 AUTO-MAS 的 openclaw_qq 渠道同源，2026-12-07 按其源码核实）：
// 绑定走腾讯官方 lite 接口：create_bind_task 下发二维码，poll_bind_result 在扫码确认后
// 返回 bot_appid、AES-256-GCM 加密的 bot_encrypt_secret（用建任务时本地生成的密钥解密）
// 与扫码用户的 user_openid。发送为无入站上下文的主动私聊：POST /v2/users/{openid}/messages，
// 只带递增 msg_seq；前置条件是扫码用户已在 QQ 中添加该机器人为好友（错误码 40054004）。
// 本期只做 C2C 私聊；群聊需网关事件发现 group_openid，后续与 WebSocket 网关一并实现。

const QQ_PORTAL_BASE_URL: &str = "https://q.qq.com";

const QQ_BIND_TTL: Duration = Duration::from_secs(5 * 60);

const QQ_USER_AGENT: &str = "Obsyc QQ Official Bot";

struct QqBindSession {
    task_id: String,
    aes_key: [u8; 32],
    created_at: tokio::time::Instant,
    /// 绑定轮询失败日志限频状态：随会话创建，随会话删除/替换释放。
    poll_error_log: Arc<Mutex<PollErrorLogThrottle>>,
}

fn qq_business_code(value: &serde_json::Value) -> Option<i64> {
    ["code", "retcode", "errcode", "errno"]
        .iter()
        .find_map(|name| {
            value.get(name).and_then(|v| {
                v.as_i64()
                    .or_else(|| v.as_str().and_then(|s| s.parse().ok()))
            })
        })
}

// Portal messages may echo session or credential data. Keep the code and local guidance.
fn qq_binding_error(action: &str, code: i64) -> String {
    match code {
        401 | 403 => format!("QQ 拒绝了绑定请求（错误码 {code}），请重新扫码"),
        _ => format!("{action}失败（错误码 {code}），请稍后重试"),
    }
}

async fn qq_portal_request(
    operation: NotificationOperation,
    path: &str,
    body: serde_json::Value,
    poll_log_throttle: Option<Arc<Mutex<PollErrorLogThrottle>>>,
) -> Result<serde_json::Value, String> {
    qq_portal_request_to(
        QQ_PORTAL_BASE_URL,
        http_client(operation, CHANNEL_TIMEOUT_SECS)?,
        operation,
        path,
        body,
        poll_log_throttle,
    )
    .await
}

async fn qq_portal_request_to(
    base_url: &str,
    client: reqwest::Client,
    operation: NotificationOperation,
    path: &str,
    body: serde_json::Value,
    poll_log_throttle: Option<Arc<Mutex<PollErrorLogThrottle>>>,
) -> Result<serde_json::Value, String> {
    let response = client
        .post(format!("{base_url}{path}"))
        .header("User-Agent", QQ_USER_AGENT)
        .json(&body)
        .send()
        .await
        .map_err(|error| match poll_log_throttle.as_deref() {
            Some(throttle) => report_reqwest_error_throttled(
                operation,
                RequestStage::RequestSend,
                &error,
                None,
                throttle,
            ),
            None => report_reqwest_error(operation, RequestStage::RequestSend, &error, None),
        })?;
    let status = response.status();
    if status.is_redirection() {
        return Err(status_error(status));
    }
    if operation == NotificationOperation::QqBindPoll && matches!(status.as_u16(), 401 | 403) {
        return Ok(serde_json::json!({ "code": status.as_u16() }));
    }
    let bytes = submission::read_bounded_optional(response, QQ_PORTAL_MAX_BYTES, None)
        .await
        .map_err(|error| {
            let http_status = Some(status.as_u16());
            match error {
                submission::BoundedReadError::Oversized => {
                    log::warn!(
                        "notification_response_too_large operation={} http_status={}",
                        operation.as_str(),
                        status.as_u16()
                    );
                    "QQ 服务响应过大，请稍后重试".to_string()
                }
                submission::BoundedReadError::Timeout(_) => "请求超时，请检查网络后重试。".to_string(),
                submission::BoundedReadError::Read(error) => {
                    match poll_log_throttle.as_deref() {
                        Some(throttle) => report_reqwest_error_throttled(
                            operation,
                            RequestStage::ResponseRead,
                            &error,
                            http_status,
                            throttle,
                        ),
                        None => report_reqwest_error(
                            operation,
                            RequestStage::ResponseRead,
                            &error,
                            http_status,
                        ),
                    }
                }
            }
        })?;
    let value: serde_json::Value =
        serde_json::from_slice(&bytes).map_err(|_| status_error(status))?;
    if !status.is_success() {
        return Err(match qq_business_code(&value) {
            Some(code) => qq_binding_error("QQ 服务请求", code),
            None => status_error(status),
        });
    }
    Ok(value)
}

/// 解密扫码绑定返回的客户端密钥：Base64(IV 12 字节 ‖ 密文 ‖ GCM 标签 16 字节)，AES-256-GCM。
fn decrypt_qq_client_secret(encrypted: &str, key: &[u8; 32]) -> Result<String, String> {
    use aes_gcm::aead::{Aead, KeyInit};
    use aes_gcm::{Aes256Gcm, Key, Nonce};
    use base64::{engine::general_purpose::STANDARD, Engine};

    let raw = STANDARD
        .decode(encrypted)
        .map_err(|_| "QQ 登录返回的客户端密钥格式无效".to_string())?;
    if raw.len() <= 12 + 16 {
        return Err("QQ 登录返回的客户端密钥长度无效".to_string());
    }
    let (iv, rest) = raw.split_at(12);
    let (ciphertext, tag) = rest.split_at(rest.len() - 16);
    let mut combined = Vec::with_capacity(ciphertext.len() + tag.len());
    combined.extend_from_slice(ciphertext);
    combined.extend_from_slice(tag);
    let cipher = Aes256Gcm::new(Key::<Aes256Gcm>::from_slice(key));
    let plaintext = cipher
        .decrypt(Nonce::from_slice(iv), combined.as_ref())
        .map_err(|_| "QQ 登录返回的客户端密钥无法解密".to_string())?;
    let secret = String::from_utf8(plaintext)
        .map_err(|_| "QQ 登录返回的客户端密钥编码无效".to_string())?
        .trim()
        .to_string();
    if secret.is_empty() {
        return Err("QQ 登录返回的客户端密钥为空".to_string());
    }
    Ok(secret)
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct QqBindStartResult {
    pub session_id: String,
    pub qr_url: String,
    /// 二维码图片（SVG data URL），由 Rust 侧生成，前端直接以 img 展示，避免引入前端二维码库
    pub qr_image: String,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct QqBindPollResult {
    pub state: String,
    pub message: Option<String>,
    pub app_id: Option<String>,
    pub app_secret: Option<String>,
    pub user_openid: Option<String>,
}

fn qq_poll_result(state: &str, message: Option<String>) -> QqBindPollResult {
    QqBindPollResult {
        state: state.to_string(),
        message,
        app_id: None,
        app_secret: None,
        user_openid: None,
    }
}

/// 创建 QQ 扫码绑定任务，返回会话 id 与二维码页面地址（前端渲染二维码并轮询 qq_bind_poll）。
pub async fn qq_bind_start() -> Result<QqBindStartResult, String> {
    use base64::{engine::general_purpose::STANDARD, Engine};

    let mut id_bytes = [0u8; 16];
    getrandom::getrandom(&mut id_bytes).map_err(|_| "无法生成绑定会话".to_string())?;
    let session_id = id_bytes
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>();
    qq_binding::reserve(session_id.clone())?;
    let mut aes_key = [0u8; 32];
    getrandom::getrandom(&mut aes_key).map_err(|_| "无法生成绑定密钥".to_string())?;
    let value = qq_portal_request(
        NotificationOperation::QqBindStart,
        "/lite/create_bind_task",
        serde_json::json!({ "key": STANDARD.encode(aes_key) }),
        None,
    )
    .await?;
    if let Some(code) = qq_business_code(&value).filter(|code| *code != 0) {
        return Err(qq_binding_error("QQ 二维码创建", code));
    }
    let task_id = value
        .get("data")
        .and_then(|data| data.get("task_id"))
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "QQ 二维码响应缺少绑定任务".to_string())?
        .to_string();

    let qr_url = format!(
        "https://q.qq.com/qqbot/openclaw/connect.html?task_id={}&_wv=2",
        urlencoding::encode(&task_id)
    );
    let qr_image = qrcode::QrCode::new(qr_url.as_bytes())
        .map(|code| {
            code.render::<qrcode::render::svg::Color>()
                .min_dimensions(220, 220)
                .build()
        })
        .map(|svg| {
            format!(
                "data:image/svg+xml;base64,{}",
                STANDARD.encode(svg.as_bytes())
            )
        })
        .unwrap_or_default();
    qq_binding::install(
        &session_id,
        QqBindSession {
            task_id,
            aes_key,
            created_at: tokio::time::Instant::now(),
            poll_error_log: Arc::new(Mutex::new(PollErrorLogThrottle::default())),
        },
    )?;
    Ok(QqBindStartResult {
        session_id,
        qr_url,
        qr_image,
    })
}

/// 轮询扫码绑定结果。临时网络错误返回 waiting 让前端继续轮询；
/// state 为 bound 时一次性回传 appId / appSecret / userOpenid，由前端写入渠道配置。
pub async fn qq_bind_poll(session_id: String) -> Result<QqBindPollResult, String> {
    let Some((task_id, poll_error_log)) = qq_binding::poll(&session_id)? else {
        return Ok(qq_poll_result("expired", None));
    };
    let response = qq_portal_request(
        NotificationOperation::QqBindPoll,
        "/lite/poll_bind_result",
        serde_json::json!({ "task_id": task_id }),
        Some(poll_error_log),
    )
    .await;
    qq_binding::complete(&session_id, response)
}

fn parse_bound(value: serde_json::Value, aes_key: [u8; 32]) -> QqBindPollResult {
    if let Some(code) = qq_business_code(&value).filter(|code| *code != 0) {
        return qq_poll_result(
            "error",
            Some(qq_binding_error("查询 QQ 登录状态", code)),
        );
    }
    let empty = serde_json::json!({});
    let data = value.get("data").unwrap_or(&empty);
    let status = data.get("status").and_then(|v| {
        v.as_i64()
            .or_else(|| v.as_str().and_then(|s| s.parse().ok()))
    });
    match status {
        Some(2) => {
            let field = |name: &str| {
                data.get(name)
                    .and_then(|v| v.as_str())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
            };
            let (Some(app_id), Some(encrypted_secret), Some(user_openid)) = (
                field("bot_appid"),
                field("bot_encrypt_secret"),
                field("user_openid"),
            ) else {
                return qq_poll_result(
                    "error",
                    Some("登录确认响应缺少 QQ 机器人凭据，请重新扫码".to_string()),
                );
            };
            match decrypt_qq_client_secret(&encrypted_secret, &aes_key) {
                Ok(app_secret) => QqBindPollResult {
                    state: "bound".to_string(),
                    message: None,
                    app_id: Some(app_id),
                    app_secret: Some(app_secret),
                    user_openid: Some(user_openid),
                },
                Err(error) => qq_poll_result("error", Some(error)),
            }
        }
        Some(1) => qq_poll_result("scanned", None),
        Some(3) => qq_poll_result("expired", Some("二维码已过期，请重新生成".to_string())),
        _ => qq_poll_result("waiting", None),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum DeliveryStatus {
    Accepted,
    Failed,
    Partial,
    Unknown,
    NotAttempted,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum DeliveryPhase {
    #[default]
    Validation,
    Token,
    Connect,
    Send,
    Response,
    Finished,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum SegmentState {
    #[default]
    NotStarted,
    InFlight,
    Accepted,
    Rejected,
    Unknown,
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
struct CurrentSegment {
    index: Option<usize>,
    state: SegmentState,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum DeliveryCode {
    PrivateWebhookDenied,
    InvalidConfig,
    InvalidUrl,
    ClientInit,
    TokenFailed,
    Deadline,
    RequestFailed,
    WebhookHttpError,
    TelegramRejected,
    TelegramRateLimited,
    TelegramUnconfirmed,
    BarkRejected,
    BarkRateLimited,
    BarkUnavailable,
    BarkUnconfirmed,
    ServerChanMaxRejected,
    ServerChanMaxRateLimited,
    ServerChanMaxUnavailable,
    ServerChanMaxUnconfirmed,
    QqRejected,
    QqResponseUnconfirmed,
    WeixinCandidate,
    WeixinTooLong,
    WeixinRevoked,
    WeixinChanged,
    WeixinRejected,
    DesktopUnavailable,
    DesktopUnconfirmed,
    WeixinUnconfirmed,
    ResponseReadFailed,
    Interrupted,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ChannelDeliveryResult {
    #[serde(flatten)]
    legacy: NotificationChannelResult,
    status: DeliveryStatus,
    phase: DeliveryPhase,
    accepted_segments: usize,
    total_segments: Option<usize>,
    current_segment: CurrentSegment,
    safe_error_code: Option<DeliveryCode>,
}

/// Delivery evidence safe to keep after the transport call completes.
#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DeliveryEvidence {
    status: DeliveryStatus,
    phase: DeliveryPhase,
    accepted_segments: usize,
    total_segments: Option<usize>,
    current_segment: CurrentSegment,
    safe_error_code: Option<DeliveryCode>,
}

impl DeliveryEvidence {
    /// Only bounded enums and counts may enter diagnostics, never the legacy fields.
    pub fn diagnostic(&self) -> String {
        serde_json::to_string(self).expect("typed delivery evidence is serializable")
    }

    pub fn interrupted() -> Self {
        Self {
            status: DeliveryStatus::Unknown,
            safe_error_code: Some(DeliveryCode::Interrupted),
            ..Self::not_attempted()
        }
    }

    pub fn not_attempted() -> Self {
        Self {
            status: DeliveryStatus::NotAttempted,
            phase: DeliveryPhase::Validation,
            accepted_segments: 0,
            total_segments: None,
            current_segment: CurrentSegment::default(),
            safe_error_code: None,
        }
    }
}

impl ChannelDeliveryResult {
    pub fn evidence(&self) -> (&str, &str, DeliveryEvidence) {
        (&self.legacy.id, &self.legacy.kind, DeliveryEvidence {
            status: self.status,
            phase: self.phase,
            accepted_segments: self.accepted_segments,
            total_segments: self.total_segments,
            current_segment: self.current_segment,
            safe_error_code: self.safe_error_code,
        })
    }

    pub fn accepted(&self) -> bool {
        self.legacy.success
    }
}

/// Automatic deliveries must carry the host's per-target permission.
pub async fn send_automatic_notifications(
    targets: Vec<(NotificationConfig, obsyc_config::NotificationGuard)>,
    title: String,
    content: String,
) -> Vec<ChannelDeliveryResult> {
    let deadline = Deadline::now() + Duration::from_secs(TOTAL_TIMEOUT_SECS);
    let configs = targets
        .into_iter()
        .map(|(config, guard)| (config, Some(guard)));
    deliver_batch(configs, title, content, false, deadline).await
}

pub async fn send_external_notifications_v2(
    configs: Vec<NotificationConfig>,
    title: String,
    content: String,
) -> Vec<ChannelDeliveryResult> {
    let deadline = Deadline::now() + Duration::from_secs(TOTAL_TIMEOUT_SECS);
    let configs = configs.into_iter().map(|config| (config, None));
    deliver_batch(configs, title, content, false, deadline).await
}
pub async fn send_external_notifications(
    configs: Vec<NotificationConfig>,
    title: String,
    content: String,
) -> Vec<NotificationChannelResult> {
    send_external_notifications_v2(configs, title, content)
        .await
        .into_iter()
        .map(|result| result.legacy)
        .collect()
}

/// 测试发送单个渠道（设置页「发送测试」按钮，使用当前卡片上编辑中的配置）
async fn deliver_test(
    config: NotificationConfig,
    title: String,
    content: String,
    guard: Option<obsyc_config::NotificationGuard>,
) -> ChannelDeliveryResult {
    let deadline = Deadline::now() + Duration::from_secs(TOTAL_TIMEOUT_SECS);
    deliver_batch([(config, guard)], title, content, true, deadline)
        .await
        .pop()
        .expect("one configured channel")
}

pub async fn test_external_notification_v2(
    config: NotificationConfig,
    locale: Option<String>,
) -> ChannelDeliveryResult {
    test_on_host(None, config, locale).await
}

pub async fn test_on_host(
    host: Option<&obsyc_config::AppConfigState>,
    config: NotificationConfig,
    locale: Option<String>,
) -> ChannelDeliveryResult {
    if config.kind == "clawbotOffline" {
        return offline_clawbot_test(&config);
    }
    let mut config = config;
    let (title, content) =
        test_message(&mut config, locale.as_deref(), chrono::Local::now().date_naive());
    // Only a fixed sample may use a matching local grant. No saved fields
    // are substituted for the caller's draft.
    let guard = host
        .filter(|_| config.kind == "customWebhook")
        .map(|state| state.notification_guard(|_| true));
    deliver_test(config, title, content, guard).await
}

// A closed set of synthetic outcomes. Never build a client or resolve a recipient.
fn offline_clawbot_test(config: &NotificationConfig) -> ChannelDeliveryResult {
    let mut progress = DeliveryProgress::default();
    let enabled = cfg!(test) || option_env!("VITE_CLAWBOT_LAB") == Some("1");
    match (enabled, config.id.as_str()) {
        (true, "before_dispatch") => return progress.snapshot(&config.id, &config.kind, true),
        (true, "zero" | "lost_after_dispatch" | "empty" | "not_json" | "missing" | "string"
            | "boolean" | "conflict" | "business" | "redirect" | "auth" | "rate" | "server") => {
            progress = DeliveryProgress::simulated_response();
            // Even ret=0 is only a candidate until service acceptance is established.
            progress.finish(Err((DeliveryCode::ResponseReadFailed, String::new())));
        }
        _ => {
            progress.finish(Err((DeliveryCode::InvalidConfig, "离线验证不可用或缺少模拟上下文".into())));
        }
    }
    progress.snapshot(&config.id, &config.kind, false)
}

fn test_message(
    config: &mut NotificationConfig,
    locale: Option<&str>,
    date: chrono::NaiveDate,
) -> (String, String) {
    let (title, content) = match locale {
        Some("en-US") => (
            "Test notification",
            "This sample notification checks delivery for the current channel.",
        ),
        Some("ja-JP") => (
            "テスト通知",
            "この通知は現在のチャネルの配信を確認するためのテストです。",
        ),
        Some("ko-KR") => (
            "테스트 알림",
            "현재 채널의 알림 전송을 확인하는 테스트 메시지입니다.",
        ),
        Some("vi-VN") => (
            "Thông báo thử",
            "Đây là thông báo mẫu để kiểm tra việc gửi qua kênh hiện tại.",
        ),
        Some("zh-TW") => ("測試通知", "這是一條示意通知，用於檢查目前管道的投遞狀態。"),
        _ => ("测试通知", "这是一条示意通知，用于检查当前渠道的投递状态。"),
    };
    let separator = match locale {
        Some("en-US" | "ko-KR" | "vi-VN") => ": ",
        _ => "：",
    };
    let title = format!("{}{separator}{title}", date.format("%m-%d"));
    let sign_off = match locale {
        Some("en-US") => "Regards, Obsyc",
        Some("ja-JP") => "Obsyc より",
        Some("ko-KR") => "Obsyc 드림",
        Some("vi-VN") => "Trân trọng, Obsyc",
        _ => "Obsyc 敬上",
    };
    if config.kind == "qqBot" && config.format.as_deref() == Some("markdown") {
        let sample = match locale {
            Some("en-US") => "> Sample notification · 10 min\n\n**🎣 Fishing summary · 1 session · 10 min**\n**Catches 8** / Casts 12 · Rate **48 fish/h**\nEscaped 2 · Timeouts 2 · Ate 1\n\n🌈 **Radiant 1**\n🟡 **Gold quality 1**\n🟣 **Purple quality 2**\n✨ Gold border **1** · New species **1**\n⏹️ Stop reason · Completed",
            Some("zh-TW") => "> 測試樣例 · 約 10 分鐘\n\n**🎣 釣魚小結 · 1 場 · 10 分鐘**\n**漁獲 8** / 拋竿 12 · 效率 **48 條/時**\n逃脫 2 · 逾時 2 · 進食 1 次\n\n🌈 **炫彩 1**\n🟡 **金品質 1**\n🟣 **紫品質 2**\n✨ 金邊 **1** · 新魚種 **1**\n⏹️ 停止原因 · 已完成",
            Some("ja-JP") => "> テストサンプル · 約 10 分\n\n**🎣 釣りのまとめ · 1 回 · 10 分**\n**釣果 8** / 投げ 12 · 効率 **48 匹/時**\n逃げ 2 · 時間切れ 2 · 食事 1 回\n\n🌈 **ラディアント 1**\n🟡 **金品質 1**\n🟣 **紫品質 2**\n✨ 金枠 **1** · 新種 **1**\n⏹️ 終了理由 · 完了",
            Some("vi-VN") => "> Mẫu kiểm tra · khoảng 10 phút\n\n**🎣 Tóm tắt câu cá · 1 lượt · 10 phút**\n**Câu được 8** / Quăng 12 · Tốc độ **48 con/giờ**\nThoát 2 · Hết giờ 2 · Ăn 1 lần\n\n🌈 **Lấp lánh 1**\n🟡 **Phẩm chất vàng 1**\n🟣 **Phẩm chất tím 2**\n✨ Viền vàng **1** · Loài mới **1**\n⏹️ Lý do dừng · Hoàn tất",
            Some("ko-KR") => "> 테스트 샘플 · 약 10분\n\n**🎣 낚시 요약 · 1회 · 10분**\n**어획 8** / 투척 12 · 효율 **48 마리/시**\n도주 2 · 시간 초과 2 · 식사 1회\n\n🌈 **찬란 1**\n🟡 **금색 1**\n🟣 **보라색 2**\n✨ 금테 **1** · 신규 **1**\n⏹️ 종료 사유 · 완료",
            _ => "> 测试样例 · 约 10 分钟\n\n**🎣 钓鱼小结 · 1 场 · 10 分钟**\n**渔获 8** / 抛竿 12 · 效率 **48 条/时**\n逃脱 2 · 超时 2 · 进食 1 次\n\n🌈 **炫彩 1**\n🟡 **金品质 1**\n🟣 **紫品质 2**\n✨ 金边 **1** · 新鱼种 **1**\n⏹️ 停止原因 · 已完成",
        };
        config.qq_markdown = Some(format!(
            "### 🎣 {}\n\n{sample}\n\n{sign_off}",
            markdown_escape(&title)
        ));
    } else {
        config.qq_markdown = None;
    }
    (title, format!("{content}\n\n{sign_off}"))
}

fn prepare_legacy_test(
    mut config: NotificationConfig,
    date: chrono::NaiveDate,
) -> Result<(NotificationConfig, String, String), String> {
    // Only V2 generates the fixed sample for these channels.
    if config.kind == "telegram" {
        return Err("请使用 Telegram 渠道的发送测试按钮。".into());
    }
    if config.kind == "bark" {
        return Err("请使用 Bark 渠道的发送测试按钮。".into());
    }
    if config.kind == "clawbotLive" {
        return Err("请使用微信渠道的发送测试按钮。".into());
    }
    if config.kind == "systemNotification" {
        return Err("Desktop command required".into());
    }
    // Legacy test entry also uses the host-generated fixed sample and never grants private access.
    let (title, content) = test_message(&mut config, None, date);
    Ok((config, title, content))
}

pub async fn test_external_notification(
    config: NotificationConfig,
    _title: String,
    _content: String,
) -> Result<(), String> {
    let (config, title, content) =
        prepare_legacy_test(config, chrono::Local::now().date_naive())?;
    deliver_test(config, title, content, None)
        .await
        .legacy
        .error
        .map_or(Ok(()), Err)
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod qq_portal_redirect_tests {
    use super::*;
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
    use tokio::net::TcpListener;

    #[tokio::test]
    async fn qq_portal_client_forbids_redirects_and_rejects_plain_http_in_production() {
        // Production http_client enforces https_only(true).
        let prod = http_client(NotificationOperation::QqBindStart, 5).unwrap();
        let err = qq_portal_request_to(
            "http://127.0.0.1:9",
            prod,
            NotificationOperation::QqBindStart,
            "/lite/create_bind_task",
            serde_json::json!({}),
            None,
        )
        .await
        .unwrap_err();
        assert!(!err.is_empty());

        // Even over loopback HTTP test client, 302 redirects must never be followed.
        let origin = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let origin_addr = origin.local_addr().unwrap();
        let sink = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let sink_addr = sink.local_addr().unwrap();

        let reply = async {
            let (mut socket, _) = origin.accept().await.unwrap();
            let mut reader = BufReader::new(&mut socket);
            let mut line = String::new();
            while reader.read_line(&mut line).await.unwrap_or(0) > 0 {
                if line == "\r\n" || line == "\n" {
                    break;
                }
                line.clear();
            }
            let response = format!(
                "HTTP/1.1 302 Found\r\nLocation: http://{sink_addr}/redirected\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            );
            socket.write_all(response.as_bytes()).await.unwrap();
            let _ = socket.shutdown().await;
        };

        let client = build_http_client(NotificationOperation::QqBindStart, 5, false).unwrap();
        let base = format!("http://{origin_addr}");
        let req = qq_portal_request_to(
            &base,
            client,
            NotificationOperation::QqBindStart,
            "/lite/create_bind_task",
            serde_json::json!({}),
            None,
        );

        tokio::select! {
            _ = sink.accept() => panic!("QQ binding request followed HTTP redirect to sink"),
            (result, ()) = async { tokio::join!(req, reply) } => {
                assert_eq!(result.unwrap_err(), "服务返回 302");
            }
        }
    }
}

//! Stable IPC codes. Only adapter-authored text can cross the error boundary.
use serde::Serialize;
use serde_json::{json, Value};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Fault {
    Network,
    Revoked,
    ConsentExpired,
    Changed,
    Invalid,
    Expired,
    PollTimeout,
    TooLong,
    Io,
    Occupied,
    Storage,
    Damaged,
    Pending,
    Entropy,
    Http,
    Oversize,
    Malformed,
    Rejected,
    Busy,
    UntrustedHost,
    PinLocked,
    BoundElsewhere,
    Redirect,
    UnknownStep,
    Group,
    WrongOwner,
    TextRequired,
    Mismatch,
    ContextRequired,
    MalformedBatch,
    AwaitConfirmation,
    InvalidPin,
    Pairing,
    Disabled,
    DesktopOnly,
}

impl Fault {
    pub fn hint(self) -> &'static str {
        match self {
            Self::Network => "微信请求未完成，请检查网络或服务权限。",
            Self::Revoked => "微信会话已失效，请解除本地绑定后重新扫码。",
            Self::ConsentExpired => "微信自动接收授权已变化。",
            Self::Changed => "微信绑定已变更，请重新读取。",
            Self::Invalid => "微信返回缺少必要字段，已停止。",
            Self::Expired => "会话已取消或超时，请重新绑定。",
            Self::PollTimeout => "微信长轮询超时",
            Self::TooLong => "超过微信通知单条限制，请使用简洁通知",
            Self::Io => "微信绑定状态无法读写，请检查数据目录权限。",
            Self::Occupied => "其他进程正在使用此目录的微信绑定，请退出另一实例后重试。",
            Self::Storage => "系统凭据库不可用或保存失败，已暂停微信通知。请解锁凭据库后重试。",
            Self::Damaged => {
                "微信凭据缺失或版本不兼容，已暂停发送。请检查系统凭据库或清除后重新绑定。"
            }
            Self::Pending => "上次微信凭据操作未完成，已暂停发送。请清理后重新绑定。",
            Self::Entropy => "随机数生成失败",
            Self::Http => "微信接口未返回成功状态，请核对应用授权。",
            Self::Oversize => "微信响应超出本机读取限制。",
            Self::Malformed => "微信响应无法解析为 JSON。",
            Self::Rejected => "微信返回业务错误，未自动重试。",
            Self::Busy => "上次请求尚未结束",
            Self::UntrustedHost => "服务地址不在已核对范围，已停止。",
            Self::PinLocked => "PIN 已锁定，停止绑定。",
            Self::BoundElsewhere => "已有绑定，未接管原连接。",
            Self::Redirect => "需要切换服务主机，已停止。",
            Self::UnknownStep => "不支持此验证步骤，已停止。",
            Self::Group => "已忽略群消息，请在本人单聊中发送。",
            Self::WrongOwner => "消息的发送人或接收方与扫码绑定不匹配，仍在等待本人私聊。",
            Self::TextRequired => "请单独发送纯文本校验码。",
            Self::Mismatch => "校验码不匹配，请复制当前完整校验码，单独发送纯文本。",
            Self::ContextRequired => "消息缺少会话上下文，请在本人单聊中重新发送校验码。",
            Self::MalformedBatch => "微信消息列表格式异常。",
            Self::AwaitConfirmation => "请确认本人单聊",
            Self::InvalidPin => "PIN 格式错误",
            Self::Pairing => "微信正在绑定，请稍后重试。",
            Self::Disabled => "微信渠道已关闭",
            Self::DesktopOnly => "仅桌面主窗口可使用微信直连",
        }
    }

    pub fn wire(self) -> Value {
        json!({"code": self, "message": self.hint()})
    }
}

impl std::fmt::Display for Fault {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.hint())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recovery_codes_are_independent_of_the_safe_hint() {
        for (fault, code) in [
            (Fault::Occupied, "occupied"),
            (Fault::Io, "io"),
            (Fault::Storage, "storage"),
            (Fault::Damaged, "damaged"),
            (Fault::Pending, "pending"),
            (Fault::Revoked, "revoked"),
            (Fault::Changed, "changed"),
            (Fault::PollTimeout, "poll_timeout"),
            (Fault::ConsentExpired, "consent_expired"),
        ] {
            let reply = fault.wire();
            assert_eq!(reply["code"], code);
            assert_eq!(reply["message"], fault.hint());
        }
    }
}

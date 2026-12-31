//! A command retains the grant of its own source. Weixin rebinds cannot
//! revoke QQ replies and an unrelated QQ edit cannot revoke Weixin replies.

use obsyc_config::Snapshot;

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Grant {
    query: u64,
    control: u64,
    binding: Binding,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Binding {
    Qq(u64),
    Weixin(u64),
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Purpose {
    ClaimedReceipt,
    Query,
    Control,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Denial {
    ControlDisabled,
    QueryDisabled,
    GrantChanged,
    QqChanged,
    WeixinChanged,
}

impl Denial {
    pub(super) fn reason(self) -> &'static str {
        match self {
            Self::ControlDisabled => "Bot 远程启停控制已关闭",
            Self::QueryDisabled => "Bot 指令查询已关闭",
            Self::GrantChanged => "Bot 指令授权已变更",
            Self::QqChanged => "QQ 机器人绑定已变更",
            Self::WeixinChanged => "微信绑定已变更",
        }
    }
}

impl Grant {
    fn capture(snapshot: &Snapshot, binding: Binding) -> Self {
        Self {
            query: snapshot.bot_query_revision(),
            control: snapshot.bot_control_revision(),
            binding,
        }
    }

    pub(super) fn qq(snapshot: &Snapshot) -> Self {
        Self::capture(snapshot, Binding::Qq(snapshot.qq_binding_revision()))
    }

    pub(super) fn weixin(snapshot: &Snapshot) -> Self {
        Self::capture(snapshot, Binding::Weixin(obsyc_notification::weixin::binding_epoch()))
    }

    pub(super) fn retained(self, now: Self, purpose: Purpose) -> bool {
        self.binding == now.binding
            && match purpose {
                Purpose::ClaimedReceipt => true,
                Purpose::Query => self.query == now.query,
                Purpose::Control => self.query == now.query && self.control == now.control,
            }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_originating_session_can_reuse_a_grant() {
        let original = Grant { query: 2, control: 3, binding: Binding::Weixin(1) };
        let rebound = Grant { binding: Binding::Weixin(2), ..original };
        let qq = Grant { binding: Binding::Qq(1), ..original };
        let another_control = Grant { control: 4, ..original };
        assert!(!original.retained(rebound, Purpose::Query));
        assert!(!original.retained(qq, Purpose::Query));
        assert!(original.retained(another_control, Purpose::Query));
        assert!(!original.retained(another_control, Purpose::Control));
        let reenabled = Grant { query: 5, ..original };
        assert!(!original.retained(reenabled, Purpose::Query));
        assert!(!original.retained(reenabled, Purpose::Control));
        let all_disabled = Grant { control: 5, ..reenabled };
        assert!(original.retained(all_disabled, Purpose::ClaimedReceipt));
        assert!(!original.retained(rebound, Purpose::ClaimedReceipt));
    }
}

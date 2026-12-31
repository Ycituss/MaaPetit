//! Wire-level evidence for C2C messages. Delivery and command policies decide
//! whether to evict a cached token or attempt another send.
use reqwest::StatusCode;
use serde::Deserialize;
use serde_json::Value;

pub(super) const API_BASE: &str = "https://api.sgroup.qq.com";

pub(super) fn messages_url(base: &str, openid: &str) -> String {
    format!("{base}/v2/users/{}/messages", urlencoding::encode(openid))
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum ReceiptDecision {
    Accepted,
    Auth(Option<i64>),
    Rejected(Option<i64>),
    Unknown(&'static str),
}

pub(super) struct MessageResponse {
    pub decision: ReceiptDecision,
    // A token hint can invalidate a cached credential without proving the
    // message was rejected. It never grants permission to retry.
    pub token_hint: bool,
}

const AMBIGUOUS: ReceiptDecision = ReceiptDecision::Unknown("回执未确认受理");
const TRANSIENT: ReceiptDecision = ReceiptDecision::Unknown("服务端返回错误");

impl MessageResponse {
    pub fn parse(status: StatusCode, body: &[u8]) -> Self {
        // Do not deserialize a JSON array as a positional struct. An empty
        // response can carry HTTP evidence, a malformed message cannot.
        let receipt = match body.trim_ascii_start().first() {
            None => Some(QqReceipt::default()),
            Some(b'{') => serde_json::from_slice::<QqReceipt>(body).ok(),
            _ => None,
        };
        let transient = !(status.is_success() || status.is_client_error())
            || matches!(status.as_u16(), 408 | 429);
        let Some(receipt) = receipt else {
            return Self {
                decision: if transient { TRANSIENT } else { AMBIGUOUS },
                token_hint: false,
            };
        };

        let mut code = None;
        let mut consistent = true;
        let mut token_hint = false;
        for raw in [
            &receipt.code,
            &receipt.retcode,
            &receipt.errcode,
            &receipt.errno,
        ] {
            if raw.as_i64() == Some(0) || raw.as_str() == Some("0") {
                continue;
            }
            let Some(value) = raw.as_i64().or_else(|| raw.as_str()?.parse().ok()) else {
                consistent = false;
                continue;
            };
            token_hint |= matches!(value, 401 | 401001 | 11200 | 11201);
            consistent &= value != 0 && code.is_none_or(|previous| previous == value);
            code = Some(value);
        }

        let decision = if transient {
            TRANSIENT
        } else if !consistent {
            AMBIGUOUS
        } else if receipt.has_message_id() {
            if status.is_success() && code.is_none() && receipt.has_timestamp() {
                ReceiptDecision::Accepted
            } else {
                AMBIGUOUS
            }
        } else if token_hint || (status == StatusCode::UNAUTHORIZED && code.is_none()) {
            ReceiptDecision::Auth(code)
        } else if status == StatusCode::UNAUTHORIZED {
            // A business rejection conflicts with the HTTP auth challenge.
            AMBIGUOUS
        } else if status.is_client_error() || code.is_some() {
            ReceiptDecision::Rejected(code)
        } else {
            AMBIGUOUS
        };
        Self {
            decision,
            token_hint,
        }
    }
}

// Named fields reject duplicate receipt keys. A missing code is neutral,
// whereas explicit nulls and malformed codes cannot confirm a receipt.
#[derive(Deserialize)]
#[serde(default)]
struct QqReceipt {
    id: Option<Value>,
    timestamp: Option<Value>,
    code: Value,
    retcode: Value,
    errcode: Value,
    errno: Value,
}

impl Default for QqReceipt {
    fn default() -> Self {
        Self {
            id: None,
            timestamp: None,
            code: 0.into(),
            retcode: 0.into(),
            errcode: 0.into(),
            errno: 0.into(),
        }
    }
}

impl QqReceipt {
    fn has_message_id(&self) -> bool {
        self.id
            .as_ref()
            .and_then(Value::as_str)
            .is_some_and(|id| !id.trim().is_empty())
    }

    fn has_timestamp(&self) -> bool {
        self.timestamp.as_ref().is_some_and(|time| {
            time.is_i64() || time.as_str().is_some_and(|time| !time.trim().is_empty())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn classify_response(status: StatusCode, body: &[u8]) -> ReceiptDecision {
        MessageResponse::parse(status, body).decision
    }

    fn status(code: u16) -> reqwest::StatusCode {
        reqwest::StatusCode::from_u16(code).unwrap()
    }

    #[test]
    fn only_confirmed_2xx_receipts_are_accepted() {
        assert_eq!(
            classify_response(status(200), br#"{"id":"m","timestamp":"1710000000"}"#),
            ReceiptDecision::Accepted
        );
        assert_eq!(
            classify_response(status(200), br#"{"id":"m"}"#),
            ReceiptDecision::Unknown("回执未确认受理")
        );
        assert_eq!(
            classify_response(status(200), b"ok"),
            ReceiptDecision::Unknown("回执未确认受理")
        );
        assert_eq!(
            classify_response(
                status(200),
                br#"{"id":"m","timestamp":"1710000000","code":1}"#
            ),
            ReceiptDecision::Unknown("回执未确认受理")
        );
    }

    #[test]
    fn business_codes_and_auth_failures_are_classified() {
        assert_eq!(
            classify_response(status(200), br#"{"code":123,"retcode":0}"#),
            ReceiptDecision::Rejected(Some(123))
        );
        assert_eq!(
            classify_response(status(400), br#"{"code":40054004}"#),
            ReceiptDecision::Rejected(Some(40054004))
        );
        assert_eq!(
            classify_response(status(401), b""),
            ReceiptDecision::Auth(None)
        );
        assert_eq!(
            classify_response(status(200), br#"{"code":401}"#),
            ReceiptDecision::Auth(Some(401))
        );
        assert_eq!(
            classify_response(status(500), b"error"),
            ReceiptDecision::Unknown("服务端返回错误")
        );
    }

    #[test]
    fn ambiguous_receipts_and_transient_errors_never_trigger_fallback() {
        assert_eq!(
            classify_response(status(401), br#"{"id":"m","code":401}"#),
            ReceiptDecision::Unknown("回执未确认受理")
        );
        assert_eq!(
            classify_response(status(400), br#"{"id":"m"}"#),
            ReceiptDecision::Unknown("回执未确认受理")
        );
        assert_eq!(
            classify_response(status(408), b""),
            ReceiptDecision::Unknown("服务端返回错误")
        );
        assert_eq!(
            classify_response(status(429), b""),
            ReceiptDecision::Unknown("服务端返回错误")
        );
        assert_eq!(
            classify_response(status(403), b""),
            ReceiptDecision::Rejected(None)
        );
        assert_eq!(
            classify_response(status(403), br#"{"code":11200}"#),
            ReceiptDecision::Auth(Some(11200))
        );
    }

    #[test]
    fn ambiguous_auth_never_authorizes_a_second_send() {
        for (http, body) in [
            (200, r#"{"code":401,"retcode":12}"#),
            (408, r#"{"code":401}"#),
            (429, r#"{"code":11200}"#),
            (503, r#"{"code":401}"#),
            (200, r#"{"id":"m","code":11201}"#),
            (200, r#"{"code":401,"code":0}"#),
        ] {
            assert!(matches!(
                classify_response(status(http), body.as_bytes()),
                ReceiptDecision::Unknown(_)
            ));
        }
    }

    #[test]
    fn contradictory_or_malformed_receipts_never_authorize_replay() {
        let cases: &[(u16, &[u8])] = &[
            (401, br#"{"id":"m","id":"other","code":401}"#),
            (401, br#"{"code":40054004}"#),
            (400, br#"{"code":40054004,"errno":12}"#),
            (400, br#"{"code":null}"#),
            (400, br#"{"id":"m","timestamp":1,"code":401"#),
            (400, b"[]"),
            (403, b"not-json"),
            (403, &[0xff]),
            (302, br#"{"code":401}"#),
            (200, br#"{"code":"00","id":"m","timestamp":12}"#),
        ];
        for &(http, body) in cases {
            let decision = classify_response(status(http), body);
            assert!(
                matches!(decision, ReceiptDecision::Unknown(_)),
                "HTTP {http}: {decision:?}"
            );
        }
    }
}

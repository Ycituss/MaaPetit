//! What the bot says of today when it is asked for `/status`: how many fish the account has caught. It stands above both that it asks:
//! `bot_stats` says whose account that is, `fishing_stats` reads the ledger.
use std::path::Path;

use serde_json::Value;

use super::bot_stats::{resolve, Source};
use super::fishing_stats::read_scoped_stats;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TodayFishingSummary {
    /// Confirmed catch total across all sessions recorded on the requested game day.
    Count(u64),
    /// Resolved account has no fishing sessions recorded on the requested game day.
    NoRecords,
    /// Multiple accounts exist without an active or selected account.
    MultipleAccounts,
    /// No account or fishing ledger exists yet.
    NoAccount,
    /// Failed to read or validate the account index or fishing ledger.
    Unavailable,
}

/// Read-only summary of today's fishing catches for Bot `/status`, reusing the
/// same account resolution and ledger validation rules as `/summary`.
pub fn read_today_fishing_summary(
    root: &Path,
    selected: Option<&str>,
    game_day: &str,
) -> TodayFishingSummary {
    let Ok(account) = resolve(root, selected) else {
        return TodayFishingSummary::Unavailable;
    };
    let key = match (account.source, account.account_key.as_deref()) {
        (Source::Multiple, _) => return TodayFishingSummary::MultipleAccounts,
        (Source::Missing, _) => return TodayFishingSummary::NoAccount,
        (_, Some(key)) => key,
        (_, None) => return TodayFishingSummary::Unavailable,
    };
    let Ok(response) = read_scoped_stats(root, key, Some(&account)) else {
        return TodayFishingSummary::Unavailable;
    };
    if response["accounts"]
        .as_array()
        .is_none_or(|accounts| accounts.is_empty())
    {
        return TodayFishingSummary::Unavailable;
    }
    let Some(days) = response["stats"]["days"].as_object() else {
        return TodayFishingSummary::NoRecords;
    };
    let Some(sessions) = days
        .get(game_day)
        .and_then(|day| day.get("sessions"))
        .and_then(Value::as_array)
    else {
        return TodayFishingSummary::NoRecords;
    };
    if sessions.is_empty() {
        return TodayFishingSummary::NoRecords;
    }
    let mut total = 0u64;
    for session in sessions {
        let Some(catches) = session.get("catches").and_then(Value::as_u64) else {
            return TodayFishingSummary::Unavailable;
        };
        let Some(sum) = total.checked_add(catches) else {
            return TodayFishingSummary::Unavailable;
        };
        total = sum;
    }
    TodayFishingSummary::Count(total)
}

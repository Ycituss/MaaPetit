//! Fixed game server offsets, independent of the host's timezone and DST.
use chrono::{DateTime, Duration, Utc};

pub fn server_hours(server: Option<&str>) -> i64 {
    match server {
        Some("us") => -5,
        Some("eu") => 1,
        _ => 8,
    }
}

/// The in-game day changes at 06:00 server time.
pub fn game_day(now: DateTime<Utc>, server: Option<&str>) -> String {
    (now + Duration::hours(server_hours(server) - 6))
        .format("%Y-%m-%d")
        .to_string()
}

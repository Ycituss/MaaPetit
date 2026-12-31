//! Account journals, fishing history and redemption catalogs shared by both transports.
mod reading;
mod account_files;
mod account_records;
mod account_rules;
mod account_state;
mod backpack;
mod bot_stats;
mod bot_today;
mod cooking;
mod entries;
mod fishing_report;
mod fishing_stats;
mod harvest_stats;
mod ingredient_groups;
mod ledger;
mod lock;
mod marks;
mod materials;
mod neighbors;
mod redeem_codes;
mod report_stats;
mod scan_reports;
mod sessions;
mod stats_query;
mod wishlist;

pub use account_records::{
    AccountRecord, AccountRecordError, get_account_record, update_account_record,
};
pub use account_state::get_account_state;
pub use bot_stats::{resolve_bot_stats_account, BotStatsAccount};
pub use bot_today::{read_today_fishing_summary, TodayFishingSummary};
pub use fishing_report::{fishing_report_stats, fishing_report_totals};
pub use fishing_stats::{
    build_fishing_stats_readonly, clear_fishing_stats, get_fishing_stats,
    get_bot_fishing_stats_readonly, get_fishing_stats_readonly, island_fishing_keys,
};
pub use harvest_stats::{
    build_harvest_stats_readonly, build_harvest_stats_response, clear_harvest_stats,
    get_harvest_stats, island_harvest_keys, island_harvest_session,
};
pub use redeem_codes::{get_redeem_codes_state, set_redeem_code_status};
pub use report_stats::{FishingMetric, FishingReportStats, FishingStop};
pub use scan_reports::{keep_reports_left_over, keep_scan_report, read_scan_report, ScanReport, ScanReportError, Taken};
pub use sessions::{FishingRun, track_fishing_run};
pub use stats_query::{delete_stats_account, get_neighbor_stats, update_neighbor_stats, NeighborEdit};

/// Reserve a new directory atomically even when tests share a process or a PID is reused.
#[cfg(test)]
fn make_temp_root(tag: &str) -> std::path::PathBuf {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    loop {
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("obsyc-account-{tag}-{pid}-{id}"));
        match std::fs::create_dir(&path) {
            Ok(()) => return path,
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(err) => panic!("cannot reserve test directory: {err}"),
        }
    }
}

/// As long as this is kept, the file can be read but not replaced.
#[cfg(all(test, windows))]
fn hold(path: &std::path::Path) -> std::fs::File {
    use std::os::windows::fs::OpenOptionsExt;
    const FILE_SHARE_READ: u32 = 1;
    let mut options = std::fs::OpenOptions::new();
    options.read(true).share_mode(FILE_SHARE_READ).open(path).unwrap()
}

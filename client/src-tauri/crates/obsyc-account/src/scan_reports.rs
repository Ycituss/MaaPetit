//! What a task of the agent reports to a file in `cache/` while it scans the game or works in it
//! (`layers/l4/task_report.py`).
//!
//! The clients follow the log in it. What was found the host puts into the records as soon as the task
//! has ended, before the next one of the queue starts (`keep_scan_report`). So nothing depends on a page:
//! the one that started the scan may have been closed or loaded again, and a task out of the queue or from a schedule
//! never had one. The host then writes into the report what became of it (`Kept`, or why not), for whoever shows it.
//!
//! It can go down between the two, or not get to write the receipt. So the record itself says which scan it took in
//! last, in the same write as what that found, and no scan goes into it a second time (`Found::open`). A report that
//! was left by a host before this one is looked at once, at the start, and only as long as nothing was changed since.
//! No record says of a scan that was stopped or refused that it is over. So a receipt that its report cannot take, for somebody
//! else has that open, is kept in a file of its own until it can (`Unwritten`), and goes before whatever the report holds.
//! When that file is damaged, any report that was left over may be of a scan that was stopped: none of them is taken in any more.
//! Scans are told apart by their session, so whoever starts one gives it a session of its own: a page, or the host for one
//! that comes without (`with_session` in `obsyc-obsyc`).
use std::path::Path;

use obsyc_storage::{get_app_data_dir, write_atomic};
use serde::Deserialize;
use serde_json::{json, Map, Value};

use super::reading::{Found, Kept, NotKept, BAD_REPORT};
use super::account_files::stamp;
use super::{backpack, cooking, neighbors};

const MAX_SCAN_REPORT_BYTES: u64 = 4 * 1024 * 1024;
/// How often a report is read, and its receipt written, when somebody else has the file open just then, like a virus scanner.
const MAX_SCAN_REPORT_ATTEMPTS: usize = 8;

macro_rules! scan_reports {
    ($($report:ident => $source:expr,)+) => {
        /// A report of a task. The clients ask for it by this name in kebab case.
        #[derive(Clone, Copy, Debug, Deserialize)]
        #[serde(rename_all = "kebab-case")]
        pub enum ScanReport {
            $($report,)+
        }

        impl ScanReport {
            const ALL: &'static [Self] = &[$(Self::$report,)+];

            /// Its file, what it is called in an error, and how what it found gets into the records, with what counts of a scan
            /// that did not succeed: `None` where the page that started the task still sees to that.
            fn source(self) -> (&'static str, &'static str, Option<(Keep, Counts)>) {
                match self {
                    $(Self::$report => $source,)+
                }
            }
        }
    };
}

// A new scan is a line here, and `Keep` in the module of the record it fills.
scan_reports! {
    AlbumSync => ("album-sync.json", "图鉴同步", None),
    BagScan => ("bag-scan.json", "背包扫描", Some((backpack::keep_scan, Counts::InPart))),
    CraftQueue => ("craft-queue.json", "家具制作", None),
    InventoryScan => ("inventory-scan.json", "库存扫描", Some((backpack::keep_ingredients, Counts::InPart))),
    NeighborScan => ("neighbor-scan.json", "友邻喜好扫描", Some((neighbors::keep_scan, Counts::Whole))),
    RecipeScan => ("recipe-scan.json", "菜谱扫描", Some((cooking::keep_recipes, Counts::InPart))),
}

type Keep = fn(&Path, Found) -> Result<Kept, NotKept>;

/// What a scan that failed, or whose agent went down with it, has read until then.
#[derive(Clone, Copy, PartialEq)]
enum Counts {
    /// It is saved, as long as the game showed whose it was.
    InPart,
    /// It is not: nothing is, unless the scan succeeded.
    Whole,
}

/// What the host goes by in every report it keeps.
#[derive(Deserialize)]
struct Report {
    session: String,
    status: String,
    account: Option<String>,
    account_certain: bool,
    started_at: String,
    #[serde(flatten)]
    fields: Map<String, Value>,
}

/// What else is in every one, for the clients. `kept` is null until the host has seen to it, and missing where a
/// page does.
const FOR_CLIENTS: [&str; 2] = ["lines", "kept"];

/// The end of a task that a page started: the session it reports under, and whether the player stopped it.
type End<'a> = (&'a str, bool);

/// What became of the finds, for whoever has to pass it on.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Taken {
    /// Something is in a record that was not there before.
    pub saved: bool,
    /// What was not saved, and why, for the log of the run: out of the queue no page asks for the receipt.
    pub lost: Option<String>,
}

/// Put into the record what the task found that has just ended.
pub fn keep_scan_report(session: &str, stopped: bool) -> Taken {
    get_app_data_dir().map_or_else(|_| Taken::default(), |root| keep_in(&root, Some((session, stopped))))
}

/// The same for what tasks left that had ended before the host started: the last one may have gone down before it came
/// to that. To be called once, at the start.
pub fn keep_reports_left_over() -> Taken {
    get_app_data_dir().map_or_else(|_| Taken::default(), |root| keep_in(&root, None))
}

fn keep_in(root: &Path, end: Option<End>) -> Taken {
    let mut unwritten = match Unwritten::read(root) {
        Ok(unwritten) => unwritten,
        Err(error) => {
            log::warn!("{error}");
            if end.is_none() {
                return Taken::default(); // it may say of any report that was left over that it was stopped
            }
            Unwritten::unknown()
        }
    };
    if unwritten.noted.contains_key(Unwritten::OTHERS) {
        log::warn!("扫描回执读不出来，以前留下的扫描不再收下");
    }
    let mut all = Taken::default();
    for report in ScanReport::ALL {
        let Taken { saved, lost } = report.keep_in(root, end, &mut unwritten); // every one is seen to, whatever became of the one before
        all = Taken { saved: all.saved || saved, lost: all.lost.or(lost) };
    }
    if let Err(error) = unwritten.save(root) {
        log::warn!("没有写进扫描报告的结果也没能另外记下：{error}");
    }
    all
}

/// The receipts that could not be written into their reports, by session, in a file beside them. The clients get them from here.
#[derive(Default)]
struct Unwritten {
    noted: Map<String, Value>,
    /// Those that are still not in their report.
    left: Map<String, Value>,
    /// Some report may still need what was noted before: it could not be read, or it waits and nobody can say what was noted of it.
    needed: bool,
}

impl Unwritten {
    const FILE: &str = "scan-receipts.json";
    /// Stands for the session of every report that was left over and is not named.
    const OTHERS: &str = "others";

    /// Nobody can say what is noted.
    fn unknown() -> Self {
        let doubt = NotKept::from("停止记录已损坏，无法确认这次扫描是否已经停止，没有再收下它的结果。");
        Self { noted: Map::from_iter([(Self::OTHERS.to_string(), json!(doubt))]), ..Self::default() }
    }

    /// An error only when it can be read later. One that is damaged says as much as one that nobody can read.
    fn read(root: &Path) -> Result<Self, ScanReportError> {
        let file = match read_scan_report_file(&root.join("cache").join(Self::FILE), "扫描回执") {
            Ok(None) => return Ok(Self::default()),
            Ok(Some(file)) => file,
            Err(ScanReportError::InvalidData(_)) => Value::Null,
            Err(error) => return Err(error),
        };
        let receipts = file.as_object().filter(|noted| noted.values().all(|kept| kept["outcome"].is_string()));
        Ok(receipts.map_or_else(Self::unknown, |noted| Self { noted: noted.clone(), ..Self::default() }))
    }

    fn save(self, root: &Path) -> std::io::Result<()> {
        let path = root.join("cache").join(Self::FILE);
        if self.needed && self.left.is_empty() {
            return Ok(()); // the file says all of it, also when nobody can read it
        }
        let mut noted = if self.needed { self.noted } else { Map::new() };
        noted.extend(self.left);
        if !noted.is_empty() {
            return write_receipt(&path, &Value::Object(noted));
        }
        std::fs::remove_file(path).or_else(|error| if error.kind() == std::io::ErrorKind::NotFound { Ok(()) } else { Err(error) })
    }
}

impl ScanReport {
    /// `end`: only the report of this task; without one, whichever was left over. One whose receipt is among the `unwritten` gets it in any
    /// case. Of its own task the host knows by itself whether it was stopped, so that one is seen to whatever was noted of others.
    fn keep_in(self, root: &Path, end: Option<End>, unwritten: &mut Unwritten) -> Taken {
        let (file, label, Some((keep, counts))) = self.source() else {
            return Taken::default();
        };
        let path = root.join("cache").join(file);
        // A report of an earlier version, which a page has seen to, has no such field.
        let waits = |report: &Value| report.get("kept") == Some(&Value::Null);
        let meant = |report: &Value| end.is_none_or(|(session, _)| report["session"] == session);
        let mut written = match read_scan_report_file(&path, label) {
            Ok(Some(written)) if waits(&written) => written,
            Ok(_) => return Taken::default(),
            Err(error) => {
                log::warn!("{error}");
                if let ScanReportError::Io(_) = error {
                    unwritten.needed = true;
                    // It may be the one of this task, and a host that can read it is to know then that the player stopped that.
                    if let Some((session, true)) = end {
                        unwritten.left.insert(session.to_string(), json!(NotKept::Stopped));
                    }
                }
                return Taken::default();
            }
        };
        let session = written["session"].as_str().unwrap_or_default().to_string();
        let mut taken = Taken::default();
        let others = unwritten.noted.get(Unwritten::OTHERS);
        if let Some(kept) = unwritten.noted.get(&session).or(others.filter(|_| end.is_none())) {
            written["kept"] = kept.clone();
        } else if meant(&written) {
            let kept = keep_report(root, &path, written.clone(), (keep, counts), end);
            taken.saved = kept.is_ok();
            taken.lost = match &kept {
                Ok(kept) => kept.lost().map(|parts| format!("{label}只存下了一部分：{parts}")),
                Err(why) => why.lost().map(|why| format!("{label}的结果没有存下来：{why}")),
            };
            if let Some(lost) = &taken.lost {
                log::warn!("{lost}");
            }
            written["kept"] = kept.as_ref().map_or_else(|why| json!(why), |kept| json!(kept));
        } else {
            unwritten.needed |= others.is_some();
            return taken;
        }
        if let Err(error) = write_receipt(&path, &written) {
            log::warn!("{label}缓存没有更新：{error}");
            unwritten.left.insert(session, written["kept"].take());
        }
        taken
    }
}

/// The host runs one task at a time, so no scan is under way when a report that still says so gets here: the agent went down with it.
fn keep_report(root: &Path, path: &Path, written: Value, (keep, counts): (Keep, Counts), end: Option<End>) -> Result<Kept, NotKept> {
    let mut report: Report = serde_json::from_value(written).map_err(|_| BAD_REPORT)?;
    if end.is_some_and(|(_, stopped)| stopped) || report.status == "stopped" {
        return Err(NotKept::Stopped);
    }
    let Some(account) = report.account else {
        return Err(NotKept::Nothing); // it ended before anything was looked at
    };
    let broke_off = report.status != "succeeded";
    if broke_off && counts == Counts::Whole {
        return Err(NotKept::Nothing);
    }
    report.fields.retain(|name, _| !FOR_CLIENTS.contains(&name.as_str()));
    let last_written = std::fs::metadata(path).and_then(|file| file.modified());
    let over_at = last_written.map_or_else(|_| report.started_at.clone(), stamp);
    keep(root, Found {
        session: report.session,
        account,
        certain: report.account_certain,
        since: report.started_at,
        broke_off,
        left_at: end.is_none().then_some(over_at),
        fields: report.fields,
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScanReportError {
    InvalidSession,
    Io(String),
    InvalidData(String),
}

impl std::fmt::Display for ScanReportError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidSession => f.write_str("扫描会话无效"),
            Self::Io(msg) | Self::InvalidData(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for ScanReportError {}

fn valid_scan_session(session: &str) -> bool {
    session.len() == 32
        && session
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

#[cfg(windows)]
fn is_transient_sharing_error(err: &std::io::Error) -> bool {
    err.kind() == std::io::ErrorKind::PermissionDenied
        || matches!(err.raw_os_error(), Some(5 | 32))
}

#[cfg(not(windows))]
fn is_transient_sharing_error(_err: &std::io::Error) -> bool {
    false
}

/// The report with its receipt, or those that are not in one yet.
fn write_receipt(path: &Path, written: &Value) -> std::io::Result<()> {
    let mut attempt = 1;
    loop {
        match write_atomic(path, written.to_string()) {
            Err(error) if attempt < MAX_SCAN_REPORT_ATTEMPTS && is_transient_sharing_error(&error) => {
                std::thread::sleep(std::time::Duration::from_millis(20 * attempt as u64));
                attempt += 1;
            }
            done => return done,
        }
    }
}

fn read_scan_report_file(path: &Path, label: &str) -> Result<Option<Value>, ScanReportError> {
    use std::io::Read as _;

    for attempt in 0..MAX_SCAN_REPORT_ATTEMPTS {
        match std::fs::File::open(path) {
            Ok(file) => {
                let mut buf = Vec::new();
                match file.take(MAX_SCAN_REPORT_BYTES + 1).read_to_end(&mut buf) {
                    Ok(_) => {
                        if buf.len() as u64 > MAX_SCAN_REPORT_BYTES {
                            return Err(ScanReportError::InvalidData(format!(
                                "{label}缓存文件过大"
                            )));
                        }
                        match serde_json::from_slice::<Value>(&buf) {
                            Ok(value) => return Ok(Some(value)),
                            Err(_) if attempt + 1 < MAX_SCAN_REPORT_ATTEMPTS => {
                                std::thread::sleep(std::time::Duration::from_millis(
                                    20 * (attempt as u64 + 1),
                                ));
                            }
                            Err(_) => {
                                return Err(ScanReportError::InvalidData(format!(
                                    "{label}缓存格式无效"
                                )));
                            }
                        }
                    }
                    Err(err)
                        if is_transient_sharing_error(&err)
                            && attempt + 1 < MAX_SCAN_REPORT_ATTEMPTS =>
                    {
                        std::thread::sleep(std::time::Duration::from_millis(
                            20 * (attempt as u64 + 1),
                        ));
                    }
                    Err(err) if is_transient_sharing_error(&err) => {
                        return Err(ScanReportError::Io(format!(
                            "{label}缓存正被占用，请稍后重试"
                        )));
                    }
                    Err(_) => {
                        return Err(ScanReportError::Io(format!("无法读取{label}缓存")));
                    }
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(err)
                if is_transient_sharing_error(&err)
                    && attempt + 1 < MAX_SCAN_REPORT_ATTEMPTS =>
            {
                std::thread::sleep(std::time::Duration::from_millis(
                    20 * (attempt as u64 + 1),
                ));
            }
            Err(err) if is_transient_sharing_error(&err) => {
                return Err(ScanReportError::Io(format!(
                    "{label}缓存正被占用，请稍后重试"
                )));
            }
            Err(_) => {
                return Err(ScanReportError::Io(format!("无法读取{label}缓存")));
            }
        }
    }
    Err(ScanReportError::Io(format!("无法读取{label}缓存")))
}

fn read_scan_report_from_dir(
    data_dir: &Path,
    report: ScanReport,
    session: Option<&str>,
) -> Result<Option<Value>, ScanReportError> {
    let (file, label, _) = report.source();
    let value = read_scan_report_file(&data_dir.join("cache").join(file), label)?;
    Ok(value.filter(|value| session.is_none_or(|session| value["session"] == session)).map(|value| with_receipt(data_dir, value)))
}

fn with_receipt(data_dir: &Path, mut report: Value) -> Value {
    if report.get("kept") == Some(&Value::Null) {
        let unwritten = Unwritten::read(data_dir).unwrap_or_default();
        report["kept"] = report["session"].as_str().and_then(|session| unwritten.noted.get(session)).cloned().unwrap_or_default();
    }
    report
}

/// 读取与当前会话匹配的扫描报告（桌面端与 Web API 共用）。不写会话时是最近一次的：没有发起扫描的页面也能接着看。
pub async fn read_scan_report(
    report: ScanReport,
    session: Option<String>,
) -> Result<Option<Value>, ScanReportError> {
    tokio::task::spawn_blocking(move || {
        if session.as_deref().is_some_and(|session| !valid_scan_session(session)) {
            return Err(ScanReportError::InvalidSession);
        }
        let data_dir =
            get_app_data_dir().map_err(|_| ScanReportError::Io("无法定位数据目录".into()))?;
        read_scan_report_from_dir(&data_dir, report, session.as_deref())
    })
    .await
    .map_err(|_| ScanReportError::Io(format!("读取{}缓存任务失败", report.source().1)))?
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::account_records::AccountRecord;
    use crate::make_temp_root;

    #[test]
    fn scan_session_validation_requires_32_lowercase_hex_chars() {
        assert!(valid_scan_session("0123456789abcdef0123456789abcdef"));
        assert!(!valid_scan_session("0123456789abcdef0123456789ABCDEF"));
        assert!(!valid_scan_session(""));
        assert!(!valid_scan_session("short"));
        assert!(!valid_scan_session("../etc/passwd0123456789abcdef012"));
        assert!(!valid_scan_session("zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz"));
    }

    #[test]
    fn read_scan_report_filters_by_matching_session() {
        let dir = make_temp_root("scan_report_filter");
        let cache_dir = dir.join("cache");
        std::fs::create_dir_all(&cache_dir).unwrap();
        let session = "a1b2c3d4e5f60718293a4b5c6d7e8f90";
        let other = "00000000000000000000000000000000";

        // Missing cache file returns Ok(None).
        assert!(
            read_scan_report_from_dir(&dir, ScanReport::AlbumSync, Some(session))
                .unwrap()
                .is_none()
        );

        std::fs::write(
            cache_dir.join("album-sync.json"),
            serde_json::to_string(&json!({
                "session": session,
                "status": "succeeded",
                "lines": ["done"],
                "results": { "fish": { "count": 1, "names": ["草鱼"] } }
            }))
            .unwrap(),
        )
        .unwrap();

        let matched = read_scan_report_from_dir(&dir, ScanReport::AlbumSync, Some(session)).unwrap();
        // A page that did not start it does not know the session.
        assert_eq!(read_scan_report_from_dir(&dir, ScanReport::AlbumSync, None).unwrap(), matched);
        assert!(matched.is_some());
        assert_eq!(matched.unwrap()["status"], "succeeded");
        assert!(
            read_scan_report_from_dir(&dir, ScanReport::AlbumSync, Some(other))
                .unwrap()
                .is_none()
        );
        // The album's report is not the backpack's.
        assert!(
            read_scan_report_from_dir(&dir, ScanReport::BagScan, Some(session))
                .unwrap()
                .is_none()
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn every_scan_report_has_its_own_file_and_name() {
        let dir = make_temp_root("scan_report_names");
        let cache_dir = dir.join("cache");
        std::fs::create_dir_all(&cache_dir).unwrap();
        let session = "a1b2c3d4e5f60718293a4b5c6d7e8f90";
        for (report, file, label) in [
            (ScanReport::AlbumSync, "album-sync.json", "图鉴同步"),
            (ScanReport::BagScan, "bag-scan.json", "背包扫描"),
            (ScanReport::NeighborScan, "neighbor-scan.json", "友邻喜好扫描"),
            (ScanReport::CraftQueue, "craft-queue.json", "家具制作"),
            (ScanReport::InventoryScan, "inventory-scan.json", "库存扫描"),
            (ScanReport::RecipeScan, "recipe-scan.json", "菜谱扫描"),
        ] {
            let read = || read_scan_report_from_dir(&dir, report, Some(session));
            // None of the files written for the reports before is taken for this one.
            assert_eq!(read(), Ok(None), "{file}");
            let path = cache_dir.join(file);
            std::fs::write(&path, json!({ "session": session }).to_string()).unwrap();
            assert_eq!(read(), Ok(Some(json!({ "session": session }))));
            std::fs::write(&path, vec![b' '; MAX_SCAN_REPORT_BYTES as usize + 1]).unwrap();
            assert_eq!(read().unwrap_err().to_string(), format!("{label}缓存文件过大"));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn read_scan_report_sanitizes_corrupt_and_oversized_files() {
        let dir = make_temp_root("scan_report_bounds");
        let cache_dir = dir.join("cache");
        std::fs::create_dir_all(&cache_dir).unwrap();
        let session = "a1b2c3d4e5f60718293a4b5c6d7e8f90";
        let path = cache_dir.join("album-sync.json");

        // Corrupt JSON returns InvalidData without leaking host paths.
        std::fs::write(&path, b"{not-json").unwrap();
        let err = read_scan_report_from_dir(&dir, ScanReport::AlbumSync, Some(session)).unwrap_err();
        assert!(matches!(err, ScanReportError::InvalidData(_)));
        assert_eq!(err.to_string(), "图鉴同步缓存格式无效");

        // Oversized (> 4 MiB) payload is rejected cleanly.
        let oversized = vec![b' '; MAX_SCAN_REPORT_BYTES as usize + 16];
        std::fs::write(&path, oversized).unwrap();
        let err = read_scan_report_from_dir(&dir, ScanReport::AlbumSync, Some(session)).unwrap_err();
        assert!(matches!(err, ScanReportError::InvalidData(_)));

        let _ = std::fs::remove_dir_all(&dir);
    }

    const ACCOUNT: &str = "CN:100000001";

    /// What the agent left of a scan of the neighbors.
    fn report(status: &str, results: Value) -> Value {
        json!({
            "session": "a1b2c3d4e5f60718293a4b5c6d7e8f90", "status": status, "lines": ["..."], "account": ACCOUNT,
            "account_certain": true, "started_at": "2026-12-24T09:59:00Z", "kept": null, "results": results, "settled": {},
        })
    }

    fn write(root: &Path, report: &Value) -> std::path::PathBuf {
        let path = root.join("cache/neighbor-scan.json");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, report.to_string()).unwrap();
        path
    }

    fn found(love: Value) -> Value {
        json!({ "heyu": { "love": love } })
    }

    fn recorded(root: &Path) -> Value {
        let file = std::fs::read(root.join("config/neighbors/CN/100000001.json"));
        file.map_or(Value::Null, |file| serde_json::from_slice(&file).unwrap())
    }

    #[test]
    fn whatever_a_scan_read_goes_to_the_account_it_read_and_is_taken_in_once() {
        let other = "CN:100000002";
        for report in ScanReport::ALL {
            // The record it fills, something that it finds, and how the player takes that back
            let (record, finds, undone) = match report {
                ScanReport::BagScan => (AccountRecord::backpack, json!({ "results": backpack_scan(FIRST, 5, 6)["results"] }), json!({ "1128": [0], "41001": null })),
                ScanReport::InventoryScan => (AccountRecord::backpack, json!({ "whole": true, "items": { "30161": [7] }, "unresolved": [] }), json!({ "30161": [1] })),
                ScanReport::NeighborScan => (
                    AccountRecord::neighbors, json!({ "results": found(json!({ "2010075": true })), "settled": {} }), json!({ "found": found(json!({ "2010075": null })) }),
                ),
                ScanReport::RecipeScan => (AccountRecord::cooking, json!({ "cooking_level": 5, "unlocked": { "时鱼汤": 2 }, "locked": [] }), json!({ "recipes": { "时鱼汤": null } })),
                ScanReport::AlbumSync | ScanReport::CraftQueue => {
                    assert!(report.source().2.is_none(), "{report:?} is kept: say here what it finds");
                    continue;
                }
            };
            let root = make_temp_root("scan_whose_record");
            sign_in(&root, other);
            let (keep, _) = report.source().2.unwrap();
            let scan = |account: &str| Found::now(account, true, finds.as_object().unwrap().clone());
            // Whose record all of it is in, and whether that is the one in use
            let keep = |scan: Found| {
                let receipt = json!(keep(&root, scan)?);
                Ok::<_, NotKept>(["account", "in_use", "unsaved"].map(|name| receipt[name].clone()))
            };
            let saved = |account: &str, in_use: bool| Ok([json!(account), json!(in_use), json!([])]);
            let without_accounts = |mut told: Value| { told.as_object_mut().unwrap().remove("accounts"); told };
            let held = |account: &str| without_accounts(record.read(&root, Some(account)).unwrap());
            let nothing = held(other);
            assert_eq!(keep(scan(ACCOUNT)), saved(ACCOUNT, false), "{report:?}");
            assert_eq!(held(other), nothing, "{report:?}");
            assert_eq!(keep(scan(other)), saved(other, true), "{report:?}");
            assert!(["", "CN:x", "../x"].into_iter().all(|key| keep(scan(key)).is_err()), "{report:?}");
            // Whoever took it in did not come to write the receipt, and the player has changed the record since.
            let (first, mut again) = (scan(ACCOUNT), scan(ACCOUNT));
            again.session.clone_from(&first.session);
            keep(first).unwrap();
            let changed = without_accounts(record.update(&root, ACCOUNT, undone.as_object().unwrap()).unwrap());
            assert_eq!(keep(again), saved(ACCOUNT, false), "{report:?}");
            assert_eq!(held(ACCOUNT), changed, "{report:?}");
            std::fs::remove_dir_all(root).unwrap();
        }
    }

    #[test]
    fn what_was_found_is_kept_once_without_any_page() {
        let root = make_temp_root("scan_report_kept");
        let written = report("succeeded", found(json!({ "2010075": true })));
        let path = write(&root, &written);
        let read_at = std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_798_156_800);
        std::fs::File::options().write(true).open(&path).unwrap().set_modified(read_at).unwrap();
        // It may have been read long before: the host was closed in between.
        assert_eq!(keep_in(&root, None), Taken { saved: true, lost: None });
        assert_eq!(recorded(&root)["found"], found(json!({ "2010075": true })));
        let mut told = written.clone();
        told["kept"] = json!({ "outcome": "saved", "account": ACCOUNT, "in_use": true, "unsaved": [] });
        let session = written["session"].as_str().unwrap();
        let read = || read_scan_report_from_dir(&root, ScanReport::NeighborScan, Some(session)).unwrap();
        assert_eq!(read(), Some(told.clone()));
        // The player has changed the record since. No other task that ends brings the scan back.
        std::fs::remove_file(root.join("config/neighbors/CN/100000001.json")).unwrap();
        assert_eq!([keep_in(&root, Some((FIRST, false))), keep_in(&root, None)], [Taken::default(), Taken::default()]);
        assert_eq!((recorded(&root), read()), (Value::Null, Some(told)));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn what_was_read_before_a_scan_broke_off_counts_but_nothing_after_a_stop() {
        let kept = |status: &str, stopped: bool| {
            let root = make_temp_root("scan_report_broken_off");
            let mut scan = backpack_scan(FIRST, 5, 6);
            scan["status"] = json!(status);
            write_scan(&root, &scan);
            a_task_ends(&root, FIRST, stopped);
            let outcome = (receipt(&root, ScanReport::BagScan, FIRST)["outcome"].clone(), held(&root)[0].is_null());
            std::fs::remove_dir_all(root).unwrap();
            outcome
        };
        assert_eq!(kept("failed", false), (json!("saved"), false));
        // The agent went down, and nobody wrote the end.
        assert_eq!(kept("running", false), (json!("saved"), false));
        for (status, stopped) in [("stopped", false), ("running", true), ("succeeded", true)] {
            assert_eq!(kept(status, stopped), (json!("stopped"), true), "{status}");
        }
    }

    #[test]
    fn a_scan_of_the_neighbors_counts_only_when_it_succeeded() {
        for (status, stopped, outcome) in [
            ("failed", false, "nothing"), ("running", false, "nothing"), ("stopped", false, "stopped"), ("running", true, "stopped"), ("succeeded", false, "saved"),
        ] {
            for restarted in [false, true].into_iter().filter(|restarted| !(stopped && *restarted)) {
                let root = make_temp_root("scan_neighbors_whole");
                let known = json!({ "found": found(json!({ "2010075": false, "2289": true })), "settled": { "tika": true } });
                AccountRecord::neighbors.update(&root, ACCOUNT, known.as_object().unwrap()).unwrap();
                let mut scan = report(status, found(json!({ "2010075": true })));
                scan["started_at"] = json!("9999-12-31T00:00:00Z"); // after that was known
                let path = write(&root, &scan);
                let over_at = std::time::SystemTime::now() + std::time::Duration::from_secs(3600);
                std::fs::File::options().write(true).open(path).unwrap().set_modified(over_at).unwrap();
                let file = || std::fs::read(root.join("config/neighbors/CN/100000001.json")).unwrap();
                let before = file();
                let taken = keep_in(&root, (!restarted).then_some((FIRST, stopped)));
                assert_eq!(receipt(&root, ScanReport::NeighborScan, FIRST)["outcome"], outcome, "{status}, {restarted}");
                assert_eq!((taken, file() == before), (Taken { saved: outcome == "saved", lost: None }, outcome != "saved"), "{status}, {restarted}");
                let now_known = json!({ "2010075": outcome == "saved", "2289": true });
                assert_eq!(recorded(&root)["found"], found(now_known), "{status}, {restarted}");
                std::fs::remove_dir_all(root).unwrap();
            }
        }
    }

    #[test]
    fn a_report_says_why_nothing_of_it_is_in_the_record() {
        let root = make_temp_root("scan_report_refused");
        let outcome = |report: &Value| {
            let path = write(&root, report);
            let lost = keep_in(&root, Some((FIRST, false))).lost;
            let told: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
            let outcome = told.get("kept").map(|kept| kept["outcome"].clone());
            assert_eq!(lost.is_some(), outcome.as_ref().is_some_and(|outcome| outcome == "failed"), "{lost:?}");
            outcome
        };
        let changed = |field: &str, value: Value| {
            let mut report = report("succeeded", found(json!({ "2010075": true })));
            report[field] = value;
            report
        };
        assert_eq!(outcome(&changed("account", Value::Null)), Some(json!("nothing")));
        assert_eq!(outcome(&changed("results", json!({}))), Some(json!("nothing")));
        assert_eq!(outcome(&changed("account", json!("CN:x"))), Some(json!("failed")));
        // What does not read in it may be the account itself.
        write(&root, &changed("account", json!(100000001)));
        let lost = keep_in(&root, Some((FIRST, false))).lost;
        assert_eq!(lost.as_deref(), Some("友邻喜好扫描的结果没有存下来：扫描报告格式无效。"));
        write(&root, &changed("settled", json!("CN:100000001")));
        let lost = keep_in(&root, Some((FIRST, false))).lost;
        assert_eq!(lost.as_deref(), Some("友邻喜好扫描的结果没有存下来：扫描报告格式无效。"));
        // A field that only the agent knows, or one it no longer writes.
        assert_eq!(outcome(&changed("moved", json!({}))), Some(json!("failed")));
        let mut old = report("succeeded", found(json!({ "2010075": true })));
        old.as_object_mut().unwrap().remove("settled");
        assert_eq!(outcome(&old), Some(json!("failed")));
        // The page of an earlier version has seen to this one.
        old.as_object_mut().unwrap().remove("kept");
        assert_eq!(outcome(&old), None);
        assert_eq!(recorded(&root), Value::Null);
        std::fs::remove_dir_all(root).unwrap();
    }

    // ── from the scan to the record, whatever goes wrong in between ─────────
    const FIRST: &str = "a1b2c3d4e5f60718293a4b5c6d7e8f90";
    const SECOND: &str = "0123456789abcdef0123456789abcdef";

    fn a_task_ends(root: &Path, session: &str, stopped: bool) {
        keep_in(root, Some((session, stopped)));
    }

    fn the_host_starts(root: &Path) {
        keep_in(root, None);
    }

    /// What the agent left of a scan of the backpack: 布艺小方凳, and 三色锦鲤 of one star.
    fn backpack_scan(session: &str, chairs: u64, carps: u64) -> Value {
        json!({
            "session": session, "status": "succeeded", "lines": ["..."], "account": ACCOUNT, "account_certain": true, "kept": null,
            "started_at": "2026-12-24T09:59:00Z",
            "results": {
                "furniture": { "cells": 1, "unknown": 0, "items": [{ "id": 1128, "name": "", "count": chairs }] },
                "creatures": { "cells": 1, "unknown": 0, "items": [{ "id": 41001, "name": "", "count": carps, "stars": 1 }] },
            },
        })
    }

    fn write_scan(root: &Path, report: &Value) -> std::path::PathBuf {
        let path = root.join("cache/bag-scan.json");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, report.to_string()).unwrap();
        path
    }

    fn receipt(root: &Path, report: ScanReport, session: &str) -> Value {
        read_scan_report_from_dir(root, report, Some(session)).unwrap().unwrap()["kept"].clone()
    }

    fn type_in(root: &Path, changes: Value) {
        AccountRecord::backpack.update(root, ACCOUNT, changes.as_object().unwrap()).unwrap();
    }

    /// How many the client is told of 布艺小方凳 and 三色锦鲤 of one star.
    fn held(root: &Path) -> [Value; 2] {
        let told = AccountRecord::backpack.read(root, Some(ACCOUNT)).unwrap();
        ["1128", "41001"].map(|id| told["inventory"]["items"][id]["levels"][0]["count"].clone())
    }

    #[test]
    fn a_scan_whose_receipt_was_not_written_is_not_taken_in_again() {
        let root = make_temp_root("scan_twice");
        let scan = backpack_scan(FIRST, 5, 6);
        write_scan(&root, &scan);
        a_task_ends(&root, FIRST, false);
        assert_eq!(held(&root), [json!(5), json!(6)]);
        write_scan(&root, &scan); // as if nobody could write into it
        type_in(&root, json!({ "1128": [9], "41001": [2, 0, 0] }));
        a_task_ends(&root, SECOND, false);
        assert_eq!(held(&root), [json!(9), json!(2)], "after another task");
        the_host_starts(&root);
        assert_eq!(held(&root), [json!(9), json!(2)], "after a restart");
        assert_eq!(receipt(&root, ScanReport::BagScan, FIRST)["outcome"], "saved");
        std::fs::remove_dir_all(root).unwrap();
    }

    /// Nobody can put another file in its place as long as somebody reads it, like a virus scanner.
    #[cfg(windows)]
    #[test]
    fn a_page_hears_what_became_of_a_scan_whose_receipt_cannot_be_written() {
        use std::os::windows::fs::OpenOptionsExt;
        let root = make_temp_root("scan_no_receipt");
        let path = write_scan(&root, &backpack_scan(FIRST, 5, 6));
        let reader = std::fs::File::options().read(true).share_mode(1).open(&path).unwrap();
        a_task_ends(&root, FIRST, false);
        drop(reader);
        let written: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        assert_eq!(written["kept"], Value::Null);
        assert_eq!(receipt(&root, ScanReport::BagScan, FIRST)["outcome"], "saved");
        std::fs::remove_dir_all(root).unwrap();
    }

    /// The host goes down before the report is free, so all it knows then stands in its files.
    #[cfg(windows)]
    #[test]
    fn a_scan_that_was_stopped_or_refused_stays_out_when_its_file_was_open_until_after_a_restart() {
        use std::os::windows::fs::OpenOptionsExt;
        // Somebody lets others read the report, or not even that.
        for (shared, stopped, outcome) in [(1, true, "stopped"), (0, true, "stopped"), (1, false, "failed")] {
            let root = make_temp_root("scan_occupied");
            let record = root.join("config/backpack/CN/100000001.json");
            if !stopped {
                std::fs::create_dir_all(record.parent().unwrap()).unwrap();
                std::fs::write(&record, "{}").unwrap();
            }
            let path = write_scan(&root, &backpack_scan(FIRST, 5, 6));
            let occupy = || std::fs::File::options().read(true).share_mode(shared).open(&path).unwrap();
            let in_report = || serde_json::from_slice::<Value>(&std::fs::read(&path).unwrap()).unwrap()["kept"]["outcome"].clone();
            let noted = || Unwritten::read(&root).unwrap().noted;
            let reader = occupy();
            a_task_ends(&root, FIRST, stopped);
            a_task_ends(&root, SECOND, false);
            the_host_starts(&root);
            assert_eq!(noted().keys().collect::<Vec<_>>(), [FIRST], "{shared}, {outcome}");
            drop(reader);
            assert_eq!((in_report(), &receipt(&root, ScanReport::BagScan, FIRST)["outcome"]), (Value::Null, &json!(outcome)));
            if !stopped {
                std::fs::remove_file(&record).unwrap(); // it could be saved now, but the player was told that it was not
            }
            // While nobody can say what is noted, nothing that was left over is taken in.
            let notes = std::fs::File::options().read(true).share_mode(0).open(root.join("cache").join(Unwritten::FILE)).unwrap();
            the_host_starts(&root);
            assert_eq!((in_report(), held(&root)), (Value::Null, [Value::Null, Value::Null]));
            drop(notes);
            the_host_starts(&root);
            assert_eq!((in_report(), held(&root)), (json!(outcome), [Value::Null, Value::Null]));
            assert!(!root.join("cache").join(Unwritten::FILE).exists(), "what the report says is noted nowhere else");
            std::fs::remove_dir_all(root).unwrap();
        }
    }

    /// What somebody has left of the file with the receipts: cut off, too long, no table, or a table that says nothing.
    fn damages() -> [Vec<u8>; 5] {
        let table = json!({ FIRST: null }).to_string().into_bytes();
        [b"{\"a1b2".to_vec(), vec![b' '; MAX_SCAN_REPORT_BYTES as usize + 1], b"[]".to_vec(), b"null".to_vec(), table]
    }

    #[cfg(windows)]
    #[test]
    fn a_scan_that_was_stopped_stays_out_when_the_receipt_beside_its_occupied_report_is_damaged() {
        use std::os::windows::fs::OpenOptionsExt;
        for damage in damages() {
            // Somebody lets others read the report, or not even that.
            for shared in [1, 0] {
                let root = make_temp_root("scan_receipt_damaged");
                let notes = root.join("cache").join(Unwritten::FILE);
                let path = write_scan(&root, &backpack_scan(FIRST, 5, 6));
                let reader = std::fs::File::options().read(true).share_mode(shared).open(&path).unwrap();
                a_task_ends(&root, FIRST, true);
                assert_eq!(Unwritten::read(&root).unwrap().noted[FIRST]["outcome"], "stopped");
                std::fs::write(&notes, &damage).unwrap();
                the_host_starts(&root); // the report cannot say yet that it is not taken in
                assert!(notes.exists());
                drop(reader);
                the_host_starts(&root);
                assert_eq!(receipt(&root, ScanReport::BagScan, FIRST)["outcome"], "failed");
                assert_eq!((held(&root), notes.exists()), ([Value::Null, Value::Null], false));
                write_scan(&root, &backpack_scan(SECOND, 7, 8));
                a_task_ends(&root, SECOND, false);
                assert_eq!(held(&root), [json!(7), json!(8)]);
                std::fs::remove_dir_all(root).unwrap();
            }
        }
    }

    #[test]
    fn a_task_that_ends_is_seen_to_although_the_receipts_are_damaged_and_what_was_left_over_waits_for_the_next_start() {
        for damage in damages() {
            let root = make_temp_root("scan_receipts_damaged_running");
            let notes = root.join("cache").join(Unwritten::FILE);
            write(&root, &report("succeeded", found(json!({ "2010075": true }))));
            std::fs::write(&notes, &damage).unwrap();
            write_scan(&root, &backpack_scan(SECOND, 5, 6));
            a_task_ends(&root, SECOND, true);
            assert_eq!((held(&root), &receipt(&root, ScanReport::BagScan, SECOND)["outcome"]), ([Value::Null, Value::Null], &json!("stopped")));
            write_scan(&root, &backpack_scan(SECOND, 7, 8));
            a_task_ends(&root, SECOND, false);
            assert_eq!((held(&root), &receipt(&root, ScanReport::BagScan, SECOND)["outcome"]), ([json!(7), json!(8)], &json!("saved")));
            assert_eq!((receipt(&root, ScanReport::NeighborScan, FIRST), notes.exists()), (Value::Null, true));
            the_host_starts(&root);
            assert_eq!((recorded(&root), notes.exists()), (Value::Null, false));
            assert_eq!(receipt(&root, ScanReport::NeighborScan, FIRST)["outcome"], "failed");
            // From then on a report that was left over is as good as ever.
            write(&root, &report("succeeded", found(json!({ "2010075": true }))));
            the_host_starts(&root);
            assert_eq!(recorded(&root)["found"], found(json!({ "2010075": true })));
            std::fs::remove_dir_all(root).unwrap();
        }
    }

    #[cfg(windows)]
    #[test]
    fn a_receipt_that_no_report_waits_for_any_more_is_not_kept() {
        use std::os::windows::fs::OpenOptionsExt;
        let root = make_temp_root("scan_receipt_over");
        let path = write_scan(&root, &backpack_scan(FIRST, 5, 6));
        let reader = std::fs::File::options().read(true).share_mode(1).open(&path).unwrap();
        a_task_ends(&root, FIRST, true);
        drop(reader);
        write_scan(&root, &backpack_scan(SECOND, 7, 8)); // the next scan has taken the place of that one
        a_task_ends(&root, SECOND, false);
        assert_eq!(held(&root), [json!(7), json!(8)]);
        assert!(!root.join("cache").join(Unwritten::FILE).exists());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[cfg(windows)]
    #[test]
    fn a_scan_that_was_stopped_stays_out_when_somebody_had_its_file_open_for_a_moment() {
        use std::os::windows::fs::OpenOptionsExt;
        let root = make_temp_root("scan_stopped_receipt");
        let path = write_scan(&root, &backpack_scan(FIRST, 5, 6));
        let reader = std::fs::File::options().read(true).share_mode(1).open(&path).unwrap();
        let reading = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(60));
            drop(reader);
        });
        a_task_ends(&root, FIRST, true);
        reading.join().unwrap();
        assert!(!root.join("cache").join(Unwritten::FILE).exists());
        the_host_starts(&root);
        assert_eq!(receipt(&root, ScanReport::BagScan, FIRST)["outcome"], "stopped");
        assert_eq!(held(&root), [Value::Null, Value::Null]);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_stop_says_nothing_of_another_task() {
        let root = make_temp_root("scan_other_stop");
        write_scan(&root, &backpack_scan(FIRST, 5, 6));
        a_task_ends(&root, SECOND, true);
        assert_eq!(receipt(&root, ScanReport::BagScan, FIRST), Value::Null);
        a_task_ends(&root, FIRST, false);
        assert_eq!(held(&root), [json!(5), json!(6)]);
        std::fs::remove_dir_all(root).unwrap();
    }

    fn sign_in(root: &Path, key: &str) {
        let index = root.join("config/accounts/index.json");
        std::fs::create_dir_all(index.parent().unwrap()).unwrap();
        std::fs::write(index, json!({ "active_game_account": key }).to_string()).unwrap();
    }

    #[test]
    fn a_scan_that_was_left_over_goes_to_nobody_who_signed_in_since() {
        let root = make_temp_root("scan_other_account");
        // Nobody had read a UID when the neighbors were scanned.
        let mut scan = report("succeeded", found(json!({ "2010075": true })));
        (scan["account"], scan["account_certain"]) = (json!("default"), json!(false));
        write(&root, &scan);
        a_task_ends(&root, FIRST, false);
        write(&root, &scan); // the host went down before it had written the receipt
        sign_in(&root, ACCOUNT);
        AccountRecord::neighbors.read(&root, None).unwrap(); // the first account takes that over
        sign_in(&root, "CN:100000002");
        the_host_starts(&root);
        assert_eq!(recorded(&root)["found"], found(json!({ "2010075": true })));
        assert!(!root.join("config/neighbors/CN/100000002.json").exists(), "somebody else's");
        assert_eq!(receipt(&root, ScanReport::NeighborScan, FIRST)["outcome"], "unsure");
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_scan_that_broke_off_goes_to_nobody_when_the_game_never_showed_whose_it_was() {
        for (status, certain, outcome) in [("failed", false, "unsure"), ("running", false, "unsure"), ("failed", true, "saved")] {
            let root = make_temp_root("scan_whose");
            type_in(&root, json!({ "41001": [9, 0, 0] })); // of the account that the client shows
            let mut scan = backpack_scan(FIRST, 5, 6);
            scan["account_certain"] = json!(certain);
            scan["status"] = json!(status);
            scan["started_at"] = json!("9999-12-31T00:00:00Z"); // after that number
            write_scan(&root, &scan);
            a_task_ends(&root, FIRST, false);
            assert_eq!(receipt(&root, ScanReport::BagScan, FIRST)["outcome"], outcome, "{status}, {certain}");
            assert_eq!(held(&root)[1], if certain { 6 } else { 9 });
            std::fs::remove_dir_all(root).unwrap();
        }
    }

    /// What it finds takes the place of what is there. With one account there is nobody else it could be.
    #[test]
    fn a_scan_that_never_read_a_uid_goes_to_the_only_account_and_to_none_of_several() {
        let other = "CN:100000002";
        for (others, certain, outcome, told) in [
            (false, false, "saved", None),
            (true, false, "unsure", Some("背包扫描的结果没有存下来：没有读到 UID，说不准是哪个账号的。")),
            (true, true, "saved", None),
        ] {
            let root = make_temp_root("scan_without_uid");
            type_in(&root, json!({ "41001": [9, 0, 0] }));
            sign_in(&root, ACCOUNT); // the one the client goes on with, although the other one may be playing by now
            if others {
                AccountRecord::backpack.update(&root, other, json!({ "1128": [1] }).as_object().unwrap()).unwrap();
            }
            let mut scan = backpack_scan(FIRST, 5, 6);
            (scan["account_certain"], scan["started_at"]) = (json!(certain), json!("9999-12-31T00:00:00Z"));
            write_scan(&root, &scan);
            assert_eq!(keep_in(&root, Some((FIRST, false))).lost.as_deref(), told);
            assert_eq!(receipt(&root, ScanReport::BagScan, FIRST)["outcome"], outcome, "{others}, {certain}");
            assert_eq!(held(&root)[1], if outcome == "saved" { 6 } else { 9 });
            std::fs::remove_dir_all(root).unwrap();
        }
    }

    #[test]
    fn a_number_typed_in_while_the_scan_was_under_way_stands() {
        // The second in which the scan began counts as well: the times say no more than that.
        for began in ["2026-12-24T09:59:00Z", "2026-12-24T10:00:07Z", "2026-12-24T10:00:08Z"] {
            let root = make_temp_root("scan_typed_in");
            type_in(&root, json!({ "1128": [9], "41001": [2, null, null], "1101": [3] }));
            let file = root.join("config/backpack/CN/100000001.json");
            let typed_at = AccountRecord::backpack.read(&root, Some(ACCOUNT)).unwrap()["inventory"]["items"]["1128"]["levels"][0]["at"].clone();
            let text = std::fs::read_to_string(&file).unwrap().replace(typed_at.as_str().unwrap(), "2026-12-24T10:00:07Z");
            std::fs::write(&file, text).unwrap();
            let mut scan = backpack_scan(FIRST, 5, 6);
            scan["started_at"] = json!(began);
            write_scan(&root, &scan);
            a_task_ends(&root, FIRST, false);
            let newer = began <= "2026-12-24T10:00:07Z";
            assert_eq!(held(&root), if newer { [json!(9), json!(2)] } else { [json!(5), json!(6)] }, "{began}");
            std::fs::remove_dir_all(root).unwrap();
        }
    }

    /// It goes off the numbers that were there: the scan may have read them before that.
    #[test]
    fn what_was_given_away_or_removed_while_the_scan_was_under_way_does_not_come_back_with_it() {
        let given = json!({ "heyu": { "day": "2026-12-24", "gift": "1128", "uses": { "1128": 1, "41001": 2 } } });
        let give = |root: &Path, sent: &Value| drop(AccountRecord::neighbors.update(root, ACCOUNT, json!({ "sent": sent }).as_object().unwrap()).unwrap());
        let stove = |root: &Path| {
            let mut scan = report("succeeded", Value::Null);
            scan.as_object_mut().unwrap().retain(|name, _| name != "results" && name != "settled");
            scan.as_object_mut().unwrap().extend(json!({ "whole": true, "items": { "41001": [6, 0, 0] }, "unresolved": [] }).as_object().unwrap().clone());
            std::fs::write(root.join("cache/inventory-scan.json"), scan.to_string()).unwrap();
        };
        let on_the_tabs = |root: &Path| drop(write_scan(root, &backpack_scan(FIRST, 5, 6)));
        for scanned in [&on_the_tabs as &dyn Fn(&Path), &stove] {
            let root = make_temp_root("scan_given_away");
            write_scan(&root, &backpack_scan(SECOND, 5, 6));
            a_task_ends(&root, SECOND, false);
            give(&root, &given);
            scanned(&root);
            a_task_ends(&root, FIRST, false);
            assert_eq!(held(&root), [json!(4), json!(4)]);
            give(&root, &json!({ "heyu": null })); // what comes back goes to the same numbers
            assert_eq!(held(&root), [json!(5), json!(6)]);
            std::fs::remove_dir_all(root).unwrap();
        }
        let root = make_temp_root("scan_removed");
        write_scan(&root, &backpack_scan(SECOND, 5, 6));
        a_task_ends(&root, SECOND, false);
        type_in(&root, json!({ "1128": null, "41001": null }));
        AccountRecord::marks.update(&root, ACCOUNT, json!({ "ticked": { "furniture": { "1128": false } } }).as_object().unwrap()).unwrap();
        on_the_tabs(&root);
        a_task_ends(&root, FIRST, false);
        assert_eq!(held(&root), [Value::Null, Value::Null]);
        let marks = AccountRecord::marks.read(&root, Some(ACCOUNT)).unwrap()["marks"].take();
        assert_eq!((marks.get("furniture"), marks["creature"]["41001"].is_string()), (None, true));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn what_a_neighbor_showed_while_the_scan_was_under_way_stands() {
        let root = make_temp_root("scan_found_out");
        write(&root, &report("succeeded", found(json!({ "2010075": false, "2289": true }))));
        let by_a_gift = json!({ "found": found(json!({ "2010075": true })) });
        AccountRecord::neighbors.update(&root, ACCOUNT, by_a_gift.as_object().unwrap()).unwrap();
        a_task_ends(&root, FIRST, false);
        assert_eq!(recorded(&root)["found"], found(json!({ "2010075": true, "2289": true })));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_part_that_could_not_be_saved_is_named() {
        let root = make_temp_root("scan_in_part");
        write_scan(&root, &backpack_scan(FIRST, 5, 6));
        let file = root.join("config/cuisine/CN/100000001.json");
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        std::fs::write(&file, "{}").unwrap();
        // The page says it from the receipt, and a run without a page in its log.
        let Taken { saved, lost } = keep_in(&root, Some((FIRST, false)));
        assert!(saved && lost.as_ref().is_some_and(|lost| lost.starts_with("背包扫描只存下了一部分：食材没有存下来")), "{lost:?}");
        let told = receipt(&root, ScanReport::BagScan, FIRST);
        assert_eq!((&told["outcome"], &told["unsaved"]), (&json!("saved"), &json!(["ingredients"])), "{told}");
        assert_eq!(held(&root)[0], 5);
        std::fs::remove_dir_all(root).unwrap();
    }

    /// Out of the queue no page has started it, and none asks for the receipt.
    #[test]
    fn what_a_scan_out_of_the_queue_read_is_there_for_the_next_task_or_the_run_says_why_not() {
        let root = make_temp_root("scan_queue");
        let scan = |session: &str, fields: Value| {
            let mut report = json!({
                "session": session, "status": "succeeded", "lines": ["..."], "account": "default", "account_certain": false,
                "started_at": "2026-12-24T09:59:00Z", "kept": null,
            });
            report.as_object_mut().unwrap().extend(fields.as_object().unwrap().clone());
            report
        };
        let ends = |file: &str, report: &Value| {
            let path = root.join("cache").join(file);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, report.to_string()).unwrap();
            keep_in(&root, Some((report["session"].as_str().unwrap(), false)))
        };
        let inventory = |session: &str| scan(session, json!({ "whole": true, "items": { "30161": [7] }, "unresolved": [] }));
        let recipes = scan(SECOND, json!({ "cooking_level": 5, "unlocked": { "时鱼汤": 2 }, "locked": [] }));
        // Nobody could read whose game it is: it goes to the records that the pages open, as the player knows it.
        assert_eq!(ends("inventory-scan.json", &inventory(FIRST)), Taken { saved: true, lost: None });
        assert_eq!(ends("recipe-scan.json", &recipes), Taken { saved: true, lost: None });
        let [stock, dishes] = [AccountRecord::backpack, AccountRecord::cooking].map(|record| record.read(&root, None).unwrap());
        assert_eq!((&stock["inventory"]["items"]["30161"]["levels"][0]["count"], &dishes["recipes"]["时鱼汤"]["proficiency"]), (&json!(7), &json!(2)));
        std::fs::write(root.join("config/backpack/default.json"), "{}").unwrap();
        let lost = "库存扫描的结果没有存下来：背包记录格式无效。".to_string();
        assert_eq!(ends("inventory-scan.json", &inventory("c0ffee00c0ffee00c0ffee00c0ffee00")), Taken { saved: false, lost: Some(lost) });
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn what_a_scan_of_the_backpack_saw_is_marked_as_collected_when_it_is_taken_in_and_only_then() {
        let root = make_temp_root("scan_marks");
        let marked = || -> Value {
            let file = std::fs::read(root.join("config/marks/CN/100000001.json"));
            file.map_or(Value::Null, |file| serde_json::from_slice::<Value>(&file).unwrap()["marks"].take())
        };
        sign_in(&root, "CN:100000002"); // the account that is scanned is not the one the client shows
        write_scan(&root, &backpack_scan(FIRST, 5, 6));
        a_task_ends(&root, FIRST, true);
        assert_eq!((marked(), receipt(&root, ScanReport::BagScan, FIRST)["outcome"].clone()), (Value::Null, json!("stopped")));
        write_scan(&root, &backpack_scan(SECOND, 5, 6));
        a_task_ends(&root, SECOND, false);
        let told = receipt(&root, ScanReport::BagScan, SECOND);
        assert_eq!([&told["in_use"], &told["marked"], &told["unsaved"]], [&json!(false), &json!(2), &json!([])]);
        assert!(marked()["furniture"]["1128"].is_string() && marked()["creature"]["41001"].is_string());
        // Marks that nobody can read are named, and the numbers are saved all the same.
        std::fs::write(root.join("config/marks/CN/100000001.json"), "{}").unwrap();
        write_scan(&root, &backpack_scan(FIRST, 7, 8));
        let lost = keep_in(&root, Some((FIRST, false))).lost;
        assert!(lost.as_ref().is_some_and(|lost| lost.starts_with("背包扫描只存下了一部分：看到的没有在图鉴里标成已收集")), "{lost:?}");
        let told = receipt(&root, ScanReport::BagScan, FIRST);
        assert_eq!((&told["outcome"], &told["unsaved"], told.get("marked")), (&json!("saved"), &json!(["marks"]), None));
        assert_eq!(held(&root), [json!(7), json!(8)]);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_scan_from_before_the_host_started_does_not_undo_what_was_changed_since() {
        let root = make_temp_root("scan_left_over");
        let path = write_scan(&root, &backpack_scan(FIRST, 5, 6));
        let read_at = std::time::SystemTime::now() - std::time::Duration::from_secs(3600);
        std::fs::File::options().write(true).open(&path).unwrap().set_modified(read_at).unwrap();
        type_in(&root, json!({ "1101": [3] })); // in a host that never saw the end of that task
        the_host_starts(&root);
        assert_eq!(receipt(&root, ScanReport::BagScan, FIRST)["outcome"], "outdated");
        assert_eq!(held(&root), [Value::Null, Value::Null]);
        // Looked at once, whatever becomes of it.
        let path = write_scan(&root, &{ let mut scan = backpack_scan(SECOND, 7, 8); scan["status"] = json!("running"); scan });
        let later = std::time::SystemTime::now() + std::time::Duration::from_secs(3600);
        std::fs::File::options().write(true).open(path).unwrap().set_modified(later).unwrap();
        the_host_starts(&root);
        assert_eq!(held(&root), [json!(7), json!(8)], "read after all that was changed");
        std::fs::remove_dir_all(root).unwrap();
    }
}

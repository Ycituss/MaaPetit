//! Local runtime integrity verification (Ed25519 manifest signature + tiered SHA-256 checks).
//!
//! Strictly informational under AGPL-3.0: verification failures only surface status indicators
//! and diagnostic metadata; they never block startup, tasks, or exports.

#![cfg_attr(all(debug_assertions, not(test)), allow(dead_code))]

use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::{Duration, Instant};

use chrono::Utc;
use ring::signature::{UnparsedPublicKey, ED25519};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

const SCHEMA_VERSION: u32 = 1;
const DOMAIN_PREFIX: &[u8] = b"obsyc-integrity-manifest-v1\n";
const MANIFEST_FILENAME: &str = "integrity-manifest.json";
const SIGNATURE_FILENAME: &str = "integrity-manifest.sig";
const MAX_MANIFEST_BYTES: u64 = 16 * 1024 * 1024;
const MAX_SIGNATURE_BYTES: u64 = 256;
const ED25519_SIGNATURE_LEN: usize = 64;
const MAX_REPORTED_FILES: usize = 50;
const STREAM_BUF_SIZE: usize = 64 * 1024;
const FAST_RECHECK_COOLDOWN: Duration = Duration::from_secs(10);
const FULL_RECHECK_COOLDOWN: Duration = Duration::from_secs(5);
const FULL_EXPORT_REUSE_WINDOW: Duration = Duration::from_secs(30);

/// Official Ed25519 public key (32 raw bytes) compiled directly into the binary,
/// paired with the `INTEGRITY_SIGNING_KEY` secret used by official release workflows.
///
/// An all-zero key is intentionally rejected so builds without a configured official
/// key report `unofficial_build`.
#[cfg(not(debug_assertions))]
const OFFICIAL_PUBLIC_KEY: [u8; 32] = [
    0x08, 0x17, 0x9b, 0xb1, 0xce, 0xc2, 0xa1, 0x89,
    0xec, 0x5b, 0x3a, 0x3e, 0xd1, 0xa7, 0xc0, 0x9e,
    0xe2, 0x1b, 0x3c, 0x58, 0x7a, 0xa8, 0x5b, 0xa7,
    0xa0, 0xf6, 0xc5, 0x75, 0xfb, 0x2d, 0x7d, 0xb6,
];

// Inside watched directories, only runtime bytecode caches are ignored at arbitrary depth.
// Top-level runtime-mutable directories (config, cache, logs, debug, debug_exports, assets, exports, screenshots)
// are pruned only at the release root during manifest generation so nested dirs like `obsyc/config/`
// cannot be abused to hide injected patches.
const IGNORED_DIRS: &[&str] = &["__pycache__"];

const IGNORED_FILES: &[&str] = &[
    ".DS_Store",
    "Thumbs.db",
    "desktop.ini",
    "Uninstall.exe",
    "changes.json",
    MANIFEST_FILENAME,
    SIGNATURE_FILENAME,
];

// Bare .pyc/.pyo files outside __pycache__ are shipped files: CPython can load
// them as sourceless modules, so they must stay visible to the watcher and manifest.
const IGNORED_SUFFIXES: &[&str] = &[".pdb"];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IntegrityStatus {
    OfficialClean,
    OfficialModified,
    UnofficialBuild,
    DevBuild,
}

impl IntegrityStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::OfficialClean => "official_clean",
            Self::OfficialModified => "official_modified",
            Self::UnofficialBuild => "unofficial_build",
            Self::DevBuild => "dev_build",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IntegrityReason {
    Ok,
    DevBuild,
    ManifestMissing,
    SignatureMissing,
    SignatureInvalid,
    ManifestCorrupted,
    VersionMismatch,
    PlatformMismatch,
    FilesTampered,
    IoError,
}

impl IntegrityReason {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::DevBuild => "dev_build",
            Self::ManifestMissing => "manifest_missing",
            Self::SignatureMissing => "signature_missing",
            Self::SignatureInvalid => "signature_invalid",
            Self::ManifestCorrupted => "manifest_corrupted",
            Self::VersionMismatch => "version_mismatch",
            Self::PlatformMismatch => "platform_mismatch",
            Self::FilesTampered => "files_tampered",
            Self::IoError => "io_error",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntegrityMode {
    Fast,
    Full,
}

impl IntegrityMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fast => "fast",
            Self::Full => "full",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct IntegrityReport {
    pub status: IntegrityStatus,
    pub reason: IntegrityReason,
    pub mode: String,
    pub checked_at: String,
    pub manifest_version: Option<String>,
    pub manifest_commit: Option<String>,
    pub modified_count: usize,
    pub missing_count: usize,
    pub extra_count: usize,
    pub modified_files: Vec<String>,
    pub missing_files: Vec<String>,
    pub extra_files: Vec<String>,
}

impl IntegrityReport {
    fn simple(status: IntegrityStatus, reason: IntegrityReason, mode: IntegrityMode) -> Self {
        Self {
            status,
            reason,
            mode: mode.as_str().to_string(),
            checked_at: Utc::now().to_rfc3339(),
            manifest_version: None,
            manifest_commit: None,
            modified_count: 0,
            missing_count: 0,
            extra_count: 0,
            modified_files: Vec::new(),
            missing_files: Vec::new(),
            extra_files: Vec::new(),
        }
    }

    /// Compare semantic verification outcome while ignoring `checked_at` and `mode`.
    pub fn same_outcome(&self, other: &Self) -> bool {
        self.status == other.status
            && self.reason == other.reason
            && self.manifest_version == other.manifest_version
            && self.manifest_commit == other.manifest_commit
            && self.modified_count == other.modified_count
            && self.missing_count == other.missing_count
            && self.extra_count == other.extra_count
            && self.modified_files == other.modified_files
            && self.missing_files == other.missing_files
            && self.extra_files == other.extra_files
    }

    /// Compact privacy-safe summary suitable for logs and feedback reports (never includes file paths).
    pub fn summary(&self) -> String {
        match self.status {
            IntegrityStatus::OfficialModified => format!(
                "{} (modified={}, missing={}, extra={})",
                self.status.as_str(),
                self.modified_count,
                self.missing_count,
                self.extra_count,
            ),
            IntegrityStatus::UnofficialBuild => {
                format!("{} ({})", self.status.as_str(), self.reason.as_str())
            }
            IntegrityStatus::OfficialClean | IntegrityStatus::DevBuild => {
                self.status.as_str().to_string()
            }
        }
    }
}

#[derive(Debug, Deserialize)]
struct ManifestEntry {
    size: u64,
    sha256: String,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Deserialize)]
struct WatchedDir {
    dir: String,
    #[serde(default)]
    extensions: Vec<String>,
    #[serde(default)]
    filenames: Vec<String>,
    #[serde(default = "default_true")]
    recursive: bool,
}

#[derive(Debug, Deserialize)]
struct IntegrityManifest {
    schema_version: u32,
    version: String,
    client_version: String,
    commit: String,
    platform: String,
    hash_alg: String,
    #[serde(default)]
    watched_dirs: Vec<WatchedDir>,
    #[serde(default)]
    tier1: BTreeMap<String, ManifestEntry>,
    #[serde(default)]
    tier2: BTreeMap<String, ManifestEntry>,
    #[serde(default)]
    symlinks: BTreeMap<String, String>,
}

struct CheckState {
    last_fast_check: Option<Instant>,
    last_full_check: Option<Instant>,
    /// Untruncated Tier 2 paths previously caught (modified or missing) by verification;
    /// re-hashed on subsequent Fast checks so Fast mode never silently erases a same-size
    /// Tier 2 modification or a missing-then-tampered-restore swap.
    pinned_tier2_paths: HashSet<String>,
}

/// Shared, thread-safe integrity state with serialized verification and cooldown gating.
pub struct IntegrityState {
    snapshot: RwLock<Option<IntegrityReport>>,
    check_state: Mutex<CheckState>,
    #[cfg(test)]
    wait_signal: Mutex<Option<std::sync::mpsc::Sender<()>>>,
}

impl Default for IntegrityState {
    fn default() -> Self {
        Self::new()
    }
}

impl IntegrityState {
    /// Process-wide shared integrity state used by desktop, daemon, web, runner, and log export.
    pub fn shared() -> Arc<Self> {
        static SHARED: OnceLock<Arc<IntegrityState>> = OnceLock::new();
        Arc::clone(SHARED.get_or_init(|| Arc::new(Self::new())))
    }

    pub fn new() -> Self {
        Self {
            snapshot: RwLock::new(None),
            check_state: Mutex::new(CheckState {
                last_fast_check: None,
                last_full_check: None,
                pinned_tier2_paths: HashSet::new(),
            }),
            #[cfg(test)]
            wait_signal: Mutex::new(None),
        }
    }

    pub fn cached(&self) -> Option<IntegrityReport> {
        self.snapshot
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Return the cached snapshot if available, or run an initial Fast check synchronously.
    pub fn get_or_check_fast(&self, root: &Path) -> IntegrityReport {
        if let Some(report) = self.cached() {
            return report;
        }
        let mut state = self.check_state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(report) = self.cached() {
            return report;
        }
        let (report, tier2_modified) =
            verify_directory_with_pinned(root, IntegrityMode::Fast, &state.pinned_tier2_paths);
        Self::update_pinned_tier2(&mut state, &report, tier2_modified, IntegrityMode::Fast);
        state.last_fast_check = Some(Instant::now());
        self.store_report(report.clone());
        report
    }

    /// Run a verification immediately, update the cache, and report whether the semantic outcome changed.
    pub fn check_now(&self, root: &Path, mode: IntegrityMode) -> (IntegrityReport, bool) {
        let mut state = self.check_state.lock().unwrap_or_else(|e| e.into_inner());
        let (report, tier2_modified) =
            verify_directory_with_pinned(root, mode, &state.pinned_tier2_paths);
        Self::update_pinned_tier2(&mut state, &report, tier2_modified, mode);
        let now = Instant::now();
        state.last_fast_check = Some(now);
        if mode == IntegrityMode::Full {
            state.last_full_check = Some(now);
        }
        let changed = self.store_report(report.clone());
        (report, changed)
    }

    /// Run a Full verification subject to a freshness/cooldown window and optional non-blocking lock.
    ///
    /// When `non_blocking` is true (explicit desktop/WebUI rechecks), an already-running check
    /// returns the cached report immediately instead of queueing blocking threads. When a Full
    /// check completed within `min_age`, the cached Full report is reused without re-hashing.
    pub fn check_full_with_policy(
        &self,
        root: &Path,
        min_age: Duration,
        non_blocking: bool,
        only_reuse_when_clean: bool,
    ) -> (IntegrityReport, bool) {
        self.check_full_with_policy_with(
            Instant::now,
            min_age,
            non_blocking,
            only_reuse_when_clean,
            |pinned| verify_directory_with_pinned(root, IntegrityMode::Full, pinned),
        )
    }

    fn check_full_with_policy_with<C, F>(
        &self,
        now_fn: C,
        min_age: Duration,
        non_blocking: bool,
        only_reuse_when_clean: bool,
        verifier: F,
    ) -> (IntegrityReport, bool)
    where
        C: Fn() -> Instant,
        F: FnOnce(&HashSet<String>) -> (IntegrityReport, HashSet<String>),
    {
        let mut state = if non_blocking {
            match self.check_state.try_lock() {
                Ok(guard) => guard,
                Err(std::sync::TryLockError::Poisoned(err)) => err.into_inner(),
                Err(std::sync::TryLockError::WouldBlock) => {
                    if let Some(report) = self
                        .cached()
                        .filter(|r| r.mode == IntegrityMode::Full.as_str())
                    {
                        return (report, false);
                    }
                    // Initial startup or Stage 2 Full check is in flight with no Full snapshot yet;
                    // wait once rather than returning a stale Fast report or fabricating an error.
                    #[cfg(test)]
                    if let Some(tx) = self.wait_signal.lock().unwrap_or_else(|e| e.into_inner()).take() {
                        let _ = tx.send(());
                    }
                    let guard = self.check_state.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(report) = self
                        .cached()
                        .filter(|r| r.mode == IntegrityMode::Full.as_str())
                    {
                        return (report, false);
                    }
                    guard
                }
            }
        } else {
            self.check_state.lock().unwrap_or_else(|e| e.into_inner())
        };

        let check_started = now_fn();
        if let Some(prev) = state.last_full_check {
            if check_started.saturating_duration_since(prev) < min_age {
                if let Some(cached) = self.cached() {
                    let reusable = cached.mode == IntegrityMode::Full.as_str()
                        && (!only_reuse_when_clean
                            || cached.status == IntegrityStatus::OfficialClean);
                    if reusable {
                        return (cached, false);
                    }
                }
            }
        }

        let (report, tier2_flagged) = verifier(&state.pinned_tier2_paths);
        Self::update_pinned_tier2(&mut state, &report, tier2_flagged, IntegrityMode::Full);
        let finished = now_fn();
        state.last_full_check = Some(finished);
        state.last_fast_check = Some(finished);
        let changed = self.store_report(report.clone());
        (report, changed)
    }

    /// Run a Fast verification only if no check is currently running and the cooldown has elapsed.
    pub fn check_fast_if_due(&self, root: &Path, now: Instant) -> Option<(IntegrityReport, bool)> {
        self.check_fast_if_due_with(now, |pinned| {
            verify_directory_with_pinned(root, IntegrityMode::Fast, pinned)
        })
    }

    fn check_fast_if_due_with<F>(&self, now: Instant, verifier: F) -> Option<(IntegrityReport, bool)>
    where
        F: FnOnce(&HashSet<String>) -> (IntegrityReport, HashSet<String>),
    {
        let mut state = match self.check_state.try_lock() {
            Ok(guard) => guard,
            Err(std::sync::TryLockError::Poisoned(err)) => err.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return None,
        };
        if let Some(prev) = state.last_fast_check {
            if now.saturating_duration_since(prev) < FAST_RECHECK_COOLDOWN {
                return None;
            }
        }
        let (report, tier2_modified) = verifier(&state.pinned_tier2_paths);
        Self::update_pinned_tier2(&mut state, &report, tier2_modified, IntegrityMode::Fast);
        state.last_fast_check = Some(now);
        let changed = self.store_report(report.clone());
        Some((report, changed))
    }

    fn update_pinned_tier2(
        state: &mut CheckState,
        report: &IntegrityReport,
        tier2_flagged: HashSet<String>,
        mode: IntegrityMode,
    ) {
        if mode == IntegrityMode::Full {
            state.pinned_tier2_paths = tier2_flagged;
        } else if report.status == IntegrityStatus::OfficialClean {
            state.pinned_tier2_paths.clear();
        } else {
            state.pinned_tier2_paths.extend(tier2_flagged);
        }
    }

    fn store_report(&self, report: IntegrityReport) -> bool {
        let status = report.status.as_str();
        let reason = report.reason.as_str();
        let mut slot = self.snapshot.write().unwrap_or_else(|e| e.into_inner());
        let changed = slot.as_ref().is_none_or(|prev| !prev.same_outcome(&report));
        *slot = Some(report);
        drop(slot);
        if std::ptr::eq(self, Self::shared().as_ref()) {
            obsyc_telemetry::set_integrity_tags(status, reason);
        }
        changed
    }
}

pub fn current_platform_arch() -> &'static str {
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    {
        "windows-x86_64"
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        "macos-aarch64"
    }
    #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
    {
        "macos-x86_64"
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        "linux-x86_64"
    }
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    {
        "linux-aarch64"
    }
    #[cfg(not(any(
        all(target_os = "windows", target_arch = "x86_64"),
        all(target_os = "macos", target_arch = "aarch64"),
        all(target_os = "macos", target_arch = "x86_64"),
        all(target_os = "linux", target_arch = "x86_64"),
        all(target_os = "linux", target_arch = "aarch64"),
    )))]
    {
        "unknown"
    }
}

fn verify_directory_with_pinned(
    root: &Path,
    mode: IntegrityMode,
    pinned_tier2: &HashSet<String>,
) -> (IntegrityReport, HashSet<String>) {
    #[cfg(debug_assertions)]
    {
        let _ = (root, pinned_tier2);
        (
            IntegrityReport::simple(IntegrityStatus::DevBuild, IntegrityReason::DevBuild, mode),
            HashSet::new(),
        )
    }

    #[cfg(not(debug_assertions))]
    {
        verify_directory_with_params_and_pinned(
            root,
            mode,
            &OFFICIAL_PUBLIC_KEY,
            current_platform_arch(),
            env!("CARGO_PKG_VERSION"),
            cfg!(any(target_os = "windows", target_os = "macos")),
            pinned_tier2,
        )
    }
}

#[cfg(test)]
fn verify_directory_with_params(
    root: &Path,
    mode: IntegrityMode,
    public_key: &[u8; 32],
    expected_platform: &str,
    expected_client_version: &str,
    case_insensitive_fs: bool,
) -> IntegrityReport {
    verify_directory_with_params_and_pinned(
        root,
        mode,
        public_key,
        expected_platform,
        expected_client_version,
        case_insensitive_fs,
        &HashSet::new(),
    )
    .0
}

fn verify_directory_with_params_and_pinned(
    root: &Path,
    mode: IntegrityMode,
    public_key: &[u8; 32],
    expected_platform: &str,
    expected_client_version: &str,
    case_insensitive_fs: bool,
    pinned_tier2: &HashSet<String>,
) -> (IntegrityReport, HashSet<String>) {
    let manifest_path = root.join(MANIFEST_FILENAME);
    let sig_path = root.join(SIGNATURE_FILENAME);

    let manifest_bytes = match read_capped_regular_file(&manifest_path, MAX_MANIFEST_BYTES) {
        Ok(bytes) => bytes,
        Err(ReadFileError::NotFound) => {
            return (IntegrityReport::simple(
                IntegrityStatus::UnofficialBuild,
                IntegrityReason::ManifestMissing,
                mode,
            ), HashSet::new());
        }
        Err(ReadFileError::TooLarge | ReadFileError::NotRegularFile) => {
            return (IntegrityReport::simple(
                IntegrityStatus::UnofficialBuild,
                IntegrityReason::ManifestCorrupted,
                mode,
            ), HashSet::new());
        }
        Err(ReadFileError::Io) => {
            return (IntegrityReport::simple(
                IntegrityStatus::UnofficialBuild,
                IntegrityReason::IoError,
                mode,
            ), HashSet::new());
        }
    };

    let sig_bytes = match read_capped_regular_file(&sig_path, MAX_SIGNATURE_BYTES) {
        Ok(bytes) => bytes,
        Err(ReadFileError::NotFound) => {
            return (IntegrityReport::simple(
                IntegrityStatus::UnofficialBuild,
                IntegrityReason::SignatureMissing,
                mode,
            ), HashSet::new());
        }
        Err(ReadFileError::TooLarge | ReadFileError::NotRegularFile) => {
            return (IntegrityReport::simple(
                IntegrityStatus::UnofficialBuild,
                IntegrityReason::SignatureInvalid,
                mode,
            ), HashSet::new());
        }
        Err(ReadFileError::Io) => {
            return (IntegrityReport::simple(
                IntegrityStatus::UnofficialBuild,
                IntegrityReason::IoError,
                mode,
            ), HashSet::new());
        }
    };

    if public_key.iter().all(|&b| b == 0) || sig_bytes.len() != ED25519_SIGNATURE_LEN {
        return (IntegrityReport::simple(
            IntegrityStatus::UnofficialBuild,
            IntegrityReason::SignatureInvalid,
            mode,
        ), HashSet::new());
    }

    let mut payload = Vec::with_capacity(DOMAIN_PREFIX.len() + manifest_bytes.len());
    payload.extend_from_slice(DOMAIN_PREFIX);
    payload.extend_from_slice(&manifest_bytes);

    let verifier = UnparsedPublicKey::new(&ED25519, public_key);
    if verifier.verify(&payload, &sig_bytes).is_err() {
        return (IntegrityReport::simple(
            IntegrityStatus::UnofficialBuild,
            IntegrityReason::SignatureInvalid,
            mode,
        ), HashSet::new());
    }

    let manifest: IntegrityManifest = match serde_json::from_slice(&manifest_bytes) {
        Ok(parsed) => parsed,
        Err(_) => {
            return (IntegrityReport::simple(
                IntegrityStatus::UnofficialBuild,
                IntegrityReason::ManifestCorrupted,
                mode,
            ), HashSet::new());
        }
    };

    if manifest.schema_version != SCHEMA_VERSION || manifest.hash_alg != "sha256" {
        return (IntegrityReport::simple(
            IntegrityStatus::UnofficialBuild,
            IntegrityReason::ManifestCorrupted,
            mode,
        ), HashSet::new());
    }

    if manifest.platform != expected_platform {
        let mut report = IntegrityReport::simple(
            IntegrityStatus::UnofficialBuild,
            IntegrityReason::PlatformMismatch,
            mode,
        );
        report.manifest_version = Some(manifest.version);
        report.manifest_commit = Some(manifest.commit);
        return (report, HashSet::new());
    }

    if manifest.client_version != expected_client_version {
        let mut report = IntegrityReport::simple(
            IntegrityStatus::UnofficialBuild,
            IntegrityReason::VersionMismatch,
            mode,
        );
        report.manifest_version = Some(manifest.version);
        report.manifest_commit = Some(manifest.commit);
        return (report, HashSet::new());
    }

    let mut modified_all = Vec::new();
    let mut missing_all = Vec::new();
    let mut extra_all = Vec::new();

    for (rel, entry) in &manifest.tier1 {
        let Some(rel_path) = validate_rel_path(rel) else {
            return (IntegrityReport::simple(
                IntegrityStatus::UnofficialBuild,
                IntegrityReason::ManifestCorrupted,
                mode,
            ), HashSet::new());
        };
        check_tracked_file(
            &root.join(rel_path),
            rel,
            entry,
            true,
            &mut modified_all,
            &mut missing_all,
        );
    }

    let hash_all_tier2 = mode == IntegrityMode::Full;
    let mut tier2_flagged = HashSet::new();
    for (rel, entry) in &manifest.tier2 {
        let Some(rel_path) = validate_rel_path(rel) else {
            return (IntegrityReport::simple(
                IntegrityStatus::UnofficialBuild,
                IntegrityReason::ManifestCorrupted,
                mode,
            ), HashSet::new());
        };
        let hash_this = hash_all_tier2 || pinned_tier2.contains(rel);
        let before_modified = modified_all.len();
        let before_missing = missing_all.len();
        check_tracked_file(
            &root.join(rel_path),
            rel,
            entry,
            hash_this,
            &mut modified_all,
            &mut missing_all,
        );
        if modified_all.len() > before_modified || missing_all.len() > before_missing {
            tier2_flagged.insert(rel.clone());
        }
    }

    for (rel, expected_target) in &manifest.symlinks {
        let Some(rel_path) = validate_rel_path(rel) else {
            return (IntegrityReport::simple(
                IntegrityStatus::UnofficialBuild,
                IntegrityReason::ManifestCorrupted,
                mode,
            ), HashSet::new());
        };
        if !is_safe_relative_symlink_target(&rel_path, expected_target) {
            return (IntegrityReport::simple(
                IntegrityStatus::UnofficialBuild,
                IntegrityReason::ManifestCorrupted,
                mode,
            ), HashSet::new());
        }
        check_tracked_symlink(
            &root.join(rel_path),
            rel,
            expected_target,
            &mut modified_all,
            &mut missing_all,
        );
    }

    let known_tracked: HashSet<String> = manifest
        .tier1
        .keys()
        .chain(manifest.tier2.keys())
        .chain(manifest.symlinks.keys())
        .map(|k| normalize_key(k, case_insensitive_fs))
        .collect();

    for watched in &manifest.watched_dirs {
        let Some(rel_dir) = validate_rel_path(&watched.dir) else {
            return (IntegrityReport::simple(
                IntegrityStatus::UnofficialBuild,
                IntegrityReason::ManifestCorrupted,
                mode,
            ), HashSet::new());
        };
        let allowed_exts: HashSet<String> = watched
            .extensions
            .iter()
            .map(|ext| ext.trim_start_matches('.').to_ascii_lowercase())
            .collect();
        let allowed_filenames: HashSet<String> = watched
            .filenames
            .iter()
            .map(|name| normalize_key(name, case_insensitive_fs))
            .collect();
        let allowed_stems: HashSet<String> = watched
            .filenames
            .iter()
            .filter_map(|name| Path::new(name).file_stem().and_then(|s| s.to_str()))
            .map(|stem| normalize_key(stem, case_insensitive_fs))
            .collect();
        let ctx = WatchScanContext {
            allowed_exts: &allowed_exts,
            allowed_filenames: &allowed_filenames,
            allowed_stems: &allowed_stems,
            recursive: watched.recursive,
            known_tracked: &known_tracked,
            case_insensitive_fs,
        };
        scan_watched_dir(&root.join(rel_dir), &watched.dir, &ctx, &mut extra_all);
    }

    modified_all.sort();
    missing_all.sort();
    extra_all.sort();
    extra_all.dedup();

    let modified_count = modified_all.len();
    let missing_count = missing_all.len();
    let extra_count = extra_all.len();

    let (status, reason) = if modified_count == 0 && missing_count == 0 && extra_count == 0 {
        (IntegrityStatus::OfficialClean, IntegrityReason::Ok)
    } else {
        (IntegrityStatus::OfficialModified, IntegrityReason::FilesTampered)
    };

    modified_all.truncate(MAX_REPORTED_FILES);
    missing_all.truncate(MAX_REPORTED_FILES);
    extra_all.truncate(MAX_REPORTED_FILES);

    (
        IntegrityReport {
            status,
            reason,
            mode: mode.as_str().to_string(),
            checked_at: Utc::now().to_rfc3339(),
            manifest_version: Some(manifest.version),
            manifest_commit: Some(manifest.commit),
            modified_count,
            missing_count,
            extra_count,
            modified_files: modified_all,
            missing_files: missing_all,
            extra_files: extra_all,
        },
        tier2_flagged,
    )
}

enum ReadFileError {
    NotFound,
    TooLarge,
    NotRegularFile,
    Io,
}

fn read_capped_regular_file(path: &Path, max_bytes: u64) -> Result<Vec<u8>, ReadFileError> {
    let meta = match fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Err(ReadFileError::NotFound),
        Err(_) => return Err(ReadFileError::Io),
    };
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        return Err(ReadFileError::NotRegularFile);
    }
    if meta.len() > max_bytes {
        return Err(ReadFileError::TooLarge);
    }
    let file = File::open(path).map_err(|_| ReadFileError::Io)?;
    let mut buf = Vec::with_capacity(meta.len() as usize);
    file.take(max_bytes + 1)
        .read_to_end(&mut buf)
        .map_err(|_| ReadFileError::Io)?;
    if (buf.len() as u64) > max_bytes {
        return Err(ReadFileError::TooLarge);
    }
    Ok(buf)
}

fn validate_rel_path(rel: &str) -> Option<PathBuf> {
    if rel.is_empty()
        || rel.starts_with('/')
        || rel.starts_with('\\')
        || rel.contains('\\')
        || rel.contains(':')
        || rel.contains("//")
        || rel.ends_with('/')
        || rel.contains('\0')
    {
        return None;
    }
    let path = Path::new(rel);
    let mut normalized = PathBuf::new();
    let mut has_component = false;
    for comp in path.components() {
        match comp {
            Component::Normal(part) => {
                normalized.push(part);
                has_component = true;
            }
            _ => return None,
        }
    }
    has_component.then_some(normalized)
}

fn normalize_key(rel: &str, case_insensitive: bool) -> String {
    if case_insensitive {
        rel.to_ascii_lowercase()
    } else {
        rel.to_string()
    }
}

fn check_tracked_file(
    path: &Path,
    rel: &str,
    entry: &ManifestEntry,
    verify_hash: bool,
    modified: &mut Vec<String>,
    missing: &mut Vec<String>,
) {
    let meta = match fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            missing.push(rel.to_string());
            return;
        }
        Err(_) => {
            modified.push(rel.to_string());
            return;
        }
    };

    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        modified.push(rel.to_string());
        return;
    }

    if meta.len() != entry.size {
        modified.push(rel.to_string());
        return;
    }

    if verify_hash {
        match sha256_hex_bounded(path, entry.size) {
            Ok(Some(actual)) if actual.eq_ignore_ascii_case(&entry.sha256) => {}
            _ => modified.push(rel.to_string()),
        }
    }
}

fn is_safe_relative_symlink_target(rel_path: &Path, target: &str) -> bool {
    if target.is_empty()
        || target.starts_with('/')
        || target.contains('\\')
        || target.contains('\0')
    {
        return false;
    }
    let bytes = target.as_bytes();
    if bytes.len() >= 2 && bytes[1] == b':' {
        return false;
    }
    let mut depth = rel_path
        .parent()
        .map(|p| p.components().count())
        .unwrap_or(0) as isize;
    for part in target.split('/') {
        match part {
            "" | "." => continue,
            ".." => {
                depth -= 1;
                if depth < 0 {
                    return false;
                }
            }
            _ => depth += 1,
        }
    }
    true
}

fn check_tracked_symlink(
    full_path: &Path,
    rel: &str,
    expected_target: &str,
    modified: &mut Vec<String>,
    missing: &mut Vec<String>,
) {
    let meta = match fs::symlink_metadata(full_path) {
        Ok(meta) => meta,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            missing.push(rel.to_string());
            return;
        }
        Err(_) => {
            modified.push(rel.to_string());
            return;
        }
    };
    if !meta.file_type().is_symlink() {
        modified.push(rel.to_string());
        return;
    }
    match fs::read_link(full_path) {
        Ok(actual) => {
            let actual_norm = actual.to_string_lossy().replace('\\', "/");
            if actual_norm != expected_target {
                modified.push(rel.to_string());
            }
        }
        Err(_) => modified.push(rel.to_string()),
    }
}

fn sha256_hex_bounded(path: &Path, expected_size: u64) -> std::io::Result<Option<String>> {
    let file = File::open(path)?;
    let opened_meta = file.metadata()?;
    if !opened_meta.is_file() || opened_meta.len() != expected_size {
        return Ok(None);
    }
    let mut reader = file.take(expected_size.saturating_add(1));
    let mut hasher = Sha256::new();
    let mut buf = [0u8; STREAM_BUF_SIZE];
    let mut total: u64 = 0;
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        total = total.saturating_add(n as u64);
        if total > expected_size {
            return Ok(None);
        }
        hasher.update(&buf[..n]);
    }
    if total != expected_size {
        return Ok(None);
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{byte:02x}");
    }
    Ok(Some(hex))
}

fn is_ignored_dir(name: &str, case_insensitive_fs: bool) -> bool {
    if case_insensitive_fs {
        IGNORED_DIRS.iter().any(|d| d.eq_ignore_ascii_case(name))
    } else {
        IGNORED_DIRS.contains(&name)
    }
}

fn is_ignored_file(name: &str, case_insensitive_fs: bool) -> bool {
    let matched_exact = if case_insensitive_fs {
        IGNORED_FILES.iter().any(|f| f.eq_ignore_ascii_case(name))
    } else {
        IGNORED_FILES.contains(&name)
    };
    if matched_exact {
        return true;
    }
    let lower = name.to_ascii_lowercase();
    IGNORED_SUFFIXES.iter().any(|suffix| lower.ends_with(suffix))
}

struct WatchScanContext<'a> {
    allowed_exts: &'a HashSet<String>,
    allowed_filenames: &'a HashSet<String>,
    allowed_stems: &'a HashSet<String>,
    recursive: bool,
    known_tracked: &'a HashSet<String>,
    case_insensitive_fs: bool,
}

const MAX_WATCH_SCAN_DEPTH: usize = 64;

fn is_symlink_or_junction(path: &Path, file_type: &fs::FileType) -> bool {
    if file_type.is_symlink() {
        return true;
    }
    #[cfg(windows)]
    if file_type.is_dir() {
        use std::os::windows::fs::MetadataExt;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
        if let Ok(meta) = fs::symlink_metadata(path) {
            if (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0
                && fs::read_link(path).is_ok()
            {
                return true;
            }
        }
    }
    #[cfg(not(windows))]
    let _ = path;
    false
}

fn scan_watched_dir(dir: &Path, rel_prefix: &str, ctx: &WatchScanContext<'_>, extra: &mut Vec<String>) {
    scan_watched_dir_inner(dir, rel_prefix, ctx, extra, 0);
}

fn scan_watched_dir_inner(
    dir: &Path,
    rel_prefix: &str,
    ctx: &WatchScanContext<'_>,
    extra: &mut Vec<String>,
    depth: usize,
) {
    if depth >= MAX_WATCH_SCAN_DEPTH {
        extra.push(rel_prefix.to_string());
        return;
    }
    let Ok(dir_meta) = fs::symlink_metadata(dir) else {
        return;
    };
    if is_symlink_or_junction(dir, &dir_meta.file_type()) {
        extra.push(rel_prefix.to_string());
        return;
    }
    if !dir_meta.file_type().is_dir() {
        return;
    }

    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };

    for entry in entries.flatten() {
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        let entry_path = entry.path();
        let name = entry.file_name().to_string_lossy().to_string();
        let rel = format!("{rel_prefix}/{name}");
        let norm_name = normalize_key(&name, ctx.case_insensitive_fs);

        // Allow manifest-tracked symlinks (verified via manifest.symlinks); flag any untracked
        // symlink or Windows NTFS directory junction without traversing into its target.
        if is_symlink_or_junction(&entry_path, &file_type) {
            if !ctx.known_tracked.contains(&normalize_key(&rel, ctx.case_insensitive_fs)) {
                extra.push(rel);
            }
            continue;
        }

        if file_type.is_dir() {
            if is_ignored_dir(&name, ctx.case_insensitive_fs) {
                continue;
            }
            if ctx.recursive {
                scan_watched_dir_inner(&entry_path, &rel, ctx, extra, depth + 1);
            } else if ctx.allowed_stems.contains(&norm_name) {
                // Catch package-directory hooks (e.g. `site-packages/sitecustomize/__init__.py`
                // or `python/obsyc/__init__.py`) even in non-recursive watched roots.
                extra.push(rel);
            }
            continue;
        }

        if !file_type.is_file() || is_ignored_file(&name, ctx.case_insensitive_fs) {
            continue;
        }

        let ext = Path::new(&name)
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .unwrap_or_default();
        let stem = Path::new(&name)
            .file_stem()
            .and_then(|s| s.to_str())
            .map(|s| normalize_key(s, ctx.case_insensitive_fs))
            .unwrap_or_default();
        let base_stem = stem.split('.').next().unwrap_or("");
        let matched_ext = !ext.is_empty() && ctx.allowed_exts.contains(&ext);
        let matched_name = ctx.allowed_filenames.contains(&norm_name)
            || (!base_stem.is_empty() && ctx.allowed_stems.contains(base_stem));

        if !matched_ext && !matched_name {
            continue;
        }

        if !ctx.known_tracked.contains(&normalize_key(&rel, ctx.case_insensitive_fs)) {
            extra.push(rel);
        }
    }
}

/// Run a two-stage startup verification on the runtime root:
/// 1. Immediate Fast check (Tier 1 hashes + Tier 2 sizes) and emit `IntegrityChanged` right away.
/// 2. If the manifest signature is valid (`OfficialClean` or `OfficialModified`), follow up with
///    a background Full check (full Tier 2 SHA-256) so same-size Tier 2 edits are also caught on
///    startup, emitting `IntegrityChanged` again if the semantic outcome changes.
fn io_error_report(mode: IntegrityMode) -> IntegrityReport {
    let report = IntegrityReport::simple(
        IntegrityStatus::UnofficialBuild,
        IntegrityReason::IoError,
        mode,
    );
    obsyc_telemetry::set_integrity_tags(report.status.as_str(), report.reason.as_str());
    report
}

pub fn run_startup_check(events: &obsyc_obsyc::EventBus) -> IntegrityReport {
    let Ok(root) = obsyc_storage::get_exe_directory() else {
        let report = io_error_report(IntegrityMode::Fast);
        let _ = events.emit(obsyc_obsyc::CoreEvent::IntegrityChanged);
        return report;
    };
    let state = IntegrityState::shared();
    run_startup_check_with(events, |mode| state.check_now(&root, mode))
}

fn run_startup_check_with<F>(events: &obsyc_obsyc::EventBus, mut check_fn: F) -> IntegrityReport
where
    F: FnMut(IntegrityMode) -> (IntegrityReport, bool),
{
    let (fast_report, _) = check_fn(IntegrityMode::Fast);
    let _ = events.emit(obsyc_obsyc::CoreEvent::IntegrityChanged);

    if matches!(
        fast_report.status,
        IntegrityStatus::OfficialClean | IntegrityStatus::OfficialModified
    ) {
        let (full_report, changed) = check_fn(IntegrityMode::Full);
        if changed {
            let _ = events.emit(obsyc_obsyc::CoreEvent::IntegrityChanged);
        }
        return full_report;
    }

    fast_report
}

/// Run an explicit Full recheck and emit `IntegrityChanged` when the semantic outcome changes.
pub fn run_explicit_recheck(events: &obsyc_obsyc::EventBus) -> IntegrityReport {
    let (report, changed) = match obsyc_storage::get_exe_directory() {
        Ok(root) => IntegrityState::shared().check_full_with_policy(
            &root,
            FULL_RECHECK_COOLDOWN,
            true,
            true,
        ),
        Err(_) => (io_error_report(IntegrityMode::Full), true),
    };
    if changed {
        let _ = events.emit(obsyc_obsyc::CoreEvent::IntegrityChanged);
    }
    report
}

/// Non-blocking pre-task Fast recheck with cooldown and update-in-progress guard.
pub fn trigger_fast_recheck_async(events: Arc<obsyc_obsyc::EventBus>, is_updating: bool) {
    if is_updating {
        return;
    }
    tokio::task::spawn_blocking(move || {
        let Ok(root) = obsyc_storage::get_exe_directory() else {
            return;
        };
        if let Some((_, true)) = IntegrityState::shared().check_fast_if_due(&root, Instant::now()) {
            let _ = events.emit(obsyc_obsyc::CoreEvent::IntegrityChanged);
        }
    });
}

/// Return the cached integrity report, or run an initial Fast check synchronously on the runtime root.
pub fn get_or_check_fast_runtime() -> IntegrityReport {
    if let Some(report) = IntegrityState::shared().cached() {
        return report;
    }
    match obsyc_storage::get_exe_directory() {
        Ok(root) => IntegrityState::shared().get_or_check_fast(&root),
        Err(_) => io_error_report(IntegrityMode::Fast),
    }
}

/// Run a Full verification (used during diagnostic log export) and refresh the shared cache,
/// reusing a Full check completed within `FULL_EXPORT_REUSE_WINDOW`.
pub fn run_full_check_and_update() -> IntegrityReport {
    match obsyc_storage::get_exe_directory() {
        Ok(root) => IntegrityState::shared()
            .check_full_with_policy(&root, FULL_EXPORT_REUSE_WINDOW, false, false)
            .0,
        Err(_) => io_error_report(IntegrityMode::Full),
    }
}

fn sanitize_path_line(value: &str) -> String {
    const MAX_LINE_CHARS: usize = 160;
    let mut cleaned = String::with_capacity(value.len().min(MAX_LINE_CHARS));
    for (count, ch) in value.chars().enumerate() {
        if count >= MAX_LINE_CHARS {
            cleaned.push_str("...");
            break;
        }
        if ch.is_control() {
            cleaned.push(' ');
        } else {
            cleaned.push(ch);
        }
    }
    cleaned.trim().to_string()
}

/// Format a compact, privacy-safe `[Integrity]` section for `export-manifest.txt`.
/// Includes sanitized install-relative paths (never absolute local paths or usernames),
/// unlike `IntegrityReport::summary()` which omits file paths altogether.
pub fn format_manifest_section(report: &IntegrityReport) -> String {
    use std::fmt::Write as _;
    let mut out = String::from("\n[Integrity]\n");
    let _ = writeln!(out, "  Status: {}", report.status.as_str());
    let _ = writeln!(out, "  Reason: {}", report.reason.as_str());
    let _ = writeln!(out, "  Mode: {}", sanitize_path_line(&report.mode));
    let _ = writeln!(out, "  Checked at: {}", sanitize_path_line(&report.checked_at));
    if let Some(ver) = &report.manifest_version {
        let _ = writeln!(out, "  Manifest version: {}", sanitize_path_line(ver));
    }
    if let Some(commit) = &report.manifest_commit {
        let _ = writeln!(out, "  Manifest commit: {}", sanitize_path_line(commit));
    }
    let _ = writeln!(
        out,
        "  Changes: modified={}, missing={}, extra={}",
        report.modified_count, report.missing_count, report.extra_count
    );

    for (label, total, items) in [
        ("Modified files", report.modified_count, &report.modified_files),
        ("Missing files", report.missing_count, &report.missing_files),
        ("Extra files", report.extra_count, &report.extra_files),
    ] {
        if total == 0 && items.is_empty() {
            continue;
        }
        let _ = writeln!(out, "  {label} ({total}):");
        for item in items.iter().take(MAX_REPORTED_FILES) {
            let _ = writeln!(out, "    - {}", sanitize_path_line(item));
        }
        if total > items.len().min(MAX_REPORTED_FILES) {
            let _ = writeln!(out, "    ... ({} more)", total - items.len().min(MAX_REPORTED_FILES));
        }
    }
    out
}

#[cfg(test)]
mod tests;

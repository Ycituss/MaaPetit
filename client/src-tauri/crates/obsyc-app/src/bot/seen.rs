//! Bounded, persistent dedupe for inbound command messages.
//!
//! QQ may redeliver an event and WeChat may replay a poll batch after a
//! reconnect or restart. The gateway stores fingerprints of recently handled
//! command identities on disk so a duplicate start/stop command is executed at
//! most once, while releasing pure-reply claims if dispatch is dropped before
//! execution.

use obsyc_storage::write_atomic;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

const TTL_SECS: u64 = 600;
const LIMIT: usize = 1024;
const FALLBACK_BUCKET_SECS: u64 = 30;
const SEEN_FILENAME: &str = "bot-seen-commands.json";

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Deterministic 128-bit digest (two independent 64-bit FNV-1a lanes) so raw
/// message IDs and command text are never persisted in plaintext.
fn digest_hex(parts: &[&str]) -> String {
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h2: u64 = 0xaf63_dc4c_8601_ec8c;
    for part in parts {
        for &byte in &(part.len() as u64).to_be_bytes() {
            h1 ^= u64::from(byte);
            h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
            h2 ^= u64::from(byte.wrapping_add(0x5a));
            h2 = h2.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        }
        for &byte in part.as_bytes() {
            h1 ^= u64::from(byte);
            h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
            h2 ^= u64::from(byte);
            h2 = h2.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        }
    }
    format!("{h1:016x}{h2:016x}")
}

#[derive(Serialize, Deserialize)]
struct PersistedSeen {
    entries: Vec<PersistedEntry>,
}

#[derive(Serialize, Deserialize)]
struct PersistedEntry {
    key: String,
    expires_at: u64,
}

#[derive(Default)]
struct SeenTable {
    in_flight: std::collections::HashSet<String>,
    entries: HashMap<String, u64>,
    order: VecDeque<String>,
    path: Option<PathBuf>,
    loaded: bool,
}

impl SeenTable {
    fn for_data_dir(data_dir: &Path) -> Self {
        Self {
            in_flight: Default::default(),
            entries: HashMap::new(),
            order: VecDeque::new(),
            path: Some(data_dir.join("config").join(SEEN_FILENAME)),
            loaded: false,
        }
    }

    fn ensure_loaded(&mut self, now_secs: u64) {
        if self.loaded {
            return;
        }
        self.loaded = true;
        let Some(path) = &self.path else {
            return;
        };
        let bytes = match std::fs::read(path) {
            Ok(bytes) => bytes,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return,
            Err(_) => {
                log::warn!("bot seen dedupe store unreadable; falling back to empty table");
                return;
            }
        };
        let Ok(persisted) = serde_json::from_slice::<PersistedSeen>(&bytes) else {
            log::warn!("bot seen dedupe store corrupt; falling back to empty table");
            return;
        };
        for entry in persisted.entries {
            if entry.expires_at > now_secs && !self.entries.contains_key(&entry.key) {
                self.entries.insert(entry.key.clone(), entry.expires_at);
                self.order.push_back(entry.key);
            }
        }
        self.enforce_limit();
    }

    fn prune(&mut self, now_secs: u64) {
        while let Some(key) = self.order.front() {
            let Some(&expires_at) = self.entries.get(key) else {
                self.order.pop_front();
                continue;
            };
            if expires_at > now_secs {
                break;
            }
            let key = self.order.pop_front().unwrap_or_default();
            self.entries.remove(&key);
        }
    }

    fn enforce_limit(&mut self) {
        while self.entries.len() > LIMIT {
            if let Some(oldest) = self.order.pop_front() {
                self.entries.remove(&oldest);
            } else {
                break;
            }
        }
    }

    fn claim_at(&mut self, key: &str, now_secs: u64) -> bool {
        self.ensure_loaded(now_secs);
        self.prune(now_secs);
        !self.entries.contains_key(key) && self.in_flight.insert(key.to_owned())
    }

    fn commit_at(&mut self, key: &str, now_secs: u64) {
        if !self.in_flight.remove(key) {
            return;
        }
        self.entries.insert(key.to_owned(), now_secs.saturating_add(TTL_SECS));
        self.order.push_back(key.to_owned());
        self.enforce_limit();
        self.persist(now_secs);
    }

    fn release(&mut self, key: &str) {
        self.in_flight.remove(key);
    }

    fn persist(&mut self, now_secs: u64) {
        self.prune(now_secs);
        let Some(path) = &self.path else {
            return;
        };
        let entries: Vec<_> = self
            .order
            .iter()
            .filter_map(|key| {
                self.entries.get(key).map(|&expires_at| PersistedEntry {
                    key: key.clone(),
                    expires_at,
                })
            })
            .collect();
        if let Ok(data) = serde_json::to_vec(&PersistedSeen { entries }) {
            if let Err(err) = write_atomic(path, data) {
                log::warn!("bot seen dedupe store write failed: {err}");
            }
        }
    }
}

static SEEN_STORES: LazyLock<Mutex<HashMap<PathBuf, SeenTable>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// Build a canonical dedupe key. If `id` is empty, falls back to a short-bucket
/// fingerprint over `(channel, owner, normalized_command, time_bucket)` so
/// missing IDs cannot blindly replay the same command.
fn make_key(channel: &str, id: &str, owner: &str, content: &str, now_secs: u64) -> String {
    let trimmed = id.trim();
    if !trimmed.is_empty() {
        digest_hex(&["id", channel, trimmed])
    } else {
        let bucket = (now_secs / FALLBACK_BUCKET_SECS).to_string();
        let normalized = content.trim();
        digest_hex(&["fallback", channel, owner, normalized, &bucket])
    }
}

pub struct InboundClaim {
    data_dir: PathBuf,
    key: String,
    settled: bool,
}

impl InboundClaim {
    /// Persist this handled command so replays across restarts are suppressed.
    pub fn commit(mut self) {
        self.settled = true;
        let now = now_unix_secs();
        if let Ok(mut map) = SEEN_STORES.lock() {
            if let Some(table) = map.get_mut(&self.data_dir) {
                table.commit_at(&self.key, now);
            }
        }
    }

    /// Release an unexecuted claim (e.g. when a pure reply is dropped by a full
    /// queue) so a subsequent retry is not silently lost.
    pub fn release(mut self) {
        self.settled = true;
        if let Ok(mut map) = SEEN_STORES.lock() {
            if let Some(table) = map.get_mut(&self.data_dir) {
                table.release(&self.key);
            }
        }
    }
}

impl Drop for InboundClaim {
    fn drop(&mut self) {
        if !self.settled {
            if let Ok(mut map) = SEEN_STORES.lock() {
                if let Some(table) = map.get_mut(&self.data_dir) {
                    table.release(&self.key);
                }
            }
        }
    }
}

/// Claim an inbound command identity for execution.
/// Returns `None` if already seen within the TTL window.
pub fn claim_inbound(
    data_dir: &Path,
    channel: &str,
    id: &str,
    owner: &str,
    content: &str,
) -> Option<InboundClaim> {
    let now = now_unix_secs();
    let key = make_key(channel, id, owner, content, now);
    let claimed = SEEN_STORES
        .lock()
        .ok()
        .is_none_or(|mut map| {
            let table = map
                .entry(data_dir.to_path_buf())
                .or_insert_with(|| SeenTable::for_data_dir(data_dir));
            table.claim_at(&key, now)
        });
    claimed.then(|| InboundClaim {
        data_dir: data_dir.to_path_buf(),
        key,
        settled: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn duplicate_inbound_message_is_rejected_until_ttl() {
        let mut table = SeenTable::default();
        let t0 = 1_700_000_000;
        assert!(table.claim_at("k1", t0));
        table.commit_at("k1", t0);
        assert!(!table.claim_at("k1", t0 + TTL_SECS - 1));
        assert!(table.claim_at("k2", t0 + TTL_SECS - 1));
        assert!(table.claim_at("k1", t0 + TTL_SECS));
        assert!(!table.claim_at("k2", t0 + TTL_SECS));
    }

    #[test]
    fn dedupe_keeps_a_bounded_window() {
        let mut table = SeenTable::default();
        let t0 = 1_700_000_000;
        for index in 0..LIMIT {
            assert!(table.claim_at(&format!("qq:{index}"), t0));
            table.commit_at(&format!("qq:{index}"), t0);
        }
        assert!(!table.claim_at("qq:0", t0));
        assert!(table.claim_at(&format!("qq:{LIMIT}"), t0));
        table.commit_at(&format!("qq:{LIMIT}"), t0);
        assert!(!table.claim_at("qq:1", t0));
        assert!(table.claim_at("qq:0", t0));
    }

    #[test]
    fn empty_id_uses_fallback_fingerprint_and_release_allows_retry() {
        let dir = tempfile::tempdir().unwrap();
        let first = claim_inbound(dir.path(), "qq", "", "user-1", "/状态").unwrap();
        assert!(claim_inbound(dir.path(), "qq", "   ", "user-1", "/状态").is_none());
        // Different command from same user is still allowed.
        let other = claim_inbound(dir.path(), "qq", "", "user-1", "/菜单").unwrap();
        other.commit();
        // Releasing a dropped reply allows a retry.
        first.release();
        assert!(claim_inbound(dir.path(), "qq", "", "user-1", "/状态").is_some());
    }

    #[test]
    fn only_committed_claims_survive_interleaved_release_and_restart() {
        let dir = tempfile::tempdir().unwrap();
        let mut table = SeenTable::for_data_dir(dir.path());
        assert!(table.claim_at("a", 10));
        assert!(table.claim_at("b", 11));
        table.commit_at("b", 12);
        assert!(!table.claim_at("a", 13));
        for released in [false, true] {
            if released {
                table.release("a");
            }
            let mut restored = SeenTable::for_data_dir(dir.path());
            assert!(restored.claim_at("a", 14));
            assert!(!restored.claim_at("b", 14));
        }
    }

    #[test]
    fn persisted_seen_table_survives_restart_and_recovers_from_corruption() {
        let dir = tempfile::tempdir().unwrap();
        let t0 = 1_700_000_000;
        let key = make_key("weixin", "msg-42", "owner", "/开始自动流 1", t0);

        let mut writer = SeenTable::for_data_dir(dir.path());
        assert!(writer.claim_at(&key, t0));
        writer.commit_at(&key, t0);

        // Persisted file must not store raw message IDs or command text.
        let path = dir.path().join("config").join(SEEN_FILENAME);
        let raw = std::fs::read_to_string(&path).unwrap();
        assert!(!raw.contains("msg-42") && !raw.contains("开始自动流"));

        // Fresh process/table reloads the persisted dedupe entry.
        let mut reloaded = SeenTable::for_data_dir(dir.path());
        assert!(!reloaded.claim_at(&key, t0 + 10));
        assert!(reloaded.claim_at(&key, t0 + TTL_SECS));

        // Corrupt file falls back cleanly to an empty table without panicking.
        std::fs::write(&path, b"{not valid json").unwrap();
        let mut recovered = SeenTable::for_data_dir(dir.path());
        assert!(recovered.claim_at(&key, t0 + 10));
    }
}

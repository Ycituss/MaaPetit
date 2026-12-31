//! Locked-secret scanning, degraded-view masking, and explicit reset.
use super::{
    crypto::{CipherSlot, ConfigCipher},
    locations::{self, LogicalSecretKey},
    LockedSecretEntry, OpenConfigResponse,
    Operation::Open,
    SecretErrorKind::StoreUnavailable,
    SecretLockStatus, PREFIX,
};
use crate::keychain::CredentialStore;
use crate::redact::remove_legacy_webhooks;
use serde_json::Value;
use std::collections::{HashMap, HashSet};

#[derive(Clone, Debug)]
pub(super) struct LockedFieldRecord {
    pub(super) raw_value: String,
    pub(super) is_legacy_coexisting: bool,
}

#[derive(Default)]
pub(super) struct LockedSnapshot {
    pub(super) records: HashMap<LogicalSecretKey, LockedFieldRecord>,
    pub(super) ordered: Vec<LockedSecretEntry>,
    pub(super) store_error: Option<String>,
    pub(super) has_locked_v2: bool,
    pub(super) decrypted_v2_count: usize,
    pub(super) has_legacy_candidates: bool,
    pub(super) has_legacy_coexisting: bool,
}

impl LockedSnapshot {
    pub(super) fn is_locked_v2(&self, key: &LogicalSecretKey) -> bool {
        self.records
            .get(key)
            .is_some_and(|record| !record.is_legacy_coexisting)
    }

    pub(super) fn lookup(
        &self,
        key: &LogicalSecretKey,
    ) -> Option<(LogicalSecretKey, &LockedFieldRecord)> {
        if let Some(rec) = self.records.get(key) {
            return Some((key.clone(), rec));
        }
        if let Some(alt) = key.other_container() {
            if let Some(rec) = self.records.get(&alt) {
                return Some((alt, rec));
            }
        }
        None
    }
}

/// Scan a config snapshot for all undecryptable `enc:v2:` fields (and coexisting legacy secrets).
pub(super) fn scan_locked_snapshot(
    store: &dyn CredentialStore,
    project: &str,
    config: &Value,
) -> LockedSnapshot {
    scan_locked_snapshot_with_slot(store, project, config).0
}

pub(super) fn scan_locked_snapshot_with_slot(
    store: &dyn CredentialStore,
    project: &str,
    config: &Value,
) -> (LockedSnapshot, CipherSlot) {
    let empty_skips = HashSet::new();
    let mut cipher = ConfigCipher::new(store, project, Open, &empty_skips, false);
    let mut snap = LockedSnapshot::default();
    let mut legacy_candidates: Vec<(LogicalSecretKey, String)> = Vec::new();

    for loc in locations::collect(config) {
        if loc.raw.is_empty() {
            continue;
        }
        if loc.raw.starts_with(PREFIX) {
            match cipher.decrypt_v2(&loc.raw, &loc.aad) {
                Ok(_) => {
                    snap.decrypted_v2_count += 1;
                }
                Err(err) => {
                    snap.has_locked_v2 = true;
                    if err.kind == StoreUnavailable && snap.store_error.is_none() {
                        snap.store_error = Some(err.message.clone());
                    }
                    snap.ordered.push(LockedSecretEntry {
                        scope: loc.scope,
                        field: loc.field,
                        reason: err.kind,
                    });
                    snap.records.insert(
                        loc.key,
                        LockedFieldRecord {
                            raw_value: loc.raw,
                            is_legacy_coexisting: false,
                        },
                    );
                }
            }
        } else {
            // Capture all coexisting legacy/plaintext secrets across sensitive scopes
            // so ordinary saves by another account do not trigger false mixedKeyRejected.
            legacy_candidates.push((loc.key, loc.raw));
        }
    }

    snap.has_legacy_candidates = !legacy_candidates.is_empty();
    // If any v2 secret is locked, also protect coexisting legacy v1/XOR secrets so saving
    // ordinary settings doesn't submit legacy plaintext and trip the single-KEK guard.
    if snap.has_locked_v2 {
        for (key, raw_value) in legacy_candidates {
            if !snap.records.contains_key(&key) {
                snap.has_legacy_coexisting = true;
                snap.records.insert(
                    key,
                    LockedFieldRecord {
                        raw_value,
                        is_legacy_coexisting: true,
                    },
                );
            }
        }
    }

    (snap, cipher.cipher)
}

/// Blank out locked fields in a view before returning it to desktop frontend,
/// and return the JSON pointer paths to skip in `ConfigCipher::walk(Open)`.
pub(super) fn mask_locked_fields_for_open(
    config: &mut Value,
    snap: &LockedSnapshot,
) -> HashSet<String> {
    let mut skip_paths = HashSet::new();
    if snap.records.is_empty() {
        return skip_paths;
    }
    // 共存旧密文/明文只用于保存时原样回填，不属于“其他账户锁定”，不能脱敏或上报给前端。
    for loc in locations::collect(config) {
        if !snap.is_locked_v2(&loc.key) {
            continue;
        }
        loc.address.mask_in(config);
        skip_paths.insert(loc.address.skip_path());
    }
    skip_paths
}

/// Inspect locked status without mutating config.
pub(super) fn inspect_locked_with_store(
    store: &dyn CredentialStore,
    project: &str,
    config: &Value,
) -> SecretLockStatus {
    let snap = scan_locked_snapshot(store, project, config);
    SecretLockStatus {
        locked_secrets: snap.ordered,
        store_error: snap.store_error,
    }
}

/// Leniently open config for desktop view: undecryptable `enc:v2:` fields are blanked
/// and reported in `locked_secrets` instead of blocking startup.
pub(super) fn open_lenient_with_store(
    store: &dyn CredentialStore,
    project: &str,
    mut config: Value,
) -> OpenConfigResponse {
    remove_legacy_webhooks(&mut config);
    crate::future_channels::mask(&mut config);
    let (snap, loaded_slot) = scan_locked_snapshot_with_slot(store, project, &config);
    let skip_paths = mask_locked_fields_for_open(&mut config, &snap);
    let mut opener =
        ConfigCipher::with_cipher_slot(store, project, Open, &skip_paths, false, loaded_slot);
    if let Err(err) = opener.walk(&mut config, "", "") {
        log::warn!(
            "config_secrets: lenient open encountered unexpected error: {}",
            err
        );
    }
    OpenConfigResponse {
        config,
        locked_secrets: snap.ordered,
        store_error: snap.store_error,
    }
}

/// Inspect locked secrets once for reset, returning `Err` if the OS credential store is
/// temporarily unavailable so callers can abort before writing backups or mutating disk.
pub(super) fn prepare_reset_locked_with_store(
    store: &dyn CredentialStore,
    project: &str,
    config: &Value,
) -> Result<LockedSnapshot, String> {
    let snap = scan_locked_snapshot(store, project, config);
    if snap.store_error.is_some() {
        return Err("系统凭据库不可用，已中止重置；请稍后重试".to_string());
    }
    Ok(snap)
}

/// Clear all undecryptable `enc:v2:` fields in-place using a previously captured snapshot.
pub(super) fn apply_reset_locked_with_snapshot(
    store: &dyn CredentialStore,
    project: &str,
    config: &mut Value,
    snap: &LockedSnapshot,
) -> OpenConfigResponse {
    remove_legacy_webhooks(config);
    // Clear only locked v2 fields (not legacy v1/XOR which can now migrate cleanly)
    for loc in locations::collect(config) {
        if snap.is_locked_v2(&loc.key) {
            loc.address.reset_in(config);
        }
    }
    open_lenient_with_store(store, project, config.clone())
}

#[cfg(test)]
pub(super) fn reset_locked_with_store(
    store: &dyn CredentialStore,
    project: &str,
    config: &mut Value,
) -> OpenConfigResponse {
    remove_legacy_webhooks(config);
    let snap = scan_locked_snapshot(store, project, config);
    apply_reset_locked_with_snapshot(store, project, config, &snap)
}

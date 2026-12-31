//! One verified record per local data directory and application identity.
//! Only the transaction state is stored outside the OS credential store.
use super::{Fault, Result};
use obsyc_credentials as credential_store;
use obsyc_storage as utils;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    path::PathBuf,
    sync::Mutex,
};

const ACTIVE: &str = "v1:active";
const PENDING_WRITE: &str = "v1:writing";
const SUSPENDED: &str = "v1:suspended";
const DELETING: &str = "v1:deleting";

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Binding {
    version: u8,
    pub(super) token: String,
    pub(super) owner: String,
    pub(super) bot: String,
    pub(super) context: String,
    pub(super) automatic: bool,
}

impl Binding {
    pub(super) fn new(
        token: String,
        owner: String,
        bot: String,
        context: String,
        automatic: bool,
    ) -> Result<Self> {
        let value = Self {
            version: 1,
            token,
            owner,
            bot,
            context,
            automatic,
        };
        value.validate()?;
        Ok(value)
    }

    // The delivery preference may change without changing the verified conversation.
    pub(super) fn identity(&self) -> [u8; 32] {
        let mut hash = Sha256::new();
        for value in [&self.owner, &self.bot, &self.token, &self.context] {
            hash.update(value.len().to_be_bytes());
            hash.update(value.as_bytes());
        }
        hash.finalize().into()
    }

    fn validate(&self) -> Result<()> {
        if self.version != 1
            || [&self.token, &self.owner, &self.bot, &self.context]
                .iter()
                .any(|s| s.trim().is_empty())
        {
            return Err(Fault::Damaged);
        }
        Ok(())
    }
}

pub(super) struct Vault {
    account: String,
    marker: PathBuf,
    _lock: File,
}

static LOCAL: Mutex<Option<Vault>> = Mutex::new(None);

pub(super) fn with_local<T>(operation: impl FnOnce(&Vault) -> Result<T>) -> Result<T> {
    let mut slot = LOCAL.lock().unwrap();
    let root = utils::get_app_data_dir().map_err(|_| Fault::Io)?;
    with_vault(&mut slot, root, super::APP_ID, operation)
}

// An existing handle must never reopen a directory another instance could have claimed.
pub(super) fn with_held<T>(operation: impl FnOnce(&Vault) -> Result<T>) -> Result<T> {
    let slot = LOCAL.lock().unwrap();
    operation(slot.as_ref().ok_or(super::Fault::Changed)?)
}

// Only erase a binding previously observed under our lock. A failed restore
// in a competing process must not become permission to delete on a later retry.
pub(super) fn unlink() -> Result<()> {
    let mut slot = LOCAL.lock().unwrap();
    slot.as_ref().ok_or(super::Fault::Expired)?.erase()?;
    *slot = None;
    Ok(())
}

fn with_vault<T>(
    slot: &mut Option<Vault>,
    root: PathBuf,
    app: &str,
    operation: impl FnOnce(&Vault) -> Result<T>,
) -> Result<T> {
    if slot.is_none() {
        *slot = Some(Vault::open(root, app)?);
    }
    let vault = slot.as_ref().unwrap();
    let result = operation(vault);
    // Keep exclusive ownership for active and interrupted transactions only.
    if matches!(vault.has_record(), Ok(false)) {
        *slot = None;
    }
    result
}

impl Vault {
    fn open(root: PathBuf, app: &str) -> Result<Self> {
        let root = root.canonicalize().map_err(|_| Fault::Io)?;
        let dir = root.join("config");
        fs::create_dir_all(&dir).map_err(|_| Fault::Io)?;
        let lock = File::options()
            .create(true)
            .truncate(false)
            .write(true)
            .open(dir.join("clawbot.lock"))
            .map_err(|_| Fault::Io)?;
        lock.try_lock().map_err(|_| Fault::Occupied)?;
        let mut hash = Sha256::new();
        hash.update(root.as_os_str().as_encoded_bytes());
        hash.update([0]);
        hash.update(app.as_bytes());
        let scope = format!("{:x}", hash.finalize());
        let account = format!("clawbot:v1:{scope}");
        let marker = dir.join(format!("clawbot-{scope}.state"));
        let vault = Self {
            account,
            marker,
            _lock: lock,
        };
        // The earlier desktop preview had one marker for the entire directory.
        // Claim it only if the matching credential exists, under the directory lock.
        let legacy = dir.join("clawbot.state");
        if !vault.has_record()?
            && legacy.try_exists().map_err(|_| Fault::Io)?
            && credential_store::get(&vault.account)
                .map_err(|_| Fault::Storage)?
                .is_some()
        {
            fs::rename(legacy, &vault.marker).map_err(|_| Fault::Io)?;
        }
        Ok(vault)
    }

    fn has_record(&self) -> Result<bool> {
        self.marker.try_exists().map_err(|_| Fault::Io)
    }

    fn mark(&self, status: &str) -> Result<()> {
        utils::write_atomic(&self.marker, status).map_err(|_| Fault::Io)
    }

    pub(super) fn load(&self) -> Result<Option<Binding>> {
        match fs::read_to_string(&self.marker) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(_) => return Err(Fault::Io),
            Ok(status) => match status.as_str() {
                ACTIVE => (),
                SUSPENDED => return Err(super::Fault::Revoked),
                DELETING => {
                    self.erase()?;
                    return Ok(None);
                }
                PENDING_WRITE => return Err(Fault::Pending),
                _ => return Err(Fault::Damaged),
            },
        }
        let raw = credential_store::get(&self.account)
            .map_err(|_| Fault::Storage)?
            .ok_or(Fault::Damaged)?;
        let binding: Binding = serde_json::from_str(&raw).map_err(|_| Fault::Damaged)?;
        binding.validate()?;
        Ok(Some(binding))
    }

    pub(super) fn verified(&self, identity: &[u8; 32]) -> Result<Binding> {
        self.load()?
            .filter(|binding| &binding.identity() == identity)
            .ok_or(super::Fault::Changed)
    }

    pub(super) fn save(&self, binding: &Binding) -> Result<()> {
        binding.validate()?;
        let raw = serde_json::to_string(binding).map_err(|_| Fault::Storage)?;
        self.mark(PENDING_WRITE)?;
        credential_store::set(&self.account, &raw).map_err(|_| Fault::Storage)?;
        if credential_store::get(&self.account)
            .map_err(|_| Fault::Storage)?
            .as_deref()
            != Some(raw.as_str())
        {
            return Err(Fault::Storage);
        }
        self.mark(ACTIVE)
    }

    pub(super) fn suspend(&self) -> Result<()> {
        self.mark(SUSPENDED)
    }

    pub(super) fn erase(&self) -> Result<()> {
        self.mark(DELETING)?;
        credential_store::delete(&self.account).map_err(|_| Fault::Storage)?;
        if credential_store::get(&self.account)
            .map_err(|_| Fault::Storage)?
            .is_some()
        {
            return Err(Fault::Pending);
        }
        fs::remove_file(&self.marker).map_err(|_| Fault::Io)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_incomplete_or_future_bindings() {
        assert!(Binding::new(String::new(), "o".into(), "b".into(), "c".into(), true).is_err());
        let mut b = Binding::new("t".into(), "o".into(), "b".into(), "c".into(), true).unwrap();
        b.version = 2;
        assert!(b.validate().is_err());
    }

    #[test]
    fn empty_probe_releases_directory_but_recovery_keeps_ownership() {
        let root =
            std::env::temp_dir().join(format!("wx-lock-{}", super::super::random().unwrap()));
        fs::create_dir(&root).unwrap();
        let mut slot = None;
        assert!(with_vault(&mut slot, root.clone(), "new", Vault::load)
            .unwrap()
            .is_none());
        let old = Vault::open(root.clone(), "previous").unwrap();
        old.mark(PENDING_WRITE).unwrap();
        drop(old);
        assert!(matches!(
            with_vault(&mut slot, root.clone(), "previous", Vault::load),
            Err(Fault::Pending)
        ));
        assert!(matches!(
            Vault::open(root.clone(), "new"),
            Err(Fault::Occupied)
        ));
        let old = slot.take().unwrap();
        fs::remove_file(&old.marker).unwrap();
        drop(old);
        fs::remove_file(root.join("config/clawbot.lock")).unwrap();
        fs::remove_dir(root.join("config")).unwrap();
        fs::remove_dir(root).unwrap();
    }

    #[test]
    #[cfg(windows)]
    fn windows_restart_roundtrip_and_interrupted_cleanup() {
        let root =
            std::env::temp_dir().join(format!("wx-test-{}", super::super::random().unwrap()));
        fs::create_dir(&root).unwrap();
        let open = || Vault::open(root.clone(), "fixture");
        let v = open().unwrap();
        assert!(open().is_err());
        assert!(v.load().unwrap().is_none());
        let mut b = Binding::new(
            "token-fixture".into(),
            "owner-fixture".into(),
            "bot-fixture".into(),
            "context-fixture".into(),
            false,
        )
        .unwrap();
        v.save(&b).unwrap();
        let original = b.identity();
        fs::remove_file(&v.marker).unwrap();
        assert!(matches!(
            v.verified(&original),
            Err(super::super::Fault::Changed)
        ));
        assert!(matches!(open(), Err(Fault::Occupied)));
        b.owner = "other-fixture".into();
        v.save(&b).unwrap();
        assert!(matches!(
            v.verified(&original),
            Err(super::super::Fault::Changed)
        ));
        b.owner = "owner-fixture".into();
        v.save(&b).unwrap();
        let legacy = root.join("config/clawbot.state");
        fs::rename(&v.marker, &legacy).unwrap();
        drop(v);
        let other = Vault::open(root.clone(), "separate").unwrap();
        assert!(other.load().unwrap().is_none());
        other.erase().unwrap();
        drop(other);
        assert!(legacy.exists());
        let v = open().unwrap();
        assert!(!legacy.exists());
        assert!(!v.load().unwrap().unwrap().automatic);
        b.automatic = true;
        v.save(&b).unwrap();
        assert!(v.verified(&original).unwrap().automatic);
        drop(v);
        let v = open().unwrap();
        let original_marker = v.marker.clone();
        drop(v);
        let other = Vault::open(root.clone(), "separate").unwrap();
        assert_ne!(original_marker, other.marker);
        other.erase().unwrap();
        drop(other);
        let v = open().unwrap();
        let restored = v.load().unwrap().unwrap();
        assert!(restored.automatic && restored.token == b.token && restored.context == b.context);
        assert_eq!(fs::read_to_string(&v.marker).unwrap(), ACTIVE);
        v.suspend().unwrap();
        drop(v);
        let v = open().unwrap();
        assert!(matches!(v.load(), Err(super::super::Fault::Revoked)));
        v.mark("unknown").unwrap();
        assert!(v.load().is_err());
        assert_eq!(fs::read_to_string(&v.marker).unwrap(), "unknown");
        v.mark(PENDING_WRITE).unwrap();
        assert!(v.load().is_err());
        v.mark(DELETING).unwrap();
        drop(v);
        let v = open().unwrap();
        assert!(v.load().unwrap().is_none());
        assert!(credential_store::get(&v.account).unwrap().is_none());
        drop(v);
        fs::remove_file(root.join("config/clawbot.lock")).unwrap();
        fs::remove_dir(root.join("config")).unwrap();
        fs::remove_dir(root).unwrap();
    }
}

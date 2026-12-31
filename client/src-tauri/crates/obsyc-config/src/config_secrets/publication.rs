//! One encrypted publication document per host directory, source and paired device.
use super::*;
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    path::{Path, PathBuf},
};

pub struct PublicationFile {
    path: PathBuf,
    context: String,
    account: String,
    _lock: File,
}

const UNAVAILABLE_STATE: &str = "Publication credentials unavailable";

impl PublicationFile {
    pub fn lock(root: &Path, source: &str) -> Result<Self, String> {
        let dir = root.join("config/aggregator");
        fs::create_dir_all(&dir).map_err(|_| UNAVAILABLE_STATE)?;
        let dir = dir.canonicalize().map_err(|_| UNAVAILABLE_STATE)?;
        let scope = format!("publication/v1/cn/{source}");
        let context = format!("{scope}/{:?}", dir.as_os_str());
        let name = format!("{:x}", Sha256::digest(scope.as_bytes()));
        let lock = File::options()
            .create(true)
            .truncate(false)
            .write(true)
            .open(dir.join(format!("{name}.lock")))
            .map_err(|_| UNAVAILABLE_STATE)?;
        lock.lock().map_err(|_| UNAVAILABLE_STATE)?;
        Ok(Self {
            path: dir.join(format!("{name}.vault")),
            // The same file lock protects key creation, including helper processes.
            account: format!(
                "Obsyc-publication-{:x}",
                Sha256::digest(context.as_bytes())
            ),
            context,
            _lock: lock,
        })
    }

    fn decode(&self, text: &str) -> Result<String, String> {
        if !text.starts_with(PREFIX) {
            return Err(UNAVAILABLE_STATE.into());
        }
        open_field(&self.account, text, &self.context).map_err(|_| UNAVAILABLE_STATE.into())
    }

    pub fn read(&self) -> Result<Option<String>, String> {
        match fs::read_to_string(&self.path) {
            Ok(text) => self.decode(&text).map(Some),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(_) => Err(UNAVAILABLE_STATE.into()),
        }
    }

    pub fn save(&self, document: &str) -> Result<(), String> {
        let mut value = JsonString(document.to_owned());
        ConfigCipher::new(store(), &self.account, Seal, &HashSet::new(), false)
            .field(&mut value, &self.context, "")
            .map_err(|_| UNAVAILABLE_STATE)?;
        let sealed = value.as_str().ok_or(UNAVAILABLE_STATE)?;
        if self.decode(sealed)? != document {
            return Err(UNAVAILABLE_STATE.into());
        }
        obsyc_storage::write_atomic(&self.path, sealed).map_err(|_| UNAVAILABLE_STATE)?;
        if self.read()?.as_deref() != Some(document) {
            return Err(UNAVAILABLE_STATE.into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encrypted_document_is_bound_to_device_and_directory() {
        let root = tempfile::tempdir().unwrap();
        let first = PublicationFile::lock(root.path(), "web/a").unwrap();
        first.save("synthetic-owner").unwrap();
        let bytes = fs::read_to_string(&first.path).unwrap();
        assert!(!bytes.contains("synthetic-owner"));
        assert_eq!(first.read().unwrap().unwrap(), "synthetic-owner");
        let other_dir = tempfile::tempdir().unwrap();
        for other in [
            PublicationFile::lock(root.path(), "web/b").unwrap(),
            PublicationFile::lock(other_dir.path(), "web/a").unwrap(),
        ] {
            fs::write(&other.path, &bytes).unwrap();
            assert!(other.read().is_err());
        }
        fs::write(&first.path, "invalid").unwrap();
        assert!(first.read().is_err());
    }

    #[test]
    fn overlapping_receipts_update_the_latest_document() {
        let root = tempfile::tempdir().unwrap();
        let barrier = std::sync::Barrier::new(4);
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    barrier.wait();
                    let file = PublicationFile::lock(root.path(), "auto").unwrap();
                    let mut value = file.read().unwrap().unwrap_or_default();
                    value.push('x');
                    file.save(&value).unwrap();
                });
            }
        });
        let file = PublicationFile::lock(root.path(), "auto").unwrap();
        assert_eq!(file.read().unwrap().unwrap(), "xxxx");
    }
}

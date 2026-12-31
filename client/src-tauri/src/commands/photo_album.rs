//! Desktop-only checks for album export paths and publication of staged photos.
use std::{
    fs, io,
    path::{Component, Path, PathBuf},
};

const FORBIDDEN: &str = "PHOTO_ALBUM_EXPORT_INSIDE_GAME_DIR";

// A new export subfolder may not exist yet. Resolve links in its existing ancestors
// before appending the missing components. Reject ambiguous parent traversals.
fn resolved(path: &Path) -> io::Result<PathBuf> {
    if !path.is_absolute() || path.components().any(|c| c == Component::ParentDir) {
        return Err(io::ErrorKind::InvalidInput.into());
    }
    for parent in path.ancestors() {
        match fs::canonicalize(parent) {
            Ok(mut real) => {
                if parent != path {
                    real.push(path.strip_prefix(parent).expect("ancestor of path"));
                }
                if cfg!(any(windows, target_os = "macos")) {
                    real = PathBuf::from(real.to_string_lossy().to_lowercase());
                }
                return Ok(real);
            }
            Err(err) if err.kind() == io::ErrorKind::NotFound => continue,
            Err(err) => return Err(err),
        }
    }
    Err(io::ErrorKind::NotFound.into())
}

fn check(directory: &Path, protected: &[PathBuf]) -> Result<(), String> {
    let target = resolved(directory).map_err(|err| err.to_string())?;
    if target.components().any(|part| {
        matches!(
            part.as_os_str()
                .to_string_lossy()
                .to_ascii_lowercase()
                .as_str(),
            "petitplanet game" | "petitplanet_data" | "phdata"
        )
    }) {
        return Err(FORBIDDEN.into());
    }
    for root in protected {
        match resolved(root) {
            Ok(source) if target.starts_with(&source) => return Err(FORBIDDEN.into()),
            // A saved drive may be disconnected. It cannot alias a reachable target.
            Err(err) if err.kind() != io::ErrorKind::NotFound => return Err(err.to_string()),
            _ => {}
        }
    }
    Ok(())
}

#[tauri::command]
pub async fn check_album_destination(
    window: tauri::WebviewWindow,
    directory: PathBuf,
    protected: Vec<PathBuf>,
) -> Result<(), String> {
    if window.label() != "main" {
        return Err(FORBIDDEN.into());
    }
    tokio::task::spawn_blocking(move || check(&directory, &protected))
        .await
        .map_err(|err| err.to_string())?
}

// The filesystem decides whether two names collide, including case and Unicode
// aliases. Never replace a file created between the incremental check and rename.
fn publish(directory: &Path, token: &str, name: &str, incremental: bool) -> io::Result<bool> {
    let file = Path::new(name);
    let extension = file
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or_default();
    if token.len() != 32
        || !token.bytes().all(|b| b.is_ascii_hexdigit())
        || file.file_name() != Some(file.as_os_str())
        || name.contains(['/', '\\'])
        || (cfg!(windows) && name.contains(':'))
        || !matches!(
            extension.to_ascii_lowercase().as_str(),
            "png" | "jpg" | "jpeg" | "webp"
        )
    {
        return Err(io::ErrorKind::InvalidInput.into());
    }
    let staged = directory.join(format!("obsyc-{token}.tmp"));
    if !fs::symlink_metadata(&staged)?.is_file() {
        return Err(io::ErrorKind::InvalidInput.into());
    }
    let photo = tempfile::TempPath::from_path(staged);
    let destination = directory.join(file);
    let result = if incremental {
        photo.persist_noclobber(destination)
    } else {
        photo.persist(destination)
    };
    match result {
        Ok(()) => Ok(true),
        Err(err) if incremental && err.error.kind() == io::ErrorKind::AlreadyExists => Ok(false),
        Err(err) => Err(err.error),
    }
}

#[tauri::command]
pub async fn publish_album_photo(
    window: tauri::WebviewWindow,
    directory: PathBuf,
    protected: Vec<PathBuf>,
    token: String,
    name: String,
    incremental: bool,
) -> Result<bool, String> {
    if window.label() != "main" {
        return Err(FORBIDDEN.into());
    }
    tokio::task::spawn_blocking(move || {
        check(&directory, &protected)?;
        publish(&directory, &token, &name, incremental).map_err(|err| err.to_string())
    })
    .await
    .map_err(|err| err.to_string())?
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn protects_existing_and_future_subdirectories() {
        let root = tempfile::tempdir().unwrap();
        let source = root.path().join("shots");
        let protected = [source.clone()];
        assert!(check(&source.join("new"), &protected).is_err());
        fs::create_dir(&source).unwrap();
        assert!(check(&source.join("new"), &protected).is_err());
        assert!(check(&root.path().join("shots-backup"), &protected).is_ok());
        assert!(check(&root.path().join("PhData/123"), &[]).is_err());
        #[cfg(unix)]
        {
            let alias = root.path().join("other");
            std::os::unix::fs::symlink(&source, &alias).unwrap();
            assert!(check(&alias.join("new"), &protected).is_err());
            assert!(check(&source, &[alias]).is_err());
        }
    }

    #[test]
    fn incremental_publish_preserves_concurrent_files() {
        let root = tempfile::tempdir().unwrap();
        let dir = root.path();
        let token = &"a".repeat(32);
        let staged = dir.join(format!("obsyc-{token}.tmp"));
        fs::write(&staged, b"new").unwrap();
        fs::write(dir.join("fish.PNG"), b"old").unwrap();
        assert!(publish(dir, token, "../fish.PNG", true).is_err());
        assert!(!publish(dir, token, "fish.PNG", true).unwrap());
        assert_eq!(fs::read(dir.join("fish.PNG")).unwrap(), b"old");
        assert!(!staged.exists());
        fs::write(&staged, b"new").unwrap();
        assert!(publish(dir, token, "fish.PNG", false).unwrap());
        assert_eq!(fs::read(dir.join("fish.PNG")).unwrap(), b"new");
    }
}

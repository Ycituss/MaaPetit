//! Enumerate finished capture pairs. Names received from the UI are filters, never paths.
use std::{
    fs, io,
    path::{Path, PathBuf},
};

fn is_movie(name: &str) -> bool {
    let Some(stamp) = name
        .strip_prefix("task-")
        .and_then(|s| s.strip_suffix(".mp4"))
    else {
        return false;
    };
    stamp.len() == 22
        && stamp.bytes().enumerate().all(|(i, b)| {
            if i == 8 || i == 15 {
                b == b'-'
            } else {
                b.is_ascii_digit()
            }
        })
}

fn is_link(meta: &fs::Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        // FILE_ATTRIBUTE_REPARSE_POINT also covers junctions.
        meta.file_attributes() & 0x400 != 0
    }
    #[cfg(not(windows))]
    {
        meta.is_symlink()
    }
}

fn file_size(path: &Path) -> io::Result<Option<u64>> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.is_file() && !is_link(&meta) => Ok(Some(meta.len())),
        Ok(_) => Ok(None),
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(err) => Err(err),
    }
}

pub(crate) struct Catalog {
    pub movies: Vec<String>,
    pub bytes: u64,
    pub freed: u64,
}

pub(crate) fn directory(app: &Path, create: bool) -> io::Result<Option<PathBuf>> {
    let base = app.join("recordings");
    let folder = base.join("task-video");
    for path in [&base, &folder] {
        if create {
            fs::create_dir_all(path)?;
        }
        let meta = match fs::symlink_metadata(path) {
            Err(err) if !create && err.kind() == io::ErrorKind::NotFound => return Ok(None),
            result => result?,
        };
        if !meta.is_dir() || is_link(&meta) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Invalid recording directory",
            ));
        }
    }
    Ok(Some(folder))
}

pub(crate) fn ensure_directory(app: &Path) -> io::Result<PathBuf> {
    directory(app, true)?.ok_or_else(|| io::ErrorKind::NotFound.into())
}

pub(crate) fn catalog(app: &Path, clear: &[String]) -> io::Result<Catalog> {
    let mut result = Catalog {
        movies: vec![],
        bytes: 0,
        freed: 0,
    };
    let Some(folder) = directory(app, false)? else {
        return Ok(result);
    };
    for entry in fs::read_dir(&folder)? {
        let entry = entry?;
        let Ok(name) = entry.file_name().into_string() else {
            continue;
        };
        if !is_movie(&name) {
            continue;
        }
        let video = entry.path();
        let Some(bytes) = file_size(&video)? else {
            continue;
        };
        let notes = video.with_extension("jsonl");
        let log_bytes = file_size(&notes)?;
        if clear.contains(&name) {
            fs::remove_file(&video)?;
            if log_bytes.is_some() {
                fs::remove_file(&notes)?;
            }
            result.freed += bytes + log_bytes.unwrap_or(0);
        } else {
            result.bytes += bytes + log_bytes.unwrap_or(0);
            result.movies.push(name);
        }
    }
    result.movies.sort();
    Ok(result)
}

/// Called only after the encoder has published a finished clip.
pub(crate) fn keep_recent(app: &Path, count: u32) -> io::Result<()> {
    let movies = catalog(app, &[])?.movies;
    let excess = movies.len().saturating_sub(count.clamp(1, 20) as usize);
    if excess > 0 {
        catalog(app, &movies[..excess])?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_confirmed_exports_are_removed() -> io::Result<()> {
        let root =
            std::env::temp_dir().join(format!("obsyc-replay-test-{}", std::process::id()));
        fs::create_dir(&root)?;
        assert_eq!(catalog(&root, &[])?.bytes, 0);
        assert!(!root.join("recordings").exists());
        let folder = ensure_directory(&root)?;
        for name in [
            "settings.json",
            "keep.mp4",
            "task-demo.mp4",
            "task-20261215-000000-000001.jsonl",
            "task-20261215-000000-000001.partial.mp4",
            "task-20261215-000000-000001.sqlite",
            "task-20261215-000000-000002.mp4",
            "task-20261215-000000-000002.jsonl",
        ] {
            fs::write(folder.join(name), b"data")?;
        }
        let snapshot = catalog(&root, &[])?;
        assert_eq!(snapshot.bytes, 8);
        assert_eq!(snapshot.movies, ["task-20261215-000000-000002.mp4"]);
        fs::write(folder.join("task-20261215-000000-000003.mp4"), b"new")?;
        let mut names = snapshot.movies;
        names.extend([
            "../settings.json".into(),
            "keep.mp4".into(),
            "task-demo.mp4".into(),
        ]);
        let result = catalog(&root, &names)?;
        assert_eq!((result.bytes, result.freed), (3, 8));
        assert_eq!(result.movies, ["task-20261215-000000-000003.mp4"]);
        assert!(!folder.join("task-20261215-000000-000002.jsonl").exists());
        assert_eq!(fs::read_dir(&folder)?.count(), 7);
        for i in 4..=9 {
            fs::write(
                folder.join(format!("task-20261215-000000-{i:06}.mp4")),
                b"new",
            )?;
        }
        keep_recent(&root, 5)?;
        let remaining = catalog(&root, &[])?.movies;
        assert_eq!(remaining.len(), 5);
        assert_eq!(remaining[0], "task-20261215-000000-000005.mp4");
        assert!(folder
            .join("task-20261215-000000-000001.partial.mp4")
            .exists());
        fs::remove_dir_all(root)
    }
}

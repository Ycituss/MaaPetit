//! Only project media and locally imported backgrounds are browser-readable.
use image::ImageFormat;
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{self, Read, Write},
    path::{Component, Path},
};

/// Maximum encoded size of one asset.
pub const LIMIT: u64 = 16 * 1024 * 1024;

/// Validated media and its fixed response type.
pub struct Asset {
    /// Browser media type, independent of host file associations.
    pub mime: &'static str,
    /// Bounded encoded content.
    pub bytes: Vec<u8>,
}

fn denied() -> io::Error {
    io::ErrorKind::PermissionDenied.into()
}

/// Open a regular file after checking the canonical root and every link target.
fn read(root: &Path, subdir: &str, name: &Path, allow_text: bool) -> io::Result<Asset> {
    if name
        .components()
        .any(|c| !matches!(c, Component::Normal(_)))
        || name.to_string_lossy().contains(':')
    {
        return Err(denied());
    }
    let root = root.canonicalize()?;
    let dir = root.join(subdir);
    if dir.canonicalize()? != dir {
        return Err(denied());
    }
    let path = dir.join(name);
    if path.canonicalize()? != path {
        return Err(denied());
    }
    load(&path, allow_text)
}

fn load(path: &Path, allow_text: bool) -> io::Result<Asset> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .ok_or_else(denied)?
        .to_ascii_lowercase();
    let file = fs::File::open(path)?;
    if !file.metadata()?.is_file() {
        return Err(denied());
    }
    let mut bytes = Vec::new();
    file.take(LIMIT + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > LIMIT {
        return Err(denied());
    }
    let mime = if allow_text
        && matches!(ext.as_str(), "md" | "txt")
        && std::str::from_utf8(&bytes).is_ok()
    {
        "text/plain; charset=utf-8"
    } else {
        let format = image::guess_format(&bytes).map_err(|_| denied())?;
        if !matches!(
            format,
            ImageFormat::Png
                | ImageFormat::Jpeg
                | ImageFormat::WebP
                | ImageFormat::Gif
                | ImageFormat::Bmp
                | ImageFormat::Ico
        ) || ImageFormat::from_extension(ext) != Some(format)
        {
            return Err(denied());
        }
        format.to_mime_type()
    };
    Ok(Asset { mime, bytes })
}

/// Only expose media below the project's resource directory.
pub fn project(base: &Path, path: &str) -> io::Result<Asset> {
    let normalized = path.replace('\\', "/");
    let path = Path::new(&normalized);
    let path = path.strip_prefix(base).unwrap_or(path);
    let path = path.strip_prefix(".").unwrap_or(path);
    read(
        base,
        "resource",
        path.strip_prefix("resource").map_err(|_| denied())?,
        true,
    )
}

/// Background references must be a single filename.
pub fn background(data: &Path, name: &str) -> io::Result<Asset> {
    if name.contains(['/', '\\']) {
        return Err(denied());
    }
    read(data, "assets/backgrounds", Path::new(name), false)
}

/// Import through desktop IPC, using a content address instead of a local path.
pub fn import(data: &Path, source: &Path) -> io::Result<String> {
    let image = load(source, false)?;
    store(data, &image.bytes)
}

/// Ignore client filenames and use a canonical extension derived from the bytes.
pub fn store(data: &Path, bytes: &[u8]) -> io::Result<String> {
    if bytes.len() as u64 > LIMIT {
        return Err(denied());
    }
    let extension = match image::guess_format(bytes).map_err(|_| denied())? {
        ImageFormat::Png => "png",
        ImageFormat::Jpeg => "jpg",
        ImageFormat::WebP => "webp",
        ImageFormat::Gif => "gif",
        ImageFormat::Bmp => "bmp",
        ImageFormat::Ico => "ico",
        _ => return Err(denied()),
    };
    let dir = data.join("assets/backgrounds");
    fs::create_dir_all(&dir)?;
    let dir = data.canonicalize()?.join("assets/backgrounds");
    if dir.canonicalize()? != dir {
        return Err(denied());
    }
    let name = format!("{:x}.{extension}", Sha256::digest(bytes));
    match fs::File::create_new(dir.join(&name)) {
        Ok(mut file) => file.write_all(bytes)?,
        Err(e)
            if e.kind() == io::ErrorKind::AlreadyExists
                && background(data, &name)?.bytes == bytes => {}
        Err(e) => return Err(e),
    }
    Ok(name)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn isolate_roots_and_verify_content() {
        let root = std::env::temp_dir().join(format!(
            "obsyc-media-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(root.join("resource")).unwrap();
        fs::write(root.join("private.txt"), "hidden").unwrap();
        fs::write(root.join("resource/image.png"), "<html>").unwrap();
        fs::write(root.join("resource/file.txt"), "visible").unwrap();
        assert!(project(&root, "resource/file.txt").is_ok());
        for name in [
            "resource/../private.txt",
            "resource/image.png",
            "private.txt",
            "config/config.json",
        ] {
            assert!(project(&root, name).is_err());
        }
        #[cfg(windows)]
        let link = std::os::windows::fs::symlink_file;
        #[cfg(unix)]
        let link = std::os::unix::fs::symlink;
        if link(root.join("private.txt"), root.join("resource/link.txt")).is_ok() {
            assert!(project(&root, "resource/link.txt").is_err());
        }
        fs::remove_dir_all(root).unwrap();
    }
}

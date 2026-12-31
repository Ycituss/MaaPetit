//! Only the release tag crosses the client boundary. Derive all paths, URLs and digests locally.
use crate::{update_mirrors, GitHubRelease};
use obsyc_config::{AppConfigState, CredentialKind};
use semver::Version;
use std::{path::Path, time::Duration};

/// A release on the configured official channel, with an optional matching portable package.
pub struct Offer {
    version: Version,
    package: Option<crate::GitHubAsset>,
}

impl Offer {
    /// Public metadata excludes temporary URLs, proxy credentials and local paths.
    pub fn describe(&self) -> serde_json::Value {
        serde_json::json!({"version":self.version.to_string(),"installable":self.package.is_some()})
    }
}

/// A deployment with a separate project directory cannot upgrade its host executable this way.
fn supported(base: &Path) -> bool {
    cfg!(all(windows, target_arch = "x86_64"))
        && base.join("obsycd.exe").is_file()
        && base.join("Obsyc.exe").is_file()
        && std::env::current_exe()
            .and_then(|p| p.canonicalize())
            .is_ok_and(|p| p.parent() == base.canonicalize().ok().as_deref())
}

/// Only a newer version on the selected channel can replace a running installation.
fn select(
    releases: Vec<GitHubRelease>,
    current: &Version,
    beta: bool,
    portable: bool,
) -> Option<Offer> {
    releases
        .into_iter()
        .filter(|release| !release.draft && (beta || !release.prerelease))
        .filter_map(|release| {
            let version = Version::parse(release.tag_name.strip_prefix('v')?).ok()?;
            if &version <= current || (!beta && !version.pre.is_empty()) {
                return None;
            }
            let name = format!("Obsyc-{}-win-x86_64.zip", release.tag_name);
            let package = release.assets.into_iter().find(|asset| {
                portable
                    && asset.name == name
                    && asset.size > 0
                    && asset.browser_download_url
                        == format!(
                            "https://github.com/{}/releases/download/{}/{}",
                            update_mirrors::CONFIG.repository,
                            release.tag_name,
                            name
                        )
                    && asset
                        .digest
                        .as_deref()
                        .and_then(|d| d.strip_prefix("sha256:"))
                        .is_some_and(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()))
            });
            Some(Offer { version, package })
        })
        .max_by(|a, b| a.version.cmp(&b.version))
}

/// Integrity metadata must originate at GitHub, even if a download uses a mirror.
pub async fn check(state: &AppConfigState) -> Result<Option<Offer>, String> {
    let project = state.project().ok_or("Project unavailable")?;
    let current = project
        .version
        .ok_or("Missing version")?
        .trim_start_matches('v');
    let current = Version::parse(current).map_err(|_| "Invalid project version")?;
    let config = state.snapshot();
    let settings = &config.value["settings"];
    let mut client = reqwest::Client::builder()
        .timeout(Duration::from_secs(25))
        .redirect(reqwest::redirect::Policy::none())
        .user_agent("Obsyc");
    if let Some(proxy) = state.update_proxy()? {
        client = client.proxy(reqwest::Proxy::all(proxy).map_err(|_| "Invalid proxy")?);
    }
    let url = format!(
        "https://api.github.com/repos/{}/releases?per_page=20",
        update_mirrors::CONFIG.repository
    );
    let mut request = client
        .build()
        .map_err(|_| "Update client unavailable")?
        .get(url);
    if let Some(token) =
        obsyc_config::get_credential_if_configured(state, CredentialKind::GithubPat)?
    {
        request = request.bearer_auth(token);
    }
    let releases: Vec<GitHubRelease> = request
        .send()
        .await
        .and_then(reqwest::Response::error_for_status)
        .map_err(|_| "Release check failed")?
        .json()
        .await
        .map_err(|_| "Invalid release response")?;
    update_mirrors::remember(&releases, update_mirrors::IntegritySource::Official);
    Ok(select(
        releases,
        &current,
        settings["mirrorChyan"]["channel"] == "beta",
        supported(state.base()),
    ))
}

/// Refresh the offer at install time and verify the exact digest again before extraction.
pub async fn install(state: &AppConfigState, version: &str) -> Result<(), String> {
    use sha2::{Digest, Sha256};
    let offer = check(state)
        .await?
        .filter(|o| o.version.to_string() == version)
        .ok_or("Release changed")?;
    let package = offer.package.ok_or("No verified package for this host")?;
    let sha = package
        .digest
        .as_deref()
        .and_then(|d| d.strip_prefix("sha256:"))
        .ok_or("Missing checksum")?
        .to_ascii_lowercase();
    let stage = tempfile::tempdir().map_err(|e| e.to_string())?;
    let destination = stage.path().join(&package.name);
    let proxy = state.update_proxy()?;
    let result = crate::download_file(
        |_| {},
        package.browser_download_url,
        destination.to_string_lossy().into_owned(),
        Some(package.size),
        proxy,
        Some(sha.clone()),
        None,
        Some(false),
    )
    .await?;
    let base = state.base().to_owned();
    tokio::task::spawn_blocking(move || {
        let path = Path::new(&result.actual_save_path);
        if path != destination {
            return Err("Unexpected download path".into());
        }
        let mut input = std::fs::File::open(path).map_err(|e| e.to_string())?;
        let mut hash = Sha256::new();
        let size = std::io::copy(&mut input, &mut hash).map_err(|e| e.to_string())?;
        if size != package.size || format!("{:x}", hash.finalize()) != sha {
            return Err("Integrity check failed".into());
        }
        let extracted = stage.path().join("package");
        crate::extract_zip(
            result.actual_save_path,
            extracted.to_string_lossy().into_owned(),
        )?;
        for required in ["Obsyc.exe", "obsycd.exe", "interface.json"] {
            if !extracted.join(required).is_file() {
                return Err("Incomplete portable package".into());
            }
        }
        for reserved in [
            "config",
            "debug",
            "cache",
            "assets",
            "recordings",
            "screenshots",
        ] {
            if extracted.join(reserved).exists() {
                return Err("Package contains user data".into());
            }
        }
        crate::apply_full_update(
            extracted.to_string_lossy().into_owned(),
            base.to_string_lossy().into_owned(),
        )
    })
    .await
    .map_err(|e| e.to_string())?
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn published_version_requires_the_exact_platform_asset_and_digest() {
        let current = Version::new(1, 0, 0);
        let releases = |sha: &str| {
            serde_json::from_value(serde_json::json!([{"tag_name":"v2.0.0","name":"test","prerelease":false,"assets":[{"name":"Obsyc-v2.0.0-win-x86_64.zip","size":5,"digest":sha,"browser_download_url":format!("https://github.com/{}/releases/download/v2.0.0/Obsyc-v2.0.0-win-x86_64.zip",update_mirrors::CONFIG.repository)}]}])).unwrap()
        };
        let sha = format!("sha256:{}", "a".repeat(64));
        assert!(select(releases(&sha), &current, false, true)
            .unwrap()
            .package
            .is_some());
        assert!(select(releases(""), &current, false, true)
            .unwrap()
            .package
            .is_none());
        assert!(select(releases(&sha), &Version::new(2, 0, 1), true, true).is_none());
    }

    #[tokio::test]
    async fn locked_proxy_blocks_portable_check_without_fallback() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        std::fs::write(
            root.join("interface.json"),
            r#"{"name":"Obsyc","version":"v0.3.0"}"#,
        )
        .unwrap();
        let config_dir = root.join("config");
        std::fs::create_dir_all(&config_dir).unwrap();
        std::fs::write(
            config_dir.join("mxu-Obsyc.json"),
            serde_json::to_vec(&serde_json::json!({
                "version": "1.0",
                "settings": { "proxy": { "url": "enc:v2:damaged" } },
                "instances": []
            }))
            .unwrap(),
        )
        .unwrap();
        let state = AppConfigState::acquire(root, root).unwrap();
        let error = match check(&state).await {
            Err(error) => error,
            Ok(_) => panic!("expected locked proxy to fail portable update check"),
        };
        assert!(error.contains("无法验证"), "{error}");
    }
}

use obsyc_config::{AppConfigState, CredentialKind};
use std::sync::{Arc, Mutex};
use tauri::ipc::Channel;

// Cancellation is available until the verified image is handed to the installer.
static CANCEL: Mutex<Option<tokio::sync::oneshot::Sender<()>>> = Mutex::new(None);

#[tauri::command]
pub fn cancel_mac_update() {
    if let Some(tx) = CANCEL.lock().unwrap().take() {
        let _ = tx.send(());
    }
}

#[tauri::command]
pub async fn install_mac_update(
    app: tauri::AppHandle,
    version: String,
    state: tauri::State<'_, Arc<obsyc_obsyc::ObsycState>>,
    project: tauri::State<'_, Arc<AppConfigState>>,
    progress: Channel<f64>,
    custom_mirrors: Option<Vec<String>>,
    custom_mirrors_only: Option<bool>,
) -> Result<(), String> {
    if !cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        return Err("Requires Apple Silicon".into());
    }
    if !obsyc_obsyc::try_begin_update_install(&state)? {
        return Err("Stop active tasks before updating.".into());
    }
    let (tx, rx) = tokio::sync::oneshot::channel();
    *CANCEL.lock().unwrap() = Some(tx);
    let _ = progress.send(0.0);
    let result = prepare(
        &version,
        &project,
        progress,
        custom_mirrors,
        custom_mirrors_only,
        rx,
    )
    .await;
    CANCEL.lock().unwrap().take();
    if result.is_err() {
        let _ = obsyc_obsyc::end_update_install(&state);
    } else {
        app.exit(0);
    }
    result
}

fn newer(current: &str, requested: &str) -> Result<semver::Version, String> {
    let parse =
        |s: &str| semver::Version::parse(s.trim_start_matches('v')).map_err(|e| e.to_string());
    let next = parse(requested)?;
    if !next.build.is_empty() || next <= parse(current)? {
        return Err("Expected a newer release".into());
    }
    Ok(next)
}

async fn prepare(
    requested: &str,
    config: &AppConfigState,
    progress: Channel<f64>,
    mirrors: Option<Vec<String>>,
    only: Option<bool>,
    cancel: tokio::sync::oneshot::Receiver<()>,
) -> Result<(), String> {
    let exe = std::env::current_exe()
        .and_then(|p| p.canonicalize())
        .map_err(|e| e.to_string())?;
    if !exe.ends_with("Obsyc.app/Contents/MacOS/Obsyc")
        || exe.starts_with("/Volumes")
        || exe
            .components()
            .any(|c| c.as_os_str() == "AppTranslocation")
    {
        return Err("Install Obsyc.app in Applications first.".into());
    }
    let app = exe.ancestors().nth(3).unwrap();
    let bytes = std::fs::read(app.join("Contents/Resources/runtime/interface.json"))
        .map_err(|e| e.to_string())?;
    let current: serde_json::Value = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
    let version = newer(current["version"].as_str().unwrap_or_default(), requested)?;
    let url =
        format!("https://api.github.com/repos/architect9331/Obsyc/releases/tags/v{version}");
    let proxy = config.update_proxy()?;
    let mut client = reqwest::Client::builder()
        .user_agent("Obsyc")
        .timeout(std::time::Duration::from_secs(25))
        .redirect(reqwest::redirect::Policy::none());
    if let Some(value) = &proxy {
        client = client.proxy(reqwest::Proxy::all(value).map_err(|_| "Invalid proxy")?);
    }
    let mut request = client
        .build()
        .map_err(|_| "Update client unavailable")?
        .get(url);
    if let Some(token) =
        obsyc_config::get_credential_if_configured(config, CredentialKind::GithubPat)?
    {
        request = request.bearer_auth(token);
    }
    let stage = tempfile::tempdir().map_err(|e| e.to_string())?;
    let name = format!("Obsyc-v{version}-macos-aarch64.dmg");
    let destination = stage.path().join(&name);
    let sink = progress.clone();
    let download = async {
        let release: obsyc_update::GitHubRelease = request
            .send()
            .await
            .and_then(reqwest::Response::error_for_status)
            .map_err(|_| "Release check failed")?
            .json()
            .await
            .map_err(|_| "Invalid release response")?;
        let (url, digest, size) = official_asset(&release, &version)?;
        let result = obsyc_update::download_file(
            move |p| {
                let _ = sink.send(p.progress.min(99.0));
            },
            url,
            destination.to_string_lossy().into_owned(),
            Some(size),
            proxy,
            Some(digest.clone()),
            mirrors,
            only,
        )
        .await?;
        if std::path::Path::new(&result.actual_save_path) != destination {
            return Err("Unexpected download path".to_owned());
        }
        Ok(digest)
    };
    let digest = tokio::select! {
        biased;
        _=cancel=>return Err("cancelled".into()),
        result=download=>result?,
    };
    if CANCEL.lock().unwrap().take().is_none() {
        return Err("cancelled".into());
    }
    let _ = progress.send(100.0);
    let app = app.to_owned();
    tauri::async_runtime::spawn_blocking(move || {
        let _stage = stage;
        let output = std::process::Command::new("/bin/bash")
            .args([
                "--noprofile",
                "--norc",
                "-c",
                include_str!("mac_update.sh"),
                "update",
            ])
            .arg(app)
            .arg(version.to_string())
            .arg(digest)
            .arg(destination)
            .arg(std::process::id().to_string())
            .output()
            .map_err(|e| e.to_string())?;
        if !output.status.success() {
            return Err(format!(
                "Update failed: {}",
                String::from_utf8_lossy(&output.stderr)
            ));
        }
        Ok(())
    })
    .await
    .map_err(|e| e.to_string())?
}

#[test]
fn only_newer_releases() {
    assert!(newer("0.2.6-beta.9", "v0.2.6").is_ok());
    for v in ["v0.2.6", "0.2.5", "../bad", "0.2.7+local"] {
        assert!(newer("0.2.6", v).is_err());
    }
}

fn official_asset(
    release: &obsyc_update::GitHubRelease,
    version: &semver::Version,
) -> Result<(String, String, u64), String> {
    let name = format!("Obsyc-v{version}-macos-aarch64.dmg");
    let tag = format!("v{version}");
    let url = format!("https://github.com/Ycituss/Obsyc/releases/download/{tag}/{name}");
    if release.draft || release.tag_name != tag {
        return Err("Invalid release tag".to_string());
    }
    let asset = release
        .assets
        .iter()
        .find(|a| a.name == name && a.browser_download_url == url && a.size > 0)
        .ok_or("Missing official ARM64 DMG")?;
    let digest = asset
        .digest
        .as_deref()
        .and_then(|s| s.strip_prefix("sha256:"))
        .filter(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()))
        .ok_or("Missing release checksum")?
        .to_ascii_lowercase();
    Ok((url, digest, asset.size))
}

#[test]
fn rejects_draft_wrong_tag_or_untrusted_download() {
    let version = semver::Version::new(1, 2, 3);
    let mut release: obsyc_update::GitHubRelease = serde_json::from_value(serde_json::json!({
        "name":"test","tag_name":"v1.2.3","prerelease":false,"draft":true,
        "assets":[{"name":"Obsyc-v1.2.3-macos-aarch64.dmg","size":5,
        "browser_download_url":"https://github.com/Ycituss/Obsyc/releases/download/v1.2.3/Obsyc-v1.2.3-macos-aarch64.dmg",
        "digest":format!("sha256:{}", "a".repeat(64))}]
    })).unwrap();
    assert!(official_asset(&release, &version).is_err());
    release.draft = false;
    assert!(official_asset(&release, &version).is_ok());
    release.tag_name = "v1.2.2".into();
    assert!(official_asset(&release, &version).is_err());
    release.tag_name = "v1.2.3".into();
    release.assets[0].browser_download_url = "https://example.com/update.dmg".into();
    assert!(official_asset(&release, &version).is_err());
}

#[test]
fn cancellation_revokes_install_handoff() {
    let (tx, mut rx) = tokio::sync::oneshot::channel();
    *CANCEL.lock().unwrap() = Some(tx);
    cancel_mac_update();
    cancel_mac_update();
    assert!(rx.try_recv().is_ok());
    assert!(CANCEL.lock().unwrap().is_none());
}

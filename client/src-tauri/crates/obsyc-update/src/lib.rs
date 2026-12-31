//! Release discovery, download integrity and installation.
mod download;
mod installer;
mod living_icons;
mod mirrorchyan;
mod project_patch;
mod types;
mod update;
mod update_mirrors;

pub use download::{
    cancel_download, download_file, get_github_release_by_version, get_github_releases,
    GitHubFetchError,
};
pub use living_icons::{
    install_living_icon_pack, living_icon_pack, living_icon_pack_bytes, LivingIconPack,
};
pub use mirrorchyan::check_mirrorchyan_update;
pub use project_patch::apply_project_patch;
pub use types::{ChangesJson, DownloadProgressEvent, DownloadResult, GitHubAsset, GitHubRelease};
pub use update::{
    apply_full_update, apply_incremental_update, check_changes_json, cleanup_dir_contents,
    cleanup_extract_dir, cleanup_update_artifacts, extract_zip, fallback_update, move_file_to_old,
};

/// Host-controlled portable update workflow.
pub mod portable;

/// Match the download router even if a browser configured a proxy scheme the desktop cannot parse.
pub fn is_official_asset(url: &str) -> bool {
    update_mirrors::release_asset(url).is_some()
}

#[cfg(test)]
mod tests {
    use super::{is_official_asset, update_mirrors};

    #[test]
    fn official_asset_check_separates_github_releases_from_direct_downloads() {
        let github = format!(
            "https://github.com/{}/releases/download/v1.0.0/Obsyc-v1.0.0-win-x86_64.zip",
            update_mirrors::CONFIG.repository
        );
        assert!(is_official_asset(&github));
        assert!(!is_official_asset(
            "https://cdn.mirrorchyan.com/pkg/Obsyc.patch.zip"
        ));
        assert!(!is_official_asset("https://aka.ms/vc14/vc_redist.x64.exe"));
    }
}

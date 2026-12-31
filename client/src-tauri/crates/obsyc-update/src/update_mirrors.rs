//! Shared update mirror configuration and release checksums.
use std::collections::hash_map::Entry;
use std::collections::HashMap;
use std::sync::{LazyLock, Mutex};

use log::warn;
use serde::Deserialize;

use super::types::{GitHubAsset, GitHubRelease};

#[derive(Deserialize)]
pub struct MirrorConfig {
    pub repository: String,
    #[serde(default)]
    pub github_proxies: Vec<String>,
    pub sourceforge_project: Option<String>,
}

pub static CONFIG: LazyLock<MirrorConfig> = LazyLock::new(|| {
    serde_json::from_str(include_str!("../../../../../build/update-mirrors.json"))
        .expect("invalid update mirror configuration")
});

/// 缓存或传入的 SHA-256 摘要来源信任等级。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntegritySource {
    /// 直接来自 GitHub 官方端点的权威摘要（直连或经由代理隧道，TLS 终点为 GitHub）。
    Official,
    /// 由调用方显式传入的摘要（如 portable/macOS 更新器或 MirrorChyan API），
    /// 不写入全局镜像缓存，但优先级高于第三方镜像缓存。
    Supplied,
    /// 来自第三方 HTTPS 镜像或代理的摘要。
    /// 用于国内无法直连 GitHub 时维持更新可用性，但绝不允许覆写官方权威摘要。
    Mirror,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AssetIntegrity {
    pub size: u64,
    pub sha256: String,
    pub source: IntegritySource,
}

static INTEGRITY: LazyLock<Mutex<HashMap<String, AssetIntegrity>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

pub fn remember(releases: &[GitHubRelease], source: IntegritySource) {
    let mut cache = INTEGRITY.lock().unwrap_or_else(|e| e.into_inner());
    remember_in_cache(&mut cache, releases, source);
}

fn remember_in_cache(
    cache: &mut HashMap<String, AssetIntegrity>,
    releases: &[GitHubRelease],
    source: IntegritySource,
) {
    // 全局缓存仅接受 Official 或 Mirror 来源，不缓存调用方临时传入的 Supplied 摘要。
    if source == IntegritySource::Supplied {
        return;
    }
    for release in releases.iter().filter(|release| !release.draft) {
        for asset in &release.assets {
            // 镜像来源仅允许缓存本仓库官方 HTTPS 资产 URL，防止恶意镜像污染无关下载源（如 MirrorChyan CDN）的校验缓存。
            if source == IntegritySource::Mirror
                && release_asset(&asset.browser_download_url).is_none()
            {
                continue;
            }
            if source == IntegritySource::Official
                && !asset.browser_download_url.starts_with("https://")
            {
                continue;
            }
            let Some(hash) = asset
                .digest
                .as_deref()
                .and_then(|s| s.strip_prefix("sha256:"))
            else {
                continue;
            };
            if hash.len() != 64 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
                continue;
            }
            let sha256 = hash.to_ascii_lowercase();
            match cache.entry(asset.browser_download_url.clone()) {
                Entry::Occupied(mut occupied) => {
                    let existing = occupied.get_mut();
                    match (existing.source, source) {
                        // 官方权威摘要不可被第三方镜像摘要覆写或篡改文件大小。
                        (IntegritySource::Official, IntegritySource::Mirror) => {
                            if existing.sha256 != sha256 {
                                warn!(
                                    "[完整性校验] 忽略镜像返回的不一致摘要（保留官方权威摘要）: {}",
                                    asset.name
                                );
                            }
                        }
                        // 官方直连摘要始终覆盖历史镜像摘要：
                        // - 摘要一致且官方来源未携带体积（如 SHA256SUMS.txt 中 asset.size == 0）时，
                        //   保留原镜像元数据中的非零体积，避免后续并发测速被跳过；
                        // - 摘要不一致或官方来源自带非零体积时，以官方体积覆写（不一致时清零避免沿用伪造体积）。
                        (IntegritySource::Mirror, IntegritySource::Official) => {
                            if existing.sha256 != sha256 {
                                warn!(
                                    "[完整性校验] 官方直连摘要与历史镜像摘要不一致，已切换为官方摘要: {}",
                                    asset.name
                                );
                                existing.size = asset.size;
                                existing.sha256 = sha256;
                            } else if asset.size > 0 {
                                existing.size = asset.size;
                            }
                            existing.source = IntegritySource::Official;
                        }
                        // 同等级来源更新：保留已知非零大小，或随新摘要刷新。
                        _ => {
                            if asset.size > 0 || existing.sha256 != sha256 {
                                existing.size = asset.size;
                                existing.sha256 = sha256;
                            }
                        }
                    }
                }
                Entry::Vacant(vacant) => {
                    vacant.insert(AssetIntegrity {
                        size: asset.size,
                        sha256,
                        source,
                    });
                }
            }
        }
    }
}

/// 镜像返回的发布列表仅保留指向本仓库官方 HTTPS 资产的条目，
/// 防止恶意镜像将 `browser_download_url` 劫持到任意第三方域名或明文 HTTP 地址。
pub fn filter_official_mirror_releases(mut releases: Vec<GitHubRelease>) -> Vec<GitHubRelease> {
    for release in &mut releases {
        release
            .assets
            .retain(|asset| release_asset(&asset.browser_download_url).is_some());
    }
    releases
}

pub fn integrity(url: &str) -> Option<AssetIntegrity> {
    INTEGRITY
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(url)
        .cloned()
}

fn push_valid_base(raw: &str, out: &mut Vec<String>) {
    let trimmed = raw.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return;
    }
    let Ok(parsed) = reqwest::Url::parse(trimmed) else {
        return;
    };
    // 更新镜像严格要求无凭据的 https:// 地址，拦截明文 http:// 遭中间人篡改的风险。
    if parsed.scheme() != "https"
        || parsed.host_str().is_none()
        || !parsed.username().is_empty()
        || parsed.password().is_some()
        || parsed.query().is_some()
        || parsed.fragment().is_some()
    {
        warn!("[更新镜像] 已忽略无效或非 HTTPS 镜像地址");
        return;
    }
    let normalized = parsed.as_str().trim_end_matches('/');
    if !out.iter().any(|existing| existing == normalized) {
        out.push(normalized.to_string());
    }
}

pub(super) fn collect_custom_bases(custom_mirrors: Option<&[String]>) -> Vec<String> {
    let mut bases = Vec::new();
    if let Some(custom) = custom_mirrors {
        for base in custom {
            push_valid_base(base, &mut bases);
        }
    }
    bases
}

pub(super) fn collect_proxy_bases(custom_mirrors: Option<&[String]>) -> Vec<String> {
    let mut bases = Vec::new();
    for base in &CONFIG.github_proxies {
        push_valid_base(base, &mut bases);
    }
    if let Some(custom) = custom_mirrors {
        for base in custom {
            push_valid_base(base, &mut bases);
        }
    }
    bases
}

pub fn custom_metadata_mirrors(api_url: &str, custom_mirrors: Option<&[String]>) -> Vec<String> {
    collect_custom_bases(custom_mirrors)
        .into_iter()
        .map(|base| format!("{base}/{api_url}"))
        .collect()
}

pub fn metadata_mirrors(api_url: &str, custom_mirrors: Option<&[String]>) -> Vec<String> {
    let mut urls: Vec<_> = collect_proxy_bases(custom_mirrors)
        .into_iter()
        .map(|base| format!("{base}/{api_url}"))
        .collect();
    if let Some(project) = &CONFIG.sourceforge_project {
        urls.push(format!(
            "https://downloads.sourceforge.net/project/{project}/releases.json"
        ));
    }
    urls
}

/// Only published assets of this repository may be sent to public mirrors.
pub fn release_asset(url: &str) -> Option<(String, String)> {
    let parsed = reqwest::Url::parse(url).ok()?;
    if parsed.scheme() != "https"
        || parsed.host_str() != Some("github.com")
        || parsed.query().is_some()
        || parsed.fragment().is_some()
    {
        return None;
    }
    let prefix = format!("/{}/releases/download/", CONFIG.repository);
    let tail = parsed.path().strip_prefix(&prefix)?;
    let (tag, filename) = tail.split_once('/')?;
    if !tag.starts_with('v')
        || !filename.starts_with("Obsyc-")
        || !is_safe_release_segment(tag)
        || !is_safe_release_segment(filename)
    {
        return None;
    }
    Some((tag.into(), filename.into()))
}

pub fn custom_download_mirrors(url: &str, custom_mirrors: Option<&[String]>) -> Vec<String> {
    if release_asset(url).is_none() {
        return Vec::new();
    }
    collect_custom_bases(custom_mirrors)
        .into_iter()
        .map(|base| format!("{base}/{url}"))
        .collect()
}

pub fn download_mirrors(url: &str, custom_mirrors: Option<&[String]>) -> Vec<String> {
    let Some((tag, filename)) = release_asset(url) else {
        return Vec::new();
    };
    let mut urls: Vec<_> = collect_proxy_bases(custom_mirrors)
        .into_iter()
        .map(|base| format!("{base}/{url}"))
        .collect();
    if let Some(project) = &CONFIG.sourceforge_project {
        urls.push(format!(
            "https://downloads.sourceforge.net/project/{project}/{tag}/{filename}"
        ));
    }
    urls
}

pub fn has_sourceforge_backup() -> bool {
    CONFIG.sourceforge_project.is_some()
}

pub fn sha256sums_url(owner: &str, repo: &str, tag: &str) -> Option<String> {
    if !is_safe_release_segment(tag) || !tag.starts_with('v') {
        return None;
    }
    Some(format!(
        "https://github.com/{owner}/{repo}/releases/download/{tag}/Obsyc-{tag}-SHA256SUMS.txt"
    ))
}

fn is_safe_release_segment(value: &str) -> bool {
    !value.is_empty()
        && !value.contains("..")
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-._".contains(&b))
}

/// Build a synthetic `GitHubRelease` from a published `Obsyc-{tag}-SHA256SUMS.txt` file
/// so updates continue working with full SHA-256 verification even when `api.github.com`
/// is rate-limited (HTTP 403) or unavailable.
pub fn parse_sha256sums_release(
    owner: &str,
    repo: &str,
    tag: &str,
    content: &str,
) -> Option<GitHubRelease> {
    if !is_safe_release_segment(tag) || !tag.starts_with('v') {
        return None;
    }
    let mut assets = Vec::new();
    for raw_line in content.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let Some((hash, rest)) = line.split_once(char::is_whitespace) else {
            continue;
        };
        let filename = rest.trim().trim_start_matches('*');
        if hash.len() != 64
            || !hash.bytes().all(|b| b.is_ascii_hexdigit())
            || !filename.starts_with("Obsyc-")
            || !is_safe_release_segment(filename)
            || filename.ends_with("-SHA256SUMS.txt")
        {
            continue;
        }
        assets.push(GitHubAsset {
            name: filename.to_string(),
            browser_download_url: format!(
                "https://github.com/{owner}/{repo}/releases/download/{tag}/{filename}"
            ),
            size: 0,
            digest: Some(format!("sha256:{}", hash.to_ascii_lowercase())),
        });
    }
    if assets.is_empty() {
        return None;
    }
    Some(GitHubRelease {
        tag_name: tag.to_string(),
        name: format!("Obsyc {tag}"),
        body: None,
        prerelease: tag.contains('-'),
        draft: false,
        assets,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_sha256sums_into_verified_release_assets() {
        let sample = "\
b45533e931f80f633a7b4e07b6b6cec1407781bf854df9098782414f63a68224  Obsyc-v0.1.16-from-v0.1.15.patch.zip
4ff7eb6150637a2c3b73986f9d5159cb99800bca5b5efd03a18ad1d15e1f1f0a  Obsyc-v0.1.16-win-x86_64.zip
badhash  Obsyc-v0.1.16-bad.zip
4ff7eb6150637a2c3b73986f9d5159cb99800bca5b5efd03a18ad1d15e1f1f0a  ../evil.zip
";
        let release = parse_sha256sums_release("architect9331", "Obsyc", "v0.1.16", sample)
            .expect("should parse valid entries");
        assert_eq!(release.tag_name, "v0.1.16");
        assert!(!release.prerelease);
        assert_eq!(release.assets.len(), 2);
        assert_eq!(
            release.assets[0].name,
            "Obsyc-v0.1.16-from-v0.1.15.patch.zip"
        );
        assert_eq!(
            release.assets[1].browser_download_url,
            "https://github.com/Ycituss/Obsyc/releases/download/v0.1.16/Obsyc-v0.1.16-win-x86_64.zip"
        );
        assert_eq!(
            release.assets[1].digest.as_deref(),
            Some("sha256:4ff7eb6150637a2c3b73986f9d5159cb99800bca5b5efd03a18ad1d15e1f1f0a")
        );
    }

    #[test]
    fn marks_beta_tag_as_prerelease() {
        let sample = "4ff7eb6150637a2c3b73986f9d5159cb99800bca5b5efd03a18ad1d15e1f1f0a  Obsyc-v0.1.17-beta.1-win-x86_64.zip\n";
        let release =
            parse_sha256sums_release("architect9331", "Obsyc", "v0.1.17-beta.1", sample)
                .expect("should parse beta tag");
        assert!(release.prerelease);
    }

    #[test]
    fn rejects_plaintext_http_and_invalid_mirror_bases() {
        let custom = vec![
            "http://mirror.example.com".to_string(),
            "http://127.0.0.1:8080".to_string(),
            "http://localhost:8080".to_string(),
            "ftp://mirror.example.com".to_string(),
            "https://user:pass@mirror.example.com".to_string(),
            "https://mirror.example.com?token=1".to_string(),
            "https://mirror.example.com#frag".to_string(),
            "https://gh-proxy.org/".to_string(),
            "HTTPS://GH-PROXY.ORG".to_string(),
            "https://mirror.example.com/prefix/".to_string(),
        ];
        let api_url = "https://api.github.com/repos/architect9331/Obsyc/releases?per_page=20";
        let asset_url = format!(
            "https://github.com/{}/releases/download/v1.0.0/Obsyc-v1.0.0-win-x86_64.zip",
            CONFIG.repository
        );

        assert_eq!(
            custom_metadata_mirrors(api_url, Some(&custom)),
            vec![
                format!("https://gh-proxy.org/{api_url}"),
                format!("https://mirror.example.com/prefix/{api_url}"),
            ]
        );
        assert_eq!(
            custom_download_mirrors(&asset_url, Some(&custom)),
            vec![
                format!("https://gh-proxy.org/{asset_url}"),
                format!("https://mirror.example.com/prefix/{asset_url}"),
            ]
        );
        for configured in &CONFIG.github_proxies {
            let parsed = reqwest::Url::parse(configured)
                .expect("configured github_proxies entry must be a valid URL");
            assert_eq!(
                parsed.scheme(),
                "https",
                "configured mirror must use https: {configured}"
            );
        }
    }

    #[test]
    fn official_integrity_cannot_be_overwritten_by_mirror_and_upgrades_mirror() {
        let official_url_a = format!(
            "https://github.com/{}/releases/download/v1.2.3/Obsyc-v1.2.3-win-x86_64.zip",
            CONFIG.repository
        );
        let official_url_b = format!(
            "https://github.com/{}/releases/download/v1.2.4/Obsyc-v1.2.4-win-x86_64.zip",
            CONFIG.repository
        );
        let attacker_url = "https://attacker.example/Obsyc-v1.2.4-win-x86_64.zip".to_string();
        let official_hash = "a".repeat(64);
        let mirror_hash = "b".repeat(64);
        let upgraded_hash = "c".repeat(64);

        let make_release = |url: &str, size: u64, hash: &str| GitHubRelease {
            tag_name: "v1.2.3".to_string(),
            name: "v1.2.3".to_string(),
            body: None,
            prerelease: false,
            draft: false,
            assets: vec![GitHubAsset {
                name: "Obsyc-v1.2.3-win-x86_64.zip".to_string(),
                browser_download_url: url.to_string(),
                size,
                digest: Some(format!("sha256:{hash}")),
            }],
        };

        let mut cache = HashMap::new();

        // 1. 官方直连摘要入库后，第三方镜像返回的不一致摘要和体积必须被忽略。
        remember_in_cache(
            &mut cache,
            &[make_release(&official_url_a, 4096, &official_hash)],
            IntegritySource::Official,
        );
        remember_in_cache(
            &mut cache,
            &[make_release(&official_url_a, 9999, &mirror_hash)],
            IntegritySource::Mirror,
        );
        assert_eq!(
            cache.get(&official_url_a),
            Some(&AssetIntegrity {
                size: 4096,
                sha256: official_hash,
                source: IntegritySource::Official,
            })
        );

        // 2. 尚无官方摘要时，允许记录本仓库官方资产的 HTTPS 镜像摘要以保障国内更新可用；
        //    但绝不缓存非本仓库官方 URL。
        remember_in_cache(
            &mut cache,
            &[
                make_release(&official_url_b, 8192, &mirror_hash),
                make_release(&attacker_url, 1234, &mirror_hash),
            ],
            IntegritySource::Mirror,
        );
        assert_eq!(
            cache.get(&official_url_b),
            Some(&AssetIntegrity {
                size: 8192,
                sha256: mirror_hash,
                source: IntegritySource::Mirror,
            })
        );
        assert!(!cache.contains_key(&attacker_url));

        // 3. 官方直连（即使来自 SHA256SUMS.txt 导致 size=0）会覆盖历史镜像摘要并重置伪造体积。
        remember_in_cache(
            &mut cache,
            &[make_release(&official_url_b, 0, &upgraded_hash)],
            IntegritySource::Official,
        );
        assert_eq!(
            cache.get(&official_url_b),
            Some(&AssetIntegrity {
                size: 0,
                sha256: upgraded_hash,
                source: IntegritySource::Official,
            })
        );

        // 4. 镜像 release 列表过滤会剔除劫持到非官方域名的资产。
        let mixed = vec![GitHubRelease {
            tag_name: "v1.2.4".to_string(),
            name: "v1.2.4".to_string(),
            body: None,
            prerelease: false,
            draft: false,
            assets: vec![
                GitHubAsset {
                    name: "Obsyc-v1.2.4-win-x86_64.zip".to_string(),
                    browser_download_url: official_url_b.clone(),
                    size: 100,
                    digest: None,
                },
                GitHubAsset {
                    name: "Obsyc-v1.2.4-evil.zip".to_string(),
                    browser_download_url: attacker_url,
                    size: 100,
                    digest: None,
                },
            ],
        }];
        let filtered = filter_official_mirror_releases(mixed);
        assert_eq!(filtered[0].assets.len(), 1);
        assert_eq!(filtered[0].assets[0].browser_download_url, official_url_b);
    }

    #[test]
    fn official_sha256sums_upgrade_preserves_size_on_match_and_clears_on_mismatch() {
        let matching_url = format!(
            "https://github.com/{}/releases/download/v2.0.0/Obsyc-v2.0.0-win-x86_64.zip",
            CONFIG.repository
        );
        let mismatch_url = format!(
            "https://github.com/{}/releases/download/v2.0.1/Obsyc-v2.0.1-win-x86_64.zip",
            CONFIG.repository
        );
        let real_hash = "d".repeat(64);
        let fake_hash = "e".repeat(64);

        let make_release = |url: &str, size: u64, hash: &str| GitHubRelease {
            tag_name: "v2.0.0".to_string(),
            name: "v2.0.0".to_string(),
            body: None,
            prerelease: false,
            draft: false,
            assets: vec![GitHubAsset {
                name: "Obsyc-v2.0.0-win-x86_64.zip".to_string(),
                browser_download_url: url.to_string(),
                size,
                digest: Some(format!("sha256:{hash}")),
            }],
        };

        let mut cache = HashMap::new();

        // 1. 镜像元数据携带完整体积，随后官方 SHA256SUMS.txt（size=0）摘要一致 -> 升级为 Official 且保留体积
        remember_in_cache(
            &mut cache,
            &[make_release(&matching_url, 52_428_800, &real_hash)],
            IntegritySource::Mirror,
        );
        remember_in_cache(
            &mut cache,
            &[make_release(&matching_url, 0, &real_hash)],
            IntegritySource::Official,
        );
        assert_eq!(
            cache.get(&matching_url),
            Some(&AssetIntegrity {
                size: 52_428_800,
                sha256: real_hash.clone(),
                source: IntegritySource::Official,
            })
        );

        // 2. 官方 API 返回非零体积时仍刷新为官方体积
        remember_in_cache(
            &mut cache,
            &[make_release(&matching_url, 60_000_000, &real_hash)],
            IntegritySource::Official,
        );
        assert_eq!(
            cache.get(&matching_url),
            Some(&AssetIntegrity {
                size: 60_000_000,
                sha256: real_hash.clone(),
                source: IntegritySource::Official,
            })
        );

        // 3. 镜像摘要与官方 SHA256SUMS.txt（size=0）不一致 -> 切换为官方摘要并清零可疑镜像体积
        remember_in_cache(
            &mut cache,
            &[make_release(&mismatch_url, 12_345_678, &fake_hash)],
            IntegritySource::Mirror,
        );
        remember_in_cache(
            &mut cache,
            &[make_release(&mismatch_url, 0, &real_hash)],
            IntegritySource::Official,
        );
        assert_eq!(
            cache.get(&mismatch_url),
            Some(&AssetIntegrity {
                size: 0,
                sha256: real_hash,
                source: IntegritySource::Official,
            })
        );
    }
}

use super::*;

#[test]
fn parses_windows_proxy_server_formats() {
    assert_eq!(
        parse_windows_proxy_server("127.0.0.1:7890", "https").as_deref(),
        Some("http://127.0.0.1:7890")
    );
    assert_eq!(
        parse_windows_proxy_server(
            "http=127.0.0.1:7890;https=127.0.0.1:7891;ftp=127.0.0.1:7892",
            "https"
        )
        .as_deref(),
        Some("http://127.0.0.1:7891")
    );
    assert_eq!(
        parse_windows_proxy_server("http=127.0.0.1:7890;socks=127.0.0.1:10808", "https").as_deref(),
        Some("http://127.0.0.1:7890")
    );
    assert_eq!(
        parse_windows_proxy_server("socks=127.0.0.1:10808", "https").as_deref(),
        Some("socks5h://127.0.0.1:10808")
    );
    assert_eq!(
        parse_windows_proxy_server("socks5://127.0.0.1:10808", "https").as_deref(),
        Some("socks5h://127.0.0.1:10808")
    );
    assert_eq!(parse_windows_proxy_server("   ", "https"), None);
}

#[test]
fn matches_windows_proxy_override_and_no_proxy_rules() {
    let override_list = "localhost;127.*;10.*;192.168.*;*.cn;<local>";
    assert!(host_matches_proxy_override("localhost", override_list));
    assert!(host_matches_proxy_override("127.0.0.1", override_list));
    assert!(host_matches_proxy_override("intranet", override_list));
    assert!(host_matches_proxy_override(
        "mirror.example.cn",
        override_list
    ));
    assert!(!host_matches_proxy_override(
        "api.github.com",
        override_list
    ));
    assert!(!host_matches_proxy_override("github.com", override_list));

    assert!(host_matches_no_proxy("api.github.com", "github.com"));
    assert!(host_matches_no_proxy("api.github.com", ".github.com"));
    assert!(host_matches_no_proxy("api.github.com", "*"));
    assert!(!host_matches_no_proxy("mygithub.com", "github.com"));
}

#[test]
fn local_targets_skip_all_proxy_sources() {
    for url in ["http://localhost:8080", "http://127.0.0.1:8080"] {
        assert_eq!(detect_system_proxy_for_url(url), None, "{url}");
    }
}

#[test]
fn describe_proxy_hides_credentials() {
    assert_eq!(
        describe_proxy("http://alice:secret@127.0.0.1:7890"),
        "http://127.0.0.1:7890"
    );
    assert_eq!(
        describe_proxy("socks5h://127.0.0.1:10808"),
        "socks5h://127.0.0.1:10808"
    );
}

#[test]
fn direct_error_keeps_highest_priority_reason() {
    let mut slot = None;
    remember_direct_error(
        &mut slot,
        &GitHubFetchError::Network {
            message: "direct failed".to_string(),
        },
    );
    remember_direct_error(&mut slot, &GitHubFetchError::RateLimited { reset_at: None });
    assert!(matches!(slot, Some(GitHubFetchError::RateLimited { .. })));

    remember_direct_error(
        &mut slot,
        &GitHubFetchError::Unauthorized {
            message: "bad token".to_string(),
        },
    );
    assert!(matches!(slot, Some(GitHubFetchError::RateLimited { .. })));
}

#[test]
fn resolve_expected_integrity_enforces_source_precedence() {
    let official_sha = "a".repeat(64);
    let mirror_sha = "b".repeat(64);
    let supplied_sha = "c".repeat(64);

    let official = AssetIntegrity {
        size: 0,
        sha256: official_sha.clone(),
        source: IntegritySource::Official,
    };
    let matching_supplied = AssetIntegrity {
        size: 2048,
        sha256: official_sha.clone(),
        source: IntegritySource::Supplied,
    };
    let conflicting_supplied = AssetIntegrity {
        size: 2048,
        sha256: supplied_sha,
        source: IntegritySource::Supplied,
    };
    let mirror = AssetIntegrity {
        size: 9999,
        sha256: mirror_sha,
        source: IntegritySource::Mirror,
    };

    // 1. 官方权威缓存摘要与不一致的显式摘要冲突时直接拒绝。
    assert!(
        resolve_expected_integrity(Some(official.clone()), Some(&conflicting_supplied)).is_err()
    );

    // 2. 官方权威缓存摘要与显式摘要一致时保留官方等级，并在缓存无体积时补全非零体积。
    assert_eq!(
        resolve_expected_integrity(Some(official), Some(&matching_supplied)).unwrap(),
        Some(AssetIntegrity {
            size: 2048,
            sha256: official_sha,
            source: IntegritySource::Official,
        })
    );

    // 3. 显式传入的摘要（如 portable/macOS 更新器直连 GitHub 取得）优先于第三方镜像缓存，
    //    不沿用镜像伪造的摘要或体积。
    assert_eq!(
        resolve_expected_integrity(Some(mirror.clone()), Some(&conflicting_supplied)).unwrap(),
        Some(conflicting_supplied)
    );

    // 4. 未显式传入摘要时，HTTPS 镜像缓存仍可用于国内仅镜像场景的下载校验。
    assert_eq!(
        resolve_expected_integrity(Some(mirror.clone()), None).unwrap(),
        Some(mirror)
    );
}

#[test]
fn effective_probe_size_prefers_expected_and_falls_back_to_total_size() {
    let with_size = AssetIntegrity {
        size: 4 * 1024 * 1024,
        sha256: "a".repeat(64),
        source: IntegritySource::Official,
    };
    let without_size = AssetIntegrity {
        size: 0,
        sha256: "a".repeat(64),
        source: IntegritySource::Official,
    };

    assert_eq!(
        effective_probe_size(Some(&with_size), Some(2 * 1024 * 1024)),
        Some(4 * 1024 * 1024)
    );
    assert_eq!(
        effective_probe_size(Some(&without_size), Some(2 * 1024 * 1024)),
        Some(2 * 1024 * 1024)
    );
    assert_eq!(effective_probe_size(Some(&without_size), Some(0)), None);
    assert_eq!(effective_probe_size(Some(&without_size), None), None);
    assert_eq!(
        effective_probe_size(None, Some(3 * 1024 * 1024)),
        Some(3 * 1024 * 1024)
    );
}

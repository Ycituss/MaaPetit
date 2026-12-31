#![forbid(unsafe_code)]

use super::*;

/// GitHub API 请求失败的结构化原因，直接序列化给前端。
/// 前端只依赖 `code`，其余字段用于展示和日志。
#[derive(Debug, Clone, serde::Serialize)]
#[serde(tag = "code", rename_all = "snake_case")]
pub enum GitHubFetchError {
    RateLimited { reset_at: Option<i64> },
    Unauthorized { message: String },
    Forbidden { status: u16, message: String },
    NotFound { message: String },
    Http { status: u16, message: String },
    Network { message: String },
    InvalidResponse { message: String },
    AllSourcesFailed { message: String },
}

impl std::fmt::Display for GitHubFetchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GitHubFetchError::RateLimited { reset_at } => match reset_at {
                Some(reset_at) => write!(f, "GitHub API 已限流（重置时间 {reset_at}）"),
                None => write!(f, "GitHub API 已限流"),
            },
            GitHubFetchError::Unauthorized { message } => write!(f, "{message}"),
            GitHubFetchError::Forbidden { status, message } => {
                write!(f, "GitHub API 拒绝访问 (HTTP {status}): {message}")
            }
            GitHubFetchError::NotFound { message } => write!(f, "{message}"),
            GitHubFetchError::Http { status, message } => {
                write!(f, "GitHub API 返回 HTTP {status}: {message}")
            }
            GitHubFetchError::Network { message } => write!(f, "{message}"),
            GitHubFetchError::InvalidResponse { message } => write!(f, "{message}"),
            GitHubFetchError::AllSourcesFailed { message } => write!(f, "{message}"),
        }
    }
}

/// 越靠前的错误越能解释“为什么更新失败”，优先级越高。
fn github_error_priority(error: &GitHubFetchError) -> u8 {
    match error {
        GitHubFetchError::RateLimited { .. } => 0,
        GitHubFetchError::Unauthorized { .. } => 1,
        GitHubFetchError::Forbidden { .. } => 2,
        GitHubFetchError::NotFound { .. } => 3,
        GitHubFetchError::Http { .. } => 4,
        GitHubFetchError::InvalidResponse { .. } => 5,
        GitHubFetchError::Network { .. } => 6,
        GitHubFetchError::AllSourcesFailed { .. } => 7,
    }
}

/// 系统代理和直连都可能标记为 GitHub 直连；只保留最能说明问题的错误，
/// 避免后面的直连 Network 覆盖前面代理线路返回的 RateLimited。
pub(super) fn remember_direct_error(slot: &mut Option<GitHubFetchError>, error: &GitHubFetchError) {
    let should_replace = slot
        .as_ref()
        .is_none_or(|existing| github_error_priority(error) < github_error_priority(existing));
    if should_replace {
        *slot = Some(error.clone());
    }
}

fn truncate_error_body(text: &str) -> String {
    let trimmed = text.trim();
    let truncated: String = trimmed.chars().take(300).collect();
    if trimmed.chars().count() > 300 {
        format!("{truncated}…")
    } else {
        truncated
    }
}

fn unix_now() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs() as i64)
        .unwrap_or(0)
}

pub(super) fn host_of_url(url: &str) -> String {
    reqwest::Url::parse(url)
        .ok()
        .and_then(|u| u.host_str().map(str::to_owned))
        .unwrap_or_default()
}

pub(crate) struct RequestRoute {
    pub(crate) url: String,
    pub(crate) proxy: Option<String>,
    is_github_direct: bool,
    pub(crate) label: String,
}

/// 访问一个 GitHub 地址的线路，按先后：直连（用户设的代理，或系统代理和不走代理），然后是镜像。镜像都不走代理。
pub(crate) fn build_github_routes(
    direct_url: &str,
    mirrors: Vec<String>,
    explicit_proxy: Option<&str>,
    custom_mirrors_only: bool,
    custom_only_mirrors: Vec<String>,
) -> Vec<RequestRoute> {
    if custom_mirrors_only && !custom_only_mirrors.is_empty() {
        return custom_only_mirrors
            .into_iter()
            .map(|url| {
                let label = host_of_url(&url);
                RequestRoute {
                    url,
                    proxy: None,
                    is_github_direct: false,
                    label,
                }
            })
            .collect();
    }

    let mut routes = Vec::new();
    let direct_host = host_of_url(direct_url);
    if let Some(proxy) = explicit_proxy.map(str::trim).filter(|s| !s.is_empty()) {
        routes.push(RequestRoute {
            url: direct_url.to_string(),
            proxy: Some(proxy.to_string()),
            is_github_direct: true,
            label: format!("{direct_host} (代理)"),
        });
    } else {
        if let Some(sys_proxy) = detect_system_proxy_for_url(direct_url) {
            info!(
                "[更新网络] 检测到系统代理，优先尝试: {} -> {}",
                direct_host,
                describe_proxy(&sys_proxy)
            );
            routes.push(RequestRoute {
                url: direct_url.to_string(),
                proxy: Some(sys_proxy),
                is_github_direct: true,
                label: format!("{direct_host} (系统代理)"),
            });
        }
        routes.push(RequestRoute {
            url: direct_url.to_string(),
            proxy: None,
            is_github_direct: true,
            label: direct_host,
        });
    }

    for mirror_url in mirrors {
        let label = host_of_url(&mirror_url);
        routes.push(RequestRoute {
            url: mirror_url,
            proxy: None,
            is_github_direct: false,
            label,
        });
    }
    routes
}

/// 获取 GitHub Release 列表的核心实现（不依赖 Tauri）。
///
/// PAT 由 Rust 侧从系统凭据库读取，前端不再传递明文 Token。
pub async fn get_github_releases(
    state: &AppConfigState,
    owner: String,
    repo: String,
    proxy_url: Option<String>,
    custom_mirrors: Option<Vec<String>>,
    custom_mirrors_only: Option<bool>,
) -> Result<Vec<GitHubRelease>, GitHubFetchError> {
    let github_pat = resolve_github_pat(state)?;
    get_github_releases_with_pat(
        owner,
        repo,
        github_pat.as_deref(),
        proxy_url,
        custom_mirrors,
        custom_mirrors_only,
    )
    .await
}

/// 从系统凭据库解析 GitHub PAT。
///
/// 未配置 PAT 时返回 `None`（匿名请求）；只有“配置过但凭据库不可用”才报错，
/// 避免 Linux 没有 Secret Service 时连匿名查更新都被阻断。
fn resolve_github_pat(state: &AppConfigState) -> Result<Option<String>, GitHubFetchError> {
    obsyc_config::get_credential_if_configured(state, CredentialKind::GithubPat).map_err(
        |message| GitHubFetchError::Network {
            message: format!("GitHub Token 读取失败：{message}"),
        },
    )
}

/// 内部实现：允许调用方显式传入 PAT（或 None 表示匿名）。
pub(crate) async fn get_github_releases_with_pat(
    owner: String,
    repo: String,
    github_pat: Option<&str>,
    proxy_url: Option<String>,
    custom_mirrors: Option<Vec<String>>,
    custom_mirrors_only: Option<bool>,
) -> Result<Vec<GitHubRelease>, GitHubFetchError> {
    let url = format!(
        "https://api.github.com/repos/{}/{}/releases?per_page=20",
        owner, repo
    );

    let official_repository = format!("{owner}/{repo}") == update_mirrors::CONFIG.repository;
    let custom_only_sources = if official_repository && custom_mirrors_only.unwrap_or(false) {
        update_mirrors::custom_metadata_mirrors(&url, custom_mirrors.as_deref())
    } else {
        Vec::new()
    };
    let mirrors = if official_repository {
        update_mirrors::metadata_mirrors(&url, custom_mirrors.as_deref())
    } else {
        Vec::new()
    };
    let routes = build_github_routes(
        &url,
        mirrors,
        proxy_url.as_deref(),
        custom_mirrors_only.unwrap_or(false),
        custom_only_sources,
    );

    let mut errors = Vec::new();
    let mut direct_error: Option<GitHubFetchError> = None;
    for route in &routes {
        // Credentials belong only to GitHub itself.
        let result = fetch_releases(
            &route.url,
            if route.is_github_direct {
                github_pat
            } else {
                None
            },
            route.proxy.as_deref(),
        )
        .await;
        match result {
            Ok(releases) => {
                let releases = if route.is_github_direct {
                    releases
                } else {
                    update_mirrors::filter_official_mirror_releases(releases)
                };
                if releases
                    .iter()
                    .any(|release| !release.draft && !release.assets.is_empty())
                {
                    let source = if route.is_github_direct {
                        IntegritySource::Official
                    } else {
                        IntegritySource::Mirror
                    };
                    info!("[检查更新] 线路可用: {} ({})", route.label, route.url);
                    update_mirrors::remember(&releases, source);
                    return Ok(releases);
                }
                errors.push(format!("{}: 未找到发布包", route.label));
            }
            Err(error) => {
                warn!("[检查更新] 线路失败: {}: {}", route.label, error);
                if route.is_github_direct {
                    remember_direct_error(&mut direct_error, &error);
                }
                errors.push(format!("{}: {error}", route.label));
            }
        }
    }
    // GitHub 是免费线路的主线路，优先把它的结构化错误（尤其限流）返回给前端。
    if let Some(error) = direct_error {
        return Err(error);
    }
    Err(GitHubFetchError::AllSourcesFailed {
        message: errors.join("; "),
    })
}

pub(crate) fn build_http_client(
    proxy_url: Option<&str>,
    connect_timeout: std::time::Duration,
    timeout: std::time::Duration,
    read_timeout: Option<std::time::Duration>,
) -> Result<reqwest::Client, String> {
    let mut builder = reqwest::Client::builder()
        .user_agent(build_user_agent())
        .connect_timeout(connect_timeout)
        .timeout(timeout)
        .no_proxy();
    if let Some(rt) = read_timeout {
        builder = builder.read_timeout(rt);
    }
    if let Some(proxy) = proxy_url.filter(|s| !s.is_empty()) {
        let reqwest_proxy = reqwest::Proxy::all(proxy).map_err(|e| {
            error!("代理配置失败: {} (代理地址: {})", e, describe_proxy(proxy));
            format!(
                "代理配置失败: {}。请检查代理格式是否正确（支持 http:// 或 socks5://）",
                e
            )
        })?;
        builder = builder.proxy(reqwest_proxy);
    }
    builder
        .build()
        .map_err(|e| format!("创建 HTTP 客户端失败: {}", e))
}

async fn fetch_releases(
    url: &str,
    github_pat: Option<&str>,
    proxy_url: Option<&str>,
) -> Result<Vec<GitHubRelease>, GitHubFetchError> {
    let client = build_http_client(
        proxy_url,
        std::time::Duration::from_secs(8),
        std::time::Duration::from_secs(20),
        None,
    )
    .map_err(|message| GitHubFetchError::Network { message })?;
    let mut request = client
        .get(url)
        .header(ACCEPT, "application/vnd.github+json");
    if let Some(pat) = github_pat.filter(|s| !s.trim().is_empty()) {
        request = request.header(AUTHORIZATION, format!("Bearer {}", pat.trim()));
    }
    let response = request
        .send()
        .await
        .map_err(|e| GitHubFetchError::Network {
            message: e.without_url().to_string(),
        })?;

    let status = response.status();
    let headers = response.headers();
    let remaining = headers
        .get("x-ratelimit-remaining")
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.parse::<u32>().ok());
    let reset_at = headers
        .get("x-ratelimit-reset")
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.parse::<i64>().ok());
    let retry_after = headers
        .get("retry-after")
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.parse::<i64>().ok());

    if status == reqwest::StatusCode::UNAUTHORIZED {
        return Err(GitHubFetchError::Unauthorized {
            message: "GitHub Token 无效或已过期".to_string(),
        });
    }

    if status == reqwest::StatusCode::FORBIDDEN || status == reqwest::StatusCode::TOO_MANY_REQUESTS
    {
        // 主限额耗尽时 GitHub 返回 403 + x-ratelimit-remaining: 0；
        // 二级限额可能返回 429 或 retry-after。
        if remaining == Some(0) {
            return Err(GitHubFetchError::RateLimited { reset_at });
        }
        if let Some(seconds) = retry_after {
            return Err(GitHubFetchError::RateLimited {
                reset_at: Some(unix_now() + seconds.max(0)),
            });
        }
        if status == reqwest::StatusCode::TOO_MANY_REQUESTS {
            return Err(GitHubFetchError::RateLimited { reset_at });
        }
        let body = response.text().await.unwrap_or_default();
        return Err(GitHubFetchError::Forbidden {
            status: status.as_u16(),
            message: truncate_error_body(&body),
        });
    }

    if status == reqwest::StatusCode::NOT_FOUND {
        return Err(GitHubFetchError::NotFound {
            message: format!("GitHub API 返回 404: {url}"),
        });
    }

    if !status.is_success() {
        let body = response.text().await.unwrap_or_default();
        return Err(GitHubFetchError::Http {
            status: status.as_u16(),
            message: truncate_error_body(&body),
        });
    }

    // A mirror index contains only release metadata, never full file manifests.
    if response.content_length().unwrap_or(0) > 8 * 1024 * 1024 {
        return Err(GitHubFetchError::InvalidResponse {
            message: "版本索引过大".to_string(),
        });
    }
    response
        .json()
        .await
        .map_err(|e| GitHubFetchError::InvalidResponse {
            message: format!("版本索引无效: {e}"),
        })
}

pub(super) enum Sha256SumsScope<'a> {
    /// 仅通过 GitHub 官方直连或已配置代理拉取（用于尝试将镜像摘要升级为官方权威摘要）。
    DirectOnly,
    /// 允许在直连不可达时回退到 HTTPS 镜像（保障国内网络可用性）。
    AllSources {
        custom_mirrors: Option<&'a [String]>,
        custom_mirrors_only: bool,
    },
}

pub(super) async fn fetch_release_from_sha256sums(
    owner: &str,
    repo: &str,
    tag: &str,
    proxy_url: Option<&str>,
    scope: Sha256SumsScope<'_>,
) -> Result<Option<GitHubRelease>, String> {
    let Some(checksums_url) = update_mirrors::sha256sums_url(owner, repo, tag) else {
        return Ok(None);
    };
    let (custom_only_sources, mirrors, custom_mirrors_only, connect_timeout, total_timeout) =
        match scope {
            Sha256SumsScope::DirectOnly => (
                Vec::new(),
                Vec::new(),
                false,
                std::time::Duration::from_millis(2500),
                std::time::Duration::from_secs(4),
            ),
            Sha256SumsScope::AllSources {
                custom_mirrors,
                custom_mirrors_only,
            } => {
                let custom_only = if custom_mirrors_only {
                    update_mirrors::custom_download_mirrors(&checksums_url, custom_mirrors)
                } else {
                    Vec::new()
                };
                let all_mirrors = update_mirrors::download_mirrors(&checksums_url, custom_mirrors);
                (
                    custom_only,
                    all_mirrors,
                    custom_mirrors_only,
                    std::time::Duration::from_secs(8),
                    std::time::Duration::from_secs(15),
                )
            }
        };
    let routes = build_github_routes(
        &checksums_url,
        mirrors,
        proxy_url,
        custom_mirrors_only,
        custom_only_sources,
    );

    let mut errors = Vec::new();
    for route in &routes {
        let client =
            match build_http_client(route.proxy.as_deref(), connect_timeout, total_timeout, None) {
                Ok(c) => c,
                Err(err) => {
                    errors.push(format!("{}: {err}", route.label));
                    continue;
                }
            };
        let response = match client.get(&route.url).send().await {
            Ok(resp) => resp,
            Err(err) => {
                let err = err.without_url().to_string();
                warn!("[检查更新] SHA256SUMS 线路失败: {}: {}", route.label, err);
                errors.push(format!("{}: {}", route.label, err));
                continue;
            }
        };
        if response.status() == reqwest::StatusCode::NOT_FOUND {
            errors.push(format!("{}: 404", route.label));
            continue;
        }
        let response = match response.error_for_status() {
            Ok(resp) => resp,
            Err(err) => {
                errors.push(format!("{}: {}", route.label, err.without_url()));
                continue;
            }
        };
        if response.content_length().unwrap_or(0) > 1024 * 1024 {
            errors.push(format!("{}: 校验清单过大", route.label));
            continue;
        }
        let content = match response.text().await {
            Ok(text) => text,
            Err(err) => {
                errors.push(format!("{}: {err}", route.label));
                continue;
            }
        };
        if let Some(release) = update_mirrors::parse_sha256sums_release(owner, repo, tag, &content)
        {
            let source = if route.is_github_direct {
                IntegritySource::Official
            } else {
                IntegritySource::Mirror
            };
            info!(
                "[检查更新] 通过 SHA256SUMS 兜底解析版本 {}: {} ({} 个文件)",
                tag,
                route.label,
                release.assets.len()
            );
            update_mirrors::remember(std::slice::from_ref(&release), source);
            return Ok(Some(release));
        }
        errors.push(format!("{}: 校验清单格式无效", route.label));
    }

    if errors.is_empty() {
        Ok(None)
    } else {
        Err(format!("SHA256SUMS 兜底失败: {}", errors.join("; ")))
    }
}

/// 根据版本号获取 GitHub Release 的核心实现（不依赖 Tauri）。
/// 当 GitHub API 触发限流或不可用时，自动回退读取官方发布的 `SHA256SUMS.txt` 清单。
/// PAT 由 Rust 侧从系统凭据库读取，前端不再传递明文 Token。
pub async fn get_github_release_by_version(
    state: &AppConfigState,
    owner: String,
    repo: String,
    target_version: String,
    proxy_url: Option<String>,
    custom_mirrors: Option<Vec<String>>,
    custom_mirrors_only: Option<bool>,
) -> Result<Option<GitHubRelease>, GitHubFetchError> {
    let github_pat = resolve_github_pat(state)?;
    get_github_release_by_version_with_pat(
        owner,
        repo,
        target_version,
        github_pat.as_deref(),
        proxy_url,
        custom_mirrors,
        custom_mirrors_only,
    )
    .await
}

/// 内部实现：允许调用方显式传入 PAT（或 None 表示匿名）。
pub(crate) async fn get_github_release_by_version_with_pat(
    owner: String,
    repo: String,
    target_version: String,
    github_pat: Option<&str>,
    proxy_url: Option<String>,
    custom_mirrors: Option<Vec<String>>,
    custom_mirrors_only: Option<bool>,
) -> Result<Option<GitHubRelease>, GitHubFetchError> {
    let normalize = |v: &str| v.trim_start_matches(['v', 'V']).to_lowercase();
    let target_normalized = normalize(&target_version);

    let api_result = get_github_releases_with_pat(
        owner.clone(),
        repo.clone(),
        github_pat,
        proxy_url.clone(),
        custom_mirrors.clone(),
        custom_mirrors_only,
    )
    .await;

    let api_error = match api_result {
        Ok(releases) => {
            for release in releases {
                if !release.draft && normalize(&release.tag_name) == target_normalized {
                    info!(
                        "找到匹配的 Release: {} (tag: {})",
                        release.name, release.tag_name
                    );
                    return Ok(Some(release));
                }
            }
            None
        }
        Err(err) => {
            warn!(
                "GitHub API 查询版本 {} 失败，尝试 SHA256SUMS 兜底: {}",
                target_version, err
            );
            Some(err)
        }
    };

    if format!("{owner}/{repo}") == update_mirrors::CONFIG.repository
        && !target_normalized.is_empty()
    {
        let tag = format!("v{}", target_version.trim_start_matches(['v', 'V']));
        match fetch_release_from_sha256sums(
            &owner,
            &repo,
            &tag,
            proxy_url.as_deref(),
            Sha256SumsScope::AllSources {
                custom_mirrors: custom_mirrors.as_deref(),
                custom_mirrors_only: custom_mirrors_only.unwrap_or(false),
            },
        )
        .await
        {
            Ok(Some(release)) => return Ok(Some(release)),
            Ok(None) => {}
            Err(fallback_err) => {
                if let Some(err) = api_error.as_ref() {
                    // 保留限流/Token 无效等可操作错误，其余兜底失败合并为通用错误。
                    if matches!(
                        err,
                        GitHubFetchError::RateLimited { .. }
                            | GitHubFetchError::Unauthorized { .. }
                    ) {
                        return Err(err.clone());
                    }
                    return Err(GitHubFetchError::AllSourcesFailed {
                        message: format!("{err}; {fallback_err}"),
                    });
                }
                warn!("{}", fallback_err);
            }
        }
    } else if let Some(err) = api_error {
        return Err(err);
    }

    warn!("未找到匹配的 Release: target_version={}", target_version);
    Ok(None)
}

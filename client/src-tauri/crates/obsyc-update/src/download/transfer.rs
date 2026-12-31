#![forbid(unsafe_code)]

use super::*;

/// 进度上报任务的守卫，在函数任意返回路径上都能确保发送停止信号
struct ProgressEmitterGuard(Option<tokio::sync::oneshot::Sender<()>>);

impl Drop for ProgressEmitterGuard {
    fn drop(&mut self) {
        if let Some(tx) = self.0.take() {
            let _ = tx.send(());
        }
    }
}

/// 临时文件清理守卫，在函数异常退出时自动删除 .downloading 半成品。
/// 成功重命名后需调用 `disarm()`，避免 drop 时冗余的 `remove_file`。
struct TempFileGuard {
    path: Option<PathBuf>,
}

impl TempFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path: Some(path) }
    }

    /// 成功重命名后调用，使 drop 时不再尝试删除（文件已移至目标路径）。
    fn disarm(&mut self) {
        self.path = None;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if let Some(p) = self.path.take() {
            // 必须同步删除，避免竞态条件：
            // 如果异步删除，可能在下一次下载创建同名临时文件后才执行，导致误删。
            let _ = std::fs::remove_file(&p);
        }
    }
}

/// 全局下载取消标志
static DOWNLOAD_CANCELLED: AtomicBool = AtomicBool::new(false);
/// 当前下载的 session ID，用于区分不同的下载任务
static CURRENT_DOWNLOAD_SESSION: AtomicU64 = AtomicU64::new(0);

/// 合并全局缓存摘要与调用方显式传入的摘要：
/// - 官方直连缓存摘要不可被不一致的显式摘要覆写，冲突时立即报错中止；
/// - 调用方显式摘要（如 portable/macOS 更新器或 MirrorChyan API）优先于第三方镜像缓存，
///   防止被污染的镜像缓存劫持后续下载校验；
/// - 未显式传参时允许保留 HTTPS 镜像摘要，保障国内无法直连 GitHub 时的更新可用性。
pub(super) fn resolve_expected_integrity(
    cached: Option<AssetIntegrity>,
    supplied: Option<&AssetIntegrity>,
) -> Result<Option<AssetIntegrity>, String> {
    match (cached, supplied) {
        (Some(cached), Some(supplied)) => {
            if cached.source == IntegritySource::Official {
                if cached.sha256 != supplied.sha256 {
                    return Err("下载校验值与官方发布摘要冲突".to_string());
                }
                Ok(Some(AssetIntegrity {
                    size: if cached.size > 0 {
                        cached.size
                    } else {
                        supplied.size
                    },
                    sha256: cached.sha256,
                    source: IntegritySource::Official,
                }))
            } else {
                if cached.sha256 != supplied.sha256 {
                    warn!("[完整性校验] 显式传入的校验摘要与镜像缓存不一致，优先采信显式摘要");
                }
                Ok(Some(supplied.clone()))
            }
        }
        (Some(cached), None) => Ok(Some(cached)),
        (None, Some(supplied)) => Ok(Some(supplied.clone())),
        (None, None) => Ok(None),
    }
}

/// 并发测速需要已知文件体积以校验 `Content-Range` / `Content-Length`；
/// 优先取已校验摘要中的非零体积，缺失时（例如仅由 `SHA256SUMS.txt` 取得摘要）回退到调用方传入的 `total_size`。
/// 最终下载完整性仍由官方 SHA-256 强制保障。
pub(super) fn effective_probe_size(
    expected: Option<&AssetIntegrity>,
    total_size: Option<u64>,
) -> Option<u64> {
    expected
        .map(|asset| asset.size)
        .filter(|size| *size > 0)
        .or_else(|| total_size.filter(|size| *size > 0))
}

/// 流式下载文件核心实现，支持进度回调和取消（不依赖 Tauri）。
///
/// 使用 reqwest 进行流式下载，直接写入文件而不经过内存缓冲，
/// 解决 JavaScript 下载大文件时的性能问题。
///
/// 返回 DownloadResult，包含 session_id 和实际保存路径。
/// 如果检测到重定向后的 URL 或 Content-Disposition 包含正确的文件名，
/// 会使用该文件名保存（替换原始 save_path 的文件名部分）。
#[allow(clippy::too_many_arguments)]
pub async fn download_file(
    progress_sink: impl Fn(DownloadProgressEvent) + Clone + Send + Sync + 'static,
    url: String,
    save_path: String,
    total_size: Option<u64>,
    proxy_url: Option<String>,
    expected_sha256: Option<String>,
    custom_mirrors: Option<Vec<String>>,
    custom_mirrors_only: Option<bool>,
) -> Result<DownloadResult, String> {
    let session_id = CURRENT_DOWNLOAD_SESSION.fetch_add(1, Ordering::SeqCst) + 1;
    DOWNLOAD_CANCELLED.store(false, Ordering::SeqCst);
    let official_asset = update_mirrors::release_asset(&url);
    let supplied_integrity = expected_sha256
        .map(|hash| {
            if hash.len() != 64 || !hash.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                return Err("下载校验值无效".to_string());
            }
            Ok(AssetIntegrity {
                size: total_size.unwrap_or(0),
                sha256: hash.to_ascii_lowercase(),
                source: IntegritySource::Supplied,
            })
        })
        .transpose()?;
    let mut expected =
        resolve_expected_integrity(update_mirrors::integrity(&url), supplied_integrity.as_ref())?;
    if let Some((tag, _)) = official_asset.as_ref() {
        let (owner, repo) = update_mirrors::CONFIG.repository.split_once('/').unwrap();
        if expected.is_none() {
            let sha_lookup = fetch_release_from_sha256sums(
                owner,
                repo,
                tag,
                proxy_url.as_deref(),
                Sha256SumsScope::AllSources {
                    custom_mirrors: custom_mirrors.as_deref(),
                    custom_mirrors_only: custom_mirrors_only.unwrap_or(false),
                },
            );
            tokio::select! {
                _ = download_cancelled(session_id) => return Err("下载已取消".into()),
                _ = sha_lookup => {}
            }
            expected = resolve_expected_integrity(
                update_mirrors::integrity(&url),
                supplied_integrity.as_ref(),
            )?;
        }
        if expected.is_none() {
            let lookup = get_github_releases_with_pat(
                owner.into(),
                repo.into(),
                None,
                proxy_url.clone(),
                custom_mirrors.clone(),
                custom_mirrors_only,
            );
            tokio::select! {
                _ = download_cancelled(session_id) => return Err("下载已取消".into()),
                _ = lookup => {}
            }
            expected = resolve_expected_integrity(
                update_mirrors::integrity(&url),
                supplied_integrity.as_ref(),
            )?;
        }
        // 若当前仅持有来自第三方 HTTPS 镜像的摘要且未限定“仅用自定义镜像”，
        // 发出首条状态提示并尝试短超时直连 GitHub 拉取官方 SHA256SUMS.txt 升级校验等级；
        // 外层限定 5 秒总耗时上限，国内无法直连 GitHub 时快速回退 HTTPS 镜像摘要，不阻断正常更新。
        if !custom_mirrors_only.unwrap_or(false)
            && expected
                .as_ref()
                .is_some_and(|asset| asset.source == IntegritySource::Mirror)
        {
            progress_sink(DownloadProgressEvent {
                session_id,
                source_name: "正在校验官方发布摘要".into(),
                downloaded_size: 0,
                total_size: effective_probe_size(expected.as_ref(), total_size).unwrap_or(0),
                speed: 0,
                progress: 0.0,
            });
            let official_lookup = tokio::time::timeout(
                std::time::Duration::from_secs(5),
                fetch_release_from_sha256sums(
                    owner,
                    repo,
                    tag,
                    proxy_url.as_deref(),
                    Sha256SumsScope::DirectOnly,
                ),
            );
            tokio::select! {
                _ = download_cancelled(session_id) => return Err("下载已取消".into()),
                _ = official_lookup => {}
            }
            expected = resolve_expected_integrity(
                update_mirrors::integrity(&url),
                supplied_integrity.as_ref(),
            )?;
        }
    }
    let custom_only_sources = if expected.is_some() && custom_mirrors_only.unwrap_or(false) {
        update_mirrors::custom_download_mirrors(&url, custom_mirrors.as_deref())
    } else {
        Vec::new()
    };
    let use_custom_only = !custom_only_sources.is_empty();
    let mut has_sf_backup = false;
    let mut candidates: Vec<DownloadSource> = if use_custom_only {
        custom_only_sources
            .into_iter()
            .map(|source_url| DownloadSource {
                label: host_of_url(&source_url),
                url: source_url,
                proxy: None,
                is_original: false,
                speed: None,
            })
            .collect()
    } else {
        let mut all = Vec::new();
        let direct_host = host_of_url(&url);
        if let Some(proxy) = proxy_url
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            all.push(DownloadSource {
                url: url.clone(),
                proxy: Some(proxy.to_string()),
                label: format!("{direct_host} (代理)"),
                is_original: true,
                speed: None,
            });
        } else if official_asset.is_some() {
            if let Some(sys_proxy) = detect_system_proxy_for_url(&url) {
                info!(
                    "[下载] 检测到系统代理，优先尝试: {} -> {}",
                    direct_host,
                    describe_proxy(&sys_proxy)
                );
                all.push(DownloadSource {
                    url: url.clone(),
                    proxy: Some(sys_proxy),
                    label: format!("{direct_host} (系统代理)"),
                    is_original: true,
                    speed: None,
                });
            }
            all.push(DownloadSource {
                url: url.clone(),
                proxy: None,
                label: direct_host,
                is_original: true,
                speed: None,
            });
        } else {
            // Non-GitHub downloads (e.g. MirrorChyan CDN) try direct first for domestic speed,
            // falling back to the detected system proxy only if direct fails.
            all.push(DownloadSource {
                url: url.clone(),
                proxy: None,
                label: direct_host.clone(),
                is_original: true,
                speed: None,
            });
            if let Some(sys_proxy) = detect_system_proxy_for_url(&url) {
                all.push(DownloadSource {
                    url: url.clone(),
                    proxy: Some(sys_proxy),
                    label: format!("{direct_host} (系统代理)"),
                    is_original: true,
                    speed: None,
                });
            }
        }
        // Public/custom mirrors require a published SHA-256; never install unchecked mirror data.
        if expected.is_some() {
            let mirrors = update_mirrors::download_mirrors(&url, custom_mirrors.as_deref());
            has_sf_backup = update_mirrors::has_sourceforge_backup() && !mirrors.is_empty();
            for mirror_url in mirrors {
                all.push(DownloadSource {
                    label: host_of_url(&mirror_url),
                    url: mirror_url,
                    proxy: None,
                    is_original: false,
                    speed: None,
                });
            }
        }
        all
    };
    let probe_count = candidates.len().saturating_sub(usize::from(has_sf_backup));
    if let Some(probe_size) =
        effective_probe_size(expected.as_ref(), total_size).filter(|size| *size > 1024 * 1024)
    {
        if !use_custom_only && official_asset.is_some() && expected.is_some() && probe_count > 1 {
            progress_sink(DownloadProgressEvent {
                session_id,
                source_name: "正在选择下载线路".into(),
                downloaded_size: 0,
                total_size: probe_size,
                speed: 0,
                progress: 0.0,
            });
            tokio::select! {
                _ = download_cancelled(session_id) => return Err("下载已取消".into()),
                _ = rank_download_sources(
                    &mut candidates,
                    probe_size,
                    probe_count,
                ) => {}
            }
        }
    }
    let mut errors = Vec::new();
    for (index, candidate) in candidates.iter().enumerate() {
        let source = &candidate.url;
        if is_download_cancelled(session_id) {
            return Err("下载已取消".into());
        }
        let name = &candidate.label;
        info!(
            "[下载] 使用线路: {} ({}/{})",
            name,
            index + 1,
            candidates.len()
        );
        let result = download_file_attempt(
            progress_sink.clone(),
            source.clone(),
            name.clone(),
            save_path.clone(),
            total_size,
            candidate.proxy.clone(),
            session_id,
            expected.clone(),
            official_asset.is_some(),
            index + 1 < candidates.len(),
            candidates.get(index + 1).and_then(|source| source.speed),
        )
        .await;
        match result {
            Ok(result) => return Ok(result),
            Err(error) => {
                if is_download_cancelled(session_id) {
                    return Err("下载已取消".into());
                }
                // Disk errors cannot be repaired by changing the download source.
                if ["无法创建", "写入", "磁盘", "刷新", "同步", "重命名"]
                    .iter()
                    .any(|prefix| error.starts_with(prefix))
                {
                    return Err(error);
                }
                warn!("[下载] 线路失败: {}: {}", name, error);
                errors.push(format!("{name}: {error}"));
            }
        }
    }
    Err(format!("所有下载线路均不可用: {}", errors.join("; ")))
}

struct DownloadSource {
    url: String,
    proxy: Option<String>,
    label: String,
    is_original: bool,
    speed: Option<u64>,
}

/// Compare only GitHub and the free GH-Proxy nodes; paid-capacity backups stay last.
async fn rank_download_sources(sources: &mut [DownloadSource], size: u64, probe_count: usize) {
    let count = probe_count.min(sources.len());
    let speeds = futures_util::future::join_all(
        sources[..count]
            .iter()
            .map(|source| probe_download_speed(&source.url, source.proxy.as_deref(), size)),
    )
    .await;
    for (source, speed) in sources[..count].iter_mut().zip(speeds) {
        info!(
            "[下载测速] {}: {:?} KiB/s",
            source.label,
            speed.map(|s| s / 1024)
        );
        source.speed = speed;
    }
    // A mirror must be at least 20% faster to displace GitHub. Stable sorting
    // preserves configured fallback priority when probes fail or tie.
    sources[..count].sort_by_key(|source| {
        std::cmp::Reverse(
            source
                .speed
                .unwrap_or(0)
                .saturating_mul(if source.is_original { 120 } else { 100 }),
        )
    });
}

async fn probe_download_speed(url: &str, proxy: Option<&str>, size: u64) -> Option<u64> {
    use futures_util::StreamExt;
    use tokio::time::{Duration, Instant};

    const SAMPLE: u64 = 512 * 1024;
    // The outer deadline keeps partial samples from becoming reqwest errors.
    let client =
        build_http_client(proxy, Duration::from_secs(4), Duration::from_secs(7), None).ok()?;
    let start = Instant::now();
    let deadline = start + Duration::from_secs(6);
    let response = tokio::time::timeout_at(
        deadline,
        client
            .get(url)
            .header("Range", format!("bytes=0-{}", SAMPLE - 1))
            .send(),
    )
    .await
    .ok()?
    .ok()?;
    if ![
        reqwest::StatusCode::OK,
        reqwest::StatusCode::PARTIAL_CONTENT,
    ]
    .contains(&response.status())
        || response
            .headers()
            .get("content-type")
            .and_then(|value| value.to_str().ok())
            .is_some_and(|value| value.contains("text/") || value.contains("json"))
    {
        return None;
    }
    if response.status() == reqwest::StatusCode::PARTIAL_CONTENT {
        let range = format!("bytes 0-{}/{size}", SAMPLE - 1);
        if response
            .headers()
            .get("content-range")
            .and_then(|value| value.to_str().ok())
            != Some(range.as_str())
        {
            return None;
        }
    } else if response
        .content_length()
        .is_some_and(|length| length != size)
    {
        return None;
    }
    // Even servers ignoring Range are read only up to the sample limit. A slow
    // but live stream can still provide a useful estimate when the deadline ends.
    let mut stream = response.bytes_stream();
    let mut bytes = 0u64;
    loop {
        match tokio::time::timeout_at(deadline, stream.next()).await {
            Ok(Some(Ok(chunk))) => bytes += (chunk.len() as u64).min(SAMPLE - bytes),
            Ok(Some(Err(_))) => return None,
            Ok(None) | Err(_) => break,
        }
        if bytes >= SAMPLE {
            break;
        }
    }
    (bytes >= 32 * 1024).then(|| (bytes as f64 / start.elapsed().as_secs_f64().max(0.001)) as u64)
}

fn is_download_cancelled(session_id: u64) -> bool {
    DOWNLOAD_CANCELLED.load(Ordering::SeqCst)
        || CURRENT_DOWNLOAD_SESSION.load(Ordering::SeqCst) != session_id
}

async fn download_cancelled(session_id: u64) {
    while !is_download_cancelled(session_id) {
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    }
}

#[allow(clippy::too_many_arguments)]
async fn download_file_attempt(
    progress_sink: impl Fn(DownloadProgressEvent) + Clone + Send + Sync + 'static,
    url: String,
    source_name: String,
    save_path: String,
    total_size: Option<u64>,
    proxy_url: Option<String>,
    session_id: u64,
    expected: Option<AssetIntegrity>,
    fixed_filename: bool,
    try_next_if_slow: bool,
    next_source_speed: Option<u64>,
) -> Result<DownloadResult, String> {
    use futures_util::StreamExt;
    use std::io::Write;
    use tokio::time::{sleep, Duration};

    let save_path_obj = std::path::Path::new(&save_path);

    // 确保目录存在
    if let Some(parent) = save_path_obj.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("无法创建目录: {}", e))?;
    }

    // 构建 HTTP 客户端和请求
    if let Some(proxy) = proxy_url.as_deref().filter(|s| !s.is_empty()) {
        info!("[下载] 使用代理: {}", describe_proxy(proxy));
    } else {
        info!("[下载] 直连（无代理）");
    }
    let client = build_http_client(
        proxy_url.as_deref(),
        std::time::Duration::from_secs(10),
        std::time::Duration::from_secs(1800), // 30 分钟超时，足够下载大文件但防止无限挂起
        Some(std::time::Duration::from_secs(30)),
    )?;

    let response = tokio::select! {
        _ = download_cancelled(session_id) => return Err("下载已取消".into()),
        response = tokio::time::timeout(Duration::from_secs(25), client.get(&url).send()) => {
            response.map_err(|_| "连接线路超时".to_string())?
                .map_err(|e| format!("请求失败: {}", e.without_url()))?
        }
    };

    if !response.status().is_success() {
        return Err(format!("HTTP 错误: {}", response.status()));
    }

    // 尝试从 Content-Disposition header 或最终 URL 提取文件名
    if fixed_filename
        && response
            .headers()
            .get("content-type")
            .and_then(|value| value.to_str().ok())
            .is_some_and(|value| value.contains("text/html"))
    {
        return Err("线路返回了网页".into());
    }
    let detected_filename = if fixed_filename {
        None
    } else {
        extract_filename_from_response(&response)
    };
    if let Some(ref name) = detected_filename {
        info!("[下载] 检测到文件名: {}", name);
    }

    // 确定实际保存路径
    let actual_save_path = if let Some(ref filename) = detected_filename {
        // 使用检测到的文件名，保持原目录
        if let Some(parent) = save_path_obj.parent() {
            parent.join(filename).to_string_lossy().to_string()
        } else {
            filename.clone()
        }
    } else {
        save_path.clone()
    };

    let actual_save_path_obj = std::path::Path::new(&actual_save_path);

    // 使用包含 session_id 的临时文件名，避免取消后立即重试时新旧任务竞争同一临时文件
    let temp_path = format!("{}.{}.downloading", actual_save_path, session_id);
    let mut temp_guard = TempFileGuard::new(PathBuf::from(&temp_path));

    // 获取文件大小
    let content_length = response.content_length();
    let total = expected
        .as_ref()
        .map(|asset| asset.size)
        .filter(|size| *size > 0)
        .or_else(|| total_size.filter(|size| *size > 0))
        .or(content_length)
        .unwrap_or(0);

    // 有界通道将网络读取与磁盘写入解耦：
    // - 下载循环纯异步，不阻塞 runtime，可全速消费 TCP 流
    // - 写入线程用同步 BufWriter，单线程从头跑到尾，避免 tokio::fs 逐次 spawn_blocking 的调度开销
    let (write_tx, write_rx) = tokio::sync::mpsc::channel::<bytes::Bytes>(64);

    let temp_path_for_writer = temp_path.clone();
    let write_handle = tokio::task::spawn_blocking(move || -> Result<(), String> {
        let file = std::fs::File::create(&temp_path_for_writer)
            .map_err(|e| format!("无法创建文件: {}", e))?;
        let mut writer = std::io::BufWriter::with_capacity(512 * 1024, file);
        let mut write_rx = write_rx;
        while let Some(chunk) = write_rx.blocking_recv() {
            writer
                .write_all(&chunk)
                .map_err(|e| format!("写入文件失败: {}", e))?;
        }
        writer
            .flush()
            .map_err(|e| format!("刷新写入缓冲区失败: {}", e))?;
        writer
            .get_ref()
            .sync_all()
            .map_err(|e| format!("同步文件失败: {}", e))?;
        Ok(())
    });

    // 共享下载字节计数，用于独立的进度上报任务
    let downloaded_shared = Arc::new(AtomicU64::new(0));
    let downloaded_for_emitter = downloaded_shared.clone();

    // 启动独立任务定期上报进度，避免在下载循环中因 emit 阻塞导致”卡卡停停”
    let events_for_emitter = progress_sink.clone();
    let source_for_emitter = source_name.clone();
    let (stop_tx, mut stop_rx) = tokio::sync::oneshot::channel::<()>();
    let progress_guard = ProgressEmitterGuard(Some(stop_tx));
    tokio::spawn(async move {
        let mut last_downloaded = 0u64;
        let mut last_instant = tokio::time::Instant::now();
        let mut smoothed_speed: f64 = 0.0;
        const EMA_ALPHA: f64 = 0.3;
        loop {
            tokio::select! {
                _ = &mut stop_rx => {
                    break;
                }
                _ = sleep(Duration::from_millis(100)) => {
                    let downloaded = downloaded_for_emitter.load(Ordering::Relaxed);
                    let now = tokio::time::Instant::now();
                    let elapsed = now.duration_since(last_instant);
                    if elapsed.as_millis() == 0 {
                        continue;
                    }

                    let bytes_in_interval = downloaded.saturating_sub(last_downloaded);
                    let instant_speed = if elapsed.as_secs_f64() > 0.0 {
                        bytes_in_interval as f64 / elapsed.as_secs_f64()
                    } else {
                        0.0
                    };

                    smoothed_speed = if smoothed_speed == 0.0 {
                        instant_speed
                    } else {
                        EMA_ALPHA * instant_speed + (1.0 - EMA_ALPHA) * smoothed_speed
                    };

                    let progress = if total > 0 {
                        ((downloaded as f64 / total as f64) * 100.0).min(100.0)
                    } else {
                        0.0
                    };

                    events_for_emitter(DownloadProgressEvent {
                        session_id,
                        source_name: source_for_emitter.clone(),
                        downloaded_size: downloaded,
                        total_size: total,
                        speed: smoothed_speed as u64,
                        progress,
                    });

                    last_downloaded = downloaded;
                    last_instant = now;
                }
            }
        }
    });

    // 说明：downloaded_shared 仅用于进度上报的近实时采样，对 UI 来说允许“最终一致”，
    // 因此这里使用 Relaxed 内存序即可，避免在热路径上引入不必要的全序栅栏。

    // 流式下载
    let mut stream = response.bytes_stream();
    let mut downloaded: u64 = 0;
    let mut download_err: Option<String> = None;

    let mut speed_window = tokio::time::Instant::now();
    let mut window_bytes = 0u64;
    loop {
        let next = tokio::select! {
            _ = download_cancelled(session_id) => {
                download_err = Some("下载已取消".into());
                break;
            }
            chunk = stream.next() => chunk
        };
        let Some(chunk) = next else { break };
        if DOWNLOAD_CANCELLED.load(Ordering::SeqCst)
            || CURRENT_DOWNLOAD_SESSION.load(Ordering::SeqCst) != session_id
        {
            info!("download_file cancelled (session {})", session_id);
            download_err = Some("下载已取消".to_string());
            break;
        }

        let chunk = match chunk {
            Ok(c) => c,
            Err(e) => {
                download_err = Some(format!("下载数据失败: {}", e.without_url()));
                break;
            }
        };

        let len = chunk.len() as u64;
        if write_tx.send(chunk).await.is_err() {
            download_err = Some("磁盘写入线程异常退出".to_string());
            break;
        }
        downloaded += len;
        downloaded_shared.store(downloaded, Ordering::Relaxed);
        if try_next_if_slow && total > 1024 * 1024 && speed_window.elapsed().as_secs() >= 15 {
            let speed = (downloaded - window_bytes) / speed_window.elapsed().as_secs().max(1);
            let remaining_seconds = total.saturating_sub(downloaded) as f64 / speed.max(1) as f64;
            let faster = next_source_speed.is_some_and(|next| {
                next as f64 > speed as f64 * 1.5
                    && 6.0 + total as f64 / (next.max(1) as f64) < remaining_seconds * 0.75
            });
            // Switching restarts the file. Include that cost and leave nearly
            // completed downloads alone; unknown backups retain the old stall rule.
            let stalled = next_source_speed.is_none()
                && speed < 8 * 1024
                && downloaded < total / 4
                && speed_window.elapsed().as_secs() >= 30;
            if remaining_seconds > 15.0 && (faster || stalled) {
                download_err = Some("备用线路预计更快，切换下载线路".into());
                break;
            }
            if next_source_speed.is_some() || speed_window.elapsed().as_secs() >= 30 {
                speed_window = tokio::time::Instant::now();
                window_bytes = downloaded;
            }
        }
    }

    // 最后再检查一次取消标志
    if download_err.is_none()
        && (DOWNLOAD_CANCELLED.load(Ordering::SeqCst)
            || CURRENT_DOWNLOAD_SESSION.load(Ordering::SeqCst) != session_id)
    {
        info!(
            "download_file cancelled before finalization (session {})",
            session_id
        );
        download_err = Some("下载已取消".to_string());
    }

    // 关闭发送端，通知写入线程所有数据已发送完毕
    drop(write_tx);

    // 等待写入线程完成，确保文件句柄关闭后再进行重命名等后续操作
    let write_thread_result = write_handle
        .await
        .map_err(|e| format!("写入任务异常: {}", e))?;

    if let Some(err) = download_err {
        // 写入线程通常持有更具体的 I/O 错误信息（如磁盘满），优先返回
        if let Err(write_err) = write_thread_result {
            return Err(write_err);
        }
        return Err(err);
    }
    write_thread_result?;

    if total > 0 && downloaded != total {
        return Err(format!("下载大小不符: 预期 {total}，实际 {downloaded}"));
    }
    if let Some(expected) = expected {
        let path = temp_path.clone();
        let actual = tokio::task::spawn_blocking(move || -> Result<String, String> {
            use sha2::{Digest, Sha256};
            use std::io::Read;
            let mut file =
                std::fs::File::open(path).map_err(|e| format!("无法创建校验读取: {e}"))?;
            let mut hasher = Sha256::new();
            let mut buffer = vec![0u8; 512 * 1024];
            loop {
                let read = file
                    .read(&mut buffer)
                    .map_err(|e| format!("磁盘读取失败: {e}"))?;
                if read == 0 {
                    break;
                }
                hasher.update(&buffer[..read]);
            }
            Ok(format!("{:x}", hasher.finalize()))
        })
        .await
        .map_err(|e| format!("磁盘校验任务失败: {e}"))??;
        if actual != expected.sha256 {
            return Err("下载包 SHA-256 不符".into());
        }
        info!("[下载] SHA-256 校验通过");
    }
    if is_download_cancelled(session_id) {
        return Err("下载已取消".into());
    }

    // 发送最终进度
    progress_sink(DownloadProgressEvent {
        session_id,
        source_name,
        downloaded_size: downloaded,
        total_size: if total > 0 { total } else { downloaded },
        speed: 0,
        progress: 100.0,
    });

    // 将可能存在的旧文件移动到 old 文件夹
    if actual_save_path_obj.exists() {
        let _ = move_to_old_folder(actual_save_path_obj);
    }

    // 重命名临时文件（使用异步版本避免阻塞 runtime 线程）
    tokio::fs::rename(&temp_path, &actual_save_path)
        .await
        .map_err(|e| format!("重命名文件失败: {}", e))?;
    temp_guard.disarm();

    info!(
        "download_file completed: {} bytes -> {} (session {})",
        downloaded, actual_save_path, session_id
    );

    // 显式 drop progress_guard 以停止进度上报任务
    drop(progress_guard);

    Ok(DownloadResult {
        session_id,
        actual_save_path,
        detected_filename,
    })
}

/// 取消下载
pub fn cancel_download(save_path: String) -> Result<(), String> {
    info!("cancel_download called for: {}", save_path);

    // 设置取消标志，让下载循环退出
    DOWNLOAD_CANCELLED.store(true, Ordering::SeqCst);

    // 同时尝试删除临时文件（如果已经创建）
    let temp_path = format!("{}.downloading", save_path);
    let path = std::path::Path::new(&temp_path);

    if path.exists() {
        if let Err(e) = std::fs::remove_file(path) {
            // 文件可能正在被写入，记录警告但不报错
            warn!("cancel_download: failed to remove {}: {}", temp_path, e);
        } else {
            info!("cancel_download: removed {}", temp_path);
        }
    }

    Ok(())
}

/// 从 HTTP 响应中提取文件名
///
/// 优先级：
/// 1. Content-Disposition header 中的 filename
/// 2. 最终 URL（重定向后）的路径部分
fn extract_filename_from_response(response: &reqwest::Response) -> Option<String> {
    // 1. 尝试从 Content-Disposition header 提取
    if let Some(cd) = response.headers().get("content-disposition") {
        if let Ok(cd_str) = cd.to_str() {
            if let Some(filename) = parse_content_disposition(cd_str) {
                if let Some(safe) = sanitize_filename(&filename) {
                    return Some(safe);
                }
            }
        }
    }

    // 2. 尝试从最终 URL 提取（重定向后的 URL）
    let final_url = response.url();
    let path = final_url.path();

    // 获取路径的最后一部分
    if let Some(last_segment) = path.rsplit('/').next() {
        if !last_segment.is_empty() {
            // URL 解码
            if let Ok(decoded) = urlencoding::decode(last_segment) {
                let filename = decoded.to_string();
                // 确保有扩展名，并清理文件名
                if filename.contains('.') {
                    if let Some(safe) = sanitize_filename(&filename) {
                        return Some(safe);
                    }
                }
            }
        }
    }

    None
}

/// 清理文件名，防止目录遍历攻击
///
/// - 移除路径分隔符（/ 和 \）
/// - 移除 .. 片段
/// - 只保留文件名部分
fn sanitize_filename(filename: &str) -> Option<String> {
    // 获取最后一个路径分隔符后的部分（处理 path/to/file.exe 或 path\to\file.exe）
    let name = filename.rsplit(['/', '\\']).next().unwrap_or(filename);

    // 过滤掉 .. 和空文件名
    if name.is_empty() || name == "." || name == ".." || name.starts_with("..") {
        return None;
    }

    // 确保有扩展名
    if !name.contains('.') {
        return None;
    }

    Some(name.to_string())
}

/// 解析 Content-Disposition header 提取文件名（大小写不敏感）
///
/// 支持格式：
/// - attachment; filename="example.exe"
/// - attachment; filename=example.exe
/// - attachment; filename*=UTF-8''%E4%B8%AD%E6%96%87.exe
/// - Attachment; Filename="example.exe" (大小写变体)
fn parse_content_disposition(header: &str) -> Option<String> {
    let header_lower = header.to_lowercase();

    // 首先尝试 filename*=（RFC 5987 编码，优先级更高）
    if let Some(start) = header_lower.find("filename*=") {
        let rest = &header[start + 10..];
        // 格式: UTF-8''encoded_filename 或 utf-8''encoded_filename
        if let Some(quote_pos) = rest.find("''") {
            let encoded = rest[quote_pos + 2..].split(';').next().unwrap_or("").trim();
            if let Ok(decoded) = urlencoding::decode(encoded) {
                let filename = decoded.trim_matches('"').to_string();
                if !filename.is_empty() {
                    return Some(filename);
                }
            }
        }
    }

    // 然后尝试普通的 filename=（但要确保不是 filename*=）
    // 查找 "filename=" 但排除 "filename*="
    let mut search_start = 0;
    while let Some(pos) = header_lower[search_start..].find("filename=") {
        let absolute_pos = search_start + pos;
        // 检查是否是 filename*=（前一个字符是 *）
        if absolute_pos > 0 && header.as_bytes().get(absolute_pos - 1) == Some(&b'*') {
            search_start = absolute_pos + 9;
            continue;
        }

        let rest = &header[absolute_pos + 9..];
        let filename = rest
            .split(';')
            .next()
            .unwrap_or("")
            .trim()
            .trim_matches('"')
            .to_string();
        if !filename.is_empty() {
            return Some(filename);
        }
        break;
    }

    None
}

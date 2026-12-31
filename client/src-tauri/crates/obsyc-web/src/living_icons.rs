//! 「扫描背包」认物品用的图标，用户点了才下载：GitHub 上的资源包，或者 BWIKI 上的原图。
//! 桌面端和网页端共用，同时只有一个下载；下到哪里看磁盘上的文件，不另外计数。
use super::{inside::withheld, *};
use obsyc_update::LivingIconPack;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{LazyLock, Mutex};

/// 图鉴里的名字和 BWIKI 上的不一样。
const WIKI_NAMES: &[(&str, &str)] = &[("三角眉", "三角簇眉")];

/// 图标在 BWIKI 上的名字：所有家具和服饰，以及程序里没有图片的其他物品；几件没有图标的不算。
static ICONS: LazyLock<Vec<String>> = LazyLock::new(|| {
    let items: BTreeMap<String, Vec<(u64, String, u8)>> =
        serde_json::from_str(include_str!("../../../../../resource/data/living_items.json"))
            .expect("invalid list of furniture and clothing");
    let goods: BTreeMap<String, String> =
        serde_json::from_str(include_str!("../../../../src/data/bagWikiIcons.json"))
            .expect("invalid list of goods icons");
    items
        .into_values()
        .flatten()
        .map(|(_, name, _)| {
            let renamed = WIKI_NAMES.iter().find(|(ours, _)| *ours == name);
            renamed.map_or(name, |(_, theirs)| (*theirs).to_string())
        })
        .chain(goods.into_keys())
        .filter(|name| obsyc_aggregator::has_wiki_icon(name))
        .collect()
});

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum IconSource {
    Repository,
    Wiki,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LivingIcons {
    pack: LivingIconPack,
    pack_bytes: u64,
    /// 已经逐张存在本机的原图。
    saved: usize,
    total: usize,
    downloading: Option<IconSource>,
    /// 上一次下载没成功的来源；原因在日志里。
    failed: Option<IconSource>,
}

struct Download {
    source: IconSource,
    task: tokio::task::AbortHandle,
    failed: Arc<AtomicBool>,
}

/// 最近一次下载，下完了也留着，好说明它有没有成功。
static LATEST: Mutex<Option<Download>> = Mutex::new(None);

fn latest() -> std::sync::MutexGuard<'static, Option<Download>> {
    LATEST.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

pub async fn status(aggregator: &AggregatorState) -> Result<LivingIcons, String> {
    // 先看下载有没有结束，再看文件；反过来会把刚下完的说成没下完。
    let (downloading, failed) = latest().as_ref().map_or((None, None), |download| {
        let running = !download.task.is_finished();
        let failed = download.failed.load(Ordering::Relaxed);
        (running.then_some(download.source), failed.then_some(download.source))
    });
    let data_dir = obsyc_storage::get_app_data_dir()?;
    let pack = tokio::task::spawn_blocking(move || obsyc_update::living_icon_pack(&data_dir))
        .await
        .map_err(|error| error.to_string())?;
    Ok(LivingIcons {
        pack,
        pack_bytes: obsyc_update::living_icon_pack_bytes(),
        saved: aggregator.count_saved_icons(&ICONS).await,
        total: ICONS.len(),
        downloading,
        failed,
    })
}

/// 在后台开始下载；已经在下载时什么都不做。
pub fn download(
    aggregator: &Arc<AggregatorState>,
    app_config: &AppConfigState,
    source: IconSource,
) -> Result<(), String> {
    let data_dir = obsyc_storage::get_app_data_dir()?;
    // 只有从 GitHub 下载才用得到代理和镜像；在拿锁之前读好。
    let (proxy, (mirrors, mirrors_only)) = match source {
        IconSource::Repository => (app_config.update_proxy()?, mirrors(&app_config.snapshot().value)),
        IconSource::Wiki => (None, (Vec::new(), false)),
    };
    let mut latest = latest();
    if latest.as_ref().is_some_and(|download| !download.task.is_finished()) {
        return Ok(());
    }
    let aggregator = aggregator.clone();
    let failed = Arc::new(AtomicBool::new(false));
    let outcome = failed.clone();
    let task = tokio::spawn(async move {
        let result = match source {
            IconSource::Repository => {
                obsyc_update::install_living_icon_pack(&data_dir, proxy, &mirrors, mirrors_only).await
            }
            IconSource::Wiki => aggregator
                .save_icons(&ICONS)
                .await
                .map_err(|missing| format!("还有 {missing} 张图标没有下载到")),
        };
        if let Err(error) = result {
            log::warn!("[图标下载] {error}");
            outcome.store(true, Ordering::Relaxed);
        }
    });
    *latest = Some(Download { source, task: task.abort_handle(), failed });
    Ok(())
}

/// 停下正在进行的下载；已经下好的原图留着，下次接着下。
pub fn stop() {
    if let Some(download) = latest().as_ref() {
        download.task.abort();
    }
}

/// 用户在「更新」里设的镜像，资源包也从那里下。
fn mirrors(config: &Value) -> (Vec<String>, bool) {
    let settings = &config["settings"]["mirrorChyan"];
    let mirrors = settings["customMirrors"].as_array().into_iter().flatten();
    (
        mirrors.filter_map(Value::as_str).map(str::to_owned).collect(),
        settings["customMirrorsOnly"] == true,
    )
}

fn answer<T: Serialize>(result: Result<T, String>) -> axum::response::Response {
    match result {
        Ok(value) => Json(value).into_response(),
        Err(error) => {
            log::warn!("[图标下载] {error}");
            withheld(StatusCode::INTERNAL_SERVER_ERROR)(error).into_response()
        }
    }
}

pub(super) async fn get_status(State(state): State<Host>) -> axum::response::Response {
    answer(status(&state.aggregator).await)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Request {
    source: IconSource,
}

pub(super) async fn start(
    State(state): State<Host>,
    Json(request): Json<Request>,
) -> axum::response::Response {
    answer(download(&state.aggregator, &state.app_config, request.source))
}

pub(super) async fn cancel() -> StatusCode {
    stop();
    StatusCode::NO_CONTENT
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearly_every_item_has_an_icon_on_the_wiki() {
        let unique: std::collections::HashSet<_> = ICONS.iter().collect();
        assert_eq!(unique.len(), ICONS.len());
        assert!(ICONS.len() > 2600, "{}", ICONS.len());
        for name in ["三角簇眉", "石英", "黄向日葵种子"] {
            assert!(unique.contains(&name.to_string()), "{name}");
        }
    }

    #[test]
    fn mirrors_are_those_of_the_update_settings() {
        assert_eq!(mirrors(&serde_json::json!({})), (vec![], false));
        let config = serde_json::json!({"settings": {"mirrorChyan": {
            "customMirrors": ["https://mirror.example", 3], "customMirrorsOnly": true}}});
        assert_eq!(mirrors(&config), (vec!["https://mirror.example".to_string()], true));
    }
}

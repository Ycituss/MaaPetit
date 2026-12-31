//! 「扫描背包」的可选图标资源包：不随程序安装，用户点了才从清单里写的地址下载。
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex};
use std::time::{Duration, SystemTime};

use log::warn;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::download::{build_github_routes, build_http_client, RequestRoute};
use super::update_mirrors::{collect_custom_bases, collect_proxy_bases};

/// 智能体从这里读（`shared/item_lists.py` 的 `living_pack`）。
const INSTALLED: &str = "cache/resource-packs/living-icons.npz";
const MAX_BYTES: u64 = 16 * 1024 * 1024;

/// 清单。资源包本身放在仓库外面；换地方存放时只改 `url`，换内容时由
/// `scripts/build_living_atlas.py` 重写大小和校验值。
#[derive(Deserialize)]
struct Pack {
    /// GitHub Release 里的文件。
    url: String,
    bytes: u64,
    sha256: String,
}

static PACK: LazyLock<Pack> = LazyLock::new(|| {
    serde_json::from_str(include_str!("../../../../../build/resource-packs/living-icons.json"))
        .expect("invalid icon pack description")
});

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum LivingIconPack {
    Missing,
    /// 装着的不是这个版本的包。
    Outdated,
    Current,
}

pub fn living_icon_pack_bytes() -> u64 {
    PACK.bytes
}

fn is_current(bytes: &[u8], pack: &Pack) -> bool {
    bytes.len() as u64 == pack.bytes && format!("{:x}", Sha256::digest(bytes)) == pack.sha256
}

pub fn living_icon_pack(data_dir: &Path) -> LivingIconPack {
    pack_state(data_dir, &PACK)
}

/// 上一次算过校验值的文件，和它是不是那个包：下载时每秒问一次状态，不重复读整个文件。
static CHECKED: Mutex<Option<(PathBuf, SystemTime, String, bool)>> = Mutex::new(None);

fn pack_state(data_dir: &Path, pack: &Pack) -> LivingIconPack {
    let path = data_dir.join(INSTALLED);
    let Ok(file) = std::fs::metadata(&path) else {
        return LivingIconPack::Missing;
    };
    if file.len() != pack.bytes {
        return LivingIconPack::Outdated;
    }
    let mut checked = CHECKED.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let modified = file.modified().unwrap_or(SystemTime::UNIX_EPOCH);
    let known = checked.as_ref().filter(|(known, at, sha256, _)| {
        *known == path && *at == modified && *sha256 == pack.sha256
    });
    let current = match known {
        Some((_, _, _, current)) => *current,
        None => {
            let current = std::fs::read(&path).is_ok_and(|bytes| is_current(&bytes, pack));
            *checked = Some((path, modified, pack.sha256.clone(), current));
            current
        }
    };
    if current {
        LivingIconPack::Current
    } else {
        LivingIconPack::Outdated
    }
}

/// 和下载更新时一样的线路。
fn routes(
    pack: &Pack,
    proxy_url: Option<&str>,
    custom_mirrors: &[String],
    mirrors_only: bool,
) -> Vec<RequestRoute> {
    let through = |bases: Vec<String>| bases.iter().map(|base| format!("{base}/{}", pack.url)).collect();
    build_github_routes(
        &pack.url,
        through(collect_proxy_bases(Some(custom_mirrors))),
        proxy_url,
        mirrors_only,
        through(collect_custom_bases(Some(custom_mirrors))),
    )
}

async fn fetch(url: &str, proxy: Option<&str>) -> Result<Vec<u8>, String> {
    let client = build_http_client(
        proxy,
        Duration::from_secs(10),
        Duration::from_secs(120),
        Some(Duration::from_secs(20)),
    )?;
    let mut response = client
        .get(url)
        .send()
        .await
        .and_then(reqwest::Response::error_for_status)
        .map_err(|error| error.without_url().to_string())?;
    let mut bytes = Vec::new();
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|error| error.without_url().to_string())?
    {
        if (bytes.len() + chunk.len()) as u64 > MAX_BYTES {
            return Err("文件过大".into());
        }
        bytes.extend_from_slice(&chunk);
    }
    Ok(bytes)
}

/// 下载并装上资源包。内容必须和这个版本记录的 SHA-256 一致，镜像给的也一样。
pub async fn install_living_icon_pack(
    data_dir: &Path,
    proxy_url: Option<String>,
    custom_mirrors: &[String],
    mirrors_only: bool,
) -> Result<(), String> {
    let routes = routes(&PACK, proxy_url.as_deref(), custom_mirrors, mirrors_only);
    install(data_dir, &PACK, routes).await
}

async fn install(data_dir: &Path, pack: &Pack, routes: Vec<RequestRoute>) -> Result<(), String> {
    let mut errors = Vec::new();
    for route in routes {
        match fetch(&route.url, route.proxy.as_deref()).await {
            Ok(bytes) if is_current(&bytes, pack) => {
                let path = data_dir.join(INSTALLED);
                return tokio::task::spawn_blocking(move || {
                    if let Some(folder) = path.parent() {
                        std::fs::create_dir_all(folder)?;
                    }
                    obsyc_storage::write_atomic(&path, bytes)
                })
                .await
                .map_err(|error| error.to_string())?
                .map_err(|error| format!("保存图标资源包失败: {error}"));
            }
            Ok(_) => errors.push("内容和这个版本的资源包不一致".to_string()),
            Err(error) => errors.push(error),
        }
        warn!("[图标资源包] 线路失败: {}: {}", route.label, errors[errors.len() - 1]);
    }
    errors.dedup();
    Err(format!("图标资源包下载失败: {}", errors.join("; ")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};

    fn pack_of(bytes: &[u8]) -> Pack {
        Pack {
            url: "https://github.com/owner/repo/releases/download/packs/icons.npz".into(),
            bytes: bytes.len() as u64,
            sha256: format!("{:x}", Sha256::digest(bytes)),
        }
    }

    /// 每个请求按顺序拿到一个回答。
    fn serve(answers: Vec<(&'static str, &'static [u8])>) -> String {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            for (status, body) in answers {
                let (mut stream, _) = listener.accept().unwrap();
                let _ = stream.read(&mut [0; 4096]).unwrap();
                let head = format!(
                    "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                stream.write_all(head.as_bytes()).unwrap();
                stream.write_all(body).unwrap();
            }
        });
        format!("http://{address}/pack")
    }

    /// 不走代理、直接访问的线路。
    fn direct(url: &str) -> RequestRoute {
        build_github_routes(url, vec![], None, true, vec![url.to_string()]).remove(0)
    }

    fn proxied(routes: &[RequestRoute]) -> Vec<(&str, Option<&str>)> {
        routes.iter().map(|route| (route.url.as_str(), route.proxy.as_deref())).collect()
    }

    #[test]
    fn the_description_names_a_release_file() {
        assert_eq!(PACK.sha256.len(), 64);
        assert!(PACK.bytes < MAX_BYTES);
        assert!(PACK.url.starts_with("https://github.com/"));
        // Every version has a file of its own: an older client still asks for the older one.
        let name = format!("living-icons-{}.npz", &PACK.sha256[..8]);
        assert!(PACK.url.contains("/releases/download/") && PACK.url.ends_with(&name), "{}", PACK.url);
    }

    #[test]
    fn mirrors_are_reached_without_the_proxy() {
        let pack = pack_of(b"icons");
        let mirrors = ["https://mirror.example/".to_string(), "http://plain.example".to_string()];
        let mirrored = format!("https://mirror.example/{}", pack.url);
        let used = routes(&pack, Some("http://127.0.0.1:7890"), &mirrors, false);
        let expected = [(pack.url.as_str(), Some("http://127.0.0.1:7890")), (mirrored.as_str(), None)];
        assert_eq!(proxied(&used), expected);
        assert_eq!(proxied(&routes(&pack, Some("http://127.0.0.1:7890"), &mirrors, true)), expected[1..]);
        // Without a proxy of the user's own there is always a direct try, whatever the system has set.
        assert!(proxied(&routes(&pack, None, &[], false)).contains(&(pack.url.as_str(), None)));
    }

    #[tokio::test]
    async fn only_the_right_file_is_installed() {
        let dir = tempfile::tempdir().unwrap();
        let pack = pack_of(b"icons");
        assert_eq!(pack_state(dir.path(), &pack), LivingIconPack::Missing);
        let url = serve(vec![("404 Not Found", b""), ("200 OK", b"other"), ("200 OK", b"icons")]);
        install(dir.path(), &pack, vec![direct(&url), direct(&url), direct(&url)]).await.unwrap();
        assert_eq!(pack_state(dir.path(), &pack), LivingIconPack::Current);
        assert_eq!(pack_state(dir.path(), &pack_of(b"newer")), LivingIconPack::Outdated);
    }

    #[tokio::test]
    async fn a_failed_download_leaves_the_installed_pack_alone() {
        let dir = tempfile::tempdir().unwrap();
        let old = pack_of(b"old");
        install(dir.path(), &old, vec![direct(&serve(vec![("200 OK", b"old")]))]).await.unwrap();
        let url = serve(vec![("200 OK", b"broken")]);
        let error = install(dir.path(), &pack_of(b"icons"), vec![direct(&url)]).await.unwrap_err();
        assert!(error.contains("不一致"), "{error}");
        assert_eq!(pack_state(dir.path(), &old), LivingIconPack::Current);
    }

    #[test]
    fn a_file_is_looked_at_again_only_when_it_changed() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(INSTALLED);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, b"icons").unwrap();
        let at = std::fs::metadata(&path).unwrap().modified().unwrap();
        let pack = pack_of(b"icons");
        assert_eq!(pack_state(dir.path(), &pack), LivingIconPack::Current);
        // The same size and time: not read again. Another time: read.
        std::fs::write(&path, b"other").unwrap();
        let file = std::fs::File::options().write(true).open(&path).unwrap();
        file.set_modified(at).unwrap();
        assert_eq!(pack_state(dir.path(), &pack), LivingIconPack::Current);
        file.set_modified(at + Duration::from_secs(5)).unwrap();
        assert_eq!(pack_state(dir.path(), &pack), LivingIconPack::Outdated);
    }
}

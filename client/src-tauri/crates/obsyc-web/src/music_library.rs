//! 公开曲库代理。
//!
//! 曲库服务的浏览器跨域策略只允许其自己的站点，因此由本机后端代为读取。
//! 请求目标固定，不接受前端传入 URL，也不会读取或上传任何本地文件。

use std::sync::OnceLock;
use std::time::Duration;

use serde_json::Value;

const SONGS_URL: &str = "https://bugu-tunes.yixiaojiu.top/api/v2/songs";
const MAX_RESPONSE_BYTES: usize = 8 * 1024 * 1024;
const REQUEST_TIMEOUT: Duration = Duration::from_secs(20);
const CONNECT_TIMEOUT: Duration = Duration::from_secs(8);

static SHARED_CLIENT: OnceLock<Result<reqwest::Client, String>> = OnceLock::new();

fn shared_client() -> Result<&'static reqwest::Client, String> {
    SHARED_CLIENT
        .get_or_init(|| {
            reqwest::Client::builder()
                .connect_timeout(CONNECT_TIMEOUT)
                .timeout(REQUEST_TIMEOUT)
                .redirect(reqwest::redirect::Policy::none())
                .build()
                .map_err(|error| {
                    log::warn!("Could not initialize online song catalog client: {error}");
                    "无法连接曲库服务，请稍后重试".to_string()
                })
        })
        .as_ref()
        .map_err(Clone::clone)
}

fn parse_catalog(bytes: &[u8]) -> Result<Value, String> {
    let catalog: Value =
        serde_json::from_slice(bytes).map_err(|_| "曲库返回的数据格式不正确".to_string())?;
    let songs = catalog
        .get("songs")
        .and_then(Value::as_array)
        .ok_or_else(|| "曲库返回的数据缺少曲目列表".to_string())?;
    if songs.is_empty() {
        return Err("曲库暂时没有可导入的曲目".to_string());
    }
    if songs.len() > 20_000 {
        return Err("曲库返回的数据超过预期大小".to_string());
    }
    Ok(catalog)
}

/// 读取布谷小调公开曲库。目标地址固定；限制超时、重定向和响应大小。
pub async fn get_bugu_tunes_songs_impl() -> Result<Value, String> {
    let client = shared_client()?;

    let mut response = client
        .get(SONGS_URL)
        .header(reqwest::header::ACCEPT, "application/json")
        .header(reqwest::header::USER_AGENT, "Obsyc")
        .send()
        .await
        .map_err(|error| {
            log::warn!("Online song catalog request failed: {error}");
            "曲库服务暂时无法访问，请检查网络后重试".to_string()
        })?;

    if !response.status().is_success() {
        log::warn!("Online song catalog returned HTTP {}", response.status());
        return Err(format!(
            "曲库服务暂时不可用（HTTP {}），请稍后重试",
            response.status().as_u16()
        ));
    }
    if response
        .content_length()
        .is_some_and(|length| length > MAX_RESPONSE_BYTES as u64)
    {
        return Err("曲库返回的数据超过预期大小".to_string());
    }

    let mut bytes = Vec::new();
    while let Some(chunk) = response.chunk().await.map_err(|error| {
        log::warn!("Online song catalog stream failed: {error}");
        "曲库下载中断，请检查网络后重试".to_string()
    })? {
        if bytes.len().saturating_add(chunk.len()) > MAX_RESPONSE_BYTES {
            return Err("曲库返回的数据超过预期大小".to_string());
        }
        bytes.extend_from_slice(&chunk);
    }
    parse_catalog(&bytes)
}

/// Web API adapter. The browser client reaches this through `/api/music/bugu-tunes/songs`.
pub async fn get_bugu_tunes_songs() -> Result<axum::Json<Value>, (axum::http::StatusCode, String)> {
    get_bugu_tunes_songs_impl().await.map(axum::Json).map_err(|error| {
        log::warn!("Could not read Bugu Tunes catalog: {error}");
        (axum::http::StatusCode::BAD_GATEWAY, error)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_minimal_catalog() {
        let catalog = parse_catalog(br#"{"songs":[{"id":"a","title":"t","sheet":"A"}],"generated_at":"now"}"#)
            .expect("valid catalog");
        assert_eq!(catalog["songs"][0]["id"], "a");
        assert_eq!(catalog["generated_at"], "now");
    }

    #[test]
    fn rejects_unexpected_upstream_payloads() {
        assert!(parse_catalog(b"<html>gateway error</html>").is_err());
        assert!(parse_catalog(br#"{"songs":[]}"#).is_err());
        assert!(parse_catalog(br#"{"songs":{}}"#).is_err());
        assert!(parse_catalog(b"{}").is_err());
    }
}

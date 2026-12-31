//! Frontend HTTP endpoints.
use super::*;

/// 编译时嵌入的前端构建产物（../../../dist 目录，即 client/dist）
/// release 构建时由 beforeBuildCommand (`pnpm build`) 生成
#[cfg(not(debug_assertions))]
#[derive(RustEmbed)]
#[folder = "../../../dist"]
struct FrontendAssets;

/// dev 构建中，Vite dev server 的地址（与 tauri.conf.json devUrl 保持一致）
#[cfg(debug_assertions)]
pub(super) const VITE_DEV_URL: &str = "http://localhost:1420";

/// dev 模式专用：将前端静态资源请求反向代理到 Vite dev server，
/// 从而获得实时 HMR 而无需重新编译 Rust。
#[cfg(debug_assertions)]
pub(super) async fn serve_vite_proxy(uri: axum::http::Uri) -> impl IntoResponse {
    let path = uri.path_and_query().map(|pq| pq.as_str()).unwrap_or("/");
    let url = format!("{}{}", VITE_DEV_URL, path);

    match reqwest::get(&url).await {
        Ok(resp) => {
            let status = axum::http::StatusCode::from_u16(resp.status().as_u16())
                .unwrap_or(axum::http::StatusCode::OK);
            let content_type = resp
                .headers()
                .get(reqwest::header::CONTENT_TYPE)
                .and_then(|v| v.to_str().ok())
                .unwrap_or("application/octet-stream")
                .to_string();
            let body = resp.bytes().await.unwrap_or_default().to_vec();
            (status, [(header::CONTENT_TYPE, content_type)], body).into_response()
        }
        Err(_) => {
            // Vite dev server 尚未就绪时返回自动刷新页面
            (
                StatusCode::SERVICE_UNAVAILABLE,
                [(header::CONTENT_TYPE, "text/html; charset=utf-8")],
                b"<html><body><p>Waiting for Vite dev server...</p>\
                  <script>setTimeout(()=>location.reload(),2000)</script></body></html>"
                    .to_vec(),
            )
                .into_response()
        }
    }
}

#[cfg(not(debug_assertions))]
fn mime_from_extension(ext: &str) -> &'static str {
    match ext {
        "html" | "htm" => "text/html; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "js" | "mjs" => "application/javascript; charset=utf-8",
        "json" | "jsonc" => "application/json; charset=utf-8",
        "txt" => "text/plain; charset=utf-8",
        "md" => "text/markdown; charset=utf-8",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "gif" => "image/gif",
        "webp" => "image/webp",
        "svg" => "image/svg+xml",
        "ico" => "image/x-icon",
        "bmp" => "image/bmp",
        "woff" => "font/woff",
        "woff2" => "font/woff2",
        "ttf" => "font/ttf",
        "wasm" => "application/wasm",
        _ => "application/octet-stream",
    }
}

#[cfg(not(debug_assertions))]
fn guess_mime(path: &str) -> &'static str {
    mime_from_extension(path.rsplit('.').next().unwrap_or(""))
}

/// 从内嵌资源提供前端文件，支持 SPA 路由回退（未匹配路径返回 index.html）
#[cfg(not(debug_assertions))]
pub(super) async fn serve_embedded(uri: axum::http::Uri) -> impl IntoResponse {
    let path = uri.path().trim_start_matches('/');
    let path = if path.is_empty() { "index.html" } else { path };

    if let Some(file) = FrontendAssets::get(path) {
        return (
            StatusCode::OK,
            [(header::CONTENT_TYPE, guess_mime(path))],
            file.data.into_owned(),
        )
            .into_response();
    }

    // SPA fallback: 非文件路径一律返回 index.html，由前端路由接管
    if let Some(file) = FrontendAssets::get("index.html") {
        return (
            StatusCode::OK,
            [(header::CONTENT_TYPE, "text/html; charset=utf-8")],
            file.data.into_owned(),
        )
            .into_response();
    }

    StatusCode::NOT_FOUND.into_response()
}

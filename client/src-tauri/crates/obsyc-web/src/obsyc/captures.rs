//! Captures HTTP endpoints.
use super::{inside::withheld, *};

/// POST /api/obsyc/instances/:id/screenshot
///
/// 返回该实例的最新缓存截图（PNG 二进制）。
///
/// 若后端截图循环已运行（订阅者存在），缓存通常立即可用。
/// 若缓存为空（从未截图），则回退到一次性触发 post_screencap 并等待（最多 10 秒），
/// 保持对未订阅场景的兼容性。
pub(super) async fn get_screenshot(
    State(state): State<WebState>,
    axum::extract::Path(instance_id): axum::extract::Path<String>,
) -> impl IntoResponse {
    // 优先返回缓存，无缓存时触发一次兜底截图并等待（最多 10 秒）
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    let mut fallback_triggered = false;

    loop {
        match get_cached_image(&state.obsyc_state, &instance_id) {
            Ok(data_url) if !data_url.is_empty() => {
                if let Some(b64) = data_url.strip_prefix("data:image/png;base64,") {
                    use base64::{engine::general_purpose::STANDARD, Engine as _};
                    if let Ok(bytes) = STANDARD.decode(b64) {
                        return (StatusCode::OK, [(header::CONTENT_TYPE, "image/png")], bytes)
                            .into_response();
                    }
                }
                return Json(serde_json::json!({ "dataUrl": data_url })).into_response();
            }
            _ => {}
        }

        if std::time::Instant::now() > deadline {
            return (
                StatusCode::GATEWAY_TIMEOUT,
                Json(serde_json::json!({ "error": "截图超时" })),
            )
                .into_response();
        }

        // 缓存为空时兜底触发一次截图（兼容无订阅者场景）
        if !fallback_triggered {
            fallback_triggered = true;
            let _ = post_screencap(&state.obsyc_state, &instance_id);
        }

        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    }
}

/// POST /api/obsyc/instances/:id/screenshot/subscribe
/// Body: `{ "subscriber_id": "...", "interval_ms": 200 }`
///
/// 注册截图订阅者。后端统一截图循环将按所有订阅者中最快的间隔驱动截图，
/// 确保同一实例的 post_screencap 全局只有一份在运行。
pub(super) async fn screenshot_subscribe(
    State(state): State<Host>,
    axum::extract::Path(instance_id): axum::extract::Path<String>,
    Json(body): Json<serde_json::Value>,
) -> impl IntoResponse {
    let subscriber_id = match body.get("subscriber_id").and_then(|v| v.as_str()) {
        Some(id) => id.to_string(),
        None => {
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({ "error": "missing subscriber_id" })),
            )
                .into_response();
        }
    };
    let interval_ms = body
        .get("interval_ms")
        .and_then(|v| v.as_u64())
        .unwrap_or(1000);

    match obsyc_obsyc::screenshot_subscribe(
        state.obsyc_state,
        instance_id,
        subscriber_id,
        interval_ms,
    ) {
        Ok(()) => Json(serde_json::json!({ "ok": true })).into_response(),
        Err(error) => (
            StatusCode::CONFLICT,
            Json(serde_json::json!({"error":error})),
        )
            .into_response(),
    }
}

/// POST /api/obsyc/instances/:id/screenshot/unsubscribe
/// Body: `{ "subscriber_id": "..." }`
///
/// 取消截图订阅。若该实例无剩余订阅者，截图循环将自动停止。
pub(super) async fn screenshot_unsubscribe(
    State(state): State<Host>,
    axum::extract::Path(instance_id): axum::extract::Path<String>,
    Json(body): Json<serde_json::Value>,
) -> impl IntoResponse {
    let subscriber_id = match body.get("subscriber_id").and_then(|v| v.as_str()) {
        Some(id) => id.to_string(),
        None => {
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({ "error": "missing subscriber_id" })),
            )
                .into_response();
        }
    };
    match obsyc_obsyc::screenshot_unsubscribe(&state.obsyc_state, &instance_id, &subscriber_id) {
        Ok(()) => Json(serde_json::json!({ "ok": true })).into_response(),
        Err(error) => withheld(StatusCode::INTERNAL_SERVER_ERROR)(error).into_response(),
    }
}

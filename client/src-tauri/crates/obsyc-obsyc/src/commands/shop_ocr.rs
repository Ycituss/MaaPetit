//! Capture the running Petit Planet game window and extract the focused
//! Glenn's Goods item name via ObsycFramework's built-in PaddleOCR model.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use obsyc_framework::buffer::ObsycImageBuffer;
use obsyc_framework::common::{ObsycStatus, Win32InputMethod, Win32ScreencapMethod};
use obsyc_framework::controller::Controller;
use obsyc_framework::resource::Resource;
use obsyc_framework::tasker::Tasker;
use obsyc_framework::toolkit::Toolkit;
use serde::Serialize;
use serde_json::{json, Value};

use obsyc_hdr::ManagedController;

use super::types::ObsycState;
use obsyc_storage as utils;

pub const ERR_OBSYC_UNAVAILABLE: &str = "SHOP_OCR_OBSYC_UNAVAILABLE";
pub const ERR_TOOLKIT_UNAVAILABLE: &str = "SHOP_OCR_TOOLKIT_UNAVAILABLE";
pub const ERR_WINDOW_NOT_FOUND: &str = "SHOP_OCR_WINDOW_NOT_FOUND";
pub const ERR_CAPTURE_FAILED: &str = "SHOP_OCR_CAPTURE_FAILED";
pub const ERR_RESOURCE_NOT_FOUND: &str = "SHOP_OCR_RESOURCE_NOT_FOUND";
pub const ERR_RECOGNITION_FAILED: &str = "SHOP_OCR_RECOGNITION_FAILED";

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ShopOcrCaptureResult {
    pub item_name: Option<String>,
    pub raw_texts: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OcrBox {
    pub text: String,
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

struct CachedOcrEngine {
    // Keep `tasker` before `_resource` so Rust drops `Tasker` before `Resource`.
    tasker: Tasker,
    _resource: Resource,
}

struct CachedWin32Capture {
    hwnd: usize,
    controller: ManagedController,
}

// Temporary capture controller & OCR engine are held behind Mutexes and released
// explicitly via `aggregator_release_shop_ocr_impl` when the publish dialog closes.
struct ShopOcrRuntime {
    engine: Mutex<Option<CachedOcrEngine>>,
    capture: Mutex<Option<CachedWin32Capture>>,
}

static SHOP_OCR_RUNTIME: OnceLock<ShopOcrRuntime> = OnceLock::new();

fn runtime() -> &'static ShopOcrRuntime {
    SHOP_OCR_RUNTIME.get_or_init(|| ShopOcrRuntime {
        engine: Mutex::new(None),
        capture: Mutex::new(None),
    })
}

fn catch_toolkit_ffi<T>(call: impl FnOnce() -> T) -> Result<T, String> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(call))
        .map_err(|_| ERR_TOOLKIT_UNAVAILABLE.to_string())
}

fn has_ocr_model_dir(path: &Path) -> bool {
    path.join("model").join("ocr").is_dir()
}

fn resolve_resource_dir(state: &ObsycState) -> Result<PathBuf, String> {
    let mut candidates = Vec::new();
    if let Ok(guard) = state.resource_dir.lock() {
        if let Some(dir) = guard.as_ref() {
            candidates.push(dir.clone());
        }
    }
    if let Ok(exe_dir) = utils::get_exe_directory() {
        candidates.push(exe_dir.join("resource"));
        if let Some(parent) = exe_dir.parent() {
            candidates.push(parent.join("resource"));
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("resource"));
            if let Some(parent) = dir.parent() {
                candidates.push(parent.join("resource"));
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("resource"));
        if let Some(parent) = cwd.parent() {
            candidates.push(parent.join("resource"));
        }
    }
    for path in candidates {
        if has_ocr_model_dir(&path) {
            return Ok(path);
        }
    }
    Err(ERR_RESOURCE_NOT_FOUND.to_string())
}

fn find_loaded_instance_resource(state: &ObsycState) -> Option<Resource> {
    let instances = state.instances.lock().ok()?;
    instances
        .values()
        .filter_map(|inst| inst.resource.as_ref())
        .find(|res| res.loaded())
        .cloned()
}

fn ensure_ocr_tasker(state: &ObsycState) -> Result<Tasker, String> {
    let mut guard = runtime()
        .engine
        .lock()
        .map_err(|_| ERR_RECOGNITION_FAILED.to_string())?;
    if let Some(cached) = guard.as_ref() {
        return Ok(cached.tasker.clone());
    }

    let resource = if let Some(shared) = find_loaded_instance_resource(state) {
        shared
    } else {
        let res_dir = resolve_resource_dir(state)?;
        let resource = Resource::new().map_err(|_| ERR_RECOGNITION_FAILED.to_string())?;
        let res_str = res_dir.to_string_lossy().to_string();
        let job = resource
            .post_bundle(&res_str)
            .map_err(|_| ERR_RECOGNITION_FAILED.to_string())?;
        if job.wait() != ObsycStatus::SUCCEEDED {
            return Err(ERR_RECOGNITION_FAILED.to_string());
        }
        resource
    };

    let tasker = Tasker::new().map_err(|_| ERR_RECOGNITION_FAILED.to_string())?;
    tasker
        .bind_resource(&resource)
        .map_err(|_| ERR_RECOGNITION_FAILED.to_string())?;
    let cloned = tasker.clone();
    *guard = Some(CachedOcrEngine {
        tasker,
        _resource: resource,
    });
    Ok(cloned)
}

/// Release any temporary Win32 capture controller (and its WGC session) and cached
/// OCR tasker/resource when the publish dialog closes.
pub async fn aggregator_release_shop_ocr_impl() {
    let _ = tokio::task::spawn_blocking(|| {
        if let Some(rt) = SHOP_OCR_RUNTIME.get() {
            let cap = rt.capture.lock().ok().and_then(|mut g| g.take());
            let eng = rt.engine.lock().ok().and_then(|mut g| g.take());
            drop(cap);
            drop(eng);
        }
    })
    .await;
}

fn is_petit_planet_window(name: &str, class_name: &str) -> bool {
    let lower_name = name.to_lowercase();
    let lower_class = class_name.to_lowercase();
    let title_match = lower_name.contains("星布谷地") || lower_name.contains("petit planet");
    if title_match {
        return true;
    }
    lower_class == "unitywndclass" && lower_name.contains("petit")
}

fn capture_via_existing_instance(state: &ObsycState) -> Option<ObsycImageBuffer> {
    let (controller, is_busy) = {
        let instances = state.instances.lock().ok()?;
        instances
            .values()
            .filter_map(|inst| {
                let ctrl = inst.controller.as_ref()?;
                if !ctrl.connected() {
                    return None;
                }
                Some((ctrl.clone(), inst.busy()))
            })
            .next()?
    };

    // When a task is actively running, read its cached frame first to avoid contending
    // with the active screencap pipeline.
    if is_busy {
        if let Ok(img) = controller.cached_image() {
            if img.width() > 0 && img.height() > 0 {
                return Some(img);
            }
        }
    }

    let id = controller.post_screencap().ok()?;
    if controller.wait(id) != ObsycStatus::SUCCEEDED {
        return None;
    }
    controller.cached_image().ok()
}

fn controller_matches_hdr_mode(controller: &ManagedController) -> bool {
    #[cfg(windows)]
    {
        let want_proxy = obsyc_hdr::global_config().mode().uses_proxy();
        matches!(controller, ManagedController::HdrCustom(_)) == want_proxy
    }
    #[cfg(not(windows))]
    {
        let _ = controller;
        true
    }
}

fn wrap_connected_win32_controller(
    native: Controller,
    hwnd: usize,
    method: u64,
) -> ManagedController {
    #[cfg(windows)]
    {
        if !obsyc_hdr::global_config().mode().uses_proxy() {
            return ManagedController::Native(native);
        }
        match obsyc_hdr::HdrControllerHandle::wrap(native.clone(), hwnd as u64, method) {
            Ok(hdr_ctrl) => {
                let _ = hdr_ctrl.set_screenshot_target_short_side(720);
                let outer_ok = hdr_ctrl
                    .post_connection()
                    .map(|id| hdr_ctrl.wait(id) == ObsycStatus::SUCCEEDED && hdr_ctrl.connected())
                    .unwrap_or(false);
                if outer_ok {
                    ManagedController::HdrCustom(hdr_ctrl)
                } else {
                    let _ = native.set_screenshot_use_raw_size(false);
                    let _ = native.set_screenshot_target_short_side(720);
                    ManagedController::Native(native)
                }
            }
            Err(_) => {
                let _ = native.set_screenshot_use_raw_size(false);
                let _ = native.set_screenshot_target_short_side(720);
                ManagedController::Native(native)
            }
        }
    }
    #[cfg(not(windows))]
    {
        let _ = (hwnd, method);
        ManagedController::Native(native)
    }
}

fn capture_via_win32_window() -> Result<ObsycImageBuffer, String> {
    let windows = catch_toolkit_ffi(Toolkit::find_desktop_windows)?
        .map_err(|_| ERR_TOOLKIT_UNAVAILABLE.to_string())?;
    let target = windows
        .iter()
        .find(|w| is_petit_planet_window(&w.window_name, &w.class_name))
        .ok_or_else(|| ERR_WINDOW_NOT_FOUND.to_string())?;
    let hwnd = target.hwnd;

    let mut guard = runtime()
        .capture
        .lock()
        .map_err(|_| ERR_CAPTURE_FAILED.to_string())?;

    if let Some(cached) = guard.as_ref() {
        if cached.hwnd == hwnd
            && cached.controller.connected()
            && controller_matches_hdr_mode(&cached.controller)
        {
            if let Ok(id) = cached.controller.post_screencap() {
                if cached.controller.wait(id) == ObsycStatus::SUCCEEDED {
                    if let Ok(img) = cached.controller.cached_image() {
                        if img.width() > 0 && img.height() > 0 {
                            return Ok(img);
                        }
                    }
                }
            }
        }
    }

    let methods = [
        Win32ScreencapMethod::FRAME_POOL,
        Win32ScreencapMethod::DXGI_DESKTOP_DUP,
        Win32ScreencapMethod::PRINT_WINDOW,
        Win32ScreencapMethod::GDI,
    ];
    for method in methods {
        let Ok(native) = Controller::new_win32(
            hwnd as *mut std::ffi::c_void,
            method.bits(),
            Win32InputMethod::SEIZE.bits(),
            Win32InputMethod::SEIZE.bits(),
        ) else {
            continue;
        };
        let _ = native.set_screenshot_target_short_side(720);
        let Ok(conn_id) = native.post_connection() else {
            continue;
        };
        if native.wait(conn_id) != ObsycStatus::SUCCEEDED || !native.connected() {
            continue;
        }
        let controller = wrap_connected_win32_controller(native, hwnd, method.bits());
        let Ok(cap_id) = controller.post_screencap() else {
            continue;
        };
        if controller.wait(cap_id) != ObsycStatus::SUCCEEDED {
            continue;
        }
        if let Ok(img) = controller.cached_image() {
            if img.width() > 0 && img.height() > 0 {
                *guard = Some(CachedWin32Capture { hwnd, controller });
                return Ok(img);
            }
        }
    }
    Err(ERR_CAPTURE_FAILED.to_string())
}

fn parse_ocr_boxes(detail: &Value) -> Vec<OcrBox> {
    let mut out = Vec::new();
    let Some(all) = detail.get("all").and_then(Value::as_array) else {
        return out;
    };
    for entry in all {
        let text = entry
            .get("text")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        if text.is_empty() {
            continue;
        }
        let Some(rect) = entry.get("box").and_then(Value::as_array) else {
            continue;
        };
        if rect.len() < 4 {
            continue;
        }
        let x = rect[0].as_i64().unwrap_or(0) as i32;
        let y = rect[1].as_i64().unwrap_or(0) as i32;
        let w = rect[2].as_i64().unwrap_or(0) as i32;
        let h = rect[3].as_i64().unwrap_or(0) as i32;
        out.push(OcrBox { text, x, y, w, h });
    }
    out
}

fn clean_item_text(raw: &str) -> String {
    raw.trim()
        .trim_matches(|c: char| {
            matches!(
                c,
                '·' | '•'
                    | ':'
                    | '：'
                    | '|'
                    | '['
                    | ']'
                    | '【'
                    | '】'
                    | '('
                    | ')'
                    | '（'
                    | '）'
                    | '"'
                    | '\''
            )
        })
        .trim()
        .to_string()
}

fn is_anchor_button(text: &str) -> bool {
    let t = text.trim();
    t.contains("购买")
        || t.contains("试穿")
        || t.contains("查看服装详情")
        || t.contains("查看家具详情")
        || t.contains("查看商品详情")
        || t.contains("查看详情")
        || t.eq_ignore_ascii_case("buy")
        || t.eq_ignore_ascii_case("try on")
}

fn is_noise_text(text: &str) -> bool {
    let t = clean_item_text(text);
    if t.is_empty() {
        return true;
    }
    let char_len = t.chars().count();
    if char_len > 15 {
        return true;
    }
    if is_anchor_button(&t) {
        return true;
    }
    if t.chars()
        .all(|c| c.is_ascii_alphanumeric() || c.is_ascii_punctuation() || c.is_whitespace())
    {
        let upper = t.to_ascii_uppercase();
        if char_len <= 4
            || matches!(
                upper.as_str(),
                "TAB" | "ESC" | "ALT" | "ENTER" | "SHIFT" | "CTRL" | "SPACE" | "F1" | "F2" | "F3"
            )
        {
            return true;
        }
        let stripped: String = t
            .chars()
            .filter(|c| !matches!(c, ',' | '.' | ' ' | '+' | '-'))
            .collect();
        if stripped.chars().all(|c| c.is_ascii_digit())
            || upper.contains("MS")
            || upper.contains("FPS")
            || upper.contains("UID")
            || upper.contains("CPU")
            || upper.contains("GPU")
            || upper.ends_with('%')
        {
            return true;
        }
    }
    const UI_WORDS: &[&str] = &[
        "背包",
        "星湾",
        "活动中心",
        "星海唤舟",
        "沐雪季",
        "取消",
        "确认",
        "返回",
        "对话",
        "显示鼠标",
        "关闭",
        "已售罄",
        "已拥有",
        "当前区域暂不可用",
        "备忘所需",
        "杂货小物",
        "缤纷园艺",
        "星球建设",
        "格连商店",
    ];
    UI_WORDS.contains(&t.as_str())
}

fn has_cjk(text: &str) -> bool {
    text.chars().any(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c))
}

/// Extract the shop item name located directly above the in-game "购买 / 试穿" prompt.
pub fn extract_shop_item_name(boxes: &[OcrBox]) -> Option<String> {
    if boxes.is_empty() {
        return None;
    }

    let anchor = boxes
        .iter()
        .filter(|b| b.text.contains("购买") || b.text.eq_ignore_ascii_case("buy"))
        .min_by_key(|b| b.y)
        .or_else(|| {
            boxes
                .iter()
                .filter(|b| is_anchor_button(&b.text))
                .min_by_key(|b| b.y)
        });

    if let Some(anchor) = anchor {
        let max_gap = (anchor.h * 5).clamp(90, 200);
        let min_x = anchor.x - 140;
        let max_x = anchor.x + anchor.w + 180;

        let mut above: Vec<&OcrBox> = boxes
            .iter()
            .filter(|b| {
                if is_noise_text(&b.text) {
                    return false;
                }
                let bottom = b.y + b.h;
                let vertical_ok = bottom <= anchor.y + 18 && anchor.y - bottom <= max_gap;
                let horizontal_ok = b.x + b.w >= min_x && b.x <= max_x;
                vertical_ok && horizontal_ok
            })
            .collect();

        if !above.is_empty() {
            above.sort_by_key(|b| -(b.y + b.h));
            let target_y = above[0].y;
            let line_tol = (above[0].h / 2).max(14);
            let mut same_line: Vec<&OcrBox> = above
                .into_iter()
                .filter(|b| (b.y - target_y).abs() <= line_tol)
                .collect();
            same_line.sort_by_key(|b| b.x);
            let joined: String = same_line
                .into_iter()
                .map(|b| clean_item_text(&b.text))
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>()
                .join("");
            let cleaned = clean_item_text(&joined);
            if !cleaned.is_empty() && cleaned.chars().count() <= 15 && !is_noise_text(&cleaned) {
                return Some(cleaned);
            }
        }
    }

    boxes
        .iter()
        .map(|b| (b, clean_item_text(&b.text)))
        .filter(|(_, text)| !is_noise_text(text) && has_cjk(text) && text.chars().count() >= 2)
        .min_by_key(|(b, _)| (b.y - 360).abs())
        .map(|(_, text)| text)
}

/// Detect the bright yellow selection border around the active item card in
/// the Glenn's Goods grid dialog. Returns `(x, y, width, height)` in image pixels.
pub fn detect_yellow_selection_box(
    bgr: &[u8],
    width: i32,
    height: i32,
    channels: i32,
) -> Option<(i32, i32, i32, i32)> {
    if width <= 0 || height <= 0 || (channels != 3 && channels != 4) {
        return None;
    }
    let w = width as usize;
    let h = height as usize;
    let ch = channels as usize;
    if bgr.len() < w * h * ch {
        return None;
    }

    // Restrict search to the right-side shop grid area (supports up to 3 rows down to 98% height).
    let x0 = ((w as f64) * 0.42).round() as usize;
    let y0 = ((h as f64) * 0.14).round() as usize;
    let x1 = ((w as f64) * 0.99).round().min(w as f64) as usize;
    let y1 = ((h as f64) * 0.98).round().min(h as f64) as usize;
    if x1 <= x0 || y1 <= y0 {
        return None;
    }

    let roi_w = x1 - x0;
    let roi_h = y1 - y0;
    let mut row_counts = vec![0usize; roi_h];
    let mut col_counts = vec![0usize; roi_w];

    for y in y0..y1 {
        let row_offset = y * w * ch;
        let ry = y - y0;
        for x in x0..x1 {
            let idx = row_offset + x * ch;
            let b = bgr[idx] as i32;
            let g = bgr[idx + 1] as i32;
            let r = bgr[idx + 2] as i32;
            if r >= 210 && g >= 170 && b <= 115 && (r - b) >= 105 && (g - b) >= 65 {
                row_counts[ry] += 1;
                col_counts[x - x0] += 1;
            }
        }
    }

    let min_row = ((w as f64) * 0.08).round() as usize;
    let min_col = ((h as f64) * 0.14).round() as usize;

    let first_y = row_counts.iter().position(|&c| c >= min_row)?;
    let last_y = row_counts.iter().rposition(|&c| c >= min_row)?;
    let first_x = col_counts.iter().position(|&c| c >= min_col)?;
    let last_x = col_counts.iter().rposition(|&c| c >= min_col)?;

    let bx = (x0 + first_x) as i32;
    let by = (y0 + first_y) as i32;
    let bw = (last_x.saturating_sub(first_x) + 1) as i32;
    let bh = (last_y.saturating_sub(first_y) + 1) as i32;

    let min_w = ((w as f64) * 0.08).round() as i32;
    let max_w = ((w as f64) * 0.30).round() as i32;
    let min_h = ((h as f64) * 0.15).round() as i32;
    let max_h = ((h as f64) * 0.45).round() as i32;
    if bw < min_w || bw > max_w || bh < min_h || bh > max_h {
        return None;
    }

    Some((bx, by, bw, bh))
}

/// Extract the item name from OCR boxes captured inside a yellow-selected grid card.
pub fn extract_selected_card_item_name(boxes: &[OcrBox]) -> Option<String> {
    let mut candidates: Vec<&OcrBox> = boxes
        .iter()
        .filter(|b| {
            let cleaned = clean_item_text(&b.text);
            !cleaned.is_empty() && !is_noise_text(&cleaned) && has_cjk(&cleaned)
        })
        .collect();
    if candidates.is_empty() {
        return None;
    }
    candidates.sort_by_key(|b| -(b.y + b.h));
    let target_y = candidates[0].y;
    let line_tol = (candidates[0].h / 2).max(12);
    let mut same_line: Vec<&OcrBox> = candidates
        .into_iter()
        .filter(|b| (b.y - target_y).abs() <= line_tol)
        .collect();
    same_line.sort_by_key(|b| b.x);
    let joined: String = same_line
        .into_iter()
        .map(|b| clean_item_text(&b.text))
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join("");
    let cleaned = clean_item_text(&joined);
    if !cleaned.is_empty() && cleaned.chars().count() <= 15 && !is_noise_text(&cleaned) {
        Some(cleaned)
    } else {
        None
    }
}

fn run_ocr_on_roi(
    tasker: &Tasker,
    image: &ObsycImageBuffer,
    roi: [i32; 4],
) -> Result<Vec<OcrBox>, String> {
    let reco_param = json!({
        "roi": roi,
        "threshold": 0.3
    })
    .to_string();

    let job = tasker
        .post_recognition("OCR", &reco_param, image)
        .map_err(|_| ERR_RECOGNITION_FAILED.to_string())?;
    job.wait();
    let task_id = job.id;
    let detail = tasker
        .get_task_detail(task_id)
        .map_err(|_| ERR_RECOGNITION_FAILED.to_string())?
        .and_then(|td| {
            td.nodes
                .into_iter()
                .flatten()
                .find_map(|node| {
                    node.recognition.or_else(|| {
                        if node.reco_id > 0 {
                            tasker.get_recognition_detail(node.reco_id).ok().flatten()
                        } else {
                            None
                        }
                    })
                })
                .or_else(|| {
                    td.node_id_list.into_iter().find_map(|nid| {
                        let node = tasker.get_node_detail(nid).ok().flatten()?;
                        node.recognition.or_else(|| {
                            if node.reco_id > 0 {
                                tasker.get_recognition_detail(node.reco_id).ok().flatten()
                            } else {
                                None
                            }
                        })
                    })
                })
        });

    Ok(detail
        .as_ref()
        .map(|d| parse_ocr_boxes(&d.detail))
        .unwrap_or_default())
}

pub async fn aggregator_capture_shop_item_impl(
    state: &Arc<ObsycState>,
) -> Result<ShopOcrCaptureResult, String> {
    let state = state.clone();
    tokio::task::spawn_blocking(move || {
        state.library.ensure_loaded().map_err(|_| ERR_OBSYC_UNAVAILABLE.to_string())?;
        let image = match capture_via_existing_instance(&state) {
            Some(img) if img.width() > 0 && img.height() > 0 => img,
            _ => capture_via_win32_window()?,
        };
        let width = image.width();
        let height = image.height();
        if width <= 0 || height <= 0 {
            return Err(ERR_CAPTURE_FAILED.to_string());
        }

        let tasker = ensure_ocr_tasker(&state)?;

        // 1. Check whether the Glenn's Goods dialog yellow-bordered card is active.
        if let Some(raw) = image.raw_data() {
            if let Some((bx, by, bw, bh)) =
                detect_yellow_selection_box(raw, width, height, image.channels())
            {
                let card_boxes = run_ocr_on_roi(&tasker, &image, [bx, by, bw, bh])?;
                if let Some(item_name) = extract_selected_card_item_name(&card_boxes) {
                    let raw_texts = card_boxes.iter().map(|b| b.text.clone()).collect();
                    return Ok(ShopOcrCaptureResult {
                        item_name: Some(item_name),
                        raw_texts,
                    });
                }
            }
        }

        // 2. Fallback to the in-world stand interaction overlay ("购买 / 试穿 / 查看详情").
        let roi_x = ((width as f64) * 0.48).round() as i32;
        let roi_y = ((height as f64) * 0.25).round() as i32;
        let roi_w = (width - roi_x).max(1);
        let roi_h = ((height as f64) * 0.62)
            .round()
            .min((height - roi_y) as f64) as i32;

        let boxes = run_ocr_on_roi(&tasker, &image, [roi_x, roi_y, roi_w, roi_h.max(1)])?;
        let raw_texts = boxes.iter().map(|b| b.text.clone()).collect();
        let item_name = extract_shop_item_name(&boxes);
        Ok(ShopOcrCaptureResult {
            item_name,
            raw_texts,
        })
    })
    .await
    .map_err(|_| ERR_RECOGNITION_FAILED.to_string())?
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_item_name_directly_above_buy_button() {
        let boxes = vec![
            OcrBox {
                text: "优雅紫色连衣裙".into(),
                x: 865,
                y: 382,
                w: 150,
                h: 26,
            },
            OcrBox {
                text: "F".into(),
                x: 830,
                y: 438,
                w: 16,
                h: 20,
            },
            OcrBox {
                text: "购买".into(),
                x: 882,
                y: 434,
                w: 48,
                h: 26,
            },
            OcrBox {
                text: "1,100".into(),
                x: 985,
                y: 434,
                w: 62,
                h: 26,
            },
            OcrBox {
                text: "试穿".into(),
                x: 882,
                y: 492,
                w: 48,
                h: 26,
            },
            OcrBox {
                text: "查看服装详情".into(),
                x: 882,
                y: 548,
                w: 132,
                h: 26,
            },
        ];
        assert_eq!(
            extract_shop_item_name(&boxes).as_deref(),
            Some("优雅紫色连衣裙")
        );
    }

    #[test]
    fn joins_split_ocr_segments_on_same_line() {
        let boxes = vec![
            OcrBox {
                text: "浅蓝色".into(),
                x: 860,
                y: 380,
                w: 60,
                h: 24,
            },
            OcrBox {
                text: "运动短上衣".into(),
                x: 924,
                y: 382,
                w: 105,
                h: 24,
            },
            OcrBox {
                text: "购买".into(),
                x: 880,
                y: 435,
                w: 48,
                h: 26,
            },
        ];
        assert_eq!(
            extract_shop_item_name(&boxes).as_deref(),
            Some("浅蓝色运动短上衣")
        );
    }

    #[test]
    fn ignores_ui_noise_when_no_item_visible() {
        let boxes = vec![
            OcrBox {
                text: "Tab".into(),
                x: 1180,
                y: 590,
                w: 40,
                h: 20,
            },
            OcrBox {
                text: "背包".into(),
                x: 1200,
                y: 60,
                w: 40,
                h: 22,
            },
            OcrBox {
                text: "1,100".into(),
                x: 985,
                y: 434,
                w: 62,
                h: 26,
            },
        ];
        assert_eq!(extract_shop_item_name(&boxes), None);
    }

    #[test]
    fn detects_yellow_selection_box_and_extracts_card_item_name() {
        let w = 1000i32;
        let h = 600i32;
        let mut bgr = vec![120u8; (w * h * 3) as usize];
        let set_yellow = |buf: &mut [u8], x: i32, y: i32| {
            let idx = ((y * w + x) * 3) as usize;
            buf[idx] = 60;
            buf[idx + 1] = 200;
            buf[idx + 2] = 245;
        };
        for x in 460..=590 {
            for dy in 0..3 {
                set_yellow(&mut bgr, x, 100 + dy);
                set_yellow(&mut bgr, x, 248 + dy);
            }
        }
        for y in 100..=250 {
            for dx in 0..3 {
                set_yellow(&mut bgr, 460 + dx, y);
                set_yellow(&mut bgr, 588 + dx, y);
            }
        }
        for y in 400..415 {
            for x in 700..715 {
                set_yellow(&mut bgr, x, y);
            }
        }

        let detected = detect_yellow_selection_box(&bgr, w, h, 3);
        assert_eq!(detected, Some((460, 100, 131, 151)));

        let card_boxes = vec![
            OcrBox {
                text: "黑色条纹连裤袜".into(),
                x: 472,
                y: 205,
                w: 108,
                h: 18,
            },
            OcrBox {
                text: "200".into(),
                x: 515,
                y: 228,
                w: 36,
                h: 16,
            },
        ];
        assert_eq!(
            extract_selected_card_item_name(&card_boxes).as_deref(),
            Some("黑色条纹连裤袜")
        );

        let single_char_card = vec![
            OcrBox {
                text: "奶".into(),
                x: 520,
                y: 205,
                w: 18,
                h: 18,
            },
            OcrBox {
                text: "10".into(),
                x: 515,
                y: 228,
                w: 24,
                h: 16,
            },
        ];
        assert_eq!(
            extract_selected_card_item_name(&single_char_card).as_deref(),
            Some("奶")
        );
    }

    #[test]
    fn has_ocr_model_dir_rejects_empty_resource_dir() {
        let base =
            std::env::temp_dir().join(format!("obsyc-shop-ocr-res-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        assert!(!has_ocr_model_dir(&base));

        std::fs::create_dir_all(base.join("model").join("ocr")).unwrap();
        assert!(has_ocr_model_dir(&base));
        let _ = std::fs::remove_dir_all(&base);
    }
}

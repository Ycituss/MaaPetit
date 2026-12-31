"""WASD 平移的平面 M 图采集与行式拼接。

严格还原 BetterPetitPlanet `MapScannerPipeline` / `MapScannerService` / `MapUiInspector`：
1. 校验并开启右上角「区域负荷显示」开关（等待 500ms 复核），点击 `+` 放大至最大倍率（8 次，间隔 180ms + 250ms 稳定）；
2. 按游戏窗口实际分辨率选择 BPP 预设脉宽：2K（>=2200×1300）用 55ms/50ms/400ms，1080p 及以下用 160ms/140ms/420ms；
3. 先 `S` 归位南边界、再 `A` 归位西边界（每步 500ms + 稳定等待，连续 2 次停滞确认边界，最多 14 步）；
4. 从左下角开始蛇形采集（偶数行 `D`、奇数行 `A`，行尾 `W` 上移一行），同样以连续 2 次停滞确认边缘；
5. 调用 `stitch_serpentine_rows` 执行透视矫正 + 9 补丁配准 + IRLS 全局平差 + DP 接缝合成。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from obsyc.agent.game_view import desquash_frame, horizontal_scale_of, hud_roi, hud_x
from obsyc.agent.img_types import Frame
from obsyc.agent.navigation.bundle_stitcher import stitch_serpentine_rows

_PAN_KEY = {"left": "left", "right": "right", "up": "forward", "down": "backward"}
LAST_STITCH_ERROR: list[str] = [""]

# 与 BPP `MapUiConfig` 完全一致的归一化 UI 坐标
_REGION_TOGGLE_ROI = (0.865, 0.032, 0.922, 0.080)
_REGION_TOGGLE_CLICK = (0.892, 0.056)
_REGION_YELLOW_THRESHOLD = 0.22
_ZOOM_PLUS_CLICK = (0.036, 0.312)
# 左侧 0..0.065 为缩放条故裁 0.08；右侧扩至 0.96 保留第 13 列东区块；
# 顶部扩至 0.096（避开右上 0..0.095 关闭按钮区）、底部扩至 0.792（友邻头像顶沿上方），完整覆盖南相机物理止点处的南端第 12 排区块（机场码头南端与南浅滩），
# 同时通过 `_MAP_TAB_BAR_ROI` 精确剔除左下角「友邻/设施/房屋」固定页签条，由同行右侧重叠瓦片无缝补齐地图纹理。
_SAFE_CROP = (0.08, 0.096, 0.96, 0.792)
_MAP_TAB_BAR_ROI = (0.042, 0.684, 0.384, 0.796)
_STALL_SAFE_Y_MAX_NORM = 0.680

# 与 BPP `MapScannerOptions` / `MapScannerService` 一致的默认参数
_CORNER_SEEK_HOLD_SEC = 0.50
_CORNER_SEEK_MAX_STEPS = 14
_STALL_MAD_THRESHOLD = 2.0
_STALL_CONFIRM_STEPS = 2
_PHASE_RESPONSE_MIN = 0.55


def _capture(runtime: Any) -> Frame | None:
    frame = runtime.capture() if callable(getattr(runtime, "capture", None)) else None
    return frame if isinstance(frame, np.ndarray) and frame.size else None


def _sleep(runtime: Any, seconds: float) -> None:
    fn = getattr(runtime, "sleep", None)
    if callable(fn) and seconds > 0:
        fn(float(seconds))


def _log(runtime: Any, msg: str) -> None:
    fn = getattr(runtime, "log", None)
    if callable(fn):
        fn(msg)


def _to_pixel_rect(width: int, height: int, roi: tuple[float, float, float, float]) -> tuple[int, int, int, int]:
    """对齐 BPP `MapUiInspector.ToPixelRect`：四舍五入并裁剪到合法边界。"""
    x1 = max(0, min(max(0, width - 1), int(round(roi[0] * width))))
    y1 = max(0, min(max(0, height - 1), int(round(roi[1] * height))))
    x2 = max(x1 + 1, min(width, int(round(roi[2] * width))))
    y2 = max(y1 + 1, min(height, int(round(roi[3] * height))))
    return (x1, y1, x2, y2)


def _crop_rect(w: int, h: int, horizontal_scale: float = 1.0) -> tuple[int, int, int, int]:
    """安全裁剪矩形；21:9 下输入为自然比例帧（宽 = 1280/hs），左右边分别贴左右屏边。"""
    if horizontal_scale >= 0.999:
        return _to_pixel_rect(w, h, _SAFE_CROP)
    cx1, cy1, cx2, cy2 = _SAFE_CROP
    x1 = int(round(cx1 * 1280))
    x2 = max(x1 + 1, w - int(round((1.0 - cx2) * 1280)))
    y1 = int(round(cy1 * h))
    y2 = int(round(cy2 * h))
    return (x1, y1, x2, y2)


def _crop(frame: Frame, horizontal_scale: float = 1.0) -> Frame:
    if horizontal_scale < 0.999:
        frame = desquash_frame(frame, horizontal_scale)
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = _crop_rect(w, h, horizontal_scale)
    return frame[y1:y2, x1:x2].copy()


def should_build_crop_valid_mask(tile_h: int) -> bool:
    """扩展南界的瓦片（>=440px 高）才含左下角页签条；21:9 去压缩后瓦片更宽，不能用宽高比判定。"""
    return int(tile_h) >= 440


def _build_crop_valid_mask(tile_w: int, tile_h: int, horizontal_scale: float = 1.0) -> Frame | None:
    """生成单张裁剪瓦片内的 HUD 排除掩膜（255=纯净地图，0=左下角固定页签条）。"""
    if tile_w <= 0 or tile_h <= 0:
        return None
    if horizontal_scale < 0.999:
        nat_w = int(round(1280 / max(0.4, float(horizontal_scale))))
        cx1, cy1, cx2, cy2 = _crop_rect(nat_w, 720, horizontal_scale)
        tx1 = int(round(_MAP_TAB_BAR_ROI[0] * 1280))
        tx2 = int(round(_MAP_TAB_BAR_ROI[2] * 1280))
        ty1 = int(round(_MAP_TAB_BAR_ROI[1] * 720))
        ty2 = int(round(_MAP_TAB_BAR_ROI[3] * 720))
    else:
        cx1, cy1, cx2, cy2 = _SAFE_CROP
        tx1, ty1, tx2, ty2 = _MAP_TAB_BAR_ROI
        cx1, cy1, cx2, cy2 = cx1 * 1280, cy1 * 720, cx2 * 1280, cy2 * 720
        tx1, ty1, tx2, ty2 = tx1 * 1280, ty1 * 720, tx2 * 1280, ty2 * 720
    cw_px = max(1e-6, cx2 - cx1)
    ch_px = max(1e-6, cy2 - cy1)
    ix1 = int(np.floor(max(0.0, (tx1 - cx1) / cw_px) * tile_w))
    ix2 = int(np.ceil(min(1.0, (tx2 - cx1) / cw_px) * tile_w))
    iy1 = int(np.floor(max(0.0, (ty1 - cy1) / ch_px) * tile_h))
    iy2 = int(np.ceil(min(1.0, (ty2 - cy1) / ch_px) * tile_h))
    if ix2 <= ix1 or iy2 <= iy1:
        return None
    mask = np.full((tile_h, tile_w), 255, dtype=np.uint8)
    mask[max(0, iy1) : min(tile_h, iy2), max(0, ix1) : min(tile_w, ix2)] = 0
    return mask


def _unchanged(a: Frame | None, b: Frame | None, thresh: float = _STALL_MAD_THRESHOLD) -> bool:
    """两帧是否停滞（严格对齐 BPP `MapUiInspector.IsStalled`，仅评估上方无固定页签的纯净地图带）。"""
    if a is None or b is None or a.shape != b.shape or a.size == 0:
        return False
    _, cy1, _, cy2 = _SAFE_CROP
    clean_ratio = min(1.0, max(0.35, (_STALL_SAFE_Y_MAX_NORM - cy1) / max(1e-6, cy2 - cy1)))
    clean_h = max(16, int(round(a.shape[0] * clean_ratio)))
    a_sub = a[:clean_h, :]
    b_sub = b[:clean_h, :]
    sw, sh = max(1, a_sub.shape[1] // 8), max(1, a_sub.shape[0] // 8)
    small_a = cv2.resize(a_sub, (sw, sh), interpolation=cv2.INTER_AREA)
    small_b = cv2.resize(b_sub, (sw, sh), interpolation=cv2.INTER_AREA)
    delta = cv2.absdiff(small_a, small_b)
    if float(delta.mean()) > thresh + 1.0:
        return False
    return float(np.percentile(delta, 75.0)) <= thresh


def _click_norm_on_size(runtime: Any, w: int, h: int, x: float, y: float, *, post_delay: float = 0.18) -> bool:
    click = getattr(runtime, "click", None)
    if not callable(click):
        return False
    hs = horizontal_scale_of(runtime)
    rx = int(round(x * 1280))
    if hs < 0.999:
        # 右上开关/左侧缩放条均为贴边 HUD，按屏幕边缘锚点映射后再换算到帧像素。
        rx = hud_x(rx, hs)
        px = int(round(rx * w / 1280.0))
    else:
        px = int(round(x * w))
    return bool(click(px, int(round(y * h)), post_delay=float(post_delay)))


def _region_grid_on(frame: Frame, horizontal_scale: float = 1.0) -> bool:
    h, w = frame.shape[:2]
    if horizontal_scale >= 0.999:
        x1, y1, x2, y2 = _to_pixel_rect(w, h, _REGION_TOGGLE_ROI)
    else:
        ref_roi = (
            int(round(_REGION_TOGGLE_ROI[0] * 1280)), int(round(_REGION_TOGGLE_ROI[1] * 720)),
            max(1, int(round((_REGION_TOGGLE_ROI[2] - _REGION_TOGGLE_ROI[0]) * 1280))),
            max(1, int(round((_REGION_TOGGLE_ROI[3] - _REGION_TOGGLE_ROI[1]) * 720))),
        )
        rx, ry, rw, rh = hud_roi(ref_roi, horizontal_scale)
        x1 = max(0, min(w - 1, int(round(rx * w / 1280.0))))
        y1 = max(0, min(h - 1, int(round(ry * h / 720.0))))
        x2 = max(x1 + 1, min(w, int(round((rx + rw) * w / 1280.0))))
        y2 = max(y1 + 1, min(h, int(round((ry + rh) * h / 720.0))))
    roi = frame[y1:y2, x1:x2]
    if roi.size == 0:
        return False
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array((15, 100, 150), dtype=np.uint8), np.array((35, 255, 255), dtype=np.uint8))
    return cv2.countNonZero(mask) / float(mask.size) >= _REGION_YELLOW_THRESHOLD


def _raw_device_resolution(runtime: Any, frame: Frame) -> tuple[int, int]:
    """读取未经截帧缩放的设备原始分辨率，失败时退回视口/识别帧尺寸。"""
    controller = getattr(runtime, "controller", None)
    try:
        size = getattr(controller, "resolution", None)
        if callable(size):
            size = size()
        if size is not None and len(size) == 2:
            width, height = int(size[0]), int(size[1])
            if width > 0 and height > 0:
                return width, height
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
        pass
    viewport = getattr(runtime, "frame_viewport", None)
    size = getattr(viewport, "frame_size", None)
    if size is not None:
        try:
            width, height = int(size[0]), int(size[1])
            if width > 0 and height > 0:
                return width, height
        except (TypeError, ValueError):
            pass
    h, w = frame.shape[:2]
    return int(w), int(h)


def _detect_scan_timing(runtime: Any, frame: Frame) -> tuple[float, float, float, str]:
    """按 BPP `MapScannerOptions` 还原按原始设备分辨率区分的标准步进参数。

    Obsyc 截帧统一归一化到 1280×720，不能按 `frame.shape` 判断屏幕分辨率——
    旧逻辑按帧尺寸判断时，2K 屏幕也会误切到 1080p 的 160ms/140ms；但直接把所有屏幕
    固定成 2K 的 55ms/50ms 又会让 1080p 屏幕单步位移只有预设的约三分之一，一行 26 列
    仍到不了地图右边缘。这里改读控制器 `resolution`（未经缩放的设备原始分辨率）：
    2K（>=2200×1300）用 55ms/50ms/400ms，1080p 及以下用 160ms/140ms/420ms。
    """
    width, height = _raw_device_resolution(runtime, frame)
    if width >= 2200 and height >= 1300:
        return (0.055, 0.050, 0.40, f"BPP标准(2K {width}×{height})")
    return (0.160, 0.140, 0.42, f"BPP标准(1080p及以下 {width}×{height})")


def _prepare_map_frame(runtime: Any, *, zoom_clicks: int = 8) -> Frame | None:
    """对齐 BPP `EnsureMapAndGridOpenAsync`：开启区域负荷显示并点击放大至最大倍率。"""
    frame = _capture(runtime)
    if frame is None:
        return None
    h, w = frame.shape[:2]
    hs = horizontal_scale_of(runtime)
    if not _region_grid_on(frame, hs):
        _click_norm_on_size(runtime, w, h, *_REGION_TOGGLE_CLICK, post_delay=0.50)
        frame = _capture(runtime)
        if frame is None or not _region_grid_on(frame, hs):
            _log(runtime, "平面扫描中止：未能开启右上角「区域负荷显示」开关。")
            return None
        h, w = frame.shape[:2]
    clicks = max(0, int(zoom_clicks))
    if clicks > 0:
        for _ in range(clicks):
            _click_norm_on_size(runtime, w, h, *_ZOOM_PLUS_CLICK, post_delay=0.18)
        _sleep(runtime, 0.25)
        frame = _capture(runtime)
    return frame


def prepare_map(runtime: Any, *, zoom_clicks: int = 8) -> bool:
    """确认区域加载网格开启并放大到最大倍率。"""
    return _prepare_map_frame(runtime, zoom_clicks=zoom_clicks) is not None


def _hold(runtime: Any, key: str, seconds: float, settle: float) -> Frame | None:
    hold = getattr(runtime, "hold_key", None)
    if not callable(hold):
        return None
    hold(_PAN_KEY[key], float(seconds))
    _sleep(runtime, float(settle))
    return _capture(runtime)


def _seek(
    runtime: Any,
    key: str,
    start_frame: Frame | None = None,
    *,
    max_steps: int = _CORNER_SEEK_MAX_STEPS,
    hold_sec: float = _CORNER_SEEK_HOLD_SEC,
    settle: float = 0.40,
    stall_confirm: int = _STALL_CONFIRM_STEPS,
) -> Frame | None:
    """对齐 BPP `SeekAxisBoundaryAsync`：持续按方向键直至连续 `stall_confirm` 次停滞确认边界。"""
    curr_frame = start_frame if start_frame is not None else _capture(runtime)
    if curr_frame is None:
        return None
    hs = horizontal_scale_of(runtime)
    prev_crop = _crop(curr_frame, hs)
    stalls = 0
    for _ in range(max(1, int(max_steps))):
        next_frame = _hold(runtime, key, hold_sec, settle)
        if next_frame is None:
            return None
        next_crop = _crop(next_frame, hs)
        stalled = _unchanged(prev_crop, next_crop)
        curr_frame = next_frame
        prev_crop = next_crop
        if stalled:
            stalls += 1
            if stalls >= max(1, int(stall_confirm)):
                return curr_frame
        else:
            stalls = 0
    return None


def _advance(
    runtime: Any,
    key: str,
    hold_sec: float,
    settle: float,
    previous_crop: Frame,
    *,
    stall_confirm: int = _STALL_CONFIRM_STEPS,
) -> Frame | None:
    """对齐 BPP `AdvanceAsync`：固定脉宽步进并与步前基准对比，连续停滞则判定到达边界。"""
    hs = horizontal_scale_of(runtime)
    for _ in range(max(1, int(stall_confirm))):
        next_frame = _hold(runtime, key, hold_sec, settle)
        if next_frame is None:
            return None
        tile = _crop(next_frame, hs)
        if not _unchanged(previous_crop, tile):
            return tile
    return None


def capture_wasd(
    runtime: Any,
    *,
    max_rows: int = 24,
    max_cols: int = 26,
    hold_x: float | None = None,
    hold_y: float | None = None,
    settle: float | None = None,
) -> list[list[Frame]]:
    """按住 S→A 归位左下角，再按 D/A/W 蛇形采集全岛瓦片（对齐 BPP `RunLiveScanAsync`）。"""
    prepared = _prepare_map_frame(runtime)
    if prepared is None:
        return []

    auto_hx, auto_hy, auto_settle, preset = _detect_scan_timing(runtime, prepared)
    hx = auto_hx if hold_x is None else float(hold_x)
    hy = auto_hy if hold_y is None else float(hold_y)
    st = auto_settle if settle is None else float(settle)
    _log(
        runtime,
        f"平面扫描：已开启区域网格并放大到最大（{preset} 步进 H={hx * 1000:.0f}ms / V={hy * 1000:.0f}ms），开始归位左下角 (S→A)。",
    )

    bottom = _seek(runtime, "down", prepared, settle=st)
    if bottom is None:
        _log(runtime, "平面扫描中止：向下归位未能确认南边界（避免漏掉下方地图）。")
        return []
    corner = _seek(runtime, "left", bottom, settle=st)
    if corner is None:
        _log(runtime, "平面扫描中止：向左归位未能确认西边界。")
        return []
    _log(runtime, "平面扫描：已确认左下角锚点，开始蛇形采集。")

    hs = horizontal_scale_of(runtime)
    current = _crop(corner, hs)
    rows: list[list[Frame]] = []
    reached_top = False

    for r in range(max(1, int(max_rows))):
        row = [current]
        key = "right" if r % 2 == 0 else "left"
        hit_side = False
        for _ in range(max(1, int(max_cols)) - 1):
            nxt = _advance(runtime, key, hx, st, current)
            if nxt is None:
                hit_side = True
                break
            current = nxt
            row.append(current)
        rows.append(row)
        _log(runtime, f"平面扫描：第 {r + 1} 行完成，{len(row)} 张（累计 {sum(len(x) for x in rows)} 张）。")
        if not hit_side:
            _log(runtime, f"平面扫描中止：第 {r + 1} 行达到最大列数上限（{max_cols}）仍未确认边缘。")
            return []

        up_tile = _advance(runtime, "up", hy, st, current)
        if up_tile is None:
            reached_top = True
            _log(runtime, f"平面扫描：已到地图顶部边界（共 {len(rows)} 行 / {sum(len(x) for x in rows)} 张）。")
            break
        current = up_tile

    if not reached_top:
        _log(runtime, f"平面扫描中止：达到最大行数上限（{max_rows}）仍未确认顶部边界。")
        return []
    return rows


def dump_scan_tiles(rows: Sequence[Sequence[Frame]], root: Path | str, tag: str = "last_scan") -> str:
    """按 BPP 兼容命名（`tile_XXX_rYY_cZZ.png`）落盘原始瓦片，便于离线复现或跨工具校验。"""
    out = Path(root) / tag
    try:
        out.mkdir(parents=True, exist_ok=True)
    except OSError:
        return ""
    saved = 0
    idx = 0
    for r, row in enumerate(rows):
        for c, im in enumerate(row):
            path = out / f"tile_{idx:03d}_r{r:02d}_c{c:02d}.png"
            idx += 1
            ok, buf = cv2.imencode(".png", im)
            if not ok:
                continue
            try:
                path.write_bytes(buf.tobytes())
                saved += 1
            except OSError:
                continue
    return str(out) if saved else ""


def stitch_wasd(rows: Sequence[Sequence[Frame]], pano_cache: Any, runtime: Any = None) -> bool:
    """走 BPP `StitchSerpentineRows` 全链路拼接：透视矫正 + 全局平差 + DP 接缝合成。"""
    if not rows or not rows[0]:
        return False
    total = sum(len(r) for r in rows)
    dump_root = getattr(pano_cache, "cache_dir", None)
    if dump_root is not None:
        dumped = dump_scan_tiles(rows, Path(str(dump_root)).parent, "_last_scan")
        if dumped:
            _log(runtime, f"原始瓦片已保存：{dumped}（{total} 张）")

    _log(runtime, f"平面拼接开始：{len(rows)} 行 / {total} 张，执行透视矫正 + 全局平差 + DP 接缝合成…")
    th0, tw0 = rows[0][0].shape[:2]
    hs = horizontal_scale_of(runtime) if runtime is not None else 1.0
    # 兼容旧版 404px 高裁剪瓦片（y2=0.68 无页签遮挡）：按绝对高度判定，
    # 21:9 去压缩后瓦片约 1567×501（宽高比 0.32），旧比例门槛会永远为 False。
    tile_vm = _build_crop_valid_mask(tw0, th0, hs) if should_build_crop_valid_mask(th0) else None
    try:
        pano, valid_mask, summary = stitch_serpentine_rows(
            rows, phase_response_min=_PHASE_RESPONSE_MIN, tile_valid_mask=tile_vm,
        )
    except (ValueError, cv2.error) as exc:
        LAST_STITCH_ERROR[0] = f"{type(exc).__name__}: {exc}"
        _log(runtime, f"平面拼接失败：{LAST_STITCH_ERROR[0]}")
        return False

    meta = {
        "version": 1,
        "scale": 1.0,
        "stitch_mode": "flat_wasd_rows",
        "already_cropped_valid": True,
        "tile_count": int(summary["tile_count"]),
        "raw_tile_count": int(summary["raw_tile_count"]),
        "tile_w": int(summary["tile_w"]),
        "tile_h": int(summary["tile_h"]),
        "canvas_w": int(pano.shape[1]),
        "canvas_h": int(pano.shape[0]),
        "east_x": float(pano.shape[1]),
        "west_x": 0.0,
        "south_y": float(pano.shape[0]),
        "north_y": 0.0,
        "stitch": summary,
        "flat_wasd": {
            "nominal_dx": float(summary["global_dx"]),
            "rows": float(len(summary["row_ids"])),
        },
    }
    # 必须落盘参考视口，否则 21:9 下已扩宽到 1560 的 viewport_roi 会在重载时被二次扩宽。
    ref_roi = getattr(pano_cache, "_ref_viewport_roi", None)
    if not (isinstance(ref_roi, (list, tuple)) and len(ref_roi) == 4):
        ref_roi = getattr(getattr(pano_cache, "config", None), "viewport_roi", None)
    if isinstance(ref_roi, (list, tuple)) and len(ref_roi) == 4:
        meta["viewport_roi_ref"] = [int(v) for v in ref_roi]
    if hs < 0.999:
        meta["capture_horizontal_scale"] = round(hs, 4)
    if valid_mask is not None:
        meta["valid_mask_shape"] = [int(valid_mask.shape[0]), int(valid_mask.shape[1])]
    pano_cache._set_pano_images(pano)
    pano_cache.valid_mask = valid_mask
    pano_cache.meta = meta
    pano_cache.last_raw_tiles = [im for row in rows for im in row]
    _log(
        runtime,
        f"平面拼接完成：{summary['tile_count']} 张 → {pano.shape[1]}×{pano.shape[0]}，"
        f"残差 {summary['median_residual_px']:.2f} px，列距 {summary['global_dx']:.1f} / 行距 {summary['global_dy']:.1f} px，"
        f"水平分 {summary['horizontal_score_p50']:.2f} / 垂直分 {summary['vertical_score_p50']:.2f}。",
    )
    return True


__all__ = ["capture_wasd", "dump_scan_tiles", "prepare_map", "should_build_crop_valid_mask", "stitch_wasd"]


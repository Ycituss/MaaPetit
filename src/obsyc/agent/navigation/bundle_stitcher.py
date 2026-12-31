"""蛇形地图拼接：消失点透视矫正 + 9 补丁模板匹配 + 加权最小二乘全局平差。

严格还原 BetterPetitPlanet `MapBundleStitcher`（`StitchSerpentineRows` 全链路）：
1. `estimate_grid_projection` + `rectify_tiles`：从绿色 16×16 网格竖线拟合消失点并做逆透视映射；
2. `extract_features` + `match_overlap`：高频特征图上 2× 金字塔粗配准 → 1× 精配准（9 补丁纹理加权投票 + 抛物线亚像素）；
3. `infer_camera_increment`：反推单步相机增量并精化低分水平边；
4. 剔除北侧纯海/窄海边拖尾行；
5. 按 `row_x` 几何最近邻建立跨行对 → 中位一致带定行间 `dy` → 添加 `turn` / `boundary` / `cross-row` 边；
6. `solve_positions`：5 轮 IRLS 加权最小二乘平差 → 剔除 `residual > 7.0` 的异常 `cross-row` 边并重解；
7. 校验验证边连通图覆盖全部有效瓦片；
8. `composite_rows` + `largest_valid_rect`：视口明暗校正 + DP 接缝合成 + 几何有效掩膜最大内接矩形裁剪。

坐标约定：所有 `dx/dy` 均为「后一块相对前一块」的像素位移，`+x` 向右，`+y` 向下。
"""
from __future__ import annotations

from typing import Sequence, TypedDict, overload

import cv2
import numpy as np

from obsyc.agent.img_types import Frame, MaskBool
from .seam_compositor import composite_rows, median

MIN_SCORE_CAP = 0.48
VERTICAL_MIN_SCORE = 0.31
VERTICAL_DY_TOLERANCE = 9.0
VERTICAL_DY_MAX = -2.0
REFINE_SCORE = 0.76
RESIDUAL_REJECT = 7.0
INCREMENT_MIN_SAMPLES = 24


def _fit_line(pts: Sequence[tuple[float, float]], keep: MaskBool) -> tuple[float, float]:
    xs = np.asarray([p[0] for p in pts], dtype=np.float64)[keep]
    ys = np.asarray([p[1] for p in pts], dtype=np.float64)[keep]
    if xs.size == 0:
        return (0.0, 0.0)
    sx = float(xs.sum())
    sy = float(ys.sum())
    sxx = float(xs @ xs)
    sxy = float(xs @ ys)
    n = float(xs.size)
    denom = n * sxx - sx * sx
    if abs(denom) < 1e-12:
        return (0.0, sy / n)
    slope = (n * sxy - sx * sy) / denom
    intercept = (sy - slope * sx) / n
    return (float(slope), float(intercept))


def _green_line_mask(image: Frame, diff_thresh: float, gb: float, gr: float) -> Frame:
    """绿色网格线掩膜：`G + 0.45R - 1.45B` 去低频后仍明显偏绿。"""
    img = image.astype(np.float32)
    b, g, r = img[:, :, 0], img[:, :, 1], img[:, :, 2]
    green = g + 0.45 * r - 1.45 * b
    blurred = cv2.GaussianBlur(green, (0, 0), 9.0)
    mask = ((green - blurred) > diff_thresh) & (g > b + gb) & (g > r + gr)
    return (mask.astype(np.uint8)) * 255


def estimate_grid_projection(
    tiles: Sequence[Frame],
    tile_valid_mask: Frame | None = None,
) -> tuple[float, float]:
    """用 HoughLinesP 检测纵向网格线，三轮 IRLS 拟合消失点斜率，返回 `(cx, k)`。"""
    h, w = tiles[0].shape[:2]
    cy = (h - 1) / 2.0
    lines: list[tuple[float, float]] = []
    use_vm = tile_valid_mask if (tile_valid_mask is not None and tile_valid_mask.shape[:2] == (h, w)) else None

    for image in list(tiles)[: min(8, len(tiles))]:
        mask = _green_line_mask(image, 12.0, 10.0, 9.0)
        if use_vm is not None:
            mask = np.where(use_vm > 0, mask, np.uint8(0))
        # 必须显式传关键字参数：OpenCV-Python 第 5 位置参数是 lines，误传会把 maxLineGap 置 0。
        found = cv2.HoughLinesP(
            mask,
            1.0,
            np.pi / 1800.0,
            50,
            minLineLength=h * 0.46,
            maxLineGap=h * 0.09,
        )
        if found is None:
            continue
        for seg in found[:, 0]:
            x1, y1, x2, y2 = (float(v) for v in seg)
            dy = y2 - y1
            if abs(dy) < h * 0.46:
                continue
            slope = (x2 - x1) / dy
            if abs(slope) < 0.18:
                mid_x = (x1 + x2) * 0.5 - slope * ((y1 + y2) * 0.5 - cy)
                lines.append((mid_x, slope))

    if len(lines) < 6:
        return ((w - 1) / 2.0, 0.0)
    min_x = min(p[0] for p in lines)
    max_x = max(p[0] for p in lines)
    if max_x - min_x < w * 0.36:
        return ((w - 1) / 2.0, 0.0)

    keep = np.ones(len(lines), dtype=bool)
    slope = intercept = 0.0
    for limit in (0.015, 0.007, 0.005):
        slope, intercept = _fit_line(lines, keep)
        kept = 0
        k_min_x, k_max_x = np.inf, -np.inf
        new_keep = np.zeros(len(lines), dtype=bool)
        for i, (mid_x, s) in enumerate(lines):
            if abs(s - (slope * mid_x + intercept)) < limit:
                new_keep[i] = True
                kept += 1
                if mid_x < k_min_x:
                    k_min_x = mid_x
                if mid_x > k_max_x:
                    k_max_x = mid_x
        keep = new_keep
        if kept < 6 or (k_max_x - k_min_x) < w * 0.36:
            return ((w - 1) / 2.0, 0.0)

    if slope <= 0 or not (0.025 < slope * h < 0.15) or abs(-intercept / slope - w / 2.0) > w * 0.12:
        return ((w - 1) / 2.0, 0.0)
    return (-intercept / slope, slope)


@overload
def rectify_tiles(tiles: Sequence[Frame], tile_valid_mask: None = None) -> tuple[list[Frame], float]: ...


@overload
def rectify_tiles(tiles: Sequence[Frame], tile_valid_mask: Frame) -> tuple[list[Frame], float, Frame | None]: ...


def rectify_tiles(
    tiles: Sequence[Frame],
    tile_valid_mask: Frame | None = None,
) -> tuple[list[Frame], float] | tuple[list[Frame], float, Frame | None]:
    """对所有瓦片做统一消失点逆映射，消除上窄下宽的透视收缩。"""
    h, w = tiles[0].shape[:2]
    use_vm = tile_valid_mask if (tile_valid_mask is not None and tile_valid_mask.shape[:2] == (h, w)) else None
    cx, k = estimate_grid_projection(tiles, tile_valid_mask=use_vm)
    if k == 0.0:
        if tile_valid_mask is not None:
            return [t.copy() for t in tiles], 0.0, (None if use_vm is None else use_vm.copy())
        return [t.copy() for t in tiles], 0.0

    cy = (h - 1) / 2.0
    margin_x = int(np.ceil(max(cx, w - cx) * k * cy)) + 2
    margin_y = int(np.ceil(cy * cy * k)) + 2
    out_w = ((w - 2 * margin_x) // 2) * 2
    out_h = ((h - 2 * margin_y) // 2) * 2
    if out_w <= 8 or out_h <= 8:
        if tile_valid_mask is not None:
            return [t.copy() for t in tiles], 0.0, (None if use_vm is None else use_vm.copy())
        return [t.copy() for t in tiles], 0.0

    yy = (np.arange(out_h, dtype=np.float64) + margin_y)[:, None]
    xx = (np.arange(out_w, dtype=np.float64) + margin_x)[None, :]
    inv_scale = 1.0 / (1.0 - k * (yy - cy))
    map_x = (cx + (xx - cx) * inv_scale).astype(np.float32)
    map_y = np.ascontiguousarray(np.broadcast_to((cy + (yy - cy) * inv_scale).astype(np.float32), (out_h, out_w)))

    out = [cv2.remap(t, map_x, map_y, interpolation=cv2.INTER_CUBIC) for t in tiles]
    if tile_valid_mask is not None:
        out_vm = (
            cv2.remap(use_vm, map_x, map_y, interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
            if use_vm is not None else None
        )
        return out, k, out_vm
    return out, k


def extract_features(image: Frame) -> Frame:
    """`0.6G + 0.6R - 0.2B` 减去 σ=11 高斯模糊，提取光照无关高频特征。"""
    img = image.astype(np.float32)
    signal = 0.60 * img[:, :, 1] + 0.60 * img[:, :, 2] - 0.20 * img[:, :, 0]
    return signal - cv2.GaussianBlur(signal, (0, 0), 11.0)


def _unique_linspace(start: int, stop: int, num: int) -> list[int]:
    if stop <= start:
        return [start]
    vals: list[int] = []
    for i in range(num):
        v = int(start + (stop - start) * (i / float(num - 1)))
        if not vals or vals[-1] != v:
            vals.append(v)
    return vals


def match_overlap(
    previous: Frame,
    current: Frame,
    bounds: tuple[int, int, int, int],
    scale: int = 1,
    prefer_consistent_patches: bool = False,
    valid_mask: Frame | None = None,
) -> tuple[float, float, float]:
    """9 补丁纹理加权投票模板匹配 + 抛物线亚像素精化，返回 `(dx, dy, score)`。"""
    min_x, max_x, min_y, max_y = bounds
    min_x, max_x = int(round(min_x / float(scale))), int(round(max_x / float(scale)))
    min_y, max_y = int(round(min_y / float(scale))), int(round(max_y / float(scale)))

    h, w = current.shape[:2]
    use_vm = valid_mask if (valid_mask is not None and valid_mask.shape[:2] == (h, w)) else None
    pad = max(5, 24 // scale)
    x1 = pad - min(0, min_x)
    x2 = w - pad - max(0, max_x)
    y1 = pad - min(0, min_y)
    y2 = h - pad - max(0, max_y)
    patch_w = min(w // 4, (x2 - x1) // 2)
    patch_h = min(h // 3, (y2 - y1) // 2)
    if patch_w < 24 or patch_h < 16:
        return (0.0, 0.0, 0.0)

    ys = _unique_linspace(y1, y2 - patch_h, 3)
    xs = _unique_linspace(x1, x2 - patch_w, 3)

    votes: list[Frame] = []
    strengths: list[float] = []
    for y in ys:
        for x in xs:
            if use_vm is not None and float(np.mean(use_vm[y : y + patch_h, x : x + patch_w] > 0)) < 0.98:
                continue
            patch = current[y : y + patch_h, x : x + patch_w]
            texture = float(patch.std())
            if texture < 0.85:
                continue
            roi_x, roi_y = x + min_x, y + min_y
            roi_w, roi_h = patch_w + (max_x - min_x), patch_h + (max_y - min_y)
            if roi_x < 0 or roi_y < 0 or roi_x + roi_w > previous.shape[1] or roi_y + roi_h > previous.shape[0]:
                continue
            if use_vm is not None and float(np.mean(use_vm[roi_y : roi_y + roi_h, roi_x : roi_x + roi_w] > 0)) < 0.95:
                continue
            roi = previous[roi_y : roi_y + roi_h, roi_x : roi_x + roi_w]
            if roi.shape[0] < patch_h or roi.shape[1] < patch_w:
                continue
            votes.append(cv2.matchTemplate(roi.astype(np.float32), patch.astype(np.float32), cv2.TM_CCOEFF_NORMED))
            strengths.append(float(min(10.0, texture) ** 1.5))

    if not votes:
        return (0.0, 0.0, 0.0)

    sh, sw = votes[0].shape[:2]
    if prefer_consistent_patches and len(votes) >= 3:
        stack = np.stack([v[:sh, :sw] for v in votes], axis=0)
        cut = len(votes) // 2
        score_map = np.sort(stack, axis=0)[cut:].mean(axis=0).astype(np.float32)
    else:
        total = sum(strengths)
        score_map = np.zeros((sh, sw), dtype=np.float32)
        for v, s in zip(votes, strengths):
            score_map += v[:sh, :sw] * np.float32(s / total)

    _, max_score, _, max_loc = cv2.minMaxLoc(score_map)
    mx, my = int(max_loc[0]), int(max_loc[1])
    dx = float(mx + min_x)
    dy = float(my + min_y)

    if 0 < mx < sw - 1:
        left = float(score_map[my, mx - 1])
        center = float(score_map[my, mx])
        right = float(score_map[my, mx + 1])
        if left + right < 2.0 * center:
            dx += 0.5 * (left - right) / (left + right - 2.0 * center)
    if 0 < my < sh - 1:
        up = float(score_map[my - 1, mx])
        center = float(score_map[my, mx])
        down = float(score_map[my + 1, mx])
        if up + down < 2.0 * center:
            dy += 0.5 * (up - down) / (up + down - 2.0 * center)

    return (dx * scale, dy * scale, float(max_score))


def infer_camera_increment(matches: Sequence[tuple[float, float, float]]) -> float | None:
    """从高置信水平位移集合反推单帧相机步进增量。"""
    shifts = [abs(dx) for dx, _dy, score in matches if score >= 0.63 and abs(dx) > 4.0]
    if len(shifts) < INCREMENT_MIN_SAMPLES:
        return None
    shifts_arr = np.asarray(shifts, dtype=np.float64)
    typical = float(np.median(shifts_arr))

    best: float | None = None
    best_error = np.inf
    for s in range(256):
        step = (0.18 + 0.30 * s / 255.0) * typical
        if step <= 0:
            continue
        counts = np.round(shifts_arr / step).astype(np.int64)
        errors = np.abs(shifts_arr - counts * step)
        agree = (counts > 0) & (errors < 0.045 * step)
        if agree.sum() / shifts_arr.size < 0.88:
            continue
        modes: dict[int, int] = {}
        for c in counts[agree]:
            modes[int(c)] = modes.get(int(c), 0) + 1
        if not any(k >= 1 and v >= 5 and modes.get(k + 1, 0) >= 5 for k, v in modes.items()):
            continue
        med_err = float(np.median(errors))
        if med_err < best_error:
            best_error = med_err
            ratios = shifts_arr[agree] / counts[agree]
            best = float(np.median(ratios))
    return best


def solve_positions(
    count: int,
    edges: Sequence[tuple[int, int, float, float, float]],
) -> tuple[Frame, Frame]:
    """5 轮 IRLS 加权最小二乘求全局瓦片坐标；瓦片 0 锚定在 `(0, 0)`。"""
    m = len(edges)
    positions = np.zeros((count, 2), dtype=np.float64)
    residuals = np.zeros(m, dtype=np.float64)
    base_w = np.asarray([e[4] for e in edges], dtype=np.float64) if m else np.zeros(0)
    robust = base_w.copy()

    for _ in range(5):
        a = np.zeros((count, count), dtype=np.float64)
        rhs = np.zeros((count, 2), dtype=np.float64)
        a[0, 0] += 1.0
        for e in range(m):
            i, j, dx, dy, _w = edges[e]
            w = robust[e]
            a[i, i] += w
            a[j, j] += w
            a[i, j] -= w
            a[j, i] -= w
            rhs[i, 0] -= w * dx
            rhs[j, 0] += w * dx
            rhs[i, 1] -= w * dy
            rhs[j, 1] += w * dy
        try:
            sol = np.linalg.solve(a, rhs)
        except np.linalg.LinAlgError:
            sol = np.linalg.lstsq(a, rhs, rcond=None)[0]
        positions = sol
        for e in range(m):
            i, j, dx, dy, _w = edges[e]
            ex = (positions[j, 0] - positions[i, 0]) - dx
            ey = (positions[j, 1] - positions[i, 1]) - dy
            res = float(np.hypot(ex, ey))
            residuals[e] = res
            robust[e] = base_w[e] * min(1.0, 2.5 / max(res, 0.01))
    return positions, residuals


def largest_valid_rect(valid_mask: Frame) -> tuple[int, int, int, int]:
    """单调栈求全有效最大内接矩形，返回 `(x1, y1, x2, y2)`。"""
    h, w = valid_mask.shape[:2]
    heights = np.zeros(w, dtype=np.int32)
    best_area = 0
    best = (0, 0, w, h)
    for y in range(h):
        heights = np.where(valid_mask[y] > 0, heights + 1, 0)
        stack_start: list[int] = []
        stack_height: list[int] = []
        for x in range(w + 1):
            cur = int(heights[x]) if x < w else 0
            start = x
            while stack_height and stack_height[-1] > cur:
                start = stack_start.pop()
                prev_h = stack_height.pop()
                area = prev_h * (x - start)
                if area > best_area:
                    best_area = area
                    best = (start, y + 1 - prev_h, x, y + 1)
            if not stack_height or cur > stack_height[-1]:
                stack_start.append(start)
                stack_height.append(cur)
    return best


def _is_pure_ocean_tile(image: Frame) -> bool:
    h, w = image.shape[:2]
    top_h = (h * 3) // 4
    b = image[:, :, 0].astype(np.int16)
    g = image[:, :, 1].astype(np.int16)
    blue_top = float(np.count_nonzero(b[:top_h] > g[:top_h] + 10)) / max(1, top_h * w)
    green_all = float(np.count_nonzero(g > b + 8)) / max(1, h * w)
    return blue_top >= 0.85 and green_all < 0.015


def _is_top_half_ocean_tile(image: Frame) -> bool:
    h, w = image.shape[:2]
    half_h = h // 2
    b = image[:half_h, :, 0].astype(np.int16)
    g = image[:half_h, :, 1].astype(np.int16)
    return float(np.count_nonzero(b > g + 12)) / max(1, half_h * w) >= 0.85


class StitchSummary(TypedDict):
    tile_count: int
    raw_tile_count: int
    edge_count: int
    median_residual_px: float
    projection_slope: float
    tile_w: int
    tile_h: int
    crop_box: list[int]
    global_dx: float
    global_dy: float
    camera_increment_px: float | None
    excluded_ocean_fringe_tiles: list[int]
    row_ids: list[list[int]]
    origins: list[list[int]]
    verified_tiles: int
    stitch_warning: str
    horizontal_score_p50: float
    vertical_score_p50: float


def stitch_serpentine_rows(
    rows: Sequence[Sequence[Frame]],
    phase_response_min: float = 0.55,
    expected_step: tuple[float, float] | None = None,
    tile_valid_mask: Frame | None = None,
) -> tuple[Frame, Frame, StitchSummary]:
    """严格对齐 BPP `MapBundleStitcher.StitchSerpentineRows` 的蛇形行式拼接。

    `expected_step` 保留仅为调用签名兼容，不再人为收窄搜索窗（原项目固定用 `0.42*w` / `0.57*h`）。
    `tile_valid_mask` 允许屏蔽左下角固定「友邻/设施/房屋」页签条，从而安全向下扩展视口保留完整南界地图行。
    """
    _ = expected_step
    row_ids: list[list[int]] = []
    originals: list[Frame] = []
    for row in rows:
        if not row:
            raise ValueError("Map scan contains an empty row.")
        ids = list(range(len(originals), len(originals) + len(row)))
        originals.extend(row)
        row_ids.append(ids)
    if not originals:
        raise ValueError("Cannot stitch empty serpentine rows.")

    first_shape = originals[0].shape
    if any(t.shape != first_shape for t in originals):
        raise ValueError("Game viewport size changed while capturing the map.")

    rect_vm: Frame | None = None
    if tile_valid_mask is not None:
        images, projection, rect_vm = rectify_tiles(originals, tile_valid_mask=tile_valid_mask)
    else:
        images, projection = rectify_tiles(originals)
    features = [extract_features(im) for im in images]
    half = [cv2.pyrDown(f.astype(np.float32)) for f in features]
    vm_full: Frame | None = None
    vm_half: Frame | None = None
    if rect_vm is not None:
        # 侵蚀 13px 避开 extract_features (σ=11) 在 HUD 边缘产生的高斯振铃。
        vm_full = cv2.erode((rect_vm > 0).astype(np.uint8) * 255, np.ones((25, 25), np.uint8))
        vm_half = cv2.resize(vm_full, (half[0].shape[1], half[0].shape[0]), interpolation=cv2.INTER_NEAREST)

    h, w = images[0].shape[:2]
    edges: list[tuple[int, int, float, float, float]] = []
    links: list[str] = []
    scores: list[float] = []

    def _measure(i: int, j: int, bounds: tuple[int, int, int, int]) -> tuple[float, float, float]:
        coarse = match_overlap(half[i], half[j], bounds, scale=2, valid_mask=vm_half)
        if coarse[2] <= 0:
            return coarse
        rx, ry = int(round(coarse[0])), int(round(coarse[1]))
        return match_overlap(
            features[i],
            features[j],
            (
                max(bounds[0], rx - 5),
                min(bounds[1], rx + 5),
                max(bounds[2], ry - 5),
                min(bounds[3], ry + 5),
            ),
            scale=1,
            valid_mask=vm_full,
        )

    def _add_edge(i: int, j: int, dx: float, dy: float, score: float, weight: float, kind: str) -> None:
        edges.append((i, j, dx, dy, weight))
        links.append(kind)
        scores.append(score)

    min_score = min(MIN_SCORE_CAP, float(phase_response_min))
    max_x = int(w * 0.42)
    max_y = int(h * 0.57)

    measured_rows: list[list[tuple[float, float, float]]] = []
    for r, ids in enumerate(row_ids):
        bounds = (-3, max_x, -3, 3) if r % 2 == 0 else (-max_x, 3, -3, 3)
        measured_rows.append([_measure(ids[k], ids[k + 1], bounds) for k in range(len(ids) - 1)])

    increment = infer_camera_increment([m for row in measured_rows for m in row])
    widths: list[float] = []
    row_x = np.zeros(len(images), dtype=np.float64)

    for r, ids in enumerate(row_ids):
        for k in range(len(ids) - 1):
            i, j = ids[k], ids[k + 1]
            dx, _dy, score = measured_rows[r][k]
            if increment is not None and score < REFINE_SCORE:
                nominal = round(dx / increment) * increment
                drift = abs(dx - nominal)
                if nominal != 0 and drift < increment * 0.24 and (drift > 5.0 or score < min_score):
                    rx = int(round(nominal))
                    refined = match_overlap(
                        features[i], features[j], (rx - 4, rx + 4, -3, 3), 1,
                        prefer_consistent_patches=True, valid_mask=vm_full,
                    )
                    if refined[2] >= min_score:
                        dx, _dy, score = refined
            weight = max(0.025, score * score) if score >= min_score else 0.025
            _add_edge(i, j, dx, 0.0, score, weight, "horizontal")
            row_x[j] = row_x[i] + dx

        row_slice = row_x[ids]
        min_rx = float(row_slice.min())
        max_rx = float(row_slice.max())
        row_x[ids] -= min_rx
        widths.append(max_rx - min_rx)

    # 仅剔除北侧（顶部）纯海洋、窄海边或单瓦片拖尾行，绝不影响南侧（底部）起始行。
    excluded: list[int] = []
    while len(row_ids) >= 3:
        tail = row_ids[-1]
        med_prev = median(widths[:-1])
        is_narrow = widths[-1] < med_prev * 0.85
        is_single = len(tail) <= 1
        is_ocean = all(_is_pure_ocean_tile(images[i]) for i in tail)
        is_fringe = is_narrow and all(_is_top_half_ocean_tile(images[i]) for i in tail)
        if not (is_ocean or is_fringe or is_single):
            break
        excluded = list(tail) + excluded
        row_ids.pop()
        widths.pop()

    active = len(images)
    if excluded:
        active = excluded[0]
        images = images[:active]
        features = features[:active]
        half = half[:active]
        kept = [(e, l, s) for e, l, s in zip(edges, links, scores) if e[1] < active]
        edges = [e for e, _l, _s in kept]
        links = [l for _e, l, _s in kept]
        scores = [s for _e, _l, s in kept]

    # 行间竖向配准（严格对齐 BPP MapBundleStitcher.cs:691-739）
    for r in range(len(row_ids) - 1):
        below, above = row_ids[r], row_ids[r + 1]
        row_offset = float(row_x[below[-1]] - row_x[above[0]])
        y_pairs: list[tuple[int, int, int]] = []
        for j in above:
            best_i = min(below, key=lambda cand: abs(float(row_x[j]) + row_offset - float(row_x[cand])))
            rx = int(round(float(row_x[j]) + row_offset - float(row_x[best_i])))
            if abs(rx) <= w * 0.42:
                y_pairs.append((best_i, j, rx))
        if not y_pairs:
            raise ValueError(f"Rows {r} and {r + 1} have no overlap.")

        sample_idx = _unique_linspace(0, len(y_pairs) - 1, min(9, len(y_pairs)))
        trials = [
            _measure(y_pairs[idx][0], y_pairs[idx][1], (y_pairs[idx][2] - 85, y_pairs[idx][2] + 85, -max_y, 1))
            for idx in sample_idx
        ]
        candidates = [m for m in trials if m[2] >= VERTICAL_MIN_SCORE and m[1] < VERTICAL_DY_MAX]
        if not candidates:
            raise ValueError(f"No measurable vertical overlap between rows {r} and {r + 1}.")

        def _support(c: tuple[float, float, float]) -> float:
            return sum(m[2] * m[2] for m in candidates if abs(m[1] - c[1]) <= VERTICAL_DY_TOLERANCE)

        peak = max(candidates, key=_support)
        inliers = [m for m in candidates if abs(m[1] - peak[1]) <= VERTICAL_DY_TOLERANCE]
        if len(inliers) < min(2, len(trials)):
            raise ValueError(f"Vertical overlap in rows {r}/{r + 1} has no agreement.")

        dy = median([m[1] for m in inliers])
        med_score = median([m[2] for m in inliers])
        _add_edge(below[-1], above[0], 0.0, dy, med_score, 4.0, "turn")
        if abs(widths[r] - widths[r + 1]) <= 25.0:
            _add_edge(below[0], above[-1], 0.0, dy, 1.0, 0.5, "boundary")

        ry = int(round(dy))
        for i, j, rx in y_pairs:
            res = _measure(i, j, (rx - 75, rx + 75, ry - 9, ry + 9))
            if res[2] >= min_score and abs(res[1] - dy) < 5.5:
                _add_edge(i, j, res[0], dy, res[2], res[2] * res[2], "cross-row")

    positions, residuals = solve_positions(active, edges)
    filtered = [
        (e, l, s) for e, l, s, res in zip(edges, links, scores, residuals)
        if not (l == "cross-row" and res > RESIDUAL_REJECT)
    ]
    if len(filtered) != len(edges):
        edges = [f[0] for f in filtered]
        links = [f[1] for f in filtered]
        scores = [f[2] for f in filtered]
        positions, residuals = solve_positions(active, edges)

    # 校验验证边连通图（严格对齐 BPP MapBundleStitcher.cs:762-786）
    verified: list[set[int]] = [set() for _ in range(active)]
    for e, link, sc, res in zip(edges, links, scores, residuals):
        i, j = e[0], e[1]
        if link != "boundary" and (sc >= min_score or link == "turn") and res <= RESIDUAL_REJECT:
            verified[i].add(j)
            verified[j].add(i)

    seen = {0}
    stack = [0]
    while stack:
        cur = stack.pop()
        for nb in verified[cur]:
            if nb not in seen:
                seen.add(nb)
                stack.append(nb)
    if len(seen) != active:
        raise ValueError(f"Only {len(seen)}/{active} map tiles have a verified alignment path.")

    origins = [(int(round(positions[k, 0])), int(round(positions[k, 1]))) for k in range(active)]
    min_ox = min(o[0] for o in origins)
    min_oy = min(o[1] for o in origins)
    origins = [(o[0] - min_ox, o[1] - min_oy) for o in origins]

    pairs = [
        (e[0], e[1]) for e, link, res in zip(edges, links, residuals)
        if link != "boundary" and res < RESIDUAL_REJECT
    ]
    canvas, mask = composite_rows(images, origins, row_ids, pairs, tile_valid_mask=rect_vm)
    rect_search_mask = mask
    if rect_vm is not None and np.any(rect_vm == 0):
        # 最南行最西端瓦片（纯外海左下角）的固定页签缺口无更左侧瓦片补齐：在求整图裁剪框时豁免该左下角缺口，
        # 避免 largest_valid_rect 为避开左下角页签把整条南界地图（机场码头南端与南浅滩）整行裁掉；
        # 真实 mask 仍保留 0，交给下游区块拉正做平滑海面填充，绝不残留页签画面。
        rect_search_mask = mask.copy()
        inv_ys, inv_xs = np.nonzero(rect_vm == 0)
        if inv_ys.size > 0:
            sw_id = min(row_ids[0], key=lambda idx: origins[idx][0])
            ox_sw, oy_sw = origins[sw_id]
            y_lo = max(0, oy_sw + int(inv_ys.min()) - 2)
            y_hi = min(rect_search_mask.shape[0], oy_sw + int(inv_ys.max()) + 3)
            x_lo = max(0, ox_sw + int(inv_xs.min()) - 2)
            x_hi = min(rect_search_mask.shape[1], ox_sw + int(inv_xs.max()) + 3)
            rect_search_mask[y_lo:y_hi, x_lo:x_hi] = 255
    x1, y1, x2, y2 = largest_valid_rect(rect_search_mask)
    if x2 <= x1 or y2 <= y1:
        x1, y1, x2, y2 = 0, 0, canvas.shape[1], canvas.shape[0]
    cropped = np.ascontiguousarray(canvas[y1:y2, x1:x2])
    cropped_mask = np.ascontiguousarray(mask[y1:y2, x1:x2])

    horizontal = [abs(e[2]) for e, l in zip(edges, links) if l == "horizontal"]
    vertical = [abs(e[3]) for e, l in zip(edges, links) if l == "turn"]
    summary: StitchSummary = {
        "tile_count": active,
        "raw_tile_count": sum(len(r) for r in rows),
        "edge_count": len(edges),
        "median_residual_px": round(float(np.median(residuals)) if len(residuals) else 0.0, 3),
        "projection_slope": float(projection),
        "tile_w": int(w),
        "tile_h": int(h),
        "crop_box": [int(x1), int(y1), int(x2), int(y2)],
        "global_dx": round(median(horizontal), 2),
        "global_dy": round(median(vertical), 2),
        "camera_increment_px": None if increment is None else round(float(increment), 3),
        "excluded_ocean_fringe_tiles": [int(v) for v in excluded],
        "row_ids": [list(r) for r in row_ids],
        "origins": [list(o) for o in origins],
        "verified_tiles": len(seen),
        "stitch_warning": "",
        "horizontal_score_p50": round(median([scores[e] for e, l in enumerate(links) if l == "horizontal"]), 3),
        "vertical_score_p50": round(median([scores[e] for e, l in enumerate(links) if l == "turn"]), 3),
    }
    return cropped, cropped_mask, summary


__all__ = [
    "estimate_grid_projection",
    "extract_features",
    "infer_camera_increment",
    "largest_valid_rect",
    "match_overlap",
    "rectify_tiles",
    "solve_positions",
    "stitch_serpentine_rows",
]

"""条带接缝合成：视口明暗校正 + 动态规划接缝 + 兼容区域羽化。

严格还原 BetterPetitPlanet `MapSeamCompositor`（`FitViewportShading` / `CanopyMask` /
`MinimumSeam` / `FindSeam` / `JoinStrips` / `CompositeRows`）。
"""
from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

from obsyc.agent.img_types import Frame, MaskBool

_SEAM_OFFSETS: tuple[int, ...] = (0, -1, 1, -2, 2)
_SHADING_TERMS = 8
_CANOPY_LO = np.array((26, 97, 80), dtype=np.uint8)
_CANOPY_HI = np.array((46, 255, 255), dtype=np.uint8)


def median(values: Sequence[float]) -> float:
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=np.float64)
    return float(np.median(arr)) if arr.size else 0.0


def _shading_basis(x: Frame, y: Frame, w: int, h: int) -> Frame:
    """归一化坐标上的 8 项多项式基：`x, y, x², y², x⁴, y⁴, x⁶, x²y²`。"""
    xn = (2.0 * x + 1.0) / float(w) - 1.0
    yn = (2.0 * y + 1.0) / float(h) - 1.0
    x2 = xn * xn
    y2 = yn * yn
    return np.stack([xn, yn, x2, y2, x2 * x2, y2 * y2, x2 * x2 * x2, x2 * y2], axis=-1)


def _shading_gain_field(param: Frame, h: int, w: int) -> Frame:
    ys, xs = np.mgrid[0:h, 0:w]
    basis = _shading_basis(xs.astype(np.float64), ys.astype(np.float64), w, h)
    dot = basis @ param
    return np.clip(np.exp(-dot), 0.84, 1.70).astype(np.float32)


def fit_viewport_shading(
    images: Sequence[Frame],
    origins: Sequence[tuple[int, int]],
    pairs: Sequence[tuple[int, int]],
    tile_valid_mask: Frame | None = None,
) -> Frame | None:
    """用重叠区平坦且色度一致像素的对数亮度比拟合 8 项视口明暗场；样本不足 200 时返回 None。"""
    if not images:
        return None
    h, w = images[0].shape[:2]
    stride = max(8, min(h, w) // 30)
    smoothed = [cv2.blur(im, (9, 9)) for im in images]
    valid_eroded: MaskBool | None = None
    if tile_valid_mask is not None and tile_valid_mask.shape[:2] == (h, w):
        valid_eroded = cv2.erode((tile_valid_mask > 0).astype(np.uint8), np.ones((11, 11), np.uint8)) > 0

    design_blocks: list[Frame] = []
    resp_blocks: list[Frame] = []

    for i, j in pairs:
        dx = origins[j][0] - origins[i][0]
        dy = origins[j][1] - origins[i][1]
        x1 = max(5, dx + 5)
        x2 = min(w - 5, w + dx - 5)
        y1 = max(5, dy + 5)
        y2 = min(h - 5, h + dy - 5)
        if x1 >= x2 or y1 >= y2:
            continue

        ys = np.arange(y1, y2, stride, dtype=np.int32)
        xs = np.arange(x1, x2, stride, dtype=np.int32)
        if ys.size == 0 or xs.size == 0:
            continue
        yjs = ys - dy
        xjs = xs - dx
        ys_valid = (yjs >= 0) & (yjs < h)
        xs_valid = (xjs >= 0) & (xjs < w)
        ys, yjs = ys[ys_valid], yjs[ys_valid]
        xs, xjs = xs[xs_valid], xjs[xs_valid]
        if ys.size == 0 or xs.size == 0:
            continue

        a = smoothed[i][np.ix_(ys, xs)].astype(np.float64)
        b = smoothed[j][np.ix_(yjs, xjs)].astype(np.float64)
        raw_a = images[i][np.ix_(ys, xs)].astype(np.float64)
        raw_b = images[j][np.ix_(yjs, xjs)].astype(np.float64)

        a_level = a.sum(axis=2)
        b_level = b.sum(axis=2)
        ok = (a_level > 45.0) & (b_level > 45.0)
        ok &= (a.max(axis=2) < 250.0) & (b.max(axis=2) < 250.0)

        color_diff = np.max(np.abs(a * b_level[:, :, None] - b * a_level[:, :, None]), axis=2)
        ok &= color_diff <= 0.017 * a_level * b_level
        ok &= np.max(np.abs(a - raw_a), axis=2) < 7.0
        ok &= np.max(np.abs(b - raw_b), axis=2) < 7.0
        if valid_eroded is not None:
            ok &= valid_eroded[np.ix_(ys, xs)] & valid_eroded[np.ix_(yjs, xjs)]
        if not np.any(ok):
            continue

        gy, gx = np.nonzero(ok)
        xa = xs[gx].astype(np.float64)
        ya = ys[gy].astype(np.float64)
        xb = xjs[gx].astype(np.float64)
        yb = yjs[gy].astype(np.float64)
        design_blocks.append(_shading_basis(xa, ya, w, h) - _shading_basis(xb, yb, w, h))
        resp_blocks.append(np.log(a_level[gy, gx] / b_level[gy, gx]))

    if not resp_blocks:
        return None
    design_arr = np.concatenate(design_blocks, axis=0)
    resp_arr = np.concatenate(resp_blocks, axis=0)
    n = int(resp_arr.size)
    if n < 200:
        return None

    weights = np.ones(n, dtype=np.float64)
    param = np.zeros(_SHADING_TERMS, dtype=np.float64)
    reg = max(0.01, n * 1e-6)

    for _ in range(5):
        wd = design_arr * weights[:, None]
        normal = wd.T @ design_arr
        normal += np.eye(_SHADING_TERMS) * reg
        rhs = wd.T @ resp_arr
        try:
            param = np.linalg.solve(normal, rhs)
        except np.linalg.LinAlgError:
            return None
        residuals = np.abs(resp_arr - design_arr @ param)
        weights = np.minimum(1.0, 0.022 / np.maximum(residuals, 1e-6))

    return _shading_gain_field(param, h, w)


def _apply_gain(image: Frame, gain: Frame) -> Frame:
    out = np.rint(image.astype(np.float32) * gain[:, :, None])
    return np.clip(out, 0, 255).astype(np.uint8)


def _canopy_mask(image: Frame) -> Frame:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, _CANOPY_LO, _CANOPY_HI)


def _minimum_seam(cost: Frame) -> Frame:
    """逐行 DP 求最小代价接缝路径，`cost` 形状 `(h, w)`，返回每行的列索引。"""
    h, w = cost.shape
    previous = cost[0].astype(np.float32).copy()
    parents = np.zeros((h, w), dtype=np.int8)

    for y in range(1, h):
        best = np.full(w, np.inf, dtype=np.float32)
        best_step = np.zeros(w, dtype=np.int8)
        for d in _SEAM_OFFSETS:
            if d == 0:
                cand = previous.copy()
            else:
                cand = np.full(w, np.inf, dtype=np.float32)
                if d > 0:
                    cand[:-d] = previous[d:]
                else:
                    cand[-d:] = previous[:d]
            cand = cand + np.float32(abs(d) * 0.8)
            better = cand < best
            best = np.where(better, cand, best)
            best_step = np.where(better, np.int8(d), best_step)
        previous = cost[y].astype(np.float32) + best
        parents[y] = best_step

    seam = np.zeros(h, dtype=np.int32)
    seam[h - 1] = int(np.argmin(previous))
    for y in range(h - 1, 0, -1):
        seam[y - 1] = max(0, min(w - 1, seam[y] + int(parents[y, seam[y]])))
    return seam


def _find_seam(a: Frame, b: Frame) -> Frame:
    """在半分辨率重叠区搜索中心偏置 + 避树冠 DP 接缝，并线性插值回全分辨率。"""
    h, w = a.shape[:2]
    sw, sh = (w + 1) // 2, (h + 1) // 2
    a_small = cv2.resize(a, (sw, sh), interpolation=cv2.INTER_AREA)
    b_small = cv2.resize(b, (sw, sh), interpolation=cv2.INTER_AREA)

    diff = cv2.absdiff(a_small, b_small)
    kernel3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    grad_a = cv2.morphologyEx(a_small, cv2.MORPH_GRADIENT, kernel3)
    grad_b = cv2.morphologyEx(b_small, cv2.MORPH_GRADIENT, kernel3)

    raw_cost = diff.max(axis=2).astype(np.float32) + 0.6 * np.maximum(
        grad_a.max(axis=2), grad_b.max(axis=2),
    ).astype(np.float32)
    object_cost = cv2.GaussianBlur(raw_cost, (0, 0), 1.4)

    canopy = cv2.bitwise_or(_canopy_mask(a_small), _canopy_mask(b_small))
    crowns = cv2.dilate(canopy, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))

    t = np.linspace(-1.0, 1.0, sw) if sw > 1 else np.zeros(1)
    center_cost = (22.0 * t * t).astype(np.float32)
    total = object_cost + center_cost[None, :] + np.where(crowns > 0, 95.0, 0.0).astype(np.float32)

    seam_small = _minimum_seam(total)
    fy = (np.arange(h) + 0.5) * sh / float(h) - 0.5
    idx0 = np.clip(np.floor(fy).astype(np.int32), 0, sh - 1)
    idx1 = np.clip(idx0 + 1, 0, sh - 1)
    frac = np.clip(fy - np.floor(fy), 0.0, 1.0)
    val = seam_small[idx0] * (1.0 - frac) + seam_small[idx1] * frac
    return ((val + 0.5) * w / float(sw) - 0.5).astype(np.float32)


def _join_strips(
    strips: Sequence[Frame],
    starts: Sequence[int],
    spans: Sequence[tuple[int, int]],
    strip_masks: Sequence[Frame] | None = None,
) -> tuple[Frame, Frame]:
    """按 `starts`/`spans` 拼接条带，重叠区执行 DP 接缝与兼容区 smoothstep 羽化（自动跳过并修补 HUD 掩膜空洞）。"""
    h, tile_w = strips[0].shape[:2]
    w = int(max(starts)) + tile_w
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    coverage = np.zeros((h, w), dtype=np.uint8)

    y1, y2 = spans[0]
    if strip_masks is not None:
        m0 = strip_masks[0][y1:y2] > 0
        canvas[y1:y2, starts[0] : starts[0] + tile_w][m0] = strips[0][y1:y2][m0]
        coverage[y1:y2, starts[0] : starts[0] + tile_w][m0] = 255
    else:
        canvas[y1:y2, starts[0] : starts[0] + tile_w] = strips[0][y1:y2]
        coverage[y1:y2, starts[0] : starts[0] + tile_w] = 255

    kernel7 = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))

    for i in range(1, len(strips)):
        a, b = strips[i - 1], strips[i]
        start_a, start_b = int(starts[i - 1]), int(starts[i])
        y1, y2 = spans[i]
        common_y1 = max(y1, spans[i - 1][0])
        common_y2 = min(y2, spans[i - 1][1])

        left = max(start_b, start_a + tile_w // 2)
        right = min(start_a + tile_w, start_b + (tile_w + 1) // 2)
        seam = np.full(y2 - y1, (left + right) * 0.5, dtype=np.float32)

        if left < right and common_y1 < common_y2:
            sub_a = canvas[common_y1:common_y2, left:right]
            sub_b = b[common_y1:common_y2, left - start_b : right - start_b]
            if sub_a.size and sub_b.size and sub_a.shape == sub_b.shape:
                local = _find_seam(sub_a, sub_b)
                seam[common_y1 - y1 : common_y2 - y1] = left + local

        gx = start_b + np.arange(tile_w)
        cov_slice = coverage[y1:y2, start_b : start_b + tile_w]
        prev_cov = cov_slice.copy()
        prev_canvas = canvas[y1:y2, start_b : start_b + tile_w].copy() if strip_masks is not None else None
        mb = (strip_masks[i][y1:y2] > 0) if strip_masks is not None else None
        take = (gx[None, :] >= seam[:, None]) | (cov_slice == 0)
        if mb is not None:
            take &= mb
        target = canvas[y1:y2, start_b : start_b + tile_w]
        target[take] = b[y1:y2][take]
        if mb is not None:
            cov_slice[take] = 255
        else:
            coverage[y1:y2, start_b : start_b + tile_w] = 255

        radius = min(70, (start_b - start_a) // 3)
        if radius < 2 or common_y1 >= common_y2:
            continue
        lo_x = max(start_b, int(np.min(seam)) - radius)
        hi_x = min(start_a + tile_w, int(np.max(seam)) + radius + 1)
        if lo_x >= hi_x:
            continue

        fw, fh = hi_x - lo_x, common_y2 - common_y1
        aa = (
            prev_canvas[common_y1 - y1 : common_y2 - y1, lo_x - start_b : lo_x - start_b + fw]
            if prev_canvas is not None
            else a[common_y1:common_y2, lo_x - start_a : lo_x - start_a + fw]
        )
        bb = b[common_y1:common_y2, lo_x - start_b : lo_x - start_b + fw]
        if aa.shape[:2] != (fh, fw) or bb.shape[:2] != (fh, fw):
            continue
        diff_max = cv2.absdiff(aa, bb).max(axis=2).astype(np.float32)
        compat_raw = np.clip((33.0 - diff_max) / 19.0, 0.0, 1.0).astype(np.float32)
        compat = cv2.erode(compat_raw, kernel7)
        canopy_union = cv2.bitwise_or(_canopy_mask(aa), _canopy_mask(bb))
        comp = np.where(canopy_union != 0, 0.0, compat).astype(np.float32)

        seam_rows = seam[common_y1 - y1 : common_y2 - y1][:, None]
        gxs = (lo_x + np.arange(fw))[None, :]
        dist = gxs - seam_rows
        t = np.clip((dist + radius) / (2.0 * radius), 0.0, 1.0)
        smooth = t * t * (3.0 - 2.0 * t)
        mix = ((dist >= 0).astype(np.float32)) * (1.0 - comp) + smooth.astype(np.float32) * comp
        blended = np.clip(
            np.rint(aa.astype(np.float32) + mix[:, :, None] * (bb.astype(np.float32) - aa.astype(np.float32))),
            0, 255,
        ).astype(np.uint8)
        if mb is not None:
            both_ok = (prev_cov[common_y1 - y1 : common_y2 - y1, lo_x - start_b : lo_x - start_b + fw] > 0) & (
                mb[common_y1 - y1 : common_y2 - y1, lo_x - start_b : lo_x - start_b + fw]
            )
            dst_blend = canvas[common_y1:common_y2, lo_x : lo_x + fw]
            dst_blend[both_ok] = blended[both_ok]
        else:
            canvas[common_y1:common_y2, lo_x : lo_x + fw] = blended

    return canvas, coverage


def composite_rows(
    images: Sequence[Frame],
    origins: Sequence[tuple[int, int]],
    row_ids: Sequence[Sequence[int]],
    pairs: Sequence[tuple[int, int]],
    tile_valid_mask: Frame | None = None,
) -> tuple[Frame, Frame]:
    """先逐行横向接缝合成条带，再转置复用同一套逻辑竖向合成整图。"""
    if not images:
        raise ValueError("empty tile list")
    h, w = images[0].shape[:2]
    use_mask = tile_valid_mask if (tile_valid_mask is not None and tile_valid_mask.shape[:2] == (h, w)) else None
    gain = fit_viewport_shading(images, origins, pairs, tile_valid_mask=use_mask)
    width = int(max(o[0] for o in origins)) + w

    sorted_rows = sorted(row_ids, key=lambda ids: origins[ids[0]][1])
    strips: list[Frame] = []
    v_masks: list[Frame] = []
    starts: list[int] = []
    spans: list[tuple[int, int]] = []

    for ids in sorted_rows:
        ordered = sorted(ids, key=lambda i: origins[i][0])
        left = origins[ordered[0]][0]
        right = origins[ordered[-1]][0] + w
        row_tiles = [
            _apply_gain(images[idx], gain) if gain is not None else images[idx] for idx in ordered
        ]
        row_starts = [origins[idx][0] - left for idx in ordered]
        row_spans = [(0, h)] * len(ordered)
        row_masks = [use_mask] * len(ordered) if use_mask is not None else None
        strip, strip_cov = _join_strips(row_tiles, row_starts, row_spans, strip_masks=row_masks)
        padded = np.zeros((width, h, 3), dtype=np.uint8)
        padded[left:right] = np.transpose(strip, (1, 0, 2))
        strips.append(padded)
        if use_mask is not None:
            pm = np.zeros((width, h), dtype=np.uint8)
            pm[left:right] = strip_cov.T
            v_masks.append(pm)
        starts.append(origins[ids[0]][1])
        spans.append((left, right))

    v_canvas, v_cov = _join_strips(strips, starts, spans, strip_masks=v_masks if use_mask is not None else None)
    return np.ascontiguousarray(np.transpose(v_canvas, (1, 0, 2))), np.ascontiguousarray(v_cov.T)


__all__ = ["composite_rows", "fit_viewport_shading", "median"]

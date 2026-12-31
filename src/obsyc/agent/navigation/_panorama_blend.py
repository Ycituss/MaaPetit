"""局部 ROI 加速版 SE(2) Voronoi 窄缝羽化融合、温和径向增益与跨行曝光对齐。

将每块瓦片的 `warpAffine` 与距离/权重计算严格限制在其变换后 tight bbox 切片内（仅占大画布 ~12–16% 面积），
在保持与全画布逐像素等价画质与 Voronoi 锐度的前提下，将 32 块全岛融合耗时从 ~6s 降至 ~0.8s。
"""
from __future__ import annotations

from collections.abc import Sequence
import math

import cv2
import numpy as np

from obsyc.agent.img_types import F32Array, Frame, MaskBool
from ._panorama_reg import _to_gray


def _tile_canvas_roi(
    tw: int, th: int, ms: Frame, cw: int, ch: int,
) -> tuple[int, int, int, int, Frame] | None:
    """计算瓦片经 `ms` 映射到画布后的 tight ROI `(x0, y0, rw, rh, m_local)`。"""
    corners = np.array([[0.0, 0.0, 1.0], [tw, 0.0, 1.0], [tw, th, 1.0], [0.0, th, 1.0]], dtype=np.float64).T
    pts = ms @ corners
    x0 = max(0, int(math.floor(float(pts[0].min()))) - 1)
    y0 = max(0, int(math.floor(float(pts[1].min()))) - 1)
    x1 = min(cw, int(math.ceil(float(pts[0].max()))) + 2)
    y1 = min(ch, int(math.ceil(float(pts[1].max()))) + 2)
    rw, rh = x1 - x0, y1 - y0
    if rw <= 0 or rh <= 0:
        return None
    m_loc = ms.copy()
    m_loc[0, 2] -= float(x0)
    m_loc[1, 2] -= float(y0)
    return (x0, y0, rw, rh, m_loc)


def _apply_soft_gain_luma(luma: Frame, gain: Frame | float) -> Frame:
    """对灰度图施加带高光软肩滚降（接近 244 平滑衰减）的增益校正，防止亮雪地/沙滩截断过曝。"""
    roll = np.clip((244.0 - luma) * (1.0 / 84.0), 0.0, 1.0)
    if isinstance(gain, (int, float)):
        g_val = float(gain)
        eff = (1.0 + (g_val - 1.0) * roll) if g_val > 1.0 else g_val
    else:
        eff = np.where(gain > 1.0, 1.0 + (gain - 1.0) * roll, gain)
    return np.clip(luma * eff, 0.0, 255.0)


def _fit_radial_gain_map(
    grays: Sequence[Frame],
    rois: Sequence[tuple[int, int, int, int, Frame] | None],
    dist_norm: Frame,
    val_src: Frame,
    best_idx: Frame,
    min_dist: Frame,
    prim_gray: Frame,
    *,
    gain_range: tuple[float, float] = (0.65, 1.55),
) -> Frame | None:
    """在重叠区基于次优瓦片与 Voronoi 主瓦片亮度比拟合温和低频径向增益（局部 ROI 加速）。"""
    if len(grays) < 2:
        return None
    r_bins = np.linspace(0.0, 1.35, 12, dtype=np.float32)
    bin_vals: list[list[float]] = [[] for _ in range(len(r_bins) - 1)]
    for k, (gray_src, roi) in enumerate(zip(grays, rois)):
        if roi is None:
            continue
        x0, y0, rw, rh, m_loc = roi
        kg = cv2.warpAffine(gray_src, m_loc, (rw, rh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        vw = cv2.warpAffine(val_src, m_loc, (rw, rh), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT) > 0.5
        b_sub = best_idx[y0 : y0 + rh, x0 : x0 + rw]
        md_sub = min_dist[y0 : y0 + rh, x0 : x0 + rw]
        pg_sub = prim_gray[y0 : y0 + rh, x0 : x0 + rw]
        ov = vw & (b_sub != k) & (md_sub < 0.60) & (pg_sub > 55.0) & (kg > 22.0)
        if int(np.count_nonzero(ov)) < 180:
            continue
        dw = cv2.warpAffine(dist_norm, m_loc, (rw, rh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(99.0,))
        ds, rs = dw[ov], pg_sub[ov] / np.maximum(kg[ov], 10.0)
        for b in range(len(r_bins) - 1):
            mb = (ds >= r_bins[b]) & (ds < r_bins[b + 1])
            if int(np.count_nonzero(mb)) > 20:
                bin_vals[b].append(float(np.median(rs[mb])))
    r_centers = 0.5 * (r_bins[:-1] + r_bins[1:])
    pts = [(float(rc), float(np.median(bv))) for rc, bv in zip(r_centers, bin_vals) if bv]
    if len(pts) < 4:
        return None
    rx = np.array([p[0] for p in pts], dtype=np.float64)
    ry = np.clip(np.array([p[1] for p in pts], dtype=np.float64), 0.70, 3.60)
    slope = float(np.polyfit(rx * rx, np.log(ry), 1)[0])
    if not math.isfinite(slope) or abs(slope) < 0.02:
        return None
    c_v = max(-0.25, min(0.45, slope))
    lo, hi = float(gain_range[0]), float(gain_range[1])
    return np.clip(np.exp(c_v * (dist_norm.astype(np.float64) ** 2)), lo, hi).astype(np.float32)


def _fit_tile_scalar_gains(
    grays: Sequence[Frame],
    rois: Sequence[tuple[int, int, int, int, Frame] | None],
    val_src: Frame,
    best_idx: Frame,
    prim_gray: Frame,
    gain_map: Frame | None,
) -> list[float]:
    """在中灰（28..228）重叠区拟合单跳阻尼瓦片曝光系数并钳位 `[0.88, 1.14]`，避免链式漂移。"""
    n = len(grays)
    gains = [1.0] * n
    if n < 2:
        return gains
    corr_grays = [_apply_soft_gain_luma(g, gain_map) for g in grays] if gain_map is not None else list(grays)
    if gain_map is not None:
        prim_c = np.zeros_like(prim_gray)
        for k, (cg, roi) in enumerate(zip(corr_grays, rois)):
            if roi is None:
                continue
            x0, y0, rw, rh, m_loc = roi
            sel = best_idx[y0 : y0 + rh, x0 : x0 + rw] == k
            if not np.any(sel):
                continue
            gw = cv2.warpAffine(cg, m_loc, (rw, rh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            prim_c[y0 : y0 + rh, x0 : x0 + rw][sel] = gw[sel]
    else:
        prim_c = prim_gray

    for k, (cg, roi) in enumerate(zip(corr_grays, rois)):
        if roi is None:
            continue
        x0, y0, rw, rh, m_loc = roi
        kg = cv2.warpAffine(cg, m_loc, (rw, rh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        vw = cv2.warpAffine(val_src, m_loc, (rw, rh), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT) > 0.5
        b_sub = best_idx[y0 : y0 + rh, x0 : x0 + rw]
        pc_sub = prim_c[y0 : y0 + rh, x0 : x0 + rw]
        ov = vw & (b_sub != k) & (b_sub >= 0) & (pc_sub > 28.0) & (pc_sub < 228.0) & (kg > 28.0) & (kg < 228.0)
        if int(np.count_nonzero(ov)) >= 200:
            ratio = float(np.median(pc_sub[ov] / np.maximum(kg[ov], 1.0)))
            if math.isfinite(ratio):
                gains[k] = max(0.88, min(1.14, 1.0 + 0.65 * (ratio - 1.0)))
    med_g = float(np.median(gains))
    if med_g > 1e-4:
        gains = [max(0.88, min(1.14, g / med_g)) for g in gains]
    return gains


def _smooth_mask_penalty(mask: MaskBool, *, peak: float, feather_px: float) -> F32Array:
    """将二值掩膜扩展为二次平滑衰减罚分场，避免接缝在掩膜矩形边缘产生 1px 硬切边。"""
    m_bool = np.asarray(mask, dtype=bool)
    if feather_px <= 0.5:
        return np.where(m_bool, float(peak), 0.0).astype(np.float32)
    dist_out = cv2.distanceTransform((~m_bool).astype(np.uint8), cv2.DIST_L2, 3)
    ramp = np.clip(1.0 - dist_out / float(feather_px), 0.0, 1.0)
    return (float(peak) * (ramp * ramp)).astype(np.float32)


def blend_rigid_tiles(
    strips: Sequence[Frame],
    used_indices: Sequence[int],
    transforms: Sequence[Frame],
    dyn_masks: Sequence[MaskBool],
    player_masks: Sequence[MaskBool | None],
    *,
    max_canvas_w: int,
    max_canvas_h: int,
    seam_px: float = 8.0,
    gain_comp: bool = True,
    tile_valid_mask: MaskBool | None = None,
) -> tuple[Frame, list[Frame], float, float]:
    """局部 ROI 加速版 Voronoi 主瓦片选通 + 窄缝羽化（~8px）+ 温和径向/标量曝光对齐。"""
    th, tw = strips[0].shape[:2]
    corners = np.array([[0.0, 0.0, 1.0], [tw, 0.0, 1.0], [tw, th, 1.0], [0.0, th, 1.0]], dtype=np.float64).T
    pts = [np.asarray(m, dtype=np.float64)[:2, :3] @ corners for m in transforms]
    min_x = float(min(p[0].min() for p in pts))
    min_y = float(min(p[1].min() for p in pts))
    max_x = float(max(p[0].max() for p in pts))
    max_y = float(max(p[1].max() for p in pts))
    cw = max(tw, min(int(max_canvas_w), int(math.ceil(max_x - min_x))))
    ch = max(th, min(int(max_canvas_h), int(math.ceil(max_y - min_y))))

    ux = (np.arange(tw, dtype=np.float32) - (tw - 1) * 0.5) / max(1.0, tw * 0.5)
    uy = (np.arange(th, dtype=np.float32) - (th - 1) * 0.5) / max(1.0, th * 0.5)
    dist_norm = np.hypot(ux[None, :], uy[:, None]).astype(np.float32)
    base_dist = dist_norm.copy()
    # 用 C1 连续二次渐变 ramp 替代硬阶跃（避免 22.5σ 瞬断在外海切出 y=42 / x=tw-78 笔直青绿细条）；
    # 真正的离屏名字/小三角已由 dyn_masks 经 _smooth_mask_penalty 精准屏蔽。
    top_band = min(42, max(2, int(round(th * 0.11))))
    bot_band = min(24, max(2, int(round(th * 0.06))))
    side_band = min(78, max(2, int(round(tw * 0.075))))
    r_top = ((float(top_band) - np.arange(top_band, dtype=np.float32)) / float(top_band)) ** 2
    r_bot = (np.arange(1, bot_band + 1, dtype=np.float32) / float(bot_band)) ** 2
    r_side = ((float(side_band) - np.arange(side_band, dtype=np.float32)) / float(side_band)) ** 2
    base_dist[:top_band, :] += 0.42 * r_top[:, None]
    base_dist[th - bot_band :, :] += 0.24 * r_bot[:, None]
    base_dist[:, :side_band] += 0.36 * r_side[None, :]
    base_dist[:, tw - side_band :] += 0.36 * r_side[::-1][None, :]

    val_src = np.ones((th, tw), dtype=np.float32)
    if th >= 24 and tw >= 24:
        val_src[:2, :] = 0.0
        val_src[-2:, :] = 0.0
        val_src[:, :2] = 0.0
        val_src[:, -2:] = 0.0
    if tile_valid_mask is not None and tile_valid_mask.shape[:2] == (th, tw):
        val_src *= np.asarray(tile_valid_mask, dtype=np.float32)

    # 沿 val_src 外沿（含球面 remap 有效曲线边界）施加平滑淡出与距离爬坡，消除瓦片终止线刀切硬边；
    # 保留 1e-4 极小下限，确保单瓦片独有区经 w_acc 归一化后亮度恒为 1.0、不发暗不挖洞。
    fade_px = min(20.0, max(4.0, float(seam_px) * 1.8, float(min(tw, th)) * 0.05))
    v_dist = cv2.distanceTransform((val_src > 0.5).astype(np.uint8), cv2.DIST_L2, 3)
    t_fade = np.clip(v_dist / max(1.0, fade_px), 0.0, 1.0).astype(np.float32)
    edge_fade_src = np.where(val_src > 0.5, np.maximum(1e-4, t_fade * t_fade * (3.0 - 2.0 * t_fade)), 0.0).astype(np.float32)
    base_dist += 0.72 * ((1.0 - t_fade) ** 2)

    def _tile_dist_src(s_idx: int) -> Frame:
        dm = dyn_masks[s_idx]
        pm = player_masks[s_idx]
        has_d = bool(np.any(dm))
        has_p = pm is not None and bool(np.any(pm))
        if not has_d and not has_p:
            return base_dist
        d_src = base_dist.copy()
        if has_d:
            d_src += _smooth_mask_penalty(dm, peak=2.8, feather_px=10.0)
        if has_p and pm is not None:
            # 柔化玩家覆盖区边界（~22px 过渡），消除底部沙滩补丁矩形硬切边。
            d_src += _smooth_mask_penalty(pm, peak=4.0, feather_px=22.0)
        return d_src

    shifted: list[Frame] = []
    rois: list[tuple[int, int, int, int, Frame] | None] = []
    dist_srcs: list[Frame] = []
    grays: list[Frame] = []
    min_dist = np.full((ch, cw), 99.0, dtype=np.float32)
    best_idx = np.full((ch, cw), -1, dtype=np.int16)
    prim_gray = np.zeros((ch, cw), dtype=np.float32) if gain_comp else np.empty((0, 0), dtype=np.float32)

    # Pass 1（局部 ROI）：求每个画布像素的 Voronoi 主瓦片与最小罚分距离。
    for k, (s_idx, mat) in enumerate(zip(used_indices, transforms)):
        ms = np.asarray(mat, dtype=np.float64)[:2, :3].copy()
        ms[0, 2] -= min_x
        ms[1, 2] -= min_y
        shifted.append(ms)
        roi = _tile_canvas_roi(tw, th, ms, cw, ch)
        rois.append(roi)
        d_src = _tile_dist_src(s_idx)
        dist_srcs.append(d_src)
        g_src = _to_gray(strips[s_idx]).astype(np.float32) if gain_comp else np.empty((0, 0), dtype=np.float32)
        grays.append(g_src)
        if roi is None:
            continue
        x0, y0, rw, rh, m_loc = roi
        dw = cv2.warpAffine(d_src, m_loc, (rw, rh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(99.0,))
        vw = cv2.warpAffine(val_src, m_loc, (rw, rh), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT) > 0.5
        md_sub = min_dist[y0 : y0 + rh, x0 : x0 + rw]
        better = vw & (dw < md_sub)
        if np.any(better):
            md_sub[better] = dw[better]
            best_idx[y0 : y0 + rh, x0 : x0 + rw][better] = int(k)
            if gain_comp:
                gw = cv2.warpAffine(g_src, m_loc, (rw, rh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
                prim_gray[y0 : y0 + rh, x0 : x0 + rw][better] = gw[better]

    gain_map = (
        _fit_radial_gain_map(grays, rois, dist_norm, val_src, best_idx, min_dist, prim_gray)
        if gain_comp else None
    )
    tile_gains = (
        _fit_tile_scalar_gains(grays, rois, val_src, best_idx, prim_gray, gain_map)
        if gain_comp else [1.0] * len(used_indices)
    )

    # Pass 2（局部 ROI）：沿 Voronoi 接缝做 ~seam_px 窄带高斯羽化融合，重叠区内部保持单瓦片高锐度。
    sigma_d = max(1e-3, float(seam_px) / max(1.0, 0.5 * float(min(tw, th))))
    inv_sig = 1.0 / sigma_d
    acc = np.zeros((ch, cw, 3), dtype=np.float32)
    w_acc = np.zeros((ch, cw), dtype=np.float32)
    for k, (s_idx, roi, d_src, g_src) in enumerate(zip(used_indices, rois, dist_srcs, grays)):
        if roi is None:
            continue
        x0, y0, rw, rh, m_loc = roi
        dw = cv2.warpAffine(d_src, m_loc, (rw, rh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(99.0,))
        vw = cv2.warpAffine(val_src, m_loc, (rw, rh), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT) > 0.5
        dd = np.maximum(0.0, dw - min_dist[y0 : y0 + rh, x0 : x0 + rw]) * inv_sig
        active = vw & (dd <= 3.5)
        if not np.any(active):
            continue
        src_im = strips[s_idx].astype(np.float32)
        tg = float(tile_gains[k])
        if gain_map is not None or abs(tg - 1.0) > 1e-3:
            # 按三通道最大值而非灰度做软肩滚降，防止冷白雪地 B 通道/暖沙滩 R 通道增益后截断到 255。
            peak_ch = np.max(src_im, axis=2) if src_im.ndim == 3 else (g_src if g_src.size else src_im)
            roll = np.clip((242.0 - peak_ch) * (1.0 / 84.0), 0.0, 1.0)
            raw_g = (gain_map * tg) if gain_map is not None else np.full_like(peak_ch, tg)
            eff_gain = np.where(raw_g > 1.0, 1.0 + (raw_g - 1.0) * roll, raw_g)
            src_im = np.clip(src_im * eff_gain[:, :, None], 0.0, 255.0)
        im_w = cv2.warpAffine(src_im, m_loc, (rw, rh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0.0, 0.0, 0.0))
        ef_w = cv2.warpAffine(edge_fade_src, m_loc, (rw, rh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        wt = np.where(active, np.exp(-(dd * dd)) * np.maximum(1e-4, ef_w), 0.0).astype(np.float32)
        acc[y0 : y0 + rh, x0 : x0 + rw] += im_w * wt[:, :, None]
        w_acc[y0 : y0 + rh, x0 : x0 + rw] += wt

    pano = np.where(w_acc[:, :, None] > 1e-6, acc / np.maximum(w_acc[:, :, None], 1e-6), 0.0).clip(0, 255).astype(np.uint8)
    return (pano, shifted, min_x, min_y)


__all__ = ["_fit_radial_gain_map", "blend_rigid_tiles"]

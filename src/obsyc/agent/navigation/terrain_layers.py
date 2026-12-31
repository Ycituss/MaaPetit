"""全景像素 -> 地形层掩膜 / 对象掩膜编解码（从 `weighted_grid.py` 抽出）。

为什么单独一个文件：这一层只跟"图像长什么样"有关（水面/木桥/矮崖/陡崖的颜色与亮度骤降判据，
以及建筑掩膜的 base64+zlib 打包），和"哪一格能不能走、走一步多少钱"（`terrain_cost.py`）
以及"怎么搜"（`weighted_grid.py`）是三件不同的事。混在一个 800 行文件里，
既压着 `weighted_grid.py` 的行数上限，也让任何一处改动都要读懂全部。

判据来源：`#102` 实机量化——悬崖严禁用绝对亮度（右侧暗角雪地与悬崖绝对亮度重叠），
必须用双尺度局部垂直相对亮度骤降 `dL >= 24`；木桥先于水域打通（`cost=1.0`）；
宽河经深水核心测地膨胀，防岸边误标成可跳窄河。
"""
from __future__ import annotations

from collections.abc import Sequence
import base64
import math
from typing import TYPE_CHECKING, Any
import zlib

import cv2
import numpy as np

from obsyc.agent.img_types import Frame, MaskBool, U8Array
from .terrain_cost import (
    TERRAIN_BRIDGE, TERRAIN_BUILDING, TERRAIN_CLIFF_1, TERRAIN_CLIFF_HIGH, TERRAIN_FLAT,
    TERRAIN_RIVER_NARROW, TERRAIN_TREE_TRUNK, TERRAIN_WATER_DEEP, _apply_hazard_soft_buffer,
)


if TYPE_CHECKING:
    from .weighted_grid import WeightedTraversableGrid


_MASK_MAX_SIDE: int = 64


def _iter_bbox(obj: Any) -> tuple[int, int, int, int] | None:
    bb = obj.get("bbox") if isinstance(obj, dict) else getattr(obj, "bbox", None)
    if bb is not None and len(bb) == 4:
        return (int(bb[0]), int(bb[1]), int(bb[2]), int(bb[3]))
    if isinstance(obj, Sequence) and len(obj) == 4:
        return (int(obj[0]), int(obj[1]), int(obj[2]), int(obj[3]))
    return None


def encode_building_mask(mask: MaskBool | Frame) -> dict[str, Any] | None:
    """base64+zlib 打包二值掩膜（<=64x64），单栋仅数百字节，避免 objects.json 膨胀。"""
    m = (np.asarray(mask) > 0).astype(np.uint8)
    if m.ndim != 2 or m.size == 0:
        return None
    bits = np.packbits(m.reshape(-1))
    return {"w": int(m.shape[1]), "h": int(m.shape[0]), "z": base64.b64encode(zlib.compress(bits.tobytes(), 9)).decode("ascii")}


def decode_building_mask(value: Any) -> U8Array | None:
    """解析 `BuildingObject.mask`（ndarray）或 `to_dict()` 的压缩掩膜；非法/旧数据返回 None。"""
    if isinstance(value, np.ndarray):
        return (value > 0).astype(np.uint8) if value.ndim == 2 else None
    if not isinstance(value, dict):
        return None
    try:
        hh, ww = int(value["h"]), int(value["w"])
        bits = np.frombuffer(zlib.decompress(base64.b64decode(str(value["z"]))), dtype=np.uint8)
        flat = np.unpackbits(bits)[: hh * ww]
    except (KeyError, TypeError, ValueError, zlib.error):
        return None
    return flat.reshape(hh, ww) if hh > 0 and ww > 0 and flat.size == hh * ww else None


def capture_building_mask(mask_local: MaskBool | Frame, x: int, y: int) -> tuple[U8Array | None, tuple[tuple[float, float], ...] | None]:
    """降采样掩膜（<=64x64）+ bbox 绝对坐标外凸包，供只封前景像素的紧凑栅格化使用。"""
    m = (np.asarray(mask_local) > 0).astype(np.uint8)
    if m.ndim != 2 or m.size == 0:
        return None, None
    mh, mw = m.shape
    step = max(1, int(math.ceil(max(mh, mw) / _MASK_MAX_SIDE)))
    small = m if step == 1 else (cv2.resize(m * 255, (max(1, mw // step), max(1, mh // step)), interpolation=cv2.INTER_AREA) >= 140).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return small, None
    hull = cv2.convexHull(max(cnts, key=cv2.contourArea))
    approx = cv2.approxPolyDP(hull, max(1.0, 0.012 * cv2.arcLength(hull, True)), True).reshape(-1, 2)
    return small, tuple((float(x + px), float(y + py)) for px, py in approx[:12])


def _extract_water_and_bridge(
    hsv: Frame,
    lab_u8: Frame,
    *,
    bldg_mask: MaskBool | None = None,
    valid_mask: MaskBool | None = None,
) -> tuple[MaskBool, MaskBool]:
    """检测青绿河流、深蓝/暗外海、受限测地补全的瀑布暗水面与棕色木桥（显式打通木桥并保护建筑）。"""
    hh, ss, vv = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    ll, aa, bb = lab_u8[:, :, 0], lab_u8[:, :, 1], lab_u8[:, :, 2]
    k3 = np.ones((3, 3), dtype=np.uint8)
    non_bldg = (~bldg_mask) if (bldg_mask is not None and bldg_mask.shape == hh.shape) else np.ones(hh.shape, dtype=bool)
    val_ok = valid_mask if (valid_mask is not None and valid_mask.shape == hh.shape) else np.ones(hh.shape, dtype=bool)
    # 河流高饱和 (S>=122, A<=116，排除极亮中低饱和雪地蓝影/青屋顶 V>=210 & S<185)
    # + 外圈深蓝/暗海面（暗海 V<=145 & S>=165，亮海 V<=185 & S>=195，排除内陆中亮悬崖蓝影 H≈106,S≈166,V≈165）。
    river_raw = (hh >= 72) & (hh <= 122) & (ss >= 122) & (vv >= 45) & (aa <= 116) & (~((vv >= 210) & (ss < 185))) & non_bldg
    deep_ocean = (
        (hh >= 92) & (hh <= 125) & (vv >= 8) & (aa <= 130) & val_ok & non_bldg
        & (((ss >= 165) & (vv <= 145)) | ((ss >= 195) & (vv <= 185)))
    )
    water_raw = (river_raw | deep_ocean).astype(np.uint8)
    water_raw = cv2.morphologyEx(cv2.morphologyEx(water_raw, cv2.MORPH_CLOSE, k3), cv2.MORPH_OPEN, k3)
    brown_raw = cv2.morphologyEx(
        ((hh >= 9) & (hh <= 26) & (ss >= 68) & (vv >= 72) & (aa >= 122) & (bb >= 138)).astype(np.uint8),
        cv2.MORPH_CLOSE, k3,
    )

    bridge_mask = np.zeros_like(water_raw, dtype=bool)
    if np.any(water_raw) and np.any(brown_raw):
        water_near = cv2.dilate(water_raw, np.ones((11, 11), dtype=np.uint8)) > 0
        h_img, w_img = water_raw.shape
        n_cc, lbl, st, _ = cv2.connectedComponentsWithStats(brown_raw, connectivity=8)
        for i in range(1, n_cc):
            x, y, bw, bh, area = (int(st[i, c]) for c in range(5))
            if not (36 <= area <= 8000):
                continue
            sub_cm = lbl[y : y + bh, x : x + bw] == i
            near_ratio = float(np.mean(water_near[y : y + bh, x : x + bw][sub_cm]))
            if near_ratio < 0.30 or float(np.median(ss[y : y + bh, x : x + bw][sub_cm])) < 75.0:
                continue
            top_w = bool(np.any(water_raw[max(0, y - 6) : y, x : x + bw]))
            bot_w = bool(np.any(water_raw[y + bh : min(h_img, y + bh + 6), x : x + bw]))
            lft_w = bool(np.any(water_raw[y : y + bh, max(0, x - 6) : x]))
            rgt_w = bool(np.any(water_raw[y : y + bh, x + bw : min(w_img, x + bw + 6)]))
            ar = max(bw, bh) / float(max(1, min(bw, bh)))
            if (top_w and bot_w) or (lft_w and rgt_w) or (ar >= 1.8 and near_ratio >= 0.55):
                bridge_mask[y : y + bh, x : x + bw] |= sub_cm

    if np.any(bridge_mask):
        bridge_mask = cv2.dilate(bridge_mask.astype(np.uint8), np.ones((5, 5), dtype=np.uint8)) > 0

    # D 区阶梯瀑布/阴影暗水面受限测地生长（16 步），保护真木桥与东侧青屋 (H≈86 & bldg_mask)。
    grown = ((water_raw > 0) & (~bridge_mask)).astype(np.uint8)
    cand_w = (val_ok & non_bldg & (~bridge_mask) & (hh >= 90) & (hh <= 116) & (ss >= 65) & (vv >= 20)
              & (ll <= 185) & (aa <= 123)).astype(np.uint8)
    if np.any(grown) and np.any(cand_w):
        for _ in range(16):
            nxt = grown | (cv2.dilate(grown, k3).astype(np.uint8, copy=False) & cand_w)
            if np.array_equal(nxt, grown):
                break
            grown = nxt
    return ((grown > 0) & (~bridge_mask), bridge_mask)


def _split_narrow_and_wide_water(
    water_mask: MaskBool,
    max_jump_river_px: float,
    *,
    cliff_mask: MaskBool | None = None,
    single_tier_px: float = 9.0,
    valid_mask: MaskBool | None = None,
) -> tuple[MaskBool, MaskBool]:
    """分离可跳窄河（`<= max_jump_river_px`）与宽河/深海/瀑布（`cost=inf`）。

    - 对图像四边及 `~valid_mask` 裁切边外延水域，防止宽河端头被 `distanceTransform` 误判窄河；
    - 紧邻悬崖的水域（瀑布跌水/唇边）以及夹在宽河之间的短缩颈统一归入宽水/不可跳集合。
    """
    if not np.any(water_mask):
        return (np.zeros_like(water_mask, dtype=bool), np.zeros_like(water_mask, dtype=bool))
    wu8 = water_mask.astype(np.uint8)
    half_w = max(1.0, float(max_jump_river_px) * 0.5)
    pad = max(2, int(math.ceil(half_w * 1.25)))
    k3 = np.ones((3, 3), dtype=np.uint8)

    # 在 ~valid_mask 边界外延贴边水域，避免梯形拉正斜边截断宽河产生假窄河。
    dt_src = wu8.copy()
    if valid_mask is not None and valid_mask.shape == water_mask.shape:
        invalid = (~valid_mask).astype(np.uint8)
        if np.any(invalid):
            ext = wu8.copy()
            for _ in range(pad):
                nxt = ext | (cv2.dilate(ext, k3).astype(np.uint8, copy=False) & invalid)
                if np.array_equal(nxt, ext):
                    break
                ext = nxt
            dt_src = ext

    padded = cv2.copyMakeBorder(dt_src, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    dist_full = cv2.distanceTransform(padded, cv2.DIST_L2, 5)
    dist = dist_full[pad : pad + water_mask.shape[0], pad : pad + water_mask.shape[1]]
    deep_core = (dist > half_w) & water_mask

    wide = deep_core.astype(np.uint8)
    if np.any(wide):
        for _ in range(max(2, int(math.ceil(half_w * 1.35)))):
            nxt = cv2.dilate(wide, k3).astype(np.uint8, copy=False) & wu8
            if np.array_equal(nxt, wide):
                break
            wide = nxt
    wide_bool = wide > 0

    # 紧贴悬崖线的水域属于瀑布落差区，严禁标为可跳窄河。
    if cliff_mask is not None and np.any(cliff_mask):
        k_wf = max(7, int(round(single_tier_px * 1.6)) | 1)
        cliff_near = cv2.dilate(cliff_mask.astype(np.uint8), np.ones((k_wf, k_wf), dtype=np.uint8)) > 0
        wide_bool |= water_mask & cliff_near

    narrow_bool = water_mask & (~wide_bool)
    if np.any(narrow_bool) and np.any(wide_bool):
        # 将两端接壤宽水/瀑布的短缩颈（或贴宽水极小残片）归并回 wide_bool，防止 A* 钻缝跳瀑布。
        n_w, w_lbl = cv2.connectedComponents(wide_bool.astype(np.uint8), connectivity=8)
        del n_w
        n_n, n_lbl, n_st, _ = cv2.connectedComponentsWithStats(narrow_bool.astype(np.uint8), connectivity=8)
        max_neck_span = max_jump_river_px * 2.2
        for i in range(1, n_n):
            x, y, bw, bh, area = (int(n_st[i, c]) for c in range(5))
            x0, y0 = max(0, x - 1), max(0, y - 1)
            x1, y1 = min(water_mask.shape[1], x + bw + 1), min(water_mask.shape[0], y + bh + 1)
            sub_cc = (n_lbl[y0:y1, x0:x1] == i).astype(np.uint8)
            touch = cv2.dilate(sub_cc, k3) > 0
            touch_ids = set(np.unique(w_lbl[y0:y1, x0:x1][touch]).tolist()) - {0}
            if len(touch_ids) >= 2 and min(bw, bh) <= max_neck_span:
                wide_bool[y0:y1, x0:x1] |= n_lbl[y0:y1, x0:x1] == i
            elif len(touch_ids) == 1 and area <= int(max_jump_river_px * 6.0):
                wide_bool[y0:y1, x0:x1] |= n_lbl[y0:y1, x0:x1] == i
        narrow_bool = water_mask & (~wide_bool)

    return (narrow_bool, wide_bool)


def _measure_vertical_run_heights(mask: MaskBool) -> Frame:
    h, w = mask.shape
    out = np.zeros((h, w), dtype=np.int16)
    for c in range(w):
        col = mask[:, c]
        if not np.any(col):
            continue
        diff = np.diff(np.concatenate(([False], col, [False])).astype(np.int8))
        for s, e in zip(np.flatnonzero(diff == 1), np.flatnonzero(diff == -1)):
            out[s:e, c] = int(e - s)
    return out


def _detect_cliffs_relative(
    lab_u8: Frame, hsv: Frame, exclude_mask: MaskBool,
    *, single_tier_px: float = 9.0, cliff_dl_thresh: float = 24.0,
) -> tuple[MaskBool, MaskBool]:
    """四向相对亮度骤降检测：垂直 1 层矮崖 / 2 层+ 陡崖 + 水平冷蓝/亮蓝竖直侧崖（免疫暗角与暖米广场）。"""
    h, w = lab_u8.shape[:2]
    hh, ss = hsv[:, :, 0], hsv[:, :, 1]
    ll, aa, bb = lab_u8[:, :, 0], lab_u8[:, :, 1], lab_u8[:, :, 2]
    l_f = cv2.blur(ll.astype(np.float32), (5, 1))
    # 排除暖米灰亮广场平地面（如 F 区广场北沿），防浅色地砖阴影/接缝误标陡崖。
    warm_flat = (hh <= 26) & (bb >= 130) & (ll >= 115)

    def _refs(shift_px: int, band: int) -> tuple[Frame, Frame]:
        sh = max(1, min(h - 1, int(shift_px)))
        vavg = cv2.blur(l_f, (1, max(1, int(band))))
        abv, bel = l_f.copy(), l_f.copy()
        abv[sh:, :] = vavg[: h - sh, :]
        bel[: h - sh, :] = vavg[sh:, :]
        return (abv, bel)

    d1 = max(2, int(round(single_tier_px * 0.45)))
    d2 = max(d1 + 2, int(round(single_tier_px * 1.35)))
    abv_s, bel_s = _refs((d1 + d2) // 2, d2 - d1 + 1)
    abv_l, bel_l = _refs(int(round(single_tier_px * 2.1)), max(3, int(round(single_tier_px * 0.8))))
    dl_up = np.maximum(abv_s, abv_l) - l_f
    dl_dn = np.maximum(bel_s, bel_l) - l_f

    thr = float(cliff_dl_thresh)
    dark_band = (
        (~exclude_mask) & (~warm_flat) & (ss <= 68)
        & (((dl_up >= thr) & (dl_dn >= thr * 0.38)) | ((dl_dn >= thr) & (dl_up >= thr * 0.38)) | (dl_up >= thr * 1.55))
    )
    n_cc, lbl, st, _ = cv2.connectedComponentsWithStats(dark_band.astype(np.uint8), connectivity=8)
    min_cc = max(10, int(round(single_tier_px * 1.5)))
    keep_cc = np.zeros(n_cc, dtype=bool)
    if n_cc > 1:
        keep_cc[1:] = st[1:, cv2.CC_STAT_AREA] >= min_cc
    cleaned = keep_cc[lbl]

    # 水平相对降亮侧崖分支：捕获朝东/朝西高饱和亮蓝/灰蓝竖直侧崖（实测 S=72..168，严格免疫暗角 dl_horz<=9）。
    l_v5 = cv2.blur(ll.astype(np.float32), (1, 5))
    sh_h = max(4, min(max(1, w - 1), int(round(single_tier_px * 1.33))))
    havg = cv2.blur(l_v5, (9, 1))
    l_ref, r_ref = l_v5.copy(), l_v5.copy()
    if w > sh_h:
        l_ref[:, sh_h:] = havg[:, :-sh_h]
        r_ref[:, :-sh_h] = havg[:, sh_h:]
    dl_horz = np.maximum(l_ref - l_v5, r_ref - l_v5)
    side_raw = ((~exclude_mask) & (~warm_flat) & (dl_horz >= 20.0) & (ll < 200)
                & (hh >= 102) & (hh <= 136) & (ss >= 68) & (aa >= 124) & (bb <= 116))
    side_clean = np.zeros_like(side_raw, dtype=bool)
    if np.any(side_raw):
        ns, ls, sst, _ = cv2.connectedComponentsWithStats(side_raw.astype(np.uint8), connectivity=8)
        if ns > 1:
            keep_s = np.zeros(ns, dtype=bool)
            keep_s[1:] = (
                (sst[1:, cv2.CC_STAT_AREA] >= 80)
                & (sst[1:, cv2.CC_STAT_WIDTH] >= 7)
                & (sst[1:, cv2.CC_STAT_HEIGHT] >= 14)
            )
            side_clean = keep_s[ls]

    if not np.any(cleaned) and not np.any(side_clean):
        return (np.zeros_like(dark_band, dtype=bool), np.zeros_like(dark_band, dtype=bool))
    # single_tier_px=9.0 时阈值 ≈11px：保住 1 层矮崖 (A 区 vrun p50=3/p90=8)，将 2 层+ 陡崖 (U 形南面/E/C) 升为 CliffH。
    v_thr = max(3.0, float(single_tier_px) * 1.225)
    cliff_high = (cleaned & (_measure_vertical_run_heights(cleaned) > v_thr)) | side_clean
    return (cleaned & (~cliff_high), cliff_high)


def _downsample_ratio(mask: MaskBool, gh: int, gw: int, res: int) -> Frame:
    h, w = mask.shape
    arr = mask.astype(np.float32)
    if gh * res > h or gw * res > w:
        arr = np.pad(arr, ((0, gh * res - h), (0, gw * res - w)), mode="constant", constant_values=0.0)
    return arr.reshape(gh, res, gw, res).mean(axis=(1, 3))



def build_weighted_grid_from_panorama(
    pano_rect_bgr: Frame, *, buildings: Sequence[Any] = (), trees: Sequence[Any] = (),
    resolution_px: int = 6, max_jump_river_px: float = 26.0, single_tier_px: float = 9.0,
    cliff_dl_thresh: float = 24.0, cliff_cost: float = 2.5, narrow_river_cost: float = 3.5,
    valid_mask: MaskBool | Frame | None = None,
) -> WeightedTraversableGrid:
    """从透视拉正后的正北全景图构建加权可行走栅格。"""
    # 延迟导入：容器类定义在 `weighted_grid.py`，顶部导入会形成循环。
    from .weighted_grid import WeightedTraversableGrid

    if pano_rect_bgr is None or getattr(pano_rect_bgr, "ndim", 0) != 3 or pano_rect_bgr.size == 0:
        raise ValueError("pano_rect_bgr must be non-empty 3-channel BGR image")
    h, w = pano_rect_bgr.shape[:2]
    res = max(2, int(resolution_px))
    gh, gw = int(math.ceil(h / float(res))), int(math.ceil(w / float(res)))
    hsv = cv2.cvtColor(pano_rect_bgr, cv2.COLOR_BGR2HSV)
    lab_u8 = cv2.cvtColor(pano_rect_bgr, cv2.COLOR_BGR2LAB)

    bldg_mask = np.zeros((h, w), dtype=bool)
    trunk_mask = np.zeros((h, w), dtype=bool)
    obj_exclude = np.zeros((h, w), dtype=bool)
    for b in buildings:
        bb = _iter_bbox(b)
        if bb is None:
            continue
        bx, by, bw, bh = bb
        x0, y0, x1, y1 = max(0, bx - 2), max(0, by - 2), min(w, bx + bw + 2), min(h, by + bh + 2)
        raw_mask = b.get("mask") if isinstance(b, dict) else getattr(b, "mask", None)
        fg = decode_building_mask(raw_mask)
        if fg is not None and fg.size > 0 and bw > 0 and bh > 0:
            # 有掩膜时只封真实前景并向外膨胀 2 px，L 形建筑外接框内的空白角落保持可通行。
            up = cv2.resize((fg > 0).astype(np.uint8), (bw, bh), interpolation=cv2.INTER_NEAREST)
            canvas = np.zeros((bh + 4, bw + 4), dtype=np.uint8)
            canvas[2 : 2 + bh, 2 : 2 + bw] = up
            canvas = cv2.dilate(canvas, np.ones((5, 5), dtype=np.uint8))
            cx0, cy0 = x0 - (bx - 2), y0 - (by - 2)
            bldg_mask[y0:y1, x0:x1] |= canvas[cy0 : cy0 + (y1 - y0), cx0 : cx0 + (x1 - x0)] > 0
        else:
            bldg_mask[y0:y1, x0:x1] = True
        obj_exclude[max(0, y0 - 4) : min(h, y1 + 10), max(0, x0 - 3) : min(w, x1 + 3)] = True

    for t in trees:
        if (isinstance(t, dict) and t.get("removed")) or getattr(t, "removed", False):
            continue
        bb = _iter_bbox(t)
        tx = float(t["x"]) if isinstance(t, dict) and "x" in t else float(getattr(t, "x", 0.0))
        ty = float(t["y"]) if isinstance(t, dict) and "y" in t else float(getattr(t, "y", 0.0))
        if bb is not None and bb[2] > 0 and bb[3] > 0:
            bx, by, bw, bh = bb
            obj_exclude[max(0, by - 2) : min(h, by + bh + max(8, bh // 2)), max(0, bx - 3) : min(w, bx + bw + 3)] = True
            rad = max(3, min(int(round(res * 1.8)), int(round(min(bw, bh) * 0.28))))
        else:
            rad = max(2, res // 2)
        ix, iy = int(round(tx)), int(round(ty))
        trunk_mask[max(0, iy - rad) : min(h, iy + rad + 1), max(0, ix - rad) : min(w, ix + rad + 1)] = True

    valid_bool = ((np.asarray(valid_mask) > 0) if (valid_mask is not None
                   and getattr(valid_mask, "shape", None) == (h, w)) else None)
    water_clean, bridge_mask = _extract_water_and_bridge(hsv, lab_u8, bldg_mask=bldg_mask, valid_mask=valid_bool)
    cliff_exclude = obj_exclude | water_clean | bridge_mask
    if valid_bool is not None:
        cliff_exclude = cliff_exclude | (~valid_bool)
    cliff_1, cliff_high = _detect_cliffs_relative(
        lab_u8, hsv, cliff_exclude, single_tier_px=single_tier_px, cliff_dl_thresh=cliff_dl_thresh)
    narrow_water, wide_water = _split_narrow_and_wide_water(
        water_clean, max_jump_river_px, cliff_mask=(cliff_1 | cliff_high),
        single_tier_px=single_tier_px, valid_mask=valid_bool)

    cost = np.ones((gh, gw), dtype=np.float32)
    jump = np.zeros((gh, gw), dtype=np.uint8)
    tcode = np.full((gh, gw), TERRAIN_FLAT, dtype=np.uint8)

    # 按优先级自低到高覆写；木桥最后写入，确保最高优先级打通水域。
    layers: tuple[tuple[MaskBool, float, float, int, int], ...] = (
        (cliff_1, 0.20, float(cliff_cost), 1, TERRAIN_CLIFF_1),
        (narrow_water, 0.25, float(narrow_river_cost), 1, TERRAIN_RIVER_NARROW),
        (cliff_high, 0.25, float("inf"), 0, TERRAIN_CLIFF_HIGH),
        (wide_water, 0.30, float("inf"), 0, TERRAIN_WATER_DEEP),
        (trunk_mask, 0.22, float("inf"), 0, TERRAIN_TREE_TRUNK),
        (bldg_mask, 0.22, float("inf"), 0, TERRAIN_BUILDING),
        (bridge_mask, 0.18, 1.0, 0, TERRAIN_BRIDGE),
    )
    for mask_px, min_ratio, c_val, j_val, code_val in layers:
        hit = _downsample_ratio(mask_px, gh, gw, res) >= min_ratio
        cost[hit] = c_val
        jump[hit] = j_val
        tcode[hit] = code_val

    if valid_mask is not None and getattr(valid_mask, "shape", None) == (h, w):
        invalid = _downsample_ratio(np.asarray(valid_mask) > 0, gh, gw, res) < 0.45
        cost[invalid] = np.inf
        jump[invalid] = 0

    _apply_hazard_soft_buffer(cost, jump, tcode, edge_cost=2.8, ring2_cost=1.45, corridor_cost=5.0)

    return WeightedTraversableGrid(
        cost=cost, jump_mask=jump, terrain_code=tcode, resolution_px=res, pano_w=w, pano_h=h,
        meta={
            "max_jump_river_px": float(max_jump_river_px), "single_tier_px": float(single_tier_px),
            "cliff_dl_thresh": float(cliff_dl_thresh),
            "bridge_cells": int(np.count_nonzero(tcode == TERRAIN_BRIDGE)),
            "cliff_1_cells": int(np.count_nonzero(tcode == TERRAIN_CLIFF_1)),
            "cliff_high_cells": int(np.count_nonzero(tcode == TERRAIN_CLIFF_HIGH)),
            "narrow_river_cells": int(np.count_nonzero(tcode == TERRAIN_RIVER_NARROW)),
            "deep_water_cells": int(np.count_nonzero(tcode == TERRAIN_WATER_DEEP)),
        },
    )



__all__ = [
    "_detect_cliffs_relative", "_downsample_ratio", "_extract_water_and_bridge", "_iter_bbox",
    "_split_narrow_and_wide_water", "capture_building_mask", "decode_building_mask",
    "build_weighted_grid_from_panorama", "encode_building_mask",
]

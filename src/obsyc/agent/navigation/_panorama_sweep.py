"""2D 全岛 `M` 地图自适应四边见海蛇形扫图、边角防早停与外露边缘陆地覆盖统计。"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import cv2
import numpy as np

from obsyc.agent.img_types import Frame

_STOP_REASON_ZH: dict[str, str] = {
    "ocean_reached": "见海",
    "physical_edge": "物理尽头",
    "max_rows_limit": "达行上限",
    "aborted": "中止",
    "fixed_grid": "固定网格",
}
_SIDE_ZH: tuple[tuple[str, str], ...] = (("top", "北"), ("bottom", "南"), ("left", "西"), ("right", "东"))


def border_land_ratio(strip_bgr: Frame, side: str, *, band_px: int = 28) -> float:
    """计算视口外边沿 `band_px` 有效非黑像素中的非海洋陆地占比（含深暗外海归类）。"""
    if strip_bgr is None or getattr(strip_bgr, "ndim", 0) != 3 or strip_bgr.shape[2] < 3:
        return 0.0
    h, w = strip_bgr.shape[:2]
    if min(h, w) < 16:
        return 0.0
    bp = max(4, min(int(band_px), min(h, w) // 3))
    pad = 2 if min(h, w) >= 32 else 0
    if side == "bottom":
        roi = strip_bgr[max(0, h - pad - bp) : h - pad, pad : w - pad]
    elif side == "top":
        roi = strip_bgr[pad : pad + bp, pad : w - pad]
    elif side == "left":
        roi = strip_bgr[pad : h - pad, pad : pad + bp]
    elif side == "right":
        roi = strip_bgr[pad : h - pad, max(0, w - pad - bp) : w - pad]
    else:
        return 0.0
    valid = np.max(roi, axis=2) > 8
    n_val = int(np.count_nonzero(valid))
    if n_val < 32:
        return 0.0
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    h_c, s_c, v_c = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    # 兼容强径向暗角下的深暗外海（t00/01/02/28/29 实测 V<=48, S∈[100..134]），防误计为陆地。
    ocean = ((h_c >= 80) & (h_c <= 126) & (s_c >= 135)) | ((h_c >= 85) & (h_c <= 126) & (v_c <= 48) & (s_c >= 100))
    return float(np.count_nonzero(valid & (~ocean))) / float(n_val)


def compute_outer_border_land_ratios(
    tiles: Sequence[Frame],
    grid_coords: Sequence[tuple[int, int]],
    crop_fn: Callable[[Frame], Frame],
    *,
    band_px: int = 28,
) -> dict[str, float]:
    """按每行最左/最右与每列最上/最下的真实外露瓦片统计四边最大陆地占比。

    按逐行/逐列极值而非全局单一极值计算，避免底行单块突出瓦片（如 `t15`）遮蔽上行阶梯缺口。
    """
    n = min(len(tiles), len(grid_coords))
    if n <= 0:
        return {"top": 0.0, "bottom": 0.0, "left": 0.0, "right": 0.0}
    row_min_c: dict[int, tuple[int, int]] = {}
    row_max_c: dict[int, tuple[int, int]] = {}
    col_min_r: dict[int, tuple[int, int]] = {}
    col_max_r: dict[int, tuple[int, int]] = {}
    for i in range(n):
        r, c = int(grid_coords[i][0]), int(grid_coords[i][1])
        if r not in row_min_c or c < row_min_c[r][0]:
            row_min_c[r] = (c, i)
        if r not in row_max_c or c > row_max_c[r][0]:
            row_max_c[r] = (c, i)
        if c not in col_min_r or r < col_min_r[c][0]:
            col_min_r[c] = (r, i)
        if c not in col_max_r or r > col_max_r[c][0]:
            col_max_r[c] = (r, i)

    strip_cache: dict[int, Frame] = {}

    def _ratio(idx: int, side: str) -> float:
        st = strip_cache.get(idx)
        if st is None:
            st = crop_fn(tiles[idx])
            strip_cache[idx] = st
        return border_land_ratio(st, side, band_px=band_px)

    return {
        "top": round(max((_ratio(i, "top") for _, i in col_min_r.values()), default=0.0), 4),
        "bottom": round(max((_ratio(i, "bottom") for _, i in col_max_r.values()), default=0.0), 4),
        "left": round(max((_ratio(i, "left") for _, i in row_min_c.values()), default=0.0), 4),
        "right": round(max((_ratio(i, "right") for _, i in row_max_c.values()), default=0.0), 4),
    }


def format_coverage_summary(meta: dict[str, Any], *, thresh: float = 0.12) -> str:
    """将 `border_land_ratios` 与 `south_stop_reason` 格式化为简洁中文覆盖状态。"""
    ratios = meta.get("border_land_ratios")
    if not isinstance(ratios, dict) or not ratios:
        return ""
    s_reason = str(meta.get("south_stop_reason") or "")
    missing: list[str] = []
    for key, label in _SIDE_ZH:
        val = float(ratios.get(key, 0.0) or 0.0)
        if val >= float(thresh):
            if key == "bottom" and s_reason in _STOP_REASON_ZH and s_reason != "ocean_reached":
                missing.append(f"{label}({val:.2f},{_STOP_REASON_ZH[s_reason]})")
            else:
                missing.append(f"{label}({val:.2f})")
    return "覆盖=四边见海" if not missing else ("未见海=" + "、".join(missing))


def sweep_2d_grid_adaptive(
    runtime: Any,
    initial_cur: Frame,
    *,
    rows: int,
    cols: int,
    anchor_nw: bool,
    half_h: int,
    half_v: int,
    max_rows: int = 12,
    max_cols: int = 8,
    crop_fn: Callable[[Frame], Frame],
    still_open: Callable[[Frame], bool],
    unchanged_fn: Callable[[Frame, Frame], bool],
    land_thresh: float = 0.12,
    corner_retry_thresh: float = 0.14,
    band_px: int = 28,
) -> tuple[list[Frame], list[tuple[int, int] | None], list[tuple[int, int]], int, int, int, str]:
    """全岛自适应蛇形扫图：每行东西扫至见海或尽头，南向循环换行至整行见海或中段触底。

    返回 `(tiles, signs, grid_coords, eff_rows, eff_cols, expanded_tiles, south_stop_reason)`。
    """
    m_rows = max(max(1, int(rows)), min(12, int(max_rows)))
    m_cols = max(max(1, int(cols)), min(8, int(max_cols)))
    base_rows, base_cols = max(1, int(rows)), max(1, int(cols))

    cur = initial_cur
    cur_r, cur_c = 0, 0
    min_c, max_c = 0, 0
    tiles: list[Frame] = [cur]
    signs: list[tuple[int, int] | None] = []
    grid_coords: list[tuple[int, int]] = [(0, 0)]
    captured: dict[tuple[int, int], int] = {(0, 0): 0}
    expanded = 0
    aborted = False
    south_reason = "ocean_reached"

    def _swipe_coords(dr: int, dc: int, hv: int) -> tuple[int, int, int, int]:
        if dc > 0:
            return (640 + half_h, 290, 640 - half_h, 290)
        if dc < 0:
            return (640 - half_h, 290, 640 + half_h, 290)
        if dr > 0:
            return (640, 290 + hv, 640, 290 - hv)
        return (640, 290 - hv, 640, 290 + hv)

    def _move(
        dr: int, dc: int, *, record: bool = True, hv_override: int | None = None,
        sign_override: tuple[int, int] | None = (0, 0),
    ) -> tuple[bool, bool]:
        nonlocal cur, cur_r, cur_c, min_c, max_c, expanded, aborted
        if runtime.stopped:
            aborted = True
            return (False, True)
        hv = half_v if hv_override is None else max(30, min(180, int(hv_override)))
        dur, delay = (320, 0.28) if record else (280, 0.22)
        runtime.swipe(*_swipe_coords(dr, dc, hv), duration_ms=dur, post_delay=delay)
        nxt = runtime.capture()
        if nxt is None or not still_open(nxt):
            aborted = True
            return (False, True)
        if unchanged_fn(cur, nxt):
            return (False, False)
        cur = nxt
        cur_r += dr
        cur_c += dc
        if record and (cur_r, cur_c) not in captured:
            captured[(cur_r, cur_c)] = len(tiles)
            tiles.append(nxt)
            signs.append((dc, dr) if sign_override == (0, 0) else sign_override)
            grid_coords.append((cur_r, cur_c))
            min_c = min(min_c, cur_c)
            max_c = max(max_c, cur_c)
            if not (0 <= cur_r < base_rows and 0 <= cur_c < base_cols):
                expanded += 1
        return (True, False)

    def _walk_to_col(target_c: int, *, record_new: bool = True) -> tuple[bool, bool]:
        while cur_c != target_c:
            sc = 1 if target_c > cur_c else -1
            nxt_key = (cur_r, cur_c + sc)
            rec = bool(record_new) and (nxt_key not in captured)
            moved, is_ab = _move(0, sc, record=rec, sign_override=(sc, 0) if rec else None)
            if is_ab:
                return (False, True)
            if not moved:
                # 尚未到达目标列且外侧仍见陆地时安全重试 1 次，防止单次吞拖导致整行漏拍东/西端。
                side = "right" if sc > 0 else "left"
                if border_land_ratio(crop_fn(cur), side, band_px=band_px) >= land_thresh:
                    moved, is_ab = _move(0, sc, record=rec, sign_override=(sc, 0) if rec else None)
                    if is_ab:
                        return (False, True)
                if not moved:
                    return (False, False)
        return (True, False)

    def _extend_side(dc: int) -> bool:
        side = "right" if dc > 0 else "left"
        while not runtime.stopped:
            nxt_c = cur_c + dc
            if (nxt_c < min_c or nxt_c > max_c) and (max_c - min_c + 1) >= m_cols:
                break
            if border_land_ratio(crop_fn(cur), side, band_px=band_px) < land_thresh:
                break
            rec = (cur_r, nxt_c) not in captured
            moved, is_ab = _move(0, dc, record=rec)
            if is_ab:
                return True
            if not moved:
                break
        return bool(runtime.stopped)

    def _sweep_row(prefer_east: bool, *, skip_init_west: bool = False) -> bool:
        lo_c = min_c
        hi_c = max(max_c, base_cols - 1)
        if cur_c <= lo_c:
            if (not skip_init_west) and _extend_side(-1):
                return True
            reached, is_ab = _walk_to_col(hi_c, record_new=True)
            if is_ab:
                return True
            if reached and _extend_side(1):
                return True
        elif cur_c >= hi_c:
            # 岛屿中段比北端更宽时，先顺手向东扩至见海再回头向西扫回，消除东侧中上段阶梯缺口。
            if _extend_side(1):
                return True
            reached, is_ab = _walk_to_col(lo_c, record_new=True)
            if is_ab:
                return True
            if reached and _extend_side(-1):
                return True
        else:
            # 边角触底回移中间列下移后，先扫更近一端并外扩，再折返扫另一端（跳过已拍列不重复入库）。
            d_west, d_east = cur_c - lo_c, hi_c - cur_c
            first_east = prefer_east if d_west == d_east else (d_east < d_west)
            near_c, far_c = (hi_c, lo_c) if first_east else (lo_c, hi_c)
            near_dc, far_dc = (1, -1) if first_east else (-1, 1)
            ok_n, is_ab = _walk_to_col(near_c, record_new=True)
            if is_ab:
                return True
            if ok_n and _extend_side(near_dc):
                return True
            ok_f, is_ab = _walk_to_col(far_c, record_new=True)
            if is_ab:
                return True
            if ok_f and _extend_side(far_dc):
                return True
        return bool(runtime.stopped)

    # 主循环：基础行 + 无硬次数上限南扩（直至整行见海、物理尽头或 max_rows）。
    while True:
        if _sweep_row(prefer_east=((cur_r % 2) == 0), skip_init_west=(anchor_nw and cur_r == 0)):
            south_reason = "aborted"
            break
        row_items = [
            (c, border_land_ratio(crop_fn(tiles[idx]), "bottom", band_px=band_px))
            for (r, c), idx in captured.items()
            if r == cur_r
        ]
        has_south_land = any(rv >= land_thresh for _, rv in row_items)
        in_base = (cur_r + 1) < base_rows
        r_all = [r for r, _ in grid_coords]
        total_rows = max(r_all) - min(r_all) + 1
        if not in_base:
            if not has_south_land:
                south_reason = "ocean_reached"
                break
            if total_rows >= m_rows:
                south_reason = "max_rows_limit"
                break

        moved_s, is_ab = _move(1, 0, record=True)
        if is_ab:
            south_reason = "aborted"
            break
        if not moved_s:
            # 球面边角卡边防早停：若边角先触底但同行中段底边仍有陆地，先横移回中段列重试，必要时加大步长确认。
            big_hv = min(180, half_v + 40)
            cols_in_row = [c for c, _ in row_items]
            mid_c = 0.5 * (min(cols_in_row) + max(cols_in_row)) if cols_in_row else float(cur_c)
            retry_cands = [c for c, rv in row_items if c != cur_c and rv >= corner_retry_thresh]
            if retry_cands:
                retry_c = min(retry_cands, key=lambda c: (abs(c - mid_c), abs(c - cur_c)))
                orig_c = cur_c
                _, is_ab = _walk_to_col(retry_c, record_new=False)
                if is_ab:
                    south_reason = "aborted"
                    break
                if cur_c != orig_c:
                    moved_s, is_ab = _move(1, 0, record=True, sign_override=None)
                    if is_ab:
                        south_reason = "aborted"
                        break
                    if (not moved_s) and big_hv > half_v:
                        moved_s, is_ab = _move(1, 0, record=True, hv_override=big_hv, sign_override=None)
                        if is_ab:
                            south_reason = "aborted"
                            break
            elif any(c == cur_c and rv >= corner_retry_thresh for c, rv in row_items) and big_hv > half_v:
                moved_s, is_ab = _move(1, 0, record=True, hv_override=big_hv)
                if is_ab:
                    south_reason = "aborted"
                    break
            if not moved_s:
                south_reason = "physical_edge" if has_south_land else "ocean_reached"
                break

    # 北侧兜底回滑（最多追加 1 行；同时检查相邻帧与 tiles[0] 防止触顶空滑）。
    r_all = [r for r, _ in grid_coords]
    top_r = min(r_all)
    top_trunc = any(
        border_land_ratio(crop_fn(tiles[idx]), "top", band_px=band_px) >= land_thresh
        for (r, _), idx in captured.items()
        if r == top_r
    )
    if (not aborted) and (not runtime.stopped) and top_trunc and (max(r_all) - top_r + 1) < m_rows:
        back_ok = True
        while cur_r > top_r and not runtime.stopped:
            prev_cur = cur
            runtime.swipe(640, 290 - half_v, 640, 290 + half_v, duration_ms=280, post_delay=0.22)
            nxt = runtime.capture()
            if nxt is None or not still_open(nxt):
                back_ok = False
                break
            cur = nxt
            cur_r -= 1
            if unchanged_fn(prev_cur, nxt) or unchanged_fn(tiles[0], nxt):
                break
        if back_ok and _move(-1, 0, record=True, sign_override=None)[0]:
            _sweep_row(prefer_east=(cur_c <= min_c))

    r_fin, c_fin = [r for r, _ in grid_coords], [c for _, c in grid_coords]
    return (
        tiles, signs, grid_coords,
        max(r_fin) - min(r_fin) + 1, max(c_fin) - min(c_fin) + 1,
        expanded, south_reason,
    )


def expand_2d_grid_edges(
    runtime: Any,
    cur: Frame,
    tiles: list[Frame],
    signs: list[tuple[int, int] | None],
    grid_coords: list[tuple[int, int]],
    *,
    cur_r: int,
    cur_c: int,
    half_h: int,
    half_v: int,
    max_rows: int = 12,
    max_cols: int = 8,
    crop_fn: Callable[[Frame], Frame],
    still_open: Callable[[Frame], bool],
    unchanged_fn: Callable[[Frame, Frame], bool],
    land_thresh: float = 0.12,
    band_px: int = 28,
) -> tuple[int, int, int]:
    """向后兼容后置外扩入口：对已有基础网格继续南扩至见海/物理尽头或 `max_rows`（上限 12×8）。"""
    added = 0
    m_rows, m_cols = max(1, min(12, int(max_rows))), max(1, min(8, int(max_cols)))
    captured: dict[tuple[int, int], int] = {rc: i for i, rc in enumerate(grid_coords)}

    def _step(dr: int, dc: int, *, hv: int | None = None, sign_ov: tuple[int, int] | None = (0, 0), rec: bool = True) -> bool:
        nonlocal cur, cur_r, cur_c, added
        if runtime.stopped:
            return False
        sv = half_v if hv is None else max(30, min(180, int(hv)))
        coords = (
            (640 + half_h, 290, 640 - half_h, 290) if dc > 0 else
            (640 - half_h, 290, 640 + half_h, 290) if dc < 0 else
            (640, 290 + sv, 640, 290 - sv) if dr > 0 else
            (640, 290 - sv, 640, 290 + sv)
        )
        runtime.swipe(*coords, duration_ms=320 if rec else 280, post_delay=0.28 if rec else 0.22)
        nxt = runtime.capture()
        if nxt is None or not still_open(nxt) or unchanged_fn(cur, nxt):
            return False
        cur = nxt
        cur_r += dr
        cur_c += dc
        if rec and (cur_r, cur_c) not in captured:
            captured[(cur_r, cur_c)] = len(tiles)
            tiles.append(nxt)
            signs.append((dc, dr) if sign_ov == (0, 0) else sign_ov)
            grid_coords.append((cur_r, cur_c))
            added += 1
        return True

    while not runtime.stopped:
        r_vals = [r for r, _ in grid_coords]
        c_vals = [c for _, c in grid_coords]
        mr = max(r_vals)
        row_bt = [(c, border_land_ratio(crop_fn(tiles[i]), "bottom", band_px=band_px)) for (r, c), i in captured.items() if r == mr]
        if (mr - min(r_vals) + 1) >= m_rows or not any(rv >= land_thresh for _, rv in row_bt):
            break
        ok_s = _step(1, 0)
        if not ok_s:
            mid_c = 0.5 * (min(c_vals) + max(c_vals))
            rcands = [c for c, rv in row_bt if c != cur_c and rv >= max(land_thresh, 0.14)]
            if rcands:
                tc = min(rcands, key=lambda c: abs(c - mid_c))
                while cur_c != tc and _step(0, 1 if tc > cur_c else -1, rec=False):
                    pass
                ok_s = _step(1, 0, sign_ov=None) or (min(180, half_v + 40) > half_v and _step(1, 0, hv=min(180, half_v + 40), sign_ov=None))
            if not ok_s:
                break
        go_east = cur_c <= min(c_vals)
        step_dc = 1 if go_east else -1
        for _ in range(max(0, max(c_vals) - min(c_vals))):
            if not _step(0, step_dc):
                break
        side = "right" if go_east else "left"
        while (max(c for _, c in grid_coords) - min(c for _, c in grid_coords) + 1) < m_cols:
            if border_land_ratio(crop_fn(cur), side, band_px=band_px) < land_thresh or not _step(0, step_dc):
                break

    r_all, c_all = [r for r, _ in grid_coords], [c for _, c in grid_coords]
    return (max(r_all) - min(r_all) + 1, max(c_all) - min(c_all) + 1, added)


__all__ = [
    "border_land_ratio",
    "compute_outer_border_land_ratios",
    "expand_2d_grid_edges",
    "format_coverage_summary",
    "sweep_2d_grid_adaptive",
]

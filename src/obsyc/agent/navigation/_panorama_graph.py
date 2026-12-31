"""2D 多父节点图配准与最大连通分量选种（供 `map_panorama.py` 复用，纯函数零 I/O）。

彻底消除单链 `prev_i = used_indices[-1]` 在 `tiles[0]`（如西北角纯海/纯雪）或 `tiles[1]` 失配后
永远卡死在 `0` 导致的级联丢块（`9 进 1`）问题：
1. 在蛇形顺序边与 2D 网格 4 邻域边 `(r±1,c)/(r,c±1)` 上并行注入精确方向先验建双向位移图；
2. 选取最大连通分量（同规模优先更贴近网格中心）作为主全景图；
3. 在主分量内按边置信度降序做最大生成树扩展，并对多条一致父边做置信度加权平均；
4. 对剩余孤立节点做最多 2 轮迭代补充配准（先用网格方向先验，邻接边失败时放宽 `expected_sign=None`）。
"""
from __future__ import annotations

from collections import deque
from collections.abc import Callable, Sequence
import heapq
import math
from typing import Any

import cv2
import numpy as np

from obsyc.agent.img_types import Frame, MaskBool
from ._panorama_rigid import compose_rigid_2x3, invert_rigid_2x3, prepare_rigid_tile_features
from ._panorama_sweep import (
    border_land_ratio, compute_outer_border_land_ratios, expand_2d_grid_edges,
    format_coverage_summary, sweep_2d_grid_adaptive,
)


def _sign(v: int) -> int:
    return 1 if v > 0 else (-1 if v < 0 else 0)


def _connected_components(n: int, adj: list[list[tuple[int, float, float, float]]]) -> list[list[int]]:
    vis = [False] * n
    comps: list[list[int]] = []
    for i in range(n):
        if vis[i]:
            continue
        comp: list[int] = []
        q: deque[int] = deque([i])
        vis[i] = True
        while q:
            u = q.popleft()
            comp.append(u)
            for v, _, _, _ in adj[u]:
                if not vis[v]:
                    vis[v] = True
                    q.append(v)
        comps.append(sorted(comp))
    return comps


def _pick_main_component(comps: list[list[int]], grid_coords: Sequence[tuple[int, int]] | None) -> list[int]:
    if grid_coords:
        coords = grid_coords
        mr = sum(r for r, _ in grid_coords) / float(len(grid_coords))
        mc = sum(c for _, c in grid_coords) / float(len(grid_coords))

        def _center_score(comp: list[int]) -> float:
            return -min(math.hypot(coords[i][0] - mr, coords[i][1] - mc) for i in comp)
    else:
        def _center_score(comp: list[int]) -> float:
            return -float(min(comp))

    return max(comps, key=lambda c: (len(c), round(_center_score(c), 4), -min(c)))


def _expand_component_positions(
    comp: list[int],
    adj: list[list[tuple[int, float, float, float]]],
    *,
    max_abs_x: float,
    max_abs_y: float,
    agree_tol: float,
) -> tuple[dict[int, tuple[float, float]], dict[int, tuple[str, float]]]:
    """在最大连通分量内按置信度优先扩展，并对一致的多父节点预测做加权平均。"""
    comp_set = set(comp)
    seed = max(
        comp,
        key=lambda u: (len(adj[u]), sum(w for v, _, _, w in adj[u] if v in comp_set), -u),
    )
    pos: dict[int, tuple[float, float]] = {seed: (0.0, 0.0)}
    rejected: dict[int, tuple[str, float]] = {}
    heap: list[tuple[float, int]] = []
    for v, _, _, conf in adj[seed]:
        if v in comp_set:
            heapq.heappush(heap, (-conf, v))

    while heap:
        neg_c, v = heapq.heappop(heap)
        if v in pos or v in rejected:
            continue
        # 收集所有已定坐标父节点 u -> v 的位移预测（adj[v] 存 v->u，取反即 u->v）。
        preds: list[tuple[float, float, float]] = []
        for u, dx_vu, dy_vu, conf in adj[v]:
            if u in pos:
                ux, uy = pos[u]
                preds.append((conf, ux - dx_vu, uy - dy_vu))
        if not preds:
            continue
        preds.sort(key=lambda item: item[0], reverse=True)
        best_c, bx, by = preds[0]
        # 仅融合与最高置信度父预测偏差在容差内的一致父边，防止单条弱误配拉偏整块瓦片。
        inliers = [(c, px, py) for c, px, py in preds if math.hypot(px - bx, py - by) <= agree_tol]
        w_sum = sum(max(1e-3, c) for c, _, _ in inliers)
        nx = sum(max(1e-3, c) * px for c, px, _ in inliers) / w_sum
        ny = sum(max(1e-3, c) * py for c, _, py in inliers) / w_sum
        if abs(nx) > max_abs_x or abs(ny) > max_abs_y:
            rejected[v] = ("canvas_bound", round(float(max(best_c, -neg_c)), 3))
            continue
        pos[v] = (nx, ny)
        for nb, _, _, nc in adj[v]:
            if nb in comp_set and nb not in pos and nb not in rejected:
                heapq.heappush(heap, (-nc, nb))
    return (pos, rejected)


def solve_tile_positions_graph(
    strips: Sequence[Frame],
    *,
    estimate_fn: Callable[..., Any],
    expected_signs: Sequence[tuple[int, int] | None] | None = None,
    grid_coords: Sequence[tuple[int, int]] | None = None,
    min_step_px: float,
    max_step_px: float,
    max_cross_px: float,
    max_abs_x: float,
    max_abs_y: float,
    inner_margin_ratio: float,
    zero_ncc_dup_thresh: float,
) -> tuple[list[int], list[tuple[float, float]], list[tuple[int, str, float]]]:
    """基于 2D 多父节点位移图求解瓦片全景坐标 `(used_indices, positions, rejections)`。"""
    n = len(strips)
    if n == 0:
        return ([], [], [])
    if n == 1:
        return ([0], [(0.0, 0.0)], [])

    use_gc = grid_coords if (grid_coords is not None and len(grid_coords) == n) else None
    tw, th = strips[0].shape[1], strips[0].shape[0]
    max_chord = math.hypot(tw, th) * 0.90
    agree_tol = max(24.0, max_chord * 0.09)

    cand_edges: dict[tuple[int, int], tuple[int, int] | None] = {}
    for i in range(1, n):
        # [LOW-1] 若有网格坐标且顺序相邻瓦片曼哈顿距离 != 1（如回滑跨行/折返跳过已拍列），跳过非邻接顺序边。
        if use_gc is not None and (abs(use_gc[i][0] - use_gc[i - 1][0]) + abs(use_gc[i][1] - use_gc[i - 1][1])) != 1:
            continue
        exp = expected_signs[i - 1] if (expected_signs is not None and (i - 1) < len(expected_signs)) else None
        cand_edges[(i - 1, i)] = exp
    if use_gc is not None:
        for u in range(n):
            ru, cu = use_gc[u]
            for v in range(u + 1, n):
                rv, cv = use_gc[v]
                if abs(rv - ru) + abs(cv - cu) == 1 and (u, v) not in cand_edges:
                    cand_edges[(u, v)] = (_sign(cv - cu), _sign(rv - ru))

    adj: list[list[tuple[int, float, float, float]]] = [[] for _ in range(n)]
    fail_info: dict[int, tuple[str, float]] = {}

    def _record_fail(idx: int, reason: str, conf: float) -> None:
        prev = fail_info.get(idx)
        c_r = round(float(conf), 3)
        if prev is None or c_r >= prev[1]:
            fail_info[idx] = (str(reason), c_r)

    for (u, v), exp in cand_edges.items():
        ok_s, bg_dx, bg_dy, conf_s, reason_s = estimate_fn(
            strips[u], strips[v],
            expected_sign=exp,
            min_step_px=min_step_px,
            max_step_px=max_step_px,
            max_cross_px=max_cross_px,
            inner_margin_ratio=inner_margin_ratio,
            zero_ncc_dup_thresh=zero_ncc_dup_thresh,
            return_reason=True,
        )
        if not ok_s:
            _record_fail(v, reason_s, conf_s)
            _record_fail(u, reason_s, conf_s)
            continue
        step_x, step_y = -float(bg_dx), -float(bg_dy)
        if math.hypot(step_x, step_y) < 2.0:
            _record_fail(v, "tiny_step", conf_s)
            continue
        cf = float(conf_s)
        adj[u].append((v, step_x, step_y, cf))
        adj[v].append((u, -step_x, -step_y, cf))

    comps = _connected_components(n, adj)
    main_comp = _pick_main_component(comps, use_gc)
    pos, bound_rej = _expand_component_positions(
        main_comp, adj, max_abs_x=max_abs_x, max_abs_y=max_abs_y, agree_tol=agree_tol,
    )

    # 迭代补充配准孤立/次分量瓦片（最多 2 轮，放宽跨步上限并在直接邻接时放宽方向先验）。
    for _pass in range(2):
        added_any = False
        orphans = [i for i in range(n) if i not in pos and i not in bound_rej]
        if not orphans:
            break
        for o in orphans:
            placed = list(pos.keys())
            if use_gc is not None:
                ro, co = use_gc[o]
                placed.sort(key=lambda u: (abs(use_gc[u][0] - ro) + abs(use_gc[u][1] - co), abs(u - o)))
            else:
                placed.sort(key=lambda u: abs(u - o))
            best_fit: tuple[float, float, float] | None = None
            for u in placed[:6]:
                if use_gc is not None:
                    dr, dc = use_gc[o][0] - use_gc[u][0], use_gc[o][1] - use_gc[u][1]
                    span = max(1, abs(dr) + abs(dc))
                    if span > 3:
                        continue
                    exp_list: tuple[tuple[int, int] | None, ...] = (
                        ((_sign(dc), _sign(dr)), None) if span == 1 else ((_sign(dc), _sign(dr)),)
                    )
                else:
                    span = max(1, abs(o - u))
                    if span > 3:
                        continue
                    exp_list = (None,)
                s_max = max_step_px if span == 1 else min(max_chord, max_step_px * span)
                c_max = max_cross_px if span == 1 else min(max_chord, max_cross_px * span)
                for exp_try in exp_list:
                    ok_s, bg_dx, bg_dy, conf_s, reason_s = estimate_fn(
                        strips[u], strips[o],
                        expected_sign=exp_try,
                        min_step_px=min_step_px,
                        max_step_px=s_max,
                        max_cross_px=c_max,
                        inner_margin_ratio=inner_margin_ratio,
                        zero_ncc_dup_thresh=zero_ncc_dup_thresh,
                        return_reason=True,
                    )
                    if not ok_s:
                        _record_fail(o, reason_s, conf_s)
                        continue
                    sx, sy = -float(bg_dx), -float(bg_dy)
                    if math.hypot(sx, sy) < 2.0:
                        continue
                    nx, ny = pos[u][0] + sx, pos[u][1] + sy
                    if abs(nx) > max_abs_x or abs(ny) > max_abs_y:
                        _record_fail(o, "canvas_bound", conf_s)
                        continue
                    if best_fit is None or float(conf_s) > best_fit[0]:
                        best_fit = (float(conf_s), nx, ny)
                    break
            if best_fit is not None:
                pos[o] = (best_fit[1], best_fit[2])
                added_any = True
        if not added_any:
            break

    used_indices = sorted(pos.keys())
    positions = [pos[i] for i in used_indices]
    rejections: list[tuple[int, str, float]] = []
    for i in range(n):
        if i in pos:
            continue
        if i in bound_rej:
            r, c = bound_rej[i]
        else:
            r, c = fail_info.get(i, ("isolated_tile", 0.0))
        rejections.append((i, r, c))
    return (used_indices, positions, rejections)


def _pick_rigid_seed(
    comp: list[int],
    adj: list[list[tuple[int, Frame, float]]],
    grid_coords: Sequence[tuple[int, int]] | None,
) -> int:
    """选取主分量内最贴近网格中心且连接度/置信度最高的瓦片作为 `angle=0°` 锚点，避免全岛歪斜。"""
    comp_set = set(comp)
    if grid_coords:
        mr = sum(grid_coords[i][0] for i in comp) / float(len(comp))
        mc = sum(grid_coords[i][1] for i in comp) / float(len(comp))
        return max(
            comp,
            key=lambda u: (
                -round(math.hypot(grid_coords[u][0] - mr, grid_coords[u][1] - mc) * 4.0) / 4.0,
                len(adj[u]),
                sum(w for v, _, w in adj[u] if v in comp_set),
                -u,
            ),
        )
    mid = comp[len(comp) // 2]
    return max(
        comp,
        key=lambda u: (-abs(u - mid), len(adj[u]), sum(w for v, _, w in adj[u] if v in comp_set), -u),
    )


def _average_rigid_predictions(
    preds: list[tuple[float, Frame]],
    tile_center: Frame,
    *,
    agree_tol: float,
    angle_tol_rad: float = math.radians(4.5),
) -> tuple[float, Frame]:
    """对与最高置信度父边一致的多条 SE(2) 刚性预测做圆均值角度 + 瓦片中心加权平均。"""
    preds.sort(key=lambda item: item[0], reverse=True)
    best_c, best_m = preds[0]
    b_xy = best_m[:, :2] @ tile_center + best_m[:, 2]
    b_ang = math.atan2(float(best_m[1, 0]), float(best_m[0, 0]))

    w_sum = 0.0
    sin_sum = cos_sum = cx_sum = cy_sum = 0.0
    for conf, mat in preds:
        pxy = mat[:, :2] @ tile_center + mat[:, 2]
        ang = math.atan2(float(mat[1, 0]), float(mat[0, 0]))
        dang = ((ang - b_ang + math.pi) % (2.0 * math.pi)) - math.pi
        if math.hypot(float(pxy[0] - b_xy[0]), float(pxy[1] - b_xy[1])) <= agree_tol and abs(dang) <= angle_tol_rad:
            w = max(1e-3, float(conf))
            w_sum += w
            sin_sum += w * math.sin(ang)
            cos_sum += w * math.cos(ang)
            cx_sum += w * float(pxy[0])
            cy_sum += w * float(pxy[1])
    if w_sum <= 0.0:
        return (float(best_c), best_m)
    avg_ang = math.atan2(sin_sum, cos_sum)
    c_a, s_a = math.cos(avg_ang), math.sin(avg_ang)
    r_avg = np.array([[c_a, -s_a], [s_a, c_a]], dtype=np.float64)
    avg_center = np.array([cx_sum / w_sum, cy_sum / w_sum], dtype=np.float64)
    t_avg = avg_center - r_avg @ tile_center
    return (float(best_c), np.hstack([r_avg, t_avg[:, None]]).astype(np.float64))


def solve_tile_transforms_rigid_graph(
    strips: Sequence[Frame],
    *,
    estimate_rigid_fn: Callable[..., Any],
    expected_signs: Sequence[tuple[int, int] | None] | None = None,
    grid_coords: Sequence[tuple[int, int]] | None = None,
    min_step_px: float,
    max_step_px: float,
    max_cross_px: float,
    max_angle_deg: float,
    max_abs_x: float,
    max_abs_y: float,
    inner_margin_ratio: float,
    zero_ncc_dup_thresh: float,
    min_overlap_ncc: float = 0.38,
    use_irls: bool = False,
    refine_affine_6dof: bool = False,
    tile_valid_mask: MaskBool | None = None,
    dyn_masks: Sequence[MaskBool] | None = None,
    player_masks: Sequence[MaskBool | None] | None = None,
) -> tuple[list[int], list[Frame], list[tuple[int, str, float]], list[tuple[int, int, float, float]]]:
    """基于 2D 多父节点 3-DOF 刚性位移图求解每块瓦片的 `tile -> pano` 2×3 仿射矩阵。"""
    eye = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    n = len(strips)
    if n == 0:
        return ([], [], [], [])
    if n == 1:
        return ([0], [eye], [], [])

    use_gc = grid_coords if (grid_coords is not None and len(grid_coords) == n) else None
    th, tw = strips[0].shape[:2]
    t_center = np.array([tw * 0.5, th * 0.5], dtype=np.float64)
    max_chord = math.hypot(tw, th) * 0.90
    agree_tol = max(28.0, max_chord * 0.10)

    cand_edges: dict[tuple[int, int], tuple[int, int] | None] = {}
    for i in range(1, n):
        # [LOW-1] 若有网格坐标且顺序相邻瓦片曼哈顿距离 != 1（如回滑跨行/折返跳过已拍列），跳过非邻接顺序边。
        if use_gc is not None and (abs(use_gc[i][0] - use_gc[i - 1][0]) + abs(use_gc[i][1] - use_gc[i - 1][1])) != 1:
            continue
        exp = expected_signs[i - 1] if (expected_signs is not None and (i - 1) < len(expected_signs)) else None
        cand_edges[(i - 1, i)] = exp
    if use_gc is not None:
        for u in range(n):
            ru, cu = use_gc[u]
            for v in range(u + 1, n):
                rv, cv = use_gc[v]
                if abs(rv - ru) + abs(cv - cu) == 1 and (u, v) not in cand_edges:
                    cand_edges[(u, v)] = (_sign(cv - cu), _sign(rv - ru))

    adj: list[list[tuple[int, Frame, float]]] = [[] for _ in range(n)]
    adj_dummy: list[list[tuple[int, float, float, float]]] = [[] for _ in range(n)]
    raw_edges: list[tuple[int, int, Frame, float]] = []
    edge_stats: list[tuple[int, int, float, float]] = []
    fail_info: dict[int, tuple[str, float]] = {}

    def _record_fail(idx: int, reason: str, conf: float) -> None:
        prev = fail_info.get(idx)
        c_r = round(float(conf), 3)
        if prev is None or c_r >= prev[1]:
            fail_info[idx] = (str(reason), c_r)

    feats = (
        prepare_rigid_tile_features(strips, inner_margin_ratio=inner_margin_ratio)
        if getattr(estimate_rigid_fn, "_supports_tile_feat", False) else None
    )
    deg_card = [0] * n
    for (u, v), exp in cand_edges.items():
        fk = {"prev_feat": feats[u], "curr_feat": feats[v]} if feats is not None else {}
        ok_s, mat_uv, bg_dx, bg_dy, ang_deg, conf_s, reason_s = estimate_rigid_fn(
            strips[u], strips[v],
            expected_sign=exp, min_step_px=min_step_px, max_step_px=max_step_px,
            max_cross_px=max_cross_px, max_angle_deg=max_angle_deg,
            inner_margin_ratio=inner_margin_ratio, zero_ncc_dup_thresh=zero_ncc_dup_thresh,
            min_overlap_ncc=min_overlap_ncc, return_reason=True, **fk,
        )
        if not ok_s:
            _record_fail(v, reason_s, conf_s)
            _record_fail(u, reason_s, conf_s)
            continue
        if math.hypot(-float(bg_dx), -float(bg_dy)) < 2.0:
            _record_fail(v, "tiny_step", conf_s)
            continue
        m_uv = np.asarray(mat_uv, dtype=np.float64)[:2, :3]
        raw_edges.append((u, v, m_uv, float(conf_s)))
        deg_card[u] += 1
        deg_card[v] += 1

    # 仅对 4-邻接度 < 2 的稀疏边角节点按需补测对角边，避免全图跑 42 条冗余对角搜索拖慢建图。
    if use_irls and use_gc is not None:
        s_diag = min(max_chord, max_step_px * 1.45)
        c_diag = min(max_chord, max(max_cross_px * 2.2, max_step_px * 1.15))
        for u in range(n):
            ru, cu = use_gc[u]
            for v in range(u + 1, n):
                if deg_card[u] >= 2 and deg_card[v] >= 2:
                    continue
                rv, cv = use_gc[v]
                if abs(rv - ru) == 1 and abs(cv - cu) == 1:
                    fk = {"prev_feat": feats[u], "curr_feat": feats[v]} if feats is not None else {}
                    ok_d, mat_d, ddx, ddy, _, cf_d, _ = estimate_rigid_fn(
                        strips[u], strips[v], expected_sign=(_sign(cv - cu), _sign(rv - ru)),
                        min_step_px=min_step_px, max_step_px=s_diag, max_cross_px=c_diag,
                        max_angle_deg=max_angle_deg * 1.30, inner_margin_ratio=inner_margin_ratio,
                        zero_ncc_dup_thresh=zero_ncc_dup_thresh, min_overlap_ncc=min_overlap_ncc,
                        return_reason=True, **fk,
                    )
                    if ok_d and math.hypot(-float(ddx), -float(ddy)) >= 2.0:
                        raw_edges.append((u, v, np.asarray(mat_d, dtype=np.float64)[:2, :3], float(cf_d) * 0.82))

    if use_irls and len(raw_edges) >= 3:
        from ._panorama_spherical import prune_rigid_graph_edges

        raw_edges, _ = prune_rigid_graph_edges(raw_edges, use_gc, (tw, th))

    for u, v, m_uv, cf in raw_edges:
        adj[u].append((v, m_uv, cf))
        adj[v].append((u, invert_rigid_2x3(m_uv), cf))
        adj_dummy[u].append((v, 0.0, 0.0, cf))
        adj_dummy[v].append((u, 0.0, 0.0, cf))
        ang_d = math.degrees(math.atan2(float(m_uv[1, 0]), float(m_uv[0, 0])))
        edge_stats.append((u, v, round(ang_d, 2), round(cf, 3)))

    main_comp = _pick_main_component(_connected_components(n, adj_dummy), use_gc)
    comp_set = set(main_comp)
    seed = _pick_rigid_seed(main_comp, adj, use_gc)
    transforms: dict[int, Frame] = {seed: eye.copy()}
    bound_rej: dict[int, tuple[str, float]] = {}
    heap: list[tuple[float, int]] = [(-cf, v) for v, _, cf in adj[seed] if v in comp_set]
    heapq.heapify(heap)

    while heap:
        neg_c, v = heapq.heappop(heap)
        if v in transforms or v in bound_rej:
            continue
        preds = [
            (cf, compose_rigid_2x3(transforms[u], m_vu))
            for u, m_vu, cf in adj[v]
            if u in transforms
        ]
        if not preds:
            continue
        best_c, m_avg = _average_rigid_predictions(preds, t_center, agree_tol=agree_tol)
        c_pano = m_avg[:, :2] @ t_center + m_avg[:, 2] - t_center
        if abs(float(c_pano[0])) > max_abs_x or abs(float(c_pano[1])) > max_abs_y:
            bound_rej[v] = ("canvas_bound", round(float(max(best_c, -neg_c)), 3))
            continue
        transforms[v] = m_avg
        for nb, _, nc in adj[v]:
            if nb in comp_set and nb not in transforms and nb not in bound_rej:
                heapq.heappush(heap, (-nc, nb))

    # 最多 2 轮孤立节点补充配准（直接邻接放宽方向先验并略放宽旋转上限）。
    for _pass in range(2):
        added = False
        orphans = [i for i in range(n) if i not in transforms and i not in bound_rej]
        if not orphans:
            break
        for o in orphans:
            placed = list(transforms.keys())
            if use_gc is not None:
                ro, co = use_gc[o]
                placed.sort(key=lambda u: (abs(use_gc[u][0] - ro) + abs(use_gc[u][1] - co), abs(u - o)))
            else:
                placed.sort(key=lambda u: abs(u - o))
            best_fit: tuple[float, Frame, int, float, Frame] | None = None
            for u in placed[:6]:
                if use_gc is not None:
                    dr, dc = use_gc[o][0] - use_gc[u][0], use_gc[o][1] - use_gc[u][1]
                    span = max(1, abs(dr) + abs(dc))
                    if span > 3:
                        continue
                    exp_list: tuple[tuple[int, int] | None, ...] = (
                        ((_sign(dc), _sign(dr)), None) if span == 1 else ((_sign(dc), _sign(dr)),)
                    )
                else:
                    span = max(1, abs(o - u))
                    if span > 3:
                        continue
                    exp_list = (None,)
                s_max = max_step_px if span == 1 else min(max_chord, max_step_px * span)
                c_max = max_cross_px if span == 1 else min(max_chord, max_cross_px * span)
                a_max = max_angle_deg * (1.25 if span == 1 else min(2.0, 0.9 * span))
                for exp_try in exp_list:
                    fk = {"prev_feat": feats[u], "curr_feat": feats[o]} if feats is not None else {}
                    ok_s, m_uo, bg_dx, bg_dy, ang_deg, conf_s, reason_s = estimate_rigid_fn(
                        strips[u], strips[o],
                        expected_sign=exp_try, min_step_px=min_step_px,
                        max_step_px=s_max, max_cross_px=c_max, max_angle_deg=a_max,
                        inner_margin_ratio=inner_margin_ratio, zero_ncc_dup_thresh=zero_ncc_dup_thresh,
                        min_overlap_ncc=min_overlap_ncc, return_reason=True, **fk,
                    )
                    if not ok_s:
                        _record_fail(o, reason_s, conf_s)
                        continue
                    if math.hypot(-float(bg_dx), -float(bg_dy)) < 2.0:
                        continue
                    m_o = compose_rigid_2x3(transforms[u], invert_rigid_2x3(m_uo))
                    c_p = m_o[:, :2] @ t_center + m_o[:, 2] - t_center
                    if abs(float(c_p[0])) > max_abs_x or abs(float(c_p[1])) > max_abs_y:
                        _record_fail(o, "canvas_bound", conf_s)
                        continue
                    if best_fit is None or float(conf_s) > best_fit[0]:
                        best_fit = (float(conf_s), m_o, u, float(ang_deg), np.asarray(m_uo, dtype=np.float64)[:2, :3])
                    break
            if best_fit is not None:
                transforms[o] = best_fit[1]
                raw_edges.append((best_fit[2], o, best_fit[4], best_fit[0]))
                edge_stats.append((best_fit[2], o, round(best_fit[3], 2), round(best_fit[0], 3)))
                added = True
        if not added:
            break

    if use_irls and len(transforms) >= 2 and raw_edges:
        from ._panorama_spherical import optimize_rigid_pose_graph, refine_tiles_affine_6dof

        transforms, kept_edges, _ = optimize_rigid_pose_graph(transforms, raw_edges, seed, (tw, th))
        edge_stats = [
            (u, v, round(math.degrees(math.atan2(float(m[1, 0]), float(m[0, 0]))), 2), round(float(cf), 3))
            for u, v, m, cf in kept_edges
        ]
        if refine_affine_6dof and kept_edges:
            transforms, _ = refine_tiles_affine_6dof(
                strips, transforms, kept_edges, seed,
                tile_valid_mask=tile_valid_mask, dyn_masks=dyn_masks, player_masks=player_masks,
            )

    used_indices = sorted(transforms.keys())
    out_mats = [transforms[i] for i in used_indices]
    rejections = [
        (i, *(bound_rej[i] if i in bound_rej else fail_info.get(i, ("isolated_tile", 0.0))))
        for i in range(n)
        if i not in transforms
    ]
    return (used_indices, out_mats, rejections, edge_stats)


def blend_translation_tiles(
    strips: Sequence[Frame],
    used_indices: Sequence[int],
    positions: Sequence[tuple[float, float]],
    dyn_masks: Sequence[MaskBool],
    player_masks: Sequence[MaskBool | None],
    *,
    max_canvas_w: int,
    max_canvas_h: int,
) -> tuple[Frame, float, float]:
    """将纯平移瓦片按 Hanning^2 中心强权羽化融合，并降权左右离屏边带与动态/玩家掩膜。"""
    th, tw = strips[0].shape[:2]
    min_x, min_y = min(px for px, _ in positions), min(py for _, py in positions)
    cw = max(tw, min(int(max_canvas_w), int(math.ceil(max(px for px, _ in positions) + tw - min_x))))
    ch = max(th, min(int(max_canvas_h), int(math.ceil(max(py for _, py in positions) + th - min_y))))
    acc, wt = np.zeros((ch, cw, 3), dtype=np.float32), np.zeros((ch, cw, 1), dtype=np.float32)
    wy, wx = np.hanning(th + 2)[1:-1].astype(np.float32), np.hanning(tw + 2)[1:-1].astype(np.float32)
    base_w = np.maximum(0.02, np.outer(wy, wx) ** 2)
    edge_w = max(2, int(round(tw * 0.08)))
    base_w[:, :edge_w] *= 0.08
    base_w[:, tw - edge_w :] *= 0.08
    for s_idx, (px, py) in zip(used_indices, positions):
        ox, oy = int(round(px - min_x)), int(round(py - min_y))
        x0, y0, x1, y1 = max(0, ox), max(0, oy), min(cw, ox + tw), min(ch, oy + th)
        if x1 <= x0 or y1 <= y0:
            continue
        sx0, sy0 = x0 - ox, y0 - oy
        sx1, sy1 = sx0 + (x1 - x0), sy0 + (y1 - y0)
        tile_w = base_w[sy0:sy1, sx0:sx1].copy()
        if np.any(d_sub := dyn_masks[s_idx][sy0:sy1, sx0:sx1]):
            tile_w[d_sub] *= 0.05
        if (pm_full := player_masks[s_idx]) is not None and np.any(p_sub := pm_full[sy0:sy1, sx0:sx1]):
            tile_w[p_sub] *= 0.002
        pw_m = tile_w[:, :, None]
        acc[y0:y1, x0:x1] += strips[s_idx][sy0:sy1, sx0:sx1].astype(np.float32) * pw_m
        wt[y0:y1, x0:x1] += pw_m
    pano = np.where(w_acc_out := (wt > 1e-6), acc / np.maximum(wt, 1e-6), 0.0).clip(0, 255).astype(np.uint8)
    del w_acc_out
    return (pano, min_x, min_y)


__all__ = [
    "blend_translation_tiles",
    "border_land_ratio",
    "compute_outer_border_land_ratios",
    "expand_2d_grid_edges",
    "format_coverage_summary",
    "solve_tile_positions_graph",
    "solve_tile_transforms_rigid_graph",
    "sweep_2d_grid_adaptive",
]

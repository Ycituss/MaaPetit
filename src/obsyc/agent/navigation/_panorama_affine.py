"""重叠非海高纹理区 6-DOF 仿射正则精配与奇异值/剪切/转角/平移/NCC 安全门控。

从 `_panorama_spherical.py` 拆出以保持每个模块 `<= 650` 行；对外仍由 `_panorama_spherical` 统一重导出。
"""
from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any

import cv2
import numpy as np

from obsyc.agent.img_types import Frame, MaskBool
from ._panorama_reg import _highpass_map_feature, _to_gray


def _wrap_pi(rad: float) -> float:
    return ((float(rad) + math.pi) % (2.0 * math.pi)) - math.pi


def _invert_affine_2x3(mat: Frame) -> Frame | None:
    m = np.asarray(mat, dtype=np.float64)[:2, :3]
    det = float(m[0, 0] * m[1, 1] - m[0, 1] * m[1, 0])
    if abs(det) < 1e-8:
        return None
    a_inv = np.linalg.inv(m[:, :2])
    t_inv = -(a_inv @ m[:, 2])
    return np.hstack([a_inv, t_inv[:, None]]).astype(np.float64)


def _compose_affine_2x3(left: Frame, right: Frame) -> Frame:
    l_m = np.asarray(left, dtype=np.float64)[:2, :3]
    r_m = np.asarray(right, dtype=np.float64)[:2, :3]
    return np.hstack([l_m[:, :2] @ r_m[:, :2], (l_m[:, :2] @ r_m[:, 2] + l_m[:, 2])[:, None]]).astype(np.float64)


def _ocean_mask_bgr(bgr: Frame) -> MaskBool:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    return ((h >= 80) & (h <= 126) & (s >= 135)) | ((h >= 85) & (h <= 126) & (v <= 48) & (s >= 100))


def _edge_overlap_hp_ncc(
    hp_u: Frame,
    val_u: MaskBool,
    hp_v: Frame,
    val_v: MaskBool,
    m_u: Frame,
    m_v: Frame,
) -> float | None:
    """在 `u` 局部坐标系降采样 0.5× 计算有效重叠区高通 NCC（用于 6-DOF 前后质量门控）。"""
    mu_inv = _invert_affine_2x3(m_u)
    if mu_inv is None:
        return None
    m_v_to_u = _compose_affine_2x3(mu_inv, m_v)
    th, tw = hp_u.shape[:2]
    sw, sh = max(24, tw // 2), max(16, th // 2)
    s_mat = m_v_to_u.copy()
    s_mat[0, 2] *= 0.5
    s_mat[1, 2] *= 0.5
    hu = cv2.resize(hp_u, (sw, sh), interpolation=cv2.INTER_AREA)
    hv = cv2.resize(hp_v, (sw, sh), interpolation=cv2.INTER_AREA)
    vu = cv2.resize(val_u.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST) > 0
    vv = cv2.resize(val_v.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST) > 0
    hv_w = cv2.warpAffine(hv, s_mat, (sw, sh), flags=cv2.INTER_LINEAR)
    vv_w = cv2.warpAffine(vv.astype(np.uint8), s_mat, (sw, sh), flags=cv2.INTER_NEAREST) > 0
    ov = vu & vv_w
    if int(np.count_nonzero(ov)) < 200:
        return None
    a = hu[ov] - float(np.mean(hu[ov]))
    b = hv_w[ov] - float(np.mean(hv_w[ov]))
    den = math.sqrt(float(np.dot(a, a) * np.dot(b, b)))
    return None if den < 1e-6 else float(np.dot(a, b) / den)


def _check_affine_bounds(
    m_aff: Frame,
    m_rig: Frame,
    t_center: Frame,
    *,
    scale_range: tuple[float, float] = (0.96, 1.04),
    max_shear: float = 0.035,
    max_angle_delta_deg: float = 3.0,
    max_shift_px: float = 22.0,
) -> bool:
    """校验 6-DOF 仿射相对刚体初值的奇异值缩放、剪切、转角与中心平移均未越界。"""
    a_m = np.asarray(m_aff, dtype=np.float64)[:2, :2]
    r_m = np.asarray(m_rig, dtype=np.float64)[:2, :2]
    if not np.all(np.isfinite(m_aff)) or float(np.linalg.det(a_m)) <= 0.0:
        return False
    u_svd, s_vals, vt_svd = np.linalg.svd(a_m)
    if float(s_vals[1]) < scale_range[0] or float(s_vals[0]) > scale_range[1]:
        return False
    c0, c1 = a_m[:, 0], a_m[:, 1]
    n0, n1 = float(np.linalg.norm(c0)), float(np.linalg.norm(c1))
    if n0 < 1e-6 or n1 < 1e-6 or abs(float(np.dot(c0, c1)) / (n0 * n1)) > max_shear:
        return False
    r_pol = u_svd @ vt_svd
    d_ang = abs(math.degrees(_wrap_pi(
        math.atan2(float(r_pol[1, 0]), float(r_pol[0, 0])) - math.atan2(float(r_m[1, 0]), float(r_m[0, 0]))
    )))
    if d_ang > max_angle_delta_deg:
        return False
    dc = (a_m @ t_center + m_aff[:, 2]) - (r_m @ t_center + m_rig[:, 2])
    return math.hypot(float(dc[0]), float(dc[1])) <= max_shift_px


def _find_ocean_reef_centers(
    ocean_u: MaskBool,
    val_u: MaskBool,
    ox0: int,
    oy0: int,
    ox1: int,
    oy1: int,
    half_p: int,
    *,
    max_reefs: int = 8,
) -> list[tuple[int, int]]:
    """在重叠区外海内定位孤立褐色/浅黄小礁石质心（避免 `4×5` 稀疏网格跨过 25px 礁石）。"""
    if (ox1 - ox0) < 8 or (oy1 - oy0) < 8:
        return []
    sub_non_oc = ((~ocean_u[oy0:oy1, ox0:ox1]) & val_u[oy0:oy1, ox0:ox1]).astype(np.uint8)
    if int(np.count_nonzero(sub_non_oc)) < 25:
        return []
    n_cc, _, st, ct = cv2.connectedComponentsWithStats(sub_non_oc, connectivity=8)
    cands: list[tuple[int, int, int]] = []
    h, w = ocean_u.shape[:2]
    for k in range(1, n_cc):
        area = int(st[k, cv2.CC_STAT_AREA])
        if not (25 <= area <= 2200):
            continue
        cx = ox0 + int(round(float(ct[k][0])))
        cy = oy0 + int(round(float(ct[k][1])))
        if cx - half_p < 0 or cx + half_p > w or cy - half_p < 0 or cy + half_p > h:
            continue
        v_win = val_u[cy - half_p : cy + half_p, cx - half_p : cx + half_p]
        if float(np.mean(v_win)) < 0.75:
            continue
        oc_r = float(np.mean(ocean_u[cy - half_p : cy + half_p, cx - half_p : cx + half_p][v_win]))
        if oc_r >= 0.45:
            cands.append((area, cx, cy))
    cands.sort(reverse=True)
    picked: list[tuple[int, int]] = []
    for _, cx, cy in cands:
        if all(math.hypot(cx - px, cy - py) >= float(half_p) * 1.2 for px, py in picked):
            picked.append((cx, cy))
            if len(picked) >= max_reefs:
                break
    return picked


def _find_extra_overlapping_pairs(
    nodes: Sequence[int],
    rigid_transforms: dict[int, Frame],
    seen_pairs: set[tuple[int, int]],
    oceans: dict[int, MaskBool],
    vals: dict[int, MaskBool],
    tw: int,
    th: int,
    *,
    min_overlap_short_px: int = 58,
    min_overlap_long_px: int = 240,
    max_pairs: int = 40,
) -> list[tuple[int, int]]:
    """补充画布上显著重叠（如漏拍隔行相邻的 t04↔t12 或对角邻块）且含礁石/海岸特征的非 4-邻接对。"""
    corners = np.array([[0.0, 0.0, 1.0], [tw, 0.0, 1.0], [tw, th, 1.0], [0.0, th, 1.0]], dtype=np.float64).T
    bboxes: dict[int, tuple[float, float, float, float]] = {}
    for u in nodes:
        pts = rigid_transforms[u] @ corners
        bboxes[u] = (float(pts[0].min()), float(pts[1].min()), float(pts[0].max()), float(pts[1].max()))
    # 仅考虑与已有边图距 2..3 跳内的邻域对，防止远距低重叠对稀释门控与拖慢计算。
    adj: dict[int, set[int]] = {u: set() for u in nodes}
    for a, b in seen_pairs:
        if a in adj and b in adj:
            adj[a].add(b); adj[b].add(a)
    cands: list[tuple[float, tuple[int, int]]] = []
    for i, u0 in enumerate(nodes):
        # BFS 收集 2..3 跳可达邻节点
        hop = {u0: 0}
        q = [u0]
        for cur in q:
            if hop[cur] >= 3:
                continue
            for nb in adj[cur]:
                if nb not in hop:
                    hop[nb] = hop[cur] + 1
                    q.append(nb)
        ux0, uy0, ux1, uy1 = bboxes[u0]
        mu_inv = _invert_affine_2x3(rigid_transforms[u0])
        if mu_inv is None:
            continue
        for v0 in nodes[i + 1 :]:
            pair = (min(u0, v0), max(u0, v0))
            if pair in seen_pairs or hop.get(v0, 99) > 3:
                continue
            vx0, vy0, vx1, vy1 = bboxes[v0]
            iw = min(ux1, vx1) - max(ux0, vx0)
            ih = min(uy1, vy1) - max(uy0, vy0)
            if min(iw, ih) < float(min_overlap_short_px) or max(iw, ih) < float(min_overlap_long_px):
                continue
            m_v2u = _compose_affine_2x3(mu_inv, rigid_transforms[v0])
            cv_u = m_v2u @ corners
            ox0 = max(0, int(math.ceil(float(cv_u[0].min()))))
            ox1 = min(tw, int(math.floor(float(cv_u[0].max()))))
            oy0 = max(0, int(math.ceil(float(cv_u[1].min()))))
            oy1 = min(th, int(math.floor(float(cv_u[1].max()))))
            if (ox1 - ox0) < 44 or (oy1 - oy0) < 28:
                continue
            if int(np.count_nonzero((~oceans[u0][oy0:oy1, ox0:ox1]) & vals[u0][oy0:oy1, ox0:ox1])) >= 40:
                cands.append((iw * ih, pair))
    cands.sort(reverse=True)
    extra: list[tuple[int, int]] = []
    for _, pair in cands[: max(0, int(max_pairs))]:
        extra.append(pair)
        seen_pairs.add(pair)
    return extra


def _collect_patch_correspondences(
    active_pairs: Sequence[tuple[int, int]],
    rigid_transforms: dict[int, Frame],
    hps: dict[int, Frame],
    vals: dict[int, MaskBool],
    oceans: dict[int, MaskBool],
    tw: int,
    th: int,
    *,
    grid_rows: int,
    grid_cols: int,
    patch_px: int,
    search_px: int,
    min_patch_ncc: float,
    min_patch_std: float,
    extra_pairs: set[tuple[int, int]] | None = None,
) -> list[tuple[int, float, float, int, float, float, float]]:
    half_p = patch_px // 2
    corners = np.array([[0.0, 0.0, 1.0], [tw, 0.0, 1.0], [tw, th, 1.0], [0.0, th, 1.0]], dtype=np.float64).T
    corrs: list[tuple[int, float, float, int, float, float, float]] = []
    c_t = float(half_p) - 0.5
    c_vec = np.array([c_t, c_t], dtype=np.float64)
    ext_set = extra_pairs or set()

    for u0, v0 in active_pairs:
        is_extra = (u0, v0) in ext_set
        loc_search = max(search_px, 42) if is_extra else search_px
        half_s = half_p + loc_search
        mu, mv = rigid_transforms[u0], rigid_transforms[v0]
        mu_inv, mv_inv = _invert_affine_2x3(mu), _invert_affine_2x3(mv)
        if mu_inv is None or mv_inv is None:
            continue
        m_v2u = _compose_affine_2x3(mu_inv, mv)
        m_u2v = _compose_affine_2x3(mv_inv, mu)
        cv_in_u = m_v2u @ corners
        ox0 = max(half_p + 2, int(math.ceil(float(cv_in_u[0].min()))) + half_p)
        ox1 = min(tw - half_p - 2, int(math.floor(float(cv_in_u[0].max()))) - half_p)
        oy0 = max(half_p + 2, int(math.ceil(float(cv_in_u[1].min()))) + half_p)
        oy1 = min(th - half_p - 2, int(math.floor(float(cv_in_u[1].max()))) - half_p)
        if (ox1 - ox0) < 12 or (oy1 - oy0) < 8:
            continue

        xs = np.linspace(ox0, ox1, max(2, int(grid_cols)))
        ys = np.linspace(oy0, oy1, max(2, int(grid_rows)))
        pts_cand: list[tuple[int, int, bool]] = [(int(round(float(cx))), int(round(float(cy))), False) for cy in ys for cx in xs]
        # 额外锚定重叠外海内的孤立褐色/浅黄小礁石，防止北/东外海边缘靠内陆单侧外推漂移。
        for rx_c, ry_c in _find_ocean_reef_centers(oceans[u0], vals[u0], ox0 - half_p // 2, oy0 - half_p // 2, ox1 + half_p // 2, oy1 + half_p // 2, half_p):
            if all(math.hypot(rx_c - px, ry_c - py) >= 14.0 for px, py, _ in pts_cand):
                pts_cand.append((rx_c, ry_c, True))

        r_u2v = m_u2v[:, :2]
        m_rot = np.hstack([r_u2v, (c_vec - r_u2v @ c_vec)[:, None]]).astype(np.float64)
        edge_hits: list[tuple[float, float, float, float, float, float, float, bool]] = []
        for ix, iy, is_reef_seed in pts_cand:
            if ix - half_p < 0 or ix + half_p > tw or iy - half_p < 0 or iy + half_p > th:
                continue
            vp_u = vals[u0][iy - half_p : iy + half_p, ix - half_p : ix + half_p]
            if float(np.mean(vp_u)) < 0.88:
                continue
            oc_u = oceans[u0][iy - half_p : iy + half_p, ix - half_p : ix + half_p]
            oc_ratio = float(np.mean(oc_u))
            non_oc_px = int(np.count_nonzero((~oc_u) & vp_u))
            is_reef = is_reef_seed or (0.85 < oc_ratio <= 0.988 and non_oc_px >= 25)
            if oc_ratio > 0.85 and not (oc_ratio <= 0.988 and non_oc_px >= 25):
                continue
            tpl_raw = hps[u0][iy - half_p : iy + half_p, ix - half_p : ix + half_p]
            std_req = max(min_patch_std, 0.28) if is_reef else min_patch_std
            if float(np.std(tpl_raw)) < std_req:
                continue
            if is_reef and float(np.percentile(tpl_raw, 99) - np.percentile(tpl_raw, 50)) < 1.1:
                continue
            pv_x = float(m_u2v[0, 0] * ix + m_u2v[0, 1] * iy + m_u2v[0, 2])
            pv_y = float(m_u2v[1, 0] * ix + m_u2v[1, 1] * iy + m_u2v[1, 2])
            jvx, jvy = int(round(pv_x)), int(round(pv_y))
            sx0, sx1 = max(0, jvx - half_s), min(tw, jvx + half_s)
            sy0, sy1 = max(0, jvy - half_s), min(th, jvy + half_s)
            if (sx1 - sx0) < patch_px + 4 or (sy1 - sy0) < patch_px + 4:
                continue
            if float(np.mean(vals[v0][sy0:sy1, sx0:sx1])) < 0.82:
                continue
            tpl = cv2.warpAffine(tpl_raw, m_rot, (patch_px, patch_px), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            srch = hps[v0][sy0:sy1, sx0:sx1]
            res = cv2.matchTemplate(srch, tpl, cv2.TM_CCOEFF_NORMED)
            if not np.all(np.isfinite(res)):
                res = np.where(np.isfinite(res), res, -1.0)
            _, mv_ncc, _, ml = cv2.minMaxLoc(res)
            mx, my = int(ml[0]), int(ml[1])
            rh_r, rw_r = res.shape[:2]
            ncc_req = max(min_patch_ncc, 0.62) if (is_reef or is_extra) else min_patch_ncc
            if float(mv_ncc) < ncc_req or mx <= 0 or my <= 0 or mx >= rw_r - 1 or my >= rh_r - 1:
                continue
            # 1D 抛物线亚像素极大值细化（分母 2*f0 - f- - f+ > 0）。
            c_val = float(res[my, mx])
            den_x = 2.0 * c_val - float(res[my, mx - 1]) - float(res[my, mx + 1])
            den_y = 2.0 * c_val - float(res[my - 1, mx]) - float(res[my + 1, mx])
            dx_sub = max(-0.5, min(0.5, 0.5 * float(res[my, mx + 1] - res[my, mx - 1]) / den_x)) if den_x > 1e-6 else 0.0
            dy_sub = max(-0.5, min(0.5, 0.5 * float(res[my + 1, mx] - res[my - 1, mx]) / den_y)) if den_y > 1e-6 else 0.0
            fx_v = float(sx0 + half_p + mx) + dx_sub
            fy_v = float(sy0 + half_p + my) + dy_sub
            ddx, ddy = fx_v - pv_x, fy_v - pv_y
            if math.hypot(ddx, ddy) <= float(loc_search - 2):
                edge_hits.append((float(ix), float(iy), fx_v, fy_v, ddx, ddy, float(mv_ncc), is_reef))
        if len(edge_hits) >= 4:
            mdx = float(np.median([h[4] for h in edge_hits]))
            mdy = float(np.median([h[5] for h in edge_hits]))
            tol_cons = 18.0 if is_extra else 12.0
            edge_hits = [h for h in edge_hits if math.hypot(h[4] - mdx, h[5] - mdy) <= tol_cons]
        for ix, iy, fx_v, fy_v, _, _, ncc_v, is_reef in edge_hits:
            w_mult = 1.6 if is_reef else (1.2 if is_extra else 1.0)
            corrs.append((u0, ix, iy, v0, fx_v, fy_v, max(0.1, ncc_v * ncc_v * w_mult)))
    return corrs


def refine_tiles_affine_6dof(
    strips: Sequence[Frame],
    rigid_transforms: dict[int, Frame],
    edges: Sequence[tuple[int, int, Any, float]],
    root: int,
    *,
    tile_valid_mask: MaskBool | None = None,
    dyn_masks: Sequence[MaskBool] | None = None,
    player_masks: Sequence[MaskBool | None] | None = None,
    grid_rows: int = 4,
    grid_cols: int = 5,
    patch_px: int = 44,
    search_px: int = 24,
    min_patch_ncc: float = 0.55,
    min_patch_std: float = 0.24,
    reg_linear: float = 8.0,
    reg_trans: float = 0.08,
    scale_range: tuple[float, float] = (0.96, 1.04),
    max_shear: float = 0.035,
    max_angle_delta_deg: float = 3.0,
    max_shift_px: float = 22.0,
) -> tuple[dict[int, Frame], dict[str, Any]]:
    """重叠非海高纹理区 `4×5` 块模板匹配 + Tikhonov 正则 6-DOF 仿射精配，越界或无增益自动回退刚体解。"""
    nodes = sorted(rigid_transforms.keys())
    if len(nodes) < 2 or not edges:
        return (dict(rigid_transforms), {"applied": False, "corrs": 0, "accepted_tiles": 0})
    th, tw = strips[0].shape[:2]
    if min(tw, th) < patch_px + 2 * search_px:
        return (dict(rigid_transforms), {"applied": False, "corrs": 0, "accepted_tiles": 0})

    t_center = np.array([tw * 0.5, th * 0.5], dtype=np.float64)
    norm_s = max(1.0, 0.5 * math.hypot(float(tw), float(th)))
    base_val = np.ones((th, tw), dtype=bool)
    base_val[:4, :] = base_val[-4:, :] = base_val[:, :4] = base_val[:, -4:] = False
    if tile_valid_mask is not None and tile_valid_mask.shape[:2] == (th, tw):
        base_val &= np.asarray(tile_valid_mask, dtype=bool)

    hps: dict[int, Frame] = {}
    vals: dict[int, MaskBool] = {}
    oceans: dict[int, MaskBool] = {}
    for u in nodes:
        st = strips[u]
        vm = base_val.copy()
        if dyn_masks is not None and u < len(dyn_masks):
            vm &= ~np.asarray(dyn_masks[u], dtype=bool)
        if player_masks is not None and u < len(player_masks) and player_masks[u] is not None:
            vm &= ~np.asarray(player_masks[u], dtype=bool)
        hps[u] = np.where(vm, _highpass_map_feature(_to_gray(st), as_uint8=False).astype(np.float32), 0.0)
        vals[u] = vm
        oceans[u] = _ocean_mask_bgr(st) if st.ndim == 3 else np.zeros((th, tw), dtype=bool)

    seen_pairs: set[tuple[int, int]] = set()
    active_pairs: list[tuple[int, int]] = []
    for u, v, _, _ in edges:
        if u in rigid_transforms and v in rigid_transforms and u != v:
            pair = (min(u, v), max(u, v))
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                active_pairs.append(pair)

    extra_list = _find_extra_overlapping_pairs(nodes, rigid_transforms, seen_pairs, oceans, vals, tw, th)
    active_pairs.extend(extra_list)

    corrs = _collect_patch_correspondences(
        active_pairs, rigid_transforms, hps, vals, oceans, tw, th,
        grid_rows=grid_rows, grid_cols=grid_cols, patch_px=patch_px,
        search_px=search_px, min_patch_ncc=min_patch_ncc, min_patch_std=min_patch_std,
        extra_pairs=set(extra_list),
    )
    if len(corrs) < 8:
        return (dict(rigid_transforms), {"applied": False, "corrs": len(corrs), "accepted_tiles": 0, "extra_pairs": len(extra_list)})

    n_nodes = len(nodes)
    idx_map = {u: i for i, u in enumerate(nodes)}
    dim = 3 * n_nodes
    p_x = np.zeros(dim, dtype=np.float64)
    p_y = np.zeros(dim, dtype=np.float64)
    c_arr = []
    xs_per: list[list[float]] = [[] for _ in range(n_nodes)]
    ys_per: list[list[float]] = [[] for _ in range(n_nodes)]
    for u, xu, yu, v, xv, yv, w0 in corrs:
        mu, mv = rigid_transforms[u], rigid_transforms[v]
        dx0 = float(mv[0, 0] * xv + mv[0, 1] * yv + mv[0, 2]) - float(mu[0, 0] * xu + mu[0, 1] * yu + mu[0, 2])
        dy0 = float(mv[1, 0] * xv + mv[1, 1] * yv + mv[1, 2]) - float(mu[1, 0] * xu + mu[1, 1] * yu + mu[1, 2])
        iu, iv = idx_map[u], idx_map[v]
        xnu, ynu = (xu - float(t_center[0])) / norm_s, (yu - float(t_center[1])) / norm_s
        xnv, ynv = (xv - float(t_center[0])) / norm_s, (yv - float(t_center[1])) / norm_s
        xs_per[iu].append(xnu); ys_per[iu].append(ynu)
        xs_per[iv].append(xnv); ys_per[iv].append(ynv)
        c_arr.append((iu, xnu, ynu, iv, xnv, ynv, dx0, dy0, w0))

    # 对缺少双侧锚点（单侧陆地约束、外海悬空）的边角瓦片自动加大线性项正则，防止仿射外推甩飞远海角。
    diag_reg = np.tile(np.array([float(reg_linear), float(reg_linear), float(reg_trans)], dtype=np.float64), n_nodes)
    for i in range(n_nodes):
        if len(xs_per[i]) < 4 or float(np.std(xs_per[i])) < 0.22:
            diag_reg[3 * i] = max(float(reg_linear) * 3.0, 24.0)
        if len(ys_per[i]) < 4 or float(np.std(ys_per[i])) < 0.14:
            diag_reg[3 * i + 1] = max(float(reg_linear) * 3.0, 24.0)
    if root in idx_map:
        diag_reg[3 * idx_map[root] + 2] = 1e6

    for it in range(3):
        h_m = np.diag(diag_reg.copy())
        bx = np.zeros(dim, dtype=np.float64)
        by = np.zeros(dim, dtype=np.float64)
        for iu, xnu, ynu, iv, xnv, ynv, dx0, dy0, w0 in c_arr:
            bu, bv = 3 * iu, 3 * iv
            if it > 0:
                rx = (p_x[bu] * xnu + p_x[bu + 1] * ynu + p_x[bu + 2]) - (p_x[bv] * xnv + p_x[bv + 1] * ynv + p_x[bv + 2]) - dx0
                ry = (p_y[bu] * xnu + p_y[bu + 1] * ynu + p_y[bu + 2]) - (p_y[bv] * xnv + p_y[bv + 1] * ynv + p_y[bv + 2]) - dy0
                er = math.hypot(rx, ry)
                w = w0 * (1.0 if er <= 3.0 else (3.0 / er))
            else:
                w = w0
            g_u = np.array([xnu, ynu, 1.0], dtype=np.float64)
            g_v = np.array([-xnv, -ynv, -1.0], dtype=np.float64)
            h_m[bu : bu + 3, bu : bu + 3] += w * np.outer(g_u, g_u)
            h_m[bv : bv + 3, bv : bv + 3] += w * np.outer(g_v, g_v)
            cross = w * np.outer(g_u, g_v)
            h_m[bu : bu + 3, bv : bv + 3] += cross
            h_m[bv : bv + 3, bu : bu + 3] += cross.T
            bx[bu : bu + 3] += w * g_u * dx0
            bx[bv : bv + 3] += w * g_v * dx0
            by[bu : bu + 3] += w * g_u * dy0
            by[bv : bv + 3] += w * g_v * dy0
        try:
            sol = np.linalg.solve(h_m, np.column_stack([bx, by]))
        except np.linalg.LinAlgError:
            return (dict(rigid_transforms), {"applied": False, "corrs": len(corrs), "accepted_tiles": 0})
        p_x, p_y = sol[:, 0], sol[:, 1]

    cand: dict[int, Frame] = {}
    accepted_tiles = rejected_tiles = 0
    for u in nodes:
        b = 3 * idx_map[u]
        da = np.array([[p_x[b] / norm_s, p_x[b + 1] / norm_s], [p_y[b] / norm_s, p_y[b + 1] / norm_s]], dtype=np.float64)
        dt = np.array([p_x[b + 2], p_y[b + 2]], dtype=np.float64) - da @ t_center
        m_rig = np.asarray(rigid_transforms[u], dtype=np.float64)[:2, :3]
        m_aff = np.hstack([m_rig[:, :2] + da, (m_rig[:, 2] + dt)[:, None]]).astype(np.float64)
        if _check_affine_bounds(
            m_aff, m_rig, t_center, scale_range=scale_range, max_shear=max_shear,
            max_angle_delta_deg=max_angle_delta_deg, max_shift_px=max_shift_px,
        ):
            cand[u] = m_aff
            accepted_tiles += 1
        else:
            cand[u] = m_rig.copy()
            rejected_tiles += 1

    if accepted_tiles == 0:
        return (dict(rigid_transforms), {"applied": False, "corrs": len(corrs), "accepted_tiles": 0, "rejected_tiles": rejected_tiles})

    ncc_before, ncc_after = [], []
    for u0, v0 in active_pairs:
        nb = _edge_overlap_hp_ncc(hps[u0], vals[u0], hps[v0], vals[v0], rigid_transforms[u0], rigid_transforms[v0])
        na = _edge_overlap_hp_ncc(hps[u0], vals[u0], hps[v0], vals[v0], cand[u0], cand[v0])
        if nb is not None and na is not None:
            ncc_before.append(nb)
            ncc_after.append(na)
    mb = float(np.mean(ncc_before)) if ncc_before else 0.0
    ma = float(np.mean(ncc_after)) if ncc_after else 0.0
    if not ncc_before or ma <= mb + 1e-4:
        return (dict(rigid_transforms), {"applied": False, "corrs": len(corrs), "extra_pairs": len(extra_list), "accepted_tiles": 0, "rejected_tiles": rejected_tiles, "ncc_before": round(mb, 4), "ncc_after": round(ma, 4)})
    return (cand, {"applied": True, "corrs": len(corrs), "extra_pairs": len(extra_list), "accepted_tiles": accepted_tiles, "rejected_tiles": rejected_tiles, "ncc_before": round(mb, 4), "ncc_after": round(ma, 4)})


__all__ = ["_check_affine_bounds", "refine_tiles_affine_6dof"]

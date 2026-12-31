"""球面星球 3-DOF 刚性瓦片配准、SE(2) 羽化融合与旋转帧匹配辅助模块。

从 `_panorama_reg.py` / `map_panorama.py` 拆出以保持每个模块 `<= 800` 行：
- 实机 `星海星` 横拖 `~330 px` 会因球面绕轴旋转引入 `±4.3°~6.6°` 面内旋转；
- 纯 3-DOF 刚性模型（`scale=1.0, det(R)=+1`）可同时消除旋转导致的重叠区纵错（`±30px`）
  与 4-DOF 相似变换在低纹理雪原上的尺度漂移（`~0.88`）。
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
from typing import Any

import cv2
import numpy as np

from obsyc.agent.img_types import Frame, MaskBool
from ._panorama_blend import _fit_radial_gain_map, blend_rigid_tiles
from ._panorama_reg import (
    _EMPTY_ORB_MASK,
    _PANO_BF,
    _dynamic_label_mask,
    _highpass_map_feature,
    _ncc_2d,
    _step_allowed,
    _to_gray,
    estimate_vignette_ratio,
)

_PANO_ORB_RIGID = cv2.ORB.create(nfeatures=1000)
_PANO_ORB_QUERY = cv2.ORB.create(nfeatures=1200)
# 局部 hint 窗限与全图粗搜的分辨率上限（长边像素）：决定响应网格密度与单次 matchTemplate 代价。
_LOCAL_SEARCH_SCALE_CAP = 560.0
_FULL_COARSE_SCALE_CAP = 1000.0


def invert_rigid_2x3(mat: Frame) -> Frame:
    """求 2×3 刚性矩阵的精确解析逆（`R^T, -R^T t`），避免数值浮点漂移引入缩放。"""
    m = np.asarray(mat, dtype=np.float64)[:2, :3]
    r_t = m[:, :2].T
    t_inv = -(r_t @ m[:, 2])
    return np.hstack([r_t, t_inv[:, None]]).astype(np.float64)


def compose_rigid_2x3(left: Frame, right: Frame) -> Frame:
    """复合两个 2×3 刚性矩阵 `left ∘ right` 并重新正交化保持 `scale=1.0`。"""
    l_m = np.asarray(left, dtype=np.float64)[:2, :3]
    r_m = np.asarray(right, dtype=np.float64)[:2, :3]
    r_raw = l_m[:, :2] @ r_m[:, :2]
    ang = math.atan2(float(r_raw[1, 0]), float(r_raw[0, 0]))
    c, s = math.cos(ang), math.sin(ang)
    r_orth = np.array([[c, -s], [s, c]], dtype=np.float64)
    t_vec = l_m[:, :2] @ r_m[:, 2] + l_m[:, 2]
    return np.hstack([r_orth, t_vec[:, None]]).astype(np.float64)


def rigid_2d_ransac(
    src: Frame,
    dst: Frame,
    *,
    thresh: float = 4.0,
    iters: int = 1500,
    min_inliers: int = 8,
    max_angle_deg: float | None = None,
) -> tuple[Frame | None, MaskBool | None]:
    """用 2 点 RANSAC + Kabsch SVD 拟合严格 3-DOF 刚性变换（`scale=1.0`, `det(R)=+1`）。"""
    n = int(len(src))
    if n < max(4, min(6, int(min_inliers))):
        return (None, None)
    s_pts = np.asarray(src, dtype=np.float64)
    d_pts = np.asarray(dst, dtype=np.float64)
    rng = np.random.default_rng(42)
    ang_lim = math.radians(float(max_angle_deg) + 2.5) if max_angle_deg is not None else None
    best_in: MaskBool | None = None
    best_cnt = -1
    thr_sq = float(thresh) * float(thresh)

    m_it = max(1, int(iters))
    i0 = rng.integers(0, n, size=m_it)
    i1 = rng.integers(0, n - 1, size=m_it)
    i1 = np.where(i1 >= i0, i1 + 1, i1)
    dp = s_pts[i1] - s_pts[i0]
    dq = d_pts[i1] - d_pts[i0]
    lp = np.hypot(dp[:, 0], dp[:, 1])
    lq = np.hypot(dq[:, 0], dq[:, 1])
    keep = (lp >= 16.0) & (np.abs(lp - lq) <= np.maximum(6.0, 0.05 * lp))
    if not np.any(keep):
        return (None, None)
    i0, i1, dp, dq = i0[keep], i1[keep], dp[keep], dq[keep]
    ang = ((np.arctan2(dq[:, 1], dq[:, 0]) - np.arctan2(dp[:, 1], dp[:, 0]) + math.pi) % (2.0 * math.pi)) - math.pi
    if ang_lim is not None:
        ak = np.abs(ang) <= ang_lim
        if not np.any(ak):
            return (None, None)
        i0, i1, ang = i0[ak], i1[ak], ang[ak]

    ca, sa = np.cos(ang), np.sin(ang)
    ms = 0.5 * (s_pts[i0] + s_pts[i1])
    md = 0.5 * (d_pts[i0] + d_pts[i1])
    tx = md[:, 0] - (ca * ms[:, 0] - sa * ms[:, 1])
    ty = md[:, 1] - (sa * ms[:, 0] + ca * ms[:, 1])
    sx, sy = s_pts[:, 0][None, :], s_pts[:, 1][None, :]
    dx_all, dy_all = d_pts[:, 0][None, :], d_pts[:, 1][None, :]
    best_k = -1
    for b0 in range(0, len(ang), 64):
        b1 = min(len(ang), b0 + 64)
        cb, sb = ca[b0:b1, None], sa[b0:b1, None]
        ex = dx_all - (cb * sx - sb * sy + tx[b0:b1, None])
        ey = dy_all - (sb * sx + cb * sy + ty[b0:b1, None])
        cnts = np.count_nonzero((ex * ex + ey * ey) <= thr_sq, axis=1)
        loc = int(np.argmax(cnts))
        if int(cnts[loc]) > best_cnt:
            best_cnt = int(cnts[loc])
            best_k = b0 + loc
    if best_k >= 0:
        cb, sb = float(ca[best_k]), float(sa[best_k])
        ex = d_pts[:, 0] - (cb * s_pts[:, 0] - sb * s_pts[:, 1] + float(tx[best_k]))
        ey = d_pts[:, 1] - (sb * s_pts[:, 0] + cb * s_pts[:, 1] + float(ty[best_k]))
        best_in = (ex * ex + ey * ey) <= thr_sq

    if best_in is None or best_cnt < int(min_inliers):
        return (None, None)
    p_in, q_in = s_pts[best_in], d_pts[best_in]
    pm, qm = p_in.mean(axis=0), q_in.mean(axis=0)
    u_m, _, vt_m = np.linalg.svd((p_in - pm).T @ (q_in - qm))
    r_ref = vt_m.T @ u_m.T
    if float(np.linalg.det(r_ref)) < 0.0:
        vt_m[-1, :] *= -1.0
        r_ref = vt_m.T @ u_m.T
    t_ref = qm - r_ref @ pm
    return (np.hstack([r_ref, t_ref[:, None]]).astype(np.float64), best_in)


def _overlap_rigid_ncc_coastal(
    prev_hp: Frame,
    curr_hp: Frame,
    mat_prev_to_curr: Frame,
    *,
    prev_dyn: MaskBool | None = None,
    curr_dyn: MaskBool | None = None,
    margin_ratio: float = 0.09,
    curr_margin_ratio: float | None = None,
    need_coastal_stats: bool = False,
) -> tuple[float, int, float, float]:
    """计算刚性重叠区高通 NCC；`need_coastal_stats=True` 时额外返回 `(ov_blur2.5, max_half_ov)` 供海岸/平沙复核。"""
    ph, pw = prev_hp.shape[:2]
    ch, cw = curr_hp.shape[:2]
    cmr = margin_ratio if curr_margin_ratio is None else float(curr_margin_ratio)
    mx_p, my_p = max(0, int(pw * margin_ratio)), max(0, int(ph * min(0.10, margin_ratio)))
    mx_c, my_c = max(0, int(cw * cmr)), max(0, int(ch * min(0.10, cmr)))
    m_prev = np.zeros((ph, pw), dtype=np.uint8)
    m_prev[my_p : max(my_p, ph - my_p), mx_p : max(mx_p, pw - mx_p)] = 255
    if prev_dyn is not None and prev_dyn.shape == (ph, pw):
        m_prev[prev_dyn] = 0
    m_curr = np.zeros((ch, cw), dtype=bool)
    m_curr[my_c : max(my_c, ch - my_c), mx_c : max(mx_c, cw - mx_c)] = True
    if curr_dyn is not None and curr_dyn.shape == (ch, cw):
        m_curr[curr_dyn] = False

    mat = np.asarray(mat_prev_to_curr, dtype=np.float64)[:2, :3]
    warped = cv2.warpAffine(prev_hp, mat, (cw, ch), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    w_mask = cv2.warpAffine(m_prev, mat, (cw, ch), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT) > 0
    valid = w_mask & m_curr
    area = int(np.count_nonzero(valid))
    if area < 64:
        return (0.0, area, 0.0, 0.0)
    ov_all = _ncc_2d(warped, curr_hp, valid)
    if not need_coastal_stats:
        return (ov_all, area, 0.0, 0.0)
    # 轻度 sigma=2.5 平滑抵抗南半球球面 2~3px 视差微错；上下/左右半区最大值避免半屏纯海/纯平沙滩拉低均值。
    ov_blur = _ncc_2d(cv2.GaussianBlur(warped, (0, 0), 2.5), cv2.GaussianBlur(curr_hp, (0, 0), 2.5), valid)
    ys, xs = np.nonzero(valid)
    min_half = max(256, area // 3)
    best_half = 0.0
    if ys.size >= 512:
        ym, xm = (int(ys.min()) + int(ys.max())) // 2, (int(xs.min()) + int(xs.max())) // 2
        row_i = np.arange(ch, dtype=np.int32)[:, None]
        col_i = np.arange(cw, dtype=np.int32)[None, :]
        for hm in (valid & (row_i <= ym), valid & (row_i > ym), valid & (col_i <= xm), valid & (col_i > xm)):
            if int(np.count_nonzero(hm)) >= min_half:
                best_half = max(best_half, _ncc_2d(warped, curr_hp, hm))
    return (ov_all, area, ov_blur, best_half)


def overlap_rigid_highpass_ncc(
    prev_hp: Frame,
    curr_hp: Frame,
    mat_prev_to_curr: Frame,
    *,
    prev_dyn: MaskBool | None = None,
    curr_dyn: MaskBool | None = None,
    margin_ratio: float = 0.09,
    curr_margin_ratio: float | None = None,
) -> tuple[float, int]:
    """按 3-DOF 刚性矩阵旋转对齐后计算重叠区高通 NCC，消除旋转引起的垂直错位。"""
    ov_all, area, _, _ = _overlap_rigid_ncc_coastal(
        prev_hp, curr_hp, mat_prev_to_curr,
        prev_dyn=prev_dyn, curr_dyn=curr_dyn,
        margin_ratio=margin_ratio, curr_margin_ratio=curr_margin_ratio,
    )
    return (ov_all, area)


@dataclass(frozen=True)
class RigidTileFeature:
    """单块瓦片预计算特征缓存，避免多父节点图配准中对每条边重复计算高通/动态掩膜/ORB。"""

    shape: tuple[int, int]
    hp: Frame
    dyn: MaskBool | None
    kp: tuple[Any, ...]
    des: Frame | None
    inner_margin_ratio: float


def prepare_rigid_tile_features(
    strips: Sequence[Frame], *, inner_margin_ratio: float = 0.14,
) -> list[RigidTileFeature]:
    """批量预计算瓦片高通特征、动态掩膜与 ORB 描述子。"""
    feats: list[RigidTileFeature] = []
    imr = float(inner_margin_ratio)
    for img in strips:
        gray = _to_gray(img)
        h, w = gray.shape[:2]
        if min(h, w) < 32:
            feats.append(RigidTileFeature((h, w), np.zeros((h, w), np.float32), None, (), None, imr))
            continue
        hp = _highpass_map_feature(gray, as_uint8=False)
        dyn = _dynamic_label_mask(img) if img.ndim == 3 else None
        u8 = np.clip(128.0 + hp * 38.0, 0.0, 255.0).astype(np.uint8)
        omx = max(2, int(w * min(0.09, imr)))
        omy = max(2, int(h * min(0.08, imr)))
        om = np.zeros((h, w), dtype=np.uint8)
        om[omy : h - omy, omx : w - omx] = 255
        if dyn is not None:
            om[dyn] = 0
        kp, des = _PANO_ORB_RIGID.detectAndCompute(u8, om)
        feats.append(RigidTileFeature((h, w), hp, dyn, tuple(kp or ()), des, imr))
    return feats


def _match_orb_kp_rigid(
    kp1: Sequence[Any], des1: Frame | None, kp2: Sequence[Any], des2: Frame | None,
    *, max_angle_deg: float, min_inliers: int, min_ratio: float, ratio_test: float,
) -> tuple[bool, Frame, float, float]:
    eye = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    if des1 is None or des2 is None or len(kp1) < min_inliers or len(kp2) < min_inliers:
        return (False, eye, 0.0, 0.0)
    good = [
        m
        for pair in _PANO_BF.knnMatch(des1, des2, k=2)
        if len(pair) == 2
        for m, n in (pair,)
        if m.distance < ratio_test * n.distance
    ]
    if len(good) < min_inliers:
        return (False, eye, 0.0, 0.0)
    src = np.asarray([kp1[m.queryIdx].pt for m in good], dtype=np.float64)
    dst = np.asarray([kp2[m.trainIdx].pt for m in good], dtype=np.float64)
    mat, inl = rigid_2d_ransac(src, dst, thresh=4.0, iters=1500, min_inliers=min_inliers, max_angle_deg=max_angle_deg)
    if mat is None or inl is None or not bool(np.all(np.isfinite(mat))):
        return (False, eye, 0.0, 0.0)
    n_in = int(np.count_nonzero(inl))
    in_ratio = n_in / float(len(good))
    ang_deg = float(math.degrees(math.atan2(mat[1, 0], mat[0, 0])))
    if n_in < min_inliers or in_ratio < min_ratio or abs(ang_deg) > float(max_angle_deg):
        return (False, eye, 0.0, 0.0)
    return (True, mat, ang_deg, float(min(1.0, in_ratio)))


def orb_ransac_rigid(
    ref_u8: Frame,
    curr_u8: Frame,
    *,
    ref_mask: Frame | None = None,
    curr_mask: Frame | None = None,
    max_angle_deg: float = 8.5,
    min_inliers: int = 8,
    min_ratio: float = 0.18,
    ratio_test: float = 0.78,
    orb: Any = None,
) -> tuple[bool, Frame, float, float]:
    """在高通 uint8 图上执行 ORB + 2 点 Kabsch RANSAC 3-DOF 刚性配准（`ref -> curr`）。"""
    det = _PANO_ORB_RIGID if orb is None else orb
    kp1, des1 = det.detectAndCompute(ref_u8, _EMPTY_ORB_MASK if ref_mask is None else ref_mask)
    kp2, des2 = det.detectAndCompute(curr_u8, _EMPTY_ORB_MASK if curr_mask is None else curr_mask)
    return _match_orb_kp_rigid(
        kp1 or (), des1, kp2 or (), des2,
        max_angle_deg=max_angle_deg, min_inliers=min_inliers, min_ratio=min_ratio, ratio_test=ratio_test,
    )


def _coarse_angle_template_candidates(
    prev_clean: Frame,
    curr_clean: Frame,
    *,
    expected_sign: tuple[int, int] | None,
    min_step_px: float,
    max_step_px: float,
    max_cross_px: float,
    max_angle_deg: float,
    ncc_zero: float,
) -> list[tuple[Frame, float, float, float, str]]:
    """ORB 特征不足时，按小角度网格（大图 0.5× 粗搜 + 局部 ±6px 原分辨率精化）执行高通 `matchTemplate`。"""
    ph0, pw0 = prev_clean.shape[:2]
    ch0, cw0 = curr_clean.shape[:2]
    use_ds = max(pw0, ph0, cw0, ch0) >= 520 and min(pw0, ph0, cw0, ch0) >= 120
    ds = 0.5 if use_ds else 1.0
    p_s = cv2.resize(prev_clean, (max(32, int(round(pw0 * ds))), max(32, int(round(ph0 * ds)))), interpolation=cv2.INTER_AREA) if use_ds else prev_clean
    c_s = cv2.resize(curr_clean, (max(32, int(round(cw0 * ds))), max(32, int(round(ch0 * ds)))), interpolation=cv2.INTER_AREA) if use_ds else curr_clean
    ph, pw = p_s.shape[:2]
    ch, cw = c_s.shape[:2]
    sub_w = max(20, min(int(round(320 * ds)), int(round(cw * 0.40)), pw - 2))
    sub_h = max(20, min(int(round(200 * ds)), int(round(ch * 0.56)), ph - 2))
    if sub_w < 20 or sub_h < 20 or sub_w >= pw or sub_h >= ph:
        return []
    lim = max(0.0, float(max_angle_deg))
    if lim < 1.5:
        angles = [0.0]
    else:
        step_a = 3.0 if lim <= 9.5 else max(3.0, lim / 3.0)
        angles = sorted({0.0, *(round(k * step_a, 2) for k in range(-3, 4) if abs(k * step_a) <= lim + 0.1)})

    tx0, ty0 = (cw - sub_w) // 2, (ch - sub_h) // 2
    if expected_sign is not None:
        if expected_sign[0] > 0 and expected_sign[1] == 0:
            tx0 = max(int(cw * 0.14), min(tx0, int(cw * 0.22)))
        elif expected_sign[0] < 0 and expected_sign[1] == 0:
            tx0 = min(cw - sub_w - int(cw * 0.14), max(tx0, cw - sub_w - int(cw * 0.22)))
        elif expected_sign[1] > 0 and expected_sign[0] == 0:
            ty0 = max(int(ch * 0.12), min(ty0, int(ch * 0.18)))
        elif expected_sign[1] < 0 and expected_sign[0] == 0:
            ty0 = min(ch - sub_h - int(ch * 0.12), max(ty0, ch - sub_h - int(ch * 0.18)))

    scored: list[tuple[float, float, float, float]] = []
    allow_cache: MaskBool | None = None
    for ang_deg in angles:
        mat_c2r = cv2.getRotationMatrix2D((cw * 0.5, ch * 0.5), float(ang_deg), 1.0)
        rot_c = c_s if abs(ang_deg) < 1e-4 else cv2.warpAffine(
            c_s, mat_c2r, (cw, ch), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
        )
        tpl = rot_c[ty0 : ty0 + sub_h, tx0 : tx0 + sub_w]
        if float(np.std(tpl)) < 0.08:
            continue
        raw_res = cv2.matchTemplate(p_s, tpl, cv2.TM_CCOEFF_NORMED)
        res = np.where(np.isfinite(raw_res), raw_res, -1.0)
        if allow_cache is None or allow_cache.shape != res.shape:
            sx_g = np.arange(res.shape[1], dtype=np.float32)[None, :] - float(tx0)
            sy_g = np.arange(res.shape[0], dtype=np.float32)[:, None] - float(ty0)
            allow_cache = _step_allowed(
                sx_g, sy_g, expected_sign, min_step_px * ds, max_step_px * ds, max_cross_px * ds, ncc_zero,
            )
        if not np.any(allow_cache):
            continue
        _, mv, _, ml = cv2.minMaxLoc(np.where(allow_cache, res, -2.0))
        if float(mv) < 0.30:
            continue
        scored.append((float(mv), float(ang_deg), (ml[0] - tx0) / ds, (ml[1] - ty0) / ds))

    scored.sort(key=lambda item: item[0], reverse=True)
    cx_c0, cy_c0, cx_p0, cy_p0 = cw0 * 0.5, ch0 * 0.5, pw0 * 0.5, ph0 * 0.5
    out: list[tuple[Frame, float, float, float, str]] = []
    fsw, fsh = int(round(sub_w / ds)), int(round(sub_h / ds))
    ftx0, fty0 = int(round(tx0 / ds)), int(round(ty0 / ds))
    for _mv, ang_deg, sh_x, sh_y in scored[:3]:
        if use_ds and ftx0 + fsw <= cw0 and fty0 + fsh <= ch0:
            mr = cv2.getRotationMatrix2D((cx_c0, cy_c0), float(ang_deg), 1.0)
            rc = curr_clean if abs(ang_deg) < 1e-4 else cv2.warpAffine(curr_clean, mr, (cw0, ch0), flags=cv2.INTER_LINEAR)
            ftpl = rc[fty0 : fty0 + fsh, ftx0 : ftx0 + fsw]
            px0 = max(0, int(round(ftx0 + sh_x)) - 6)
            py0 = max(0, int(round(fty0 + sh_y)) - 6)
            px1 = min(pw0, px0 + fsw + 12)
            py1 = min(ph0, py0 + fsh + 12)
            if (px1 - px0) > fsw and (py1 - py0) > fsh and float(np.std(ftpl)) >= 0.08:
                rr = cv2.matchTemplate(prev_clean[py0:py1, px0:px1], ftpl, cv2.TM_CCOEFF_NORMED)
                _, fmv, _, fml = cv2.minMaxLoc(np.where(np.isfinite(rr), rr, -1.0))
                if float(fmv) >= 0.30:
                    sh_x, sh_y = float(px0 + fml[0] - ftx0), float(py0 + fml[1] - fty0)
        rad = math.radians(float(ang_deg))
        ca, sa = math.cos(rad), math.sin(rad)
        r_pc = np.array([[ca, -sa], [sa, ca]], dtype=np.float64)
        t_pc = np.array([cx_c0, cy_c0], dtype=np.float64) - r_pc @ np.array([cx_c0 + sh_x, cy_c0 + sh_y], dtype=np.float64)
        mat_pc = np.hstack([r_pc, t_pc[:, None]])
        bg_dx = float(mat_pc[0, 0] * cx_p0 + mat_pc[0, 1] * cy_p0 + mat_pc[0, 2] - cx_p0)
        bg_dy = float(mat_pc[1, 0] * cx_p0 + mat_pc[1, 1] * cy_p0 + mat_pc[1, 2] - cy_p0)
        if not bool(_step_allowed(-bg_dx, -bg_dy, expected_sign, min_step_px, max_step_px, max_cross_px, ncc_zero)):
            continue
        out.append((mat_pc, bg_dx, bg_dy, float(ang_deg), "tpl_rot"))
    return out


def estimate_tile_rigid_transform(
    prev_img: Frame,
    curr_img: Frame,
    *,
    expected_sign: tuple[int, int] | None = None,
    min_step_px: float = 16.0,
    max_step_px: float = 420.0,
    max_cross_px: float = 120.0,
    max_angle_deg: float = 8.5,
    inner_margin_ratio: float = 0.14,
    zero_ncc_dup_thresh: float = 0.94,
    min_overlap_ncc: float = 0.38,
    return_reason: bool = False,
    prev_feat: RigidTileFeature | None = None,
    curr_feat: RigidTileFeature | None = None,
) -> (
    tuple[bool, Frame, float, float, float, float]
    | tuple[bool, Frame, float, float, float, float, str]
):
    """估算 `prev_img -> curr_img` 的纯 3-DOF 刚性变换（支持预计算 `RigidTileFeature` 与高海岸/平沙有纹理子区复核）。"""
    eye = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)

    def _ret(ok: bool, mat: Frame, dx: float, dy: float, ang: float, conf: float, reason: str):
        return (ok, mat, dx, dy, ang, conf, reason) if return_reason else (ok, mat, dx, dy, ang, conf)

    imr = float(inner_margin_ratio)
    use_pf = prev_feat is not None and abs(prev_feat.inner_margin_ratio - imr) < 1e-6
    use_cf = curr_feat is not None and abs(curr_feat.inner_margin_ratio - imr) < 1e-6
    ph, pw = prev_feat.shape if use_pf else prev_img.shape[:2]
    ch, cw = curr_feat.shape if use_cf else curr_img.shape[:2]
    if min(ph, pw, ch, cw) < 32:
        return _ret(False, eye, 0.0, 0.0, 0.0, 0.0, "too_small")

    prev_hp = prev_feat.hp if use_pf else _highpass_map_feature(_to_gray(prev_img), as_uint8=False)
    curr_hp = curr_feat.hp if use_cf else _highpass_map_feature(_to_gray(curr_img), as_uint8=False)
    mx = max(2, int(min(pw, cw) * imr))
    my = max(2, int(min(ph, ch) * min(0.14, imr)))
    p_inner = prev_hp[my : ph - my, mx : pw - mx]
    c_inner = curr_hp[my : ch - my, mx : cw - mx]
    if float(np.std(p_inner)) < 0.18 or float(np.std(c_inner)) < 0.18:
        return _ret(False, eye, 0.0, 0.0, 0.0, 0.0, "low_texture")

    prev_dyn = prev_feat.dyn if use_pf else (_dynamic_label_mask(prev_img) if prev_img.ndim == 3 else None)
    curr_dyn = curr_feat.dyn if use_cf else (_dynamic_label_mask(curr_img) if curr_img.ndim == 3 else None)
    ncc_zero = 0.0
    if ph == ch and pw == cw and min(p_inner.shape[:2]) >= 16:
        z_mask = np.ones(p_inner.shape, dtype=bool)
        if prev_dyn is not None:
            z_mask &= ~prev_dyn[my : ph - my, mx : pw - mx]
        if curr_dyn is not None:
            z_mask &= ~curr_dyn[my : ch - my, mx : cw - mx]
        ncc_zero = _ncc_2d(p_inner, c_inner, z_mask)
        if ncc_zero >= float(zero_ncc_dup_thresh):
            return _ret(False, eye, 0.0, 0.0, 0.0, float(ncc_zero), "duplicate_end")

    cx_p, cy_p = pw * 0.5, ph * 0.5
    cands: list[tuple[Frame, float, float, float, str]] = []
    reject_reason = "no_candidate"

    if use_pf and use_cf and prev_feat is not None and curr_feat is not None:
        ok_orb, m_orb, ang_orb, ir_orb = _match_orb_kp_rigid(
            prev_feat.kp, prev_feat.des, curr_feat.kp, curr_feat.des,
            max_angle_deg=max_angle_deg, min_inliers=8, min_ratio=0.14, ratio_test=0.78,
        )
    else:
        prev_u8 = np.clip(128.0 + prev_hp * 38.0, 0.0, 255.0).astype(np.uint8)
        curr_u8 = np.clip(128.0 + curr_hp * 38.0, 0.0, 255.0).astype(np.uint8)
        omx = max(2, int(min(pw, cw) * min(0.09, imr)))
        omy = max(2, int(min(ph, ch) * min(0.08, imr)))
        pm = np.zeros((ph, pw), dtype=np.uint8); cm = np.zeros((ch, cw), dtype=np.uint8)
        pm[omy : ph - omy, omx : pw - omx] = 255; cm[omy : ch - omy, omx : cw - omx] = 255
        if prev_dyn is not None:
            pm[prev_dyn] = 0
        if curr_dyn is not None:
            cm[curr_dyn] = 0
        ok_orb, m_orb, ang_orb, ir_orb = orb_ransac_rigid(
            prev_u8, curr_u8, ref_mask=pm, curr_mask=cm, max_angle_deg=max_angle_deg, min_ratio=0.14,
        )
    if ok_orb:
        odx = float(m_orb[0, 0] * cx_p + m_orb[0, 1] * cy_p + m_orb[0, 2] - cx_p)
        ody = float(m_orb[1, 0] * cx_p + m_orb[1, 1] * cy_p + m_orb[1, 2] - cy_p)
        if bool(_step_allowed(-odx, -ody, expected_sign, min_step_px, max_step_px, max_cross_px, ncc_zero)):
            cands.append((m_orb, odx, ody, ang_orb, "orb_rigid"))
        else:
            reject_reason = "prior_violation"

    ov_margin = min(0.09, imr * 0.72)
    min_ov_area = max(400, int(p_inner.size * 0.14))
    min_ov = float(min_overlap_ncc)
    coast_floor = max(0.30, min_ov - 0.06)
    blur_req = max(0.39, min_ov + 0.01)
    half_req = max(0.45, min_ov + 0.07)

    def _eval(items: list[tuple[Frame, float, float, float, str]]):
        best_item = None
        max_raw = 0.0
        for mat_c, bdx, bdy, ang_c, tag in items:
            ov, area, _, _ = _overlap_rigid_ncc_coastal(
                prev_hp, curr_hp, mat_c, prev_dyn=prev_dyn, curr_dyn=curr_dyn, margin_ratio=ov_margin,
            )
            if area < min_ov_area:
                continue
            max_raw = max(max_raw, ov)
            # 南半球海岸/平沙滩重叠区：仅对高内点率 ORB 候选 (ir>=0.22) 按需复核平滑 NCC 与非海半区 NCC，严防纯海错拼。
            coast_ok = False
            if ov < min_ov and tag == "orb_rigid" and ir_orb >= 0.22 and ov >= coast_floor:
                _, _, ov_blur, best_half = _overlap_rigid_ncc_coastal(
                    prev_hp, curr_hp, mat_c, prev_dyn=prev_dyn, curr_dyn=curr_dyn,
                    margin_ratio=ov_margin, need_coastal_stats=True,
                )
                coast_ok = (ov_blur >= blur_req) or (best_half >= half_req)
            if ov < min_ov and not coast_ok:
                continue
            if expected_sign is not None and ncc_zero < 0.85 and ov < 0.50 and ov <= (ncc_zero + 0.08):
                continue
            bonus = 0.02 if (best_item is not None and best_item[5] == "orb_rigid" and tag != "orb_rigid") else 0.0
            if best_item is None or ov > best_item[4] + bonus:
                best_item = (mat_c, bdx, bdy, ang_c, ov, tag)
        return (best_item, max_raw)

    best, best_raw = _eval(cands)
    if best is None:
        prev_clean = np.where(prev_dyn, 0.0, prev_hp) if prev_dyn is not None else prev_hp
        curr_clean = np.where(curr_dyn, 0.0, curr_hp) if curr_dyn is not None else curr_hp
        rot_cands = _coarse_angle_template_candidates(
            prev_clean, curr_clean,
            expected_sign=expected_sign, min_step_px=min_step_px,
            max_step_px=max_step_px, max_cross_px=max_cross_px,
            max_angle_deg=max_angle_deg, ncc_zero=ncc_zero,
        )
        if rot_cands:
            cands.extend(rot_cands)
            best, raw2 = _eval(rot_cands)
            best_raw = max(best_raw, raw2)

    if not cands:
        return _ret(False, eye, 0.0, 0.0, 0.0, 0.0, reject_reason)
    if best is None:
        return _ret(False, eye, 0.0, 0.0, 0.0, float(best_raw), "low_overlap_ncc")
    mat_b, dx_b, dy_b, ang_b, ov_b, tag_b = best
    return _ret(True, mat_b, float(dx_b), float(dy_b), float(ang_b), float(min(1.0, ov_b)), f"ok:{tag_b}")


setattr(estimate_tile_rigid_transform, "_supports_tile_feat", True)


def _valid_template_mask(
    hp: Frame,
    valid_f: Frame,
    sw: int,
    sh: int,
    *,
    min_cov: float = 0.35,
    min_var: float = 4e-4,
) -> MaskBool:
    """用积分图过滤低覆盖或零方差黑角滑窗，防止 TM_CCOEFF_NORMED 除零产生 1.0 假峰。"""
    inv = 1.0 / float(max(1, sw * sh))
    ii_v = cv2.integral(valid_f.astype(np.float32), sdepth=cv2.CV_64F)
    cov = (ii_v[sh:, sw:] - ii_v[:-sh, sw:] - ii_v[sh:, :-sw] + ii_v[:-sh, :-sw]) * inv
    hpf = hp.astype(np.float64)
    ii_1 = cv2.integral(hpf, sdepth=cv2.CV_64F)
    ii_2 = cv2.integral(hpf * hpf, sdepth=cv2.CV_64F)
    ex = (ii_1[sh:, sw:] - ii_1[:-sh, sw:] - ii_1[sh:, :-sw] + ii_1[:-sh, :-sw]) * inv
    ex2 = (ii_2[sh:, sw:] - ii_2[:-sh, sw:] - ii_2[sh:, :-sw] + ii_2[:-sh, :-sw]) * inv
    return (cov >= min_cov) & ((ex2 - ex * ex) >= min_var)


def match_frame_rigid_to_pano(
    pano_gray: Frame,
    pano_hp: Frame,
    strip_s: Frame,
    *,
    player_mask_fn: Callable[[Frame], Frame | None] | None = None,
    query_valid_mask: MaskBool | None = None,
    min_conf: float = 0.45,
    max_angle_deg: float = 14.0,
    hint_xy: tuple[float, float] | None = None,
    hint_yaw_deg: float | None = None,
    search_radius_px: float = 680.0,
    local_min_ncc: float = 0.48,
) -> tuple[bool, Frame, float]:
    """支持球面小角度旋转的单帧匹配，返回 `(matched, M_2x3_strip_to_pano, conf)`。

    给定 `hint_xy` 时先在 `hint_xy ± search_radius_px`、`hint_yaw_deg ± 3°` 的响应掩膜窗内取峰
    （Olson 2009 多分辨率窗限思想），局部峰 `>= local_min_ncc` 即返回；否则无损回退全图
    `±max_angle_deg` 搜索。窗限只裁剪 `matchTemplate` 响应矩阵，绝不再裁原图或重算高通特征
    （按 `hint_xy` 硬裁小块会因海陆边界截断效应降低匹配率，见 PR #54 综合审查 §5.2）。
    """
    eye = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    gray = _to_gray(strip_s)
    th, tw = gray.shape[:2]
    ph, pw = pano_gray.shape[:2]
    if min(th, tw, ph, pw) < 16:
        return (False, eye, 0.0)

    q_hp = _highpass_map_feature(gray, as_uint8=False)
    q_dyn = _dynamic_label_mask(strip_s) if strip_s.ndim == 3 else np.zeros((th, tw), dtype=bool)
    if player_mask_fn is not None:
        pm = player_mask_fn(strip_s)
        if pm is not None and getattr(pm, "shape", None) is not None and pm.shape[:2] == (th, tw):
            q_dyn = q_dyn | (np.asarray(pm) > 0)
    if query_valid_mask is not None and getattr(query_valid_mask, "shape", None) is not None and query_valid_mask.shape[:2] == (th, tw):
        # 7×7 腐蚀屏蔽球面 unwarp 黑色楔角边界产生的 2.1× 高通尖刺，防大倾角匹配受扰。
        q_safe = cv2.erode((np.asarray(query_valid_mask) > 0).astype(np.uint8), np.ones((7, 7), dtype=np.uint8)) > 0
        q_dyn = q_dyn | (~q_safe)
    q_clean = np.where(q_dyn, 0.0, q_hp) if np.any(q_dyn) else q_hp
    pano_valid = pano_gray > 2
    has_black_border = int(np.count_nonzero(~pano_valid)) > 0
    if has_black_border:
        # 内缩清零纯黑未覆盖边界产生的高通强梯度，防止越界帧 matchTemplate 硬贴黑角。
        pano_safe = cv2.erode(pano_valid.astype(np.uint8), np.ones((7, 7), dtype=np.uint8)) > 0
        p_dyn: MaskBool | None = ~pano_safe
        pano_hp_clean = np.where(pano_safe, pano_hp, 0.0)
    else:
        pano_safe = pano_valid
        p_dyn = None
        pano_hp_clean = pano_hp

    best_conf = -1.0
    best_mat = eye
    lim = max(0.0, float(max_angle_deg))
    min_ov_area = max(256, int(round(tw * th * 0.25)))
    coarse_angles = [0.0] if lim < 1.0 else sorted({
        0.0, *(round(a, 1) for a in np.arange(-lim, lim + 0.01, max(2.5, lim / 4.0)))
    })

    def _hint_window(
        shape: tuple[int, int], scale: float, ox: float, oy: float,
        hint_t: tuple[float, float] | None, radius: float,
    ) -> MaskBool | None:
        """把 `hint_t ± radius`（strip 原点在 pano 的平移量）映射为响应矩阵上的方窗掩膜。"""
        if hint_t is None or radius <= 0.0:
            return None
        xs = (np.arange(shape[1], dtype=np.float32) - float(ox)) / float(scale)
        ys = (np.arange(shape[0], dtype=np.float32) - float(oy)) / float(scale)
        return (np.abs(xs[None, :] - float(hint_t[0])) <= radius) & (np.abs(ys[:, None] - float(hint_t[1])) <= radius)

    def _prep_scale(scale_cap: float) -> tuple[float, Frame, Frame, MaskBool, tuple[int, int, int, int]] | None:
        """按 `scale_cap/max(pw,ph)` 上限缩放全图高通/有效掩膜与查询，并裁出无旋转安全中心子块。"""
        ds = min(1.0, float(scale_cap) / float(max(pw, ph))) if lim > 0.0 else 1.0
        p_valid_f = pano_safe.astype(np.float32)
        p_s = pano_hp_clean if ds >= 0.99 else cv2.resize(pano_hp_clean, (max(16, int(pw * ds)), max(16, int(ph * ds))), interpolation=cv2.INTER_AREA)
        pv_s = p_valid_f if ds >= 0.99 else cv2.resize(p_valid_f, (p_s.shape[1], p_s.shape[0]), interpolation=cv2.INTER_AREA)
        q_s = q_clean if ds >= 0.99 else cv2.resize(q_clean, (max(16, int(tw * ds)), max(16, int(th * ds))), interpolation=cv2.INTER_AREA)
        qh, qw = q_s.shape[:2]
        # 裁取无旋转黑角的安全中心子块。
        pad_x = max(int(qw * 0.16), int(math.ceil(qh * 0.5 * math.sin(math.radians(lim)))) + 2)
        pad_y = max(int(qh * 0.16), int(math.ceil(qw * 0.5 * math.sin(math.radians(lim)))) + 2)
        sw = min(p_s.shape[1] - 1, max(16, qw - 2 * pad_x))
        sh = min(p_s.shape[0] - 1, max(16, qh - 2 * pad_y))
        if sw < 16 or sh < 16 or sw >= p_s.shape[1] or sh >= p_s.shape[0]:
            return None
        sx0, sy0 = (qw - sw) // 2, (qh - sh) // 2
        mask = _valid_template_mask(p_s, pv_s, sw, sh, min_cov=0.35, min_var=4e-4)
        if not np.any(mask):
            return None
        return (ds, p_s, q_s, mask, (sx0, sy0, sw, sh))

    def _peak_at(
        prep: tuple[float, Frame, Frame, MaskBool, tuple[int, int, int, int]],
        ang: float, hint_t: tuple[float, float] | None, radius: float,
    ) -> tuple[float, tuple[int, int], Frame]:
        """`prep` 尺度上旋转中心子块后取 `TM_CCOEFF_NORMED` 峰，返回 `(峰值, 峰位, 响应矩阵)`。"""
        ds, p_s, q_s, mask, (sx0, sy0, sw, sh) = prep
        win = _hint_window((mask.shape[0], mask.shape[1]), ds, sx0, sy0, hint_t, radius)
        allow = mask if win is None else (mask & win)
        qh, qw = q_s.shape[:2]
        m_rot = cv2.getRotationMatrix2D((qw * 0.5, qh * 0.5), float(-ang), 1.0)
        rq = q_s if abs(ang) < 1e-4 else cv2.warpAffine(q_s, m_rot, (qw, qh), flags=cv2.INTER_LINEAR)
        tpl = rq[sy0 : sy0 + sh, sx0 : sx0 + sw]
        if float(np.std(tpl)) < 0.05:
            return (-2.0, (sx0, sy0), np.zeros((1, 1), dtype=np.float32))
        res = cv2.matchTemplate(p_s, tpl, cv2.TM_CCOEFF_NORMED)
        _, mv, _, ml = cv2.minMaxLoc(np.where(allow & np.isfinite(res), res, -1.0))
        return (float(mv), (int(ml[0]), int(ml[1])), res)

    def _best_angle(
        prep: tuple[float, Frame, Frame, MaskBool, tuple[int, int, int, int]],
        angles: Sequence[float], hint_t: tuple[float, float] | None = None, radius: float = 0.0,
    ) -> tuple[float, float, tuple[int, int], Frame]:
        """按角度列表逐一取峰并保留最高分 `(峰值, 角度, 峰位, 响应)`。"""
        best = (-2.0, 0.0, (0, 0), np.zeros((1, 1), dtype=np.float32))
        for ang in angles:
            mv, ml, res = _peak_at(prep, float(ang), hint_t, radius)
            if mv > best[0]:
                best = (mv, float(ang), ml, res)
        return best

    def _subpixel(res: Frame, ml: tuple[int, int]) -> tuple[float, float]:
        """3×3 邻域抛物线插值，把低分辨率响应网格的位置量化压到亚像素（退化时返回 0）。"""
        mx, my = int(ml[0]), int(ml[1])
        if res.shape[0] < 3 or res.shape[1] < 3 or not (0 < mx < res.shape[1] - 1 and 0 < my < res.shape[0] - 1):
            return (0.0, 0.0)
        c = np.asarray(res[my - 1 : my + 2, mx - 1 : mx + 2], dtype=np.float64)
        num_x, den_x = c[1, 0] - c[1, 2], c[1, 0] - 2.0 * c[1, 1] + c[1, 2]
        num_y, den_y = c[0, 1] - c[2, 1], c[0, 1] - 2.0 * c[1, 1] + c[2, 1]
        dx = float(np.clip(0.5 * num_x / den_x, -0.5, 0.5)) if abs(float(den_x)) > 1e-6 else 0.0
        dy = float(np.clip(0.5 * num_y / den_y, -0.5, 0.5)) if abs(float(den_y)) > 1e-6 else 0.0
        return (dx, dy)

    def _candidate(
        prep: tuple[float, Frame, Frame, MaskBool, tuple[int, int, int, int]],
        ang: float, ml: tuple[int, int], res: Frame, mv: float, *, subpixel: bool,
    ) -> tuple[float, Frame]:
        """由峰位重建 2×3 矩阵并做重叠区高通 NCC 复核，返回 `(score, mat)`；无有效峰/重叠不足返回 `(-1, eye)`。"""
        if not math.isfinite(float(mv)) or float(mv) <= -0.99:
            return (-1.0, eye)
        ds, _, _, _, (sx0, sy0, _, _) = prep
        dx, dy = _subpixel(res, ml) if subpixel else (0.0, 0.0)
        # m_rot 将 strip_s 映到 rq（正角为屏幕顺时针 R(+ang)）；平移 (ml - 子块原点)/ds 映到 pano。
        m_cand = np.asarray(cv2.getRotationMatrix2D((tw * 0.5, th * 0.5), float(-ang), 1.0), dtype=np.float64)
        m_cand[0, 2] += (float(ml[0]) + dx - sx0) / ds
        m_cand[1, 2] += (float(ml[1]) + dy - sy0) / ds
        ov, area = overlap_rigid_highpass_ncc(
            q_hp, pano_hp_clean, m_cand, prev_dyn=q_dyn, curr_dyn=p_dyn, margin_ratio=0.10, curr_margin_ratio=0.0,
        )
        if area < min_ov_area:
            return (-1.0, eye)
        return (max(float(ov), float(mv) * 0.96) if float(ov) >= float(min_conf) * 0.72 else float(ov), m_cand)

    # 0. hint 窗限优先：只在全图 `pano_hp` 响应矩阵上开窗取峰（不裁原图、不重算高通），
    #    命中即返回，常规重定位省掉 ORB 探测与全角度滑窗（实测 ~100ms vs 全图 0.14-1.8s）。
    local_gate = max(float(local_min_ncc), float(min_conf))
    if hint_xy is not None and local_gate < 1.0:
        hint_t = (float(hint_xy[0]) - tw * 0.5, float(hint_xy[1]) - th * 0.5)
        radius = max(0.0, float(search_radius_px))
        hyaw = float(hint_yaw_deg) if hint_yaw_deg is not None else 0.0
        loc_angles = coarse_angles if hint_yaw_deg is None else sorted({
            round(max(-lim, min(lim, hyaw + da)), 1) for da in (-3.0, -1.5, 0.0, 1.5, 3.0)
        })
        lprep = _prep_scale(_LOCAL_SEARCH_SCALE_CAP)
        if lprep is not None:
            top = _best_angle(lprep, loc_angles, hint_t, radius)
            if top[0] > -1.0:
                # 低分辨率下再以 ±0.5° 二次收敛角度，避免旋转量化把位移偏置到平移分量里。
                fine = top
                for da in (-0.5, 0.5):
                    cand = _best_angle(lprep, [round(max(-lim, min(lim, top[1] + da)), 3)], hint_t, radius)
                    if cand[0] > fine[0]:
                        fine = cand
                lc, lm = _candidate(lprep, fine[1], fine[2], fine[3], fine[0], subpixel=True)
                if lc >= local_gate:
                    return (True, lm, float(min(1.0, lc)))

    # 1. 高通 ORB 3-DOF 刚性配准（速度快且精度达亚度级）。
    q_u8 = np.clip(128.0 + q_clean * 38.0, 0.0, 255.0).astype(np.uint8)
    p_u8 = np.clip(128.0 + pano_hp_clean * 38.0, 0.0, 255.0).astype(np.uint8)
    omx, omy = max(2, int(tw * 0.09)), max(2, int(th * 0.08))
    qm = np.zeros((th, tw), dtype=np.uint8)
    qm[omy : max(omy, th - omy), omx : max(omx, tw - omx)] = 255
    if np.any(q_dyn):
        qm[q_dyn] = 0
    pm_pano = (pano_safe.astype(np.uint8) * 255) if has_black_border else None
    ok_orb, m_orb, _, _ = orb_ransac_rigid(
        q_u8, p_u8, ref_mask=qm, curr_mask=pm_pano,
        max_angle_deg=max(lim, 1.0), min_inliers=10, min_ratio=0.14, orb=_PANO_ORB_QUERY,
    )
    if ok_orb:
        ov, area = overlap_rigid_highpass_ncc(
            q_hp, pano_hp_clean, m_orb, prev_dyn=q_dyn, curr_dyn=p_dyn, margin_ratio=0.10, curr_margin_ratio=0.0,
        )
        if area >= min_ov_area and ov > best_conf:
            best_conf, best_mat = float(ov), m_orb

    # 2. 若 ORB 未达高置信，执行粗→精角度滑窗高通 matchTemplate（屏蔽零方差黑角并校核有效重叠）。
    if best_conf < max(0.62, float(min_conf)) and (cprep := _prep_scale(_FULL_COARSE_SCALE_CAP)) is not None:
        top = _best_angle(cprep, coarse_angles)
        if top[0] > -1.0 and (fprep := _prep_scale(1.0e9)) is not None:
            fine_angles = [0.0] if lim < 1.0 else sorted({
                round(max(-lim, min(lim, top[1] + da)), 1) for da in (-2.0, -1.0, 0.0, 1.0, 2.0)
            })
            for ang in fine_angles:
                mv, ml, res = _peak_at(fprep, float(ang), None, 0.0)
                sc, m_cand = _candidate(fprep, float(ang), ml, res, mv, subpixel=False)
                if sc > best_conf:
                    best_conf, best_mat = sc, m_cand

    if best_conf < float(min_conf) and estimate_vignette_ratio(gray) < 1.55 and lim < 1.0:
        ox, oy = (int(tw * 0.12) if pw >= tw >= 48 else 0), (int(th * 0.10) if ph >= th >= 40 else 0)
        sw, sh = tw - 2 * ox, th - 2 * oy
        if 8 <= sw <= pw and 8 <= sh <= ph and float(np.std(gray[oy : oy + sh, ox : ox + sw])) >= 1.0:
            r_raw = cv2.matchTemplate(pano_gray, gray[oy : oy + sh, ox : ox + sw], cv2.TM_CCOEFF_NORMED)
            _, mv_r, _, ml_r = cv2.minMaxLoc(np.where(np.isfinite(r_raw), r_raw, -1.0))
            if math.isfinite(float(mv_r)) and float(mv_r) > best_conf:
                best_conf = float(mv_r)
                best_mat = np.array([[1.0, 0.0, float(ml_r[0] - ox)], [0.0, 1.0, float(ml_r[1] - oy)]], dtype=np.float64)

    if not math.isfinite(best_conf) or best_conf < float(min_conf):
        return (False, eye, max(0.0, float(best_conf)) if math.isfinite(best_conf) else 0.0)
    return (True, best_mat, float(min(1.0, best_conf)))


__all__ = [
    "RigidTileFeature",
    "_fit_radial_gain_map",
    "blend_rigid_tiles",
    "compose_rigid_2x3",
    "estimate_tile_rigid_transform",
    "invert_rigid_2x3",
    "match_frame_rigid_to_pano",
    "orb_ransac_rigid",
    "overlap_rigid_highpass_ncc",
    "prepare_rigid_tile_features",
    "rigid_2d_ransac",
]

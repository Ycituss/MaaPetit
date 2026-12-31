"""`M` 地图全景拼接的无状态图像预处理、去暗角高通配准与海岸/栈桥轮廓检测。

从 `map_panorama.py` 拆出纯无状态函数以控制单文件体量（均 `<= 800` 行）并消除循环依赖：
- 对数同态高通（`log(I + 10) - GaussianBlur(log(I + 10))`）抵消实机 5× 乘性径向暗角，
  避免 ORB / `phaseCorrelate` 锁死零位移导致瓦片叠糊重影。
- 通过可选 `orb_shift_fn` / `phase_correlate_fn` / `tile_shift_fn` 回调注入，使
  `map_panorama.py` 的薄包装继续兼容既有 `mock.patch.object(mp, ...)` 单测锚点。
"""
from __future__ import annotations

from collections.abc import Callable
import math
from typing import Any

import cv2
import numpy as np

from obsyc.agent.img_types import Frame, MaskBool

# OpenCV 的空 Mat 与未传入掩膜等价；4.10 的 detectAndCompute 存根只接受 MatLike。
_EMPTY_ORB_MASK = np.empty((0, 0), dtype=np.uint8)
_PANO_ORB = cv2.ORB.create(nfeatures=650)
_PANO_BF = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
_DILATE_KERNEL = np.ones((5, 5), dtype=np.uint8)


def _to_gray(img: Frame) -> Frame:
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def _ocr_hit_center(hit: Any) -> tuple[float, float] | None:
    if hit is None:
        return None
    center = getattr(hit, "center", None)
    if isinstance(center, (tuple, list)) and len(center) == 2:
        return (float(center[0]), float(center[1]))
    box = getattr(hit, "box", None)
    if isinstance(box, (tuple, list)) and len(box) == 4:
        return (float(box[0]) + float(box[2]) * 0.5, float(box[1]) + float(box[3]) * 0.5)
    cx, cy = getattr(hit, "cx", None), getattr(hit, "cy", None)
    if cx is not None and cy is not None:
        return (float(cx), float(cy))
    if isinstance(hit, (tuple, list)) and len(hit) == 2:
        return (float(hit[0]), float(hit[1]))
    return None


def estimate_vignette_ratio(img: Frame) -> float:
    """估算视口中心与左右边缘的亮度比（实机 5× 径向暗角通常 >= 2.2，无暗角合成图约 1.0）。"""
    gray = _to_gray(img)
    h, w = gray.shape[:2]
    if h < 16 or w < 32:
        return 1.0
    cy0, cy1 = int(h * 0.25), max(int(h * 0.75), int(h * 0.25) + 1)
    cx0, cx1 = int(w * 0.30), max(int(w * 0.70), int(w * 0.30) + 1)
    ew = max(4, int(w * 0.12))
    center_m = float(np.mean(gray[cy0:cy1, cx0:cx1]))
    if center_m < 8.0:
        return 1.0
    edge_m = 0.5 * (float(np.mean(gray[cy0:cy1, :ew])) + float(np.mean(gray[cy0:cy1, w - ew :])))
    return center_m / max(4.0, edge_m)


def _highpass_map_feature(img: Frame, *, as_uint8: bool = True, sigma_ratio: float = 0.09) -> Frame:
    """对数同态高通预处理：抵消 `I = V * R` 乘性径向暗角与固定屏幕亮斑，保留地图局部纹理。"""
    gray = _to_gray(img).astype(np.float32)
    h, w = gray.shape[:2]
    if h == 0 or w == 0:
        return np.zeros((h, w), dtype=np.uint8 if as_uint8 else np.float32)
    smooth = cv2.GaussianBlur(gray, (0, 0), sigmaX=0.8) if min(h, w) >= 24 else gray
    log_img = np.log(np.maximum(smooth, 0.0) + 10.0)
    sigma_big = max(7.0, min(28.0, float(min(h, w)) * float(sigma_ratio)))
    hp = log_img - cv2.GaussianBlur(log_img, (0, 0), sigmaX=sigma_big, borderType=cv2.BORDER_REFLECT101)
    # 设标准差下限 0.04，防止纯色水面/无纹理暗角图把微弱噪点放大成假纹理。
    norm = hp / max(float(np.std(hp)), 0.04)
    if not as_uint8:
        return norm.astype(np.float32)
    return np.clip(128.0 + norm * 38.0, 0.0, 255.0).astype(np.uint8)


def _dynamic_label_mask(img: Frame) -> MaskBool:
    """屏蔽紧凑动态前景标签（浮空白字昵称+深描边外环、四边离屏 `◀/▶/▲/▼` 字条、亮橙箭头），不误伤大雪原。"""
    h, w = img.shape[:2]
    mask = np.zeros((h, w), dtype=bool)
    if img.ndim != 3 or img.shape[2] < 3 or h < 24 or w < 32:
        return mask
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lab_l = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[:, :, 0]
    hh, ss, vv = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    white_hi = ((ss <= 42) & (vv >= 232)).astype(np.uint8)
    orange_hi = ((hh >= 6) & (hh <= 21) & (ss >= 165) & (vv >= 175)).astype(np.uint8)
    max_area, max_bh, max_bw = max(90, int(h * w * 0.006)), max(12, int(h * 0.14)), max(24, int(w * 0.16))
    # 画面内部白块必须紧邻深色描边外环 (L<=145 占比 >=0.25)，避免把冬季果园树间纯白亮雪误挖为动态洞。
    nw_cc, w_lbl, w_st, _ = cv2.connectedComponentsWithStats(white_hi, connectivity=8)
    k5 = np.ones((5, 5), dtype=np.uint8)
    for i in range(1, nw_cc):
        x, y, bw, bh, area = (int(w_st[i, c]) for c in range(5))
        if not (4 <= area <= max_area and bh <= max_bh and bw <= max_bw):
            continue
        x0, y0, x1, y1 = max(0, x - 2), max(0, y - 2), min(w, x + bw + 2), min(h, y + bh + 2)
        cm = (w_lbl[y0:y1, x0:x1] == i).astype(np.uint8)
        ring = (cv2.dilate(cm, k5) > 0) & (cm == 0)
        if np.any(ring) and float(np.mean(lab_l[y0:y1, x0:x1][ring] <= 145)) >= 0.25:
            mask[y0:y1, x0:x1] |= cm > 0
    # 亮橙前景仅屏蔽 >=18px 的玩家大/中橙三角，避开果树冠上 2..12px 的红橙果实小点。
    no_cc, o_lbl, o_st, _ = cv2.connectedComponentsWithStats(orange_hi, connectivity=8)
    if no_cc > 1:
        keep_o = np.zeros(no_cc, dtype=bool)
        keep_o[1:] = (
            (o_st[1:, cv2.CC_STAT_AREA] >= 18)
            & (o_st[1:, cv2.CC_STAT_AREA] <= max_area)
            & (o_st[1:, cv2.CC_STAT_HEIGHT] <= max_bh)
            & (o_st[1:, cv2.CC_STAT_WIDTH] <= max_bw)
        )
        mask |= keep_o[o_lbl]

    if np.any(mask):
        # 将紧邻亮白文字的深色描边外环 (L<=145) 一并掩蔽，消除拼接顶边半透明黑框残影。
        near_text = cv2.dilate(mask.astype(np.uint8), np.ones((7, 7), dtype=np.uint8)) > 0
        mask = (cv2.dilate(mask.astype(np.uint8), _DILATE_KERNEL, iterations=1) > 0) | (near_text & (lab_l <= 145))

    # 四边离屏带（顶/底 45px、左/右 80px）：整块掩蔽「亮白字 + 深描边」离屏浮动名字框。
    if h >= 120 and w >= 240:
        by_b, bx_b = min(45, max(12, h // 7)), min(80, max(18, w // 10))
        border = np.zeros((h, w), dtype=bool)
        border[:by_b, :] = True
        border[h - by_b :, :] = True
        border[:, :bx_b] = True
        border[:, w - bx_b :] = True
        mw = border & (ss <= 55) & (vv >= 210)
        if np.any(mw):
            md = border & (lab_l <= 145) & (ss <= 70)
            # 仅保留紧邻深色描边的白字笔画，避免边带大片雪地紧靠暗角悬崖时被整块误掩蔽。
            mw_outlined = mw & (cv2.dilate(md.astype(np.uint8), k5) > 0)
            if np.any(mw_outlined):
                mw_dil = cv2.dilate(mw_outlined.astype(np.uint8), np.ones((7, 13), dtype=np.uint8))
                nb_cc, b_lbl, b_st, _ = cv2.connectedComponentsWithStats(mw_dil, connectivity=8)
                area_cap = min(4000, int(h * w * 0.012))
                for k in range(1, nb_cc):
                    x, y, bw, bh, area = (int(b_st[k, c]) for c in range(5))
                    if 20 <= area <= area_cap and bw <= 125 and bh <= 40:
                        if float(np.mean(md[y : y + bh, x : x + bw])) >= 0.14:
                            bx0, by0, bx1, by1 = max(0, x - 4), max(0, y - 4), min(w, x + bw + 4), min(h, y + bh + 4)
                            mask[by0:by1, bx0:bx1] |= cv2.dilate((b_lbl[by0:by1, bx0:bx1] == k).astype(np.uint8), np.ones((7, 7), dtype=np.uint8)) > 0
    return mask


def _ncc_2d(a: Frame, b: Frame, valid_mask: MaskBool | None = None) -> float:
    """计算两个同尺寸区域的归一化互相关（NCC ∈ [-1, 1]）。"""
    if a.shape != b.shape or a.size == 0:
        return 0.0
    use_m = valid_mask is not None and int(np.count_nonzero(valid_mask)) >= 64
    va = (a[valid_mask] if use_m else a.ravel()).astype(np.float32, copy=False)
    vb = (b[valid_mask] if use_m else b.ravel()).astype(np.float32, copy=False)
    va_c = va - float(np.mean(va))
    vb_c = vb - float(np.mean(vb))
    denom = math.sqrt(float(np.dot(va_c, va_c)) * float(np.dot(vb_c, vb_c)))
    if denom <= 1e-6:
        return 0.0
    val = float(np.dot(va_c, vb_c)) / denom
    return val if math.isfinite(val) else 0.0


def _overlap_highpass_ncc(
    prev_hp: Frame,
    curr_hp: Frame,
    bg_dx: float,
    bg_dy: float,
    *,
    prev_dyn: MaskBool | None = None,
    curr_dyn: MaskBool | None = None,
    margin_ratio: float = 0.08,
) -> tuple[float, int]:
    """验证候选背景平移 `(bg_dx, bg_dy)` 在真实重叠区的高通 NCC 与有效像素数。"""
    ph, pw = prev_hp.shape[:2]
    ch, cw = curr_hp.shape[:2]
    dx, dy = int(round(bg_dx)), int(round(bg_dy))
    mx, my = max(0, int(min(pw, cw) * margin_ratio)), max(0, int(min(ph, ch) * margin_ratio))
    cx0, cy0 = max(mx, mx + dx), max(my, my + dy)
    cx1, cy1 = min(cw - mx, pw - mx + dx), min(ch - my, ph - my + dy)
    if (cx1 - cx0) < 20 or (cy1 - cy0) < 20:
        return (0.0, 0)
    px0, py0, px1, py1 = cx0 - dx, cy0 - dy, cx1 - dx, cy1 - dy
    p_sub, c_sub = prev_hp[py0:py1, px0:px1], curr_hp[cy0:cy1, cx0:cx1]
    valid: MaskBool | None = None
    if prev_dyn is not None or curr_dyn is not None:
        valid = np.ones(p_sub.shape, dtype=bool)
        if prev_dyn is not None:
            valid &= ~prev_dyn[py0:py1, px0:px1]
        if curr_dyn is not None:
            valid &= ~curr_dyn[cy0:cy1, cx0:cx1]
    area = int(np.count_nonzero(valid)) if valid is not None else int(p_sub.size)
    return (_ncc_2d(p_sub, c_sub, valid), area)


def _step_allowed(
    sx: Any,
    sy: Any,
    expected_sign: tuple[int, int] | None,
    min_step_px: float,
    max_step_px: float,
    max_cross_px: float,
    ncc_zero: float,
) -> Any:
    """标量/ndarray 通用的镜头步长先验约束（无先验且画面已剧变时拒绝微小假零位移）。"""
    mag = np.hypot(sx, sy)
    if expected_sign is not None:
        esx, esy = int(expected_sign[0]), int(expected_sign[1])
        if esx != 0 and esy == 0:
            return (sx * esx >= min_step_px) & (np.abs(sx) <= max_step_px) & (np.abs(sy) <= max_cross_px)
        if esy != 0 and esx == 0:
            return (sy * esy >= min_step_px) & (np.abs(sy) <= max_step_px) & (np.abs(sx) <= max_cross_px)
        if esx != 0 and esy != 0:
            return (sx * esx >= min_step_px * 0.5) & (sy * esy >= min_step_px * 0.5) & (mag <= max_step_px)
        return (mag >= 2.0) & (mag <= max_step_px)
    min_mag = min_step_px if ncc_zero < 0.72 else 2.0
    return (mag >= min_mag) & (mag <= max_step_px)


def _orb_ransac_shift(
    ref_u8: Frame,
    curr_u8: Frame,
    *,
    ref_mask: Frame | None = None,
    curr_mask: Frame | None = None,
) -> tuple[bool, float, float, float]:
    """在灰度或高通 uint8 图上运行 ORB + RANSAC 4-DOF 相似变换估移。"""
    gh, gw = ref_u8.shape[:2]
    kp1, des1 = _PANO_ORB.detectAndCompute(ref_u8, _EMPTY_ORB_MASK if ref_mask is None else ref_mask)
    kp2, des2 = _PANO_ORB.detectAndCompute(curr_u8, _EMPTY_ORB_MASK if curr_mask is None else curr_mask)
    if des1 is None or des2 is None or len(kp1) < 10 or len(kp2) < 10:
        return (False, 0.0, 0.0, 0.0)
    good = [
        m
        for pair in _PANO_BF.knnMatch(des1, des2, k=2)
        if len(pair) == 2
        for m, n in (pair,)
        if m.distance < 0.76 * n.distance
    ]
    if len(good) < 10:
        return (False, 0.0, 0.0, 0.0)
    src = np.asarray([kp1[m.queryIdx].pt for m in good], dtype=np.float32).reshape(-1, 1, 2)
    dst = np.asarray([kp2[m.trainIdx].pt for m in good], dtype=np.float32).reshape(-1, 1, 2)
    mat, inliers = cv2.estimateAffinePartial2D(
        src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.5, maxIters=1500, confidence=0.99
    )
    if mat is None or inliers is None:
        return (False, 0.0, 0.0, 0.0)
    n_in = int(np.count_nonzero(inliers))
    in_ratio = n_in / float(len(good))
    scale = float(math.hypot(mat[0, 0], mat[1, 0]))
    angle_deg = float(math.degrees(math.atan2(mat[1, 0], mat[0, 0])))
    if n_in >= 10 and in_ratio >= 0.25 and abs(angle_deg) <= 4.0 and 0.94 <= scale <= 1.06:
        cx, cy = gw * 0.5, gh * 0.5
        tx = float(mat[0, 0] * cx + mat[0, 1] * cy + mat[0, 2] - cx)
        ty = float(mat[1, 0] * cx + mat[1, 1] * cy + mat[1, 2] - cy)
        if math.isfinite(tx) and math.isfinite(ty):
            return (True, tx, ty, min(1.0, in_ratio))
    return (False, 0.0, 0.0, 0.0)


def estimate_tile_shift(
    prev_img: Frame,
    curr_img: Frame,
    *,
    expected_sign: tuple[int, int] | None = None,
    min_step_px: float = 16.0,
    max_step_px: float = 420.0,
    max_cross_px: float = 120.0,
    inner_margin_ratio: float = 0.14,
    zero_ncc_dup_thresh: float = 0.94,
    return_reason: bool = False,
    orb_shift_fn: Callable[..., tuple[bool, float, float, float]] | None = None,
    phase_correlate_fn: Callable[..., Any] | None = None,
) -> tuple[bool, float, float, float] | tuple[bool, float, float, float, str]:
    """估算 `curr_img` 相对 `prev_img` 的背景平移量 `(bg_dx, bg_dy)`（镜头步长 `step = -bg`）。"""
    orb_fn = _orb_ransac_shift if orb_shift_fn is None else orb_shift_fn
    pc_fn = cv2.phaseCorrelate if phase_correlate_fn is None else phase_correlate_fn

    def _ret(ok: bool, dx: float, dy: float, conf: float, reason: str) -> (
        tuple[bool, float, float, float] | tuple[bool, float, float, float, str]
    ):
        return (ok, dx, dy, conf, reason) if return_reason else (ok, dx, dy, conf)

    prev_g, curr_g = _to_gray(prev_img), _to_gray(curr_img)
    ph, pw = prev_g.shape[:2]
    ch, cw = curr_g.shape[:2]
    if min(ph, pw, ch, cw) < 32:
        return _ret(False, 0.0, 0.0, 0.0, "too_small")

    prev_hp = _highpass_map_feature(prev_g, as_uint8=False)
    curr_hp = _highpass_map_feature(curr_g, as_uint8=False)
    mx = max(2, int(min(pw, cw) * inner_margin_ratio))
    my = max(2, int(min(ph, ch) * min(0.14, inner_margin_ratio)))
    p_inner = prev_hp[my : ph - my, mx : pw - mx]
    c_inner = curr_hp[my : ch - my, mx : cw - mx]
    # 纯色 + 5× 径向暗角因二阶曲率在内区仍有 ~0.10 残差 std，设 0.18 门槛避免误判为 duplicate_end。
    if float(np.std(p_inner)) < 0.18 or float(np.std(c_inner)) < 0.18:
        return _ret(False, 0.0, 0.0, 0.0, "low_texture")

    prev_dyn = _dynamic_label_mask(prev_img) if prev_img.ndim == 3 else None
    curr_dyn = _dynamic_label_mask(curr_img) if curr_img.ndim == 3 else None
    ncc_zero = 0.0
    if ph == ch and pw == cw and p_inner.shape[0] >= 16 and p_inner.shape[1] >= 16:
        z_mask: MaskBool | None = None
        if prev_dyn is not None or curr_dyn is not None:
            z_mask = np.ones(p_inner.shape, dtype=bool)
            if prev_dyn is not None:
                z_mask &= ~prev_dyn[my : ph - my, mx : pw - mx]
            if curr_dyn is not None:
                z_mask &= ~curr_dyn[my : ch - my, mx : cw - mx]
        ncc_zero = _ncc_2d(p_inner, c_inner, z_mask)
        if ncc_zero >= float(zero_ncc_dup_thresh):
            return _ret(False, 0.0, 0.0, float(ncc_zero), "duplicate_end")

    def _ok_prior(bdx: float, bdy: float) -> bool:
        return math.isfinite(bdx) and math.isfinite(bdy) and bool(
            _step_allowed(-bdx, -bdy, expected_sign, min_step_px, max_step_px, max_cross_px, ncc_zero)
        )

    candidates: list[tuple[float, float, str]] = []
    reject_reason = "no_candidate"

    # 1. 高通 ORB + RANSAC（屏蔽外圈强暗角与动态前景标签）
    prev_u8 = np.clip(128.0 + prev_hp * 38.0, 0.0, 255.0).astype(np.uint8)
    curr_u8 = np.clip(128.0 + curr_hp * 38.0, 0.0, 255.0).astype(np.uint8)
    p_mask, c_mask = np.zeros((ph, pw), dtype=np.uint8), np.zeros((ch, cw), dtype=np.uint8)
    p_mask[my : ph - my, mx : pw - mx] = 255
    c_mask[my : ch - my, mx : cw - mx] = 255
    if prev_dyn is not None:
        p_mask[prev_dyn] = 0
    if curr_dyn is not None:
        c_mask[curr_dyn] = 0
    ok_orb, odx, ody, _ = orb_fn(prev_u8, curr_u8, ref_mask=p_mask, curr_mask=c_mask)
    if ok_orb:
        if _ok_prior(odx, ody):
            candidates.append((odx, ody, "orb"))
        else:
            reject_reason = (
                "degenerate_near_zero"
                if (expected_sign is None and math.hypot(odx, ody) < min_step_px and ncc_zero < 0.72)
                else "prior_violation"
            )

    # 2. 受方向/步长先验窗口约束的高通 matchTemplate（按 expected_sign 选重叠侧内框）
    prev_clean = np.where(prev_dyn, 0.0, prev_hp) if prev_dyn is not None else prev_hp
    curr_clean = np.where(curr_dyn, 0.0, curr_hp) if curr_dyn is not None else curr_hp
    if expected_sign is not None and expected_sign[0] > 0 and expected_sign[1] == 0:
        tpl_boxes = [(mx, my, int(cw * 0.54), ch - my), (mx, my, int(cw * 0.38), ch - my)]
    elif expected_sign is not None and expected_sign[0] < 0 and expected_sign[1] == 0:
        tpl_boxes = [(int(cw * 0.46), my, cw - mx, ch - my), (int(cw * 0.62), my, cw - mx, ch - my)]
    elif expected_sign is not None and expected_sign[1] > 0 and expected_sign[0] == 0:
        tpl_boxes = [(mx, my, cw - mx, int(ch * 0.54)), (mx, my, cw - mx, int(ch * 0.38))]
    elif expected_sign is not None and expected_sign[1] < 0 and expected_sign[0] == 0:
        tpl_boxes = [(mx, int(ch * 0.46), cw - mx, ch - my), (mx, int(ch * 0.62), cw - mx, ch - my)]
    elif expected_sign is not None and expected_sign[0] != 0 and expected_sign[1] != 0:
        # 对角弦位移（如 2D 蛇形跳过拐角瓦片后 NW->SE）：取重叠象限内框，避免全高/全宽模板越出 prev 边界。
        qx0, qx1 = (mx, int(cw * 0.54)) if expected_sign[0] > 0 else (int(cw * 0.46), cw - mx)
        qy0, qy1 = (my, int(ch * 0.54)) if expected_sign[1] > 0 else (int(ch * 0.46), ch - my)
        tpl_boxes = [(qx0, qy0, qx1, qy1), (int(cw * 0.25), int(ch * 0.22), int(cw * 0.75), int(ch * 0.78))]
    else:
        # 左右/上下内框取 0.42/0.58，可覆盖高达 ~58% 视口宽/高的大步拖拽（如 720px 单次横拖）。
        tpl_boxes = [
            (int(cw * 0.25), int(ch * 0.18), int(cw * 0.75), int(ch * 0.82)),
            (mx, my, int(cw * 0.42), ch - my),
            (int(cw * 0.58), my, cw - mx, ch - my),
            (mx, my, cw - mx, int(ch * 0.42)),
            (mx, int(ch * 0.58), cw - mx, ch - my),
        ]
    for tx0, ty0, tx1, ty1 in tpl_boxes:
        if (tx1 - tx0) < 24 or (ty1 - ty0) < 24 or (tx1 - tx0) >= pw or (ty1 - ty0) >= ph:
            continue
        tpl = curr_clean[ty0:ty1, tx0:tx1]
        if float(np.std(tpl)) < 0.08:
            continue
        raw_res = cv2.matchTemplate(prev_clean, tpl, cv2.TM_CCOEFF_NORMED)
        res = np.where(np.isfinite(raw_res), raw_res, -1.0)
        sx_g = np.arange(res.shape[1], dtype=np.float32)[None, :] - float(tx0)
        sy_g = np.arange(res.shape[0], dtype=np.float32)[:, None] - float(ty0)
        allow = _step_allowed(sx_g, sy_g, expected_sign, min_step_px, max_step_px, max_cross_px, ncc_zero)
        if not np.any(allow):
            reject_reason = "prior_violation"
            continue
        _, max_v, _, max_loc = cv2.minMaxLoc(np.where(allow, res, -2.0))
        if float(max_v) >= 0.42:
            candidates.append((float(tx0 - max_loc[0]), float(ty0 - max_loc[1]), "tpl"))

    # 3. 中心裁剪高通 phaseCorrelate 补充候选
    if ph == ch and pw == cw and p_inner.shape[0] >= 32 and p_inner.shape[1] >= 32:
        r_c, c_c = prev_clean[my : ph - my, mx : pw - mx], curr_clean[my : ch - my, mx : cw - mx]
        (pdx, pdy), resp = pc_fn(r_c, c_c, cv2.createHanningWindow((r_c.shape[1], r_c.shape[0]), cv2.CV_32F))
        if resp >= 0.20 and _ok_prior(pdx, pdy):
            candidates.append((float(pdx), float(pdy), "phase"))

    if not candidates:
        return _ret(False, 0.0, 0.0, 0.0, reject_reason)

    min_ov_area = max(400, int(p_inner.size * 0.16))
    best: tuple[float, float, float, str] | None = None
    best_raw_ncc = 0.0
    for cdx, cdy, tag in candidates:
        ov_ncc, ov_area = _overlap_highpass_ncc(
            prev_hp,
            curr_hp,
            cdx,
            cdy,
            prev_dyn=prev_dyn,
            curr_dyn=curr_dyn,
            margin_ratio=min(0.10, inner_margin_ratio * 0.7),
        )
        if ov_area < min_ov_area:
            continue
        best_raw_ncc = max(best_raw_ncc, ov_ncc)
        if ov_ncc < 0.42:
            continue
        if expected_sign is not None and ncc_zero < 0.85 and ov_ncc < 0.55 and ov_ncc <= (ncc_zero + 0.08):
            continue
        if best is None or ov_ncc > best[2] + (0.02 if best[3] == "orb" and tag != "orb" else 0.0):
            best = (cdx, cdy, ov_ncc, tag)

    if best is None:
        return _ret(False, 0.0, 0.0, float(best_raw_ncc), "low_overlap_ncc")
    return _ret(True, float(best[0]), float(best[1]), float(min(1.0, best[2])), f"ok:{best[3]}")


def estimate_bg_shift_robust(
    ref_img: Frame,
    curr_img: Frame,
    *,
    orb_shift_fn: Callable[..., tuple[bool, float, float, float]] | None = None,
    phase_correlate_fn: Callable[..., Any] | None = None,
    tile_shift_fn: Callable[..., Any] | None = None,
) -> tuple[bool, float, float, float]:
    """去暗角加固版两帧地图背景平移估计 `(ok, bg_dx, bg_dy, conf)`。

    供 `map_player_loc._estimate_raw_bg_shift` 复用：优先在对数高通图上运行 ORB / 相位相关，
    抑制 5× 径向暗角导致的假 `(+0, +0)` 锁死；无暗角低对比图自动回退原灰度。
    """
    orb_fn = _orb_ransac_shift if orb_shift_fn is None else orb_shift_fn
    pc_fn = cv2.phaseCorrelate if phase_correlate_fn is None else phase_correlate_fn
    ts_fn = estimate_tile_shift if tile_shift_fn is None else tile_shift_fn

    ref_g, curr_g = _to_gray(ref_img), _to_gray(curr_img)
    gh, gw = ref_g.shape[:2]
    if min(gh, gw) < 20 or curr_g.shape != ref_g.shape:
        return (False, 0.0, 0.0, 0.0)
    vignetted = max(estimate_vignette_ratio(ref_g), estimate_vignette_ratio(curr_g)) >= 1.55
    ref_hp = _highpass_map_feature(ref_g, as_uint8=False)
    curr_hp = _highpass_map_feature(curr_g, as_uint8=False)
    ref_u8 = np.clip(128.0 + ref_hp * 38.0, 0.0, 255.0).astype(np.uint8)
    curr_u8 = np.clip(128.0 + curr_hp * 38.0, 0.0, 255.0).astype(np.uint8)
    mx = int(gw * 0.10) if (vignetted and gw >= 80) else 0
    my = int(gh * 0.08) if (vignetted and gh >= 60) else 0
    inner_mask: Frame | None = None
    if mx > 0 or my > 0:
        inner_mask = np.zeros((gh, gw), dtype=np.uint8)
        inner_mask[my : gh - my, mx : gw - mx] = 255
    r_in, c_in = ref_hp[my : gh - my, mx : gw - mx], curr_hp[my : gh - my, mx : gw - mx]
    ncc_zero = _ncc_2d(r_in, c_in)

    def _fake_zero(tx: float, ty: float) -> bool:
        return vignetted and math.hypot(tx, ty) < 2.0 and ncc_zero < 0.72

    if float(np.std(ref_u8)) >= 6.0 and float(np.std(curr_u8)) >= 6.0:
        ok, tx, ty, conf = orb_fn(ref_u8, curr_u8, ref_mask=inner_mask, curr_mask=inner_mask)
        if ok and not _fake_zero(tx, ty):
            return (True, tx, ty, conf)
        if min(r_in.shape[:2]) >= 24:
            hann = cv2.createHanningWindow((r_in.shape[1], r_in.shape[0]), cv2.CV_32F)
            (sx, sy), resp = pc_fn(r_in, c_in, hann)
            if math.isfinite(sx) and math.isfinite(sy) and resp >= 0.22 and not _fake_zero(sx, sy):
                return (True, float(sx), float(sy), float(min(1.0, max(0.0, resp))))
        # 大步拖拽（如 probe_key_moment 单次 720px 横拖）低重叠/低角点时，回退高通子块 matchTemplate + 重叠 NCC。
        if ncc_zero < 0.72 and min(gh, gw) >= 48:
            ts_kwargs: dict[str, Any] = {
                "expected_sign": None,
                "min_step_px": max(12.0, min(gh, gw) * 0.04),
                "max_step_px": float(math.hypot(gw, gh)) * 0.85,
                "inner_margin_ratio": 0.10 if vignetted else 0.08,
            }
            if ts_fn is estimate_tile_shift:
                ts_kwargs["orb_shift_fn"] = orb_fn
                ts_kwargs["phase_correlate_fn"] = pc_fn
            ok_t, tdx, tdy, tconf = ts_fn(ref_img, curr_img, **ts_kwargs)[:4]
            if ok_t and not _fake_zero(tdx, tdy):
                return (True, float(tdx), float(tdy), float(tconf))
    if vignetted:
        return (False, 0.0, 0.0, 0.0)

    ok_raw, rtx, rty, rconf = orb_fn(ref_g, curr_g)
    if ok_raw:
        return (True, rtx, rty, rconf)
    (sx_f, sy_f), resp_f = pc_fn(
        ref_g.astype(np.float32),
        curr_g.astype(np.float32),
        cv2.createHanningWindow((gw, gh), cv2.CV_32F),
    )
    if math.isfinite(sx_f) and math.isfinite(sy_f) and resp_f >= 0.22:
        return (True, float(sx_f), float(sy_f), float(min(1.0, max(0.0, resp_f))))
    return (False, 0.0, 0.0, 0.0)


def _detect_protruding_pier_x(
    sand_mask: MaskBool,
    hsv: Frame,
    west_x: float,
    east_x: float,
    mid0: int,
    mid1: int,
) -> float | None:
    """通过黄沙带/栈桥平台向南突入海面的下轮廓检测木栈桥中心 X（补盲低饱和/冷夜地图）。"""
    ph, pw = sand_mask.shape[:2]
    hh, ss, vv = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    sea = (hh >= 70) & (hh <= 118) & (ss >= 85) & (vv >= 35)
    deck_cand = sand_mask | ((~sea) & (vv >= 48) & (ss <= 155) & ((hh <= 42) | (hh >= 155)))
    n_cc, lbl = cv2.connectedComponents(deck_cand.astype(np.uint8), connectivity=8)
    keep_s = np.zeros(n_cc, dtype=bool)
    keep_s[lbl[sand_mask]] = True
    keep_s[0] = False
    shore_ext = keep_s[lbl]
    if not np.any(shore_ext):
        shore_ext = sand_mask

    wx_i, ex_i = max(0, int(round(west_x))), min(pw - 1, int(round(east_x)))
    span = ex_i - wx_i
    if span < 60 or mid1 <= mid0 + 8:
        return None
    ys_col = np.full(pw, -1, dtype=np.int32)
    for cx in range(wx_i, ex_i + 1):
        col_ys = np.flatnonzero(shore_ext[:, cx])
        if col_ys.size > 0:
            ys_col[cx] = int(col_ys[-1])
    inner_valid = ys_col[mid0:mid1][ys_col[mid0:mid1] >= 0]
    if inner_valid.size < 20:
        return None
    med_y = float(np.median(inner_valid))
    min_prot = max(12.0, float(ph) * 0.10)
    nb_near, nb_far = max(18, int(span * 0.06)), max(38, int(span * 0.22))
    min_w, max_w = max(6, int(span * 0.015)), max(20, int(span * 0.30))

    best_run: tuple[int, int] | None = None
    best_score, run_start = 0.0, None
    for cx in range(mid0, mid1 + 1):
        is_prot = False
        if cx < mid1 and ys_col[cx] >= 0:
            nb_l = ys_col[max(wx_i, cx - nb_far) : max(wx_i, cx - nb_near)]
            nb_r = ys_col[min(ex_i + 1, cx + nb_near) : min(ex_i + 1, cx + nb_far)]
            nb_all = np.concatenate((nb_l[nb_l >= 0], nb_r[nb_r >= 0]))
            local_base = float(np.median(nb_all)) if nb_all.size >= 10 else med_y
            is_prot = float(ys_col[cx]) >= (max(med_y, local_base) + min_prot)
        if is_prot:
            run_start = cx if run_start is None else run_start
        elif run_start is not None:
            rw = cx - run_start
            if min_w <= rw <= max_w:
                score = rw * float(np.max(ys_col[run_start:cx]) - med_y)
                if score > best_score:
                    best_score, best_run = score, (run_start, cx - 1)
            run_start = None
    return 0.5 * float(best_run[0] + best_run[1]) if best_run is not None else None


def detect_pano_coast_bounds(pano_bgr: Frame) -> tuple[float, float, float | None]:
    """从拼接后的南海岸全景图中估算沙滩西端、东端及木栈桥中心 X 坐标。"""
    ph, pw = pano_bgr.shape[:2]
    if ph <= 0 or pw <= 0:
        return (0.0, 1.0, None)
    hsv = cv2.cvtColor(pano_bgr, cv2.COLOR_BGR2HSV)
    hh, ss, vv = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    rb_diff = pano_bgr[:, :, 2].astype(np.int16) - pano_bgr[:, :, 0].astype(np.int16)
    sand = (hh >= 10) & (hh <= 38) & (ss >= 65) & (vv >= 120)
    sand_dim = (hh >= 10) & (hh <= 38) & (ss >= 60) & (vv >= 48) & (rb_diff > 12)
    if np.any(sand):
        # 向量化连通域 LUT 替代 O(n_cc * H * W) 逐块扫描，大尺寸全岛全景从 ~8s 降至 ~0.01s 且结果逐像素等价。
        n_cc, lbl = cv2.connectedComponents(sand_dim.astype(np.uint8), connectivity=8)
        keep_lbl = np.zeros(n_cc, dtype=bool)
        keep_lbl[lbl[sand]] = True
        keep_lbl[0] = False
        sand_ext = sand | keep_lbl[lbl]
    else:
        sand_ext = sand_dim

    xs = np.flatnonzero(np.sum(sand_ext, axis=0) >= max(3, int(round(ph * 0.06))))
    if xs.size < max(10, int(round(pw * 0.12))):
        return (float(pw) * 0.08, float(pw) * 0.92, None)
    west_x, east_x = float(xs[0]), float(xs[-1])
    if (east_x - west_x) < max(20.0, float(pw) * 0.15):
        return (float(pw) * 0.08, float(pw) * 0.92, None)

    mid0, mid1 = int(west_x + (east_x - west_x) * 0.22), int(west_x + (east_x - west_x) * 0.78)
    pier_x: float | None = None
    if mid1 > mid0 + 8:
        wood = (
            ((hh[:, mid0:mid1] <= 16) | (hh[:, mid0:mid1] >= 170))
            & (ss[:, mid0:mid1] >= 90)
            & (vv[:, mid0:mid1] >= 45)
            & (vv[:, mid0:mid1] <= 170)
        )
        w_cols = np.sum(wood, axis=0)
        pk = int(np.argmax(w_cols))
        if int(w_cols[pk]) >= max(4, int(round(ph * 0.05))):
            pier_x = float(mid0 + pk)
        else:
            # 低饱和/冷夜/卡通地图下，通过黄沙带南向伸海凸起轮廓补盲检测栈桥。
            pier_x = _detect_protruding_pier_x(sand_ext, hsv, west_x, east_x, mid0, mid1)
    return (west_x, east_x, pier_x)


__all__ = [
    "_DILATE_KERNEL",
    "_PANO_BF",
    "_PANO_ORB",
    "_detect_protruding_pier_x",
    "_dynamic_label_mask",
    "_highpass_map_feature",
    "_ncc_2d",
    "_ocr_hit_center",
    "_orb_ransac_shift",
    "_overlap_highpass_ncc",
    "_step_allowed",
    "_to_gray",
    "detect_pano_coast_bounds",
    "estimate_bg_shift_robust",
    "estimate_tile_shift",
    "estimate_vignette_ratio",
]

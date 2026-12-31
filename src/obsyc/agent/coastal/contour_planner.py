"""Coastal fishing contour planner."""

from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np

from obsyc.agent.img_types import Frame
from obsyc.agent import video_annotations
from obsyc.agent.time_budget import timed_fn

from .models import coastal_reference_frame, CoastlineState, Contour2DPlan
from .ocean_mask import build_hud_mask, segment_open_ocean


@dataclass(frozen=True)
class ShoreFeatures:
    """Rotation- and translation-invariant ORB features on static shore scenery."""

    keypoints: tuple[cv2.KeyPoint, ...]
    descriptors: Frame | None


_SHORE_ORB = cv2.ORB.create(nfeatures=500)
_SHORE_BF = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)


def detect_ocean_side(bgr: Frame, ocean_mask: Frame) -> str | None:
    """Infer whether deep ocean lies on the `"left"` or `"right"` half of the screen."""
    band = ocean_mask[110:600, :]
    mid = band.shape[1] // 2
    left_ratio = float(np.mean(band[:, :mid] > 0))
    right_ratio = float(np.mean(band[:, mid:] > 0))
    if max(left_ratio, right_ratio) < 0.04:
        return None
    if abs(left_ratio - right_ratio) < 0.02:
        return "left" if left_ratio >= right_ratio else "right"
    return "left" if left_ratio > right_ratio else "right"


def extend_ocean_with_surf(
    bgr: Frame,
    ocean_mask: Frame,
    *,
    pier_mask: Frame | None = None,
    horizontal_scale: float = 1.0,
) -> Frame:
    """Attach connected bright cool-white nearshore surf foam to `ocean_mask` for steering only.

    On sunlit beaches (e.g. daytime bright surf), animated white/pale-aqua surf foam can span
    180-260 px between the invisible water collider and the deep turquoise ocean mask. Including
    only cool/neutral bright surf pixels strictly connected to an already-confirmed ocean body
    (within a bounded nearshore strip, excluding piers, warm dry sand, and the player avatar)
    keeps coastline steering on walkable sand instead of driving head-first into the water wall.
    """
    bgr = coastal_reference_frame(bgr, horizontal_scale)
    if (
        bgr.size == 0
        or ocean_mask.size == 0
        or int(np.count_nonzero(ocean_mask)) < 15000
    ):
        return ocean_mask

    h, w = ocean_mask.shape[:2]
    sw, sh = max(16, w // 2), max(16, h // 2)
    bgr_s = cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA)
    oc_s = cv2.resize(ocean_mask, (sw, sh), interpolation=cv2.INTER_NEAREST)

    b = bgr_s[:, :, 0].astype(np.int16)
    g = bgr_s[:, :, 1].astype(np.int16)
    r = bgr_s[:, :, 2].astype(np.int16)
    v = np.maximum(np.maximum(b, g), r)

    # Cool/neutral bright white surf foam or pale-aqua sunlit surf:
    # - V >= 175 and R >= 120 require genuine bright white/pale foam, excluding night shadows,
    #   dark boulders, wet sand, and glowing cyan night water caustics (high B/G, low R);
    # - B >= R - 10 & G >= R - 5 excludes warm dry/sunset sand (B - R ~ -55..-80);
    # - B - G >= -18 excludes bright yellow-green inland grass.
    cool_surf = (
        (v >= 175)
        & (r >= 120)
        & ((b - r) >= -10)
        & ((g - r) >= -5)
        & ((b - g) >= -18)
    ).astype(np.uint8) * 255

    if pier_mask is not None and pier_mask.size > 0:
        pr_s = cv2.resize(pier_mask, (sw, sh), interpolation=cv2.INTER_NEAREST)
        cool_surf[pr_s > 0] = 0
    # Exclude the player avatar silhouette so bright white/cyan outfits never bridge surf inland.
    cv2.circle(cool_surf, (sw // 2, int(sh * 0.58)), max(12, int(sw * 0.038)), (0,), -1)

    near_oc = cv2.dilate(oc_s, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33)), iterations=5)
    cand = cv2.bitwise_and(cool_surf, near_oc)
    if int(np.count_nonzero(cand)) < 400:
        return ocean_mask

    cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    union = cv2.bitwise_or(oc_s, cand)
    num, lbl, _, _ = cv2.connectedComponentsWithStats(union)
    out_s = oc_s.copy()
    for comp in range(1, num):
        if np.any(oc_s[lbl == comp] > 0):
            out_s[lbl == comp] = 255
    return cv2.resize(out_s, (w, h), interpolation=cv2.INTER_NEAREST)


def _row_shoreline_edge(
    row: Frame,
    ocean_side: str,
    *,
    center_x: int,
    bridge_px: int = 48,
    min_run_px: int = 25,
) -> float | None:
    """提取单行内属于当前巡逻海侧（`ocean_side`）的陆海交界点 `x`。

    在细长半岛、岬角或圆弧凸滩尖端，海面会从画面顶端同时绕到角色左右两侧并连成同一连通域；
    若简单取整行最左/最右像素，会将半岛另一侧的对岸海面错当成本侧岸线，导致镜头左右来回抖动。
    此处先合并 `< bridge_px` 的碎浪空隙得到连续海面区段，再以角色所在陆地中心列 `center_x`
    为参考，只选取当前海侧的陆海交界，同时完整保留 90° 内凹深水墙横跨画面时的内陆转向信号。
    """
    xs = np.nonzero(row)[0]
    if xs.size < min_run_px:
        return None
    gaps = np.nonzero(np.diff(xs) >= bridge_px)[0]
    starts = np.concatenate(([0], gaps + 1))
    ends = np.concatenate((gaps, [xs.size - 1]))
    runs = [
        (int(xs[s]), int(xs[e]))
        for s, e in zip(starts, ends)
        if (int(xs[e]) - int(xs[s]) + 1) >= min_run_px
    ]
    if not runs:
        return None

    w = int(row.size)
    if ocean_side == "right":
        for idx, (r0, r1) in enumerate(runs):
            if r0 <= center_x <= r1:
                if idx + 1 < len(runs) and (runs[idx + 1][0] - r1) >= 100 and r0 <= 120:
                    return float(runs[idx + 1][0])
                return float(r0)
        right_runs = [r for r in runs if r[0] > center_x]
        return float(right_runs[0][0]) if right_runs else None

    for idx, (r0, r1) in enumerate(runs):
        if r0 <= center_x <= r1:
            if idx - 1 >= 0 and (r0 - runs[idx - 1][1]) >= 100 and r1 >= (w - 120):
                return float(runs[idx - 1][1])
            return float(r1)
    left_runs = [r for r in runs if r[1] < center_x]
    return float(left_runs[-1][1]) if left_runs else None


@timed_fn("recognition")
def analyze_coastline(
    bgr: Frame,
    ocean_side: str,
    *,
    desired_offset_px: float = 140.0,
    ocean_mask: Frame,
) -> CoastlineState:
    """Measure the shoreline drop-off boundary and compute pure-pursuit steering error.

    When `ocean_side == "left"`, we trace the rightmost deep-ocean pixel per row and
    steer so the boundary stays near `x = 640 - desired_offset_px`.
    When `ocean_side == "right"`, we trace the leftmost deep-ocean pixel per row and
    steer so the boundary stays near `x = 640 + desired_offset_px`.
    In both orientations, `steer_err_x > 0` means yaw right (`dx > 0`) and
    `steer_err_x < 0` means yaw left (`dx < 0`).
    """
    ocean = ocean_mask
    fh, fw = ocean.shape[:2]
    ocean_ratio = float(np.mean(ocean[110:600, :] > 0))
    front_band = ocean[110:260, 480:800]
    front_ocean_ratio = float(np.mean(front_band > 0)) if front_band.size else 0.0
    inland_band = ocean[140:560, 680:] if ocean_side == "left" else ocean[140:560, :600]
    inland_ocean_ratio = float(np.mean(inland_band > 0)) if inland_band.size else 0.0

    # Select connected ocean component(s) belonging to the active coast side.
    num, labels, stats, _ = cv2.connectedComponentsWithStats(ocean)
    side_ocean = np.zeros_like(ocean)
    for lbl in range(1, num):
        if stats[lbl, cv2.CC_STAT_AREA] < 8000:
            continue
        x0 = stats[lbl, cv2.CC_STAT_LEFT]
        x1 = x0 + stats[lbl, cv2.CC_STAT_WIDTH]
        if ocean_side == "left" and x0 < fw // 2:
            side_ocean[labels == lbl] = 255
        elif ocean_side == "right" and x1 > fw // 2:
            side_ocean[labels == lbl] = 255

    ahead_xs: list[float] = []
    side_xs: list[float] = []
    center_x = fw // 2
    for y in range(140, 500, 10):
        edge_x = _row_shoreline_edge(side_ocean[y, :], ocean_side, center_x=center_x)
        if edge_x is None:
            continue
        if y <= 330:
            ahead_xs.append(edge_x)
        elif y >= 360:
            side_xs.append(edge_x)

    ahead_x = float(np.median(ahead_xs)) if len(ahead_xs) >= 3 else None
    side_x = float(np.median(side_xs)) if len(side_xs) >= 3 else None

    side_sign = 1.0 if ocean_side == "left" else -1.0
    target_edge_x = 640.0 - side_sign * desired_offset_px

    steer_err_x: float | None = None
    if ahead_x is not None and side_x is not None:
        blended_x = 0.72 * ahead_x + 0.28 * side_x
        steer_err_x = blended_x - target_edge_x
    elif ahead_x is not None:
        steer_err_x = ahead_x - target_edge_x
    elif side_x is not None:
        steer_err_x = side_x - target_edge_x

    return CoastlineState(
        ocean_ratio=ocean_ratio,
        ahead_x=ahead_x,
        side_x=side_x,
        steer_err_x=steer_err_x,
        has_ahead_coast=len(ahead_xs) >= 4,
        front_ocean_ratio=front_ocean_ratio,
        inland_ocean_ratio=inland_ocean_ratio,
    )


@timed_fn("recognition")
def plan_coastal_contour_2d(
    ocean_mask: Frame,
    ocean_side: str,
    *,
    pier_mask: Frame | None = None,
    desired_offset_px: float = 55.0,
    pier_extra_pad_px: float = 16.0,
    allow_pier_only: bool = False,
    lookahead_px: float = 165.0,
    preview_px: float = 280.0,
    player_xy: tuple[float, float] = (640.0, 420.0),
) -> Contour2DPlan | None:
    """基于 2D 欧氏距离场等高线与有向弧长纯追踪计算海岸巡逻转向目标。

    相比传统一维水平扫描线，此方法在俯视 2D 平面内直接提取距深海 `desired_offset_px`、
    距木码头 `desired_offset_px + pier_extra_pad_px` 的安全等高线，按 `ocean_side`
    利用距离场梯度确定唯一顺/逆时针巡逻方向，再沿等高线向前量取固定弧长的前瞻点：
    天然统一处理尖峰岬角、圆弧半岛、90° 内凹直角湾与岸边木码头。
    """
    if ocean_mask.ndim < 2 or ocean_mask.size == 0:
        return None
    h, w = ocean_mask.shape[:2]
    scale = 0.25
    sw = max(32, int(round(w * scale)))
    sh = max(24, int(round(h * scale)))

    # 1. 去噪：仅保留接触画面外缘且面积足够的真实深海连通域（自动剔除内陆孤立水洼/发蓝礁石假海面），
    #    防止孤立假海面在陆地内部形成闭合等高环把巡逻箭头反向拉偏。
    oc_s = cv2.resize((ocean_mask > 0).astype(np.uint8) * 255, (sw, sh), interpolation=cv2.INTER_NEAREST)
    num_o, lbl_o, stats_o, _ = cv2.connectedComponentsWithStats(oc_s)
    min_oc_s = max(20, int(round(4000.0 * scale * scale)))
    border_s = np.zeros((sh, sw), dtype=np.uint8)
    fallback_s = np.zeros((sh, sw), dtype=np.uint8)
    for lbl in range(1, num_o):
        if int(stats_o[lbl, cv2.CC_STAT_AREA]) < min_oc_s:
            continue
        x0 = int(stats_o[lbl, cv2.CC_STAT_LEFT])
        y0 = int(stats_o[lbl, cv2.CC_STAT_TOP])
        bw = int(stats_o[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats_o[lbl, cv2.CC_STAT_HEIGHT])
        fallback_s[lbl_o == lbl] = 255
        if x0 <= 1 or y0 <= 1 or (x0 + bw) >= (sw - 1) or (y0 + bh) >= (sh - 1):
            border_s[lbl_o == lbl] = 255
    blocked_s = border_s if int(np.count_nonzero(border_s)) >= min_oc_s else fallback_s
    has_ocean = int(np.count_nonzero(blocked_s)) >= min_oc_s
    if not has_ocean and not allow_pier_only:
        return None

    # 2. 合并木码头障碍并按 `pier_extra_pad_px` 整体均匀外扩，使等高线自然沿码头安全外缘平滑绕过。
    has_pier = False
    if pier_mask is not None and pier_mask.ndim >= 2 and pier_mask.size > 0:
        pr_s = cv2.resize((pier_mask > 0).astype(np.uint8) * 255, (sw, sh), interpolation=cv2.INTER_NEAREST)
        num_p, lbl_p, stats_p, _ = cv2.connectedComponentsWithStats(pr_s)
        min_pr_s = max(12, int(round(1200.0 * scale * scale)))
        clean_pr = np.zeros((sh, sw), dtype=np.uint8)
        for lbl in range(1, num_p):
            if int(stats_p[lbl, cv2.CC_STAT_AREA]) >= min_pr_s:
                clean_pr[lbl_p == lbl] = 255
        if np.any(clean_pr):
            has_pier = True
            if float(pier_extra_pad_px) > 0.0:
                pad_r = max(1, int(round(float(pier_extra_pad_px) * scale)))
                k_sz = pad_r * 2 + 1
                clean_pr = cv2.dilate(
                    clean_pr, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
                )
            blocked_s = cv2.bitwise_or(blocked_s, clean_pr)

    if not has_ocean and not has_pier:
        return None

    # 3. 2D 欧氏距离场：每个陆地像素到最近深海/木码头的真实像素距离（1/4 尺度）。
    dist = cv2.distanceTransform((blocked_s == 0).astype(np.uint8), cv2.DIST_L2, 5)
    px_s = float(player_xy[0]) * scale
    py_s = float(player_xy[1]) * scale
    p_ix = int(np.clip(round(px_s), 0, sw - 1))
    p_iy = int(np.clip(round(py_s), 0, sh - 1))
    player_ocean_dist_px = float(dist[p_iy, p_ix]) / scale

    d_target = max(6.0, float(desired_offset_px) * scale)

    def _extract_shore_chains(d_thr: float) -> list[tuple[Frame, bool]]:
        safe = (dist >= d_thr).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(safe, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        chains: list[tuple[Frame, bool]] = []
        margin = 3
        for cnt in cnts:
            pts = cnt[:, 0, :]
            if len(pts) < 12:
                continue
            is_shore = (
                (pts[:, 0] >= margin)
                & (pts[:, 0] <= sw - 1 - margin)
                & (pts[:, 1] >= margin)
                & (pts[:, 1] <= sh - 1 - margin)
            )
            if not np.any(is_shore):
                continue
            if np.all(is_shore):
                chains.append((pts.astype(np.float32), True))
                continue
            first_off = int(np.nonzero(~is_shore)[0][0])
            pts_r = np.roll(pts, -first_off, axis=0)
            sh_r = np.roll(is_shore, -first_off)
            idx = np.nonzero(sh_r)[0]
            splits = np.nonzero(np.diff(idx) > 1)[0]
            starts = np.concatenate(([0], splits + 1))
            ends = np.concatenate((splits, [len(idx) - 1]))
            for s, e in zip(starts, ends):
                seg = pts_r[idx[s] : idx[e] + 1]
                if len(seg) >= 10:
                    chains.append((seg.astype(np.float32), False))
        return chains

    chains = _extract_shore_chains(d_target)
    if not chains:
        chains = _extract_shore_chains(max(4.0, d_target * 0.55))
    if not chains:
        return None

    long_chains = [ch for ch in chains if len(ch[0]) >= 16]
    if long_chains:
        chains = long_chains

    # 4. 用距离场法向梯度定向每条等高线：确保前行方向始终把深海保持在 `ocean_side`。
    oriented: list[tuple[Frame, bool]] = []
    for pts, is_closed in chains:
        n = len(pts)
        step = max(2, min(6, n // 4))
        votes = 0.0
        for i in range(0, n, max(1, n // 12)):
            p0 = pts[(i - step) % n] if is_closed else pts[max(0, i - step)]
            p1 = pts[(i + step) % n] if is_closed else pts[min(n - 1, i + step)]
            tx, ty = float(p1[0] - p0[0]), float(p1[1] - p0[1])
            norm = math.hypot(tx, ty)
            if norm < 1e-3:
                continue
            tx /= norm
            ty /= norm
            rx, ry = -ty, tx  # 画面坐标系 (+x 右, +y 下) 下切线右侧法向
            cx, cy = float(pts[i, 0]), float(pts[i, 1])
            probe = 3.0
            rx_p = int(np.clip(round(cx + rx * probe), 0, sw - 1))
            ry_p = int(np.clip(round(cy + ry * probe), 0, sh - 1))
            lx_p = int(np.clip(round(cx - rx * probe), 0, sw - 1))
            ly_p = int(np.clip(round(cy - ry * probe), 0, sh - 1))
            diff = float(dist[ly_p, lx_p] - dist[ry_p, rx_p])
            votes += diff if ocean_side == "right" else -diff
        if votes < 0.0:
            pts = pts[::-1].copy()
        oriented.append((pts, is_closed))

    # 5. 选取距角色最近的等高线轨道及其垂足点 `i0`。
    best: tuple[float, int, Frame, bool] | None = None
    for pts, is_closed in oriented:
        d2 = (pts[:, 0] - px_s) ** 2 + (pts[:, 1] - py_s) ** 2
        i0 = int(np.argmin(d2))
        min_d = math.sqrt(float(d2[i0]))
        if best is None or min_d < best[0]:
            best = (min_d, i0, pts, is_closed)
    assert best is not None
    min_d_s, i0, pts, is_closed = best
    dist_to_lane_px = min_d_s / scale

    # 离岸较远时适当缩短前瞻弧长，优先拉回贴岸轨道；在轨上时使用完整前瞻弧长平滑过弯。
    eff_look_px = max(95.0, float(lookahead_px) - 0.35 * max(0.0, dist_to_lane_px - 100.0))

    def _march_arc(arc_px: float) -> tuple[float, float]:
        n = len(pts)
        target_s = max(8.0, arc_px * scale)
        acc = 0.0
        cur = i0
        steps = 0
        while acc < target_s and steps < n - 1:
            nxt = (cur + 1) % n if is_closed else cur + 1
            if nxt >= n:
                break
            acc += math.hypot(float(pts[nxt, 0] - pts[cur, 0]), float(pts[nxt, 1] - pts[cur, 1]))
            cur = nxt
            steps += 1
        end_x, end_y = float(pts[cur, 0]), float(pts[cur, 1])
        # 若角色已逼近开链末端（贴近画面边缘），沿末端切线外推，防止夹角塌缩或反转。
        if (not is_closed) and acc < 7.5 and n >= 4:
            back = max(0, cur - min(8, n - 1))
            tx = float(pts[cur, 0] - pts[back, 0])
            ty = float(pts[cur, 1] - pts[back, 1])
            norm = math.hypot(tx, ty)
            if norm > 1e-3:
                rem = max(0.0, 28.0 - acc)
                end_x += (tx / norm) * rem
                end_y += (ty / norm) * rem
        return end_x / scale, end_y / scale

    tx_full, ty_full = _march_arc(eff_look_px)
    px_far, py_far = _march_arc(max(eff_look_px, float(preview_px)))
    def preview_lane():
        count = len(pts) if is_closed else len(pts) - i0
        for j in range(0, count, max(1, round(16 * scale))):
            x, y = pts[(i0 + j) % len(pts)]
            yield float(x) / scale, float(y) / scale

    video_annotations.publish_route(player_xy, (tx_full, ty_full), (px_far, py_far), lane=preview_lane())

    bearing_deg = math.degrees(math.atan2(tx_full - float(player_xy[0]), float(player_xy[1]) - ty_full))
    preview_bearing_deg = math.degrees(math.atan2(px_far - float(player_xy[0]), float(player_xy[1]) - py_far))

    return Contour2DPlan(
        bearing_deg=bearing_deg,
        preview_bearing_deg=preview_bearing_deg,
        dist_to_lane_px=dist_to_lane_px,
        player_ocean_dist_px=player_ocean_dist_px,
    )


@timed_fn("recognition")
def coastal_scene_motion(
    prev: Frame | None,
    curr: Frame,
    *,
    ocean_side: str | None,
    ocean_mask: Frame | None,
    horizontal_scale: float = 1.0,
) -> float:
    """Measure static-shore scrolling speed in top-down view (immune to surf caustics).

    Restricts sampling to the inland/shore half opposite `ocean_side` and filters to dry/solid
    scenery (`S <= 95`: sand, wooden piers, boulders, grass, coral tips) so shimmering shallow
    water and breaking surf waves beside a pier corner never mask a genuine movement stall.
    Falls back to Hann-windowed phase correlation on pure underwater shoals.
    """
    prev = coastal_reference_frame(prev, horizontal_scale)
    curr = coastal_reference_frame(curr, horizontal_scale)
    if prev is None or prev.shape != curr.shape:
        return 99.0

    if ocean_side == "left":
        p_roi = prev[130:580, 700:1180]
        c_roi = curr[130:580, 700:1180]
    elif ocean_side == "right":
        p_roi = prev[130:580, 100:580]
        c_roi = curr[130:580, 100:580]
    else:
        p_roi = prev[130:580, 180:1100]
        c_roi = curr[130:580, 180:1100]

    hsv = cv2.cvtColor(c_roi, cv2.COLOR_BGR2HSV)
    # Widened V range covers dark midnight boulders/piers through bright sunlit dry sand
    # while still rejecting all blue/green water and breaking surf foam.
    solid = (hsv[:, :, 1] <= 105) & (hsv[:, :, 2] >= 20) & (hsv[:, :, 2] <= 238)
    if ocean_side is None:
        solid[200:380, 380:540] = False

    diff = cv2.absdiff(p_roi, c_roi).mean(axis=2)
    if int(np.count_nonzero(solid)) >= 3000:
        return float(np.mean(diff[solid]))

    # Pure underwater coral flat fallback: coherent translation via phase correlation.
    pg = cv2.cvtColor(p_roi, cv2.COLOR_BGR2GRAY).astype(np.float32)
    cg = cv2.cvtColor(c_roi, cv2.COLOR_BGR2GRAY).astype(np.float32)
    hann = cv2.createHanningWindow((pg.shape[1], pg.shape[0]), cv2.CV_32F)
    (sx, sy), resp = cv2.phaseCorrelate(pg, cg, hann)
    shift_mag = float(math.hypot(sx, sy))
    if resp >= 0.22 and shift_mag <= 2.5:
        return 0.0
    ocean = segment_open_ocean(curr) if ocean_mask is None else ocean_mask
    if ocean_side == "left":
        o_roi = ocean[130:580, 700:1180]
    elif ocean_side == "right":
        o_roi = ocean[130:580, 100:580]
    else:
        o_roi = ocean[130:580, 180:1100]
    non_ocean = o_roi == 0
    if int(np.count_nonzero(non_ocean)) >= 3000:
        return float(np.mean(diff[non_ocean]))
    return float(np.mean(diff))


def extract_shore_features(
    frame: Frame,
    *,
    ocean_mask: Frame,
    horizontal_scale: float = 1.0,
) -> ShoreFeatures:
    """Extract spatially bucketed ORB landmarks from static shore scenery.

    Masks HUD, dilated ocean + nearshore surf foam, and player/shadow, then caps
    keypoints to at most 3 strongest responses per 32x32 cell (640x360) so a single
    high-contrast floating quest beacon / NPC badge cannot dominate RANSAC odometry
    on smooth beaches.
    """
    frame = coastal_reference_frame(frame, horizontal_scale)
    small = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    ocean_s = cv2.resize(ocean_mask, (640, 360), interpolation=cv2.INTER_NEAREST)
    if np.any(ocean_s > 0):
        ocean_s = cv2.dilate(
            ocean_s,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)),
        )
    hud_s = cv2.resize(
        build_hud_mask(frame.shape[0], frame.shape[1]),
        (640, 360),
        interpolation=cv2.INTER_NEAREST,
    )
    mask = np.full((360, 640), 255, dtype=np.uint8)
    mask[ocean_s > 0] = 0
    mask[hud_s > 0] = 0
    # Generous exclusion margins for top/bottom HUD, left quest memo, right Tab icon, and player+shadow.
    mask[:65, :] = 0
    mask[300:, :] = 0
    mask[:165, :185] = 0
    mask[235:, 555:] = 0
    cv2.circle(mask, (320, 205), 75, (0,), -1)
    kps, desc = _SHORE_ORB.detectAndCompute(gray, mask)
    if not kps or desc is None:
        return ShoreFeatures(keypoints=(), descriptors=None)
    buckets: dict[tuple[int, int], list[tuple[float, int]]] = {}
    for idx, kp in enumerate(kps):
        cell = (int(kp.pt[0] // 32), int(kp.pt[1] // 32))
        buckets.setdefault(cell, []).append((float(kp.response), idx))
    keep: list[int] = []
    for items in buckets.values():
        items.sort(key=lambda item: item[0], reverse=True)
        keep.extend(idx for _, idx in items[:3])
    keep.sort()
    kps_kept = tuple(kps[i] for i in keep)
    desc_kept = np.ascontiguousarray(desc[keep]) if keep else None
    return ShoreFeatures(keypoints=kps_kept, descriptors=desc_kept)


def match_shore_progress(
    old: ShoreFeatures,
    curr: ShoreFeatures,
) -> tuple[bool, int, float, float, float]:
    """Estimate rigid 2D shore displacement at player feet between an older keyframe and `curr`.

    Uses ORB + RANSAC 4-DOF similarity (`estimateAffinePartial2D`), making it invariant to
    camera yaw rotation and wide lateral sliding (`+-450 px`) along diagonal boulders/cliffs
    while accurately measuring true forward walking progress (`dy_1280 > 0`) on textured shores.
    Requires spatially distributed inliers (`>= 4` distinct 48x48 cells and `>= 120 px` span
    in 640x360) so single floating HUD/quest markers cannot spoof stationary ground.

    Returns `(matched, inliers, dy_1280, dx_1280, angle_deg)`.
    """
    if (
        old.descriptors is None
        or curr.descriptors is None
        or len(old.keypoints) < 12
        or len(curr.keypoints) < 12
    ):
        return (False, 0, 0.0, 0.0, 0.0)
    raw_matches = _SHORE_BF.knnMatch(old.descriptors, curr.descriptors, k=2)
    good = [m[0] for m in raw_matches if len(m) == 2 and m[0].distance < 0.78 * m[1].distance]
    if len(good) < 10:
        return (False, 0, 0.0, 0.0, 0.0)
    pts1 = np.asarray([old.keypoints[m.queryIdx].pt for m in good], dtype=np.float32).reshape(-1, 1, 2)
    pts2 = np.asarray([curr.keypoints[m.trainIdx].pt for m in good], dtype=np.float32).reshape(-1, 1, 2)
    M, inliers = cv2.estimateAffinePartial2D(
        pts1,
        pts2,
        method=cv2.RANSAC,
        ransacReprojThreshold=4.0,
        maxIters=500,
    )
    if M is None or inliers is None:
        return (False, 0, 0.0, 0.0, 0.0)
    in_mask = inliers.ravel() > 0
    n_in = int(np.sum(in_mask))
    scale = float(np.hypot(M[0, 0], M[0, 1]))
    angle_deg = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
    if n_in < 14 or not (0.85 <= scale <= 1.18):
        return (False, n_in, 0.0, 0.0, angle_deg)
    in_pts = pts1[in_mask].reshape(-1, 2)
    n_cells = len({(int(x // 48), int(y // 48)) for x, y in in_pts})
    span_px = math.hypot(
        float(in_pts[:, 0].max() - in_pts[:, 0].min()),
        float(in_pts[:, 1].max() - in_pts[:, 1].min()),
    )
    if n_cells < 4 or span_px < 120.0:
        return (False, n_in, 0.0, 0.0, angle_deg)
    # Measure ground displacement directly under the player's feet (640, 420) -> (320, 210) in 640x360.
    px2 = float(M[0, 0] * 320.0 + M[0, 1] * 210.0 + M[0, 2])
    py2 = float(M[1, 0] * 320.0 + M[1, 1] * 210.0 + M[1, 2])
    dx_1280 = (px2 - 320.0) * 2.0
    dy_1280 = (py2 - 210.0) * 2.0
    return (True, n_in, dy_1280, dx_1280, angle_deg)

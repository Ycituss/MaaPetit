"""通用 `M` 地图玩家 3-DOF 位姿定位、好友岛名字消歧与定向拖拽计算。

替代 1748L 海岸版 `map_player_loc.py` 中的无状态定位能力，针对实机两张截图校准：
- 亮橙朝向三角在冬季高光下饱和度可降至 `S≈121..156`，因此采用 `S >= 110` 联合严格
  CIE LAB（`LAB_a >= 138, LAB_b >= 160`）兼顾冬季高光并继续拦截浅金黄屋顶（`LAB_a <= 129`）。
- 航向顶点必须取「底边（两腰之外那条边）的对顶点」，即等腰三角的尖角；**细长形态下就是
  最短边的对顶点**（A2 判据）。禁止用「距质心最远轮廓点」：它在底边压扁到 `b/h ≈ 1.3` 时
  会系统性地选到底角，偏差解析式 `180° - atan(3b/h)` ≈ 117°。
- 但「用最长边 / 最短边的固定边比阈值来认底边」同样是错的（B8）：像素量化会让两条等长腰
  产生 2%..22% 的长度差，`e0/e1 >= 1.05` 先命中时细长三角会把底角当顶点，偏差 ≈ 130°。
  实测（72 角 × 2 噪声档 × 6 亚像素，底:高 = 0.72）：高 10px 错 54.7%、13px 错 35.5%、
  16px 错 16.2%。现改为三顶点**镜像对称投票**认底边：等腰三角只有一个对称轴（顶点→底边中点），
  对每个候选顶点把轮廓镜像回去算 IoU，取最对称者；实测细长各尺寸 0% 粗差、p90 ≤ 3.8°，
  扁宽（M 图实机 150-210 px²）0% 粗差。
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
import math
from typing import Any

import cv2
import numpy as np

from obsyc.agent import video_annotations
from obsyc.agent.game_view import (
    clamp_hs,
    desquash_frame,
    hud_roi,
    ocr_roi,
    natural_roi,
    natural_width,
)
from obsyc.agent.img_types import Frame, MaskBool
from obsyc.agent.task_control import TaskStopped
from .models import GameWindowClosed
from ._player_adaptive import (
    ADAPTIVE_VIEWPORT_1280,
    FIXED_UI_EXCLUSIONS_1280,
    AdaptivePlayerCandidate,
    AdaptivePlayerResult,
    OffscreenNameIndicator,
    clean_player_name_token,
    detect_offscreen_name_indicators,
    fixed_ui_exclusions_natural,
    fuzzy_name_similarity,
    locate_player_adaptive_impl,
)

# 1280x720 归一化参考坐标：右上角 F2 左侧橙黄门形「回家」按钮与外圈背景对比环。
HOME_BTN_ROI_1280: tuple[int, int, int, int] = (847, 17, 43, 46)
HOME_BTN_RING_1280: tuple[int, int, int, int] = (820, 5, 95, 80)
# 1280x720 `M` 地图主视口（放行南滩 y=470..569，固定 UI 由 FIXED_UI_EXCLUSIONS_1280 精确排除）。
MAP_VIEWPORT_ROI_1280: tuple[int, int, int, int] = ADAPTIVE_VIEWPORT_1280

# #102 实测相对 `sqrt(tri_area)` 几何比例。
FEET_BACK_OFFSET_RATIO: float = 0.330
NAME_CENTER_UP_RATIO: float = 2.965
NAME_BOX_W_RATIO: float = 4.20
NAME_BOX_H_RATIO: float = 1.60

# 航向顶点判据的两个实测边界（见 `_extract_yaw_from_contour`）：
# 拟合三角面积 < 24 px²（细长形 ≈ 高 8px 以下）时顶点量化误差已压过判别信号，几何估计器
# 全部退化为随机（110k 样本：模板匹配 14.7°、边比判据失效），故直接放弃。该下限与
# `detect_map_player_poses(min_area=24)` 对齐，实机 `M` 图三角 150-210 px²、三级定位
# `big_thr=35 px²` 均远在其上。
_YAW_MIN_AREA: float = 24.0
# 镜像对称投票的「最佳-次佳」间距门：近等边三角（底:高 ≈ 1.15）三轴全对称，任何判据都无信息。
# 边比 `log(最长边/最短边)` 已落入 `_YAW_EQUILATERAL_GAP` 以内时，说明形状确实接近等边，
# 对称性本身也随之变差，故改用更严的 `_YAW_SYM_GATE_EQUILATERAL`（实测把近等边带的错答
# 从 12.9% 降到 0.1%，代价是放弃率上升）。
_YAW_SYM_GATE: float = 0.05
_YAW_SYM_GATE_EQUILATERAL: float = 0.12
_YAW_EQUILATERAL_GAP: float = 0.12


@dataclass(frozen=True)
class PlayerArrowPose:
    """`M` 地图亮橙等腰朝向三角的 3-DOF 定位结果（输入图像原生像素坐标）。"""

    arrow_xy: tuple[float, float]
    foot_xy: tuple[float, float]
    yaw_deg: float  # 正北顺时针罗盘航向 [0, 360)：0=北(-y), 90=东(+x), 180=南(+y), 270=西(-x)
    area: float
    score: float
    bbox: tuple[int, int, int, int]  # (x, y, w, h)
    name_roi: tuple[int, int, int, int]  # (x, y, w, h)


def _scale_roi(roi: tuple[int, int, int, int], w: int, h: int) -> tuple[int, int, int, int]:
    rx, ry, rw, rh = roi
    x0 = max(0, min(w - 1, int(round(rx * w / 1280.0))))
    y0 = max(0, min(h - 1, int(round(ry * h / 720.0))))
    x1 = max(x0 + 1, min(w, int(round((rx + rw) * w / 1280.0))))
    y1 = max(y0 + 1, min(h, int(round((ry + rh) * h / 720.0))))
    return (x0, y0, x1, y1)


def is_star_sea_island(bgr: Frame | None, *, horizontal_scale: float = 1.0) -> bool:
    """检测右上角 F2 左侧橙黄门形「回家」按钮，区分星海航行岛与主星球（支持任意分辨率）。"""
    if bgr is None or getattr(bgr, "ndim", 0) != 3 or bgr.shape[2] < 3:
        return False
    h, w = bgr.shape[:2]
    if h < 180 or w < 320:
        return False

    hs = clamp_hs(horizontal_scale)
    # 「回家」按钮贴右屏边：21:9 归一化帧里被推向右侧，先按 HUD 锚点映射再按高度缩放。
    x0, y0, x1, y1 = _scale_roi(hud_roi(HOME_BTN_ROI_1280, hs), w, h)
    bx0, by0, bx1, by1 = _scale_roi(hud_roi(HOME_BTN_RING_1280, hs), w, h)
    roi = bgr[y0:y1, x0:x1]
    area = int(roi.shape[0] * roi.shape[1])
    if area <= 0:
        return False

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = (
        (hsv[:, :, 0] >= 11)
        & (hsv[:, :, 0] <= 28)
        & (hsv[:, :, 1] >= 85)
        & (hsv[:, :, 2] >= 175)
    )
    ratio = float(np.mean(mask))
    if ratio < 0.22:
        return False

    n_cc, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    max_cc = int(stats[1:, cv2.CC_STAT_AREA].max()) if n_cc > 1 else 0
    if (max_cc / float(area)) < 0.14:
        return False

    # 外圈背景环必须显著低于按钮内部，排除满屏夕阳/暖光天空误判。
    ring_bgr = bgr[by0:by1, bx0:bx1]
    ring_hsv = cv2.cvtColor(ring_bgr, cv2.COLOR_BGR2HSV)
    ring_hit = (
        (ring_hsv[:, :, 0] >= 11)
        & (ring_hsv[:, :, 0] <= 28)
        & (ring_hsv[:, :, 1] >= 85)
        & (ring_hsv[:, :, 2] >= 175)
    )
    ring_valid = np.ones(ring_hit.shape, dtype=bool)
    iy0, iy1 = max(0, y0 - by0), min(ring_hit.shape[0], y1 - by0)
    ix0, ix1 = max(0, x0 - bx0), min(ring_hit.shape[1], x1 - bx0)
    ring_valid[iy0:iy1, ix0:ix1] = False
    if not np.any(ring_valid):
        return False
    ring_ratio = float(np.mean(ring_hit[ring_valid]))
    return ring_ratio <= 0.12 and (ratio - ring_ratio) >= 0.18


def _reflection_iou(mask: Frame, v: Frame, idx: int, cx: float, cy: float) -> float:
    """把 `mask` 关于「顶点 `idx` → 对边中点」这条直线镜像，与自身求 IoU。"""
    other = [j for j in range(3) if j != idx]
    axis = 0.5 * (v[other[0]] + v[other[1]]) - v[idx]
    norm = float(np.linalg.norm(axis))
    if norm < 1e-9 or mask.size == 0:
        return 0.0
    # 镜像轴的单位法向量 → Householder 反射矩阵，再绕质心平移。
    n = np.array([-axis[1], axis[0]]) / norm
    refl = np.eye(2) - 2.0 * np.outer(n, n)
    c = np.array([cx, cy], dtype=np.float64)
    m = np.zeros((2, 3), dtype=np.float64)
    m[:, :2] = refl
    m[:, 2] = c - refl @ c
    warped = cv2.warpAffine(mask, m, (mask.shape[1], mask.shape[0]),
                            flags=cv2.INTER_NEAREST) > 127
    here = mask > 127
    union = int(np.count_nonzero(warped | here))
    return float(np.count_nonzero(warped & here)) / union if union else 0.0


def _extract_yaw_from_contour(cnt: Frame, local_cx: float, local_cy: float) -> float | None:
    """用 `minEnclosingTriangle` 底边对顶点求正北顺时针罗盘航向 `[0, 360)`。

    顶点（底边的对面）由三候选的镜像对称 IoU 决定，不再用长短边比阈值，原因见模块 docstring。
    近等边三角三个轴都近似对称（形状本身无朝向信息），此时返回 `None` 让调用方跳过该帧。
    """
    pts = cnt.astype(np.float32)
    tri_area, tri = cv2.minEnclosingTriangle(pts)
    if tri is None or tri_area < _YAW_MIN_AREA or tri.shape[0] != 3:
        return None
    v = tri.reshape(3, 2).astype(np.float64)

    # 轮廓栅格化回 bbox 局部掩膜：镜像投票看的是整块像素的对称性，三顶点坐标本身的噪声
    # （±0.5px 量化）不足以判别底边。pad 留 4px 以免镜像后的像素被画布边界截断。
    x0 = float(np.floor(v[:, 0].min())) - 4.0
    y0 = float(np.floor(v[:, 1].min())) - 4.0
    mw = int(np.ceil(v[:, 0].max()) - x0) + 5
    mh = int(np.ceil(v[:, 1].max()) - y0) + 5
    mask = np.zeros((max(1, mh), max(1, mw)), dtype=np.uint8)
    cv2.fillPoly(mask, [np.round(pts - [x0, y0]).astype(np.int32)], (255,))
    vv = v - [x0, y0]
    cxl, cyl = float(local_cx) - x0, float(local_cy) - y0
    scores = [_reflection_iou(mask, vv, i, cxl, cyl) for i in range(3)]
    order = np.argsort(scores)[::-1]
    # 最长边与最短边长度相近 ⇒ 三角形接近等边 ⇒ 三个轴都近似对称，要求更强的证据才敢作答。
    lens = sorted((float(np.linalg.norm(vv[i] - vv[j])) for i, j in ((0, 1), (1, 2), (2, 0))), reverse=True)
    near_equilateral = lens[0] < lens[2] * math.exp(_YAW_EQUILATERAL_GAP)
    gate = _YAW_SYM_GATE_EQUILATERAL if near_equilateral else _YAW_SYM_GATE
    if scores[order[0]] - scores[order[1]] < gate:
        return None
    apex = vv[int(order[0])]

    vx = float(apex[0]) - cxl
    vy = float(apex[1]) - cyl
    if math.hypot(vx, vy) < 1e-3:
        return None
    yaw = math.degrees(math.atan2(vx, -vy)) % 360.0
    return 0.0 if abs(yaw - 360.0) < 1e-6 else float(yaw)


def _estimate_name_roi(
    cx: float, cy: float, sq_area: float, w: int, h: int, yaw_deg: float | None = None,
) -> tuple[int, int, int, int]:
    """根据亮橙三角位置与航向反推角色方块位置，在方块正上方估算头顶白字名字 OCR 区域。"""
    if yaw_deg is not None:
        rad = math.radians(float(yaw_deg))
        # 橙色朝向三角绕角色方块约 1.65*sqrt(area) 分布，先沿反航向回推方块中心，再向上找头顶名字。
        cube_x = cx - math.sin(rad) * (1.65 * sq_area)
        cube_y = cy + math.cos(rad) * (1.65 * sq_area)
        ncx = cube_x
        ncy = cube_y - 1.65 * sq_area
        nw = max(48.0, 5.20 * sq_area)
        nh = max(24.0, 2.40 * sq_area)
    else:
        ncx = cx
        ncy = cy - NAME_CENTER_UP_RATIO * sq_area
        nw = max(24.0, NAME_BOX_W_RATIO * sq_area)
        nh = max(16.0, NAME_BOX_H_RATIO * sq_area)
    x0 = max(0, min(w - 1, int(math.floor(ncx - nw * 0.5))))
    y0 = max(0, min(h - 1, int(math.floor(ncy - nh * 0.5))))
    x1 = max(x0 + 1, min(w, int(math.ceil(ncx + nw * 0.5))))
    y1 = max(y0 + 1, min(h, int(math.ceil(ncy + nh * 0.5))))
    return (x0, y0, x1 - x0, y1 - y0)


def _build_search_roi_mask(
    w: int, h: int, apply_ui_mask: bool | None, horizontal_scale: float = 1.0,
) -> MaskBool:
    """在自然比例帧上构造 M 地图搜索掩膜（1px = 1 参考像素，仅按高度等比缩放）。"""
    hs = clamp_hs(horizontal_scale)
    ref_w = w * hs
    use_ui = (
        (ref_w >= 960 and h >= 540 and abs((ref_w / float(max(1, h))) - (1280.0 / 720.0)) < 0.4)
        if apply_ui_mask is None else bool(apply_ui_mask)
    )
    if not use_ui:
        return np.ones((h, w), dtype=bool)
    mask = np.zeros((h, w), dtype=bool)
    s = h / 720.0

    def _rect(roi: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        rx, ry, rw, rh = roi
        x0 = max(0, min(w - 1, int(round(rx * s))))
        y0 = max(0, min(h - 1, int(round(ry * s))))
        x1 = max(x0 + 1, min(w, int(round((rx + rw) * s))))
        y1 = max(y0 + 1, min(h, int(round((ry + rh) * s))))
        return (x0, y0, x1, y1)

    nat_w = natural_width(1280, hs)
    x0, y0, x1, y1 = _rect(natural_roi(MAP_VIEWPORT_ROI_1280, hs, anchor="stretch", width=nat_w))
    mask[y0:y1, x0:x1] = True
    for ex_roi in fixed_ui_exclusions_natural(hs):
        ex0, ey0, ex1, ey1 = _rect(ex_roi)
        mask[ey0:ey1, ex0:ex1] = False
    return mask


def _squash_pose(pose: PlayerArrowPose, hs: float) -> PlayerArrowPose:
    """把自然比例帧坐标下的位姿换算回压缩归一化帧（仅 x 轴缩放）。"""
    x, y, bw, bh = pose.bbox
    nx, ny, nw, nh = pose.name_roi
    return replace(
        pose,
        arrow_xy=(round(pose.arrow_xy[0] * hs, 2), pose.arrow_xy[1]),
        foot_xy=(round(pose.foot_xy[0] * hs, 2), pose.foot_xy[1]),
        bbox=(int(round(x * hs)), y, max(1, int(round(bw * hs))), bh),
        name_roi=(int(round(nx * hs)), ny, max(1, int(round(nw * hs))), nh),
    )


def _detect_map_player_poses_core(
    bgr: Frame,
    *,
    apply_ui_mask: bool | None,
    min_area: int,
    max_area: int,
    horizontal_scale: float,
) -> list[PlayerArrowPose]:
    """在自然比例帧上执行亮橙等腰三角检测（阈值按 1px = 1 参考像素标定）。"""
    h, w = bgr.shape[:2]
    if h < 32 or w < 32:
        return []

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    hh, ss, vv = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    aa, bb_l = lab[:, :, 1], lab[:, :, 2]

    roi_mask = _build_search_roi_mask(w, h, apply_ui_mask, horizontal_scale)
    orange_mask = (
        roi_mask
        & (hh >= 6)
        & (hh <= 22)
        & (ss >= 110)
        & (vv >= 145)
        & (aa >= 138)
        & (bb_l >= 160)
    ).astype(np.uint8) * 255

    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(orange_mask, connectivity=8)
    max_rel_area = max(float(min_area), 0.12 * float(w * h))
    poses: list[PlayerArrowPose] = []

    for idx in range(1, n_cc):
        x = int(stats[idx, cv2.CC_STAT_LEFT])
        y = int(stats[idx, cv2.CC_STAT_TOP])
        bw = int(stats[idx, cv2.CC_STAT_WIDTH])
        bh = int(stats[idx, cv2.CC_STAT_HEIGHT])
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < min_area or area > max_area or area > max_rel_area:
            continue
        if bw < 5 or bh < 5:
            continue
        if max(bw, bh) / float(min(bw, bh)) > 2.6:
            continue
        fill = area / float(bw * bh)
        # 等腰三角填充率 ≈ 0.5（旋转后 bbox 变大，最低降到 0.3 左右）；
        # 圆形篝火 0.785、方块建筑接近 1.0，都在上限之上。只靠面积区分不了放大后的三角与篝火。
        if not (0.28 <= fill <= 0.68):
            continue

        sub = (labels[y : y + bh, x : x + bw] == idx).astype(np.uint8)
        cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        cnt = max(cnts, key=cv2.contourArea)
        cnt_area = float(cv2.contourArea(cnt))
        hull_area = float(cv2.contourArea(cv2.convexHull(cnt)))
        if hull_area <= 1.0 or (cnt_area / hull_area) < 0.72:
            continue
        peri = float(cv2.arcLength(cnt, True))
        approx = cv2.approxPolyDP(cnt, 0.08 * peri, True)
        if not (3 <= len(approx) <= 7):
            continue

        ys, xs = np.nonzero(sub)
        med_s = float(np.median(ss[y + ys, x + xs]))
        med_v = float(np.median(vv[y + ys, x + xs]))
        med_a = float(np.median(aa[y + ys, x + xs]))
        med_b = float(np.median(bb_l[y + ys, x + xs]))
        # 自发光亮橙三角常态 V>=208；仅当处于 M 图边缘径向暗角（局部背景同步压暗且箭头不暗于背景）时放宽至 V>=155，
        # 从而严格拒识明亮广场上的暗暖棕屋柱/篝火装饰（如 V=188 而周围背景 V>=210）。
        if med_s < 118.0 or med_v < 155.0 or med_a < 140.0 or med_b < 162.0:
            continue
        if med_v < 208.0:
            rx0, ry0 = max(0, x - 10), max(0, y - 10)
            rx1, ry1 = min(w, x + bw + 10), min(h, y + bh + 10)
            ring_bg = orange_mask[ry0:ry1, rx0:rx1] == 0
            if np.any(ring_bg):
                bg_med_v = float(np.median(vv[ry0:ry1, rx0:rx1][ring_bg]))
                if bg_med_v > 198.0 or med_v < bg_med_v - 10.0:
                    continue

        local_cx = float(xs.mean())
        local_cy = float(ys.mean())
        yaw_deg = _extract_yaw_from_contour(cnt, local_cx, local_cy)
        if yaw_deg is None:
            continue

        cx = float(x) + local_cx
        cy = float(y) + local_cy
        sq = math.sqrt(float(area))
        rad = math.radians(yaw_deg)
        ux, uy = math.sin(rad), -math.cos(rad)
        foot_x = cx - ux * (FEET_BACK_OFFSET_RATIO * sq)
        foot_y = cy - uy * (FEET_BACK_OFFSET_RATIO * sq)
        score = (med_a - 128.0) * med_s * min(float(area), 1600.0)
        name_roi = _estimate_name_roi(cx, cy, sq, w, h, yaw_deg=yaw_deg)
        poses.append(
            PlayerArrowPose(
                arrow_xy=(round(cx, 2), round(cy, 2)),
                foot_xy=(round(foot_x, 2), round(foot_y, 2)),
                yaw_deg=round(yaw_deg, 2),
                area=float(area),
                score=round(score, 2),
                bbox=(x, y, bw, bh),
                name_roi=name_roi,
            )
        )

    poses.sort(key=lambda p: p.score, reverse=True)
    return poses


def detect_map_player_poses(
    bgr: Frame | None,
    *,
    apply_ui_mask: bool | None = None,
    min_area: int = 24,
    max_area: int = 2400,
    horizontal_scale: float = 1.0,
) -> list[PlayerArrowPose]:
    """检测图像中所有符合色度与等腰三角几何特征的亮橙玩家朝向三角（按 score 降序）。

    面积上限必须盖住「放大到最大」时的三角：缩小态三角 150~210 px²，最大放大后会到
    ~600 px²，旧值 600 会把它卡在边界上直接漏掉。篝火在最大放大下约 1900~3800 px²，
    1600 仍能挡住；形状再交给下面的 `fill` 上限区分（三角 ≈ 0.5，圆形篝火 ≈ 0.785）。

    21:9 归一化帧横向压扁会让三角的 bbox 长宽比与填充率失准，此时先在去压缩的自然比例帧
    上检测，再把结果坐标映射回输入帧（`horizontal_scale < 1` 时返回压缩帧坐标）。
    """
    if bgr is None or getattr(bgr, "ndim", 0) != 3 or bgr.shape[2] < 3 or bgr.size == 0:
        return []
    h, w = bgr.shape[:2]
    if h < 32 or w < 32:
        return []
    hs = clamp_hs(horizontal_scale)
    if hs < 0.999:
        nat = desquash_frame(bgr, hs)
        poses = _detect_map_player_poses_core(
            nat, apply_ui_mask=apply_ui_mask, min_area=min_area, max_area=max_area, horizontal_scale=hs,
        )
        poses = [_squash_pose(p, hs) for p in poses]
    else:
        poses = _detect_map_player_poses_core(
            bgr, apply_ui_mask=apply_ui_mask, min_area=min_area, max_area=max_area, horizontal_scale=1.0,
        )
    # Panorama coordinates cannot be drawn on the live game frame.
    if apply_ui_mask is not False:
        video_annotations.publish_frame_boxes(
            bgr, (pose.bbox for pose in poses), label=video_annotations.Label.PLAYER,
            scores=(pose.score for pose in poses),
        )
    return poses


def detect_map_player_pose(
    bgr: Frame | None,
    *,
    apply_ui_mask: bool | None = None,
    horizontal_scale: float = 1.0,
) -> PlayerArrowPose | None:
    """返回得分最高的玩家亮橙三角 3-DOF 位姿；未检出返回 `None`。"""
    poses = detect_map_player_poses(bgr, apply_ui_mask=apply_ui_mask, horizontal_scale=horizontal_scale)
    return poses[0] if poses else None


def detect_map_player_arrow(
    bgr: Frame | None,
    *,
    apply_ui_mask: bool | None = None,
    horizontal_scale: float = 1.0,
) -> tuple[float, float] | None:
    """兼容旧签名的亮橙三角质心检测（候选超过 3 个视为杂色帧返回 `None`）。"""
    poses = detect_map_player_poses(bgr, apply_ui_mask=apply_ui_mask, horizontal_scale=horizontal_scale)
    if not poses or len(poses) > 3:
        return None
    return poses[0].arrow_xy


def _normalize_name(text: str | None) -> str:
    return "".join(str(text or "").split()).lower()


def _read_roi_text(ocr_fn: Callable[..., Any], bgr: Frame, roi: tuple[int, int, int, int]) -> str:
    try:
        # name_roi 已是压缩帧坐标；world 锚避免 Runtime.ocr 默认 auto 二次偏移/扩框。
        raw = ocr_roi(ocr_fn, roi=roi, frame=bgr, anchor="world")
    except TypeError:
        x, y, rw, rh = roi
        raw = ocr_fn(bgr[y : y + rh, x : x + rw])
    if raw is None:
        return ""
    if isinstance(raw, str):
        return _normalize_name(raw)
    parts = [str(getattr(item, "text", item) or "") for item in raw]
    return _normalize_name("".join(parts))


def _name_match_score(observed: str, target: str) -> float:
    return fuzzy_name_similarity(observed, target)


def locate_player_adaptive(
    frame: Frame | None,
    *,
    ocr_fn: Callable[..., Any] | None = None,
    self_name: str | None = None,
    planet_name: str | None = None,
    exclude_names: Sequence[str] = (),
    predicted_xy: tuple[float, float] | None = None,
    apply_ui_mask: bool | None = None,
    require_arrow_and_name: bool = True,
    horizontal_scale: float = 1.0,
) -> AdaptivePlayerResult:
    """零硬编码自适应玩家定位（大橙三角 / 缩远微型橙点 / 纯名字+小人 / 四向离屏小箭头）。

    `require_arrow_and_name=True` 时（仅在 OCR 可用时生效）要求方向三角与头顶名字同时命中，
    避免把火堆、装饰箭头、金色图标当成玩家。
    """
    hs = clamp_hs(horizontal_scale)

    def _detect_poses(
        fr: Frame, *, apply_ui_mask: bool | None = None, already_natural: bool = False,
    ) -> list[PlayerArrowPose]:
        if already_natural and hs < 0.999:
            # 外层已去压缩到 1280/hs 宽；直接跑核心，避免重复重采样。结果保持自然帧坐标。
            return _detect_map_player_poses_core(
                fr, apply_ui_mask=apply_ui_mask, min_area=24, max_area=2400, horizontal_scale=hs,
            )
        return detect_map_player_poses(fr, apply_ui_mask=apply_ui_mask, horizontal_scale=hs)

    return locate_player_adaptive_impl(
        frame,
        detect_poses_fn=_detect_poses,
        read_roi_text_fn=_read_roi_text,
        extract_yaw_fn=_extract_yaw_from_contour,
        feet_back_ratio=FEET_BACK_OFFSET_RATIO,
        ocr_fn=ocr_fn,
        self_name=self_name,
        planet_name=planet_name,
        exclude_names=exclude_names,
        predicted_xy=predicted_xy,
        apply_ui_mask=apply_ui_mask,
        require_arrow_and_name=require_arrow_and_name,
        horizontal_scale=hs,
    )


def match_self_player_pose(
    bgr: Frame | None,
    *,
    ocr_fn: Callable[..., Any] | None = None,
    self_name: str | None = None,
    predicted_xy: tuple[float, float] | None = None,
    apply_ui_mask: bool | None = None,
    horizontal_scale: float = 1.0,
) -> PlayerArrowPose | None:
    """好友岛多人/NPC 同屏防混淆：优先匹配头顶名字 OCR，再按预测坐标最近距离消歧。"""
    poses = detect_map_player_poses(bgr, apply_ui_mask=apply_ui_mask, horizontal_scale=horizontal_scale)
    if not poses:
        return None
    if len(poses) == 1:
        return poses[0]

    target = _normalize_name(self_name)
    if target and callable(ocr_fn) and bgr is not None:
        best_pose: PlayerArrowPose | None = None
        best_sim = 0.0
        for pose in poses:
            try:
                obs = _read_roi_text(ocr_fn, bgr, pose.name_roi)
            except (TaskStopped, GameWindowClosed):
                raise
            except Exception:
                continue
            sim = _name_match_score(obs, target)
            if sim > best_sim:
                best_sim = sim
                best_pose = pose
        if best_pose is not None and best_sim >= 0.50:
            return best_pose

    if predicted_xy is not None:
        px, py = float(predicted_xy[0]), float(predicted_xy[1])
        return min(poses, key=lambda p: math.hypot(p.foot_xy[0] - px, p.foot_xy[1] - py))

    return poses[0]


def compute_directed_swipes(
    center_xy: tuple[float, float],
    target_xy: tuple[float, float],
    viewport_step_xy: tuple[float, float],
    *,
    swipe_anchor: tuple[int, int] = (640, 290),
    screen_step_xy: tuple[float, float] = (520.0, 240.0),
    max_swipes: int = 3,
    deadzone_ratio: float = 0.35,
    horizontal_scale: float = 1.0,
) -> list[tuple[int, int, int, int]]:
    """从 `M` 图默认中心格 `(1,1)` 生成 0~N 次定向拖拽向量 `(x1, y1, x2, y2)`。

    视口向东（`dx > 0`）平移需要鼠标向西拖拽（`x2 < x1`），因此屏幕拖拽与目标偏移反号。
    21:9 下地图视口按自然比例横向更宽，同一自然像素拖拽量在归一化帧里要乘 `horizontal_scale`，
    故先把 x 坐标按 `640` 中心对称压缩回归一化帧。
    """
    if max_swipes <= 0:
        return []
    hs = clamp_hs(horizontal_scale)
    vx = max(1.0, float(viewport_step_xy[0]))
    vy = max(1.0, float(viewport_step_xy[1]))
    dx = float(target_xy[0]) - float(center_xy[0])
    dy = float(target_xy[1]) - float(center_xy[1])
    if abs(dx) <= vx * deadzone_ratio and abs(dy) <= vy * deadzone_ratio:
        return []

    steps_needed = max(1, int(math.ceil(max(abs(dx) / vx, abs(dy) / vy))))
    n_swipes = min(int(max_swipes), steps_needed)
    ax, ay = float(swipe_anchor[0]), float(swipe_anchor[1])
    sx_cap = max(20.0, float(screen_step_xy[0]))
    sy_cap = max(20.0, float(screen_step_xy[1]))

    def _map_x(x: int) -> int:
        if hs >= 0.999:
            return x
        return int(round(640.0 + (x - 640.0) * hs))

    swipes: list[tuple[int, int, int, int]] = []
    rem_x, rem_y = dx, dy
    for i in range(n_swipes):
        left = n_swipes - i
        step_dx = max(-vx, min(vx, rem_x / left))
        step_dy = max(-vy, min(vy, rem_y / left))
        rem_x -= step_dx
        rem_y -= step_dy
        # 屏幕拖拽反向，围绕 anchor 对称展开并钳位在安全视口内。
        drag_x = -(step_dx / vx) * sx_cap
        drag_y = -(step_dy / vy) * sy_cap
        x1 = int(max(140, min(1140, round(ax - drag_x * 0.5))))
        x2 = int(max(140, min(1140, round(ax + drag_x * 0.5))))
        y1 = int(max(100, min(480, round(ay - drag_y * 0.5))))
        y2 = int(max(100, min(480, round(ay + drag_y * 0.5))))
        mx1, mx2 = _map_x(x1), _map_x(x2)
        if math.hypot(mx2 - mx1, y2 - y1) >= 8.0:
            swipes.append((mx1, y1, mx2, y2))
    return swipes


def build_spiral_offsets(rows: int, cols: int) -> list[tuple[int, int]]:
    """生成覆盖 `rows x cols` 网格的由内向外兜底螺旋偏移 `(dc, dr)`（起点 `(0, 0)`）。"""
    r = max(1, int(rows))
    c = max(1, int(cols))
    cr, cc = r // 2, c // 2
    offsets = [(col - cc, row - cr) for row in range(r) for col in range(c)]
    # 先按切比雪夫环半径、再按顺时针极角排序，实现标准外扩螺旋。
    def _key(item: tuple[int, int]) -> tuple[int, float, int]:
        dc, dr = item
        ring = max(abs(dc), abs(dr))
        if ring == 0:
            return (0, 0.0, 0)
        angle = math.degrees(math.atan2(dc, -dr)) % 360.0
        return (ring, angle, abs(dc) + abs(dr))

    offsets.sort(key=_key)
    return offsets


__all__ = [
    "AdaptivePlayerCandidate",
    "AdaptivePlayerResult",
    "FEET_BACK_OFFSET_RATIO",
    "HOME_BTN_RING_1280",
    "HOME_BTN_ROI_1280",
    "MAP_VIEWPORT_ROI_1280",
    "NAME_CENTER_UP_RATIO",
    "OffscreenNameIndicator",
    "PlayerArrowPose",
    "build_spiral_offsets",
    "clean_player_name_token",
    "compute_directed_swipes",
    "detect_map_player_arrow",
    "detect_map_player_pose",
    "detect_map_player_poses",
    "detect_offscreen_name_indicators",
    "is_star_sea_island",
    "locate_player_adaptive",
    "match_self_player_pose",
]

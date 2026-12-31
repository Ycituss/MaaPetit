"""自动生成环岛巡海路线图并执行「贴海走线 + 视角朝海」解耦运动测试任务（`obsyc.coastal_route_test`）。

核心能力：
1. 基于已逐格对齐的岛屿 2.5D 导航栅格（`WeightedTraversableGrid` + `HeightTerrain`），自动提取外海连通轮廓，
   构建距水线约 1.2~2.2 m 的环岛闭合巡海路线，并为每个路点同时解算：
   - `walk_yaw_deg`：沿巡海折线的地面行走切向罗盘角；
   - `sea_yaw_deg`：垂直海岸线指向外海的第三人称镜头朝海罗盘角；
2. 自动在 `cache/islands/<island_id>/coastal_patrol_route.png` 导出高清巡海路线标注图
   （含环岛路线折线、行进方向箭头、朝海视角视锥射线、台阶跳跃点与里程统计图例）；
3. 实机闭环执行时将「鼠标镜头朝向伺服（锁定 `sea_yaw_deg` 朝向大海）」与「键盘 WASD 二维向量分解移动
   （`ΔΣ` 占空比调制，严格沿 `walk_yaw_deg` 巡海路线行走）」完全解耦，并在 M 图重锚时自动补偿侧移角色朝向差。
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np
from obsyc.custom_action import CustomAction

from obsyc.agent.task_control import task_time
from obsyc.agent.img_types import Frame, MaskBool
from obsyc.agent.client_config import parse_custom_param
from obsyc.agent.daily.runtime import Runtime
from obsyc.agent.jump_vision import has_jump_prompt
from obsyc.agent.navigation.coordinates import (
    IslandCoordinateMapper,
    IslandElevationProvider,
    resolve_world_cell_px,
)
from obsyc.agent.navigation.game_cache import WorldGrid
from obsyc.agent.navigation.island_cache import IslandCacheStore, load_player_name
from obsyc.agent.navigation.map_session import MapViewSession
from obsyc.agent.navigation.metric_field import MetricField
from obsyc.agent.navigation.minimap_bridge import MinimapStatePublisher
from obsyc.agent.navigation.motion import JumpThrottler, pitch_to_top_down
from obsyc.agent.navigation.odometry import (
    MotionVerdict,
    SparseLkMotionMonitor,
    StallDetector,
    VisualOdometry2D,
    scene_motion,
)
from obsyc.agent.navigation.pose_fusion import PoseEstimator2D
from obsyc.agent.navigation.terrain_cost import TERRAIN_WATER_DEEP
from obsyc.agent.navigation.weighted_grid import WeightedTraversableGrid, WeightedWaypoint, weighted_astar_plan
from obsyc.agent.registration import agent_action
from ._island_flat import attach_terrain_from_meta, decode_mask_runs
from .minimap_goto import (
    _CacheLoadFailure, _angle_diff_deg, _bearing_deg, _build_in_memory_pano_cache,
    _build_pose_config, _cell_desc, _load_verified_island_cache, _locate_player_anchor,
    _try_build_motion_driver,
)


@dataclass(frozen=True)
class CoastalWaypoint:
    """单个巡海路点：包含图面像素坐标、是否起跳、地面行进角与镜头朝海角。"""
    x: float
    y: float
    jump: bool
    walk_yaw_deg: float
    sea_yaw_deg: float


@dataclass(frozen=True)
class CoastalPatrolPlan:
    """自动生成的闭合环岛巡海路线规划结果。"""
    waypoints: tuple[CoastalWaypoint, ...]
    total_length_m: float
    jump_count: int
    anchor_count: int
    clockwise: bool


@dataclass(frozen=True)
class CoastalRouteTestResult:
    """巡海路线生成与实机走线测试结果。"""
    succeeded: bool
    island_id: str = ""
    route_image_path: str = ""
    waypoint_count: int = 0
    total_length_m: float = 0.0
    completed_waypoints: int = 0
    reason: str = ""


class VectorMoveModulator:
    """一阶 ΔΣ 二维 WASD 向量调制器：在镜头固定朝海时合成任意连续角度的地面移动方向。"""
    _DIRS: tuple[tuple[int, int, float, float], ...] = (
        (1, 0, 1.0, 0.0), (-1, 0, -1.0, 0.0), (0, 1, 0.0, 1.0), (0, -1, 0.0, -1.0),
        (1, 1, 0.70710678, 0.70710678), (1, -1, 0.70710678, -0.70710678),
        (-1, 1, -0.70710678, 0.70710678), (-1, -1, -0.70710678, -0.70710678),
    )

    def __init__(self) -> None:
        self._err_f: float = 0.0
        self._err_s: float = 0.0

    def reset(self) -> None:
        self._err_f = 0.0
        self._err_s = 0.0

    def step(self, unit_fwd: float, unit_strafe: float) -> tuple[int, int, float]:
        """输入相机系目标单位速度 `(fwd, strafe)`，输出当拍离散按键 `(kf, ks)` 与角色相对镜头偏角（度）。"""
        n = math.hypot(unit_fwd, unit_strafe)
        if n < 1e-4:
            self.reset()
            return (0, 0, 0.0)
        uf, us = float(unit_fwd) / n, float(unit_strafe) / n
        wf = uf + self._err_f
        ws = us + self._err_s
        best_kf, best_ks, best_vf, best_vs = 1, 0, 1.0, 0.0
        best_d2 = float("inf")
        for kf, ks, vf, vs in self._DIRS:
            d2 = (wf - vf) ** 2 + (ws - vs) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best_kf, best_ks, best_vf, best_vs = kf, ks, vf, vs
        self._err_f = max(-0.70, min(0.70, wf - best_vf))
        self._err_s = max(-0.70, min(0.70, ws - best_vs))
        body_offset_deg = math.degrees(math.atan2(float(best_ks), float(best_kf)))
        return (best_kf, best_ks, body_offset_deg)


def _resolve_coastal_dock_mask(grid: WeightedTraversableGrid) -> MaskBool:
    """读取游戏缓存识别的架空码头/栈桥及引桥掩膜，供巡海路线全程绕过码头。"""
    gh, gw = grid.shape
    meta = getattr(grid, "meta", None) or {}
    if "coastal_dock_runs" in meta:
        return decode_mask_runs(meta.get("coastal_dock_runs"), (gh, gw))
    return np.zeros((gh, gw), dtype=bool)


def _extract_patrol_walkable_and_ocean(
    grid: WeightedTraversableGrid,
    *,
    bypass_docks: bool = True,
) -> tuple[MaskBool, MaskBool, MaskBool]:
    """提取包含完整可走浅滩（`NavmeshSurface_0` 外沿）、且剔除架空码头的主岛可行域与外海掩膜。

    返回 `(main_walk, ext_ocean, dock_mask)`：
    - `main_walk`：包含沙滩与全部可涉水浅滩（直至浅滩最外沿）、但排除码头与引桥的最大连通可行域；
    - `ext_ocean`：从四边向内连通泛洪得到的外海（及被绕过的码头外凸轮廓），浅滩内部孤立礁石洞不会混入 `ext_ocean`，
      确保距离场梯度始终稳定指向外海且路线紧贴浅滩最外沿。
    """
    gh, gw = grid.shape
    dock_mask = _resolve_coastal_dock_mask(grid) if bypass_docks else np.zeros((gh, gw), dtype=bool)
    raw_walk = np.isfinite(grid.cost) & (grid.terrain_code != TERRAIN_WATER_DEEP) & (~dock_mask)
    n_cc, lbl, st, _ = cv2.connectedComponentsWithStats(raw_walk.astype(np.uint8), connectivity=8)
    if n_cc <= 1:
        return np.zeros((gh, gw), dtype=bool), np.ones((gh, gw), dtype=bool), dock_mask
    main_lbl = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    main_walk = lbl == main_lbl

    pad = np.ones((gh + 2, gw + 2), dtype=np.uint8)
    pad[1:-1, 1:-1] = (~main_walk).astype(np.uint8)
    cv2.floodFill(pad, np.zeros((gh + 4, gw + 4), dtype=np.uint8), (0, 0), (2,))
    ext_ocean = pad[1:-1, 1:-1] == 2
    return main_walk, ext_ocean, dock_mask


def _smooth_circular_angles(angles_deg: list[float], radius: int = 3) -> list[float]:
    if len(angles_deg) <= 2 or radius <= 0:
        return [float(a) % 360.0 for a in angles_deg]
    n = len(angles_deg)
    rads = [math.radians(a) for a in angles_deg]
    sins = [math.sin(r) for r in rads]
    coss = [math.cos(r) for r in rads]
    out: list[float] = []
    for i in range(n):
        sw, cw = 0.0, 0.0
        for d in range(-radius, radius + 1):
            w = float(radius + 1 - abs(d))
            idx = (i + d) % n
            sw += w * sins[idx]
            cw += w * coss[idx]
        out.append(math.degrees(math.atan2(sw, cw)) % 360.0)
    return out


def build_coastal_patrol_plan(
    grid: WeightedTraversableGrid,
    *,
    cell_meters: float = 0.6,
    clockwise: bool = True,
    anchor_step_cells: int = 9,
    bypass_docks: bool = True,
) -> CoastalPatrolPlan:
    """自动从岛屿 2.5D 栅格生成沿浅滩最外沿行走且自动绕过码头的闭合巡海路线与逐点朝海视角。"""
    gh, gw = grid.shape
    res_px = float(grid.resolution_px)
    main_walk, ext_ocean, _dock_mask = _extract_patrol_walkable_and_ocean(grid, bypass_docks=bypass_docks)
    if not np.any(main_walk):
        return CoastalPatrolPlan((), 0.0, 0, 0, clockwise)
    land_env = (~ext_ocean).astype(np.uint8)
    ocean_dist = cv2.distanceTransform(land_env, cv2.DIST_L2, 5)

    # 外海距离场的负梯度直接指向最近大海：gx>0 表示海在西侧，故朝海向量为 (-gx, -gy)。
    dist_blur = cv2.GaussianBlur(ocean_dist, (0, 0), 2.4)
    gx_d = cv2.Sobel(dist_blur, cv2.CV_32F, 1, 0, ksize=5)
    gy_d = cv2.Sobel(dist_blur, cv2.CV_32F, 0, 1, ksize=5)

    # 浅滩内部礁石/建筑孔洞的 1 格软避让缓冲，避免贴浅滩边走时擦碰水下礁石。
    inner_obs = (~main_walk) & (~ext_ocean)
    near_inner_obs = (
        (cv2.dilate(inner_obs.astype(np.uint8), np.ones((3, 3), dtype=np.uint8)) > 0) & main_walk
        if np.any(inner_obs) else np.zeros((gh, gw), dtype=bool)
    )

    contours, _ = cv2.findContours(land_env, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return CoastalPatrolPlan((), 0.0, 0, 0, clockwise)
    outer_cnt = max(contours, key=cv2.contourArea)
    pts = outer_cnt[:, 0, :]  # (N, 2) of (col, row)
    if len(pts) < 8:
        return CoastalPatrolPlan((), 0.0, 0, 0, clockwise)

    # 图像坐标系 (+x 东, +y 南) 下，有向面积 > 0 为顺时针（海在行进方向左侧），< 0 为逆时针。
    xs_c = pts[:, 0].astype(np.float64)
    ys_c = pts[:, 1].astype(np.float64)
    signed_area = 0.5 * float(np.sum(xs_c * np.roll(ys_c, -1) - np.roll(xs_c, -1) * ys_c))
    is_cw_now = signed_area > 0.0
    if bool(clockwise) != is_cw_now:
        pts = pts[::-1]

    # 沿浅滩+海岸外轮廓等步长采样锚点，紧贴 NavmeshSurface_0 可走外沿（距深海跌落边 1.0~1.8 格 ≈ 0.6~1.1m）。
    step_n = max(5, int(anchor_step_cells))
    anchors_rc: list[tuple[int, int]] = []
    for idx in range(0, len(pts), step_n):
        c_raw, r_raw = int(pts[idx, 0]), int(pts[idx, 1])
        best_rc: tuple[int, int] | None = None
        best_pen = float("inf")
        for dr in range(-5, 6):
            rr = r_raw + dr
            if rr < 0 or rr >= gh:
                continue
            for dc in range(-5, 6):
                cc = c_raw + dc
                if cc < 0 or cc >= gw or not main_walk[rr, cc]:
                    continue
                od = float(ocean_dist[rr, cc])
                if od < 1.0:
                    continue
                obs_pen = 1.2 if near_inner_obs[rr, cc] else 0.0
                pen = abs(od - 1.55) * 2.1 + 0.22 * math.hypot(dr, dc) + 0.25 * float(grid.cost[rr, cc]) + obs_pen
                if pen < best_pen:
                    best_pen = pen
                    best_rc = (rr, cc)
        if best_rc is not None:
            if not anchors_rc or math.hypot(best_rc[0] - anchors_rc[-1][0], best_rc[1] - anchors_rc[-1][1]) >= 3.5:
                anchors_rc.append(best_rc)

    if len(anchors_rc) >= 2 and math.hypot(anchors_rc[0][0] - anchors_rc[-1][0], anchors_rc[0][1] - anchors_rc[-1][1]) < 3.5:
        anchors_rc.pop()
    if len(anchors_rc) < 3:
        return CoastalPatrolPlan((), 0.0, 0, len(anchors_rc), clockwise)

    # 构造强贴海代价场：封禁被绕过的码头（`~main_walk` 置 inf），并对远离浅滩外沿施加递增软惩罚（最高 +9.5），
    # 保证路线全程紧贴浅滩最外沿涉水巡海，遇礁石仅微绕 1 格，遇码头从引桥根部平滑绕过绝不上码头。
    inland_penalty = np.clip((ocean_dist - 1.65) * 0.68, 0.0, 9.5).astype(np.float32)
    obs_buf_cost = np.where(near_inner_obs, np.float32(1.15), np.float32(0.0))
    coast_cost = np.where(main_walk, grid.cost + inland_penalty + obs_buf_cost, np.float32(np.inf))
    coast_grid = replace(grid, cost=coast_cost)

    def _rc_to_px(rc: tuple[int, int]) -> tuple[float, float]:
        return ((rc[1] + 0.5) * res_px, (rc[0] + 0.5) * res_px)

    # 筛出在 2.5D 高程跳边下真正相互可达的海岸主环锚点。
    valid_anchors: list[tuple[int, int]] = [anchors_rc[0]]
    for cand in anchors_rc[1:]:
        p_seg = weighted_astar_plan(coast_grid, _rc_to_px(valid_anchors[-1]), _rc_to_px(cand), simplify=True, snap_radius=3)
        if p_seg.reachable and p_seg.waypoints:
            valid_anchors.append(cand)
    if len(valid_anchors) < 3:
        return CoastalPatrolPlan((), 0.0, 0, len(valid_anchors), clockwise)

    raw_wps: list[WeightedWaypoint] = []
    m_cnt = len(valid_anchors)
    for i in range(m_cnt):
        a_u = _rc_to_px(valid_anchors[i])
        a_v = _rc_to_px(valid_anchors[(i + 1) % m_cnt])
        seg = weighted_astar_plan(coast_grid, a_u, a_v, simplify=True, snap_radius=3)
        if not seg.reachable or not seg.waypoints:
            continue
        pts_seg = seg.waypoints if not raw_wps else seg.waypoints[1:]
        for w in pts_seg:
            if not raw_wps or math.hypot(w.x - raw_wps[-1].x, w.y - raw_wps[-1].y) >= res_px * 0.45:
                raw_wps.append(w)

    if len(raw_wps) < 3:
        return CoastalPatrolPlan((), 0.0, 0, len(valid_anchors), clockwise)

    # 计算逐路点行进方位角与外海法向朝海视角（循环平滑消除锯齿抖动）。
    raw_sea_yaws: list[float] = []
    walk_yaws: list[float] = []
    nw = len(raw_wps)
    default_side_shift = -90.0 if clockwise else 90.0
    for i, wp in enumerate(raw_wps):
        nxt = raw_wps[(i + 1) % nw]
        wyaw = _bearing_deg(wp.x, wp.y, nxt.x, nxt.y)
        walk_yaws.append(wyaw)
        cc, rr = grid.world_to_cell(wp.x, wp.y)
        sx_v = -float(gx_d[rr, cc])
        sy_v = -float(gy_d[rr, cc])
        if math.hypot(sx_v, sy_v) >= 1e-3:
            syaw = math.degrees(math.atan2(sx_v, -sy_v)) % 360.0
        else:
            syaw = (wyaw + default_side_shift) % 360.0
        raw_sea_yaws.append(syaw)

    smooth_sea_yaws = _smooth_circular_angles(raw_sea_yaws, radius=3)
    px_per_m = res_px / max(0.1, float(cell_meters))
    total_px = sum(
        math.hypot(raw_wps[(i + 1) % nw].x - raw_wps[i].x, raw_wps[(i + 1) % nw].y - raw_wps[i].y)
        for i in range(nw)
    )
    coastal_wps = tuple(
        CoastalWaypoint(round(float(raw_wps[i].x), 2), round(float(raw_wps[i].y), 2), bool(raw_wps[i].jump), round(float(walk_yaws[i]), 1), round(float(smooth_sea_yaws[i]), 1))
        for i in range(nw)
    )
    return CoastalPatrolPlan(
        waypoints=coastal_wps, total_length_m=round(total_px / px_per_m, 1),
        jump_count=sum(1 for w in coastal_wps if w.jump), anchor_count=len(valid_anchors), clockwise=bool(clockwise),
    )


def render_coastal_patrol_image(
    pano_bgr: Frame,
    plan: CoastalPatrolPlan,
    out_path: Path | str,
    *,
    max_side: int = 2400,
) -> str:
    """在全景底图上绘制高清巡海闭合路线、行进方向箭头、朝海视角视锥与里程统计图例。"""
    ph, pw = pano_bgr.shape[:2]
    sc = min(1.0, float(max_side) / float(max(ph, pw, 1)))
    ow, oh = max(64, int(round(pw * sc))), max(64, int(round(ph * sc)))
    canvas = cv2.resize(pano_bgr, (ow, oh), interpolation=cv2.INTER_AREA) if sc < 1.0 else pano_bgr.copy()
    overlay = canvas.copy()

    wps = plan.waypoints
    if len(wps) >= 2:
        pts_i = np.array([[int(round(w.x * sc)), int(round(w.y * sc))] for w in wps], dtype=np.int32)
        # 1) 绘制朝海视角视锥与视线箭头（每隔约 16m 采样一处，清晰展示镜头朝向大海）。
        cone_len = max(26, int(round(46 * sc * 2.2)))
        accum_px = 0.0
        next_cone_at = 0.0
        cone_step_px = max(48.0, 260.0 * sc)
        for i, wp in enumerate(wps):
            p0 = (int(round(wp.x * sc)), int(round(wp.y * sc)))
            nxt = wps[(i + 1) % len(wps)]
            seg_d = math.hypot((nxt.x - wp.x) * sc, (nxt.y - wp.y) * sc)
            if accum_px >= next_cone_at:
                next_cone_at = accum_px + cone_step_px
                for half_fov in (-20.0, 20.0):
                    a_rad = math.radians(wp.sea_yaw_deg + half_fov)
                    a_rad2 = math.radians(wp.sea_yaw_deg - half_fov)
                    c1 = (int(round(p0[0] + math.sin(a_rad) * cone_len)), int(round(p0[1] - math.cos(a_rad) * cone_len)))
                    c2 = (int(round(p0[0] + math.sin(a_rad2) * cone_len)), int(round(p0[1] - math.cos(a_rad2) * cone_len)))
                    cv2.fillConvexPoly(overlay, np.array([p0, c1, c2], dtype=np.int32), (130, 90, 255), cv2.LINE_AA)
                    break
            accum_px += seg_d
        canvas = cv2.addWeighted(overlay, 0.26, canvas, 0.74, 0.0)

        # 2) 绘制巡海闭合主干线（深色外描边 + 高亮青色主线）。
        cv2.polylines(canvas, [pts_i], isClosed=True, color=(18, 28, 34), thickness=7, lineType=cv2.LINE_AA)
        cv2.polylines(canvas, [pts_i], isClosed=True, color=(255, 232, 0), thickness=3, lineType=cv2.LINE_AA)

        # 3) 绘制朝海视线箭头（珊瑚粉红）与沿途行进方向箭头（亮绿）及跳跃点菱形（亮黄）。
        accum_px = 0.0
        next_sea_arrow = 0.0
        next_walk_arrow = cone_step_px * 0.45
        milestone_idx = 1
        next_mile = cone_step_px * 2.2
        for i, wp in enumerate(wps):
            x0, y0 = wp.x * sc, wp.y * sc
            nxt = wps[(i + 1) % len(wps)]
            x1, y1 = nxt.x * sc, nxt.y * sc
            seg_d = math.hypot(x1 - x0, y1 - y0)
            p0 = (int(round(x0)), int(round(y0)))

            if accum_px >= next_sea_arrow:
                next_sea_arrow = accum_px + cone_step_px
                s_rad = math.radians(wp.sea_yaw_deg)
                tip = (int(round(x0 + math.sin(s_rad) * cone_len * 0.92)), int(round(y0 - math.cos(s_rad) * cone_len * 0.92)))
                cv2.arrowedLine(canvas, p0, tip, (30, 20, 60), 4, cv2.LINE_AA, tipLength=0.28)
                cv2.arrowedLine(canvas, p0, tip, (115, 82, 255), 2, cv2.LINE_AA, tipLength=0.28)

            if seg_d >= 10.0 and accum_px >= next_walk_arrow:
                next_walk_arrow = accum_px + cone_step_px * 0.85
                w_rad = math.radians(wp.walk_yaw_deg)
                mx, my = x0 + (x1 - x0) * 0.5, y0 + (y1 - y0) * 0.5
                a0 = (int(round(mx - math.sin(w_rad) * 10)), int(round(my + math.cos(w_rad) * 10)))
                a1 = (int(round(mx + math.sin(w_rad) * 12)), int(round(my - math.cos(w_rad) * 12)))
                cv2.arrowedLine(canvas, a0, a1, (10, 45, 10), 5, cv2.LINE_AA, tipLength=0.45)
                cv2.arrowedLine(canvas, a0, a1, (50, 255, 90), 2, cv2.LINE_AA, tipLength=0.45)

            if wp.jump:
                r_d = 7
                dia = np.array([[p0[0], p0[1] - r_d], [p0[0] + r_d, p0[1]], [p0[0], p0[1] + r_d], [p0[0] - r_d, p0[1]]], dtype=np.int32)
                cv2.fillConvexPoly(canvas, dia, (0, 215, 255), cv2.LINE_AA)
                cv2.polylines(canvas, [dia], True, (20, 30, 40), 1, cv2.LINE_AA)

            if i > 0 and accum_px >= next_mile:
                next_mile = accum_px + cone_step_px * 2.2
                cv2.circle(canvas, p0, 11, (20, 28, 36), -1, cv2.LINE_AA)
                cv2.circle(canvas, p0, 11, (255, 232, 0), 2, cv2.LINE_AA)
                lbl_s = str(milestone_idx)
                cv2.putText(canvas, lbl_s, (p0[0] - (4 if milestone_idx < 10 else 8), p0[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
                milestone_idx += 1

            accum_px += seg_d

        # 标记 0 号基准环起点 S。
        s0 = (int(round(wps[0].x * sc)), int(round(wps[0].y * sc)))
        cv2.circle(canvas, s0, 14, (20, 180, 70), -1, cv2.LINE_AA)
        cv2.circle(canvas, s0, 14, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, "S", (s0[0] - 5, s0[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)

    # 4) 顶部半透明信息图例横幅。
    banner_h = 74
    ban = canvas[:banner_h, : min(ow, 980)].copy()
    cv2.rectangle(canvas, (12, 10), (min(ow - 12, 970), banner_h), (18, 22, 28), -1)
    canvas[:banner_h, : min(ow, 980)] = cv2.addWeighted(canvas[:banner_h, : min(ow, 980)], 0.80, ban, 0.20, 0.0)
    dir_txt = "CW (Sea on Left)" if plan.clockwise else "CCW (Sea on Right)"
    line1 = f"AUTO COASTAL PATROL ROUTE | Length: {plan.total_length_m:.1f} m | Waypoints: {len(wps)} | Jumps: {plan.jump_count} | {dir_txt}"
    line2 = "Legend: Cyan Line + Green Arrows = Walk Trajectory | Coral Cones & Arrows = Seaward Camera Gaze | Yellow Diamond = Jump"
    cv2.putText(canvas, line1, (24, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 245, 190), 2, cv2.LINE_AA)
    cv2.putText(canvas, line2, (24, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (215, 230, 245), 1, cv2.LINE_AA)

    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", canvas)
    if not ok:
        raise OSError(f"无法编码巡海路线图: {dst}")
    dst.write_bytes(buf.tobytes())
    return str(dst)


def _to_minimap_wps(wps: tuple[CoastalWaypoint, ...], start_idx: int, count: int) -> list[WeightedWaypoint]:
    n = len(wps)
    if n == 0 or count <= 0:
        return []
    out: list[WeightedWaypoint] = []
    for k in range(min(count, n + 1)):
        w = wps[(start_idx + k) % n]
        out.append(WeightedWaypoint(x=w.x, y=w.y, jump=w.jump))
    return out


def run_coastal_route_test(
    runtime: Any,
    *,
    island_id: str = "",
    clockwise: bool = True,
    laps: int = 1,
    export_only: bool = False,
    max_total_sec: float = 900.0,
    cache_root: Path | str | None = None,
    motion_driver: Any | None = None,
    map_session: MapViewSession | None = None,
    use_game_cache: bool = False,
    game_cache_root: Path | str | None = None,
    account_uid: str = "",
) -> CoastalRouteTestResult:
    """自动生成环岛巡海路线标注图，并以「贴海走线 + 镜头朝海」模式闭环执行巡海测试（支持零全景缓存地图直启）。"""
    store = IslandCacheStore(cache_root)
    runtime_base = store.root.parent if store.root.name == "islands" else store.root
    loaded = _load_verified_island_cache(
        runtime,
        store,
        island_id=island_id,
        game_cache_root=game_cache_root,
        account_uid=account_uid,
        use_game_cache=use_game_cache,
        prefer_navmesh=False,
        task_label="巡海测试",
    )
    if isinstance(loaded, _CacheLoadFailure):
        return CoastalRouteTestResult(False, island_id=loaded.island_id, reason=loaded.reason)

    cid = loaded.cid
    pano = loaded.pano
    grid = loaded.grid
    meta = loaded.meta
    obj = loaded.obj
    overrides = loaded.overrides
    cal = loaded.cal
    is_cache_only = loaded.is_cache_only

    if grid.terrain is None or "coastal_dock_runs" not in (grid.meta or {}):
        attach_terrain_from_meta(runtime, grid, meta)

    planet_name = str(meta.get("planet_name") or cid)
    ph, pw = pano.shape[:2]
    wg = WorldGrid.from_meta(meta.get("world_grid"))
    eff_wg = wg if wg is not None else WorldGrid(width=max(1, int(grid.shape[1])), height=max(1, int(grid.shape[0])))
    res_px = resolve_world_cell_px(meta, world_grid=eff_wg, grid=grid, pano_size=(pw, ph), calibration=cal)
    cell_m = float(wg.meters_per_cell) if wg is not None else 0.6
    px_per_m = float(res_px) / max(0.1, cell_m)
    nav_cell_m = cell_m * (float(grid.resolution_px) / max(1.0, float(res_px)))

    plan = build_coastal_patrol_plan(grid, cell_meters=nav_cell_m, clockwise=clockwise)
    if len(plan.waypoints) < 3:
        runtime.log(f"巡海测试中止：未能从岛屿「{planet_name}」提取闭合海岸巡逻路线。")
        return CoastalRouteTestResult(False, island_id=cid, reason="route_empty")

    route_img_path = render_coastal_patrol_image(
        pano, plan, store.island_dir(cid) / "coastal_patrol_route.png",
    )
    dir_cn = "顺时针（大海在左侧）" if plan.clockwise else "逆时针（大海在右侧）"
    runtime.log(
        f"[巡海建线] {planet_name} | 方向={dir_cn}，闭合环线总长 {plan.total_length_m:.1f} m，"
        f"共 {len(plan.waypoints)} 个贴海路点（海岸锚点 {plan.anchor_count} 处，跳跃点 {plan.jump_count} 处）。"
    )
    runtime.log(f"[路线出图] 已自动导出巡海路线标注图：{route_img_path}")

    if export_only:
        return CoastalRouteTestResult(
            True, island_id=cid, route_image_path=route_img_path,
            waypoint_count=len(plan.waypoints), total_length_m=plan.total_length_m, reason="exported",
        )

    active_trees = [t for t in (obj.trees if obj is not None else ()) if not t.removed]
    ov_rev = int(overrides.get("revision", 0) or 0)
    self_name = str(cal.get("self_player_name") or load_player_name(store.root) or "")
    session = map_session if map_session is not None else MapViewSession()
    driver = _try_build_motion_driver(runtime) if motion_driver is None else motion_driver
    if driver is None:
        runtime.log("巡海测试中止：无法初始化游戏输入控制器。")
        return CoastalRouteTestResult(
            False, island_id=cid, route_image_path=route_img_path,
            waypoint_count=len(plan.waypoints), total_length_m=plan.total_length_m, reason="no_motion_driver",
        )

    pano_cache, h_rect = (
        (None, None)
        if is_cache_only
        else _build_in_memory_pano_cache(pano, meta, store.root / "_tmp_coastal", runtime)
    )
    coord_mapper = IslandCoordinateMapper(
        world_grid=eff_wg,
        cell_px=float(res_px),
        elevation_provider=IslandElevationProvider(
            terrain_height=(grid.terrain.height if grid.terrain is not None else None),
            terrain_code=grid.terrain_code,
            world_grid_shape=(eff_wg.height, eff_wg.width),
        ),
        island_id=cid,
        planet_name=planet_name,
        pano_size=(pw, ph),
    )
    pub = MinimapStatePublisher(cache_root=runtime_base)
    cwps = plan.waypoints
    n_cwp = len(cwps)

    try:
        pub.publish(
            active=True, task_name="coastal_route_test", phase="locating",
            status_text=f"正在定位起点（巡海环线 {plan.total_length_m:.0f}m）",
            island_id=cid, planet_name=planet_name, pano_w=pw, pano_h=ph, tile_px=float(res_px),
            current_path=_to_minimap_wps(cwps, 0, n_cwp), trees=active_trees, overrides_revision=ov_rev, force=True,
        )
        # 轻压适中俯仰角并轻触 W 0.16s 对齐角色朝向与镜头航向（保留远海视野方便看海面鱼影）。
        try:
            pitch_to_top_down(runtime, driver.adapter, steps=3, dy_step=150)
            driver.move(1.0, 0.0)
            runtime.sleep(0.16)
        finally:
            driver.release_all()
        runtime.sleep(0.12)

        anc0 = _locate_player_anchor(
            runtime, pano_cache, h_rect, session=session, self_name=self_name, planet_name=planet_name,
            coord_mapper=coord_mapper, cache_root=store.root, island_id=cid,
        )
        if anc0 is None or runtime.stopped:
            runtime.log("巡海测试中止：未能在 M 大地图上定位角色起点。")
            return CoastalRouteTestResult(
                False, island_id=cid, route_image_path=route_img_path,
                waypoint_count=n_cwp, total_length_m=plan.total_length_m, reason="locate_failed",
            )

        pose_cfg = _build_pose_config(cal, res_px, cell_m)
        pose = PoseEstimator2D(
            x=anc0.x, y=anc0.y, yaw_deg=anc0.yaw_deg, config=pose_cfg, odometry=VisualOdometry2D(),
            metric=MetricField.from_meta({**(meta or {}), **(cal or {})}), yaw_known=bool(anc0.yaw_known),
            coord_mapper=coord_mapper, clock_fn=task_time.monotonic,
        )
        pose.apply_map_anchor(
            anc0.x, anc0.y, anc0.yaw_deg,
            allow_online_cal=False, now_sec=task_time.monotonic(), yaw_known=bool(anc0.yaw_known),
        )
        runtime.log(
            f"[起点定位] 角色位于 px=({anc0.x:.1f},{anc0.y:.1f}) [{_cell_desc(grid, wg, anc0.x, anc0.y)}]，"
            f"镜头航向={anc0.yaw_deg:.1f}°"
        )

        # 查找离玩家最近的海岸切入点，先用 A* 走上海岸环线（若玩家不在码头上则切入段同样禁走码头）。
        dock_mask_rt = _resolve_coastal_dock_mask(grid)
        nav_grid_no_dock = (
            replace(grid, cost=np.where(dock_mask_rt, np.float32(np.inf), grid.cost))
            if np.any(dock_mask_rt) else grid
        )
        p_col0, p_row0 = grid.world_to_cell(pose.x, pose.y)
        start_on_dock = bool(dock_mask_rt[p_row0, p_col0]) if np.any(dock_mask_rt) else False
        entry_idx = min(range(n_cwp), key=lambda i: math.hypot(cwps[i].x - pose.x, cwps[i].y - pose.y))
        entry_wp = cwps[entry_idx]
        approach = weighted_astar_plan(
            grid if start_on_dock else nav_grid_no_dock, (pose.x, pose.y), (entry_wp.x, entry_wp.y),
            simplify=True, snap_radius=8,
        )
        approach_wps: list[CoastalWaypoint] = []
        if approach.reachable and len(approach.waypoints) >= 2:
            for k in range(1, len(approach.waypoints)):
                aw = approach.waypoints[k]
                prev_aw = approach.waypoints[k - 1]
                wy = _bearing_deg(prev_aw.x, prev_aw.y, aw.x, aw.y)
                # 切入海岸段镜头平顺过渡：接近海岸最后 2 个路点提前把镜头转向大海。
                sy = entry_wp.sea_yaw_deg if k >= len(approach.waypoints) - 2 else wy
                approach_wps.append(CoastalWaypoint(x=aw.x, y=aw.y, jump=bool(aw.jump), walk_yaw_deg=wy, sea_yaw_deg=sy))
            app_m = sum(
                math.hypot(approach.waypoints[k].x - approach.waypoints[k - 1].x, approach.waypoints[k].y - approach.waypoints[k - 1].y)
                for k in range(1, len(approach.waypoints))
            ) / px_per_m
            runtime.log(
                f"[切入海岸] 距离最近海岸点 #{entry_idx} ({entry_wp.x:.0f},{entry_wp.y:.0f}) 约 {app_m:.1f} m，"
                f"共 {len(approach_wps)} 个切入路点。"
            )

        patrol_seq: list[tuple[bool, int, CoastalWaypoint]] = [
            (False, k, w) for k, w in enumerate(approach_wps)
        ]
        total_patrol_steps = max(1, int(laps)) * n_cwp + 1
        for step_k in range(total_patrol_steps):
            c_idx = (entry_idx + step_k) % n_cwp
            patrol_seq.append((True, c_idx, cwps[c_idx]))

        modulator = VectorMoveModulator()
        jumper = JumpThrottler(cooldown_s=0.55)
        stall_det = StallDetector(min_dt=0.38, threshold=1.40, max_ticks=4)
        lk_monitor = SparseLkMotionMonitor(downsample=0.5)
        lk_blocked_streak = 0
        init_t = task_time.monotonic()
        stall_det.reset(frame=runtime.capture(), now=init_t, reset_ticks=True)
        lk_monitor.reset(now_s=init_t, turn_loss_s=0.14)
        start_t = init_t
        last_tick_t = start_t
        last_log_t = start_t
        last_body_offset_deg = 0.0
        seq_idx = 0
        completed_coastal = 0

        while not runtime.stopped and seq_idx < len(patrol_seq):
            now = task_time.monotonic()
            if (now - start_t) > float(max_total_sec):
                runtime.log(f"[巡海超时] 已运行 {max_total_sec:.0f}s，安全结束巡海测试。")
                break
            dt = max(0.01, min(0.25, now - last_tick_t))
            last_tick_t = now

            wp_tol = max(20.0, res_px * 0.95)
            while seq_idx < len(patrol_seq):
                is_coast_cur, _, w_cur = patrol_seq[seq_idx]
                if math.hypot(w_cur.x - pose.x, w_cur.y - pose.y) <= wp_tol:
                    if is_coast_cur:
                        completed_coastal += 1
                    seq_idx += 1
                else:
                    break
            if seq_idx >= len(patrol_seq):
                break

            is_coastal, ring_i, wp = patrol_seq[seq_idx]
            prev_wp = patrol_seq[max(0, seq_idx - 1)][2]
            dist_wp = math.hypot(wp.x - pose.x, wp.y - pose.y)
            walk_yaw = _bearing_deg(pose.x, pose.y, wp.x, wp.y)
            # 核心解耦：海岸巡逻段镜头严格转向大海 sea_yaw_deg；内陆切入段镜头朝向行进方向。
            desired_cam_yaw = wp.sea_yaw_deg if is_coastal else walk_yaw
            cam_yaw_err = _angle_diff_deg(pose.yaw_deg, desired_cam_yaw)

            dpp = max(0.03, float(pose.config.deg_per_mouse_px))
            turn_dx = 0
            if abs(cam_yaw_err) >= 2.5:
                gain = 0.62 if abs(cam_yaw_err) > 25.0 else 0.45
                turn_dx = int(max(-165, min(165, round((cam_yaw_err / dpp) * gain))))

            pose.unlock_camera()
            if turn_dx != 0:
                driver.turn(turn_dx, 0)

            # 将期望地面行走方向 walk_yaw 投影到当前第三人称相机坐标系 (u_fwd, u_strafe)。
            rel_walk_deg = _angle_diff_deg(pose.yaw_deg, walk_yaw)
            rel_rad = math.radians(rel_walk_deg)
            u_fwd = math.cos(rel_rad)
            u_strafe = math.sin(rel_rad)
            kf, ks, body_off = modulator.step(u_fwd, u_strafe)
            last_body_offset_deg = body_off

            cur_frame = runtime.capture()
            # 贴海侧移观海保持平稳常速行走（不强开冲刺，保证贴海轨迹与视角极其稳定）。
            driver.set_sprint(False, frame=cur_frame, now=now)
            driver.move(float(kf), float(ks))
            prompt_visible = cur_frame is not None and has_jump_prompt(
                cur_frame,
                vertical_scale=getattr(runtime, "capture_vertical_scale", 1.0),
                horizontal_scale=getattr(runtime, "capture_horizontal_scale", 1.0),
            )
            if (kf != 0 or ks != 0) and prompt_visible:
                # 游戏内仅靠近真实可跳沿才会亮起 `[␣]` 跳跃键，规划跳点与普通巡海均以画面跳跃键为统一硬门控。
                jump_b = (getattr(driver.adapter, "bindings", {}) or {}).get("jump")
                jumper.try_jump(driver.adapter, jump_b, now=now, prompt_visible=prompt_visible)

            pose.predict_motion(
                dt, move_forward=float(kf), move_right=float(ks),
                sprinting=False, dx_mouse=float(turn_dx), sprint_age_s=None,
            )
            if turn_dx == 0:
                pose.lock_camera(True)
            pose.observe_visual_frame(
                cur_frame, dt, horizontal_scale=getattr(runtime, "capture_horizontal_scale", 1.0),
            )

            stalled = False
            if (kf != 0 or ks != 0) and cur_frame is not None:
                if abs(turn_dx) >= 18:
                    lk_monitor.reset(now_s=now, turn_loss_s=0.14)
                    lk_blocked_streak = 0
                else:
                    kn = max(1.0, math.hypot(float(kf), float(ks)))
                    lk_sample = lk_monitor.observe(
                        cur_frame,
                        now,
                        cmd_right=float(ks) / kn,
                        cmd_fwd=float(kf) / kn,
                        expected_speed_mps=float(pose.config.v_walk_px_s) / max(1.0, px_per_m),
                    )
                    if lk_sample.verdict in (MotionVerdict.WALL_STOP, MotionVerdict.WALL_SLIDE):
                        lk_blocked_streak += 1
                        if prompt_visible and jumper.can_jump(now):
                            jump_b = (getattr(driver.adapter, "bindings", {}) or {}).get("jump")
                            jumper.try_jump(driver.adapter, jump_b, now=now, prompt_visible=prompt_visible)
                        if lk_blocked_streak >= 2:
                            stalled = True
                    elif lk_sample.verdict == MotionVerdict.FREE:
                        lk_blocked_streak = 0
                        stall_det.reset(frame=cur_frame, now=now, reset_ticks=True)
                    elif lk_sample.verdict == MotionVerdict.LOW_TEXTURE:
                        lk_blocked_streak = 0
                        stalled, mot = stall_det.update_frame(cur_frame, now, scene_motion)
                        if prompt_visible and mot is not None and mot < 1.55 and jumper.can_jump(now):
                            jump_b = (getattr(driver.adapter, "bindings", {}) or {}).get("jump")
                            jumper.try_jump(driver.adapter, jump_b, now=now, prompt_visible=prompt_visible)
            else:
                lk_monitor.reset(now_s=now, turn_loss_s=0.14)
                lk_blocked_streak = 0

            rem_wps = [WeightedWaypoint(x=item[2].x, y=item[2].y, jump=item[2].jump) for item in patrol_seq[seq_idx : seq_idx + 45]]
            phase_txt = f"巡海 {completed_coastal}/{total_patrol_steps} · 朝海 {pose.yaw_deg:.0f}° / 走线 {walk_yaw:.0f}°" if is_coastal else f"切入海岸 → #{entry_idx}"
            pub.publish(
                active=True, task_name="coastal_route_test", phase="patrolling" if is_coastal else "approaching",
                status_text=phase_txt,
                island_id=cid, planet_name=planet_name, pano_w=pw, pano_h=ph, tile_px=float(res_px),
                pose=pose.snapshot(), current_path=rem_wps, target_xy=(wp.x, wp.y),
                trees=active_trees, overrides_revision=ov_rev,
            )

            if (now - last_log_t) >= 2.4:
                last_log_t = now
                key_tag = ("W" if kf > 0 else ("S" if kf < 0 else "")) + ("D" if ks > 0 else ("A" if ks < 0 else ""))
                runtime.log(
                    f"[巡海进度] {'贴海段' if is_coastal else '切入段'} #{ring_i} | 位置=({pose.x:.0f},{pose.y:.0f}) "
                    f"[{_cell_desc(grid, wg, pose.x, pose.y)}] | 行走方位={walk_yaw:.0f}° vs 镜头朝海={pose.yaw_deg:.0f}°"
                    f"（目标朝海={desired_cam_yaw:.0f}°，按键={key_tag or '-'}）"
                )

            reprobe_dec = pose.should_reprobe_map(now_sec=now, hard_stalled=stalled)
            if reprobe_dec.should_reprobe:
                driver.release_all()
                modulator.reset()
                pose.mark_reprobe_attempt(now_sec=now)
                anc = _locate_player_anchor(
                    runtime, pano_cache, h_rect, session=session, self_name=self_name,
                    planet_name=planet_name, predicted_xy=(pose.x, pose.y),
                    coord_mapper=coord_mapper, cache_root=store.root, island_id=cid,
                )
                if anc is not None:
                    # 关键物理补偿：M 图橙箭头显示的是角色身体朝向（cam_yaw + last_body_offset_deg），
                    # 减去最近一拍 WASD 侧移偏角即可无损还原真实第三人称镜头朝向 cam_yaw！
                    true_cam_yaw = (float(anc.yaw_deg) - last_body_offset_deg) % 360.0 if anc.yaw_known else pose.yaw_deg
                    pose.apply_map_anchor(
                        anc.x, anc.y, true_cam_yaw, allow_online_cal=False,
                        now_sec=task_time.monotonic(), yaw_known=bool(anc.yaw_known),
                    )
                    runtime.log(
                        f"[闭环纠偏] 原因={reprobe_dec.reason}，重定位至 ({anc.x:.0f},{anc.y:.0f}) "
                        f"[{_cell_desc(grid, wg, anc.x, anc.y)}]，还原镜头朝海角={pose.yaw_deg:.1f}°（角色箭头={anc.yaw_deg:.1f}°）"
                    )
                    if is_coastal:
                        nearest_i = min(range(n_cwp), key=lambda k: math.hypot(cwps[k].x - pose.x, cwps[k].y - pose.y))
                        # 对齐到环线上最近进度点继续顺次巡海，防止撞石后回退绕圈。
                        best_seq = min(
                            range(seq_idx, min(len(patrol_seq), seq_idx + 18)),
                            key=lambda s_i: math.hypot(patrol_seq[s_i][2].x - pose.x, patrol_seq[s_i][2].y - pose.y),
                        )
                        if math.hypot(patrol_seq[best_seq][2].x - pose.x, patrol_seq[best_seq][2].y - pose.y) <= res_px * 4.5:
                            seq_idx = best_seq
                        else:
                            rc_c, rc_r = grid.world_to_cell(pose.x, pose.y)
                            re_grid = grid if (np.any(dock_mask_rt) and dock_mask_rt[rc_r, rc_c]) else nav_grid_no_dock
                            re_app = weighted_astar_plan(re_grid, (pose.x, pose.y), (cwps[nearest_i].x, cwps[nearest_i].y), simplify=True, snap_radius=6)
                            if re_app.reachable and len(re_app.waypoints) >= 2:
                                ins = [
                                    (False, k, CoastalWaypoint(
                                        x=re_app.waypoints[k].x, y=re_app.waypoints[k].y,
                                        jump=bool(re_app.waypoints[k].jump),
                                        walk_yaw_deg=_bearing_deg(re_app.waypoints[k - 1].x, re_app.waypoints[k - 1].y, re_app.waypoints[k].x, re_app.waypoints[k].y),
                                        sea_yaw_deg=cwps[nearest_i].sea_yaw_deg,
                                    ))
                                    for k in range(1, len(re_app.waypoints))
                                ]
                                resume_pos = next(
                                    (
                                        s_i
                                        for s_i in range(seq_idx, len(patrol_seq))
                                        if patrol_seq[s_i][0] and patrol_seq[s_i][1] == nearest_i
                                    ),
                                    None,
                                )
                                tail_seq = patrol_seq[resume_pos:] if resume_pos is not None else patrol_seq[seq_idx:]
                                patrol_seq = ins + tail_seq
                                seq_idx = 0
                now_post = task_time.monotonic()
                stall_det.reset(frame=runtime.capture(), now=now_post, reset_ticks=True)
                lk_monitor.reset(now_s=now_post, turn_loss_s=0.14)
                lk_blocked_streak = 0
                last_tick_t = now_post
                continue

            runtime.sleep(0.055)

        runtime.log(
            f"[巡海完成] 已完成 {completed_coastal}/{total_patrol_steps} 个贴海路点，"
            f"路线标注图位于：{route_img_path}"
        )
        return CoastalRouteTestResult(
            completed_coastal > 0, island_id=cid, route_image_path=route_img_path,
            waypoint_count=n_cwp, total_length_m=plan.total_length_m,
            completed_waypoints=completed_coastal, reason="ok" if completed_coastal > 0 else "interrupted",
        )
    finally:
        driver.release_all()
        pub.close(phase="idle", status_text=f"{planet_name} (巡海结束)")


@agent_action("obsyc.coastal_route_test")
class CoastalRouteTestAction(CustomAction):
    """环岛巡海路线自动生成与「贴海走线 + 视角朝海」实机测试动作。"""

    def run(self, context, argv):
        params = parse_custom_param(getattr(argv, "custom_action_param", None), "巡海路线测试参数")
        cw = bool(params.get("clockwise", True))
        laps = max(1, int(params.get("laps", 1) or 1))
        export_only = bool(params.get("export_only", False))
        raw_cache = params.get("use_game_cache")
        use_cache = False if raw_cache in (None, "") else str(raw_cache).strip().lower() in ("1", "true", "yes", "on")
        runtime = Runtime(context)
        return run_coastal_route_test(
            runtime,
            island_id=str(params.get("island_id") or ""),
            clockwise=cw,
            laps=laps,
            export_only=export_only,
            use_game_cache=use_cache,
            account_uid=str(params.get("account_uid") or ""),
        ).succeeded


__all__ = [
    "CoastalPatrolPlan", "CoastalRouteTestAction", "CoastalRouteTestResult",
    "CoastalWaypoint", "VectorMoveModulator", "build_coastal_patrol_plan",
    "render_coastal_patrol_image", "run_coastal_route_test",
]

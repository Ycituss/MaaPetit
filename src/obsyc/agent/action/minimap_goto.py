"""小地图实时定点寻路动作（`obsyc.minimap_goto`）。

支持在小地图上任意点击目标坐标（或通过任务参数写入 `cache/runtime/minimap_nav_target.json`）：
1. 默认入口（`Obsyc_MinimapGoto`）开启纯缓存直启（`use_game_cache=True`），按当前活跃账号 UID
   直读本地只读 BTID+NVDB 缓存并以 8 位哈希隔离多账号，同时完整保留既有拼接底图与实时预览 UI；
2. 自动打开 `M` 大地图通过 16×16 加载网格相位锁（热定位）/ 缓存地形轮廓（冷启动）闭环定位角色当前位置；
3. 具备本地 `NVDB` 时优先使用原生 3D 连续多边形对偶图 + SSFA 漏斗拉直 + 动静态空气墙封边绕行（缺失时回退 2.5D 加权 A*）；
4. 默认固定视角 ΔΣ 调制（0 次高频转镜），接入 `SparseLkMotionMonitor` 撞墙监督、动态空气墙早停与 `[␣]` 画面门控定时跨阶跳跃。
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from numpy.typing import NDArray
from obsyc.custom_action import CustomAction

from obsyc.agent.img_types import Frame
from obsyc.agent.game_view import horizontal_scale_of
from obsyc.agent.client_config import parse_custom_param
from obsyc.agent.daily.runtime import Runtime
from obsyc.agent.jump_vision import has_jump_prompt
from obsyc.agent.navigation._panorama_spherical import clamp_reprobe_grid
from obsyc.agent.navigation.air_wall import AirWallAssessment, BarrierKind, DynamicAirWallTracker
from obsyc.agent.navigation.coordinates import (
    IslandCoordinateMapper,
    IslandElevationProvider,
    resolve_world_cell_px,
)
from obsyc.agent.navigation.game_cache import WorldGrid
from obsyc.agent.navigation.game_cache_map import (
    AmbiguousGameCacheAccountError,
    account_cache_tag,
    build_cache_bundle,
    check_existing_cache_account,
    compute_btid_inland_water_mask,
    is_synthetic_cache_pano,
    make_cache_island_id,
    resolve_active_cache_uid,
    select_cache_set,
)
from obsyc.agent.navigation.island_cache import IslandCacheStore, load_player_name
from obsyc.agent.navigation.jump_edges import HeightTerrain, build_grid_terrain
from obsyc.agent.navigation.map_panorama import ISLAND_2D_CONFIG, IslandPanoramaCache
from obsyc.agent.navigation.map_session import MapViewSession, close_map_safe
from obsyc.agent.navigation.metric_field import MetricField
from obsyc.agent.navigation.minimap_bridge import MinimapStatePublisher, read_minimap_nav_target
from obsyc.agent.navigation.models import GameWindowClosed, MapCheckpointDensity
from obsyc.agent.navigation.motion import JumpThrottler, execute_timed_step_jump, pitch_to_top_down
from obsyc.agent.navigation.navmesh_planner import (
    NavMeshGraph,
    plan_navmesh_path,
    quantize_8way_camera_cmd,
)
from obsyc.agent.navigation.odometry import (
    MotionVerdict,
    OnlineSpeedEstimator,
    SparseLkMotionMonitor,
    StallDetector,
    VisualOdometry2D,
    scene_motion,
)
from obsyc.agent.navigation.positioning import resolve_map_checkpoint_density, resolve_position_calibration_mode
from obsyc.agent.navigation.pose_fusion import (
    PoseConfig,
    PoseEstimator2D,
    apply_checkpoint_density_to_pose_config,
    reprobe_player_on_map,
)
from obsyc.agent.navigation.terrain_cost import (
    TERRAIN_BUILDING,
    TERRAIN_CLIFF_1,
    TERRAIN_FLAT,
    TERRAIN_RIVER_NARROW,
    TERRAIN_WATER_DEEP,
    _apply_hazard_soft_buffer,
)
from obsyc.agent.navigation.motion_kinematics import (
    ContinuousVectorModulator,
    DeadReckoningKinematics,
    MotionProfile,
)
from obsyc.agent.navigation.weighted_grid import (
    WeightedPath,
    WeightedTraversableGrid,
    WeightedWaypoint,
    weighted_astar_plan,
)
from obsyc.agent.registration import agent_action
from obsyc.agent.task_control import TaskStopped, task_time

from ._island_flat import attach_terrain_from_meta


@dataclass(frozen=True)
class MinimapGotoResult:
    """小地图定点寻路执行结果。"""

    succeeded: bool
    island_id: str = ""
    reached_targets: int = 0
    final_xy: tuple[float, float] | None = None
    reason: str = ""


def _angle_diff_deg(a: float, b: float) -> float:
    return ((float(b) - float(a) + 180.0) % 360.0) - 180.0


def _bearing_deg(x0: float, y0: float, x1: float, y1: float) -> float:
    return math.degrees(math.atan2(float(x1) - float(x0), -(float(y1) - float(y0)))) % 360.0


def _nav_cell_to_world_cell(
    col: int, row: int, grid: WeightedTraversableGrid, wg: WorldGrid,
) -> tuple[int, int]:
    """将导航栅格坐标 `(col, row)` 映射为 `WorldGrid` 格坐标，兼容 `grid.shape != (wg.height, wg.width)`。"""
    gh, gw = grid.shape
    if gh == wg.height and gw == wg.width:
        return (col, row)
    wcol = int(math.floor((float(col) + 0.5) * float(wg.width) / float(max(1, gw))))
    wrow = int(math.floor((float(row) + 0.5) * float(wg.height) / float(max(1, gh))))
    wcol = max(0, min(wg.width - 1, wcol))
    wrow = max(0, min(wg.height - 1, wrow))
    return (wcol, wrow)


def _cell_desc(
    grid: WeightedTraversableGrid, wg: WorldGrid | None, x: float, y: float,
) -> str:
    col, row = grid.world_to_cell(x, y)
    parts = [f"格({col},{row})"]
    if wg is not None:
        wcol, wrow = _nav_cell_to_world_cell(col, row, grid, wg)
        gx = wg.gx_min + wcol
        gz = wg.gz_min + wg.height - 1 - wrow
        parts.append(f"区块({gx},{gz})")
    if grid.terrain is not None:
        th, tw = grid.terrain.height.shape
        if 0 <= row < th and 0 <= col < tw:
            hv = float(grid.terrain.height[row, col])
            if math.isfinite(hv):
                parts.append(f"h={hv:+.2f}m")
    return " ".join(parts)


def _path_length_meters(path: WeightedPath, px_per_meter: float) -> float:
    wps = path.waypoints
    if len(wps) < 2:
        return 0.0
    px_len = sum(
        math.hypot(wps[i + 1].x - wps[i].x, wps[i + 1].y - wps[i].y)
        for i in range(len(wps) - 1)
    )
    return px_len / max(1e-3, float(px_per_meter))


def _remaining_meters(
    px: float, py: float, wps: tuple[Any, ...], wp_idx: int, px_per_meter: float,
) -> float:
    if not wps or wp_idx >= len(wps):
        return 0.0
    total_px = math.hypot(wps[wp_idx].x - px, wps[wp_idx].y - py)
    for i in range(wp_idx, len(wps) - 1):
        total_px += math.hypot(wps[i + 1].x - wps[i].x, wps[i + 1].y - wps[i].y)
    return total_px / max(1e-3, float(px_per_meter))


def _build_clearance_map_cells(grid: WeightedTraversableGrid) -> NDArray[np.float32]:
    """预计算可通行栅格到最近不可行障碍/深海/悬崖的欧氏净空距离图（单位：格）。"""
    walkable = np.isfinite(grid.cost) & (grid.terrain_code != TERRAIN_WATER_DEEP)
    if not np.any(walkable):
        return np.zeros(grid.shape, dtype=np.float32)
    return cv2.distanceTransform(walkable.astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)


def _estimate_corridor_clearance_cells(
    clearance_map: NDArray[np.float32],
    grid: WeightedTraversableGrid,
    cur_x: float,
    cur_y: float,
    wps: tuple[Any, ...],
    wp_idx: int,
    *,
    lookahead_m: float = 12.0,
    px_per_m: float = 53.33,
) -> float:
    """沿前方 `lookahead_m` 路径采样障碍净空 25 分位数（格），避免单个绕角顶点把整条开阔走廊压成窄廊。"""
    gh, gw = clearance_map.shape[:2]
    if gh == 0 or gw == 0 or not wps or wp_idx >= len(wps):
        return 2.0
    samples: list[float] = []
    rem_px = max(1.0, float(lookahead_m) * max(1.0, float(px_per_m)))
    px0, py0 = float(cur_x), float(cur_y)
    step_px = max(4.0, float(grid.resolution_px) * 0.5)
    for idx in range(wp_idx, len(wps)):
        px1, py1 = float(wps[idx].x), float(wps[idx].y)
        seg = math.hypot(px1 - px0, py1 - py0)
        if seg <= 1e-6:
            continue
        take = min(seg, rem_px)
        n_steps = max(1, int(math.ceil(take / step_px)))
        for k in range(n_steps + 1):
            frac = (take * (k / n_steps)) / seg
            sx = px0 + (px1 - px0) * frac
            sy = py0 + (py1 - py0) * frac
            cc, cr = grid.world_to_cell(sx, sy)
            if 0 <= cr < gh and 0 <= cc < gw:
                val = float(clearance_map[cr, cc])
                if math.isfinite(val):
                    samples.append(max(0.0, val))
        rem_px -= take
        px0, py0 = px1, py1
        if rem_px <= 1e-3:
            break
    if not samples:
        return 2.0
    samples.sort()
    return samples[len(samples) // 4]


def _has_structural_frame_motion(start_fr: Frame, end_fr: Frame, threshold: float) -> bool:
    """低纹理画面运动核验：先去全局亮度均值再验证空间结构位移，拒绝纯亮度微变伪造位移证据。"""
    if start_fr.shape != end_fr.shape or start_fr.ndim != 3:
        return False
    h, w = int(start_fr.shape[0]), int(start_fr.shape[1])
    y0, y1 = int(h * 0.18), int(h * 0.80)
    x0, x1 = int(w * 0.12), int(w * 0.88)
    if y1 <= y0 + 16 or x1 <= x0 + 16:
        return False
    g1 = cv2.cvtColor(start_fr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32)
    g2 = cv2.cvtColor(end_fr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32)
    g1_zm = g1 - float(g1.mean())
    g2_zm = g2 - float(g2.mean())
    # 纯均匀平面或全局曝光/亮度漂移在去均值后差异趋近 0。
    if float(np.std(g1_zm)) < 1.5 or float(np.std(g2_zm)) < 1.5:
        return False
    struct_mad = float(np.mean(np.abs(g1_zm - g2_zm)))
    if struct_mad < max(1.5, float(threshold)):
        return False
    win = cv2.createHanningWindow((g1_zm.shape[1], g1_zm.shape[0]), cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(g1_zm, g2_zm, win)
    return math.hypot(float(dx), float(dy)) >= 2.0 and float(resp) >= 0.12


def _compute_step_jump_trajectory(
    start_xy: tuple[float, float],
    target_xy: tuple[float, float],
    *,
    camera_yaw_deg: float,
    fixed_camera: bool,
    expected_jump_px: float,
    approach_dist_px: float = 0.0,
    cmd_fwd: float | None = None,
    cmd_right: float | None = None,
) -> tuple[int | None, float, float, float, tuple[float, float]]:
    """按实际发送的方向键向量计算跨阶方向及覆盖「助跑 + 完整物理跳距」的校验终点。

    返回 `(sector, unit_fwd, unit_right, actual_world_bearing_deg, traj_end_px)`：
    - 固定视角下与 `quantize_8way_camera_cmd` 的真实八向按键完全一致（覆盖最高 22.5° 量化偏差）；
    - 轨迹长度覆盖 `max(dist_to_target, approach_dist_px + expected_jump_px)`，使前瞻拦截、
      助跑起跳复核与落地位置预测保持严格同源。
    """
    raw_brg = _bearing_deg(start_xy[0], start_xy[1], target_xy[0], target_xy[1])
    raw_rel = _angle_diff_deg(camera_yaw_deg, raw_brg)
    sector: int | None = None
    if fixed_camera:
        sector, raw_fwd, raw_right = quantize_8way_camera_cmd(
            raw_rel, prev_sector=None, hysteresis_deg=0.0,
        )
        kn = max(1e-6, math.hypot(float(raw_fwd), float(raw_right)))
        u_fwd, u_right = float(raw_fwd) / kn, float(raw_right) / kn
        actual_rel_deg = math.degrees(math.atan2(u_right, u_fwd))
        actual_brg_deg = (float(camera_yaw_deg) + actual_rel_deg) % 360.0
    elif cmd_fwd is not None and cmd_right is not None and math.hypot(float(cmd_fwd), float(cmd_right)) > 0.25:
        kn = math.hypot(float(cmd_fwd), float(cmd_right))
        u_fwd, u_right = float(cmd_fwd) / kn, float(cmd_right) / kn
        actual_rel_deg = math.degrees(math.atan2(u_right, u_fwd))
        actual_brg_deg = (float(camera_yaw_deg) + actual_rel_deg) % 360.0
    else:
        rel_rad = math.radians(raw_rel)
        u_fwd, u_right = math.cos(rel_rad), math.sin(rel_rad)
        actual_brg_deg = raw_brg

    dist_target = math.hypot(float(target_xy[0]) - float(start_xy[0]), float(target_xy[1]) - float(start_xy[1]))
    total_len_px = max(dist_target, max(0.0, float(approach_dist_px)) + max(0.0, float(expected_jump_px)))
    rad_act = math.radians(actual_brg_deg)
    end_px = (
        float(start_xy[0]) + math.sin(rad_act) * total_len_px,
        float(start_xy[1]) - math.cos(rad_act) * total_len_px,
    )
    return (sector, u_fwd, u_right, actual_brg_deg, end_px)


@dataclass(frozen=True)
class _ChordExecOutcome:
    """单段 ΔΣ 连续角度直弦执行结果（显式区分有效计时推算位移与真实视觉运动证据）。"""

    executed_m: float
    effective_move_s: float
    elapsed_s: float
    stalled: bool = False
    stall_forward_m: float = 0.0
    wall_hits: int = 0
    prompt_seen: bool = False
    retarget_cmd: dict[str, Any] | None = None
    stopped: bool = False
    last_frame: Frame | None = None
    motion_verified: bool = False
    static_scene_detected: bool = False


def _execute_modulated_chord(
    runtime: Any,
    driver: Any,
    *,
    rel_yaw_deg: float,
    distance_m: float,
    speed_mps: float,
    turn_angle_deg: float,
    continuous: bool,
    release_on_finish: bool,
    lk_monitor: SparseLkMotionMonitor,
    stall_det: StallDetector,
    runtime_base: Path,
    active_seq: int,
    cid: str,
    watch_jump_prompt: bool = False,
    clock_fn: Callable[[], float] | None = None,
    initial_frame: Frame | None = None,
) -> _ChordExecOutcome:
    """按国服实测死区与 25 Hz 主轴长按 ΔΣ 调制精确走完一条连续角度直弦。

    核心机制：
    - 使用暂停感知有效任务时钟（默认 `task_time.monotonic`，支持可注入 `clock_fn`），
      避免前台暂停期间释放输入却累加墙钟导致高估位移；
    - 实时改点与停止检查同截屏采样解耦；距弦尾 360 ms 内禁止中段截屏防止拉长按键；
    - 抬键后基于起止画面差分与光流建立真实运动证据（`motion_verified` / `static_scene_detected`），
      杜绝把纯计时推算当成角色已移动的客观依据。
    """
    mod = ContinuousVectorModulator(rel_yaw_deg)
    eff_v = max(1.0, float(speed_mps))
    hold_s = DeadReckoningKinematics.compute_cn_chord_hold_s(
        distance_m,
        speed_mps=eff_v,
        modulator_speed_factor=mod.effective_speed_factor,
        turn_angle_deg=turn_angle_deg,
        continuous=continuous,
        min_hold_s=0.060,
    )
    if hold_s <= 0.0:
        return _ChordExecOutcome(0.0, 0.0, 0.0)

    clock = clock_fn if clock_fn is not None else task_time.monotonic
    tick_s = ContinuousVectorModulator.TICK_SECONDS
    sample_interval_s = 0.55
    capture_tail_guard_s = 0.36
    allow_mid_capture = hold_s >= 0.75
    retarget_poll_interval_s = 0.12
    rad_rel = math.radians(rel_yaw_deg)
    cmd_right_rel = math.sin(rad_rel)
    cmd_fwd_rel = math.cos(rad_rel)

    t0 = float(clock())
    prev_t = t0
    elapsed_s = 0.0
    prev_tick_elapsed = 0.0
    last_sample_elapsed = 0.0
    last_retarget_check_elapsed = 0.0
    checked_retarget_once = False
    lk_blocked_streak = 0
    wall_hits = 0
    stalled = False
    stall_forward_m = 0.0
    prompt_seen = False
    observed_free_motion = False
    static_scene_detected = False
    retarget_cmd: dict[str, Any] | None = None
    start_frame: Frame | None = initial_frame
    last_frame: Frame | None = initial_frame
    aborted = False

    if start_frame is not None:
        lk_monitor.reset(now_s=t0, turn_loss_s=0.0)
        lk_monitor.observe(
            start_frame,
            t0,
            cmd_right=cmd_right_rel,
            cmd_fwd=cmd_fwd_rel,
            delta_elev_m=0.0,
            expected_speed_mps=eff_v * mod.effective_speed_factor,
        )

    try:
        while not runtime.stopped:
            rem_s = hold_s - elapsed_s
            # 将实时改点/停止检查与截屏光流采样彻底解耦：无论短弦（<0.75s）还是弦尾保护期均实时响应改点。
            if (
                (not checked_retarget_once)
                or (elapsed_s - last_retarget_check_elapsed) >= retarget_poll_interval_s
                or rem_s <= 0.002
            ):
                checked_retarget_once = True
                last_retarget_check_elapsed = elapsed_s
                latest = read_minimap_nav_target(runtime_base)
                if latest is not None and int(latest["seq"]) != active_seq:
                    if not latest["island_id"] or latest["island_id"] == cid:
                        retarget_cmd = latest
                        aborted = True
                        break
            if rem_s <= 0.002:
                break
            dt_mod = max(0.0, elapsed_s - prev_tick_elapsed)
            prev_tick_elapsed = elapsed_s
            kf, kr = mod.tick(dt_mod if elapsed_s > 0.0 else None)
            driver.move(kf, kr)

            if allow_mid_capture and rem_s >= capture_tail_guard_s and (elapsed_s - last_sample_elapsed) >= sample_interval_s:
                last_sample_elapsed = elapsed_s
                cur_fr = runtime.capture()
                if cur_fr is not None:
                    if start_frame is None:
                        start_frame = cur_fr
                    last_frame = cur_fr
                    now_m = float(clock())
                    if watch_jump_prompt and has_jump_prompt(
                        cur_fr,
                        vertical_scale=getattr(runtime, "capture_vertical_scale", 1.0),
                        horizontal_scale=getattr(runtime, "capture_horizontal_scale", 1.0),
                    ):
                        prompt_seen = True
                        aborted = True
                        break
                    lk_sample = lk_monitor.observe(
                        cur_fr,
                        now_m,
                        cmd_right=cmd_right_rel,
                        cmd_fwd=cmd_fwd_rel,
                        delta_elev_m=0.0,
                        expected_speed_mps=eff_v * mod.effective_speed_factor,
                    )
                    if lk_sample.verdict in (MotionVerdict.WALL_STOP, MotionVerdict.WALL_SLIDE):
                        lk_blocked_streak += 1
                        wall_hits += 1
                        stall_forward_m = max(0.0, float(lk_sample.d_fwd_m))
                        if lk_blocked_streak >= 2:
                            stalled = True
                            aborted = True
                            break
                    elif lk_sample.verdict == MotionVerdict.FREE:
                        lk_blocked_streak = 0
                        stall_det.reset(frame=cur_fr, now=now_m, reset_ticks=True)
                        # 仅当特征点光流实测存在有效前向推进（排除宽限期、首帧静止或贴墙侧滑）才计入真实运动证据。
                        if (
                            int(lk_sample.inliers) >= 4
                            and float(lk_sample.eta_fwd) >= 0.25
                            and not (float(lk_sample.eta_lat) >= 0.28 and float(lk_sample.eta_fwd) < 0.65)
                            and math.hypot(float(lk_sample.d_fwd_m), float(lk_sample.d_right_m)) >= 0.06
                        ):
                            observed_free_motion = True
                    elif lk_sample.verdict == MotionVerdict.LOW_TEXTURE:
                        lk_blocked_streak = 0
                        st_low, _low_motion = stall_det.update_frame(cur_fr, now_m, scene_motion)
                        if start_frame is not None and _has_structural_frame_motion(
                            start_frame, cur_fr, float(stall_det.threshold)
                        ):
                            observed_free_motion = True
                        if st_low:
                            stall_forward_m = 0.0
                            stalled = True
                            aborted = True
                            break
                now_after_cap = float(clock())
                elapsed_s += max(0.0, now_after_cap - prev_t)
                prev_t = now_after_cap
                continue

            step_s = min(tick_s, max(0.0, hold_s - elapsed_s))
            if step_s > 0.0:
                runtime.sleep(step_s)
                now_after_sleep = float(clock())
                elapsed_s += max(0.0, now_after_sleep - prev_t)
                prev_t = now_after_sleep
            else:
                break
    finally:
        if release_on_finish or aborted or runtime.stopped:
            driver.release_all()

    # 抬键后执行运动证据终验（不拉长按键时长）：覆盖全部短弦（<0.75s）及未观测到 FREE 光流的弦段。
    if (
        (not aborted)
        and (not runtime.stopped)
        and (not observed_free_motion)
        and start_frame is not None
        and callable(getattr(runtime, "capture", None))
    ):
        end_fr = runtime.capture()
        if end_fr is not None:
            last_frame = end_fr
            end_t = float(clock())
            end_motion = float(scene_motion(start_frame, end_fr))
            lk_end = lk_monitor.observe(
                end_fr,
                end_t,
                cmd_right=cmd_right_rel,
                cmd_fwd=cmd_fwd_rel,
                delta_elev_m=0.0,
                expected_speed_mps=eff_v * mod.effective_speed_factor,
            )
            lk_wall_slide_or_stop = (
                lk_end.verdict in (MotionVerdict.WALL_STOP, MotionVerdict.WALL_SLIDE)
                or (
                    int(lk_end.inliers) >= 6
                    and (
                        (float(lk_end.eta_fwd) < 0.25 and float(lk_end.eta_lat) < 0.25)
                        or (float(lk_end.eta_lat) >= 0.28 and float(lk_end.eta_fwd) < 0.65)
                    )
                )
            )
            lk_has_real_motion = (
                lk_end.verdict == MotionVerdict.FREE
                and (not lk_wall_slide_or_stop)
                and int(lk_end.inliers) >= 4
                and float(lk_end.eta_fwd) >= 0.25
                and math.hypot(float(lk_end.d_fwd_m), float(lk_end.d_right_m)) >= 0.06
            )
            if end_motion < 1.0:
                static_scene_detected = True
                # 画面几乎纹丝不动（平均像素差 < 1.0），无论有纹理或无纹理、无论首帧光流是否仍停留在宽限态，
                # 均绝不视为已移动；达到最小位移门槛（>=0.30m）时直接实证受阻并清零推算位移。
                if float(distance_m) >= 0.30:
                    stalled = True
                    wall_hits += 1
                    stall_forward_m = max(0.0, float(lk_end.d_fwd_m)) if int(lk_end.inliers) >= 4 else 0.0
            elif lk_wall_slide_or_stop:
                stalled = True
                wall_hits += 1
                stall_forward_m = max(0.0, float(lk_end.d_fwd_m))
            elif lk_has_real_motion or (
                lk_end.verdict in (MotionVerdict.LOW_TEXTURE, MotionVerdict.IDLE)
                and _has_structural_frame_motion(start_frame, end_fr, float(stall_det.threshold))
            ):
                observed_free_motion = True

    est_from_time_m = min(
        float(distance_m),
        DeadReckoningKinematics.estimate_cn_chord_meters(
            elapsed_s,
            speed_mps=eff_v,
            modulator_speed_factor=mod.effective_speed_factor,
            turn_angle_deg=turn_angle_deg,
            continuous=continuous,
        ),
    )
    if (stalled or static_scene_detected) and not observed_free_motion:
        exec_m = min(float(distance_m), max(0.0, float(stall_forward_m)))
    else:
        exec_m = est_from_time_m
    eff_move_s = exec_m / eff_v
    return _ChordExecOutcome(
        executed_m=exec_m,
        effective_move_s=eff_move_s,
        elapsed_s=elapsed_s,
        stalled=stalled,
        stall_forward_m=stall_forward_m,
        wall_hits=wall_hits,
        prompt_seen=prompt_seen,
        retarget_cmd=retarget_cmd,
        stopped=bool(runtime.stopped),
        last_frame=last_frame,
        motion_verified=bool(observed_free_motion),
        static_scene_detected=bool(static_scene_detected),
    )


def _sample_ahead_cache_terrain(
    grid: WeightedTraversableGrid,
    px: float,
    py: float,
    *,
    bearing_deg: float,
    px_per_m: float,
    cur_z: float | None,
    lookahead_m: float = 0.85,
) -> tuple[bool, float | None, int]:
    """查询缓存栅格前方 `lookahead_m` 处是否平地可走、相对高差与地形码，用于排除已知台阶/障碍。"""
    rad = math.radians(float(bearing_deg))
    ahead_x = float(px) + math.sin(rad) * float(lookahead_m) * max(1.0, float(px_per_m))
    ahead_y = float(py) - math.cos(rad) * float(lookahead_m) * max(1.0, float(px_per_m))
    gx, gy = grid.world_to_cell(ahead_x, ahead_y)
    ahead_walkable = grid.is_walkable(gx, gy)
    ahead_tc = int(grid.terrain_code[gy, gx])
    ahead_dh: float | None = None
    if grid.terrain is not None:
        h_ahead = float(grid.terrain.height[gy, gx])
        if math.isfinite(h_ahead):
            if cur_z is not None and math.isfinite(float(cur_z)):
                ahead_dh = h_ahead - float(cur_z)
            else:
                cx, cy = grid.world_to_cell(px, py)
                h_cur = float(grid.terrain.height[cy, cx])
                if math.isfinite(h_cur):
                    ahead_dh = h_ahead - h_cur
    return (ahead_walkable, ahead_dh, ahead_tc)


def _format_waypoints_detail(
    wps: tuple[Any, ...], grid: WeightedTraversableGrid, wg: WorldGrid | None, max_items: int = 18,
) -> str:
    tokens: list[str] = []
    limit = max(4, int(max_items))
    indices = list(range(len(wps))) if len(wps) <= limit else (
        list(range(limit - 2)) + [-1, len(wps) - 1]
    )
    for idx in indices:
        if idx == -1:
            tokens.append(f"…(省{len(wps) - (limit - 1)}点)…")
            continue
        wp = wps[idx]
        col, row = grid.world_to_cell(wp.x, wp.y)
        if wg is not None:
            wcol, wrow = _nav_cell_to_world_cell(col, row, grid, wg)
            coord_tag = f"{wg.gx_min + wcol},{wg.gz_min + wg.height - 1 - wrow}"
        else:
            coord_tag = f"{col},{row}"
        htag = ""
        if grid.terrain is not None and 0 <= row < grid.terrain.height.shape[0] and 0 <= col < grid.terrain.height.shape[1]:
            hv = float(grid.terrain.height[row, col])
            if math.isfinite(hv):
                htag = f"@{hv:+.1f}m"
        jtag = "[跳]" if getattr(wp, "jump", False) else ""
        tokens.append(f"#{idx}({wp.x:.0f},{wp.y:.0f}|g:{coord_tag}{htag}){jtag}")
    return " → ".join(tokens)


def _build_in_memory_pano_cache(
    pano_bgr: Frame, meta: dict[str, Any], tmp_dir: Path, runtime: Any | None = None,
) -> tuple[IslandPanoramaCache, Frame]:
    sc = float(meta.get("scale", 1.0) or 1.0)
    pc = IslandPanoramaCache(cache_dir=tmp_dir, config=ISLAND_2D_CONFIG, scale=sc)
    pc.restore_geometry(meta)
    if runtime is not None:
        pc.bind_runtime_scale(horizontal_scale_of(runtime))
    pc._set_pano_images(pano_bgr)
    md = dict(meta)
    md.setdefault("east_x", float(pano_bgr.shape[1]))
    md.setdefault("west_x", 0.0)
    md.setdefault("south_y", float(pano_bgr.shape[0]))
    md.setdefault("north_y", 0.0)
    pc.meta = md
    raw_h = meta.get("H_rect")
    if bool(meta.get("flat_rectified")) or not isinstance(raw_h, list):
        h_rect = np.eye(3, dtype=np.float64)
    else:
        try:
            arr = np.asarray(raw_h, dtype=np.float64)
            h_rect = arr if arr.shape == (3, 3) else np.eye(3, dtype=np.float64)
        except (TypeError, ValueError):
            h_rect = np.eye(3, dtype=np.float64)
    return pc, h_rect


def _try_build_motion_driver(runtime: Any) -> Any | None:
    try:
        from obsyc.agent.navigation.controller import ForegroundInput
        from obsyc.agent.navigation.motion import ForegroundMotionDriver
        return ForegroundMotionDriver(
            runtime,
            ForegroundInput(runtime.controller, lambda: runtime.stopped, bindings=getattr(runtime, "game_keys", None)),
        )
    except (TaskStopped, GameWindowClosed):
        raise
    except Exception:
        return None


def _build_pose_config(
    cal: dict[str, Any],
    res_px: float,
    cell_m: float,
    *,
    checkpoint_density: str = "medium",
) -> PoseConfig:
    px_per_m = float(res_px) / max(0.1, float(cell_m))
    walk_default = 2.924 * px_per_m
    sprint_default = 4.148 * px_per_m
    slow_default = 0.857 * px_per_m
    cal_flagged = bool(cal.get("calibrated"))
    raw_walk = float(cal.get("v_walk_px_s") or 0.0)
    raw_sprint = float(cal.get("v_sprint_px_s") or 0.0)
    use_cal_speed = cal_flagged and (0.55 * walk_default <= raw_walk <= 1.65 * walk_default)
    v_walk = raw_walk if use_cal_speed else walk_default
    v_sprint = raw_sprint if (use_cal_speed and raw_sprint > raw_walk) else sprint_default
    dpp = float(cal.get("deg_per_mouse_px") or 0.046)
    dpp_src = str(cal.get("dpp_source") or "")
    cfg = PoseConfig(
        v_walk_px_s=v_walk,
        v_sprint_px_s=v_sprint,
        v_sprint_burst_px_s=v_sprint * 1.18,
        v_slow_walk_px_s=slow_default,
        deg_per_mouse_px=dpp,
        dpp_source=dpp_src,
        tile_px=float(res_px),
        sigma_xy_init=max(2.0, res_px * 0.20),
        sigma_xy_floor=max(1.5, res_px * 0.12),
    )
    return apply_checkpoint_density_to_pose_config(cfg, checkpoint_density, tile_px=float(res_px))


def _render_preview_from_grid(
    grid: WeightedTraversableGrid,
    *,
    world_cell_px: float | None = None,
) -> Frame:
    """无 60 步拼接底图时，仅用本地缓存栅格合成轻量预览画布供实时小地图观察位置与轨迹。"""
    gh, gw = grid.shape
    res = max(1, int(grid.resolution_px))
    img = np.full((gh * res, gw * res, 3), (62, 58, 50), dtype=np.uint8)
    tc = grid.terrain_code
    if tc is not None and tc.shape == (gh, gw):
        color_map = np.full((gh, gw, 3), (86, 138, 86), dtype=np.uint8)
        color_map[tc == TERRAIN_WATER_DEEP] = (72, 92, 110)
        color_map[tc == TERRAIN_RIVER_NARROW] = (92, 132, 146)
        color_map[tc == TERRAIN_CLIFF_1] = (112, 112, 122)
        color_map[tc == TERRAIN_BUILDING] = (128, 116, 102)
        if grid.terrain is not None and grid.terrain.height.shape == (gh, gw):
            h_fin = np.isfinite(grid.terrain.height)
            color_map[~h_fin & (tc == TERRAIN_WATER_DEEP)] = (58, 76, 94)
        img = cv2.resize(color_map, (gw * res, gh * res), interpolation=cv2.INTER_NEAREST)
    cell_step_px = float(world_cell_px) if (world_cell_px is not None and float(world_cell_px) > 0.0) else float(res)
    chunk_step = max(1, int(round(16.0 * cell_step_px)))
    for x in range(0, gw * res, chunk_step):
        cv2.line(img, (x, 0), (x, gh * res - 1), (45, 165, 60), 1)
    for y in range(0, gh * res, chunk_step):
        cv2.line(img, (0, y), (gw * res - 1, y), (45, 165, 60), 1)
    return img


def _try_load_navmesh_graph(
    meta: dict[str, Any],
    *,
    active_uid: str = "",
    island_id: str = "",
) -> NavMeshGraph | None:
    """按缓存元数据与当前活跃账号 UID 定位本地只读 NVDB 文件并构建 3D 连续多边形对偶图。"""
    gc = meta.get("game_cache")
    if not isinstance(gc, dict):
        return None
    raw_root = gc.get("root")
    scene = gc.get("scene")
    map_id = gc.get("map_id")
    eff_island_id = str(island_id or meta.get("island_id") or "")
    if (
        check_existing_cache_account(
            meta,
            island_id=eff_island_id,
            active_uid=active_uid,
            cache_root=Path(raw_root) if raw_root else None,
        )
        != "ok"
    ):
        return None
    meta_uid = str(gc.get("uid") or "").strip()
    eff_uid = active_uid or meta_uid
    try:
        best = select_cache_set(
            Path(raw_root) if raw_root else None,
            uid=eff_uid,
            scene=int(scene) if scene is not None else None,
            map_id=int(map_id) if map_id is not None else None,
            strict_multi_account=True,
        )
    except (TaskStopped, GameWindowClosed):
        raise
    except Exception:
        return None
    if best is None or best.nav_path is None or not best.nav_path.is_file():
        return None
    try:
        blocked_mask = None
        wg = WorldGrid.from_meta(meta.get("world_grid"))
        if best.btid_paths:
            world = best.to_world_grid(grid=wg, samples=4)
            wg = world.grid
            water_masks = compute_btid_inland_water_mask(
                world.layers,
                (int(wg.height), int(wg.width)),
                heights=world.nav.height,
                coverage=world.nav.coverage,
            )
            blocked_mask = water_masks.blocked
        return NavMeshGraph.from_nvdb_path(
            best.nav_path,
            blocked_mask=blocked_mask,
            world_grid=wg,
        )
    except (TaskStopped, GameWindowClosed):
        raise
    except Exception:
        return None


def _build_grid_from_game_cache(
    cell_px: int = 32,
    *,
    cache_root: Path | str | None = None,
    uid: str = "",
    strict_multi_account: bool = True,
) -> tuple[Frame, WeightedTraversableGrid, dict[str, Any], NavMeshGraph | None] | None:
    """完全跳过 60 步全岛拼图：直接从当前账号的本地只读 NVDB+BTID 缓存构建导航栅格、预览底图与 3D 多边形图。"""
    try:
        bundle, world, chosen = build_cache_bundle(
            root=cache_root,
            uid=uid,
            cell_px=cell_px,
            nav_samples=4,
            strict_multi_account=strict_multi_account,
        )
    except (AmbiguousGameCacheAccountError, TaskStopped, GameWindowClosed):
        raise
    except Exception:
        return None
    wg = world.grid
    gh, gw = int(wg.height), int(wg.width)
    cov = world.nav.coverage
    heights = world.nav.height
    water_masks = compute_btid_inland_water_mask(
        world.layers,
        (gh, gw),
        heights=heights,
        coverage=cov,
    )
    walkable = np.isfinite(heights) & (cov > 0.0) & (~water_masks.blocked)
    cost = np.where(walkable, 1.0, np.inf).astype(np.float32)
    pad_sea = np.ones((gh + 2, gw + 2), dtype=np.uint8)
    pad_sea[1:-1, 1:-1] = (~walkable).astype(np.uint8)
    cv2.floodFill(pad_sea, np.zeros((gh + 4, gw + 4), dtype=np.uint8), (0, 0), (2,))
    outer_sea = pad_sea[1:-1, 1:-1] == 2
    inland_water = water_masks.inland_water
    inland_holes = (~walkable) & (~outer_sea) & (~inland_water)
    rb_layer = world.layers.get("RiverBank")
    cliff_layer = world.layers.get("Cliff")
    cliff_or_lip = water_masks.riverbank_lip_blocked.copy()
    if cliff_layer is not None and cliff_layer.mask.shape == (gh, gw):
        cliff_or_lip |= cliff_layer.mask & (~walkable) & (~inland_water)
    if rb_layer is not None and rb_layer.mask.shape == (gh, gw):
        cliff_or_lip |= rb_layer.mask & (~walkable) & (~inland_water) & (~outer_sea)
    inland_building = inland_holes & (~cliff_or_lip)

    tc = np.where(walkable, TERRAIN_FLAT, TERRAIN_WATER_DEEP).astype(np.uint8)
    tc[inland_water] = TERRAIN_RIVER_NARROW
    tc[inland_building] = TERRAIN_BUILDING
    tc[cliff_or_lip] = TERRAIN_CLIFF_1
    terrain = build_grid_terrain(
        heights,
        walkable=walkable,
        grid_shape=(gh, gw),
        cell_meters=float(wg.meters_per_cell),
    )
    # 有 3D HeightTerrain 定向跳边时，jmask 保持全 0，防止沿台地边缘平走误触连跳。
    jmask = np.zeros((gh, gw), dtype=np.uint8)
    _apply_hazard_soft_buffer(cost, jmask, tc)
    if terrain is None:
        terrain = HeightTerrain(height=heights, cell_meters=float(wg.meters_per_cell))
    wgrid = WeightedTraversableGrid(
        cost=cost,
        jump_mask=jmask,
        terrain_code=tc,
        terrain=terrain,
        resolution_px=cell_px,
        pano_w=int(bundle.image.shape[1]),
        pano_h=int(bundle.image.shape[0]),
    )
    chosen_uid = str(getattr(chosen, "uid", "") or "")
    acct_tag = account_cache_tag(chosen_uid)
    cache_island_id = make_cache_island_id(chosen.prefix, chosen_uid)
    meta = dict(bundle.registration)
    meta.update(
        {
            "island_id": cache_island_id,
            "account_tag": acct_tag,
            "planet_name": f"缓存地图({chosen.prefix})",
            "flat_rectified": True,
            "pano_w": int(bundle.image.shape[1]),
            "pano_h": int(bundle.image.shape[0]),
            "tile_px": float(cell_px),
            "grid_resolution_px": int(cell_px),
            "map_source": "game_cache",
        }
    )
    nav_graph: NavMeshGraph | None = None
    if chosen.nav_path is not None and chosen.nav_path.is_file():
        try:
            nav_graph = NavMeshGraph.from_nvdb_path(
                chosen.nav_path,
                blocked_mask=water_masks.blocked,
                world_grid=wg,
            )
        except (TaskStopped, GameWindowClosed):
            raise
        except Exception:
            nav_graph = None
    return bundle.image, wgrid, meta, nav_graph


def _locate_player_anchor(
    runtime: Any,
    pano_cache: IslandPanoramaCache | None,
    h_rect: Frame | None,
    *,
    session: MapViewSession,
    self_name: str,
    planet_name: str,
    predicted_xy: tuple[float, float] | None = None,
    coord_mapper: IslandCoordinateMapper | None = None,
    cache_root: Path | str | None = None,
    island_id: str = "",
    calibration_mode: str | None = None,
) -> Any | None:
    meta = (pano_cache.meta or {}) if pano_cache is not None else {"map_source": "game_cache", "flat_rectified": True}
    eff_r, eff_c = clamp_reprobe_grid(meta, 4, 4) if pano_cache is not None else (4, 4)
    is_flat_max = (
        pano_cache is None
        or bool(meta.get("flat_rectified"))
        or meta.get("stitch_mode") == "flat_wasd_rows"
        or meta.get("map_source") == "game_cache"
    )
    zoom_modes = ("max",) if is_flat_max else ("max", "min")
    ctx = getattr(runtime, "context", None) or getattr(runtime, "_context", None)
    eff_cal_mode = calibration_mode
    if eff_cal_mode is None and (pano_cache is None or meta.get("map_source") == "game_cache"):
        eff_cal_mode = "grid_diff"
    eff_cache_root = None if pano_cache is None else cache_root
    for zmode in zoom_modes:
        if runtime.stopped:
            return None
        anc = reprobe_player_on_map(
            runtime,
            pano_cache,
            h_rect,
            predicted_xy=predicted_xy,
            self_name=self_name or None,
            planet_name=planet_name or None,
            grid_rows=eff_r,
            grid_cols=eff_c,
            map_session=session,
            zoom_mode=zmode,
            calibration_mode=eff_cal_mode,
            coord_mapper=coord_mapper,
            context=ctx,
            cache_root=eff_cache_root,
            island_id=island_id,
        )
        if anc is not None:
            return anc
    return None


@dataclass
class _GotoSession:
    """定点寻路单次会话的不变环境与组件句柄。"""

    runtime: Any
    store: IslandCacheStore
    runtime_base: Path
    cid: str
    planet_name: str
    pano_cache: IslandPanoramaCache | None
    h_rect: Frame | None
    grid: WeightedTraversableGrid
    nav_graph: NavMeshGraph | None
    wg: WorldGrid | None
    eff_wg: WorldGrid
    res_px: float
    cell_m: float
    px_per_m: float
    pw: int
    ph: int
    active_trees: list[Any]
    ov_rev: int
    self_name: str
    session: MapViewSession
    driver: Any
    coord_mapper: IslandCoordinateMapper
    pub: MinimapStatePublisher
    pose: PoseEstimator2D
    clearance_map: NDArray[np.float32]
    resolved_density: MapCheckpointDensity
    fixed_camera: bool
    prefer_navmesh: bool
    precision_final_approach: bool
    standby_sec: float
    max_leg_sec: float
    cal: dict[str, Any]
    anc0_yaw_known: bool
    clock_fn: Callable[[], float] = task_time.monotonic


@dataclass
class _GotoLegState:
    """定点寻路循环中的可变航位、规划与动态障碍状态。"""

    active_seq: int
    tx: float
    ty: float
    cur_path: WeightedPath
    goal_xy: tuple[float, float]
    wp_idx: int
    reached_count: int
    leg_start_t: float
    last_tick_t: float
    last_poll_t: float
    last_progress_log_t: float
    sprint_since: float | None
    jumper: JumpThrottler
    step_timing: Any
    jump_prompt_latched: bool
    stall_det: StallDetector
    lk_monitor: SparseLkMotionMonitor
    speed_est: OnlineSpeedEstimator
    anchor_ref_xy: tuple[float, float]
    yaw_vector_calibrated: bool
    last_body_yaw_deg: float
    prev_elev_m: float | None
    prev_frame: Frame | None
    standby_until: float | None
    blocked_edges: set[tuple[tuple[int, int], tuple[int, int]]] = field(default_factory=set)
    blocked_poly_edges: set[tuple[int, int]] = field(default_factory=set)
    edge_fail_counts: dict[tuple[tuple[int, int], tuple[int, int]], int] = field(default_factory=dict)
    air_wall_tracker: DynamicAirWallTracker = field(default_factory=DynamicAirWallTracker)
    anchor_walk_sec: float = 0.0
    anchor_sprint_sec: float = 0.0
    anchor_arc_m: float = 0.0
    anchor_cmd_fwd_m: float = 0.0
    anchor_cmd_right_m: float = 0.0
    anchor_wall_hits: int = 0
    anchor_had_jump: bool = False
    open_loop_dist_m: float = 0.0
    open_loop_unc_cells: float = 0.0
    moving_continuously: bool = False
    lk_blocked_streak: int = 0
    last_lk_stall_fwd_m: float = 0.0
    prev_8way_sector: int | None = None
    final_refined_leg: bool = False
    final_reprobe_failures: int = 0
    exhausted_replan_count: int = 0
    barrier_replan_count: int = 0
    last_chord_motion_verified: bool = True
    has_unverified_chord_motion: bool = False
    static_no_progress_replans: int = 0
    last_stalled_anchor_xy: tuple[float, float] | None = None
    last_final_rem_m: float | None = None
    final_no_progress_count: int = 0


@dataclass(frozen=True)
class _AirWallProbeResult:
    """侧向探墙结果：同步返回评估结论、探墙期间捕获的改点/停止信号及是否需重定位。"""

    assessment: AirWallAssessment
    retarget_cmd: dict[str, Any] | None = None
    stopped: bool = False
    probe_moved: bool = False
    needs_relocate: bool = False


@dataclass(frozen=True)
class _PreparedMapArtifacts:
    """环境准备阶段解析完成的地图资源、坐标映射与目标像素坐标。"""

    cid: str
    planet_name: str
    pano: Frame
    grid: WeightedTraversableGrid
    meta: dict[str, Any]
    nav_graph: NavMeshGraph | None
    wg: WorldGrid | None
    eff_wg: WorldGrid
    is_cache_only: bool
    active_trees: list[Any]
    ov_rev: int
    cal: dict[str, Any]
    tx: float
    ty: float
    active_seq: int


@dataclass(frozen=True)
class _FinalApproachOutcome:
    """终点精近状态机返回结果。"""

    status: Literal["arrived", "replanned", "retarget", "abort_air_wall", "unreachable", "unconfirmed", "stopped"]
    dist_goal_px: float = 0.0
    retarget_cmd: dict[str, Any] | None = None


@dataclass(frozen=True)
class _LoadedIslandCache:
    """定点寻路与环岛巡海共用的多账号校验后地图加载结果。"""

    cid: str
    pano: Frame
    grid: WeightedTraversableGrid
    meta: dict[str, Any]
    nav_graph: NavMeshGraph | None
    obj: Any
    overrides: dict[str, Any]
    cal: dict[str, Any]
    is_cache_only: bool


@dataclass(frozen=True)
class _CacheLoadFailure:
    """共用地图加载失败原因。"""

    reason: str
    island_id: str = ""


def _load_verified_island_cache(
    runtime: Any,
    store: IslandCacheStore,
    *,
    island_id: str,
    game_cache_root: Path | str | None,
    account_uid: str,
    use_game_cache: bool,
    prefer_navmesh: bool,
    task_label: str = "定点寻路",
) -> _LoadedIslandCache | _CacheLoadFailure:
    """统一加载纯缓存或既有岛屿缓存，并强制执行多账号 UID 归属校验与隔离。"""
    cid = str(island_id or "").strip()
    active_uid = resolve_active_cache_uid(runtime, explicit_uid=account_uid)
    explicit_store_hit = bool(cid) and cid != "game_cache" and store.load_grid(cid) is not None
    want_cache_direct = (not explicit_store_hit) and (
        use_game_cache or cid == "game_cache" or cid.startswith("cache_")
    )
    nav_graph: NavMeshGraph | None = None
    obj = None
    overrides: dict[str, Any] = {}
    cal: dict[str, Any] = {}
    is_cache_only = False

    if want_cache_direct:
        try:
            built = _build_grid_from_game_cache(
                cell_px=32,
                cache_root=game_cache_root,
                uid=active_uid,
                strict_multi_account=True,
            )
        except AmbiguousGameCacheAccountError:
            runtime.log(f"{task_label}中止：本地存在多个游戏账号缓存且未能确定当前账号，请先完成账号识别或指定账号。")
            return _CacheLoadFailure(reason="ambiguous_account_cache", island_id=cid or "game_cache")
        if built is None:
            runtime.log(f"{task_label}中止：未能从当前账号的本地游戏缓存（NVDB/BTID）构建地图。")
            return _CacheLoadFailure(reason="no_game_cache", island_id=cid or "game_cache")
        pano, grid, meta, built_nav = built
        nav_graph = built_nav if prefer_navmesh else None
        built_cid = str(meta.get("island_id") or "game_cache")
        if cid.startswith("cache_") and cid != built_cid:
            runtime.log(
                f"{task_label}中止：目标缓存标识「{cid}」与当前账号活跃缓存「{built_cid}」不匹配，已拦截跨账号目标。"
            )
            return _CacheLoadFailure(reason="account_cache_mismatch", island_id=built_cid)
        cid = built_cid
        is_cache_only = True
    else:
        if not cid:
            cached_ids = store.list_island_ids()
            if not cached_ids:
                runtime.log(f"{task_label}中止：未找到任何岛屿地图缓存，请先执行「岛屿地图初始化」。")
                return _CacheLoadFailure(reason="no_island_cache")
            if len(cached_ids) > 1:
                runtime.log(f"{task_label}中止：找到多个岛屿地图缓存，请指定 island_id。")
                return _CacheLoadFailure(reason="ambiguous_island_cache")
            cid = cached_ids[0]
        pano_opt = store.load_pano(cid)
        meta = store.load_meta(cid) or {}
        acct_status = check_existing_cache_account(
            meta,
            island_id=cid,
            active_uid=active_uid,
            cache_root=game_cache_root,
        )
        if acct_status == "account_cache_mismatch":
            runtime.log(
                f"{task_label}中止：本地岛屿缓存「{cid}」归属账号与当前活跃账号不一致，已拦截跨账号复用。"
            )
            return _CacheLoadFailure(reason="account_cache_mismatch", island_id=cid)
        if acct_status == "ambiguous_account_cache":
            runtime.log(
                f"{task_label}中止：本地存在多个游戏账号缓存且无法确认岛屿缓存「{cid}」是否归属当前账号，请先完成账号识别。"
            )
            return _CacheLoadFailure(reason="ambiguous_account_cache", island_id=cid)
        grid_opt = store.load_grid(cid)
        obj = store.load_objects(cid)
        overrides = store.load_overrides(cid)
        cal = store.load_calibration(cid)
        if grid_opt is None:
            runtime.log(f"{task_label}中止：岛屿缓存「{cid}」缺少底图或导航栅格文件。")
            return _CacheLoadFailure(reason="incomplete_cache", island_id=cid)
        grid = grid_opt
        if pano_opt is None:
            wg_prev = WorldGrid.from_meta(meta.get("world_grid")) if isinstance(meta.get("world_grid"), dict) else None
            wcell_px = resolve_world_cell_px(meta, grid=grid, world_grid=wg_prev)
            pano = _render_preview_from_grid(grid, world_cell_px=wcell_px)
            meta = dict(meta)
            meta["map_source"] = "game_cache"
            is_cache_only = True
            runtime.log(f"[缓存地图模式] 岛屿「{cid}」无 60 步拼接底图，已启用缓存地形预览 + 零全景相位锁。")
        elif is_synthetic_cache_pano(meta):
            # 纯缓存落盘的伪彩预览图仅供小地图 UI 实时展示，绝不当作真实拼接底图做视觉配准。
            pano = pano_opt
            is_cache_only = True
            runtime.log(f"[缓存地图模式] 岛屿「{cid}」底图为纯缓存合成预览图，已启用零全景相位锁。")
        else:
            pano = pano_opt
        if prefer_navmesh:
            nav_graph = _try_load_navmesh_graph(meta, active_uid=active_uid, island_id=cid)

    return _LoadedIslandCache(
        cid=cid,
        pano=pano,
        grid=grid,
        meta=meta,
        nav_graph=nav_graph,
        obj=obj,
        overrides=overrides,
        cal=cal,
        is_cache_only=is_cache_only,
    )


def _resolve_target_and_map(
    runtime: Any,
    store: IslandCacheStore,
    runtime_base: Path,
    *,
    island_id: str,
    target_x: float | None,
    target_y: float | None,
    target_world_xz: tuple[float, float] | None,
    target_cell: tuple[float, float] | None,
    game_cache_root: Path | str | None,
    account_uid: str,
    use_game_cache: bool,
    prefer_navmesh: bool,
) -> _PreparedMapArtifacts | MinimapGotoResult:
    """解析目标坐标来源（像素 / 世界米制 / 网格）并复用统一多账号校验逻辑加载地图。"""
    nav_cmd = read_minimap_nav_target(runtime_base)
    active_seq = int(nav_cmd["seq"]) if nav_cmd is not None else 0

    raw_px_target: tuple[float, float] | None = None
    if target_x is not None and target_y is not None:
        raw_px_target = (float(target_x), float(target_y))
        cid = str(island_id or (nav_cmd["island_id"] if nav_cmd else "") or "").strip()
    elif target_world_xz is not None or target_cell is not None:
        cid = str(island_id or (nav_cmd["island_id"] if nav_cmd else "") or "").strip()
    elif nav_cmd is not None:
        raw_px_target = (float(nav_cmd["x"]), float(nav_cmd["y"]))
        cid = str(island_id or nav_cmd["island_id"] or "").strip()
    else:
        runtime.log("定点寻路中止：尚未在小地图上点击目标点（也未指定 target_x/target_y、target_world_xz 或 target_cell 参数）。")
        return MinimapGotoResult(False, reason="no_target")

    loaded = _load_verified_island_cache(
        runtime,
        store,
        island_id=cid,
        game_cache_root=game_cache_root,
        account_uid=account_uid,
        use_game_cache=use_game_cache,
        prefer_navmesh=prefer_navmesh,
        task_label="定点寻路",
    )
    if isinstance(loaded, _CacheLoadFailure):
        return MinimapGotoResult(False, island_id=loaded.island_id, reason=loaded.reason)

    cid = loaded.cid
    pano = loaded.pano
    grid = loaded.grid
    meta = loaded.meta
    nav_graph = loaded.nav_graph
    obj = loaded.obj
    overrides = loaded.overrides
    cal = loaded.cal
    is_cache_only = loaded.is_cache_only

    if grid.terrain is None:
        attach_terrain_from_meta(runtime, grid, meta)

    wg = WorldGrid.from_meta(meta.get("world_grid"))
    eff_wg = wg if wg is not None else WorldGrid(width=max(1, int(grid.shape[1])), height=max(1, int(grid.shape[0])))
    world_cell_px = resolve_world_cell_px(
        meta,
        world_grid=eff_wg,
        grid=grid,
        pano_size=(int(pano.shape[1]), int(pano.shape[0])),
        calibration=cal,
    )
    if raw_px_target is not None:
        tx, ty = raw_px_target
    elif target_world_xz is not None:
        tu, tv = eff_wg.continuous_world_position(float(target_world_xz[0]), float(target_world_xz[1]))
        tx, ty = tu * float(world_cell_px), tv * float(world_cell_px)
    elif target_cell is not None:
        tx, ty = (float(target_cell[0]) + 0.5) * float(world_cell_px), (float(target_cell[1]) + 0.5) * float(world_cell_px)
    else:
        return MinimapGotoResult(False, island_id=cid, reason="no_target")

    return _PreparedMapArtifacts(
        cid=cid,
        planet_name=str(meta.get("planet_name") or cid),
        pano=pano,
        grid=grid,
        meta=meta,
        nav_graph=nav_graph,
        wg=wg,
        eff_wg=eff_wg,
        is_cache_only=is_cache_only,
        active_trees=[t for t in (obj.trees if obj is not None else ()) if not t.removed],
        ov_rev=int(overrides.get("revision", 0) or 0),
        cal=cal,
        tx=tx,
        ty=ty,
        active_seq=active_seq,
    )


def _reset_anchor_accumulators(st: _GotoLegState, x: float, y: float) -> None:
    st.anchor_ref_xy = (float(x), float(y))
    st.anchor_walk_sec = 0.0
    st.anchor_sprint_sec = 0.0
    st.anchor_arc_m = 0.0
    st.anchor_cmd_fwd_m = 0.0
    st.anchor_cmd_right_m = 0.0
    st.anchor_wall_hits = 0
    st.anchor_had_jump = False
    st.open_loop_dist_m = 0.0
    st.open_loop_unc_cells = 0.0


def _normalize_grid_path_jump_semantics(
    path: WeightedPath,
    grid: WeightedTraversableGrid,
) -> WeightedPath:
    """将 2.5D 栅格 A* 的起跳点 `jump=True` 语义统一转换为与 3D NavMesh/执行器一致的「落地点标 jump=True」。"""
    wps = path.waypoints
    if not path.reachable or len(wps) < 2:
        return path
    jumps = grid.terrain.jumps.edges if (grid.terrain is not None and grid.terrain.jumps is not None) else None
    gw = int(grid.shape[1])
    gh = int(grid.shape[0])
    cells = [grid.world_to_cell(w.x, w.y) for w in wps]
    landing_flags = [False] * len(wps)
    if jumps is not None:
        for i in range(len(wps) - 1):
            ax, ay = cells[i]
            bx, by = cells[i + 1]
            if (ay * gw + ax, by * gw + bx) in jumps:
                landing_flags[i + 1] = True
            elif 0 <= ay < gh and 0 <= ax < gw and int(grid.jump_mask[ay, ax]) > 0:
                landing_flags[i + 1] = True
    else:
        has_mask_hit = any(
            0 <= cy < gh and 0 <= cx < gw and int(grid.jump_mask[cy, cx]) > 0
            for cx, cy in cells
        )
        if not has_mask_hit:
            # 无 terrain.jumps 且无 jump_mask 命中时（例如单测构造的已归一落点路径），原样保留。
            return path
        for i in range(len(wps) - 1):
            ax, ay = cells[i]
            if 0 <= ay < gh and 0 <= ax < gw and int(grid.jump_mask[ay, ax]) > 0:
                landing_flags[i + 1] = True
    normalized = tuple(
        WeightedWaypoint(x=w.x, y=w.y, jump=landing_flags[idx], cost=w.cost)
        for idx, w in enumerate(wps)
    )
    return WeightedPath(waypoints=normalized, total_cost=path.total_cost, reachable=path.reachable)


def _plan_goto_route(
    ctx: _GotoSession,
    st: _GotoLegState,
    goal_x: float,
    goal_y: float,
    tag: str = "路线规划",
) -> tuple[WeightedPath, tuple[float, float]]:
    """优先使用 3D NVDB 多边形对偶图（含动态空气墙与连通域防跨河保护），缺失时回退 2.5D 加权 A*。"""
    gx_clamped = max(0.0, min(float(ctx.pw - 1), float(goal_x)))
    gy_clamped = max(0.0, min(float(ctx.ph - 1), float(goal_y)))
    path: WeightedPath | None = None
    planner_tag = "2.5D栅格A*"
    if ctx.prefer_navmesh and ctx.nav_graph is not None:
        sx_u, sy_v = ctx.coord_mapper.pano_to_cell(ctx.pose.x, ctx.pose.y)
        gx_u, gy_v = ctx.coord_mapper.pano_to_cell(gx_clamped, gy_clamped)
        swx, swz = ctx.coord_mapper.cell_to_world_xy(sx_u, sy_v)
        gwx, gwz = ctx.coord_mapper.cell_to_world_xy(gx_u, gy_v)
        nm_path = plan_navmesh_path(
            ctx.nav_graph,
            (swx, swz),
            (gwx, gwz),
            start_y_hint=ctx.pose.z,
            blocked_edges=st.blocked_poly_edges,
            blocked_barriers=st.air_wall_tracker.barriers,
            max_snap_m=8.0,
        )
        if nm_path.reachable and nm_path.waypoints:
            path = nm_path.to_weighted_path(ctx.coord_mapper)
            planner_tag = "3D多边形SSFA"
        elif nm_path.start_snapped_m <= 2.5 and nm_path.goal_snapped_m <= 0.6:
            path = WeightedPath(waypoints=(), total_cost=float("inf"), reachable=False)
            planner_tag = "3D多边形SSFA"
    if path is None:
        effective_grid = st.air_wall_tracker.stamp_onto_grid(ctx.grid, ctx.eff_wg)
        path = weighted_astar_plan(
            effective_grid,
            (ctx.pose.x, ctx.pose.y),
            (gx_clamped, gy_clamped),
            blocked_edges=st.blocked_edges,
            simplify=True,
            snap_radius=14,
        )
        path = _normalize_grid_path_jump_semantics(path, effective_grid)
    snapped = (path.waypoints[-1].x, path.waypoints[-1].y) if path.waypoints else (gx_clamped, gy_clamped)
    if not path.reachable or not path.waypoints:
        ctx.runtime.log(
            f"[{tag}] 无法规划路径：起点 ({ctx.pose.x:.0f},{ctx.pose.y:.0f}) [{_cell_desc(ctx.grid, ctx.wg, ctx.pose.x, ctx.pose.y)}] "
            f"→ 目标 ({gx_clamped:.0f},{gy_clamped:.0f}) [{_cell_desc(ctx.grid, ctx.wg, gx_clamped, gy_clamped)}] 不可达（目标在深海/障碍内或高差超限）。"
        )
        ctx.pub.publish(
            active=True, task_name="minimap_goto", phase="unreachable",
            status_text=f"目标不可达 ({gx_clamped:.0f}, {gy_clamped:.0f})",
            island_id=ctx.cid, planet_name=ctx.planet_name, pano_w=ctx.pw, pano_h=ctx.ph, tile_px=float(ctx.res_px),
            pose=ctx.pose.snapshot(), current_path=(), target_xy=(gx_clamped, gy_clamped),
            trees=ctx.active_trees, overrides_revision=ctx.ov_rev, force=True,
        )
        return path, snapped

    dist_m = _path_length_meters(path, ctx.px_per_m)
    jump_n = sum(1 for w in path.waypoints if w.jump)
    eta_s = dist_m / 3.4 + jump_n * 0.65
    ctx.runtime.log(
        f"[{tag}] ({planner_tag}) {ctx.planet_name} | 起点 px=({ctx.pose.x:.0f},{ctx.pose.y:.0f}) [{_cell_desc(ctx.grid, ctx.wg, ctx.pose.x, ctx.pose.y)}] "
        f"→ 终点 px=({snapped[0]:.0f},{snapped[1]:.0f}) [{_cell_desc(ctx.grid, ctx.wg, snapped[0], snapped[1])}]："
        f"共 {len(path.waypoints)} 个路点、全长 {dist_m:.1f} m、代价 {path.total_cost:.1f}、跳跃点 {jump_n} 处，预计 {eta_s:.1f}s"
    )
    ctx.runtime.log(f"[路线明细] {_format_waypoints_detail(path.waypoints, ctx.grid, ctx.wg)}")
    ctx.pub.publish(
        active=True, task_name="minimap_goto", phase="navigating",
        status_text=f"前往 ({snapped[0]:.0f},{snapped[1]:.0f}) · 剩余 {dist_m:.1f}m ({jump_n}跳)",
        island_id=ctx.cid, planet_name=ctx.planet_name, pano_w=ctx.pw, pano_h=ctx.ph, tile_px=float(ctx.res_px),
        pose=ctx.pose.snapshot(), current_path=path.waypoints, target_xy=snapped,
        trees=ctx.active_trees, overrides_revision=ctx.ov_rev, force=True,
    )
    return path, snapped


def _apply_retarget(
    ctx: _GotoSession,
    st: _GotoLegState,
    latest: dict[str, Any],
    now: float,
) -> None:
    """应用小地图实时改点并重置单段状态。"""
    st.active_seq = int(latest["seq"])
    st.tx, st.ty = float(latest["x"]), float(latest["y"])
    st.air_wall_tracker.reset_leg()
    ctx.driver.move(0.0, 0.0)
    st.cur_path, st.goal_xy = _plan_goto_route(ctx, st, st.tx, st.ty, "路线重规划")
    st.wp_idx = 1 if len(st.cur_path.waypoints) >= 2 else 0
    st.leg_start_t = now
    st.final_refined_leg = False
    st.final_reprobe_failures = 0
    st.exhausted_replan_count = 0
    st.barrier_replan_count = 0
    st.last_chord_motion_verified = True
    st.has_unverified_chord_motion = False
    st.static_no_progress_replans = 0
    st.last_stalled_anchor_xy = None
    st.last_final_rem_m = None
    st.final_no_progress_count = 0
    _reset_anchor_accumulators(st, ctx.pose.x, ctx.pose.y)
    st.moving_continuously = False
    st.standby_until = (now + max(2.0, float(ctx.standby_sec))) if not st.cur_path.reachable else None
    st.stall_det.reset(frame=st.prev_frame, now=now, reset_ticks=True)
    st.lk_monitor.reset(now_s=now, turn_loss_s=0.12)
    st.lk_blocked_streak = 0
    st.prev_8way_sector = None


def _sample_cell_height_hint(grid: WeightedTraversableGrid, cell: tuple[int, int]) -> float | None:
    if grid.terrain is None:
        return None
    gh, gw = grid.terrain.height.shape
    cx, cy = int(cell[0]), int(cell[1])
    if 0 <= cy < gh and 0 <= cx < gw:
        hv = float(grid.terrain.height[cy, cx])
        if math.isfinite(hv):
            return hv
    return None


def _record_blocked_edge(
    ctx: _GotoSession,
    st: _GotoLegState,
    u_px: tuple[float, float],
    v_px: tuple[float, float],
    *,
    require_repeat: bool,
    contact_px: tuple[float, float] | None = None,
    preserve_full_edge: bool = False,
) -> tuple[tuple[int, int], tuple[int, int], bool]:
    """将连续受阻或不可跳的边同步封入 2.5D 栅格边集与 3D NavMesh 多边形边集。"""
    u_cell = ctx.grid.world_to_cell(u_px[0], u_px[1])
    v_cell = ctx.grid.world_to_cell(v_px[0], v_px[1])
    if u_cell == v_cell:
        return (u_cell, v_cell, False)
    is_multi_hop = max(abs(v_cell[0] - u_cell[0]), abs(v_cell[1] - u_cell[1])) > 1
    gw_grid = ctx.grid.shape[1]
    jumps_tbl = ctx.grid.terrain.jumps if ctx.grid.terrain is not None else None
    is_terrain_jump_edge = bool(
        jumps_tbl is not None
        and (u_cell[1] * gw_grid + u_cell[0], v_cell[1] * gw_grid + v_cell[0]) in jumps_tbl.edges
    )
    eff_u_px, eff_v_px = u_px, v_px
    eff_u_cell, eff_v_cell = u_cell, v_cell
    shorten_to_1hop = is_multi_hop and (not preserve_full_edge) and (not is_terrain_jump_edge)
    if shorten_to_1hop:
        # 抽稀后的多格平地直弦不能以首尾远距格对写入 1-hop A* 封边集：改为封禁当前接触位置沿前进方向的紧邻 1-hop 边；
        # 真实地形跳边（默认 16px 世界格 / 6px 导航格下可跨 2–3 导航格）必须完整保留 (u_cell, v_cell)。
        base_px = contact_px if contact_px is not None else (float(ctx.pose.x), float(ctx.pose.y))
        base_cell = ctx.grid.world_to_cell(base_px[0], base_px[1])
        dx = float(v_px[0]) - float(base_px[0])
        dy = float(v_px[1]) - float(base_px[1])
        if math.hypot(dx, dy) < 1e-3:
            dx = float(v_px[0]) - float(u_px[0])
            dy = float(v_px[1]) - float(u_px[1])
        norm = max(1e-6, math.hypot(dx, dy))
        ux, uy = dx / norm, dy / norm
        step_x = 1 if ux > 0.35 else (-1 if ux < -0.35 else 0)
        step_y = 1 if uy > 0.35 else (-1 if uy < -0.35 else 0)
        if step_x == 0 and step_y == 0:
            step_x = 1 if dx >= 0 else -1
        gh, gw = ctx.grid.shape
        adj_cell = (
            max(0, min(gw - 1, base_cell[0] + step_x)),
            max(0, min(gh - 1, base_cell[1] + step_y)),
        )
        if adj_cell != base_cell:
            eff_u_cell, eff_v_cell = base_cell, adj_cell
            eff_u_px = base_px
            eff_v_px = ctx.grid.cell_to_world(adj_cell[0], adj_cell[1])
    edge_key = (eff_u_cell, eff_v_cell)
    if require_repeat:
        st.edge_fail_counts[edge_key] = st.edge_fail_counts.get(edge_key, 0) + 1
        if st.edge_fail_counts[edge_key] < 2:
            return (eff_u_cell, eff_v_cell, False)
    st.blocked_edges.add(edge_key)
    if ctx.nav_graph is not None:
        pu = ctx.coord_mapper.cell_to_world_xy(*ctx.coord_mapper.pano_to_cell(eff_u_px[0], eff_u_px[1]))
        u_z_hint = _sample_cell_height_hint(ctx.grid, eff_u_cell)
        if u_z_hint is None:
            u_z_hint = ctx.pose.z
        loc_u = ctx.nav_graph.locate_point(pu[0], pu[1], y_hint=u_z_hint, max_snap_m=2.0)
        if loc_u is not None:
            v_z_hint = _sample_cell_height_hint(ctx.grid, eff_v_cell)
            pv = ctx.coord_mapper.cell_to_world_xy(*ctx.coord_mapper.pano_to_cell(eff_v_px[0], eff_v_px[1]))
            loc_v = ctx.nav_graph.locate_point(pv[0], pv[1], y_hint=v_z_hint, max_snap_m=2.0)
            if shorten_to_1hop and (loc_v is None or loc_v[0] == loc_u[0]):
                seg_dx = float(v_px[0]) - float(eff_u_px[0])
                seg_dy = float(v_px[1]) - float(eff_u_px[1])
                seg_len = max(1e-6, math.hypot(seg_dx, seg_dy))
                for mult in (1.5, 2.5, 3.5):
                    probe_d = min(seg_len, mult * float(ctx.res_px))
                    p_px = (eff_u_px[0] + seg_dx * (probe_d / seg_len), eff_u_px[1] + seg_dy * (probe_d / seg_len))
                    p_cell = ctx.grid.world_to_cell(p_px[0], p_px[1])
                    p_w = ctx.coord_mapper.cell_to_world_xy(*ctx.coord_mapper.pano_to_cell(p_px[0], p_px[1]))
                    cand_v = ctx.nav_graph.locate_point(
                        p_w[0], p_w[1], y_hint=_sample_cell_height_hint(ctx.grid, p_cell), max_snap_m=2.0
                    )
                    if cand_v is not None and cand_v[0] != loc_u[0]:
                        loc_v = cand_v
                        break
            if loc_v is not None and loc_u[0] != loc_v[0]:
                st.blocked_poly_edges.add((loc_u[0], loc_v[0]))
    return (eff_u_cell, eff_v_cell, True)


def _assess_and_probe_air_wall(
    ctx: _GotoSession,
    st: _GotoLegState,
    *,
    pos_px: tuple[float, float],
    blocked_bearing_deg: float,
    hold_duration_s: float,
    actual_disp_m: float,
    last_fr: Frame | None,
) -> _AirWallProbeResult:
    """结合缓存平地排他、跳跃键可见性与有界侧向探墙，区分点状障碍与线性空气墙，并同步探墙后位姿与改点。"""
    prompt_seen_here = last_fr is not None and has_jump_prompt(
        last_fr,
        vertical_scale=getattr(ctx.runtime, "capture_vertical_scale", 1.0),
        horizontal_scale=getattr(ctx.runtime, "capture_horizontal_scale", 1.0),
    )
    ahead_walk, ahead_dh, ahead_tc = _sample_ahead_cache_terrain(
        ctx.grid,
        pos_px[0],
        pos_px[1],
        bearing_deg=blocked_bearing_deg,
        px_per_m=ctx.px_per_m,
        cur_z=ctx.pose.z,
    )
    pos_wx, pos_wz = ctx.coord_mapper.cell_to_world_xy(*ctx.coord_mapper.pano_to_cell(pos_px[0], pos_px[1]))
    rad_b = math.radians(blocked_bearing_deg)
    dir_xz = (math.sin(rad_b), math.cos(rad_b))
    assessment = st.air_wall_tracker.assess_stall(
        pos_xz=(pos_wx, pos_wz),
        desired_dir_xz=dir_xz,
        hold_duration_s=hold_duration_s,
        actual_forward_disp_m=actual_disp_m,
        jump_prompt_visible=prompt_seen_here,
        ahead_walkable=ahead_walk,
        ahead_height_delta_m=ahead_dh,
        ahead_coverage=1.0 if ahead_walk else 0.0,
        ahead_terrain_code=ahead_tc,
    )
    probe_moved = False
    needs_relocate = False
    if (
        assessment.kind == BarrierKind.SUSPECTED_AIR_WALL
        and ctx.fixed_camera
        and assessment.suggested_probe_bearings_deg
        and not ctx.runtime.stopped
    ):
        probe_brg = assessment.suggested_probe_bearings_deg[0]
        probe_v = max(2.2, float(ctx.pose.config.v_walk_px_s) / max(1.0, ctx.px_per_m))
        lat_rel = _angle_diff_deg(ctx.pose.yaw_deg, probe_brg)
        pre_lat_fr = ctx.runtime.capture() if callable(getattr(ctx.runtime, "capture", None)) else st.prev_frame
        lat_out = _execute_modulated_chord(
            ctx.runtime,
            ctx.driver,
            rel_yaw_deg=lat_rel,
            distance_m=0.85,
            speed_mps=probe_v,
            turn_angle_deg=abs(lat_rel),
            continuous=False,
            release_on_finish=True,
            lk_monitor=st.lk_monitor,
            stall_det=st.stall_det,
            runtime_base=ctx.runtime_base,
            active_seq=st.active_seq,
            cid=ctx.cid,
            watch_jump_prompt=True,
            clock_fn=ctx.clock_fn,
            initial_frame=pre_lat_fr,
        )
        if lat_out.last_frame is not None:
            st.prev_frame = lat_out.last_frame
        lat_blocked = bool(lat_out.stalled or lat_out.static_scene_detected)
        lat_moved_m = 0.0 if lat_blocked else lat_out.executed_m
        lat_verified_moved = bool(lat_out.motion_verified and lat_moved_m > 1e-4)
        if lat_verified_moved:
            probe_moved = True
            lat_rel_rad = math.radians(lat_rel)
            pose_v = max(1.0, float(ctx.pose.config.v_walk_px_s) / max(1.0, ctx.px_per_m))
            ctx.pose.predict_motion(
                lat_moved_m / pose_v,
                move_forward=math.cos(lat_rel_rad),
                move_right=math.sin(lat_rel_rad),
                sprinting=False,
                dx_mouse=0.0,
            )
            ctx.pose.lock_camera(True)
            st.last_body_yaw_deg = probe_brg
        elif lat_moved_m > 1e-4:
            # 缺乏运动实证时绝不伪造横移坐标喂给空气墙分类，也不压制原地停滞熔断，仅请求事后 M 图重锚。
            needs_relocate = True
        if lat_out.stopped or ctx.runtime.stopped:
            return _AirWallProbeResult(assessment=assessment, stopped=True, probe_moved=probe_moved, needs_relocate=needs_relocate)
        if lat_out.retarget_cmd is not None:
            return _AirWallProbeResult(
                assessment=assessment,
                retarget_cmd=lat_out.retarget_cmd,
                probe_moved=probe_moved,
                needs_relocate=needs_relocate,
            )
        lat_rad = math.radians(probe_brg)
        lat_wx = pos_wx + math.sin(lat_rad) * lat_moved_m
        lat_wz = pos_wz + math.cos(lat_rad) * lat_moved_m
        if not ctx.runtime.stopped and not lat_out.prompt_seen and lat_verified_moved and lat_moved_m >= 0.45:
            push_rel = _angle_diff_deg(ctx.pose.yaw_deg, blocked_bearing_deg)
            pre_push_fr = lat_out.last_frame if lat_out.last_frame is not None else (
                ctx.runtime.capture() if callable(getattr(ctx.runtime, "capture", None)) else st.prev_frame
            )
            push_out = _execute_modulated_chord(
                ctx.runtime,
                ctx.driver,
                rel_yaw_deg=push_rel,
                distance_m=0.60,
                speed_mps=probe_v,
                turn_angle_deg=abs(_angle_diff_deg(probe_brg, blocked_bearing_deg)),
                continuous=False,
                release_on_finish=True,
                lk_monitor=st.lk_monitor,
                stall_det=st.stall_det,
                runtime_base=ctx.runtime_base,
                active_seq=st.active_seq,
                cid=ctx.cid,
                watch_jump_prompt=True,
                clock_fn=ctx.clock_fn,
                initial_frame=pre_push_fr,
            )
            if push_out.last_frame is not None:
                st.prev_frame = push_out.last_frame
            push_blocked = bool(push_out.stalled or push_out.static_scene_detected)
            push_moved_m = 0.0 if push_blocked else push_out.executed_m
            push_verified_moved = bool(push_out.motion_verified and push_moved_m > 1e-4)
            if push_verified_moved:
                probe_moved = True
                push_rel_rad = math.radians(push_rel)
                pose_v = max(1.0, float(ctx.pose.config.v_walk_px_s) / max(1.0, ctx.px_per_m))
                ctx.pose.predict_motion(
                    push_moved_m / pose_v,
                    move_forward=math.cos(push_rel_rad),
                    move_right=math.sin(push_rel_rad),
                    sprinting=False,
                    dx_mouse=0.0,
                )
                ctx.pose.lock_camera(True)
                st.last_body_yaw_deg = blocked_bearing_deg
            elif push_moved_m > 1e-4:
                needs_relocate = True
            if push_out.stopped or ctx.runtime.stopped:
                return _AirWallProbeResult(
                    assessment=assessment, stopped=True, probe_moved=probe_moved, needs_relocate=needs_relocate
                )
            if push_out.retarget_cmd is not None:
                return _AirWallProbeResult(
                    assessment=assessment,
                    retarget_cmd=push_out.retarget_cmd,
                    probe_moved=probe_moved,
                    needs_relocate=needs_relocate,
                )
            if push_blocked or push_verified_moved or push_out.prompt_seen:
                push_wx = lat_wx + dir_xz[0] * (push_moved_m if push_verified_moved else 0.0)
                push_wz = lat_wz + dir_xz[1] * (push_moved_m if push_verified_moved else 0.0)
                assessment = st.air_wall_tracker.record_lateral_probe(
                    start_xz=(pos_wx, pos_wz),
                    after_lateral_xz=(lat_wx, lat_wz),
                    after_push_xz=(push_wx, push_wz),
                    blocked_dir_xz=dir_xz,
                    push_stalled=push_blocked,
                    jump_prompt_visible=bool(lat_out.prompt_seen or push_out.prompt_seen),
                )
                if assessment.kind == BarrierKind.CONFIRMED_AIR_WALL:
                    ctx.runtime.log(
                        f"[空气墙确证] 侧向横移 {lat_moved_m:.2f}m 后沿 {blocked_bearing_deg:.0f}° 仍同线受阻且未亮跳跃键，"
                        f"已写入线性禁行封边（命中={assessment.same_wall_hits}）。"
                    )
                elif assessment.kind == BarrierKind.POINT_OBSTACLE:
                    ctx.runtime.log("[点障识别] 侧向横移绕开障碍，保留局部窄封边继续重规划。")
    return _AirWallProbeResult(
        assessment=assessment,
        probe_moved=probe_moved,
        needs_relocate=needs_relocate,
    )


def _abort_on_air_wall(
    ctx: _GotoSession,
    st: _GotoLegState,
    aw_eval: AirWallAssessment,
    log_prefix: str = "[空气墙中止]",
) -> MinimapGotoResult | None:
    """确证目标位于空气墙后方不可达时立即发布不可达状态，单次调用返回中止结果、交互待命则停步待机。"""
    ctx.runtime.log(
        f"{log_prefix} 确证目标位于空气墙/未开放边界后方不可达（原因={aw_eval.reason}），立即停止撞墙。"
    )
    ctx.pub.publish(
        active=True, task_name="minimap_goto", phase="unreachable",
        status_text="目标位于空气墙/未开放边界后方不可达",
        island_id=ctx.cid, planet_name=ctx.planet_name, pano_w=ctx.pw, pano_h=ctx.ph, tile_px=float(ctx.res_px),
        pose=ctx.pose.snapshot(), current_path=(), target_xy=st.goal_xy,
        trees=ctx.active_trees, overrides_revision=ctx.ov_rev, force=True,
    )
    if float(ctx.standby_sec) <= 0.0:
        return MinimapGotoResult(
            False,
            island_id=ctx.cid,
            reached_targets=st.reached_count,
            final_xy=(ctx.pose.x, ctx.pose.y),
            reason="target_unreachable_air_wall",
        )
    st.cur_path = WeightedPath(waypoints=(), total_cost=float("inf"), reachable=False)
    st.standby_until = ctx.clock_fn() + max(2.0, float(ctx.standby_sec))
    return None


def _finalize_air_wall_probe_result(
    ctx: _GotoSession,
    st: _GotoLegState,
    probe_res: _AirWallProbeResult,
    *,
    pre_anchor_xy: tuple[float, float],
    preserve_camera_yaw: bool,
) -> tuple[bool, bool, MinimapGotoResult | None]:
    """统一收口侧向探墙结果：存在未验证位移时先重定位确认有效位姿，再应用实时改点或继续重规划。"""
    if probe_res.stopped or ctx.runtime.stopped:
        return (True, False, None)
    pending_retarget = probe_res.retarget_cmd
    effective_probe_moved = bool(probe_res.probe_moved)
    if probe_res.needs_relocate:
        anc_post = _locate_player_anchor(
            ctx.runtime, ctx.pano_cache, ctx.h_rect, session=ctx.session, self_name=ctx.self_name,
            planet_name=ctx.planet_name, predicted_xy=(ctx.pose.x, ctx.pose.y),
            coord_mapper=ctx.coord_mapper, cache_root=ctx.store.root, island_id=ctx.cid,
        )
        if ctx.runtime.stopped:
            return (True, effective_probe_moved, None)
        if anc_post is None:
            if pending_retarget is not None:
                st.active_seq = int(pending_retarget["seq"])
                st.tx, st.ty = float(pending_retarget["x"]), float(pending_retarget["y"])
                st.air_wall_tracker.reset_leg()
            ctx.runtime.log("[探墙纠偏] 侧向探墙存在未验证位移且事后 M 图重定位失败，拒绝沿用旧位姿重规划。")
            st.cur_path = WeightedPath(waypoints=(), total_cost=float("inf"), reachable=False)
            st.wp_idx = 0
            st.final_refined_leg = False
            st.last_tick_t = ctx.clock_fn()
            if float(ctx.standby_sec) <= 0.0:
                return (
                    True,
                    effective_probe_moved,
                    MinimapGotoResult(
                        False,
                        island_id=ctx.cid,
                        reached_targets=st.reached_count,
                        final_xy=(ctx.pose.x, ctx.pose.y),
                        reason="probe_relocate_failed",
                    ),
                )
            st.standby_until = ctx.clock_fn() + max(2.0, float(ctx.standby_sec))
            return (True, effective_probe_moved, None)
        post_disp_m = math.hypot(anc_post.x - pre_anchor_xy[0], anc_post.y - pre_anchor_xy[1]) / max(1.0, ctx.px_per_m)
        if post_disp_m > 0.25:
            effective_probe_moved = True
        _reset_anchor_accumulators(st, anc_post.x, anc_post.y)
        ctx.pose.apply_map_anchor(
            anc_post.x, anc_post.y, anc_post.yaw_deg,
            allow_online_cal=False, now_sec=ctx.clock_fn(),
            yaw_known=bool(anc_post.yaw_known), preserve_camera_yaw=preserve_camera_yaw,
        )
    if pending_retarget is not None:
        _apply_retarget(ctx, st, pending_retarget, ctx.clock_fn())
        return (True, effective_probe_moved, None)
    return (False, effective_probe_moved, None)


def _reprobe_and_update_anchor(
    ctx: _GotoSession,
    st: _GotoLegState,
    *,
    reason: str,
    stalled: bool,
    blocked_bearing_deg: float,
    hold_duration_s: float,
    stall_lk_fwd_m: float,
    last_fr: Frame | None,
    allow_online_cal: bool,
    save_cal_on_update: bool,
) -> MinimapGotoResult | None:
    """统一执行 M 图闭环重定位、RLS 步速自标定、双点视角自标定、空气墙探查与重规划。"""
    ctx.driver.release_all()
    st.moving_continuously = False
    ctx.pose.mark_reprobe_attempt(now_sec=ctx.clock_fn())

    anc = _locate_player_anchor(
        ctx.runtime, ctx.pano_cache, ctx.h_rect, session=ctx.session, self_name=ctx.self_name,
        planet_name=ctx.planet_name,
        predicted_xy=(None if stalled else (ctx.pose.x, ctx.pose.y)),
        coord_mapper=ctx.coord_mapper,
        cache_root=ctx.store.root, island_id=ctx.cid,
    )
    if anc is not None:
        actual_m = math.hypot(anc.x - st.anchor_ref_xy[0], anc.y - st.anchor_ref_xy[1]) / max(1.0, ctx.px_per_m)
        cmd_disp_m = math.hypot(st.anchor_cmd_fwd_m, st.anchor_cmd_right_m)
        straight_seg = (
            not stalled
            and st.anchor_sprint_sec <= 0.01
            and st.anchor_wall_hits == 0
            and st.anchor_arc_m >= 0.8
            and (cmd_disp_m / max(1e-6, st.anchor_arc_m)) >= 0.95
        )
        if straight_seg and st.anchor_walk_sec >= 0.45 and st.speed_est.update(actual_m, st.anchor_walk_sec):
            ctx.pose.config.v_walk_px_s = round(st.speed_est.speed_mps * ctx.px_per_m, 3)
        if (
            ctx.fixed_camera
            and not stalled
            and st.anchor_wall_hits == 0
            and actual_m >= 1.4
            and cmd_disp_m >= 1.4
            and 0.50 <= (actual_m / cmd_disp_m) <= 1.75
        ):
            brg_true = _bearing_deg(st.anchor_ref_xy[0], st.anchor_ref_xy[1], anc.x, anc.y)
            rel_cmd = math.degrees(math.atan2(st.anchor_cmd_right_m, st.anchor_cmd_fwd_m)) % 360.0
            cam_yaw_meas = (brg_true - rel_cmd) % 360.0
            dyaw = _angle_diff_deg(ctx.pose.yaw_deg, cam_yaw_meas)
            if (not st.yaw_vector_calibrated) or abs(dyaw) <= 25.0:
                blend = 1.0 if not st.yaw_vector_calibrated else 0.65
                old_yaw = ctx.pose.yaw_deg
                ctx.pose.yaw_deg = (old_yaw + dyaw * blend) % 360.0
                st.yaw_vector_calibrated = True
                ctx.runtime.log(
                    f"[视角自标定] 双点实测位移={actual_m:.2f}m（真方位={brg_true:.1f}°, 指令角={rel_cmd:.1f}°），"
                    f"修正锁定视角 {old_yaw:.1f}° → {ctx.pose.yaw_deg:.1f}°（Δ={dyaw:+.1f}°）"
                )
        pre_reset_arc_m = float(st.anchor_arc_m)
        _reset_anchor_accumulators(st, anc.x, anc.y)
        ctx.pose.apply_map_anchor(
            anc.x,
            anc.y,
            anc.yaw_deg,
            allow_online_cal=allow_online_cal,
            now_sec=ctx.clock_fn(),
            yaw_known=bool(anc.yaw_known),
            preserve_camera_yaw=ctx.fixed_camera,
        )
        if save_cal_on_update and ctx.pose.last_online_cal_updated:
            ctx.cal.update(ctx.pose.calibration_dict())
            try:
                ctx.store.save_calibration(ctx.cid, ctx.cal)
            except OSError:
                pass
        ctx.runtime.log(
            f"[闭环纠偏] 原因={reason}，M图重定位至 ({anc.x:.0f},{anc.y:.0f}) "
            f"[{_cell_desc(ctx.grid, ctx.wg, anc.x, anc.y)}]，航向={ctx.pose.yaw_deg:.1f}°"
        )
        aw_eval: AirWallAssessment | None = None
        if stalled:
            if (
                st.last_stalled_anchor_xy is not None
                and math.hypot(anc.x - st.last_stalled_anchor_xy[0], anc.y - st.last_stalled_anchor_xy[1])
                <= max(8.0, 0.20 * ctx.px_per_m)
            ):
                st.static_no_progress_replans += 1
            else:
                st.static_no_progress_replans = 0
            st.last_stalled_anchor_xy = (float(anc.x), float(anc.y))
            stall_disp_m = (
                float(stall_lk_fwd_m)
                if pre_reset_arc_m > 1.8
                else min(float(actual_m), float(stall_lk_fwd_m))
            )
            probe_res = _assess_and_probe_air_wall(
                ctx,
                st,
                pos_px=(float(anc.x), float(anc.y)),
                blocked_bearing_deg=blocked_bearing_deg,
                hold_duration_s=float(hold_duration_s),
                actual_disp_m=stall_disp_m,
                last_fr=last_fr,
            )
            handled_early, effective_probe_moved, probe_abort = _finalize_air_wall_probe_result(
                ctx,
                st,
                probe_res,
                pre_anchor_xy=(float(anc.x), float(anc.y)),
                preserve_camera_yaw=ctx.fixed_camera,
            )
            if handled_early:
                return probe_abort
            aw_eval = probe_res.assessment
            if st.static_no_progress_replans >= 3 and not effective_probe_moved:
                ctx.runtime.log("[闭环受阻] 连续多次重定位原地无有效推进，终止重复撞墙并标记不可达。")
                st.cur_path = WeightedPath(waypoints=(), total_cost=float("inf"), reachable=False)
                st.wp_idx = 0
                if float(ctx.standby_sec) <= 0.0:
                    return MinimapGotoResult(
                        False,
                        island_id=ctx.cid,
                        reached_targets=st.reached_count,
                        final_xy=(ctx.pose.x, ctx.pose.y),
                        reason="unreachable",
                    )
                st.standby_until = ctx.clock_fn() + max(2.0, float(ctx.standby_sec))
                return None
        st.cur_path, st.goal_xy = _plan_goto_route(ctx, st, st.tx, st.ty, "纠偏重规划")
        st.wp_idx = 1 if len(st.cur_path.waypoints) >= 2 else 0
        if aw_eval is not None and (
            aw_eval.should_abort_unreachable
            or (aw_eval.kind == BarrierKind.CONFIRMED_AIR_WALL and not st.cur_path.reachable)
        ):
            abort_res = _abort_on_air_wall(ctx, st, aw_eval)
            if abort_res is not None:
                return abort_res
        else:
            st.standby_until = (ctx.clock_fn() + max(2.0, float(ctx.standby_sec))) if not st.cur_path.reachable else None

    now_end = ctx.clock_fn()
    fresh_end_fr = ctx.runtime.capture()
    st.prev_frame = fresh_end_fr
    st.stall_det.reset(frame=fresh_end_fr, now=now_end, reset_ticks=True)
    st.lk_monitor.reset(now_s=now_end, turn_loss_s=0.12)
    st.lk_blocked_streak = 0
    if ctx.pose.z is not None:
        st.prev_elev_m = float(ctx.pose.z)
    st.last_tick_t = now_end
    return None


def _pano_segment_hits_dynamic_barriers(
    ctx: _GotoSession,
    st: _GotoLegState,
    p0_px: tuple[float, float],
    p1_px: tuple[float, float],
    *,
    margin_m: float = 0.08,
) -> bool:
    """检查底图像素线段 `p0_px -> p1_px` 在世界米制平面上是否穿越任意活跃动态空气墙切片。"""
    barriers = st.air_wall_tracker.barriers
    if not barriers:
        return False
    u0, v0 = ctx.coord_mapper.pano_to_cell(float(p0_px[0]), float(p0_px[1]))
    u1, v1 = ctx.coord_mapper.pano_to_cell(float(p1_px[0]), float(p1_px[1]))
    a_xz = ctx.coord_mapper.cell_to_world_xy(u0, v0)
    b_xz = ctx.coord_mapper.cell_to_world_xy(u1, v1)
    return any(bar.intersects_segment(a_xz, b_xz, margin_m=margin_m) for bar in barriers)


def _advance_safe_waypoints(
    ctx: _GotoSession,
    st: _GotoLegState,
    *,
    tol_px: float,
    ref_xy: tuple[float, float] | None = None,
) -> bool:
    """统一执行邻近路点消费：保护跳跃点并校验当前位置直连下一路点不穿越动态空气墙。

    返回 `True` 表示因动态空气墙阻挡而保留了当前拐点。
    """
    wps = st.cur_path.waypoints
    rx, ry = (ctx.pose.x, ctx.pose.y) if ref_xy is None else (float(ref_xy[0]), float(ref_xy[1]))
    while st.wp_idx < len(wps) - 1 and math.hypot(wps[st.wp_idx].x - rx, wps[st.wp_idx].y - ry) <= tol_px:
        if bool(wps[st.wp_idx].jump) or (st.wp_idx + 1 < len(wps) and bool(wps[st.wp_idx + 1].jump)):
            return False
        nxt_wp = wps[st.wp_idx + 1]
        if _pano_segment_hits_dynamic_barriers(ctx, st, (ctx.pose.x, ctx.pose.y), (nxt_wp.x, nxt_wp.y)):
            return True
        st.wp_idx += 1
        st.prev_8way_sector = None
    return False


def _run_precision_final_approach(
    ctx: _GotoSession,
    st: _GotoLegState,
    *,
    goal_tol_px: float,
) -> tuple[_FinalApproachOutcome, MinimapGotoResult | None]:
    """执行终点 M 图闭环微调精近，严格消费运动执行结果并杜绝受阻/停止/改点/定位失败/穿墙时误报抵达。"""
    st.final_refined_leg = True
    v_mps_fin = max(2.45, float(ctx.pose.config.v_walk_px_s) / max(1.0, ctx.px_per_m))
    prev_step_hold = 0.0
    prev_step_start_xy: tuple[float, float] | None = None
    prev_rem_m: float | None = None
    second_open_thresh_m = 2.20 if ctx.resolved_density == MapCheckpointDensity.LOW else 1.25
    arrival_accept_m = max(0.35, float(goal_tol_px) / max(1.0, ctx.px_per_m))
    had_valid_anchor = False

    for refine_iter in range(2):
        if ctx.runtime.stopped:
            return (_FinalApproachOutcome(status="stopped"), None)
        anc_fin = _locate_player_anchor(
            ctx.runtime, ctx.pano_cache, ctx.h_rect, session=ctx.session, self_name=ctx.self_name,
            planet_name=ctx.planet_name, predicted_xy=(ctx.pose.x, ctx.pose.y),
            coord_mapper=ctx.coord_mapper, cache_root=ctx.store.root, island_id=ctx.cid,
        )
        if ctx.runtime.stopped:
            return (_FinalApproachOutcome(status="stopped"), None)
        if anc_fin is None:
            dist_now = math.hypot(st.goal_xy[0] - ctx.pose.x, st.goal_xy[1] - ctx.pose.y)
            if refine_iter == 0 and not ctx.runtime.stopped:
                ctx.runtime.log(
                    f"[末段精近] 第 1 次 M 图定位失败（当前估计距目标 {dist_now / max(1.0, ctx.px_per_m):.2f} m），重试定位。"
                )
                continue
            st.final_reprobe_failures += 1
            if dist_now > float(goal_tol_px) and st.final_reprobe_failures <= 1:
                ctx.runtime.log(
                    f"[末段精近] M 图连续定位失败且估计距目标仍余 {dist_now / max(1.0, ctx.px_per_m):.2f} m，"
                    "转入重规划而非误报抵达。"
                )
                st.cur_path, st.goal_xy = _plan_goto_route(ctx, st, st.tx, st.ty, "末段定位失败重规划")
                st.wp_idx = 1 if len(st.cur_path.waypoints) >= 2 else 0
                st.last_tick_t = ctx.clock_fn()
                st.lk_monitor.reset(now_s=st.last_tick_t, turn_loss_s=0.12)
                if not st.cur_path.reachable or not st.cur_path.waypoints:
                    return (_FinalApproachOutcome(status="unreachable", dist_goal_px=dist_now), None)
                st.final_refined_leg = False
                return (_FinalApproachOutcome(status="replanned", dist_goal_px=dist_now), None)
            ctx.runtime.log(
                f"[末段精近] M 图定位失败，无法确认抵达目标（当前估计误差={dist_now / max(1.0, ctx.px_per_m):.2f} m）。"
            )
            return (_FinalApproachOutcome(status="unconfirmed", dist_goal_px=dist_now), None)
        had_valid_anchor = True

        if refine_iter == 0 and st.anchor_walk_sec >= 0.45:
            actual_m = math.hypot(anc_fin.x - st.anchor_ref_xy[0], anc_fin.y - st.anchor_ref_xy[1]) / max(1.0, ctx.px_per_m)
            cmd_m_fin = math.hypot(st.anchor_cmd_fwd_m, st.anchor_cmd_right_m)
            straight_walk = (
                st.anchor_sprint_sec <= 0.01
                and st.anchor_wall_hits == 0
                and st.anchor_arc_m >= 0.8
                and (cmd_m_fin / max(1e-6, st.anchor_arc_m)) >= 0.95
            )
            if straight_walk and st.speed_est.update(actual_m, st.anchor_walk_sec):
                ctx.pose.config.v_walk_px_s = round(st.speed_est.speed_mps * ctx.px_per_m, 3)
                v_mps_fin = max(2.45, float(st.speed_est.speed_mps))
            if (
                ctx.fixed_camera
                and st.anchor_wall_hits == 0
                and actual_m >= 1.4
                and cmd_m_fin >= 1.4
                and 0.50 <= (actual_m / cmd_m_fin) <= 1.75
            ):
                brg_true_f = _bearing_deg(st.anchor_ref_xy[0], st.anchor_ref_xy[1], anc_fin.x, anc_fin.y)
                rel_cmd_f = math.degrees(math.atan2(st.anchor_cmd_right_m, st.anchor_cmd_fwd_m)) % 360.0
                dyaw_f = _angle_diff_deg(ctx.pose.yaw_deg, (brg_true_f - rel_cmd_f) % 360.0)
                straight_enough = (not st.anchor_had_jump) and ((cmd_m_fin / max(1e-6, st.anchor_arc_m)) >= 0.72)
                if (straight_enough or abs(dyaw_f) >= 8.0) and ((not st.yaw_vector_calibrated) or abs(dyaw_f) <= 25.0):
                    blend_f = 1.0 if not st.yaw_vector_calibrated else 0.60
                    old_yaw_f = ctx.pose.yaw_deg
                    ctx.pose.yaw_deg = (old_yaw_f + dyaw_f * blend_f) % 360.0
                    st.yaw_vector_calibrated = True
                    ctx.runtime.log(
                        f"[视角自标定] 末段双点实测位移={actual_m:.2f}m，修正锁定视角 "
                        f"{old_yaw_f:.1f}° → {ctx.pose.yaw_deg:.1f}°（Δ={dyaw_f:+.1f}°）"
                    )
        elif refine_iter == 1 and prev_step_start_xy is not None and prev_step_hold >= 0.18:
            step1_m = math.hypot(anc_fin.x - prev_step_start_xy[0], anc_fin.y - prev_step_start_xy[1]) / max(1.0, ctx.px_per_m)
            if step1_m >= 0.20:
                v_mps_fin = max(2.45, min(3.6, step1_m / max(0.08, prev_step_hold - 0.070)))

        _reset_anchor_accumulators(st, anc_fin.x, anc_fin.y)
        ctx.pose.apply_map_anchor(
            anc_fin.x, anc_fin.y, anc_fin.yaw_deg,
            allow_online_cal=False, now_sec=ctx.clock_fn(),
            yaw_known=bool(anc_fin.yaw_known), preserve_camera_yaw=ctx.fixed_camera,
        )
        cur_wx, cur_wz = ctx.coord_mapper.cell_to_world_xy(*ctx.coord_mapper.pano_to_cell(ctx.pose.x, ctx.pose.y))
        gol_wx, gol_wz = ctx.coord_mapper.cell_to_world_xy(*ctx.coord_mapper.pano_to_cell(st.goal_xy[0], st.goal_xy[1]))
        rem_m_fin = math.hypot(gol_wx - cur_wx, gol_wz - cur_wz)

        if refine_iter == 0:
            if st.last_final_rem_m is not None and rem_m_fin >= st.last_final_rem_m - 0.15 and rem_m_fin > arrival_accept_m:
                st.final_no_progress_count += 1
            else:
                st.final_no_progress_count = 0
            st.last_final_rem_m = rem_m_fin
            if st.final_no_progress_count >= 2:
                ctx.runtime.log(
                    f"[末段精近] 连续 {st.final_no_progress_count + 1} 轮实测残余无收敛（{rem_m_fin:.2f} m），拒绝循环重规划并判定不可达。"
                )
                return (_FinalApproachOutcome(status="unreachable", dist_goal_px=rem_m_fin * ctx.px_per_m), None)

        if rem_m_fin > 4.5:
            ctx.runtime.log(f"[末段精近] 实测距目标尚余 {rem_m_fin:.2f} m，自动重规划继续逼近。")
            st.cur_path, st.goal_xy = _plan_goto_route(ctx, st, st.tx, st.ty, "末段重规划")
            st.wp_idx = 1 if len(st.cur_path.waypoints) >= 2 else 0
            st.last_tick_t = ctx.clock_fn()
            st.lk_monitor.reset(now_s=st.last_tick_t, turn_loss_s=0.12)
            if not st.cur_path.reachable or not st.cur_path.waypoints:
                return (_FinalApproachOutcome(status="unreachable", dist_goal_px=rem_m_fin * ctx.px_per_m), None)
            st.final_refined_leg = False
            return (_FinalApproachOutcome(status="replanned", dist_goal_px=rem_m_fin * ctx.px_per_m), None)

        if rem_m_fin <= 0.16:
            return (_FinalApproachOutcome(status="arrived", dist_goal_px=rem_m_fin * ctx.px_per_m), None)
        if prev_rem_m is not None and rem_m_fin >= prev_rem_m * 0.85:
            if rem_m_fin <= arrival_accept_m:
                return (_FinalApproachOutcome(status="arrived", dist_goal_px=rem_m_fin * ctx.px_per_m), None)
            ctx.runtime.log(
                f"[末段精近] 二次实测未有效靠近目标（{prev_rem_m:.2f} m → {rem_m_fin:.2f} m），转入重规划。"
            )
            st.cur_path, st.goal_xy = _plan_goto_route(ctx, st, st.tx, st.ty, "末段未靠近重规划")
            st.wp_idx = 1 if len(st.cur_path.waypoints) >= 2 else 0
            if not st.cur_path.reachable or not st.cur_path.waypoints:
                return (_FinalApproachOutcome(status="unreachable", dist_goal_px=rem_m_fin * ctx.px_per_m), None)
            st.final_refined_leg = False
            return (_FinalApproachOutcome(status="replanned", dist_goal_px=rem_m_fin * ctx.px_per_m), None)

        if _pano_segment_hits_dynamic_barriers(ctx, st, (ctx.pose.x, ctx.pose.y), st.goal_xy):
            ctx.runtime.log(
                f"[末段精近] 当前位置直连目标（残余 {rem_m_fin:.2f} m）穿越动态空气墙，改由路径规划绕行。"
            )
            st.cur_path, st.goal_xy = _plan_goto_route(ctx, st, st.tx, st.ty, "末段防穿墙重规划")
            st.wp_idx = 1 if len(st.cur_path.waypoints) >= 2 else 0
            st.last_tick_t = ctx.clock_fn()
            st.lk_monitor.reset(now_s=st.last_tick_t, turn_loss_s=0.12)
            if not st.cur_path.reachable or not st.cur_path.waypoints:
                return (_FinalApproachOutcome(status="unreachable", dist_goal_px=rem_m_fin * ctx.px_per_m), None)
            st.final_refined_leg = False
            return (_FinalApproachOutcome(status="replanned", dist_goal_px=rem_m_fin * ctx.px_per_m), None)

        brg_rem = _bearing_deg(ctx.pose.x, ctx.pose.y, st.goal_xy[0], st.goal_xy[1])
        rel_rem = _angle_diff_deg(ctx.pose.yaw_deg, brg_rem)
        turn_rem = _angle_diff_deg(st.last_body_yaw_deg, brg_rem)
        mod_fin = ContinuousVectorModulator(rel_rem)
        hold_fin_s = DeadReckoningKinematics.compute_cn_chord_hold_s(
            rem_m_fin,
            speed_mps=v_mps_fin,
            modulator_speed_factor=mod_fin.effective_speed_factor,
            turn_angle_deg=turn_rem,
            continuous=False,
            min_hold_s=0.075,
        )
        ctx.runtime.log(
            f"[末段精近#{refine_iter + 1}] 实测残余 {rem_m_fin * 100.0:.1f} cm"
            f"（v={v_mps_fin:.3f} m/s，turn={turn_rem:+.0f}°，duty={mod_fin.duty:.2f}），"
            f"执行单段 CN-0.2 ΔΣ 精准微调 {hold_fin_s * 1000.0:.0f} ms。"
        )
        prev_step_start_xy = (float(ctx.pose.x), float(ctx.pose.y))
        prev_rem_m = rem_m_fin
        prev_step_hold = hold_fin_s
        pre_fin_frame = ctx.runtime.capture() if callable(getattr(ctx.runtime, "capture", None)) else None
        fin_out = _execute_modulated_chord(
            ctx.runtime,
            ctx.driver,
            rel_yaw_deg=rel_rem,
            distance_m=rem_m_fin,
            speed_mps=v_mps_fin,
            turn_angle_deg=turn_rem,
            continuous=False,
            release_on_finish=True,
            lk_monitor=st.lk_monitor,
            stall_det=st.stall_det,
            runtime_base=ctx.runtime_base,
            active_seq=st.active_seq,
            cid=ctx.cid,
            watch_jump_prompt=False,
            clock_fn=ctx.clock_fn,
            initial_frame=pre_fin_frame,
        )
        if fin_out.last_frame is not None:
            st.prev_frame = fin_out.last_frame
        if fin_out.stopped or ctx.runtime.stopped:
            return (_FinalApproachOutcome(status="stopped"), None)
        if fin_out.retarget_cmd is not None:
            return (_FinalApproachOutcome(status="retarget", retarget_cmd=fin_out.retarget_cmd), None)

        motion_confirmed = (
            bool(fin_out.motion_verified)
            and (not fin_out.static_scene_detected)
            and (not fin_out.stalled)
        )
        # 仅当存在真实移动证据或明确非静止受阻时，才按执行位移更新位姿估计；绝不把原地静止推算成抵达。
        if fin_out.executed_m > 1e-4 and not (fin_out.static_scene_detected and not fin_out.motion_verified):
            rel_fin_rad = math.radians(rel_rem)
            pose_walk_mps = max(1.0, float(ctx.pose.config.v_walk_px_s) / max(1.0, ctx.px_per_m))
            ctx.pose.predict_motion(
                fin_out.executed_m / pose_walk_mps,
                move_forward=math.cos(rel_fin_rad),
                move_right=math.sin(rel_fin_rad),
                sprinting=False,
                dx_mouse=0.0,
            )
            if ctx.fixed_camera:
                ctx.pose.lock_camera(True)
            st.last_body_yaw_deg = brg_rem
        ctx.runtime.sleep(0.10)

        if fin_out.stalled:
            abort_res = _reprobe_and_update_anchor(
                ctx,
                st,
                reason="final_approach_stalled",
                stalled=True,
                blocked_bearing_deg=brg_rem,
                hold_duration_s=float(fin_out.elapsed_s),
                stall_lk_fwd_m=fin_out.stall_forward_m,
                last_fr=(fin_out.last_frame if fin_out.last_frame is not None else st.prev_frame),
                allow_online_cal=False,
                save_cal_on_update=False,
            )
            if abort_res is not None:
                return (_FinalApproachOutcome(status="abort_air_wall"), abort_res)
            if not st.cur_path.reachable or not st.cur_path.waypoints:
                return (_FinalApproachOutcome(status="unreachable"), None)
            st.final_refined_leg = False
            return (_FinalApproachOutcome(status="replanned"), None)

        post_rem_px = math.hypot(st.goal_xy[0] - ctx.pose.x, st.goal_xy[1] - ctx.pose.y)
        post_rem_m = post_rem_px / max(1.0, ctx.px_per_m)
        executed_enough = (fin_out.executed_m + 0.16 >= rem_m_fin) and (post_rem_m <= arrival_accept_m)
        if motion_confirmed and executed_enough and rem_m_fin <= second_open_thresh_m:
            return (_FinalApproachOutcome(status="arrived", dist_goal_px=post_rem_px), None)
        if refine_iter == 1:
            if motion_confirmed and executed_enough:
                return (_FinalApproachOutcome(status="arrived", dist_goal_px=post_rem_px), None)
            # 缺乏真实运动证据时严禁仅凭计时推算宣告抵达：必须再做一次 M 图实测坐标核验。
            if not motion_confirmed:
                anc_verify = _locate_player_anchor(
                    ctx.runtime, ctx.pano_cache, ctx.h_rect, session=ctx.session, self_name=ctx.self_name,
                    planet_name=ctx.planet_name, predicted_xy=(ctx.pose.x, ctx.pose.y),
                    coord_mapper=ctx.coord_mapper, cache_root=ctx.store.root, island_id=ctx.cid,
                )
                if ctx.runtime.stopped:
                    return (_FinalApproachOutcome(status="stopped"), None)
                if anc_verify is None:
                    return (_FinalApproachOutcome(status="unconfirmed", dist_goal_px=post_rem_px), None)
                _reset_anchor_accumulators(st, anc_verify.x, anc_verify.y)
                ctx.pose.apply_map_anchor(
                    anc_verify.x, anc_verify.y, anc_verify.yaw_deg,
                    allow_online_cal=False, now_sec=ctx.clock_fn(),
                    yaw_known=bool(anc_verify.yaw_known), preserve_camera_yaw=ctx.fixed_camera,
                )
                v_wx, v_wz = ctx.coord_mapper.cell_to_world_xy(*ctx.coord_mapper.pano_to_cell(ctx.pose.x, ctx.pose.y))
                verify_rem_m = math.hypot(gol_wx - v_wx, gol_wz - v_wz)
                if verify_rem_m <= arrival_accept_m:
                    return (_FinalApproachOutcome(status="arrived", dist_goal_px=verify_rem_m * ctx.px_per_m), None)
                post_rem_px = verify_rem_m * ctx.px_per_m
                post_rem_m = verify_rem_m
            ctx.runtime.log(
                f"[末段精近] 实际推进 {fin_out.executed_m:.2f}/{rem_m_fin:.2f} m（motion_verified={motion_confirmed}），"
                f"仍距目标 {post_rem_m:.2f} m，转入重规划。"
            )
            st.cur_path, st.goal_xy = _plan_goto_route(ctx, st, st.tx, st.ty, "末段续近重规划")
            st.wp_idx = 1 if len(st.cur_path.waypoints) >= 2 else 0
            if not st.cur_path.reachable or not st.cur_path.waypoints:
                return (_FinalApproachOutcome(status="unreachable", dist_goal_px=post_rem_px), None)
            st.final_refined_leg = False
            return (_FinalApproachOutcome(status="replanned", dist_goal_px=post_rem_px), None)

    final_dist_px = math.hypot(st.goal_xy[0] - ctx.pose.x, st.goal_xy[1] - ctx.pose.y)
    if not had_valid_anchor:
        return (_FinalApproachOutcome(status="unconfirmed", dist_goal_px=final_dist_px), None)
    if (final_dist_px / max(1.0, ctx.px_per_m)) <= arrival_accept_m:
        return (_FinalApproachOutcome(status="arrived", dist_goal_px=final_dist_px), None)
    st.final_refined_leg = False
    return (_FinalApproachOutcome(status="replanned", dist_goal_px=final_dist_px), None)


def _execute_planned_step_jump_phase(
    ctx: _GotoSession,
    st: _GotoLegState,
    *,
    prev_wp: Any,
    lookahead_jump_idx: int,
    dist_to_jump_wp: float,
) -> MinimapGotoResult | None:
    """固定视角跨阶专属执行器：视觉命中 `[␣]` 才定时起跳，受阻无跳跃键立即早退封边并探查空气墙。"""
    wps = st.cur_path.waypoints
    jump_wp = wps[lookahead_jump_idx]
    jump_min_len_px = float(st.step_timing.expected_jump_meters) * ctx.px_per_m
    sector_j, u_fwd_j, u_right_j, actual_jump_brg, _ = _compute_step_jump_trajectory(
        (ctx.pose.x, ctx.pose.y),
        (jump_wp.x, jump_wp.y),
        camera_yaw_deg=ctx.pose.yaw_deg,
        fixed_camera=True,
        expected_jump_px=jump_min_len_px,
    )
    st.prev_8way_sector = sector_j
    j_fwd, j_right = u_fwd_j, u_right_j
    ctx.pose.lock_camera(True)
    jump_b = (getattr(ctx.driver.adapter, "bindings", {}) or {}).get("jump")

    jump_approach_blocked_streak = 0
    jump_approach_barrier_aborted = False
    jump_approach_last_frame: Frame | None = None
    jump_approach_lk_fwd_m = 0.0
    v_approach_mps = max(2.2, float(ctx.pose.config.v_walk_px_s) / max(1.0, ctx.px_per_m))
    approach_start_t = ctx.clock_fn()
    act_rad = math.radians(actual_jump_brg)
    act_dx, act_dy = math.sin(act_rad), -math.cos(act_rad)

    def _press_jump_dir() -> None:
        ctx.driver.move(j_fwd, j_right)

    def _tap_jump_key() -> bool:
        return st.jumper.try_jump(ctx.driver.adapter, jump_b, now=ctx.clock_fn(), prompt_visible=True)

    def _check_jump_prompt() -> bool:
        nonlocal jump_approach_blocked_streak, jump_approach_barrier_aborted
        nonlocal jump_approach_last_frame, jump_approach_lk_fwd_m
        fr_j = ctx.runtime.capture()
        if fr_j is None:
            return False
        jump_approach_last_frame = fr_j
        if has_jump_prompt(
            fr_j,
            vertical_scale=getattr(ctx.runtime, "capture_vertical_scale", 1.0),
            horizontal_scale=getattr(ctx.runtime, "capture_horizontal_scale", 1.0),
        ):
            # 助跑至 `[␣]` 亮起时，用真实助跑位移推算当前起跳位置并复核完整跳距是否穿越动态空气墙。
            if st.air_wall_tracker.barriers:
                elapsed_app_s = max(0.0, ctx.clock_fn() - approach_start_t)
                est_walk_px = min(
                    max(0.0, float(dist_to_jump_wp)),
                    max(0.0, elapsed_app_s - 0.070) * v_approach_mps * ctx.px_per_m,
                )
                takeoff_px = (ctx.pose.x + act_dx * est_walk_px, ctx.pose.y + act_dy * est_walk_px)
                land_end_px = (takeoff_px[0] + act_dx * jump_min_len_px, takeoff_px[1] + act_dy * jump_min_len_px)
                if _pano_segment_hits_dynamic_barriers(ctx, st, takeoff_px, land_end_px):
                    jump_approach_barrier_aborted = True
                    return False
            jump_approach_blocked_streak = 0
            return True
        lk_j = st.lk_monitor.observe(
            fr_j,
            ctx.clock_fn(),
            cmd_right=j_right,
            cmd_fwd=j_fwd,
            delta_elev_m=0.0,
            expected_speed_mps=v_approach_mps,
        )
        if lk_j.verdict in (MotionVerdict.WALL_STOP, MotionVerdict.WALL_SLIDE):
            jump_approach_blocked_streak += 1
            jump_approach_lk_fwd_m = max(0.0, float(lk_j.d_fwd_m))
        elif lk_j.verdict == MotionVerdict.FREE:
            jump_approach_blocked_streak = 0
        return False

    st.moving_continuously = False
    st.lk_monitor.reset(now_s=ctx.clock_fn(), turn_loss_s=0.18)
    outcome = execute_timed_step_jump(
        press_dir=_press_jump_dir,
        release_dir=ctx.driver.release_all,
        tap_jump=_tap_jump_key,
        has_prompt=_check_jump_prompt,
        post_space_hold_s=st.step_timing.post_space_hold_seconds,
        landing_settle_s=st.step_timing.landing_settle_seconds,
        max_approach_s=2.8,
        poll_interval_s=st.step_timing.poll_interval_seconds,
        sleep_fn=ctx.runtime.sleep,
        monotonic_fn=ctx.clock_fn,
        should_stop=lambda: bool(ctx.runtime.stopped),
        should_abort_blocked=lambda: jump_approach_blocked_streak >= 3 or jump_approach_barrier_aborted,
    )
    now_after_j = ctx.clock_fn()
    if outcome.jumps_triggered > 0:
        v_j_mps = max(2.2, float(ctx.pose.config.v_walk_px_s) / max(1.0, ctx.px_per_m))
        pose_walk_mps = max(1.0, float(ctx.pose.config.v_walk_px_s) / max(1.0, ctx.px_per_m))
        trig_s = float(outcome.triggered_at_s[0]) if outcome.triggered_at_s else 0.0
        pre_walk_m = min(
            max(0.0, dist_to_jump_wp / max(1.0, ctx.px_per_m)),
            max(0.0, trig_s - 0.070) * v_j_mps,
        )
        dist_land_m = pre_walk_m + st.step_timing.expected_jump_meters
        # 落地预测严格沿实际发送的归一化八向向量推进，与按键输入及防穿墙检查完全一致。
        ctx.pose.predict_motion(
            dist_land_m / pose_walk_mps,
            move_forward=u_fwd_j,
            move_right=u_right_j,
            sprinting=False,
            dx_mouse=0.0,
        )
        ctx.pose.lock_camera(True)
        st.last_body_yaw_deg = actual_jump_brg
        st.anchor_had_jump = True
        st.jump_prompt_latched = True
        st.open_loop_dist_m = float(st.open_loop_dist_m) + dist_land_m
        st.open_loop_unc_cells = float(st.open_loop_unc_cells) + 0.25
        st.anchor_arc_m = float(st.anchor_arc_m) + dist_land_m
        st.anchor_cmd_fwd_m = float(st.anchor_cmd_fwd_m) + dist_land_m * u_fwd_j
        st.anchor_cmd_right_m = float(st.anchor_cmd_right_m) + dist_land_m * u_right_j
        st.wp_idx = min(len(wps), lookahead_jump_idx + 1)
        # 落地后额外消费重合落点须复用与主循环一致的跳跃保护与动态空气墙检查。
        _advance_safe_waypoints(ctx, st, tol_px=8.0, ref_xy=(jump_wp.x, jump_wp.y))
        ctx.runtime.log(
            f"[跨阶完成] 命中 `[␣]` 完成定时跳跃（跨距≈{dist_land_m:.2f}m），"
            f"落点估计 px=({ctx.pose.x:.0f},{ctx.pose.y:.0f}) [{_cell_desc(ctx.grid, ctx.wg, ctx.pose.x, ctx.pose.y)}]。"
        )
    else:
        if ctx.runtime.stopped:
            return None
        u_j, v_j, _ = _record_blocked_edge(
            ctx,
            st,
            (prev_wp.x, prev_wp.y),
            (jump_wp.x, jump_wp.y),
            require_repeat=False,
            preserve_full_edge=True,
        )
        fail_tag = (
            "助跑后轨迹穿越动态空气墙早退"
            if jump_approach_barrier_aborted
            else ("受阻早退且无跳跃键" if outcome.aborted_blocked else "超时未检出跳跃键")
        )
        ctx.runtime.log(f"[跨阶失败] 逼近台阶{fail_tag}，已封禁不可跳边 {u_j}→{v_j} 并触发 M 图重定位重规划。")
        anc_jf = _locate_player_anchor(
            ctx.runtime, ctx.pano_cache, ctx.h_rect, session=ctx.session, self_name=ctx.self_name,
            planet_name=ctx.planet_name,
            predicted_xy=((ctx.pose.x, ctx.pose.y) if st.open_loop_dist_m < 4.0 else None),
            coord_mapper=ctx.coord_mapper, cache_root=ctx.store.root, island_id=ctx.cid,
        )
        if ctx.runtime.stopped:
            return None
        aw_jf: AirWallAssessment | None = None
        if anc_jf is not None:
            _reset_anchor_accumulators(st, anc_jf.x, anc_jf.y)
            ctx.pose.apply_map_anchor(
                anc_jf.x, anc_jf.y, anc_jf.yaw_deg,
                allow_online_cal=False, now_sec=ctx.clock_fn(),
                yaw_known=bool(anc_jf.yaw_known), preserve_camera_yaw=True,
            )
            if outcome.aborted_blocked and not jump_approach_barrier_aborted:
                probe_jf = _assess_and_probe_air_wall(
                    ctx,
                    st,
                    pos_px=(float(anc_jf.x), float(anc_jf.y)),
                    blocked_bearing_deg=actual_jump_brg,
                    hold_duration_s=float(outcome.elapsed_s),
                    actual_disp_m=jump_approach_lk_fwd_m,
                    last_fr=(jump_approach_last_frame if jump_approach_last_frame is not None else st.prev_frame),
                )
                handled_early_jf, _, probe_abort_jf = _finalize_air_wall_probe_result(
                    ctx,
                    st,
                    probe_jf,
                    pre_anchor_xy=(float(anc_jf.x), float(anc_jf.y)),
                    preserve_camera_yaw=True,
                )
                if handled_early_jf:
                    return probe_abort_jf
                aw_jf = probe_jf.assessment
        st.final_refined_leg = False
        st.cur_path, st.goal_xy = _plan_goto_route(ctx, st, st.tx, st.ty, "跨阶重规划")
        st.wp_idx = 1 if len(st.cur_path.waypoints) >= 2 else 0
        if aw_jf is not None and (
            aw_jf.should_abort_unreachable
            or (aw_jf.kind == BarrierKind.CONFIRMED_AIR_WALL and not st.cur_path.reachable)
        ):
            abort_res = _abort_on_air_wall(ctx, st, aw_jf)
            if abort_res is not None:
                return abort_res
        else:
            st.standby_until = (ctx.clock_fn() + max(2.0, float(ctx.standby_sec))) if not st.cur_path.reachable else None

    st.prev_8way_sector = None
    now_j_end = ctx.clock_fn()
    fresh_j_fr = ctx.runtime.capture()
    st.prev_frame = fresh_j_fr
    st.lk_monitor.reset(now_s=now_j_end, turn_loss_s=0.15)
    st.lk_blocked_streak = 0
    st.stall_det.reset(frame=fresh_j_fr, now=now_j_end, reset_ticks=True)
    if ctx.pose.z is not None:
        st.prev_elev_m = float(ctx.pose.z)
    st.last_tick_t = now_j_end
    return None


def _execute_fixed_camera_chord_phase(
    ctx: _GotoSession,
    st: _GotoLegState,
    *,
    prev_wp: Any,
    wp: Any,
    dist_wp: float,
    target_yaw: float,
    yaw_err: float,
    lookahead_jump_idx: int | None,
) -> MinimapGotoResult | None:
    """固定视角地面非跨阶弦段：ΔΣ 调制 + 走廊自适应开图预算 + 受阻闭环恢复。"""
    wps = st.cur_path.waypoints
    ctx.pose.lock_camera(True)
    v_walk_mps = max(2.2, float(ctx.pose.config.v_walk_px_s) / max(1.0, ctx.px_per_m))
    corridor_clr_c = _estimate_corridor_clearance_cells(
        ctx.clearance_map, ctx.grid, ctx.pose.x, ctx.pose.y, wps, st.wp_idx, px_per_m=ctx.px_per_m,
    )
    base_dist_b, base_unc_b = DeadReckoningKinematics.compute_adaptive_reprobe_budget(
        corridor_clr_c, st.yaw_vector_calibrated,
    )
    if ctx.resolved_density == MapCheckpointDensity.LOW:
        budget_dist_m, budget_unc_c = max(36.0, base_dist_b * 2.0), max(6.0, base_unc_b * 2.2)
    elif ctx.resolved_density == MapCheckpointDensity.HIGH:
        budget_dist_m, budget_unc_c = base_dist_b * 0.50, base_unc_b * 0.55
    else:
        budget_dist_m, budget_unc_c = base_dist_b, base_unc_b

    chord_m_full = dist_wp / max(1.0, ctx.px_per_m)
    is_jump_approach = lookahead_jump_idx is not None
    chord_target_m = max(0.0, chord_m_full - (0.85 if bool(wp.jump) else 0.45)) if is_jump_approach else chord_m_full
    rem_route_m = _remaining_meters(ctx.pose.x, ctx.pose.y, wps, st.wp_idx, ctx.px_per_m)
    want_early_yaw_cal = (
        not st.yaw_vector_calibrated
        and (
            (not ctx.anc0_yaw_known)
            or (ctx.resolved_density == MapCheckpointDensity.HIGH and rem_route_m >= 8.0)
            or (ctx.resolved_density == MapCheckpointDensity.MEDIUM and rem_route_m >= 18.0 and corridor_clr_c < 2.2)
        )
    )
    cap_m = chord_target_m
    will_hit_budget = False
    if want_early_yaw_cal and st.open_loop_dist_m < 3.6:
        early_rem = max(0.4, 3.6 - st.open_loop_dist_m)
        if cap_m > early_rem and rem_route_m > 4.5:
            cap_m = early_rem
            will_hit_budget = True
    elif st.open_loop_dist_m + cap_m >= budget_dist_m and rem_route_m > 2.0:
        rem_b = max(0.8, budget_dist_m - st.open_loop_dist_m)
        if cap_m > rem_b:
            cap_m = rem_b
            will_hit_budget = True

    is_final_chord = (st.wp_idx == len(wps) - 1) and (not will_hit_budget) and (not is_jump_approach)
    next_is_ground = (
        (st.wp_idx + 1 < len(wps))
        and (not is_jump_approach)
        and (not bool(wps[st.wp_idx + 1].jump))
        and (not will_hit_budget)
    )
    turn_from_body = _angle_diff_deg(st.last_body_yaw_deg, target_yaw)
    release_after = is_final_chord or will_hit_budget or (not next_is_ground and not is_jump_approach)

    chord_out = _execute_modulated_chord(
        ctx.runtime,
        ctx.driver,
        rel_yaw_deg=yaw_err,
        distance_m=cap_m,
        speed_mps=v_walk_mps,
        turn_angle_deg=turn_from_body,
        continuous=st.moving_continuously,
        release_on_finish=release_after,
        lk_monitor=st.lk_monitor,
        stall_det=st.stall_det,
        runtime_base=ctx.runtime_base,
        active_seq=st.active_seq,
        cid=ctx.cid,
        watch_jump_prompt=is_jump_approach,
        clock_fn=ctx.clock_fn,
        initial_frame=st.prev_frame,
    )
    if chord_out.last_frame is not None:
        st.prev_frame = chord_out.last_frame
    if chord_out.motion_verified:
        st.last_chord_motion_verified = True
        st.static_no_progress_replans = 0
        st.last_stalled_anchor_xy = None
    elif chord_out.executed_m > 1e-4 or chord_out.static_scene_detected:
        st.last_chord_motion_verified = False
        st.has_unverified_chord_motion = True
    if chord_out.executed_m > 1e-4 and not (chord_out.static_scene_detected and not chord_out.motion_verified):
        rel_rad = math.radians(yaw_err)
        ctx.pose.predict_motion(
            chord_out.effective_move_s,
            move_forward=math.cos(rel_rad),
            move_right=math.sin(rel_rad),
            sprinting=False,
            dx_mouse=0.0,
        )
        ctx.pose.lock_camera(True)
        st.anchor_arc_m = float(st.anchor_arc_m) + chord_out.executed_m
        st.anchor_cmd_fwd_m = float(st.anchor_cmd_fwd_m) + chord_out.executed_m * math.cos(rel_rad)
        st.anchor_cmd_right_m = float(st.anchor_cmd_right_m) + chord_out.executed_m * math.sin(rel_rad)
        st.anchor_walk_sec = float(st.anchor_walk_sec) + chord_out.effective_move_s
        st.open_loop_dist_m = float(st.open_loop_dist_m) + chord_out.executed_m
        st.open_loop_unc_cells = float(st.open_loop_unc_cells) + DeadReckoningKinematics.compute_uncertainty_delta_cells(
            chord_out.executed_m, turn_from_body, st.yaw_vector_calibrated, meters_per_cell=ctx.cell_m,
        )
        st.last_body_yaw_deg = target_yaw
    st.anchor_wall_hits = int(st.anchor_wall_hits) + int(chord_out.wall_hits)
    st.moving_continuously = (
        not release_after
        and not chord_out.stalled
        and not chord_out.prompt_seen
        and chord_out.retarget_cmd is None
        and not chord_out.stopped
    )
    now_after = ctx.clock_fn()
    st.last_tick_t = now_after
    if ctx.pose.z is not None:
        st.prev_elev_m = float(ctx.pose.z)

    if chord_out.retarget_cmd is not None:
        _apply_retarget(ctx, st, chord_out.retarget_cmd, now_after)
        return None
    if chord_out.prompt_seen:
        st.moving_continuously = False
        return None

    rem_m_c = _remaining_meters(ctx.pose.x, ctx.pose.y, wps, st.wp_idx, ctx.px_per_m)
    rem_jumps_c = sum(1 for w in wps[max(0, st.wp_idx - 1):] if w.jump)
    ctx.pub.publish(
        active=True, task_name="minimap_goto", phase="navigating",
        status_text=f"路点 {st.wp_idx + 1}/{len(wps)} · 剩余 {rem_m_c:.1f}m ({rem_jumps_c}跳)",
        island_id=ctx.cid, planet_name=ctx.planet_name, pano_w=ctx.pw, pano_h=ctx.ph, tile_px=float(ctx.res_px),
        pose=ctx.pose.snapshot(), current_path=wps[max(0, st.wp_idx - 1):], target_xy=st.goal_xy,
        trees=ctx.active_trees, overrides_revision=ctx.ov_rev,
    )
    if (now_after - st.last_progress_log_t) >= 2.0 or is_final_chord or chord_out.stalled:
        st.last_progress_log_t = now_after
        ctx.runtime.log(
            f"[寻路进度] 当前 px=({ctx.pose.x:.0f},{ctx.pose.y:.0f}) [{_cell_desc(ctx.grid, ctx.wg, ctx.pose.x, ctx.pose.y)}], "
            f"航向={ctx.pose.yaw_deg:.0f}° → 路点 #{st.wp_idx}/{len(wps) - 1} ({wp.x:.0f},{wp.y:.0f})，"
            f"剩余 {rem_m_c:.1f} m（开环={st.open_loop_dist_m:.1f}/{budget_dist_m:.0f}m, 净空={corridor_clr_c:.1f}格）"
        )

    chord_reprobe_reason = ""
    if chord_out.stalled or (chord_out.static_scene_detected and not chord_out.motion_verified):
        chord_reprobe_reason = "hard_stalled"
    elif want_early_yaw_cal and st.open_loop_dist_m >= 3.4 and rem_m_c > 2.2:
        chord_reprobe_reason = "yaw_cal"
    elif (st.open_loop_dist_m >= budget_dist_m or st.open_loop_unc_cells >= budget_unc_c) and rem_m_c > 2.2:
        chord_reprobe_reason = "adaptive_budget"

    if chord_reprobe_reason:
        is_chord_stalled = bool(chord_out.stalled or (chord_out.static_scene_detected and not chord_out.motion_verified))
        if is_chord_stalled:
            u_c, v_c, did_blk = _record_blocked_edge(ctx, st, (prev_wp.x, prev_wp.y), (wp.x, wp.y), require_repeat=True)
            if did_blk:
                ctx.runtime.log(f"[闭环避障] 边 {u_c}→{v_c} 连续受阻，已临时封边绕行。")
        return _reprobe_and_update_anchor(
            ctx,
            st,
            reason=chord_reprobe_reason,
            stalled=is_chord_stalled,
            blocked_bearing_deg=target_yaw,
            hold_duration_s=float(chord_out.elapsed_s),
            stall_lk_fwd_m=chord_out.stall_forward_m,
            last_fr=(chord_out.last_frame if chord_out.last_frame is not None else st.prev_frame),
            allow_online_cal=False,
            save_cal_on_update=False,
        )
    return None


def _execute_continuous_step_phase(
    ctx: _GotoSession,
    st: _GotoLegState,
    *,
    now: float,
    dt: float,
    prev_wp: Any,
    wp: Any,
    dist_goal: float,
    target_yaw: float,
    yaw_err: float,
    need_jump_here: bool,
) -> MinimapGotoResult | None:
    """非弦段单拍控制：支持自由转镜与固定视角 8 向微步，全分支严格门控 `[␣]` 跳跃键。"""
    wps = st.cur_path.waypoints
    turn_dx = 0
    if ctx.fixed_camera:
        st.prev_8way_sector, fwd_cmd, right_cmd = quantize_8way_camera_cmd(
            yaw_err, prev_sector=st.prev_8way_sector, hysteresis_deg=4.0,
        )
        ctx.pose.lock_camera(True)
        want_sprint = dist_goal >= ctx.res_px * 3.5 and not need_jump_here
    else:
        dpp = max(0.03, float(ctx.pose.config.deg_per_mouse_px))
        if abs(yaw_err) >= 2.2:
            gain = 0.72 if abs(yaw_err) > 28.0 else 0.50
            turn_dx = int(max(-190, min(190, round((yaw_err / dpp) * gain))))
        ctx.pose.unlock_camera()
        if turn_dx != 0:
            ctx.driver.turn(turn_dx, 0)
        fwd_cmd = 1.0 if abs(yaw_err) <= 58.0 else 0.0
        right_cmd = 0.0
        want_sprint = fwd_cmd > 0.5 and abs(yaw_err) <= 18.0 and dist_goal >= ctx.res_px * 3.5 and not need_jump_here

    moving_now = math.hypot(fwd_cmd, right_cmd) > 0.25
    cur_frame = ctx.runtime.capture()
    ctx.driver.set_sprint(want_sprint, frame=cur_frame, now=now)
    sprinting_now = ctx.driver.sprint_controller.is_active(cur_frame) if cur_frame is not None else False
    st.sprint_since = (float(now) if st.sprint_since is None else st.sprint_since) if sprinting_now else None

    ctx.driver.move(fwd_cmd, right_cmd)
    prompt_visible = cur_frame is not None and has_jump_prompt(
        cur_frame,
        vertical_scale=getattr(ctx.runtime, "capture_vertical_scale", 1.0),
        horizontal_scale=getattr(ctx.runtime, "capture_horizontal_scale", 1.0),
    )
    if not prompt_visible:
        st.jump_prompt_latched = False
    elif moving_now and not st.jump_prompt_latched and st.jumper.can_jump(now):
        st.jump_prompt_latched = True
        jump_b = (getattr(ctx.driver.adapter, "bindings", {}) or {}).get("jump")
        jump_min_len_px = float(st.step_timing.expected_jump_meters) * ctx.px_per_m
        _, u_fwd_c, u_right_c, actual_brg_c, jump_traj_end_px = _compute_step_jump_trajectory(
            (ctx.pose.x, ctx.pose.y),
            (wp.x, wp.y),
            camera_yaw_deg=ctx.pose.yaw_deg,
            fixed_camera=ctx.fixed_camera,
            expected_jump_px=jump_min_len_px,
            approach_dist_px=0.0,
            cmd_fwd=fwd_cmd,
            cmd_right=right_cmd,
        )
        jump_hits_barrier = _pano_segment_hits_dynamic_barriers(ctx, st, (ctx.pose.x, ctx.pose.y), jump_traj_end_px)
        if need_jump_here and jump_b is not None and not jump_hits_barrier:
            first_prompt = True

            def _cont_has_prompt() -> bool:
                nonlocal first_prompt
                if first_prompt:
                    first_prompt = False
                    return bool(prompt_visible)
                fr_p = ctx.runtime.capture()
                return fr_p is not None and has_jump_prompt(
                    fr_p,
                    vertical_scale=getattr(ctx.runtime, "capture_vertical_scale", 1.0),
                    horizontal_scale=getattr(ctx.runtime, "capture_horizontal_scale", 1.0),
                )

            outcome = execute_timed_step_jump(
                press_dir=lambda: ctx.driver.move(u_fwd_c, u_right_c),
                release_dir=ctx.driver.release_all,
                tap_jump=lambda: st.jumper.try_jump(ctx.driver.adapter, jump_b, now=ctx.clock_fn(), prompt_visible=prompt_visible),
                has_prompt=_cont_has_prompt,
                post_space_hold_s=st.step_timing.post_space_hold_seconds,
                landing_settle_s=st.step_timing.landing_settle_seconds,
                sleep_fn=ctx.runtime.sleep,
                monotonic_fn=ctx.clock_fn,
                should_stop=lambda: bool(ctx.runtime.stopped),
            )
            if outcome.jumps_triggered > 0:
                step_dt = st.step_timing.expected_jump_meters / max(1.0, float(ctx.pose.config.v_walk_px_s) / max(1.0, ctx.px_per_m))
                ctx.pose.predict_motion(step_dt, move_forward=u_fwd_c, move_right=u_right_c, sprinting=False, dx_mouse=0.0)
                st.last_body_yaw_deg = actual_brg_c
                st.moving_continuously = False
                st.open_loop_dist_m = float(st.open_loop_dist_m) + st.step_timing.expected_jump_meters
                st.open_loop_unc_cells = float(st.open_loop_unc_cells) + 0.15
                if wp.jump and st.wp_idx < len(wps) - 1:
                    st.wp_idx += 1
                st.prev_8way_sector = None
                now_after = ctx.clock_fn()
                fresh_after_fr = ctx.runtime.capture()
                st.prev_frame = fresh_after_fr
                st.lk_monitor.reset(now_s=now_after, turn_loss_s=0.15)
                st.lk_blocked_streak = 0
                st.stall_det.reset(frame=fresh_after_fr, now=now_after, reset_ticks=True)
                st.last_tick_t = now_after
                return None
        elif not jump_hits_barrier:
            st.jumper.try_jump(ctx.driver.adapter, jump_b, now=now, prompt_visible=prompt_visible)

    if moving_now:
        step_v_mps = float(ctx.pose.config.v_sprint_px_s if sprinting_now else ctx.pose.config.v_walk_px_s) / max(1.0, ctx.px_per_m)
        step_ds_m = math.hypot(float(fwd_cmd), float(right_cmd)) * step_v_mps * float(dt)
        st.anchor_arc_m = float(st.anchor_arc_m) + step_ds_m
        st.anchor_cmd_fwd_m = float(st.anchor_cmd_fwd_m) + float(fwd_cmd) * step_v_mps * float(dt)
        st.anchor_cmd_right_m = float(st.anchor_cmd_right_m) + float(right_cmd) * step_v_mps * float(dt)
        if sprinting_now:
            st.anchor_sprint_sec = float(st.anchor_sprint_sec) + float(dt)
        else:
            st.anchor_walk_sec = float(st.anchor_walk_sec) + float(dt)
    ctx.pose.predict_motion(
        dt, move_forward=fwd_cmd, move_right=right_cmd, sprinting=sprinting_now,
        dx_mouse=float(turn_dx), sprint_age_s=(None if st.sprint_since is None else (now - st.sprint_since)),
    )
    if turn_dx == 0:
        ctx.pose.lock_camera(True)
    ctx.pose.observe_visual_frame(cur_frame, dt, horizontal_scale=getattr(ctx.runtime, "capture_horizontal_scale", 1.0))

    stalled = False
    step_motion_verified = False
    cur_elev_m = float(ctx.pose.z) if ctx.pose.z is not None else st.prev_elev_m
    delta_elev_m = (cur_elev_m - float(st.prev_elev_m)) if (cur_elev_m is not None and st.prev_elev_m is not None) else 0.0
    st.prev_elev_m = cur_elev_m
    if moving_now and cur_frame is not None:
        if abs(turn_dx) >= 18:
            st.lk_monitor.reset(now_s=now, turn_loss_s=0.12)
            st.lk_blocked_streak = 0
        else:
            exp_mps = float(ctx.pose.config.v_sprint_px_s if sprinting_now else ctx.pose.config.v_walk_px_s) / max(1.0, ctx.px_per_m)
            lk_sample = st.lk_monitor.observe(
                cur_frame, now, cmd_right=right_cmd, cmd_fwd=fwd_cmd, delta_elev_m=delta_elev_m, expected_speed_mps=exp_mps,
            )
            if lk_sample.verdict in (MotionVerdict.WALL_STOP, MotionVerdict.WALL_SLIDE):
                st.lk_blocked_streak += 1
                st.anchor_wall_hits = int(st.anchor_wall_hits) + 1
                st.last_lk_stall_fwd_m = max(0.0, float(lk_sample.d_fwd_m))
                if need_jump_here and prompt_visible and st.lk_blocked_streak == 1 and st.jumper.can_jump(now):
                    jump_b = (getattr(ctx.driver.adapter, "bindings", {}) or {}).get("jump")
                    st.jumper.try_jump(ctx.driver.adapter, jump_b, now=now, prompt_visible=prompt_visible)
                if st.lk_blocked_streak >= 2:
                    stalled = True
            elif lk_sample.verdict == MotionVerdict.FREE:
                st.lk_blocked_streak = 0
                st.stall_det.reset(frame=cur_frame, now=now, reset_ticks=True)
                # 宽限期与停滞首帧中 SparseLkMotionMonitor 也会返回 FREE(d_fwd_m=0, eta_fwd=0)；
                # 必须与弦段执行器共用同一真实光流位移判据，避免带纹理静止短程误报已验证移动。
                lk_wall_slide_like = (
                    int(lk_sample.inliers) >= 6
                    and float(lk_sample.eta_lat) >= 0.28
                    and float(lk_sample.eta_fwd) < 0.65
                )
                if (
                    (not lk_wall_slide_like)
                    and int(lk_sample.inliers) >= 4
                    and float(lk_sample.eta_fwd) >= 0.25
                    and math.hypot(float(lk_sample.d_fwd_m), float(lk_sample.d_right_m)) >= 0.06
                ):
                    step_motion_verified = True
            elif lk_sample.verdict == MotionVerdict.LOW_TEXTURE:
                st.lk_blocked_streak = 0
                has_struct_mot = st.prev_frame is not None and _has_structural_frame_motion(
                    st.prev_frame, cur_frame, float(st.stall_det.threshold),
                )
                if has_struct_mot:
                    step_motion_verified = True
                    st.stall_det.reset(frame=cur_frame, now=now, reset_ticks=True)
                else:
                    stalled, mot = st.stall_det.update_frame(cur_frame, now, lambda _a, _b: 0.0)
                    if stalled:
                        st.last_lk_stall_fwd_m = 0.0
                    if need_jump_here and prompt_visible and mot is not None and mot < 1.6 and st.jumper.can_jump(now):
                        jump_b = (getattr(ctx.driver.adapter, "bindings", {}) or {}).get("jump")
                        st.jumper.try_jump(ctx.driver.adapter, jump_b, now=now, prompt_visible=prompt_visible)
        if step_motion_verified:
            st.last_chord_motion_verified = True
        else:
            st.last_chord_motion_verified = False
            st.has_unverified_chord_motion = True
    elif moving_now:
        st.last_chord_motion_verified = False
        st.has_unverified_chord_motion = True
    else:
        st.stall_det.clear_frame()
        st.lk_monitor.reset(now_s=now, turn_loss_s=0.12)
        st.lk_blocked_streak = 0
    st.prev_frame = cur_frame

    rem_m = _remaining_meters(ctx.pose.x, ctx.pose.y, wps, st.wp_idx, ctx.px_per_m)
    rem_jumps = sum(1 for w in wps[max(0, st.wp_idx - 1):] if w.jump)
    ctx.pub.publish(
        active=True, task_name="minimap_goto", phase="navigating",
        status_text=f"路点 {st.wp_idx + 1}/{len(wps)} · 剩余 {rem_m:.1f}m ({rem_jumps}跳)",
        island_id=ctx.cid, planet_name=ctx.planet_name, pano_w=ctx.pw, pano_h=ctx.ph, tile_px=float(ctx.res_px),
        pose=ctx.pose.snapshot(), current_path=wps[max(0, st.wp_idx - 1):], target_xy=st.goal_xy,
        trees=ctx.active_trees, overrides_revision=ctx.ov_rev,
    )
    if (now - st.last_progress_log_t) >= 2.0:
        st.last_progress_log_t = now
        ctx.runtime.log(
            f"[寻路进度] 当前 px=({ctx.pose.x:.0f},{ctx.pose.y:.0f}) [{_cell_desc(ctx.grid, ctx.wg, ctx.pose.x, ctx.pose.y)}], "
            f"航向={ctx.pose.yaw_deg:.0f}° → 路点 #{st.wp_idx}/{len(wps) - 1} ({wp.x:.0f},{wp.y:.0f})，剩余 {rem_m:.1f} m"
        )

    reprobe_dec = ctx.pose.should_reprobe_map(now_sec=now, hard_stalled=stalled)
    anchor_pred_disp_m = math.hypot(st.anchor_cmd_fwd_m, st.anchor_cmd_right_m)
    need_early_yaw_cal = (
        ctx.fixed_camera
        and not st.yaw_vector_calibrated
        and not ctx.anc0_yaw_known
        and anchor_pred_disp_m >= 3.4
        and st.anchor_wall_hits == 0
        and dist_goal > ctx.res_px * 1.8
    )
    max_open_loop_m = {"high": 10.0, "medium": 22.0, "low": 40.0}.get(ctx.resolved_density.value, 22.0)
    need_chunk_guard = (
        ctx.fixed_camera
        and not need_jump_here
        and st.open_loop_dist_m >= max_open_loop_m
        and dist_goal > ctx.res_px * 2.0
    )
    if reprobe_dec.should_reprobe or need_early_yaw_cal or need_chunk_guard:
        reprobe_reason = (
            reprobe_dec.reason
            if reprobe_dec.should_reprobe
            else ("yaw_cal" if need_early_yaw_cal else "chunk_guard")
        )
        if stalled:
            u_c, v_c, did_blk = _record_blocked_edge(ctx, st, (prev_wp.x, prev_wp.y), (wp.x, wp.y), require_repeat=True)
            if did_blk:
                ctx.runtime.log(f"[闭环避障] 边 {u_c}→{v_c} 连续受阻，已临时封边绕行。")
        return _reprobe_and_update_anchor(
            ctx,
            st,
            reason=reprobe_reason,
            stalled=stalled,
            blocked_bearing_deg=target_yaw,
            hold_duration_s=float(st.anchor_walk_sec + st.anchor_sprint_sec),
            stall_lk_fwd_m=st.last_lk_stall_fwd_m,
            last_fr=cur_frame,
            allow_online_cal=(not ctx.fixed_camera),
            save_cal_on_update=True,
        )

    ctx.runtime.sleep(0.055)
    return None


def run_minimap_goto(
    runtime: Any,
    *,
    island_id: str = "",
    target_x: float | None = None,
    target_y: float | None = None,
    target_world_xz: tuple[float, float] | None = None,
    target_cell: tuple[float, float] | None = None,
    standby_sec: float = 25.0,
    max_leg_sec: float = 150.0,
    cache_root: Path | str | None = None,
    game_cache_root: Path | str | None = None,
    account_uid: str = "",
    motion_driver: Any | None = None,
    map_session: MapViewSession | None = None,
    checkpoint_density: str | None = None,
    fixed_camera: bool = True,
    use_game_cache: bool = False,
    prefer_navmesh: bool = True,
    precision_final_approach: bool = True,
    clock_fn: Callable[[], float] | None = None,
) -> MinimapGotoResult:
    """读取小地图定点目标并执行实时闭环寻路与路线日志输出。"""
    store = IslandCacheStore(cache_root)
    runtime_base = store.root.parent if store.root.name == "islands" else store.root
    prep = _resolve_target_and_map(
        runtime,
        store,
        runtime_base,
        island_id=island_id,
        target_x=target_x,
        target_y=target_y,
        target_world_xz=target_world_xz,
        target_cell=target_cell,
        game_cache_root=game_cache_root,
        account_uid=account_uid,
        use_game_cache=use_game_cache,
        prefer_navmesh=prefer_navmesh,
    )
    if isinstance(prep, MinimapGotoResult):
        return prep

    ph, pw = prep.pano.shape[:2]
    res_px = resolve_world_cell_px(
        prep.meta,
        world_grid=prep.eff_wg,
        grid=prep.grid,
        pano_size=(pw, ph),
        calibration=prep.cal,
    )
    cell_m = float(prep.wg.meters_per_cell) if prep.wg is not None else 0.6
    px_per_m = float(res_px) / max(0.1, cell_m)
    self_name = str(prep.cal.get("self_player_name") or load_player_name(store.root) or "")
    session = map_session if map_session is not None else MapViewSession()
    driver = _try_build_motion_driver(runtime) if motion_driver is None else motion_driver
    if driver is None:
        runtime.log("定点寻路中止：无法初始化游戏输入控制器。")
        return MinimapGotoResult(False, island_id=prep.cid, reason="no_motion_driver")

    pano_cache, h_rect = (
        (None, None)
        if prep.is_cache_only
        else _build_in_memory_pano_cache(prep.pano, prep.meta, store.root / "_tmp_nav", runtime)
    )
    coord_mapper = IslandCoordinateMapper(
        world_grid=prep.eff_wg,
        cell_px=float(res_px),
        elevation_provider=IslandElevationProvider(
            terrain_height=(prep.grid.terrain.height if prep.grid.terrain is not None else None),
            terrain_code=prep.grid.terrain_code,
            world_grid_shape=(prep.eff_wg.height, prep.eff_wg.width),
        ),
        island_id=prep.cid,
        planet_name=prep.planet_name,
        pano_size=(pw, ph),
    )
    pub = MinimapStatePublisher(cache_root=runtime_base)

    try:
        pub.publish(
            active=True, task_name="minimap_goto", phase="locating",
            status_text=f"正在打开 M 图定位起点 → ({prep.tx:.0f}, {prep.ty:.0f})",
            island_id=prep.cid, planet_name=prep.planet_name, pano_w=pw, pano_h=ph, tile_px=float(res_px),
            target_xy=(prep.tx, prep.ty), trees=prep.active_trees, overrides_revision=prep.ov_rev, force=True,
        )
        entry_fr = runtime.capture() if callable(getattr(runtime, "capture", None)) else None
        if entry_fr is not None and session.is_visible(entry_fr, runtime=runtime):
            close_map_safe(runtime)
            runtime.sleep(0.20)
        try:
            pitch_to_top_down(runtime, driver.adapter, steps=4, dy_step=180)
            driver.move(1.0, 0.0)
            runtime.sleep(0.38)
        finally:
            driver.release_all()
        runtime.sleep(0.14)

        rt_ctx = getattr(runtime, "context", None) or getattr(runtime, "_context", None)
        resolved_density = resolve_map_checkpoint_density(rt_ctx, explicit_density=checkpoint_density)
        resolved_cal_mode = resolve_position_calibration_mode(rt_ctx)
        anc0 = _locate_player_anchor(
            runtime, pano_cache, h_rect, session=session, self_name=self_name,
            planet_name=prep.planet_name, coord_mapper=coord_mapper,
            cache_root=store.root, island_id=prep.cid,
        )
        if anc0 is None or runtime.stopped:
            runtime.log("定点寻路中止：未能在 M 大地图上定位角色起点。")
            return MinimapGotoResult(False, island_id=prep.cid, reason="locate_failed")

        eff_clock = clock_fn if clock_fn is not None else task_time.monotonic
        pose_cfg = _build_pose_config(prep.cal, res_px, cell_m, checkpoint_density=resolved_density.value)
        pose = PoseEstimator2D(
            x=anc0.x, y=anc0.y, yaw_deg=anc0.yaw_deg, config=pose_cfg, odometry=VisualOdometry2D(),
            metric=MetricField.from_meta({**(prep.meta or {}), **(prep.cal or {})}),
            yaw_known=bool(anc0.yaw_known), coord_mapper=coord_mapper, clock_fn=eff_clock,
        )
        pose.apply_map_anchor(
            anc0.x, anc0.y, anc0.yaw_deg,
            allow_online_cal=False, now_sec=eff_clock(), yaw_known=bool(anc0.yaw_known),
        )
        runtime.log(
            f"[起点定位] 角色位于 px=({anc0.x:.1f},{anc0.y:.1f}) [{_cell_desc(prep.grid, prep.wg, anc0.x, anc0.y)}]，"
            f"朝向={anc0.yaw_deg:.1f}°（yaw_known={anc0.yaw_known}，置信度={anc0.confidence:.2f}，"
            f"校准方式={resolved_cal_mode}，检查点密度={resolved_density.value}）"
        )

        ctx = _GotoSession(
            runtime=runtime, store=store, runtime_base=runtime_base, cid=prep.cid,
            planet_name=prep.planet_name, pano_cache=pano_cache, h_rect=h_rect,
            grid=prep.grid, nav_graph=prep.nav_graph, wg=prep.wg, eff_wg=prep.eff_wg,
            res_px=res_px, cell_m=cell_m, px_per_m=px_per_m, pw=pw, ph=ph,
            active_trees=prep.active_trees, ov_rev=prep.ov_rev, self_name=self_name,
            session=session, driver=driver, coord_mapper=coord_mapper, pub=pub, pose=pose,
            clearance_map=_build_clearance_map_cells(prep.grid),
            resolved_density=resolved_density, fixed_camera=fixed_camera,
            prefer_navmesh=prefer_navmesh, precision_final_approach=precision_final_approach,
            standby_sec=float(standby_sec), max_leg_sec=float(max_leg_sec),
            cal=prep.cal, anc0_yaw_known=bool(anc0.yaw_known), clock_fn=eff_clock,
        )
        leg_start_t = eff_clock()
        st = _GotoLegState(
            active_seq=prep.active_seq, tx=prep.tx, ty=prep.ty,
            cur_path=WeightedPath(waypoints=(), total_cost=float("inf"), reachable=False),
            goal_xy=(prep.tx, prep.ty), wp_idx=0, reached_count=0,
            leg_start_t=leg_start_t, last_tick_t=leg_start_t, last_poll_t=leg_start_t,
            last_progress_log_t=leg_start_t, sprint_since=None,
            jumper=JumpThrottler(cooldown_s=0.55),
            step_timing=MotionProfile().step_execution_timing(),
            jump_prompt_latched=False,
            stall_det=StallDetector(min_dt=0.35, threshold=1.45, max_ticks=4),
            lk_monitor=SparseLkMotionMonitor(downsample=0.5),
            speed_est=OnlineSpeedEstimator(initial_mps=float(pose.config.v_walk_px_s) / max(1.0, px_per_m)),
            anchor_ref_xy=(float(pose.x), float(pose.y)),
            yaw_vector_calibrated=(not fixed_camera),
            last_body_yaw_deg=float(pose.yaw_deg),
            prev_elev_m=(float(pose.z) if pose.z is not None else None),
            prev_frame=runtime.capture(),
            standby_until=None,
        )
        st.cur_path, st.goal_xy = _plan_goto_route(ctx, st, st.tx, st.ty, "路线规划")
        st.wp_idx = 1 if len(st.cur_path.waypoints) >= 2 else 0
        st.stall_det.reset(frame=st.prev_frame, now=leg_start_t, reset_ticks=True)
        st.lk_monitor.reset(now_s=leg_start_t, turn_loss_s=0.12)
        st.standby_until = (eff_clock() + max(2.0, float(standby_sec))) if not st.cur_path.reachable else None

        while not runtime.stopped:
            now = eff_clock()
            dt = max(0.01, min(1.20, now - st.last_tick_t))
            st.last_tick_t = now

            if (now - st.last_poll_t) >= 0.14:
                st.last_poll_t = now
                latest = read_minimap_nav_target(runtime_base)
                if latest is not None and int(latest["seq"]) != st.active_seq:
                    if not latest["island_id"] or latest["island_id"] == ctx.cid:
                        _apply_retarget(ctx, st, latest, now)

            if st.standby_until is not None:
                driver.release_all()
                st.moving_continuously = False
                st.prev_8way_sector = None
                rem_wait = st.standby_until - now
                if rem_wait <= 0.0:
                    break
                pub.publish(
                    active=True, task_name="minimap_goto", phase="standby",
                    status_text=f"已就绪（{rem_wait:.0f}s 内继续点击小地图可立即前往新目标）",
                    island_id=ctx.cid, planet_name=ctx.planet_name, pano_w=pw, pano_h=ph, tile_px=float(res_px),
                    pose=pose.snapshot(), current_path=(), target_xy=st.goal_xy,
                    trees=ctx.active_trees, overrides_revision=ctx.ov_rev,
                )
                runtime.sleep(0.12)
                continue

            if (now - st.leg_start_t) > float(max_leg_sec):
                driver.release_all()
                st.moving_continuously = False
                runtime.log(f"[定点超时] 单段寻路超过 {max_leg_sec:.0f}s，停止当前目标并进入待命。")
                st.standby_until = now + min(10.0, max(0.0, float(standby_sec)))
                continue

            wps = st.cur_path.waypoints
            if not st.cur_path.reachable or not wps:
                # 严禁将不可达空路径误判为已抵达。
                driver.release_all()
                st.moving_continuously = False
                if float(standby_sec) <= 0.0:
                    return MinimapGotoResult(
                        False, island_id=ctx.cid, reached_targets=st.reached_count,
                        final_xy=(pose.x, pose.y), reason="unreachable",
                    )
                st.standby_until = now + max(2.0, float(standby_sec))
                continue

            dist_goal = math.hypot(st.goal_xy[0] - pose.x, st.goal_xy[1] - pose.y)
            goal_tol = max(6.0, res_px * 0.25)
            waypoints_exhausted = st.wp_idx >= len(wps)
            if dist_goal <= goal_tol or waypoints_exhausted:
                driver.release_all()
                st.moving_continuously = False
                elapsed_leg = now - st.leg_start_t
                final_confirmed_arrived = False
                need_final_verify = (
                    waypoints_exhausted
                    or elapsed_leg >= 1.2
                    or st.anchor_arc_m >= 1.2
                    or st.has_unverified_chord_motion
                    or not st.last_chord_motion_verified
                )
                if (
                    precision_final_approach
                    and not st.final_refined_leg
                    and need_final_verify
                    and not runtime.stopped
                ):
                    fin_outcome, fin_abort = _run_precision_final_approach(ctx, st, goal_tol_px=goal_tol)
                    if fin_abort is not None:
                        return fin_abort
                    if fin_outcome.status == "stopped":
                        break
                    if fin_outcome.status == "retarget" and fin_outcome.retarget_cmd is not None:
                        _apply_retarget(ctx, st, fin_outcome.retarget_cmd, ctx.clock_fn())
                        continue
                    if fin_outcome.status == "replanned":
                        continue
                    if fin_outcome.status in ("unreachable", "unconfirmed"):
                        fail_reason = "final_reprobe_failed" if fin_outcome.status == "unconfirmed" else "unreachable"
                        if float(standby_sec) <= 0.0:
                            return MinimapGotoResult(
                                False, island_id=ctx.cid, reached_targets=st.reached_count,
                                final_xy=(pose.x, pose.y), reason=fail_reason,
                            )
                        st.standby_until = ctx.clock_fn() + max(2.0, float(standby_sec))
                        continue
                    dist_goal = fin_outcome.dist_goal_px
                    final_confirmed_arrived = fin_outcome.status == "arrived"

                if not final_confirmed_arrived:
                    dist_goal = math.hypot(st.goal_xy[0] - pose.x, st.goal_xy[1] - pose.y)
                    if dist_goal > goal_tol:
                        if st.exhausted_replan_count < 2:
                            st.exhausted_replan_count += 1
                            runtime.log(
                                f"[寻路校验] 路点已耗尽但仍距目标 {dist_goal / px_per_m:.2f} m"
                                f"（容差 {goal_tol / px_per_m:.2f} m），第 {st.exhausted_replan_count} 次重规划逼近。"
                            )
                            st.cur_path, st.goal_xy = _plan_goto_route(ctx, st, st.tx, st.ty, "路点耗尽重规划")
                            st.wp_idx = 1 if len(st.cur_path.waypoints) >= 2 else 0
                            if st.cur_path.reachable and st.cur_path.waypoints:
                                continue
                        runtime.log(
                            f"[寻路未达] 路点耗尽后仍距目标 {dist_goal / px_per_m:.2f} m"
                            f"（超容差 {goal_tol / px_per_m:.2f} m），拒绝误报抵达。"
                        )
                        if float(standby_sec) <= 0.0:
                            return MinimapGotoResult(
                                False, island_id=ctx.cid, reached_targets=st.reached_count,
                                final_xy=(pose.x, pose.y), reason="unreachable",
                            )
                        st.standby_until = ctx.clock_fn() + max(2.0, float(standby_sec))
                        continue

                st.reached_count += 1
                elapsed_leg = ctx.clock_fn() - st.leg_start_t
                runtime.log(
                    f"[定点到达] 已抵达目标 px=({st.goal_xy[0]:.0f},{st.goal_xy[1]:.0f}) [{_cell_desc(ctx.grid, ctx.wg, st.goal_xy[0], st.goal_xy[1])}]，"
                    f"当前估计位姿=({pose.x:.0f},{pose.y:.0f})，误差={dist_goal / px_per_m:.2f} m，耗时={elapsed_leg:.1f}s。"
                )
                if float(standby_sec) <= 0.0:
                    return MinimapGotoResult(True, island_id=ctx.cid, reached_targets=st.reached_count, final_xy=(pose.x, pose.y), reason="arrived")
                st.standby_until = ctx.clock_fn() + float(standby_sec)
                pub.publish(
                    active=True, task_name="minimap_goto", phase="arrived",
                    status_text=f"已到达 ({st.goal_xy[0]:.0f},{st.goal_xy[1]:.0f}) · 点击小地图可继续导航",
                    island_id=ctx.cid, planet_name=ctx.planet_name, pano_w=pw, pano_h=ph, tile_px=float(res_px),
                    pose=pose.snapshot(), current_path=(), target_xy=st.goal_xy,
                    trees=ctx.active_trees, overrides_revision=ctx.ov_rev, force=True,
                )
                continue

            wp_tol = max(14.0, res_px * 0.45) if fixed_camera else max(18.0, res_px * 0.92)
            skip_blocked_by_barrier = _advance_safe_waypoints(ctx, st, tol_px=wp_tol)

            wp = wps[st.wp_idx]
            prev_wp = wps[max(0, st.wp_idx - 1)]
            dist_wp = math.hypot(wp.x - pose.x, wp.y - pose.y)
            if skip_blocked_by_barrier and dist_wp <= max(4.0, res_px * 0.22):
                driver.release_all()
                st.moving_continuously = False
                if st.barrier_replan_count < 3:
                    st.barrier_replan_count += 1
                    runtime.log("[动态防穿墙] 拐点处直连下一路点仍穿越动态空气墙，触发重规划绕行。")
                    st.cur_path, st.goal_xy = _plan_goto_route(ctx, st, st.tx, st.ty, "防穿墙重规划")
                    st.wp_idx = 1 if len(st.cur_path.waypoints) >= 2 else 0
                    if st.cur_path.reachable and st.cur_path.waypoints:
                        continue
                if float(standby_sec) <= 0.0:
                    return MinimapGotoResult(
                        False, island_id=ctx.cid, reached_targets=st.reached_count,
                        final_xy=(pose.x, pose.y), reason="unreachable",
                    )
                st.standby_until = now + max(2.0, float(standby_sec))
                continue
            target_yaw = _bearing_deg(pose.x, pose.y, wp.x, wp.y)
            yaw_err = _angle_diff_deg(pose.yaw_deg, target_yaw)

            lookahead_jump_idx: int | None = None
            jump_min_len_px = float(st.step_timing.expected_jump_meters) * ctx.px_per_m
            if bool(wp.jump):
                lookahead_jump_idx = int(st.wp_idx)
            elif st.wp_idx + 1 < len(wps) and bool(wps[st.wp_idx + 1].jump):
                cand_jump_wp = wps[st.wp_idx + 1]
                cand_dist = math.hypot(cand_jump_wp.x - pose.x, cand_jump_wp.y - pose.y)
                brg_takeoff_to_land = _bearing_deg(wp.x, wp.y, cand_jump_wp.x, cand_jump_wp.y)
                at_takeoff = dist_wp <= max(4.0, res_px * 0.16)
                aligned_takeoff = (
                    dist_wp <= res_px * 0.85
                    and abs(_angle_diff_deg(target_yaw, brg_takeoff_to_land)) <= 18.0
                )
                # 仅在已极近到位或与规划起跳方向共线时前瞻进入跨阶；动态空气墙拦截统一交给下方防穿墙重规划分支处理。
                if cand_dist <= res_px * 2.2 and (at_takeoff or aligned_takeoff):
                    lookahead_jump_idx = int(st.wp_idx) + 1
            dist_to_jump_wp = (
                math.hypot(wps[lookahead_jump_idx].x - pose.x, wps[lookahead_jump_idx].y - pose.y)
                if lookahead_jump_idx is not None
                else float("inf")
            )
            need_jump_here = (
                (lookahead_jump_idx is not None and dist_to_jump_wp <= res_px * 2.2)
                or (bool(getattr(prev_wp, "jump", False)) and math.hypot(pose.x - prev_wp.x, pose.y - prev_wp.y) <= res_px * 1.5)
            )

            if lookahead_jump_idx is not None and dist_to_jump_wp <= res_px * 2.2:
                jump_target_wp = wps[lookahead_jump_idx]
                jump_origin_wp = wps[max(0, lookahead_jump_idx - 1)]
                approach_px = (
                    math.hypot(jump_origin_wp.x - pose.x, jump_origin_wp.y - pose.y)
                    if lookahead_jump_idx > st.wp_idx
                    else max(0.0, dist_to_jump_wp - float(res_px))
                )
                _, _, _, _, jump_traj_end_px = _compute_step_jump_trajectory(
                    (pose.x, pose.y),
                    (jump_target_wp.x, jump_target_wp.y),
                    camera_yaw_deg=pose.yaw_deg,
                    fixed_camera=fixed_camera,
                    expected_jump_px=jump_min_len_px,
                    approach_dist_px=approach_px,
                )
                if (
                    _pano_segment_hits_dynamic_barriers(ctx, st, (pose.x, pose.y), jump_traj_end_px)
                    or _pano_segment_hits_dynamic_barriers(ctx, st, (pose.x, pose.y), (jump_target_wp.x, jump_target_wp.y))
                ):
                    driver.release_all()
                    st.moving_continuously = False
                    if st.barrier_replan_count < 3:
                        st.barrier_replan_count += 1
                        runtime.log("[动态防穿墙] 跨阶前瞻轨迹穿越动态空气墙，触发重规划绕行。")
                        st.cur_path, st.goal_xy = _plan_goto_route(ctx, st, st.tx, st.ty, "跨阶防穿墙重规划")
                        st.wp_idx = 1 if len(st.cur_path.waypoints) >= 2 else 0
                        if st.cur_path.reachable and st.cur_path.waypoints:
                            continue
                    if float(standby_sec) <= 0.0:
                        return MinimapGotoResult(
                            False, island_id=ctx.cid, reached_targets=st.reached_count,
                            final_xy=(pose.x, pose.y), reason="unreachable",
                        )
                    st.standby_until = ctx.clock_fn() + max(2.0, float(standby_sec))
                    continue
                if fixed_camera:
                    jump_origin_wp = wps[max(0, lookahead_jump_idx - 1)]
                    abort_res = _execute_planned_step_jump_phase(
                        ctx, st, prev_wp=jump_origin_wp, lookahead_jump_idx=lookahead_jump_idx, dist_to_jump_wp=dist_to_jump_wp,
                    )
                    if abort_res is not None:
                        return abort_res
                    continue

            if fixed_camera and not need_jump_here and dist_wp > max(4.0, res_px * 0.22):
                abort_res = _execute_fixed_camera_chord_phase(
                    ctx, st, prev_wp=prev_wp, wp=wp, dist_wp=dist_wp,
                    target_yaw=target_yaw, yaw_err=yaw_err, lookahead_jump_idx=lookahead_jump_idx,
                )
                if abort_res is not None:
                    return abort_res
                continue

            abort_res = _execute_continuous_step_phase(
                ctx, st, now=now, dt=dt, prev_wp=prev_wp, wp=wp,
                dist_goal=dist_goal, target_yaw=target_yaw, yaw_err=yaw_err, need_jump_here=need_jump_here,
            )
            if abort_res is not None:
                return abort_res

        return MinimapGotoResult(
            st.reached_count > 0,
            island_id=ctx.cid,
            reached_targets=st.reached_count,
            final_xy=(pose.x, pose.y),
            reason="ok" if st.reached_count > 0 else ("stopped" if runtime.stopped else "standby_done"),
        )
    finally:
        driver.release_all()
        pub.close(phase="idle", status_text=f"{prep.planet_name} (定点完成)")


@agent_action("obsyc.minimap_goto")
class MinimapGotoAction(CustomAction):
    """小地图点击定点寻路测试 CustomAction。"""

    def run(self, context, argv):
        params = parse_custom_param(getattr(argv, "custom_action_param", None), "小地图定点寻路参数")
        raw_x, raw_y = params.get("target_x"), params.get("target_y")
        tx = float(raw_x) if raw_x not in (None, "") else None
        ty = float(raw_y) if raw_y not in (None, "") else None
        raw_wx, raw_wz = params.get("target_world_x"), params.get("target_world_z")
        t_world_xz = (
            (float(raw_wx), float(raw_wz))
            if (raw_wx not in (None, "") and raw_wz not in (None, ""))
            else None
        )
        raw_col, raw_row = params.get("target_col"), params.get("target_row")
        t_cell = (
            (float(raw_col), float(raw_row))
            if (raw_col not in (None, "") and raw_row not in (None, ""))
            else None
        )
        standby = float(params.get("standby_sec", 25.0) if params.get("standby_sec") not in (None, "") else 25.0)
        raw_density = params.get("map_checkpoint_density") or params.get("checkpoint_density")
        density = str(raw_density).strip() if raw_density not in (None, "") else None
        raw_fixed = params.get("fixed_camera")
        fixed_cam = True if raw_fixed in (None, "") else str(raw_fixed).strip().lower() not in ("0", "false", "no", "off")
        raw_cache = params.get("use_game_cache")
        use_cache = True if raw_cache in (None, "") else str(raw_cache).strip().lower() not in ("0", "false", "no", "off")
        runtime = Runtime(context)
        return run_minimap_goto(
            runtime,
            island_id=str(params.get("island_id") or ""),
            target_x=tx,
            target_y=ty,
            target_world_xz=t_world_xz,
            target_cell=t_cell,
            standby_sec=standby,
            account_uid=str(params.get("account_uid") or ""),
            checkpoint_density=density,
            fixed_camera=fixed_cam,
            use_game_cache=use_cache,
        ).succeeded


__all__ = ["MinimapGotoAction", "MinimapGotoResult", "run_minimap_goto"]

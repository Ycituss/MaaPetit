"""三档移速（正常走 / 冲刺 / 慢走）与抗噪大角度转镜自动开图校准模块。

核心防呆：
- 走廊挑选严格校验中心与左右 `±clearance_cells`（默认 `±2` 格 = `±12px`）全部为纯平无跳跃低代价格，
  且远离已知树木/建筑坐标（`>= 22px`），杜绝 1 格擦边、撞树或踩矮崖误标极慢速。
- 若原地被果树/海滩夹住，自动在同连通纯平无跳跃域内寻找最近开阔平地并沿纯平 A* 迁址后标定。
- 冲刺 (`VK_LSHIFT`) 与慢走 (`VK_LCONTROL`) 均自动检测起步前是否已开启并互换纠正，且 `finally` 保证还原正常步速。
- 转镜灵敏度优先按角度（默认 `90°`）换算鼠标 px 而非写死 px，并严格限幅于物理合理域 `[0.02, 0.45]`；
  未实测过的 dpp 一律标 `dpp_source="default"`（另见 `island_cache.dpp_source_of`）。
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
import copy
import math
import time
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from obsyc.agent.img_types import Frame, MaskBool
from obsyc.agent.game_keys import Binding
from obsyc.agent.game_view import hud_roi
from obsyc.agent.task_control import TaskStopped, task_time

from ._panorama_spherical import clamp_reprobe_grid
from .models import GameWindowClosed
from .island_cache import (
    DEFAULT_CALIBRATION,
    DEG_PER_MOUSE_PX_MAX,
    DEG_PER_MOUSE_PX_MIN,
    default_calibration,
    dpp_source_of,
)
from .map_panorama import IslandPanoramaCache
from .map_session import MapViewSession
from .motion import SPRINT_GLOW_ROI, VK_LSHIFT
from .odometry import StallDetector, scene_motion
from .pose_fusion import locate_player_on_pano_detailed, reprobe_player_on_map
from .weighted_grid import TERRAIN_FLAT, WeightedTraversableGrid, weighted_astar_plan

VK_LCONTROL: int = 162
# 三档速度统一从 `DEFAULT_CALIBRATION` 派生，避免默认值在多个文件里各自为政（历史上 58/68/31
# 与 2.6/1.2 两套值并存过，且 slow/walk 的隐式比例与实测差 1.88 倍）。
DEFAULT_V_WALK_PX_S: float = float(DEFAULT_CALIBRATION["v_walk_px_s"])
DEFAULT_V_SPRINT_PX_S: float = float(DEFAULT_CALIBRATION["v_sprint_px_s"])
DEFAULT_V_SLOW_WALK_PX_S: float = float(DEFAULT_CALIBRATION["v_slow_walk_px_s"])
DEFAULT_DEG_PER_MOUSE_PX: float = float(DEFAULT_CALIBRATION["deg_per_mouse_px"])
DEFAULT_Y_SPEED_SCALE: float = 1.0
Y_SPEED_SCALE_MIN: float = 0.45
Y_SPEED_SCALE_MAX: float = 1.25
V_WALK_MIN_PX_S: float = 14.0
# 支持至 48 px/cell 精矫正底图（32 px/cell 步行实速 ~156 px/s；旧上限 140.0 会误杀合法标定）
V_WALK_MAX_PX_S: float = 260.0
V_SPRINT_MAX_PX_S: float = 380.0


def _angle_diff_deg(a: float, b: float) -> float:
    return ((float(b) - float(a) + 180.0) % 360.0) - 180.0


def _bearing_deg(ax: float, ay: float, bx: float, by: float) -> float:
    return math.degrees(math.atan2(float(bx) - float(ax), -(float(by) - float(ay)))) % 360.0


def _clamp_y_scale(raw: Any, default: float = 1.0) -> float:
    """南北/东西图面速度比的安全域（`0.45~1.25`），挡住 0/负/NaN 与离谱外推。"""
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return float(default)
    if not math.isfinite(val) or val <= 0.0:
        return float(default)
    return round(max(Y_SPEED_SCALE_MIN, min(Y_SPEED_SCALE_MAX, val)), 4)


def resolve_turn_mouse_dx(turn_mouse_dx: int, dpp: float) -> int:
    """`turn_mouse_dx<=0` 表示按当前转镜灵敏度自动配 90°（双轴联立需要两段近正交），否则用显式值。"""
    if int(turn_mouse_dx) > 0:
        return int(turn_mouse_dx)
    return int(round(90.0 / max(1e-4, float(dpp))))


def solve_axis_speeds(
    leg_a: tuple[float, float, float], leg_b: tuple[float, float, float], *,
    min_dist_px: float = 18.0, min_angle_sep_deg: float = 75.0, max_angle_sep_deg: float = 105.0,
    v_min: float = V_WALK_MIN_PX_S, v_max: float = V_WALK_MAX_PX_S,
) -> tuple[float, float] | None:
    """由两段近似正交的直走 leg 联立椭圆方程解出图面双轴速度 `(v_x, v_y)`。

    每段：`(Δx/t)²/v_x² + (Δy/t)²/v_y² = 1`（`t` 为实际步行秒数）。两段方向差必须接近正交
    （`75°~105°`）：夹角过小时第二段能量无法落到另一轴，方程组对另一轴分量几乎不可辨识，
    此时宁可返回 `None` 让调用方保留原有单轴标定，也不能拿病态解覆盖。

    返回 `None` 表示无法可靠解算（距离不足 / 方向差不够正交 / 矩阵奇异 / 速度越界）。
    """
    (dx1, dy1, t1), (dx2, dy2, t2) = leg_a, leg_b
    t1, t2 = max(0.20, float(t1)), max(0.20, float(t2))
    if math.hypot(float(dx1), float(dy1)) < float(min_dist_px):
        return None
    if math.hypot(float(dx2), float(dy2)) < float(min_dist_px):
        return None
    sep = abs(_angle_diff_deg(_bearing_deg(0.0, 0.0, dx1, dy1), _bearing_deg(0.0, 0.0, dx2, dy2)))
    if not (float(min_angle_sep_deg) <= sep <= float(max_angle_sep_deg)):
        return None
    u1, w1 = float(dx1) / t1, float(dy1) / t1
    u2, w2 = float(dx2) / t2, float(dy2) / t2
    a11, a12, a21, a22 = u1 * u1, w1 * w1, u2 * u2, w2 * w2
    det = a11 * a22 - a21 * a12
    scale = (a11 + a12) * (a21 + a22)
    if scale <= 0.0 or abs(det) < 0.05 * scale:
        return None
    inv_x2, inv_y2 = (a22 - a12) / det, (a11 - a21) / det
    if inv_x2 <= 0.0 or inv_y2 <= 0.0:
        return None
    v_x, v_y = 1.0 / math.sqrt(inv_x2), 1.0 / math.sqrt(inv_y2)
    if not (float(v_min) <= v_x <= float(v_max)) or not (float(v_min) <= v_y <= float(v_max)):
        return None
    if not (Y_SPEED_SCALE_MIN <= v_y / v_x <= Y_SPEED_SCALE_MAX):
        return None
    return (v_x, v_y)


def sample_sprint_glow_mean(frame: Frame | None, *, horizontal_scale: float = 1.0) -> float:
    """采样右下角冲刺图标光晕均值（用于记录夜间/高光下 HUD 可检测度）。"""
    if frame is None or getattr(frame, "ndim", 0) != 3 or getattr(frame, "size", 0) == 0:
        return 0.0
    rx, ry, rw, rh = hud_roi(SPRINT_GLOW_ROI, horizontal_scale)
    if frame.shape[0] < ry + rh or frame.shape[1] < rx + rw:
        return 0.0
    crop = frame[ry : ry + rh, rx : rx + rw]
    if crop.size == 0:
        return 0.0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    glow = (hsv[:, :, 0] >= 15) & (hsv[:, :, 0] <= 38) & (hsv[:, :, 1] >= 60) & (hsv[:, :, 2] >= 140)
    return float(np.mean(glow))


def sanitize_calibration_dict(cal: dict[str, Any] | None) -> dict[str, Any]:
    """清洗历史 `calibration.json` 中的劣质异常值（如 `v_walk=13.13 / deg_per_mouse_px=0.0645`）。"""
    out = default_calibration()
    out.setdefault("v_slow_walk_px_s", DEFAULT_V_SLOW_WALK_PX_S)
    if isinstance(cal, dict):
        out.update(copy.deepcopy(cal))

    def _f(key: str, default: float) -> float:
        try:
            v = float(out.get(key, default))
        except (TypeError, ValueError):
            return default
        return v if math.isfinite(v) else default

    vw = _f("v_walk_px_s", DEFAULT_V_WALK_PX_S)
    if not (V_WALK_MIN_PX_S <= vw <= V_WALK_MAX_PX_S):
        vw = DEFAULT_V_WALK_PX_S
    vs = _f("v_sprint_px_s", DEFAULT_V_SPRINT_PX_S)
    if vs <= vw * 1.05 or vs > V_SPRINT_MAX_PX_S:
        vs = round(vw * 1.4186, 3)
    # `online_anchor` 的冲刺段常混入起步突进（~90px/s），会把巡航均值抬高到走速 1.5×以上；
    # 这种短锚点样本不足以区分突进/巡航，回退 1.2× 交给 `sprint_burst` 模型补前段。
    if str(out.get("source") or "") == "online_anchor" and vs > vw * 1.4186:
        vs = round(vw * 1.2, 3)
    vsl = _f("v_slow_walk_px_s", DEFAULT_V_SLOW_WALK_PX_S)
    if vsl < 3.0 or vsl >= vw * 0.98:
        vsl = round(vw * 0.2931, 3)
    dpp = _f("deg_per_mouse_px", DEFAULT_DEG_PER_MOUSE_PX)
    if not (DEG_PER_MOUSE_PX_MIN <= dpp <= DEG_PER_MOUSE_PX_MAX):
        dpp = DEFAULT_DEG_PER_MOUSE_PX
        out["dpp_source"] = "default"
    else:
        # 传入侧已经带标记（`load_calibration` 已解出 `default`/`measured`）时以它为准；
        # 只给裸字典时才按数值反推，否则「跨岛先验值」会被误当成本岛实测值。
        out["dpp_source"] = dpp_source_of(
            dpp, explicit=(cal or {}).get("dpp_source") if isinstance(cal, dict) else "",
            calibrated=out.get("calibrated"),
        )
    ys = _f("y_speed_scale", DEFAULT_Y_SPEED_SCALE)
    if not (Y_SPEED_SCALE_MIN <= ys <= Y_SPEED_SCALE_MAX):
        ys = DEFAULT_Y_SPEED_SCALE
    # 双轴速度：`v_x` 是度规基准轴（缺省等同 `v_walk_px_s`），`v_y = v_x * y_speed_scale`；
    # 若已显式给出一对合法 (v_x, v_y)，就以它们归一 `y_speed_scale`，避开两处互相矛盾。
    v_x = _f("v_x", vw)
    if not (V_WALK_MIN_PX_S <= v_x <= V_WALK_MAX_PX_S):
        v_x = vw
    v_y = _f("v_y", v_x * ys)
    if not (Y_SPEED_SCALE_MIN * v_x <= v_y <= Y_SPEED_SCALE_MAX * v_x):
        v_y = v_x * ys
    ys = v_y / v_x
    out.update({
        "v_walk_px_s": round(vw, 3), "v_sprint_px_s": round(vs, 3),
        "v_slow_walk_px_s": round(vsl, 3), "deg_per_mouse_px": round(dpp, 5),
        "y_speed_scale": round(ys, 3), "v_x": round(v_x, 3), "v_y": round(v_y, 3),
    })
    return out


def _prepare_avoid_array(avoid_points: Sequence[tuple[float, float]], origin: tuple[float, float], max_r: float) -> NDArray[np.float64]:
    if not avoid_points:
        return np.empty((0, 2), dtype=np.float64)
    arr = np.asarray(avoid_points, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2:
        return np.empty((0, 2), dtype=np.float64)
    pts = arr[:, :2]
    keep = ((pts[:, 0] - float(origin[0])) ** 2 + (pts[:, 1] - float(origin[1])) ** 2) <= float(max_r) ** 2
    return pts[keep]


def measure_corridor_along_yaw(
    grid: WeightedTraversableGrid, start_xy: tuple[float, float], yaw_deg: float, *,
    max_dist_px: float = 200.0, clearance_cells: int = 2, max_cell_cost: float = 1.25,
    require_flat: bool = True, step_px: float = 3.0,
    avoid_points: Sequence[tuple[float, float]] | NDArray[np.float64] = (), avoid_radius_px: float = 22.0,
) -> tuple[float, float]:
    """沿指定罗盘航向度量安全宽走廊长度，返回 `(dist_px, min_avoid_dist_px)`。"""
    step, res, clr = max(1.0, float(step_px)), float(grid.resolution_px), max(0, int(clearance_cells))
    sx, sy, pw, ph = float(start_xy[0]), float(start_xy[1]), float(grid.pano_w), float(grid.pano_h)
    rad = math.radians(float(yaw_deg))
    ux, uy = math.sin(rad), -math.cos(rad)
    px, py = -uy, ux
    cost_arr, jump_arr, tc_arr, max_c = grid.cost, grid.jump_mask, grid.terrain_code, float(max_cell_cost)
    avoid_arr = (
        np.asarray(avoid_points, dtype=np.float64) if isinstance(avoid_points, np.ndarray)
        else _prepare_avoid_array(avoid_points, start_xy, float(max_dist_px) + float(avoid_radius_px) + 16.0)
    )
    av_r2, min_av2 = float(avoid_radius_px) ** 2, 1e12

    def _slice_ok(cx: float, cy: float, check_avoid: bool) -> bool:
        nonlocal min_av2
        if not (0.0 <= cx < pw and 0.0 <= cy < ph):
            return False
        for lat in range(-clr, clr + 1):
            lx, ly = cx + px * (lat * res), cy + py * (lat * res)
            if not (0.0 <= lx < pw and 0.0 <= ly < ph):
                return False
            gx, gy = grid.world_to_cell(lx, ly)
            cv = float(cost_arr[gy, gx])
            if not math.isfinite(cv) or jump_arr[gy, gx] > 0 or cv > max_c:
                return False
            if require_flat and int(tc_arr[gy, gx]) != TERRAIN_FLAT:
                return False
        if check_avoid and avoid_arr.shape[0] > 0:
            cur_min2 = float(np.min((avoid_arr[:, 0] - cx) ** 2 + (avoid_arr[:, 1] - cy) ** 2))
            if cur_min2 < av_r2:
                return False
            min_av2 = min(min_av2, cur_min2)
        return True

    if not _slice_ok(sx, sy, False):
        return (0.0, 0.0)
    dist = 0.0
    while dist + step <= float(max_dist_px):
        if not _slice_ok(sx + ux * (dist + step), sy + uy * (dist + step), True):
            break
        dist += step
    return (dist, math.sqrt(min_av2) if min_av2 < 1e11 else float(max_dist_px))


def find_open_calibration_corridor(
    grid: WeightedTraversableGrid, start_xy: tuple[float, float], *,
    min_dist_px: float = 90.0, max_dist_px: float = 200.0, clearance_cells: int = 2,
    max_cell_cost: float = 1.25, require_flat: bool = True, step_px: float = 3.0,
    avoid_points: Sequence[tuple[float, float]] = (), avoid_radius_px: float = 22.0,
) -> tuple[float, float] | None:
    """沿 16 个罗盘方向挑选满足 `±clearance_cells` 纯平无跳跃且避树/建筑的最优宽直道 `(yaw_deg, dist_px)`。"""
    avoid_arr = _prepare_avoid_array(avoid_points, start_xy, float(max_dist_px) + float(avoid_radius_px) + 16.0)
    best_key: tuple[float, float] | None = None
    best_out: tuple[float, float] | None = None
    for k in range(16):
        yaw = k * 22.5
        dist, min_av = measure_corridor_along_yaw(
            grid, start_xy, yaw, max_dist_px=max_dist_px, clearance_cells=clearance_cells,
            max_cell_cost=max_cell_cost, require_flat=require_flat, step_px=step_px,
            avoid_points=avoid_arr, avoid_radius_px=avoid_radius_px,
        )
        if best_key is None or (dist, min_av) > best_key:
            best_key, best_out = (dist, min_av), (yaw, dist)
    return None if (best_out is None or best_out[1] < float(min_dist_px)) else (round(best_out[0], 1), round(best_out[1], 2))


def _flat_no_jump_mask(grid: WeightedTraversableGrid, max_cell_cost: float = 1.25) -> MaskBool:
    return np.isfinite(grid.cost) & (grid.jump_mask == 0) & (grid.cost <= float(max_cell_cost)) & (grid.terrain_code == TERRAIN_FLAT)


def find_nearest_calibration_spot(
    grid: WeightedTraversableGrid, start_xy: tuple[float, float], *,
    min_corridor_px: float = 110.0, max_dist_px: float = 200.0, clearance_cells: int = 2,
    max_cell_cost: float = 1.25, avoid_points: Sequence[tuple[float, float]] = (),
    avoid_radius_px: float = 22.0, sample_stride_cells: int = 3,
) -> tuple[tuple[float, float], float, float] | None:
    """在与 `start_xy` 同一纯平无跳跃连通域内，寻找距起点最近且具 `>= min_corridor_px` 洁净直道的平地。"""
    flat_ok = _flat_no_jump_mask(grid, max_cell_cost=max_cell_cost)
    if not np.any(flat_ok):
        return None
    gh, gw = flat_ok.shape
    sx, sy = grid.world_to_cell(start_xy[0], start_xy[1])
    seed: tuple[int, int] | None = (sx, sy) if flat_ok[sy, sx] else None
    if seed is None:
        best_r = 999.0
        # 中心广场建筑框可达 8~14 格宽，放宽起始平地搜索半径至 16 格避免广场出发误报 no_open_los。
        for dy in range(-16, 17):
            for dx in range(-16, 17):
                nx, ny = sx + dx, sy + dy
                if 0 <= nx < gw and 0 <= ny < gh and flat_ok[ny, nx] and (d := math.hypot(dx, dy)) < best_r:
                    best_r, seed = d, (nx, ny)
    if seed is None:
        return None

    self_corr = find_open_calibration_corridor(
        grid, start_xy, min_dist_px=min_corridor_px, max_dist_px=max_dist_px, clearance_cells=clearance_cells,
        max_cell_cost=max_cell_cost, require_flat=True, avoid_points=avoid_points, avoid_radius_px=avoid_radius_px,
    )
    if self_corr is not None:
        return ((round(float(start_xy[0]), 2), round(float(start_xy[1]), 2)), self_corr[0], self_corr[1])

    # 4 连通确保不从斜角障碍夹缝穿行，与 A* 禁切角约束完全一致。
    _, cc_lbl = cv2.connectedComponents(flat_ok.astype(np.uint8), connectivity=4)
    comp = cc_lbl == int(cc_lbl[seed[1], seed[0]])
    dist_clear = cv2.distanceTransform(flat_ok.astype(np.uint8), cv2.DIST_L2, 5)
    stride = max(1, int(sample_stride_cells))
    ys, xs = np.where(comp & (dist_clear >= max(1.0, float(clearance_cells) + 0.25)))
    if xs.size == 0:
        return None
    cands = [
        (math.hypot(wx - float(start_xy[0]), wy - float(start_xy[1])), wx, wy)
        for gx, gy in zip(xs.tolist(), ys.tolist())
        if (gx % stride == 0 and gy % stride == 0) or (gx == seed[0] and gy == seed[1])
        for wx, wy in (grid.cell_to_world(gx, gy),)
    ]
    cands.sort(key=lambda item: item[0])
    for _, wx, wy in cands:
        corr = find_open_calibration_corridor(
            grid, (wx, wy), min_dist_px=min_corridor_px, max_dist_px=max_dist_px, clearance_cells=clearance_cells,
            max_cell_cost=max_cell_cost, require_flat=True, avoid_points=avoid_points, avoid_radius_px=avoid_radius_px,
        )
        if corr is not None:
            return ((round(wx, 2), round(wy, 2)), corr[0], corr[1])
    return None


def plan_flat_calibration_path(
    grid: WeightedTraversableGrid, start_xy: tuple[float, float], goal_xy: tuple[float, float], *,
    max_cell_cost: float = 1.25,
):
    """仅沿纯平无跳跃低代价格规划校准迁址路径（绝不跳跃翻崖或跨河）。"""
    flat_cost = np.where(_flat_no_jump_mask(grid, max_cell_cost), grid.cost, np.float32(np.inf)).astype(np.float32)
    flat_grid = WeightedTraversableGrid(
        cost=flat_cost, jump_mask=np.zeros_like(grid.jump_mask), terrain_code=grid.terrain_code.copy(),
        resolution_px=grid.resolution_px, pano_w=grid.pano_w, pano_h=grid.pano_h, origin_px=grid.origin_px,
    )
    return weighted_astar_plan(flat_grid, start_xy, goal_xy, simplify=True, snap_radius=16)


def _tap_vk(driver: Any, runtime: Any, vk: int, hold_s: float = 0.05) -> None:
    if callable(getattr(driver, "tap_key", None)):
        driver.tap_key(int(vk))
        return
    adapter = getattr(driver, "adapter", None)
    if adapter is not None and hasattr(adapter, "_down") and hasattr(adapter, "_up"):
        bind = Binding("key", int(vk))
        adapter._down(bind)
        try:
            runtime.sleep(hold_s)
        finally:
            adapter._up(bind)
        return
    ctrl = getattr(runtime, "controller", None)
    if ctrl is not None and callable(getattr(ctrl, "post_click_key", None)):
        ctrl.post_click_key(int(vk)).wait()
        runtime.sleep(hold_s)


def _turn_by_deg(driver: Any, runtime: Any, delta_deg: float, deg_per_px: float) -> None:
    rem, dpp = float(delta_deg), max(0.015, float(deg_per_px))
    for _ in range(24):
        if abs(rem) < 3.0 or getattr(runtime, "stopped", False):
            break
        step = int(round(max(-240.0, min(240.0, rem / dpp))))
        if step == 0:
            break
        driver.turn(step, 0)
        rem -= float(step) * dpp
        runtime.sleep(0.03)


def _walk_leg_guarded(
    runtime: Any, driver: Any, duration_s: float, sd: StallDetector, *,
    sprint_tap: bool = False, hold_vk: int | None = None,
) -> tuple[float, bool, float]:
    """直走 `W` 并周期喂帧给 `StallDetector`，支持可选点按冲刺或按住修饰键，返回 `(elapsed_s, stalled, sprint_glow_mean)`。"""
    prev_fr = runtime.capture()
    sd.reset(frame=prev_fr, now=0.0, reset_ticks=True)
    glows: list[float] = []
    elapsed, stalled = 0.0, False
    adapter = getattr(driver, "adapter", None)
    hold_bind = Binding("key", int(hold_vk)) if (hold_vk is not None and adapter is not None and hasattr(adapter, "_down") and hasattr(adapter, "_up")) else None
    if hold_bind is not None and adapter is not None:
        adapter._down(hold_bind)
    driver.move(1.0, 0.0)
    t_wall0 = task_time.monotonic()
    try:
        if sprint_tap and not getattr(runtime, "stopped", False):
            runtime.sleep(0.05)
            _tap_vk(driver, runtime, VK_LSHIFT, hold_s=0.04)
        while elapsed < float(duration_s) and not getattr(runtime, "stopped", False):
            dt = min(0.25, float(duration_s) - elapsed)
            runtime.sleep(dt)
            elapsed += dt
            cur_fr = runtime.capture()
            glows.append(sample_sprint_glow_mean(
                cur_fr, horizontal_scale=getattr(runtime, "capture_horizontal_scale", 1.0)
            ))
            if sd.record(scene_motion(prev_fr, cur_fr)):
                stalled = True
                break
            prev_fr = cur_fr
    finally:
        real_elapsed = max(0.0, task_time.monotonic() - t_wall0)
        driver.move(0.0, 0.0)
        if hold_bind is not None and adapter is not None:
            adapter._up(hold_bind)
    # 实机运行时计入截屏与帧差耗时（离线零休眠单测 real_elapsed≈0 时保留名义 elapsed）。
    eff_elapsed = real_elapsed if (real_elapsed >= max(0.05, elapsed * 0.5)) else elapsed
    return (eff_elapsed, stalled, float(np.mean(glows)) if glows else 0.0)


def _default_probe(
    map_session: MapViewSession, runtime: Any, pano_cache: IslandPanoramaCache, h_rect: Frame,
    self_name: str, planet_name: str | None, predicted_xy: tuple[float, float] | None, grid_rows: int, grid_cols: int,
) -> tuple[tuple[float, float], float, bool] | None:
    if callable(getattr(runtime, "swipe", None)):
        eff_r, eff_c = clamp_reprobe_grid(pano_cache.meta, grid_rows, grid_cols)
        anc = reprobe_player_on_map(
            runtime, pano_cache, h_rect, predicted_xy=predicted_xy, self_name=self_name or None,
            planet_name=planet_name, grid_rows=eff_r, grid_cols=eff_c, map_session=map_session,
        )
        return None if anc is None else ((anc.x, anc.y), anc.yaw_deg, bool(anc.yaw_known))
    with map_session.open(runtime) as mframe:
        if mframe is None:
            return None
        det = locate_player_on_pano_detailed(
            pano_cache, mframe, h_rect, ocr_fn=getattr(runtime, "ocr", None),
            self_name=self_name or None, planet_name=planet_name, min_conf=0.38,
        )
        return None if (det is None or det.pano_xy is None) else (det.pano_xy, det.yaw_deg, bool(det.yaw_known))


def _record_leg(
    legs: list[dict[str, Any]], log_fn: Callable[[str], None], name: str,
    p0: tuple[float, float], p1: tuple[float, float], elapsed_s: float, glow_mean: float,
    *, min_t: float = 0.30, extra: dict[str, Any] | None = None,
) -> tuple[float, float, float]:
    dist = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
    speed = dist / max(min_t, elapsed_s)
    brg = _bearing_deg(p0[0], p0[1], p1[0], p1[1])
    entry: dict[str, Any] = {
        "leg": name, "p0": [round(p0[0], 2), round(p0[1], 2)], "p1": [round(p1[0], 2), round(p1[1], 2)],
        "dist_px": round(dist, 2), "elapsed_s": round(elapsed_s, 3), "px_s": round(speed, 3),
        "bearing_deg": round(brg, 2), "sprint_glow_mean": round(glow_mean, 4),
    }
    if extra:
        entry.update(extra)
    legs.append(entry)
    log_fn(f"[cal][{name}] ({p0[0]:.1f},{p0[1]:.1f})->({p1[0]:.1f},{p1[1]:.1f}) d={dist:.1f}px t={elapsed_s:.2f}s v={speed:.2f}px/s brg={brg:.1f}° glow={glow_mean:.3f}")
    return (dist, speed, brg)


def run_multi_speed_calibration(
    runtime: Any, pano_cache: IslandPanoramaCache, grid: WeightedTraversableGrid, h_rect: Frame, *,
    map_session: MapViewSession, motion_driver: Any | None = None, self_name: str = "",
    planet_name: str | None = None, grid_rows: int = 4, grid_cols: int = 4,
    avoid_points: Sequence[tuple[float, float]] = (), allow_relocate: bool = True,
    min_corridor_px: float = 110.0, clearance_cells: int = 2, walk_sec: float = 1.4,
    sprint_sec: float = 1.2, slow_sec: float = 1.2, turn_mouse_dx: int = 0, turn_walk_sec: float = 1.2,
    stall_detector: StallDetector | None = None, base_calibration: dict[str, Any] | None = None,
    probe_fn: Callable[..., tuple[tuple[float, float], float, bool] | None] | None = None,
    debug_log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """执行三档移速（正常走 / 冲刺 / 慢走）+ 大角度位移夹角转镜的完整开图自动标定。"""
    cal = sanitize_calibration_dict(base_calibration)
    if self_name:
        cal["self_player_name"] = self_name
    legs: list[dict[str, Any]] = []
    _log = debug_log if debug_log is not None else (runtime.log if callable(getattr(runtime, "log", None)) else (lambda _m: None))

    def _fallback(reason: str) -> dict[str, Any]:
        cal.update({"calibrated": False, "source": "default", "fallback_reason": reason, "legs": legs})
        _log(f"[cal] 回退默认校准（reason={reason}）")
        return cal

    def _probe(pred_xy: tuple[float, float] | None = None) -> tuple[tuple[float, float], float, bool] | None:
        if probe_fn is not None:
            raw = probe_fn(predicted_xy=pred_xy)
            return None if raw is None else ((raw[0], float(raw[1]), bool(raw[2])) if len(raw) >= 3 else (raw[0], float(raw[1]), True))
        return _default_probe(map_session, runtime, pano_cache, h_rect, self_name, planet_name, pred_xy, grid_rows, grid_cols)

    if motion_driver is None or getattr(runtime, "stopped", False):
        return _fallback("no_driver_or_stopped")

    sd = stall_detector if stall_detector is not None else StallDetector(min_dt=0.20, threshold=1.5, max_ticks=2)
    # 东西向是度规基准轴（sx≡1）：南北速度比只取历史实测标定（无则 1.0），
    # 绝不再按 `y_stretch` 猜 0.74/1.0 硬编码——未重建旧图与已重建新图都会被猜反。
    y_scale_cal = _clamp_y_scale(cal.get("y_speed_scale", 1.0))

    def _to_ew_speed(speed: float, brg_deg: float) -> float:
        """把沿 `brg_deg` 测到的图面速度还原为东西基准速度：`v = v_meas / hypot(sinθ, sy·cosθ)`。"""
        if abs(y_scale_cal - 1.0) <= 1e-4:
            return speed
        rad = math.radians(float(brg_deg))
        ds = max(0.35, math.hypot(math.sin(rad), y_scale_cal * math.cos(rad)))
        return speed / ds

    walk_leg: tuple[float, float, float] | None = None
    turn_leg: tuple[float, float, float] | None = None

    dpp_work, slow_toggled, glow_w, glow_s = float(cal["deg_per_mouse_px"]), False, 0.0, 0.0
    if str(cal.get("dpp_source") or "") != "measured":
        _log(f"[cal] 当前 deg/px={dpp_work:.5f} 为未实测值（突变可达 2.2×），本次转镜的转向量将按它规划。")
    try:
        # (a) 选址与起步对齐
        p0 = _probe(None)
        if p0 is None:
            return _fallback("start_pose_lost")
        cur_xy, cur_yaw, cur_yk = p0
        corr = find_open_calibration_corridor(grid, cur_xy, min_dist_px=min_corridor_px, clearance_cells=clearance_cells, avoid_points=avoid_points)
        if corr is None and allow_relocate:
            spot = find_nearest_calibration_spot(grid, cur_xy, min_corridor_px=min_corridor_px, clearance_cells=clearance_cells, avoid_points=avoid_points)
            if spot is not None and (path := plan_flat_calibration_path(grid, cur_xy, spot[0])).reachable and path.waypoints:
                _log(f"[cal] 原地直道不足，沿纯平 A* 迁址至 ({spot[0][0]:.1f},{spot[0][1]:.1f})（{len(path.waypoints)} 路点）")
                if not cur_yk:
                    el_h, st_h, _ = _walk_leg_guarded(runtime, motion_driver, 0.45, sd)
                    runtime.sleep(0.15)
                    p_h = _probe(cur_xy)
                    if p_h is not None and not st_h and el_h >= 0.2:
                        if math.hypot(p_h[0][0] - cur_xy[0], p_h[0][1] - cur_xy[1]) >= 8.0:
                            cur_yaw, cur_yk = _bearing_deg(cur_xy[0], cur_xy[1], p_h[0][0], p_h[0][1]), True
                        cur_xy = p_h[0]
                for wp in path.waypoints[1:]:
                    if getattr(runtime, "stopped", False) or (rem_d := math.hypot(wp.x - cur_xy[0], wp.y - cur_xy[1])) < 8.0:
                        continue
                    seg_yaw = _bearing_deg(cur_xy[0], cur_xy[1], wp.x, wp.y)
                    _turn_by_deg(motion_driver, runtime, _angle_diff_deg(cur_yaw, seg_yaw), dpp_work)
                    cur_yaw = seg_yaw
                    _, st_r, _ = _walk_leg_guarded(runtime, motion_driver, max(0.25, min(3.5, rem_d / max(14.0, float(cal["v_walk_px_s"])))), sd)
                    cur_xy = (wp.x, wp.y)
                    if st_r:
                        break
                runtime.sleep(0.15)
                if (p_rel := _probe(spot[0])) is not None:
                    cur_xy, cur_yaw, cur_yk = p_rel
                corr = find_open_calibration_corridor(grid, cur_xy, min_dist_px=min_corridor_px * 0.85, clearance_cells=clearance_cells, avoid_points=avoid_points)
        if corr is None:
            return _fallback("no_open_corridor")
        corr_yaw, corr_dist = corr
        if not cur_yk:
            el_h, st_h, _ = _walk_leg_guarded(runtime, motion_driver, 0.45, sd)
            runtime.sleep(0.15)
            p_h = _probe(cur_xy)
            if p_h is None or st_h:
                return _fallback("heading_probe_failed")
            if math.hypot(p_h[0][0] - cur_xy[0], p_h[0][1] - cur_xy[1]) >= 8.0:
                cur_yaw, cur_yk = _bearing_deg(cur_xy[0], cur_xy[1], p_h[0][0], p_h[0][1]), True
            cur_xy = p_h[0]
            if (c2 := find_open_calibration_corridor(grid, cur_xy, min_dist_px=min_corridor_px * 0.75, clearance_cells=clearance_cells, avoid_points=avoid_points)) is not None:
                corr_yaw, corr_dist = c2
        _turn_by_deg(motion_driver, runtime, _angle_diff_deg(cur_yaw, corr_yaw), dpp_work)
        motion_driver.release_all()
        runtime.sleep(0.15)

        # (b) 正常走步实测
        p_w0 = _probe(cur_xy)
        if p_w0 is None:
            return _fallback("walk_start_lost")
        el_w, st_w, glow_w = _walk_leg_guarded(runtime, motion_driver, walk_sec, sd)
        motion_driver.release_all()
        runtime.sleep(0.42)
        if st_w or el_w < 0.35 or getattr(runtime, "stopped", False):
            return _fallback("walk_stalled" if st_w else "interrupted")
        p_w1 = _probe(p_w0[0])
        if p_w1 is None:
            return _fallback("walk_end_lost")
        dist_w, v_walk_raw, bearing_w = _record_leg(legs, _log, "walk", p_w0[0], p_w1[0], el_w, glow_w, min_t=0.35)
        v_walk = _to_ew_speed(v_walk_raw, bearing_w)
        # 段 1 的图面位移向量（用于后面与转镜后段 2 联立解双轴）。
        walk_leg = (p_w1[0][0] - p_w0[0][0], p_w1[0][1] - p_w0[0][1], el_w)
        if dist_w < 6.0 or not (4.0 <= v_walk <= 220.0):
            return _fallback("walk_speed_invalid")
        cur_xy, cur_yaw, cur_yk = p_w1
        last_brg, last_dist, active_dir = bearing_w, dist_w, bearing_w

        # (c) 跑步/冲刺实测（剩余直道不足则掉头 180° 折返同一走廊）
        if measure_corridor_along_yaw(grid, cur_xy, active_dir, max_dist_px=200.0, clearance_cells=clearance_cells, avoid_points=avoid_points)[0] < max(75.0, v_walk * sprint_sec * 1.45):
            _turn_by_deg(motion_driver, runtime, 180.0, dpp_work)
            active_dir, last_dist = (active_dir + 180.0) % 360.0, 0.0
            runtime.sleep(0.10)
        el_s, st_s, glow_s = _walk_leg_guarded(runtime, motion_driver, sprint_sec, sd, sprint_tap=True)
        motion_driver.release_all()
        runtime.sleep(0.42)
        # sprint/walk = 1.4186（4.148 / 2.924）；旧的 1.45 会让兜底值高估 2.2%。
        v_sprint = round(v_walk * 1.4186, 3)
        if not st_s and el_s >= 0.30 and not getattr(runtime, "stopped", False) and (p_s1 := _probe(cur_xy)) is not None:
            dist_s, v_s_raw, brg_s = _record_leg(legs, _log, "sprint", cur_xy, p_s1[0], el_s, glow_s)
            v_s_meas = _to_ew_speed(v_s_raw, brg_s)
            if dist_s >= 8.0 and 10.0 <= v_s_meas <= 220.0:
                if v_s_meas < v_walk * 0.90:
                    # 起步前冲刺已开启，按 LShift 反而关掉了冲刺 -> 互换确保 v_sprint > v_walk。
                    v_walk, v_sprint, glow_w, glow_s = v_s_meas, v_walk, glow_s, glow_w
                    _log(f"[cal][sprint] 起步前冲刺已开启，自动互换 walk={v_walk:.2f} / sprint={v_sprint:.2f}")
                elif v_s_meas >= v_walk * 1.12:
                    v_sprint = v_s_meas
                else:
                    # 点按 LShift 移速几乎未变：补测按住 LShift，兼容长按冲刺键位配置。
                    if measure_corridor_along_yaw(grid, p_s1[0], brg_s, max_dist_px=200.0, clearance_cells=clearance_cells, avoid_points=avoid_points)[0] < max(75.0, v_walk * sprint_sec * 1.4186):
                        _turn_by_deg(motion_driver, runtime, 180.0, dpp_work)
                        runtime.sleep(0.10)
                    el_sh, st_sh, glow_sh = _walk_leg_guarded(runtime, motion_driver, sprint_sec, sd, hold_vk=VK_LSHIFT)
                    motion_driver.release_all()
                    runtime.sleep(0.42)
                    if not st_sh and el_sh >= 0.30 and not getattr(runtime, "stopped", False) and (p_sh1 := _probe(p_s1[0])) is not None:
                        dist_sh, v_sh_raw, brg_sh = _record_leg(legs, _log, "sprint_hold", p_s1[0], p_sh1[0], el_sh, glow_sh)
                        v_sh_meas = _to_ew_speed(v_sh_raw, brg_sh)
                        if dist_sh >= 8.0 and v_sh_meas > v_walk * 1.12 and v_sh_meas <= 220.0:
                            v_sprint, glow_s = v_sh_meas, glow_sh
                        p_s1, brg_s, dist_s = p_sh1, brg_sh, dist_sh
                    else:
                        v_sprint = v_s_meas
            cur_xy, cur_yaw, cur_yk, active_dir = p_s1[0], p_s1[1], p_s1[2], brg_s
            if dist_s >= 18.0:
                last_brg, last_dist = brg_s, dist_s

        # (d) 慢走实测（LCtrl 切换，finally 确保还原正常走速）
        if measure_corridor_along_yaw(grid, cur_xy, active_dir, max_dist_px=200.0, clearance_cells=clearance_cells, avoid_points=avoid_points)[0] < max(55.0, v_walk * slow_sec):
            _turn_by_deg(motion_driver, runtime, 180.0, dpp_work)
            active_dir, last_dist = (active_dir + 180.0) % 360.0, 0.0
            runtime.sleep(0.10)
        _tap_vk(motion_driver, runtime, VK_LCONTROL, hold_s=0.05)
        slow_toggled = True
        runtime.sleep(0.08)
        el_sl, st_sl, glow_sl = _walk_leg_guarded(runtime, motion_driver, slow_sec, sd)
        motion_driver.release_all()
        runtime.sleep(0.42)
        # slow/walk = 0.2931（0.857 / 2.924）；旧的 0.55 高估了 1.88 倍。
        v_slow = round(v_walk * 0.2931, 3)
        if not st_sl and el_sl >= 0.30 and not getattr(runtime, "stopped", False) and (p_sl1 := _probe(cur_xy)) is not None:
            dist_sl, v_sl_raw, brg_sl = _record_leg(legs, _log, "slow_walk", cur_xy, p_sl1[0], el_sl, glow_sl)
            v_sl_meas = _to_ew_speed(v_sl_raw, brg_sl)
            if dist_sl >= 4.0 and 3.0 <= v_sl_meas <= 140.0:
                if v_sl_meas > v_walk * 1.15:
                    # 起步前手动开着慢走，按 LCtrl 反而回到正常走速 -> 互换并不再按 LCtrl 保持正常步速！
                    v_walk, v_slow, slow_toggled = v_sl_meas, v_walk, False
                    _log(f"[cal][slow] 起步前已处慢走态，自动互换 walk={v_walk:.2f} / slow={v_slow:.2f} 并保持正常步速")
                else:
                    v_slow = v_sl_meas
            cur_xy, cur_yaw, cur_yk, active_dir = p_sl1[0], p_sl1[1], p_sl1[2], brg_sl
            if dist_sl >= 18.0:
                last_brg, last_dist = brg_sl, dist_sl
        if slow_toggled:
            _tap_vk(motion_driver, runtime, VK_LCONTROL, hold_s=0.05)
            slow_toggled = False
            runtime.sleep(0.08)

        # (e) 抗噪大角度转镜标定（默认按 dpp 自动配 90°，让段 1/段 2 近正交；显式值优先）
        dpp_est = DEFAULT_DEG_PER_MOUSE_PX
        tdx = resolve_turn_mouse_dx(turn_mouse_dx, dpp_work)
        if abs(tdx) >= 60 and float(turn_walk_sec) > 0.0 and not getattr(runtime, "stopped", False):
            cp = measure_corridor_along_yaw(grid, cur_xy, (active_dir + float(tdx) * dpp_work) % 360.0, max_dist_px=150.0, clearance_cells=max(1, clearance_cells - 1), avoid_points=avoid_points)[0]
            cn = measure_corridor_along_yaw(grid, cur_xy, (active_dir - float(tdx) * dpp_work) % 360.0, max_dist_px=150.0, clearance_cells=max(1, clearance_cells - 1), avoid_points=avoid_points)[0]
            eff_tdx = -tdx if (cp < 35.0 and cn > cp + 20.0) else tdx
            p_t0_xy, yaw_t0, yk_t0 = cur_xy, cur_yaw, cur_yk
            if abs(eff_tdx) <= 360:
                motion_driver.turn(eff_tdx, 0)
            else:
                rem_t = int(eff_tdx)
                while rem_t != 0 and not getattr(runtime, "stopped", False):
                    st_t0 = max(-240, min(240, rem_t))
                    motion_driver.turn(st_t0, 0)
                    rem_t -= st_t0
                    runtime.sleep(0.03)
            runtime.sleep(0.12)
            el_t, st_t, glow_t = _walk_leg_guarded(runtime, motion_driver, turn_walk_sec, sd)
            motion_driver.release_all()
            runtime.sleep(0.42)
            if not st_t and el_t >= 0.20 and not getattr(runtime, "stopped", False) and (p_t1 := _probe(p_t0_xy)) is not None:
                dist_t, _, brg_t = _record_leg(legs, _log, "turn", p_t0_xy, p_t1[0], el_t, glow_t, min_t=0.20, extra={"turn_dx": eff_tdx})
                turn_leg = (p_t1[0][0] - p_t0_xy[0], p_t1[0][1] - p_t0_xy[1], el_t)
                signed_dyaw = _angle_diff_deg(last_brg, brg_t) if (last_dist >= 18.0 and dist_t >= 18.0) else (_angle_diff_deg(yaw_t0, p_t1[1]) if (yk_t0 and p_t1[2]) else 0.0)
                if signed_dyaw * float(eff_tdx) > 0.0 and abs(signed_dyaw) >= 12.0:
                    cand_dpp = abs(signed_dyaw) / float(abs(eff_tdx))
                    if DEG_PER_MOUSE_PX_MIN <= cand_dpp <= DEG_PER_MOUSE_PX_MAX:
                        dpp_est = round(cand_dpp, 5)
                _log(
                    f"[cal][turn] dx={eff_tdx} brg={last_brg:.1f}°->{brg_t:.1f}° arrow={yaw_t0:.1f}°->{p_t1[1]:.1f}° "
                    f"dyaw={signed_dyaw:+.1f}° (sign={'OK' if signed_dyaw * float(eff_tdx) > 0 else 'INVERTED'}) -> dpp={dpp_est:.5f}"
                )
                # (f) 正交双段联立解 (v_x, v_y)：段 1 与转镜后段 2 方向差太小时不可辨识，
                # 宁保留段 1 的单轴值也不拿病态解覆盖标定（失败即保留旧标定）。
                solved = None if (walk_leg is None or turn_leg is None) else solve_axis_speeds(walk_leg, turn_leg)
                if solved is None:
                    _log(
                        f"[cal][axis] 双段方向差不足以解双轴（段1={walk_leg}，段2={turn_leg}），保留单轴标定 v={v_walk:.2f}px/s sy={y_scale_cal:.3f}"
                    )
                else:
                    v_x_solved, v_y_solved = solved
                    y_scale_cal = _clamp_y_scale(v_y_solved / v_x_solved)
                    v_walk = round(v_x_solved, 3)
                    _log(f"[cal][axis] 正交双段联立解 v_x={v_x_solved:.2f} v_y={v_y_solved:.2f} px/s -> sy={y_scale_cal:.3f}")
    finally:
        try:
            if slow_toggled and not getattr(runtime, "stopped", False):
                try:
                    _tap_vk(motion_driver, runtime, VK_LCONTROL, hold_s=0.05)
                except (TaskStopped, GameWindowClosed):
                    raise
                except Exception:
                    pass
        finally:
            motion_driver.release_all()

    if not (V_WALK_MIN_PX_S <= v_walk <= V_WALK_MAX_PX_S):
        return _fallback("speed_out_of_range")
    raw_out = {
        **cal, "v_walk_px_s": round(v_walk, 3), "v_sprint_px_s": round(v_sprint, 3),
        "v_slow_walk_px_s": round(v_slow, 3),
        # 本次转镜未拿到有效 dpp 样本时保留传入值：拿默认常量覆盖掉本岛已实测/先验的 dpp 会直接
        # 把底图尺度重新拉回错位，是比「没标定」更坏的回归。
        "deg_per_mouse_px": round(dpp_est, 5) if abs(dpp_est - DEFAULT_DEG_PER_MOUSE_PX) > 1e-6 else round(float(cal["deg_per_mouse_px"]), 5),
        "dpp_source": "measured" if abs(dpp_est - DEFAULT_DEG_PER_MOUSE_PX) > 1e-6 else str(cal.get("dpp_source") or "default"),
        "y_speed_scale": round(y_scale_cal, 3),
        "v_x": round(v_walk, 3), "v_y": round(v_walk * y_scale_cal, 3),
        "sprint_hud_detectable": bool(glow_s >= 0.08 and (glow_s - glow_w) >= 0.04),
        "corridor_dist_px": round(float(corr_dist), 2), "legs": legs,
        "calibrated": True, "source": "multi_speed_auto",
    }
    raw_out.pop("fallback_reason", None)
    return sanitize_calibration_dict(raw_out)


__all__ = [
    "DEG_PER_MOUSE_PX_MAX", "DEG_PER_MOUSE_PX_MIN", "VK_LCONTROL",
    "find_nearest_calibration_spot", "find_open_calibration_corridor",
    "measure_corridor_along_yaw", "plan_flat_calibration_path",
    "run_multi_speed_calibration", "sample_sprint_glow_mean", "sanitize_calibration_dict", "solve_axis_speeds",
]

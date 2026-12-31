"""纯视觉多源融合定位器（`PoseEstimator2D`）与定向 `M` 图闭环纠偏。

坐标系约定（与 `player_locator.py` / `beacon_nav.py` 严格一致）：
- 正北透视拉正全景坐标：`+x` 为东、`+y` 为南、`-y` 为北；`yaw_deg ∈ [0, 360)` 顺时针递增（`0°=北 -y, 90°=东 +x`）。
- 鼠标水平增量 `dx_mouse > 0` 为顺时针右转（`yaw_deg` 增大）。
- 低纹理雪地 VO 失配时 `last_confidence=0`，平滑退回运动学并加速放大 `sigma_xy`，绝不把失配零位移
  误当撞墙卡死；仅在有纹理静止（`last_confidence >= min_vo_confidence`）触发 `stalled/hard_stalled` 时抑制前进。
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Any

from obsyc.agent.game_view import click_hud, horizontal_scale_of, unsquash_x
from obsyc.agent.img_types import Frame
from obsyc.agent.task_control import TaskStopped
from ._pose_reprobe import (
    DetailedPanoLocate, _strip_player_mask, _tile_preproc, locate_player_on_pano_720p, locate_player_on_pano_detailed,
)
from .island_cache import DEFAULT_CALIBRATION, dpp_source_of
from .map_panorama import IslandPanoramaCache, MAP_ZOOM_IN_PT, MAP_ZOOM_OUT_PT
from .map_session import MapViewSession, _settle_center_roi
from .metric_field import MetricField
from .models import CoordinateMapper, GameWindowClosed
from .odometry import VisualOdometry2D
from .player_locator import build_spiral_offsets, compute_directed_swipes, locate_player_adaptive  # 兼容旧测试/外部 patch

# 与 `island_cache.DEFAULT_CALIBRATION` 同源，避免又一份 0.046 常量分叉。
_DPP_DEFAULT: float = float(DEFAULT_CALIBRATION["deg_per_mouse_px"])


def _wrap_deg(deg: float) -> float:
    val = float(deg) % 360.0
    return 0.0 if abs(val - 360.0) < 1e-6 else val


def _angle_diff_deg(start_deg: float, end_deg: float) -> float:
    return ((float(end_deg) - float(start_deg) + 180.0) % 360.0) - 180.0


def rotate_camera_delta_to_north(cam_forward: float, cam_right: float, yaw_deg: float) -> tuple[float, float]:
    """将相机系 `(cam_forward, cam_right)` 位移按 `R(yaw_deg)` 旋转至正北全景 `(dx, dy)`。"""
    rad = math.radians(float(yaw_deg))
    s, c = math.sin(rad), math.cos(rad)
    return (float(cam_forward) * s + float(cam_right) * c, -float(cam_forward) * c + float(cam_right) * s)


@dataclass
class PoseConfig:
    """融合定位、软锚定防误吸、在线 EMA 标定与事件驱动纠偏参数。"""

    # 与 island_cache.DEFAULT_CALIBRATION 同源（walk 2.924 / sprint 4.148 / slow 0.857 m/s）。
    # burst 保留 sprint × 1.2：实测 sprint 段 p90 达 4.37 m/s、峰值 4.6~5.0，起步突进确实存在但不应夸张。
    v_walk_px_s: float = 77.97
    v_sprint_px_s: float = 110.61
    v_sprint_burst_px_s: float = 132.73
    sprint_burst_sec: float = 0.85
    v_slow_walk_px_s: float = 22.85
    # 与 `island_cache.DEFAULT_CALIBRATION` 同源：三处各自为政的 0.046/0.18 默认值是 B1 的温床。
    deg_per_mouse_px: float = _DPP_DEFAULT
    y_speed_scale: float = 1.0
    max_vo_weight: float = 0.85
    min_vo_confidence: float = 0.12
    sigma_xy_init: float = 2.0
    # M 图橙三角 yaw 实测 σ=5°（150-210px² 尺度，p90≤5°）；旧的 3.0 反而比观测本身还自信。
    sigma_yaw_init: float = 5.0
    sigma_xy_floor: float = 1.5
    sigma_yaw_floor: float = 2.0
    sigma_xy_per_px: float = 0.06
    sigma_xy_low_tex_mult: float = 2.2
    sigma_xy_per_sec: float = 0.15
    sigma_yaw_per_deg: float = 0.08
    sigma_yaw_per_sec: float = 0.35
    tile_px: float = 10.0
    sigma_reprobe_thresh: float = 13.0
    sigma_yaw_thresh: float = 18.0
    trees_per_reprobe: int = 5
    min_reprobe_cooldown_sec: float = 4.0
    emergency_reprobe_cooldown_sec: float = 0.0
    zero_periodic_reprobe: bool = False
    checkpoint_density: str = "medium"
    soft_anchor_neighbor_ratio: float = 0.45
    min_snap_tol_px: float = 8.0
    online_cal_ema: float = 0.25
    online_cal_min_dist_px: float = 30.0
    online_cal_min_mouse_dx: float = 60.0
    online_cal_max_ratio_err: float = 0.55
    dpp_source: str = ""
    dpp_turn_reprobe_deg: float = 20.0
    _base_sigma_yaw_per_deg: float = 0.08

    def __post_init__(self) -> None:
        """未实测 dpp 时按「累计绝对转角」反推航向不确定度传播率（B3：不再按每度误差，而是转满 `dpp_turn_reprobe_deg` 度就重定位）。

        σ_yaw² = σ_anchor² + (ε·θ)² ⇒ 门限对应的绝对转角 θ = √(σ_thresh²−σ_anchor²)/ε；反过来 ε =
        √(σ_thresh²−σ_anchor²)/θ_reprobe（默认 18°/5°/20° → 0.87），用配置值推导，改阈值不会让重定位失效。"""
        self._base_sigma_yaw_per_deg = float(self.sigma_yaw_per_deg)
        self.dpp_source = self.dpp_source or dpp_source_of(self.deg_per_mouse_px, calibrated=True)
        if self.dpp_source != "measured":
            gap = max(0.0, float(self.sigma_yaw_thresh) ** 2 - float(self.sigma_yaw_init) ** 2) ** 0.5
            self.sigma_yaw_per_deg = max(float(self.sigma_yaw_per_deg), gap / max(1.0, float(self.dpp_turn_reprobe_deg)))


@dataclass(frozen=True)
class PoseEstimate:
    """实时位姿快照（正北透视拉正全景坐标，可选附带世界三维 `(x, y, z)` 与格/高程信息）。"""

    x: float
    y: float
    yaw_deg: float
    sigma_xy: float
    sigma_yaw: float
    confidence: float
    source: str
    yaw_known: bool = True
    z: float | None = None
    z_source: str = "none"
    world_xyz: tuple[float, float, float | None] | None = None
    grid_cell: tuple[int, int] | None = None
    world_grid_xy: tuple[int, int] | None = None
    elevation_tier: int | None = None
    calibration_mode: str = ""

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "x": round(float(self.x), 2), "y": round(float(self.y), 2), "yaw_deg": round(float(self.yaw_deg), 2),
            "sigma_xy": round(float(self.sigma_xy), 2), "sigma_yaw": round(float(self.sigma_yaw), 2),
            "confidence": round(float(self.confidence), 3), "source": str(self.source), "yaw_known": bool(self.yaw_known),
        }
        if self.z is not None:
            out["z"] = round(float(self.z), 3)
        if self.z_source and self.z_source != "none":
            out["z_source"] = str(self.z_source)
        if self.world_xyz is not None:
            out["world_xyz"] = [
                round(float(self.world_xyz[0]), 3),
                round(float(self.world_xyz[1]), 3),
                round(float(self.world_xyz[2]), 3) if self.world_xyz[2] is not None else None,
            ]
        if self.grid_cell is not None:
            out["grid_cell"] = [int(self.grid_cell[0]), int(self.grid_cell[1])]
        if self.world_grid_xy is not None:
            out["world_grid_xy"] = [int(self.world_grid_xy[0]), int(self.world_grid_xy[1])]
        if self.elevation_tier is not None:
            out["elevation_tier"] = int(self.elevation_tier)
        if self.calibration_mode:
            out["calibration_mode"] = str(self.calibration_mode)
        return out


@dataclass(frozen=True)
class ReprobeDecision:
    """事件驱动 `M` 图闭环纠偏调度判定结果。"""

    should_reprobe: bool
    reason: str = ""
    forced: bool = False


@dataclass(frozen=True)
class PlayerMapAnchor:
    """单次 `M` 图闭环纠偏返回的 3-DOF 世界锚点（向后兼容扩展自适应定位与三维世界坐标信息）。"""

    x: float
    y: float
    yaw_deg: float
    confidence: float
    swipes_used: int = 0
    used_spiral: bool = False
    frame_xy: tuple[float, float] = (0.0, 0.0)
    yaw_known: bool = True
    source: str = "arrow"
    discovered_name: str = ""
    ambiguous: bool = False
    candidates_pano: tuple[tuple[str, float, float], ...] = ()
    z: float | None = None
    z_source: str = "none"
    world_xyz: tuple[float, float, float | None] | None = None
    grid_cell: tuple[int, int] | None = None
    world_grid_xy: tuple[int, int] | None = None
    elevation_tier: int | None = None
    calibration_mode: str = ""


class PoseEstimator2D:
    """运动学 + `VisualOdometry2D` + 树点软锚定 + `M` 图硬锚定多源融合定位器。"""

    def __init__(
        self, *, x: float = 0.0, y: float = 0.0, yaw_deg: float = 0.0,
        config: PoseConfig | None = None, odometry: VisualOdometry2D | None = None, clock_fn: Any = time.monotonic,
        metric: MetricField | None = None,
        yaw_known: bool = False,
        coord_mapper: CoordinateMapper | None = None,
    ) -> None:
        self.config = config if config is not None else PoseConfig()
        # 度规场是「物理等距空间 ↔ 图面像素」的唯一权威：标定得到的东西向速度是度规基准（sx≡1），南北向图面速度比落到 sy。
        self.field = metric if metric is not None else MetricField(1.0, float(self.config.y_speed_scale))
        self.odometry, self._clock = odometry, clock_fn
        self._coord_mapper: CoordinateMapper | None = coord_mapper
        self.x, self.y, self.yaw_deg = float(x), float(y), _wrap_deg(yaw_deg)
        self.z: float | None = None
        self.z_source: str = "none"
        self.world_xyz: tuple[float, float, float | None] | None = None
        self.grid_cell: tuple[int, int] | None = None
        self.world_grid_xy: tuple[int, int] | None = None
        self.elevation_tier: int | None = None
        self.calibration_mode: str = ""
        self.yaw_known = bool(yaw_known)
        self.sigma_xy = float(self.config.sigma_xy_init)
        self.sigma_yaw = float(self.config.sigma_yaw_init)
        self.confidence, self.source = 1.0, "init"
        self.trees_since_anchor, self.last_vo_weight = 0, 0.0
        self.camera_locked: bool = False
        self.last_yaw_inferred: bool = False
        self.last_online_cal_updated: bool = False
        self.last_speed_cal_updated: bool = False
        # dpp 来源与跨镜「连续一致」计数：后者的作用域必须跨多次锤点，不能随 `_reset_online_accumulators` 清零。
        self.dpp_source, self._cal_cand, self._cal_hits = str(self.config.dpp_source or "default"), 0.0, 0
        self._anchor_xy: tuple[float, float] | None = None
        self._anchor_yaw: float | None = None
        self._last_anchor_at: float | None = None
        self._last_reprobe_attempt_at: float | None = None
        self._reset_online_accumulators()
        self._reset_vo_window()
        self._refresh_xyz()

    def set_coordinate_mapper(self, coord_mapper: CoordinateMapper | None) -> None:
        """注入或替换坐标映射器，并立即刷新当前位姿对应的 `(x, y, z)` 与格坐标。"""
        self._coord_mapper = coord_mapper
        self._refresh_xyz()

    def _refresh_xyz(self) -> None:
        if self._coord_mapper is None:
            return
        pos3d = self._coord_mapper.pano_to_position3d(
            self.x, self.y, yaw_deg=self.yaw_deg, yaw_known=self.yaw_known,
            calibration_mode=self.calibration_mode, source=self.source, confidence=self.confidence,
        )
        self.z = pos3d.z
        self.z_source = pos3d.z_source
        self.world_xyz = pos3d.xyz
        self.grid_cell = pos3d.grid_cell
        self.world_grid_xy = pos3d.world_grid_xy
        self.elevation_tier = pos3d.elevation_tier

    @property
    def last_anchor_at(self) -> float | None:
        return self._last_anchor_at

    def mark_reprobe_attempt(self, now_sec: float | None = None) -> None:
        """记录一次开图重定位尝试时间，防止失败或被门控拒绝后在下一拍立刻死循环重开地图。"""
        self._last_reprobe_attempt_at = float(self._clock() if now_sec is None else now_sec)

    def _reset_online_accumulators(self) -> None:
        self._walk_sec = self._sprint_sec = self._walk_after_turn_px = 0.0
        self._sprint_cruise_sec = self._sprint_burst_sec = 0.0
        self._cmd_dx = self._cmd_dy = self._cmd_path_len = self._cmd_fwd_len = 0.0
        self._net_mouse_dx = self._abs_mouse_dx = self._walk_dyaw_deg = self._post_walk_dyaw_deg = 0.0
        self._had_stall = False

    def _reset_vo_window(self) -> None:
        # 累计自上次 VO 真正配准采样以来的运动学增量，避免 min_dt 节流跨多拍时只扣单拍导致双算或撞墙撤不回。
        self._win_pred_dx = self._win_pred_dy = self._win_pred_dyaw = 0.0
        self._win_has_pred = False

    def lock_camera(self, locked: bool = True) -> None:
        """锁定/解锁相机航向；锁定态 `predict_motion` 忽略鼠标增量，只允许显式解锁后转镜。"""
        self.camera_locked = bool(locked)

    def unlock_camera(self) -> None:
        self.lock_camera(False)

    def snapshot(self) -> PoseEstimate:
        return PoseEstimate(
            self.x, self.y, self.yaw_deg, self.sigma_xy, self.sigma_yaw, self.confidence, self.source,
            yaw_known=self.yaw_known, z=self.z, z_source=self.z_source, world_xyz=self.world_xyz,
            grid_cell=self.grid_cell, world_grid_xy=self.world_grid_xy,
            elevation_tier=self.elevation_tier, calibration_mode=self.calibration_mode,
        )

    def calibration_dict(self) -> dict[str, Any]:
        c, f = self.config, self.field
        # 双轴图面速度（px/s）：v_x 为度规基准轴，v_y = v_x * sy；供 `MetricField.from_meta` 与离线实验直接读取。
        return {
            "v_walk_px_s": round(float(c.v_walk_px_s), 3), "v_sprint_px_s": round(float(c.v_sprint_px_s), 3),
            "v_slow_walk_px_s": round(float(c.v_slow_walk_px_s), 3), "deg_per_mouse_px": round(float(c.deg_per_mouse_px), 5),
            "y_speed_scale": round(float(f.sy) / float(f.sx), 3), "dpp_source": self.dpp_source,
            "v_x": round(float(c.v_walk_px_s) * float(f.sx), 3), "v_y": round(float(c.v_walk_px_s) * float(f.sy), 3),
        }

    def predict_motion(
        self, dt: float, *, move_forward: float = 0.0, move_right: float = 0.0,
        sprinting: bool = False, dx_mouse: float = 0.0, sprint_age_s: float | None = None,
        now_sec: float | None = None,
    ) -> tuple[float, float, float]:
        """按转镜增量与相机系移动指令推进正北位姿与不确定度，支持两段式冲刺（起步突进 + 巡航稳态）。"""
        dt_s = max(0.0, float(dt))
        # 行走锁视角：相机锁定后鼠标增量不得再改 yaw，否则“转向后直走”会被手抖/回正污染。
        mdx = 0.0 if self.camera_locked else float(dx_mouse)
        dyaw = mdx * float(self.config.deg_per_mouse_px)
        self.yaw_deg = _wrap_deg(self.yaw_deg + dyaw)

        fwd, rgt = float(move_forward), float(move_right)
        mag = math.hypot(fwd, rgt)
        if mag > 1.0:
            # 对角同时按住 W+D 时归一化，避免合成速度虚增 sqrt(2) 倍。
            fwd, rgt, mag = fwd / mag, rgt / mag, 1.0

        if sprinting and sprint_age_s is not None and dt_s > 1e-6:
            # 实测冲刺前 ~0.85s 存在一次性起步突进，之后回落巡航稳态，按持续时长分段积分防止长跑红点过冲。
            age, burst_len = max(0.0, float(sprint_age_s)), max(0.0, float(self.config.sprint_burst_sec))
            v_cruise, v_burst = float(self.config.v_sprint_px_s), max(float(self.config.v_sprint_px_s), float(self.config.v_sprint_burst_px_s))
            dt_burst = max(0.0, min(dt_s, burst_len - age))
            dt_cruise = max(0.0, dt_s - dt_burst)
            speed = (dt_burst * v_burst + dt_cruise * v_cruise) / dt_s
        else:
            dt_burst = dt_cruise = 0.0
            speed = float(self.config.v_sprint_px_s if sprinting else self.config.v_walk_px_s)
        dx_n, dy_n = rotate_camera_delta_to_north(fwd * speed * dt_s, rgt * speed * dt_s, self.yaw_deg)
        # 相机系步长先按 yaw 旋转为物理 (d_east, d_north)，再整体经度规场映射到图面：各向异性底图上「步长」与「图面切线角」
        # 必须同时改写，旧 dir_scale 只缩步长会制造与方向相关的固定偏航。
        dx, dy = self.field.from_metric(self.x, self.y, dx_n, -dy_n)
        step_dist = math.hypot(dx, dy)
        self.x += dx
        self.y += dy
        self._win_pred_dx += dx
        self._win_pred_dy += dy
        self._win_pred_dyaw += dyaw
        self._win_has_pred = True
        self.sigma_xy += step_dist * float(self.config.sigma_xy_per_px) + dt_s * float(self.config.sigma_xy_per_sec)
        # ε（dpp 尺度误差）是系统性误差：σ² = σ_anchor² + (ε·累计转角)²；逐拍平方和只会长成 √N 倍，2.2× 的 dpp
        # 误差永远推不到门限（B3）。累计转角直接用 `_abs_mouse_dx`（每次锚定清零）。
        turn_cum = (abs(self._abs_mouse_dx) + abs(mdx)) * float(self.config.deg_per_mouse_px)
        self.sigma_yaw = math.sqrt(self.sigma_yaw ** 2 + float(self.config.sigma_yaw_per_deg) ** 2 * (turn_cum ** 2 - max(0.0, turn_cum - abs(dyaw)) ** 2)) + dt_s * float(self.config.sigma_yaw_per_sec)
        self.confidence = max(0.10, min(1.0, 1.0 / (1.0 + self.sigma_xy / max(4.0, self.config.tile_px * 2.0))))
        self.source = "kinematics"

        if mag > 0.05 and dt_s > 0.0:
            if sprinting:
                self._sprint_sec += dt_s * mag
                if sprint_age_s is None:
                    self._sprint_cruise_sec += dt_s * mag
                else:
                    self._sprint_cruise_sec += dt_cruise * mag
                    self._sprint_burst_sec += dt_burst * mag
            else:
                self._walk_sec += dt_s * mag
            self._cmd_dx += dx
            self._cmd_dy += dy
            self._cmd_fwd_len += float(fwd) * step_dist
            self._cmd_path_len += step_dist
            self._walk_dyaw_deg += dyaw
            self._walk_after_turn_px += step_dist if abs(self._post_walk_dyaw_deg) > 8.0 else 0.0
        elif self._cmd_path_len > 0.0 and abs(dyaw) > 1e-6:
            self._post_walk_dyaw_deg += dyaw
        if abs(mdx) > 1e-6:
            self._net_mouse_dx += mdx
            self._abs_mouse_dx += abs(mdx)
        self._refresh_xyz()
        return (dx, dy, dyaw)

    def observe_visual_frame(
        self, frame: Any, dt: float, *, odometry: Any | None = None,
        pred_dx: float = 0.0, pred_dy: float = 0.0, pred_dyaw: float = 0.0,
        horizontal_scale: float | None = None,
    ) -> PoseEstimate:
        """融合单帧俯视 VO 位移/旋转；低纹理雪地平滑降权回退运动学并加快 `sigma_xy` 增长。"""
        odom = self.odometry if odometry is None else odometry
        if odom is None or frame is None:
            self.last_vo_weight = 0.0
            return self.snapshot()

        if horizontal_scale is not None and callable(getattr(odom, "bind_horizontal_scale", None)):
            odom.bind_horizontal_scale(horizontal_scale)
        motion = odom.step(frame, dt)
        method = str(getattr(odom, "last_method", "none"))
        if method == "init":
            # 首帧建立 VO 参考基准，清零此前预测窗口以免并入下一段配准位移。
            self._reset_vo_window()
            self.last_vo_weight = 0.0
            return self.snapshot()
        if not getattr(odom, "last_sampled", True):
            # 尚在 min_dt 节流期内：保留累计窗口待满间隔真正采样时一次性核销。
            self.last_vo_weight = 0.0
            return self.snapshot()

        if self._win_has_pred:
            eff_dx, eff_dy, eff_dyaw = self._win_pred_dx, self._win_pred_dy, self._win_pred_dyaw
        else:
            # 兼容未调用 predict_motion、直接传入 pred_* 的外部调用方。
            eff_dx, eff_dy, eff_dyaw = float(pred_dx), float(pred_dy), float(pred_dyaw)
        self._reset_vo_window()

        vo_conf = float(max(0.0, min(1.0, getattr(odom, "last_confidence", 0.0))))
        pred_dist = math.hypot(eff_dx, eff_dy)
        min_conf = float(self.config.min_vo_confidence)

        if vo_conf < min_conf or method == "none":
            # 纯白雪地低纹理导致 VO 失配：w_vo -> 0 保留运动学推算，加速放大 sigma_xy 尽快触发纠偏。
            self.last_vo_weight = 0.0
            if pred_dist > 1e-4:
                self.sigma_xy += pred_dist * float(self.config.sigma_xy_per_px) * max(0.0, float(self.config.sigma_xy_low_tex_mult) - 1.0)
            self.confidence = max(0.05, min(self.confidence, 0.45))
            self.source = "kinematics_low_tex"
            return self.snapshot()

        vo_dyaw = -float(getattr(odom, "last_dtheta_deg", 0.0)) if method == "orb" else 0.0
        # 3D 俯斜视角转镜时水平地面光流易被误判为横移，且近零 vo_dyaw 会倒扣 eff_dyaw；非卡墙时保留运动学。
        turn_mismatch = abs(eff_dyaw) >= 1.5 and (method != "orb" or vo_dyaw * eff_dyaw <= 0.0 or abs(vo_dyaw) < 0.40 * abs(eff_dyaw))
        if turn_mismatch and not (motion.hard_stalled or motion.stalled):
            self.last_vo_weight = 0.0
            self.source = "kinematics_turn"
            return self.snapshot()

        norm_c = (vo_conf - min_conf) / max(1e-4, 1.0 - min_conf)
        w_vo = float(max(0.0, min(self.config.max_vo_weight, norm_c * self.config.max_vo_weight)))
        self.last_vo_weight = w_vo
        # VisualOdometry2D.dx 向右为正、dy 向下为正（向前走 dy < 0），转为 (cam_forward, cam_right)。
        vo_wx, vo_wy = rotate_camera_delta_to_north(-float(motion.dy), float(motion.dx), self.yaw_deg)

        if motion.hard_stalled or motion.stalled:
            # 仅在 vo_conf >= min_conf（有纹理静止，非雪地失配）时判定真实卡墙，抑制虚假前进。
            self._had_stall = True
            suppress = 1.0 if motion.hard_stalled else (0.90 if w_vo <= 1e-6 else 0.85)
            tx, ty = (0.0, 0.0) if (motion.hard_stalled or w_vo <= 1e-6) else (vo_wx, vo_wy)
            self.x += suppress * (tx - eff_dx)
            self.y += suppress * (ty - eff_dy)
            self.source = "vo_stalled"
        elif w_vo <= 1e-6:
            # 纯标定运动学 + VO 仅判卡死模式（3D 俯斜镜头防未标定视差拉偏坐标/航向或虚降 sigma_xy）。
            self.source = "kinematics"
        else:
            # 3D 俯斜地砖周期纹理下 ORB/phase 常呈 0.1~0.4x 缩尺拖曳；与预测差过远时忽略平移，避免拉慢红点。
            vo_dist = math.hypot(vo_wx, vo_wy)
            if pred_dist >= 2.0 and (vo_dist > 2.2 * pred_dist or vo_dist < 0.45 * pred_dist):
                self.last_vo_weight = 0.0
                self.source = "kinematics_vo_scale"
            else:
                self.x += w_vo * (vo_wx - eff_dx)
                self.y += w_vo * (vo_wy - eff_dy)
                self.sigma_xy = max(float(self.config.sigma_xy_floor), self.sigma_xy - pred_dist * float(self.config.sigma_xy_per_px) * w_vo * 0.45)
                self.source = f"fused_{method}"

        if method == "orb" and w_vo > 1e-6 and not turn_mismatch and not self.camera_locked:
            # 锁定相机时绝不用 ORB 地面旋转噪声污染 yaw；仅在非锁定转镜态融合航向增量。
            self.yaw_deg = _wrap_deg(self.yaw_deg + w_vo * (vo_dyaw - eff_dyaw))
            self.sigma_yaw = max(float(self.config.sigma_yaw_floor), math.sqrt(max(0.0, self.sigma_yaw ** 2 - (abs(eff_dyaw) * float(self.config.sigma_yaw_per_deg) * w_vo * 0.4) ** 2)))

        self.confidence = (
            max(0.10, min(1.0, 1.0 / (1.0 + self.sigma_xy / max(4.0, self.config.tile_px * 2.0)))) if (w_vo <= 1e-6 and self.source == "kinematics")
            else max(0.15, min(0.98, 0.35 + 0.60 * vo_conf))
        )
        self._refresh_xyz()
        return self.snapshot()

    def apply_tree_soft_anchor(self, anchor_xy: tuple[float, float], *, min_neighbor_dist: float, alpha: float = 0.6) -> bool:
        """树点命中软锚定：仅当 `sigma_xy < 0.45 * min_neighbor_dist` 且残差合理时拉回，防误吸邻树。"""
        nb_dist = float(min_neighbor_dist)
        if nb_dist <= 0.0 or self.sigma_xy >= float(self.config.soft_anchor_neighbor_ratio) * nb_dist:
            return False
        ax, ay = float(anchor_xy[0]), float(anchor_xy[1])
        if math.hypot(ax - self.x, ay - self.y) > max(2.2 * self.sigma_xy, float(self.config.min_snap_tol_px)):
            return False
        a = float(max(0.05, min(0.95, alpha)))
        self.x += a * (ax - self.x)
        self.y += a * (ay - self.y)
        self.sigma_xy = max(float(self.config.sigma_xy_floor), self.sigma_xy * (1.0 - 0.50 * a))
        self.source = "tree_soft_anchor"
        # 软锚定已修正绝对位姿，清零未核销的 VO 预测窗口避免后续首拍倒扣拉偏坐标。
        self._reset_vo_window()
        self._refresh_xyz()
        return True

    def reset_visual_tracking(self) -> None:
        """清空预测窗口与 VO 参考帧/卡死滑窗（保留当前融合坐标），用于转镜/砍树/开图后重新起算。"""
        self._reset_vo_window()
        self.last_vo_weight = 0.0
        if self.odometry is not None:
            if callable(getattr(self.odometry, "reset", None)):
                self.odometry.reset()
            if callable(getattr(self.odometry, "set_pose", None)):
                self.odometry.set_pose(self.x, self.y, clear_drift=True)

    def _update_online_calibration(self, new_x: float, new_y: float, new_yaw: float) -> None:
        self.last_online_cal_updated = False
        self.last_speed_cal_updated = False
        if self._anchor_xy is None or self._anchor_yaw is None or self._had_stall:
            return
        cfg, max_err = self.config, float(self.config.online_cal_max_ratio_err)
        ema, lo_ratio, hi_ratio = float(max(0.05, min(0.5, cfg.online_cal_ema))), max(0.20, 1.0 - max_err), 1.0 + max_err
        pred_net, total_s = math.hypot(self._cmd_dx, self._cmd_dy), self._walk_sec + self._sprint_sec
        real_dx, real_dy = new_x - self._anchor_xy[0], new_y - self._anchor_xy[1]
        real_net = math.hypot(real_dx, real_dy)
        if total_s >= 0.4 and self._cmd_path_len >= cfg.online_cal_min_dist_px and pred_net >= 0.82 * self._cmd_path_len and real_net >= cfg.online_cal_min_dist_px:
            cos_sim = (real_dx * self._cmd_dx + real_dy * self._cmd_dy) / max(1e-6, real_net * pred_net)
            ratio = real_net / max(1e-6, pred_net)
            if cos_sim >= 0.85 and lo_ratio <= ratio <= hi_ratio:
                walk_gait = True if self._walk_sec >= 0.85 * total_s else (False if self._sprint_sec >= 0.85 * total_s else None)
                if walk_gait is not None and (walk_gait or self._sprint_cruise_sec >= 0.6):
                    self._update_axis_speeds(
                        real_dx, real_dy, walk=walk_gait, ema=ema, lo_ratio=lo_ratio, hi_ratio=hi_ratio,
                        anchor_xy=self._anchor_xy,
                    )

        if self._abs_mouse_dx >= cfg.online_cal_min_mouse_dx and abs(self._net_mouse_dx) >= 0.85 * self._abs_mouse_dx:
            self._learn_dpp(_angle_diff_deg(self._anchor_yaw, new_yaw), ema, lo_ratio, hi_ratio)

    def _learn_dpp(self, dyaw: float, ema: float, lo_ratio: float, hi_ratio: float) -> None:
        """按「单向外加位移→实测转角」学 dpp；偏差 >30% 或 360° 混叠时需连续 2 次一致。

        >30% 的偏差远超单样本自身精度（θ≥120° 时 √2·5°/θ ≈ 5%），属系统性错误；硬拒收则会让 2.2× 的 dpp
        永久不可学（命令 90° 实际 198° → wrap180 −161.8° 与鼠标反号，实测 12 个锤点全拒）。"""
        cfg, n_px, mag = self.config, max(1e-6, abs(self._net_mouse_dx)), abs(float(dyaw))
        k, w, est = float(cfg.deg_per_mouse_px), ema, mag / max(1e-6, abs(self._net_mouse_dx))
        if not (mag >= 5.0 and float(dyaw) * self._net_mouse_dx > 0.0 and mag <= 150.0 and lo_ratio <= est / k <= hi_ratio
                and abs(est / k - 1.0) <= 0.30):
            # 单向转镜的真实转角 θ ≡ ±mag (mod 360)：鼠标单向而 wrap180 反号 ⇒ θ ∈ (180°,360°)，取补角候选；同号
            # 取 |Δyaw|。前提 θ < 360°（k_true < 4×k_est，覆盖实测 3.9× 上限），否则混叠不可辨识，须专职标定。
            est = (360.0 - mag if float(dyaw) * self._net_mouse_dx < 0.0 else mag) / n_px
            # 连续 2 次落 ±25% 内才采信（0.6% 概率的 ~130° 顶点误选单点绝不改写标定）；两次一致就按测量值
            # 直接收敛（θ 越大单样本相对误差越小，198° 时 √2·5°/198 ≈ 3.6%），因为再开一次 M 图要 2-4s。
            self._cal_hits = self._cal_hits + 1 if abs(math.log(max(1e-6, est / max(1e-6, self._cal_cand)))) <= 0.223 else 1
            self._cal_cand, w = est, 1.0
            if self._cal_hits < 2:
                return
        self._cal_cand, self._cal_hits = 0.0, 0
        if 0.02 <= est <= 2.0:
            cfg.deg_per_mouse_px = (1.0 - w) * k + w * max(0.4 * k, min(2.5 * k, est))
            cfg.dpp_source = self.dpp_source = "measured"
            cfg.sigma_yaw_per_deg = float(getattr(cfg, "_base_sigma_yaw_per_deg", 0.08))
            self.last_online_cal_updated = True

    def _update_axis_speeds(
        self, real_dx: float, real_dy: float, *, walk: bool, ema: float, lo_ratio: float, hi_ratio: float,
        anchor_xy: tuple[float, float],
    ) -> None:
        """按本段物理主航向能量权重 `sin²θ / cos²θ` 分轴解耦标定（x 轴写速度标量，y 轴写度规场 `sy`）。

        单标量 EMA 会让「先东西、再南北」两段把同一个速度来回拉扯；分轴后纯南北绝不拉扯 x 轴速度、纯东西绝不改 y 轴比例。
        """
        cfg = self.config
        pred_x, pred_y = self._cmd_dx, self._cmd_dy
        pred_net = math.hypot(pred_x, pred_y)
        if pred_net < 1e-6:
            return
        mx, my = float(anchor_xy[0]) + 0.5 * real_dx, float(anchor_xy[1]) + 0.5 * real_dy
        cmd_de, cmd_dn = self.field.to_metric(mx, my, pred_x, pred_y)
        metric_net = math.hypot(cmd_de, cmd_dn)
        # 图面 +x 为东：东西向能量占比 w_x，南北向为 w_y（与 sin²θ / cos²θ 等价）。
        w_x = (cmd_de / metric_net) ** 2 if metric_net > 1e-6 else 0.0
        w_y = (cmd_dn / metric_net) ** 2 if metric_net > 1e-6 else 0.0
        # 支持 32 px/cell 精矫正底图（walk ~156 px/s, sprint ~221-265 px/s）
        v_key, v_lo, v_hi = ("v_walk_px_s", 3.0, 260.0) if walk else ("v_sprint_px_s", 4.0, 380.0)
        v_now = float(getattr(cfg, v_key))

        if w_x >= 0.20 and abs(pred_x) >= 0.20 * pred_net:
            rx = real_dx / pred_x
            if lo_ratio <= rx <= hi_ratio and v_lo <= (est_v := v_now * rx) <= v_hi:
                setattr(cfg, v_key, (1.0 - ema) * v_now + ema * est_v)
                self.last_online_cal_updated = True
                self.last_speed_cal_updated = True

        if w_y >= 0.20 and abs(pred_y) >= 0.20 * pred_net:
            f = self.field
            ry = real_dy / pred_y
            est_sy = float(f.sy) * ry
            if lo_ratio <= ry <= hi_ratio and 0.45 <= est_sy <= 1.25:
                f.sy = (1.0 - ema) * float(f.sy) + ema * est_sy
                cfg.y_speed_scale = float(f.sy)
                self.last_online_cal_updated = True
                self.last_speed_cal_updated = True

    def apply_map_anchor(
        self, x: float, y: float, yaw_deg: float, *, allow_online_cal: bool = True, now_sec: float | None = None,
        sigma_yaw_override: float | None = None, yaw_known: bool = True, preserve_camera_yaw: bool = False,
        calibration_mode: str = "",
    ) -> PoseEstimate:
        """`M` 图硬锚定：解耦「角色身向(橙箭头)」与「相机航向」，原地转镜后绝不拿旧橙箭头覆盖镜头朝向。"""
        nx, ny, nyaw = float(x), float(y), _wrap_deg(yaw_deg)
        eff_sy, skip_cal = sigma_yaw_override, False
        self.last_yaw_inferred = False
        self.last_online_cal_updated = False
        self.last_speed_cal_updated = False

        if preserve_camera_yaw:
            # 调用方刚执行过纯原地转镜/砍树对准，橙箭头仍为旧身向：仅校正位置 (x,y)，保留当前相机航向。
            nyaw, skip_cal = self.yaw_deg, True
            eff_sy = max(float(self.config.sigma_yaw_init), min(float(self.sigma_yaw), 14.0)) if eff_sy is None else eff_sy
        elif (
            yaw_known and self.trees_since_anchor == 0 and abs(self._post_walk_dyaw_deg) >= 12.0
            and self._walk_after_turn_px <= 1e-6
            and abs(_angle_diff_deg(nyaw, self.yaw_deg)) > abs(_angle_diff_deg(_wrap_deg(nyaw + self._post_walk_dyaw_deg), self.yaw_deg)) + 10.0
        ):
            # 直行停步后纯原地转镜（未再按 W）立即开图：橙箭头仍是停步前身向，叠加纯转镜增量还原真实相机航向！
            nyaw = _wrap_deg(nyaw + self._post_walk_dyaw_deg)
            skip_cal = True
            eff_sy = max(float(self.config.sigma_yaw_init), 8.0) if eff_sy is None else eff_sy
        can_infer = (
            (not preserve_camera_yaw) and self._anchor_xy is not None and (not self._had_stall)
            and self.trees_since_anchor == 0 and (self._walk_sec + self._sprint_sec) >= 0.30 and self._cmd_path_len >= 6.0
            and (self._cmd_fwd_len / max(1e-6, self._cmd_path_len)) >= 0.85
            and (math.hypot(self._cmd_dx, self._cmd_dy) / self._cmd_path_len) >= 0.88 and self._walk_after_turn_px <= 6.0
            and abs(self._walk_dyaw_deg) <= 95.0 and abs(self._post_walk_dyaw_deg) <= 95.0
        )
        if can_infer:
            assert self._anchor_xy is not None
            ax, ay = self._anchor_xy
            real_dx, real_dy = nx - ax, ny - ay
            mx, my = ax + 0.5 * real_dx, ay + 0.5 * real_dy
            # 先还原到等距空间再求方位角：否则底图纵横比/剪切会被当成相机偏航写回 yaw_deg，形成斜向起步偏移的正反馈环。
            real_de, real_dn = self.field.to_metric(mx, my, real_dx, real_dy)
            real_net = math.hypot(real_de, real_dn)
            if real_net >= 10.0:
                real_brg = _wrap_deg(math.degrees(math.atan2(real_de, real_dn)))
                inferred = _wrap_deg(real_brg + 0.5 * self._walk_dyaw_deg + self._post_walk_dyaw_deg)
                if not yaw_known:
                    pred_de, pred_dn = self.field.to_metric(mx, my, self._cmd_dx, self._cmd_dy)
                    pred_net = math.hypot(pred_de, pred_dn)
                    pred_brg = _wrap_deg(math.degrees(math.atan2(pred_de, pred_dn))) if pred_net > 1e-6 else self.yaw_deg
                    if self.sigma_yaw >= 18.0:
                        # 起步真实航向未知（如 heading_probe）：直接采信无障直走位移方向。
                        nyaw, self.last_yaw_inferred = inferred, True
                        base_sy = float(self.config.sigma_yaw_init if eff_sy is None else eff_sy)
                        eff_sy = min(base_sy, 10.0)
                    elif pred_net > 1e-6 and real_net >= 0.78 * pred_net and abs(_angle_diff_deg(pred_brg, real_brg)) <= 28.0:
                        # 航向已标定且本段无侧滑：仅做 0.5 柔化微调，消除累积转镜漂移。
                        nyaw = _wrap_deg(self.yaw_deg + 0.5 * _angle_diff_deg(self.yaw_deg, inferred))
                        self.last_yaw_inferred = True
                        eff_sy = min(float(self.sigma_yaw), 10.0) if eff_sy is None else min(float(eff_sy), 10.0)
                    else:
                        # 航向已标定但真实位移偏角 >28° 或显著缩短：判定沿崖/墙/家具侧滑，严禁拿侧滑方向污染相机航向！
                        nyaw, skip_cal = self.yaw_deg, True
                        eff_sy = max(float(self.config.sigma_yaw_init), min(float(self.sigma_yaw), 14.0))
                elif (
                    real_net >= 18.0 and abs(self._walk_dyaw_deg) <= 45.0 and abs(self._post_walk_dyaw_deg) <= 8.0
                    and abs(_angle_diff_deg(nyaw, inferred)) >= 55.0
                ):
                    nyaw, self.last_yaw_inferred, eff_sy, skip_cal = inferred, True, 12.0, True
        if allow_online_cal and not skip_cal:
            self._update_online_calibration(nx, ny, nyaw)
        self.x, self.y, self.yaw_deg = nx, ny, nyaw
        if yaw_known or self.last_yaw_inferred:
            self.yaw_known = True
        self.sigma_xy = float(self.config.sigma_xy_init)
        self.sigma_yaw = float(self.config.sigma_yaw_init if eff_sy is None else max(self.config.sigma_yaw_floor, eff_sy))
        self.confidence, self.source, self.trees_since_anchor = 1.0, "map_anchor", 0
        if calibration_mode:
            self.calibration_mode = str(calibration_mode)
        self._anchor_xy, self._anchor_yaw = (nx, ny), nyaw
        self._last_anchor_at = float(self._clock() if now_sec is None else now_sec)
        self._reset_online_accumulators()
        self.reset_visual_tracking()
        self._refresh_xyz()
        return self.snapshot()

    def mark_tree_completed(self) -> int:
        self.trees_since_anchor += 1
        return self.trees_since_anchor

    def should_reprobe_map(
        self, *, now_sec: float | None = None, target_missing: bool = False,
        hard_stalled: bool = False, jump_failed: bool = False,
    ) -> ReprobeDecision:
        """事件驱动纠偏调度：硬异常不受常规长冷却锁死，低密度档仅由硬异常触发开图。"""
        now = float(self._clock() if now_sec is None else now_sec)
        last_ts = [t for t in (self._last_anchor_at, self._last_reprobe_attempt_at) if t is not None]
        for flag, reason in ((target_missing, "target_missing"), (hard_stalled, "hard_stalled"), (jump_failed, "jump_failed")):
            if flag:
                em_cd = max(0.0, float(self.config.emergency_reprobe_cooldown_sec))
                if em_cd > 0.0 and last_ts and (now - max(last_ts)) < min(em_cd, float(self.config.min_reprobe_cooldown_sec)):
                    return ReprobeDecision(False, "emergency_cooldown", forced=False)
                return ReprobeDecision(True, reason, forced=True)
        if bool(self.config.zero_periodic_reprobe):
            return ReprobeDecision(False, "zero_periodic_reprobe", forced=False)
        if last_ts and (now - max(last_ts)) < float(self.config.min_reprobe_cooldown_sec):
            return ReprobeDecision(False, "cooldown", forced=False)
        for hit, reason in ((self.sigma_xy >= float(self.config.sigma_reprobe_thresh), "sigma_xy"),
                            (self.sigma_yaw >= float(self.config.sigma_yaw_thresh), "sigma_yaw"),
                            (0 < int(self.config.trees_per_reprobe) <= self.trees_since_anchor, "tree_interval")):
            if hit:
                return ReprobeDecision(True, reason, forced=False)
        return ReprobeDecision(False, "", forced=False)


def apply_checkpoint_density_to_pose_config(
    config: PoseConfig,
    density: Any,
    *,
    tile_px: float | None = None,
) -> PoseConfig:
    """将移动端对齐的寻路检查点密度档位（`low`/`medium`/`high`）应用到 `PoseConfig`。"""
    from .models import checkpoint_density_spec

    spec = checkpoint_density_spec(density)
    eff_tile = max(1.0, float(config.tile_px if tile_px is None else tile_px))
    config.checkpoint_density = spec.density.value
    config.zero_periodic_reprobe = bool(spec.zero_periodic_reprobe)
    config.sigma_reprobe_thresh = max(12.0, eff_tile * float(spec.sigma_reprobe_thresh_cells))
    config.sigma_yaw_thresh = float(spec.sigma_yaw_thresh_deg)
    config.trees_per_reprobe = int(spec.events_per_reprobe)
    config.min_reprobe_cooldown_sec = float(spec.min_reprobe_cooldown_sec)
    config.emergency_reprobe_cooldown_sec = min(float(spec.min_reprobe_cooldown_sec), float(spec.emergency_reprobe_cooldown_sec))
    return config



def compute_offscreen_follow_swipe(
    dir_xy: tuple[float, float], *, h_swipe_px: int = 340, v_swipe_px: int = 160,
    horizontal_scale: float = 1.0,
) -> tuple[int, int, int, int]:
    """根据离屏小箭头指向向量 `(dir_x, dir_y)` 生成**反向**拖拽手指坐标 `(x1, y1, x2, y2)`。

    例：玩家在东 `(+1, 0)` → 从右向左滑 `(810, 290)->(470, 290)`；北 `(0, -1)` → 从上向下滑 `(640, 210)->(640, 370)`。
    21:9 下横向拖拽量按 `horizontal_scale` 映射回压缩归一化帧。
    """
    dx, dy = float(dir_xy[0]), float(dir_xy[1])
    norm = math.hypot(dx, dy)
    if norm < 1e-6:
        return (640, 290, 640, 290)
    hs = min(1.0, max(0.4, float(horizontal_scale)))
    # 按主分量归一化至 1.0，使纯正交与 45° 斜向都能获得饱满有效位移。
    scale_axis = max(abs(dx), abs(dy))
    ux, uy = dx / scale_axis, dy / scale_axis
    hx = max(80.0, min(840.0, float(h_swipe_px)))
    vy = max(60.0, min(360.0, float(v_swipe_px)))
    drag_x, drag_y = -ux * hx, -uy * vy
    x1 = int(max(140, min(1140, round(640.0 - drag_x * 0.5))))
    x2 = int(max(140, min(1140, round(640.0 + drag_x * 0.5))))
    y1 = int(max(100, min(480, round(290.0 - drag_y * 0.5))))
    y2 = int(max(100, min(480, round(290.0 + drag_y * 0.5))))
    if hs < 0.999:
        x1 = int(round(640.0 + (x1 - 640.0) * hs))
        x2 = int(round(640.0 + (x2 - 640.0) * hs))
    return (x1, y1, x2, y2)


def _step_grid_swipe(
    dc: int, dr: int, *, h_swipe_px: int = 340, v_swipe_px: int = 160,
    horizontal_scale: float = 1.0,
) -> tuple[int, int, int, int]:
    # 步长与 build_2d_grid_from_open_map (340/160px) 对齐，避免单步叠加惯性跨屏漏扫玩家。
    hs = min(1.0, max(0.4, float(horizontal_scale)))
    drag_x = -int(max(-1, min(1, dc))) * max(80, min(840, int(h_swipe_px)))
    drag_y = -int(max(-1, min(1, dr))) * max(60, min(360, int(v_swipe_px)))
    half_x = int(round(abs(drag_x) * 0.5 * hs))
    sx = 640 - half_x if drag_x >= 0 else 640 + half_x
    ex = 640 + half_x if drag_x >= 0 else 640 - half_x
    return (sx, 290 - drag_y // 2, ex, 290 + drag_y // 2)


def reprobe_player_on_map(
    runtime: Any, pano_cache: IslandPanoramaCache | None, h_rect: Frame | None = None,
    *, predicted_xy: tuple[float, float] | None = None, self_name: str | None = None,
    planet_name: str | None = None, viewport_step_xy: tuple[float, float] | None = None,
    grid_rows: int = 3, grid_cols: int = 3, max_directed_swipes: int = 3,
    map_session: MapViewSession | None = None, min_conf: float = 0.38,
    zoom_mode: str = "max", h_swipe_px: int = 340, v_swipe_px: int = 160,
    fallback_yaw_deg: float = 0.0, max_arrow_swipes: int = 16,
    calibration_mode: str | None = None,
    coord_mapper: CoordinateMapper | None = None,
    context: Any = None,
    cache_root: Any = None,
    island_id: str = "",
) -> PlayerMapAnchor | None:
    """安全开图闭环定位：「缩放到最大 → 中心帧 → 离屏小箭头顺向追 → 定向拖拽 → 螺旋兜底」。

    `pano_cache` 允许传 `None`（零 60 步拼接缓存地图模式）：此时强制走 `grid_diff` 16×16 相位锁
    / 冷启动轮廓匹配，不触碰全景底图；仅在提供了 `pano_cache` 且校准器失败时才回退图像识别。
    """
    eff_mode = calibration_mode
    eff_ctx = context if context is not None else (getattr(runtime, "context", None) or getattr(runtime, "_context", None))
    if eff_mode is None and eff_ctx is not None:
        from .positioning import resolve_position_calibration_mode
        eff_mode = resolve_position_calibration_mode(eff_ctx)
    if pano_cache is None and (not eff_mode or str(eff_mode).strip().lower() == "image_recognition"):
        eff_mode = "grid_diff"
    if eff_mode and str(eff_mode).strip().lower() != "image_recognition":
        from .positioning import get_position_calibrator
        cal = get_position_calibrator(str(eff_mode).strip().lower())
        if cal is not None:
            eff_cache_root = cache_root
            if eff_cache_root is None:
                cdir = getattr(pano_cache, "cache_dir", None)
                if isinstance(cdir, (str, Path)):
                    cpath = Path(cdir)
                    # `_tmp_nav` 或单岛目录的父目录即 islands 缓存根目录。
                    if (cpath.parent / "_tmp_nav").exists() or cpath.name == "_tmp_nav" or (cpath / "meta.json").is_file():
                        eff_cache_root = cpath.parent
            raw_cm_id = getattr(coord_mapper, "island_id", "") if coord_mapper is not None else ""
            raw_meta = getattr(pano_cache, "meta", None)
            raw_meta_id = raw_meta.get("island_id", "") if isinstance(raw_meta, dict) else ""
            eff_island_id = str(
                island_id
                or (raw_cm_id if isinstance(raw_cm_id, str) else "")
                or (raw_meta_id if isinstance(raw_meta_id, str) else "")
            ).strip()
            try:
                pos3d = cal.calibrate(
                    runtime,
                    cache_root=eff_cache_root,
                    island_id=eff_island_id,
                    coord_mapper=coord_mapper,
                    target_name=self_name,
                    predicted_pano_xy=predicted_xy,
                    ensure_map_open=True,
                    close_on_finish=True,
                )
            except (TaskStopped, GameWindowClosed):
                raise
            except Exception as exc:
                pos3d = None
                if callable(log_fn := getattr(runtime, "log", None)):
                    log_fn(f"[reprobe] 校准器 {eff_mode} 执行失败，回退图像识别：{exc}", detail=True)
            if pos3d is not None and pos3d.pano_xy is not None:
                return PlayerMapAnchor(
                    round(float(pos3d.pano_xy[0]), 2),
                    round(float(pos3d.pano_xy[1]), 2),
                    round(float(pos3d.yaw_deg if pos3d.yaw_deg is not None else fallback_yaw_deg), 2),
                    round(float(pos3d.confidence), 3),
                    swipes_used=int(pos3d.meta.get("swipes_used", 0) or 0),
                    used_spiral=False,
                    frame_xy=(640.0, 360.0),
                    yaw_known=bool(pos3d.yaw_known),
                    source=pos3d.source or str(eff_mode),
                    z=pos3d.z,
                    z_source=pos3d.z_source,
                    world_xyz=pos3d.xyz,
                    grid_cell=pos3d.grid_cell,
                    world_grid_xy=pos3d.world_grid_xy,
                    elevation_tier=pos3d.elevation_tier,
                    calibration_mode=pos3d.calibration_mode or str(eff_mode),
                )
            if callable(log_fn := getattr(runtime, "log", None)):
                log_fn(
                    f"[reprobe] 校准器 {eff_mode} 未返回有效全景坐标"
                    + ("（无全景底图，停止回退）。" if pano_cache is None else "，回退图像识别。"),
                    detail=True,
                )

    if pano_cache is None:
        return None
    if h_rect is None:
        import numpy as np

        h_rect = np.eye(3, dtype=np.float64)

    session = map_session if map_session is not None else MapViewSession()
    ocr_fn = getattr(runtime, "ocr", None)
    # 全景几何属于建图时比例；帧坐标与裁切始终以当前 runtime 采集比例为准。
    hs = min(1.0, max(0.4, float(horizontal_scale_of(runtime))))
    binder = getattr(pano_cache, "bind_runtime_scale", None)
    if callable(binder):
        binder(hs)
    swipes_used = 0
    last_state = f"ocr={'on' if callable(ocr_fn) else 'off'}:none"

    def _log_miss(reason: str) -> None:
        if callable(log_fn := getattr(runtime, "log", None)):
            log_fn(f"重定位未命中（{reason}）：网格 {grid_rows}×{grid_cols}，已滑动 {swipes_used} 步，末次状态={last_state}。", detail=True)

    def _center_on(frame: Frame | None, frame_xy: tuple[float, float]) -> None:
        """把玩家拖到地图视口正中。

        对不准也没关系——pano 坐标已经定住了，居中只是让下次开图时玩家落在
        容易识别的中部区域，并让后续姿态判读避开边缘畸变。
        """
        if frame is None or not getattr(frame, "size", 0):
            return
        vx, vy, vw, vh = pano_cache.viewport_roi
        cx, cy = float(vx) + vw * 0.5, float(vy) + vh * 0.5
        # 视口中心在建图条带空间，frame_xy 是当前压缩帧空间；先统一到条带空间算位移再换回。
        sx, sy = float(frame_xy[0]), float(frame_xy[1])
        to_strip = getattr(pano_cache, "frame_xy_to_strip_xy", None)
        to_frame = getattr(pano_cache, "strip_xy_to_frame_xy", None)
        if callable(to_strip) and callable(to_frame):
            sx_s, sy_s = to_strip(sx, sy)
            dx_s, dy_s = cx - sx_s, cy - sy_s
            if abs(dx_s) <= 24.0 and abs(dy_s) <= 24.0:
                return
            ex, ey = to_frame(sx_s + dx_s, sy_s + dy_s)
        else:
            sx_nat = unsquash_x(sx, hs)
            dx_nat, dy_s = cx - sx_nat, cy - sy
            if abs(dx_nat) <= 24.0 and abs(dy_s) <= 24.0:
                return
            ex, ey = sx + dx_nat * hs, sy + dy_s
        fh, fw = frame.shape[:2]
        ex = min(max(ex, 8.0), float(fw) - 8.0)
        ey = min(max(ey, 8.0), float(fh) - 8.0)
        runtime.swipe(int(round(sx)), int(round(sy)), int(round(ex)), int(round(ey)),
                      duration_ms=280, post_delay=0.22)

    def _to_anchor(det: DetailedPanoLocate, frame: Frame | None, *, used_spiral: bool) -> PlayerMapAnchor:
        nonlocal swipes_used
        pano_xy, frame_xy = det.pano_xy, det.frame_xy
        assert pano_xy is not None and frame_xy is not None
        if det.is_blurred and frame is not None and not runtime.stopped:
            _center_on(frame, frame_xy)
            swipes_used += 1
            refreshed = runtime.capture()
            if refreshed is not None and session.is_visible(refreshed, runtime=runtime):
                det_clear, _ = _inspect(refreshed, use_hint=True)
                if det_clear is not None and det_clear.pano_xy is not None and det_clear.frame_xy is not None:
                    pano_xy, frame_xy = det_clear.pano_xy, det_clear.frame_xy
                    det, frame = det_clear, refreshed
        _center_on(frame, frame_xy)
        z_val: float | None = None
        z_src = "none"
        w_xyz: tuple[float, float, float | None] | None = None
        g_cell: tuple[int, int] | None = None
        wg_xy: tuple[int, int] | None = None
        elev_tier: int | None = None
        if coord_mapper is not None:
            pos3d = coord_mapper.pano_to_position3d(
                pano_xy[0], pano_xy[1], yaw_deg=det.yaw_deg, yaw_known=det.yaw_known,
                calibration_mode="image_recognition", source=det.source, confidence=det.confidence,
            )
            z_val, z_src, w_xyz = pos3d.z, pos3d.z_source, pos3d.xyz
            g_cell, wg_xy, elev_tier = pos3d.grid_cell, pos3d.world_grid_xy, pos3d.elevation_tier
        return PlayerMapAnchor(
            round(pano_xy[0], 2), round(pano_xy[1], 2), round(det.yaw_deg, 2), round(det.confidence, 3),
            swipes_used, used_spiral, frame_xy, yaw_known=det.yaw_known, source=det.source,
            discovered_name=det.discovered_name, ambiguous=det.ambiguous, candidates_pano=det.candidates_pano,
            z=z_val, z_source=z_src, world_xyz=w_xyz, grid_cell=g_cell,
            world_grid_xy=wg_xy, elevation_tier=elev_tier, calibration_mode="image_recognition",
        )

    def _inspect(
        fr: Frame | None,
        *,
        use_hint: bool = False,
        known_frame_xy: tuple[float, float] | None = None,
        relaxed_conf: float | None = None,
    ) -> tuple[DetailedPanoLocate | None, tuple[float, float] | None]:
        nonlocal last_state
        if fr is None or runtime.stopped:
            last_state = "stopped_or_empty"
            return (None, None)
        det = locate_player_on_pano_detailed(
            pano_cache, fr, h_rect, ocr_fn=ocr_fn, self_name=self_name,
            planet_name=planet_name, predicted_frame_xy=known_frame_xy,
            hint_pano_xy=(predicted_xy if use_hint else None),
            min_conf=(min_conf if relaxed_conf is None else float(relaxed_conf)),
            fallback_yaw_deg=fallback_yaw_deg,
            horizontal_scale=hs,
        )
        if det is not None and det.pano_xy is not None:
            last_state = f"hit:{det.source}"
            return (det, None)
        if det is not None and det.offscreen and det.offscreen_dir_xy is not None:
            dx_o, dy_o = det.offscreen_dir_xy
            tag = "ocr" if det.discovered_name else "vis"
            last_state = f"offscreen({tag}):({dx_o:+.2f},{dy_o:+.2f})"
            return (None, det.offscreen_dir_xy)
        last_state = f"ocr={'on' if callable(ocr_fn) else 'off'}:miss"
        return (None, None)

    def _follow_arrows(
        cur_fr: Frame, init_dir: tuple[float, float], *, used_spiral: bool,
    ) -> tuple[PlayerMapAnchor | None, bool]:
        """沿离屏名字+小箭头反向拖拽追踪（最多 `max_arrow_swipes` 步，含防乒乓与连 2 步未动保护）。"""
        nonlocal swipes_used
        prev_dir: tuple[float, float] | None = None
        cur_dir: tuple[float, float] | None = init_dir
        unchanged_streak = 0
        executed: list[tuple[int, int, int, int]] = []
        for _ in range(max(0, int(max_arrow_swipes))):
            if runtime.stopped or cur_dir is None:
                break
            if prev_dir is not None and (prev_dir[0] * cur_dir[0] + prev_dir[1] * cur_dir[1]) <= -0.5:
                break
            sw = compute_offscreen_follow_swipe(
                cur_dir, h_swipe_px=h_swipe_px, v_swipe_px=v_swipe_px, horizontal_scale=hs,
            )
            if math.hypot(sw[2] - sw[0], sw[3] - sw[1]) < 8.0:
                break
            runtime.swipe(*sw, duration_ms=300, post_delay=0.25)
            swipes_used += 1
            executed.append(sw)
            nxt = runtime.capture()
            if nxt is None or not session.is_visible(nxt, runtime=runtime):
                return (None, False)
            det, nxt_dir = _inspect(nxt)
            if det is not None:
                return (_to_anchor(det, nxt, used_spiral=used_spiral), True)
            if pano_cache._is_strip_unchanged(cur_fr, nxt):
                unchanged_streak += 1
                if unchanged_streak >= 2:
                    break
            else:
                unchanged_streak = 0
            prev_dir, cur_dir, cur_fr = cur_dir, nxt_dir, nxt
        # 追踪中断未命中时反向回到进入追踪前的视口，保持后续定向/螺旋坐标系一致。
        for sx1, sy1, sx2, sy2 in reversed(executed):
            if runtime.stopped:
                return (None, False)
            runtime.swipe(sx2, sy2, sx1, sy1, duration_ms=260, post_delay=0.20)
            swipes_used += 1
        return (None, True)

    with session.open(runtime) as open_frame:
        if open_frame is None or runtime.stopped:
            return None
        center_frame = open_frame
        mode = str(zoom_mode).strip().lower()
        can_wasd_pan = callable(getattr(runtime, "hold_key", None)) or hasattr(
            getattr(runtime, "controller", None), "post_key_down"
        )
        # 优先启用 PR #303 的 WASD 闭环玩家定位器：先在开图宽视野下顺着离屏箭头（如「名字 ▶」）
        # 快速找到并居中角色，随后在函数内自动放大至最大倍率（zoom_max_after_found）二次微调居中以消除球面曲率畸变！
        wasd_zoomed_max = False
        pre_frame_xy: tuple[float, float] | None = None
        if can_wasd_pan and not runtime.stopped:
            from .map_player_locator import MapPlayerLocateState, locate_player_on_map_closed_loop, to_normalized_1280x720
            want_zoom_max = mode == "max" and (
                callable(getattr(runtime, "click", None)) or callable(getattr(runtime, "click_hud", None))
            )
            pre_sum = locate_player_on_map_closed_loop(
                runtime,
                target_name=self_name or None,
                max_steps=18,
                ensure_map_open=False,
                close_on_finish=False,
                settle_s=0.18,
                zoom_max_after_found=want_zoom_max,
            )
            swipes_used += int(pre_sum.pan_steps)
            if pre_sum.frame is not None and session.is_visible(pre_sum.frame, runtime=runtime):
                center_frame = pre_sum.frame
                if pre_sum.final_state == MapPlayerLocateState.IN_VIEW and pre_sum.detection is not None:
                    fh_p, fw_p = center_frame.shape[:2]
                    foot_pos = getattr(pre_sum.detection, "effective_foot_pos", pre_sum.detection.player_pos)
                    pre_frame_xy = to_normalized_1280x720(foot_pos, fw_p, fh_p)
            if want_zoom_max and (pre_sum.succeeded or getattr(pre_sum, "zoomed_to_max", False)):
                wasd_zoomed_max = True

        # 若未走上述「先找到再放大到最大」闭环（例如仅支持 swipe 的离线/移动端桩或 zoom_mode=="min"），再按 mode 缩放。
        if not wasd_zoomed_max and mode in ("max", "min") and (
            callable(getattr(runtime, "click", None)) or callable(getattr(runtime, "click_hud", None))
        ):
            pt = MAP_ZOOM_IN_PT if mode == "max" else MAP_ZOOM_OUT_PT
            times = 8 if mode == "max" else 2
            for _ in range(times):
                if runtime.stopped:
                    return None
                click_hud(runtime, pt[0], pt[1], post_delay=0.09)
            zoomed = runtime.capture()
            if callable(getattr(runtime, "sleep", None)):
                zoomed = _settle_center_roi(runtime, zoomed)
            if zoomed is not None and session.is_visible(zoomed, runtime=runtime):
                center_frame = zoomed
                pre_frame_xy = None
        det0, off0 = _inspect(center_frame, use_hint=True, known_frame_xy=pre_frame_xy)
        if det0 is None and pre_frame_xy is not None:
            det0, off0 = _inspect(
                center_frame, use_hint=True, known_frame_xy=pre_frame_xy, relaxed_conf=min(float(min_conf), 0.22),
            )
        if det0 is not None:
            return _to_anchor(det0, center_frame, used_spiral=False)
        if off0 is not None:
            anc, still_vis = _follow_arrows(center_frame, off0, used_spiral=False)
            if anc is not None or not still_vis:
                return anc

        tw = float(pano_cache.meta.get("tile_w", pano_cache.viewport_roi[2] * pano_cache.scale))
        th = float(pano_cache.meta.get("tile_h", pano_cache.viewport_roi[3] * pano_cache.scale))
        step_xy = (tw * 0.62, th * 0.62) if viewport_step_xy is None else (float(viewport_step_xy[0]), float(viewport_step_xy[1]))

        directed: list[tuple[int, int, int, int]] = []
        if predicted_xy is not None:
            ok_c, vp_x, vp_y, _ = pano_cache.match_frame(
                center_frame, min_conf=0.28, tile_preprocessor=_tile_preproc(h_rect), player_mask_fn=_strip_player_mask,
            )
            center_xy = (vp_x + tw * 0.5, vp_y + th * 0.5) if ok_c else (float(pano_cache.meta.get("canvas_w", tw)) * 0.5, float(pano_cache.meta.get("canvas_h", th)) * 0.5)
            directed = compute_directed_swipes(
                center_xy, predicted_xy, step_xy, max_swipes=max_directed_swipes, horizontal_scale=hs,
            )

        for sx1, sy1, sx2, sy2 in directed:
            if runtime.stopped:
                return None
            runtime.swipe(sx1, sy1, sx2, sy2, duration_ms=300, post_delay=0.25)
            swipes_used += 1
            fr = runtime.capture()
            if not session.is_visible(fr, runtime=runtime):
                return None
            det_d, off_d = _inspect(fr)
            if det_d is not None:
                return _to_anchor(det_d, fr, used_spiral=False)
            if off_d is not None:
                anc, still_vis = _follow_arrows(fr, off_d, used_spiral=False)
                if anc is not None or not still_vis:
                    return anc

        # 定向未命中时先反向回中心，再执行标准由内向外螺旋兜底搜索（露出离屏箭头即刻切入追踪）。
        for sx1, sy1, sx2, sy2 in reversed(directed):
            if runtime.stopped:
                return None
            runtime.swipe(sx2, sy2, sx1, sy1, duration_ms=260, post_delay=0.20)
            swipes_used += 1

        cur_c, cur_r = 0, 0
        for tc, tr in build_spiral_offsets(grid_rows, grid_cols):
            if (tc, tr) == (0, 0):
                continue
            while (cur_c, cur_r) != (tc, tr):
                if runtime.stopped:
                    return None
                dc = 1 if tc > cur_c else (-1 if tc < cur_c else 0)
                dr = 1 if tr > cur_r else (-1 if tr < cur_r else 0)
                runtime.swipe(*_step_grid_swipe(dc, dr, h_swipe_px=h_swipe_px, v_swipe_px=v_swipe_px, horizontal_scale=hs), duration_ms=300, post_delay=0.25)
                swipes_used += 1
                cur_c += dc
                cur_r += dr
                fr = runtime.capture()
                if not session.is_visible(fr, runtime=runtime):
                    return None
                det_s, off_s = _inspect(fr)
                if det_s is not None:
                    return _to_anchor(det_s, fr, used_spiral=True)
                if off_s is not None:
                    anc, still_vis = _follow_arrows(fr, off_s, used_spiral=True)
                    if anc is not None or not still_vis:
                        if anc is None:
                            _log_miss("map_closed_during_arrow_follow")
                        return anc
    _log_miss("spiral_exhausted")
    return None


# 向后兼容别名：保持 `PoseEstimator2D` 与 `PoseFusionTracker` 两种称呼均可用。
PoseFusionTracker = PoseEstimator2D


__all__ = [
    "DetailedPanoLocate", "PlayerMapAnchor", "PoseConfig", "PoseEstimate", "PoseEstimator2D", "PoseFusionTracker",
    "ReprobeDecision", "apply_checkpoint_density_to_pose_config",
    "compute_offscreen_follow_swipe", "locate_player_on_pano_720p", "locate_player_on_pano_detailed",
    "reprobe_player_on_map", "rotate_camera_delta_to_north",
]

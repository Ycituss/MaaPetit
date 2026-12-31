"""标定运动学参数、2.5D 航位推算与一阶 ΔΣ 连续角度 WASD 调制器。

本模块仅保留生产导航链路（`minimap_goto.py`）实际调用的纯算法运动学组件，
严格零 OpenCV / numpy / Win32 / ctypes 依赖。
"""
from __future__ import annotations

from dataclasses import dataclass
import math


def wrap_360(degrees: float) -> float:
    """将角度规范化到 `[0.0, 360.0)`，非有限值直接抛 `ValueError`。"""
    if not math.isfinite(degrees):
        raise ValueError(f"angle must be finite, got {degrees!r}")
    yaw = degrees % 360.0
    if yaw < 0.0:
        yaw += 360.0
    if abs(yaw - 360.0) < 1e-9 or abs(yaw) < 1e-9:
        return 0.0
    return yaw


def wrap_180(degrees: float) -> float:
    """将角度规范化到 `(-180.0, 180.0]`。"""
    yaw = wrap_360(degrees)
    return yaw - 360.0 if yaw > 180.0 else yaw


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


@dataclass(frozen=True)
class StepJumpTiming:
    """单跳/连跳的在线方向键精准定时释放时序（由实测 Root Motion 运动学推导）。"""

    post_space_hold_seconds: float
    landing_settle_seconds: float
    inter_step_delay_seconds: float
    expected_jump_meters: float
    max_approach_seconds: float = 2.4
    poll_interval_seconds: float = 0.045


@dataclass(frozen=True)
class MotionProfile:
    """CN-0.2 标定运动学参数配置。"""

    TURN_TOLERANCE_DEG = 2.0
    WALK_MPS_DEFAULT = 2.9924
    SPRINT_MPS_DEFAULT = 4.339
    SLOW_MPS_DEFAULT = 0.875
    WALK_SHORT_DEAD_TIME_MS = 95.0
    WALK_STEADY_DEAD_TIME_MS = 167.1
    SPRINT_STEADY_DEAD_TIME_MS = 41.1
    SLOW_WALK_DEAD_TIME_MS = 40.0

    profile_id: str = "CN-0.2"
    walk_mps: float = WALK_MPS_DEFAULT
    sprint_mps: float = SPRINT_MPS_DEFAULT
    slow_mps: float = SLOW_MPS_DEFAULT
    jump_seconds: float = 0.95
    # 实机标定：[␣] 跳跃为固定 1.228m ± 0.004m 的 Root Motion 跨距；
    # 点按 Space 后 0.20s 内抬起方向键、再静候 0.80s 完成落地收招，避免落地后过冲。
    step_root_motion_m: float = 1.228
    step_post_space_hold_seconds: float = 0.20
    step_landing_settle_seconds: float = 0.80
    up_interval: float = 1.117
    down_interval: float = 1.017

    def step_execution_timing(self, count: int = 1, *, up: bool = True) -> StepJumpTiming:
        """返回在线执行单跳/连跳台阶的精准定时抬键参数。"""
        interval = self.up_interval if up else self.down_interval
        single_span = self.step_post_space_hold_seconds + self.step_landing_settle_seconds
        inter_delay = max(0.0, interval - single_span) if count >= 2 else 0.0
        return StepJumpTiming(
            post_space_hold_seconds=self.step_post_space_hold_seconds,
            landing_settle_seconds=self.step_landing_settle_seconds,
            inter_step_delay_seconds=inter_delay,
            expected_jump_meters=self.step_root_motion_m,
        )

    def validate(self) -> None:
        """校验关键标定常数的有限性与物理正性约束。"""
        for value in (
            self.walk_mps,
            self.sprint_mps,
            self.slow_mps,
            self.jump_seconds,
            self.step_root_motion_m,
        ):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"Positive finite calibration parameter expected, got {value!r}")
        if (
            not math.isfinite(self.step_post_space_hold_seconds)
            or not (0.0 <= self.step_post_space_hold_seconds <= self.jump_seconds)
            or not math.isfinite(self.step_landing_settle_seconds)
            or self.step_landing_settle_seconds < 0.0
            or not math.isfinite(self.up_interval)
            or self.up_interval < 0.0
            or not math.isfinite(self.down_interval)
            or self.down_interval < 0.0
            or not self.profile_id.strip()
        ):
            raise ValueError("Invalid calibration profile parameters.")


class DeadReckoningKinematics:
    """CN-0.2 2.5D 航位推算运动学（连续弦长按键时长/距离互逆计算与自适应重探预算）。"""

    WALK_SPEED_MPS: float = MotionProfile.WALK_MPS_DEFAULT
    TRIMMED_DRIFT_CELLS_PER_CELL: float = 0.035
    UNTRIMMED_DRIFT_CELLS_PER_CELL: float = 0.062

    @classmethod
    def compute_uncertainty_delta_cells(
        cls,
        distance_m: float,
        turn_angle_deg: float,
        is_bearing_trimmed: bool,
        *,
        meters_per_cell: float = 0.6,
    ) -> float:
        """估算单段盲走产生的位置不确定度增量（格）。"""
        if not math.isfinite(distance_m) or distance_m <= 0.0:
            return 0.0
        dist_cells = distance_m / meters_per_cell
        rate = cls.TRIMMED_DRIFT_CELLS_PER_CELL if is_bearing_trimmed else cls.UNTRIMMED_DRIFT_CELLS_PER_CELL
        abs_turn = abs(wrap_180(turn_angle_deg)) if math.isfinite(turn_angle_deg) else 0.0
        turn_var = 0.28 if abs_turn >= 60.0 else (0.10 if abs_turn >= 25.0 else 0.0)
        return dist_cells * rate + turn_var

    @staticmethod
    def compute_adaptive_reprobe_budget(
        corridor_clearance_cells: float,
        is_bearing_trimmed: bool,
    ) -> tuple[float, float]:
        """根据走廊净空与航向修偏状态返回 `(distance_budget_m, uncertainty_budget_cells)`。"""
        if corridor_clearance_cells >= 2.5 and is_bearing_trimmed:
            return (28.0, 3.6)
        if corridor_clearance_cells >= 1.5:
            return (22.0 if is_bearing_trimmed else 20.0, 3.2)
        return (14.0, 2.2)

    @staticmethod
    def cn_turn_loss_seconds(turn_angle_deg: float, *, continuous: bool = False) -> float:
        """国服 CN-0.2 实机标定的起步/连续转向等效时间损耗（秒）。

        - 静止起步（`continuous=False`）：`0°..45°=0.070s`、`90°=0.260s`、`180°=0.170s` 线性分段插值；
        - 连续不停顿切弦（`continuous=True`，路点间不抬键）：仅计入角色圆弧转向损耗
          （`<20°:0s`、`20°..65°:0.035s`、`65°..125°:0.065s`、`>125°:0.110s`）。
        """
        if not math.isfinite(turn_angle_deg):
            return 0.0 if continuous else 0.070
        abs_deg = abs(wrap_180(turn_angle_deg))
        if continuous:
            if abs_deg < 20.0:
                return 0.0
            if abs_deg < 65.0:
                return 0.035
            if abs_deg <= 125.0:
                return 0.065
            return 0.110
        if abs_deg <= 45.0:
            return 0.070
        if abs_deg <= 90.0:
            return 0.070 + ((abs_deg - 45.0) / 45.0) * (0.260 - 0.070)
        return 0.260 + ((abs_deg - 90.0) / 90.0) * (0.170 - 0.260)

    @classmethod
    def compute_cn_chord_hold_s(
        cls,
        distance_m: float,
        *,
        speed_mps: float = MotionProfile.WALK_MPS_DEFAULT,
        modulator_speed_factor: float = 1.0,
        turn_angle_deg: float = 0.0,
        continuous: bool = False,
        min_hold_s: float = 0.060,
    ) -> float:
        """计算国服任意连续角度弦段的精确按键持续时长（秒）。"""
        if not math.isfinite(distance_m) or distance_m <= 0.0:
            return 0.0
        eff_v = max(0.5, float(speed_mps)) * _clamp(float(modulator_speed_factor), 0.70, 1.0)
        loss_s = cls.cn_turn_loss_seconds(turn_angle_deg, continuous=continuous)
        return max(float(min_hold_s), (float(distance_m) / eff_v) + loss_s)

    @classmethod
    def estimate_cn_chord_meters(
        cls,
        elapsed_s: float,
        *,
        speed_mps: float = MotionProfile.WALK_MPS_DEFAULT,
        modulator_speed_factor: float = 1.0,
        turn_angle_deg: float = 0.0,
        continuous: bool = False,
    ) -> float:
        """按实耗按键时长反算弦段已推进的物理距离（米），用于中途中断时无损记账。"""
        if not math.isfinite(elapsed_s) or elapsed_s <= 0.0:
            return 0.0
        loss_s = cls.cn_turn_loss_seconds(turn_angle_deg, continuous=continuous)
        eff_t = max(0.0, float(elapsed_s) - loss_s)
        eff_v = max(0.5, float(speed_mps)) * _clamp(float(modulator_speed_factor), 0.70, 1.0)
        return eff_t * eff_v


class ContinuousVectorModulator:
    """一阶 ΔΣ 主轴长按连续角度 WASD 调制器。

    - 固定视角下保持主轴按键全程不松（零抬键刹车滑行），仅按 40 ms 节拍调制垂直副轴；
    - 副轴占空比采用 Unity 归一化对角输入精确解：`p = tanθ / (1/√2 + (1 - 1/√2) * tanθ)`；
    - 支持传入实测 `dt_s` 做时间加权 ΔΣ 积分，抵消截屏/调度抖动对平均航向的拉偏。
    """

    INV_SQRT2: float = 1.0 / math.sqrt(2.0)
    TICK_SECONDS: float = 0.040
    # 40 ms 调制下 Unity 角色转向平滑使实际合速度略高于瞬切理论下界 cos(22.5°)=0.9239（实测 ~0.966）。
    SMOOTHING_RECOVERY: float = 0.55

    def __init__(self, rel_yaw_deg: float) -> None:
        self.rel_yaw_deg: float = wrap_180(float(rel_yaw_deg))
        rad = math.radians(self.rel_yaw_deg)
        uf = math.cos(rad)
        ur = math.sin(rad)
        abs_f, abs_r = abs(uf), abs(ur)
        sign_f = 1.0 if uf >= 0.0 else -1.0
        sign_r = 1.0 if ur >= 0.0 else -1.0

        if abs_f >= abs_r:
            self._major: tuple[float, float] = (sign_f, 0.0)
            self._minor: tuple[float, float] = (0.0, sign_r)
            tan_theta = abs_r / max(1e-9, abs_f)
        else:
            self._major = (0.0, sign_r)
            self._minor = (sign_f, 0.0)
            tan_theta = abs_f / max(1e-9, abs_r)

        if tan_theta < 0.03:
            self.duty: float = 0.0
            self.ideal_speed_factor: float = 1.0
            self.effective_speed_factor: float = 1.0
        elif tan_theta > 0.96:
            self.duty = 1.0
            self.ideal_speed_factor = 1.0
            self.effective_speed_factor = 1.0
        else:
            inv = self.INV_SQRT2
            p = tan_theta / (inv + (1.0 - inv) * tan_theta)
            self.duty = _clamp(p, 0.0, 1.0)
            self.ideal_speed_factor = math.hypot((1.0 - self.duty) + self.duty * inv, self.duty * inv)
            self.effective_speed_factor = 1.0 - (1.0 - self.SMOOTHING_RECOVERY) * (1.0 - self.ideal_speed_factor)
        self._acc_s: float = 0.0
        self._last_minor_on: bool = False
        self._started: bool = False

    @property
    def is_modulated(self) -> bool:
        """是否处于需要周期切换副轴的连续调制态（非纯正交/纯 45° 对角）。"""
        return 0.0 < self.duty < 1.0

    def reset(self) -> None:
        self._acc_s = 0.0
        self._last_minor_on = False
        self._started = False

    def tick(self, dt_s: float | None = None) -> tuple[float, float]:
        """推进一拍调制状态，返回可直接送入 `driver.move(fwd, right)` 的按键分量。"""
        if self.duty <= 0.0:
            self._last_minor_on = False
            self._started = True
            return self._major
        if self.duty >= 1.0:
            self._last_minor_on = True
            self._started = True
            return (self._major[0] + self._minor[0], self._major[1] + self._minor[1])
        h = self.TICK_SECONDS
        if self._started:
            step = h if dt_s is None else max(0.0, float(dt_s))
            self._acc_s += (self.duty - (1.0 if self._last_minor_on else 0.0)) * step
            self._acc_s = _clamp(self._acc_s, -0.40, 0.40)
        self._started = True
        want_minor = self._acc_s >= (0.5 - self.duty) * h - 1e-12
        self._last_minor_on = want_minor
        if want_minor:
            return (self._major[0] + self._minor[0], self._major[1] + self._minor[1])
        return self._major


__all__ = [
    "ContinuousVectorModulator",
    "DeadReckoningKinematics",
    "MotionProfile",
    "StepJumpTiming",
    "wrap_180",
    "wrap_360",
]

"""纯状态机 S-curve 平滑 180° 转镜掉头伺服（零 `cv2` / `numpy` / I/O 依赖）。

方向约定严格对齐 `CoastalFishingAction._turn_around` 与 `analyze_coastline`：
- `old_ocean_side == "left"` → `new_side = "right"`, `turn_sign = -1`（向旧海侧左转，扫过开阔海面）；
- `old_ocean_side == "right"` → `new_side = "left"`, `turn_sign = +1`（向旧海侧右转，扫过开阔海面）；
- `steer_err_x > 0` 恒表示需右转（`dx > 0`），`steer_err_x < 0` 恒表示需左转（`dx < 0`），
  故 `steer_err_x * turn_sign < 0` 表示轻微过头，触发限次反向微修。
- 全程累积精确有符号 `net_yaw_dx`（含主旋转、过冲微调与回拉），便于外层在任何失败路径
  调用 `_unwind_yaw(runtime, net_yaw_dx)` 回正视角后再回退常规掉头。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class SmoothTurnConfig:
    """S-curve 平滑连续 180° 转镜掉头参数配置（实机 180° 约需 `1350~1650 dx`，预留至 `2100 dx`）。"""

    # 长于角色 ~0.25s 原地转身动画，确保卡阻后能真正退离岩壁/弯角。
    backoff_s: float = 0.48
    ramp_end_dx: int = 180
    ramp_min_dx: int = 75
    ramp_max_dx: int = 95
    cruise_end_dx: int = 620
    cruise_dx: int = 130
    late_search_dx: int = 110
    converge_start_dx: int = 560
    fine_min_dx: int = 35
    fine_max_dx: int = 85
    fine_kp: float = 0.30
    reverse_min_dx: int = 35
    reverse_max_dx: int = 55
    max_reverse_adjusts: int = 3
    min_turn_dx: int = 580
    max_total_dx: int = 2100
    max_duration_s: float = 4.8
    min_ocean_px: int = 20_000
    min_verify_ocean_ratio: float = 0.04
    tight_err_px: float = 95.0
    edge_err_px: float = 125.0
    edge_confirm_frames: int = 2
    max_ahead_water: float = 0.28
    max_inland_ocean_ratio: float = 0.14
    rollback_max_step_dx: int = 105


@dataclass(frozen=True)
class SmoothTurnStep:
    """`SmoothTurnServo` 单步输出（由外层执行 `relative_camera(ctrl, yaw_dx, 0)` 或轻退）。"""

    action: Literal["backoff", "yaw", "rollback", "locked", "fallback"]
    yaw_dx: int = 0
    backoff_s: float = 0.0
    target_side: str = ""
    total_yaw_dx: int = 0
    reason: str = ""

    @property
    def net_yaw_dx(self) -> int:
        """累计有符号水平转镜像素（`total_yaw_dx` 的显式语义别名）。"""
        return int(self.total_yaw_dx)


def _score_turn_candidate(
    oc_px: int,
    ahead_w: float,
    has_ahead_coast: bool,
    steer_err_x: float | None,
) -> float:
    """评估候选掉头朝向质量：封顶海面像素收益，重奖前岸切向并惩罚偏角与前方深海。"""
    base = min(float(max(0, int(oc_px))), 180_000.0)
    ahead_bonus = 60_000.0 if has_ahead_coast else 0.0
    err_pen = abs(float(steer_err_x)) * 60.0 if steer_err_x is not None else 20_000.0
    aw = max(0.0, float(ahead_w))
    ahead_pen = 60_000.0 * min(1.0, aw) + 80_000.0 * max(0.0, aw - 0.28)
    return base + ahead_bonus - err_pen - ahead_pen


class SmoothTurnServo:
    """海岸岩石/死角受阻后的平滑连续 180° 转镜掉头伺服。"""

    def __init__(
        self,
        old_ocean_side: str,
        config: SmoothTurnConfig | None = None,
        *,
        close_to_rock: bool = False,
        prefer_side_override: str | None = None,
    ) -> None:
        if old_ocean_side not in ("left", "right"):
            raise ValueError(f"old_ocean_side must be 'left' or 'right', got {old_ocean_side!r}")
        if prefer_side_override is not None and prefer_side_override not in ("left", "right"):
            raise ValueError(f"prefer_side_override must be 'left', 'right', or None, got {prefer_side_override!r}")
        self.old_ocean_side: str = old_ocean_side
        self.new_side: str = (
            prefer_side_override
            if prefer_side_override in ("left", "right")
            else ("right" if old_ocean_side == "left" else "left")
        )
        # 始终向旧海侧扫过开阔海面掉头，避免转镜擦过内陆岩壁丢海。
        self.turn_sign: int = -1 if old_ocean_side == "left" else 1
        self.config: SmoothTurnConfig = SmoothTurnConfig() if config is None else config

        self.stage: Literal["backoff", "turn", "rollback", "locked", "fallback"] = "turn"
        self.net_yaw_dx: int = 0
        self.max_progress_yaw_dx: int = 0
        self.total_abs_dx: int = 0
        self.step_count: int = 0
        self.reverse_adjusts: int = 0
        self.edge_confirm_streak: int = 0
        self.best_target: tuple[float, int, str] | None = None  # (score, net_yaw_dx, side)
        self.best_any: tuple[float, int, str] | None = None
        self.locked_side: str = ""
        self._start_at: float | None = None
        self._rollback_goal: tuple[int, str, str] | None = None  # (target_yaw, side, reason)
        self._fallback_reason: str = "no_ocean_seen"
        self.reset(close_to_rock=close_to_rock)

    @property
    def progress_yaw_dx(self) -> int:
        """沿 `turn_sign` 目标掉头方向的净转动进度（`px`）。"""
        return int(self.net_yaw_dx * self.turn_sign)

    def reset(self, *, close_to_rock: bool = False) -> None:
        self.stage = "backoff" if close_to_rock else "turn"
        self.net_yaw_dx = 0
        self.max_progress_yaw_dx = 0
        self.total_abs_dx = 0
        self.step_count = 0
        self.reverse_adjusts = 0
        self.edge_confirm_streak = 0
        self.best_target = None
        self.best_any = None
        # 未真正锁定前保持为空字符串，杜绝失败路径静默沿用旧/期望方向误报成功。
        self.locked_side = ""
        self._start_at = None
        self._rollback_goal = None
        self._fallback_reason = "no_ocean_seen"

    def invalidate_lock(self, reason: str = "post_pitch_verify_failed") -> SmoothTurnStep:
        """压回最俯视复核未通过时显式清空锁定方向并切回 `fallback`，保留 `net_yaw_dx` 供外层回正。"""
        self.stage = "fallback"
        self.locked_side = ""
        self._rollback_goal = None
        self._fallback_reason = reason
        return SmoothTurnStep(
            action="fallback",
            target_side="",
            total_yaw_dx=self.net_yaw_dx,
            reason=reason,
        )

    def _enter_rollback(self) -> SmoothTurnStep:
        # 仅允许回拉到已确认翻面的目标侧 `best_target`；严禁回拉到 `old_ocean_side` 导致继续撞同一块石头。
        if self.best_target is not None and self.best_target[2] != self.old_ocean_side:
            _, gy, gs = self.best_target
            self._rollback_goal = (gy, gs, "rollback_best_target")
            self.stage = "rollback"
            return self._step_rollback()
        self.stage = "fallback"
        self.locked_side = ""
        self._fallback_reason = "no_target_side_ocean" if self.best_any is not None else "no_ocean_seen"
        return SmoothTurnStep(
            action="fallback",
            target_side="",
            total_yaw_dx=self.net_yaw_dx,
            reason=self._fallback_reason,
        )

    def _step_rollback(self) -> SmoothTurnStep:
        assert self._rollback_goal is not None
        target_yaw, cand_side, reason = self._rollback_goal
        delta = target_yaw - self.net_yaw_dx
        if delta == 0:
            self.stage = "locked"
            self.locked_side = cand_side
            return SmoothTurnStep(
                action="locked",
                yaw_dx=0,
                target_side=cand_side,
                total_yaw_dx=self.net_yaw_dx,
                reason=reason,
            )
        max_step = max(1, int(self.config.rollback_max_step_dx))
        mag = min(abs(delta), max_step)
        dx = mag if delta > 0 else -mag
        self.net_yaw_dx += dx
        self.total_abs_dx += mag
        self.step_count += 1
        return SmoothTurnStep(
            action="rollback",
            yaw_dx=dx,
            target_side=cand_side,
            total_yaw_dx=self.net_yaw_dx,
            reason=reason,
        )

    def _compute_s_curve_dx(
        self,
        *,
        obs_side: str | None,
        has_ahead_coast: bool,
        steer_err_x: float | None,
        inland_ocean_ratio: float = 0.0,
    ) -> tuple[int, str] | None:
        """计算单步 S-curve yaw；返回 `None` 表示反向微修超限应转入 `rollback`。"""
        cfg = self.config
        prog = max(0, self.progress_yaw_dx)
        in_converge = prog >= cfg.converge_start_dx or self.reverse_adjusts > 0

        # 收敛区按 steer_err_x 比例减速微调；内陆侧仍有海面说明未转离旧岸，禁止反向倒退。
        if (
            in_converge
            and (obs_side == self.new_side or has_ahead_coast)
            and steer_err_x is not None
            and float(inland_ocean_ratio) < cfg.max_inland_ocean_ratio
        ):
            err = float(steer_err_x)
            if err * self.turn_sign < 0.0:
                if self.reverse_adjusts >= int(cfg.max_reverse_adjusts):
                    return None
                self.reverse_adjusts += 1
                mag = int(round(abs(err) * cfg.fine_kp))
                mag = max(int(cfg.reverse_min_dx), min(int(cfg.reverse_max_dx), mag))
                return (-self.turn_sign * mag, "fine_reverse_adjust")
            mag = int(round(abs(err) * cfg.fine_kp))
            mag = max(int(cfg.fine_min_dx), min(int(cfg.fine_max_dx), mag))
            rem = cfg.max_total_dx - prog
            if rem > 0:
                mag = min(mag, max(1, rem))
            return (self.turn_sign * mag, "fine_converge")

        if prog < cfg.ramp_end_dx:
            ratio = float(prog) / float(max(1, cfg.ramp_end_dx))
            mag = int(round(cfg.ramp_min_dx + (cfg.ramp_max_dx - cfg.ramp_min_dx) * ratio))
            tag = "ramp_up"
        elif prog < cfg.cruise_end_dx:
            mag = int(cfg.cruise_dx)
            tag = "cruise"
        else:
            mag = int(cfg.late_search_dx)
            tag = "search_slow"

        rem = cfg.max_total_dx - prog
        if rem > 0:
            mag = min(mag, rem)
        return (self.turn_sign * max(1, mag), tag)

    def step(
        self,
        *,
        now: float,
        obs_side: str | None = None,
        oc_px: int = 0,
        has_ahead_coast: bool = False,
        steer_err_x: float | None = None,
        ahead_w: float = 0.0,
        inland_ocean_ratio: float = 0.0,
        any_has_ahead_coast: bool | None = None,
        any_steer_err_x: float | None = None,
    ) -> SmoothTurnStep:
        """单步评估当前视角并输出 `backoff` / `yaw` / `rollback` / `locked` / `fallback`。"""
        if self.stage == "locked":
            return SmoothTurnStep(
                action="locked", target_side=self.locked_side, total_yaw_dx=self.net_yaw_dx, reason="already_locked"
            )
        if self.stage == "fallback":
            return SmoothTurnStep(
                action="fallback", target_side="", total_yaw_dx=self.net_yaw_dx, reason=self._fallback_reason
            )
        if self.stage == "backoff":
            self.stage = "turn"
            return SmoothTurnStep(
                action="backoff",
                backoff_s=float(self.config.backoff_s),
                target_side=self.new_side,
                total_yaw_dx=0,
                reason="close_to_rock_backoff",
            )
        if self.stage == "rollback":
            return self._step_rollback()

        cfg = self.config
        now_f = float(now)
        if self._start_at is None:
            self._start_at = now_f
        elapsed = now_f - self._start_at
        prog = self.progress_yaw_dx
        if prog > self.max_progress_yaw_dx:
            self.max_progress_yaw_dx = prog

        # 超过 min_turn_dx 后才记录候选与判定锁定，防止在旧海岸切向附近提前误锁。
        if prog >= cfg.min_turn_dx or (self.max_progress_yaw_dx >= cfg.min_turn_dx and self.reverse_adjusts > 0):
            if int(oc_px) >= cfg.min_ocean_px and obs_side in ("left", "right"):
                if obs_side == self.new_side:
                    sc_t = _score_turn_candidate(oc_px, ahead_w, has_ahead_coast, steer_err_x)
                    if self.best_target is None or sc_t > self.best_target[0]:
                        self.best_target = (sc_t, self.net_yaw_dx, obs_side)
                    if self.best_any is None or sc_t > self.best_any[0]:
                        self.best_any = (sc_t, self.net_yaw_dx, obs_side)
                else:
                    a_ahead = has_ahead_coast if any_has_ahead_coast is None else bool(any_has_ahead_coast)
                    a_err = steer_err_x if any_steer_err_x is None else any_steer_err_x
                    sc_a = _score_turn_candidate(oc_px, ahead_w, a_ahead, a_err)
                    if self.best_any is None or sc_a > self.best_any[0]:
                        self.best_any = (sc_a, self.net_yaw_dx, obs_side)

            basic_ok = (
                obs_side == self.new_side
                and bool(has_ahead_coast)
                and steer_err_x is not None
                and float(ahead_w) <= cfg.max_ahead_water
                and float(inland_ocean_ratio) < cfg.max_inland_ocean_ratio
            )
            if basic_ok:
                abs_err = abs(float(steer_err_x))
                if abs_err <= cfg.tight_err_px:
                    self.stage = "locked"
                    self.locked_side = self.new_side
                    return SmoothTurnStep(
                        action="locked",
                        target_side=self.new_side,
                        total_yaw_dx=self.net_yaw_dx,
                        reason="tight_lock",
                    )
                if abs_err <= cfg.edge_err_px:
                    self.edge_confirm_streak += 1
                    if self.edge_confirm_streak >= max(1, int(cfg.edge_confirm_frames)):
                        self.stage = "locked"
                        self.locked_side = self.new_side
                        return SmoothTurnStep(
                            action="locked",
                            target_side=self.new_side,
                            total_yaw_dx=self.net_yaw_dx,
                            reason="edge_confirmed_lock",
                        )
                    return SmoothTurnStep(
                        action="yaw",
                        yaw_dx=0,
                        target_side=self.new_side,
                        total_yaw_dx=self.net_yaw_dx,
                        reason="edge_confirm_wait",
                    )
            self.edge_confirm_streak = 0

        max_abs_budget = int(round(cfg.max_total_dx * 1.35))
        if prog >= cfg.max_total_dx or elapsed >= cfg.max_duration_s or self.total_abs_dx >= max_abs_budget:
            return self._enter_rollback()

        cmd = self._compute_s_curve_dx(
            obs_side=obs_side,
            has_ahead_coast=bool(has_ahead_coast),
            steer_err_x=steer_err_x,
            inland_ocean_ratio=float(inland_ocean_ratio),
        )
        if cmd is None:
            return self._enter_rollback()
        dx, reason = cmd
        self.net_yaw_dx += dx
        self.total_abs_dx += abs(dx)
        self.step_count += 1
        return SmoothTurnStep(
            action="yaw",
            yaw_dx=dx,
            target_side=self.new_side,
            total_yaw_dx=self.net_yaw_dx,
            reason=reason,
        )


__all__ = [
    "SmoothTurnConfig",
    "SmoothTurnServo",
    "SmoothTurnStep",
]

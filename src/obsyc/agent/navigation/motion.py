"""统一的运动控制原语：冲刺检测/控制器、跳跃节流、俯视角压低与 PC `MotionDriver`。

收口原分散在 `beacon_nav.py`、`coastal_patrol.py` 及 4 个 `action/*.py` 中的重复实现，
彻底消除 `coastal_patrol -> beacon_nav._is_sprinting` 的运行时反向导入。
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import time as wall_time
from typing import Any, Literal

import cv2
import numpy as np

from obsyc.agent.img_types import Frame
from obsyc.agent.game_keys import Binding
from obsyc.agent.game_view import hud_roi

SPRINT_GLOW_ROI = (1205, 655, 43, 40)
VK_SPACE = 32
VK_LSHIFT = 160
DEFAULT_SPRINT_INTERVAL_S = 1.8
DEFAULT_JUMP_COOLDOWN_S = 0.55
_LSHIFT_BINDING = Binding("key", VK_LSHIFT)


def is_sprinting(frame: Frame | None, *, horizontal_scale: float = 1.0) -> bool:
    """检测右下角奔跑图标背后的金色径向冲刺光晕（21:9 下按贴边 HUD 映射 ROI）。"""
    if frame is None or getattr(frame, "ndim", 0) != 3 or getattr(frame, "size", 0) == 0:
        return False
    rx, ry, rw, rh = hud_roi(SPRINT_GLOW_ROI, horizontal_scale)
    if frame.shape[0] < ry + rh or frame.shape[1] < rx + rw:
        return False
    crop = frame[ry : ry + rh, rx : rx + rw]
    if crop.size == 0:
        return False
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    glow = (hsv[:, :, 0] >= 15) & (hsv[:, :, 0] <= 38) & (hsv[:, :, 1] >= 60) & (hsv[:, :, 2] >= 140)
    return float(np.mean(glow)) >= 0.08


class SprintController:
    """基于右下角金色光晕的状态化冲刺控制器（含最小切换冷却防抖）。

    同时覆盖两类调用方式：
    - 巡逻模式（`use_adapter_wait=False`）：优先键盘 `sprint` 绑定或 `VK_LSHIFT`（避开鼠标右键副作用），
      失焦时仅在 `allow_background_input()` 放行下走 `click_window_key`。
    - 街市桥钓模式（`use_adapter_wait=True`, `min_interval_s=1.1`）：调用 `adapter.check()`
      与 `adapter.wait(0.04, restore=False)`，保持原有暂停/恢复语义不变。
    """

    def __init__(
        self,
        *,
        min_interval_s: float = DEFAULT_SPRINT_INTERVAL_S,
        hold_s: float = 0.04,
        last_toggle_at: float = -999.0,
        use_adapter_wait: bool = False,
        is_sprinting_fn: Callable[[Any], bool] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
        max_unconfirmed_toggles: int = 0,
    ) -> None:
        self.min_interval_s = float(min_interval_s)
        self.hold_s = float(hold_s)
        self.last_toggle_at = float(last_toggle_at)
        self.use_adapter_wait = bool(use_adapter_wait)
        self._is_sprinting_fn = is_sprinting_fn
        self._sleep_fn = sleep_fn
        self.max_unconfirmed_toggles = max(0, int(max_unconfirmed_toggles))
        self._unconfirmed_on_toggles = 0

    def is_active(self, frame: Any) -> bool:
        """读取当前帧的冲刺激活状态。"""
        fn = is_sprinting if self._is_sprinting_fn is None else self._is_sprinting_fn
        return bool(fn(frame))

    def sync(
        self,
        adapter: Any,
        frame: Any,
        *,
        want: bool,
        now: float,
        runtime: Any | None = None,
        last_toggle_at: float | None = None,
        prefer_binding: bool = True,
        check_adapter: bool = False,
    ) -> float:
        """按目标冲刺态切换 `LShift`，返回最新的 `last_toggle_at` 时间戳。"""
        ref_last = self.last_toggle_at if last_toggle_at is None else last_toggle_at
        if (runtime is not None and getattr(runtime, "stopped", False)) or (now - ref_last) < self.min_interval_s:
            return ref_last

        if self.use_adapter_wait:
            active = self.is_active(frame)
            if active:
                self._unconfirmed_on_toggles = 0
            if active == bool(want):
                return ref_last
            if want and self.max_unconfirmed_toggles > 0 and self._unconfirmed_on_toggles >= self.max_unconfirmed_toggles:
                return ref_last
            if check_adapter:
                adapter.check()
            bind = self._resolve_binding(adapter) if prefer_binding else _LSHIFT_BINDING
            adapter._down(bind)
            try:
                adapter.wait(self.hold_s, restore=False)
            finally:
                adapter._up(bind)
            self._unconfirmed_on_toggles = (self._unconfirmed_on_toggles + 1) if want else 0
            self.last_toggle_at = now
            return now

        if frame is None:
            return ref_last
        fg_fn = getattr(adapter, "foreground", None)
        if not callable(fg_fn):
            return ref_last
        active = self.is_active(frame)
        if active:
            self._unconfirmed_on_toggles = 0
        if active == bool(want):
            return ref_last
        if want and self.max_unconfirmed_toggles > 0 and self._unconfirmed_on_toggles >= self.max_unconfirmed_toggles:
            return ref_last

        sprint_b = (getattr(adapter, "bindings", {}) or {}).get("sprint") if prefer_binding else None
        use_binding = sprint_b is not None and getattr(sprint_b, "kind", "") == "key"
        vk = int(getattr(sprint_b, "code", VK_LSHIFT)) if use_binding else VK_LSHIFT

        if not fg_fn():
            bg_ok = getattr(adapter, "allow_background_input", None)
            click_bg = getattr(adapter, "click_window_key", None)
            if callable(bg_ok) and bg_ok() and callable(click_bg):
                click_bg(vk, seconds=self.hold_s)
                self._unconfirmed_on_toggles = (self._unconfirmed_on_toggles + 1) if want else 0
                self.last_toggle_at = now
                return now
            return ref_last

        bind = sprint_b if use_binding else Binding("key", vk)
        sleeper = wall_time.sleep if self._sleep_fn is None else self._sleep_fn
        adapter._down(bind)
        try:
            sleeper(self.hold_s)
        finally:
            adapter._up(bind)
        self._unconfirmed_on_toggles = (self._unconfirmed_on_toggles + 1) if want else 0
        self.last_toggle_at = now
        return now

    @staticmethod
    def _resolve_binding(adapter: Any) -> Any:
        sprint_b = (getattr(adapter, "bindings", {}) or {}).get("sprint")
        if sprint_b is not None and getattr(sprint_b, "kind", "") == "key":
            return sprint_b
        return Binding("key", VK_LSHIFT)

    def reset_unconfirmed(self) -> None:
        """在松开前进键后复位未确认冲刺切换计数，允许下一段冲刺再次轻点一次 `LShift`。"""
        self._unconfirmed_on_toggles = 0

    def reset(self, last_toggle_at: float = -999.0) -> None:
        """重置冷却计时与未确认冲刺切换计数。"""
        self.last_toggle_at = float(last_toggle_at)
        self._unconfirmed_on_toggles = 0


def tap_jump_key(
    adapter: Any,
    jump_binding: Any,
    *,
    hold_s: float = 0.05,
    sleep_fn: Callable[[float], None] | None = None,
) -> None:
    """轻点跳跃键并在 `finally` 中确保释放，防止按键粘滞。"""
    if jump_binding is None:
        return
    sleeper = wall_time.sleep if sleep_fn is None else sleep_fn
    adapter._down(jump_binding)
    try:
        sleeper(hold_s)
    finally:
        adapter._up(jump_binding)


class JumpThrottler:
    """跳跃按键节流器，避免连续帧重复触发跳跃。"""

    def __init__(
        self,
        cooldown_s: float = DEFAULT_JUMP_COOLDOWN_S,
        *,
        hold_s: float = 0.05,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        self.cooldown_s = float(cooldown_s)
        self.hold_s = float(hold_s)
        self.last_jump_at = -999.0
        self._sleep_fn = sleep_fn

    def can_jump(self, now: float) -> bool:
        """判断当前时刻是否已过跳跃冷却期。"""
        return (float(now) - self.last_jump_at) >= self.cooldown_s

    def try_jump(
        self,
        adapter: Any,
        jump_binding: Any,
        *,
        now: float,
        prompt_visible: bool | None = None,
    ) -> bool:
        """满足冷却、按键绑定且画面跳跃键可见（若显式传入）时执行一次跳跃。"""
        if prompt_visible is False:
            return False
        if jump_binding is None or not self.can_jump(now):
            return False
        tap_jump_key(adapter, jump_binding, hold_s=self.hold_s, sleep_fn=self._sleep_fn)
        self.last_jump_at = float(now)
        return True

    def reset(self) -> None:
        """重置冷却计时。"""
        self.last_jump_at = -999.0


@dataclass(frozen=True)
class StepJumpOutcome:
    """在线台阶跳精准定时释放执行结果。"""

    jumps_triggered: int
    triggered_at_s: tuple[float, ...]
    elapsed_s: float
    timed_out: bool
    aborted_blocked: bool = False


def execute_timed_step_jump(
    *,
    press_dir: Callable[[], None],
    release_dir: Callable[[], None],
    tap_jump: Callable[[], bool],
    has_prompt: Callable[[], bool],
    post_space_hold_s: float = 0.20,
    landing_settle_s: float = 0.80,
    inter_step_delay_s: float = 0.0,
    step_count: int = 1,
    max_approach_s: float = 2.4,
    poll_interval_s: float = 0.045,
    sleep_fn: Callable[[float], None] = wall_time.sleep,
    monotonic_fn: Callable[[], float] = wall_time.monotonic,
    should_stop: Callable[[], bool] | None = None,
    should_abort_blocked: Callable[[], bool] | None = None,
) -> StepJumpOutcome:
    """在线执行单跳或连续双跳：视觉命中 `[␣]` 后立即点按跳跃并按实测空中窗口精准抬起方向键。

    点按 `Space` 后仅保持方向键 `post_space_hold_s`（默认 0.20 s，严格早于 0.95 s 落地）即刻抬键，
    再以空键状态等待 `landing_settle_s`（0.80 s）完成固定 1.228 m Root Motion 落地收招，
    从执行层彻底消除落地后顺势多走 2~2.5 m 的过冲误差；若未亮起 `[␣]` 且 `should_abort_blocked`
    判定受阻停滞，立即抬键早退，避免对着不可跳障碍或空气墙硬怼到超时。
    """
    steps = max(1, int(step_count))
    hold_after = max(0.0, float(post_space_hold_s))
    settle_after = max(0.0, float(landing_settle_s))
    inter_delay = max(0.0, float(inter_step_delay_s))
    approach_budget = max(0.1, float(max_approach_s))
    poll_s = max(0.005, float(poll_interval_s))

    t_start = float(monotonic_fn())
    triggered_times: list[float] = []
    timed_out = False
    aborted_blocked = False
    dir_held = False

    def _safe_release() -> None:
        nonlocal dir_held
        if dir_held:
            dir_held = False
            release_dir()

    try:
        for step_idx in range(steps):
            if should_stop is not None and should_stop():
                break
            press_dir()
            dir_held = True
            step_t0 = float(monotonic_fn())
            fired = False
            while True:
                if should_stop is not None and should_stop():
                    break
                if has_prompt():
                    fired_t = float(monotonic_fn())
                    issued = tap_jump()
                    # 仅当回调明确返回 True（确认实际发出跳跃输入）时才累计跳跃与等待落地收招，避免 None 被误判为成功。
                    if issued is True:
                        triggered_times.append(fired_t - t_start)
                        if hold_after > 0.0:
                            sleep_fn(hold_after)
                        _safe_release()
                        if settle_after > 0.0:
                            sleep_fn(settle_after)
                        fired = True
                        break
                if should_abort_blocked is not None and should_abort_blocked():
                    aborted_blocked = True
                    break
                elapsed_step = float(monotonic_fn()) - step_t0
                if elapsed_step >= approach_budget:
                    timed_out = True
                    break
                sleep_fn(min(poll_s, max(0.0, approach_budget - elapsed_step)))
            _safe_release()
            if not fired:
                break
            if step_idx + 1 < steps and inter_delay > 0.0:
                sleep_fn(inter_delay)
    finally:
        _safe_release()

    return StepJumpOutcome(
        jumps_triggered=len(triggered_times),
        triggered_at_s=tuple(triggered_times),
        elapsed_s=max(0.0, float(monotonic_fn()) - t_start),
        timed_out=timed_out,
        aborted_blocked=aborted_blocked,
    )


def pitch_to_top_down(
    runtime: Any,
    adapter: Any,
    *,
    steps: int = 7,
    dy_step: int = 200,
    step_delay: float = 0.03,
    settle_delay: float = 0.12,
    relative_camera_fn: Callable[[Any, int, int], Any] | None = None,
) -> None:
    """将第三人称镜头平滑压低至最俯视视角。"""
    if relative_camera_fn is None:
        from .controller import relative_camera as cam_fn
    else:
        cam_fn = relative_camera_fn
    adapter.check()
    for _ in range(steps):
        if runtime.stopped:
            return
        cam_fn(runtime.controller, 0, dy_step)
        runtime.sleep(step_delay)
    runtime.sleep(settle_delay)


class ForegroundMotionDriver:
    """PC 端 `MotionDriver` 实现，薄封装 `ForegroundInput` 与 `relative_camera`。"""

    def __init__(
        self,
        runtime: Any,
        adapter: Any,
        *,
        relative_camera_fn: Callable[[Any, int, int], Any] | None = None,
        sprint_controller: SprintController | None = None,
        deadzone: float = 0.15,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        self.runtime = runtime
        self.adapter = adapter
        self._relative_camera_fn = relative_camera_fn
        self.sprint_controller = SprintController(sleep_fn=sleep_fn) if sprint_controller is None else sprint_controller
        self.deadzone = float(deadzone)
        self._sleep_fn = sleep_fn
        self._held_fb: str | None = None
        self._held_lr: str | None = None

    def _sync_axis(self, attr: Literal["_held_fb", "_held_lr"], desired: str | None) -> None:
        current = self._held_fb if attr == "_held_fb" else self._held_lr
        bindings = getattr(self.adapter, "bindings", {}) or {}
        if current == desired:
            # 真实 ForegroundInput（含 held 集合）的 _down 原生幂等且首行执行 check() 前台守卫，
            # 同向持续移动时继续调用可避免绕过前台等待或在切窗清空按键后丢键；轻量假桩保持短路。
            if desired is not None and isinstance(getattr(self.adapter, "held", None), set):
                cur_b = bindings.get(desired)
                if cur_b is not None:
                    self.adapter._down(cur_b)
            return
        # 反向切换时必须先释放旧键并立即清空缓存状态，防止后续 _down 抛错导致 _held_* 残留旧方向。
        if current is not None:
            old_b = bindings.get(current)
            if old_b is not None:
                self.adapter._up(old_b)
            setattr(self, attr, None)
        if desired is not None:
            new_b = bindings.get(desired)
            if new_b is not None:
                self.adapter._down(new_b)
                setattr(self, attr, desired)

    def move(self, fwd: float, strafe: float) -> None:
        """按归一化前后/左右分量同步 WASD 按住状态。"""
        dz = self.deadzone
        want_fb = "forward" if fwd > dz else ("backward" if fwd < -dz else None)
        want_lr = "right" if strafe > dz else ("left" if strafe < -dz else None)
        self._sync_axis("_held_fb", want_fb)
        self._sync_axis("_held_lr", want_lr)

    def turn(self, dx: int, dy: int = 0) -> None:
        """发送相对镜头旋转增量。"""
        ix, iy = int(dx), int(dy)
        if ix == 0 and iy == 0:
            return
        if self._relative_camera_fn is None:
            from .controller import relative_camera as cam_fn
        else:
            cam_fn = self._relative_camera_fn
        cam_fn(self.runtime.controller, ix, iy)

    def jump(self) -> None:
        """轻点跳跃键并在 `finally` 中安全抬起。"""
        jump_b = (getattr(self.adapter, "bindings", {}) or {}).get("jump")
        tap_jump_key(self.adapter, jump_b, sleep_fn=self._sleep_fn)

    def set_sprint(self, want: bool, *, frame: Any | None = None, now: float = 0.0) -> None:
        """按当前帧金色冲刺光晕与冷却窗口同步冲刺状态。"""
        self.sprint_controller.sync(
            self.adapter,
            frame,
            want=want,
            now=now,
            runtime=self.runtime,
        )

    def release_all(self) -> None:
        """释放底层输入适配器全部按住的键鼠状态。"""
        try:
            self.adapter.release()
        finally:
            self._held_fb = None
            self._held_lr = None

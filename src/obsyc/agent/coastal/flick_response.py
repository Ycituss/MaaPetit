"""Coastal fishing flick response."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Literal

import numpy as np

from obsyc.agent.img_types import Frame
from obsyc.agent.flick_calibration import FlickTrial, MotionContext

from .models import CastReticle
from .cast_settings import (
    _CAST_AIM_STEP_SETTLE_S,
    _CAST_DIRECT_SAMPLE_GAP_S,
    _CAST_DIRECT_MAX_SAMPLES,
    _CAST_CHUNK_GAP_S,
    _CAST_DIRECT_NEAR_PX,
    _CAST_DIRECT_DRIFT_PX,
)
from .adaptive_tracker import CoastalAdaptiveTracker
from .reticle_servo import _ReticleServo, _AdaptiveReticleServo
from .target_tracking import _TrackedFish, _MicroProbing, _AimPhase, _phase_target
from .aim_state import _CastResponse, _ExitNeedCancelPull

if TYPE_CHECKING:
    from obsyc.agent.protocols import RuntimeProtocol


@dataclass(frozen=True)
class _FlickGateAction:
    """Outcome of the flick response-wait gate after `response.deadline` expires."""

    kind: Literal["continue", "retry", "fallthrough", "cancel"]
    exit_state: _ExitNeedCancelPull | None = None
    clear_settling: bool = False
    clear_history: bool = False
    extend_deadline: bool = False


def _evaluate_flick_response_timeout(
    *,
    ret: CastReticle,
    frame: Frame,
    cur_target: _TrackedFish | None,
    settling: bool,
    retry_used: bool,
    retry_pixels: Frame | None,
    response: _CastResponse,
    servo: _ReticleServo,
    move_bg: tuple[float, float],
    runtime: RuntimeProtocol,
) -> tuple[_FlickGateAction, Frame | None]:
    """Decide how to proceed when a flick move has not met its progress threshold by deadline."""
    detail = servo.response_detail(ret, response.samples, bg_shift=move_bg)
    clamped = servo.is_clamped(ret, bg_shift=move_bg)
    resp_sample = servo.response(ret, bg_shift=move_bg)
    actual_world = resp_sample[1] if resp_sample is not None else 0.0

    # Dry-land (`red`) recovery: never instant-kill a flick just because it landed on shore
    # or deflected across a cliff edge. Fall back to live fish rescan + closed-loop steering,
    # letting `_update_clamp_state` cancel cleanly only after 3 consecutive true clamps.
    if ret.state == "red":
        if not response.frame_updated:
            runtime.log(f"红圈落点画面未更新，转入闭环复核：{detail}。", detail=True)
            return (_FlickGateAction(kind="fallthrough", clear_settling=True), None)
        if clamped:
            runtime.log(f"红圈落点移动受限，转入闭环脱困复核：{detail}。", detail=True)
            return (_FlickGateAction(kind="fallthrough", clear_settling=True, clear_history=False), None)
        runtime.log(f"红圈落点偏离预期方向，清除本次运动样本并继续闭环拉回水面：{detail}。", detail=True)
        return (_FlickGateAction(kind="fallthrough", clear_settling=True, clear_history=True), None)

    if settling:
        if response.frame_updated and not clamped and actual_world >= 12.0:
            runtime.log(f"首段落点偏离预期方向但已产生位移，转入闭环纠偏：{detail}。", detail=True)
            return (_FlickGateAction(kind="fallthrough", clear_settling=True, clear_history=True), None)
        runtime.log(f"首段落点未达响应阈值，转入闭环纠偏：{detail}。", detail=True)
        return (_FlickGateAction(kind="fallthrough", clear_settling=True), None)

    if retry_used:
        runtime.log(f"纠偏响应仍未达阈值，保持闭环等待：{detail}。", detail=True)
        return (_FlickGateAction(kind="fallthrough", clear_settling=True), None)

    # One extra observation, without a predicted position hint. Do not
    # replay an old delta: rescan the target and recompute the correction.
    if retry_pixels is None:
        runtime.log(f"纠偏响应不足，复测落点：{detail}。", detail=True)
        return (_FlickGateAction(kind="continue"), frame[::16, ::16].copy())
    if np.array_equal(retry_pixels, frame[::16, ::16]):
        runtime.log(f"纠偏复测画面未更新，延长观察等待：{detail}。", detail=True)
        return (_FlickGateAction(kind="continue", extend_deadline=True), None)
    runtime.log(f"纠偏复测仍未响应，重新定位后限幅重试：{detail}。", detail=True)
    return (_FlickGateAction(kind="retry", clear_history=True), None)


@dataclass
class _FlickSettler:
    """Tracks post-flick observation samples while compensating for camera follow/elevation shift."""

    active: bool = False
    count: int = 0
    previous_sample: CastReticle | None = None
    previous_pixels: Frame | None = None
    previous_world_gap: float | None = None

    def start(self) -> None:
        self.active = True
        self.count = 0
        self.previous_sample = None
        self.previous_pixels = None
        self.previous_world_gap = None

    def stop(self) -> None:
        self.active = False
        self.count = 0
        self.previous_sample = self.previous_pixels = None
        self.previous_world_gap = None

    def observe(
        self,
        *,
        ret: CastReticle,
        frame: Frame,
        cur_target: _TrackedFish,
        move_bg: tuple[float, float],
        last_step_bg: tuple[float, float],
        servo: _ReticleServo,
        tracker: CoastalAdaptiveTracker,
        trial: FlickTrial | None,
        runtime: RuntimeProtocol,
    ) -> tuple[Literal["continue", "done", "cancel"], float]:
        """Observe one post-flick frame; returns `(action, sleep_s)`."""
        shifted_tx = cur_target.x + move_bg[0]
        shifted_ty = cur_target.y + move_bg[1]
        gap = math.hypot(ret.cx - shifted_tx, ret.cy - shifted_ty)
        self.count += 1
        previous = self.previous_sample
        step_bg_x, step_bg_y = last_step_bg
        raw_drift = math.hypot(ret.cx - previous.cx, ret.cy - previous.cy) if previous else 0.0
        world_drift = (
            math.hypot((ret.cx - previous.cx) - step_bg_x, (ret.cy - previous.cy) - step_bg_y)
            if previous
            else 0.0
        )
        bg_speed = math.hypot(step_bg_x, step_bg_y)
        pixels = frame[::16, ::16]
        duplicate = self.previous_pixels is not None and raw_drift == 0 and np.array_equal(self.previous_pixels, pixels)
        moving = world_drift > _CAST_DIRECT_DRIFT_PX
        cam_settling = bg_speed > 10.0
        if trial is not None and self.previous_world_gap is not None and (gap - self.previous_world_gap) >= 24.0:
            trial.pending = None
            runtime.log("甩狙跳过学习：首段明显回弹。", detail=True)
        fast_exit_far = (
            not isinstance(servo, _AdaptiveReticleServo)
            and self.count >= 2
            and not duplicate
            and not cam_settling
            and gap > _CAST_DIRECT_NEAR_PX
            and world_drift <= 18.0
        )
        keep_observing = ret.state != "hit" and (previous is None or duplicate or cam_settling or (moving and not fast_exit_far))
        status = "重复画面" if duplicate else "继续观察" if keep_observing else "结束观察"
        runtime.log(
            f"首段复测：落点 {ret.state} ({ret.cx},{ret.cy})，距目标 {gap:.0f}px，"
            f"帧间位移 {world_drift:.0f}px，{status}。", detail=True,
        )
        if keep_observing:
            if self.count >= _CAST_DIRECT_MAX_SAMPLES:
                runtime.log("首段观察达上限，保留当前落点转入闭环微调。", detail=True)
                servo.clear_history()
                if trial:
                    trial.pending = None
                self.stop()
                return ("done", 0.0)
            self.previous_sample = ret
            self.previous_pixels = pixels.copy()
            self.previous_world_gap = gap
            if isinstance(servo, _AdaptiveReticleServo):
                return ("continue", 0.016)
            near_or_moving = gap <= _CAST_DIRECT_NEAR_PX or moving
            return ("continue", _CAST_AIM_STEP_SETTLE_S if near_or_moving else _CAST_DIRECT_SAMPLE_GAP_S)
        if moving or duplicate:
            servo.clear_history()
        if not isinstance(servo, _AdaptiveReticleServo):
            tracker.record_flick_result(
                overshot=ret.state != "hit" and servo.crossed_target(ret, cur_target, bg_shift=move_bg),
            )
        self.previous_world_gap = None
        return ("done", 0.0)


def _reset_recovery(servo: _ReticleServo, settler: _FlickSettler) -> None:
    servo.clear_history()
    settler.stop()
    if servo.trial:
        servo.trial.pending = servo.trial.current = None


@dataclass
class _ReticleReveal:
    steps: int = 0
    previous: Frame | None = None

    def advance(
        self, frame: Frame, runtime: RuntimeProtocol, servo: _ReticleServo, settler: _FlickSettler,
        move_fn: Callable[..., object],
    ) -> bool:
        # One bounded sequence per cast (155 px total). Reused capture buffers
        # must not trigger successive pushes on a frozen image.
        if self.steps >= 3 or (self.previous is not None and np.array_equal(self.previous, frame)):
            return False
        _reset_recovery(servo, settler)
        if not self.steps:
            runtime.log("未识别到抛竿落点，疑似被岸边草地遮挡，尝试上移落点显露。", detail=True)
        distance = (35, 50, 70)[self.steps]
        dy = min(servo.chunk_budget * 260, max(1, round(distance * servo.gain_y)))
        self.steps += 1
        self.previous = frame.copy()
        return servo.send_split(
            runtime.controller, None, 0, int(-dy), move_fn=move_fn,
            between_chunks=lambda: runtime.sleep(_CAST_CHUNK_GAP_S),
        ) != (0, 0)


def _record_flick_input(
    trial: FlickTrial, phase: _AimPhase, servo: _ReticleServo, sent: tuple[int, int], direct: bool,
) -> None:
    target = _phase_target(phase)
    before, trial.current = trial.current, None
    if trial.pending is not None or before is None or target is None:
        trial.pending = None
        return
    if trial.pond_motion and trial.pond_motion.first_at is None and before.reticle_state == "miss":
        trial.pond_motion.first_at = before.captured_at
    speed = (target.vx, target.vy) if target.vel_samples >= 2 else (0.0, 0.0)
    if trial.pond_motion and trial.pond_motion.pre_hold_velocity is not None:
        speed = trial.pond_motion.pre_hold_velocity
    trial.pending = MotionContext(
        before, sent, servo.aim_y, trial.frame_h, servo._vertical_scale,
        (sent[0] / trial.gain(0), sent[1] * servo._vertical_scale / trial.gain(1)), direct,
        perspective=trial.perspective(before.reticle_xy[0], servo.aim_x, sent[1], servo._vertical_scale),
        probing=isinstance(phase, _MicroProbing) and phase.step > 0,
        speed=speed,
    )

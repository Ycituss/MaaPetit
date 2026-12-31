"""Coastal fishing reticle servo."""

from __future__ import annotations

from collections.abc import Callable
import math
from typing import TYPE_CHECKING

import cv2

from obsyc.agent.adaptive_flick import (
    AdaptiveProfile,
    AxisResponse,
    SwimTrack,
    camera_shift,
    safe_lead,
    scene_sample,
)
from obsyc.agent.img_types import Frame
from obsyc.agent.flick_calibration import ADAPTIVE_GAIN_MAX, FlickTrial, plan_z

from .models import FishShadow, CastReticle
from .cast_settings import (
    _MICRO_SWEEP_OFFSETS,
    _CAST_DIRECT_SETTLE_S,
    _CAST_DIRECT_MAX_TRAVEL_ERROR,
    _CAST_CHUNK_GAP_S,
    _CAST_MAX_CHUNKS,
    _CAST_DIRECT_MIN_DISTANCE,
    _CAST_DIRECT_DRIFT_PX,
)
from .adaptive_tracker import CoastalAdaptiveTracker
from .target_tracking import (
    _ReticleHistory,
    _TrackedFish,
    _MicroProbing,
    _NudgeHit,
    _NudgeSlipped,
    _NudgeOutcome,
    _accept_any_reticle,
)

if TYPE_CHECKING:
    from obsyc.agent.protocols import RuntimeProtocol


def _split_reticle_move(
    dx: int, dy: int, *, max_dy_chunk: int = 260, max_dx_chunk: int | None = None,
) -> list[tuple[int, int]]:
    """Distribute the requested delta across legal inputs without rounding drift."""
    if dx == 0 and dy == 0:
        return []
    count = max(1, math.ceil(abs(dy) / max_dy_chunk))
    if max_dx_chunk is not None:
        count = max(count, math.ceil(abs(dx) / max_dx_chunk))
    if count == 1:
        return [(dx, dy)]
    chunks = []
    prev_x = prev_y = 0
    for index in range(1, count + 1):
        x, y = round(dx * index / count), round(dy * index / count)
        chunks.append((x - prev_x, y - prev_y))
        prev_x, prev_y = x, y
    return chunks


class _ReticleServo:
    """Encapsulates mouse-delta -> screen-pixel gain calibration, clamping, and reticle moves."""

    def __init__(self, tracker: CoastalAdaptiveTracker, vertical_scale: float, *, flick: bool = False) -> None:
        self.flick = flick
        # A long or short first move alone does not prove that sensitivity changed.
        # Require agreement from the next independent correction in this cast.
        self._gain_candidate: dict[int, tuple[int, float]] = {}
        self._sample_consumed = False
        self._tracker = tracker
        self._vertical_scale = float(vertical_scale)
        self._history = _ReticleHistory()
        # Unknown axes use a control fallback only. It never enters the fitted response.
        self.trial = (
            tracker._flick_trial
            if flick and isinstance(tracker._flick_trial, FlickTrial)
            else None
        )
        self._base_y = self.trial.gain(1) if self.trial else 3.2
        # Snapshot before allow_flick() consumes the consecutive-overrun guard.
        # A single suspect sample alone does not invalidate the learned gains.
        self._guard_pond = tracker.flick_overran or (
            self.trial is not None and self.trial.pond_motion is not None
            and any(d.candidate is not None for d in tracker._flick_model.detectors)
        )
        self.aim_x = self.aim_y = 0.0
        self.move_seq = 0
        self.near_move = False
        self.chunk_budget: float = float(_CAST_MAX_CHUNKS)
        saved_gain = tracker.reticle_gain
        if self.trial:
            saved_gain = (self.trial.gain(0), self._base_y) if any(a.weight for a in self.trial.frozen) else None
        if saved_gain is not None:
            self.gain_x = float(saved_gain[0])
            self.gain_y = float(saved_gain[1]) / self._vertical_scale
            self.calibrated = True
        else:
            self.gain_x = 3.2
            self.gain_y = 3.2 / self._vertical_scale
            self.calibrated = False

    def predict_hint(self) -> tuple[int, int] | None:
        return self._history.predict_hint(self.gain_x, self.gain_y)

    def clear_history(self) -> None:
        self._history.clear()
        self._gain_candidate.clear()

    def calibrate(
        self,
        ret: CastReticle,
        *,
        direct: bool = False,
        bg_shift: tuple[float, float] = (0.0, 0.0),
    ) -> None:
        motion_sample = self._history.motion_sample(ret, bg_shift=bg_shift)
        if motion_sample is None or self._sample_consumed:
            return
        self._sample_consumed = True
        sent_dx, sent_dy, drx, dry = motion_sample

        def learn(axis: int, sent: int, delta: int, gain: float) -> float | None:
            if abs(sent) < 40 or (self.flick and (abs(sent) < 60 or ret.state == "red")):
                return None
            if abs(delta) < (12 if self.flick else 6):
                # A substantial command with no travel may have hit the cast limit.
                # Unlike a tiny adjustment, it invalidates the earlier estimate.
                self._gain_candidate.pop(axis, None)
                return None
            candidate = self._gain_candidate.pop(axis, None)
            observed = sent / delta
            if not 0.35 <= observed <= 12.0:
                return None
            # Reject delayed input and travel clipped at the cast boundary independently
            # per axis. Retain the motion history for clamp detection.
            expected = sent / gain
            tolerance = max(8.0, abs(expected) * _CAST_DIRECT_MAX_TRAVEL_ERROR)
            if (direct or self.flick) and abs(delta - expected) > tolerance:
                if not self.flick or abs(delta) < 20:
                    return None
                if direct:
                    if 0.5 * gain <= observed <= 2 * gain:
                        self._gain_candidate[axis] = (sent, observed)
                    return None
                if candidate is not None:
                    first_sent, first_gain = candidate
                    same_direction = first_sent * sent > 0
                    if same_direction == (first_gain > gain) and abs(first_gain - observed) <= first_gain * 0.10:
                        weight = 0.8 if first_gain > gain else 0.95
                        return gain + weight * (min(first_gain, observed) - gain)
                return None
            if self.flick and direct and abs(sent) < 120:
                return None
            # Restore the original servo's response on the locked camera. Keep
            # first-move observations conservative during the camera transition.
            weight = 0.20 if self.flick and direct else 0.45
            return (1.0 - weight) * gain + weight * observed

        gx = learn(0, sent_dx, drx, self.gain_x)
        gy = learn(1, sent_dy, dry, self.gain_y)
        if gx is not None or gy is not None:
            self.gain_x = gx if gx is not None else self.gain_x
            self.gain_y = gy if gy is not None else self.gain_y
            self.calibrated = True
            if not self.flick:
                self._tracker.record_reticle_gain(
                    self.gain_x, self.gain_y * self._vertical_scale, observed=(gx is not None, gy is not None),
                )

    def response(
        self,
        ret: CastReticle,
        *,
        bg_shift: tuple[float, float] = (0.0, 0.0),
        include_consumed: bool = False,
    ) -> tuple[float, float, float] | None:
        """Background animation is not evidence of movement along the commanded axis."""
        sample = self._history.motion_sample(ret, bg_shift=bg_shift)
        if sample is None or (self._sample_consumed and not include_consumed):
            return None
        dx, dy, rx, ry = sample
        ex, ey = dx / max(self.gain_x, 0.1), dy / max(self.gain_y, 0.1)
        travel = math.hypot(ex, ey)
        if travel < 10.0:
            return None
        progress = (rx * ex + ry * ey) / travel
        return travel, math.hypot(rx, ry), progress

    def awaiting_response(
        self,
        ret: CastReticle,
        *,
        near: bool = False,
        bg_shift: tuple[float, float] = (0.0, 0.0),
    ) -> bool:
        sample = self.response(ret, bg_shift=bg_shift)
        if sample is None:
            return False
        travel, _, progress = sample
        threshold = min(4.0, travel * 0.25) if near else min(8.0, travel * 0.35)
        return progress < threshold

    def response_detail(
        self,
        ret: CastReticle,
        count: int,
        *,
        bg_shift: tuple[float, float] = (0.0, 0.0),
    ) -> str:
        sample = self.response(ret, bg_shift=bg_shift)
        prev = self._history.prev_ret
        if sample is None or prev is None:
            return ""
        travel, actual, progress = sample
        bg_tag = (
            f"，镜头平移 ({bg_shift[0]:+.0f},{bg_shift[1]:+.0f})"
            if math.hypot(bg_shift[0], bg_shift[1]) >= 4.0
            else ""
        )
        return (
            f"落点 ({prev.cx},{prev.cy}) → ({ret.cx},{ret.cy}){bg_tag}，预计 {travel:.1f}px，"
            f"实际 {actual:.1f}px，沿输入方向 {progress:.1f}px，采样 {count} 次，"
            f"疑似移动受限={'是' if self.is_clamped(ret, bg_shift=bg_shift) else '否'}"
        )

    def crossed_target(
        self,
        ret: CastReticle,
        target: _TrackedFish,
        *,
        bg_shift: tuple[float, float] = (0.0, 0.0),
    ) -> bool:
        prev = self._history.prev_ret
        if prev is None:
            return False
        # Compare post-move reticle against the camera-shifted target position.
        return any(
            (before - aim_before) * (after - aim_after) < 0 and abs(after - aim_after) > _CAST_DIRECT_DRIFT_PX
            for before, after, aim_before, aim_after in (
                (prev.cx, ret.cx, target.x, target.x + bg_shift[0]),
                (prev.cy, ret.cy, target.y, target.y + bg_shift[1]),
            )
        )

    def is_clamped(
        self,
        ret: CastReticle,
        *,
        bg_shift: tuple[float, float] = (0.0, 0.0),
    ) -> bool:
        sample = self.response(ret, bg_shift=bg_shift, include_consumed=True)
        prev = self._history.prev_ret
        if sample is None or prev is None:
            return False
        travel, actual, progress = sample
        # Camera jitter can inflate world distance at the boundary. Require
        # both a stationary screen ring and insufficient forward progress.
        raw = math.hypot(ret.cx - prev.cx, ret.cy - prev.cy)
        if self.near_move and progress >= min(4.0, travel * 0.25):
            return False
        return actual < min(6.0, travel * 0.25) or (
            raw < 6.0 and progress < min(6.0, travel * 0.15)
        )

    def has_motion_sample(self, ret: CastReticle) -> bool:
        return self._history.motion_sample(ret) is not None

    def send_single(
        self,
        controller: object,
        ret: CastReticle,
        dx: int,
        dy: int,
        *,
        move_fn: Callable[..., object],
    ) -> bool:
        self._history.clear()
        if not (dx or dy) or move_fn(controller, dx, dy, humanize=False) is False:
            self._gain_candidate.clear()
            if self.trial:
                self.trial.pending = None
            return False
        self.move_seq += 1
        self._sample_consumed = False
        self.near_move = True
        self._history.record(ret, (dx, dy))
        return True

    def send_split(
        self,
        controller: object,
        ret: CastReticle | None,
        dx: int,
        dy: int,
        *,
        move_fn: Callable[..., object],
        between_chunks: Callable[[], None] | None = None,
        near: bool = False,
    ) -> tuple[int, int]:
        self._history.clear()
        self._sample_consumed = False
        self.near_move = near
        sx = sy = 0
        for index, (x, y) in enumerate(_split_reticle_move(dx, dy, max_dx_chunk=460)):
            if index and between_chunks:
                between_chunks()
            if move_fn(controller, x, y, humanize=False) is False:
                break
            sx += x
            sy += y
        if sx or sy:
            self.move_seq += 1
        if (sx, sy) != (dx, dy) or not (sx or sy):
            self.clear_history()
            if self.trial:
                self.trial.pending = None
        elif ret is not None:
            self._history.record(ret, (sx, sy))
        return sx, sy

    def limit_time(self, remaining: float) -> None:
        gaps = int((remaining - _CAST_DIRECT_SETTLE_S) / _CAST_CHUNK_GAP_S)
        self.chunk_budget = float(max(1, min(_CAST_MAX_CHUNKS, 1 + gaps)))

    def limits(self, x: int, y: int) -> tuple[int, int]:
        def limit(axis: int, base: int, gain: float, chunk: int) -> int:
            confidence = self.trial.confidence(axis) if self.trial else self._tracker._reticle_samples[axis]
            if confidence and self.flick:
                base = round(base * max(1.0, gain / 3.2))
            return int(min(base, chunk * self.chunk_budget))
        return limit(0, x, self.gain_x, 460), limit(1, y, self.gain_y, 260)

    def passive_x(self, ret: CastReticle, dy: int) -> float:
        if not self.trial:
            return 0.0
        p = self.trial.perspective(ret.cx, self.aim_x, dy, self._vertical_scale)
        return self.trial.frozen[0].coupling * p

    @property
    def full_pond_move(self) -> bool:
        return (self.trial is not None and self.trial.pond_motion is not None
                and not self._guard_pond and not self._tracker.flick_overran)

    def approach_move(
        self,
        ret: CastReticle,
        aim_x: float,
        aim_y: float,
        dist: float,
        *,
        direct: bool = False,
        center: bool = False,
    ) -> tuple[int, int]:
        ex = aim_x - ret.cx
        ey = aim_y - ret.cy
        if self.trial:
            self.aim_x, self.aim_y = aim_x, aim_y
            self.trial.z = plan_z(ret.cy, aim_y, self.trial.frame_h)
            base = self.trial.gain(1)
            self.gain_y *= base / self._base_y
            self._base_y = base
        if self.full_pond_move:
            # The aim point already includes safe fish travel. Cover it in one
            # observation interval, scaling both axes together only for time.
            dy = round(ey * self.gain_y)
            dx = round((ex - self.passive_x(ret, dy)) * self.gain_x)
            motion = self.trial.pond_motion if self.trial else None
            if motion and motion.device and self.trial and self.calibrated:
                # Acceleration acts on each relative input, not the total sweep.
                y_shape = self.trial.gain(1) * self.trial.frozen[1].predict(0)[0] / self._vertical_scale
                # Perspective is a function of vertical image travel, independent
                # of how many accelerated mouse counts produce that travel.
                passive = self.passive_x(ret, round(ey * self.trial.gain(1) / self._vertical_scale))
                adjusted = motion.device.command(
                    ex - passive, ey * y_shape, self.gain_x, self.gain_y / y_shape, int(self.chunk_budget),
                )
                if adjusted is not None:
                    return adjusted
            scale = max(1.0, abs(dx) / (460 * self.chunk_budget), abs(dy) / (260 * self.chunk_budget))
            return round(dx / scale), round(dy / scale)
        if direct and dist > _CAST_DIRECT_MIN_DISTANCE:
            # Use one feedback interval, even if the vertical input needs splitting.
            # Budget more chunks only after observing the relevant axes. Keep the
            # single-input limits separate from the total travel budget.
            dx, dy = ex * self.gain_x, ey * self.gain_y
            fraction = self._tracker.direct_fraction(ex, ey)
            # Launching a flick from dry land (`red`) across an elevated bank can drop
            # the camera ~80px mid-flight; keep slight undershoot so it lands on water.
            if ret.state == "red":
                fraction = min(fraction, 0.82)
            # On high-sensitivity devices retain a margin while reversing overshoot.
            if self._tracker.flick_overran:
                fraction = min(fraction, 0.90)
            budget = (4, 7, 10)[self._tracker.direct_confidence(ex, ey)]
            max_dx, max_dy = self.limits(budget * 460, budget * 260)
            limit = max(abs(dx) / max_dx, abs(dy) / max_dy)
            if limit > 1.0:
                fraction = min(fraction, 1.0 / limit)
            sent_y = round(dy * fraction)
            sent_x = round((ex * fraction - self.passive_x(ret, sent_y)) * self.gain_x)
            return max(-max_dx, min(max_dx, sent_x)), sent_y

        # Coarse-to-fine approach: take brisk steps while far (>150 px), then smoothly
        # brake into fine micro-steps as the reticle nears the fish so it settles near
        # center instead of overshooting past the fish onto the seaward side.
        # On dry land (`red`) the reticle cannot lock onto a fish anyway, so keep full
        # recovery speed across all distances to pull it back onto water rapidly.
        if ret.state == "red":
            if dist > 150.0:
                scale_boost, max_dx, max_dy = 0.92, 460, 250
            elif dist > 75.0:
                scale_boost, max_dx, max_dy = 0.88, 380, 240
            else:
                scale_boost, max_dx, max_dy = 0.85, 260, 200
        elif dist > 150.0:
            scale_boost = 0.85
            max_dx = 320
            max_dy = 210
        elif dist > 75.0:
            scale_boost = 0.68
            max_dx = 260
            max_dy = 180
        else:
            scale_boost = 0.85 if center else 0.55
            max_dx = 160
            max_dy = 125
        if not self.calibrated:
            scale_boost = min(scale_boost, 0.78)
            max_dx = min(max_dx, 360)
        max_dx, max_dy = self.limits(max_dx, max_dy)
        min_step_err = 3.0 if ret.state == "red" else 5.0

        def bounded(error: float, gain: float, cap: int) -> int:
            delta = round(error * gain)
            if not delta and abs(error) >= min_step_err:
                delta = 1 if error > 0 else -1
            return max(-cap, min(cap, delta))

        dy = bounded(ey * scale_boost, self.gain_y, max_dy)
        return bounded(ex * scale_boost - self.passive_x(ret, dy), self.gain_x, max_dx), dy

    def probe_move(self, ret: CastReticle, phase: _MicroProbing) -> tuple[int, int]:
        off_x, off_y = _MICRO_SWEEP_OFFSETS[phase.step - 1]
        probe_x = phase.anchor[0] + off_x * phase.scale
        probe_y = phase.anchor[1] + off_y * phase.scale
        max_dx, max_dy = self.limits(320, 220)
        dx = max(-max_dx, min(max_dx, round((probe_x - ret.cx) * self.gain_x)))
        dy = max(-max_dy, min(max_dy, round((probe_y - ret.cy) * self.gain_y)))
        return (dx, dy)

    def try_nudge_with_rollback(
        self,
        runtime: RuntimeProtocol,
        ret: CastReticle,
        dx: int,
        dy: int,
        *,
        detect_reticle: Callable[[Frame, tuple[int, int] | None], CastReticle | None],
        move_fn: Callable[..., object],
        accept_post: Callable[[CastReticle], bool] = _accept_any_reticle,
        accept_back: Callable[[CastReticle], bool] = _accept_any_reticle,
    ) -> _NudgeOutcome:
        """Apply a bounded solid-lock nudge and step back immediately if it slips off solid."""
        if not self.send_single(runtime.controller, ret, dx, dy, move_fn=move_fn):
            return _NudgeSlipped(last_frame=runtime.capture())
        runtime.sleep(0.065)
        post = runtime.capture()
        post_hint = (
            int(round(ret.cx + dx / max(self.gain_x, 1.0))),
            int(round(ret.cy + dy / max(self.gain_y, 1.0))),
        )
        post_ret = detect_reticle(post, post_hint)
        if post_ret is not None and post_ret.state == "hit" and accept_post(post_ret):
            return _NudgeHit(ret=post_ret, frame=post, rolled_back=False)

        self.clear_history()
        if self.trial:
            self.trial.pending = self.trial.current = None
        if move_fn(runtime.controller, -dx, -dy, humanize=False) is False:
            return _NudgeSlipped(last_frame=post)
        self.move_seq += 1
        runtime.sleep(0.065)
        back = runtime.capture()
        back_ret = detect_reticle(back, (ret.cx, ret.cy))
        if back_ret is not None and back_ret.state == "hit" and accept_back(back_ret):
            return _NudgeHit(ret=back_ret, frame=back, rolled_back=True)
        # The inverse input is not represented by the original nudge sample.
        self.clear_history()
        return _NudgeSlipped(last_frame=back)


class _AdaptiveReticleServo(_ReticleServo):
    """Reuse input splitting and the lock/release guards without training Flick Cast."""

    def __init__(self, tracker: CoastalAdaptiveTracker, vertical_scale: float, profile: AdaptiveProfile) -> None:
        super().__init__(tracker, vertical_scale, flick=True)
        self.trial = None  # Only the original flick strategy trains the fish-relative model.
        self.profile = profile
        self.x, self.y = profile.begin()
        self._before: Frame | None = None
        self._after: Frame | None = None
        self.shift: tuple[float, float] | None = None
        self.just_confirmed = False
        self._probe_first = profile.probe_next
        self._regions: dict[int, tuple[tuple[int, int], float]] = {}
        self._local_used = False
        self._reference: _TrackedFish | None = None
        self.swim: SwimTrack | None = None
        self._motion_origin: _TrackedFish | None = None
        self._sent_gains = (1.0, 1.0)
        self._lead_input = (0, 0)
        self.bank: tuple[int, int] | None = None
        self.lead = (0.0, 0.0)
        self._refresh_gains()

    def _refresh_gains(self) -> None:
        self.gain_x = self.x.working_gain
        self.gain_y = self.y.working_gain / self._vertical_scale

    def _clear_input(self) -> None:
        # A failed release check consumes the previous command, not necessarily
        # the track. Never use that command again for calibration or clamping.
        super().clear_history()
        self._before = self._after = self.shift = None
        self._reference = self._motion_origin = None
        self.bank = None
        self.just_confirmed = False

    def clear_history(self) -> None:
        self._clear_input()
        if self.swim is not None:
            self.swim.reset()
        self.lead = (0.0, 0.0)

    def prepare_sample(
        self, frame: Frame, ret: CastReticle, *, eligible: bool, reference: _TrackedFish | None = None,
    ) -> None:
        self._before = scene_sample(frame) if eligible else None
        self._reference = reference if eligible and not self._local_used and ret.state == 'miss' else None
        if self.swim is not None:
            # A rejected solid lock may be the start of a new motion interval,
            # but never a calibration reference (even if the next ring is dashed).
            self._motion_origin = reference if eligible and not self._local_used and ret.state in ('hit', 'miss') else None
            self._sent_gains = self.gain_x, self.gain_y
            if self._motion_origin is None:
                self.swim.reset()
        self._after = self.shift = None

    def measure(self, frame: Frame) -> None:
        # Called once for EACH response frame, including repeated polls with the
        # same mutable capture buffer. Never compare two successive polls instead
        # of the pre-command image and the latest one.
        prev = self._history.prev_ret
        self.shift = self._after = None
        if prev is not None and self._before is not None and not self._sample_consumed:
            self._after = scene_sample(frame)
            self.shift = camera_shift(self._before, self._after, (prev.cx, prev.cy))

    def response(
        self, ret: CastReticle, *, bg_shift: tuple[float, float] = (0.0, 0.0), include_consumed: bool = False,
    ) -> tuple[float, float, float] | None:
        if self._sample_consumed and not include_consumed:
            return None
        sample = self._history.motion_sample(ret, bg_shift=self.shift or bg_shift)
        if sample is None:
            return None
        dx, dy, rx, ry = sample
        ex, ey = dx / self.gain_x, dy / self.gain_y
        travel = math.hypot(ex, ey)
        if travel < 4.0:
            return None
        return travel, math.hypot(rx, ry), (rx * ex + ry * ey) / travel

    def awaiting_response(
        self, ret: CastReticle, *, near: bool = False, bg_shift: tuple[float, float] = (0.0, 0.0),
    ) -> bool:
        sample = self.response(ret, bg_shift=bg_shift)
        if sample is None:
            return False
        travel, _, progress = sample
        # A 240-count probe can travel just 6px at the largest supported gain.
        return progress < min(4.0 if near else 5.0, travel * 0.25)

    def is_clamped(self, ret: CastReticle, *, bg_shift: tuple[float, float] = (0.0, 0.0)) -> bool:
        sample = self._history.motion_sample(ret, bg_shift=self.shift or bg_shift)
        if sample is None:
            return False
        dx, dy, rx, ry = sample
        expected = math.hypot(dx / self.gain_x, dy / self.gain_y)
        return math.hypot(dx, dy) >= 90 and math.hypot(rx, ry) < min(6.0, expected * 0.25)

    def probe_move(self, ret: CastReticle, phase: _MicroProbing) -> tuple[int, int]:
        if self.bank is None:
            return super().probe_move(ret, phase)
        nx, ny = self.bank
        length = math.hypot(nx, ny)
        if not length:
            return super().probe_move(ret, phase)
        side = (14, -14, 24, -24, 9, -9)[phase.step - 1]
        x = phase.target.x + nx - side * ny / length
        y = phase.target.y + ny + side * nx / length
        return (max(-320, min(320, round((x - ret.cx) * self.gain_x))),
                max(-220, min(220, round((y - ret.cy) * self.gain_y))))

    def center_step(
        self, offset: tuple[float, float], *, drift: float, isolated: bool, ordinary: bool, confidence: float,
    ) -> float:
        """Take one bounded step toward the *observed* fish, never a predicted point."""
        x, y = offset
        distance = math.hypot(x, y)
        if distance == 0:
            return 0.0
        base = min(0.70, 30.0 / distance)
        # Large off-center solid locks were left 40-60px away by the 30px cap.
        # Only enlarge the step when every significant axis is calibrated. Do
        # not chase a switching target, a moving camera or an uncertain lock.
        if (not ordinary or not isolated or drift > 8 or confidence < 0.65 or not 48 <= distance <= 82
                or (abs(x) > 10 and not self.x.ready) or (abs(y) > 10 and not self.y.ready)):
            return base
        # Blend the change in over 12px, with a residual margin for turns.
        maximum = min(50.0, 30.0 + (distance - 48.0) * 1.5)
        return min(0.80, maximum / distance)

    def nudging_lock(self) -> bool:
        prev = self._history.prev_ret
        return prev is not None and prev.state == "hit" and not self._sample_consumed

    def observe_move(self, frame: Frame, ret: CastReticle, *, direct: bool) -> None:
        sample = self._history.motion_sample(ret)
        prev = self._history.prev_ret
        self.just_confirmed = False
        if self._sample_consumed or sample is None or prev is None:
            return
        if self._after is None:
            self.measure(frame)
        self._sample_consumed = True
        if self._before is None or prev.state != 'miss' or ret.state == 'red' or self.is_clamped(ret):
            self._reference = None
            return
        if self.shift is None:
            # Screen travel alone includes the following camera. Defer to a fresh
            # detection of the same fish, or skip this command entirely.
            return
        self._reference = None
        dx, dy, rx, ry = sample
        sx, sy = self.shift
        for idx, (axis, sent, travel, scale) in enumerate((
            (self.x, dx, rx - sx, 1.0), (self.y, dy, ry - sy, self._vertical_scale),
        )):
            pending = axis.candidate is not None
            if axis.observe(sent, travel, scale):
                self.just_confirmed |= pending
                if math.hypot(sx, sy) <= 6 and abs(travel) >= 20:
                    self._regions[idx] = ((prev.cx, prev.cy), sent * scale / travel)
        self._refresh_gains()

    def recovered_progress(
        self, ret: CastReticle, fishes: list[FishShadow], now: float,
    ) -> bool:
        """A follow camera can cancel screen motion. Confirm closure before retrying."""
        old = self._reference
        sample = self._history.motion_sample(ret)
        if (old is None or not old.live_synced or self.shift is not None or sample is None
                or ret.state != 'miss' or not 0.0 <= now - old.last_seen_at <= 0.95):
            return False
        possible = [f for f in fishes if f.is_gold == old.is_gold and math.hypot(f.cx-old.x, f.cy-old.y) <= 120]
        if len(possible) != 1 or not 0.5 * old.area <= possible[0].area_px <= 2 * old.area:
            return False
        fish = possible[0]
        dx, dy, rx, ry = sample
        tx, ty = rx - (fish.cx - old.x), ry - (fish.cy - old.y)
        ex, ey = dx / self.gain_x, dy / self.gain_y
        expected = math.hypot(ex, ey)
        travel = math.hypot(tx, ty)
        old_gap = math.hypot(old.x - ret.cx + rx, old.y - ret.cy + ry)
        gap = math.hypot(fish.cx - ret.cx, fish.cy - ret.cy)
        return (expected >= 20 and 16 <= travel <= 2.5 * expected and old_gap - gap >= 14
                and tx * ex + ty * ey >= 0.85 * travel * expected)

    def observe_target(
        self, ret: CastReticle, fish: FishShadow, detections: list[FishShadow], now: float, runtime: RuntimeProtocol,
    ) -> None:
        """Cancel common camera translation with the change in target-to-ring error."""
        old, self._reference = self._reference, None
        sample = self._history.motion_sample(ret)
        if (old is None or not old.live_synced or sample is None or self.shift is not None
                or not self._sample_consumed
                or ret.state == 'red' or self._local_used or old.is_gold != fish.is_gold
                or not 0 <= now - old.last_seen_at <= 0.8):
            return
        fx, fy = fish.cx - old.x, fish.cy - old.y
        # Reject swaps, ambiguous schools and changes in apparent fish size.
        if (math.hypot(fx, fy) > 120 or not 0.5 * old.area <= fish.area_px <= 2 * old.area
                or sum(f.is_gold == old.is_gold and math.hypot(f.cx - old.x, f.cy - old.y) <= 120
                       for f in detections) != 1):
            return
        dx, dy, rx, ry = sample
        tx, ty = rx - fx, ry - fy
        # A large transverse change usually means the fish swam or changed identity.
        ex, ey = dx / self.gain_x, dy / self.gain_y
        if tx * ex + ty * ey < 0.78 * math.hypot(tx, ty) * math.hypot(ex, ey):
            return
        used = False
        for axis, sent, travel, scale in (
            (self.x, dx, tx, 1.0), (self.y, dy, ty, self._vertical_scale),
        ):
            if abs(sent) < 120 or abs(travel) < 24 or sent * travel <= 0:
                continue
            value = sent * scale / travel
            if not 0.5 <= value <= ADAPTIVE_GAIN_MAX:
                continue
            # Do not let one independently moving fish dislodge an established
            # gain or produce a long follow-up in the same attempt.
            if axis.confirmed and not 0.60 * axis.gain <= value <= 1.60 * axis.gain:
                continue
            pending = axis.candidate is not None
            if axis.observe(sent, travel, scale, relative=True):
                self.just_confirmed |= pending
            used = True
        if used:
            self._refresh_gains()
            runtime.log(
                f"自适应相对位移：落点 ({rx},{ry})，鱼影 ({fx:.0f},{fy:.0f})，"
                f"净移动 ({tx:.0f},{ty:.0f})，工作倍率 ({self.gain_x:.2f},{self.gain_y:.2f})。", detail=True,
            )

    def commit(self, runtime: RuntimeProtocol) -> None:
        # Limit each axis to one regional vote per verified cast.
        for idx, (xy, value) in self._regions.items():
            (self.x, self.y)[idx].record_region(xy, value)
        self.profile.commit(runtime, self.x, self.y)

    def track_local(self, target: _TrackedFish, ret: CastReticle, now: float) -> FishShadow | None:
        # Never chain template matches, classify gold, or verify release with a crop.
        allow = not self._local_used
        self._local_used = False
        if (not allow or self._before is None or self._after is None or self.shift is None
                or math.hypot(*self.shift) > 4 or target.is_gold or not target.live_synced
                or now - target.last_seen_at > 0.42 or ret.state != 'miss'):
            return None
        prev = self._history.prev_ret
        if prev is None or min(math.hypot(target.x - r.cx, target.y - r.cy) for r in (prev, ret)) < 115:
            return None
        x, y = round(target.x / 2), round(target.y / 2)
        if not 48 <= x < 592 or not 48 <= y < 312:
            return None
        patch = self._before[y-12:y+12, x-16:x+16]
        if patch.std() < 6 or patch[8:16, 10:22].mean() > patch.mean() - 4:
            return None
        scores = cv2.matchTemplate(self._after[y-40:y+40, x-44:x+44], patch, cv2.TM_CCOEFF_NORMED)
        _, peak, _, (i, j) = cv2.minMaxLoc(scores)
        scores[max(0,j-6):j+7, max(0,i-6):i+7] = -1
        if peak < 0.84 or peak - float(scores.max()) < 0.08:
            return None
        dx, dy = (i - 28) * 2, (j - 28) * 2
        if math.hypot(dx, dy) > 42 or math.hypot(target.x + dx - ret.cx, target.y + dy - ret.cy) < 85:
            return None
        self._local_used = True
        bx, by, w, h = target.box
        return FishShadow(target.x + dx, target.y + dy, target.area, (target.conf or 0) * 100,
                          (bx + dx, by + dy, w, h), 0.0, source=target.source)

    def predict_swim(
        self, ret: CastReticle, current: _TrackedFish, detections: list[FishShadow], now: float,
        water: Frame | None, runtime: RuntimeProtocol, *, failed_check: bool = False,
    ) -> None:
        """Estimate the fish displacement in the pre-command scene, not in raw screen space."""
        track = self.swim
        self.lead = (0.0, 0.0)
        origin, self._motion_origin = self._motion_origin, None
        if track is None:
            return
        def skip(reason: str) -> None:
            track.reset()
            runtime.log(f"鱼影预判跳过：{reason}。", detail=True)

        sample = self._history.motion_sample(ret)
        if origin is None or not origin.live_synced or sample is None or not self._sample_consumed:
            skip("缺少连续的有效观测")
            return
        if ret.state != 'miss' and not (failed_check and ret.state == 'hit'):
            skip("落点无效或已经锁定")
            return
        if current.last_seen_at != now or self._local_used:
            skip("未重新检测到当前鱼影")
            return
        if current.is_gold or origin.is_gold or self.bank is not None or self.is_clamped(ret):
            skip("金色鱼影、贴岸或移动受限")
            return
        dt = now - origin.last_seen_at
        if not 0.05 <= dt <= 0.75:
            skip("观测间隔超出范围")
            return
        close = [f for f in detections if math.hypot(f.cx-current.x, f.cy-current.y) <= 110]
        if (len(close) != 1 or math.hypot(close[0].cx-current.x, close[0].cy-current.y) > 1
                or not 0.55 * origin.area <= close[0].area_px <= 1.8 * origin.area):
            skip("附近多目标或鱼影大小突变")
            return
        if close[0].bank_offset is not None:
            skip("贴岸保护")
            return
        dx, dy, rx, ry = sample
        inferred = self.shift is None
        if self.shift is not None:
            sx, sy = self.shift
        else:
            # Infer pan from the applied command only on previously learned axes.
            # Never feed this measurement back into the relative gain estimator.
            if not self.x.ready or not self.y.ready:
                skip("背景配准失败且倍率尚未确认")
                return
            if math.hypot(rx, ry) < 8:
                skip("无法确认输入响应")
                return
            gx, gy = self._sent_gains
            ex, ey = dx / gx, dy / gy
            sx, sy = rx - ex, ry - ey
            if (math.hypot(sx, sy) > 125 or math.hypot(ex, ey) > 300
                    or rx * ex + ry * ey < 0.15 * (ex * ex + ey * ey)):
                skip("镜头偏移或输入响应不可信")
                return
            self._reference = None
        tx, ty = current.x - origin.x - sx, current.y - origin.y - sy
        if failed_check:
            # A new fish near the ring is not necessarily the one we followed.
            # Reject swaps in the motion-compensated frame, including a second
            # plausible fish near the old projected position.
            radius = min(135.0, 14.0 + dt * 220.0)
            if (math.hypot(tx, ty) > radius or sum(
                math.hypot(f.cx - origin.x - sx, f.cy - origin.y - sy) <= radius for f in detections
            ) != 1):
                skip("复核目标跳变或身份不明")
                return
        previous = track.ahead
        track.update(tx, ty, dt, latency=dt * 0.85, inferred=inferred)
        if track.samples:
            self.lead = safe_lead(water, current.x, current.y, track.ahead)
            if self.lead == (0.0, 0.0):
                skip("预判路径靠岸或缺少可靠水域")
                return
        elif previous == (0.0, 0.0):
            skip("静止、速度过低或位移异常")
            return
        if track.samples or previous != (0.0, 0.0):
            state = '停游/降级' if not track.samples else '起游' if track.samples == 1 else '直游'
            runtime.log(
                f"鱼影运动预判[{state}] 来源={'倍率推算' if inferred else '背景配准'}，"
                f"间隔 {dt * 1000:.0f}ms，净位移 ({tx:.1f},{ty:.1f})，"
                f"提前 ({self.lead[0]:.1f},{self.lead[1]:.1f})，上次提前量与本帧位移差 "
                f"{math.hypot(tx-previous[0], ty-previous[1]):.1f}px。", detail=True,
            )

    def resume_recheck(
        self, frame: Frame, ret: CastReticle, current: _TrackedFish, detections: list[FishShadow],
        water: Frame | None, runtime: RuntimeProtocol,
    ) -> None:
        """Consume a failed verification frame exactly once, independently of gain learning."""
        if self.swim is None:
            self.clear_history()
            return
        # The camera may have moved since the preview. Re-register the actual
        # recheck frame against the pre-input scene, not against the preview.
        prev = self._history.prev_ret
        self.shift = None
        if prev is not None and self._before is not None:
            self.shift = camera_shift(self._before, scene_sample(frame), (prev.cx, prev.cy))
        self.predict_swim(ret, current, detections, current.last_seen_at, water, runtime, failed_check=True)
        self._clear_input()

    def update_lead(self, old: _TrackedFish, new: _TrackedFish, now: float) -> None:
        self.lead = (0.0, 0.0)
        if (new.last_seen_at != now or new.vel_samples < 2 or new.vel_samples <= old.vel_samples
                or self._local_used or new.is_gold
                or self.shift is None or math.hypot(*self.shift) > 4 or new.speed < 24):
            return
        dx, dy = new.x - old.x, new.y - old.y
        if dx * old.vx + dy * old.vy < 0.85 * max(1, math.hypot(dx, dy) * old.speed):
            return
        seconds = min(0.22, max(0.06, (now - old.last_seen_at) * 0.65), 20.0 / new.speed)
        self.lead = (new.vx * seconds, new.vy * seconds)

    def approach_move(
        self, ret: CastReticle, aim_x: float, aim_y: float, dist: float, *,
        direct: bool = False, center: bool = False,
    ) -> tuple[int, int]:
        probing = direct and self._probe_first
        self._probe_first = False
        ex, ey = aim_x - ret.cx, aim_y - ret.cy
        if self.bank is not None:
            # Do not add a lead or a learned float bias back toward land.
            ex += self.bank[0]
            ey += self.bank[1]
        elif not center and dist > 50:
            bx, by = self.profile.landing_bias()
            ex += self.lead[0] - bx
            ey += self.lead[1] - by
        self.gain_x = self.x.gain_at(ret.cx, ret.cy)
        self.gain_y = self.y.gain_at(ret.cx, ret.cy) / self._vertical_scale

        def command(error: float, gain: float, axis: AxisResponse, chunk: int, probe: int, fine: int) -> int:
            ready = axis.ready
            if direct and ready and not probing:
                fraction, limit = (0.94, 4 * chunk) if axis.relative_only else (0.985, 10 * chunk)
            elif direct:
                # Scale the first sample for the native resolution. A failed long
                # cast always gets a short recovery probe, even on a 4K display.
                fraction, limit = 0.60, round(probe * (1 if probing else self.profile.scale))
            elif dist > _CAST_DIRECT_MIN_DISTANCE:
                # At high gains one legal input may move the ring only 6px.
                fraction = 0.92 if ready else 0.80
                limit = min(3 * chunk, max(chunk, round(60 * gain))) if ready else chunk
            else:
                fraction = 0.88 if center or ready else 0.68
                limit = min(2 * chunk, max(chunk, round(30 * gain))) if ready else min(chunk, round(fine * self.profile.scale))
            limit = int(min(limit, chunk * self.chunk_budget))
            return max(-limit, min(limit, round(error * gain * fraction)))

        move = (command(ex, self.gain_x, self.x, 460, 320, 180),
                command(ey, self.gain_y, self.y, 260, 240, 145))
        if self.swim is not None and self.lead != (0.0, 0.0) and not center and dist > 50 and self.bank is None:
            # Log the difference after clipping, not just the requested lead.
            self._lead_input = (
                move[0] - command(ex - self.lead[0], self.gain_x, self.x, 460, 320, 180),
                move[1] - command(ey - self.lead[1], self.gain_y, self.y, 260, 240, 145),
            )
        return move

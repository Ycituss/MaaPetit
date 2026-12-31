"""Coastal fishing aim state."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
import math
from typing import TYPE_CHECKING, Literal, Protocol

import numpy as np

from obsyc.agent.adaptive_flick import safe_lead
from obsyc.agent.img_types import Frame
from obsyc.agent.flick_calibration import FlickTrial
from obsyc.agent import video_annotations

from .models import FishShadow, select_fish_shadows, match_fish_shadow, CastReticle, AimResult
from .cast_settings import (
    _MICRO_SWEEP_OFFSETS,
    _CAST_TARGET_SNAP_RADIUS,
    _CAST_TARGET_CAMERA_SHIFT_REANCHOR_RADIUS,
    _CAST_DIRECT_MIN_DISTANCE,
)
from .reticle_servo import _AdaptiveReticleServo
from .target_tracking import (
    _fish_tracking_radius,
    _TrackedFish,
    _AwaitingTarget,
    _ApproachTarget,
    _MicroProbing,
    _AimPhase,
    _phase_target,
    _phase_first_live_snap,
    _NudgeOutcome,
)

if TYPE_CHECKING:
    from obsyc.agent.protocols import RuntimeProtocol


@dataclass
class _CastResponse:
    """Track one outstanding move, independently of camera animation and prior moves."""

    deadline: float
    near: bool
    samples: int = 0
    first_pixels: Frame | None = None
    frame_updated: bool = False
    checked_target: bool = False

    def observe(self, frame: Frame) -> None:
        self.samples += 1
        if self.frame_updated:
            return
        pixels = frame[::16, ::16]
        if self.first_pixels is None:
            self.first_pixels = pixels.copy()  # Capture buffers can be reused.
        elif not np.array_equal(self.first_pixels, pixels):
            self.frame_updated = True


@dataclass
class _AimEvidence:
    """Observational frames and ring diagnostics accumulated across one aiming attempt."""

    last_frame: Frame
    last_aim_frame: Frame | None = None
    last_ret: CastReticle | None = None
    ret_seq: int = 0
    drop_xy: tuple[int, int] | None = None
    best_ring_diag: tuple[float, int, int] = (0.0, 99, 0)
    hit_ring_diag: tuple[float, int, int] | None = None
    last_miss_frame: Frame | None = None
    last_miss_xy: tuple[int, int] | None = None
    last_red_frame: Frame | None = None
    last_red_xy: tuple[int, int] | None = None
    rejected_sources: list[str] = field(default_factory=list)

    def observe_reticle(self, frame: Frame, ret: CastReticle) -> None:
        if ret.state in ("hit", "miss"):
            self.drop_xy = (ret.cx, ret.cy)
            if ret.state == "miss":
                self.last_miss_frame = frame
                self.last_miss_xy = (ret.cx, ret.cy)
            if ret.coverage > self.best_ring_diag[0] or (
                abs(ret.coverage - self.best_ring_diag[0]) < 0.02
                and ret.transitions < self.best_ring_diag[1]
            ):
                self.best_ring_diag = (ret.coverage, ret.transitions, ret.inner_bright)
        elif ret.state == "red":
            self.record_red(frame, ret)

    def record_hit(self, frame: Frame, ret: CastReticle) -> None:
        self.last_frame = frame
        self.last_aim_frame = frame
        self.drop_xy = (ret.cx, ret.cy)
        self.hit_ring_diag = (ret.coverage, ret.transitions, ret.inner_bright)

    def record_red(self, frame: Frame, ret: CastReticle) -> None:
        self.last_red_frame = frame
        self.last_red_xy = (ret.cx, ret.cy)

    def final_ring_diag(self) -> tuple[float, int, int] | None:
        return self.hit_ring_diag or (self.best_ring_diag if self.best_ring_diag[0] > 0.0 else None)

    def build_result(
        self,
        status: str,
        frame: Frame | None,
        *,
        cancel_reason: str | None = None,
        target: _TrackedFish | None = None,
        clear_target_source: bool = False,
        released_at: float | None = None,
    ) -> AimResult:
        return AimResult(
            status,
            frame,
            self.drop_xy,
            cancel_reason=cancel_reason,
            target_source=None if (target is None or clear_target_source) else target.source,
            rejected_sources=tuple(self.rejected_sources),
            aim_frame=self.last_aim_frame,
            ring_diag=self.final_ring_diag(),
            miss_frame=self.last_miss_frame,
            miss_xy=self.last_miss_xy,
            red_frame=self.last_red_frame,
            red_xy=self.last_red_xy,
            target_box=target.box if target is not None else None,
            target_conf=target.conf if target is not None else None,
            target_is_gold=target.is_gold if target is not None else False,
            released_at=released_at,
        )


@dataclass(frozen=True)
class _ExitHitLocked:
    ret: CastReticle
    aim_frame: Frame
    target: _TrackedFish | None


@dataclass(frozen=True)
class _ExitNeedCancelPull:
    reason: str
    abort_triggered: bool
    target: _TrackedFish | None


@dataclass(frozen=True)
class _ExitStaminaExhausted:
    frame: Frame


@dataclass(frozen=True)
class _ExitUserStopped:
    frame: Frame


_LoopExit = (
    _ExitHitLocked
    | _ExitNeedCancelPull
    | _ExitStaminaExhausted
    | _ExitUserStopped
)


@dataclass(frozen=True)
class _ReleaseCastNow:
    kind: Literal["hit_cast", "fallback_cast"]
    frame: Frame
    target: _TrackedFish | None
    clear_target_source: bool = False


@dataclass(frozen=True)
class _ReleaseCancelled:
    reason: str
    on_red: bool
    target: _TrackedFish | None


@dataclass(frozen=True)
class _ReleaseStamina:
    frame: Frame


@dataclass(frozen=True)
class _ReleaseStopped:
    frame: Frame


_ReleasePlan = _ReleaseCastNow | _ReleaseCancelled | _ReleaseStamina | _ReleaseStopped


def _refresh_phase_from_scan(
    phase: _AwaitingTarget | _ApproachTarget | _MicroProbing,
    ret: CastReticle,
    all_fishes: list[FishShadow],
    now_t: float,
    *,
    track_coastal_target: bool,
    quality_policy: str,
    runtime: RuntimeProtocol,
    bg_shift: tuple[float, float] = (0.0, 0.0),
) -> _AimPhase:
    """Update the tracked fish target and velocity estimate from a camera-compensated scan."""
    if math.hypot(bg_shift[0], bg_shift[1]) >= 2.0:
        if isinstance(phase, _ApproachTarget):
            phase = replace(phase, target=phase.target.shifted(bg_shift[0], bg_shift[1]))
        elif isinstance(phase, _MicroProbing):
            phase = replace(
                phase,
                target=phase.target.shifted(bg_shift[0], bg_shift[1]),
                anchor=(phase.anchor[0] + bg_shift[0], phase.anchor[1] + bg_shift[1]),
            )
    fishes = select_fish_shadows(all_fishes, quality_policy)
    current = _phase_target(phase)
    prev_clamped = phase.clamped_streak if isinstance(phase, _ApproachTarget) else 0
    snap_miss_updated = current

    if track_coastal_target and current is not None:
        xy = (current.x, current.y)
        dt_f = now_t - current.last_seen_at
        radius = _CAST_TARGET_SNAP_RADIUS if current.first_live_snap else _fish_tracking_radius(dt_f)
        matched = match_fish_shadow(fishes, xy, max_distance=radius, is_gold=current.is_gold)
        if matched is None and current.first_live_snap:
            # Entering LMB aiming pans/zooms the camera, which can shift edge/corner
            # pre-aim targets by > _CAST_TARGET_SNAP_RADIUS toward screen center.
            # If the stale pre-aim neighborhood stays empty for 2 consecutive frames
            # while a quality-compatible live fish is visible on the locked aiming
            # camera, re-anchor instead of clamping onto stale corner coordinates.
            next_miss = current.first_snap_miss_streak + 1
            if next_miss >= 2:
                require_gold_reanchor = current.is_gold or quality_policy == "gold_only"
                reanchor = match_fish_shadow(
                    fishes,
                    xy,
                    max_distance=_CAST_TARGET_CAMERA_SHIFT_REANCHOR_RADIUS,
                    is_gold=True if require_gold_reanchor else None,
                )
                if reanchor is not None:
                    matched = reanchor
                    prev_clamped = 0
                    snap_miss_updated = replace(current, first_snap_miss_streak=0)
                    runtime.log(
                        f"抛竿态镜头偏移较大，已重锚至当前画面鱼影（{int(reanchor.cx)},{int(reanchor.cy)}）继续瞄准。",
                        detail=True,
                    )
                else:
                    snap_miss_updated = replace(current, first_snap_miss_streak=next_miss)
            else:
                snap_miss_updated = replace(current, first_snap_miss_streak=next_miss)
        elif matched is not None:
            snap_miss_updated = replace(current, first_snap_miss_streak=0)
        if matched is None and current.is_gold and not current.first_live_snap:
            # The gold outline can flicker. Keep a close match without changing its grade.
            matched = match_fish_shadow(all_fishes, xy, max_distance=55.0)
        fishes = [matched] if matched is not None else []
        # Keep steering toward the last known target coordinates when live detection
        # momentarily drops (faint dusk fish, reticle occluding the fish before
        # first_live_snap, or surf shimmer): if the fish is still there, the reticle
        # will lock solid and cast; if it truly swam away, micro-probe/clamping cancels.

    next_phase: _AimPhase = phase
    if fishes:
        if _phase_first_live_snap(phase):
            # The coastal path has already matched the live detection to the
            # pre-aim target.
            picked = min(
                fishes,
                key=lambda f: (0 if f.is_gold else 1, math.hypot(f.cx - ret.cx, f.cy - ret.cy)),
            )
            live_target = _TrackedFish.from_live(picked, now_t)
            if isinstance(phase, _MicroProbing):
                next_phase = replace(phase, target=live_target)
            else:
                next_phase = _ApproachTarget(target=live_target, clamped_streak=prev_clamped)
        elif snap_miss_updated is not None:
            if quality_policy == "gold_priority" and not snap_miss_updated.is_gold and fishes[0].is_gold:
                next_phase = _ApproachTarget(
                    target=_TrackedFish.from_live(fishes[0], now_t),
                    clamped_streak=prev_clamped,
                )
            else:
                tx, ty = snap_miss_updated.x, snap_miss_updated.y
                nearest = min(fishes, key=lambda f: math.hypot(f.cx - tx, f.cy - ty))
                dt_f = now_t - snap_miss_updated.last_seen_at
                max_jump = _fish_tracking_radius(dt_f)
                if math.hypot(nearest.cx - tx, nearest.cy - ty) <= max_jump:
                    updated = snap_miss_updated.updated_from_match(nearest, now_t)
                    if any(
                        other is not nearest and other.is_gold == nearest.is_gold
                        and math.hypot(other.cx - tx, other.cy - ty) <= max_jump
                        for other in all_fishes
                    ):
                        updated = updated.with_cleared_velocity()
                    if isinstance(phase, _MicroProbing):
                        next_phase = replace(phase, target=updated)
                    else:
                        next_phase = _ApproachTarget(target=updated, clamped_streak=prev_clamped)
                elif ret.state == "red":
                    next_phase = _ApproachTarget(
                        target=_TrackedFish.from_live(fishes[0], now_t),
                        clamped_streak=prev_clamped,
                    )
                elif isinstance(phase, _MicroProbing):
                    next_phase = replace(phase, target=snap_miss_updated)
                else:
                    next_phase = _ApproachTarget(target=snap_miss_updated, clamped_streak=prev_clamped)
        else:
            next_phase = _ApproachTarget(target=_TrackedFish.from_live(fishes[0], now_t))
    elif quality_policy == "gold_only" and snap_miss_updated is not None and all_fishes:
        # Keep tight continuity tracking (<= 75 px) on an already-confirmed gold fish
        # if its golden rim momentarily flickers out for a single frame, without jumping
        # to unrelated ordinary fish elsewhere in the ocean.
        tx, ty = snap_miss_updated.x, snap_miss_updated.y
        nearest_any = min(all_fishes, key=lambda f: math.hypot(f.cx - tx, f.cy - ty))
        updated_gold = (
            snap_miss_updated.updated_from_match(nearest_any, now_t, preserve_metadata=True)
            if math.hypot(nearest_any.cx - tx, nearest_any.cy - ty) <= 75.0
            else snap_miss_updated
        )
        if isinstance(phase, _MicroProbing):
            next_phase = replace(phase, target=updated_gold)
        else:
            next_phase = _ApproachTarget(target=updated_gold, clamped_streak=prev_clamped)
    elif snap_miss_updated is not None:
        if isinstance(phase, _MicroProbing):
            next_phase = replace(phase, target=snap_miss_updated)
        else:
            next_phase = _ApproachTarget(target=snap_miss_updated, clamped_streak=prev_clamped)

    if video_annotations.listening():
        tracked = _phase_target(next_phase)
        fresh = tracked if tracked is not None and tracked.last_seen_at == now_t else None
        video_annotations.publish_fish(all_fishes, fresh.detection if fresh is not None else None, eligible=fishes)
        _publish_aim_focus(ret, fresh)

    # Never extrapolate from an occluded shadow.
    if isinstance(next_phase, (_ApproachTarget, _MicroProbing)):
        return replace(next_phase, target=next_phase.target.after_scan(now_t))
    return next_phase


class _ReticleServoLike(Protocol):
    """Behavior shared by the legacy and independent reticle servos.

    The independent servo does not inherit the legacy implementation, but the
    shared steering/cancel helpers only depend on this structural contract.
    """

    flick: bool
    gain_x: float
    gain_y: float
    calibrated: bool
    trial: FlickTrial | None
    move_seq: int
    chunk_budget: float

    def predict_hint(self) -> tuple[int, int] | None: ...
    def clear_history(self) -> None: ...
    def calibrate(self, ret: CastReticle, *, direct: bool = False) -> None: ...
    def awaiting_response(self, ret: CastReticle, *, near: bool = False) -> bool: ...
    def response_detail(self, ret: CastReticle, count: int) -> str: ...
    def crossed_target(self, ret: CastReticle, target: _TrackedFish) -> bool: ...
    def is_clamped(self, ret: CastReticle, *, bg_shift: tuple[float, float] = (0.0, 0.0)) -> bool: ...
    def has_motion_sample(self, ret: CastReticle) -> bool: ...
    def limit_time(self, remaining: float) -> None: ...
    def send_single(
        self,
        controller: object,
        ret: CastReticle,
        dx: int,
        dy: int,
        *,
        move_fn: Callable[..., object],
    ) -> object: ...
    def send_split(
        self,
        controller: object,
        ret: CastReticle,
        dx: int,
        dy: int,
        *,
        move_fn: Callable[..., object],
        near: bool = False,
        between_chunks: Callable[[], None] | None = None,
    ) -> object: ...
    def approach_move(
        self,
        ret: CastReticle,
        aim_x: float,
        aim_y: float,
        dist: float,
        *,
        direct: bool = False,
        center: bool = False,
    ) -> tuple[int, int]: ...
    def probe_move(self, ret: CastReticle, phase: _MicroProbing) -> tuple[int, int]: ...
    def try_nudge_with_rollback(
        self,
        runtime: RuntimeProtocol,
        ret: CastReticle,
        dx: int,
        dy: int,
        *,
        detect_reticle: Callable[[Frame, tuple[int, int] | None], CastReticle | None],
        move_fn: Callable[..., object],
        accept_post: Callable[[CastReticle], bool],
        accept_back: Callable[[CastReticle], bool],
    ) -> _NudgeOutcome: ...


def _update_clamp_state(
    phase: _AimPhase,
    ret: CastReticle,
    servo: _ReticleServoLike,
    *,
    runtime: RuntimeProtocol,
    bg_shift: tuple[float, float] = (0.0, 0.0),
    required_clamped: int = 3,
) -> _AimPhase | _ExitNeedCancelPull:
    """Detect max cast-radius clamping when a large move barely budges the reticle.

    Callers that only observe a clamped move after a full response wait can pass
    a smaller `required_clamped` so a second unresponsive correction ends the
    cast before the overall aim timeout.
    """
    if not servo.has_motion_sample(ret):
        return phase
    clamped = servo.is_clamped(ret, bg_shift=bg_shift)
    if isinstance(phase, _MicroProbing):
        stuck_steps = phase.stuck_steps + 1 if clamped else 0
        if stuck_steps >= required_clamped:
            runtime.log(
                "微扫探测期间抛竿落点连续未移动（达最大抛竿半径），放弃该目标继续巡逻。",
                detail=True,
            )
            return _ExitNeedCancelPull(reason="out_of_range", abort_triggered=False, target=phase.target)
        return replace(phase, stuck_steps=stuck_steps)

    if isinstance(phase, _ApproachTarget):
        clamped_streak = phase.clamped_streak + 1 if clamped else 0
        if clamped_streak >= required_clamped:
            runtime.log("抛竿落点已达最大抛竿半径仍未命中目标鱼影，放弃该目标继续巡逻。", detail=True)
            return _ExitNeedCancelPull(reason="out_of_range", abort_triggered=False, target=phase.target)
        return replace(phase, clamped_streak=clamped_streak)

    return phase


@dataclass(frozen=True)
class _SteeringMove:
    phase: _AimPhase
    move: tuple[int, int] | None
    direct: bool = False


def _compute_steering_step(
    phase: _AimPhase,
    ret: CastReticle,
    servo: _ReticleServoLike,
    *,
    predictive_lead: bool,
    evidence: _AimEvidence,
    runtime: RuntimeProtocol,
    direct_first_move: bool = False,
    adaptive_lead: tuple[float, float] = (0.0, 0.0),
    suppress_micro_probe: bool = False,
) -> _SteeringMove | _LoopExit:
    """Advance `_AimPhase` by one tick and compute the reticle delta (or loop exit)."""
    if isinstance(phase, _AwaitingTarget):
        return _ExitNeedCancelPull(reason="target_lost", abort_triggered=False, target=None)

    active: _ApproachTarget | _MicroProbing = phase
    target = active.target
    dist = math.hypot(target.x - ret.cx, target.y - ret.cy)
    # A red ring already on the centroid still needs a way back to water.
    pond = _pond_intercept(servo, target) if predictive_lead and ret.state == "miss" else None
    following = predictive_lead and target.moving and (ret.state != "red" or dist >= 3.0)
    if pond is not None:
        following = following or pond != (0.0, 0.0)
    if (
        isinstance(active, _MicroProbing)
        and (following or math.hypot(target.x - active.anchor[0], target.y - active.anchor[1]) > 48.0)
    ):
        active = _ApproachTarget(target=target, clamped_streak=0)

    adaptive_x, adaptive_y = adaptive_lead
    if suppress_micro_probe and isinstance(active, _MicroProbing):
        active = _ApproachTarget(target=target, clamped_streak=0)
    dist = math.hypot(target.x + adaptive_x - ret.cx, target.y + adaptive_y - ret.cy)
    in_micro_probe = isinstance(active, _MicroProbing) and ret.state in ("miss", "red")
    start_micro_probe = (
        not following
        and isinstance(active, _ApproachTarget)
        and dist <= 34.0
        and ret.state in ("miss", "red")
        and not suppress_micro_probe
    )

    if in_micro_probe or start_micro_probe:
        # Reticle reached the candidate centroid yet stayed dashed (or red on a bank edge).
        # Perform a continuous 6-direction 360-deg absolute-coordinate hex micro-probe
        # around `anchor` (1.35x radius for large fish >= 450 px or red-edge escape) so
        # off-center fish heads / adjacent water pockets lock without stalling until timeout.
        if isinstance(active, _MicroProbing):
            if ((isinstance(servo, _AdaptiveReticleServo) or servo.flick) and target.first_live_snap and not target.live_synced
                    and target.first_snap_miss_streak >= 3 and active.step >= 1):
                # The full unmasked aiming scans never saw the pre-hold target.
                # Keep the inward correction and one probe, but do not spend the
                # rest of the deadline sweeping a pre-pan screen coordinate.
                runtime.log("瞄准镜头下连续未重获鱼影，停止按旧位置微扫。", detail=True)
                return _ExitNeedCancelPull(reason="on_target_miss", abort_triggered=False, target=target)
            probing = replace(active, step=active.step + 1)
        else:
            probing = _MicroProbing(
                target=target,
                anchor=(float(target.x), float(target.y)),
                scale=1.35 if (target.area >= 450 or ret.state == "red") else 1.0,
                step=1,
                stuck_steps=0,
            )
            # On a red bank, only center if the segmentation supplies an offset into water.
            if isinstance(servo, _AdaptiveReticleServo) and servo.bank is not None:
                dx, dy = servo.bank
                gap = math.hypot(target.x + dx - ret.cx, target.y + dy - ret.cy)
                if gap > 6:
                    move = servo.approach_move(ret, target.x, target.y, dist, center=True)
                    return _SteeringMove(phase=replace(probing, step=0), move=move)
            elif servo.flick and ret.state == "miss" and dist > 6.0:
                # Prioritize centering over a wide probe, even on slower devices.
                move = servo.approach_move(ret, target.x, target.y, dist, center=True)
                return _SteeringMove(phase=replace(probing, step=0), move=move)
        if probing.step > len(_MICRO_SWEEP_OFFSETS):
            best = evidence.best_ring_diag
            runtime.log(
                "抛竿落点已环绕目标 6 方向微扫但虚线未变实线，判定并非真鱼影，取消抛竿继续巡逻"
                f"（最佳 cov={best[0]:.2f}, tr={best[1]}, ib={best[2]}, 面积={target.area}）。",
                detail=True,
            )
            return _ExitNeedCancelPull(reason="on_target_miss", abort_triggered=False, target=target)
        return _SteeringMove(phase=probing, move=servo.probe_move(ret, probing))

    direct = (
        direct_first_move and target.live_synced and isinstance(phase, _ApproachTarget)
        and dist > _CAST_DIRECT_MIN_DISTANCE
    )
    if pond is not None:
        lead_x, lead_y = pond
    else:
        lead_x, lead_y = target.lead_offset(enabled=following and not direct and ret.state == "miss")
    lead_x += adaptive_x
    lead_y += adaptive_y
    if direct and pond is not None and (lead_x or lead_y):
        runtime.log(f"预判快瞄首推提前量 ({lead_x:.1f},{lead_y:.1f})px。", detail=True)
    elif lead_x or lead_y:
        runtime.log(
            f"移动鱼纠偏：速度 ({target.vx:.1f},{target.vy:.1f})px/s，提前量 ({lead_x:.1f},{lead_y:.1f})px。",
            detail=True,
        )
    move = servo.approach_move(ret, target.x + lead_x, target.y + lead_y, dist, direct=direct)
    if getattr(servo, "_last_route_detoured", False):
        # Independent aim took a safe waypoint around the unreachable centre;
        # this must not be treated as a direct first-hit attempt.
        direct = False
    if move == (0, 0) and (lead_x or lead_y or (pond is not None and following)):
        # Already at the intercept. Reobserve instead of sending an empty command.
        return _SteeringMove(phase=active, move=None)
    return _SteeringMove(phase=active, move=move, direct=direct)


def _pond_intercept(servo: _ReticleServoLike, target: _TrackedFish) -> tuple[float, float] | None:
    """None leaves other strategies untouched. Zero cancels stale or unsafe pond lead."""
    trial = getattr(servo, "trial", None)
    if not isinstance(trial, FlickTrial) or trial.pond_motion is None:
        return None
    motion = trial.pond_motion
    fish = target.detection
    if (fish is None or motion.last is None or motion.last.captured_at != target.last_seen_at
            or motion.last.fish_xy != (fish.cx, fish.cy)):
        return (0.0, 0.0)
    if fish.lead_water is not None and motion.ahead != (0.0, 0.0):
        return safe_lead(fish.lead_water, fish.cx, fish.cy, motion.ahead)
    return motion.ahead


def _publish_aim_focus(ret: CastReticle, cur_target: _TrackedFish | None) -> None:
    kind = {"hit": video_annotations.Focus.HIT, "red": video_annotations.Focus.RED}.get(
        ret.state, video_annotations.Focus.AIM
    )
    target = (cur_target.x, cur_target.y) if cur_target is not None else None
    video_annotations.publish_focus(kind, (ret.cx, ret.cy), target, score=getattr(ret, "score", None))

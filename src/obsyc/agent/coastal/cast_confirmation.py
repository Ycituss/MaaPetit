"""Coastal fishing cast confirmation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

import numpy as np

from obsyc.agent.img_types import Frame
from obsyc.agent.flick_calibration import FlickObservation, FlickTrial, plan_z
from obsyc.agent import debug_hud

from .models import PLAYER_SCREEN_CENTER, FishShadow, match_fish_shadow, CastReticle, AimResult
from .cast_settings import (
    _CAST_TARGET_SNAP_RADIUS,
    _COASTAL_CAST_VERIFY_RADIUS,
    _COASTAL_CAST_RECHECK_DRIFT,
    _COASTAL_CAST_CENTER_MIN_OFFSET,
    _COASTAL_CAST_CENTER_SECOND_MIN_OFFSET,
    _COASTAL_CAST_CENTER_MAX_STEP,
    _COASTAL_CAST_CENTER_STEP_FRACTION,
    _COASTAL_CAST_CENTER_SECOND_STEP_FRACTION,
    _COASTAL_CAST_CENTER_MAX_NUDGES,
    _COASTAL_CAST_SAFE_RELEASE_MAX_OFFSET,
    _COASTAL_CAST_MOVING_SKIP_MAX_OFFSET,
    _POND_RELEASE_TOLERANCE_PX,
    _COASTAL_CAST_CENTER_RECHECK_HEADROOM_S,
    _CAST_AIM_STEP_SETTLE_S,
    _CAST_CHUNK_GAP_S,
    _CAST_MOVING_SPEED,
    _CAST_LEAD_MAX_PX,
)
from .adaptive_tracker import CoastalAdaptiveTracker
from .reticle_servo import _split_reticle_move, _ReticleServo, _AdaptiveReticleServo
from .target_tracking import (
    _fish_tracking_radius,
    _pond_identity_radius,
    _pond_projected_target,
    capture_view_scale,
    _ref_dist,
    _is_pond_target,
    _AimCameraMotionTracker,
    _ai_conf_of,
    _TrackedFish,
    _ApproachTarget,
    _MicroProbing,
    _AimPhase,
    _phase_target,
    _phase_first_live_snap,
    _NudgeHit,
)
from .aim_state import (
    _AimEvidence,
    _ExitHitLocked,
    _ExitNeedCancelPull,
    _ExitUserStopped,
    _ReleaseCastNow,
    _ReleaseCancelled,
    _ReleaseStopped,
    _ReleasePlan,
    _ReticleServoLike,
    _pond_intercept,
)

if TYPE_CHECKING:
    from obsyc.agent.protocols import FishingVisionProtocol, ForegroundInputProtocol, RuntimeProtocol


def _execute_cancel_pull(
    exit_state: _ExitNeedCancelPull,
    *,
    runtime: RuntimeProtocol,
    servo: _ReticleServoLike,
    evidence: _AimEvidence,
    detect_reticle: Callable[[Frame, tuple[int, int] | None], CastReticle | None],
    move_fn: Callable[..., object],
    ocean_side: str | None,
    cancel_direction: str | None,
    verify_fish_before_release: bool,
    quality_policy: str,
    track_coastal_target: bool,
    fast_red_release: bool = False,
    scaled_cancel_pull: bool = False,
) -> _ReleasePlan:
    """Drag reticle onto dry land (`red`) before release, allowing safe opportunistic hits."""
    reason = exit_state.reason
    target = exit_state.target
    debug_hud.update_fishing(
        phase="retreating",
        phase_label="取消抛竿 · 回拉落点",
        detail=f"瞄准未命中 ({reason})，正将落点拖回岸上取消",
        clear_timer=True,
        fish_shadow={
            "state": "retreating",
            "retreat_reason": reason,
        },
        force=True,
    )

    def _accept_pull_hit(r_cand: CastReticle | None) -> tuple[bool, bool]:
        if (
            verify_fish_before_release
            or exit_state.abort_triggered
            or reason == "target_lost"
            or r_cand is None
            or r_cand.state != "hit"
            or quality_policy == "gold_only"
        ):
            return (False, False)
        near_target = (
            target is not None
            and math.hypot(r_cand.cx - target.x, r_cand.cy - target.y) <= 110.0
        )
        if (
            track_coastal_target
            or reason in ("out_of_range", "on_target_miss")
            or (target is not None and target.is_gold)
        ) and not near_target:
            return (False, False)
        clear_source = False
        if reason == "on_target_miss":
            if target is not None:
                evidence.rejected_sources.append(target.source)
            clear_source = True
        return (True, clear_source)

    move_seq = getattr(servo, "move_seq", evidence.ret_seq)
    if not scaled_cancel_pull and evidence.last_ret and evidence.last_ret.state == "red" and evidence.ret_seq != move_seq:
        evidence.last_frame = runtime.capture()
        evidence.last_ret = detect_reticle(evidence.last_frame, (evidence.last_ret.cx, evidence.last_ret.cy))
        evidence.ret_seq = move_seq
    # Already safely on dry land (`red`): release immediately instead of dragging blind
    # (which on narrow ponds can pull a red reticle back into water and accidentally cast).
    # For flick (`scaled_cancel_pull=True`), require verified fresh post-move frames even on
    # timed-stop aborts so a duplicate stale red frame never skips retract verification.
    allow_red_shortcut = (
        fast_red_release
        if scaled_cancel_pull
        else True
    )
    if allow_red_shortcut and evidence.last_ret is not None and evidence.last_ret.state == "red":
        evidence.record_red(evidence.last_frame, evidence.last_ret)
        return _ReleaseCancelled(reason=reason, on_red=True, target=target)

    # Drag reticle onto dry land (`red`) before release so unreachable casts cancel cleanly.
    # Pull both shoreward and back toward the player's feet so curved beaches & wading
    # positions reach dry land reliably within max cast radius.
    if cancel_direction == "down":
        down_step = (
            max(240, min(1400, int(round(120.0 * servo.gain_y))))
            if scaled_cancel_pull
            else 240
        )
        for _ in range(5):
            if runtime.stopped:
                return _ReleaseStopped(frame=evidence.last_frame)
            pull_ref = (
                evidence.last_frame[::16, ::16].copy()
                if (scaled_cancel_pull and evidence.last_frame is not None)
                else None
            )
            chunks = (
                _split_reticle_move(0, down_step, max_dx_chunk=460, max_dy_chunk=260)
                if scaled_cancel_pull
                else [(0, 240)]
            )
            for idx, (cdx, cdy) in enumerate(chunks):
                if idx and scaled_cancel_pull:
                    runtime.sleep(_CAST_CHUNK_GAP_S)
                move_fn(runtime.controller, cdx, cdy, humanize=False)
            runtime.sleep(0.07)
            chk = runtime.capture()
            chk_fresh = (
                pull_ref is None
                or chk[::16, ::16].shape != pull_ref.shape
                or not np.array_equal(chk[::16, ::16], pull_ref)
            )
            evidence.last_frame = chk
            r_chk = detect_reticle(chk, None)
            evidence.last_ret = r_chk
            accepted, clear_source = _accept_pull_hit(r_chk)
            if chk_fresh and accepted and r_chk is not None:
                evidence.record_hit(chk, r_chk)
                runtime.log(
                    f"回拉取消途中抛竿落点实线命中鱼影（cov={r_chk.coverage:.2f}, tr={r_chk.transitions}），立即松手抛竿。",
                    detail=True,
                )
                return _ReleaseCastNow(
                    kind="hit_cast",
                    frame=chk,
                    target=target,
                    clear_target_source=clear_source,
                )
            if chk_fresh and r_chk is not None and r_chk.state == "red":
                evidence.record_red(chk, r_chk)
                return _ReleaseCancelled(reason=reason, on_red=True, target=target)
        return _ReleaseCancelled(reason=reason, on_red=False, target=target)

    land_dir = 1 if ocean_side == "left" else -1
    # Choose mirrored points well onto dry sand while staying clear of the tool and chat HUD.
    land_tx = 640 + land_dir * 340
    r_hint = evidence.last_ret
    max_drag_dx = (
        max(480, min(2400, int(round(420.0 * servo.gain_x))))
        if scaled_cancel_pull
        else 480
    )
    max_drag_dy = (
        max(260, min(1400, int(round(260.0 * servo.gain_y))))
        if scaled_cancel_pull
        else 260
    )
    for attempt in range(7):
        if scaled_cancel_pull and attempt in (4, 5):
            wp_tx, wp_ty = 640, 480
        elif scaled_cancel_pull and attempt == 6:
            wp_tx, wp_ty = 640 - land_dir * 300, 570
        else:
            wp_tx, wp_ty = land_tx, (570 if attempt < 4 else 630)
        if runtime.stopped:
            return _ReleaseStopped(frame=evidence.last_frame)
        if r_hint is not None:
            ex_l = wp_tx - r_hint.cx
            ey_l = wp_ty - r_hint.cy
            drag_dx = int(max(-max_drag_dx, min(max_drag_dx, round(ex_l * servo.gain_x))))
            drag_dy = int(max(-max_drag_dy, min(max_drag_dy, round(ey_l * servo.gain_y))))
            if abs(drag_dx) < 35 and abs(drag_dy) < 35:
                # The near waypoint was still wet. Continue downward in the same lane.
                drag_dx = 0
                drag_dy = (
                    max(150, min(max_drag_dy, int(round(90.0 * servo.gain_y))))
                    if scaled_cancel_pull
                    else 150
                )
        elif scaled_cancel_pull:
            blind_dx = max(260, min(max_drag_dx, int(round(130.0 * servo.gain_x))))
            blind_dy = max(180, min(max_drag_dy, int(round(100.0 * servo.gain_y))))
            if attempt in (4, 5):
                drag_dx, drag_dy = -land_dir * blind_dx, blind_dy
            elif attempt == 6:
                drag_dx, drag_dy = 0, max(240, min(max_drag_dy, int(round(120.0 * servo.gain_y))))
            else:
                drag_dx, drag_dy = land_dir * blind_dx, blind_dy
        else:
            drag_dx, drag_dy = land_dir * 260, 180
        pull_ref = (
            evidence.last_frame[::16, ::16].copy()
            if (scaled_cancel_pull and evidence.last_frame is not None)
            else None
        )
        chunks = _split_reticle_move(drag_dx, drag_dy, max_dx_chunk=460, max_dy_chunk=260)
        for idx, (cdx, cdy) in enumerate(chunks):
            if idx and scaled_cancel_pull:
                runtime.sleep(_CAST_CHUNK_GAP_S)
            move_fn(runtime.controller, cdx, cdy, humanize=False)
        runtime.sleep(0.065)
        chk = runtime.capture()
        chk_fresh = (
            pull_ref is None
            or chk[::16, ::16].shape != pull_ref.shape
            or not np.array_equal(chk[::16, ::16], pull_ref)
        )
        evidence.last_frame = chk
        r_chk = detect_reticle(chk, None)
        evidence.last_ret = r_chk
        if chk_fresh:
            r_hint = r_chk
        accepted, clear_source = _accept_pull_hit(r_chk)
        if chk_fresh and accepted and r_chk is not None:
            evidence.record_hit(chk, r_chk)
            runtime.log(
                f"回拉取消途中抛竿落点实线命中鱼影（cov={r_chk.coverage:.2f}, tr={r_chk.transitions}），立即松手抛竿。",
                detail=True,
            )
            return _ReleaseCastNow(
                kind="hit_cast",
                frame=chk,
                target=target,
                clear_target_source=clear_source,
            )
        if chk_fresh and r_chk is not None and r_chk.state == "red":
            evidence.record_red(chk, r_chk)
            return _ReleaseCancelled(reason=reason, on_red=True, target=target)
    return _ReleaseCancelled(reason=reason, on_red=False, target=target)


@dataclass(frozen=True)
class _RecheckContinue:
    """Recheck did not immediately cast; either re-aim after nudge/miss or continue steering."""

    phase: _AimPhase
    ret: CastReticle | None
    now_t: float
    sleep_s: float | None
    center_nudge_used: bool = False
    expected_landing_xy: tuple[int, int] | None = None


@dataclass(frozen=True)
class _UnseenConfirmState:
    frame: Frame
    captured_at: float
    recheck_ret: CastReticle | None
    recheck_fish: list[FishShadow]
    compatible: list[FishShadow]
    anchor: tuple[int, int]
    nearby: FishShadow | None
    relocated: FishShadow | None
    can_cast_without_detection: bool


def _confirm_unseen_hit_fresh_frame(
    *,
    frame: Frame,
    recheck_ret: CastReticle,
    preview_xy: tuple[int, int],
    phase: _AimPhase,
    cur_target: _TrackedFish | None,
    require_gold: bool,
    aim_deadline: float,
    recheck_fish: list[FishShadow],
    compatible: list[FishShadow],
    anchor: tuple[int, int],
    nearby: FishShadow | None,
    relocated: FishShadow | None,
    runtime: RuntimeProtocol,
    evidence: _AimEvidence,
    detect_reticle: Callable[[Frame, tuple[int, int] | None], CastReticle | None],
    scan_fish: Callable[[Frame, tuple[float, float] | None, bool], list[FishShadow]],
    abort_check: Callable[[Frame, CastReticle | None], str | None] | None,
    monotonic_fn: Callable[[], float],
) -> _UnseenConfirmState | _ExitNeedCancelPull | _ExitUserStopped:
    """Confirm an unseen-shadow solid-ring lock persists on a fresh frame 65ms later."""
    runtime.sleep(_CAST_AIM_STEP_SETTLE_S)
    if runtime.stopped:
        return _ExitUserStopped(frame=frame)
    frame2 = runtime.capture()
    captured_at = monotonic_fn()
    evidence.last_frame = frame2
    evidence.last_aim_frame = frame2
    recheck_ret2 = detect_reticle(frame2, (recheck_ret.cx, recheck_ret.cy))
    evidence.last_ret = recheck_ret2
    if abort_check is not None:
        abort_reason2 = abort_check(frame2, recheck_ret2)
        if abort_reason2:
            return _ExitNeedCancelPull(
                reason=str(abort_reason2),
                abort_triggered=True,
                target=cur_target,
            )
    if runtime.stopped:
        return _ExitUserStopped(frame=frame2)
    if monotonic_fn() >= aim_deadline:
        return _ExitNeedCancelPull(
            reason="timeout",
            abort_triggered=False,
            target=cur_target,
        )
    if (
        recheck_ret2 is not None
        and recheck_ret2.state == "hit"
        and math.hypot(recheck_ret2.cx - recheck_ret.cx, recheck_ret2.cy - recheck_ret.cy) <= 25.0
        and math.hypot(recheck_ret2.cx - preview_xy[0], recheck_ret2.cy - preview_xy[1])
        <= _COASTAL_CAST_RECHECK_DRIFT
    ):
        recheck_fish2 = scan_fish(frame2, None, _phase_first_live_snap(phase))
        if runtime.stopped:
            return _ExitUserStopped(frame=frame2)
        if monotonic_fn() >= aim_deadline:
            return _ExitNeedCancelPull(
                reason="timeout",
                abort_triggered=False,
                target=cur_target,
            )
        compatible2 = [f for f in recheck_fish2 if not require_gold or f.is_gold]
        anchor2 = (recheck_ret2.cx, recheck_ret2.cy)
        nearby2 = match_fish_shadow(compatible2, anchor2, max_distance=_COASTAL_CAST_VERIFY_RADIUS)
        relocated2 = nearby2 or match_fish_shadow(compatible2, anchor2, max_distance=_CAST_TARGET_SNAP_RADIUS)
        wrong_quality2 = require_gold and match_fish_shadow(
            recheck_fish2, anchor2, max_distance=_COASTAL_CAST_VERIFY_RADIUS, is_gold=False,
        ) is not None
        if nearby2 is not None or (relocated2 is None and not wrong_quality2):
            return _UnseenConfirmState(
                frame=frame2,
                captured_at=captured_at,
                recheck_ret=recheck_ret2,
                recheck_fish=recheck_fish2,
                compatible=compatible2,
                anchor=anchor2,
                nearby=nearby2,
                relocated=relocated2,
                can_cast_without_detection=True,
            )
        runtime.log("抛竿前复核：无鱼影二次确认发现目标偏移，重新瞄准。", detail=True)
        return _UnseenConfirmState(
            frame=frame2,
            captured_at=captured_at,
            recheck_ret=recheck_ret2,
            recheck_fish=recheck_fish2,
            compatible=compatible2,
            anchor=anchor2,
            nearby=nearby,
            relocated=relocated2,
            can_cast_without_detection=False,
        )
    runtime.log("抛竿前复核：无鱼影白实线二次确认未维持锁定，重新瞄准。", detail=True)
    return _UnseenConfirmState(
        frame=frame2,
        captured_at=captured_at,
        recheck_ret=recheck_ret2,
        recheck_fish=recheck_fish,
        compatible=compatible,
        anchor=anchor,
        nearby=nearby,
        relocated=relocated,
        can_cast_without_detection=False,
    )


_VerifiedHitOutcome = (
    _ExitHitLocked
    | _ExitNeedCancelPull
    | _ExitUserStopped
    | _RecheckContinue
)


@dataclass(frozen=True)
class _DirectHitConfirmed:
    exit_state: _ExitHitLocked
    center_nudge_used: bool = False


@dataclass(frozen=True)
class _DirectHitSlipped:
    center_nudge_used: bool = False


_DirectHitOutcome = _DirectHitConfirmed | _DirectHitSlipped


def _pond_packet_size(dx: int, dy: int) -> float:
    return math.hypot(dx, dy) / max(1, math.ceil(abs(dx) / 460), math.ceil(abs(dy) / 260))


def _observe_pond_response(
    trial: FlickTrial, obs: FlickObservation | None, shift: tuple[float, float], now: float,
) -> None:
    motion, move = trial.pond_motion, trial.pending
    if not motion or not motion.device or not move or move.retry or move.probing:
        return
    before = move.before
    if before.captured_at == motion.first_at and now > before.captured_at:
        motion.first_feedback = now - before.captured_at
    if (not obs or now <= before.captured_at or not before.association_valid or not obs.association_valid
            or before.track_epoch != obs.track_epoch or obs.frame_id != before.frame_id + 1
            or before.reticle_state == "red" or obs.reticle_state not in ("hit", "miss")):
        return
    device = motion.device
    device.record_lock((obs.reticle_xy[0] - obs.fish_xy[0], obs.reticle_xy[1] - obs.fish_xy[1]),
                       obs.reticle_state == "hit")
    # A stationary ring relative to the world supplies no sensitivity evidence.
    # Fish position is used for association only. Never absorb swimming into gain.
    dx = obs.reticle_xy[0] - before.reticle_xy[0] - shift[0]
    dy = obs.reticle_xy[1] - before.reticle_xy[1] - shift[1]
    packet = _pond_packet_size(*move.sent)
    z = plan_z(before.reticle_xy[1], before.reticle_xy[1] + dy, move.frame_h)
    if trial.confidence(0):
        shear = trial.frozen[0].coupling * ((before.reticle_xy[0] + dx / 2) / trial.frame_w - 0.5)
        device.observe_axis(0, packet, move.sent[0], dx - shear * dy)
    if trial.confidence(1):
        y_axis = trial.frozen[1]
        travel = dy / move.vertical_scale * y_axis.predict(0)[0] / y_axis.predict(z)[0]
        device.observe_axis(1, packet, move.sent[1], travel)


def _observe_flick(
    trial: FlickTrial,
    ret: CastReticle | None,
    fish: FishShadow | None,
    fishes: list[FishShadow],
    now: float,
    previous: _TrackedFish | None,
    shift: tuple[float, float],
    runtime: RuntimeProtocol,
    *,
    reset: bool = False,
    clamped: bool = False,
) -> None:
    """The tracking estimate guides association only. Always measure raw detections."""
    trial.frame_id += 1
    observation = None
    if reset:
        trial.epoch += 1
    if ret is not None and fish is not None and any(f is fish for f in fishes):
        anchor = (fish.cx, fish.cy)
        radius = _fish_tracking_radius(0)
        scale = (1.0, 1.0)
        if previous is not None and not reset:
            anchor = (previous.x + shift[0], previous.y + shift[1])
            radius = _fish_tracking_radius(now - previous.last_seen_at)
            if trial.pond_motion is not None and not (trial.pending and trial.pending.direct):
                # The opening push moves the camera too far to bound by swim speed.
                # Later moves must not measure a school neighbour as fish speed or gain.
                radius = _pond_identity_radius(now - previous.last_seen_at)
                scale = capture_view_scale(runtime)
        matches = [f for f in fishes if _ref_dist(f.cx - anchor[0], f.cy - anchor[1], scale) <= radius]
        valid = len(matches) == 1 and matches[0] is fish
        if previous is not None and not reset and previous.is_gold != fish.is_gold:
            trial.epoch += 1
            valid = False
        observation = FlickObservation(trial.frame_id, now, trial.epoch, (ret.cx, ret.cy),
                                       (fish.cx, fish.cy), ret.state, valid)
    if trial.pond_motion is not None:
        if not clamped:
            _observe_pond_response(trial, observation, shift, now)
        trial.pond_motion.observe(
            trial, None if clamped else observation, shift, min_speed=_CAST_MOVING_SPEED,
            max_lead=(_COASTAL_CAST_CENTER_MAX_STEP if fish is not None and fish.lead_water is not None
                      else _CAST_LEAD_MAX_PX),
        )
    detail = trial.settle(observation, "限幅" if clamped else "")
    if detail:
        runtime.log(f"甩狙观测：{detail}", detail=True)


def _plan_verified_center_nudge(
    edge_x: float,
    edge_y: float,
    *,
    tracked: _TrackedFish | None,
    center_nudges_done: int,
    predictive_lead: bool,
    pond_lead: tuple[float, float] | None = None,
    full_pond_move: bool = False,
    view_scale: tuple[float, float] = (1.0, 1.0),
    first_min_offset: float | None = None,
    second_min_offset: float | None = None,
) -> tuple[tuple[float, float] | None, float, bool]:
    """Decide whether a verified solid-ring lock should recenter before release.

    Returns ``(nudge_vector_px_or_None, step_fraction, skipped_moving)``.
    """
    edge_dist = math.hypot(edge_x, edge_y)
    # A bank can veto the offset while the tracked fish is still moving.
    first_min = _COASTAL_CAST_CENTER_MIN_OFFSET if first_min_offset is None else float(first_min_offset)
    second_min = _COASTAL_CAST_CENTER_SECOND_MIN_OFFSET if second_min_offset is None else float(second_min_offset)
    is_moving = tracked is not None and tracked.moving
    # Pond direct casts already move the full offset, so each recentre is a
    # second recheck (~0.3s). Pond logs caught every release within 40px of the
    # fish centre and lost ~1 in 5 between 40 and 60px.
    skip_offset = _POND_RELEASE_TOLERANCE_PX if full_pond_move else _COASTAL_CAST_MOVING_SKIP_MAX_OFFSET
    if pond_lead is not None and (is_moving or pond_lead != (0.0, 0.0)):
        # Keep a good lock when the fish is approaching. Correct once when
        # its projected position would leave the near-centre tolerance.
        ax, ay = edge_x + pond_lead[0], edge_y + pond_lead[1]
        distance = math.hypot(ax, ay)
        judged = _ref_dist(ax, ay, view_scale) if full_pond_move else distance
        if center_nudges_done or judged <= skip_offset:
            return None, 0.0, True
        if full_pond_move:
            return (ax, ay), 1.0, False
        step = min(_COASTAL_CAST_CENTER_STEP_FRACTION, _COASTAL_CAST_CENTER_MAX_STEP / distance)
        return (ax * step, ay * step), step, False
    if is_moving:
        assert tracked is not None
        lead_x, lead_y = tracked.lead_offset(enabled=predictive_lead)
        aim_x, aim_y = edge_x + lead_x, edge_y + lead_y
        aim_dist = math.hypot(aim_x, aim_y)
        close_moving = (
            edge_dist <= _COASTAL_CAST_MOVING_SKIP_MAX_OFFSET
            and aim_dist <= _COASTAL_CAST_MOVING_SKIP_MAX_OFFSET + 12.0
        )
        converging_moving = aim_dist <= first_min + 8.0
        if center_nudges_done >= 1 or close_moving or converging_moving:
            return (None, 0.0, edge_dist >= first_min)
        step = min(_COASTAL_CAST_CENTER_STEP_FRACTION, _COASTAL_CAST_CENTER_MAX_STEP / max(1.0, aim_dist))
        return ((aim_x * step, aim_y * step), step, False)

    # A tracked stationary fish gets at most one recenter calibration (the PR #937
    # accuracy fix); untracked solid locks keep main's two-nudge tiered policy.
    max_nudges = _COASTAL_CAST_CENTER_MAX_NUDGES if tracked is None else 1
    if center_nudges_done >= max_nudges:
        return (None, 0.0, False)
    min_offset = first_min if center_nudges_done == 0 else second_min
    if full_pond_move:
        min_offset = _POND_RELEASE_TOLERANCE_PX
        edge_dist = _ref_dist(edge_x, edge_y, view_scale)
    if edge_dist < min_offset:
        return (None, 0.0, False)
    if full_pond_move:
        return (edge_x, edge_y), 1.0, False
    base_frac = (
        _COASTAL_CAST_CENTER_STEP_FRACTION
        if center_nudges_done == 0
        else _COASTAL_CAST_CENTER_SECOND_STEP_FRACTION
    )
    step = min(base_frac, _COASTAL_CAST_CENTER_MAX_STEP / edge_dist)
    return ((edge_x * step, edge_y * step), step, False)


def _pond_recheck_targets(
    compatible: list[FishShadow],
    anchor: tuple[float, float],
    nearby: FishShadow | None,
    target: _TrackedFish | None,
    shift: tuple[float, float],
    now: float,
    *,
    hidden_lock: bool,
    runtime: RuntimeProtocol,
) -> tuple[FishShadow | None, FishShadow | None]:
    """Return the release candidate and the fish to re-aim at in a pond recheck.

    The bright solid ring often hides the fish it locked. A stable solid ring
    already proves a fish is inside the game's landing radius, so a shadow
    farther away belongs to another school member, not to a moving target.
    Re-aiming there makes the ring oscillate between two fish.
    """
    if target is not None and not target.live_synced:
        target = None
    own = None
    if target is not None:
        px, py = _pond_projected_target(target, shift, now)
        own = min(
            (f for f in compatible if _is_pond_target(f, target, shift, now, capture_view_scale(runtime))),
            key=lambda f: math.hypot(f.cx - px, f.cy - py),
            default=None,
        )
    if hidden_lock:
        if nearby is None:
            if own is not None:
                # Positive evidence: the aimed fish itself is visible outside the ring.
                return None, own
            if compatible:
                gap = min(math.hypot(f.cx - anchor[0], f.cy - anchor[1]) for f in compatible)
                runtime.log(f"白实线遮住目标鱼影，忽略 {gap:.0f}px 外的其他鱼影。", detail=True)
            return None, None
        if target is not None and nearby is not own:
            px, py = _pond_projected_target(target, shift, now)
            if math.hypot(px - anchor[0], py - anchor[1]) <= _COASTAL_CAST_VERIFY_RADIUS:
                # The aimed fish should still be under the ring. Don't recentre onto a neighbour.
                runtime.log("白实线仍锁定目标位置，不向同群其他鱼影收心。", detail=True)
                return None, None
        return nearby, nearby
    if nearby is not None:
        return nearby, nearby
    if own is not None:
        return None, own
    # Switch fish only after the aimed one has left the ring and the view.
    return None, match_fish_shadow(compatible, anchor, max_distance=_CAST_TARGET_SNAP_RADIUS)


def _confirm_verified_hit(
    *,
    ret: CastReticle,
    phase: _AimPhase,
    now_t: float,
    aim_deadline: float,
    center_nudges_done: int,
    quality_policy: str,
    runtime: RuntimeProtocol,
    servo: _ReticleServoLike,
    evidence: _AimEvidence,
    detect_reticle: Callable[[Frame, tuple[int, int] | None], CastReticle | None],
    scan_fish: Callable[[Frame, tuple[float, float] | None, bool], list[FishShadow]],
    abort_check: Callable[[Frame, CastReticle | None], str | None] | None,
    move_fn: Callable[..., object],
    monotonic_fn: Callable[[], float],
    skip_center_nudge: bool = False,
    camera: _AimCameraMotionTracker | None = None,
    move_bg: tuple[float, float] = (0.0, 0.0),
    predictive_lead: bool = True,
    ocean_water: Callable[[], Frame | None] | None = None,
    active_tracker: CoastalAdaptiveTracker | None = None,
    reuse_frame: Frame | None = None,
    reuse_anchor_xy: tuple[int, int] | None = None,
    confirm_unseen_hit: bool = False,
    confirm_fragmented_unseen_hit: bool = False,
    center_min_offset: float | None = None,
    center_second_min_offset: float | None = None,
    center_nudge_settle_s: float = _CAST_AIM_STEP_SETTLE_S,
) -> _VerifiedHitOutcome:
    """Recheck a coastal solid-ring lock before release, nudging toward center if off-center."""
    cur_target = _phase_target(phase)
    if (
        active_tracker is not None
        and isinstance(cur_target, _TrackedFish)
        and cur_target.turn_detected
    ):
        active_tracker.mark_cast_dirty("鱼影掉头")
    preview_xy = (ret.cx, ret.cy)
    if reuse_frame is not None:
        frame = reuse_frame
        recheck_ret: CastReticle | None = ret
        captured_at = now_t
        if reuse_anchor_xy is not None:
            preview_xy = reuse_anchor_xy
    else:
        frame = runtime.capture()
        captured_at = monotonic_fn()
        recheck_ret = detect_reticle(frame, preview_xy)
    tracking = isinstance(servo, _AdaptiveReticleServo) and servo.swim is not None
    evidence.last_frame = frame
    evidence.last_aim_frame = frame
    evidence.last_ret = recheck_ret
    evidence.ret_seq = getattr(servo, "move_seq", evidence.ret_seq)
    if abort_check is not None:
        abort_reason = abort_check(frame, recheck_ret)
        if abort_reason:
            return _ExitNeedCancelPull(
                reason=str(abort_reason),
                abort_triggered=True,
                target=cur_target,
            )
    if runtime.stopped:
        return _ExitUserStopped(frame=frame)
    # Unlike ordinary tracking, don't mask the center of the landing ring.
    recheck_fish = scan_fish(frame, None, _phase_first_live_snap(phase))
    if runtime.stopped:
        return _ExitUserStopped(frame=frame)
    require_gold = (cur_target is not None and cur_target.is_gold) or quality_policy == "gold_only"
    compatible = [f for f in recheck_fish if not require_gold or f.is_gold]
    anchor = (recheck_ret.cx, recheck_ret.cy) if recheck_ret is not None else preview_xy
    shift = move_bg
    if camera is not None:
        if reuse_frame is None:
            camera.observe(frame)
        move_bg = camera.move_shift
        shift = camera.consume_fish_shift()
    trial = getattr(servo, "trial", None)
    if not isinstance(trial, FlickTrial):
        trial = None
    pond_direct = trial is not None and trial.pond_motion is not None
    nearby = match_fish_shadow(compatible, anchor, max_distance=_COASTAL_CAST_VERIFY_RADIUS)
    wrong_quality = require_gold and match_fish_shadow(
        recheck_fish, anchor, max_distance=_COASTAL_CAST_VERIFY_RADIUS, is_gold=False,
    ) is not None
    drift = math.hypot(anchor[0] - preview_xy[0], anchor[1] - preview_xy[1])
    stable_lock = (reuse_frame is None or reuse_anchor_xy is not None) and drift <= _COASTAL_CAST_RECHECK_DRIFT
    solid = recheck_ret is not None and recheck_ret.state == "hit"
    if pond_direct:
        nearby, relocated = _pond_recheck_targets(
            compatible, anchor, nearby, cur_target, shift, captured_at,
            hidden_lock=solid and stable_lock and not wrong_quality, runtime=runtime,
        )
    else:
        # Look for positive evidence that the fish moved outside the ring. Don't
        # treat a detector miss (the bright ring can cover the fish) as movement.
        relocated = nearby or match_fish_shadow(
            compatible, anchor, max_distance=_CAST_TARGET_SNAP_RADIUS,
        )
    can_cast_without_detection = stable_lock and relocated is None and not wrong_quality
    needs_unseen_confirm = (
        recheck_ret is not None
        and recheck_ret.state == "hit"
        and nearby is None
        and can_cast_without_detection
        and (confirm_unseen_hit or (confirm_fragmented_unseen_hit and recheck_ret.transitions >= 4))
    )
    if needs_unseen_confirm and monotonic_fn() + 0.12 >= aim_deadline:
        return _ExitNeedCancelPull(
            reason="timeout",
            abort_triggered=False,
            target=cur_target,
        )
    confirmed_on_fresh_frame2 = False
    if needs_unseen_confirm:
        assert recheck_ret is not None
        # When no independent fish shadow was detected under a chained or fragmented solid ring,
        # confirm the lock persists 65ms later and re-scan fish so post-catch ripples/fleeing fish
        # or noisy fragments do not trigger immediate empty casts.
        unseen_res = _confirm_unseen_hit_fresh_frame(
            frame=frame,
            recheck_ret=recheck_ret,
            preview_xy=preview_xy,
            phase=phase,
            cur_target=cur_target,
            require_gold=require_gold,
            aim_deadline=aim_deadline,
            recheck_fish=recheck_fish,
            compatible=compatible,
            anchor=anchor,
            nearby=nearby,
            relocated=relocated,
            runtime=runtime,
            evidence=evidence,
            detect_reticle=detect_reticle,
            scan_fish=scan_fish,
            abort_check=abort_check,
            monotonic_fn=monotonic_fn,
        )
        if not isinstance(unseen_res, _UnseenConfirmState):
            return unseen_res
        frame = unseen_res.frame
        captured_at = unseen_res.captured_at
        recheck_ret = unseen_res.recheck_ret
        recheck_fish = unseen_res.recheck_fish
        compatible = unseen_res.compatible
        anchor = unseen_res.anchor
        nearby = unseen_res.nearby
        relocated = unseen_res.relocated
        can_cast_without_detection = unseen_res.can_cast_without_detection
        confirmed_on_fresh_frame2 = True
        if camera is not None:
            camera.observe(frame)
            move_bg = camera.move_shift
            shift = camera.consume_fish_shift()
        drift = math.hypot(anchor[0] - preview_xy[0], anchor[1] - preview_xy[1])
        stable_lock = drift <= _COASTAL_CAST_RECHECK_DRIFT
        solid = recheck_ret is not None and recheck_ret.state == "hit"
        if pond_direct:
            wrong_quality = require_gold and match_fish_shadow(
                recheck_fish, anchor, max_distance=_COASTAL_CAST_VERIFY_RADIUS, is_gold=False,
            ) is not None
            nearby, relocated = _pond_recheck_targets(
                compatible, anchor, nearby, cur_target, shift, captured_at,
                hidden_lock=solid and stable_lock and not wrong_quality, runtime=runtime,
            )
            can_cast_without_detection = stable_lock and relocated is None and not wrong_quality
    locked = recheck_ret is not None and recheck_ret.state == "hit" and (nearby is not None or can_cast_without_detection)
    # The ring can pick up a different fish. Carry motion only across a
    # unique, camera-compensated match to the previous live shadow.
    tracked = None
    if relocated is not None and cur_target is not None and cur_target.live_synced:
        previous = cur_target.shifted(*shift)
        dt = captured_at - previous.last_seen_at
        radius = _pond_identity_radius(dt) if pond_direct else _fish_tracking_radius(dt)
        scale = capture_view_scale(runtime) if pond_direct else (1.0, 1.0)
        matches = [f for f in compatible if _ref_dist(f.cx - previous.x, f.cy - previous.y, scale) <= radius]
        if len(matches) == 1 and matches[0] is relocated and previous.is_gold == relocated.is_gold:
            tracked = previous.updated_from_match(relocated, captured_at)
            if tracked.turn_detected and active_tracker is not None:
                active_tracker.mark_cast_dirty("鱼影掉头")
    first_hit = False
    if trial:
        first_hit = bool(locked and trial.pending and trial.pending.direct)
        _observe_flick(
            trial, recheck_ret, nearby if locked else relocated, recheck_fish, captured_at,
            cur_target, shift, runtime, reset=not locked and relocated is not None,
            clamped=recheck_ret is not None and servo.is_clamped(recheck_ret, bg_shift=move_bg),
        )
        if first_hit:
            residual = None
            if nearby and trial.current and trial.current.association_valid:
                residual = (nearby.cx - anchor[0], nearby.cy - anchor[1])
            runtime.log(f"首段白实线命中，首段鱼影中心残差={residual}。", detail=True)
    if locked and recheck_ret is not None:
        confirmed_target = cur_target
        final_edge_dist: float | None = None
        if nearby is not None:
            if isinstance(servo, _AdaptiveReticleServo) and stable_lock:
                servo.observe_target(recheck_ret, nearby, recheck_fish, captured_at, runtime)
            edge_x, edge_y = nearby.cx - recheck_ret.cx, nearby.cy - recheck_ret.cy
            if isinstance(servo, _AdaptiveReticleServo) and servo.profile.mode == "pond" and nearby.bank_offset:
                # Keep a safe solid lock rather than centering back onto the grass.
                edge_x += nearby.bank_offset[0]
                edge_y += nearby.bank_offset[1]
            edge_dist = math.hypot(edge_x, edge_y)
            final_edge_dist = edge_dist
            full_pond_move = isinstance(servo, _ReticleServo) and servo.full_pond_move
            pond_lead = _pond_intercept(servo, tracked) if predictive_lead and tracked else None
            if full_pond_move and pond_lead is None:
                pond_lead = (0.0, 0.0)
            skipped_moving = False
            nudge_vec: tuple[float, float] | None = None
            if isinstance(servo, _AdaptiveReticleServo):
                # Keep the adaptive strategy's single, bounded correction on the observed fish.
                if center_nudges_done == 0 and edge_dist >= 28.0:
                    isolated = sum(math.hypot(f.cx - anchor[0], f.cy - anchor[1]) <= 125 for f in recheck_fish) == 1
                    step = servo.center_step(
                        (edge_x, edge_y), drift=drift, isolated=isolated,
                        ordinary=not require_gold and not nearby.is_gold and quality_policy == "all",
                        confidence=_ai_conf_of(nearby) or 0.0,
                    )
                    nudge_vec = (edge_x * step, edge_y * step)
            else:
                nudge_vec, _step_frac, skipped_moving = _plan_verified_center_nudge(
                    edge_x,
                    edge_y,
                    tracked=tracked,
                    center_nudges_done=center_nudges_done,
                    predictive_lead=predictive_lead,
                    pond_lead=pond_lead,
                    full_pond_move=full_pond_move,
                    view_scale=capture_view_scale(runtime),
                    first_min_offset=center_min_offset,
                    second_min_offset=center_second_min_offset,
                )
            unsafe_release = (
                edge_dist >= _COASTAL_CAST_SAFE_RELEASE_MAX_OFFSET
                and not skipped_moving
                and not (
                    full_pond_move
                    and _ref_dist(edge_x, edge_y, capture_view_scale(runtime)) <= _POND_RELEASE_TOLERANCE_PX
                )
            )
            if (
                nudge_vec is not None
                and not isinstance(phase, _MicroProbing)
                and servo.is_clamped(recheck_ret, bg_shift=move_bg)
            ):
                # The solid ring is locked but the reticle is stuck (screen-edge
                # clamp): another calibration would only spin until the aim
                # deadline. Release on this already-solid lock instead only when
                # the offset is still within the safe release radius. A larger
                # offset must keep aiming so the clamp timeout can cancel the
                # cast instead of releasing far off-center. Never use the probe
                # phase for this shortcut: its deliberate probe move leaves a
                # stale response sample that would otherwise skip the first
                # recenter and release an off-center lock before the fish's
                # turn can be observed.
                if not unsafe_release:
                    runtime.log(
                        f"复核实线锁定但落点疑似移动受限（偏离 {edge_dist:.0f}px），跳过收心，直接松手抛竿。",
                        detail=True,
                    )
                nudge_vec = None
            if skipped_moving:
                runtime.log(f"复核仍锁定移动鱼（偏离 {edge_dist:.0f}px），跳过收心。", detail=True)
            if (
                nudge_vec is not None
                and (
                    not skip_center_nudge
                    or (unsafe_release and not isinstance(phase, _MicroProbing))
                )
                and monotonic_fn() + _COASTAL_CAST_CENTER_RECHECK_HEADROOM_S < aim_deadline
            ):
                next_phase = _ApproachTarget(target=tracked or _TrackedFish.from_live(nearby, captured_at))
                limit_time = getattr(servo, "limit_time", None)
                if callable(limit_time):
                    limit_time(aim_deadline - monotonic_fn())
                if full_pond_move:
                    dx, dy = servo.approach_move(
                        recheck_ret, recheck_ret.cx + nudge_vec[0], recheck_ret.cy + nudge_vec[1],
                        edge_dist, center=True,
                    )
                else:
                    dx = round(nudge_vec[0] * servo.gain_x)
                    dy = round(nudge_vec[1] * servo.gain_y)
                chunk_budget = getattr(servo, "chunk_budget", 1.0)
                chunks_x = chunks_y = chunk_budget
                settle_s = center_nudge_settle_s
                if isinstance(servo, _AdaptiveReticleServo):
                    servo.clear_history()
                    chunks_x = min(chunks_x, 3 if servo.x.ready else 1)
                    chunks_y = min(chunks_y, 5 if servo.y.ready else 1)
                    settle_s = servo.profile.settle_s
                    if abs(dx) > 460 or abs(dy) > 260:
                        settle_s = max(0.115, settle_s)
                dx = int(max(-460 * chunks_x, min(460 * chunks_x, dx)))
                dy = int(max(-260 * chunks_y, min(260 * chunks_y, dy)))
                send_split = getattr(servo, "send_split", None)
                if callable(send_split):
                    sent = send_split(
                        runtime.controller, recheck_ret, dx, dy, move_fn=move_fn, near=True,
                        between_chunks=lambda: runtime.sleep(_CAST_CHUNK_GAP_S),
                    )
                else:
                    servo.send_single(runtime.controller, recheck_ret, int(dx), int(dy), move_fn=move_fn)
                    sent = (dx, dy)
                if sent == (0, 0):
                    if not unsafe_release:
                        evidence.record_hit(frame, recheck_ret)
                        return _ExitHitLocked(ret=recheck_ret, aim_frame=frame, target=next_phase.target)
                else:
                    if pond_lead is not None and pond_lead != (0.0, 0.0):
                        runtime.log(
                            f"预判快瞄收心：鱼影偏离 {edge_dist:.0f}px，预计再游动 "
                            f"({pond_lead[0]:.1f},{pond_lead[1]:.1f})px，微调后重新确认。", detail=True,
                        )
                    elif pond_lead is None and tracked is not None and tracked.moving and not isinstance(servo, _AdaptiveReticleServo):
                        runtime.log(
                            f"抛竿前收心（移动鱼）：偏离 {edge_dist:.0f}px，带提前量微调后重新确认。",
                            detail=True,
                        )
                    else:
                        runtime.log(
                            f"抛竿前收心：鱼影偏离落点中心 {edge_dist:.0f}px（第 {center_nudges_done + 1} 次），微调后重新确认。",
                            detail=True,
                        )
                    if (
                        isinstance(sent, tuple)
                        and len(sent) == 2
                        and isinstance(sent[0], (int, float))
                        and isinstance(sent[1], (int, float))
                    ):
                        exp_dx = (sent[0] / servo.gain_x) if servo.gain_x > 1e-6 else nudge_vec[0]
                        exp_dy = (sent[1] / servo.gain_y) if servo.gain_y > 1e-6 else nudge_vec[1]
                    else:
                        exp_dx, exp_dy = nudge_vec
                    expected_landing_xy = (
                        int(round(recheck_ret.cx + exp_dx)),
                        int(round(recheck_ret.cy + exp_dy)),
                    )
                    return _RecheckContinue(
                        phase=next_phase,
                        ret=recheck_ret,
                        now_t=now_t,
                        sleep_s=settle_s,
                        center_nudge_used=True,
                        expected_landing_xy=expected_landing_xy,
                    )
            if unsafe_release:
                reached_target = tracked or _TrackedFish.from_live(nearby, captured_at)
                clamped_streak = phase.clamped_streak if isinstance(phase, _ApproachTarget) else 0
                runtime.log(
                    f"复核锁定偏离 {edge_dist:.0f}px，超过直接松手安全阈值 "
                    f"{_COASTAL_CAST_SAFE_RELEASE_MAX_OFFSET:.0f}px，未直接松手，继续收心/瞄准后再抛。",
                    detail=True,
                )
                return _RecheckContinue(
                    phase=_ApproachTarget(target=reached_target, clamped_streak=clamped_streak),
                    ret=recheck_ret,
                    now_t=now_t,
                    sleep_s=None,
                )
            confirmed_target = _TrackedFish.from_live(nearby, now_t)
        if isinstance(servo, _AdaptiveReticleServo):
            offset = f"{nearby.cx - anchor[0]:.0f},{nearby.cy - anchor[1]:.0f}" if nearby else "未检出"
            runtime.log(f"自适应松手复核：落点 {anchor}，鱼影相对中心 ({offset})，帧间漂移 {drift:.1f}px。", detail=True)
        if first_hit:
            runtime.log("甩狙无需收心直接命中。", detail=True)
        evidence.record_hit(frame, recheck_ret)
        runtime.log(
            f"抛竿前复核：白实线附近仍有目标鱼影（偏离 {final_edge_dist:.0f}px），松手抛竿。"
            if final_edge_dist is not None
            else (
                "抛竿前复核：鱼影未单独检出，但白实线仍锁定"
                f"（cov={recheck_ret.coverage:.2f}, tr={recheck_ret.transitions}, 复核2次={confirmed_on_fresh_frame2}），松手抛竿。"
            ),
            detail=True,
        )
        return _ExitHitLocked(ret=recheck_ret, aim_frame=frame, target=confirmed_target)

    # Continue within the original deadline, preserving only verified motion.
    next_phase = phase
    next_now = now_t
    if relocated is not None:
        reanchored = tracked or _TrackedFish.from_live(relocated, captured_at)
        next_phase = _ApproachTarget(target=reanchored)
        next_now = reanchored.last_seen_at
        runtime.log("抛竿前复核未锁定目标，重新定位鱼影继续瞄准。", detail=True)
    elif isinstance(phase, (_ApproachTarget, _MicroProbing)):
        next_phase = _ApproachTarget(target=phase.target.shifted(*shift).with_cleared_velocity())
    # Pause on hit, resume only when the failed recheck supplies a fresh fish.
    if (isinstance(servo, _AdaptiveReticleServo) and tracking and relocated is not None
            and recheck_ret is not None and recheck_ret.state in ("hit", "miss")
            and isinstance(next_phase, _ApproachTarget) and stable_lock):
        water = relocated.lead_water if servo.profile.mode == "pond" else (ocean_water() if ocean_water else None)
        servo.resume_recheck(frame, recheck_ret, next_phase.target, recheck_fish, water, runtime)
        servo.bank = relocated.bank_offset
    else:
        if tracking:
            runtime.log("鱼影预判跳过：复核无连续目标或落点漂移过大。", detail=True)
        servo.clear_history()
    return _RecheckContinue(
        phase=next_phase,
        ret=recheck_ret,
        now_t=next_now,
        sleep_s=0.065 if recheck_ret is None else None,
    )


def _confirm_direct_hit(
    *,
    frame: Frame,
    ret: CastReticle,
    cur_target: _TrackedFish | None,
    now_t: float,
    track_coastal_target: bool,
    center_nudges_done: int,
    runtime: RuntimeProtocol,
    servo: _ReticleServoLike,
    evidence: _AimEvidence,
    detect_reticle: Callable[[Frame, tuple[int, int] | None], CastReticle | None],
    move_fn: Callable[..., object],
) -> _DirectHitOutcome:
    """Confirm a direct solid-ring lock with optional bounded center/lead nudge & rollback."""
    center_used = False

    # When a live AI fish center has been observed on THIS locked aiming camera AND
    # mouse gain is calibrated for this PC, if the reticle caught off-center on
    # the solid lock (14-110 px away), apply ONE bounded center-nudge with instant
    # rollback if it ever slips off the solid ring. Never nudge toward stale pre-aim
    # coordinates before the aiming camera has re-anchored (`live_synced`).
    if (
        center_nudges_done == 0
        and cur_target is not None
        and cur_target.live_synced
        and servo.calibrated
        and cur_target.source in ("ai_fish", "ai_gold")
        and (now_t - cur_target.last_seen_at) <= 0.45
    ):
        edge_dx = cur_target.x - ret.cx
        edge_dy = cur_target.y - ret.cy
        edge_dist = math.hypot(edge_dx, edge_dy)
        lower_left_target = (
            track_coastal_target
            and cur_target.x < PLAYER_SCREEN_CENTER[0]
            and cur_target.y > PLAYER_SCREEN_CENTER[1]
        )
        nudge_limit = 90.0 if lower_left_target else 78.0
        if 14.0 < edge_dist <= nudge_limit:
            center_used = True
            step_frac = min(45.0, edge_dist * 0.80) / edge_dist
            cdx = int(max(-240, min(240, round(edge_dx * step_frac * servo.gain_x))))
            cdy = int(max(-180, min(180, round(edge_dy * step_frac * servo.gain_y))))
            if abs(cdx) >= 10 or abs(cdy) >= 10:
                tx_snap, ty_snap = cur_target.x, cur_target.y
                rx_snap, ry_snap = ret.cx, ret.cy
                nudge_res = servo.try_nudge_with_rollback(
                    runtime,
                    ret,
                    cdx,
                    cdy,
                    detect_reticle=detect_reticle,
                    move_fn=move_fn,
                    accept_post=lambda r: (
                        not track_coastal_target
                        or math.hypot(r.cx - tx_snap, r.cy - ty_snap) <= edge_dist
                    ),
                    accept_back=lambda r: (
                        not track_coastal_target
                        or math.hypot(r.cx - rx_snap, r.cy - ry_snap) <= 40.0
                    ),
                )
                if isinstance(nudge_res, _NudgeHit):
                    evidence.record_hit(nudge_res.frame, nudge_res.ret)
                    if nudge_res.rolled_back:
                        runtime.log(
                            f"抛竿收心回退至原实线锁定点（cov={nudge_res.ret.coverage:.2f}, tr={nudge_res.ret.transitions}），立即松手抛竿。",
                            detail=True,
                        )
                    else:
                        runtime.log(
                            f"抛竿落点已收心至鱼影中心附近并实线锁定（偏移 {edge_dist:.0f}px→居中），立即松手抛竿。",
                            detail=True,
                        )
                    return _DirectHitConfirmed(
                        exit_state=_ExitHitLocked(ret=nudge_res.ret, aim_frame=nudge_res.frame, target=cur_target),
                        center_nudge_used=center_used,
                    )
                evidence.last_frame = nudge_res.last_frame
                return _DirectHitSlipped(center_nudge_used=center_used)

    evidence.record_hit(frame, ret)
    runtime.log(
        f"抛竿落点实线命中鱼影（cov={ret.coverage:.2f}, tr={ret.transitions}），立即松手抛竿。",
        detail=True,
    )
    return _DirectHitConfirmed(
        exit_state=_ExitHitLocked(ret=ret, aim_frame=frame, target=cur_target),
        center_nudge_used=center_used,
    )


def _settle_cancelled_release(
    plan: _ReleaseCancelled,
    *,
    runtime: RuntimeProtocol,
    adapter: ForegroundInputProtocol,
    fishing_vision: FishingVisionProtocol,
    evidence: _AimEvidence,
    monotonic_fn: Callable[[], float],
) -> AimResult:
    """Wait for cancel settle after LMB release and retract if an accidental cast landed in water."""
    from obsyc.agent.fishing_vision import (
        is_idle_hud,
        retract_cast_and_wait,
        retract_if_line_still_active,
    )

    # Wait for cancel settle (short when released on red land; ~1.05s when released over
    # water so any accidental cast bobber finishes flying and can accept a retract click).
    settle_wait = 0.55 if plan.on_red else 1.05
    settle_deadline = monotonic_fn() + settle_wait
    chk = evidence.last_frame
    while monotonic_fn() < settle_deadline and not runtime.stopped:
        runtime.sleep(0.15)
        chk = runtime.capture()
        if is_idle_hud(fishing_vision, chk):
            break
    if runtime.stopped:
        return AimResult("stopped", chk, evidence.drop_xy)
    if not plan.on_red:
        if fishing_vision.rod_action_ready:
            chk = retract_if_line_still_active(runtime, adapter, fishing_vision, chk)
        elif (
            evidence.last_ret is not None
            and evidence.last_ret.state in ("hit", "miss")
            and fishing_vision.tool_tab_ready
            and not is_idle_hud(fishing_vision, chk)
        ):
            # With only the Tab template, require a visible water ring just before release.
            retract_cast_and_wait(runtime, adapter, fishing_vision, timeout_s=2.6, retries=2)
            chk = runtime.capture()
    return evidence.build_result("cancelled", chk, cancel_reason=plan.reason, target=plan.target)

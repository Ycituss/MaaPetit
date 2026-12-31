"""Coastal fishing aim and cast."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
import math
import time as wall_time
from typing import TYPE_CHECKING, Any

import numpy as np

from obsyc.agent.adaptive_flick import AdaptiveProfile, CastMode, SwimTrack, raw_size
from obsyc.agent.img_types import Frame
from obsyc.agent.game_view import clamp_hs
from obsyc.agent.flick_calibration import FlickTrial
from obsyc.agent import debug_hud, video_annotations
from obsyc.agent.time_budget import count_event

from .models import (
    coastal_reference_frame,
    FishShadow,
    COASTAL_FISH_MAX_Y,
    normalize_fish_target_quality,
    match_fish_shadow,
    CastReticle,
    AimResult,
)
from .cast_settings import (
    _CAST_TARGET_SNAP_RADIUS,
    _CAST_TARGET_HIT_RADIUS,
    _FLICK_CAST_CENTER_MIN_OFFSET,
    _FLICK_CAST_CENTER_SECOND_MIN_OFFSET,
    _COASTAL_CAST_CENTER_MAX_STEP,
    _CAST_AIM_STEP_SETTLE_S,
    _CAST_FLICK_STEP_SETTLE_S,
    _CAST_DIRECT_SETTLE_S,
    _CAST_FLICK_DIRECT_SETTLE_S,
    _CAST_DIRECT_SAMPLE_GAP_S,
    _CAST_FLICK_SAMPLE_GAP_S,
    _CAST_RESPONSE_TIMEOUT_S,
    _CAST_CHUNK_GAP_S,
    _CAST_DIRECT_MIN_DISTANCE,
    _CAST_LEAD_MAX_PX,
)
from .reticle_detector import detect_runtime_reticle
from .shadow_detector import detect_fish_shadows
from .adaptive_tracker import CoastalAdaptiveTracker
from .ocean_mask import segment_open_ocean
from .reticle_servo import _ReticleServo, _AdaptiveReticleServo
from .target_tracking import (
    _AimCameraMotionTracker,
    _TrackedFish,
    _AwaitingTarget,
    _ApproachTarget,
    _MicroProbing,
    _AimPhase,
    _phase_target,
    _phase_first_live_snap,
)
from .aim_state import (
    _CastResponse,
    _AimEvidence,
    _ExitHitLocked,
    _ExitNeedCancelPull,
    _ExitStaminaExhausted,
    _ExitUserStopped,
    _LoopExit,
    _ReleaseCastNow,
    _ReleaseCancelled,
    _ReleaseStamina,
    _ReleaseStopped,
    _ReleasePlan,
    _refresh_phase_from_scan,
    _update_clamp_state,
    _SteeringMove,
    _compute_steering_step,
    _pond_intercept,
    _publish_aim_focus,
)
from .cast_confirmation import (
    _execute_cancel_pull,
    _RecheckContinue,
    _DirectHitConfirmed,
    _observe_flick,
    _confirm_verified_hit,
    _confirm_direct_hit,
    _settle_cancelled_release,
)
from .flick_response import (
    _evaluate_flick_response_timeout,
    _FlickSettler,
    _reset_recovery,
    _ReticleReveal,
    _record_flick_input,
)

if TYPE_CHECKING:
    from obsyc.agent.protocols import (
        CoastalVisionProtocol,
        FishingVisionProtocol,
        FoodVisionProtocol,
        ForegroundInputProtocol,
        RuntimeProtocol,
    )


def _show_aim_reticle(
    ret: CastReticle, cur_target: _TrackedFish | None, now_t: float, aim_started_at: float, timeout_s: float,
) -> None:
    _publish_aim_focus(ret, cur_target)
    if debug_hud.is_active():
        debug_hud.update_fishing(
            phase="aiming",
            phase_label="闭环瞄准中",
            detail=f"落点 {ret.state} ({ret.cx},{ret.cy}) cov={getattr(ret, 'coverage', 0.0):.2f} tr={getattr(ret, 'transitions', 0)}",
            timer_label="瞄准超时",
            elapsed_s=max(0.0, now_t - aim_started_at),
            timeout_s=timeout_s,
            fish_shadow={
                "state": "locked" if ret.state == "hit" else "aiming",
                "x": int(round(cur_target.x)) if cur_target is not None else None,
                "y": int(round(cur_target.y)) if cur_target is not None else None,
                "reticle_state": str(ret.state),
                "reticle_xy": [int(ret.cx), int(ret.cy)],
            },
            force=ret.state == "hit",
        )


def _show_missing_reticle(missing_ret_streak: int, max_missing: int, elapsed: float, timeout_s: float) -> None:
    video_annotations.publish("focus", ())
    if debug_hud.is_active():
        debug_hud.update_fishing(
            phase="aiming",
            phase_label="闭环瞄准中",
            detail=f"未识别到抛竿指示器 ({missing_ret_streak}/{max_missing})",
            timer_label="瞄准超时",
            elapsed_s=max(0.0, elapsed),
            timeout_s=timeout_s,
            fish_shadow={
                "state": "aiming",
                "reticle_state": "missing",
            },
        )


def aim_and_cast_reticle(
    runtime: RuntimeProtocol,
    adapter: ForegroundInputProtocol,
    coastal: CoastalVisionProtocol,
    fishing_vision: FishingVisionProtocol,
    *,
    mode: str = "strict",
    initial_target: FishShadow | None = None,
    ocean_side: str | None = None,
    fallback_hold_s: float = 0.35,
    timeout_s: float = 4.5,
    target_quality: str = "all",
    fish_detector: Callable[[Frame], list[FishShadow]] | None = None,
    cancel_direction: str | None = None,
    tracker: CoastalAdaptiveTracker | None = None,
    abort_check: Callable[[Frame, CastReticle | None], str | None] | None = None,
    verify_fish_before_release: bool = False,
    predictive_lead: bool = True,
    direct_first_move: bool = False,
    adaptive_mode: CastMode | None = None,
    motion_lead: bool = False,
    unhide_upward_on_miss: bool = False,
    horizontal_scale: float = 1.0,
    confirm_unseen_hit: bool = False,
    initial_frame: Frame | None = None,
    food_vision: FoodVisionProtocol | None = None,
) -> AimResult:
    """Hold Left Mouse Button and closed-loop steer the cast reticle onto a fish until solid HIT.

    - While holding LMB, mouse deltas move the cast reticle while the camera smoothly pans
      (~0.55x) toward the reticle and shifts vertically (~±80 px) across bank elevation drops;
      `_AimCameraMotionTracker` tracks background shifts so fish tracking and gain calibration
      operate in world space.
    - With predictive lead enabled, uses live fish velocity to lead the target by up to 42 px.
    - Coastal patrol rechecks a solid ring before release, nudges once toward a visible
      off-center fish and rechecks again. A persistent solid ring can still confirm a
      fish hidden by its glow.
    - `mode="strict"`: Servos onto `initial_target` (or live deep-water fish); fast-fails if
      the reticle covers the candidate without turning solid (proving it is not a real fish)
      or hits max cast radius, then drags onto dry land (`red`) before release to cancel cleanly.

    All `relative_camera()` calls here pass `humanize=False`: this is a tight per-frame
    proportional closed loop against `timeout_s`, and stacking humanized sub-stepping on top
    of its own corrections would slow convergence and risk timing out the aim.
    """
    from obsyc.agent.fishing_vision import CENTER_TOAST_ROI, NO_STAMINA_KEYWORDS, set_left_hold
    from obsyc.agent.navigation.controller import relative_camera
    from obsyc.agent.task_control import task_time

    if mode != "strict":
        raise ValueError(f"Unsupported fishing aim mode: {mode}")
    track_coastal_target = initial_target is not None and (
        ocean_side in ("left", "right") or direct_first_move
    )
    # Bridge fishing also uses strict mode without opting into direct_first_move.
    # Coastal and inland-lake patrol opt in, and only the first steering tick may
    # use the new aiming-camera position.
    trace_approach = direct_first_move and track_coastal_target
    direct_pending = trace_approach
    followup_used = False
    settler = _FlickSettler()
    response = _CastResponse(deadline=0.0, near=False)
    retry_used = False
    retrying = False
    retry_pixels: Frame | None = None
    quality_policy = normalize_fish_target_quality(target_quality)
    adapter.release()
    adapter.check()

    init_now = task_time.monotonic()
    active_tracker = tracker if tracker is not None else CoastalAdaptiveTracker()
    trial = (
        active_tracker._flick_trial
        if trace_approach and adaptive_mode is None and isinstance(active_tracker._flick_trial, FlickTrial)
        else None
    )
    evidence = _AimEvidence(last_frame=initial_frame if initial_frame is not None else runtime.capture())
    pre_hold_at = task_time.monotonic() if trial and trial.pond_motion and active_tracker.pond_patrol else None
    cam_motion = _AimCameraMotionTracker()
    adaptive: _AdaptiveReticleServo | None = None
    if adaptive_mode is not None:
        size = raw_size(runtime)
        profile = active_tracker.adaptive_profile
        if profile is None or profile.mode != adaptive_mode or profile.size != size:
            profile = AdaptiveProfile(adaptive_mode, size)
            active_tracker.adaptive_profile = profile
            runtime.log(f"甩狙2.0原始分辨率 {size or '未知，仅本次学习'}，初始倍率 "
                        f"({profile.x.gain:.2f},{profile.y.gain:.2f})。", detail=True)
        adaptive = _AdaptiveReticleServo(active_tracker, runtime.capture_vertical_scale, profile)
        if motion_lead:
            adaptive.swim = SwimTrack()
            runtime.log("甩狙2.0：鱼影运动预判已开启。", detail=True)
    servo = adaptive or _ReticleServo(active_tracker, runtime.capture_vertical_scale, flick=trace_approach)
    flick_enhanced = trace_approach and adaptive is None
    if adaptive is None and trace_approach and not active_tracker.allow_flick():
        direct_pending = False
        runtime.log("连续两次首段过冲，本次改用分段瞄准。", detail=True)
    phase: _AimPhase = (
        _ApproachTarget(target=_TrackedFish.from_initial(initial_target, init_now))
        if initial_target is not None
        else _AwaitingTarget()
    )
    cached_ocean: Frame | None = None
    reveal = _ReticleReveal()
    missing_ret_streak = 0
    reticle_ever_seen = False
    stamina_ocr_checked = False
    center_nudges_done = 0
    post_nudge_anchor_xy: tuple[int, int] | None = None
    pre_move_pixels: Frame | None = None
    ret_fresh_after_move = False

    hs = clamp_hs(horizontal_scale)
    hs_kw: dict[str, Any] = {"horizontal_scale": hs} if hs < 0.999 else {}

    def _detect_reticle(img: Frame, hint: tuple[int, int] | None = None) -> CastReticle | None:
        if hs_kw:
            try:
                return detect_runtime_reticle(
                    coastal, runtime, img, hint_xy=hint, **hs_kw,
                )
            except TypeError:
                pass
        return detect_runtime_reticle(coastal, runtime, img, hint_xy=hint)

    def _scan_fish(
        img: Frame,
        exclude_xy: tuple[float, float] | None,
        first_live_snap: bool,
    ) -> list[FishShadow]:
        nonlocal cached_ocean
        if fish_detector is not None:
            fishes = fish_detector(coastal_reference_frame(img, hs))
            if exclude_xy is not None and not first_live_snap:
                # The broad glare mask can hide the very last correction. Keep
                # confident model detections outside the bright center for adaptive pond casts.
                return [f for f in fishes if abs(f.cx - exclude_xy[0]) > 72.0 or abs(f.cy - exclude_xy[1]) > 50.0
                        or (adaptive_mode == "pond" and f.source == "ai_fish" and f.peak_contrast >= 65
                            and math.hypot(f.cx - exclude_xy[0], f.cy - exclude_xy[1]) >= 32)]
            return fishes
        if cached_ocean is None:
            cached_ocean = segment_open_ocean(img, tracker=active_tracker, **hs_kw)
        return detect_fish_shadows(
            img,
            ocean_mask=cached_ocean,
            tracker=active_tracker,
            max_y=COASTAL_FISH_MAX_Y if track_coastal_target or verify_fish_before_release else 575,
            exclude_xy=None if track_coastal_target and first_live_snap else exclude_xy,
            **hs_kw,
        )

    plan: _ReleasePlan
    release_at: float | None = None
    set_left_hold(adapter, True, allow_background=False)
    try:
        # The first pond capture at 250ms often precedes the ring in adaptive_flick;
        # keep 0.36s for adaptive pond casts and trim direct flick startup to 0.16s.
        initial_hold_s = (
            0.36
            if adaptive_mode == "pond"
            else (
                max(0.14, min(0.16, fallback_hold_s))
                if flick_enhanced
                else max(0.18, min(0.25, fallback_hold_s))
            )
        )
        if (pre_hold_at is not None and active_tracker.pond_patrol is not None and fish_detector is not None
                and evidence.last_frame is not None and predictive_lead):
            started = task_time.monotonic()
            active_tracker.pond_patrol.prepare(evidence.last_frame, fish_detector, pre_hold_at)
            initial_hold_s = max(0.0, initial_hold_s - (task_time.monotonic() - started))
        runtime.sleep(initial_hold_s)
        aim_started_at = task_time.monotonic()
        aim_deadline = aim_started_at + timeout_s
        loop_exit: _LoopExit | None = None

        while task_time.monotonic() < aim_deadline and not runtime.stopped:
            count_event("aim_tick")
            adapter.check()
            frame = runtime.capture()
            now_t = task_time.monotonic()
            cam_motion.observe(frame)
            move_bg = cam_motion.move_shift
            evidence.last_frame = frame
            evidence.last_aim_frame = frame

            ret = _detect_reticle(frame, None if missing_ret_streak > 0 or retry_pixels is not None else servo.predict_hint())
            evidence.last_ret = ret
            evidence.ret_seq = servo.move_seq
            if pre_move_pixels is not None:
                frame_sub = frame[::16, ::16]
                moved_frame_seen = (
                    frame_sub.shape != pre_move_pixels.shape
                    or not np.array_equal(frame_sub, pre_move_pixels)
                )
                if moved_frame_seen:
                    pre_move_pixels = None
                    ret_fresh_after_move = ret is not None
                else:
                    ret_fresh_after_move = False
            else:
                ret_fresh_after_move = ret is not None
            servo.limit_time(aim_deadline - now_t)
            if trial:
                trial.frame_h, trial.frame_w = frame.shape[:2]
            if abort_check is not None:
                abort_reason = abort_check(frame, ret)
                if abort_reason:
                    loop_exit = _ExitNeedCancelPull(
                        reason=str(abort_reason),
                        abort_triggered=True,
                        target=_phase_target(phase),
                    )
                    break
            if ret is None:
                post_nudge_anchor_xy = None
                missing_ret_streak += 1
                max_missing = 7 if unhide_upward_on_miss else 6
                _show_missing_reticle(missing_ret_streak, max_missing, now_t - aim_started_at, timeout_s)
                # For direct flick_cast (`flick_enhanced`), only run OCR for zero-stamina toast
                # before the reticle has ever appeared (mid-aim dropouts cannot be 0-stamina
                # refusal), and skip the 115ms blocking OCR when food HUD + toast template both
                # confirm stamina is healthy. Keep non-flick strategies on the original streak==2 path.
                if flick_enhanced:
                    if not reticle_ever_seen and not stamina_ocr_checked and missing_ret_streak in (2, 3):
                        run_stamina_ocr = False
                        fv_ready = food_vision is not None and bool(getattr(food_vision, "ready", False))
                        fv_toast_ready = food_vision is not None and bool(getattr(food_vision, "toast_ready", False))
                        if fv_ready and fv_toast_ready:
                            assert food_vision is not None
                            st_aim = food_vision.inspect(frame)
                            toast_pill_fn = getattr(food_vision, "has_center_toast_pill", None)
                            has_toast_pill = bool(toast_pill_fn(frame)) if callable(toast_pill_fn) else False
                            if st_aim.hunger_zero or st_aim.low_stamina_toast or has_toast_pill:
                                run_stamina_ocr = True
                            elif st_aim.hud_visible:
                                run_stamina_ocr = False
                            else:
                                run_stamina_ocr = missing_ret_streak == 3
                        else:
                            run_stamina_ocr = missing_ret_streak == 3
                        if run_stamina_ocr:
                            stamina_ocr_checked = True
                            if runtime.find_text(NO_STAMINA_KEYWORDS, roi=CENTER_TOAST_ROI, frame=frame, ignore_case=True) is not None:
                                loop_exit = _ExitStaminaExhausted(frame=frame)
                                break
                elif missing_ret_streak == 2:
                    if runtime.find_text(NO_STAMINA_KEYWORDS, roi=CENTER_TOAST_ROI, frame=frame, ignore_case=True) is not None:
                        loop_exit = _ExitStaminaExhausted(frame=frame)
                        break
                if (unhide_upward_on_miss and 2 <= missing_ret_streak < max_missing
                        and reveal.advance(frame, runtime, servo, settler, relative_camera)):
                    cam_motion.mark_move_origin()
                    pre_move_pixels = frame[::16, ::16].copy()
                    ret_fresh_after_move = False
                    retry_pixels = None
                    retrying = False
                    runtime.sleep(0.09)
                    continue
                if missing_ret_streak >= max_missing:
                    runtime.log("按住抛竿后未识别到抛竿落点指示器，取消本次瞄准。", detail=True)
                    loop_exit = _ExitNeedCancelPull(
                        reason="no_reticle",
                        abort_triggered=False,
                        target=_phase_target(phase),
                    )
                    break
                runtime.sleep(0.07)
                continue

            missing_ret_streak = 0
            reticle_ever_seen = True
            cur_target = _phase_target(phase)
            _show_aim_reticle(ret, cur_target, now_t, aim_started_at, timeout_s)
            evidence.observe_reticle(frame, ret)
            if ret.state != "hit":
                post_nudge_anchor_xy = None

            # Wait for actual world-space reticle motion, even when the game renders fresh
            # scenery or pans the camera. Never stack compensation on an unacknowledged command.
            retry_now = False
            if adaptive is not None:
                adaptive.measure(frame)
            if (adaptive is not None and ret.state == "hit" and adaptive.awaiting_response(ret, near=True)
                    and now_t < response.deadline - (0.0 if adaptive.nudging_lock() else 0.20)):
                # A solid ring can appear before the input takes effect. Give the
                # command a chance to arrive before taking the verification frame.
                response.observe(frame)
                runtime.sleep(0.012)
                continue
            recovered: list[FishShadow] | None = None
            waiting = trace_approach and ret.state != "hit" and servo.awaiting_response(ret, near=response.near, bg_shift=move_bg)
            if (waiting and adaptive is not None and adaptive.shift is None and ret.state == "miss"
                    and response.samples >= 2 and now_t >= response.deadline - 0.12 and not response.checked_target):
                response.checked_target = True
                cached_ocean = None
                visible = _scan_fish(frame, None, False)
                if runtime.stopped:
                    loop_exit = _ExitUserStopped(frame=frame)
                    break
                if adaptive.recovered_progress(ret, visible, now_t):
                    recovered = visible
                    waiting = False
                    runtime.log("镜头运动抵消落点位移，已按鱼影与落点间距确认响应。", detail=True)
            if waiting:
                response.observe(frame)
                if now_t < response.deadline:
                    runtime.sleep(
                        0.012
                        if adaptive is not None
                        else (_CAST_FLICK_SAMPLE_GAP_S if flick_enhanced else _CAST_DIRECT_SAMPLE_GAP_S)
                    )
                    continue
                gate, retry_pixels = _evaluate_flick_response_timeout(
                    ret=ret,
                    frame=frame,
                    cur_target=cur_target,
                    settling=settler.active,
                    retry_used=retry_used,
                    retry_pixels=retry_pixels,
                    response=response,
                    servo=servo,
                    move_bg=move_bg,
                    runtime=runtime,
                )
                if trial and gate.kind != "continue":
                    trial.pending = None
                    runtime.log("甩狙跳过学习：响应超时或限幅重试。", detail=True)
                if gate.kind == "cancel" and gate.exit_state is not None:
                    loop_exit = gate.exit_state
                    break
                if gate.kind == "continue":
                    if gate.extend_deadline:
                        response.deadline = task_time.monotonic() + _CAST_RESPONSE_TIMEOUT_S
                    runtime.sleep(_CAST_AIM_STEP_SETTLE_S)
                    continue
                if gate.clear_settling:
                    settler.stop()
                if gate.clear_history:
                    servo.clear_history()
                if gate.kind == "retry":
                    retry_used = retry_now = True
                    if isinstance(phase, _MicroProbing):
                        phase = _ApproachTarget(target=phase.target)
            else:
                retry_pixels = None

            # Observe the long move before calibrating or issuing a second input.
            # Re-enter the normal loop to preserve the deadline and stop checks.
            if settler.active and cur_target is not None and recovered is None:
                # Measure overshoot against the commanded intercept. Keep the
                # real detection in the tracking and calibration histories.
                commanded = cur_target
                if trial is not None and trial.pond_motion is not None:
                    commanded = replace(cur_target, x=servo.aim_x, y=servo.aim_y)
                settle_action, settle_sleep = settler.observe(
                    ret=ret,
                    frame=frame,
                    cur_target=commanded,
                    move_bg=move_bg,
                    last_step_bg=cam_motion.last_step,
                    servo=servo,
                    tracker=active_tracker,
                    trial=trial,
                    runtime=runtime,
                )
                if settle_action == "cancel":
                    loop_exit = _ExitNeedCancelPull(reason="timeout", abort_triggered=False, target=cur_target)
                    break
                if settle_action == "continue":
                    runtime.sleep(settle_sleep)
                    continue

            # Calibrate before processing a solid lock, including single-step hits.
            before_gain = (servo.gain_x, servo.gain_y)
            was_settling = settler.active
            if retrying:
                # A late response can include both commands; never teach that as gain.
                runtime.log(f"纠偏重试收到反馈：{servo.response_detail(ret, response.samples + 1, bg_shift=move_bg)}。", detail=True)
                servo.clear_history()
                retrying = False
            elif adaptive is not None:
                if not was_settling and adaptive.has_motion_sample(ret):
                    # Learn when a new frame normally reflects an input. A missed poll
                    # costs more than a slightly longer initial wait on slower devices.
                    # One additional poll costs a full capture and detection.
                    # Follow repeated late frames past the old 165ms ceiling, but
                    # do not learn a boundary stall as normal input latency.
                    if response.samples <= 2:
                        delta = 0.012 if response.samples else -0.004
                        adaptive.profile.settle_s = min(0.205, max(0.035, adaptive.profile.settle_s + delta))
                observed = adaptive.response(ret)
                if observed is not None:
                    shift = adaptive.shift
                    motion = f"({shift[0]:.1f},{shift[1]:.1f})" if shift is not None else "未知"
                    runtime.log(
                        f"自适应反馈：镜头偏移 {motion}，沿输入方向 {observed[2]:.1f}px，"
                        f"额外采样 {response.samples} 次，纠偏等待 {adaptive.profile.settle_s * 1000:.0f}ms。",
                        detail=True,
                    )
                adaptive.observe_move(frame, ret, direct=was_settling)
            else:
                servo.calibrate(ret, direct=was_settling, bg_shift=move_bg)
            if trace_approach and not was_settling and before_gain != (servo.gain_x, servo.gain_y):
                runtime.log(
                    f"纠偏校准：倍率 ({before_gain[0]:.2f},{before_gain[1]:.2f}) → "
                    f"({servo.gain_x:.2f},{servo.gain_y:.2f})。", detail=True,
                )
            if was_settling:
                runtime.log(
                    f"首段校准：落点 ({ret.cx},{ret.cy})，更新后倍率 ({servo.gain_x:.2f},{servo.gain_y:.2f})。",
                    detail=True,
                )
            settler.stop()

            if adaptive is not None and (adaptive.shift is None or math.hypot(*adaptive.shift) > 4):
                # The shared camera tracker already projects the target into this frame.
                cached_ocean = None
                adaptive.lead = (0.0, 0.0)

            # Gate incidental gold-target hits before the final release check. Ordinary casts
            # must not be gated against pre-aim coordinates: holding LMB shifts the camera
            # by ~70-190 px, and the game's solid ring can lock well off the fish center.
            hit_allowed = True
            if (
                cur_target is not None
                and (quality_policy == "gold_only" or cur_target.is_gold)
                and math.hypot(ret.cx - (cur_target.x + move_bg[0]), ret.cy - (cur_target.y + move_bg[1]))
                > (_CAST_TARGET_SNAP_RADIUS if cur_target.first_live_snap else _CAST_TARGET_HIT_RADIUS)
            ):
                hit_allowed = False

            if ret.state == "hit":
                direct_pending = False
                if adaptive is not None and adaptive.swim is not None:
                    # A provisional hit suspends output; the verification frame
                    # determines whether tracking should resume or end.
                    adaptive.lead = (0.0, 0.0)
            rechecked = False
            if ret.state == "hit" and hit_allowed and verify_fish_before_release:
                post_nudge_frame = (
                    frame if (flick_enhanced and post_nudge_anchor_xy is not None and ret_fresh_after_move) else None
                )
                reuse_anchor = post_nudge_anchor_xy if post_nudge_frame is not None else None
                post_nudge_anchor_xy = None
                rechecked = True
                recheck_res = _confirm_verified_hit(
                    ret=ret,
                    phase=phase,
                    now_t=now_t,
                    aim_deadline=aim_deadline,
                    center_nudges_done=center_nudges_done,
                    quality_policy=quality_policy,
                    runtime=runtime,
                    servo=servo,
                    evidence=evidence,
                    detect_reticle=_detect_reticle,
                    scan_fish=_scan_fish,
                    ocean_water=lambda: cached_ocean,
                    abort_check=abort_check,
                    move_fn=relative_camera,
                    monotonic_fn=task_time.monotonic,
                    camera=cam_motion,
                    move_bg=move_bg,
                    predictive_lead=predictive_lead,
                    active_tracker=active_tracker,
                    reuse_frame=post_nudge_frame,
                    reuse_anchor_xy=reuse_anchor,
                    confirm_unseen_hit=flick_enhanced and confirm_unseen_hit,
                    confirm_fragmented_unseen_hit=flick_enhanced,
                    center_min_offset=_FLICK_CAST_CENTER_MIN_OFFSET if flick_enhanced else None,
                    center_second_min_offset=_FLICK_CAST_CENTER_SECOND_MIN_OFFSET if flick_enhanced else None,
                    center_nudge_settle_s=_CAST_FLICK_STEP_SETTLE_S if flick_enhanced else _CAST_AIM_STEP_SETTLE_S,
                )
                if not isinstance(recheck_res, _RecheckContinue):
                    loop_exit = recheck_res
                    break
                phase = recheck_res.phase
                now_t = recheck_res.now_t
                if recheck_res.center_nudge_used:
                    center_nudges_done += 1
                    cam_motion.mark_move_origin()
                    nudge_frame = evidence.last_aim_frame if evidence.last_aim_frame is not None else frame
                    pre_move_pixels = nudge_frame[::16, ::16].copy()
                    ret_fresh_after_move = False
                    if flick_enhanced and recheck_res.ret is not None:
                        post_nudge_anchor_xy = (
                            recheck_res.expected_landing_xy
                            if recheck_res.expected_landing_xy is not None
                            else (recheck_res.ret.cx, recheck_res.ret.cy)
                        )
                    if trace_approach:
                        response = _CastResponse(task_time.monotonic() + _CAST_RESPONSE_TIMEOUT_S, near=True)
                if recheck_res.sleep_s is not None:
                    runtime.sleep(recheck_res.sleep_s)
                    continue
                if recheck_res.ret is None:
                    continue
                ret = recheck_res.ret
                if evidence.last_aim_frame is not None:
                    frame = evidence.last_aim_frame

            elif ret.state == "hit" and hit_allowed:
                direct_res = _confirm_direct_hit(
                    frame=frame,
                    ret=ret,
                    cur_target=cur_target,
                    now_t=now_t,
                    track_coastal_target=track_coastal_target,
                    center_nudges_done=center_nudges_done,
                    runtime=runtime,
                    servo=servo,
                    evidence=evidence,
                    detect_reticle=_detect_reticle,
                    move_fn=relative_camera,
                )
                if direct_res.center_nudge_used:
                    center_nudges_done += 1
                if isinstance(direct_res, _DirectHitConfirmed):
                    loop_exit = direct_res.exit_state
                    break
                continue

            # Refresh visible open-water fish shadows & estimate 2D swimming velocity on camera-compensated frames.
            # Cache ocean_mask once on the aiming camera (~3x faster loop) and mask out the
            # active cast reticle itself so its glowing ring/halo on dark night water is never
            # self-detected as a moving fish shadow.
            if adaptive is not None and not rechecked:
                adaptive.bank = None
            if not rechecked:
                ret_exclude = (float(ret.cx), float(ret.cy)) if ret.state in ("hit", "miss") else None
                local = None
                if adaptive is not None and isinstance(phase, _ApproachTarget) and quality_policy == "all":
                    local = adaptive.track_local(phase.target, ret, now_t)
                old_target = _phase_target(phase)
                if recovered is not None:
                    all_fishes = recovered
                elif local is not None:
                    all_fishes = [local]
                else:
                    all_fishes = _scan_fish(frame, ret_exclude, _phase_first_live_snap(phase))
                shift = cam_motion.consume_fish_shift()
                phase = _refresh_phase_from_scan(
                    phase,
                    ret,
                    all_fishes,
                    now_t,
                    track_coastal_target=track_coastal_target,
                    quality_policy=quality_policy,
                    runtime=runtime,
                    bg_shift=shift,
                )
                if trial:
                    live = _phase_target(phase)
                    _observe_flick(
                        trial, ret, live.detection if live and live.last_seen_at == now_t else None,
                        all_fishes, now_t, cur_target, shift, runtime,
                        reset=live is not None and (
                            cur_target is None
                            or not cur_target.live_synced
                            or live.identity is not cur_target.identity
                        ),
                        clamped=servo.is_clamped(ret, bg_shift=move_bg),
                    )
                    if (trial.pond_motion is not None and active_tracker.pond_patrol is not None
                            and predictive_lead and cur_target is not None and not cur_target.live_synced
                            and initial_target is not None and live is not None and live.detection is not None
                            and live.last_seen_at == now_t and ret.state == "miss"):
                        detail = active_tracker.pond_patrol.handoff(
                            trial, frame, all_fishes, initial_target, live.detection, now_t,
                            _COASTAL_CAST_CENTER_MAX_STEP if live.detection.lead_water is not None else _CAST_LEAD_MAX_PX,
                            snap_radius=_CAST_TARGET_SNAP_RADIUS,
                        )
                        lx, ly = _pond_intercept(servo, live) or (0.0, 0.0)
                        runtime.log(f"鱼塘巡逻预判：{detail}，水域检查后提前量 ({lx:.1f},{ly:.1f})px。", detail=True)

                if (adaptive is not None and adaptive_mode == "pond" and isinstance(phase, (_ApproachTarget, _MicroProbing))
                        and phase.target.live_synced and phase.target.last_seen_at == now_t and local is None):
                    fresh = match_fish_shadow(all_fishes, (phase.target.x, phase.target.y), max_distance=1.0,
                                              is_gold=phase.target.is_gold)
                    if fresh is not None and fresh.bank_offset is not None:
                        adaptive.bank = fresh.bank_offset
                        runtime.log(f"贴岸鱼影 ({fresh.cx:.0f},{fresh.cy:.0f})，落点向水内偏移 {adaptive.bank}。", detail=True)
                if adaptive is not None and old_target is not None and isinstance(phase, _ApproachTarget):
                    current = phase.target
                    if adaptive.swim is not None:
                        water = cached_ocean
                        if adaptive_mode == "pond":
                            matched = match_fish_shadow(all_fishes, (current.x, current.y), max_distance=1.0)
                            water = matched.lead_water if matched is not None else None
                        adaptive.predict_swim(ret, current, all_fishes, now_t, water, runtime)
                    if current.last_seen_at == now_t and local is None and adaptive.shift is None:
                        matched = match_fish_shadow(all_fishes, (current.x, current.y), max_distance=1.0)
                        if matched is not None:
                            adaptive.observe_target(ret, matched, all_fishes, now_t, runtime)
                    if adaptive.swim is None:
                        adaptive.update_lead(old_target, current, now_t)
                    if current.first_live_snap and current.first_snap_miss_streak == 1 and direct_pending:
                        # Reacquire after the opening camera transition before issuing
                        # any command against the stale pre-aim position.
                        continue

            clamp_outcome = _update_clamp_state(phase, ret, servo, runtime=runtime, bg_shift=move_bg)
            if isinstance(clamp_outcome, _ExitNeedCancelPull):
                loop_exit = clamp_outcome
                break
            phase = clamp_outcome

            # A cold probe followed by an independent correction can establish the
            # gain mid-cast. Allow one long follow-up only on a fresh target lock.
            if (
                adaptive is not None and adaptive.just_confirmed and not followup_used and not retry_used
                and isinstance(phase, _ApproachTarget) and phase.target.last_seen_at == now_t
                and ret.state == "miss"
            ):
                ex, ey = phase.target.x - ret.cx, phase.target.y - ret.cy
                if (abs(ex) > 120 and adaptive.x.ready) or (abs(ey) > 120 and adaptive.y.ready):
                    direct_pending = followup_used = True
                    runtime.log("甩狙2.0已确认倍率，按当前鱼影位置快速补移。", detail=True)

            if adaptive is not None and adaptive.swim is not None:
                adaptive._lead_input = (0, 0)
                if not isinstance(phase, _ApproachTarget) or retry_now:
                    adaptive.swim.reset()
                    adaptive.lead = (0.0, 0.0)
            servo.limit_time(aim_deadline - task_time.monotonic())
            step_outcome = _compute_steering_step(
                phase,
                ret,
                servo,
                predictive_lead=predictive_lead and adaptive is None,
                evidence=evidence,
                runtime=runtime,
                direct_first_move=direct_pending,
            )
            direct_pending = False
            if not isinstance(step_outcome, _SteeringMove):
                loop_exit = step_outcome
                break
            phase = step_outcome.phase
            move_delta = step_outcome.move
            if move_delta is None:
                runtime.sleep(_CAST_AIM_STEP_SETTLE_S)
                continue

            near_correction = False
            if trace_approach and isinstance(phase, (_ApproachTarget, _MicroProbing)):
                target = phase.target
                near_correction = not step_outcome.direct and math.hypot(
                    target.x - ret.cx, target.y - ret.cy,
                ) <= _CAST_DIRECT_MIN_DISTANCE
                if retry_now:
                    # A stale target inside the micro-probe radius must not cause a new
                    # outward sweep. Retry only toward the refreshed target center.
                    if isinstance(phase, _MicroProbing):
                        move_delta = servo.approach_move(
                            ret, target.x, target.y, math.hypot(target.x - ret.cx, target.y - ret.cy), center=True,
                        )
                        phase = replace(phase, step=0)
                    move_delta = (round(move_delta[0] * 0.5), round(move_delta[1] * 0.5))
                    if move_delta == (0, 0):
                        loop_exit = _ExitNeedCancelPull(reason="timeout", abort_triggered=False, target=target)
                        break
                    retrying = True
                reason = "首段直达" if step_outcome.direct else "闭环纠偏"
                if step_outcome.direct and followup_used:
                    reason = "校准补移"
                if isinstance(phase, _MicroProbing):
                    reason = "微扫" if phase.step else "收心纠偏"
                runtime.log(
                    f"瞄准[{reason}] 落点 {ret.state} ({ret.cx},{ret.cy})，鱼影 ({target.x:.0f},{target.y:.0f})，"
                    f"距离 {math.hypot(target.x - ret.cx, target.y - ret.cy):.0f}px，"
                    f"输入 {move_delta}，倍率 ({servo.gain_x:.2f},{servo.gain_y:.2f})。", detail=True,
                )
            if retry_now:
                _reset_recovery(servo, settler)
            if adaptive is not None:
                # Use the recheck image, reticle and observation time as a single
                # baseline. A correction from a rejected hit is motion-only.
                resume = (rechecked and adaptive.swim is not None and isinstance(phase, _ApproachTarget)
                          and phase.target.last_seen_at == now_t and evidence.last_aim_frame is not None)
                sample_frame = evidence.last_aim_frame if resume else frame
                adaptive.prepare_sample(
                    frame if sample_frame is None else sample_frame, ret,
                    eligible=not retry_now and (not rechecked or resume) and isinstance(phase, _ApproachTarget),
                    reference=(phase.target if isinstance(phase, _ApproachTarget)
                               and phase.target.last_seen_at == now_t else None),
                )
                if resume:
                    adaptive._reference = None
            paced = step_outcome.direct or (adaptive is not None and (
                abs(move_delta[0]) > 460 or abs(move_delta[1]) > 260
            ))
            sent = servo.send_split(
                runtime.controller, ret, move_delta[0], move_delta[1], move_fn=relative_camera, near=near_correction,
                between_chunks=lambda: runtime.sleep(_CAST_CHUNK_GAP_S),
            )
            if adaptive is not None and adaptive.swim is not None and adaptive.lead != (0.0, 0.0):
                if not adaptive.has_motion_sample(ret):
                    runtime.log("鱼影预判未应用：分段输入未全部完成。", detail=True)
                    adaptive.clear_history()
                elif adaptive._lead_input == (0, 0):
                    runtime.log("鱼影预判未应用：近距保护、限幅或取整后输入不变。", detail=True)
                else:
                    runtime.log(f"鱼影预判已应用：输入增量 {adaptive._lead_input}，复核续追={rechecked}。", detail=True)
            if trial and not retry_now and sent == move_delta and sent != (0, 0):
                if trial.current is None:
                    runtime.log("甩狙跳过学习：输入前无同帧鱼影。", detail=True)
                _record_flick_input(trial, phase, servo, sent, step_outcome.direct)
            if sent == (0, 0):
                loop_exit = _ExitNeedCancelPull(reason="timeout", abort_triggered=False, target=_phase_target(phase))
                break
            cam_motion.mark_move_origin()
            pre_move_pixels = frame[::16, ::16].copy()
            ret_fresh_after_move = False
            if trace_approach:
                response = _CastResponse(task_time.monotonic() + _CAST_RESPONSE_TIMEOUT_S, near=near_correction)
            if step_outcome.direct:
                settler.start()
            else:
                settler.stop()
            if adaptive is not None:
                delay = adaptive.profile.settle_s
                if paced:
                    multi_chunk = abs(move_delta[0]) > 460 or abs(move_delta[1]) > 260
                    delay = max(0.115 if multi_chunk else 0.095, delay)
                runtime.sleep(delay)
            else:
                if flick_enhanced:
                    runtime.sleep(_CAST_FLICK_DIRECT_SETTLE_S if settler.active else _CAST_FLICK_STEP_SETTLE_S)
                else:
                    runtime.sleep(_CAST_DIRECT_SETTLE_S if settler.active else _CAST_AIM_STEP_SETTLE_S)

        if loop_exit is None:
            if runtime.stopped:
                loop_exit = _ExitUserStopped(frame=evidence.last_frame)
            else:
                best = evidence.best_ring_diag
                runtime.log(
                    f"闭环瞄准超时未触发实线命中（最佳 cov={best[0]:.2f}, tr={best[1]}, ib={best[2]}），取消本次抛竿。",
                    detail=True,
                )
                loop_exit = _ExitNeedCancelPull(
                    reason="timeout",
                    abort_triggered=False,
                    target=_phase_target(phase),
                )

        if isinstance(loop_exit, _ExitStaminaExhausted):
            plan = _ReleaseStamina(frame=loop_exit.frame)
        elif isinstance(loop_exit, _ExitUserStopped):
            plan = _ReleaseStopped(frame=loop_exit.frame)
        elif runtime.stopped:
            plan = _ReleaseStopped(frame=evidence.last_frame)
        elif isinstance(loop_exit, _ExitHitLocked):
            plan = _ReleaseCastNow(kind="hit_cast", frame=loop_exit.aim_frame, target=loop_exit.target)
        else:
            _reset_recovery(servo, settler)
            if (
                flick_enhanced
                and evidence.last_ret is not None
                and evidence.last_ret.state == "red"
                and not ret_fresh_after_move
                and pre_move_pixels is not None
                and not runtime.stopped
            ):
                chk_red = runtime.capture()
                evidence.last_frame = chk_red
                chk_sub = chk_red[::16, ::16]
                frame_changed = (
                    chk_sub.shape != pre_move_pixels.shape
                    or not np.array_equal(chk_sub, pre_move_pixels)
                )
                if frame_changed:
                    fresh_red = _detect_reticle(
                        chk_red,
                        (evidence.last_ret.cx, evidence.last_ret.cy),
                    )
                    evidence.last_ret = fresh_red
                    ret_fresh_after_move = fresh_red is not None
            plan = _execute_cancel_pull(
                loop_exit,
                runtime=runtime,
                servo=servo,
                evidence=evidence,
                detect_reticle=_detect_reticle,
                move_fn=relative_camera,
                ocean_side=ocean_side,
                cancel_direction=cancel_direction,
                verify_fish_before_release=verify_fish_before_release,
                quality_policy=quality_policy,
                track_coastal_target=track_coastal_target,
                fast_red_release=flick_enhanced and ret_fresh_after_move,
                scaled_cancel_pull=flick_enhanced,
            )
    finally:
        set_left_hold(adapter, False, allow_background=False)
        release_at = wall_time.perf_counter()

    if isinstance(plan, _ReleaseStamina):
        return AimResult("stamina", plan.frame, None)
    if isinstance(plan, _ReleaseStopped) or runtime.stopped:
        return AimResult("stopped", evidence.last_frame, evidence.drop_xy)
    if isinstance(plan, _ReleaseCancelled):
        if adaptive is not None and plan.reason in ("out_of_range", "timeout", "no_reticle"):
            # A device change can push a formerly safe direct move off screen.
            # Probe on the next cast without overwriting the last known good file.
            adaptive.profile.probe_next = True
        return _settle_cancelled_release(
            plan,
            runtime=runtime,
            adapter=adapter,
            fishing_vision=fishing_vision,
            evidence=evidence,
            monotonic_fn=task_time.monotonic,
        )

    if adaptive is not None and isinstance(loop_exit, _ExitHitLocked) and not retry_used:
        adaptive.commit(runtime)
    if trial and trial.pond_motion and plan.kind == "hit_cast" and not retry_used:
        motion = trial.pond_motion
        device = motion.device
        if device and motion.first_at is not None:
            # Use capture-to-release time for a clean first hit. With extra
            # inputs only the first feedback interval belongs to this push.
            delay = task_time.monotonic() - motion.first_at if servo.move_seq == 1 else motion.first_feedback
            if delay and 0 < delay <= timeout_s:
                device.latencies.append(delay)
                runtime.log(f"鱼塘直推反馈：本次 {delay:.3f}s，预计 {device.delay(delay):.3f}s，"
                            f"实线可用余量 {device.margin():.1f}px。", detail=True)
    return evidence.build_result(
        plan.kind,
        plan.frame,
        cancel_reason=None,
        target=plan.target,
        clear_target_source=plan.clear_target_source,
        released_at=release_at,
    )

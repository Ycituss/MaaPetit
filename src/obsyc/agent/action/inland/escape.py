from __future__ import annotations

import math
import numpy as np
from collections.abc import Callable
from obsyc.agent import video_annotations
from obsyc.agent.coastal_vision import FishShadow
from obsyc.agent.daily.runtime import Runtime
from obsyc.agent.fishing_bite import BiteProbe
from obsyc.agent.img_types import Frame
from obsyc.agent.inland_ai import InlandSegResult
from obsyc.agent.inland_fishing_vision import INLAND_AI_ESCAPE_CONF_FISH
from .settings import (
    RIPPLE_CHECK_AFTER_S,
    RIPPLE_SPLASH_END_S,
    ESCAPE_CHECK_AFTER_S,
    ESCAPE_EMPTY_CHECK_AFTER_S,
    ESCAPE_STALE_CHECK_AFTER_S,
    ESCAPE_CHECK_INTERVAL_S,
    ESCAPE_CHECK_RADIUS_PX,
    ESCAPE_FLICK_BOBBER_MAX_OFFSET_PX,
    ESCAPE_STALE_RADIUS_PX,
    ESCAPE_APPROACHING_MAX_RADIUS_PX,
    ESCAPE_APPROACHING_MIN_STEP_PX,
    ESCAPE_MISS_STREAK,
    ESCAPE_EMPTY_MISS_STREAK,
    ESCAPE_POST_RIPPLE_CHECK_AFTER_S,
    ESCAPE_POST_RIPPLE_CHECK_INTERVAL_S,
    ESCAPE_POST_RIPPLE_RADIUS_PX,
    ESCAPE_POST_RIPPLE_MISS_STREAK,
    ESCAPE_MIN_WATER_PX_FOR_EMPTY,
)
from .shore import FishDetectorFn


def _make_inland_escape_checker(
    detect_fish: FishDetectorFn,
    drop_xy: tuple[int, int] | None,
    *,
    bite_probe: BiteProbe | None = None,
    segment_frame: Callable[[Frame], InlandSegResult | None] | None = None,
    detect_fish_with_water: Callable[[Frame, Frame | None], list[FishShadow]] | None = None,
    detect_weak_fish: Callable[[Frame, Frame], list[FishShadow]] | None = None,
    runtime: Runtime | None = None,
    flick: bool = False,
    gold_target: bool = False,
    resume_after_ripple: bool = False,
    on_landing: Callable[[Frame, tuple[int, int]], None] | None = None,
    on_detected_escape: (
        Callable[[tuple[float, float], tuple[int, int], float, float, float], None]
        | None
    ) = None,
) -> tuple[Callable[[Frame, float, float], bool], Callable[[], None]]:
    """Build `(check_escape, reset_escape)` for `finish_cast_and_reel` on an inland lake.

    Anchors distance measurements on the *actual* floating red-and-white bobber detected in
    `water_mask` whenever available (falling back to `drop_xy`), so even a false-positive reticle
    hit with a drifted `drop_xy` retracts quickly (~3.4–3.8 s) instead of waiting out the full
    bite timeout. Tightens the required proximity radius after `ESCAPE_STALE_CHECK_AFTER_S` so
    unalerted fish lingering ~80–105 px away also retract cleanly. Once a ripple is seen at
    the confirmed bobber, direct pond casts resume visual checks when the ripple fades
    or the ordinary stale-fish review starts. Other strategies retain full protection.
    """
    from .. import inland_lake_fishing as action

    no_fish_streak = 0
    last_check_at: float | None = None
    prev_nearest_dist: float | None = None
    anchored_bobber_xy: tuple[int, int] | None = None
    pending_bobber_xy: tuple[int, int] | None = None
    ripple_seen = False
    ring_visible = False
    landing_ring = False
    splash_seen = remote_logged = False
    recent_water: Frame | None = None
    water_at = -1.0
    next_ripple_at = RIPPLE_CHECK_AFTER_S
    previous_water_view: Frame | None = None
    pending_escape = False
    empty_streak = 0
    post_ripple_away_streak = 0
    post_ripple_last_check_at: float | None = None
    post_ripple_pending_escape = False
    pending_escape_fish_xy: tuple[float, float] | None = None
    pending_escape_ref_xy: tuple[int, int] | None = None
    pending_escape_limit_px: float | None = None
    pending_escape_distance_px: float | None = None
    pending_escape_elapsed_s: float | None = None
    escape_check_history: list[str] = []

    def _escape_history(
        elapsed: float,
        *,
        nearest_fish: FishShadow | None,
        nearest_dist: float | None,
        radius_px: float,
        water_px: int,
        empty: bool,
        approaching: bool,
    ) -> str:
        ref_kind = "bobber" if anchored_bobber_xy is not None else "drop"
        if nearest_fish is None:
            fish_text = "none"
            conf_text = "-"
            source_text = "-"
            gold_text = "-"
            area_text = "-"
        else:
            fish_text = f"({nearest_fish.cx:.0f},{nearest_fish.cy:.0f})"
            conf_text = f"{float(nearest_fish.peak_contrast):.2f}"
            source_text = str(getattr(nearest_fish, "source", "-") or "-")
            gold_text = "1" if nearest_fish.is_gold else "0"
            area_text = str(int(nearest_fish.area_px))
        head = (
            f"{elapsed:.2f}s ref={ref_kind} fish={fish_text} d="
            f"{nearest_dist:.0f}" if nearest_dist is not None else
            f"{elapsed:.2f}s ref={ref_kind} fish={fish_text} d=-"
        )
        return head + (
            f" conf={conf_text} area={area_text} src={source_text} gold={gold_text} r={radius_px:.0f}"
            f" miss={no_fish_streak} empty={empty_streak} water={water_px}"
            f" empty_det={int(empty)} approaching={int(approaching)}"
        )

    def _record_escape_history(entry: str) -> None:
        escape_check_history.append(entry)
        del escape_check_history[:-8]

    def _escape_context() -> str:
        return " | 最近检查：" + " ; ".join(escape_check_history[-5:]) if escape_check_history else ""

    def _reset() -> None:
        nonlocal no_fish_streak, prev_nearest_dist, previous_water_view, pending_escape, empty_streak
        nonlocal pending_bobber_xy, recent_water, post_ripple_away_streak, post_ripple_pending_escape
        nonlocal pending_escape_fish_xy, pending_escape_ref_xy
        nonlocal pending_escape_limit_px, pending_escape_distance_px, pending_escape_elapsed_s
        recent_water = None
        no_fish_streak = empty_streak = post_ripple_away_streak = 0
        prev_nearest_dist = previous_water_view = pending_bobber_xy = None
        pending_escape = post_ripple_pending_escape = False
        pending_escape_fish_xy = None
        pending_escape_ref_xy = None
        pending_escape_limit_px = None
        pending_escape_distance_px = None
        pending_escape_elapsed_s = None
        escape_check_history.clear()

    def _decision(
        ready: bool,
        *,
        fish_xy: tuple[float, float] | None = None,
        ref_xy: tuple[int, int] | None = None,
        limit_px: float | None = None,
        distance_px: float | None = None,
        elapsed_s: float | None = None,
    ) -> bool:
        nonlocal pending_escape
        nonlocal pending_escape_fish_xy, pending_escape_ref_xy
        nonlocal pending_escape_limit_px, pending_escape_distance_px, pending_escape_elapsed_s
        # Defer to the normal bite loop instead of running a second capture loop.
        # Its next frame checks the hook, dialogue, stop and popup before this callback.
        pending_escape = ready
        pending_escape_fish_xy = fish_xy if ready else None
        pending_escape_ref_xy = ref_xy if ready else None
        pending_escape_limit_px = limit_px if ready else None
        pending_escape_distance_px = distance_px if ready else None
        pending_escape_elapsed_s = elapsed_s if ready else None
        return False

    def _contact(frame: Frame, water: Frame, elapsed: float) -> bool:
        nonlocal ripple_seen, landing_ring, splash_seen, ring_visible
        nonlocal pending_escape, no_fish_streak, empty_streak, prev_nearest_dist
        center = anchored_bobber_xy or drop_xy
        if center is None:
            return False
        ring = action.detect_inland_bobber_ripple(frame, water, center)
        if not ring and drop_xy is not None and math.dist(center, drop_xy) > 45:
            # The estimated drop may veto a retraction even after locking a distant float.
            ring = action.detect_inland_bobber_ripple(frame, water, drop_xy)
        new_ring = ring and not ring_visible
        ring_visible = ring
        if ring and not splash_seen:
            splash_seen = True
            landing_ring = elapsed < RIPPLE_SPLASH_END_S
            if landing_ring and runtime is not None:
                runtime.log(f"记录浮漂首圈落水波纹（{elapsed:.1f}s），继续观察后续波纹。", detail=True)
        if resume_after_ripple and ripple_seen:
            if ring and elapsed < ESCAPE_STALE_CHECK_AFTER_S:
                return True
            ripple_seen = False
            if runtime is not None:
                runtime.log(f"波纹保护结束（{elapsed:.1f}s），重新检查浮漂附近鱼影。", detail=True)
        if not ring:
            landing_ring = False
        elif not landing_ring and (not resume_after_ripple or new_ring or elapsed < ESCAPE_STALE_CHECK_AFTER_S):
            ripple_seen = True
            pending_escape = False
            no_fish_streak = empty_streak = 0
            prev_nearest_dist = None
            if runtime is not None:
                if resume_after_ripple:
                    runtime.log(f"浮漂周围检测到水波纹（{elapsed:.1f}s），暂停游走检查，继续等咬钩。", detail=True)
                elif gold_target:
                    runtime.log(f"浮漂周围检测到水波纹（{elapsed:.1f}s），本竿不再按鱼影游走提前收竿，继续等咬钩。", detail=True)
                else:
                    runtime.log(
                        f"浮漂周围检测到水波纹（{elapsed:.1f}s），暂停常规游走收竿"
                        f"（{ESCAPE_POST_RIPPLE_CHECK_AFTER_S:.1f}s 后若无波纹且鱼影远离仍会复核），继续等咬钩。",
                        detail=True,
                    )
        return ripple_seen

    def _check_post_ripple_escape(frame: Frame, now_b: float, elapsed: float) -> bool:
        nonlocal recent_water, water_at, previous_water_view
        nonlocal post_ripple_away_streak, post_ripple_last_check_at, post_ripple_pending_escape
        if gold_target or elapsed < ESCAPE_POST_RIPPLE_CHECK_AFTER_S:
            return False
        ref_post = anchored_bobber_xy if anchored_bobber_xy is not None else drop_xy
        if ref_post is None:
            return False
        due_post = (
            post_ripple_pending_escape
            or post_ripple_last_check_at is None
            or (now_b - post_ripple_last_check_at) >= ESCAPE_POST_RIPPLE_CHECK_INTERVAL_S
        )
        if not due_post:
            if (
                post_ripple_away_streak > 0
                and recent_water is not None
                and (now_b - water_at) <= ESCAPE_POST_RIPPLE_CHECK_INTERVAL_S
            ):
                brief_ring = action.detect_inland_bobber_ripple(frame, recent_water, ref_post)
                if not brief_ring and drop_xy is not None and math.dist(ref_post, drop_xy) > 45:
                    brief_ring = action.detect_inland_bobber_ripple(frame, recent_water, drop_xy)
                if brief_ring:
                    post_ripple_away_streak = 0
                    post_ripple_pending_escape = False
            return False
        h, w = frame.shape[:2]
        view = frame[h // 6:7 * h // 8:3, w // 8:7 * w // 8:3]
        if previous_water_view is not None and np.array_equal(view, previous_water_view):
            return False
        previous_water_view = view.copy()
        confirming_post = post_ripple_pending_escape
        post_ripple_pending_escape = False
        post_ripple_last_check_at = now_b

        post_water_mask: Frame | None = None
        if segment_frame is not None:
            seg_p = segment_frame(frame)
            if seg_p is not None and seg_p.water_px >= 2000:
                post_water_mask = seg_p.water_mask
                recent_water, water_at = post_water_mask, now_b
            else:
                post_ripple_away_streak = 0
                return False
        if post_water_mask is not None:
            active_ring = action.detect_inland_bobber_ripple(frame, post_water_mask, ref_post)
            if not active_ring and drop_xy is not None and math.dist(ref_post, drop_xy) > 45:
                active_ring = action.detect_inland_bobber_ripple(frame, post_water_mask, drop_xy)
            if active_ring:
                post_ripple_away_streak = 0
                return False
        px0, py0 = ref_post
        if confirming_post and post_water_mask is not None and detect_weak_fish is not None:
            weak_cands = detect_weak_fish(frame, post_water_mask)
            post_detected: list[FishShadow] = []
            for fish in weak_cands:
                if fish.is_gold or fish.peak_contrast >= 100 * INLAND_AI_ESCAPE_CONF_FISH:
                    post_detected.append(fish)
                elif math.hypot(fish.cx - px0, fish.cy - py0) <= ESCAPE_POST_RIPPLE_RADIUS_PX:
                    post_ripple_away_streak = 0
                    return False
        else:
            post_detected = (
                detect_fish_with_water(frame, post_water_mask)
                if detect_fish_with_water is not None and post_water_mask is not None
                else detect_fish(frame)
            )
        if not post_detected:
            post_ripple_away_streak = 0
            return False
        post_nearest_fish = min(post_detected, key=lambda f: math.hypot(f.cx - px0, f.cy - py0))
        post_nearest = math.hypot(post_nearest_fish.cx - px0, post_nearest_fish.cy - py0)
        if post_nearest <= ESCAPE_POST_RIPPLE_RADIUS_PX:
            post_ripple_away_streak = 0
            return False
        post_ripple_away_streak += 1
        if confirming_post and post_ripple_away_streak > ESCAPE_POST_RIPPLE_MISS_STREAK:
            if runtime is not None:
                runtime.log(
                    f"游走提前收竿触发（波纹后长时远离, ref=({px0},{py0}), nearest={post_nearest:.0f}px, "
                    f"elapsed={elapsed:.1f}s, streak={post_ripple_away_streak}）。",
                    detail=True,
                )
            if on_detected_escape is not None:
                on_detected_escape(
                    (post_nearest_fish.cx, post_nearest_fish.cy),
                    (px0, py0),
                    ESCAPE_POST_RIPPLE_RADIUS_PX,
                    post_nearest,
                    elapsed,
                )
            return True
        post_ripple_pending_escape = post_ripple_away_streak >= ESCAPE_POST_RIPPLE_MISS_STREAK
        return False

    def _check(frame: Frame, now_b: float, bite_start: float) -> bool:
        nonlocal no_fish_streak, last_check_at, prev_nearest_dist, anchored_bobber_xy, pending_bobber_xy
        nonlocal ripple_seen, next_ripple_at, recent_water, water_at, remote_logged
        nonlocal previous_water_view, pending_escape, empty_streak
        nonlocal pending_escape_fish_xy, pending_escape_ref_xy
        nonlocal pending_escape_limit_px, pending_escape_distance_px, pending_escape_elapsed_s
        if drop_xy is None and segment_frame is None:
            return False
        elapsed = now_b - bite_start
        if ripple_seen and not resume_after_ripple:
            return _check_post_ripple_escape(frame, now_b, elapsed)
        # Sample before the first fish check, then reuse each fish check's segmentation.
        # Do not delay a scheduled escape check or skip its final frame.
        if elapsed < ESCAPE_CHECK_AFTER_S:
            due = segment_frame is not None and elapsed >= next_ripple_at
        else:
            due = pending_escape or last_check_at is None or now_b - last_check_at >= ESCAPE_CHECK_INTERVAL_S
        if not due:
            # Contact can be shorter than the AI sampling interval. Inspect each
            # bite frame with the last mask, never a cached image or extra inference.
            if recent_water is not None and now_b - water_at <= ESCAPE_CHECK_INTERVAL_S:
                _contact(frame, recent_water, elapsed)
            return False

        # Exclude the HUD and the clock. Compare the image itself, not capture timestamps.
        h, w = frame.shape[:2]
        view = frame[h // 6:7 * h // 8:3, w // 8:7 * w // 8:3]
        if previous_water_view is not None and np.array_equal(view, previous_water_view):
            return False
        previous_water_view = view.copy()
        confirming = pending_escape
        pending_escape = False
        if elapsed >= ESCAPE_CHECK_AFTER_S:
            last_check_at = now_b

        water_mask: Frame | None = None
        water_px = 0
        if segment_frame is not None:
            seg = segment_frame(frame)
            if seg is not None and seg.water_px >= 2000:
                water_mask = seg.water_mask
                water_px = int(seg.water_px)
                if anchored_bobber_xy is None:
                    cand = action.detect_inland_bobber(frame, water_mask)
                    max_bobber_offset = ESCAPE_FLICK_BOBBER_MAX_OFFSET_PX if flick else ESCAPE_CHECK_RADIUS_PX
                    if cand is not None and drop_xy is not None and math.dist(cand, drop_xy) > max_bobber_offset:
                        # A distant red object cannot prove the original fish left.
                        if not remote_logged and runtime is not None:
                            runtime.log(f"浮漂候选 {cand} 超出落点 {drop_xy} 保护范围，继续按原落点复核。", detail=True)
                            remote_logged = True
                        cand = None
                    if cand is not None:
                        near_drop = drop_xy is not None and math.hypot(cand[0] - drop_xy[0], cand[1] - drop_xy[1]) <= 90.0
                        confirmed_static = (
                            pending_bobber_xy is not None
                            and math.hypot(cand[0] - pending_bobber_xy[0], cand[1] - pending_bobber_xy[1]) <= 30.0
                        )
                        if confirmed_static:
                            if bite_probe is not None:
                                bite_probe.center = cand
                            anchored_bobber_xy = cand
                            if on_landing is not None and near_drop:
                                on_landing(frame, cand)
                            no_fish_streak = empty_streak = 0
                            confirming = False
                            prev_nearest_dist = None
                            if runtime is not None and drop_xy is not None and not near_drop:
                                runtime.log(
                                    f"实测浮标位置 ({cand[0]},{cand[1]}) 与瞄准落点 ({drop_xy[0]},{drop_xy[1]}) 偏差较大，已改用真实浮标监控脱钩。",
                                    detail=True,
                                )
                        else:
                            pending_bobber_xy = cand
                    else:
                        pending_bobber_xy = None

                recent_water, water_at = water_mask, now_b
                if _contact(frame, water_mask, elapsed):
                    return False

        if elapsed < ESCAPE_CHECK_AFTER_S:
            next_ripple_at = elapsed + (0.12 if landing_ring else 0.25)
        if segment_frame is not None and water_mask is None:
            _reset()
            return False
        if elapsed < ESCAPE_CHECK_AFTER_S:
            return False
        ref_xy = anchored_bobber_xy if anchored_bobber_xy is not None else drop_xy
        if ref_xy is None:
            return False
        dx0, dy0 = ref_xy
        video_annotations.publish_focus(video_annotations.Focus.FLOAT, (dx0, dy0))
        if confirming and water_mask is not None and detect_weak_fish is not None:
            # Replace (not repeat) this frame's normal model pass. Weak detections
            # may veto an escape locally, but must never supply distant evidence.
            candidates = detect_weak_fish(frame, water_mask)
            detected = []
            for fish in candidates:
                if fish.is_gold or fish.peak_contrast >= 100 * INLAND_AI_ESCAPE_CONF_FISH:
                    detected.append(fish)
                elif math.hypot(fish.cx - dx0, fish.cy - dy0) <= ESCAPE_STALE_RADIUS_PX:
                    if runtime is not None:
                        weak_entry = _escape_history(
                            elapsed,
                            nearest_fish=fish,
                            nearest_dist=math.hypot(fish.cx - dx0, fish.cy - dy0),
                            radius_px=ESCAPE_STALE_RADIUS_PX,
                            water_px=water_px,
                            empty=False,
                            approaching=False,
                        )
                        _record_escape_history(weak_entry)
                        runtime.log(
                            f"提前收竿复核：浮漂附近检测到较弱鱼影，否决收竿；{weak_entry}{_escape_context()}。",
                            detail=True,
                        )
                    no_fish_streak = empty_streak = 0
                    prev_nearest_dist = None
                    return False
        else:
            detected = (
                detect_fish_with_water(frame, water_mask)
                if detect_fish_with_water is not None and water_mask is not None
                else detect_fish(frame)
            )
        if not detected:
            no_fish_streak = 0
            prev_nearest_dist = None
            # Empty detection lacks positive proof of escape (sunset/night or bobber ripples can briefly hide
            # a biting fish); never retract early when water segmentation collapsed, and wait much longer otherwise.
            if segment_frame is not None and water_px < ESCAPE_MIN_WATER_PX_FOR_EMPTY:
                no_fish_streak = empty_streak = 0
                return False
            if elapsed < ESCAPE_EMPTY_CHECK_AFTER_S:
                return False
            empty_streak += 1
            empty_radius = ESCAPE_STALE_RADIUS_PX if elapsed >= ESCAPE_STALE_CHECK_AFTER_S and not gold_target else ESCAPE_CHECK_RADIUS_PX
            empty_entry = _escape_history(
                elapsed,
                nearest_fish=None,
                nearest_dist=None,
                radius_px=empty_radius,
                water_px=water_px,
                empty=True,
                approaching=False,
            )
            _record_escape_history(empty_entry)
            if confirming and empty_streak > ESCAPE_EMPTY_MISS_STREAK:
                if runtime is not None:
                    runtime.log(
                        f"提前收竿确认（连续未检出鱼影）：{empty_entry}{_escape_context()}。",
                        detail=True,
                    )
                # The confirmation frame had no fish, but an earlier positive
                # detection already scheduled this retraction.
                if (
                    on_detected_escape is not None
                    and pending_escape_fish_xy is not None
                    and pending_escape_ref_xy is not None
                    and pending_escape_limit_px is not None
                    and pending_escape_distance_px is not None
                    and pending_escape_elapsed_s is not None
                ):
                    on_detected_escape(
                        pending_escape_fish_xy,
                        pending_escape_ref_xy,
                        pending_escape_limit_px,
                        pending_escape_distance_px,
                        pending_escape_elapsed_s,
                    )
                return True
            empty_ready = empty_streak >= ESCAPE_EMPTY_MISS_STREAK
            if empty_ready and not confirming and runtime is not None:
                runtime.log(
                    f"提前收竿判定：连续未检出鱼影，准备下一帧确认；{empty_entry}{_escape_context()}。",
                    detail=True,
                )
            return _decision(empty_ready)

        empty_streak = 0
        nearest_fish = min(
            detected,
            key=lambda fish: math.hypot(fish.cx - dx0, fish.cy - dy0),
        )
        nearest_dist = math.hypot(nearest_fish.cx - dx0, nearest_fish.cy - dy0)
        if video_annotations.listening():
            video_annotations.publish_focus(
                video_annotations.Focus.FLOAT, (dx0, dy0), (nearest_fish.cx, nearest_fish.cy)
            )
        stale = elapsed >= ESCAPE_STALE_CHECK_AFTER_S and not gold_target
        eff_radius = ESCAPE_STALE_RADIUS_PX if stale else ESCAPE_CHECK_RADIUS_PX
        if nearest_dist <= eff_radius:
            no_fish_streak = 0
            entry = _escape_history(
                elapsed,
                nearest_fish=nearest_fish,
                nearest_dist=nearest_dist,
                radius_px=eff_radius,
                water_px=water_px,
                empty=False,
                approaching=False,
            )
            _record_escape_history(entry)
            if confirming and runtime is not None:
                runtime.log(
                    f"提前收竿复核：鱼影仍在范围内，继续等咬钩；{entry}{_escape_context()}。",
                    detail=True,
                )
            # Splash and contact can overlap without a clean gap. Require actual
            # proximity to the hook before promoting a continuous ring.
            if (landing_ring and water_mask is not None and nearest_dist <= ESCAPE_STALE_RADIUS_PX
                    and (not resume_after_ripple or elapsed < ESCAPE_STALE_CHECK_AFTER_S)):
                ripple_seen = True
                if runtime is not None:
                    runtime.log(f"连续波纹且浮漂附近已确认鱼影（{elapsed:.1f}s），继续等咬钩。", detail=True)
            prev_nearest_dist = nearest_dist
            return False

        # If a fish just outside the bobber radius is actively swimming closer, give it time to bite.
        approaching = (
            not stale
            and nearest_dist <= ESCAPE_APPROACHING_MAX_RADIUS_PX
            and prev_nearest_dist is not None
            and (prev_nearest_dist - nearest_dist) >= ESCAPE_APPROACHING_MIN_STEP_PX
        )
        if approaching:
            no_fish_streak = 0
            entry = _escape_history(
                elapsed,
                nearest_fish=nearest_fish,
                nearest_dist=nearest_dist,
                radius_px=eff_radius,
                water_px=water_px,
                empty=False,
                approaching=True,
            )
            _record_escape_history(entry)
            if confirming and runtime is not None:
                runtime.log(
                    f"提前收竿复核：鱼影正在靠近浮漂，继续等咬钩；{entry}{_escape_context()}。",
                    detail=True,
                )
            prev_nearest_dist = nearest_dist
            return False
        prev_nearest_dist = nearest_dist
        no_fish_streak += 1
        required = ESCAPE_MISS_STREAK + int(gold_target)
        entry = _escape_history(
            elapsed,
            nearest_fish=nearest_fish,
            nearest_dist=nearest_dist,
            radius_px=eff_radius,
            water_px=water_px,
            empty=False,
            approaching=False,
        )
        _record_escape_history(entry)
        if confirming and no_fish_streak > required:
            if runtime is not None:
                runtime.log(
                    f"提前收竿确认（鱼影已离开范围）：{entry}{_escape_context()}。",
                    detail=True,
                )
            if on_detected_escape is not None:
                on_detected_escape(
                    (nearest_fish.cx, nearest_fish.cy),
                    (dx0, dy0),
                    eff_radius,
                    nearest_dist,
                    elapsed,
                )
            return True
        ready = no_fish_streak >= required
        if ready and not confirming and runtime is not None:
            runtime.log(
                f"提前收竿判定：鱼影离开范围，准备下一帧确认；{entry}{_escape_context()}。",
                detail=True,
            )
        return _decision(
            ready,
            fish_xy=(nearest_fish.cx, nearest_fish.cy) if ready else None,
            ref_xy=(dx0, dy0) if ready else None,
            limit_px=eff_radius if ready else None,
            distance_px=nearest_dist if ready else None,
            elapsed_s=elapsed if ready else None,
        )

    return (_check, _reset)

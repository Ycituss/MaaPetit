from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Literal
from obsyc.agent import video_annotations
from obsyc.agent.adaptive_flick import bank_offset
from obsyc.agent.claim_assist import CollectionAssistVision, HudFootprintsClaimState
from obsyc.agent.coastal_samples import CoastalSampleCollector
from obsyc.agent.coastal_vision import (
    CoastalAdaptiveTracker,
    CoastalVision,
    FishShadow,
    RouteRecast,
    capture_view_scale,
)
from obsyc.agent.shared.dialogue import DialogueDetector
from obsyc.agent.daily.runtime import Runtime
from obsyc.agent.fishing_audio import KnockGate
from obsyc.agent.fishing_stats import FishingSessionTracker
from obsyc.agent.fishing_stop import FishingStopController
from obsyc.agent.fishing_vision import FishingVision
from obsyc.agent.stamina import FoodVision
from obsyc.agent.img_types import Frame
from obsyc.agent.inland_ai import InlandSegResult
from obsyc.agent.inland_fishing_vision import (
    SkipZone,
    filter_castable_inland_fishes,
    inland_cancel_cooldown_s,
    within_pond_cast_reach,
)
from obsyc.agent.navigation.controller import ForegroundInput
from obsyc.agent.navigation.inner_bank import InnerBankRoute
from obsyc.agent.navigation.inner_bank_fishing import paired_bank_scan, position_ring_cast
from obsyc.agent.navigation.line_contour import LineContour2DPlan
from obsyc.agent.network_recovery import NetworkReconnectGuard
from obsyc.agent.time_budget import timed
from obsyc.agent.passive_poll import poll_passive_frame
from .settings import (
    SHORE_APPROACH_CLOSE_FISH_PX,
    SHORE_RETURN_DONE_LINE_DIST_PX,
    WATER_BANK_RETURN_DONE_LINE_DIST_PX,
)
from .state import _SessionCounters, _ShoreApproachResult
from .shore import FishDetectorFn
from .patrol import _ContinuousLinePatrol


def _run_confirmed_school_session(
    runtime: Runtime,
    adapter: ForegroundInput,
    patrol: _ContinuousLinePatrol,
    *,
    initial_target: FishShadow,
    initial_frame: Frame,
    water_mask: Frame | None,
    approach_shore: bool,
    water_bank_side: int = 0,
    segment_frame: Callable[[Frame], InlandSegResult | None],
    plan_frame: Callable[[Frame], LineContour2DPlan],
    aim_scan_factory: Callable[[], FishDetectorFn] | None = None,
    plan_frame_with_seg: Callable[[Frame, InlandSegResult | None], LineContour2DPlan] | None = None,
    detect_fish: FishDetectorFn,
    detect_fish_with_water: Callable[[Frame, Frame | None], list[FishShadow]],
    detect_patrol_fish_with_water: Callable[[Frame, Frame | None], list[FishShadow]] | None = None,
    detect_weak_fish: Callable[[Frame, Frame], list[FishShadow]] | None = None,
    c_vision: CoastalVision,
    f_vision: FishingVision,
    detector: DialogueDetector,
    fd_vision: FoodVision,
    adaptive_tracker: CoastalAdaptiveTracker,
    stop_ctrl: FishingStopController,
    net_guard: NetworkReconnectGuard,
    tracker: FishingSessionTracker,
    harvest_counts: Counter[str],
    counters: _SessionCounters,
    skip_zones: list[SkipZone],
    target_quality: str,
    verify_fish_before_release: bool,
    predictive_lead: bool,
    motion_lead: bool = False,
    direct_first_move: bool = False,
    fast_bite: bool = False,
    bite_timeout: float,
    reel_timeout: float,
    auto_eat: bool,
    record_harvest: bool,
    screenshot_dir: Path | None = None,
    mask_screenshot_uid: bool = True,
    footprints_vision: CollectionAssistVision | None,
    footprints_state: HudFootprintsClaimState,
    sampler: CoastalSampleCollector | None = None,
    cast_strategy_key: str = "",
    knock_gate: KnockGate | None = None,
    independent_tracker: CoastalAdaptiveTracker | None = None,
    adaptive_predict: bool = False,
    initial_water_mask_ready: bool = False,
    make_locked_aim_detector: Callable[[Frame | None, Frame | None], FishDetectorFn] | None = None,
) -> tuple[Literal["continue", "stop", "stopped", "network_disconnected", "rod_equip_failed"], float]:
    """Approach shoreline air-wall, chain catches in the same pond, then resume patrol when the route permits."""
    from .. import inland_lake_fishing as action

    retrying_range = counters.range_retry is not None
    counters.range_retry = None
    cur_target, cur_frame = initial_target, initial_frame
    cur_water: Frame | None = water_mask if initial_water_mask_ready else None
    cur_water_frame: Frame | None = initial_frame if (initial_water_mask_ready and water_mask is not None) else None
    approach_res: _ShoreApproachResult | None = None
    next_skip_until = 0.0
    bank_side = int(water_bank_side)
    return_done_dist = WATER_BANK_RETURN_DONE_LINE_DIST_PX if bank_side != 0 else SHORE_RETURN_DONE_LINE_DIST_PX

    bank_aware = cast_strategy_key == "adaptive_flick"
    direct_cast = cast_strategy_key == "predictive_flick"
    if (approach_shore and bank_aware and initial_target.dist_to_player <= SHORE_APPROACH_CLOSE_FISH_PX
            and bank_offset(water_mask, initial_target.cx, initial_target.cy) is not None
            and action.is_ready_to_cast_inland(initial_target, water_mask=water_mask, bank_aware=True)):
        # Stepping right up to this fish can hide it behind the player mask.
        runtime.log("近岸鱼影已在短抛范围，保留当前站位。", detail=True)
        approach_shore = False
    if approach_shore or bank_side != 0:
        with timed("approach"):
            if bank_side != 0:
                approach_res = action._approach_water_bank_side(
                    runtime,
                    adapter,
                    cur_target,
                    cur_frame,
                    water_side=bank_side,
                    detect_fish=detect_fish,
                    target_quality=target_quality,
                    skip_zones=skip_zones,
                    water_mask=water_mask,
                    bank_aware=bank_aware,
                    segment_frame=segment_frame,
                    detect_fish_with_water=detect_patrol_fish_with_water,
                )
            else:
                approach_res = action._approach_shore_airwall(
                    runtime,
                    adapter,
                    cur_target,
                    cur_frame,
                    detect_fish=detect_fish,
                    plan_line_fn=plan_frame,
                    target_quality=target_quality,
                    skip_zones=skip_zones,
                    water_mask=water_mask,
                    bank_aware=bank_aware,
                    segment_frame=segment_frame,
                    detect_fish_with_water=detect_patrol_fish_with_water,
                    plan_line_with_seg=plan_frame_with_seg,
                )
        if runtime.stopped:
            counters.stop_reason = "手动停止"
            return ("stopped", next_skip_until)
        post_water = approach_res.water_mask
        land_barrier_abort = (
            approach_res.target is not None
            and action.is_fish_separated_by_land_barrier(
                approach_res.target, post_water, bank_aware=bank_aware,
            )
        )
        if approach_res.target is None or land_barrier_abort:
            abort_ttl = 10.0 if land_barrier_abort else 8.0
            skip_x = (
                float(approach_res.target.cx)
                if approach_res.target is not None
                else float(initial_target.cx) + approach_res.cum_dx
            )
            skip_y = (
                float(approach_res.target.cy)
                if approach_res.target is not None
                else float(initial_target.cy) + approach_res.cum_dy
            )
            skip_zones.append((skip_x, skip_y, action.task_time.monotonic() + abort_ttl))
            with timed("approach"):
                action._return_to_white_line(
                    runtime,
                    adapter,
                    approach_res,
                    plan_line_fn=plan_frame,
                    skip_zones=skip_zones,
                    initial_frame=approach_res.frame,
                    done_line_dist_px=return_done_dist,
                )
            return ("continue", action.task_time.monotonic() + 1.2)
        cur_target, cur_frame = approach_res.target, approach_res.frame
        cur_water = post_water
        cur_water_frame = approach_res.frame if post_water is not None else None

    chained = 0
    cancel_switches = 0
    last_standing_frame: Frame | None = None
    last_standing_seg: InlandSegResult | None = None
    strict_water_scan = detect_patrol_fish_with_water or detect_fish_with_water
    at_shore_now = approach_res is not None and approach_res.hit_airwall
    ring: InnerBankRoute | None = patrol.inner_bank if hasattr(patrol, "inner_bank") else None
    while chained < action.MAX_CHAINED_SCHOOL_CATCHES:
        wrap_aim_scan = None
        if ring is not None:
            approached = position_ring_cast(
                runtime, lambda keys, duration: patrol.walk_bank(adapter, keys, duration),
                cur_target, cur_frame, ring=ring, segment=segment_frame,
                water=water_mask if cur_frame is initial_frame else None,
                detect=strict_water_scan, target_quality=target_quality,
                skip_zones=skip_zones, expired=lambda: stop_ctrl.timed_stop() is not None,
                ground_shift=action._measure_ground_shift_px,
                swim=ring.swim if predictive_lead and cur_frame is initial_frame else None,
            )
            if approached is None or (
                direct_cast and not within_pond_cast_reach(approached[0], capture_view_scale(runtime))
            ):
                if runtime.stopped:
                    return ("stopped", next_skip_until)
                if stop_ctrl.timed_stop() is not None:
                    return ("stop", next_skip_until)
                ring.advance_once = True
                runtime.log("当前站位无法抛竿，沿内岸调整后复查鱼影。", detail=True)
                return ("continue", next_skip_until)
            cur_target, cur_frame, cur_water = approached
            cur_water_frame = cur_frame if cur_water is not None else None
            pair = ring.sightings.pair
            partner = pair[1] if pair is not None and pair[0] is cur_target else None
            wrap_aim_scan = paired_bank_scan(cur_frame, cur_target, partner)
        last_standing_frame = None
        last_standing_seg = None
        outcome = action._fish_confirmed_target(
            runtime,
            adapter,
            c_vision,
            f_vision,
            detector,
            fd_vision,
            adaptive_tracker,
            stop_ctrl,
            net_guard,
            tracker,
            harvest_counts,
            counters,
            skip_zones,
            target=cur_target,
            target_frame=cur_frame,
            motion_lead=motion_lead,
            aim_scan_factory=aim_scan_factory,
            make_locked_aim_detector=make_locked_aim_detector,
            wrap_aim_scan=wrap_aim_scan,
            detect_fish=detect_fish,
            segment_frame=segment_frame,
            detect_fish_with_water=detect_fish_with_water,
            detect_fish_strict_with_water=detect_patrol_fish_with_water,
            detect_weak_fish=detect_weak_fish,
            target_quality=target_quality,
            verify_fish_before_release=verify_fish_before_release,
            predictive_lead=predictive_lead,
            direct_first_move=direct_first_move,
            fast_bite=fast_bite,
            bite_timeout=bite_timeout,
            reel_timeout=reel_timeout,
            auto_eat=auto_eat,
            record_harvest=record_harvest,
            screenshot_dir=screenshot_dir,
            mask_screenshot_uid=mask_screenshot_uid,
            footprints_vision=footprints_vision,
            footprints_state=footprints_state,
            sampler=sampler,
            cast_strategy_key=cast_strategy_key,
            independent_tracker=independent_tracker,
            adaptive_predict=adaptive_predict,
            recast_used=retrying_range,
            chained_cast=chained > 0,
            target_water_mask=cur_water,
            target_water_frame=cur_water_frame,
            knock_gate=knock_gate,
            at_shore=at_shore_now,
            bank_aware=bank_aware,
        )
        retrying_range = False
        if outcome.status == "retry_route":
            patrol.restore_pitch_quick(runtime, adapter)
            # Use the fish's original route coordinates, not its position at the water's edge.
            if approach_res is not None:
                with timed("approach"):
                    action._return_to_white_line(
                        runtime,
                        adapter,
                        approach_res,
                        plan_line_fn=plan_frame,
                        skip_zones=skip_zones,
                        done_line_dist_px=return_done_dist,
                    )
            if not runtime.stopped and stop_ctrl.timed_stop() is None:
                origin = initial_target if not chained and not cancel_switches else cur_target
                counters.range_retry = RouteRecast(origin, patrol.walk_seconds, action.task_time.monotonic())
                runtime.log("鱼塘抛竿越界，继续沿岸巡逻，靠近原鱼影后再试。", detail=True)
            return ("continue", next_skip_until)
        if outcome.status == "stopped":
            return ("stopped", next_skip_until)
        if outcome.status == "network_failed":
            return ("network_disconnected", next_skip_until)
        if outcome.status == "stop":
            return ("stop", next_skip_until)
        if outcome.status == "network_recovered":
            if not action.ensure_fishing_rod_equipped(runtime, adapter, f_vision):
                return ("rod_equip_failed", next_skip_until)
            skip_zones.clear()
            patrol.restore_pitch_quick(runtime, adapter)
            break
        if outcome.status == "cancelled":
            patrol.restore_pitch_quick(runtime, adapter)
            if cancel_switches < 1 and stop_ctrl.check(counters.catches) is None and stop_ctrl.timed_stop() is None:
                alt_cap = runtime.capture()
                if alt_cap is not None:
                    # Aim was cancelled and LMB is released; check the top-right corner
                    # before starting the next confirmation frame.
                    poll_passive_frame(runtime, alt_cap)
                    alt_seg = segment_frame(alt_cap)
                    alt_water = (
                        alt_seg.water_mask
                        if (alt_seg is not None and alt_seg.water_px >= 2000)
                        else None
                    )
                    alt_ready = [
                        f
                        for f in filter_castable_inland_fishes(
                            strict_water_scan(alt_cap, alt_water),
                            target_quality=target_quality,
                            skip_zones=skip_zones,
                            now=action.task_time.monotonic(),
                            direct_cast=direct_cast,
                            water_mask=alt_water,
                            bank_aware=bank_aware,
                        )
                        if action.is_ready_to_cast_inland(
                            f,
                            water_mask=alt_water,
                            at_shore=at_shore_now,
                            bank_aware=bank_aware,
                            direct_cast=direct_cast,
                            view_scale=capture_view_scale(runtime),
                        )
                    ]
                    if alt_ready:
                        video_annotations.publish_fish(alt_ready, alt_ready[0])
                        with timed("confirm"):
                            alt_confirmed = action._confirm_inland_fish(
                                runtime,
                                alt_ready[0],
                                detect_fish,
                                target_quality=target_quality,
                                skip_zones=skip_zones,
                                sightings=ring.sightings if ring is not None else None,
                                require_reach=direct_cast,
                                direct_cast=direct_cast,
                                segment_frame=segment_frame,
                                detect_fish_with_water=detect_fish_with_water,
                                bank_aware=bank_aware,
                            )
                        if alt_confirmed is not None:
                            cancel_switches += 1
                            cur_target, cur_frame = alt_confirmed
                            cur_water = alt_water
                            cur_water_frame = alt_cap if alt_water is not None else None
                            continue
                    last_standing_frame = alt_cap
                    last_standing_seg = (
                        alt_seg
                        if (alt_seg is not None and (bank_side != 0 or alt_seg.white_line_px >= 600))
                        else None
                    )
            next_skip_until = action.task_time.monotonic() + inland_cancel_cooldown_s(outcome.cancel_reason)
            break
        if outcome.status == "miss":
            next_skip_until = action.task_time.monotonic() + 1.0
            patrol.restore_pitch_quick(runtime, adapter)
            break

        chained += 1
        patrol.restore_pitch_quick(runtime, adapter)
        if stop_ctrl.check(counters.catches) is not None or stop_ctrl.timed_stop() is not None:
            break
        if ring is not None:
            break
        if chained >= action.MAX_CHAINED_SCHOOL_CATCHES:
            break
        after_cap = runtime.capture()
        if after_cap is None:
            break
        poll_passive_frame(runtime, after_cap)
        chain_frame_at = action.task_time.monotonic()
        after_seg = segment_frame(after_cap)
        after_water = after_seg.water_mask if (after_seg is not None and after_seg.water_px >= 2000) else None
        after_fishes = strict_water_scan(after_cap, after_water)
        if adaptive_tracker is not None and adaptive_tracker.pond_patrol is not None:
            adaptive_tracker.pond_patrol.observe(after_cap, after_fishes, chain_frame_at)
        after_castable = filter_castable_inland_fishes(
            after_fishes,
            target_quality=target_quality,
            skip_zones=skip_zones,
            now=action.task_time.monotonic(),
            direct_cast=direct_cast,
            water_mask=after_water,
            bank_aware=bank_aware,
        )
        view_scale = capture_view_scale(runtime)
        if direct_cast:
            nearby_ready = [
                f
                for f in after_castable
                if action.is_ready_to_cast_inland(
                    f,
                    water_mask=after_water,
                    at_shore=at_shore_now,
                    bank_aware=bank_aware,
                    direct_cast=True,
                    view_scale=view_scale,
                )
            ]
            if not nearby_ready and any(
                action.is_ready_to_cast_inland(f, water_mask=after_water, at_shore=at_shore_now, bank_aware=bank_aware)
                for f in after_castable
            ):
                runtime.log("鱼影在当前站位的稳妥抛距外，沿岸靠近后再判断。", detail=True)
        else:
            nearby_ready = [
                f
                for f in after_castable
                if action.is_ready_to_cast_inland(f, water_mask=after_water, at_shore=at_shore_now, bank_aware=bank_aware)
            ]
        if not nearby_ready:
            last_standing_frame = after_cap
            last_standing_seg = (
                after_seg
                if (after_seg is not None and (bank_side != 0 or after_seg.white_line_px >= 600))
                else None
            )
            break
        video_annotations.publish_fish(nearby_ready, nearby_ready[0])
        with timed("confirm"):
            next_confirmed = action._confirm_inland_fish(
                runtime,
                nearby_ready[0],
                detect_fish,
                target_quality=target_quality,
                skip_zones=skip_zones,
                chain_frame_at=chain_frame_at,
                require_reach=direct_cast,
                direct_cast=direct_cast,
                segment_frame=segment_frame,
                detect_fish_with_water=detect_fish_with_water,
                bank_aware=bank_aware,
            )
        if next_confirmed is None:
            last_standing_frame = after_cap
            last_standing_seg = (
                after_seg
                if (after_seg is not None and (bank_side != 0 or after_seg.white_line_px >= 600))
                else None
            )
            break
        cur_target, cur_frame = next_confirmed
        cur_water = after_water
        cur_water_frame = after_cap if after_water is not None else None

    if approach_res is not None:
        with timed("approach"):
            if (
                patrol.legacy_white_line
                or bank_side != 0
                or outcome.status == "network_recovered"
                or stop_ctrl.check(counters.catches) is not None
                or stop_ctrl.timed_stop() is not None
            ):
                action._return_to_white_line(
                    runtime,
                    adapter,
                    approach_res,
                    plan_line_fn=plan_frame,
                    skip_zones=skip_zones,
                    initial_frame=last_standing_frame,
                    initial_seg=last_standing_seg,
                    plan_line_with_seg=plan_frame_with_seg,
                    allow_cv_fallback=(bank_side == 0),
                    done_line_dist_px=return_done_dist,
                )
            else:
                patrol.resume_from_shore(
                    runtime, adapter, approach_res, plan_frame, skip_zones,
                    initial_frame=last_standing_frame,
                    initial_seg=last_standing_seg,
                    plan_line_with_seg=plan_frame_with_seg,
                )
    return ("continue", next_skip_until)

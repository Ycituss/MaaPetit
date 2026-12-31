from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from obsyc.agent.adaptive_flick import raw_size, scene_sample
from obsyc.agent.claim_assist import CollectionAssistVision, HudFootprintsClaimState
from obsyc.agent.coastal_samples import CoastalSampleCollector, submit_aim_samples
from obsyc.agent.coastal_vision import (
    AimResult,
    CoastalAdaptiveTracker,
    CoastalVision,
    FishShadow,
    detect_runtime_reticle,
    resolve_inland_cast_strategy,
)
from obsyc.agent.shared.dialogue import DialogueDetector
from obsyc.agent.daily.runtime import Runtime
from obsyc.agent.fishing_audio import KnockGate
from obsyc.agent.fishing_shared import (
    CastCaught,
    CastDurationReached,
    CastEscaped,
    CastMiss,
    CastNetworkFailed,
    CastNetworkRecovered,
    CastReelOutcome,
    CastStamina,
    CastStopped,
    FallbackEatBlocked,
    FallbackEatStopped,
    FallbackEatUnconfirmed,
    try_fallback_eat,
)
from obsyc.agent.fishing_bite import BiteProbe
from obsyc.agent.fishing_stats import FishingSessionTracker
from obsyc.agent.fishing_stop import FishingStopController
from obsyc.agent.fishing_vision import FishingVision
from obsyc.agent.stamina import FoodVision
from obsyc.agent.img_types import Frame
from obsyc.agent.inland_ai import InlandSegResult
from obsyc.agent.inland_fishing_vision import (
    SKIP_ZONE_OUT_OF_RANGE_TTL_S,
    SKIP_ZONE_TTL_S,
    SkipZone,
    filter_castable_inland_fishes,
    infer_cancel_hint,
)
from obsyc.agent.navigation.controller import ForegroundInput
from obsyc.agent.network_recovery import NetworkReconnectGuard
from obsyc.agent.time_budget import timed
from obsyc.agent.passive_poll import poll_passive_frame
from .settings import (
    RECAST_SEARCH_RADIUS_PX,
    RECAST_SAME_SPOT_MIN_DIST_PX,
    _INLAND_MODE_CONFIG,
    _INLAND_CAST_REEL_POLICY,
)
from .state import _AIM_WINDOW_DEFAULT_S, _SessionCounters, _FishAttemptOutcome
from .shore import FishDetectorFn
from .patrol import _timed_stop_label


def _claim_after_catch(
    runtime: Runtime,
    adapter: ForegroundInput,
    stats_tracker: FishingSessionTracker,
    footprints_vision: CollectionAssistVision | None,
    footprints_state: HudFootprintsClaimState,
    stop_ctrl: FishingStopController,
    catches: int,
) -> None:
    from .. import inland_lake_fishing as action

    def should_stop() -> bool:
        return runtime.stopped or stop_ctrl.check(catches) is not None or stop_ctrl.timed_stop() is not None

    if footprints_vision is None or not footprints_vision.ready or should_stop():
        return
    acct: object = getattr(stats_tracker, "account_key", None)
    fp_account = acct if (isinstance(acct, str) and acct and acct != "default") else None
    if (getattr(footprints_state, "is_scheduled_mode", False)
            or getattr(footprints_state, "is_periodic_mode", False)):
        if not action.is_scheduled_footprints_claim_due(
            footprints_state, now_fn=action.task_time.monotonic, account_key=fp_account
        ):
            return
    elif action.task_time.monotonic() < footprints_state.cooldown_until:
        return
    cap = runtime.capture()
    if cap is None or should_stop():
        return
    if poll_passive_frame(runtime, cap):
        # Accepting a visit invalidates the pre-click gift badge.
        cap = None if should_stop() else runtime.capture()
    if cap is not None and not should_stop():
        action.maybe_claim_hud_footprints(
            runtime,
            cap,
            footprints_vision,
            footprints_state,
            adapter=adapter,
            now_fn=action.task_time.monotonic,
            account_key=fp_account,
        )


def _fish_confirmed_target(
    runtime: Runtime,
    adapter: ForegroundInput,
    coastal_vision: CoastalVision,
    fishing_vision: FishingVision,
    detector: DialogueDetector,
    food_vision: FoodVision,
    adaptive_tracker: CoastalAdaptiveTracker,
    stop_ctrl: FishingStopController,
    network_guard: NetworkReconnectGuard,
    stats_tracker: FishingSessionTracker,
    harvest_counts: Counter[str],
    counters: _SessionCounters,
    skip_zones: list[SkipZone],
    *,
    target: FishShadow,
    target_frame: Frame,
    aim_scan_factory: Callable[[], FishDetectorFn] | None = None,
    make_locked_aim_detector: Callable[[Frame | None, Frame | None], FishDetectorFn] | None = None,
    wrap_aim_scan: Callable[[FishDetectorFn], FishDetectorFn] | None = None,
    detect_fish: FishDetectorFn,
    segment_frame: Callable[[Frame], InlandSegResult | None] | None = None,
    detect_fish_with_water: Callable[[Frame, Frame | None], list[FishShadow]] | None = None,
    detect_fish_strict_with_water: Callable[[Frame, Frame | None], list[FishShadow]] | None = None,
    detect_weak_fish: Callable[[Frame, Frame], list[FishShadow]] | None = None,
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
    radiant_route: str | None = None,
    footprints_vision: CollectionAssistVision | None,
    footprints_state: HudFootprintsClaimState,
    sampler: CoastalSampleCollector | None = None,
    cast_strategy_key: str = "",
    independent_tracker: CoastalAdaptiveTracker | None = None,
    recast_used: bool = False,
    chained_cast: bool = False,
    target_water_mask: Frame | None = None,
    target_water_frame: Frame | None = None,
    knock_gate: KnockGate | None = None,
    adaptive_predict: bool = False,
    at_shore: bool = False,
    bank_aware: bool = False,
) -> _FishAttemptOutcome:
    """Run strict reticle aim -> cast -> bite wait -> reel -> settle for one confirmed inland fish."""
    from .. import inland_lake_fishing as action

    exhausted_recoveries = 0
    cur_target = target
    cur_frame = target_frame
    cur_water = target_water_mask
    cur_water_frame = target_water_frame if target_water_frame is not None else (
        target_frame if target_water_mask is not None else None
    )

    def _timed_stop_pending() -> bool:
        return stop_ctrl.timed_stop() is not None

    def _retry_candidates(
        img: Frame,
        *,
        exclude_near: tuple[float, float] | None = None,
    ) -> list[FishShadow]:
        water_mask: Frame | None = None
        if segment_frame is not None:
            seg = segment_frame(img)
            water_mask = (
                seg.water_mask
                if seg is not None and seg.water_px >= 2000
                else None
            )
        if detect_fish_strict_with_water is not None and water_mask is not None:
            fishes = detect_fish_strict_with_water(img, water_mask)
        elif detect_fish_with_water is not None and water_mask is not None:
            fishes = detect_fish_with_water(img, water_mask)
        else:
            fishes = detect_fish(img)
        ready = filter_castable_inland_fishes(
            fishes,
            target_quality=target_quality,
            skip_zones=skip_zones,
            now=action.task_time.monotonic(),
            water_mask=water_mask,
            bank_aware=cast_strategy_key == "adaptive_flick",
        )
        ready = [
            f
            for f in ready
            if action.is_ready_to_cast_inland(f, water_mask=water_mask, at_shore=at_shore, bank_aware=bank_aware)
        ]
        if exclude_near is not None:
            ex, ey = exclude_near
            ready = [f for f in ready if math.hypot(f.cx - ex, f.cy - ey) >= RECAST_SAME_SPOT_MIN_DIST_PX]
        return ready

    gold_tag = "金边高品质" if cur_target.is_gold else ""
    runtime.log(
        f"沿线发现并确认{gold_tag}鱼影（位置 {int(cur_target.cx)},{int(cur_target.cy)}，距 {int(cur_target.dist_to_player)}px），开始闭环瞄准抛竿。",
        detail=True,
    )

    def _note_detected_escape(
        fish_xy: tuple[float, float],
        ref_xy: tuple[int, int],
        limit_px: float,
        distance_px: float,
        elapsed_s: float,
    ) -> None:
        if independent_tracker is None:
            return
        # This callback is invoked only after a positive fish detection outside
        # the landing radius, so it is a valid speed-threshold failure sample.
        change = independent_tracker.confirm_cast_miss(confirmed_detected=True)
        if change is not None and change[2]:
            runtime.log(
                "移动抛竿速度档自学习：确认已检测到的鱼影离开落点范围，"
                f"直接档 {change[0]:.0f}→{independent_tracker.moving_speed_range.direct_max_speed_px_s:.0f}px/s，"
                f"预判档 {change[1]:.0f}→{independent_tracker.moving_speed_range.predict_max_speed_px_s:.0f}px/s。",
                detail=True,
            )

    while True:
        if _timed_stop_pending():
            counters.stop_reason = _timed_stop_label(stop_ctrl)
            return _FishAttemptOutcome("stop")

        aim_engine = resolve_inland_cast_strategy(cast_strategy_key).aim_engine
        if direct_first_move and aim_engine != "independent" and cast_strategy_key != "adaptive_flick":
            adaptive_tracker.begin_flick(runtime, "pond", pond_motion=cast_strategy_key == "predictive_flick")
        ocean_side, cancel_dir = infer_cancel_hint(cur_target)
        aim_start = action.task_time.monotonic()
        window_timeout = counters.flick_window.timeout(cur_target)
        if window_timeout < _AIM_WINDOW_DEFAULT_S - 0.05:
            runtime.log(
                f"近期连续快速命中，本竿瞄准时限缩短为 {window_timeout:.1f}s。",
                detail=True,
            )
        with timed("aim"):
            aim_fish_detector = detect_fish
            if aim_engine != "independent":
                if aim_scan_factory is not None:
                    aim_fish_detector = aim_scan_factory()
                elif make_locked_aim_detector is not None:
                    aim_fish_detector = make_locked_aim_detector(cur_water_frame, cur_water)
            if wrap_aim_scan is not None:
                aim_fish_detector = wrap_aim_scan(aim_fish_detector)
            if aim_engine == "independent":
                from obsyc.agent.cast_aim_entry import aim_and_cast_reticle_v2

                aim_res: AimResult = aim_and_cast_reticle_v2(
                    runtime,
                    adapter,
                    coastal_vision,
                    fishing_vision,
                    mode="strict",
                    timeout_s=window_timeout,
                    initial_target=cur_target,
                    ocean_side=ocean_side,
                    cancel_direction=cancel_dir,
                    target_quality=target_quality,
                    fish_detector=aim_fish_detector,
                    abort_check=lambda _frame, _ret: stop_ctrl.timed_stop(),
                    verify_fish_before_release=verify_fish_before_release,
                    predictive_lead=predictive_lead,
                    direct_first_move=direct_first_move,
                    unhide_upward_on_miss=True,
                    calibration_mode="pond",
                    session_tracker=independent_tracker,
                    adaptive_predict=adaptive_predict,
                )
            else:
                aim_res = action.aim_and_cast_reticle(
                    runtime,
                    adapter,
                    coastal_vision,
                    fishing_vision,
                    mode="strict",
                    timeout_s=window_timeout,
                    initial_target=cur_target,
                    ocean_side=ocean_side,
                    cancel_direction=cancel_dir,
                    target_quality=target_quality,
                    fish_detector=aim_fish_detector,
                    tracker=adaptive_tracker,
                    abort_check=lambda _frame, _ret: stop_ctrl.timed_stop(),
                    verify_fish_before_release=verify_fish_before_release,
                    predictive_lead=predictive_lead,
                    motion_lead=motion_lead,
                    adaptive_mode="pond" if cast_strategy_key == "adaptive_flick" else None,
                    direct_first_move=direct_first_move,
                    unhide_upward_on_miss=True,
                    confirm_unseen_hit=(
                        direct_first_move and chained_cast and cast_strategy_key != "adaptive_flick"
                    ),
                    initial_frame=cur_frame,
                    food_vision=food_vision,
                )
        # The independent engine has the same dynamic timeout contract as the
        # legacy path; both contribute observations to the shared window.
        window_note = counters.flick_window.observe(cur_target, aim_res, action.task_time.monotonic() - aim_start)
        if window_note == "moving":
            runtime.log(
                "目标在瞄准期间明显移动，清空快速命中记录并恢复默认瞄准时限。",
                detail=True,
            )
        elif window_note == "cleared":
            runtime.log(
                f"本次瞄准未正常命中（{aim_res.status}/{aim_res.cancel_reason or '无取消原因'}），清空快速命中记录。",
                detail=True,
            )
        if direct_first_move and aim_engine != "independent" and cast_strategy_key != "adaptive_flick":
            adaptive_tracker.finish_flick(runtime, aim_res)
        if aim_res.status == "stopped" or runtime.stopped:
            counters.stop_reason = "手动停止"
            return _FishAttemptOutcome("stopped")
        if aim_res.status == "cancelled" and aim_res.cancel_reason in ("duration_reached", "no_catch_reached"):
            counters.stop_reason = _timed_stop_label(stop_ctrl)
            return _FishAttemptOutcome("stop")
        if aim_res.status == "cancelled":
            counters.aim_cancels += 1
            reason = aim_res.cancel_reason or "timeout"
            counters.cancel_reasons[reason] += 1
            if sampler is not None:
                submit_aim_samples(
                    sampler,
                    aim_res,
                    pre_aim_frame=cur_frame,
                    target=cur_target,
                    extra_meta={"cast_strategy": cast_strategy_key or None},
                    miss_event="inland_reticle_miss",
                )
            if reason == "out_of_range" and not recast_used:
                # Defer the skip zone: the same fish must remain detectable on the route.
                return _FishAttemptOutcome("retry_route", cancel_reason=reason)
            runtime.log(
                f"鱼塘鱼影瞄准未锁定实线（{reason}），已跳过该位置并继续巡逻。",
                detail=True,
            )
            skip_ttl = SKIP_ZONE_OUT_OF_RANGE_TTL_S if reason == "out_of_range" else SKIP_ZONE_TTL_S
            skip_zones.append((cur_target.cx, cur_target.cy, action.task_time.monotonic() + skip_ttl))
            return _FishAttemptOutcome("cancelled", cancel_reason=reason)

        bite_probe = BiteProbe(fast_bite, aim_res.drop_xy, session=counters.bite_stats)
        loop_outcome: CastReelOutcome
        if aim_res.status == "stamina":
            loop_outcome = CastStamina(frame=aim_res.frame)
        else:
            on_landing = None
            profile = adaptive_tracker.adaptive_profile if cast_strategy_key == "adaptive_flick" else None
            if (profile is not None and aim_res.status == "hit_cast" and aim_res.drop_xy is not None
                    and aim_res.aim_frame is not None and profile.size == raw_size(runtime)):
                drop = aim_res.drop_xy
                before = scene_sample(aim_res.aim_frame)

                def on_landing(frame: Frame, bobber: tuple[int, int]) -> None:
                    if profile is not None and profile.size == raw_size(runtime):
                        profile.record_landing(before, frame, drop, bobber)

            if knock_gate is not None:
                knock_gate.arm(aim_res.released_at)
            check_escape, reset_escape = action._make_inland_escape_checker(
                detect_fish,
                aim_res.drop_xy,
                bite_probe=bite_probe,
                segment_frame=segment_frame,
                detect_fish_with_water=detect_fish_with_water,
                detect_weak_fish=detect_weak_fish,
                runtime=runtime,
                flick=direct_first_move,
                gold_target=(
                    cur_target.is_gold
                    or bool(aim_res.target_is_gold)
                    or target_quality == "gold_only"
                ),
                resume_after_ripple=cast_strategy_key == "predictive_flick",
                on_landing=on_landing,
                on_detected_escape=_note_detected_escape,
            )
            loop_outcome = action.finish_cast_and_reel(
                runtime,
                adapter,
                fishing_vision,
                detector,
                food_vision,
                policy=_INLAND_CAST_REEL_POLICY,
                bite_probe=bite_probe,
                bite_timeout=bite_timeout,
                reel_timeout=reel_timeout,
                record_harvest=record_harvest,
                cast_idx=counters.casts + 1,
                detect_radiant=True,
                screenshot_dir=screenshot_dir,
                mask_screenshot_uid=mask_screenshot_uid,
                # The six-pond route cannot guarantee a closed phone on a fresh capture.
                mask_phone_uid=radiant_route == "six_ponds",
                detect_reticle=(
                    (lambda img: detect_runtime_reticle(coastal_vision, runtime, img))
                    if coastal_vision.reticle_ready
                    else None
                ),
                duration_expired_fn=_timed_stop_pending,
                network_guard=network_guard,
                check_escape=check_escape,
                reset_escape=reset_escape,
                # A broken line also restores the idle HUD; require a toast or dialogue.
                require_catch_evidence=True,
                knock_gate=knock_gate,
            )
            if (
                isinstance(loop_outcome, CastCaught)
                and loop_outcome.is_radiant
                and not loop_outcome.stopped
                and not runtime.stopped
            ):
                action.emit_radiant_catch(
                    mode="inland_lake",
                    route=radiant_route,
                    fish_name=loop_outcome.name,
                    cast_index=counters.casts + 1,
                )

        if isinstance(loop_outcome, CastStopped) or (runtime.stopped and not isinstance(loop_outcome, CastCaught)):
            counters.stop_reason = "手动停止"
            return _FishAttemptOutcome("stopped")
        if isinstance(loop_outcome, CastNetworkFailed):
            counters.stop_reason = loop_outcome.message
            return _FishAttemptOutcome("network_failed")
        if isinstance(loop_outcome, CastNetworkRecovered):
            return _FishAttemptOutcome("network_recovered")
        if isinstance(loop_outcome, CastDurationReached):
            counters.stop_reason = _timed_stop_label(stop_ctrl)
            return _FishAttemptOutcome("stop")

        if isinstance(loop_outcome, CastStamina):
            eat_res = try_fallback_eat(
                runtime,
                food_vision,
                loop_outcome.frame if loop_outcome.frame is not None else cur_frame,
                auto_eat=auto_eat,
                exhausted_recoveries=exhausted_recoveries,
                reason="抛竿时检测到角色没有力气",
                mode=_INLAND_MODE_CONFIG,
                cast_strategy_key=cast_strategy_key,
                eat_metrics=counters.eat_metrics,
                fishing_vision=fishing_vision,
                adapter=adapter,
                dialogue_detector=detector,
            )
            exhausted_recoveries = eat_res.next_recoveries
            if isinstance(eat_res, FallbackEatStopped) or runtime.stopped:
                counters.stop_reason = "手动停止"
                return _FishAttemptOutcome("stopped")
            if isinstance(eat_res, (FallbackEatBlocked, FallbackEatUnconfirmed)):
                counters.stop_reason = eat_res.stop_reason
                return _FishAttemptOutcome("stop")
            counters.eats += eat_res.eaten
            runtime.log("体力已恢复，原地重新确认刚才的鱼影。", detail=True)
            refreshed = action.reacquire_nearby_fish(runtime, cur_target, _retry_candidates)
            if refreshed is None:
                return _FishAttemptOutcome("miss")
            cur_target, cur_frame = refreshed
            cur_water = None
            cur_water_frame = None
            continue

        counters.casts += 1
        if isinstance(loop_outcome, CastCaught):
            counters.catches += 1
            stop_ctrl.note_catch()
            if independent_tracker is not None:
                promoted = independent_tracker.confirm_cast_caught()
                if promoted is not None:
                    runtime.log(
                        "移动抛竿速度档自学习：实际钓获，"
                        f"直接档≤{independent_tracker.moving_speed_range.direct_max_speed_px_s:.0f}px/s，"
                        f"预判档≤{independent_tracker.moving_speed_range.predict_max_speed_px_s:.0f}px/s。",
                        detail=True,
                    )
            if sampler is not None:
                submit_aim_samples(
                    sampler,
                    aim_res,
                    pre_aim_frame=cur_frame,
                    target=cur_target,
                    bite_outcome="new_catch" if loop_outcome.is_new else "caught",
                    catch_name=loop_outcome.name,
                    catch_rarity=loop_outcome.rarity,
                    catch_badge_bgr=loop_outcome.badge_bgr,
                    extra_meta={"cast_strategy": cast_strategy_key or None},
                    miss_event="inland_reticle_miss",
                )
            if record_harvest and loop_outcome.name:
                harvest_counts[loop_outcome.name] += 1
            if cur_target.is_gold:
                counters.gold_catches += 1
            if loop_outcome.is_new:
                counters.new_catches += 1
            stats_tracker.try_detect_account(runtime)
            stats_tracker.record_catch(
                loop_outcome.name,
                timing=loop_outcome.timing,
                is_gold=cur_target.is_gold,
                rarity=loop_outcome.rarity,
                is_radiant=loop_outcome.is_radiant,
                is_new=loop_outcome.is_new,
                casts=counters.casts,
                eats=counters.eats,
                timeouts=counters.misses,
            )
            if loop_outcome.stopped or runtime.stopped:
                counters.stop_reason = "手动停止"
                return _FishAttemptOutcome("stopped")
            _claim_after_catch(
                runtime, adapter, stats_tracker, footprints_vision, footprints_state, stop_ctrl, counters.catches
            )
            return _FishAttemptOutcome("caught")

        if isinstance(loop_outcome, CastEscaped):
            counters.escaped += 1
            bite_out_tag = "escaped"
        else:
            counters.misses += 1
            if isinstance(loop_outcome, CastMiss) and loop_outcome.cause:
                counters.miss_causes[loop_outcome.cause] += 1
            bite_out_tag = "miss"
        # A miss/escape consumed any pending release sample.  A confirmed
        # detected escape was already scored by _note_detected_escape; this is
        # an idempotent cleanup for no-knock, empty, and other non-authoritative
        # outcomes that must never teach the speed tiers.
        if independent_tracker is not None:
            independent_tracker.clear_release_attempt()
        # 补抛可能紧接着开始，先保存本竿结果，避免等到下一次钓获才更新。
        stats_tracker.try_detect_account(runtime, frame=cur_frame)
        stats_tracker.sync(
            casts=counters.casts, eats=counters.eats,
            escaped=counters.escaped, timeouts=counters.misses,
        )
        stats_tracker.flush(force=True)
        if sampler is not None:
            submit_aim_samples(
                sampler,
                aim_res,
                pre_aim_frame=cur_frame,
                target=cur_target,
                bite_outcome=bite_out_tag,
                extra_meta={"cast_strategy": cast_strategy_key or None},
                miss_event="inland_reticle_miss",
            )
        if (
            not recast_used
            and not _timed_stop_pending()
            and (isinstance(loop_outcome, CastEscaped) or loop_outcome.frame is not None)
        ):
            recast_exclude = (float(cur_target.cx), float(cur_target.cy))
            refreshed = action.reacquire_nearby_fish(
                runtime,
                cur_target,
                lambda img: _retry_candidates(img, exclude_near=recast_exclude),
                first_frame=loop_outcome.frame,
                search_radius_px=RECAST_SEARCH_RADIUS_PX,
            )
            if refreshed is not None:
                recast_used = True
                if isinstance(loop_outcome, CastMiss) and loop_outcome.cause == "no_knock":
                    runtime.log("未听到碰钩声，收竿后原地快速补抛一次。", detail=True)
                else:
                    runtime.log("鱼影游离落点，收竿后原地快速补抛一次。", detail=True)
                cur_target, cur_frame = refreshed
                cur_water = None
                cur_water_frame = None
                continue
        skip_zones.append((cur_target.cx, cur_target.cy, action.task_time.monotonic() + SKIP_ZONE_TTL_S))
        return _FishAttemptOutcome("miss")

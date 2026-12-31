"""Top-down coastal patrol auto-fishing state machine for 《星布谷地》(Petit Planet).

Workflow:
1. Camera pitch lock (`最俯视视角`): Push camera pitch down to full top-down view and
   detect which side of the screen holds the deep ocean (`"left"` or `"right"`).
2. Coastline visual-servoing patrol (`沿海岸分界线巡逻`): Walk forward along the beach /
   shallow coral shoal while pure-pursuit camera yaw keeps the deep-water drop-off
   boundary aligned at a steady offset from screen center.
3. Fish spotting & closed-loop aiming (`鱼影发现与抛竿点闭环瞄准`):
   - Continuously scan open deep ocean for dark fish silhouettes and fish schools.
   - When a castable fish enters the mid-screen zone, stop walking and hold Left Mouse
     Button to reveal the 2D cast reticle (camera locks while aiming).
   - Steer the reticle onto the fish with self-calibrating proportional mouse deltas
     until the reticle transitions from dashed (`miss`) to solid glowing ring (`hit`),
     then release immediately to cast.
   - If the fish is out of cast range, drag the reticle onto land (`red`) to cancel
     cleanly (or retract immediately if cast), then continue patrolling.
4. Fishing takeover (`自动咬钩与红线防断线收线`): Hand off to shared `FishingVision` +
   `run_reel_loop` (using top-down water-band bounds), auto-dismiss new-catch dialogue,
   record OCR harvest counts, restore top-down pitch, and resume patrolling.
5. Stall turnaround & stamina guard (`卡阻自动掉头往返 + 零饥饿自动吃食物`):
   - Measure static-shore scrolling motion while walking; clear minor beach rocks with a
     short inland sidestep, and execute a clean 180-degree coastline turnaround (flipping
     `ocean_side`) when blocked by piers, cliffs, or beach ends for infinite patrol.
   - Reuse `FoodVision` zero-hunger auto-eat (`[Z]`) and stop safely on bag full or
     exhausted food.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
import math
import os
from pathlib import Path
import time as wall_time
from typing import Any, TypedDict, assert_never

import cv2
import numpy as np
from obsyc.custom_action import CustomAction

from obsyc.agent.action.auto_recovery import parse_recovery_star_code, recover_position
from obsyc.agent.img_types import Frame
from obsyc.agent.claim_assist import (
    CollectionAssistVision,
    HudFootprintsClaimState,
    is_scheduled_footprints_claim_due,
    maybe_claim_hud_footprints,
    warn_if_invalid_scheduled_footprints_time,
)
from obsyc.agent.client_config import parse_custom_param
from obsyc.agent.client_events import CatchTiming
from obsyc.agent.coastal_ai import PierAbsent, PierDetected, PierObstacle, analyze_pier_obstacle
from obsyc.agent.coastal_pier_pose import (
    CoastalPierLocalizer,
    PierPose,
    PierVoAnchor,
    is_pose_on_pier_deck,
    pier_world_delta_to_keys,
    pier_yaw_align_dx,
    plan_pier_bypass_waypoints,
)
from obsyc.agent.coastal_samples import CoastalSampleCollector, submit_aim_samples
from obsyc.agent.coastal_vision import (
    AimResult,
    COASTAL_FISH_MAX_Y,
    COAST_RED_LINE_ROI,
    CastReticle,
    CoastalAdaptiveTracker,
    CoastalVision,
    CoastlineState,
    Contour2DPlan,
    FishShadow,
    ShoreFeatures,
    aim_and_cast_reticle,
    detect_runtime_reticle,
    RECAST_SEARCH_RADIUS_PX,
    RouteRecast,
    reacquire_nearby_fish,
    analyze_coastline,
    coastal_scene_motion,
    detect_fish_shadows,
    detect_ocean_side,
    extend_ocean_with_surf,
    extract_shore_features,
    match_fish_shadow,
    match_shore_progress,
    normalize_fish_target_quality,
    plan_coastal_contour_2d,
    resolve_coastal_cast_strategy,
    segment_coastal_scene,
    segment_open_ocean,
    select_fish_shadows,
)
from obsyc.agent.shared.dialogue import DialogueDetector
from obsyc.agent.daily.runtime import Runtime
from obsyc.agent import debug_hud, star_orders, video_annotations
from obsyc.agent.game_view import DisplayProfile, horizontal_scale_of
from obsyc.agent.network_recovery import (
    NetworkFatal,
    NetworkOk,
    NetworkReconnectGuard,
    NetworkRecovered,
    NetworkStopped,
)
from obsyc.agent.fishing_shared import (
    CastCaught,
    CastDurationReached,
    CastEscaped,
    CastMiss,
    CastNetworkFailed,
    CastNetworkRecovered,
    CastReelOutcome,
    CastReelPolicy,
    CastStamina,
    CastStopped,
    FallbackEatBlocked,
    FallbackEatStopped,
    FallbackEatUnconfirmed,
    FishingEatMetrics,
    FishingModeConfig,
    StaminaExhausted,
    _never_expired,
    check_network_guard,
    ensure_stamina,
    fishing_summary_ending,
    pitch_to_top_down,
    try_fallback_eat,
)
from obsyc.agent.fishing_stats import FishingSessionTracker
from obsyc.agent.fishing_stop import (
    FishingStopController,
    format_stop_reason_tag,
    parse_fishing_stop_policy,
)
from obsyc.agent.fishing_vision import (
    MULTIPLAYER_VITALITY_EXHAUSTED_KEYWORDS,
    CENTER_TOAST_ROI,
    FishingVision,
    detect_incoming_call_popup,
    dismiss_fishing_blocking_popup,
    has_fishing_blocking_popup_cue,
    ensure_fishing_rod_equipped,
    format_harvest_summary,
    is_cast_line_active,
    is_idle_hud,
    radiant_screenshot_dir,
    recover_unknown_fishing_overlay,
    retract_cast_and_wait,
)
from obsyc.agent.stamina import FoodVision, dismiss_overeat_confirm
from obsyc.agent.game_keys import Binding
from obsyc.agent.navigation import controller as _nav_ctrl
from obsyc.agent.navigation.controller import ForegroundInput
from obsyc.agent.navigation.map_return import return_to_coast_via_map
from obsyc.agent.protocols import (
    DialogueDetectorProtocol,
    FishingVisionProtocol,
    FoodVisionProtocol,
    ForegroundInputProtocol,
    RuntimeProtocol,
)
from obsyc.agent.registration import agent_action
from obsyc.agent.task_control import active_clock, task_time
from obsyc.agent.time_budget import TimeBudget, start_budget, stop_budget, timed, timed_fn


from .coastal_patrol.steering import (
    _hs_kwargs,
    _cancel_fish_cooldown_s,
    _VK_LSHIFT,
    _LSHIFT_BINDING,
    _SMOOTH_TURN_BACKOFF_S,
    _DEFAULT_SMOOTH_TURN_CONFIG,
    _next_quick_stall_streak,
    _PxPerDegKwargs,
    _tracker_px_per_deg_kwargs,
    _safe_release_binding,
    _ahead_corridor_water_ratio,
    _curved_forward_progress_px,
    _ahead_horizon_ocean_ratio,
    _safe_is_sprinting,
    _VALID_PATROL_PROFILES,
    _normalize_patrol_profile,
    _should_patrol_sprint,
    _patrol_steer_step,
    _contour_2d_steer_step,
    _INLAND_NUDGE_COOLDOWN_S,
    _INLAND_NUDGE_MIN_OCEAN_RATIO,
    _CONTOUR_2D_NUDGE_MIN_OCEAN_RATIO,
    _CONTOUR_2D_LAND_DEADEND_DIST_PX,
    _PIER_RETURN_CLEAR_FOOT_MARGIN_PX,
    _is_pier_in_side_front,
    _ocean_scan_ratio,
    _rewind_scan_steps,
    _pier_return_shoreline_reacquired,
    _select_inland_nudge_budget,
    _should_contour_2d_sprint,
    _apply_concave_bay_steering,
    _ensure_patrol_sprint,
    _PatrolSprintSync,
)
from .coastal_patrol.state import (
    _NoopSampleCollector,
    _WalkClock,
    _COASTAL_CAST_REEL_POLICY,
    _AimCancelled,
    _CastLoopStop,
    _CastTargetLost,
    _COASTAL_MODE_CONFIG,
)
from .coastal_patrol.telemetry import _build_coastal_tracker_meta, _build_coastal_telemetry_extra
from .coastal_patrol import casting, movement, scan, turn, pier, recovery

_HORIZON_RETURN_COOLDOWN_S: float = 8.0
_HORIZON_RETURN_MAX_STREAK: int = 2
_HORIZON_RETURN_RECOVERED_OCEAN_RATIO: float = 0.08


@agent_action("obsyc.coastal_fishing")
class CoastalFishingAction(CustomAction):
    """Autonomous top-down coastal patrol fishing loop for 《星布谷地》."""

    # Keep the registered action and its method dispatch stable across modules.
    _dismiss_stuck_map_overlay = staticmethod(casting._dismiss_stuck_map_overlay)
    _is_reachable_fish = staticmethod(casting._is_reachable_fish)
    _verify_fish_multi_angle = casting._verify_fish_multi_angle
    _finish_cast_and_reel = casting._finish_cast_and_reel
    _hold_keys_timed = staticmethod(movement._hold_keys_timed)
    _unwind_yaw = staticmethod(movement._unwind_yaw)
    _walk_guarded = staticmethod(movement._walk_guarded)
    _scan_360_in_place = scan._scan_360_in_place
    _reacquire_lost_coast = scan._reacquire_lost_coast
    _backoff_before_smooth_turn = turn._backoff_before_smooth_turn
    _smooth_turn_around = turn._smooth_turn_around
    _try_smooth_turn_with_streak = turn._try_smooth_turn_with_streak
    _turn_around = turn._turn_around
    _bypass_pier_with_pose = pier._bypass_pier_with_pose
    _bypass_pier_obstacle = pier._bypass_pier_obstacle
    _return_seaward_after_bypass = recovery._return_seaward_after_bypass
    _try_inland_edge_nudge = recovery._try_inland_edge_nudge
    _try_inland_edge_nudge_v0117 = recovery._try_inland_edge_nudge_v0117

    def __init__(self) -> None:
        super().__init__()
        self._cached_player_name: str | None = None
        self._last_turnaround_found_coast: bool = True
        self._last_pier_bypass_mode: str = "2d_fallback"
        self._last_smooth_turn_net_yaw_dx: int = 0

    @star_orders.patrol
    def run(self, context, argv):
        runtime = Runtime(context)
        fishing_vision = FishingVision(
            fullscreen=runtime.display_profile == DisplayProfile.FULLSCREEN,
            horizontal_scale_fn=lambda: runtime.capture_horizontal_scale,
        )
        coastal_vision = CoastalVision()
        adaptive_tracker = CoastalAdaptiveTracker()
        detector = DialogueDetector(
            vertical_scale_fn=lambda: runtime.capture_vertical_scale,
            horizontal_scale_fn=lambda: runtime.capture_horizontal_scale,
        )
        food_vision = FoodVision(
            horizontal_scale_fn=lambda: getattr(runtime, "capture_horizontal_scale", 1.0)
        )
        sampler = CoastalSampleCollector(controller=runtime.controller)
        adapter = runtime._foreground_input()

        params = parse_custom_param(argv.custom_action_param)
        node_name = argv.node_name or ""
        pier_shuttle_test = bool(params.get("pier_shuttle_test", False)) or node_name == "Obsyc_PierBypassTest"
        pier_bypass_mode = str(params.get("pier_bypass_mode", "contour_2d")).strip().lower()
        if pier_bypass_mode not in ("contour_2d", "3dof"):
            pier_bypass_mode = "contour_2d"
        always_sprint = bool(params.get("always_sprint", False))
        patrol_only = pier_shuttle_test or bool(params.get("patrol_only", False)) or node_name == "Obsyc_CoastalPatrolTest"
        if patrol_only:
            star_orders.skip_patrol_test()
        shuttle_post_pass_s = max(0.8, min(12.0, float(params.get("shuttle_post_pass_s", 2.5))))
        if pier_shuttle_test:
            sampler = _NoopSampleCollector()
        patrol_profile = _normalize_patrol_profile(params.get("patrol_profile", "contour_2d"))
        use_contour_2d = patrol_profile in ("contour_2d", "contour_2d_walk")
        unified_pier_contour = use_contour_2d and pier_bypass_mode != "3dof"
        legacy_v0117 = patrol_profile == "v0117"
        legacy_steering = patrol_profile in ("v0117", "v0118")
        enable_sprint = always_sprint or (patrol_profile in ("current", "contour_2d"))
        stop_policy = parse_fishing_stop_policy(params, mode="coastal", patrol_only=patrol_only)
        if stop_policy.is_invalid_custom:
            runtime.log("已启用自定义停止条件，但未设置有效的钓获条数或最长执行时长，海岸巡逻自动钓鱼安全停止。")
            return False
        bite_timeout = max(8.0, min(40.0, float(params.get("bite_timeout", 18.0))))
        reel_timeout = max(15.0, min(60.0, float(params.get("reel_timeout", 45.0))))
        auto_eat = False if patrol_only else bool(params.get("auto_eat", True))
        record_harvest = False if patrol_only else bool(params.get("record_harvest", True))
        screenshot_dir = None
        mask_screenshot_uid = params.get("radiant_screenshot_mask_uid") is not False
        if not patrol_only and params.get("auto_radiant_screenshot") is True:
            try:
                screenshot_dir = radiant_screenshot_dir(params.get("radiant_screenshot_dir"))
            except (ValueError, RuntimeError) as exc:
                runtime.log(f"焕彩截图目录无效，本次不保存截图：{exc}")
        footprints_vision = (
            CollectionAssistVision(horizontal_scale_fn=lambda: runtime.capture_horizontal_scale)
            if (not patrol_only and bool(params.get("auto_claim_footprints", False)))
            else None
        )
        footprints_state = HudFootprintsClaimState.from_params(params)
        if footprints_vision is not None:
            warn_if_invalid_scheduled_footprints_time(runtime, footprints_state)
        target_quality = normalize_fish_target_quality(params.get("target_quality", "all"))
        cast_strategy = resolve_coastal_cast_strategy(params.get("cast_strategy"))
        motion_lead = cast_strategy.key == "adaptive_flick" and params.get("motion_lead") is True
        independent_tracker = (
            CoastalAdaptiveTracker() if cast_strategy.aim_engine == "independent" else None
        )
        adaptive_predict = bool(params.get("cast_aim_adaptive_predict", False))
        cast_aim_status: dict[str, object] = {}
        desired_offset_px = max(-40.0, min(260.0, float(params.get("coast_offset_px", 45.0))))
        auto_recover = not patrol_only and params.get("auto_recover") is True
        try:
            recovery_code = parse_recovery_star_code(params) if auto_recover else None
        except ValueError as error:
            runtime.log(f"海岸巡逻自动复位：{error}")
            return False
        allow_start_map_return = not auto_recover and not legacy_steering and bool(params.get("allow_start_map_return", False))

        if not patrol_only:
            if not fishing_vision.bite_ready:
                runtime.log("缺少咬钩图标模板 resource/image/fishing/bite_icon.png，无法启动海岸巡逻钓鱼。")
                return False
            if not coastal_vision.reticle_ready:
                runtime.log("缺少抛竿落点模板 resource/image/fishing/cast_bobber_*.png，无法启动海岸巡逻钓鱼。")
                return False

        stop_ctrl = FishingStopController(stop_policy)
        stop_ctrl.start(getattr(getattr(argv, "task_detail", None), "task_id", None))

        if pier_shuttle_test:
            bypass_label = "2D 绿线贴边绕行" if unified_pier_contour else "经典 3-DOF 内陆绕行"
            runtime.log(
                f"开始木码头往返绕行测试（仅在码头两侧往返绕行、不钓鱼；方案：{bypass_label}；过码头后续行 {shuttle_post_pass_s:.1f}s 自动掉头折返）……"
            )
        elif patrol_only:
            profile_label = {
                "contour_2d": "方案一：2D 距离场等高线纯追踪（智能弯道控速）",
                "contour_2d_walk": "方案一：2D 距离场等高线纯追踪（纯步行）",
                "current": "原一维扫描线（含自动奔跑）",
                "no_sprint": "原一维扫描线（关闭自动奔跑，纯步行）",
                "v0118": "v0.1.18 规则（纯步行 + 原版转向 + 分层内陆绕障）",
                "v0117": "完全 v0.1.17 原版巡逻与绕行规则（纯步行）",
            }[patrol_profile]
            runtime.log(f"开始海岸巡逻跑图测试（仅绕海跑图、不钓鱼；规则：{profile_label}）……")
        else:
            target_note = stop_policy.startup_target_note()
            if stop_policy.no_catch_stop_minutes > 0:
                action_note = "则尝试复位，钓获前最多复位一次" if auto_recover else "则停止"
                target_note += f"；{stop_ctrl.no_catch_reason_label()}{action_note}"
            quality_note = (
                " + 仅钓金边高品质鱼"
                if target_quality == "gold_only"
                else (" + 优先金边高品质鱼" if target_quality == "gold_priority" else "")
            )
            eat_note = " + 零饥饿自动吃食物" if (auto_eat and food_vision.ready) else ""
            if footprints_vision is not None and footprints_vision.ready:
                if footprints_state.is_scheduled_mode:
                    fp_note = f" + 每日 {footprints_state.normalized_scheduled_time} 定时领足迹"
                elif footprints_state.is_periodic_mode:
                    fp_note = f" + {footprints_state.periodic_interval_label_zh}周期领足迹"
                else:
                    fp_note = " + 自动领足迹"
            else:
                fp_note = ""
            sprint_note = " + 全程 Shift 加速" if always_sprint else ""
            pier_note = " + 经典 3-DOF 绕码头" if pier_bypass_mode == "3dof" else ""
            runtime.log(
                f"开始海岸巡逻自动钓鱼（{target_note}，最俯视循海岸线 + 抛竿策略：{cast_strategy.label_zh}{quality_note}{sprint_note}{pier_note}{eat_note}{fp_note}）……"
            )

        fwd_b = adapter.bindings.get("forward")

        casts = 0
        catches = 0
        gold_catches = 0
        eats = 0
        turnarounds = 0
        pier_bypasses = 0
        pier_shuttle_3dof = 0
        pier_shuttle_fallback = 0
        pier_shuttle_blocked = 0
        shuttle_turn_at_walk: float | None = None
        shuttle_initial_flip_done = False
        pier_seen_ticks = 0
        pier_bypass_cooldown_until = 0.0
        contour_pier_active = False
        contour_pier_started_at = 0.0
        contour_pier_seen_beside = False
        last_pier_mask: Frame | None = None
        pier_mask_hold_ticks = 0
        pier_deck_backoff_streak = 0
        ever_saw_coast = False
        sprint_sync = _PatrolSprintSync(runtime, adapter)
        last_patrol_frame = None
        self._cached_player_name: str | None = None
        aim_cancels = 0
        cancel_reasons: Counter[str] = Counter()
        escaped = 0
        misses = 0
        hooked_lost = 0
        empty_casts = 0
        aim_s = 0.0
        frames_seen = 0
        last_catch_at: float | None = None
        post_catch_wait_total = 0.0
        post_catch_wait_count = 0
        stop_reason = ""
        budget: TimeBudget | None = None
        pier_recovery_failed = False
        coast_search_failed = False
        no_catch_stopped = False
        stamina_stopped = False
        eat_metrics = FishingEatMetrics()
        recovery_used_since_catch = False
        auto_recoveries = 0
        auto_recovery_ok = 0
        harvest_counts: Counter[str] = Counter()
        stats_tracker = (
            None
            if patrol_only
            else FishingSessionTracker(
                "coastal",
                record_harvest=record_harvest,
                meta=_build_coastal_tracker_meta(
                    target_quality=target_quality,
                    cast_strategy_key=cast_strategy.key,
                    obsyc_task_id=getattr(getattr(argv, "task_detail", None), "task_id", None),
                    motion_lead=motion_lead,
                    adaptive_predict=adaptive_predict,
                ),
                clock=active_clock(),
            )
        )
        if stats_tracker is not None:
            stats_tracker.try_detect_account(runtime)

        def _footprints_account_key() -> str | None:
            acct: object = getattr(stats_tracker, "account_key", None)
            if isinstance(acct, str) and acct and acct != "default":
                return acct
            return None

        walking = False
        walk_clock = _WalkClock()
        last_loop_at = task_time.monotonic()
        stall_ticks = 0
        place_warned = False
        lost_coast_ticks = 0
        horizon_return_streak = 0
        horizon_return_cooldown_until = -1e9
        turn_in_place_ticks = 0
        turn_in_place_yaw_accum = 0
        straight_patrol_ticks = 0
        last_turnaround_walk = -999.0
        last_inland_nudge_walk = -999.0
        quick_stall_streak = 0
        fish_confirm_streak = 0
        fish_miss_grace = 0
        skip_fish_until = 0.0
        range_retry: RouteRecast | None = None
        prev_motion_frame = None
        prev_motion_at = 0.0
        place_history: list[tuple[float, ShoreFeatures]] = []
        last_place_sample_walk = -1.0
        stall_grace_until = 0.0
        last_bag_check_at = 0.0
        last_incoming_call_check_at = 0.0
        last_network_check_at = 0.0
        network_guard = NetworkReconnectGuard.from_context(context, params=params)
        network_error_reason = ""
        overlay_blocked = False
        last_pitch_keep_at = task_time.monotonic()
        last_fish_seen_at = last_pitch_keep_at
        last_no_fish_hint_at = last_pitch_keep_at
        last_err_x = 0.0
        contour_bump_boost_until = 0.0
        retract_attempts = 0
        rejected_verify_count = 0
        verify_reject_total = 0

        def _sync_sprint(cur_frame: Frame, cur_now: float, *, want: bool) -> None:
            if not enable_sprint:
                return
            sprint_sync.sync(
                cur_frame,
                cur_now,
                want=want,
                min_interval_s=0.6 if always_sprint else 1.8,
            )

        def _brake_live_sprint() -> None:
            if not enable_sprint:
                return
            if not runtime.stopped:
                try:
                    sprint_sync.brake_live(task_time.monotonic())
                except Exception:
                    pass

        def retry_candidates(frame: Frame) -> Iterator[FishShadow]:
            fishes = detect_fish_shadows(
                frame, max_y=COASTAL_FISH_MAX_Y, tracker=adaptive_tracker, **_hs_kwargs(horizontal_scale_of(runtime))
            )
            return (fish for fish in fishes if self._is_reachable_fish(fish))

        def _stop_walking() -> None:
            nonlocal walking
            if walking:
                _safe_release_binding(adapter, fwd_b)
                walking = False

        def _reset_contour_pier_state() -> None:
            nonlocal contour_pier_active, contour_pier_seen_beside
            nonlocal last_pier_mask, pier_mask_hold_ticks, pier_deck_backoff_streak
            contour_pier_active = False
            contour_pier_seen_beside = False
            last_pier_mask = None
            pier_mask_hold_ticks = 0
            pier_deck_backoff_streak = 0

        def _check_stop_reached(timed_stop: str | None = None) -> str | None:
            nonlocal stop_reason, no_catch_stopped
            # A cast or visit can span both deadlines. Meeting the session goal
            # takes precedence over the earlier no-catch timeout.
            reason = stop_ctrl.check(catches)
            if reason is None and timed_stop == "no_catch_reached":
                no_catch_stopped = True
                reason = stop_ctrl.no_catch_reason_label()
            if reason is not None:
                _stop_walking()
                stop_reason = reason
                if no_catch_stopped:
                    runtime.log(f"海岸巡逻自动钓鱼异常停止：{reason}。")
                else:
                    runtime.log(f"已满足停止条件（{reason}），海岸巡逻自动钓鱼安全收尾。")
            return reason

        def _abort_coast_search(reason: str) -> None:
            nonlocal coast_search_failed, stop_reason
            coast_search_failed = True
            stop_reason = reason
            runtime.log(reason)

        def _timed_stop_pending() -> bool:
            return stop_ctrl.timed_stop() is not None

        def _prepare_patrol_start(*, after_pier: bool) -> Frame | None:
            nonlocal network_error_reason, stop_reason
            stop_pending = stop_ctrl.is_duration_reached if after_pier else _timed_stop_pending
            # Auto-equip fishing rod via Tab tool wheel if holding another tool at startup.
            if not patrol_only and not ensure_fishing_rod_equipped(runtime, adapter, fishing_vision):
                return None
            if runtime.stopped:
                return None

            if not after_pier and footprints_vision is not None:
                maybe_claim_hud_footprints(
                    runtime,
                    runtime.capture(),
                    footprints_vision,
                    footprints_state,
                    adapter=adapter,
                    now_fn=task_time.monotonic,
                    account_key=_footprints_account_key(),
                )
                if runtime.stopped:
                    return None

            # Lock camera down to full top-down angle (generous stroke for low-DPI mice) and detect initial ocean side.
            pitch_to_top_down(runtime, adapter, _COASTAL_MODE_CONFIG, steps=12, dy_step=240)
            if runtime.stopped:
                return None

            init_frame = runtime.capture()
            init_net = check_network_guard(
                network_guard, runtime, init_frame, fishing_vision, adapter,
            )
            match init_net:
                case NetworkFatal(message=msg):
                    network_error_reason = msg
                    stop_reason = msg
                    return None
                case NetworkStopped():
                    return None
                case NetworkRecovered() | NetworkOk() if runtime.stopped:
                    return None
                case NetworkRecovered():
                    if not patrol_only and not ensure_fishing_rod_equipped(runtime, adapter, fishing_vision):
                        return None
                    pitch_to_top_down(runtime, adapter, _COASTAL_MODE_CONFIG, steps=6, dy_step=200)
                    init_frame = runtime.capture()
                case NetworkOk():
                    pass
                case _ as unreachable:
                    assert_never(unreachable)
            call_xy = detect_incoming_call_popup(init_frame)
            if call_xy is not None and not runtime.stopped and not stop_pending():
                runtime.log("寻岸前检测到友邻来电，挂断后重新获取游戏画面。")
                runtime.click(*call_xy, post_delay=0.45, hold_alt=True)
                if runtime.stopped:
                    return None
                init_frame = runtime.capture()
            init_hud_checkable = (
                fishing_vision.tool_tab_ready
                if patrol_only
                else (fishing_vision.tool_tab_ready or fishing_vision.rod_action_ready)
            )
            if has_fishing_blocking_popup_cue(init_frame) or (
                init_hud_checkable and not is_idle_hud(fishing_vision, init_frame)
            ):
                cleared_init, _ = dismiss_fishing_blocking_popup(runtime, init_frame)
                if cleared_init and not runtime.stopped:
                    pitch_to_top_down(runtime, adapter, _COASTAL_MODE_CONFIG, steps=3, dy_step=180)
                    init_frame = runtime.capture()
            return init_frame

        def _find_coast(frame: Frame, *, after_pier: bool = False) -> tuple[str | None, Frame]:
            stop_pending = stop_ctrl.is_duration_reached if after_pier else _timed_stop_pending
            ocean = segment_open_ocean(frame, tracker=adaptive_tracker, **_hs_kwargs(horizontal_scale_of(runtime)))
            side = detect_ocean_side(frame, ocean_mask=ocean)
            if after_pier and side is not None and not runtime.stopped and not stop_pending():
                # The last sidestep can leave the shore visible for one frame only.
                # A miss here must fall through to the complete startup sweep.
                runtime.sleep(0.18)
                if runtime.stopped or stop_pending():
                    return None, frame
                frame = runtime.capture()
                side = detect_ocean_side(frame, ocean_mask=segment_open_ocean(frame, tracker=adaptive_tracker, **_hs_kwargs(horizontal_scale_of(runtime))))
            if side is not None:
                return side, frame

            def _segment(f: Frame) -> tuple[Frame, Frame | None]:
                return segment_open_ocean(f, tracker=adaptive_tracker, **_hs_kwargs(horizontal_scale_of(runtime))), None

            for raised in (False, True):
                if runtime.stopped or stop_pending():
                    break
                adapter.check()
                side, ok, seen = self._scan_360_in_place(
                    runtime, adapter, scan_sign=1, fallback_side="right",
                    raised=raised, tracker=adaptive_tracker, segment_fn=_segment,
                )
                if ok and side is not None:
                    return side, seen if seen is not None else frame
            if (after_pier or allow_start_map_return) and not runtime.stopped and not stop_pending():
                runtime.log("环视未找到海岸，尝试用 M 地图返岸。")
                map_side, map_ok, updated_name = return_to_coast_via_map(
                    runtime,
                    adapter,
                    player_name=self._cached_player_name,
                    segment_fn=lambda f: segment_coastal_scene(f, tracker=adaptive_tracker, **_hs_kwargs(horizontal_scale_of(runtime)))[0],
                    label="海岸巡逻自动钓鱼",
                    **_tracker_px_per_deg_kwargs(adaptive_tracker),
                )
                if updated_name:
                    self._cached_player_name = updated_name
                if map_ok and map_side is not None and not runtime.stopped and not stop_pending():
                    return map_side, runtime.capture()
            return None, frame

        def _recover_from_pier(*, trigger: str = "未能找到海岸") -> str | None:
            nonlocal recovery_used_since_catch, stop_reason, pier_recovery_failed, last_patrol_frame, adaptive_tracker
            nonlocal auto_recoveries, auto_recovery_ok
            nonlocal last_fish_seen_at, last_no_fish_hint_at
            nonlocal pier_seen_ticks, pier_bypass_cooldown_until, last_turnaround_walk, last_inland_nudge_walk
            nonlocal turn_in_place_ticks, turn_in_place_yaw_accum, last_err_x, fish_confirm_streak, fish_miss_grace
            if runtime.stopped or _check_stop_reached() is not None:
                return None
            # Startup, both lost-coast paths and the no-catch timeout share one visit.
            if recovery_used_since_catch:
                pier_recovery_failed = True
                stop_reason = "未钓获前已复位一次，再次寻岸失败"
                runtime.log(f"{stop_reason}，停止海岸巡逻钓鱼。")
                return None
            recovery_used_since_catch = True
            auto_recoveries += 1
            _brake_live_sprint()
            _stop_walking()
            adapter.release()
            _reset_contour_pier_state()
            # The previous patrol frame belongs to the island we are leaving.
            last_patrol_frame = None
            visit = "使用指定星空码拜访" if recovery_code is not None else "拜访好友"
            runtime.log(f"{trigger}，开始码头自动脱离：{visit}后回家。")
            recovered = recover_position(
                runtime, expired=stop_ctrl.is_duration_reached, for_fishing=True, star_code=recovery_code,
            )
            if runtime.stopped or _check_stop_reached() is not None:
                return None
            if not recovered:
                stop_reason = "码头自动脱离失败"
            else:
                runtime.log("已走出码头，重新进入海岸巡逻，开始环视寻岸。")
                adaptive_tracker = CoastalAdaptiveTracker()
                self._cached_player_name = None
                pier_seen_ticks = 0
                pier_bypass_cooldown_until = 0.0
                turn_in_place_ticks = 0
                turn_in_place_yaw_accum = 0
                last_err_x = 0.0
                last_turnaround_walk = -999.0
                last_inland_nudge_walk = -999.0
                fish_confirm_streak = 0
                fish_miss_grace = 0
                fresh = _prepare_patrol_start(after_pier=True)
                if runtime.stopped or _check_stop_reached() is not None:
                    return None
                if fresh is None:
                    stop_reason = network_error_reason or "码头脱离后未能装备钓竿"
                else:
                    side, _ = _find_coast(fresh, after_pier=True)
                    if runtime.stopped or _check_stop_reached() is not None:
                        return None
                    if side is not None:
                        last_fish_seen_at = last_no_fish_hint_at = task_time.monotonic()
                        if stop_ctrl.timed_stop() == "no_catch_reached":
                            stop_ctrl.restart_no_catch_timer()
                            runtime.log("已重新到岸，无鱼获计时已重置。若再次超时仍未钓获，将停止巡逻。")
                        runtime.log("码头脱离后已重新识别海岸，继续海岸巡逻钓鱼。")
                        auto_recovery_ok += 1
                        return side
                    stop_reason = "码头脱离后环视和地图返岸均失败"
            pier_recovery_failed = True
            runtime.log(f"{stop_reason}，停止海岸巡逻钓鱼。")
            return None

        def _diagnostics_note() -> str:
            """本局耗时与性能统计：只写 detail 日志，不推前端。"""
            if budget is None:
                return ""
            total = budget.total()
            if total < 1.0:
                return ""
            parts = []
            for name, label in (
                ("sprint", "跑步"),
                ("walk", "步行"),
                ("turn", "拐弯"),
                ("pier", "码头绕行"),
                ("verify", "鱼影复核"),
                ("cast", "抛竿"),
                ("bite_wait", "等待咬钩"),
                ("reel", "拉扯鱼"),
                ("settle", "收竿结算"),
                ("eat", "进食"),
                ("capture", "截图"),
                ("recognition", "图像识别"),
            ):
                parts.append(f"{label} {budget.get(name):.0f}s（{budget.ratio(name) * 100:.1f}%）")
            capture = budget.stats("capture")
            recognition = budget.stats("recognition")
            try:
                from obsyc.agent.ort_ctypes import current_ort_provider

                provider = current_ort_provider()
            except Exception:
                provider = "unknown"
            post_catch_avg = (
                post_catch_wait_total / post_catch_wait_count
                if post_catch_wait_count > 0
                else 0.0
            )
            return (
                f"；本局统计（总 {total / 60.0:.1f} 分钟）：{' · '.join(parts)}"
                f"；抛竿漏斗 casts={casts} catches={catches} pre_bite_escape={escaped}"
                f" hooked_lost={hooked_lost} empty_casts={empty_casts} misses={misses}"
                f" aim_cancels={aim_cancels} aim_timeout={cancel_reasons.get('timeout', 0)}"
                f" verify_rejects={verify_reject_total}"
                f"；性能 capture={capture['p50_ms']:.0f}/{capture['p95_ms']:.0f}ms"
                f" recognition={recognition['p50_ms']:.0f}/{recognition['p95_ms']:.0f}ms"
                f" capture_fps={budget.count('capture') / total:.2f}"
                f" recognition_fps={budget.count('recognition') / total:.2f}"
                f" loop_fps={frames_seen / total:.2f} ort={provider}"
                f"；收竿到下一竿 avg={post_catch_avg:.1f}s n={post_catch_wait_count}"
            )

        def _save_cast_progress(tracker: FishingSessionTracker, timing: CatchTiming | None = None) -> None:
            tracker.try_detect_account(runtime, frame=last_patrol_frame)
            tracker.sync(
                timing=timing,
                casts=casts,
                catches=catches,
                gold_catches=gold_catches,
                eats=eats,
                escaped=escaped,
                timeouts=misses,
                fish=harvest_counts,
                meta={"target_quality": target_quality, "turnarounds": turnarounds},
            )
            tracker.flush(force=True)

        def _summary(ending: str, tracker: FishingSessionTracker) -> str:
            ending = fishing_summary_ending(ending, stop_reason)
            reason_tag = "" if ending == "已停止" else format_stop_reason_tag(stop_reason)
            gold_note_end = f"（含金边 {gold_catches} 次）" if gold_catches > 0 else ""
            eat_note_end = f"，自动进食 {eats} 次" if eats > 0 else ""
            fp_note_end = f"，顺手领足迹 {footprints_state.total_claimed} 项" if footprints_state.total_claimed > 0 else ""
            turn_note_end = f"，折返 {turnarounds} 次" if turnarounds > 0 else ""
            harvest_summary = format_harvest_summary(harvest_counts, catches, fish_rarity=tracker.fish_rarity)
            harvest_note = f"；渔获统计：{harvest_summary}" if harvest_summary else ""
            return (
                f"海岸巡逻自动钓鱼{ending}{reason_tag}：共抛竿 {casts} 次，完成收竿 {catches} 次"
                f"{gold_note_end}{turn_note_end}{eat_note_end}{fp_note_end}{harvest_note}。"
            )

        try:
            # 本局统计始终开启：终点只写日志，不落前端；TimeBudget 用固定样本计算 p50/p95。
            budget = start_budget()
            init_frame = _prepare_patrol_start(after_pier=False)
            if init_frame is None:
                return False
            detected_side, matched_startup_frame = _find_coast(init_frame)
            if detected_side is None and auto_recover:
                sampler.submit(init_frame, "ocean_not_found", meta={"frame_kind": "startup"}, priority=True)
                detected_side = _recover_from_pier()
                if detected_side is None:
                    return (
                        not runtime.stopped and not pier_recovery_failed and not network_error_reason
                        and not no_catch_stopped and stop_ctrl.is_duration_reached()
                    )
                matched_startup_frame = runtime.capture()
            if detected_side is None:
                sampler.submit(init_frame, "ocean_not_found", meta={"frame_kind": "startup"}, priority=True)
                runtime.log(
                    "附近未检测到海岸，若当前位于城内或淡水钓点请先前往海边后再启动海岸巡逻"
                    "（已铺白线的鱼塘请改用「鱼塘自动钓鱼」，星空街市请使用「星空街市绕桥自动钓鱼」）。"
                )
                return False
            ocean_side: str = detected_side
            ever_saw_coast = True
            sampler.submit(matched_startup_frame, "startup_ocean", meta={"frame_kind": "startup", "ocean_side": ocean_side})
            if independent_tracker is not None and not patrol_only:
                from obsyc.agent.action.cast_aim_mapping import ensure_cast_aim_ready

                ensure_cast_aim_ready(
                    runtime,
                    adapter,
                    fishing_vision,
                    coastal_vision,
                    mode="coastal",
                    tracker=independent_tracker,
                    auto_calibrate=bool(params.get("cast_aim_auto_calibrate", True)),
                    status_out=cast_aim_status,
                )
            side_cn = "左侧" if ocean_side == "left" else "右侧"
            runtime.log(f"已锁定最俯视视角，检测到海面位于画面{side_cn}，开始沿海岸线巡逻。", detail=True)
            last_loop_at = task_time.monotonic()
            last_fish_seen_at = last_loop_at
            last_no_fish_hint_at = last_loop_at
            stall_grace_until = last_loop_at + 2.0
            consecutive_skip_ticks = 0
            hidden_hud_miss_streak = 0
            blurred_rod_occluded_streak = 0
            hidden_hud_diag_logged = False
            next_social_popup_check_at = -1e9

            while not runtime.stopped:
                frames_seen += 1
                # Handle timeouts only at the loop boundary, after any cast or turn has unwound.
                timed_stop = stop_ctrl.timed_stop()
                if (
                    auto_recover and not recovery_used_since_catch
                    and timed_stop == "no_catch_reached"
                    and stop_ctrl.check(catches) is None
                ):
                    recovered_side = _recover_from_pier(trigger=stop_ctrl.no_catch_reason_label())
                    if runtime.stopped:
                        return False
                    if recovered_side is None:
                        break
                    ocean_side = recovered_side
                    last_loop_at = task_time.monotonic()
                    prev_motion_frame = None
                    place_history.clear()
                    place_warned = False
                    stall_ticks = lost_coast_ticks = quick_stall_streak = 0
                    horizon_return_streak = 0
                    horizon_return_cooldown_until = -1e9
                    stall_grace_until = last_loop_at + 2.0
                    continue
                if _check_stop_reached(timed_stop) is not None:
                    break

                adapter.check()
                frame = runtime.capture()
                last_patrol_frame = frame
                now = task_time.monotonic()
                dt_loop = max(0.0, min(0.5, now - last_loop_at))
                last_loop_at = now
                if budget is not None:
                    if _safe_is_sprinting(frame):
                        budget.add("sprint", dt_loop)
                    elif walking:
                        budget.add("walk", dt_loop)
                if walking:
                    walk_clock.advance(dt_loop)

                # 0. Network disconnect / fluctuation auto-reconnect guard (<0.3ms visual check).
                if (now - last_network_check_at) >= 1.0:
                    last_network_check_at = now
                    net_res = check_network_guard(
                        network_guard, runtime, frame, fishing_vision, adapter,
                    )
                    match net_res:
                        case NetworkFatal(message=msg):
                            _sync_sprint(frame, now, want=False)
                            _stop_walking()
                            network_error_reason = msg
                            stop_reason = msg
                            break
                        case NetworkStopped():
                            return False
                        case NetworkRecovered() | NetworkOk() if runtime.stopped:
                            return False
                        case NetworkRecovered():
                            _stop_walking()
                            if not patrol_only and not ensure_fishing_rod_equipped(runtime, adapter, fishing_vision):
                                return False
                            pitch_to_top_down(runtime, adapter, _COASTAL_MODE_CONFIG, steps=6, dy_step=200)
                            retract_attempts = 0
                            hidden_hud_miss_streak = 0
                            hidden_hud_diag_logged = False
                            consecutive_skip_ticks = 0
                            stall_ticks = 0
                            lost_coast_ticks = 0
                            horizon_return_streak = 0
                            horizon_return_cooldown_until = -1e9
                            turn_in_place_ticks = 0
                            turn_in_place_yaw_accum = 0
                            fish_confirm_streak = 0
                            prev_motion_frame = None
                            place_history.clear()
                            place_warned = False
                            _reset_contour_pier_state()
                            stall_grace_until = task_time.monotonic() + 2.5
                            continue
                        case NetworkOk():
                            pass
                        case _ as unreachable:
                            assert_never(unreachable)

                # 1. Periodic multiplayer vitality stop guard (scoped to toast ROI to avoid full-screen OCR stalls).
                if (not patrol_only) and now - last_bag_check_at >= 3.0:
                    last_bag_check_at = now
                    if runtime.find_text(MULTIPLAYER_VITALITY_EXHAUSTED_KEYWORDS, roi=CENTER_TOAST_ROI, frame=frame, ignore_case=True) is not None:
                        stop_reason = "联机生机值已耗尽"
                        runtime.log("检测到「联机生机值已耗尽」，海岸巡逻钓鱼安全停止。")
                        break

                # 2. Dismiss lingering catch/dialogue bubble or "还不是很饿" overeat confirmation choice.
                d_hit = detector.detect(frame)
                if d_hit is not None:
                    if walking:
                        adapter._up(fwd_b)
                        walking = False
                    if d_hit.kind == "choice" and dismiss_overeat_confirm(runtime, frame):
                        consecutive_skip_ticks = 0
                        prev_motion_frame = None
                        place_history.clear()
                        place_warned = False
                        stall_grace_until = task_time.monotonic() + 2.0
                        continue
                    consecutive_skip_ticks += 1
                    if consecutive_skip_ticks >= 3:
                        # If repeated skip keys didn't clear the overlay (e.g. warm-colored monthly-card modal
                        # falsely matching DialogueDetector), attempt full blocking-popup dismissal instead of looping F.
                        cleared_d, _ = dismiss_fishing_blocking_popup(runtime, frame)
                        if cleared_d:
                            consecutive_skip_ticks = 0
                            hidden_hud_miss_streak = 0
                            hidden_hud_diag_logged = False
                            if not runtime.stopped:
                                pitch_to_top_down(runtime, adapter, _COASTAL_MODE_CONFIG, steps=2, dy_step=160)
                            prev_motion_frame = None
                            place_history.clear()
                            place_warned = False
                            stall_grace_until = task_time.monotonic() + 2.5
                            continue
                    runtime.press_key("skip", post_delay=0.45)
                    prev_motion_frame = None
                    place_history.clear()
                    place_warned = False
                    continue
                consecutive_skip_ticks = 0

                # 2.1 Auto-dismiss top-right incoming friend-call capsule (1.5s throttled, <0.1ms OpenCV).
                if (now - last_incoming_call_check_at) >= 1.5:
                    last_incoming_call_check_at = now
                    call_xy = detect_incoming_call_popup(frame)
                    if call_xy is not None:
                        if walking:
                            adapter._up(fwd_b)
                            walking = False
                        runtime.log("检测到右上角「友邻来电」弹窗，自动按住 Alt 点击挂断恢复巡逻。")
                        runtime.click(call_xy[0], call_xy[1], post_delay=0.45, hold_alt=True)
                        if runtime.stopped:
                            return False
                        pitch_to_top_down(runtime, adapter, _COASTAL_MODE_CONFIG, steps=2, dy_step=160)
                        prev_motion_frame = None
                        turn_in_place_ticks = 0
                        turn_in_place_yaw_accum = 0
                        stall_grace_until = task_time.monotonic() + 2.0
                        continue

                # 3. Guard against blocking popups (06:00 monthly card / friend summary / overeat confirm) or lingering cast line
                #    BEFORE inspecting hunger HUD so a full-screen monthly-card modal can never trigger false zero-hunger stop.
                hud_checkable = (
                    fishing_vision.tool_tab_ready
                    if patrol_only
                    else (fishing_vision.tool_tab_ready or fishing_vision.rod_action_ready)
                )
                popup_hint = now >= next_social_popup_check_at and has_fishing_blocking_popup_cue(frame)
                # Guard against translucent/blurred modals (e.g. monthly card) where the blurred Tab
                # icon still satisfies `is_tool_visible` while the crisp idle rod icon disappears.
                if (
                    not patrol_only
                    and fishing_vision.tool_tab_ready
                    and fishing_vision.rod_action_ready
                    and fishing_vision.is_tool_visible(frame)
                    and not fishing_vision.is_fishing_rod_equipped(frame)
                ):
                    blurred_rod_occluded_streak += 1
                else:
                    blurred_rod_occluded_streak = 0
                blurred_modal_hint = blurred_rod_occluded_streak >= 4
                if (hud_checkable and not is_idle_hud(fishing_vision, frame)) or popup_hint or blurred_modal_hint:
                    _sync_sprint(frame, now, want=False)
                    if walking:
                        adapter._up(fwd_b)
                        walking = False
                    runtime.sleep(0.22)
                    rechk = runtime.capture()
                    if not runtime.stopped and self._dismiss_stuck_map_overlay(runtime, rechk):
                        hidden_hud_miss_streak = 0
                        hidden_hud_diag_logged = False
                        prev_motion_frame = None
                        stall_ticks = 0
                        lost_coast_ticks = 0
                        fish_confirm_streak = 0
                        stall_grace_until = task_time.monotonic() + 2.0
                        continue
                    rechk_popup = now >= next_social_popup_check_at and has_fishing_blocking_popup_cue(rechk)
                    if (
                        not runtime.stopped
                        and detector.detect(rechk) is None
                        and (not is_idle_hud(fishing_vision, rechk) or rechk_popup or blurred_modal_hint)
                    ):
                        cleared, rechk = dismiss_fishing_blocking_popup(
                            runtime, rechk, defer_monthly_card_with_skip=True
                        )
                        if cleared:
                            if not runtime.stopped:
                                pitch_to_top_down(runtime, adapter, _COASTAL_MODE_CONFIG, steps=2, dy_step=160)
                            retract_attempts = 0
                            hidden_hud_miss_streak = 0
                            blurred_rod_occluded_streak = 0
                            hidden_hud_diag_logged = False
                            stall_ticks = 0
                            lost_coast_ticks = 0
                            turn_in_place_ticks = 0
                            turn_in_place_yaw_accum = 0
                            fish_confirm_streak = 0
                            prev_motion_frame = None
                            place_history.clear()
                            place_warned = False
                            stall_grace_until = task_time.monotonic() + 2.5
                            continue
                        if popup_hint or rechk_popup:
                            next_social_popup_check_at = task_time.monotonic() + 5.0
                        if is_idle_hud(fishing_vision, rechk):
                            hidden_hud_miss_streak = 0
                            blurred_rod_occluded_streak = 0
                            frame = rechk
                        elif patrol_only:
                            hidden_hud_miss_streak = 0
                            blurred_rod_occluded_streak = 0
                            continue
                        else:
                            # Only click LMB to retract when the shifted active-cast rod icon confirms
                            # the line is actually in the water; never click during eating/UI fade animations
                            # (which would accidentally cast an idle rod and trigger a cast/retract loop).
                            if not is_cast_line_active(fishing_vision, rechk):
                                hidden_hud_miss_streak += 1
                                if hidden_hud_miss_streak == 12 and not hidden_hud_diag_logged:
                                    hidden_hud_diag_logged = True
                                    fallback_net = network_guard.check_and_recover(
                                        runtime,
                                        rechk,
                                        fishing_vision=fishing_vision,
                                        adapter=adapter,
                                        force_ocr=True,
                                        dismiss_overlay_fn=lambda img: bool(dismiss_fishing_blocking_popup(runtime, img)[0]),
                                    )
                                    match fallback_net:
                                        case NetworkFatal(message=msg):
                                            network_error_reason = msg
                                            stop_reason = msg
                                            break
                                        case NetworkStopped():
                                            return False
                                        case NetworkRecovered() | NetworkOk() if runtime.stopped:
                                            return False
                                        case NetworkRecovered():
                                            if not patrol_only and not ensure_fishing_rod_equipped(runtime, adapter, fishing_vision):
                                                return False
                                            pitch_to_top_down(runtime, adapter, _COASTAL_MODE_CONFIG, steps=6, dy_step=200)
                                            hidden_hud_miss_streak = 0
                                            hidden_hud_diag_logged = False
                                            prev_motion_frame = None
                                            place_history.clear()
                                            place_warned = False
                                            stall_grace_until = task_time.monotonic() + 2.5
                                            continue
                                        case NetworkOk():
                                            pass
                                        case _ as unreachable:
                                            assert_never(unreachable)
                                    runtime.diagnostic("coastal_hidden_hud_stuck", "主界面工具栏持续被未知界面遮挡")
                                    recovered = recover_unknown_fishing_overlay(
                                        runtime, rechk,
                                        is_blocked=lambda img: not (
                                            is_idle_hud(fishing_vision, img)
                                            or is_cast_line_active(fishing_vision, img)
                                        ),
                                    )
                                    if runtime.stopped:
                                        return False
                                    if not recovered:
                                        overlay_blocked = True
                                        stop_reason = "页面被阻挡,无法继续运行"
                                        runtime.log(stop_reason)
                                        break
                                    hidden_hud_miss_streak = 0
                                    hidden_hud_diag_logged = False
                                    prev_motion_frame = None
                                    stall_grace_until = task_time.monotonic() + 2.5
                                    runtime.log("界面已恢复，继续海岸巡逻。", detail=True)
                                    continue
                                runtime.sleep(0.25)
                                continue
                            hidden_hud_miss_streak = 0
                            retract_attempts += 1
                            runtime.log("检测到鱼线仍处于抛出状态，先自动收竿再继续巡逻。", detail=True)
                            retracted = retract_cast_and_wait(
                                runtime, adapter, fishing_vision, timeout_s=2.6, retries=1
                            )
                            if retracted:
                                retract_attempts = 0
                            elif retract_attempts >= 2:
                                # If clicking still didn't restore the idle HUD (e.g. cast animation
                                # just landed or UI momentarily hid HUD), pause briefly then allow retry
                                # instead of deadlocking forever.
                                runtime.sleep(1.2)
                                retract_attempts = 0
                            prev_motion_frame = None
                            stall_ticks = 0
                            fish_confirm_streak = 0
                            continue
                else:
                    retract_attempts = 0
                    hidden_hud_miss_streak = 0
                    hidden_hud_diag_logged = False

                # 4. Pre-patrol zero-hunger check.
                if not patrol_only:
                    stamina = ensure_stamina(
                        runtime,
                        adapter,
                        food_vision,
                        frame,
                        auto_eat=auto_eat,
                        mode=_COASTAL_MODE_CONFIG,
                        cast_strategy_key=cast_strategy.key,
                        eat_metrics=eat_metrics,
                        fishing_vision=fishing_vision,
                        dialogue_detector=detector,
                    )
                    frame = stamina.frame
                    if isinstance(stamina, StaminaExhausted):
                        stop_reason = stamina.stop_reason
                        stamina_stopped = not runtime.stopped
                        walking = False
                        break
                    # `ensure_stamina` 内部一旦调用过 `adapter.release()`（即便取消「还不是很饿」返回 eats_added==0），
                    # 必须同步将 `walking` 置 False，防止外层误以为仍在按住前进键导致状态失步。
                    if stamina.released:
                        walking = False
                    eats += stamina.eats_added
                    if stamina.eats_added > 0:
                        walking = False
                        prev_motion_frame = None
                        place_history.clear()
                        place_warned = False
                        stall_ticks = 0
                        # Allow eating animation and hunger number refresh to settle cleanly before
                        # checking for lingering casts or walking stall.
                        stall_grace_until = task_time.monotonic() + 3.2
                        if fishing_vision.tool_tab_ready or fishing_vision.rod_action_ready:
                            eat_settle_until = task_time.monotonic() + 1.8
                            with timed("eat"):
                                while task_time.monotonic() < eat_settle_until and not runtime.stopped:
                                    if is_idle_hud(fishing_vision, frame):
                                        break
                                    runtime.sleep(0.15)
                                    frame = runtime.capture()
                        continue

                if (not patrol_only and not contour_pier_active and not pier_seen_ticks
                        and star_orders.pending() and is_idle_hud(fishing_vision, frame)):
                    _sync_sprint(frame, now, want=False)
                    _stop_walking()
                    adapter.release()
                    if star_orders.check(runtime, lambda img: is_idle_hud(fishing_vision, img), _footprints_account_key()):
                        pitch_to_top_down(runtime, adapter, _COASTAL_MODE_CONFIG, steps=3, dy_step=160)
                        prev_motion_frame = None
                        place_history.clear()
                        place_warned = False
                        last_loop_at = task_time.monotonic()
                        last_pitch_keep_at = last_loop_at
                        stall_grace_until = last_loop_at + 2.5
                    continue

                # 4.5 Scheduled daily Footprints batch claim at a safe patrol idle boundary
                #     (never interrupts active casting/reeling or pier bypass).
                if (
                    not patrol_only
                    and not contour_pier_active
                    and footprints_vision is not None
                    and footprints_vision.ready
                    and is_scheduled_footprints_claim_due(
                        footprints_state,
                        now_fn=lambda: now,
                        account_key=_footprints_account_key(),
                    )
                ):
                    _sync_sprint(frame, now, want=False)
                    _stop_walking()
                    fp_res = maybe_claim_hud_footprints(
                        runtime,
                        frame,
                        footprints_vision,
                        footprints_state,
                        adapter=adapter,
                        now_fn=task_time.monotonic,
                        account_key=_footprints_account_key(),
                    )
                    if runtime.stopped:
                        return False
                    if fp_res.reason == "order_pending" and not pier_seen_ticks and is_idle_hud(fishing_vision, frame):
                        runtime.sleep(0.2)
                        continue
                    if fp_res.triggered:
                        pitch_to_top_down(runtime, adapter, _COASTAL_MODE_CONFIG, steps=3, dy_step=160)
                        prev_motion_frame = None
                        place_history.clear()
                        place_warned = False
                        last_loop_at = task_time.monotonic()
                        last_pitch_keep_at = last_loop_at
                        stall_grace_until = last_loop_at + 2.5
                        continue

                # 5. Non-blocking periodic downward pitch keep-down (never stops walking or loops on bright surf foam).
                if now - last_pitch_keep_at >= 6.0:
                    _nav_ctrl.relative_camera(runtime.controller, 0, 120)
                    last_pitch_keep_at = now

                ocean, pier_mask = segment_coastal_scene(frame, tracker=adaptive_tracker, **_hs_kwargs(horizontal_scale_of(runtime)))
                if adaptive_tracker.last_ocean_mode == "ema_tracked" and adaptive_tracker.fallback_streak == 1:
                    runtime.log(
                        f"当前海面处于光照过渡带，已切换跨帧 EMA 连续追踪（V≈{adaptive_tracker.ema_v:.0f}）。",
                        detail=True,
                    )
                sampler.maybe_capture_lighting_shift(frame)

                # 6. Scan open ocean for castable fish shadows (skipped in patrol-only test mode).
                raw_fishes: list[FishShadow] = []
                castable: list[FishShadow] = []
                if stats_tracker is not None:
                    if not runtime.stopped:
                        stop_ctrl.patrol()
                    raw_fishes = (
                        detect_fish_shadows(
                            frame,
                            ocean_mask=ocean,
                            max_y=COASTAL_FISH_MAX_Y,
                            tracker=adaptive_tracker,
                            pier_mask=pier_mask,
                            **_hs_kwargs(horizontal_scale_of(runtime)),
                        )
                        if now >= skip_fish_until
                        else []
                    )
                    fishes = select_fish_shadows(raw_fishes, target_quality=target_quality)
                    castable = [
                        f
                        for f in fishes
                        if 130.0 <= f.cy <= COASTAL_FISH_MAX_Y and f.dist_to_player <= 515.0
                    ]
                    if range_retry is not None:
                        if range_retry.expired(walk_clock.elapsed, now):
                            runtime.log("沿岸未能靠近原鱼影，结束本次越界追踪。", detail=True)
                            range_retry = None
                            skip_fish_until = now + _cancel_fish_cooldown_s("out_of_range")
                            fish_confirm_streak = 0
                            fish_miss_grace = 0
                            castable = []
                        else:
                            closer = range_retry.observe(castable, walk_clock.elapsed)
                            castable = [closer] if closer is not None else []
                    video_annotations.publish_fish(raw_fishes, castable[0] if castable else None, eligible=castable)
                    if castable:
                        video_annotations.publish("path", ())
                        _sync_sprint(frame, now, want=False)
                        best_fish = castable[0]
                        debug_hud.update_fishing(
                            mode="coastal",
                            phase="fish_spotted",
                            phase_label="发现鱼影",
                            detail=f"候选鱼影 ({int(best_fish.cx)},{int(best_fish.cy)}) 距 {int(best_fish.dist_to_player)}px · 确认 {fish_confirm_streak + 1}/2",
                            cast_no=casts,
                            catches=catches,
                            clear_timer=True,
                            fish_shadow={
                                "state": "spotted",
                                "x": int(best_fish.cx),
                                "y": int(best_fish.cy),
                                "dist_px": round(float(best_fish.dist_to_player), 1),
                                "area_px": int(best_fish.area_px),
                                "is_gold": bool(best_fish.is_gold),
                                "source": str(best_fish.source),
                                "retreat_reason": None,
                            },
                        )
                        # If fish is still far ahead near top of screen, keep walking closer first.
                        if best_fish.cy >= 180.0 or best_fish.dist_to_player <= 400.0:
                            fish_miss_grace = 0
                            fish_confirm_streak += 1
                            if fish_confirm_streak == 1:
                                # Stop walking on the first close sighting so momentum & steering
                                # don't carry the player past the fish before frame 2 confirms it.
                                if walking and (best_fish.cy >= 230.0 or best_fish.dist_to_player <= 400.0):
                                    adapter._up(fwd_b)
                                    walking = False
                                    runtime.sleep(0.08)
                                    continue
                            if fish_confirm_streak >= 2:
                                fish_confirm_streak = 0
                                fish_miss_grace = 0
                                if walking:
                                    adapter._up(fwd_b)
                                    walking = False

                                if _timed_stop_pending():
                                    continue
                                debug_hud.update_fishing(
                                    mode="coastal",
                                    phase="verifying_fish",
                                    phase_label="鱼影多视角复核",
                                    detail=f"复核目标 ({int(best_fish.cx)},{int(best_fish.cy)}) 面积 {best_fish.area_px}",
                                    fish_shadow={"state": "verifying", "retreat_reason": None},
                                    force=True,
                                )
                                with timed("verify"):
                                    verified_fish, verify_yaw = self._verify_fish_multi_angle(
                                        runtime,
                                        adapter,
                                        ocean_side,
                                        best_fish,
                                        target_quality=target_quality,
                                        tracker=adaptive_tracker,
                                    )
                                if runtime.stopped:
                                    return False
                                if _timed_stop_pending():
                                    continue
                                verify_note = adaptive_tracker.record_verify_result(
                                    verified=verified_fish is not None,
                                    candidate=best_fish,
                                    now=task_time.monotonic(),
                                )
                                if verify_note:
                                    runtime.log(verify_note, detail=True)
                                if verified_fish is None:
                                    rejected_verify_count += 1
                                    verify_reject_total += 1
                                    runtime.log("换视角二次确认未见符合条件的鱼影（疑似水面反光或目标游走），继续沿海岸巡逻。", detail=True)
                                    skip_fish_until = task_time.monotonic() + 0.55
                                    debug_hud.update_fishing(
                                        mode="coastal",
                                        phase="retreating",
                                        phase_label="丢失鱼影回退",
                                        detail=f"多视角复核未命中（累计 {rejected_verify_count} 次），冷却 0.55s 后继续巡逻",
                                        fish_shadow={
                                            "state": "lost",
                                            "retreat_reason": "多视角复核未命中",
                                            "cooldown_s": 0.55,
                                        },
                                        force=True,
                                    )
                                    prev_motion_frame = None
                                    continue
                                patrol_target = best_fish
                                retrying_range = range_retry is not None
                                if retrying_range:
                                    runtime.log("沿岸巡逻已靠近原鱼影，复核通过，补抛一次。", detail=True)
                                    range_retry = None
                                best_fish = verified_fish
                                last_fish_seen_at = task_time.monotonic()
                                last_no_fish_hint_at = last_fish_seen_at
                                rejected_verify_count = 0
                                pre_aim_frame = runtime.capture()
                                if best_fish.is_gold:
                                    gold_meta = {
                                        "frame_kind": "pre_aim",
                                        "target_xy": [round(float(best_fish.cx), 1), round(float(best_fish.cy), 1)],
                                        "box": [int(v) for v in best_fish.box],
                                        "source": str(best_fish.source),
                                        "is_gold": True,
                                        "ocean_side": ocean_side,
                                    }
                                    if best_fish.source in ("ai_fish", "ai_gold"):
                                        gold_meta["ai_conf"] = round(float(best_fish.peak_contrast) / 100.0, 3)
                                    sampler.submit(pre_aim_frame, "gold_fish", meta=gold_meta, priority=True)

                                gold_tag = "金边高品质" if best_fish.is_gold else ""
                                runtime.log(
                                    f"多视角确认{gold_tag}鱼影（位置 {int(best_fish.cx)},{int(best_fish.cy)}，面积 {best_fish.area_px}），开始闭环瞄准抛竿。",
                                    detail=True,
                                )
                                debug_hud.update_fishing(
                                    mode="coastal",
                                    phase="aiming",
                                    phase_label="鱼影捕获 · 闭环瞄准",
                                    detail=f"锁定{gold_tag}鱼影 ({int(best_fish.cx)},{int(best_fish.cy)}) 面积 {best_fish.area_px}",
                                    cast_no=casts + 1,
                                    catches=catches,
                                    fish_shadow={
                                        "state": "locked",
                                        "x": int(best_fish.cx),
                                        "y": int(best_fish.cy),
                                        "dist_px": round(float(best_fish.dist_to_player), 1),
                                        "area_px": int(best_fish.area_px),
                                        "is_gold": bool(best_fish.is_gold),
                                        "source": str(best_fish.source),
                                        "retreat_reason": None,
                                        "cooldown_s": 0.0,
                                    },
                                    force=True,
                                )
                                exhausted_recoveries = 0
                                recast_used = retrying_range
                                aim_res: AimResult | None = None
                                aim_extra_meta: dict[str, str] = {}
                                loop_outcome: CastReelOutcome | _AimCancelled | _CastLoopStop | _CastTargetLost
                                while True:
                                    if _timed_stop_pending():
                                        loop_outcome = CastDurationReached()
                                        break
                                    if last_catch_at is not None:
                                        post_catch_wait_total += max(
                                            0.0, task_time.monotonic() - last_catch_at
                                        )
                                        post_catch_wait_count += 1
                                        last_catch_at = None
                                    if cast_strategy.key == "flick_cast":
                                        adaptive_tracker.begin_flick(runtime, "coastal")
                                    with timed("cast"):
                                        _aim_t0 = task_time.monotonic()
                                        try:
                                            if cast_strategy.aim_engine == "independent":
                                                from obsyc.agent.cast_aim_entry import aim_and_cast_reticle_v2

                                                aim_res = aim_and_cast_reticle_v2(
                                                    runtime,
                                                    adapter,
                                                    coastal_vision,
                                                    fishing_vision,
                                                    mode="strict",
                                                    initial_target=best_fish,
                                                    ocean_side=ocean_side,
                                                    target_quality=target_quality,
                                                    abort_check=lambda _frame, _ret: stop_ctrl.timed_stop(),
                                                    verify_fish_before_release=cast_strategy.verify_fish_before_release,
                                                    predictive_lead=cast_strategy.predictive_lead,
                                                    direct_first_move=cast_strategy.direct_first_move,
                                                    calibration_mode="coastal",
                                                    session_tracker=independent_tracker,
                                                    adaptive_predict=adaptive_predict,
                                                    horizontal_scale=horizontal_scale_of(runtime),
                                                )
                                            else:
                                                aim_res = aim_and_cast_reticle(
                                                    runtime,
                                                    adapter,
                                                    coastal_vision,
                                                    fishing_vision,
                                                    mode="strict",
                                                    initial_target=best_fish,
                                                    ocean_side=ocean_side,
                                                    target_quality=target_quality,
                                                    tracker=adaptive_tracker,
                                                    abort_check=lambda _frame, _ret: stop_ctrl.timed_stop(),
                                                    verify_fish_before_release=cast_strategy.verify_fish_before_release,
                                                    predictive_lead=cast_strategy.predictive_lead,
                                                    motion_lead=motion_lead,
                                                    adaptive_mode="coastal" if cast_strategy.key == "adaptive_flick" else None,
                                                    direct_first_move=cast_strategy.direct_first_move,
                                                    **_hs_kwargs(horizontal_scale_of(runtime)),
                                                )
                                        finally:
                                            aim_s += max(0.0, task_time.monotonic() - _aim_t0)
                                    if cast_strategy.key == "flick_cast":
                                        adaptive_tracker.finish_flick(runtime, aim_res)
                                    if aim_res.status == "stopped" or runtime.stopped:
                                        return False
                                    if aim_res.status == "cancelled" and aim_res.cancel_reason in ("duration_reached", "no_catch_reached"):
                                        loop_outcome = CastDurationReached()
                                        break
                                    if aim_res.status == "cancelled":
                                        loop_outcome = _AimCancelled()
                                    elif aim_res.status == "stamina":
                                        loop_outcome = CastStamina(frame=aim_res.frame)
                                    else:
                                        loop_outcome = self._finish_cast_and_reel(
                                            runtime,
                                            adapter,
                                            fishing_vision,
                                            detector,
                                            food_vision,
                                            bite_timeout=bite_timeout,
                                            reel_timeout=reel_timeout,
                                            record_harvest=record_harvest,
                                            cast_idx=casts + 1,
                                            screenshot_dir=screenshot_dir,
                                            mask_screenshot_uid=mask_screenshot_uid,
                                            drop_xy=aim_res.drop_xy,
                                            tracker=adaptive_tracker,
                                            detect_reticle=(
                                                (lambda img: detect_runtime_reticle(coastal_vision, runtime, img))
                                                if coastal_vision.reticle_ready
                                                else None
                                            ),
                                            duration_expired_fn=_timed_stop_pending,
                                            network_guard=network_guard,
                                        )
                                    if isinstance(loop_outcome, (CastDurationReached, CastNetworkFailed, CastNetworkRecovered)):
                                        break
                                    if isinstance(loop_outcome, CastStamina):
                                        if _timed_stop_pending():
                                            loop_outcome = CastDurationReached()
                                            break
                                        with timed("eat"):
                                            eat_res = try_fallback_eat(
                                                runtime,
                                                food_vision,
                                                loop_outcome.frame if loop_outcome.frame is not None else frame,
                                                auto_eat=auto_eat,
                                                exhausted_recoveries=exhausted_recoveries,
                                                reason="抛竿时检测到角色没有力气",
                                                mode=_COASTAL_MODE_CONFIG,
                                                cast_strategy_key=cast_strategy.key,
                                                eat_metrics=eat_metrics,
                                                fishing_vision=fishing_vision,
                                                adapter=adapter,
                                                dialogue_detector=detector,
                                            )
                                        exhausted_recoveries = eat_res.next_recoveries
                                        if isinstance(eat_res, FallbackEatStopped) or runtime.stopped:
                                            return False
                                        if isinstance(eat_res, (FallbackEatUnconfirmed, FallbackEatBlocked)):
                                            loop_outcome = _CastLoopStop(eat_res.stop_reason)
                                            break
                                        eats += eat_res.eaten
                                        runtime.log("体力已恢复，原地重新确认刚才的鱼影。", detail=True)
                                        refreshed = reacquire_nearby_fish(runtime, best_fish, retry_candidates)
                                        if refreshed is None:
                                            loop_outcome = _CastTargetLost()
                                            break
                                    else:
                                        if not isinstance(loop_outcome, _AimCancelled):
                                            casts += 1
                                        # Close the moving-speed learning loop.
                                        # Coastal CastEscaped only proves that no fish
                                        # was detected outside the bobber radius; it is
                                        # not positive proof that a tracked fish moved
                                        # away.  Only real catches train here; confirmed
                                        # detected escapes train in inland_lake_fishing.
                                        if independent_tracker is not None:
                                            if isinstance(loop_outcome, CastCaught):
                                                promoted = independent_tracker.confirm_cast_caught()
                                                if promoted is not None:
                                                    runtime.log(
                                                        "移动抛竿速度档自学习：实际钓获，"
                                                        "直接档≤"
                                                        f"{independent_tracker.moving_speed_range.direct_max_speed_px_s:.0f}px/s，"
                                                        "预判档≤"
                                                        f"{independent_tracker.moving_speed_range.predict_max_speed_px_s:.0f}px/s。",
                                                        detail=True,
                                                    )
                                            else:
                                                independent_tracker.clear_release_attempt()
                                        if isinstance(loop_outcome, CastStopped) or (runtime.stopped and not isinstance(loop_outcome, CastCaught)):
                                            return False
                                        aim_extra_meta = {
                                            "target_quality": target_quality,
                                            "cast_strategy": cast_strategy.key,
                                            "ocean_side": ocean_side,
                                            "ocean_mode": adaptive_tracker.last_ocean_mode,
                                        }
                                        if isinstance(loop_outcome, CastCaught) and (loop_outcome.stopped or runtime.stopped):
                                            break
                                        adapt_note = adaptive_tracker.record_aim_outcome(
                                            aim_res,
                                            candidate=best_fish,
                                            now=task_time.monotonic(),
                                        )
                                        if adapt_note:
                                            runtime.log(adapt_note, detail=True)
                                        if (
                                            recast_used
                                            or not isinstance(loop_outcome, (CastEscaped, CastMiss))
                                            or loop_outcome.frame is None
                                            or _timed_stop_pending()
                                        ):
                                            break
                                        refreshed = reacquire_nearby_fish(
                                            runtime, best_fish, retry_candidates,
                                            first_frame=loop_outcome.frame, search_radius_px=RECAST_SEARCH_RADIUS_PX,
                                        )
                                        if refreshed is None:
                                            break
                                        recast_used = True
                                        bite_tag = "escaped" if isinstance(loop_outcome, CastEscaped) else "miss"
                                        if isinstance(loop_outcome, CastEscaped):
                                            escaped += 1
                                        else:
                                            misses += 1
                                            if isinstance(loop_outcome, CastMiss) and loop_outcome.after_bite:
                                                hooked_lost += 1
                                            else:
                                                empty_casts += 1
                                        _save_cast_progress(stats_tracker)
                                        submit_aim_samples(
                                            sampler,
                                            aim_res,
                                            pre_aim_frame=pre_aim_frame,
                                            target=best_fish,
                                            bite_outcome=bite_tag,
                                            extra_meta=aim_extra_meta,
                                        )
                                        runtime.log(f"第 {casts} 竿收竿后重新找到附近鱼影，原地补抛。", detail=True)
                                    best_fish, pre_aim_frame = refreshed

                                last_bag_check_at = 0.0
                                prev_motion_frame = None
                                place_history.clear()
                                place_warned = False
                                stall_ticks = 0
                                lost_coast_ticks = 0
                                if isinstance(loop_outcome, CastStopped) or (runtime.stopped and not isinstance(loop_outcome, CastCaught)):
                                    return False
                                if isinstance(loop_outcome, CastNetworkFailed):
                                    network_error_reason = loop_outcome.message or "网络断线重连失败"
                                    stop_reason = network_error_reason
                                    break
                                if isinstance(loop_outcome, CastNetworkRecovered):
                                    if not patrol_only and not ensure_fishing_rod_equipped(runtime, adapter, fishing_vision):
                                        return False
                                    pitch_to_top_down(runtime, adapter, _COASTAL_MODE_CONFIG, steps=6, dy_step=200)
                                    retract_attempts = 0
                                    hidden_hud_miss_streak = 0
                                    hidden_hud_diag_logged = False
                                    _reset_contour_pier_state()
                                    stall_grace_until = task_time.monotonic() + 2.5
                                    continue
                                if isinstance(loop_outcome, CastDurationReached):
                                    # Dispatch either deadline at the top of the patrol loop.
                                    continue
                                if isinstance(loop_outcome, (_CastLoopStop, _CastTargetLost)):
                                    if verify_yaw:
                                        _nav_ctrl.relative_camera(runtime.controller, -verify_yaw, 0)
                                        runtime.sleep(0.08)
                                    if isinstance(loop_outcome, _CastLoopStop):
                                        stop_reason = loop_outcome.stop_reason
                                        stamina_stopped = not runtime.stopped
                                        break
                                    runtime.log("进食后附近未找到原鱼影，继续沿岸搜索。", detail=True)
                                    stall_grace_until = task_time.monotonic() + 2.5
                                    continue
                                if aim_res is None:
                                    continue
                                if aim_res.status != "hit_cast":
                                    submit_aim_samples(
                                        sampler,
                                        aim_res,
                                        pre_aim_frame=pre_aim_frame,
                                        target=best_fish,
                                        extra_meta=aim_extra_meta,
                                        collect_out_of_range=True,
                                    )
                                if isinstance(loop_outcome, _AimCancelled):
                                    aim_cancels += 1
                                    cancel_reason_str = str(aim_res.cancel_reason or "timeout")
                                    cancel_reasons[cancel_reason_str] += 1
                                    if verify_yaw:
                                        _nav_ctrl.relative_camera(runtime.controller, -verify_yaw, 0)
                                        runtime.sleep(0.08)
                                    if cancel_reason_str == "out_of_range" and not recast_used:
                                        range_retry = RouteRecast(patrol_target, walk_clock.elapsed, task_time.monotonic())
                                        runtime.log("抛竿越界，继续沿岸巡逻，靠近原鱼影后再试。", detail=True)
                                        continue
                                    # Resume scanning quickly after transient reticle loss; walk past
                                    # confirmed static misses or unreachable targets before re-attempting.
                                    cd_s = _cancel_fish_cooldown_s(aim_res.cancel_reason)
                                    skip_fish_until = task_time.monotonic() + cd_s
                                    debug_hud.update_fishing(
                                        mode="coastal",
                                        phase="retreating",
                                        phase_label="瞄准取消 · 回退重寻",
                                        detail=f"取消原因: {cancel_reason_str} · 冷却 {cd_s:.1f}s",
                                        clear_timer=True,
                                        fish_shadow={
                                            "state": "retreating",
                                            "retreat_reason": cancel_reason_str,
                                            "cooldown_s": cd_s,
                                        },
                                        force=True,
                                    )
                                    continue

                                if isinstance(loop_outcome, CastCaught):
                                    submit_aim_samples(
                                        sampler,
                                        aim_res,
                                        pre_aim_frame=pre_aim_frame,
                                        target=best_fish,
                                        bite_outcome="caught",
                                        catch_name=loop_outcome.name,
                                        catch_rarity=loop_outcome.rarity,
                                        catch_badge_bgr=loop_outcome.badge_bgr,
                                        extra_meta=aim_extra_meta,
                                    )
                                    catches += 1
                                    last_catch_at = task_time.monotonic()
                                    if record_harvest and loop_outcome.name:
                                        harvest_counts[loop_outcome.name] += 1
                                    stop_ctrl.note_catch()
                                    recovery_used_since_catch = False
                                    if best_fish.is_gold:
                                        gold_catches += 1
                                    stats_tracker.note_catch_rarity(loop_outcome.name, loop_outcome.rarity)
                                    if loop_outcome.is_radiant:
                                        stats_tracker.note_catch_radiant(loop_outcome.name)
                                    if loop_outcome.is_new:
                                        stats_tracker.note_new_catch()
                                    stats_tracker.note_last_catch(
                                        loop_outcome.name,
                                        rarity=loop_outcome.rarity,
                                        is_radiant=loop_outcome.is_radiant,
                                        cast_no=casts,
                                    )
                                elif isinstance(loop_outcome, CastEscaped):
                                    submit_aim_samples(
                                        sampler,
                                        aim_res,
                                        pre_aim_frame=pre_aim_frame,
                                        target=best_fish,
                                        bite_outcome="escaped",
                                        extra_meta=aim_extra_meta,
                                    )
                                    escaped += 1
                                    # Fish swam away: brief cooldown so if it is still nearby we can re-aim quickly.
                                    skip_fish_until = task_time.monotonic() + 0.45
                                else:
                                    submit_aim_samples(
                                        sampler,
                                        aim_res,
                                        pre_aim_frame=pre_aim_frame,
                                        target=best_fish,
                                        bite_outcome="miss",
                                        extra_meta=aim_extra_meta,
                                    )
                                    misses += 1
                                    if isinstance(loop_outcome, CastMiss) and loop_outcome.after_bite:
                                        hooked_lost += 1
                                    else:
                                        empty_casts += 1
                                    skip_fish_until = task_time.monotonic() + 1.8

                                _save_cast_progress(
                                    stats_tracker, loop_outcome.timing if isinstance(loop_outcome, CastCaught) else None,
                                )
                                if isinstance(loop_outcome, CastCaught) and (loop_outcome.stopped or runtime.stopped):
                                    stop_reason = "手动停止"
                                    return False
                                if _timed_stop_pending() or stop_ctrl.catch_reason(catches) is not None:
                                    continue
                                # Restore coastline yaw & top-down pitch after catch animation before resuming patrol.
                                runtime.sleep(0.45)
                                if verify_yaw:
                                    _nav_ctrl.relative_camera(runtime.controller, -verify_yaw, 0)
                                    runtime.sleep(0.08)
                                pitch_to_top_down(runtime, adapter, _COASTAL_MODE_CONFIG, steps=3, dy_step=160)
                                if (
                                    isinstance(loop_outcome, CastCaught)
                                    and footprints_vision is not None
                                    and not runtime.stopped
                                ):
                                    fp_res = maybe_claim_hud_footprints(
                                        runtime,
                                        runtime.capture(),
                                        footprints_vision,
                                        footprints_state,
                                        adapter=adapter,
                                        now_fn=task_time.monotonic,
                                        account_key=_footprints_account_key(),
                                    )
                                    if fp_res.triggered and not runtime.stopped:
                                        pitch_to_top_down(runtime, adapter, _COASTAL_MODE_CONFIG, steps=3, dy_step=160)
                                        prev_motion_frame = None
                                        last_loop_at = task_time.monotonic()
                                        last_pitch_keep_at = last_loop_at
                                stall_grace_until = task_time.monotonic() + 2.5
                                continue
                    else:
                        if fish_confirm_streak > 0 and fish_miss_grace < 1:
                            fish_miss_grace += 1
                        else:
                            fish_confirm_streak = 0
                            fish_miss_grace = 0

                # 6. Coastline visual-servoing steering (pure pursuit along surf/waterline boundary).
                # Extend deep-ocean mask across attached bright cool-white surf foam for steering
                # only (fish detection still uses the strict deep-water `ocean` mask) so wide sunlit
                # surf bands never steer the player into the invisible water collider.
                steer_ocean = extend_ocean_with_surf(frame, ocean, pier_mask=pier_mask, **_hs_kwargs(horizontal_scale_of(runtime)))
                coast = analyze_coastline(
                    frame,
                    ocean_side,
                    desired_offset_px=desired_offset_px,
                    ocean_mask=steer_ocean,
                )
                patrol_adapt_note = adaptive_tracker.record_patrol_tick(
                    now,
                    ocean_ratio=coast.ocean_ratio,
                    had_candidates=bool(raw_fishes) or (now < skip_fish_until),
                )
                if patrol_adapt_note:
                    runtime.log(patrol_adapt_note, detail=True)

                # Periodic actionable diagnostic hint if patrolling for a long stretch without confirming fish.
                if (not patrol_only) and (now - last_fish_seen_at) >= 45.0 and (now - last_no_fish_hint_at) >= 60.0:
                    last_no_fish_hint_at = now
                    quality_label = {
                        "all": "全部鱼影",
                        "gold_priority": "优先金边",
                        "gold_only": "仅钓金边",
                    }.get(target_quality, "全部鱼影")
                    reject_note = (
                        f"，近段二次确认过滤 {rejected_verify_count} 次"
                        if rejected_verify_count > 0
                        else ""
                    )
                    adapt_tag = adaptive_tracker.diagnostic_tag()
                    adapt_suffix = f"，{adapt_tag}" if adapt_tag else ""
                    runtime.log(
                        f"已沿海岸巡逻 {int(now - last_fish_seen_at)}s 暂未确认可抛竿鱼影"
                        f"（当前深海占比 {coast.ocean_ratio * 100:.0f}%，目标策略：{quality_label}{reject_note}{adapt_suffix}）；"
                        "如附近明显有鱼却走过，请确认已关闭 HDR/画面滤镜、将视角滚轮拉远，并确保位于海边沙滩。"
                    )
                    sampler.submit(
                        frame,
                        "lighting_shift",
                        meta={
                            "sub_event": "no_fish_patrol",
                            "frame_kind": "patrol",
                            "no_fish_s": int(now - last_fish_seen_at),
                            "ocean_ratio": round(float(coast.ocean_ratio), 3),
                            "rejected_verify": int(rejected_verify_count),
                            "target_quality": target_quality,
                            "ocean_side": ocean_side,
                        },
                        priority=True,
                    )

                @timed_fn("turn")
                def _do_turnaround(*, _streak_updated: bool = False) -> bool:
                    nonlocal walking, ocean_side, turnarounds, lost_coast_ticks, stall_ticks
                    nonlocal horizon_return_streak, horizon_return_cooldown_until
                    nonlocal turn_in_place_ticks, turn_in_place_yaw_accum, place_warned, prev_motion_frame, stall_grace_until
                    nonlocal last_turnaround_walk, quick_stall_streak
                    _reset_contour_pier_state()
                    sampler.submit(frame, "turnaround", meta={"frame_kind": "patrol", "ocean_side": ocean_side})
                    # 绕行或平滑掉头失败后可能已耗时数秒，必须抓实时画面检查是否仍在奔跑，绝不复用旧 frame。
                    _brake_live_sprint()
                    walking = False
                    if not _streak_updated:
                        quick_stall_streak = _next_quick_stall_streak(
                            walk_clock.elapsed, last_turnaround_walk, quick_stall_streak
                        )
                        last_turnaround_walk = walk_clock.elapsed
                    debug_hud.update_fishing(
                        mode="coastal",
                        phase="stall_recovery",
                        phase_label="巡逻卡路 · 掉头脱困",
                        detail=f"触发海岸掉头（连续卡路阶数 {quick_stall_streak}，累计掉头 {turnarounds + 1}）",
                        clear_timer=True,
                        patrol={
                            "ocean_side": ocean_side,
                            "sprinting": False,
                            "stall_streak": quick_stall_streak,
                            "stall_ticks": stall_ticks,
                            "recovery": f"硬掉头脱困 (阶数 {quick_stall_streak})",
                        },
                        force=True,
                    )
                    ocean_side = self._turn_around(
                        runtime,
                        adapter,
                        ocean_side,
                        desired_offset_px=desired_offset_px,
                        tracker=adaptive_tracker,
                        recovery_level=quick_stall_streak,
                    )
                    turnarounds += 1
                    lost_coast_ticks = 0
                    horizon_return_streak = 0
                    horizon_return_cooldown_until = -1e9
                    stall_ticks = 0
                    turn_in_place_ticks = 0
                    turn_in_place_yaw_accum = 0
                    place_history.clear()
                    place_warned = False
                    prev_motion_frame = None
                    stall_grace_until = task_time.monotonic() + 1.8
                    if not self._last_turnaround_found_coast and not runtime.stopped:
                        debug_hud.update_fishing(
                            mode="coastal",
                            phase="lost_coast",
                            phase_label="丢海重寻海岸",
                            detail="掉头后未见海面，执行 360° 寻海/地图返岸",
                            patrol={"recovery": "360° 寻海/返岸"},
                            force=True,
                        )
                        rec_side, rec_ok = self._reacquire_lost_coast(
                            runtime,
                            adapter,
                            ocean_side,
                            desired_offset_px=desired_offset_px,
                            tracker=adaptive_tracker,
                            allow_map_return=ever_saw_coast and (auto_recover or not legacy_steering),
                            pier_recovery=_recover_from_pier if auto_recover else None,
                            stop_pending=_timed_stop_pending,
                        )
                        if rec_ok and rec_side is not None:
                            ocean_side = rec_side
                            quick_stall_streak = 0
                            stall_grace_until = task_time.monotonic() + 2.0
                            return True
                        if not stop_reason and _timed_stop_pending():
                            return True  # Let the patrol loop dispatch the timeout.
                        if not runtime.stopped and not stop_reason:
                            sampler.submit(
                                frame,
                                "ocean_not_found",
                                meta={"sub_event": "lost_coast_abort", "frame_kind": "patrol", "ocean_side": ocean_side},
                                priority=True,
                            )
                            _abort_coast_search("掉头后视野内仍未重新发现海面，海岸巡逻安全停止，避免在障碍物处卡住。")
                        return False
                    return True

                @timed_fn("turn")
                def _turn_with_smooth_fallback(
                    *,
                    backoff_s: float = _SMOOTH_TURN_BACKOFF_S,
                    label: str = "海岸尽头障碍",
                ) -> bool:
                    nonlocal walking, ocean_side, turnarounds, lost_coast_ticks, stall_ticks
                    nonlocal horizon_return_streak, horizon_return_cooldown_until
                    nonlocal turn_in_place_ticks, turn_in_place_yaw_accum, place_warned, prev_motion_frame
                    nonlocal stall_grace_until, last_turnaround_walk, quick_stall_streak
                    _reset_contour_pier_state()
                    if _timed_stop_pending():
                        return True
                    if legacy_steering:
                        return _do_turnaround()
                    _brake_live_sprint()
                    if walking:
                        adapter._up(fwd_b)
                        walking = False
                    turn_in_place_ticks = 0
                    turn_in_place_yaw_accum = 0
                    debug_hud.update_fishing(
                        mode="coastal",
                        phase="stall_recovery",
                        phase_label="巡逻卡路 · 平滑掉头",
                        detail=f"{label} · 倒退并平滑掉头（连续卡路阶数 {quick_stall_streak}）",
                        clear_timer=True,
                        patrol={
                            "ocean_side": ocean_side,
                            "sprinting": False,
                            "stall_streak": quick_stall_streak,
                            "recovery": f"平滑掉头 ({label})",
                        },
                        force=True,
                    )
                    outcome, new_side, next_streak = self._try_smooth_turn_with_streak(
                        runtime,
                        adapter,
                        ocean_side,
                        desired_offset_px=desired_offset_px,
                        walk_time=walk_clock.elapsed,
                        last_turnaround_walk=last_turnaround_walk,
                        quick_stall_streak=quick_stall_streak,
                        tracker=adaptive_tracker,
                        backoff_s=backoff_s,
                        label=label,
                    )
                    if outcome == "stopped" or runtime.stopped:
                        return False
                    quick_stall_streak = next_streak
                    last_turnaround_walk = walk_clock.elapsed
                    if outcome == "smooth_turned":
                        sampler.submit(
                            frame,
                            "turnaround",
                            meta={"sub_event": "smooth_turn", "frame_kind": "patrol", "ocean_side": ocean_side},
                        )
                        ocean_side = new_side
                        turnarounds += 1
                        lost_coast_ticks = 0
                        horizon_return_streak = 0
                        horizon_return_cooldown_until = -1e9
                        stall_ticks = 0
                        place_history.clear()
                        place_warned = False
                        prev_motion_frame = None
                        stall_grace_until = task_time.monotonic() + 2.0
                        return True
                    return _do_turnaround(_streak_updated=True)

                # 6.5. Proactive wooden-pier bypass: steer inland around approaching piers before bumping & stalling.
                # Enabled in both legacy and 2D contour modes so raised wooden piers/stairs/posts are bypassed
                # cleanly inland instead of hugging the L-shaped stair corner too tightly.
                pier_state = analyze_pier_obstacle(pier_mask)
                pier_triggers_bypass = isinstance(pier_state, PierDetected) and pier_state.triggers_bypass
                if pier_shuttle_test and not pier_triggers_bypass:
                    if shuttle_turn_at_walk is not None and walk_clock.elapsed >= shuttle_turn_at_walk:
                        shuttle_turn_at_walk = None
                        _sync_sprint(frame, now, want=False)
                        if walking:
                            adapter._up(fwd_b)
                            walking = False
                        # Intentional test shuttle turnaround is not a repeated dead-end stall.
                        last_turnaround_walk = -999.0
                        quick_stall_streak = 0
                        runtime.log("已驶离木码头一段距离，自动平滑掉头折返准备下一轮绕码头测试……")
                        if not _turn_with_smooth_fallback(
                            backoff_s=0.0,
                            label="往返测试折返点",
                        ):
                            break
                        pier_bypass_cooldown_until = 0.0
                        quick_stall_streak = 0
                        continue
                    if (
                        not shuttle_initial_flip_done
                        and not contour_pier_active
                        and (pier_bypasses + pier_shuttle_blocked) == 0
                        and shuttle_turn_at_walk is None
                        and walk_clock.elapsed >= 12.0
                    ):
                        shuttle_initial_flip_done = True
                        _sync_sprint(frame, now, want=False)
                        if walking:
                            adapter._up(fwd_b)
                            walking = False
                        last_turnaround_walk = -999.0
                        quick_stall_streak = 0
                        runtime.log("开局 12s 内未遇到木码头，自动掉头沿反方向寻找木码头……")
                        if not _turn_with_smooth_fallback(
                            backoff_s=0.0,
                            label="开局寻码头折返",
                        ):
                            break
                        pier_bypass_cooldown_until = 0.0
                        quick_stall_streak = 0
                        continue
                has_visible_pier = isinstance(pier_state, PierDetected)
                effective_pier_mask = pier_mask if has_visible_pier else None
                effective_has_pier = has_visible_pier
                if unified_pier_contour:
                    # 统一 2D 绿线贴边绕码头：把整体外扩后的木码头直接并入海岸等高线，保持与海岸一致的走线与转视角。
                    # 仅在脚底紧邻区域（±50px）真正大面积踩上木板时才触发退桥，避免用宽幅 near_feet_px（±166px）在安全贴边时误判。
                    feet_on_pier_ratio = (
                        float(np.mean(pier_mask[390:460, 590:690] > 0))
                        if (pier_mask is not None and pier_mask.shape[0] >= 460 and pier_mask.shape[1] >= 690)
                        else 0.0
                    )
                    if feet_on_pier_ratio >= 0.55:
                        _sync_sprint(frame, now, want=False)
                        _stop_walking()
                        pier_deck_backoff_streak += 1
                        if pier_deck_backoff_streak >= 3:
                            runtime.log(
                                f"连续 {pier_deck_backoff_streak} 次脚底仍位于码头桥面（占比 {feet_on_pier_ratio * 100:.0f}%），"
                                "改由安全掉头脱困。",
                                detail=True,
                            )
                            if not _turn_with_smooth_fallback(label="码头桥面脱困"):
                                break
                            continue
                        runtime.log(
                            f"检测到脚底已踩上码头桥面（脚下木板占比 {feet_on_pier_ratio * 100:.0f}%，"
                            f"第 {pier_deck_backoff_streak}/2 次），先直退下桥再继续沿绿线绕行。",
                            detail=True,
                        )
                        back_b = adapter.bindings.get("backward")
                        t_b0 = task_time.monotonic()
                        adapter._down(back_b)
                        try:
                            while not runtime.stopped and (task_time.monotonic() - t_b0) < 1.2:
                                runtime.sleep(0.12)
                                if runtime.stopped:
                                    break
                                _, pr_b = segment_coastal_scene(runtime.capture(), tracker=adaptive_tracker, **_hs_kwargs(horizontal_scale_of(runtime)))
                                if (
                                    pr_b is None
                                    or pr_b.shape[0] < 460
                                    or pr_b.shape[1] < 690
                                    or float(np.mean(pr_b[390:460, 590:690] > 0)) < 0.20
                                ):
                                    break
                        finally:
                            _safe_release_binding(adapter, back_b)
                        if runtime.stopped:
                            return False
                        prev_motion_frame = None
                        stall_grace_until = task_time.monotonic() + 1.2
                        continue
                    pier_deck_backoff_streak = 0
                    if (
                        (not contour_pier_active)
                        and isinstance(pier_state, PierDetected)
                        and pier_state.triggers_bypass
                        and now >= pier_bypass_cooldown_until
                    ):
                        pier_seen_ticks += 1
                        if pier_seen_ticks >= 2:
                            pier_seen_ticks = 0
                            contour_pier_active = True
                            contour_pier_started_at = now
                            contour_pier_seen_beside = False
                            runtime.log(
                                f"检测到前方木码头（前方像素 {pier_state.ahead_px // 1000}k），沿整体外扩 2D 绿线贴边转视角绕行。",
                                detail=True,
                            )
                    elif not pier_triggers_bypass:
                        pier_seen_ticks = 0
                    if contour_pier_active and isinstance(pier_state, PierDetected) and pier_state.pier_bottom_y >= 260.0:
                        contour_pier_seen_beside = True
                    # 2 帧短时防闪烁保持：仅在主动绕码头期间生效，防止极端光照下偶发漏帧导致丢海误转或切角蹭上台阶。
                    if has_visible_pier and pier_mask is not None:
                        last_pier_mask = pier_mask
                        pier_mask_hold_ticks = 2
                    elif contour_pier_active and pier_mask_hold_ticks > 0 and last_pier_mask is not None:
                        pier_mask_hold_ticks -= 1
                        effective_pier_mask = last_pier_mask
                        effective_has_pier = True
                elif (
                    isinstance(pier_state, PierDetected)
                    and pier_state.triggers_bypass
                    and now >= pier_bypass_cooldown_until
                ):
                    _sync_sprint(frame, now, want=False)
                    pier_seen_ticks += 1
                    if pier_seen_ticks >= 2:
                        pier_seen_ticks = 0
                        if walking:
                            adapter._up(fwd_b)
                            walking = False
                        runtime.log(
                            f"检测到前方木码头（前方像素 {pier_state.ahead_px // 1000}k），主动向内陆绕行避让。",
                            detail=True,
                        )
                        debug_hud.update_fishing(
                            mode="coastal",
                            phase="pier_bypass",
                            phase_label="木码头避让绕行",
                            detail=f"前方木码头 ({pier_state.ahead_px // 1000}k px)，主动向内陆绕行",
                            clear_timer=True,
                            patrol={"ocean_side": ocean_side, "sprinting": False, "recovery": "木码头内陆绕行"},
                            force=True,
                        )
                        with timed("pier"):
                            bypassed = self._bypass_pier_obstacle(
                                runtime,
                                adapter,
                                ocean_side,
                                desired_offset_px=desired_offset_px,
                                tracker=adaptive_tracker,
                                near_feet_px=pier_state.near_feet_px,
                                init_frame=frame,
                                init_ocean=ocean,
                            )
                        if runtime.stopped:
                            return False
                        if not pier_shuttle_test:
                            sampler.submit(
                                frame,
                                "turnaround",
                                meta={
                                    "sub_event": "pier_bypass_ok" if bypassed else "pier_bypass_blocked",
                                    "frame_kind": "patrol",
                                    "ocean_side": ocean_side,
                                    "pier_ahead_px": int(pier_state.ahead_px),
                                    "pier_near_px": int(pier_state.near_feet_px),
                                },
                                priority=True,
                            )
                        pier_bypass_cooldown_until = task_time.monotonic() + (4.0 if pier_shuttle_test else 10.0)
                        if bypassed:
                            pier_bypasses += 1
                            stall_ticks = 0
                            lost_coast_ticks = 0
                            horizon_return_streak = 0
                            horizon_return_cooldown_until = -1e9
                            turn_in_place_ticks = 0
                            turn_in_place_yaw_accum = 0
                            place_history.clear()
                            place_warned = False
                            prev_motion_frame = None
                            stall_grace_until = task_time.monotonic() + 2.2
                            if pier_shuttle_test:
                                mode_tag = self._last_pier_bypass_mode
                                if mode_tag == "3dof":
                                    pier_shuttle_3dof += 1
                                    mode_cn = "3-DOF 闭环"
                                elif mode_tag == "3dof_lost_fallback":
                                    pier_shuttle_fallback += 1
                                    mode_cn = "3-DOF 中途切兜底"
                                else:
                                    pier_shuttle_fallback += 1
                                    mode_cn = "普通兜底"
                                side_cn = "左侧" if ocean_side == "left" else "右侧"
                                round_no = pier_bypasses + pier_shuttle_blocked
                                shuttle_turn_at_walk = walk_clock.elapsed + shuttle_post_pass_s
                                runtime.log(
                                    f"第 {round_no} 轮绕码头成功（{mode_cn}，海面位于{side_cn}），"
                                    f"续行 {shuttle_post_pass_s:.1f}s 后自动掉头折返。"
                                )
                            else:
                                runtime.log("已绕过前方码头并回到海岸线，继续同向巡逻。", detail=True)
                            continue
                        if pier_shuttle_test:
                            pier_shuttle_blocked += 1
                            side_cn = "左侧" if ocean_side == "left" else "右侧"
                            round_no = pier_bypasses + pier_shuttle_blocked
                            shuttle_turn_at_walk = walk_clock.elapsed + shuttle_post_pass_s
                            runtime.log(
                                f"第 {round_no} 轮绕码头受阻（海面位于{side_cn}），先安全掉头并续行 {shuttle_post_pass_s:.1f}s 后再次折返测试。"
                            )
                        else:
                            runtime.log("码头内陆绕行受阻，回退为安全掉头。", detail=True)
                        if not _do_turnaround():
                            break
                        continue
                else:
                    pier_seen_ticks = 0

                contour_offset_px = max(55.0, desired_offset_px) + (
                    65.0 if now < contour_bump_boost_until else 0.0
                )
                contour_plan = (
                    plan_coastal_contour_2d(
                        steer_ocean,
                        ocean_side,
                        pier_mask=effective_pier_mask if unified_pier_contour else pier_mask,
                        desired_offset_px=contour_offset_px,
                        pier_extra_pad_px=52.0 if unified_pier_contour else 16.0,
                        allow_pier_only=unified_pier_contour,
                        lookahead_px=135.0 if (unified_pier_contour and effective_has_pier) else 165.0,
                    )
                    if (
                        use_contour_2d
                        and (coast.ocean_ratio >= 0.03 or (unified_pier_contour and effective_has_pier))
                    )
                    else None
                )
                if unified_pier_contour and contour_pier_active:
                    pier_cleared_now = (not _is_pier_in_side_front(pier_state)) and (
                        (not effective_has_pier)
                        or (isinstance(pier_state, PierDetected) and pier_state.pier_top_y >= 430.0)
                    )
                    back_on_shore_now = (
                        coast.ocean_ratio >= 0.14
                        and contour_plan is not None
                        and abs(contour_plan.bearing_deg) <= 45.0
                    )
                    if (
                        pier_cleared_now
                        and back_on_shore_now
                        and (now - contour_pier_started_at) >= 1.5
                        and (contour_pier_seen_beside or not effective_has_pier)
                    ):
                        dur = now - contour_pier_started_at
                        _reset_contour_pier_state()
                        pier_bypasses += 1
                        pier_bypass_cooldown_until = now + (4.0 if pier_shuttle_test else 10.0)
                        if pier_shuttle_test:
                            pier_shuttle_3dof += 1
                            side_cn = "左侧" if ocean_side == "left" else "右侧"
                            round_no = pier_bypasses + pier_shuttle_blocked
                            shuttle_turn_at_walk = walk_clock.elapsed + shuttle_post_pass_s
                            runtime.log(
                                f"第 {round_no} 轮绕码头成功（贴边绿线转视角，海面位于{side_cn}，耗时 {dur:.1f}s），"
                                f"续行 {shuttle_post_pass_s:.1f}s 后自动掉头折返。"
                            )
                        else:
                            runtime.log(
                                f"已沿贴边绿线绕过木码头并回到海岸线（耗时 {dur:.1f}s），继续同向巡逻。",
                                detail=True,
                            )
                steer_signal: Contour2DPlan | float | None = (
                    contour_plan if use_contour_2d else coast.steer_err_x
                )
                if (
                    coast.ocean_ratio < 0.03 and not (unified_pier_contour and effective_has_pier)
                ) or steer_signal is None:
                    _sync_sprint(frame, now, want=False)
                    if walking:
                        adapter._up(fwd_b)
                        walking = False
                    if turn_in_place_ticks >= 3 and lost_coast_ticks == 0:
                        # Already rotated ~60-80 deg seaward at a sharp corner; take at most one
                        # more gentle seaward turn before probing so we stay near ~85-90 deg.
                        lost_coast_ticks = 4
                        turn_in_place_ticks = 0
                        turn_in_place_yaw_accum = 0
                    else:
                        lost_coast_ticks += 1
                    # Wide-beach horizon return: if patrol-band ocean disappeared while clear ocean
                    # still sits directly ahead at the top of the screen, walk straight toward it
                    # first instead of yawing ~80 deg away and losing sight of the waterline.
                    if (
                        (not legacy_steering)
                        and lost_coast_ticks == 1
                        and horizon_return_streak < _HORIZON_RETURN_MAX_STREAK
                        and now >= horizon_return_cooldown_until
                        and _ahead_horizon_ocean_ratio(steer_ocean) >= 0.08
                    ):
                        horizon_return_streak += 1
                        horizon_res = self._walk_guarded(
                            runtime,
                            adapter,
                            ("forward",),
                            2.2,
                            ocean_side=ocean_side,
                            tracker=adaptive_tracker,
                            stop_on_patrol_ocean=True,
                            stop_on_front_ocean=True,
                            stop_on_pier=True,
                        )
                        if runtime.stopped:
                            return False
                        horizon_return_cooldown_until = task_time.monotonic() + _HORIZON_RETURN_COOLDOWN_S
                        if horizon_res == "ocean":
                            # Keep `lost_coast_ticks` non-zero until the next patrol tick confirms
                            # real mid-band coastline recovery; otherwise escalate cleanly instead
                            # of resetting into a ~1s horizon-return livelock.
                            turn_in_place_ticks = 0
                            turn_in_place_yaw_accum = 0
                            prev_motion_frame = None
                            stall_grace_until = task_time.monotonic() + 1.4
                            if not use_contour_2d:
                                align_inland_dx = 320 if ocean_side == "left" else -320
                                _nav_ctrl.relative_camera(runtime.controller, align_inland_dx, 0)
                                runtime.sleep(0.08)
                            runtime.log("检测到前方远处海面，已直行贴回海岸线继续巡逻。", detail=True)
                            continue
                    # Rotate up to ~80-85 deg (4 ticks x 165px; 90 deg ~= 720px) toward the
                    # expected ocean side BEFORE walking forward so 90-deg outward corners swing
                    # the coastline right back into view without walking diagonally into shallow
                    # inland shoals, and only probe seaward if open water is still out of sight.
                    if lost_coast_ticks == 5:
                        probe_res = self._walk_guarded(
                            runtime,
                            adapter,
                            ("forward",),
                            2.0,
                            ocean_side=ocean_side,
                            tracker=adaptive_tracker,
                            stop_on_patrol_ocean=True,
                            stop_on_front_ocean=True,
                        )
                        if runtime.stopped:
                            return False
                        if probe_res == "ocean":
                            turn_in_place_ticks = 0
                            turn_in_place_yaw_accum = 0
                            prev_motion_frame = None
                            stall_grace_until = task_time.monotonic() + 1.4
                            align_inland_dx = 160 if ocean_side == "left" else -160
                            _nav_ctrl.relative_camera(runtime.controller, align_inland_dx, 0)
                            runtime.sleep(0.08)
                            continue
                        if probe_res == "stalled":
                            # Blocked by an inland boulder/cliff while probing seaward -> recover now.
                            lost_coast_ticks = 7
                    if lost_coast_ticks >= 7:
                        lost_coast_ticks = 0
                        runtime.log("视野内暂未看到深海，正在原地环顾并尝试绕障返回海岸线……", detail=True)
                        debug_hud.update_fishing(
                            mode="coastal",
                            phase="lost_coast",
                            phase_label="丢海重寻海岸",
                            detail="连续 7 帧未见海面，原地 360° 环顾寻岸",
                            patrol={"ocean_ratio": round(float(coast.ocean_ratio), 3), "recovery": "360° 寻海重寻"},
                            force=True,
                        )
                        rec_side, rec_ok = self._reacquire_lost_coast(
                            runtime,
                            adapter,
                            ocean_side,
                            desired_offset_px=desired_offset_px,
                            tracker=adaptive_tracker,
                            allow_map_return=ever_saw_coast and (auto_recover or not legacy_steering),
                            pier_recovery=_recover_from_pier if auto_recover else None,
                            stop_pending=_timed_stop_pending,
                        )
                        if runtime.stopped:
                            return False
                        if rec_ok and rec_side is not None:
                            ocean_side = rec_side
                            prev_motion_frame = None
                            place_history.clear()
                            place_warned = False
                            stall_ticks = 0
                            quick_stall_streak = 0
                            horizon_return_streak = 0
                            horizon_return_cooldown_until = -1e9
                            _reset_contour_pier_state()
                            stall_grace_until = task_time.monotonic() + 2.0
                            runtime.log(
                                f"已重新找到海岸线（海面位于{'左侧' if ocean_side == 'left' else '右侧'}），继续巡逻。",
                                detail=True,
                            )
                            continue
                        if stop_reason:
                            break
                        if _timed_stop_pending():
                            continue
                        sampler.submit(
                            frame,
                            "ocean_not_found",
                            meta={"sub_event": "lost_coast_abort", "frame_kind": "patrol", "ocean_side": ocean_side},
                            priority=True,
                        )
                        _abort_coast_search("已偏离海岸较远且周围未重新发现海面，海岸巡逻安全停止，避免在障碍物处卡住。")
                        break
                    # Gently yaw in place toward the expected ocean side to re-acquire shoreline.
                    debug_hud.update_fishing(
                        mode="coastal",
                        phase="lost_coast",
                        phase_label="偏离海岸 · 转向寻海",
                        detail=f"海面占比 {coast.ocean_ratio * 100:.1f}% · 转向寻海 ({lost_coast_ticks}/7)",
                        patrol={
                            "ocean_side": ocean_side,
                            "ocean_ratio": round(float(coast.ocean_ratio), 3),
                            "sprinting": False,
                            "recovery": f"偏离寻岸 ({lost_coast_ticks}/7)",
                        },
                    )
                    search_dx = -165 if ocean_side == "left" else 165
                    _nav_ctrl.relative_camera(runtime.controller, search_dx, 0, humanize=False)
                    runtime.sleep(0.10)
                    continue
                lost_coast_ticks = 0
                if coast.ocean_ratio >= _HORIZON_RETURN_RECOVERED_OCEAN_RATIO:
                    horizon_return_streak = 0
                ever_saw_coast = True

                ahead_corridor_ratio = _ahead_corridor_water_ratio(steer_ocean)
                if isinstance(steer_signal, Contour2DPlan):
                    err_x = float(steer_signal.bearing_deg)
                    need_pivot, turning_seaward, steer_dx = _contour_2d_steer_step(
                        ocean_side,
                        err_x,
                        last_err_x,
                    )
                elif legacy_steering:
                    err_x = steer_signal
                    if coast.front_ocean_ratio >= 0.68:
                        inland_sign = 1.0 if ocean_side == "left" else -1.0
                        if err_x * inland_sign < 145.0:
                            err_x = inland_sign * max(abs(err_x), 165.0)
                    need_pivot = abs(err_x) > 215.0
                    turning_seaward = (
                        (ocean_side == "left" and err_x < -215.0)
                        or (ocean_side == "right" and err_x > 215.0)
                    )
                    if need_pivot:
                        steer_dx = int(max(-260, min(260, round(err_x * 0.50))))
                    elif abs(err_x) > 38.0:
                        gain = 0.20 if (last_err_x * err_x < 0 and abs(last_err_x) < 180.0) else 0.28
                        dx_cand = int(max(-145, min(145, round(err_x * gain))))
                        steer_dx = dx_cand if abs(dx_cand) >= 12 else 0
                    else:
                        steer_dx = 0
                else:
                    err_x = _apply_concave_bay_steering(
                        ocean_side,
                        steer_signal,
                        front_ocean_ratio=coast.front_ocean_ratio,
                        ahead_x=coast.ahead_x,
                        side_x=coast.side_x,
                        ahead_corridor_ratio=ahead_corridor_ratio,
                    )
                    need_pivot, turning_seaward, steer_dx = _patrol_steer_step(ocean_side, err_x, last_err_x)
                if need_pivot:
                    _sync_sprint(frame, now, want=False)
                    straight_patrol_ticks = 0
                    # Sharp bend (90-deg outward shoal corner / cape / bay): rotate in place first
                    # (~4-5 ticks ~= 80-95 deg) before stepping forward so outward corners re-lock
                    # onto the continuing coastline without marching diagonally off the beach.
                    if walking:
                        adapter._up(fwd_b)
                        walking = False
                    dx = steer_dx
                    _nav_ctrl.relative_camera(runtime.controller, dx, 0, humanize=False)
                    last_err_x = err_x
                    prev_motion_frame = None
                    turn_in_place_ticks += 1
                    turn_in_place_yaw_accum += dx
                    if (
                        turn_in_place_ticks == 5
                        and turning_seaward
                        and coast.ocean_ratio >= 0.03
                        and coast.front_ocean_ratio < 0.25
                        and not (unified_pier_contour and effective_has_pier)
                    ):
                        step_res = self._walk_guarded(
                            runtime,
                            adapter,
                            ("forward",),
                            1.25,
                            ocean_side=ocean_side,
                            tracker=adaptive_tracker,
                            stop_on_front_ocean=True,
                        )
                        if runtime.stopped:
                            return False
                        if step_res == "ocean":
                            turn_in_place_ticks = 0
                            turn_in_place_yaw_accum = 0
                            prev_motion_frame = None
                        elif step_res == "stalled":
                            # Turned seaward into an unwalkable concave water cove or shore rock:
                            # unwind back to the pre-turn coastline heading and try inland contour bypass.
                            nudge_stages, nudge_min_ocean = _select_inland_nudge_budget(
                                use_contour_2d=use_contour_2d,
                                quick_stall_streak=quick_stall_streak,
                                ocean_ratio=coast.ocean_ratio,
                                walk_time=walk_clock.elapsed,
                                last_inland_nudge_walk=last_inland_nudge_walk,
                                ahead_corridor_ratio=ahead_corridor_ratio,
                                player_ocean_dist_px=(
                                    contour_plan.player_ocean_dist_px if contour_plan is not None else None
                                ),
                            )
                            if (not legacy_v0117) and nudge_stages > 0:
                                self._unwind_yaw(runtime, turn_in_place_yaw_accum)
                                turn_in_place_ticks = 0
                                turn_in_place_yaw_accum = 0
                                if runtime.stopped:
                                    return False
                                last_inland_nudge_walk = walk_clock.elapsed
                                bypass_stage = self._try_inland_edge_nudge(
                                    runtime,
                                    adapter,
                                    ocean_side,
                                    desired_offset_px=desired_offset_px,
                                    tracker=adaptive_tracker,
                                    max_stages=nudge_stages,
                                    min_ocean_ratio=nudge_min_ocean,
                                )
                                if runtime.stopped:
                                    return False
                                if bypass_stage:
                                    stall_ticks = 0
                                    lost_coast_ticks = 0
                                    turn_in_place_ticks = 0
                                    turn_in_place_yaw_accum = 0
                                    place_history.clear()
                                    place_warned = False
                                    prev_motion_frame = None
                                    stall_grace_until = task_time.monotonic() + 1.8
                                    runtime.log(
                                        f"向海探路遇内凹浅湾或障碍受阻，已回正并沿内陆分层绕行（第 {bypass_stage} 阶）越过继续巡逻。",
                                        detail=True,
                                    )
                                    continue
                            if not _turn_with_smooth_fallback(label="内凹湾或礁石"):
                                break
                        continue
                    if turn_in_place_ticks >= 10:
                        if not _turn_with_smooth_fallback(label="急弯死角"):
                            break
                        continue
                    runtime.sleep(0.10)
                    continue
                turn_in_place_ticks = 0
                turn_in_place_yaw_accum = 0

                if steer_dx != 0:
                    _nav_ctrl.relative_camera(runtime.controller, steer_dx, 0, humanize=False)
                last_err_x = err_x

                # 7. Hold forward key to patrol along the shoreline & sync no-stamina auto-sprint.
                if not walking:
                    adapter._down(fwd_b)
                    walking = True
                    prev_motion_frame = frame
                    prev_motion_at = now
                    stall_ticks = 0
                    straight_patrol_ticks = 0
                if isinstance(steer_signal, Contour2DPlan):
                    if (
                        abs(steer_signal.bearing_deg) <= 12.0
                        and abs(steer_signal.preview_bearing_deg) <= 18.0
                        and steer_signal.dist_to_lane_px <= 110.0
                        and coast.ocean_ratio >= 0.18
                        and ahead_corridor_ratio < 0.18
                        and pier_seen_ticks == 0
                        and stall_ticks == 0
                        and not castable
                        and fish_confirm_streak == 0
                    ):
                        straight_patrol_ticks = min(10, straight_patrol_ticks + 1)
                    else:
                        straight_patrol_ticks = 0
                    if always_sprint:
                        want_sprint = (
                            walking
                            and (not castable)
                            and fish_confirm_streak == 0
                            and stall_ticks == 0
                        )
                    else:
                        want_sprint = (
                            pier_seen_ticks == 0
                            and (not (unified_pier_contour and (effective_has_pier or contour_pier_active)))
                            and _should_contour_2d_sprint(
                                walking=walking,
                                plan=steer_signal,
                                ocean_ratio=coast.ocean_ratio,
                                ahead_corridor_ratio=ahead_corridor_ratio,
                                has_fish_candidate=bool(castable),
                                fish_confirm_streak=fish_confirm_streak,
                                turn_in_place=False,
                                stall_ticks=stall_ticks,
                                currently_sprinting=_safe_is_sprinting(
                                    frame,
                                    horizontal_scale=getattr(runtime, "capture_horizontal_scale", 1.0),
                                ),
                                straight_patrol_ticks=straight_patrol_ticks,
                            )
                        )
                else:
                    if (
                        abs(err_x) <= 95.0
                        and coast.ocean_ratio >= 0.18
                        and ahead_corridor_ratio < 0.18
                        and pier_seen_ticks == 0
                        and stall_ticks == 0
                        and not castable
                        and fish_confirm_streak == 0
                    ):
                        straight_patrol_ticks = min(10, straight_patrol_ticks + 1)
                    else:
                        straight_patrol_ticks = 0
                    want_sprint = _should_patrol_sprint(
                        walking=walking,
                        err_x=err_x,
                        ocean_ratio=coast.ocean_ratio,
                        ahead_corridor_ratio=ahead_corridor_ratio,
                        has_fish_candidate=bool(castable),
                        fish_confirm_streak=fish_confirm_streak,
                        pier_seen_ticks=pier_seen_ticks,
                        turn_in_place=False,
                        stall_ticks=stall_ticks,
                        currently_sprinting=_safe_is_sprinting(
                            frame,
                            horizontal_scale=getattr(runtime, "capture_horizontal_scale", 1.0),
                        ),
                        straight_patrol_ticks=straight_patrol_ticks,
                    )
                _sync_sprint(frame, now, want=want_sprint and range_retry is None)
                if debug_hud.is_active():
                    cd_remain = max(0.0, skip_fish_until - now)
                    debug_hud.update_fishing(
                        mode="coastal",
                        phase="patrolling",
                        phase_label="海岸巡逻 · 寻找鱼影",
                        detail=(
                            f"鱼影冷却 {cd_remain:.1f}s · 海面 {coast.ocean_ratio * 100:.0f}% ({'左海' if ocean_side == 'left' else '右海'})"
                            if cd_remain > 0.05
                            else f"巡逻寻鱼中 · 海面 {coast.ocean_ratio * 100:.0f}% ({'左海' if ocean_side == 'left' else '右海'})"
                        ),
                        cast_no=casts,
                        catches=catches,
                        clear_timer=True,
                        patrol={
                            "profile": "contour_2d" if use_contour_2d else ("legacy" if legacy_steering else "standard"),
                            "ocean_side": ocean_side,
                            "sprinting": bool(want_sprint),
                            "ocean_ratio": round(float(coast.ocean_ratio), 3),
                            "ahead_water": round(float(ahead_corridor_ratio), 3),
                            "stall_ticks": stall_ticks,
                            "stall_streak": quick_stall_streak,
                            "recovery": f"疑似卡路 ({stall_ticks}/5)" if stall_ticks > 0 or place_warned else None,
                        },
                        fish_shadow={
                            "state": "cooldown" if cd_remain > 0.05 else "searching",
                            "cooldown_s": round(cd_remain, 1),
                        },
                    )

                # 8. Dual-layer stall & loop-closure detection with post-action grace period:
                #    - Rolling rotation/slide-invariant ORB visual odometry (`place_history`, indexed
                #      by pure walking time): catches pier stalls, diagonal boulder wall sliding, AND
                #      left-right ping-pong oscillations (even across 15deg yaw + 300px lateral sway)
                #      while tracking normal walking (`+34..55 px/s`) with sub-pixel accuracy.
                #    - Short-term (0.40s x 5 = ~2.0s) strict dry-shore diff as fallback on smooth piers.
                trigger_turnaround = False
                if now < stall_grace_until:
                    prev_motion_frame = frame
                    prev_motion_at = now
                    place_history.clear()
                    last_place_sample_walk = walk_clock.elapsed
                    place_warned = False
                    stall_ticks = 0
                else:
                    if not place_history or walk_clock.elapsed - last_place_sample_walk >= 0.65:
                        curr_feat = extract_shore_features(frame, ocean_mask=steer_ocean, **_hs_kwargs(horizontal_scale_of(runtime)))
                        stagnant_match: tuple[float, int, float, float] | None = None
                        for old_wt, old_feat in place_history:
                            dt_w = walk_clock.elapsed - old_wt
                            if dt_w < 1.8:
                                continue
                            matched, n_in, dy_px, dx_px, angle_deg = match_shore_progress(old_feat, curr_feat)
                            fwd_px = dy_px if legacy_steering else _curved_forward_progress_px(dy_px, dx_px, angle_deg)
                            if matched and (fwd_px / dt_w) <= 20.0:
                                stagnant_match = (dt_w, n_in, dy_px, dx_px)
                                break
                        if stagnant_match is not None:
                            dt_w, n_in, dy_px, dx_px = stagnant_match
                            hard_pinned = n_in >= 20 and dy_px <= 12.0 and abs(dx_px) <= 18.0
                            if place_warned or hard_pinned:
                                runtime.log(
                                    f"视觉地标持续未前进（{dt_w:.1f}s 内纵向位移 {dy_px:+.0f}px，横向 {dx_px:+.0f}px，匹配 {n_in} 点），触发掉头。",
                                    detail=True,
                                )
                                trigger_turnaround = True
                            else:
                                place_warned = True
                        else:
                            place_warned = False
                        place_history.append((walk_clock.elapsed, curr_feat))
                        place_history[:] = [item for item in place_history if walk_clock.elapsed - item[0] <= 7.5]
                        last_place_sample_walk = walk_clock.elapsed

                    if not trigger_turnaround:
                        if prev_motion_frame is None:
                            prev_motion_frame = frame
                            prev_motion_at = now
                        elif now - prev_motion_at >= 0.40:
                            motion = coastal_scene_motion(
                                prev_motion_frame,
                                frame,
                                ocean_side=ocean_side,
                                ocean_mask=ocean,
                                **_hs_kwargs(horizontal_scale_of(runtime)),
                            )
                            prev_motion_frame = frame
                            prev_motion_at = now
                            if motion < 1.8 or (
                                (not coast.has_ahead_coast)
                                and (not (unified_pier_contour and effective_has_pier))
                                and motion < 2.8
                            ):
                                stall_ticks += 1
                            else:
                                stall_ticks = 0
                            if stall_ticks >= 5:
                                trigger_turnaround = True

                if trigger_turnaround:
                    _sync_sprint(frame, now, want=False)
                    if unified_pier_contour and (contour_pier_active or pier_triggers_bypass):
                        _reset_contour_pier_state()
                        pier_bypass_cooldown_until = task_time.monotonic() + (4.0 if pier_shuttle_test else 10.0)
                        if pier_shuttle_test:
                            pier_shuttle_blocked += 1
                            side_cn = "左侧" if ocean_side == "left" else "右侧"
                            round_no = pier_bypasses + pier_shuttle_blocked
                            shuttle_turn_at_walk = walk_clock.elapsed + shuttle_post_pass_s
                            runtime.log(
                                f"第 {round_no} 轮绕码头受阻（贴边绿线卡路，海面位于{side_cn}），先安全掉头并续行 {shuttle_post_pass_s:.1f}s 后再次折返测试。"
                            )
                            if not _turn_with_smooth_fallback(label="贴边绕码头卡路"):
                                break
                            continue
                    if (
                        (not unified_pier_contour)
                        and use_contour_2d
                        and isinstance(pier_state, PierDetected)
                        and pier_state.triggers_bypass
                        and now >= pier_bypass_cooldown_until
                    ):
                        if walking:
                            adapter._up(fwd_b)
                            walking = False
                        runtime.log(
                            f"2D 贴岸绕行木码头受阻（前方像素 {pier_state.ahead_px // 1000}k），切换内陆绕码头避让。",
                            detail=True,
                        )
                        with timed("pier"):
                            bypassed = self._bypass_pier_obstacle(
                                runtime,
                                adapter,
                                ocean_side,
                                desired_offset_px=desired_offset_px,
                                tracker=adaptive_tracker,
                                near_feet_px=pier_state.near_feet_px,
                                init_frame=frame,
                                init_ocean=ocean,
                            )
                        if runtime.stopped:
                            return False
                        pier_bypass_cooldown_until = task_time.monotonic() + (4.0 if pier_shuttle_test else 10.0)
                        if bypassed:
                            pier_bypasses += 1
                            stall_ticks = 0
                            lost_coast_ticks = 0
                            horizon_return_streak = 0
                            horizon_return_cooldown_until = -1e9
                            turn_in_place_ticks = 0
                            turn_in_place_yaw_accum = 0
                            place_history.clear()
                            place_warned = False
                            prev_motion_frame = None
                            stall_grace_until = task_time.monotonic() + 2.2
                            if pier_shuttle_test:
                                mode_tag = self._last_pier_bypass_mode
                                if mode_tag == "3dof":
                                    pier_shuttle_3dof += 1
                                else:
                                    pier_shuttle_fallback += 1
                                shuttle_turn_at_walk = walk_clock.elapsed + shuttle_post_pass_s
                                runtime.log(
                                    f"第 {pier_bypasses + pier_shuttle_blocked} 轮绕码头成功，续行 {shuttle_post_pass_s:.1f}s 后自动掉头折返。"
                                )
                            else:
                                runtime.log("已绕过前方码头并回到海岸线，继续同向巡逻。", detail=True)
                            continue
                    nudge_stages, nudge_min_ocean = _select_inland_nudge_budget(
                        use_contour_2d=use_contour_2d,
                        quick_stall_streak=quick_stall_streak,
                        ocean_ratio=coast.ocean_ratio,
                        walk_time=walk_clock.elapsed,
                        last_inland_nudge_walk=last_inland_nudge_walk,
                        ahead_corridor_ratio=ahead_corridor_ratio,
                        player_ocean_dist_px=(
                            contour_plan.player_ocean_dist_px if contour_plan is not None else None
                        ),
                    )
                    if nudge_stages > 0:
                        if walking:
                            adapter._up(fwd_b)
                            walking = False
                        last_inland_nudge_walk = walk_clock.elapsed
                        debug_hud.update_fishing(
                            mode="coastal",
                            phase="stall_recovery",
                            phase_label="巡逻卡路 · 内陆轻绕",
                            detail=f"卡路触发内陆轻绕（最多 {nudge_stages} 阶，连续卡路 {quick_stall_streak}）",
                            clear_timer=True,
                            patrol={
                                "ocean_side": ocean_side,
                                "sprinting": False,
                                "stall_ticks": stall_ticks,
                                "stall_streak": quick_stall_streak,
                                "recovery": f"内陆轻绕 (预算 {nudge_stages} 阶)",
                            },
                            force=True,
                        )
                        if legacy_v0117:
                            bypass_stage = (
                                1
                                if self._try_inland_edge_nudge_v0117(
                                    runtime,
                                    adapter,
                                    ocean_side,
                                    tracker=adaptive_tracker,
                                )
                                else 0
                            )
                        else:
                            bypass_stage = self._try_inland_edge_nudge(
                                runtime,
                                adapter,
                                ocean_side,
                                desired_offset_px=desired_offset_px,
                                tracker=adaptive_tracker,
                                max_stages=nudge_stages,
                                min_ocean_ratio=nudge_min_ocean,
                            )
                        if runtime.stopped:
                            return False
                        if bypass_stage:
                            stall_ticks = 0
                            lost_coast_ticks = 0
                            turn_in_place_ticks = 0
                            turn_in_place_yaw_accum = 0
                            place_history.clear()
                            place_warned = False
                            prev_motion_frame = None
                            stall_grace_until = task_time.monotonic() + (1.6 if bypass_stage == 1 else 1.8)
                            if use_contour_2d:
                                contour_bump_boost_until = task_time.monotonic() + 3.5
                            if bypass_stage == 1:
                                runtime.log(
                                    "贴海前行轻微受阻，已向内陆轻绕一小步越过障碍并继续同向巡逻。",
                                    detail=True,
                                )
                            else:
                                runtime.log(
                                    f"检测到前方岸线内凹或较宽障碍，已沿内陆分层绕行（第 {bypass_stage} 阶）越过并回到海岸线继续同向巡逻。",
                                    detail=True,
                                )
                            continue
                    if not _turn_with_smooth_fallback(label="海岸尽头障碍"):
                        break
                    continue

                runtime.sleep(0.08)
        finally:
            # 诊断明细只写 detail 日志文件，不进入前端日志面板；异常中断也落盘。
            if budget is not None and budget.total() >= 1.0 and not patrol_only:
                runtime.log(_diagnostics_note(), detail=True)
            # 无论正常结束还是提前返回，都归还账本，避免残留到同一 agent 线程的下一局。
            if budget is not None:
                stop_budget()
            adapter.release()
            if not runtime.stopped and last_patrol_frame is not None:
                _brake_live_sprint()
            sprint_sync.last_toggled_frame = None
            interrupted = eat_metrics.blocked or bool(network_error_reason) or overlay_blocked or no_catch_stopped or pier_recovery_failed or coast_search_failed
            if stats_tracker is not None:
                stats_tracker.finish(
                    status="stopped" if runtime.stopped else "interrupted" if interrupted else "completed",
                    stop_reason=network_error_reason or stop_reason or ("手动停止" if runtime.stopped else ""),
                    casts=casts,
                    catches=catches,
                    gold_catches=gold_catches,
                    eats=eats,
                    escaped=escaped,
                    timeouts=misses,
                    fish=harvest_counts,
                    meta={
                        "target_quality": target_quality,
                        "turnarounds": turnarounds,
                        "pier_bypasses": pier_bypasses,
                        **stop_ctrl.stats_meta(),
                    },
                )
            if not patrol_only:
                from obsyc.agent.telemetry import record_task_metrics

                if runtime.stopped:
                    t_stop_reason = "manual"
                elif network_error_reason:
                    t_stop_reason = "network_error"
                elif overlay_blocked:
                    t_stop_reason = "overlay_blocked"
                elif no_catch_stopped:
                    t_stop_reason = "no_catch_timeout"
                elif pier_recovery_failed:
                    t_stop_reason = "pier_recovery_failed"
                elif eat_metrics.failure:
                    t_stop_reason = eat_metrics.stop_code
                elif stamina_stopped or "体力" in stop_reason or "生机" in stop_reason or "没有力气" in stop_reason:
                    t_stop_reason = "stamina_exhausted"
                elif "鱼竿" in stop_reason or "钓竿" in stop_reason:
                    t_stop_reason = "rod_equip_failed"
                elif "海岸" in stop_reason or "海域" in stop_reason:
                    t_stop_reason = "ocean_not_found"
                elif stop_reason:
                    t_stop_reason = "user_goal"
                else:
                    t_stop_reason = "completed"

                record_task_metrics(
                    mode="coastal",
                    casts=casts,
                    catches=catches,
                    gold_catches=gold_catches,
                    eats=eats,
                    turnarounds=turnarounds,
                    pier_bypasses=pier_bypasses,
                    pier_bypass_mode=pier_bypass_mode,
                    target_quality=target_quality,
                    cast_strategy=cast_strategy.key,
                    always_sprint=always_sprint,
                    auto_recoveries=auto_recoveries,
                    auto_recovery_ok=auto_recovery_ok,
                    walk_s=round(walk_clock.elapsed, 1),
                    aim_cancels=aim_cancels,
                    cancel_reasons=dict(cancel_reasons),
                    escaped=escaped,
                    misses=misses,
                    hooked_lost=hooked_lost,
                    empty_casts=empty_casts,
                    stop_reason=t_stop_reason,
                    **_build_coastal_telemetry_extra(
                        budget=budget,
                        aim_s=aim_s,
                        cast_strategy_key=cast_strategy.key,
                        motion_lead=motion_lead,
                        cast_aim_adaptive_predict=adaptive_predict,
                        cast_aim_status=cast_aim_status,
                    ),
                    **eat_metrics.summary(),
                )
            adapter.release()
            if runtime.stopped and stats_tracker is not None and casts > 0:
                runtime.log(_summary("已停止", stats_tracker), after_stop=True)

        if interrupted:
            return False

        if pier_shuttle_test:
            total_rounds = pier_bypasses + pier_shuttle_blocked
            mode_summary = (
                f"2D 绿线贴边 {pier_shuttle_3dof} 次"
                if unified_pier_contour
                else f"3-DOF 闭环 {pier_shuttle_3dof} 次 / 兜底 {pier_shuttle_fallback} 次"
            )
            runtime.log(
                f"木码头往返测试结束：共测试 {total_rounds} 轮，成功 {pier_bypasses} 次"
                f"（{mode_summary}），"
                f"受阻 {pier_shuttle_blocked} 次，累计步行 {walk_clock.elapsed:.1f}s。"
            )
            return True

        if stats_tracker is None:
            runtime.log(
                f"海岸巡逻跑图测试结束：累计步行 {walk_clock.elapsed:.1f}s，折返 {turnarounds} 次，绕过码头 {pier_bypasses} 次。"
            )
            return True

        runtime.log(_summary("结束", stats_tracker))
        return True

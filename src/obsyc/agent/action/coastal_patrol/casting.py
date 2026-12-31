from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from obsyc.agent import video_annotations
from obsyc.agent.client_events import emit_radiant_catch
from obsyc.agent.coastal_vision import (
    COASTAL_FISH_MAX_Y,
    CastReticle,
    CoastalAdaptiveTracker,
    FishShadow,
    detect_fish_shadows,
    match_fish_shadow,
    segment_open_ocean,
    select_fish_shadows,
)
from obsyc.agent.daily.runtime import Runtime
from obsyc.agent.fishing_shared import (
    CastCaught,
    CastReelOutcome,
    _never_expired,
    finish_cast_and_reel,
)
from obsyc.agent.fishing_vision import is_map_overlay_frame
from obsyc.agent.game_view import horizontal_scale_of
from obsyc.agent.img_types import Frame
from obsyc.agent.navigation import controller as _nav_ctrl
from obsyc.agent.navigation.controller import ForegroundInput
from obsyc.agent.network_recovery import NetworkReconnectGuard
from obsyc.agent.protocols import (
    DialogueDetectorProtocol,
    FishingVisionProtocol,
    FoodVisionProtocol,
    ForegroundInputProtocol,
    RuntimeProtocol,
)

from .host import CoastalPatrolHost
from .steering import _hs_kwargs
from .state import _COASTAL_CAST_REEL_POLICY


def _dismiss_stuck_map_overlay(runtime: Runtime, frame: Frame) -> bool:
    """Close an accidentally lingering `M` world map safely: press `M` first, click close only if OCR re-confirms."""
    if not is_map_overlay_frame(frame):
        return False
    from obsyc.agent.navigation.beacon_nav import MAP_CLOSE_PT, VK_M, _is_map_open

    if not _is_map_open(runtime, frame):
        return False
    runtime.log("检测到 M 地图意外滞留（OCR 二次确认），优先按 M 键关闭恢复巡逻。", detail=True)
    runtime.press_key(VK_M, post_delay=0.38)
    if not runtime.stopped:
        after_m = runtime.capture()
        if _is_map_open(runtime, after_m):
            runtime.click(MAP_CLOSE_PT[0], MAP_CLOSE_PT[1], post_delay=0.32)
    return True


def _is_reachable_fish(fish: FishShadow) -> bool:
    return 115.0 <= fish.cy <= COASTAL_FISH_MAX_Y and fish.dist_to_player <= 535.0


def _verify_fish_multi_angle(
    self: CoastalPatrolHost,
    runtime: Runtime,
    adapter: ForegroundInput,
    ocean_side: str,
    candidate: FishShadow,
    *,
    target_quality: str = "all",
    tracker: CoastalAdaptiveTracker,
) -> tuple[FishShadow | None, int]:
    """Confirm a fish shadow from a shifted camera angle before committing to cast.

        Briefly yaws slightly toward the ocean (which shifts specular reflections and wave
        shadows differently from a real submerged fish silhouette), checks that a real
        fish shadow persists in open deep ocean, and returns `(verified_fish, yaw_applied)`.
        """
    adapter.check()
    # 1. Confirm after walking momentum settles.
    runtime.sleep(0.15)
    frame1 = runtime.capture()
    raw_f1 = detect_fish_shadows(
        frame1, max_y=COASTAL_FISH_MAX_Y, tracker=tracker, **_hs_kwargs(horizontal_scale_of(runtime)),
    )
    f1 = select_fish_shadows(
        [
            f
            for f in raw_f1
            if 125.0 <= f.cy <= COASTAL_FISH_MAX_Y and f.dist_to_player <= 520.0
        ],
        target_quality=target_quality,
    )
    first = match_fish_shadow(
        f1, (candidate.cx, candidate.cy), max_distance=95.0, is_gold=candidate.is_gold,
    )
    if first is None:
        return (None, 0)

    # 2. Shift viewing angle slightly toward the ocean side to confirm from a second angle.
    # Allow one brief re-capture (0.10s) if breaking surf momentarily hides the fish on frame2.
    yaw_dx = -65 if ocean_side == "left" else 65
    _nav_ctrl.relative_camera(runtime.controller, yaw_dx, 0)
    for attempt in range(2):
        runtime.sleep(0.12 if attempt == 0 else 0.10)
        if runtime.stopped:
            return (None, yaw_dx)
        frame2 = runtime.capture()
        raw_f2 = detect_fish_shadows(
            frame2, max_y=COASTAL_FISH_MAX_Y, tracker=tracker, **_hs_kwargs(horizontal_scale_of(runtime)),
        )
        f2 = select_fish_shadows(
            [
                f
                for f in raw_f2
                if self._is_reachable_fish(f)
            ],
            target_quality=target_quality,
        )
        verified = match_fish_shadow(
            f2, (first.cx, first.cy), max_distance=150.0, is_gold=first.is_gold,
        )
        if verified is not None:
            return (verified, yaw_dx)

    # No fish confirmed at second angle -> restore original coastline yaw and keep patrolling.
    _nav_ctrl.relative_camera(runtime.controller, -yaw_dx, 0)
    runtime.sleep(0.08)
    return (None, 0)


def _finish_cast_and_reel(
    self: CoastalPatrolHost,
    runtime: RuntimeProtocol,
    adapter: ForegroundInputProtocol,
    vision: FishingVisionProtocol,
    detector: DialogueDetectorProtocol,
    food_vision: FoodVisionProtocol,
    *,
    bite_timeout: float,
    reel_timeout: float,
    record_harvest: bool,
    cast_idx: int,
    screenshot_dir: Path | None = None,
    mask_screenshot_uid: bool = True,
    drop_xy: tuple[int, int] | None = None,
    tracker: CoastalAdaptiveTracker,
    detect_reticle: Callable[[Frame], CastReticle | None] | None = None,
    duration_expired_fn: Callable[[], bool] = _never_expired,
    network_guard: NetworkReconnectGuard,
) -> CastReelOutcome:
    """Confirm cast, wait for golden hook bite, reel in, and settle catch dialogue/OCR."""
    no_nearby_fish_streak = 0
    last_escape_check_at: float | None = None

    def _reset_escape() -> None:
        nonlocal no_nearby_fish_streak
        no_nearby_fish_streak = 0

    def _check_coastal_escape(frame: Frame, now_b: float, bite_start: float) -> bool:
        nonlocal no_nearby_fish_streak, last_escape_check_at
        if drop_xy is None:
            return False
        video_annotations.publish_focus(video_annotations.Focus.FLOAT, drop_xy)
        if last_escape_check_at is None:
            last_escape_check_at = bite_start
        # Real bites on hooked fish arrive in ~4.5-7.5s. If >= 7.5s pass and no fish shadow
        # remains anywhere near the bobber drop point for 3 checks, the fish swam away -> retract early.
        if (now_b - bite_start) < 7.5 or (now_b - last_escape_check_at) < 0.45:
            return False
        last_escape_check_at = now_b
        dx0, dy0 = drop_xy
        ocean_b = segment_open_ocean(frame, tracker=tracker, **_hs_kwargs(horizontal_scale_of(runtime)))
        detected_b = detect_fish_shadows(
            frame, ocean_mask=ocean_b, max_y=COASTAL_FISH_MAX_Y, tracker=tracker,
            **_hs_kwargs(horizontal_scale_of(runtime)),
        )
        nearby = [f for f in detected_b if ((f.cx - dx0) ** 2 + (f.cy - dy0) ** 2) ** 0.5 <= 185.0]
        if not nearby:
            no_nearby_fish_streak += 1
            return no_nearby_fish_streak >= 3
        no_nearby_fish_streak = 0
        return False

    outcome = finish_cast_and_reel(
        runtime,
        adapter,
        vision,
        detector,
        food_vision,
        policy=_COASTAL_CAST_REEL_POLICY,
        bite_timeout=bite_timeout,
        reel_timeout=reel_timeout,
        record_harvest=record_harvest,
        cast_idx=cast_idx,
        detect_radiant=True,
        screenshot_dir=screenshot_dir,
        mask_screenshot_uid=mask_screenshot_uid,
        detect_reticle=detect_reticle,
        duration_expired_fn=duration_expired_fn,
        network_guard=network_guard,
        check_escape=_check_coastal_escape,
        reset_escape=_reset_escape,
    )
    if (
        isinstance(outcome, CastCaught)
        and outcome.is_radiant
        and not outcome.stopped
    ):
        emit_radiant_catch(mode="coastal", fish_name=outcome.name, cast_index=cast_idx)
    return outcome

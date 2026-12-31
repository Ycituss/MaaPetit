from __future__ import annotations

import cv2
import numpy as np
from collections.abc import Callable
from dataclasses import replace
from obsyc.agent import video_annotations
from obsyc.agent.adaptive_flick import bank_offset
from obsyc.agent.coastal_vision import FishShadow, capture_view_scale, match_fish_shadow
from obsyc.agent.daily.runtime import Runtime
from obsyc.agent.img_types import Frame
from obsyc.agent.inland_ai import InlandSegResult
from obsyc.agent.inland_fishing_vision import (
    INLAND_CORNER_TURN_MIN_DEG,
    SkipZone,
    build_inland_exclusion_mask,
    filter_castable_inland_fishes,
    within_pond_cast_reach,
)
from obsyc.agent.navigation.inner_bank import BankSightings
from obsyc.agent.navigation.line_contour import LineContour2DPlan
from obsyc.agent.time_budget import timed
from obsyc.agent.passive_poll import poll_passive_frame
from .settings import (
    FISH_CONFIRM_SETTLE_S,
    FISH_CONFIRM_WALKING_SETTLE_S,
    FISH_CONFIRM_STATIONARY_INTERVAL_S,
    FISH_CONFIRM_STATIONARY_MIN_WAIT_S,
    FLICK_CHAIN_INTERVAL_S,
    FLICK_CHAIN_MIN_WAIT_S,
    FISH_CONFIRM_MATCH_PX,
)
from .shore import FishDetectorFn
from .patrol import _plan_upcoming_turn_deg


def _select_ready_inland_fishes(
    castable: list[FishShadow],
    *,
    frame: Frame,
    seg_res: InlandSegResult | None,
    water_mask: Frame | None,
    approach_shore: bool,
    bank_aware: bool = False,
    direct_cast: bool = False,
    allow_corner_rescue: bool = True,
    plan_frame: Callable[[Frame, InlandSegResult | None], LineContour2DPlan],
    view_scale: tuple[float, float] = (1.0, 1.0),
) -> tuple[list[FishShadow], LineContour2DPlan | None]:
    """Select cast-ready fish, rescuing adjacent-pond fish before an outside corner turns away."""
    from .. import inland_lake_fishing as action

    ready = [
        f for f in castable
        if action.is_ready_to_cast_inland(
            f,
            water_mask=water_mask,
            approach_shore=approach_shore,
            bank_aware=bank_aware,
            direct_cast=direct_cast,
            view_scale=view_scale,
        )
    ]
    if ready or not allow_corner_rescue or not approach_shore or water_mask is None:
        return (ready, None)
    plan = plan_frame(frame, seg_res)
    upcoming_turn_deg = _plan_upcoming_turn_deg(plan)
    if abs(upcoming_turn_deg) < INLAND_CORNER_TURN_MIN_DEG:
        return ([], plan)
    # A turn away is the last chance to approach the bank. Keep the wider
    # rescue window here, where we can still move before casting.
    rescued = [
        f
        for f in castable
        if action.is_ready_to_cast_inland(
            f,
            water_mask=water_mask,
            bank_aware=bank_aware,
            direct_cast=direct_cast,
            corner_turn_deg=upcoming_turn_deg,
            approach_shore=True,
            view_scale=view_scale,
        )
    ]
    return (rescued, plan)


def _make_locked_aim_fish_detector(
    segment: Callable[[Frame], InlandSegResult | None],
    *,
    refresh_interval_s: float = 0.55,
    frame_diff_threshold: float = 12.0,
    seed_frame: Frame | None = None,
    seed_water_mask: Frame | None = None,
    seed_diff_threshold: float = 6.0,
    include_lead_water: bool = False,
) -> FishDetectorFn:
    """Cache `water_mask` (without white-line CV refinement) and exclusion mask across a locked-camera aim."""
    from .. import inland_lake_fishing as action

    cached_water: Frame | None = None
    cached_excl: Frame | None = None
    cached_thumb: Frame | None = None
    cached_at = -1e9
    has_cached = False
    using_seed = False
    if seed_frame is not None and seed_frame.size > 0 and seed_water_mask is not None:
        cached_water = seed_water_mask
        cached_excl = build_inland_exclusion_mask(
            seed_frame, mask_route_line=True, water_mask=seed_water_mask
        )
        cached_thumb = seed_frame[::32, ::32].copy()
        cached_at = action.task_time.monotonic()
        has_cached = True
        using_seed = True

    def _detect(img: Frame) -> list[FishShadow]:
        nonlocal cached_water, cached_excl, cached_thumb, cached_at, has_cached, using_seed
        if img.size == 0:
            return []
        now = action.task_time.monotonic()
        thumb = img[::32, ::32]
        diff_limit = seed_diff_threshold if using_seed else frame_diff_threshold
        stale = (
            not has_cached
            or (now - cached_at) >= refresh_interval_s
            or cached_thumb is None
            or cached_thumb.shape != thumb.shape
            or float(np.abs(thumb.astype(np.int16) - cached_thumb.astype(np.int16)).mean())
            > diff_limit
        )
        if stale:
            with timed("seg_in_aim"):
                seg = segment(img)
            cached_water = seg.water_mask if (seg is not None and seg.water_px >= 2500) else None
            cached_excl = build_inland_exclusion_mask(
                img, mask_route_line=True, water_mask=cached_water
            )
            cached_thumb = thumb.copy()
            cached_at = now
            has_cached = True
            using_seed = False
        return action.detect_inland_fish_shadows(
            img,
            water_mask=cached_water,
            exclusion_mask=cached_excl,
            use_inland_seg=False,
            include_lead_water=include_lead_water,
        )

    return _detect


def _confirm_inland_fish(
    runtime: Runtime,
    candidate: FishShadow,
    detect_fish: FishDetectorFn,
    *,
    target_quality: str,
    skip_zones: list[SkipZone],
    sightings: BankSightings | None = None,
    chain_frame_at: float | None = None,
    require_reach: bool = False,
    direct_cast: bool = False,
    segment_frame: Callable[[Frame], InlandSegResult | None] | None = None,
    detect_fish_with_water: Callable[[Frame, Frame | None], list[FishShadow]] | None = None,
    bank_aware: bool = False,
    frame_at: float | None = None,
    was_walking: bool = True,
    stopped_at: float | None = None,
) -> tuple[FishShadow, Frame] | None:
    """Confirm a candidate fish shadow on a second settled frame without turning the camera.

    When `detect_fish_with_water` and a settled-frame water mask are available, the detector
    reuses that mask instead of segmenting the confirmation frame again.
    """
    from .. import inland_lake_fishing as action

    delay = FISH_CONFIRM_SETTLE_S
    if chain_frame_at is not None:
        # Already stationary after a catch. Count inference towards the frame interval,
        # but still yield before capturing the confirmation frame on slow devices.
        elapsed = max(0.0, action.task_time.monotonic() - chain_frame_at)
        delay = max(FLICK_CHAIN_MIN_WAIT_S, FLICK_CHAIN_INTERVAL_S - elapsed)
    elif frame_at is not None:
        if was_walking:
            if stopped_at is not None:
                elapsed_stop = max(0.0, action.task_time.monotonic() - stopped_at)
                delay = max(
                    FISH_CONFIRM_STATIONARY_MIN_WAIT_S,
                    FISH_CONFIRM_WALKING_SETTLE_S - elapsed_stop,
                )
            else:
                delay = FISH_CONFIRM_WALKING_SETTLE_S
        else:
            elapsed = max(0.0, action.task_time.monotonic() - frame_at)
            delay = max(FISH_CONFIRM_STATIONARY_MIN_WAIT_S, FISH_CONFIRM_STATIONARY_INTERVAL_S - elapsed)
    runtime.sleep(delay)
    if runtime.stopped:
        return None
    frame2 = runtime.capture()
    if frame2 is None:
        return None
    # No mouse button is held while a fish shadow is confirmed, so an eligible
    # visit request can be approved here without disturbing the confirmation.
    poll_passive_frame(runtime, frame2)
    water_mask: Frame | None = None
    if segment_frame is not None:
        seg2 = segment_frame(frame2)
        water_mask = (
            seg2.water_mask
            if seg2 is not None and seg2.water_px >= 2000
            else None
        )
    detected = (
        detect_fish_with_water(frame2, water_mask)
        if detect_fish_with_water is not None and water_mask is not None
        else detect_fish(frame2)
    )
    fishes2 = filter_castable_inland_fishes(
        detected,
        target_quality=target_quality,
        skip_zones=skip_zones,
        now=action.task_time.monotonic(),
        direct_cast=direct_cast or require_reach,
        water_mask=water_mask,
        bank_aware=bank_aware,
    )
    # A fish can cross the arc between the scan and the settled frame.
    if require_reach:
        fishes2 = [f for f in fishes2 if within_pond_cast_reach(f, capture_view_scale(runtime))]
    matched = match_fish_shadow(
        fishes2,
        (candidate.cx, candidate.cy),
        max_distance=FISH_CONFIRM_MATCH_PX,
        is_gold=candidate.is_gold,
    )
    if sightings is not None:
        if matched is None:
            sightings.remember_passed(candidate, action.task_time.monotonic())
        else:
            sightings.observe(fishes2, matched, action.task_time.monotonic(), target_quality)
    video_annotations.publish_fish(detected, matched, eligible=fishes2)
    if matched is None:
        return None
    return (matched, frame2)


def _make_pond_aim_scan(
    segment: Callable[[Frame], InlandSegResult | None],
    detect: Callable[[Frame, Frame | None], list[FishShadow]],
    *, motion_lead: bool = False,
) -> FishDetectorFn:
    """Reuse only the water mask within one cast. Always run fish detection on the current frame."""
    mask: Frame | None = None
    reference: Frame | None = None
    uses = 0

    def scan(img: Frame) -> list[FishShadow]:
        nonlocal reference, mask, uses
        view = img[80:640:8, 96:1184:8]
        if (mask is None or reference is None or uses >= 3
                or np.count_nonzero(cv2.absdiff(view, reference) > 16) > view.size * 0.08):
            result = segment(img)
            mask = result.water_mask.copy() if result is not None and result.water_px >= 2500 else None
            reference = view.copy()
            uses = 0
        uses += 1
        found = detect(img, mask)
        if not found or mask is None:
            return found
        # A pan of a few pixels can change which side of a sloping bank is safe.
        # Refresh only when a detection is near a bank, not in open water.
        if uses > 1 and any(bank_offset(mask, f.cx, f.cy) is not None for f in found):
            result = segment(img)
            mask = result.water_mask.copy() if result is not None and result.water_px >= 2500 else None
            reference = view.copy()
            uses = 1
        return [replace(f, bank_offset=bank_offset(mask, f.cx, f.cy),
                        lead_water=mask if motion_lead else None) for f in found]

    return scan

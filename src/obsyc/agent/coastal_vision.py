"""Compatibility exports for the coastal fishing vision and cast modules."""

from __future__ import annotations

import sys as _sys
from types import ModuleType as _ModuleType

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
import math
from pathlib import Path
import statistics
import time as wall_time
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast, overload

import cv2
import numpy as np

from obsyc.agent.adaptive_flick import (
    AdaptiveProfile, AxisResponse, CastMode, SwimTrack, camera_shift, raw_size, safe_lead, scene_sample,
)
from obsyc.agent.img_types import Frame, MaskBool
from obsyc.agent.pond_patrol import PondPatrol
from obsyc.agent.pond_response import PondResponse
from obsyc.agent.game_view import clamp_hs, horizontal_scale_of
from obsyc.agent.cast_aim_calibration import (
    CAST_AIM_GAIN_MAX,
    AimGainCache,
    AimGainCacheKey,
)
from obsyc.agent.cast_aim_prediction import (
    MovingSpeedRange,
    MovingSpeedStore,
    SpeedBand,
)
from obsyc.agent.flick_calibration import (
    ADAPTIVE_GAIN_MAX, FlickCalibration, FlickModel, FlickObservation, FlickTrial, MotionContext, PondMotion, plan_z,
)
from obsyc.agent.coastal_ai import get_coastal_segmenter, get_fish_detector, get_reticle_classifier
from obsyc.agent import debug_hud, video_annotations
from obsyc.agent.daily.runtime import RESOURCE
from obsyc.agent.time_budget import count_event, timed_fn

if TYPE_CHECKING:
    from obsyc.agent.protocols import (
        CoastalVisionProtocol,
        FishingVisionProtocol,
        FoodVisionProtocol,
        ForegroundInputProtocol,
        RuntimeProtocol,
    )

from .coastal import (
    models as _models,
    cast_settings as _cast_settings,
    reticle_detector as _reticle_detector,
    shadow_detector as _shadow_detector,
    contour_planner as _contour_planner,
    adaptive_tracker as _adaptive_tracker,
    ocean_mask as _ocean_mask,
    reticle_servo as _reticle_servo,
    target_tracking as _target_tracking,
    aim_state as _aim_state,
    cast_confirmation as _cast_confirmation,
    flick_response as _flick_response,
    aim_and_cast as _aim_and_cast,
)

from .coastal.models import (
    COAST_RED_LINE_ROI as COAST_RED_LINE_ROI,
    PLAYER_SCREEN_CENTER as PLAYER_SCREEN_CENTER,
    coastal_reference_frame as coastal_reference_frame,
    CoastlineState as CoastlineState,
    Contour2DPlan as Contour2DPlan,
    FishShadow as FishShadow,
    ADAPTIVE_FISH_BRANCHES as ADAPTIVE_FISH_BRANCHES,
    FISH_TARGET_QUALITIES as FISH_TARGET_QUALITIES,
    RECAST_SEARCH_RADIUS_PX as RECAST_SEARCH_RADIUS_PX,
    COASTAL_FISH_MAX_Y as COASTAL_FISH_MAX_Y,
    normalize_fish_target_quality as normalize_fish_target_quality,
    select_fish_shadows as select_fish_shadows,
    match_fish_shadow as match_fish_shadow,
    RouteRecast as RouteRecast,
    reacquire_nearby_fish as reacquire_nearby_fish,
    CastReticle as CastReticle,
    AimResult as AimResult,
)
from .coastal.cast_settings import (
    CAST_AIM_GUARDED_GAIN_TOLERANCE as CAST_AIM_GUARDED_GAIN_TOLERANCE,
    CAST_AIM_GUARDED_MIN_SAMPLES as CAST_AIM_GUARDED_MIN_SAMPLES,
    CAST_AIM_GUARDED_SPREAD_TOLERANCE as CAST_AIM_GUARDED_SPREAD_TOLERANCE,
    CAST_AIM_LEAD_TRANSITION_S as CAST_AIM_LEAD_TRANSITION_S,
    _MICRO_SWEEP_OFFSETS as _MICRO_SWEEP_OFFSETS,
    _CAST_TARGET_SNAP_RADIUS as _CAST_TARGET_SNAP_RADIUS,
    _CAST_TARGET_CAMERA_SHIFT_REANCHOR_RADIUS as _CAST_TARGET_CAMERA_SHIFT_REANCHOR_RADIUS,
    _CAST_TARGET_HIT_RADIUS as _CAST_TARGET_HIT_RADIUS,
    _COASTAL_CAST_VERIFY_RADIUS as _COASTAL_CAST_VERIFY_RADIUS,
    _COASTAL_CAST_RECHECK_DRIFT as _COASTAL_CAST_RECHECK_DRIFT,
    _COASTAL_CAST_CENTER_MIN_OFFSET as _COASTAL_CAST_CENTER_MIN_OFFSET,
    _COASTAL_CAST_CENTER_SECOND_MIN_OFFSET as _COASTAL_CAST_CENTER_SECOND_MIN_OFFSET,
    _FLICK_CAST_CENTER_MIN_OFFSET as _FLICK_CAST_CENTER_MIN_OFFSET,
    _FLICK_CAST_CENTER_SECOND_MIN_OFFSET as _FLICK_CAST_CENTER_SECOND_MIN_OFFSET,
    _COASTAL_CAST_CENTER_MAX_STEP as _COASTAL_CAST_CENTER_MAX_STEP,
    _COASTAL_CAST_CENTER_STEP_FRACTION as _COASTAL_CAST_CENTER_STEP_FRACTION,
    _COASTAL_CAST_CENTER_SECOND_STEP_FRACTION as _COASTAL_CAST_CENTER_SECOND_STEP_FRACTION,
    _COASTAL_CAST_CENTER_MAX_NUDGES as _COASTAL_CAST_CENTER_MAX_NUDGES,
    _COASTAL_CAST_SAFE_RELEASE_MAX_OFFSET as _COASTAL_CAST_SAFE_RELEASE_MAX_OFFSET,
    _COASTAL_CAST_MOVING_SKIP_MAX_OFFSET as _COASTAL_CAST_MOVING_SKIP_MAX_OFFSET,
    _POND_RELEASE_TOLERANCE_PX as _POND_RELEASE_TOLERANCE_PX,
    _COASTAL_CAST_CENTER_RECHECK_HEADROOM_S as _COASTAL_CAST_CENTER_RECHECK_HEADROOM_S,
    _CAST_AIM_STEP_SETTLE_S as _CAST_AIM_STEP_SETTLE_S,
    _CAST_FLICK_STEP_SETTLE_S as _CAST_FLICK_STEP_SETTLE_S,
    _CAST_DIRECT_SETTLE_S as _CAST_DIRECT_SETTLE_S,
    _CAST_FLICK_DIRECT_SETTLE_S as _CAST_FLICK_DIRECT_SETTLE_S,
    _CAST_DIRECT_SAMPLE_GAP_S as _CAST_DIRECT_SAMPLE_GAP_S,
    _CAST_FLICK_SAMPLE_GAP_S as _CAST_FLICK_SAMPLE_GAP_S,
    _CAST_DIRECT_MAX_TRAVEL_ERROR as _CAST_DIRECT_MAX_TRAVEL_ERROR,
    _CAST_DIRECT_MAX_SAMPLES as _CAST_DIRECT_MAX_SAMPLES,
    _CAST_RESPONSE_TIMEOUT_S as _CAST_RESPONSE_TIMEOUT_S,
    _CAST_CHUNK_GAP_S as _CAST_CHUNK_GAP_S,
    _CAST_MAX_CHUNKS as _CAST_MAX_CHUNKS,
    _CAST_DIRECT_MIN_DISTANCE as _CAST_DIRECT_MIN_DISTANCE,
    _CAST_DIRECT_NEAR_PX as _CAST_DIRECT_NEAR_PX,
    _CAST_DIRECT_DRIFT_PX as _CAST_DIRECT_DRIFT_PX,
    _CAST_MOVING_SPEED as _CAST_MOVING_SPEED,
    _CAST_LEAD_MAX_PX as _CAST_LEAD_MAX_PX,
    _CAST_VELOCITY_HISTORY_MAX as _CAST_VELOCITY_HISTORY_MAX,
    _CAST_VELOCITY_HISTORY_WINDOW_S as _CAST_VELOCITY_HISTORY_WINDOW_S,
    _CAST_SPEED_SHOCK_MIN_DELTA_PX_S as _CAST_SPEED_SHOCK_MIN_DELTA_PX_S,
    _CAST_SPEED_SHOCK_RATIO as _CAST_SPEED_SHOCK_RATIO,
    _CAST_SPEED_SHOCK_MAX_GAP_S as _CAST_SPEED_SHOCK_MAX_GAP_S,
    CoastalCastStrategySpec as CoastalCastStrategySpec,
    DEFAULT_COASTAL_CAST_STRATEGY as DEFAULT_COASTAL_CAST_STRATEGY,
    COASTAL_CAST_STRATEGY_SPECS as COASTAL_CAST_STRATEGY_SPECS,
    normalize_coastal_cast_strategy as normalize_coastal_cast_strategy,
    resolve_coastal_cast_strategy as resolve_coastal_cast_strategy,
    DEFAULT_INLAND_CAST_STRATEGY as DEFAULT_INLAND_CAST_STRATEGY,
    INLAND_CAST_STRATEGY_SPECS as INLAND_CAST_STRATEGY_SPECS,
    normalize_inland_cast_strategy as normalize_inland_cast_strategy,
    resolve_inland_cast_strategy as resolve_inland_cast_strategy,
)
from .coastal.reticle_detector import (
    _BOBBER_SCALES as _BOBBER_SCALES,
    _BOBBER_MATCH_THRESHOLD as _BOBBER_MATCH_THRESHOLD,
    _ELLIPSE_THETAS as _ELLIPSE_THETAS,
    _ELLIPSE_COS as _ELLIPSE_COS,
    _ELLIPSE_SIN as _ELLIPSE_SIN,
    _RED_THETAS as _RED_THETAS,
    _RED_COS as _RED_COS,
    _RED_SIN as _RED_SIN,
    CoastalVision as CoastalVision,
    detect_runtime_reticle as detect_runtime_reticle,
)
from .coastal.shadow_detector import (
    _BEACON_THETAS as _BEACON_THETAS,
    _BEACON_COS as _BEACON_COS,
    _BEACON_SIN as _BEACON_SIN,
    _masked_local_means as _masked_local_means,
    _masked_local_mean as _masked_local_mean,
    _has_nearby_bullseye_beacon as _has_nearby_bullseye_beacon,
    detect_fish_shadows as detect_fish_shadows,
)
from .coastal.contour_planner import (
    ShoreFeatures as ShoreFeatures,
    _SHORE_ORB as _SHORE_ORB,
    _SHORE_BF as _SHORE_BF,
    detect_ocean_side as detect_ocean_side,
    extend_ocean_with_surf as extend_ocean_with_surf,
    _row_shoreline_edge as _row_shoreline_edge,
    analyze_coastline as analyze_coastline,
    plan_coastal_contour_2d as plan_coastal_contour_2d,
    coastal_scene_motion as coastal_scene_motion,
    extract_shore_features as extract_shore_features,
    match_shore_progress as match_shore_progress,
)
from .coastal.adaptive_tracker import (
    _CalibBaseline as _CalibBaseline,
    _ReticleGain as _ReticleGain,
    _VerifyRejectStreak as _VerifyRejectStreak,
    _OceanEmaState as _OceanEmaState,
    _IndependentGainTrial as _IndependentGainTrial,
    _IndependentGainHistory as _IndependentGainHistory,
    CoastalAdaptiveTracker as CoastalAdaptiveTracker,
)
from .coastal.ocean_mask import (
    build_hud_mask as build_hud_mask,
    _cast_hud_mask as _cast_hud_mask,
    _fish_hud_mask as _fish_hud_mask,
    whiteness_highpass as whiteness_highpass,
    _fast_morph_close as _fast_morph_close,
    _segment_open_ocean_static as _segment_open_ocean_static,
    _extract_ema_tracked_ocean as _extract_ema_tracked_ocean,
    segment_coastal_scene as segment_coastal_scene,
    segment_open_ocean as segment_open_ocean,
)
from .coastal.reticle_servo import (
    _split_reticle_move as _split_reticle_move,
    _ReticleServo as _ReticleServo,
    _AdaptiveReticleServo as _AdaptiveReticleServo,
)
from .coastal.target_tracking import (
    _fish_tracking_radius as _fish_tracking_radius,
    _POND_IDENTITY_SPEED as _POND_IDENTITY_SPEED,
    _POND_IDENTITY_SLACK as _POND_IDENTITY_SLACK,
    _pond_identity_radius as _pond_identity_radius,
    _pond_projected_target as _pond_projected_target,
    capture_view_scale as capture_view_scale,
    _ref_dist as _ref_dist,
    _is_pond_target as _is_pond_target,
    _subpixel_peak_2d as _subpixel_peak_2d,
    _estimate_aim_bg_shift as _estimate_aim_bg_shift,
    _AimCameraMotionTracker as _AimCameraMotionTracker,
    _ReticleHistory as _ReticleHistory,
    _ai_conf_of as _ai_conf_of,
    _TrackedFish as _TrackedFish,
    _AwaitingTarget as _AwaitingTarget,
    _ApproachTarget as _ApproachTarget,
    _MicroProbing as _MicroProbing,
    _AimPhase as _AimPhase,
    _phase_target as _phase_target,
    _phase_first_live_snap as _phase_first_live_snap,
    _NudgeHit as _NudgeHit,
    _NudgeSlipped as _NudgeSlipped,
    _NudgeOutcome as _NudgeOutcome,
    _accept_any_reticle as _accept_any_reticle,
)
from .coastal.aim_state import (
    _CastResponse as _CastResponse,
    _AimEvidence as _AimEvidence,
    _ExitHitLocked as _ExitHitLocked,
    _ExitNeedCancelPull as _ExitNeedCancelPull,
    _ExitStaminaExhausted as _ExitStaminaExhausted,
    _ExitUserStopped as _ExitUserStopped,
    _LoopExit as _LoopExit,
    _ReleaseCastNow as _ReleaseCastNow,
    _ReleaseCancelled as _ReleaseCancelled,
    _ReleaseStamina as _ReleaseStamina,
    _ReleaseStopped as _ReleaseStopped,
    _ReleasePlan as _ReleasePlan,
    _refresh_phase_from_scan as _refresh_phase_from_scan,
    _ReticleServoLike as _ReticleServoLike,
    _update_clamp_state as _update_clamp_state,
    _SteeringMove as _SteeringMove,
    _compute_steering_step as _compute_steering_step,
    _pond_intercept as _pond_intercept,
    _publish_aim_focus as _publish_aim_focus,
)
from .coastal.cast_confirmation import (
    _execute_cancel_pull as _execute_cancel_pull,
    _RecheckContinue as _RecheckContinue,
    _UnseenConfirmState as _UnseenConfirmState,
    _confirm_unseen_hit_fresh_frame as _confirm_unseen_hit_fresh_frame,
    _VerifiedHitOutcome as _VerifiedHitOutcome,
    _DirectHitConfirmed as _DirectHitConfirmed,
    _DirectHitSlipped as _DirectHitSlipped,
    _DirectHitOutcome as _DirectHitOutcome,
    _pond_packet_size as _pond_packet_size,
    _observe_pond_response as _observe_pond_response,
    _observe_flick as _observe_flick,
    _plan_verified_center_nudge as _plan_verified_center_nudge,
    _pond_recheck_targets as _pond_recheck_targets,
    _confirm_verified_hit as _confirm_verified_hit,
    _confirm_direct_hit as _confirm_direct_hit,
    _settle_cancelled_release as _settle_cancelled_release,
)
from .coastal.flick_response import (
    _FlickGateAction as _FlickGateAction,
    _evaluate_flick_response_timeout as _evaluate_flick_response_timeout,
    _FlickSettler as _FlickSettler,
    _reset_recovery as _reset_recovery,
    _ReticleReveal as _ReticleReveal,
    _record_flick_input as _record_flick_input,
)
from .coastal.aim_and_cast import (
    _show_aim_reticle as _show_aim_reticle,
    _show_missing_reticle as _show_missing_reticle,
    aim_and_cast_reticle as aim_and_cast_reticle,
)


class _CoastalVisionModule(_ModuleType):
    """Keep replacements of legacy globals visible to their original callers."""

    def __setattr__(self, name: str, value: object) -> None:
        if name in vars(self) and not name.startswith("__"):
            for module in (
                _models,
                _cast_settings,
                _reticle_detector,
                _shadow_detector,
                _contour_planner,
                _adaptive_tracker,
                _ocean_mask,
                _reticle_servo,
                _target_tracking,
                _aim_state,
                _cast_confirmation,
                _flick_response,
                _aim_and_cast,
            ):
                if name in vars(module) and vars(module)[name] is vars(self)[name]:
                    setattr(module, name, value)
        super().__setattr__(name, value)


_sys.modules[__name__].__class__ = _CoastalVisionModule

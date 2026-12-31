"""Coastal fishing cast settings."""

from __future__ import annotations

from dataclasses import dataclass


# A single cast may refine a stable gain by at most 3% per axis.  This applies
# symmetrically: both suspicious increases and decreases are rejected.
CAST_AIM_GUARDED_GAIN_TOLERANCE = 0.03
# Gain learning keeps the newest valid proposal per axis as the comparison
# anchor.  A new clean sample is compared with it; two agreeing samples commit
# immediately, including in a short session.
CAST_AIM_GUARDED_MIN_SAMPLES = 2
# One half of the mean adjacent-proposal change seen in the 2026-12-18
# overnight run, expressed relative to the baseline gain per axis.  The
# overnight run's mean adjacent change was about x 0.02407 / y 0.03699.
CAST_AIM_GUARDED_SPREAD_TOLERANCE = (0.002106, 0.002543)
# When a followable fish finally slows into the predictive band, use half the
# calculated lead briefly so the reticle settles before taking the full lead.
CAST_AIM_LEAD_TRANSITION_S = 0.35


_MICRO_SWEEP_OFFSETS: tuple[tuple[int, int], ...] = (
    (42, 0),
    (28, -32),
    (-28, -32),
    (-42, 0),
    (-28, 32),
    (28, 32),
)


_CAST_TARGET_SNAP_RADIUS = 210.0
_CAST_TARGET_CAMERA_SHIFT_REANCHOR_RADIUS = 460.0
_CAST_TARGET_HIT_RADIUS = 135.0
_COASTAL_CAST_VERIFY_RADIUS = 85.0  # Screen pixels at the normalized 1280x720 resolution.
_COASTAL_CAST_RECHECK_DRIFT = 40.0
_COASTAL_CAST_CENTER_MIN_OFFSET = 17.0
_COASTAL_CAST_CENTER_SECOND_MIN_OFFSET = 18.0
_FLICK_CAST_CENTER_MIN_OFFSET = 23.0
_FLICK_CAST_CENTER_SECOND_MIN_OFFSET = 25.0
_COASTAL_CAST_CENTER_MAX_STEP = 52.0
_COASTAL_CAST_CENTER_STEP_FRACTION = 0.80
_COASTAL_CAST_CENTER_SECOND_STEP_FRACTION = 0.70
_COASTAL_CAST_CENTER_MAX_NUDGES = 2
# Offsets at or beyond this are too far off-center to release on a solid lock.
# The fast two-step cast still applies below it; larger offsets must recenter
# (one bounded nudge when available) or keep aiming instead of direct release.
_COASTAL_CAST_SAFE_RELEASE_MAX_OFFSET = 40.0
_COASTAL_CAST_MOVING_SKIP_MAX_OFFSET = 32.0
_POND_RELEASE_TOLERANCE_PX = 40.0
_COASTAL_CAST_CENTER_RECHECK_HEADROOM_S = 0.18
_CAST_AIM_STEP_SETTLE_S = 0.065
_CAST_FLICK_STEP_SETTLE_S = 0.050
_CAST_DIRECT_SETTLE_S = 0.120
_CAST_FLICK_DIRECT_SETTLE_S = 0.095
_CAST_DIRECT_SAMPLE_GAP_S = 0.030
_CAST_FLICK_SAMPLE_GAP_S = 0.015
_CAST_DIRECT_MAX_TRAVEL_ERROR = 0.25
_CAST_DIRECT_MAX_SAMPLES = 8
_CAST_RESPONSE_TIMEOUT_S = 0.45
_CAST_CHUNK_GAP_S = 0.012
_CAST_MAX_CHUNKS = 16  # At most 180 ms of inter-chunk delays.
_CAST_DIRECT_MIN_DISTANCE = 75.0
_CAST_DIRECT_NEAR_PX = 50.0
_CAST_DIRECT_DRIFT_PX = 8.0
_CAST_MOVING_SPEED = 26.0  # normalized screen pixels per second
_CAST_LEAD_MAX_PX = 28.0
# A short, time-bounded velocity window: enough samples to reject a single
# tracking jump, without letting old motion dominate a change of speed.
_CAST_VELOCITY_HISTORY_MAX = 5
_CAST_VELOCITY_HISTORY_WINDOW_S = 0.60
# A sudden change inside the releasable speed range makes the current cast a
# mixed-speed sample.  Do not compare across long gaps or follow-band readings.
_CAST_SPEED_SHOCK_MIN_DELTA_PX_S = 30.0
_CAST_SPEED_SHOCK_RATIO = 0.50
_CAST_SPEED_SHOCK_MAX_GAP_S = 0.30


@dataclass(frozen=True)
class CoastalCastStrategySpec:
    """Behavior parameters for a selectable coastal patrol casting strategy."""

    key: str
    label_zh: str
    verify_fish_before_release: bool
    predictive_lead: bool
    direct_first_move: bool = False
    aim_engine: str = "legacy"


DEFAULT_COASTAL_CAST_STRATEGY = "flick_cast"
COASTAL_CAST_STRATEGY_SPECS: dict[str, CoastalCastStrategySpec] = {
    "flick_cast": CoastalCastStrategySpec(
        key="flick_cast",
        label_zh="直推快瞄",
        verify_fish_before_release=True,
        predictive_lead=True,
        direct_first_move=True,
    ),
    "center_recheck": CoastalCastStrategySpec(
        key="center_recheck",
        label_zh="落点复核微调",
        verify_fish_before_release=True,
        predictive_lead=True,
    ),
    "adaptive_flick": CoastalCastStrategySpec(
        key="adaptive_flick",
        label_zh="甩狙 2.0",
        verify_fish_before_release=True,
        predictive_lead=False,
        direct_first_move=True,
    ),
    "independent_reticle": CoastalCastStrategySpec(
        key="independent_reticle",
        label_zh="独立标定瞄准",
        verify_fish_before_release=True,
        predictive_lead=False,
        # Use a capped direct first move (80% in the independent entry) so far
        # targets are reached in far fewer feedback steps without the old
        # full-distance flick that could cross the fish and time out.
        direct_first_move=True,
        aim_engine="independent",
    ),
}


def normalize_coastal_cast_strategy(raw: object) -> str:
    """Normalize coastal casting strategy to a registered strategy key."""
    val = str(raw or DEFAULT_COASTAL_CAST_STRATEGY).strip().lower()
    return val if val in COASTAL_CAST_STRATEGY_SPECS else DEFAULT_COASTAL_CAST_STRATEGY


def resolve_coastal_cast_strategy(raw: object) -> CoastalCastStrategySpec:
    """Resolve a coastal casting strategy key into its behavior specification."""
    return COASTAL_CAST_STRATEGY_SPECS[normalize_coastal_cast_strategy(raw)]


DEFAULT_INLAND_CAST_STRATEGY = "predictive_flick"
INLAND_CAST_STRATEGY_SPECS: dict[str, CoastalCastStrategySpec] = {
    "predictive_flick": CoastalCastStrategySpec(
        key="predictive_flick",
        label_zh="预判快瞄",
        verify_fish_before_release=True,
        predictive_lead=True,
        direct_first_move=True,
    ),
    **COASTAL_CAST_STRATEGY_SPECS,
}


def normalize_inland_cast_strategy(raw: object) -> str:
    """Normalize inland pond casting strategy to a registered strategy key."""
    val = str(raw or DEFAULT_INLAND_CAST_STRATEGY).strip().lower()
    return val if val in INLAND_CAST_STRATEGY_SPECS else DEFAULT_INLAND_CAST_STRATEGY


def resolve_inland_cast_strategy(raw: object) -> CoastalCastStrategySpec:
    """Resolve an inland pond casting strategy key into its behavior specification."""
    return INLAND_CAST_STRATEGY_SPECS[normalize_inland_cast_strategy(raw)]

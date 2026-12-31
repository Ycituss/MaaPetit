from __future__ import annotations

from obsyc.agent.coastal_vision import COAST_RED_LINE_ROI
from obsyc.agent.fishing_shared import CastReelPolicy, FishingModeConfig
from obsyc.agent.game_keys import Binding
from obsyc.agent.navigation.beacon_nav import VK_LSHIFT


PATROL_TICK_S: float = 0.12
STEP_UNIT_S: float = 0.24
FISH_CONFIRM_SETTLE_S: float = 0.12
FISH_CONFIRM_WALKING_SETTLE_S: float = 0.045
FISH_CONFIRM_STATIONARY_INTERVAL_S: float = 0.045
FISH_CONFIRM_STATIONARY_MIN_WAIT_S: float = 0.015
FLICK_CHAIN_INTERVAL_S = 0.045
FLICK_CHAIN_MIN_WAIT_S = 0.015
FISH_CONFIRM_MATCH_PX: float = 95.0
RIPPLE_CHECK_AFTER_S: float = 1.0  # Start observing the float, not yet protecting the cast.
RIPPLE_SPLASH_END_S: float = 1.35  # Only the first burst can be the landing splash.
ESCAPE_CHECK_AFTER_S: float = 2.6
ESCAPE_EMPTY_CHECK_AFTER_S: float = 11.5
ESCAPE_STALE_CHECK_AFTER_S: float = 7.5
ESCAPE_CHECK_INTERVAL_S: float = 0.35
ESCAPE_CHECK_RADIUS_PX: float = 105.0
ESCAPE_FLICK_BOBBER_MAX_OFFSET_PX: float = 65.0
ESCAPE_STALE_RADIUS_PX: float = 75.0
ESCAPE_APPROACHING_MAX_RADIUS_PX: float = 165.0
ESCAPE_APPROACHING_MIN_STEP_PX: float = 12.0
ESCAPE_MISS_STREAK: int = 3
ESCAPE_EMPTY_MISS_STREAK: int = 5
ESCAPE_POST_RIPPLE_CHECK_AFTER_S: float = 12.5
ESCAPE_POST_RIPPLE_CHECK_INTERVAL_S: float = 0.65
ESCAPE_POST_RIPPLE_RADIUS_PX: float = 140.0
ESCAPE_POST_RIPPLE_MISS_STREAK: int = 3
ESCAPE_MIN_WATER_PX_FOR_EMPTY: int = 10000
ESCAPE_WEAK_RECHECK_CONF_FISH: float = 0.16
RECAST_SEARCH_RADIUS_PX: float = 300.0
RECAST_SAME_SPOT_MIN_DIST_PX: float = 30.0
MAX_CHAINED_SCHOOL_CATCHES: int = 8
MAX_MISSING_LINE_TICKS: int = 12
MAX_TURNAROUND_STREAK: int = 2
DEAD_END_CONFIRM_TICKS: int = 3
# Near a bend or the end of the line, walk in pulses and let go of `W` before the next capture: holding it
# through 0.1-0.3 s of capture + segmentation + fish detection carried the character ~1 tile past corners
# (onto the pond side, or round the wrong way at the next corner, issue #619).
CAREFUL_PREVIEW_DEG: float = 26.0
CAREFUL_BEARING_DEG: float = 20.0
CAREFUL_REACH_PX: float = 200.0
CAREFUL_PULSE_S: float = 0.22
# Once turning in place, keep turning until the line is this close to straight ahead. Walking off at ~18 deg
# left the last fifth of a 90 deg corner to the walking steer, which turns only a few degrees a step: the
# character set off diagonally and drifted about one path width to the outside of the bend (issue #619).
PIVOT_EXIT_DEG: float = 6.0
PIVOT_SETTLE_S: float = 0.065
# The walking steer's gains are camera `dx` per degree of bearing, so on a less sensitive camera it turns less per
# step: at ~20 px/deg it corrected 1-2 deg a step, and after a corner the character crossed the line and walked on
# ~70 px past it on the outside of the bend for 2-3 s (issue #619). Turning in place measures the camera (the
# character stands still, so the bearing changes only with the camera), and the walking gains are scaled to
# correct as much per step as on the most sensitive camera expected.
STEER_REF_PX_PER_DEG: float = 8.0
STEER_MAX_SCALE: float = 3.0
CAM_CALIBRATION_MIN_SAMPLES: int = 3
CAM_CALIBRATION_MIN_DX: int = 40
CAM_CALIBRATION_MIN_TURN_DEG: float = 2.0
CAM_CALIBRATION_MIN_PX_PER_DEG: float = 1.5
CAM_CALIBRATION_MAX_PX_PER_DEG: float = 60.0
CAM_CALIBRATION_MAX_SYNTH_BEARING_DEG: float = 91.5
CAM_CALIBRATION_MAX_DIST_JUMP_PX: float = 60.0
PIVOT_DAMPED_MIN_DX: int = 12
PIVOT_ESCAPE_FLIP_STREAK: int = 3
PIVOT_ESCAPE_FLIP_MAX_BEARING_DEG: float = 22.0
PIVOT_ESCAPE_MAX_TICKS: int = 10
PIVOT_ESCAPE_MAX_BEARING_DEG: float = 35.0
MISSING_LINE_RESET_STREAK: int = 2
MISSING_LINE_STABLE_BEARING_DEG: float = 45.0
MAX_NON_PROGRESS_SEARCH_TICKS: int = 16
VITALITY_OCR_INTERVAL_S: float = 30.0
VITALITY_PILL_OCR_COOLDOWN_S: float = 1.0
_MISSING_SECTOR_SWEEP_STEPS: tuple[int, ...] = (1, 1, -3, -1, -1, 4, 1, 1, -5, -1)
# Once the camera is measured, the second step of a turn in place covers most of the bearing left in one move,
# and measured steps finish it closer to the line ahead: at ~20 px/deg the turn otherwise took 7 steps and ~3 s a
# corner and set off ~5 deg short (issue #619). The first step stays the usual one, so a single frame that misreads
# something as the line turns the camera no farther than before. The move goes out in pieces no larger than the
# steps the camera was measured with.
PIVOT_EXIT_MEASURED_DEG: float = 3.0
PIVOT_ONE_SHOT_FRACTION: float = 0.9
PIVOT_ONE_SHOT_MIN_DEG: float = 15.0
PIVOT_ONE_SHOT_PIECE_DX: int = 300
PIVOT_ONE_SHOT_PIECE_GAP_S: float = 0.018
PIVOT_ONE_SHOT_SETTLE_S: float = 0.10
# Confirmed sharp corners (`at_corner`) turn directly through the measured leg turn angle (e.g. ±90°)
# in one chunked sweep instead of creeping in small 300 px increments.
CORNER_DIRECT_TURN_FRACTION: float = 0.98
CORNER_PROBE_DX: int = 360
FAST_CALIBRATION_MIN_TURN_DEG: float = 8.0
# Decoupled geometric lane-keeping: camera aligns strictly to the white line's own heading (`line_heading_deg`),
# while `A`/`D` lateral trim closes signed cross-track offset (`signed_lateral_px`) during parallel `W` walking.
HEADING_STEER_DEADBAND_DEG: float = 5.0
HEADING_ALIGN_ENTER_DEG: float = 38.0
HEADING_ALIGN_EXIT_DEG: float = 7.0
HEADING_WALK_GAIN_FRACTION: float = 0.55
HEADING_WALK_MAX_DX: int = 240
HEADING_LATERAL_DEADBAND_PX: float = 24.0
STAIRCASE_LATERAL_DEADBAND_PX: float = 28.0
LATERAL_TRIM_GROUND_PX_PER_S: float = 210.0
LATERAL_TRIM_MIN_S: float = 0.05
LATERAL_TRIM_MAX_TICK_S: float = 0.20
# Alternating diagonal staircase (repeated 90-deg white-line steps): turn directly onto the corridor trend
# when entering at an angle, then hold `W` smoothly along the trend instead of stopping on each zig-zag step.
STAIRCASE_ALIGN_ENTER_DEG: float = 20.0
STAIRCASE_ALIGN_EXIT_DEG: float = 8.0
STAIRCASE_STEER_DEADBAND_DEG: float = 6.0
STAIRCASE_DIRECT_TURN_FRACTION: float = 0.92
# Walk straight on to a sharp corner (`white_line_corner_ahead_px`) and turn in place there. Turning as soon as the
# point ahead swung past 58 deg started the turn ~40-70 px (screen) short of the corner, and the character then
# walked the next leg on the grass inside the bend (issue #619). It goes on in standing `W` taps, accounting for
# release glide (`CORNER_TAP_GLIDE_PX`) and the shortest valid tap (`CORNER_TAP_MIN_S`, aligned with tree chopping's
# `WALK_DEAD_S`) so `ahead` in the 26-50 px window does not shoot past the 90° vertex onto outer grass (issue #1482).
# Still walking from the frame before, it lets go first: the frame lags the character, which glides on.
# Farther than `CORNER_MAX_AHEAD_PX` the near point may still be on the leg walked, which reads ~209 px wherever
# the corner is.
CORNER_TAP_PX_PER_S: float = 300.0
CORNER_TAP_PX_PER_S_MIN: float = 150.0
CORNER_TAP_PX_PER_S_MAX: float = 450.0
CORNER_TAP_MIN_S: float = 0.08
CORNER_TAP_GLIDE_PX: float = 12.0
# Upper clamp on observed minimum-tap displacement so a noisy misread frame cannot permanently lock out short taps.
CORNER_MIN_TAP_MAX_PX: float = 56.0
# One tap goes ~100 px at most and the rest is measured again: in one longer tap, a reading taken just after letting
# go (the character still gliding) or a speed learned low walked 35-55 px past the corner.
CORNER_TAP_MAX_S: float = 0.30
# Closer than this before the corner, turn where it stands rather than risk tapping past the vertex.
CORNER_ARRIVED_PX: float = 25.0
# Past the corner by more than this (`ahead < -CORNER_OVERSHOOT_BACK_PX`), recover backward onto the vertex before
# pivoting instead of turning in place on the outer grass (issue #1482). On a clipped horizontal ribbon, true
# -24..-30 px overshoot reads around -15..-18 px, while normal arrivals stay >= -12 px.
CORNER_OVERSHOOT_BACK_PX: float = 15.0
# Fallback reverse distance when a corner tap overshoots past `rear_y` into a synthetic ±92° side-arm plan.
CORNER_OVERSHOOT_SIDE_ARM_BACK_PX: float = 35.0
# Standing `S` from a forward-facing stance first turns ~180 deg in place (`line_route.BACKWARD_TURN_S`).
CORNER_BACK_TURN_S: float = 0.135
CORNER_BACK_MIN_S: float = 0.14
CORNER_BACK_MAX_S: float = 0.35
# Strict bound on reverse recovery steps per corner approach so forward/backward oscillation is impossible.
CORNER_MAX_BACK_STEPS: int = 2
CORNER_SETTLE_S: float = 0.10
CORNER_TAP_FRESH_S: float = 1.5
# Patrol steps this far apart had a pause between them (a cast, a popup). The character often does not take the first
# tap after one, in whole or in part: that tap says nothing about being held up or about how fast it walks.
CORNER_PAUSE_S: float = 1.0
CORNER_MAX_AHEAD_PX: float = 200.0
CORNER_MIN_PROGRESS_PX: float = 8.0
# Taps in a row that get no nearer before it takes itself to be held up and turns where it stands. After a single one
# it turned 27-49 px short of the corner: the frame before had read the next leg tilted, the corner nearer than it was,
# or the character had not taken the tap.
CORNER_STALL_TAPS: int = 2
CORNER_MAX_STEPS: int = 6
# A bend seen this recently decides which arm to take when two are in view, and which way to search.
TURN_HINT_PREVIEW_DEG: float = 26.0
TURN_HINT_BEARING_DEG: float = 20.0
TURN_HINT_TICKS: int = 10
# Losing the line is only walked through on a long straight; elsewhere look for it standing still.
BLIND_WALK_TICKS: int = 2
SEARCH_STEP_DX: int = 260
# The zone around the character hides the last ~2.5 tiles of a line, so creep on toward an end that was
# seen ahead (further when the line ran straight) before turning round or stopping.
DEAD_END_CREEP_TICKS: int = 2
DEAD_END_CREEP_STRAIGHT_TICKS: int = 3
SHORE_APPROACH_MAX_PULSES: int = 5
SHORE_APPROACH_FIRST_PULSE_S: float = 0.34
SHORE_APPROACH_PULSE_S: float = 0.22
SHORE_APPROACH_MIN_PULSE_S: float = 0.12
SHORE_FACE_TURN_PULSE_S: float = 0.10
SHORE_APPROACH_TURN_OVERHEAD_S: float = 0.10
SHORE_APPROACH_STEP_OVERHEAD_S: float = 0.04
SHORE_APPROACH_WALK_PX_PER_S: float = 280.0
SHORE_APPROACH_SETTLE_S: float = 0.055
SHORE_AIRWALL_STALL_PX: float = 9.0
SHORE_AIRWALL_CONFIRM_STREAK: int = 2
# The bank between the white line and the water is free walking room. Hold that offset
# instead of strafing back, up to this far from the line. A stall there returns to the line.
BANK_SLACK_MAX_LATERAL_PX: float = 260.0
BANK_SLACK_STALL_STREAK: int = 2
SHORE_ALREADY_AT_EDGE_PX: float = 95.0
SHORE_EDGE_TARGET_PX: float = 85.0
SHORE_EDGE_TOUCH_PX: float = 115.0
SHORE_APPROACH_MAX_DISPLACEMENT_PX: float = 220.0
SHORE_APPROACH_MAX_LINE_DIST_PX: float = 290.0
SHORE_APPROACH_CLOSE_FISH_PX: float = 155.0
SHORE_RETURN_FIRST_PULSE_S: float = 0.34
SHORE_RETURN_PULSE_S: float = 0.22
SHORE_RETURN_MAX_FIRST_PULSE_S: float = 0.42
SHORE_RETURN_DONE_LINE_DIST_PX: float = 55.0
# Water-edge patrol starts ~50 px inland of the bank; stepping back only needs to recover that offset.
WATER_BANK_RETURN_DONE_LINE_DIST_PX: float = 24.0
_SHORE_FORESHORTENING_Y: float = 0.75
_OPPOSITE_MOVE_KEY: dict[str, str] = {
    "left": "right",
    "right": "left",
    "forward": "backward",
    "backward": "forward",
}
_LSHIFT_BINDING = Binding("key", VK_LSHIFT)

_INLAND_MODE_CONFIG = FishingModeConfig(
    mode_label="鱼塘自动钓鱼",
    pitch_steps=7,
    pitch_dy=200,
    pitch_settle_s=0.10,
)

_INLAND_CAST_REEL_POLICY = CastReelPolicy(
    unconfirmed_cast_log_fmt="第 {cast_idx} 次抛竿未确认入水，继续沿白线巡逻。",
    escaped_retract_log_fmt="第 {cast_idx} 竿落点附近鱼影已游走，提前收竿重寻。",
    incomplete_reel_log_fmt="第 {cast_idx} 竿收线未完成（{reel_outcome}），继续沿白线巡逻。",
    red_line_bounds=COAST_RED_LINE_ROI,
)

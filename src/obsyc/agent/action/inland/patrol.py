from __future__ import annotations

import math
import statistics
import time as wall_time
from collections.abc import Callable
from typing import Literal
from obsyc.agent import video_annotations
from obsyc.agent.daily.runtime import Runtime
from obsyc.agent.fishing_stop import FishingStopController
from obsyc.agent.game_view import hud_roi
from obsyc.agent.img_types import Frame
from obsyc.agent.inland_ai import InlandSegResult
from obsyc.agent.inland_fishing_vision import (
    INLAND_CORNER_TURN_MIN_DEG,
    SkipZone,
    shift_skip_zones,
)
from obsyc.agent.jump_vision import has_jump_prompt
from obsyc.agent.navigation.beacon_nav import SPRINT_GLOW_ROI, _is_sprinting
from obsyc.agent.navigation.controller import ForegroundInput
from obsyc.agent.navigation.inner_bank import InnerBankRoute
from obsyc.agent.navigation.line_contour import (
    LineContour2DPlan,
    plan_white_line_contour_2d,
    should_white_line_sprint,
    smooth_white_line_turnaround,
    white_line_corner_ahead_px,
    white_line_corner_leg_slope,
    white_line_corner_turn_deg,
    white_line_pivot_dx,
    white_line_rejoin_offset_px,
    white_line_steer_step,
)
from obsyc.agent.navigation.line_route import light_zh
from obsyc.agent.navigation.motion import JumpThrottler
from obsyc.agent.navigation.water_edge import WATER_EDGE_STANDOFF_PX
from obsyc.agent.task_control import task_time
from obsyc.agent.time_budget import timed
from obsyc.agent.tree_chopping.line import (
    GAME_DEFAULT_SUNRISE_H,
    GAME_DEFAULT_SUNSET_H,
    LineLight,
    game_hour_now,
    line_light,
    set_line_light,
)
from obsyc.agent.tree_chopping.vision import PLAYER_TILE_CENTER_XY
from .settings import (
    PATROL_TICK_S,
    STEP_UNIT_S,
    MAX_MISSING_LINE_TICKS,
    MAX_TURNAROUND_STREAK,
    DEAD_END_CONFIRM_TICKS,
    CAREFUL_PREVIEW_DEG,
    CAREFUL_BEARING_DEG,
    CAREFUL_REACH_PX,
    CAREFUL_PULSE_S,
    PIVOT_EXIT_DEG,
    PIVOT_SETTLE_S,
    STEER_REF_PX_PER_DEG,
    STEER_MAX_SCALE,
    CAM_CALIBRATION_MIN_SAMPLES,
    CAM_CALIBRATION_MIN_DX,
    CAM_CALIBRATION_MIN_TURN_DEG,
    CAM_CALIBRATION_MIN_PX_PER_DEG,
    CAM_CALIBRATION_MAX_PX_PER_DEG,
    CAM_CALIBRATION_MAX_SYNTH_BEARING_DEG,
    CAM_CALIBRATION_MAX_DIST_JUMP_PX,
    PIVOT_DAMPED_MIN_DX,
    PIVOT_ESCAPE_FLIP_STREAK,
    PIVOT_ESCAPE_FLIP_MAX_BEARING_DEG,
    PIVOT_ESCAPE_MAX_TICKS,
    PIVOT_ESCAPE_MAX_BEARING_DEG,
    MISSING_LINE_RESET_STREAK,
    MISSING_LINE_STABLE_BEARING_DEG,
    MAX_NON_PROGRESS_SEARCH_TICKS,
    _MISSING_SECTOR_SWEEP_STEPS,
    PIVOT_EXIT_MEASURED_DEG,
    PIVOT_ONE_SHOT_FRACTION,
    PIVOT_ONE_SHOT_MIN_DEG,
    PIVOT_ONE_SHOT_PIECE_DX,
    PIVOT_ONE_SHOT_PIECE_GAP_S,
    PIVOT_ONE_SHOT_SETTLE_S,
    CORNER_DIRECT_TURN_FRACTION,
    CORNER_PROBE_DX,
    FAST_CALIBRATION_MIN_TURN_DEG,
    HEADING_STEER_DEADBAND_DEG,
    HEADING_ALIGN_ENTER_DEG,
    HEADING_ALIGN_EXIT_DEG,
    HEADING_WALK_GAIN_FRACTION,
    HEADING_WALK_MAX_DX,
    HEADING_LATERAL_DEADBAND_PX,
    STAIRCASE_LATERAL_DEADBAND_PX,
    LATERAL_TRIM_GROUND_PX_PER_S,
    LATERAL_TRIM_MIN_S,
    LATERAL_TRIM_MAX_TICK_S,
    STAIRCASE_ALIGN_ENTER_DEG,
    STAIRCASE_ALIGN_EXIT_DEG,
    STAIRCASE_STEER_DEADBAND_DEG,
    STAIRCASE_DIRECT_TURN_FRACTION,
    CORNER_TAP_PX_PER_S,
    CORNER_TAP_PX_PER_S_MIN,
    CORNER_TAP_PX_PER_S_MAX,
    CORNER_TAP_MIN_S,
    CORNER_TAP_GLIDE_PX,
    CORNER_MIN_TAP_MAX_PX,
    CORNER_TAP_MAX_S,
    CORNER_ARRIVED_PX,
    CORNER_OVERSHOOT_BACK_PX,
    CORNER_OVERSHOOT_SIDE_ARM_BACK_PX,
    CORNER_BACK_TURN_S,
    CORNER_BACK_MIN_S,
    CORNER_BACK_MAX_S,
    CORNER_MAX_BACK_STEPS,
    CORNER_SETTLE_S,
    CORNER_TAP_FRESH_S,
    CORNER_PAUSE_S,
    CORNER_MAX_AHEAD_PX,
    CORNER_MIN_PROGRESS_PX,
    CORNER_STALL_TAPS,
    CORNER_MAX_STEPS,
    TURN_HINT_PREVIEW_DEG,
    TURN_HINT_BEARING_DEG,
    TURN_HINT_TICKS,
    BLIND_WALK_TICKS,
    SEARCH_STEP_DX,
    DEAD_END_CREEP_TICKS,
    DEAD_END_CREEP_STRAIGHT_TICKS,
    SHORE_APPROACH_WALK_PX_PER_S,
    SHORE_AIRWALL_STALL_PX,
    BANK_SLACK_MAX_LATERAL_PX,
    BANK_SLACK_STALL_STREAK,
    SHORE_RETURN_MAX_FIRST_PULSE_S,
    SHORE_RETURN_DONE_LINE_DIST_PX,
    _SHORE_FORESHORTENING_Y,
    _OPPOSITE_MOVE_KEY,
    _LSHIFT_BINDING,
)
from .state import _ShoreApproachResult
from .shore import _shore_move_dir_unit, PlanLineFn, RouteEndMode


_BANK_REPITCH_TURNS = 6
_BANK_RESUME_STEPS = 3
_BANK_LOCK_REVERSALS = 5
_BANK_LARGE_TURN_DX = 90


def _safe_is_sprinting(frame: Frame, *, horizontal_scale: float = 1.0) -> bool:
    if frame.ndim != 3 or frame.size == 0:
        return False
    rx, ry, rw, rh = hud_roi(SPRINT_GLOW_ROI, horizontal_scale)
    if frame.shape[0] < ry + rh or frame.shape[1] < rx + rw:
        return False
    return bool(_is_sprinting(frame, horizontal_scale=horizontal_scale))


def _plan_upcoming_turn_deg(plan: LineContour2DPlan) -> float:
    """Signed turn angle of an upcoming corner/staircase ahead (`>0` right, `<0` left), or `0.0`."""
    if not plan.found or plan.at_dead_end:
        return 0.0
    corner_turn = white_line_corner_turn_deg(plan)
    if corner_turn is not None and abs(corner_turn) >= INLAND_CORNER_TURN_MIN_DEG:
        return float(corner_turn)
    if plan.staircase_like and plan.line_heading_deg is not None and abs(plan.line_heading_deg) >= INLAND_CORNER_TURN_MIN_DEG:
        return float(plan.line_heading_deg)
    if plan.line_heading_deg is not None and abs(plan.line_heading_deg) >= INLAND_CORNER_TURN_MIN_DEG:
        return float(plan.line_heading_deg)
    if abs(plan.preview_bearing_deg) >= INLAND_CORNER_TURN_MIN_DEG:
        return float(plan.preview_bearing_deg)
    return 0.0


def _normalize_route_end_mode(raw: object) -> RouteEndMode:
    val = str(raw or "turnaround").strip().lower()
    return "stop" if val == "stop" else "turnaround"


PatrolStrategy = Literal["white_line", "white_line_legacy", "water_edge", "inner_bank"]


def _normalize_patrol_strategy(raw: object) -> PatrolStrategy:
    # Legacy configs/params may still carry "official"; it maps to the default white_line case.
    val = str(raw or "white_line").strip().lower().replace("-", "_")
    if val == "white_line_legacy":
        return "white_line_legacy"
    if val == "water_edge":
        return "water_edge"
    if val == "inner_bank":
        return "inner_bank"
    return "white_line"


def _timed_stop_label(stop_ctrl: FishingStopController) -> str:
    if stop_ctrl.timed_stop() == "no_catch_reached":
        return stop_ctrl.no_catch_reason_label()
    return stop_ctrl.duration_reason_label()


JUMP_COOLDOWN_S = 1.5
JUMP_FORWARD_S = 0.35
JUMP_LANDING_S = 1.0
JUMP_REJOIN_TIMEOUT_S = 2.5
JUMP_RETRY_DELAY_S = 2.5
JUMP_PROMPT_MISSES = 2
JUMP_REJOIN_FRAMES = 2
JUMP_REJOIN_BEARING_DEG = 40.0


class _PatrolJump:
    """Track one prompt episode and the subsequent white-line recovery per patrol."""

    def __init__(self, runtime: Runtime) -> None:
        self.throttle = JumpThrottler(cooldown_s=JUMP_COOLDOWN_S, sleep_fn=runtime.sleep)
        self.consumed = False
        self.retried = False
        self.recovering = False
        self.last_advance_at: float | None = None
        self._generation: int | None = None
        self._missing = 0
        self._visible = 0
        self._aligned = 0

    def interrupt(self) -> None:
        # A pause or overlay breaks consecutive observations, but cannot re-arm a held prompt.
        self.last_advance_at = None
        self._missing = 0
        self._visible = 0
        self._aligned = 0

    def observe(self, runtime: Runtime, adapter: ForegroundInput, frame: Frame, now: float) -> bool:
        generation = adapter.generation
        if generation != self._generation:
            self.interrupt()
            self._generation = generation
        if runtime.stopped or not adapter.foreground():
            self.interrupt()
            return False
        # Consume one completed straight step per observation, including short walking pulses.
        # Neither animation flicker nor waiting at a dead end counts as leaving a ledge.
        advanced_at, self.last_advance_at = self.last_advance_at, None
        if self.recovering:
            return False
        if self.consumed and (advanced_at is None or now - advanced_at > CORNER_PAUSE_S):
            self._missing = self._visible = 0
            return False
        visible = has_jump_prompt(
            frame,
            vertical_scale=getattr(runtime, "capture_vertical_scale", 1.0),
            horizontal_scale=getattr(runtime, "capture_horizontal_scale", 1.0),
        )
        if visible:
            self._missing = 0
            if not self.consumed:
                return True
            # Adjacent ledges can share a prompt, or the game may have missed the first press.
            if self.retried:
                return False
            self._visible += 1
            return self._visible >= 2 and now - self.throttle.last_jump_at >= JUMP_RETRY_DELAY_S
        self._visible = 0
        if self.consumed:
            self._missing += 1
            if self._missing >= JUMP_PROMPT_MISSES:
                self.consumed = False
                self.retried = False
        return False

    def wait_for_line(self, runtime: Runtime, frame: Frame, now: float, plan_fn: PlanLineFn) -> None:
        """Keep the normal patrol guard running while suppressing casts and turns in midair."""
        elapsed = now - self.throttle.last_jump_at
        if elapsed >= JUMP_REJOIN_TIMEOUT_S:
            runtime.log("跳跃后未能接续白线，恢复原有路线处理。", detail=True)
        else:
            if elapsed >= JUMP_LANDING_S:
                plan = plan_fn(frame)
                aligned = plan.found and not plan.at_dead_end and abs(plan.bearing_deg) <= JUMP_REJOIN_BEARING_DEG
                self._aligned = self._aligned + 1 if aligned else 0
            if self._aligned < JUMP_REJOIN_FRAMES:
                runtime.sleep(PATROL_TICK_S)
                return
            runtime.log("跳跃后已重新识别前方白线，继续巡逻。", detail=True)
        self.recovering = False
        self._aligned = 0


class _ContinuousLinePatrol:
    """Continuous `W` + Pure Pursuit + smart `Shift` sprint controller for white-line routes."""

    def __init__(
        self,
        *,
        plan_fn: PlanLineFn = plan_white_line_contour_2d,
        camera_move_fn: Callable[..., object] | None = None,
        sunrise_h: float = GAME_DEFAULT_SUNRISE_H,
        sunset_h: float = GAME_DEFAULT_SUNSET_H,
        dead_end_confirm_ticks: int = DEAD_END_CONFIRM_TICKS,
    ) -> None:
        from .. import inland_lake_fishing as action

        self.inner_bank: InnerBankRoute | None = None
        self.jump: _PatrolJump | None = None
        self._plan_fn = plan_fn
        self._cam = (lambda *a, **kw: action.relative_camera(*a, **kw)) if camera_move_fn is None else camera_move_fn
        self._sunrise_h: float = float(sunrise_h)
        self._sunset_h: float = float(sunset_h)
        self._dead_end_confirm_ticks: int = max(1, int(dead_end_confirm_ticks))
        self.walking: bool = False
        self.walk_seconds: float = 0.0
        self.last_bearing_deg: float = 0.0
        self.straight_ticks: int = 0
        self.missing_ticks: int = 0
        self.dead_end_ticks: int = 0
        self.turnaround_streak: int = 0
        self.last_sprint_toggle_at: float = -999.0
        self.last_sprint_stop_at: float = -999.0
        self.last_sprint_frame: Frame | None = None
        self.currently_sprinting: bool = False
        self.pivot_lock_sign: int = 0
        self._pivot_lock_ticks: int = 0
        self._pivot_cum_dx: int = 0
        self.pivoting: bool = False
        # Last turn-in-place step: (dx, bearing before it, dist_to_line before it, made standing still since the step
        # before and not just after a pause).
        self._last_pivot: tuple[int, float, float, bool] | None = None
        self._last_pivot_corridor: bool = False
        self._last_pivot_mode: Literal["bearing", "heading", "staircase"] = "bearing"
        self._cam_px_per_deg_samples: list[float] = []
        self._fast_px_per_deg: float | None = None
        self._one_shot_done: bool = False
        self._pivot_ticks: int = 0
        self._pivot_flip_streak: int = 0
        self._pivot_last_sign: int = 0
        self._missing_recovery_streak: int = 0
        self._missing_search_step: int = 0
        self._non_progress_search_ticks: int = 0
        # Walking on to a corner: standing `W` speed, steps taken, the last tap (px ahead before it, seconds held,
        # when, made first after a pause), taps in a row that got no nearer, the next leg's slope in each frame since
        # the camera last moved, whether to leave this corner to the usual steering, and whether the character
        # stands at it.
        self._corner_tap_px_per_s: float = CORNER_TAP_PX_PER_S
        self._corner_min_tap_px: float | None = None
        self._corner_steps: int = 0
        self._corner_back_steps: int = 0
        self._corner_last_tap: tuple[float, float, float, bool] | None = None
        self._corner_stalls: int = 0
        self._bank_rejoin: bool = False
        self._bank_stalls: int = 0
        self._bank_prev: Frame | None = None
        self._reset_bank_turns()
        self._corner_slopes: list[float] = []
        self._corner_skip: bool = False
        self.at_corner: bool = False
        self._corner_turn_deg: float | None = None
        # When the last step began, how long that step itself spent holding/settling, and whether this one follows a
        # pause (`CORNER_PAUSE_S`).
        self._last_step_at: float | None = None
        self._last_step_cost_s: float = 0.0
        self._after_pause: bool = False
        self._pause_reset_corner: bool = False
        self.turn_hint_sign: int = 0
        self._turn_hint_ticks: int = 0
        self._last_seen_straight: bool = False
        self._dead_end_creep_ticks: int = 0
        # Optional water-edge patrol: the planner follows the bank shoreline instead of the
        # painted white line (and falls back to the white line when the bank cannot be locked).
        self.water_edge_mode: bool = False
        self.using_white_fallback: bool = False
        # Classic pre-#896 white-line patrol: pure bearing pursuit without corridor heading/strafe
        # or calibrated one-shot corner turns.
        self.legacy_white_line: bool = False

    def configure_route(
        self,
        *,
        water_edge_mode: bool,
        legacy_white_line: bool,
        inner_bank: InnerBankRoute | None,
    ) -> None:
        """Set the route mode and initial bank route; call once before the first step."""
        self.water_edge_mode = water_edge_mode
        self.legacy_white_line = legacy_white_line
        self.inner_bank = inner_bank

    def seed_cam_calibration(self, px_per_deg: float) -> None:
        """Seed the camera calibration with a saved turn rate; replaces any samples learned so far."""
        self._cam_px_per_deg_samples = [px_per_deg] * CAM_CALIBRATION_MIN_SAMPLES

    def wait_for_landing(self, runtime: Runtime, frame: Frame, now: float) -> bool:
        if self.jump is None or not self.jump.recovering:
            return False
        self.jump.wait_for_line(runtime, frame, now, self._plan_fn)
        return True

    @property
    def grid_steps(self) -> int:
        return int(round(self.walk_seconds / STEP_UNIT_S))

    @property
    def preferred_side_sign(self) -> int:
        """Side the planner favors between two arms: the turn in progress, else the bend just seen."""
        if self.pivot_lock_sign != 0:
            return self.pivot_lock_sign
        return self.turn_hint_sign if self._turn_hint_ticks > 0 else 0

    @property
    def cam_px_per_deg(self) -> float | None:
        """Camera `dx` per degree of turn, measured while turning in place; `None` until a few turns are seen."""
        if len(self._cam_px_per_deg_samples) < CAM_CALIBRATION_MIN_SAMPLES:
            return None
        return float(statistics.median(self._cam_px_per_deg_samples))

    def _calibrate_camera(
        self,
        last_pivot: tuple[int, float, float, bool] | None,
        bearing_deg: float,
        dist_to_line_px: float = 0.0,
    ) -> None:
        """Learn `cam_px_per_deg` from the bearing change after a turn in place (the character stood still).

        The first step after walking is left out: the character is still sliding on, which also moves the bearing. So
        are a step from before a pause (fishing, a popup), synthetic ±92°/±95° reacquire bearings, and U-bend target
        jumps where `dist_to_line_px` shifts abruptly.
        """
        if last_pivot is None:
            return
        dx, before, dist_before, standing = last_pivot
        if not standing:
            return
        after = float(bearing_deg)
        if abs(before) >= CAM_CALIBRATION_MAX_SYNTH_BEARING_DEG or abs(after) >= CAM_CALIBRATION_MAX_SYNTH_BEARING_DEG:
            return
        if abs(float(dist_to_line_px) - dist_before) > CAM_CALIBRATION_MAX_DIST_JUMP_PX:
            return
        turned = after - before
        min_turn = max(CAM_CALIBRATION_MIN_TURN_DEG, 3.0 if abs(dx) < 80 else CAM_CALIBRATION_MIN_TURN_DEG)
        if abs(dx) < CAM_CALIBRATION_MIN_DX or abs(turned) < min_turn or dx * turned >= 0.0:
            return
        sample = -dx / turned
        if CAM_CALIBRATION_MIN_PX_PER_DEG <= sample <= CAM_CALIBRATION_MAX_PX_PER_DEG:
            self._cam_px_per_deg_samples = (self._cam_px_per_deg_samples + [sample])[-15:]
            if abs(turned) >= FAST_CALIBRATION_MIN_TURN_DEG:
                self._fast_px_per_deg = sample

    @property
    def _direct_turn_px_per_deg(self) -> float | None:
        return self.cam_px_per_deg if self.cam_px_per_deg is not None else self._fast_px_per_deg

    def _steer_scale(self) -> float:
        ppd = self.cam_px_per_deg
        if ppd is None:
            return 1.0
        return max(1.0, min(STEER_MAX_SCALE, ppd / STEER_REF_PX_PER_DEG))

    def _finish_turn_dx(self, bearing_deg: float) -> int:
        """Camera `dx` for a step that finishes a turn in place: measured once the camera is, else the usual step."""
        ppd = self.cam_px_per_deg
        if ppd is None:
            return white_line_pivot_dx(bearing_deg)
        dx = int(round(float(bearing_deg) * PIVOT_ONE_SHOT_FRACTION * ppd))
        return max(-PIVOT_ONE_SHOT_PIECE_DX, min(PIVOT_ONE_SHOT_PIECE_DX, dx))

    def _one_shot_dx(
        self,
        bearing_deg: float,
        yaw_dx: int,
        last_pivot: tuple[int, float, float, bool] | None,
    ) -> int | None:
        """Camera `dx` that turns most of `bearing_deg` at once, or `None` to take the usual step."""
        b = float(bearing_deg)
        ppd = self.cam_px_per_deg
        if (
            ppd is None
            or self._one_shot_done
            or last_pivot is None
            or last_pivot[0] * b <= 0.0
            or yaw_dx * b <= 0.0
            or abs(b) < PIVOT_ONE_SHOT_MIN_DEG
        ):
            return None
        dx = int(round(abs(b) * PIVOT_ONE_SHOT_FRACTION * ppd))
        if dx <= abs(yaw_dx):
            return None
        return dx if b > 0.0 else -dx

    def _turn_in_pieces(self, runtime: Runtime, dx: int) -> None:
        """Turn the camera by `dx` in moves of at most `PIVOT_ONE_SHOT_PIECE_DX`."""
        sign = 1 if dx > 0 else -1
        left = abs(int(dx))
        while left > 0 and not runtime.stopped:
            piece = min(PIVOT_ONE_SHOT_PIECE_DX, left)
            self._cam(runtime.controller, sign * piece, 0)
            left -= piece
            if left > 0:
                runtime.sleep(PIVOT_ONE_SHOT_PIECE_GAP_S)

    def reset_line_search(self) -> None:
        """Discard the exhausted search budget after an interruption, not after a single noisy frame."""
        self.missing_ticks = 0
        self._missing_recovery_streak = 0
        self._missing_search_step = 0
        self._non_progress_search_ticks = 0

    def _reset_pivot_lock(self) -> None:
        self.pivot_lock_sign = 0
        self._pivot_lock_ticks = 0
        self._pivot_cum_dx = 0

    def _reset_corner_approach(self) -> None:
        self.at_corner = False
        self._corner_turn_deg = None
        self._corner_last_tap = None
        self._corner_slopes.clear()
        self._corner_back_steps = 0

    def _learn_corner_tap(self, moved: float, held_s: float, *, learn_min_tap: bool = True) -> None:
        """Update standing forward tap speed and observed minimum-tap displacement."""
        sample = max(CORNER_TAP_PX_PER_S_MIN, min(CORNER_TAP_PX_PER_S_MAX, moved / held_s))
        self._corner_tap_px_per_s = 0.5 * (self._corner_tap_px_per_s + sample)
        if held_s <= CORNER_TAP_MIN_S + 1e-6:
            if learn_min_tap:
                step_sample = max(0.0, min(CORNER_MIN_TAP_MAX_PX, float(moved)))
                self._corner_min_tap_px = (
                    step_sample
                    if self._corner_min_tap_px is None
                    else 0.5 * (self._corner_min_tap_px + step_sample)
                )
        elif self._corner_min_tap_px is not None and float(moved) < self._corner_min_tap_px:
            self._corner_min_tap_px = 0.5 * (self._corner_min_tap_px + max(0.0, float(moved)))

    def _estimate_corner_tap_px(self, held_s: float) -> float:
        """Expected screen-y displacement (px) of a standing `W` tap held for `held_s`."""
        if float(held_s) <= CORNER_TAP_MIN_S + 1e-6 and self._corner_min_tap_px is not None:
            return self._corner_min_tap_px
        linear_px = float(held_s) * self._corner_tap_px_per_s + CORNER_TAP_GLIDE_PX
        if self._corner_min_tap_px is not None:
            return max(linear_px, self._corner_min_tap_px)
        return linear_px

    def _step_back_to_corner(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        frame: Frame,
        plan: LineContour2DPlan,
        *,
        now: float,
        overshoot_px: float,
        slopes: list[float],
    ) -> tuple[Literal["moved"], float]:
        """Take one bounded standing `S` tap to recover onto a 90° corner vertex after overshooting."""
        from .. import inland_lake_fishing as action

        self._corner_slopes = slopes
        self._bank_rejoin = True
        self.last_bearing_deg = plan.bearing_deg
        self._reset_pivot_lock()
        self.straight_ticks = 0
        self.sync_sprint(runtime, adapter, frame, now, want=False)
        if self.walking:
            self.stop_walk(adapter)
            self._last_step_cost_s = CORNER_SETTLE_S
            runtime.sleep(CORNER_SETTLE_S)
            return ("moved", 30.0)
        est_px = max(0.0, float(overshoot_px))
        if self._corner_back_steps == 0:
            held_s = max(
                CORNER_BACK_MIN_S,
                min(CORNER_BACK_MAX_S, CORNER_BACK_TURN_S + est_px / self._corner_tap_px_per_s),
            )
            backed_px = max(0.0, held_s - CORNER_BACK_TURN_S) * self._corner_tap_px_per_s
        else:
            held_s = max(
                CORNER_TAP_MIN_S,
                min(CORNER_BACK_MAX_S, (est_px - CORNER_TAP_GLIDE_PX) / self._corner_tap_px_per_s),
            )
            backed_px = held_s * self._corner_tap_px_per_s + CORNER_TAP_GLIDE_PX
        self._corner_back_steps += 1
        runtime.log(
            f"前方白线拐点已越过约 {est_px:.0f}px，先后退补偿（第 {self._corner_back_steps}/{CORNER_MAX_BACK_STEPS} 步，"
            f"{held_s:.2f}s）再转向。",
            detail=True,
        )
        action._hold_keys_pulse(adapter, ("backward",), held_s)
        self.walk_seconds += held_s
        self._last_step_cost_s = held_s + CORNER_SETTLE_S
        runtime.sleep(CORNER_SETTLE_S)
        return ("moved", -backed_px)

    def _approach_corner(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        frame: Frame,
        plan: LineContour2DPlan,
        *,
        now: float,
        align_camera: bool,
    ) -> tuple[Literal["moved"], float] | None:
        """Walk straight on toward a sharp corner ahead; `None` to steer and turn as usual (see `at_corner`)."""
        last_tap, self._corner_last_tap = self._corner_last_tap, None
        self.at_corner = False
        self._corner_turn_deg = None
        if self._pause_reset_corner:
            # Fishing or a popup may have repositioned the character near the corner: discard stale
            # pre-pause skip/step/stall/backup counters only on the pause rising edge so slow ticks
            # (> CORNER_PAUSE_S) cannot reset `CORNER_MAX_BACK_STEPS` or anti-oscillation state.
            self._corner_steps = 0
            self._corner_stalls = 0
            self._corner_skip = False
            self._corner_back_steps = 0
        slope = white_line_corner_leg_slope(plan) if (align_camera and not self.pivoting) else None
        # Pale ground beside the line (sand, flowers) pulls a look-ahead point 10-15 px off it in some frames: the next
        # leg then reads tilted, which ~185 px out to the side put the corner 20-50 px off, and one more tap walked past
        # it. The camera stays still through a walk-on (not across a pause), so the leg keeps its slope: take the
        # median of its frames, counting level (a right angle) once.
        slopes = ([] if self._after_pause else self._corner_slopes) + ([] if slope is None else [slope])
        self._corner_slopes = []
        med_slope = statistics.median([*slopes, 0.0])
        ahead = None if slope is None else white_line_corner_ahead_px(plan, leg_slope=med_slope)
        if ahead is None:
            fresh_tap = last_tap is not None and now - last_tap[2] <= CORNER_TAP_FRESH_S
            overshot_side_arm = (
                align_camera
                and not self.pivoting
                and plan.found
                and not plan.at_dead_end
                and abs(plan.bearing_deg) >= CAM_CALIBRATION_MAX_SYNTH_BEARING_DEG
                and plan.target_xy == plan.preview_xy
                and float(plan.target_xy[1]) >= float(PLAYER_TILE_CENTER_XY[1])
                and (fresh_tap or self._corner_back_steps > 0)
            )
            if overshot_side_arm and self._corner_back_steps < CORNER_MAX_BACK_STEPS:
                if fresh_tap and last_tap is not None and not last_tap[3]:
                    est_moved = max(0.0, last_tap[0]) + CORNER_OVERSHOOT_SIDE_ARM_BACK_PX
                    self._learn_corner_tap(est_moved, last_tap[1], learn_min_tap=False)
                return self._step_back_to_corner(
                    runtime,
                    adapter,
                    frame,
                    plan,
                    now=now,
                    overshoot_px=CORNER_OVERSHOOT_SIDE_ARM_BACK_PX,
                    slopes=slopes,
                )
            self._corner_steps = 0
            self._corner_stalls = 0
            self._corner_skip = False
            self._corner_back_steps = 0
            return None
        # A tap from before a pause (fishing, a popup) says nothing about this frame, nor the first one after a pause
        # about being held up or the speed (`CORNER_PAUSE_S`).
        if last_tap is not None and now - last_tap[2] <= CORNER_TAP_FRESH_S and not last_tap[3]:
            before, held_s, _, _ = last_tap
            moved = before - ahead
            if moved < CORNER_MIN_PROGRESS_PX:
                # Held up: turn from here as before. A single such tap is tapped on from this frame's reading.
                self._corner_stalls += 1
                if self._corner_stalls >= CORNER_STALL_TAPS:
                    self._corner_skip = True
            else:
                self._corner_stalls = 0
                self._learn_corner_tap(moved, held_s)
        if self._corner_skip or ahead > CORNER_MAX_AHEAD_PX:
            self._corner_back_steps = 0
            return None
        if self.walking:
            # Still walking since the frame was taken: stop and measure again standing still before deciding
            # whether to tap forward, back up, or pivot (prevents gliding past the corner before turning).
            self._corner_slopes = slopes
            if self._corner_steps == 0:
                runtime.log("前方白线拐弯，先停步再确认拐点位置。", detail=True)
            self.last_bearing_deg = plan.bearing_deg
            self._reset_pivot_lock()
            self.straight_ticks = 0
            self.sync_sprint(runtime, adapter, frame, now, want=False)
            self.stop_walk(adapter)
            self._last_step_cost_s = CORNER_SETTLE_S
            runtime.sleep(CORNER_SETTLE_S)
            return ("moved", 30.0)
        # Already overshot past the corner vertex: recover backward toward the vertex before pivoting,
        # strictly capped at `CORNER_MAX_BACK_STEPS` so forward/backward oscillation is impossible.
        if ahead < -CORNER_OVERSHOOT_BACK_PX:
            if self._corner_back_steps < CORNER_MAX_BACK_STEPS:
                return self._step_back_to_corner(
                    runtime,
                    adapter,
                    frame,
                    plan,
                    now=now,
                    overshoot_px=-ahead,
                    slopes=slopes,
                )
            self._bank_rejoin = True
            self.at_corner = True
            self._corner_turn_deg = white_line_corner_turn_deg(plan, leg_slope=med_slope)
            runtime.log(
                f"拐点越线后退补偿已达上限（ahead={ahead:+.0f}px），原地转向并在转弯后拉回白线。",
                detail=True,
            )
            return None
        # Close enough, or already backed up back onto/before the vertex (never forward-tap again after reversing).
        if self._corner_back_steps > 0 or ahead <= CORNER_ARRIVED_PX:
            self.at_corner = True
            self._corner_turn_deg = white_line_corner_turn_deg(plan, leg_slope=med_slope)
            runtime.log(
                f"已到达白线拐点（ahead={ahead:+.0f}px，back_steps={self._corner_back_steps}），原地转向。",
                detail=True,
            )
            return None
        held_s = max(
            CORNER_TAP_MIN_S,
            min(CORNER_TAP_MAX_S, (ahead - CORNER_TAP_GLIDE_PX) / self._corner_tap_px_per_s),
        )
        est_step_px = self._estimate_corner_tap_px(held_s)
        # Do not issue a forward tap whose predicted landing would overshoot past `-CORNER_OVERSHOOT_BACK_PX`
        # onto the outer grass: turning slightly short while still on the white line is strictly safer.
        if ahead - est_step_px < -CORNER_OVERSHOOT_BACK_PX:
            self.at_corner = True
            self._corner_turn_deg = white_line_corner_turn_deg(plan, leg_slope=med_slope)
            runtime.log(
                f"距白线拐点 {ahead:.0f}px 小于最小步长预期（约 {est_step_px:.0f}px），提前原地转向避免越线。",
                detail=True,
            )
            return None
        self._corner_steps += 1
        if self._corner_steps > CORNER_MAX_STEPS:
            self._corner_skip = True
            return None
        self._corner_slopes = slopes
        if self._corner_steps == 1:
            runtime.log("前方白线拐弯，先走到拐点再原地转向。", detail=True)
        self.last_bearing_deg = plan.bearing_deg
        self._reset_pivot_lock()
        self.straight_ticks = 0
        self.sync_sprint(runtime, adapter, frame, now, want=False)
        runtime.log(
            f"白线拐点接近：ahead={ahead:+.0f}px，tap={held_s:.2f}s（预期约 {est_step_px:.0f}px）。",
            detail=True,
        )
        self.start_walk(adapter)
        adapter.wait(held_s, restore=False)
        self.stop_walk(adapter)
        self.walk_seconds += held_s
        self._corner_last_tap = (ahead, held_s, float(now), self._after_pause)
        self._last_step_cost_s = held_s + CORNER_SETTLE_S
        runtime.sleep(CORNER_SETTLE_S)  # Let the glide end before the next frame measures it.
        return ("moved", est_step_px)

    def _walk_with_lateral_trim(
        self,
        adapter: ForegroundInput,
        dur: float,
        trim_key: str | None,
        trim_s: float,
    ) -> None:
        """Keep `W` held for `dur`, overlaying `A`/`D` for `trim_s` to slide parallel onto the white line."""
        from .. import inland_lake_fishing as action

        if trim_key is None or trim_s < LATERAL_TRIM_MIN_S * 0.5:
            adapter.wait(dur, restore=False)
            return
        hold_side = min(float(dur), max(LATERAL_TRIM_MIN_S, float(trim_s)))
        side_b = adapter.bindings.get(trim_key)
        adapter._down(side_b)
        try:
            adapter.wait(hold_side, restore=False)
        finally:
            action.release_binding(adapter, side_b)
        rem = float(dur) - hold_side
        if rem > 0.005:
            adapter.wait(rem, restore=False)

    def _bank_slack(self, runtime: Runtime, frame: Frame, plan: LineContour2DPlan, prev: Frame | None) -> bool:
        """Whether to walk on without strafing back, because the player is between the line and the water.

        Two stalled steps there (an air wall or a bank corner ahead) start a return to the
        white line, and the slack stays off until the player is back on it.
        """
        from .. import inland_lake_fishing as action

        lat = float(plan.signed_lateral_px)
        if self.legacy_white_line or self.inner_bank is not None:
            return False
        if self._bank_rejoin:
            if abs(lat) <= HEADING_LATERAL_DEADBAND_PX:
                self._bank_rejoin = False
            return False
        if plan.water_ahead or plan.water_side * lat >= 0.0 or abs(lat) > BANK_SLACK_MAX_LATERAL_PX:
            self._bank_stalls = 0
            return False
        if abs(lat) <= HEADING_LATERAL_DEADBAND_PX:
            # On the line no trim happens anyway; a stall here is not a bank stall.
            self._bank_stalls = 0
            return False
        if prev is None or self._after_pause:
            self._bank_stalls = 0
            return True
        shift = action._measure_bank_motion(prev, frame)
        if shift is None:
            # Unreadable frame pair: neither moving nor stalled evidence.
            return True
        moved = math.hypot(*shift)
        self._bank_stalls = self._bank_stalls + 1 if moved < SHORE_AIRWALL_STALL_PX else 0
        if self._bank_stalls < BANK_SLACK_STALL_STREAK:
            return True
        self._bank_stalls = 0
        self._bank_rejoin = True
        runtime.log(
            f"白线与水面之间前进受阻（连续 {BANK_SLACK_STALL_STREAK} 步画面位移仅 {moved:.0f}px），"
            f"先回到白线再继续巡逻。",
            detail=True,
        )
        return False

    def _compute_lateral_trim(
        self,
        signed_lateral_px: float,
        *,
        on_staircase: bool,
        tick_s: float,
        careful: bool,
        from_rest: bool,
    ) -> tuple[str | None, float, float]:
        """Return `(trim_key, trim_s, step_dur)` to slide onto the white line without twisting camera yaw."""
        base_dur = max(float(tick_s), CAREFUL_PULSE_S) if (careful and from_rest) else float(tick_s)
        deadband = STAIRCASE_LATERAL_DEADBAND_PX if on_staircase else HEADING_LATERAL_DEADBAND_PX
        lat = float(signed_lateral_px)
        if abs(lat) <= deadband:
            return (None, 0.0, base_dur)
        trim_key = "left" if lat < 0.0 else "right"
        need_s = max(LATERAL_TRIM_MIN_S, (abs(lat) - 10.0) / LATERAL_TRIM_GROUND_PX_PER_S)
        dur = min(LATERAL_TRIM_MAX_TICK_S, max(base_dur, need_s)) if (not careful and abs(lat) > 45.0) else base_dur
        return (trim_key, min(dur, need_s), dur)

    def _note_plan(self, plan: LineContour2DPlan) -> None:
        """Remember the latest bend direction and whether the line ran on ahead (for losses and ends)."""
        stair_head = plan.line_heading_deg if plan.line_heading_deg is not None else plan.corridor_bearing_deg
        if plan.staircase_like and stair_head is not None:
            b = pb = float(stair_head)
        elif plan.line_heading_deg is not None:
            b = float(plan.line_heading_deg)
            pb = float(plan.preview_bearing_deg)
        else:
            b = float(plan.bearing_deg)
            pb = float(plan.preview_bearing_deg)
        if abs(pb) >= TURN_HINT_PREVIEW_DEG or abs(b) >= TURN_HINT_BEARING_DEG:
            bend = pb if abs(pb) >= abs(b) else b
            self.turn_hint_sign = 1 if bend > 0.0 else -1
            self._turn_hint_ticks = TURN_HINT_TICKS
        elif abs(b) <= 15.0 and abs(pb) <= 22.0:
            self.turn_hint_sign = 0
            self._turn_hint_ticks = 0
        elif self._turn_hint_ticks > 0:
            self._turn_hint_ticks -= 1
        self._last_seen_straight = abs(b) <= 12.0 and abs(pb) <= 18.0 and float(plan.reach_px) >= 235.0
        if abs(b) <= 12.0 and abs(pb) <= 18.0:
            self._dead_end_creep_ticks = DEAD_END_CREEP_STRAIGHT_TICKS
        elif abs(b) <= 35.0 and abs(pb) <= 45.0:
            self._dead_end_creep_ticks = DEAD_END_CREEP_TICKS
        else:
            self._dead_end_creep_ticks = 0

    def _pulse_forward(self, adapter: ForegroundInput, tick_s: float) -> float:
        """Walk one pulse and let go, so the next capture and inference happen standing still."""
        from_rest = not self.walking
        self.start_walk(adapter)
        dur = max(float(tick_s), CAREFUL_PULSE_S) if from_rest else float(tick_s)
        adapter.wait(dur, restore=False)
        self.stop_walk(adapter)
        self.walk_seconds += dur
        return dur

    def light_description(self, light: LineLight) -> str:
        return light_zh(light, self._sunrise_h, self._sunset_h)

    def refresh_lighting(self) -> LineLight:
        light = line_light(game_hour_now(), self._sunrise_h, self._sunset_h)
        set_line_light(light)
        return light

    def resume_from_shore(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        approach: _ShoreApproachResult,
        plan_line_fn: PlanLineFn,
        skip_zones: list[SkipZone],
        *,
        initial_frame: Frame | None = None,
        initial_seg: InlandSegResult | None = None,
        plan_line_with_seg: Callable[[Frame, InlandSegResult | None], LineContour2DPlan] | None = None,
    ) -> None:
        """Start the next walking leg with a short lateral trim, leaving forward held for patrol."""
        from .. import inland_lake_fishing as action

        if runtime.stopped or not approach.keys:
            return
        if approach.moved_pulses == 0 and math.hypot(approach.cum_dx, approach.cum_dy) < 15.0:
            return
        frame = initial_frame if initial_frame is not None else runtime.capture()
        if frame is None:
            return
        if initial_frame is not None and initial_seg is not None and plan_line_with_seg is not None:
            plan = plan_line_with_seg(frame, initial_seg)
            if not self.water_edge_mode and (not plan.found or plan.at_dead_end):
                plan = plan_line_fn(frame)
        else:
            plan = plan_line_fn(frame)
        back_keys = tuple(_OPPOSITE_MOVE_KEY[k] for k in approach.keys if k in _OPPOSITE_MOVE_KEY)
        back_vx, back_vy = _shore_move_dir_unit(back_keys)
        away_px = approach.cum_dx * back_vx + approach.cum_dy * back_vy / _SHORE_FORESHORTENING_Y
        in_corner = (
            self.pivoting
            or self.at_corner
            or self._corner_last_tap is not None
            or self._corner_back_steps > 0
        )
        # Barely stepped off the white line (e.g. <= 28 px) and the route ahead is clear: skip
        # blind reverse pulses so an upcoming bend/staircase does not push the character off-line.
        if (
            away_px <= 28.0
            and math.hypot(approach.cum_dx, approach.cum_dy) <= 32.0
            and plan.found
            and not plan.at_dead_end
            and not in_corner
        ):
            return
        offset = white_line_rejoin_offset_px(plan)
        # Only peel away from the bank. A line across the water or a turn already in
        # progress needs the original recovery before the normal corner controller runs.
        side = "left" if offset is not None and offset < 0 else "right"
        if offset is None or _OPPOSITE_MOVE_KEY[side] not in approach.keys or in_corner:
            if in_corner or white_line_corner_leg_slope(plan) is not None:
                self._bank_rejoin = True
            self._corner_last_tap = None
            action._return_to_white_line(
                runtime, adapter, approach, plan_line_fn=plan_line_fn, skip_zones=skip_zones,
                observation=(frame, plan),
            )
            return
        if abs(offset) <= SHORE_RETURN_DONE_LINE_DIST_PX:
            return
        if abs(offset) <= BANK_SLACK_MAX_LATERAL_PX and not self._bank_rejoin and not plan.water_ahead:
            # Walking back across the bank gains nothing; patrol holds this offset until water blocks ahead or it stalls.
            runtime.log(f"停在白线与水面之间（距白线 {abs(offset):.0f}px）继续巡逻。", detail=True)
            return
        # Aim inside the usual return tolerance, accounting for diagonal speed normalization.
        trim = abs(offset) - SHORE_RETURN_DONE_LINE_DIST_PX / 2
        duration = min(
            SHORE_RETURN_MAX_FIRST_PULSE_S,
            math.sqrt(2) * trim / SHORE_APPROACH_WALK_PX_PER_S,
        )
        self.straight_ticks = 0
        self.last_bearing_deg = 0.0
        self._last_pivot = None
        self.start_walk(adapter)
        action._hold_keys_pulse(adapter, (side,), duration)
        self.walk_seconds += duration
        if skip_zones and not runtime.stopped:
            after = runtime.capture()
            if after is not None:
                dx, dy = action._measure_ground_shift_px(frame, after)
                skip_zones[:] = shift_skip_zones(skip_zones, shift_dx=dx, shift_dy=dy, now=action.task_time.monotonic())

    def start_walk(self, adapter: ForegroundInput) -> None:
        if self.walking:
            return
        adapter.check()
        adapter._down(adapter.bindings.get("forward"))
        self.walking = True

    def stop_walk(self, adapter: ForegroundInput) -> None:
        from .. import inland_lake_fishing as action

        if not self.walking:
            return
        action.release_binding(adapter, adapter.bindings.get("forward"))
        self.walking = False

    def sync_sprint(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        frame: Frame,
        now: float,
        *,
        want: bool,
    ) -> bool:
        from .. import inland_lake_fishing as action

        if runtime.stopped or frame is self.last_sprint_frame:
            return False
        sprinting_now = action._safe_is_sprinting(
            frame, horizontal_scale=getattr(runtime, "capture_horizontal_scale", 1.0)
        )
        self.currently_sprinting = sprinting_now
        if sprinting_now == want:
            return False
        if want and (now - self.last_sprint_toggle_at) < 1.8:
            return False
        if (not want) and (now - self.last_sprint_stop_at) < 0.40:
            return False
        if not adapter.foreground():
            return False

        sprint_b = adapter.bindings.get("sprint")
        bind = sprint_b if sprint_b.kind == "key" else _LSHIFT_BINDING
        adapter._down(bind)
        try:
            wall_time.sleep(0.04)
        finally:
            action.release_binding(adapter, bind)
        self.last_sprint_frame = frame
        self.last_sprint_toggle_at = now
        if not want:
            self.last_sprint_stop_at = now
        self.currently_sprinting = want
        runtime.log(f"鱼塘沿线巡逻自动{'开启' if want else '退出'}奔跑。", detail=True)
        return True

    def restore_pitch_quick(self, runtime: Runtime, adapter: ForegroundInput) -> None:
        from .. import inland_lake_fishing as action

        if self.inner_bank is not None:
            self._reset_bank_turns()
        with timed("pitch"):
            action.pitch_to_top_down(
                runtime,
                adapter,
                steps=2,
                dy_step=270,
                step_delay=0.015,
                settle_delay=0.025,
                camera_move_fn=self._cam,
            )

    def startup(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        *,
        align_camera: bool,
    ) -> tuple[bool, str, Frame | None, LineLight]:
        from .. import inland_lake_fishing as action

        light = self.refresh_lighting()
        action.pitch_to_top_down(runtime, adapter, camera_move_fn=self._cam)
        if runtime.stopped:
            return (False, "stopped", None, light)
        frame = runtime.capture()
        if frame is None:
            return (False, "empty_frame", None, light)
        action.ensure_walk_mode(runtime, adapter, frame)

        plan = self._plan_fn(frame)
        if self.inner_bank is not None:
            if not plan.found and not self.inner_bank.rejoin_dx:
                runtime.log("未找到环塘内岸。请站在中央陆地靠水的一侧，将镜头朝向沿岸前进的方向。")
                return (False, "no_start_bank", frame, light)
            self.last_bearing_deg = plan.bearing_deg
            return (True, "", frame, light)
        # If starting sideways or at a dead end, smoothly rotate up to 360° to lock onto a forward ribbon.
        if (not plan.found or plan.at_dead_end or abs(plan.bearing_deg) > 40.0) and align_camera:
            scanned = 0
            self.pivot_lock_sign = (
                (1 if plan.bearing_deg >= 0.0 else -1)
                if (plan.found and not plan.at_dead_end and abs(plan.bearing_deg) > 40.0)
                else 1
            )
            self._pivot_lock_ticks = 0
            prev_startup_bearing: float | None = None
            startup_flips = 0
            while scanned < 24 and not runtime.stopped:
                if plan.found and not plan.at_dead_end and abs(plan.bearing_deg) <= 22.0 and plan.reach_px >= 90.0:
                    break
                if plan.found and not plan.at_dead_end:
                    sym_flip = (
                        self.pivot_lock_sign != 0
                        and abs(plan.bearing_deg) >= 75.0
                        and plan.bearing_deg * self.pivot_lock_sign < 0.0
                    )
                    if sym_flip:
                        # Symmetric horizontal line (~80-90 deg): hold the locked side at full step
                        # instead of treating the opposite arm as small-angle overshoot and damping to 12px.
                        startup_flips = 0
                    elif abs(plan.bearing_deg) < 75.0 and prev_startup_bearing is not None and prev_startup_bearing * plan.bearing_deg < 0.0:
                        startup_flips += 1
                    else:
                        startup_flips = 0
                    prev_startup_bearing = float(plan.bearing_deg)
                    gain = self.cam_px_per_deg * 0.85 if self.cam_px_per_deg is not None else 5.0
                    damp = 0.5 ** startup_flips
                    dx = int(max(-240, min(240, round(plan.bearing_deg * gain * damp))))
                    if sym_flip or (
                        startup_flips == 0
                        and self.pivot_lock_sign != 0
                        and abs(plan.bearing_deg) > 40.0
                        and dx * self.pivot_lock_sign < 0
                    ):
                        dx = self.pivot_lock_sign * max(160, abs(dx))
                    min_step = PIVOT_DAMPED_MIN_DX if startup_flips > 0 else 24
                    if abs(dx) < min_step:
                        dx = min_step if plan.bearing_deg >= 0.0 else -min_step
                else:
                    prev_startup_bearing = None
                    startup_flips = 0
                    dx = 210 * (self.pivot_lock_sign if self.pivot_lock_sign != 0 else 1)
                prev_plan = plan
                self._cam(runtime.controller, dx, 0)
                runtime.sleep(0.07)
                scanned += 1
                nxt = runtime.capture()
                if nxt is None:
                    return (False, "empty_frame", None, light)
                frame = nxt
                plan = self._plan_fn(frame)
                if (
                    prev_plan.found and not prev_plan.at_dead_end and plan.found and not plan.at_dead_end
                    and not prev_plan.staircase_like and not plan.staircase_like
                ):
                    self._calibrate_camera(
                        (int(dx), float(prev_plan.bearing_deg), float(prev_plan.dist_to_line_px), True),
                        plan.bearing_deg,
                        plan.dist_to_line_px,
                    )
            self.pivot_lock_sign = 0
            self._pivot_lock_ticks = 0
            action.pitch_to_top_down(runtime, adapter, steps=2, dy_step=160, camera_move_fn=self._cam)

        if not plan.found or plan.at_dead_end:
            if self.water_edge_mode and not self.using_white_fallback:
                runtime.log(
                    "未在角色前方识别到可跟随的水域岸线（也未能回退到白线）。水岸寻路依靠识别"
                    "水面后向岸内偏移约 "
                    f"{WATER_EDGE_STANDOFF_PX:.0f}px 作为行走线；请站在鱼塘岸边的巡逻路上、"
                    "确认镜头能看到水面与岸线后重试。"
                )
            else:
                runtime.log(
                    "未在角色脚下找到白线。鱼塘自动钓鱼需要在鱼塘岸边铺设「耕种土路」并在路中间印上"
                    "「印花 → 绿茵场」白线（可铺成环湖闭环，也可沿湖岸铺成往返折返线）；"
                    "请站在白线上并确认前方一段不被树冠挡住后重试。"
                )
            return (False, "no_start_line", frame, light)
        if not align_camera and abs(plan.bearing_deg) > 45.0:
            if self.water_edge_mode:
                runtime.log("水岸线没有朝屏幕上方延伸，且未开启自动转镜头：请把镜头转到岸线朝前的方向再启动。")
            else:
                runtime.log("白线没有朝屏幕上方延伸，且未开启自动转镜头：请把镜头转到白线朝前的方向再启动。")
            return (False, "no_camera", frame, light)

        self.last_bearing_deg = plan.bearing_deg
        return (True, "", frame, light)

    def _can_jump_on_route(self, plan: LineContour2DPlan) -> bool:
        if (
            self.pivoting
            or self.at_corner
            or self._corner_last_tap is not None
            or self._corner_back_steps > 0
            or self._missing_search_step
        ):
            return False
        if plan.at_dead_end:
            return True
        if not plan.found:
            return self._last_seen_straight and self.missing_ticks < BLIND_WALK_TICKS and not self._after_pause
        heading = plan.line_heading_deg if plan.line_heading_deg is not None else plan.bearing_deg
        return abs(heading) <= 12.0 and abs(plan.preview_bearing_deg) <= 18.0 and not _plan_upcoming_turn_deg(plan)

    def _jump_forward(self, runtime: Runtime, adapter: ForegroundInput, frame: Frame, jump: _PatrolJump) -> bool:
        now = task_time.monotonic()
        if not jump.throttle.can_jump(now) or runtime.stopped or not adapter.foreground():
            return False
        self.sync_sprint(runtime, adapter, frame, now, want=False)
        self.start_walk(adapter)
        try:
            if not jump.throttle.try_jump(adapter, adapter.bindings.get("jump"), now=task_time.monotonic()):
                return False
            jump.retried = jump.consumed
            jump.consumed = True
            jump.recovering = True
            jump.interrupt()
            adapter.wait(JUMP_FORWARD_S, restore=False)
            self.walk_seconds += JUMP_FORWARD_S
        finally:
            self.stop_walk(adapter)

        self.reset_line_search()
        self._reset_pivot_lock()
        self.dead_end_ticks = self.straight_ticks = 0
        self._dead_end_creep_ticks = 0
        self._last_seen_straight = False
        self.turn_hint_sign = self._turn_hint_ticks = 0
        self.last_bearing_deg = 0.0
        self._reset_corner_approach()
        self._corner_skip = False
        if jump.retried:
            runtime.log("沿白线前进时黄色跳跃提示持续显示，已补跳一次，等待提示消失。", detail=True)
        else:
            runtime.log("检测到黄色跳跃提示，已尝试跳跃接续白线。", detail=True)
        return True

    def step(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        frame: Frame,
        plan: LineContour2DPlan,
        *,
        now: float,
        align_camera: bool,
        loop_at_end: bool,
        has_fish_candidate: bool,
        enable_sprint: bool,
        jump_prompt: bool = False,
        tick_s: float = PATROL_TICK_S,
    ) -> tuple[Literal["moved", "pivoted", "jumped", "turned_around", "route_end", "corner_needs_camera", "line_lost"], float]:
        """Execute one continuous Pure Pursuit step; returns `(status, approx_forward_px)` (negative when reversing)."""
        last_pivot, self._last_pivot = self._last_pivot, None
        last_pivot_mode, self._last_pivot_mode = self._last_pivot_mode, "bearing"
        bank_prev, self._bank_prev = self._bank_prev, None
        self._last_pivot_corridor = False
        prev_after_pause = self._after_pause
        gap_s = 0.0 if self._last_step_at is None else (float(now) - self._last_step_at - self._last_step_cost_s)
        self._after_pause = self._last_step_at is not None and gap_s > CORNER_PAUSE_S
        self._pause_reset_corner = self._after_pause and not prev_after_pause
        self._last_step_at = float(now)
        self._last_step_cost_s = 0.0
        if self._after_pause:
            # Fishing or a popup since the last step may have moved the camera or the character: the bearing now is
            # not that step's doing. A turn under way still ends standing, but starts again with the usual step.
            last_pivot = None
            self._one_shot_done = False
            self._reset_pivot_lock()
        if not self.pivoting:
            self._one_shot_done = False
            self._pivot_ticks = 0
            self._pivot_flip_streak = 0
            self._pivot_last_sign = 0
        if jump_prompt and self.jump is not None and not has_fish_candidate and self._can_jump_on_route(plan):
            if not self.jump.consumed or (plan.found and not plan.at_dead_end and not self._after_pause):
                if self._jump_forward(runtime, adapter, frame, self.jump):
                    return ("jumped", 0.0)
        if plan.at_dead_end:
            self._reset_corner_approach()
            self._reset_pivot_lock()
            self.pivoting = False
            self._pivot_ticks = 0
            self._pivot_flip_streak = 0
            self._pivot_last_sign = 0
            self.dead_end_ticks += 1
            self.straight_ticks = 0
            self.sync_sprint(runtime, adapter, frame, now, want=False)
            if self.dead_end_ticks <= self._dead_end_creep_ticks:
                self._pulse_forward(adapter, tick_s)
                return ("moved", 30.0)
            if self.dead_end_ticks < max(self._dead_end_confirm_ticks, self._dead_end_creep_ticks + 1):
                self.stop_walk(adapter)
                runtime.sleep(0.06)
                return ("pivoted", 0.0)
            self.stop_walk(adapter)
            if loop_at_end:
                if not align_camera:
                    return ("corner_needs_camera", 0.0)
                if self.turnaround_streak >= MAX_TURNAROUND_STREAK:
                    return ("route_end", 0.0)
                self.turnaround_streak += 1
                self.dead_end_ticks = 0
                self.reset_line_search()
                self.last_bearing_deg = 0.0
                runtime.log("已到达白线终点，平滑旋转 180° 掉头沿白线往返巡逻。", detail=True)
                # Past a corner the leg ahead is on the side of the bend; a plain end turns either way.
                smooth_white_line_turnaround(
                    runtime,
                    adapter,
                    plan_fn=self._plan_fn,
                    camera_move_fn=self._cam,
                    turn_sign=self.preferred_side_sign or 1,
                    px_per_deg=self.cam_px_per_deg,
                )
                # Facing back now: the bend and the straight seen before are behind the character.
                self.turn_hint_sign = 0
                self._turn_hint_ticks = 0
                self._last_seen_straight = False
                self._dead_end_creep_ticks = 0
                return ("turned_around", 0.0)
            return ("route_end", 0.0)

        self.dead_end_ticks = 0
        if not plan.found:
            self._reset_corner_approach()
            self._reset_pivot_lock()
            self.pivoting = False
            self._pivot_ticks = 0
            self._pivot_flip_streak = 0
            self._pivot_last_sign = 0
            self.missing_ticks += 1
            if self.missing_ticks == 1 and self.water_edge_mode:
                runtime.log("【水岸巡逻】前方水域岸线暂未锁定（水域分割缺口或遮挡），先停步观察再小幅摆头找岸线。", detail=True)
            self.straight_ticks = 0
            self.sync_sprint(runtime, adapter, frame, now, want=False)
            if self.water_edge_mode:
                # Never walk blind toward unknown ground (the pond lies right beside the bank):
                # hold position, wait for the next frame, then peek left/right.
                self.stop_walk(adapter)
                if self.missing_ticks <= 6:
                    runtime.sleep(0.07)
                    return ("pivoted", 0.0)
                if align_camera and self.missing_ticks <= 10:
                    peek_dx = 110 if (self.missing_ticks % 2 == 1) else -140
                    self._cam(runtime.controller, peek_dx, 0)
                    runtime.sleep(0.07)
                    return ("pivoted", 0.0)
                if self.missing_ticks > MAX_MISSING_LINE_TICKS:
                    return ("line_lost", 0.0)
                runtime.sleep(0.06)
                return ("pivoted", 0.0)
            self._missing_recovery_streak = 0
            self._non_progress_search_ticks += 1
            if self.inner_bank is None and self._last_seen_straight and self.missing_ticks <= BLIND_WALK_TICKS:
                # A brief dropout on a long straight: the line is still under the character.
                self._pulse_forward(adapter, tick_s)
                return ("moved", 26.0)
            self.stop_walk(adapter)
            if self.missing_ticks > MAX_MISSING_LINE_TICKS or self._non_progress_search_ticks > MAX_NON_PROGRESS_SEARCH_TICKS:
                return ("line_lost", 0.0)
            if align_camera and self.missing_ticks <= 10:
                # Lost on a bend (overshot it): look round toward the bend. Lost on a straight: progressive sector
                # sweep instead of alternating left-right head shaking.
                hint = self.preferred_side_sign
                if self.inner_bank is not None and last_pivot is not None and self.missing_ticks == 1:
                    # The last standing turn may have swept past the island. Look back
                    # partway before searching either side, without reversing the lap.
                    peek_dx = max(-SEARCH_STEP_DX, min(SEARCH_STEP_DX, -round(last_pivot[0] / 2)))
                elif hint != 0 and self.inner_bank is None:
                    peek_dx = hint * SEARCH_STEP_DX
                else:
                    base_step = (
                        max(90, min(240, int(round(18.0 * self.cam_px_per_deg))))
                        if self.cam_px_per_deg is not None
                        else 140
                    )
                    idx = min(self._missing_search_step, len(_MISSING_SECTOR_SWEEP_STEPS) - 1)
                    peek_dx = _MISSING_SECTOR_SWEEP_STEPS[idx] * base_step
                    if self.inner_bank is not None and self.inner_bank.inward > 0:
                        peek_dx = -peek_dx
                    self._missing_search_step += 1
                if self.inner_bank is not None:
                    return self._turn_inner_bank(runtime, adapter, peek_dx)
                self._cam(runtime.controller, peek_dx, 0)
                runtime.sleep(0.07)
                return ("pivoted", 0.0)
            runtime.sleep(0.06)
            return ("pivoted", 0.0)

        if self.inner_bank is not None:
            # A valid inner bank can require a large standing turn. Reacquisition
            # ends the search before the white-line bearing budget is checked.
            self.reset_line_search()
        elif self.missing_ticks > 0 or self._non_progress_search_ticks > 0:
            if abs(plan.bearing_deg) <= MISSING_LINE_STABLE_BEARING_DEG:
                self._missing_recovery_streak += 1
                if self._missing_recovery_streak >= MISSING_LINE_RESET_STREAK:
                    self.missing_ticks = 0
                    self._missing_search_step = 0
                else:
                    self.missing_ticks = max(0, self.missing_ticks - 1)
            else:
                self._missing_recovery_streak = 0
                self.missing_ticks = max(0, self.missing_ticks - 1)
                self._non_progress_search_ticks += 1
                if self._non_progress_search_ticks > MAX_NON_PROGRESS_SEARCH_TICKS:
                    self.stop_walk(adapter)
                    return ("line_lost", 0.0)
        if plan.reach_px >= 120.0:
            self.turnaround_streak = 0
        self._note_plan(plan)
        if self.inner_bank is not None:
            return self._step_inner_bank(
                runtime, adapter, frame, plan, now=now, align_camera=align_camera,
                has_fish_candidate=has_fish_candidate, enable_sprint=enable_sprint, tick_s=tick_s,
            )
        if self.inner_bank is None:
            approach = self._approach_corner(runtime, adapter, frame, plan, now=now, align_camera=align_camera)
            if approach is not None:
                self.reset_line_search()
                return approach

        stair_heading = plan.line_heading_deg if plan.line_heading_deg is not None else plan.corridor_bearing_deg
        on_staircase = (not self.legacy_white_line) and bool(plan.staircase_like and stair_heading is not None)
        on_heading = (
            (not self.legacy_white_line)
            and (not on_staircase)
            and (plan.line_heading_deg is not None)
            and (not self.at_corner)
            and (white_line_corner_leg_slope(plan) is None)
        )
        ctrl_mode: Literal["bearing", "heading", "staircase"] = (
            "staircase" if on_staircase else ("heading" if on_heading else "bearing")
        )
        if on_staircase and stair_heading is not None:
            ctrl_bearing = float(stair_heading)
        elif on_heading and plan.line_heading_deg is not None:
            ctrl_bearing = float(plan.line_heading_deg)
        else:
            ctrl_bearing = float(plan.bearing_deg)

        if last_pivot_mode != ctrl_mode:
            last_pivot = None
        else:
            self._calibrate_camera(last_pivot, ctrl_bearing, plan.dist_to_line_px)

        direct_turn_dx: int | None = None
        can_direct_after_pause = self.cam_px_per_deg is not None and abs(ctrl_bearing) >= 25.0
        if on_staircase:
            if abs(ctrl_bearing) >= STAIRCASE_ALIGN_ENTER_DEG:
                need_pivot = True
                yaw_dx = white_line_pivot_dx(ctrl_bearing)
                eff_ppd = self._direct_turn_px_per_deg
                if (
                    eff_ppd is not None
                    and not self._one_shot_done
                    and (not self._after_pause or can_direct_after_pause)
                    and self._pivot_flip_streak == 0
                ):
                    cand_dx = int(round(abs(ctrl_bearing) * STAIRCASE_DIRECT_TURN_FRACTION * eff_ppd))
                    if cand_dx > abs(yaw_dx):
                        direct_turn_dx = cand_dx if ctrl_bearing > 0.0 else -cand_dx
            elif self.pivoting and abs(ctrl_bearing) > STAIRCASE_ALIGN_EXIT_DEG:
                need_pivot, yaw_dx = True, self._finish_turn_dx(ctrl_bearing)
            else:
                need_pivot = False
                if abs(ctrl_bearing) <= STAIRCASE_STEER_DEADBAND_DEG:
                    yaw_dx = 0
                elif self.cam_px_per_deg is not None:
                    raw = int(round(ctrl_bearing * HEADING_WALK_GAIN_FRACTION * self.cam_px_per_deg))
                    raw = max(-HEADING_WALK_MAX_DX, min(HEADING_WALK_MAX_DX, raw))
                    yaw_dx = raw if abs(raw) >= 12 else 0
                else:
                    _, yaw_dx = white_line_steer_step(ctrl_bearing, self.last_bearing_deg, scale=self._steer_scale())
        elif on_heading:
            exit_deg = HEADING_ALIGN_EXIT_DEG
            if abs(ctrl_bearing) >= HEADING_ALIGN_ENTER_DEG:
                need_pivot = True
                yaw_dx = white_line_pivot_dx(ctrl_bearing)
                eff_ppd = self._direct_turn_px_per_deg
                if (
                    eff_ppd is not None
                    and not self._one_shot_done
                    and (not self._after_pause or can_direct_after_pause)
                    and self._pivot_flip_streak == 0
                ):
                    cand_dx = int(round(abs(ctrl_bearing) * PIVOT_ONE_SHOT_FRACTION * eff_ppd))
                    if cand_dx > abs(yaw_dx):
                        direct_turn_dx = cand_dx if ctrl_bearing > 0.0 else -cand_dx
            elif self.pivoting and abs(ctrl_bearing) > exit_deg:
                need_pivot, yaw_dx = True, self._finish_turn_dx(ctrl_bearing)
            else:
                need_pivot = False
                if abs(ctrl_bearing) <= HEADING_STEER_DEADBAND_DEG:
                    yaw_dx = 0
                elif self.cam_px_per_deg is not None:
                    raw = int(round(ctrl_bearing * HEADING_WALK_GAIN_FRACTION * self.cam_px_per_deg))
                    raw = max(-HEADING_WALK_MAX_DX, min(HEADING_WALK_MAX_DX, raw))
                    yaw_dx = raw if abs(raw) >= 12 else 0
                else:
                    _, yaw_dx = white_line_steer_step(ctrl_bearing, self.last_bearing_deg, scale=self._steer_scale())
        else:
            need_pivot, yaw_dx = white_line_steer_step(plan.bearing_deg, self.last_bearing_deg, scale=self._steer_scale())
            exit_deg = PIVOT_EXIT_DEG if self.cam_px_per_deg is None else PIVOT_EXIT_MEASURED_DEG
            if not need_pivot and (self.pivoting or self.at_corner) and abs(plan.bearing_deg) > exit_deg:
                # Finish the turn standing still instead of walking off diagonally at up to 58 deg; at a corner walked on
                # to, turn there even when it is not quite that sharp.
                need_pivot, yaw_dx = True, self._finish_turn_dx(plan.bearing_deg)
            if not self.legacy_white_line and need_pivot and self.at_corner and self._corner_turn_deg is not None:
                corner_deg = float(self._corner_turn_deg)
                eff_ppd = self._direct_turn_px_per_deg
                if (
                    eff_ppd is not None
                    and not self._one_shot_done
                    and not self._after_pause
                    and self._pivot_flip_streak == 0
                ):
                    cand_dx = int(round(abs(corner_deg) * CORNER_DIRECT_TURN_FRACTION * eff_ppd))
                    if cand_dx > abs(yaw_dx):
                        direct_turn_dx = cand_dx if corner_deg > 0.0 else -cand_dx
                elif eff_ppd is None and abs(corner_deg) >= 55.0:
                    yaw_dx = CORNER_PROBE_DX if corner_deg > 0.0 else -CORNER_PROBE_DX
        self.last_bearing_deg = ctrl_bearing
        if need_pivot:
            if not align_camera:
                self._reset_pivot_lock()
                self.pivoting = False
                self._pivot_ticks = 0
                self._pivot_flip_streak = 0
                self._pivot_last_sign = 0
                self.stop_walk(adapter)
                return ("corner_needs_camera", 0.0)
            cur_sign = 1 if ctrl_bearing >= 0.0 else -1
            if self.pivoting and self._pivot_last_sign != 0 and cur_sign != self._pivot_last_sign:
                if abs(ctrl_bearing) < 75.0:
                    self._pivot_flip_streak += 1
            elif not self.pivoting:
                self._pivot_ticks = 0
                self._pivot_flip_streak = 0
            self._pivot_ticks += 1
            # Escape breaker: prevent infinite in-place oscillation if mouse sensitivity / lag causes a limit cycle.
            if self.pivoting and (
                (
                    self._pivot_flip_streak >= 1
                    and abs(ctrl_bearing) <= 12.0
                )
                or (
                    self._pivot_flip_streak >= PIVOT_ESCAPE_FLIP_STREAK
                    and abs(ctrl_bearing) <= PIVOT_ESCAPE_FLIP_MAX_BEARING_DEG
                )
                or (
                    self._pivot_ticks >= PIVOT_ESCAPE_MAX_TICKS
                    and abs(ctrl_bearing) <= PIVOT_ESCAPE_MAX_BEARING_DEG
                )
            ):
                need_pivot = False
                yaw_dx = 0
        if need_pivot:
            if abs(ctrl_bearing) <= 20.0:
                self._reset_pivot_lock()
            elif self.pivot_lock_sign == 0:
                self.pivot_lock_sign = 1 if ctrl_bearing >= 0.0 else -1
                self._pivot_lock_ticks = 0
                self._pivot_cum_dx = 0
            if self.pivot_lock_sign != 0:
                self._pivot_lock_ticks += 1
            lock_hold_dx = max(700, int(round(65.0 * self.cam_px_per_deg))) if self.cam_px_per_deg is not None else 700
            lock_reset_dx = max(900, int(round(85.0 * self.cam_px_per_deg))) if self.cam_px_per_deg is not None else 900
            sym_locked = False
            if self.pivot_lock_sign != 0 and yaw_dx * self.pivot_lock_sign < 0:
                # Only hold monotonic direction during genuine ~80-90° symmetric horizontal-line
                # flip-flops within a single corner budget (~700 dx or ~65° calibrated / <= 5 ticks). Beyond that,
                # unlock immediately so Z-bends (L->R) or slight 90° overshoots NEVER spin 180°!
                if abs(ctrl_bearing) >= 75.0 and self._pivot_cum_dx < lock_hold_dx and self._pivot_lock_ticks <= 5:
                    yaw_dx = self.pivot_lock_sign * max(160, abs(yaw_dx))
                    sym_locked = True
                else:
                    self.pivot_lock_sign = 1 if ctrl_bearing >= 0.0 else -1
                    self._pivot_lock_ticks = 1
                    self._pivot_cum_dx = 0
            if self._pivot_flip_streak > 0 and not sym_locked and abs(ctrl_bearing) < 75.0:
                damp = 0.5 ** self._pivot_flip_streak
                damped = int(round(yaw_dx * damp))
                if abs(damped) < PIVOT_DAMPED_MIN_DX:
                    damped = PIVOT_DAMPED_MIN_DX if yaw_dx >= 0 else -PIVOT_DAMPED_MIN_DX
                yaw_dx = damped
                one_shot_dx = None
            elif direct_turn_dx is not None:
                one_shot_dx = direct_turn_dx
            else:
                one_shot_dx = self._one_shot_dx(ctrl_bearing, yaw_dx, last_pivot)
            if one_shot_dx is not None:
                yaw_dx = one_shot_dx
            self._pivot_cum_dx += abs(yaw_dx)
            if self._pivot_lock_ticks >= 6 or self._pivot_cum_dx >= lock_reset_dx:
                self._reset_pivot_lock()
            # Left out of the camera measure like the first step after walking: just after a pause the character
            # may still be settling where fishing left it.
            standing = (self.pivoting or self.at_corner) and not self._after_pause
            self.pivoting = True
            self._pivot_last_sign = 1 if yaw_dx >= 0 else -1
            self.stop_walk(adapter)
            self.straight_ticks = 0
            self.sync_sprint(runtime, adapter, frame, now, want=False)
            if one_shot_dx is not None:
                self._one_shot_done = True
                self._turn_in_pieces(runtime, yaw_dx)
            else:
                self._cam(runtime.controller, yaw_dx, 0)
            self._last_pivot = (int(yaw_dx), float(ctrl_bearing), float(plan.dist_to_line_px), standing)
            self._last_pivot_mode = ctrl_mode
            self._last_pivot_corridor = on_staircase
            runtime.sleep(PIVOT_ONE_SHOT_SETTLE_S if one_shot_dx is not None else PIVOT_SETTLE_S)
            return ("pivoted", 0.0)

        self.pivoting = False
        self.at_corner = False
        self._corner_turn_deg = None
        self._corner_back_steps = 0
        self._pivot_ticks = 0
        self._pivot_flip_streak = 0
        self._pivot_last_sign = 0
        self.missing_ticks = 0
        self._missing_recovery_streak = 0
        self._missing_search_step = 0
        self._non_progress_search_ticks = 0
        if abs(ctrl_bearing) <= 38.0:
            self._reset_pivot_lock()

        if on_staircase:
            careful = plan.reach_px < CAREFUL_REACH_PX or abs(ctrl_bearing) >= STAIRCASE_ALIGN_ENTER_DEG
        elif on_heading:
            far_bend = abs(float(plan.preview_bearing_deg) - float(plan.bearing_deg)) >= 22.0
            careful = (
                abs(ctrl_bearing) >= CAREFUL_BEARING_DEG
                or far_bend
                or plan.reach_px < CAREFUL_REACH_PX
            )
        else:
            careful = (
                abs(plan.preview_bearing_deg) >= CAREFUL_PREVIEW_DEG
                or abs(plan.bearing_deg) >= CAREFUL_BEARING_DEG
                or plan.reach_px < CAREFUL_REACH_PX
            )
        from_rest = not self.walking
        self.start_walk(adapter)
        if on_staircase:
            if (
                abs(ctrl_bearing) <= 9.0
                and abs(plan.signed_lateral_px) <= 65.0
                and plan.dist_to_line_px <= 65.0
                and plan.reach_px >= 285.0
            ):
                self.straight_ticks += 1
            else:
                self.straight_ticks = 0
        elif on_heading:
            if (
                abs(ctrl_bearing) <= 10.0
                and abs(plan.signed_lateral_px) <= 55.0
                and abs(float(plan.preview_bearing_deg) - float(plan.bearing_deg)) <= 16.0
                and plan.dist_to_line_px <= 75.0
                and plan.reach_px >= 235.0
            ):
                self.straight_ticks += 1
            else:
                self.straight_ticks = 0
        elif (
            abs(plan.bearing_deg) <= 10.0
            and abs(plan.preview_bearing_deg) <= 16.0
            and plan.dist_to_line_px <= 75.0
            and plan.reach_px >= 235.0
        ):
            self.straight_ticks += 1
        else:
            self.straight_ticks = 0

        want_sprint = enable_sprint and should_white_line_sprint(
            walking=self.walking,
            plan=plan,
            has_fish_candidate=has_fish_candidate,
            turn_in_place=False,
            stall_ticks=0,
            currently_sprinting=self.currently_sprinting,
            straight_ticks=self.straight_ticks,
        )
        self.sync_sprint(runtime, adapter, frame, now, want=want_sprint)
        if yaw_dx != 0 and align_camera:
            self._cam(runtime.controller, yaw_dx, 0)
        if on_staircase or on_heading:
            slack = self._bank_slack(runtime, frame, plan, bank_prev)
            trim_key, trim_s, dur = self._compute_lateral_trim(
                0.0 if slack else plan.signed_lateral_px,
                on_staircase=on_staircase,
                tick_s=tick_s,
                careful=careful,
                from_rest=from_rest,
            )
            self._walk_with_lateral_trim(adapter, dur, trim_key, trim_s)
            if slack:
                self._bank_prev = frame
        else:
            dur = max(float(tick_s), CAREFUL_PULSE_S) if (careful and from_rest) else float(tick_s)
            adapter.wait(dur, restore=False)
        if careful:
            self.stop_walk(adapter)
        self.walk_seconds += dur
        if self.jump is not None and self.jump.consumed and not has_fish_candidate and self._can_jump_on_route(plan):
            self.jump.last_advance_at = task_time.monotonic()
        approx_px = 52.0 if self.currently_sprinting else 30.0
        return ("moved", approx_px)

    @property
    def bank_side_locked(self) -> bool:
        return self._bank_reversals >= _BANK_LOCK_REVERSALS

    def _reset_bank_turns(self) -> None:
        self._bank_turns = self._bank_walk_streak = 0
        self._bank_last_dx = self._bank_reversals = 0

    def _turn_inner_bank(
        self, runtime: Runtime, adapter: ForegroundInput, dx: int,
    ) -> tuple[Literal["pivoted", "line_lost"], float]:
        """Count searches and standing turns together: a spurious bank can alternate with a missing one."""
        from .. import inland_lake_fishing as action

        self._bank_turns += 1
        if self._bank_turns > _BANK_REPITCH_TURNS + MAX_NON_PROGRESS_SEARCH_TICKS:
            return ("line_lost", 0.0)
        bank = self.inner_bank
        if bank is not None and bank.inward and not self.bank_side_locked:
            # Count consecutive large reversals in place, not turns around a bend.
            turn = dx if abs(dx) >= _BANK_LARGE_TURN_DX else 0
            if not self._bank_walk_streak and not self._after_pause and turn * self._bank_last_dx < 0:
                self._bank_reversals += 1
            else:
                self._bank_reversals = 0
            self._bank_last_dx = turn
            if self.bank_side_locked:
                side = "左" if bank.inward > 0 else "右"
                runtime.log(f"沿内岸连续反向转动，暂时固定向{side}侧找岸。", detail=True)
        self._bank_walk_streak = 0
        if self._bank_turns == _BANK_REPITCH_TURNS:
            # Use the full startup pitch. A quick post-cast adjustment cannot recover from looking at the sky.
            self._last_pivot = None
            self.last_bearing_deg = 0.0
            self.reset_line_search()
            runtime.log("沿内岸连续转向仍未前进，重新压低镜头寻找岸线。", detail=True)
            with timed("pitch"):
                action.pitch_to_top_down(runtime, adapter, camera_move_fn=self._cam)
        else:
            if self.bank_side_locked and bank is not None and bank.inward * dx > 0:
                # Ignore the opposing pivot or search sweep. Take a small
                # look toward the original water side, then plan again.
                dx = -bank.inward * min(abs(dx), 140)
            self._cam(runtime.controller, dx, 0)
            runtime.sleep(0.07 if self.missing_ticks else 0.055)
        return ("pivoted", 0.0)

    def _step_inner_bank(
        self, runtime: Runtime, adapter: ForegroundInput, frame: Frame, plan: LineContour2DPlan,
        *, now: float, align_camera: bool, has_fish_candidate: bool, enable_sprint: bool, tick_s: float,
    ) -> tuple[Literal["moved", "pivoted", "corner_needs_camera", "line_lost"], float]:
        """Re-evaluate each turn against the inner bank, without latching a painted-line pivot."""
        pivot, yaw = white_line_steer_step(plan.bearing_deg, self.last_bearing_deg, scale=self._steer_scale())
        # On the inside of a bend, forward motion during the camera
        # turn can put us on the divider. Finish the turn on the spot.
        pivot = pivot or abs(plan.bearing_deg) > 34.0
        if pivot:
            self.stop_walk(adapter)
            self.straight_ticks = 0
            self.sync_sprint(runtime, adapter, frame, now, want=False)
            self.last_bearing_deg = plan.bearing_deg
            if not align_camera:
                return ("corner_needs_camera", 0.0)
            self._last_pivot = (int(yaw), float(plan.bearing_deg), float(plan.dist_to_line_px), True)
            return self._turn_inner_bank(runtime, adapter, yaw)
        self.last_bearing_deg = plan.bearing_deg
        self.start_walk(adapter)
        if (abs(plan.bearing_deg) <= 10.0 and abs(plan.preview_bearing_deg) <= 16.0
                and plan.dist_to_line_px <= 75.0 and plan.reach_px >= 235.0):
            self.straight_ticks += 1
        else:
            self.straight_ticks = 0
        want = enable_sprint and should_white_line_sprint(
            walking=self.walking, plan=plan, has_fish_candidate=has_fish_candidate,
            turn_in_place=False, stall_ticks=0, currently_sprinting=self.currently_sprinting,
            straight_ticks=self.straight_ticks,
        )
        self.sync_sprint(runtime, adapter, frame, now, want=want)
        if yaw and align_camera:
            self._cam(runtime.controller, yaw, 0)
        bounded = has_fish_candidate and (
            plan.reach_px < 175 or abs(plan.bearing_deg) > 28 or abs(plan.preview_bearing_deg) > 46
        )
        duration = 0.22 if bounded else (0.025 if has_fish_candidate else tick_s)
        try:
            adapter.wait(duration, restore=False)
        finally:
            if bounded:
                self.stop_walk(adapter)
        self.walk_seconds += duration
        if self._bank_turns:
            self._bank_walk_streak += 1
            if self._bank_walk_streak >= _BANK_RESUME_STEPS:
                self._reset_bank_turns()
        return ("moved", 52.0 if self.currently_sprinting else 30.0)

    def walk_bank(self, adapter: ForegroundInput, keys: tuple[str, ...], duration: float) -> None:
        from .. import inland_lake_fishing as action

        self.straight_ticks = 0
        try:
            action._hold_keys_pulse(adapter, keys, duration)
        finally:
            video_annotations.publish("path", ())
        self.walk_seconds += duration

    def rejoin_bank(self, runtime: Runtime, adapter: ForegroundInput, frame: Frame, now: float) -> bool:
        """Take one bounded step toward the island, with the next frame deciding again."""
        from .. import inland_lake_fishing as action

        bank = self.inner_bank
        if bank is None or not bank.rejoin_dx or runtime.stopped:
            return False
        self.stop_walk(adapter)
        self.sync_sprint(runtime, adapter, frame, now, want=False)
        self.straight_ticks = 0
        if bank.attempts >= 4:
            return False
        bank.attempts += 1
        self.last_bearing_deg = 0.0
        duration = min(0.48, abs(bank.rejoin_dx) / 310.0)
        key = "right" if bank.rejoin_dx > 0 else "left"
        x, y = PLAYER_TILE_CENTER_XY
        video_annotations.publish("path", ((x, y), (x + bank.rejoin_dx, y)))
        action._hold_keys_pulse(adapter, (key,), duration)
        self.walk_seconds += duration
        return True

    def close(self, adapter: ForegroundInput) -> None:
        self.stop_walk(adapter)
        set_line_light(LineLight())

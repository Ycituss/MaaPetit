"""Reusable white-line route navigator for 《星布谷地》(Petit Planet).

Follows a 1-tile-wide continuous path paved with 耕种土路 + 绿茵场 white line
(`obsyc.agent.tree_chopping.line`) in maximum top-down camera pitch so `W`
always walks forward along the line. Shared by:
- auto tree chopping (`action/tree_chopping_line_route.py`), which steps onto
  beside-the-line task tiles to chop and stops at the route end;
- inland lake auto-fishing (`action/inland_lake_fishing.py`), which walks along
  the line scanning for fish shadows, stops to aim/cast/reel, restores pitch and
  yaw after each catch, and loops continuously (naturally on closed loops, or by
  turning 180° at dead ends on open routes).

Registration-free module: safe to import from actions and unit tests without
triggering `@agent_action` registration.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
import math
from typing import Literal, Protocol

import numpy as np

from obsyc.agent.daily.runtime import Runtime
from obsyc.agent.game_keys import Binding
from obsyc.agent.img_types import Frame
from obsyc.agent.navigation import controller as _nav_ctrl
from obsyc.agent.navigation.beacon_nav import VK_LSHIFT, _is_sprinting
from obsyc.agent.navigation.controller import ForegroundInput
from obsyc.agent.tree_chopping.line import (
    GAME_DEFAULT_SUNRISE_H,
    GAME_DEFAULT_SUNSET_H,
    JOG_MAX_REACH_PX,
    LEG_MAX_GAP_ROWS,
    LineBranch,
    LineLight,
    LineRouteView,
    estimate_route_yaw_deg,
    game_hour_now,
    line_light,
    observe_line_route,
    observe_line_route as _default_observe_line_route,
    set_line_light,
)
from obsyc.agent.tree_chopping.vision import (
    GRID_STEP_X,
    GRID_STEP_Y,
    PLAYER_TILE_CENTER_XY,
    ForwardChopTile,
)

_LSHIFT_BINDING = Binding("key", VK_LSHIFT)

# --- Shared walking & camera tuning -------------------------------------------
DEFAULT_WALK_STEP_S: float = 0.22
YAW_ALIGN_TOL_DEG: float = 2.5
YAW_PX_PER_DEG: float = 17.2
YAW_DAMPED_PX_PER_DEG: float = 12.2
YAW_CAMERA_SETTLE_S: float = 0.18
YAW_MIN_PX_PER_DEG: float = 1.0
YAW_MAX_PX_PER_DEG: float = 80.0
YAW_PROBE_DX: int = 80
YAW_LOW_SENS_PROBE_MAX_DX: int = 260
YAW_UNSCALED_ALIGN_PX_PER_DEG: float = 8.0
YAW_SAMPLE_MIN_DX: int = 32
YAW_SAMPLE_MIN_DEG: float = 3.5
YAW_LOCAL_SAMPLE_MIN_DEG: float = 1.5
YAW_TURN_STEP_MAX_DEG: float = 35.0
YAW_TURN_APPROACH_DEG: float = 15.0
YAW_TURN_WRAP_NEG_TOL_DEG: float = 15.0
YAW_TURN_MAX_STEPS: int = 18
YAW_ALIGN_DAMPING: float = 0.80
YAW_SENSITIVITY_WINDOW: int = 8
YAW_SENSITIVITY_RESET_RATIO: float = 1.45

WALK_SPEED_INIT_PX_S: float = 260.0
WALK_SPEED_MIN_PX_S: float = 110.0
WALK_SPEED_MAX_PX_S: float = 360.0
WALK_SPEED_EMA: float = 0.5
WALK_DEAD_S: float = 0.08
WALK_DEAD_FROM_REST_S: float = 0.14
SPEED_SAMPLE_MIN_STEP_S: float = 0.30
BACKWARD_TURN_S: float = 0.135

SETTLE_POLL_S: float = 0.07
SETTLE_STILL_PX: float = 4.0
RECENTER_MIN_OFFSET_PX: float = 45.0
STAND_LATERAL_GLIDE_PX: float = 25.0
STAND_LATERAL_PX_PER_S: float = 300.0

RAIL_OFF_ROAD_PX: float = 34.0
CRUISE_STEP_S: float = 0.45
LATERAL_STEER_PX_PER_S: float = 300.0
TRIM_DEADBAND_PX: float = 14.0
LATERAL_TRIM_GAIN: float = 0.8
LATERAL_TRIM_MAX_S: float = 0.26
LATERAL_TRIM_MIN_S: float = 0.08
OFF_ROAD_MAX_RECOVERIES: int = 3

# --- White-line route state-machine constants ---------------------------------
LINE_YAW_RETRIM_DEG: float = 5.0
LINE_YAW_FALLBACK_DEG: float = 10.0
LINE_SKEW_MIN_ROWS: int = 60
LINE_YAW_RECOVERY_MIN_PX: int = 600
YAW_BIG_TURN_DEG: float = 15.0
YAW_BIG_TURN_MAX_PX: int = 780
LEG_GOES_ON_PX: float = 40.0
START_RAIL_MAX_PX: float = 70.0
START_RECENTER_MAX_PX: float = 170.0
START_BRANCH_MAX_DY_PX: float = 95.0
START_ORTHO_PROBE_MIN_PX: int = 600
CORNER_AT_FEET_DY_PX: float = 40.0
CORNER_ROW_AHEAD_TOL_PX: float = 14.0
CORNER_ROW_BEHIND_TOL_PX: float = 24.0
CORNER_ALIGN_MAX: int = 2
STEP_AIM_PX: float = 10.0
STEP_AIM_FAR_PX: float = 40.0
END_PROBE_S: float = 0.30
END_BACK_AIM_PX: float = 6.0
END_ON_TILE_GAP_PX: float = 20.0
BLIND_PROBE_MAX: int = 3
# Up to above the character's head (~144 px): anything shorter vanishes behind it once it stands in that column.
PEEK_LEG_MIN_PX: float = 150.0
LINE_LOST_MAX: int = 2
LINE_LOST_WINDOW_STEPS: int = 12
LINE_LOST_WINDOW_MAX: int = 6
CORNER_MATCH_PX: float = 150.0
PROGRESS_TILE_MAX_DY_PX: float = 190.0
CORNER_PASSED_DY_PX: float = 80.0
HIDDEN_WALK_MAX: int = 6
PROGRESS_SAMPLE_MAX_PX: float = 260.0
WALK_GLIDE_PX: float = 15.0
CORNER_BEHIND_SEEN_PX: float = CORNER_PASSED_DY_PX + GRID_STEP_Y
MAX_CONSECUTIVE_TURNAROUNDS: int = 2
JOG_FALLBACK_RAIL_MAX_PX: float = 85.0
FAILED_JOG_CLEAR_PX: float = 2.0 * GRID_STEP_Y


class RouteView(Protocol):
    """Minimal view interface shared by tile-color and white-line route observers."""

    @property
    def rail_x(self) -> float | None: ...

    @property
    def tiles(self) -> tuple[ForwardChopTile, ...]: ...

    def side_tiles(self) -> list[ForwardChopTile]: ...


RouteObserver = Callable[[Frame], RouteView]


def release_binding(adapter: ForegroundInput, binding: Binding) -> None:
    """Cleanup-only release of one held key or mouse button without focus/stop gating."""
    if binding.kind == "mouse":
        adapter.release_mouse(binding.code)
    else:
        adapter.release_key(binding.code)


def hold_binding_timed(adapter: ForegroundInput, binding_name: str, seconds: float) -> None:
    """Hold a single logical `GameKeys` key or mouse button for `seconds`, always releasing it."""
    dur = float(seconds)
    if dur <= 0.0:
        return
    adapter.check()
    binding = adapter.bindings.get(binding_name)
    adapter._down(binding)
    try:
        adapter.wait(dur, restore=False)
    finally:
        release_binding(adapter, binding)


def walk_forward_with_trim(
    adapter: ForegroundInput,
    seconds: float,
    lateral_binding: str | None,
    lateral_s: float,
) -> None:
    """Hold `forward` for `seconds`, also holding `lateral_binding` (`left`/`right`) for the first `lateral_s`."""
    dur = float(seconds)
    lat = float(lateral_s) if lateral_binding else 0.0
    if lateral_binding is None or lat < LATERAL_TRIM_MIN_S * 0.5 or dur <= 0.0:
        hold_binding_timed(adapter, "forward", dur)
        return
    lat = max(LATERAL_TRIM_MIN_S, min(lat, dur))
    if dur - lat < LATERAL_TRIM_MIN_S:
        lat = dur
    adapter.check()
    fwd = adapter.bindings.get("forward")
    side = adapter.bindings.get(lateral_binding)
    adapter._down(fwd)
    try:
        adapter._down(side)
        try:
            adapter.wait(lat, restore=False)
        finally:
            release_binding(adapter, side)
        if dur - lat > 0.0:
            adapter.wait(dur - lat, restore=False)
    finally:
        release_binding(adapter, fwd)


def pitch_to_top_down(
    runtime: Runtime,
    adapter: ForegroundInput,
    *,
    steps: int = 7,
    dy_step: int = 200,
    step_delay: float = 0.03,
    settle_delay: float = 0.08,
    camera_move_fn: Callable[..., object] | None = None,
) -> None:
    """Push third-person camera pitch smoothly to the maximum top-down angle."""
    move_fn = _nav_ctrl.relative_camera if camera_move_fn is None else camera_move_fn
    adapter.check()
    for _ in range(max(1, int(steps))):
        if runtime.stopped:
            return
        move_fn(runtime.controller, 0, int(dy_step))
        runtime.sleep(step_delay)
    runtime.sleep(settle_delay)


def ensure_walk_mode(runtime: Runtime, adapter: ForegroundInput, frame: Frame | None) -> None:
    """Disable sprint if active so grid-cell steps never overshoot corners."""
    if frame is None or not _is_sprinting(
        frame, horizontal_scale=getattr(runtime, "capture_horizontal_scale", 1.0)
    ):
        return
    adapter.check()
    adapter._down(_LSHIFT_BINDING)
    try:
        adapter.wait(0.04, restore=False)
    finally:
        release_binding(adapter, _LSHIFT_BINDING)
    runtime.sleep(0.08)


def drag_yaw(
    runtime: Runtime,
    adapter: ForegroundInput,
    dx_total: int,
    *,
    camera_move_fn: Callable[..., object] | None = None,
) -> None:
    """Chunked horizontal relative camera drag."""
    move_fn = _nav_ctrl.relative_camera if camera_move_fn is None else camera_move_fn
    rem = int(dx_total)
    adapter.check()
    while rem != 0 and not runtime.stopped:
        chunk = max(-260, min(260, rem))
        move_fn(runtime.controller, chunk, 0)
        rem -= chunk
        runtime.sleep(0.055)


class YawSensitivity:
    """Session-scoped adaptive estimator for horizontal camera sensitivity (`px / deg`).

    Learns the actual mouse-pixel-to-degree scale from live visual 4-fold grid-skew changes so
    alignment and 90°/180° corner turns stay accurate across arbitrary in-game mouse sensitivities,
    DPI scaling, and mid-run mouse DPI toggles.
    """

    def __init__(self, initial_px_per_deg: float | None = None) -> None:
        self._samples: list[float] = []
        if initial_px_per_deg is not None and YAW_MIN_PX_PER_DEG <= float(initial_px_per_deg) <= YAW_MAX_PX_PER_DEG:
            self._samples.append(float(initial_px_per_deg))

    @property
    def px_per_deg(self) -> float | None:
        if not self._samples:
            return None
        return float(np.median(self._samples))

    def reset(self) -> None:
        self._samples.clear()

    def record(self, dx: int, step_deg: float) -> float | None:
        """Record one measured `(dx, step_deg)` camera response; returns accepted `px/deg` or `None`."""
        adx = abs(int(dx))
        adeg = abs(float(step_deg))
        if adx < YAW_SAMPLE_MIN_DX or adeg < YAW_SAMPLE_MIN_DEG or float(dx) * float(step_deg) <= 0.0:
            return None
        sample = float(adx) / adeg
        if not (YAW_MIN_PX_PER_DEG <= sample <= YAW_MAX_PX_PER_DEG):
            return None
        cur = self.px_per_deg
        if cur is not None and adeg >= 10.0 and (
            sample > cur * YAW_SENSITIVITY_RESET_RATIO or sample < cur / YAW_SENSITIVITY_RESET_RATIO
        ):
            self._samples.clear()
        self._samples.append(sample)
        if len(self._samples) > YAW_SENSITIVITY_WINDOW:
            del self._samples[:-YAW_SENSITIVITY_WINDOW]
        return sample


def unwrap_yaw_step_deg(skew_before: float, skew_after: float, dx: int) -> float:
    """Signed camera yaw delta (deg) caused by `dx`, unwrapped from 4-fold grid skew `(-45, 45]`."""
    if dx == 0:
        return 0.0
    move_sign = 1.0 if dx > 0 else -1.0
    # Positive `dx` turns camera CW (`+Δyaw`), which shifts grid skew by `-Δyaw` (mod 90 deg).
    raw_fwd = move_sign * (float(skew_before) - float(skew_after))
    fwd = ((raw_fwd + YAW_TURN_WRAP_NEG_TOL_DEG) % 90.0) - YAW_TURN_WRAP_NEG_TOL_DEG
    return move_sign * fwd


_unwrap_yaw_step_deg = unwrap_yaw_step_deg


def _min_yaw_dx(ppd: float | None) -> int:
    if ppd is None:
        return 12
    return max(6, min(16, int(round(1.0 * ppd))))


def line_skew(frame: Frame) -> float | None:
    """Camera yaw off the route grid from the fitted leg slope or the any-angle estimator."""
    if observe_line_route is _default_observe_line_route:
        view = observe_line_route(frame, include_tiles=False)
    else:
        view = observe_line_route(frame)
    if view.skew_deg is not None and view.leg_rows >= LINE_SKEW_MIN_ROWS:
        return float(view.skew_deg)
    return estimate_route_yaw_deg(frame)


def _turn_grid_skew(frame: Frame) -> float | None:
    """Continuous 4-fold grid skew `(-45, 45]` deg for closed-loop turns.

    Prefers the whole-road any-angle gradient estimator over `_fit_leg` so short corner legs or
    tight U-turn connectors never introduce sudden chord-slope jumps mid-turn.
    """
    est = estimate_route_yaw_deg(frame)
    if est is not None:
        return float(est)
    return line_skew(frame)


def align_camera_to_line(
    runtime: Runtime,
    adapter: ForegroundInput,
    *,
    max_iters: int = 7,
    tol_deg: float = YAW_ALIGN_TOL_DEG,
    camera_move_fn: Callable[..., object] | None = None,
    yaw_calibration: YawSensitivity | None = None,
    skew_fn: Callable[[Frame], float | None] | None = None,
) -> float | None:
    """Closed-loop camera yaw onto the route grid with online sensitivity adaptation."""
    measure = line_skew if skew_fn is None else skew_fn
    cal = YawSensitivity() if yaw_calibration is None else yaw_calibration
    prev: float | None = None
    last_dx: int | None = None
    local_ppd: float | None = None

    for _ in range(max(1, int(max_iters))):
        if runtime.stopped:
            return prev
        frame = runtime.capture()
        if frame is None:
            return prev
        skew = measure(frame)
        if skew is None:
            return prev
        skew = float(skew)
        if prev is not None and last_dx is not None:
            step_deg = unwrap_yaw_step_deg(prev, skew, last_dx)
            cal.record(last_dx, step_deg)
            if (
                cal.px_per_deg is None
                and float(last_dx) * step_deg > 0.0
                and abs(step_deg) >= YAW_LOCAL_SAMPLE_MIN_DEG
            ):
                est = abs(float(last_dx)) / abs(step_deg)
                if YAW_MIN_PX_PER_DEG <= est <= YAW_MAX_PX_PER_DEG:
                    local_ppd = est
        prev = skew
        if abs(skew) <= tol_deg:
            return skew

        eff_ppd = cal.px_per_deg if cal.px_per_deg is not None else local_ppd
        if eff_ppd is not None:
            step_deg_cmd = max(-YAW_TURN_STEP_MAX_DEG, min(YAW_TURN_STEP_MAX_DEG, skew * YAW_ALIGN_DAMPING))
            dx = int(round(step_deg_cmd * eff_ppd))
            cap = max(220, int(round(YAW_TURN_STEP_MAX_DEG * eff_ppd)))
            dx = max(-cap, min(cap, dx))
        else:
            # Before sensitivity is measured, cap the first step to a safe probe so high-sensitivity
            # setups cannot overshoot past 45 deg or diverge into oscillation.
            dx = int(round(skew * YAW_UNSCALED_ALIGN_PX_PER_DEG))
            dx = max(-YAW_PROBE_DX, min(YAW_PROBE_DX, dx))

        min_dx = _min_yaw_dx(eff_ppd)
        if abs(dx) < min_dx:
            dx = min_dx if skew >= 0.0 else -min_dx
        drag_yaw(runtime, adapter, dx, camera_move_fn=camera_move_fn)
        last_dx = dx
        runtime.sleep(YAW_CAMERA_SETTLE_S)

    pitch_to_top_down(runtime, adapter, steps=2, dy_step=160, camera_move_fn=camera_move_fn)
    runtime.sleep(0.08)
    final = runtime.capture()
    if final is None:
        return prev
    final_skew = measure(final)
    if final_skew is not None and prev is not None and last_dx is not None:
        cal.record(last_dx, unwrap_yaw_step_deg(prev, float(final_skew), last_dx))
    return float(final_skew) if final_skew is not None else prev


def turn_quarter(
    runtime: Runtime,
    adapter: ForegroundInput,
    quarter_turns: int,
    *,
    camera_move_fn: Callable[..., object] | None = None,
    yaw_calibration: YawSensitivity | None = None,
    skew_fn: Callable[[Frame], float | None] | None = None,
) -> float | None:
    """Turn the camera `k * 90 deg` (`+1`: east comes up, `-1`: west comes up, `2`: 180 deg).

    Uses closed-loop incremental rotation with 4-fold grid-skew unwrapping and live `px/deg`
    sensitivity estimation so high-sensitivity setups never overshoot into a 180 deg U-turn
    and low-sensitivity setups never stall short of the corner.
    """
    k = int(quarter_turns)
    cal = YawSensitivity() if yaw_calibration is None else yaw_calibration
    if k == 0:
        return align_camera_to_line(
            runtime,
            adapter,
            max_iters=4,
            camera_move_fn=camera_move_fn,
            yaw_calibration=cal,
            skew_fn=skew_fn,
        )

    turns = 2 if abs(k) >= 2 else 1
    sign = 1 if k > 0 else -1
    target_yaw = float(sign * turns * 90.0)
    measure = _turn_grid_skew if skew_fn is None else skew_fn

    f0 = runtime.capture()
    s0 = measure(f0) if f0 is not None else None
    if s0 is None:
        ppd = cal.px_per_deg if cal.px_per_deg is not None else YAW_PX_PER_DEG
        drag_yaw(
            runtime,
            adapter,
            int(round(target_yaw * ppd)),
            camera_move_fn=camera_move_fn,
        )
        if runtime.stopped:
            return None
        runtime.sleep(YAW_CAMERA_SETTLE_S)
        pitch_to_top_down(runtime, adapter, steps=2, dy_step=160, camera_move_fn=camera_move_fn)
        return align_camera_to_line(
            runtime,
            adapter,
            max_iters=6,
            camera_move_fn=camera_move_fn,
            yaw_calibration=cal,
            skew_fn=measure,
        )

    yaw = -float(s0)
    start_yaw = yaw
    prev_skew = float(s0)
    probe_dx = YAW_PROBE_DX
    probe_dx_acc = 0
    probe_deg_acc = 0.0
    total_dx = 0
    unmeasured_dx = 0
    missing_streak = 0
    stall_streak = 0

    for _ in range(YAW_TURN_MAX_STEPS):
        if runtime.stopped:
            return None
        rem_deg = target_yaw - yaw
        if abs(rem_deg) <= YAW_ALIGN_TOL_DEG and unmeasured_dx == 0:
            if abs(yaw - start_yaw) >= 45.0:
                cal.record(total_dx, yaw - start_yaw)
            break

        move_sign = 1 if rem_deg >= 0.0 else -1
        ppd = cal.px_per_deg
        if unmeasured_dx != 0:
            step_mag = (
                YAW_PROBE_DX
                if ppd is None
                else max(16, min(YAW_LOW_SENS_PROBE_MAX_DX, int(round(12.0 * ppd))))
            )
            dx = move_sign * step_mag
        elif ppd is None:
            dx = move_sign * probe_dx
        else:
            if abs(rem_deg) > YAW_TURN_STEP_MAX_DEG:
                step_deg_cmd = move_sign * YAW_TURN_STEP_MAX_DEG
            elif abs(rem_deg) <= YAW_TURN_APPROACH_DEG:
                step_deg_cmd = rem_deg * 0.85
            else:
                step_deg_cmd = rem_deg * 0.92
            dx = int(round(step_deg_cmd * ppd))
            min_dx = _min_yaw_dx(ppd)
            if abs(dx) < min_dx:
                dx = move_sign * min_dx

        drag_yaw(runtime, adapter, dx, camera_move_fn=camera_move_fn)
        if runtime.stopped:
            return None
        total_dx += dx
        runtime.sleep(YAW_CAMERA_SETTLE_S)

        frame = runtime.capture()
        if frame is None:
            break
        curr_skew = measure(frame)
        if curr_skew is None:
            missing_streak += 1
            unmeasured_dx += dx
            if missing_streak >= 3:
                est_ppd = cal.px_per_deg if cal.px_per_deg is not None else YAW_PX_PER_DEG
                yaw += float(unmeasured_dx) / est_ppd
                unmeasured_dx = 0
                leftover_deg = target_yaw - yaw
                if abs(leftover_deg) > YAW_ALIGN_TOL_DEG:
                    drag_yaw(
                        runtime,
                        adapter,
                        int(round(leftover_deg * est_ppd)),
                        camera_move_fn=camera_move_fn,
                    )
                    if runtime.stopped:
                        return None
                    runtime.sleep(YAW_CAMERA_SETTLE_S)
                break
            continue

        missing_streak = 0
        eff_dx = unmeasured_dx + dx
        unmeasured_dx = 0
        est_ppd_for_unwrap = cal.px_per_deg
        if (
            eff_dx != dx
            and est_ppd_for_unwrap is not None
            and abs(float(eff_dx)) / est_ppd_for_unwrap >= 60.0
        ):
            step_deg = float(eff_dx) / est_ppd_for_unwrap
            yaw += step_deg
            yaw += ((-float(curr_skew) - yaw + 45.0) % 90.0) - 45.0
        else:
            step_deg = unwrap_yaw_step_deg(prev_skew, float(curr_skew), eff_dx)
            cal.record(eff_dx, step_deg)
            if cal.px_per_deg is None and float(eff_dx) * step_deg > 0.0:
                probe_dx_acc += abs(eff_dx)
                probe_deg_acc += abs(step_deg)
                if probe_deg_acc >= YAW_SAMPLE_MIN_DEG:
                    cal.record(probe_dx_acc, probe_deg_acc)
                elif abs(step_deg) < 4.5:
                    probe_dx = min(YAW_LOW_SENS_PROBE_MAX_DX, int(round(probe_dx * 2.2)))
            yaw += step_deg

        prev_skew = float(curr_skew)

        if abs(step_deg) < 0.8:
            stall_streak += 1
            if stall_streak >= 3:
                break
        else:
            stall_streak = 0

    if runtime.stopped:
        return None
    pitch_to_top_down(runtime, adapter, steps=2, dy_step=160, camera_move_fn=camera_move_fn)
    return align_camera_to_line(
        runtime,
        adapter,
        max_iters=6,
        camera_move_fn=camera_move_fn,
        yaw_calibration=cal,
        skew_fn=measure,
    )


def _looks_like_corner_180_overshoot(after: LineRouteView, quarter_turn: int) -> bool:
    """True when an L-corner `±90°` turn overshot into a `180°` U-turn back onto the incoming leg."""
    if quarter_turn == 0 or abs(quarter_turn) >= 2:
        return False
    expected_back = "east" if quarter_turn > 0 else "west"
    opposite_side = "west" if quarter_turn > 0 else "east"
    return (
        after.ahead_px >= LEG_GOES_ON_PX
        and after.behind_px < LEG_GOES_ON_PX
        and after.branch(opposite_side, max_abs_dy=CORNER_AT_FEET_DY_PX) is not None
        and after.branch(expected_back, max_abs_dy=CORNER_AT_FEET_DY_PX) is None
    )


def capture_settled_view(
    runtime: Runtime,
    observe: RouteObserver,
    *,
    max_polls: int = 3,
) -> tuple[Frame, RouteView] | None:
    """Capture until the road column stops moving on screen; returns `(frame, view)`."""
    frame = runtime.capture()
    if frame is None:
        return None
    view = observe(frame)
    for _ in range(max(0, int(max_polls) - 1)):
        if view.rail_x is None or runtime.stopped:
            break
        runtime.sleep(SETTLE_POLL_S)
        nxt = runtime.capture()
        if nxt is None:
            break
        nview = observe(nxt)
        if nview.rail_x is None:
            break
        still = abs(nview.rail_x - view.rail_x) <= SETTLE_STILL_PX
        frame, view = nxt, nview
        if still:
            break
    return (frame, view)


def settled_line_view(
    runtime: Runtime,
    observe: RouteObserver = observe_line_route,
) -> LineRouteView | None:
    """Return a settled `LineRouteView`, or `None` when capture fails."""
    settled = capture_settled_view(runtime, observe, max_polls=2)
    view = None if settled is None else settled[1]
    return view if isinstance(view, LineRouteView) else None


def recenter_on_rail(
    runtime: Runtime,
    adapter: ForegroundInput,
    observe: RouteObserver,
    *,
    min_offset_px: float = RECENTER_MIN_OFFSET_PX,
    max_pulses: int = 2,
    first_turn_s: float = 0.0,
    log_tag: str | None = None,
) -> tuple[float | None, str | None]:
    """Bring the feet back next to the road column only when clearly off it, with coarse standing taps."""
    ox, _ = PLAYER_TILE_CENTER_XY
    settled = capture_settled_view(runtime, observe, max_polls=2)
    if settled is None or settled[1].rail_x is None:
        return (None, None)
    rail = float(settled[1].rail_x)
    trail = [f"{rail - float(ox):+.0f}"]
    first_right: bool | None = None
    for _ in range(max(1, int(max_pulses))):
        if runtime.stopped:
            break
        rdx = rail - float(ox)
        if abs(rdx) <= float(min_offset_px):
            break
        if first_right is not None and (rdx > 0.0) != first_right:
            break
        turn = float(first_turn_s) if first_right is None else 0.0
        first_right = rdx > 0.0
        key = "right" if first_right else "left"
        dur = turn + max(0.05, min(0.25, (abs(rdx) - STAND_LATERAL_GLIDE_PX) / STAND_LATERAL_PX_PER_S))
        hold_binding_timed(adapter, key, dur)
        trail.append(f"{'D' if first_right else 'A'}{dur:.2f}")
        runtime.sleep(0.10)
        settled = capture_settled_view(runtime, observe, max_polls=2)
        if settled is None or settled[1].rail_x is None:
            break
        rail = float(settled[1].rail_x)
        trail.append(f"{rail - float(ox):+.0f}")
    if log_tag and len(trail) > 1:
        runtime.log(f"{log_tag}回正 rail: {' → '.join(trail)}", detail=True)
    moved = None if first_right is None else ("east" if first_right else "west")
    return (rail, moved)


def measure_forward_progress(
    prev_tiles: Sequence[ForwardChopTile],
    tiles: Sequence[ForwardChopTile],
    rail_shift_dx: float,
    expect_px: float,
) -> float | None:
    """Median on-screen forward travel of landmarks seen before and after one walk step."""
    lo, hi = 0.35 * float(expect_px), 2.4 * float(expect_px) + 20.0
    used: set[int] = set()
    moves: list[float] = []
    for pt in prev_tiles:
        best_idx: int | None = None
        best_err = math.inf
        for idx, tile in enumerate(tiles):
            if idx in used or abs((tile.dx - pt.dx) - float(rail_shift_dx)) > 25.0:
                continue
            moved = tile.dy - pt.dy
            if lo <= moved <= hi and abs(moved - expect_px) < best_err:
                best_idx, best_err = idx, abs(moved - expect_px)
        if best_idx is not None:
            used.add(best_idx)
            moves.append(tiles[best_idx].dy - pt.dy)
    return float(np.median(moves)) if moves else None


def _skip_side_set(skip_side: str | None, skip_sides: Iterable[str]) -> set[str]:
    skipped = set(skip_sides)
    if skip_side is not None:
        skipped.add(skip_side)
    return skipped


def branch_at_feet(
    view: LineRouteView,
    skip_side: str | None = None,
    *,
    skip_sides: Iterable[str] = (),
) -> LineBranch | None:
    skipped = _skip_side_set(skip_side, skip_sides)
    here = [b for b in view.branches if abs(b.dy) <= CORNER_AT_FEET_DY_PX and b.side not in skipped]
    return max(here, key=lambda b: b.reach_px) if here else None


def track_corner(
    corner: LineBranch | None,
    view: LineRouteView,
    skip_side: str | None = None,
    *,
    skip_sides: Iterable[str] = (),
) -> LineBranch | None:
    """Keep the nearest turn ahead, refreshed whenever a branch shows near where it is expected."""
    skipped = _skip_side_set(skip_side, skip_sides)
    ahead = [b for b in view.branches if b.dy <= CORNER_AT_FEET_DY_PX and b.side not in skipped]
    if corner is not None and corner.side in skipped:
        corner = None
    if corner is not None:
        same_side = [
            b
            for b in view.branches
            if b.side == corner.side and b.side not in skipped and b.dy <= CORNER_BEHIND_SEEN_PX
        ]
        corner_dy = corner.dy
        near = [b for b in same_side if abs(b.dy - corner_dy) <= CORNER_MATCH_PX]
        if near:
            match = min(near, key=lambda b: abs(b.dy - corner_dy))
            jog = match.jog or (corner.jog and match.reach_px <= JOG_MAX_REACH_PX)
            return LineBranch(
                match.side,
                match.dy,
                match.reach_px,
                jog,
                back=match.back,
                band_rows=match.band_rows or corner.band_rows,
                wide_rows=match.wide_rows or corner.wide_rows,
                onward_rows=match.onward_rows if not jog else (match.onward_rows or corner.onward_rows),
            )
        if (
            not same_side
            and view.ahead_px >= LEG_GOES_ON_PX
            and view.ahead_px > -corner.dy + 1.5 * GRID_STEP_Y
            and not view.hidden_ahead
        ):
            return None
        if corner.dy > CORNER_PASSED_DY_PX + GRID_STEP_Y:
            return None
        return corner
    return max(ahead, key=lambda b: b.dy) if ahead else None


def _has_jog_forward_road(
    view: LineRouteView | None,
    *,
    ox: float = float(PLAYER_TILE_CENTER_XY[0]),
    this_leg: float | None = None,
    next_leg: float | None = None,
    est_shift: float = 0.0,
) -> bool:
    """True when a Z-bend jog sidestep actually landed on a continuing forward leg."""
    if view is None:
        return False
    if view.resume_ahead_px is not None:
        return True
    if not (
        view.ahead_px >= LEG_GOES_ON_PX
        and (view.ahead_gap_px <= LEG_MAX_GAP_ROWS or branch_at_feet(view) is None)
    ):
        return False
    # Moving sideways off the old leg unmasks its last < 1 tile stub above the sprite head
    # (`ahead_px` jumps from 0 to ~42px with long `behind_px`, whether `end_ahead` is True on a
    # dead-end or False on a 90° corner whose branch sits at `y_top`): never accept an old-leg stub.
    if view.ahead_px < float(GRID_STEP_Y) and view.behind_px >= float(GRID_STEP_Y):
        return False
    if view.rail_x is not None:
        seen_x = float(view.rail_x)
        if abs(seen_x - ox) > START_RAIL_MAX_PX:
            return False
        # Reject off-center views closer to `this_leg` only when they plausibly belong to the old leg
        # (long road behind or short road ahead), so a slightly overshot genuine Z-bend (`ahead >= 1.5 tiles`,
        # `behind < 1 tile`) is still accepted as `"jog"` and recentered normally.
        looks_like_old_leg = (
            view.behind_px >= float(GRID_STEP_Y) or view.ahead_px < 1.5 * float(GRID_STEP_Y)
        )
        if (
            looks_like_old_leg
            and this_leg is not None
            and next_leg is not None
            and abs(seen_x - ox) > RAIL_OFF_ROAD_PX
            and abs(seen_x - (this_leg + est_shift)) < abs(seen_x - (next_leg + est_shift))
        ):
            return False
    return True


def _has_corner_continuation(
    view: LineRouteView | None,
    ox: float,
    *,
    came_from: str | None = None,
) -> bool:
    """True when a fallback 90° turn landed facing a continuing road near the feet column."""
    if view is None:
        return False
    if view.resume_ahead_px is not None:
        return view.rail_x is None or abs(view.rail_x - ox) <= JOG_FALLBACK_RAIL_MAX_PX
    if view.rail_x is None or abs(view.rail_x - ox) > JOG_FALLBACK_RAIL_MAX_PX:
        return False
    if view.ahead_px >= LEG_GOES_ON_PX and (
        view.ahead_gap_px <= LEG_MAX_GAP_ROWS
        or (
            view.ahead_px >= PEEK_LEG_MIN_PX
            and branch_at_feet(view, skip_side=came_from) is None
        )
    ):
        return True
    # A short 1-tile continuation ahead (e.g. after sidestepping onto a 2-tile U-turn bridge) can be
    # hidden behind the player sprite (`ahead_px == 0`) while the next corner branch shows ahead (`dy < -40`).
    return view.under_feet and any(b.dy < -CORNER_AT_FEET_DY_PX for b in view.branches)


def start_quarter_turns(view: LineRouteView, *, back: bool = False) -> int | None:
    """Camera turn that puts the route's way on from the start tile up the screen; `None` if no line at feet.

    `back`: rather the way back, for a character that has just come along the line.
    """
    ox = float(PLAYER_TILE_CENTER_XY[0])
    on_leg = view.rail_x is not None and abs(view.rail_x - ox) <= START_RAIL_MAX_PX
    br = branch_at_feet(view)
    ways = [
        0 if on_leg and (view.ahead_px >= LEG_GOES_ON_PX or view.resume_ahead_px is not None) else None,
        None if br is None else -1 if br.side == "west" else 1,
        2 if on_leg and view.behind_px >= LEG_GOES_ON_PX else None,
    ]
    return next((k for k in (reversed(ways) if back else ways) if k is not None), None)


def quarter_turn_zh(k: int) -> str:
    return "180°" if abs(k) >= 2 else ("向左 90°" if k < 0 else "向右 90°")


def landmark_progress(
    prev: LineRouteView,
    view: LineRouteView,
    expect_px: float,
    rail_shift: float,
) -> float | None:
    """Forward travel between two frames from what moved down the screen: task tiles, a corner, the road end."""
    moved = measure_forward_progress(
        [t for t in prev.tiles if t.dy <= PROGRESS_TILE_MAX_DY_PX],
        [t for t in view.tiles if t.dy <= PROGRESS_TILE_MAX_DY_PX],
        rail_shift,
        expect_px,
    )
    if moved is not None:
        return moved
    lo, hi = 0.35 * float(expect_px), min(PROGRESS_SAMPLE_MAX_PX, 2.4 * float(expect_px) + 20.0)
    samples: list[float] = []
    for side in ("west", "east"):
        a = [b for b in prev.branches if b.side == side and b.dy < -CORNER_AT_FEET_DY_PX]
        b = [b for b in view.branches if b.side == side]
        if a and b:
            pa = max(a, key=lambda x: x.dy)
            pb = min(b, key=lambda x: abs((x.dy - pa.dy) - expect_px))
            if lo <= pb.dy - pa.dy <= hi:
                samples.append(pb.dy - pa.dy)
    if prev.end_ahead and view.end_ahead and lo <= prev.ahead_px - view.ahead_px <= hi:
        samples.append(prev.ahead_px - view.ahead_px)
    return float(np.median(samples)) if samples else None


def _clock_zh(hour: float) -> str:
    total_mins = int(hour * 60 + 1e-6) % (24 * 60)
    return f"{total_mins // 60:02d}:{total_mins % 60:02d}"


def lighting_label_zh(lighting: str) -> str:
    return {"night": "夜间", "dusk": "黄昏"}.get(lighting, "白天")


def light_zh(
    light: LineLight,
    sunrise_h: float = GAME_DEFAULT_SUNRISE_H,
    sunset_h: float = GAME_DEFAULT_SUNSET_H,
    *,
    now_hour: float | None = None,
) -> str:
    """Start-log words for the server-clock light limits."""
    hour = game_hour_now() if now_hour is None else float(now_hour)
    clock = (
        f"服务器时间 {_clock_zh(hour)}（游戏日照设置 日出 {_clock_zh(sunrise_h)}、"
        f"日落 {_clock_zh(sunset_h)}）"
    )
    if light.dusk:
        return f"{clock}，黄昏（沙土砖按夕阳下的橙红和树影里的粉色认，阴影里的淡蓝白线也算）"
    if not light.sun:
        return f"{clock}，日照 0"
    return (
        f"{clock}，日照 {light.sun:.2f}（土路亮度上限 {light.soil_brown_v_max}，"
        f"沙土砖亮度下限 {light.task_day_v_min}，饱和度上限 {light.task_day_s_max}）"
    )


def view_log(view: LineRouteView) -> str:
    ox = float(PLAYER_TILE_CENTER_XY[0])
    rail = "-" if view.rail_x is None else f"{view.rail_x - ox:+.0f}"
    skew = "-" if view.skew_deg is None else f"{view.skew_deg:+.1f}°/{view.leg_rows}"
    branches = [(f"{b.side[0].upper()}{'J' if b.jog else ''}", round(b.dy)) for b in view.branches]
    flags = ("终点" if view.end_ahead else "") + ("遮挡" if view.hidden_ahead else "")
    return (
        f"rail={rail} 偏角={skew} ahead={view.ahead_px:.0f} behind={view.behind_px:.0f} "
        f"脚下线={'有' if view.under_feet else '无'} 分叉={branches}{(' ' + flags) if flags else ''}"
    )


def _capture_or(runtime: Runtime, fallback: Frame) -> Frame:
    frame = runtime.capture()
    return fallback if frame is None else frame


@dataclass(frozen=True)
class LineStartupResult:
    ok: bool
    frame: Frame | None
    view: LineRouteView | None
    light: LineLight
    k_start: int | None
    reason: str = ""


@dataclass(frozen=True)
class LineFrameState:
    frame: Frame
    view: LineRouteView
    progress_px: float
    rail_shift: float | None
    chain_before: int
    br_here: LineBranch | None
    corner_here: bool
    light: LineLight


AdvanceKind = Literal[
    "corner_align",
    "jog",
    "jog_reverted",
    "turned_corner",
    "walked",
    "probed",
    "backed_onto_end",
    "peek_turned",
    "turned_around",
    "route_end",
    "corner_needs_camera",
]


@dataclass(frozen=True)
class LineAdvanceOutcome:
    kind: AdvanceKind
    quarter_turns: int = 0
    lateral_shift_px: float = 0.0
    step_progress_px: float = 0.0


class LineRouteNavigator:
    """Stateful white-line route follower shared across tree chopping and inland lake fishing."""

    def __init__(
        self,
        *,
        observe: Callable[[Frame], LineRouteView] = observe_line_route,
        observe_line_only: Callable[[Frame], LineRouteView] | None = None,
        camera_move_fn: Callable[..., object] | None = None,
        clock_hour_fn: Callable[[], float] | None = None,
        sunrise_h: float = GAME_DEFAULT_SUNRISE_H,
        sunset_h: float = GAME_DEFAULT_SUNSET_H,
    ) -> None:
        self.observe = observe
        if observe_line_only is not None:
            self._observe_line: Callable[[Frame], LineRouteView] = observe_line_only
        elif observe is _default_observe_line_route:
            self._observe_line = lambda f: observe_line_route(f, include_tiles=False)
        else:
            self._observe_line = observe
        self.camera_move_fn = camera_move_fn
        self.clock_hour_fn: Callable[[], float] = game_hour_now if clock_hour_fn is None else clock_hour_fn
        self.sunrise_h: float = float(sunrise_h)
        self.sunset_h: float = float(sunset_h)
        self.grid_steps: int = 0
        self.pending_progress_px: float = 0.0
        self.fwd_speed: float = WALK_SPEED_INIT_PX_S
        self.speed_probe: tuple[float, LineRouteView] | None = None
        self.walk_chain: int = 0
        self.lateral_facing: str | None = None
        self.prev_rail_x: float | None = None
        self.off_line_recoveries: int = 0
        self.lost_count: int = 0
        self.lost_back_steps: list[int] = []
        self.corner_aligns: int = 0
        self.end_dy: float | None = None
        self.corner: LineBranch | None = None
        self.came_from: str | None = None
        self.since_turn_px: float = 0.0
        self.since_turn_known: bool = True  # `False`: moved by something else than walking, see how far the leg shows behind.
        self.hidden_walks: int = 0
        self.end_confirmed: bool = False
        self.end_seen_on_leg: bool = False
        self.blind_probes: int = 0
        self.back_steps: int = 0
        self.hidden_on_leg: bool = False
        self.consecutive_turnarounds: int = 0
        self.failed_jog_sides: set[str] = set()
        self.failed_jog_dist_px: float = 0.0
        self.yaw_calibration: YawSensitivity = YawSensitivity()

    def close(self) -> None:
        """Restore default server-clock line light thresholds."""
        set_line_light(LineLight())

    def reset_leg(self) -> None:
        """Reset per-leg corner/end tracking after a 90° corner, Z-bend jog, or 180° turnaround."""
        self.end_dy = None
        self.end_confirmed = False
        self.end_seen_on_leg = False
        self.blind_probes = 0
        self.back_steps = 0
        self.corner = None
        self.hidden_walks = 0
        self.hidden_on_leg = False
        self.corner_aligns = 0
        self.prev_rail_x = None
        self.lateral_facing = None
        self.failed_jog_sides.clear()
        self.failed_jog_dist_px = 0.0

    def note_backward_px(self, back_px: float) -> None:
        """Keep per-leg turn and failed-jog distance guards consistent after a caller backs up."""
        dist = max(0.0, float(back_px))
        self.since_turn_px = max(0.0, self.since_turn_px - dist)
        self.failed_jog_dist_px -= dist

    def reset_after_activity(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        *,
        align_camera: bool = True,
        restore_pitch: bool = True,
        retrim_yaw: bool = True,
    ) -> None:
        """Restore top-down pitch and camera alignment after a non-walking activity (e.g. fishing/reconnect)."""
        if align_camera:
            if restore_pitch:
                pitch_to_top_down(runtime, adapter, steps=4, dy_step=180, camera_move_fn=self.camera_move_fn)
            if retrim_yaw and not runtime.stopped:
                align_camera_to_line(
                    runtime,
                    adapter,
                    max_iters=4,
                    camera_move_fn=self.camera_move_fn,
                    yaw_calibration=self.yaw_calibration,
                )
        self.prev_rail_x = None
        self.speed_probe = None
        self.walk_chain = 0
        self.lateral_facing = None
        self.pending_progress_px = 0.0

    def return_from_detour(
        self, runtime: Runtime, adapter: ForegroundInput, *, first_turn_s: float = 0.0, log_tag: str | None = None
    ) -> bool:
        """Get back onto the line after something else than walking took the character off it (fetching a drop).

        That went along the leg as well: a corner or the end seen before is no longer where it was, and the corner last
        turned at can lie well behind by now. Returns whether the line goes straight on ahead from here.
        """
        recenter_on_rail(runtime, adapter, self._observe_line, first_turn_s=first_turn_s, log_tag=log_tag)
        here = settled_line_view(runtime, self._observe_line)
        straight = here is not None and here.rail_x is not None and here.ahead_px >= LEG_GOES_ON_PX
        if (
            here is not None
            and here.gap_behind_px is not None
            and not here.under_feet
            and here.behind_capped
            and here.behind_px - here.gap_behind_px >= 0.5 * GRID_STEP_Y  # The leg walked, not a row that lies across.
        ):
            # Past a corner or the line's end. A line further ahead is another stretch, whatever it looks like.
            self._back_onto_end(runtime, adapter, here)
            straight = False
        self.reset_leg()
        self.reset_after_activity(runtime, adapter, align_camera=False)
        self.since_turn_known = False
        if here is not None and (bend := next((br for br in here.branches if br.back), None)) is not None:
            self.came_from = bend.side  # Carried over it: right past a Z bend it would pass for a corner to turn at.
        return straight

    def _walk(self, runtime: Runtime, adapter: ForegroundInput, binding: str, seconds: float) -> None:
        hold_binding_timed(adapter, binding, seconds)
        runtime.sleep(0.05)

    def startup(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        *,
        align_camera: bool = True,
        back: bool = False,
        missing_line_msg: str | None = None,
        no_camera_msg: str | None = None,
        on_start_frame: Callable[[Frame], None] | None = None,
        on_aligned_frame: Callable[[Frame], None] | None = None,
    ) -> LineStartupResult:
        """Disable sprint, lock top-down pitch, align yaw onto the white line, and orient forward (`W`).

        `back`: the character has just come along the line, start with the way back.
        """
        light = line_light(self.clock_hour_fn(), self.sunrise_h, self.sunset_h)
        set_line_light(light)
        ensure_walk_mode(runtime, adapter, runtime.capture())
        if align_camera:
            pitch_to_top_down(runtime, adapter, steps=7, dy_step=200, camera_move_fn=self.camera_move_fn)
        frame = runtime.capture()
        if frame is None:
            return LineStartupResult(False, None, None, light, None, reason="empty_frame")
        if on_start_frame is not None:
            on_start_frame(frame)

        if align_camera:
            align_camera_to_line(
                runtime,
                adapter,
                camera_move_fn=self.camera_move_fn,
                yaw_calibration=self.yaw_calibration,
            )
            frame = _capture_or(runtime, frame)
        view = self._observe_line(frame)
        k_start = start_quarter_turns(view, back=back)

        ox = float(PLAYER_TILE_CENTER_XY[0])

        def _try_recenter_off_line(
            cur_frame: Frame,
            cur_view: LineRouteView,
            *,
            log_tag: str,
            log_offset: bool = False,
        ) -> tuple[Frame, LineRouteView, int | None, bool]:
            if not (
                cur_view.rail_x is not None
                and START_RAIL_MAX_PX < abs(cur_view.rail_x - ox) <= START_RECENTER_MAX_PX
                and (
                    cur_view.ahead_px >= LEG_GOES_ON_PX
                    or cur_view.behind_px >= LEG_GOES_ON_PX
                    or cur_view.resume_ahead_px is not None
                )
            ):
                return cur_frame, cur_view, start_quarter_turns(cur_view, back=back), False
            if log_offset:
                runtime.log(f"启动位置偏离白线 {cur_view.rail_x - ox:+.0f}px，先横移回到线上。", detail=True)
            recenter_on_rail(
                runtime,
                adapter,
                self._observe_line,
                min_offset_px=START_RAIL_MAX_PX,
                max_pulses=2,
                log_tag=log_tag,
            )
            next_frame = _capture_or(runtime, cur_frame)
            next_view = self._observe_line(next_frame)
            return next_frame, next_view, start_quarter_turns(next_view, back=back), True

        # Startup recovery 1: player started ~0.7–1.7 tiles beside a visible white line (e.g. on a chop tile).
        if k_start is None:
            frame, view, k_start, _ = _try_recenter_off_line(frame, view, log_tag="启动", log_offset=True)

        # Startup recovery 2: line runs horizontally just off the feet row or is occluded straight ahead.
        if k_start is None and align_camera:
            near_br = [b for b in view.branches if abs(b.dy) <= START_BRANCH_MAX_DY_PX]
            if near_br:
                chosen = min(near_br, key=lambda b: abs(b.dy))
                k_start = -1 if chosen.side == "west" else 1
            elif view.rail_x is None and view.line_px >= START_ORTHO_PROBE_MIN_PX:
                turn_quarter(
                    runtime,
                    adapter,
                    1,
                    camera_move_fn=self.camera_move_fn,
                    yaw_calibration=self.yaw_calibration,
                )
                probe_frame = _capture_or(runtime, frame)
                probe_view = self._observe_line(probe_frame)
                probe_k = start_quarter_turns(probe_view, back=back)
                if probe_k is None:
                    probe_frame, probe_view, probe_k, _ = _try_recenter_off_line(
                        probe_frame, probe_view, log_tag="启动转角后"
                    )
                if probe_k is not None:
                    frame, view, k_start = probe_frame, probe_view, probe_k
                else:
                    turn_quarter(
                        runtime,
                        adapter,
                        -1,
                        camera_move_fn=self.camera_move_fn,
                        yaw_calibration=self.yaw_calibration,
                    )

        if k_start is None:
            if missing_line_msg:
                runtime.log(missing_line_msg)
            return LineStartupResult(False, frame, view, light, None, reason="no_start_line")
        if k_start != 0:
            if not align_camera:
                if no_camera_msg:
                    runtime.log(no_camera_msg)
                return LineStartupResult(False, frame, view, light, k_start, reason="no_start_line")
            turn_quarter(
                runtime,
                adapter,
                k_start,
                camera_move_fn=self.camera_move_fn,
                yaw_calibration=self.yaw_calibration,
            )
            frame = _capture_or(runtime, frame)
            view = self._observe_line(frame)
            frame, view, _, _ = _try_recenter_off_line(frame, view, log_tag="启动转角后")
            runtime.log(f"已将镜头转{quarter_turn_zh(k_start)}，让白线朝屏幕上方延伸（W 沿路前进）。", detail=True)
        if on_aligned_frame is not None:
            on_aligned_frame(frame)
        return LineStartupResult(True, frame, view, light, k_start, reason="ok")

    def consume_step_context(self) -> tuple[tuple[float, LineRouteView] | None, int, LineLight]:
        """Advance per-iteration lighting and consume `speed_probe` / `walk_chain` before frame checks."""
        light = line_light(self.clock_hour_fn(), self.sunrise_h, self.sunset_h)
        set_line_light(light)
        probe, self.speed_probe = self.speed_probe, None
        chain_before, self.walk_chain = self.walk_chain, 0
        return (probe, chain_before, light)

    def observe_frame(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        frame: Frame,
        *,
        probe: tuple[float, LineRouteView] | None,
        chain_before: int,
        light: LineLight,
        align_camera: bool = True,
    ) -> LineFrameState:
        """Observe the white line on `frame`, auto-retrim camera yaw if drifted, and update route state."""
        view = self.observe(frame)
        if (
            align_camera
            and view.skew_deg is not None
            and view.leg_rows >= LINE_SKEW_MIN_ROWS
            and abs(view.skew_deg) > LINE_YAW_RETRIM_DEG
        ):
            runtime.log(f"镜头偏转 {view.skew_deg:+.1f}°，按白线回正镜头。", detail=True)
            align_camera_to_line(
                runtime,
                adapter,
                max_iters=3,
                camera_move_fn=self.camera_move_fn,
                yaw_calibration=self.yaw_calibration,
            )
            self.prev_rail_x = None
            probe = None
            refreshed = runtime.capture()
            if refreshed is not None:
                frame = refreshed
                view = self.observe(frame)
        elif (
            align_camera
            and (view.rail_x is None or view.leg_rows < LINE_SKEW_MIN_ROWS)
            and not view.branches
            and view.line_px >= LINE_YAW_RECOVERY_MIN_PX
        ):
            # When the camera drifts past ~24°, vertical leg fitting either returns `None` or latches onto a
            # short stub (`leg_rows < LINE_SKEW_MIN_ROWS`) with a bogus ~0° slope. Recover via the modulo-90°
            # any-angle estimator whenever it sees a genuine > 10° grid tilt.
            est = estimate_route_yaw_deg(frame)
            if est is not None and abs(est) > LINE_YAW_FALLBACK_DEG:
                runtime.log(f"白线大幅偏斜（{est:+.1f}°），按任意角估算回正镜头。", detail=True)
                align_camera_to_line(
                    runtime,
                    adapter,
                    max_iters=4,
                    camera_move_fn=self.camera_move_fn,
                    yaw_calibration=self.yaw_calibration,
                )
                self.prev_rail_x = None
                probe = None
                refreshed = runtime.capture()
                if refreshed is not None:
                    frame = refreshed
                    view = self.observe(frame)

        if probe is not None:
            p_dur, p_view = probe
            p_shift = (
                view.rail_x - p_view.rail_x if view.rail_x is not None and p_view.rail_x is not None else 0.0
            )
            moved = landmark_progress(p_view, view, self.pending_progress_px, p_shift)
            if moved is not None:
                sample = max(0.0, moved - WALK_GLIDE_PX) / max(0.05, p_dur - WALK_DEAD_S)
                sample = max(WALK_SPEED_MIN_PX_S, min(WALK_SPEED_MAX_PX_S, sample))
                self.fwd_speed = (1.0 - WALK_SPEED_EMA) * self.fwd_speed + WALK_SPEED_EMA * sample
                self.pending_progress_px = moved

        rail_shift: float | None = None
        if view.rail_x is not None and self.prev_rail_x is not None:
            rail_shift = float(view.rail_x) - self.prev_rail_x
        self.prev_rail_x = float(view.rail_x) if view.rail_x is not None else None

        progress_px = float(self.pending_progress_px)
        if self.end_dy is not None:
            self.end_dy = float(self.end_dy + progress_px)
        if self.corner is not None:
            self.corner = LineBranch(
                self.corner.side,
                self.corner.dy + progress_px,
                self.corner.reach_px,
                self.corner.jog,
                back=self.corner.back,
                band_rows=self.corner.band_rows,
                wide_rows=self.corner.wide_rows,
                onward_rows=self.corner.onward_rows,
            )
        self.since_turn_px += max(0.0, progress_px)
        if not self.since_turn_known:
            self.since_turn_px, self.since_turn_known = float(view.behind_px), True
        if self.since_turn_px >= GRID_STEP_Y:
            self.came_from = None
        if self.failed_jog_sides:
            self.failed_jog_dist_px += progress_px
            if view.ahead_px >= LEG_GOES_ON_PX and self.failed_jog_dist_px >= FAILED_JOG_CLEAR_PX:
                self.failed_jog_sides.clear()
                self.failed_jog_dist_px = 0.0
        self.pending_progress_px = 0.0

        skip_sides = _skip_side_set(self.came_from, self.failed_jog_sides)
        self.corner = track_corner(self.corner, view, skip_sides=skip_sides)
        if view.end_ahead and view.ahead_px >= LEG_GOES_ON_PX:
            self.end_dy = -float(view.ahead_px)
            self.end_seen_on_leg = True
        elif view.ahead_px >= LEG_GOES_ON_PX and not view.end_ahead:
            self.end_dy = None
        if view.hidden_ahead:
            self.hidden_on_leg = True
        if view.ahead_px >= LEG_GOES_ON_PX:
            self.blind_probes = 0
            self.back_steps = 0
            self.end_confirmed = False

        br_here = seen_here = branch_at_feet(view, skip_sides=skip_sides)
        if (
            br_here is None
            and self.corner is not None
            and self.corner.side not in skip_sides
            and -CORNER_AT_FEET_DY_PX <= self.corner.dy <= CORNER_PASSED_DY_PX
        ):
            br_here = self.corner
        # A line ahead that only starts past open ground (not under the sprite) is another stretch beyond the
        # turn (a lane right next to this one), not this leg going on. That takes a turn in sight: one only remembered
        # may never have been there (the edge of a snowed-in road read as a branch), so any line ahead is walked on.
        corner_here = br_here is not None and (
            view.ahead_px < LEG_GOES_ON_PX or (seen_here is not None and view.ahead_gap_px > LEG_MAX_GAP_ROWS)
        )

        return LineFrameState(
            frame=frame,
            view=view,
            progress_px=progress_px,
            rail_shift=rail_shift,
            chain_before=chain_before,
            br_here=br_here,
            corner_here=corner_here,
            light=light,
        )

    def handle_missing_line(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        state: LineFrameState,
        *,
        walk_step_s: float = DEFAULT_WALK_STEP_S,
    ) -> Literal["ok", "walked", "backed", "lost"]:
        """Handle a frame where no leg runs through the player's column."""
        view = state.view
        if (
            view.rail_x is None
            and not state.corner_here
            and (view.resume_ahead_px is not None or self.hidden_walks > 0 or self.came_from is not None)
            and self.hidden_walks < HIDDEN_WALK_MAX
        ):
            self.hidden_walks += 1
            runtime.log("白线被树冠挡住，按原方向继续走一步。", detail=True)
            hidden_s = float(walk_step_s)
            if self.corner is not None and self.corner.dy < -CORNER_AT_FEET_DY_PX:
                travel = -self.corner.dy - STEP_AIM_PX - WALK_GLIDE_PX
                hidden_s = max(0.08, min(hidden_s, WALK_DEAD_S + max(0.0, travel) / self.fwd_speed))
            self._walk(runtime, adapter, "forward", hidden_s)
            self.pending_progress_px += self.fwd_speed * max(0.0, hidden_s - WALK_DEAD_S) + WALK_GLIDE_PX
            self.grid_steps += 1
            return "walked"
        if view.rail_x is None and not state.corner_here:
            self.lost_count += 1
            self.lost_back_steps = [
                s for s in self.lost_back_steps if s > self.grid_steps - LINE_LOST_WINDOW_STEPS
            ]
            self.lost_back_steps.append(self.grid_steps)
            if self.lost_count > LINE_LOST_MAX or len(self.lost_back_steps) >= LINE_LOST_WINDOW_MAX:
                return "lost"
            runtime.log("脚下看不到白线，先退回一小步再找。", detail=True)
            self._walk(runtime, adapter, "backward", BACKWARD_TURN_S + 0.12)
            self.pending_progress_px -= self.fwd_speed * 0.12
            self.lateral_facing = None
            self.grid_steps += 1
            return "backed"
        self.lost_count = 0
        return "ok"

    def handle_off_line(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        state: LineFrameState,
        *,
        log_tag: str = "偏离白线后",
    ) -> tuple[bool, float]:
        """Recenter onto the white line when feet drift > `RAIL_OFF_ROAD_PX` aside; returns `(acted, shift_dx)`."""
        ox = float(PLAYER_TILE_CENTER_XY[0])
        view = state.view
        if view.rail_x is not None and abs(view.rail_x - ox) > RAIL_OFF_ROAD_PX and not state.corner_here:
            if self.off_line_recoveries < OFF_ROAD_MAX_RECOVERIES:
                self.off_line_recoveries += 1
                runtime.log(f"角色偏离白线 {view.rail_x - ox:+.0f}px，先横移回到线上。", detail=True)
                final_rail, moved_side = recenter_on_rail(
                    runtime,
                    adapter,
                    self._observe_line,
                    min_offset_px=RAIL_OFF_ROAD_PX,
                    log_tag=log_tag,
                )
                if moved_side is not None:
                    self.lateral_facing = moved_side
                shift = final_rail - view.rail_x if final_rail is not None else 0.0
                self.prev_rail_x = final_rail
                return (True, shift)
            return (False, 0.0)
        self.off_line_recoveries = 0
        return (False, 0.0)

    def _back_onto_end(self, runtime: Runtime, adapter: ForegroundInput, seen: LineRouteView) -> None:
        """Walked past the line's end: `S` back onto its last tile."""
        past: LineRouteView | None = seen
        for _ in range(3):
            if past is None:
                break
            gap = past.gap_behind_px
            if gap is None or gap <= END_ON_TILE_GAP_PX:
                break
            self.back_steps += 1
            dur = max(0.14, min(0.60, BACKWARD_TURN_S + float(gap) / self.fwd_speed))
            self._walk(runtime, adapter, "backward", dur)
            self.pending_progress_px -= float(gap)
            past = settled_line_view(runtime, self._observe_line)
        self.lateral_facing = None
        self.end_confirmed = True
        self.end_dy = None

    def _goes_on_ahead(self, runtime: Runtime, adapter: ForegroundInput) -> tuple[bool, float]:
        """Turned aside at a hidden end: does the line go on up the screen from here? And the sideways steps taken (px).

        One beside the character has to show from its own column as well: something else that reads as a line does not.
        """
        ox = float(PLAYER_TILE_CENTER_XY[0])
        first: float | None = None
        while True:
            view = settled_line_view(runtime, self._observe_line)
            if view is None or view.rail_x is None or view.ahead_px < PEEK_LEG_MIN_PX:
                return False, 0.0
            off = float(view.rail_x) - ox
            if abs(off) > START_RAIL_MAX_PX:
                return False, 0.0
            if first is not None:
                return True, off - first
            if abs(off) <= RAIL_OFF_ROAD_PX:
                return True, 0.0
            first = off
            recenter_on_rail(runtime, adapter, self._observe_line, min_offset_px=0.5 * RAIL_OFF_ROAD_PX)

    def _abort_unconfirmed_jog(
        self,
        runtime: Runtime,
        br_here: LineBranch,
        *,
        east: bool,
        log_msg: str,
    ) -> LineAdvanceOutcome:
        """Protect leg state when frame capture fails after a jog sidestep (`after is None`)."""
        runtime.log(log_msg, detail=True)
        self.failed_jog_sides.add(br_here.side)
        self.failed_jog_dist_px = 0.0
        self.corner_aligns = 0
        if self.corner is not None and self.corner.side == br_here.side:
            self.corner = None
        self.lateral_facing = "east" if east else "west"
        self.prev_rail_x = None
        self.grid_steps += 1
        return LineAdvanceOutcome("jog_reverted", lateral_shift_px=0.0)

    def _advance_corner(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        state: LineFrameState,
        *,
        dead_s: float,
        align_camera: bool,
    ) -> LineAdvanceOutcome:
        ox = float(PLAYER_TILE_CENTER_XY[0])
        view = state.view
        br_here = state.br_here
        assert br_here is not None

        if self.corner_aligns < CORNER_ALIGN_MAX and br_here.dy < -CORNER_ROW_AHEAD_TOL_PX:
            self.corner_aligns += 1
            travel = -br_here.dy - END_BACK_AIM_PX - WALK_GLIDE_PX
            dur = max(0.08, min(0.30, dead_s + max(0.0, travel) / self.fwd_speed))
            self._walk(runtime, adapter, "forward", dur)
            step_prog = self.fwd_speed * max(0.0, dur - dead_s) + WALK_GLIDE_PX
            self.pending_progress_px += step_prog
            self.grid_steps += 1
            return LineAdvanceOutcome("corner_align", step_progress_px=step_prog)

        if self.corner_aligns < CORNER_ALIGN_MAX and br_here.dy > CORNER_ROW_BEHIND_TOL_PX:
            self.corner_aligns += 1
            dur = max(0.14, min(0.45, BACKWARD_TURN_S + (br_here.dy - END_BACK_AIM_PX) / self.fwd_speed))
            self._walk(runtime, adapter, "backward", dur)
            step_prog = -self.fwd_speed * max(0.0, dur - BACKWARD_TURN_S)
            self.pending_progress_px += step_prog
            self.lateral_facing = None
            self.grid_steps += 1
            return LineAdvanceOutcome("corner_align", step_progress_px=step_prog)

        skip_sides = _skip_side_set(self.came_from, self.failed_jog_sides)
        remembered = br_here is self.corner and branch_at_feet(view, skip_sides=skip_sides) is None
        if br_here.jog:
            east = br_here.side == "east"
            jog_diag = (
                f"reach={br_here.reach_px}px dy={br_here.dy:+.0f} "
                f"rows={br_here.band_rows}/{br_here.wide_rows} onward={br_here.onward_rows} "
                f"遮挡={'是' if view.hidden_ahead else '否'} 记忆={'是' if remembered else '否'}"
            )
            runtime.log(
                f"白线在脚下向{'右' if east else '左'}错开一格后继续向前（Z 字弯），"
                f"横移一格接上{'（拐角此刻被挡住，按之前看到的位置）' if remembered else ''}，不转镜头"
                f"（{jog_diag}）。",
                detail=True,
            )
            sign = 1.0 if east else -1.0
            next_leg_dx = (float(view.rail_x) - ox if view.rail_x is not None else 0.0) + sign * float(GRID_STEP_X)
            tap_s = max(0.05, min(0.40, (abs(next_leg_dx) - STAND_LATERAL_GLIDE_PX) / STAND_LATERAL_PX_PER_S))
            hold_binding_timed(adapter, "right" if east else "left", tap_s)
            if runtime.stopped:
                self.prev_rail_x = None
                return LineAdvanceOutcome("jog_reverted", lateral_shift_px=0.0)
            runtime.sleep(0.10)
            if runtime.stopped:
                self.prev_rail_x = None
                return LineAdvanceOutcome("jog_reverted", lateral_shift_px=0.0)
            after = settled_line_view(runtime, self._observe_line)
            if runtime.stopped:
                self.prev_rail_x = None
                return LineAdvanceOutcome("jog_reverted", lateral_shift_px=0.0)
            if after is None:
                # Frame capture failed after sidestepping: never assume the jog succeeded or wipe leg state.
                return self._abort_unconfirmed_jog(
                    runtime,
                    br_here,
                    east=east,
                    log_msg="Z 字弯横移后抓帧失败，无法确认前方白线，保留原路段状态并暂停对该侧继续横移。",
                )
            est_shift = -sign * (STAND_LATERAL_GLIDE_PX + STAND_LATERAL_PX_PER_S * tap_s)
            this_leg = ox + next_leg_dx - sign * float(GRID_STEP_X)
            next_leg = ox + next_leg_dx
            jog_recovered = _has_jog_forward_road(
                after,
                ox=ox,
                this_leg=this_leg,
                next_leg=next_leg,
                est_shift=est_shift,
            )
            # If the initial sidestep made clear lateral progress toward `next_leg` without being blocked,
            # but stopped halfway short (still tracking `this_leg` off-center because of turn-in-place lag
            # or initial rail offset), take one short finishing tap onto `next_leg` before declaring failure.
            if (
                not jog_recovered
                and after.rail_x is not None
                and abs(float(after.rail_x) - ox) > RAIL_OFF_ROAD_PX
            ):
                moved_px = -sign * (float(after.rail_x) - this_leg)
                rem_px = abs(next_leg_dx) - moved_px
                if moved_px >= 45.0 and rem_px > 15.0:
                    tap2_s = max(
                        0.05,
                        min(0.25, (rem_px - 0.5 * STAND_LATERAL_GLIDE_PX) / STAND_LATERAL_PX_PER_S),
                    )
                    hold_binding_timed(adapter, "right" if east else "left", tap2_s)
                    if runtime.stopped:
                        self.prev_rail_x = None
                        return LineAdvanceOutcome("jog_reverted", lateral_shift_px=0.0)
                    runtime.sleep(0.10)
                    if runtime.stopped:
                        self.prev_rail_x = None
                        return LineAdvanceOutcome("jog_reverted", lateral_shift_px=0.0)
                    after = settled_line_view(runtime, self._observe_line)
                    if runtime.stopped:
                        self.prev_rail_x = None
                        return LineAdvanceOutcome("jog_reverted", lateral_shift_px=0.0)
                    if after is None:
                        return self._abort_unconfirmed_jog(
                            runtime,
                            br_here,
                            east=east,
                            log_msg="Z 字弯横移补步后抓帧失败，无法确认前方白线，保留原路段状态并暂停对该侧继续横移。",
                        )
                    tap_s = min(0.55, tap_s + tap2_s)
                    est_shift = -sign * (STAND_LATERAL_GLIDE_PX + STAND_LATERAL_PX_PER_S * tap_s)
                    jog_recovered = _has_jog_forward_road(
                        after,
                        ox=ox,
                        this_leg=this_leg,
                        next_leg=next_leg,
                        est_shift=est_shift,
                    )
            shift = est_shift
            if after.rail_x is not None:
                seen_x = float(after.rail_x)
                if jog_recovered:
                    if after.behind_px < float(GRID_STEP_Y) and after.ahead_px >= 1.5 * float(GRID_STEP_Y):
                        was = next_leg
                    else:
                        was = (
                            next_leg
                            if abs(seen_x - (next_leg + est_shift)) <= abs(seen_x - (this_leg + est_shift))
                            else this_leg
                        )
                    shift = seen_x - was
                elif (
                    abs(seen_x - this_leg) <= 1.5 * float(GRID_STEP_X)
                    and -sign * (seen_x - this_leg) >= -15.0
                ):
                    shift = seen_x - this_leg

            if not jog_recovered:
                # Sidestep did not recover a forward road (`ahead=0`, no `resume_ahead`):
                # fall back to checking/taking the 90° camera turn in the original corner direction
                # instead of letting a misclassified 90° corner end prematurely as `route_end` (#1692).
                k = -1 if br_here.side == "west" else 1
                if not align_camera:
                    self.failed_jog_sides.add(br_here.side)
                    self.failed_jog_dist_px = 0.0
                    return LineAdvanceOutcome("corner_needs_camera", lateral_shift_px=shift)
                runtime.log(
                    f"Z 字弯横移后前方仍无白线（ahead={after.ahead_px:.0f}），"
                    f"改向{'左' if k < 0 else '右'}转镜头 90° 尝试接上拐角路段。",
                    detail=True,
                )
                turn_quarter(
                    runtime,
                    adapter,
                    k,
                    camera_move_fn=self.camera_move_fn,
                    yaw_calibration=self.yaw_calibration,
                )
                if runtime.stopped:
                    return LineAdvanceOutcome("jog_reverted", lateral_shift_px=shift)
                post_turn = settled_line_view(runtime, self._observe_line)
                if (
                    post_turn is not None
                    and view.ahead_px < LEG_GOES_ON_PX
                    and not view.hidden_ahead
                    and branch_at_feet(view, br_here.side) is None
                    and _looks_like_corner_180_overshoot(post_turn, k)
                ):
                    runtime.log(
                        "检测到拐角转向过冲为 180° 调头，自动回转 90° 对齐新路段。",
                        detail=True,
                    )
                    self.yaw_calibration.reset()
                    turn_quarter(
                        runtime,
                        adapter,
                        -k,
                        camera_move_fn=self.camera_move_fn,
                        yaw_calibration=self.yaw_calibration,
                    )
                    post_turn = settled_line_view(runtime, self._observe_line) if not runtime.stopped else None
                expected_came_from = "east" if k > 0 else "west"
                if _has_corner_continuation(post_turn, ox, came_from=expected_came_from):
                    self.reset_leg()
                    self.came_from, self.since_turn_px = expected_came_from, 0.0
                    self.grid_steps += 1
                    return LineAdvanceOutcome("turned_corner", quarter_turns=k, lateral_shift_px=shift)

                # Neither jog nor 90° turn found a continuing road (genuine dead-end):
                # restore the original heading and rail, and guard this side against repeat loops.
                runtime.log(
                    f"向{'左' if k < 0 else '右'}转 90° 后仍未接上前方白线，回正原朝向并按终点探测继续。",
                    detail=True,
                )
                turn_quarter(
                    runtime,
                    adapter,
                    -k,
                    camera_move_fn=self.camera_move_fn,
                    yaw_calibration=self.yaw_calibration,
                )
                reverted_rail: float | None = None
                reverted_facing: str | None = "east" if east else "west"
                if not runtime.stopped:
                    reverted = settled_line_view(runtime, self._observe_line)
                    if reverted is not None and reverted.rail_x is not None:
                        reverted_rail = float(reverted.rail_x)
                        if abs(reverted_rail - ox) > RAIL_OFF_ROAD_PX:
                            recenter_dir = "east" if (reverted_rail - ox) > 0.0 else "west"
                            reverse_turn_s = (
                                BACKWARD_TURN_S
                                if reverted_facing is not None and recenter_dir != reverted_facing
                                else 0.0
                            )
                            final_rail, moved_side = recenter_on_rail(
                                runtime,
                                adapter,
                                self._observe_line,
                                min_offset_px=RAIL_OFF_ROAD_PX,
                                first_turn_s=reverse_turn_s,
                                log_tag="Z 字弯回退后",
                            )
                            if final_rail is not None:
                                reverted_rail = float(final_rail)
                            if moved_side is not None:
                                reverted_facing = moved_side
                        if abs(reverted_rail - this_leg) <= 1.5 * float(GRID_STEP_X):
                            shift = reverted_rail - this_leg
                    elif reverted is not None and reverted.rail_x is None:
                        hold_binding_timed(
                            adapter,
                            "left" if east else "right",
                            min(0.55, tap_s + BACKWARD_TURN_S),
                        )
                        runtime.sleep(0.10)
                        reverted_facing = "west" if east else "east"
                        back_view = settled_line_view(runtime, self._observe_line)
                        if back_view is not None and back_view.rail_x is not None:
                            reverted_rail = float(back_view.rail_x)
                            if abs(reverted_rail - this_leg) <= 1.5 * float(GRID_STEP_X):
                                shift = reverted_rail - this_leg
                        else:
                            shift = 0.0
                self.failed_jog_sides.add(br_here.side)
                self.failed_jog_dist_px = 0.0
                self.corner_aligns = 0
                if self.corner is not None and self.corner.side == br_here.side:
                    self.corner = None
                self.lateral_facing = reverted_facing
                self.prev_rail_x = reverted_rail
                self.grid_steps += 1
                return LineAdvanceOutcome("jog_reverted", lateral_shift_px=shift)

            self.reset_leg()
            self.lateral_facing = "east" if east else "west"
            self.prev_rail_x = None if after.rail_x is None else float(after.rail_x)
            self.came_from, self.since_turn_px = ("west" if east else "east"), 0.0
            self.grid_steps += 1
            return LineAdvanceOutcome("jog", lateral_shift_px=shift)

        k = -1 if br_here.side == "west" else 1
        if not align_camera:
            return LineAdvanceOutcome("corner_needs_camera")
        runtime.log(
            f"白线在脚下向{'左' if k < 0 else '右'}拐{'（拐角此刻被挡住，按之前看到的位置）' if remembered else ''}，"
            "镜头转 90° 让下一段朝前。",
            detail=True,
        )
        turn_quarter(
            runtime,
            adapter,
            k,
            camera_move_fn=self.camera_move_fn,
            yaw_calibration=self.yaw_calibration,
        )
        if (
            not runtime.stopped
            and view.ahead_px < LEG_GOES_ON_PX
            and not view.hidden_ahead
            and branch_at_feet(view, br_here.side) is None
        ):
            post_frame = runtime.capture()
            if post_frame is not None and _looks_like_corner_180_overshoot(self._observe_line(post_frame), k):
                runtime.log(
                    "检测到拐角转向过冲为 180° 调头，自动回转 90° 对齐新路段。",
                    detail=True,
                )
                self.yaw_calibration.reset()
                turn_quarter(
                    runtime,
                    adapter,
                    -k,
                    camera_move_fn=self.camera_move_fn,
                    yaw_calibration=self.yaw_calibration,
                )
        self.reset_leg()
        self.came_from, self.since_turn_px = ("east" if k > 0 else "west"), 0.0
        self.grid_steps += 1
        return LineAdvanceOutcome("turned_corner", quarter_turns=k)

    def advance(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        state: LineFrameState,
        *,
        align_camera: bool = True,
        walk_step_s: float = DEFAULT_WALK_STEP_S,
        max_step_s: float = CRUISE_STEP_S,
        extra_targets: Iterable[float] = (),
        loop_at_end: bool = False,
    ) -> LineAdvanceOutcome:
        """Execute one route-advancing action: corner turn/jog, steered forward walk, end probe, or turnaround."""
        ox = float(PLAYER_TILE_CENTER_XY[0])
        view = state.view
        dead_s = WALK_DEAD_S if state.chain_before >= 1 else WALK_DEAD_FROM_REST_S

        # 1. Corner at feet: align row, then Z-bend jog or 90° camera turn.
        if state.corner_here and state.br_here is not None:
            return self._advance_corner(
                runtime,
                adapter,
                state,
                dead_s=dead_s,
                align_camera=align_camera,
            )

        # 2. Line continues ahead: walk with lateral steering trim onto the line.
        end_left = (
            self.end_dy is not None
            and self.end_dy < -(STEP_AIM_PX + 15.0)
            and view.under_feet
            and not self.end_confirmed
        )
        corner_left = self.corner is not None and self.corner.dy < -CORNER_AT_FEET_DY_PX
        hidden_on = view.resume_ahead_px is not None and view.ahead_px < LEG_GOES_ON_PX
        self.hidden_walks = self.hidden_walks + 1 if hidden_on else 0
        if (
            view.ahead_px >= LEG_GOES_ON_PX
            or end_left
            or corner_left
            or (hidden_on and self.hidden_walks <= HIDDEN_WALK_MAX)
        ):
            targets: list[float] = [float(t) for t in extra_targets]
            targets += [
                b.dy
                for b in view.branches
                if -view.ahead_px - 0.5 * GRID_STEP_Y <= b.dy < -CORNER_AT_FEET_DY_PX
            ]
            if self.end_dy is not None:
                targets.append(self.end_dy)
            if self.corner is not None and self.corner.dy < -CORNER_AT_FEET_DY_PX:
                targets.append(self.corner.dy)
            step_cap_s = max(float(walk_step_s), float(max_step_s))
            if targets:
                tgt = max(targets)
                travel = -tgt - (STEP_AIM_FAR_PX if tgt < -90.0 else STEP_AIM_PX)
                step_dur = max(0.08, min(step_cap_s, dead_s + travel / self.fwd_speed))
            elif view.ahead_px >= 300.0:
                step_dur = step_cap_s
            else:
                step_dur = float(walk_step_s)
            trim_key: str | None = None
            trim_s = 0.0
            if view.rail_x is not None and abs(view.rail_x - ox) > TRIM_DEADBAND_PX:
                rail_dx = view.rail_x - ox
                trim_key = "right" if rail_dx > 0.0 else "left"
                trim_s = min(LATERAL_TRIM_MAX_S, LATERAL_TRIM_GAIN * abs(rail_dx) / LATERAL_STEER_PX_PER_S)
            self.walk_chain = state.chain_before + 1
            if state.chain_before >= 1 and step_dur >= SPEED_SAMPLE_MIN_STEP_S:
                self.speed_probe = (float(step_dur), view)
            walk_forward_with_trim(adapter, step_dur, trim_key, trim_s)
            runtime.sleep(0.05)
            step_prog = self.fwd_speed * max(0.0, step_dur - dead_s) + WALK_GLIDE_PX
            self.pending_progress_px += step_prog
            self.grid_steps += 1
            if view.ahead_px >= LEG_GOES_ON_PX:
                self.consecutive_turnarounds = 0
                if self.walk_chain >= 2:
                    self.corner_aligns = 0
            if align_camera and self.grid_steps % 10 == 0:
                pitch_to_top_down(runtime, adapter, steps=1, dy_step=140, camera_move_fn=self.camera_move_fn)
            return LineAdvanceOutcome("walked", step_progress_px=step_prog)

        # 3. Line ends at feet (or runs on hidden): settle with short probes.
        past_end = (
            view.gap_behind_px is not None
            and view.gap_behind_px > END_ON_TILE_GAP_PX
            and (view.behind_capped or self.blind_probes >= BLIND_PROBE_MAX)
        )
        if view.rail_x is not None and past_end and view.ahead_px < LEG_GOES_ON_PX and self.back_steps < 3:
            self._back_onto_end(runtime, adapter, view)
            self.grid_steps += 1
            return LineAdvanceOutcome("backed_onto_end")

        if not self.end_confirmed and self.blind_probes < BLIND_PROBE_MAX:
            self.blind_probes += 1
            self.grid_steps += 1
            self._walk(runtime, adapter, "forward", END_PROBE_S)
            self.pending_progress_px += self.fwd_speed * max(0.0, END_PROBE_S - dead_s) + WALK_GLIDE_PX
            after = settled_line_view(runtime, self._observe_line)
            if after is None:
                return LineAdvanceOutcome("probed")
            if (
                after.rail_x is not None
                and not after.under_feet
                and after.gap_behind_px is not None
                and after.behind_capped
            ):
                self._back_onto_end(runtime, adapter, after)
                runtime.log("白线在此结束：多走一步脚下已没有线，退回到最后一格。", detail=True)
            elif after.rail_x is None:
                self._walk(runtime, adapter, "backward", BACKWARD_TURN_S + max(0.0, END_PROBE_S - dead_s))
                self.pending_progress_px -= self.fwd_speed * max(0.0, END_PROBE_S - dead_s)
                self.lateral_facing = None
                self.end_confirmed = True
            return LineAdvanceOutcome("probed")

        # 4. Last look from the side when a crown hid the line on this leg and its end never showed.
        if align_camera and self.hidden_on_leg and not self.end_seen_on_leg:
            found, shift = 0, 0.0
            skip_peek = _skip_side_set(self.came_from, self.failed_jog_sides)
            for k in (-1, 1):
                if ("west" if k < 0 else "east") in skip_peek:
                    continue  # The line walked before the last turn or already checked via jog fallback.
                turn_quarter(
                    runtime,
                    adapter,
                    k,
                    camera_move_fn=self.camera_move_fn,
                    yaw_calibration=self.yaw_calibration,
                )
                goes_on, shift = self._goes_on_ahead(runtime, adapter)
                if goes_on:
                    found = k
                    break
                turn_quarter(
                    runtime,
                    adapter,
                    -k,
                    camera_move_fn=self.camera_move_fn,
                    yaw_calibration=self.yaw_calibration,
                )
            self.grid_steps += 1
            self.hidden_on_leg = False
            if found:
                self.reset_leg()
                # As after a corner: the line walked so far lies on this side now, at the feet.
                self.came_from, self.since_turn_px = ("east" if found > 0 else "west"), 0.0
                runtime.log(
                    f"白线被树冠挡住，转镜头后发现向{'左' if found < 0 else '右'}还有路，继续沿线前进。",
                    detail=True,
                )
                return LineAdvanceOutcome("peek_turned", quarter_turns=found, lateral_shift_px=shift)

        # 5. Confirmed dead end: either turn 180° to patrol back-and-forth, or stop at route end.
        if loop_at_end:
            if not align_camera:
                return LineAdvanceOutcome("corner_needs_camera")
            if self.consecutive_turnarounds < MAX_CONSECUTIVE_TURNAROUNDS:
                self.consecutive_turnarounds += 1
                runtime.log("已到达白线终点，旋转 180° 掉头沿白线往回走。", detail=True)
                turn_quarter(
                    runtime,
                    adapter,
                    2,
                    camera_move_fn=self.camera_move_fn,
                    yaw_calibration=self.yaw_calibration,
                )
                self.reset_leg()
                # The line just walked lies ahead now: under a crown it is walked on, not taken for lost.
                self.came_from, self.since_turn_px = "north", 0.0
                self.grid_steps += 1
                return LineAdvanceOutcome("turned_around", quarter_turns=2)

        return LineAdvanceOutcome("route_end")

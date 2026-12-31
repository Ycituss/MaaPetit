from __future__ import annotations

import numpy as np

from obsyc.agent.coastal_ai import PierDetected, analyze_pier_obstacle
from obsyc.agent.coastal_vision import (
    CoastalAdaptiveTracker,
    analyze_coastline,
    coastal_scene_motion,
    extend_ocean_with_surf,
    segment_coastal_scene,
    segment_open_ocean,
)
from obsyc.agent.daily.runtime import Runtime
from obsyc.agent.game_view import horizontal_scale_of
from obsyc.agent.navigation import controller as _nav_ctrl
from obsyc.agent.navigation.controller import ForegroundInput
from obsyc.agent.task_control import task_time

from .steering import _hs_kwargs, _ahead_corridor_water_ratio

_PATROL_OCEAN_MIN_RATIO: float = 0.08


def _hold_keys_timed(
    adapter: ForegroundInput,
    key_names: tuple[str, ...],
    duration_s: float,
) -> None:
    """Hold one or more movement bindings simultaneously for `duration_s`, always releasing cleanly."""
    bindings = [adapter.bindings.get(name) for name in key_names]
    if not bindings:
        return
    pressed = []
    try:
        for b in bindings:
            adapter._down(b)
            pressed.append(b)
        adapter.wait(duration_s, restore=False)
    finally:
        for b in reversed(pressed):
            adapter._up(b)


def _unwind_yaw(runtime: Runtime, yaw_dx: int) -> None:
    """Undo an accumulated horizontal camera yaw in safe <=240px chunks."""
    rem = -int(yaw_dx)
    while rem != 0 and not runtime.stopped:
        step = max(-240, min(240, rem))
        _nav_ctrl.relative_camera(runtime.controller, step, 0)
        rem -= step
        runtime.sleep(0.06)


def _walk_guarded(
    runtime: Runtime,
    adapter: ForegroundInput,
    key_names: tuple[str, ...],
    max_duration_s: float,
    *,
    ocean_side: str | None = None,
    tracker: CoastalAdaptiveTracker,
    stop_on_ocean: bool = False,
    stop_on_front_ocean: bool = False,
    stop_on_shore_lane: bool = False,
    stop_on_patrol_ocean: bool = False,
    stop_on_pier: bool = False,
    desired_offset_px: float = 45.0,
    stop_if_ocean_lost: bool = False,
    min_ocean_ratio: float = 0.06,
    stall_confirm_ticks: int = 4,
    step_s: float = 0.12,
) -> str:
    """Hold movement keys up to `max_duration_s`, aborting early on obstacle stall or ocean boundary.

        Returns `"stopped" | "ocean" | "ocean_lost" | "stalled" | "done"`.
        """
    bindings = [adapter.bindings.get(name) for name in key_names]
    if not bindings:
        return "done"
    max_steps = max(1, int(round(max_duration_s / max(0.05, step_s))))
    prev_f = runtime.capture()
    stall_ticks = 0
    pressed = []
    t0 = task_time.monotonic()
    try:
        for b in bindings:
            adapter._down(b)
            pressed.append(b)
        for step_i in range(max_steps):
            if runtime.stopped:
                return "stopped"
            runtime.sleep(step_s)
            if runtime.stopped:
                return "stopped"
            cur_f = runtime.capture()
            oc = None
            if (
                stop_on_ocean
                or stop_on_front_ocean
                or stop_on_shore_lane
                or stop_on_patrol_ocean
                or stop_on_pier
            ):
                oc, pier_m = segment_coastal_scene(
                    cur_f, tracker=tracker, **_hs_kwargs(horizontal_scale_of(runtime)),
                )
                oh, ow = oc.shape[:2]
                front_corridor = oc[: int(oh * 0.58), int(ow * 0.25) : int(ow * 0.75)]
                if stop_on_pier and pier_m is not None:
                    p_guard = analyze_pier_obstacle(pier_m)
                    if isinstance(p_guard, PierDetected) and (
                        p_guard.near_feet_px >= 2500 or p_guard.blocking_center
                    ):
                        return "stalled"
                if stop_on_front_ocean and _ahead_corridor_water_ratio(oc) >= 0.22:
                    return "ocean"
                steer_oc = None
                if (stop_on_shore_lane and ocean_side in ("left", "right")) or stop_on_patrol_ocean:
                    steer_oc = extend_ocean_with_surf(
                        cur_f, oc, pier_mask=pier_m, **_hs_kwargs(horizontal_scale_of(runtime)),
                    )
                if stop_on_shore_lane and ocean_side in ("left", "right") and steer_oc is not None:
                    coast_g = analyze_coastline(
                        cur_f,
                        ocean_side,
                        desired_offset_px=desired_offset_px,
                        ocean_mask=steer_oc,
                    )
                    on_lane = (
                        coast_g.steer_err_x is not None
                        and (
                            (ocean_side == "left" and coast_g.steer_err_x >= -85.0)
                            or (ocean_side == "right" and coast_g.steer_err_x <= 85.0)
                        )
                    )
                    if coast_g.ocean_ratio >= 0.14 and on_lane:
                        return "ocean"
                if stop_on_patrol_ocean and steer_oc is not None:
                    # Match `analyze_coastline`'s mid patrol band (`y=110..600` at 720p) so
                    # distant top-of-frame horizon ocean (`y=0..110`) never aborts a wide-beach
                    # horizon-return walk before ocean actually enters the patrol band.
                    py0 = int(round(oh * 110.0 / 720.0))
                    py1 = int(round(oh * 600.0 / 720.0))
                    patrol_band = steer_oc[py0:py1, :]
                    if patrol_band.size > 0 and float(np.mean(patrol_band > 0)) >= _PATROL_OCEAN_MIN_RATIO:
                        return "ocean"
                if stop_on_ocean:
                    if ocean_side in ("left", "right"):
                        side_half = oc[:, : ow // 2] if ocean_side == "left" else oc[:, ow // 2 :]
                        if (
                            float(np.mean(side_half > 0)) >= 0.06
                            or float(np.mean(front_corridor > 0)) >= 0.06
                        ):
                            return "ocean"
                    elif float(np.mean(oc > 0)) >= 0.05:
                        return "ocean"
            if stop_if_ocean_lost:
                if oc is None:
                    oc = segment_open_ocean(cur_f, tracker=tracker, **_hs_kwargs(horizontal_scale_of(runtime)))
                if float(np.mean(oc > 0)) < min_ocean_ratio:
                    return "ocean_lost"
            mot = coastal_scene_motion(
                prev_f, cur_f, ocean_side=ocean_side, ocean_mask=oc,
                **_hs_kwargs(horizontal_scale_of(runtime)),
            )
            prev_f = cur_f
            # Ignore the initial ~0.25s character turn-around animation (especially when
            # pressing backward/strafe) so smooth beaches never abort retreats prematurely.
            if step_i >= 2 and mot < 1.25:
                stall_ticks += 1
                if stall_ticks >= stall_confirm_ticks:
                    return "stalled"
            else:
                stall_ticks = 0
            if (task_time.monotonic() - t0) >= max_duration_s:
                break
    finally:
        for b in reversed(pressed):
            adapter._up(b)
    return "done"

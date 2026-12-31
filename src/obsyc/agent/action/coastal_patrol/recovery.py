from __future__ import annotations

import numpy as np

from obsyc.agent.coastal_vision import (
    CoastalAdaptiveTracker,
    analyze_coastline,
    coastal_scene_motion,
    extend_ocean_with_surf,
    segment_coastal_scene,
)
from obsyc.agent.daily.runtime import Runtime
from obsyc.agent.game_keys import Binding
from obsyc.agent.game_view import horizontal_scale_of
from obsyc.agent.navigation import controller as _nav_ctrl
from obsyc.agent.navigation.controller import ForegroundInput
from obsyc.agent.task_control import task_time

from .host import CoastalPatrolHost
from .steering import _hs_kwargs, _INLAND_NUDGE_MIN_OCEAN_RATIO, _pier_return_shoreline_reacquired


def _return_seaward_after_bypass(
    self: CoastalPatrolHost,
    runtime: Runtime,
    adapter: ForegroundInput,
    ocean_side: str,
    *,
    desired_offset_px: float,
    tracker: CoastalAdaptiveTracker,
    max_duration_s: float = 2.8,
) -> None:
    """Glide diagonally back toward the shoreline after clearing a deep concave cove or wide obstacle.

        Uses zero camera rotation (like pier bypass phase 2) so the character smoothly rejoins
        the coastline past the cove's far lip instead of snapping back into the cove wall. If
        ocean temporarily left view after a deep inland bypass, steps pure seaward to re-acquire
        the coast instead of aborting inland. If the seaward diagonal grazes the upper lip and
        stalls, releases seaward and glides pure forward briefly to finish clearing it.
        """
    fwd_b = adapter.bindings.get("forward")
    seaward_key = "left" if ocean_side == "left" else "right"
    seaward_b = adapter.bindings.get(seaward_key)

    held: set[Binding] = set()

    def _set_keys(want: set[Binding]) -> None:
        for b in list(held - want):
            adapter._up(b)
            held.remove(b)
        for b in list(want - held):
            adapter._down(b)
            held.add(b)

    prev_f = runtime.capture()
    stall_ticks = 0
    grazed_lip = False
    t0 = task_time.monotonic()
    try:
        _set_keys({fwd_b, seaward_b})
        while not runtime.stopped:
            runtime.sleep(0.10)
            if runtime.stopped:
                return
            cur_f = runtime.capture()
            oc_c, pr_c = segment_coastal_scene(cur_f, tracker=tracker, **_hs_kwargs(horizontal_scale_of(runtime)))
            steer_oc = extend_ocean_with_surf(
                cur_f, oc_c, pier_mask=pr_c, **_hs_kwargs(horizontal_scale_of(runtime))
            )
            coast_c = analyze_coastline(
                cur_f,
                ocean_side,
                desired_offset_px=desired_offset_px,
                ocean_mask=steer_oc,
            )
            mot = coastal_scene_motion(
                prev_f, cur_f, ocean_side=ocean_side, ocean_mask=oc_c, **_hs_kwargs(horizontal_scale_of(runtime))
            )
            prev_f = cur_f

            if _pier_return_shoreline_reacquired(
                coast_c,
                ocean_side,
                pier_in_side_front=False,
                pier_total_px=int(np.count_nonzero(pr_c)) if pr_c is not None else 0,
                lane_tol_px=85.0,
            ):
                break

            _set_keys({seaward_b} if coast_c.ocean_ratio < 0.05 else {fwd_b, seaward_b})

            elapsed = task_time.monotonic() - t0
            if elapsed >= 0.25 and mot < 1.25:
                stall_ticks += 1
                if stall_ticks >= 3:
                    grazed_lip = True
                    break
            else:
                stall_ticks = 0

            if elapsed >= max_duration_s:
                break
    finally:
        held.clear()
        adapter.release()

    if grazed_lip and not runtime.stopped:
        # Grazed the far lip of the cove while returning seaward -> glide straight past it.
        self._walk_guarded(
            runtime,
            adapter,
            ("forward",),
            0.60,
            ocean_side=ocean_side,
            tracker=tracker,
            stop_on_front_ocean=True,
            stop_if_ocean_lost=True,
            min_ocean_ratio=0.035,
            step_s=0.10,
            stall_confirm_ticks=3,
        )


def _try_inland_edge_nudge(
    self: CoastalPatrolHost,
    runtime: Runtime,
    adapter: ForegroundInput,
    ocean_side: str,
    *,
    desired_offset_px: float = 45.0,
    tracker: CoastalAdaptiveTracker,
    max_stages: int = 3,
    min_ocean_ratio: float = _INLAND_NUDGE_MIN_OCEAN_RATIO,
) -> int:
    """Multi-stage closed-loop inland bypass for minor shore bumps and deep concave coves.

        - Stage 1 (fast path, ~1.7s): brief peel-off + 0.50s inland step + 0.90s forward check.
          Clears minor mid-coast bumps at full speed while immediately aborting (`0`) if an
          inland cliff/boulder dead-end blocks the inland step or ocean leaves view.
        - Stages 2–3 (contour escalation): if inland movement is open but forward still stalls
          against a slanted concave water cove ("尖峰") or wide protruding boulder, escalates
          inland clearance (`+0.65s`, `+0.75s`) and verifies a full unobstructed forward push
          (`1.40s`, `1.70s`) past the apex, followed by a zero-rotation diagonal seaward return
          back onto the shoreline lane.
        - Abort coastline recovery: if escalation fails after moving inland (dead-end AirWall
          or scarce ocean), unwinds any applied inland yaw and steps back seaward so the player
          is never stranded deep inland before `_turn_around` runs.

        Returns the cleared stage number (`1`, `2`, or `3` — truthy) on success, or `0` (falsy)
        if blocked so the caller falls back cleanly to `_turn_around`.
        """
    adapter.release()
    inland_key = "right" if ocean_side == "left" else "left"
    seaward_key = "left" if ocean_side == "left" else "right"
    inland_yaw = 55 if ocean_side == "left" else -55
    min_ocean_ratio = float(min_ocean_ratio)
    applied_yaw = 0
    inland_walked_s = 0.0

    def _abort_and_recover(reason: str) -> int:
        del reason
        if runtime.stopped:
            return 0
        if applied_yaw != 0:
            self._unwind_yaw(runtime, applied_yaw)
        if runtime.stopped:
            return 0
        if inland_walked_s > 0.0:
            ret_dur = min(1.6, max(0.35, inland_walked_s))
            self._walk_guarded(
                runtime,
                adapter,
                (seaward_key,),
                ret_dur,
                ocean_side=ocean_side,
                tracker=tracker,
                stop_on_front_ocean=True,
                stop_on_shore_lane=True,
                desired_offset_px=desired_offset_px,
                step_s=0.10,
                stall_confirm_ticks=3,
            )
        return 0

    # Initial unhook from the collider before testing inland clearance.
    t_init0 = task_time.monotonic()
    res = self._walk_guarded(
        runtime,
        adapter,
        ("backward", inland_key),
        0.30,
        ocean_side=ocean_side,
        tracker=tracker,
        stop_if_ocean_lost=True,
        min_ocean_ratio=min_ocean_ratio,
        step_s=0.10,
        stall_confirm_ticks=3,
    )
    if runtime.stopped:
        return 0
    if res == "ocean_lost":
        inland_walked_s += min(0.30, max(0.15, task_time.monotonic() - t_init0))
        return _abort_and_recover("ocean_lost")
    if res != "done":
        return 0
    inland_walked_s += 0.30

    stage_specs = (
        (0.35, 0.90),
        (0.65, 1.40),
        (0.75, 1.70),
    )[: max(1, int(max_stages))]
    for stage_idx, (inland_dur, fwd_dur) in enumerate(stage_specs):
        if stage_idx > 0:
            t_back0 = task_time.monotonic()
            res_back = self._walk_guarded(
                runtime,
                adapter,
                ("backward", inland_key),
                0.25,
                ocean_side=ocean_side,
                tracker=tracker,
                stop_if_ocean_lost=True,
                min_ocean_ratio=min_ocean_ratio,
                step_s=0.10,
                stall_confirm_ticks=3,
            )
            if res_back == "done":
                inland_walked_s += 0.25
            elif res_back == "ocean_lost":
                inland_walked_s += min(0.25, max(0.10, task_time.monotonic() - t_back0))
            elif res_back == "stalled":
                inland_walked_s += min(0.25, max(0.0, task_time.monotonic() - t_back0))
            if runtime.stopped or res_back == "ocean_lost":
                return _abort_and_recover("ocean_lost")

        t_in0 = task_time.monotonic()
        res_in = self._walk_guarded(
            runtime,
            adapter,
            (inland_key,),
            inland_dur,
            ocean_side=ocean_side,
            tracker=tracker,
            stop_if_ocean_lost=True,
            min_ocean_ratio=min_ocean_ratio,
            step_s=0.10,
            stall_confirm_ticks=3,
        )
        if res_in == "ocean_lost":
            inland_walked_s += min(inland_dur, max(0.35 * inland_dur, task_time.monotonic() - t_in0))
        if runtime.stopped or res_in == "ocean_lost":
            return _abort_and_recover("ocean_lost")
        inland_blocked_deep = False
        if res_in != "done":
            inland_walked_s += min(inland_dur, max(0.0, task_time.monotonic() - t_in0))
            if stage_idx == 0:
                # Blocked on inland side after initial peel-off -> abort fast and step back seaward.
                return _abort_and_recover("stalled")
            # Already moved inland on earlier stage(s) and bumped an inland rock/tree beside
            # the cove apex: test whether the forward gap right here is already open before aborting.
            inland_blocked_deep = True
        else:
            inland_walked_s += inland_dur

        if stage_idx <= 1:
            _nav_ctrl.relative_camera(runtime.controller, inland_yaw, 0)
            applied_yaw += inland_yaw
            runtime.sleep(0.06)
            if runtime.stopped:
                return 0

        res_fwd = self._walk_guarded(
            runtime,
            adapter,
            ("forward",),
            fwd_dur,
            ocean_side=ocean_side,
            tracker=tracker,
            stop_on_front_ocean=True,
            stop_if_ocean_lost=True,
            min_ocean_ratio=min_ocean_ratio,
            step_s=0.10,
            stall_confirm_ticks=3,
        )
        if runtime.stopped or res_fwd == "ocean_lost":
            return _abort_and_recover("ocean_lost")
        if res_fwd == "done":
            # Always restore accumulated inland yaw after clearing the obstacle so normal
            # patrol resumes parallel to the shore instead of drifting diagonally inland.
            if applied_yaw != 0:
                self._unwind_yaw(runtime, applied_yaw)
                applied_yaw = 0
                if runtime.stopped:
                    return 0
            need_seaward_return = stage_idx >= 1
            if not need_seaward_return:
                chk_f = runtime.capture()
                if chk_f.ndim == 3 and chk_f.size > 0:
                    oc_chk, pr_chk = segment_coastal_scene(
                        chk_f, tracker=tracker, **_hs_kwargs(horizontal_scale_of(runtime))
                    )
                    steer_chk = extend_ocean_with_surf(
                        chk_f, oc_chk, pier_mask=pr_chk, **_hs_kwargs(horizontal_scale_of(runtime))
                    )
                    coast_chk = analyze_coastline(
                        chk_f,
                        ocean_side,
                        desired_offset_px=desired_offset_px,
                        ocean_mask=steer_chk,
                    )
                    off_lane_inland = (
                        coast_chk.ocean_ratio < 0.14
                        or coast_chk.steer_err_x is None
                        or (ocean_side == "left" and coast_chk.steer_err_x < -85.0)
                        or (ocean_side == "right" and coast_chk.steer_err_x > 85.0)
                    )
                    if off_lane_inland:
                        need_seaward_return = True
            if need_seaward_return:
                if stage_idx >= 1:
                    self._return_seaward_after_bypass(
                        runtime,
                        adapter,
                        ocean_side,
                        desired_offset_px=desired_offset_px,
                        tracker=tracker,
                    )
                else:
                    self._return_seaward_after_bypass(
                        runtime,
                        adapter,
                        ocean_side,
                        desired_offset_px=desired_offset_px,
                        tracker=tracker,
                        max_duration_s=1.2,
                    )
                if runtime.stopped:
                    return 0
            return stage_idx + 1
        if inland_blocked_deep:
            return _abort_and_recover("stalled")

    return _abort_and_recover("stalled")


def _try_inland_edge_nudge_v0117(
    self: CoastalPatrolHost,
    runtime: Runtime,
    adapter: ForegroundInput,
    ocean_side: str,
    *,
    tracker: CoastalAdaptiveTracker,
) -> bool:
    """v0.1.17 原版单步内陆轻绕：后退半步 → 内陆横移 → 轻转 55px → 沿新线前走 0.85s，任一步丢海/受阻即退回掉头。"""
    adapter.release()
    inland_key = "right" if ocean_side == "left" else "left"
    inland_yaw = 55 if ocean_side == "left" else -55

    res = self._walk_guarded(
        runtime,
        adapter,
        ("backward", inland_key),
        0.30,
        ocean_side=ocean_side,
        tracker=tracker,
        stop_if_ocean_lost=True,
    )
    if runtime.stopped or res != "done":
        return False

    res = self._walk_guarded(
        runtime,
        adapter,
        (inland_key,),
        0.35,
        ocean_side=ocean_side,
        tracker=tracker,
        stop_if_ocean_lost=True,
    )
    if runtime.stopped or res != "done":
        return False

    _nav_ctrl.relative_camera(runtime.controller, inland_yaw, 0)
    runtime.sleep(0.06)
    if runtime.stopped:
        return False

    res = self._walk_guarded(
        runtime,
        adapter,
        ("forward",),
        0.85,
        ocean_side=ocean_side,
        tracker=tracker,
        stop_if_ocean_lost=True,
    )
    return (not runtime.stopped) and res == "done"

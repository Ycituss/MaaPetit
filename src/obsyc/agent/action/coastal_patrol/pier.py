from __future__ import annotations

import math

import numpy as np

from obsyc.agent.coastal_ai import PierDetected, analyze_pier_obstacle
from obsyc.agent.coastal_pier_pose import (
    CoastalPierLocalizer,
    PierPose,
    PierVoAnchor,
    get_coastal_pier_localizer,
    is_pose_on_pier_deck,
    pier_world_delta_to_keys,
    pier_yaw_align_dx,
    plan_pier_bypass_waypoints,
)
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
from obsyc.agent.img_types import Frame
from obsyc.agent.navigation import controller as _nav_ctrl
from obsyc.agent.navigation.controller import ForegroundInput
from obsyc.agent.task_control import task_time

from .host import CoastalPatrolHost
from .steering import (
    _hs_kwargs,
    _tracker_px_per_deg_kwargs,
    _is_pier_in_side_front,
    _pier_return_shoreline_reacquired,
)


def _bypass_pier_with_pose(
    self: CoastalPatrolHost,
    runtime: Runtime,
    adapter: ForegroundInput,
    ocean_side: str,
    init_pose: PierPose,
    pier_loc: CoastalPierLocalizer,
    *,
    desired_offset_px: float,
    tracker: CoastalAdaptiveTracker,
    init_vo_anchor: PierVoAnchor | None = None,
) -> str:
    """Closed-loop 3-DOF Bird's-Eye SIFT waypoint bypass around a recognized wooden pier.

        Navigates fixed pier-world waypoints `(WP1 -> WP2 -> WP3)` projected into camera-relative
        WASD controls via `pier_world_delta_to_keys`, immune to white umbrella occlusion and
        screen bounding-box jumps. Uses hybrid Atlas + same-lighting live BEV visual odometry
        when supported by `pier_loc` so night/overcast/sunset mid-pier corridors stay locked
        without needing static keyframes for every meter and lighting. Once the player passes
        behind the ramp onto the final return leg (`WP3`) and the pier scrolls off the bottom
        of the screen, smoothly holds diagonal `forward + seaward` until the normal shoreline
        lane is re-acquired.

        Returns `"ok" | "blocked" | "lost" | "stopped"`.
        """
    fwd_b = adapter.bindings.get("forward")
    inland_key = "right" if ocean_side == "left" else "left"
    seaward_key = "left" if ocean_side == "left" else "right"
    inland_b = adapter.bindings.get(inland_key)
    seaward_b = adapter.bindings.get(seaward_key)

    wps = plan_pier_bypass_waypoints(ocean_side, init_pose)
    wp_idx = 0
    last_pose = init_pose
    vo_anchor = init_vo_anchor
    vo_hits = 0
    cum_yaw_align_dx = 0
    vo_frozen_ticks = 0
    stall_anchor_xy = (init_pose.x, init_pose.y)
    reached_inland_corridor = (not is_pose_on_pier_deck(init_pose)) and init_pose.x <= -28.0
    pose_miss_ticks = 0
    stall_ticks = 0
    last_mot = 0.0
    reacquired = False
    blocked = False
    lost_early = False
    held_set: set[Binding] = set()
    last_valid_keys: set[Binding] = set()
    prev_f = runtime.capture()
    t_start = task_time.monotonic()
    last_pose_at = t_start
    player_feet_y = 420.0

    def _set_keys(want: set[Binding]) -> None:
        for b in list(held_set - want):
            adapter._up(b)
            held_set.remove(b)
        for b in list(want - held_set):
            adapter._down(b)
            held_set.add(b)

    runtime.log(
        f"码头 3-DOF 位姿锁定（x={init_pose.x:+.0f}, y={init_pose.y:+.0f}, "
            f"朝向={init_pose.yaw_deg:+.0f}°, 内点={init_pose.inliers}），按固定航点闭环绕行。",
        detail=True,
    )

    try:
        # Square skewed camera yaw gently toward shore-parallel (`0°` / `180°`) using the
        # measured 3-DOF pier yaw so `W + seaward` return is never fighting an inland tilt.
        yaw_scale_kw = _tracker_px_per_deg_kwargs(tracker)
        init_eff_yaw = init_pose.yaw_deg
        if init_pose.inliers >= 12:
            init_align_dx = pier_yaw_align_dx(ocean_side, init_pose.yaw_deg, **yaw_scale_kw)
            if init_align_dx != 0:
                _nav_ctrl.relative_camera(runtime.controller, init_align_dx, 0)
                init_eff_yaw += init_align_dx / float(yaw_scale_kw.get("px_per_deg", 8.0))
                # On heavily skewed entries (>= ~30° off shore-parallel, e.g. right after a
                # curved-coast turnaround), take one brief extra pre-align step before walking
                # so WASD starts with a near-square camera instead of crab-walking into the pier.
                if abs(init_align_dx) >= 160 and not runtime.stopped:
                    runtime.sleep(0.06)
                    if not runtime.stopped:
                        second_dx = pier_yaw_align_dx(ocean_side, init_eff_yaw, **yaw_scale_kw)
                        if second_dx != 0:
                            _nav_ctrl.relative_camera(runtime.controller, second_dx, 0)
                            init_eff_yaw += second_dx / float(yaw_scale_kw.get("px_per_deg", 8.0))

        # Start moving immediately on tick 0 using the already-locked initial pose.
        init_keys = pier_world_delta_to_keys(
            wps[0][0] - init_pose.x,
            wps[0][1] - init_pose.y,
            init_eff_yaw,
            keep_forward=not is_pose_on_pier_deck(init_pose),
        )
        init_want = {adapter.bindings.get(k) for k in init_keys}
        if init_want:
            _set_keys(init_want)
            last_valid_keys = set(init_want)

        while not runtime.stopped:
            runtime.sleep(0.09)
            if runtime.stopped:
                return "stopped"
            now_t = task_time.monotonic()
            if (now_t - t_start) >= 11.0:
                break

            cur_f = runtime.capture()
            oc_c, pr_c = segment_coastal_scene(
                cur_f, tracker=tracker, **_hs_kwargs(horizontal_scale_of(runtime)),
            )
            p_st = analyze_pier_obstacle(pr_c)
            # Use surf-extended ocean for shoreline-lane reacquisition once the pier has
            # scrolled off screen so wide daytime surf foam never delays return exit.
            coast_oc = (
                extend_ocean_with_surf(
                    cur_f, oc_c, pier_mask=pr_c, **_hs_kwargs(horizontal_scale_of(runtime)),
                )
                if p_st.total_px < 3500
                else oc_c
            )
            coast_c = analyze_coastline(
                cur_f,
                ocean_side,
                desired_offset_px=desired_offset_px,
                ocean_mask=coast_oc,
            )
            mot = coastal_scene_motion(
                prev_f, cur_f, ocean_side=ocean_side, ocean_mask=oc_c,
                **_hs_kwargs(horizontal_scale_of(runtime)),
            )
            last_mot = mot
            prev_f = cur_f

            pier_in_side_front = _is_pier_in_side_front(p_st, player_feet_y=player_feet_y)
            shore_reacquired = _pier_return_shoreline_reacquired(
                coast_c,
                ocean_side,
                pier_in_side_front=pier_in_side_front,
                pier_total_px=p_st.total_px,
            )

            if p_st.total_px < 3500:
                # Pier has scrolled off screen: never run open-loop live_vo on blank sand or
                # static HUD overlays (e.g. left-side area-building cards) which would freeze
                # the pose and keep marching inland instead of returning seaward.
                vo_anchor = None
                vo_frozen_ticks = 0

            pose, vo_anchor = pier_loc.estimate_pose_tracked(
                cur_f,
                ocean_mask=oc_c,
                hint_xy=(last_pose.x, last_pose.y),
                ocean_side=ocean_side,
                vo_anchor=vo_anchor,
                **_hs_kwargs(horizontal_scale_of(runtime)),
            )
            if pose is not None and pose.keyframe == "live_vo":
                vo_step_px = math.hypot(pose.x - last_pose.x, pose.y - last_pose.y)
                vo_step_yaw = abs(
                    ((pose.yaw_deg - last_pose.yaw_deg + 180.0) % 360.0) - 180.0
                )
                if p_st.total_px < 3500:
                    pose = None
                    vo_anchor = None
                    vo_frozen_ticks = 0
                elif mot >= 2.5 and vo_step_px < 3.0 and vo_step_yaw < 1.0:
                    vo_frozen_ticks += 1
                    if vo_frozen_ticks >= 3:
                        pose = None
                        vo_anchor = None
                        vo_frozen_ticks = 0
                else:
                    vo_frozen_ticks = 0
            elif pose is not None:
                vo_frozen_ticks = 0
            pose_moved = False
            if pose is not None:
                if pose.keyframe == "live_vo":
                    vo_hits += 1
                if math.hypot(pose.x - stall_anchor_xy[0], pose.y - stall_anchor_xy[1]) >= 14.0:
                    pose_moved = True
                    stall_anchor_xy = (pose.x, pose.y)
                last_pose = pose
                last_pose_at = now_t
                pose_miss_ticks = 0
                if (not is_pose_on_pier_deck(pose)) and pose.x <= -28.0:
                    reached_inland_corridor = True
                eff_yaw = pose.yaw_deg
                if pose.inliers >= 14 and abs(cum_yaw_align_dx) < 380:
                    align_dx = pier_yaw_align_dx(ocean_side, pose.yaw_deg, **yaw_scale_kw)
                    if align_dx != 0:
                        rem = max(0, 380 - abs(cum_yaw_align_dx))
                        clamped = int(max(-rem, min(rem, align_dx)))
                        if clamped != 0:
                            _nav_ctrl.relative_camera(runtime.controller, clamped, 0)
                            cum_yaw_align_dx += clamped
                            eff_yaw += clamped / float(yaw_scale_kw.get("px_per_deg", 8.0))
                # Advance through reached waypoints (or waypoints already cleared inland along travel axis).
                # Never skip an inland-corridor waypoint (`tx <= -30`) while still seaward of `x = -28`,
                # otherwise approaching near `x = -17` would snap straight `W` into the ramp bevel.
                while wp_idx < len(wps) - 1:
                    tx, ty = wps[wp_idx]
                    dist = math.hypot(tx - pose.x, ty - pose.y)
                    inland_clear = (tx > -30.0) or (pose.x <= -28.0)
                    past_entire_ramp = (not is_pose_on_pier_deck(pose)) and (
                        (ocean_side == "right" and pose.y >= 135.0)
                        or (ocean_side == "left" and pose.y <= -135.0)
                    )
                    cleared_axis = (
                        pose.x <= -28.0
                        and not is_pose_on_pier_deck(pose)
                        and (
                            (ocean_side == "right" and pose.y >= ty - 12.0)
                            or (ocean_side == "left" and pose.y <= ty + 12.0)
                        )
                    )
                    if (dist <= 55.0 and inland_clear) or cleared_axis or past_entire_ramp:
                        wp_idx += 1
                    else:
                        break
                # Once we have rounded into the inland sand corridor AND crossed past the ramp
                # center (`y >= 20` / `<= -20`), if the pier mask is already visibly behind feet
                # (`total_px >= 3500` and `not pier_in_side_front`), switch straight to the
                # diagonal return leg instead of holding extra straight `W`.
                past_ramp_mid = (
                    (ocean_side == "right" and pose.y >= 20.0)
                    or (ocean_side == "left" and pose.y <= -20.0)
                )
                if (
                    reached_inland_corridor
                    and past_ramp_mid
                    and p_st.total_px >= 3500
                    and (not pier_in_side_front)
                    and wp_idx < len(wps) - 1
                ):
                    wp_idx = len(wps) - 1

                on_return_leg = wp_idx == len(wps) - 1
                well_past_ramp = (
                    (ocean_side == "left" and pose.y <= -135.0)
                    or (ocean_side == "right" and pose.y >= 145.0)
                )
                pier_visibly_behind_pose = (
                    isinstance(p_st, PierDetected)
                    and (not pier_in_side_front)
                    and p_st.pier_top_y >= player_feet_y
                )
                return_side_blocked = (
                    pier_in_side_front
                    and (not pier_visibly_behind_pose)
                    and (
                        (isinstance(p_st, PierDetected) and p_st.blocking_center)
                        or not well_past_ramp
                    )
                )
                if on_return_leg and not is_pose_on_pier_deck(pose):
                    if shore_reacquired or (
                        (not return_side_blocked)
                        and _pier_return_shoreline_reacquired(
                            coast_c,
                            ocean_side,
                            pier_in_side_front=False,
                            pier_total_px=p_st.total_px,
                        )
                    ):
                        reacquired = True
                        break
                    passed_return_wp = (
                        (ocean_side == "left" and pose.y <= wps[-1][1] + 55.0)
                        or (ocean_side == "right" and pose.y >= wps[-1][1] - 55.0)
                    )
                    if (
                        (
                            math.hypot(wps[-1][0] - pose.x, wps[-1][1] - pose.y) <= 65.0
                            or (passed_return_wp and pose.x >= 165.0)
                        )
                        and coast_c.ocean_ratio >= 0.08
                        and (coast_c.ocean_ratio >= 0.10 or coast_c.has_ahead_coast)
                        and not return_side_blocked
                    ):
                        reacquired = True
                        break

                tx, ty = wps[wp_idx]
                if on_return_leg and not is_pose_on_pier_deck(pose):
                    # Final return leg only advances forward/seaward toward the shoreline —
                    # never pull backwards or back inland to orbit `WP3` if already past it.
                    tx = max(tx, pose.x)
                    if ocean_side == "left" and pose.y <= ty + 40.0:
                        ty = pose.y - 180.0
                    elif ocean_side == "right" and pose.y >= ty - 40.0:
                        ty = pose.y + 180.0
                key_names = pier_world_delta_to_keys(
                    tx - pose.x,
                    ty - pose.y,
                    eff_yaw,
                    keep_forward=not is_pose_on_pier_deck(pose),
                )
                want = {adapter.bindings.get(k) for k in key_names}
                # On the final return leg, never cut seaward while the ramp is still in side-front,
                # but ignore offshore dock extensions once well past the ramp (`well_past_ramp`).
                if on_return_leg and return_side_blocked:
                    want = {fwd_b}
                if want:
                    _set_keys(want)
                    last_valid_keys = set(want)
            else:
                pose_miss_ticks += 1
                pier_visibly_behind = (
                    isinstance(p_st, PierDetected)
                    and (not pier_in_side_front)
                    and p_st.pier_top_y >= player_feet_y
                )
                passed_ramp = pier_visibly_behind or (
                    reached_inland_corridor
                    and (
                        (not pier_in_side_front)
                        or (
                            (ocean_side == "right" and last_pose.y >= 20.0)
                            or (ocean_side == "left" and last_pose.y <= -20.0)
                        )
                    )
                )
                if passed_ramp and wp_idx < len(wps) - 1:
                    wp_idx = len(wps) - 1
                on_return_leg = wp_idx == len(wps) - 1
                if on_return_leg:
                    well_past_ramp = (
                        (ocean_side == "left" and last_pose.y <= -135.0)
                        or (ocean_side == "right" and last_pose.y >= 145.0)
                    )
                    return_side_blocked = (
                        pier_in_side_front
                        and (not pier_visibly_behind)
                        and (
                            (isinstance(p_st, PierDetected) and p_st.blocking_center)
                            or not well_past_ramp
                        )
                    )
                    if shore_reacquired or (
                        (not return_side_blocked)
                        and _pier_return_shoreline_reacquired(
                            coast_c,
                            ocean_side,
                            pier_in_side_front=False,
                            pier_total_px=p_st.total_px,
                        )
                    ):
                        reacquired = True
                        break
                    # Pier naturally scrolled off screen after clearing ramp -> hold diagonal return!
                    _set_keys({fwd_b} if return_side_blocked else {fwd_b, seaward_b})
                else:
                    # Bound blind dead-reckoning by real wall-clock time (`<= 0.65s`) so high
                    # stutter/low FPS never turns 5 miss ticks into 2+ seconds of blind marching.
                    # Never coast pure sideways inland (`inland_b` without `fwd_b`) blindly:
                    # hand off immediately to live 2D `pier_mask` fallback instead.
                    lost_elapsed = max(0.0, now_t - last_pose_at)
                    pure_inland_coast = (
                        inland_b is not None
                        and inland_b in last_valid_keys
                        and fwd_b not in last_valid_keys
                    )
                    if pure_inland_coast:
                        can_coast = pose_miss_ticks <= 1 and lost_elapsed <= 0.25 and bool(last_valid_keys)
                    else:
                        can_coast = pose_miss_ticks <= 5 and lost_elapsed <= 0.65 and bool(last_valid_keys)
                    if can_coast:
                        _set_keys(last_valid_keys)
                    else:
                        lost_early = True
                        break

            if (not pose_moved) and mot < 1.3 and (now_t - t_start) >= 0.30:
                stall_ticks += 1
            else:
                stall_ticks = 0
            if stall_ticks >= 6:
                blocked = True
                break
    finally:
        held_set.clear()
        adapter.release()

    if runtime.stopped:
        return "stopped"
    if lost_early:
        vo_note = f", vo={vo_hits}" if vo_hits > 0 else ""
        runtime.log(
            f"码头 3-DOF 位姿中途丢失（最后位姿=({last_pose.x:+.0f},{last_pose.y:+.0f}), "
                f"朝向={last_pose.yaw_deg:+.0f}°, wp={wp_idx}/{len(wps)}{vo_note}, 耗时={task_time.monotonic() - t_start:.2f}s）。",
            detail=True,
        )
        return "lost"
    if blocked:
        runtime.log(
            f"码头 3-DOF 绕行受阻退出（pos=({last_pose.x:+.0f},{last_pose.y:+.0f}), "
                f"朝向={last_pose.yaw_deg:+.0f}°, wp={wp_idx}/{len(wps)}, mot={last_mot:.1f}, "
                f"耗时={task_time.monotonic() - t_start:.2f}s）。",
            detail=True,
        )
        return "blocked"
    if reacquired:
        return "ok"
    final_f = runtime.capture()
    final_oc, final_pr = segment_coastal_scene(
        final_f, tracker=tracker, **_hs_kwargs(horizontal_scale_of(runtime)),
    )
    final_p = analyze_pier_obstacle(final_pr)
    final_coast_oc = (
        extend_ocean_with_surf(
            final_f, final_oc, pier_mask=final_pr, **_hs_kwargs(horizontal_scale_of(runtime)),
        )
        if final_p.total_px < 3500
        else final_oc
    )
    final_coast = analyze_coastline(
        final_f,
        ocean_side,
        desired_offset_px=desired_offset_px,
        ocean_mask=final_coast_oc,
    )
    ok_timeout = wp_idx == len(wps) - 1 and final_coast.ocean_ratio >= 0.10
    if not ok_timeout:
        runtime.log(
            f"码头 3-DOF 绕行超时退出（pos=({last_pose.x:+.0f},{last_pose.y:+.0f}), "
                f"朝向={last_pose.yaw_deg:+.0f}°, wp={wp_idx}/{len(wps)}, "
                f"oc={final_coast.ocean_ratio:.2f}, pier={final_p.total_px}, 耗时={task_time.monotonic() - t_start:.2f}s）。",
            detail=True,
        )
    return "ok" if ok_timeout else "blocked"


def _bypass_pier_obstacle(
    self: CoastalPatrolHost,
    runtime: Runtime,
    adapter: ForegroundInput,
    ocean_side: str,
    *,
    desired_offset_px: float,
    tracker: CoastalAdaptiveTracker,
    near_feet_px: int = 0,
    init_frame: Frame,
    init_ocean: Frame,
) -> bool:
    """Proactively glide around a wooden coastal pier (3-DOF SIFT pose first, mask servo fallback).

        1. First probes `CoastalPierLocalizer` for metric 3-DOF pose `(x, y, yaw_deg)` in the
           unified wooden-pier frame and tracks fixed sand-corridor waypoints around both sides
           of the pier (including umbrella-occluded approaches and on-deck ramp exits).
        2. If the pier is not recognized in the atlas (e.g. unknown island pier or extreme dark),
           falls back seamlessly to closed-loop `pier_mask` diagonal glide (`forward + inland` ->
           `forward` -> `forward + seaward`).

        Returns True when the pier is cleared and the shoreline is re-acquired; returns False
        if physically blocked so the caller falls back to `_turn_around`.
        """
    adapter.release()
    fwd_b = adapter.bindings.get("forward")
    inland_key = "right" if ocean_side == "left" else "left"
    seaward_key = "left" if ocean_side == "left" else "right"
    inland_b = adapter.bindings.get(inland_key)
    seaward_b = adapter.bindings.get(seaward_key)

    # Prefer metric 3-DOF Bird's-Eye SIFT pier pose bypass when available and locked.
    self._last_pier_bypass_mode = "blocked"
    pose_lost_midway = False
    pier_loc = get_coastal_pier_localizer()

    def _probe_pier_pose(frame: Frame, ocean_mask: Frame) -> tuple[PierPose | None, PierVoAnchor | None]:
        if pier_loc is None:
            return (None, None)
        pose, anchor = pier_loc.estimate_pose_tracked(
            frame,
            ocean_mask=ocean_mask,
            ocean_side=ocean_side,
            min_inliers=12,
            **_hs_kwargs(horizontal_scale_of(runtime)),
        )
        if pose is not None and pose.inliers < 12:
            return (None, None)
        return (pose, anchor)

    if pier_loc is not None and not runtime.stopped:
        init_pose, init_vo_anchor = _probe_pier_pose(init_frame, init_ocean)
        if init_pose is not None:
            pose_outcome = self._bypass_pier_with_pose(
                runtime,
                adapter,
                ocean_side,
                init_pose,
                pier_loc,
                desired_offset_px=desired_offset_px,
                tracker=tracker,
                init_vo_anchor=init_vo_anchor,
            )
            if pose_outcome == "ok":
                self._last_pier_bypass_mode = "3dof"
                return True
            if pose_outcome in ("blocked", "stopped"):
                self._last_pier_bypass_mode = "blocked"
                return False
            pose_lost_midway = True
            runtime.log("码头 3-DOF 位姿中途丢失，平滑切回分割轮廓绕行兜底。", detail=True)
            # Refresh live feet-on-pier state after 3-DOF motion so Step 0 never backs up on stale data.
            fresh_f = runtime.capture()
            if fresh_f.size > 0:
                _, fresh_pr = segment_coastal_scene(
                    fresh_f, tracker=tracker, **_hs_kwargs(horizontal_scale_of(runtime)),
                )
                fresh_p = analyze_pier_obstacle(fresh_pr)
                near_feet_px = fresh_p.near_feet_px if isinstance(fresh_p, PierDetected) else 0

    player_x = 640.0
    player_feet_y = 420.0
    clear_margin_x = 75.0
    hug_min_x = 50.0

    def _inland_clearance(p_st: PierDetected) -> float:
        if ocean_side == "left":
            return player_x - p_st.pier_right_x
        return p_st.pier_left_x - player_x

    # 0. If already standing ON TOP of the raised pier deck (`near_feet_px >= 12000`),
    #    you cannot step sideways off the pier drop-off onto the beach — back straight down
    #    the entrance ramp first until feet leave the pier mask, then detour inland.
    #    If merely grazing the lower edge on sand (`2500..11999`), step back-inland briefly.
    if near_feet_px >= 12000:
        back_b = adapter.bindings.get("backward")
        prev_b = runtime.capture()
        t_b0 = task_time.monotonic()
        back_stalls = 0
        adapter._down(back_b)
        try:
            while not runtime.stopped and (task_time.monotonic() - t_b0) < 1.4:
                runtime.sleep(0.14)
                if runtime.stopped:
                    break
                cur_b = runtime.capture()
                oc_b, pr_b = segment_coastal_scene(
                    cur_b, tracker=tracker, **_hs_kwargs(horizontal_scale_of(runtime)),
                )
                p_b = analyze_pier_obstacle(pr_b)
                if not isinstance(p_b, PierDetected) or p_b.near_feet_px < 4000:
                    break
                if coastal_scene_motion(
                    prev_b, cur_b, ocean_side=ocean_side, ocean_mask=oc_b,
                    **_hs_kwargs(horizontal_scale_of(runtime)),
                ) < 1.1:
                    back_stalls += 1
                    if back_stalls >= 3:
                        break
                else:
                    back_stalls = 0
                prev_b = cur_b
        finally:
            adapter._up(back_b)
        if runtime.stopped:
            return False
    elif near_feet_px >= 2500:
        self._hold_keys_timed(adapter, ("backward", inland_key), 0.30)
        if runtime.stopped:
            return False

    held_set: set[Binding] = set()

    def _set_keys(want: set[Binding]) -> None:
        for b in list(held_set - want):
            adapter._up(b)
            held_set.remove(b)
        for b in list(want - held_set):
            adapter._down(b)
            held_set.add(b)

    # 1. Continuous pier-watching glide: clear ramp tip and walk right past the pier.
    stalled = False
    seen_pier_beside = pose_lost_midway
    cleared_pier = False
    forward_s = 0.0
    inland_moved_s = 1.0 if pose_lost_midway else 0.0
    prev_f = runtime.capture()
    stall_ticks = 0
    t_last = task_time.monotonic()
    t_start = t_last
    # If frame 0 triggered slightly far away (e.g. 38k-48k px at sunset/night on ocean_side="right")
    # and missed the cold entry threshold, re-probe 3-DOF periodically throughout Phase 1 as the
    # player approaches the high-feature ramp corridor so we lock on, square the skewed camera,
    # and finish with deterministic waypoint guidance.
    reprobe_attempts = 0
    next_reprobe_at = t_start + 0.35

    try:
        while not runtime.stopped:
            cur_f = runtime.capture()
            now_t = task_time.monotonic()
            dt = max(0.0, now_t - t_last)
            t_last = now_t
            if fwd_b in held_set:
                forward_s += dt

            oc_c, pr_c = segment_coastal_scene(
                cur_f, tracker=tracker, **_hs_kwargs(horizontal_scale_of(runtime)),
            )
            p_st = analyze_pier_obstacle(pr_c)
            mot = coastal_scene_motion(
                prev_f, cur_f, ocean_side=ocean_side, ocean_mask=oc_c,
                **_hs_kwargs(horizontal_scale_of(runtime)),
            )
            prev_f = cur_f
            if inland_b in held_set and mot >= 1.3:
                # Diagonal (`forward + inland`) moves ~0.7x sideways per second compared to pure strafe.
                inland_moved_s += dt * (0.7 if fwd_b in held_set else 1.0)

            has_pier = isinstance(p_st, PierDetected)
            if isinstance(p_st, PierDetected) and p_st.pier_bottom_y >= 310.0:
                seen_pier_beside = True

            # Done passing pier once its trailing edge visibly slips behind player's feet,
            # OR it scrolled off the bottom after passing beside us, OR fallback forward time met.
            trailing_passed = (
                isinstance(p_st, PierDetected)
                and p_st.pier_top_y >= player_feet_y + 20.0
                and forward_s >= 0.45
            )
            exited_after_pass = (
                not has_pier
                and ((seen_pier_beside and forward_s >= 0.65) or forward_s >= 1.75)
            )
            if trailing_passed or exited_after_pass:
                cleared_pier = True
                break

            if (
                (not pose_lost_midway)
                and pier_loc is not None
                and reprobe_attempts < 12
                and isinstance(p_st, PierDetected)
                and (p_st.ahead_px >= 16000 or p_st.total_px >= 25000)
                and now_t >= next_reprobe_at
                and (now_t - t_start) <= 6.50
            ):
                reprobe_attempts += 1
                next_reprobe_at = now_t + 0.50
                re_pose, re_vo_anchor = _probe_pier_pose(cur_f, oc_c)
                if re_pose is not None:
                    _set_keys(set())
                    pose_outcome = self._bypass_pier_with_pose(
                        runtime,
                        adapter,
                        ocean_side,
                        re_pose,
                        pier_loc,
                        desired_offset_px=desired_offset_px,
                        tracker=tracker,
                        init_vo_anchor=re_vo_anchor,
                    )
                    if pose_outcome == "ok":
                        self._last_pier_bypass_mode = "3dof"
                        return True
                    if pose_outcome in ("blocked", "stopped"):
                        self._last_pier_bypass_mode = "blocked"
                        return False
                    pose_lost_midway = True
                    seen_pier_beside = True
                    inland_moved_s = max(inland_moved_s, 1.0)
                    stall_ticks = 0
                    runtime.log("码头 3-DOF 位姿中途丢失，平滑切回分割轮廓绕行兜底。", detail=True)
                    t_last = task_time.monotonic()
                    t_start = t_last
                    prev_f = runtime.capture()
                    continue

            # Stop early before marching deep into an inland village/forest behind a wide pier.
            # Only trigger while still actively moving inland (never once we already cleared the
            # ramp tip and switched to pure forward), and allow ~6.0s of effective lateral travel
            # while the pier is still visible beside us so wide upgraded ramps finish rounding cleanly.
            inland_abort_s = 6.0 if has_pier else 3.0
            if (
                inland_b in held_set
                and inland_moved_s >= inland_abort_s
                and float(np.mean(oc_c > 0)) < 0.04
            ):
                runtime.log(
                    f"码头 2D 绕行内陆偏移达上限退出（inland={inland_moved_s:.2f}s, "
                        f"pier={p_st.total_px}, 耗时={now_t - t_start:.2f}s）。",
                    detail=True,
                )
                stalled = True
                break

            clr: float | None = None
            if not isinstance(p_st, PierDetected):
                # Pier temporarily out of side view while passing -> walk straight forward.
                want = {fwd_b}
            else:
                clr = _inland_clearance(p_st)
                if clr < hug_min_x or (clr < clear_margin_x and inland_b in held_set):
                    # Glide diagonally (`forward + inland`) by default, dropping `forward` into
                    # pure inland sidestep only when a close wide ramp extends far beyond the 45-deg
                    # diagonal clearance cone (or diagonal motion just stalled against the ramp wall).
                    wide_wall_ahead = clr <= -220.0 and p_st.pier_bottom_y >= 240.0
                    stalled_against_pier = stall_ticks >= 2 and clr < hug_min_x
                    want = {inland_b} if (wide_wall_ahead or stalled_against_pier) else {fwd_b, inland_b}
                else:
                    # Horizontally clear of the ramp tip -> walk straight past the pier!
                    want = {fwd_b}

            _set_keys(want)

            if mot < 1.3 and (now_t - t_start) >= 0.25:
                stall_ticks += 1
            else:
                stall_ticks = 0
            if stall_ticks >= 6:
                runtime.log(
                    f"码头 2D 绕行卡阻退出（mot={mot:.1f}, pier={p_st.total_px}, "
                        f"clr={clr}, 耗时={now_t - t_start:.2f}s）。",
                    detail=True,
                )
                stalled = True
                break
            if (now_t - t_start) >= 9.5:
                runtime.log(
                    f"码头 2D 绕行超时退出（inland={inland_moved_s:.2f}s, fwd={forward_s:.2f}s, "
                        f"pier={p_st.total_px}, clr={clr}, 耗时={now_t - t_start:.2f}s）。",
                    detail=True,
                )
                break
            runtime.sleep(0.10)

        if runtime.stopped or stalled or not cleared_pier:
            held_set.clear()
            adapter.release()
            if (not runtime.stopped) and inland_moved_s >= 0.45:
                # Retrace diagonally (`backward + seaward`) back onto the approach sand rather than
                # stepping pure sideways from the ramp tip (which walks straight up onto the pier deck),
                # and abort immediately if feet approach the pier mask.
                self._walk_guarded(
                    runtime,
                    adapter,
                    ("backward", seaward_key),
                    min(2.2, inland_moved_s),
                    ocean_side=ocean_side,
                    tracker=tracker,
                    stop_on_front_ocean=True,
                    stop_on_shore_lane=True,
                    stop_on_pier=True,
                    desired_offset_px=desired_offset_px,
                    step_s=0.10,
                    stall_confirm_ticks=3,
                )
            return False

        # 2. Smooth diagonal return (`forward + seaward`) back onto the normal shoreline lane
        #    right past the pier, guarding against ever clipping the pier or walking into water.
        reacquired = False
        ret_stall = 0
        ret_budget_s = max(3.0, min(4.5, inland_moved_s + 1.2))
        t_ret = task_time.monotonic()
        while not runtime.stopped:
            cur_f = runtime.capture()
            now_t = task_time.monotonic()
            oc_c, pr_c = segment_coastal_scene(
                cur_f, tracker=tracker, **_hs_kwargs(horizontal_scale_of(runtime)),
            )
            p_st = analyze_pier_obstacle(pr_c)
            coast_oc = (
                extend_ocean_with_surf(
                    cur_f, oc_c, pier_mask=pr_c, **_hs_kwargs(horizontal_scale_of(runtime)),
                )
                if p_st.total_px < 3500
                else oc_c
            )
            coast_c = analyze_coastline(
                cur_f,
                ocean_side,
                desired_offset_px=desired_offset_px,
                ocean_mask=coast_oc,
            )
            mot = coastal_scene_motion(
                prev_f, cur_f, ocean_side=ocean_side, ocean_mask=oc_c,
                **_hs_kwargs(horizontal_scale_of(runtime)),
            )
            prev_f = cur_f

            pier_in_side_front = _is_pier_in_side_front(p_st, player_feet_y=player_feet_y)
            shore_reacquired = _pier_return_shoreline_reacquired(
                coast_c,
                ocean_side,
                pier_in_side_front=pier_in_side_front,
                pier_total_px=p_st.total_px,
            )
            if shore_reacquired:
                reacquired = True
                break

            # Wait until the pier completely clears the player's side-front zone before cutting
            # seaward; once clear, ALWAYS return diagonally (`forward + seaward`) and never drop
            # `forward` into pure sideways strafe when ocean is still small (which drives straight
            # back into the trailing pier corner/railing).
            if pier_in_side_front:
                _set_keys({fwd_b})
            else:
                _set_keys({fwd_b, seaward_b})

            if mot < 1.3 and (now_t - t_ret) >= 0.25:
                ret_stall += 1
            else:
                ret_stall = 0
            if ret_stall >= 6 or (now_t - t_ret) >= ret_budget_s:
                break
            runtime.sleep(0.10)
    finally:
        held_set.clear()
        adapter.release()

    if runtime.stopped:
        return False

    final_f = runtime.capture()
    final_oc, _ = segment_coastal_scene(
        final_f, tracker=tracker, **_hs_kwargs(horizontal_scale_of(runtime)),
    )
    final_coast = analyze_coastline(
        final_f,
        ocean_side,
        desired_offset_px=desired_offset_px,
        ocean_mask=final_oc,
    )
    ok = reacquired or final_coast.ocean_ratio >= 0.10
    if ok:
        self._last_pier_bypass_mode = "3dof_lost_fallback" if pose_lost_midway else "2d_fallback"
    return ok

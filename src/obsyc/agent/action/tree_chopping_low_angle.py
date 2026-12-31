"""Low-angle backward-walk auto tree-chopping pipeline for 《星布谷地》(Petit Planet).

Uses a fixed low-angle chase camera (calibrated cross-device via `PitchController` to normalized
`pitch_u = 0.55`, or kept at the player's manual pitch when `pitch_u == 0`) while walking backwards
(`S` = toward screen bottom):
  - Tree canopies sit overhead, leaving the ground corridor completely unobstructed.
  - Inference-time under-feet ROI masking restricts white-line decoding strictly to the pure ground
    band below the character cutout (`y in [582, 720]` at 1280x720).
  - Side chop tiles (`原始沙土路`) enter from the bottom edge, reach the feet row (`y in [530, 574]`,
    target `550`), and recede upward (`y < 530`) as the player walks backwards (`S`).
  - At 90-deg corners visible right below the feet, rotates camera CCW (`-90 deg`) for a right-going
    branch or CW (`+90 deg`) for a left-going branch so the new leg aligns with Screen-DOWN (`S`).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any

import numpy as np

from obsyc.agent.action.assist.pickup_prompt import PickupDetector
from obsyc.agent.client_events import report_tree_count
from obsyc.agent.coastal_samples import CoastalSampleCollector
from obsyc.agent.daily.runtime import Runtime
from obsyc.agent.fishing_vision import dismiss_fishing_blocking_popup
from obsyc.agent.navigation.controller import ForegroundInput, relative_camera
from obsyc.agent.navigation.models import NavigationError
from obsyc.agent.navigation.pitch_control import PitchController
from obsyc.agent.network_recovery import (
    NetworkFatal,
    NetworkRecovered,
    NetworkReconnectGuard,
    NetworkStopped,
)
from obsyc.agent.shared.dialogue import DialogueDetector
from obsyc.agent.stamina.vision import FoodVision
from obsyc.agent.tree_chopping.low_angle import (
    CHOP_APPROACH_Y_MAX,
    CHOP_READY_Y_MAX,
    CHOP_READY_Y_MIN,
    CHOP_TARGET_Y,
    LOWANGLE_FEET_X,
    BranchSide,
    LowAngleChopTile,
    LowAngleRouteView,
    ViewGenSegmenterProtocol,
    backward_camera_turn_sign,
    observe_low_angle_route,
)
from obsyc.agent.tree_chopping.viewgen_ai import get_chop_viewgen_segmenter
from obsyc.agent.tree_chopping.vision import TreeChoppingVision, ensure_axe_equipped

from . import tree_chopping as tc
from .tree_chopping import TreeChoppingResult
from .tree_chopping_controls import (
    ensure_stamina as _ensure_stamina,
    ensure_walk_mode as _ensure_walk_mode,
    hold_binding_timed as _hold_binding_timed,
)

# Default cross-device normalized pitch `u in [0.0, 1.0]` (`0.0` = max top-down, `1.0` = max look-up).
# Calibrated via `PitchController` (`930 / 1680.8 = 0.553`, rounded to `0.55`): horizon sits at ~26%,
# canopies stay clear of the corridor, and same-row side chop tiles project directly to `cy~550`
# across different mouse DPIs, resolutions, Windows pointer speeds, mouse acceleration, and Y-invert.
# Passing `0` keeps the player's current manual camera pitch.
DEFAULT_LOWANGLE_PITCH_U: float = 0.55
_LEGACY_REFERENCE_FULL_SPAN_DY: float = 1680.0

_TOP_DOWN_STOP_STEPS: int = 8
_TOP_DOWN_STOP_DY: int = 200
_PITCH_UP_CHUNK_DY: int = 240

# Backward-walk & alignment tuning (1280x720 normalized coordinates):
# Under calibrated mid-low perspective (`pitch_up_dy=800`), keep proportional yaw gain under-damped
# (`3.5 dx/deg`) with a ±5.5 deg screen deadband so yaw trim converges cleanly without oscillation.
# Lateral deadband (`±56 px`) is intentionally wider than one minimum standing `A`/`D` tap (~55 px
# at run speed) so recentering never ping-pongs `A <-> D` across the white line.
_RAIL_LATERAL_TOL_PX: float = 56.0
_OFF_ROAD_RECENTER_PX: float = 68.0
_YAW_TRIM_MAX_OFF_CENTER_PX: float = 60.0
_YAW_ALIGN_TOL_DEG: float = 5.5
_YAW_PX_PER_DEG: float = 3.5
_YAW_TRIM_MAX_DX: int = 90
_YAW_TRIM_MIN_DX: int = 12
_MAX_CONSECUTIVE_YAW_TRIMS: int = 2
_MAX_CONSECUTIVE_RECENTERS: int = 1
_QUARTER_TURN_TOTAL_DX: int = 1360  # ~90 deg camera yaw in 6 chunks
_QUARTER_TURN_STEPS: int = 6

# Row alignment, on-tile side-step ("进站踩砖"), and anti-re-chop visual memory parameters:
# Must step squarely onto the sand tile center (`off_px >= 95 px`, ~0.40-0.48s) rather than stopping
# on the road edge (`~55 px`); otherwise thin trunks (e.g. bamboo) sit farther away than a thick
# diagonal tree on the previous row and the axe auto-snap locks onto the diagonal tree.
_CHOP_ROW_TOL_Y: float = 12.0
_SIDE_STEP_ON_TILE_MIN_PX: float = 95.0
_SIDE_STEP_OVERSHOOT_PX: float = 245.0
_SIDE_STEP_TURN_S: float = 0.09
_SIDE_STEP_PX_PER_S: float = 440.0
_SIDE_STEP_MIN_S: float = 0.34
_SIDE_STEP_MAX_S: float = 0.48
_RETURN_RAIL_TOL_PX: float = 52.0
_MEM_STATIONARY_DY_PX: float = 52.0
_MEM_UPWARD_MAX_PX: float = 135.0
_MEM_DOWNWARD_TOL_PX: float = 24.0
_MEM_LATERAL_TOL_PX: float = 145.0
_MEM_SAME_ROW_ABSORB_DY_PX: float = 44.0
_MEM_FORGET_Y: float = 420.0
_STEP_BACKWARD_PROGRESS_PX: float = 62.0  # Approximate upward pixel shift per `walk_step_s` of `S`
_MAX_CONSECUTIVE_LOST_FRAMES: int = 4
_PICKUP_POST_CHOP_WAIT_S: float = 0.25
_CORNER_AHEAD_Y: float = 635.0  # A corner seen lower than this is still a step or more away.
_BACK_FROM_DROP_STEPS: int = 4  # After fetching a drop from past a corner: up to this many steps back...
_BACK_FROM_DROP_STEP_S: float = 0.20  # ...of this length (the first one mostly turns the character round).


@dataclass
class _BackwardChopMemory:
    side: BranchSide
    pred_dx: float
    pred_cy: float


def parse_low_angle_pitch_u(raw: object) -> float:
    """Parse normalized pitch `u in [0.0, 1.0]` (`0.0` = keep manual pitch).

    Also accepts legacy raw `pitch_up_dy` values (`> 100`, converted via `/ 1680.0`) or percentage
    shorthand (`1 < val <= 100`, converted via `/ 100.0`) so existing local configs keep working.
    """
    if raw is None or raw == "":
        return DEFAULT_LOWANGLE_PITCH_U
    try:
        val = float(str(raw).strip())
    except (TypeError, ValueError):
        return DEFAULT_LOWANGLE_PITCH_U
    if not math.isfinite(val) or val <= 0.0:
        return 0.0
    if val <= 1.0:
        return max(0.05, min(0.95, val))
    if val <= 100.0:
        return max(0.05, min(0.95, val / 100.0))
    return max(0.05, min(0.95, val / _LEGACY_REFERENCE_FULL_SPAN_DY))


def _fallback_open_loop_pitch_lock(
    runtime: Runtime,
    adapter: ForegroundInput,
    pitch_u: float,
) -> None:
    """Fallback open-loop pitch lift used only if visual `PitchController` calibration fails."""
    if pitch_u <= 0.0 or runtime.stopped:
        return
    adapter.check()
    for _ in range(_TOP_DOWN_STOP_STEPS):
        if runtime.stopped:
            return
        relative_camera(runtime.controller, 0, _TOP_DOWN_STOP_DY, humanize=False)
        runtime.sleep(0.03)
    runtime.sleep(0.08)

    rem = max(0, int(round(float(pitch_u) * _LEGACY_REFERENCE_FULL_SPAN_DY)))
    while rem > 0 and not runtime.stopped:
        chunk = min(_PITCH_UP_CHUNK_DY, rem)
        relative_camera(runtime.controller, 0, -chunk, humanize=False)
        rem -= chunk
        runtime.sleep(0.045)
    runtime.sleep(0.14)


def lock_low_angle_pitch(
    runtime: Runtime,
    adapter: ForegroundInput,
    *,
    pitch_u: float = DEFAULT_LOWANGLE_PITCH_U,
    pitch_controller: PitchController | None = None,
) -> PitchController | None:
    """Lock low-angle camera pitch using the shared cross-device `PitchController` (`u in [0, 1]`).

    Passing `pitch_u <= 0` leaves the player's current camera pitch unchanged for manual testing.
    Returns the calibrated `PitchController` instance so reconnect recovery can re-anchor without
    re-running the full dual-limit sweep.
    """
    if pitch_u <= 0.0 or runtime.stopped:
        return pitch_controller
    adapter.check()
    ctrl = (
        pitch_controller
        if pitch_controller is not None
        else PitchController.from_runtime(runtime, adapter)
    )
    res = ctrl.set_pitch(pitch_u, reanchor=True)
    if res.succeeded and ctrl.calibration is not None:
        cal = ctrl.calibration
        runtime.log(
            f"已通过跨设备俯仰控制器锁定低俯角（u={res.achieved_u:.2f} / 目标 {pitch_u:.2f}，"
            f"step_dy={cal.step_dy}，全行程 {cal.full_steps:.1f} 步）。"
        )
        return ctrl
    if not runtime.stopped:
        runtime.log(
            f"跨设备俯仰标定未收敛（{res.reason}），回退按比例开环抬头（u={pitch_u:.2f}）。",
            detail=True,
        )
        _fallback_open_loop_pitch_lock(runtime, adapter, pitch_u)
    return ctrl


def _rotate_camera_dx(runtime: Runtime, adapter: ForegroundInput, total_dx: int, *, steps: int = 1) -> None:
    if total_dx == 0 or runtime.stopped:
        return
    adapter.check()
    n = max(1, int(steps))
    rem = int(total_dx)
    for idx in range(n):
        if runtime.stopped:
            return
        chunk = int(round(rem / float(n - idx)))
        if chunk != 0:
            relative_camera(runtime.controller, chunk, 0, humanize=False)
            rem -= chunk
        runtime.sleep(0.06)
    runtime.sleep(0.14)


def _trim_backward_yaw(
    runtime: Runtime,
    adapter: ForegroundInput,
    view: LowAngleRouteView,
    *,
    gain_scale: float = 1.0,
) -> int:
    """Trim camera yaw so the under-feet backward white line runs vertically down the screen.

    Returns the signed `dx` sent (`0` if already within tolerance).
    """
    if view.rail_x is None or abs(view.rail_angle_deg) <= _YAW_ALIGN_TOL_DEG:
        return 0
    # Under low-angle perspective, standing off-center induces a fake slant on a straight white line.
    # Only trim camera yaw once the player's feet are centered on the road column.
    if abs(float(view.rail_x) - LOWANGLE_FEET_X) > _YAW_TRIM_MAX_OFF_CENTER_PX:
        return 0
    # `rail_angle_deg > 0` means bottom drifts screen-right -> rotate CCW (`dx < 0`).
    dx = int(round(-view.rail_angle_deg * _YAW_PX_PER_DEG * max(0.25, float(gain_scale))))
    dx = max(-_YAW_TRIM_MAX_DX, min(_YAW_TRIM_MAX_DX, dx))
    if abs(dx) < _YAW_TRIM_MIN_DX:
        return 0
    _rotate_camera_dx(runtime, adapter, dx, steps=1)
    return dx


def _recenter_on_rail(
    runtime: Runtime,
    adapter: ForegroundInput,
    view: LowAngleRouteView,
    *,
    tol_px: float = _RAIL_LATERAL_TOL_PX,
    blocked_sign: int = 0,
) -> int:
    """Nudge laterally (`A`/`D`) only when clearly off `rail_x`; returns signed direction (`-1`/`0`/`+1`).

    Passing `blocked_sign` suppresses an immediate opposite-direction reversal after a recent nudge,
    preventing `A <-> D` oscillation when one standing tap spans ~50-60 px.
    """
    if view.rail_x is None:
        return 0
    err_x = float(view.rail_x) - LOWANGLE_FEET_X
    if abs(err_x) <= float(tol_px):
        return 0
    move_sign = 1 if err_x > 0.0 else -1
    if blocked_sign != 0 and move_sign == blocked_sign:
        return 0
    # White line sits to screen-right (`err_x > 0`) -> step right (`right`); screen-left -> step left (`left`).
    key = "right" if move_sign > 0 else "left"
    # From backward-facing (`S`) stance, the first ~0.08s of `A`/`D` turns in place (0 px travel).
    # Keep tap floor >= 0.14s so one nudge reliably steps ~55 px into the ±56 px deadband instead of turning in place.
    dur = max(0.14, min(0.26, _SIDE_STEP_TURN_S + abs(err_x) / 560.0))
    _hold_binding_timed(adapter, key, dur)
    runtime.sleep(0.08)
    return move_sign


def _track_chop_memories(
    memories: list[_BackwardChopMemory],
    tiles: tuple[LowAngleChopTile, ...] | list[LowAngleChopTile],
    *,
    stepped_back: bool,
    expected_shift_px: float = _STEP_BACKWARD_PROGRESS_PX,
) -> list[LowAngleChopTile]:
    """Visually re-anchor chopped-tile memories onto live detections and return only never-chopped tiles.

    Walking backwards (`S`) moves ground tiles UPWARD on screen (`cy` decreases). Re-anchoring each
    memory to the live detected tile eliminates perspective dead-reckoning drift and prevents
    re-chopping the same tree after stepping back onto the road.
    """
    absorbed: set[int] = set()
    matched_shifts: list[float] = []
    unmatched: list[_BackwardChopMemory] = []
    kept: list[_BackwardChopMemory] = []

    for mem in memories:
        best_idx: int | None = None
        best_cost = math.inf
        target_cy = mem.pred_cy - float(expected_shift_px) if stepped_back else mem.pred_cy
        for idx, tile in enumerate(tiles):
            if idx in absorbed or tile.side != mem.side:
                continue
            if abs(tile.dx - mem.pred_dx) > _MEM_LATERAL_TOL_PX:
                continue
            cy = tile.center_xy[1]
            if stepped_back:
                if not (mem.pred_cy - _MEM_UPWARD_MAX_PX <= cy <= mem.pred_cy + _MEM_DOWNWARD_TOL_PX):
                    continue
            else:
                if abs(cy - mem.pred_cy) > _MEM_STATIONARY_DY_PX:
                    continue
            cost = abs(cy - target_cy) + 0.35 * abs(tile.dx - mem.pred_dx)
            if cost < best_cost:
                best_idx, best_cost = idx, cost

        if best_idx is not None:
            t = tiles[best_idx]
            if stepped_back:
                matched_shifts.append(mem.pred_cy - t.center_xy[1])
            mem.pred_dx = t.dx
            mem.pred_cy = t.center_xy[1]
            absorbed.add(best_idx)
            if mem.pred_cy >= _MEM_FORGET_Y:
                kept.append(mem)
        else:
            unmatched.append(mem)

    fallback_shift = float(np.median(matched_shifts)) if matched_shifts else float(expected_shift_px)
    fallback_shift = max(24.0, min(115.0, fallback_shift))
    for mem in unmatched:
        if stepped_back:
            mem.pred_cy -= fallback_shift
        if mem.pred_cy >= _MEM_FORGET_Y:
            kept.append(mem)

    # 1-to-many row absorption: if a fallen bamboo/flower splits one chopped sand tile into two
    # side-by-side fragments at the same `cy`, absorb every fragment on that side/row so it can
    # never trigger a second chop on the same tree (distinct tree rows are >= 75 px apart in y).
    for idx, tile in enumerate(tiles):
        if idx in absorbed:
            continue
        cy = tile.center_xy[1]
        if any(m.side == tile.side and abs(cy - m.pred_cy) <= _MEM_SAME_ROW_ABSORB_DY_PX for m in kept):
            absorbed.add(idx)

    memories[:] = kept
    return [t for idx, t in enumerate(tiles) if idx not in absorbed]


def _pick_ready_and_approach_tile(
    fresh_tiles: list[LowAngleChopTile],
) -> tuple[LowAngleChopTile | None, LowAngleChopTile | None]:
    """Return `(ready_tile_on_feet_row, nearest_approaching_tile)` from never-chopped tiles."""
    ready: LowAngleChopTile | None = None
    approach: LowAngleChopTile | None = None
    for tile in fresh_tiles:
        cy = tile.center_xy[1]
        if CHOP_READY_Y_MIN <= cy <= CHOP_READY_Y_MAX:
            if ready is None or abs(tile.dy) < abs(ready.dy):
                ready = tile
        elif CHOP_READY_Y_MAX < cy <= CHOP_APPROACH_Y_MAX:
            if approach is None or cy < approach.center_xy[1]:
                approach = tile
    return (ready, approach)


def _anchor_post_chop_memory(
    memories: list[_BackwardChopMemory],
    post_view: LowAngleRouteView | None,
    chopped_tile: LowAngleChopTile,
) -> None:
    """Anchor the just-chopped tile onto its live post-return screen position (or fallback target row)."""
    live_tile: LowAngleChopTile | None = None
    if post_view is not None:
        cands = [
            t
            for t in post_view.tiles
            if t.side == chopped_tile.side and abs(t.center_xy[1] - CHOP_TARGET_Y) <= 85.0
        ]
        if cands:
            live_tile = min(cands, key=lambda t: abs(t.center_xy[1] - CHOP_TARGET_Y))

    if live_tile is not None:
        dcy = live_tile.center_xy[1] - chopped_tile.center_xy[1]
        for mem in memories:
            mem.pred_cy += dcy
        memories.append(_BackwardChopMemory(chopped_tile.side, live_tile.dx, live_tile.center_xy[1]))
    else:
        memories.append(_BackwardChopMemory(chopped_tile.side, chopped_tile.dx, CHOP_TARGET_Y))


def _return_to_rail(
    runtime: Runtime,
    adapter: ForegroundInput,
    seg: ViewGenSegmenterProtocol,
    step_back: str | None,
) -> LowAngleRouteView | None:
    """Step back from a side chop spot onto the white line using closed-loop `rail_x` checks.

    `step_back`: the key toward the line while it is not under the feet; `None` (after fetching a drop, which can lie
    anywhere around): toward where the line still shows.
    """

    def _look() -> LowAngleRouteView | None:
        runtime.sleep(0.10)
        frame = runtime.capture()
        return observe_low_angle_route(frame, segmenter=seg) if frame is not None else None

    view = _look()
    if step_back is None:
        # No line below the feet: the drop lay past a corner or past the line's end, so the line is behind, up the screen.
        for _ in range(_BACK_FROM_DROP_STEPS):
            if runtime.stopped or view is None or view.at_corner or view.line_below_feet:
                break
            _hold_binding_timed(adapter, "forward", _BACK_FROM_DROP_STEP_S)
            view = _look()
        if view is None or view.at_corner or view.line_x is None:
            return view  # A corner is turned from here.
        step_back = "right" if view.line_x > LOWANGLE_FEET_X else "left"

    if view is None or view.rail_x is None:
        _hold_binding_timed(adapter, step_back, 0.38)
        view = _look()
        if view is None or view.rail_x is None:
            return view

    first_right: bool | None = None
    for _ in range(3):
        if runtime.stopped or view is None or view.rail_x is None:
            break
        err_x = float(view.rail_x) - LOWANGLE_FEET_X
        if abs(err_x) <= _RETURN_RAIL_TOL_PX:
            break
        go_right = err_x > 0.0
        if first_right is not None and go_right != first_right:
            break  # Crossed the road center: stop instead of oscillating.
        turn_s = _SIDE_STEP_TURN_S if first_right is None else 0.0
        first_right = go_right
        key = "right" if go_right else "left"
        dur = turn_s + max(0.06, min(0.36, abs(err_x) / 310.0))
        _hold_binding_timed(adapter, key, dur)
        view = _look()
    return view


def _turn_at_corner(
    runtime: Runtime, adapter: ForegroundInput, seg: ViewGenSegmenterProtocol, view: LowAngleRouteView, side: BranchSide
) -> None:
    """Turn the camera by a quarter: the leg that goes on to `side` then runs down the screen."""
    turn_sign = backward_camera_turn_sign(side)
    side_zh = "右侧" if side == "right" else "左侧"
    dir_zh = "逆时针" if turn_sign < 0 else "顺时针"
    runtime.log(
        f"脚下检测到向{side_zh}拐弯（branch_px={view.branch_px}, y={view.branch_y}），"
        f"倒走视角{dir_zh}旋转 90° 对齐新路段。"
    )
    if view.branch_y is not None and view.branch_y > _CORNER_AHEAD_Y:
        _hold_binding_timed(adapter, "backward", 0.16)
        runtime.sleep(0.08)
    _rotate_camera_dx(
        runtime,
        adapter,
        turn_sign * _QUARTER_TURN_TOTAL_DX,
        steps=_QUARTER_TURN_STEPS,
    )
    f_post = runtime.capture()
    if f_post is not None:
        v_post = observe_low_angle_route(f_post, segmenter=seg)
        if v_post is not None:
            _trim_backward_yaw(runtime, adapter, v_post)
            _recenter_on_rail(runtime, adapter, v_post)


def _hold_chop_exact_wallclock(
    runtime: Runtime,
    adapter: ForegroundInput,
    vision: TreeChoppingVision,
    food_vision: FoodVision,
    *,
    hold_s: float,
    face_key: str,
    auto_eat: bool,
    dialogue_detector: DialogueDetector | None,
) -> tuple[str, int]:
    """Hold `primary_action` for exact wall-clock `hold_s` so no extra 5th swing fires after the tree falls."""
    food_added = 0
    remaining = max(1.0, float(hold_s))
    recoveries = 0

    while remaining > 0.03 and not runtime.stopped:
        adapter.check()
        t_start = time.perf_counter()
        low_stamina = False
        with adapter.pressed("primary_action"):
            while not runtime.stopped:
                rem_now = remaining - (time.perf_counter() - t_start)
                if rem_now <= 0.02:
                    break
                chunk = min(tc.CHOP_HOLD_POLL_S, rem_now)
                adapter.wait(chunk, restore=False)
                # Only run lightweight stamina check if enough hold remains; never let capture stretch hold_s.
                if remaining - (time.perf_counter() - t_start) > 0.22:
                    frame = runtime.capture()
                    if tc._has_low_stamina_signal(runtime, food_vision, frame):
                        low_stamina = True
                        break
        held_wall = time.perf_counter() - t_start
        if not low_stamina:
            break
        recoveries += 1
        ok_eat, eaten_now, after_eat = _ensure_stamina(
            runtime,
            adapter,
            vision,
            food_vision,
            runtime.capture(),
            attempts=recoveries - 1,
            auto_eat=auto_eat,
            force_eat=True,
            dialogue_detector=dialogue_detector,
        )
        food_added += eaten_now
        if not ok_eat:
            return ("stamina_exhausted", food_added)
        if after_eat is not None and vision.axe_action_ready and not vision.is_axe_equipped(after_eat, runtime=runtime):
            if not ensure_axe_equipped(runtime, adapter, vision, frame=after_eat):
                return ("axe_lost", food_added)
        _hold_binding_timed(adapter, face_key, 0.08)
        runtime.sleep(0.14)
        remaining = min(float(hold_s), max(0.0, remaining - held_wall) + tc.SWING_S)

    return ("stopped" if runtime.stopped else "ok", food_added)


def _execute_side_chop(
    runtime: Runtime,
    adapter: ForegroundInput,
    vision: TreeChoppingVision,
    food_vision: FoodVision,
    pickup_detector: PickupDetector | None,
    seg: ViewGenSegmenterProtocol,
    tile: LowAngleChopTile,
    *,
    chop_hold_s: float,
    pickup_hold_s: float | None,
    auto_eat: bool,
    dialogue_detector: DialogueDetector | None,
) -> tuple[str, int, LowAngleRouteView | None]:
    """Align row -> step onto chop tile -> hold axe exact duration -> hold `F` pickup -> return to road."""
    step_out = "left" if tile.side == "left" else "right"
    step_back = "right" if tile.side == "left" else "left"
    cur_tile = tile

    # 1. Closed-loop row alignment onto `CHOP_TARGET_Y` (`y = 598`) before stepping sideways.
    #    Keep tap floor above standing/turn dead-time (`>= 0.13s`) so the step actually moves the feet.
    for _ in range(2):
        if runtime.stopped or abs(cur_tile.dy) <= _CHOP_ROW_TOL_Y:
            break
        if cur_tile.dy > 0.0:
            v_key = "backward"
            v_dur = max(0.13, min(0.22, 0.10 + abs(cur_tile.dy) / 260.0))
        else:
            v_key = "forward"
            v_dur = max(0.13, min(0.22, 0.10 + abs(cur_tile.dy) / 260.0))
        _hold_binding_timed(adapter, v_key, v_dur)
        runtime.sleep(0.10)
        f_chk = runtime.capture()
        if f_chk is None:
            break
        v_chk = observe_low_angle_route(f_chk, segmenter=seg)
        if v_chk is None:
            break
        cands = [t for t in v_chk.tiles if t.side == tile.side and abs(t.center_xy[1] - CHOP_TARGET_Y) <= 75.0]
        if not cands:
            break
        cur_tile = min(cands, key=lambda t: abs(t.center_xy[1] - CHOP_TARGET_Y))

    # 2. Step sideways ("进站") onto the chop tile against the trunk, verifying off-road displacement.
    step_dur = max(
        _SIDE_STEP_MIN_S,
        min(_SIDE_STEP_MAX_S, _SIDE_STEP_TURN_S + abs(cur_tile.dx) / _SIDE_STEP_PX_PER_S),
    )
    _hold_binding_timed(adapter, step_out, step_dur)
    runtime.sleep(0.12)
    overshot_gap = False
    f_step = runtime.capture()
    if f_step is not None and not runtime.stopped:
        v_step = observe_low_angle_route(f_step, segmenter=seg)
        if v_step is None or v_step.rail_x is None:
            # Stepped straight past an empty gap / behind a trunk off-road (rail vanished): abort chop.
            overshot_gap = True
        else:
            off_px = (
                (float(v_step.rail_x) - LOWANGLE_FEET_X)
                if tile.side == "left"
                else (LOWANGLE_FEET_X - float(v_step.rail_x))
            )
            if off_px > _SIDE_STEP_OVERSHOOT_PX:
                overshot_gap = True
            elif off_px < _SIDE_STEP_ON_TILE_MIN_PX:
                _hold_binding_timed(adapter, step_out, 0.16)
                runtime.sleep(0.10)

    if overshot_gap:
        runtime.log("横移进站未遇到树干阻挡（已偏离白线视野），跳过空挥并立即回正白线。", detail=True)
        post_view = _return_to_rail(runtime, adapter, seg, step_back) if not runtime.stopped else None
        return ("no_tree", 0, post_view)

    # 3. Hold primary action for exact wall-clock `chop_hold_s` (default 3.5s = 4 swings, no 5th swing).
    hold_total = max(1.0, float(chop_hold_s) if chop_hold_s > 0.0 else tc.DEFAULT_CHOP_HOLD_S)
    outcome, food_added = _hold_chop_exact_wallclock(
        runtime,
        adapter,
        vision,
        food_vision,
        hold_s=hold_total,
        face_key=step_out,
        auto_eat=auto_eat,
        dialogue_detector=dialogue_detector,
    )

    # 4. Collect dropped wood across the surrounding tiles via shared `_pickup_after_chop`
    #    (post-swing settle wait + full `F` hold + PickupDetector second-pass hold + vitality check).
    if outcome == "ok" and not runtime.stopped:
        outcome, food_added, _ = tc._pickup_after_chop(
            runtime,
            adapter,
            pickup_detector,
            max(0.30, pickup_hold_s) if pickup_hold_s is not None else None,
            food_added,
            tile.side,
            wait_s=_PICKUP_POST_CHOP_WAIT_S,
        )

    # 5. Return to the road white line using closed-loop `rail_x` checks.
    post_view = None
    if not runtime.stopped:
        post_view = _return_to_rail(runtime, adapter, seg, step_back)
    return (outcome, food_added, post_view)


def run_low_angle_backward_route(
    runtime: Runtime,
    adapter: ForegroundInput,
    vision: TreeChoppingVision,
    *,
    pitch_u: float = DEFAULT_LOWANGLE_PITCH_U,
    chop_hold_s: float = tc.DEFAULT_CHOP_HOLD_S,
    pickup_hold_s: float | None = tc.DEFAULT_PICKUP_HOLD_S,
    pickup_on_move: bool = False,
    walk_step_s: float = tc.DEFAULT_WALK_STEP_S,
    auto_eat: bool = True,
    max_trees: int = tc.DEFAULT_MAX_TREES,
    max_steps_without_tree: int = tc.DEFAULT_MAX_STEPS_WITHOUT_TREE,
    food_vision: FoodVision | None = None,
    pickup_detector: PickupDetector | None = None,
    dialogue_detector: DialogueDetector | None = None,
    reconnect_guard: NetworkReconnectGuard | None = None,
    segmenter: ViewGenSegmenterProtocol | None = None,
    pitch_controller: PitchController | None = None,
    sample_collector: CoastalSampleCollector | None = None,
) -> TreeChoppingResult:
    """Run fixed low-angle backward-walk tree chopping along a white-line route."""
    seg = get_chop_viewgen_segmenter() if segmenter is None else segmenter
    if seg is None or not seg.ready:
        runtime.log("未加载低俯角 5 类视角泛化模型（resource/model/tree/chop_viewgen_seg.onnx），无法启动低俯角倒走砍树。")
        return TreeChoppingResult(False, 0, 0, 0, "model_unavailable")

    seg_backend = str(getattr(seg, "backend", "unknown"))
    observe_ms_samples: list[float] = []

    def _observe(img: Any) -> LowAngleRouteView | None:
        t0 = time.perf_counter()
        v = observe_low_angle_route(img, segmenter=seg)
        if len(observe_ms_samples) < 256:
            observe_ms_samples.append((time.perf_counter() - t0) * 1000.0)
        return v

    scale_fn = lambda: getattr(runtime, "capture_horizontal_scale", 1.0)
    f_vision = FoodVision(horizontal_scale_fn=scale_fn) if food_vision is None else food_vision
    p_detector = pickup_detector
    if p_detector is None and pickup_hold_s is not None:
        p_detector = PickupDetector(horizontal_scale_fn=scale_fn)
    net_guard = NetworkReconnectGuard() if reconnect_guard is None else reconnect_guard
    sampler = (
        CoastalSampleCollector(mode="tree_chopping", controller=runtime.controller)
        if sample_collector is None
        else sample_collector
    )
    trees_chopped = 0
    grid_steps = 0
    food_eaten = 0
    corners_turned = 0
    overshoot_aborts = 0
    max_lost_streak = 0
    active_pitch_ctrl: PitchController | None = pitch_controller
    memories: list[_BackwardChopMemory] = []

    try:
        if not ensure_axe_equipped(runtime, adapter, vision):
            return TreeChoppingResult(False, 0, 0, 0, "axe_equip_failed")

        init_frame = runtime.capture()
        _ensure_walk_mode(runtime, adapter, init_frame)

        # Calibrate fixed low-angle chase pitch via shared `PitchController` (or keep manual pitch if `pitch_u <= 0`).
        if pitch_u > 0.0:
            runtime.log(f"正在调用跨设备俯仰控制器标定并锁定低俯角镜头（目标 u={pitch_u:.2f}）...")
            active_pitch_ctrl = lock_low_angle_pitch(
                runtime,
                adapter,
                pitch_u=pitch_u,
                pitch_controller=active_pitch_ctrl,
            )
        else:
            runtime.log("低俯角归一化俯仰设为 0：保持当前手动视角运行。")

        # Brief `S` nudge so the character turns to face the camera in backward-walk stance.
        _hold_binding_timed(adapter, "backward", 0.12)
        runtime.sleep(0.12)

        start_frame = runtime.capture()
        if start_frame is None:
            runtime.log("未获取到游戏画面，低俯角倒走砍树停止。")
            return TreeChoppingResult(False, 0, 0, 0, "empty_frame")
        tc._save_trace_snapshot("00_lowangle_start", start_frame)

        pitch_cal = active_pitch_ctrl.calibration if active_pitch_ctrl is not None else None
        base_meta: dict[str, Any] = {
            "route_style": "low_angle_backward",
            "seg_backend": seg_backend,
            "pitch_u": round(float(pitch_u), 3),
            "pitch_calibrated": pitch_cal is not None,
        }
        if pitch_cal is not None:
            base_meta["pitch_step_dy"] = int(pitch_cal.step_dy)
            base_meta["pitch_full_steps"] = round(float(pitch_cal.full_steps), 2)

        start_view = _observe(start_frame)
        if start_view is None or not start_view.has_line:
            sampler.submit(
                start_frame,
                "tree_line_lost",
                meta={
                    **base_meta,
                    "frame_kind": "low_angle_startup",
                    "reason": "no_start_line",
                },
                priority=True,
            )
            runtime.log(
                "未在角色脚下 ROI 区域检测到白线：请站在耕种土路白线上，将镜头调整至白线从脚下向屏幕底边延伸后再启动"
                "（如角度偏高/偏低，可调整「低俯角归一化俯仰 u」参数）。"
            )
            return TreeChoppingResult(False, 0, 0, 0, "no_start_line")

        sampler.submit(
            start_frame,
            "tree_startup",
            meta={
                **base_meta,
                "frame_kind": "low_angle_startup",
                "under_feet_line_px": int(start_view.under_feet_line_px),
                "tiles_n": len(start_view.tiles),
            },
            priority=True,
        )

        runtime.log(
            f"低俯角倒走砍树已启动（pitch_u={pitch_u:.2f}，脚下白线 x={start_view.rail_x}，"
            f"y范围={start_view.line_y_bounds}，白线像素={start_view.under_feet_line_px}，"
            f"长按砍树 {chop_hold_s:.1f}s，{tc.pickup_plan_zh(pickup_hold_s)}）。"
        )

        # Startup yaw trim & lateral centering
        if _trim_backward_yaw(runtime, adapter, start_view):
            f_after = runtime.capture()
            if f_after is not None:
                v_after = observe_low_angle_route(f_after, segmenter=seg)
                if v_after is not None:
                    _recenter_on_rail(runtime, adapter, v_after)
        else:
            _recenter_on_rail(runtime, adapter, start_view)

        lost_streak = 0
        dead_end_streak = 0
        yaw_trim_streak = 0
        last_yaw_sign = 0
        recenter_streak = 0
        last_recenter_sign = 0
        pending_step_back = False
        pending_shift_px = _STEP_BACKWARD_PROGRESS_PX
        step_budget = max(1, int(max_steps_without_tree))
        last_tree_step = 0  # `grid_steps` when the last tree came down: the step budget counts from there.
        tree_cap = max(0, int(max_trees))

        while grid_steps - last_tree_step < step_budget and not runtime.stopped:
            frame = runtime.capture()
            if frame is None:
                return TreeChoppingResult(False, trees_chopped, grid_steps, food_eaten, "empty_frame")

            rec_res = net_guard.check_and_recover(runtime, frame, adapter=adapter, require_visual_hint=True)
            if isinstance(rec_res, NetworkStopped):
                return TreeChoppingResult(False, trees_chopped, grid_steps, food_eaten, "stopped")
            if isinstance(rec_res, NetworkFatal):
                return TreeChoppingResult(False, trees_chopped, grid_steps, food_eaten, "network_fatal")
            if isinstance(rec_res, NetworkRecovered):
                active_pitch_ctrl = lock_low_angle_pitch(
                    runtime,
                    adapter,
                    pitch_u=pitch_u,
                    pitch_controller=active_pitch_ctrl,
                )
                memories.clear()
                pending_step_back = False
                continue

            if (
                getattr(vision, "tool_tab_ready", False)
                and not vision.is_tool_visible(frame, runtime=runtime)
                and callable(getattr(runtime, "ocr", None))
            ):
                dismissed, frame = dismiss_fishing_blocking_popup(runtime, frame)
                if dismissed:
                    runtime.sleep(0.20)
                    continue

            ok_eat, eaten_now, frame_after = _ensure_stamina(
                runtime,
                adapter,
                vision,
                f_vision,
                frame,
                auto_eat=auto_eat,
                dialogue_detector=dialogue_detector,
            )
            food_eaten += eaten_now
            if not ok_eat:
                return TreeChoppingResult.stamina_stop(f_vision, trees_chopped, grid_steps, food_eaten)
            if frame_after is not None:
                frame = frame_after

            view = _observe(frame)
            if view is None or not view.has_line:
                lost_streak += 1
                max_lost_streak = max(max_lost_streak, lost_streak)
                if lost_streak <= 2:
                    runtime.log(f"脚下白线暂时被前景遮挡（第 {lost_streak} 次），小步倒走越过遮挡。", detail=True)
                    _hold_binding_timed(adapter, "backward", max(0.14, float(walk_step_s)))
                    grid_steps += 1
                    pending_step_back = True
                    pending_shift_px = _STEP_BACKWARD_PROGRESS_PX
                    runtime.sleep(0.10)
                    continue
                if lost_streak >= _MAX_CONSECUTIVE_LOST_FRAMES:
                    tc._save_trace_snapshot("99_lowangle_lost", frame)
                    sampler.submit(
                        frame,
                        "tree_line_lost",
                        meta={
                            **base_meta,
                            "frame_kind": "low_angle_patrol",
                            "reason": "line_lost",
                            "grid_steps": grid_steps,
                            "trees_chopped": trees_chopped,
                        },
                        priority=True,
                    )
                    runtime.log(f"连续 {lost_streak} 帧未在脚下 ROI 检测到白线，低俯角倒走砍树安全停止（共完成 {trees_chopped} 处）。")
                    return TreeChoppingResult(False, trees_chopped, grid_steps, food_eaten, "line_lost")
                runtime.sleep(0.12)
                continue

            lost_streak = 0
            sampler.maybe_capture_lighting_shift(frame)

            if pickup_on_move and pending_step_back and not eaten_now:
                tc.pickup_on_walk_frame(runtime, adapter, p_detector, frame)

            # Track chopped tiles visually across frames and filter down to never-chopped candidates.
            fresh_tiles = _track_chop_memories(
                memories,
                view.tiles,
                stepped_back=pending_step_back,
                expected_shift_px=pending_shift_px,
            )
            pending_step_back = False

            # 0. If clearly off the road center (e.g. after returning from a chop), recenter BEFORE
            #    triggering an opposite-side chop or trimming yaw (off-center perspective fakes slant).
            if (
                recenter_streak < _MAX_CONSECUTIVE_RECENTERS
                and view.rail_x is not None
                and abs(float(view.rail_x) - LOWANGLE_FEET_X) > _OFF_ROAD_RECENTER_PX
            ):
                moved_sign = _recenter_on_rail(
                    runtime,
                    adapter,
                    view,
                    tol_px=_OFF_ROAD_RECENTER_PX,
                    blocked_sign=-last_recenter_sign,
                )
                if moved_sign != 0:
                    recenter_streak += 1
                    last_recenter_sign = moved_sign
                    continue

            # 1. Check ready-to-chop side tiles strictly on the feet row (`y in [580, 614]`).
            ready_tile, approach_tile = _pick_ready_and_approach_tile(fresh_tiles)
            if ready_tile is not None:
                side_zh = "左侧 A" if ready_tile.side == "left" else "右侧 D"
                runtime.log(
                    f"低俯角命中{side_zh}砍树点（dx={ready_tile.dx:+.0f}, cy={ready_tile.center_xy[1]:.0f}），进站砍树。",
                    detail=True,
                )
                outcome, eaten_now, post_view = _execute_side_chop(
                    runtime,
                    adapter,
                    vision,
                    f_vision,
                    p_detector,
                    seg,
                    ready_tile,
                    chop_hold_s=chop_hold_s,
                    pickup_hold_s=pickup_hold_s,
                    auto_eat=auto_eat,
                    dialogue_detector=dialogue_detector,
                )
                food_eaten += eaten_now
                _anchor_post_chop_memory(memories, post_view, ready_tile)
                yaw_trim_streak = 0
                last_yaw_sign = 0
                recenter_streak = 0
                last_recenter_sign = 0
                if outcome == "vitality_exhausted":
                    runtime.log(f"检测到「联机生机值已耗尽」提示，自动砍树安全停止（共完成 {trees_chopped} 处）。")
                    return TreeChoppingResult(True, trees_chopped, grid_steps, food_eaten, "vitality_exhausted")
                if outcome == "stamina_exhausted":
                    return TreeChoppingResult.stamina_stop(f_vision, trees_chopped, grid_steps, food_eaten)
                if outcome == "axe_lost":
                    return TreeChoppingResult(False, trees_chopped, grid_steps, food_eaten, "axe_equip_failed")
                if outcome == "stopped":
                    break
                if outcome == "no_tree":
                    overshoot_aborts += 1
                    sampler.submit(
                        frame,
                        "tree_line_lost",
                        meta={
                            **base_meta,
                            "frame_kind": "low_angle_overshoot",
                            "sub_event": "low_angle_overshoot",
                            "grid_steps": grid_steps,
                            "trees_chopped": trees_chopped,
                            "tile_side": ready_tile.side,
                            "tile_cy": round(float(ready_tile.center_xy[1]), 1),
                        },
                        priority=True,
                    )
                    continue
                trees_chopped += 1
                report_tree_count(trees_chopped)
                last_tree_step = grid_steps
                runtime.log(f"已完成第 {trees_chopped} 处砍树点（低俯角{side_zh} 进站长按砍树）。")
                if tree_cap > 0 and trees_chopped >= tree_cap:
                    runtime.log(f"已达到设定砍树上限（{trees_chopped} 处），自动砍树完成。")
                    return TreeChoppingResult(True, trees_chopped, grid_steps, food_eaten, "max_trees_reached")
                continue

            # 2. Check 90-deg corner visible inside under-feet ROI (`y in [520, 720]`).
            if view.branch_side is not None and not view.bottom_continues:
                _turn_at_corner(runtime, adapter, seg, view, view.branch_side)
                corners_turned += 1
                memories.clear()
                dead_end_streak = 0
                yaw_trim_streak = 0
                last_yaw_sign = 0
                recenter_streak = 0
                last_recenter_sign = 0
                continue

            # 3. Confirm route dead-end across 2 consecutive frames.
            if view.dead_end_likely:
                dead_end_streak += 1
                if dead_end_streak >= 2:
                    tc._save_trace_snapshot("03_lowangle_end", frame)
                    runtime.log(f"已倒走至白线路线终点，自动砍树完成（共完成 {trees_chopped} 处砍树点）。")
                    return TreeChoppingResult(True, trees_chopped, grid_steps, food_eaten, "route_end")
                runtime.sleep(0.14)
                continue
            dead_end_streak = 0

            # 4. Keep feet centered on the white line FIRST (wide ±56 px deadband + no A<->D reversal),
            #    then trim yaw only while centered (off-center perspective makes a straight line slant).
            if recenter_streak < _MAX_CONSECUTIVE_RECENTERS:
                moved_sign = _recenter_on_rail(
                    runtime,
                    adapter,
                    view,
                    blocked_sign=-last_recenter_sign,
                )
                if moved_sign != 0:
                    recenter_streak += 1
                    last_recenter_sign = moved_sign
                    continue
            if yaw_trim_streak < _MAX_CONSECUTIVE_YAW_TRIMS:
                want_sign = -1 if view.rail_angle_deg > 0.0 else 1
                scale = 0.5 if (last_yaw_sign != 0 and want_sign != last_yaw_sign) else 1.0
                dx_sent = _trim_backward_yaw(runtime, adapter, view, gain_scale=scale)
                if dx_sent != 0:
                    yaw_trim_streak += 1
                    last_yaw_sign = 1 if dx_sent > 0 else -1
                    continue
            yaw_trim_streak = 0
            last_yaw_sign = 0

            # 5. Advance one step backwards (`S` = toward screen bottom), slowing down as a chop tile approaches.
            base_step_s = max(0.12, float(walk_step_s))
            if approach_tile is not None:
                travel_px = max(0.0, approach_tile.center_xy[1] - CHOP_TARGET_Y)
                step_dur = max(0.09, min(base_step_s, 0.05 + travel_px / 320.0))
            else:
                step_dur = base_step_s
            _hold_binding_timed(adapter, "backward", step_dur)
            grid_steps += 1
            recenter_streak = 0
            last_recenter_sign = 0
            pending_step_back = True
            pending_shift_px = _STEP_BACKWARD_PROGRESS_PX * (step_dur / max(0.12, base_step_s))
            runtime.sleep(0.08)

        if runtime.stopped:
            return TreeChoppingResult(False, trees_chopped, grid_steps, food_eaten, "stopped")
        return tc._steps_without_tree_stop(runtime, step_budget, trees_chopped, grid_steps, food_eaten)
    except NavigationError:
        if runtime.stopped:
            runtime.log(f"自动砍树已手动停止（共完成 {trees_chopped} 处砍树点）。")
        raise
    finally:
        adapter.release()
        from obsyc.agent.telemetry import record_task_metrics

        obs_p50: float | None = None
        if observe_ms_samples:
            ordered = sorted(observe_ms_samples)
            obs_p50 = round(ordered[len(ordered) // 2], 1)
        final_cal = active_pitch_ctrl.calibration if active_pitch_ctrl is not None else None
        record_task_metrics(
            seg_backend=seg_backend,
            observe_ms_p50=obs_p50,
            pitch_u=round(float(pitch_u), 3),
            pitch_calibrated=final_cal is not None,
            pitch_step_dy=int(final_cal.step_dy) if final_cal is not None else None,
            pitch_full_steps=round(float(final_cal.full_steps), 2) if final_cal is not None else None,
            pitch_inverted_y=(final_cal.mouse_down_sign < 0) if final_cal is not None else None,
            corners_turned=corners_turned,
            overshoot_aborts=overshoot_aborts,
            max_lost_streak=max_lost_streak,
        )

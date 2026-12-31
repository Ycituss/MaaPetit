"""Top-down road-following auto tree-chopping pipeline for 《星布谷地》(Petit Planet).

Layout: a 1-tile-wide continuous main road laid 1 tile away from tree trunks, with a task-spot (chop) tile
placed right against each trunk between the road and the tree (either side of the road).

1. Auto-equips the axe via the `Tab` radial tool wheel, disables sprint, locks maximum top-down pitch,
   self-calibrates the live CIE Lab tile colors, and rotates the camera so the main road runs UP the
   screen (`W` = forward along the road).
2. Walks `W` along the road; whenever an unchopped chop spur sits beside the current row, aligns the row,
   steps `A` (left) / `D` (right) onto it (the trunk behind it stops any overshoot), swings `chop_hits`
   times, holds `F` to pick up, and steps back onto the road.
3. Every chopped tile is tracked on screen (and re-mapped across corner camera turns) so it is never
   chopped twice.
4. At a 90-deg road corner, rotates the camera ±90 deg so the new leg runs up again; stops at the road's
   dead end or when the game reports multiplayer vitality is used up ("联机生机值已耗尽").
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
import time
from typing import Any, Callable, Iterable, Mapping, Protocol, assert_never

import cv2
import numpy as np

from obsyc.custom_action import CustomAction

from obsyc.agent import diagnostics
from obsyc.agent.action.assist.pickup_prompt import HOLD_SECONDS, PICKUP_LABEL_PICK, PickupDetector, PickupHit
from obsyc.agent.client_config import parse_custom_param
from obsyc.agent.client_events import report_tree_count, tree_task
from obsyc.agent.daily.runtime import Runtime
from obsyc.agent.game_view import display_profile
from obsyc.agent.img_types import Frame
from obsyc.agent.navigation.controller import ForegroundInput, relative_camera
from obsyc.agent.navigation.line_route import (
    YawSensitivity,
    align_camera_to_line as _align_yaw_closed_loop,
    turn_quarter as _turn_quarter_closed_loop,
)
from obsyc.agent.navigation.models import NavigationError
from obsyc.agent.network_recovery import (
    NetworkFatal,
    NetworkOk,
    NetworkReconnectGuard,
    NetworkRecovered,
    NetworkStopped,
)
from obsyc.agent.registration import agent_action
from obsyc.agent.shared.dialogue import DialogueDetector
from obsyc.agent.stamina import FoodVision, StaminaService
from obsyc.agent.tree_chopping.vision import (
    CANOPY_OCCLUSION_MIN_RATIO,
    CARDINAL_DIRS,
    CardinalViewVisibility,
    CENTER_PATH_MIN_RATIO,
    DEFAULT_TILE_PRESET_NAME,
    DIR_TO_KEY_NAME,
    ForwardChopTile,
    ForwardView,
    PLAYER_TILE_CENTER_XY,
    TileGridSnapshot,
    TileLabCalibration,
    TilePreset,
    TreeChoppingVision,
    analyze_tile_grid,
    any_tile_near_player,
    build_tile_preset,
    calibrate_path_lab_anchor,
    choose_forward_quarter_turns,
    detect_cardinal_tree_direction,
    ensure_axe_equipped,
    estimate_grid_skew_deg,
    evaluate_view_visibility,
    observe_forward_view,
    path_ratio_under_feet,
    preferred_quarter_turn_for_open_foreground,
    resolve_tile_preset,
    rotate_cardinal_dir,
)
from obsyc.agent.ui_overlays import (
    CENTER_TOAST_ROI,
    MULTIPLAYER_VITALITY_EXHAUSTED_KEYWORDS,
    dismiss_blocking_popup as dismiss_fishing_blocking_popup,
)
from .tree_chopping_controls import (
    ensure_stamina as _ensure_stamina,
    ensure_walk_mode as _ensure_walk_mode,
    hold_binding_timed as _hold_binding_timed,
)


DEFAULT_CHOP_HITS: int = 3
# Tap-to-tap swing spacing. One swing (raise, strike, pull the axe back out of the trunk) takes ~1.4 s, and a tap
# during it is dropped: at ~1.3 s spacing the 2nd of 3 taps landed mid-swing and the tree took only two hits.
DEFAULT_CHOP_INTERVAL_S: float = 1.7
MIN_CHOP_INTERVAL_S: float = 0.5
MAX_CHOP_INTERVAL_S: float = 5.0
# Held swing (the task default): one long press of the attack button chops on by itself, no further presses
# (players asked for it after tapped trees took only two hits). Player's 12-11 17:05 recording: the swings
# started 2.43 / 3.37 / 4.33 / 5.30 s into the press (~0.95 s apart; the axe icon lights up for each one), the
# tree fell after the 4th and no 5th followed. The 4th starts ~2.9 s in and lands ~0.3 s later, a 5th would
# start ~3.8 s in: letting go at 3.5 s gives four swings and no swing at nothing.
DEFAULT_CHOP_HOLD_S: float = 3.5
MIN_CHOP_HOLD_S: float = 1.0
MAX_CHOP_HOLD_S: float = 15.0
SWING_S: float = 0.95  # One held swing.
CHOP_HOLD_POLL_S: float = 0.35  # Stamina / empty-tile checks while the button is held.
# A task tile with no tree: the first swing carries the character on. Checked from this far into the press
# until the 2nd swing is through (before the 3rd), so an empty tile costs one swing, two at most.
HOLD_EMPTY_PROBE_FROM_S: float = 0.7
DEFAULT_PICKUP_HOLD_S: float = 1.0
DEFAULT_WALK_STEP_S: float = 0.22
# Safety stop for a run that walks on without chopping (off the route, or round a loop road): this many steps in a
# row with no tree coming down. It counts from the last tree, so a long route is never cut short (a fixed 600 steps
# for the whole run stopped a 12-17 run at its 205th tree). Over 13 logged runs a tree came down every ~3 steps
# (p99 11); the longest gap, 18 steps, was a U-turn at the end of a leg. 100 steps of walking take ~1 min.
DEFAULT_MAX_STEPS_WITHOUT_TREE: int = 100
DEFAULT_MAX_TREES: int = 0  # 0 = unlimited until end of tile route
# The task's default tile pair (matches the option defaults in `tasks/TreeChopping.json`).
DEFAULT_ROUTE_TILE_PRESET: str = "square_stone_tan"
# Route styles: 耕种土路 + 绿茵场 white line (the task default), low-angle backward white line, or older colored tiles.
ROUTE_STYLE_LINE: str = "line"
ROUTE_STYLE_LOW_ANGLE_BACKWARD: str = "low_angle_backward"
ROUTE_STYLE_TILES: str = "tiles"
DEFAULT_ROUTE_STYLE: str = ROUTE_STYLE_LINE

YAW_ALIGN_TOL_DEG: float = 2.5
YAW_DRIFT_RETRIM_DEG: float = 6.5
YAW_PX_PER_DEG: float = 17.2
YAW_DAMPED_PX_PER_DEG: float = 12.2
YAW_CAMERA_SETTLE_S: float = 0.18

CALIBRATION_COLUMN_HALF_WIDTH_PX: int = 60
_LIGHTING_LABELS: dict[str, str] = {"day": "白天", "night": "夜间"}
CALIBRATION_MAX_JUMP_A: int = 9
CALIBRATION_MAX_JUMP_B: int = 13
CALIBRATION_MAX_JUMP_L: int = 45

CHOP_CENTER_TOL_X: float = 18.0
CHOP_CENTER_TOL_Y: float = 15.0
RIBBON_LATERAL_TOL_X: float = 17.0
RIBBON_LATERAL_TOL_Y: float = 15.0
STALL_MOTION_MAD_MIN: float = 1.2


@dataclass(frozen=True)
class TreeChoppingResult:
    succeeded: bool
    trees_chopped: int
    grid_steps: int
    food_eaten: int
    stop_reason: str

    @classmethod
    def stamina_stop(cls, food: FoodVision, trees: int, steps: int, eaten: int) -> TreeChoppingResult:
        if food.metrics.blocked:
            return cls(False, trees, steps, eaten, food.metrics.stop_code)
        return cls(True, trees, steps, eaten, "no_stamina")


def _frame_ground_mad(prev_bgr: Frame | None, curr_bgr: Frame | None) -> float:
    """Measure mean absolute pixel difference in the central ground region to detect movement stall."""
    if (
        prev_bgr is None
        or curr_bgr is None
        or prev_bgr.shape != curr_bgr.shape
        or prev_bgr.ndim != 3
    ):
        return 999.0
    h, w = prev_bgr.shape[:2]
    y0, y1 = int(h * 0.28), max(int(h * 0.28) + 1, int(h * 0.78))
    x0, x1 = int(w * 0.18), max(int(w * 0.18) + 1, int(w * 0.82))
    pg = cv2.cvtColor(prev_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    cg = cv2.cvtColor(curr_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    return float(np.mean(cv2.absdiff(pg, cg))) if pg.size > 0 else 0.0


def _walk_forward_with_trim(
    adapter: ForegroundInput,
    seconds: float,
    lateral_binding: str | None,
    lateral_s: float,
) -> None:
    """Hold `forward` for `seconds`, also holding `lateral_binding` (`left`/`right`) for the first `lateral_s`.

    A separate `A`/`D` tap from standstill barely moves the character in game (live 21:00 run: four
    0.12 s taps left a 40-50 px offset from the road column unchanged, while costing a stop + an extra
    capture each step); steering while already walking moves it sideways right away.
    """
    dur = float(seconds)
    lat = float(lateral_s) if lateral_binding else 0.0
    if lateral_binding is None or lat < LATERAL_TRIM_MIN_S * 0.5 or dur <= 0.0:
        _hold_binding_timed(adapter, "forward", dur)
        return
    lat = max(LATERAL_TRIM_MIN_S, min(lat, dur))
    if dur - lat < LATERAL_TRIM_MIN_S:
        lat = dur
    adapter.check()
    with adapter.pressed("forward"):
        with adapter.pressed(lateral_binding):
            adapter.wait(lat, restore=False)
        if dur - lat > 0.0:
            adapter.wait(dur - lat, restore=False)


def _tap_primary_action(runtime: Runtime, adapter: ForegroundInput, seconds: float = 0.06) -> bool:
    """Trigger one tool swing via logical `primary_action` (default `MouseLeft`)."""
    adapter.check()
    binding = adapter.bindings.get("primary_action")
    if binding.kind == "mouse":
        return bool(adapter.click_mouse(binding.code, seconds=seconds))
    return bool(runtime.controller.post_click_key(binding.code).wait().succeeded)


def _pitch_to_top_down(
    runtime: Runtime,
    adapter: ForegroundInput,
    *,
    steps: int = 7,
    dy_step: int = 200,
) -> None:
    """Push third-person camera pitch smoothly to the maximum top-down angle."""
    adapter.check()
    for _ in range(max(1, int(steps))):
        if runtime.stopped:
            return
        relative_camera(runtime.controller, 0, int(dy_step))
        runtime.sleep(0.03)
    runtime.sleep(0.08)


# Route trace frames are developer diagnostics, written only while the desktop app's developer mode is
# on (`PI_OBSYC_DEV_MODE=1`). Not tied to 「保存调试图像」: that switch makes ObsycFramework save an image for
# every recognition into the same folder, which would crowd these out of the size-capped log export, and it
# turns itself off on every restart, so testers would send logs without frames. They sit directly in `debug/vision/`: the app's "export logs" packs the images
# at that level only (12-11 tester run: frames in a subfolder never reached the exported zip), and its "clear
# logs" button and storage budget cover the folder, so they never pile up on a player's disk.
TRACE_DIR_PARTS: tuple[str, ...] = ("debug", "vision")
TRACE_FILE_PREFIX = "chop_tree_trace_"
TRACE_SEQ_PREFIX = TRACE_FILE_PREFIX + "seq_"
TRACE_SEQ_KEEP = 80  # ~140 KB each: the last 80 steps fit the export's size budget beside the logs.


def _trace_frames_enabled() -> bool:
    return os.environ.get("PI_OBSYC_DEV_MODE", "0").strip() == "1"


def _trace_dir():
    return diagnostics.ROOT.joinpath(*TRACE_DIR_PARTS)


def _save_trace_snapshot(tag: str, frame: Frame | None) -> None:
    """Save a UID-masked overwrite-in-place diagnostic frame (developer mode only)."""
    if not _trace_frames_enabled() or frame is None or not getattr(frame, "size", 0):
        return
    try:
        trace_dir = _trace_dir()
        trace_dir.mkdir(parents=True, exist_ok=True)
        diagnostics.save_image(trace_dir / f"{TRACE_FILE_PREFIX}{tag}.jpg", frame, full_frame=True)
    except Exception:
        pass


def _reset_trace_sequence() -> None:
    """Clear the rolling per-step frames of the previous run."""
    if not _trace_frames_enabled():
        return
    try:
        trace_dir = _trace_dir()
        if trace_dir.is_dir():
            for old in trace_dir.glob(f"{TRACE_SEQ_PREFIX}*.jpg"):
                old.unlink(missing_ok=True)
    except Exception:
        pass


def _save_trace_step(step_idx: int, frame: Frame | None) -> None:
    """Keep the last `TRACE_SEQ_KEEP` loop frames as `chop_tree_trace_seq_NNN.jpg` (developer mode only).

    The index matches the `#NNN` detail log line.
    """
    if not _trace_frames_enabled() or frame is None or not getattr(frame, "size", 0):
        return
    try:
        trace_dir = _trace_dir()
        trace_dir.mkdir(parents=True, exist_ok=True)
        stale = trace_dir / f"{TRACE_SEQ_PREFIX}{step_idx - TRACE_SEQ_KEEP:03d}.jpg"
        if step_idx >= TRACE_SEQ_KEEP and stale.exists():
            stale.unlink(missing_ok=True)
        diagnostics.save_image(trace_dir / f"{TRACE_SEQ_PREFIX}{step_idx:03d}.jpg", frame, full_frame=True)
    except Exception:
        pass


def _align_camera_grid_yaw(
    runtime: Runtime,
    adapter: ForegroundInput,
    preset: TilePreset,
    *,
    max_iters: int = 7,
    tol_deg: float = YAW_ALIGN_TOL_DEG,
    calibration: TileLabCalibration | None = None,
    yaw_calibration: YawSensitivity | None = None,
) -> float | None:
    """Adaptive closed-loop horizontal camera alignment using 4-fold polygon-edge tile datum."""
    return _align_yaw_closed_loop(
        runtime,
        adapter,
        max_iters=max_iters,
        tol_deg=tol_deg,
        camera_move_fn=lambda *args, **kwargs: relative_camera(*args, **kwargs),
        yaw_calibration=yaw_calibration,
        skew_fn=lambda frame: estimate_grid_skew_deg(frame, preset=preset, calibration=calibration),
    )


def _rotate_camera_quarter_turn(
    runtime: Runtime,
    adapter: ForegroundInput,
    preset: TilePreset,
    quarter_turns: int,
    *,
    calibration: TileLabCalibration | None = None,
    yaw_calibration: YawSensitivity | None = None,
) -> float | None:
    """Rotate horizontal camera by `k * 90 deg` (`+1` CCW ground, `-1` CW ground, `2` = 180 deg) and snap datum."""
    return _turn_quarter_closed_loop(
        runtime,
        adapter,
        quarter_turns,
        camera_move_fn=lambda *args, **kwargs: relative_camera(*args, **kwargs),
        yaw_calibration=yaw_calibration,
        skew_fn=lambda frame: estimate_grid_skew_deg(frame, preset=preset, calibration=calibration),
    )


def _ensure_unoccluded_cardinal_view(
    runtime: Runtime,
    adapter: ForegroundInput,
    preset: TilePreset,
    frame: Frame,
    *,
    max_quarter_turns: int = 2,
) -> tuple[Frame, int]:
    """If foreground/overhead tree canopies block the current 4-way camera angle, rotate `±90 deg` to open ground.

    Returns `(latest_frame, total_quarter_turns_cw)`.
    """
    curr = frame
    total_q = 0
    vis = evaluate_view_visibility(curr, preset=preset)
    if not vis.is_occluded:
        return (curr, 0)

    q_step = preferred_quarter_turn_for_open_foreground(vis)
    for _ in range(max(1, int(max_quarter_turns))):
        if runtime.stopped:
            break
        _rotate_camera_quarter_turn(runtime, adapter, preset, q_step)
        nxt = runtime.capture()
        if nxt is None:
            break
        total_q += q_step
        curr = nxt
        vis_now = evaluate_view_visibility(curr, preset=preset)
        if not vis_now.is_occluded:
            break
    return (curr, total_q)


def _refresh_calibration(
    frame: Frame | None,
    preset: TilePreset,
    current: TileLabCalibration | None,
    *,
    rail_x: float | None = None,
    road_column: bool = True,
) -> TileLabCalibration | None:
    """Re-sample the road Lab anchor, rejecting jumps that mean we sampled something other than the road.

    Lighting drifts slowly, so a real road re-sample stays close to the last accepted anchor; look-alike
    ground (lavender beach sand matches the night fan-stone rule) differs by ~30 in Lab `b`. Accepting such
    a jump would turn the whole beach into "road", so the previous anchor is kept instead. While walking,
    only the road column (`rail_x`) is sampled.

    Nothing is re-sampled unless the feet stand on road pixels under the current anchor: off the road,
    small accepted steps toward grass / cliff stone would otherwise creep the anchor away from the road.

    Once the lighting (`"day"` / `"night"`, path styles with light-specific rules only) is known it is kept for
    the run: a sample voting otherwise, or not at all, is rejected. A first decisive vote replaces an anchor
    taken while it was still unknown, even across a large jump, since that anchor was sampled with every rule on.
    """
    if frame is None:
        return current
    if current is not None and path_ratio_under_feet(frame, preset, calibration=current) < CENTER_PATH_MIN_RATIO:
        return current
    ox, oy = PLAYER_TILE_CENTER_XY
    if road_column:
        cx = int(round(rail_x)) if rail_x is not None else int(ox)
        cand = calibrate_path_lab_anchor(
            frame,
            preset=preset,
            origin_xy=(cx, int(oy)),
            column_half_width=CALIBRATION_COLUMN_HALF_WIDTH_PX,
        )
    else:
        cand = calibrate_path_lab_anchor(frame, preset=preset)
    if cand is None:
        return current
    if current is None:
        return cand
    if current.lighting is not None:
        if cand.lighting != current.lighting:
            return current
    elif cand.lighting is not None:
        return cand
    if (
        abs(cand.a_ref - current.a_ref) > CALIBRATION_MAX_JUMP_A
        or abs(cand.b_ref - current.b_ref) > CALIBRATION_MAX_JUMP_B
        or abs(cand.l_ref - current.l_ref) > CALIBRATION_MAX_JUMP_L
    ):
        return current
    return cand


def _cell_log(cell) -> str:
    """Step-log label of a neighbor cell; an empty one under a tree canopy reads `none/冠0.85`.

    12-11 tester run: a tree was never visited, and without frames the log could not tell an empty side from
    one where a canopy hides the task tile.
    """
    if cell.kind == "none" and cell.canopy_ratio >= CANOPY_OCCLUSION_MIN_RATIO:
        return f"none/冠{cell.canopy_ratio:.2f}"
    return str(cell.kind)


def _parse_chop_interval_s(value: object) -> float:
    """Swing interval from the task option (a seconds string such as `"1.7"`), clamped; default when unreadable."""
    try:
        seconds = float(str(value).strip()) if value is not None and str(value).strip() else DEFAULT_CHOP_INTERVAL_S
    except ValueError:
        seconds = DEFAULT_CHOP_INTERVAL_S
    if not math.isfinite(seconds):
        seconds = DEFAULT_CHOP_INTERVAL_S
    return min(MAX_CHOP_INTERVAL_S, max(MIN_CHOP_INTERVAL_S, seconds))


def _parse_chop_hold_s(value: object) -> float:
    """Total swing hold time from the task option (seconds string), clamped; `0` = old tap mode (no option)."""
    if value is None or not str(value).strip():
        return 0.0
    try:
        seconds = float(str(value).strip())
    except ValueError:
        return DEFAULT_CHOP_HOLD_S
    if not math.isfinite(seconds):
        return DEFAULT_CHOP_HOLD_S
    if seconds <= 0.0:
        return 0.0
    return min(MAX_CHOP_HOLD_S, max(MIN_CHOP_HOLD_S, seconds))


def _parse_max_steps_without_tree(params: Mapping[str, Any]) -> int:
    """Step budget per tree from the action params (no task option sets it), at least 10 steps."""
    return max(10, int(params.get("max_steps_without_tree", DEFAULT_MAX_STEPS_WITHOUT_TREE)))


def chop_plan_zh(chop_hits: int, chop_interval_s: float, chop_hold_s: float) -> str:
    """How each tree is swung at, for the start log line."""
    if chop_hold_s > 0.0:
        return f"每棵长按挥斧 {float(chop_hold_s):.1f}s"
    return f"每棵挥斧 {max(1, int(chop_hits))} 次，间隔 {float(chop_interval_s):.1f}s"


def pickup_plan_zh(pickup_hold_s: float | None) -> str:
    return "自动拾取已关闭" if pickup_hold_s is None else f"长按拾取 {pickup_hold_s:.1f}s"


def chop_done_zh(chop_hits: int, chop_hold_s: float, pickup_hold_s: float | None) -> str:
    swing = f"长按挥斧 {chop_hold_s:.1f}s" if chop_hold_s > 0.0 else f"挥斧 {max(1, int(chop_hits))} 次"
    return swing if pickup_hold_s is None else f"{swing} + 长按拾取"


def _has_vitality_exhausted_toast(runtime: Runtime, frame: Frame | None) -> bool:
    """Whether the game's "联机生机值已耗尽" toast is up (tool use on a friend's island has run out).

    Same stop check as the fishing tasks: the game shows no "bag full" style toast for this (upstream #260 / #265).
    """
    if frame is None or not callable(getattr(runtime, "find_text", None)):
        return False
    return (
        runtime.find_text(MULTIPLAYER_VITALITY_EXHAUSTED_KEYWORDS, roi=CENTER_TOAST_ROI, frame=frame, ignore_case=True)
        is not None
    )


def _has_low_stamina_signal(
    runtime: Runtime,
    food_vision: FoodVision,
    frame: Frame | None,
) -> bool:
    if frame is None:
        return False
    return StaminaService(runtime, food_vision).low_signal(frame)


def _nudge_offset_xy(
    adapter: ForegroundInput,
    dx_px: float,
    dy_px: float,
    *,
    tol_x: float,
    tol_y: float,
    gain_s_per_px: float = 0.0022,
    min_pulse_s: float = 0.045,
    max_pulse_s: float = 0.14,
) -> bool:
    """Apply pure single-axis cardinal `W/A/S/D` micro-pulses to center `(dx_px, dy_px)`."""
    acted = False
    if abs(dx_px) > tol_x:
        key_x = "right" if dx_px > 0.0 else "left"
        dur_x = max(min_pulse_s, min(max_pulse_s, abs(dx_px) * gain_s_per_px))
        _hold_binding_timed(adapter, key_x, dur_x)
        acted = True
    if abs(dy_px) > tol_y:
        key_y = "backward" if dy_px > 0.0 else "forward"
        dur_y = max(min_pulse_s, min(max_pulse_s, abs(dy_px) * (gain_s_per_px * 1.15)))
        _hold_binding_timed(adapter, key_y, dur_y)
        acted = True
    return acted


def _fine_center_on_chop_tile(
    runtime: Runtime,
    adapter: ForegroundInput,
    preset: TilePreset,
    initial_grid: TileGridSnapshot,
    *,
    max_adjusts: int = 3,
) -> tuple[TileGridSnapshot, Frame | None]:
    """Fine-center the player onto the current chop tile `(640, 450)` using pure 4-way pulses."""
    ox, oy = PLAYER_TILE_CENTER_XY
    grid = initial_grid
    latest_frame: Frame | None = None
    for _ in range(max(0, int(max_adjusts))):
        if runtime.stopped:
            break
        target_xy = grid.center.centroid_xy or grid.nearest_chop_xy
        if target_xy is None:
            break
        dx = target_xy[0] - float(ox)
        dy = target_xy[1] - float(oy)
        if abs(dx) <= CHOP_CENTER_TOL_X and abs(dy) <= CHOP_CENTER_TOL_Y:
            break
        if not _nudge_offset_xy(
            adapter,
            dx,
            dy,
            tol_x=CHOP_CENTER_TOL_X,
            tol_y=CHOP_CENTER_TOL_Y,
            max_pulse_s=0.11,
        ):
            break
        runtime.sleep(0.06)
        latest_frame = runtime.capture()
        if latest_frame is None:
            break
        grid = analyze_tile_grid(latest_frame, preset=preset)
        if grid.center.kind != "chop":
            break
    return (grid, latest_frame)


def _servo_onto_neighbor_chop_tile(
    runtime: Runtime,
    adapter: ForegroundInput,
    preset: TilePreset,
    move_dir: str,
    initial_grid: TileGridSnapshot,
    *,
    walk_step_s: float = DEFAULT_WALK_STEP_S,
    max_pulses: int = 7,
) -> tuple[bool, TileGridSnapshot | None]:
    """Pure 4-way cardinal visual homing from the current tile onto the adjacent chop tile in `move_dir`."""
    ox, oy = PLAYER_TILE_CENTER_XY
    grid = initial_grid
    key_main = DIR_TO_KEY_NAME[move_dir]

    for _ in range(max(1, int(max_pulses))):
        if runtime.stopped:
            return (False, grid)

        nb = grid.neighbors[move_dir]
        target_xy: tuple[float, float] | None = None
        if nb.kind == "chop" and nb.centroid_xy is not None:
            target_xy = nb.centroid_xy
        elif grid.center.kind == "chop":
            target_xy = grid.center.centroid_xy or grid.nearest_chop_xy
            if target_xy is not None:
                dx = target_xy[0] - float(ox)
                dy = target_xy[1] - float(oy)
                if abs(dx) <= CHOP_CENTER_TOL_X and abs(dy) <= CHOP_CENTER_TOL_Y:
                    return (True, grid)

        if target_xy is not None:
            dx = target_xy[0] - float(ox)
            dy = target_xy[1] - float(oy)
            if grid.center.kind == "chop" and abs(dx) <= CHOP_CENTER_TOL_X and abs(dy) <= CHOP_CENTER_TOL_Y:
                return (True, grid)
            dist = math.hypot(dx, dy)
            if dist <= 36.0:
                _nudge_offset_xy(
                    adapter,
                    dx,
                    dy,
                    tol_x=CHOP_CENTER_TOL_X * 0.75,
                    tol_y=CHOP_CENTER_TOL_Y * 0.75,
                    max_pulse_s=0.12,
                )
            else:
                primary_err = abs(dx) if move_dir in ("east", "west") else abs(dy)
                dur = max(0.08, min(float(walk_step_s), primary_err * 0.0023))
                _hold_binding_timed(adapter, key_main, dur)
                if move_dir in ("east", "west") and abs(dy) > RIBBON_LATERAL_TOL_Y:
                    _nudge_offset_xy(adapter, 0.0, dy, tol_x=999.0, tol_y=RIBBON_LATERAL_TOL_Y, max_pulse_s=0.07)
                elif move_dir in ("north", "south") and abs(dx) > RIBBON_LATERAL_TOL_X:
                    _nudge_offset_xy(adapter, dx, 0.0, tol_x=RIBBON_LATERAL_TOL_X, tol_y=999.0, max_pulse_s=0.07)
        else:
            _hold_binding_timed(adapter, key_main, min(0.16, float(walk_step_s)))

        runtime.sleep(0.06)
        frame = runtime.capture()
        if frame is None:
            return (False, None)
        grid = analyze_tile_grid(frame, preset=preset)
        if grid.center.kind == "chop":
            cxy = grid.center.centroid_xy or grid.nearest_chop_xy
            if cxy is None or (
                abs(cxy[0] - ox) <= CHOP_CENTER_TOL_X + 6.0
                and abs(cxy[1] - oy) <= CHOP_CENTER_TOL_Y + 6.0
            ):
                return (True, grid)

    return (grid.center.kind == "chop", grid)


def _execute_chop_and_pickup(
    runtime: Runtime,
    adapter: ForegroundInput,
    vision: TreeChoppingVision,
    food_vision: FoodVision,
    pickup_detector: PickupDetector | None,
    dialogue_detector: DialogueDetector | None,
    *,
    ref_frame: Frame | None,
    grid: TileGridSnapshot | None,
    preset: TilePreset | None = None,
    forced_tree_dir: str | None = None,
    already_facing_tree: bool = False,
    face_seconds: float | None = None,
    face_wait_s: float | None = None,
    pickup_wait_s: float = 0.22,
    on_pickup_frame: Callable[[Frame], None] | None = None,
    chop_hits: int,
    chop_interval_s: float,
    pickup_hold_s: float | None,
    auto_eat: bool,
    empty_tile_probe: Callable[[Frame], bool] | None = None,
    chop_hold_s: float = 0.0,
) -> tuple[str, int, str]:
    """Face the adjacent cardinal tree direction (`W` by default on North spurs), chop, and hold `F`.

    `chop_hold_s > 0`: hold the attack button that long (swings repeat while it is held); a stamina drop
    mid-hold lets go, eats, and holds again for the time left plus one swing. Otherwise `chop_hits` taps
    spaced `chop_interval_s`.

    Returns `(outcome, food_eaten_delta, tree_cardinal_dir)` where `outcome` is `"ok"`,
    `"no_stamina"`, `"vitality_exhausted"`, `"stopped"`, `"axe_lost"`, or `"no_tree"` (`empty_tile_probe` saw
    the first swing carry the character on past the tile: no trunk there, so no more swings and no pickup).
    """
    eaten_total = 0

    pre_frame = runtime.capture() if ref_frame is None else ref_frame
    # Fast-path check on the pre-existing frame (zero extra captures when already holding the axe).
    # Defer any actual tool-wheel recovery until after stamina recovery and turning to face the tree,
    # so a settled post-turn frame can confirm the axe state first and any real wheel click happens
    # while facing the trunk rather than an open lane.
    axe_confirmed = (
        not vision.axe_action_ready
        or (pre_frame is not None and vision.is_axe_equipped(pre_frame, runtime=runtime))
    )

    ok_stam, eaten_now, pre_frame = _ensure_stamina(
        runtime,
        adapter,
        vision,
        food_vision,
        pre_frame,
        auto_eat=auto_eat,
        dialogue_detector=dialogue_detector,
    )
    eaten_total += eaten_now
    if not ok_stam:
        return ("no_stamina", eaten_total, "north")
    if eaten_now > 0 and vision.axe_action_ready:
        axe_confirmed = pre_frame is not None and vision.is_axe_equipped(pre_frame, runtime=runtime)

    if forced_tree_dir in CARDINAL_DIRS:
        tree_dir = str(forced_tree_dir)
    else:
        tree_dir = (
            detect_cardinal_tree_direction(pre_frame, grid=grid, preset=preset)
            if pre_frame is not None
            else "north"
        )
    face_key = DIR_TO_KEY_NAME[tree_dir]
    if not already_facing_tree:
        default_face_s = 0.06 if forced_tree_dir else 0.075
        _hold_binding_timed(adapter, face_key, face_seconds if face_seconds is not None else default_face_s)
        runtime.sleep(0.12 if face_wait_s is None else face_wait_s)
    else:
        runtime.sleep(0.06)

    if not axe_confirmed and not runtime.stopped:
        axe_frame = runtime.capture()
        if axe_frame is not None:
            if not vision.is_axe_equipped(axe_frame, runtime=runtime):
                if not ensure_axe_equipped(runtime, adapter, vision, frame=axe_frame):
                    return ("axe_lost", eaten_total, tree_dir)
        elif pre_frame is not None:
            if not ensure_axe_equipped(runtime, adapter, vision, frame=pre_frame):
                return ("axe_lost", eaten_total, tree_dir)

    if chop_hold_s > 0.0:
        held_outcome, eaten_held = _hold_chop(
            runtime, adapter, vision, food_vision, dialogue_detector,
            hold_s=float(chop_hold_s), face_key=face_key, auto_eat=auto_eat, empty_tile_probe=empty_tile_probe,
            reface_s=face_seconds if face_seconds is not None else 0.075,
            reface_wait_s=0.14 if face_wait_s is None else face_wait_s,
        )
        eaten_total += eaten_held
        if held_outcome is not None:
            return (held_outcome, eaten_total, tree_dir)
        return _pickup_after_chop(
            runtime, adapter, pickup_detector, pickup_hold_s, eaten_total, tree_dir, wait_s=pickup_wait_s,
            on_pickup_frame=on_pickup_frame,
        )

    swings_done = 0
    stamina_retries = 0
    total_hits = max(1, int(chop_hits))
    interval = max(0.20, float(chop_interval_s))
    tap_times: list[float] = []

    def _log_taps(tag: str) -> None:
        # Testers report trees taking only two hits: the real tap-to-tap gaps show whether this build spaced
        # the swings as set.
        gaps = "/".join(f"{b - a:.2f}" for a, b in zip(tap_times, tap_times[1:]))
        runtime.log(f"挥斧 {len(tap_times)} 次{tag}，实际间隔 {gaps or '-'} 秒（设定 {interval:.2f}）。", detail=True)

    while swings_done < total_hits and not runtime.stopped:
        t_tap = time.perf_counter()
        tap_times.append(t_tap)
        _tap_primary_action(runtime, adapter, seconds=0.06)

        first_wait = min(0.45, interval * 0.5)
        runtime.sleep(first_wait)
        mid_frame = runtime.capture()
        if _has_low_stamina_signal(runtime, food_vision, mid_frame):
            stamina_retries += 1
            ok_rec, eaten_rec, after_eat = _ensure_stamina(
                runtime,
                adapter,
                vision,
                food_vision,
                mid_frame,
                attempts=stamina_retries - 1,
                auto_eat=auto_eat,
                force_eat=True,
                dialogue_detector=dialogue_detector,
            )
            eaten_total += eaten_rec
            if not ok_rec:
                return ("no_stamina", eaten_total, tree_dir)
            if after_eat is not None and vision.axe_action_ready and not vision.is_axe_equipped(after_eat, runtime=runtime):
                if not ensure_axe_equipped(runtime, adapter, vision, frame=after_eat):
                    return ("axe_lost", eaten_total, tree_dir)
            _hold_binding_timed(adapter, face_key, 0.075)
            runtime.sleep(0.14)
            continue

        # Tap to tap: the capture and stamina check above come out of the interval instead of adding to it.
        if empty_tile_probe is not None and swings_done == 0 and total_hits > 1:
            # Once the first swing has played out, before the next tap would carry the character on further.
            probe_wait = EMPTY_SPUR_PROBE_AFTER_S - (time.perf_counter() - t_tap)
            if probe_wait > 0.0:
                runtime.sleep(probe_wait)
            probe_frame = runtime.capture()
            if probe_frame is not None and empty_tile_probe(probe_frame):
                _log_taps("（没有树，提前结束）")
                return ("no_tree", eaten_total, tree_dir)
        rest_wait = interval - (time.perf_counter() - t_tap)
        if rest_wait > 0.0:
            runtime.sleep(rest_wait)
        swings_done += 1

    _log_taps("")
    if runtime.stopped:
        return ("stopped", eaten_total, tree_dir)
    return _pickup_after_chop(
        runtime, adapter, pickup_detector, pickup_hold_s, eaten_total, tree_dir, wait_s=pickup_wait_s,
        on_pickup_frame=on_pickup_frame,
    )


def _pickup_offered(runtime: Runtime, detector: PickupDetector, frame: Frame) -> bool:
    """The game shows the plain `[F] 拾取` prompt, no other one."""
    hit = detector.probe(frame, runtime, allow_key_fallback=True)
    return isinstance(hit, PickupHit) and hit.label == PICKUP_LABEL_PICK


def pickup_on_walk_frame(
    runtime: Runtime, adapter: ForegroundInput, detector: PickupDetector | None, frame: Frame,
    *, log_tag: str = "随手拾取：赶路时",
) -> bool:
    """Use the assist's hold mode once per completed walk step. Never take over movement or retry a step.

    Returns whether the interact key was held.
    """
    if detector is None or not detector.ready or runtime.stopped:
        return False
    generation = adapter.generation
    if not _pickup_offered(runtime, detector, frame):
        return False
    if runtime.stopped or not adapter.foreground() or adapter.generation != generation:
        return False
    _hold_binding_timed(adapter, "interact", HOLD_SECONDS)
    runtime.log(f"{log_tag}识别到「拾取」，已长按交互键。", detail=True)
    return True


def _pickup_after_chop(
    runtime: Runtime,
    adapter: ForegroundInput,
    pickup_detector: PickupDetector | None,
    pickup_hold_s: float | None,
    eaten_total: int,
    tree_dir: str,
    *,
    wait_s: float = 0.22,
    on_pickup_frame: Callable[[Frame], None] | None = None,
) -> tuple[str, int, str]:
    """A disabled pickup still needs the post-swing vitality check and blind route frame."""
    if pickup_hold_s is not None and (pickup_detector is None or not pickup_detector.ready):
        runtime.log("跳过砍后拾取，拾取检测器不可用。", detail=True)
        pickup_hold_s = None

    delay = wait_s if pickup_hold_s is not None else 0.0
    # Allow late drops in faster modes. Keep the configured blind wait plus one retry.
    remaining = max(0.12, 0.72 - delay)
    deadline = time.monotonic() + delay + remaining
    holds = 0
    last_frame = None
    while True:
        if delay > 0:
            runtime.sleep(delay)
        if runtime.stopped:
            return ("stopped", eaten_total, tree_dir)
        post_frame = runtime.capture()
        if post_frame is not None:
            last_frame = post_frame
        if _has_vitality_exhausted_toast(runtime, post_frame):
            return ("vitality_exhausted", eaten_total, tree_dir)
        if pickup_hold_s is None or holds == 2 or pickup_detector is None:
            break

        hit = pickup_detector.probe(post_frame, runtime, allow_key_fallback=True) if post_frame is not None else None
        if runtime.stopped:
            return ("stopped", eaten_total, tree_dir)
        action = "补捡" if holds else "拾取"
        if hit == "other":
            runtime.log(f"跳过砍后{action}，当前交互目标不是拾取。", detail=True)
            break
        if hit is None:
            remaining = min(remaining, deadline - time.monotonic())
            if holds or remaining <= 0.001:
                runtime.log(f"跳过砍后{action}，未识别到有效交互提示。", detail=True)
                break
            delay = min(0.12, remaining)
            remaining -= delay
            continue
        _hold_binding_timed(adapter, "interact", max(0.20, pickup_hold_s) if not holds else 0.50)
        runtime.log(f"砍后{action}已长按交互键。", detail=True)
        delay = 0.14 if not holds else 0.12
        holds += 1

    if on_pickup_frame is not None and last_frame is not None:
        on_pickup_frame(last_frame)
    return ("ok", eaten_total, tree_dir)


def _hold_chop(
    runtime: Runtime,
    adapter: ForegroundInput,
    vision: TreeChoppingVision,
    food_vision: FoodVision,
    dialogue_detector: DialogueDetector | None,
    *,
    hold_s: float,
    face_key: str,
    auto_eat: bool,
    empty_tile_probe: Callable[[Frame], bool] | None,
    reface_s: float = 0.075,
    reface_wait_s: float = 0.14,
) -> tuple[str | None, int]:
    """Hold the attack button for `hold_s` in total. Returns `(stop_outcome or None, food eaten)`.

    Time is counted in `adapter.wait` chunks (the hold itself), so checks between chunks never stretch it.
    Out of stamina mid-hold: let go, eat, face the tree again and hold for what was left plus one swing (the
    swing the stamina ran out on may not have landed), never longer than `hold_s`.
    """
    eaten = 0
    remaining = float(hold_s)
    recoveries = 0
    trail: list[str] = []
    while remaining > 1e-6 and not runtime.stopped:
        adapter.check()
        held = 0.0
        low = False
        no_tree = False
        with adapter.pressed("primary_action"):
            while held < remaining - 1e-6 and not runtime.stopped:
                chunk = min(CHOP_HOLD_POLL_S, remaining - held)
                adapter.wait(chunk, restore=False)
                held += chunk
                frame = runtime.capture()
                if (
                    empty_tile_probe is not None
                    and recoveries == 0
                    and HOLD_EMPTY_PROBE_FROM_S <= held <= 2.0 * SWING_S
                    and frame is not None
                    and empty_tile_probe(frame)
                ):
                    no_tree = True
                    break
                if _has_low_stamina_signal(runtime, food_vision, frame):
                    low = True
                    break
        trail.append(f"{held:.2f}")
        if no_tree:
            runtime.log(f"长按挥斧 {' + '.join(trail)} 秒（没有树，提前结束）。", detail=True)
            return ("no_tree", eaten)
        if not low:
            break
        recoveries += 1
        runtime.log(f"长按挥斧到 {held:.1f} 秒时体力不足，先补充体力再继续。", detail=True)
        ok_rec, eaten_rec, after_eat = _ensure_stamina(
            runtime,
            adapter,
            vision,
            food_vision,
            frame,
            attempts=recoveries - 1,
            auto_eat=auto_eat,
            force_eat=True,
            dialogue_detector=dialogue_detector,
        )
        eaten += eaten_rec
        if not ok_rec:
            return ("no_stamina", eaten)
        if after_eat is not None and vision.axe_action_ready and not vision.is_axe_equipped(after_eat, runtime=runtime):
            # Eating can momentarily fade the bottom-right tool icon; wait briefly and re-verify before opening Tab.
            runtime.sleep(0.25)
            if runtime.stopped:
                return ("stopped", eaten)
            recheck_eat = runtime.capture()
            check_frame = recheck_eat if recheck_eat is not None else after_eat
            if not vision.is_axe_equipped(check_frame, runtime=runtime):
                if not ensure_axe_equipped(runtime, adapter, vision, frame=check_frame):
                    return ("axe_lost", eaten)
        _hold_binding_timed(adapter, face_key, reface_s)
        runtime.sleep(reface_wait_s)
        remaining = min(float(hold_s), remaining - held + SWING_S)
    if runtime.stopped:
        return ("stopped", eaten)
    runtime.log(f"长按挥斧 {' + '.join(trail)} 秒（设定 {float(hold_s):.1f}）。", detail=True)
    return (None, eaten)


FORWARD_PX_PER_S: float = 160.0  # On-screen vertical ground speed while walking (75 px/cell * ~2.15 cell/s).
LATERAL_S_PER_PX: float = 0.0047  # Horizontal walking speed ~213 px/s.
# Forward walk model: a `W` hold of `t` s moves the ground `v * (t - dead)` px on screen. Live 23:48 run:
# `v` ~300 px/s, ~0.08 s dead time while already walking, ~0.2 s from a sideways stance (turn in place);
# 0.45 s cruise steps moved 107-124 px, not the 72 px that `FORWARD_PX_PER_S` assumed. `v` is
# re-measured on the fly from chop tiles tracked across consecutive cruise steps (zoom / buffs vary).
WALK_SPEED_INIT_PX_S: float = 260.0
WALK_SPEED_MIN_PX_S: float = 110.0
WALK_SPEED_MAX_PX_S: float = 360.0
WALK_SPEED_EMA: float = 0.5
WALK_DEAD_S: float = 0.08
WALK_DEAD_FROM_REST_S: float = 0.14
SPEED_SAMPLE_MIN_STEP_S: float = 0.30
# Row alignment before a side chop. Standing taps are coarse: any `W` tap moves ~35 px (live 00:35 run:
# 0.11 s -> 37 px, 0.12 s -> 38 px) and `S` from a north-facing stance first turns around (0.15 s -> 4 px,
# 0.16 s -> 7 px). The sideways step onto the task tile still meets the trunk ~0.4 tile off its row, so
# only clearly-off rows are corrected.
ROW_ALIGN_AHEAD_TOL_PX: float = 20.0
ROW_ALIGN_BEHIND_TOL_PX: float = 30.0
STAND_W_TAP_MIN_PX: float = 33.0
BACKWARD_TURN_S: float = 0.135
# "进站挥斧": the task tile sits between the road and the trunk, and the axe only reaches the trunk from the
# tile (live 00:35 run, from the road: no wood from the first 9 big trees, and each whiff's ~1.1 s stumble
# swallowed the next swing). Step sideways onto it: walking that way also turns the character to the tree,
# and the trunk often stops the walk early (live 01:05 run: blocked ~50 px off the road, a second tap did
# not move), so a step that ends >= `SPUR_ON_TILE_MIN_PX` out is taken as arrived.
SPUR_TILE_OFFSET_PX: float = 88.0
SPUR_ON_TILE_MIN_PX: float = 46.0
SPUR_STEP_MARGIN_S: float = 0.04
SPUR_STEP_MIN_S: float = 0.12
SPUR_STEP_MAX_S: float = 0.70
SPUR_STEP_SETTLE_S: float = 0.12
# A task tile with no tree beside it: nothing stops the axe swing, which carries the character on past the tile
# (12-11 tester run: 78 px off the road column after the step, 106-125 px after the first swing, out of the road
# window after the second; the loop then took the tile it had just "chopped" for a new one on the far side).
# Beside a tree the same 74-88 px step settled back to ~40 px through every swing. Other runs stood 100-150 px
# out beside a tree, so it takes both: far out, and farther than right after the step.
EMPTY_SPUR_OFF_PX: float = 85.0
EMPTY_SPUR_GAIN_PX: float = 20.0
EMPTY_SPUR_PROBE_AFTER_S: float = 1.0
# A standing tap against the current facing first turns in place (~0.10 s for 180 deg).
REVERSE_TURN_S: float = 0.10
# Let the character finish moving (pickup auto-walk, key-release glide) before measuring its offset:
# a capture 50 ms after release still showed it ~20 px short of where it stopped.
SETTLE_POLL_S: float = 0.07
SETTLE_STILL_PX: float = 4.0
# Standing `A`/`D` taps are coarse (live 00:19 run): any tap moves ~50 px (0.09 s -> 54 px), longer ones
# ~25 px + 300 px/s, while a reversal right after another tap mostly turns in place (0.11-0.14 s ->
# ~10 px). A closed loop on that oscillated D -> A -> A -> D after every chop. So: no standing pulse
# below `RECENTER_MIN_OFFSET_PX` (the walking trim fixes those for free) and never a reversal tap.
RECENTER_MIN_OFFSET_PX: float = 45.0
STAND_LATERAL_GLIDE_PX: float = 25.0
STAND_LATERAL_PX_PER_S: float = 300.0
# The loop frame after a walk step is taken mid-glide: the feet still slide ~20 px further, so aim the
# approach step to read ~10 px short of the spur row.
APPROACH_AIM_DY_PX: float = -10.0
SIDE_READY_DY_PX: float = 24.0
SIDE_READY_BEHIND_DY_PX: float = 85.0
RAIL_CENTER_TOL_X: float = 10.0
RAIL_OFF_ROAD_PX: float = 34.0  # Standing on the road reads |rail_dx| <= ~26 px; on a spur ~40-100 px.
SIDE_APPROACH_DY_PX: float = 170.0
CRUISE_STEP_S: float = 0.45
# Steering trim while walking: `A`/`D` held together with `W` (live runs: ~150-360 px/s sideways; at the
# old 160 px/s model a 58 px offset was trimmed 90 px to the other side). No trim within `TRIM_DEADBAND_PX`.
LATERAL_STEER_PX_PER_S: float = 300.0
TRIM_DEADBAND_PX: float = 14.0
# A corner leg hidden under a tree canopy (live 09:31 and 09:43 runs: the road turned right under a canopy; the
# runs stopped there as "route end", the 09:43 one after canopy probes had walked ~1.5 cells into the woods):
# turn anyway when road shows further out within about a row of the feet (live corners: 83-129 columns, plain
# road: < 30), else peek by rotating the camera toward that side once before calling the end.
HIDDEN_CORNER_MIN_COLS: int = 50
HIDDEN_CORNER_MIN_DY: int = -110
HIDDEN_CORNER_MAX_DY: int = 70
HIDDEN_CORNER_ROW_TOL_PX: float = 25.0
# Right after a corner the old leg still shows on the back side within the hidden-corner band.
HIDDEN_BACK_MIN_PROGRESS_PX: float = 200.0
PEEK_SIDE_MIN_COLS: int = 20
# Crown share of the wide side box (`ox+75..ox+360`, `oy-150..oy+180`) that is worth a last look that way.
PEEK_SIDE_BOX_CANOPY_MIN: float = 0.15
# Canopy probes: a few blind steps; more while the road is known to go on under the canopy.
CANOPY_PROBE_MAX: int = 3
CANOPY_PROBE_KNOWN_MAX: int = 7
PROBE_FAR_ROAD_MIN_PX: int = 150
LEG_CONFIRMED_PROBE_PX: float = 400.0
PEEK_AHEAD_MIN_PX: int = 400
PEEK_FAR_MIN_PX: int = 1200
# A stalled walk (a trunk corner catching the body) trims toward the road column from this offset on.
STALL_TRIM_MIN_PX: float = 4.0
LATERAL_TRIM_GAIN: float = 0.8
LATERAL_TRIM_MAX_S: float = 0.26
LATERAL_TRIM_MIN_S: float = 0.08
GROUND_FORESHORTEN: float = 0.75
CHOP_MEMORY_MATCH_PX: float = 55.0
CHOP_MEMORY_ANCHOR_PX: float = 80.0
CHOP_MEMORY_FORGET_AHEAD_DY: float = -320.0
CHOP_MEMORY_FORGET_DY: float = 600.0
MEMORY_RAIL_SHIFT_MIN_PX: float = 12.0
MEMORY_RAIL_SHIFT_MAX_PX: float = 150.0
OFF_ROAD_MAX_RECOVERIES: int = 3


@dataclass
class _ChopMemory:
    """A chopped tile tracked by its on-screen offset from the feet (`pred_dx`, `pred_dy`).

    Tracking the full 2D position (not just road side) keeps a chopped spur remembered even if the
    character drifts sideways onto it, so it is never chopped twice as a "tile under the feet".
    """

    pred_dx: float
    pred_dy: float


def _track_chop_memories(
    memories: list[_ChopMemory],
    tiles: list[ForwardChopTile],
    progress_px: float,
) -> list[ForwardChopTile]:
    """Re-anchor every chopped-tile memory onto its live tile and return only never-chopped tiles.

    Each memory predicts its tile's new position from estimated forward progress and absorbs the nearest
    tile within `CHOP_MEMORY_MATCH_PX`; distinct chop tiles are always >= ~100 px apart.
    """
    absorbed: set[int] = set()
    kept: list[_ChopMemory] = []
    for mem in memories:
        expect_dx = mem.pred_dx
        expect_dy = mem.pred_dy + float(progress_px)
        best_idx: int | None = None
        best_err = CHOP_MEMORY_MATCH_PX
        for idx, tile in enumerate(tiles):
            if idx in absorbed:
                continue
            err = math.hypot(tile.dx - expect_dx, tile.dy - expect_dy)
            if err <= best_err:
                best_idx, best_err = idx, err
        if best_idx is not None:
            mem.pred_dx = tiles[best_idx].dx
            mem.pred_dy = tiles[best_idx].dy
            absorbed.add(best_idx)
        else:
            mem.pred_dy = expect_dy
        if CHOP_MEMORY_FORGET_AHEAD_DY <= mem.pred_dy <= CHOP_MEMORY_FORGET_DY:
            kept.append(mem)
    memories[:] = kept
    return [tile for idx, tile in enumerate(tiles) if idx not in absorbed]


def _end_peek_sides(
    grid: TileGridSnapshot,
    view: ForwardView,
    vis: CardinalViewVisibility,
    *,
    skip_side: str | None = None,
) -> list[str]:
    """Sides worth one camera turn before calling the route end, most promising first.

    A side qualifies by canopy on its neighbor cell, by crowns in the wider side box (12-11 run: the corner
    leg ran under a tree standing north-east of the feet, off the one-cell corridor), or by road showing
    further out on that side.
    """
    side_box = {"west": vis.west_canopy_ratio, "east": vis.east_canopy_ratio}
    sides = [
        d for d in ("west", "east")
        if d != skip_side
        and (
            grid.neighbors[d].canopy_ratio >= CANOPY_OCCLUSION_MIN_RATIO
            or side_box[d] >= PEEK_SIDE_BOX_CANOPY_MIN
            or view.side_far_cols(d) >= PEEK_SIDE_MIN_COLS
        )
    ]
    return sorted(
        sides,
        key=lambda d: (-view.side_far_cols(d), -max(grid.neighbors[d].canopy_ratio, side_box[d])),
    )


def _rotate_chop_memories(memories: list[_ChopMemory], quarter_turns: int) -> None:
    """Re-map chopped-tile memories into the new screen frame after a `k * 90 deg` camera turn at a corner.

    `+1` rotates the ground counter-clockwise on screen (`East -> North`), `-1` clockwise (`West -> North`).
    This keeps the inside-corner tile (adjacent to both legs) from being chopped again on the new leg.
    """
    k = int(quarter_turns)
    out: list[_ChopMemory] = []
    for mem in memories:
        gx = mem.pred_dx
        gy = mem.pred_dy / GROUND_FORESHORTEN
        for _ in range(abs(k)):
            gx, gy = (gy, -gx) if k > 0 else (-gy, gx)
        pred_dy = gy * GROUND_FORESHORTEN
        if abs(gx) <= 260.0 and CHOP_MEMORY_FORGET_AHEAD_DY <= pred_dy <= CHOP_MEMORY_FORGET_DY:
            out.append(_ChopMemory(pred_dx=gx, pred_dy=pred_dy))
    memories[:] = out


# Reads one frame into a view with `rail_x`, `tiles` and `side_tiles()`: `ForwardView` on tile-color routes,
# `LineRouteView` on white-line routes.
class RouteView(Protocol):
    """What the shared stepping helpers read from a view, whichever route style produced it."""

    @property
    def rail_x(self) -> float | None: ...

    @property
    def tiles(self) -> tuple[ForwardChopTile, ...]: ...

    def side_tiles(self) -> list[ForwardChopTile]: ...


RouteObserver = Callable[[Frame], RouteView]


def _route_observer(
    preset: TilePreset | None,
    calibration: TileLabCalibration | None,
    observe: RouteObserver | None,
) -> RouteObserver:
    if observe is not None:
        return observe
    return lambda frame: observe_forward_view(frame, preset=preset, calibration=calibration)


def _capture_settled_view(
    runtime: Runtime,
    preset: TilePreset | None,
    calibration: TileLabCalibration | None,
    *,
    max_polls: int = 3,
    observe: RouteObserver | None = None,
) -> tuple[Frame, RouteView] | None:
    """Capture until the road column stops moving on screen; returns `(frame, view)`.

    Right after a pickup the game may still be auto-walking the character toward the dropped log, and a
    key release keeps it gliding for ~0.1 s: an offset measured mid-motion is stale by ~20-50 px.
    `observe` reads a frame instead of the tile colors (white-line routes).
    """
    obs = _route_observer(preset, calibration, observe)
    frame = runtime.capture()
    if frame is None:
        return None
    view = obs(frame)
    for _ in range(max(0, int(max_polls) - 1)):
        if view.rail_x is None or runtime.stopped:
            break
        runtime.sleep(SETTLE_POLL_S)
        nxt = runtime.capture()
        if nxt is None:
            break
        nview = obs(nxt)
        if nview.rail_x is None:
            break
        still = abs(nview.rail_x - view.rail_x) <= SETTLE_STILL_PX
        frame, view = nxt, nview
        if still:
            break
    return (frame, view)


def _recenter_on_rail(
    runtime: Runtime,
    adapter: ForegroundInput,
    preset: TilePreset | None,
    calibration: TileLabCalibration | None,
    *,
    min_offset_px: float = RECENTER_MIN_OFFSET_PX,
    max_pulses: int = 2,
    first_turn_s: float = 0.0,
    log_tag: str | None = None,
    observe: RouteObserver | None = None,
) -> tuple[float | None, str | None]:
    """Bring the feet back next to the road column only when clearly off it, with coarse standing taps.

    A tap of `t` s moves ~`25 + 300 t` px (see `STAND_LATERAL_GLIDE_PX`); `first_turn_s` is added to the
    first tap when the character is known to face away from the road (e.g. right after a side chop). At
    most `max_pulses` taps, all in the same direction: once past the column it stops (a reversal tap mostly
    turns in place, which made the old closed loop oscillate). Offsets up to `min_offset_px` are left to
    the walking trim.

    Returns the last measured `rail_x` (`None` if the road column was never seen), so callers can measure
    how far the ground moved on screen and keep chopped-tile memories aligned, and the side the taps
    walked toward (`'west'` / `'east'`, `None` without a tap), i.e. the facing afterwards.
    """
    ox, _ = PLAYER_TILE_CENTER_XY
    settled = _capture_settled_view(runtime, preset, calibration, max_polls=2, observe=observe)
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
            break  # Overshot past the column: never chase it with a reversal tap.
        turn = float(first_turn_s) if first_right is None else 0.0
        first_right = rdx > 0.0
        key = "right" if first_right else "left"
        dur = turn + max(0.05, min(0.25, (abs(rdx) - STAND_LATERAL_GLIDE_PX) / STAND_LATERAL_PX_PER_S))
        _hold_binding_timed(adapter, key, dur)
        trail.append(f"{'D' if first_right else 'A'}{dur:.2f}")
        runtime.sleep(0.10)
        settled = _capture_settled_view(runtime, preset, calibration, max_polls=2, observe=observe)
        if settled is None or settled[1].rail_x is None:
            break
        rail = float(settled[1].rail_x)
        trail.append(f"{rail - float(ox):+.0f}")
    if log_tag and len(trail) > 1:
        runtime.log(f"{log_tag}回正 rail: {' → '.join(trail)}", detail=True)
    moved = None if first_right is None else ("east" if first_right else "west")
    return (rail, moved)


def _measure_forward_progress(
    prev_tiles: tuple[ForwardChopTile, ...] | list[ForwardChopTile],
    tiles: list[ForwardChopTile],
    rail_shift_dx: float,
    expect_px: float,
) -> float | None:
    """Median on-screen forward travel of chop tiles seen both before and after one walk step.

    Tile rows are >= ~150 px apart on screen, so a match within `0.35x..2.4x` of the expected travel
    (same column after the road-column shift) is the same tile.
    """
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


class _OnScreenTile(Protocol):
    pred_dx: float
    pred_dy: float


def _shift_chop_memories(memories: Iterable[_OnScreenTile], shift_dx: float, shift_dy: float = 0.0) -> None:
    """Move every chopped-tile memory by a measured on-screen ground shift (`px`)."""
    for mem in memories:
        mem.pred_dx += float(shift_dx)
        mem.pred_dy += float(shift_dy)


def _memory_match_score(
    memories: list[_ChopMemory],
    tiles: list[ForwardChopTile],
    progress_px: float,
    shift_dx: float,
) -> tuple[int, float]:
    """`(matched memories, -total error)` if every memory moved by `shift_dx` (higher is better)."""
    matched, total_err = 0, 0.0
    for mem in memories:
        ex, ey = mem.pred_dx + shift_dx, mem.pred_dy + float(progress_px)
        errs = [math.hypot(t.dx - ex, t.dy - ey) for t in tiles]
        best = min(errs) if errs else math.inf
        if best <= CHOP_MEMORY_MATCH_PX:
            matched += 1
            total_err += best
    return matched, -total_err


def _follow_road_shift(
    memories: list[_ChopMemory],
    tiles: list[ForwardChopTile],
    progress_px: float,
    rail_shift_dx: float,
) -> bool:
    """Move memories with the road column when the character slid sideways between two loop frames.

    Live 21:00 run: at the road tip `W` pushed into a trunk and the game slid the character ~80 px
    sideways; the chopped spur no longer matched its memory and was chopped a second time. The road
    column (`rail_x`) moves on screen exactly as far as the ground does, so the memories follow it,
    unless the visible chop tiles fit the unshifted memories better (a misread rail).
    """
    if not memories or abs(rail_shift_dx) < MEMORY_RAIL_SHIFT_MIN_PX or abs(rail_shift_dx) > MEMORY_RAIL_SHIFT_MAX_PX:
        return False
    if tiles and _memory_match_score(memories, tiles, progress_px, rail_shift_dx) <= _memory_match_score(
        memories, tiles, progress_px, 0.0
    ):
        return False
    _shift_chop_memories(memories, rail_shift_dx)
    return True


def _locate_chopped_tile(
    runtime: Runtime,
    preset: TilePreset | None,
    calibration: TileLabCalibration | None,
    expect_dx: float,
    expect_dy: float,
    observe: RouteObserver | None = None,
) -> ForwardChopTile | None:
    """Find the just-chopped tile live on screen, after the character is back on the road.

    Swinging and the `F` pickup can auto-walk the character toward the tree / dropped log, so the offset
    measured before chopping may be stale by most of a tile. The nearest chop tile within
    `CHOP_MEMORY_ANCHOR_PX` of the expected offset is the one just chopped (distinct tiles are >= ~100 px
    apart). Returns `None` when it is not visible (canopy / sprite).
    """
    frame = runtime.capture()
    if frame is None:
        return None
    view = _route_observer(preset, calibration, observe)(frame)
    best: ForwardChopTile | None = None
    best_err = CHOP_MEMORY_ANCHOR_PX
    for tile in view.tiles:
        err = math.hypot(tile.dx - expect_dx, tile.dy - expect_dy)
        if err <= best_err:
            best, best_err = tile, err
    return best


def _select_ready_side_tile(
    tiles: list[ForwardChopTile],
) -> tuple[ForwardChopTile | None, float | None]:
    """Return `(ready_side_tile, nearest_approaching_dy)` among never-chopped side spurs (`A` / `D`).

    A tile is ready on the current row (`-24 <= dy <= +70`; slightly-passed tiles get a short `S` fix-up).
    """
    ready: ForwardChopTile | None = None
    approach_dy: float | None = None
    for tile in tiles:
        if tile.side not in ("west", "east"):
            continue
        if -SIDE_READY_DY_PX <= tile.dy <= SIDE_READY_BEHIND_DY_PX:
            if ready is None or abs(tile.dy) < abs(ready.dy):
                ready = tile
        elif -SIDE_APPROACH_DY_PX <= tile.dy < -SIDE_READY_DY_PX:
            if approach_dy is None or tile.dy > approach_dy:
                approach_dy = tile.dy
    return (ready, approach_dy)


def _execute_side_spur_chop_transaction(
    runtime: Runtime,
    adapter: ForegroundInput,
    vision: TreeChoppingVision,
    food_vision: FoodVision,
    pickup_detector: PickupDetector | None,
    dialogue_detector: DialogueDetector | None,
    *,
    preset: TilePreset | None,
    calibration: TileLabCalibration | None,
    initial_tile: ForwardChopTile,
    initial_frame: Frame,
    chop_hits: int,
    chop_interval_s: float,
    pickup_hold_s: float | None,
    auto_eat: bool,
    walk_speed_px_s: float = WALK_SPEED_INIT_PX_S,
    chop_hold_s: float = 0.0,
    refresh_first: bool = False,
    facing_side: str | None = None,
    observe: RouteObserver | None = None,
    line_observe: RouteObserver | None = None,
) -> tuple[str, int, float, float]:
    """Side-spur transaction ("进站挥斧"): align the row (`y`) -> step onto the task tile toward the trunk
    (`A`/`D`) -> chop + hold `F`. The caller walks back onto the road afterwards.

    `refresh_first`: the loop frame came right after a walk step (mid-glide), so re-locate the spur once
    the feet have stopped before deciding on any row correction. `facing_side`: the side the last standing
    `A`/`D` walked toward (`None` after walking `W`): a step the other way first turns in place.

    Returns `(outcome, food_eaten_delta, chopped_tile_dx, chopped_tile_dy)` measured before chopping.
    """
    ox, oy = PLAYER_TILE_CENTER_XY
    obs = _route_observer(preset, calibration, observe)
    line_obs = obs if line_observe is None else line_observe
    side = initial_tile.side
    tile = initial_tile
    curr = initial_frame
    view = obs(curr)
    if refresh_first:
        runtime.sleep(0.08)
        settled = _capture_settled_view(runtime, preset, calibration, max_polls=2, observe=observe)
        if settled is not None:
            cands = [t for t in settled[1].side_tiles() if t.side == side and abs(t.dy - tile.dy) <= 60.0]
            if cands:
                curr, view = settled
                tile = min(cands, key=lambda t: abs(t.dy - initial_tile.dy))

    # 1. Align the row (`y`) with the side spur: a short `W` if it is still ahead, a longer `S` (it starts
    #    with a turn in place) only if the spur is clearly behind the feet. Measure after the glide stops.
    walk_v = max(WALK_SPEED_MIN_PX_S, float(walk_speed_px_s))
    align_trail: list[str] = []
    for _ in range(3):
        if runtime.stopped:
            return ("stopped", 0, tile.dx, tile.dy)
        align_trail.append(f"{tile.dy:+.0f}")
        if -ROW_ALIGN_AHEAD_TOL_PX <= tile.dy <= ROW_ALIGN_BEHIND_TOL_PX:
            break
        if tile.dy < 0.0:
            dur = max(0.08, min(0.22, WALK_DEAD_S + max(0.0, abs(tile.dy) - STAND_W_TAP_MIN_PX) / walk_v))
            _hold_binding_timed(adapter, "forward", dur)
            expect_dy = tile.dy + STAND_W_TAP_MIN_PX + walk_v * max(0.0, dur - WALK_DEAD_S)
            align_trail.append(f"W{dur:.2f}")
            facing_side = None
        else:
            dur = max(0.14, min(0.45, BACKWARD_TURN_S + (tile.dy - 6.0) / walk_v))
            _hold_binding_timed(adapter, "backward", dur)
            expect_dy = tile.dy - walk_v * max(0.0, dur - BACKWARD_TURN_S)
            align_trail.append(f"S{dur:.2f}")
            facing_side = None
        runtime.sleep(0.05)
        settled = _capture_settled_view(runtime, preset, calibration, observe=observe)
        if settled is None:
            break
        curr, view = settled
        cands = [t for t in view.side_tiles() if t.side == side and abs(t.dy - expect_dy) <= 60.0]
        if not cands:
            break
        tile = min(cands, key=lambda t: abs(t.dy - expect_dy))
    if len(align_trail) > 1:
        runtime.log(f"砍树前对行 dy: {' → '.join(align_trail)}", detail=True)

    chopped_dx, chopped_dy = tile.dx, tile.dy
    _save_trace_snapshot("02_last_chop", curr)

    # 2. "进站": walk sideways onto the task tile, toward the trunk (which stops the walk and is faced
    #    afterwards). The tile center is `|tile.dx|` px away; a tap moves ~25 px + 300 px/s.
    key = DIR_TO_KEY_NAME[side]
    key_zh = "A" if side == "west" else "D"
    turn = REVERSE_TURN_S if facing_side in ("west", "east") and facing_side != side else 0.0
    dur = turn + max(0.0, abs(tile.dx) - STAND_LATERAL_GLIDE_PX) / STAND_LATERAL_PX_PER_S + SPUR_STEP_MARGIN_S
    dur = max(SPUR_STEP_MIN_S, min(SPUR_STEP_MAX_S, dur))
    step_trail = [f"{key_zh}{dur:.2f}"]
    _hold_binding_timed(adapter, key, dur)
    stepped_off: float | None = None
    for attempt in range(2):
        if runtime.stopped:
            return ("stopped", 0, tile.dx, tile.dy)
        runtime.sleep(SPUR_STEP_SETTLE_S)
        stepped = runtime.capture()
        if stepped is None:
            break
        curr = stepped
        sv = line_obs(stepped)
        stepped_off = None
        if sv.rail_x is None:
            break
        # Feet offset from the road column toward the tree; ~`SPUR_TILE_OFFSET_PX` on the tile.
        off = (sv.rail_x - float(ox)) if side == "west" else (float(ox) - sv.rail_x)
        stepped_off = off
        step_trail.append(f"离路{off:.0f}px")
        if off >= SPUR_ON_TILE_MIN_PX or attempt == 1:
            break
        extra = (SPUR_TILE_OFFSET_PX - off - STAND_LATERAL_GLIDE_PX) / STAND_LATERAL_PX_PER_S + 0.06
        extra = max(0.06, min(0.25, extra))
        _hold_binding_timed(adapter, key, extra)
        step_trail.append(f"{key_zh}{extra:.2f}")
    runtime.log(f"进站 {key_zh}: 砖 dx {tile.dx:+.0f} dy {tile.dy:+.0f} → {' → '.join(step_trail)}", detail=True)
    # The chop faces `side` (`forced_tree_dir`): the tile grid is only read on tile-color routes.
    on_grid = analyze_tile_grid(curr, preset=preset, calibration=calibration) if observe is None else None

    def _carried_past_tile(frame: Frame) -> bool:
        # Without a trusted on-tile reading (road lost, or found on the wrong side) there is nothing to compare.
        if stepped_off is None or stepped_off < SPUR_ON_TILE_MIN_PX:
            return False
        sv = line_obs(frame)
        if sv.rail_x is None:
            return False  # Road not found: no evidence either way, keep chopping.
        off = (sv.rail_x - float(ox)) if side == "west" else (float(ox) - sv.rail_x)
        if off < EMPTY_SPUR_OFF_PX or off - stepped_off < EMPTY_SPUR_GAIN_PX:
            return False
        runtime.log(f"挥斧后离路 {stepped_off:.0f} → {off:.0f}px，没有树干挡住。", detail=True)
        return True

    outcome, eaten_delta, _ = _execute_chop_and_pickup(
        runtime,
        adapter,
        vision,
        food_vision,
        pickup_detector,
        dialogue_detector,
        ref_frame=curr,
        grid=on_grid,
        preset=preset,
        forced_tree_dir=side,
        already_facing_tree=True,
        chop_hits=chop_hits,
        chop_interval_s=chop_interval_s,
        pickup_hold_s=pickup_hold_s,
        auto_eat=auto_eat,
        empty_tile_probe=_carried_past_tile,
        chop_hold_s=chop_hold_s,
    )
    return (outcome, eaten_delta, chopped_dx, chopped_dy)


def _log_stopped_summary(runtime: Runtime, trees_chopped: int) -> None:
    runtime.log(f"自动砍树已停止（共完成 {trees_chopped} 处砍树点）。", after_stop=True)


def _steps_without_tree_stop(
    runtime: Runtime, budget: int, trees_chopped: int, grid_steps: int, food_eaten: int
) -> TreeChoppingResult:
    """End a run that walked `budget` steps in a row without a tree coming down (`DEFAULT_MAX_STEPS_WITHOUT_TREE`)."""
    runtime.log(
        f"连续 {budget} 步没有砍到树，自动砍树停止（共完成 {trees_chopped} 处砍树点）。"
        "请检查角色是否走偏了路线，或路线是否首尾相连成环。"
    )
    return TreeChoppingResult(False, trees_chopped, grid_steps, food_eaten, "steps_without_tree")


def run_tree_chopping_loop(
    runtime: Runtime,
    adapter: ForegroundInput,
    vision: TreeChoppingVision,
    *,
    route_style: str = ROUTE_STYLE_TILES,
    **kwargs: Any,
) -> TreeChoppingResult:
    """Run one auto tree-chopping route; a manual stop always ends as `stopped`, never as success.

    `route_style`: `"line"` follows the 绿茵场 white line on 耕种土路 (`action/tree_chopping_line_route.py`; with
    `line_walk="side"` sideways, every tree on the `tree_side` side: `action/tree_chopping_side.py`), `"tiles"` the colored
    road tiles (`tile_preset`).

    Stopping can also surface inside a step as an ordinary-looking outcome (an eat cut short reads as
    "no stamina", a capture as an empty frame), so the final result is re-checked against the stop flag.
    """
    if route_style == ROUTE_STYLE_LINE:
        kwargs.pop("tile_preset", None)
        line_walk = str(kwargs.pop("line_walk", None) or "forward").strip().lower()
        tree_side = kwargs.pop("tree_side", "left")
        if line_walk == "side":
            from .tree_chopping_side import run_side_route

            result = run_side_route(runtime, adapter, vision, tree_side=tree_side, **kwargs)
        else:
            from .tree_chopping_line_route import run_line_route

            result = run_line_route(runtime, adapter, vision, **kwargs)
    else:
        result = _run_tree_chopping_route(runtime, adapter, vision, **kwargs)
    if runtime.stopped:
        _log_stopped_summary(runtime, result.trees_chopped)
        return TreeChoppingResult(False, result.trees_chopped, result.grid_steps, result.food_eaten, "stopped")
    return result


def _run_tree_chopping_route(
    runtime: Runtime,
    adapter: ForegroundInput,
    vision: TreeChoppingVision,
    *,
    tile_preset: str | TilePreset | Mapping[str, Any] | None = DEFAULT_TILE_PRESET_NAME,
    chop_hits: int = DEFAULT_CHOP_HITS,
    chop_interval_s: float = DEFAULT_CHOP_INTERVAL_S,
    chop_hold_s: float = 0.0,
    pickup_hold_s: float | None = DEFAULT_PICKUP_HOLD_S,
    pickup_on_move: bool = False,
    walk_step_s: float = DEFAULT_WALK_STEP_S,
    auto_eat: bool = True,
    align_camera: bool = True,
    max_trees: int = DEFAULT_MAX_TREES,
    max_steps_without_tree: int = DEFAULT_MAX_STEPS_WITHOUT_TREE,
    food_vision: FoodVision | None = None,
    pickup_detector: PickupDetector | None = None,
    dialogue_detector: DialogueDetector | None = None,
    reconnect_guard: NetworkReconnectGuard | None = None,
) -> TreeChoppingResult:
    """Road-vertical (`W` = forward) state machine with `A`/`D` side-spur chopping and corner camera sync."""
    preset = resolve_tile_preset(tile_preset)
    f_vision = (
        FoodVision(runtime=runtime)
        if food_vision is None
        else food_vision
    )
    scale_fn = lambda: getattr(runtime, "capture_horizontal_scale", 1.0)  # noqa: E731
    p_detector = pickup_detector
    if p_detector is None and pickup_hold_s is not None:
        p_detector = PickupDetector(horizontal_scale_fn=scale_fn)
    d_detector = (
        DialogueDetector(
            horizontal_scale_fn=scale_fn,
            vertical_scale_fn=lambda: getattr(runtime, "capture_vertical_scale", 1.0),
        ) if dialogue_detector is None else dialogue_detector
    )
    net_guard = NetworkReconnectGuard() if reconnect_guard is None else reconnect_guard

    trees_chopped = 0
    grid_steps = 0
    food_eaten = 0
    yaw_cal = YawSensitivity()

    try:
        # 1. Auto-equip axe via Tab radial wheel if needed.
        if not ensure_axe_equipped(runtime, adapter, vision):
            return TreeChoppingResult(False, 0, 0, 0, "axe_equip_failed")

        # 2. Switch to calm walking mode and push camera pitch to maximum top-down.
        init_frame = runtime.capture()
        _ensure_walk_mode(runtime, adapter, init_frame)
        if align_camera:
            _pitch_to_top_down(runtime, adapter, steps=7, dy_step=200)

        pre_align_frame = runtime.capture()
        if pre_align_frame is None:
            runtime.log("未获取到游戏画面，自动砍树停止。")
            return TreeChoppingResult(False, 0, 0, 0, "empty_frame")
        _save_trace_snapshot("00_start", pre_align_frame)

        calibration = calibrate_path_lab_anchor(pre_align_frame, preset=preset)

        # 3. If hidden under a foreground tree canopy at startup, swing ±90 deg first.
        if not any_tile_near_player(pre_align_frame, preset=preset, calibration=calibration):
            init_vis = evaluate_view_visibility(pre_align_frame, preset=preset, calibration=calibration)
            if align_camera and (
                init_vis.foreground_canopy_ratio >= 0.16 or init_vis.center_canopy_ratio >= 0.20
            ):
                q_try = preferred_quarter_turn_for_open_foreground(init_vis)
                _rotate_camera_quarter_turn(
                    runtime, adapter, preset, q_try, calibration=calibration, yaw_calibration=yaw_cal
                )
                retry_f = runtime.capture()
                if retry_f is not None:
                    pre_align_frame = retry_f
                    calibration = calibrate_path_lab_anchor(pre_align_frame, preset=preset) or calibration

        if not any_tile_near_player(pre_align_frame, preset=preset, calibration=calibration):
            runtime.log(
                f"未在角色脚下或周围检测到地砖（当前配色：{preset.label_zh}），"
                "请站在路线起点地砖上启动。"
            )
            return TreeChoppingResult(False, 0, 0, 0, "no_start_tile")

        # 4. Snap camera yaw to the tile grid and orient so the main road runs UP the screen (`W` = forward).
        if align_camera:
            skew = _align_camera_grid_yaw(
                runtime, adapter, preset, max_iters=7, calibration=calibration, yaw_calibration=yaw_cal
            )
            aligned_f = runtime.capture()
            if aligned_f is not None:
                calibration = _refresh_calibration(aligned_f, preset, calibration, road_column=False)
                q_orient = choose_forward_quarter_turns(
                    analyze_tile_grid(aligned_f, preset=preset, calibration=calibration),
                    observe_forward_view(aligned_f, preset=preset, calibration=calibration),
                )
                if q_orient != 0:
                    skew = _rotate_camera_quarter_turn(
                        runtime,
                        adapter,
                        preset,
                        q_orient,
                        calibration=calibration,
                        yaw_calibration=yaw_cal,
                    )
                    re_f = runtime.capture()
                    if re_f is not None:
                        aligned_f = re_f
                        calibration = _refresh_calibration(aligned_f, preset, calibration)
                    runtime.log("已自动将镜头旋转至『主路竖直朝前（W 沿路前进）、砍树点位于左右两侧』方位。", detail=True)
                _save_trace_snapshot("01_aligned", aligned_f)
            if skew is not None:
                runtime.log(f"已锁定俯视视角并按主路地砖基准自动回正镜头（残余倾角 {skew:+.1f}°）。", detail=True)

        runtime.log(
            f"自动砍树已启动（地砖方案：{preset.label_zh}，{chop_plan_zh(chop_hits, chop_interval_s, chop_hold_s)}，"
            f"{pickup_plan_zh(pickup_hold_s)}）。"
        )
        lighting = None if calibration is None else calibration.lighting
        if lighting is not None:
            runtime.log(f"按脚下路面判断当前为{_LIGHTING_LABELS.get(lighting, lighting)}光照，本次运行沿用此配色。", detail=True)

        memories: list[_ChopMemory] = []
        loop_idx = 0
        _reset_trace_sequence()
        ahead_target_dy: float | None = None
        pending_progress_px = 0.0
        progress_since_corner = 999.0
        back_dir = "south"
        inline_done = False
        inline_progress = 0.0
        end_confirm_streak = 0
        canopy_probe_count = 0
        stall_streak = 0
        off_road_recoveries = 0
        prev_rail_x: float | None = None
        prev_walk_frame: Frame | None = None
        # Forward walk speed `v` (see `WALK_DEAD_S`), re-measured from tiles across consecutive cruise steps.
        fwd_speed = WALK_SPEED_INIT_PX_S
        speed_probe: tuple[float, tuple[ForwardChopTile, ...], float | None] | None = None
        walk_chain = 0
        lateral_facing: str | None = None  # Side the last standing `A`/`D` walked toward.
        trees_at_yaw_check = 0
        peek_step = -1
        # Canopy probes walk forward blind; if they find no road they are walked back (once per road end).
        probe_walk_s = 0.0
        canopy_probe_blocked = False
        # Road known to continue under the canopy ahead: seen further up during the probes, or the leg was
        # found by its far part (hidden corner / camera peek). Then the probes go on instead of walking back.
        probe_saw_road = False
        leg_confirmed = False
        ox, oy = PLAYER_TILE_CENTER_XY
        step_budget = max(1, int(max_steps_without_tree))
        last_tree_step = 0  # `grid_steps` when the last tree came down: the step budget counts from there.
        tree_cap = max(0, int(max_trees))

        def _finish_tree(outcome: str) -> TreeChoppingResult | None:
            if outcome == "vitality_exhausted":
                runtime.log(f"检测到「联机生机值已耗尽」提示，自动砍树安全停止（共完成 {trees_chopped} 处砍树点）。")
                return TreeChoppingResult(True, trees_chopped, grid_steps, food_eaten, "vitality_exhausted")
            if tree_cap > 0 and trees_chopped >= tree_cap:
                runtime.log(f"已达到设定砍树上限（{trees_chopped} 处），自动砍树完成。")
                return TreeChoppingResult(True, trees_chopped, grid_steps, food_eaten, "max_trees_reached")
            return None

        while grid_steps - last_tree_step < step_budget and not runtime.stopped:
            t_loop = time.perf_counter()
            # Only a walk step (branch C) re-arms these; every other action breaks the walking chain.
            probe, speed_probe = speed_probe, None
            chain_before, walk_chain = walk_chain, 0
            frame = runtime.capture()
            if frame is None:
                return TreeChoppingResult(False, trees_chopped, grid_steps, food_eaten, "empty_frame")

            rec_res = net_guard.check_and_recover(
                runtime,
                frame,
                adapter=adapter,
                require_visual_hint=True,
            )
            match rec_res:
                case NetworkOk():
                    pass
                case NetworkRecovered():
                    if align_camera:
                        _pitch_to_top_down(runtime, adapter, steps=4, dy_step=180)
                        _align_camera_grid_yaw(
                            runtime, adapter, preset, max_iters=4, calibration=calibration, yaw_calibration=yaw_cal
                        )
                    prev_walk_frame = None
                    prev_rail_x = None
                    continue
                case NetworkFatal() | NetworkStopped():
                    return TreeChoppingResult(False, trees_chopped, grid_steps, food_eaten, "network_disconnected")
                case _ as unreachable:
                    assert_never(unreachable)

            if (
                vision.tool_tab_ready
                and not vision.is_tool_visible(frame, runtime=runtime)
                and callable(getattr(runtime, "ocr", None))
            ):
                cleared, refreshed = dismiss_fishing_blocking_popup(runtime, frame)
                if cleared and refreshed is not None:
                    frame = refreshed

            if _has_vitality_exhausted_toast(runtime, frame):
                runtime.log(f"检测到「联机生机值已耗尽」提示，自动砍树安全停止（共完成 {trees_chopped} 处砍树点）。")
                return TreeChoppingResult(True, trees_chopped, grid_steps, food_eaten, "vitality_exhausted")

            ok_stam, eaten_now, frame = _ensure_stamina(
                runtime,
                adapter,
                vision,
                f_vision,
                frame,
                auto_eat=auto_eat,
                dialogue_detector=d_detector,
            )
            food_eaten += eaten_now
            if not ok_stam:
                return TreeChoppingResult.stamina_stop(f_vision, trees_chopped, grid_steps, food_eaten)
            if frame is None:
                continue

            if pickup_on_move and chain_before and not eaten_now:
                pickup_on_walk_frame(runtime, adapter, p_detector, frame)

            # Stalled walk step -> no real forward progress happened.
            if prev_walk_frame is not None:
                if _frame_ground_mad(prev_walk_frame, frame) < STALL_MOTION_MAD_MIN:
                    pending_progress_px = 0.0
                    stall_streak += 1
                else:
                    stall_streak = 0
            prev_walk_frame = None

            if grid_steps > 0 and grid_steps % 6 == 0:
                cal_rail = observe_forward_view(frame, preset=preset, calibration=calibration).rail_x
                # Only re-sample while standing on the road column, never off it.
                if cal_rail is not None and abs(cal_rail - float(ox)) <= RAIL_OFF_ROAD_PX:
                    calibration = _refresh_calibration(frame, preset, calibration, rail_x=cal_rail)

            grid = analyze_tile_grid(frame, preset=preset, calibration=calibration)
            view = observe_forward_view(frame, preset=preset, calibration=calibration)
            # The game camera also turns by itself (live 01:07 run: ~20 deg right after a tree fell, and once
            # after a plain `W` step), and a skewed view reads as "off the road" / "chop tile under the
            # feet". Re-check the grid yaw every 5 steps, and right away whenever the view looks off.
            view_off = (
                view.rail_x is None
                or abs(view.rail_x - float(ox)) > RAIL_OFF_ROAD_PX
                or grid.center.kind != "path"
                or trees_chopped != trees_at_yaw_check
            )
            if align_camera and ((grid_steps > 0 and grid_steps % 5 == 0) or view_off):
                trees_at_yaw_check = trees_chopped
                drift = estimate_grid_skew_deg(frame, preset=preset, calibration=calibration)
                if drift is not None and abs(drift) > YAW_DRIFT_RETRIM_DEG:
                    runtime.log(f"镜头偏转 {drift:+.1f}°，先按主路地砖回正镜头。", detail=True)
                    _align_camera_grid_yaw(
                        runtime, adapter, preset, max_iters=3, calibration=calibration, yaw_calibration=yaw_cal
                    )
                    prev_rail_x = None
                    refreshed = runtime.capture()
                    if refreshed is not None:
                        frame = refreshed
                        grid = analyze_tile_grid(frame, preset=preset, calibration=calibration)
                        view = observe_forward_view(frame, preset=preset, calibration=calibration)
            # Re-measure the walk speed from chop tiles seen before and after the last cruise step.
            if probe is not None and stall_streak == 0:
                p_dur, p_tiles, p_rail = probe
                p_shift = view.rail_x - p_rail if view.rail_x is not None and p_rail is not None else 0.0
                moved = _measure_forward_progress(p_tiles, list(view.tiles), p_shift, pending_progress_px)
                if moved is not None:
                    sample = moved / max(0.05, p_dur - WALK_DEAD_S)
                    sample = max(WALK_SPEED_MIN_PX_S, min(WALK_SPEED_MAX_PX_S, sample))
                    fwd_speed = (1.0 - WALK_SPEED_EMA) * fwd_speed + WALK_SPEED_EMA * sample
                    pending_progress_px = moved
            # The road column moves on screen exactly as far as the character slid sideways since the last
            # loop frame (trim, trunk collision slide, ...): carry the chopped-tile memories along with it.
            rail_reliable = view.rail_x is not None and progress_since_corner >= 40.0
            rail_followed = 0.0
            if rail_reliable and prev_rail_x is not None:
                d_rail = float(view.rail_x) - prev_rail_x
                if _follow_road_shift(memories, list(view.tiles), pending_progress_px, d_rail):
                    rail_followed = d_rail
            prev_rail_x = float(view.rail_x) if rail_reliable else None
            fresh_tiles = _track_chop_memories(memories, list(view.tiles), pending_progress_px)
            step_progress_px = pending_progress_px
            inline_progress += pending_progress_px
            progress_since_corner += pending_progress_px
            pending_progress_px = 0.0

            # Step trace: one hidden detail line per loop + the matching rolling frame `seq/NNN.jpg`.
            loop_idx += 1
            _save_trace_step(loop_idx, frame)
            nb = grid.neighbors
            runtime.log(
                f"#{loop_idx:03d} 步{grid_steps} 脚下={grid.center.kind}/{path_ratio_under_feet(frame, preset, calibration=calibration):.2f} "
                f"N={_cell_log(nb['north'])} W={_cell_log(nb['west'])} E={_cell_log(nb['east'])} S={_cell_log(nb['south'])} "
                f"rail={'-' if view.rail_x is None else f'{view.rail_x - float(ox):+.0f}'} "
                f"ahead={view.ahead_path_px} far={view.far_ahead_path_px} 转角后={progress_since_corner:.0f} "
                f"新砖={[(t.side, round(t.dx), round(t.dy)) for t in fresh_tiles]} 记忆={len(memories)} "
                f"cal={'-' if calibration is None else (calibration.l_ref, calibration.a_ref, calibration.b_ref, calibration.lighting or '-')} "
                f"速度={fwd_speed:.0f}"
                f"{f' 记忆随路平移={rail_followed:+.0f}' if rail_followed else ''} "
                f"感知={(time.perf_counter() - t_loop) * 1000.0:.0f}ms",
                detail=True,
            )

            # Keep walking onto an inline chop tile seen ahead even after the character sprite hides it.
            ahead_fresh = [t for t in fresh_tiles if t.side == "ahead"]
            if ahead_fresh:
                ahead_target_dy = max(t.dy for t in ahead_fresh)
            elif ahead_target_dy is not None:
                ahead_target_dy = float(ahead_target_dy + step_progress_px)
            if ahead_target_dy is not None and ahead_target_dy > 20.0:
                ahead_target_dy = None

            if inline_done and grid.center.kind != "chop" and inline_progress >= 40.0:
                inline_done = False

            # 0. Off the road (e.g. the game auto-walked us onto a spur / toward a dropped log): get back on
            #    the road column before deciding anything. Otherwise the road beside us reads as a 90-deg
            #    corner, the camera turns the wrong way, and `W` walks off the route.
            off_road = (
                view.rail_x is not None
                and progress_since_corner >= 40.0  # Right after a turn `rail_x` comes from the far band only.
                and abs(view.rail_x - float(ox)) > RAIL_OFF_ROAD_PX
                # Feet still on road pixels -> never pull sideways on `rail_x` alone (branch C fine-trims it),
                # unless they stand on a chop tile beside the road column: that is a side spur (never an
                # inline tile, which continues the road column), so get back on the road before branch A.
                and (
                    path_ratio_under_feet(frame, preset, calibration=calibration) < CENTER_PATH_MIN_RATIO
                    or grid.center.kind == "chop"
                )
            )
            if not off_road:
                off_road_recoveries = 0
            elif off_road_recoveries < OFF_ROAD_MAX_RECOVERIES:
                off_road_recoveries += 1
                runtime.log(
                    f"检测到角色偏离主路 {view.rail_x - float(ox):+.0f}px，先横移回到主路再继续。",
                    detail=True,
                )
                final_rail, moved_side = _recenter_on_rail(
                    runtime, adapter, preset, calibration, min_offset_px=RAIL_OFF_ROAD_PX, log_tag="偏离主路后"
                )
                if moved_side is not None:
                    lateral_facing = moved_side
                if final_rail is not None:
                    _shift_chop_memories(memories, final_rail - view.rail_x)
                prev_rail_x = final_rail
                prev_walk_frame = None
                continue

            # A. Inline chop tile under the feet (route start / route tip) that was never chopped before.
            remembered_under_feet = any(math.hypot(m.pred_dx, m.pred_dy) <= 60.0 for m in memories)
            # A side spur next to the feet can bleed into the center cell (skewed view, falling tree): only an
            # inline tile that also reads as `center` against the road column counts.
            inline_seen = view.rail_x is None or any(t.side == "center" for t in view.tiles)
            if grid.center.kind == "chop" and inline_seen and not inline_done and not remembered_under_feet:
                end_confirm_streak = 0
                grid, centered_frame = _fine_center_on_chop_tile(runtime, adapter, preset, grid)
                active_frame = centered_frame if centered_frame is not None else frame
                _save_trace_snapshot("02_last_chop", active_frame)
                outcome, eaten_chop, tree_dir = _execute_chop_and_pickup(
                    runtime,
                    adapter,
                    vision,
                    f_vision,
                    p_detector,
                    d_detector,
                    ref_frame=active_frame,
                    grid=grid,
                    preset=preset,
                    chop_hits=chop_hits,
                    chop_interval_s=chop_interval_s,
                    chop_hold_s=chop_hold_s,
                    pickup_hold_s=pickup_hold_s,
                    auto_eat=auto_eat,
                )
                food_eaten += eaten_chop
                if outcome == "no_stamina":
                    return TreeChoppingResult.stamina_stop(f_vision, trees_chopped, grid_steps, food_eaten)
                if outcome == "axe_lost":
                    return TreeChoppingResult(False, trees_chopped, grid_steps, food_eaten, "axe_equip_failed")
                if outcome == "stopped":
                    break
                trees_chopped += 1
                report_tree_count(trees_chopped)
                inline_done = True
                inline_progress = 0.0
                ahead_target_dy = None
                prev_walk_frame = None
                prev_rail_x = None  # The new memory is anchored on a post-pickup capture already.
                # Remember the inline tile too, so after a corner turn it is not re-chopped as a side spur.
                # It was centered under the feet before the swing; re-anchor in case the pickup moved us.
                live_inline = _locate_chopped_tile(runtime, preset, calibration, 0.0, 0.0)
                memories.append(
                    _ChopMemory(pred_dx=live_inline.dx, pred_dy=live_inline.dy)
                    if live_inline is not None
                    else _ChopMemory(pred_dx=0.0, pred_dy=0.0)
                )
                last_tree_step = grid_steps
                runtime.log(f"已完成第 {trees_chopped} 处砍树点（朝向 {tree_dir} {chop_done_zh(chop_hits, chop_hold_s, pickup_hold_s)}）。")
                finished = _finish_tree(outcome)
                if finished is not None:
                    return finished
                continue

            # B. Never-chopped side spur on the current row -> step onto it toward the trunk, chop, walk back.
            ready_tile, approach_dy = _select_ready_side_tile(fresh_tiles)
            approaching = approach_dy is not None
            if ready_tile is not None:
                end_confirm_streak = 0
                canopy_probe_count = 0
                outcome, eaten_spur, chopped_dx, chopped_dy = _execute_side_spur_chop_transaction(
                    runtime,
                    adapter,
                    vision,
                    f_vision,
                    p_detector,
                    d_detector,
                    preset=preset,
                    calibration=calibration,
                    initial_tile=ready_tile,
                    initial_frame=frame,
                    chop_hits=chop_hits,
                    chop_interval_s=chop_interval_s,
                    chop_hold_s=chop_hold_s,
                    pickup_hold_s=pickup_hold_s,
                    auto_eat=auto_eat,
                    walk_speed_px_s=fwd_speed,
                    refresh_first=chain_before >= 1,
                    facing_side=None if chain_before >= 1 else lateral_facing,
                )
                food_eaten += eaten_spur
                if outcome == "no_stamina":
                    return TreeChoppingResult.stamina_stop(f_vision, trees_chopped, grid_steps, food_eaten)
                if outcome == "axe_lost":
                    return TreeChoppingResult(False, trees_chopped, grid_steps, food_eaten, "axe_equip_failed")
                if outcome == "stopped":
                    break
                if outcome != "no_tree":
                    trees_chopped += 1
                    report_tree_count(trees_chopped)
                # Walk back from the task tile onto the road column (the character faces the trunk, so the
                # first tap turns around first), then remember the spur at its live offset so it is never
                # chopped again.
                final_rail, moved_side = _recenter_on_rail(
                    runtime, adapter, preset, calibration, first_turn_s=REVERSE_TURN_S, log_tag="砍树后"
                )
                # The pickup auto-walk usually turns the character back toward the road (live 01:07 run): without
                # a walk-back tap the facing is unknown, and a turn allowance on the next step overshot ~50 px.
                lateral_facing = moved_side
                rail_shift = (
                    final_rail - view.rail_x if final_rail is not None and view.rail_x is not None else 0.0
                )
                live_tile = _locate_chopped_tile(
                    runtime, preset, calibration, chopped_dx + rail_shift, chopped_dy
                )
                if live_tile is not None:
                    # Net ground shift since this iteration's frame (row alignment + drift + recenter).
                    _shift_chop_memories(memories, live_tile.dx - ready_tile.dx, live_tile.dy - ready_tile.dy)
                    memories.append(_ChopMemory(pred_dx=live_tile.dx, pred_dy=live_tile.dy))
                else:
                    _shift_chop_memories(memories, rail_shift, chopped_dy - ready_tile.dy)
                    memories.append(_ChopMemory(pred_dx=chopped_dx + rail_shift, pred_dy=chopped_dy))
                prev_rail_x = final_rail
                prev_walk_frame = None
                grid_steps += 1
                side_zh = "左侧 A" if ready_tile.side == "west" else "右侧 D"
                if outcome == "no_tree":
                    runtime.log(f"{side_zh[:2]}这块任务点旁没有树（挥第一斧时角色被带离了主路），已跳过并记住此处。")
                    continue
                last_tree_step = grid_steps
                runtime.log(
                    f"已完成第 {trees_chopped} 处砍树点（{side_zh} 进站{chop_done_zh(chop_hits, chop_hold_s, pickup_hold_s)}）。"
                )
                finished = _finish_tree(outcome)
                if finished is not None:
                    return finished
                continue

            # C. Road continues ahead (or an inline chop tile sits ahead) -> walk `W`.
            north_nb = grid.neighbors["north"]
            side_branch_here = any(grid.neighbors[d].kind == "path" for d in ("west", "east"))
            forward_ok = (
                # On a corner row the corner tile itself still fills the near "road ahead" window (live 10:07:
                # ahead=1430 with N=none, W=path): there only a road tile ahead or road far up counts.
                (view.ahead_path_px >= 200 and not side_branch_here)
                or view.far_ahead_path_px >= 400
                or north_nb.kind == "path"
                # A never-chopped spur ahead sits beside a road tile (unless we stand on a corner branch).
                or (approaching and not side_branch_here)
            )
            ahead_inline = ahead_target_dy is not None and ahead_target_dy < -8.0
            if not forward_ok and north_nb.kind == "chop" and not inline_done:
                end_confirm_streak = 0
                _servo_onto_neighbor_chop_tile(
                    runtime,
                    adapter,
                    preset,
                    "north",
                    grid,
                    walk_step_s=walk_step_s,
                )
                pending_progress_px += 75.0
                grid_steps += 1
                continue

            if forward_ok or ahead_inline:
                end_confirm_streak = 0
                canopy_probe_count = 0
                probe_walk_s = 0.0
                probe_saw_road = False
                # Lateral trim onto the road column, steered while walking (see `_walk_forward_with_trim`).
                trim_key: str | None = None
                trim_s = 0.0
                stalled = stall_streak >= 1
                if (
                    view.rail_x is not None
                    and progress_since_corner >= 40.0
                    and abs(view.rail_x - float(ox)) > (STALL_TRIM_MIN_PX if stalled else TRIM_DEADBAND_PX)
                ):
                    rail_dx = view.rail_x - float(ox)
                    trim_key = "right" if rail_dx > 0.0 else "left"
                    trim_s = min(LATERAL_TRIM_MAX_S, LATERAL_TRIM_GAIN * abs(rail_dx) / LATERAL_STEER_PX_PER_S)
                    if stalled:
                        trim_s = max(trim_s, LATERAL_TRIM_MIN_S)

                # Step sizing: land on the next spur's row (aim a little short: the feet still glide on after
                # the step, and a spur slightly behind the feet is chopped as is), else cruise ~1 cell/step.
                # A first step from a sideways stance (just after a chop) starts with a turn in place.
                dead_s = WALK_DEAD_S if chain_before >= 1 else WALK_DEAD_FROM_REST_S
                if approach_dy is not None:
                    travel = (-approach_dy - 40.0) if approach_dy < -90.0 else (APPROACH_AIM_DY_PX - approach_dy)
                    step_dur = max(0.08, min(CRUISE_STEP_S, dead_s + travel / fwd_speed))
                elif ahead_inline and ahead_target_dy is not None:
                    step_dur = max(0.08, min(0.30, dead_s + (-ahead_target_dy - 4.0) / fwd_speed))
                elif view.far_ahead_path_px >= 400:
                    step_dur = max(float(walk_step_s), CRUISE_STEP_S)
                else:
                    step_dur = float(walk_step_s)

                if stall_streak >= 3 and view.rail_x is not None:
                    rail_dx = view.rail_x - float(ox)
                    if abs(rail_dx) > TRIM_DEADBAND_PX:
                        _hold_binding_timed(
                            adapter,
                            "right" if rail_dx > 0.0 else "left",
                            max(0.07, min(0.13, abs(rail_dx) * LATERAL_S_PER_PX)),
                        )
                    stall_streak = 0

                prev_walk_frame = frame
                walk_chain = chain_before + 1
                if chain_before >= 1 and step_dur >= SPEED_SAMPLE_MIN_STEP_S:
                    speed_probe = (float(step_dur), view.tiles, view.rail_x)
                _walk_forward_with_trim(adapter, step_dur, trim_key, trim_s)
                runtime.sleep(0.05)
                pending_progress_px += fwd_speed * max(0.0, step_dur - dead_s)
                grid_steps += 1
                if align_camera and grid_steps % 10 == 0:
                    _pitch_to_top_down(runtime, adapter, steps=1, dy_step=140)
                continue

            # D. 90-deg corner: road turns left/right at this row -> rotate camera so the new leg runs UP.
            turn_cands = [
                d for d in ("west", "east")
                if grid.neighbors[d].kind == "path"
                and not (d == back_dir and progress_since_corner < 75.0)
            ]
            hidden_turn = False
            if not turn_cands:
                hidden = [
                    d for d in ("west", "east")
                    if view.side_far_cols(d) >= HIDDEN_CORNER_MIN_COLS
                    and HIDDEN_CORNER_MIN_DY <= (view.side_far_dy(d) or 0) <= HIDDEN_CORNER_MAX_DY
                    and not (d == back_dir and progress_since_corner < HIDDEN_BACK_MIN_PROGRESS_PX)
                ]
                if hidden:
                    turn_cands = [max(hidden, key=view.side_far_cols)]
                    hidden_turn = True
            if turn_cands:
                end_confirm_streak = 0
                canopy_probe_count = 0
                probe_walk_s = 0.0
                canopy_probe_blocked = False
                probe_saw_road = False
                leg_confirmed = hidden_turn
                reach = grid.branch_reach_px or {}
                turn_dir = turn_cands[0] if hidden_turn else max(turn_cands, key=lambda d: int(reach.get(d, 0)))
                # Center on the corner row first (a hidden leg: on the road strip seen further out).
                c_view = view
                for _ in range(2):
                    if hidden_turn:
                        hdy = c_view.side_far_dy(turn_dir)
                        if hdy is None or abs(hdy) <= HIDDEN_CORNER_ROW_TOL_PX:
                            break
                        dy_c = float(hdy)
                    else:
                        cxy = grid.neighbors[turn_dir].centroid_xy
                        if cxy is None or abs(cxy[1] - float(oy)) <= 12.0:
                            break
                        dy_c = cxy[1] - float(oy)
                    if dy_c < 0.0:
                        _hold_binding_timed(adapter, "forward", max(0.08, min(0.14, abs(dy_c) / FORWARD_PX_PER_S)))
                    else:
                        back_turn_s = BACKWARD_TURN_S if hidden_turn else 0.0
                        _hold_binding_timed(
                            adapter, "backward", back_turn_s + max(0.05, min(0.12, abs(dy_c) / FORWARD_PX_PER_S))
                        )
                    runtime.sleep(0.05)
                    c_frame = runtime.capture()
                    if c_frame is None:
                        break
                    grid = analyze_tile_grid(c_frame, preset=preset, calibration=calibration)
                    if hidden_turn:
                        c_view = observe_forward_view(c_frame, preset=preset, calibration=calibration)

                q_corner = 1 if turn_dir == "east" else -1
                _rotate_camera_quarter_turn(
                    runtime, adapter, preset, q_corner, calibration=calibration, yaw_calibration=yaw_cal
                )
                _rotate_chop_memories(memories, q_corner)
                ahead_target_dy = None
                back_dir = rotate_cardinal_dir("south", q_corner) or "south"
                progress_since_corner = 0.0
                prev_rail_x = None
                post_turn_f = runtime.capture()
                calibration = _refresh_calibration(post_turn_f, preset, calibration)
                grid_steps += 1
                runtime.log(
                    f"主路到达 90° 转角（向{'右' if turn_dir == 'east' else '左'}转"
                    f"{'，拐角被树冠遮住、按远处露出的路判定' if hidden_turn else ''}），已同步旋转镜头保持主路竖直朝前。",
                    detail=True,
                )
                continue

            # E. Canopy hiding the next road tile ahead -> probe forward a few times (further when the road is
            #    known to go on under it).
            if view.far_ahead_path_px >= PROBE_FAR_ROAD_MIN_PX:
                probe_saw_road = True
            road_known_ahead = probe_saw_road or (leg_confirmed and progress_since_corner < LEG_CONFIRMED_PROBE_PX)
            if (
                not canopy_probe_blocked
                and canopy_probe_count < (CANOPY_PROBE_KNOWN_MAX if road_known_ahead else CANOPY_PROBE_MAX)
                and north_nb.canopy_ratio >= CANOPY_OCCLUSION_MIN_RATIO
            ):
                canopy_probe_count += 1
                prev_walk_frame = frame
                _hold_binding_timed(adapter, "forward", float(walk_step_s))
                runtime.sleep(0.06)
                pending_progress_px += fwd_speed * max(0.0, float(walk_step_s) - WALK_DEAD_S)
                probe_walk_s += max(0.0, float(walk_step_s) - WALK_DEAD_S)
                grid_steps += 1
                continue

            # E2. The canopy probes found no road and none was ever seen past the canopy: walk them back to the
            #     road's last tile before deciding (the 09:43 run decided from the woods, where nothing at all
            #     could be seen any more).
            if probe_walk_s > 0.0 and not road_known_ahead:
                back_s = min(1.2, BACKWARD_TURN_S + WALK_DEAD_S + probe_walk_s)
                runtime.log(f"树冠下往前试探没找到路，退回 S{back_s:.2f} 到路的尽头再判断。", detail=True)
                _hold_binding_timed(adapter, "backward", back_s)
                runtime.sleep(0.08)
                pending_progress_px -= fwd_speed * probe_walk_s
                probe_walk_s = 0.0
                canopy_probe_blocked = True
                end_confirm_streak = 0
                prev_rail_x = None
                prev_walk_frame = None
                grid_steps += 1
                continue

            # F. Confirm true dead-end across 2 consecutive checks.
            end_confirm_streak += 1
            if end_confirm_streak < 2:
                if align_camera:
                    _pitch_to_top_down(runtime, adapter, steps=2, dy_step=150)
                runtime.sleep(0.16)
                continue

            # F2. Last look before calling the end: a canopy beside the feet may hide a corner leg that shows
            #     from another camera angle -> rotate toward it once, look up the road, rotate back if none.
            if align_camera and peek_step != grid_steps:
                peek_step = grid_steps
                peek_sides = _end_peek_sides(
                    grid,
                    view,
                    evaluate_view_visibility(frame, preset=preset, calibration=calibration),
                    skip_side=back_dir if progress_since_corner < HIDDEN_BACK_MIN_PROGRESS_PX else None,
                )
                found: tuple[str, int, Frame] | None = None
                for side in peek_sides:
                    q_peek = 1 if side == "east" else -1
                    _rotate_camera_quarter_turn(
                        runtime, adapter, preset, q_peek, calibration=calibration, yaw_calibration=yaw_cal
                    )
                    peek_frame = runtime.capture()
                    if peek_frame is not None:
                        p_view = observe_forward_view(peek_frame, preset=preset, calibration=calibration)
                        p_grid = analyze_tile_grid(peek_frame, preset=preset, calibration=calibration)
                        runtime.log(
                            f"终点前转镜头查看{'右' if side == 'east' else '左'}侧：N={p_grid.neighbors['north'].kind} "
                            f"ahead={p_view.ahead_path_px} far={p_view.far_ahead_path_px}",
                            detail=True,
                        )
                        if (
                            p_grid.neighbors["north"].kind == "path"
                            or p_view.ahead_path_px >= PEEK_AHEAD_MIN_PX
                            or p_view.far_ahead_path_px >= PEEK_FAR_MIN_PX
                        ):
                            found = (side, q_peek, peek_frame)
                            break
                    _rotate_camera_quarter_turn(
                        runtime, adapter, preset, -q_peek, calibration=calibration, yaw_calibration=yaw_cal
                    )
                if found is not None:
                    side, q_peek, peek_frame = found
                    _rotate_chop_memories(memories, q_peek)
                    ahead_target_dy = None
                    back_dir = rotate_cardinal_dir("south", q_peek) or "south"
                    progress_since_corner = 0.0
                    prev_rail_x = None
                    calibration = _refresh_calibration(peek_frame, preset, calibration)
                    grid_steps += 1
                    end_confirm_streak = 0
                    canopy_probe_count = 0
                    probe_walk_s = 0.0
                    canopy_probe_blocked = False
                    probe_saw_road = False
                    leg_confirmed = True
                    runtime.log(
                        f"主路在此被树冠遮住，转镜头后发现向{'右' if side == 'east' else '左'}还有路，继续沿路前进。",
                        detail=True,
                    )
                    continue

            _save_trace_snapshot("03_route_end", frame)
            nb_summary = ", ".join(
                f"{k}={v.kind}(p={v.path_ratio:.2f},c={v.chop_ratio:.2f},f={v.canopy_ratio:.2f})"
                for k, v in grid.neighbors.items()
            )
            runtime.log(
                f"终点判定：center={grid.center.kind}, ahead_px={view.ahead_path_px}, {nb_summary}",
                detail=True,
            )
            runtime.log(f"已沿地砖走到路线终点，自动砍树完成（共完成 {trees_chopped} 处砍树点）。")
            return TreeChoppingResult(True, trees_chopped, grid_steps, food_eaten, "route_end")

        if runtime.stopped:
            # A manual stop also ends the loop above: report it as stopped, not as the step budget.
            return TreeChoppingResult(False, trees_chopped, grid_steps, food_eaten, "stopped")
        return _steps_without_tree_stop(runtime, step_budget, trees_chopped, grid_steps, food_eaten)
    except NavigationError:
        # Key presses and the foreground wait raise once the task is stopped; still tell the player
        # how far the run got. The action wrapper reports the stop itself.
        if runtime.stopped:
            _log_stopped_summary(runtime, trees_chopped)
        raise
    finally:
        adapter.release()


# The params of the last run in this process, for the pickup task after it (`tree_chopping_pickup.py`). The client
# starts a new process for every queue.
last_run: dict[str, Any] | None = None


@agent_action("obsyc.tree_chopping")
class TreeChoppingAction(CustomAction):
    """CustomAction entry point for top-down tile-guided auto tree chopping."""

    def run(self, context, argv) -> bool:
        global last_run
        last_run = parse_custom_param(argv.custom_action_param)
        with tree_task(getattr(getattr(argv, "task_detail", None), "task_id", None)):
            return self._run_route(context, argv)

    def _run_route(self, context, argv) -> bool:
        params = parse_custom_param(argv.custom_action_param)
        runtime = Runtime(context)
        version = os.environ.get("PI_OBSYC_APP_VERSION", "").strip()[:32] or "未知"
        runtime.log(f"自动砍树（版本 {version}）。")
        route_style = str(params.get("route_style") or DEFAULT_ROUTE_STYLE).strip().lower()
        from obsyc.agent.telemetry import record_task_metrics

        record_task_metrics(route_style=route_style)
        if route_style == "orchard_select":
            from .tree_chopping_orchard import run_orchard

            return run_orchard(runtime, params)
        if route_style == "blind":
            from .tree_chopping_blind import BlindLayout, run_blind_tree_route

            try:
                layout = BlindLayout.parse(params)
            except ValueError as err:
                runtime.log(f"盲砍配置错误：{err}")
                return False
            return run_blind_tree_route(runtime, layout)
        auto_pickup = params.get("auto_pickup", True)
        if not isinstance(auto_pickup, bool):
            runtime.log("请核对自动拾取设置。")
            return False
        pickup_on_move = params.get("pickup_on_move", False)
        if not isinstance(pickup_on_move, bool):
            runtime.log("请核对随手拾取设置。")
            return False
        pickup_on_move = auto_pickup and pickup_on_move
        pickup_hold_s = max(0.20, float(params.get("pickup_hold_s", DEFAULT_PICKUP_HOLD_S))) if auto_pickup else None
        if route_style == ROUTE_STYLE_LOW_ANGLE_BACKWARD:
            from .tree_chopping_low_angle import (
                parse_low_angle_pitch_u,
                run_low_angle_backward_route,
            )

            chop_hold_s = _parse_chop_hold_s(params.get("chop_hold_s"))
            walk_step_s = max(0.08, float(params.get("walk_step_s", DEFAULT_WALK_STEP_S)))
            auto_eat = bool(params.get("auto_eat", True))
            max_trees = max(0, int(params.get("max_trees", DEFAULT_MAX_TREES)))
            max_steps_without_tree = _parse_max_steps_without_tree(params)
            raw_pitch = params.get("pitch_u")
            if raw_pitch in (None, ""):
                raw_pitch = params.get("pitch_up_dy")
            pitch_u = parse_low_angle_pitch_u(raw_pitch)

            adapter = runtime._foreground_input()
            vision = TreeChoppingVision(profile=display_profile(context))
            dialogue_detector = DialogueDetector(
                vertical_scale_fn=lambda: runtime.capture_vertical_scale,
                horizontal_scale_fn=lambda: runtime.capture_horizontal_scale,
            )
            reconnect_guard = NetworkReconnectGuard.from_context(
                getattr(runtime, "context", context),
                params=params,
            )
            result = run_low_angle_backward_route(
                runtime,
                adapter,
                vision,
                pitch_u=pitch_u,
                chop_hold_s=chop_hold_s,
                pickup_hold_s=pickup_hold_s,
                pickup_on_move=pickup_on_move,
                walk_step_s=walk_step_s,
                auto_eat=auto_eat,
                max_trees=max_trees,
                max_steps_without_tree=max_steps_without_tree,
                dialogue_detector=dialogue_detector,
                reconnect_guard=reconnect_guard,
            )
            record_task_metrics(
                route_style=route_style,
                trees_chopped=int(getattr(result, "trees_chopped", 0)),
                grid_steps=int(getattr(result, "grid_steps", 0)),
                eats=int(getattr(result, "food_eaten", 0)),
                align_camera=True,
                max_trees=max_trees,
                stop_reason=str(getattr(result, "stop_reason", "")),
            )
            return result.succeeded
        if route_style not in (ROUTE_STYLE_LINE, ROUTE_STYLE_TILES):
            runtime.log(f"未知的路线方案：{route_style}，请在自动砍树中重新选择。")
            return False
        resolved_preset: TilePreset | None = None
        if route_style == ROUTE_STYLE_TILES:
            try:
                resolved_preset = build_tile_preset(
                    path_tile=params.get("path_tile"),
                    chop_tile=params.get("chop_tile"),
                    custom_path_hsv=params.get("custom_path_hsv"),
                    custom_chop_hsv=params.get("custom_chop_hsv"),
                    fallback_preset=params.get("tile_preset", DEFAULT_ROUTE_TILE_PRESET),
                )
            except ValueError as err:
                runtime.log(f"地砖色域配置错误：{err}")
                return False
        chop_hits = max(1, int(params.get("chop_hits", DEFAULT_CHOP_HITS)))
        chop_interval_s = _parse_chop_interval_s(params.get("chop_interval_s"))
        chop_hold_s = _parse_chop_hold_s(params.get("chop_hold_s"))
        line_kwargs: dict[str, Any] = {}
        if route_style == ROUTE_STYLE_LINE:
            from obsyc.agent.tree_chopping.line import parse_sun_hours

            line_walk = "side" if str(params.get("line_walk") or "").strip().lower() == "side" else "forward"
            sunrise, sunset, sun_ok = parse_sun_hours(params.get("sunrise"), params.get("sunset"))
            if not sun_ok and line_walk == "forward":  # The sideways walk reads the light off the line itself.
                runtime.log(
                    f"游戏日照设置无效（日出 {params.get('sunrise')!s}，日落 {params.get('sunset')!s}；"
                    "日落要晚于日出，白昼和夜晚都至少 6 小时），按游戏默认日出 07:00、日落 16:00 识别。"
                )
            line_detector = str(params.get("line_detector") or "ai").strip().lower()
            if line_detector not in ("cv", "ai"):
                line_detector = "ai"
            line_kwargs = {
                "sunrise_h": sunrise,
                "sunset_h": sunset,
                "line_detector": line_detector,
                "line_walk": line_walk,
                "tree_side": "right" if str(params.get("tree_side") or "").strip().lower() == "right" else "left",
            }
        walk_step_s = max(0.08, float(params.get("walk_step_s", DEFAULT_WALK_STEP_S)))
        auto_eat = bool(params.get("auto_eat", True))
        align_camera = bool(params.get("align_camera", True))
        max_trees = max(0, int(params.get("max_trees", DEFAULT_MAX_TREES)))
        max_steps_without_tree = _parse_max_steps_without_tree(params)

        adapter = runtime._foreground_input()
        vision = TreeChoppingVision(profile=display_profile(context))
        dialogue_detector = DialogueDetector(
            vertical_scale_fn=lambda: runtime.capture_vertical_scale,
            horizontal_scale_fn=lambda: runtime.capture_horizontal_scale,
        )
        reconnect_guard = NetworkReconnectGuard.from_context(
            getattr(runtime, "context", context),
            params=params,
        )

        result = run_tree_chopping_loop(
            runtime,
            adapter,
            vision,
            route_style=route_style,
            tile_preset=resolved_preset,
            chop_hits=chop_hits,
            chop_interval_s=chop_interval_s,
            chop_hold_s=chop_hold_s,
            pickup_hold_s=pickup_hold_s,
            pickup_on_move=pickup_on_move,
            walk_step_s=walk_step_s,
            auto_eat=auto_eat,
            align_camera=align_camera,
            max_trees=max_trees,
            max_steps_without_tree=max_steps_without_tree,
            dialogue_detector=dialogue_detector,
            reconnect_guard=reconnect_guard,
            **line_kwargs,
        )
        from obsyc.agent.telemetry import record_task_metrics

        record_task_metrics(
            route_style=route_style,
            line_walk=line_kwargs.get("line_walk"),
            trees_chopped=int(getattr(result, "trees_chopped", 0)),
            grid_steps=int(getattr(result, "grid_steps", 0)),
            eats=int(getattr(result, "food_eaten", 0)),
            align_camera=align_camera,
            max_trees=max_trees,
            stop_reason=str(getattr(result, "stop_reason", "")),
        )
        return result.succeeded

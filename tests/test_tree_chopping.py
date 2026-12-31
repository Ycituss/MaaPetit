from __future__ import annotations

import contextlib
import dataclasses
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from obsyc.agent import diagnostics
from obsyc.agent.action import tree_chopping as tc
from obsyc.agent.action.tree_chopping import (
    TreeChoppingAction,
    _ChopMemory,
    _follow_road_shift,
    _refresh_calibration,
    run_tree_chopping_loop,
)
from obsyc.agent.game_keys import Binding, GameKeys
from obsyc.agent.navigation.controller import ForegroundInput
from obsyc.agent.navigation.models import NavigationError
from obsyc.agent.task_control import TaskStopped
from obsyc.agent.tree_chopping.vision import (
    GRID_STEP_X,
    GRID_STEP_Y,
    PLAYER_TILE_CENTER_XY,
    ROD_ACTION_ROI,
    ForwardChopTile,
    TreeChoppingVision,
    analyze_tile_grid,
    build_tile_preset,
    calibrate_path_lab_anchor,
    choose_forward_quarter_turns,
    choose_next_grid_direction,
    detect_path_lighting,
    ensure_axe_equipped,
    estimate_grid_skew_deg,
    evaluate_view_visibility,
    observe_forward_view,
    resolve_tile_preset,
    segment_tiles_and_canopy,
)

ROOT = Path(__file__).resolve().parents[1]


def _stamp_interact(frame: np.ndarray, *, pickup: bool) -> None:
    for x, name in ((830, "interact_f"), (875, "pickup_text")):
        if not pickup and name == "pickup_text":
            continue
        path = ROOT / "resource" / "image" / "exploration" / f"{name}.png"
        tpl = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        y = 445 - tpl.shape[0] // 2
        frame[y:y + tpl.shape[0], x:x + tpl.shape[1]] = tpl


def test_tree_pickup_requires_current_prompt_before_each_interaction() -> None:
    neighbour = np.zeros((720, 1280, 3), dtype=np.uint8)
    _stamp_interact(neighbour, pickup=False)
    wood = neighbour.copy()
    _stamp_interact(wood, pickup=True)
    for frames, expected in (
        ([neighbour], []),
        ([None] * 6, []),
        ([None] * 4 + [wood, neighbour], [1.0]),
        ([wood, neighbour], [1.0]),
        ([None, wood, neighbour], [1.0]),
        ([wood, wood, neighbour], [1.0, 0.5]),
    ):
        runtime = Mock(stopped=False)
        runtime.capture.side_effect = frames
        runtime.find_text.return_value = None
        runtime.ocr.return_value = [SimpleNamespace(text="对话", box=(875, 430, 60, 30))]
        observed = []
        with patch.object(tc, "_hold_binding_timed") as hold:
            result = tc._pickup_after_chop(runtime, Mock(), tc.PickupDetector(), 1.0, 2, "east",
                                           on_pickup_frame=observed.append)
        assert result == ("ok", 2, "east")
        assert [call.args[1:] for call in hold.call_args_list] == [("interact", d) for d in expected]
        assert observed == ([] if frames[-1] is None else [neighbour])


def test_remapped_pickup_only_reads_selected_row() -> None:
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    for cy in (445, 501):
        frame[cy-24:cy+24, 875:1075] = (43, 46, 54)
    runtime = Mock(stopped=False)
    runtime.find_text.return_value = None
    runtime.game_keys.get.return_value = Binding("key", ord("E"))
    detector = tc.PickupDetector()
    assert detector.probe(frame, runtime, allow_key_fallback=True) is None
    runtime.ocr.assert_not_called()
    frame[435:455, 845:868] = (57, 72, 81)
    cv2.putText(frame, "E", (850, 451), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 232, 240), 2)
    for label, presses in (("缇卡", 0), ("拾取雪球", 0), ("拾取", 1)):
        runtime.capture.side_effect = [frame, None]
        runtime.ocr.return_value = [
            SimpleNamespace(text=label, box=(900, 430, 60, 30)),
            SimpleNamespace(text="拾取", box=(900, 486, 60, 30)),
        ]
        with patch.object(tc, "_hold_binding_timed") as hold:
            tc._pickup_after_chop(runtime, Mock(), detector, 1.0, 0, "east")
        assert hold.call_count == presses
        if presses:
            assert hold.call_args.args[1] == "interact"
        else:
            assert "当前交互目标" in runtime.log.call_args.args[0]
        assert runtime.log.call_args.kwargs["detail"]


def test_pickup_timeout_preserves_frame_for_distance_only() -> None:
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    for wait in (0.22, 0.25, 1.0):
        runtime = Mock(stopped=False)
        runtime.find_text.return_value = None
        runtime.capture.side_effect = [frame] + [None] * 6
        observed = []
        with patch.object(tc, "_hold_binding_timed") as hold, patch.object(tc.time, "monotonic", return_value=0):
            tc._pickup_after_chop(runtime, Mock(), tc.PickupDetector(), 1.0, 0, "east",
                                  wait_s=wait, on_pickup_frame=observed.append)
        hold.assert_not_called()
        assert observed == [frame]
        assert round(sum(c.args[0] for c in runtime.sleep.call_args_list), 3) == max(0.72, wait + 0.12)
        assert "未识别" in runtime.log.call_args.args[0]


def test_missing_pickup_detector_skips_wait_but_checks_vitality() -> None:
    for detector in (None, Mock(ready=False)):
        runtime = Mock(stopped=False)
        runtime.find_text.return_value = None
        with patch.object(tc, "_hold_binding_timed") as hold:
            tc._pickup_after_chop(runtime, Mock(), detector, 1.0, 0, "east")
        runtime.sleep.assert_not_called()
        runtime.find_text.assert_called_once()
        hold.assert_not_called()
        assert "检测器不可用" in runtime.log.call_args.args[0]


def test_pickup_templates_follow_vertical_scale_changes() -> None:
    detector = tc.PickupDetector()
    for scale in (1.0, 0.9, 1.0):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        for x, name in ((830, "interact_f"), (875, "pickup_text")):
            path = ROOT / "resource" / "image" / "exploration" / f"{name}.png"
            tpl = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
            tpl = cv2.resize(tpl, None, fx=1, fy=scale, interpolation=cv2.INTER_AREA)
            y = round(720 - 275 * scale) - tpl.shape[0] // 2
            frame[y:y + tpl.shape[0], x:x + tpl.shape[1]] = tpl
        hit = detector.detect(frame, Mock(capture_vertical_scale=scale))
        assert hit is not None and hit.kind == "template"


def _stamp_axe_hud(frame: np.ndarray) -> None:
    """Stamp the real binary `axe_action_icon.png` + `tool_tab.png` onto a synthetic 1280x720 frame."""
    axe_tpl = cv2.imread(
        str(ROOT / "resource" / "image" / "exploration" / "axe_action_icon.png"),
        cv2.IMREAD_GRAYSCALE,
    )
    tab_tpl = cv2.imread(
        str(ROOT / "resource" / "image" / "fishing" / "tool_tab.png"),
        cv2.IMREAD_COLOR,
    )
    if axe_tpl is not None:
        rx, ry, _, _ = ROD_ACTION_ROI
        ox, oy = rx + 27, ry + 50
        th, tw = axe_tpl.shape[:2]
        mask = axe_tpl > 127
        patch = frame[oy : oy + th, ox : ox + tw]
        patch[mask] = (245, 245, 245)
    if tab_tpl is not None:
        th, tw = tab_tpl.shape[:2]
        frame[565 : 565 + th, 1190 : 1190 + tw] = tab_tpl


def _make_wheel_frame(*, axe_xy: tuple[int, int] = (784, 444), highlighted: bool = False) -> np.ndarray:
    """Render a synthetic 1280x720 open `Tab` radial tool wheel with the axe glyph at `axe_xy`."""
    frame = np.full((720, 1280, 3), (36, 150, 120), dtype=np.uint8)
    cx, cy = axe_xy
    fill_bgr = (70, 210, 248) if highlighted else (212, 232, 236)
    cv2.circle(frame, (cx, cy), 46, fill_bgr, -1)
    wheel_tpl = cv2.imread(
        str(ROOT / "resource" / "image" / "exploration" / "wheel_axe_icon.png"),
        cv2.IMREAD_GRAYSCALE,
    )
    assert wheel_tpl is not None
    th, tw = wheel_tpl.shape[:2]
    x0, y0 = cx - tw // 2, cy - th // 2
    glyph = wheel_tpl > 127
    sub = frame[y0 : y0 + th, x0 : x0 + tw]
    sub[glyph] = (52, 68, 82)
    return frame


class _OkJob:
    succeeded = True

    def wait(self):
        return self


_MOVE_CODES = (ord("W"), ord("A"), ord("S"), ord("D"))
SIM_SWING_S = 0.95  # Live game (12-11 17:05 recording): one held axe swing.
_OPPOSITE_KEY = {ord("W"): ord("S"), ord("S"): ord("W"), ord("A"): ord("D"), ord("D"): ord("A")}
_LUNGE_DIR = {ord("W"): (0.0, -1.0), ord("S"): (0.0, 1.0), ord("A"): (-1.0, 0.0), ord("D"): (1.0, 0.0)}


class _VirtualTileWorld:
    """2D continuous top-down world simulator for closed-loop `run_tree_chopping_loop` tests."""

    pressed = ForegroundInput.pressed
    generation = 0

    def __init__(
        self,
        cells: dict[tuple[int, int], str],
        *,
        start_xy: tuple[float, float] = (0.0, 0.0),
        axe_equipped: bool = True,
        occluded_canopy_cells: set[tuple[int, int]] | None = None,
        start_view_canopy_cells: set[tuple[int, int]] | None = None,
        pickup_labels: set[tuple[float, float]] | None = None,
        tree_cells: set[tuple[int, int]] | None = None,
        camera_yaw_deg: float = 0.0,
        enable_camera_yaw: bool = False,
        pickup_walks_onto_spur: bool = False,
        slide_after_pickups: tuple[int, float] | None = None,
        yaw_kick_after_pickups: tuple[int, float] | None = None,
        speed_cells_s: float = 2.15,
        key_dead_s: float = 0.0,
        lateral_gain: float = 1.0,
        axe_blob_flicker: bool = False,
        turn_dead_s: float = 0.0,
        pickup_drift_y: float = 0.0,
        lateral_glide_cells: float = 0.0,
        forward_glide_cells: float = 0.0,
        pickup_walk_fraction: float = 1.0,
        swing_lunge_cells: float = 0.0,
        trunk_radius_cells: float = 0.86,
        route_style: str = "tiles",
        lighting: str = "day",
    ):
        self.cells = dict(cells)
        # Live 12-11 run: an axe swing with no trunk in front carries the character on in its facing direction
        # (~0.4-0.5 cells per swing); a trunk stops it.
        self.swing_lunge_cells = float(swing_lunge_cells)
        # Big trunks stop the character well short of their center: in the 12-11 run it stood ~0.4 cells off
        # the road column through every swing on a task tile one cell out (trunk two cells out).
        self.trunk_radius_cells = float(trunk_radius_cells)
        # "line": the road is 耕种土路 with a white line along its middle (pale blue at night), task tiles are
        # 原始沙土路 (tan by day, pale grey at night). "tiles": the original colored stone road.
        self.route_style = str(route_style)
        self.lighting = str(lighting)
        # Live 23:48 run: ~300 px/s (4 cells/s), the first ~0.08 s of every key press moves nothing, and
        # standing `A`/`D` pulses traveled far more than the nominal model (overshooting the road column).
        self.speed_cells_s = float(speed_cells_s)
        self.key_dead_s = float(key_dead_s)
        self.lateral_gain = float(lateral_gain)
        self._key_elapsed: dict[int, float] = {}
        # A movement key pointing away from the current facing first turns the character in place
        # (`turn_dead_s` per 90 deg). After a pickup the facing is neutral.
        self.turn_dead_s = float(turn_dead_s)
        self._facing: int | None = ord("W")
        self._key_dead: dict[int, float] = {}
        # Live 00:19 run: a standing `A`/`D` tap keeps sliding ~25 px after release (0.09 s -> 54 px).
        self.lateral_glide_cells = float(lateral_glide_cells)
        # Live 12-12 00:13 run: a `W` step from standing slid on ~10-25 px past its time-based travel.
        self.forward_glide_cells = float(forward_glide_cells)
        self._key_glide: dict[int, float] = {}
        # Holding the attack button swings once at once and again every `SIM_SWING_S` while it stays down.
        self._attack_held_s: float | None = None
        self.attack_presses = 0  # Times the attack button went down for a held swing.
        self.stand_lateral: list[int] = []  # Standing `A`/`D` presses, with `F` holds as separators.
        # The pickup auto-walk heads toward the dropped log: `fraction` of the way onto the spur, stopping
        # a little off the spur's row (world `y`, cells).
        self.pickup_drift_y = float(pickup_drift_y)
        self.pickup_walk_fraction = float(pickup_walk_fraction)
        # Live 23:48 run: the blue-grey axe blade beside the sprite segments as road on every other frame.
        self.axe_blob_flicker = bool(axe_blob_flicker)
        self._captures = 0
        # Live game: `W` into a trunk slides the character sideways once (screen-lateral grid units).
        self.slide_after_pickups = slide_after_pickups
        # Live 01:07 run: the game camera turned ~20 deg by itself right after a tree fell.
        self.yaw_kick_after_pickups = yaw_kick_after_pickups
        self.forward_yaws: list[float] = []  # Camera yaw at every `W` press.
        self._slide_armed: float | None = None
        self._slide_done = False
        # Live game: holding `F` auto-walks the character to the dropped log, i.e. onto the chopped spur.
        self.pickup_walks_onto_spur = bool(pickup_walks_onto_spur)
        self.occluded_canopy_cells = set(occluded_canopy_cells or ())
        # Crowns that hide these cells only from the starting camera angle (seen from the side they don't).
        self.start_view_canopy_cells = set(start_view_canopy_cells or ())
        # Floating item name labels ("金针菇" bubbles): road-colored, drawn upright above the item.
        self.pickup_labels = set(pickup_labels or ())
        self.tree_cells = set(tree_cells or ())
        self.camera_yaw_deg = float(camera_yaw_deg)
        self.enable_camera_yaw = bool(enable_camera_yaw)
        self.wx, self.wy = float(start_xy[0]), float(start_xy[1])
        self.axe_equipped = axe_equipped
        self.wheel_open = False
        self.wheel_highlighted = False
        self.stopped = False
        self.capture_vertical_scale = 1.0
        self.game_keys = GameKeys()
        self.bindings = self.game_keys
        self.held: set[int] = set()
        self.logs: list[str] = []
        self.swings = 0
        self.wood_available = False
        self.interact_holds: list[float] = []
        self.key_holds: list[tuple[int, float]] = []
        self.camera_moves: list[tuple[int, int]] = []
        self.toasts_queue: list[str] = []
        self._active_key_codes: set[int] = set()
        self.buttons = self._active_key_codes
        self.controller = self

    # --- Runtime & Controller methods ---
    def log(self, msg: str, detail: bool = False, **kwargs) -> None:
        del detail, kwargs
        self.logs.append(msg)

    def sleep(self, seconds: float) -> None:
        del seconds

    def move(self, x: int, y: int) -> None:
        if self.wheel_open and abs(x - 784) <= 40 and abs(y - 444) <= 40:
            self.wheel_highlighted = True

    def click(self, x: int, y: int, post_delay: float = 0.0) -> None:
        del x, y, post_delay

    def ocr(self, roi=None, frame=None, anchor="auto"):
        del roi, frame, anchor
        return []

    def find_text(self, keywords, roi=None, frame=None, ignore_case=False):
        del roi, frame, ignore_case
        if self.wheel_open and any("工具" in kw for kw in keywords):
            return SimpleNamespace(text="工具焕新", box=(1060, 60, 120, 36))
        if self.toasts_queue:
            active = self.toasts_queue[0]
            for kw in keywords:
                if kw in active:
                    return SimpleNamespace(text=active, box=(540, 180, 200, 40))
        return None

    def post_key_down(self, vk: int):
        if vk == 0x09:  # Tab
            self.wheel_open = True
        self._active_key_codes.add(vk)
        return _OkJob()

    def post_key_up(self, vk: int):
        self._active_key_codes.discard(vk)
        return _OkJob()

    def post_click_key(self, vk: int):
        if vk == ord("Z") and self.toasts_queue and "没有力气" in self.toasts_queue[0]:
            self.toasts_queue.pop(0)
        return _OkJob()

    # --- ForegroundInput adapter methods ---
    def check(self) -> None:
        return None

    def foreground(self) -> bool:
        return True

    def release(self) -> None:
        self._active_key_codes.clear()
        self.held.clear()

    def release_key(self, vk: int) -> None:
        if vk == 0x09 and self.wheel_open:
            self.wheel_open = False
            if self.wheel_highlighted:
                self.axe_equipped = True
        if vk in self._active_key_codes:
            # The game sees the same key-up as `_up`, so letting go still ends with the sideways glide.
            self._up(Binding("key", vk))
        self._active_key_codes.discard(vk)
        self.held.discard(vk)

    def release_mouse(self, button: int) -> None:
        self._active_key_codes.discard(button)
        if button == 0:
            self._attack_held_s = None

    def _down(self, binding: Binding) -> None:
        code = binding.code
        if binding.kind == "mouse":
            self._active_key_codes.add(code)
            if code == 0 and self._attack_held_s is None:
                self._attack_held_s = 0.0
                self.attack_presses += 1
                self.click_mouse(0)
            return
        moving = [c for c in self._active_key_codes if c in _MOVE_CODES]
        self._active_key_codes.add(code)
        self._key_elapsed[code] = 0.0
        self._key_glide[code] = 0.0
        if code == ord("F"):
            self.stand_lateral.append(code)
        if code == ord("W"):
            self.forward_yaws.append(self.camera_yaw_deg)
        if code not in _MOVE_CODES:
            return
        if moving:  # Steering while already walking never turns in place and does not glide.
            self._key_dead[code] = 0.0
            return
        turn = 0.0
        if self._facing is not None and self._facing != code:
            turn = 2.0 * self.turn_dead_s if _OPPOSITE_KEY[code] == self._facing else self.turn_dead_s
        self._key_dead[code] = turn + (self.key_dead_s if code in (ord("W"), ord("S")) else 0.0)
        self._facing = code
        if code in (ord("A"), ord("D")):
            self.stand_lateral.append(code)
            self._key_glide[code] = self.lateral_glide_cells
        elif code == ord("W"):
            self._key_glide[code] = self.forward_glide_cells

    def _up(self, binding: Binding) -> None:
        code = binding.code
        self._active_key_codes.discard(code)
        glide = self._key_glide.pop(code, 0.0)
        if glide > 0.0 and self._key_elapsed.get(code, 0.0) > self._key_dead.get(code, 0.0):
            if code == ord("W"):
                self._move(0.0, -glide)
            else:
                self._move(-glide if code == ord("A") else glide, 0.0)

    def wait(self, seconds: float, restore: bool = False) -> None:
        del restore
        dur = float(seconds)
        # Speed: ~2.1 grid tiles per second in calm walking mode -> 0.22s moves ~0.46 tiles.
        speed = self.speed_cells_s
        if self._attack_held_s is not None and 0 in self._active_key_codes:
            prev, self._attack_held_s = self._attack_held_s, self._attack_held_s + dur
            # Swings at `k * SIM_SWING_S` (k >= 1) falling in `[prev, held)`; the one at 0 came with the press.
            k = max(1, math.ceil((prev - 1e-6) / SIM_SWING_S))
            while k * SIM_SWING_S < self._attack_held_s - 1e-6:
                self.click_mouse(0)
                k += 1
        for code in list(self._active_key_codes):
            if code == 0 and self._attack_held_s is not None:
                continue  # The held attack button (counted above).
            self.key_holds.append((code, dur))
            start = self._key_elapsed.get(code, 0.0)
            self._key_elapsed[code] = start + dur
            dead = self._key_dead.get(code, self.key_dead_s)
            eff = max(0.0, start + dur - max(start, dead)) if dead > 0.0 else dur
            dxs, dys = 0.0, 0.0
            if code == ord("W"):
                if self._slide_armed is not None:
                    dxs, self._slide_armed = self._slide_armed, None
                elif dead > 0.0 or dur >= 0.075:
                    dys = -eff * speed
            elif code == ord("S"):
                dys = eff * speed
            elif code == ord("A"):
                dxs = -eff * speed * self.lateral_gain
            elif code == ord("D"):
                dxs = eff * speed * self.lateral_gain
            elif code == ord("F"):
                self.wood_available = False
                self.interact_holds.append(dur)
                if self.yaw_kick_after_pickups is not None and len(self.interact_holds) == self.yaw_kick_after_pickups[0]:
                    self.camera_yaw_deg += float(self.yaw_kick_after_pickups[1])
                if (
                    self.slide_after_pickups is not None
                    and not self._slide_done
                    and len(self.interact_holds) >= self.slide_after_pickups[0]
                ):
                    self._slide_done = True
                    self._slide_armed = float(self.slide_after_pickups[1])
                if self.pickup_walks_onto_spur:
                    self._walk_onto_adjacent_spur()
                self._facing = None
                continue
            self._move(dxs, dys)

    def _move(self, dxs: float, dys: float) -> None:
        """Move by screen-aligned grid units (camera yaw applied), unless a tree trunk blocks it."""
        if dxs == 0.0 and dys == 0.0:
            return
        rad = math.radians(self.camera_yaw_deg) if self.enable_camera_yaw else 0.0
        cos_g, sin_g = math.cos(rad), math.sin(rad)
        nx = self.wx + (dxs * cos_g - dys * sin_g)
        ny = self.wy + (dxs * sin_g + dys * cos_g)
        # Solid tree-trunk collision backstop (`r <= 0.85` grid units from trunk center).
        blocked = any(math.hypot(nx - tx, ny - ty) < self.trunk_radius_cells for tx, ty in self.tree_cells)
        if not blocked:
            self.wx, self.wy = nx, ny

    def _draw_line_route(self, frame: np.ndarray, project, night: bool) -> None:
        soil = (44, 40, 38) if night else (32, 81, 133)
        line = (214, 159, 105) if night else (238, 240, 240)
        task = (120, 125, 121) if night else (88, 169, 204)
        paths = {c for c, k in self.cells.items() if k == "path"}
        for (gx, gy) in paths:
            cv2.fillConvexPoly(frame, project(float(gx), float(gy), 0.5, 0.5), soil)
        for (gx, gy), kind in self.cells.items():
            if kind == "chop":
                cv2.fillConvexPoly(frame, project(float(gx), float(gy), 0.42, 0.41), task)
        half = 0.1
        for (gx, gy) in paths:
            cv2.fillConvexPoly(frame, project(float(gx), float(gy), half, half), line)
            for nx, ny in ((gx + 1, gy), (gx, gy + 1)):
                if (nx, ny) in paths:
                    mx, my = 0.5 * (gx + nx), 0.5 * (gy + ny)
                    hx = 0.5 if nx != gx else half
                    hy = 0.5 if ny != gy else half
                    cv2.fillConvexPoly(frame, project(mx, my, hx, hy), line)

    def _walk_onto_adjacent_spur(self) -> None:
        here = (round(self.wx), round(self.wy))
        if self.cells.get(here) == "chop" and math.hypot(here[0] - self.wx, here[1] - self.wy) <= 0.3:
            return
        spurs = [
            cell
            for cell, kind in self.cells.items()
            if kind == "chop" and math.hypot(cell[0] - self.wx, cell[1] - self.wy) <= 1.25
        ]
        if spurs:
            tx, ty = min(spurs, key=lambda c: math.hypot(c[0] - self.wx, c[1] - self.wy))
            f = self.pickup_walk_fraction
            self.wx = self.wx + f * (float(tx) - self.wx)
            self.wy = self.wy + f * (float(ty) - self.wy) + self.pickup_drift_y

    def click_mouse(self, button: int, seconds: float = 0.05) -> bool:
        del seconds
        if button == 0:
            self.swings += 1
            self.wood_available = True
            lunge = _LUNGE_DIR.get(self._facing) if self._facing is not None else None
            if self.swing_lunge_cells > 0.0 and lunge is not None:
                self._move(lunge[0] * self.swing_lunge_cells, lunge[1] * self.swing_lunge_cells)
        return True

    def capture(self) -> np.ndarray:
        if self.wheel_open:
            return _make_wheel_frame(highlighted=self.wheel_highlighted)

        night = self.route_style == "line" and self.lighting == "night"
        # Lawn grass background: HSV ~(37, 200, 146) -> BGR ~(32, 146, 120); teal in the dark.
        frame = np.empty((720, 1280, 3), dtype=np.uint8)
        cv2.rectangle(frame, (0, 0, 1280, 720), (73, 68, 13) if night else (32, 146, 120), cv2.FILLED)
        # Bare dirt strip on far right to continuously test zero dirt false-positives: BGR ~(95, 148, 210)
        if not self.enable_camera_yaw and self.route_style != "line":
            cv2.rectangle(frame, (960, 0, 320, 720), (95, 148, 210), cv2.FILLED)

        ox, oy = PLAYER_TILE_CENTER_XY
        rad = math.radians(self.camera_yaw_deg) if self.enable_camera_yaw else 0.0
        cos_g, sin_g = math.cos(rad), math.sin(rad)
        foreshorten = float(GRID_STEP_Y) / float(GRID_STEP_X)

        def _project_tile_poly(gx: float, gy: float, half_gx: float, half_gy: float) -> np.ndarray:
            corners = np.array(
                [
                    [gx - half_gx, gy - half_gy],
                    [gx + half_gx, gy - half_gy],
                    [gx + half_gx, gy + half_gy],
                    [gx - half_gx, gy + half_gy],
                ],
                dtype=np.float32,
            )
            rel_x = corners[:, 0] - float(self.wx)
            rel_y = corners[:, 1] - float(self.wy)
            xs = float(ox) + (rel_x * cos_g + rel_y * sin_g) * float(GRID_STEP_X)
            ys = float(oy) + (-rel_x * sin_g + rel_y * cos_g) * float(GRID_STEP_X) * foreshorten
            return np.round(np.stack([xs, ys], axis=1)).astype(np.int32)

        if self.route_style == "line":
            self._draw_line_route(frame, _project_tile_poly, night)
        for (gx, gy), kind in self.cells.items():
            if self.route_style == "line":
                continue
            if not self.enable_camera_yaw:
                cx = int(round(ox + (gx - self.wx) * GRID_STEP_X))
                cy = int(round(oy + (gy - self.wy) * GRID_STEP_Y))
                if cx < -80 or cx > 1360 or cy < -80 or cy > 800:
                    continue
                if kind == "path":
                    x0, x1 = max(0, cx - 49), min(1280, cx + 49)
                    y0, y1 = max(0, cy - 34), min(720, cy + 34)
                    frame[y0:y1, x0:x1] = (176, 192, 173)
                elif kind == "chop":
                    x0, x1 = max(0, cx - 41), min(1280, cx + 41)
                    y0, y1 = max(0, cy - 31), min(720, cy + 31)
                    frame[y0:y1, x0:x1] = (88, 169, 204)
            else:
                if kind == "path":
                    poly = _project_tile_poly(float(gx), float(gy), 0.49, 0.45)
                    cv2.fillConvexPoly(frame, poly, (176, 192, 173))
                elif kind == "chop":
                    poly = _project_tile_poly(float(gx), float(gy), 0.42, 0.41)
                    cv2.fillConvexPoly(frame, poly, (88, 169, 204))

        # Render orchard trees (trunk + emerald crown shifted slightly upward on screen so North spurs stay open!).
        for tx, ty in self.tree_cells:
            rel_x = float(tx) - float(self.wx)
            rel_y = float(ty) - float(self.wy)
            cx = int(round(ox + (rel_x * cos_g + rel_y * sin_g) * GRID_STEP_X))
            cy = int(round(oy + (-rel_x * sin_g + rel_y * cos_g) * GRID_STEP_Y))
            if -140 <= cx <= 1420 and -140 <= cy <= 840:
                cv2.circle(frame, (cx, cy), 26, (34, 52, 86), -1)  # Trunk
                cv2.circle(frame, (cx, cy - 38), 64, (62, 122, 75), -1)  # Emerald canopy

        # Render opaque emerald tree canopy over any occluded cells unless the player has stepped right onto it.
        start_view = abs(((self.camera_yaw_deg + 180.0) % 360.0) - 180.0) < 45.0
        for gx, gy in self.occluded_canopy_cells | (self.start_view_canopy_cells if start_view else set()):
            if math.hypot(gx - self.wx, gy - self.wy) <= 0.38:
                continue
            rel_x, rel_y = float(gx) - float(self.wx), float(gy) - float(self.wy)
            cx = int(round(ox + (rel_x * cos_g + rel_y * sin_g) * GRID_STEP_X))
            cy = int(round(oy + (-rel_x * sin_g + rel_y * cos_g) * GRID_STEP_Y))
            x0, x1 = max(0, cx - 48), min(1280, cx + 48)
            y0, y1 = max(0, cy - 36), min(720, cy + 36)
            if x1 <= x0 or y1 <= y0:
                continue  # Off screen (a negative bound would slice from the far edge instead).
            # Emerald canopy foliage: BGR (62, 122, 75) -> HSV ~(53, 126, 122)
            frame[y0:y1, x0:x1] = (62, 122, 75)

        for lx, ly in self.pickup_labels:
            rel_x, rel_y = float(lx) - float(self.wx), float(ly) - float(self.wy)
            cx = int(round(ox + (rel_x * cos_g + rel_y * sin_g) * GRID_STEP_X))
            cy = int(round(oy + (-rel_x * sin_g + rel_y * cos_g) * GRID_STEP_Y)) - 123
            x0, x1 = max(0, cx - 36), min(1280, cx + 36)
            y0, y1 = max(0, cy - 19), min(720, cy + 19)
            if x1 > x0 and y1 > y0:
                frame[y0:y1, x0:x1] = (176, 192, 173)

        self._captures += 1
        if self.axe_blob_flicker and self._captures % 2 == 0:
            frame[321:371, 680:696] = (176, 192, 173)  # Axe blade held in the right hand.

        if self.axe_equipped:
            _stamp_axe_hud(frame)
        if self.wood_available:
            _stamp_interact(frame, pickup=True)
        return frame


import math  # noqa: E402


def _install_swing_recorder(world: "_VirtualTileWorld") -> list[tuple[float, float, float, int | None]]:
    """Record `(wx, wy, camera_yaw_deg, last_move_key_code)` at every axe swing."""
    records: list[tuple[float, float, float, int | None]] = []
    orig_click = world.click_mouse
    move_codes = (ord("W"), ord("A"), ord("S"), ord("D"))

    def _record(button: int, seconds: float = 0.05) -> bool:
        if button == 0:
            moves = [code for code, _ in world.key_holds if code in move_codes]
            records.append((world.wx, world.wy, world.camera_yaw_deg, moves[-1] if moves else None))
        return orig_click(button, seconds=seconds)

    world.click_mouse = _record  # type: ignore[method-assign]
    return records


def _assert_each_spur_chopped_once_facing_it(
    test: unittest.TestCase,
    records: list[tuple[float, float, float, int | None]],
    spur_to_tree: dict[tuple[int, int], tuple[int, int]],
    chop_hits: int = 3,
) -> None:
    """Each tree chopped once "进站": standing on its task tile, on the trunk's row, last move toward the trunk.

    Live 00:35 run: swung from the road next to the task tile, the axe fell short of the big trunks.
    """
    spurs = list(spur_to_tree)
    hit: list[tuple[int, int]] = []
    for idx in range(0, len(records), chop_hits):
        wx, wy, yaw, code = records[idx]
        rad = math.radians(yaw)
        right = (math.cos(rad), math.sin(rad))
        down = (-math.sin(rad), math.cos(rad))
        best = min(spurs, key=lambda c: math.hypot(c[0] - wx, c[1] - wy))
        tree = spur_to_tree[best]
        on_tile = math.hypot(best[0] - wx, best[1] - wy)
        rel_tree = (tree[0] - wx, tree[1] - wy)
        tree_side = rel_tree[0] * right[0] + rel_tree[1] * right[1]
        tree_along = rel_tree[0] * down[0] + rel_tree[1] * down[1]
        where = f"swing group #{idx // chop_hits + 1} at ({wx:.2f},{wy:.2f}) spur={best} tree={tree}"
        test.assertLessEqual(on_tile, 0.5, f"not standing on the task tile: {where}")
        test.assertLessEqual(abs(tree_along), 0.5, where)
        test.assertEqual(code, ord("D") if tree_side > 0 else ord("A"), f"not facing the trunk: {where}")
        hit.append(best)
    test.assertEqual(len(set(hit)), len(hit), f"duplicate chop: {hit}")


def _road_with_a_task_tile_every_third_row(
    length: int,
) -> tuple[dict[tuple[int, int], str], dict[tuple[int, int], tuple[int, int]]]:
    """Straight road `(0, 0)..(0, -length)`, a task tile on every third row (sides taking turns) and its tree."""
    cells: dict[tuple[int, int], str] = {(0, -y): "path" for y in range(0, length + 1)}
    spur_to_tree: dict[tuple[int, int], tuple[int, int]] = {}
    for i, y in enumerate(range(2, length, 3)):
        side = -1 if i % 2 == 0 else 1
        spur_to_tree[(side, -y)] = (2 * side, -y)
    cells.update({spur: "chop" for spur in spur_to_tree})
    return cells, spur_to_tree


@contextlib.contextmanager
def _patched_camera(world: "_VirtualTileWorld"):
    """Route `relative_camera` yaw drags into the virtual world (`17.2` counts per degree)."""

    def _rot_cam(ctrl, dx: int, dy: int) -> bool:
        del ctrl, dy
        if dx != 0:
            world.camera_yaw_deg += float(dx) / 17.2
        return True

    with (
        patch("obsyc.agent.navigation.controller.relative_camera", side_effect=_rot_cam),
        patch("obsyc.agent.action.tree_chopping.relative_camera", side_effect=_rot_cam),
    ):
        yield


class TreeChoppingVisionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.vision = TreeChoppingVision()

    def test_horizontal_road_under_feet_is_not_read_as_road_ahead(self) -> None:
        # Live 20:43 run: starting on the east end of a westward road, the feet stand near the lower edge of
        # their tile (road band `y=390..456`). Its top edge leaked into the "next row ahead" window, so startup
        # never rotated the road to run up the screen and `W` walked straight off it.
        frame = np.full((720, 1280, 3), (32, 146, 120), dtype=np.uint8)
        frame[390:456, 0:686] = (225, 150, 76)
        grid = analyze_tile_grid(frame, preset="fan_stone_tan")
        view = observe_forward_view(frame, preset="fan_stone_tan")
        self.assertLess(view.ahead_path_px, 200)
        self.assertEqual(grid.neighbors["west"].kind, "path")
        self.assertEqual(choose_forward_quarter_turns(grid, view), -1)

    def test_axe_sprite_above_head_does_not_cancel_startup_turn(self) -> None:
        # Live 21:00 run: the blue-grey axe head above the character read 378 "road ahead" px, so startup
        # kept the horizontal road sideways and `W` stepped off it before a late corner turn.
        frame = np.full((720, 1280, 3), (32, 146, 120), dtype=np.uint8)
        frame[390:456, 0:686] = (225, 150, 76)
        frame[340:360, 584:604] = (225, 150, 76)  # Axe head held beside the sprite mask (x 585..602).
        grid = analyze_tile_grid(frame, preset="fan_stone_tan")
        view = observe_forward_view(frame, preset="fan_stone_tan")
        # The isolated blade blob is dropped at the source...
        self.assertLess(view.ahead_path_px, 200)
        self.assertNotEqual(grid.neighbors["north"].kind, "path")
        self.assertEqual(choose_forward_quarter_turns(grid, view), -1)
        # ...and a few hundred stray "ahead" px beside a side road still never cancel the turn.
        self.assertEqual(choose_forward_quarter_turns(grid, dataclasses.replace(view, ahead_path_px=378)), -1)

    def test_axe_blade_beside_sprite_at_road_end_is_not_road_ahead(self) -> None:
        # Live 23:48 run: on the last road tile the axe blade in the right hand (x 680-695, y 321-371) read
        # ~250 "road ahead" px every other frame, and the character walked four tiles past the road end.
        ox, oy = PLAYER_TILE_CENTER_XY
        frame = np.full((720, 1280, 3), (32, 146, 120), dtype=np.uint8)
        frame[oy - 34 : 720, ox - 40 : ox + 40] = (225, 150, 76)  # Road column ending at the feet tile.
        frame[321:371, 680:696] = (225, 150, 76)
        view = observe_forward_view(frame, preset="fan_stone_tan")
        self.assertIsNotNone(view.rail_x)
        self.assertEqual(view.ahead_path_px, 0)
        self.assertEqual(view.far_ahead_path_px, 0)
        # The same blade over a road that does continue up is part of the road and changes nothing.
        frame[0:720, ox - 40 : ox + 40] = (225, 150, 76)
        view = observe_forward_view(frame, preset="fan_stone_tan")
        self.assertGreaterEqual(view.ahead_path_px, 200)
        self.assertGreaterEqual(view.far_ahead_path_px, 400)

    def test_chop_memories_follow_road_column_unless_tiles_disagree(self) -> None:
        def _tile(dx: float, dy: float) -> ForwardChopTile:
            ox, oy = PLAYER_TILE_CENTER_XY
            return ForwardChopTile((ox + dx, oy + dy), dx, dy, "east", 2000, int(ox + dx) - 40, int(ox + dx) + 40)

        # Slid ~65 px right: the chopped spur now reads 35 px right of the feet -> memory follows the road.
        mem = [_ChopMemory(pred_dx=100.0, pred_dy=0.0)]
        self.assertTrue(_follow_road_shift(mem, [_tile(36.0, 8.0)], 35.0, -65.0))
        self.assertAlmostEqual(mem[0].pred_dx, 35.0)
        # A misread rail while the chopped tile still sits where remembered -> memory stays.
        mem = [_ChopMemory(pred_dx=100.0, pred_dy=0.0)]
        self.assertFalse(_follow_road_shift(mem, [_tile(98.0, 30.0)], 35.0, -65.0))
        self.assertAlmostEqual(mem[0].pred_dx, 100.0)
        # No tile in view -> trust the road column; tiny jitter -> ignore.
        mem = [_ChopMemory(pred_dx=100.0, pred_dy=0.0)]
        self.assertTrue(_follow_road_shift(mem, [], 35.0, -65.0))
        self.assertAlmostEqual(mem[0].pred_dx, 35.0)
        self.assertFalse(_follow_road_shift(mem, [], 35.0, 6.0))

    def test_recalibration_is_skipped_while_feet_are_off_the_road(self) -> None:
        # Live 20:44 run: off the road, small accepted re-samples crept the anchor from the road to cliff stone.
        preset = resolve_tile_preset("fan_stone_tan")
        on_road = np.full((720, 1280, 3), (32, 146, 120), dtype=np.uint8)
        on_road[:, 600:680] = (225, 150, 76)
        road_cal = _refresh_calibration(on_road, preset, None, rail_x=640.0)
        assert road_cal is not None
        # Feet on grass; a slightly different road-like column one tile to the right is within the jump limits.
        off_road = np.full((720, 1280, 3), (32, 146, 120), dtype=np.uint8)
        off_road[:, 700:780] = (215, 145, 80)
        self.assertIs(_refresh_calibration(off_road, preset, road_cal, rail_x=740.0), road_cal)
        # Back on the road, the same lighting change is accepted.
        on_road[:, 600:680] = (215, 145, 80)
        self.assertIsNot(_refresh_calibration(on_road, preset, road_cal, rail_x=640.0), road_cal)

    def test_road_column_ignores_wide_area_cut_by_search_window(self) -> None:
        # Live 20:35 run: the road starts at the feet (nothing behind), and road-colored ground far left was
        # cut by the `ox +/- 170` search window into a narrow run, read as the road column 136 px to the left.
        road_bgr = (225, 150, 76)
        frame = np.full((720, 1280, 3), (32, 146, 120), dtype=np.uint8)
        frame[:, :520] = road_bgr  # Wide road-colored area; its right edge sits inside the search window.
        frame[:462, 600:680] = road_bgr  # The real road: runs UP from the feet.
        view = observe_forward_view(frame, preset="fan_stone_tan")
        self.assertIsNotNone(view.rail_x)
        assert view.rail_x is not None
        self.assertLessEqual(abs(view.rail_x - 640.0), 6.0)

    def test_road_recalibration_never_locks_onto_lavender_beach_sand(self) -> None:
        # Live 20:01 / 20:35 runs: lavender beach sand beside the road matches the night fan-stone rule. A disc
        # sample around the feet took the sand as the road anchor, after which the whole beach was "road".
        sand_bgr, road_bgr = (150, 125, 140), (225, 150, 76)
        frame = np.full((720, 1280, 3), (32, 146, 120), dtype=np.uint8)
        frame[:, :575] = sand_bgr
        frame[:, 590:690] = road_bgr
        preset = resolve_tile_preset("fan_stone_tan")
        lab = lambda bgr: cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2LAB)[0, 0].astype(int)  # noqa: E731
        road_b, sand_b = int(lab(road_bgr)[2]), int(lab(sand_bgr)[2])
        sand_cal = calibrate_path_lab_anchor(frame[:, :575].copy(), preset=preset, origin_xy=(400, 450))
        assert sand_cal is not None
        self.assertLessEqual(abs(sand_cal.b_ref - sand_b), 2)  # The sand alone does match the road rules.

        # Startup disc sample: the sand covers most of the disc, but only the pixels nearest the feet vote.
        start_cal = calibrate_path_lab_anchor(frame, preset=preset)
        assert start_cal is not None
        self.assertLessEqual(abs(start_cal.b_ref - road_b), 2)

        road_cal = _refresh_calibration(frame, preset, None, rail_x=640.0)
        self.assertIsNotNone(road_cal)
        assert road_cal is not None
        self.assertLessEqual(abs(road_cal.b_ref - road_b), 2)
        # A later re-sample that jumps to the sand (e.g. character pushed onto the beach) is rejected.
        sand_frame = np.full((720, 1280, 3), sand_bgr, dtype=np.uint8)
        self.assertIs(_refresh_calibration(sand_frame, preset, road_cal, road_column=False), road_cal)

        path, _, _ = segment_tiles_and_canopy(frame, preset=preset, calibration=road_cal)
        self.assertLess(np.count_nonzero(path[:, :560]) / float(560 * 720), 0.02)
        self.assertGreater(np.count_nonzero(path[500:680, 600:680]) / float(180 * 80), 0.9)

    def test_templates_loaded_and_distinguish_axe_from_fishing_rod(self) -> None:
        self.assertTrue(self.vision.axe_action_ready)
        self.assertTrue(self.vision.wheel_axe_ready)
        self.assertTrue(self.vision.tool_tab_ready)

        axe_frame = np.full((720, 1280, 3), (32, 146, 120), dtype=np.uint8)
        _stamp_axe_hud(axe_frame)
        self.assertTrue(self.vision.is_axe_equipped(axe_frame))

        # Stamp fishing rod icon instead -> must NOT match as axe!
        rod_frame = np.full((720, 1280, 3), (32, 146, 120), dtype=np.uint8)
        rod_tpl = cv2.imread(
            str(ROOT / "resource" / "image" / "fishing" / "rod_action_icon.png"),
            cv2.IMREAD_GRAYSCALE,
        )
        assert rod_tpl is not None
        rx, ry, _, _ = ROD_ACTION_ROI
        th, tw = rod_tpl.shape[:2]
        rod_frame[ry + 50 : ry + 50 + th, rx + 28 : rx + 28 + tw][rod_tpl > 127] = (245, 245, 245)
        self.assertFalse(self.vision.is_axe_equipped(rod_frame))

        wheel_frame = _make_wheel_frame(axe_xy=(784, 444))
        slot = self.vision.find_wheel_axe_slot(wheel_frame)
        self.assertIsNotNone(slot)
        assert slot is not None
        self.assertLessEqual(abs(slot[0] - 784), 6)
        self.assertLessEqual(abs(slot[1] - 444), 6)

    def test_tile_segmentation_and_custom_preset_override(self) -> None:
        world = _VirtualTileWorld(
            {
                (0, 0): "chop",
                (-1, 0): "path",
                (1, 0): "path",
                (1, -1): "path",
            },
            start_xy=(0.0, 0.0),
        )
        frame = world.capture()
        snap = analyze_tile_grid(frame)
        self.assertEqual(snap.center.kind, "chop")
        self.assertEqual(snap.neighbors["west"].kind, "path")
        self.assertEqual(snap.neighbors["east"].kind, "path")
        self.assertEqual(snap.neighbors["north"].kind, "none")
        self.assertEqual(snap.neighbors["south"].kind, "none")
        # Bare dirt region on the right must produce zero false tile pixels.
        p_mask, c_mask, _ = segment_tiles_and_canopy(frame)
        self.assertEqual(int(np.count_nonzero(p_mask[:, 960:])), 0)
        self.assertEqual(int(np.count_nonzero(c_mask[:, 960:])), 0)

        # Custom wrap-around red brick chop-tile preset works without changing navigation code.
        custom_preset = resolve_tile_preset(
            {
                "name": "red_brick_chop",
                "label_zh": "浅蓝扇纹砖 + 红砖砍树点",
                "chop_ranges": [
                    {"h_min": 172, "h_max": 8, "s_min": 130, "s_max": 255, "v_min": 130, "v_max": 245}
                ],
            }
        )
        red_frame = frame.copy()
        ox, oy = PLAYER_TILE_CENTER_XY
        red_frame[oy - 30 : oy + 30, ox - 40 : ox + 40] = (45, 52, 210)  # Red brick in BGR
        red_snap = analyze_tile_grid(red_frame, preset=custom_preset)
        self.assertEqual(red_snap.center.kind, "chop")
        self.assertEqual(choose_next_grid_direction(red_snap, "east"), "east")

    def test_grid_skew_estimation_tracks_rotated_tile_ribbon(self) -> None:
        # Render a horizontal ground ribbon in isometric ground space, rotate by `target_deg`,
        # and project onto 1280x720 top-down screen coordinates (`y = oy + 0.75 * Y_ground`).
        ox, oy = PLAYER_TILE_CENTER_XY
        rect_ground = np.array(
            [[-280.0, -40.0], [280.0, -40.0], [280.0, 40.0], [-280.0, 40.0]],
            dtype=np.float32,
        )
        for target_deg in (-32.0, -16.0, 0.0, 14.0, 31.5):
            rad = math.radians(target_deg)
            c, s = math.cos(rad), math.sin(rad)
            rot_pts = np.empty_like(rect_ground)
            rot_pts[:, 0] = ox + rect_ground[:, 0] * c - rect_ground[:, 1] * s
            rot_pts[:, 1] = oy + 0.75 * (rect_ground[:, 0] * s + rect_ground[:, 1] * c)
            frame = np.full((720, 1280, 3), (32, 146, 120), dtype=np.uint8)
            cv2.fillConvexPoly(frame, np.round(rot_pts).astype(np.int32), (176, 192, 173))
            est = estimate_grid_skew_deg(frame)
            self.assertIsNotNone(est)
            assert est is not None
            self.assertLessEqual(abs(est - target_deg), 2.5)

        # An orthogonal L-shaped tile corner aligned at 0 deg must report ~0 deg (never ~30-45 deg!).
        l_frame = np.full((720, 1280, 3), (32, 146, 120), dtype=np.uint8)
        l_frame[420:480, 340:690] = (176, 192, 173)
        l_frame[200:480, 595:690] = (176, 192, 173)
        l_est = estimate_grid_skew_deg(l_frame)
        self.assertIsNotNone(l_est)
        assert l_est is not None
        self.assertLessEqual(abs(l_est), 1.5)

    def test_real_debug_screenshots_when_present(self) -> None:
        debug_dir = ROOT / "debug" / "chop_tree"
        f_pickup = debug_dir / "01_wood_pickup.jpg"
        f_chop = debug_dir / "02_chop_facing_tree.jpg"
        f_wheel = debug_dir / "03_tool_wheel.jpg"
        if not (f_pickup.is_file() and f_chop.is_file() and f_wheel.is_file()):
            self.skipTest("Local debug/chop_tree screenshots not present")

        im_pickup = cv2.resize(cv2.imread(str(f_pickup)), (1280, 720), interpolation=cv2.INTER_CUBIC)
        im_chop = cv2.resize(cv2.imread(str(f_chop)), (1280, 720), interpolation=cv2.INTER_CUBIC)
        im_wheel = cv2.resize(cv2.imread(str(f_wheel)), (1280, 720), interpolation=cv2.INTER_CUBIC)

        self.assertTrue(self.vision.is_axe_equipped(im_pickup))
        self.assertTrue(self.vision.is_axe_equipped(im_chop))
        slot = self.vision.find_wheel_axe_slot(im_wheel)
        self.assertIsNotNone(slot)
        assert slot is not None
        self.assertLessEqual(abs(slot[0] - 784), 10)
        self.assertLessEqual(abs(slot[1] - 444), 10)

        for img in (im_pickup, im_chop):
            snap = analyze_tile_grid(img)
            self.assertEqual(snap.center.kind, "chop")
            self.assertEqual(snap.neighbors["west"].kind, "path")
            self.assertEqual(snap.neighbors["east"].kind, "path")
            self.assertEqual(snap.neighbors["south"].kind, "none")

    def test_diagonal_home_planet_chop_tile_trunk_and_path_pursuit(self) -> None:
        from obsyc.agent.tree_chopping.vision import (
            any_tile_near_player,
            detect_adjacent_tree_trunk_xy,
            find_next_tile_waypoint,
            inspect_standing_chop_tile,
        )

        # Synthesize Home Planet scene: red dirt on right (H~9), dinosaur costume on center (H~28),
        # golden-tan chop tile under feet (H~18, R-G>=16), dark brown trunk at upper-left (545, 405),
        # and a 210-deg diagonal blue fan-stone path going down-left to (460, 640).
        frame = np.full((720, 1280, 3), (32, 146, 120), dtype=np.uint8)
        frame[:, 860:] = (80, 110, 195)  # Reddish Home Planet dirt (H~9)
        ox, oy = PLAYER_TILE_CENTER_XY
        # Diagonal path strip down-left
        cv2.line(frame, (ox - 45, oy + 40), (ox - 180, oy + 210), (143, 154, 144), thickness=64)
        # Tan chop tile under feet
        cv2.rectangle(frame, (ox - 44, oy - 30), (ox + 36, oy + 28), (62, 142, 204), -1)
        # Dinosaur yellow-green costume standing in the middle of the chop tile (H~28, BGR=(47, 163, 172))
        cv2.rectangle(frame, (ox - 18, oy - 65), (ox + 18, oy + 12), (47, 163, 172), -1)
        # Adjacent dark reddish-brown pine trunk at upper-left
        cv2.circle(frame, (ox - 92, oy - 42), 28, (30, 48, 82), -1)

        self.assertTrue(any_tile_near_player(frame))
        on_chop, chop_xy = inspect_standing_chop_tile(frame)
        self.assertTrue(on_chop)
        self.assertIsNotNone(chop_xy)

        trunk_xy = detect_adjacent_tree_trunk_xy(frame)
        self.assertIsNotNone(trunk_xy)
        assert trunk_xy is not None
        self.assertLess(trunk_xy[0], ox - 50)
        self.assertLess(trunk_xy[1], oy - 15)

        wp = find_next_tile_waypoint(frame, exclude_standing_chop=True)
        self.assertIsNotNone(wp)
        assert wp is not None
        self.assertEqual(wp.kind, "path")
        self.assertLess(wp.dir_xy[0], -0.3)
        self.assertGreater(wp.dir_xy[1], 0.3)

    def test_orthogonal_quarter_turn_visibility_and_direction_remap(self) -> None:
        from obsyc.agent.tree_chopping.vision import (
            evaluate_view_visibility,
            preferred_quarter_turn_for_open_foreground,
            rotate_cardinal_dir,
        )

        # Camera turn -90 deg CCW (-1) shifts world 'north' on screen to 'east'; +90 deg CW (+1) shifts 'north' to 'west'.
        self.assertEqual(rotate_cardinal_dir("north", -1), "east")
        self.assertEqual(rotate_cardinal_dir("east", -1), "south")
        self.assertEqual(rotate_cardinal_dir("north", 1), "west")
        self.assertEqual(rotate_cardinal_dir("west", 1), "south")

        # Simulate vertical tree column blocking foreground South & West while East is open lawn/beach.
        frame = np.full((720, 1280, 3), (32, 146, 120), dtype=np.uint8)
        frame[440:710, 360:830] = (50, 95, 58)  # Foreground tree canopy (HSV ~ 53, 120, 95)
        frame[150:455, 360:670] = (52, 110, 62)  # Upper tree canopy on West/North
        vis = evaluate_view_visibility(frame)
        self.assertTrue(vis.is_occluded)
        self.assertEqual(preferred_quarter_turn_for_open_foreground(vis), -1)

    def test_sunset_dinosaur_costume_does_not_self_trigger_chop_and_tracks_sunset_tiles(self) -> None:
        from obsyc.agent.tree_chopping.vision import (
            detect_cardinal_tree_direction,
            inspect_standing_chop_tile,
        )

        ox, oy = PLAYER_TILE_CENTER_XY
        # Sunset lawn grass background: HSV ~(28, 200, 81) -> BGR (18, 76, 81)
        frame = np.full((720, 1280, 3), (18, 76, 81), dtype=np.uint8)
        # Distant sunlit dirt patch in the woods (must be rejected by path-proximity guard)
        cv2.rectangle(frame, (1105, 240), (1185, 302), (62, 118, 168), -1)
        # Sunset lavender/slate-blue fan_stone road extending 4 tiles west and 1 tile east
        cv2.rectangle(frame, (ox - 430, oy - 32), (ox - 148, oy + 32), (160, 126, 122), -1)
        cv2.rectangle(frame, (ox - 48, oy - 32), (ox + 148, oy + 32), (156, 122, 124), -1)
        # Real sunset terracotta tan_square chop tile 1 step west (H~9, S~148, V~143 -> BGR (60, 83, 143))
        cv2.rectangle(frame, (ox - 142, oy - 31), (ox - 56, oy + 31), (60, 83, 143), -1)
        # Sunset-shifted dinosaur costume (H~19, S~180, V~122, orange spots) standing on the blue path tile!
        cv2.rectangle(frame, (611, 312), (674, 456), (36, 92, 128), -1)

        on_chop, _ = inspect_standing_chop_tile(frame)
        self.assertFalse(on_chop)

        snap = analyze_tile_grid(frame)
        self.assertEqual(snap.center.kind, "path")
        self.assertEqual(snap.neighbors["north"].kind, "none")
        self.assertEqual(snap.neighbors["west"].kind, "chop")
        self.assertEqual(snap.neighbors["east"].kind, "path")
        # Startup tie-breaker selects 'west' (adjacent chop tile & longer branch)!
        self.assertEqual(choose_next_grid_direction(snap, None), "west")

        # When standing on a sunset chop tile with a dark burgundy sunset tree trunk (H~176) to the north:
        chop_frame = np.full((720, 1280, 3), (18, 76, 81), dtype=np.uint8)
        cv2.rectangle(chop_frame, (ox - 46, oy - 32), (ox + 46, oy + 32), (60, 83, 143), -1)
        cv2.rectangle(chop_frame, (ox + 54, oy - 32), (ox + 245, oy + 32), (156, 122, 124), -1)
        cv2.rectangle(chop_frame, (611, 312), (670, 455), (36, 92, 128), -1)
        cv2.circle(chop_frame, (ox, oy - 82), 28, (32, 26, 56), -1)  # Sunset burgundy trunk (H~175)
        chop_snap = analyze_tile_grid(chop_frame)
        self.assertEqual(chop_snap.center.kind, "chop")
        self.assertEqual(chop_snap.neighbors["west"].kind, "none")
        self.assertEqual(detect_cardinal_tree_direction(chop_frame, grid=chop_snap), "north")

    def test_nighttime_moonlit_and_lantern_tiles_with_no_false_north_or_grass_canopy(self) -> None:
        ox, oy = PLAYER_TILE_CENTER_XY
        # Nighttime Home Planet lawn grass: BGR (28, 80, 56) -> HSV ~(43, 166, 80) (must NOT match canopy!)
        frame = np.full((720, 1280, 3), (28, 80, 56), dtype=np.uint8)
        # Nighttime purple beach on left: BGR (50, 48, 79) -> HSV ~(178, 99, 79)
        frame[:, :340] = (50, 48, 79)
        # Horizontal east-west blue fan_stone sitting slightly above oy (y=400..450, like Home Planet pitch):
        # Lantern-lit near player (HSV ~108, 120, 175) + moonlit high-S farther east (HSV ~110, 170, 155)
        frame[400:450, ox - 140 : ox + 52] = (175, 126, 92)
        frame[400:450, ox + 150 : ox + 360] = (155, 86, 52)
        # Cold-moonlit nighttime mocha tan_square chop tile 1 step east: BGR (64, 65, 81) -> HSV ~(2, 53, 81)
        frame[400:450, ox + 58 : ox + 142] = (64, 65, 81)

        p_mask, c_mask, f_mask = segment_tiles_and_canopy(frame)
        self.assertGreater(int(np.count_nonzero(p_mask)), 12000)
        self.assertGreater(int(np.count_nonzero(c_mask)), 2500)
        # Nighttime lawn grass must produce zero canopy occlusion!
        self.assertEqual(int(np.count_nonzero(f_mask)), 0)

        snap = analyze_tile_grid(frame)
        self.assertEqual(snap.center.kind, "path")
        # Top edge y=400 of the horizontal road must NEVER fake a 'north' path branch!
        self.assertEqual(snap.neighbors["north"].kind, "none")
        self.assertEqual(snap.neighbors["east"].kind, "chop")
        self.assertEqual(choose_next_grid_direction(snap, "east"), "east")

        # Deep-midnight scene: grass shifts to H~63, V~45 (must still produce 0 canopy occlusion),
        # royal-blue fan_stone reaches S~206, and tan_square becomes neutral slate-grey BGR(58, 60, 54).
        from obsyc.agent.tree_chopping.vision import evaluate_view_visibility

        mid_frame = np.full((720, 1280, 3), (20, 46, 16), dtype=np.uint8)  # Deep-midnight grass H~64, V~46, B-G=-26
        mid_frame[:, :280] = (50, 42, 46)  # Deep-midnight purple beach H~132, V~50
        mid_frame[415:468, ox - 140 : ox + 50] = (162, 84, 34)  # Royal-blue fan_stone HSV ~(108, 201, 162)
        mid_frame[415:468, ox + 150 : ox + 340] = (152, 80, 30)
        mid_frame[415:468, ox + 58 : ox + 142] = (58, 60, 54)  # Deep-midnight slate-grey tan_square
        mid_vis = evaluate_view_visibility(mid_frame)
        self.assertFalse(mid_vis.is_occluded)
        self.assertLess(mid_vis.foreground_canopy_ratio, 0.02)
        mid_snap = analyze_tile_grid(mid_frame)
        self.assertEqual(mid_snap.center.kind, "path")
        self.assertEqual(mid_snap.neighbors["east"].kind, "chop")


class TreeChoppingLoopTests(unittest.TestCase):
    def setUp(self) -> None:
        self.vision = TreeChoppingVision()

    def test_l_shaped_inline_route_rotates_road_forward_and_chops_inline_tiles_once(self) -> None:
        # Route: (0,0) path -> (1,0) inline CHOP #1 -> (2,0) corner path -> (2,-1) path -> (2,-2) inline CHOP #2 (tip)
        world = _VirtualTileWorld(
            {
                (0, 0): "path",
                (1, 0): "chop",
                (2, 0): "path",
                (2, -1): "path",
                (2, -2): "chop",
            },
            start_xy=(0.0, 0.0),
            axe_equipped=False,  # Also exercises startup `Tab` tool-wheel auto-equip!
            enable_camera_yaw=True,
        )

        def _fake_rel_cam(ctrl, dx: int, dy: int) -> bool:
            del ctrl
            world.camera_moves.append((dx, dy))
            if world.wheel_open:
                if dx > 80 and dy > 40:
                    world.wheel_highlighted = True
                return True
            if dx != 0:
                world.camera_yaw_deg += float(dx) / 17.2
            return True

        with (
            patch("obsyc.agent.navigation.controller.relative_camera", side_effect=_fake_rel_cam),
            patch("obsyc.agent.action.tree_chopping.relative_camera", side_effect=_fake_rel_cam),
        ):
            res = run_tree_chopping_loop(
                world,
                world,
                self.vision,
                chop_hits=3,
                chop_interval_s=1.0,
                pickup_hold_s=1.0,
                walk_step_s=0.22,
                max_steps_without_tree=80,
            )

        self.assertTrue(res.succeeded)
        self.assertEqual(res.stop_reason, "route_end")
        self.assertEqual(res.trees_chopped, 2)
        self.assertEqual(world.swings, 6)  # 3 swings per tree * 2 trees
        self.assertGreaterEqual(len(world.interact_holds), 2)
        self.assertTrue(all(abs(d - 1.0) < 1e-6 for d in world.interact_holds[:2]))
        self.assertTrue(world.axe_equipped)

    def test_offset_main_rail_with_north_spurs_and_corner_90_deg_camera_sync(self) -> None:
        # Full 3D-rotating simulation of the new architecture:
        # - Bottom main rail: (5,0) -> (4,0) -> (3,0) -> (2,0) -> (1,0) -> (0,0) [corner]
        #   * Spur #1 at (4,-1) with Tree #1 at (4,-2)
        #   * Spur #2 at (1,-1) with Tree #2 at (1,-2)
        # - Left vertical main rail turning North from (0,0): (0,-1) -> (0,-2) -> (0,-3) -> (0,-4) -> (0,-5) [end]
        #   * Spur #3 on the East side at (1,-4) with Tree #3 at (2,-4)
        # Starts with a +22 deg skewed camera yaw; at corner (0,0) must auto-rotate camera +90 deg so the
        # vertical leg becomes horizontal (`west`) and Spur #3 `(1,-4)` moves to `North` (`W`)!
        cells: dict[tuple[int, int], str] = {
            (x, 0): "path" for x in range(6)
        }
        for y in range(-1, -6, -1):
            cells[(0, y)] = "path"
        cells[(4, -1)] = "chop"
        cells[(1, -1)] = "chop"
        cells[(1, -4)] = "chop"
        trees = {(4, -2), (1, -2), (2, -4)}

        world = _VirtualTileWorld(
            cells,
            start_xy=(5.0, 0.0),
            axe_equipped=True,
            tree_cells=trees,
            camera_yaw_deg=-22.0,  # Initial +22 deg clockwise ground tilt on screen!
            enable_camera_yaw=True,
        )

        def _rot_cam(ctrl, dx: int, dy: int) -> bool:
            del ctrl
            world.camera_moves.append((dx, dy))
            if dx != 0:
                world.camera_yaw_deg += float(dx) / 17.2
            return True

        with (
            patch("obsyc.agent.navigation.controller.relative_camera", side_effect=_rot_cam),
            patch("obsyc.agent.action.tree_chopping.relative_camera", side_effect=_rot_cam),
        ):
            res = run_tree_chopping_loop(
                world,
                world,
                self.vision,
                chop_hits=3,
                chop_interval_s=1.0,
                pickup_hold_s=1.0,
                walk_step_s=0.22,
                max_steps_without_tree=90,
            )

        self.assertTrue(res.succeeded)
        self.assertEqual(res.stop_reason, "route_end")
        self.assertEqual(res.trees_chopped, 3)
        self.assertEqual(world.swings, 9)  # 3 trees * 3 swings
        self.assertGreaterEqual(len(world.interact_holds), 3)
        # Camera: initial -22 deg -> 0 (snap) -> -90 (west leg runs UP) -> 0 after the right-hand corner turn.
        self.assertAlmostEqual(world.camera_yaw_deg, 0.0, delta=4.0)
        # Finished near the dead-end tip (0, -5) of the rotated second leg!
        self.assertLessEqual(abs(world.wx - 0.0), 0.6)
        self.assertLessEqual(abs(world.wy - (-5.0)), 0.7)

    def test_wide_dinosaur_hood_five_tree_l_route_never_misses_first_middle_or_last_spur(self) -> None:
        # Mirrors the exact 19:04 live orchard: 4 trees along Leg 1 (first 2 cells from start, fourth 2 cells
        # before the L-corner) + 1 final tree on Leg 2 (2.5-3 cells after the 90-deg corner), with a 97-px-wide
        # green dinosaur costume hood (`x=602..699, y=260..465`) wider than an 84-px chop tile!
        cells: dict[tuple[int, int], str] = {(x, 0): "path" for x in range(14)}
        for y in range(-1, -5, -1):
            cells[(0, y)] = "path"
        spur_to_tree = {
            (11, -1): (11, -2),  # #1: first spot (2 cells from start)
            (8, -1): (8, -2),    # #2
            (5, -1): (5, -2),    # #3
            (2, -1): (2, -2),    # #4: 2 cells before L-corner (adjacent tree at -350 px visible during x-align!)
            (1, -3): (2, -3),    # #5: last spot on Leg 2 after +90 deg corner rotation
        }
        for sp in spur_to_tree:
            cells[sp] = "chop"

        world = _VirtualTileWorld(
            cells,
            start_xy=(13.0, 0.0),
            axe_equipped=True,
            tree_cells=set(spur_to_tree.values()),
            camera_yaw_deg=-88.0,  # Starts on vertical road with trees on East like 00_start.jpg!
            enable_camera_yaw=True,
        )
        orig_capture = world.capture
        swing_records = _install_swing_recorder(world)

        def _capture_with_wide_dino_hood() -> np.ndarray:
            img = orig_capture()
            if not world.wheel_open:
                cv2.rectangle(img, (602, 260), (699, 464), (42, 168, 128), -1)
            return img

        world.capture = _capture_with_wide_dino_hood  # type: ignore[method-assign]

        def _rot_cam(ctrl, dx: int, dy: int) -> bool:
            del ctrl
            world.camera_moves.append((dx, dy))
            if dx != 0:
                world.camera_yaw_deg += float(dx) / 17.2
            return True

        with (
            patch("obsyc.agent.navigation.controller.relative_camera", side_effect=_rot_cam),
            patch("obsyc.agent.action.tree_chopping.relative_camera", side_effect=_rot_cam),
        ):
            res = run_tree_chopping_loop(
                world,
                world,
                self.vision,
                chop_hits=3,
                chop_interval_s=1.0,
                pickup_hold_s=1.0,
                walk_step_s=0.22,
                max_steps_without_tree=140,
            )

        self.assertTrue(res.succeeded)
        self.assertEqual(res.stop_reason, "route_end")
        self.assertEqual(res.trees_chopped, 5)
        self.assertEqual(world.swings, 15)
        # Every tree is chopped once, from the road, on the spur's row, facing the spur's side (A/D tap).
        _assert_each_spur_chopped_once_facing_it(self, swing_records, spur_to_tree)

    def test_spurs_on_both_sides_including_same_row_pair_are_each_chopped_exactly_once(self) -> None:
        # Straight road running world-north from (0,0) to (0,-9); spurs on BOTH sides (A and D), including a
        # left+right pair on the same row (-5). Starts on a horizontal-looking camera (road to screen right).
        cells: dict[tuple[int, int], str] = {(0, y): "path" for y in range(0, -10, -1)}
        spur_to_tree = {
            (-1, -2): (-2, -2),  # left (A)
            (1, -3): (2, -3),    # right (D)
            (-1, -5): (-2, -5),  # left of same-row pair
            (1, -5): (2, -5),    # right of same-row pair
            (1, -8): (2, -8),    # right (D)
        }
        for sp in spur_to_tree:
            cells[sp] = "chop"
        world = _VirtualTileWorld(
            cells,
            start_xy=(0.0, 0.0),
            axe_equipped=True,
            tree_cells=set(spur_to_tree.values()),
            camera_yaw_deg=86.0,  # World north currently points to screen left.
            enable_camera_yaw=True,
        )
        swing_records = _install_swing_recorder(world)

        def _rot_cam(ctrl, dx: int, dy: int) -> bool:
            del ctrl
            if dx != 0:
                world.camera_yaw_deg += float(dx) / 17.2
            return True

        with (
            patch("obsyc.agent.navigation.controller.relative_camera", side_effect=_rot_cam),
            patch("obsyc.agent.action.tree_chopping.relative_camera", side_effect=_rot_cam),
        ):
            res = run_tree_chopping_loop(
                world,
                world,
                self.vision,
                chop_hits=3,
                walk_step_s=0.22,
                max_steps_without_tree=140,
            )

        self.assertTrue(res.succeeded)
        self.assertEqual(res.stop_reason, "route_end")
        self.assertEqual(res.trees_chopped, 5)
        self.assertEqual(world.swings, 15)
        _assert_each_spur_chopped_once_facing_it(self, swing_records, spur_to_tree)
        self.assertLessEqual(abs(world.wy - (-9.0)), 0.6)

    def test_road_colored_hair_over_the_north_cell_does_not_carry_the_walk_off_the_road(self) -> None:
        # Live 12-11 night run: light-blue hair matched the road color. The head lies over the north cell's
        # window, so the north cell read as road at a left turn and at the route end, and the character walked
        # straight on onto the grass (from ~2:30 in the recording).
        cells: dict[tuple[int, int], str] = {(0, y): "path" for y in range(0, -5, -1)}
        for x in range(-1, -6, -1):
            cells[(x, -4)] = "path"
        world = _VirtualTileWorld(cells, start_xy=(0.0, 0.0), axe_equipped=True, enable_camera_yaw=True)
        orig_capture = world.capture

        def _capture_with_road_colored_hair() -> np.ndarray:
            img = orig_capture()
            if not world.wheel_open:
                cv2.ellipse(img, (642, 352), (30, 40), 0, 0, 360, (176, 192, 173), -1)
            return img

        world.capture = _capture_with_road_colored_hair  # type: ignore[method-assign]
        # Standing on the corner: the road goes on west only.
        world.wx, world.wy = 0.0, -4.0
        grid = analyze_tile_grid(world.capture())
        self.assertEqual(grid.neighbors["north"].kind, "none")
        self.assertEqual(grid.neighbors["west"].kind, "path")
        world.wx, world.wy = 0.0, 0.0

        def _rot_cam(ctrl, dx: int, dy: int) -> bool:
            del ctrl, dy
            if dx != 0:
                world.camera_yaw_deg += float(dx) / 17.2
            return True

        with (
            patch("obsyc.agent.navigation.controller.relative_camera", side_effect=_rot_cam),
            patch("obsyc.agent.action.tree_chopping.relative_camera", side_effect=_rot_cam),
        ):
            res = run_tree_chopping_loop(world, world, self.vision, chop_hits=3, walk_step_s=0.22, max_steps_without_tree=80)

        self.assertTrue(res.succeeded)
        self.assertEqual(res.stop_reason, "route_end")
        self.assertLessEqual(math.hypot(world.wx - (-5.0), world.wy - (-4.0)), 0.6, (world.wx, world.wy))

    def test_task_tile_without_a_tree_is_left_after_one_swing_and_not_chopped_again(self) -> None:
        # Live 12-11 run: task tiles laid on both sides of the road, but only one side of the row has a tree.
        # With no trunk in front, each swing carried the character on past the empty tile, the road dropped out
        # of view, and the loop took the tile it had just left for a new one on the far side and swung there
        # too. Now one swing shows the empty tile: back to the road, remember it, count nothing.
        cells: dict[tuple[int, int], str] = {(0, y): "path" for y in range(0, -9, -1)}
        spur_to_tree = {(1, -2): (2, -2), (-1, -5): (-2, -5)}
        empty_spur = (-1, -2)  # Same row as the first tree, no tree beside it.
        for sp in (*spur_to_tree, empty_spur):
            cells[sp] = "chop"
        world = _VirtualTileWorld(
            cells,
            start_xy=(0.0, 0.0),
            axe_equipped=True,
            tree_cells=set(spur_to_tree.values()),
            swing_lunge_cells=0.45,
            trunk_radius_cells=1.4,
        )
        records = _install_swing_recorder(world)
        with (
            patch("obsyc.agent.navigation.controller.relative_camera", return_value=True),
            patch("obsyc.agent.action.tree_chopping.relative_camera", return_value=True),
        ):
            res = run_tree_chopping_loop(
                world,
                world,
                self.vision,
                chop_hits=3,
                walk_step_s=0.22,
                max_steps_without_tree=140,
            )

        self.assertTrue(res.succeeded)
        self.assertEqual(res.stop_reason, "route_end")
        self.assertEqual(res.trees_chopped, 2)
        at_empty = [r for r in records if math.hypot(r[0] - empty_spur[0], r[1] - empty_spur[1]) <= 0.6]
        self.assertEqual(len(at_empty), 1, f"swings at the empty tile: {at_empty}")
        self.assertEqual(world.swings, 7)
        tree_swings = [r for r in records if r not in at_empty]
        _assert_each_spur_chopped_once_facing_it(self, tree_swings, spur_to_tree)
        self.assertTrue(any("没有树" in m for m in world.logs), world.logs)
        self.assertLessEqual(abs(world.wy - (-8.0)), 0.6)

    def test_low_stamina_mid_chop_recovers_via_safe_eat_or_stops_when_disabled(self) -> None:
        world = _VirtualTileWorld({(0, 0): "chop"}, start_xy=(0.0, 0.0), axe_equipped=True)
        world.toasts_queue.append("没有力气时无法使用工具")

        def _fake_safe_eat(runtime, food_vision, frame, **kwargs):
            del runtime, food_vision
            # Exercise the callbacks exactly like the real `perform_safe_eat` does: `fn(frame) -> bool`.
            for cb_name in ("idle_hud_ready_fn", "pre_eat_ready_fn"):
                cb = kwargs.get(cb_name)
                if cb is not None:
                    self.assertIsInstance(cb(frame), bool)
            # Eating was triggered by the "没力气" toast alone, so it only counts once the toast is gone.
            toast_fn = kwargs.get("stamina_toast_active_fn")
            self.assertIsNotNone(toast_fn)
            self.assertTrue(toast_fn(frame))
            world.toasts_queue.clear()
            self.assertFalse(toast_fn(frame))
            return (True, 1, frame)

        with (
            patch("obsyc.agent.action.tree_chopping.relative_camera", return_value=True),
            patch("obsyc.agent.stamina.engine.perform_safe_eat", side_effect=_fake_safe_eat) as mock_eat,
        ):
            res = run_tree_chopping_loop(
                world,
                world,
                self.vision,
                chop_hits=3,
                auto_eat=True,
                align_camera=False,
                max_steps_without_tree=20,
            )

        self.assertTrue(res.succeeded)
        self.assertEqual(res.stop_reason, "route_end")
        self.assertEqual(res.trees_chopped, 1)
        self.assertEqual(res.food_eaten, 1)
        self.assertEqual(mock_eat.call_count, 1)
        # First swing triggered low-stamina toast and was retried after eating -> 1 + 3 = 4 total clicks.
        self.assertEqual(world.swings, 4)

        # With `auto_eat=False`, stops immediately and safely on low stamina.
        world_no_eat = _VirtualTileWorld({(0, 0): "chop"}, start_xy=(0.0, 0.0), axe_equipped=True)
        world_no_eat.toasts_queue.append("没有力气时无法使用工具")
        res_stop = run_tree_chopping_loop(
            world_no_eat,
            world_no_eat,
            self.vision,
            chop_hits=3,
            auto_eat=False,
            align_camera=False,
            max_steps_without_tree=20,
        )
        self.assertTrue(res_stop.succeeded)
        self.assertEqual(res_stop.stop_reason, "no_stamina")
        self.assertEqual(res_stop.trees_chopped, 0)

    def test_pickup_walking_onto_spur_returns_to_road_and_never_turns_off_route(self) -> None:
        # Live 20:00 run: holding `F` walked the character onto the chopped spur; the next loop re-chopped it as
        # a tile "under the feet", then read the road beside it as a left corner and walked off the route.
        # Route: road north (0,0)->(0,-8), right-hand corner, road east (0,-8)->(5,-8); trees all on the right.
        cells: dict[tuple[int, int], str] = {(0, y): "path" for y in range(0, -9, -1)}
        for x in range(1, 6):
            cells[(x, -8)] = "path"
        spur_to_tree = {
            (1, -2): (2, -2),
            (1, -5): (2, -5),
            (2, -7): (2, -6),  # After the right turn, the right-hand side is world south.
            (4, -7): (4, -6),
        }
        for sp in spur_to_tree:
            cells[sp] = "chop"
        world = _VirtualTileWorld(
            cells,
            start_xy=(0.0, 0.0),
            axe_equipped=True,
            tree_cells=set(spur_to_tree.values()),
            enable_camera_yaw=True,
            pickup_walks_onto_spur=True,
        )
        swing_records = _install_swing_recorder(world)

        def _rot_cam(ctrl, dx: int, dy: int) -> bool:
            del ctrl
            if dx != 0:
                world.camera_yaw_deg += float(dx) / 17.2
            return True

        with (
            patch("obsyc.agent.navigation.controller.relative_camera", side_effect=_rot_cam),
            patch("obsyc.agent.action.tree_chopping.relative_camera", side_effect=_rot_cam),
        ):
            res = run_tree_chopping_loop(
                world,
                world,
                self.vision,
                chop_hits=3,
                walk_step_s=0.22,
                max_steps_without_tree=160,
            )

        self.assertEqual(res.stop_reason, "route_end", world.logs[-6:])
        self.assertEqual(res.trees_chopped, 4)
        self.assertEqual(world.swings, 12)
        _assert_each_spur_chopped_once_facing_it(self, swing_records, spur_to_tree)
        # Turned right once (+90 deg), never left onto open ground.
        self.assertAlmostEqual(world.camera_yaw_deg, 90.0, delta=6.0)
        self.assertLessEqual(abs(world.wy - (-8.0)), 0.6)
        self.assertGreaterEqual(world.wx, 4.0)

    def test_start_on_end_of_horizontal_road_with_feet_low_in_tile_turns_road_up_first(self) -> None:
        # Live 20:43 run: started on the east end of a westward road, feet near the lower edge of the tile.
        # Road: (0,0) west to (-6,0), right-hand corner, north to (-6,-4). Trees north of leg 1 / east of leg 2.
        cells: dict[tuple[int, int], str] = {(x, 0): "path" for x in range(-6, 1)}
        for y in range(-1, -5, -1):
            cells[(-6, y)] = "path"
        spur_to_tree = {
            (-2, -1): (-2, -2),
            (-4, -1): (-4, -2),
            (-5, -3): (-4, -3),
        }
        for sp in spur_to_tree:
            cells[sp] = "chop"
        world = _VirtualTileWorld(
            cells,
            start_xy=(0.0, 0.35),
            axe_equipped=True,
            tree_cells=set(spur_to_tree.values()),
            enable_camera_yaw=True,
            pickup_walks_onto_spur=True,
        )
        swing_records = _install_swing_recorder(world)

        def _rot_cam(ctrl, dx: int, dy: int) -> bool:
            del ctrl
            if dx != 0:
                world.camera_yaw_deg += float(dx) / 17.2
            return True

        with (
            patch("obsyc.agent.navigation.controller.relative_camera", side_effect=_rot_cam),
            patch("obsyc.agent.action.tree_chopping.relative_camera", side_effect=_rot_cam),
        ):
            res = run_tree_chopping_loop(world, world, self.vision, chop_hits=3, walk_step_s=0.22, max_steps_without_tree=160)

        self.assertEqual(res.stop_reason, "route_end", world.logs[-6:])
        self.assertEqual(res.trees_chopped, 3)
        _assert_each_spur_chopped_once_facing_it(self, swing_records, spur_to_tree)
        # Startup rotated -90 deg (west runs up) before any step, the right-hand corner +90 deg; never a
        # late "left corner" taken after walking `W` off the start tile.
        self.assertAlmostEqual(world.camera_yaw_deg, 0.0, delta=6.0)
        self.assertTrue(any("主路竖直朝前" in line for line in world.logs), world.logs[:6])
        corner_logs = [line for line in world.logs if "90° 转角" in line]
        self.assertEqual(len(corner_logs), 1, corner_logs)
        self.assertIn("向右转", corner_logs[0])
        self.assertFalse(any("偏离主路" in line for line in world.logs), [x for x in world.logs if "偏离" in x])
        self.assertLessEqual(math.hypot(world.wx - (-6.0), world.wy - (-4.0)), 0.8)

    def test_trunk_slide_onto_chopped_spur_never_chops_it_again(self) -> None:
        # Live 21:00 run: near the road tip `W` pushed into a trunk and the game slid the character ~0.65 tile
        # sideways, half onto the spur it had just chopped; the memory did not follow and it was chopped again.
        cells: dict[tuple[int, int], str] = {(0, y): "path" for y in range(0, -7, -1)}
        spur_to_tree = {(1, -2): (2, -2), (1, -5): (2, -5)}
        for sp in spur_to_tree:
            cells[sp] = "chop"
        world = _VirtualTileWorld(
            cells,
            start_xy=(0.0, 0.0),
            axe_equipped=True,
            tree_cells=set(spur_to_tree.values()),
            enable_camera_yaw=True,
            slide_after_pickups=(2, 0.65),
        )
        swing_records = _install_swing_recorder(world)
        with _patched_camera(world):
            res = run_tree_chopping_loop(world, world, self.vision, chop_hits=3, walk_step_s=0.22, max_steps_without_tree=120)

        self.assertTrue(world._slide_done and world._slide_armed is None, "slide never happened")
        self.assertEqual(res.stop_reason, "route_end", world.logs[-6:])
        self.assertEqual(res.trees_chopped, 2, [x for x in world.logs if "砍树点" in x])
        _assert_each_spur_chopped_once_facing_it(self, swing_records, spur_to_tree)
        self.assertLessEqual(abs(world.wx), 0.35)

    def test_swings_are_spaced_tap_to_tap_by_the_interval(self) -> None:
        # 12-11 evening recording: one swing (raise, strike, pull the axe back out of the trunk) took ~1.4 s while the
        # taps came ~1.3 s apart (1.0 s plus the frame grab and stamina check in between), so the 2nd of 3 taps landed
        # mid-swing and was dropped: the tree took two hits. The check now comes out of the interval.
        cells: dict[tuple[int, int], str] = {(0, y): "path" for y in range(0, -5, -1)}
        spur_to_tree = {(1, -2): (2, -2)}
        cells.update({sp: "chop" for sp in spur_to_tree})
        world = _VirtualTileWorld(
            cells, start_xy=(0.0, 0.0), axe_equipped=True, tree_cells=set(spur_to_tree.values()), enable_camera_yaw=True
        )
        clock = [0.0]
        taps: list[float] = []
        orig_click, orig_capture = world.click_mouse, world.capture

        def _sleep(seconds: float) -> None:
            clock[0] += max(0.0, float(seconds))

        def _click(button: int, seconds: float = 0.05) -> bool:
            if button == 0:
                taps.append(clock[0])
            clock[0] += seconds
            return orig_click(button, seconds=seconds)

        def _capture() -> np.ndarray:
            clock[0] += 0.3  # A slow frame grab plus stamina check.
            return orig_capture()

        world.sleep = _sleep  # type: ignore[method-assign]
        world.click_mouse = _click  # type: ignore[method-assign]
        world.capture = _capture  # type: ignore[method-assign]
        with _patched_camera(world), patch.object(tc.time, "perf_counter", lambda: clock[0]):
            res = run_tree_chopping_loop(
                world, world, self.vision, chop_hits=3, chop_interval_s=1.7, walk_step_s=0.22, max_steps_without_tree=60
            )
        self.assertEqual(res.trees_chopped, 1, world.logs[-6:])
        self.assertEqual(len(taps), 3, taps)
        for gap in (taps[1] - taps[0], taps[2] - taps[1]):
            self.assertAlmostEqual(gap, 1.7, delta=0.01)

    def test_walk_trim_steers_back_onto_road_column(self) -> None:
        # The lateral trim rides on the `W` step (`A`/`D` held together with `W`), never a standing tap.
        cells: dict[tuple[int, int], str] = {(0, y): "path" for y in range(0, -9, -1)}
        world = _VirtualTileWorld(cells, start_xy=(0.3, 0.0), axe_equipped=True, enable_camera_yaw=True)
        with _patched_camera(world):
            res = run_tree_chopping_loop(world, world, self.vision, chop_hits=3, walk_step_s=0.22, max_steps_without_tree=60)
        self.assertEqual(res.stop_reason, "route_end", world.logs[-6:])
        self.assertLessEqual(abs(world.wx), 0.15)
        lateral = [dur for code, dur in world.key_holds if code in (ord("A"), ord("D"))]
        self.assertTrue(lateral, "no trim at all")
        self.assertTrue(all(d >= 0.08 for d in lateral), lateral)

    def test_axe_blob_flicker_at_route_end_stops_on_last_tile(self) -> None:
        # Live 23:48 run: the axe blade flickered in the "road ahead" window, and every end check took one
        # more step: the character ended four tiles past the last road tile.
        cells: dict[tuple[int, int], str] = {(0, y): "path" for y in range(0, -6, -1)}
        world = _VirtualTileWorld(cells, start_xy=(0.0, 0.0), axe_equipped=True, enable_camera_yaw=True, axe_blob_flicker=True)
        with _patched_camera(world):
            res = run_tree_chopping_loop(world, world, self.vision, chop_hits=3, walk_step_s=0.22, max_steps_without_tree=60)
        self.assertEqual(res.stop_reason, "route_end", world.logs[-6:])
        self.assertGreaterEqual(world.wy, -5.6)

    def test_fast_walker_chops_both_side_pairs_without_backward_taps_or_side_to_side_swings(self) -> None:
        # Live 23:48 run (spur pairs on both sides of every row): walking ~300 px/s with a ~0.08 s dead start
        # per key, not the assumed 160 px/s. Approach steps overshot the spur rows, and 0.08-0.14 s `S` taps
        # (mostly a turn in place) were repeated three times before 4 of the 20 chops.
        # Live 00:19 run: standing `A`/`D` taps glide ~25 px past release and a reversal tap mostly turns in
        # place, so a closed-loop recenter swung D -> A -> A -> D after every chop and parked the character
        # on the spur. The pickup only walks part of the way toward the log.
        cells: dict[tuple[int, int], str] = {(0, y): "path" for y in range(0, -10, -1)}
        spur_to_tree: dict[tuple[int, int], tuple[int, int]] = {}
        for row in (-2, -5, -8):
            spur_to_tree[(-1, row)] = (-2, row)
            spur_to_tree[(1, row)] = (2, row)
        for sp in spur_to_tree:
            cells[sp] = "chop"
        world = _VirtualTileWorld(
            cells,
            start_xy=(0.0, 0.0),
            axe_equipped=True,
            tree_cells=set(spur_to_tree.values()),
            enable_camera_yaw=True,
            pickup_walks_onto_spur=True,
            speed_cells_s=4.0,
            key_dead_s=0.08,
            lateral_gain=0.75,
            turn_dead_s=0.07,
            pickup_drift_y=-0.2,
            lateral_glide_cells=0.25,
            pickup_walk_fraction=0.4,
        )
        swing_records = _install_swing_recorder(world)
        with _patched_camera(world):
            res = run_tree_chopping_loop(world, world, self.vision, chop_hits=3, walk_step_s=0.22, max_steps_without_tree=120)

        self.assertEqual(res.stop_reason, "route_end", world.logs[-6:])
        self.assertEqual(res.trees_chopped, 6, [x for x in world.logs if "砍树点" in x])
        _assert_each_spur_chopped_once_facing_it(self, swing_records, spur_to_tree)
        backward = [dur for code, dur in world.key_holds if code == ord("S")]
        self.assertLessEqual(len(backward), 1, backward)
        # Between two pickups the character never taps one way and then back the other way.
        segment: list[str] = []
        for code in world.stand_lateral + [ord("F")]:
            if code == ord("F"):
                self.assertLessEqual(len(set(segment)), 1, (segment, world.stand_lateral))
                segment = []
            else:
                segment.append(chr(code))
        # "进站" + walk back per tree, plus at most one extra same-direction tap per row.
        self.assertLessEqual(len([c for c in world.stand_lateral if c != ord("F")]), 2 * 6 + 3, world.stand_lateral)
        self.assertLessEqual(abs(world.wx), 0.2)
        self.assertLessEqual(abs(world.wy - (-9.0)), 0.6)
        speeds = [float(x.split("速度=")[1].split()[0]) for x in world.logs if "速度=" in x]
        self.assertGreater(speeds[-1], 250.0, speeds)

    def test_camera_turning_by_itself_after_a_chop_is_realigned_before_moving_on(self) -> None:
        # Live 01:07 run: right after a tree fell the game camera turned ~20 deg by itself; the skewed view
        # read the side spur next to the feet as a chop tile under them (a bogus "north" chop), and later a
        # skewed road read as "off the road". The yaw is now re-checked as soon as the view looks off.
        cells: dict[tuple[int, int], str] = {(0, y): "path" for y in range(0, -10, -1)}
        spur_to_tree = {
            (-1, -2): (-2, -2),
            (1, -2): (2, -2),
            (-1, -5): (-2, -5),
            (1, -5): (2, -5),
            (1, -8): (2, -8),
        }
        for sp in spur_to_tree:
            cells[sp] = "chop"
        world = _VirtualTileWorld(
            cells,
            start_xy=(0.0, 0.0),
            axe_equipped=True,
            tree_cells=set(spur_to_tree.values()),
            enable_camera_yaw=True,
            pickup_walks_onto_spur=True,
            pickup_walk_fraction=0.4,
            yaw_kick_after_pickups=(1, 20.0),
        )
        swing_records = _install_swing_recorder(world)
        with _patched_camera(world):
            res = run_tree_chopping_loop(world, world, self.vision, chop_hits=3, walk_step_s=0.22, max_steps_without_tree=140)

        self.assertEqual(res.stop_reason, "route_end", world.logs[-6:])
        self.assertEqual(res.trees_chopped, 5, world.logs)
        _assert_each_spur_chopped_once_facing_it(self, swing_records, spur_to_tree)
        self.assertAlmostEqual(world.camera_yaw_deg % 360.0, 0.0, delta=5.0)
        self.assertLessEqual(abs(world.wx), 0.6)
        # Never walked `W` through a skewed view (it heads diagonally off the route).
        skewed = [round(y, 1) for y in world.forward_yaws if abs((y + 45.0) % 90.0 - 45.0) > 8.0]
        self.assertFalse(skewed, world.forward_yaws)

    def test_corner_hidden_under_canopy_is_turned_when_road_shows_further_out(self) -> None:
        # Live 09:31 run: the road turned right right under a tree canopy; the corner's east neighbor read as
        # canopy, nothing showed ahead, and the run stopped as "route end" although the road continued (it
        # showed again past the canopy on the same row).
        cells: dict[tuple[int, int], str] = {(0, y): "path" for y in range(0, -7, -1)}
        for x in range(1, 7):
            cells[(x, -6)] = "path"
        spur_to_tree = {(1, -2): (2, -2), (4, -7): (4, -8)}
        for sp in spur_to_tree:
            cells[sp] = "chop"
        world = _VirtualTileWorld(
            cells,
            start_xy=(0.0, 0.0),
            axe_equipped=True,
            tree_cells=set(spur_to_tree.values()),
            enable_camera_yaw=True,
            occluded_canopy_cells={(1, -6)},
        )
        swing_records = _install_swing_recorder(world)
        with _patched_camera(world):
            res = run_tree_chopping_loop(world, world, self.vision, chop_hits=3, walk_step_s=0.22, max_steps_without_tree=120)

        self.assertEqual(res.stop_reason, "route_end", world.logs[-8:])
        self.assertEqual(res.trees_chopped, 2, world.logs)
        _assert_each_spur_chopped_once_facing_it(self, swing_records, spur_to_tree)
        self.assertAlmostEqual(world.camera_yaw_deg, 90.0, delta=6.0)
        self.assertGreaterEqual(world.wx, 5.4)
        self.assertLessEqual(abs(world.wy - (-6.0)), 0.6)

    def test_corner_leg_fully_hidden_from_this_camera_angle_is_found_by_turning_the_camera(self) -> None:
        # A row of trees just south of the next leg hides all of it from the current camera angle (crowns are
        # drawn upward on screen). Rotating the camera toward it shows the leg before calling the end.
        cells: dict[tuple[int, int], str] = {(0, y): "path" for y in range(0, -7, -1)}
        for x in range(1, 8):
            cells[(x, -6)] = "path"
        world = _VirtualTileWorld(
            cells,
            start_xy=(0.0, 0.0),
            axe_equipped=True,
            tree_cells={(x, -5) for x in range(1, 9)},
            enable_camera_yaw=True,
        )
        with _patched_camera(world):
            res = run_tree_chopping_loop(world, world, self.vision, chop_hits=3, walk_step_s=0.22, max_steps_without_tree=120)

        self.assertEqual(res.stop_reason, "route_end", world.logs[-8:])
        self.assertAlmostEqual(world.camera_yaw_deg, 90.0, delta=6.0, msg=world.logs[-8:])
        self.assertGreaterEqual(world.wx, 6.4)
        self.assertLessEqual(abs(world.wy - (-6.0)), 0.6)

    def test_hidden_corner_with_canopy_past_the_road_end_turns_instead_of_probing_into_the_woods(self) -> None:
        # Live 09:43 run: the road turned right under a canopy and more canopy stood past the road's end. Canopy
        # probes walked ~1.5 cells into the woods, nothing could be seen from there and the run ended there.
        # The leg showed further out on the feet's row about one row ahead / behind of where the walk stopped.
        cells: dict[tuple[int, int], str] = {(0, y): "path" for y in range(0, -7, -1)}
        for x in range(1, 7):
            cells[(x, -6)] = "path"
        world = _VirtualTileWorld(
            cells,
            start_xy=(0.0, 0.0),
            axe_equipped=True,
            enable_camera_yaw=True,
            occluded_canopy_cells={(1, -6), (2, -6), (3, -6), (4, -6), (0, -7), (0, -8), (1, -7)},
        )
        min_wy = [0.0]
        orig_move = world._move

        def _tracking_move(dxs: float, dys: float) -> None:
            orig_move(dxs, dys)
            min_wy[0] = min(min_wy[0], world.wy)

        world._move = _tracking_move  # type: ignore[method-assign]
        with _patched_camera(world):
            res = run_tree_chopping_loop(world, world, self.vision, chop_hits=3, walk_step_s=0.22, max_steps_without_tree=120)

        self.assertEqual(res.stop_reason, "route_end", world.logs[-8:])
        self.assertAlmostEqual(world.camera_yaw_deg, 90.0, delta=6.0, msg=world.logs[-8:])
        self.assertGreaterEqual(world.wx, 5.4, world.logs[-8:])
        self.assertLessEqual(abs(world.wy - (-6.0)), 0.6)
        self.assertGreater(min_wy[0], -6.7, "walked past the corner into the canopy")

    def test_canopy_probes_that_find_no_road_are_walked_back_before_looking_around(self) -> None:
        # Same corner, but the new leg is hidden from this camera angle altogether and canopy stands past the
        # road's end: the probes walk into it and find nothing. They must be walked back to the road's last
        # tile, where turning the camera shows the leg.
        cells: dict[tuple[int, int], str] = {(0, y): "path" for y in range(0, -7, -1)}
        for x in range(1, 8):
            cells[(x, -6)] = "path"
        world = _VirtualTileWorld(
            cells,
            start_xy=(0.0, 0.0),
            axe_equipped=True,
            enable_camera_yaw=True,
            start_view_canopy_cells={(x, -6) for x in range(1, 8)} | {(0, -7), (0, -8), (1, -7)},
        )
        with _patched_camera(world):
            res = run_tree_chopping_loop(world, world, self.vision, chop_hits=3, walk_step_s=0.22, max_steps_without_tree=120)

        self.assertEqual(res.stop_reason, "route_end", world.logs[-8:])
        self.assertAlmostEqual(world.camera_yaw_deg, 90.0, delta=6.0, msg=world.logs[-10:])
        self.assertGreaterEqual(world.wx, 6.4, world.logs[-8:])
        self.assertLessEqual(abs(world.wy - (-6.0)), 0.6)

    def test_spur_beside_the_next_leg_does_not_pull_the_walk_past_the_corner(self) -> None:
        # Live 10:07 run: the road turned left; a task tile sat beside the new leg just past the corner, and a
        # mushroom's road-colored name label floated in the "road ahead" window while standing on the corner.
        # The walk went on past the corner onto the grass, chopped two trees from off the road, then turned.
        cells: dict[tuple[int, int], str] = {(0, y): "path" for y in range(0, -7, -1)}
        for x in range(-1, -8, -1):
            cells[(x, -6)] = "path"
        spur_to_tree = {(-2, -7): (-2, -8), (-4, -5): (-4, -4)}
        for sp in spur_to_tree:
            cells[sp] = "chop"
        world = _VirtualTileWorld(
            cells,
            start_xy=(0.0, 0.0),
            axe_equipped=True,
            tree_cells=set(spur_to_tree.values()),
            enable_camera_yaw=True,
            pickup_labels={(-1.0, -6.0)},  # A mushroom's name label floats into the "road ahead" window.
        )
        min_wy = [0.0]
        orig_move = world._move

        def _tracking_move(dxs: float, dys: float) -> None:
            orig_move(dxs, dys)
            if world.wx > -0.4:  # Still on the old leg's column (the spur at (-2, -7) is stepped onto later).
                min_wy[0] = min(min_wy[0], world.wy)

        world._move = _tracking_move  # type: ignore[method-assign]
        swing_records = _install_swing_recorder(world)
        with _patched_camera(world):
            res = run_tree_chopping_loop(world, world, self.vision, chop_hits=3, walk_step_s=0.22, max_steps_without_tree=120)

        self.assertEqual(res.stop_reason, "route_end", world.logs[-8:])
        self.assertEqual(res.trees_chopped, 2, world.logs)
        _assert_each_spur_chopped_once_facing_it(self, swing_records, spur_to_tree)
        self.assertAlmostEqual(world.camera_yaw_deg, -90.0, delta=6.0, msg=world.logs[-8:])
        self.assertGreater(min_wy[0], -6.55, "walked past the corner onto the grass")
        self.assertLessEqual(world.wx, -6.4)

    def test_vitality_exhausted_after_pickup_stops_cleanly(self) -> None:
        # The game's real stop toast on a friend's island (same check as fishing, upstream #260).
        world = _VirtualTileWorld(
            {(0, 0): "chop", (1, 0): "path", (2, 0): "chop"},
            start_xy=(0.0, 0.0),
            axe_equipped=True,
        )
        orig_wait = world.wait

        def _wait_then_toast(seconds: float, restore: bool = False) -> None:
            orig_wait(seconds, restore=restore)
            if world.interact_holds:
                world.toasts_queue = ["联机生机值已耗尽"]

        world.wait = _wait_then_toast  # type: ignore[method-assign]
        res = run_tree_chopping_loop(
            world,
            world,
            self.vision,
            chop_hits=3,
            align_camera=False,
            max_steps_without_tree=30,
        )
        self.assertTrue(res.succeeded)
        self.assertEqual(res.stop_reason, "vitality_exhausted")
        self.assertEqual(res.trees_chopped, 1)
        # "背包已满" style texts never show in game (upstream #265) and no longer stop the task.
        world.toasts_queue = ["背包已满，无法拾取"]
        frame = world.capture()
        self.assertFalse(tc._has_vitality_exhausted_toast(world, frame))
        world.toasts_queue = ["联机生机值已耗尽"]
        self.assertTrue(tc._has_vitality_exhausted_toast(world, frame))

    def test_step_budget_starts_over_at_every_tree_so_a_long_route_is_walked_to_its_end(self) -> None:
        # Live 12-17 run: one 600-step budget for the whole run stopped it at its 205th tree, mid-route.
        cells, spur_to_tree = _road_with_a_task_tile_every_third_row(24)
        world = _VirtualTileWorld(
            cells, start_xy=(0.0, 0.0), axe_equipped=True, tree_cells=set(spur_to_tree.values())
        )
        with _patched_camera(world):
            res = run_tree_chopping_loop(
                world, world, self.vision, chop_hits=3, walk_step_s=0.22, max_steps_without_tree=10
            )
        self.assertEqual((res.succeeded, res.stop_reason, res.trees_chopped), (True, "route_end", 8), world.logs[-3:])
        self.assertGreater(res.grid_steps, 30)  # Three budgets' worth of steps in all.

    def test_task_tiles_without_trees_do_not_start_the_step_budget_over(self) -> None:
        # Only a tree coming down counts: a loop road walked round again, its trees already down, has to stop.
        cells, _ = _road_with_a_task_tile_every_third_row(40)
        world = _VirtualTileWorld(
            cells, start_xy=(0.0, 0.0), axe_equipped=True, swing_lunge_cells=0.45, trunk_radius_cells=1.4
        )
        with _patched_camera(world):
            res = run_tree_chopping_loop(
                world, world, self.vision, chop_hits=3, walk_step_s=0.22, max_steps_without_tree=10
            )
        self.assertEqual(
            (res.succeeded, res.stop_reason, res.trees_chopped, res.grid_steps),
            (False, "steps_without_tree", 0, 10),
        )
        self.assertGreaterEqual(sum("没有树" in m for m in world.logs), 2, world.logs)
        self.assertIn("连续 10 步没有砍到树", world.logs[-1])

    def test_ensure_axe_equipped_returns_immediately_when_already_holding_axe(self) -> None:
        world = _VirtualTileWorld({(0, 0): "path"}, axe_equipped=True)
        self.assertTrue(ensure_axe_equipped(world, world, self.vision))

    def test_task_config_pipeline_and_action_wiring(self) -> None:
        interface = json.loads((ROOT / "interface.json").read_text(encoding="utf-8-sig"))
        self.assertIn("tasks/TreeChopping.json", interface["import"])

        task_cfg = json.loads((ROOT / "tasks" / "TreeChopping.json").read_text(encoding="utf-8-sig"))
        task_map = {item["name"]: item for item in task_cfg["task"]}
        self.assertIn("tree_chopping", task_map)
        self.assertEqual(task_map["tree_chopping"]["entry"], "Obsyc_TreeChopping")
        # White-line routes by default; legacy colored-tile and detector-toggle options have been pruned.
        self.assertIn("TreeChopping_Route", task_map["tree_chopping"]["option"])
        for removed in (
            "TreeChopping_PathTile",
            "TreeChopping_PathTileCustomHsv",
            "TreeChopping_ChopTile",
            "TreeChopping_ChopTileCustomHsv",
            "TreeChopping_LineDetector",
            "TreeChopping_BlindAutoEat",
        ):
            self.assertNotIn(removed, task_cfg["option"])
        route_opt = task_cfg["option"]["TreeChopping_Route"]
        self.assertEqual(route_opt["default_case"], "line")
        route_cases = {case["name"]: case for case in route_opt["cases"]}
        self.assertEqual(set(route_cases.keys()), {"line", "low_angle_backward", "blind", "orchard_select"})
        for name, case in route_cases.items():
            self.assertEqual(
                case["pipeline_override"]["Obsyc_TreeChopping"]["custom_action_param"]["route_style"], name
            )
            self.assertIn("TreeChopping_AutoEat", case["option"])
        # One setting: how long the one press of the attack button lasts per tree (it replaced the tap spacing).
        self.assertIn("TreeChopping_ChopHold", route_cases["line"]["option"])
        self.assertNotIn("TreeChopping_ChopInterval", task_map["tree_chopping"]["option"])
        hold_input = task_cfg["option"]["TreeChopping_ChopHold"]["inputs"][0]
        self.assertEqual(hold_input["default"], "3.5")
        self.assertEqual(
            task_cfg["option"]["TreeChopping_ChopHold"]["pipeline_override"]["Obsyc_TreeChopping"][
                "custom_action_param"
            ]["chop_hold_s"],
            "{seconds}",
        )

        common = json.loads((ROOT / "resource" / "pipeline" / "common.json").read_text(encoding="utf-8-sig"))
        self.assertIn("Obsyc_TreeChopping", common)
        self.assertEqual(common["Obsyc_TreeChopping"]["custom_action"], "obsyc.tree_chopping")
        self.assertEqual(common["Obsyc_TreeChopping"]["custom_action_param"]["chop_hits"], 3)
        self.assertEqual(common["Obsyc_TreeChopping"]["custom_action_param"]["chop_interval_s"], 1.7)
        self.assertEqual(common["Obsyc_TreeChopping"]["custom_action_param"]["chop_hold_s"], 3.5)
        self.assertEqual(common["Obsyc_TreeChopping"]["custom_action_param"]["path_tile"], "square_stone")
        self.assertEqual(common["Obsyc_TreeChopping"]["custom_action_param"]["chop_tile"], "tan_square")
        self.assertEqual(common["Obsyc_TreeChopping"]["custom_action_param"]["route_style"], "line")

        main_src = (ROOT / "src" / "obsyc" / "agent" / "main.py").read_text(encoding="utf-8")
        self.assertIn("import obsyc.agent.action.tree_chopping", main_src)

        zh_i18n = json.loads((ROOT / "resource" / "i18n" / "zh_cn.json").read_text(encoding="utf-8-sig"))
        en_i18n = json.loads((ROOT / "resource" / "i18n" / "en_us.json").read_text(encoding="utf-8-sig"))
        self.assertEqual(zh_i18n["task.tree_chopping.label"], "自动砍树")
        self.assertEqual(en_i18n["task.tree_chopping.label"], "Auto Tree Chopping")
        for case in route_opt["cases"]:
            self.assertIn(case["label"][1:], zh_i18n)
            self.assertIn(case["label"][1:], en_i18n)
        self.assertIn("绿茵场", zh_i18n["task.tree_chopping.description"])

        captured: dict[str, object] = {}

        def _fake_loop(runtime, adapter, vision, **kwargs):
            del runtime, adapter, vision
            captured.update(kwargs)
            return SimpleNamespace(succeeded=True)

        fake_ctx = SimpleNamespace(
            tasker=SimpleNamespace(controller=SimpleNamespace(info={"type": "linux"})),
            get_node_data=lambda name: {},  # No display-profile node: windowed.
        )
        fake_argv = SimpleNamespace(
            node_name="Obsyc_TreeChopping",
            custom_action_param=json.dumps(
                {
                    "route_style": "tiles",
                    "path_tile": "custom",
                    "custom_path_hsv": "38-108, 14-68, 135-226",
                    "chop_tile": "custom",
                    "custom_chop_hsv": "170-10, 120-255, 130-245",
                    "chop_hits": 4,
                    "chop_interval_s": "1.25",  # The option substitutes the typed text.
                    "pickup_hold_s": 1.5,
                    "auto_eat": False,
                    "max_steps_without_tree": 3,  # Raised to the 10-step floor.
                }
            ),
        )
        action_logs: list[str] = []
        fake_runtime = SimpleNamespace(
            log=lambda msg, *args, **kwargs: action_logs.append(msg),
            context=fake_ctx,
            controller=SimpleNamespace(info={"type": "linux"}),
            stopped=False,
            capture_vertical_scale=1.0,
            game_keys=GameKeys(),
            _foreground_input=lambda: SimpleNamespace(),
        )
        action = TreeChoppingAction()
        with (
            patch("obsyc.agent.action.tree_chopping.Runtime", return_value=fake_runtime),
            patch("obsyc.agent.action.tree_chopping.run_tree_chopping_loop", side_effect=_fake_loop),
        ):
            ok = TreeChoppingAction.run.__wrapped__(action, fake_ctx, fake_argv)

        self.assertTrue(ok)
        self.assertTrue(action_logs and action_logs[0].startswith("自动砍树（版本 "), action_logs)
        self.assertEqual(captured["chop_hits"], 4)
        self.assertAlmostEqual(float(captured["chop_interval_s"]), 1.25)
        for raw, want in ((None, 1.7), ("", 1.7), ("abc", 1.7), ("nan", 1.7), (" 2.5 ", 2.5), ("0.1", 0.5), (9, 5.0)):
            self.assertAlmostEqual(tc._parse_chop_interval_s(raw), want, msg=repr(raw))
        self.assertAlmostEqual(float(captured["pickup_hold_s"]), 1.5)
        self.assertIs(captured["auto_eat"], False)
        self.assertEqual(captured["max_steps_without_tree"], 10)
        self.assertEqual(captured["route_style"], "tiles")
        resolved = captured["tile_preset"]
        self.assertEqual(getattr(resolved, "chop_ranges")[0].h_min, 170)
        self.assertEqual(getattr(resolved, "chop_ranges")[0].h_max, 10)

        # The pipeline's own defaults: the white-line route, no tile preset.
        captured.clear()
        fake_argv.custom_action_param = json.dumps(common["Obsyc_TreeChopping"]["custom_action_param"])
        with (
            patch("obsyc.agent.action.tree_chopping.Runtime", return_value=fake_runtime),
            patch("obsyc.agent.action.tree_chopping.run_tree_chopping_loop", side_effect=_fake_loop),
        ):
            self.assertTrue(TreeChoppingAction.run.__wrapped__(action, fake_ctx, fake_argv))
        self.assertEqual(captured["route_style"], "line")
        self.assertIsNone(captured["tile_preset"])
        self.assertEqual(captured["pickup_hold_s"], 1.0)
        self.assertIs(captured["pickup_on_move"], False)
        # The pipeline leaves the step budget per tree to the code's default.
        self.assertNotIn("max_steps_without_tree", common["Obsyc_TreeChopping"]["custom_action_param"])
        self.assertEqual(captured["max_steps_without_tree"], tc.DEFAULT_MAX_STEPS_WITHOUT_TREE)

        for route in ("line", "low_angle_backward", "tiles"):
            with (
                self.subTest(route=route),
                patch.object(tc, "Runtime", return_value=fake_runtime),
                patch.object(tc, "run_tree_chopping_loop", side_effect=_fake_loop),
                patch("obsyc.agent.action.tree_chopping_low_angle.run_low_angle_backward_route", side_effect=_fake_loop),
            ):
                captured.clear()
                fake_argv.custom_action_param = json.dumps({"route_style": route, "pickup_on_move": True})
                self.assertTrue(TreeChoppingAction.run.__wrapped__(action, fake_ctx, fake_argv))
                self.assertIs(captured["pickup_on_move"], True)
                fake_argv.custom_action_param = json.dumps(
                    {"route_style": route, "auto_pickup": False, "pickup_on_move": True}
                )
                self.assertTrue(TreeChoppingAction.run.__wrapped__(action, fake_ctx, fake_argv))
                self.assertIsNone(captured["pickup_hold_s"])
                self.assertIs(captured["pickup_on_move"], False)
                fake_argv.custom_action_param = json.dumps({"route_style": route, "pickup_on_move": "false"})
                self.assertFalse(TreeChoppingAction.run.__wrapped__(action, fake_ctx, fake_argv))



class _FakeBindings:
    def __init__(self, **overrides: Binding) -> None:
        self._map = {
            "forward": Binding("key", ord("W")),
            "backward": Binding("key", ord("S")),
            "left": Binding("key", ord("A")),
            "interact": Binding("key", ord("F")),
            **overrides,
        }

    def get(self, name: str) -> Binding:
        return self._map[name]


class _StopDuringHoldAdapter:
    """Mimics `ForegroundInput`: once stopped, `check()` (and so `_down`/`_up`) raises."""

    pressed = ForegroundInput.pressed
    generation = 0

    def foreground(self) -> bool:
        return not self.stopped

    def __init__(self, bindings: _FakeBindings, *, stop_during_wait: bool) -> None:
        self.bindings = bindings
        self.stopped = False
        self.stop_during_wait = stop_during_wait
        self.waits: list[float] = []
        self.held: list[tuple[str, int]] = []
        self.buttons: set[int] = set()
        self.released: list[tuple[str, int]] = []

    def check(self) -> None:
        if self.stopped:
            raise NavigationError("已停止导航。")

    def _down(self, binding: Binding) -> None:
        self.check()
        self.held.append((binding.kind, binding.code))

    def _up(self, binding: Binding) -> None:
        self.check()
        self.released.append((binding.kind, binding.code))

    def wait(self, seconds: float, *, restore: bool = True) -> None:
        del restore
        self.waits.append(seconds)
        if self.stop_during_wait:
            self.stopped = True
            raise TaskStopped("任务已停止。")

    def release_key(self, key: int) -> None:
        self.released.append(("key", key))

    def release_mouse(self, button: int) -> None:
        self.released.append(("mouse", button))

    def click_mouse(self, button: int, seconds: float = 0.05) -> bool:
        if not 0.01 <= seconds <= 1:
            raise NavigationError("鼠标点击参数无效。")
        del button
        return True


class TreeChoppingSafetyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.vision = TreeChoppingVision()

    def test_travel_pickup_only_holds_for_plain_pickup_and_respects_the_binding(self) -> None:
        runtime = Mock(stopped=False)
        adapter = _StopDuringHoldAdapter(_FakeBindings(interact=Binding("mouse", 3)), stop_during_wait=False)
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        _stamp_interact(frame, pickup=False)
        detector = tc.PickupDetector()
        for label in ("拾取雪球", "采摘", "打开", "拾取铃铛", "对话", "拾取"):
            runtime.ocr.return_value = [SimpleNamespace(text=label, box=(875, 430, 60, 30))]
            tc.pickup_on_walk_frame(runtime, adapter, detector, frame)
            self.assertEqual(adapter.waits, [tc.HOLD_SECONDS] if label == "拾取" else [])
        self.assertEqual(adapter.released, [("mouse", 3)])
        runtime.capture.assert_not_called()
        runtime.sleep.assert_not_called()

    def test_travel_pickup_rejects_stale_prompt_and_releases_on_stop(self) -> None:
        runtime = Mock(stopped=False)
        adapter = _StopDuringHoldAdapter(_FakeBindings(), stop_during_wait=True)
        detector = Mock(ready=True)

        def pause(*args, **kwargs):
            adapter.generation += 1
            return tc.PickupHit("template", "拾取")

        detector.probe.side_effect = pause
        tc.pickup_on_walk_frame(runtime, adapter, detector, Mock())
        self.assertEqual(adapter.waits, [])
        detector.probe.side_effect = None
        detector.probe.return_value = tc.PickupHit("template", "拾取")
        with self.assertRaises(TaskStopped):
            tc.pickup_on_walk_frame(runtime, adapter, detector, Mock())
        self.assertEqual(adapter.released, [("key", ord("F"))])

    def test_trace_frames_are_saved_only_in_developer_mode(self) -> None:
        frame = np.full((720, 1280, 3), 90, dtype=np.uint8)
        diagnostics.image_policy()  # Cached from the real resource folder before ROOT is redirected.
        with tempfile.TemporaryDirectory() as tmp, patch.object(diagnostics, "ROOT", Path(tmp)):
            with patch.dict(os.environ, {"PI_OBSYC_DEV_MODE": "0"}):
                tc._save_trace_snapshot("00_start", frame)
                tc._save_trace_step(1, frame)
            self.assertEqual(list(Path(tmp).rglob("*.jpg")), [])
            with patch.dict(os.environ, {"PI_OBSYC_DEV_MODE": "1"}):
                tc._save_trace_snapshot("00_start", frame)
                tc._save_trace_step(1, frame)
            saved = sorted(f.relative_to(tmp).as_posix() for f in Path(tmp).rglob("*.jpg"))
        # Directly in `debug/vision/`: the app's log export packs only that level (not subfolders), and its log
        # cleanup and storage budget cover the folder.
        self.assertEqual(
            saved,
            ["debug/vision/chop_tree_trace_00_start.jpg", "debug/vision/chop_tree_trace_seq_001.jpg"],
        )
        with tempfile.TemporaryDirectory() as tmp, patch.object(diagnostics, "ROOT", Path(tmp)):
            with patch.dict(os.environ, {"PI_OBSYC_DEV_MODE": "1"}):
                for idx in range(tc.TRACE_SEQ_KEEP + 3):
                    tc._save_trace_step(idx, frame)
                kept = sorted(f.name for f in (Path(tmp) / "debug" / "vision").glob("chop_tree_trace_seq_*.jpg"))
                self.assertEqual(len(kept), tc.TRACE_SEQ_KEEP)
                self.assertEqual(kept[0], "chop_tree_trace_seq_003.jpg")
                tc._save_trace_snapshot("00_start", frame)
                tc._reset_trace_sequence()  # A new run drops the old steps, keeps its own start frame.
                left = sorted(f.name for f in (Path(tmp) / "debug" / "vision").glob("*.jpg"))
            self.assertEqual(left, ["chop_tree_trace_00_start.jpg"])

    def test_step_log_marks_an_empty_side_under_a_canopy(self) -> None:
        self.assertEqual(tc._cell_log(SimpleNamespace(kind="none", canopy_ratio=0.85)), "none/冠0.85")
        self.assertEqual(tc._cell_log(SimpleNamespace(kind="none", canopy_ratio=0.10)), "none")
        self.assertEqual(tc._cell_log(SimpleNamespace(kind="chop", canopy_ratio=0.85)), "chop")

    def test_stop_during_a_timed_hold_still_releases_the_key_and_keeps_the_stop_error(self) -> None:
        adapter = _StopDuringHoldAdapter(_FakeBindings(), stop_during_wait=True)
        with self.assertRaises(TaskStopped):
            tc._hold_binding_timed(adapter, "interact", 1.0)
        self.assertEqual(adapter.released, [("key", ord("F"))])

        adapter = _StopDuringHoldAdapter(_FakeBindings(), stop_during_wait=True)
        with self.assertRaises(TaskStopped):
            tc._walk_forward_with_trim(adapter, 0.4, "left", 0.2)
        self.assertEqual(adapter.released, [("key", ord("A")), ("key", ord("W"))])

    def test_mouse_bound_actions_can_be_held_longer_than_a_click(self) -> None:
        # Players may rebind interact / backward to a mouse button; a 1.5 s hold is not a click.
        adapter = _StopDuringHoldAdapter(
            _FakeBindings(interact=Binding("mouse", 3)),
            stop_during_wait=False,
        )
        tc._hold_binding_timed(adapter, "interact", 1.5)
        self.assertEqual(adapter.held, [("mouse", 3)])
        self.assertEqual(adapter.waits, [1.5])
        self.assertEqual(adapter.released, [("mouse", 3)])

    def test_manual_stop_is_reported_as_stopped_not_as_the_step_budget(self) -> None:
        cells = {(0, -y): "path" for y in range(0, 40)}
        world = _VirtualTileWorld(cells, start_xy=(0.0, 0.0), axe_equipped=True)
        real_capture = world.capture
        captures = [0]

        def _capture_then_stop() -> np.ndarray:
            captures[0] += 1
            if captures[0] >= 8:
                world.stopped = True
            return real_capture()

        world.capture = _capture_then_stop
        with patch("obsyc.agent.action.tree_chopping.relative_camera", return_value=True):
            res = run_tree_chopping_loop(world, world, self.vision, align_camera=False, max_steps_without_tree=600)
        self.assertFalse(res.succeeded)
        self.assertEqual(res.stop_reason, "stopped")
        self.assertFalse(any("没有砍到树" in line for line in world.logs), world.logs[-4:])
        self.assertTrue(any("自动砍树已停止" in line for line in world.logs), world.logs[-4:])

    def test_segment_cache_sees_a_change_inside_the_old_sampling_gaps_of_a_reused_buffer(self) -> None:
        buf = np.full((720, 1280, 3), (40, 160, 60), dtype=np.uint8)  # Plain grass.
        before = segment_tiles_and_canopy(buf, preset="fan_stone_tan")[1]
        # A capture buffer reused in place: a tan tile lands between the old 53 x 67 px sample points.
        tan = cv2.cvtColor(np.uint8([[[20, 160, 210]]]), cv2.COLOR_HSV2BGR)[0, 0]
        buf[425:477, 805:871] = tan
        after = segment_tiles_and_canopy(buf, preset="fan_stone_tan")[1]
        self.assertEqual(int(np.count_nonzero(before[425:477, 805:871])), 0)
        self.assertGreater(int(np.count_nonzero(after[425:477, 805:871])), 2000)

    def test_gray_square_stone_road_is_read_as_the_path(self) -> None:
        # Colors of the build menu's grey "四方砖路" swatch (S 6-17, V 136-191): light slabs, darker seams.
        preset = build_tile_preset(path_tile="square_stone", chop_tile="tan_square")
        ox, oy = PLAYER_TILE_CENTER_XY
        frame = np.full((720, 1280, 3), (40, 150, 70), dtype=np.uint8)
        frame[100:720, ox - 50 : ox + 50] = (176, 178, 181)
        frame[100:720:38, ox - 50 : ox + 50] = (136, 138, 141)
        tan = cv2.cvtColor(np.uint8([[[20, 160, 210]]]), cv2.COLOR_HSV2BGR)[0, 0]
        frame[oy - 37 : oy + 37, ox - 150 : ox - 50] = tan
        calibration = calibrate_path_lab_anchor(frame, preset=preset)
        self.assertIsNotNone(calibration)
        grid = analyze_tile_grid(frame, preset=preset, calibration=calibration)
        self.assertEqual(grid.center.kind, "path")
        self.assertEqual(grid.neighbors["north"].kind, "path")
        self.assertEqual(grid.neighbors["west"].kind, "chop")
        # The old default (light-blue fan stone) does not take this grey road for a path.
        self.assertNotEqual(analyze_tile_grid(frame, preset="fan_stone_tan").neighbors["north"].kind, "path")

    def test_square_stone_in_sun_and_shade_is_path_and_bright_lawn_is_not_canopy(self) -> None:
        # 12-11 run on the grey road: in tree shade the stone reads cool blue-grey, in direct sun warm beige
        # (S ~60). Only the shaded half was path, so the sunlit tile past the head read "nothing ahead" and the
        # run ended one tile short of a corner; and the sunlit lawn read as canopy almost everywhere.
        preset = build_tile_preset(path_tile="square_stone", chop_tile="tan_square")
        ox, oy = PLAYER_TILE_CENTER_XY

        def hsv(h: int, s: int, v: int) -> np.ndarray:
            return cv2.cvtColor(np.uint8([[[h, s, v]]]), cv2.COLOR_HSV2BGR)[0, 0]

        lawn, crown = hsv(54, 158, 162), hsv(52, 160, 110)
        frame = np.full((720, 1280, 3), lawn, dtype=np.uint8)
        frame[oy - 20 : 720, ox - 50 : ox + 50] = (123, 120, 111)  # shaded stone: H~100, S~25, B-R +12
        frame[100 : oy - 20, ox - 50 : ox + 50] = (144, 181, 189)  # sunlit stone: H~25, S~61, G-R -8, B-R -45
        frame[oy - 37 : oy + 37, ox + 60 : ox + 150] = hsv(21, 136, 210)  # tan task tile
        frame[100:200, 0:330] = hsv(13, 124, 233)  # peach beach sand
        frame[150:300, ox + 200 : ox + 420] = crown

        calibration = calibrate_path_lab_anchor(frame, preset=preset)
        self.assertIsNotNone(calibration)
        path, chop, canopy = segment_tiles_and_canopy(frame, preset=preset, calibration=calibration)
        self.assertGreater(float(np.mean(path[oy + 20 : 700, ox - 40 : ox + 40] > 0)), 0.9, "shaded stone")
        self.assertGreater(float(np.mean(path[120 : oy - 40, ox - 40 : ox + 40] > 0)), 0.9, "sunlit stone")
        self.assertEqual(int(np.count_nonzero(path[100:200, 0:330])), 0, "beach sand")
        self.assertEqual(int(np.count_nonzero(path[oy - 30 : oy + 30, ox + 70 : ox + 140])), 0, "tan tile")
        self.assertGreater(float(np.mean(chop[oy - 30 : oy + 30, ox + 70 : ox + 140] > 0)), 0.9)
        self.assertEqual(int(np.count_nonzero(canopy[400:700, 0:500])), 0, "sunlit lawn is not canopy")
        self.assertGreater(float(np.mean(canopy[160:290, ox + 210 : ox + 410] > 0)), 0.9, "crown")

        grid = analyze_tile_grid(frame, preset=preset, calibration=calibration)
        self.assertEqual(grid.neighbors["north"].kind, "path")
        self.assertEqual(grid.neighbors["east"].kind, "chop")
        self.assertLess(grid.neighbors["west"].canopy_ratio, 0.05)

    def test_square_stone_lab_extension_stays_off_the_pond_rim(self) -> None:
        # The default Lab extension (a/b +-17 around the anchor) took the pond's rim (Lab a ~113-130,
        # b ~130-140) beside the start tile for a road, and the startup camera turned toward the pond.
        preset = build_tile_preset(path_tile="square_stone", chop_tile="tan_square")
        self.assertEqual((preset.lab_a_tol, preset.lab_b_tol), (6, 10))
        ox, oy = PLAYER_TILE_CENTER_XY
        lawn = cv2.cvtColor(np.uint8([[[54, 158, 162]]]), cv2.COLOR_HSV2BGR)[0, 0]
        frame = np.full((720, 1280, 3), lawn, dtype=np.uint8)
        frame[100:720, ox - 50 : ox + 50] = (123, 120, 111)
        rim = cv2.cvtColor(np.uint8([[[100, 116, 136]]]), cv2.COLOR_LAB2BGR)[0, 0]
        frame[oy - 20 : oy + 20, ox - 330 : ox - 60] = rim
        calibration = calibrate_path_lab_anchor(frame, preset=preset)
        self.assertIsNotNone(calibration)
        path, _chop, _canopy = segment_tiles_and_canopy(frame, preset=preset, calibration=calibration)
        self.assertEqual(int(np.count_nonzero(path[oy - 20 : oy + 20, ox - 330 : ox - 60])), 0)
        grid = analyze_tile_grid(frame, preset=preset, calibration=calibration)
        self.assertEqual(grid.neighbors["west"].kind, "none")
        # A custom HSV range keeps the generic tolerances.
        custom = build_tile_preset(path_tile="custom", custom_path_hsv="0-179, 0-50, 70-226")
        self.assertEqual((custom.lab_a_tol, custom.lab_b_tol, custom.lab_b_gate), (17, 17, 25))

    def test_square_stone_at_night_reads_the_blue_road_and_the_grey_green_task_tiles(self) -> None:
        # 12-11 evening run (16:10): at night the grey road turns a saturated dark blue and the tan task tile the
        # grey-green of the road's daytime shade. The day rules found no road and took the task tiles beside a
        # chop point for road, so the walk swayed between them, saw a false corner and ended four trees in.
        preset = build_tile_preset(path_tile="square_stone", chop_tile="tan_square")
        ox, oy = PLAYER_TILE_CENTER_XY
        # Median BGR measured in the recording.
        grass, crown = (14, 33, 9), (33, 49, 18)
        road, road_moonlit, task_tile = (73, 42, 25), (147, 105, 71), (91, 104, 96)
        frame = np.full((720, 1280, 3), grass, dtype=np.uint8)
        frame[100:720, ox - 45 : ox + 45] = road
        frame[100:250, ox - 45 : ox + 45] = road_moonlit
        frame[oy - 28 : oy + 28, ox - 155 : ox - 70] = task_tile
        frame[oy - 28 : oy + 28, ox + 70 : ox + 155] = task_tile
        frame[120:330, 150:450] = crown

        # The task tile's night color is just what the day rules take for the shaded road.
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        day_rules = [rng for rng in preset.path_ranges if rng.lighting == "day"]
        self.assertTrue(any(bool(rng.match(hsv, frame)[oy, ox - 110]) for rng in day_rules))

        self.assertEqual(detect_path_lighting(frame, preset), "night")
        calibration = calibrate_path_lab_anchor(frame, preset=preset)
        assert calibration is not None
        self.assertEqual(calibration.lighting, "night")
        for cal in (None, calibration):
            path, chop, _canopy = segment_tiles_and_canopy(frame, preset=preset, calibration=cal)
            self.assertGreater(float(np.mean(path[oy + 40 : 700, ox - 35 : ox + 35] > 0)), 0.9, "road")
            self.assertGreater(float(np.mean(path[110:240, ox - 35 : ox + 35] > 0)), 0.9, "moonlit road")
            for x0 in (ox - 145, ox + 80):
                tile = (slice(oy - 20, oy + 20), slice(x0, x0 + 65))
                self.assertEqual(int(np.count_nonzero(path[tile])), 0, "task tile is not road")
                self.assertGreater(float(np.mean(chop[tile] > 0)), 0.9, "task tile")
            self.assertEqual(int(np.count_nonzero(path[:, : ox - 160])), 0, "grass / crown")
            grid = analyze_tile_grid(frame, preset=preset, calibration=cal)
            self.assertEqual(grid.center.kind, "path")
            self.assertEqual(grid.neighbors["north"].kind, "path")
            self.assertEqual(grid.neighbors["west"].kind, "chop")
            self.assertEqual(grid.neighbors["east"].kind, "chop")

    def test_night_vote_at_a_start_beside_a_chop_pair_and_teal_crowns_beside_the_road(self) -> None:
        # 17:57 dusk run: the start tile sat right below a chop pair, so the short stretch of blue road left in view
        # by the costume was outvoted by the two grey-green task tiles (which the day rules match too) and the light
        # stayed unknown; and the dark teal conifer crowns came close enough to the blue road rule to read as road.
        preset = build_tile_preset(path_tile="square_stone", chop_tile="tan_square")
        ox, oy = PLAYER_TILE_CENTER_XY
        crown = cv2.cvtColor(np.uint8([[[99, 210, 50]]]), cv2.COLOR_HSV2BGR)[0, 0]
        frame = np.full((720, 1280, 3), (14, 33, 9), dtype=np.uint8)
        frame[100 : oy + 30, ox - 30 : ox + 30] = (73, 42, 25)  # Road starts at the feet and runs up.
        frame[oy - 150 : oy - 100, ox - 130 : ox - 35] = (91, 104, 96)  # Task tile pair one row up.
        frame[oy - 150 : oy - 100, ox + 35 : ox + 130] = (91, 104, 96)
        frame[oy - 60 : oy + 160, ox - 330 : ox - 150] = crown
        frame[oy - 60 : oy + 160, ox + 150 : ox + 330] = crown

        self.assertEqual(detect_path_lighting(frame, preset), "night")
        calibration = calibrate_path_lab_anchor(frame, preset=preset)
        assert calibration is not None
        self.assertEqual(calibration.lighting, "night")
        path, chop, _canopy = segment_tiles_and_canopy(frame, preset=preset, calibration=calibration)
        for x0, x1 in ((ox - 330, ox - 150), (ox + 150, ox + 330)):
            self.assertEqual(int(np.count_nonzero(path[oy - 60 : oy + 160, x0:x1])), 0, "crown")
        self.assertGreater(float(np.mean(path[120:270, ox - 25 : ox + 25] > 0)), 0.9, "road")
        self.assertGreater(float(np.mean(chop[oy - 145 : oy - 105, ox - 125 : ox - 40] > 0)), 0.9, "task tile")

    def test_lighting_read_under_the_feet_is_kept_for_the_run(self) -> None:
        preset = build_tile_preset(path_tile="square_stone", chop_tile="tan_square")
        ox, _oy = PLAYER_TILE_CENTER_XY
        night = np.full((720, 1280, 3), (14, 33, 9), dtype=np.uint8)
        night[100:720, ox - 45 : ox + 45] = (73, 42, 25)
        day = self._grey_road_frame()
        night_cal = _refresh_calibration(night, preset, None, road_column=False)
        day_cal = _refresh_calibration(day, preset, None, road_column=False)
        assert night_cal is not None and day_cal is not None
        self.assertEqual((night_cal.lighting, day_cal.lighting), ("night", "day"))
        self.assertEqual(detect_path_lighting(day, preset), "day")

        # Still on the blue road, but grey ground all around it leaves the vote undecided: the night rules stay.
        mixed = np.full((720, 1280, 3), (123, 120, 111), dtype=np.uint8)
        mixed[100:720, ox - 45 : ox + 45] = (73, 42, 25)
        self.assertIsNone(detect_path_lighting(mixed, preset))
        self.assertIs(_refresh_calibration(mixed, preset, night_cal, road_column=False), night_cal)
        # A sample that votes for the other light is rejected too.
        self.assertIs(_refresh_calibration(day, preset, night_cal, road_column=False), night_cal)

        # An anchor taken while the light was undecided gives way to the first decisive vote, even across a jump.
        undecided = dataclasses.replace(night_cal, lighting=None, l_ref=night_cal.l_ref + 40)
        self.assertEqual(_refresh_calibration(night, preset, undecided, road_column=False), night_cal)

        # Styles without light-specific rules never get a lighting and keep every rule on.
        fan = np.full((720, 1280, 3), (32, 146, 120), dtype=np.uint8)
        fan[:, 600:680] = (225, 150, 76)
        fan_cal = calibrate_path_lab_anchor(fan, preset="fan_stone_tan")
        assert fan_cal is not None
        self.assertIsNone(fan_cal.lighting)
        self.assertIsNone(detect_path_lighting(fan, "fan_stone_tan"))

    def _grey_road_frame(self) -> np.ndarray:
        lawn = cv2.cvtColor(np.uint8([[[54, 158, 162]]]), cv2.COLOR_HSV2BGR)[0, 0]
        frame = np.full((720, 1280, 3), lawn, dtype=np.uint8)
        ox, _oy = PLAYER_TILE_CENTER_XY
        frame[100:720, ox - 50 : ox + 50] = (123, 120, 111)
        return frame

    def test_chop_tile_cut_in_two_by_an_occluder_is_one_tile(self) -> None:
        # 14:27 run: a cactus arm / dark patch split one task tile into two pieces ~40 px apart; each chop
        # remembered one piece and took the other for a new tile, so one cactus was chopped three times.
        preset = build_tile_preset(path_tile="square_stone", chop_tile="tan_square")
        ox, oy = PLAYER_TILE_CENTER_XY
        frame = self._grey_road_frame()
        tan = cv2.cvtColor(np.uint8([[[21, 136, 210]]]), cv2.COLOR_HSV2BGR)[0, 0]
        frame[oy - 31 : oy + 31, ox - 142 : ox - 58] = tan
        crown = cv2.cvtColor(np.uint8([[[52, 160, 110]]]), cv2.COLOR_HSV2BGR)[0, 0]
        frame[oy - 31 : oy + 31, ox - 107 : ox - 93] = crown  # a cactus arm across the tile
        frame[oy - 31 : oy + 31, ox + 58 : ox + 142] = tan
        calibration = calibrate_path_lab_anchor(frame, preset=preset)
        view = observe_forward_view(frame, preset=preset, calibration=calibration)
        west = [t for t in view.tiles if t.side == "west"]
        self.assertEqual(len(west), 1, view.tiles)
        self.assertAlmostEqual(west[0].dx, -100.0, delta=12.0)
        self.assertEqual(len([t for t in view.tiles if t.side == "east"]), 1, view.tiles)

    def test_spurs_of_the_crossing_leg_two_columns_out_are_not_side_spurs(self) -> None:
        # 14:29 run: at a left corner the task tiles beside the new leg, two columns out (~180 px), were taken
        # for a spur of the current road, walked to from the wrong side and chopped again from the new leg.
        preset = build_tile_preset(path_tile="square_stone", chop_tile="tan_square")
        ox, oy = PLAYER_TILE_CENTER_XY
        frame = self._grey_road_frame()
        frame[100 : oy - 80, ox - 50 : ox + 50] = frame[0, 0]  # the road ends at the corner row
        frame[oy - 80 : oy - 10, 0 : ox + 50] = (123, 120, 111)  # the next leg runs west on the chest row
        tan = cv2.cvtColor(np.uint8([[[21, 136, 210]]]), cv2.COLOR_HSV2BGR)[0, 0]
        for cy in (oy + 4, oy - 124):  # beside the new leg, two columns out
            frame[cy - 30 : cy + 30, ox - 218 : ox - 134] = tan
        frame[oy - 30 : oy + 30, ox + 58 : ox + 142] = tan  # a real spur of the current road
        calibration = calibrate_path_lab_anchor(frame, preset=preset)
        view = observe_forward_view(frame, preset=preset, calibration=calibration)
        self.assertEqual([t.side for t in view.tiles], ["east"], view.tiles)

    def test_end_peek_turns_toward_a_crown_beside_the_corner_and_never_toward_open_lawn(self) -> None:
        # 12-11 run: the road ended at the feet, the next leg ran east under a tree standing north-east of the
        # feet (off the one-cell east corridor), and the open lawn to the west read as canopy: the last look
        # went west only and the run ended.
        ox, oy = PLAYER_TILE_CENTER_XY

        def hsv(h: int, s: int, v: int) -> np.ndarray:
            return cv2.cvtColor(np.uint8([[[h, s, v]]]), cv2.COLOR_HSV2BGR)[0, 0]

        frame = np.full((720, 1280, 3), hsv(54, 158, 162), dtype=np.uint8)
        frame[oy - 30 : 720, ox - 50 : ox + 50] = (123, 120, 111)
        frame[oy - 150 : oy - 50, ox + 100 : ox + 340] = hsv(52, 160, 110)
        preset = build_tile_preset(path_tile="square_stone", chop_tile="tan_square")
        calibration = calibrate_path_lab_anchor(frame, preset=preset)
        grid = analyze_tile_grid(frame, preset=preset, calibration=calibration)
        view = observe_forward_view(frame, preset=preset, calibration=calibration)
        vis = evaluate_view_visibility(frame, preset=preset, calibration=calibration)
        self.assertLess(grid.neighbors["east"].canopy_ratio, 0.32)
        self.assertEqual(tc._end_peek_sides(grid, view, vis), ["east"])
        # Right after a corner the side the road came from is not looked at again.
        self.assertEqual(tc._end_peek_sides(grid, view, vis, skip_side="east"), [])


if __name__ == "__main__":
    unittest.main()

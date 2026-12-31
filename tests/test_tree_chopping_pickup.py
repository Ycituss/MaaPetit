"""「拾取砍树掉落物」: walks the white line of a chopping route the way the chopping does and picks up the drops."""

from __future__ import annotations

import json
import math
import time
import unittest
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import cv2
import numpy as np

from obsyc.agent.action import tree_chopping as tc
from obsyc.agent.action import tree_chopping_low_angle as low
from obsyc.agent.action import tree_chopping_pickup as pickup
from obsyc.agent.action import tree_chopping_side as side
from obsyc.agent.action.assist.pickup_prompt import HOLD_SECONDS, PickupHit
from obsyc.agent.action.tree_chopping import TreeChoppingAction, run_tree_chopping_loop
from obsyc.agent.action.tree_chopping_pickup import DropPickup, PickupResult, TreeChoppingPickupAction
from obsyc.agent.img_types import OCRHit
from obsyc.agent.navigation import line_route
from obsyc.agent.navigation.line_contour import LineContour2DPlan, smooth_white_line_turnaround
from obsyc.agent.navigation.line_route import END_PROBE_S, LineRouteNavigator
from obsyc.agent.network_recovery import NetworkReconnectGuard
from obsyc.agent.tree_chopping.line import LineRouteView
from obsyc.agent.tree_chopping.low_angle import LOWANGLE_FEET_X, LOWANGLE_FEET_Y, analyze_low_angle_masks
from obsyc.agent.tree_chopping.viewgen_ai import (
    ViewGenSegResult,
    build_low_angle_chop_roi_mask,
    build_low_angle_line_roi_mask,
)
from obsyc.agent.tree_chopping.vision import GRID_STEP_X, GRID_STEP_Y, PLAYER_TILE_CENTER_XY, TreeChoppingVision

from .test_tree_chopping import _install_swing_recorder, _VirtualTileWorld
from .test_tree_chopping_line import _patched_camera
from .test_tree_chopping_side import _side_sim

Cell = tuple[int, int]
ROOT = Path(__file__).resolve().parents[1]
W, A, S, D = (ord(k) for k in "WASD")


_GROUND = cv2.GaussianBlur(np.random.default_rng(7).normal(0.0, 1.0, (1024, 1024)).astype(np.float32), (0, 0), 3.0)
_GROUND *= 4.0 / float(_GROUND.std())


class _DropWorld(_VirtualTileWorld):
    """Drops lie on the ground: close to one the game offers `[F] 拾取`, and holding F walks the character onto it.

    `stuck_drops`: they cannot be picked up, the prompt stays. "pull": holding F still walks the character there.
    `loose_drops`: these can be picked up all the same.
    """

    REACH = 1.3

    def __init__(self, cells, spurs, drops, *, stuck_drops: bool | str = False, loose_drops=(), **kwargs) -> None:
        super().__init__(
            {**cells, **{spot: "chop" for spot in spurs}},
            axe_equipped=True,
            tree_cells=set(spurs.values()),
            route_style="line",
            enable_camera_yaw=True,
            pickup_walks_onto_spur=True,
            **kwargs,
        )
        self.drops = [(float(x), float(y)) for x, y in [*drops, *loose_drops]]
        self.stuck_drops = stuck_drops
        self.loose_drops = [(float(x), float(y)) for x, y in loose_drops]
        self.picked: list[tuple[float, float]] = []
        self.looks: list[tuple[float, float]] = []  # Where the character stood at every look for the prompt.
        self.picking_up = False  # The chopping is over.
        self.trees = 0  # Chopped before that.
        self.key_holds_before = 0
        self.blocked = False  # While picking up.
        self.at_end = False
        self.fetched_facing: int | None = None
        self.ready = True  # This world is its own pickup detector.

    def chopped_up_to(self, x: float, y: float, yaw: float) -> _DropWorld:
        """As a chopping run leaves it: the character at the line's end, the camera as on the last leg."""
        self.wx, self.wy, self.camera_yaw_deg = float(x), float(y), yaw
        self.at_end = True
        return self

    def pick_up(self, params: dict[str, Any], *, back: bool) -> PickupResult:
        self.picking_up = True
        self.looks.clear()
        self.key_holds_before = len(self.key_holds)
        return pickup.run_pickup(self, self, TreeChoppingVision(), self, NetworkReconnectGuard(), params, back=back)

    def _drop_here(self) -> tuple[float, float] | None:
        near = [d for d in self.drops if math.dist(d, (self.wx, self.wy)) <= self.REACH]
        return min(near, key=lambda d: math.dist(d, (self.wx, self.wy)), default=None)

    def probe(self, frame, runtime, **kwargs):
        del frame, runtime, kwargs
        assert not self._active_key_codes, "looked for the prompt with a key held"
        assert len(self.looks) < 600, "never ends"
        self.looks.append((self.wx, self.wy))
        return PickupHit("template", "拾取") if self._drop_here() is not None else None

    def _walk_onto_adjacent_spur(self) -> None:
        drop = self._drop_here()
        stuck = self.stuck_drops if drop not in self.loose_drops else False
        if drop is None or stuck is True:
            return
        if not stuck:
            self.drops.remove(drop)
            self.picked.append(drop)
        rad = math.radians(self.camera_yaw_deg)
        dx, dy = drop[0] - self.wx, drop[1] - self.wy
        right, down = dx * math.cos(rad) + dy * math.sin(rad), dy * math.cos(rad) - dx * math.sin(rad)
        self.fetched_facing = (D if right > 0 else A) if abs(right) > abs(down) else (S if down > 0 else W)
        self.wx, self.wy = drop

    def wait(self, seconds: float, restore: bool = False) -> None:
        self.fetched_facing = None
        super().wait(seconds, restore)
        if self.fetched_facing is not None:
            self._facing = self.fetched_facing  # It walked there, so walking back begins with turning round.

    def _draw_line_route(self, frame: np.ndarray, project, night: bool) -> None:
        """The ground has a texture of its own, as in the game: how far it moved between two frames can be measured."""
        super()._draw_line_route(frame, project, night)
        rad, px = math.radians(self.camera_yaw_deg), 100.0
        c, s = math.cos(rad) * px, math.sin(rad) * px
        ox, oy = PLAYER_TILE_CENTER_XY
        to_ground = np.array([
            [c / GRID_STEP_X, -s / GRID_STEP_Y, self.wx * px - c * ox / GRID_STEP_X + s * oy / GRID_STEP_Y],
            [s / GRID_STEP_X, c / GRID_STEP_Y, self.wy * px - s * ox / GRID_STEP_X - c * oy / GRID_STEP_Y],
        ])
        ground = cv2.warpAffine(
            _GROUND, to_ground, (1280, 720), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_WRAP
        )
        cv2.add(frame, cv2.merge([ground] * 3), dst=frame, dtype=cv2.CV_8U)

    def _move(self, dxs: float, dys: float) -> None:
        if not (self.blocked and self.picking_up):
            super()._move(dxs, dys)

    def holds_of(self, *codes: int) -> list[float]:
        """How long the given keys were held while picking up."""
        return [s for code, s in self.key_holds[self.key_holds_before:] if code in codes]


class _GameDropWorld(_DropWorld):
    """Holding F takes the drops in the 3x3 cells around the one offered; the character stays where it is, turned to that
    one. The game offers only a drop close before the character, with its name above it. Until it has got up, keys are
    lost."""

    GET_UP_S = 0.65
    REACH = 1.3  # Of two drops beside the line one step on from the first the second is no longer before the character.
    WAYS = {W: (0.0, -1.0), S: (0.0, 1.0), A: (-1.0, 0.0), D: (1.0, 0.0)}  # On the screen: right, down.
    CELL_X = 100.0

    clock = 100.0
    ready_at = 0.0
    faces = (0.0, -1.0)
    lost = False  # The keys pressed now.

    def _on_screen(self, drop: tuple[float, float]) -> tuple[float, float]:
        """How many cells right of the character and below it."""
        rad = math.radians(self.camera_yaw_deg)
        dx, dy = drop[0] - self.wx, drop[1] - self.wy
        return dx * math.cos(rad) + dy * math.sin(rad), dy * math.cos(rad) - dx * math.sin(rad)

    def _is_before(self, drop: tuple[float, float]) -> bool:
        right, down = self._on_screen(drop)
        far, ahead = math.hypot(right, down), right * self.faces[0] + down * self.faces[1]
        return 0.5 <= ahead and far <= self.REACH and ahead >= far * math.cos(math.radians(62.0))

    def _drop_here(self) -> tuple[float, float] | None:
        if self.clock < self.ready_at:
            return None
        near = [d for d in self.drops if self._is_before(d)]
        return min(near, key=lambda d: (math.dist(d, (self.wx, self.wy)), d), default=None)

    def ocr(self, roi=None, frame=None, anchor="auto"):
        del roi, frame, anchor
        drop = self._drop_here() or self.offered
        x = PLAYER_TILE_CENTER_XY[0] + self._on_screen(drop)[0] * self.CELL_X
        return [OCRHit("苹果", (int(x) + 18 - 42, 320, 42, 25), 1.0)]

    def _walk_onto_adjacent_spur(self) -> None:
        self.offered = drop = self._drop_here()
        if drop is not None:
            taken = [d for d in self.drops if max(abs(d[0] - drop[0]), abs(d[1] - drop[1])) <= 1.5]
            self.drops = [d for d in self.drops if d not in taken]
            self.picked += taken
            right, down = self._on_screen(drop)
            self.faces = (right / math.hypot(right, down), down / math.hypot(right, down))
            self.ready_at = self.clock + self.GET_UP_S

    def sleep(self, seconds: float) -> None:
        self.clock += seconds

    def capture(self) -> np.ndarray:
        self.clock += 0.07  # Taking and reading it.
        return super().capture()

    def wait(self, seconds: float, restore: bool = False) -> None:
        ways = [self.WAYS[code] for code in self._active_key_codes if code in self.WAYS]
        self.lost = bool(ways) and self.clock < self.ready_at
        if ways and not self.lost:
            right, down = (sum(way[i] for way in ways) for i in (0, 1))
            self.faces = (right / math.hypot(right, down), down / math.hypot(right, down))
        self.clock += seconds
        super().wait(seconds, restore)

    def _move(self, dxs: float, dys: float) -> None:
        if not self.lost:
            super()._move(dxs, dys)


def _line(*corners: Cell) -> dict[Cell, str]:
    return {
        (x, y): "path"
        for (ax, ay), (bx, by) in zip(corners, corners[1:])
        for x in range(min(ax, bx), max(ax, bx) + 1)
        for y in range(min(ay, by), max(ay, by) + 1)
    }


def _cells_count(n: float):
    """Every cell walked counts as `n`: a long route without walking all of it."""
    pick = DropPickup.pick
    return patch.object(DropPickup, "pick", lambda drops, frame, gone: pick(drops, frame, n * gone))


def _forward(world: _DropWorld, *, alone: bool = False, **chop) -> PickupResult:
    """Chop along the line, then the pickup. `alone`: only that, from where the character stands."""
    hour = 23.0 if world.lighting == "night" else 12.0
    with _patched_camera(world), patch.object(pickup, "game_hour_now", return_value=hour):
        if not alone and not world.at_end:
            world.trees = run_tree_chopping_loop(
                world, world, TreeChoppingVision(), route_style="line", line_detector="cv", chop_hold_s=2.0,
                walk_step_s=0.22, **{"max_steps_without_tree": 200, "pickup_hold_s": None, **chop},
            ).trees_chopped
        return world.pick_up({"route_style": "line", "line_detector": "cv", "walk_step_s": 0.22}, back=not alone)


def _sideways(world: _DropWorld, tree_side: str = "left", *, alone: bool = False, **chop) -> PickupResult:
    with _side_sim(world):
        if not alone and not world.at_end:
            world.trees = run_tree_chopping_loop(
                world, world, TreeChoppingVision(), route_style="line", line_walk="side", tree_side=tree_side,
                line_detector="cv", chop_hits=3, **{"max_steps_without_tree": 200, "pickup_hold_s": None, **chop},
            ).trees_chopped
        return world.pick_up({"route_style": "line", "line_walk": "side", "tree_side": tree_side}, back=not alone)


class _LowCamera:
    """The ground below the feet as the low camera's segmenter reports it: a flat projection of the world.

    A cell is as large as the route's own constants make it at 4 cells/s: 440 px/s sideways, 62 px per 0.22 s of `S`.
    """

    CELL_X, CELL_Y = 110.0, 70.0
    ready = True
    backend = "sim"

    def __init__(self, world: _DropWorld) -> None:
        self.world = world
        self.line_roi = build_low_angle_line_roi_mask(720, 1280) > 0
        self.chop_roi = build_low_angle_chop_roi_mask(720, 1280) > 0

    def _fill(self, mask: np.ndarray, gx: float, gy: float, hx: float, hy: float) -> None:
        rad = math.radians(self.world.camera_yaw_deg)
        c, s = math.cos(rad), math.sin(rad)
        pts = []
        for x, y in ((gx - hx, gy - hy), (gx + hx, gy - hy), (gx + hx, gy + hy), (gx - hx, gy + hy)):
            rx, ry = x - self.world.wx, y - self.world.wy
            pts.append((LOWANGLE_FEET_X + (rx * c + ry * s) * self.CELL_X, LOWANGLE_FEET_Y + (ry * c - rx * s) * self.CELL_Y))
        cv2.fillConvexPoly(mask, np.round(pts).astype(np.int32), 255)

    def segment(self, bgr, *, low_angle_roi: bool = True) -> ViewGenSegResult:
        del bgr, low_angle_roi
        line, soil, chop = (np.zeros((720, 1280), np.uint8) for _ in range(3))
        paths = {c for c, kind in self.world.cells.items() if kind == "path"}
        for (x, y), kind in self.world.cells.items():
            self._fill(soil if kind == "path" else chop, x, y, *((0.5, 0.5) if kind == "path" else (0.42, 0.42)))
        for x, y in paths:
            self._fill(line, x, y, 0.1, 0.1)
            for nx, ny in ((x + 1, y), (x, y + 1)):
                if (nx, ny) in paths:
                    self._fill(line, (x + nx) / 2, (y + ny) / 2, 0.5 if nx != x else 0.1, 0.5 if ny != y else 0.1)
        line[~self.line_roi] = 0
        soil[~self.line_roi | (line > 0)] = 0
        chop[~self.chop_roi | (line > 0)] = 0
        px = [int(np.count_nonzero(m)) for m in (line, soil, chop)]
        return ViewGenSegResult(line, soil, chop, np.zeros_like(line), px[0], px[1], px[2], 0)


def _backwards(world: _DropWorld, *, alone: bool = False, **chop) -> PickupResult:
    """The low-angle route; its chop (tested on its own) only counts."""

    def _turn(_controller, dx: int, dy: int, **_kwargs) -> bool:
        assert dy == 0, "the low camera's pitch was moved"
        world.camera_yaw_deg += float(dx) * 90.0 / low._QUARTER_TURN_TOTAL_DX
        return True

    camera = _LowCamera(world)
    with (
        patch.object(low, "relative_camera", side_effect=_turn),
        patch.object(low, "_execute_side_chop", return_value=("ok", 0, None)),
        patch.object(pickup, "get_chop_viewgen_segmenter", return_value=camera),
    ):
        if not alone and not world.at_end:
            world.trees = low.run_low_angle_backward_route(
                world, world, TreeChoppingVision(), pitch_u=0.0, segmenter=camera,
                sample_collector=SimpleNamespace(submit=lambda *a, **k: True, maybe_capture_lighting_shift=lambda f: False),
                **{"max_steps_without_tree": 200, "pickup_hold_s": None, **chop},
            ).trees_chopped
        return world.pick_up({"route_style": "low_angle_backward", "pitch_u": "0"}, back=not alone)


class _RouteTests(unittest.TestCase):
    def _assert_walked_back(
        self, res: PickupResult, world: _DropWorld, *, trees: int, drops: int, end: tuple[float, float] = (0, 0)
    ) -> None:
        self.assertEqual(world.trees, trees)
        self._assert_picked_up(res, world, world.picked, end)
        self.assertEqual(world.drops, [], "left lying")
        self.assertEqual(len(world.picked), drops)

    def _assert_picked_up(self, res: PickupResult, world: _DropWorld, picked, end: tuple[float, float]) -> None:
        tail = "\n".join(world.logs[-12:])
        self.assertEqual((res.succeeded, res.stop_reason), (True, "route_end"), tail)
        self.assertEqual(sorted(world.picked), sorted((float(x), float(y)) for x, y in picked), tail)
        self.assertEqual(res.holds, len(world.picked), tail)
        self.assertTrue(any(f"拾取完成（长按拾取 {res.holds} 次）" in m for m in world.logs), tail)
        self.assertFalse(any("捡不起来" in m for m in world.logs), tail)
        self._assert_reached(world, end)

    def _assert_reached(self, world: _DropWorld, end: tuple[float, float] = (0, 0)) -> None:
        """It went on to the line's end and stopped there (fetching a last drop may leave it)."""
        nearest = min(math.dist(p, end) for p in world.looks)
        at = (round(world.wx, 2), round(world.wy, 2))
        self.assertLessEqual(nearest, 0.75, f"got no closer than {nearest:.2f}, stopped at {at}")
        self.assertLessEqual(math.dist(at, end), 0.75 + world.REACH)

    def _assert_over_after_two_laps(self, res: PickupResult, world: _DropWorld, lap: int, drops: int = 0) -> None:
        self.assertEqual((res.succeeded, res.stop_reason, world.drops), (True, "no_more_drops", []), world.logs[-6:])
        self.assertEqual(len(world.picked), drops)
        laps = sum(math.dist(a, b) for a, b in zip(world.looks, world.looks[1:])) / lap
        self.assertTrue(1.8 < laps < 3.0, laps)  # Those two begin at the first corner after the last drop.

    def _assert_looked_everywhere(self, world: _DropWorld, step_cells: float) -> None:
        """No stretch longer than one step went by without a look for the prompt."""
        gaps = [math.dist(a, b) for a, b in zip(world.looks, world.looks[1:])]
        self.assertLessEqual(max(gaps), step_cells, [round(g, 2) for g in gaps])


class ForwardTests(_RouteTests):
    """Facing forward: turn round where the chopping stopped, `W` back along the line."""

    SPURS = {(-1, -2): (-2, -2), (1, -4): (2, -4), (-1, -7): (-2, -7)}
    ROAD = {(0, y): "path" for y in range(0, -10, -1)}
    DROPS = [(1, -9), (-1, -7), (1, -4), (0.2, -5.6), (-1.1, -2.2), (0.9, 0.2)]

    def test_turns_round_and_picks_up_every_drop_down_to_the_other_end(self) -> None:
        for lighting in ("day", "night"):
            with self.subTest(lighting=lighting):
                world = _DropWorld(self.ROAD, self.SPURS, self.DROPS, lighting=lighting)
                records = _install_swing_recorder(world)
                res = _forward(world)
                self._assert_walked_back(res, world, trees=3, drops=len(self.DROPS))
                self.assertAlmostEqual(world.camera_yaw_deg % 360.0, 180.0, delta=6.0)
                self.assertEqual(world.interact_holds, [HOLD_SECONDS] * len(self.DROPS))
                self.assertEqual(len(records), 3 * 3, "chopped again on the way back")
                # One step at a time, no long strides; only the look past the line's end takes a longer one.
                self.assertLessEqual(max(world.holds_of(W)), END_PROBE_S)
                self._assert_looked_everywhere(world, 1.8)

    def test_comes_back_round_a_corner(self) -> None:
        road = {**{(0, y): "path" for y in range(0, -7, -1)}, **{(x, -6): "path" for x in range(1, 8)}}
        spurs = {(-1, -2): (-2, -2), (3, -7): (3, -8), (5, -5): (5, -4)}
        drops = [(7, -5), (5, -5), (3, -7), (1, -5), (-1, -6), (-1, -2), (1, 0)]
        world = _DropWorld(road, spurs, drops)
        self._assert_walked_back(_forward(world), world, trees=3, drops=len(drops))
        self.assertAlmostEqual(world.camera_yaw_deg % 360.0, 180.0, delta=6.0)

    def test_a_drop_past_a_corner_or_past_the_end_does_not_lose_the_line(self) -> None:
        road = {**{(0, y): "path" for y in range(0, -7, -1)}, **{(x, -6): "path" for x in range(1, 8)}}
        for drops in ([(-0.9, -6), (0, 1.1)], [(-0.6, -6.7), (0.8, 0.8)],
                      # Two fetched in a row: the corner seen before them is not where it was any more.
                      [(-1.1, -6), (0, -6)], [(-0.7, -6.3), (0.5, -5.9), (1.2, -5.4)]):
            with self.subTest(drops=drops):
                world = _DropWorld(road, {(-1, -2): (-2, -2), (3, -7): (3, -8)}, drops).chopped_up_to(7, -6, 90.0)
                self._assert_walked_back(_forward(world), world, trees=0, drops=len(drops))

    def test_drops_lead_from_one_corner_to_the_next_on_the_same_side(self) -> None:
        # From one row over to the next: fetching goes the whole way across, hardly a step of it is walked.
        road = {**{(x, y): "path" for x in (0, 3) for y in range(0, -7, -1)}, (1, -6): "path", (2, -6): "path"}
        drops = [(1.9, -6.3), (0.8, -6.2), (0.2, -6.7), (-0.7, -2)]
        world = _DropWorld(road, {(-1, -3): (-2, -3), (4, -3): (5, -3)}, drops)
        self._assert_walked_back(_forward(world), world, trees=2, drops=len(drops))

    def test_a_drop_past_a_corner_with_another_row_further_on_does_not_lose_the_line(self) -> None:
        # Past the corner the first row shows ahead, across the screen: not the line it was on, nor the next corner.
        road = [(0, y) for y in range(0, -7, -1)] + [(x, -6) for x in range(-1, -6, -1)]
        road += [(-5, y) for y in range(-5, 0)] + [(x, -1) for x in range(-6, -10, -1)]
        world = _DropWorld(dict.fromkeys(road, "path"), {(1, -3): (2, -3)}, [(-4.0, -1.3)])
        self._assert_walked_back(_forward(world), world, trees=1, drops=1)

    def test_a_short_leg_past_a_z_bend_is_walked_too(self) -> None:
        # The bend comes last on the way back: two tiles of the line are left past it.
        road = [(0, 0), (0, -1), (0, -2), *((1, y) for y in range(-2, -8, -1))]
        for mirror, drops in (
            (1, []),
            (-1, [(1.9, -2.4), (0.2, -1.4)]),
            (1, [(1, -3.2), (0.3, -2.1)]),  # Carried over the bend: the leg it came from is no corner to turn at.
            (-1, [(1.8, -1.6), (0.9, -0.9)]),
        ):
            with self.subTest(mirror=mirror, drops=drops):
                world = _DropWorld(
                    {(mirror * x, y): "path" for x, y in road}, {(2 * mirror, -5): (3 * mirror, -5)},
                    [(mirror * x, y) for x, y in drops],
                )
                self._assert_walked_back(_forward(world), world, trees=1, drops=len(drops))

    def test_started_half_way_it_still_walks_the_whole_line_back(self) -> None:
        # Paused after the first trees and started again there: the run knows nothing of the stretch before.
        world = _DropWorld(self.ROAD, {(-1, -7): (-2, -7)}, self.DROPS, start_xy=(0.0, -5.0))
        self._assert_walked_back(_forward(world), world, trees=1, drops=len(self.DROPS))

    def test_a_long_way_without_drops_and_it_never_eats(self) -> None:
        world = _DropWorld({(0, y): "path" for y in range(0, -26, -1)}, {}, [(1, -1)], start_xy=(0.0, -25.0), camera_yaw_deg=180.0)
        with _cells_count(40), patch.object(tc, "_ensure_stamina", side_effect=AssertionError("checked the stamina")):
            res = _forward(world, alone=True)
        self._assert_picked_up(res, world, [(1, -1)], (0, 0))
        self.assertGreater(len(world.looks), 40)
        self.assertGreater(res.cells, 900)

    def test_started_again_it_first_walks_along_what_is_picked_up_already(self) -> None:
        drops = [(9, -4), (7, -8)]  # In the last of three rows.
        world = _DropWorld(_line((0, 0), (0, -10), (4, -10), (4, 0), (8, 0), (8, -10)), {}, drops)
        with _cells_count(25):
            res = _forward(world, alone=True)
        self._assert_picked_up(res, world, drops, (8, -10))
        self.assertGreater(res.cells, 900)

    def test_started_alone_it_goes_on_from_where_the_character_stands(self) -> None:
        # The walk before strayed off about here. Which way is left to do, the camera says.
        for yaw, left, end in (
            (180.0, [(0.2, -5.6), (1, -4), (-1.1, -2.2), (0.9, 0.2)], (0, 0)),
            (0.0, [(0.2, -5.6), (-1, -7), (1, -9)], (0, -9)),
        ):
            with self.subTest(yaw=yaw):
                world = _DropWorld(self.ROAD, self.SPURS, self.DROPS, start_xy=(0.0, -5.0), camera_yaw_deg=yaw)
                res = _forward(world, alone=True)
                self._assert_picked_up(res, world, left, end)
                self.assertFalse(any(pickup.OTHER_WAY in m for m in world.logs))

    def test_started_alone_at_an_end_it_turns_round(self) -> None:
        for start, yaw in (((0.0, -9.0), 0.0), ((0.0, -6.8), 0.0), ((0.0, -9.0), 180.0)):
            with self.subTest(start=start, yaw=yaw):
                world = _DropWorld(self.ROAD, self.SPURS, self.DROPS, start_xy=start, camera_yaw_deg=yaw)
                self._assert_picked_up(_forward(world, alone=True), world, self.DROPS, (0, 0))

    def test_blocked_and_started_again_it_picks_up_the_rest(self) -> None:
        world = _DropWorld(self.ROAD, self.SPURS, self.DROPS)
        real, looks = world.probe, [0]

        def _probe(*args, **kwargs):
            looks[0] += 1
            world.blocked = looks[0] > 5
            return real(*args, **kwargs)

        with patch.object(world, "probe", side_effect=_probe):
            res = _forward(world)
        self.assertEqual((res.succeeded, res.stop_reason), (False, "blocked"), world.logs[-6:])
        self.assertTrue(world.drops and world.picked)
        self.assertTrue(any("要接着捡：站回白线上" in m for m in world.logs), world.logs[-2:])
        world.blocked = False
        res = _forward(world, alone=True)
        self.assertEqual((res.succeeded, res.stop_reason, world.drops), (True, "route_end", []), world.logs[-8:])
        self._assert_reached(world)

    def test_chopping_stopped_half_way_the_pickup_walks_back_from_there(self) -> None:
        world = _DropWorld(self.ROAD, self.SPURS, self.DROPS)
        res = _forward(world, max_trees=2)
        self.assertEqual((res.succeeded, res.stop_reason, world.trees), (True, "route_end", 2), world.logs[-6:])
        self._assert_reached(world)
        self.assertEqual(sorted(world.drops), [(-1.0, -7.0), (0.2, -5.6), (1.0, -9.0)])

    def test_chopping_failed_at_the_start_of_the_route_the_pickup_walks_the_rest_of_it(self) -> None:
        for start in (0.0, -2.5):  # Nothing of the line lies behind, or hardly any.
            with self.subTest(start=start):
                world = _DropWorld(self.ROAD, self.SPURS, self.DROPS).chopped_up_to(0, start, 0.0)
                self._assert_picked_up(_forward(world), world, self.DROPS, (0, -9))

    def test_a_line_that_closes_on_itself_ends_once_nothing_is_left(self) -> None:
        world = _DropWorld(_line((0, 0), (0, -5), (5, -5), (5, 0), (0, 0)), {}, [(1, -3), (4, -2)], start_xy=(0.0, -2.0))
        self._assert_over_after_two_laps(_forward(world, alone=True), world, 20, drops=2)

    def test_picks_up_a_whole_pile_before_it_walks_on(self) -> None:
        pile = [(0.9, -4.6), (0.7, -5.4), (1.1, -5.0), (-0.8, -5.2), (-0.6, -4.8)]
        world = _DropWorld(self.ROAD, self.SPURS, [*pile, (0.9, -1)])
        self._assert_walked_back(_forward(world), world, trees=3, drops=6)

    def test_a_drop_that_stays_is_tried_a_few_times_and_walked_past(self) -> None:
        world = _DropWorld(self.ROAD, self.SPURS, [(1, -5)], stuck_drops=True, loose_drops=[(-1, -2)])
        res = _forward(world)
        self.assertTrue(res.succeeded, world.logs[-6:])
        self.assertEqual(res.stop_reason, "route_end")
        self._assert_reached(world)
        self.assertEqual(world.picked, [(-1.0, -2.0)])  # Picks up again as soon as that one is out of reach.
        self.assertLessEqual(len(world.interact_holds), 1 + 6)

    def test_drops_that_cannot_be_picked_up_do_not_hold_it_back_forever(self) -> None:
        # Holding F walks the character back to such a drop from every step it makes away from it.
        corner = {**{(0, y): "path" for y in range(0, -7, -1)}, **{(x, -6): "path" for x in range(1, 8)}}
        for road, spurs, drops, end in (
            (self.ROAD, self.SPURS, [(1, -5), (0.8, 0.9)], (0, -9, 0.0)),
            # A few steps past one of them the next draws it back again: every time it has to walk on for longer.
            (corner, {(-1, -2): (-2, -2), (3, -7): (3, -8)}, [(-1.1, 1.2), (-0.6, -1), (0.5, 0.6)], (7, -6, 90.0)),
        ):
            with self.subTest(drops=drops):
                world = _DropWorld(road, spurs, drops, stuck_drops="pull").chopped_up_to(*end)
                res = _forward(world)
                self.assertEqual((res.succeeded, res.stop_reason), (True, "route_end"), world.logs[-6:])
                self._assert_reached(world)
                self.assertLessEqual(len(world.interact_holds), 16)
                self.assertTrue(any("捡不起来" in m for m in world.logs))

    def test_stops_when_blocked(self) -> None:
        world = _DropWorld(self.ROAD, self.SPURS, [])
        world.blocked = True
        res = _forward(world)
        self.assertEqual((res.succeeded, res.stop_reason, world.trees), (False, "blocked", 3))
        self.assertTrue(any("几乎没往前走" in m for m in world.logs), world.logs[-3:])

    def test_without_the_prompt_detector_or_a_white_line_it_says_so_and_stays_put(self) -> None:
        for ready, route, reason, text in (
            (False, "line", "detector_unavailable", "拾取检测器不可用"),
            (True, "blind", "no_white_line", "不走白线"),
            (True, "orchard_select", "no_white_line", "不走白线"),
        ):
            with self.subTest(ready=ready, route=route):
                world = _DropWorld(self.ROAD, self.SPURS, self.DROPS)
                world.ready = ready
                res = world.pick_up({"route_style": route}, back=False)
                self.assertEqual((res.succeeded, res.stop_reason), (False, reason))
                self.assertTrue(any(text in m for m in world.logs), world.logs)
                self.assertEqual((world.looks, world.key_holds), ([], []))


class SidewaysTests(_RouteTests):
    """Sideways: the camera stays on the trees, the opposite key walks the road back."""

    def _road(self, sx: int) -> tuple[dict, dict, list]:
        road = {(0, y): "path" for y in range(0, -12, -1)}
        spurs = {(sx, y): (2 * sx, y) for y in (-2, -4, -6, -8, -10)}
        drops = [(sx, -10), (-sx, -9), (sx, -6), (-0.3 * sx, -4.5), (sx, -2), (-sx, 0)]
        return road, spurs, drops

    def test_walks_the_other_way_and_picks_up_every_drop(self) -> None:
        for tree_side, sx, out_key, back_key in (("left", -1, D, A), ("right", 1, A, D)):
            with self.subTest(tree_side=tree_side):
                road, spurs, drops = self._road(sx)
                world = _DropWorld(road, spurs, drops)
                records = _install_swing_recorder(world)
                res = _sideways(world, tree_side)
                self._assert_walked_back(res, world, trees=5, drops=len(drops))
                self.assertEqual(len(records), 5 * 3, "chopped again on the way back")
                self.assertGreater(sum(world.holds_of(back_key)), 3 * sum(world.holds_of(out_key)))
                self.assertAlmostEqual(world.camera_yaw_deg % 360.0, records[0][2] % 360.0, delta=6.0)
                self._assert_looked_everywhere(world, 2.0)

    def test_comes_back_round_corners_both_ways(self) -> None:
        # North, east, north again: an outer and an inner corner, trees on the walker's left all along.
        road = {
            **{(0, y): "path" for y in range(0, -7, -1)},
            **{(x, -6): "path" for x in range(1, 8)},
            **{(7, y): "path" for y in range(-7, -14, -1)},
        }
        spurs = {(-1, -2): (-2, -2), (-1, -4): (-2, -4), (2, -7): (2, -8), (4, -7): (4, -8), (6, -10): (5, -10), (6, -12): (5, -12)}
        drops = [(6, -12), (8, -9), (7, -5), (4, -7), (1, -5), (-1, -4), (1, -1)]
        world = _DropWorld(road, spurs, drops)
        self._assert_walked_back(_sideways(world), world, trees=6, drops=len(drops))
        self.assertEqual(sum("个拐角：" in m for m in world.logs), 4)

    def test_a_drop_far_along_the_road_or_past_a_corner_or_the_end_does_not_lose_the_line(self) -> None:
        # Fetching it moves the character along the road as well, by a cell or more.
        road = {**{(0, y): "path" for y in range(0, -7, -1)}, **{(x, -6): "path" for x in range(1, 9)}}
        spurs = {(-1, -2): (-2, -2), (-1, -4): (-2, -4), (3, -7): (3, -8), (5, -7): (5, -8), (7, -7): (7, -8)}
        for drops in ([(3.2, -6.3), (-1.1, -6), (0, 0.9)], [(1.4, -5.6), (0.6, 0.7)], [(0.3, -6.2), (0.2, -4.2)], [(-0.9, -5.2)]):
            with self.subTest(drops=drops):
                world = _DropWorld(road, spurs, drops).chopped_up_to(8, -6, 0.0)
                self._assert_walked_back(_sideways(world), world, trees=0, drops=len(drops))

    def test_a_drop_toward_the_next_row_leads_back_to_the_row_it_was_seen_from(self) -> None:
        # Too far below the road to see it, on the far side from the trees and on the leg past the corner: straight on
        # down lies the first row.
        road = [(0, y) for y in range(0, -7, -1)] + [(-1, -6), (-2, -6)] + [(-3, y) for y in range(-6, 0)]
        spurs = {(1, -2): (2, -2), (1, -4): (2, -4), (-4, -1): (-5, -1)}
        drops = [(-1.8, -3), (-1.8, -5.9), (0.6, -3)]
        world = _DropWorld(dict.fromkeys(road, "path"), spurs, drops)
        self._assert_walked_back(_sideways(world, "right"), world, trees=3, drops=len(drops))
        self.assertEqual(sum("个拐角：" in m for m in world.logs), 4)

    def test_picks_up_a_whole_pile_before_it_walks_on(self) -> None:
        # Each hold moves the character only a little, and along the road, where all looks the same: not to be taken for
        # a drop that stays.
        road, spurs, _ = self._road(-1)
        pile = [(0.1, -6), (0, -5.7), (0, -5.4), (0, -5.1), (0, -4.8), (0, -4.5), (0, -4.2), (0.8, -3.9), (-0.7, -3.7)]
        world = _DropWorld(road, spurs, pile)
        self._assert_walked_back(_sideways(world), world, trees=5, drops=len(pile))

    def test_started_half_way_it_still_walks_the_whole_line_back(self) -> None:
        road, _, drops = self._road(-1)
        world = _DropWorld(road, {(-1, y): (-2, y) for y in (-8, -10)}, drops, start_xy=(0.0, -6.0))
        self._assert_walked_back(_sideways(world), world, trees=2, drops=len(drops))

    def test_a_long_way_without_drops_and_it_never_eats(self) -> None:
        world = _DropWorld({(0, y): "path" for y in range(0, -26, -1)}, {}, [(1, -1)], start_xy=(0.0, -25.0), camera_yaw_deg=-90.0)
        with _cells_count(40), patch.object(tc, "_ensure_stamina", side_effect=AssertionError("checked the stamina")):
            res = _sideways(world, alone=True)
        self._assert_picked_up(res, world, [(1, -1)], (0, 0))
        self.assertGreater(len(world.looks), 20)
        self.assertGreater(res.cells, 900)

    def test_a_line_that_closes_on_itself_ends_once_nothing_is_left(self) -> None:
        world = _DropWorld(_line((0, 0), (0, -4), (4, -4), (4, 0), (0, 0)), {}, [], start_xy=(0.0, -2.0), camera_yaw_deg=-90.0)
        self._assert_over_after_two_laps(_sideways(world, alone=True), world, 16)

    def test_started_alone_it_goes_on_from_where_the_character_stands(self) -> None:
        # Against the way the chopping goes, whichever way that is.
        for sx, tree_side in ((-1, "left"), (1, "right")):
            with self.subTest(tree_side=tree_side):
                road, spurs, drops = self._road(sx)
                world = _DropWorld(road, spurs, drops, start_xy=(0.0, -7.0), camera_yaw_deg=90.0 * sx)
                res = _sideways(world, tree_side, alone=True)
                self._assert_picked_up(res, world, [d for d in drops if d[1] > -7], (0, 0))
                self.assertFalse(any(pickup.OTHER_WAY in m for m in world.logs))

    def test_started_alone_at_the_start_of_the_route_it_walks_the_other_way(self) -> None:
        for sx, tree_side in ((-1, "left"), (1, "right")):
            for start in ((0.0, 0.0), (0.0, -1.6)):
                with self.subTest(tree_side=tree_side, start=start):
                    road, spurs, drops = self._road(sx)
                    world = _DropWorld(road, spurs, drops, start_xy=start, camera_yaw_deg=90.0 * sx)
                    self._assert_picked_up(_sideways(world, tree_side, alone=True), world, drops, (0, -11))

    def test_drops_that_cannot_be_picked_up_do_not_hold_it_back_forever(self) -> None:
        road = {**{(0, y): "path" for y in range(0, -7, -1)}, **{(x, -6): "path" for x in range(1, 9)}}
        spurs = {(-1, -2): (-2, -2), (-1, -4): (-2, -4), (3, -7): (3, -8), (5, -7): (5, -8), (7, -7): (7, -8)}
        world = _DropWorld(road, spurs, [(4, -5.2), (-1, -6), (0.5, 1)], stuck_drops="pull").chopped_up_to(8, -6, 0.0)
        res = _sideways(world)
        self.assertEqual((res.succeeded, res.stop_reason), (True, "route_end"), world.logs[-6:])
        self._assert_reached(world)
        self.assertLessEqual(len(world.interact_holds), 24)

    def test_stops_when_blocked(self) -> None:
        road, spurs, _ = self._road(-1)
        world = _DropWorld(road, spurs, []).chopped_up_to(0, -11, -90.0)
        world.blocked = True
        res = _sideways(world)
        self.assertEqual((res.succeeded, res.stop_reason), (False, "blocked"), world.logs[-4:])


class LowAngleTests(_RouteTests):
    """Low camera, walking backwards: turn round where the chopping stopped and walk back backwards as well."""

    SPURS = {(-1, 2): (-2, 2), (1, 4): (2, 4), (-1, 7): (-2, 7)}
    ROAD = {(0, y): "path" for y in range(0, 11)}
    # It walks up to half a cell beside the line: drops closer to it are always within reach.
    DROPS = [(0.7, 9), (-0.7, 7), (0.7, 4), (0.2, 5.6), (-0.7, 2.2), (0.6, -0.2)]

    def _world(self, *args, **kwargs) -> _DropWorld:
        return _DropWorld(*args, speed_cells_s=4.0, turn_dead_s=0.09, **kwargs)

    def test_turns_round_and_picks_up_every_drop_walking_backwards(self) -> None:
        world = self._world(self.ROAD, self.SPURS, self.DROPS)
        self._assert_walked_back(_backwards(world), world, trees=3, drops=len(self.DROPS))
        self.assertAlmostEqual(world.camera_yaw_deg % 360.0, 180.0, delta=12.0)
        # Forward only to see the line again after the drop beside its very end.
        self.assertLessEqual(sum(world.holds_of(W)), 4 * low._BACK_FROM_DROP_STEP_S)
        self.assertGreater(sum(world.holds_of(S)), 2 * sum(world.holds_of(W)))
        self._assert_looked_everywhere(world, 2.2)

    def test_comes_back_round_a_corner(self) -> None:
        road = {**{(0, y): "path" for y in range(0, 8)}, **{(x, 7): "path" for x in range(1, 9)}}
        spurs = {(-1, 2): (-2, 2), (4, 8): (4, 9)}
        drops = [(7, 6.3), (4, 7.7), (2, 6.3), (-0.7, 5), (-0.7, 2)]
        for mirror in (1, -1):
            with self.subTest(mirror=mirror):
                world = self._world(
                    {(mirror * x, y): kind for (x, y), kind in road.items()},
                    {(mirror * x, y): (mirror * tx, ty) for (x, y), (tx, ty) in spurs.items()},
                    [(mirror * x, y) for x, y in drops],
                )
                self._assert_walked_back(_backwards(world), world, trees=2, drops=len(drops))

    def test_two_corners_close_together_are_both_turned_the_right_way(self) -> None:
        # Two turns the same way and two opposite ones, with the drops lying between them.
        for corners, spurs, drops in (
            ([(0, 0), (0, 8), (3, 8), (3, 0)], {(-1, 3): (-2, 3), (4, 3): (5, 3)}, [(2.37, 6.99), (1.65, 7.72)]),
            ([(0, 0), (0, 4), (5, 4), (5, 12)], {(-1, 2): (-2, 2), (6, 9): (7, 9)}, [(3.93, 4.44)]),
        ):
            road = {
                (x, y)
                for (ax, ay), (bx, by) in zip(corners, corners[1:])
                for x in range(min(ax, bx), max(ax, bx) + 1)
                for y in range(min(ay, by), max(ay, by) + 1)
            }
            for mirror in (1, -1):
                with self.subTest(corners=corners, mirror=mirror):
                    world = self._world(
                        {(mirror * x, y): "path" for x, y in road},
                        {(mirror * x, y): (mirror * tx, ty) for (x, y), (tx, ty) in spurs.items()},
                        [(mirror * x, y) for x, y in drops],
                    )
                    res = _backwards(world, max_trees=9)  # A cap, or going round and round would never end.
                    self._assert_walked_back(res, world, trees=2, drops=len(drops))

    def test_picks_up_a_whole_pile_before_it_turns_at_the_corner_in_sight(self) -> None:
        road = {**{(0, y): "path" for y in range(0, 8)}, **{(x, 7): "path" for x in range(1, 9)}}
        pile = [(1.4, 7.1), (1.6, 7.6), (2.1, 6.5), (2.3, 7.3), (1.5, 6.3)]
        world = self._world(road, {(-1, 2): (-2, 2), (4, 8): (4, 9)}, pile)
        res = _backwards(world)
        self._assert_walked_back(res, world, trees=2, drops=len(pile))

    def test_a_drop_past_a_corner_or_past_the_end_does_not_lose_the_line(self) -> None:
        # Only the ground below the feet is read: past the corner nothing of the line shows.
        road = {**{(0, y): "path" for y in range(0, 8)}, **{(x, 7): "path" for x in range(1, 9)}}
        for drops in ([(-1.1, 7)], [(-0.6, 7.7)], [(0, -1.1)], [(0.6, -0.8)], [(0.8, -0.2)], [(-0.8, 1.2), (-0.8, 0.2)],
                      # From drop to drop round the corner: seen from half way up the next leg it would lead either way.
                      [(0.6, 6.9), (0.5, 5.9), (0.5, 4.9), (0.5, 3.9), (0.5, 2.9)]):
            with self.subTest(drops=drops):
                world = self._world(road, {(-1, 2): (-2, 2), (4, 8): (4, 9)}, drops).chopped_up_to(8, 7, -90.0)
                self._assert_walked_back(_backwards(world), world, trees=0, drops=len(drops))

    def test_started_half_way_it_still_walks_the_whole_line_back(self) -> None:
        world = self._world(self.ROAD, {(-1, 7): (-2, 7)}, self.DROPS, start_xy=(0.0, 5.0))
        res = _backwards(world)
        self._assert_walked_back(res, world, trees=1, drops=len(self.DROPS))

    def test_a_long_way_without_drops_and_it_never_eats(self) -> None:
        world = self._world({(0, y): "path" for y in range(0, 31)}, {}, [(0.7, 1)], start_xy=(0.0, 30.0), camera_yaw_deg=180.0)
        with _cells_count(40), patch.object(tc, "_ensure_stamina", side_effect=AssertionError("checked the stamina")):
            res = _backwards(world, alone=True)
        self._assert_picked_up(res, world, [(0.7, 1)], (0, 0))
        self.assertGreater(len(world.looks), 24)
        self.assertGreater(res.cells, 900)

    def test_chopping_failed_at_the_start_of_the_route_the_pickup_walks_the_rest_of_it(self) -> None:
        for start in (0.0, 2.5):
            with self.subTest(start=start):
                world = self._world(self.ROAD, self.SPURS, self.DROPS).chopped_up_to(0, start, 0.0)
                self._assert_picked_up(_backwards(world), world, self.DROPS, (0, 10))

    def test_a_line_that_closes_on_itself_ends_once_nothing_is_left(self) -> None:
        line, drops = _line((0, 0), (0, -5), (7, -5), (7, 0), (0, 0)), [(0.7, -3), (6.4, -2)]
        world = self._world(line, {}, drops, start_xy=(0.0, -2.0))
        self._assert_over_after_two_laps(_backwards(world, alone=True), world, 24, drops=2)

    def test_started_alone_it_goes_on_from_where_the_character_stands(self) -> None:
        for yaw, end in ((180.0, 0), (0.0, 10)):
            with self.subTest(yaw=yaw):
                world = self._world(self.ROAD, self.SPURS, self.DROPS, start_xy=(0.0, 5.0), camera_yaw_deg=yaw)
                left = [d for d in self.DROPS if (d[1] > 5.0) == (end > 5) or d == (0.2, 5.6)]  # That one is within reach.
                self._assert_picked_up(_backwards(world, alone=True), world, left, (0, end))
                self.assertFalse(any(pickup.OTHER_WAY in m for m in world.logs))

    def test_started_alone_at_an_end_it_turns_round(self) -> None:
        for start in (10.0, 8.4):
            with self.subTest(start=start):
                world = self._world(self.ROAD, self.SPURS, self.DROPS, start_xy=(0.0, start))
                self._assert_picked_up(_backwards(world, alone=True), world, self.DROPS, (0, 0))

    def test_drops_that_cannot_be_picked_up_do_not_hold_it_back_forever(self) -> None:
        road = {**{(0, y): "path" for y in range(0, 8)}, **{(x, 7): "path" for x in range(1, 9)}}
        for drops in ([(5, 6.3), (-1, 7), (0.5, -1)], [(0, -1.1), (0.1, 1), (0.9, 0.6)]):
            with self.subTest(drops=drops):
                world = self._world(road, {(-1, 2): (-2, 2), (4, 8): (4, 9)}, drops, stuck_drops="pull")
                res = _backwards(world)
                self.assertEqual((res.succeeded, res.stop_reason), (True, "route_end"), world.logs[-6:])
                self._assert_reached(world)
                self.assertLessEqual(len(world.interact_holds), 24)

    def test_stops_when_blocked(self) -> None:
        world = self._world(self.ROAD, self.SPURS, [])
        world.blocked = True
        res = _backwards(world)
        self.assertEqual((res.succeeded, res.stop_reason, world.trees), (False, "blocked", 3), world.logs[-4:])

    def test_another_row_beside_either_end_is_no_corner(self) -> None:
        for mirror in (1, -1):
            with self.subTest(mirror=mirror):
                road = [(0, y) for y in range(8)] + [(x, 7) for x in range(1, 4)] + [(4, y) for y in range(7, -1, -1)]
                drops = [(4.6, 1), (3.0, 3.1), (0.7, 5), (-0.6, 1)]
                world = self._world(
                    {(mirror * x, y): "path" for x, y in road},
                    {(-mirror, 3): (-2 * mirror, 3), (5 * mirror, 3): (6 * mirror, 3)},
                    [(mirror * x, y) for x, y in drops],
                )
                res = _backwards(world, max_trees=9)  # A cap, or going round and round would never end.
                self._assert_walked_back(res, world, trees=world.trees, drops=len(drops))
                self.assertLessEqual(math.dist(world.looks[0], (4 * mirror, 0)), 1.6, "turned back before the line's end")

    def test_after_a_drop_it_steps_toward_where_the_line_is(self) -> None:
        line, soil, chop = (np.zeros((720, 1280), np.uint8) for _ in range(3))
        line[600:716, 500:520] = 255
        line[600:716, 830:850] = 255  # Between two rows: the nearer line is the one it came from.
        far = analyze_low_angle_masks(line, soil, chop)
        self.assertIsNone(far.rail_x)
        self.assertAlmostEqual(far.line_x, 519.0, delta=1.0)
        near = analyze_low_angle_masks(np.roll(line, 130, axis=1), soil, chop)
        self.assertAlmostEqual(near.rail_x, 639.5, delta=1.0)
        nothing = analyze_low_angle_masks(np.zeros_like(line), soil, chop)
        bar = np.zeros_like(line)
        bar[566:580, 200:540] = 255
        corner = analyze_low_angle_masks(bar, soil, chop)
        self.assertEqual((corner.rail_x, corner.branch_side), (None, "left"))
        above = analyze_low_angle_masks(np.roll(bar, -66, axis=0), soil, chop)  # Past the corner: the leg is behind.
        self.assertTrue(above.has_line and not above.at_corner)
        slanted = cv2.line(np.zeros_like(line), (480, 588), (1170, 624), 255, 14)
        beside = analyze_low_angle_masks(slanted, soil, chop)  # Its ends pass for a rail that lies across.
        self.assertGreater(abs(beside.rail_angle_deg), 60.0)
        runtime = SimpleNamespace(stopped=False, sleep=lambda s: None, capture=lambda: np.zeros((720, 1280, 3), np.uint8))
        for views, want in (
            ([far, near], ["left"]),
            ([nothing, nothing, corner], ["forward"] * 2),  # Behind the character; the corner is turned from there.
            ([nothing] * 5, ["forward"] * 4),
            ([above, near], ["forward"]),
            ([beside], []),
        ):
            keys: list[str] = []
            with (
                patch.object(low, "observe_low_angle_route", side_effect=views),
                patch.object(low, "_hold_binding_timed", side_effect=lambda _a, key, _s: keys.append(key)),
            ):
                low._return_to_rail(runtime, None, None, None)
            self.assertEqual(keys, want)


class OtherSideTests(unittest.TestCase):
    """After a drop beside the line the character faces that side: a tap turns it to the other one."""

    def test_takes_the_drops_on_both_sides_forward_and_backward(self) -> None:
        # Row 7: from two trees that face each other across the line. Row 5: on the line. Row 2: on one side only.
        drops = [(-1, 7), (1, 7), (0, 5), (1, 2)]
        for low_camera in (False, True):
            with self.subTest(low_camera=low_camera):
                sign = 1 if low_camera else -1
                world = _GameDropWorld(
                    {(0, sign * y): "path" for y in range(0, 10)}, {(-1, sign * 3): (-2, sign * 3)},
                    [(x, sign * y) for x, y in drops],
                    **({"speed_cells_s": 4.0, "turn_dead_s": 0.09} if low_camera else {}),
                )
                if low_camera:
                    world.CELL_X, world.REACH = _LowCamera.CELL_X, 1.7  # Its steps are almost twice as long.
                clock = SimpleNamespace(monotonic=lambda: world.clock, perf_counter=time.perf_counter)
                with patch.object(pickup, "time", clock):
                    res = _backwards(world) if low_camera else _forward(world)
                self.assertEqual((res.succeeded, res.stop_reason), (True, "route_end"), world.logs[-6:])
                self.assertEqual(world.drops, [], world.logs[-12:])
                self.assertEqual(len(world.interact_holds), 4)
                taps = [m.split("：")[1].split("s 后")[1] for m in world.logs if "轻点一下" in m]
                self.assertEqual(taps, ["出现「拾取」。", "没有「拾取」，继续走。"], world.logs[-12:])

    def _looks(self, *offers: list[float | None], stays: bool = False, **kwargs) -> list[tuple[bool, list, float]]:
        """`offers`: for each look of the walk, where the drop offered lies beside the line (px; `None`: no prompt, `nan`:
        no name), and then at each look while waiting after the tap.
        Returns for each look of the walk: whether `F` was held, the keys tapped then and how long after the hold, and
        how long it waited for a prompt after that."""
        now = [50.0]
        held_at = [0.0]
        left = iter(())
        offered: list[float | None] = [None]
        taps: list[tuple[str, float]] = []

        def _probe(*_args, **_kwargs):
            offered[0] = next(left, None)
            return None if offered[0] is None else PickupHit("template", "拾取")

        def _ocr(**_kwargs):
            x = offered[0]
            return [] if x is None or math.isnan(x) else [OCRHit("碎木", (int(640 + x + 18 - 42), 340, 42, 24), 1.0)]

        def _tap(_adapter, key: str, seconds: float) -> None:
            self.assertEqual(seconds, pickup.OTHER_SIDE_TAP_S)
            taps.append((key, round(now[0] - held_at[0], 2)))
            now[0] += seconds

        runtime = SimpleNamespace(
            stopped=False, log=lambda *a, **k: None, capture=lambda: np.zeros((720, 1280, 3), np.uint8), ocr=_ocr,
            sleep=lambda s: now.__setitem__(0, now[0] + s),
        )
        adapter = SimpleNamespace(generation=0, foreground=lambda: True)
        drops = DropPickup(runtime, adapter, SimpleNamespace(ready=True, probe=_probe), **kwargs)
        steps = []
        with (
            patch.object(pickup, "time", SimpleNamespace(monotonic=lambda: now[0])),
            patch.object(pickup, "hold_binding_timed", _tap),
            patch.object(tc, "_hold_binding_timed", lambda *_args: held_at.__setitem__(0, now[0])),
            patch.object(drops, "_drop_stays", return_value=stays),
        ):
            for at_this_look in (*offers, [], []):
                left = iter(at_this_look)
                taps.clear()
                held = drops.pick(runtime.capture(), 1.0)
                now[0] += 0.3 * held  # Getting back onto the line.
                if held:
                    drops.face_other_side()
                waited = now[0] - held_at[0] - taps[0][1] - pickup.OTHER_SIDE_TAP_S if taps else 0.0
                self.assertLess(waited, pickup.PROMPT_SHOWS_S + 0.06)
                steps.append((held, list(taps), round(min(waited, pickup.PROMPT_SHOWS_S), 2)))
        return steps

    def test_taps_once_after_a_drop_beside_the_line_and_waits_for_the_prompt(self) -> None:
        nothing = (False, [], 0.0)
        when, longest = pickup.KEYS_AGAIN_S, pickup.PROMPT_SHOWS_S
        for name, offers, steps in (
            ("on the line", [[12.0]], [(True, [], 0.0)]),
            ("its name is not shown", [[math.nan]], [(True, [], 0.0)]),
            ("nothing on the other side", [[-90.0]], [(True, [("right", when)], longest)]),
            ("one on the other side", [[90.0, None, None, -95.0], [-95.0]], [(True, [("left", when)], 0.15), (True, [], 0.0)]),
            ("the same side again", [[90.0, 80.0], [80.0]], [(True, [("left", when)], 0.05), (True, [], 0.0)]),
            (
                "the next row", [[90.0], [], [-95.0]],
                [(True, [("left", when)], longest), nothing, (True, [("right", when)], longest)],
            ),
        ):
            with self.subTest(name):
                self.assertEqual(self._looks(*offers), [*steps, nothing, nothing])
        no_tap = [(True, [], 0.0), nothing, nothing]
        self.assertEqual(self._looks([-90.0], trees_both_sides=False), no_tap)  # Sideways.
        self.assertEqual(self._looks([-90.0], stays=True), no_tap)  # Cannot be picked up: walks past the drops here.

    def test_turns_only_where_the_line_goes_straight_on(self) -> None:
        def view(ahead_px: float, **kwargs) -> LineRouteView:
            return LineRouteView(
                rail_x=640.0, skew_deg=0.0, ahead_px=ahead_px, behind_px=200.0, branches=(), end_ahead=False,
                hidden_ahead=False, line_px=5000, **{"under_feet": True, "gap_behind_px": 0.0, **kwargs},
            )

        for name, here, straight in (
            ("straight", view(358.0), True),
            ("at a corner or the end", view(10.0), False),
            ("past the end, another row further on", view(358.0, under_feet=False, gap_behind_px=60.0), False),
            ("no line", None, False),
        ):
            nav = LineRouteNavigator(observe=lambda frame: None)
            with (
                self.subTest(name),
                patch.object(line_route, "recenter_on_rail"),
                patch.object(line_route, "settled_line_view", return_value=here),
                patch.object(nav, "_back_onto_end"),
            ):
                self.assertIs(nav.return_from_detour(SimpleNamespace(stopped=False), None), straight)


class BlockedTests(unittest.TestCase):
    def test_blocked_only_when_the_walk_hardly_gets_on(self) -> None:
        view = np.random.default_rng(3).integers(0, 255, (720, 1280, 3), np.uint8)
        drop = None
        for name, moves, gone, blocked in (
            ("walks on", True, [0.4], False),
            ("slowly round a corner", True, [0.0, 0.0, 0.4], False),
            ("from drop to drop", True, [drop, 0.4, 0.15], False),
            ("steps against a tree", False, [0.4], True),  # Reckoned to have got on, but the view stays the same.
            ("turns left and right on the spot", True, [0.0], True),
            ("steps across and back", True, [0.4, -0.4], True),
            ("steps away from a drop that draws it back", True, [drop, 0.4, 0.0], True),
        ):
            with self.subTest(name), patch.object(DropPickup, "_drop_stays", return_value=False):
                drops = DropPickup(None, None, SimpleNamespace(ready=True))
                stopped = None
                for i, cells in enumerate(gone[i % len(gone)] for i in range(pickup.BLOCKED_LOOKS * len(gone))):
                    with patch.object(drops, "_hold", return_value=cells is drop):
                        try:
                            held = drops.pick(np.roll(view, 40 * i, axis=0) if moves else view, cells or 0.0)
                        except side._Stop as stop:
                            stopped = (stop.ok, stop.reason)
                            self.assertGreaterEqual(i + 1, pickup.BLOCKED_LOOKS)
                            break
                    self.assertEqual(held, cells is drop)
                self.assertEqual(stopped, (False, "blocked") if blocked else None)


class LapTests(unittest.TestCase):
    """A line that closes on itself has no end: over after two laps without a drop. Any other is walked to its end."""

    def _walk(self, legs: list[tuple[float, int]], drops: tuple[float, ...] = ()) -> tuple[str | None, float]:
        """`legs`: how many cells, and which way the line turns after them. `drops`: that many cells from the start.
        Returns why the walk ended before the last leg did, if so, and how far it went."""
        way, left = 0.0, sorted(drops)

        def _pickup(*_args, **_kwargs) -> bool:
            here = bool(left) and left[0] <= way
            if here:
                left.pop(0)
            return here

        runtime = SimpleNamespace(sleep=lambda s: None)
        walk = DropPickup(runtime, None, SimpleNamespace(ready=True), trees_both_sides=False)
        with (
            patch.object(tc, "_frame_ground_mad", return_value=99.0),
            patch.object(tc, "pickup_on_walk_frame", side_effect=_pickup),
            patch.object(walk, "_drop_stays", return_value=False),
        ):
            try:
                for cells, turn in legs:
                    looks = math.ceil(cells / 5.0)
                    for _ in range(looks):
                        way += cells / looks
                        walk.pick(None, cells / looks)
                    if turn:
                        walk.turned(turn)
            except side._Stop as stop:
                self.assertEqual(stop.ok, stop.reason == "no_more_drops")
                return stop.reason, way
        return None, way

    def test_only_a_line_that_closes_on_itself_is_over_before_its_end(self) -> None:
        rows = [leg for i in range(8) for leg in ((110, (-1) ** i), (6, (-1) ** i))]
        inward = [(110 - 5 * max(0, (i - 1) // 2), 1) for i in range(40)]
        notched = [(60, 1), (30, 1), (30, -1), (30, 1), (30, 1), (60, 1)]
        field = [(116, 1), (6, 1), (110, -1), (6, -1), (110, 1), (6, 1), (116, 1), (18, 1)]
        for name, line, closed in (
            ("1000 cells straight on", [(1000, 0)], False),
            ("row by row", rows, False),
            ("winds inward", inward, False),
            ("there and back", [(110, 1), (6, 1)] * 2, True),
            ("a notch", notched, True),
            ("around a field", field, True),
        ):
            lap = sum(cells for cells, _ in line)
            for seed, mirror in product(range(10), (1, -1)):
                # The same row does not come out as the same length every time.
                noise = np.random.default_rng(seed).normal(1.0, 0.03, 12 * len(line))
                legs = [(cells * k, mirror * turn) for (cells, turn), k in zip(line * (12 if closed else 1), noise)]
                with self.subTest(name, seed=seed, mirror=mirror):
                    ended, way = self._walk(legs)
                    if not closed:
                        self.assertIsNone(ended)
                        continue
                    self.assertEqual(ended, "no_more_drops")
                    self.assertTrue(1.8 * lap < way < 3.8 * lap, way / lap)
                    ended, further = self._walk(legs, drops=(0.3 * lap, 1.3 * lap))
                    self.assertEqual(ended, "no_more_drops")
                    self.assertGreater(further, 3.1 * lap)
        # A drop that cannot be picked up is there again on every lap.
        self.assertEqual(self._walk([(110, 1), (6, 1)] * 100, drops=tuple(range(50, 9999, 232)))[0], "too_long")


class SpotTests(unittest.TestCase):
    def test_tells_a_character_that_stands_still_from_one_that_moved_a_little(self) -> None:
        world = _DropWorld(ForwardTests.ROAD, ForwardTests.SPURS, [])

        def look(x: float, y: float, notices: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
            world.wx, world.wy = x, y
            frame = world.capture()
            for top in range(300, 300 + 48 * notices, 48):  # They stay put on the screen, wherever the character is.
                cv2.rectangle(frame, (150, top), (400, top + 40), (40, 30, 30), -1)
                cv2.putText(frame, "Wood x1", (180, top + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            return pickup._ground_detail(frame)

        spot = look(0.6, -5.2)
        self.assertTrue(pickup._same_spot(spot, look(0.6, -5.2), pickup.SPOT_STILL_PX))
        self.assertTrue(pickup._same_spot(spot, look(0.7, -5.3), pickup.SPOT_NEAR_PX))
        for x, y in ((0.75, -5.2), (0.6, -5.4), (0.9, -5.2), (0.6, -4.2)):
            self.assertFalse(pickup._same_spot(spot, look(x, y), pickup.SPOT_STILL_PX), (x, y))
        self.assertFalse(pickup._same_spot(spot, look(0.2, -5.8), pickup.SPOT_NEAR_PX))
        self.assertTrue(pickup._same_spot(spot, look(0.6, -5.2, notices=3), pickup.SPOT_STILL_PX))
        self.assertFalse(pickup._same_spot(look(0.6, -5.2, notices=3), look(0.2, -4.6, notices=3), pickup.SPOT_NEAR_PX))
        for yaw in (0.0, 90.0):  # The road runs up the screen, or across it: along itself it looks the same everywhere.
            world.camera_yaw_deg = yaw
            on_the_road = look(0.0, -5.0)
            self.assertTrue(pickup._same_spot(on_the_road, look(0.0, -5.0), pickup.SPOT_STILL_PX))
            for y in (-5.1, -4.8, -4.5, -4.0, -3.0):
                self.assertFalse(pickup._same_spot(on_the_road, look(0.0, y), pickup.SPOT_STILL_PX), (yaw, y))
                if abs(y + 5.0) > 0.25:
                    self.assertFalse(pickup._same_spot(on_the_road, look(0.0, y), pickup.SPOT_NEAR_PX), (yaw, y))


class TurnaroundTests(unittest.TestCase):
    def test_the_turn_can_leave_the_camera_pitch_alone(self) -> None:
        runtime = SimpleNamespace(stopped=False, controller=None, sleep=lambda s: None, capture=lambda: np.zeros((2, 2, 3), np.uint8))
        adapter = SimpleNamespace(check=lambda: None)
        for restore, pitched in ((True, True), (False, False)):
            moves: list[tuple[int, int]] = []
            done = smooth_white_line_turnaround(
                runtime, adapter, plan_fn=lambda f: LineContour2DPlan(True, False, bearing_deg=0.0, reach_px=200.0),
                camera_move_fn=lambda _c, dx, dy=0: moves.append((dx, dy)), px_per_deg=10.0, restore_pitch=restore,
            )
            self.assertTrue(done)
            self.assertEqual(any(dy for _, dy in moves), pitched)
            self.assertGreaterEqual(sum(dx for dx, _ in moves), 1350)


class SettingsTests(unittest.TestCase):
    """How to walk is set in 自动砍树: as its last run in this queue had it, or else as saved in the client."""

    WALKS = ("route_style", "line_walk", "tree_side", "sunrise", "sunset", "pitch_u")

    @staticmethod
    def _client_params(options: dict, values: dict) -> dict[str, Any]:
        """What the client puts into the chopping's params for these option values."""
        params: dict[str, Any] = {}

        def add(override: dict, fill=lambda v: v) -> None:
            for key, value in override.get("Obsyc_TreeChopping", {}).get("custom_action_param", {}).items():
                params[key] = fill(value)

        def walk(names) -> None:
            for name in names:
                option, value = options[name], values.get(name, {})
                if option["type"] == "input":
                    entered = {i["name"]: i["default"] for i in option["inputs"]} | value.get("values", {})
                    add(option.get("pipeline_override", {}), lambda v: entered.get(str(v).strip("{}"), v))
                    continue
                default = option["default_case"]
                chosen = value.get("caseName", {True: "Yes", False: "No"}.get(value.get("value"), default))
                case = next(c for c in option["cases"] if c["name"] == chosen)
                add(case.get("pipeline_override", {}))
                walk(case.get("option", ()))

        walk(["TreeChopping_Route"])
        return params

    def test_reads_the_same_settings_as_the_client_hands_to_the_chopping(self) -> None:
        options = json.loads((ROOT / "tasks" / "TreeChopping.json").read_text(encoding="utf-8"))["option"]
        cases = [[c["name"] for c in options[name]["cases"]] for name in ("TreeChopping_Route", "TreeChopping_LineWalk")]
        typed = {
            "TreeChopping_SunHours": {"type": "input", "values": {"sunrise": "06:30", "sunset": "18:00"}},
            "TreeChopping_LowAnglePitchUp": {"type": "input", "values": {"pitch_u": "0.4"}},
        }
        seen = set()
        for route, walk in product(*cases):
            with self.subTest(route=route, walk=walk):
                values = {
                    "TreeChopping_Route": {"type": "select", "caseName": route},
                    "TreeChopping_LineWalk": {"type": "select", "caseName": walk},
                    **typed,
                }
                task = {"taskName": "tree_chopping", "enabled": True, "optionValues": values}
                saved = pickup.saved_walk({"instances": [{"id": "a", "tasks": [task]}]}, "a")
                handed = self._client_params(options, values)
                self.assertEqual(saved, {k: v for k, v in handed.items() if k in self.WALKS})
                seen.add(pickup.walk_of(saved))
        self.assertEqual(seen, {"forward", "side", "low_angle", None})
        self.assertEqual(pickup.saved_walk({}, None), {"route_style": "line", "line_walk": "forward"})

    def test_of_several_chopping_tasks_the_one_on_this_page_counts_and_a_ticked_one_first(self) -> None:
        def task(walk: str, enabled: bool, name: str = "tree_chopping") -> dict:
            return {"taskName": name, "enabled": enabled, "optionValues": {"TreeChopping_LineWalk": {"type": "select", "caseName": walk}}}

        here = {"id": "here", "tasks": [task("side_left", False), task("side_right", True)]}
        other = {"id": "other", "tasks": [task("forward", True)]}
        none = {"id": "none", "tasks": [task("side_left", True, "tree_chopping_pickup")]}
        for pages, page_id, tree_side in (
            ([other, here], "here", "right"),
            ([other, {**here, "tasks": here["tasks"][:1]}], "here", "left"),
            ([none, here, other], "none", "right"),
            ([here, other], "other", None),
        ):
            with self.subTest(page=page_id, pages=[p["id"] for p in pages]):
                self.assertEqual(pickup.saved_walk({"instances": pages}, page_id).get("tree_side"), tree_side)

    def test_the_run_before_comes_first_then_the_client_then_the_defaults(self) -> None:
        self.addCleanup(setattr, tc, "last_run", tc.last_run)
        defaults = {"route_style": "line", "line_walk": "forward", "sunrise": "07:00"}
        context = SimpleNamespace(get_node_data=lambda name: {"action": {"param": {"custom_action_param": dict(defaults)}}})
        config = {"instances": [{"id": "a", "tasks": [{
            "taskName": "tree_chopping", "enabled": True,
            "optionValues": {"TreeChopping_LineWalk": {"type": "select", "caseName": "side_right"}},
        }]}]}
        with patch.object(pickup, "mxu_config", return_value=config):
            tc.last_run = {"route_style": "low_angle_backward"}
            self.assertEqual(pickup.chopping_params(context), ({"route_style": "low_angle_backward"}, True))
            # Used up: a second pickup in the queue starts from where the first one ended.
            self.assertEqual(
                pickup.chopping_params(context), ({**defaults, "line_walk": "side", "tree_side": "right"}, False)
            )
        for broken in (OSError("gone"), ValueError("no JSON")):
            with patch.object(pickup, "mxu_config", side_effect=broken):
                self.assertEqual(pickup.chopping_params(context), (defaults, False))
        with patch.object(pickup, "mxu_config", return_value={"instances": [{"tasks": ["?"]}]}):
            self.assertEqual(pickup.chopping_params(context), (defaults, False))


class TaskTests(unittest.TestCase):
    def test_the_chopping_leaves_its_params_for_the_pickup_after_it(self) -> None:
        self.addCleanup(setattr, tc, "last_run", tc.last_run)
        params = {"route_style": "line", "line_walk": "side", "tree_side": "right"}
        argv = SimpleNamespace(custom_action_param=json.dumps(params), task_detail=None)
        runtime = SimpleNamespace(log=lambda *a, **k: None, _foreground_input=lambda: None)
        runs: list[tuple[dict, bool]] = []

        def _run(*args, back: bool) -> PickupResult:
            runs.append((args[5], back))
            return PickupResult(len(runs) == 1, "route_end")

        with (
            patch.object(TreeChoppingAction, "_run_route", side_effect=RuntimeError("stopped half way")),
            self.assertRaises(RuntimeError),
        ):
            TreeChoppingAction.run.__wrapped__(TreeChoppingAction(), None, argv)
        with (
            patch.object(pickup, "Runtime", return_value=runtime),
            patch.object(pickup, "display_profile", return_value=None),
            patch.object(pickup, "node_action_params", return_value={"route_style": "line"}),
            patch.object(pickup, "mxu_config", return_value=None),
            patch.object(pickup, "run_pickup", side_effect=_run),
        ):
            context = SimpleNamespace(get_node_data=lambda name: {})
            action = TreeChoppingPickupAction()
            self.assertIs(TreeChoppingPickupAction.run.__wrapped__(action, context, argv), True)
            self.assertIs(TreeChoppingPickupAction.run.__wrapped__(action, context, argv), False)
        self.assertEqual(runs, [(params, True), ({"route_style": "line", "line_walk": "forward"}, False)])

    def test_is_listed_right_below_the_chopping_and_in_its_preset(self) -> None:
        fragment = json.loads((ROOT / "tasks" / "TreeChopping.json").read_text(encoding="utf-8"))
        chop, pick = fragment["task"]
        self.assertEqual((chop["name"], pick["name"]), ("tree_chopping", "tree_chopping_pickup"))
        self.assertEqual((pick["group"], pick["controller"]), (chop["group"], chop["controller"]))
        self.assertNotIn("option", pick)
        node = json.loads((ROOT / "resource" / "pipeline" / "common.json").read_text(encoding="utf-8"))[pick["entry"]]
        self.assertEqual((node["action"], node["custom_action"]), ("Custom", "obsyc.tree_chopping_pickup"))
        presets = json.loads((ROOT / "tasks" / "Presets.json").read_text(encoding="utf-8"))["preset"]
        preset = next(p for p in presets if p["name"] == "TreeChopping")
        self.assertEqual(
            [(t["name"], t["enabled"]) for t in preset["task"]],
            [("tree_chopping", True), ("tree_chopping_pickup", False), ("close_game", False)],
        )


if __name__ == "__main__":
    unittest.main()

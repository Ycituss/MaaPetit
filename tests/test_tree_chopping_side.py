from __future__ import annotations

import contextlib
import json
import math
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from obsyc.agent.action import tree_chopping_side as side
from obsyc.agent.action.assist.pickup_prompt import HOLD_SECONDS, PickupDetector, PickupHit
from obsyc.agent.action.tree_chopping import TreeChoppingAction, TreeChoppingResult, run_tree_chopping_loop
from obsyc.agent.game_keys import GameKeys
from obsyc.agent.tree_chopping import side as sv
from obsyc.agent.tree_chopping.vision import TreeChoppingVision

from .test_tree_chopping import _VirtualTileWorld, _install_swing_recorder
from .test_tree_chopping_line import _line_world, _patched_camera


def _side_frame(lighting: str = "day") -> np.ndarray:
    """A horizontal white-line road through the feet, chopping spots two cells apart above it."""
    cells = {(x, 0): "path" for x in range(-8, 9)}
    spots = (-6, -4, -2, 2, 4, 6)
    cells.update({(x, -1): "chop" for x in spots})
    world = _VirtualTileWorld(cells, route_style="line", lighting=lighting, tree_cells={(x, -2) for x in spots})
    return world.capture()


def _sight(tiles=(), right=("edge", 1276.0, None, None), left=("edge", 4.0, None, None), feet=()) -> sv.SideSight:
    road = sv.SideRoad(450.0, 0.0, np.zeros((10, 2)), sv.RoadEnd(left[1], left[0], left[2], left[3]),
                       sv.RoadEnd(right[1], right[0], right[2], right[3]), list(feet))
    return sv.SideSight(road, [sv.SideTile(float(x), 383.0, 85, "full", 1) for x in tiles], 20.0)


class SideVisionTests(unittest.TestCase):
    def test_road_and_tiles_by_day_and_night(self) -> None:
        for lighting in ("day", "night"):
            with self.subTest(lighting=lighting):
                sight = sv.see(_side_frame(lighting))
                self.assertIsNotNone(sight.road)
                assert sight.road is not None
                self.assertLessEqual(abs(sight.road.dy), 6)
                self.assertLessEqual(abs(sight.road.deg), 1.0)
                self.assertEqual((sight.road.left.reason, sight.road.right.reason), ("edge", "edge"))
                whole = [round(t.x - sv.OX) for t in sight.tiles_on(1) if t.kind == "full"]
                for x in (-400, -200, 200, 400):
                    self.assertTrue(any(abs(w - x) <= 15 for w in whole), (x, whole))
                self.assertFalse(sight.tiles_on(-1))

    def test_ground_shift_follows_a_strafe(self) -> None:
        a = _side_frame()
        b = np.roll(a, -40, axis=1)  # The ground slides left: the character walked right.
        dx, _dy, r = sv.ground_shift(a, b)
        self.assertGreaterEqual(r, sv.VO_MIN_RESPONSE)
        self.assertAlmostEqual(dx, -40.0, delta=3.0)

    def test_tile_shift_matches_the_row_and_rejects_a_cell_off(self) -> None:
        prev = [(840.0, 383.0), (1027.0, 383.0)]
        cur = [(800.0, 383.0), (987.0, 383.0)]
        d = sv.tile_shift(prev, cur, direction=+1)
        self.assertIsNotNone(d)
        assert d is not None
        self.assertAlmostEqual(d, -40.0 * sv.PITCH_ROAD / sv.pitch_at(383.0), delta=1.0)
        # Walking left the ground moves right, and one cell (187 px) the other way is more than a frame's shift.
        self.assertIsNone(sv.tile_shift(prev, cur, direction=-1))

    def test_open_road_end_stays_stop_across_sub_bin_offsets_and_detects_real_occluder(self) -> None:
        cells = {(0, y): "path" for y in range(0, -12, -1)}
        spurs = {(1, y): (2, y) for y in (-2, -4, -6, -8, -10)}
        cells.update({sp: "chop" for sp in spurs})
        for i in range(16):
            wy = -8.0 - i * 0.01
            with self.subTest(wy=round(wy, 2)):
                world = _line_world(cells, spurs, start_xy=(0.0, wy), camera_yaw_deg=90.0, lighting="day")
                sight = sv.see(world.capture())
                self.assertIsNotNone(sight.road)
                assert sight.road is not None
                self.assertEqual(sight.road.left.reason, "stop")

        # A genuine high-texture occluder (e.g., foliage/prompt) spanning >= 3 bins past the end still reads "hidden".
        world = _line_world(cells, spurs, start_xy=(0.0, -8.0), camera_yaw_deg=90.0, lighting="day")
        frame = world.capture()
        sight = sv.see(frame)
        assert sight.road is not None and sight.road.left.x is not None
        x1 = int(sight.road.left.x) - 4
        x0 = max(0, x1 - 36)
        patch_h, patch_w = 80, x1 - x0
        checker = ((np.indices((patch_h, patch_w)).sum(axis=0) % 2) * 180 + 30).astype(np.uint8)
        frame[410:490, x0:x1] = np.repeat(checker[:, :, None], 3, axis=2)
        occluded_sight = sv.see(frame)
        self.assertIsNotNone(occluded_sight.road)
        assert occluded_sight.road is not None
        self.assertEqual(occluded_sight.road.left.reason, "hidden")


class LegTrackTests(unittest.TestCase):
    def test_tiles_scale_to_the_road_row_and_correct_the_position(self) -> None:
        tr = sv.LegTrack(+1)
        for st in (1, 2):
            tr.observe(_sight([840, 1027, 1214]), st)
        self.assertEqual([round(t.u) for t in tr.tiles], [214, 414, 614])
        tr.moved(212.0)  # Walked 200, the shift measured 12 too many.
        info = tr.observe(_sight([653, 840, 1027]), 3)
        self.assertAlmostEqual(tr.s, 200.0, delta=2.0)
        self.assertAlmostEqual(info.get("fix", 0.0), -12.0, delta=2.0)
        first = tr.target(None, 70.0)
        assert first is not None
        self.assertAlmostEqual(first.u, 214.0, delta=3.0)
        first.chopped = True
        second = tr.target(None, 70.0)
        assert second is not None
        self.assertAlmostEqual(second.u, 414.0, delta=3.0)

    def test_corner_needs_two_sightings_and_drops_once_the_road_runs_past(self) -> None:
        tr = sv.LegTrack(+1)
        tr.observe(_sight(right=("hidden", 1000.0, "down", 1010.0)), 1)
        self.assertIsNone(tr.stop_at())
        tr.observe(_sight(right=("hidden", 1004.0, "down", 1012.0)), 2)
        corner = tr.stop_at()
        assert corner is not None
        self.assertEqual(corner.kind, "down")
        self.assertAlmostEqual(corner.u, 371.0, delta=4.0)
        for st in (3, 4, 5):
            tr.observe(_sight(), st)
        self.assertIsNone(tr.stop_at())

    def test_tiles_past_the_corner_belong_to_the_next_leg(self) -> None:
        tr = sv.LegTrack(+1)
        for st in (1, 2):
            tr.observe(_sight([840, 1214], right=("stop", 1000.0, "up", 1000.0)), st)
        corner = tr.stop_at()
        tile = tr.target(corner, 70.0)
        assert corner is not None and tile is not None
        self.assertAlmostEqual(tile.u, 214.0, delta=3.0)

    def test_vertical_road_at_the_leg_start_is_the_one_just_come_along(self) -> None:
        tr = sv.LegTrack(+1)
        for st in (1, 2, 3):
            tr.observe(_sight(right=("hidden", 700.0, None, None), feet=("down",)), st)
        self.assertIsNone(tr.stop_at())

    def test_corner_at_the_feet_replaces_the_same_corner_measured_from_afar(self) -> None:
        tr = sv.LegTrack(+1)
        for st in (1, 2):
            tr.observe(_sight(right=("hidden", 900.0, "down", 960.0)), st)
        tr.moved(250.0)
        for st in (3, 4):
            tr.observe(_sight(right=("none", None, None, None), feet=("down",)), st)
        corner = tr.stop_at()
        assert corner is not None
        self.assertAlmostEqual(corner.u, 250.0, delta=5.0)
        self.assertEqual(len(tr.ends), 1)

    def test_overshot_corner_is_walked_back_to(self) -> None:
        tr = sv.LegTrack(+1)
        for st in (1, 2):
            tr.observe(_sight(right=("hidden", 900.0, "down", 940.0)), st)
        tr.moved(450.0)
        tr.observe(_sight(right=("none", None, None, None)), 3)
        corner = tr.stop_at()
        assert corner is not None
        self.assertEqual(corner.kind, "down")
        self.assertLess(tr.fwd(corner.u), -100.0)

    def test_tile_hidden_under_the_character_at_the_start_is_chopped_after_passing_it(self) -> None:
        tr = sv.LegTrack(+1)
        tr.observe(_sight([1027]), 1)
        tr.moved(250.0)
        for st in (2, 3):
            tr.observe(_sight([500, 840]), st)
        tile = tr.target(None, 70.0)
        assert tile is not None
        self.assertAlmostEqual(tile.u, 100.0, delta=10.0)
        # Tiles already behind on the very first frame lie before the start and are not walked back to.
        tr = sv.LegTrack(+1)
        for st in (0, 1):
            tr.observe(_sight([306, 480, 856, 1040]), st)
        tile = tr.target(None, 70.0)
        assert tile is not None
        self.assertGreater(tr.fwd(tile.u), 0.0)

    def test_walking_left_looks_to_the_left(self) -> None:
        tr = sv.LegTrack(-1)
        for st in (1, 2):
            tr.observe(_sight([440, 253], left=("stop", 200.0, "up", 200.0)), st)
        corner = tr.stop_at()
        tile = tr.target(corner, 70.0)
        assert corner is not None and tile is not None
        self.assertLess(corner.u, 0.0)
        self.assertTrue(-250.0 < tile.u < 0.0)


class NoStepLimitTests(unittest.TestCase):
    """A route has no step limit; only a long run of steps without chopping stops it as stuck."""

    def _route(self, chop_every: int | None, **options: int) -> side._SideRoute:
        route = object.__new__(side._SideRoute)
        route.logs = []
        route.runtime = SimpleNamespace(stopped=False, log=route.logs.append)
        route.opt = side.SideRouteOptions(**options)
        route.ahead = 1
        route.trees = route.eaten = route.steps = route.chop_step = 0
        route.mover = SimpleNamespace(lat_speed=100.0)
        route.log = lambda text, show=False: None
        route.startup = lambda: None

        def step() -> None:
            route.steps += 1
            if chop_every and route.steps % chop_every == 0:
                route.trees += 1
                route.chop_step = route.steps
            if route.trees >= 600:
                raise side._Stop(True, "route_end", "")

        route.step = step
        return route

    def test_long_route_is_not_cut_short(self) -> None:
        with patch.object(side.tc, "_reset_trace_sequence"):
            result = self._route(chop_every=4).run()
        self.assertEqual((result.stop_reason, result.trees_chopped), ("route_end", 600))
        self.assertGreater(result.grid_steps, 1500)

    def test_steps_without_chopping_stop_like_the_forward_walk(self) -> None:
        with patch.object(side.tc, "_reset_trace_sequence"):
            route = self._route(chop_every=None)
            result = route.run()
        budget = side.tc.DEFAULT_MAX_STEPS_WITHOUT_TREE
        self.assertEqual((result.stop_reason, result.grid_steps), ("steps_without_tree", budget))
        self.assertFalse(result.succeeded)
        self.assertTrue(any(f"连续 {budget} 步没有砍到树" in m for m in route.logs))

    def test_step_budget_comes_from_the_action_params(self) -> None:
        with patch.object(side.tc, "_reset_trace_sequence"):
            result = self._route(chop_every=None, max_steps_without_tree=30).run()
        self.assertEqual((result.stop_reason, result.grid_steps), ("steps_without_tree", 30))


class StepOntoTileTests(unittest.TestCase):
    """Chopping first steps onto the tile with a short press whatever the facing (the game turns in place first), then
    checked corrections; a correction that did not move the character is pressed longer."""

    def _route(self, offs: list[float]) -> tuple[side._SideRoute, list[tuple[str, float]], list[str]]:
        it = iter(offs)
        keys: list[tuple[str, float]] = []
        route = object.__new__(side._SideRoute)

        def hold(key: str, seconds: float) -> float:
            keys.append((key, seconds))
            mover.facing = key
            return seconds

        def vertical(px: float, lo: float = 0.06, hi: float = 0.7) -> tuple[float, bool]:
            return hold("forward" if px >= 0 else "backward", max(lo, 0.3)), False

        mover = SimpleNamespace(facing="right", settle=lambda s: None, face_tree=lambda: False, hold=hold,
                                vertical=vertical)
        route.mover = mover
        route.opt = side.SideRouteOptions(chop_hold_s=2.0)
        route.runtime = route.adapter = route.vision = route.food_vision = None
        route.pickup_detector = route.dialogue_detector = None
        route.trees = route.eaten = route.stuck = route.steps = route.chop_step = 0
        logs: list[str] = []
        route.log = lambda text, show=False: logs.append(text)
        route.capture = lambda: np.zeros((720, 1280, 3), np.uint8)
        route.break_vo = lambda: None
        route.return_to_road = lambda: True
        self._see = patch.object(sv, "see", side_effect=lambda f: SimpleNamespace(road=SimpleNamespace(dy=next(it))))
        return route, keys, logs

    def _chop(self, route: side._SideRoute) -> SimpleNamespace:
        tile = SimpleNamespace(chopped=False)
        with (
            self._see,
            patch.object(side.tc, "_execute_chop_and_pickup", return_value=("ok", 0, "north")),
            patch.object(side.tc, "_save_trace_snapshot"),
        ):
            route.chop(tile, 0.0)
        return tile

    def test_first_press_is_short_whatever_the_facing(self) -> None:
        route, keys, _ = self._route([50.0])
        self.assertTrue(self._chop(route).chopped)
        self.assertEqual(keys, [("forward", side.STEP_FIRST_S)])

    def test_correction_that_did_not_move_is_pressed_longer_and_checked(self) -> None:
        route, keys, logs = self._route([8.0, 8.0, 52.0])  # Turned only, then a correction that did not move.
        self.assertTrue(self._chop(route).chopped)
        self.assertEqual(len(keys), 3, keys)  # The step and two corrections.
        self.assertGreaterEqual(keys[1][1], side.STEP_FIX_MIN_S)
        self.assertGreaterEqual(keys[2][1], side.STEP_FIX_MIN_S + side.STEP_FIX_MORE_S - 1e-9)
        self.assertIn("离路52", next(t for t in logs if t.startswith("砍树")))


def _assert_each_spot_chopped_once_facing_up(
    test: unittest.TestCase, records, spot_to_tree: dict[tuple[int, int], tuple[int, int]], chop_hits: int = 3
) -> None:
    """Each tree chopped once, standing on its chopping spot, the trunk straight up the screen, facing it (`W`)."""
    hit: list[tuple[int, int]] = []
    for idx in range(0, len(records), chop_hits):
        wx, wy, yaw, code = records[idx]
        rad = math.radians(yaw)
        right = (math.cos(rad), math.sin(rad))
        up = (math.sin(rad), -math.cos(rad))
        best = min(spot_to_tree, key=lambda c: math.hypot(c[0] - wx, c[1] - wy))
        tree = spot_to_tree[best]
        rel = (tree[0] - wx, tree[1] - wy)
        where = f"swing group #{idx // chop_hits + 1} at ({wx:.2f},{wy:.2f}) spot={best} tree={tree}"
        test.assertLessEqual(math.hypot(best[0] - wx, best[1] - wy), 0.5, f"not on the chopping spot: {where}")
        test.assertLessEqual(abs(rel[0] * right[0] + rel[1] * right[1]), 0.5, where)
        test.assertGreater(rel[0] * up[0] + rel[1] * up[1], 0.5, where)
        test.assertEqual(code, ord("W"), f"not facing the trunk: {where}")
        hit.append(best)
    test.assertEqual(len(set(hit)), len(hit), f"duplicate chop: {hit}")


@contextlib.contextmanager
def _side_sim(world: _VirtualTileWorld):
    """The simulator has no clock of its own: a held key moves it by the time waited, so the hold that captures
    frames while walking is played in 0.1 s slices; its capture takes no keyword arguments."""

    def _capture(*_args, **_kwargs):
        return _VirtualTileWorld.capture(world)

    def _hold_watch(adapter, key, seconds, poll):
        left = float(seconds)
        with adapter.pressed(key):
            while left > 1e-9:
                d = min(side.WATCH_INTERVAL_S, left)
                adapter.wait(d, restore=False)
                left -= d
                if left > side.WATCH_MIN_LEFT_S:
                    poll()
        return float(seconds), False

    with (
        _patched_camera(world),
        patch.object(world, "capture", side_effect=_capture),
        patch.object(side, "_hold_watch", side_effect=_hold_watch),
    ):
        yield


class SideRouteLoopTests(unittest.TestCase):
    """Whole white-line routes walked sideways in the simulator (`line_walk="side"`)."""

    def setUp(self) -> None:
        self.vision = TreeChoppingVision()

    def _run(self, world: _VirtualTileWorld, tree_side: str, **kwargs) -> TreeChoppingResult:
        with _side_sim(world):
            return run_tree_chopping_loop(
                world,
                world,
                self.vision,
                route_style="line",
                line_walk="side",
                tree_side=tree_side,
                line_detector="cv",
                chop_hits=3,
                max_steps_without_tree=200,
                **kwargs,
            )

    def test_travel_pickup_does_not_change_strafe_timing_or_targets(self) -> None:
        cells = {(0, y): "path" for y in range(0, -8, -1)}
        spurs = {(-1, y): (-2, y) for y in (-2, -4, -6)}
        cells.update({sp: "chop" for sp in spurs})

        def run(enabled):
            world = _line_world(cells, spurs)
            records = _install_swing_recorder(world)
            detector = PickupDetector()
            probe = detector.probe

            def with_drop(frame, runtime, **kwargs):
                self.assertFalse(world._active_key_codes)
                if not world.interact_holds and not world.swings:
                    self.assertEqual(world.key_holds[-1][0], ord("D"))
                    return PickupHit("template", "拾取")
                return probe(frame, runtime, **kwargs)

            with patch.object(detector, "probe", side_effect=with_drop):
                result = self._run(world, "left", pickup_on_move=enabled, pickup_detector=detector)
            self.assertEqual(result.stop_reason, "route_end", world.logs[-8:])
            _assert_each_spot_chopped_once_facing_up(self, records, spurs)
            self.assertEqual(world.interact_holds, [HOLD_SECONDS] * enabled + [1.0] * 3)
            return [key for key in world.key_holds if key[0] != ord("F")], records, world._captures

        self.assertEqual(run(True), run(False))

    def test_straight_route_by_day_and_night_trees_on_either_side(self) -> None:
        for lighting in ("day", "night"):
            for tree_side, sx in (("left", -1), ("right", 1)):
                with self.subTest(lighting=lighting, tree_side=tree_side):
                    cells = {(0, y): "path" for y in range(0, -12, -1)}
                    spurs = {(sx, y): (2 * sx, y) for y in (-2, -4, -6, -8, -10)}
                    cells.update({sp: "chop" for sp in spurs})
                    world = _line_world(cells, spurs, lighting=lighting)
                    records = _install_swing_recorder(world)
                    res = self._run(world, tree_side)
                    self.assertTrue(res.succeeded, world.logs[-8:])
                    self.assertEqual(res.stop_reason, "route_end")
                    self.assertEqual(res.trees_chopped, 5)
                    _assert_each_spot_chopped_once_facing_up(self, records, spurs)
                    self.assertTrue(any("镜头向" in m and "转 90°" in m for m in world.logs))

    def test_right_angle_corner_starts_a_new_leg(self) -> None:
        # North five cells, then east; trees on the walker's left: west of the first leg, north of the second.
        cells = {**{(0, y): "path" for y in range(0, -7, -1)}, **{(x, -6): "path" for x in range(1, 8)}}
        spurs = {(-1, -2): (-2, -2), (-1, -4): (-2, -4), (3, -7): (3, -8), (5, -7): (5, -8), (7, -7): (7, -8)}
        cells.update({sp: "chop" for sp in spurs})
        world = _line_world(cells, spurs)
        records = _install_swing_recorder(world)
        res = self._run(world, "left")
        self.assertTrue(res.succeeded, world.logs[-8:])
        self.assertEqual(res.stop_reason, "route_end")
        self.assertEqual(res.trees_chopped, 5)
        _assert_each_spot_chopped_once_facing_up(self, records, spurs)
        self.assertTrue(any("第 1 个拐角" in m for m in world.logs))

    def test_ultrawide_capture_is_refused(self) -> None:
        cells = {(0, y): "path" for y in range(0, -6, -1)}
        world = _line_world(cells, {})
        world.viewport = SimpleNamespace(aspect_dev=21 / 9 / (16 / 9))
        res = self._run(world, "left")
        self.assertFalse(res.succeeded)
        self.assertEqual(res.stop_reason, "unsupported_aspect")

    def test_no_road_under_the_feet_stops_without_moving_off(self) -> None:
        world = _line_world({(5, 5): "path"}, {})
        res = self._run(world, "left")
        self.assertFalse(res.succeeded)
        self.assertEqual(res.trees_chopped, 0)
        self.assertIn(res.stop_reason, ("no_start_line", "nothing_ahead"))


if __name__ == "__main__":
    unittest.main()


def _decider(track: sv.LegTrack, sight: sv.SideSight) -> tuple[side._SideRoute, list[float]]:
    """A route that only decides: walks are recorded, nothing is pressed."""
    route = object.__new__(side._SideRoute)
    walks: list[float] = []
    route.ahead = track.ahead
    route.track = track
    route.sight = sight
    route.mover = SimpleNamespace(settle=lambda s=0.0: None, lat_speed=300.0)
    route.walk = walks.append
    route.log = lambda text, show=False: None
    route.trees = route.steps = 0
    route.no_road = route.yaw_flips = route.stuck = route.align_tries = route.corner_tries = route.end_waits = 0
    route.last_skew = None
    route.last_rail = 0.0
    route.pending_turn = None
    route.end_wait_kept = False
    return route, walks


class CornerSeenOnceTests(unittest.TestCase):
    """A corner seen only once is walked to and looked at again, but never one the road was seen running on past
    (it would be walked back to and waited at until the step budget ran out), and only for a few frames."""

    def test_overruled_corner_is_not_walked_back_to(self) -> None:
        tr = sv.LegTrack(+1)
        tr.s = 500.0
        tr.ends.append(sv.EndRec(480.0, "up", seen=1, passes=2))  # Just walked past; the road runs on beyond it.
        route, walks = _decider(tr, _sight())
        decision = route.decide()
        self.assertNotIn("只看到一次", decision)
        self.assertEqual(walks, [side.CRUISE_PX])

    def test_a_corner_just_walked_past_can_still_be_overruled(self) -> None:
        tr = sv.LegTrack(+1)
        tr.s = 500.0
        rec = sv.EndRec(480.0, "up")
        tr.ends.append(rec)
        for _ in range(2):
            tr._passes(tr.s + 300.0)
        self.assertTrue(rec.overruled)
        self.assertFalse(rec.unsure)

    def test_waits_on_a_corner_seen_once_a_few_frames_then_walks_on(self) -> None:
        tr = sv.LegTrack(+1)
        tr.s = 500.0
        tr.ends.append(sv.EndRec(505.0, "down"))
        route, walks = _decider(tr, _sight())
        decisions = [route.decide() for _ in range(side.UNSURE_LOOKS + 1)]
        self.assertTrue(all("停一下再看" in d for d in decisions[:-1]), decisions)
        self.assertEqual(walks, [side.CRUISE_PX])
        self.assertNotIn("只看到一次", decisions[-1])

    def test_end_wait_counter_survives_only_end_waits(self) -> None:
        tr = sv.LegTrack(+1)
        tr.s = 500.0
        route, _ = _decider(tr, _sight())
        route.end_waits = 2
        route.decide()  # Walks on: not a wait at the end.
        self.assertEqual(route.end_waits, 0)


class EndJustPassedTests(unittest.TestCase):
    """Close to the last tree the road's end shows only once or twice before the character hides it."""

    def _decide(self, end: sv.EndRec, ahead: str) -> tuple[str, list[float]]:
        tr = sv.LegTrack(+1)
        tr.s = 500.0
        tr.ends.append(end)
        route, walks = _decider(tr, _sight(right=(ahead, None, None, None)))
        try:
            route.decide()
        except side._Stop as stop:
            return stop.reason, walks
        return "walks on", walks

    def test_nothing_ahead_just_past_an_end_seen_once_is_the_route_end(self) -> None:
        self.assertEqual(self._decide(sv.EndRec(380.0, "stop"), "none"), ("route_end", []))

    def test_an_end_further_back_or_ruled_out_or_a_covered_road_is_not(self) -> None:
        for end, ahead in (
            (sv.EndRec(250.0, "stop"), "none"),
            (sv.EndRec(380.0, "stop", passes=2), "none"),  # The road was seen running on past it.
            (sv.EndRec(380.0, "stop"), "hidden"),
        ):
            with self.subTest(end=end, ahead=ahead):
                self.assertEqual(self._decide(end, ahead), ("walks on", [side.CREEP_PX]))


class CornerOvershotTests(unittest.TestCase):
    def test_a_corner_overshot_at_every_step_is_turned_at_in_the_end(self) -> None:
        tr = sv.LegTrack(+1)
        tr.s = 470.0
        tr.ends.append(sv.EndRec(505.0, "up", seen=3))
        route, walks = _decider(tr, _sight())

        def walk(px: float) -> None:
            walks.append(px)
            tr.s = 505.0 + math.copysign(35.0, px)  # The shortest step is longer than the gap.

        route.walk = walk
        route.turn = lambda corner: "转弯"
        for _ in range(side.CORNER_LOOKS):
            self.assertNotEqual(route.decide(), "转弯")
        self.assertEqual(route.decide(), "转弯")
        self.assertEqual(len(walks), side.CORNER_LOOKS)


class _PauseAdapter:
    """A foreground input on a fake task clock; `pause_after` polls the session bumps the generation (a pause)."""

    def __init__(self, clock: list[float], pause_after: int | None) -> None:
        self.clock = clock
        self.pause_after = pause_after
        self.generation = 0
        self.polls = 0
        self.waits: list[float] = []

    @contextmanager
    def pressed(self, key: str):
        yield

    def check(self) -> None:
        pass

    def wait(self, seconds: float, *, restore: bool = True) -> None:
        self.waits.append(seconds)
        self.clock[0] += seconds

    def poll(self) -> None:
        self.polls += 1
        self.clock[0] += 0.03
        if self.pause_after is not None and self.polls >= self.pause_after:
            self.generation += 1


class PausedPressTests(unittest.TestCase):
    """A pause (game window left the front) mid-press: the task clock stops, the session releases the key; the press
    ends there and its travel is neither filled in nor used to calibrate the walking speed."""

    def _hold(self, pause_after: int | None) -> tuple[float, bool, _PauseAdapter]:
        clock = [0.0]
        adapter = _PauseAdapter(clock, pause_after)
        with patch.object(side, "task_time", SimpleNamespace(monotonic=lambda: clock[0])):
            held, cut = side._hold_watch(adapter, "right", 0.6, adapter.poll)  # type: ignore[arg-type]
        return held, cut, adapter

    def test_uninterrupted_press_runs_its_length(self) -> None:
        held, cut, adapter = self._hold(None)
        self.assertFalse(cut)
        self.assertAlmostEqual(held, 0.6, delta=0.05)
        self.assertGreater(adapter.polls, 2)

    def test_pause_ends_the_press(self) -> None:
        held, cut, adapter = self._hold(1)
        self.assertTrue(cut)
        self.assertLess(held, 0.1)
        self.assertEqual(adapter.waits, [])  # The rest of the press is not waited out.

    def test_cut_press_adds_no_overrun_travel(self) -> None:
        for cut, extra in ((False, True), (True, False)):
            with self.subTest(cut=cut):
                mover = side._Mover(SimpleNamespace(), SimpleNamespace(), +1)  # type: ignore[arg-type]
                mover.watch = lambda: None
                with patch.object(side, "_hold_watch", side_effect=lambda a, k, s, p: (s + 3.0, cut)):
                    moved = mover.walk(400.0)
                self.assertEqual(moved > 400.0, extra)
                self.assertIs(mover.interrupted, cut)

    def test_plain_press_cut_by_a_pause_is_flagged(self) -> None:
        adapter = SimpleNamespace(generation=0)
        mover = side._Mover(SimpleNamespace(), adapter, +1)  # type: ignore[arg-type]

        def paused(a, key, seconds):
            adapter.generation += 1
            return seconds

        with patch.object(side, "_hold", side_effect=paused):
            mover.vertical(80.0)
        self.assertTrue(mover.interrupted)
        with patch.object(side, "_hold", side_effect=lambda a, k, s: s):
            mover.vertical(80.0)
        self.assertFalse(mover.interrupted)

    def test_route_drops_a_cut_walk(self) -> None:
        tr = sv.LegTrack(+1)
        route, _ = _decider(tr, _sight())
        broke: list[bool] = []
        route.walk = side._SideRoute.walk.__get__(route)
        route.tiles = []
        route.vo_bad = route.vo_good = route.vo_tile = 0
        route.vo_good_px = 0.0
        route.break_vo = lambda: broke.append(True)
        logs: list[str] = []
        route.log = lambda text, show=False: logs.append(text)

        def walk(px: float) -> float:
            route.mover.interrupted = True
            route.mover.last = side._LastMove(px, 9.0, False)
            return px

        route.mover = SimpleNamespace(fwd_key="right", back_key="left", turn_cost=lambda k: 0.0, walk=walk,
                                      settle=lambda s=0.0: None, interrupted=False, last=None)
        route.walk_from = None
        route.walk(300.0)
        self.assertEqual(broke, [True])
        self.assertIsNone(route.walk_from)
        self.assertTrue(any("暂停" in t for t in logs))


class MeasuredTravelTests(unittest.TestCase):
    def test_no_tile_count_follows_measured_travel(self) -> None:
        route = object.__new__(side._SideRoute)
        route.track = sv.LegTrack(+1)
        route.no_tile_px = 0.0
        route.walk_mark = (None, 0.0)
        route.track.moved(150.0)
        route._count_walked()
        route._count_walked()  # Blocked: nothing measured, nothing added.
        self.assertEqual(route.no_tile_px, 150.0)
        route.track = sv.LegTrack(+1)  # A new leg after a turn.
        route.walk_mark = (route.track, 0.0)
        route.track.moved(-40.0)
        route._count_walked()
        self.assertEqual(route.no_tile_px, 190.0)

    def test_walking_speed_calibration_stays_in_range(self) -> None:
        route = object.__new__(side._SideRoute)
        route.ahead = 1
        route.track = sv.LegTrack(+1)
        route.track.moved(1500.0)
        route.mover = SimpleNamespace(lat_speed=490.0)
        route.walk_from = (0.0, side._LastMove(1500.0, 1.0, False))
        route.vo_bad = route.vo_good = route.stuck = 0
        route.vo_good_px = 0.0
        route.walk_turn_s = 0.0
        route._learn_speed()
        self.assertEqual(route.mover.lat_speed, side.LAT_SPEED_RANGE[1])


class ForwardViewTests(unittest.TestCase):
    def test_forward_view_is_told_from_the_side_view_by_day_and_night(self) -> None:
        cells = {(0, y): "path" for y in range(0, -12, -1)}
        spurs = {(-1, y): (-2, y) for y in (-2, -4, -6)}
        cells.update({sp: "chop" for sp in spurs})
        for lighting in ("day", "night"):
            for yaw, forward in ((0.0, True), (90.0, False), (-90.0, False), (30.0, False)):
                with self.subTest(lighting=lighting, yaw=yaw):
                    world = _line_world(cells, spurs, lighting=lighting)
                    world.camera_yaw_deg = yaw
                    self.assertIs(sv.forward_road(world.capture()), forward)


class SunHoursWarningTests(unittest.TestCase):
    """The sideways walk reads the light off the white line: a leftover invalid daylight setting is not warned about."""

    def _run(self, line_walk: str) -> tuple[list[str], dict[str, object]]:
        captured: dict[str, object] = {}
        logs: list[str] = []
        ctx = SimpleNamespace(
            tasker=SimpleNamespace(controller=SimpleNamespace(info={"type": "linux"})),
            get_node_data=lambda name: {},
        )
        argv = SimpleNamespace(node_name="Obsyc_TreeChopping", custom_action_param=json.dumps(
            {"route_style": "line", "line_walk": line_walk, "sunrise": "18:00", "sunset": "06:00"}))
        runtime = SimpleNamespace(
            log=lambda msg, *a, **k: logs.append(msg), context=ctx, controller=SimpleNamespace(info={"type": "linux"}),
            stopped=False, capture_vertical_scale=1.0, game_keys=GameKeys(), _foreground_input=lambda: SimpleNamespace(),
        )

        def loop(runtime, adapter, vision, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(succeeded=True)

        with (
            patch("obsyc.agent.action.tree_chopping.Runtime", return_value=runtime),
            patch("obsyc.agent.action.tree_chopping.run_tree_chopping_loop", side_effect=loop),
        ):
            TreeChoppingAction.run.__wrapped__(TreeChoppingAction(), ctx, argv)
        return logs, captured

    def test_only_the_forward_walk_warns(self) -> None:
        for line_walk, warned in (("side", False), ("forward", True)):
            with self.subTest(line_walk=line_walk):
                logs, captured = self._run(line_walk)
                self.assertEqual(captured["line_walk"], line_walk)
                self.assertIs(any("日照设置无效" in m for m in logs), warned)


class LongStraightLegTests(unittest.TestCase):
    """A single straight leg longer than 60 cells keeps going while chopping trees, while true empty-road and stuck
    safety stops (`NO_TILE_STOP_PX` and `max_steps_without_tree`) remain active."""

    def _route(
        self,
        tile_us: list[float],
        *,
        end_u: float | None,
        tree_side: str = "left",
        blocked: bool = False,
        max_steps_without_tree: int = side.tc.DEFAULT_MAX_STEPS_WITHOUT_TREE,
    ) -> tuple[side._SideRoute, list[float], list[str]]:
        route = object.__new__(side._SideRoute)
        logs: list[str] = []
        pos = [0.0]
        chopped_us: list[float] = []
        frame = np.zeros((1, 1, 3), dtype=np.uint8)
        tile_scale = sv.pitch_at(383.0) / sv.PITCH_ROAD
        opt = side.SideRouteOptions(tree_side=tree_side, max_steps_without_tree=max_steps_without_tree)

        route.runtime = SimpleNamespace(stopped=False, log=lambda text, detail=False: logs.append(text))  # type: ignore[assignment]
        route.opt = opt
        route.ahead = opt.ahead
        route.track = sv.LegTrack(opt.ahead)
        route.sight = None
        route.mover = SimpleNamespace(settle=lambda s=0.0: None, lat_speed=300.0)  # type: ignore[assignment]
        route.trees = route.eaten = route.steps = route.chop_step = route.corners = 0
        route.prev = None
        route.prev_tiles = None
        route.vo_bad = route.vo_good = route.vo_tile = 0
        route.vo_good_px = 0.0
        route.walk_dir = 0
        route.walk_turn_s = 0.0
        route.walk_from = None
        route.no_tile_px = 0.0
        route.walk_mark = (route.track, 0.0)
        route.last_skew = None
        route.last_rail = 0.0
        route.yaw_flips = route.stuck = route.end_waits = route.align_tries = route.corner_tries = 0
        route.turn_d = 0.0
        route.end_wait_kept = False
        route.pending_turn = None
        route.turn_bad = route.no_road = 0

        def make_sight() -> sv.SideSight:
            visible = [
                sv.OX + (u - pos[0]) * tile_scale
                for u in tile_us
                if (60.0 <= sv.OX + (u - pos[0]) * tile_scale <= 520.0)
                or (760.0 <= sv.OX + (u - pos[0]) * tile_scale <= 1220.0)
            ]
            right: tuple[str, float | None, str | None, float | None] = ("edge", 1276.0, None, None)
            left: tuple[str, float | None, str | None, float | None] = ("edge", 4.0, None, None)
            if end_u is not None:
                ex = sv.OX + (end_u - pos[0])
                if route.ahead > 0:
                    if ex < float(sv.CHAR_BOX[2]):
                        right = ("none", None, None, None)
                    elif ex < 1240.0:
                        right = ("stop", ex, None, None)
                else:
                    if ex > float(sv.CHAR_BOX[0]):
                        left = ("none", None, None, None)
                    elif ex > 40.0:
                        left = ("stop", ex, None, None)
            return _sight(visible, right=right, left=left)

        def walk(px: float) -> None:
            tr = route.track
            if px * route.ahead > 0:
                pend = [tr.fwd(r.u) for r in tr.tiles if r.n < 2 and not r.chopped and tr.fwd(r.u) > side.UNSURE_LOOK_PX + 40]
                if pend:
                    px = route.ahead * min(abs(px), min(pend) - side.UNSURE_LOOK_PX)
            if not blocked:
                pos[0] += px
                tr.moved(px)

        def chop(tile: sv.TileRec, d: float) -> str:
            tile.chopped = True
            route.trees += 1
            route.chop_step = route.steps
            chopped_us.append(tile.u)
            return "砍树"

        def look(cur_frame=None) -> tuple[np.ndarray, sv.SideSight]:
            sight = make_sight()
            route.sight = sight
            return frame if cur_frame is None else cur_frame, sight

        route.startup = lambda: None  # type: ignore[method-assign]
        route.capture = lambda: frame  # type: ignore[method-assign]
        route.guards = lambda shot: shot  # type: ignore[method-assign]
        route.look = look  # type: ignore[method-assign]
        route.walk = walk  # type: ignore[method-assign]
        route.chop = chop  # type: ignore[method-assign]
        return route, chopped_us, logs

    def test_long_straight_leg_past_60_cells_chops_all_trees_to_route_end(self) -> None:
        for tree_side, sign in (("left", 1.0), ("right", -1.0)):
            with self.subTest(tree_side=tree_side):
                tile_us = [sign * float(u) for u in range(300, 9300, 300)]  # 30 trees across a 95-cell straight leg.
                route, chopped_us, logs = self._route(tile_us, end_u=sign * 9500.0, tree_side=tree_side)
                with (
                    patch.object(side.tc, "_reset_trace_sequence"),
                    patch.object(side.tc, "_save_trace_step"),
                ):
                    result = route.run()
                self.assertTrue(result.succeeded, logs[-8:])
                self.assertEqual(result.stop_reason, "route_end")
                self.assertEqual(result.trees_chopped, len(tile_us))
                self.assertEqual(len(chopped_us), len(tile_us))
                self.assertGreater(route.track.walked, 9000.0)

    def test_empty_straight_road_still_stops_via_no_tile_limit(self) -> None:
        route, _, logs = self._route([], end_u=None)
        with (
            patch.object(side.tc, "_reset_trace_sequence"),
            patch.object(side.tc, "_save_trace_step"),
        ):
            result = route.run()
        self.assertTrue(result.succeeded, logs[-8:])
        self.assertEqual(result.stop_reason, "no_more_trees")
        self.assertEqual(result.trees_chopped, 0)
        self.assertGreater(route.no_tile_px, side.NO_TILE_STOP_PX)
        self.assertLess(route.track.walked, 4000.0)

    def test_blocked_on_straight_road_still_stops_via_step_budget(self) -> None:
        route, _, logs = self._route([], end_u=None, blocked=True, max_steps_without_tree=25)
        with (
            patch.object(side.tc, "_reset_trace_sequence"),
            patch.object(side.tc, "_save_trace_step"),
        ):
            result = route.run()
        self.assertFalse(result.succeeded, logs[-8:])
        self.assertEqual(result.stop_reason, "steps_without_tree")
        self.assertEqual(result.grid_steps, 25)
        self.assertEqual(route.no_tile_px, 0.0)

    def test_tiles_seen_while_blocked_still_stops_via_step_budget(self) -> None:
        route, _, logs = self._route([300.0, 600.0], end_u=None, blocked=True, max_steps_without_tree=25)
        with (
            patch.object(side.tc, "_reset_trace_sequence"),
            patch.object(side.tc, "_save_trace_step"),
        ):
            result = route.run()
        self.assertFalse(result.succeeded, logs[-8:])
        self.assertEqual(result.stop_reason, "steps_without_tree")
        self.assertEqual(result.grid_steps, 25)
        self.assertEqual(route.trees, 0)
        self.assertEqual(route.no_tile_px, 0.0)


class ReconnectStateResetTests(unittest.TestCase):
    """Network recovery replaces `track` and must clear turn-verification state so stale turns never roll back."""

    def test_network_recovered_clears_pending_turn_and_never_rolls_back_camera_or_track(self) -> None:
        route = object.__new__(side._SideRoute)
        logs: list[str] = []
        quarter_turns: list[int] = []
        aligned: list[int] = []
        frame = np.zeros((1, 1, 3), dtype=np.uint8)

        old_track = sv.LegTrack(+1)
        old_track.s = 300.0
        old_track.walked = 300.0
        corner = sv.EndRec(300.0, "up", seen=2)

        route.runtime = SimpleNamespace(stopped=False, log=lambda text, detail=False: logs.append(text))  # type: ignore[assignment]
        route.adapter = SimpleNamespace()  # type: ignore[assignment]
        route.vision = SimpleNamespace(tool_tab_ready=False)  # type: ignore[assignment]
        route.opt = side.SideRouteOptions(tree_side="left")
        route.ahead = +1
        route.net_guard = SimpleNamespace(  # type: ignore[assignment]
            check_and_recover=lambda *a, **k: side.NetworkRecovered(frame=frame, retries_in_window=1)
        )
        route.mover = SimpleNamespace(  # type: ignore[assignment]
            quarter_turn=quarter_turns.append,
            settle=lambda s=0.0: None,
            lat_speed=300.0,
            facing="right",
        )
        route.align_yaw = lambda max_iters=5: aligned.append(max_iters) or None  # type: ignore[method-assign]
        route.walk = lambda px: None  # type: ignore[method-assign]
        route.break_vo = lambda: None  # type: ignore[method-assign]
        route.log = lambda text, show=False: logs.append(text)  # type: ignore[method-assign]

        route.track = sv.LegTrack(+1)
        route.walk_mark = (old_track, old_track.walked)
        route.pending_turn = (old_track, corner, -1)
        route.turn_bad = side.TURN_VERIFY_FRAMES - 1
        route.turn_d = 10.0
        route.corners = 1
        route.trees = 0
        route.no_road = side.LOST_STOP - 1
        route.last_skew = 3.5
        route.yaw_flips = 2
        route.last_rail = 30.0
        route.stuck = 2
        route.align_tries = 3
        route.corner_tries = 2
        route.end_waits = 2
        route.end_wait_kept = False

        with patch.object(side.lr, "pitch_to_top_down") as pitch_mock:
            refreshed = route.guards(frame)

        self.assertIsNone(refreshed)
        pitch_mock.assert_called_once()
        self.assertEqual(aligned, [6])
        self.assertIsNone(route.pending_turn)
        self.assertEqual(route.turn_bad, 0)
        self.assertEqual(route.turn_d, 0.0)
        self.assertIsNot(route.track, old_track)
        self.assertEqual(route.walk_mark, (route.track, 0.0))
        self.assertEqual(route.no_road, 0)
        self.assertIsNone(route.last_skew)
        self.assertEqual(route.yaw_flips, 0)
        self.assertEqual(route.last_rail, 0.0)
        self.assertEqual(route.stuck, 0)
        self.assertEqual(route.align_tries, 0)
        self.assertEqual(route.corner_tries, 0)
        self.assertEqual(route.end_waits, 0)

        recovered_track = route.track
        # Even if the road is absent or short on the very next frame after reconnect, no stale turn rollback occurs.
        route.sight = sv.SideSight(None, [], 10.0)
        decision_missing = route.decide()
        self.assertIn("没认出路", decision_missing)
        self.assertEqual(quarter_turns, [])
        self.assertEqual(route.corners, 1)
        self.assertIs(route.track, recovered_track)

        route.sight = _sight(right=("stop", sv.OX + 40.0, None, None))
        decision_short = route.decide()
        self.assertNotIn("转回来", decision_short)
        self.assertEqual(quarter_turns, [])
        self.assertEqual(route.corners, 1)
        self.assertIs(route.track, recovered_track)

    def test_network_recovered_breaks_vo_before_align_yaw_so_new_track_has_no_bogus_shift(self) -> None:
        pre_frame = _side_frame("day")
        post_frame = np.roll(pre_frame, -40, axis=1)  # Shifted ground relative to pre-disconnect frame.
        route = object.__new__(side._SideRoute)
        route.runtime = SimpleNamespace(  # type: ignore[assignment]
            stopped=False,
            log=lambda text, detail=False: None,
            capture=lambda: post_frame,
        )
        route.adapter = SimpleNamespace()  # type: ignore[assignment]
        route.vision = SimpleNamespace(tool_tab_ready=False)  # type: ignore[assignment]
        route.opt = side.SideRouteOptions(tree_side="left")
        route.ahead = +1
        route.net_guard = SimpleNamespace(  # type: ignore[assignment]
            check_and_recover=lambda *a, **k: side.NetworkRecovered(frame=post_frame, retries_in_window=1)
        )
        route.mover = SimpleNamespace(  # type: ignore[assignment]
            drag_yaw_deg=lambda deg, *, damped: None,
            settle=lambda s=0.0: None,
            lat_speed=300.0,
        )
        route.track = sv.LegTrack(+1)
        route.sight = None
        route.prev = pre_frame
        route.prev_tiles = [(840.0, 383.0)]
        route.walk_from = (0.0, None)
        route.walk_dir = +1
        route.vo_bad = route.vo_good = route.vo_tile = 0
        route.vo_good_px = 0.0
        route.walk_mark = (route.track, 0.0)
        route.pending_turn = None
        route.turn_bad = 0
        route.turn_d = 0.0
        route.no_road = 0
        route.last_skew = None
        route.yaw_flips = 0
        route.last_rail = 0.0
        route.stuck = route.align_tries = route.corner_tries = route.end_waits = 0

        with patch.object(side.lr, "pitch_to_top_down"):
            refreshed = route.guards(pre_frame)

        self.assertIsNone(refreshed)
        self.assertIsNone(route.prev)
        self.assertIsNone(route.prev_tiles)
        self.assertEqual(route.vo_good, 0)
        self.assertEqual(route.track.s, 0.0)
        self.assertEqual(route.track.walked, 0.0)


def _angular_error_deg(actual: float, expected: float) -> float:
    return ((float(actual) - float(expected) + 180.0) % 360.0) - 180.0


@contextlib.contextmanager
def _side_sim_with_ppd(world: _VirtualTileWorld, ppd: float):
    """Side-walk simulator with configurable camera mouse sensitivity (`px_per_deg`) and no template disk I/O."""

    def _rot_cam(_ctrl, dx: int, dy: int) -> bool:
        del dy
        if dx != 0:
            world.camera_yaw_deg += float(dx) / float(ppd)
        return True

    def _capture(*_args, **_kwargs):
        return _VirtualTileWorld.capture(world)

    def _hold_watch(adapter, key, seconds, poll):
        left = float(seconds)
        with adapter.pressed(key):
            while left > 1e-9:
                d = min(side.WATCH_INTERVAL_S, left)
                adapter.wait(d, restore=False)
                left -= d
                if left > side.WATCH_MIN_LEFT_S:
                    poll()
        return float(seconds), False

    with (
        patch("obsyc.agent.navigation.controller.relative_camera", side_effect=_rot_cam),
        patch.object(world, "capture", side_effect=_capture),
        patch.object(side, "_hold_watch", side_effect=_hold_watch),
        patch.object(side, "ensure_axe_equipped", return_value=True),
    ):
        yield


class SideYawSensitivityTests(unittest.TestCase):
    """Side-walk corner turns and yaw alignment adapt to low and high mouse sensitivities via `YawSensitivity`."""

    def test_mover_quarter_turn_converges_across_low_and_high_sensitivities(self) -> None:
        cells = {**{(0, y): "path" for y in range(0, -7, -1)}, **{(x, -6): "path" for x in range(1, 8)}}
        spurs = {(-1, -2): (-2, -2), (-1, -4): (-2, -4), (3, -7): (3, -8), (5, -7): (5, -8)}
        cells.update({sp: "chop" for sp in spurs})

        for label, ppd in (("0.5x_low", 34.4), ("1.0x_default", 17.2), ("1.8x_high", 9.55), ("2.5x_high", 6.88)):
            for k in (-1, +1):
                with self.subTest(sens=label, ppd=ppd, k=k):
                    world = _line_world(cells, spurs, start_xy=(0.0, -6.0), camera_yaw_deg=-90.0)
                    mover = side._Mover(world, world, +1)  # type: ignore[arg-type]
                    with _side_sim_with_ppd(world, ppd):
                        mover.quarter_turn(k)
                    target = -90.0 + k * 90.0
                    self.assertLessEqual(
                        abs(_angular_error_deg(world.camera_yaw_deg, target)),
                        side.lr.YAW_ALIGN_TOL_DEG,
                        f"{label} k={k}: yaw={world.camera_yaw_deg:.2f} vs {target:.1f}",
                    )
                    self.assertIsNotNone(mover.yaw_cal.px_per_deg)
                    self.assertAlmostEqual(
                        mover.yaw_cal.px_per_deg or 0.0,
                        ppd,
                        delta=max(1.2, ppd * 0.15),
                    )

    def test_align_yaw_learns_sensitivity_and_converges_without_overshoot(self) -> None:
        cells = {(x, 0): "path" for x in range(-8, 9)}
        spurs = {(x, -1): (x, -2) for x in (-4, -2, 2, 4)}
        cells.update({sp: "chop" for sp in spurs})
        fake_vision = SimpleNamespace(tool_tab_ready=False, axe_action_ready=False)

        for label, ppd in (("0.5x_low", 34.4), ("1.8x_high", 9.55), ("2.5x_high", 6.88)):
            with self.subTest(sens=label, ppd=ppd):
                world = _line_world(cells, spurs, start_xy=(0.0, 0.0), camera_yaw_deg=10.0)
                route = side._SideRoute(
                    world,  # type: ignore[arg-type]
                    world,  # type: ignore[arg-type]
                    fake_vision,  # type: ignore[arg-type]
                    side.SideRouteOptions(tree_side="left"),
                )
                with _side_sim_with_ppd(world, ppd):
                    sight = route.align_yaw(6)
                self.assertIsNotNone(sight)
                self.assertLessEqual(abs(_angular_error_deg(world.camera_yaw_deg, 0.0)), side.YAW_ALIGN_DEG + 0.5)
                self.assertIsNotNone(route.mover.yaw_cal.px_per_deg)
                self.assertAlmostEqual(
                    route.mover.yaw_cal.px_per_deg or 0.0,
                    ppd,
                    delta=max(1.5, ppd * 0.18),
                )

    def test_side_route_right_angle_corner_chops_all_trees_at_low_and_high_sensitivity(self) -> None:
        cells = {**{(0, y): "path" for y in range(0, -7, -1)}, **{(x, -6): "path" for x in range(1, 8)}}
        spurs = {(-1, -2): (-2, -2), (-1, -4): (-2, -4), (3, -7): (3, -8), (5, -7): (5, -8), (7, -7): (7, -8)}
        cells.update({sp: "chop" for sp in spurs})
        fake_vision = SimpleNamespace(tool_tab_ready=False, axe_action_ready=False)

        for label, ppd, start_yaw in (
            ("0.5x_low", 34.4, 0.0),
            ("1.8x_high", 9.55, 0.0),
            ("2.5x_high_skewed_start", 6.88, 22.0),
        ):
            with self.subTest(sens=label, ppd=ppd, start_yaw=start_yaw):
                world = _line_world(cells, spurs, start_xy=(0.0, 0.0), camera_yaw_deg=start_yaw)
                records = _install_swing_recorder(world)
                with _side_sim_with_ppd(world, ppd):
                    res = side.run_side_route(
                        world,  # type: ignore[arg-type]
                        world,  # type: ignore[arg-type]
                        fake_vision,  # type: ignore[arg-type]
                        tree_side="left",
                        chop_hits=3,
                        max_steps_without_tree=200,
                    )
                self.assertTrue(res.succeeded, (label, world.logs[-8:]))
                self.assertEqual(res.stop_reason, "route_end")
                self.assertEqual(res.trees_chopped, 5)
                _assert_each_spot_chopped_once_facing_up(self, records, spurs)
                self.assertTrue(any("第 1 个拐角" in m for m in world.logs), world.logs[-8:])

    def test_side_grid_skew_ignores_global_line_light_pollution(self) -> None:
        cells = {**{(0, y): "path" for y in range(0, -7, -1)}, **{(x, -6): "path" for x in range(1, 8)}}
        spurs = {(-1, -2): (-2, -2), (-1, -4): (-2, -4)}
        cells.update({sp: "chop" for sp in spurs})
        prev_light = side.tl._light
        polluted_lights = (
            side.tl.LineLight(),
            side.tl.LineLight(sun=0.0, dusk=True),
            side.tl.LineLight(soil_brown_v_max=202, sun=1.0, dusk=False),
        )
        try:
            for lighting in ("day", "night"):
                world = _line_world(cells, spurs, start_xy=(0.0, -4.0), camera_yaw_deg=22.0, lighting=lighting)
                frame = world.capture()
                readings: list[float | None] = []
                for polluted in polluted_lights:
                    side.tl.set_line_light(polluted)
                    got = side._side_grid_skew(frame)
                    self.assertEqual(side.tl._light, polluted)
                    readings.append(got)
                self.assertIsNotNone(readings[0])
                assert readings[0] is not None
                self.assertAlmostEqual(readings[0], -22.0, delta=1.5)
                self.assertTrue(all(r == readings[0] for r in readings), (lighting, readings))

            # Dim dusk pale-blue line (H=116, S=71, V=138 < LINE_V_MIN=160) returns None under daytime
            # global `_light`, yet `_side_grid_skew` still recovers the rotated grid angle via its explicit
            # clock-free `LineLight(dusk=True)` fallback without reading or mutating global `tl._light`.
            cv2 = side.sv.cv2

            def _hsv_bgr(h: int, s: int, v: int) -> tuple[int, int, int]:
                bgr = cv2.cvtColor(np.uint8([[[h, s, v]]]), cv2.COLOR_HSV2BGR)[0, 0]
                return (int(bgr[0]), int(bgr[1]), int(bgr[2]))

            dusk_base = np.full((720, 1280, 3), _hsv_bgr(59, 146, 42), np.uint8)
            cv2.rectangle(dusk_base, (sv.OX - 30, 60), (sv.OX + 30, 700), _hsv_bgr(5, 130, 45), -1)
            cv2.rectangle(dusk_base, (sv.OX - 5, 60), (sv.OX + 5, 700), _hsv_bgr(116, 71, 138), -1)
            rot = cv2.getRotationMatrix2D((float(sv.OX), float(sv.OY)), 22.0, 1.0)
            dusk_frame = cv2.warpAffine(
                dusk_base,
                rot,
                (1280, 720),
                flags=cv2.INTER_NEAREST,
                borderValue=_hsv_bgr(59, 146, 42),
            )

            daytime_light = side.tl.line_light(15.0)
            side.tl.set_line_light(daytime_light)
            self.assertIsNone(side.tl.estimate_route_yaw_deg(dusk_frame))
            skew = side._side_grid_skew(dusk_frame)
            self.assertIsNotNone(skew)
            assert skew is not None
            self.assertAlmostEqual(
                skew,
                side.tl.estimate_route_yaw_deg(dusk_frame, light=side.tl.LineLight(dusk=True)) or 0.0,
                places=4,
            )
            self.assertEqual(side.tl._light, daytime_light)
        finally:
            side.tl.set_line_light(prev_light)

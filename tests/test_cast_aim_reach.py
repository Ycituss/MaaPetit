from __future__ import annotations

import json
import math
import os
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from obsyc.agent.cast_aim_defaults import default_gain, default_local_points, default_reach_spec
from obsyc.agent.cast_aim_reach import (
    CastAimPathPlanner,
    CastAimReachMap,
    CastAimReachStore,
    default_reach,
    fit_reach_ellipse,
    reach_from_calibration,
)


def _ellipse_points(
    center: tuple[float, float],
    radius_x: float,
    radius_y: float,
    angle: float,
    count: int = 8,
) -> list[tuple[float, float]]:
    points: list[tuple[float, float]] = []
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    for index in range(count):
        t = 2.0 * math.pi * index / count
        u = radius_x * math.cos(t)
        v = radius_y * math.sin(t)
        points.append(
            (
                center[0] + u * cos_a - v * sin_a,
                center[1] + u * sin_a + v * cos_a,
            )
        )
    return points


class CastAimEllipseTests(unittest.TestCase):
    def _measured_reach(self) -> CastAimReachMap:
        names = ("up", "up_right", "right", "down_right", "down", "down_left", "left", "up_left")
        points = _ellipse_points((640.0, 360.0), 260.0, 160.0, 0.0)
        reach = reach_from_calibration(
            "pond",
            (1280, 720),
            (640.0, 300.0),
            [(name, x, y) for name, (x, y) in zip(names, points)],
            player_center=(640.0, 420.0),
        )
        assert reach is not None
        return reach

    def test_fit_recovers_rotated_ellipse_from_boundary_points(self) -> None:
        points = _ellipse_points((600.0, 350.0), 240.0, 140.0, 0.35)
        ellipse = fit_reach_ellipse(points)
        assert ellipse is not None
        self.assertAlmostEqual(ellipse.center[0], 600.0, places=3)
        self.assertAlmostEqual(ellipse.center[1], 350.0, places=3)
        self.assertAlmostEqual(ellipse.radius_x, 240.0, places=3)
        self.assertAlmostEqual(ellipse.radius_y, 140.0, places=3)
        self.assertAlmostEqual(ellipse.angle, 0.35, places=4)
        for x, y in points:
            self.assertAlmostEqual(ellipse.normalized_radius(x, y), 1.0, places=6)

    def test_fitted_ellipse_is_the_outer_reach_model(self) -> None:
        reach = self._measured_reach()
        self.assertEqual(reach.outer_model, "ellipse")
        assert reach.ellipse is not None
        self.assertEqual(reach.ellipse.center, (640.0, 360.0))
        # A point between two measured rays is outside the convex-fan hull but
        # inside the fitted ellipse: the ellipse is the model, not a hull clip.
        u = 260.0 * 0.98 * math.cos(math.pi / 8.0)
        v = 160.0 * 0.98 * math.sin(math.pi / 8.0)
        self.assertFalse(reach._inside_polygon(640.0 + u, 360.0 + v))
        self.assertTrue(reach.is_reachable(640.0 + u, 360.0 + v))
        # Just outside the ellipse on the x-axis is rejected.
        self.assertTrue(reach.is_reachable(900.0, 360.0))
        self.assertFalse(reach.is_reachable(904.0, 360.0))

    def test_ellipse_model_keeps_the_inner_hole_unreachable(self) -> None:
        reach = self._measured_reach()
        self.assertTrue(reach.is_reachable(*reach.anchor))
        self.assertFalse(reach.is_reachable(640.0, 380.0))
        self.assertFalse(reach.is_reachable(640.0, 360.0))
        between_rays_x = 640.0 + 260.0 * 0.98 * math.cos(math.pi / 8.0)
        between_rays_y = 360.0 + 160.0 * 0.98 * math.sin(math.pi / 8.0)
        self.assertTrue(reach.is_reachable(between_rays_x, between_rays_y))

    def test_degenerate_conic_falls_back_to_the_fan(self) -> None:
        parabola = [
            (300.0, 400.0),
            (400.0, 300.0),
            (500.0, 250.0),
            (600.0, 300.0),
            (700.0, 400.0),
        ]
        self.assertIsNone(fit_reach_ellipse(parabola))
        reach = reach_from_calibration(
            "pond",
            (1280, 720),
            (500.0, 350.0),
            [(f"probe_{index}", x, y) for index, (x, y) in enumerate(parabola)],
            player_center=(500.0, 450.0),
        )
        assert reach is not None
        self.assertEqual(reach.outer_model, "fan")
        self.assertIsNone(reach.ellipse)
        self.assertTrue(reach.is_reachable(500.0, 290.0))
        self.assertFalse(reach.is_reachable(500.0, 370.0))

    def test_fewer_than_five_points_fall_back_to_the_fan(self) -> None:
        square = [
            ("a", 400.0, 200.0),
            ("b", 880.0, 200.0),
            ("c", 880.0, 500.0),
            ("d", 400.0, 500.0),
        ]
        reach = reach_from_calibration(
            "pond",
            (1280, 720),
            (640.0, 350.0),
            square,
            player_center=(640.0, 420.0),
        )
        assert reach is not None
        self.assertEqual(reach.outer_model, "fan")
        self.assertTrue(reach.is_reachable(640.0, 260.0))
        # The centre hole still applies in fallback mode.
        self.assertFalse(reach.is_reachable(640.0, 400.0))

    def test_downward_calibration_round_trips_and_derives_ellipse(self) -> None:
        reach = self._measured_reach()
        assert reach.ellipse is not None
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "reach-pond-1280x720.json"
            store = CastAimReachStore("pond", (1280, 720), path=path)
            self.assertTrue(store.save(reach))
            loaded = CastAimReachStore("pond", (1280, 720), path=path).load()
            assert loaded is not None
            self.assertEqual(loaded.endpoints, reach.endpoints)
            self.assertEqual(loaded.anchor, reach.anchor)
            self.assertEqual(loaded.source, reach.source)
            self.assertEqual(loaded.outer_model, "ellipse")
            self.assertEqual(loaded.ellipse, reach.ellipse)

    def test_old_five_endpoint_cache_still_loads(self) -> None:
        raw = {
            "version": 1,
            "kind": "reticle_reach_v1",
            "mode": "pond",
            "content_size": [1280, 720],
            "player_center": [640.0, 420.0],
            "anchor": [443.0, 475.0],
            "endpoints": [
                ["up", 530.0, 225.0],
                ["up_right", 531.0, 225.0],
                ["right", 690.0, 602.0],
                ["left", 325.0, 484.0],
                ["up_left", 419.0, 278.0],
            ],
            "source": "measured",
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "reach-pond-1280x720.json"
            path.write_text(json.dumps(raw), encoding="utf-8")
            loaded = CastAimReachStore("pond", (1280, 720), path=path).load()
        assert loaded is not None
        self.assertEqual(len(loaded.endpoints), 5)
        self.assertEqual(loaded.outer_model, "ellipse")


class CastAimReachPlannerTests(unittest.TestCase):
    def test_default_pond_fan_keeps_the_center_hole_unreachable(self) -> None:
        reach = default_reach("pond", (1280, 720))
        assert reach is not None
        self.assertTrue(reach.valid)
        self.assertTrue(reach.is_reachable(*reach.anchor))
        self.assertTrue(reach.is_reachable(821.0, 251.0))
        self.assertTrue(reach.is_reachable(996.0, 396.0))
        self.assertTrue(reach.is_reachable(772.0, 708.0))
        self.assertFalse(reach.is_reachable(640.0, 417.0))
        self.assertFalse(reach.is_reachable(640.0, 450.0))

    def test_route_goes_around_the_inner_hole_instead_of_crossing_it(self) -> None:
        reach = default_reach("pond", (1280, 720))
        assert reach is not None
        planner = CastAimPathPlanner(reach)
        current = (821.0, 251.0)
        goal = (772.0, 708.0)
        route, detoured = planner.route(current, goal)
        self.assertTrue(detoured)
        self.assertTrue(reach.is_reachable(*route, inner_margin=0.0))
        self.assertNotEqual(route, goal)
        # Every leg of the planned route must stay reachable; following the
        # waypoints reaches the goal without crossing the hole.
        for _ in range(8):
            route, detoured = planner.route(current, goal)
            self.assertTrue(planner._segment_safe(current, route))
            current = route
            if not detoured:
                break
        else:
            self.fail("planner did not converge on the goal")
        self.assertEqual(current, goal)

    def test_direct_route_inside_one_side_has_no_detour(self) -> None:
        reach = default_reach("pond", (1280, 720))
        assert reach is not None
        planner = CastAimPathPlanner(reach)
        start, goal = (900.0, 430.0), (930.0, 430.0)
        self.assertTrue(reach.is_reachable(*start))
        self.assertTrue(reach.is_reachable(*goal))
        route, detoured = planner.route(start, goal)
        self.assertFalse(detoured)
        self.assertEqual(route, goal)

    def test_reach_store_round_trips_measurement(self) -> None:
        reach = default_reach("coastal", (1280, 720))
        assert reach is not None
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "reach-coastal-1280x720.json"
            store = CastAimReachStore("coastal", (1280, 720), path=path)
            self.assertTrue(store.save(reach))
            loaded = CastAimReachStore("coastal", (1280, 720), path=path).load()
            assert loaded is not None
            self.assertEqual(loaded.anchor, reach.anchor)
            self.assertEqual(loaded.endpoints, reach.endpoints)
            self.assertEqual(loaded.source, reach.source)


class CastAimDefaultFallbackTests(unittest.TestCase):
    def test_latest_pond_measurement_is_the_shipped_default(self) -> None:
        self.assertEqual(
            default_gain("pond", (1280, 720)),
            (5.714285714285714, 7.2727272727272725),
        )
        self.assertEqual(
            default_local_points("pond", (1280, 720)),
            (
                (389.0, 481.0, 5.0, 6.153846153846154, 0.8, 4.0),
                (430.0, 379.0, 5.714285714285714, 7.636363636363637, 0.8, 4.0),
                (443.0, 473.0, 5.714285714285714, 6.666666666666667, 0.8, 4.0),
                (491.0, 356.0, 5.714285714285714, 7.2727272727272725, 0.8, 4.0),
                (492.0, 342.0, 5.714285714285714, 7.636363636363637, 0.8, 4.0),
                (560.0, 496.0, 5.166666666666666, 8.080808080808081, 0.8, 4.0),
            ),
        )
        spec = default_reach_spec("pond", (1280, 720))
        assert spec is not None
        self.assertEqual(spec.get("player_center"), (640.0, 420.0))
        self.assertEqual(spec.get("anchor"), (804.0, 537.0))
        self.assertEqual(
            spec.get("endpoints"),
            (
                ("up", 821.0, 251.0),
                ("up_right", 922.0, 424.0),
                ("right", 996.0, 396.0),
                ("down_right", 912.0, 616.0),
                ("down", 772.0, 708.0),
                ("down_left", 721.0, 622.0),
                ("left", 565.0, 508.0),
                ("up_left", 725.0, 346.0),
            ),
        )
        reach = default_reach("pond", (1280, 720))
        assert reach is not None
        self.assertEqual(reach.anchor, (804.0, 537.0))
        self.assertEqual(len(reach.endpoints), 8)
        self.assertEqual(reach.endpoints[2], ("right", 996.0, 396.0))

    def test_successful_auto_calibration_is_written_to_normal_log(self) -> None:
        from obsyc.agent.action import cast_aim_mapping as mapping
        from obsyc.agent.coastal_vision import CoastalAdaptiveTracker

        messages: list[str] = []

        def log(message: str, *_args, **kwargs) -> None:
            if not kwargs.get("detail", False):
                messages.append(message)

        runtime = SimpleNamespace(
            stopped=False,
            frame_viewport=SimpleNamespace(content_size=(1280, 720)),
            log=log,
        )
        tracker = CoastalAdaptiveTracker()
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"OBSYC_DATA_DIR": tmp}):
            with patch.object(
                mapping,
                "run_cast_aim_calibration",
                return_value=SimpleNamespace(succeeded=True, result=None),
            ):
                self.assertTrue(
                    mapping.ensure_cast_aim_ready(
                        runtime, None, None, None, mode="pond", tracker=tracker
                    )
                )
        self.assertTrue(
            any("自动抛竿标定成功" in message for message in messages),
            messages,
        )

    def test_ensure_uses_builtin_default_when_measurement_fails(self) -> None:
        from obsyc.agent.action import cast_aim_mapping as mapping
        from obsyc.agent.coastal_vision import CoastalAdaptiveTracker

        runtime = SimpleNamespace(
            stopped=False,
            frame_viewport=SimpleNamespace(content_size=(1280, 720)),
            log=lambda *_a, **_kw: None,
        )
        tracker = CoastalAdaptiveTracker()
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"OBSYC_DATA_DIR": tmp}):
            with patch.object(
                mapping, "run_cast_aim_calibration", return_value=SimpleNamespace(succeeded=False, result=None)
            ):
                self.assertTrue(
                    mapping.ensure_cast_aim_ready(
                        runtime, None, None, None, mode="pond", tracker=tracker
                    )
                )
            self.assertEqual(
                default_gain("pond", (1280, 720)),
                (5.714285714285714, 7.2727272727272725),
            )
            self.assertIsNotNone(tracker.reticle_gain)
            # A failed measurement is a memory-only fallback, never an observed
            # calibration that a later launch could mistake for real data.
            root = os.path.join(tmp, "config", "cast_aim_v2")
            self.assertFalse(os.path.exists(root))

    def test_coastal_default_is_memory_only_after_failed_measurement(self) -> None:
        from obsyc.agent.action import cast_aim_mapping as mapping
        from obsyc.agent.coastal_vision import CoastalAdaptiveTracker

        runtime = SimpleNamespace(
            stopped=False,
            frame_viewport=SimpleNamespace(content_size=(1280, 720)),
            log=lambda *_a, **_kw: None,
        )
        tracker = CoastalAdaptiveTracker()
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"OBSYC_DATA_DIR": tmp}):
            with patch.object(
                mapping, "run_cast_aim_calibration", return_value=SimpleNamespace(succeeded=False, result=None)
            ):
                self.assertTrue(
                    mapping.ensure_cast_aim_ready(
                        runtime, None, None, None, mode="coastal", tracker=tracker
                    )
                )
            self.assertIsNotNone(tracker.reticle_gain)
            root = os.path.join(tmp, "config", "cast_aim_v2")
            self.assertFalse(os.path.exists(root))

    def test_disabled_auto_calibration_does_not_hide_later_enabled_measurement(self) -> None:
        from obsyc.agent.action import cast_aim_mapping as mapping
        from obsyc.agent.coastal_vision import CoastalAdaptiveTracker

        runtime = SimpleNamespace(
            stopped=False,
            frame_viewport=SimpleNamespace(content_size=(1280, 720)),
            log=lambda *_a, **_kw: None,
        )
        tracker = CoastalAdaptiveTracker()
        failed = SimpleNamespace(succeeded=False, result=None)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"OBSYC_DATA_DIR": tmp}):
            with patch.object(mapping, "run_cast_aim_calibration", return_value=failed) as run:
                self.assertTrue(
                    mapping.ensure_cast_aim_ready(
                        runtime, None, None, None, mode="pond", tracker=tracker, auto_calibrate=False
                    )
                )
                run.assert_not_called()
                self.assertIsNotNone(tracker.reticle_gain)
                root = os.path.join(tmp, "config", "cast_aim_v2")
                self.assertFalse(os.path.exists(root))

                # Switching the option back On must actually try to measure;
                # the earlier built-in value is not an observed cache.
                self.assertTrue(
                    mapping.ensure_cast_aim_ready(
                        runtime, None, None, None, mode="pond", tracker=tracker, auto_calibrate=True
                    )
                )
                run.assert_called_once()
                self.assertFalse(os.path.exists(root))


if __name__ == "__main__":
    unittest.main()

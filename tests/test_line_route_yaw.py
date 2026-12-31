from __future__ import annotations

import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from obsyc.agent.action.tree_chopping import run_tree_chopping_loop
from obsyc.agent.action.tree_chopping_line_route import run_line_route
from obsyc.agent.navigation.line_route import (
    YAW_ALIGN_TOL_DEG,
    YAW_PX_PER_DEG,
    LineRouteNavigator,
    YawSensitivity,
    _looks_like_corner_180_overshoot,
    _unwrap_yaw_step_deg,
    align_camera_to_line,
    turn_quarter,
)
from obsyc.agent.tree_chopping.line import LineBranch, LineRouteView
from obsyc.agent.tree_chopping.vision import PLAYER_TILE_CENTER_XY

from .test_tree_chopping import (
    _VirtualTileWorld,
    _assert_each_spur_chopped_once_facing_it,
    _install_swing_recorder,
)


def _grid_skew_from_yaw(yaw_deg: float) -> float:
    """Ideal 4-fold grid skew `(-45, 45]` deg matching `observe_line_route` / `estimate_route_yaw_deg`."""
    return -(((float(yaw_deg) + 45.0) % 90.0) - 45.0)


def _angular_error_deg(actual: float, expected: float) -> float:
    return ((float(actual) - float(expected) + 180.0) % 360.0) - 180.0


class _SyntheticYawRig:
    """Minimal deterministic camera rig with configurable mouse sensitivity (`px_per_deg`)."""

    def __init__(
        self,
        *,
        yaw_deg: float = 0.0,
        px_per_deg: float = YAW_PX_PER_DEG,
        skew_noise_fn=None,
        missing_capture_indices: set[int] | None = None,
        stall: bool = False,
    ) -> None:
        self.yaw_deg = float(yaw_deg)
        self.px_per_deg = float(px_per_deg)
        self.skew_noise_fn = skew_noise_fn
        self.missing_capture_indices = set(missing_capture_indices or ())
        self.stall = bool(stall)
        self.stopped = False
        self.controller = self
        self.capture_count = 0
        self.camera_moves: list[tuple[int, int]] = []
        self.logs: list[str] = []

    def check(self) -> None:
        return None

    def sleep(self, _seconds: float) -> None:
        return None

    def log(self, msg: str, detail: bool = False, **kwargs) -> None:
        del detail, kwargs
        self.logs.append(msg)

    def capture(self) -> np.ndarray:
        self.capture_count += 1
        # Encode current capture index & yaw in a tiny dummy array consumed by `measure_skew`.
        return np.array([self.capture_count, self.yaw_deg], dtype=np.float64)

    def move_camera(self, _ctrl, dx: int, dy: int) -> bool:
        self.camera_moves.append((int(dx), int(dy)))
        if dx != 0 and not self.stall:
            self.yaw_deg += float(dx) / self.px_per_deg
        return True

    def measure_skew(self, frame: np.ndarray) -> float | None:
        idx = int(frame[0])
        if idx in self.missing_capture_indices:
            return None
        skew = _grid_skew_from_yaw(float(frame[1]))
        if self.skew_noise_fn is not None:
            skew += float(self.skew_noise_fn(idx, float(frame[1])))
            skew = ((skew + 45.0) % 90.0) - 45.0
        return skew


class YawMathAndCalibrationTests(unittest.TestCase):
    def test_unwrap_yaw_step_handles_wrap_boundaries_high_sensitivity_and_noise(self) -> None:
        # Normal CW and CCW turns.
        self.assertAlmostEqual(_unwrap_yaw_step_deg(0.0, -12.0, +120), +12.0, places=4)
        self.assertAlmostEqual(_unwrap_yaw_step_deg(0.0, +12.0, -120), -12.0, places=4)
        # Crossing +/-45 deg wrap boundary in both directions.
        self.assertAlmostEqual(_unwrap_yaw_step_deg(+25.0, -30.0, -300), -35.0, places=4)
        self.assertAlmostEqual(_unwrap_yaw_step_deg(-25.0, +30.0, +300), +35.0, places=4)
        # High-sensitivity single probe rotating 66 deg (< 75 deg unwrap limit).
        self.assertAlmostEqual(_unwrap_yaw_step_deg(0.0, -24.0, -80), -66.0, places=4)
        # Tiny opposite-sign measurement noise near zero must NOT wrap to +88 deg.
        self.assertAlmostEqual(_unwrap_yaw_step_deg(0.0, +1.5, +80), -1.5, places=4)
        self.assertEqual(_unwrap_yaw_step_deg(10.0, -5.0, 0), 0.0)

    def test_yaw_sensitivity_filters_noise_and_resets_on_sudden_dpi_change(self) -> None:
        cal = YawSensitivity()
        self.assertIsNone(cal.px_per_deg)
        # Reject tiny dx, tiny angle, wrong sign, and out-of-range ratios.
        self.assertIsNone(cal.record(20, 5.0))
        self.assertIsNone(cal.record(80, 2.0))
        self.assertIsNone(cal.record(80, -10.0))
        self.assertIsNone(cal.record(80, 90.0))  # 0.89 px/deg < min
        self.assertIsNone(cal.px_per_deg)

        # Normal learning around 17.2 px/deg.
        self.assertAlmostEqual(cal.record(-80, -4.65) or 0.0, 80.0 / 4.65, places=3)
        self.assertAlmostEqual(cal.record(-602, -35.0) or 0.0, 17.2, places=3)
        self.assertAlmostEqual(cal.px_per_deg or 0.0, 17.2, delta=0.1)

        # Sudden mid-run mouse DPI switch to 2x faster (8.6 px/deg) with a strong >= 10 deg step resets cache.
        self.assertAlmostEqual(cal.record(-301, -35.0) or 0.0, 8.6, places=3)
        self.assertAlmostEqual(cal.px_per_deg or 0.0, 8.6, delta=0.1)

        cal.reset()
        self.assertIsNone(cal.px_per_deg)


class ClosedLoopTurnAndAlignTests(unittest.TestCase):
    def test_turn_quarter_lands_accurately_across_low_default_and_high_sensitivities(self) -> None:
        sensitivities = [
            ("0.3x_very_low", 57.3),
            ("0.5x_low", 34.4),
            ("1.0x_default", 17.2),
            ("1.8x_issue_940", 9.55),
            ("2.0x_high", 8.6),
            ("2.5x_high", 6.88),
            ("5.0x_very_high", 3.44),
            ("10.0x_extreme", 1.72),
        ]
        for label, ppd in sensitivities:
            for k in (-1, 1, 2):
                for start_yaw in (0.0, -12.0, 16.0):
                    with self.subTest(sens=label, k=k, start_yaw=start_yaw):
                        rig = _SyntheticYawRig(yaw_deg=start_yaw, px_per_deg=ppd)
                        cal = YawSensitivity()
                        skew = turn_quarter(
                            rig,  # type: ignore[arg-type]
                            rig,  # type: ignore[arg-type]
                            k,
                            camera_move_fn=rig.move_camera,
                            yaw_calibration=cal,
                            skew_fn=rig.measure_skew,
                        )
                        target = float((2 if abs(k) >= 2 else 1) * (1 if k > 0 else -1) * 90.0)
                        self.assertIsNotNone(skew)
                        self.assertLessEqual(
                            abs(_angular_error_deg(rig.yaw_deg, target)),
                            YAW_ALIGN_TOL_DEG,
                            f"{label} k={k} start={start_yaw}: landed at {rig.yaw_deg:.2f} vs {target:.1f}",
                        )
                        self.assertIsNotNone(cal.px_per_deg)
                        self.assertAlmostEqual(cal.px_per_deg or 0.0, ppd, delta=max(0.6, ppd * 0.08))

    def test_turn_quarter_handles_mid_session_2x_dpi_jump_without_overshooting_to_180(self) -> None:
        # Cached sensitivity is 1.0x (17.2), but player bumped DPI to 2.0x (8.6) right before the corner.
        cal = YawSensitivity(initial_px_per_deg=17.2)
        rig = _SyntheticYawRig(yaw_deg=0.0, px_per_deg=8.6)
        turn_quarter(
            rig,  # type: ignore[arg-type]
            rig,  # type: ignore[arg-type]
            -1,
            camera_move_fn=rig.move_camera,
            yaw_calibration=cal,
            skew_fn=rig.measure_skew,
        )
        self.assertLessEqual(abs(_angular_error_deg(rig.yaw_deg, -90.0)), YAW_ALIGN_TOL_DEG, rig.yaw_deg)
        self.assertAlmostEqual(cal.px_per_deg or 0.0, 8.6, delta=0.5)

    def test_turn_quarter_tolerates_transient_missing_skew_and_camera_stall(self) -> None:
        # Transient None reading on capture #2 and #3 during a high-sensitivity turn still converges to -90 deg.
        rig = _SyntheticYawRig(yaw_deg=0.0, px_per_deg=8.6, missing_capture_indices={2, 3})
        turn_quarter(
            rig,  # type: ignore[arg-type]
            rig,  # type: ignore[arg-type]
            -1,
            camera_move_fn=rig.move_camera,
            skew_fn=rig.measure_skew,
        )
        self.assertLessEqual(abs(_angular_error_deg(rig.yaw_deg, -90.0)), YAW_ALIGN_TOL_DEG, rig.yaw_deg)

        # Completely stalled camera aborts promptly instead of looping endlessly.
        stalled = _SyntheticYawRig(yaw_deg=0.0, px_per_deg=9.55, stall=True)
        turn_quarter(
            stalled,  # type: ignore[arg-type]
            stalled,  # type: ignore[arg-type]
            -1,
            camera_move_fn=stalled.move_camera,
            skew_fn=stalled.measure_skew,
        )
        yaw_moves = [dx for dx, dy in stalled.camera_moves if dx != 0 and dy == 0]
        self.assertLessEqual(len(yaw_moves), 10)

    def test_align_camera_to_line_converges_without_oscillation_across_sensitivities(self) -> None:
        for ppd in (34.4, 17.2, 9.55, 8.6, 6.88, 3.44):
            for start_yaw, max_iters in ((44.0, 7), (-20.0, 3), (8.2, 3)):
                with self.subTest(ppd=ppd, start_yaw=start_yaw, max_iters=max_iters):
                    rig = _SyntheticYawRig(yaw_deg=start_yaw, px_per_deg=ppd)
                    cal = YawSensitivity()
                    skew = align_camera_to_line(
                        rig,  # type: ignore[arg-type]
                        rig,  # type: ignore[arg-type]
                        max_iters=max_iters,
                        camera_move_fn=rig.move_camera,
                        yaw_calibration=cal,
                        skew_fn=rig.measure_skew,
                    )
                    self.assertIsNotNone(skew)
                    self.assertLessEqual(abs(skew or 99.0), YAW_ALIGN_TOL_DEG)
                    self.assertLessEqual(abs(_angular_error_deg(rig.yaw_deg, 0.0)), YAW_ALIGN_TOL_DEG)


class Anti180CornerGuardTests(unittest.TestCase):
    def test_looks_like_corner_180_overshoot_truth_table(self) -> None:
        ox = float(PLAYER_TILE_CENTER_XY[0])
        # After left corner (k=-1), overshoot to 180 deg shows long road ahead, nothing behind,
        # and the corner branch flipped onto the east side (exact Issue #940 Run 3 #024 signature).
        overshot_left = LineRouteView(
            rail_x=ox, skew_deg=-1.7, ahead_px=358.0, behind_px=0.0,
            branches=(LineBranch("east", 2.0, 180),), end_ahead=False, hidden_ahead=False, line_px=5000,
        )
        self.assertTrue(_looks_like_corner_180_overshoot(overshot_left, -1))
        self.assertFalse(_looks_like_corner_180_overshoot(overshot_left, +1))

        # After right corner (k=+1), overshoot to 180 deg flips branch to west (Issue #940 Run 2 #023).
        overshot_right = LineRouteView(
            rail_x=ox, skew_deg=1.0, ahead_px=358.0, behind_px=0.0,
            branches=(LineBranch("west", -6.0, 180),), end_ahead=False, hidden_ahead=False, line_px=5000,
        )
        self.assertTrue(_looks_like_corner_180_overshoot(overshot_right, +1))
        self.assertFalse(_looks_like_corner_180_overshoot(overshot_right, -1))

        # Genuine 90 deg left turn on a 2-tile U-turn has came_from on west and no east branch.
        true_left_u = LineRouteView(
            rail_x=ox, skew_deg=0.0, ahead_px=150.0, behind_px=0.0,
            branches=(LineBranch("west", -150.0, 400), LineBranch("west", 0.0, 400)),
            end_ahead=False, hidden_ahead=False, line_px=5000,
        )
        self.assertFalse(_looks_like_corner_180_overshoot(true_left_u, -1))

        # Genuine 90 deg turn onto a T-junction (behind continues): not an overshoot.
        t_after = LineRouteView(
            rail_x=ox, skew_deg=0.0, ahead_px=300.0, behind_px=150.0,
            branches=(LineBranch("east", 0.0, 180),), end_ahead=False, hidden_ahead=False, line_px=5000,
        )
        self.assertFalse(_looks_like_corner_180_overshoot(t_after, -1))

    def test_navigator_corner_guard_recovers_if_unmeasured_open_loop_overshoots_180(self) -> None:
        # Simulate the worst-case fallback where initial skew before the corner is unreadable (s0=None),
        # causing open-loop fallback to overshoot -180 deg at 2.0x sensitivity: the structural guard
        # detects the flipped branch and recovers +90 deg back onto the true -90 deg leg.
        ox = float(PLAYER_TILE_CENTER_XY[0])
        cells: dict[tuple[int, int], str] = {}
        for y in range(0, -6, -1):
            cells[(0, y)] = "path"
        for x in range(-1, -6, -1):
            cells[(x, -5)] = "path"
        world = _VirtualTileWorld(
            cells, start_xy=(0.0, -5.0), axe_equipped=True, enable_camera_yaw=True, route_style="line"
        )
        ppd = 8.6  # 2.0x high sensitivity

        def _rot(_ctrl, dx: int, dy: int) -> bool:
            del dy
            if dx:
                world.camera_yaw_deg += float(dx) / ppd
            return True

        nav = LineRouteNavigator(camera_move_fn=_rot, clock_hour_fn=lambda: 12.0)
        from obsyc.agent.navigation.line_route import _turn_grid_skew

        call_count = [0]

        def _skew_first_none(frame: np.ndarray) -> float | None:
            call_count[0] += 1
            if call_count[0] == 1:
                return None  # Forces open-loop fallback on the initial turn_quarter call.
            return _turn_grid_skew(frame)

        with patch("obsyc.agent.navigation.line_route._turn_grid_skew", side_effect=_skew_first_none):
            probe, chain_before, light = nav.consume_step_context()
            frame = world.capture()
            state = nav.observe_frame(
                world,  # type: ignore[arg-type]
                world,  # type: ignore[arg-type]
                frame,
                probe=probe,
                chain_before=chain_before,
                light=light,
            )
            self.assertTrue(state.corner_here)
            adv = nav.advance(
                world,  # type: ignore[arg-type]
                world,  # type: ignore[arg-type]
                state,
                align_camera=True,
            )

        self.assertEqual(adv.kind, "turned_corner")
        self.assertEqual(adv.quarter_turns, -1)
        self.assertLessEqual(abs(_angular_error_deg(world.camera_yaw_deg, -90.0)), 4.0, world.camera_yaw_deg)
        self.assertTrue(any("180°" in m for m in world.logs), world.logs)
        self.assertAlmostEqual(nav.yaw_calibration.px_per_deg or 0.0, ppd, delta=1.0)
        # Confirm facing along the new west leg, NOT back along the incoming south leg.
        after = nav.observe(world.capture())
        self.assertIsNotNone(after.rail_x)
        self.assertAlmostEqual(after.rail_x or 0.0, ox, delta=25.0)
        self.assertGreater(after.ahead_px, 200.0)


class FullRouteSensitivityIntegrationTests(unittest.TestCase):
    """End-to-end white-line & tile-route simulations across low, default, and high mouse sensitivities."""

    @staticmethod
    def _serpentine_u_turn_route() -> tuple[dict[tuple[int, int], str], dict[tuple[int, int], tuple[int, int]]]:
        """Two parallel lanes separated by 1 grass column joined by a 2-tile U-turn (Issue #940 layout)."""
        cells: dict[tuple[int, int], str] = {}
        for y in range(0, -6, -1):
            cells[(0, y)] = "path"
            cells[(-2, y)] = "path"
        cells[(-1, -5)] = "path"
        spurs = {
            (1, -2): (2, -2),
            (1, -4): (2, -4),
            (-3, -4): (-4, -4),
            (-3, -2): (-4, -2),
        }
        for sp in spurs:
            cells[sp] = "chop"
        return cells, spurs

    def _run_line(
        self,
        world: _VirtualTileWorld,
        *,
        ppd: float,
        max_steps_without_tree: int = 80,
    ):
        def _rot(_ctrl, dx: int, dy: int) -> bool:
            del dy
            if dx:
                world.camera_yaw_deg += float(dx) / float(ppd)
            return True

        fake_vision = SimpleNamespace(tool_tab_ready=False, axe_action_ready=False)
        with (
            patch("obsyc.agent.navigation.controller.relative_camera", side_effect=_rot),
            patch("obsyc.agent.action.tree_chopping.relative_camera", side_effect=_rot),
            patch("obsyc.agent.action.tree_chopping_line_route.relative_camera", side_effect=_rot),
            patch("obsyc.agent.action.tree_chopping_line_route.game_hour_now", return_value=12.0),
            patch("obsyc.agent.action.tree_chopping_line_route.ensure_axe_equipped", return_value=True),
        ):
            return run_line_route(
                world,  # type: ignore[arg-type]
                world,  # type: ignore[arg-type]
                fake_vision,  # type: ignore[arg-type]
                line_detector="cv",
                chop_hits=3,
                walk_step_s=0.22,
                max_steps_without_tree=max_steps_without_tree,
            )

    def test_issue_940_serpentine_u_turn_never_turns_180_back_across_sensitivities(self) -> None:
        cells, spurs = self._serpentine_u_turn_route()
        for label, ppd in (
            ("0.5x", 34.4),
            ("1.0x", 17.2),
            ("1.8x_issue_940", 9.55),
            ("2.0x", 8.6),
            ("2.5x", 6.88),
        ):
            with self.subTest(sens=label, ppd=ppd):
                world = _VirtualTileWorld(
                    cells,
                    start_xy=(0.0, 0.0),
                    axe_equipped=True,
                    enable_camera_yaw=True,
                    tree_cells=set(spurs.values()),
                    route_style="line",
                )
                records = _install_swing_recorder(world)
                res = self._run_line(world, ppd=ppd)
                self.assertTrue(res.succeeded, (label, world.logs[-8:]))
                self.assertEqual(res.stop_reason, "route_end")
                self.assertEqual(res.trees_chopped, 4)
                # Must finish at the end of the SECOND parallel lane (-2, 0), NOT back at start (0, 0).
                self.assertLessEqual(
                    math.hypot(world.wx - (-2.0), world.wy - 0.0),
                    0.4,
                    f"{label}: ended at ({world.wx:.2f}, {world.wy:.2f}), expected (-2.0, 0.0)",
                )
                _assert_each_spur_chopped_once_facing_it(self, records, spurs)

    def test_left_then_right_corners_and_skewed_startup_at_high_and_low_sensitivity(self) -> None:
        cells: dict[tuple[int, int], str] = {}
        cells.update({(0, y): "path" for y in range(0, -5, -1)})
        cells.update({(x, -4): "path" for x in range(-1, -5, -1)})
        cells.update({(-4, y): "path" for y in range(-5, -9, -1)})
        spurs = {
            (1, -2): (2, -2),
            (-2, -3): (-2, -2),
            (-3, -5): (-3, -6),
            (-5, -7): (-6, -7),
        }
        cells.update({sp: "chop" for sp in spurs})

        for label, ppd, start_yaw in (
            ("0.5x_low", 34.4, -18.0),
            ("2.5x_high", 6.88, 22.0),
            ("2.0x_facing_side", 8.6, 86.0),
        ):
            with self.subTest(sens=label, ppd=ppd, start_yaw=start_yaw):
                world = _VirtualTileWorld(
                    cells,
                    start_xy=(0.0, 0.0),
                    axe_equipped=True,
                    enable_camera_yaw=True,
                    camera_yaw_deg=start_yaw,
                    tree_cells=set(spurs.values()),
                    route_style="line",
                )
                records = _install_swing_recorder(world)
                res = self._run_line(world, ppd=ppd)
                self.assertTrue(res.succeeded, (label, world.logs[-8:]))
                self.assertEqual(res.stop_reason, "route_end")
                self.assertEqual(res.trees_chopped, 4)
                self.assertLessEqual(math.hypot(world.wx - (-4.0), world.wy - (-8.0)), 0.4)
                _assert_each_spur_chopped_once_facing_it(self, records, spurs)

    def test_colored_tile_route_corner_turn_adapts_to_high_and_low_sensitivity(self) -> None:
        cells: dict[tuple[int, int], str] = {(x, 0): "path" for x in range(6)}
        for y in range(-1, -6, -1):
            cells[(0, y)] = "path"
        spurs = {(3, -1): (3, -2), (1, -3): (2, -3)}
        cells.update({sp: "chop" for sp in spurs})

        for label, ppd in (("0.5x_low", 34.4), ("2.5x_high", 6.88)):
            with self.subTest(sens=label, ppd=ppd):
                world = _VirtualTileWorld(
                    cells,
                    start_xy=(5.0, 0.0),
                    axe_equipped=True,
                    enable_camera_yaw=True,
                    camera_yaw_deg=-15.0,
                    tree_cells=set(spurs.values()),
                    route_style="tiles",
                )
                records = _install_swing_recorder(world)

                def _rot(_ctrl, dx: int, dy: int, _w=world, _ppd=ppd) -> bool:
                    del dy
                    if dx:
                        _w.camera_yaw_deg += float(dx) / float(_ppd)
                    return True

                fake_vision = SimpleNamespace(tool_tab_ready=False, axe_action_ready=False)
                with (
                    patch("obsyc.agent.navigation.controller.relative_camera", side_effect=_rot),
                    patch("obsyc.agent.action.tree_chopping.relative_camera", side_effect=_rot),
                    patch("obsyc.agent.action.tree_chopping.ensure_axe_equipped", return_value=True),
                ):
                    res = run_tree_chopping_loop(
                        world,  # type: ignore[arg-type]
                        world,  # type: ignore[arg-type]
                        fake_vision,  # type: ignore[arg-type]
                        route_style="tiles",
                        chop_hits=3,
                        walk_step_s=0.22,
                        max_steps_without_tree=90,
                    )
                self.assertTrue(res.succeeded, (label, world.logs[-8:]))
                self.assertEqual(res.stop_reason, "route_end")
                self.assertEqual(res.trees_chopped, 2)
                self.assertLessEqual(math.hypot(world.wx - 0.0, world.wy - (-5.0)), 0.7)
                _assert_each_spur_chopped_once_facing_it(self, records, spurs)


if __name__ == "__main__":
    unittest.main()

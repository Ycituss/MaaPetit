"""Offline unit tests for low-angle backward-walk tree chopping vision, ROI mask, pitch calibration, and loop."""
from __future__ import annotations

from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import numpy as np

from obsyc.agent.tree_chopping.viewgen_ai import (
    CHOP_VIEWGEN_MODEL_PATH,
    ChopViewGenSegmenterAI,
    ViewGenSegResult,
    build_low_angle_chop_roi_mask,
    build_low_angle_line_roi_mask,
)
from obsyc.agent.tree_chopping.low_angle import (
    CHOP_TARGET_Y,
    LOWANGLE_CANON_H,
    LOWANGLE_CANON_W,
    LOWANGLE_FEET_X,
    LowAngleChopTile,
    analyze_low_angle_masks,
    backward_camera_turn_sign,
    observe_low_angle_route,
)
from obsyc.agent.action.tree_chopping_low_angle import (
    DEFAULT_LOWANGLE_PITCH_U,
    _BackwardChopMemory,
    _anchor_post_chop_memory,
    _pick_ready_and_approach_tile,
    _recenter_on_rail,
    _track_chop_memories,
    lock_low_angle_pitch,
    parse_low_angle_pitch_u,
)


def _blank_masks() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    shape = (LOWANGLE_CANON_H, LOWANGLE_CANON_W)
    return (
        np.zeros(shape, dtype=np.uint8),
        np.zeros(shape, dtype=np.uint8),
        np.zeros(shape, dtype=np.uint8),
    )


class _StubSegmenter:
    def __init__(self, result: ViewGenSegResult) -> None:
        self._res = result
        self.last_low_angle_roi: bool | None = None

    @property
    def ready(self) -> bool:
        return True

    def segment(self, bgr: np.ndarray, *, low_angle_roi: bool = True) -> ViewGenSegResult:
        self.last_low_angle_roi = low_angle_roi
        return self._res


class LowAngleRoiAndGeometryTest(unittest.TestCase):
    def test_under_feet_roi_masks_out_upper_scene_and_player(self) -> None:
        line_roi = build_low_angle_line_roi_mask(LOWANGLE_CANON_H, LOWANGLE_CANON_W)
        chop_roi = build_low_angle_chop_roi_mask(LOWANGLE_CANON_H, LOWANGLE_CANON_W)
        # Upper sky / distant trees strictly masked out (0)
        self.assertEqual(int(np.count_nonzero(line_roi[:490, :])), 0)
        self.assertEqual(int(np.count_nonzero(chop_roi[:450, :])), 0)
        # Center bottom road strip below feet strictly kept (255)
        self.assertEqual(int(line_roi[650, 640]), 255)
        # Left/right near-feet chop flanks kept (255)
        self.assertEqual(int(chop_roi[600, 450]), 255)
        self.assertEqual(int(chop_roi[600, 820]), 255)
        # Standing player torso masked out (0)
        self.assertEqual(int(line_roi[520, 640]), 0)
        self.assertEqual(int(chop_roi[520, 640]), 0)

    def test_straight_backward_rail_and_side_tiles(self) -> None:
        wl, soil, chop = _blank_masks()
        # Straight vertical white line at x=650 from y=585 to y=719
        wl[585:720, 638:662] = 255
        soil[585:720, 575:725] = 255
        # Left ready tile at (455, 600) and right upcoming tile at (820, 670)
        chop[575:625, 415:495] = 255
        chop[645:695, 780:860] = 255

        view = analyze_low_angle_masks(wl, soil, chop)
        self.assertIsNotNone(view.rail_x)
        assert view.rail_x is not None
        self.assertAlmostEqual(view.rail_x, 649.5, delta=3.0)
        self.assertAlmostEqual(view.rail_angle_deg, 0.0, delta=2.0)
        self.assertTrue(view.bottom_continues)
        self.assertIsNone(view.branch_side)
        self.assertFalse(view.dead_end_likely)
        self.assertEqual(len(view.tiles), 2)
        self.assertEqual(view.tiles[0].side, "left")
        self.assertEqual(view.tiles[1].side, "right")

    def test_right_and_left_90_degree_corners_and_turn_signs(self) -> None:
        # Right-going L-corner below feet (no bottom continuation past y=640)
        wl_r, soil_r, chop_r = _blank_masks()
        wl_r[595:625, 625:1080] = 255
        soil_r[575:645, 590:1100] = 255
        view_r = analyze_low_angle_masks(wl_r, soil_r, chop_r)
        self.assertEqual(view_r.branch_side, "right")
        self.assertFalse(view_r.bottom_continues)
        self.assertFalse(view_r.dead_end_likely)
        # Walking backwards (`S`), right branch becomes Screen-DOWN via CCW (-1) rotation
        self.assertEqual(backward_camera_turn_sign("right"), -1)

        # Left-going L-corner below feet
        wl_l, soil_l, chop_l = _blank_masks()
        wl_l[595:625, 200:655] = 255
        soil_l[575:645, 180:690] = 255
        view_l = analyze_low_angle_masks(wl_l, soil_l, chop_l)
        self.assertEqual(view_l.branch_side, "left")
        self.assertFalse(view_l.bottom_continues)
        self.assertFalse(view_l.dead_end_likely)
        # Walking backwards (`S`), left branch becomes Screen-DOWN via CW (+1) rotation
        self.assertEqual(backward_camera_turn_sign("left"), 1)

    def test_dead_end_detection(self) -> None:
        wl, soil, chop = _blank_masks()
        # Short stub ending at y=640 with no side branch and no soil below y=678
        wl[585:640, 630:650] = 255
        soil[580:655, 590:690] = 255
        view = analyze_low_angle_masks(wl, soil, chop)
        self.assertFalse(view.bottom_continues)
        self.assertIsNone(view.branch_side)
        self.assertTrue(view.dead_end_likely)

    def test_the_line_of_the_next_row_is_not_part_of_this_one(self) -> None:
        for side, row in (("left", slice(190, 212)), ("right", slice(1068, 1090))):
            with self.subTest(row=side):
                wl, soil, chop = _blank_masks()
                wl[500:720, row] = 255
                self.assertFalse(analyze_low_angle_masks(wl, soil, chop).has_line)
                # This row ends: no corner toward the next one.
                wl[585:640, 630:650] = 255
                end = analyze_low_angle_masks(wl, soil, chop)
                self.assertEqual((end.branch_side, end.line_y_bounds, end.dead_end_likely), (None, (585, 639), True))
                # A corner the other way, with a log on its branch: the next row does not make up for it.
                other, bar = ("right", slice(640, 1080)) if side == "left" else ("left", slice(200, 640))
                wl[600:614, bar] = 255
                wl[600:614, (slice(780, 815) if side == "left" else slice(465, 500))] = 0
                corner = analyze_low_angle_masks(wl, soil, chop)
                self.assertEqual((corner.branch_side, corner.bottom_continues), (other, False))
                self.assertGreater(corner.branch_px, 3500)

    def test_observe_enables_low_angle_roi(self) -> None:
        wl, soil, chop = _blank_masks()
        wl[590:720, 630:650] = 255
        soil[590:720, 580:700] = 255
        stub = _StubSegmenter(
            ViewGenSegResult(
                white_line_mask=wl,
                soil_mask=soil,
                chop_tile_mask=chop,
                water_mask=np.zeros_like(wl),
                white_line_px=int(np.count_nonzero(wl)),
                soil_px=int(np.count_nonzero(soil)),
                chop_tile_px=0,
                water_px=0,
            )
        )
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        view = observe_low_angle_route(frame, segmenter=stub)
        self.assertIsNotNone(view)
        self.assertTrue(stub.last_low_angle_roi)
        assert view is not None and view.rail_x is not None
        self.assertAlmostEqual(view.rail_x, LOWANGLE_FEET_X, delta=2.0)

    def test_parse_pitch_u_and_shared_pitch_controller_lock(self) -> None:
        self.assertAlmostEqual(parse_low_angle_pitch_u(None), DEFAULT_LOWANGLE_PITCH_U, places=4)
        self.assertAlmostEqual(parse_low_angle_pitch_u("0"), 0.0, places=4)
        self.assertAlmostEqual(parse_low_angle_pitch_u("0.55"), 0.55, places=4)
        # Percentage & legacy raw dy inputs stay compatible
        self.assertAlmostEqual(parse_low_angle_pitch_u("55"), 0.55, places=4)
        self.assertAlmostEqual(parse_low_angle_pitch_u("930"), 930.0 / 1680.0, places=3)
        self.assertAlmostEqual(parse_low_angle_pitch_u("-50"), 0.0, places=4)

        from obsyc.agent.navigation.pitch_control import PitchCalibration, PitchMoveResult

        calls: list[tuple[float, bool]] = []

        class _DummyRuntime:
            stopped = False
            controller = object()

            def sleep(self, _s: float) -> None:
                pass

            def log(self, _msg: str, **_kw: object) -> None:
                pass

        class _DummyAdapter:
            def check(self) -> None:
                pass

        class _StubPitchCtrl:
            def __init__(self) -> None:
                self.calibration = PitchCalibration(
                    mouse_down_sign=1,
                    step_dy=120,
                    full_steps=14.0,
                    full_flow_px=480.0,
                    full_angle_deg=36.0,
                    lower_net_flow_px=410.0,
                    flow_per_step_px=34.0,
                    profile_u=(0.0, 1.0),
                    profile_flow=(0.0, 480.0),
                    profile_steps=(0.0, 14.0),
                    bottom_drive_steps=8,
                    top_sweep_steps=14,
                    boom_collision_suspected=False,
                    probe_dv_720=35.0,
                )

            def set_pitch(self, target_u: float, *, reanchor: bool = True) -> PitchMoveResult:
                calls.append((target_u, reanchor))
                return PitchMoveResult(
                    succeeded=True,
                    target_u=target_u,
                    achieved_u=target_u,
                    target_flow_px=264.0,
                    achieved_flow_px=264.0,
                    reanchored=reanchor,
                    steps_used=12,
                    total_abs_mouse_dy=930,
                    flow_fallback_steps=0,
                    hit_limit_early=False,
                    elapsed_s=0.8,
                    reason="converged",
                )

        stub_ctrl = _StubPitchCtrl()
        # pitch_u=0 must not call PitchController at all (manual pitch preserved)
        lock_low_angle_pitch(_DummyRuntime(), _DummyAdapter(), pitch_u=0.0, pitch_controller=stub_ctrl)  # type: ignore[arg-type]
        self.assertEqual(calls, [])

        # pitch_u=0.55 delegates to shared PitchController with reanchor=True
        ret = lock_low_angle_pitch(_DummyRuntime(), _DummyAdapter(), pitch_u=0.55, pitch_controller=stub_ctrl)  # type: ignore[arg-type]
        self.assertIs(ret, stub_ctrl)
        self.assertEqual(calls, [(0.55, True)])

    def test_ready_band_and_visual_chop_memory_prevent_early_and_repeat_chops(self) -> None:
        # 1. Upcoming row at cy=618 (next row) or cy=585 (still behind trunk plane) must NOT trigger early chop.
        upcoming = LowAngleChopTile(center_xy=(810.0, 618.0), dx=170.0, dy=618.0 - CHOP_TARGET_Y, side="right", area_px=7800)
        just_ahead = LowAngleChopTile(center_xy=(488.0, 585.0), dx=-152.0, dy=585.0 - CHOP_TARGET_Y, side="left", area_px=5100)
        passed = LowAngleChopTile(center_xy=(780.0, 488.0), dx=140.0, dy=488.0 - CHOP_TARGET_Y, side="right", area_px=2800)
        ready, approach = _pick_ready_and_approach_tile([upcoming, just_ahead, passed])
        self.assertIsNone(ready)
        self.assertEqual(approach, just_ahead)

        # 2. Once `S` brings the tile onto the feet row (cy=549), it becomes ready.
        on_row = LowAngleChopTile(center_xy=(489.0, 549.0), dx=-151.0, dy=549.0 - CHOP_TARGET_Y, side="left", area_px=5080)
        ready, _ = _pick_ready_and_approach_tile([on_row])
        self.assertEqual(ready, on_row)

        # 3. After chopping & returning to rail, stationary visual anchor absorbs BOTH the main tile AND
        #    any split fragment on the same row (e.g. split by dropped bamboo/flowers).
        memories: list[_BackwardChopMemory] = []
        _anchor_post_chop_memory(memories, None, on_row)
        drifted_same = LowAngleChopTile(center_xy=(495.0, 558.0), dx=-145.0, dy=8.0, side="left", area_px=5000)
        split_frag = LowAngleChopTile(center_xy=(405.0, 566.0), dx=-235.0, dy=16.0, side="left", area_px=900)
        opposite_same_row = LowAngleChopTile(center_xy=(795.0, 552.0), dx=155.0, dy=2.0, side="right", area_px=5100)
        fresh = _track_chop_memories(memories, [drifted_same, split_frag, opposite_same_row], stepped_back=False)
        self.assertEqual(fresh, [opposite_same_row])

        # 4. Walking `S` moves the chopped left tile upward to cy=488 (still absorbed),
        #    while the NEXT left tile enters the feet row at cy=554 (NOT absorbed -> ready).
        chopped_moved_up = LowAngleChopTile(center_xy=(500.0, 488.0), dx=-140.0, dy=-62.0, side="left", area_px=2900)
        next_row_left = LowAngleChopTile(center_xy=(488.0, 554.0), dx=-152.0, dy=4.0, side="left", area_px=5200)
        fresh_after_step = _track_chop_memories(memories, [chopped_moved_up, next_row_left], stepped_back=True)
        self.assertEqual(fresh_after_step, [next_row_left])
        ready_next, _ = _pick_ready_and_approach_tile(fresh_after_step)
        self.assertEqual(ready_next, next_row_left)

    def test_split_chop_tile_blobs_merge_into_one_tile(self) -> None:
        wl, soil, chop = _blank_masks()
        wl[585:720, 632:652] = 255
        soil[585:720, 575:710] = 255
        # Single right sand tile split horizontally by a fallen bamboo stem into two blobs at y~605
        chop[585:625, 760:825] = 255
        chop[590:628, 860:915] = 255
        view = analyze_low_angle_masks(wl, soil, chop)
        right_tiles = [t for t in view.tiles if t.side == "right"]
        self.assertEqual(len(right_tiles), 1)

    def test_recenter_wide_deadband_and_reversal_block(self) -> None:
        from obsyc.agent.tree_chopping.low_angle import LowAngleRouteView
        import obsyc.agent.action.tree_chopping_low_angle as mod

        taps: list[tuple[str, float]] = []

        class _DummyRuntime:
            def sleep(self, _s: float) -> None:
                pass

        def _mk_view(rail_x: float) -> LowAngleRouteView:
            return LowAngleRouteView(
                rail_x=rail_x,
                rail_angle_deg=0.0,
                bottom_continues=True,
                branch_side=None,
                branch_y=None,
                branch_px=0,
                dead_end_likely=False,
                tiles=(),
                under_feet_line_px=4000,
                under_feet_soil_px=12000,
                line_y_bounds=(582, 719),
            )

        orig_hold = mod._hold_binding_timed
        try:
            mod._hold_binding_timed = lambda _a, k, d: taps.append((k, d))  # type: ignore[assignment]
            # Offset of +45 px stays inside ±56 px deadband -> zero A/D taps
            self.assertEqual(_recenter_on_rail(_DummyRuntime(), object(), _mk_view(LOWANGLE_FEET_X + 45.0)), 0)  # type: ignore[arg-type]
            self.assertEqual(taps, [])
            # Offset of +75 px triggers one real right step (+1, >= 0.14s so it overcomes 0.08s turn-in-place)
            self.assertEqual(_recenter_on_rail(_DummyRuntime(), object(), _mk_view(LOWANGLE_FEET_X + 75.0)), 1)  # type: ignore[arg-type]
            self.assertEqual(len(taps), 1)
            self.assertEqual(taps[0][0], "right")
            self.assertGreaterEqual(taps[0][1], 0.14)
            # Immediate opposite-sign reversal (-1) is blocked when blocked_sign=-1
            self.assertEqual(
                _recenter_on_rail(_DummyRuntime(), object(), _mk_view(LOWANGLE_FEET_X - 75.0), blocked_sign=-1),  # type: ignore[arg-type]
                0,
            )
            self.assertEqual(len(taps), 1)
        finally:
            mod._hold_binding_timed = orig_hold

    def test_travel_pickup_preserves_backward_steps_and_the_next_tree(self) -> None:
        from dataclasses import replace
        from obsyc.agent.action import tree_chopping_low_angle as mod
        from obsyc.agent.network_recovery import NetworkOk

        wl, soil, chop = _blank_masks()
        wl[585:720, 630:650] = 255
        soil[580:720, 590:690] = 255
        road = analyze_low_angle_masks(wl, soil, chop)
        target = LowAngleChopTile((540.0, CHOP_TARGET_Y), -100.0, 0.0, "left", 2000)
        approach = replace(target, center_xy=(540.0, CHOP_TARGET_Y + 32), dy=32)
        views = [road, road, replace(road, tiles=(approach,)), replace(road, tiles=(target,))]

        def run(enabled):
            rt = Mock(stopped=False)
            frame = np.zeros((720, 1280, 3), dtype=np.uint8)
            rt.capture.return_value = frame
            net = Mock()
            net.check_and_recover.return_value = NetworkOk(frame)
            detector = Mock(ready=True)
            detector.probe.side_effect = [mod.tc.PickupHit("template", "拾取"), None]
            events = []

            def hold(adapter, key, seconds):
                events.append((key, round(seconds, 3)))

            with (
                patch.object(mod, "ensure_axe_equipped", return_value=True),
                patch.object(mod, "_ensure_walk_mode"),
                patch.object(mod, "_ensure_stamina", return_value=(True, 0, frame)),
                patch.object(mod, "observe_low_angle_route", side_effect=views),
                patch.object(mod, "_hold_binding_timed", side_effect=hold),
                patch.object(mod.tc, "_hold_binding_timed", side_effect=hold),
                patch.object(mod, "_execute_side_chop", return_value=("ok", 0, None)) as swing,
            ):
                res = mod.run_low_angle_backward_route(
                    rt, Mock(), Mock(tool_tab_ready=False), pitch_u=0.0, pickup_on_move=enabled, pickup_hold_s=1.4,
                    max_trees=1, segmenter=Mock(ready=True), food_vision=Mock(), pickup_detector=detector,
                    reconnect_guard=net, sample_collector=Mock(),
                )
            self.assertEqual((res.stop_reason, res.grid_steps, res.trees_chopped), ("max_trees_reached", 2, 1))
            self.assertIs(swing.call_args.args[-1], target)
            self.assertEqual(detector.probe.call_count, 2 if enabled else 0)
            return events, rt.capture.call_count

        steps, captures = run(False)
        self.assertEqual(steps, [("backward", 0.12), ("backward", 0.22), ("backward", 0.15)])
        steps.insert(2, ("interact", mod.tc.HOLD_SECONDS))
        self.assertEqual(run(True), (steps, captures))

    def test_low_angle_route_submits_visual_samples_and_task_metrics(self) -> None:
        from obsyc.agent.action.tree_chopping_low_angle import run_low_angle_backward_route
        import obsyc.agent.action.tree_chopping_low_angle as mod
        from obsyc.agent import telemetry

        wl, soil, chop = _blank_masks()
        # Dead-end stub so the loop exits cleanly in 2 frames while exercising startup + metrics
        wl[585:640, 630:650] = 255
        soil[580:655, 590:690] = 255
        stub_seg = _StubSegmenter(
            ViewGenSegResult(
                white_line_mask=wl,
                soil_mask=soil,
                chop_tile_mask=chop,
                water_mask=np.zeros_like(wl),
                white_line_px=int(np.count_nonzero(wl)),
                soil_px=int(np.count_nonzero(soil)),
                chop_tile_px=0,
                water_px=0,
            )
        )
        submitted: list[tuple[str, dict[str, object], bool | None]] = []

        class _StubSampler:
            def submit(self, _frame: np.ndarray, event: str, *, meta: dict[str, object] | None = None, priority: bool | None = None) -> bool:
                submitted.append((event, dict(meta or {}), priority))
                return True

            def maybe_capture_lighting_shift(self, _frame: np.ndarray) -> bool:
                return False

        class _DummyRuntime:
            stopped = False
            controller = object()
            capture_horizontal_scale = 1.0

            def capture(self) -> np.ndarray:
                return np.zeros((720, 1280, 3), dtype=np.uint8)

            def sleep(self, _s: float) -> None:
                pass

            def log(self, _msg: str, **_kw: object) -> None:
                pass

        class _DummyAdapter:
            def check(self) -> None:
                pass

            def release(self) -> None:
                pass

        class _DummyNetGuard:
            def check_and_recover(self, _runtime: object, frame: np.ndarray, **_kw: object) -> object:
                from obsyc.agent.network_recovery import NetworkOk

                return NetworkOk(frame)

        orig_axe = mod.ensure_axe_equipped
        orig_walk = mod._ensure_walk_mode
        orig_hold = mod._hold_binding_timed
        orig_eat = mod._ensure_stamina
        orig_popup = mod.dismiss_fishing_blocking_popup
        metrics_bag: dict[str, object] = {}
        tok = telemetry._TASK_METRICS.set(metrics_bag)
        try:
            mod.ensure_axe_equipped = lambda *_a, **_kw: True  # type: ignore[assignment]
            mod._ensure_walk_mode = lambda *_a, **_kw: None  # type: ignore[assignment]
            mod._hold_binding_timed = lambda *_a, **_kw: None  # type: ignore[assignment]
            mod._ensure_stamina = lambda _r, _a, _v, _fv, f, **_kw: (True, 0, f)  # type: ignore[assignment]
            mod.dismiss_fishing_blocking_popup = lambda _r, f: (False, f)  # type: ignore[assignment]

            res = run_low_angle_backward_route(
                _DummyRuntime(),  # type: ignore[arg-type]
                _DummyAdapter(),  # type: ignore[arg-type]
                object(),  # type: ignore[arg-type]
                pitch_u=0.0,
                food_vision=object(),  # type: ignore[arg-type]
                pickup_detector=object(),  # type: ignore[arg-type]
                reconnect_guard=_DummyNetGuard(),  # type: ignore[arg-type]
                segmenter=stub_seg,
                sample_collector=_StubSampler(),  # type: ignore[arg-type]
            )
            self.assertEqual(res.stop_reason, "route_end")
            self.assertEqual(len(submitted), 1)
            self.assertEqual(submitted[0][0], "tree_startup")
            self.assertEqual(submitted[0][1].get("route_style"), "low_angle_backward")
            self.assertTrue(submitted[0][2])
            self.assertIn("observe_ms_p50", metrics_bag)
            self.assertEqual(metrics_bag.get("pitch_u"), 0.0)
            self.assertEqual(metrics_bag.get("corners_turned"), 0)
            self.assertEqual(metrics_bag.get("overshoot_aborts"), 0)
        finally:
            telemetry._TASK_METRICS.reset(tok)
            mod.ensure_axe_equipped = orig_axe
            mod._ensure_walk_mode = orig_walk
            mod._hold_binding_timed = orig_hold
            mod._ensure_stamina = orig_eat
            mod.dismiss_fishing_blocking_popup = orig_popup

    def test_low_angle_route_gates_popup_ocr_and_reports_blocked_stamina_failure(self) -> None:
        from obsyc.agent.action.tree_chopping_low_angle import run_low_angle_backward_route
        import obsyc.agent.action.tree_chopping_low_angle as mod
        from obsyc.agent.stamina.models import EatFailure, EatMetrics

        wl, soil, chop = _blank_masks()
        wl[585:720, 630:650] = 255
        soil[580:720, 590:690] = 255
        stub_seg = _StubSegmenter(
            ViewGenSegResult(
                white_line_mask=wl,
                soil_mask=soil,
                chop_tile_mask=chop,
                water_mask=np.zeros_like(wl),
                white_line_px=int(np.count_nonzero(wl)),
                soil_px=int(np.count_nonzero(soil)),
                chop_tile_px=0,
                water_px=0,
            )
        )

        class _StubSampler:
            def submit(self, *_a: object, **_kw: object) -> bool:
                return True

            def maybe_capture_lighting_shift(self, _frame: np.ndarray) -> bool:
                return False

        class _DummyRuntime:
            stopped = False
            controller = object()
            capture_horizontal_scale = 1.0

            def capture(self) -> np.ndarray:
                return np.zeros((720, 1280, 3), dtype=np.uint8)

            def sleep(self, _s: float) -> None:
                pass

            def log(self, _msg: str, **_kw: object) -> None:
                pass

            def ocr(self, **_kw: object) -> list[object]:
                raise AssertionError("OCR should not run when tool HUD is visible")

        class _DummyAdapter:
            def check(self) -> None:
                pass

            def release(self) -> None:
                pass

        class _DummyVision:
            tool_tab_ready = True

            def is_tool_visible(self, _frame: np.ndarray, **_kw: object) -> bool:
                return True

        class _DummyFoodVision:
            def __init__(self) -> None:
                self.metrics = EatMetrics()

        class _DummyNetGuard:
            def check_and_recover(self, _runtime: object, frame: np.ndarray, **_kw: object) -> object:
                from obsyc.agent.network_recovery import NetworkOk

                return NetworkOk(frame)

        popup_calls = 0

        def _fail_popup(_r: object, f: np.ndarray) -> tuple[bool, np.ndarray]:
            nonlocal popup_calls
            popup_calls += 1
            return False, f

        def _blocked_eat(_r: object, _a: object, _v: object, fv: _DummyFoodVision, f: np.ndarray, **_kw: object):
            fv.metrics.record_stop(EatFailure.TIMEOUT)
            return False, 0, f

        orig_axe = mod.ensure_axe_equipped
        orig_walk = mod._ensure_walk_mode
        orig_hold = mod._hold_binding_timed
        orig_eat = mod._ensure_stamina
        orig_popup = mod.dismiss_fishing_blocking_popup
        try:
            mod.ensure_axe_equipped = lambda *_a, **_kw: True  # type: ignore[assignment]
            mod._ensure_walk_mode = lambda *_a, **_kw: None  # type: ignore[assignment]
            mod._hold_binding_timed = lambda *_a, **_kw: None  # type: ignore[assignment]
            mod._ensure_stamina = _blocked_eat  # type: ignore[assignment]
            mod.dismiss_fishing_blocking_popup = _fail_popup  # type: ignore[assignment]

            res = run_low_angle_backward_route(
                _DummyRuntime(),  # type: ignore[arg-type]
                _DummyAdapter(),  # type: ignore[arg-type]
                _DummyVision(),  # type: ignore[arg-type]
                pitch_u=0.0,
                food_vision=_DummyFoodVision(),  # type: ignore[arg-type]
                pickup_detector=object(),  # type: ignore[arg-type]
                reconnect_guard=_DummyNetGuard(),  # type: ignore[arg-type]
                segmenter=stub_seg,
                sample_collector=_StubSampler(),  # type: ignore[arg-type]
            )
            self.assertEqual(popup_calls, 0)
            self.assertFalse(res.succeeded)
            self.assertEqual(res.stop_reason, "eat_failed")
        finally:
            mod.ensure_axe_equipped = orig_axe
            mod._ensure_walk_mode = orig_walk
            mod._hold_binding_timed = orig_hold
            mod._ensure_stamina = orig_eat
            mod.dismiss_fishing_blocking_popup = orig_popup

    def test_low_angle_step_budget_starts_over_at_every_tree(self) -> None:
        from unittest.mock import patch

        from obsyc.agent.action.tree_chopping import TreeChoppingResult
        from obsyc.agent.action.tree_chopping_low_angle import run_low_angle_backward_route
        import obsyc.agent.action.tree_chopping_low_angle as mod
        from obsyc.agent.network_recovery import NetworkOk

        wl, soil, chop = _blank_masks()
        wl[585:720, 630:650] = 255  # Straight on past the bottom edge: the line never ends.
        soil[580:720, 590:690] = 255
        stub_seg = _StubSegmenter(
            ViewGenSegResult(
                white_line_mask=wl,
                soil_mask=soil,
                chop_tile_mask=chop,
                water_mask=np.zeros_like(wl),
                white_line_px=int(np.count_nonzero(wl)),
                soil_px=int(np.count_nonzero(soil)),
                chop_tile_px=0,
                water_px=0,
            )
        )

        class _StubSampler:
            def submit(self, *_a: object, **_kw: object) -> bool:
                return True

            def maybe_capture_lighting_shift(self, _frame: np.ndarray) -> bool:
                return False

        class _Runtime:
            stopped = False
            controller = object()
            capture_horizontal_scale = 1.0

            def __init__(self) -> None:
                self.logs: list[str] = []

            def capture(self) -> np.ndarray:
                return np.zeros((720, 1280, 3), dtype=np.uint8)

            def sleep(self, _s: float) -> None:
                pass

            def log(self, msg: str, **_kw: object) -> None:
                self.logs.append(msg)

        class _Adapter:
            def check(self) -> None:
                pass

            def release(self) -> None:
                pass

        class _NetGuard:
            def check_and_recover(self, _runtime: object, frame: np.ndarray, **_kw: object) -> object:
                return NetworkOk(frame)

        def _run(tree_every: int, max_trees: int) -> tuple[TreeChoppingResult, list[str]]:
            """A task tile reaches the feet row on every `tree_every`-th look (`0`: never); each chop succeeds."""
            looks = 0

            def _pick(_fresh: object) -> tuple[LowAngleChopTile | None, None]:
                nonlocal looks
                looks += 1
                if tree_every and looks % tree_every == 0:
                    return (LowAngleChopTile((540.0, CHOP_TARGET_Y), -100.0, 0.0, "left", 2000), None)
                return (None, None)

            runtime = _Runtime()
            with (
                patch.object(mod, "ensure_axe_equipped", return_value=True),
                patch.object(mod, "_ensure_walk_mode"),
                patch.object(mod, "_hold_binding_timed"),
                patch.object(mod, "_ensure_stamina", side_effect=lambda _r, _a, _v, _fv, f, **_kw: (True, 0, f)),
                patch.object(mod, "_pick_ready_and_approach_tile", side_effect=_pick),
                patch.object(mod, "_execute_side_chop", return_value=("ok", 0, None)),
            ):
                res = run_low_angle_backward_route(
                    runtime,  # type: ignore[arg-type]
                    _Adapter(),  # type: ignore[arg-type]
                    object(),  # type: ignore[arg-type]
                    pitch_u=0.0,
                    max_trees=max_trees,
                    max_steps_without_tree=10,
                    food_vision=object(),  # type: ignore[arg-type]
                    pickup_detector=object(),  # type: ignore[arg-type]
                    reconnect_guard=_NetGuard(),  # type: ignore[arg-type]
                    segmenter=stub_seg,
                    sample_collector=_StubSampler(),  # type: ignore[arg-type]
                )
            return res, runtime.logs

        # Two backward steps between trees: 15 trees take 30 steps, three times the budget.
        res, logs = _run(3, max_trees=15)
        self.assertEqual(
            (res.succeeded, res.stop_reason, res.trees_chopped, res.grid_steps),
            (True, "max_trees_reached", 15, 30),
            logs[-3:],
        )
        # No tree at all: the run stops after 10 steps.
        res, logs = _run(0, max_trees=0)
        self.assertEqual(
            (res.succeeded, res.stop_reason, res.trees_chopped, res.grid_steps),
            (False, "steps_without_tree", 0, 10),
            logs[-3:],
        )
        self.assertIn("连续 10 步没有砍到树", logs[-1])

    def test_bundled_viewgen_onnx_loads_and_infers(self) -> None:
        if not Path(CHOP_VIEWGEN_MODEL_PATH).is_file():
            self.skipTest("chop_viewgen_seg.onnx not deployed yet")
        seg = ChopViewGenSegmenterAI(model_path=CHOP_VIEWGEN_MODEL_PATH)
        try:
            self.assertTrue(seg.ready)
            res = seg.segment(np.zeros((720, 1280, 3), dtype=np.uint8), low_angle_roi=True)
            self.assertIsNotNone(res)
            assert res is not None
            self.assertEqual(res.white_line_mask.shape, (720, 1280))
            self.assertEqual(res.chop_tile_mask.shape, (720, 1280))
            # Pure black frame must produce 0 false positives
            self.assertEqual(res.white_line_px, 0)
            self.assertEqual(res.chop_tile_px, 0)
        finally:
            seg.close()


if __name__ == "__main__":
    unittest.main()

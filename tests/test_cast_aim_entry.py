from __future__ import annotations

from contextlib import ExitStack
from dataclasses import replace
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import pytest

from obsyc.agent.action import cast_aim_mapping as action_mod
from obsyc.agent import bobber_reticle_motion as bobber_mod
from obsyc.agent import cast_aim_mapping_diagnostic as diagnostic_mod
from obsyc.agent import cast_aim_entry as entry_mod
from obsyc.agent import coastal_vision as cv_mod
from obsyc.agent import fishing_vision as fv_mod
from obsyc.agent.cast_aim_calibration import CastAimGainStore
from obsyc.agent.cast_aim_local_gain import CastAimLocalGainTable, LocalGainPoint
from obsyc.agent.cast_aim_prediction import MovingSpeedRange
from obsyc.agent.task_control import task_time
from obsyc.paths import app_root


class CastAimNudgeMotionTests(TestCase):
    def _servo(self) -> tuple[entry_mod._CastAimReticleServo, list[tuple[int, int]], list[float]]:
        tracker = cv_mod.CoastalAdaptiveTracker()
        tracker.record_reticle_gain(4.0, 4.0)
        servo = entry_mod._CastAimReticleServo(tracker, 1.0)
        moves: list[tuple[int, int]] = []
        sleeps: list[float] = []
        return servo, moves, sleeps

    def _runtime(self, frame: np.ndarray, moves: list[tuple[int, int]], sleeps: list[float]):
        return SimpleNamespace(
            controller=object(),
            capture=lambda: frame,
            sleep=lambda seconds: sleeps.append(float(seconds)),
        )

    def test_old_coordinate_hit_after_nudge_is_not_accepted_as_forward_motion(self) -> None:
        servo, moves, sleeps = self._servo()
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        old_hit = cv_mod.CastReticle("hit", 600, 300, 0.96, 0.99, 0, 180)
        runtime = self._runtime(frame, moves, sleeps)
        detections: list[tuple[int, int] | None] = []

        def detect(_frame: np.ndarray, hint: tuple[int, int] | None):
            detections.append(hint)
            return old_hit

        outcome = servo.try_nudge_with_rollback(
            runtime,  # type: ignore[arg-type]
            old_hit,
            32,
            0,
            detect_reticle=detect,
            move_fn=lambda _c, dx, dy, **_kw: moves.append((dx, dy)),
        )
        self.assertIsInstance(outcome, cv_mod._NudgeSlipped)
        self.assertEqual(moves, [(32, 0), (-32, 0)])
        # All forward polls may return the stale solid. None may count as the
        # expected +8 px displacement.
        self.assertEqual(len(detections), 4)
        self.assertEqual(detections[0], (608, 300))
        self.assertIn(0.065, sleeps)
        self.assertIn(0.035, sleeps)

    def test_a_delayed_moved_hit_is_found_by_retrying_the_short_poll_window(self) -> None:
        servo, moves, sleeps = self._servo()
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        old_hit = cv_mod.CastReticle("hit", 600, 300, 0.96, 0.99, 0, 180)
        moved_hit = cv_mod.CastReticle("hit", 608, 300, 0.96, 0.99, 0, 180)
        runtime = self._runtime(frame, moves, sleeps)
        detections = iter([old_hit, None, moved_hit])
        calls: list[tuple[int, int] | None] = []

        def detect(_frame: np.ndarray, hint: tuple[int, int] | None):
            calls.append(hint)
            return next(detections, None)

        outcome = servo.try_nudge_with_rollback(
            runtime,  # type: ignore[arg-type]
            old_hit,
            32,
            0,
            detect_reticle=detect,
            move_fn=lambda _c, dx, dy, **_kw: moves.append((dx, dy)),
        )
        self.assertIsInstance(outcome, cv_mod._NudgeHit)
        assert isinstance(outcome, cv_mod._NudgeHit)
        self.assertFalse(outcome.rolled_back)
        self.assertEqual((outcome.ret.cx, outcome.ret.cy), (608, 300))
        self.assertEqual(moves, [(32, 0)])
        self.assertEqual(calls, [(608, 300), (608, 300), (608, 300)])

    def test_rollback_must_also_show_motion_back_toward_the_original_lock(self) -> None:
        servo, moves, sleeps = self._servo()
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        old_hit = cv_mod.CastReticle("hit", 600, 300, 0.96, 0.99, 0, 180)
        moved_miss = cv_mod.CastReticle("miss", 608, 300, 0.9, 0.4, 8, 50)
        wrong_hit = cv_mod.CastReticle("hit", 620, 300, 0.96, 0.99, 0, 180)
        runtime = self._runtime(frame, moves, sleeps)
        calls: list[tuple[int, int] | None] = []
        detections = iter([moved_miss, wrong_hit, wrong_hit, wrong_hit, wrong_hit])

        def detect(_frame: np.ndarray, hint: tuple[int, int] | None):
            calls.append(hint)
            return next(detections, None)

        outcome = servo.try_nudge_with_rollback(
            runtime,  # type: ignore[arg-type]
            old_hit,
            32,
            0,
            detect_reticle=detect,
            move_fn=lambda _c, dx, dy, **_kw: moves.append((dx, dy)),
        )
        self.assertIsInstance(outcome, cv_mod._NudgeSlipped)
        self.assertEqual(moves, [(32, 0), (-32, 0)])
        self.assertEqual(len(calls), 5)
        self.assertEqual(calls[1:], [(600, 300)] * 4)


class CastAimGainStoreTests(TestCase):
    def test_new_cache_roundtrip_and_validation(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "coastal.json"
            store = CastAimGainStore("coastal", (1280, 720), path=path)
            self.assertIsNone(store.load())
            self.assertTrue(store.save((4.2, 4.4)))
            self.assertEqual(store.load(), (4.2, 4.4))
            self.assertEqual(store.load_seed().source, "cast_aim_v2")  # type: ignore[union-attr]
            state = store.load_state()
            self.assertTrue(state.needs_local)  # type: ignore[union-attr]
            self.assertTrue(store.save((4.2, 4.4), needs_local=False))
            self.assertFalse(store.load_state().needs_local)  # type: ignore[union-attr]
            self.assertTrue(store.save((5.0, 4.4), observed=(True, False)))
            state = store.load_state()
            self.assertIsNotNone(state)
            self.assertEqual((state.x, state.y, state.observed_x, state.observed_y), (5.0, 4.4, True, True))  # type: ignore[union-attr]
            path.write_text("{broken", encoding="utf-8")
            self.assertIsNone(store.load())
            self.assertIsNone(store._saved)

    def test_unloaded_store_merges_existing_axes(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "coastal.json"
            first = CastAimGainStore("coastal", (1280, 720), path=path)
            self.assertTrue(first.save((4.2, 4.4)))
            second = CastAimGainStore("coastal", (1280, 720), path=path)
            self.assertTrue(second.save((5.0, 5.5), observed=(True, False)))
            state = second.load_state()
            self.assertIsNotNone(state)
            self.assertEqual(
                (state.x, state.y, state.observed_x, state.observed_y),
                (5.0, 4.4, True, True),
            )

    def test_unreadable_existing_cache_is_not_clobbered_by_partial_save(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "coastal.json"
            path.write_text("{broken", encoding="utf-8")
            store = CastAimGainStore("coastal", (1280, 720), path=path)
            self.assertFalse(store.save((5.0, 5.5), observed=(True, False)))
            self.assertEqual(path.read_text(encoding="utf-8"), "{broken")

    def test_legacy_cache_is_read_only_seed(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "coastal.json"
            store = CastAimGainStore("coastal", (1280, 720), path=path)
            legacy = SimpleNamespace(
                load=lambda: (4.0, 4.5),
            )
            with patch(
                "obsyc.agent.cast_aim_calibration.FlickCalibration",
                return_value=legacy,
            ):
                seed = store.load_seed()
            self.assertIsNotNone(seed)
            self.assertEqual((seed.x, seed.y, seed.source), (4.0, 4.5, "legacy_flick_readonly"))  # type: ignore[union-attr]
            self.assertFalse(path.exists())


class CastAimLocalGainTests(TestCase):
    def test_local_table_roundtrip_and_query(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "local-coastal.json"
            table = CastAimLocalGainTable("coastal", (1280, 720), path=path)
            points = (
                LocalGainPoint(400, 320, 4.0, 4.5, 0.9, 8),
                LocalGainPoint(620, 320, 4.2, 4.6, 0.8, 7),
            )
            self.assertTrue(table.save(points))
            self.assertTrue(table.load())
            loaded = table.query(620, 320)
            self.assertIsNotNone(loaded)
            self.assertAlmostEqual(loaded[0], 4.2, delta=0.02)  # type: ignore[index]
            self.assertAlmostEqual(loaded[1], 4.6, delta=0.02)  # type: ignore[index]
            self.assertIsNone(table.query(1200, 700))

    def test_local_table_accepts_high_dpi_gain(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "local.json"
            table = CastAimLocalGainTable("coastal", (1280, 720), path=path)
            self.assertTrue(
                table.save(
                    (
                        LocalGainPoint(500, 400, 20.0, 25.0),
                        LocalGainPoint(700, 400, 22.0, 28.0),
                    )
                )
            )
            self.assertTrue(table.load())

    def test_independent_tracker_accepts_high_dpi_gain(self) -> None:
        tracker = cv_mod.CoastalAdaptiveTracker()
        tracker.record_reticle_gain(20.0, 25.0, max_gain=40.0)
        self.assertEqual(tracker.reticle_gain, (20.0, 25.0))

    def test_local_table_requires_minimum_coverage(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "local.json"
            table = CastAimLocalGainTable("coastal", (1280, 720), path=path)
            self.assertFalse(table.save((LocalGainPoint(640, 420, 4.0, 4.0),)))
            self.assertFalse(table.load())

    def test_new_servo_approach_matches_legacy_without_local_gain(self) -> None:
        tracker = cv_mod.CoastalAdaptiveTracker()
        tracker.record_reticle_gain(4.0, 4.5)
        new_servo = entry_mod._CastAimReticleServo(tracker, 0.9)
        legacy_servo = cv_mod._ReticleServo(tracker, 0.9)
        ret = cv_mod.CastReticle("miss", 500, 340, 0.9, 0.4, 8, 50)
        for aim_x, aim_y, dist in ((700, 340, 200), (600, 340, 100), (530, 340, 30)):
            with self.subTest(aim_x=aim_x):
                self.assertEqual(
                    new_servo.approach_move(ret, aim_x, aim_y, dist),
                    legacy_servo.approach_move(ret, aim_x, aim_y, dist),
                )

    def test_new_servo_uses_local_only_for_small_corrections(self) -> None:
        tracker = cv_mod.CoastalAdaptiveTracker()
        servo = entry_mod._CastAimReticleServo(
            tracker,
            1.0,
            local_gain=lambda _x, _y: (5.0, 5.0),
        )
        ret = cv_mod.CastReticle("miss", 500, 340, 0.9, 0.4, 8, 50)
        local_delta = servo.approach_move(ret, 600, 340, 100)
        local_used = servo._used_local
        direct_delta = servo.approach_move(ret, 600, 340, 100, direct=True)
        self.assertTrue(local_used)
        self.assertGreater(abs(local_delta[0]), abs(direct_delta[0]))
        self.assertFalse(servo._used_local)

    def test_clamp_detection_uses_expected_travel_for_high_gain(self) -> None:
        high_tracker = cv_mod.CoastalAdaptiveTracker()
        high_tracker.record_reticle_gain(20.0, 20.0, max_gain=40.0)
        high_servo = entry_mod._CastAimReticleServo(high_tracker, 1.0)
        before = cv_mod.CastReticle("miss", 500, 340, 0.9, 0.4, 8, 50)
        after = cv_mod.CastReticle("miss", 504, 340, 0.9, 0.4, 8, 50)
        high_servo._history.record(before, (90, 0))
        self.assertFalse(high_servo.is_clamped(after))

        low_tracker = cv_mod.CoastalAdaptiveTracker()
        low_tracker.record_reticle_gain(4.0, 4.0)
        low_servo = entry_mod._CastAimReticleServo(low_tracker, 1.0)
        low_servo._history.record(before, (90, 0))
        self.assertTrue(low_servo.is_clamped(after))

    def test_direct_fraction_cap_limits_first_move(self) -> None:
        tracker = cv_mod.CoastalAdaptiveTracker()
        tracker.record_reticle_gain(4.0, 4.0)
        servo = entry_mod._CastAimReticleServo(
            tracker,
            1.0,
            direct_fraction_cap=0.80,
        )
        ret = cv_mod.CastReticle("miss", 500, 340, 0.9, 0.4, 8, 50)
        delta = servo.approach_move(ret, 1000, 340, 500, direct=True)
        self.assertEqual(delta, (1600, 0))

    def test_local_and_global_y_use_vertical_scale_once(self) -> None:
        tracker = cv_mod.CoastalAdaptiveTracker()
        tracker.record_reticle_gain(4.0, 4.5)
        global_servo = entry_mod._CastAimReticleServo(tracker, 0.9)
        self.assertAlmostEqual(global_servo.gain_y, 5.0)
        local_servo = entry_mod._CastAimReticleServo(
            tracker, 0.9, local_gain=lambda _x, _y: (5.0, 5.0),
        )
        ret = cv_mod.CastReticle("miss", 500, 340, 0.9, 0.4, 8, 50)
        delta = local_servo.approach_move(ret, 600, 380, 116.6)
        self.assertEqual(delta[1], 151)


class MappingDiagnosticTests(TestCase):
    def test_model_analysis_and_local_points(self) -> None:
        samples = [
            diagnostic_mod.MappingSample(500, 300, 80, 0, 20, 0, 4.0, None),
            diagnostic_mod.MappingSample(500, 300, 0, 80, 0, 20, None, 4.0),
            diagnostic_mod.MappingSample(800, 300, 80, 0, 13.333, 0, 6.0, None),
            diagnostic_mod.MappingSample(800, 300, 0, 80, 0, 13.333, None, 6.0),
        ]
        gx, gy, needs_local = diagnostic_mod.analyze_samples(samples)
        self.assertIsNotNone(gx)
        self.assertIsNotNone(gy)
        self.assertTrue(needs_local)
        points = diagnostic_mod.build_local_points(samples)
        self.assertEqual(len(points), 2)
        self.assertAlmostEqual(points[0].mouse_per_screen_px_x, 4.0)
        self.assertAlmostEqual(points[1].mouse_per_screen_px_x, 6.0)

    def test_analysis_ignores_out_of_range_gain_samples(self) -> None:
        samples = [
            diagnostic_mod.MappingSample(500, 300, 80, 0, 20, 0, 0.2, 50.0),
            diagnostic_mod.MappingSample(500, 300, 80, 0, 20, 0, 4.0, 4.0),
            diagnostic_mod.MappingSample(800, 300, 80, 0, 20, 0, 6.0, 6.0),
        ]
        gx, gy, _needs_local = diagnostic_mod.analyze_samples(samples)
        self.assertEqual(gx, 5.0)
        self.assertEqual(gy, 5.0)

    def test_analysis_accepts_high_dpi_gain_samples(self) -> None:
        samples = [
            diagnostic_mod.MappingSample(500, 300, 80, 0, 4, 0, 20.0, 20.0),
            diagnostic_mod.MappingSample(800, 300, 80, 0, 4, 0, 20.0, 20.0),
        ]
        gx, gy, _needs_local = diagnostic_mod.analyze_samples(samples)
        self.assertEqual(gx, 20.0)
        self.assertEqual(gy, 20.0)

    def test_gain_cache_accepts_high_dpi_gain(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "coastal.json"
            store = CastAimGainStore("coastal", (1280, 720), path=path)
            self.assertTrue(store.save((20.0, 30.0)))
            self.assertEqual(store.load(), (20.0, 30.0))

    def test_diagnostic_result_collects_local_points_without_writing(self) -> None:
        samples = [
            diagnostic_mod.MappingSample(500, 300, 80, 0, 20, 0, 4.0, 4.0),
            diagnostic_mod.MappingSample(800, 300, 80, 0, 20, 0, 4.0, 4.0),
            diagnostic_mod.MappingSample(800, 300, 80, 0, 13.333, 0, 6.0, 6.0),
        ]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "local-coastal.json"
            result = diagnostic_mod._result(samples, "coastal", (1280, 720), path, False, "")
            self.assertTrue(result.needs_local)
            self.assertEqual(len(result.points), 2)
            self.assertFalse(path.exists())

    def test_cancelled_diagnostic_does_not_write_local_table(self) -> None:
        samples = [
            diagnostic_mod.MappingSample(500, 300, 80, 0, 20, 0, 4.0, 4.0),
            diagnostic_mod.MappingSample(800, 300, 80, 0, 20, 0, 4.0, 4.0),
            diagnostic_mod.MappingSample(800, 300, 80, 0, 13.333, 0, 6.0, 6.0),
        ]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "local-coastal.json"
            result = diagnostic_mod._result(samples, "coastal", (1280, 720), path, True, "cancelled")
            self.assertTrue(result.cancelled)
            self.assertFalse(path.exists())

    def test_y_gain_is_converted_to_pre_viewport_store_units(self) -> None:
        self.assertAlmostEqual(
            diagnostic_mod._store_gain_y(80, 25.0, 0.9), 2.88,
        )
        self.assertIsNone(diagnostic_mod._store_gain_y(0, 25.0, 0.9))

    def test_local_table_rejects_out_of_bounds_points(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "local.json"
            table = CastAimLocalGainTable("coastal", (1280, 720), path=path)
            self.assertFalse(
                table.save(
                    (
                        LocalGainPoint(500, 400, 4.0, 4.0),
                        LocalGainPoint(1500, 400, 4.0, 4.0),
                    )
                )
            )
            path.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "observer": "cast_reticle_v1",
                        "mode": "coastal",
                        "content_size": [1280, 720],
                        "points": [
                            {
                                "x": 1500,
                                "y": 400,
                                "mouse_per_screen_px_x": 4.0,
                                "mouse_per_screen_px_y": 4.0,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            self.assertFalse(table.load())


    def test_auto_range_measures_boundaries_and_samples_inside(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        x, y = 640.0, 300.0
        observer_calls: list[tuple[int, int] | None] = []

        def move(_controller, dx, dy, humanize=False):
            nonlocal x, y
            if abs(dx) > 8192 or abs(dy) > 300:
                return False
            x = max(400.0, min(880.0, x + dx / 3.2))
            y = max(180.0, min(380.0, y + dy / 3.2))
            return True

        def detect(*_args, **_kwargs):
            return cv_mod.CastReticle("miss", x, y, 0.9, 0.4, 8, 50)

        class FakeObserverTracker:
            def __init__(self, detector, **kwargs) -> None:
                self.samples = ()

            def observe(self, frame, *, hint_xy=None):
                observer_calls.append(hint_xy)
                return None

        rt = SimpleNamespace(
            stopped=False,
            controller=object(),
            capture_vertical_scale=1.0,
            capture=lambda: frame,
            sleep=lambda _seconds: None,
            log=lambda *a, **kw: None,
        )
        with (
            patch.object(diagnostic_mod, "set_left_hold"),
            patch.object(diagnostic_mod, "BobberReticleMotionTracker", FakeObserverTracker),
            patch.object(diagnostic_mod, "relative_camera", side_effect=move),
            patch.object(diagnostic_mod, "detect_runtime_reticle", side_effect=detect),
            patch.object(diagnostic_mod, "_execute_cancel_pull"),
        ):
            result = diagnostic_mod.run_input_mapping_diagnostic(
                rt,
                SimpleNamespace(release=lambda: None, check=lambda: None),
                SimpleNamespace(detect_cast_reticle=lambda *a, **kw: detect()),
                auto_range=True,
                step_px=80,
            )
        self.assertFalse(result.cancelled)
        self.assertEqual(result.range_anchor, (640.0, 300.0))
        self.assertEqual(
            {name: (round(px), round(py)) for name, px, py in result.range_endpoints},
            {
                "up": (640, 180),
                "up_right": (880, 180),
                "right": (880, 300),
                "left": (400, 300),
                "up_left": (400, 180),
                "down_right": (880, 380),
                "down": (640, 380),
                "down_left": (400, 380),
            },
        )
        self.assertEqual(len(observer_calls), 18)
        self.assertTrue(all(hint is not None for hint in observer_calls))
        targets = {(round(s.target_x), round(s.target_y)) for s in result.samples}
        self.assertEqual(len(targets), 9)
        for expected in (
            (640, 300),
            (640, 234),
            (772, 234),
            (772, 300),
            (508, 300),
            (508, 234),
            (640, 344),
            (772, 344),
            (508, 344),
        ):
            self.assertTrue(
                any(
                    abs(sample_x - expected[0]) <= 6 and abs(sample_y - expected[1]) <= 6
                    for sample_x, sample_y in targets
                ),
                (expected, targets),
            )
        self.assertTrue(
            all(400 <= s.target_x <= 880 and 180 <= s.target_y <= 380 for s in result.samples)
        )

    def test_auto_range_gain_mismatch_cancels_instead_of_accepting_drifted_anchor(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        x, y = 640.0, 300.0

        def move(_controller, dx, dy, humanize=False):
            nonlocal x, y
            # An inconsistent, much larger real response: the sweep reaches
            # the fake boundary, but the default navigation gain overshoots
            # and oscillates instead of returning to the anchor.
            x = max(400.0, min(880.0, x + dx / 0.2))
            y = max(180.0, min(380.0, y + dy / 0.2))
            return True

        class FakeObserverTracker:
            def __init__(self, detector, **kwargs) -> None:
                self.samples = ()

            def observe(self, frame, *, hint_xy=None):
                return None

        rt = SimpleNamespace(
            stopped=False,
            controller=object(),
            capture_vertical_scale=1.0,
            capture=lambda: frame,
            sleep=lambda _seconds: None,
            log=lambda *a, **kw: None,
        )
        with (
            patch.object(diagnostic_mod, "set_left_hold"),
            patch.object(diagnostic_mod, "BobberReticleMotionTracker", FakeObserverTracker),
            patch.object(diagnostic_mod, "relative_camera", side_effect=move),
            patch.object(
                diagnostic_mod,
                "detect_runtime_reticle",
                side_effect=lambda *a, **kw: cv_mod.CastReticle("miss", x, y, 0.9, 0.4, 8, 50),
            ),
            patch.object(diagnostic_mod, "_execute_cancel_pull"),
        ):
            result = diagnostic_mod.run_input_mapping_diagnostic(
                rt,
                SimpleNamespace(release=lambda: None, check=lambda: None),
                SimpleNamespace(detect_cast_reticle=lambda *a, **kw: None),
                auto_range=True,
                step_px=80,
            )
        self.assertTrue(result.cancelled)
        self.assertEqual(result.reason, "range_return_not_converged")
        self.assertIsNone(result.range_anchor)
        self.assertEqual(result.samples, ())

    def test_auto_range_accepts_visible_boundary_when_top_hud_hides_reticle(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        x, y = 640.0, 300.0

        def move(_controller, dx, dy, humanize=False):
            nonlocal x, y
            x = max(400.0, min(880.0, x + dx / 3.2))
            y = max(60.0, min(380.0, y + dy / 3.2))
            return True

        def detect(*_args, **_kwargs):
            if y < 90.0:
                return None
            return cv_mod.CastReticle("miss", x, y, 0.9, 0.4, 8, 50)

        class FakeObserverTracker:
            def __init__(self, detector, **kwargs) -> None:
                self.samples = ()

            def observe(self, frame, *, hint_xy=None):
                return None

        rt = SimpleNamespace(
            stopped=False,
            controller=object(),
            capture_vertical_scale=1.0,
            capture=lambda: frame,
            sleep=lambda _seconds: None,
            log=lambda *a, **kw: None,
        )
        with (
            patch.object(diagnostic_mod, "set_left_hold"),
            patch.object(diagnostic_mod, "BobberReticleMotionTracker", FakeObserverTracker),
            patch.object(diagnostic_mod, "relative_camera", side_effect=move),
            patch.object(diagnostic_mod, "detect_runtime_reticle", side_effect=detect),
            patch.object(diagnostic_mod, "_execute_cancel_pull"),
        ):
            result = diagnostic_mod.run_input_mapping_diagnostic(
                rt,
                SimpleNamespace(release=lambda: None, check=lambda: None),
                SimpleNamespace(detect_cast_reticle=lambda *a, **kw: None),
                auto_range=True,
                step_px=80,
            )
        self.assertFalse(result.cancelled, f"{result.reason} {result.range_endpoints}")
        self.assertTrue(result.samples)
        up = next(point for point in result.range_endpoints if point[0] == "up")
        self.assertLessEqual(up[2], 190.0)

    def test_auto_range_accepts_right_visible_edge_for_non_reference_content_sizes(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        x, y = 640.0, 300.0

        def move(_controller, dx, dy, humanize=False):
            nonlocal x, y
            x = max(400.0, min(1245.0, x + dx * 145.0 / 300.0))
            y = max(180.0, min(380.0, y + dy * 145.0 / 300.0))
            return True

        def detect(*_args, **_kwargs):
            # Simulate the right HUD hiding the reticle after it reaches the
            # normalized-frame right edge.  content_size is intentionally the
            # original (pre-normalization) size.
            if y > 200.0 and x > 1240.0:
                return None
            return cv_mod.CastReticle("miss", x, y, 0.9, 0.4, 8, 50)

        class FakeObserverTracker:
            def __init__(self, detector, **kwargs) -> None:
                self.samples = ()

            def observe(self, frame, *, hint_xy=None):
                return None

        for content_size in ((1920, 1080), (1920, 1200), (1280, 800)):
            with self.subTest(content_size=content_size):
                x, y = 640.0, 300.0

                class FakeRuntime:
                    def __init__(self) -> None:
                        self.stopped = False
                        self.controller = object()
                        self.capture_vertical_scale = 1.0
                        self.frame_viewport = None
                        self.sleep = lambda _seconds: None
                        self.log = lambda *a, **kw: None

                    def capture(self):
                        self.frame_viewport = SimpleNamespace(content_size=content_size)
                        return frame

                with (
                    patch.object(diagnostic_mod, "set_left_hold"),
                    patch.object(
                        diagnostic_mod,
                        "BobberReticleMotionTracker",
                        FakeObserverTracker,
                    ),
                    patch.object(diagnostic_mod, "relative_camera", side_effect=move),
                    patch.object(diagnostic_mod, "detect_runtime_reticle", side_effect=detect),
                    patch.object(diagnostic_mod, "_execute_cancel_pull"),
                ):
                    result = diagnostic_mod.run_input_mapping_diagnostic(
                        FakeRuntime(),
                        SimpleNamespace(release=lambda: None, check=lambda: None),
                        SimpleNamespace(detect_cast_reticle=lambda *a, **kw: None),
                        auto_range=True,
                        step_px=80,
                    )
                self.assertFalse(
                    result.cancelled,
                    f"{content_size}: {result.reason} {result.range_endpoints}",
                )
                right = next(
                    point for point in result.range_endpoints if point[0] == "right"
                )
                self.assertGreaterEqual(right[1], 1200.0)

    def test_auto_range_iteration_exhaustion_is_not_a_boundary(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        x, y = 640.0, 300.0

        def move(_controller, dx, dy, humanize=False):
            nonlocal x, y
            # Extreme gain: 180 counts only moves 3.6 px, so even the extended
            # 40-iteration cap does not reach the 240 px lateral fan edge.
            x = max(400.0, min(880.0, x + dx / 50.0))
            y = max(-100000.0, min(380.0, y + dy / 50.0))
            return True

        class FakeObserverTracker:
            def __init__(self, detector, **kwargs) -> None:
                self.samples = ()

            def observe(self, frame, *, hint_xy=None):
                return None

        rt = SimpleNamespace(
            stopped=False,
            controller=object(),
            capture_vertical_scale=1.0,
            capture=lambda: frame,
            sleep=lambda _seconds: None,
            log=lambda *a, **kw: None,
        )
        with (
            patch.object(diagnostic_mod, "set_left_hold"),
            patch.object(diagnostic_mod, "BobberReticleMotionTracker", FakeObserverTracker),
            patch.object(diagnostic_mod, "relative_camera", side_effect=move),
            patch.object(
                diagnostic_mod,
                "detect_runtime_reticle",
                side_effect=lambda *a, **kw: cv_mod.CastReticle("miss", x, y, 0.9, 0.4, 8, 50),
            ),
            patch.object(diagnostic_mod, "_execute_cancel_pull"),
        ):
            result = diagnostic_mod.run_input_mapping_diagnostic(
                rt,
                SimpleNamespace(release=lambda: None, check=lambda: None),
                SimpleNamespace(detect_cast_reticle=lambda *a, **kw: None),
                auto_range=True,
                step_px=80,
            )
        self.assertTrue(result.cancelled)
        self.assertEqual(result.reason, "range_boundary_not_found")
        self.assertIsNone(result.range_anchor)
        self.assertEqual(result.samples, ())

    def test_auto_range_stops_when_reticle_slides_along_the_boundary(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        x, y = 640.0, 300.0

        def move(_controller, dx, dy, humanize=False):
            nonlocal x, y
            if abs(dx) > 8192 or abs(dy) > 300:
                return False
            x = max(400.0, min(880.0, x + dx / 3.2))
            y += dy / 3.2
            if dx < 0 and x <= 400.0:
                # The game clamps at the left reachable boundary and keeps
                # sliding upward instead of stopping.  Total movement remains
                # above the old 3px threshold until the iteration cap.
                y -= 4.0
            y = max(60.0, min(380.0, y))
            return True

        def detect(*_args, **_kwargs):
            return cv_mod.CastReticle("miss", x, y, 0.9, 0.4, 8, 50)

        class FakeObserverTracker:
            def __init__(self, detector, **kwargs) -> None:
                self.samples = ()

            def observe(self, frame, *, hint_xy=None):
                return None

        rt = SimpleNamespace(
            stopped=False,
            controller=object(),
            capture_vertical_scale=1.0,
            capture=lambda: frame,
            sleep=lambda _seconds: None,
            log=lambda *a, **kw: None,
        )
        with (
            patch.object(diagnostic_mod, "set_left_hold"),
            patch.object(diagnostic_mod, "BobberReticleMotionTracker", FakeObserverTracker),
            patch.object(diagnostic_mod, "relative_camera", side_effect=move),
            patch.object(diagnostic_mod, "detect_runtime_reticle", side_effect=detect),
            patch.object(diagnostic_mod, "_execute_cancel_pull"),
        ):
            result = diagnostic_mod.run_input_mapping_diagnostic(
                rt,
                SimpleNamespace(release=lambda: None, check=lambda: None),
                SimpleNamespace(detect_cast_reticle=lambda *a, **kw: detect()),
                auto_range=True,
                step_px=80,
            )
        self.assertFalse(result.cancelled, f"{result.reason} {result.range_endpoints}")
        left = next(point for point in result.range_endpoints if point[0] == "left")
        self.assertEqual(round(left[1]), 400)
        self.assertGreater(left[2], 250.0)

    def test_red_anchor_is_accepted_for_calibration(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        x = 569.0
        moves: list[tuple[int, int]] = []

        def move(_controller, dx, dy, humanize=False):
            nonlocal x
            moves.append((dx, dy))
            x += dx / 3.2
            return True

        def detect(*_args, **_kwargs):
            state = "red" if x < 620.0 else "miss"
            return cv_mod.CastReticle(state, x, 300, 0.9, 0.4, 8, 50)

        rt = SimpleNamespace(
            stopped=False,
            controller=object(),
            capture_vertical_scale=1.0,
            capture=lambda: frame,
            sleep=lambda _seconds: None,
            log=lambda *a, **kw: None,
        )
        with (
            patch.object(diagnostic_mod, "set_left_hold"),
            patch.object(diagnostic_mod, "relative_camera", side_effect=move),
            patch.object(diagnostic_mod, "detect_runtime_reticle", side_effect=detect),
            patch.object(diagnostic_mod, "_execute_cancel_pull"),
        ):
            result = diagnostic_mod.run_input_mapping_diagnostic(
                rt,
                SimpleNamespace(release=lambda: None, check=lambda: None),
                SimpleNamespace(detect_cast_reticle=lambda *a, **kw: detect()),
                target_points=((640, 300),),
                ocean_side="right",
                step_px=20,
            )
        self.assertFalse(result.cancelled)
        self.assertTrue(moves)
        self.assertGreater(moves[0][0], 0)
        self.assertTrue(result.samples)

    def test_small_probe_retries_with_larger_step_for_high_gain(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        x, y = 640.0, 300.0

        def move(_controller, dx, dy, humanize=False):
            nonlocal x, y
            x += dx / 40.0
            y += dy / 40.0
            return True

        def detect(*_args, **_kwargs):
            return cv_mod.CastReticle("miss", x, y, 0.9, 0.4, 8, 50)

        rt = SimpleNamespace(
            stopped=False,
            controller=object(),
            capture_vertical_scale=1.0,
            capture=lambda: frame,
            sleep=lambda _seconds: None,
            log=lambda *a, **kw: None,
        )
        with (
            patch.object(diagnostic_mod, "set_left_hold"),
            patch.object(diagnostic_mod, "relative_camera", side_effect=move),
            patch.object(diagnostic_mod, "detect_runtime_reticle", side_effect=detect),
            patch.object(diagnostic_mod, "_execute_cancel_pull"),
        ):
            result = diagnostic_mod.run_input_mapping_diagnostic(
                rt,
                SimpleNamespace(release=lambda: None, check=lambda: None),
                SimpleNamespace(detect_cast_reticle=lambda *a, **kw: detect()),
                target_points=((640, 300),),
                ocean_side="right",
                step_px=80,
            )
        self.assertFalse(result.cancelled)
        self.assertAlmostEqual(result.global_gain_x or 0.0, 40.0, places=3)
        self.assertAlmostEqual(result.global_gain_y or 0.0, 40.0, places=3)
        self.assertTrue(any(sample.sent_dx == 160 for sample in result.samples))

    def test_missing_initial_reticle_searches_toward_ocean(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        x = 569.0
        moves: list[tuple[int, int]] = []

        def move(_controller, dx, dy, humanize=False):
            nonlocal x
            moves.append((dx, dy))
            x += dx / 3.2
            return True

        def detect(*_args, **_kwargs):
            if x < 620.0:
                return None
            return cv_mod.CastReticle("miss", x, 300, 0.9, 0.4, 8, 50)

        rt = SimpleNamespace(
            stopped=False,
            controller=object(),
            capture_vertical_scale=1.0,
            capture=lambda: frame,
            sleep=lambda _seconds: None,
            log=lambda *a, **kw: None,
        )
        with (
            patch.object(diagnostic_mod, "set_left_hold"),
            patch.object(diagnostic_mod, "relative_camera", side_effect=move),
            patch.object(diagnostic_mod, "detect_runtime_reticle", side_effect=detect),
            patch.object(diagnostic_mod, "_execute_cancel_pull"),
        ):
            result = diagnostic_mod.run_input_mapping_diagnostic(
                rt,
                SimpleNamespace(release=lambda: None, check=lambda: None),
                SimpleNamespace(detect_cast_reticle=lambda *a, **kw: detect()),
                target_points=((640, 300),),
                ocean_side="right",
                step_px=20,
            )
        self.assertFalse(result.cancelled)
        self.assertTrue(moves)
        self.assertGreater(moves[0][0], 0)
        self.assertTrue(result.samples)

    def test_pond_missing_initial_reticle_searches_for_visible_surface(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        x = 600.0
        moves: list[tuple[int, int]] = []

        def move(_controller, dx, dy, humanize=False):
            nonlocal x
            moves.append((dx, dy))
            x += dx / 3.2
            return True

        def detect(*_args, **_kwargs):
            if x >= 400.0:
                return None
            return cv_mod.CastReticle("miss", x, 300, 0.9, 0.4, 8, 50)

        rt = SimpleNamespace(
            stopped=False,
            controller=object(),
            capture_vertical_scale=1.0,
            capture=lambda: frame,
            sleep=lambda _seconds: None,
            log=lambda *a, **kw: None,
        )
        with (
            patch.object(diagnostic_mod, "set_left_hold"),
            patch.object(diagnostic_mod, "relative_camera", side_effect=move),
            patch.object(diagnostic_mod, "detect_runtime_reticle", side_effect=detect),
            patch.object(diagnostic_mod, "_execute_cancel_pull"),
        ):
            result = diagnostic_mod.run_input_mapping_diagnostic(
                rt,
                SimpleNamespace(release=lambda: None, check=lambda: None),
                SimpleNamespace(detect_cast_reticle=lambda *a, **kw: detect()),
                target_points=((300, 300),),
                calibration_mode="pond",
                step_px=20,
            )
        self.assertFalse(result.cancelled, result.reason)
        self.assertTrue(moves)
        self.assertLess(moves[0][0], 0)
        self.assertTrue(result.samples)

    def test_recovery_search_recovers_from_camouflaged_reticle(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        x = 500.0
        started = False

        def move(_controller, dx, dy, humanize=False):
            nonlocal x, started
            if dx > 0:
                started = True
            x += dx / 3.2
            return True

        def detect(*_args, **_kwargs):
            if started and x >= 400.0:
                return None
            return cv_mod.CastReticle("miss", x, 300, 0.9, 0.4, 8, 50)

        rt = SimpleNamespace(
            stopped=False,
            controller=object(),
            capture_vertical_scale=1.0,
            capture=lambda: frame,
            sleep=lambda _seconds: None,
            log=lambda *a, **kw: None,
        )
        with (
            patch.object(diagnostic_mod, "set_left_hold"),
            patch.object(diagnostic_mod, "relative_camera", side_effect=move),
            patch.object(diagnostic_mod, "detect_runtime_reticle", side_effect=detect),
            patch.object(diagnostic_mod, "_execute_cancel_pull"),
        ):
            result = diagnostic_mod.run_input_mapping_diagnostic(
                rt,
                SimpleNamespace(release=lambda: None, check=lambda: None),
                SimpleNamespace(detect_cast_reticle=lambda *a, **kw: detect()),
                target_points=((700, 300), (300, 300)),
                step_px=20,
            )
        self.assertFalse(result.cancelled, result.reason)
        self.assertTrue(result.samples)

    def test_local_points_drop_out_of_range_axes(self) -> None:
        samples = (
            diagnostic_mod.MappingSample(100, 100, 80, 0, 10.0, 0.0, 6.0, None),
            diagnostic_mod.MappingSample(100, 100, 0, 80, 0.0, 5.0, None, 60.0),
            diagnostic_mod.MappingSample(200, 200, 80, 0, 10.0, 0.0, 6.0, None),
            diagnostic_mod.MappingSample(200, 200, 0, 80, 0.0, 5.0, None, 2.0),
        )
        points = diagnostic_mod.build_local_points(samples)
        self.assertEqual([(p.x, p.y) for p in points], [(200.0, 200.0)])
        self.assertEqual((points[0].mouse_per_screen_px_y), 2.0)

    def test_transient_reticle_miss_is_retried(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        x = 500.0
        missed_once = False

        def move(_controller, dx, dy, humanize=False):
            nonlocal x
            x += dx / 3.2
            return True

        def detect(*_args, **_kwargs):
            nonlocal missed_once
            if x > 550.0 and not missed_once:
                missed_once = True
                return None
            return cv_mod.CastReticle("miss", x, 300, 0.9, 0.4, 8, 50)

        rt = SimpleNamespace(
            stopped=False,
            controller=object(),
            capture_vertical_scale=1.0,
            capture=lambda: frame,
            sleep=lambda _seconds: None,
            log=lambda *a, **kw: None,
        )
        with (
            patch.object(diagnostic_mod, "set_left_hold"),
            patch.object(diagnostic_mod, "relative_camera", side_effect=move),
            patch.object(diagnostic_mod, "detect_runtime_reticle", side_effect=detect),
            patch.object(diagnostic_mod, "_execute_cancel_pull"),
        ):
            result = diagnostic_mod.run_input_mapping_diagnostic(
                rt,
                SimpleNamespace(release=lambda: None, check=lambda: None),
                SimpleNamespace(detect_cast_reticle=lambda *a, **kw: detect()),
                target_points=((640, 300),),
                step_px=20,
            )
        self.assertFalse(result.cancelled, result.reason)
        self.assertTrue(missed_once)
        self.assertTrue(result.samples)

    def test_undetectable_target_is_skipped_but_keeps_samples(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        x = 500.0

        def move(_controller, dx, dy, humanize=False):
            nonlocal x
            x += dx / 3.2
            return True

        def detect(*_args, **_kwargs):
            if x > 700.0:
                return None
            return cv_mod.CastReticle("miss", x, 300, 0.9, 0.4, 8, 50)

        rt = SimpleNamespace(
            stopped=False,
            controller=object(),
            capture_vertical_scale=1.0,
            capture=lambda: frame,
            sleep=lambda _seconds: None,
            log=lambda *a, **kw: None,
        )
        with (
            patch.object(diagnostic_mod, "set_left_hold"),
            patch.object(diagnostic_mod, "relative_camera", side_effect=move),
            patch.object(diagnostic_mod, "detect_runtime_reticle", side_effect=detect),
            patch.object(diagnostic_mod, "_execute_cancel_pull"),
        ):
            result = diagnostic_mod.run_input_mapping_diagnostic(
                rt,
                SimpleNamespace(release=lambda: None, check=lambda: None),
                SimpleNamespace(detect_cast_reticle=lambda *a, **kw: detect()),
                target_points=((500, 300), (800, 300)),
                step_px=20,
            )
        self.assertFalse(result.cancelled)
        self.assertGreaterEqual(len(result.samples), 3)

    def test_recovery_input_failure_cancels_instead_of_partial_save(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        x = 500.0

        def move(_controller, dx, dy, humanize=False):
            nonlocal x
            if dx < 0:
                return False
            x += dx / 3.2
            return True

        def detect(*_args, **_kwargs):
            if x > 550.0:
                return None
            return cv_mod.CastReticle("miss", x, 300, 0.9, 0.4, 8, 50)

        rt = SimpleNamespace(
            stopped=False,
            controller=object(),
            capture_vertical_scale=1.0,
            capture=lambda: frame,
            sleep=lambda _seconds: None,
            log=lambda *a, **kw: None,
        )
        with (
            patch.object(diagnostic_mod, "set_left_hold"),
            patch.object(diagnostic_mod, "relative_camera", side_effect=move),
            patch.object(diagnostic_mod, "detect_runtime_reticle", side_effect=detect),
            patch.object(diagnostic_mod, "_execute_cancel_pull"),
        ):
            result = diagnostic_mod.run_input_mapping_diagnostic(
                rt,
                SimpleNamespace(release=lambda: None, check=lambda: None),
                SimpleNamespace(detect_cast_reticle=lambda *a, **kw: detect()),
                target_points=((640, 300),),
                step_px=20,
            )
        self.assertTrue(result.cancelled)
        self.assertEqual(result.reason, "input_lost")

    def test_stop_during_reticle_retry_cancels(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        x = 500.0
        stop_on_sleep = False

        class FakeRuntime:
            stopped = False
            controller = object()
            capture_vertical_scale = 1.0

            def capture(self):
                return frame

            def sleep(self, _seconds: float) -> None:
                if stop_on_sleep:
                    self.stopped = True

            def log(self, *args, **kwargs) -> None:
                pass

        rt = FakeRuntime()

        def move(_controller, dx, dy, humanize=False):
            nonlocal x, stop_on_sleep
            x += dx / 3.2
            if x > 550.0:
                stop_on_sleep = True
            return True

        def detect(*_args, **_kwargs):
            if x > 550.0:
                return None
            return cv_mod.CastReticle("miss", x, 300, 0.9, 0.4, 8, 50)

        with (
            patch.object(diagnostic_mod, "set_left_hold"),
            patch.object(diagnostic_mod, "relative_camera", side_effect=move),
            patch.object(diagnostic_mod, "detect_runtime_reticle", side_effect=detect),
            patch.object(diagnostic_mod, "_execute_cancel_pull") as cancel,
        ):
            result = diagnostic_mod.run_input_mapping_diagnostic(
                rt,
                SimpleNamespace(release=lambda: None, check=lambda: None),
                SimpleNamespace(detect_cast_reticle=lambda *a, **kw: detect()),
                target_points=((640, 300),),
                step_px=20,
            )
        self.assertTrue(result.cancelled)
        self.assertEqual(result.reason, "stopped")
        cancel.assert_not_called()

    def test_focus_loss_cancels_and_skips_cancel_pull(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        checks = 0

        class FakeRuntime:
            stopped = False
            capture_vertical_scale = 1.0

            def capture(self):
                return frame

            def sleep(self, _seconds: float) -> None:
                pass

            def log(self, *args, **kwargs) -> None:
                pass

        def check() -> None:
            nonlocal checks
            checks += 1
            if checks >= 2:
                raise RuntimeError("focus lost")

        adapter = SimpleNamespace(
            release=lambda: None,
            check=check,
            buttons={0},
        )
        with (
            patch.object(diagnostic_mod, "set_left_hold", return_value=True) as hold,
            patch.object(diagnostic_mod, "detect_runtime_reticle", return_value=None),
            patch.object(diagnostic_mod, "_execute_cancel_pull") as cancel,
        ):
            result = diagnostic_mod.run_input_mapping_diagnostic(
                FakeRuntime(),
                adapter,
                SimpleNamespace(detect_cast_reticle=lambda *a, **kw: None),
                target_points=((640, 300),),
            )
        self.assertTrue(result.cancelled)
        self.assertEqual(result.reason, "input_lost")
        cancel.assert_not_called()
        self.assertTrue(any(call.args[1] is False for call in hold.call_args_list))

    def test_unexpected_exception_releases_without_cancel_pull(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)

        class FakeRuntime:
            stopped = False
            capture_vertical_scale = 1.0

            def capture(self):
                return frame

            def sleep(self, _seconds: float) -> None:
                pass

            def log(self, *args, **kwargs) -> None:
                pass

        adapter = SimpleNamespace(
            release=lambda: None,
            check=lambda: None,
            buttons={0},
        )
        with (
            patch.object(diagnostic_mod, "set_left_hold", return_value=True) as hold,
            patch.object(
                diagnostic_mod,
                "detect_runtime_reticle",
                side_effect=RuntimeError("unexpected"),
            ),
            patch.object(diagnostic_mod, "_execute_cancel_pull") as cancel,
        ):
            with self.assertRaises(RuntimeError):
                diagnostic_mod.run_input_mapping_diagnostic(
                    FakeRuntime(),
                    adapter,
                    SimpleNamespace(detect_cast_reticle=lambda *a, **kw: None),
                    target_points=((640, 300),),
                )
        cancel.assert_not_called()
        self.assertTrue(any(call.args[1] is False for call in hold.call_args_list))

    def test_unconverged_target_samples_at_actual_reticle_position(self) -> None:
        ret = cv_mod.CastReticle("miss", 500, 300, 0.9, 0.4, 8, 50)
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        rt = SimpleNamespace(
            stopped=False,
            controller=object(),
            capture_vertical_scale=1.0,
            capture=lambda: frame,
            sleep=lambda _seconds: None,
            log=lambda *a, **kw: None,
        )
        with (
            patch.object(diagnostic_mod, "set_left_hold"),
            patch.object(diagnostic_mod, "relative_camera", return_value=True),
            patch.object(diagnostic_mod, "detect_runtime_reticle", return_value=ret),
            patch.object(diagnostic_mod, "_execute_cancel_pull"),
        ):
            result = diagnostic_mod.run_input_mapping_diagnostic(
                rt,
                SimpleNamespace(release=lambda: None, check=lambda: None),
                SimpleNamespace(detect_cast_reticle=lambda *a, **kw: ret),
                target_points=((640, 420),),
                step_px=20,
            )
        self.assertFalse(result.cancelled)
        self.assertTrue(result.samples)
        self.assertTrue(all(s.target_x == 500 and s.target_y == 300 for s in result.samples))

    def test_diagnostic_uses_safe_cancel_and_releases_button(self) -> None:
        ret = cv_mod.CastReticle("miss", 640, 420, 0.9, 0.4, 8, 50)
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        rt = SimpleNamespace(
            stopped=False,
            controller=object(),
            capture_vertical_scale=1.0,
            capture=lambda: frame,
            sleep=lambda _seconds: None,
            log=lambda *a, **kw: None,
        )
        adapter = SimpleNamespace(release=lambda: None, check=lambda: None)
        with (
            patch.object(diagnostic_mod, "set_left_hold") as hold,
            patch.object(diagnostic_mod, "relative_camera", return_value=True),
            patch.object(diagnostic_mod, "detect_runtime_reticle", return_value=ret),
            patch.object(diagnostic_mod, "_execute_cancel_pull") as cancel,
        ):
            result = diagnostic_mod.run_input_mapping_diagnostic(
                rt,
                adapter,
                SimpleNamespace(detect_cast_reticle=lambda *a, **kw: ret),
                target_points=((640, 420),),
                step_px=20,
            )
        self.assertFalse(result.cancelled)
        cancel.assert_called_once()
        self.assertEqual(hold.call_args_list[0].args[1], True)
        self.assertEqual(hold.call_args_list[-1].args[1], False)


class BobberReticleMotionTests(TestCase):
    def test_independent_detector_and_motion_tracker(self) -> None:
        import cv2

        template = cv2.imdecode(
            np.fromfile(str(app_root() / "resource" / "image" / "fishing" / "cast_bobber_miss.png"), dtype=np.uint8),
            cv2.IMREAD_GRAYSCALE,
        )
        self.assertIsNotNone(template)
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        frame[400:436, 600:630] = template[:, :, None]
        detector = bobber_mod.BobberReticleDetector()
        tracker = bobber_mod.BobberReticleMotionTracker(detector, time_fn=lambda: 1.0)
        first = tracker.observe(frame)
        self.assertIsNotNone(first)
        self.assertAlmostEqual(first.x, 615.0, delta=2.0)  # type: ignore[union-attr]
        self.assertAlmostEqual(first.y, 418.0, delta=2.0)  # type: ignore[union-attr]
        frame2 = np.zeros_like(frame)
        frame2[400:436, 625:655] = template[:, :, None]
        second = tracker.observe(frame2)
        self.assertIsNotNone(second)
        self.assertGreater(second.dx, 15.0)  # type: ignore[union-attr]
        self.assertEqual(len(tracker.samples), 2)

    def test_external_reticle_hint_is_forwarded_to_detector(self) -> None:
        calls: list[tuple[int, int] | None] = []

        class Detector:
            def detect(self, frame, *, hint_xy=None):
                calls.append(hint_xy)
                return bobber_mod.BobberReticleObservation(300.0, 200.0, 0.9, 1.0)

        tracker = bobber_mod.BobberReticleMotionTracker(
            Detector(), time_fn=lambda: 1.0,  # type: ignore[arg-type]
        )
        sample = tracker.observe(np.zeros((720, 1280, 3), dtype=np.uint8), hint_xy=(280, 190))
        self.assertIsNotNone(sample)
        self.assertEqual(calls, [(280, 190)])


class _CalibrationRuntime:
    stopped = False

    def __init__(self) -> None:
        self.frame_viewport = None
        self.logs: list[tuple[str, bool]] = []

    def capture(self):
        self.frame_viewport = SimpleNamespace(content_size=(1280, 720))
        return np.zeros((720, 1280, 3), dtype=np.uint8)

    def log(self, message, *args, **kwargs) -> None:
        self.logs.append((str(message), bool(kwargs.get("detail", False))))

    def calibrate(self, **kwargs):
        return action_mod.run_cast_aim_calibration(
            self, SimpleNamespace(), SimpleNamespace(), SimpleNamespace(), **kwargs,
        )


_LOCAL_POINTS = (
    LocalGainPoint(640, 420, 4.0, 4.0),
    LocalGainPoint(700, 420, 4.0, 4.0),
)


@pytest.fixture
def calibration(tmp_path, monkeypatch):
    monkeypatch.setenv("OBSYC_DATA_DIR", str(tmp_path))
    result = diagnostic_mod.MappingDiagnosticResult(
        samples=(diagnostic_mod.MappingSample(640, 420, 80, 0, 20, 0, 4.0, 4.0),),
        points=(),
        global_gain_x=5.0,
        global_gain_y=5.5,
        needs_local=False,
        cancelled=False,
    )
    with (
        patch.object(action_mod, "ensure_fishing_rod_equipped", return_value=True),
        patch.object(action_mod, "pitch_to_top_down") as pitch,
        patch.object(action_mod, "run_input_mapping_diagnostic", return_value=result) as diagnostic,
    ):
        yield _CalibrationRuntime(), CastAimGainStore("coastal", (1280, 720)), diagnostic, pitch


def test_calibration_locks_top_down_before_measuring(calibration) -> None:
    runtime, _, diagnostic, pitch = calibration
    events = []
    pitch.side_effect = lambda *a, **kw: events.append("pitch")

    def measure(*args, **kwargs):
        events.append("diagnostic")
        return diagnostic.return_value

    diagnostic.side_effect = measure
    runtime.calibrate(mode="coastal")
    assert events == ["pitch", "diagnostic"]


def test_failure_message_reports_valid_axis_counts(calibration) -> None:
    runtime, _, diagnostic, _ = calibration
    diagnostic.return_value = replace(
        diagnostic.return_value,
        samples=(diagnostic_mod.MappingSample(500, 300, 80, 0, 20, 0, 4.0, None),),
        global_gain_x=None,
        global_gain_y=None,
    )
    assert not runtime.calibrate(mode="coastal").succeeded
    assert any("有效样本 X=1，Y=0" in message for message, detail in runtime.logs if not detail)


def test_existing_cache_skips_calibration_and_seeds_tracker(calibration) -> None:
    runtime, store, diagnostic, _ = calibration
    assert store.save((4.2, 4.4))
    tracker = cv_mod.CoastalAdaptiveTracker()
    run = runtime.calibrate(mode="coastal", tracker=tracker)
    assert run.skipped and run.succeeded
    assert run.result is None
    diagnostic.assert_not_called()
    assert tracker.reticle_gain == (4.2, 4.4)


def test_reset_reticle_gain_clears_overshoot_streak() -> None:
    tracker = cv_mod.CoastalAdaptiveTracker()
    tracker.record_flick_result(overshot=True)
    tracker.record_flick_result(overshot=True)
    assert tracker.flick_overran
    tracker.reset_reticle_gain()
    assert not tracker.flick_overran
    assert tracker.allow_flick()


@pytest.mark.parametrize("cache", ["partial", "force-existing", "empty"])
def test_recalibration_replaces_cached_gain(calibration, cache) -> None:
    runtime, store, diagnostic, _ = calibration
    if cache == "partial":
        assert store.save((5.0, 4.4), observed=(True, False))
    elif cache == "force-existing":
        assert store.save((4.2, 4.4))
    else:
        store.path.parent.mkdir(parents=True, exist_ok=True)
        store.path.write_text("", encoding="utf-8")

    run = runtime.calibrate(mode="coastal", force=cache == "force-existing")
    diagnostic.assert_called_once()
    assert not run.skipped
    assert run.succeeded
    assert store.load() == (5.0, 5.5)


@pytest.mark.parametrize("locked", [False, True], ids=["removed", "locked"])
def test_force_recalibration_disables_stale_local_table(calibration, locked) -> None:
    runtime, store, _, _ = calibration
    assert store.save((4.2, 4.4))
    local_path = store.path.with_name(f"local-{store.path.name}")
    table = CastAimLocalGainTable("coastal", (1280, 720), path=local_path)
    assert table.save(_LOCAL_POINTS)
    with ExitStack() as stack:
        if locked:
            stack.enter_context(patch.object(Path, "unlink", side_effect=OSError("locked")))
        run = runtime.calibrate(mode="coastal", force=True)
    assert run.succeeded
    assert local_path.exists() == locked
    state = store.load_state()
    assert state is not None and not state.needs_local
    if locked:
        assert any("已禁用局部表" in message for message, _ in runtime.logs)


@pytest.mark.parametrize(("cancelled", "reason", "hints"), [
    pytest.param(True, "reticle_not_found", ("初始连续找不到抛竿准星", "没有红色"), id="missing-reticle"),
    pytest.param(False, "", ("没有采集到有效样本", "确认准星可见"), id="no-samples"),
])
def test_calibration_failure_is_shown_to_user_with_reason(calibration, cancelled, reason, hints) -> None:
    runtime, _, diagnostic, _ = calibration
    diagnostic.return_value = replace(
        diagnostic.return_value,
        samples=(),
        global_gain_x=None,
        global_gain_y=None,
        cancelled=cancelled,
        reason=reason,
    )
    assert not runtime.calibrate(mode="pond").succeeded
    visible = [message for message, detail in runtime.logs if not detail]
    for hint in hints:
        assert any(hint in message for message in visible)


def test_cancelled_calibration_does_not_save_or_log_complete(calibration) -> None:
    runtime, store, diagnostic, _ = calibration
    diagnostic.return_value = replace(diagnostic.return_value, cancelled=True, reason="input_lost")
    assert not runtime.calibrate(mode="coastal").succeeded
    assert not store.path.exists()
    assert any("已取消" in message for message, _ in runtime.logs)
    assert not any("抛竿映射标定完成" in message for message, _ in runtime.logs)


@pytest.mark.parametrize("failed_store", [CastAimGainStore, CastAimLocalGainTable])
def test_cache_write_failure_never_enables_local_table(calibration, failed_store) -> None:
    runtime, store, diagnostic, _ = calibration
    diagnostic.return_value = replace(diagnostic.return_value, points=_LOCAL_POINTS, needs_local=True)
    with patch.object(failed_store, "save", return_value=False) as failed_write:
        run = runtime.calibrate(mode="coastal")
    failed_write.assert_called()
    assert not store.path.with_name(f"local-{store.path.name}").exists()
    if failed_store is CastAimGainStore:
        assert not run.succeeded
    else:
        assert run.succeeded
        state = store.load_state()
        assert state is not None and not state.needs_local


class IndependentCastAimEntryTests(TestCase):
    def test_finish_saves_only_observed_axis_to_new_cache(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        session = cv_mod.CoastalAdaptiveTracker()
        rt = SimpleNamespace(
            stopped=False,
            frame_viewport=SimpleNamespace(content_size=(1280, 720)),
            capture_vertical_scale=1.0,
            capture=lambda: frame,
            sleep=lambda _seconds: None,
            log=lambda *a, **kw: None,
        )

        with TemporaryDirectory() as tmp, patch.dict(os.environ, {"OBSYC_DATA_DIR": tmp}):
            store = CastAimGainStore("coastal", (1280, 720))
            session.start_aim_session(entry_mod._CastAimFlickAdapter(store))
            session.record_reticle_gain(4.2, 3.2, observed=(True, False))
            session.finish_flick(rt, cv_mod.AimResult("hit_cast", frame))
            state = store.load_state()
        self.assertIsNotNone(state)
        self.assertEqual((state.observed_x, state.observed_y), (True, False))  # type: ignore[union-attr]
        self.assertEqual(state.x, 4.2)  # type: ignore[union-attr]
        self.assertIsNone(state.y)  # type: ignore[union-attr]

    def test_direct_first_move_path_saves_observed_cache(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        target = cv_mod.FishShadow(900, 340, 400, 82, (880, 325, 40, 30), 180, False, "ai_fish")
        rt = SimpleNamespace(
            stopped=False,
            controller=object(),
            capture_vertical_scale=1.0,
            capture=lambda: frame,
            sleep=lambda _seconds: None,
            log=lambda *a, **kw: None,
            frame_viewport=SimpleNamespace(content_size=(1280, 720)),
        )
        session = cv_mod.CoastalAdaptiveTracker()
        session.record_reticle_gain(4.0, 4.0)
        calls = 0
        positions = iter((836, 880, 899))

        def detect(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                return cv_mod.CastReticle("miss", 500, 340, 0.9, 0.4, 8, 50)
            x = next(positions, None)
            if x is not None:
                return cv_mod.CastReticle("miss", x, 340, 0.9, 0.4, 8, 50)
            return cv_mod.CastReticle("hit", 900, 340, 0.95, 0.97, 0, 195)

        with TemporaryDirectory() as tmp, patch.dict(os.environ, {"OBSYC_DATA_DIR": tmp}):
            store = CastAimGainStore("coastal", (1280, 720))
            self.assertTrue(store.save((4.0, 4.0)))
            with (
                patch("obsyc.agent.navigation.controller.relative_camera", return_value=True),
                patch.object(fv_mod, "set_left_hold", return_value=True),
            ):
                result = entry_mod.aim_and_cast_reticle_v2(
                    rt,
                    SimpleNamespace(release=lambda: None, check=lambda: None),  # type: ignore[arg-type]
                    SimpleNamespace(detect_cast_reticle=detect),  # type: ignore[arg-type]
                    SimpleNamespace(tool_tab_ready=False),  # type: ignore[arg-type]
                    mode="strict",
                    initial_target=target,
                    ocean_side="right",
                    fish_detector=lambda _: [target],
                    direct_first_move=True,
                    predictive_lead=False,
                    verify_fish_before_release=False,
                    session_tracker=session,
                )
            self.assertEqual(result.status, "hit_cast")
            self.assertTrue(store.path.exists())
            self.assertIsNotNone(store.load_state())
            legacy_path = Path(tmp) / "config" / "flick_calibration" / "coastal-1280x720.json"
            self.assertFalse(legacy_path.exists())

    def test_legacy_flick_turn_leaves_no_learnable_sample_and_skips_cache_save(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        base = cv_mod.FishShadow(900, 340, 400, 82, (880, 325, 40, 30), 180, False, "ai_fish")
        positions = (900, 920, 940, 920, 900, 900)
        scans = 0
        detects = 0
        reticle_xs = (500, 836, 880, 899, 900, None)
        logs: list[str] = []

        def fish_detector(_frame):
            nonlocal scans
            x = positions[min(scans, len(positions) - 1)]
            scans += 1
            return [replace(base, cx=x, box=(x - 20, 325, 40, 30))]

        def detect(*_args, **_kwargs):
            nonlocal detects
            x = reticle_xs[min(detects, len(reticle_xs) - 1)]
            detects += 1
            if x is not None:
                return cv_mod.CastReticle("miss", x, 340, 0.9, 0.4, 8, 50)
            return cv_mod.CastReticle("hit", 900, 340, 0.95, 0.97, 0, 195)

        rt = SimpleNamespace(
            stopped=False,
            controller=object(),
            capture_vertical_scale=1.0,
            capture=lambda: frame,
            sleep=lambda _seconds: None,
            log=lambda *a, **kw: logs.append(str(a[0]) if a else ""),
            frame_viewport=SimpleNamespace(content_size=(1280, 720)),
        )
        with TemporaryDirectory() as tmp, patch.dict(os.environ, {"OBSYC_DATA_DIR": tmp}):
            tracker = cv_mod.CoastalAdaptiveTracker()
            tracker.begin_flick(rt, "coastal")  # type: ignore[arg-type]
            tracker.record_reticle_gain(4.0, 4.0)
            commit = Mock(return_value=[])
            tracker._flick_model.commit = commit  # type: ignore[method-assign]
            save = Mock(return_value=True)
            with (
                patch.object(cv_mod.FlickCalibration, "save", save),
                patch(
                    "obsyc.agent.task_control.task_time.monotonic",
                    side_effect=(i * 0.02 for i in range(100000)),
                ),
                patch("obsyc.agent.navigation.controller.relative_camera", return_value=True),
                patch.object(fv_mod, "set_left_hold", return_value=True),
            ):
                result = cv_mod.aim_and_cast_reticle(
                    rt,  # type: ignore[arg-type]
                    SimpleNamespace(release=lambda: None, check=lambda: None),
                    SimpleNamespace(detect_cast_reticle=detect),
                    SimpleNamespace(tool_tab_ready=False, rod_action_ready=False),
                    initial_target=base,
                    tracker=tracker,
                    ocean_side="right",
                    fish_detector=fish_detector,
                    direct_first_move=True,
                    verify_fish_before_release=True,
                    predictive_lead=False,
                )
                tracker.finish_flick(rt, result)  # type: ignore[arg-type]
                self.assertEqual(result.status, "hit_cast", "\n".join(logs))
                # A fish turn is not a dirty cast: it produces no learnable
                # sample, so learning stays clean and nothing is saved.  The
                # model commit still runs, but with an empty sample set.
                self.assertTrue(tracker.cast_learning_clean, "\n".join(logs))
                self.assertEqual(tracker.cast_learning_reason, "")
                commit.assert_called_once()
                committed_trial, committed_success = commit.call_args.args
                self.assertEqual(committed_trial.best, [None, None])
                self.assertTrue(committed_success)
                save.assert_not_called()
                legacy_path = Path(tmp) / "config" / "flick_calibration" / "coastal-1280x720.json"
                self.assertFalse(legacy_path.exists())

    def _run_adaptive_probe(
        self,
        *,
        tracker: cv_mod.CoastalAdaptiveTracker,
        confirm_effect,
        steering_effect,
        refresh_speeds: list[float],
        vx: float = 60.0,
        timeout_s: float = 8.0,
    ):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        fish = cv_mod.FishShadow(
            500.0, 300.0, 300, 80.0, (460, 260, 80, 80), 400.0, False, "ai_fish"
        )
        moving = replace(
            cv_mod._TrackedFish.from_live(fish, 0.0),
            vx=vx,
            vy=0.0,
            vel_samples=2,
        )
        ret = cv_mod.CastReticle("hit", 510, 300, 0.96, 0.96, 0, 180)
        clock = [0.0]
        logs: list[str] = []
        confirm_calls: list[tuple[object, cv_mod.CastReticle]] = []
        refresh_calls: list[float] = []
        steering_calls: list[dict[str, object]] = []
        speeds = list(refresh_speeds)

        def sleep(seconds: float) -> None:
            clock[0] += max(0.0, float(seconds))

        runtime = SimpleNamespace(
            stopped=False,
            controller=object(),
            capture_vertical_scale=1.0,
            capture=lambda: frame,
            sleep=sleep,
            find_text=lambda *a, **kw: None,
            log=lambda message, **kw: logs.append(str(message)),
        )
        adapter = SimpleNamespace(release=lambda: None, check=lambda: None)
        coastal = SimpleNamespace(detect_cast_reticle=lambda _frame, **_kw: ret)
        fishing = SimpleNamespace(tool_tab_ready=False, rod_action_ready=False)
        tracker.moving_speed_range = MovingSpeedRange()

        def confirm(*, ret, phase, **kwargs):
            confirm_calls.append((phase, ret))
            return confirm_effect(len(confirm_calls), phase, ret, kwargs)

        def refresh(phase, _ret, _fishes, now_t, **_kwargs):
            refresh_calls.append(now_t)
            speed = speeds[min(len(refresh_calls) - 1, len(speeds) - 1)]
            return cv_mod._ApproachTarget(
                target=replace(moving, vx=speed, vy=0.0, vel_samples=2)
            )

        def steering(phase, ret, _servo, **kwargs):
            steering_calls.append({"phase": phase, "ret": ret, **kwargs})
            return steering_effect(phase, ret, kwargs)

        with (
            patch.object(entry_mod._TrackedFish, "from_initial", return_value=moving),
            patch.object(entry_mod, "_confirm_verified_hit", side_effect=confirm),
            patch.object(entry_mod, "_refresh_phase_from_scan", side_effect=refresh),
            patch.object(entry_mod, "_compute_steering_step", side_effect=steering),
            patch.object(entry_mod._CastAimReticleServo, "calibrate"),
            patch("obsyc.agent.navigation.controller.relative_camera", return_value=True),
            patch.object(fv_mod, "set_left_hold", return_value=True),
            patch("obsyc.agent.task_control.task_time.monotonic", side_effect=lambda: clock[0]),
        ):
            result = entry_mod._aim_and_cast_reticle_v2_core(
                runtime,  # type: ignore[arg-type]
                adapter,  # type: ignore[arg-type]
                coastal,  # type: ignore[arg-type]
                fishing,  # type: ignore[arg-type]
                mode="strict",
                initial_target=fish,
                ocean_side="left",
                timeout_s=timeout_s,
                verify_fish_before_release=True,
                predictive_lead=True,
                tracker=tracker,
                adaptive_predict=True,
            )
        return result, confirm_calls, refresh_calls, steering_calls, logs

    def test_speed_mutation_during_probe_rolls_back_lead_and_suppresses_release(self) -> None:
        tracker = cv_mod.CoastalAdaptiveTracker()
        confirm_count = [0]
        steering_count = [0]
        leads: list[tuple[float, float]] = []

        def confirm_effect(call, phase, ret, kwargs):
            confirm_count[0] = call
            if call == 1:
                cleared = replace(phase.target, vx=0.0, vy=0.0, vel_samples=0)
                return cv_mod._RecheckContinue(
                    phase=cv_mod._ApproachTarget(target=cleared),
                    ret=ret,
                    now_t=float(kwargs["now_t"]),
                    sleep_s=None,
                    center_nudge_used=False,
                )
            return cv_mod._ExitHitLocked(
                ret=ret,
                aim_frame=np.zeros((720, 1280, 3), dtype=np.uint8),
                target=phase.target,
            )

        def steering_effect(phase, ret, kwargs):
            steering_count[0] += 1
            leads.append(kwargs["adaptive_lead"])
            if steering_count[0] == 1:
                self.assertTrue(tracker.lead_probe_in_progress)
                return cv_mod._SteeringMove(phase=phase, move=None, direct=False)
            if steering_count[0] == 2:
                self.assertTrue(tracker.lead_probe_in_progress)
                self.assertGreater(leads[-1][0], 0.0)
                tracker.note_adaptive_speed(90.0, task_time.monotonic())
                self.assertTrue(tracker.speed_mutation_detected)
                self.assertFalse(tracker.cast_learning_clean)
                return cv_mod._SteeringMove(phase=phase, move=None, direct=False)
            if steering_count[0] == 3:
                # The next frame must have rolled the probe back before its
                # release decision and must no longer steer with the old lead.
                self.assertFalse(tracker.lead_probe_in_progress)
                self.assertTrue(tracker.lead_probe_completed)
                self.assertEqual(confirm_count[0], 1)
                self.assertEqual(leads[-1], (0.0, 0.0))
                return cv_mod._SteeringMove(phase=phase, move=None, direct=False)
            self.fail("unexpected extra steering frame")

        result, confirm, refresh, steering, logs = self._run_adaptive_probe(
            tracker=tracker,
            confirm_effect=confirm_effect,
            steering_effect=steering_effect,
            refresh_speeds=[60.0],
            vx=60.0,
        )
        self.assertEqual(getattr(result, "status", None), "hit_cast")
        self.assertEqual(steering_count[0], 3)
        self.assertEqual(len(confirm), 2)
        self.assertEqual(len(refresh), 2)
        self.assertEqual(len(steering), 3)
        self.assertTrue(tracker.speed_mutation_detected)
        self.assertFalse(tracker.cast_learning_clean)
        self.assertEqual(tracker.cast_learning_reason, "鱼影速度突变")
        self.assertTrue(tracker.lead_probe_completed)
        self.assertFalse(tracker.lead_probe_in_progress)
        self.assertFalse(tracker.moving_speed_range.lead_max_known)
        self.assertTrue(any("先回退提前量" in message for message in logs))

    def test_handle_verified_hit_skips_center_nudge_for_direct_and_predict(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        fish = cv_mod.FishShadow(500, 300, 300, 80.0, (460, 260, 80, 80), 400.0, False, "ai_fish")
        ret = cv_mod.CastReticle("hit", 510, 300, 0.96, 0.96, 0, 180)
        base = cv_mod._TrackedFish.from_live(fish, 0.0)
        cases = (
            (0.0, 0, "direct"),
            (60.0, 1, "predict"),
        )
        for speed, vel_samples, expected_band in cases:
            # Both cases have moving_measured == False (vel_samples < 2), so
            # the old skip_center_nudge=moving_measured logic would have sent a
            # center nudge and forced a second verification round.
            tracked = replace(
                base, vx=speed, vy=0.0, vel_samples=vel_samples, last_seen_at=0.0,
            )
            speed_range = MovingSpeedRange()
            tracker = cv_mod.CoastalAdaptiveTracker()
            tracker.moving_speed_range = speed_range
            self.assertEqual(
                speed_range.adaptive_band(speed, 0.0, lead_enabled=True),
                expected_band,
            )
            logs: list[str] = []
            runtime = SimpleNamespace(
                stopped=False,
                controller=None,
                sleep=lambda _seconds: None,
                log=lambda message, **kw: logs.append(str(message)),
            )
            phase = cv_mod._ApproachTarget(target=tracked)
            exit_hit = cv_mod._ExitHitLocked(ret=ret, aim_frame=frame, target=tracked)
            with patch.object(
                entry_mod, "_confirm_verified_hit", return_value=exit_hit
            ) as confirm:
                step = entry_mod._handle_verified_hit(
                    runtime=runtime,  # type: ignore[arg-type]
                    ret=ret,
                    phase=phase,
                    frame=frame,
                    now_t=1.0,
                    aim_deadline=4.0,
                    center_nudges_done=0,
                    speed_range=speed_range,
                    adaptive_enabled=True,
                    adaptive_lead_ready=False,
                    speed_wait_logged=False,
                    quality_policy="all",
                    track_coastal_target=True,
                    active_tracker=tracker,
                    servo=SimpleNamespace(),  # type: ignore[arg-type]
                    evidence=cv_mod._AimEvidence(frame),
                    trial_active=False,
                    trace_approach=False,
                    scan_fish=lambda *a, **kw: [],
                    detect_reticle=lambda *a, **kw: ret,
                    abort_check=None,
                    move_fn=lambda *a, **kw: True,
                    monotonic_fn=lambda: 1.0,
                )
            self.assertEqual(confirm.call_count, 1, expected_band)
            self.assertIs(confirm.call_args.kwargs["skip_center_nudge"], True)
            self.assertEqual(confirm.call_args.kwargs["center_nudges_done"], 0)
            self.assertEqual(step.action, "break", expected_band)
            self.assertIs(step.loop_exit, exit_hit)
            self.assertTrue(step.verification_attempted)
            self.assertEqual(step.center_nudges_done, 0)
            self.assertFalse(any("收心" in message for message in logs), logs)

    def test_handle_verified_hit_keeps_follow_and_unknown_waits(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        fish = cv_mod.FishShadow(500, 300, 300, 80.0, (460, 260, 80, 80), 400.0, False, "ai_fish")
        ret = cv_mod.CastReticle("hit", 510, 300, 0.96, 0.96, 0, 180)
        base = cv_mod._TrackedFish.from_live(fish, 0.0)
        fast = replace(base, vx=200.0, vy=0.0, vel_samples=2)
        cases = (
            ("follow", cv_mod._ApproachTarget(target=fast)),
            ("unknown", cv_mod._AwaitingTarget()),
        )
        for expected, phase in cases:
            speed_range = MovingSpeedRange()
            tracker = cv_mod.CoastalAdaptiveTracker()
            tracker.moving_speed_range = speed_range
            logs: list[str] = []
            scans: list[object] = []
            runtime = SimpleNamespace(
                stopped=False,
                controller=None,
                sleep=lambda _seconds: None,
                log=lambda message, **kw: logs.append(str(message)),
            )

            def refresh(current_phase, *_args, **_kwargs):
                return current_phase

            with (
                patch.object(entry_mod, "_confirm_verified_hit") as confirm,
                patch.object(entry_mod, "_refresh_phase_from_scan", side_effect=refresh),
            ):
                step = entry_mod._handle_verified_hit(
                    runtime=runtime,  # type: ignore[arg-type]
                    ret=ret,
                    phase=phase,
                    frame=frame,
                    now_t=1.0,
                    aim_deadline=4.0,
                    center_nudges_done=0,
                    speed_range=speed_range,
                    adaptive_enabled=True,
                    adaptive_lead_ready=False,
                    speed_wait_logged=False,
                    quality_policy="all",
                    track_coastal_target=True,
                    active_tracker=tracker,
                    servo=SimpleNamespace(),  # type: ignore[arg-type]
                    evidence=cv_mod._AimEvidence(frame),
                    trial_active=False,
                    trace_approach=False,
                    scan_fish=lambda *a, **kw: scans.append(phase) or [],
                    detect_reticle=lambda *a, **kw: ret,
                    abort_check=None,
                    move_fn=lambda *a, **kw: True,
                    monotonic_fn=lambda: 1.0,
                )
            confirm.assert_not_called()
            self.assertEqual(step.action, "proceed", expected)
            self.assertEqual(step.center_nudges_done, 0)
            if expected == "follow":
                self.assertEqual(len(scans), 1)
                self.assertTrue(step.rechecked)
                self.assertTrue(step.speed_wait_logged)
                self.assertTrue(any("跟随鱼影" in message for message in logs), logs)
            else:
                self.assertEqual(scans, [])
                self.assertFalse(step.rechecked)
                self.assertFalse(step.speed_wait_logged)

    def test_two_step_direct_cast_releases_after_one_verification(self) -> None:
        for speed, expected_band in ((20.0, "direct"), (60.0, "predict")):
            tracker = cv_mod.CoastalAdaptiveTracker()
            verified: list[dict[str, object]] = []
            frame = np.zeros((720, 1280, 3), dtype=np.uint8)

            def confirm_effect(call, phase, ret, kwargs):
                verified.append(kwargs)
                return cv_mod._ExitHitLocked(
                    ret=ret, aim_frame=frame, target=phase.target,
                )

            def steering_effect(phase, ret, kwargs):
                return cv_mod._SteeringMove(phase=phase, move=None, direct=False)

            result, confirm_calls, _refresh, _steering, logs = self._run_adaptive_probe(
                tracker=tracker,
                confirm_effect=confirm_effect,
                steering_effect=steering_effect,
                refresh_speeds=[speed],
                vx=speed,
            )
            text = "\n".join(logs)
            self.assertEqual(getattr(result, "status", None), "hit_cast", text)
            self.assertEqual(len(confirm_calls), 1, expected_band)
            self.assertEqual(len(verified), 1, expected_band)
            self.assertIs(verified[0]["skip_center_nudge"], True)
            self.assertEqual(verified[0]["center_nudges_done"], 0)
            self.assertNotIn("收心", text)
            self.assertNotIn("第二轮校验", text)

    def test_session_tracker_has_trial_and_clears_after_cast(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        session = cv_mod.CoastalAdaptiveTracker()
        rt = SimpleNamespace(
            stopped=False,
            frame_viewport=None,
            capture_vertical_scale=1.0,
            capture=lambda: frame,
            sleep=lambda _seconds: None,
            log=lambda *a, **kw: None,
        )
        seen: list[bool] = []

        def fake_core(*args, tracker=None, **kwargs):
            seen.append(tracker.has_active_trial)
            return cv_mod.AimResult("hit_cast", frame)

        with patch.object(entry_mod, "_aim_and_cast_reticle_v2_core", side_effect=fake_core):
            result = entry_mod.aim_and_cast_reticle_v2(
                rt, None, None, None,  # type: ignore[arg-type]
                session_tracker=session,
            )
        self.assertEqual(result.status, "hit_cast")
        self.assertEqual(seen, [True])
        self.assertFalse(session.has_active_trial)

    def test_entry_continues_with_generic_gain_without_cache_or_builtin(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        session = cv_mod.CoastalAdaptiveTracker()
        rt = SimpleNamespace(
            stopped=False,
            frame_viewport=SimpleNamespace(content_size=(1920, 1080)),
            capture_vertical_scale=1.0,
            capture=lambda: frame,
            sleep=lambda _seconds: None,
            log=lambda *a, **kw: None,
        )
        with TemporaryDirectory() as tmp, patch.dict(os.environ, {"OBSYC_DATA_DIR": tmp}):
            with patch.object(entry_mod, "_aim_and_cast_reticle_v2_core") as core:
                core.return_value = cv_mod.AimResult("hit_cast", frame)
                result = entry_mod.aim_and_cast_reticle_v2(
                    rt, None, None, None,  # type: ignore[arg-type]
                    session_tracker=session,
                )
        self.assertEqual(result.status, "hit_cast")
        core.assert_called_once()

    def test_entry_skips_local_table_when_cache_disables_it(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        rt = SimpleNamespace(
            stopped=False,
            frame_viewport=SimpleNamespace(content_size=(1280, 720)),
            capture_vertical_scale=1.0,
            capture=lambda: frame,
            sleep=lambda _seconds: None,
            log=lambda *a, **kw: None,
        )
        session = cv_mod.CoastalAdaptiveTracker()
        with TemporaryDirectory() as tmp, patch.dict(os.environ, {"OBSYC_DATA_DIR": tmp}):
            store = CastAimGainStore("coastal", (1280, 720))
            self.assertTrue(store.save((4.2, 4.4), needs_local=False))
            local_path = store.path.with_name(f"local-{store.path.name}")
            self.assertTrue(
                CastAimLocalGainTable("coastal", (1280, 720), path=local_path).save(
                    (
                        LocalGainPoint(640, 420, 4.0, 4.0),
                        LocalGainPoint(700, 420, 4.0, 4.0),
                    )
                )
            )
            with (
                patch.object(
                    entry_mod,
                    "CastAimLocalGainTable",
                ) as local_table_cls,
                patch.object(
                    entry_mod,
                    "_aim_and_cast_reticle_v2_core",
                    return_value=cv_mod.AimResult("hit_cast", frame),
                ),
            ):
                result = entry_mod.aim_and_cast_reticle_v2(
                    rt, None, None, None,  # type: ignore[arg-type]
                    session_tracker=session,
                )
        self.assertEqual(result.status, "hit_cast")
        local_table_cls.assert_not_called()

    def test_entry_reloads_cache_after_resolution_change(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        session = cv_mod.CoastalAdaptiveTracker()
        rt = SimpleNamespace(
            stopped=False,
            frame_viewport=SimpleNamespace(content_size=(1280, 720)),
            capture_vertical_scale=1.0,
            capture=lambda: frame,
            sleep=lambda _seconds: None,
            log=lambda *a, **kw: None,
        )
        seen: list[tuple[float, float] | None] = []

        def fake_core(*args, tracker=None, **kwargs):
            seen.append(tracker.reticle_gain)
            return cv_mod.AimResult("hit_cast", frame)

        with TemporaryDirectory() as tmp, patch.dict(os.environ, {"OBSYC_DATA_DIR": tmp}):
            self.assertTrue(
                CastAimGainStore("coastal", (1280, 720)).save((4.2, 4.4))
            )
            self.assertTrue(
                CastAimGainStore("coastal", (1920, 1080)).save((5.0, 5.5))
            )
            with patch.object(
                entry_mod, "_aim_and_cast_reticle_v2_core", side_effect=fake_core
            ):
                entry_mod.aim_and_cast_reticle_v2(
                    rt, None, None, None,  # type: ignore[arg-type]
                    session_tracker=session,
                )
                rt.frame_viewport = SimpleNamespace(content_size=(1920, 1080))
                entry_mod.aim_and_cast_reticle_v2(
                    rt, None, None, None,  # type: ignore[arg-type]
                    session_tracker=session,
                )
        self.assertEqual(seen, [(4.2, 4.4), (5.0, 5.5)])

    def test_entry_uses_own_tracker_and_reaches_hit(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        target = cv_mod.FishShadow(800, 340, 400, 82, (780, 325, 40, 30), 180, False, "ai_fish")
        rings = iter([
            cv_mod.CastReticle("miss", 500, 340, 0.9, 0.4, 8, 50),
            cv_mod.CastReticle("hit", 900, 340, 0.95, 0.97, 0, 195),
        ])
        logs: list[tuple[object, ...]] = []
        rt = SimpleNamespace(
            stopped=False,
            controller=object(),
            capture_vertical_scale=1.0,
            capture=lambda: frame,
            sleep=lambda _seconds: None,
            log=lambda *args, **kwargs: logs.append(args),
        )
        with (
            patch("obsyc.agent.navigation.controller.relative_camera", return_value=True),
            patch.object(fv_mod, "set_left_hold", return_value=True),
        ):
            result = entry_mod.aim_and_cast_reticle_v2(
                rt,
                SimpleNamespace(release=lambda: None, check=lambda: None),  # type: ignore[arg-type]
                SimpleNamespace(detect_cast_reticle=lambda *a, **kw: next(rings)),  # type: ignore[arg-type]
                SimpleNamespace(tool_tab_ready=False),  # type: ignore[arg-type]
                mode="strict",
                initial_target=target,
                ocean_side="right",
                fish_detector=lambda _: [target],
                direct_first_move=False,
                predictive_lead=False,
                verify_fish_before_release=False,
            )
        self.assertEqual(result.status, "hit_cast")

    def test_entry_matches_legacy_baseline_without_new_cache(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        target = cv_mod.FishShadow(800, 340, 400, 82, (780, 325, 40, 30), 180, False, "ai_fish")

        def run(func):
            rings = iter([
                cv_mod.CastReticle("miss", 500, 340, 0.9, 0.4, 8, 50),
                cv_mod.CastReticle("hit", 900, 340, 0.95, 0.97, 0, 195),
            ])
            rt = SimpleNamespace(
                stopped=False,
                controller=object(),
                capture_vertical_scale=1.0,
                capture=lambda: frame,
                sleep=lambda _seconds: None,
                log=lambda *args, **kwargs: None,
            )
            adapter = SimpleNamespace(release=lambda: None, check=lambda: None)
            coastal = SimpleNamespace(detect_cast_reticle=lambda *a, **kw: next(rings))
            fishing = SimpleNamespace(tool_tab_ready=False)
            with (
                patch("obsyc.agent.navigation.controller.relative_camera", return_value=True) as move,
                patch.object(fv_mod, "set_left_hold", return_value=True),
            ):
                result = func(
                    rt, adapter, coastal, fishing,  # type: ignore[arg-type]
                    mode="strict",
                    initial_target=target,
                    ocean_side="right",
                    fish_detector=lambda _: [target],
                    direct_first_move=False,
                    predictive_lead=False,
                    verify_fish_before_release=False,
                    **({"tracker": cv_mod.CoastalAdaptiveTracker()} if func is cv_mod.aim_and_cast_reticle else {}),
                )
            return result.status, [(call.args[1], call.args[2]) for call in move.call_args_list]

        legacy_status, legacy_moves = run(cv_mod.aim_and_cast_reticle)
        new_status, new_moves = run(entry_mod.aim_and_cast_reticle_v2)
        self.assertEqual((legacy_status, new_status), ("hit_cast", "hit_cast"))
        self.assertEqual(new_moves, legacy_moves)

    def test_task_stopped_propagates_without_swallowing_in_calibration(self) -> None:
        from obsyc.agent.task_control import TaskStopped

        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        logs: list[str] = []

        class FakeRuntime:
            def __init__(self) -> None:
                self.frame_viewport = SimpleNamespace(content_size=(1280, 720))
                self.stopped = False
                self.capture_vertical_scale = 1.0
                self.controller = object()

            def capture(self):
                return frame

            def sleep(self, _seconds: float) -> None:
                pass

            def log(self, message, *args, **kwargs) -> None:
                logs.append(str(message))

        rt = FakeRuntime()

        def stop_on_cancel(*_args, **_kwargs):
            rt.stopped = True
            raise TaskStopped("user stopped")

        ret = cv_mod.CastReticle("miss", 640, 360, 0.9, 0.4, 8, 50)
        adapter = SimpleNamespace(release=lambda: None, check=lambda: None, buttons={0})
        with (
            patch.object(diagnostic_mod, "set_left_hold", return_value=True) as hold,
            patch.object(diagnostic_mod, "relative_camera", return_value=True),
            patch.object(diagnostic_mod, "detect_runtime_reticle", return_value=ret),
            patch.object(diagnostic_mod, "_execute_cancel_pull", side_effect=stop_on_cancel),
        ):
            with self.assertRaises(TaskStopped):
                diagnostic_mod.run_input_mapping_diagnostic(
                    rt,
                    adapter,
                    SimpleNamespace(detect_cast_reticle=lambda *a, **kw: ret),
                    target_points=((640, 360),),
                )
        self.assertTrue(any(call.args[1] is False for call in hold.call_args_list))

        with TemporaryDirectory() as tmp, patch.dict(os.environ, {"OBSYC_DATA_DIR": tmp}):
            with (
                patch.object(action_mod, "ensure_fishing_rod_equipped", return_value=True),
                patch.object(action_mod, "pitch_to_top_down"),
                patch.object(
                    action_mod,
                    "run_input_mapping_diagnostic",
                    side_effect=TaskStopped("user stopped"),
                ),
            ):
                with self.assertRaises(TaskStopped):
                    action_mod.run_cast_aim_calibration(
                        FakeRuntime(),
                        adapter,
                        SimpleNamespace(),
                        SimpleNamespace(),
                        mode="pond",
                    )
        self.assertFalse(any("标定执行过程中发生异常" in line for line in logs))

    def _run_reticle_timeout_case(
        self,
        *,
        reticles: list[cv_mod.CastReticle],
        steering,
        is_clamped: bool | None = None,
        timeout_s: float = 8.0,
        response_timeout_s: float = 0.0,
        min_samples: int = 1,
    ):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        fish = cv_mod.FishShadow(900, 340, 400, 82, (880, 325, 40, 30), 180, False, "ai_fish")
        clock = [0.0]
        logs: list[str] = []
        sequence = list(reticles)
        state = {"detect": 0, "capture": 0}
        steering_calls: list[tuple[object, object, dict[str, object]]] = []
        calibrate_calls: list[tuple[cv_mod.CastReticle, bool, bool]] = []

        def capture():
            state["capture"] += 1
            frame[0, 0, 0] = state["capture"] % 251
            return frame

        def sleep(seconds):
            clock[0] += max(0.0, float(seconds))

        def detect(_frame, **_kwargs):
            index = min(state["detect"], len(sequence) - 1)
            state["detect"] += 1
            return sequence[index]

        def refresh(phase, _ret, _fishes, _now, **_kwargs):
            return phase

        def calibrate_effect(servo_self, ret, *, direct=False):
            calibrate_calls.append((ret, direct, servo_self.has_motion_sample(ret)))
            return None

        def steering_effect(phase, ret, *args, **kwargs):
            steering_calls.append((phase, ret, dict(kwargs)))
            return steering(phase, len(steering_calls), ret, kwargs)

        def confirm_effect(*, frame, ret, cur_target, **kwargs):
            return cv_mod._DirectHitConfirmed(
                exit_state=cv_mod._ExitHitLocked(ret=ret, aim_frame=frame, target=cur_target),
                center_nudge_used=False,
            )

        def execute_cancel_effect(exit_state, **kwargs):
            return cv_mod._ReleaseCancelled(
                reason=str(getattr(exit_state, "reason", "timeout")),
                on_red=True,
                target=getattr(exit_state, "target", None),
            )

        def settle_cancelled_effect(plan, **kwargs):
            return cv_mod.AimResult(
                "cancelled", frame, cancel_reason=getattr(plan, "reason", None)
            )

        runtime = SimpleNamespace(
            stopped=False,
            controller=object(),
            capture_vertical_scale=1.0,
            frame_viewport=SimpleNamespace(content_size=(1280, 720)),
            capture=capture,
            sleep=sleep,
            find_text=lambda *a, **kw: None,
            log=lambda message, **kw: logs.append(str(message)),
        )
        tracker = cv_mod.CoastalAdaptiveTracker()
        tracker.record_reticle_gain(4.0, 4.0)
        with ExitStack() as stack:
            stack.enter_context(
                patch.object(entry_mod, "_CAST_RESPONSE_TIMEOUT_S", response_timeout_s)
            )
            stack.enter_context(
                patch.object(entry_mod, "_CAST_RESPONSE_MIN_FRESH_SAMPLES", min_samples)
            )
            stack.enter_context(
                patch.object(entry_mod, "_confirm_direct_hit", side_effect=confirm_effect)
            )
            stack.enter_context(
                patch.object(entry_mod, "_refresh_phase_from_scan", side_effect=refresh)
            )
            stack.enter_context(
                patch.object(entry_mod, "_compute_steering_step", side_effect=steering_effect)
            )
            stack.enter_context(
                patch.object(entry_mod, "_execute_cancel_pull", side_effect=execute_cancel_effect)
            )
            stack.enter_context(
                patch.object(
                    entry_mod, "_settle_cancelled_release", side_effect=settle_cancelled_effect
                )
            )
            stack.enter_context(
                patch.object(entry_mod._CastAimReticleServo, "calibrate", calibrate_effect)
            )
            if is_clamped is not None:
                stack.enter_context(
                    patch.object(
                        entry_mod._CastAimReticleServo, "is_clamped", return_value=is_clamped
                    )
                )
            stack.enter_context(
                patch("obsyc.agent.navigation.controller.relative_camera", return_value=True)
            )
            stack.enter_context(patch.object(fv_mod, "set_left_hold", return_value=True))
            stack.enter_context(
                patch(
                    "obsyc.agent.task_control.task_time.monotonic",
                    side_effect=lambda: clock[0],
                )
            )
            result = entry_mod._aim_and_cast_reticle_v2_core(
                runtime,  # type: ignore[arg-type]
                SimpleNamespace(release=lambda: None, check=lambda: None),  # type: ignore[arg-type]
                SimpleNamespace(detect_cast_reticle=detect),  # type: ignore[arg-type]
                SimpleNamespace(tool_tab_ready=False, rod_action_ready=False),  # type: ignore[arg-type]
                mode="strict",
                initial_target=fish,
                ocean_side="right",
                timeout_s=timeout_s,
                fish_detector=lambda _frame: [],
                direct_first_move=True,
                predictive_lead=False,
                verify_fish_before_release=False,
                tracker=tracker,
            )
        return result, logs, steering_calls, calibrate_calls

    def test_response_retry_budget_resets_after_recovery(self) -> None:
        def miss(x: int) -> cv_mod.CastReticle:
            return cv_mod.CastReticle("miss", x, 340, 0.9, 0.4, 8, 50)

        reticles = [
            miss(500), miss(500), miss(500),
            miss(530), miss(530), miss(530),
            miss(560), miss(560), miss(560),
            miss(590),
            cv_mod.CastReticle("hit", 590, 340, 0.95, 0.97, 0, 195),
        ]
        result, logs, _steering_calls, _calibrate_calls = self._run_reticle_timeout_case(
            reticles=reticles,
            steering=lambda phase, _index, _ret, _kwargs: cv_mod._SteeringMove(
                phase=phase, move=(200, 0), direct=False
            ),
        )
        text = "\n".join(logs)
        self.assertEqual(result.status, "hit_cast", text)
        self.assertEqual(text.count("重新定位后限幅重试"), 3, text)
        self.assertNotIn("多次纠偏仍未响应", text)

    def test_response_retry_exhaustion_reaches_clamp_out_of_range(self) -> None:
        ret = cv_mod.CastReticle("miss", 500, 340, 0.9, 0.4, 8, 50)
        result, logs, _steering_calls, _calibrate_calls = self._run_reticle_timeout_case(
            reticles=[ret],
            steering=lambda phase, _index, _ret, _kwargs: cv_mod._SteeringMove(
                phase=phase, move=(200, 0), direct=False
            ),
            is_clamped=True,
        )
        text = "\n".join(logs)
        self.assertEqual(result.status, "cancelled", text)
        self.assertEqual(result.cancel_reason, "out_of_range", text)
        self.assertNotIn("闭环瞄准超时未触发实线命中", text)

    def test_settling_timeout_clears_gain_history_before_direct_calibration(self) -> None:
        ret = cv_mod.CastReticle("miss", 500, 340, 0.9, 0.4, 8, 50)

        def steering(phase, index, _ret, _kwargs):
            if index == 1:
                return cv_mod._SteeringMove(phase=phase, move=(200, 0), direct=True)
            return cv_mod._ExitNeedCancelPull(
                reason="test_end",
                abort_triggered=False,
                target=cv_mod._phase_target(phase),
            )

        _result, logs, _steering_calls, calibrate_calls = self._run_reticle_timeout_case(
            reticles=[ret],
            steering=steering,
        )
        direct_calls = [
            (ret, direct, has_sample)
            for ret, direct, has_sample in calibrate_calls
            if direct
        ]
        self.assertEqual(len(direct_calls), 1, (calibrate_calls, logs))
        self.assertFalse(direct_calls[0][2], (calibrate_calls, logs))

    def test_observe_release_target_skips_missing_capture_frame(self) -> None:
        fish = cv_mod.FishShadow(900, 340, 400, 82, (880, 325, 40, 30), 180, False, "ai_fish")
        clock = [0.0]
        scan_calls: list[object] = []
        runtime = SimpleNamespace(
            stopped=False,
            capture=lambda: None,
            sleep=lambda seconds: clock.__setitem__(0, clock[0] + float(seconds)),
            log=lambda *a, **kw: None,
        )
        tracker = cv_mod.CoastalAdaptiveTracker()
        self.assertTrue(tracker.cast_learning_clean)
        result = entry_mod._observe_release_target(
            runtime,  # type: ignore[arg-type]
            active_tracker=tracker,
            scan_fish=lambda frame, *args, **kwargs: scan_calls.append(frame) or [],
            obs_target=cv_mod._TrackedFish.from_initial(fish, 0.0),
            track_coastal_target=True,
            quality_policy="all",
            monotonic_fn=lambda: clock[0],
        )
        self.assertIsNone(result)
        self.assertEqual(scan_calls, [])
        self.assertFalse(tracker.cast_learning_clean)

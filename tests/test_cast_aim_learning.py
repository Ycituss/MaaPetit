from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from obsyc.agent import cast_aim_entry as entry_mod
from obsyc.agent import coastal_vision as cv_mod
from obsyc.agent.cast_aim_calibration import CastAimGainStore
from obsyc.agent.cast_aim_learning import (
    VIEW_SECTORS,
    view_gain_filename,
    view_sector_for_target,
)


class CastAimViewSectorTests(unittest.TestCase):
    def test_eight_sectors_cover_the_view_around_the_player(self) -> None:
        size = (1280, 720)
        expected = {
            "right": (760, 420),
            "down_right": (760, 560),
            "down": (640, 580),
            "down_left": (520, 560),
            "left": (520, 420),
            "up_left": (520, 280),
            "up": (640, 260),
            "up_right": (760, 280),
        }
        self.assertEqual(tuple(expected), VIEW_SECTORS)
        for sector, (x, y) in expected.items():
            with self.subTest(sector=sector):
                self.assertEqual(view_sector_for_target(x, y, size), sector)

    def test_normalized_coordinates_use_reference_geometry_at_every_resolution(self) -> None:
        # FishShadow coordinates stay in the normalized 1280x720 frame.  The
        # actual content size belongs to the cache key only and must never move
        # the pivot, dead-zone or angular boundaries.
        samples = (
            ("right", (760, 420)),
            ("down_right", (760, 560)),
            ("down", (640, 580)),
            ("down_left", (520, 560)),
            ("left", (520, 420)),
            ("up_left", (520, 280)),
            ("up", (640, 260)),
            ("up_right", (760, 280)),
            ("down_right", (960, 630)),
            ("left", (300, 420)),
        )
        for sector, point in samples:
            for size in ((1280, 720), (1920, 1080), (2560, 1440), (1920, 1200), (800, 600)):
                with self.subTest(sector=sector, size=size):
                    self.assertEqual(view_sector_for_target(*point, size), sector)

    def test_centre_deadzone_is_normalized_for_every_content_size(self) -> None:
        for size in ((1280, 720), (1920, 1080), (2560, 1440), (1920, 1200), (800, 600)):
            with self.subTest(size=size):
                self.assertIsNone(view_sector_for_target(640, 420, size))
                self.assertIsNone(view_sector_for_target(650, 430, size))

    def test_file_name_only_accepts_real_sectors(self) -> None:
        self.assertEqual(
            view_gain_filename("pond", (1280, 720), "up_right"),
            "view-pond-1280x720-up_right.json",
        )
        self.assertEqual(
            view_gain_filename("coastal", (1920, 1080), "down_right"),
            "view-coastal-1920x1080-down_right.json",
        )
        with self.assertRaises(ValueError):
            view_gain_filename("pond", (1280, 720), "diagonal")


class GuardedCastAimLearningTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        env = patch.dict(os.environ, {"OBSYC_DATA_DIR": str(self.root)})
        env.start()
        self.addCleanup(env.stop)
        self.base = CastAimGainStore("pond", (1280, 720))
        self.assertTrue(self.base.save((5.0, 6.0)))
        self.view = CastAimGainStore(
            "pond",
            (1280, 720),
            path=self.base.path.with_name(
                view_gain_filename("pond", (1280, 720), "left")
            ),
        )
        self.adapter = entry_mod._CastAimFlickAdapter(self.view, "left")
        self.rt = SimpleNamespace(
            stopped=False,
            frame_viewport=SimpleNamespace(content_size=(1280, 720)),
            log=Mock(),
        )
        self.hit = cv_mod.AimResult("hit_cast", None)

    def _start(self, tracker: cv_mod.CoastalAdaptiveTracker) -> None:
        tracker.start_aim_session(self.adapter, guarded_learning=True)

    def _finish(
        self,
        tracker: cv_mod.CoastalAdaptiveTracker,
        hit: cv_mod.AimResult | None = None,
    ) -> None:
        tracker.record_reticle_gain(5.1, 6.1)
        tracker.finish_flick(self.rt, hit or self.hit)

    def test_one_clean_cast_is_memory_only_and_second_agreement_persists(self) -> None:
        tracker = cv_mod.CoastalAdaptiveTracker()
        tracker.record_reticle_gain(5.0, 6.0)
        self._start(tracker)
        self._finish(tracker)
        self.assertEqual(tracker.reticle_gain, (5.0, 6.0))
        self.assertIsNotNone(tracker._guarded_pending)
        self.assertFalse(self.view.path.exists())
        self.assertEqual(self.base.load(), (5.0, 6.0))

        self._start(tracker)
        tracker.record_reticle_gain(5.1, 6.1)
        tracker.finish_flick(self.rt, self.hit)
        self.assertIsNone(tracker._guarded_pending)
        self.assertAlmostEqual(tracker.reticle_gain[0], 5.035)  # type: ignore[index]
        self.assertAlmostEqual(tracker.reticle_gain[1], 6.035)  # type: ignore[index]
        learned = self.view.load()
        self.assertIsNotNone(learned)
        assert learned is not None
        self.assertAlmostEqual(learned[0], 5.035)
        self.assertAlmostEqual(learned[1], 6.035)
        self.assertEqual(self.base.load(), (5.0, 6.0))

    def test_disagreeing_second_cast_replaces_pending_without_writing(self) -> None:
        tracker = cv_mod.CoastalAdaptiveTracker()
        tracker.record_reticle_gain(5.0, 6.0)
        self._start(tracker)
        self._finish(tracker)
        self._start(tracker)
        self._finish_xy(tracker, 4.9, 5.9)
        self.assertIsNotNone(tracker._guarded_pending)
        self.assertFalse(self.view.path.exists())
        self.assertEqual(tracker.reticle_gain, (5.0, 6.0))

        # The next cast must match the replaced pending proposal, proving the
        # old proposal is not still able to confirm the write.
        self._start(tracker)
        self._finish_xy(tracker, 4.9, 5.9)
        learned = self.view.load()
        self.assertIsNotNone(learned)
        assert learned is not None
        self.assertAlmostEqual(learned[0], 4.965)
        self.assertAlmostEqual(learned[1], 5.965)

    def _finish_xy(
        self, tracker: cv_mod.CoastalAdaptiveTracker, x: float, y: float
    ) -> None:
        tracker.record_reticle_gain(x, y)
        tracker.finish_flick(self.rt, self.hit)

    def test_large_sample_and_repeated_correction_are_rejected(self) -> None:
        tracker = cv_mod.CoastalAdaptiveTracker()
        tracker.record_reticle_gain(5.0, 6.0)
        self._start(tracker)
        tracker.record_reticle_gain(5.3, 6.0)  # 6% away on x, above the 3% gate.
        tracker.finish_flick(self.rt, self.hit)
        self.assertIsNone(tracker._guarded_pending)
        self.assertEqual(tracker.reticle_gain, (5.0, 6.0))
        self.assertFalse(self.view.path.exists())

    def test_learning_accepts_up_to_three_percent_on_either_side_and_rejects_beyond(self) -> None:
        in_range = ((5.0, 6.0, 5.15, 6.18), (5.0, 6.0, 4.85, 5.82))
        for before_x, before_y, sample_x, sample_y in in_range:
            with self.subTest(direction="upper" if sample_x > before_x else "lower"):
                tracker = cv_mod.CoastalAdaptiveTracker()
                self.base = CastAimGainStore("pond", (1280, 720))
                self.assertTrue(self.base.save((before_x, before_y)))
                self.view = CastAimGainStore(
                    "pond",
                    (1280, 720),
                    path=self.base.path.with_name(
                        view_gain_filename("pond", (1280, 720), "left")
                    ),
                )
                self.adapter = entry_mod._CastAimFlickAdapter(self.view, "left")
                tracker.record_reticle_gain(before_x, before_y)
                self._start(tracker)
                self._finish_xy(tracker, sample_x, sample_y)
                self.assertIsNotNone(tracker._guarded_pending)

        out_of_range = ((5.0, 6.0, 5.151, 6.0), (5.0, 6.0, 4.849, 6.0))
        for before_x, before_y, sample_x, sample_y in out_of_range:
            with self.subTest(direction="upper" if sample_x > before_x else "lower"):
                tracker = cv_mod.CoastalAdaptiveTracker()
                self.base = CastAimGainStore("pond", (1280, 720))
                self.assertTrue(self.base.save((before_x, before_y)))
                self.view = CastAimGainStore(
                    "pond",
                    (1280, 720),
                    path=self.base.path.with_name(
                        view_gain_filename("pond", (1280, 720), "left")
                    ),
                )
                self.adapter = entry_mod._CastAimFlickAdapter(self.view, "left")
                tracker.record_reticle_gain(before_x, before_y)
                self._start(tracker)
                self._finish_xy(tracker, sample_x, sample_y)
                self.assertIsNone(tracker._guarded_pending)
                self.assertEqual(tracker.reticle_gain, (before_x, before_y))
                self.assertFalse(self.view.path.exists())

        self._start(tracker)
        trial = tracker._flick_trial
        assert trial is not None
        trial.motion(direct=False, probing=False, retry=False)
        trial.motion(direct=False, probing=False, retry=False)
        self._finish(tracker)
        self.assertIsNone(tracker._guarded_pending)
        self.assertFalse(self.view.path.exists())

    def test_cancelled_cast_keeps_pending_evidence(self) -> None:
        tracker = cv_mod.CoastalAdaptiveTracker()
        tracker.record_reticle_gain(5.0, 6.0)
        self._start(tracker)
        self._finish(tracker)
        self.assertIsNotNone(tracker._guarded_pending)
        self._start(tracker)
        self._finish(tracker, cv_mod.AimResult("cancelled", None))
        self.assertIsNotNone(tracker._guarded_pending)
        self.assertFalse(self.view.path.exists())
        self.assertEqual(tracker.reticle_gain, (5.0, 6.0))

        self._start(tracker)
        self._finish(tracker)
        self.assertIsNone(tracker._guarded_pending)
        learned = self.view.load()
        self.assertIsNotNone(learned)
        assert learned is not None
        self.assertAlmostEqual(learned[0], 5.035)
        self.assertAlmostEqual(learned[1], 6.035)

    def test_aborted_cast_keeps_pending_evidence(self) -> None:
        tracker = cv_mod.CoastalAdaptiveTracker()
        tracker.record_reticle_gain(5.0, 6.0)
        self._start(tracker)
        self._finish(tracker)
        self.assertIsNotNone(tracker._guarded_pending)
        self._start(tracker)
        tracker.abort_aim_session()
        self.assertIsNotNone(tracker._guarded_pending)
        self.assertFalse(self.view.path.exists())
        self.assertEqual(tracker.reticle_gain, (5.0, 6.0))

        self._start(tracker)
        self._finish(tracker)
        self.assertIsNone(tracker._guarded_pending)
        learned = self.view.load()
        self.assertIsNotNone(learned)
        assert learned is not None
        self.assertAlmostEqual(learned[0], 5.035)
        self.assertAlmostEqual(learned[1], 6.035)

    def test_non_clean_learning_is_still_immediate_when_not_guarded(self) -> None:
        tracker = cv_mod.CoastalAdaptiveTracker()
        tracker.record_reticle_gain(5.0, 6.0)
        tracker.start_aim_session(self.adapter)
        self._finish(tracker)
        learned = self.view.load()
        self.assertIsNotNone(learned)
        self.assertNotEqual(learned, (5.0, 6.0))


class SectorScopedEntryTests(unittest.TestCase):
    def test_wrapper_keeps_base_cache_isolated_and_requires_two_agreements_per_side(self) -> None:
        frame = None
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        env = patch.dict(os.environ, {"OBSYC_DATA_DIR": str(root)})
        env.start()
        self.addCleanup(env.stop)
        base = CastAimGainStore("pond", (1280, 720))
        self.assertTrue(base.save((5.0, 6.0)))
        rt = SimpleNamespace(
            stopped=False,
            frame_viewport=SimpleNamespace(content_size=(1280, 720)),
            log=lambda *args, **kwargs: None,
        )
        tracker = cv_mod.CoastalAdaptiveTracker()
        sample = [(5.1, 6.1)]

        def fake_core(*_args, tracker=None, **_kwargs):
            tracker.record_reticle_gain(*sample[0])
            return cv_mod.AimResult("hit_cast", frame)

        right = cv_mod.FishShadow(760.0, 420.0, 300, 30.0, (740, 410, 40, 20), 120.0)
        left = cv_mod.FishShadow(520.0, 420.0, 300, 30.0, (500, 410, 40, 20), 120.0)
        right_path = base.path.with_name(
            view_gain_filename("pond", (1280, 720), "right")
        )
        left_path = base.path.with_name(
            view_gain_filename("pond", (1280, 720), "left")
        )
        with patch.object(
            entry_mod, "_aim_and_cast_reticle_v2_core", side_effect=fake_core
        ):
            entry_mod.aim_and_cast_reticle_v2(
                rt, None, None, None,  # type: ignore[arg-type]
                initial_target=right,
                calibration_mode="pond",
                session_tracker=tracker,
            )
            self.assertFalse(right_path.exists())
            self.assertEqual(base.load(), (5.0, 6.0))
            entry_mod.aim_and_cast_reticle_v2(
                rt, None, None, None,  # type: ignore[arg-type]
                initial_target=right,
                calibration_mode="pond",
                session_tracker=tracker,
            )
            self.assertTrue(right_path.exists())
            right_store = CastAimGainStore(
                "pond", (1280, 720), path=right_path
            )
            learned = right_store.load()
            assert learned is not None
            self.assertAlmostEqual(learned[0], 5.035)
            self.assertAlmostEqual(learned[1], 6.035)
            self.assertEqual(base.load(), (5.0, 6.0))
            self.assertFalse(left_path.exists())

            sample[0] = (5.1, 6.1)
            entry_mod.aim_and_cast_reticle_v2(
                rt, None, None, None,  # type: ignore[arg-type]
                initial_target=left,
                calibration_mode="pond",
                session_tracker=tracker,
            )
            self.assertFalse(left_path.exists())
            self.assertEqual(base.load(), (5.0, 6.0))
            self.assertEqual(tracker.reticle_gain, (5.0, 6.0))

    def test_centre_target_never_replaces_the_base_cache(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        env = patch.dict(os.environ, {"OBSYC_DATA_DIR": str(root)})
        env.start()
        self.addCleanup(env.stop)
        base = CastAimGainStore("pond", (1280, 720))
        self.assertTrue(base.save((5.0, 6.0)))
        rt = SimpleNamespace(
            stopped=False,
            frame_viewport=SimpleNamespace(content_size=(1280, 720)),
            log=lambda *args, **kwargs: None,
        )
        tracker = cv_mod.CoastalAdaptiveTracker()

        def fake_core(*_args, tracker=None, **_kwargs):
            tracker.record_reticle_gain(5.1, 6.1)
            return cv_mod.AimResult("hit_cast", None)

        centre = cv_mod.FishShadow(640.0, 420.0, 300, 30.0, (620, 410, 40, 20), 120.0)
        with patch.object(
            entry_mod, "_aim_and_cast_reticle_v2_core", side_effect=fake_core
        ):
            for _ in range(3):
                entry_mod.aim_and_cast_reticle_v2(
                    rt, None, None, None,  # type: ignore[arg-type]
                    initial_target=centre,
                    calibration_mode="pond",
                    session_tracker=tracker,
                )
        self.assertEqual(base.load(), (5.0, 6.0))
        self.assertEqual(list(base.path.parent.glob("view-pond-*.json")), [])

    def test_view_learning_inherits_needs_local_false_and_cannot_reenable_local_gain(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        env = patch.dict(os.environ, {"OBSYC_DATA_DIR": tmp.name})
        env.start()
        self.addCleanup(env.stop)
        base = CastAimGainStore("coastal", (1280, 720))
        self.assertTrue(base.save((5.0, 6.0), needs_local=False))
        rt = SimpleNamespace(
            stopped=False,
            frame_viewport=SimpleNamespace(content_size=(1280, 720)),
            log=lambda *args, **kwargs: None,
        )
        target = cv_mod.FishShadow(760.0, 420.0, 300, 30.0, (740, 410, 40, 20), 120.0)
        calls: list[object] = []

        def fake_core(*_args, tracker=None, local_gain=None, **_kwargs):
            calls.append(local_gain)
            tracker.record_reticle_gain(5.1, 6.1)
            return cv_mod.AimResult("hit_cast", None)

        def run_wrapper(tracker: cv_mod.CoastalAdaptiveTracker) -> None:
            entry_mod.aim_and_cast_reticle_v2(
                rt, None, None, None,  # type: ignore[arg-type]
                initial_target=target,
                calibration_mode="coastal",
                session_tracker=tracker,
            )

        view = CastAimGainStore(
            "coastal",
            (1280, 720),
            path=base.path.with_name(
                view_gain_filename("coastal", (1280, 720), "right")
            ),
        )
        tracker = cv_mod.CoastalAdaptiveTracker()
        with patch.object(
            entry_mod, "_aim_and_cast_reticle_v2_core", side_effect=fake_core
        ):
            run_wrapper(tracker)
            self.assertFalse(view.path.exists())
            run_wrapper(tracker)
            self.assertTrue(view.path.exists())
            learned = view.load_state()
            self.assertIsNotNone(learned)
            assert learned is not None
            self.assertFalse(learned.needs_local)
            self.assertEqual(base.load_state().needs_local, False)  # type: ignore[union-attr]

            # First cast uses the base policy; second commits the guarded view
            # update; the third must still reject local corrections.
            run_wrapper(tracker)
            self.assertEqual(calls, [None, None, None])

            # Even a direction file already contaminated by the old default
            # cannot override an explicit needs_local=False calibration.
            data = json.loads(view.path.read_text(encoding="utf-8"))
            data["needs_local"] = True
            view.path.write_text(json.dumps(data), encoding="utf-8")
            fresh_tracker = cv_mod.CoastalAdaptiveTracker()
            run_wrapper(fresh_tracker)
        self.assertEqual(calls, [None, None, None, None])
        self.assertEqual(base.load(), (5.0, 6.0))
        self.assertEqual(base.load_state().needs_local, False)  # type: ignore[union-attr]


if __name__ == "__main__":
    unittest.main()

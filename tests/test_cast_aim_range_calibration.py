from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from obsyc.agent import cast_aim_mapping_diagnostic as diagnostic_mod
from obsyc.agent import coastal_vision as cv_mod
from obsyc.agent.cast_aim_mapping_diagnostic import MappingDiagnosticResult


class CastAimRangeCalibrationTests(unittest.TestCase):
    def _run_auto_range(self, move, detect) -> tuple[MappingDiagnosticResult, list[tuple[int, int] | None]]:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        observer_calls: list[tuple[int, int] | None] = []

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
        return result, observer_calls

    def test_auto_range_measures_downward_rays_and_samples_them(self) -> None:
        x, y = 640.0, 300.0

        def move(_controller, dx, dy, humanize=False):
            nonlocal x, y
            if abs(dx) > 8192 or abs(dy) > 300:
                return False
            x = max(400.0, min(880.0, x + dx / 3.2))
            y = max(180.0, min(380.0, y + dy / 3.2))
            return True

        def detect(*_args, **_kwargs):
            return cv_mod.CastReticle("miss", x, y, 0.9, 0.4, 8, 50)

        result, observer_calls = self._run_auto_range(move, detect)
        self.assertFalse(result.cancelled)
        self.assertEqual(result.range_anchor, (640.0, 300.0))
        self.assertEqual(
            [name for name, _px, _py in result.range_endpoints],
            ["up", "up_right", "right", "down_right", "down", "down_left", "left", "up_left"],
        )
        endpoints = {name: (round(px), round(py)) for name, px, py in result.range_endpoints}
        self.assertEqual(
            endpoints,
            {
                "up": (640, 180),
                "up_right": (880, 180),
                "right": (880, 300),
                "down_right": (880, 380),
                "down": (640, 380),
                "down_left": (400, 380),
                "left": (400, 300),
                "up_left": (400, 180),
            },
        )
        self.assertEqual(len(observer_calls), 18)
        targets = {(round(s.target_x), round(s.target_y)) for s in result.samples}
        self.assertEqual(len(targets), 9)
        for expected in ((640, 344), (772, 344), (508, 344)):
            self.assertTrue(
                any(
                    abs(sample_x - expected[0]) <= 6 and abs(sample_y - expected[1]) <= 6
                    for sample_x, sample_y in targets
                ),
                (expected, targets),
            )

    def test_auto_range_skips_downward_rays_without_reachable_extent(self) -> None:
        x, y = 640.0, 300.0

        def move(_controller, dx, dy, humanize=False):
            nonlocal x, y
            if abs(dx) > 8192 or abs(dy) > 300:
                return False
            if dy > 0 and y >= 300.0:
                # The fan has no downward extent: input is accepted but the
                # reticle stays on its lower boundary.
                return True
            x = max(400.0, min(880.0, x + dx / 3.2))
            y = max(180.0, min(380.0, y + dy / 3.2))
            return True

        def detect(*_args, **_kwargs):
            return cv_mod.CastReticle("miss", x, y, 0.9, 0.4, 8, 50)

        result, _observer_calls = self._run_auto_range(move, detect)
        self.assertFalse(result.cancelled)
        names = [name for name, _px, _py in result.range_endpoints]
        self.assertEqual(names, ["up", "up_right", "right", "left", "up_left"])
        self.assertNotIn("down", names)
        self.assertTrue(result.range_endpoints)

    def test_auto_range_recovers_a_lost_reticle_on_the_downward_edge(self) -> None:
        x, y = 640.0, 300.0

        def move(_controller, dx, dy, humanize=False):
            nonlocal x, y
            if abs(dx) > 8192 or abs(dy) > 300:
                return False
            x = max(400.0, min(880.0, x + dx / 3.2))
            y = max(180.0, min(380.0, y + dy / 3.2))
            return True

        def detect(*_args, **_kwargs):
            if y > 310.0:
                return None
            return cv_mod.CastReticle("miss", x, y, 0.9, 0.4, 8, 50)

        result, _observer_calls = self._run_auto_range(move, detect)
        self.assertFalse(result.cancelled)
        names = [name for name, _px, _py in result.range_endpoints]
        self.assertEqual(names, ["up", "up_right", "right", "left", "up_left"])
        self.assertNotIn("down", names)
        self.assertTrue(result.range_endpoints)


if __name__ == "__main__":
    unittest.main()

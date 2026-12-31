"""自动 90° 转镜与正交双轴联立解的离线单测。"""
from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parent.parent
for p in (str(ROOT), str(ROOT / "agent")):
    if p not in sys.path:
        sys.path.insert(0, p)

from obsyc.agent.navigation.motion_calibration import resolve_turn_mouse_dx, solve_axis_speeds


class AutoTurnCalibrationTests(unittest.TestCase):
    def test_auto_turn_targets_ninety_degrees(self) -> None:
        dpp = 0.0463
        tdx = resolve_turn_mouse_dx(0, dpp)
        self.assertEqual(tdx, int(round(90.0 / dpp)))
        self.assertAlmostEqual(tdx * dpp, 90.0, delta=0.05)

    def test_explicit_turn_is_preserved(self) -> None:
        self.assertEqual(resolve_turn_mouse_dx(720, 0.0463), 720)
        self.assertEqual(resolve_turn_mouse_dx(120, 0.02), 120)

    def test_orthogonal_legs_solve_both_axes(self) -> None:
        # 东向 102px/1.7s + 北向 102px/1.7s -> 双轴各 60px/s。
        solved = solve_axis_speeds((102.0, 0.0, 1.7), (0.0, -102.0, 1.7))
        self.assertIsNotNone(solved)
        assert solved is not None
        self.assertAlmostEqual(solved[0], 60.0, delta=0.5)
        self.assertAlmostEqual(solved[1], 60.0, delta=0.5)

    def test_thirty_three_degree_legs_are_rejected(self) -> None:
        # 720px * 0.0463 ≈ 33.3°：不满足 75°~105° 正交门，必须返回 None 保留单轴标定。
        ang = math.radians(33.3)
        dx, dy = 100.0 * math.cos(ang), -100.0 * math.sin(ang)
        self.assertIsNone(solve_axis_speeds((100.0, 0.0, 1.7), (dx, dy, 1.7)))


if __name__ == "__main__":
    unittest.main()

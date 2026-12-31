"""`navigation.metric_field.MetricField`（P1 对角度规场）离线单元测试。"""
from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parent.parent
for p in (str(ROOT), str(ROOT / "agent")):
    if p not in sys.path:
        sys.path.insert(0, p)

from obsyc.agent.navigation.metric_field import bearing_deg as map_bearing_deg
from obsyc.agent.navigation.metric_field import MetricField


class MetricFieldTests(unittest.TestCase):
    def test_from_metric_flips_north_and_to_metric_is_inverse(self) -> None:
        field = MetricField(1.0, 0.78)
        # 图面 `+y` 朝南：向北（d_north=+100）对应图面 dy=-78；向东（d_east=+100）对应 dx=+100。
        self.assertAlmostEqual(field.from_metric(0.0, 0.0, 100.0, 0.0)[0], 100.0, places=9)
        self.assertAlmostEqual(field.from_metric(0.0, 0.0, 100.0, 0.0)[1], 0.0, places=9)
        self.assertAlmostEqual(field.from_metric(0.0, 0.0, 0.0, 100.0)[0], 0.0, places=9)
        self.assertAlmostEqual(field.from_metric(0.0, 0.0, 0.0, 100.0)[1], -78.0, places=9)

        # 任意斜向位移经 from_metric -> to_metric 必须精确还原（`to_metric` 是 `from_metric` 的真逆）。
        for de, dn in ((37.0, -12.5), (-90.0, 0.0), (0.0, 64.0), (12.3, 88.8)):
            dx, dy = field.from_metric(10.0, 20.0, de, dn)
            back = field.to_metric(10.0, 20.0, dx, dy)
            self.assertAlmostEqual(back[0], de, places=9)
            self.assertAlmostEqual(back[1], dn, places=9)

    def test_from_meta_reads_v_axes_and_falls_back_to_y_speed_scale(self) -> None:
        # `v_x` / `v_y` 只取比值：东西向为度规基准轴（sx≡1）。
        f = MetricField.from_meta({"v_x": 58.0, "v_y": 45.24, "meters_per_pixel": 0.01875})
        self.assertAlmostEqual(f.sx, 1.0, places=9)
        self.assertAlmostEqual(f.sy, 0.78, places=6)
        self.assertAlmostEqual(f.speed_mps(58.0), 58.0 * 0.01875, places=9)
        self.assertEqual(MetricField.from_meta({"v_x": 1.0, "v_y": 1.0}).speed_mps(10.0), 0.0)

        # 缺 `v_y` 时兼容旧字段 `y_speed_scale`。
        self.assertAlmostEqual(MetricField.from_meta({"y_speed_scale": 0.74}).sy, 0.74, places=9)
        # 缺省与非法输入一律回退 diag(1, 1) / 安全域内，绝不出现 0 或 NaN 造成的除零放大。
        self.assertEqual(MetricField.from_meta(None).scale, (1.0, 1.0))
        self.assertEqual(MetricField.from_meta({}).scale, (1.0, 1.0))
        self.assertEqual(MetricField.from_meta({"v_x": 0.0, "v_y": -3.0}).scale, (1.0, 1.0))
        self.assertEqual(MetricField.from_meta({"v_x": float("nan"), "v_y": float("inf")}).scale, (1.0, 1.0))
        self.assertGreaterEqual(MetricField(0.0, 1e-9).sy, 0.20)

    def test_bearing_deg_is_direction_invariant_on_anisotropic_field(self) -> None:
        field = MetricField(1.0, 0.78)
        step = 137.0
        for bearing in (0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0):
            rad = math.radians(bearing)
            dx, dy = field.from_metric(0.0, 0.0, step * math.sin(rad), step * math.cos(rad))
            got = field.bearing_deg(0.0, 0.0, dx, dy)
            self.assertAlmostEqual(got, bearing % 360.0, places=6, msg=f"bearing={bearing}")

        # 45° 是旧 `dir_scale` 分支误差最大的方向：各向异性图的图面角约 52°，必须先还原再求角。
        rad45 = math.radians(45.0)
        dx45, dy45 = field.from_metric(0.0, 0.0, step * math.sin(rad45), step * math.cos(rad45))
        self.assertAlmostEqual(math.degrees(math.atan2(dx45, -dy45)), 52.05, delta=0.1)
        self.assertAlmostEqual(field.bearing_deg(0.0, 0.0, dx45, dy45), 45.0, delta=1e-6)

    def test_bearing_deg_matches_legacy_map_formula_when_isotropic(self) -> None:
        field = MetricField(1.0, 1.0)
        for ax, ay, bx, by in ((10.0, 10.0, 10.0, 4.0), (5.0, 5.0, 9.0, 5.0), (0.0, 0.0, -3.0, 4.0)):
            self.assertAlmostEqual(field.bearing_deg(ax, ay, bx, by), map_bearing_deg(ax, ay, bx, by), places=9)
        # 退化点（零位移）返回 0 而不是抛 ZeroDivision / 随机角。
        self.assertEqual(field.bearing_deg(3.0, 3.0, 3.0, 3.0), 0.0)

    def test_jacobian_2x2_matches_from_metric_and_metric_gram(self) -> None:
        field = MetricField(1.0, 0.78)
        j = field.jacobian(12.0, 34.0)
        self.assertEqual(len(j), 2)
        self.assertEqual(len(j[0]), 2)
        for de, dn in ((10.0, 0.0), (0.0, 10.0), (7.0, -3.0)):
            dx, dy = field.from_metric(12.0, 34.0, de, dn)
            self.assertAlmostEqual(j[0][0] * de + j[0][1] * dn, dx, places=9)
            self.assertAlmostEqual(j[1][0] * de + j[1][1] * dn, dy, places=9)

        # G = (J⁻¹)ᵀ J⁻¹ = diag(1/sx², 1/sy²)：图面 78px 的南北边对应物理 100px。
        inv = ((1.0 / field.sx, 0.0), (0.0, 1.0 / field.sy))
        self.assertAlmostEqual(math.hypot(inv[0][0] * 0.0, inv[1][1] * 78.0), 100.0, places=9)
        self.assertAlmostEqual(math.hypot(inv[0][0] * 100.0, inv[1][1] * 0.0), 100.0, places=9)

    def test_edge_length_defaults_to_euclidean_until_j_grid_lands(self) -> None:
        field = MetricField(1.0, 0.78)
        # P2 之前保持历史 A* 边代价：对角模式仍返回欧氏 hypot（不擅自改规划代价）。
        self.assertAlmostEqual(field.edge_length(0.0, 0.0, 3.0, 4.0), 5.0, places=9)
        self.assertAlmostEqual(field.edge_length(10.0, 20.0, 10.0, 98.0), 78.0, places=9)
        self.assertIsNone(field._grid)


class MetricFieldGridTests(unittest.TestCase):
    def _field(self) -> MetricField:
        import numpy as np
        from obsyc.agent.navigation._metric_export import metric_jacobian_to_meta

        grid = np.zeros((2, 2, 2, 2), dtype=np.float32)
        grid[..., 0, 0] = 1.0
        grid[..., 1, 1] = 2.0  # 列序 [d_east, d_south]：南向 10 -> 图面 dy=+20。
        meta = {
            "metric_jacobian": metric_jacobian_to_meta(grid),
            "canvas_w": 100.0, "canvas_h": 100.0,
        }
        return MetricField.from_meta(meta)

    def test_grid_load_and_north_sign(self) -> None:
        field = self._field()
        self.assertIsNotNone(field._grid)
        self.assertEqual(field.from_metric(0.0, 0.0, 10.0, 0.0), (10.0, 0.0))
        # 北向 10 -> 图面 -20（`+y` 朝南）；`to_metric` 必须还原北向为正。
        self.assertEqual(field.from_metric(0.0, 0.0, 0.0, 10.0), (0.0, -20.0))
        self.assertEqual(field.to_metric(0.0, 0.0, 0.0, -20.0), (0.0, 10.0))
        self.assertEqual(field.jacobian(0.0, 0.0), ((1.0, 0.0), (0.0, -2.0)))

    def test_grid_edge_length_uses_metric(self) -> None:
        field = self._field()
        self.assertAlmostEqual(field.edge_length(0.0, 0.0, 0.0, -20.0), 10.0, places=6)
        self.assertAlmostEqual(field.edge_length(0.0, 0.0, 10.0, 0.0), 10.0, places=6)


if __name__ == "__main__":
    unittest.main()

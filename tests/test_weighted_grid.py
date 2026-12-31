"""离线验证 `weighted_grid` 地形分层、暗角免疫、木桥打通、站位选择与保跳跃点 A*。"""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for p in (str(ROOT), str(ROOT / "agent")):
    if p not in sys.path:
        sys.path.insert(0, p)

from obsyc.agent.navigation.map_objects import BuildingObject, TreeObject
from obsyc.agent.navigation.weighted_grid import (
    TERRAIN_BRIDGE,
    TERRAIN_BUILDING,
    TERRAIN_CLIFF_1,
    TERRAIN_CLIFF_HIGH,
    TERRAIN_FLAT,
    TERRAIN_RIVER_NARROW,
    TERRAIN_WATER_DEEP,
    WeightedTraversableGrid,
    build_weighted_grid_from_panorama,
    choose_tree_approach_point,
    weighted_astar_plan,
)


class WeightedGridTests(unittest.TestCase):
    def test_bridge_opens_wide_river_and_narrow_river_is_jumpable(self) -> None:
        h, w = 240, 360
        img = np.full((h, w, 3), (242, 246, 243), dtype=np.uint8)
        # 垂直青绿宽河（宽 46px > max_jump_river_px=26）。
        river_bgr = (145, 175, 42)  # HSV≈(81,194,175), LAB_a≈82
        img[:, 120:166] = river_bgr
        # 棕色木桥跨过宽河（y=48..62）。
        bridge_bgr = (88, 130, 168)  # HSV≈(14,121,168), LAB_a≈134, LAB_b≈154
        img[48:62, 114:172] = bridge_bgr

        # 右侧另画一条窄河（宽 16px <= 26px）。
        img[:, 250:266] = river_bgr

        grid = build_weighted_grid_from_panorama(img, resolution_px=6, max_jump_river_px=26.0)
        self.assertGreater(int(np.count_nonzero(grid.terrain_code == TERRAIN_BRIDGE)), 0)
        self.assertGreater(int(np.count_nonzero(grid.terrain_code == TERRAIN_WATER_DEEP)), 0)
        self.assertGreater(int(np.count_nonzero(grid.terrain_code == TERRAIN_RIVER_NARROW)), 0)

        # 跨宽河必须绕行木桥（无 jump，且经过 TERRAIN_BRIDGE）。
        p_bridge = weighted_astar_plan(grid, (60.0, 190.0), (200.0, 190.0))
        self.assertTrue(p_bridge.reachable)
        min_y = min(wp.y for wp in p_bridge.waypoints)
        self.assertLess(min_y, 85.0)
        self.assertEqual(sum(1 for wp in p_bridge.waypoints if wp.jump), 0)

        # 跨窄河可跳跃通过，且简化后必须保留 jump=True 路点。
        p_narrow = weighted_astar_plan(grid, (210.0, 120.0), (310.0, 120.0), simplify=True)
        self.assertTrue(p_narrow.reachable)
        self.assertGreaterEqual(sum(1 for wp in p_narrow.waypoints if wp.jump), 1)

    def test_relative_cliff_immune_to_vignette_and_distinguishes_tiers(self) -> None:
        h, w = 220, 300
        # 强烈左右暗角渐变（右侧 L 降至 ~120，与悬崖绝对亮度重叠）。
        grad = np.linspace(245.0, 120.0, w, dtype=np.float32)[None, :, None]
        img = np.clip(np.repeat(grad, h, axis=0) * np.array([0.96, 1.0, 0.98]), 0, 255).astype(np.uint8)

        # 左侧 1 层矮崖（垂直暗带高 6px <= 1.4 * 9 = 12.6px，局部 dL≈60）。
        img[70:76, 30:130] = (145, 152, 148)
        # 中左多层陡崖（垂直暗带高 20px > 12.6px）。
        img[140:160, 30:130] = (135, 142, 138)

        grid = build_weighted_grid_from_panorama(img, resolution_px=6, single_tier_px=9.0, cliff_dl_thresh=24.0)
        # 右侧纯暗角雪地（x=200..290）不应出现任何悬崖误报。
        gx0, _ = grid.world_to_cell(200, 0)
        right_tc = grid.terrain_code[:, gx0:]
        self.assertEqual(int(np.count_nonzero(right_tc == TERRAIN_CLIFF_1)), 0)
        self.assertEqual(int(np.count_nonzero(right_tc == TERRAIN_CLIFF_HIGH)), 0)

        self.assertGreater(int(np.count_nonzero(grid.terrain_code == TERRAIN_CLIFF_1)), 0)
        self.assertGreater(int(np.count_nonzero(grid.terrain_code == TERRAIN_CLIFF_HIGH)), 0)

        # 建筑封堵 + npz 原子持久化往返。
        b = BuildingObject("bldg_0001", 240.0, 110.0, (220, 90, 40, 40), 1600.0)
        g2 = build_weighted_grid_from_panorama(img, buildings=[b], resolution_px=6)
        self.assertGreater(int(np.count_nonzero(g2.terrain_code == TERRAIN_BUILDING)), 0)
        with tempfile.TemporaryDirectory() as td:
            p = g2.save(Path(td) / "grid.npz")
            loaded = WeightedTraversableGrid.load(p)
            self.assertEqual(loaded.shape, g2.shape)
            self.assertEqual(loaded.resolution_px, g2.resolution_px)
            self.assertTrue(np.array_equal(loaded.terrain_code, g2.terrain_code))
            self.assertTrue(np.array_equal(loaded.jump_mask, g2.jump_mask))

    def test_blocked_edges_rerouting_and_open_approach_point(self) -> None:
        # 构造一条 1 格宽可跳矮崖横贯全图，并在最右端留平地缺口。
        gh, gw = 16, 20
        cost = np.ones((gh, gw), dtype=np.float32)
        jump = np.zeros((gh, gw), dtype=np.uint8)
        tcode = np.full((gh, gw), TERRAIN_FLAT, dtype=np.uint8)
        cost[8, :18] = 2.5
        jump[8, :18] = 1
        tcode[8, :18] = TERRAIN_CLIFF_1
        grid = WeightedTraversableGrid(cost=cost, jump_mask=jump, terrain_code=tcode, resolution_px=10)

        p1 = weighted_astar_plan(grid, (25.0, 25.0), (25.0, 135.0), simplify=True)
        self.assertTrue(p1.reachable)
        self.assertTrue(any(wp.jump for wp in p1.waypoints))

        # 动态封掉左侧所有跨崖边，迫使 A* 绕行右侧平地缺口。
        blocked = set()
        for x in range(18):
            for dx in (-1, 0, 1):
                if 0 <= x + dx < gw:
                    blocked.add(((x, 7), (x + dx, 8)))
        p2 = weighted_astar_plan(grid, (25.0, 25.0), (25.0, 135.0), blocked_edges=blocked, simplify=True)
        self.assertTrue(p2.reachable)
        self.assertFalse(any(wp.jump for wp in p2.waypoints))
        self.assertGreater(max(wp.x for wp in p2.waypoints), 175.0)

        # 双排密植树：左列树右侧紧贴右列树，站位点应偏向左侧开放通道。
        img = np.full((180, 240, 3), 240, dtype=np.uint8)
        trees = [
            TreeObject("t1", 100.0, 60.0, 100.0, 60.0, "fruit", True, 0.9, 3.5, (88, 48, 24, 24)),
            TreeObject("t2", 100.0, 90.0, 100.0, 90.0, "fruit", True, 0.9, 3.5, (88, 78, 24, 24)),
            TreeObject("t3", 100.0, 120.0, 100.0, 120.0, "fruit", True, 0.9, 3.5, (88, 108, 24, 24)),
            TreeObject("t4", 128.0, 60.0, 128.0, 60.0, "fruit", True, 0.9, 3.5, (116, 48, 24, 24)),
            TreeObject("t5", 128.0, 90.0, 128.0, 90.0, "fruit", True, 0.9, 3.5, (116, 78, 24, 24)),
            TreeObject("t6", 128.0, 120.0, 128.0, 120.0, "fruit", True, 0.9, 3.5, (116, 108, 24, 24)),
        ]
        g_orch = build_weighted_grid_from_panorama(img, trees=trees, resolution_px=6)
        ax, ay = choose_tree_approach_point(g_orch, 100.0, 90.0, standoff_px=16.0)
        self.assertLess(ax, 100.0)
        self.assertTrue(g_orch.is_walkable(*g_orch.world_to_cell(ax, ay)))

    def test_waterfall_pinch_and_border_wide_river_not_jumpable(self) -> None:
        h, w = 260, 320
        img = np.full((h, w, 3), (242, 246, 243), dtype=np.uint8)
        river_bgr = (145, 175, 42)
        bridge_bgr = (88, 130, 168)
        # 顶到底贯通的宽河（48px），在 y=140..162 处因瀑布落差收束至 20px (< 26px) 且横贯 1 层灰崖。
        img[:, 136:184] = river_bgr
        img[140:162, 136:150] = (242, 246, 243)
        img[140:162, 170:184] = (242, 246, 243)
        img[146:153, 40:150] = (140, 148, 144)
        img[146:153, 170:280] = (140, 148, 144)
        # 上游木桥（y=48..62）。
        img[48:62, 130:190] = bridge_bgr

        grid = build_weighted_grid_from_panorama(img, resolution_px=6, max_jump_river_px=26.0)
        # 顶边/底边宽河端头与瀑布缩颈均不得出现假窄河。
        self.assertEqual(int(np.count_nonzero(grid.terrain_code[:4, :] == TERRAIN_RIVER_NARROW)), 0)
        self.assertEqual(int(np.count_nonzero(grid.terrain_code[-4:, :] == TERRAIN_RIVER_NARROW)), 0)
        wf_y0, wf_y1 = grid.world_to_cell(0, 136)[1], grid.world_to_cell(0, 166)[1] + 1
        self.assertEqual(int(np.count_nonzero(grid.terrain_code[wf_y0:wf_y1, :] == TERRAIN_RIVER_NARROW)), 0)

        # 瀑布两侧寻路必须绕行木桥，不能跳瀑布。
        path = weighted_astar_plan(grid, (110.0, 150.0), (210.0, 150.0))
        self.assertTrue(path.reachable)
        self.assertLess(min(wp.y for wp in path.waypoints), 80.0)
        used_nriv = sum(
            1 for wp in path.waypoints
            if grid.terrain_code[grid.world_to_cell(wp.x, wp.y)[1], grid.world_to_cell(wp.x, wp.y)[0]] == TERRAIN_RIVER_NARROW
        )
        self.assertEqual(used_nriv, 0)


if __name__ == "__main__":
    unittest.main()

"""离线验证迁入的 `agent/navigation/` 通用寻路底座向后兼容性与核心功能。"""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for p in (str(ROOT), str(ROOT / "agent")):
    if p not in sys.path:
        sys.path.insert(0, p)

import obsyc.agent.navigation as navigation
from obsyc.agent.navigation import models
from obsyc.agent.navigation.map_panorama import ISLAND_2D_CONFIG, IslandPanoramaCache
from obsyc.agent.navigation.map_session import is_map_overlay_frame


class NavigationBaseTests(unittest.TestCase):
    def test_models_preserves_upstream_and_new_contracts(self) -> None:
        # 上游 v0.1.18 路线与异常符号完整保留。
        for name in (
            "NavigationError",
            "GameWindowClosed",
            "NavigationStuckError",
            "MINIMAP_POSITION_SCORE",
            "MINIMAP_CENTER",
            "MINIMAP_RADIUS",
            "MapSpec",
            "maps",
            "Point",
            "Route",
            "parse_route",
            "load_route",
        ):
            self.assertTrue(hasattr(models, name), f"missing upstream symbol: {name}")
            self.assertTrue(hasattr(navigation, name), f"missing __init__ symbol: {name}")

        route = models.parse_route(
            {
                "schema_version": 3,
                "id": "demo",
                "map": "home",
                "points": [{"x": 10, "y": 20, "jump": True}],
            }
        )
        self.assertEqual(route.id, "demo")
        self.assertTrue(route.points[0].jump)

        # feature/future 数据契约与可选 yaw_deg。
        pose_default = models.MapPose(x=12.0, y=34.0, mode="pano")
        self.assertIsNone(pose_default.yaw_deg)
        pose_yaw = models.MapPose(x=12.0, y=34.0, yaw_deg=182.5, mode="arrow")
        self.assertAlmostEqual(pose_yaw.yaw_deg, 182.5)

        for proto in (
            "MotionDriver",
            "TerrainProvider",
            "MapSession",
            "MapLocator",
            "OdometryTracker",
            "NavStrategy",
        ):
            self.assertTrue(hasattr(models, proto), f"missing Protocol: {proto}")

    def test_inlined_is_map_overlay_frame(self) -> None:
        # 合法 M 图深灰底栏 BGR=(59, 64, 65)。
        map_frame = np.full((720, 1280, 3), (180, 200, 210), dtype=np.uint8)
        map_frame[650:715, :, :] = (59, 64, 65)
        self.assertTrue(is_map_overlay_frame(map_frame))

        # 夜晚冷偏蓝沙滩 BGR=(66, 65, 60)（R < B）必须返回 False。
        beach = np.full((720, 1280, 3), (66, 65, 60), dtype=np.uint8)
        self.assertFalse(is_map_overlay_frame(beach))
        self.assertFalse(is_map_overlay_frame(np.zeros((0, 0, 3), dtype=np.uint8)))

    def test_beacon_nav_reexports_map_layout_constants(self) -> None:
        from obsyc.agent.navigation import beacon_nav, map_session
        for name in (
            "MAP_CLOSE_PT",
            "MAP_HEADER_ROI",
            "MAP_PORTRAIT_XS",
            "MAP_PORTRAIT_Y",
            "MAP_TABS_ROI",
            "MAP_TRACK_BTN_FALLBACK",
            "MAP_TRACK_BTN_ROI",
        ):
            self.assertEqual(getattr(beacon_nav, name), getattr(map_session, name))

    def test_panorama_hooks_tile_preprocessor_and_player_mask(self) -> None:
        rng = np.random.default_rng(42)
        world = rng.integers(80, 200, size=(320, 640, 3), dtype=np.uint8)
        # 制造 1280x720 合成帧（将视口放入 PANO_VIEWPORT_ROI=(90,72,1120,398) 的缩放/子区）。
        cache = IslandPanoramaCache(
            config=ISLAND_2D_CONFIG,
            viewport_roi=(0, 0, 240, 180),
            scale=1.0,
        )
        f0 = np.full((720, 1280, 3), 120, dtype=np.uint8)
        f1 = np.full((720, 1280, 3), 120, dtype=np.uint8)
        f0[0:180, 0:240] = world[20:200, 0:240]
        f1[0:180, 0:240] = world[20:200, 80:320]
        # 在 f0 重叠区画一个亮红“玩家方块”，f1 同一世界位置无此方块。
        f0[70:95, 130:155] = (0, 0, 255)

        pre_calls = [0]

        def _pre(strip: np.ndarray) -> np.ndarray:
            pre_calls[0] += 1
            return strip.copy()

        def _pmask(strip: np.ndarray) -> np.ndarray:
            return (strip[:, :, 2] > 240) & (strip[:, :, 0] < 20)

        pano, meta = cache.stitch_tiles(
            [f0, f1],
            shifts=[(-80.0, 0.0)],
            tile_preprocessor=_pre,
            player_mask_fn=_pmask,
        )
        self.assertEqual(pre_calls[0], 2)
        self.assertEqual(meta["tile_count"], 2)
        # 重叠区像素应优先采纳 f1 背景，红色通道远低于 255。
        patch_r = float(np.mean(pano[72:93, 132:153, 2]))
        expected_r = float(np.mean(world[92:113, 132:153, 2]))
        self.assertLess(abs(patch_r - expected_r), 10.0)

        ok, vx, vy, conf = cache.match_frame(
            f0, min_conf=0.5, tile_preprocessor=_pre, player_mask_fn=_pmask
        )
        self.assertTrue(ok)
        self.assertAlmostEqual(vx, 0.0, delta=2.0)
        self.assertAlmostEqual(vy, 0.0, delta=2.0)
        self.assertGreaterEqual(conf, 0.7)


if __name__ == "__main__":
    unittest.main()

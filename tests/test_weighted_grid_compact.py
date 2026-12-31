"""P0 紧凑建筑栅格化回归：只封掩膜前景（+2 px），外接框空白角落保持可通行。

旧实现 `bldg_mask[y0:y1, x0:x1] = True` 会把 L 形河道/环状海岸围出的平地整块封死。
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for p in (str(ROOT), str(ROOT / "agent")):
    if p not in sys.path:
        sys.path.insert(0, p)

from obsyc.agent.navigation.map_objects import BuildingObject
from obsyc.agent.navigation.weighted_grid import (
    TERRAIN_BUILDING,
    WeightedTraversableGrid,
    build_weighted_grid_from_panorama,
    capture_building_mask,
    decode_building_mask,
    encode_building_mask,
)


def _l_shape_mask() -> np.ndarray:
    """60x60 外接框内的 L 形建筑：左竖条 + 下横条，右上角为可按图行走的空白。"""
    mask = np.zeros((60, 60), dtype=np.uint8)
    mask[:, :20] = 1
    mask[40:, :] = 1
    return mask


def _pano() -> np.ndarray:
    return np.full((320, 320, 3), (205, 215, 210), dtype=np.uint8)


class CompactBuildingGridTests(unittest.TestCase):
    def _grid(self, buildings: list) -> WeightedTraversableGrid:
        return build_weighted_grid_from_panorama(_pano(), buildings=buildings, resolution_px=6)

    def test_masked_building_keeps_bbox_corner_walkable(self) -> None:
        bldg = BuildingObject("bldg_0001", 90.0, 90.0, (60, 60, 60, 60), 2000.0, mask=_l_shape_mask())
        grid = self._grid([bldg])
        for xy in ((65.0, 65.0), (70.0, 95.0)):
            self.assertFalse(grid.is_walkable(*grid.world_to_cell(*xy)), f"foreground {xy} must stay blocked")
        self.assertTrue(grid.is_walkable(*grid.world_to_cell(100.0, 70.0)), "empty bbox corner must stay walkable")
        self.assertGreater(int(np.count_nonzero(grid.terrain_code == TERRAIN_BUILDING)), 0)

    def test_bbox_fallback_still_blocks_whole_rectangle(self) -> None:
        bldg = BuildingObject("bldg_0001", 90.0, 90.0, (60, 60, 60, 60), 2000.0)
        grid = self._grid([bldg])
        self.assertFalse(grid.is_walkable(*grid.world_to_cell(100.0, 70.0)))
        self.assertFalse(grid.is_walkable(*grid.world_to_cell(65.0, 65.0)))

    def test_compact_rasterization_uses_fewer_cells_than_bbox(self) -> None:
        masked = self._grid([BuildingObject("b", 90.0, 90.0, (60, 60, 60, 60), 2000.0, mask=_l_shape_mask())])
        legacy = self._grid([BuildingObject("b", 90.0, 90.0, (60, 60, 60, 60), 2000.0)])
        n_masked = int(np.count_nonzero(masked.terrain_code == TERRAIN_BUILDING))
        n_legacy = int(np.count_nonzero(legacy.terrain_code == TERRAIN_BUILDING))
        self.assertGreater(n_legacy, 0)
        self.assertLess(n_masked, n_legacy)

    def test_encoded_mask_dict_rasterizes_like_object(self) -> None:
        bldg = BuildingObject("bldg_0001", 90.0, 90.0, (60, 60, 60, 60), 2000.0, mask=_l_shape_mask())
        from_obj = self._grid([bldg])
        from_json = self._grid([json.loads(json.dumps(bldg.to_dict()))])
        self.assertTrue(np.array_equal(from_obj.terrain_code, from_json.terrain_code))

    def test_dilation_extends_only_two_pixels(self) -> None:
        # 30x30 外接框中心 10x10 实心掩膜；2 px 膨胀后前景应止于 x=72。
        mask = np.zeros((30, 30), dtype=np.uint8)
        mask[10:20, 10:20] = 1
        bldg = BuildingObject("bldg_0003", 65.0, 65.0, (50, 50, 30, 30), 100.0, mask=mask)
        grid = build_weighted_grid_from_panorama(_pano()[:160, :160], buildings=[bldg], resolution_px=4)
        self.assertFalse(grid.is_walkable(*grid.world_to_cell(62.0, 62.0)))
        self.assertFalse(grid.is_walkable(*grid.world_to_cell(70.0, 62.0)), "2 px dilation must cover x=70")
        self.assertTrue(grid.is_walkable(*grid.world_to_cell(72.0, 62.0)), "beyond 2 px dilation must stay walkable")
        self.assertTrue(grid.is_walkable(*grid.world_to_cell(75.0, 55.0)))

    def test_mask_codec_caps_resolution_and_json_size(self) -> None:
        big = np.zeros((160, 80), dtype=np.uint8)
        big[20:140, 10:70] = 1
        small, polygon = capture_building_mask(big, 300, 400)
        self.assertIsNotNone(small)
        self.assertLessEqual(max(small.shape), 64)
        self.assertIsNotNone(polygon)
        self.assertGreaterEqual(len(polygon), 3)
        payload = encode_building_mask(small)
        self.assertEqual(payload["w"], int(small.shape[1]))
        self.assertEqual(payload["h"], int(small.shape[0]))
        self.assertLess(len(json.dumps(payload)), 400)
        self.assertTrue(np.array_equal(decode_building_mask(payload), small))
        self.assertIsNone(decode_building_mask({"w": 4, "h": 4, "z": "not-base64"}))


if __name__ == "__main__":
    unittest.main()

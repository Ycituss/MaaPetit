"""P0 跨色温检测回归：白平衡、冠干剥离、参考冠幅下界与旧 `objects.json` 兼容。

用户底图（夜间护眼暖色温）蓝通道约 -22%，旧实现把棕树干/暖影并进树冠、
参考冠幅坍缩后整岛真树被打成 BUILDING（2 树 / 267 建筑）。
本文件只做离线重放，不依赖游戏窗口。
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

from obsyc.agent.navigation.map_objects import (
    BuildingObject,
    ClassicalVoxelObjectDetector,
    MapObjectResult,
)

import os
USER_PANO = Path(os.environ.get("OBSYC_BENCH_USER_PANO", "__nonexistent_user_pano__.png"))
AUTHOR_PANO = Path(os.environ.get("OBSYC_BENCH_AUTHOR_PANO", "__nonexistent_author_pano__.png"))
USER_SIZE = (2135, 2172)


def _imread_unicode(path: Path) -> np.ndarray | None:
    """`cv2.imread` 在 Windows 非 ASCII 路径上会静默失败，改用 `imdecode`。"""
    try:
        buf = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size else None


def _warm_cast(bgr: np.ndarray, blue_gain: float = 0.78) -> np.ndarray:
    out = bgr.astype(np.float32)
    out[:, :, 0] *= float(blue_gain)
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def _draw_tree(img: np.ndarray, x: int, y: int, size: int = 24) -> tuple[int, int]:
    """画体素绿冠 + 正下方居中细暗树干，返回树干顶端 y（用于验证冠干未粘连）。"""
    cv2.rectangle(img, (x, y), (x + size - 1, y + size - 1), (128, 206, 178), -1)
    grad = np.linspace(1.06, 0.90, size, dtype=np.float32)[:, None, None]
    img[y : y + size, x : x + size] = np.clip(img[y : y + size, x : x + size].astype(np.float32) * grad, 0, 255).astype(np.uint8)
    tw, th = max(6, int(size * 0.48)), max(5, int(size * 0.30))
    tx = x + (size - tw) // 2
    cv2.rectangle(img, (tx, y + size), (tx + tw - 1, y + size + th - 1), (85, 92, 62), -1)
    return y + size


class CrossWhiteBalanceTests(unittest.TestCase):
    def test_user_pano_detects_at_least_45_trees(self) -> None:
        if not USER_PANO.exists():
            self.skipTest(f"missing live probe pano: {USER_PANO}")
        raw = cv2.imread(str(USER_PANO), cv2.IMREAD_COLOR)
        self.assertIsNotNone(raw)
        pano = cv2.resize(raw, USER_SIZE, interpolation=cv2.INTER_AREA)
        res = ClassicalVoxelObjectDetector().detect(pano, meta=None)
        wb = res.meta.get("white_balance") or {}
        gains = [float(g) for g in wb.get("gains", ())]
        print(
            f"\n[user_pano] trees={len(res.trees)} buildings={len(res.buildings)} "
            f"canopy_px={res.meta.get('canopy_px')} a_ref={res.meta.get('a_ref')} "
            f"wb_applied={wb.get('applied')} gains={gains}",
            flush=True,
        )
        # 暖偏检测：蓝通道增益应显著 >1，且所有通道增益受限于 [0.80, 1.35]。
        self.assertTrue(bool(wb.get("applied")), "暖色温底图应触发白平衡")
        self.assertEqual(len(gains), 3)
        self.assertGreater(gains[0], 1.05)
        for g in gains:
            self.assertGreaterEqual(g, 0.80 - 1e-6)
            self.assertLessEqual(g, 1.35 + 1e-6)
        self.assertGreaterEqual(len(res.trees), 45)
        # 参考冠幅不得再坍缩到 16.9 px（旧故障值），否则 a_ref 会把真树挤进建筑分支。
        self.assertGreaterEqual(float(res.meta.get("canopy_px", 0.0)), 20.5)
        # 实机 `island_map` 会透传 `unwarp.y_stretch`；v2 底图已是 1:1，不能把方正树冠再乘一次 ys（Carbon B2）。
        res_ys = ClassicalVoxelObjectDetector().detect(pano, meta={"scale": 1.0, "unwarp": {"y_stretch": 1.31}})
        self.assertGreaterEqual(len(res_ys.trees), 45)
        self.assertAlmostEqual(float(res_ys.meta.get("canopy_px", 0.0)), 20.5, places=1)

    def test_author_pano_with_synthetic_warm_cast_keeps_trees(self) -> None:
        if not AUTHOR_PANO.exists():
            self.skipTest(f"missing author pano: {AUTHOR_PANO}")
        raw = _imread_unicode(AUTHOR_PANO)
        self.assertIsNotNone(raw)
        warm = _warm_cast(raw)
        res = ClassicalVoxelObjectDetector().detect(warm, meta=None)
        gains = [float(g) for g in (res.meta.get("white_balance") or {}).get("gains", ())]
        print(
            f"\n[author_warm] trees={len(res.trees)} buildings={len(res.buildings)} "
            f"canopy_px={res.meta.get('canopy_px')} gains={gains}",
            flush=True,
        )
        self.assertTrue(bool((res.meta.get("white_balance") or {}).get("applied")))
        self.assertGreater(gains[0], 1.05)
        # 能检出的树必然在冠框外找到了细暗树干（_detect_trunk_below 通过），
        # 因此 tree 数 > 0 即证明暖偏下树干没有被 canopy_bool 吞掉。
        self.assertGreaterEqual(len(res.trees), 40)
        self.assertLess(len(res.buildings), 40)

    def test_author_pano_with_unwarp_y_stretch_keeps_trees(self) -> None:
        """运行期 `island_map` 会透传 `meta.unwarp.y_stretch`；补偿后不能把真树卡掉。"""
        if not AUTHOR_PANO.exists():
            self.skipTest(f"missing author pano: {AUTHOR_PANO}")
        raw = _imread_unicode(AUTHOR_PANO)
        self.assertIsNotNone(raw)
        res = ClassicalVoxelObjectDetector().detect(_warm_cast(raw), meta={"unwarp": {"y_stretch": 1.345}})
        self.assertGreaterEqual(len(res.trees), 60)
        self.assertLess(len(res.buildings), 40)
        self.assertGreaterEqual(float(res.meta.get("canopy_px", 0.0)), 20.5)

    def test_yellow_sand_without_neutral_reference_skips_white_balance(self) -> None:
        # 无雪春夏岛只有高饱和黄沙滩（S≈105~155）时没有中性白点；不得把沙滩当白点强拉蓝通道（Carbon B3）。
        sand = np.zeros((240, 320, 3), dtype=np.uint8)
        sand[:, :] = (140, 212, 238)
        res = ClassicalVoxelObjectDetector().detect(sand, meta=None)
        wb = res.meta.get("white_balance") or {}
        self.assertFalse(bool(wb.get("applied")))
        self.assertEqual([round(float(g), 3) for g in wb.get("gains", ())], [1.0, 1.0, 1.0])

    def test_warm_cast_canopy_bbox_excludes_trunk_pixels(self) -> None:
        img = np.full((260, 440, 3), (240, 245, 242), dtype=np.uint8)
        trunk_tops = [_draw_tree(img, 40, 40), _draw_tree(img, 140, 40), _draw_tree(img, 240, 40)]
        warm = _warm_cast(img)
        res = ClassicalVoxelObjectDetector().detect(warm, meta=None)
        self.assertEqual(len(res.trees), 3)
        by_x = sorted(res.trees, key=lambda t: t.x)
        for tree, trunk_top in zip(by_x, trunk_tops):
            x, y, bw, bh = tree.bbox
            self.assertLessEqual(y + bh, trunk_top + 2, f"tree@{x},{y} bbox swallowed trunk rows")
            self.assertLessEqual(bh, 30)

    def test_legacy_objects_json_without_mask_still_loads(self) -> None:
        legacy = {
            "detector": "classical_voxel_v1",
            "trees": [
                {
                    "id": "tree_0007", "x": 100.0, "y": 100.0,
                    "approach_x": 115.0, "approach_y": 100.0,
                    "species": "fruit", "has_fruit_now": True,
                    "confidence": 0.92, "dot_score": 3.8,
                    "bbox": [88, 88, 24, 24], "detector": "classical_voxel_v1", "removed": False,
                }
            ],
            "buildings": [
                {
                    "id": "bldg_0001", "x": 220.0, "y": 140.0,
                    "bbox": [200, 120, 40, 40], "area": 1600.0,
                    "kind": "colored_roof", "confidence": 0.85,
                }
            ],
            "meta": {"canopy_px": 22.0},
        }
        res = MapObjectResult.from_dict(json.loads(json.dumps(legacy)))
        self.assertEqual(len(res.trees), 1)
        self.assertEqual(res.trees[0].species, "fruit")
        bldg = res.buildings[0]
        self.assertIsNone(bldg.mask)
        self.assertIsNone(bldg.polygon)
        out = bldg.to_dict()
        self.assertNotIn("mask", out)
        self.assertNotIn("polygon", out)
        again = BuildingObject.from_dict(out)
        self.assertEqual(again.bbox, (200, 120, 40, 40))
        self.assertIsNone(again.mask)

    def test_building_mask_roundtrip_is_compact(self) -> None:
        mask = np.zeros((60, 60), dtype=np.uint8)
        mask[:, :20] = 1
        mask[40:, :] = 1
        bldg = BuildingObject(
            "bldg_0002", 90.0, 90.0, (60, 60, 60, 60), 2000.0,
            mask=mask, polygon=((60.0, 60.0), (80.0, 60.0), (80.0, 120.0)),
        )
        data = bldg.to_dict()
        self.assertEqual(data["mask"]["w"], 60)
        self.assertEqual(data["mask"]["h"], 60)
        payload = json.dumps(data["mask"])
        self.assertLess(len(payload), 300, "单栋掩膜 JSON 应保持在数百字节内")
        self.assertEqual(data["polygon"][0], [60, 60])
        loaded = BuildingObject.from_dict(json.loads(json.dumps(data)))
        self.assertIsNotNone(loaded.mask)
        self.assertTrue(np.array_equal(loaded.mask, mask))
        self.assertEqual(loaded.polygon, bldg.polygon)

    def test_neutral_scene_reports_unity_gains(self) -> None:
        img = np.full((180, 240, 3), (238, 240, 239), dtype=np.uint8)
        res = ClassicalVoxelObjectDetector().detect(img, meta=None)
        wb = res.meta.get("white_balance") or {}
        self.assertFalse(bool(wb.get("applied")))
        for g in wb.get("gains", ()):
            self.assertAlmostEqual(float(g), 1.0, delta=0.03)


if __name__ == "__main__":
    unittest.main()

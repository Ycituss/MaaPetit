"""离线验证 `map_objects` 树/果树/绿顶屋/圆顶屋分离、增量保种与诊断渲染。"""
from __future__ import annotations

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
    ClassicalVoxelObjectDetector,
    MapObjectResult,
    TreeObject,
    merge_objects_incremental,
    render_diagnostic_overlay,
)
from obsyc.agent.navigation.weighted_grid import build_weighted_grid_from_panorama


def _draw_tree(
    img: np.ndarray,
    x: int,
    y: int,
    size: int = 24,
    *,
    fruit: bool = False,
    blue_fruit: bool = False,
    dark_factor: float = 1.0,
) -> None:
    """绘制体素圆角方树冠 + 正下方居中细暗树干。"""
    base = np.array([128, 206, 178], dtype=np.float32) * dark_factor  # HSV≈(42,97,206)
    col = tuple(int(np.clip(v, 0, 255)) for v in base)
    cv2.rectangle(img, (x, y), (x + size - 1, y + size - 1), col, -1)
    # 轻微 3D 明暗渐变，模拟平滑普通树受光面→阴影面。
    grad = np.linspace(1.06, 0.90, size, dtype=np.float32)[:, None, None]
    patch = np.clip(img[y : y + size, x : x + size].astype(np.float32) * grad, 0, 255).astype(np.uint8)
    img[y : y + size, x : x + size] = patch
    # 居中细暗树干。
    tw = max(6, int(size * 0.48))
    th = max(5, int(size * 0.30))
    tx = x + (size - tw) // 2
    t_col = tuple(int(np.clip(v * dark_factor, 10, 255)) for v in (85, 92, 62))
    cv2.rectangle(img, (tx, y + size), (tx + tw - 1, y + size + th - 1), t_col, -1)

    if fruit:
        # 离散橙红果实斑点（抬升 CIE a* 局部正 DoG）。
        f_col = tuple(int(np.clip(v * dark_factor, 0, 255)) for v in (105, 168, 225))
        for dx, dy in ((7, 7), (15, 8), (10, 14), (17, 15)):
            cv2.circle(img, (x + dx, y + dy), 2, f_col, -1)
    elif blue_fruit:
        b_col = tuple(int(np.clip(v * dark_factor, 0, 255)) for v in (235, 165, 130))
        for dx, dy in ((7, 7), (16, 8), (11, 15)):
            cv2.circle(img, (x + dx, y + dy), 2, b_col, -1)


class MapObjectsTests(unittest.TestCase):
    def test_detects_plain_fruit_and_rejects_same_hue_houses(self) -> None:
        # 模拟带右侧暗角的雪地底图。
        h, w = 260, 440
        img = np.full((h, w, 3), (240, 245, 242), dtype=np.uint8)
        vignette = np.linspace(1.0, 0.58, w, dtype=np.float32)[None, :, None]
        img = np.clip(img.astype(np.float32) * vignette, 0, 255).astype(np.uint8)

        # 3 棵普通树（含 1 棵在右侧暗角中）+ 2 棵橙红果树 + 1 棵蓝果树。
        _draw_tree(img, 30, 40, fruit=False)
        _draw_tree(img, 90, 40, fruit=False)
        _draw_tree(img, 360, 170, fruit=False, dark_factor=0.62)
        _draw_tree(img, 30, 120, fruit=True)
        _draw_tree(img, 90, 120, fruit=True)
        _draw_tree(img, 150, 120, blue_fruit=True)

        # 河东同色高饱和绿顶屋（无树干、长方形、带亮屋脊）。
        cv2.rectangle(img, (230, 35), (259, 84), (82, 210, 170), -1)
        cv2.rectangle(img, (230, 56), (259, 60), (165, 245, 225), -1)

        # 右上圆顶绿屋（大面积 + 低实心度/等宽棕色墙体）。
        cv2.circle(img, (355, 65), 19, (112, 182, 155), -1)
        cv2.rectangle(img, (336, 75), (374, 102), (75, 108, 138), -1)

        det = ClassicalVoxelObjectDetector()
        res = det.detect(img, meta={"canopy_px": 24.0})
        self.assertEqual(len(res.trees), 6)
        self.assertEqual(sum(t.species == "fruit" for t in res.trees), 3)
        self.assertEqual(sum(t.species == "plain" for t in res.trees), 3)
        self.assertGreaterEqual(len(res.buildings), 2)

        # 诊断图渲染无异常且尺寸一致。
        grid = build_weighted_grid_from_panorama(img, buildings=res.buildings, trees=res.trees, resolution_px=6)
        diag = render_diagnostic_overlay(img, grid, res, overrides={"excluded_ids": [res.trees[0].id]})
        self.assertEqual(diag.shape, img.shape)

    def test_merge_objects_preserves_shaken_fruit_species_and_id(self) -> None:
        old = MapObjectResult(
            trees=[
                TreeObject("tree_0007", 100.0, 100.0, 115.0, 100.0, "fruit", True, 0.92, 3.8, (88, 88, 24, 24)),
                TreeObject("tree_0008", 200.0, 100.0, 215.0, 100.0, "plain", False, 0.88, 2.1, (188, 88, 24, 24)),
                TreeObject("tree_0009", 300.0, 100.0, 315.0, 100.0, "plain", False, 0.85, 2.0, (288, 88, 24, 24)),
            ]
        )
        # 底图平移 (+10, -5)：tree_0007 摇光后新检出为 plain，tree_0009 被铲除，新增 1 棵树。
        new = MapObjectResult(
            trees=[
                TreeObject("tree_0001", 112.0, 94.0, 126.0, 94.0, "plain", False, 0.85, 2.2, (100, 82, 24, 24)),
                TreeObject("tree_0002", 209.0, 96.0, 224.0, 96.0, "plain", False, 0.87, 2.0, (197, 84, 24, 24)),
                TreeObject("tree_0003", 50.0, 50.0, 66.0, 50.0, "fruit", True, 0.91, 4.1, (38, 38, 24, 24)),
            ]
        )
        merged = merge_objects_incremental(old, new, shift_xy=(10.0, -5.0), match_radius_px=12.0)
        by_id = {t.id: t for t in merged.trees}
        self.assertIn("tree_0007", by_id)
        self.assertEqual(by_id["tree_0007"].species, "fruit")
        self.assertFalse(by_id["tree_0007"].has_fruit_now)
        self.assertIn("tree_0008", by_id)
        self.assertNotIn("tree_0009", by_id)
        self.assertEqual(merged.meta["removed_ids"], ["tree_0009"])
        self.assertEqual(merged.meta["preserved_fruit_count"], 1)
        self.assertEqual(len(merged.trees), 3)

    def test_detects_cyan_roof_with_skylight_gap_as_building(self) -> None:
        from obsyc.agent.navigation.weighted_grid import weighted_astar_plan

        img = np.full((220, 260, 3), (242, 246, 243), dtype=np.uint8)
        # 模拟中等饱和度青色屋顶 (H≈88, S≈104)，内部带浅色天窗/屋脊空洞与边缘小缺口。
        cv2.rectangle(img, (105, 70), (149, 134), (190, 198, 118), -1)
        cv2.rectangle(img, (117, 88), (137, 114), (226, 232, 228), -1)
        cv2.rectangle(img, (105, 98), (118, 104), (226, 232, 228), -1)

        res = ClassicalVoxelObjectDetector().detect(img, meta={"canopy_px": 22.0})
        self.assertEqual(len(res.trees), 0)
        self.assertTrue(any(b.kind == "colored_roof" for b in res.buildings))

        grid = build_weighted_grid_from_panorama(img, buildings=res.buildings, trees=res.trees, resolution_px=6)
        path = weighted_astar_plan(grid, (80.0, 102.0), (175.0, 102.0), simplify=False)
        self.assertTrue(path.reachable)
        # 路径不得穿过房屋内部区域。
        inside = [wp for wp in path.waypoints if 108 <= wp.x <= 146 and 74 <= wp.y <= 130]
        self.assertEqual(inside, [])


if __name__ == "__main__":
    unittest.main()

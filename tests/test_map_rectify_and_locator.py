"""离线验证 `map_rectify` 与 `player_locator` 的核心几何、指纹与 3-DOF 定位。"""
from __future__ import annotations

import math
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

from obsyc.agent.navigation.island_cache import IslandCacheStore
from obsyc.agent.navigation.map_rectify import (
    RectifyConfig,
    build_island_id,
    build_player_overlay_mask,
    build_trapezoid_homography,
    compute_center_dhash,
    estimate_trapezoid_from_image,
    mask_player_overlay,
    match_existing_island_id,
    rectify_map_tile,
    transform_points,
)
from obsyc.agent.navigation.player_locator import (
    FEET_BACK_OFFSET_RATIO,
    _extract_yaw_from_contour,
    build_spiral_offsets,
    compute_directed_swipes,
    detect_map_player_arrow,
    detect_map_player_pose,
    detect_map_player_poses,
    is_star_sea_island,
    match_self_player_pose,
)


def _draw_flat_orange_triangle(
    canvas: np.ndarray,
    center: tuple[float, float],
    yaw_deg: float,
    *,
    base_half: float = 18.0,
    height: float = 20.0,
    color_bgr: tuple[int, int, int] = (118, 175, 255),
) -> None:
    """在画布上绘制扁宽等腰亮橙朝向三角（默认色接近冬季高光实测 HSV=(16,136,255), LAB_a≈144）。"""
    rad = math.radians(yaw_deg)
    fwd = np.array([math.sin(rad), -math.cos(rad)], dtype=np.float64)
    right = np.array([math.cos(rad), math.sin(rad)], dtype=np.float64)
    c = np.array(center, dtype=np.float64)
    apex = c + fwd * (height * 0.65)
    base_mid = c - fwd * (height * 0.35)
    p1 = base_mid - right * base_half
    p2 = base_mid + right * base_half
    pts = np.round(np.array([apex, p1, p2])).astype(np.int32)
    cv2.fillConvexPoly(canvas, pts, color_bgr)


class MapRectifyAndLocatorTests(unittest.TestCase):
    def test_trapezoid_homography_straightens_converging_lines(self) -> None:
        w, h = 1024, 489
        r = 0.896
        cx_ratio = 0.473
        cx = cx_ratio * (w - 1)
        h_mat = build_trapezoid_homography(w, h, top_width_ratio=r, center_x_ratio=cx_ratio)

        # 在原始梯形图上构造两条对称收敛垂直线（y=0 更靠近 cx，y=h-1 更宽）。
        x_bot_l, x_bot_r = 120.0, 820.0
        x_top_l = cx + (x_bot_l - cx) * r
        x_top_r = cx + (x_bot_r - cx) * r
        warped = transform_points([(x_top_l, 0.0), (x_bot_l, h - 1.0), (x_top_r, 0.0), (x_bot_r, h - 1.0)], h_mat)
        self.assertAlmostEqual(warped[0, 0], warped[1, 0], delta=0.5)
        self.assertAlmostEqual(warped[2, 0], warped[3, 0], delta=0.5)
        # 顶角不裁切，保留在画布内。
        corners = transform_points([(0, 0), (w - 1, 0), (w - 1, h - 1), (0, h - 1)], h_mat)
        self.assertTrue(np.all(corners[:, 0] >= -0.01) and np.all(corners[:, 0] <= w - 0.99))

        # 恒等退化。
        eye = build_trapezoid_homography(640, 360, top_width_ratio=1.0)
        self.assertTrue(np.allclose(eye, np.eye(3)))

        # 不同宽高比（1280x720 更高）收敛更明显。
        h_720 = build_trapezoid_homography(1280, 720, top_width_ratio=0.896, center_x_ratio=0.473)
        bl_720 = transform_points([(0.0, 719.0)], h_720)[0, 0] / 1279.0
        bl_ref = transform_points([(0.0, 488.0)], h_mat)[0, 0] / 1023.0
        self.assertGreater(bl_720, bl_ref)

    def test_estimate_trapezoid_fallback_and_synthetic_fit(self) -> None:
        # 空白图像优雅回退默认参数。
        blank = np.full((300, 600, 3), 200, dtype=np.uint8)
        cfg_fb = estimate_trapezoid_from_image(blank)
        self.assertEqual(cfg_fb.source, "default")
        self.assertAlmostEqual(cfg_fb.top_width_ratio, RectifyConfig().top_width_ratio)

        # 构造带清晰梯形网格竖线的合成图，应估算出接近 0.88 的 top_width_ratio。
        w, h = 800, 400
        cx = 400.0
        true_r = 0.88
        grid_img = np.full((h, w, 3), 235, dtype=np.uint8)
        for xb in (80, 160, 240, 320, 480, 560, 640, 720):
            xt = cx + (xb - cx) * true_r
            cv2.line(grid_img, (int(round(xt)), 20), (int(xb), h - 20), (40, 40, 40), 2)
        est = estimate_trapezoid_from_image(grid_img)
        self.assertEqual(est.source, "estimated")
        self.assertAlmostEqual(est.top_width_ratio, true_r, delta=0.03)
        self.assertAlmostEqual(est.center_x_ratio, 0.50, delta=0.05)

        rect = rectify_map_tile(grid_img, build_trapezoid_homography(w, h, est.top_width_ratio, est.center_x_ratio))
        self.assertEqual(rect.shape, grid_img.shape)

    def test_island_fingerprint_and_ncc_matching(self) -> None:
        rng = np.random.default_rng(7)
        base = cv2.GaussianBlur(rng.integers(30, 230, size=(200, 320, 3), dtype=np.uint8), (9, 9), 2.0)
        other = cv2.GaussianBlur(rng.integers(30, 230, size=(200, 320, 3), dtype=np.uint8), (9, 9), 2.0)

        h1 = compute_center_dhash(base)
        self.assertEqual(len(h1), 16)
        iid = build_island_id("星布小岛 / Test", base)
        self.assertIn("星布小岛", iid)
        self.assertNotIn("/", iid)

        with tempfile.TemporaryDirectory() as td:
            store = IslandCacheStore(td)
            store.save_pano(iid, base)
            store.save_center_thumb(iid, base)
            store.save_meta(iid, {"planet_name": "星布小岛", "center_dhash": h1})

            # OCR 抖动（星球名变化）+ 轻微亮度偏移仍能通过 NCC 匹配同一岛。
            bright = np.clip(base.astype(np.int16) + 12, 0, 255).astype(np.uint8)
            matched = match_existing_island_id(td, "星布小島OCR抖动", bright, ncc_thresh=0.78)
            self.assertEqual(matched, iid)
            self.assertIsNone(match_existing_island_id(td, "另一座岛", other, ncc_thresh=0.78))

    def test_player_triangle_yaw_all_quadrants_and_roof_rejection(self) -> None:
        for target_yaw in (0.0, 90.0, 180.0, 270.0, 45.0, 225.0):
            img = np.full((240, 240, 3), (235, 242, 240), dtype=np.uint8)
            # 扁宽等腰三角（base=36 > height=20），最远点算法会严重出错，minEnclosingTriangle 必须精确。
            _draw_flat_orange_triangle(img, (120.0, 130.0), target_yaw, base_half=18.0, height=20.0)
            pose = detect_map_player_pose(img, apply_ui_mask=False)
            self.assertIsNotNone(pose, f"failed for yaw={target_yaw}")
            assert pose is not None
            err = abs(((pose.yaw_deg - target_yaw + 180.0) % 360.0) - 180.0)
            self.assertLessEqual(err, 4.0, f"yaw={target_yaw}, got={pose.yaw_deg}")
            # 脚底应沿反朝向回退 0.330 * sqrt(area)。
            back_d = math.hypot(pose.foot_xy[0] - pose.arrow_xy[0], pose.foot_xy[1] - pose.arrow_xy[1])
            self.assertAlmostEqual(back_d, FEET_BACK_OFFSET_RATIO * math.sqrt(pose.area), delta=0.5)

        # 浅金黄屋顶（LAB_a 低）必须被拒绝。
        gold_img = np.full((240, 240, 3), (235, 242, 240), dtype=np.uint8)
        _draw_flat_orange_triangle(gold_img, (120.0, 130.0), 180.0, color_bgr=(90, 210, 230))
        self.assertIsNone(detect_map_player_arrow(gold_img, apply_ui_mask=False))

        # 退化正三角形（三边等长，无法分辨朝向）必须安全返回 None，防止 ~110° 跳变。
        eq_img = np.full((240, 240, 3), (235, 242, 240), dtype=np.uint8)
        r_eq = 18.0
        eq_pts = np.round([
            (120.0 + r_eq * math.cos(math.radians(a)), 120.0 + r_eq * math.sin(math.radians(a)))
            for a in (-90.0, 30.0, 150.0)
        ]).astype(np.int32)
        cv2.fillConvexPoly(eq_img, eq_pts, (118, 175, 255))
        self.assertIsNone(detect_map_player_pose(eq_img, apply_ui_mask=False))

        # 瘦长等腰三角（如朝东被压窄，底边短于两腰）仍应正确识别尖角航向。
        slim_img = np.full((240, 240, 3), (235, 242, 240), dtype=np.uint8)
        _draw_flat_orange_triangle(slim_img, (120.0, 120.0), 90.0, base_half=9.0, height=28.0)
        slim_pose = detect_map_player_pose(slim_img, apply_ui_mask=False)
        self.assertIsNotNone(slim_pose)
        assert slim_pose is not None
        self.assertLessEqual(abs(((slim_pose.yaw_deg - 90.0 + 180.0) % 360.0) - 180.0), 5.0)

    def test_b8_slim_and_wide_triangle_vertex_selection(self) -> None:
        """B8 回归：细长三角禁用「最长边对顶点」（实测 54%/35%/16% 选成底角、偏 ≈130°）。

        带噪渲染 + 固定种子，保证可重复；修复前 base_half=9,height=25 这一组会大面积偏 130°。
        近等边（底≈高）三轴全对称，允许返回 None，但绝不允许给出粗差读数。
        """
        cases = (
            (9.0, 25.0, "slim"),        # 底:高 = 0.72
            (20.0, 25.0, "wide"),       # 底:高 = 1.60（M 图实机形态）
            (12.5, 25.0, "equilateral"),
        )
        for base_half, height, kind in cases:
            for yaw in (0.0, 40.0, 75.0, 110.0, 200.0, 285.0, 330.0):
                for seed in (0, 1, 2):
                    img = np.full((320, 320, 3), (235, 242, 240), dtype=np.uint8)
                    _draw_flat_orange_triangle(img, (160.0, 170.0), yaw, base_half=base_half, height=height)
                    rng = np.random.default_rng(seed)
                    img = np.clip(img.astype(np.float32) + rng.normal(0.0, 8.0, img.shape), 0, 255).astype(np.uint8)
                    pose = detect_map_player_pose(img, apply_ui_mask=False)
                    if kind == "equilateral":
                        if pose is None:
                            continue
                        err = abs(((pose.yaw_deg - yaw + 180.0) % 360.0) - 180.0)
                        self.assertLessEqual(err, 15.0, f"近等边不得给粗差读数 yaw={yaw} got={pose.yaw_deg}")
                        continue
                    self.assertIsNotNone(pose, f"{kind} yaw={yaw} seed={seed} 未检出")
                    assert pose is not None
                    err = abs(((pose.yaw_deg - yaw + 180.0) % 360.0) - 180.0)
                    self.assertLessEqual(err, 8.0, f"{kind} yaw={yaw} seed={seed} got={pose.yaw_deg}")

        # 拟合三角面积 < 24 px²（≈ 细长形高 8px 以下）时顶点不可信，直接放弃。
        tiny = np.zeros((12, 12), dtype=np.uint8)
        cv2.fillConvexPoly(tiny, np.array([[4, 2], [2, 7], [7, 7]], dtype=np.int32), 255)
        cnts, _ = cv2.findContours(tiny, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnt = max(cnts, key=cv2.contourArea)
        ys, xs = np.nonzero(tiny)
        self.assertIsNone(_extract_yaw_from_contour(cnt, float(xs.mean()), float(ys.mean())))

    def test_multi_player_disambiguation_and_overlay_mask(self) -> None:
        img = np.full((260, 420, 3), (230, 238, 235), dtype=np.uint8)
        _draw_flat_orange_triangle(img, (100.0, 150.0), 180.0)
        _draw_flat_orange_triangle(img, (310.0, 150.0), 0.0)
        poses = detect_map_player_poses(img, apply_ui_mask=False)
        self.assertEqual(len(poses), 2)

        def _fake_ocr(*, roi, frame):
            del frame
            return "测试玩家" if roi[0] > 200 else "好友A"

        picked = match_self_player_pose(img, ocr_fn=_fake_ocr, self_name="测试玩家", apply_ui_mask=False)
        self.assertIsNotNone(picked)
        assert picked is not None
        self.assertGreater(picked.arrow_xy[0], 250.0)

        # 无名字命中时按 predicted_xy 最近选择。
        picked_near = match_self_player_pose(img, predicted_xy=(95.0, 145.0), apply_ui_mask=False)
        assert picked_near is not None
        self.assertLess(picked_near.arrow_xy[0], 150.0)

        # mask_player_overlay 应消除橙三角像素。
        m = build_player_overlay_mask(img, picked_near)
        self.assertGreater(int(np.count_nonzero(m)), 200)
        cleaned = mask_player_overlay(img, picked_near)
        rem = detect_map_player_poses(cleaned, apply_ui_mask=False)
        self.assertEqual(len(rem), 1)
        self.assertGreater(rem[0].arrow_xy[0], 250.0)

    def test_directed_swipes_spiral_and_star_sea(self) -> None:
        # 中心死区内无需拖拽。
        self.assertEqual(compute_directed_swipes((500, 300), (540, 310), (400, 250)), [])
        # 向东偏 1 格 -> 1 次向西拖拽（x2 < x1）。
        sw_e = compute_directed_swipes((500, 300), (880, 300), (400, 250))
        self.assertEqual(len(sw_e), 1)
        self.assertLess(sw_e[0][2], sw_e[0][0])
        # 向东南偏 1.8 格 -> 2 次拖拽且 y2 < y1。
        sw_se = compute_directed_swipes((500, 300), (1200, 720), (400, 250))
        self.assertEqual(len(sw_se), 2)
        self.assertLess(sw_se[0][3], sw_se[0][1])

        spiral = build_spiral_offsets(3, 3)
        self.assertEqual(spiral[0], (0, 0))
        self.assertEqual(len(spiral), 9)
        self.assertEqual(len(set(spiral)), 9)

        # 星海岛回家按钮检测。
        home = np.full((720, 1280, 3), (200, 210, 220), dtype=np.uint8)
        self.assertFalse(is_star_sea_island(home))
        star = home.copy()
        star[24:56, 854:884] = (80, 180, 248)  # 橙黄门形按钮
        self.assertTrue(is_star_sea_island(star))



    def test_name_anchored_cube_and_orbiting_orange_arrow_all_directions(self) -> None:
        """实机回归：名字固定在角色方块正上方，橙色朝向三角绕方块分布，四向均不切半且脚点落方块。"""
        from types import SimpleNamespace
        from obsyc.agent.navigation.player_locator import locate_player_adaptive

        for target_yaw in (0.0, 90.0, 180.0, 270.0):
            img = np.full((320, 360, 3), (40, 145, 95), dtype=np.uint8)  # 绿草地背景
            # 名字正下方 3D 角色方块（偏黄棕顶面，避免被误认作橙色箭头）
            cube_c = (175.0, 152.0)
            cv2.rectangle(img, (164, 142), (186, 162), (60, 175, 240), -1)
            # 绕方块分布的橙色朝向三角（距方块约 28px）
            rad = math.radians(target_yaw)
            arrow_c = (cube_c[0] + math.sin(rad) * 28.0, cube_c[1] - math.cos(rad) * 28.0)
            _draw_flat_orange_triangle(img, arrow_c, target_yaw, base_half=12.0, height=16.0, color_bgr=(20, 125, 250))
            # 白字黑边名字框渲染在最上层（模拟实机 UI 在角色方块正上方）
            nbox = (155, 102, 40, 16)
            cv2.rectangle(img, (157, 104), (193, 116), (35, 35, 35), -1)
            cv2.rectangle(img, (160, 107), (190, 113), (248, 248, 248), -1)

            def _ocr(*, roi, frame):
                del frame
                ox0 = max(roi[0], nbox[0])
                oy0 = max(roi[1], nbox[1])
                ox1 = min(roi[0] + roi[2], nbox[0] + nbox[2])
                oy1 = min(roi[1] + roi[3], nbox[1] + nbox[3])
                if max(0, ox1 - ox0) * max(0, oy1 - oy0) >= 0.7 * nbox[2] * nbox[3]:
                    return [SimpleNamespace(text="测试玩家", box=nbox, score=0.96)]
                return []

            res = locate_player_adaptive(img, ocr_fn=_ocr, self_name="测试玩家", apply_ui_mask=False)
            self.assertTrue(res.found, f"yaw={target_yaw} 未检出")
            self.assertEqual(res.source, "arrow", f"yaw={target_yaw} 应命中 arrow")
            assert res.foot_xy is not None and res.yaw_deg is not None
            # 脚点应落在角色方块处（距 cube_c < 14px），而不是偏移到 30px 外的箭头处。
            self.assertLessEqual(math.hypot(res.foot_xy[0] - cube_c[0], res.foot_xy[1] - cube_c[1]), 14.0)
            err = abs(((res.yaw_deg - target_yaw + 180.0) % 360.0) - 180.0)
            self.assertLessEqual(err, 12.0, f"yaw={target_yaw}, got={res.yaw_deg}")


if __name__ == "__main__":
    unittest.main()

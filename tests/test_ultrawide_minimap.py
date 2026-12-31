"""21:9 超宽屏下的地图/定位/拖拽/全景/里程计适配回归测试。"""
from __future__ import annotations

import math
import tempfile
import unittest

import cv2
import numpy as np

from obsyc.agent.game_view import (
    clamp_hs,
    desquash_frame,
    left_scaled_roi,
    ocr_roi,
    scale_swipe_x,
    squash_box,
    squash_xy,
    hud_roi,
    natural_roi,
    natural_viewport_roi,
    squash_x,
    unsquash_x,
)
from obsyc.agent.action._flat_wasd import should_build_crop_valid_mask
from obsyc.agent.navigation.map_panorama import IslandPanoramaCache
from obsyc.agent.navigation.map_player_locator import _build_valid_mask, _map_hud_rect_norm
from obsyc.agent.navigation.map_return import find_nearest_map_coast_bearing
from obsyc.agent.navigation.map_session import MAP_PORTRAIT_Y, slot_has_portrait
from obsyc.agent.navigation.odometry import VisualOdometry2D
from obsyc.agent.navigation.player_locator import (
    compute_directed_swipes,
    detect_map_player_poses,
)
from obsyc.agent.navigation.pose_fusion import (
    compute_offscreen_follow_swipe,
    _step_grid_swipe,
)

H_SCALE = 0.7442  # 3440x1440
NAT_W = 1720  # round(1280 / 0.7442)


class TestUltrawideGeometryHelpers(unittest.TestCase):
    def test_desquash_restores_reference_pixel_scale(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        nat = desquash_frame(frame, H_SCALE)
        self.assertEqual(nat.shape[:2], (720, NAT_W))
        # 16:9 保持恒等（同一对象，不做无谓重采样）。
        self.assertIs(desquash_frame(frame, 1.0), frame)

    def test_squash_unsquash_roundtrip(self):
        for x in (0.0, 120.0, 640.0, 1100.0, 1280.0):
            self.assertAlmostEqual(squash_x(unsquash_x(x, H_SCALE), H_SCALE), x, places=6)
        self.assertEqual(unsquash_x(1280.0, 1.0), 1280.0)

    def test_natural_roi_anchors(self):
        roi = (100, 40, 200, 60)
        # 左侧贴边 UI 不动，右侧贴边向右移出额外宽度，面板居中偏移一半。
        self.assertEqual(natural_roi(roi, H_SCALE, anchor="left", width=NAT_W), roi)
        self.assertEqual(natural_roi(roi, H_SCALE, anchor="right", width=NAT_W), (540, 40, 200, 60))
        self.assertEqual(natural_roi(roi, H_SCALE, anchor="panel", width=NAT_W), (320, 40, 200, 60))
        # 全幅贴边面板同时向两侧延展。
        stretch = natural_roi((90, 72, 1120, 398), H_SCALE, anchor="stretch", width=NAT_W)
        self.assertEqual(stretch, (90, 72, 1560, 398))
        # 16:9 下所有锚点都退化为原 ROI。
        for anchor in ("left", "right", "panel", "stretch", "anchor"):
            self.assertEqual(natural_roi(roi, 1.0, anchor=anchor), roi)

    def test_natural_viewport_roi_matches_stretch(self):
        self.assertEqual(
            natural_viewport_roi((90, 72, 1120, 398), H_SCALE, width=NAT_W),
            natural_roi((90, 72, 1120, 398), H_SCALE, anchor="stretch", width=NAT_W),
        )

    def test_hud_roi_tracks_the_edge_not_the_centre(self):
        left = hud_roi((20, 10, 80, 30), H_SCALE)
        right = hud_roi((1160, 10, 100, 30), H_SCALE)
        self.assertEqual(left[0], 15)
        self.assertEqual(left[0] + left[2], 74)
        self.assertEqual((right[0], right[0] + right[2]), (1191, 1265))
        self.assertGreater(right[0], 1160)


class TestUltrawideMapDetection(unittest.TestCase):
    def _squeezed_frame_with_arrow(self, natural_x: float = 1000.0) -> np.ndarray:
        nat = np.full((720, NAT_W, 3), (90, 60, 30), dtype=np.uint8)
        pts = np.array([[natural_x, 340], [natural_x - 15, 372], [natural_x + 15, 372]], dtype=np.int32)
        cv2.fillConvexPoly(nat, pts, (0, 90, 255))
        return cv2.resize(nat, (1280, 720), interpolation=cv2.INTER_LINEAR)

    def test_pose_detection_keeps_reference_area_and_maps_back(self):
        frame = self._squeezed_frame_with_arrow(1000.0)
        poses = detect_map_player_poses(frame, horizontal_scale=H_SCALE)
        self.assertEqual(len(poses), 1)
        hit = poses[0]
        self.assertAlmostEqual(hit.arrow_xy[0], 1000.0 * H_SCALE, delta=2.0)
        self.assertAlmostEqual(hit.arrow_xy[1], 361.0, delta=3.0)
        # 去压缩后检测，面积与 16:9 参考尺度一致（未被横向压缩缩小）。
        self.assertGreater(hit.area, 450.0)
        # 不做比例适配时同一三角面积明显缩水，阈值与置信度都会失准。
        raw = detect_map_player_poses(frame)
        self.assertTrue(all(p.area < 430.0 for p in raw))

    def test_directed_swipes_compress_x_around_centre(self):
        args = ((0.0, 0.0), (600.0, 0.0), (300.0, 200.0))
        ref = compute_directed_swipes(*args)
        scaled = compute_directed_swipes(*args, horizontal_scale=H_SCALE)
        self.assertEqual(len(ref), len(scaled))
        self.assertTrue(ref)
        for (rx1, ry1, rx2, ry2), (sx1, sy1, sx2, sy2) in zip(ref, scaled):
            self.assertEqual((ry1, ry2), (sy1, sy2))
            self.assertEqual(sx1, int(round(640.0 + (rx1 - 640.0) * H_SCALE)))
            self.assertEqual(sx2, int(round(640.0 + (rx2 - 640.0) * H_SCALE)))
        # 16:9 保持原值。
        self.assertEqual(compute_directed_swipes(*args, horizontal_scale=1.0), ref)

    def test_follow_swipe_and_grid_step_compress_only_x(self):
        ref = compute_offscreen_follow_swipe((1.0, 0.0), h_swipe_px=340)
        scaled = compute_offscreen_follow_swipe((1.0, 0.0), h_swipe_px=340, horizontal_scale=H_SCALE)
        self.assertEqual(ref, (810, 290, 470, 290))
        self.assertEqual(scaled, (767, 290, 513, 290))
        # 纯纵向拖拽与横向压缩无关。
        self.assertEqual(
            compute_offscreen_follow_swipe((0.0, -1.0), horizontal_scale=H_SCALE),
            compute_offscreen_follow_swipe((0.0, -1.0)),
        )
        step_ref = _step_grid_swipe(1, 0)
        step_scaled = _step_grid_swipe(1, 0, horizontal_scale=H_SCALE)
        self.assertEqual(step_scaled[1], step_ref[1])
        self.assertLess(abs(step_scaled[2] - step_scaled[0]), abs(step_ref[2] - step_ref[0]))
        self.assertAlmostEqual(
            abs(step_scaled[2] - step_scaled[0]),
            abs(step_ref[2] - step_ref[0]) * H_SCALE,
            delta=2.0,
        )


class TestUltrawidePanoramaGeometry(unittest.TestCase):
    def test_crop_map_strip_uses_natural_viewport_width(self):
        with tempfile.TemporaryDirectory() as tmp:
            pc = IslandPanoramaCache(cache_dir=tmp)
            frame = np.zeros((720, 1280, 3), dtype=np.uint8)
            self.assertEqual(pc.crop_map_strip(frame).shape[:2], (398, 1120))
            pc.bind_horizontal_scale(H_SCALE)
            self.assertEqual(pc.viewport_roi, (90, 72, 1560, 398))
            strip = pc.crop_map_strip(frame)
            # 条带保持 1px=1 参考像素尺度，只比 16:9 多露出两侧地图。
            self.assertEqual(strip.shape[:2], (398, 1560))

    def test_restore_geometry_recovers_squeeze_from_meta(self):
        with tempfile.TemporaryDirectory() as tmp:
            pc = IslandPanoramaCache(cache_dir=tmp)
            pc.bind_horizontal_scale(H_SCALE)
            meta = {
                "capture_horizontal_scale": H_SCALE,
                "viewport_roi_ref": list(pc._ref_viewport_roi),
            }
            restored = IslandPanoramaCache(cache_dir=tmp)
            restored.restore_geometry(meta)
            self.assertAlmostEqual(restored.horizontal_scale, H_SCALE, places=4)
            self.assertEqual(restored.viewport_roi, pc.viewport_roi)
            # 旧缓存没有比例字段时回退 16:9 参考几何。
            legacy = IslandPanoramaCache(cache_dir=tmp)
            legacy.restore_geometry({"viewport_roi": [90, 72, 1120, 398]})
            self.assertEqual(legacy.horizontal_scale, 1.0)
            self.assertEqual(legacy.viewport_roi, (90, 72, 1120, 398))


class TestUltrawideVisualOdometry(unittest.TestCase):
    def test_horizontal_shift_is_rescaled_to_reference_pixels(self):
        rng = np.random.default_rng(0)
        base = cv2.GaussianBlur(rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8), (5, 5), 1.2)
        shifted = cv2.warpAffine(base, np.float32([[1, 0, 14], [0, 1, 0]]), (1280, 720), borderMode=cv2.BORDER_REFLECT)

        ref = VisualOdometry2D(px_to_pano_scale=1.0)
        ref.step(base, 0.1)
        m_ref = ref.step(shifted, 0.1)
        self.assertEqual(ref.last_method, "orb")
        self.assertAlmostEqual(abs(m_ref.dx), 14.0, delta=2.0)

        scaled = VisualOdometry2D(px_to_pano_scale=1.0)
        scaled.bind_horizontal_scale(H_SCALE)
        scaled.step(base, 0.1)
        m_scaled = scaled.step(shifted, 0.1)
        self.assertAlmostEqual(abs(m_scaled.dx), abs(m_ref.dx) / H_SCALE, delta=1.0)
        self.assertAlmostEqual(m_scaled.dy, m_ref.dy, delta=0.5)
        self.assertTrue(math.isfinite(m_scaled.dx))

class TestReviewRegressions(unittest.TestCase):
    def test_ocr_roi_forces_explicit_anchor_and_supports_legacy_callbacks(self):
        calls: list[dict[str, object]] = []

        def modern(**kwargs: object) -> list[object]:
            calls.append(kwargs)
            return []

        ocr_roi(modern, roi=(1, 2, 3, 4), frame=np.zeros((2, 2, 3), dtype=np.uint8), anchor="world")
        self.assertEqual(calls[-1]["anchor"], "world")

        legacy_calls: list[tuple[object, object]] = []

        def legacy(*, roi: object, frame: object) -> list[object]:
            legacy_calls.append((roi, frame))
            return []

        ocr_roi(legacy, roi=(1, 2, 3, 4), frame=np.zeros((2, 2, 3), dtype=np.uint8), anchor="world")
        self.assertEqual(len(legacy_calls), 1)

    def test_cross_scale_cache_canonicalises_current_frame_strip(self):
        with tempfile.TemporaryDirectory() as tmp:
            pc = IslandPanoramaCache(cache_dir=tmp)
            meta = {
                "capture_horizontal_scale": 1.0, "viewport_roi_ref": [90, 72, 1120, 398],
                "tile_w": 1120, "tile_h": 398,
            }
            pc.restore_geometry(meta)
            self.assertAlmostEqual(pc.horizontal_scale, 1.0)
            # 16:9 建图缓存，21:9 屏幕运行：条带按建图尺寸归一化，不能二次扩宽。
            pc.bind_runtime_scale(H_SCALE)
            strip = pc.crop_map_strip(np.zeros((720, 1280, 3), dtype=np.uint8))
            self.assertEqual(strip.shape[:2], (398, 1120))
            sx, sy = pc.frame_xy_to_strip_xy(640, 270)
            # 只做中心平移，不做横向缩放：压缩帧中心 640 落在裁剪条带中心 640。
            self.assertAlmostEqual(sx, 640.0, delta=1.0)
            self.assertAlmostEqual(sy, 270.0, delta=1.0)
            fx, fy = pc.strip_xy_to_frame_xy(sx, sy)
            self.assertAlmostEqual(fx, 640.0, delta=1.0)
            self.assertAlmostEqual(fy, 270.0, delta=1.0)

    def test_21x9_cache_reused_on_16x9_screen_keeps_pixel_scale(self):
        with tempfile.TemporaryDirectory() as tmp:
            pc = IslandPanoramaCache(cache_dir=tmp)
            meta = {
                "capture_horizontal_scale": H_SCALE,
                "viewport_roi_ref": [90, 72, 1120, 398],
                "tile_w": 1560, "tile_h": 398,
            }
            pc.restore_geometry(meta)
            pc.bind_runtime_scale(1.0)
            strip = pc.crop_map_strip(np.zeros((720, 1280, 3), dtype=np.uint8))
            # 16:9 帧不拉伸成 1560 视野；边缘填充到缓存宽度，保持像素尺度不变。
            self.assertEqual(strip.shape[:2], (398, 1560))
            sx, sy = pc.frame_xy_to_strip_xy(640, 270)
            self.assertAlmostEqual(sx, 860.0, delta=1.0)
            fx, fy = pc.strip_xy_to_frame_xy(sx, sy)
            self.assertAlmostEqual(fx, 640.0, delta=1.0)
            self.assertAlmostEqual(fy, 270.0, delta=1.0)

    def test_wasd_valid_mask_gate_uses_absolute_tile_height(self):
        self.assertFalse(should_build_crop_valid_mask(404))
        self.assertTrue(should_build_crop_valid_mask(501))
        mask = _build_valid_mask(501, 1567, apply_hud_mask=True, horizontal_scale=H_SCALE)
        # 左下页签条在自然帧上仍只占参考 0.36*1280 ≈ 461 px，而非 0.36*1720 ≈ 619 px。
        zero_cols = np.where(mask[350, :] == 0)[0]
        self.assertGreater(zero_cols.size, 300)
        self.assertLess(zero_cols.size, 520)

    def test_hud_exclusion_non_edge_entry_is_scaled_in_natural_frame(self):
        rect = (0.030, 0.675, 0.390, 0.790)
        mapped = _map_hud_rect_norm(rect, H_SCALE)
        self.assertAlmostEqual(mapped[0], 0.030 * H_SCALE, places=4)
        self.assertAlmostEqual(mapped[2], 0.390 * H_SCALE, places=4)
        mask = _build_valid_mask(720, NAT_W, apply_hud_mask=True, horizontal_scale=H_SCALE)
        blocked_cols = np.where(mask[500, :] == 0)[0]
        self.assertGreater(blocked_cols.size, 440)
        self.assertLess(blocked_cols.size, 480)

    def test_coast_bearing_sees_the_right_edge_only_on_ultrawide(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        # 21:9 压缩帧右侧 1000..1279 的外海落在 16:9 视口 (96..995) 之外。
        frame[120:430, 1000:] = (200, 100, 50)
        self.assertIsNone(find_nearest_map_coast_bearing(frame, (640, 270), horizontal_scale=1.0))
        hit = find_nearest_map_coast_bearing(frame, (640, 270), horizontal_scale=H_SCALE)
        self.assertIsNotNone(hit)
        self.assertGreater(hit["bearing_deg"], 45.0)
        self.assertLess(hit["bearing_deg"], 135.0)
        # 对外 coast_xy 仍是压缩帧坐标。
        self.assertLessEqual(hit["coast_xy"][0], 1280.0)

class TestSharedUltrawideHelpers(unittest.TestCase):
    def test_clamp_hs_handles_invalid_and_out_of_range_values(self):
        self.assertEqual(clamp_hs(None), 1.0)
        self.assertEqual(clamp_hs("bad"), 1.0)
        self.assertEqual(clamp_hs(0.1), 0.4)
        self.assertEqual(clamp_hs(3.0), 1.0)
        self.assertAlmostEqual(clamp_hs(H_SCALE), H_SCALE)

    def test_squash_box_and_xy_preserve_reference_pixel_scale(self):
        self.assertIsNone(squash_box(None, H_SCALE))
        self.assertEqual(squash_box((100, 40, 200, 60), H_SCALE), (74, 40, 149, 60))
        self.assertEqual(squash_xy(None, H_SCALE), None)
        self.assertEqual(squash_xy((1000.0, 270), H_SCALE), (744.2, 270))

    def test_left_scaled_roi_and_swipe_helper(self):
        self.assertEqual(left_scaled_roi((100, 40, 200, 60), H_SCALE), (74, 40, 149, 60))
        self.assertEqual(left_scaled_roi((100, 40, 200, 60), 1.0), (100, 40, 200, 60))
        ref = (810, 290, 470, 290)
        self.assertEqual(scale_swipe_x(ref, 1.0), ref)
        scaled = scale_swipe_x(ref, H_SCALE)
        self.assertEqual(scaled[1::2], (290, 290))
        for ref_x, got_x in zip((810, 470), (scaled[0], scaled[2])):
            self.assertEqual(got_x, int(round(640 + (ref_x - 640) * H_SCALE)))

    def test_portrait_vertical_slice_stays_at_reference_22px(self):
        # 亮色只出现在距中心 20px 的上下边缘：旧逻辑按 hs 把 half 缩到 16px 会漏掉。
        frame = np.full((720, 1280, 3), (65, 64, 59), dtype=np.uint8)
        y0, y1 = MAP_PORTRAIT_Y - 22, MAP_PORTRAIT_Y + 22
        frame[y0 : y0 + 6, 90:134] = (220, 220, 220)
        frame[y1 - 6 : y1, 90:134] = (220, 220, 220)
        self.assertTrue(slot_has_portrait(frame, 112, horizontal_scale=1.0))
        # 21:9 下横向槽位按 hs 压缩，纵向仍取 22px。
        squeezed = np.full((720, 1280, 3), (65, 64, 59), dtype=np.uint8)
        sx = int(round(112 * H_SCALE))
        squeezed[y0 : y0 + 6, sx - 22 : sx + 22] = (220, 220, 220)
        squeezed[y1 - 6 : y1, sx - 22 : sx + 22] = (220, 220, 220)
        self.assertTrue(slot_has_portrait(squeezed, 112, horizontal_scale=H_SCALE))


if __name__ == "__main__":
    unittest.main()

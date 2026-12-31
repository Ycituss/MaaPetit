import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "agent")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from obsyc.agent.navigation.flat_map import (
    ChunkGrid,
    FlatMapBundle,
    detect_chunk_grid,
    estimate_translation,
    rectify_to_square_chunks,
    stitch_flat_frames,
)
from obsyc.agent.action._island_flat import rectify_flat_pano


# 检测器按 BPP 的做法给区块周期设了自适应下限（防树影噪声），
# 所以合成图必须用真实 M 图的区块尺度（最大缩放下约 200~750 px），不能用几十像素的小格。
_CHUNK_PX = 240
_GRID_XS = tuple(20 + k * _CHUNK_PX for k in range(5))
_GRID_YS = tuple(20 + k * _CHUNK_PX for k in range(4))


def _grid_image() -> np.ndarray:
    img = np.full((784, 1024, 3), 24, dtype=np.uint8)
    for x in _GRID_XS:
        img[:, x:x + 2] = (0, 220, 0)
    for y in _GRID_YS:
        img[y:y + 2, :] = (0, 220, 0)
    return img


class TestChunkGrid(unittest.TestCase):
    def test_pixel_cell_roundtrip_across_chunks(self):
        grid = ChunkGrid((10, 60, 110), (20, 70, 120), 50, 50, 16)
        for cx, cy in ((0.0, 0.0), (16.0, 16.0), (31.5, 20.25), (32.0, 32.0)):
            px, py = grid.cell_to_pixel(cx, cy)
            back = grid.pixel_to_cell(px, py)
            self.assertAlmostEqual(back[0], cx, places=5)
            self.assertAlmostEqual(back[1], cy, places=5)

    def test_registration_accepts_nested_and_flat_shapes(self):
        raw = {
            "chunk_size": 16,
            "chunk_width_px": 50.0,
            "chunk_height_px": 40.0,
            "x_lines": [0, 50, 100],
            "y_lines": [10, 50, 90],
        }
        a = ChunkGrid.from_registration(raw)
        b = ChunkGrid.from_registration({"chunk_grid": raw})
        self.assertIsNotNone(a)
        self.assertIsNotNone(b)
        self.assertEqual(a.chunks_x, 2)
        self.assertEqual(a.cells_x, 32)
        self.assertEqual(a.to_dict()["chunk_width_px"], 50.0)
        self.assertEqual(b.to_dict()["chunk_height_px"], 40.0)

    def test_invalid_grid_rejected(self):
        self.assertIsNone(ChunkGrid.from_dict({"x_lines": [0], "y_lines": [0, 1]}))
        self.assertIsNone(ChunkGrid.from_dict(None))


class TestDetectAndRectify(unittest.TestCase):
    def test_detect_synthetic_16x16_grid(self):
        grid = detect_chunk_grid(_grid_image())
        self.assertIsNotNone(grid)
        assert grid is not None
        self.assertEqual(grid.chunks_x, 4)
        self.assertEqual(grid.chunks_y, 3)
        self.assertAlmostEqual(grid.chunk_width_px, float(_CHUNK_PX), delta=2.0)
        self.assertAlmostEqual(grid.chunk_height_px, float(_CHUNK_PX), delta=2.0)
        px, py = grid.cell_to_pixel(0.0, 0.0)
        self.assertAlmostEqual(px, 20.0, delta=1.0)
        self.assertAlmostEqual(py, 20.0, delta=1.0)

    def test_rectify_output_is_square_and_keeps_chunk_colors(self):
        img = _grid_image()
        # 每个 chunk 填不同颜色，验证分段映射后中心颜色不串块。
        colors = [(10, 20, 200), (20, 200, 20), (200, 20, 20), (200, 200, 20)]
        for r in range(3):
            for c in range(4):
                x0, x1 = _GRID_XS[c], _GRID_XS[c + 1]
                y0, y1 = _GRID_YS[r], _GRID_YS[r + 1]
                img[y0 + 4:y1 - 4, x0 + 4:x1 - 4] = colors[(r + c) % len(colors)]
        grid = detect_chunk_grid(_grid_image())
        assert grid is not None
        out, valid = rectify_to_square_chunks(img, grid, cell_px=2)
        self.assertEqual(out.shape[:2], (grid.cells_y * 2, grid.cells_x * 2))
        self.assertEqual(valid.shape, out.shape[:2])
        self.assertGreater(int(valid.mean()), 200)
        self.assertEqual(tuple(out[16, 8]), tuple(colors[0]))
        self.assertEqual(tuple(out[16, 40]), tuple(colors[1]))

    def test_detect_chunk_grid_preserves_13th_eastern_column_at_camera_limit(self):
        # 还原实机 3317×2713 全岛拼接几何：13 条可见竖向绿线（k=0..12，间距 261 px），
        # 西侧 k=0 前余 94 px（36.0% < 45%，对应 gx=320 外侧非 WorldGrid 海面），
        # 东侧 k=12 后余 92 px（35.2% ∈ [30%, 45%)，对应相机东移物理止点截断的第 13 列区块）。
        pitch = 260
        x_measured = [94 + k * pitch for k in range(13)]  # last = 3214
        w = x_measured[-1] + 92  # 3306 (right margin = 92/260 = 0.354)
        y_measured = [120 + k * pitch for k in range(9)]
        h = y_measured[-1] + 40
        pano = np.full((h, w, 3), (75, 115, 45), dtype=np.uint8)
        for x in x_measured:
            pano[:, x : x + 2] = (20, 225, 40)
        for y in y_measured:
            pano[y : y + 2, :] = (20, 225, 40)

        grid = detect_chunk_grid(pano)
        self.assertIsNotNone(grid)
        assert grid is not None
        self.assertEqual(grid.chunks_x, 13)
        self.assertEqual(grid.cells_x, 208)
        self.assertAlmostEqual(grid.x_lines[0], 94.0, delta=2.0)
        self.assertAlmostEqual(grid.x_lines[-1], 94.0 + 13 * pitch, delta=4.0)

        rect, valid = rectify_to_square_chunks(pano, grid, cell_px=4)
        chunk_px = 16 * 4
        self.assertEqual(rect.shape[1], 13 * chunk_px)
        # 第 13 列外推海面应无缝延拓边缘海色，不产生 BORDER_CONSTANT 三次插值黑边，且 valid 严格置 0。
        self.assertGreater(int(rect[:, -1].max(axis=1).min()), 60)
        self.assertEqual(int(valid[:, -1].max()), 0)
        mid_y = rect.shape[0] // 2
        self.assertEqual(int(valid[mid_y, 12 * chunk_px + 4]), 255)

    def test_detect_chunk_grid_caps_dual_unmeasured_x_extrapolation_at_13_chunks(self):
        # 2K 宽余量场景：13 条实测竖绿线左右两侧余量均 > 45% 时，不额外拼出第 14 列，锚定首条实测线 gx=320。
        pitch = 240
        x_measured = [130 + k * pitch for k in range(13)]  # left = 54.2%
        w = x_measured[-1] + 135  # right = 56.3%
        y_measured = [40 + k * pitch for k in range(10)]
        h = y_measured[-1] + 40
        pano = np.full((h, w, 3), (70, 110, 40), dtype=np.uint8)
        for x in x_measured:
            pano[:, x : x + 2] = (20, 225, 40)
        for y in y_measured:
            pano[y : y + 2, :] = (20, 225, 40)

        grid = detect_chunk_grid(pano)
        self.assertIsNotNone(grid)
        assert grid is not None
        self.assertEqual(grid.chunks_x, 13)
        self.assertAlmostEqual(grid.x_lines[0], 130.0, delta=2.0)

    def test_wasd_safe_crop_expands_right_margin_without_hud_overlap(self):
        from obsyc.agent.action._flat_wasd import _SAFE_CROP
        from obsyc.agent.navigation.map_player_locator import HUD_EXCLUDE_RECTS

        cx0, cy0, cx1, cy1 = _SAFE_CROP
        self.assertAlmostEqual(cx0, 0.08)
        self.assertGreaterEqual(cx1, 0.95)
        for hx0, hy0, hx1, hy1 in HUD_EXCLUDE_RECTS:
            overlap_x = max(0.0, min(cx1, hx1) - max(cx0, hx0))
            overlap_y = max(0.0, min(cy1, hy1) - max(cy0, hy0))
            # 左下标签栏 (0.03..0.39, 0.675..0.79) 仅与 y=0.68 有 0.005 极薄擦边（<=3.6px@720p），右侧无任何 HUD 交叠。
            if hx0 >= 0.5:
                self.assertEqual(overlap_x * overlap_y, 0.0)


class TestFlatMapBundle(unittest.TestCase):
    def _bundle(self) -> FlatMapBundle:
        img = np.full((40, 60, 3), 7, dtype=np.uint8)
        grid = ChunkGrid((0, 30, 60), (0, 20, 40), 30, 20, 16)
        return FlatMapBundle(img, grid, cell_meters=0.6, registration={"note": "unit"})

    def test_speed_conversion_uses_cell_pitch(self):
        b = self._bundle()
        # 30 px / 16 cells = 1.875 px/cell；0.6 m/cell → 0.32 m/px.
        self.assertAlmostEqual(b.meters_per_pixel, 0.6 / 1.875, places=6)
        self.assertAlmostEqual(b.px_per_second_to_mps(50.0), 50.0 * 0.6 / 1.875, places=6)

    def test_save_load_roundtrip(self):
        b = self._bundle()
        with tempfile.TemporaryDirectory() as td:
            meta = b.save(td)
            self.assertTrue((Path(td) / "flat_map.png").is_file())
            self.assertTrue((Path(td) / "flat_meta.json").is_file())
            loaded = FlatMapBundle.load(td)
            self.assertEqual(loaded.width, 60)
            self.assertEqual(loaded.grid.cells_x, 32)
            self.assertAlmostEqual(loaded.meters_per_pixel, b.meters_per_pixel, places=6)
            self.assertEqual(meta["note"], "unit")
            self.assertEqual(json.loads((Path(td) / "flat_meta.json").read_text(encoding="utf-8"))["cells_x"], 32)

    def test_load_bpp_square_without_flat_meta(self):
        with tempfile.TemporaryDirectory() as td:
            ok, buf = cv2.imencode(".png", np.zeros((32, 32, 3), np.uint8))
            self.assertTrue(ok)
            (Path(td) / "live_stitched_square.png").write_bytes(buf.tobytes())
            reg = {
                "chunk_grid": {
                    "chunk_size": 16,
                    "chunk_width_px": 16.0,
                    "chunk_height_px": 16.0,
                    "x_lines": [0, 16, 32],
                    "y_lines": [0, 16, 32],
                }
            }
            (Path(td) / "live_registration.json").write_text(json.dumps(reg), encoding="utf-8")
            loaded = FlatMapBundle.load(td)
            self.assertEqual(loaded.grid.chunks_x, 2)
            self.assertAlmostEqual(loaded.meters_per_pixel, 0.6, places=6)

    def test_save_load_roundtrip_unicode_path(self):
        rng = np.random.default_rng(42)
        img = rng.integers(0, 256, size=(40, 60, 3), dtype=np.uint8)
        grid = ChunkGrid((0, 30, 60), (0, 20, 40), 30, 20, 16)
        bundle = FlatMapBundle(img, grid, cell_meters=0.6, registration={"note": "中文备注"})
        with tempfile.TemporaryDirectory() as td:
            unicode_dir = Path(td) / "中文路径测试" / "地图"
            bundle.save(unicode_dir)
            for target in (unicode_dir, str(unicode_dir)):
                with self.subTest(target_type=type(target).__name__):
                    loaded = FlatMapBundle.load(target)
                    self.assertEqual(loaded.image.shape, img.shape)
                    self.assertEqual(loaded.image.dtype, img.dtype)
                    self.assertTrue(np.array_equal(loaded.image, img))
                    self.assertIsNotNone(loaded.grid)
                    assert loaded.grid is not None
                    self.assertEqual(loaded.grid.cells_x, 32)
                    self.assertEqual(loaded.grid.cells_y, 32)
                    self.assertAlmostEqual(loaded.meters_per_pixel, bundle.meters_per_pixel, places=6)
                    self.assertEqual(loaded.registration["note"], "中文备注")
                    self.assertEqual(loaded.source, str(unicode_dir / "flat_map.png"))

    def test_load_raises_oserror_on_missing_empty_and_corrupted_images(self):
        with tempfile.TemporaryDirectory() as td:
            unicode_dir = Path(td) / "中文路径测试" / "异常图片"
            unicode_dir.mkdir(parents=True, exist_ok=True)

            with self.assertRaises(FileNotFoundError):
                FlatMapBundle.load(unicode_dir)
            with self.assertRaises(FileNotFoundError):
                FlatMapBundle.load(unicode_dir, image_name="缺失地图.png")

            empty_img = unicode_dir / "flat_map.png"
            empty_img.write_bytes(b"")
            with self.assertRaisesRegex(OSError, "failed to read flat map image"):
                FlatMapBundle.load(unicode_dir)

            for payload in (b"not-a-valid-png", b"\x89PNG\r\n\x1a\n"):
                with self.subTest(payload=payload):
                    empty_img.write_bytes(payload)
                    with self.assertRaisesRegex(OSError, "failed to read flat map image"):
                        FlatMapBundle.load(unicode_dir)


class TestRectifyPanoCache(unittest.TestCase):
    def test_rectify_fills_black_uncovered_blocks(self):
        class Cache:
            def __init__(self):
                img = np.full((120, 120, 3), 80, dtype=np.uint8)
                img[:30, :30] = 0
                self.pano_bgr = img
                self.meta = {}

            def _set_pano_images(self, img):
                self.pano_bgr = img

        cache = Cache()
        self.assertFalse(rectify_flat_pano(cache))
        self.assertTrue(np.all(cache.pano_bgr[:30, :30].max(axis=2) > 6))

    def test_rectify_updates_pano_and_meta(self):
        class Cache:
            def __init__(self):
                self.pano_bgr = _grid_image()
                self.meta = {}

            def _set_pano_images(self, img):
                self.pano_bgr = img

        cache = Cache()
        self.assertTrue(rectify_flat_pano(cache))
        self.assertTrue(cache.meta.get("flat_rectified"))
        self.assertEqual(cache.meta["chunk_grid"]["chunks_x"], 4)
        self.assertGreater(cache.pano_bgr.shape[1], 300)


class TestStitch(unittest.TestCase):
    def test_stitch_uses_offsets(self):
        a = np.zeros((10, 10, 3), np.uint8)
        a[:] = (0, 0, 255)
        b = np.zeros((10, 10, 3), np.uint8)
        b[:] = (0, 255, 0)
        out = stitch_flat_frames([a, b], [(0, 0), (5, 0)])
        self.assertEqual(out.shape[:2], (10, 15))
        self.assertEqual(tuple(out[5, 2]), (0, 0, 255))
        self.assertEqual(tuple(out[5, 8]), (0, 255, 0))

    def test_estimate_translation_recovers_shift(self):
        rng = np.random.default_rng(7)
        base = rng.integers(0, 255, (120, 160, 3), dtype=np.uint8)
        curr = np.full((160, 220, 3), 0, np.uint8)
        curr[20:140, 30:190] = base
        dx, dy, score = estimate_translation(base, curr, search_px=60)
        self.assertGreater(score, 0.9)
        self.assertAlmostEqual(dx, 30.0, delta=1.0)
        self.assertAlmostEqual(dy, 20.0, delta=1.0)


class TestScanTiming(unittest.TestCase):
    def test_uses_raw_device_resolution_not_normalized_frame(self):
        from obsyc.agent.action._flat_wasd import _detect_scan_timing

        frame = np.zeros((720, 1280, 3), dtype=np.uint8)

        class Runtime:
            def __init__(self, resolution):
                self.controller = type("Controller", (), {"resolution": resolution})()

        hx, hy, settle, preset = _detect_scan_timing(Runtime((1920, 1080)), frame)
        self.assertEqual((hx, hy, settle), (0.160, 0.140, 0.42))
        self.assertIn("1920×1080", preset)

        hx, hy, settle, preset = _detect_scan_timing(Runtime((2560, 1440)), frame)
        self.assertEqual((hx, hy, settle), (0.055, 0.050, 0.40))
        self.assertIn("2560×1440", preset)

    def test_falls_back_to_frame_when_resolution_unavailable(self):
        from obsyc.agent.action._flat_wasd import _detect_scan_timing

        frame = np.zeros((720, 1280, 3), dtype=np.uint8)

        class MissingControllerRuntime:
            pass

        hx, hy, settle, _ = _detect_scan_timing(MissingControllerRuntime(), frame)
        self.assertEqual((hx, hy, settle), (0.160, 0.140, 0.42))

        class BrokenRuntime:
            class Controller:
                @property
                def resolution(self):
                    raise OSError("no screencap yet")

            controller = Controller()

        hx, hy, settle, _ = _detect_scan_timing(BrokenRuntime(), frame)
        self.assertEqual((hx, hy, settle), (0.160, 0.140, 0.42))


if __name__ == "__main__":
    unittest.main()


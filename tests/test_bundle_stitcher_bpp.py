"""BetterPetitPlanet M 地图蛇形扫描与平差拼接算法回归测试。"""
from __future__ import annotations

import sys
import tempfile
import types
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "agent")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from obsyc.agent.action._flat_wasd import _detect_scan_timing, _seek, capture_wasd, dump_scan_tiles, stitch_wasd
from obsyc.agent.navigation.bundle_stitcher import (
    estimate_grid_projection,
    largest_valid_rect,
    rectify_tiles,
    stitch_serpentine_rows,
)
from obsyc.agent.navigation.seam_compositor import fit_viewport_shading


def _make_textured_island(width: int = 1800, height: int = 1200, seed: int = 42) -> np.ndarray:
    """构造带丰富地物纹理、底部特色地标与 16×16 绿色网格线的合成全岛画布。"""
    rng = np.random.default_rng(seed)
    base = rng.integers(55, 195, (height // 4, width // 4, 3), dtype=np.uint8)
    canvas = cv2.resize(base, (width, height), interpolation=cv2.INTER_CUBIC)
    canvas = cv2.GaussianBlur(canvas, (5, 5), 1.2)
    noise = rng.integers(-18, 19, (height, width, 3), dtype=np.int16)
    canvas = np.clip(canvas.astype(np.int16) + noise, 20, 235).astype(np.uint8)

    # 在底部区域放置醒目地标（用于验证绝不漏掉下方地图）
    cv2.rectangle(canvas, (220, height - 120), (360, height - 30), (35, 90, 225), -1)
    cv2.circle(canvas, (width // 2, height - 70), 42, (220, 175, 45), -1)

    # 叠加 16×16 区块绿色网格线（周期 240 px）
    for x in range(120, width, 240):
        canvas[:, x : x + 2] = (30, 225, 40)
    for y in range(100, height, 240):
        canvas[y : y + 2, :] = (30, 225, 40)
    return canvas


def _apply_vignette(tile: np.ndarray) -> np.ndarray:
    h, w = tile.shape[:2]
    ys, xs = np.mgrid[0:h, 0:w]
    xn = (2.0 * xs + 1.0) / w - 1.0
    yn = (2.0 * ys + 1.0) / h - 1.0
    shade = np.exp(-(0.12 * xn * xn + 0.08 * yn * yn)).astype(np.float32)
    return np.clip(np.rint(tile.astype(np.float32) * shade[:, :, None]), 0, 255).astype(np.uint8)


class TestPerspectiveProjection(unittest.TestCase):
    def test_hough_recovers_vanishing_point_with_broken_grid_lines(self):
        """回归测试：绿色网格线被树冠打断时，HoughLinesP 必须正确连接线段并拟合消失点。"""
        h, w = 404, 1076
        cx_true = w / 2.0
        cy = (h - 1) / 2.0
        k_true = 0.00018  # k * h = 0.0727，落在 BPP (0.025, 0.15) 有效区间

        tiles: list[np.ndarray] = []
        for offset in (0, 25, 50):
            img = np.full((h, w, 3), (95, 110, 90), dtype=np.uint8)
            for base_x in range(100 + offset, w - 80, 160):
                for y in range(h):
                    # 模拟树冠/岩石遮挡造成 18 px 间断（maxLineGap = h*0.09 ≈ 36 px 必须能连通）
                    if (y % 90) in range(30, 48):
                        continue
                    x = int(round(cx_true + (base_x - cx_true) * (1.0 + k_true * (y - cy))))
                    if 1 <= x < w - 1:
                        img[y, x - 1 : x + 2] = (30, 230, 40)
            tiles.append(img)

        cx_est, k_est = estimate_grid_projection(tiles)
        self.assertGreater(k_est, 0.0, "消失点斜率不应退化为 0（检查 HoughLinesP 参数）")
        self.assertAlmostEqual(k_est, k_true, delta=2.5e-5)
        self.assertAlmostEqual(cx_est, cx_true, delta=15.0)

        rectified, k_ret = rectify_tiles(tiles)
        self.assertAlmostEqual(k_ret, k_est, places=9)
        self.assertEqual(len(rectified), len(tiles))
        self.assertLess(rectified[0].shape[0], h)
        self.assertLess(rectified[0].shape[1], w)


class TestSerpentineStitching(unittest.TestCase):
    def test_serpentine_with_small_edge_step_and_vignette_preserves_bottom(self):
        """回归测试：行尾小步进（45px）+ 暗角 + 蛇形扫描，完整保留底部地图且残差 < 1px。"""
        canvas = _make_textured_island(1600, 1050, seed=7)
        tw, th = 640, 360
        # 故意混入行尾小步进 45 px（旧版 expected_step 会把 <113px 的真实位移强行截断）
        xs_even = [0, 180, 360, 560, 740, 915, 960]
        # 从最底部开始逐行向上（y 从大到小）
        ys_rows = [690, 510, 330, 150, 0]

        rows: list[list[np.ndarray]] = []
        for r, y in enumerate(ys_rows):
            xs = xs_even if r % 2 == 0 else list(reversed(xs_even))
            row_tiles = [_apply_vignette(canvas[y : y + th, x : x + tw]) for x in xs]
            rows.append(row_tiles)

        stitched, mask, summary = stitch_serpentine_rows(rows, phase_response_min=0.55)
        self.assertEqual(summary["tile_count"], len(ys_rows) * len(xs_even))
        self.assertEqual(summary["verified_tiles"], summary["tile_count"])
        self.assertLess(summary["median_residual_px"], 1.0)
        self.assertEqual(summary["stitch_warning"], "")
        self.assertTrue(np.all(mask == 255))
        # 验证底部画布完整覆盖，没有漏掉下方地图
        self.assertGreaterEqual(stitched.shape[0], canvas.shape[0] - 8)
        self.assertGreaterEqual(stitched.shape[1], canvas.shape[1] - 8)
        # 验证底部红色地标像素确实存在于拼接结果的下半部
        bottom_strip = stitched[-130:, :]
        red_pixels = np.count_nonzero(
            (bottom_strip[:, :, 2] > 180) & (bottom_strip[:, :, 0] < 80)
        )
        self.assertGreater(red_pixels, 2000)

    def test_northern_ocean_tail_excluded_without_dropping_bottom(self):
        canvas = _make_textured_island(1100, 780, seed=11)
        tw, th = 500, 320
        xs_even = [0, 160, 320, 480, 600]
        ys_rows = [460, 300, 140, 0]
        rows = [
            [canvas[y : y + th, x : x + tw].copy() for x in (xs_even if r % 2 == 0 else list(reversed(xs_even)))]
            for r, y in enumerate(ys_rows)
        ]
        # 追加一行北侧纯海拖尾行
        ocean_tile = np.full((th, tw, 3), (210, 140, 40), dtype=np.uint8)
        rows.append([ocean_tile.copy() for _ in range(3)])

        stitched, _mask, summary = stitch_serpentine_rows(rows)
        self.assertEqual(len(summary["excluded_ocean_fringe_tiles"]), 3)
        self.assertEqual(len(summary["row_ids"]), 4)
        self.assertGreaterEqual(stitched.shape[0], canvas.shape[0] - 8)

    def test_unaligned_noise_row_raises_instead_of_corrupting_mosaic(self):
        canvas = _make_textured_island(900, 600, seed=19)
        tw, th = 420, 260
        row0 = [canvas[340:600, x : x + tw].copy() for x in (0, 160, 320)]
        rng = np.random.default_rng(99)
        row1 = [rng.integers(0, 255, (th, tw, 3), dtype=np.uint8) for _ in range(3)]
        with self.assertRaises(ValueError):
            stitch_serpentine_rows([row0, row1])

    def test_fit_viewport_shading_recovers_vignette_gain(self):
        canvas = _make_textured_island(900, 500, seed=23)
        # 在平滑色块上验证视口明暗拟合
        smooth_bg = np.full((500, 900, 3), (120, 150, 130), dtype=np.uint8)
        t0 = _apply_vignette(smooth_bg[0:320, 0:480])
        t1 = _apply_vignette(smooth_bg[0:320, 180:660])
        t2 = _apply_vignette(smooth_bg[120:440, 180:660])
        gain = fit_viewport_shading([t0, t1, t2], [(0, 0), (180, 0), (180, 120)], [(0, 1), (1, 2)])
        self.assertIsNotNone(gain)
        assert gain is not None
        # 边缘增益应高于中心增益（补偿暗角）
        self.assertGreater(float(gain[10, 10]), float(gain[160, 240]))


class _FakeScrollMapRuntime:
    """模拟可 WASD 平移的游戏 M 大地图窗口，验证归位左下角 + 蛇形扫图 + 拼接闭环。"""

    def __init__(self, world: np.ndarray, *, client_size: tuple[int, int] = (1920, 1080)) -> None:
        self.world = world
        self.wh, self.ww = world.shape[:2]
        self.fw, self.fh = 1280, 720
        self.frame_viewport = types.SimpleNamespace(frame_size=client_size)
        self.controller = types.SimpleNamespace(resolution=client_size)
        # 初始视角故意停在地图正中央，测试必须先向下再向左归位左下角
        self.vx = (self.ww - self.fw) // 2
        self.vy = (self.wh - self.fh) // 2
        self.region_on = False
        self.zoom_clicks = 0
        self.logs: list[str] = []

    def log(self, msg: str) -> None:
        self.logs.append(msg)

    def sleep(self, _sec: float) -> None:
        return

    def capture(self) -> np.ndarray:
        frame = self.world[self.vy : self.vy + self.fh, self.vx : self.vx + self.fw].copy()
        # 绘制右上角区域负荷开关：开启时为黄色
        x1, y1, x2, y2 = int(round(0.865 * self.fw)), int(round(0.032 * self.fh)), int(round(0.922 * self.fw)), int(round(0.080 * self.fh))
        frame[y1:y2, x1:x2] = (40, 210, 245) if self.region_on else (70, 70, 70)
        return frame

    def click(self, x: int, y: int, *, post_delay: float = 0.0) -> bool:
        _ = post_delay
        if x > int(0.85 * self.fw) and y < int(0.10 * self.fh):
            self.region_on = True
        elif x < int(0.08 * self.fw):
            self.zoom_clicks += 1
        return True

    def hold_key(self, key: str, seconds: float) -> bool:
        # 模拟 1080p 预设（160/140ms）下与原先 2K 预设（55/50ms × 3200px/s）相近的单步位移。
        step = int(round(seconds * 1100.0))
        if key == "backward":
            self.vy = min(self.wh - self.fh, self.vy + step)
        elif key == "forward":
            self.vy = max(0, self.vy - step)
        elif key == "right":
            self.vx = min(self.ww - self.fw, self.vx + step)
        elif key == "left":
            self.vx = max(0, self.vx - step)
        return True


class TestFlatWasdScanner(unittest.TestCase):
    def test_detect_scan_timing_matches_bpp_presets(self):
        dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        rt_2k = types.SimpleNamespace(
            controller=types.SimpleNamespace(resolution=(2560, 1440)),
            frame_viewport=types.SimpleNamespace(frame_size=(1280, 720)),
        )
        rt_1080 = types.SimpleNamespace(
            controller=types.SimpleNamespace(resolution=(1920, 1080)),
            frame_viewport=types.SimpleNamespace(frame_size=(1280, 720)),
        )
        self.assertEqual(_detect_scan_timing(rt_2k, dummy_frame), (0.055, 0.050, 0.40, "BPP标准(2K 2560×1440)"))
        self.assertEqual(_detect_scan_timing(rt_1080, dummy_frame), (0.160, 0.140, 0.42, "BPP标准(1080p及以下 1920×1080)"))
        # 控制器分辨率不可用时退回视口尺寸判断。
        rt_fallback_2k = types.SimpleNamespace(frame_viewport=types.SimpleNamespace(frame_size=(2560, 1440)))
        self.assertEqual(_detect_scan_timing(rt_fallback_2k, dummy_frame), (0.055, 0.050, 0.40, "BPP标准(2K 2560×1440)"))

    def test_seek_returns_none_when_boundary_not_reached(self):
        world = _make_textured_island(1600, 4000, seed=31)
        rt = _FakeScrollMapRuntime(world)
        rt.vy = 0
        # 步数上限设很小，无法到达底边，必须返回 None 而不是静默停在半路漏掉下方地图
        res = _seek(rt, "down", rt.capture(), max_steps=2, hold_sec=0.10, settle=0.0)
        self.assertIsNone(res)

    def test_capture_and_stitch_wasd_end_to_end(self):
        world = _make_textured_island(1900, 1260, seed=55)
        rt = _FakeScrollMapRuntime(world, client_size=(1920, 1080))
        rows = capture_wasd(rt)
        self.assertGreaterEqual(len(rows), 3)
        self.assertTrue(rt.region_on)
        self.assertEqual(rt.zoom_clicks, 8)

        with tempfile.TemporaryDirectory() as td:
            dumped = dump_scan_tiles(rows, td, "tiles")
            self.assertTrue(Path(dumped).is_dir())
            self.assertTrue((Path(dumped) / "tile_000_r00_c00.png").is_file())

            class DummyCache:
                def __init__(self, cache_dir: Path) -> None:
                    self.cache_dir = cache_dir
                    self.pano_bgr: np.ndarray | None = None
                    self.valid_mask: np.ndarray | None = None
                    self.meta: dict = {}
                    self.last_raw_tiles: list[np.ndarray] = []

                def _set_pano_images(self, img: np.ndarray) -> None:
                    self.pano_bgr = img

            cache = DummyCache(Path(td) / "pano")
            ok = stitch_wasd(rows, cache, rt)
            self.assertTrue(ok)
            self.assertIsNotNone(cache.pano_bgr)
            assert cache.pano_bgr is not None
            self.assertTrue(cache.meta.get("already_cropped_valid"))
            self.assertLess(cache.meta["stitch"]["median_residual_px"], 1.5)
            # 确认安全裁剪框对应的全岛高度被完整拼出（含最底行）
            expected_h = (1260 - 720) + int(round(0.68 * 720)) - int(round(0.12 * 720))
            self.assertGreaterEqual(cache.pano_bgr.shape[0], expected_h - 6)


class TestLargestValidRect(unittest.TestCase):
    def test_largest_valid_rect_exact(self):
        m = np.zeros((10, 12), dtype=np.uint8)
        m[2:9, 3:11] = 255
        self.assertEqual(largest_valid_rect(m), (3, 2, 11, 9))


if __name__ == "__main__":
    unittest.main()

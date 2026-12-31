"""End-to-end visual regression tests for Glenn's Goods sell screen using UID-masked real fixtures."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import cv2

from obsyc.agent import glenn_sell_vision as gv
from obsyc.agent.task_control import TaskStopped
from obsyc.agent.vision import read_image

FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "glenn_sell"
FIXTURE_MAIN = FIXTURE_DIR / "glenn_sell_0_main.png"
FIXTURE_BLACKBAND = FIXTURE_DIR / "glenn_sell_1_blackband_3star.png"
FIXTURE_UNDONATED = FIXTURE_DIR / "glenn_sell_2_undonated_1star.png"
FIXTURE_QTY14 = FIXTURE_DIR / "glenn_sell_3_qty14_1star.png"


@dataclass
class _FakeHit:
    text: str
    box: tuple[int, int, int, int]
    score: float = 0.99


class _MockOcrRuntime:
    """ROI-keyed fake OCR runtime matching `gv._OcrRuntime`."""

    def __init__(self, responses: dict[tuple[int, int, int, int], list[_FakeHit]]) -> None:
        self.responses = responses

    def ocr(self, *, roi, frame=None):
        del frame
        key = tuple(int(v) for v in roi)
        if key in self.responses:
            return list(self.responses[key])
        # Support dynamic tight yellow-bubble ROI falling inside BUBBLE_SLIDER_QTY_ROI
        bx, by, bw, bh = gv.BUBBLE_SLIDER_QTY_ROI
        rx, ry, rw, rh = key
        if rx >= bx - 8 and ry >= by - 8 and rx + rw <= bx + bw + 8 and ry + rh <= by + bh + 8:
            return list(self.responses.get(gv.BUBBLE_SLIDER_QTY_ROI, []))
        return []


class GlennSellVisionFixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.img_main = read_image(FIXTURE_MAIN, cv2.IMREAD_COLOR)
        cls.img_blackband = read_image(FIXTURE_BLACKBAND, cv2.IMREAD_COLOR)
        cls.img_undonated = read_image(FIXTURE_UNDONATED, cv2.IMREAD_COLOR)
        cls.img_qty14 = read_image(FIXTURE_QTY14, cv2.IMREAD_COLOR)
        for name, img in (
            ("main", cls.img_main),
            ("blackband", cls.img_blackband),
            ("undonated", cls.img_undonated),
            ("qty14", cls.img_qty14),
        ):
            assert img is not None, f"Missing fixture: {name}"
            assert img.shape == (720, 1280, 3), f"Unexpected shape for {name}: {img.shape}"

    def test_all_fixtures_have_uid_region_masked_black(self) -> None:
        for path in (FIXTURE_MAIN, FIXTURE_BLACKBAND, FIXTURE_UNDONATED, FIXTURE_QTY14):
            img = read_image(path, cv2.IMREAD_COLOR)
            assert img is not None
            uid_strip = img[720 - 55 :, 1280 - 280 :]
            self.assertEqual(int(uid_strip.max()), 0, f"UID region not masked in {path.name}")

    def test_fixture_0_main_screen_grid_and_badges(self) -> None:
        slots = gv.detect_grid_slots(self.img_main)
        self.assertEqual(len(slots), 32)
        self.assertTrue(gv.detect_creature_tab_active_pixel(self.img_main))
        self.assertFalse(gv.detect_bubble_open(self.img_main))
        self.assertIsNone(gv.detect_bubble_stars(self.img_main))
        self.assertFalse(gv.detect_bubble_undonated_pixel(self.img_main))

        warn_coords = sorted((s.row, s.col) for s in slots if s.has_undonated_warn)
        self.assertEqual(warn_coords, [(1, 1), (1, 2), (3, 0), (4, 2)])
        self.assertEqual([s for s in slots if s.is_selected], [])
        self.assertGreaterEqual(sum(1 for s in slots if not s.has_stack_number_hint), 10)
        self.assertGreaterEqual(sum(1 for s in slots if s.has_stack_number_hint), 10)

        rt = _MockOcrRuntime(
            {
                gv.SHOP_HEADER_ROI: [_FakeHit("格连商店", (40, 10, 110, 28))],
                gv.BUY_BUTTON_ROI: [_FakeHit("买东西", (50, 650, 90, 28))],
                gv.TAB_TITLE_ROI: [_FakeHit("生物", (920, 10, 60, 24))],
            }
        )
        self.assertTrue(gv.is_glenn_sell_screen(rt, self.img_main))
        self.assertTrue(gv.is_creature_tab_selected(rt, self.img_main))

    def test_fixture_1_blackband_3star_selected_slot(self) -> None:
        slots = gv.detect_grid_slots(self.img_blackband)
        self.assertEqual(len(slots), 32)
        selected = [s for s in slots if s.is_selected]
        self.assertEqual([(s.row, s.col) for s in selected], [(2, 3)])
        self.assertTrue(gv.detect_bubble_open(self.img_blackband))
        self.assertEqual(gv.detect_bubble_stars(self.img_blackband), 3)
        self.assertFalse(gv.detect_bubble_undonated_pixel(self.img_blackband))

        rt = _MockOcrRuntime(
            {
                gv.BUBBLE_NAME_ROI: [_FakeHit("黑带软棘鱼", (680, 205, 110, 24))],
                gv.BUBBLE_CATEGORY_ROI: [_FakeHit("水生生物·海鱼", (675, 252, 120, 20))],
                gv.BUBBLE_SLIDER_QTY_ROI: [_FakeHit("1", (805, 430, 16, 20))],
            }
        )
        info = gv.inspect_detail_bubble(rt, self.img_blackband, selected[0])
        assert info is not None
        self.assertEqual(info.canonical_name, "黑带软棘鱼")
        self.assertEqual(info.category, "水生生物·海鱼")
        self.assertEqual(info.stars, 3)
        self.assertEqual(info.selected_qty, 1)
        self.assertFalse(info.is_undonated)
        self.assertFalse(info.is_radiant)

    def test_fixture_2_undonated_1star_rainbow_shiner(self) -> None:
        slots = gv.detect_grid_slots(self.img_undonated)
        self.assertEqual(len(slots), 32)
        warn_coords = sorted((s.row, s.col) for s in slots if s.has_undonated_warn)
        self.assertEqual(warn_coords, [(0, 0), (1, 2)])
        selected_coords = sorted((s.row, s.col) for s in slots if s.is_selected)
        self.assertEqual(selected_coords, [(1, 2), (2, 3)])

        self.assertTrue(gv.detect_bubble_open(self.img_undonated))
        self.assertEqual(gv.detect_bubble_stars(self.img_undonated), 1)
        self.assertTrue(gv.detect_bubble_undonated_pixel(self.img_undonated))

        rt = _MockOcrRuntime(
            {
                gv.BUBBLE_NAME_ROI: [_FakeHit("彩虹鱊", (690, 210, 80, 24))],
                gv.BUBBLE_CATEGORY_ROI: [_FakeHit("水生生物·河鱼", (675, 254, 120, 20))],
                gv.BUBBLE_SLIDER_QTY_ROI: [_FakeHit("1", (805, 434, 16, 20))],
            }
        )
        info = gv.inspect_detail_bubble(rt, self.img_undonated)
        assert info is not None
        self.assertEqual(info.canonical_name, "彩虹鱥")
        self.assertEqual(info.category, "水生生物·河鱼")
        self.assertEqual(info.stars, 1)
        self.assertEqual(info.selected_qty, 1)
        self.assertTrue(info.is_undonated)
        self.assertFalse(info.is_radiant)

    def test_fixture_3_qty14_1star_anthias(self) -> None:
        slots = gv.detect_grid_slots(self.img_qty14)
        self.assertEqual(len(slots), 32)
        selected_coords = sorted((s.row, s.col) for s in slots if s.is_selected)
        self.assertEqual(selected_coords, [(1, 2), (2, 3), (5, 1)])

        self.assertTrue(gv.detect_bubble_open(self.img_qty14))
        self.assertEqual(gv.detect_bubble_stars(self.img_qty14), 1)
        self.assertFalse(gv.detect_bubble_undonated_pixel(self.img_qty14))

        tight_qty_roi = gv._locate_yellow_qty_bubble_roi(self.img_qty14)
        self.assertIsNotNone(tight_qty_roi)

        rt = _MockOcrRuntime(
            {
                gv.BUBBLE_NAME_ROI: [_FakeHit("花鮨", (710, 210, 50, 24))],
                gv.BUBBLE_CATEGORY_ROI: [_FakeHit("水生生物·海鱼", (675, 256, 120, 20))],
                gv.BUBBLE_SLIDER_QTY_ROI: [_FakeHit("14", (802, 438, 28, 22))],
            }
        )
        info = gv.inspect_detail_bubble(rt, self.img_qty14)
        assert info is not None
        self.assertEqual(info.canonical_name, "花鮨")
        self.assertEqual(info.category, "水生生物·海鱼")
        self.assertEqual(info.stars, 1)
        self.assertEqual(info.selected_qty, 14)
        self.assertFalse(info.is_undonated)
        self.assertFalse(info.is_radiant)
        self.assertEqual(info.minus_btn_xy, gv.SLIDER_MINUS_XY)

    def test_radiant_text_and_grid_scroll_fingerprint(self) -> None:
        rt = _MockOcrRuntime(
            {
                gv.BUBBLE_NAME_ROI: [_FakeHit("焕彩·花鮨", (690, 210, 90, 24))],
                gv.BUBBLE_CATEGORY_ROI: [_FakeHit("水生生物·海鱼", (675, 256, 120, 20))],
                gv.BUBBLE_SLIDER_QTY_ROI: [_FakeHit("2", (802, 438, 18, 22))],
            }
        )
        info = gv.inspect_detail_bubble(rt, self.img_qty14)
        assert info is not None
        self.assertTrue(info.is_radiant)

        fp0 = gv.compute_grid_fingerprint(self.img_main)
        fp1 = gv.compute_grid_fingerprint(self.img_blackband)
        self.assertTrue(gv.grid_frames_similar(fp0, fp0))
        self.assertFalse(gv.grid_frames_similar(fp0, fp1))

    def test_glenn_sell_screen_gate_supports_unselected_and_selected_and_rejects_buy_screen(self) -> None:
        # 1. Unselected sell screen: header + bottom-left `买东西`
        rt_unselected = _MockOcrRuntime(
            {
                gv.SHOP_HEADER_ROI: [_FakeHit("★格连商店", (40, 10, 110, 28), 0.30)],
                gv.BUY_BUTTON_ROI: [_FakeHit("买东西", (110, 660, 80, 28), 1.0)],
            }
        )
        self.assertTrue(gv.is_glenn_sell_screen(rt_unselected, self.img_main))

        # 2. Pre-selected sell screen where bottom-left OCR misses, fallback to `出售物品(N)`
        rt_selected_fallback = _MockOcrRuntime(
            {
                gv.SHOP_HEADER_ROI: [_FakeHit("格连商店", (40, 10, 110, 28), 0.50)],
                gv.BUY_BUTTON_ROI: [],
                gv.FORBIDDEN_SELL_BUTTON_ROI: [_FakeHit("出售物品（3）", (680, 660, 120, 28), 0.50)],
            }
        )
        self.assertTrue(gv.is_glenn_sell_screen(rt_selected_fallback, self.img_qty14))

        # 3. Unselected sell screen fallback via `选择出售物品`
        rt_unselected_fallback = _MockOcrRuntime(
            {
                gv.SHOP_HEADER_ROI: [_FakeHit("格连商店", (40, 10, 110, 28), 0.50)],
                gv.BUY_BUTTON_ROI: [],
                gv.FORBIDDEN_SELL_BUTTON_ROI: [_FakeHit("选择出售物品", (680, 660, 120, 28), 1.0)],
            }
        )
        self.assertTrue(gv.is_glenn_sell_screen(rt_unselected_fallback, self.img_main))

        # 4. Buy screen (bottom-left shows `卖东西`) must be rejected
        rt_buy_screen = _MockOcrRuntime(
            {
                gv.SHOP_HEADER_ROI: [_FakeHit("格连商店", (40, 10, 110, 28), 1.0)],
                gv.BUY_BUTTON_ROI: [_FakeHit("卖东西", (110, 660, 80, 28), 1.0)],
                gv.FORBIDDEN_SELL_BUTTON_ROI: [],
            }
        )
        self.assertFalse(gv.is_glenn_sell_screen(rt_buy_screen, self.img_main))

    def test_yellow_qty_bubble_detection_and_only_rec_preprocessing(self) -> None:
        self.assertIsNone(gv._locate_yellow_qty_bubble_box(self.img_main))
        for label, img in (
            ("blackband_1", self.img_blackband),
            ("undonated_1", self.img_undonated),
            ("qty14", self.img_qty14),
        ):
            with self.subTest(fixture=label):
                box = gv._locate_yellow_qty_bubble_box(img)
                self.assertIsNotNone(box)
                assert box is not None
                ax, ay, bw, bh = box
                self.assertGreaterEqual(ay, 418)
                self.assertLessEqual(ay + bh, 472)
                self.assertTrue(18 <= bw <= 56)
                self.assertTrue(18 <= bh <= 50)

                rendered = gv._render_qty_bubble_for_only_rec(img, box)
                # Verify 6px top/bottom and 10px left/right white padding and black foreground strokes
                self.assertEqual(int(rendered[:6, :, :].min()), 255)
                self.assertEqual(int(rendered[-6:, :, :].min()), 255)
                self.assertEqual(int(rendered[:, :10, :].min()), 255)
                self.assertEqual(int(rendered[:, -10:, :].min()), 255)
                black_pixels = int((rendered[:, :, 0] == 0).sum())
                self.assertGreater(black_pixels, 10)

    def test_read_selected_quantity_prefers_only_rec_and_avoids_coin_row(self) -> None:
        class _FakeDetail:
            def __init__(self, text: str, score: float) -> None:
                self.filtered_results = [_FakeHit(text, (0, 0, 20, 20), score)]
                self.all_results = self.filtered_results
                self.best_result = self.filtered_results[0]
                self.raw_detail = {}

        class _FakeContext:
            def __init__(self, pre_text: str, raw_text: str, pre_score: float = 0.98, raw_score: float = 0.94) -> None:
                self.pre_text = pre_text
                self.raw_text = raw_text
                self.pre_score = pre_score
                self.raw_score = raw_score
                self.calls: list[dict[str, object]] = []

            def run_recognition(self, entry: str, image, override: dict[str, object]):
                del entry
                node_cfg = override["Obsyc_Daily_OCR"]
                assert isinstance(node_cfg, dict)
                self.calls.append({"shape": image.shape, "override": node_cfg})
                # Both inputs are now cropped. The preprocessed badge is monochrome.
                if (image[:, :, 0] == image[:, :, 2]).all():
                    return _FakeDetail(self.pre_text, self.pre_score) if self.pre_text else None
                return _FakeDetail(self.raw_text, self.raw_score) if self.raw_text else None

        class _RuntimeWithContext:
            def __init__(self, ctx: _FakeContext) -> None:
                self.context = ctx
                self.ocr_rois: list[tuple[int, int, int, int]] = []

            def ocr(self, *, roi, frame=None):
                del frame
                self.ocr_rois.append(tuple(int(v) for v in roi))
                return []

        # 1. Single digit `1` via only_rec on fixture 1 & 2
        for img in (self.img_blackband, self.img_undonated):
            ctx = _FakeContext(pre_text="1", raw_text="1", pre_score=0.992, raw_score=0.939)
            rt = _RuntimeWithContext(ctx)
            qty = gv.read_selected_quantity(rt, img)
            self.assertEqual(qty, 1)
            self.assertEqual(len(ctx.calls), 2)
            for call in ctx.calls:
                self.assertTrue(call["override"]["only_rec"])  # type: ignore[index]
            self.assertEqual(rt.ocr_rois, [])

        # 2. Double digit `14` via only_rec on fixture 3 (even if preprocessed misses, raw inner ROI succeeds)
        ctx14 = _FakeContext(pre_text="", raw_text="14", pre_score=0.0, raw_score=0.9999)
        rt14 = _RuntimeWithContext(ctx14)
        self.assertEqual(gv.read_selected_quantity(rt14, self.img_qty14), 14)

        # 3. No-context fallback: every fallback ROI passed to runtime.ocr has top y >= 424 (strictly below coin row)
        class _RecordingFallbackRuntime:
            def __init__(self) -> None:
                self.seen_rois: list[tuple[int, int, int, int]] = []

            def ocr(self, *, roi, frame=None):
                del frame
                r = tuple(int(v) for v in roi)
                self.seen_rois.append(r)
                # Simulate coin row bleeding if ROI ever went above y=424
                if r[1] < 424:
                    return [_FakeHit("630", (790, 395, 50, 24), 0.99)]
                return [_FakeHit("14", (798, 434, 28, 22), 0.95)]

        fb_rt = _RecordingFallbackRuntime()
        self.assertEqual(gv.read_selected_quantity(fb_rt, self.img_qty14), 14)
        self.assertTrue(fb_rt.seen_rois)
        for roi in fb_rt.seen_rois:
            self.assertGreaterEqual(roi[1], 424)
        self.assertGreaterEqual(gv.BUBBLE_SLIDER_QTY_ROI[1], 424)

    def test_bubble_slider_min_xy_lands_on_left_yellow_track(self) -> None:
        sx, sy = gv.BUBBLE_SLIDER_MIN_XY
        # Must sit to the right of the `-` button and well outside the forbidden sell button ROI
        self.assertGreater(sx, gv.SLIDER_MINUS_XY[0] + 20)
        fx, fy, fw, fh = gv.FORBIDDEN_SELL_BUTTON_ROI
        self.assertFalse(fx <= sx <= fx + fw and fy <= sy <= fy + fh)

        # Verify a small neighborhood around BUBBLE_SLIDER_MIN_XY hits the bright yellow track
        # on both fixture 1 (qty=1) and fixture 3 (qty=14)
        for label, img in (("blackband_1", self.img_blackband), ("qty14", self.img_qty14)):
            with self.subTest(fixture=label):
                patch = img[sy - 6 : sy + 7, sx - 6 : sx + 7]
                hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
                yellow_px = int(
                    (
                        (hsv[:, :, 0] >= 15)
                        & (hsv[:, :, 0] <= 32)
                        & (hsv[:, :, 1] > 120)
                        & (hsv[:, :, 2] > 160)
                    ).sum()
                )
                self.assertGreaterEqual(yellow_px, 15)

    def test_load_undonated_warn_template_supports_non_ascii_path(self) -> None:
        src_tpl = gv.app_root() / gv._WARN_TEMPLATE_REL_PATH
        self.assertTrue(src_tpl.is_file())
        with tempfile.TemporaryDirectory() as tmp:
            cn_root = Path(tmp) / "中文路径_测试目录"
            dst_tpl = cn_root / gv._WARN_TEMPLATE_REL_PATH
            dst_tpl.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_tpl, dst_tpl)
            gv.load_undonated_warn_template.cache_clear()
            try:
                with patch.object(gv, "app_root", return_value=cn_root):
                    tpl = gv.load_undonated_warn_template()
                self.assertIsNotNone(tpl)
                assert tpl is not None
                self.assertGreater(tpl.size, 0)
            finally:
                gv.load_undonated_warn_template.cache_clear()

    def test_run_only_rec_int_reraises_task_stopped(self) -> None:
        class _StoppedContext:
            def run_recognition(self, entry: str, image, override: dict[str, object]):
                del entry, image, override
                raise TaskStopped("任务已停止")

        with self.assertRaises(TaskStopped):
            gv.read_number(_StoppedContext(), self.img_blackband)


if __name__ == "__main__":
    unittest.main()

"""Offline unit tests for grocery shop bulk purchase (`agent/action/shop_bulk_buy.py`)."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from obsyc.agent import shop_bulk_buy_vision
from obsyc.agent.action import shop_bulk_buy as shop_bulk_buy_mod
from obsyc.agent.action.shop_bulk_buy import (
    ITEM_CN_NAME,
    ITEM_ORDER,
    ShopBulkBuyAction,
    ShopBulkBuyVision,
    _parse_shop_params,
    run_shop_bulk_buy,
)
from obsyc.agent.daily.runtime import OCRHit
from obsyc.agent.game_view import DisplayProfile, hud_x, parse_game_frame
from obsyc.agent.network_recovery import NetworkRecovered
from obsyc.agent.shared.reward_page import RewardPage

ROOT = Path(__file__).resolve().parents[1]


def _paste_bgra(canvas: np.ndarray, bgra: np.ndarray, cx: int, cy: int) -> None:
    h, w = bgra.shape[:2]
    x0 = cx - w // 2
    y0 = cy - h // 2
    alpha = bgra[:, :, 3:4].astype(np.float32) / 255.0
    fg = bgra[:, :, :3].astype(np.float32)
    dst = canvas[y0 : y0 + h, x0 : x0 + w].astype(np.float32)
    canvas[y0 : y0 + h, x0 : x0 + w] = np.clip(fg * alpha + dst * (1.0 - alpha), 0, 255).astype(np.uint8)


def _draw_shop_card(
    canvas: np.ndarray,
    fx: int,
    fy: int,
    *,
    fw: int = 150,
    fh: int = 46,
    bgra: np.ndarray | None = None,
    sold_out: bool = False,
) -> tuple[int, int]:
    """Draw a synthetic 720p grocery card with dark price footer."""
    card_top = fy - int(round(0.92 * fw))
    card_bg = (183, 202, 203)
    cv2.rectangle(canvas, (fx, card_top), (fx + fw, fy + fh), (218, 226, 226), -1)
    cv2.rectangle(canvas, (fx + 4, card_top + 4), (fx + fw - 4, fy), card_bg, -1)
    cv2.rectangle(canvas, (fx, fy), (fx + fw, fy + fh), (64, 67, 68), -1)
    icx = fx + fw // 2
    icy = fy - int(round(0.54 * fw))
    if bgra is not None:
        _paste_bgra(canvas, bgra, icx, icy)
    else:
        cv2.circle(canvas, (icx, icy), 26, (105, 160, 120), -1)
    if sold_out:
        patch = canvas[card_top + 4 : fy, fx + 4 : fx + fw - 4].astype(np.float32) * 0.72
        canvas[card_top + 4 : fy, fx + 4 : fx + fw - 4] = patch.astype(np.uint8)
    return (icx, (card_top + fy) // 2)


def _build_shop_grid(
    templates: dict[str, np.ndarray],
    *,
    sold_out_items: set[str] | None = None,
    underline_tab_box: tuple[int, int, int, int] | None = (450, 50, 110, 32),
    canvas_size: tuple[int, int] = (1280, 720),
    cols: tuple[int, ...] = (220, 386, 552, 718),
    rows: tuple[int, ...] = (290, 480),
    card_w: int = 150,
    card_h: int = 46,
) -> np.ndarray:
    sold_out_items = sold_out_items or set()
    cw, ch = canvas_size
    canvas = np.full((ch, cw, 3), (110, 128, 145), dtype=np.uint8)
    if underline_tab_box is not None:
        tx, ty, tw, th = underline_tab_box
        cv2.rectangle(canvas, (tx - 6, ty + th + 6), (tx + tw + 6, ty + th + 14), (210, 244, 250), -1)
    layout = {
        (0, 2): "meat",
        (0, 3): "egg",
        (1, 0): "milk",
    }
    for r_idx, fy in enumerate(rows):
        for c_idx, fx in enumerate(cols):
            key = layout.get((r_idx, c_idx))
            bgra = templates[key] if key else None
            _draw_shop_card(canvas, fx, fy, fw=card_w, fh=card_h, bgra=bgra, sold_out=(key in sold_out_items))
    return canvas


def _build_purchase_modal(
    item_bgra: np.ndarray | None,
    *,
    at_max: bool,
    show_header: bool = True,
    show_preview: bool = True,
    currency: str = "coin",
    single_button: bool = False,
    bright_occlude_plus: bool = False,
    partial_track_grey_plus: bool = False,
    canvas_size: tuple[int, int] = (1280, 720),
    panel_size: tuple[int, int] = (700, 415),
) -> np.ndarray:
    cw, ch = canvas_size
    mw, mh = panel_size
    canvas = np.full((ch, cw, 3), (125, 130, 118), dtype=np.uint8)
    x0 = (cw - mw) // 2
    y0 = max(48, (ch - mh) // 2)
    if show_header:
        cv2.rectangle(canvas, (x0, y0 - 40), (x0 + mw, y0), (66, 65, 60), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + mw, y0 + mh), (218, 235, 238), -1)

    # Preview circle
    if show_preview:
        preview_cx = x0 + int(round(0.20 * mw))
        preview_cy = y0 + int(round(0.45 * mh))
        cv2.circle(canvas, (preview_cx, preview_cy), 62, (175, 160, 122), -1)
        if item_bgra is not None:
            _paste_bgra(canvas, item_bgra, preview_cx, preview_cy)

    # Quantity slider bar
    bar_x0 = x0 + int(round(0.558 * mw))
    bar_x1 = x0 + int(round(0.832 * mw))
    bar_y = y0 + int(round(0.552 * mh))
    cv2.rectangle(canvas, (bar_x0, bar_y - 11), (bar_x1, bar_y + 11), (55, 58, 60), -1)
    fill_x1 = bar_x1 if at_max else bar_x0 + 26
    cv2.rectangle(canvas, (bar_x0, bar_y - 11), (fill_x1, bar_y + 11), (95, 208, 240), -1)

    # [+] button
    plus_cx = x0 + int(round(0.880 * mw))
    if bright_occlude_plus:
        plus_color = (235, 235, 235)
    elif at_max or partial_track_grey_plus:
        plus_color = (140, 140, 140)
    else:
        plus_color = (55, 58, 60)
    cv2.circle(canvas, (plus_cx, bar_y), 16, plus_color, -1)

    # Total cost currency indicator
    coin_cx = x0 + int(round(0.79 * mw))
    coin_cy = y0 + int(round(0.71 * mh))
    if currency == "coin":
        cv2.circle(canvas, (coin_cx, coin_cy), 15, (85, 195, 235), -1)
    elif currency == "gem":
        cv2.circle(canvas, (coin_cx, coin_cy), 15, (215, 150, 110), -1)

    # Cancel and Buy buttons (or single centered alert button)
    btn_hw = max(70, int(round(0.157 * mw)))
    if single_button:
        bx = x0 + int(round(0.50 * mw))
        by = y0 + int(round(0.902 * mh))
        cv2.rectangle(canvas, (bx - btn_hw - 10, by - 26), (bx + btn_hw + 10, by + 26), (48, 52, 56), -1)
    else:
        for rel_x in (0.313, 0.696):
            bx = x0 + int(round(rel_x * mw))
            by = y0 + int(round(0.902 * mh))
            cv2.rectangle(canvas, (bx - btn_hw, by - 26), (bx + btn_hw, by + 26), (48, 52, 56), -1)
    return canvas


def _build_reward_overlay(
    title_bgr: np.ndarray,
    cont_bgr: np.ndarray,
    *,
    canvas_size: tuple[int, int] = (1280, 720),
) -> np.ndarray:
    cw, ch = canvas_size
    canvas = np.full((ch, cw, 3), 26, dtype=np.uint8)
    band_left = (cw - 1280) // 2
    th, tw = title_bgr.shape[:2]
    ch_c, cw_c = cont_bgr.shape[:2]
    title_y = min(ch - th, max(0, int(round(ch * (145.0 / 720.0)))))
    cont_y = min(ch - ch_c, max(0, ch - (720 - 640)))
    canvas[title_y : title_y + th, band_left + 600 : band_left + 600 + tw] = title_bgr
    canvas[cont_y : cont_y + ch_c, band_left + 589 : band_left + 589 + cw_c] = cont_bgr
    return canvas


def _modal_ocr_hits(
    item_label: str,
    *,
    header: str = "购买物品",
    buy_label: str = "购买",
    extra_hits: list[OCRHit] | None = None,
) -> list[OCRHit]:
    hits = [
        OCRHit(header, (585, 120, 110, 26)),
        OCRHit(item_label, (558, 175, 90, 28)),
        OCRHit("10", (558, 212, 34, 22)),
        OCRHit("取消", (475, 510, 70, 26)),
        OCRHit(buy_label, (742, 510, 70, 26)),
    ]
    if extra_hits:
        hits.extend(extra_hits)
    return hits


class _ModalOCRStub:
    def __init__(self, hits: list[OCRHit]) -> None:
        self._hits = hits

    def ocr(self, *, roi=(0, 0, 1280, 720), frame=None) -> list[OCRHit]:
        del frame
        rx, ry, rw, rh = roi
        return [
            h
            for h in self._hits
            if rx <= h.center[0] <= rx + rw and ry <= h.center[1] <= ry + rh
        ]

    def find_text(self, patterns, *, roi=(0, 0, 1280, 720), frame=None, exact=False, ignore_case=False):
        del frame
        pats = [patterns] if isinstance(patterns, str) else list(patterns)
        for p in pats:
            p_cmp = p.casefold() if ignore_case else p
            for h in self.ocr(roi=roi):
                t_cmp = h.text.casefold() if ignore_case else h.text
                if (t_cmp == p_cmp) if exact else (p_cmp in t_cmp):
                    return h
        return None


class TestShopBulkBuy(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.vision = ShopBulkBuyVision()
        cls.reward_page = RewardPage()
        tpl_dir = ROOT / "resource" / "image" / "exploration"
        cls.item_templates = {
            k: cv2.imdecode(np.fromfile(str(tpl_dir / f"shop_{k}_icon.png"), np.uint8), cv2.IMREAD_UNCHANGED)
            for k in ITEM_ORDER
        }
        cooking_dir = ROOT / "resource" / "image" / "cooking"
        cls.title_bgr = cv2.imdecode(np.fromfile(str(cooking_dir / "cook_reward_title.png"), np.uint8), cv2.IMREAD_COLOR)
        cls.cont_bgr = cv2.imdecode(np.fromfile(str(cooking_dir / "cook_reward_continue.png"), np.uint8), cv2.IMREAD_COLOR)

    def test_templates_loaded_and_bgra(self) -> None:
        self.assertTrue(self.vision.ready)
        for key, tpl in self.item_templates.items():
            self.assertEqual(tpl.shape, (74, 74, 4), f"Unexpected template shape for {key}")

    def test_find_item_card_distinguishes_meat_egg_milk_and_sold_out(self) -> None:
        grid = _build_shop_grid(self.item_templates)
        for key in ITEM_ORDER:
            hit = self.vision.find_item_card(grid, key)
            self.assertIsNotNone(hit, f"Expected card hit for {key}")
            assert hit is not None
            self.assertFalse(hit.sold_out)
            self.assertGreaterEqual(hit.score, 0.90)

        empty_grid = _build_shop_grid(self.item_templates)
        empty_grid[:, 530:] = 90
        empty_grid[330:, :] = 90
        for key in ITEM_ORDER:
            self.assertIsNone(self.vision.find_item_card(empty_grid, key))

        sold_grid = _build_shop_grid(self.item_templates, sold_out_items={"milk"})
        milk_hit = self.vision.find_item_card(sold_grid, "milk")
        self.assertIsNotNone(milk_hit)
        assert milk_hit is not None
        self.assertTrue(milk_hit.sold_out)

    def test_purchase_modal_structural_currency_header_and_slider_fail_closed(self) -> None:
        m_min = _build_purchase_modal(self.item_templates["meat"], at_max=False)
        m_max = _build_purchase_modal(self.item_templates["meat"], at_max=True)

        modal_min = self.vision.detect_purchase_modal(m_min)
        modal_max = self.vision.detect_purchase_modal(m_max)
        self.assertIsNotNone(modal_min)
        self.assertIsNotNone(modal_max)
        assert modal_min is not None and modal_max is not None

        self.assertFalse(self.vision.is_slider_at_max(m_min, modal_min))
        self.assertTrue(self.vision.is_slider_at_max(m_max, modal_max))

        # Fail-closed slider: occluded [+] at min slider OR partial track with grey [+] both return False
        m_occ = _build_purchase_modal(self.item_templates["meat"], at_max=False, bright_occlude_plus=True)
        m_part = _build_purchase_modal(self.item_templates["meat"], at_max=False, partial_track_grey_plus=True)
        self.assertFalse(self.vision.is_slider_at_max(m_occ, modal_min))
        self.assertFalse(self.vision.is_slider_at_max(m_part, modal_min))

        # Structural rejections: missing header bar, missing teal plate, non-coin gem currency, single button
        self.assertIsNone(self.vision.detect_purchase_modal(_build_purchase_modal(self.item_templates["meat"], at_max=False, show_header=False)))
        self.assertIsNone(self.vision.detect_purchase_modal(_build_purchase_modal(self.item_templates["meat"], at_max=False, show_preview=False)))
        self.assertIsNone(self.vision.detect_purchase_modal(_build_purchase_modal(self.item_templates["meat"], at_max=False, currency="gem")))

        m_single = _build_purchase_modal(self.item_templates["meat"], at_max=False, single_button=True)
        self.assertIsNone(self.vision.detect_purchase_modal(m_single))
        self.assertEqual(self.vision.detect_unexpected_dialog_cancel(m_single), (-1, -1))
        m_gem_2btn = _build_purchase_modal(self.item_templates["meat"], at_max=False, currency="gem")
        cancel_pt = self.vision.detect_unexpected_dialog_cancel(m_gem_2btn)
        self.assertIsNotNone(cancel_pt)
        assert cancel_pt is not None
        self.assertGreater(cancel_pt[0], 0)

        reward = _build_reward_overlay(self.title_bgr, self.cont_bgr)
        self.assertTrue(self.vision.is_reward_overlay(reward, reward_page=self.reward_page))
        self.assertFalse(self.vision.is_reward_overlay(m_min, reward_page=self.reward_page))

    def test_purchase_modal_accepts_narrow_gap_but_rejects_joined_buttons(self) -> None:
        frame = _build_purchase_modal(self.item_templates["meat"], at_max=False)
        # The observed 594 px panel had only 14 px between the two buttons.
        # Scale that layout to the 700 px synthetic panel.
        cx, cy = 640, 524
        dark = (48, 52, 56)
        cream = (218, 235, 238)
        frame[cy - 26:cy + 27, cx - 40:cx + 40] = dark
        frame[cy - 26:cy + 27, cx - 8:cx + 8] = cream
        self.assertIsNotNone(self.vision.detect_purchase_modal(frame))

        # A wide continuous button or a small text highlight is not a separator.
        frame[cy - 26:cy + 27, cx - 8:cx + 8] = dark
        self.assertIsNone(self.vision.detect_purchase_modal(frame))
        frame[cy - 5:cy + 5, cx - 8:cx + 8] = cream
        self.assertIsNone(self.vision.detect_purchase_modal(frame))
        self.assertEqual(self.vision.detect_unexpected_dialog_cancel(frame), (-1, -1))

    def test_validate_modal_rejects_substring_traps_forbidden_terms_and_visual_mismatch(self) -> None:
        m_meat = _build_purchase_modal(self.item_templates["meat"], at_max=False)
        modal = self.vision.detect_purchase_modal(m_meat)
        self.assertIsNotNone(modal)
        assert modal is not None

        # Valid visual + valid OCR passes
        ok, reason = self.vision.validate_modal_for_item(
            m_meat, modal, "meat", runtime=_ModalOCRStub(_modal_ocr_hits("肉"))
        )
        self.assertTrue(ok, reason)

        # The stock icon can be read as '$'. Only the title uses the narrower
        # region; forbidden text must still be checked across the whole dialog.
        stock_row = (580, 218, 50, 20)
        for text, expected in (("$10", (True, "")), ("前往兑换", (False, "forbidden_modal_keyword"))):
            with self.subTest(stock=text):
                hits = _modal_ocr_hits("肉")
                hits[2] = OCRHit(text, stock_row)
                result = self.vision.validate_modal_for_item(m_meat, modal, "meat", runtime=_ModalOCRStub(hits))
                self.assertEqual(result, expected)

        # Visual icon mismatch must NEVER fall back to matching OCR text
        self.assertEqual(
            self.vision.validate_modal_for_item(
                m_meat, modal, "egg", runtime=_ModalOCRStub(_modal_ocr_hits("蛋"))
            ),
            (False, "preview_mismatch"),
        )

        # Substring traps must be rejected strictly
        for trap, target_key in (("多肉", "meat"), ("蛋糕", "egg"), ("奶油", "milk")):
            m_item = _build_purchase_modal(self.item_templates[target_key], at_max=False)
            md_item = self.vision.detect_purchase_modal(m_item)
            assert md_item is not None
            self.assertEqual(
                self.vision.validate_modal_for_item(
                    m_item, md_item, target_key, runtime=_ModalOCRStub(_modal_ocr_hits(trap))
                ),
                (False, "item_name_mismatch"),
            )

        # Wrong modal header, forbidden keyword, wrong Buy label, and empty OCR must all reject
        self.assertEqual(
            self.vision.validate_modal_for_item(
                m_meat, modal, "meat", runtime=_ModalOCRStub(_modal_ocr_hits("肉", header="货币兑换"))
            ),
            (False, "forbidden_modal_keyword"),
        )
        self.assertEqual(
            self.vision.validate_modal_for_item(
                m_meat, modal, "meat", runtime=_ModalOCRStub(_modal_ocr_hits("肉", header="确认提示"))
            ),
            (False, "modal_header_mismatch"),
        )
        self.assertEqual(
            self.vision.validate_modal_for_item(
                m_meat,
                modal,
                "meat",
                runtime=_ModalOCRStub(
                    _modal_ocr_hits("肉", extra_hits=[OCRHit("金币不足，是否前往兑换", (640, 380, 220, 26))])
                ),
            ),
            (False, "forbidden_modal_keyword"),
        )
        self.assertEqual(
            self.vision.validate_modal_for_item(
                m_meat, modal, "meat", runtime=_ModalOCRStub(_modal_ocr_hits("肉", buy_label="充值"))
            ),
            (False, "forbidden_modal_keyword"),
        )
        self.assertEqual(
            self.vision.validate_modal_for_item(
                m_meat, modal, "meat", runtime=_ModalOCRStub(_modal_ocr_hits("肉", buy_label="继续"))
            ),
            (False, "buy_button_mismatch"),
        )
        self.assertEqual(
            self.vision.validate_modal_for_item(m_meat, modal, "meat", runtime=_ModalOCRStub([])),
            (False, "modal_ocr_empty"),
        )

    def test_parse_shop_params(self) -> None:
        self.assertEqual(
            _parse_shop_params(
                {
                    "from_ui": True,
                    "items": {"meat": False, "egg": True, "milk": False},
                    "use_custom_loops": True,
                    "custom_loops": "20",
                }
            ),
            (["egg"], 20),
        )
        self.assertEqual(
            _parse_shop_params(
                {
                    "from_ui": True,
                    "items": {"meat": True, "egg": True, "milk": True},
                    "loops": 10,
                    "use_custom_loops": False,
                }
            ),
            (["meat", "egg", "milk"], 10),
        )
        self.assertEqual(
            _parse_shop_params({"from_ui": True, "items": {"meat": False, "egg": False, "milk": False}}),
            ([], 10),
        )

    def _make_runtime(self, grid_normal, reward, modals, **opts):
        item_templates = self.item_templates

        class _FakeRuntime:
            def __init__(self) -> None:
                self.stopped = False
                self.state = "grid"
                self.modal_item = "meat"
                self.current_round = 0
                self.scrolled_down = False
                self.tab_mode = opts.get("tab_mode", "grocery_active")
                self.override_item = opts.get("override_item")
                self.override_on_round: dict[int, str] = dict(opts.get("override_on_round", {}))
                self.slow_modal_polls: int = int(opts.get("slow_modal_polls", 0))
                self.vanish_without_reward: bool = bool(opts.get("vanish_without_reward", False))
                self.stuck_modal_insufficient: bool = bool(opts.get("stuck_modal_insufficient", False))
                self.slider_never_max: bool = bool(opts.get("slider_never_max", False))
                self.require_scroll_top_for_egg: bool = bool(opts.get("require_scroll_top_for_egg", False))
                self.buy_clicks = 0
                self.cancel_clicks = 0
                self.dismiss_clicks = 0
                self.swipes = 0
                self.scroll_dys: list[int] = []
                self.logs: list[str] = []
                self._grid_cache: dict[tuple[str, bool], np.ndarray] = {}

            def _current_grid(self) -> np.ndarray:
                cache_key = (self.tab_mode, self.scrolled_down)
                cached = self._grid_cache.get(cache_key)
                if cached is not None:
                    return cached
                if self.tab_mode == "switchable_garden_first":
                    g = _build_shop_grid(item_templates, underline_tab_box=(700, 50, 110, 32))
                elif self.require_scroll_top_for_egg:
                    g = grid_normal.copy()
                    if self.scrolled_down:
                        # Top row scrolled out: milk (bottom) and meat (copied into bottom slot) visible, egg hidden!
                        g[140:335, :] = (110, 128, 145)
                        # Place meat in bottom col 2 while scrolled down
                        g[340:530, 535:705] = grid_normal[145:335, 535:705]
                    else:
                        # At top: meat & egg visible, meat only below fold (hide meat on top row so meat requires scroll down)
                        g[140:335, 540:710] = (110, 128, 145)
                else:
                    g = grid_normal
                self._grid_cache[cache_key] = g
                return g

            def _visible_card_centers(self) -> dict[str, tuple[int, int]]:
                if self.require_scroll_top_for_egg:
                    if self.scrolled_down:
                        return {"meat": (627, 416), "milk": (295, 411)}
                    return {"egg": (793, 221), "milk": (295, 411)}
                return {"meat": (627, 221), "egg": (793, 221), "milk": (295, 411)}

            def capture(self) -> np.ndarray:
                if self.state == "grid":
                    return self._current_grid()
                if self.state == "modal_min":
                    return modals[(self.modal_item, False)]
                if self.state == "modal_max":
                    return modals[(self.modal_item, True)]
                if self.state == "settling_modal":
                    self.slow_modal_polls -= 1
                    if self.slow_modal_polls <= 0:
                        if self.vanish_without_reward:
                            self.state = "grid"
                            return self._current_grid()
                        if not self.stuck_modal_insufficient:
                            self.state = "reward"
                            return reward
                    return modals[(self.modal_item, True)]
                return reward

            def ocr(self, *, roi=(0, 0, 1280, 720), frame=None) -> list[OCRHit]:
                del frame
                rx, ry, rw, rh = roi
                if self.state in ("modal_min", "modal_max", "settling_modal"):
                    hits = _modal_ocr_hits(ITEM_CN_NAME[self.modal_item])
                elif self.state == "reward":
                    hits = [OCRHit("获得物品", (600, 145, 110, 30))]
                else:
                    if self.tab_mode == "grocery_active":
                        hits = [
                            OCRHit("备忘所需", (230, 50, 110, 32)),
                            OCRHit("杂货小物", (450, 50, 110, 32)),
                            OCRHit("缤纷园艺", (700, 50, 110, 32)),
                        ]
                    elif self.tab_mode == "switchable_garden_first":
                        hits = [
                            OCRHit("杂货小物", (450, 50, 110, 32)),
                            OCRHit("缤纷园艺", (700, 50, 110, 32)),
                        ]
                    elif self.tab_mode == "other_tab_only":
                        hits = [
                            OCRHit("备忘所需", (230, 50, 110, 32)),
                            OCRHit("缤纷园艺", (700, 50, 110, 32)),
                        ]
                    else:
                        hits = []
                return [
                    h
                    for h in hits
                    if rx <= h.center[0] <= rx + rw and ry <= h.center[1] <= ry + rh
                ]

            def find_text(self, patterns, *, roi=(0, 0, 1280, 720), frame=None, exact=False, ignore_case=False):
                pats = [patterns] if isinstance(patterns, str) else list(patterns)
                hits = self.ocr(roi=roi, frame=frame)
                for p in pats:
                    p_cmp = p.casefold() if ignore_case else p
                    for h in hits:
                        t_cmp = h.text.casefold() if ignore_case else h.text
                        if (t_cmp == p_cmp) if exact else (p_cmp in t_cmp):
                            return h
                return None

            def click_box(self, box, *, post_delay: float = 0.0) -> bool:
                del post_delay
                if self.tab_mode == "switchable_garden_first" and 440 <= box[0] <= 570:
                    self.tab_mode = "grocery_active"
                return True

            def click(self, x: int, y: int, *, post_delay: float = 0.0) -> bool:
                del post_delay
                if self.state == "grid":
                    for k, (cx, cy) in self._visible_card_centers().items():
                        if abs(x - cx) <= 80 and abs(y - cy) <= 80:
                            self.current_round += 1
                            self.modal_item = self.override_on_round.get(
                                self.current_round, self.override_item or k
                            )
                            self.state = "modal_min"
                            return True
                elif self.state in ("modal_min", "modal_max", "settling_modal"):
                    # Synthetic modal geometry: x0=290, y0=150, mw=700, mh=415 -> buy=(777, 524), cancel=(509, 524)
                    if abs(x - 777) <= 120 and abs(y - 524) <= 50:
                        self.buy_clicks += 1
                        if self.stuck_modal_insufficient or self.slow_modal_polls > 0 or self.vanish_without_reward:
                            self.state = "settling_modal"
                        else:
                            self.state = "reward"
                        return True
                    if abs(x - 509) <= 120 and abs(y - 524) <= 50:
                        self.cancel_clicks += 1
                        self.state = "grid"
                        return True
                elif self.state == "reward":
                    self.dismiss_clicks += 1
                    self.state = "grid"
                    return True
                return True

            def swipe(self, x1: int, y1: int, x2: int, y2: int, **_kwargs) -> bool:
                del x1, y1, x2, y2
                self.swipes += 1
                if self.state == "modal_min" and not self.slider_never_max:
                    self.state = "modal_max"
                return True

            def scroll(self, _x: int, _y: int, *, dy: int = 0, **_kwargs) -> bool:
                self.scroll_dys.append(dy)
                if dy < 0:
                    self.scrolled_down = True
                elif dy > 0:
                    self.scrolled_down = False
                return True

            def sleep(self, _secs: float) -> None:
                pass

            def log(self, text: str, *, detail: bool = False) -> None:
                del detail
                self.logs.append(text)

        return _FakeRuntime()

    def test_run_loop_happy_path_slow_settle_single_buy_and_scroll_reset(self) -> None:
        grid = _build_shop_grid(self.item_templates)
        reward = _build_reward_overlay(self.title_bgr, self.cont_bgr)
        modals = {
            (k, mx): _build_purchase_modal(self.item_templates[k], at_max=mx)
            for k in ITEM_ORDER
            for mx in (False, True)
        }

        # Slow settlement (4 poll captures) must still click Buy only ONCE per deal
        rt_slow = self._make_runtime(grid, reward, modals, slow_modal_polls=4)
        clock = {"t": 100.0}

        def _tick() -> float:
            clock["t"] += 0.25
            return clock["t"]

        with patch("obsyc.agent.action.shop_bulk_buy.task_time.monotonic", side_effect=_tick):
            res_ok = run_shop_bulk_buy(
                rt_slow,
                {"from_ui": True, "items": {"meat": True, "egg": True, "milk": True}, "loops": 2},
                vision=self.vision,
                reward_page=self.reward_page,
            )
        self.assertTrue(res_ok.succeeded)
        self.assertEqual(res_ok.total_deals, 6)
        self.assertEqual(rt_slow.buy_clicks, 6)
        self.assertEqual(rt_slow.swipes, 6)
        self.assertEqual(rt_slow.cancel_clicks, 0)
        self.assertEqual(rt_slow.dismiss_clicks, 6)

        # Tab auto-switch + scroll down for item 1 (`meat`), then auto scroll-to-top before item 2 (`egg`)
        rt_scroll = self._make_runtime(
            grid,
            reward,
            modals,
            tab_mode="switchable_garden_first",
            require_scroll_top_for_egg=True,
        )
        res_scroll = run_shop_bulk_buy(
            rt_scroll,
            {"from_ui": True, "items": {"meat": True, "egg": True, "milk": False}, "loops": 1},
            vision=self.vision,
            reward_page=self.reward_page,
        )
        self.assertTrue(res_scroll.succeeded, res_scroll.stop_reason)
        self.assertEqual(res_scroll.total_deals, 2)
        self.assertIn(-240, rt_scroll.scroll_dys)
        self.assertTrue(any(dy > 0 for dy in rt_scroll.scroll_dys))

    def test_slider_waits_for_delayed_max_and_never_drags_twice(self) -> None:
        grid = _build_shop_grid(self.item_templates)
        reward = _build_reward_overlay(self.title_bgr, self.cont_bgr)
        modals = {("meat", mx): _build_purchase_modal(self.item_templates["meat"], at_max=mx)
                  for mx in (False, True)}
        params = {"from_ui": True, "items": {"meat": True}, "loops": 1}
        for delayed_frames, corrections in ((2, 0), (4, 1), (8, 2)):
            with self.subTest(delayed_frames=delayed_frames):
                rt = self._make_runtime(grid, reward, modals)
                with (
                    patch.object(self.vision, "is_slider_at_max", side_effect=[False] * delayed_frames + [True]),
                    patch.object(rt, "click", wraps=rt.click) as clicks,
                ):
                    result = run_shop_bulk_buy(rt, params, vision=self.vision, reward_page=self.reward_page)
                self.assertTrue(result.succeeded, result.stop_reason)
                self.assertEqual(rt.swipes, 1)
                self.assertEqual(rt.buy_clicks, 1)
                modal = self.vision.detect_purchase_modal(modals[("meat", True)])
                assert modal is not None
                targets = [modal.slider_right_xy, modal.plus_btn_xy]
                self.assertEqual([c.args[:2] for c in clicks.call_args_list if c.args[:2] in targets],
                                 targets[:corrections])

    def test_run_aborts_fail_closed_on_wrong_tab_shift_vanish_insufficient_and_slider_stuck(self) -> None:
        grid = _build_shop_grid(self.item_templates)
        reward = _build_reward_overlay(self.title_bgr, self.cont_bgr)
        modals = {
            (k, mx): _build_purchase_modal(self.item_templates[k], at_max=mx)
            for k in ITEM_ORDER
            for mx in (False, True)
        }

        # 1. Wrong tab (`缤纷园艺` without `杂货小物`) must refuse even though cards look similar
        rt_tab = self._make_runtime(grid, reward, modals, tab_mode="other_tab_only")
        res_tab = run_shop_bulk_buy(
            rt_tab,
            {"from_ui": True, "items": {"meat": True, "egg": False, "milk": False}, "loops": 1},
            vision=self.vision,
            reward_page=self.reward_page,
        )
        self.assertFalse(res_tab.succeeded)
        self.assertEqual(res_tab.stop_reason, "wrong_shop_tab")
        self.assertEqual(rt_tab.buy_clicks, 0)

        # 2. Every-round modal verify: Round 1 succeeds, Round 2 shifts to wrong item -> cancel + abort
        rt_r2 = self._make_runtime(grid, reward, modals, override_on_round={2: "milk"})
        res_r2 = run_shop_bulk_buy(
            rt_r2,
            {"from_ui": True, "items": {"meat": False, "egg": True, "milk": False}, "loops": 3},
            vision=self.vision,
            reward_page=self.reward_page,
        )
        self.assertFalse(res_r2.succeeded)
        self.assertEqual(res_r2.stop_reason, "modal_verify_failed")
        self.assertEqual(res_r2.total_deals, 1)
        self.assertEqual(rt_r2.buy_clicks, 1)
        self.assertEqual(rt_r2.cancel_clicks, 1)

        # 3. Modal vanishes without `获得物品` -> 0 deals counted, 0 blind dismiss clicks, succeeded=False
        rt_vanish = self._make_runtime(grid, reward, modals, slow_modal_polls=1, vanish_without_reward=True)
        clock = {"t": 100.0}

        def _tick_fast() -> float:
            clock["t"] += 0.8
            return clock["t"]

        with patch("obsyc.agent.action.shop_bulk_buy.task_time.monotonic", side_effect=_tick_fast):
            res_vanish = run_shop_bulk_buy(
                rt_vanish,
                {"from_ui": True, "items": {"meat": True, "egg": False, "milk": False}, "loops": 2},
                vision=self.vision,
                reward_page=self.reward_page,
            )
        self.assertFalse(res_vanish.succeeded)
        self.assertEqual(res_vanish.stop_reason, "reward_not_confirmed")
        self.assertEqual(res_vanish.total_deals, 0)
        self.assertEqual(rt_vanish.dismiss_clicks, 0)

        # 4. Coin insufficient timeout returns succeeded=False (not True)
        rt_ins = self._make_runtime(grid, reward, modals, stuck_modal_insufficient=True)
        with patch("obsyc.agent.action.shop_bulk_buy.task_time.monotonic", side_effect=_tick_fast):
            res_ins = run_shop_bulk_buy(
                rt_ins,
                {"from_ui": True, "items": {"meat": True, "egg": False, "milk": False}, "loops": 1},
                vision=self.vision,
                reward_page=self.reward_page,
            )
        self.assertFalse(res_ins.succeeded)
        self.assertEqual(res_ins.stop_reason, "insufficient_or_rejected")
        self.assertEqual(rt_ins.cancel_clicks, 1)

        # 5. Slider fails to reach max after retry -> cancels with 0 Buy clicks and succeeded=False
        rt_slider = self._make_runtime(grid, reward, modals, slider_never_max=True)
        res_slider = run_shop_bulk_buy(
            rt_slider,
            {"from_ui": True, "items": {"meat": True, "egg": False, "milk": False}, "loops": 1},
            vision=self.vision,
            reward_page=self.reward_page,
        )
        self.assertFalse(res_slider.succeeded)
        self.assertEqual(res_slider.stop_reason, "slider_not_max")
        self.assertEqual(rt_slider.swipes, 1)
        self.assertEqual(rt_slider.buy_clicks, 0)
        self.assertEqual(rt_slider.cancel_clicks, 1)

    def test_inventory_recovery_never_resubmits_a_missing_reward(self) -> None:
        grid = _build_shop_grid(self.item_templates)
        reward = _build_reward_overlay(self.title_bgr, self.cont_bgr)
        modals = {
            ("meat", mx): _build_purchase_modal(self.item_templates["meat"], at_max=mx)
            for mx in (False, True)
        }
        for readings, expected in (
            ([110, 110], True),
            ([105, 110, 110], True),
            ([100, 100], False),
            ([110, 100], False),
            ([120], False),
        ):
            with self.subTest(readings=readings):
                rt = self._make_runtime(grid, reward, modals, vanish_without_reward=True)
                clock = iter(i * 0.25 for i in range(200))
                samples = iter(readings)
                original_ocr = rt.ocr

                def read_stock(*, roi, frame):
                    hits = original_ocr(roi=roi, frame=frame)
                    if rt.state == "modal_min" and roi[0] == 290:
                        value = 100 if not rt.buy_clicks else next(samples, 100)
                        return [OCRHit(str(value), (606, 212, 34, 22)) if hit.text == "10" else hit for hit in hits]
                    return hits

                with (
                    patch.object(shop_bulk_buy_mod.task_time, "monotonic", side_effect=clock),
                    patch.object(rt, "ocr", side_effect=read_stock),
                    patch.object(shop_bulk_buy_mod, "_stock_crop", side_effect=AssertionError("redundant OCR")),
                ):
                    result = run_shop_bulk_buy(
                        rt, {"items": ["meat"], "loops": 1},
                        vision=self.vision, reward_page=self.reward_page,
                    )
                self.assertEqual(result.succeeded, expected)
                self.assertEqual(result.total_deals, int(expected))
                self.assertEqual(rt.buy_clicks, 1)
                self.assertEqual(rt.dismiss_clicks, 0)

                self.assertEqual(rt.cancel_clicks, 1)
                self.assertEqual(rt.state, "grid")

    def test_dim_meat_skipped_but_egg_bought_without_reporting_completion(self):
        grid = _build_shop_grid(self.item_templates, sold_out_items={"meat"})
        reward = _build_reward_overlay(self.title_bgr, self.cont_bgr)
        modals = {("egg", mx): _build_purchase_modal(self.item_templates["egg"], at_max=mx)
                  for mx in (False, True)}
        rt = self._make_runtime(grid, reward, modals)
        result = run_shop_bulk_buy(rt, {"items": ["meat", "egg"], "loops": 1},
                                   vision=self.vision, reward_page=self.reward_page)
        self.assertFalse(result.succeeded)
        self.assertEqual(result.counts, {"meat": 0, "egg": 1})
        self.assertEqual(result.stop_reason, "card_dim")
        self.assertEqual(rt.buy_clicks, 1)

    def test_ocr_only_reward_survives_first_click_then_final_card_is_dim(self):
        dim = _build_shop_grid(self.item_templates, sold_out_items={"egg"})
        overlay = np.zeros_like(dim)
        rt = Mock(stopped=False)
        rt.capture.side_effect = [overlay, overlay, dim, dim]
        rt.find_text.side_effect = lambda patterns, **kw: (
            OCRHit("获得物品", (600, 145, 110, 30)) if kw["frame"] is overlay else
            OCRHit("杂货小物", (450, 50, 110, 32)) if patterns == shop_bulk_buy_mod.GROCERY_TAB_KEYWORDS else None)
        self.assertTrue(shop_bulk_buy_mod._wait_shop_return(
            rt, self.vision, SimpleNamespace(reward_ready=False), "egg", final=True))
        self.assertEqual(rt.click.call_count, 2)

    def test_delayed_reward_does_not_reopen_or_submit(self):
        rt = Mock(stopped=False)
        vision = Mock()
        vision.is_reward_overlay.return_value = True
        for before in (None, 79):
            self.assertTrue(shop_bulk_buy_mod._verify_missing_reward(rt, vision, None, "egg", before))
        rt.click.assert_not_called()

    def test_recheck_wrong_item_cancels_but_stop_never_clicks(self):
        grid = _build_shop_grid(self.item_templates)
        wrong = _build_purchase_modal(self.item_templates["milk"], at_max=False)
        rt = Mock(stopped=False)
        rt.capture.side_effect = [grid, grid, wrong, wrong]
        rt.find_text.return_value = None
        rt.ocr.return_value = _modal_ocr_hits("奶")
        self.assertFalse(shop_bulk_buy_mod._verify_missing_reward(
            rt, self.vision, self.reward_page, "egg", 79))
        self.assertEqual(rt.click.call_count, 2)
        modal = self.vision.detect_purchase_modal(wrong)
        assert modal is not None
        self.assertEqual(rt.click.call_args.args, modal.cancel_xy)
        rt.stopped = True
        rt.click.reset_mock()
        self.assertFalse(shop_bulk_buy_mod._cancel_if_safe(rt, self.vision, wrong))
        rt.click.assert_not_called()

    def test_stock_crop_uses_absolute_bag_coordinates(self):
        modal_frame = _build_purchase_modal(self.item_templates["egg"], at_max=False)
        modal = self.vision.detect_purchase_modal(modal_frame)
        assert modal is not None
        rt = Mock()
        rt.ocr.return_value = [OCRHit("89", (606, 212, 34, 22)), OCRHit("10", (775, 430, 28, 18))]
        self.assertEqual(shop_bulk_buy_mod._stock_crop(rt, modal_frame, modal), 89)
        self.assertIs(rt.ocr.call_args.kwargs["frame"], modal_frame)
        x, y, w, h = rt.ocr.call_args.kwargs["roi"]
        self.assertTrue(x <= 623 < x + w and y <= 223 < y + h)
        self.assertLess(y + h, 430)

    def test_card_recheck_cache_and_accumulated_scroll(self):
        grid = _build_shop_grid(self.item_templates)
        card = self.vision.find_item_card(grid, "egg")
        assert card is not None
        rt = Mock(stopped=False)
        rt.capture.return_value = grid
        vision = Mock()
        vision.find_item_card.side_effect = [None, card]
        self.assertEqual(shop_bulk_buy_mod._recheck_card(rt, vision, grid, "egg")[1], card)
        cache = shop_bulk_buy_mod._CardCache()
        with patch.object(shop_bulk_buy_mod.task_time, "monotonic", return_value=1):
            cache.remember(grid, card)
            self.assertEqual(cache.take(grid, "egg"), card)
            self.assertIsNone(cache.take(grid, "egg"))
            cache.remember(grid, card)
            self.assertIsNone(cache.take(np.zeros_like(grid), "egg"))
            cache.remember(grid, card)
            self.assertIsNone(cache.take(grid, "milk"))
            cache.remember(grid, card)
        with patch.object(shop_bulk_buy_mod.task_time, "monotonic", return_value=1.4):
            self.assertIsNone(cache.take(grid, "egg"))
        with patch.object(shop_bulk_buy_mod, "_recheck_card", side_effect=[
            (grid, None), (grid, None), (grid, card),
        ]):
            self.assertEqual(shop_bulk_buy_mod._locate_card(rt, vision, grid, "egg", cache, 2), (card, 0))
        self.assertEqual([c.kwargs["dy"] for c in rt.scroll.call_args_list], [-240, 720])

    def test_open_retries_only_visible_same_card_and_cancels_two_button_dialog(self):
        grid = _build_shop_grid(self.item_templates)
        card = self.vision.find_item_card(grid, "egg")
        assert card is not None
        order = shop_bulk_buy_mod._Round("egg", 1, 1)
        rt = Mock(stopped=False)
        rt.find_text.return_value = None
        network = Mock(return_value=(True, grid, ""))
        vision = Mock()
        vision.detect_purchase_modal.return_value = None
        vision.is_reward_overlay.return_value = False
        vision.find_item_card.return_value = card
        for cancel, expected in [(None, 2), ((400, 500), 2), ((-1, -1), 1)]:
            rt.click.reset_mock()
            vision.detect_unexpected_dialog_cancel.return_value = cancel
            with patch.object(shop_bulk_buy_mod.task_time, "monotonic", side_effect=[0, .5, 1.3, 2, 3]):
                with self.assertRaisesRegex(shop_bulk_buy_mod._ShopStop,
                                            "forbidden_modal" if cancel else "modal_open_timeout"):
                    shop_bulk_buy_mod._open_item(rt, vision, network, order, card)
            self.assertEqual(rt.click.call_count, expected)
            if expected == 2:
                self.assertEqual(rt.click.call_args.args, cancel or card.center_xy)

    def test_stock_reading_rejects_price_low_confidence_and_ambiguity(self) -> None:
        modal = SimpleNamespace(bbox=(300, 200, 600, 350))
        read = shop_bulk_buy_mod._stock_from_hits
        stock = OCRHit("2000", (600, 255, 40, 20))
        price = OCRHit("10", (820, 430, 30, 20))
        self.assertEqual(read([stock, price], modal), 2000)
        self.assertIsNone(read([price], modal))
        self.assertIsNone(read([stock, stock], modal))
        self.assertIsNone(read([OCRHit("2000", stock.box, score=0.5)], modal))

    def test_single_reward_page_reuse_and_action_foreground_wiring(self) -> None:
        grid = _build_shop_grid(self.item_templates)
        reward = _build_reward_overlay(self.title_bgr, self.cont_bgr)
        modals = {
            (k, mx): _build_purchase_modal(self.item_templates[k], at_max=mx)
            for k in ITEM_ORDER
            for mx in (False, True)
        }
        fresh_vision = ShopBulkBuyVision()
        rt = self._make_runtime(grid, reward, modals)
        with patch("obsyc.agent.action.shop_bulk_buy.RewardPage", wraps=RewardPage) as cv_cls:
            res = run_shop_bulk_buy(
                rt,
                {"from_ui": True, "items": {"meat": True, "egg": True, "milk": False}, "loops": 2},
                vision=fresh_vision,
            )
        self.assertTrue(res.succeeded)
        self.assertEqual(cv_cls.call_count, 1)

        # ShopBulkBuyAction must use Runtime(..., allow_background=False) and pass RewardPage + NetworkReconnectGuard
        rt_spy = self._make_runtime(grid, reward, modals)
        argv = SimpleNamespace(
            custom_action_param='{"from_ui": true, "items": {"meat": true}, "loops": 1}',
            node_name="Obsyc_ShopBulkBuy",
        )
        action = ShopBulkBuyAction()
        with (
            patch("obsyc.agent.action.shop_bulk_buy.Runtime", return_value=rt_spy) as rt_cls,
            patch("obsyc.agent.action.shop_bulk_buy.NetworkReconnectGuard.from_context", return_value=None) as ng_cls,
            patch("obsyc.agent.action.shop_bulk_buy.record_task_metrics") as metrics_mock,
            patch("obsyc.agent.action.shop_bulk_buy.RewardPage", return_value=self.reward_page),
        ):
            ok = ShopBulkBuyAction.run.__wrapped__(action, SimpleNamespace(), argv)
        self.assertTrue(ok)
        rt_cls.assert_called_once()
        self.assertEqual(rt_cls.call_args.kwargs.get("allow_background"), False)
        ng_cls.assert_called_once()
        metrics_mock.assert_called_once()
        self.assertEqual(metrics_mock.call_args.kwargs.get("stop_reason"), "")

        # NetworkReconnectGuard recovery that lands back in 3D world (shop closed) aborts safely
        # and validates the tab using a fresh capture (NOT the stale frame carried in NetworkRecovered).
        rt_net = self._make_runtime(grid, reward, modals, tab_mode="no_shop")
        initial_frame = grid.copy()
        fresh_frame = np.full_like(grid, 90)
        stale_frame = np.zeros((16, 16, 3), dtype=np.uint8)
        cap_seq = [initial_frame, fresh_frame]
        rt_net.capture = lambda: cap_seq.pop(0) if cap_seq else fresh_frame
        seen_tab_frames: list[object] = []
        orig_ensure_tab = shop_bulk_buy_mod._ensure_grocery_tab_active

        def _spy_ensure_tab(rt, vis, fr, *, allow_switch=True):
            seen_tab_frames.append(fr)
            return orig_ensure_tab(rt, vis, fr, allow_switch=allow_switch)

        fake_guard_rec = SimpleNamespace(
            check_and_recover=lambda *_a, **_kw: NetworkRecovered(frame=stale_frame, retries_in_window=1)
        )
        with patch.object(shop_bulk_buy_mod, "_ensure_grocery_tab_active", side_effect=_spy_ensure_tab):
            res_net = run_shop_bulk_buy(
                rt_net,
                {"from_ui": True, "items": {"meat": True, "egg": False, "milk": False}, "loops": 1},
                vision=self.vision,
                reward_page=self.reward_page,
                network_guard=fake_guard_rec,
            )
        self.assertFalse(res_net.succeeded)
        self.assertEqual(res_net.stop_reason, "network_reconnected_shop_closed")
        self.assertEqual(len(seen_tab_frames), 1)
        self.assertIs(seen_tab_frames[0], fresh_frame)

        # Manual stop (runtime.stopped=True) must preempt NetworkRecovered without extra capture or tab check.
        rt_stopped = self._make_runtime(grid, reward, modals, tab_mode="no_shop")
        stop_captures = {"n": 0}
        orig_stop_capture = rt_stopped.capture

        def _count_capture():
            stop_captures["n"] += 1
            return orig_stop_capture()

        rt_stopped.capture = _count_capture

        def _recover_then_stop(*_a, **_kw):
            rt_stopped.stopped = True
            return NetworkRecovered(frame=stale_frame, retries_in_window=1)

        with patch.object(shop_bulk_buy_mod, "_ensure_grocery_tab_active") as ensure_tab_mock:
            res_stopped = run_shop_bulk_buy(
                rt_stopped,
                {"from_ui": True, "items": {"meat": True, "egg": False, "milk": False}, "loops": 1},
                vision=self.vision,
                reward_page=self.reward_page,
                network_guard=SimpleNamespace(check_and_recover=_recover_then_stop),
            )
        self.assertFalse(res_stopped.succeeded)
        self.assertEqual(res_stopped.stop_reason, "manual_stop")
        ensure_tab_mock.assert_not_called()
        self.assertEqual(stop_captures["n"], 1)

    def test_ultrawide_21x9_cards_modal_preview_slider_tabs_and_reward(self) -> None:
        # Cover both 5120x2160 / 2560x1080 (1707x720) and 3440x1440 (1720x720) 21:9 captures.
        for raw_w in (1707, 1720):
            with self.subTest(raw_w=raw_w):
                right_edge = raw_w - 59
                cols = (right_edge - 628, right_edge - 467, right_edge - 306, right_edge - 146)
                rows = (268, 453)
                tab_nat = (cols[1] + 15, 52, 110, 32)
                raw_grid = _build_shop_grid(
                    self.item_templates,
                    underline_tab_box=tab_nat,
                    canvas_size=(raw_w, 720),
                    cols=cols,
                    rows=rows,
                    card_w=146,
                    card_h=44,
                )
                vp, valid = parse_game_frame(raw_grid, DisplayProfile.ULTRAWIDE)
                norm_grid = vp.normalize(valid)
                vis = ShopBulkBuyVision(
                    horizontal_scale_fn=lambda vp=vp: vp.horizontal_scale,
                    vertical_scale_fn=lambda vp=vp: vp.vertical_scale,
                )
                cv_21x9 = RewardPage(
                    horizontal_scale_fn=lambda vp=vp: vp.horizontal_scale,
                    vertical_scale_fn=lambda vp=vp: vp.vertical_scale,
                )

                # All 3 cards detected on squashed 1280x720 frame and map back to exact raw 21:9 centers.
                expected_nat_centers = {
                    "meat": (cols[2] + 73, rows[0] - 69),
                    "egg": (cols[3] + 73, rows[0] - 69),
                    "milk": (cols[0] + 73, rows[1] - 69),
                }
                for key, (exp_x, exp_y) in expected_nat_centers.items():
                    hit = vis.find_item_card(norm_grid, key)
                    self.assertIsNotNone(hit, f"Expected 21:9 card hit for {key} at raw_w={raw_w}")
                    assert hit is not None
                    self.assertFalse(hit.sold_out)
                    self.assertGreaterEqual(hit.score, 0.88)
                    raw_cx, raw_cy = vp.to_capture(*hit.center_xy)
                    self.assertLessEqual(abs(raw_cx - exp_x), 4)
                    self.assertLessEqual(abs(raw_cy - exp_y), 6)

                # Tab underline detection works on normalized 21:9 frame with squeezed tab box.
                tx, ty, tw, th = tab_nat
                norm_tab = (
                    int(round(tx * 1280 / raw_w)),
                    ty,
                    int(round(tw * 1280 / raw_w)),
                    th,
                )
                self.assertTrue(vis.is_tab_underlined(norm_grid, norm_tab))
                other_tab = (int(round((cols[2] + 15) * 1280 / raw_w)), ty, norm_tab[2], th)
                self.assertFalse(vis.is_tab_underlined(norm_grid, other_tab))

                # Centered 594x352 purchase modal (real 21:9 geometry) detected for meat, egg, and milk.
                mw, mh = 594, 352
                mx0, my0 = (raw_w - mw) // 2, (720 - mh) // 2
                for key in ITEM_ORDER:
                    raw_min = _build_purchase_modal(
                        self.item_templates[key], at_max=False, canvas_size=(raw_w, 720), panel_size=(mw, mh),
                    )
                    raw_max = _build_purchase_modal(
                        self.item_templates[key], at_max=True, canvas_size=(raw_w, 720), panel_size=(mw, mh),
                    )
                    norm_min = vp.normalize(raw_min)
                    norm_max = vp.normalize(raw_max)

                    modal_min = vis.detect_purchase_modal(norm_min)
                    modal_max = vis.detect_purchase_modal(norm_max)
                    self.assertIsNotNone(modal_min, f"Expected 21:9 modal for {key}")
                    self.assertIsNotNone(modal_max)
                    assert modal_min is not None and modal_max is not None

                    self.assertFalse(vis.is_slider_at_max(norm_min, modal_min))
                    self.assertTrue(vis.is_slider_at_max(norm_max, modal_max))
                    for candidate in ITEM_ORDER:
                        self.assertEqual(
                            vis.match_modal_preview(norm_min, modal_min, candidate),
                            candidate == key,
                            f"Preview check failed for modal={key} candidate={candidate}",
                        )

                    # Round-trip button & slider coordinates hit exact natural 21:9 controls.
                    for actual_norm, exp_nat in (
                        (modal_min.cancel_xy, (mx0 + int(round(0.313 * mw)), my0 + int(round(0.902 * mh)))),
                        (modal_min.buy_xy, (mx0 + int(round(0.696 * mw)), my0 + int(round(0.902 * mh)))),
                        (modal_min.slider_left_xy, (mx0 + int(round(0.558 * mw)), my0 + int(round(0.552 * mh)))),
                        (modal_min.slider_right_xy, (mx0 + int(round(0.832 * mw)), my0 + int(round(0.552 * mh)))),
                        (modal_min.plus_btn_xy, (mx0 + int(round(0.880 * mw)), my0 + int(round(0.552 * mh)))),
                    ):
                        rx, ry = vp.to_capture(*actual_norm)
                        self.assertLessEqual(abs(rx - exp_nat[0]), 3)
                        self.assertLessEqual(abs(ry - exp_nat[1]), 3)

                # Unexpected dialogs on 21:9: single-button returns (-1, -1), 2-button gem returns Cancel XY.
                raw_single = _build_purchase_modal(
                    self.item_templates["meat"], at_max=False, single_button=True,
                    canvas_size=(raw_w, 720), panel_size=(mw, mh),
                )
                self.assertIsNone(vis.detect_purchase_modal(vp.normalize(raw_single)))
                self.assertEqual(vis.detect_unexpected_dialog_cancel(vp.normalize(raw_single)), (-1, -1))
                raw_gem = _build_purchase_modal(
                    self.item_templates["meat"], at_max=False, currency="gem",
                    canvas_size=(raw_w, 720), panel_size=(mw, mh),
                )
                self.assertIsNone(vis.detect_purchase_modal(vp.normalize(raw_gem)))
                cancel_xy = vis.detect_unexpected_dialog_cancel(vp.normalize(raw_gem))
                self.assertIsNotNone(cancel_xy)
                assert cancel_xy is not None
                self.assertGreater(cancel_xy[0], 0)

                # 21:9 reward overlay detected both via RewardPage and structural fallback.
                raw_reward = _build_reward_overlay(self.title_bgr, self.cont_bgr, canvas_size=(raw_w, 720))
                norm_reward = vp.normalize(raw_reward)
                self.assertTrue(vis.is_reward_overlay(norm_reward, reward_page=cv_21x9))
                self.assertTrue(
                    vis.is_reward_overlay(norm_reward, reward_page=SimpleNamespace(reward_ready=False))
                )
                self.assertFalse(vis.is_reward_overlay(norm_grid, reward_page=cv_21x9))

                # Raw 1707/1720x720 and upscaled 2560x1080 captures work directly without double-desquashing.
                raw_modal = _build_purchase_modal(
                    self.item_templates["egg"], at_max=False, canvas_size=(raw_w, 720), panel_size=(mw, mh),
                )
                self.assertIsNotNone(self.vision.detect_purchase_modal(raw_modal))
                self.assertIsNotNone(vis.detect_purchase_modal(raw_modal))
                self.assertIsNotNone(vis.find_item_card(raw_grid, "meat"))
                if raw_w == 1707:
                    hi_modal = cv2.resize(raw_modal, (2560, 1080), interpolation=cv2.INTER_LINEAR)
                    m_hi = self.vision.detect_purchase_modal(hi_modal)
                    self.assertIsNotNone(m_hi)
                    assert m_hi is not None
                    self.assertTrue(self.vision.match_modal_preview(hi_modal, m_hi, "egg"))

    def test_fullscreen_16x10_cards_modal_preview_slider_and_tabs(self) -> None:
        raw_grid = _build_shop_grid(
            self.item_templates,
            underline_tab_box=(450, 50, 110, 32),
            canvas_size=(1280, 800),
            cols=(220, 386, 552, 718),
            rows=(310, 510),
        )
        vp, valid = parse_game_frame(raw_grid, DisplayProfile.FULLSCREEN)
        self.assertAlmostEqual(vp.vertical_scale, 0.9, places=2)
        self.assertEqual(vp.horizontal_scale, 1.0)
        norm_grid = vp.normalize(valid)
        vis = ShopBulkBuyVision(
            horizontal_scale_fn=lambda: vp.horizontal_scale,
            vertical_scale_fn=lambda: vp.vertical_scale,
        )

        for key in ITEM_ORDER:
            hit = vis.find_item_card(norm_grid, key)
            self.assertIsNotNone(hit, f"Expected 16:10 card hit for {key}")
            assert hit is not None
            self.assertFalse(hit.sold_out)
            self.assertGreaterEqual(hit.score, 0.88)

        self.assertTrue(vis.is_tab_underlined(norm_grid, (450, 45, 110, 29)))
        self.assertFalse(vis.is_tab_underlined(norm_grid, (700, 45, 110, 29)))

        for key in ITEM_ORDER:
            raw_min = _build_purchase_modal(
                self.item_templates[key], at_max=False, canvas_size=(1280, 800), panel_size=(594, 352),
            )
            raw_max = _build_purchase_modal(
                self.item_templates[key], at_max=True, canvas_size=(1280, 800), panel_size=(594, 352),
            )
            norm_min = vp.normalize(raw_min)
            norm_max = vp.normalize(raw_max)
            modal_min = vis.detect_purchase_modal(norm_min)
            modal_max = vis.detect_purchase_modal(norm_max)
            self.assertIsNotNone(modal_min)
            self.assertIsNotNone(modal_max)
            assert modal_min is not None and modal_max is not None
            self.assertFalse(vis.is_slider_at_max(norm_min, modal_min))
            self.assertTrue(vis.is_slider_at_max(norm_max, modal_max))
            self.assertTrue(vis.match_modal_preview(norm_min, modal_min, key))
            for other in ITEM_ORDER:
                if other != key:
                    self.assertFalse(vis.match_modal_preview(norm_min, modal_min, other))

    def test_ultrawide_21x9_end_to_end_scroll_ocr_anchors_and_action_wiring(self) -> None:
        raw_w = 1707
        cols = (1020, 1181, 1342, 1502)
        rows = (268, 453)
        tab_nat = (1196, 72, 110, 32)
        raw_grid_top = _build_shop_grid(
            self.item_templates,
            underline_tab_box=tab_nat,
            canvas_size=(raw_w, 720),
            cols=cols,
            rows=rows,
            card_w=146,
            card_h=44,
        )
        vp, valid = parse_game_frame(raw_grid_top, DisplayProfile.ULTRAWIDE)
        norm_grid_top = vp.normalize(valid)
        # Hide meat on top view so meat requires scrolling down; egg is on top view so egg requires scrolling back up.
        raw_grid_scrolled = raw_grid_top.copy()
        raw_grid_top[110:320, cols[2] - 8 : cols[2] + 154] = (110, 128, 145)
        raw_grid_scrolled[110:320, :] = (110, 128, 145)
        raw_grid_scrolled[310:510, cols[2] - 4 : cols[2] + 150] = _build_shop_grid(
            self.item_templates,
            underline_tab_box=tab_nat,
            canvas_size=(raw_w, 720),
            cols=cols,
            rows=rows,
            card_w=146,
            card_h=44,
        )[120:320, cols[2] - 4 : cols[2] + 150]
        norm_grid_top = vp.normalize(raw_grid_top)
        norm_grid_scrolled = vp.normalize(raw_grid_scrolled)

        mw, mh = 594, 352
        norm_modals = {
            (k, mx): vp.normalize(
                _build_purchase_modal(
                    self.item_templates[k], at_max=mx, canvas_size=(raw_w, 720), panel_size=(mw, mh),
                )
            )
            for k in ("meat", "egg")
            for mx in (False, True)
        }
        norm_reward = vp.normalize(_build_reward_overlay(self.title_bgr, self.cont_bgr, canvas_size=(raw_w, 720)))

        vis_21x9 = ShopBulkBuyVision(
            horizontal_scale_fn=lambda: vp.horizontal_scale,
            vertical_scale_fn=lambda: vp.vertical_scale,
        )
        cv_21x9 = RewardPage(
            horizontal_scale_fn=lambda: vp.horizontal_scale,
            vertical_scale_fn=lambda: vp.vertical_scale,
        )
        sample_modal = vis_21x9.detect_purchase_modal(norm_modals[("egg", False)])
        assert sample_modal is not None

        def _norm_modal_hits(item_label: str) -> list[OCRHit]:
            bx, by, bw, bh = sample_modal.bbox
            return [
                OCRHit("购买物品", (bx + int(0.38 * bw), by - 32, int(0.24 * bw), 24)),
                OCRHit(item_label, (bx + int(0.40 * bw), by + int(0.06 * bh), int(0.14 * bw), 24)),
                OCRHit("0", (bx + int(0.44 * bw), by + int(0.16 * bh), int(0.06 * bw), 20)),
                OCRHit("取消", (sample_modal.cancel_xy[0] - 25, sample_modal.cancel_xy[1] - 12, 50, 24)),
                OCRHit("购买", (sample_modal.buy_xy[0] - 25, sample_modal.buy_xy[1] - 12, 50, 24)),
            ]

        class _UltrawideRuntime:
            def __init__(self) -> None:
                self.stopped = False
                self.frame_viewport = vp
                self.capture_horizontal_scale = vp.horizontal_scale
                self.capture_vertical_scale = vp.vertical_scale
                self.state = "grid"
                self.modal_item = "meat"
                self.scrolled_down = False
                self.scroll_calls: list[tuple[int, int, int]] = []
                self.swipe_calls: list[tuple[int, int, int, int]] = []
                self.ocr_anchors: list[str] = []
                self.buy_clicks = 0
                self.logs: list[str] = []

            def capture(self) -> np.ndarray:
                if self.state == "grid":
                    return norm_grid_scrolled if self.scrolled_down else norm_grid_top
                if self.state == "modal_min":
                    return norm_modals[(self.modal_item, False)]
                if self.state == "modal_max":
                    return norm_modals[(self.modal_item, True)]
                return norm_reward

            def ocr(self, *, roi=(0, 0, 1280, 720), frame=None, anchor: str = "auto") -> list[OCRHit]:
                del frame
                self.ocr_anchors.append(anchor)
                rx, ry, rw, rh = roi
                if self.state in ("modal_min", "modal_max"):
                    hits = _norm_modal_hits(ITEM_CN_NAME[self.modal_item])
                elif self.state == "reward":
                    hits = [OCRHit("获得物品", (600, 145, 80, 26))]
                else:
                    tx, ty, tw, th = tab_nat
                    hits = [OCRHit("杂货小物", (int(round(tx * 1280 / raw_w)), ty, int(round(tw * 1280 / raw_w)), th))]
                return [h for h in hits if rx <= h.center[0] <= rx + rw and ry <= h.center[1] <= ry + rh]

            def find_text(self, patterns, *, roi=(0, 0, 1280, 720), frame=None, exact=False, ignore_case=False, anchor: str = "auto"):
                pats = [patterns] if isinstance(patterns, str) else list(patterns)
                for h in self.ocr(roi=roi, frame=frame, anchor=anchor):
                    t_cmp = h.text.casefold() if ignore_case else h.text
                    for p in pats:
                        p_cmp = p.casefold() if ignore_case else p
                        if (t_cmp == p_cmp) if exact else (p_cmp in t_cmp):
                            return h
                return None

            def click(self, x: int, y: int, *, post_delay: float = 0.0) -> bool:
                del post_delay
                rx, ry = vp.to_capture(x, y)
                if self.state == "grid":
                    if self.scrolled_down and abs(rx - (cols[2] + 73)) <= 65 and abs(ry - (rows[1] - 69)) <= 65:
                        self.modal_item = "meat"
                        self.state = "modal_min"
                    elif (not self.scrolled_down) and abs(rx - (cols[3] + 73)) <= 65 and abs(ry - (rows[0] - 69)) <= 65:
                        self.modal_item = "egg"
                        self.state = "modal_min"
                    return True
                if self.state in ("modal_min", "modal_max"):
                    if abs(x - sample_modal.buy_xy[0]) <= 60 and abs(y - sample_modal.buy_xy[1]) <= 30:
                        self.buy_clicks += 1
                        self.state = "reward"
                    elif abs(x - sample_modal.cancel_xy[0]) <= 60 and abs(y - sample_modal.cancel_xy[1]) <= 30:
                        self.state = "grid"
                    return True
                if self.state == "reward":
                    self.state = "grid"
                return True

            def swipe(self, x1: int, y1: int, x2: int, y2: int, **_kw) -> bool:
                self.swipe_calls.append((x1, y1, x2, y2))
                if self.state == "modal_min":
                    self.state = "modal_max"
                return True

            def scroll(self, x: int, y: int, *, dy: int = 0, **_kw) -> bool:
                self.scroll_calls.append((x, y, dy))
                if dy < 0:
                    self.scrolled_down = True
                elif dy > 0:
                    self.scrolled_down = False
                return True

            def sleep(self, _s: float) -> None:
                pass

            def log(self, text: str, *, detail: bool = False) -> None:
                del detail
                self.logs.append(text)

        rt = _UltrawideRuntime()
        res = run_shop_bulk_buy(
            rt,
            {"from_ui": True, "items": {"meat": True, "egg": True, "milk": False}, "loops": 1},
            reward_page=cv_21x9,
        )
        self.assertTrue(res.succeeded, f"Expected 21:9 run success, got {res.stop_reason}; logs={rt.logs}")
        self.assertEqual(res.counts, {"meat": 1, "egg": 1})
        self.assertEqual(rt.buy_clicks, 2)
        self.assertEqual(len(rt.swipe_calls), 2)
        for sx1, sy1, sx2, sy2 in rt.swipe_calls:
            self.assertEqual((sx1, sy1), sample_modal.slider_left_xy)
            self.assertEqual((sx2, sy2), sample_modal.slider_right_xy)
        self.assertGreaterEqual(len(rt.scroll_calls), 2)
        expected_scroll_x = hud_x(shop_bulk_buy_mod.SHOP_GRID_SCROLL_REF_XY[0], vp.horizontal_scale)
        for sx, sy, _ in rt.scroll_calls:
            self.assertEqual((sx, sy), (expected_scroll_x, 380))
            raw_sx, _ = vp.to_capture(sx, sy)
            self.assertTrue(cols[0] <= raw_sx <= cols[-1] + 146, f"Scroll x={raw_sx} missed 21:9 shop grid")
        # Modal OCR must explicitly use anchor="world" so Runtime.ocr never re-anchors normalized boxes.
        self.assertIn("world", rt.ocr_anchors)

        # _stock_crop must also pass anchor="world"
        stock_anchors: list[str] = []
        rt_stock = Mock()
        rt_stock.ocr.side_effect = lambda *, roi, frame, anchor="auto": (
            stock_anchors.append(anchor) or [OCRHit("42", (sample_modal.bbox[0] + int(0.47 * sample_modal.bbox[2]), sample_modal.bbox[1] + int(0.18 * sample_modal.bbox[3]), 20, 18))]
        )
        self.assertEqual(shop_bulk_buy_mod._stock_crop(rt_stock, norm_modals[("egg", False)], sample_modal), 42)
        self.assertEqual(stock_anchors, ["world"])

        # ShopBulkBuyAction must wire both horizontal_scale_fn and vertical_scale_fn into vision & reward_page.
        rt_action = _UltrawideRuntime()
        argv = SimpleNamespace(
            custom_action_param='{"from_ui": true, "items": {"egg": true}, "loops": 1}',
            node_name="Obsyc_ShopBulkBuy",
        )
        with (
            patch("obsyc.agent.action.shop_bulk_buy.Runtime", return_value=rt_action),
            patch("obsyc.agent.action.shop_bulk_buy.NetworkReconnectGuard.from_context", return_value=None),
            patch("obsyc.agent.action.shop_bulk_buy.record_task_metrics"),
            patch("obsyc.agent.action.shop_bulk_buy.ShopBulkBuyVision", wraps=ShopBulkBuyVision) as vis_cls,
            patch("obsyc.agent.action.shop_bulk_buy.RewardPage", wraps=RewardPage) as cv_cls,
        ):
            ok = ShopBulkBuyAction.run.__wrapped__(ShopBulkBuyAction(), SimpleNamespace(), argv)
        self.assertTrue(ok)
        self.assertAlmostEqual(vis_cls.call_args.kwargs["horizontal_scale_fn"](), vp.horizontal_scale, places=4)
        self.assertAlmostEqual(vis_cls.call_args.kwargs["vertical_scale_fn"](), vp.vertical_scale, places=4)
        self.assertAlmostEqual(cv_cls.call_args.kwargs["horizontal_scale_fn"](), vp.horizontal_scale, places=4)
        self.assertAlmostEqual(cv_cls.call_args.kwargs["vertical_scale_fn"](), vp.vertical_scale, places=4)

    def test_failure_diagnostics_and_zero_false_positives_across_aspects(self) -> None:
        for hs, vs in ((1.0, 1.0), (1.0, 0.9), (1280.0 / 1707.0, 1.0)):
            vis = ShopBulkBuyVision(
                horizontal_scale_fn=lambda hs=hs: hs,
                vertical_scale_fn=lambda vs=vs: vs,
            )
            empty = np.full((720, 1280, 3), 90, dtype=np.uint8)
            for key in ITEM_ORDER:
                self.assertIsNone(vis.find_item_card(empty, key))
            self.assertIsNone(vis.detect_purchase_modal(empty))
            self.assertIsNone(vis.detect_unexpected_dialog_cancel(empty))
            self.assertFalse(vis.is_reward_overlay(empty, reward_page=SimpleNamespace(reward_ready=False)))

            card_diag = vis.diagnose_item_card(empty, "meat")
            self.assertIn("footers=0", card_diag)
            self.assertIn("grid=", card_diag)
            self.assertNotIn("matched=", card_diag)
            modal_diag = vis.diagnose_purchase_modal(empty)
            self.assertIn("gate=no_cream_candidate", modal_diag)

        # Unified card detection/diagnosis core reports matched center & score when a card is present.
        grid_16x9 = _build_shop_grid(self.item_templates)
        meat_match = self.vision.find_item_card(grid_16x9, "meat")
        assert meat_match is not None
        matched_diag = self.vision.diagnose_item_card(grid_16x9, "meat")
        self.assertIn(f"matched={meat_match.center_xy}", matched_diag)

        # Gate-specific modal diagnostics identify exact rejecting gate.
        self.assertIn(
            "gate=two_buttons",
            self.vision.diagnose_purchase_modal(_build_purchase_modal(self.item_templates["meat"], at_max=False, single_button=True)),
        )
        self.assertIn(
            "gate=header_wings",
            self.vision.diagnose_purchase_modal(_build_purchase_modal(self.item_templates["meat"], at_max=False, show_header=False)),
        )
        self.assertIn(
            "gate=teal_plate",
            self.vision.diagnose_purchase_modal(_build_purchase_modal(self.item_templates["meat"], at_max=False, show_preview=False)),
        )
        self.assertIn(
            "gate=gold_coin",
            self.vision.diagnose_purchase_modal(_build_purchase_modal(self.item_templates["meat"], at_max=False, currency="gem")),
        )

        # Detail diagnostics are logged on card_missing and modal_open_timeout.
        empty = np.full((720, 1280, 3), 90, dtype=np.uint8)
        rt = Mock(stopped=False)
        rt.capture.return_value = empty
        with self.assertRaisesRegex(shop_bulk_buy_mod._ShopStop, "card_missing"):
            shop_bulk_buy_mod._locate_card(rt, self.vision, empty, "meat", shop_bulk_buy_mod._CardCache(), 0)
        detail_logs = [c.args[0] for c in rt.log.call_args_list if c.kwargs.get("detail")]
        self.assertTrue(any("卡片识别失败诊断" in msg and "footers=" in msg for msg in detail_logs))

        rt2 = Mock(stopped=False)
        rt2.find_text.return_value = None
        network = Mock(return_value=(True, empty, ""))
        card = shop_bulk_buy_mod.CardMatch("egg", (793, 221), 0.95, False)
        with patch.object(shop_bulk_buy_mod.task_time, "monotonic", side_effect=[0.0, 0.5, 0.6, 3.0]):
            with self.assertRaisesRegex(shop_bulk_buy_mod._ShopStop, "modal_open_timeout"):
                shop_bulk_buy_mod._open_item(rt2, self.vision, network, shop_bulk_buy_mod._Round("egg", 1, 1), card)
        detail_logs2 = [c.args[0] for c in rt2.log.call_args_list if c.kwargs.get("detail")]
        self.assertTrue(any("购买弹窗识别超时诊断" in msg and "gate=no_cream_candidate" in msg for msg in detail_logs2))

    def test_empty_3d_frames_never_raise_cv2_error(self) -> None:
        empty_3d = np.zeros((0, 0, 3), dtype=np.uint8)
        for hs, vs in ((1.0, 1.0), (1.0, 0.9), (1280.0 / 1707.0, 1.0)):
            with self.subTest(hs=hs, vs=vs):
                vis = ShopBulkBuyVision(
                    horizontal_scale_fn=lambda hs=hs: hs,
                    vertical_scale_fn=lambda vs=vs: vs,
                )
                self.assertIsNone(vis.find_item_card(empty_3d, "meat"))
                self.assertEqual(vis.diagnose_item_card(empty_3d, "meat"), "invalid_frame_or_templates")
                self.assertIsNone(vis.detect_purchase_modal(empty_3d))
                self.assertEqual(vis.diagnose_purchase_modal(empty_3d), "invalid_frame")
                self.assertIsNone(vis.detect_unexpected_dialog_cancel(empty_3d))
                self.assertFalse(vis.is_tab_underlined(empty_3d, (450, 50, 110, 32)))
                self.assertFalse(vis.is_reward_overlay(empty_3d, reward_page=self.reward_page))

    def test_high_res_raw_21x9_and_16x10_matchwidth_with_wired_scales_and_panel_anchors(self) -> None:
        # 1. Raw 21:9 high-res captures (2560x1080, 3440x1440, 5120x2160) with 21:9-wired vision (hs < 1)
        #    must scale down cleanly to 720p natural geometry and map coordinates back to raw pixels.
        for raw_w, raw_h, nat_w in ((2560, 1080, 1707), (3440, 1440, 1720), (5120, 2160, 1707)):
            with self.subTest(raw=(raw_w, raw_h)):
                right_edge = nat_w - 59
                cols = (right_edge - 628, right_edge - 467, right_edge - 306, right_edge - 146)
                rows = (268, 453)
                nat_grid = _build_shop_grid(
                    self.item_templates,
                    underline_tab_box=(cols[1] + 15, 52, 110, 32),
                    canvas_size=(nat_w, 720),
                    cols=cols,
                    rows=rows,
                    card_w=146,
                    card_h=44,
                )
                nat_modal = _build_purchase_modal(
                    self.item_templates["egg"], at_max=False, canvas_size=(nat_w, 720), panel_size=(594, 352),
                )
                nat_reward = _build_reward_overlay(self.title_bgr, self.cont_bgr, canvas_size=(nat_w, 720))
                raw_grid = cv2.resize(nat_grid, (raw_w, raw_h), interpolation=cv2.INTER_LINEAR)
                raw_modal = cv2.resize(nat_modal, (raw_w, raw_h), interpolation=cv2.INTER_LINEAR)
                raw_reward = cv2.resize(nat_reward, (raw_w, raw_h), interpolation=cv2.INTER_LINEAR)

                hs = (1280.0 / 720.0) / (raw_w / float(raw_h))
                vis_wired = ShopBulkBuyVision(
                    horizontal_scale_fn=lambda hs=hs: hs,
                    vertical_scale_fn=lambda: 1.0,
                )
                cv_wired = RewardPage(
                    horizontal_scale_fn=lambda hs=hs: hs,
                    vertical_scale_fn=lambda: 1.0,
                )
                sx_raw = raw_w / float(nat_w)
                sy_raw = raw_h / 720.0

                for key, (exp_nx, exp_ny) in (
                    ("meat", (cols[2] + 73, rows[0] - 69)),
                    ("egg", (cols[3] + 73, rows[0] - 69)),
                ):
                    card = vis_wired.find_item_card(raw_grid, key)
                    self.assertIsNotNone(card, f"Expected raw {raw_w}x{raw_h} card hit for {key}")
                    assert card is not None
                    self.assertLessEqual(abs(card.center_xy[0] - int(round(exp_nx * sx_raw))), int(round(6 * sx_raw)))
                    self.assertLessEqual(abs(card.center_xy[1] - int(round(exp_ny * sy_raw))), int(round(8 * sy_raw)))

                modal = vis_wired.detect_purchase_modal(raw_modal)
                self.assertIsNotNone(modal, f"Expected raw {raw_w}x{raw_h} modal hit with hs={hs:.4f}")
                assert modal is not None
                self.assertTrue(vis_wired.match_modal_preview(raw_modal, modal, "egg"))
                self.assertFalse(vis_wired.match_modal_preview(raw_modal, modal, "meat"))
                mx0, my0, mw, mh = (nat_w - 594) // 2, (720 - 352) // 2, 594, 352
                exp_buy_x = int(round((mx0 + 0.696 * mw) * sx_raw))
                exp_buy_y = int(round((my0 + 0.902 * mh) * sy_raw))
                self.assertLessEqual(abs(modal.buy_xy[0] - exp_buy_x), int(round(4 * sx_raw)))
                self.assertLessEqual(abs(modal.buy_xy[1] - exp_buy_y), int(round(4 * sy_raw)))

                # Raw 21:9 reward capture paired with 21:9-scaled RewardPage must hit RewardPage directly.
                with patch.object(cv_wired, "detect_reward", wraps=cv_wired.detect_reward) as det_spy:
                    self.assertTrue(vis_wired.is_reward_overlay(raw_reward, reward_page=cv_wired))
                    self.assertGreaterEqual(det_spy.call_count, 1)
                    self.assertEqual(det_spy.call_args.args[0].shape[:2], (720, 1280))

        # 2. Raw 16:10 MatchWidth captures (1280x800 stays 1:1; 2560x1600 scales by width -> 1280x800)
        #    must work for both vs=0.9 and vs=1.0 without shrinking 1280x800 to 1152x720.
        base_16x10_grid = _build_shop_grid(
            self.item_templates,
            underline_tab_box=(450, 50, 110, 32),
            canvas_size=(1280, 800),
            cols=(220, 386, 552, 718),
            rows=(310, 510),
        )
        base_16x10_modal = _build_purchase_modal(
            self.item_templates["meat"], at_max=False, canvas_size=(1280, 800), panel_size=(594, 352),
        )
        for raw_w, raw_h in ((1280, 800), (2560, 1600)):
            raw_grid = base_16x10_grid if raw_w == 1280 else cv2.resize(base_16x10_grid, (raw_w, raw_h), interpolation=cv2.INTER_LINEAR)
            raw_modal = base_16x10_modal if raw_w == 1280 else cv2.resize(base_16x10_modal, (raw_w, raw_h), interpolation=cv2.INTER_LINEAR)
            scale = raw_w / 1280.0
            for vs in (0.9, 1.0):
                with self.subTest(raw_16x10=(raw_w, raw_h), vs=vs):
                    self.assertEqual(
                        shop_bulk_buy_vision.natural_frame_factors(raw_h, raw_w, 1.0, vs)[:2],
                        (1280, 800),
                    )
                    vis_16x10 = ShopBulkBuyVision(
                        horizontal_scale_fn=lambda: 1.0,
                        vertical_scale_fn=lambda vs=vs: vs,
                    )
                    for key, (exp_nx, exp_ny) in (("meat", (627, 241)), ("egg", (793, 241))):
                        card = vis_16x10.find_item_card(raw_grid, key)
                        self.assertIsNotNone(card)
                        assert card is not None
                        self.assertLessEqual(abs(card.center_xy[0] - int(round(exp_nx * scale))), int(round(6 * scale)))
                        self.assertLessEqual(abs(card.center_xy[1] - int(round(exp_ny * scale))), int(round(8 * scale)))
                    modal = vis_16x10.detect_purchase_modal(raw_modal)
                    self.assertIsNotNone(modal)
                    assert modal is not None
                    self.assertTrue(vis_16x10.match_modal_preview(raw_modal, modal, "meat"))
                    self.assertFalse(vis_16x10.match_modal_preview(raw_modal, modal, "egg"))
                    mx0, my0, mw, mh = (1280 - 594) // 2, (800 - 352) // 2, 594, 352
                    self.assertLessEqual(abs(modal.buy_xy[0] - int(round((mx0 + 0.696 * mw) * scale))), int(round(4 * scale)))
                    self.assertLessEqual(abs(modal.buy_xy[1] - int(round((my0 + 0.902 * mh) * scale))), int(round(4 * scale)))

        # 3. _frame_has_forbidden_text must pass anchor="panel" so 21:9 does not scan the right-side card grid.
        seen_anchors: list[str] = []
        rt_forb = Mock()
        rt_forb.find_text.side_effect = lambda patterns, *, roi, frame, ignore_case=False, anchor="auto": (
            seen_anchors.append(anchor) or None
        )
        self.assertFalse(shop_bulk_buy_mod._frame_has_forbidden_text(rt_forb, np.zeros((720, 1280, 3), dtype=np.uint8)))
        self.assertEqual(seen_anchors, ["panel"])

        # 4. Non-finite horizontal_scale / vertical_scale fall back symmetrically to 1.0.
        self.assertEqual(
            shop_bulk_buy_vision.natural_frame_factors(720, 1280, float("nan"), float("inf")),
            (1280, 720, 1.0, 1.0),
        )


if __name__ == "__main__":
    unittest.main()

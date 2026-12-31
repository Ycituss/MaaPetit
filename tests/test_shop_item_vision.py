"""Offline tests for the Python port of shop_ocr.rs item extraction.

Synthetic OCR boxes and pixel frames cover anchor-based extraction, same-line
fragment joining, UI noise rejection, yellow selection-border detection, and the
no-selection fallback. No screenshot or Obsyc runtime is required.
"""
from __future__ import annotations

import unittest

import numpy as np

from obsyc.agent.shop_item_vision import (
    ShopOcrBox,
    detect_yellow_selection_box,
    extract_selected_card_item_name,
    extract_shop_item_name,
    is_noise_text,
)


class ShopItemExtractionTests(unittest.TestCase):
    """Tests text cleaning, item-name extraction, and yellow-border detection."""

    def test_extracts_item_name_directly_above_buy_button(self):
        """Extracts the item name line directly above the buy button."""
        boxes = [
            ShopOcrBox("优雅紫色连衣裙", 865, 382, 150, 26),
            ShopOcrBox("F", 830, 438, 16, 20),
            ShopOcrBox("购买", 882, 434, 48, 26),
            ShopOcrBox("1,100", 985, 434, 62, 26),
            ShopOcrBox("试穿", 882, 492, 48, 26),
            ShopOcrBox("查看服装详情", 882, 548, 132, 26),
        ]
        self.assertEqual(extract_shop_item_name(boxes), "优雅紫色连衣裙")

    def test_joins_split_ocr_segments_on_same_line(self):
        """Joins OCR fragments that belong to the same item-name line."""
        boxes = [
            ShopOcrBox("浅蓝色", 860, 380, 60, 24),
            ShopOcrBox("运动短上衣", 924, 382, 105, 24),
            ShopOcrBox("购买", 880, 435, 48, 26),
        ]
        self.assertEqual(extract_shop_item_name(boxes), "浅蓝色运动短上衣")

    def test_ignores_ui_noise_when_no_item_visible(self):
        """Returns no item name when only UI noise is visible."""
        boxes = [
            ShopOcrBox("Tab", 1180, 590, 40, 20),
            ShopOcrBox("背包", 1200, 60, 40, 22),
            ShopOcrBox("1,100", 985, 434, 62, 26),
        ]
        self.assertIsNone(extract_shop_item_name(boxes))

    def test_noise_text_rules(self):
        """Classifies noise and plausible item names with the expected rules."""
        self.assertTrue(is_noise_text("背包"))
        self.assertTrue(is_noise_text("已售罄"))
        self.assertTrue(is_noise_text("Tab"))
        self.assertTrue(is_noise_text("1,100"))
        self.assertFalse(is_noise_text("优雅紫色连衣裙"))
        self.assertFalse(is_noise_text("测试商品"))

    def test_detects_yellow_selection_box_and_extracts_card_item_name(self):
        """Detects the yellow card border and extracts the selected card name."""
        w, h = 1000, 600
        frame = np.full((h, w, 3), 120, dtype=np.uint8)

        def set_yellow(x, y):
            """Paint one yellow BGR pixel into the synthetic frame."""
            frame[y, x] = (60, 200, 245)  # BGR

        for x in range(460, 591):
            for dy in range(3):
                set_yellow(x, 100 + dy)
                set_yellow(x, 248 + dy)
        for y in range(100, 251):
            for dx in range(3):
                set_yellow(460 + dx, y)
                set_yellow(588 + dx, y)
        for y in range(400, 415):
            for x in range(700, 715):
                set_yellow(x, y)

        self.assertEqual(detect_yellow_selection_box(frame), (460, 100, 131, 151))

        card_boxes = [
            ShopOcrBox("黑色条纹连裤袜", 472, 205, 108, 18),
            ShopOcrBox("200", 515, 228, 36, 16),
        ]
        self.assertEqual(
            extract_selected_card_item_name(card_boxes), "黑色条纹连裤袜"
        )

        # 仅验证单字 OCR 提取，合成字符不代表可发布的游戏商品。
        single_char_card = [
            ShopOcrBox("测", 520, 205, 18, 18),
            ShopOcrBox("10", 515, 228, 24, 16),
        ]
        self.assertEqual(
            extract_selected_card_item_name(single_char_card), "测"
        )

    def test_no_yellow_box_on_blank_frame(self):
        """Returns no yellow selection box for a blank frame."""
        frame = np.full((600, 1000, 3), 120, dtype=np.uint8)
        self.assertIsNone(detect_yellow_selection_box(frame))


if __name__ == "__main__":
    unittest.main()

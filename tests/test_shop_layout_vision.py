"""Tests for Glenn's Goods title names and coin-icon card detection."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from obsyc.agent.shop_layout_vision import (
    COIN_TEMPLATE_PATH,
    SHOP_TAB_TITLES,
    detect_coin_centers,
    group_coin_cards,
    load_coin_template,
)


class ShopLayoutVisionTests(unittest.TestCase):
    """Tests dynamic card location through the shop coin icon template."""

    def test_shop_titles(self):
        """The four shop tab titles remain the stable UI anchor list."""
        self.assertEqual(
            SHOP_TAB_TITLES,
            ("备忘所需", "杂货小物", "缤纷园艺", "星球建设"),
        )

    def _frame_with_template(self, template, centers, *, scale_x=1.0, scale_y=1.0):
        height, width = template.shape[:2]
        paste = cv2.resize(
            template,
            (max(1, round(width * scale_x)), max(1, round(height * scale_y))),
            interpolation=cv2.INTER_AREA if (scale_x < 1 or scale_y < 1) else cv2.INTER_LINEAR,
        )
        ph, pw = paste.shape[:2]
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        for cx, cy in centers:
            left = cx - pw // 2
            top = cy - ph // 2
            frame[top:top + ph, left:left + pw] = paste
        return frame

    def _assert_cards(self, cards, expected_centers):
        self.assertEqual(
            [(card.row, card.col) for card in cards],
            [(row, col) for row in range(2) for col in range(4)],
        )
        for card, expected in zip(cards, expected_centers):
            self.assertLessEqual(abs(card.center[0] - expected[0]), 2)
            self.assertLessEqual(abs(card.center[1] - expected[1]), 2)

    def test_detects_coin_icons_and_groups_card_grid(self):
        """Detects repeated coin icons and assigns stable row/column numbers."""
        template = load_coin_template()
        self.assertIsNotNone(template)
        expected = [
            (600, 300), (760, 300), (920, 300), (1080, 300),
            (600, 485), (760, 485), (920, 485), (1080, 485),
        ]
        frame = self._frame_with_template(template, expected)
        centers = detect_coin_centers(frame, template=template, threshold=0.95)
        self.assertEqual(len(centers), len(expected))
        self._assert_cards(group_coin_cards(centers), expected)

    def test_detects_squeezed_template_for_ultrawide(self):
        """Matches a horizontally squeezed template when the viewport reports 21:9."""
        template = load_coin_template()
        self.assertIsNotNone(template)
        expected = [
            (600, 300), (760, 300), (920, 300), (1080, 300),
            (600, 485), (760, 485), (920, 485), (1080, 485),
        ]
        frame = self._frame_with_template(template, expected, scale_x=0.744)
        centers = detect_coin_centers(
            frame,
            template=template,
            horizontal_scale=0.744,
            threshold=0.95,
        )
        self.assertEqual(len(centers), len(expected))
        self._assert_cards(group_coin_cards(centers), expected)

    def test_loads_coin_template_from_non_ascii_path(self):
        """Loads the template from a Windows Chinese/non-ASCII install path."""
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "中文安装目录" / "金币图标.png"
            target.parent.mkdir(parents=True)
            target.write_bytes(COIN_TEMPLATE_PATH.read_bytes())
            template = load_coin_template(target)
        self.assertIsNotNone(template)
        self.assertEqual(template.shape[2], 3)

    def test_ignores_coin_icons_left_of_item_grid(self):
        """Restricts matching to the right-side shop item grid."""
        template = load_coin_template()
        self.assertIsNotNone(template)
        frame = self._frame_with_template(template, [(100, 300), (800, 300)])
        centers = detect_coin_centers(frame, template=template, threshold=0.95)
        self.assertEqual(len(centers), 1)
        self.assertLessEqual(abs(centers[0][0] - 800), 2)
        self.assertLessEqual(abs(centers[0][1] - 300), 2)


if __name__ == "__main__":
    unittest.main()

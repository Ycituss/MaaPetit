"""Offline tests for shop tab-title OCR matching.

Covers exact box-center matching, merging OCR-split character boxes, keeping
separate titles apart, retry-until-match behavior, and timeout handling. OCR hits
are synthetic SimpleNamespace objects; no real OCR engine is invoked.
"""
from __future__ import annotations

from types import SimpleNamespace
import unittest

from obsyc.agent.shop_title_vision import (
    find_title_center,
    recognize_shop_title,
    title_groups,
)


def _hits() -> list[SimpleNamespace]:
    """Build the four standard title hits used by matching tests."""
    return [
        SimpleNamespace(text="备忘所需", box=(638, 89, 72, 16)),
        SimpleNamespace(text="杂货小物", box=(800, 88, 72, 17)),
        SimpleNamespace(text="缤纷园艺", box=(962, 89, 72, 15)),
        SimpleNamespace(text="星球建设", box=(1125, 89, 70, 15)),
    ]


class ShopTitleVisionTests(unittest.TestCase):
    """Tests title OCR grouping and retry logic."""

    def test_find_title_center_matches_text_box_center(self):
        """Returns the center of a matching title box."""
        self.assertEqual(find_title_center(_hits(), "杂货小物"), (836, 96))
        self.assertEqual(find_title_center(_hits(), "星球建设"), (1160, 96))
        self.assertIsNone(find_title_center(_hits(), "不存在的标题"))

    def test_merges_ocr_character_fragments(self):
        """Merges adjacent character fragments into one title box."""
        hits = [
            SimpleNamespace(text="杂货", box=(800, 88, 32, 17)),
            SimpleNamespace(text="小物", box=(835, 88, 32, 17)),
        ]
        groups = title_groups(hits)
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0][0], "杂货小物")
        self.assertEqual(find_title_center(hits, "杂货小物"), (833, 96))

    def test_does_not_merge_titles_separated_by_large_gap(self):
        """Keeps titles separate when their horizontal gap is too large."""
        hits = [
            SimpleNamespace(text="杂货小物", box=(800, 88, 72, 17)),
            SimpleNamespace(text="星球建设", box=(1125, 89, 70, 15)),
        ]
        self.assertEqual(len(title_groups(hits)), 2)
        self.assertEqual(find_title_center(hits, "星球建设"), (1160, 96))

    def test_retries_until_title_is_recognized(self):
        """Retries OCR until the requested title appears."""
        calls = {"ocr": 0, "sleep": 0}

        class FakeRuntime:
            def ocr(self, *, roi=None, frame=None, anchor="auto"):
                calls["ocr"] += 1
                return [] if calls["ocr"] == 1 else _hits()

            def sleep(self, seconds):
                calls["sleep"] += 1

        center = recognize_shop_title(
            FakeRuntime(),
            "杂货小物",
            timeout_s=1.0,
            interval_s=0.05,
        )
        self.assertEqual(center, (836, 96))
        self.assertEqual(calls["ocr"], 2)
        self.assertEqual(calls["sleep"], 1)

    def test_returns_none_after_timeout(self):
        """Returns None once the title OCR timeout expires."""
        calls = {"ocr": 0}

        class FakeRuntime:
            stopped = False

            def ocr(self, *, roi=None, frame=None, anchor="auto"):
                calls["ocr"] += 1
                return []

            def sleep(self, seconds):
                pass

        self.assertIsNone(
            recognize_shop_title(
                FakeRuntime(),
                "杂货小物",
                timeout_s=0.0,
                interval_s=0.05,
            )
        )
        self.assertEqual(calls["ocr"], 1)


if __name__ == "__main__":
    unittest.main()

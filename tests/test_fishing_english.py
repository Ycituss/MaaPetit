"""Regression tests for English fishing OCR and the existing catch ledger."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from obsyc.agent.action import bazaar_bridge_fishing as bazaar
from obsyc.agent.daily.runtime import OCRHit, Runtime
from obsyc.agent import fish_rarity as catalog
from obsyc.agent import fishing_stats as stats
from obsyc.agent import fishing_vision as vision


class EnglishCatchTests(unittest.TestCase):
    def test_catalog_names_and_rarity_use_existing_chinese_keys(self) -> None:
        for text, name, rarity in (
            ("  GOLDEN   RAINBOW TROUT  ", "金鳟", "gold"),
            ("Regal Tang", "蓝唐王鱼", "purple"),
            ("Blue Tang", "蓝刺尾鱼", "purple"),
            ("Grass Carp", "草鱼", None),
            ("Bay Salmon", "鲑鱼", None),
            ("Sheepshead Wrasse", "黄金突额隆头鱼", "gold"),
            ("Burton’s Mouthbrooder", "伯氏妊丽鱼", "purple"),
        ):
            with self.subTest(text=text):
                self.assertEqual(catalog.normalize_fish_lookup_name(text), name)
                self.assertEqual(catalog.resolve_fish_rarity(text, "purple"), rarity)

    def test_buffered_english_toast_keeps_long_names_and_ignores_other_hud_text(self) -> None:
        for use_stacked in (False, True):
            with self.subTest(use_stacked=use_stacked):
                name_box = (70, 347 if use_stacked else 400, 354, 27)

                def ocr(*, roi, frame):
                    x, y, w, h = roi
                    tx, ty, tw, th = name_box
                    hits = [OCRHit("Show scenery hints", (71, y, 200, 20), 0.99)]
                    if x <= tx and y <= ty and x + w >= tx + tw and y + h >= ty + th:
                        hits.append(OCRHit("Black–Saddled Coral Grouper ×1", name_box, 0.94))
                    return hits

                rt = SimpleNamespace(ocr=ocr)
                dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
                info = vision.recognize_catch_info(rt, toast_frames=(dummy_frame,), live_fallback=False)
                self.assertEqual(info, vision.CatchOcrResult(name="皇帝星斑"))

    def test_dialogue_matches_caught_species_and_radiant_flag(self) -> None:
        for lines, expected in (
            (["What a catch! My first Calico Koi!"], vision.CatchOcrResult(name="三色锦鲤", has_new_cue=True)),
            (["Phew... What a catch! It’s a rare Golden", "Rainbow Trout!"],
             vision.CatchOcrResult(name="金鳟")),
            (["A catch! It's... the 20th Grass Carp caught today!"],
             vision.CatchOcrResult(name="草鱼")),
            (["Caught a Radiant variant of the rare Golden Rainbow Trout",
              "with colors unlike the Rainbow Trout."], vision.CatchOcrResult("金鳟", True)),
            (["My first time! Caught a Radiant variant of the rare Golden Rainbow Trout."],
             vision.CatchOcrResult("金鳟", True, has_new_cue=True)),
            (["A new radiant glow!"], vision.CatchOcrResult(is_radiant=True)),
        ):
            with self.subTest(lines=lines):
                self.assertEqual(vision.extract_catch_info(lines, dialogue_only=True), expected)

    def test_wrapped_dialogue_uses_reading_order(self) -> None:
        hits = [
            OCRHit("Rainbow Trout!", (509, 599, 215, 25), 0.99),
            OCRHit("What a catch! It’s a rare Golden", (436, 568, 392, 25), 0.90),
        ]
        rt = SimpleNamespace(ocr=lambda **_kw: hits, capture_vertical_scale=1.0)
        dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        info = vision.recognize_catch_info(rt, dialogue_frame=dummy_frame, live_fallback=False)
        self.assertEqual(info, vision.CatchOcrResult(name="金鳟"))

    def test_unrelated_hud_or_dialogue_is_not_a_catch(self) -> None:
        for text in ("Show scenery hints", "Give Grass Carp to Mors", "Regal Tang Island",
                     "Golden Rainbow", "A bright radiant sky", "I haven't caught a Grass Carp."):
            with self.subTest(text=text):
                self.assertEqual(vision.extract_catch_info([text]), vision.CatchOcrResult())
                self.assertEqual(
                    vision.extract_catch_info([text], dialogue_only=True), vision.CatchOcrResult()
                )

    def test_language_switch_accumulates_one_fish_key_in_the_ledger(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tracker = stats.FishingSessionTracker("coastal", root=root, record_harvest=True)
            for text in ("蓝唐王鱼 ×1", "Regal Tang (Radiant) x1"):
                info = vision.extract_catch_info([text])
                tracker.record_catch(
                    info.name,
                    rarity=catalog.resolve_fish_rarity(info.name),
                    is_radiant=info.is_radiant,
                )
            doc = json.loads(stats.stats_path(root).read_text(encoding="utf-8"))
            session = next(iter(doc["days"].values()))["sessions"][0]
            self.assertEqual(session["fish"], {"蓝唐王鱼": 2})
            self.assertEqual(session["radiant_fish"], {"蓝唐王鱼": 1})
            self.assertEqual(session["unidentified_catches"], 0)


class EnglishFishingStatusTests(unittest.TestCase):
    def test_stamina_matches_the_confirmed_game_toast(self) -> None:
        for text, expected in (
            ("没有力气时无法使用工具，试试摇树或烹饪，获得并食用食物。", True),
            ("没有力气时无法使用工具", True),
            ("スタミナがないときは道具が使えません。", True),
            ("スタミナがない時は道具が使えません", True),
            ("道具が使えません", False),
            ("スタミナがないときは食事をしましょう", False),
            ("You can't use tools when you're out of Strength.", True),
            ("食用食物", False),
            ("无法使用工具", False),
        ):
            with self.subTest(text=text):
                hit = OCRHit(text, (280, 118, 460, 28))
                rt = SimpleNamespace(ocr=lambda **_kw: [hit])
                result = Runtime.find_text(
                    rt, vision.NO_STAMINA_KEYWORDS, roi=vision.CENTER_TOAST_ROI, ignore_case=True,
                )
                self.assertIs(result, hit if expected else None)

    def test_multiplayer_vitality_guard_matches_only_the_supported_toast(self) -> None:
        for text, expected in (
            ("联机生机值已耗尽", True),
            ("联机生机值已耗尽！", True),
            ("背包已满", False),
            ("鱼竿损坏", False),
            ("Your Backpack Is Full!", False),
        ):
            with self.subTest(text=text):
                hit = OCRHit(text, (280, 118, 460, 28))
                rt = SimpleNamespace(ocr=lambda **_kw: [hit])
                result = Runtime.find_text(
                    rt, vision.MULTIPLAYER_VITALITY_EXHAUSTED_KEYWORDS, roi=vision.CENTER_TOAST_ROI,
                )
                self.assertIs(result, hit if expected else None)

    def test_bazaar_does_not_run_escape_ocr_after_reeling(self) -> None:
        frame = object()
        rt = SimpleNamespace(
            stopped=False, capture=lambda: frame, log=lambda *_a, **_kw: None,
            sleep=lambda _seconds: None, find_text=Mock(return_value=None),
        )
        fishing_vision = SimpleNamespace(
            tool_tab_ready=True,
            rod_action_ready=False,
            is_tool_visible=lambda _frame: False,
            detect_bite=lambda _frame: SimpleNamespace(scale=1.0),
        )
        network_guard = SimpleNamespace(
            check_and_recover=lambda *_a, **_kw: bazaar.NetworkOk(frame=frame),
        )
        reel = vision.ReelResult("caught", 0, False)
        with patch.object(vision, "run_reel_loop", return_value=reel):
            outcome = bazaar.BazaarBridgeFishingAction()._finish_cast_and_reel(
                rt, SimpleNamespace(), fishing_vision, SimpleNamespace(detect=lambda _f: None),
                SimpleNamespace(), active_side="left", bite_timeout=5.0, reel_timeout=5.0,
                record_harvest=False, cast_idx=1,
                network_guard=network_guard,
            )
        self.assertIsInstance(outcome, bazaar.CastCaught)
        self.assertEqual([call.args for call in rt.find_text.call_args_list], [(vision.NO_STAMINA_KEYWORDS,)])

    def test_reward_overlay_requires_a_title_and_an_explicit_prompt(self) -> None:
        classify = vision._matches_blocking_overlay_texts
        self.assertEqual(
            classify(["PLANET NURTURING PASS", "Daily Rewards", "Click anywhere to claim"]),
            "monthly_card",
        )
        self.assertEqual(classify(["Items Obtained", "Click Anywhere to Close"]), "reward_overlay")
        for lines in (
            ["Planet Nurturing Pass"],
            ["Click anywhere to continue"],
            ["Items Obtained"],
            ["Planet Nurturing Pass", "Purchase", "Click anywhere to claim"],
            ["Items Obtained", "Log Out", "Click anywhere to close"],
        ):
            with self.subTest(lines=lines):
                self.assertIsNone(classify(lines))

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from obsyc.agent.action.assist.harvest_vision import ResidentHarvestWatcher, extract_creature_dialogue_info
from obsyc.agent.creature_catalog import (
    ALL_KNOWN_CREATURE_NAMES,
    FISH_CREATURE_NAMES,
    INSECT_CREATURE_NAMES,
    SHORE_CREATURE_NAMES,
    is_known_non_creature_name,
    lookup_creature,
    resolve_creature_rarity,
    resolve_truncated_creature_name,
)
from obsyc.agent.harvest_stats import (
    HarvestSessionTracker,
    harvest_stats_path,
    upsert_harvest_session,
)

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class _FakeHit:
    text: str
    score: float
    box: tuple[int, int, int, int]


class _FakeOcrRuntime:
    capture_vertical_scale = 1.0

    def __init__(self, responses: list[list[_FakeHit]] | None = None) -> None:
        self._responses = list(responses or [])
        self.calls: list[tuple[int, int, int, int]] = []

    def set_next(self, hits: list[_FakeHit]) -> None:
        self._responses.append(hits)

    def capture(self) -> np.ndarray:
        return _make_blank_frame()

    def ocr(self, *, roi, frame=None):
        del frame
        self.calls.append(tuple(int(v) for v in roi))
        if self._responses:
            return self._responses.pop(0)
        return []


def _make_toast_frame(
    badge_bgr: tuple[int, int, int] = (200, 120, 190),
    *,
    text_variant: int = 0,
    upper_row: bool = False,
) -> np.ndarray:
    """Synthesize a 1280x720 frame that passes `score_catch_toast_frame` + `classify_catch_toast_rarity`."""
    frame = np.full((720, 1280, 3), 180, dtype=np.uint8)
    # Dark translucent pill behind toast text (x=66..260, y=388..434).
    frame[388:434, 66:260] = (35, 35, 35)
    # Distinct crisp white glyph patterns anchored at x=72 (matching real left-aligned game toasts).
    glyph_spans = (
        (72, 160),
        (72, 118),
        (72, 194),
        (72, 142),
    )
    x_start, x_end = glyph_spans[text_variant % len(glyph_spans)]
    row_step = 2 if (text_variant % 2 == 0) else 3
    for row in range(400, 422, row_step):
        frame[row, x_start:x_end] = (248, 248, 248)
    if upper_row:
        frame[334:378, 66:260] = (35, 35, 35)
        for row in range(346, 368, 2):
            frame[row, 74:172] = (248, 248, 248)
    # Circular rarity badge at (43, 411) radius 21 with sharp high-contrast inner sprite edges.
    cv2.circle(frame, (43, 411), 20, badge_bgr, -1)
    cv2.circle(frame, (43, 411), 20, (250, 250, 250), 2)
    cv2.circle(frame, (43, 411), 10, (20, 20, 20), 2)
    cv2.line(frame, (35, 405), (51, 417), (255, 255, 255), 2)
    cv2.line(frame, (51, 405), (35, 417), (255, 255, 255), 2)
    return frame


def _make_friend_toast_frame(
    badge_bgr: tuple[int, int, int] = (200, 120, 190),
    *,
    text_variant: int = 0,
    upper_row: bool = False,
    upper_friend: bool = False,
    bottom_friend: bool = True,
) -> np.ndarray:
    """Synthesize a 1280x720 toast frame with optional co-op friend two-line layout in either slot."""
    frame = np.full((720, 1280, 3), 180, dtype=np.uint8)
    glyph_spans = (
        (72, 160),
        (72, 118),
        (72, 194),
        (72, 142),
    )
    x_start, x_end = glyph_spans[text_variant % len(glyph_spans)]
    row_step = 2 if (text_variant % 2 == 0) else 3

    def _draw_slot(cy: int, is_friend: bool, xs: int, xe: int) -> None:
        frame[cy - 23 : cy + 23, 66:260] = (45, 45, 45)
        if is_friend:
            # Bright-white item name shifted into upper half (cy-17..cy-2), dimmer grey friend name below (cy+7..cy+16).
            for row in range(cy - 17, cy - 1, row_step):
                frame[row, xs:xe] = (244, 244, 244)
            for row in range(cy + 7, cy + 17, 2):
                frame[row, xs : min(xe + 20, xs + 76)] = (168, 168, 168)
        else:
            for row in range(cy - 11, cy + 11, row_step):
                frame[row, xs:xe] = (248, 248, 248)
        cv2.circle(frame, (43, cy), 20, badge_bgr, -1)
        cv2.circle(frame, (43, cy), 20, (250, 250, 250), 2)
        cv2.circle(frame, (43, cy), 10, (20, 20, 20), 2)
        cv2.line(frame, (35, cy - 6), (51, cy + 6), (255, 255, 255), 2)
        cv2.line(frame, (51, cy - 6), (35, cy + 6), (255, 255, 255), 2)

    _draw_slot(411, bottom_friend, x_start, x_end)
    if upper_row:
        _draw_slot(355, upper_friend, 74, 172)
    return frame


def _make_blank_frame() -> np.ndarray:
    return np.full((720, 1280, 3), 120, dtype=np.uint8)


class CreatureCatalogTests(unittest.TestCase):
    def test_catalog_counts_and_disjoint_sets(self) -> None:
        self.assertGreaterEqual(len(FISH_CREATURE_NAMES), 139)
        self.assertEqual(len(SHORE_CREATURE_NAMES), 82)
        self.assertEqual(len(INSECT_CREATURE_NAMES), 96)
        self.assertEqual(FISH_CREATURE_NAMES & SHORE_CREATURE_NAMES, set())
        self.assertEqual(FISH_CREATURE_NAMES & INSECT_CREATURE_NAMES, set())
        self.assertEqual(SHORE_CREATURE_NAMES & INSECT_CREATURE_NAMES, set())

    def test_multilingual_lookup_and_rarity(self) -> None:
        crab = lookup_creature("草莓蟹")
        self.assertIsNotNone(crab)
        assert crab is not None
        self.assertEqual(crab.kind, "shore")
        self.assertEqual(crab.rarity, "purple")

        crab_en = lookup_creature("Strawberry Crab")
        self.assertEqual(crab_en, crab)

        melo = lookup_creature("椰子螺")
        self.assertIsNotNone(melo)
        assert melo is not None
        self.assertEqual(melo.kind, "shore")
        self.assertEqual(melo.rarity, "gold")

        bug_tw = lookup_creature("獨角仙")
        self.assertIsNotNone(bug_tw)
        assert bug_tw is not None
        self.assertEqual(bug_tw.name, "独角仙")
        self.assertEqual(bug_tw.kind, "insect")
        self.assertEqual(bug_tw.rarity, "purple")

        self.assertIsNone(lookup_creature("苹果"))
        self.assertIsNone(lookup_creature("碎贝壳"))
        self.assertEqual(resolve_creature_rarity("独角仙"), "purple")
        self.assertEqual(resolve_creature_rarity("椰子螺"), "gold")

    def test_truncated_shore_insect_resolution(self) -> None:
        hit = resolve_truncated_creature_name("画海扇蛤", observed_rarity="purple")
        self.assertIsNotNone(hit)
        assert hit is not None
        self.assertEqual(hit.name, "油画海扇蛤")
        self.assertEqual(hit.kind, "shore")

        # Traditional Chinese truncated fragment, no-rarity suffix, and 1-char right-clip prefix.
        tw_hit = resolve_truncated_creature_name("畫海扇蛤", observed_rarity="purple")
        self.assertEqual(tw_hit, hit)
        no_rar_hit = resolve_truncated_creature_name("画海扇蛤", observed_rarity=None)
        self.assertEqual(no_rar_hit, hit)
        prefix_hit = resolve_truncated_creature_name("油画海扇", observed_rarity="purple")
        self.assertEqual(prefix_hit, hit)

        # Genuine 2-char fish suffix keeps working; 2-char rare fish requires confirmed badge rarity.
        normal_fish = resolve_truncated_creature_name("口鱼", observed_rarity=None)
        self.assertIsNotNone(normal_fish)
        assert normal_fish is not None
        self.assertEqual((normal_fish.kind, normal_fish.name), ("fish", "马口鱼"))
        self.assertIsNone(resolve_truncated_creature_name("龙鱼", observed_rarity=None))
        gold_fish = resolve_truncated_creature_name("龙鱼", observed_rarity="gold")
        self.assertIsNotNone(gold_fish)
        assert gold_fish is not None
        self.assertEqual((gold_fish.kind, gold_fish.name), ("fish", "银龙鱼"))

    def test_non_creature_items_never_collide_with_truncated_creatures(self) -> None:
        # Known colliding crops / plants / zh-TW aliases / dishes must never resolve as creatures.
        for non_creature in (
            "草莓",
            "菠萝",
            "凤梨",
            "鳳梨",
            "仙人掌",
            "瘦小草莓",
            "奇异草莓",
            "丰硕草莓",
            "梦幻果王草莓",
            "瘦小菠萝",
            "丰硕菠萝",
            "草莓奶蛋糕",
            "草莓奶油蛋糕",
            "海胆龙虾汤",
            "独角仙米面包",
            "苹果",
            "碎贝壳",
        ):
            self.assertTrue(is_known_non_creature_name(non_creature), non_creature)
            for rarity in (None, "normal", "purple", "gold"):
                with self.subTest(name=non_creature, rarity=rarity):
                    self.assertIsNone(
                        resolve_truncated_creature_name(non_creature, observed_rarity=rarity)
                    )

        # Real creatures sharing substrings with crops/plants remain unaffected.
        for creature_name, expected_name, expected_kind in (
            ("草莓蟹", "草莓蟹", "shore"),
            ("海菠萝", "海菠萝", "shore"),
            ("海鳳梨", "海菠萝", "shore"),
            ("海仙人掌", "海仙人掌", "shore"),
            ("海胆", "海胆", "shore"),
            ("独角仙", "独角仙", "insect"),
        ):
            self.assertFalse(is_known_non_creature_name(creature_name), creature_name)
            entry = resolve_truncated_creature_name(creature_name)
            self.assertIsNotNone(entry, creature_name)
            assert entry is not None
            self.assertEqual((entry.name, entry.kind), (expected_name, expected_kind))

        # Arbitrary 2-char UI/everyday words & overly short prefixes must not falsely hit creatures.
        for noise in (
            "地图",
            "云果",
            "太阳",
            "月亮",
            "糖果",
            "汉堡",
            "椰子",
            "兰花",
            "咖啡",
            "花园",
            "雪人",
            "猫头鹰",
            "夹竹桃",
            "大王花",
            "暴风雪",
        ):
            for rarity in (None, "normal", "purple", "gold"):
                with self.subTest(noise=noise, rarity=rarity):
                    self.assertIsNone(
                        resolve_truncated_creature_name(noise, observed_rarity=rarity)
                    )

        # Exhaustive regression over every non-creature entry in material_prices.json & cuisine_recipes.json.
        mp_doc = json.loads((ROOT / "resource" / "data" / "material_prices.json").read_text(encoding="utf-8"))
        creature_categories = {"aquatic", "coastal", "terrestrial"}
        non_creature_materials = [
            str(item["name"]).strip()
            for item in mp_doc["items"]
            if item.get("category") not in creature_categories
            and str(item.get("name") or "").strip()
            and str(item.get("name") or "").strip() not in ALL_KNOWN_CREATURE_NAMES
        ]
        self.assertGreater(len(non_creature_materials), 250)

        recipes_doc = json.loads((ROOT / "resource" / "data" / "cuisine_recipes.json").read_text(encoding="utf-8"))
        recipe_names = [
            str(recipe["name"]).strip()
            for recipe in recipes_doc
            if str(recipe.get("name") or "").strip()
            and str(recipe.get("name") or "").strip() not in ALL_KNOWN_CREATURE_NAMES
        ]
        self.assertGreater(len(recipe_names), 100)

        for name in (*non_creature_materials, *recipe_names):
            for rarity in (None, "normal", "purple", "gold"):
                hit = resolve_truncated_creature_name(name, observed_rarity=rarity)
                self.assertIsNone(
                    hit,
                    f"non-creature {name!r} (rarity={rarity!r}) falsely resolved to {hit!r}",
                )


class ResidentHarvestWatcherTests(unittest.TestCase):
    def test_toast_dedup_stack_and_non_creature_filter(self) -> None:
        watcher = ResidentHarvestWatcher()
        crab_single = _make_toast_frame(text_variant=0, upper_row=False)
        crab_stacked = _make_toast_frame(text_variant=0, upper_row=True)
        apple_bottom = _make_toast_frame(text_variant=1, upper_row=True)
        crab_after_apple = _make_toast_frame(text_variant=2, upper_row=True)
        bug_single = _make_toast_frame(text_variant=3, upper_row=False)
        blank_img = _make_blank_frame()
        rt = _FakeOcrRuntime()

        # Frame 1: bottom toast shows "草莓蟹 x1" -> OCR #1, emit once.
        rt.set_next([_FakeHit("草莓蟹 x1", 0.96, (70, 398, 120, 26))])
        obs1 = watcher.observe_toast(rt, crab_single, 1.0)
        self.assertEqual([(o.kind, o.name) for o in obs1], [("shore", "草莓蟹")])
        self.assertEqual(len(rt.calls), 1)

        # Frame 2: identical toast persists -> ROI signature matches, OCR skipped cleanly.
        obs2 = watcher.observe_toast(rt, crab_single, 1.3)
        self.assertEqual(obs2, [])
        self.assertEqual(len(rt.calls), 1)

        # Frame 3: second identical catch stacks above -> upper row mask changes -> OCR #2, emit +1!
        rt.set_next([
            _FakeHit("草莓蟹 x1", 0.95, (70, 344, 120, 26)),
            _FakeHit("草莓蟹 x1", 0.96, (70, 398, 120, 26)),
        ])
        obs3 = watcher.observe_toast(rt, crab_stacked, 1.6)
        self.assertEqual([(o.kind, o.name) for o in obs3], [("shore", "草莓蟹")])
        self.assertEqual(len(rt.calls), 2)

        # Frame 4: picking up an apple pushes crab up -> OCR #3, apple ignored, crab not double counted.
        rt.set_next([
            _FakeHit("草莓蟹 x1", 0.95, (70, 344, 120, 26)),
            _FakeHit("苹果 x1", 0.97, (70, 398, 90, 26)),
        ])
        obs4 = watcher.observe_toast(rt, apple_bottom, 1.9)
        self.assertEqual(obs4, [])
        self.assertEqual(len(rt.calls), 3)

        # Stationary non-creature toast ("苹果 x1") must NOT repeat OCR on subsequent 0.25s ticks.
        self.assertEqual(watcher.observe_toast(rt, apple_bottom, 2.15), [])
        self.assertEqual(watcher.observe_toast(rt, apple_bottom, 2.40), [])
        self.assertEqual(len(rt.calls), 3)

        # Frame 5: another crab arrives right after apple -> bottom changed -> OCR #4, emit +1!
        rt.set_next([
            _FakeHit("苹果 x1", 0.95, (70, 344, 90, 26)),
            _FakeHit("草莓蟹 x1", 0.96, (70, 398, 120, 26)),
        ])
        obs5 = watcher.observe_toast(rt, crab_after_apple, 2.65)
        self.assertEqual([(o.kind, o.name) for o in obs5], [("shore", "草莓蟹")])
        self.assertEqual(len(rt.calls), 4)

        # Toast vanishes for >= 0.35s -> state & ROI signature reset; next bug counts cleanly.
        self.assertEqual(watcher.observe_toast(rt, blank_img, 3.0), [])
        self.assertEqual(watcher.observe_toast(rt, blank_img, 3.5), [])
        rt.set_next([_FakeHit("独角仙 x1", 0.94, (70, 398, 110, 26))])
        obs6 = watcher.observe_toast(rt, bug_single, 4.0)
        self.assertEqual([(o.kind, o.name) for o in obs6], [("insect", "独角仙")])
        self.assertEqual(len(rt.calls), 5)

    def test_dialogue_upgrades_recent_toast_without_double_counting(self) -> None:
        watcher = ResidentHarvestWatcher()
        toast_img = _make_toast_frame()
        rt = _FakeOcrRuntime()

        # 1. Toast logs "独角仙" (normal non-radiant initially).
        rt.set_next([_FakeHit("独角仙", 0.95, (70, 398, 110, 26))])
        obs = watcher.observe_toast(rt, toast_img, 10.0)
        self.assertEqual(len(obs), 1)
        self.assertFalse(obs[0].is_radiant)

        # 2. Radiant catch dialogue arrives 0.8s later -> emits `upgrade`, not `record`.
        rt.set_next([
            _FakeHit("焕发了新光彩！", 0.96, (400, 560, 200, 28)),
            _FakeHit("抓到了难得一见的独角仙的焕彩个体！", 0.95, (400, 596, 360, 28)),
        ])
        evt = watcher.observe_dialogue(rt, toast_img, 10.8, dialogue_sig="sig-1", sig_changed=True)
        self.assertIsNotNone(evt)
        assert evt is not None
        self.assertEqual(evt.mode, "upgrade")
        self.assertEqual(evt.observation.name, "独角仙")
        self.assertEqual(evt.observation.kind, "insect")
        self.assertTrue(evt.observation.is_radiant)
        self.assertIsNotNone(obs[0].origin)
        self.assertIs(evt.observation.origin, obs[0].origin)

        # 3. Same dialogue repeated on next frame -> ignored.
        evt_dup = watcher.observe_dialogue(rt, toast_img, 11.0, dialogue_sig="sig-1", sig_changed=False)
        self.assertIsNone(evt_dup)
        # Active dialogue retried after both the toast and dedup windows expire.
        rt.set_next([
            _FakeHit("焕发了新光彩！", 0.96, (400, 560, 200, 28)),
            _FakeHit("抓到了难得一见的独角仙的焕彩个体！", 0.95, (400, 596, 360, 28)),
        ])
        self.assertIsNone(watcher.observe_dialogue(rt, toast_img, 18.0, dialogue_sig="sig-1"))

    def test_same_name_in_two_recent_sessions_does_not_guess_dialogue_owner(self) -> None:
        watcher = ResidentHarvestWatcher()
        frame = _make_toast_frame()
        rt = _FakeOcrRuntime()
        rt.set_next([
            _FakeHit("独角仙 x1", 0.95, (70, 344, 110, 26)),
            _FakeHit("独角仙 x1", 0.95, (70, 398, 110, 26)),
        ])
        first, second = watcher.observe_toast(rt, _make_toast_frame(upper_row=True), 10.0)
        assert first.origin is not None and second.origin is not None
        first.origin.session_id = "old"
        second.origin.session_id = "new"
        first.origin.ts = 6.0
        hits = [
            _FakeHit("焕发了新光彩！", 0.96, (400, 560, 200, 28)),
            _FakeHit("抓到了难得一见的独角仙的焕彩个体！", 0.95, (400, 596, 360, 28)),
        ]
        # Same bubble after one and then both toast records have expired.
        for now in (11.8, 12.4, 18.0):
            rt.set_next(hits)
            self.assertIsNone(watcher.observe_dialogue(rt, frame, now, dialogue_sig="same"))
        self.assertFalse(first.origin.radiant_marked or second.origin.radiant_marked)
        watcher.reset_dialogue_sig()
        rt.set_next(hits)
        self.assertIsNotNone(watcher.observe_dialogue(rt, frame, 19.0, dialogue_sig="next"))

    def test_retired_toast_retries_once_even_if_the_dialogue_stays_visible(self) -> None:
        from unittest.mock import patch
        from obsyc.agent.action.assist.harvest_ledgers import ResidentHarvestCoordinator

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            now = 1.5
            coord = ResidentHarvestCoordinator(harvest_stats_on=True, root=root, clock=lambda: now)
            frame = _make_toast_frame()
            rt = _FakeOcrRuntime()
            first = "CN:100000001"
            second = "CN:100000002"
            with patch("obsyc.agent.debug_hud._send_packet"), patch.object(
                coord, "resolve_account_key", return_value=first
            ) as resolve:
                rt.set_next([_FakeHit("独角仙", 0.95, (70, 398, 110, 26))])
                self.assertTrue(coord.observe_toast(rt, frame, 1.0))
                resolve.return_value = second
                coord._ensure_harvest_tracker("insect", second).record_catch("蝴蝶")
                hits = [
                    _FakeHit("焕发了新光彩！", 0.96, (400, 560, 200, 28)),
                    _FakeHit("抓到了难得一见的独角仙的焕彩个体！", 0.95, (400, 596, 360, 28)),
                ]
                rt.set_next(hits)
                with patch("obsyc.agent.harvest_stats.write_json", side_effect=OSError):
                    coord.observe_dialogue(rt, frame, 1.5)
                now += 1.0
                coord.retry_activity(now)
                rt.set_next(hits)
                coord.observe_dialogue(rt, frame, 9.0)
                now = 9.0
                coord.retry_activity(now)
                self.assertEqual(resolve.call_count, 2)
            doc = json.loads(harvest_stats_path(root, first).read_text(encoding="utf-8"))
            [day] = doc["kinds"]["insect"]["days"].values()
            [entry] = day["sessions"]
            self.assertEqual((entry["revision"], entry["radiant_catches"], entry["catches"]), (3, 1, 1))
            assert coord.insect_tracker is not None
            self.assertEqual(coord.insect_tracker.catches, 1)
            self.assertEqual(coord.insect_tracker.radiant_catches, 0)

    def test_dialogue_fallback_and_npc_chatter_rejection(self) -> None:
        # Regular NPC chatter mentioning a creature must be rejected.
        self.assertIsNone(extract_creature_dialogue_info(["我最喜欢去海边看草莓蟹了！"]))
        self.assertIsNone(extract_creature_dialogue_info(["你可以去树林里找找独角仙。"]))

        # Genuine first-time catch dialogue succeeds even when toast was missed.
        info = extract_creature_dialogue_info(["第一次抓到了发光的萤火虫！"])
        self.assertIsNotNone(info)
        assert info is not None
        self.assertEqual(info.kind, "insect")
        self.assertEqual(info.name, "萤火虫")
        self.assertTrue(info.is_new)

        # Mid-typing incomplete radiant dialogue waits for completion.
        self.assertIsNone(extract_creature_dialogue_info(["焕发了新光彩！", "抓到了难得一见的"]))

    def test_assist_fishing_suppression_avoids_double_count(self) -> None:
        watcher = ResidentHarvestWatcher()
        fish1_img = _make_toast_frame(text_variant=0)
        fish2_img = _make_toast_frame(text_variant=1)
        rt = _FakeOcrRuntime()

        watcher.suppress_fish("蓝唐王鱼", 20.0)
        rt.set_next([_FakeHit("蓝唐王鱼 x1", 0.96, (70, 398, 120, 26))])
        self.assertEqual(watcher.observe_toast(rt, fish1_img, 20.5), [])

        # Manual fishing of another fish (not suppressed) records normally.
        rt.set_next([_FakeHit("小丑鱼 x1", 0.96, (70, 398, 120, 26))])
        obs = watcher.observe_toast(rt, fish2_img, 21.0)
        self.assertEqual([(o.kind, o.name) for o in obs], [("fish", "小丑鱼")])

    def test_generic_gain_fish_toasts_ignored_while_preserving_catches_and_other_kinds(self) -> None:
        from obsyc.agent.action.assist.harvest_vision import extract_creature_toast_rows

        # Issue #1688: returning from a friend's island transfers spare-backpack items
        # with `获得了 <fish>` toasts, which must not create duplicate assist fishing counts.
        ignored_transfer_rows = (
            [_FakeHit("获得了 巨骨舌鱼 x1", 0.96, (70, 398, 160, 26))],
            [_FakeHit("获得了巨骨舌鱼×1", 0.96, (70, 398, 160, 26))],
            [_FakeHit("獲得了 巨骨舌魚 x1", 0.96, (70, 398, 160, 26))],
            [_FakeHit("恭喜获得 鲫鱼 x1", 0.96, (70, 398, 160, 26))],
            [
                _FakeHit("获得了", 0.95, (70, 398, 60, 26)),
                _FakeHit("巨骨舌鱼 x1", 0.96, (134, 398, 100, 26)),
            ],
            [_FakeHit("Obtained Arapaima x1", 0.96, (70, 398, 190, 26))],
            [_FakeHit("Received: Blue Tang x1", 0.96, (70, 398, 190, 26))],
            [
                _FakeHit("Received:", 0.95, (70, 398, 70, 26)),
                _FakeHit("Blue Tang x1", 0.96, (144, 398, 120, 26)),
            ],
        )
        for hits in ignored_transfer_rows:
            obs_rows, bottom_raw, bot_obs = extract_creature_toast_rows(hits)
            self.assertEqual(obs_rows, [], hits)
            self.assertIsNone(bot_obs, hits)
            self.assertTrue(bottom_raw, hits)

        # Bare manual-fishing toasts, explicit catch verbs, and shore/insect gains stay intact.
        kept_rows = (
            ([_FakeHit("小丑鱼 x1", 0.96, (70, 398, 120, 26))], ("fish", "小丑鱼")),
            ([_FakeHit("钓到了 巨骨舌鱼 x1", 0.96, (70, 398, 160, 26))], ("fish", "巨骨舌鱼")),
            ([_FakeHit("Caught Arapaima x1", 0.96, (70, 398, 180, 26))], ("fish", "巨骨舌鱼")),
            ([_FakeHit("获得了 草莓蟹 x1", 0.96, (70, 398, 160, 26))], ("shore", "草莓蟹")),
            ([_FakeHit("获得了 独角仙 x1", 0.96, (70, 398, 160, 26))], ("insect", "独角仙")),
        )
        for hits, expected in kept_rows:
            obs_rows, _, bot_obs = extract_creature_toast_rows(hits)
            self.assertEqual([(o.kind, o.name) for o in obs_rows], [expected], hits)
            self.assertIsNotNone(bot_obs, hits)

        # A real bare fish toast stacked alongside a transfer toast still records only the catch.
        mixed_obs, _, mixed_bot = extract_creature_toast_rows([
            _FakeHit("获得了 巨骨舌鱼 x1", 0.95, (70, 344, 160, 26)),
            _FakeHit("小丑鱼 x1", 0.96, (70, 398, 120, 26)),
        ])
        self.assertEqual([(o.kind, o.name) for o in mixed_obs], [("fish", "小丑鱼")])
        self.assertIsNotNone(mixed_bot)

    def test_coop_friend_toast_ignored_by_pixels_and_ocr_while_preserving_host_stack(self) -> None:
        from obsyc.agent.fishing_vision import is_friend_catch_toast
        from obsyc.agent.action.assist.harvest_vision import extract_creature_toast_rows

        # 1. Pixel detector distinguishes friend two-line layout from self layout & upward slide animation.
        self_frame = _make_toast_frame(text_variant=0, upper_row=False)
        friend_bottom_frame = _make_friend_toast_frame(text_variant=0, bottom_friend=True, upper_row=False)
        friend_upper_frame = _make_friend_toast_frame(
            text_variant=1, upper_row=True, upper_friend=True, bottom_friend=False
        )
        self.assertFalse(is_friend_catch_toast(self_frame, center_y=411))
        self.assertTrue(is_friend_catch_toast(friend_bottom_frame, center_y=411))
        self.assertTrue(is_friend_catch_toast(friend_upper_frame, center_y=355))
        self.assertFalse(is_friend_catch_toast(friend_upper_frame, center_y=411))

        # Upward-shifted self toast (no grey sub-line) must NOT false-positive.
        shifted_self = np.full((720, 1280, 3), 180, dtype=np.uint8)
        shifted_self[388:434, 66:260] = (45, 45, 45)
        for row in range(394, 410, 2):
            shifted_self[row, 72:160] = (244, 244, 244)
        self.assertFalse(is_friend_catch_toast(shifted_self, center_y=411))

        # 2. OCR two-line sub-line inside one slot filters friend harvest even at low sub-line confidence.
        obs_ocr, raw_ocr, bot_ocr = extract_creature_toast_rows([
            _FakeHit("草莓蟹", 0.96, (70, 393, 86, 17)),
            _FakeHit("AdminFriend", 0.45, (70, 416, 95, 11)),
        ])
        self.assertEqual(obs_ocr, [])
        self.assertTrue(raw_ocr.startswith("__friend__:"))
        self.assertIsNone(bot_ocr)

        # Horizontal split (`草莓蟹` + `x1`) on the same line must still count as host harvest.
        obs_split, _, bot_split = extract_creature_toast_rows([
            _FakeHit("草莓蟹", 0.96, (70, 401, 86, 20)),
            _FakeHit("x1", 0.91, (162, 403, 24, 16)),
        ])
        self.assertEqual([(o.kind, o.name) for o in obs_split], [("shore", "草莓蟹")])
        self.assertIsNotNone(bot_split)

        # 3. Interleaved stack: Host catches 草莓蟹 -> Friend catches 草莓蟹 -> Host catches 草莓蟹 again.
        #    Must record exactly 2 host catches (0 for friend) even if OCR misses the dim friend nickname.
        watcher = ResidentHarvestWatcher()
        rt = _FakeOcrRuntime()

        # t=1.0: Host catches 草莓蟹 (single bottom slot).
        rt.set_next([_FakeHit("草莓蟹", 0.96, (70, 401, 86, 20))])
        obs1 = watcher.observe_toast(rt, self_frame, 1.0)
        self.assertEqual([(o.kind, o.name) for o in obs1], [("shore", "草莓蟹")])

        # t=1.5: Friend catches 草莓蟹 -> pushes Host's 草莓蟹 to upper slot, Friend's 草莓蟹 in bottom slot.
        #        OCR intentionally omits the friend nickname to prove pixel layout guards it.
        mixed_friend_bottom = _make_friend_toast_frame(
            text_variant=0, upper_row=True, upper_friend=False, bottom_friend=True
        )
        rt.set_next([
            _FakeHit("草莓蟹", 0.95, (70, 345, 86, 20)),
            _FakeHit("草莓蟹", 0.96, (70, 393, 86, 17)),
        ])
        obs2 = watcher.observe_toast(rt, mixed_friend_bottom, 1.5)
        self.assertEqual(obs2, [])

        # t=2.2: Host catches 草莓蟹 again -> Friend's 草莓蟹 moves to upper slot, Host's new 草莓蟹 in bottom slot.
        rt.set_next([
            _FakeHit("草莓蟹", 0.95, (70, 337, 86, 17)),
            _FakeHit("草莓蟹", 0.96, (70, 401, 86, 20)),
        ])
        obs3 = watcher.observe_toast(rt, friend_upper_frame, 2.2)
        self.assertEqual([(o.kind, o.name) for o in obs3], [("shore", "草莓蟹")])

    def test_crop_and_non_creature_toasts_never_emit_creature_observations(self) -> None:
        from obsyc.agent.fishing_vision import extract_catch_info
        from obsyc.agent.action.assist.harvest_vision import extract_creature_toast_rows

        watcher = ResidentHarvestWatcher()
        rt = _FakeOcrRuntime()
        # Green (quality-1 crop -> observed_rarity=None), normal grey, purple, and gold badges.
        frames = [
            _make_toast_frame(badge_bgr=(90, 175, 85), text_variant=0),
            _make_toast_frame(badge_bgr=(198, 203, 203), text_variant=1),
            _make_toast_frame(badge_bgr=(200, 120, 190), text_variant=2),
            _make_toast_frame(badge_bgr=(60, 166, 207), text_variant=3),
        ]

        now = 100.0
        # 1. Issue #1271 regression: strawberry / pineapple / cactus / dishes / English non-creatures.
        non_creature_toasts = (
            "草莓 x1",
            "草莓×1",
            "草莓 +1",
            "草莓",
            "获得了 草莓 ×1",
            "菠萝 x1",
            "菠萝×1",
            "菠萝 +1",
            "菠萝",
            "鳳梨 ×1",
            "仙人掌 x1",
            "仙人掌×1",
            "仙人掌",
            "瘦小草莓 x1",
            "奇异草莓 x1",
            "梦幻果王草莓 x1",
            "丰硕菠萝 x1",
            "海胆龙虾汤 x1",
            "独角仙米面包 x1",
            "Sea Urchin Lobster Bisque x1",
            "Firefly Wall Light x1",
            "Regal Tang Island",
        )
        for idx, line in enumerate(non_creature_toasts):
            frame = frames[idx % len(frames)]
            rt.set_next([_FakeHit(line, 0.96, (70, 398, 160, 26))])
            now += 0.5
            obs = watcher.observe_toast(rt, frame, now)
            self.assertEqual(obs, [], f"non-creature toast {line!r} emitted {obs!r}")

        # 2. OCR-split non-creature rows must not fall back to matching embedded creature tokens.
        for parts in (
            [_FakeHit("海胆", 0.96, (70, 401, 48, 20)), _FakeHit("龙虾汤 x1", 0.95, (122, 401, 84, 20))],
            [_FakeHit("独角仙", 0.96, (70, 401, 64, 20)), _FakeHit("米面包 x1", 0.95, (138, 401, 84, 20))],
            [_FakeHit("草莓", 0.96, (70, 401, 48, 20)), _FakeHit("x1", 0.95, (122, 403, 24, 16))],
        ):
            obs_rows, _, bot_obs = extract_creature_toast_rows(parts, bottom_rarity="purple")
            self.assertEqual(obs_rows, [])
            self.assertIsNone(bot_obs)

        # Dialogue bubbles for first-time dishes containing creature names must not false-hit.
        self.assertIsNone(extract_creature_dialogue_info(["第一次获得了海胆龙虾汤！"]))
        self.assertIsNone(extract_creature_dialogue_info(["第一次获得了独角仙米面包！"]))

        # Active fishing toast extractor also rejects known non-creatures while keeping unlisted fish.
        for bad_line in ("碎贝壳 x1", "海胆龙虾汤 x1", "草莓 x1", "菠萝 x1", "仙人掌 x1"):
            self.assertIsNone(extract_catch_info([bad_line]).name, bad_line)
        self.assertEqual(extract_catch_info(["花鳉 ×1"]).name, "花鳉")

        # 3. Exhaustive observe_toast regression over ALL non-creature items in material_prices.json.
        mp_doc = json.loads((ROOT / "resource" / "data" / "material_prices.json").read_text(encoding="utf-8"))
        creature_categories = {"aquatic", "coastal", "terrestrial"}
        non_creature_materials = [
            str(item["name"]).strip()
            for item in mp_doc["items"]
            if item.get("category") not in creature_categories
            and str(item.get("name") or "").strip()
            and str(item.get("name") or "").strip() not in ALL_KNOWN_CREATURE_NAMES
        ]
        for idx, name in enumerate(non_creature_materials):
            frame = frames[idx % len(frames)]
            text = f"{name} x1" if idx % 2 == 0 else name
            rt.set_next([_FakeHit(text, 0.96, (70, 398, 160, 26))])
            now += 0.5
            obs = watcher.observe_toast(rt, frame, now)
            self.assertEqual(obs, [], f"material_prices non-creature {text!r} emitted {obs!r}")

        # 4. Positive cases: real creatures (including colliding substrings and genuine truncation) work.
        positive_cases = (
            ("草莓蟹 x1", frames[2], ("shore", "草莓蟹")),
            ("海菠萝 x1", frames[1], ("shore", "海菠萝")),
            ("海仙人掌 x1", frames[2], ("shore", "海仙人掌")),
            ("画海扇蛤 x1", frames[2], ("shore", "油画海扇蛤")),
            ("Strawberry Crab x1", frames[2], ("shore", "草莓蟹")),
            ("Sea Pineapple x1", frames[1], ("shore", "海菠萝")),
        )
        blank = _make_blank_frame()
        for line, frame, expected in positive_cases:
            # Reset toast presence between positive cases so identical frame signatures never skip OCR.
            now += 0.5
            watcher.observe_toast(rt, blank, now)
            now += 0.5
            watcher.observe_toast(rt, blank, now)
            rt.set_next([_FakeHit(line, 0.96, (70, 398, 180, 26))])
            now += 0.5
            obs = watcher.observe_toast(rt, frame, now)
            self.assertEqual([(o.kind, o.name) for o in obs], [expected], line)


class HarvestLedgerTests(unittest.TestCase):
    def test_beachcombing_splits_at_reset_and_retries_the_previous_day(self) -> None:
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp, patch(
            "obsyc.agent.harvest_stats.run_plan_id", return_value="queue"
        ):
            root = Path(tmp)
            start = datetime(2026, 12, 13, 5, 59, 59, tzinfo=timezone(timedelta(hours=8)))
            elapsed = 0.0
            tracker = HarvestSessionTracker(
                "shore", mode="beachcombing", root=root, meta={"obsyc_task_id": 42},
                clock=lambda: elapsed, now_dt=lambda: start + timedelta(seconds=elapsed),
            )
            _, first_sid = tracker.record_clamp_attempt()
            first = tracker.record_catch("椰子螺", session_id=first_sid)
            _, unconfirmed_sid = tracker.record_clamp_attempt()
            tracker.record_clamp_unconfirmed(session_id=unconfirmed_sid)
            elapsed = 2.0
            _, second_sid = tracker.record_clamp_attempt()
            with patch("obsyc.agent.harvest_stats.try_upsert_harvest_session", return_value=False):
                second = tracker.record_catch("海胆", session_id=second_sid)
            self.assertNotEqual(first[1], second[1])
            self.assertTrue(tracker.finish())
            doc = json.loads(harvest_stats_path(root, "default").read_text(encoding="utf-8"))
            days = doc["kinds"]["shore"]["days"]
            old = days["2026-12-12"]["sessions"][0]
            new = days["2026-12-13"]["sessions"][0]
            self.assertEqual(old["species"], {"椰子螺": 1})
            self.assertEqual(new["species"], {"海胆": 1})
            self.assertEqual(old["ended_at"], new["started_at"])
            self.assertEqual((old["meta"]["attempts"], new["meta"]["attempts"]), (2, 1))
            self.assertEqual((old["meta"]["unconfirmed"], new["meta"]["unconfirmed"]), (1, 0))
            for row, hour in [(old, "05"), (new, "06")]:
                self.assertEqual(row["duration_secs"], 1)
                self.assertEqual(row["status"], "completed")
                self.assertEqual(row["hourly"][hour]["catches"], 1)
                self.assertEqual(row["meta"]["obsyc_run_id"], "queue")
                self.assertEqual(row["meta"]["obsyc_task_id"], 42)

    def test_beachcombing_cross_day_clamp_conservation(self) -> None:
        from unittest.mock import patch

        start = datetime(2026, 12, 13, 5, 59, 59, tzinfo=timezone(timedelta(hours=8)))

        # 1. Cross-day success + showcase upgrade stays on the origin day.
        with tempfile.TemporaryDirectory() as tmp, patch(
            "obsyc.agent.harvest_stats.run_plan_id", return_value="queue"
        ):
            root = Path(tmp)
            elapsed = 0.0
            tracker = HarvestSessionTracker(
                "shore", mode="beachcombing", root=root, min_flush_interval_s=0.0,
                clock=lambda: elapsed, now_dt=lambda: start + timedelta(seconds=elapsed),
            )
            origin_day, origin_sid = tracker.record_clamp_attempt()
            self.assertEqual(origin_day, "2026-12-12")
            elapsed = 2.0  # 06:00:01 (new game day)
            catch_day, catch_sid = tracker.record_catch("椰子螺", session_id=origin_sid)
            self.assertEqual((catch_day, catch_sid), (origin_day, origin_sid))
            self.assertTrue(tracker.upgrade_recent_catch("椰子螺", is_radiant=True, is_new=True))
            self.assertTrue(tracker.finish())
            days = json.loads(harvest_stats_path(root, "default").read_text(encoding="utf-8"))["kinds"]["shore"]["days"]
            old = days["2026-12-12"]["sessions"][0]
            new = days["2026-12-13"]["sessions"][0]
            self.assertEqual((old["meta"]["attempts"], old["catches"], old["meta"].get("unconfirmed", 0)), (1, 1, 0))
            self.assertEqual((old["radiant_catches"], old["new_catches"]), (1, 1))
            self.assertEqual(old["hourly"]["05"]["catches"], 1)
            self.assertEqual((new["meta"]["attempts"], new["catches"], new["meta"].get("unconfirmed", 0)), (0, 0, 0))

        # 2. Cross-day timeout attributes unconfirmed to the origin day.
        with tempfile.TemporaryDirectory() as tmp, patch(
            "obsyc.agent.harvest_stats.run_plan_id", return_value="queue"
        ):
            root = Path(tmp)
            elapsed = 0.0
            tracker = HarvestSessionTracker(
                "shore", mode="beachcombing", root=root, min_flush_interval_s=0.0,
                clock=lambda: elapsed, now_dt=lambda: start + timedelta(seconds=elapsed),
            )
            origin_day, origin_sid = tracker.record_clamp_attempt()
            elapsed = 3.0  # 06:00:02 (> 2.8s timeout)
            unconfirmed_day, unconfirmed_sid = tracker.record_clamp_unconfirmed(session_id=origin_sid)
            self.assertEqual((unconfirmed_day, unconfirmed_sid), (origin_day, origin_sid))
            self.assertTrue(tracker.finish())
            days = json.loads(harvest_stats_path(root, "default").read_text(encoding="utf-8"))["kinds"]["shore"]["days"]
            old = days["2026-12-12"]["sessions"][0]
            new = days["2026-12-13"]["sessions"][0]
            self.assertEqual((old["meta"]["attempts"], old["catches"], old["meta"]["unconfirmed"]), (1, 0, 1))
            self.assertEqual((new["meta"]["attempts"], new["catches"], new["meta"]["unconfirmed"]), (0, 0, 0))

        # 3. Cross-day late dialogue recovery reopens origin unconfirmed and keeps the new day running.
        with tempfile.TemporaryDirectory() as tmp, patch(
            "obsyc.agent.harvest_stats.run_plan_id", return_value="queue"
        ):
            root = Path(tmp)
            elapsed = 0.0
            tracker = HarvestSessionTracker(
                "shore", mode="beachcombing", root=root, min_flush_interval_s=0.0,
                clock=lambda: elapsed, now_dt=lambda: start + timedelta(seconds=elapsed),
            )
            origin_day, origin_sid = tracker.record_clamp_attempt()
            elapsed = 3.0
            tracker.record_clamp_unconfirmed(session_id=origin_sid)
            # New day flushes a running session before the late dialogue arrives.
            elapsed = 5.0
            self.assertTrue(tracker.flush(force=True))
            elapsed = 10.0  # 06:00:09 (within 15s late window)
            tracker.reopen_clamp_unconfirmed(session_id=origin_sid)
            catch_day, catch_sid = tracker.record_catch("草莓蟹", is_new=True, session_id=origin_sid)
            self.assertEqual((catch_day, catch_sid), (origin_day, origin_sid))
            mid_days = json.loads(harvest_stats_path(root, "default").read_text(encoding="utf-8"))["kinds"]["shore"]["days"]
            self.assertEqual(mid_days["2026-12-13"]["sessions"][0]["status"], "running")
            self.assertTrue(tracker.finish())
            days = json.loads(harvest_stats_path(root, "default").read_text(encoding="utf-8"))["kinds"]["shore"]["days"]
            old = days["2026-12-12"]["sessions"][0]
            new = days["2026-12-13"]["sessions"][0]
            self.assertEqual((old["meta"]["attempts"], old["catches"], old["meta"]["unconfirmed"]), (1, 1, 0))
            self.assertEqual((old["species"], old["new_catches"]), ({"草莓蟹": 1}, 1))
            self.assertEqual((new["meta"]["attempts"], new["catches"], new["meta"]["unconfirmed"]), (0, 0, 0))

    def test_assist_fishing_catch_flushes_after_reel_is_counted_in_memory(self) -> None:
        from unittest.mock import patch

        from obsyc.agent.fishing_stats import FishingSessionTracker, stats_path
        from obsyc.agent.action.assist.harvest_ledgers import ResidentHarvestCoordinator

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            coord = ResidentHarvestCoordinator(harvest_stats_on=False, root=root)
            tracker = FishingSessionTracker("assist", root=root)
            coord.fishing_tracker = tracker
            coord.session_reels = 1
            tracker.record_catch("蓝唐王鱼", casts=1)

            with patch.object(tracker, "flush", wraps=tracker.flush) as flush:
                coord.record_assist_fishing_reel(used_background=False)
                flush.assert_not_called()
                coord.record_assist_fishing_catch(
                    _FakeOcrRuntime(),
                    probe_frame=None,
                    caught_name="金鱼",
                    rarity=None,
                    is_radiant=False,
                    is_new=False,
                    red_events=0,
                    used_background=False,
                    now=1.0,
                )
                flush.assert_called_once_with(force=True)

            doc = json.loads(stats_path(root).read_text(encoding="utf-8"))
            session = doc["days"][tracker.day_key]["sessions"][0]
            self.assertEqual(session["casts"], 2)
            self.assertEqual(session["catches"], 2)

    def test_assist_fishing_progress_is_flushed_without_another_catch(self) -> None:
        from obsyc.agent.fishing_stats import FishingSessionTracker, stats_path
        from obsyc.agent.action.assist.harvest_ledgers import ResidentHarvestCoordinator

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            coord = ResidentHarvestCoordinator(harvest_stats_on=False, root=root)
            tracker = FishingSessionTracker("assist", root=root)
            coord.fishing_tracker = tracker
            coord.session_reels = 1
            tracker.record_catch("蓝唐王鱼", casts=1)

            coord.record_assist_fishing_reel(used_background=True)
            doc = json.loads(stats_path(root).read_text(encoding="utf-8"))
            session = doc["days"][tracker.day_key]["sessions"][0]
            self.assertEqual(session["casts"], 1)

            coord.record_assist_fishing_uncaught_reel(
                _FakeOcrRuntime(),
                probe_frame=None,
                used_background=True,
                timed_out=True,
            )
            doc = json.loads(stats_path(root).read_text(encoding="utf-8"))
            session = doc["days"][tracker.day_key]["sessions"][0]
            self.assertEqual(session["casts"], 2)
            self.assertEqual(session["timeouts"], 1)

    def test_uncaught_reel_rolls_over_account_and_day_with_current_cast(self) -> None:
        from unittest.mock import patch

        from obsyc.agent.fishing_stats import FishingSessionTracker, stats_path
        from obsyc.agent.action.assist.harvest_ledgers import ResidentHarvestCoordinator

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old_key = "CN:100000001"
            new_key = "CN:200000002"
            coord = ResidentHarvestCoordinator(harvest_stats_on=False, root=root)
            tracker = FishingSessionTracker("assist", root=root, account_key=old_key)
            coord.fishing_tracker = tracker
            coord.account_resolver.confirm_account(old_key)
            coord.session_reels = 1
            tracker.record_catch("蓝唐王鱼", casts=1)

            coord.record_assist_fishing_reel(used_background=False)
            with (
                patch("obsyc.agent.action.assist.harvest_ledgers.server_day_key", return_value="2099-01-02"),
                patch.object(coord, "resolve_account_key", return_value=new_key),
            ):
                coord.record_assist_fishing_uncaught_reel(
                    _FakeOcrRuntime(),
                    probe_frame=_make_blank_frame(),
                    used_background=False,
                    timed_out=True,
                )

            old_doc = json.loads(stats_path(root, old_key).read_text(encoding="utf-8"))
            old_sessions = old_doc["days"][tracker.day_key]["sessions"]
            self.assertEqual(len(old_sessions), 1)
            self.assertEqual(old_sessions[0]["casts"], 1)

            current_tracker = coord.fishing_tracker
            self.assertIsNotNone(current_tracker)
            assert current_tracker is not None
            new_doc = json.loads(stats_path(root, new_key).read_text(encoding="utf-8"))
            new_sessions = new_doc["days"][current_tracker.day_key]["sessions"]
            self.assertEqual(len(new_sessions), 1)
            self.assertEqual(new_sessions[0]["casts"], 1)
            self.assertEqual(new_sessions[0]["timeouts"], 1)

    def test_tracker_records_upgrades_migrates_and_reconciles(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tz = timezone(timedelta(hours=8))
            t0 = datetime(2026, 12, 13, 12, 0, 0, tzinfo=tz)
            mono = [100.0]

            # Legacy default.json catch before UID is known.
            legacy_tracker = HarvestSessionTracker(
                "shore",
                root=root,
                min_flush_interval_s=0.0,
                clock=lambda: mono[0],
                now_dt=lambda: t0,
                account_key="default",
            )
            legacy_tracker.record_catch("椰子螺")
            mono[0] += 10.0
            legacy_tracker.upgrade_recent_catch("椰子螺", is_radiant=True, is_new=True)
            legacy_tracker.finish(status="completed")

            self.assertTrue(harvest_stats_path(root, "default").is_file())

            # Next session binds UID -> migrates default.json into CN:100000001.json.
            insect_tracker = HarvestSessionTracker(
                "insect",
                root=root,
                min_flush_interval_s=0.0,
                clock=lambda: mono[0],
                now_dt=lambda: t0 + timedelta(minutes=5),
                account_key="default",
            )
            self.assertTrue(insect_tracker.bind_account_key("CN:100000001"))
            insect_tracker.record_catch("独角仙")
            insect_tracker.finish(status="completed")

            self.assertFalse(harvest_stats_path(root, "default").is_file())
            cn_path = harvest_stats_path(root, "CN:100000001")
            self.assertTrue(cn_path.is_file())
            doc = json.loads(cn_path.read_text(encoding="utf-8"))

            shore = doc["kinds"]["shore"]
            self.assertEqual(shore["totals"]["total_catches"], 1)
            self.assertEqual(shore["totals"]["total_gold_rarity_catches"], 1)
            self.assertEqual(shore["totals"]["total_radiant_catches"], 1)
            self.assertEqual(shore["totals"]["total_new_catches"], 1)
            self.assertEqual(shore["totals"]["species"]["椰子螺"]["radiant_count"], 1)

            insect = doc["kinds"]["insect"]
            self.assertEqual(insect["totals"]["total_catches"], 1)
            self.assertEqual(insect["totals"]["total_purple_catches"], 1)

            # Stale running session gets marked interrupted when a new session upserts.
            upsert_harvest_session(
                kind="insect",
                session_id="insect-stale",
                started_at=(t0 + timedelta(minutes=10)).isoformat(timespec="seconds"),
                day_key="2026-12-13",
                catches=1,
                species={"步甲虫": 1},
                status="running",
                root=root,
                account_key="CN:100000001",
            )
            upsert_harvest_session(
                kind="insect",
                session_id="insect-fresh",
                started_at=(t0 + timedelta(minutes=20)).isoformat(timespec="seconds"),
                day_key="2026-12-13",
                catches=1,
                species={"萤火虫": 1},
                status="completed",
                root=root,
                account_key="CN:100000001",
            )
            reloaded = json.loads(cn_path.read_text(encoding="utf-8"))
            statuses = {
                s["session_id"]: s["status"]
                for s in reloaded["kinds"]["insect"]["days"]["2026-12-13"]["sessions"]
            }
            self.assertEqual(statuses["insect-stale"], "interrupted")
            self.assertEqual(statuses["insect-fresh"], "completed")

    def test_assist_harvest_stats_option_wired(self) -> None:
        exp_opts = json.loads((ROOT / "tasks" / "Exploration.json").read_text(encoding="utf-8"))
        exp_pipe = json.loads((ROOT / "resource" / "pipeline" / "exploration.json").read_text(encoding="utf-8"))
        self.assertIn("AssistHarvestStats", exp_opts["option"])
        self.assertEqual(exp_opts["option"]["AssistHarvestStats"]["default_case"], "Yes")
        self.assertIn("Obsyc_Assist_HarvestStats", exp_pipe)
        self.assertEqual(exp_pipe["Obsyc_Assist_HarvestStats"]["custom_action_param"], {"value": True})

    def test_try_detect_account_and_coordinator_use_uid_resolver(self) -> None:
        from obsyc.agent.action.assist.harvest_ledgers import ResidentHarvestCoordinator

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Seed a known 9-digit harvest ledger on disk.
            known_path = harvest_stats_path(root, "CN:100000001")
            known_path.parent.mkdir(parents=True, exist_ok=True)
            known_path.write_text("{}", encoding="utf-8")

            # HarvestSessionTracker.try_detect_account repairs truncated prefix via ResidentAccountResolver.
            rt_known = _FakeOcrRuntime([[_FakeHit("UID: 100000", 0.99, (1120, 697, 110, 18))]])
            tracker = HarvestSessionTracker("shore", root=root, min_flush_interval_s=0.0)
            self.assertEqual(tracker.try_detect_account(rt_known, frame=_make_blank_frame()), "CN:100000001")

            # On an empty directory, a single truncated <9-digit read is suppressed (stays default).
            empty_root = root / "empty"
            empty_root.mkdir()
            rt_short = _FakeOcrRuntime([[_FakeHit("UID: 999888", 0.99, (1120, 697, 110, 18))]])
            fresh_tracker = HarvestSessionTracker("insect", root=empty_root, min_flush_interval_s=0.0)
            self.assertEqual(fresh_tracker.try_detect_account(rt_short, frame=_make_blank_frame()), "default")

            # ResidentHarvestCoordinator uses the shared ResidentAccountResolver during passive toast capture.
            coord = ResidentHarvestCoordinator(harvest_stats_on=True, root=root)
            toast_img = _make_toast_frame(text_variant=0)
            rt_coord = _FakeOcrRuntime([
                [_FakeHit("草莓蟹 x1", 0.96, (70, 398, 120, 26))],  # toast OCR
                [_FakeHit("UID: 100000", 0.99, (1120, 697, 110, 18))],  # truncated UID OCR
            ])
            self.assertTrue(coord.observe_toast(rt_coord, toast_img, 1.0))
            self.assertEqual(coord.shore_catches, 1)
            self.assertIsNotNone(coord.shore_tracker)
            assert coord.shore_tracker is not None
            self.assertEqual(coord.shore_tracker.account_key, "CN:100000001")
            coord.finish_all()

    def test_multi_account_disabled_forces_default_in_harvest_and_coordinator(self) -> None:
        from obsyc.agent.fishing_stats import stats_path as fishing_stats_path
        from obsyc.agent.action.assist.harvest_ledgers import ResidentHarvestCoordinator

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = root / "config" / "mxu-Obsyc.json"
            cfg_path.parent.mkdir(parents=True, exist_ok=True)
            cfg_path.write_text(json.dumps({"settings": {"multiAccountStats": False}}), encoding="utf-8")

            rt = _FakeOcrRuntime([[_FakeHit("UID: 100000001", 0.99, (1120, 697, 130, 18))]])
            tracker = HarvestSessionTracker(
                "shore",
                root=root,
                min_flush_interval_s=0.0,
                account_key="CN:100000001",
            )
            self.assertEqual(tracker.account_key, "default")
            self.assertFalse(tracker.bind_account_key("CN:100000001"))
            self.assertEqual(tracker.try_detect_account(rt, frame=_make_blank_frame()), "default")
            self.assertEqual(rt.calls, [])

            # Coordinator skips UID OCR when disabled and writes both fishing & harvest into default.json.
            coord = ResidentHarvestCoordinator(harvest_stats_on=True, root=root)
            toast_img = _make_toast_frame(text_variant=0)
            rt_coord = _FakeOcrRuntime([
                [_FakeHit("草莓蟹 x1", 0.96, (70, 398, 120, 26))],  # toast OCR only; UID OCR must NOT fire
            ])
            self.assertTrue(coord.observe_toast(rt_coord, toast_img, 1.0))
            self.assertEqual(len(rt_coord.calls), 1)
            assert coord.shore_tracker is not None
            self.assertEqual(coord.shore_tracker.account_key, "default")

            rt_fish = _FakeOcrRuntime([[_FakeHit("UID: 100000001", 0.99, (1120, 697, 130, 18))]])
            coord.record_assist_fishing_reel(used_background=False)
            coord.record_assist_fishing_catch(
                rt_fish,
                probe_frame=_make_blank_frame(),
                caught_name="沙丁鱼",
                rarity="normal",
                is_radiant=False,
                is_new=False,
                red_events=0,
                used_background=False,
                now=2.0,
            )
            self.assertEqual(rt_fish.calls, [])
            assert coord.fishing_tracker is not None
            self.assertEqual(coord.fishing_tracker.account_key, "default")
            coord.finish_all()

            self.assertTrue(harvest_stats_path(root, "default").is_file())
            self.assertTrue(fishing_stats_path(root, "default").is_file())
            self.assertFalse(harvest_stats_path(root, "CN:100000001").exists())
            self.assertFalse(fishing_stats_path(root, "CN:100000001").exists())

            # Runtime toggle from True -> False splits active CN:* trackers cleanly into default.json.
            cfg_path.write_text(json.dumps({"settings": {"multiAccountStats": True}}), encoding="utf-8")
            coord_switch = ResidentHarvestCoordinator(harvest_stats_on=True, root=root)
            rt_on = _FakeOcrRuntime([[_FakeHit("UID: 100000001", 0.99, (1120, 697, 130, 18))]])
            coord_switch.record_assist_fishing_reel(used_background=False)
            coord_switch.record_assist_fishing_catch(
                rt_on,
                probe_frame=_make_blank_frame(),
                caught_name="沙丁鱼",
                rarity="normal",
                is_radiant=False,
                is_new=False,
                red_events=0,
                used_background=False,
                now=10.0,
            )
            assert coord_switch.fishing_tracker is not None
            self.assertEqual(coord_switch.fishing_tracker.account_key, "CN:100000001")

            cfg_path.write_text(json.dumps({"settings": {"multiAccountStats": False}}), encoding="utf-8")
            rt_off = _FakeOcrRuntime([[_FakeHit("UID: 100000001", 0.99, (1120, 697, 130, 18))]])
            coord_switch.record_assist_fishing_reel(used_background=False)
            coord_switch.record_assist_fishing_catch(
                rt_off,
                probe_frame=_make_blank_frame(),
                caught_name="红衫鱼",
                rarity="normal",
                is_radiant=False,
                is_new=False,
                red_events=0,
                used_background=False,
                now=15.0,
            )
            self.assertEqual(rt_off.calls, [])
            assert coord_switch.fishing_tracker is not None
            self.assertEqual(coord_switch.fishing_tracker.account_key, "default")
            self.assertIsNone(coord_switch.account_resolver.resolve(None))

            # Re-enabling without a fresh frame must not leak the pre-disable cached UID.
            cfg_path.write_text(json.dumps({"settings": {"multiAccountStats": True}}), encoding="utf-8")
            self.assertIsNone(coord_switch.resolve_account_key(rt_off, None))
            coord_switch.finish_all()

            cn_doc = json.loads(fishing_stats_path(root, "CN:100000001").read_text(encoding="utf-8"))
            cn_sessions = [
                sess
                for day in cn_doc["days"].values()
                for sess in day.get("sessions", [])
            ]
            self.assertTrue(any(s.get("stop_reason") == "关闭多账号统计" for s in cn_sessions))


if __name__ == "__main__":
    unittest.main()

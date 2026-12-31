"""Offline unit tests for Glenn's Goods daily fish record loading, planner, and action safety."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from obsyc.agent import fishing_stats as fs
from obsyc.agent.action import glenn_sell as gs_action
from obsyc.agent.daily.clock import server_day_key
from obsyc.agent.game_view import DisplayProfile, GameViewport
from obsyc.agent.glenn_sell_plan import (
    GlennSellConfig,
    GlennSellPlanner,
    QuotaMode,
    SkipReason,
    SlotObservation,
    reconcile_stock_count,
)
from obsyc.agent.glenn_sell_vision import DetailBubbleInfo, FORBIDDEN_SELL_BUTTON_ROI, GridSlot


class TodayFishingRecordTests(unittest.TestCase):
    def test_load_today_record_with_radiant_fish(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            day = "2026-12-17"
            ok = fs.upsert_fishing_session(
                session_id="sess-1",
                mode="coastal",
                started_at="2026-12-17T08:00:00+08:00",
                day_key=day,
                casts=20,
                catches=10,
                radiant_catches=1,
                new_catches=1,
                status="completed",
                fish={"花鮨": 6, "黑带软棘鱼": 3},
                radiant_fish={"花鮨": 1},
                root=root,
                account_key="CN:123456789",
            )
            self.assertTrue(ok)

            ledger_path = fs.stats_path(root, "CN:123456789")
            before_bytes = ledger_path.read_bytes()
            doc = json.loads(before_bytes.decode("utf-8"))
            self.assertEqual(doc["schema_version"], fs.SCHEMA_VERSION)

            record = fs.load_today_fishing_record(
                account_key="CN:123456789",
                day_key=day,
                root=root,
            )
            self.assertEqual(record.day_key, day)
            self.assertEqual(record.account_key, "CN:123456789")
            self.assertEqual(record.fish, {"花鮨": 6, "黑带软棘鱼": 3})
            self.assertEqual(record.radiant_fish, {"花鮨": 1})
            self.assertEqual(record.non_radiant_fish, {"花鮨": 5, "黑带软棘鱼": 3})
            self.assertEqual(record.unidentified_catches, 1)
            self.assertEqual(record.session_count, 1)
            self.assertTrue(record.has_records)
            # Read-only guarantee: file untouched
            self.assertEqual(ledger_path.read_bytes(), before_bytes)

    def test_backward_compatible_with_legacy_ledger_without_radiant_fish(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            day = "2026-12-17"
            path = fs.stats_path(root, "default")
            path.parent.mkdir(parents=True, exist_ok=True)
            legacy = {
                "schema_version": 1,
                "account_key": "default",
                "days": {
                    day: {
                        "summary": {"sessions": 1, "unidentified_catches": 0},
                        "fish": {"草鱼": 4},
                        "sessions": [{"session_id": "old", "fish": {"草鱼": 4}}],
                    }
                },
            }
            path.write_text(json.dumps(legacy, ensure_ascii=False), encoding="utf-8")

            record = fs.load_today_fishing_record(day_key=day, root=root)
            self.assertEqual(record.fish, {"草鱼": 4})
            self.assertEqual(record.radiant_fish, {})
            self.assertEqual(record.non_radiant_fish, {"草鱼": 4})
            self.assertEqual(record.session_count, 1)

    def test_missing_ledger_or_day_returns_empty_record(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            record = fs.load_today_fishing_record(
                account_key="CN:999999999",
                day_key="2026-12-17",
                root=Path(tmp),
            )
            self.assertFalse(record.has_records)
            self.assertEqual(record.fish, {})
            self.assertEqual(record.non_radiant_fish, {})
            self.assertEqual(record.session_count, 0)

    def test_partial_radiant_breakdown_combines_evidence_once_per_species(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            day = "2026-12-17"
            path = fs.stats_path(root, "default")
            path.parent.mkdir(parents=True)
            # Legacy owner/scope are absent. The day is missing one species,
            # while grass carp and 草鱼 name the same catches in both sources.
            ledger = {"schema_version": 1, "days": {day: {
                "summary": {"sessions": "broken", "unidentified_catches": []},
                "fish": {"草鱼": 3, "grass carp": 1, "花鮨": 2, "": 5, "坏数据": True},
                "radiant_fish": {"草鱼": 1},
                "sessions": [
                    {"radiant_fish": {"grass carp": 1, "花鮨": 1}},
                    {"radiant_fish": {"花鮨": 1}},
                ],
            }}}
            original = json.dumps(ledger).encode()
            path.write_bytes(original)
            record = fs.load_today_fishing_record(day_key=day, root=root)
            self.assertEqual(record.fish, {"草鱼": 3, "grass carp": 1, "花鮨": 2})
            self.assertEqual(record.session_count, 2)
            self.assertEqual(record.unidentified_catches, 0)
            self.assertEqual(record.radiant_fish, {"草鱼": 1, "花鮨": 2})
            self.assertEqual(record.total_non_radiant, 3)
            self.assertEqual(GlennSellPlanner(record).initial_quota, {"草鱼": 3})
            self.assertEqual(path.read_bytes(), original)

    def test_foreign_or_unreadable_ledgers_never_supply_a_quota(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            owner = "CN:123456789"
            day = "2026-12-17"
            path = fs.stats_path(root, owner)
            path.parent.mkdir(parents=True)
            base = {"schema_version": 1, "days": {day: {"fish": {"花鮨": 5}}}}
            for mismatch in (
                {"account_key": "CN:987654321"},
                {"scope": "harvest_stats"},
                {"schema_version": 2},
                {"days": {"2026-12-16": {"fish": {"花鮨": 5}}}},
                {"days": {day: []}},
            ):
                with self.subTest(mismatch=mismatch):
                    original = json.dumps({**base, **mismatch}).encode()
                    path.write_bytes(original)
                    record = fs.load_today_fishing_record(owner, day, root)
                    self.assertFalse(record.has_records)
                    self.assertEqual(record.total_non_radiant, 0)
                    self.assertEqual(GlennSellPlanner(record).initial_quota, {})
                    self.assertEqual(path.read_bytes(), original)

    def test_06_00_game_day_rollover_boundary(self) -> None:
        tz8 = timezone(timedelta(hours=8))
        before_reset = datetime(2026, 12, 17, 5, 59, 59, tzinfo=tz8)
        at_reset = datetime(2026, 12, 17, 6, 0, 0, tzinfo=tz8)
        self.assertEqual(server_day_key(before_reset), "2026-12-16")
        self.assertEqual(server_day_key(at_reset), "2026-12-17")


class GlennSellPlannerTests(unittest.TestCase):
    def _make_record(
        self,
        fish: dict[str, int],
        radiant: dict[str, int] | None = None,
    ) -> fs.TodayFishingRecord:
        rad = radiant or {}
        non_rad = {k: max(0, v - rad.get(k, 0)) for k, v in fish.items()}
        non_rad = {k: v for k, v in non_rad.items() if v > 0}
        return fs.TodayFishingRecord(
            day_key="2026-12-17",
            account_key="CN:123456789",
            fish=dict(fish),
            radiant_fish=dict(rad),
            non_radiant_fish=non_rad,
            unidentified_catches=0,
            session_count=1,
        )

    def test_sellable_fish_excludes_nonpositive_and_radiant_counts(self) -> None:
        record = self._make_record({"花鮨": 5, "草鱼": 2}, {"花鮨": 1, "草鱼": 2})
        record.non_radiant_fish.update({"a": 0, "b": -1})
        self.assertEqual(dict(record.sellable_fish()), {"花鮨": 4})
        self.assertEqual(GlennSellPlanner(record).initial_quota, {"花鮨": 4})

    def test_only_radiant_or_invalid_counts_mean_no_work(self) -> None:
        record = self._make_record({"花鮨": 2}, {"花鮨": 2})
        record.non_radiant_fish.update({"草鱼": -1, "花鮨": 0, "  ": 4})
        self.assertFalse(record.has_records)
        self.assertEqual(record.total_non_radiant, 0)
        self.assertEqual(GlennSellPlanner(record).initial_quota, {})

    def test_auto_confirm_sell_is_hard_locked_false(self) -> None:
        with self.assertRaises(ValueError):
            GlennSellConfig(auto_confirm_sell=True)
        cfg = GlennSellConfig.from_params({"auto_confirm_sell": True, "reserve_count": 2})
        self.assertFalse(cfg.auto_confirm_sell)
        self.assertEqual(cfg.reserve_count, 2)

    def test_today_quota_and_per_star_reservation(self) -> None:
        # Caught 5 花鮨 (1 radiant => 4 non-radiant quota)
        rec = self._make_record({"花鮨": 5}, radiant={"花鮨": 1})
        planner = GlennSellPlanner(
            rec,
            GlennSellConfig(quota_mode=QuotaMode.TODAY_QUOTA, reserve_count=1),
        )

        # 3-star slot with stock=1 -> reserved (1 - 1 = 0)
        d3 = planner.evaluate_and_commit(
            SlotObservation(name="花鮨", category="水生生物·海鱼", stars=3, stock=1)
        )
        self.assertEqual(d3.action, "SKIP")
        self.assertEqual(d3.reason, SkipReason.RESERVE_LIMIT)

        # 2-star slot with stock=3 -> sellable=2, quota=4 -> select 2 (leaves 1 in 2-star, rem=2)
        d2 = planner.evaluate_and_commit(
            SlotObservation(name="花鮨", category="水生生物·海鱼", stars=2, stock=3)
        )
        self.assertEqual(d2.action, "SELECT")
        self.assertEqual(d2.target_qty, 2)
        self.assertEqual(planner.remaining_quota["花鮨"], 2)

        # 1-star slot with stock=14 -> sellable=13, quota=2 -> select 2 (rem=0)
        d1 = planner.evaluate_and_commit(
            SlotObservation(name="花鮨", category="水生生物·海鱼", stars=1, stock=14)
        )
        self.assertEqual(d1.action, "SELECT")
        self.assertEqual(d1.target_qty, 2)
        self.assertEqual(planner.remaining_quota["花鮨"], 0)

        # Another 1-star slot -> quota exhausted
        d_extra = planner.evaluate_and_commit(
            SlotObservation(name="花鮨", category="水生生物·海鱼", stars=1, stock=5)
        )
        self.assertEqual(d_extra.action, "SKIP")
        self.assertEqual(d_extra.reason, SkipReason.QUOTA_EXHAUSTED)

    def test_unlimited_mode_ignores_today_count_cap_but_keeps_reserve(self) -> None:
        rec = self._make_record({"花鮨": 2})
        planner = GlennSellPlanner(
            rec,
            GlennSellConfig(quota_mode=QuotaMode.UNLIMITED, reserve_count=1),
        )
        d1 = planner.evaluate_and_commit(
            SlotObservation(name="花鮨", category="水生生物·海鱼", stars=1, stock=14)
        )
        d2 = planner.evaluate_and_commit(
            SlotObservation(name="花鮨", category="水生生物·海鱼", stars=2, stock=4)
        )
        self.assertEqual((d1.action, d1.target_qty), ("SELECT", 13))
        self.assertEqual((d2.action, d2.target_qty), ("SELECT", 3))

        # Fish not caught today is still skipped even in unlimited mode
        d_other = planner.evaluate_and_commit(
            SlotObservation(name="黑带软棘鱼", category="水生生物·海鱼", stars=1, stock=5)
        )
        self.assertEqual(d_other.action, "SKIP")
        self.assertEqual(d_other.reason, SkipReason.NOT_CAUGHT_TODAY)

    def test_per_slot_independent_reserve_invariant_for_duplicate_species_star_slots(self) -> None:
        # Even if the same (species, stars) appears in multiple slots (e.g. normal stack x5
        # plus an independent slot x1 or x3 whose radiant tag was not recognized), each slot
        # independently keeps `reserve_count` and is never emptied.
        rec = self._make_record({"花鮨": 20})
        for mode in (QuotaMode.TODAY_QUOTA, QuotaMode.UNLIMITED):
            with self.subTest(mode=mode):
                planner = GlennSellPlanner(
                    rec,
                    GlennSellConfig(quota_mode=mode, reserve_count=1),
                )
                d_normal = planner.evaluate_and_commit(
                    SlotObservation(name="花鮨", category="水生生物·海鱼", stars=1, stock=5)
                )
                d_single = planner.evaluate_and_commit(
                    SlotObservation(name="花鮨", category="水生生物·海鱼", stars=1, stock=1)
                )
                d_second_stack = planner.evaluate_and_commit(
                    SlotObservation(name="花鮨", category="水生生物·海鱼", stars=1, stock=3)
                )
                self.assertEqual((d_normal.action, d_normal.target_qty), ("SELECT", 4))
                self.assertEqual((d_single.action, d_single.reason), ("SKIP", SkipReason.RESERVE_LIMIT))
                self.assertEqual((d_second_stack.action, d_second_stack.target_qty), ("SELECT", 2))
                # Total selected is 4 + 2 = 6; both multi-fish slots retain 1, single-fish slot retains 1.
                self.assertEqual(planner.selected_total_qty, 6)

    def test_fail_closed_filters(self) -> None:
        rec = self._make_record({"花鮨": 10, "彩虹鱥": 5})
        planner = GlennSellPlanner(rec, GlennSellConfig())

        cases = [
            (
                SlotObservation(name="彩虹鱊", category="水生生物·河鱼", stars=1, stock=3, is_undonated=True),
                SkipReason.UNDONATED,
            ),
            (
                SlotObservation(name="花鮨", category="水生生物·海鱼", stars=1, stock=3, is_radiant=True),
                SkipReason.RADIANT,
            ),
            (
                SlotObservation(name="花鮨", category="陆生生物·昆虫", stars=1, stock=3),
                SkipReason.NOT_AQUATIC,
            ),
            (
                SlotObservation(name="未知怪鱼", category="水生生物·海鱼", stars=1, stock=3),
                SkipReason.UNKNOWN_SPECIES,
            ),
            (
                SlotObservation(name="花鮨", category="水生生物·海鱼", stars=None, stock=3),
                SkipReason.INVALID_STARS,
            ),
            (
                SlotObservation(name="花鮨", category="水生生物·海鱼", stars=1, stock=14, tile_stock=12),
                SkipReason.STOCK_MISMATCH,
            ),
            (
                SlotObservation(name="花鮨", category="水生生物·海鱼", stars=1, stock=3, confidence_ok=False),
                SkipReason.LOW_CONFIDENCE,
            ),
        ]
        for obs, expected_reason in cases:
            with self.subTest(expected=expected_reason):
                dec = planner.evaluate_and_commit(obs)
                self.assertEqual(dec.action, "SKIP")
                self.assertEqual(dec.reason, expected_reason)

    def test_reconcile_stock_count(self) -> None:
        self.assertEqual(reconcile_stock_count(None, 14), (14, True))
        self.assertEqual(reconcile_stock_count(14, 14), (14, True))
        self.assertEqual(reconcile_stock_count(12, 14), (None, False))
        self.assertEqual(reconcile_stock_count(1, 0), (None, False))
        self.assertEqual(reconcile_stock_count(None, None), (None, False))

    def test_evaluate_does_not_leak_quota_before_commit(self) -> None:
        rec = self._make_record({"花鮨": 3})
        planner = GlennSellPlanner(rec, GlennSellConfig())
        dec = planner.evaluate(
            SlotObservation(name="花鮨", category="水生生物·海鱼", stars=1, stock=10)
        )
        self.assertEqual((dec.action, dec.target_qty), ("SELECT", 3))
        # Simulate UI adjust OCR failure -> do not commit
        planner.record_skip(SkipReason.QUANTITY_VERIFY_FAILED)
        self.assertEqual(planner.remaining_quota["花鮨"], 3)
        self.assertEqual(planner.selected_slots, 0)

    def test_all_species_clearance_mode_ignores_today_record_and_enforces_per_slot_min_reserve_1(self) -> None:
        # Empty today record: ALL_SPECIES still has pending work and selects any known fish
        empty_rec = self._make_record({})
        cfg_zero = GlennSellConfig.from_params({"quota_mode": "all_species", "reserve_count": 0})
        self.assertEqual(cfg_zero.quota_mode, QuotaMode.ALL_SPECIES)
        self.assertEqual(cfg_zero.effective_reserve_count, 1)

        planner = GlennSellPlanner(empty_rec, cfg_zero)
        self.assertTrue(planner.has_pending_work)

        # Single-fish slot (stock=1) must be skipped (per-slot reserve >= 1)
        d_single = planner.evaluate_and_commit(
            SlotObservation(name="黑带软棘鱼", category="水生生物·海鱼", stars=3, stock=1)
        )
        self.assertEqual((d_single.action, d_single.reason), ("SKIP", SkipReason.RESERVE_LIMIT))

        # Multi-fish slots of different species/stars each independently keep 1
        d_a = planner.evaluate_and_commit(
            SlotObservation(name="花鮨", category="水生生物·海鱼", stars=1, stock=14)
        )
        d_b = planner.evaluate_and_commit(
            SlotObservation(name="花鮨", category="水生生物·海鱼", stars=1, stock=3)
        )
        d_c = planner.evaluate_and_commit(
            SlotObservation(name="草鱼", category="水生生物·河鱼", stars=2, stock=5)
        )
        self.assertEqual((d_a.action, d_a.target_qty), ("SELECT", 13))
        self.assertEqual((d_b.action, d_b.target_qty), ("SELECT", 2))
        self.assertEqual((d_c.action, d_c.target_qty), ("SELECT", 4))

        # Safety filters still apply in ALL_SPECIES mode
        d_undonated = planner.evaluate_and_commit(
            SlotObservation(name="彩虹鱥", category="水生生物·河鱼", stars=1, stock=5, is_undonated=True)
        )
        d_radiant = planner.evaluate_and_commit(
            SlotObservation(name="花鮨", category="水生生物·海鱼", stars=2, stock=4, is_radiant=True)
        )
        d_insect = planner.evaluate_and_commit(
            SlotObservation(name="花鮨", category="陆生生物·昆虫", stars=1, stock=4)
        )
        self.assertEqual((d_undonated.action, d_undonated.reason), ("SKIP", SkipReason.UNDONATED))
        self.assertEqual((d_radiant.action, d_radiant.reason), ("SKIP", SkipReason.RADIANT))
        self.assertEqual((d_insect.action, d_insect.reason), ("SKIP", SkipReason.NOT_AQUATIC))

        # Higher reserve_count (e.g. 2) is honored
        planner_r2 = GlennSellPlanner(
            empty_rec,
            GlennSellConfig(quota_mode=QuotaMode.ALL_SPECIES, reserve_count=2),
        )
        d_r2_skip = planner_r2.evaluate_and_commit(
            SlotObservation(name="草鱼", category="水生生物·河鱼", stars=1, stock=2)
        )
        d_r2_sel = planner_r2.evaluate_and_commit(
            SlotObservation(name="草鱼", category="水生生物·河鱼", stars=1, stock=6)
        )
        self.assertEqual((d_r2_skip.action, d_r2_skip.reason), ("SKIP", SkipReason.RESERVE_LIMIT))
        self.assertEqual((d_r2_sel.action, d_r2_sel.target_qty), ("SELECT", 4))

    def test_note_preselected_quota_and_summary_warning(self) -> None:
        rec = self._make_record({"花鮨": 5})
        planner = GlennSellPlanner(rec, GlennSellConfig(quota_mode=QuotaMode.TODAY_QUOTA))
        planner.note_preselected_quota("花鮨", 3)
        self.assertEqual(planner.remaining_quota["花鮨"], 2)
        planner.record_skip(SkipReason.ALREADY_SELECTED)
        text = planner.summary().format_zh()
        self.assertIn("已手动预选", text)


class GlennSellActionSafetyTests(unittest.TestCase):
    def test_safe_click_blocks_forbidden_sell_button_roi(self) -> None:
        class _DummyRuntime:
            def __init__(self) -> None:
                self.clicks: list[tuple[int, int]] = []

            def click(self, x: int, y: int, *, post_delay: float = 0.35) -> bool:
                del post_delay
                self.clicks.append((x, y))
                return True

        rt = _DummyRuntime()
        fx, fy, fw, fh = FORBIDDEN_SELL_BUTTON_ROI
        with self.assertRaises(RuntimeError):
            gs_action._safe_click(rt, fx + fw // 2, fy + fh // 2)
        self.assertEqual(rt.clicks, [])

    def test_action_exits_cleanly_when_no_today_records(self) -> None:
        class _EmptyRuntime:
            stopped = False

            def __init__(self) -> None:
                self.logs: list[str] = []
                self.clicks: list[tuple[int, int]] = []

            def capture(self):
                return np.zeros((720, 1280, 3), dtype=np.uint8)

            def ocr(self, *, roi, frame=None):
                del roi, frame
                return []

            def log(self, text: str, *, detail: bool = False) -> None:
                del detail
                self.logs.append(text)

            def click(self, x: int, y: int, *, post_delay: float = 0.35) -> bool:
                del post_delay
                self.clicks.append((x, y))
                return True

        with tempfile.TemporaryDirectory() as tmp:
            rt = _EmptyRuntime()
            with (
                patch.object(gs_action, "is_multi_account_stats_enabled", return_value=False),
                patch.object(gs_action, "is_glenn_sell_screen", return_value=True),
            ):
                result = gs_action.run_glenn_auto_select_daily_fish(rt, {}, root=Path(tmp))
            self.assertTrue(result.succeeded)
            self.assertEqual(result.stop_reason, "no_today_records")
            self.assertEqual(rt.clicks, [])

    def test_scroll_grid_page_prefers_scroll_in_place_and_falls_back_to_scroll_then_swipe(self) -> None:
        frame_a = np.full((720, 1280, 3), 40, dtype=np.uint8)
        frame_b = np.full((720, 1280, 3), 210, dtype=np.uint8)

        class _FakeScrollRuntime:
            stopped = False

            def __init__(self, *, move_on: str | None) -> None:
                self.move_on = move_on
                self.current = frame_a
                self.calls: list[str] = []

            def scroll_in_place(self, x: int, y: int, *, dy: int, steps: int) -> bool:
                del x, y, dy, steps
                self.calls.append("scroll_in_place")
                if self.move_on == "scroll_in_place":
                    self.current = frame_b
                    return True
                return self.move_on != "scroll_in_place_false"

            def sleep(self, seconds: float) -> None:
                self.calls.append(f"sleep:{seconds}")

            def scroll(self, x: int, y: int, *, dy: int, steps: int, post_delay: float = 0.25) -> bool:
                del x, y, dy, steps, post_delay
                self.calls.append("scroll")
                if self.move_on == "scroll":
                    self.current = frame_b
                return True

            def swipe(
                self,
                x1: int,
                y1: int,
                x2: int,
                y2: int,
                *,
                duration_ms: int = 160,
                end_hold_ms: int = 300,
                post_delay: float = 0.35,
            ) -> bool:
                del x1, y1, x2, y2, duration_ms, end_hold_ms, post_delay
                self.calls.append("swipe")
                if self.move_on == "swipe":
                    self.current = frame_b
                return True

            def capture(self):
                return self.current

        # 1. scroll_in_place moves the grid -> stops immediately without calling scroll/swipe
        rt1 = _FakeScrollRuntime(move_on="scroll_in_place")
        next_f, moved = gs_action._scroll_grid_page(rt1, frame_a)
        self.assertTrue(moved)
        self.assertIs(next_f, frame_b)
        self.assertEqual(rt1.calls, ["scroll_in_place", "sleep:0.45"])

        # 2. scroll_in_place does not move -> falls back to scroll
        rt2 = _FakeScrollRuntime(move_on="scroll")
        next_f, moved = gs_action._scroll_grid_page(rt2, frame_a)
        self.assertTrue(moved)
        self.assertIs(next_f, frame_b)
        self.assertEqual(rt2.calls, ["scroll_in_place", "sleep:0.45", "scroll"])

        # 3. scroll_in_place & scroll do not move -> falls back to swipe
        rt3 = _FakeScrollRuntime(move_on="swipe")
        next_f, moved = gs_action._scroll_grid_page(rt3, frame_a)
        self.assertTrue(moved)
        self.assertIs(next_f, frame_b)
        self.assertEqual(rt3.calls, ["scroll_in_place", "sleep:0.45", "scroll", "swipe"])

        # 4. Nothing moves (hit bottom) -> returns moved=False
        rt4 = _FakeScrollRuntime(move_on=None)
        _, moved = gs_action._scroll_grid_page(rt4, frame_a)
        self.assertFalse(moved)
        self.assertEqual(rt4.calls, ["scroll_in_place", "sleep:0.45", "scroll", "swipe"])

    def test_post_row_signature_dedup_covers_selected_state_change(self) -> None:
        from obsyc.agent.glenn_sell_vision import GridSlot

        def _make_slot(col: int, cx: int, cy: int) -> GridSlot:
            return GridSlot(
                row=0,
                col=col,
                cx=cx,
                cy=cy,
                score=0.95,
                has_undonated_warn=False,
                is_selected=False,
                has_stack_number_hint=False,
                cancel_btn_xy=(cx + 15, cy - 22),
                stack_count_roi=(cx + 2, cy + 8, 34, 26),
                selected_badge_roi=(cx - 28, cy - 36, 38, 26),
            )

        row_slots = [_make_slot(i, 920 + i * 70, 200) for i in range(4)]
        before_frame = np.full((720, 1280, 3), 120, dtype=np.uint8)
        after_frame = before_frame.copy()
        # Simulate one slot in the row becoming selected (brighter highlight inside its tile)
        after_frame[182:218, 972:1008] = 240

        seen_rows = [gs_action._row_signature(before_frame, row_slots)]
        # Before recording post-row signature, the mutated row looks unseen
        post_sig = gs_action._row_signature(after_frame, row_slots)
        self.assertFalse(gs_action._row_already_seen(post_sig, seen_rows))
        # After appending post-row signature (as done in run_glenn_auto_select_daily_fish),
        # both pre-selection and post-selection appearances are recognized as already seen
        seen_rows.append(post_sig)
        self.assertTrue(gs_action._row_already_seen(gs_action._row_signature(before_frame, row_slots), seen_rows))
        self.assertTrue(gs_action._row_already_seen(gs_action._row_signature(after_frame, row_slots), seen_rows))

    def test_adjust_quantity_jumps_slider_min_then_fine_tunes_or_falls_back(self) -> None:
        from unittest.mock import patch
        from obsyc.agent.glenn_sell_vision import BUBBLE_SLIDER_MIN_XY, GridSlot, SLIDER_MINUS_XY, SLIDER_PLUS_XY

        slot = GridSlot(
            row=0,
            col=0,
            cx=920,
            cy=200,
            score=0.95,
            has_undonated_warn=False,
            is_selected=True,
            has_stack_number_hint=True,
            cancel_btn_xy=(935, 178),
            stack_count_roi=(922, 208, 34, 26),
            selected_badge_roi=(892, 164, 38, 26),
        )

        class _QtyRuntime:
            stopped = False

            def __init__(self, initial: int, *, slider_works: bool) -> None:
                self.qty = initial
                self.slider_works = slider_works
                self.clicks: list[tuple[int, int]] = []

            def click(self, x: int, y: int, *, post_delay: float = 0.25) -> bool:
                del post_delay
                self.clicks.append((x, y))
                if (x, y) == BUBBLE_SLIDER_MIN_XY:
                    if self.slider_works:
                        self.qty = 1
                elif (x, y) == SLIDER_MINUS_XY:
                    self.qty = max(1, self.qty - 1)
                elif (x, y) == SLIDER_PLUS_XY:
                    self.qty += 1
                return True

            def capture(self):
                return np.zeros((720, 1280, 3), dtype=np.uint8)

        # 1. Large gap (30 -> 3): clicks slider min once (jumps to 1), then 2 `+` clicks
        rt_jump = _QtyRuntime(30, slider_works=True)
        with patch.object(gs_action, "read_selected_quantity", side_effect=lambda rt, _f, _s: rt.qty):
            ok = gs_action._adjust_quantity_to_target(
                rt_jump,
                slot,
                initial_qty=30,
                target_qty=3,
                minus_xy=SLIDER_MINUS_XY,
                plus_xy=SLIDER_PLUS_XY,
                slider_min_xy=BUBBLE_SLIDER_MIN_XY,
            )
        self.assertTrue(ok)
        self.assertEqual(rt_jump.qty, 3)
        self.assertEqual(rt_jump.clicks, [BUBBLE_SLIDER_MIN_XY, SLIDER_PLUS_XY, SLIDER_PLUS_XY])

        # 2. Slider click has no effect (99 -> 1): falls back cleanly to `-` stepping and converges
        rt_fb = _QtyRuntime(99, slider_works=False)
        with patch.object(gs_action, "read_selected_quantity", side_effect=lambda rt, _f, _s: rt.qty):
            ok = gs_action._adjust_quantity_to_target(
                rt_fb,
                slot,
                initial_qty=99,
                target_qty=1,
                minus_xy=SLIDER_MINUS_XY,
                plus_xy=SLIDER_PLUS_XY,
                slider_min_xy=BUBBLE_SLIDER_MIN_XY,
            )
        self.assertTrue(ok)
        self.assertEqual(rt_fb.qty, 1)
        self.assertEqual(rt_fb.clicks[0], BUBBLE_SLIDER_MIN_XY)
        self.assertEqual(rt_fb.clicks.count(SLIDER_MINUS_XY), 98)

    def test_non_aquatic_tail_stop_ignores_top_insects_and_stops_after_12_tail_insects(self) -> None:
        from unittest.mock import patch
        from obsyc.agent.glenn_sell_vision import GridSlot

        def _make_slots(count: int) -> list[GridSlot]:
            out: list[GridSlot] = []
            for idx in range(count):
                r, c = divmod(idx, 4)
                cx, cy = 920 + c * 70, 90 + r * 70
                out.append(
                    GridSlot(
                        row=r,
                        col=c,
                        cx=cx,
                        cy=cy,
                        score=0.95,
                        has_undonated_warn=False,
                        is_selected=False,
                        has_stack_number_hint=True,
                        cancel_btn_xy=(cx + 15, cy - 22),
                        stack_count_roi=(cx + 2, cy + 8, 34, 26),
                        selected_badge_roi=(cx - 28, cy - 36, 38, 26),
                    )
                )
            return out

        # 24 slots: 4 top insects (must NOT stop) -> 2 aquatic fish -> 14 tail insects (must stop at 12th)
        outcomes = ["non_aquatic"] * 4 + ["aquatic"] * 2 + ["non_aquatic"] * 18
        processed: list[int] = []

        def _fake_process(_rt, frame, slot, _planner):
            idx = slot.row * 4 + slot.col
            processed.append(idx)
            return (frame, outcomes[idx], False)

        class _TailRuntime:
            stopped = False

            def __init__(self) -> None:
                self.logs: list[str] = []
                # Give each row distinct pixel values so row-signature dedup does not collapse rows
                self.frame = np.zeros((720, 1280, 3), dtype=np.uint8)
                for r in range(6):
                    cy = 90 + r * 70
                    self.frame[cy - 25 : cy + 25, 880:1180] = (r + 1) * 35

            def capture(self):
                return self.frame

            def ocr(self, *, roi, frame=None):
                del roi, frame
                return []

            def log(self, text: str, *, detail: bool = False) -> None:
                del detail
                self.logs.append(text)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fs.upsert_fishing_session(
                session_id="s1",
                mode="coastal",
                started_at="2026-12-17T08:00:00+08:00",
                day_key=fs.server_day_key(),
                casts=5,
                catches=5,
                status="completed",
                fish={"花鮨": 5},
                root=root,
                account_key="default",
            )
            rt = _TailRuntime()
            with (
                patch.object(gs_action, "is_multi_account_stats_enabled", return_value=False),
                patch.object(gs_action, "is_glenn_sell_screen", return_value=True),
                patch.object(gs_action, "is_creature_tab_selected", return_value=True),
                patch.object(gs_action, "detect_grid_slots", return_value=_make_slots(24)),
                patch.object(gs_action, "_process_single_slot", side_effect=_fake_process),
                patch.object(gs_action, "_scroll_grid_page", side_effect=AssertionError("Should stop before scrolling")),
            ):
                res = gs_action.run_glenn_auto_select_daily_fish(rt, {}, root=root)

            self.assertTrue(res.succeeded)
            # Processed: 4 top insects + 2 aquatic + 12 tail insects = 18 slots (stopped before slot 18..23)
            self.assertEqual(len(processed), 18)
            self.assertTrue(any("提前结束扫描" in line for line in rt.logs))

    def test_non_16x9_viewport_gate_blocks_execution_safely(self) -> None:
        class _ViewportRuntime:
            stopped = False

            def __init__(self, viewport: GameViewport) -> None:
                self.viewport = viewport
                self.logs: list[tuple[str, bool]] = []
                self.clicks: list[tuple[int, int]] = []

            def capture(self):
                return np.zeros((720, 1280, 3), dtype=np.uint8)

            def ocr(self, *, roi, frame=None):
                del roi, frame
                return []

            def log(self, text: str, *, detail: bool = False) -> None:
                self.logs.append((text, detail))

            def click(self, x: int, y: int, *, post_delay: float = 0.35) -> bool:
                del post_delay
                self.clicks.append((x, y))
                return True

        cases = [
            ("16:10", GameViewport(frame_size=(1920, 1200), top=0, height=1200, left=0, width=1920)),
            ("21:9", GameViewport(frame_size=(2560, 1080), top=0, height=1080, left=0, width=2560)),
        ]
        for label, vp in cases:
            with self.subTest(aspect=label):
                self.assertNotEqual(vp.detected_profile, DisplayProfile.WINDOWED)
                rt = _ViewportRuntime(vp)
                res = gs_action.run_glenn_auto_select_daily_fish(rt, {})
                self.assertFalse(res.succeeded)
                self.assertEqual(res.stop_reason, "unsupported_display_profile")
                self.assertEqual(rt.clicks, [])
                self.assertTrue(any((not detail) and "16:9" in msg for msg, detail in rt.logs))

        # 16:9 viewport passes the aspect gate and proceeds to screen check
        vp_16x9 = GameViewport(frame_size=(1920, 1080), top=0, height=1080, left=0, width=1920)
        self.assertEqual(vp_16x9.detected_profile, DisplayProfile.WINDOWED)
        rt_ok = _ViewportRuntime(vp_16x9)
        with patch.object(gs_action, "is_glenn_sell_screen", return_value=False):
            res_ok = gs_action.run_glenn_auto_select_daily_fish(rt_ok, {})
        self.assertEqual(res_ok.stop_reason, "not_glenn_sell_screen")

    def test_deselect_failure_aborts_with_user_visible_alert_on_all_three_branches(self) -> None:
        def _make_slot(col: int) -> GridSlot:
            cx, cy = 920 + col * 70, 120
            return GridSlot(
                row=0,
                col=col,
                cx=cx,
                cy=cy,
                score=0.95,
                has_undonated_warn=False,
                is_selected=False,
                has_stack_number_hint=True,
                cancel_btn_xy=(cx + 15, cy - 22),
                stack_count_roi=(cx + 2, cy + 8, 34, 26),
                selected_badge_roi=(cx - 28, cy - 36, 38, 26),
            )

        class _AbortRuntime:
            stopped = False

            def __init__(self) -> None:
                self.frame = np.zeros((720, 1280, 3), dtype=np.uint8)
                self.logs: list[tuple[str, bool]] = []
                self.clicks: list[tuple[int, int]] = []

            def capture(self):
                return self.frame

            def ocr(self, *, roi, frame=None):
                del roi, frame
                return []

            def log(self, text: str, *, detail: bool = False) -> None:
                self.logs.append((text, detail))

            def click(self, x: int, y: int, *, post_delay: float = 0.35) -> bool:
                del post_delay
                self.clicks.append((x, y))
                return True

        slots = [_make_slot(0), _make_slot(1)]
        branches = [
            ("bubble_none", None, True),
            (
                "decision_skip",
                DetailBubbleInfo(
                    raw_name="彩虹鱥",
                    canonical_name="彩虹鱥",
                    category="水生生物·河鱼",
                    stars=1,
                    selected_qty=3,
                    is_undonated=True,
                    is_radiant=False,
                ),
                True,
            ),
            (
                "adjust_failed",
                DetailBubbleInfo(
                    raw_name="花鮨",
                    canonical_name="花鮨",
                    category="水生生物·海鱼",
                    stars=1,
                    selected_qty=5,
                    is_undonated=False,
                    is_radiant=False,
                ),
                False,
            ),
        ]

        for branch_name, bubble_ret, adjust_ret in branches:
            with self.subTest(branch=branch_name), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                fs.upsert_fishing_session(
                    session_id="s1",
                    mode="coastal",
                    started_at="2026-12-17T08:00:00+08:00",
                    day_key=fs.server_day_key(),
                    casts=5,
                    catches=5,
                    status="completed",
                    fish={"花鮨": 5},
                    root=root,
                    account_key="default",
                )
                rt = _AbortRuntime()
                with (
                    patch.object(gs_action, "is_multi_account_stats_enabled", return_value=False),
                    patch.object(gs_action, "is_glenn_sell_screen", return_value=True),
                    patch.object(gs_action, "is_creature_tab_selected", return_value=True),
                    patch.object(gs_action, "detect_grid_slots", return_value=slots),
                    patch.object(gs_action, "read_tile_stack_count", return_value=5),
                    patch.object(gs_action, "inspect_detail_bubble", return_value=bubble_ret),
                    patch.object(gs_action, "detect_tile_selected", return_value=True),
                    patch.object(gs_action, "_adjust_quantity_to_target", return_value=adjust_ret),
                    patch.object(gs_action, "_deselect_slot", return_value=False),
                ):
                    res = gs_action.run_glenn_auto_select_daily_fish(rt, {}, root=root)

                self.assertFalse(res.succeeded)
                self.assertEqual(res.stop_reason, "deselect_failed")
                assert res.summary is not None
                self.assertEqual(res.summary.skip_counts.get(SkipReason.DESELECT_FAILED), 1)
                # Must alert visibly (detail=False) and abort before clicking slot 1
                self.assertTrue(any((not detail) and "取消选中" in msg for msg, detail in rt.logs))
                self.assertEqual(rt.clicks, [(slots[0].cx, slots[0].cy)])

    def test_all_species_action_runs_without_today_records_or_uid_detection(self) -> None:
        slot = GridSlot(
            row=0,
            col=0,
            cx=920,
            cy=120,
            score=0.95,
            has_undonated_warn=False,
            is_selected=False,
            has_stack_number_hint=True,
            cancel_btn_xy=(935, 98),
            stack_count_roi=(922, 128, 34, 26),
            selected_badge_roi=(892, 84, 38, 26),
        )

        class _AllSpeciesRuntime:
            stopped = False

            def __init__(self) -> None:
                self.frame = np.zeros((720, 1280, 3), dtype=np.uint8)
                self.logs: list[str] = []
                self.clicks: list[tuple[int, int]] = []

            def capture(self):
                return self.frame

            def ocr(self, *, roi, frame=None):
                del roi, frame
                return []

            def log(self, text: str, *, detail: bool = False) -> None:
                del detail
                self.logs.append(text)

            def click(self, x: int, y: int, *, post_delay: float = 0.35) -> bool:
                del post_delay
                self.clicks.append((x, y))
                return True

        with tempfile.TemporaryDirectory() as tmp:
            rt = _AllSpeciesRuntime()
            bubble = DetailBubbleInfo(
                raw_name="草鱼",
                canonical_name="草鱼",
                category="水生生物·河鱼",
                stars=2,
                selected_qty=4,
                is_undonated=False,
                is_radiant=False,
            )
            with (
                patch.object(gs_action, "is_glenn_sell_screen", return_value=True),
                patch.object(gs_action, "is_creature_tab_selected", return_value=True),
                patch.object(
                    gs_action,
                    "detect_account_key",
                    side_effect=AssertionError("ALL_SPECIES must not call detect_account_key"),
                ),
                patch.object(
                    gs_action,
                    "load_today_fishing_record",
                    side_effect=AssertionError("ALL_SPECIES must not load today record"),
                ),
                patch.object(gs_action, "detect_grid_slots", return_value=[slot]),
                patch.object(gs_action, "read_tile_stack_count", return_value=4),
                patch.object(gs_action, "inspect_detail_bubble", return_value=bubble),
                patch.object(gs_action, "_adjust_quantity_to_target", return_value=True) as mock_adj,
                patch.object(gs_action, "_scroll_grid_page", return_value=(rt.frame, False)),
            ):
                res = gs_action.run_glenn_auto_select_daily_fish(
                    rt,
                    {"quota_mode": "all_species", "reserve_count": 0},
                    root=Path(tmp),
                )

            self.assertTrue(res.succeeded)
            self.assertEqual(res.stop_reason, "completed")
            assert res.summary is not None
            self.assertEqual(res.summary.quota_mode, QuotaMode.ALL_SPECIES)
            self.assertEqual(res.summary.selected_slots, 1)
            self.assertEqual(res.summary.selected_total_qty, 3)
            # Even though reserve_count=0 was passed, ALL_SPECIES kept 1 (target_qty = 4 - 1 = 3)
            self.assertEqual(mock_adj.call_args.kwargs["target_qty"], 3)

    def test_preselected_slot_emits_user_warning_in_today_quota_mode(self) -> None:
        slot = GridSlot(
            row=0,
            col=0,
            cx=920,
            cy=120,
            score=0.95,
            has_undonated_warn=False,
            is_selected=True,
            has_stack_number_hint=True,
            cancel_btn_xy=(935, 98),
            stack_count_roi=(922, 128, 34, 26),
            selected_badge_roi=(892, 84, 38, 26),
        )

        class _PreselectedRuntime:
            stopped = False

            def __init__(self) -> None:
                self.frame = np.zeros((720, 1280, 3), dtype=np.uint8)
                self.logs: list[tuple[str, bool]] = []
                self.clicks: list[tuple[int, int]] = []

            def capture(self):
                return self.frame

            def ocr(self, *, roi, frame=None):
                del roi, frame
                return []

            def log(self, text: str, *, detail: bool = False) -> None:
                self.logs.append((text, detail))

            def click(self, x: int, y: int, *, post_delay: float = 0.35) -> bool:
                del post_delay
                self.clicks.append((x, y))
                return True

        rec = fs.TodayFishingRecord(
            day_key="2026-12-17",
            account_key="default",
            fish={"花鮨": 3},
            radiant_fish={},
            non_radiant_fish={"花鮨": 3},
            unidentified_catches=0,
            session_count=1,
        )
        planner = GlennSellPlanner(rec, GlennSellConfig(quota_mode=QuotaMode.TODAY_QUOTA))
        rt = _PreselectedRuntime()
        _, outcome, deselect_failed = gs_action._process_single_slot(rt, rt.frame, slot, planner)
        self.assertEqual(outcome, "unknown")
        self.assertFalse(deselect_failed)
        self.assertEqual(rt.clicks, [])
        self.assertEqual(planner.skip_counts[SkipReason.ALREADY_SELECTED], 1)
        self.assertTrue(any((not detail) and "预选" in msg for msg, detail in rt.logs))

    def test_multi_account_uid_detected_after_sell_screen_with_retry_and_safe_fallback_notice(self) -> None:
        class _UidRuntime:
            stopped = False

            def __init__(self) -> None:
                self.frame = np.zeros((720, 1280, 3), dtype=np.uint8)
                self.logs: list[tuple[str, bool]] = []
                self.sleeps: list[float] = []

            def capture(self):
                return self.frame

            def ocr(self, *, roi, frame=None):
                del roi, frame
                return []

            def sleep(self, seconds: float) -> None:
                self.sleeps.append(seconds)

            def log(self, text: str, *, detail: bool = False) -> None:
                self.logs.append((text, detail))

        # 1. Not on sell screen -> must exit before calling detect_account_key
        with tempfile.TemporaryDirectory() as tmp:
            rt1 = _UidRuntime()
            with (
                patch.object(gs_action, "is_glenn_sell_screen", return_value=False),
                patch.object(gs_action, "is_multi_account_stats_enabled", return_value=True),
                patch.object(
                    gs_action,
                    "detect_account_key",
                    side_effect=AssertionError("Must not detect UID before verifying Glenn sell screen"),
                ),
            ):
                res1 = gs_action.run_glenn_auto_select_daily_fish(rt1, {}, root=Path(tmp))
            self.assertFalse(res1.succeeded)
            self.assertEqual(res1.stop_reason, "not_glenn_sell_screen")

        # 2. On sell screen, UID fails first attempt then succeeds on retry -> loads matched account without logging raw UID
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            secret_uid = "876543210"
            fs.upsert_fishing_session(
                session_id="s-uid",
                mode="coastal",
                started_at="2026-12-17T08:00:00+08:00",
                day_key=fs.server_day_key(),
                casts=3,
                catches=3,
                status="completed",
                fish={"花鮨": 3},
                root=root,
                account_key=f"CN:{secret_uid}",
            )
            rt2 = _UidRuntime()
            with (
                patch.object(gs_action, "is_glenn_sell_screen", return_value=True),
                patch.object(gs_action, "is_multi_account_stats_enabled", return_value=True),
                patch.object(gs_action, "detect_account_key", side_effect=[None, f"CN:{secret_uid}"]) as mock_uid,
                patch.object(gs_action, "is_creature_tab_selected", return_value=True),
                patch.object(gs_action, "detect_grid_slots", return_value=[]),
            ):
                res2 = gs_action.run_glenn_auto_select_daily_fish(rt2, {}, root=root)
            self.assertTrue(res2.succeeded)
            self.assertEqual(mock_uid.call_count, 2)
            assert res2.summary is not None
            self.assertEqual(res2.summary.account_key, f"CN:{secret_uid}")
            self.assertFalse(any(secret_uid in msg for msg, _ in rt2.logs))

        # 3. On sell screen, all 3 UID retries fail -> logs explicit fallback notice (detail=False) and falls back to default.json
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rt3 = _UidRuntime()
            with (
                patch.object(gs_action, "is_glenn_sell_screen", return_value=True),
                patch.object(gs_action, "is_multi_account_stats_enabled", return_value=True),
                patch.object(gs_action, "detect_account_key", return_value=None) as mock_uid3,
            ):
                res3 = gs_action.run_glenn_auto_select_daily_fish(rt3, {}, root=root)
            self.assertEqual(mock_uid3.call_count, gs_action.UID_DETECT_MAX_ATTEMPTS)
            self.assertEqual(res3.stop_reason, "no_today_records")
            self.assertTrue(any((not detail) and "default.json" in msg for msg, detail in rt3.logs))


if __name__ == "__main__":
    unittest.main()

"""扫描料理库存（重构版）: tally, record writing, L3 walk and L2 detectors."""

import json
import os
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from obsyc.agent import file_io
from obsyc.agent.shared.backpack_record import INGREDIENTS, backpack_path, read_file
from obsyc.agent.shared.inventory import InventoryError, clean_unresolved
from obsyc.agent.cooking.names import MaterialIndex
from obsyc.agent.cooking.record import (
    CookingRecordError,
    mark_unlocked,
    merge_inventory_levels,
    read_record,
    record_path,
)
from obsyc.agent.shared.current_account import default_account_key
from obsyc.agent.layers.l1 import STALE, Command, Observation, Sent, TextHit
from obsyc.agent.layers.l1.overlay import MAX_PICTURES, _thumbnails, guarded
from obsyc.agent.cooking.ingredients.l2.ingredient_list import (
    Cell,
    IngredientListVision,
    PageCells,
    RankMatcher,
    TrayNotEmpty,
    CROP,
    MISREAD,
    DigitReader,
    stack_crop,
)
from obsyc.agent.layers.l2.closed_loop import DetectionFailed
from obsyc.agent.cooking.vision.ingredients import stack_stars, SWATCHES
from obsyc.agent.cooking.vision.ingredient_grid import (
    COLUMN_X,
    DETAIL_NAME_AREA,
    FIRST_ROW_Y,
    LIST_BACKGROUND,
    RING_RADIUS,
    ROW_PITCH,
    THUMB_COLOR,
    TRACK_X,
    VIEW_BOTTOM,
    VIEW_TOP,
    cell_centers,
    list_thumb,
)
from obsyc.agent.cooking.ingredients.l3.ingredient_list import (
    IngredientListMacros,
    PageReading,
    MAX_UNREAD,
)
from obsyc.agent.layers.l3.coverage import Part, Whole
from obsyc.agent.layers.l3.failure import MacroFailed
from obsyc.agent.cooking.ingredients.l4 import inventory_scan
from obsyc.agent.cooking.ingredients.l4.inventory_scan import (
    FailurePictures,
    InventoryReport,
    InventoryScan,
    InventoryTally,
    inventory_scan_task,
    scan_inventory,
)
from obsyc.agent.layers.l4 import task_report
from obsyc.agent.task_control import TaskStopped
from tests.backpack_file import put_section
from tests._fake_msvcrt import FakeMsvcrt
from tests._stove_list import KitchenList

ROOT = Path(__file__).resolve().parents[1]
MATERIALS = MaterialIndex([
    {"id": 41002, "name": "草鱼", "quality": 0},
    {"id": 30001, "name": "小麦", "quality": 1},
    {"id": 50270, "name": "竹子", "quality": 0},
    {"id": 30109, "name": "竹子", "quality": 1},
])


def cell(name, count, *, rank=0, stars=0, y=171, column=0, clipped=None, image=None):
    return Cell(rank, name, stars, count, (COLUMN_X[column], y), clipped, image)


def page(number, *placed):
    """A placed page: ``placed`` is ((row, column), cell) pairs."""
    return PageReading(number, tuple(c for _, c in placed), tuple(slot for slot, _ in placed))


def count_crop(text, *, occluder=False):
    """An 80x80 stack crop with ``text`` drawn where the game puts the count."""
    crop = np.full((80, 80, 3), (203, 203, 198), np.uint8)
    spots = (CROP + DigitReader.SINGLE,) if len(text) == 1 else (CROP + DigitReader.TENS, CROP + DigitReader.UNITS)
    for digit, x in zip(text, spots):
        origin = (round(x - 4), round(CROP + DigitReader.CENTER_Y + 5))
        cv2.putText(crop, digit, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.38, (235, 240, 245), 3, cv2.LINE_AA)
        cv2.putText(crop, digit, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.38, (60, 70, 85), 1, cv2.LINE_AA)
    if occluder:  # a fin reaching into the count area from the left
        cv2.ellipse(crop, (CROP + 10, CROP + 12), (6, 4), 30, 0, 360, (150, 110, 120), -1)
    return crop


class TallyTest(unittest.TestCase):
    def test_a_stack_on_two_pages_is_counted_once(self):
        tally = InventoryTally()
        tally.add(page(1, ((0, 0), cell("草鱼", 3, stars=1)), ((0, 1), cell("小麦", 12, rank=1))))
        tally.add(page(2, ((0, 1), cell("小麦", 12, rank=1)), ((0, 2), cell("草鱼", 2, stars=2))))
        items, unresolved, unknown = tally.items(MATERIALS)
        self.assertEqual(items, {"41002": [3, 2, 0], "30001": [12]})
        self.assertEqual((unresolved, unknown), ([], []))

    def test_two_alike_stacks_are_both_counted(self):
        # Same ingredient, stars and quality in two slots: a key by name kept only the larger one.
        tally = InventoryTally()
        tally.add(page(1, ((0, 0), cell("草鱼", 3, stars=1)), ((0, 1), cell("草鱼", 5, stars=1))))
        tally.add(page(2, ((0, 1), cell("草鱼", 5, stars=1))))
        self.assertEqual(tally.items(MATERIALS)[0], {"41002": [8, 0, 0]})

    def test_two_readings_of_one_slot_that_disagree_are_not_guessed(self):
        # The overlap used to keep the larger count. Neither reading is trusted now.
        tally = InventoryTally()
        tally.add(page(1, ((0, 0), cell("小麦", 3, rank=1))))
        failures = tally.add(page(2, ((0, 0), cell("小麦", 12, rank=1))))
        self.assertEqual([f.kind for f in failures], ["count"])
        self.assertIn("数量不同（3 / 12）", failures[0].label)
        items, unresolved, _ = tally.items(MATERIALS)
        self.assertEqual(items, {})
        self.assertEqual(unresolved, [{"rank": 1, "stars": 0, "count": None}])
        self.assertEqual(tally.conflicts, 1)

    def test_unnamed_stacks_are_counted_by_slot(self):
        # Two unnamed stacks with the same rank, stars and count used to count as one.
        tally = InventoryTally()
        picture = np.zeros((80, 80, 3), np.uint8)
        first = tally.add(page(1, ((0, 0), cell(None, 3, image=picture)), ((0, 1), cell(None, 3, image=picture))))
        again = tally.add(page(2, ((0, 1), cell(None, 3, image=picture))))
        self.assertEqual((len(first), again), (2, []))
        self.assertEqual(tally.unnamed, 2)
        self.assertEqual(tally.items(MATERIALS)[1], [{"rank": 0, "stars": 0, "count": 3}] * 2)
        self.assertEqual(len(tally.open_pictures()), 2)

    def test_star_stacks_fill_one_array_per_material(self):
        tally = InventoryTally()
        tally.add(page(1, ((0, 0), cell("草鱼", 5, stars=1)), ((0, 1), cell("草鱼", 2, stars=2)),
                       ((0, 2), cell("草鱼", 1, stars=3))))
        self.assertEqual(tally.items(MATERIALS)[0], {"41002": [5, 2, 1]})

    def test_a_star_stack_with_unseen_stars_stays_unknown(self):
        tally = InventoryTally()
        tally.add(page(1, ((0, 0), cell("草鱼", 5, stars=1)), ((0, 1), cell("草鱼", 2))))
        items, unresolved, _ = tally.items(MATERIALS)
        self.assertEqual(items, {"41002": [5, 0, 0]})
        self.assertEqual(unresolved, [{"rank": 0, "stars": 0, "count": 2, "material": "41002"}])
        # One page missing the star marks and another showing them make one reading.
        tally = InventoryTally()
        tally.add(page(1, ((0, 0), cell("草鱼", 2))))
        tally.add(page(2, ((0, 0), cell("草鱼", 2, stars=2))))
        self.assertEqual(tally.items(MATERIALS)[:2], ({"41002": [0, 2, 0]}, []))

    def test_duplicate_names_are_told_apart_by_rank(self):
        tally = InventoryTally()
        tally.add(page(1, ((0, 0), cell("竹子", 4, rank=0)), ((0, 1), cell("竹子", 7, rank=1))))
        self.assertEqual(tally.items(MATERIALS)[0], {"50270": [4], "30109": [7]})

    def test_unreadable_cells_are_reported_not_guessed(self):
        tally = InventoryTally()
        picture = np.zeros((80, 80, 3), np.uint8)
        failures = tally.add(page(1, ((0, 0), cell(None, 3, image=picture)),
                                  ((0, 1), cell("小麦", None, rank=1, image=picture)),
                                  ((0, 2), cell("杏鲍菇", 2, rank=1))))
        self.assertEqual([f.kind for f in failures], ["icon", "count"])
        self.assertEqual(failures[1].label, "小麦的数量没读清")
        self.assertEqual(len(tally.open_pictures()), 2)
        self.assertEqual(tally.add(page(2, ((0, 0), cell(None, 3, image=picture)))), [])  # already reported
        items, unresolved, unknown = tally.items(MATERIALS)
        self.assertEqual(items, {})
        self.assertEqual(unknown, ["杏鲍菇"])
        self.assertEqual(unresolved, [
            {"rank": 0, "stars": 0, "count": 3},
            {"rank": 1, "stars": 0, "count": None, "material": "30001"},
            {"rank": 1, "stars": 0, "count": 2, "name": "杏鲍菇"},
        ])
        # A later page that reads the number resolves the earlier miss.
        tally.add(page(3, ((0, 1), cell("小麦", 9, rank=1))))
        self.assertEqual(tally.uncounted, 0)
        self.assertEqual(len(tally.open_pictures()), 1)

    def test_a_slot_no_page_showed_is_unknown(self):
        tally = InventoryTally()
        tally.add(page(1, ((0, 0), cell("草鱼", 1, stars=1)), ((0, 2), cell("草鱼", 1, stars=2)),
                       ((1, 0), cell("小麦", 4, rank=1))))
        self.assertEqual(tally.gaps(), [(0, 1), (0, 3)])  # (1, 1) and on are past the last stack
        unresolved = tally.items(MATERIALS)[1]
        self.assertEqual(unresolved, [{"rank": None, "stars": 0, "count": None}] * 2)

    def test_a_gap_says_whether_a_page_showed_its_row(self):
        from obsyc.agent.cooking.ingredients.l4.inventory_scan import explain_gaps

        lines = explain_gaps([(2, 1), (2, 3), (9, 0)], {1: (0, 6), 2: (2, 8), 3: (10, 16)})
        self.assertEqual(lines, ["第 3 行第 2、4 格没有找到格子：第 1、2 屏认出的行范围包括这一行，可能是格子的外圈没认出来。",
                                 "第 10 行第 1 格没有找到格子：没有哪一屏认出的行范围包括这一行，可能是翻页时行数算错了，也可能是某一屏首尾整行都没认出来。"])

    def test_recount_fills_uncounted_stacks_from_their_pictures(self):
        tally = InventoryTally()
        picture = np.zeros((80, 80, 3), np.uint8)
        tally.add(page(1, ((0, 0), cell("草鱼", None, stars=3, image=picture)), ((0, 1), cell("小麦", None, rank=1))))
        resolved = tally.recount(lambda image: 7)
        self.assertEqual(resolved, [("草鱼", 3, 7)])  # 小麦 has no picture to reread
        self.assertEqual(tally.uncounted, 1)
        self.assertEqual(tally.items(MATERIALS)[0], {"41002": [0, 0, 7]})

    def test_failure_pictures_are_saved_for_the_log(self):
        with tempfile.TemporaryDirectory() as root:
            save = FailurePictures(Path(root))
            failure = InventoryTally().add(page(4, ((0, 0), cell(None, 3, image=np.zeros((80, 80, 3), np.uint8)))))[0]
            path = save(4, failure)
            self.assertTrue(path.startswith("debug/cooking_inventory_scan/") and path.endswith("p04-icon-01.png"))
            self.assertTrue((Path(root) / path).is_file())


class DigitReaderTest(unittest.TestCase):
    def setUp(self):
        self.reader = DigitReader()
        for value in (*range(2, 10), 10, 11, 20, 31, 45, 67, 89, 12, 30):
            self.reader.learn(count_crop(str(value)), value)
            self.reader.learn(count_crop(str(value)), value)

    def test_reads_a_count_a_fin_overlaps(self):
        self.assertTrue(self.reader.ready())
        self.assertEqual(self.reader.read(count_crop("7", occluder=True), True), 7)
        self.assertEqual(self.reader.read(count_crop("46", occluder=False), True), 46)

    def test_no_number_means_one_item_only_without_ink(self):
        blank = count_crop("")
        self.assertEqual(self.reader.read(blank, None), 1)
        self.assertIsNone(self.reader.read(blank, True))

    def test_refuses_numbers_no_stack_shows(self):
        # One unit shows no number, and no count starts with a zero.
        self.assertIsNone(self.reader.read(count_crop("05"), True))
        self.assertIsNone(self.reader.read(count_crop("1"), True))
        self.assertIsNone(self.reader.read(count_crop("0"), True))
        self.assertEqual(self.reader.read(count_crop("10"), True), 10)

    def test_learns_nothing_from_a_number_no_stack_shows(self):
        reader = DigitReader()
        for value in (0, 1, 100, 5):
            reader.learn(count_crop(str(value)), value)
        self.assertEqual({digit: len(samples) for digit, samples in reader._samples.items() if samples}, {"5": 1})

    def test_waits_until_every_digit_was_seen(self):
        reader = DigitReader()
        reader.learn(count_crop("7"), 7)
        self.assertFalse(reader.ready())
        self.assertIsNone(reader.read(count_crop("7"), True))


class RecordTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.root = Path(self.dir.name)

    def tearDown(self):
        self.dir.cleanup()

    def old_record(self, key="CN:123456789"):
        """A record written before the backpack, with its ingredients in the own file."""
        path = record_path(key, self.root)
        path.parent.mkdir(parents=True, exist_ok=True)
        inventory = {"items": {"41002": [1, 0, 2]}, "source": "scan", "updated_at": "2026-12-01T08:00:00Z",
                     "unresolved": [{"rank": 1, "stars": 0, "count": None}]}
        path.write_text(json.dumps({"schema_version": 1, "cooking_level": 4, "recipes": {}, "inventory": inventory,
                                    "collected": None, "updated_at": "2026-12-01T08:00:00Z"}), encoding="utf-8")
        return path, inventory

    def test_old_ingredients_move_to_the_backpack_with_the_first_write(self):
        key = "CN:123456789"
        path, inventory = self.old_record()
        self.assertEqual(read_record(key, self.root)["inventory"], inventory)  # read where they are
        self.assertFalse(backpack_path(key, self.root).exists())
        mark_unlocked(key, ["菌菇汤"], root=self.root)  # a write that is not about them
        self.assertEqual(read_file(key, self.root)["sections"][INGREDIENTS], inventory)
        self.assertNotIn("inventory", json.loads(path.read_text(encoding="utf-8")))
        record = read_record(key, self.root)
        self.assertEqual(record["inventory"], inventory)
        self.assertEqual(record["cooking_level"], 4)

    def test_the_backpack_wins_over_ingredients_left_in_the_old_place(self):
        # A move cut short after its first half: the backpack is written, the own file not yet.
        key = "CN:123456789"
        path, _ = self.old_record()
        put_section(self.root, key, INGREDIENTS, {"items": {"41002": [9]}, "source": "scan", "updated_at": None}, "2026-12-02T00:00:00Z")
        record = read_record(key, self.root)
        self.assertEqual(record["inventory"]["items"], {"41002": [9]})
        self.assertEqual(record["updated_at"], "2026-12-02T00:00:00Z")
        mark_unlocked(key, ["菌菇汤"], root=self.root)
        self.assertEqual(read_record(key, self.root)["inventory"]["items"], {"41002": [9]})
        self.assertNotIn("inventory", json.loads(path.read_text(encoding="utf-8")))

    def test_only_the_file_that_changes_is_written(self):
        key = "CN:123456789"
        merge_inventory_levels(key, {"41002": {1: 1}}, root=self.root)
        self.assertFalse(record_path(key, self.root).exists())
        put_section(self.root, key, "furniture", {"items": {"1": [2]}}, "2026-12-02T00:00:00Z")
        before = backpack_path(key, self.root).stat().st_mtime_ns
        mark_unlocked(key, ["菌菇汤"], root=self.root)
        self.assertEqual(backpack_path(key, self.root).stat().st_mtime_ns, before)
        merge_inventory_levels(key, {"41002": {1: 3}}, root=self.root)  # the other sections stay
        self.assertEqual(read_file(key, self.root)["sections"]["furniture"], {"items": {"1": [2]}})

    def test_a_backpack_in_an_unknown_format_is_refused_and_kept(self):
        key = "CN:123456789"
        path = backpack_path(key, self.root)
        path.parent.mkdir(parents=True)
        for text in ('{"schema_version": 9, "sections": {}}', '{"schema_version": 1}', "[]", "{"):
            path.write_text(text, encoding="utf-8")
            with self.subTest(text=text):
                with self.assertRaises(CookingRecordError):
                    read_record(key, self.root)
                with self.assertRaises(CookingRecordError):
                    merge_inventory_levels(key, {"41002": {1: 1}}, root=self.root)
                self.assertEqual(path.read_text(encoding="utf-8"), text)

    def test_unknown_files_are_refused(self):
        path = record_path("default", self.root)
        path.parent.mkdir(parents=True)
        path.write_text('{"schema_version": 9}', encoding="utf-8")
        with self.assertRaises(CookingRecordError):
            merge_inventory_levels("default", {"41002": {1: 1}}, root=self.root)
        self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"schema_version": 9})

    def test_an_unread_stack_that_is_not_an_object_is_refused(self):
        for bad in (123, "bad", None, ["rank", 0]):
            with self.subTest(bad=bad), self.assertRaises(InventoryError):
                clean_unresolved([{"rank": 0, "stars": 0, "count": None}, bad])  # type: ignore[list-item]


class StoreLockTest(unittest.TestCase):
    """The lock order on Windows, with ``msvcrt`` simulated (Linux cannot take a Windows lock)."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.root = Path(self.dir.name)
        self.lock = self.root / "config/cuisine/store.lock"

    def tearDown(self):
        self.dir.cleanup()

    def write(self, fake):
        with patch.object(file_io, "_WINDOWS", True), patch.dict(sys.modules, {"msvcrt": fake}):
            merge_inventory_levels("CN:123456789", {"41002": {1: 1}}, root=self.root)

    def test_byte_zero_is_locked_before_the_file_is_touched(self):
        fake = FakeMsvcrt()
        self.write(fake)
        # Lock and unlock one byte at offset 0 of the client's empty lock file, never writing to it.
        self.assertEqual(fake.calls, [(FakeMsvcrt.LK_LOCK, 1, 0, 0), (FakeMsvcrt.LK_UNLCK, 1, 0, 0)])
        self.assertEqual(self.lock.stat().st_size, 0)
        self.assertEqual(read_record("CN:123456789", self.root)["inventory"]["items"], {"41002": [1, 0, 0]})

    def test_a_lock_the_client_keeps_refuses_the_write(self):
        fake = FakeMsvcrt(held=True)
        with self.assertRaises(CookingRecordError) as raised:
            self.write(fake)
        self.assertIn("10 秒", str(raised.exception))
        self.assertEqual([call[0] for call in fake.calls], [FakeMsvcrt.LK_LOCK])  # nothing to unlock
        self.assertFalse(backpack_path("CN:123456789", self.root).exists())

    def test_candidates_keep_the_rank_and_leave_out_what_is_ruled_out(self):
        index = MaterialIndex([
            {"id": 41002, "name": "草鱼", "quality": 0},
            {"id": 41003, "name": "鲫鱼", "quality": 0},
            {"id": 30001, "name": "小麦", "quality": 1},
            {"id": 60001, "name": "香菇", "quality": 0},
        ])
        self.assertEqual(index.candidates(), {0: frozenset({"草鱼", "鲫鱼", "香菇"}), 1: frozenset({"小麦"})})
        self.assertEqual(index.candidates(without={41003}), {0: frozenset({"草鱼", "香菇"}), 1: frozenset({"小麦"})})

    def test_default_key_follows_the_client(self):
        self.assertEqual(default_account_key(self.root), "default")
        (self.root / "config/cuisine/CN").mkdir(parents=True)
        (self.root / "config/cuisine/CN/987654321.json").write_text("{}", encoding="utf-8")
        self.assertEqual(default_account_key(self.root), "CN:987654321")
        put_section(self.root, "CN:111222333", INGREDIENTS, None, "2026-12-02T00:00:00Z")  # a backpack alone counts
        self.assertEqual(default_account_key(self.root), "CN:111222333")
        (self.root / "config/accounts").mkdir(parents=True)
        (self.root / "config/accounts/index.json").write_text('{"active_game_account": "CN:123456789"}', encoding="utf-8")
        self.assertEqual(default_account_key(self.root), "CN:123456789")


class FakeList:
    """Free cooking with 全部 open, and what stands in its list: rows of (rank, name, stars, count), None for a stack whose ring is
    not found. The pages of the screen come one look after the other."""

    task = cooking_pages = property(lambda self: self)

    def __init__(self, rows, *, at=0.0, shows_its_end=True, modes=("free",), selected=0, stop_at_page=None, cards=None):
        """``at``: how far down the list was left. ``shows_its_end`` is False for one whose scroll bar and room below do not read."""
        self.rows = rows
        self.cards = cards or {}  # (row, column) → the name on its card, or an error
        self.opened = []
        self.modes = list(modes)
        self.selected = selected
        self.stop_at_page = stop_at_page
        self.pages_read = 0
        self.stopped = False
        self.logs = []
        self.stack_list = KitchenList(self, lambda: [{column: stack for column, stack in enumerate(row) if stack is not None}
                                                     for row in rows], inputs=lambda: len(self.opened))
        self.stack_list.game.at = at
        if not shows_its_end:
            self.stack_list.bar_reads, self.stack_list.room_below = False, lambda seen, page: False

    def observe(self):
        return Observation(np.zeros((720, 1280, 3), np.uint8))

    def page(self, observation):
        return self.modes.pop(0) if len(self.modes) > 1 else self.modes[0]

    def is_open(self, page, observation):
        return self.page(observation) == page

    def wait(self, seconds):
        pass

    def log(self, text):
        self.logs.append(text)

    def account_key(self):
        return None

    def select_category(self, target, label):
        return self.observe()

    def set_candidates(self, candidates):
        self.candidates = candidates

    def read_count(self, image):
        return None

    def read_card(self, observation, cell, names):
        assert self.stack_list.is_current(observation), "clicked from an old picture"
        slot = round((cell.center[1] - FIRST_ROW_Y + self.stack_list.at) / ROW_PITCH), COLUMN_X.index(cell.center[0])
        self.opened.append(slot)
        text = self.cards.get(slot, "")
        if isinstance(text, Exception):
            raise text
        return (text if text in names else None), text, self.stack_list.observe()

    def cells(self, observation):
        self.pages_read += 1
        if self.pages_read == self.stop_at_page:
            self.stopped = True
            raise TaskStopped("任务已停止")  # as IngredientListVision.cells does mid-page
        found = []
        for _, y, stacks in self.stack_list.rows_on(observation):
            if y + RING_RADIUS < VIEW_TOP + 22 or y - RING_RADIUS > VIEW_BOTTOM - 22:
                continue
            clipped = "top" if y - RING_RADIUS < VIEW_TOP - 3 else "bottom" if y + RING_RADIUS > VIEW_BOTTOM + 3 else None
            for column, (rank, name, stars, count) in stacks.items():
                found.append(Cell(rank, None if clipped else name, stars, None if clipped else count,
                                  (COLUMN_X[column], round(y)), clipped))
        return PageCells(tuple(found), self.selected)


def distinct_rows(count):
    """Rows no two of which look alike."""
    return [[(row % 4, f"食材{row}-{column}", 1 + column % 3, row + column + 1) for column in range(4)]
            for row in range(count)]


def walk(vision, names=None):
    """What the walk says of its pages, and those."""
    pages = IngredientListMacros(vision).inventory_pages(names)  # type: ignore[arg-type]
    readings = list(pages)
    return pages.of("the list"), readings


class WhatTheBackpackHadToLearnTest(unittest.TestCase):
    """The rules of ``layers.l3.coverage`` and ``layers.l2.paging``, asked of this list."""

    def test_a_thumb_at_the_end_of_its_track_does_not_prove_the_end(self):
        # In a list of 540 stacks or more it is there 49 px or more too early, and a last row in the gap below the page is
        # cut by nothing.
        for count in (55, 140, 180, 220):
            pages, readings = walk(FakeList(distinct_rows(count)))
            seen = {slot for reading in readings for slot in reading.slots}
            self.assertIsInstance(pages, Whole)
            self.assertEqual(len(seen), 4 * count)

    def test_rows_that_look_alike_are_told_apart_by_the_thumb_however_long_the_list_is(self):
        # Its pixel is less than half a row, unless the list is longer than anybody's.
        for count in (22, 55, 100, 180):
            for start in range(3, 13):
                rows = distinct_rows(count)
                rows[start:start + 9] = [[(2, "草鱼", 1, 99)] * 4] * 9
                pages, readings = walk(FakeList(rows))
                self.assertIsInstance(pages, Whole)
                names = {slot: cell.name for reading in readings for cell, slot in zip(reading.cells, reading.slots)}
                self.assertEqual(names, {(row, column): rows[row][column][1] for row in range(count) for column in range(4)})

    def test_a_list_that_does_not_move_is_no_list_at_its_end(self):
        for answers in range(4):
            vision = FakeList(distinct_rows(40))
            vision.stack_list.game.answer = lambda nth, by, answers=answers: by if nth <= answers else 0.0
            pages, readings = walk(vision)
            self.assertIsInstance(pages, Part)
            self.assertIn("没有反应", pages.missing)
            self.assertEqual(len(readings), 1 + answers)  # what was seen is still given

    @pytest.mark.xfail(strict=True, reason="four cards in a row without a known name end the opening, though all of them "
                                           "can be one ingredient, at each of its star levels")
    def test_stacks_of_one_ingredient_with_a_name_read_wrong_do_not_end_the_opening(self):
        rows = distinct_rows(9)
        names = {rank: {stack[1] for row in rows for stack in row if stack[0] == rank} for rank in range(4)}
        rows[1] = [(1, None, stars, 5) for stars in range(4)]
        rows[4][2] = (0, None, 1, 7)
        vision = FakeList(rows, cards={(1, column): "吳郭魚" for column in range(4)} | {(4, 2): "食材4-2"})
        _, readings = walk(vision, names)
        self.assertIn("食材4-2", {cell.name for reading in readings for cell in reading.cells})


def scan_list(vision, show=lambda text, images=(): None):
    """What a scan of a scripted list reads, and nothing is known of whoever plays."""
    with tempfile.TemporaryDirectory() as folder, patch.object(task_report, "write_message"):
        return scan_inventory(IngredientListMacros(vision), InventoryReport("a" * 32, Path(folder) / "report.json"), show, MATERIALS,
                              missing=lambda key: ())


class MacroTest(unittest.TestCase):
    def test_walk_places_every_stack_once(self):
        vision = FakeList(distinct_rows(20))
        pages, readings = walk(vision)
        self.assertIsInstance(pages, Whole)
        self.assertGreater(len(readings), 3)
        slots = {}
        for reading in readings:
            for c, slot in zip(reading.cells, reading.slots):
                slots.setdefault(slot, set()).add(c.name)
        self.assertEqual(sorted(slots), [(row, column) for row in range(20) for column in range(4)])
        self.assertTrue(all(names == {f"食材{row}-{column}"} for (row, column), names in slots.items()))

    def test_stacks_cut_by_the_list_edge_wait_for_the_next_page(self):
        vision = FakeList(distinct_rows(9))
        _, readings = walk(vision)
        self.assertTrue(all(not c.clipped and c.count is not None for reading in readings for c in reading.cells))
        self.assertEqual(readings[0].slots[-1], (5, 3))  # row 6 is cut on the first page
        self.assertEqual([reading.page for reading in readings], list(range(1, len(readings) + 1)))

    def unnamed(self, count, *slots):
        """``distinct_rows`` with no name at ``slots``; the names their cards show; every name by rank."""
        rows = distinct_rows(count)
        names = {rank: {stack[1] for row in rows for stack in row if stack[0] == rank} for rank in range(4)}
        cards = {(row, column): rows[row][column][1] for row, column in slots}
        for row, column in slots:
            rank, _, stars, number = rows[row][column]
            rows[row][column] = rank, None, stars, number
        return rows, cards, names

    def test_a_stack_without_a_name_is_selected_once_and_named_by_its_card(self):
        slots = [(0, 0), (5, 1), (5, 2), (6, 3), (19, 0)]  # some of them show on two pages
        rows, cards, names = self.unnamed(20, *slots)
        vision = FakeList(rows, cards=cards)
        pages, readings = walk(vision, names)
        self.assertIsInstance(pages, Whole)
        self.assertEqual(vision.opened, slots)
        found = {slot: c.name for reading in readings for c, slot in zip(reading.cells, reading.slots)}
        self.assertEqual(found, {(row, column): f"食材{row}-{column}" for row in range(20) for column in range(4)})

    def test_without_names_no_stack_is_selected(self):
        rows, cards, _ = self.unnamed(9, (0, 0))
        vision = FakeList(rows, cards=cards)
        walk(vision)
        self.assertEqual(vision.opened, [])

    def test_a_card_that_names_nothing_of_that_rarity_leaves_the_stack_unknown(self):
        rows, cards, names = self.unnamed(9, (1, 1), (1, 2))
        cards[1, 1], cards[1, 2] = "食材2-0", ""
        vision = FakeList(rows, cards=cards)
        _, readings = walk(vision, names)
        self.assertEqual({slot for r in readings for c, slot in zip(r.cells, r.slots) if c.name is None},
                         {(1, 1), (1, 2)})
        self.assertTrue(any("读到「食材2-0」" in line for line in vision.logs))

    def test_stacks_are_no_longer_selected_when_the_cards_cannot_be_read(self):
        slots = [(0, column) for column in range(4)] + [(1, 0), (4, 0)]
        rows, _, names = self.unnamed(9, *slots)
        vision = FakeList(rows)
        pages, _ = walk(vision, names)
        self.assertEqual(vision.opened, slots[:MAX_UNREAD])
        self.assertIsInstance(pages, Whole)

    def test_a_stack_that_could_not_be_clicked_ends_the_selecting(self):
        rows, cards, names = self.unnamed(9, (0, 0), (0, 1))
        cards[0, 0] = DetectionFailed("点开食材时画面一再过期。")
        vision = FakeList(rows, cards=cards)
        pages, _ = walk(vision, names)
        self.assertEqual(vision.opened, [(0, 0)])
        self.assertIsInstance(pages, Whole)
        self.assertTrue(any("不再点开" in line for line in vision.logs))

    def test_a_stack_that_stays_in_the_tray_ends_the_scan(self):
        rows, cards, names = self.unnamed(9, (0, 0), (0, 1))
        cards[0, 0] = TrayNotEmpty("点开的食材没能从托盘里取出来。请手动清空托盘后再扫描。")
        vision = FakeList(rows, cards=cards)
        with self.assertRaisesRegex(MacroFailed, "手动清空托盘"):
            walk(vision, names)
        self.assertEqual(vision.opened, [(0, 0)])

    def test_repeated_rows_are_placed_by_the_thumb(self):
        # Every row alike: the stacks fit any offset, only the thumb singles one out.
        rows = [[(2, "草鱼", 1, 3)] * 4 for _ in range(16)]
        pages, readings = walk(FakeList(rows))
        self.assertIsInstance(pages, Whole)
        self.assertEqual(max(slot for r in readings for slot in r.slots), (15, 3))

    def test_a_page_that_cannot_be_placed_ends_the_walk_short(self):
        # The only row both pages share is cut on both: nothing to place the page by.
        vision = FakeList(distinct_rows(40))
        vision.stack_list.game.answer = lambda nth, by: by if nth == 1 else ROW_PITCH * 6.2
        pages, readings = walk(vision)
        self.assertEqual(pages, Part("the list", "食材列表两屏之间接不上，后面的没有计入"))
        self.assertEqual(len(readings), 2)

    def test_the_first_page_must_show_the_top_of_the_list(self):
        # The way up stops with the first row cut by the upper edge: that row may be missed.
        for stuck, whole in ((20, False), (5, True)):
            vision = FakeList(distinct_rows(20), at=stuck)
            game = vision.stack_list.game
            game.answer = lambda nth, by, game=game, stuck=stuck: max(by, stuck - game.at)
            pages, readings = walk(vision)
            self.assertEqual(isinstance(pages, Whole), whole, pages)
            self.assertEqual("食材0-0" in {c.name for r in readings for c in r.cells}, whole)
            self.assertEqual(readings[0].slots[0], (0, 0))  # counted from the first row seen

    def test_a_list_without_a_scrollbar_needs_proof_of_its_end(self):
        pages, readings = walk(FakeList(distinct_rows(2)))
        self.assertIsInstance(pages, Whole)
        self.assertEqual(len(readings[0].cells), 8)
        pages, readings = walk(FakeList(distinct_rows(2), shows_its_end=False))
        self.assertIsInstance(pages, Part)
        self.assertIn("没有反应", pages.missing)
        self.assertEqual(len(readings[0].cells), 8)  # what was seen is still given

    def test_an_empty_list_needs_a_blank_screen(self):
        pages, readings = walk(FakeList([]))
        self.assertIsInstance(pages, Whole)
        self.assertEqual(readings, [])
        pages, _ = walk(FakeList([], shows_its_end=False))
        self.assertIsInstance(pages, Part)

    def test_a_stop_while_reading_gives_no_page_and_no_end(self):
        vision = FakeList(distinct_rows(20), stop_at_page=3)
        pages = IngredientListMacros(vision).inventory_pages()  # type: ignore[arg-type]
        readings = []
        with self.assertRaises(TaskStopped):
            for reading in pages:
                readings.append(reading)
        self.assertEqual(len(readings), 2)
        self.assertIsInstance(pages.of(readings), Part)

    def test_a_list_left_further_down_is_read_from_its_top(self):
        pages, readings = walk(FakeList(distinct_rows(20), at=300))
        self.assertIsInstance(pages, Whole)
        self.assertEqual(readings[0].slots[0], (0, 0))
        self.assertEqual(readings[0].cells[0].name, "食材0-0")

    def test_a_row_that_does_not_show_on_any_page_is_missing(self):
        vision = FakeList(distinct_rows(20))
        rows = vision.stack_list.page
        for missing in (0, 7, 19):  # the first one, one in between, and the last one
            vision.stack_list.page = lambda seen, missing=missing: [
                row for row in rows(seen)
                if round((row.y - FIRST_ROW_Y + vision.stack_list.pictures[seen.seq].at) / ROW_PITCH) != missing]
            pages, _ = walk(vision)
            self.assertEqual(pages, Part("the list", "有一行没有读出来"))

    def test_a_stop_between_two_pages_ends_the_walk(self):
        vision = FakeList(distinct_rows(20))
        pages = iter(IngredientListMacros(vision).inventory_pages())  # type: ignore[arg-type]
        next(pages)
        vision.stopped = True
        with self.assertRaises(TaskStopped):
            next(pages)

    def test_a_tab_that_does_not_open_fails_the_scan(self):
        vision = FakeList(distinct_rows(3))

        def refused(target, label):
            raise DetectionFailed("未能切换到「全部」")

        vision.select_category = refused
        with self.assertRaisesRegex(MacroFailed, "未能切换到「全部」"):
            IngredientListMacros(vision).open_all_category()  # type: ignore[arg-type]

    def test_another_page_and_tray_items_stop_the_scan(self):
        with self.assertRaises(MacroFailed):
            walk(FakeList(distinct_rows(3), selected=1))
        with self.assertRaises(MacroFailed):
            walk(FakeList(distinct_rows(20), modes=["free", "recipes"]))

    def test_feature_collects_items_without_touching_the_record(self):
        rows = [[(0, "草鱼", 2, 3), (1, "小麦", 0, 5), (0, "草鱼", 1, 4), (0, None, 0, 2)]]
        vision = FakeList(rows)
        shown = []
        scan = scan_list(vision, lambda text, images=(): shown.append(text))
        self.assertEqual(scan, Whole(InventoryScan(
            {"41002": [4, 3, 0], "30001": [5]}, [{"rank": 0, "stars": 0, "count": 2}], ["1 格食材图标没认出，记为未知"])))
        self.assertTrue(shown)
        self.assertEqual(vision.candidates, MATERIALS.candidates())

    def test_feature_counts_a_stack_named_by_its_card(self):
        # Not collected as far as the record knows, which only narrows what the pictures may name.
        rows = [[(0, "草鱼", 2, 3), (1, None, 0, 5), (0, None, 1, 4), (0, None, 0, 2)]]
        vision = FakeList(rows, cards={(0, 1): "小麦", (0, 2): "草鱼", (0, 3): "小麦"})
        scan = scan_list(vision)
        assert isinstance(scan, Whole)
        self.assertEqual(scan.all.items, {"41002": [4, 3, 0], "30001": [5]})
        self.assertEqual(scan.all.unresolved, [{"rank": 0, "stars": 0, "count": 2}])  # 小麦 is not white

    def test_feature_reports_a_partial_walk(self):
        scan = scan_list(FakeList([[(0, "草鱼", 2, 3)]], shows_its_end=False))
        assert isinstance(scan, Part)
        self.assertEqual(scan.seen, InventoryScan({"41002": [0, 3, 0]}, [], []))


# ── the task, and what it reports ───────────────────────────────────────
CASE = json.loads((ROOT / "tests/fixtures/tasks/inventory_scan.json").read_text(encoding="utf-8"))
SAID = "whole", "items", "unresolved"
NOTHING = {"whole": False, "items": {}, "unresolved": []}
LIST = [[(1, "番茄", 0, 12), (0, "草鱼", 1, 5), (0, "草鱼", 3, 2), (1, None, 2, None)],
        [(2, "怪鱼", 0, 5), (2, "三色锦鲤", 1, 4), (2, "三色锦鲤", 0, 3), None], [(0, "香菇", 0, None)]]


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Runs the task on a list, in the game of nobody we know. Its report, what it said and what stood beside the game."""
    monkeypatch.setattr(inventory_scan, "report_path", lambda: tmp_path / "inventory-scan.json")
    monkeypatch.setattr(task_report, "write_message", lambda *_: None)
    monkeypatch.setattr("obsyc.agent.shared.account_files._root", lambda root=None: tmp_path)
    monkeypatch.setattr(inventory_scan, "data_directory", lambda root: tmp_path)

    def run(vision, params=CASE["params"]):
        shown = []
        vision.overlay = lambda: nullcontext(lambda text, images=(): shown.append(text))
        done = inventory_scan_task(IngredientListMacros(vision), params)
        file = tmp_path / "inventory-scan.json"
        return done, json.loads(file.read_text(encoding="utf-8")) if file.exists() else None, vision.logs, shown
    return run


@pytest.mark.parametrize("vision, case", [
    (FakeList(LIST), CASE["runs"][0]), (FakeList([[(1, "番茄", 0, 12)]], shows_its_end=False), CASE["runs"][1]),
], ids=["whole", "a part of it"])
def test_the_report_has_what_the_list_shows(run, vision, case):
    """The case goes on from here to the host and the page."""
    done, report, logs, shown = run(vision)
    assert done and {name: report[name] for name in SAID} == {name: case["report"][name] for name in SAID}
    assert (report["account"], report["account_certain"], report["status"], report["kept"]) == ("default", False, "succeeded", None)
    # Nothing is saved yet, and nobody says that it is.
    assert "接着存进默认记录（未识别到账号）的料理记录" in logs[-1] and logs[-1] == report["lines"][-1] and logs[-1].startswith(shown[-1].split("\n")[0])


@pytest.mark.parametrize("vision, why", [
    (FakeList([], shows_its_end=False), "没有读到任何格子：翻页没有反应"), (FakeList(LIST, selected=1), "托盘里有已选的食材"),
], ids=["no stack, and no end", "something in the tray"])
def test_a_scan_that_fails_has_nothing_for_the_record_and_says_why(run, vision, why):
    done, report, logs, shown = run(vision)
    assert not done and report["status"] == "failed" and {name: report[name] for name in SAID} == NOTHING
    assert report["lines"][-1].startswith(why) and why in logs[-1] and shown[-1].startswith("库存扫描未完成\n" + why)


def test_an_empty_list_that_was_seen_whole_says_that_there_is_nothing(run):
    done, report, _, _ = run(FakeList([]))
    assert done and {name: report[name] for name in SAID} == {**NOTHING, "whole": True}


def test_a_scan_of_a_part_says_why_first(run):
    why = "翻页没有反应，说不准列表是不是到头了"
    done, report, logs, shown = run(FakeList([[(0, "草鱼", 2, 3), (0, None, 0, 2)]], shows_its_end=False))
    assert done and report["whole"] is False
    assert logs[-1] == ("库存扫描只覆盖了列表的一部分：看到 1 种食材，没看到的保留上次的数量并标为未覆盖，"
                        f"接着存进默认记录（未识别到账号）的料理记录。注意：没有覆盖整个列表：{why}；1 格食材图标没认出，记为未知。")
    assert why in shown[-1]


def test_a_scan_does_not_start_without_a_session(run):
    done, report, logs, _ = run(FakeList(LIST), {})
    assert (done, report, logs) == (False, None, ["库存扫描未开始：库存扫描缺少有效的会话编号。"])


class StoveOps:
    """A stove with four stacks: selecting one shows its card and puts a minus on it, the minus
    takes it out again. The cursor hides what lies under it."""

    can_move = True
    STACK, OTHER = (COLUMN_X[1], 171), (COLUMN_X[2], 171)

    def __init__(self, text="草鱼", *, before="", minus_after=0, sticks=0, refused=False, stale=0, wrong=None):
        self.text, self.card = text, before
        self.minus_after, self.sticks, self.refused, self.stale = minus_after, sticks, refused, stale
        self.lands = wrong or self.STACK
        self.selected, self.cursor, self.clicks, self.looks = None, None, [], 0
        self.logs = []
        self.stopped = False

    def minus(self):
        return self.lands[0] + 13, self.lands[1] - 24

    def observe(self):
        frame = np.full((720, 1280, 3), LIST_BACKGROUND, np.uint8)
        for x in COLUMN_X:
            cv2.circle(frame, (x, 171), RING_RADIUS, SWATCHES[0], -1)
        if self.selected is not None:
            self.looks += 1
            if self.looks > self.minus_after and self.cursor != self.minus():
                x, y = self.minus()
                cv2.circle(frame, (x, y), 13, (70, 130, 230), -1)
                cv2.rectangle(frame, (x - 6, y - 2), (x + 6, y + 2), (210, 235, 245), -1)
        return Observation(frame)

    def read(self, image, roi, **kwargs):
        assert roi[:2] == DETAIL_NAME_AREA[:2]
        text = self.card.pop(0) if isinstance(self.card, list) and len(self.card) > 1 else self.card
        text = text[0] if isinstance(text, list) else text
        return [TextHit(text, 0.9)] if text else []

    def click(self, x, y, *, post_delay=0.45, basis=None):
        if self.stale:
            self.stale -= 1
            return STALE
        self.clicks.append((x, y))
        self.cursor = x, y
        if self.selected is not None and (x, y) == self.minus():
            if self.sticks:
                self.sticks -= 1
            else:
                self.selected = None
        elif (x, y) == self.STACK:
            self.card = self.text
            self.selected = None if self.refused else self.lands
        return Command(Sent.SENT)

    def move(self, x, y, *, basis=None):
        self.cursor = x, y
        return Command(Sent.SENT)

    def wait(self, seconds):
        pass

    def log(self, text):
        self.logs.append(text)


class ReadCardTest(unittest.TestCase):
    def read(self, ops, names=("草鱼", "女神鸟尾蛤")):
        vision = IngredientListVision(ops, SimpleNamespace())  # type: ignore[arg-type]
        name, text, seen = vision.read_card(ops.observe(), Cell(0, None, 0, 4, ops.STACK), names)
        self.assertIsNone(ops.selected, "nothing may stay in the tray")
        self.assertEqual(seen.frame.shape, (720, 1280, 3))
        return name, text

    def test_the_name_is_read_and_the_stack_taken_out_with_its_minus(self):
        ops = StoveOps()
        self.assertEqual(self.read(ops), ("草鱼", "草鱼"))
        self.assertEqual(ops.clicks, [ops.STACK, ops.minus()])
        self.assertNotEqual(ops.cursor, ops.minus())  # off the stack: it would hide a minus still there

    def test_a_card_that_said_the_same_before_counts_with_a_minus(self):
        self.assertEqual(self.read(StoveOps(before="草鱼")), ("草鱼", "草鱼"))

    def test_a_card_that_changes_after_the_minus_shows_is_waited_for(self):
        names = ("草鱼", "鲫鱼")
        late = StoveOps(["鲫鱼", "鲫鱼", "鲫鱼", "草鱼", "草鱼"], before="鲫鱼")
        self.assertEqual(self.read(late, names), ("草鱼", "草鱼"))

    def test_two_looks_running_must_read_the_same_name(self):
        self.assertEqual(self.read(StoveOps(["草", "草鱼", "草", "草鱼", "草鱼"]))[0], "草鱼")
        self.assertIsNone(self.read(StoveOps(["草鱼", "鱼"] * 20))[0])

    def test_a_name_of_another_rarity_is_only_reported(self):
        self.assertEqual(self.read(StoveOps("小麦")), (None, "小麦"))

    def test_rare_characters_are_read_as_ocr_gives_them(self):
        self.assertEqual(self.read(StoveOps("女神乌尾蛤"))[0], "女神鸟尾蛤")
        for names in MaterialIndex.load().candidates().values():
            self.assertEqual(len({name.translate(MISREAD) for name in names}), len(names))

    def test_a_minus_that_comes_late_is_still_clicked(self):
        ops = StoveOps(minus_after=6)
        self.assertEqual(self.read(ops)[0], "草鱼")
        self.assertEqual(ops.clicks, [ops.STACK, ops.minus()])

    def test_a_stack_the_tool_does_not_take_is_named_by_a_new_card_only(self):
        self.assertEqual(self.read(StoveOps(refused=True)), ("草鱼", "草鱼"))
        self.assertEqual(self.read(StoveOps(refused=True, before="草鱼")), (None, "草鱼"))
        self.assertEqual(self.read(StoveOps("", refused=True)), (None, ""))

    def test_a_minus_that_did_not_work_is_clicked_again_and_then_given_up(self):
        ops = StoveOps(sticks=1)
        self.assertEqual(self.read(ops)[0], "草鱼")
        self.assertEqual(ops.clicks, [ops.STACK, ops.minus(), ops.minus()])
        with self.assertRaisesRegex(TrayNotEmpty, "手动清空托盘"):
            self.read(StoveOps(sticks=9))

    def test_a_minus_gone_from_a_newer_picture_is_not_clicked_where_it_was(self):
        ops = StoveOps()
        click = ops.click

        def taken_out(x, y, **kwargs):
            if ops.selected is None:
                return click(x, y, **kwargs)
            ops.selected = None  # by the user, just before the click went out
            return STALE
        ops.click = taken_out
        self.assertEqual(self.read(ops)[0], "草鱼")
        self.assertEqual(ops.clicks, [ops.STACK])

    def test_a_minus_that_is_never_clicked_leaves_the_tray_to_the_user(self):
        ops = StoveOps()
        click = ops.click
        ops.click = lambda x, y, **kwargs: click(x, y, **kwargs) if ops.selected is None else STALE
        with self.assertRaisesRegex(TrayNotEmpty, "画面一再过期.*手动清空托盘"):
            self.read(ops)
        self.assertEqual(ops.clicks, [ops.STACK])

    def test_a_minus_on_another_stack_is_clicked_too(self):
        for late in (0, 3):
            ops = StoveOps(wrong=StoveOps.OTHER, minus_after=late)
            # The card is that of the other stack: it says nothing about the one that was meant.
            self.assertEqual(self.read(ops), (None, ""))
            self.assertEqual(ops.clicks, [ops.STACK, (StoveOps.OTHER[0] + 13, StoveOps.OTHER[1] - 24)])
            self.assertTrue(any("别的格子" in text for text in ops.logs))

    def test_a_stale_click_is_aimed_again_and_never_at_another_stack(self):
        self.assertEqual(self.read(StoveOps(stale=2))[0], "草鱼")
        with self.assertRaises(DetectionFailed):
            self.read(StoveOps(stale=9))
        ops = StoveOps(stale=1)
        first = ops.observe()
        blank_list = Observation(np.full((720, 1280, 3), LIST_BACKGROUND, np.uint8))
        vision = IngredientListVision(ops, SimpleNamespace())  # type: ignore[arg-type]
        with patch.object(ops, "observe", return_value=blank_list):
            self.assertEqual(vision.read_card(first, Cell(0, None, 0, 4, ops.STACK), ("草鱼",)), (None, "", blank_list))
        self.assertEqual(ops.clicks, [])

    def test_a_stop_sends_nothing_more(self):
        ops = StoveOps()
        ops.stopped = True
        with self.assertRaises(TaskStopped):
            self.read(ops)
        self.assertEqual(ops.clicks, [])


class ExploreListLayoutTest(unittest.TestCase):
    """The 探索菜肴 page draws the list 70 px lower, its band ending 46 px lower and its track
    39 px lower (screenshots of 2026-12-20)."""

    @staticmethod
    def frame(rows, thumb):
        frame = np.full((720, 1280, 3), LIST_BACKGROUND, np.uint8)
        for y in rows:
            for x in COLUMN_X:
                cv2.circle(frame, (x, y), 29, tuple(int(v) for v in SWATCHES[0]), -1)
        frame[:, 700:] = (40, 60, 30)  # the scene right of the panel
        frame[thumb[0]:thumb[1] + 1, 383:388] = THUMB_COLOR
        return frame

    def test_rings_thumb_and_cut_edge_where_the_explore_page_draws_them(self):
        from obsyc.agent.cooking.vision.ingredient_grid import EXPLORE_LIST, FREE_LIST

        frame = self.frame([243, 313, 640], (209, 254))
        cells = cell_centers(frame, EXPLORE_LIST)
        self.assertEqual(sorted({center[1] for _, center, _ in cells}), [243, 313, 640])
        cut = frame.copy()
        cut[EXPLORE_LIST.view[1]:, :700] = (212, 234, 236)  # the band ends: the last row is cut there
        clipped = {center[1]: edge for _, center, edge in cell_centers(cut, EXPLORE_LIST)}
        self.assertEqual((clipped.get(243), clipped.get(313)), (None, None))
        self.assertEqual(clipped.get(640), "bottom")
        self.assertEqual(list_thumb(frame, EXPLORE_LIST), (209, 254))
        self.assertEqual((EXPLORE_LIST.track, EXPLORE_LIST.view), ((210, 655), (206, 657)))
        self.assertLess(EXPLORE_LIST.page_shift, FREE_LIST.page_shift)  # a shorter band a page

    def test_the_strip_arrow_below_the_sixth_category_scrolls_to_vegetables(self):
        """Run of 2026-12-20 11:44: 谷物 selected, 蔬菜类 under the strip's down arrow at 636."""
        from obsyc.agent.cooking.ingredients.l2.ingredient_list import STRIP_STEP, strip_position
        from obsyc.agent.cooking.vision.ingredient_grid import EXPLORE_LIST

        panel = np.full((720, 1280, 3), (212, 234, 236), np.uint8)
        cv2.rectangle(panel, (39, 549), (87, 597), (30, 50, 80), -1)  # the selected 谷物 at 573
        cv2.rectangle(panel, (58, 630), (73, 642), (60, 200, 245), -1)  # the yellow down arrow
        self.assertEqual(EXPLORE_LIST.strip, (203, 636, 250))
        self.assertEqual(strip_position(panel, 5, 4, EXPLORE_LIST), (573 - STRIP_STEP, False))
        self.assertEqual(strip_position(panel, 5, 6, EXPLORE_LIST), (636, True))


    def test_a_strip_scrolled_past_the_selected_category_is_read_from_its_icons(self):
        """Run of 2026-12-20 16:21: the 探索菜肴 page of 番笋红宋汤 opened on 全部 with the strip
        scrolled one category down, so 水果类 to 其他 sat at 222, 286, ... 610, no arrows and no
        selected box in view; clicking where a strip at its top puts them (250 and down) missed
        蔬菜类 and 水果类."""
        from obsyc.agent.cooking.ingredients.l2.ingredient_list import strip_icons, strip_position
        from obsyc.agent.cooking.vision.ingredient_grid import EXPLORE_LIST

        panel = np.full((720, 1280, 3), (212, 234, 236), np.uint8)
        centres = [222, 286, 349, 415, 480, 545, 610]
        for y in centres:
            cv2.circle(panel, (63, y), 16, (39, 65, 89), -1)  # the dark icons
        self.assertEqual(strip_icons(panel, EXPLORE_LIST), centres)
        # 全部 (0) is selected and out of view: the icons are 水果类 (1) to 其他 (7).
        self.assertEqual(strip_position(panel, 0, 6, EXPLORE_LIST), (545, False))  # 蔬菜类
        self.assertEqual(strip_position(panel, 0, 1, EXPLORE_LIST), (222, False))  # 水果类
        self.assertEqual(strip_position(panel, 0, 7, EXPLORE_LIST), (610, False))  # 其他
        # 其他 (7) selected and out of view: the strip is at its top, 全部 first.
        self.assertEqual(strip_position(panel, 7, 6, EXPLORE_LIST), (610, False))
        self.assertEqual(strip_position(panel, 7, 0, EXPLORE_LIST), (222, False))
        # Back to 全部 from 水果类 at the top: scroll the strip (drag) instead of guessing.
        self.assertEqual(strip_position(panel, 0, 0, EXPLORE_LIST), (203, True))

    def test_a_category_selected_at_the_edge_of_a_strip_without_arrows(self):
        """The 探索菜肴 page's strip has no arrows. 水果类 selected at 222: its box reaches above
        the strip's top (203) and is still read; the one at 222 can be clicked, and 全部, hidden
        above, is reached by dragging the strip. The same at the bottom for 其他."""
        from obsyc.agent.cooking.ingredients.l2.ingredient_list import STRIP_STEP, strip_position
        from obsyc.agent.cooking.vision.ingredient_grid import EXPLORE_LIST

        panel = np.full((720, 1280, 3), (212, 234, 236), np.uint8)
        cv2.rectangle(panel, (39, 198), (87, 246), (30, 50, 80), -1)  # the selected 水果类 at 222
        self.assertEqual(strip_position(panel, 1, 2, EXPLORE_LIST), (222 + STRIP_STEP, False))
        self.assertEqual(strip_position(panel, 1, 0, EXPLORE_LIST), (203, True))
        panel = np.full((720, 1280, 3), (212, 234, 236), np.uint8)
        cv2.rectangle(panel, (39, 586), (87, 634), (30, 50, 80), -1)  # the selected 蔬菜类 at 610
        self.assertEqual(strip_position(panel, 6, 5, EXPLORE_LIST), (610 - STRIP_STEP, False))
        self.assertEqual(strip_position(panel, 6, 7, EXPLORE_LIST), (636, True))  # 其他 below: drag


class FakeOps:
    """A scripted L1: frames to observe, texts to read, and what each input returns.

    ``results`` maps an input name to the ``Sent`` state of its ``Command`` (``Sent.SENT`` by
    default), or to a list of states used in turn; ``stop_after`` names an input after which
    a stop arrives, as when the user stops during the input's wait."""

    stopped = False

    def __init__(self, frames, texts=(), *, results=None, stop_after=None, stop_on_wait=False, scales=(1.0, 1.0)):
        self.frames = list(frames)
        self.texts = list(texts)
        self.results = dict(results or {})
        self.stop_after = stop_after
        self.stop_on_wait = stop_on_wait
        self.scales = scales
        self.sent = []
        self.refused = []
        self.bases = []
        self.logs = []
        self.rois = []

    def _send(self, name, *details, basis=None):
        state = self.results.get(name, Sent.SENT)
        if isinstance(state, list):
            state = state.pop(0) if len(state) > 1 else state[0]
        command = state if isinstance(state, Command) else Command(state)
        self.bases.append(basis)
        if command.stale:
            self.refused.append(name)  # L1 sends nothing aimed from a stale picture
            return command
        self.sent.append((name, *details))
        if name == self.stop_after:
            self.stopped = True
        return command

    def observe(self):
        frame = self.frames.pop(0) if len(self.frames) > 1 else self.frames[0]
        return Observation(frame, self.scales)

    def read(self, image, roi, **kwargs):
        self.rois.append(roi)
        return [TextHit(self.texts.pop(0), 0.99)] if self.texts else []

    def native_wheel(self, x, y, *, delta, basis=None):
        return self._send("native_wheel", delta, basis=basis)

    def wheel(self, x, y, *, dy, ticks, basis=None):
        return self._send("wheel", dy, ticks, basis=basis)

    def drag(self, start, end, *, duration_ms, end_hold_ms=0, basis=None):
        return self._send("drag", start, end, basis=basis)

    def click(self, x, y, *, post_delay=0.45, basis=None):
        return self._send("click", x, y, basis=basis)

    def native_click(self, x, y, *, basis=None):
        return self._send("native_click", x, y, basis=basis)

    def wait(self, seconds):
        if self.stop_on_wait:
            self.stopped = True

    def log(self, text):
        self.logs.append(text)


def list_frame(thumb):
    frame = np.full((720, 1280, 3), (230, 240, 245), np.uint8)
    frame[140:617, TRACK_X] = (204, 225, 228)
    if thumb:
        frame[thumb[0]:thumb[1] + 1, TRACK_X] = (184, 207, 212)
    return frame


def short_list(rows, *, columns=4, track=False, dx=0):
    """A free-cooking panel with ``rows`` full rows of stacks and no scroll thumb; the cells it shows.
    ``dx`` moves every stack right, as a recording can be a pixel or two off the measured grid."""
    frame = np.full((720, 1280, 3), LIST_BACKGROUND, np.uint8)
    if track:
        frame[140:617, TRACK_X] = (204, 225, 228)
    cells = []
    for row in range(rows):
        for column in range(columns if row == rows - 1 else 4):
            center = (COLUMN_X[column] + dx, round(171 + row * ROW_PITCH))
            cv2.circle(frame, center, RING_RADIUS, SWATCHES[1], -1)
            cells.append(Cell(1, "小麦", 0, 2, center))
    return frame, cells


class VisionTest(unittest.TestCase):
    def test_stack_crops_are_never_masked(self):
        # The scan reads counts from them, and the first row lies where a diagnostic picture hides the phone's UID.
        panel = np.full((720, 1280, 3), 200, np.uint8)
        for x in COLUMN_X:
            self.assertEqual(stack_crop(panel, (x, 171)).min(), 200)

    def test_cell_centers_flag_a_ring_cut_by_the_lower_edge(self):
        frame = list_frame(None)
        for y in (300, 600):
            cv2.circle(frame, (136, y), 28, SWATCHES[1], -1)
        frame[612:658, 79:377] = (230, 240, 245)
        found = {center[1] // 10: clipped for _, center, clipped in cell_centers(frame)}
        self.assertEqual(found.pop(30), None)
        self.assertEqual(list(found.values()), ["bottom"])

    @staticmethod
    def crab(frame, center, legs=5, width=6):
        """An icon like a crab's: a body with legs that reach over the edge of the disc."""
        cv2.circle(frame, center, 17, (60, 110, 190), -1)
        for turn in range(legs):
            angle = 2 * np.pi * (turn + 0.5) / legs
            tip = (round(center[0] + 33 * np.cos(angle)), round(center[1] + 33 * np.sin(angle)))
            cv2.line(frame, center, tip, (60, 110, 190), width)

    def test_a_stack_whose_icon_cuts_its_ring_is_found_from_the_grid(self):
        for dx in (0, 2):
            for rank in range(len(SWATCHES)):
                frame, cells = short_list(5, columns=2, dx=dx)
                spots = [cells[index].center for index in (0, 6, 13, 17)]  # corners, the middle, the last stack
                for spot in spots:
                    cv2.circle(frame, spot, RING_RADIUS, SWATCHES[rank], -1)
                    self.crab(frame, spot)
                with patch("obsyc.agent.cooking.vision.ingredient_grid._covered_rings", return_value=[]):
                    self.assertEqual(len(cell_centers(frame)), len(cells) - len(spots))  # no ring of their own
                found = cell_centers(frame)
                self.assertEqual(len(found), len(cells))  # and nothing at the two free spots of the last row
                for spot in spots:
                    near = [item for item in found if abs(item[1][0] - spot[0]) <= 2 and abs(item[1][1] - spot[1]) <= 2]
                    self.assertEqual([(item[0], item[2]) for item in near], [(rank, None)])

    def test_a_cut_ring_gives_the_grid_centre_so_its_stars_are_read(self):
        for dx in (0, 2):
            frame, cells = short_list(5, columns=2, dx=dx)
            spot = cells[6].center
            cv2.circle(frame, spot, RING_RADIUS, SWATCHES[0], -1)
            self.crab(frame, spot)
            frame[spot[1] - 6:spot[1] + 6, spot[0] + 21:spot[0] + 34] = (60, 110, 190)  # cut more on one side
            for x, y in ((-17, -23), (-23, -17), (-10, -26)):
                cv2.rectangle(frame, (spot[0] + x - 2, spot[1] + y - 2), (spot[0] + x + 2, spot[1] + y + 2),
                              (215, 250, 250), -1)
            found = [center for _, center, _ in cell_centers(frame) if abs(center[0] - spot[0]) < 9
                     and abs(center[1] - spot[1]) < 9]
            self.assertEqual(found, [spot])
            self.assertEqual(stack_stars(frame, found[0]), 3)

    def test_a_leg_beside_a_single_digit_is_not_its_tens(self):
        center = (204, 300)

        def count(right, *texts):
            frame = list_frame(None)
            cv2.circle(frame, center, RING_RADIUS, SWATCHES[0], -1)
            cv2.rectangle(frame, (center[0] + right - 6, center[1] + 11), (center[0] + right, center[1] + 22),
                          (40, 60, 80), -1)
            vision = IngredientListVision(FakeOps([frame], texts), pictures=None)  # type: ignore[arg-type]
            return vision._count(frame, center, 1.0)
        self.assertEqual(count(21, "52", "2"), (2, True, False))  # the ink ends where one digit does
        self.assertEqual(count(21, "52", "52"), (None, True, False))  # the narrow look does not settle it
        self.assertEqual(count(24, "52"), (52, True, True))
        self.assertEqual(count(22, "21"), (21, True, True))  # a final 1 is narrow
        self.assertEqual(count(21, "2"), (2, True, True))
        # Ink that ends before a single digit does: one digit is all there can be.
        self.assertEqual(count(19, "2"), (2, True, True))
        self.assertEqual(count(19, "52", "2"), (2, True, False))
        # Realtest 2026-12-22, 37 read as 3 on one page: the ink goes on to where two digits end.
        self.assertEqual(count(24, "3", "3"), (None, True, False))
        self.assertEqual(count(24, "3", "37", "37"), (37, True, False))

    def test_free_spots_that_hold_no_whole_stack_stay_empty(self):
        frame, cells = short_list(4, columns=1)
        free = [(COLUMN_X[column], round(171 + 3 * ROW_PITCH)) for column in (1, 2, 3)]
        cv2.circle(frame, free[0], RING_RADIUS, SWATCHES[0], -1)
        cv2.rectangle(frame, (free[0][0] - 40, free[0][1] - 40), (free[0][0] + 40, free[0][1] + 4), (60, 110, 190), -1)
        cv2.rectangle(frame, (free[2][0] - 36, free[2][1] - 36), (free[2][0] + 36, free[2][1] + 36), SWATCHES[0], -1)
        self.assertEqual(len(cell_centers(frame)), len(cells))

    def test_one_ring_alone_does_not_say_where_the_rows_are(self):
        frame = list_frame(None)
        cv2.circle(frame, (COLUMN_X[0], 171), RING_RADIUS, SWATCHES[1], -1)
        cv2.circle(frame, (COLUMN_X[1], 171), RING_RADIUS, SWATCHES[1], -1)
        self.crab(frame, (COLUMN_X[1], 171))
        self.assertEqual(len(cell_centers(frame)), 1)

    def test_rank_matcher_names_an_outlined_icon_and_refuses_a_tie(self):
        icons = np.zeros((3, 64, 64, 4), np.uint8)
        cv2.circle(icons[0], (32, 32), 22, (40, 60, 220, 255), -1)  # red disc
        cv2.rectangle(icons[1], (12, 16), (52, 48), (200, 120, 40, 255), -1)  # blue block
        cv2.fillPoly(icons[2], [np.array([(32, 8), (56, 54), (8, 54)])], (60, 180, 60, 255))  # green triangle
        names = ["红点", "蓝块", "绿角"]
        panel = np.full((720, 1280, 3), (230, 240, 245), np.uint8)
        cv2.circle(panel, (204, 300), 29, SWATCHES[0], -1)
        # The cooking list draws the icon with a dark outline the atlas lacks.
        icon = cv2.resize(icons[1], (58, 58), interpolation=cv2.INTER_AREA)
        alpha = icon[..., 3:] / 255
        outline = cv2.dilate((alpha[..., 0] > .5).astype(np.uint8), np.ones((5, 5), np.uint8))
        area = panel[271:329, 175:233]
        area[outline > 0] = (50, 70, 85)
        area[:] = (icon[..., :3] * alpha + area * (1 - alpha)).astype(np.uint8)
        matcher = RankMatcher(names, icons, {0: frozenset(names)})
        self.assertEqual(matcher.identify(panel, (204, 300), 0), "蓝块")
        self.assertIsNone(matcher.identify(panel, (204, 300), 1))  # no candidates of that rank
        twins = np.stack([icons[1], icons[1], icons[0]])
        self.assertIsNone(RankMatcher(names, twins, {0: frozenset(names)}).identify(panel, (204, 300), 0))

    def test_overlay_thumbnails_keep_the_latest_pictures(self):
        pictures = [np.full((80, 80, 3), i, np.uint8) for i in range(MAX_PICTURES + 2)]
        thumbs = _thumbnails(pictures, 45)
        self.assertEqual(len(thumbs), MAX_PICTURES)
        self.assertEqual(thumbs[0].shape, (45, 45, 4))
        self.assertEqual(int(thumbs[-1][0, 0, 0]), MAX_PICTURES + 1)

    def test_an_overlay_that_cannot_draw_is_hidden_and_logged_once(self):
        class Broken:
            hidden = 0

            def show(self, hwnd, text, images):
                raise RuntimeError("无法提交进度窗口画面。")

            def hide(self):
                self.hidden += 1

        logs = []
        overlay = Broken()
        show = guarded(SimpleNamespace(log=logs.append), overlay, 1, service=lambda: None, foreground=lambda hwnd: True)
        show("第 1 屏")
        show("第 2 屏")
        self.assertEqual(overlay.hidden, 2)
        self.assertEqual(len(logs), 1)
        self.assertIn("任务照常进行", logs[0])

    def test_a_stop_is_never_taken_for_a_drawing_failure(self):
        def stopped(hwnd):
            raise TaskStopped("任务已停止")  # a ValueError, like many drawing failures

        show = guarded(SimpleNamespace(log=print), SimpleNamespace(hide=lambda: None), 1,
                       service=lambda: None, foreground=stopped)
        with self.assertRaises(TaskStopped):
            show("第 1 屏")

    def test_thumb(self):
        self.assertEqual(list_thumb(list_frame((200, 255))), (200, 255))
        self.assertIsNone(list_thumb(list_frame(None)))

    def test_an_uncertain_foreground_click_on_a_category_is_retried_only_if_nothing_changed(self):
        frame = list_frame((140, 195))
        # (header reads, foreground click result, inputs expected)
        cases = (
            (["水果类"] * 4 + ["全部"], Sent.UNCERTAIN, ["click", "native_click", "click"]),
            (["水果类"] * 3 + ["全部"] * 2, Sent.UNCERTAIN, ["click", "native_click"]),
            (["水果类"] * 3 + ["全部"], Sent.NOT_SENT, ["click", "native_click", "click"]),
            (["水果类"] * 3 + ["全部"], Sent.SENT, ["click", "native_click"]),
        )
        for texts, state, expected in cases:
            with self.subTest(state=state, texts=texts):
                ops = FakeOps([frame], texts=texts, results={"native_click": state})
                vision = IngredientListVision(ops, pictures=None)  # type: ignore[arg-type]
                vision.select_category(0, "全部")
                self.assertEqual([call[0] for call in ops.sent], expected)

    def test_a_stale_category_click_looks_again_before_clicking(self):
        frame = list_frame((140, 195))
        ops = FakeOps([frame], texts=["水果类", "水果类", "全部"], results={"click": [STALE, Sent.SENT]})
        vision = IngredientListVision(ops, pictures=None)  # type: ignore[arg-type]
        vision.select_category(0, "全部")
        self.assertEqual(([call[0] for call in ops.sent], ops.refused), (["click"], ["click"]))
        first, second = ops.bases
        self.assertIsNotNone(first)
        self.assertIsNot(first, second)  # aimed again from the fresh picture, its header read again

    def test_a_stop_after_a_category_click_clicks_no_more(self):
        frame = list_frame((140, 195))
        ops = FakeOps([frame], texts=["水果类", "水果类"], stop_on_wait=True)
        vision = IngredientListVision(ops, pictures=None)  # type: ignore[arg-type]
        with self.assertRaises(TaskStopped):
            vision.select_category(0, "全部")
        self.assertEqual([call[0] for call in ops.sent], ["click"])

    def test_backup_ocr_takes_only_counts_a_stack_can_show(self):
        panel = np.full((720, 1280, 3), LIST_BACKGROUND, np.uint8)
        center = (COLUMN_X[1], 241)
        cv2.circle(panel, center, RING_RADIUS, SWATCHES[0], -1)
        x, y = center
        for read, expected in (("7", 7), ("46", 46), ("1", None), ("0", None), ("05", None), ("120", None)):
            panel[y - CROP:y + CROP, x - CROP:x + CROP] = count_crop("46" if expected == 46 else "7")
            with self.subTest(read=read):
                vision = IngredientListVision(FakeOps([panel], [read] * 3), pictures=None)  # type: ignore[arg-type]
                self.assertEqual(vision.count_at(panel, center, 1.0), expected)


@unittest.skipUnless(os.environ.get("OBSYC_TEST_FRAMES"), "needs recorded free-cooking frames (UID masked)")
class ReplayTest(unittest.TestCase):
    """Run with OBSYC_TEST_FRAMES pointing at 1280x720 PNGs of the 全部 list."""

    def test_recorded_pages_name_most_cells(self):
        import cv2

        from obsyc.agent.cooking.ingredient_pictures import ingredient_pictures

        atlas = ingredient_pictures().atlas
        vision = IngredientListVision(FakeOps([np.zeros((720, 1280, 3), np.uint8)]), atlas)  # type: ignore[arg-type]
        total = named = 0
        for path in sorted(Path(os.environ["OBSYC_TEST_FRAMES"]).glob("*.png")):
            cells = vision.cells(Observation(cv2.imread(str(path)))).cells
            total += len(cells)
            named += sum(c.name is not None for c in cells)
        self.assertGreater(total, 0)
        self.assertGreaterEqual(named / total, 0.9)


if __name__ == "__main__":
    unittest.main()

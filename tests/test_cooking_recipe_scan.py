"""扫描料理菜谱（重构版）: card proficiencies, header counts, the L3 tab walk and the report."""

from contextlib import nullcontext
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from obsyc.agent.layers.l1 import STALE, Command, Observation, Sent
from obsyc.agent.cooking.recipes.l2.recipe_list import (
    PENDING,
    RecipeCard,
    RecipePage,
    RecipeListVision,
    card_proficiency,
    parse_count,
)
from obsyc.agent.layers.l2.closed_loop import DetectionFailed, STALE_LOOKS
from obsyc.agent.cooking.vision.dish_pictures import DishAtlas, DishGuess
from obsyc.agent.cooking.vision.recipe_cards import CARD_ROW_PITCH
from obsyc.agent.shared.item_icons import DISH_ATLAS
from obsyc.agent.cooking.recipes.l3.recipe_list import RECIPE_TABS, RecipeListMacros, TabReading
from obsyc.agent.layers.l3.coverage import Part, Whole
from obsyc.agent.layers.l3.failure import MacroFailed
from obsyc.agent.layers.l4 import task_report
from obsyc.agent.cooking.recipes.l4 import recipe_scan
from obsyc.agent.cooking.recipes.l4.recipe_scan import load_categories, recipe_changes, recipe_scan_task
from tests._stove_list import KitchenCards

CENTER = (200, 200)


def card_frame(paint):
    """A frame with a plain card whose bottom row (y 250-272, x 150-250) ``paint`` fills in."""
    frame = np.full((720, 1280, 3), (120, 130, 140), np.uint8)
    paint(frame)
    return frame


def hats(count, color=(200, 235, 240)):
    def paint(frame):
        for i in range(count):
            x = 160 + i * 22
            cv2.rectangle(frame, (x, 254), (x + 13, 265), color, -1)
    return paint


class CardTierTest(unittest.TestCase):
    def test_bottom_row_marks(self):
        def ribbon(frame):
            frame[250:272, 150:250] = (170, 160, 80)

        def badge(frame):
            cv2.rectangle(frame, (170, 252), (230, 270), (60, 170, 230), -1)

        self.assertEqual(card_proficiency(card_frame(ribbon), CENTER), PENDING)
        self.assertEqual(card_proficiency(card_frame(badge), CENTER), 4)
        for count in (1, 2, 3):
            self.assertEqual(card_proficiency(card_frame(hats(count)), CENTER), count)

    def test_dimmed_hats_are_counted_from_brightness(self):
        self.assertEqual(card_proficiency(card_frame(hats(2, color=(175, 180, 185))), CENTER), 2)

    def test_unclear_row_is_none(self):
        self.assertIsNone(card_proficiency(card_frame(lambda frame: None), CENTER))
        self.assertIsNone(card_proficiency(card_frame(hats(4)), CENTER))
        self.assertIsNone(card_proficiency(card_frame(lambda frame: None), (1270, 710)))

    def test_squeezed_capture_is_resized(self):
        frame = card_frame(hats(3))
        squeezed = cv2.resize(frame, (1280, 650), interpolation=cv2.INTER_AREA)
        center = (CENTER[0], round(CENTER[1] * 650 / 720))
        self.assertEqual(card_proficiency(squeezed, center, (1.0, 650 / 720)), 3)


class DishAtlasTest(unittest.TestCase):
    """The card's picture names the dish without a click, also on a squeezed (16:10) capture."""

    @classmethod
    def setUpClass(cls):
        atlas = DishAtlas.load()
        assert atlas is not None
        cls.atlas = atlas
        cls.names = [str(name) for name in np.load(DISH_ATLAS)["names"]][:40]

    def card(self, name, scales=(1.0, 1.0), fade=0.0):
        sx, sy = scales
        frame = np.full((720, 1280, 3), (190, 205, 120), np.uint8)
        icon = self.atlas._icons[name]
        w, h = round(62 * sx), round(62 * sy)
        small = cv2.resize(icon, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)
        alpha = small[..., 3:4] / 255.0
        x, y = 200 - w // 2, 300 - h // 2
        region = frame[y:y + h, x:x + w].astype(np.float32)
        art = small[..., :3] * (1 - fade) + 255 * fade
        frame[y:y + h, x:x + w] = (art * alpha + region * (1 - alpha)).astype(np.uint8)
        return frame

    def test_pictures_name_their_dish(self):
        for name in self.names[::7]:
            for scales, fade in (((1.0, 1.0), 0.0), ((1.0, 0.9), 0.0), ((1.0, 1.0), 0.45)):
                with self.subTest(name=name, scales=scales, fade=fade):
                    guess = self.atlas.guess(self.card(name, scales, fade), (200, 300), self.names, scales)
                    self.assertEqual(guess.name, name)
                    self.assertTrue(guess.confident, guess)

    def test_an_empty_card_is_not_named(self):
        frame = np.full((720, 1280, 3), (190, 205, 120), np.uint8)
        self.assertFalse(self.atlas.guess(frame, (200, 300), self.names).confident)
        self.assertEqual(DishAtlas.load(Path("/nonexistent.npz")), None)


class ParseCountTest(unittest.TestCase):
    def test_header_counts(self):
        self.assertEqual(parse_count("16/43"), (16, 43))
        self.assertEqual(parse_count(" 3／32 "), (3, 32))
        self.assertIsNone(parse_count("50/43"))
        self.assertIsNone(parse_count("16/"))
        self.assertIsNone(parse_count("宴客"))


class TabReadingTest(unittest.TestCase):
    """What of a tab may be unread although the list was seen from its top to its end."""

    def test_the_header_and_every_name_have_to_agree(self):
        reading = TabReading(0, "简单", "simple", (2, 44), {"甲": 1, "乙": 4, "丙": PENDING})
        self.assertEqual((reading.mastered, reading.unread), (2, None))
        reading.missed = 1
        self.assertEqual(reading.unread, "已掌握 2/2，有 1 张没读出菜名")
        self.assertIsNotNone(TabReading(0, "简单", "simple", (3, 44), {"甲": 1, "乙": 2}).unread)

    def test_the_secret_tab_has_no_count_but_lists_only_learned_recipes(self):
        self.assertIsNone(TabReading(3, "秘制", "secret", None, {"甲": 1}).unread)
        for reading in (TabReading(3, "秘制", "secret", None, {"甲": 1}, missed=1),
                        TabReading(3, "秘制", "secret", None, {"甲": 1}, padlocks=True),
                        TabReading(0, "简单", "simple", None, {"甲": 1})):
            self.assertEqual(reading.unread, "没有显示收集数")


class RecipeChangesTest(unittest.TestCase):
    CATEGORIES = {"simple": ["甲", "乙", "丙", "丁"], "secret": ["戊", "己"]}

    def test_complete_tab_locks_the_unread_and_pending_is_tier_zero(self):
        readings = [
            Whole(TabReading(0, "简单", "simple", (2, 4), {"甲": 1, "乙": None, "丙": PENDING})),
            Part(TabReading(3, "秘制", "secret", None, {"戊": 4}), "没有翻到列表底部"),
        ]
        unlocked, locked, notes = recipe_changes(readings, self.CATEGORIES)
        self.assertEqual(unlocked, {"甲": 1, "乙": None, "丙": 0, "戊": 4})
        self.assertEqual(locked, ["丁"])
        self.assertEqual(len(notes), 1)
        self.assertIn("秘制", notes[0])

    def test_secret_tab_read_to_the_end_locks_the_rest(self):
        readings = [Whole(TabReading(3, "秘制", "secret", None, {"戊": 4}))]
        unlocked, locked, notes = recipe_changes(readings, self.CATEGORIES)
        self.assertEqual((unlocked, locked, notes), ({"戊": 4}, ["己"], []))

    def test_a_tab_seen_in_part_leaves_the_unread_alone_and_says_why(self):
        # The count alone is not enough: it leaves out 待掌握 cards, which a walk that stopped early may not have reached.
        seen = TabReading(0, "简单", "simple", (2, 4), {"甲": 1, "乙": 2})
        unlocked, locked, notes = recipe_changes([Part(seen, "没有翻到列表底部")], self.CATEGORIES)
        self.assertEqual((unlocked, locked), ({"甲": 1, "乙": 2}, []))
        self.assertEqual(notes, ["「简单」没有翻到列表底部，未读到的菜不改记录"])

    def test_categories_match_the_tab_counts(self):
        categories = load_categories()
        self.assertEqual({name: len(categories[name]) for name in ("simple", "signature", "banquet", "secret")},
                         {"simple": 44, "signature": 43, "banquet": 32, "secret": 25})


class FakeRecipeList:
    """A tab with pages of named cards, one row of the list further each. ``pictures`` maps a card's dish to what its picture is
    taken for (absent: not sure), ``padlocks`` has the pages with a card that the cooking level locks."""

    task = property(lambda self: self)
    spot = staticmethod(RecipeListVision.spot)

    def __init__(self, pages, counts, *, unreadable=(), pictures=None, padlocks=()):
        self.pages = pages  # list of [(center, name, proficiency)]
        self.counts = counts
        self.unreadable = set(unreadable)
        self.pictures = pictures or {}
        self.padlocks = padlocks
        self.card_list = KitchenCards(self, lambda: len(self.pages), inputs=lambda: len(self.clicked))
        self.clicked = []
        self.selected = None
        self.stopped = False
        self.logs = []
        self.waits = []

    @property
    def index(self):
        """The page in view."""
        return round(self.card_list.at / CARD_ROW_PITCH)

    @index.setter
    def index(self, page):
        self.card_list.game.at = page * CARD_ROW_PITCH

    def observe(self):
        return Observation(np.zeros((720, 1280, 3), np.uint8))

    def wait(self, seconds):
        self.waits.append(seconds)

    def log(self, text):
        self.logs.append(text)

    def open_tab(self, index):
        return self.observe()

    def tab_header(self, observation, index):
        return True, self.counts

    def page(self, observation):
        index = self.card_list.page_on(observation)
        cards = tuple(RecipeCard(center, proficiency, False) for center, _, proficiency in self.pages[index])
        return RecipePage(cards, int(index in self.padlocks), None)

    def identify(self, observation, card, names):
        name = next(name for center, name, _ in self.pages[self.index] if center == card.center)
        guessed = self.pictures.get(name)
        return DishGuess(guessed, 0.95, 0.4) if guessed else DishGuess(None, 0.3, 0.01)

    def select(self, observation, card):
        self.clicked.append(card.center)
        self.selected = next(name for center, name, _ in self.pages[self.index] if center == card.center)
        return self.observe()

    def selected_name(self, observation, names):
        return None if self.selected in self.unreadable else self.selected


def deaf(recipe_list, answers=0):
    """The game answers so many drags of the list, and then none."""
    goes = recipe_list.card_list.game.answer
    recipe_list.card_list.game.answer = lambda nth, by: goes(nth, by) if nth <= answers else 0.0
    return recipe_list


def reading_of(covered):
    """What was read, be that all of the tab or not."""
    return covered.all if isinstance(covered, Whole) else covered.seen


class TitleLagTest(unittest.TestCase):
    def test_a_title_still_naming_the_card_before_is_read_again(self):
        """The panel can lag the selection border: the same title for another card is read once more."""
        titles = iter(["甲", "甲", "乙"])
        waits = []
        recipe_list = type("Catalog", (), {
            "task": property(lambda self: self),
            "select": lambda self, observation, card: observation,
            "selected_name": lambda self, observation, names: next(titles),
            "wait": lambda self, seconds: waits.append(seconds),
            "observe": lambda self: "later",
        })()
        macros = RecipeListMacros(recipe_list, None)  # type: ignore[arg-type]
        self.assertEqual(macros.cards.title("now", RecipeCard((80, 170), PENDING, False), {"甲", "乙"})[0], "甲")
        self.assertEqual(macros.cards.title("now", RecipeCard((190, 170), PENDING, False), {"甲", "乙"}), ("乙", "later"))
        self.assertEqual(waits, [0.25])


class ReadTabTest(unittest.TestCase):
    PAGES = [
        [((80, 170), "甲", 1), ((190, 170), "乙", PENDING), ((80, 324), "丙", 4)],
        [((80, 170), "丙", 4), ((190, 170), "丁", 2)],
    ]

    def test_a_tab_that_does_not_show_where_it_ends_is_a_part(self):
        # It springs back when it is pulled, and nothing tells that from a game that does not answer.
        recipe_list = FakeRecipeList(self.PAGES[:1], (2, 44))
        recipe_list.card_list.bar_reads = False
        covered = RecipeListMacros(recipe_list, None).read_tab(3, {"甲", "乙", "丙", "丁"}, lambda reading: None)
        assert isinstance(covered, Part)  # nothing is locked from it, although the count is right
        self.assertEqual((covered.seen.proficiencies, covered.missing),
                         ({"甲": 1, "乙": PENDING, "丙": 4}, "翻页没有反应，说不准列表是不是到头了"))

    def test_a_short_tab_whose_bottom_shows_ends_there(self):
        recipe_list = FakeRecipeList(self.PAGES[:1], (2, 44))
        covered = RecipeListMacros(recipe_list, None).read_tab(3, {"甲", "乙", "丙"}, lambda reading: None)
        self.assertEqual((type(covered), recipe_list.card_list.turns), (Whole, []))

    def test_each_card_is_clicked_once_and_the_tab_is_complete(self):
        recipe_list = FakeRecipeList(self.PAGES, (3, 44))
        recipe_list.index = 1  # the tab opens where it was left; the walk starts from the top
        progress = []
        covered = RecipeListMacros(recipe_list, None).read_tab(0, {"甲", "乙", "丙", "丁"}, progress.append)
        assert isinstance(covered, Whole)
        self.assertEqual(covered.all.proficiencies, {"甲": 1, "乙": PENDING, "丙": 4, "丁": 2})
        self.assertEqual(len(recipe_list.clicked), 4)
        self.assertEqual(len(progress), 4)

    def test_each_click_on_a_page_is_aimed_from_the_picture_the_click_before_took(self):
        # A click makes the page's picture stale. The next card is aimed from the picture the
        # last selection took, so no screenshot is added for it.
        recipe_list = FakeRecipeList(self.PAGES, (3, 44))
        given, taken = [], []
        select = recipe_list.select

        def recording(observation, card):
            given.append(observation)
            taken.append(select(observation, card))
            return taken[-1]

        recipe_list.select = recording  # type: ignore[method-assign]
        RecipeListMacros(recipe_list, None).read_tab(0, {"甲", "乙", "丙", "丁"}, lambda reading: None)  # type: ignore[arg-type]
        self.assertEqual(len(given), 4)  # 甲 乙 丙 on the first page, 丁 on the second
        self.assertIs(given[1], taken[0])
        self.assertIs(given[2], taken[1])
        self.assertIsNot(given[3], taken[2])  # a new page starts from its own picture

    def test_an_unread_name_keeps_the_tab_incomplete(self):
        recipe_list = FakeRecipeList(self.PAGES, (3, 44), unreadable={"丁"})
        covered = RecipeListMacros(recipe_list, None).read_tab(0, {"甲", "乙", "丙", "丁"}, lambda reading: None)
        assert isinstance(covered, Part)
        self.assertEqual((covered.seen.missed, covered.missing), (1, "已掌握 2/3，有 1 张没读出菜名"))

    def test_pictures_name_cards_after_one_checked_click(self):
        names = {"甲", "乙", "丙", "丁"}
        recipe_list = FakeRecipeList(self.PAGES, (3, 44), pictures={name: name for name in names})
        covered = RecipeListMacros(recipe_list, None).read_tab(0, names, lambda reading: None)
        assert isinstance(covered, Whole)
        self.assertEqual(covered.all.proficiencies, {"甲": 1, "乙": PENDING, "丙": 4, "丁": 2})
        self.assertEqual(len(recipe_list.clicked), 1)  # only the first, to check the pictures

    def test_a_wrong_picture_switches_back_to_clicking(self):
        names = {"甲", "乙", "丙", "丁"}
        recipe_list = FakeRecipeList(self.PAGES, (3, 44), pictures={"甲": "丁", "乙": "乙", "丙": "丙", "丁": "丁"})
        macros = RecipeListMacros(recipe_list, None)
        covered = macros.read_tab(0, names, lambda reading: None)
        self.assertFalse(macros.cards.trust_pictures)
        self.assertEqual(reading_of(covered).proficiencies, {"甲": 1, "乙": PENDING, "丙": 4, "丁": 2})
        self.assertEqual(len(recipe_list.clicked), 4)

    def test_a_dish_claimed_twice_on_a_page_is_clicked(self):
        names = {"甲", "乙", "丙", "丁"}
        recipe_list = FakeRecipeList(self.PAGES, (3, 44), pictures={"甲": "甲", "乙": "丙", "丙": "丙", "丁": "丁"})
        macros = RecipeListMacros(recipe_list, None)
        covered = macros.read_tab(0, names, lambda reading: None)
        self.assertTrue(macros.cards.trust_pictures)
        self.assertEqual(reading_of(covered).proficiencies, {"甲": 1, "乙": PENDING, "丙": 4, "丁": 2})
        self.assertEqual(recipe_list.clicked, [(80, 170), (190, 170), (80, 324)])

    def test_select_dish_clicks_only_the_dish_it_looks_for(self):
        names = {"甲", "乙", "丙", "丁"}
        recipe_list = FakeRecipeList(self.PAGES, (3, 44), pictures={name: name for name in names})
        macros = RecipeListMacros(recipe_list, None)
        macros.cards._checked = True
        self.assertEqual(macros.select_dish("丁", "simple", names), Whole(True))
        self.assertEqual(recipe_list.clicked, [(190, 170)])
        self.assertEqual(recipe_list.selected, "丁")

    def test_a_pending_dish_is_looked_for_from_the_bottom_up(self):
        """Only 待掌握 cards are clicked, from the bottom; a page with a learned dish ends that."""
        pages = [
            [((80, 170), "甲", 1), ((190, 170), "乙", 2)],
            [((80, 170), "丙", 3), ((190, 324), "丁", PENDING)],
            [((80, 170), "戊", PENDING), ((190, 170), "己", PENDING), ((80, 324), "庚", 2)],
        ]
        names = {"甲", "乙", "丙", "丁", "戊", "己", "庚"}

        class Dimmed(FakeRecipeList):
            def page(self, observation):  # 庚: learned, short of ingredients (sorted below)
                return RecipePage(tuple(RecipeCard(center, proficiency, name == "庚")
                                         for center, name, proficiency in self.pages[self.index]), 0, None)

        recipe_list = Dimmed(pages, (3, 44))
        macros = RecipeListMacros(recipe_list, None)
        self.assertEqual(macros.select_dish("丁", "simple", names, pending=True), Whole(True))
        self.assertEqual(recipe_list.clicked, [(80, 170), (190, 170), (190, 324)])
        self.assertEqual(recipe_list.selected, "丁")
        # Not among them: the walk from the top follows.
        recipe_list = Dimmed(pages, (3, 44))
        macros = RecipeListMacros(recipe_list, None)
        self.assertEqual(macros.select_dish("乙", "simple", names, pending=True), Whole(True))
        self.assertEqual(recipe_list.clicked, [(80, 170), (190, 170), (190, 324), (80, 170), (190, 170)])
        self.assertEqual(recipe_list.selected, "乙")

    def test_a_list_that_does_not_move_is_read_in_part(self):
        names = {"甲", "乙", "丙", "丁"}
        for start, answers, read, missing in ((0, 0, {"甲", "乙", "丙"}, "翻页没有反应，说不准列表是不是到头了"),
                                              (1, 0, {"丙", "丁"}, "翻页没有反应，说不准列表是不是到头了")):
            with self.subTest(start=start):
                recipe_list = deaf(FakeRecipeList(self.PAGES, (3, 44)), answers)
                recipe_list.index = start
                covered = RecipeListMacros(recipe_list, None).read_tab(0, names, lambda reading: None)
                assert isinstance(covered, Part)
                self.assertEqual((set(covered.seen.proficiencies), covered.missing), (read, missing))

    def test_stop_propagates_and_is_not_read_as_a_failure(self):
        from obsyc.agent.task_control import TaskStopped
        recipe_list = FakeRecipeList(self.PAGES, (3, 44))
        recipe_list.stopped = True
        with self.assertRaises(TaskStopped):
            RecipeListMacros(recipe_list, None).read_tab(0, {"甲"}, lambda reading: None)
        with self.assertRaises(TaskStopped):
            RecipeListMacros(recipe_list, None).select_dish("甲", "simple", {"甲"}, pending=True)

    def test_a_picture_whose_title_does_not_read_leaves_the_check_to_the_next_card(self):
        names = {"甲", "乙", "丙", "丁"}
        recipe_list = FakeRecipeList(self.PAGES, (3, 44), unreadable={"甲"}, pictures={name: name for name in names})
        reading = reading_of(RecipeListMacros(recipe_list, None).read_tab(0, names, lambda reading: None))
        self.assertEqual((reading.missed, reading.proficiencies), (1, {"乙": PENDING, "丙": 4, "丁": 2}))
        self.assertEqual(recipe_list.clicked, [(80, 170), (190, 170)])

    def test_a_card_that_turns_out_another_dish_when_selected_is_passed_over(self):
        names = {"甲", "乙", "丙", "丁"}
        recipe_list = FakeRecipeList(self.PAGES, (3, 44), pictures={"甲": "甲", "乙": "丁", "丙": "丙", "丁": "丁"})
        macros = RecipeListMacros(recipe_list, None)
        self.assertEqual(macros.select_dish("丁", "simple", names), Whole(True))
        self.assertEqual((recipe_list.selected, recipe_list.index, macros.cards.trust_pictures), ("丁", 1, False))

    def test_a_tab_there_is_not_and_a_dish_not_listed_are_not_found(self):
        recipe_list = FakeRecipeList(self.PAGES, (3, 44))
        macros = RecipeListMacros(recipe_list, None)
        self.assertEqual(macros.select_dish("甲", "free", {"甲"}), Whole(False))
        self.assertEqual(recipe_list.clicked, [])
        self.assertEqual(macros.select_dish("戊", "simple", {"甲", "乙", "丙", "丁", "戊"}), Whole(False))

    def test_a_dish_is_not_listed_only_when_every_card_was_read(self):
        """A card that was not read may be the dish, and so may one further down."""
        names = {"甲", "乙", "丙", "丁", "戊"}
        pictures = {name: name for name in names}
        for recipe_list, why in (
            (FakeRecipeList(self.PAGES, (3, 44), unreadable={"乙"}), "已掌握 3/3，有 1 张没读出菜名"),
            (FakeRecipeList(self.PAGES, (4, 44)), "已掌握 3/4，有 0 张没读出菜名"),
            (deaf(FakeRecipeList(self.PAGES, (3, 44))), "翻页没有反应，说不准列表是不是到头了"),
            # Its picture is taken for the dish, and its title does not read.
            (FakeRecipeList(self.PAGES, (3, 44), unreadable={"丙"}, pictures={**pictures, "丙": "戊"}), "已掌握 3/3，有 1 张没读出菜名"),
        ):
            with self.subTest(why=why):
                self.assertEqual(RecipeListMacros(recipe_list, None).select_dish("戊", "simple", names), Part(False, why))

    def test_a_card_that_could_not_be_selected_counts_as_missed(self):
        recipe_list = FakeRecipeList(self.PAGES, (3, 44))
        select = recipe_list.select
        recipe_list.select = lambda observation, card: (  # type: ignore[method-assign]
            None if card.proficiency == PENDING else select(observation, card))
        reading = reading_of(RecipeListMacros(recipe_list, None).read_tab(0, {"甲", "乙", "丙", "丁"}, lambda reading: None))
        self.assertEqual((reading.missed, reading.proficiencies), (1, {"甲": 1, "丙": 4, "丁": 2}))

    def test_pictures_find_a_pending_dish_from_the_bottom(self):
        pages = [[((80, 170), "甲", PENDING), ((190, 170), "乙", PENDING)],
                 [((80, 170), "丙", PENDING), ((190, 170), "丁", PENDING)]]
        names = {"甲", "乙", "丙", "丁"}
        recipe_list = FakeRecipeList(pages, (3, 44), pictures={name: name for name in names})
        self.assertEqual(RecipeListMacros(recipe_list, None).select_dish("乙", "simple", names, pending=True), Whole(True))
        self.assertEqual(recipe_list.clicked, [(80, 170), (190, 170)])  # 丙 to check the pictures, then 乙
        self.assertEqual(recipe_list.selected, "乙")
        # The picture of 丁 is taken for 乙: selecting it shows so, and the cards after it are clicked.
        recipe_list = FakeRecipeList(pages, (3, 44), pictures={"甲": "甲", "乙": "乙", "丙": "丙", "丁": "乙"})
        macros = RecipeListMacros(recipe_list, None)
        self.assertEqual(macros.select_dish("乙", "simple", names, pending=True), Whole(True))
        self.assertEqual(recipe_list.clicked, [(80, 170), (190, 170), (80, 170), (190, 170)])
        self.assertEqual((recipe_list.selected, macros.cards.trust_pictures), ("乙", False))

    def test_the_cards_read_from_the_bottom_are_logged_when_the_dish_was_not_among_them(self):
        pages = [[((80, 170), "甲", PENDING), ((190, 170), "乙", PENDING)]]
        recipe_list = FakeRecipeList(pages, (0, 44), unreadable={"乙"})
        self.assertNotEqual(RecipeListMacros(recipe_list, None).select_dish("丙", "simple", {"甲", "乙", "丙"}, pending=True), Whole(True))
        self.assertIn("「简单」底部的待掌握卡片读到：甲、？，没有「丙」，改从顶部找。", recipe_list.logs)

    def test_a_pending_dish_that_the_list_does_not_go_on_to_may_be_there_all_the_same(self):
        recipe_list = deaf(FakeRecipeList(self.PAGES, (3, 44)))
        self.assertEqual(RecipeListMacros(recipe_list, None).select_dish("丁", "simple", {"甲", "乙", "丙", "丁"}, pending=True),
                         Part(False, "翻页没有反应，说不准列表是不是到头了"))


class PageMemoryTest(unittest.TestCase):
    """What a walk keeps from one page for the next."""

    PAGES = ReadTabTest.PAGES
    NAMES = {"甲", "乙", "丙", "丁"}

    def read(self, recipe_list, index=0):
        return RecipeListMacros(recipe_list, None).read_tab(index, self.NAMES, lambda reading: None)

    def test_a_card_whose_name_did_not_read_is_looked_at_again_on_the_next_page(self):
        recipe_list = FakeRecipeList(self.PAGES, (3, 44), unreadable={"丙"})
        select = recipe_list.select

        def clearer(observation, card):  # on the second page its title reads
            recipe_list.unreadable = {"丙"} if recipe_list.index == 0 else set()
            return select(observation, card)

        recipe_list.select = clearer
        covered = self.read(recipe_list)
        assert isinstance(covered, Whole)
        self.assertEqual((covered.all.proficiencies, covered.all.missed), ({"甲": 1, "乙": PENDING, "丙": 4, "丁": 2}, 0))

    def test_a_pending_dish_is_reached_going_up_page_by_page(self):
        pages = [[((80, 170), name, PENDING)] for name in ("甲", "乙", "丙", "丁")]
        recipe_list = FakeRecipeList(pages, (0, 44))
        self.assertEqual(RecipeListMacros(recipe_list, None).select_dish("乙", "simple", self.NAMES, pending=True), Whole(True))
        self.assertEqual((recipe_list.selected, len(recipe_list.clicked), recipe_list.index), ("乙", 3, 1))

    def test_pages_without_a_new_dish_do_not_end_the_walk(self):
        pages = [self.PAGES[0]] * 4 + [self.PAGES[1]]
        covered = self.read(FakeRecipeList(pages, (3, 44)))
        assert isinstance(covered, Whole)
        self.assertEqual(set(covered.all.proficiencies), self.NAMES)

    def test_a_padlock_on_any_page_keeps_the_secret_tab_incomplete(self):
        for locked in ((), (0,), (1,)):
            with self.subTest(locked=locked):
                covered = self.read(FakeRecipeList(self.PAGES, None, padlocks=locked), index=3)
                self.assertEqual((reading_of(covered).padlocks, isinstance(covered, Whole)), (bool(locked), not locked))

    def test_a_title_that_shows_late_is_read_again(self):
        recipe_list = FakeRecipeList(self.PAGES, (3, 44))
        shown, titles = recipe_list.selected_name, []

        def late(observation, names):
            titles.append(recipe_list.selected)
            return shown(observation, names) if titles.count(recipe_list.selected) > 1 else None

        recipe_list.selected_name = late  # type: ignore[method-assign]
        self.assertEqual((reading_of(self.read(recipe_list)).missed, recipe_list.waits), (0, [0.25] * 4))

    def test_a_picture_that_is_not_sure_names_nothing(self):
        for score, margin in ((0.95, 0.05), (0.3, 0.4)):
            with self.subTest(score=score, margin=margin):
                recipe_list = FakeRecipeList(self.PAGES, (3, 44))
                recipe_list.identify = lambda observation, card, names, score=score, margin=margin: (  # type: ignore[method-assign]
                    DishGuess("丁", score, margin))
                self.assertIsInstance(self.read(recipe_list), Whole)
                self.assertEqual((len(recipe_list.clicked), recipe_list.logs), (4, []))

    def test_what_went_wrong_is_logged(self):
        recipe_list = FakeRecipeList(self.PAGES, (3, 44), pictures={"甲": "丁"}, unreadable={"乙"})
        self.read(recipe_list)
        self.assertEqual(recipe_list.logs, ["卡片图片和菜名对不上（「丁」读出来是「甲」），这次改为逐张点选读菜名。",
                                        "「简单」有一张卡片没读出菜名。"])


class CatalogOps:
    """A scripted L1 for the recipe list: each input returns a ``Command`` in the state given, or
    the states of a list in turn (the last one repeats). A ``STALE`` command sends nothing.

    ``aims`` records each input's point (when it has one) and the observation it named as basis."""

    stopped = False

    def __init__(self, **results):
        self.results = {name: list(state) if isinstance(state, list) else [state] for name, state in results.items()}
        self.sent = []
        self.aims = []
        self.looks = 0

    def _send(self, name, point=None, basis=None):
        states = self.results.get(name, [Sent.SENT])
        state = states.pop(0) if len(states) > 1 else states[0]
        command = state if isinstance(state, Command) else Command(state)
        self.aims.append((name, point, basis))
        if not command.stale:
            self.sent.append(name)
        return command

    def observe(self):
        self.looks += 1
        return Observation(np.zeros((720, 1280, 3), np.uint8))

    def click(self, x, y, *, post_delay=0.45, basis=None):
        return self._send("click", (x, y), basis)

    def wait(self, seconds):
        pass

    def log(self, text):
        pass


class CatalogSelectTest(unittest.TestCase):
    MODULE = "obsyc.agent.cooking.recipes.l2.recipe_list"

    def selecting(self, ops, pages, selected=(True,)):
        """A vision whose pictures show ``pages`` in turn (card centres per picture, the last
        repeating) and whose selection border shows as ``selected`` says, in turn."""
        vision = RecipeListVision(ops)  # type: ignore[arg-type]
        shown = {}
        borders = list(selected)

        def page(observation):
            if observation.seq not in shown:
                centres = pages.pop(0) if len(pages) > 1 else pages[0]
                shown[observation.seq] = RecipePage(tuple(RecipeCard(c, 1, False) for c in centres), 0, None)
            return shown[observation.seq]

        def border(*args):
            return borders.pop(0) if len(borders) > 1 else borders[0]

        return vision, page, border

    def select(self, ops, card, pages, selected=(True,), observation=None):
        vision, page, border = self.selecting(ops, pages, selected)
        with patch.object(vision, "page", side_effect=page), patch(f"{self.MODULE}.card_selected", side_effect=border):
            return vision.select(observation or ops.observe(), card)

    def test_select_gives_up_only_on_a_click_that_was_not_sent(self):
        card = RecipeCard((200, 300), 1, False)
        self.assertIsNone(self.select(CatalogOps(click=Sent.NOT_SENT), card, [[(200, 300)]]))
        ops = CatalogOps(click=Sent.UNCERTAIN)
        self.assertIsNotNone(self.select(ops, card, [[(200, 300)]]))
        self.assertEqual(ops.sent, ["click"])  # it landed: no second click

    def test_each_click_is_aimed_from_the_picture_it_names(self):
        # The card was read on an earlier picture; the latest one shows it 3 px lower.
        card = RecipeCard((200, 300), 1, False)
        ops = CatalogOps()
        latest = ops.observe()
        self.assertIsNotNone(self.select(ops, card, [[(80, 303), (200, 303)]], observation=latest))
        self.assertEqual(ops.aims, [("click", (200, 303), latest)])

    def test_a_second_click_is_aimed_from_the_picture_that_showed_no_border(self):
        card = RecipeCard((200, 300), 1, False)
        ops = CatalogOps()
        self.assertIsNotNone(self.select(ops, card, [[(200, 300)]], selected=(False, False, True)))
        (_, _, first), (_, _, second) = ops.aims
        self.assertIsNot(first, second)
        self.assertEqual(ops.looks, 1 + 2 + 1)  # the caller's, two looks for the border, one after the second click

    def test_a_card_no_longer_where_it_was_is_not_clicked(self):
        card = RecipeCard((200, 300), 1, False)
        ops = CatalogOps()
        self.assertIsNone(self.select(ops, card, [[(200, 300 + 154)]]))  # the list moved a row
        self.assertEqual(ops.aims, [])
        self.assertEqual(ops.looks, 2)  # the caller's picture and one fresh look

    def test_a_card_missing_from_a_picture_caught_mid_change_is_found_on_a_fresh_look(self):
        card = RecipeCard((200, 300), 1, False)
        ops = CatalogOps()
        old = ops.observe()
        self.assertIsNotNone(self.select(ops, card, [[], [(200, 300)]], observation=old))
        (_, point, basis), = ops.aims
        self.assertEqual(point, (200, 300))
        self.assertIsNot(basis, old)

    def test_a_stale_click_looks_again_and_aims_from_the_new_picture(self):
        card = RecipeCard((200, 300), 1, False)
        ops = CatalogOps(click=[STALE, Sent.SENT])
        old = ops.observe()
        self.assertIsNotNone(self.select(ops, card, [[(200, 300)], [(201, 300)]], observation=old))
        (_, point, refused), (_, aimed, basis) = ops.aims
        self.assertIs(refused, old)
        self.assertIsNot(basis, old)
        self.assertEqual((point, aimed), ((200, 300), (201, 300)))
        self.assertEqual(ops.sent, ["click"])

    def test_pictures_that_keep_going_stale_fail_the_action_without_sending(self):
        card = RecipeCard((200, 300), 1, False)
        ops = CatalogOps(click=STALE)
        with self.assertRaises(DetectionFailed):
            self.select(ops, card, [[(200, 300)]])
        self.assertEqual(ops.sent, [])
        self.assertEqual(len(ops.aims), 1 + STALE_LOOKS)

    def test_a_tab_click_refused_as_stale_reads_the_header_again_first(self):
        ops = CatalogOps(click=[STALE, Sent.SENT])
        vision = RecipeListVision(ops)  # type: ignore[arg-type]
        headers = iter([(False, None), (True, None)])
        with patch.object(vision, "tab_header", side_effect=lambda *a: next(headers)):
            vision.open_tab(1)  # the fresh picture already shows the tab: no click goes out
        self.assertEqual(ops.sent, [])

    def test_a_tab_left_of_the_open_one_is_clicked_where_the_row_closes_up(self):
        """Run of 2026-12-20 12:03: 宴客 open, 招牌 sits at 132, not at 282 (宴客's own label)."""
        from obsyc.agent.cooking.recipes.l2.recipe_list import LIST_TABS

        vision = RecipeListVision(CatalogOps())  # type: ignore[arg-type]
        self.assertEqual([vision.tab_x(index, 0) for index in range(4)], [tab[2] for tab in LIST_TABS])
        vision._open_tab = 2  # 宴客
        self.assertEqual([vision.tab_x(1, attempt) for attempt in range(3)], [132, 282, 132])
        self.assertEqual([vision.tab_x(0, 0), vision.tab_x(3, 0)], [80, 390])
        ops = CatalogOps(click=[Sent.SENT, Sent.SENT])
        vision = RecipeListVision(ops)  # type: ignore[arg-type]
        vision._open_tab = 2
        headers = iter([(False, None), (True, None)])
        with patch.object(vision, "tab_header", side_effect=lambda *a: next(headers)):
            vision.open_tab(1)
        self.assertEqual([point for _, point, _ in ops.aims], [(132, 50)])
        self.assertEqual(vision._open_tab, 1)


# ── the task, and what it reports ───────────────────────────────────────
CASE = json.loads((Path(__file__).parent / "fixtures/tasks/recipe_scan.json").read_text(encoding="utf-8"))
SIMPLE = load_categories()["simple"]


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Runs the task on what each tab reads. Its report, what it said and what stood beside the game."""
    monkeypatch.setattr(recipe_scan, "report_path", lambda: tmp_path / "recipe-scan.json")
    monkeypatch.setattr(task_report, "write_message", lambda *_: None)

    def run(read_tab, params=CASE["params"]):
        logs, shown = [], []
        task = SimpleNamespace(account_key=lambda: "CN:500000001", stopped=False, log=logs.append,
                               overlay=lambda: nullcontext(lambda text, images=(): shown.append(text)))
        done = recipe_scan_task(SimpleNamespace(task=task, enter_recipe_list=lambda: 12, read_tab=read_tab), params)  # type: ignore[arg-type]
        file = tmp_path / "recipe-scan.json"
        return done, json.loads(file.read_text(encoding="utf-8")) if file.exists() else None, logs, shown
    return run


def test_the_report_says_which_dishes_are_unlocked_and_which_are_not(run):
    """A tab that was read whole says it of all its dishes, another one only of those that it showed."""
    said = CASE["runs"][0]["report"]
    read = {name: PENDING if proficiency == 0 else proficiency for name, proficiency in said["unlocked"].items()}

    def read_tab(index, names, progress):
        assert names == set(load_categories()[RECIPE_TABS[index][1]])
        reading = TabReading(index, *RECIPE_TABS[index], (len(read) - 1, 44), read if index == 0 else {})
        progress(reading)
        return Whole(reading) if index == 0 else Part(reading, "没有翻到列表底部")

    done, report, logs, shown = run(read_tab)
    assert done and [report[name] for name in ("account", "account_certain", "status", "kept")] == ["CN:500000001", True, "succeeded", None]
    assert (report["cooking_level"], report["unlocked"]) == (12, said["unlocked"])
    assert set(report["locked"]) == set(SIMPLE) - set(read)
    # Nothing is saved yet, and nobody says that it is.
    assert logs[-1].startswith("菜谱扫描完成：烹饪能力 12 级，已解锁 6 道") and "接着存进当前账号的料理记录" in logs[-1] and "没有翻到列表底部" in logs[-1]
    assert logs[-1] == report["lines"][-1] and logs[-1].startswith(shown[-1])


def test_a_scan_that_does_not_get_through_all_tabs_has_nothing_for_the_record(run):
    def read_tab(index, names, progress):
        if index == 2:
            raise MacroFailed("「宴客」没能回到列表顶部。")
        return Whole(TabReading(index, *RECIPE_TABS[index], (1, 44), {SIMPLE[0]: 1}))

    done, report, logs, shown = run(read_tab)
    assert not done and (report["status"], report["cooking_level"], report["unlocked"], report["locked"]) == ("failed", None, {}, [])
    assert logs == ["菜谱扫描失败：「宴客」没能回到列表顶部。"] and shown[-1] == "菜谱扫描未完成\n「宴客」没能回到列表顶部。"


def test_a_scan_does_not_start_without_a_session(run):
    assert run(None, {}) == (False, None, ["菜谱扫描未开始：菜谱扫描缺少有效的会话编号。"], [])


if __name__ == "__main__":
    unittest.main()

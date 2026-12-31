"""The pages of the cooking screen: how one gets from each of them to each other one, where the list of ingredients is looked
for on them, and what the game says of the dish that is selected.

Only L1 is made up (``Game``), over drawn pictures; all of the kitchen above it is the real one.
"""

import pytest

from obsyc.agent.cooking.free.l3.free_units import FreeSlot
from obsyc.agent.cooking.screen.l2.cooking_page import LIST_LAYOUTS, WAYS, CookingPages, Page
from obsyc.agent.cooking.vision import ingredient_grid
from obsyc.agent.cooking.vision.ingredient_grid import EXPLORE_LIST, FREE_LIST, SLOT_LIST, TRACK_X, thumb_step
from obsyc.agent.cooking.vision.slots import SLOT_SWATCH_NORMAL_BGR
from obsyc.agent.cooking.wiring import kitchen as cooking
from obsyc.agent.cooking.stove.l2.stove import CookingStoveVision
from obsyc.agent.layers.l1 import STALE, Command, Observation, Sent, TextHit
from obsyc.agent.layers.l3.failure import MacroFailed
from obsyc.agent.task_control import TaskStopped
from tests.cooking_stock_parts import free_dish, on_record, slot_choice
from tests.cooking_stove_screens import StoveScreens
from tests.drawn_lists.stacks import StackTable

# What stands on a page, with its middle. The list of a slot lies over the recipe list and hides its words.
WORDS = {
    "recipes": [("切换至自由烹饪", 140, 676), ("烹饪能力", 1095, 29), ("35", 1012, 42)], "free": [("退出自由烹饪", 140, 676)],
    "explore": [("探索菜肴", 176, 28)], "slot": [("需放入蔬菜类", 230, 46)],
}
MODE, BACK, EXPLORE, SLOT, CLOSE = (36, 686), (1220, 39), (1136, 668), (1206, 322), (1222, 40)
LEADS = {("recipes", MODE): "free", ("free", MODE): "recipes", ("explore", BACK): "recipes", ("recipes", EXPLORE): "explore",
         ("recipes", SLOT): "slot", ("slot", CLOSE): "recipes"}
# Where a page draws the list, and the middle of the category's name.
LISTS = {"free": (FREE_LIST, 125), "slot": (SLOT_LIST, 125), "explore": (EXPLORE_LIST, 195)}
STACKS = 40  # in each of them, more than fit on the page


class Game:
    """The cooking screen with ``page`` open, or None when the player is somewhere else. ``sent`` has the clicks and drags, and when.

    So many clicks are ``refused`` because the picture they were aimed from is out of date, so many go out and are ``ignored``,
    so many land without L1 being able to tell (``unsure``). A page shows ``slow`` seconds after the click, and until then nothing
    reads. ``words`` are other ones than ``WORDS`` for the page that is open first, and ``button`` is the one of the selected dish."""

    can_move = False

    def __init__(self, page, *, refused=0, ignored=0, unsure=0, slow=0.0, words=None, button="explore", stopped=False, scales=(1.0, 1.0)):
        self.page, self.scales, self.button, self.stopped = page, scales, button, stopped
        self.refused, self.ignored, self.unsure, self.slow = refused, ignored, unsure, slow
        self.words = {**WORDS, page: words if words is not None else WORDS.get(page, [])}
        self.clock, self.shows, self.list = 0.0, 0.0, self._list()
        self.sent, self.logs, self.pictures = [], [], []
        self.screens = StoveScreens()
        self.screens.setUpClass()

    def _list(self):
        return StackTable(STACKS, layout=LISTS[self.page][0], icons=False) if self.page in LISTS else None

    # ── the task, and the look ──────────────────────────────────────────
    def wait(self, seconds):
        self.clock += seconds

    def now(self):
        return self.clock

    def log(self, text):
        self.logs.append(text)

    def account_key(self):
        return None

    def observe(self):
        page = self.page if self.clock >= self.shows else None
        frame = self.screens._make_main_screen([tuple(map(int, SLOT_SWATCH_NORMAL_BGR))] if page in ("recipes", "slot") else [],
                                               button_variant=self.button)
        if page is None:
            frame[:] = 60
        elif page == "recipes" and self.button == "explore":
            button = self.screens.explore_btn_bgr
            frame[647:647 + button.shape[0], 1046:1046 + button.shape[1]] = button
        words = self.words.get(page, [])
        if page in LISTS:
            frame[90:700, 20:415] = self.list.draw()[90:700, 20:415]
            words = [*words, ("蔬菜类", 170, LISTS[page][1])]
        self.pictures.append((frame, words))
        return Observation(frame, self.scales)

    def read(self, image, roi, **_):
        words = next(words for frame, words in self.pictures if frame is image)
        x, y, w, h = roi
        return [TextHit(text, 0.99, (u, v, 1, 1)) for text, u, v in words if x <= u < x + w and y <= v < y + h]

    def is_current(self, observation):
        return True

    def diagnostic(self, *_):
        pass

    # ── the inputs ──────────────────────────────────────────────────────
    def click(self, x, y, *, post_delay=0.45, basis):
        if self.stopped:
            raise TaskStopped("任务已停止")
        if self.refused:
            self.refused -= 1
            return STALE
        self.sent.append((round(self.clock, 2), (x, y)))
        if self.ignored:
            self.ignored -= 1
        elif (self.page, (x, y)) in LEADS:
            self.page, self.shows = LEADS[self.page, (x, y)], self.clock + self.slow
            self.list = self._list()
        if self.unsure:
            self.unsure -= 1
            return Command(Sent.UNCERTAIN)  # and L1 does not rest after it
        self.clock += post_delay
        return Command(Sent.SENT)

    def drag(self, start, end, **_):
        self.sent.append((round(self.clock, 2), (start, end)))
        self.list.swipe(*start, *end)
        return Command(Sent.SENT)


def recipe_list(game):
    return cooking.recipe_list_macros(game).enter_recipe_list()


def scan(game):
    return cooking.ingredient_list_macros(game).enter_free_cooking()


def free_cooking(game):
    return cooking.kitchen(game).free.enter()


def explore_page(game):
    return cooking.kitchen(game).free.open_explore()


LEVEL, THERE = 35, None  # the cooking level stands on the recipe list
NO_LIST = "没有找到菜谱列表。请在灶台打开菜谱列表或自由烹饪后再运行。"
NO_SCREEN = "没有识别到烹饪界面。请先在灶台打开菜谱列表或自由烹饪，再开始扫描。"
NOT_FREE = "没有进入自由烹饪。请在灶台打开菜谱列表或自由烹饪后再运行。"
STALE_WORDS = "切换烹饪模式时画面一再过期（游戏窗口失焦后恢复，或有别的操作），没有按旧画面继续操作。请保持游戏在前台后重试。"


@pytest.mark.parametrize("go, page, how, sent, came, at", [
    (recipe_list, "recipes", {}, [], LEVEL, 0),
    (recipe_list, "free", {}, [(0, MODE)], LEVEL, 1.45),
    (recipe_list, "explore", {}, [(0, BACK)], LEVEL, 1.45),
    (recipe_list, None, {}, [], NO_LIST, 0),
    (recipe_list, "free", {"refused": 2}, [(0, MODE)], NO_LIST, 1.45),  # nobody looks after the last click
    (recipe_list, "free", {"refused": 3}, [], STALE_WORDS, 0),
    (recipe_list, "free", {"ignored": 1}, [(0, MODE), (1.45, MODE)], LEVEL, 2.9),
    (recipe_list, "explore", {"ignored": 2}, [(0, BACK), (1.45, BACK), (2.9, BACK)], NO_LIST, 4.35),
    (recipe_list, "free", {"unsure": 1, "slow": 0.9}, [(0, MODE)], LEVEL, 1.0),
    (recipe_list, "free", {"slow": 1.6}, [(0, MODE)], NO_LIST, 1.45),
    # The cursor covers the first character of its button. That does not make it the recipe list.
    (recipe_list, "free", {"words": [("出自由烹饪", 140, 676)]}, [], NO_LIST, 0),
    (recipe_list, "recipes", {"words": [("切换至自由烹饪", 140, 676)]}, [], NO_LIST, 0),

    (scan, "free", {}, [], THERE, 0),
    (scan, "recipes", {}, [(0, MODE)], THERE, 0.85),
    (scan, "recipes", {"words": [("切换至自由烹饪", 140, 676)]}, [(0, MODE)], THERE, 0.85),
    (scan, "recipes", {"words": [("烹饪能力", 1095, 29)]}, [(0, MODE)], THERE, 0.85),
    (scan, "explore", {}, [], NO_SCREEN, 1.8),  # nothing there leads to free cooking
    (scan, None, {}, [], NO_SCREEN, 1.8),
    (scan, "recipes", {"refused": 2}, [(0, MODE)], THERE, 0.85),
    (scan, "recipes", {"refused": 3}, [], STALE_WORDS, 0),
    (scan, "recipes", {"ignored": 2}, [(0, MODE), (2.85, MODE), (5.7, MODE)], THERE, 6.55),
    (scan, "recipes", {"ignored": 3}, [(0, MODE), (2.85, MODE), (5.7, MODE)], NO_SCREEN, 8.55),
    (scan, "recipes", {"unsure": 1, "slow": 0.9}, [(0, MODE)], THERE, 1.2),
    (scan, "recipes", {"slow": 3.1}, [(0, MODE)], THERE, 3.45),
    (free_cooking, "recipes", {}, [(0, MODE)], THERE, 0.85),
    (free_cooking, "explore", {}, [], NOT_FREE, 1.8),
    (free_cooking, "recipes", {"refused": 1}, [(0, MODE)], THERE, 0.85),
    (free_cooking, "recipes", {"refused": 3}, [], NOT_FREE, 0),
    (free_cooking, "recipes", {"ignored": 3}, [(0, MODE), (2.85, MODE), (5.7, MODE)], NOT_FREE, 8.55),

    (explore_page, "explore", {}, [], True, 0),
    (explore_page, "recipes", {}, [(0, EXPLORE)], True, 0.9),
    (explore_page, "recipes", {"words": []}, [(0, EXPLORE)], True, 0.9),  # its button is enough
    (explore_page, "recipes", {"button": "start"}, [], False, 0),
    (explore_page, "free", {}, [], False, 0),
    (explore_page, None, {}, [], False, 0),
    (explore_page, "recipes", {"refused": 3}, [], False, 0),
    (explore_page, "recipes", {"ignored": 1}, [(0, EXPLORE), (3.0, EXPLORE)], True, 3.9),
    (explore_page, "recipes", {"slow": 2.7}, [(0, EXPLORE)], True, 3.0),
    (explore_page, "recipes", {"slow": 3.1}, [(0, EXPLORE)], False, 3.0),
])
def test_from_every_page_to_every_page(go, page, how, sent, came, at):
    """What is clicked, and when, what the player is told, and how long it took."""
    game = Game(page, **how)
    try:
        result = go(game)
    except MacroFailed as error:
        result = str(error)
    assert (game.sent, result, round(game.clock, 2)) == (sent, came, at)


@pytest.mark.parametrize("go, page", [(recipe_list, "free"), (scan, "recipes"), (free_cooking, "recipes"), (explore_page, "recipes"),
                                      (explore_page, "free")])  # where nothing leads on, it is no failure either
def test_a_stop_ends_the_way_before_anything_is_sent(go, page):
    game = Game(page, stopped=True)
    with pytest.raises(TaskStopped):
        go(game)
    assert game.sent == []


@pytest.mark.parametrize("scales, mode, back", [((0.75, 1.0), (27, 686), (1235, 39)), ((1.0, 0.9), (36, 689), (1220, 35))])
def test_the_buttons_are_where_a_window_of_another_shape_has_them(scales, mode, back):
    """The one at the bottom left keeps to its corner, the arrow at the top right to its own."""
    sx, sy = scales
    for page, words, button in (("free", ("退出自由烹饪", round(140 * sx), 720 - round(44 * sy)), mode),
                                ("explore", ("探索菜肴", round(176 * sx), round(28 * sy)), back)):
        game = Game(page, scales=scales, words=[words])
        with pytest.raises(MacroFailed):
            recipe_list(game)
        assert {place for _, place in game.sent} == {button}


@pytest.mark.parametrize("page", Page)
def test_a_page_has_all_that_belongs_to_it(page):
    """What tells it, a way there from the recipe list and one back, and where the list of ingredients lies, whoever looked."""
    game = Game(page)  # its words go into ``WORDS``
    pages = CookingPages(game)
    assert (CookingStoveVision(game, pages).mode(game.observe()), pages.list_layout) == (page, LIST_LAYOUTS[page])
    assert page is Page.RECIPES or {(Page.RECIPES, page), (page, Page.RECIPES)} <= WAYS.keys()


MUSHROOM = free_dish("清炒香菇", "pot", (FreeSlot("蘑菇", ("香菇",), (0, 1)),), (("香菇", 6),))
def first_page_of(layout):
    """How the first page is turned there: from the middle of the thumb at the top of its track."""
    top, bottom = StackTable(STACKS, layout=layout).game.thumb()
    return (TRACK_X, (top + bottom) // 2), (TRACK_X, (top + bottom) // 2 + thumb_step(bottom - top + 1, layout))


def turned(game):
    """How the list was turned first, since the last time that was asked."""
    first, game.sent = next(what for _, what in game.sent if isinstance(what[0], tuple)), []
    return first


def test_the_list_is_where_the_page_that_is_open_has_it(monkeypatch):
    """The same object reads it on every page. The 探索菜肴 page draws it lower and a slot longer, and whoever goes on from there
    to free cooking finds it in its old place."""
    monkeypatch.setattr(ingredient_grid, "_offset_icon", lambda *_: None)  # the stacks here have no icon that could be a little beside its place
    game = Game("recipes")
    kitchen = cooking.kitchen(game)
    assert kitchen.free.open_explore()
    assert kitchen.free.explore(MUSHROOM, stock=on_record(), uncounted=lambda units: None).short
    assert turned(game) == first_page_of(EXPLORE_LIST)
    kitchen.recipe_list.enter_recipe_list()
    game.button = "start"
    kitchen.stove.slots.survey_selected([slot_choice(0, "香菇", ("香菇",), (("香菇", 6),))], {"香菇"})
    assert turned(game) == first_page_of(SLOT_LIST) != first_page_of(FREE_LIST)
    kitchen.free.enter()
    assert kitchen.free.unlock(MUSHROOM, stock=on_record(), uncounted=lambda units: None).short
    assert turned(game) == first_page_of(FREE_LIST)


@pytest.mark.parametrize("page, how, says", [
    ("recipes", {"button": "start"}, "cookable"), ("recipes", {"button": "explore"}, "unlearned"),
    ("recipes", {"button": "insufficient"}, "no_ingredients"),
    ("recipes", {"button": "start", "words": [("今日熟练度已满", 1154, 620)]}, "daily_full"), (None, {}, None),
])
def test_what_the_game_says_of_the_selected_dish(page, how, says):
    assert cooking.kitchen(Game(page, **how)).recipe_list.status() == says


def test_the_selected_dish_is_named_only_when_it_is_known():
    stove = cooking.kitchen(Game("recipes", words=[("菌菇汤", 565, 198)])).stove
    assert (stove.selected_dish({"菌菇汤"}), stove.selected_dish({"时鱼汤"})) == ("菌菇汤", None)

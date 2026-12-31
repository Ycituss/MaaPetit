"""L2 for the pages of the cooking screen: which one is open, the click that leads from it to another, and where it draws the
list of ingredients. Getting to a page, with the waiting, is in ``screen.l3.cooking_page``.

A new page is written down here: in ``Page``, how it is told in ``_open_page``, where its list lies in ``LIST_LAYOUTS``, and how
it is opened and left in ``WAYS``. Nobody else has to learn of it. Whoever wants to know which page is open asks ``CookingPages``: it is
the only one that looks, so where the list lies follows from what anybody saw last.
"""

from __future__ import annotations

from collections.abc import Callable
from enum import StrEnum

from obsyc.agent.cooking.vision.ingredient_grid import EXPLORE_LIST, FREE_LIST, SLOT_LIST, ListLayout
from obsyc.agent.game_view import hud_x
from obsyc.agent.layers.l1 import BasicOps, Command, Observation
from obsyc.agent.layers.l1.ops import text_key
from obsyc.agent.layers.task import Task

from obsyc.agent.cooking.screen.l2.selected_dish import explore_button

VK_ESCAPE = 27

MODE_ROI = (65, 654, 153, 44)  # bottom-left button text, HUD anchored
RECIPE_LIST_ROI = (1038, 12, 115, 35)  # 烹饪能力, top right, HUD anchored
EXPLORE_ROI = (128, 14, 96, 28)  # 探索菜肴 over the dish name on the 探索菜肴 page, top left
MODE_BUTTON = (36, 34)  # x, distance from the bottom edge
EXPLORE_BACK = (1220, 39)  # the back arrow of the 探索菜肴 page, top right (x HUD anchored)


class Page(StrEnum):
    """All of them are opened from the recipe list, and left for it."""

    RECIPES = "recipes"  # 菜谱列表, with the dish selected in it, its slots and 开始烹饪 beside it
    FREE = "free"  # 自由烹饪
    EXPLORE = "explore"  # 探索菜肴, for one dish


LIST_LAYOUTS = {
    Page.RECIPES: SLOT_LIST,  # it has none itself: a slot opens one over it
    Page.FREE: FREE_LIST,
    Page.EXPLORE: EXPLORE_LIST,
}


# ── what tells the page ─────────────────────────────────────────────────
def _reads(ops: BasicOps, observation: Observation, roi: tuple[int, int, int, int], word: str) -> bool:
    return any(word in text_key(hit.text) for hit in ops.read(observation.frame, roi))


def _recipe_list_open(ops: BasicOps, observation: Observation) -> bool:
    x, y, w, h = RECIPE_LIST_ROI
    sx, sy = observation.scales
    return _reads(ops, observation, (hud_x(x, sx), round(y * sy), round(w * sx), round(h * sy)), "烹饪能力")


def _open_page(ops: BasicOps, observation: Observation) -> Page | None:
    sx, sy = observation.scales
    x, y, w, h = MODE_ROI
    # x from the left edge, y from the bottom edge.
    button = [text_key(hit.text) for hit in ops.read(
        observation.frame, (round(x * sx), 720 - round((720 - y) * sy), round(w * sx), round(h * sy)))]
    if any("退出自由烹饪" in text for text in button):
        return Page.FREE
    if any("自由烹饪" in text for text in button) or _recipe_list_open(ops, observation):
        return Page.RECIPES
    x, y, w, h = EXPLORE_ROI
    if _reads(ops, observation, (round(x * sx), round(y * sy), round(w * sx), round(h * sy)), "探索菜肴"):
        return Page.EXPLORE
    return None


# ── what leads to the next ──────────────────────────────────────────────
def mode_button(_: BasicOps, observation: Observation) -> tuple[int, int]:
    """切换至自由烹饪 on the recipe list, 退出自由烹饪 in free cooking."""
    return observation.hud_point(*MODE_BUTTON)


def explore_back(_: BasicOps, observation: Observation) -> tuple[int, int]:
    sx, sy = observation.scales
    return hud_x(EXPLORE_BACK[0], sx), round(EXPLORE_BACK[1] * sy)


# (the page that is open, the one to get to): where to click for it, None where the button does not show. What is not in here
# leads nowhere: whoever starts on a 探索菜肴 page and needs free cooking is told so.
WAYS: dict[tuple[Page | None, Page], Callable[[BasicOps, Observation], tuple[int, int] | None]] = {
    (Page.RECIPES, Page.FREE): mode_button,
    (Page.FREE, Page.RECIPES): mode_button,
    (Page.RECIPES, Page.EXPLORE): explore_button,
    (None, Page.EXPLORE): explore_button,  # no other page has this button, so the words on it need not read
    (Page.EXPLORE, Page.RECIPES): explore_back,
}


class CookingPages:
    """The pages, for everything that a task puts together over one L1. It is one object for all of them: whoever looks which
    page is open, the others know by it where the list of ingredients lies now (``list_layout``)."""

    def __init__(self, ops: BasicOps):
        self._ops = ops
        self.task: Task = ops
        self._read: tuple[int, Page | None] | None = None  # the picture read last, and what it shows
        self._last = Page.RECIPES  # the page seen last. Before anybody looked: the selected dish is cooked there

    def observe(self) -> Observation:
        return self._ops.observe()

    def page(self, observation: Observation) -> Page | None:
        """Which page is open. None when none of them reads: the list of a slot or a page after a cook covers it, or the player
        is somewhere else."""
        if self._read is None or self._read[0] != observation.seq:
            self._read = observation.seq, _open_page(self._ops, observation)
        page = self._read[1]
        self._last = page or self._last
        return page

    def is_open(self, page: Page, observation: Observation) -> bool:
        """``page`` is open for certain. That the recipe list is takes 烹饪能力: with the cursor over the first character of
        退出自由烹饪 (seen on a recording) the rest of it reads like the end of 切换至自由烹饪."""
        if page is not Page.RECIPES:
            return self.page(observation) is page
        if not _recipe_list_open(self._ops, observation):
            return False
        self._last = page
        return True

    @property
    def list_layout(self) -> ListLayout:
        """Where the list of ingredients lies: the page that is open draws it there. It is what somebody saw, and nothing that
        anybody sets."""
        return LIST_LAYOUTS[self._last]

    def step(self, goal: Page, observation: Observation, *, delay: float) -> Command | None:
        """Click what leads from the page on ``observation`` towards ``goal``. None when nothing on it does (``WAYS``)."""
        place = WAYS.get((self.page(observation), goal))
        point = None if place is None else place(self._ops, observation)
        return None if point is None else self._ops.click(*point, post_delay=delay, basis=observation)

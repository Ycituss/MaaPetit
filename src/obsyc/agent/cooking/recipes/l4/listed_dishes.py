"""A dish of the recipe list, for whoever makes it: found there, selected, and how the game says it stands with it (``Stands``).

A run has a listed dish selected before it hands it to anybody (``ListedDishes.select``), so who makes dishes looks for none himself.
探索 asks whether the game knows one already (``look_up``). Where a dish is made is not known here.
"""

from __future__ import annotations

from collections.abc import Callable
from enum import StrEnum

from obsyc.agent.cooking.dish.l4.cooker import DishOrder, Made, left_out
from obsyc.agent.cooking.recipe_facts import LISTED, Recipes
from obsyc.agent.cooking.recipes.l3.recipe_list import RecipeListMacros
from obsyc.agent.cooking.text import CookingText
from obsyc.agent.layers.l3.coverage import Whole


class Stands(StrEnum):
    """How it stands with a dish that was looked up: whether it was found, and what the game says of it once it is selected."""

    NOT_LISTED = "not_listed"  # not found, also when not all of the list was seen
    CLOSED = "closed"  # selected, and the cooking screen is not up any more
    UNLEARNED = "unlearned"  # 探索菜肴 is where 开始烹饪 would be
    COOKABLE = "cookable"
    DAILY_FULL = "daily_full"  # 今日熟练度已满, and it can be cooked all the same
    NO_INGREDIENTS = "no_ingredients"
    UNKNOWN = "unknown"

    @property
    def learned(self) -> bool:
        """The game knows the dish."""
        return self in (Stands.COOKABLE, Stands.DAILY_FULL, Stands.NO_INGREDIENTS)


class ListedDishes:
    """The dishes of the recipe list, one looked up at a time."""

    def __init__(self, recipe_list: RecipeListMacros, recipes: Recipes, text: CookingText = CookingText()):
        self._recipe_list, self.task = recipe_list, recipe_list.task
        self._recipes = recipes
        self._text = text

    def open(self) -> None:
        """Be on the recipe list, from whichever page is open."""
        self._recipe_list.enter_recipe_list()

    def look_up(self, name: str, *, pending: bool = False, found: Callable[[], None] = lambda: None) -> Stands:
        """Select the dish in the list, which is open, and see how it stands with it. ``pending``: nobody knows that the game has learned
        it, so it is looked for among the 待掌握 cards first. ``found`` is told when it is selected."""
        category = self._recipes.category[name]
        if self._recipe_list.select_dish(name, category, self._recipes.names(category), pending=pending) != Whole(True):
            return Stands.NOT_LISTED
        found()
        status = self._recipe_list.status()
        return Stands.CLOSED if status is None else Stands(status)

    def select(self, order: DishOrder, say: Callable[[str], None], *, skip_full: bool) -> Made | None:
        """Have the dish selected for whoever makes it, when it is one of the list's. Returns what became of it when it is not to be
        made, and None when it is. ``skip_full``: not when its proficiency is full for today."""
        t = self._text
        if self._recipes.category[order.recipe] not in LISTED:
            return None
        say(t("在菜谱列表里查找"))
        match self.look_up(order.recipe, found=lambda: say(t("正在检查菜谱和食材槽"))):
            case Stands.NOT_LISTED:
                # The words say only that it was not found, so they hold as well when not all of the list was seen.
                return Made("菜谱列表里没有找到（可能还没到解锁等级或不在四个分类里）")
            case Stands.CLOSED:
                return Made("烹饪界面已关闭", stop_reason="cooking_ui_closed")
            case Stands.UNLEARNED:
                return left_out("还没学会（需要先探索）", t)
            case Stands.NO_INGREDIENTS if not order.choices:
                return left_out("食材不足", t)  # a chosen slot may just be empty: then the slot lists decide (and refuse a short stock)
            case Stands.DAILY_FULL if skip_full:
                return left_out("今日熟练度已满", t)
        return None

"""「探索」: cook a dish the game has not learned yet once, on its own 探索菜肴 page (a dish from the recipe list) or in free cooking
(a 什锦 dish). What sets a run started to explore apart from 菜谱清单 is in ``plans.l4.explore``.

(The code says unlock; the user-facing word is 探索, as the game's 探索菜肴 button, since 解锁
is what the cooking level does to a recipe.)

Before the screen is touched, the account record and the catalog say whether to go at all: a
dish recorded as learned needs nothing, and one with a slot that needs a quality beyond
「食材品质范围」, or that the inventory record has nothing usable for, is skipped with that
reason. Such a dish is still looked up when it has portions to cook after (the record
may be behind the game). Otherwise it is looked up in the recipe list, 待掌握 cards first from
the bottom up:

- shown with 开始烹饪 or 食材不足: the game knows it already. It is recorded as unlocked and
  nothing is cooked for it.
- shown with 探索菜肴: that button opens the dish's own page, whose tray is free cooking's, and
  one cook there (``FreeCookMacros.explore``) takes the cheapest ingredients in range. The page
  makes only this dish, so no rival can claim the set. It is recorded as unlocked only when a
  result page names it or, when the pages were missed, when the recipe list shows 开始烹饪 for
  it afterwards.
- not in the list (locked by level, or a secret recipe not obtained yet): skipped. Like the
  stable 菜谱探索, a recipe the list does not show is never tried, so nothing is spent on it.

A free-cooking-only dish (the 什锦 ones, category ``free``) is in no list: it is tried in free
cooking straight away, unless the handbook collection in the record has it, and counts as
explored only when a result page names it. When the game knew it all along, 获得物品 shows its picture: then it goes
into the collection, or every run would cook it once more. Other dishes outside the list (奇迹盛宴, 神秘料理)
cannot be explored this way and are skipped.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal

from obsyc.agent.cooking.dish.l4.account import Account
from obsyc.agent.cooking.dish.l4.cooker import DishOrder
from obsyc.agent.cooking.free.l3.free import FreeCookMacros
from obsyc.agent.cooking.free.l3.free_cook import FreeCookResult
from obsyc.agent.cooking.free.l3.free_units import FreeDish
from obsyc.agent.cooking.recipe_facts import FREE_ONLY, LISTED, Recipes
from obsyc.agent.cooking.recipes.l4.listed_dishes import ListedDishes, Stands
from obsyc.agent.cooking.stock.allowance import Allowances
from obsyc.agent.cooking.stock.units import StackKey

from obsyc.agent.cooking.free.l4.free_dish import FreeDishes

NOT_EXPLORABLE = "这类菜不在菜谱列表里，也不能在自由烹饪里试做（奇迹盛宴、神秘料理），没有尝试探索"
NOT_LISTED = "菜谱列表里没有找到，没有尝试探索（按等级解锁的菜要先到等级，秘制菜要先拿到食谱）"


@dataclass(frozen=True)
class ExploreOutcome:
    """``unlocked``: learned by this cook. ``already``: the game knew it. ``skipped``: not
    unlocked (said why). ``stop``: the plan cannot go on. ``used``: the units of a cook that made the
    dish; empty otherwise (a failed 探索 spends nothing). ``unconfirmed``: it was made once, and that did not teach the
    game the dish, as far as anybody saw."""

    status: Literal["unlocked", "already", "skipped", "stop"]
    text: str
    stop_reason: str = ""
    used: tuple[StackKey, ...] = ()
    unconfirmed: bool = False
    unclear: tuple[StackKey, ...] = ()  # the units of a cook that nothing says anything of, not even the recipe list


class Explorer:
    """Makes a dish known to the game. One that the game turns out to know, or learns by this run's cook, is written into
    ``account``, and what that cook used comes off it. The run goes back to the recipe list after it, as after a cook on another page."""

    def __init__(self, listed: ListedDishes, free: FreeCookMacros, dishes: FreeDishes, recipes: Recipes, account: Account):
        self._listed, self._log = listed, listed.task.log
        self._free = free
        self._dishes = dishes
        self._recipes = recipes
        self._account = account

    def run(self, order: DishOrder, limits: Allowances) -> ExploreOutcome:
        category = self._recipes.category[order.recipe]
        if category == FREE_ONLY:
            outcome = self._in_free_cooking(order, limits)
        elif category in LISTED:
            outcome = self._in_the_list(order, limits)
        else:
            return ExploreOutcome("skipped", NOT_EXPLORABLE)
        self._account.explored_with(outcome.used, self._log)
        if outcome.unclear:
            self._uncounted(outcome.unclear)
        return outcome

    def _uncounted(self, units: Sequence[StackKey]) -> None:
        """Nobody saw what a cook with ``units`` came to."""
        self._account.explored_with(units, self._log, seen=False)

    # ── a dish of the recipe list ───────────────────────────────────────
    def _in_the_list(self, order: DishOrder, limits: Allowances) -> ExploreOutcome:
        name = order.recipe
        if self._account.learned(name):
            return ExploreOutcome("already", "料理记录里已经学会，不用探索")
        dish, why = self._dishes.dish_for(order, self._recipes, limits, self._account.stock)
        if why and order.portions <= 0:
            return self._not_tried(name, why)
        # With portions to cook after, a dish ruled out is still looked up: the game may know it already.
        known = self._look_up(name)
        if known is not None:
            return known
        if dish is None or why:
            return self._not_tried(name, why)
        return self._on_its_page(dish)

    def _look_up(self, name: str) -> ExploreOutcome | None:
        """What the recipe list says of the dish; None when it is there and not learned yet."""
        self._listed.open()
        stands = self._listed.look_up(name, pending=True)
        if stands is Stands.NOT_LISTED:
            return ExploreOutcome("skipped", NOT_LISTED)  # nothing is tried either when not all of the list was seen
        if stands is Stands.CLOSED:
            return ExploreOutcome("stop", "烹饪界面已关闭", "cooking_ui_closed")
        if stands.learned:
            self._mark(name, self._recipes.category[name], explored=False)
            return ExploreOutcome("already", "已经学会")
        return None if stands is Stands.UNLEARNED else ExploreOutcome("skipped", "菜谱卡片的状态没看清，没有尝试探索")

    def _on_its_page(self, dish: FreeDish) -> ExploreOutcome:
        """A listed dish is cooked on its own 探索菜肴 page: the game knows the dish there, so no
        rival can claim the set, and every slot count fits."""
        name, category = dish.name, self._recipes.category[dish.name]
        self._log(f"「{name}」还没学会，点「探索菜肴」在它的探索页做一份。")
        if not self._free.open_explore():
            return ExploreOutcome("skipped", "没能打开这道菜的「探索菜肴」页面，没有尝试探索")
        dish = replace(dish, rivals=())
        result = self._free.explore(dish, stock=self._account.stock, uncounted=self._uncounted)
        if result.outcome != "unclear":  # made on this page it is learned, whichever page told of it
            return self._settled(name, category, result, "用了")
        # One cook went through without a page naming the dish: the recipe list has the last word.
        self._listed.open()
        if self._listed.look_up(name).learned:
            self._mark(name, category, explored=True)
            return ExploreOutcome("unlocked", f"探索成功（{result.reason}，菜谱列表里已经能做）", used=result.used)
        return ExploreOutcome("skipped", f"用{_described(result)}做了一次，但没有确认探索成功：{result.reason}", unconfirmed=True)

    # ── a dish made only in free cooking ────────────────────────────────
    def _in_free_cooking(self, order: DishOrder, limits: Allowances) -> ExploreOutcome:
        """There is no list to look the dish up in or to confirm it by."""
        name = order.recipe
        known = self._account.collected(name)
        if known:
            return ExploreOutcome("already", "图鉴收集里已经有了，不用探索")
        if known is None:
            # Without the collection a success could not be written down, and the next run would
            # cook it again: only explore it once the collection is known.
            self._log(f"「{name}」没有探索：料理记录还没有图鉴收集（没同步过万象收藏），先在工作台同步再探索什锦菜。")
            return ExploreOutcome("skipped", "没有探索：料理记录还没有图鉴收集，先同步万象收藏")
        dish, why = self._dishes.dish_for(order, self._recipes, limits, self._account.stock)
        if dish is None or why:
            return self._not_tried(name, why)
        self._log(f"「{name}」只能在自由烹饪里做，直接到自由烹饪做一份来探索。")
        self._free.enter()
        result = self._free.unlock(dish, stock=self._account.stock, uncounted=self._uncounted)
        if result.outcome == "cooked":
            self._mark(name, FREE_ONLY, explored=False)
            return ExploreOutcome("already", f"游戏早就会做，没有探索成功的提示；用{_described(result)}做了一份",
                                  used=result.used, unconfirmed=True)
        if result.outcome != "unclear":
            return self._settled(name, FREE_ONLY, result, "自由烹饪用了")
        return ExploreOutcome("skipped", f"用{_described(result)}做了一次自由烹饪，但没有看到探索成功：{result.reason}（用掉的在库存记录里先算拿不准）",
                              unclear=result.used, unconfirmed=True)

    # ── either way ──────────────────────────────────────────────────────
    def _not_tried(self, name: str, why: str) -> ExploreOutcome:
        self._log(f"「{name}」没有探索：{why}")
        return ExploreOutcome("skipped", f"没有探索：{why}")

    def _settled(self, name: str, category: str, result: FreeCookResult, used: str) -> ExploreOutcome:
        """The outcome of a cook whose pages told what became of it."""
        if result.outcome == "skipped":
            return ExploreOutcome("skipped", f"没有探索：{result.reason}")
        self._mark(name, category, explored=True)
        return ExploreOutcome("unlocked", f"探索成功（{used}{_described(result)}）", used=result.used)

    def _mark(self, name: str, category: str, *, explored: bool) -> None:
        self._account.mark_learned(name, category, self._log, explored=explored)


def _described(result: FreeCookResult) -> str:
    return "、".join(unit.describe() for unit in result.used)

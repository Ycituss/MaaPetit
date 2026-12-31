"""The dishes made only in free cooking (the 什锦 ones, category ``free``).

Such a dish is in no recipe list and has no batch bar: free cooking makes one portion a cook,
from units the task puts into the tray itself (``FreeCookMacros.cook``), the cheapest in range
as for 探索, of what the player chose and as far as it may be used.

The account record decides whether to go. A dish the handbook collection does not have is
skipped, as 自动做菜 skips a listed dish not learned yet (exploring it is 自动探索's job). When
the record keeps no collection (万象收藏 never synced) it cannot tell, and the dish is cooked: what
the screen shows after each cook decides.

Each cook is checked on its own: done when 获得物品 shows the dish's picture, or when a page names
it as made for the first time (the game had not learned it; it is written into the collection).
The dish ends when its portions are done, when the stock in range is short (with 0 portions it
cooks until then), when a cook is skipped for another reason (said why), or after a cook that
made another dish or whose dish could not be seen. The last two end the plan, as an unknown
result does at the stove: nothing is cooked again on its own. What a cook used is taken off the
inventory record only when its dish was seen. Without the dish pictures no cook could be checked, so
nothing is cooked and the plan ends (``missing_templates``).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from obsyc.agent.cooking.dish.l4.account import Account, Spending
from obsyc.agent.cooking.dish.l4.cooker import DishOrder, Made, left_out
from obsyc.agent.cooking.dish.l4.endings import stop_text
from obsyc.agent.cooking.free.l3.free import FreeCookMacros
from obsyc.agent.cooking.free.l3.free_cook import FreeCookResult
from obsyc.agent.cooking.recipe_facts import FREE_ONLY, Recipes
from obsyc.agent.cooking.stock.allowance import Allowances
from obsyc.agent.cooking.text import CookingText

from obsyc.agent.cooking.free.l4.free_dish import FreeDishes

NO_PICTURES = "料理图标缺失或读不出来，做完认不出是哪道菜，没有开火"
NOT_EXPLORED = "还没探索（图鉴收集里没有），自动做菜不做；先在「自动探索」里探索"


@dataclass
class FreeCookRun:
    """``portions`` cooked; ``stop_reason`` empty when nothing was tried (``note`` says why)."""

    portions: int = 0
    stop_reason: str = ""
    note: str = ""


class FreeCooker:
    """The ``Cooker`` of the free-cooking dishes, over the free-cooking macros. What it uses comes off
    ``account``'s inventory record, and a dish its first cook explored goes into the collection."""

    own_page = True

    def __init__(self, free: FreeCookMacros, dishes: FreeDishes, recipes: Recipes, account: Account, log: Callable[[str], None],
                 text: CookingText = CookingText()):
        self._free = free
        self._dishes = dishes
        self._recipes = recipes
        self._account = account
        self._log = log
        self._text = text

    def make(self, order: DishOrder, limits: Allowances, say: Callable[[str], None]) -> Made:
        """Cook the dish for its portions."""
        t = self._text
        say(t("在自由烹饪里做"))
        if order.unknown:
            self._log(f"「{order.recipe}」第 {'、'.join(str(i + 1) for i in order.unknown)} 格选的食材暂时认不出，"
                      "改为自动选最便宜的。")
        run = self.cook(order, limits, progress=lambda done: say(
            t("已做 {n}/{target} 份" if order.portions else "已做 {n} 份", n=done, target=order.portions)))
        if run.portions:
            self._account.stock.look_again()  # though what it used is off what the lists showed already
        if not run.stop_reason:
            return left_out(run.note, t)
        why = stop_text(run.stop_reason)
        line, display = f"{run.portions} 份（自由烹饪），{why}", t("{n} 份（自由烹饪）", n=run.portions) + " · " + t(why)
        if run.note:
            line, display = f"{line}：{run.note}", display + " · " + t(run.note)
        return Made(line, display, run.portions, run.portions, run.stop_reason)

    def cook(self, order: DishOrder, limits: Allowances, progress: Callable[[int], None]) -> FreeCookRun:
        """``make`` without the words: one portion a cook (0: until the stock in range is short)."""
        name = order.recipe
        known = self._account.collected(name)
        if known is False:
            return FreeCookRun(note=NOT_EXPLORED)
        dish, why = self._dishes.dish_for(order, self._recipes, limits, self._account.stock)
        if dish is None or why:
            return FreeCookRun(note=why)
        if not self._free.knows_dishes:  # the cook could not be checked: do not spend the ingredients
            return FreeCookRun(stop_reason="missing_templates", note=NO_PICTURES)
        target = f"做 {order.portions} 份" if order.portions else "做到食材用完"
        self._log(f"「{name}」只能在自由烹饪里做，每次做一份，{target}。"
                  + ("料理记录没有图鉴收集，不知道探索过没有，以结算画面为准。" if known is None else ""))
        self._free.enter()
        with Spending(self._account, self._log, "这道菜") as spending:
            run = FreeCookRun(stop_reason="portions_reached")
            while not order.portions or run.portions < order.portions:
                result = self._free.cook(dish, stock=self._account.stock, uncounted=spending.may_have_used_units)
                if result.outcome not in ("cooked", "unlocked"):
                    if result.outcome == "unclear":
                        spending.may_have_used_units(result.used)
                    return self._ended(name, run.portions, result)
                run.portions += 1
                spending.take_units(result.used)
                if result.outcome == "unlocked":
                    self._log(f"「{name}」是第一次做出来，已经学会。")
                    self._account.mark_learned(name, FREE_ONLY, self._log, explored=True)
                progress(run.portions)
            return run

    def _ended(self, name: str, portions: int, result: FreeCookResult) -> FreeCookRun:
        """How the dish ends after ``portions`` with a cook that did not make it."""
        if result.outcome == "skipped":
            if result.short and not portions:
                return FreeCookRun(note=f"食材不足：{result.reason}")
            run = FreeCookRun(portions, "ingredients_exhausted" if result.short else "free_cook_skipped", result.reason)
        else:
            run = FreeCookRun(portions, "cook_other_dish" if result.made else "cook_unverified",
                              result.reason + "（这一份用掉的在库存记录里先算拿不准）")
        self._log(f"「{name}」停在第 {portions + 1} 份：{run.note}")
        return run

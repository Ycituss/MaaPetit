"""The dish that the player selected at the stove himself: nothing is looked for, and it is cooked as it stands there."""

from __future__ import annotations

from collections.abc import Callable

from obsyc.agent.cooking.recipe_facts import Recipes
from obsyc.agent.cooking.stock.allowance import Allowances
from obsyc.agent.cooking.stove.l3.cook import CookOrder, CookRun
from obsyc.agent.cooking.stove.l3.cook_policy import MAKE_UP_PORTIONS, QUALITY_DESC

from obsyc.agent.cooking.stove.l4.stove import Stove, fills_day, made_text


def run_single(stove: Stove, show: Callable[[str], None], limits: Allowances, *, portions: int = 0, rounds: int = 0) -> CookRun:
    """One cook of the dish already selected at the stove. The option 制作上限 sets how much:
    ``portions`` cooks that many in rounds of up to 5, the last set to what is left, 1 a round
    while the dish has no batch control; ``rounds`` presses 开始烹饪 that often, whatever each
    round makes; with neither it cooks until the ingredients run out. Without a portion count the
    batch is maxed or kept as the game shows it, or set to fill the day's proficiency
    (``fills_day``). With something kept back, the dish's name says which of its slots could take that; when the name
    does not read, any could (``CookOrder.keep``)."""
    t, rules = stove.text, stove.rules
    rounds = 0 if portions else rounds
    fill = fills_day(rules, bool(portions or rounds))
    recipes = Recipes.load() if fill or limits.kept else None
    name = (stove.macros.selected_dish(recipes.category) or "") if recipes else ""
    daily = recipes.daily_portions(name) if recipes and fill else None
    if portions:
        limit = f"做 {portions} 份"
        batch = "每轮按剩下的份数调量，最多 5 份，没有数量条时每轮 1 份"
    else:
        limit = f"最多 {rounds} 轮" if rounds else "不限份数"
        batch = "每轮自动拉满数量" if rules.auto_max else "保持当前数量"
        if fill:
            batch = f"先做 {daily} 份，之后每轮 1 份，最多补做 {MAKE_UP_PORTIONS} 份" if daily else "未确认每日有效份数，每轮只做 1 份"
    stove.task.log(f"自动做菜已启动（{limit}；{batch}；{QUALITY_DESC[limits.max_rank]}）。")
    title = t("自动做菜") + " · " + t("当前选中的菜")
    show(title)
    order = CookOrder(portions, rounds, singles_after=(daily or "always") if fill else None,
                      max_rank=limits.max_rank, keep=limits.kept, slot_names=recipes.slots.get(name) if recipes and limits.kept else None)
    return stove.cook(order, lambda run: show(f"{title}\n{made_text(run, portions, rounds, t)}"))

"""The dishes of the recipe list, made at the stove (``StoveCooker``).

A dish below 掌握 has no batch control on the cooking screen and cooks 1 at a time. The account
record's proficiency of each dish tells the stove what to expect (``bar_expected``); the screen decides (see
``cooking.stove.l3.stove``).

The dish is selected in the recipe list already (``recipes.l4.listed_dishes``), so what shows beside the list is its own, and it is cooked
for its portions (``cooking.stove.l4.stove``). The player may have
chosen what goes into a slot. The stock of such ingredients is read off the slot lists once in a run
and kept in step from dish to dish (``Ledger``), since reading a list takes seconds. A slot may
have several ingredients chosen: it uses one of them at a time and turns to the next when that runs
out (``rotation``), so the portions are cooked from what they hold together. Slots left to the game
are looked at only when something is kept back (``slot_guard``).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import NamedTuple

from obsyc.agent.cooking.dish.l4.cooker import DishOrder, Made, NotCooked
from obsyc.agent.cooking.dish.l4.endings import stop_text
from obsyc.agent.cooking.recipe_facts import Recipes
from obsyc.agent.cooking.slots.l3.chosen_slot import SlotChoice
from obsyc.agent.cooking.stock.allowance import Allowance, Allowances
from obsyc.agent.cooking.stove.l3.cook import CookOrder, CookRun
from obsyc.agent.layers.l3.failure import MacroFailed

from obsyc.agent.cooking.stove.l4.choices import chosen_slots, slot_choice
from obsyc.agent.cooking.stove.l4.rotation import Rotation, Turn, listed
from obsyc.agent.cooking.stove.l4.slot_guard import guard_slots
from obsyc.agent.cooking.stove.l4.stove import Stove, fills_day, made_text

MASTERED = 2  # proficiency 掌握 (0 待掌握, 1 入门): from here the cooking screen has the batch bar


def bar_expected(proficiency: int | None) -> bool | None:
    """What the record says of a dish's batch controls: False below 掌握, True at 掌握 or above, None when nothing is known."""
    return None if proficiency is None else proficiency >= MASTERED


class Cooked(NamedTuple):
    """How a cook went, and whether to tell the portions it made: not of one that went on until the
    ingredients ran out, whose rounds are told."""

    run: CookRun
    in_portions: bool


@dataclass(frozen=True)
class _Dish:
    """One dish to cook, selected at the stove."""

    order: DishOrder
    choices: tuple[SlotChoice, ...]  # the chosen slots, each with the first of its ingredients
    limits: Allowances
    say: Callable[[str], None]  # shows how it is going
    bar_expected: bool | None
    fills_day: bool


def _limited(choice: SlotChoice) -> str:
    """What was asked of the ingredient, for the log."""
    return f"（{choice.allowed}）" if not choice.allowed.open else ""


class StoveCooker:
    """The ``Cooker`` of the dishes in the recipe list."""

    own_page = False  # 开始烹饪 is beside the list

    def __init__(self, stove: Stove, recipes: Recipes):
        self._stove, self._macros, self._account, self._log = stove, stove.macros, stove.account, stove.task.log
        self._recipes = recipes

    def make(self, order: DishOrder, limits: Allowances, say: Callable[[str], None]) -> Made:
        """Cook the dish that is selected for its portions."""
        t = self._stove.text
        run, in_portions = self.cook(order, limits, say)
        why = run.note or stop_text(run.stop_reason)
        if in_portions:
            line = f"{run.portions} 份（{run.rounds} 轮）"
            display = t("{n} 份（{rounds} 轮）", n=run.portions, rounds=run.rounds)
        else:
            line, display = f"{run.rounds} 轮", t("共 {n} 轮", n=run.rounds)
        return Made(f"{line}，{why}", f"{display} · {t(why)}", run.rounds, run.portions, run.stop_reason)

    def cook(self, order: DishOrder, limits: Allowances, say: Callable[[str], None]) -> Cooked:
        """``make`` without the words."""
        if order.unknown:
            self._log(f"「{order.recipe}」第 {'、'.join(str(i + 1) for i in order.unknown)} 格选的食材暂时认不出，"
                      "交给游戏自动放。")
        choices = chosen_slots(order, self._recipes, limits)
        if choices:
            self._log(f"「{order.recipe}」指定食材：" + "、".join(
                f"第 {choice.index + 1} 格从{listed(choice.names)}里选，一种用完换下一种" if choice.others else
                f"第 {choice.index + 1} 格用{choice.name}{_limited(choice)}" for choice in choices))
        proficiency = self._account.proficiency(order.recipe)
        return self._cook_dish(_Dish(order, choices, limits, say, bar_expected(proficiency),
                                     fills_day(self._stove.rules, order.portions > 0, proficiency)))

    # ── one dish ────────────────────────────────────────────────────────
    def _cook_dish(self, dish: _Dish) -> Cooked:
        order, stock = dish.order, self._account.stock
        self._stove.other_dish()
        wanted = {name for choice in order.choices for name in choice.names if name in self._recipes.starred}
        try:
            unread = set(self._stove.read_stock(dish.choices, wanted, dish.say))
        except MacroFailed as error:
            self._log(f"检查所用食材的库存失败：{error}")
            return Cooked(CookRun(stop_reason="ingredient_picker_failed", note=str(error)), order.portions > 0)
        if not any(choice.others for choice in dish.choices):
            choices, portions = self.guard(dish, dish.choices, order.portions)
            if len({choice.part for choice in choices}) == len({choice.name for choice in choices}):
                return self._cook_once(dish, choices, portions)
        return _Turns(self, dish, self._log, self._rotation(dish, unread, stock.in_slots(wanted))).run()

    def guard(self, dish: _Dish, choices: tuple[SlotChoice, ...], portions: int) -> tuple[tuple[SlotChoice, ...], int]:
        """``guard_slots``: the choices and the portions with which nothing that is kept back goes into any slot of
        ``dish``."""
        return guard_slots(self._macros, dish.order.recipe, choices, portions, self._recipes, dish.limits, self._account.stock)

    def cook_with(self, dish: _Dish, choices: tuple[SlotChoice, ...], portions: int, *, target: int,
                  made: CookRun) -> CookRun:
        """One cook of up to ``portions``, after the ones that ``made`` some of the dish's ``target``."""
        def progress(run: CookRun) -> None:
            so_far = replace(run, rounds=made.rounds + run.rounds, portions=made.portions + run.portions)
            dish.say(made_text(so_far, target, t=self._stove.text))

        daily = self._recipes.daily_portions(dish.order.recipe)
        order = CookOrder(
            portions, singles_after=(daily - made.portions if daily is not None else "always") if dish.fills_day else None,
            choices=choices,
            # A plan's portion count is an upper bound. Apply the stove's per-stack limit
            # to a single choice too, even when there is no replacement to rotate to.
            rotate=bool(choices),
            slot_names=self._recipes.slots.get(dish.order.recipe), bar_expected=dish.bar_expected, wait_for_menu=False,
            max_rank=dish.limits.max_rank, keep=dish.limits.kept, lasts=True)  # ``guard`` saw to it
        return self._stove.cook(order, progress, dish.say)

    def _cook_once(self, dish: _Dish, choices: tuple[SlotChoice, ...], portions: int) -> Cooked:
        """With the same ingredients to the end."""
        run = self.cook_with(dish, choices, portions, target=portions, made=CookRun())
        if portions != dish.order.portions and run.stop_reason == "portions_reached":
            run.stop_reason = "reserve_held"
        return Cooked(run, (run.portions if dish.fills_day else portions) > 0)

    def _rotation(self, dish: _Dish, unread: set[str], in_slots: set[str]) -> Rotation:
        """What the slots use in turn. ``unread`` was not known before this dish; ``in_slots`` was
        seen in a slot already. Raises ``NotCooked`` when a slot has nothing in the quality range."""
        order, recipes, limits = dish.order, self._recipes, dish.limits

        def units(name: str, limit: Allowance) -> tuple[Mapping[int, int], bool]:
            counts, sure = self._account.stock.usable(name, range(limits.max_rank + 1), limit)
            # Treat the previous record as an estimate until every hidden stack has been checked.
            return counts, sure and name not in unread

        rotation = Rotation(order.choices, limits, choose=lambda index, name, limit: slot_choice(recipes, order.recipe, index, name, limit),
                            quality=lambda name: recipes.quality.get(name, 0), units=units, preferred=in_slots)
        if rotation.out_of_range:
            self._log(f"「{order.recipe}」选的{listed(rotation.out_of_range)}超出「食材品质范围」，不用。")
        if rotation.current(order.portions) is None:
            raise NotCooked("有一格选的食材都超出「食材品质范围」")
        return rotation


class _Turns:
    """A dish whose slots change their ingredient on the way (``Rotation``). The stove cooks with one
    of them until it runs out, then again with the next, up to the portions in all. So it does when
    slots hold one ingredient to different star levels, which it uses one after the other. A slot
    ``guard_slots`` takes over from the game has only the ingredient it shows: the dish ends when
    that runs out."""

    def __init__(self, cooker: StoveCooker, dish: _Dish, log: Callable[[str], None], rotation: Rotation):
        self._cooker = cooker
        self._dish = dish
        self._log = log
        self._rotation = rotation
        self._made = CookRun()  # all turns together
        self._target = dish.order.portions  # less once the inventory record says there is less
        self._cap: int | None = None  # portions still allowed so as not to touch what is kept back (``guard_slots``)

    def run(self) -> Cooked:
        while self._turn():
            pass
        if self._made.stop_reason == "portions_reached" and self._target != self._dish.order.portions:
            self._made.stop_reason = "ingredients_exhausted"
        return Cooked(self._made, (self._target or self._made.portions) > 0)

    def _say(self, text: str) -> None:
        self._log(f"「{self._dish.order.recipe}」{text}。")

    def _end(self, reason: str) -> bool:
        self._made.stop_reason = reason
        return False

    def _turn(self) -> bool:
        """Cook with the ingredients due now; False once the dish is over."""
        left = self._target - self._made.portions if self._target else 0
        turn = self._rotation.current(left)
        if turn is None:
            return self._none_left()
        if left and turn.available is not None and turn.available < left:
            self._say_recorded(turn.available)
            if not turn.available:
                return self._end("ingredients_exhausted")
            left = turn.available
            self._target = self._made.portions + left
        try:
            choices, portions = self._cooker.guard(self._dish, turn.choices, left)
            if self._rotation.hold(choices):
                return True  # plan again with the slots taken over from the game
            portions = self._capped(portions)
        except NotCooked as why:
            if not self._made.rounds:
                raise
            self._say(f"{why}，不再继续做（已完成 {self._made.rounds} 轮）")
            return self._end("reserve_held")
        return self._cook(turn, choices, portions, left)

    def _none_left(self) -> bool:
        """A slot has nothing more to use."""
        rounds = self._made.rounds
        why = "选的食材都用完了" if rounds else "选的食材在列表里都没有能用的"
        if self._rotation.held_out is not None:
            index, name = self._rotation.held_out
            why = f"第 {index + 1} 格接管后只用「{name}」，它没有可以用的了"
        elif self._rotation.gave_up:
            why += "（库存记录里没有的只试了几种；先扫描库存再做，能按记录直接选）"
        self._made.note = why
        self._say(f"{why}（已完成 {rounds} 轮）")
        return self._end("ingredients_exhausted" if rounds else "ingredient_choice_failed")

    def _say_recorded(self, available: int) -> None:
        """The inventory record has less than what is left to cook."""
        limit = f"按库存记录最多制作 {self._made.portions + available} 份"
        if not available and not self._made.rounds:
            raise NotCooked(limit)
        self._say(limit)

    def _capped(self, portions: int) -> int:
        if self._cap is None:
            return portions
        portions = min(portions, self._cap) if portions else self._cap
        if portions <= 0:
            raise NotCooked(stop_text("reserve_held"))
        return portions

    def _cook(self, turn: Turn, choices: tuple[SlotChoice, ...], portions: int, left: int) -> bool:
        self._say("现在用：" + "、".join(
            f"第 {choice.index + 1} 格{choice.name}{_limited(choice)}" for choice in turn.choices))
        part = bool(turn.most) and (not portions or turn.most < portions)  # then others, to leave enough for each slot
        run = self._cooker.cook_with(self._dish, choices, turn.most if part else portions, target=self._target,
                                     made=self._made)
        self._made.go_on(run)
        self._rotation.cooked(run.portions)
        if portions and portions != left:
            self._cap = portions - run.portions
        reached = run.stop_reason == "portions_reached"
        if run.spent:
            self._rotation.turn(run.spent, run.rounds > 0)
        elif not (reached and part):
            return self._end("reserve_held" if reached and portions != left else run.stop_reason)
        return True

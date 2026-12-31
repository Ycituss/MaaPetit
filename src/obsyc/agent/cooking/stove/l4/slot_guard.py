"""The slots a plan leaves to the game, when they could take an ingredient of which some is kept back.

Such a slot shows one ingredient even when the game made up a short stock with another, so:

- showing one that is kept back, the slot is taken over: it becomes a chosen slot
  for that ingredient, refilled through its list as far as it may be used;
- showing another one, the dish is held to what that ingredient's inventory record allows
  (one a dish for every slot that shows it, is chosen for it, or may turn to it when what it shows runs out), so
  the game never has to make it up with one kept back; without a count that the record is sure of the slot is
  taken over to read the list instead;
- showing nothing that reads, the dish is not cooked.
"""

from __future__ import annotations

from collections.abc import Sequence

from obsyc.agent.cooking.dish.l4.cooker import NotCooked
from obsyc.agent.cooking.recipe_facts import Recipes
from obsyc.agent.cooking.slots.l3.chosen_slot import SlotChoice, SlotShown
from obsyc.agent.cooking.stock.allowance import Allowances
from obsyc.agent.cooking.stock.ledger import Ledger
from obsyc.agent.cooking.stove.l3.stove import StoveMacros

from obsyc.agent.cooking.stove.l4.choices import slot_choice


def guard_slots(stove: StoveMacros, recipe: str, choices: tuple[SlotChoice, ...], portions: int, recipes: Recipes,
                limits: Allowances, stock: Ledger) -> tuple[tuple[SlotChoice, ...], int]:
    """The choices to cook ``recipe`` with, and the portions (0: until the ingredients run out), so that the slots left to
    the game keep back what is to be kept, too. Raises ``NotCooked`` when they cannot. Only a slot that accepts such an
    ingredient is looked at, on the cooking screen (nothing is clicked)."""
    names = recipes.slots.get(recipe, [])
    chosen = {choice.index for choice in choices}
    open_slots = [index for index in range(len(names)) if index not in chosen
                  and any(not limits.of(name).open for name in names[index])]
    if not open_slots:
        return choices, portions
    taken_over: list[tuple[int, str]] = []
    others: dict[str, list[SlotShown]] = {}  # by ingredient, the slots that show one of which nothing is kept back
    shown = {seen.index: seen for seen in stove.shown_slots(names)}
    for index in open_slots:
        seen = shown.get(index)
        if seen is None or seen.name is None:
            raise NotCooked(f"第 {index + 1} 格认不准游戏放的食材，这一格可能用到设了保留数量的食材，"
                            "没有做；可以在清单里给这一格指定食材")
        if limits.of(seen.name).open:
            others.setdefault(seen.name, []).append(seen)
        else:
            stove.task.log(f"「{recipe}」第 {index + 1} 格游戏放的是「{seen.name}」，它设了保留数量，接管这一格按保留放料。")
            taken_over.append((index, seen.name))
    for name, slots in others.items():
        # Any slot that takes it draws on the same stock, now or when what it shows runs out. Only for those that are
        # looked at here the dish ends before that.
        uses = len(slots) + sum(1 for index, takes in enumerate(names)
                                if name in takes and index not in open_slots and index not in chosen)
        uses += sum(1 for choice in choices if choice.name == name)
        allowed = _portions_on_record(stove, recipe, name, slots, stock, uses)
        if allowed is None:
            taken_over += [(seen.index, name) for seen in slots]
        else:
            portions = allowed if portions <= 0 else min(portions, allowed)
    extra = [slot_choice(recipes, recipe, index, name, limits.of(name)) for index, name in taken_over]
    return tuple(sorted((*choices, *extra), key=lambda choice: choice.index)), portions


def _portions_on_record(stove: StoveMacros, recipe: str, name: str, slots: Sequence[SlotShown],
                        stock: Ledger, uses: int) -> int | None:
    """The portions the game can fill ``slots`` for with ``name`` alone, of which a dish takes ``uses`` in all, as far as
    the inventory record is sure; None when it is not."""
    count = stock.count(name, slots[-1].rank)
    where = "、".join(f"第 {seen.index + 1} 格" for seen in slots)
    if count is None:
        stove.task.log(f"「{recipe}」{where}游戏放的是「{name}」，库存记录里没有它的数量，接管这一格读库存，"
                  "免得游戏拿设了保留数量的食材补。")
        return None
    allowed = count // uses
    each = f"（每份用 {uses} 个，算上别的能放它的格子）" if uses > len(slots) else ""
    if allowed <= 0:
        raise NotCooked(f"{where}游戏放的「{name}」按库存记录只剩 {count} 个{each}，再做可能让游戏"
                        "拿设了保留数量的食材补，没有做")
    stove.task.log(f"「{recipe}」{where}游戏放的「{name}」按库存记录还有 {count} 个{each}，这道菜最多做 {allowed} 份，"
              "免得游戏拿设了保留数量的食材补。")
    return allowed

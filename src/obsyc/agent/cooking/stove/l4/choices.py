"""What a plan chose for the slots of a dish (``SlotPick``), as a slot of the stove takes it (``SlotChoice``): the one ingredient it has
now, and those that may follow."""

from __future__ import annotations

from collections.abc import Sequence

from obsyc.agent.cooking.dish.l4.cooker import DishOrder
from obsyc.agent.cooking.recipe_facts import Recipes
from obsyc.agent.cooking.slots.l3.chosen_slot import SlotChoice
from obsyc.agent.cooking.stock.allowance import Allowance, Allowances


def slot_choice(recipes: Recipes, recipe: str, index: int, name: str, allowed: Allowance, others: Sequence[str] = ()) -> SlotChoice:
    """Slot ``index`` of ``recipe`` uses ``name`` now, as far as that is ``allowed``. ``others`` may follow."""
    accepts = tuple(dict.fromkeys(recipes.slots[recipe][index]))
    return SlotChoice(index, name, accepts, allowed, tuple((other, recipes.tab(other)) for other in accepts), tuple(others),
                      require_stars=name in recipes.starred)


def chosen_slots(order: DishOrder, recipes: Recipes, limits: Allowances) -> tuple[SlotChoice, ...]:
    """The chosen slots, each with the first of its ingredients. How much may be used of it is settled now, when the
    dish is cooked."""
    return tuple(slot_choice(recipes, order.recipe, pick.index, name, limits.of(name, pick.cap(name)), others)
                 for pick in order.choices for name, *others in [pick.names])

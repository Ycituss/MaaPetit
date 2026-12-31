"""Where the dishes of a run are made. Each place is a package of its own, with a ``Cooker`` in its L4 (``dish.l4.cooker``), and which of
them makes a dish is picked here and nowhere else (``place_of``): a run asks who makes an entry of its list, and does not know which it
is. A new place takes a line there, a function that builds it, and what it is made of in ``KitchenParts``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Protocol

from obsyc.agent.cooking.dish.l4.account import Account
from obsyc.agent.cooking.dish.l4.cooker import Cooker
from obsyc.agent.cooking.free.l3.free import FreeCookMacros
from obsyc.agent.cooking.free.l4.cooker import FreeCooker
from obsyc.agent.cooking.free.l4.explorer import Explorer
from obsyc.agent.cooking.free.l4.free_dish import FreeDishes
from obsyc.agent.cooking.recipe_facts import FREE_ONLY, LISTED, Recipes
from obsyc.agent.cooking.recipes.l3.recipe_list import RecipeListMacros
from obsyc.agent.cooking.recipes.l4.listed_dishes import ListedDishes
from obsyc.agent.cooking.stove.l3.stove import StoveMacros
from obsyc.agent.cooking.stove.l4.cooker import StoveCooker
from obsyc.agent.cooking.stove.l4.stove import Stove

from obsyc.agent.cooking.plans.l4.options import Settings
from obsyc.agent.cooking.plans.l4.plan import Plan, PlanEntry


class KitchenParts(Protocol):
    """What the task works with (``cooking.wiring.kitchen.Kitchen``). Only the stove is there from the beginning: the others
    are built when somebody asks for them."""

    @property
    def stove(self) -> StoveMacros: ...

    @property
    def recipe_list(self) -> RecipeListMacros: ...

    @property
    def free(self) -> FreeCookMacros: ...


type Place = Callable[[KitchenParts, Recipes, Settings, Account], Cooker]  # builds the one who makes the dishes there


def at_the_stove(kitchen: KitchenParts, recipes: Recipes, settings: Settings, account: Account) -> Cooker:
    return StoveCooker(Stove(kitchen.stove, account, settings.rules, settings.text), recipes)


def in_free_cooking(kitchen: KitchenParts, recipes: Recipes, settings: Settings, account: Account) -> Cooker:
    return FreeCooker(kitchen.free, FreeDishes.load(), recipes, account, kitchen.stove.task.log, settings.text)


def place_of(entry: PlanEntry, recipes: Recipes) -> Place | None:
    """Where ``entry`` is made, by whatever it says; None for a dish that is made nowhere (奇迹盛宴, 神秘料理)."""
    category = recipes.category[entry.recipe]
    if category in LISTED:
        return at_the_stove
    return in_free_cooking if category == FREE_ONLY else None


@dataclass(frozen=True)
class Cooks:
    """Who makes the dishes of a run, and in one started to explore who makes a dish known to the game first."""

    recipes: Recipes
    cookers: Mapping[Place, Cooker] = field(default_factory=dict)
    explorer: Explorer | None = None

    @classmethod
    def build(cls, kitchen: KitchenParts, plan: Plan, listed: ListedDishes, recipes: Recipes, settings: Settings, account: Account) -> Cooks:
        """Those that the entries of ``plan`` take. A place is built, once, only when one of them is made there."""
        places = dict.fromkeys(place for entry in plan if (place := place_of(entry, recipes)) is not None)
        return cls(recipes, {place: place(kitchen, recipes, settings, account) for place in places},
                   Explorer(listed, kitchen.free, FreeDishes.load(), recipes, account) if any(entry.unlock for entry in plan) else None)

    def of(self, entry: PlanEntry) -> Cooker | None:
        """Who makes ``entry``; None when nobody does."""
        place = place_of(entry, self.recipes)
        return None if place is None else self.cookers.get(place)

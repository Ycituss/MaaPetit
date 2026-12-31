"""What the tray needs to make a dish, in free cooking or on a 探索菜肴 page: the tool, what may go into each
slot, and the dishes that would claim the same set (``cooking.free.l3.free`` picks the units and cooks).

Tool, per-slot quality, label and candidates come from the game catalog (``cooking.catalog``), as the
plan's do. Rivals (only a free cooking dish has them) follow ``recipe_inventory.alternative_recipes``
at a58ae498: specific dishes outrank mixed ones, and among them a dish of the same or a higher
quality claims a set it also fits.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

from obsyc.agent.cooking.catalog import CookingCatalog, Recipe, load_catalog
from obsyc.agent.cooking.dish.l4.cooker import DishOrder, SlotPick
from obsyc.agent.cooking.free.l3.free_units import FreeDish, FreeSlot, Rival
from obsyc.agent.cooking.recipe_facts import Recipes
from obsyc.agent.cooking.stock.allowance import Allowances
from obsyc.agent.cooking.stock.ledger import Ledger

APPLIANCE_KEYS = ("pot", "oven", "juicer")
SLOT_QUALITY = ("normal", "blue", "purple", "gold")
SLOT_QUALITY_NAMES = {"blue": "蓝色", "purple": "紫色", "gold": "金色"}
SLOT_LIMIT = 4  # the tray of free cooking and of a 探索菜肴 page takes four units


def slot_ranks(requirement: str, limit: int) -> tuple[int, ...]:
    """Background ranks a slot accepts within the quality range (``recipe_inventory.slot_ranks``):
    a plain slot takes any up to ``limit``, a coloured one exactly its colour."""
    if requirement == "normal":
        return tuple(range(limit + 1))
    if requirement in SLOT_QUALITY:
        rank = SLOT_QUALITY.index(requirement)
        if rank <= limit:
            return (rank,)
    return ()


def _mixed(recipe: Recipe) -> bool:
    return any("veg_dish" in slot.accepts for slot in recipe.slots)


def _requirements(recipe: Recipe) -> list[str]:
    return [str(slot.quality) for slot in recipe.slots]


def _groups(recipe: Recipe) -> list[tuple[str, ...]]:
    """The candidates of each slot; empty when the catalog lists none for the dish."""
    if all(slot.names is None for slot in recipe.slots):
        return []
    return [slot.names or () for slot in recipe.slots]


def _caps(picks: Sequence[SlotPick]) -> dict[str, int]:
    """The most stars to use of an ingredient, where a group sets that. Set for one slot it holds in every slot here:
    which slot a unit goes to is not decided per ingredient."""
    caps: dict[str, int] = {}
    for name, stars in (cap for pick in picks for cap in pick.caps):
        caps[name] = min(stars, caps.get(name, stars))
    return caps


class FreeDishes:
    """Every recipe as the tray makes it: its tool, and what each slot takes at which quality, by
    recipe id (the catalog's ``Recipe``)."""

    def __init__(self, recipes: Mapping[str, Recipe]):
        self.recipes = recipes

    @classmethod
    def load(cls, catalog: CookingCatalog | None = None) -> "FreeDishes":
        """From the game catalog (the bundled one by default)."""
        return cls((catalog or load_catalog()).recipes)

    def rivals(self, name: str) -> tuple[Rival, ...]:
        dish = self.recipes[name]
        own = _groups(dish)
        quality = max((SLOT_QUALITY.index(q) for q in _requirements(dish) if q in SLOT_QUALITY), default=0)
        mixed = _mixed(dish)
        found = []
        for other, recipe in self.recipes.items():
            groups = _groups(recipe)
            if other == name or not groups or len(groups) != len(own):
                continue
            if recipe.appliance != dish.appliance:
                continue
            other_mixed = _mixed(recipe)
            if not mixed and other_mixed:
                continue  # a specific dish outranks a mixed one
            requirements = _requirements(recipe)
            if len(requirements) != len(groups) or not all(q in SLOT_QUALITY for q in requirements):
                continue
            if (mixed and not other_mixed) or max(SLOT_QUALITY.index(q) for q in requirements) >= quality:
                found.append(Rival(other, tuple((frozenset(group), slot_ranks(q, 3))
                                                for group, q in zip(groups, requirements))))
        return tuple(found)

    def dish(self, name: str, tab: Callable[[str], int], limits: Allowances, picks: Sequence[SlotPick] = (), *,
             slot_limit: int = SLOT_LIMIT) -> tuple[FreeDish | None, str]:
        """What free cooking needs to make ``name``, or None and why it cannot. A slot with
        ingredients chosen for it takes only those. ``limits`` hold for every slot here, since
        the task picks every ingredient in free cooking."""
        recipe = self.recipes.get(name)
        groups = _groups(recipe) if recipe is not None else []
        if recipe is None or not groups:
            return None, "缺少这道菜的槽位资料"
        if recipe.appliance not in APPLIANCE_KEYS:
            return None, "缺少这道菜的厨具资料"
        if len(groups) > slot_limit:
            return None, f"最多放 {slot_limit} 份食材，这道菜要 {len(groups)} 格"
        chosen = {pick.index: pick.names for pick in picks}
        slots = []
        for index, (slot, group) in enumerate(zip(recipe.slots, groups)):
            requirement = str(slot.quality)
            ranks = slot_ranks(requirement, limits.max_rank)
            if not ranks:
                color = SLOT_QUALITY_NAMES.get(requirement, requirement)
                return None, f"第 {index + 1} 格要{color}食材，超出「食材品质范围」"
            candidates = chosen.get(index, tuple(dict.fromkeys(group)))
            slots.append(FreeSlot(slot.label or f"第 {index + 1} 格", candidates, ranks))
        names, caps = sorted({candidate for slot in slots for candidate in slot.candidates}), _caps(picks)
        return FreeDish(name, recipe.appliance, tuple(slots), {n: limits.of(n, caps.get(n)) for n in names},
                        tuple((n, tab(n)) for n in names), self.rivals(name)), ""

    def dish_for(self, order: DishOrder, recipes: Recipes, limits: Allowances,
                 stock: Ledger) -> tuple[FreeDish | None, str]:
        """``dish`` as it was ordered, and why it is not to be made: also
        when the inventory record has nothing usable for a slot (the dish is given then too)."""
        dish, why = self.dish(order.recipe, recipes.tab, limits, order.choices)
        return dish, why if dish is None else _short_slot(dish, stock)


def _short_slot(dish: FreeDish, stock: Ledger) -> str:
    """The first slot the inventory record has nothing usable for; "" when it cannot tell."""
    for index, slot in enumerate(dish.slots):
        if stock.has_any(slot.candidates, slot.ranks, dish.allowed) is False:
            shown = "、".join(slot.candidates[:4]) + ("等" if len(slot.candidates) > 4 else "")
            color = (SLOT_QUALITY_NAMES.get(SLOT_QUALITY[slot.ranks[0]], "")
                     if len(slot.ranks) == 1 and slot.ranks[0] > 0 else "")
            return (f"第 {index + 1} 格（{slot.label}）要{color}{shown}，库存记录里没有能用的"
                    "（品质、星级范围和保留数量都算上）；拿到后重新扫描库存再试")
    return ""

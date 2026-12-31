"""The units one portion of a dish takes in free cooking, chosen without looking at the screen.

* Each slot takes the cheapest stack in stock: the lowest quality, then the fewest stars.
* An ingredient gives only what its ``Allowance`` lets go (``FreeDish.allowed``).
* A set that another dish would claim first (``FreeDish.rivals``, as
  ``recipe_inventory.alternative_recipes`` works it out) is not used.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import permutations

from obsyc.agent.cooking.free.l2.free import APPLIANCES

from obsyc.agent.cooking.stock.allowance import Allowance, PoolKey
from obsyc.agent.cooking.stock.units import Stack, StackKey

CLAIMED = "能凑出的食材组合也可能做成别的菜"
PLAN_TRIES = 256
HIGH_QUALITY = 2  # purple: the game asks before it uses that, or gold


@dataclass(frozen=True)
class FreeSlot:
    """One slot of the dish: the ingredients it accepts and the background ranks allowed."""

    label: str
    candidates: tuple[str, ...]
    ranks: tuple[int, ...]


@dataclass(frozen=True)
class Rival:
    """Another dish of the same tool and slot count that would claim some sets first."""

    name: str
    slots: tuple[tuple[frozenset[str], tuple[int, ...]], ...]

    def claims(self, units: Sequence[StackKey]) -> bool:
        return len(units) == len(self.slots) and any(
            all(unit.name in group and unit.rank in ranks for unit, (group, ranks) in zip(order, self.slots))
            for order in permutations(units))


@dataclass(frozen=True)
class FreeDish:
    name: str
    appliance: str  # pot, oven or juicer
    slots: tuple[FreeSlot, ...]
    allowed: Mapping[str, Allowance]  # what may be used of each ingredient that some slot accepts
    tabs: tuple[tuple[str, int], ...] = ()  # the list tab (``INVENTORY_TABS`` index) of each ingredient
    rivals: tuple[Rival, ...] = ()

    @property
    def tool(self) -> str:
        """The appliance as the game calls it."""
        return APPLIANCES.get(self.appliance, self.appliance)

    @property
    def candidates(self) -> set[str]:
        return {name for slot in self.slots for name in slot.candidates}

    def tab(self, name: str) -> int:
        return next((tab for known, tab in self.tabs if known == name), 0)

    @property
    def list_tabs(self) -> list[int]:
        """The list tabs to read for the candidates: their own, or 全部 (0) when one of them is only
        there or they span many."""
        tabs = sorted({self.tab(name) for name in self.candidates})
        return [0] if 0 in tabs or len(tabs) > 3 else tabs

    def takes(self, stack: StackKey) -> bool:
        """``stack`` is of a quality some slot takes, and may be used."""
        return any(stack.rank in slot.ranks for slot in self.slots) and self.allowed[stack.name].takes(stack)


@dataclass(frozen=True)
class Portion:
    """What goes into the tray for one cook of ``dish``: a unit for each slot, in slot order."""

    dish: FreeDish
    units: tuple[StackKey, ...]

    @property
    def hq_allowed(self) -> bool:
        """The game may ask about high-quality ingredients, and the answer is yes: one of the units is, and only such as may be used
        are taken (``FreeDish.takes``)."""
        return any(unit.rank >= HIGH_QUALITY for unit in self.units)

    def describe(self) -> list[str]:
        return [unit.describe() for unit in self.units]


class Spare:
    """The units a stock can give of what the dish may use, less the ones taken so far."""

    def __init__(self, dish: FreeDish, stock: Mapping[StackKey, int]):
        self._dish = dish
        self._stacks: dict[StackKey, int] = {}  # those that may go in
        self._pools: dict[tuple[str, PoolKey], int] = {}  # what each pool can spare
        self._ingredients: dict[str, int] = {}  # what may be used of an ingredient in all
        there: dict[str, list[Stack]] = {}
        for stack, count in stock.items():
            there.setdefault(stack.name, []).append(Stack(stack, count))
        for name, stacks in there.items():
            may = dish.allowed[name].of(stacks)
            self._stacks.update((stack, count or 0) for stack, count in may.allowed)
            self._pools.update(((name, pool.stars), pool.spare) for pool in may.pools)
            self._ingredients[name] = may.usable

    def _pool(self, stack: StackKey) -> tuple[str, PoolKey]:
        return stack.name, self._dish.allowed[stack.name].pool(stack)

    def options(self, slot: FreeSlot) -> list[StackKey]:
        """The stacks ``slot`` may take a unit of, cheapest first."""
        return sorted(stack for stack, count in self._stacks.items()
                      if count > 0 and stack.name in slot.candidates and stack.rank in slot.ranks
                      and self._pools[self._pool(stack)] > 0)

    def take(self, stack: StackKey) -> bool:
        """Take one unit of ``stack``; False when it, or what may be used of its ingredient, is used up."""
        if self._stacks[stack] <= 0 or self._pools[self._pool(stack)] <= 0 or self._ingredients[stack.name] <= 0:
            return False
        self._add(stack, -1)
        return True

    def put_back(self, stack: StackKey) -> None:
        self._add(stack, 1)

    def _add(self, stack: StackKey, units: int) -> None:
        self._stacks[stack] += units
        self._pools[self._pool(stack)] += units
        self._ingredients[stack.name] += units


def _cheapest(options: Sequence[Sequence[StackKey]], spare: Spare, rivals: Sequence[Rival]) -> list[StackKey] | None:
    """The first set, one of each slot's ``options``, that ``spare`` can give and no rival claims:
    the slot with the fewest options is filled first, each from its cheapest. None, with ``spare`` as
    it was, when there is none; past ``PLAN_TRIES`` sets only the last slot's options are gone through."""
    order = sorted(range(len(options)), key=lambda slot: len(options[slot]))
    chosen: dict[int, StackKey] = {}
    tries = 0

    def units() -> list[StackKey]:
        return [chosen[slot] for slot in range(len(options))]

    def fill(position: int) -> bool:
        nonlocal tries
        if position == len(order):
            tries += 1
            return not any(rival.claims(units()) for rival in rivals)
        if tries >= PLAN_TRIES:
            return False
        slot = order[position]
        for stack in options[slot]:
            if not spare.take(stack):
                continue
            chosen[slot] = stack
            if fill(position + 1):
                return True
            spare.put_back(stack)
        return False

    return units() if fill(0) else None


def plan_units(dish: FreeDish, stock: Mapping[StackKey, int]) -> tuple[list[StackKey] | None, str]:
    """The cheapest unit for every slot, constrained slots first, with no rival claiming the set.
    An ingredient gives only what may be used of it. ``stock`` has only stacks that may go in
    (``FreeDish.takes``), so when some of it has to stay, this errs on the side of keeping more.
    Returns the units in slot order, or None and why not."""
    spare = Spare(dish, stock)
    options = [spare.options(slot) for slot in dish.slots]
    for index, (slot, stacks) in enumerate(zip(dish.slots, options)):
        if not stacks:
            kept = any(not dish.allowed[name].open for name in slot.candidates)
            return None, (f"第 {index + 1} 格（{slot.label}）在品质和星级范围内没有可用的食材"
                          + ("（已扣掉保留数量）" if kept else ""))
    units = _cheapest(options, spare, dish.rivals)
    if units is not None:
        return units, ""
    claimed = _cheapest(options, spare, ())
    if claimed is None:
        return None, "库存不够每格各放一份"
    names = [rival.name for rival in dish.rivals if rival.claims(claimed)][:3]
    return None, (f"{CLAIMED}（{'、'.join(names)}），没有选料；"
                  "可以在菜谱列表里选中它，点「探索菜肴」手动探索")

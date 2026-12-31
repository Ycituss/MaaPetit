"""What a run knows of how much there is of each ingredient: what the slot lists showed, less what the run used of it since, and for the
rest the inventory on the account's record, a look of some time ago (``shared.inventory``). Whoever sees or uses something says so
(``Ledger.saw``, ``used``, ``doubted``), and whoever asks after that is told what is left. How many of it may be used is not known here:
whoever asks brings the ``Allowance``.

Cooking counts in units of a stack (``StackKey``), the record by material and star level: what is said in one is put into the other here
and nowhere else. The record itself is opened, and written, by whoever keeps it (``cooking.dish.l4.account``).
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cached_property

from obsyc.agent.cooking.catalog import load_catalog
from obsyc.agent.cooking.names import MaterialIndex
from obsyc.agent.cooking.stock import refill
from obsyc.agent.cooking.stock.allowance import Allowance
from obsyc.agent.cooking.stock.units import NO_STARS, STAR_LEVELS, Stack, StackKey, Used, units_in
from obsyc.agent.shared.inventory import Inventory, Level

Levels = dict[str, dict[int, int]]  # units as the record has them: by material id and star level


@dataclass(frozen=True)
class Badge:
    """The ``N −`` on a stack in use: ``placed`` units of it are in the dish's slots, ``owned`` are there in
    all (None when the count did not read)."""

    stack: StackKey
    placed: int
    owned: int | None


@dataclass(frozen=True)
class Survey:
    """What a list showed of one ingredient, stack by stack: a slot's, or the one beside the tray. The counts say how much there is at
    least: the list may leave out what the slots hold. A badge confirms the current placement, never a future refill."""

    tab: int  # the list's tab that has them
    stacks: tuple[Stack, ...]
    badge: Badge | None = None

    def after(self, used: Used, stack_size: int | None = None) -> Survey | None:
        """The amounts still known after cooking. Never spend an uncertain level twice. None once a star level runs out by
        these numbers: it may be there still, so nobody knows any more which levels there are."""
        left, units = list(self.stacks), used.units
        # Use the observed stack before falling back to the pool. Equal counts are interchangeable.
        stack = Stack(StackKey(used.rank or 0, used.stars or 0, used.name), stack_size)
        if None not in (used.rank, used.stars) and stack_size is not None and stack_size >= units and stack in left:
            left[left.index(stack)] = Stack(stack.key, stack_size - units)
        else:
            for i in sorted(range(len(left)), key=lambda i: refill.order(left[i])):
                key, count = left[i]
                if used.stars in (None, key.stars) and used.rank in (None, key.rank):
                    taken = min(units, count or 0)
                    if count is not None:
                        left[i] = Stack(key, count - taken)
                    if used.stars is not None and used.rank is not None:
                        units -= taken
        stacks = tuple(stack for stack, was in zip(left, self.stacks) if stack == was or stack.count != 0)
        ran_out = {stack.key.stars for stack in left} - {stack.key.stars for stack in stacks}
        return None if ran_out else replace(self, stacks=stacks, badge=None)


class Ledger:
    """The stock as a run goes by it, for the record of one account: ``inventory`` opens that as it is now, for each round takes what
    it used off it. Without one nothing is on record."""

    def __init__(self, inventory: Callable[[], Inventory] = Inventory):
        self._inventory = inventory
        self._seen: dict[str, Survey] = {}  # what the slot lists showed, less what was used since. Never seeded from a previous run

    # ── what the run sees, and uses ─────────────────────────────────────
    def saw(self, shown: Mapping[str, Survey]) -> None:
        """The lists of these ingredients were read, from the top to the end. From now on a slot is filled by that, without reading
        its list again."""
        self._seen.update(shown)

    def used(self, used: Used, stack_size: int | None = None) -> None:
        """These units went into a cook. ``stack_size``: what the stack held that they came from, when that is known. A list that no
        longer says which star levels there are is forgotten, and read again when the ingredient is needed. The record has to be told
        as well."""
        if (survey := self.shown(used.name)) is not None:
            left = survey.after(used, stack_size)
            if left is None:
                del self._seen[used.name]
            else:
                self._seen[used.name] = left

    def doubted(self, used: Sequence[Used]) -> None:
        """A cook was started and nobody saw what came of it: at most these went into it. What their lists showed holds no more."""
        for use in used:
            self._seen.pop(use.name, None)

    def forget_badges(self) -> None:
        """The slots are those of another dish now, or were filled anew: the stock is still what it was, which stacks they were seen
        to hold is not."""
        for name, survey in self._seen.items():
            if survey.badge is not None:
                self._seen[name] = replace(survey, badge=None)

    def look_again(self) -> None:
        """Every list is read anew from now on."""
        self._seen.clear()

    # ── what the lists showed ───────────────────────────────────────────
    def shown(self, name: str) -> Survey | None:
        """What is left of what the list of ``name`` showed; None when nobody has read it in this run."""
        return self._seen.get(name)

    def unread(self, names: Collection[str]) -> set[str]:
        """Those of ``names`` whose list nobody has read in this run."""
        return {name for name in names if self.shown(name) is None}

    def in_slots(self, names: Collection[str]) -> set[str]:
        """Those of ``names`` that the slots of the dish at hand had units of when their lists were read."""
        return {name for name in names if (survey := self.shown(name)) is not None and survey.badge is not None}

    # ── what is left, and how sure ──────────────────────────────────────
    def count(self, name: str, rank: int | None = None) -> int | None:
        """How many there are of ``name``, every star level together, when the inventory record is sure of it. None when it
        is not: it has no number or an old one, or a cook that nobody saw the end of may have used some. Whoever goes by this may use up
        what is there to the last unit."""
        material = self._material(name, rank)
        return None if material is None else self._inventory().standing(material)

    def usable(self, name: str, ranks: Collection[int], allowed: Allowance) -> tuple[dict[int, int], bool]:
        """The units of ``name`` known to be there that may be used, at one of these quality ``ranks``, by star level
        (``Stock.levels``), and whether there are surely no more: not when a list was seen, for the bag may have more by now, nor
        when the record leaves anything open, or a stack a scan could not read may be one of them."""
        if (shown := self.shown(name)) is not None:
            return allowed.of(shown.stacks).levels(), False
        inventory = self._whole_record()
        return self._on_record(inventory, name, ranks, allowed) if inventory else ({}, False)

    def has_any(self, names: Sequence[str], ranks: Collection[int], allowed: Mapping[str, Allowance]) -> bool | None:
        """Whether the inventory record has a unit of one of ``names`` that may be used, at one of these ranks. False only
        when the record leaves nothing open and shows none, and no stack a scan could not read might be one; None when it
        cannot tell."""
        inventory = self._whole_record()
        if inventory is None:
            return None
        every = True
        for name in names:
            units, sure = self._on_record(inventory, name, ranks, allowed[name])
            if any(units.values()):
                return True
            every = every and sure
        return False if every else None

    def for_tray(self, allowed: Mapping[str, Allowance], takes: Callable[[StackKey], bool]) -> dict[StackKey, int] | None:
        """The inventory record's units that a tray may be filled with, without a look at the list beside it: of these
        ingredients the stacks it ``takes``. None when the record cannot plan on its own, as it leaves something open. Left
        out, so that the plan never takes them from the record: an ingredient it has no material for (the scan could not
        have named it either), and one that has units to keep (a unit placed is never counted again, ``counts=False``, so a
        record ahead of the bag would eat into what has to stay). When what is left cannot fill the dish, the macro reads
        the list instead. Stacks the scan left unread are not counted: the plan takes what the record
        knows is there, the cheapest of that (a stack left unread can only make the record count less than the bag holds). A
        free cooking dish takes hundreds of ingredients, so one of them unknown must not send every cook through the list."""
        inventory = self._whole_record()
        if inventory is None:
            return None
        return units_in((Stack(key, level.count) for name, may in allowed.items() if not may.keeps
                         for key, level in self._stacks(inventory, name)), takes)

    def _whole_record(self) -> Inventory | None:
        """The ingredients on record when it leaves nothing open: only then does it say more than a look at the game."""
        inventory = self._inventory()
        return inventory if inventory.complete and inventory.numbers else None

    def _on_record(self, inventory: Inventory, name: str, ranks: Collection[int], allowed: Allowance) -> tuple[dict[int, int], bool]:
        stacks = [(key, level) for key, level in self._stacks(inventory, name) if key.rank in ranks]
        sure = bool(self._materials.materials(name)) and all(level.sure for _, level in stacks)
        return allowed.of([Stack(key, level.count) for key, level in stacks if level.count]).levels(), sure

    # ── as the record has it ────────────────────────────────────────────
    @cached_property
    def _materials(self) -> MaterialIndex:
        return MaterialIndex.load()

    @cached_property
    def _starred(self) -> frozenset[str]:
        return frozenset(material.name for material in load_catalog().materials.values() if len(material.sell_prices) == len(STAR_LEVELS))

    def _material(self, name: str, rank: int | None) -> str | None:
        material = self._materials.material_id(name, rank if rank is not None else -1)
        return None if material is None else str(material)

    def _stacks(self, inventory: Inventory, name: str) -> Iterator[tuple[StackKey, Level]]:
        for material, rank in self._materials.materials(name):
            levels = inventory.levels(str(material))
            for stars, level in enumerate(levels, start=1 if len(levels) > 1 else NO_STARS):
                yield StackKey(rank, stars, name), level

    def read_in_full(self, surveys: Mapping[str, Survey]) -> tuple[Levels, dict[str, str]]:
        """The star levels that the lists showed all of: never a partial sum over a previous reading,
        in either scan order. And the names of the materials."""
        names: dict[str, str] = {}
        totals: dict[tuple[str, int], int] = {}
        incomplete: set[tuple[str, int]] = set()
        for name, survey in surveys.items():
            for key, count in survey.stacks:
                material = self._material(name, key.rank)
                if material is None or (not key.stars and name in self._starred):
                    continue  # an in-use badge can hide the star marks
                names[material] = name
                if count is None:
                    incomplete.add((material, key.stars))
                else:
                    totals[material, key.stars] = totals.get((material, key.stars), 0) + count
        levels: Levels = {}
        for (material, stars), count in totals.items():
            if (material, stars) not in incomplete:
                levels.setdefault(material, {})[stars] = count
        return levels, names

    def by_material(self, used: Sequence[Used]) -> tuple[Levels, dict[str, str]]:
        """``used`` by material and star level, 0 when that is not known, and the names of the materials."""
        levels: Levels = {}
        names: dict[str, str] = {}
        for use in used:
            material = self._material(use.name, use.rank)
            if material is None:
                continue
            names[material] = use.name
            mine = levels.setdefault(material, {})
            mine[use.stars or 0] = mine.get(use.stars or 0, 0) + use.units
        return levels, names

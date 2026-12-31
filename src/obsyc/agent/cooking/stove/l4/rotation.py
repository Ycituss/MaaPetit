"""自动做菜 with several ingredients chosen for a slot (``SlotPick.names``): the slot uses one of
them at a time and turns to the next when it runs out.

The cooking screen shows one ingredient a slot, so a round never mixes them: what is left of one
is cooked first, in a smaller round if need be, and the next round uses the next one. The order is
settled once a dish: ingredients the inventory record has first, the lower quality before the
higher, then the larger stock; those the record does not have come last, since the bag may hold
more than the last scan saw. Reading a slot's list for one that is not there takes seconds, so
after ``MAX_MISSES`` of them in a row the rest are not tried.

Slots may share ingredients. As far as the inventory record goes, a slot takes the first one in
its order that still leaves enough for every slot to cook the portions ahead, and only for as many
portions as that holds: an ingredient that is another slot's only one is left to it. Past what the
record knows the order alone decides.

Slots may also hold one ingredient to different star levels (an ingredient group's limit). It is
then taken apart by star level: the levels the same slots may use go together, and a slot goes from
one part to the next as it does between ingredients. No part has a level of another, so the stove
never counts a unit for two of them.

Nothing here looks at the screen: the stove cooks one ingredient a slot as before and says which
slots ran out (``CookRun.spent``).
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass

from obsyc.agent.cooking.dish.l4.cooker import SlotPick
from obsyc.agent.cooking.slots.l3.chosen_slot import SlotChoice
from obsyc.agent.cooking.stock.allowance import Allowance, Allowances

MAX_MISSES = 5  # ingredients in a row the list did not have, before those the record lacks are given up
NAMED = 4  # ingredients named in a log line before 等 N 种


def listed(names: Sequence[str]) -> str:
    """``「甲」「乙」「丙」``, or the first few and how many there are."""
    shown = "".join(f"「{name}」" for name in names[:NAMED])
    return shown if len(names) <= NAMED else f"{shown}等 {len(names)} 种"


Unit = tuple[str, int]  # an ingredient's units of one star level (0: no stars, or not told apart)


def enough(stock: Mapping[Unit, int], needs: Sequence[tuple[Collection[Unit], int]]) -> bool:
    """Whether ``stock`` fills every need at once: (what will do, units), a unit going to one need
    only. It does when no group of needs asks for more than all that any of them takes (Hall's
    theorem)."""
    held: dict[int, int] = {}  # units by the needs that take them, a bit each
    for unit, count in stock.items():
        takers = sum(1 << at for at, (units, _) in enumerate(needs) if unit in units)
        held[takers] = held.get(takers, 0) + count
    return all(sum(count for takers, count in held.items() if takers & group)
               >= sum(count for at, (_, count) in enumerate(needs) if group >> at & 1)
               for group in range(1, 1 << len(needs)))


def _largest(limit: int, holds: Callable[[int], bool]) -> int:
    """The largest count from 1 to ``limit`` for which ``holds``, 0 for none; a count holds only
    when every smaller one does."""
    return bisect_left(range(1, limit + 1), True, key=lambda count: not holds(count))


@dataclass(frozen=True)
class Use:
    """An ingredient as a slot uses it: ``levels`` are the star levels it takes, all the slot may use
    of it or, ``apart``, only some of them."""

    name: str
    levels: tuple[int, ...]
    apart: bool = False

    @property
    def units(self) -> frozenset[Unit]:
        return frozenset((self.name, level) for level in self.levels)


@dataclass(frozen=True)
class Turn:
    """What the slots use next."""

    choices: tuple[SlotChoice, ...]
    most: int  # portions to cook before looking again, so that enough is left for every slot; 0: no limit
    available: int | None  # feasible portions across all remaining choices, if fully inventoried


class Rotation:
    """The ingredient each chosen slot uses now, within the ``limits`` of the dish. ``choose`` builds the choice of
    one ingredient for a slot; ``quality`` is its quality rank; ``units`` the units known to be there that the slot
    may take of it, by star level, and whether there are surely no more."""

    def __init__(self, picks: Sequence[SlotPick], limits: Allowances, *, choose: Callable[[int, str, Allowance], SlotChoice],
                 quality: Callable[[str], int], units: Callable[[str, Allowance], tuple[Mapping[int, int], bool]],
                 preferred: Collection[str] = ()):
        self._choose = choose
        self._limits = limits
        self._units = units
        self._stock: dict[Unit, int] = {}  # units known to be left
        self._sure = True  # the record knows of every unit
        self._may: dict[tuple[int, str], Allowance] = {}  # what a slot may use of an ingredient
        self._order: dict[int, list[Use]] = {}
        self._held: dict[int, str] = {}  # slots taken over from the game, with the one ingredient they use
        self._using: dict[int, Use] = {}
        self._misses = 0
        self.gave_up = False  # some were not tried after ``MAX_MISSES``
        self.out_of_range: list[str] = []  # chosen for a slot, but above the quality range
        for pick in picks:
            names = [name for name in pick.names if quality(name) <= limits.max_rank]
            self.out_of_range += [name for name in pick.names if name not in names and name not in self.out_of_range]
            left = {use: self._left(use) for use in [self._add(pick.index, name, limits.of(name, pick.cap(name))) for name in names]}
            self._order[pick.index] = sorted(left, key=lambda use: (
                not left[use], quality(use.name), use.name not in preferred, -left[use]))
        self._take_apart()

    def _add(self, index: int, name: str, limit: Allowance) -> Use:
        self._may[index, name] = limit
        counts, sure = self._units(name, limit)
        for level, count in counts.items():
            self._stock.setdefault((name, level), count)
        self._sure = self._sure and sure
        return Use(name, limit.levels())

    def _take_apart(self) -> None:
        """Take apart, by star level, the ingredients some slots may not use the same levels of. A
        stack whose stars do not show is left out of those."""
        users: dict[Unit, set[int]] = {}
        differ: dict[str, set[tuple[int, ...]]] = {}
        for (index, name), limit in self._may.items():
            differ.setdefault(name, set()).add(limit.levels())
            for level in limit.levels():
                users.setdefault((name, level), set()).add(index)
        for index, uses in self._order.items():
            parts: list[Use] = []
            for use in uses:
                if len(differ[use.name]) == 1:
                    parts.append(use)
                    continue
                groups: dict[frozenset[int], list[int]] = {}
                for level in use.levels:
                    if level:
                        groups.setdefault(frozenset(users[use.name, level]), []).append(level)
                parts += [Use(use.name, tuple(levels), True) for levels in groups.values()]
            self._order[index] = parts

    def _left(self, use: Use) -> int:
        return sum(self._stock.get(unit, 0) for unit in use.units)

    def _leave(self, use: Use, count: int) -> None:
        """No more than ``count`` units of ``use`` are left; the fewest stars went first."""
        for level in reversed(use.levels):
            if (use.name, level) in self._stock:
                kept = min(self._stock[use.name, level], max(0, count))
                self._stock[use.name, level] = kept
                count -= kept

    @property
    def names(self) -> tuple[str, ...]:
        """Every ingredient still open to some slot."""
        return tuple(dict.fromkeys(use.name for uses in self._order.values() for use in uses))

    @property
    def held_out(self) -> tuple[int, str] | None:
        """A slot taken over from the game whose ingredient ran out, and that ingredient."""
        return next(((index, name) for index, name in self._held.items() if not self._order[index]), None)

    def hold(self, choices: Sequence[SlotChoice]) -> bool:
        """Plan for the slots among ``choices`` taken over from the game too (``guard_slots``). Each
        keeps to its one ingredient. False when there are none that were not known yet."""
        fresh = [choice for choice in choices if choice.index not in self._order]
        for choice in fresh:
            self._held[choice.index] = choice.name
            self._order[choice.index] = [self._add(choice.index, choice.name, self._limits.of(choice.name))]
        if fresh:
            self._take_apart()
        return bool(fresh)

    def _choice(self, index: int, use: Use) -> SlotChoice:
        limit = self._may[index, use.name]
        return self._choose(index, use.name, limit.only(use.levels) if use.apart else limit)

    def _open(self, index: int) -> frozenset[Unit]:
        """All that slot ``index`` may still use."""
        return frozenset(unit for use in self._order[index] for unit in use.units)

    def current(self, left: int = 0) -> Turn | None:
        """One ingredient for every slot, with ``left`` portions to cook (0: until they run out), or
        None when a slot has none left to try."""
        if not all(self._order.values()):
            return None
        slots = sorted(self._order)
        known = sum(self._stock.values())
        ahead = _largest(min(left, known) if left > 0 else known, self._covers)
        rest = {index: self._open(index) for index in slots}
        using: dict[int, Use] = {}

        def leaves_enough(portions: int) -> bool:
            """The rest of those ahead can still be cooked after ``portions`` with ``using``."""
            return enough(self._stock, [
                *((use.units, portions) for use in using.values()),
                *((rest[index], ahead - (portions if index in using else 0)) for index in slots)])

        for index in slots:
            order = sorted(self._order[index], key=lambda use: not self._left(use))
            for use in order if ahead else ():
                using[index] = use
                if leaves_enough(1):
                    break
            else:
                # The record is no help: of the ingredient's star levels, those fewest slots may use.
                first = order[0]
                parts = [use for use in order if use.name == first.name and (self._left(use) > 0) == (self._left(first) > 0)]
                using[index] = min(parts, key=lambda use: sum(use in uses for uses in self._order.values()))
        self._using = using
        most = _largest(ahead, leaves_enough)
        runs_out = min(self._left(use) // list(using.values()).count(use) for use in using.values())
        return Turn(tuple(self._choice(index, using[index]) for index in slots),
                    most if most < min(ahead, runs_out) else 0, ahead if self._sure else None)

    def _covers(self, portions: int) -> bool:
        """The units known to be left make ``portions`` from what is chosen."""
        return enough(self._stock, [(self._open(index), portions) for index in self._order])

    def cooked(self, portions: int) -> None:
        """Take ``portions`` cooked with the current ingredients off what is known to be left."""
        for use in self._using.values():
            self._leave(use, self._left(use) - portions)

    def turn(self, spent: Sequence[int], cooked: bool) -> bool:
        """Turn the slots ``spent`` to their next ingredient after a cook (``cooked``: it made
        something). False when a slot has none left, or only ones the record does not have after
        ``MAX_MISSES`` in a row were not there."""
        self._misses = 0 if cooked else self._misses + 1
        for index in self._turning(spent):
            uses = self._order[index]
            uses.remove(self._using[index])
            if self._misses >= MAX_MISSES and uses and not any(self._left(use) for use in uses):
                uses.clear()
                self.gave_up = True
        return all(self._order.values())

    def _turning(self, spent: Sequence[int]) -> list[int]:
        """The slots to turn. When an ingredient has units left but not one for each slot using it, no
        slot has to while what is known to be left makes another portion: ``current`` shares it out.
        Else one that has another ingredient turns, if any does."""
        turning: list[int] = []
        for use in dict.fromkeys(self._using[index] for index in spent):
            users = [index for index, used in self._using.items() if used == use]
            if set(users) <= set(spent):
                self._leave(use, 0)
                turning += users
                continue
            self._leave(use, len(users) - 1)
            if not self._covers(1):
                turning.append(max(users, key=lambda index: (len(self._order[index]) > 1, index)))
        return turning

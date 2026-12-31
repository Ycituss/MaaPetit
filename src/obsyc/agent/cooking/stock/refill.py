"""What the game puts into a slot again after a round. It fills every slot by itself and goes by the ingredient alone, whichever stack
was chosen before (recorded 2026-12-28, some 80 rounds, stack by stack): from the lowest star level there is, there from the fullest
stack, and on to the next one when that holds less than a round. Another ingredient goes in only when there is none of this one left,
and the cooking screen does not show it.

So a slot can be left to the game for as long as it takes what was chosen for the slot. Whoever has to know that asks here. When the
game goes about it in another way some day, it is to be said here and nowhere else.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Sequence

from obsyc.agent.cooking.stock.units import Stack, StackKey


def order(stack: Stack) -> tuple[int, int, int]:
    """To sort by: the stacks as the game takes from them, one after the other."""
    return stack.key.stars, stack.key.rank, -(stack.count or 0)


def lowest(stacks: Iterable[Stack]) -> int | None:
    """The star level that it takes from. A stack whose count did not read is there like any other, and so is one that shows 0: a slot
    holds all of it."""
    return min((stack.key.stars for stack in stacks), default=None)


def instead_of(chosen: StackKey, stacks: Iterable[Stack]) -> int | None:
    """The star level that it takes from although units like the ``chosen`` ones went in, of all the ``stacks`` there are of the
    ingredient. None when it takes those again."""
    level = lowest(stacks)
    return level if level is not None and level < chosen.stars else None


def lasts(stacks: Iterable[Stack], chosen: StackKey) -> int:
    """How many units like the ``chosen`` ones it has before it turns to others."""
    return sum(stack.count or 0 for stack in stacks if stack.key == chosen)


def alone(index: int, name: str, slots: Sequence[Collection[str]]) -> bool:
    """Only slot ``index`` is ever filled with ``name``, of all the ``slots`` of the dish by what goes into each. Otherwise nobody can
    tell how much the others take off its stacks."""
    return bool(slots) and not any(name in goes_in for at, goes_in in enumerate(slots) if at != index)

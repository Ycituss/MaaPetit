"""What may be used of an ingredient, as whoever orders a dish hands it down, and what that comes to for the stacks that are there.

Whoever makes the dish is handed the ``Allowances``, and the slots, the stove, free cooking and the ledger ask the ``Allowance`` of an
ingredient: may this stack go in, how many units, counted by which kind, and why no more, in words for the player. They never see a
reason: the type check refuses to look into one. The reasons are in one place (``cooking.plans.l4.limits``), so a new one is no matter
of theirs.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

from obsyc.agent.cooking.stock.units import Stack, StackKey

StockProblem = Literal["out_of_range", "unreadable", "reserve_unreadable"]
PoolKey = int | None  # units that are counted together: those of one star level, or None for every level together
Room = dict[PoolKey, int]  # units by pool


@dataclass(frozen=True)
class Pool:
    """Units of one ingredient that are counted together, and have to leave some of them: those of one star level
    (``stars``), or of every level (None)."""

    stars: PoolKey
    in_range: int  # units in the stacks of the pool that may go in
    total: int | None  # units of every stack of the pool, those that may not go in too; counted only when some have to stay
    keep: int  # units to leave
    usable: int  # units that may be used, with regard to the other pools as well (``Stock.usable``)

    @property
    def spare(self) -> int:
        """Units beyond what this pool itself has to leave."""
        return self.in_range if self.total is None else max(0, min(self.in_range, self.total - self.keep))


@dataclass(frozen=True)
class Stock:
    """What may be used of the stacks of one ingredient, or why that cannot be told (``problem``)."""

    allowed: tuple[Stack, ...]  # the stacks that may go in, in the order to use them up
    in_range: int  # units in those stacks
    total: int | None  # units of every stack, counted only when some of them all together have to stay
    usable: int  # units that may be used
    problem: StockProblem | None = None
    pools: tuple[Pool, ...] = ()  # in the order to use them up
    why: str = ""  # the problem in words, for the player

    def room(self) -> Room:
        """Units each pool may still give."""
        return {pool.stars: pool.usable for pool in self.pools}

    def levels(self) -> dict[int, int]:
        """The units that may be used, by the star level that their stacks show; {} when that cannot be told. When some of
        all levels together have to stay and no level is counted by itself, nobody knows the levels: they are all under 0. The
        client's ``pickLevels`` has to say the same (``tests/fixtures/stock_cases.json``)."""
        if self.problem:
            return {}
        levels: dict[int, int] = {}
        for pool in self.pools:
            if pool.stars is not None or pool.keep:
                levels[pool.stars or 0] = pool.usable
        if not levels:
            for stack in self.allowed:
                levels[stack.key.stars] = levels.get(stack.key.stars, 0) + (stack.count or 0)
        return levels


class Allowance(Protocol):
    """What may be used of one ingredient. Two that allow the same are equal: slots with equal ones share their units."""

    def __hash__(self) -> int: ...

    @property
    def open(self) -> bool:
        """Nothing was asked of the ingredient, so the game may put it into a slot by itself, too."""
        ...

    @property
    def keeps(self) -> bool:
        """Some of it has to stay: only what was counted on the screen may be used."""
        ...

    @property
    def scope(self) -> str:
        """The range that a stack has to be in, for "within …": 品质范围, or 品质和星级范围."""
        ...

    def takes(self, stack: StackKey) -> bool:
        """Units of this stack may go in, as far as there are any to spare."""
        ...

    def pool(self, stack: StackKey) -> PoolKey:
        """What the units of this stack are counted together with."""
        ...

    def of(self, stacks: Sequence[Stack]) -> Stock:
        """What may be used when these are all the stacks there are. Those that may not go in belong to it as well: what has to
        stay may be among them."""
        ...

    def held(self, stock: Stock) -> str:
        """What has to stay, against what there is, when that is why no more than ``stock`` may be used; "" when there is just no
        more in range."""
        ...

    def levels(self) -> tuple[int, ...]:
        """The star levels that may go in, 0 for a stack showing none."""
        ...

    def only(self, levels: tuple[int, ...]) -> Allowance:
        """The same for some of its star ``levels`` alone, when slots use one ingredient level by level."""
        ...


class Allowances(Protocol):
    """What may be used of each ingredient, for the dish at hand. The ``str`` of one ingredient's (``of``) is what was asked of it, for the
    log."""

    @property
    def max_rank(self) -> int:
        """The best quality that may go in (0 white to 3 gold)."""
        ...

    @property
    def kept(self) -> Collection[str]:
        """The ingredients that something was asked of: the game must not put one into a slot by itself."""
        ...

    def of(self, name: str, stars: int | None = None) -> Allowance:
        """What may be used of one ingredient; ``stars``: the most stars that the slot at hand may use of it."""
        ...

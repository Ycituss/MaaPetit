"""How the slots of a dish share what may be used of an ingredient, what the rounds took of it, and how many portions it makes, as plain
arithmetic: the inputs are units and what an allowance says of them, and nothing here keeps state.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping
from dataclasses import replace
from typing import Any

from obsyc.agent.cooking.stock.allowance import Pool, PoolKey, Room, Stock


def consumed(placed: Mapping[PoolKey, int], done: int) -> Room:
    """What ``done`` portions took, by pool, from one slot that was filled with ``placed`` units
    by pool. A slot filled from one pool gives every unit from it, over as many rounds as the
    game refills it from the same stack. A slot filled from several pools is filled again every
    round, and which of its units went is not known: each pool is taken to have given as many
    as it could (at most ``done``), so the sum may be more than ``done``, never less."""
    if done <= 0 or not placed:
        return {}
    if len(placed) == 1:
        return {pool: done for pool in placed}
    return {pool: min(units, done) for pool, units in placed.items()}


def carry_over(stock: Stock, known: Mapping[PoolKey, int], limit: int | None = None) -> Stock:
    """A fresh read raised, pool by pool, to what the bookkeeping knows is still usable
    (``known``: the first read of the cook less what the rounds since took, see ``consumed``).
    Both are never more than what is there: the read leaves out the units the slots hold when
    the list shows only what no slot holds, and the bookkeeping counts what the rounds took
    generously. So the larger one is safe, and units in the slots are not taken off twice.

    The raise is what the read may have left out, so it is never more than ``limit`` in all:
    the units the slots hold of the ingredient (None: not bounded). Fewest stars are raised
    first. A raised pool counts the units in its stock too, so ``usable`` stays within
    ``in_range`` and ``total`` and a stop reason reads true (review of #955)."""
    left = limit
    pools: list[Pool] = []
    added = 0
    for pool in stock.pools:
        lift = max(0, known.get(pool.stars, 0) - pool.usable)
        if left is not None:
            lift = min(lift, left)
            left -= lift
        if lift:
            pool = replace(pool, usable=pool.usable + lift, in_range=pool.in_range + lift,
                           total=None if pool.total is None else pool.total + lift)
            added += lift
        pools.append(pool)
    return replace(stock, pools=tuple(pools), usable=sum(pool.usable for pool in pools),
                   in_range=stock.in_range + added, total=None if stock.total is None else stock.total + added)


def slot_share(usable: int, uses: int) -> int:
    """Units one slot may take when ``uses`` slots of the dish share ``usable`` units: each
    portion takes one from each of them."""
    return usable // max(1, uses)


def portions_from_stock(stocks: Iterable[tuple[int | None, int]]) -> int:
    """Portions the chosen ingredients allow, from (usable units, slots it is chosen for) of
    each chosen slot; an unread stock allows none."""
    return min(((usable or 0) // max(1, uses) for usable, uses in stocks), default=0)


def slots_out(slots: Iterable[tuple[int, Hashable]], left: Mapping[Any, int]) -> tuple[int, ...]:
    """The slots that need another ingredient, from (slot, what is chosen for it: an ingredient and
    its star levels) and the units ``left`` of those to look at. None left: every slot chosen for
    it. Some left, but not a unit for each of them: only the last one, so that the others go on
    with what is left."""
    using: dict[Hashable, list[int]] = {name: [] for name in left}
    for index, name in slots:
        if name in using:
            using[name].append(index)
    out = [index for name, indexes in using.items() if left[name] < len(indexes)
           for index in (sorted(indexes) if left[name] <= 0 else [max(indexes)])]
    return tuple(sorted(out))

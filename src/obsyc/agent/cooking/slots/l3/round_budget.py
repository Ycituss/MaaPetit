"""What the chosen ingredients may still give. A round shares its units among the slots of the dish
(``RoundBudget``); a cook keeps what its rounds took (``Ledgers``), since a list may leave out the units
the slots hold.

No screen here: the stacks come from a survey of the list, what may be used of them is for the choice's
``Allowance`` to say, and the arithmetic is ``stock``'s. The answer for one slot is a ``Share``, or
``Refused`` with the reason.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace

from obsyc.agent.cooking.stock import refill
from obsyc.agent.cooking.stock.allowance import PoolKey, Room, Stock
from obsyc.agent.cooking.stock.shares import carry_over, consumed, slot_share
from obsyc.agent.cooking.stock.units import Stack, StackKey
from obsyc.agent.cooking.slots.l3.chosen_slot import StockPart, Refill, ChosenSlot


class Refused(Exception):
    """A chosen ingredient does not go into its slot. The message says why, for the player."""


@dataclass(frozen=True)
class SlotNeed:
    """What a round asks of a slot: to hold ``units`` of its ingredient, which is chosen for ``uses``
    slots of the dish (``SlotChoice.part``). ``portions`` are those its stock must be enough for, else the
    slot is refused: the game would quietly mix in another ingredient and still show this one. None:
    as far as the stock goes."""

    units: int
    uses: int = 1
    portions: int | None = None


@dataclass(frozen=True)
class Share:
    """What a slot may take: ``units``, from the stacks of ``stock`` in their order, no pool giving
    more than the round has ``room`` for (brought down by what goes in)."""

    units: int
    stock: Stock
    room: Room

    @property
    def stacks(self) -> tuple[Stack, ...]:
        return self.stock.allowed


@dataclass(frozen=True)
class Given:
    """The ``units`` one stack gave to a slot, of the ``most`` it could."""

    stack: Stack
    units: int
    most: int


@dataclass(frozen=True)
class Filled:
    """How a slot was filled: the units it holds and the stacks that gave them. ``separate`` is the count
    of the last one when it was seen beside a stack in use: the game refills the slot from it alone."""

    units: int
    given: tuple[Given, ...]
    separate: int | None = None


@dataclass
class PartBudget:
    """What one part may give in a round: ``total`` as read first, and what each pool has left."""

    total: int
    room: Room


class RoundBudget:
    """What the chosen ingredients may give in one round, by part (``SlotChoice.part``). The first of
    a part's slots reads it, and the others go by that count less what the slots before took: a
    list that shows what is left drops once the first slot is filled, and one that does not would
    let each slot take the same units of a level."""

    def __init__(self) -> None:
        self._parts: dict[StockPart, PartBudget] = {}

    def __contains__(self, part: StockPart) -> bool:
        return part in self._parts

    def open(self, part: StockPart, stock: Stock) -> PartBudget:
        """The part's budget, set from ``stock`` by its first slot. A later slot does not go by its own
        read: one that leaves out what the slots hold would take off its own units again."""
        budget = self._parts.setdefault(part, PartBudget(stock.usable, {}))
        for pool, usable in stock.room().items():
            budget.room.setdefault(pool, usable)
        return budget

    def keep(self, part: StockPart, usable: Room, pool: PoolKey, free: int) -> None:
        """Some slots of the part stay as they are, filled from ``pool``: the others share the ``free``
        units it has beyond them. The total stays the full stock, for the dish limit."""
        self._parts[part] = PartBudget(sum(usable.values()), {level: free if level == pool else 0 for level in usable})


@dataclass(frozen=True)
class _Fill:
    """How a slot was filled last: the units placed, by pool."""

    plan: ChosenSlot
    placed: Room


@dataclass
class _Ledger:
    """What one chosen ingredient may still give within one ``cook``, by pool, kept across its rounds,
    and how each slot chosen for it was filled last."""

    usable: Room = field(default_factory=dict)
    fills: list[_Fill] = field(default_factory=list)

    def knows(self, plan: ChosenSlot) -> bool:
        return any(fill.plan is plan for fill in self.fills)

    def charge(self, plan: ChosenSlot, portions: int) -> None:
        """A round took ``portions`` units out of the plan's slot."""
        placed = next((fill.placed for fill in self.fills if fill.plan is plan), {})
        for pool, units in consumed(placed, portions).items():
            if pool in self.usable:
                self.usable[pool] -= units

    def reread(self, plan: ChosenSlot, stock: Stock, holding: int) -> Stock:
        """The round's first read of the ingredient, raised to what this ledger knows is still usable
        (``budget.carry_over``), by no more than the ``holding`` units the slots hold of it. The ledger
        starts with the cook's first read and takes off, for every slot chosen for the ingredient,
        what each round took from it (``charge``)."""
        if not plan.counted:
            stock = carry_over(stock, self.usable, holding)
        for fill in self.fills:
            fill.plan.source = None  # the new scan supersedes the previous stack counts
        self.usable = stock.room()  # a pool the list no longer shows is not counted on
        return stock

    def note(self, plan: ChosenSlot, given: Sequence[Given], source: Refill | None) -> None:
        """Note how ``plan``'s slot was filled, for the rounds to come. ``source`` is the stack that
        refills it, when that one was seen to be separate."""
        placed: Room = {}
        for gave in given:
            pool = plan.choice.allowed.pool(gave.stack.key)
            placed[pool] = placed.get(pool, 0) + gave.units
        others = [fill for fill in self.fills if fill.plan is not plan]
        if len(given) == 1 and source is None and not plan.alone:
            # No evidence of a separate stack: share the limit, or recheck if ambiguous.
            sources = {fill.plan.source for fill in others
                       if fill.plan.stack == plan.stack and fill.plan.source is not None}
            if not sources:
                source = Refill(plan.left)
            elif len(sources) == 1:
                source = next(iter(sources))
        plan.source = source
        self.fills = [*others, _Fill(plan, placed)]


class Ledgers:
    """The bookkeeping of the cook under way, a ledger for each part (``SlotChoice.part``).

    From the second round on the slots hold the chosen ingredient again (the game refills them from
    the same stacks), and the list may count those units or not: some stacks show every unit, some
    only what no slot holds. Which one cannot be told from one picture, so the read is never raised
    by the units in the slots; instead the first read of the cook, less what the rounds took, is kept
    and the larger of the two is used: both are at most what is there, so nothing is used twice and
    nothing is taken off twice."""

    def __init__(self) -> None:
        self._parts: dict[StockPart, _Ledger] = {}

    def allow(self, plan: ChosenSlot, need: SlotNeed, budget: RoundBudget, holding: int) -> Share:
        """What the plan's slot may take of what its survey shows. ``holding`` is how many units of the
        ingredient the dish's slots hold: all a read of the list can leave out."""
        stock = _read(plan)
        part = plan.choice.part
        if part not in budget:
            ledger = self._parts.get(part)
            if ledger is None or not ledger.knows(plan):  # a plan it has not seen means a new cook
                ledger = self._parts[part] = _Ledger()
            stock = ledger.reread(plan, stock, holding)
        given = budget.open(part, stock)
        plan.stock = given.total
        if plan.alone:  # as the game does: one stack for the whole round where there is one
            stock = replace(stock, allowed=tuple(sorted(stock.allowed, key=refill.order)))
        return Share(min(need.units, _share(plan, need, stock)), stock, given.room)

    def record(self, plan: ChosenSlot, filled: Filled, stock: Stock) -> None:
        """Note which stacks filled the plan's slot, and how long the game's own refill will be the same (``ChosenSlot``)."""
        levels = {given.stack.key for given in filled.given}
        plan.stack = level = levels.pop() if len(levels) == 1 else None
        source, plan.left = None, 0
        if level is not None and plan.refilled_with is None:
            most = stock.room().get(plan.choice.allowed.pool(level), 0)
            if plan.alone:
                plan.left = min(refill.lasts(stock.allowed, level), most)
            elif len(filled.given) == 1:  # several piles do not tell which of them it will be
                given = filled.given[0]
                if filled.separate is not None:
                    source = Refill(filled.separate)
                    plan.left = min(filled.separate, most)
                else:
                    plan.left = min(given.most, given.stack.count or 0)
        self._parts[plan.choice.part].note(plan, filled.given, source)

    def charge(self, plans: Sequence[ChosenSlot], portions: int) -> None:
        """A completed round took ``portions`` units out of each of these slots: off what the slot and
        the ingredient may still give, and off the physical stack that refills it, which several slots
        may draw from."""
        for plan in plans:
            plan.left -= portions
            plan.drawn_from = plan.source.left if plan.source is not None else None
            if plan.source is not None:
                plan.source.left = max(0, plan.source.left - portions)
            ledger = self._parts.get(plan.choice.part)
            if ledger is not None:
                ledger.charge(plan, portions)

    def adopt(self, full: Sequence[ChosenSlot], stack: Stack, stock: Stock, need: SlotNeed, budget: RoundBudget) -> bool:
        """Take slots found full of units of ``stack`` as filled from it, of the ``need.uses`` slots
        chosen for the ingredient. False, and nothing noted, when it cannot give each its units."""
        part, owned = full[0].choice.part, stack.count or 0
        pool = full[0].choice.allowed.pool(stack.key)
        room = stock.room()
        available = min(room.get(pool, 0), owned)
        if available < need.units * need.uses:
            return False
        ledger = self._parts[part] = _Ledger(room)
        source = Refill(owned)
        for plan in full:
            plan.stock, plan.stack = stock.usable, stack.key
            plan.left = min(room.get(pool, 0), refill.lasts(stock.allowed, stack.key)) if plan.alone else available
            ledger.note(plan, [Given(stack, need.units, available)], None if plan.alone else source)
        if len(full) < need.uses:
            budget.keep(part, room, pool, available - need.units * len(full))
        return True

    def can_refill(self, plans: Sequence[ChosenSlot], want: int) -> bool:
        """All these slots were filled from one stack level, which still has ``want`` units for each."""
        first = plans[0]
        ledger = self._parts.get(first.choice.part)
        if ledger is None or len(ledger.fills) != len(plans) or first.stack is None:
            return False
        if any(plan.stack != first.stack or plan.left < want or plan.survey is None or not ledger.knows(plan)
               for plan in plans):
            return False
        sources = Counter(plan.source for plan in plans)
        if any(source is None or source.left < want * slots for source, slots in sources.items()):
            return False
        return ledger.usable.get(first.choice.allowed.pool(first.stack), 0) >= want * len(plans)

    def share_rest(self, plans: Sequence[ChosenSlot], kept: Mapping[int, int], want: int, budget: RoundBudget) -> bool:
        """Some of the slots stay as they are (``kept``: their units by slot): reserve their shares
        before the others use the same survey. False when one holds more than its share and must give
        the excess back."""
        first = plans[0]
        assert first.stack is not None
        sources = {plan.source for plan in plans}
        needed = sum(kept.values()) + want * (len(plans) - len(kept))
        if len(sources) == 1 and first.source is not None and first.source.left < needed:
            return False
        usable = self._parts[first.choice.part].usable
        pool = first.choice.allowed.pool(first.stack)
        budget.keep(first.choice.part, usable, pool, usable.get(pool, 0) - want * len(kept))
        return True


def _read(plan: ChosenSlot) -> Stock:
    """What the plan's survey allows. Refused when that cannot be told, or when no stack may go in."""
    assert plan.survey is not None
    stock = plan.choice.allowed.of(plan.survey.stacks)
    if stock.problem == "out_of_range":
        plan.run_out()
    elif stock.problem != "unreadable":
        plan.stock = stock.usable
    if stock.problem is not None:
        raise Refused(stock.why)
    return stock


def _share(plan: ChosenSlot, need: SlotNeed, stock: Stock) -> int:
    """The slot's share of the units the round may use. Refused when they are not enough for the
    portions still to cook, or for one."""
    name, usable = plan.choice.name, plan.stock or 0
    held, scope = plan.choice.allowed.held(stock), plan.choice.allowed.scope
    if need.portions is not None and usable < need.portions * need.uses:
        units = need.portions * need.uses
        portions = f"{need.portions} 份" + (f"（需 {units} 个）" if units != need.portions else "")
        if held:
            raise Refused(f"「{name}」{held}，只能用 {usable} 个，"
                          f"不够还要做的 {portions}；指定食材时不做超出可用数量的份数")
        raise Refused(f"「{name}」在{scope}内只有 {usable} 个，不够还要做的 {portions}；"
                      "指定食材时不做超出库存的份数")
    share = slot_share(usable, need.uses)
    if share > 0:
        return share
    plan.out = True
    if held and usable <= 0:
        raise Refused(f"「{name}」{held}，没有可以用的了")
    amount = f"只能用 {usable} 个" if held else f"在{scope}内只有 {usable} 个"
    slots = f"，{need.uses} 格都用它" if need.uses > 1 else ""
    raise Refused(f"「{name}」{amount}{slots}，不够做 1 份")

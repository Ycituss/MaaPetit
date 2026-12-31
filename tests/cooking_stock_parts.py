"""For the cooking tests: what there is of an ingredient, what a list showed of it and what may be used of it, in few words. A stack is
written as (stars, quality rank, units)."""

from dataclasses import replace

from obsyc.agent.cooking.free.l3.free_units import FreeDish
from obsyc.agent.cooking.plans.l4.limits import Limit, Reserve
from obsyc.agent.cooking.slots.l3.chosen_slot import SlotChoice
from obsyc.agent.cooking.stock.ledger import Badge, Ledger, Survey
from obsyc.agent.cooking.stock.units import Stack, StackKey


def stacks(name: str, *found: tuple[int, int, int | None]) -> tuple[Stack, ...]:
    return tuple(Stack(StackKey(rank, stars, name), count) for stars, rank, count in found)


def survey(name: str, *found: tuple[int, int, int | None], tab: int = 3, badge: Badge | None = None) -> Survey:
    """What a slot's list showed of ``name``."""
    return Survey(tab, stacks(name, *found), badge)


def found(shown: Survey) -> list[tuple[int, int, int | None]]:
    """The stacks of a survey, as they are written here."""
    return [(stack.key.stars, stack.key.rank, stack.count) for stack in shown.stacks]


def slot_choice(index: int, name: str, candidates: tuple[str, ...], tabs: tuple[tuple[str, int], ...] = (), reserve: Reserve = Reserve(),
                others: tuple[str, ...] = (), *, require_stars: bool = False) -> SlotChoice:
    """A chosen slot; every stack is in range, less what ``reserve`` leaves."""
    return SlotChoice(index, name, candidates, Limit(name, reserve), tabs, others, require_stars=require_stars)


def held_to[Choice: (SlotChoice, FreeDish)](what: Choice, max_rank: int = 3, max_stars: int = 3) -> Choice:
    """A slot's choice, or a dish of free cooking, within a run's range of quality and stars."""
    if isinstance(what, SlotChoice):
        return replace(what, allowed=replace(what.allowed, max_rank=max_rank, max_stars=max_stars))  # type: ignore[type-var]
    return replace(what, allowed={name: replace(limit, max_rank=max_rank, max_stars=max_stars)  # type: ignore[type-var]
                                  for name, limit in what.allowed.items()})


def free_dish(name: str, appliance: str, slots, tabs=(), rivals=(), reserves: tuple[tuple[str, Reserve], ...] = ()) -> FreeDish:
    """A dish of free cooking; every stack is in range, less what ``reserves`` leave of it."""
    return FreeDish(name, appliance, slots, {one: Limit(one, dict(reserves).get(one, Reserve())) for slot in slots for one in slot.candidates}, tabs, rivals)


def on_record(units: dict[StackKey, int] | None = None) -> Ledger:
    """A ledger whose record is sure of these units, whatever a tray asks for; without them it knows nothing."""
    ledger = Ledger()
    ledger.for_tray = lambda allowed, takes: units  # type: ignore[method-assign]
    return ledger

"""What a plan puts into an ingredient slot, and what is known of it while the dish cooks: plain data,
without a screen. The task chooses (``SlotChoice``), ``slots`` fills the slots and ``stove`` cooks by it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from obsyc.agent.cooking.slots.l2.picker import SlotIcon
from obsyc.agent.layers.l3.coverage import Covered, Whole

from obsyc.agent.cooking.stock import refill
from obsyc.agent.cooking.stock.allowance import Allowance
from obsyc.agent.cooking.stock.ledger import Survey
from obsyc.agent.cooking.stock.units import StackKey

StockPart = tuple[str, Allowance]  # a chosen ingredient and what its slots may use of it (``SlotChoice.part``)


@dataclass(frozen=True)
class SlotChoice:
    """Put ``name`` into slot ``index`` (top to bottom); ``candidates`` are what the slot accepts.
    ``tabs`` gives the list tab (``INVENTORY_TABS`` index) each candidate sits under. ``allowed``
    says what the slot may use of the ingredient: nobody can fill a slot without saying so.
    ``others`` are more ingredients the plan lets the slot use: the macros here only ever put
    ``name`` in, and the task turns to the next one between cooks (``cooking.stove.l4.rotation``).

    Slots of a dish that hold one ingredient to different star levels are told apart by ``part``:
    each part has units, a share and an end of its own. Parts are to have no star level in common (the
    task sees to it), so that no part takes a unit another one counts on."""

    index: int
    name: str
    candidates: tuple[str, ...]
    allowed: Allowance
    require_stars: bool = field(default=False, kw_only=True)
    tabs: tuple[tuple[str, int], ...] = ()
    others: tuple[str, ...] = ()

    @property
    def part(self) -> StockPart:
        """The ingredient and what the slot may use of it: slots with the same share one stock."""
        return self.name, self.allowed

    @property
    def names(self) -> tuple[str, ...]:
        """Every ingredient the plan lets the slot use, in the order chosen."""
        return (self.name, *self.others)

    def tab(self, name: str) -> int:
        """The list tab holding ``name``; 0 (全部) when not known."""
        return next((tab for known, tab in self.tabs if known == name), 0)


@dataclass(eq=False)
class Refill:
    """Slots drawing from the same physical stack share one refill limit."""

    left: int


@dataclass
class ChosenSlot:
    """A chosen slot while a dish is cooked: what the list showed and what fed it last. After each round the game fills it again by
    itself (``stock.refill``): a slot that is ``alone`` needs no filling while the lowest star level lasts, and one with units of a
    higher level needs it every round."""

    choice: SlotChoice
    stock: int | None = None  # units it may use (``SlotChoice.allowed``)
    stack: StackKey | None = None  # which units filled it last, when all were alike: its level
    first: int = 0  # units it might use when the cook began (``StoveMacros.cook`` with ``rotate``)
    apart: tuple[int, ...] = ()  # other slots that hold the ingredient to other star levels
    # Units it may still take after the rounds cooked from it (less where some have to stay): what its level holds when it is
    # ``alone``, else what the stack that filled it holds; 0 when the game's own refill would not be the same.
    left: int = 0
    shared: bool = False  # the ingredient is chosen for another slot too
    alone: bool = False  # no other slot of the dish can draw on the ingredient (``refill.alone``)
    survey: Survey | None = None  # the stacks to fill it from: at least these are there
    read: Covered[Survey] | None = None  # what the list showed when it was read for this slot, for the account
    counted: bool = False  # remaining quantities already include every completed round
    out: bool = False  # the list showed no unit of the ingredient this slot may use (another ingredient could)
    source: Refill | None = None  # that stack, shared with the other slots it feeds
    drawn_from: int | None = None  # its units before the last round
    pending: tuple[int, ...] = ()  # other slots still to be filled on a change of ingredients
    told: bool = False  # the log says already why it is filled every round

    @property
    def refilled_with(self) -> int | None:
        """The star level that the game fills it with again although it was filled with a higher one. None when that is the same."""
        return None if self.survey is None or self.stack is None else refill.instead_of(self.stack, self.survey.stacks)

    def saw(self, read: Covered[Survey]) -> Survey:
        """The list was read for this slot. Gives the stacks to fill it from."""
        self.read, self.survey = read, read.all if isinstance(read, Whole) else read.seen
        return self.survey

    def forget(self) -> None:
        """What the list showed does not do."""
        self.read = self.survey = None

    def run_out(self) -> None:
        """The list has no unit this slot may use."""
        self.stock, self.out = 0, True


@dataclass(frozen=True)
class SlotSeen:
    """A chosen slot on one picture: where it is and what its icon reads as."""

    index: int
    want: str
    center: tuple[int, int] | None  # None: the picture shows no slot at that place
    icon: SlotIcon | None

    @property
    def verdict(self) -> bool | None:
        """True: surely the chosen ingredient. False: surely another one, or no slot there. None:
        this picture cannot tell (the icon matches nothing well enough, or two too closely)."""
        if self.center is None or self.icon is None:
            return False
        if self.icon.sure:
            return self.icon.name == self.want
        return None

    def describe(self) -> str:
        """For the log: what the slot was taken for."""
        slot = f"第 {self.index + 1} 格指定「{self.want}」"
        if self.center is None or self.icon is None:
            return f"{slot}，画面上没有找到这一格"
        if self.icon.sure:
            return f"{slot}，认出的是「{self.icon.name}」"
        guesses = "、".join(f"「{name}」{score:.2f}" for name, score in self.icon.ranking[:2])
        return f"{slot}，认不准（最像{guesses}）"

    def record(self) -> dict[str, object]:
        """For the failure record: the slot, what was wanted and what each candidate scored."""
        found: dict[str, object] = {"slot": self.index + 1, "want": self.want, "center": self.center}
        if self.icon is not None:
            found.update(self.icon.record())
        return found


def doubts(seen: Sequence[SlotSeen]) -> str:
    """The chosen slots that are not surely right, for the log."""
    return "；".join(slot.describe() for slot in seen if slot.verdict is not True)


@dataclass(frozen=True)
class SlotShown:
    """What slot ``index`` (top to bottom) shows on the cooking screen: its ingredient as matched
    (``icon``; a name only when ``sure``) and the rank of its background (None when unknown)."""

    index: int
    icon: SlotIcon
    rank: int | None

    @property
    def name(self) -> str | None:
        return self.icon.name if self.icon.sure else None

    def record(self) -> dict[str, object]:
        """For the failure record: the slot, its background and what each candidate scored."""
        return {"slot": self.index + 1, "rank": self.rank, **self.icon.record()}

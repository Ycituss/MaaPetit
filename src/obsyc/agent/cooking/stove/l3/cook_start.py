"""What a picture of the cooking screen shows before 开始烹饪 is clicked, as far as the decision asks for it
(``CookPolicy.may_start``), and the picture that passed (``Ready``).

One picture cannot tell everything: a row of slots seen before and gone now is unknown, and a picture without any
batch control needs another one that shows none either. ``RoundView`` keeps that for the pictures of a round.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from typing import NamedTuple

from obsyc.agent.cooking.stove.l2.stove import BarState, CookingStoveVision
from obsyc.agent.cooking.vision import CookStartButton, Question
from obsyc.agent.layers.l2 import Observation

from obsyc.agent.cooking.stove.l3.cook import CookOrder
from obsyc.agent.cooking.slots.l3.chosen_slot import SlotSeen, SlotShown
from obsyc.agent.cooking.slots.l3.slots import SlotMacros

SLOT_ROW_TOLERANCE = 12  # adjacent ingredient rows are ~93 px apart at 720p


class SlotCheck(NamedTuple):
    """The slots on one picture against the quality range."""

    slots: tuple[tuple[tuple[int, int], str], ...]  # where each slot is and its background
    reason: str  # why they do not pass (blue_slot, unknown_slot, …); "" when they do

    @property
    def unsure(self) -> bool:
        """Another picture may read what this one did not. A slot above the range stays above it."""
        return self.reason in ("unknown_slot", "no_slots")


class SlotIcons:
    """Which ingredients the slots of a dish show, for all of its cook. Without the names that each slot accepts (the
    selected dish, whose recipe is not known) the first picture is matched against every ingredient picture, and later ones
    only against what was found there and what is kept back: the full match runs once, not every round."""

    def __init__(self, order: CookOrder, slots: Callable[[], SlotMacros | None]):
        self._slots = slots
        self._names = order.slot_names
        self._keep = tuple(order.keep)
        self._last: tuple[Observation, list[SlotShown]] | None = None

    @property
    def missing(self) -> bool:
        """There are no ingredient pictures to tell them by."""
        return self._slots() is None

    def read(self, observation: Observation) -> list[SlotShown] | None:
        """What each slot shows on ``observation``; None without the ingredient pictures."""
        if self._last is not None and self._last[0] is observation:
            return self._last[1]
        slots = self._slots()
        if slots is None:
            return None
        shown = slots.shown(observation, self._names)
        if self._names is None and shown:
            # A slot read as nothing keeps the full match: it may read next time.
            self._names = [(slot.name, *self._keep) if slot.name else () for slot in shown]
        self._last = observation, shown
        return shown


class Shown:
    """One picture before the click. What is not asked for is not read: no decision needs it."""

    def __init__(self, view: RoundView, observation: Observation, warning: Question | None,
                 button: CookStartButton | None, *, bare_before: bool = False):
        self.observation = observation
        self.warning = warning
        self.button = button
        self.bar: BarState | None = None  # what the batch controls showed (``Batch.state``), once ``batch`` was read
        self._view = view
        self._bare_before = bare_before  # so did the picture before this one, looked at for the controls too

    @cached_property
    def slots(self) -> SlotCheck:
        return self._view.slots(self.observation)

    @cached_property
    def daily_full(self) -> bool:
        assert self.button is not None
        return self._view.stove.dish_status(self.observation, self.button) == "daily_full"

    @cached_property
    def choices(self) -> list[SlotSeen]:
        """What the chosen slots show; none without any."""
        return [] if self._view.chosen is None else self._view.chosen(self.observation)

    @cached_property
    def icons(self) -> dict[int, str | None]:
        """The ingredient each slot shows, None for one whose icon this picture cannot tell; a slot that does not show, and
        every slot without the ingredient pictures, is missing."""
        return {slot.index: slot.name for slot in self._view.icons.read(self.observation) or ()}

    @cached_property
    def batch(self) -> int | None:
        """The portions a click makes, off the batch bar: 1 for a dish that shows no batch control on two pictures in
        a row. None while that is unsure."""
        assert self.button is not None
        batch = self._view.stove.batch(self.observation, self.button)
        self.bar = batch.state
        if batch.state == "none":
            self._view.bar_seen(True)
            if not self._bare_before:
                return None
        return batch.count


class RoundView:
    """The pictures of one round before its click. ``chosen`` says what the slots with chosen ingredients show; None without any."""

    def __init__(self, stove: CookingStoveVision, order: CookOrder, icons: SlotIcons, chosen: Callable[[Observation], list[SlotSeen]] | None = None):
        self.stove = stove
        self.icons = icons
        self.chosen = chosen
        self.rows: list[int] = []  # slot rows seen this round: one gone is unknown
        self._bare = False  # the last picture was looked at for the batch controls and showed none
        self._best_quality = order.best_quality
        # Known from a listed recipe, never inferred from a partial selection.
        self._expected = len(order.slot_names or ())

    def slots(self, observation: Observation) -> SlotCheck:
        """Reject a wrong slot count without carrying a spurious row into every retry."""
        report = self.stove.slots(observation, self._best_quality)
        slots = tuple((slot.center, slot.rarity) for slot in report.slots)
        if self._expected and len(slots) != self._expected:
            return SlotCheck(slots, report.blocked_reason or "unknown_slot")
        for (_, y), _ in slots:
            if not any(abs(y - row) <= SLOT_ROW_TOLERANCE for row in self.rows):
                self.rows.append(y)
        if report.allowed and len(slots) != len(self.rows):
            return SlotCheck(slots, "unknown_slot")
        return SlotCheck(slots, report.blocked_reason)

    def bar_seen(self, bare: bool) -> None:
        """A picture was looked at for the batch controls; ``bare``: it showed none at all."""
        self._bare = bare

    def look(self, observation: Observation) -> Shown:
        """The picture that a click is to be aimed from."""
        warning = self.stove.warning(observation)
        button = self.stove.button(observation) if warning is None else None
        bare_before, self._bare = self._bare, False
        return Shown(self, observation, warning, button, bare_before=bare_before)


@dataclass(frozen=True)
class Ready:
    """A picture 开始烹饪 may be clicked on, its button, and the batch it cooks (read off the bar
    on that picture, 1 when it has no batch control; None when the batch is not limited)."""

    observation: Observation
    button: CookStartButton
    batch: int | None
    view: RoundView  # a second click looks again with what this round knows
    bare: bool = False  # no batch control: the game cooks 1

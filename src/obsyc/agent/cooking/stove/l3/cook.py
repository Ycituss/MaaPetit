"""One cook at the stove, as data: the dish asked for, the rules it is cooked by, whom it tells, and
what came of it.

``StoveMacros.cook`` takes a ``CookOrder``, the session's ``CookRules`` and a ``CookListener``, and
returns a ``CookRun``. What they come to in a round is decided in one place (``cook_policy``), and every step of the
cook is given all of it together (``cook_policy.Cook``): so a new wish or rule is a field here and a line there, and a new thing to
tell is a field here and a line in the step that sees it. A round that does not cook is left as ``RoundAgain`` or
``CookEnded``; only ``StoveMacros.cook`` turns the second into the run's stop reason.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Literal, Self

from obsyc.agent.cooking.stove.l2.stove import CookingStoveVision
from obsyc.agent.cooking.text import CookingText
from obsyc.agent.cooking.vision import Question
from obsyc.agent.layers.l2 import Observation
from obsyc.agent.layers.l3.coverage import Covered
from obsyc.agent.task_control import TaskStopped

from obsyc.agent.cooking.slots.l3.chosen_slot import ChosenSlot, SlotChoice
from obsyc.agent.cooking.stock.ledger import Survey
from obsyc.agent.cooking.stock.units import QUALITIES, Used

STOPPED = "任务已停止"


@dataclass(frozen=True)
class CookRules:
    """What a session cooks every dish by, from the task's options. What may be used goes with each dish (``CookOrder``)."""

    auto_max: bool = True  # raise a batch nothing limits to the most allowed, else leave it as the game shows it
    stop_when_daily_full: bool = False
    screenshots: Path | None = None  # where a picture of each 奇迹盛宴 goes; None: none is kept
    mask_uid: bool = True


@dataclass(frozen=True)
class CookOrder:
    """One dish to cook, selected at the stove already.

    ``max_portions`` counts dishes: each round is set to at most 5 and the last to what is left.
    ``max_rounds`` counts clicks of 开始烹饪. 0 means no limit. ``singles_after``: after that many
    portions a round makes 1 (``cook_policy.day_cap``), for a dish cooked until 今日熟练度 is full.
    "always" cooks one at a time when the threshold is unknown. None leaves the day out of the batch limit.

    A dish without batch controls (below 掌握) cooks 1 a round, so N portions take N rounds;
    each round looks again, and once the controls appear the rounds go back to up to 5.
    ``bar_expected`` is what the account record says of the dish: True at 掌握 or above, False
    below it or unlocked just now, None when not known. The screen decides; only a dish the
    record puts at 掌握 that shows no control stops the run (``batch_bar_missing``).

    With ``rotate`` (the plan has more ingredients for a chosen slot) ``max_portions`` is the most
    to cook, not what the stock must hold: the chosen ingredients are cooked as far as they go,
    and ``CookRun.spent`` says which slots need another one.

    ``max_rank`` is the best quality that a slot may show (0 white to 3 gold), and ``keep`` are the ingredients of which the
    player keeps some back, by name. A chosen slot is told how much of one it may use (``SlotChoice.allowed``); a slot left to the
    game is not started with one of these in it. Nobody can order a dish without saying both. ``lasts``: what the slots left to
    the game show is surely enough for all of ``max_portions``, so the game never has to make it up with another ingredient behind it.

    ``held`` are the ``slots`` of the cook of the same dish just before, with nothing done in between: one chosen for the same
    ingredient again goes on with what it holds. The stove of the run sees to it (``stove.l4.stove``)."""

    max_rank: int = field(kw_only=True)
    keep: Collection[str] = field(kw_only=True)
    lasts: bool = field(default=False, kw_only=True)
    max_portions: int = 0
    max_rounds: int = 0
    singles_after: int | Literal["always"] | None = None
    choices: Sequence[SlotChoice] = ()
    held: Sequence[ChosenSlot] = ()
    rotate: bool = False
    slot_names: Sequence[Sequence[str]] | None = None  # the names each slot accepts; None: the recipe is not known
    bar_expected: bool | None = None
    wait_for_menu: bool = True  # the cooking screen may still have to come up

    @property
    def best_quality(self) -> str:
        """``max_rank`` as the look at a slot calls it."""
        return QUALITIES[self.max_rank]


@dataclass(frozen=True)
class CookListener:
    """Who hears what goes on at the stove, in a look at the dish as in its cook. ``progress`` gets the run after
    each round; ``stage`` gets the step under way for the overlay, worded by ``text``. ``uncounted`` gets the most that a
    round may have used which was started and whose end nobody saw."""

    progress: Callable[[CookRun], None] | None = None
    uncounted: Callable[[Sequence[Used]], None] | None = None
    stage: Callable[[str], None] | None = None
    text: CookingText = field(default_factory=CookingText)

    def tell(self, step: str, **values: object) -> None:
        if self.stage is not None:
            self.stage(self.text(step, **values))


@dataclass
class CookRun:
    rounds: int = 0
    stop_reason: str = ""
    hq_cancels: int = 0
    hq_confirms: int = 0
    esc_presses: int = 0
    quantity_clicks: int = 0
    escape_fallbacks: int = 0
    portions: int = 0  # dishes made, read off the batch bar (only when the batch is limited)
    note: str = ""  # why it ended, where ``stop_reason`` says too little
    # What the rounds took from the stock: of each slot, one unit a dish. Nothing without the ingredient pictures.
    used: list[Used] = field(default_factory=list)
    surveys: dict[str, Covered[Survey]] = field(default_factory=dict)  # first readings, before any round is spent
    # The chosen slots (index) whose ingredient cannot fill another portion, when that ended a cook
    # with ``rotate``: the plan may put another ingredient there.
    spent: tuple[int, ...] = ()
    slots: Sequence[ChosenSlot] = ()  # the chosen slots as the cook left them (``CookOrder.held``)

    def go_on(self, later: CookRun) -> None:
        """Take in ``later``, the next cook of the same dish, for one account of both: numbers add up, lists and
        readings go on, and of the rest the later word counts, if there is one. Why it ended is for ``later`` alone to say."""
        for one in fields(self):
            mine, new = getattr(self, one.name), getattr(later, one.name)
            if isinstance(mine, list):
                mine.extend(new)
            elif isinstance(mine, dict):
                mine.update(new)
            else:
                setattr(self, one.name, mine + new if type(mine) is int else new or mine)
        self.note = later.note


@dataclass(eq=False, kw_only=True)
class RoundLeft(Exception):
    """A round is left without a cook to count. What is left to do about it comes along and is done in this
    order: keep the failure ``record`` (its title, picture and details), log ``says``, cancel what the
    game asks (``modal``)."""

    says: str = ""
    record: tuple[str, Observation, dict[str, object]] | None = None
    modal: tuple[Observation, Question] | None = None

    def cancelling(self, observation: Observation, warning: Question | None) -> Self:
        """``warning`` is the game's question on ``observation``, if it is up."""
        self.modal = None if warning is None else (observation, warning)
        return self


class RoundAgain(RoundLeft):
    """Nothing was cooked, and the round is begun again."""


@dataclass(eq=False)
class CookEnded(RoundLeft):
    """The dish is over, for ``reason``. ``note`` is for the dish's line in the summary, ``spent`` for
    ``CookRun.spent``. Reaching a limit ends a cook this way too: whether a reason is a failure is
    for the task to say."""

    reason: str
    note: str = field(default="", kw_only=True)
    spent: tuple[int, ...] = field(default=(), kw_only=True)


@dataclass(frozen=True)
class StoveTimings:
    """The earlier loop's timings; tests shorten the waits."""

    settle: float = 0.35  # after the menu comes back
    double_check: float = 0.14  # between the two clear frames before a click
    poll: float = 0.10
    start_wait: float = 3.0  # for the cooking screen when the run starts
    post_click: float = 4.5  # for the cutscene to start after 开始烹饪
    retry_after: float = 1.8  # one more click when the screen did not react
    disabled_confirm: float = 0.80
    hq_confirm_retry: float = 0.50
    round_clear: float = 22.0  # for the round to come back to the menu
    quantity_delay: float = 0.12
    backpack_poll: float = 0.25
    backpack_watch: float = 2.0
    escape_idle: float = 4.0  # seconds off the cooking screen with nothing recognised


def check_stop(stove: CookingStoveVision) -> None:
    """A stop ends every macro with ``TaskStopped``: it produces no result and says nothing
    about what the game did (the layer above may log what was done before re-raising)."""
    if stove.task.stopped:
        raise TaskStopped(STOPPED)

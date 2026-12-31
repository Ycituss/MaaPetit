"""What came of a run: what is kept of it on the way, how it ends as a task, and the overlay it is told on. How a single dish ends is
in ``dish.l4.endings``."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from obsyc.agent.cooking.dish.l4.cooker import Made
from obsyc.agent.cooking.dish.l4.endings import outcome


def completed(reasons: Sequence[str]) -> bool:
    """The task's result from how its runs ended, for the selected dish and a plan alike: True
    unless one of them failed or ended unknown."""
    return all(outcome(reason) in ("done", "skipped") for reason in reasons)


def plan_ending(endings: Sequence[str], stop_reason: str, *, nothing_made: bool) -> tuple[bool, str]:
    """A plan's result from how its runs ended (``completed``), and the stop reason to report. With
    ``nothing_made`` a refusal counts too: it is skipped to try another recipe, but none was cooked.
    Reaching the reserve is a normal end."""
    if nothing_made and "ingredient_choice_failed" in endings:
        return False, stop_reason or "ingredient_choice_failed"
    if nothing_made and "ingredients_exhausted" in endings:
        return completed(endings), stop_reason or "ingredients_exhausted"
    return completed(endings), stop_reason


@dataclass
class PlanResult:
    """What came of a plan so far."""

    rounds: int = 0
    stop_reason: str = ""  # why the plan ended before its last dish
    dishes: list[tuple[str, Made]] = field(default_factory=list)  # by name; one explored first is there twice
    unlocked: int = 0
    unconfirmed: int = 0  # made once to explore, and nothing says that the game has learned the dish
    endings: list[str] = field(default_factory=list)  # how each run of the plan ended, for ``completed``

    @property
    def untouched(self) -> bool:
        """Nothing was made in the game yet."""
        return not (self.rounds or self.unlocked or self.unconfirmed)


# ── the overlay ─────────────────────────────────────────────────────────

class Overlay:
    """The overlay, remembering its latest text: a stopped task logs how far it was."""

    def __init__(self, show: Callable[..., None]):
        self._show = show
        self._last = ""

    def __call__(self, text: str) -> None:
        self._last = text.replace("\n", "，")
        self._show(text)

    def stopped(self) -> str:
        """The log line of a stopped task."""
        return "自动做菜已停止" + (f"（{self._last}）" if self._last else "") + "。"

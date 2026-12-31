"""A dish to make, whoever makes it: what is asked for (``DishOrder``), who can make it (``Cooker``), and what became of it (``Made``).

There is a ``Cooker`` for each place where dishes are made: the stove (``stove.l4.cooker``) and free cooking (``free.l4.cooker``). A run
hands them one dish after the other. Which of them gets a dish is picked in ``plans.l4.places``, and there alone.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from obsyc.agent.cooking.stock.allowance import Allowances
from obsyc.agent.cooking.text import CookingText


# ── what is asked for ───────────────────────────────────────────────────

@dataclass(frozen=True)
class SlotPick:
    """The ingredients chosen for slot ``index`` (top to bottom), in the order to use them: the slot has one of them at a time.
    ``caps`` are the most stars to use of one there, where an ingredient group sets that. How much of them may be used is
    settled when the dish is made (``Allowances``)."""

    index: int
    names: tuple[str, ...]
    caps: tuple[tuple[str, int], ...] = ()

    def cap(self, name: str) -> int | None:
        return dict(self.caps).get(name)


@dataclass(frozen=True)
class DishOrder:
    """So many portions of a dish, with what the player chose for its slots."""

    recipe: str
    portions: int  # 0 = until the ingredients run out
    choices: tuple[SlotPick, ...] = ()  # ingredients chosen for some slots
    unknown: tuple[int, ...] = ()  # slots whose chosen ingredient this build cannot name; as if nothing was chosen


# ── what became of it ───────────────────────────────────────────────────

@dataclass(frozen=True)
class Made:
    """What became of a dish: its line for the log, how the overlay puts it when not in the same words, and what was made of it.
    A dish that a rule left out has no round and no stop reason."""

    line: str
    display: str | None = None
    rounds: int = 0  # cooks, whatever each made
    portions: int = 0
    stop_reason: str = ""  # why it was over (``endings.ENDINGS``)

    def logged(self, dish: str) -> str:
        return f"{dish}：{self.line}"

    def shown(self, dish: str, t: CookingText) -> str:
        """The same for the overlay, in the client's language."""
        return f"{t(dish)} · {self.display or t(self.line)}" if t.words else self.logged(dish)


def left_out(why: str, t: CookingText) -> Made:
    """A dish that need not or cannot be made now, which is no failure of the run."""
    return Made(f"{why}，跳过", f"{t(why)} · {t('跳过')}")


class NotCooked(Exception):
    """A dish is not cooked at all: its chosen ingredients, what is kept back or the quality range do not allow it. The text says
    why, for the player. When a whole plan makes nothing, such a dish makes it not completed (``plans.l4.result.plan_ending``)."""


# ── who makes it ────────────────────────────────────────────────────────

class Cooker(Protocol):
    """A place where dishes are made."""

    @property
    def own_page(self) -> bool:
        """It makes them on a page of its own, not beside the recipe list. A run begins every dish with the list open, and goes back to
        it after one that was made here."""
        ...

    def make(self, order: DishOrder, limits: Allowances, say: Callable[[str], None]) -> Made:
        """Make the dish for its portions. The recipe list is open, and a dish that it has is selected there and can be made
        (``recipes.l4.listed_dishes``). ``limits`` say what may be used of each ingredient, and ``say`` shows how it is going. What was
        used comes off the account as it goes, so it is off whatever ends the dish. Raises ``NotCooked``."""
        ...

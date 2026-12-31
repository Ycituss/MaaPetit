"""What every kind of help is given (``Assist``), and in it what one kind says for the others.

There are two such things, ``Talk`` and ``Strength``, and each has more than two who ask. Whoever says it comes before those who
ask, in ``kinds/__init__.py``. Before a third one is added, somebody else should agree that no other way is left: every one of
them ties kinds of help together that otherwise know nothing of each other.
"""
from __future__ import annotations

from collections.abc import Callable
import time as wall_time
from typing import TYPE_CHECKING

from obsyc.agent.shared.dialogue import DialogueDetector

if TYPE_CHECKING:
    from obsyc.agent.action.assist.hands import Hands
    from obsyc.agent.action.assist.harvest_ledgers import ResidentHarvestCoordinator
    from obsyc.agent.action.assist.picture import Picture
    from obsyc.agent.scheduling import PeriodicSchedule


class View:
    """How the window stands as a turn begins."""

    front = True   # the game is in front
    blind = False  # behind other windows no picture can be taken


class Talk:
    """Whether the player is in a dialogue, or was a moment ago: nothing may be pressed into it, nor right after it.

    ``Dialogue`` says so while it helps. When it does not, whoever is about to press something looks himself (``hides``)."""

    def __init__(self, detector: DialogueDetector) -> None:
        self.detector = detector
        self.helped: bool = False  # ``Dialogue`` is on
        self.open: bool = False    # on this picture
        self.seen_at: float = 0.0

    def lately(self, now: float | None = None, within: float = 0.55) -> bool:
        return self.open or (wall_time.monotonic() if now is None else now) - self.seen_at < within

    def hides(self, seen: Picture) -> bool:
        """A look of its own at this picture, when nobody else looks for dialogues. It takes a millisecond, so ask last."""
        if self.helped or not self.detector.ready or self.detector.detect(seen.frame, include_waiting=True) is None:
            return False
        self.seen_at = wall_time.monotonic()
        return True


class Strength:
    """Whether a tool may be used now. Without strength it does nothing, and used during a meal it breaks the meal off.

    ``Eating`` says so while it helps. When it does not, a tool may always be used."""

    def __init__(self) -> None:
        self.blocked: bool = False  # on this picture
        self.eats_first: Callable[[Picture], bool] = lambda _seen: self.blocked  # asked just before a tool is used


class Assist:
    """What every kind of help is given. It knows none of them, nor the loop that shows them the pictures."""

    harvest: ResidentHarvestCoordinator  # the ledgers of what the player catches: more than one kind writes into them
    schedule: PeriodicSchedule           # whose turn it is. A kind only says when its own comes again (``Help.looked``)

    def __init__(self, hands: Hands) -> None:
        self.hands, self.view = hands, View()
        self.talk = Talk(DialogueDetector(vertical_scale_fn=lambda: hands.capture_vertical_scale,
                                          horizontal_scale_fn=lambda: hands.capture_horizontal_scale))
        self.strength = Strength()
        self._shared: dict[type, object] = {}

    def shared[T](self, what: type[T], make: Callable[[], T]) -> T:
        """One for all who ask for it: what kinds of help in the same file have in common."""
        there = self._shared.get(what)
        if not isinstance(there, what):
            there = self._shared[what] = make()
        return there

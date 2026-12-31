"""What a kind of help is.

The loop (``loop.py``) takes the pictures, paces, stops, and shows each picture to the kinds of help in their order. It knows
none of them by name. One more kind is one more file in ``kinds/`` with a ``Help`` in it, and its lines in ``kinds/__init__.py``.
The shortest to start from is ``kinds/jump.py``.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from enum import Enum
import time as wall_time
from typing import TYPE_CHECKING, ClassVar

if TYPE_CHECKING:
    from obsyc.agent.action.assist.facts import Assist
    from obsyc.agent.action.assist.hands import Hands
    from obsyc.agent.action.assist.picture import Picture


class Look(Enum):
    """What came of looking at a picture."""

    NOTHING = 0
    ACTED = 1      # it sent something, and looks again after its ``cooldown``. Those after it still get this picture
    # It was busy for a while, longer than for a key or a line of text. The picture is old by then, so nobody after it gets it:
    TOOK_OVER = 2  # it did something, and looks again after its ``cooldown``. Its ``leaves`` says whether more is over
    IN_VAIN = 3    # nothing came of it, and it looks again at its next turn


class Gap(Enum):
    """Why the pictures before and after do not belong together. Whoever counts something over several pictures in a row begins
    again (``Help.gap``)."""

    MINIMIZED = 0
    UNFOCUSED = 1  # said on every turn while the game is not in front
    NOT_TAKEN = 2  # somebody was due, and no picture was taken, for nobody could have acted
    FAILED = 3     # the picture could not be taken
    MISSED = 4     # it was due and did not get to see a picture: there was none, it was kept from it, or somebody was busy
    # Somebody was busy for a while, and more is over than the picture (``Help.leaves``):
    BUSY = 5       # a dialogue that went on before, and the turns of all who were to see that picture
    ANEW = 6       # everything. No turn from before counts any more, and the same words in a dialogue are a new line


class Missing(Exception):
    """This help cannot be given, and what the player is told about it."""


class Help(ABC):
    """One kind of help. It keeps its own state, and says of itself when it wants to look.

    What it needs to know of another one it asks of ``assist.talk`` (is a dialogue open?) and ``assist.strength`` (may a tool be
    used now?), never of the other help. What it sends goes through ``assist.hands``."""

    name: ClassVar[str]                     # of its turn in the schedule, and in the statistics
    switch: ClassVar[str]                   # the node that says whether the player wants it
    by_default: ClassVar[bool] = False
    counts: ClassVar[tuple[str, ...]] = ()  # the attributes that count what it did, for the statistics
    # Seconds until its next look: with the game in front; behind other windows, where pictures can still be taken; and otherwise.
    front: ClassVar[float]
    behind: ClassVar[float | None] = None   # None: it never acts there, and no picture is taken for it
    away: ClassVar[float] = 1.0
    # Which pictures are kept from it. Whoever says nothing here cannot press anything into another window, nor into a dialogue as
    # long as auto-dialogue looks for one. With that off nobody does: whoever presses something asks ``talk.hides`` before.
    hush: ClassVar[float | None] = 0.55     # those with a dialogue open, and for so long after one. None: it asks ``talk`` itself
    sees_all: ClassVar[bool] = False        # True: it also sees those on which nothing it sends would reach the game
    leaves: ClassVar[Gap | None] = None     # after ``Look.TOOK_OVER``, when more is over than the picture: ``BUSY`` or ``ANEW``

    assist: Assist
    hands: Hands
    said: str                               # in the line that tells the player what is on
    cooldown: float                         # seconds until its next look after it acted. It may be another one each time
    every: float                            # and otherwise, as things stand now

    def __init__(self, assist: Assist) -> None:
        """Raises ``Missing`` when it cannot help, for instance without its pictures."""
        self.assist, self.hands = assist, assist.hands
        self.every = self.front

    def turn(self) -> None:
        """Before each turn: says in ``every`` how soon to look again."""
        view = self.assist.view
        self.every = self.front if view.front else self.away if view.blind or self.behind is None else self.behind

    def worth_a_picture(self) -> bool:
        """It is due. False when it can tell without a picture that there is nothing to do."""
        return True

    @abstractmethod
    def look(self, seen: Picture) -> Look:
        """It is due."""

    def looked(self, acted: bool) -> None:
        """When it looks again: after its ``cooldown`` when it acted, and at its next turn otherwise. The loop says so after each
        look. Whoever acts out of his turn, because somebody else asked, says it himself."""
        schedule = self.assist.schedule
        schedule.intervals[self.name], schedule.cooldowns[self.name] = self.every, self.cooldown
        schedule.checked(self.name, wall_time.monotonic(), acted=acted)

    def glance(self, seen: Picture) -> None:
        """A picture was taken, but it is not due, or kept from it."""

    def gap(self, why: Gap) -> None:
        """What comes next does not follow on what was seen before."""

    def begin(self) -> None:
        """The first turn comes next. Whatever is opened here is closed in ``close``."""

    def close(self) -> None:
        """The assist ends, for whatever reason."""

    def counted(self) -> dict[str, float]:
        return {name: getattr(self, name) for name in self.counts}

    def tell(self, count: int, every: int, text: str) -> None:
        """A line for the log at the first time and at every so many."""
        if count == 1 or count % every == 0:
            self.hands.log(text, detail=True)

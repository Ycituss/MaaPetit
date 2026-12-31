"""One press of 开始烹饪, wherever it is: the click, what the game asks before it cooks, and every picture from then on, until whoever
clicked says that it is over. The stove and free cooking click here and nowhere else.

What is the same for both, whatever the game asks (``vision.questions``):

* It asks before it cooks: while it does, nothing is used.
* A yes gets a moment to work before the question is answered again, and there are ``CONFIRMS`` of them at most.
* Whoever says no cancels it, and leaves.

What is theirs, they say: which question gets a yes (``Answer``), and what a picture on which nothing is asked means for the cook. Two more
things they do not do alike. Nobody wrote down why, so both ways are kept:

* What is left of a question after a yes, its outline while it fades, is waited out in free cooking (``fades``). The stove takes it
  for the question itself and answers it again.
* Once free cooking knows that the cook runs (``began``), it takes nothing for a question any more. The stove always does.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass
import math
from typing import NamedTuple

from obsyc.agent.cooking.vision import CookStartButton, Question
from obsyc.agent.layers.l2 import Observation
from obsyc.agent.task_control import TaskStopped

from obsyc.agent.cooking.start.l2.start import Command, StartVision

CONFIRMS = 2  # how often one thing that the game asks gets a yes, at most


class Picture(NamedTuple):
    """A picture after the click on which the game asks nothing."""

    now: float  # when it was taken
    observation: Observation
    asked: bool  # the game asked something since the one before it: what has to last over several pictures begins anew


@dataclass(frozen=True)
class Asked:
    """What the game asks on ``observation``. Whoever clicked says yes (``confirm``), or cancels it and leaves."""

    question: Question
    observation: Observation
    times: int  # how often it got a yes before
    confirm: Callable[[], bool]  # click the yes. False: the picture was out of date, so nothing went out and it is asked again

    @property
    def stuck(self) -> bool:
        """It got as many as it ever gets, and is still there."""
        return self.times >= CONFIRMS


# Either says yes, or leaves by raising what the cook ends with.
type Answer = Callable[[Asked], None]


class Start:
    """``poll``: seconds between two looks at something that is waited out. ``pause``: what a yes gets to work.

    ``may_have_cooked``: the click went out, and nothing showed since that it did nothing. Whatever ends the cook while that holds,
    a stop as well, its ingredients may be gone without anybody having seen it."""

    def __init__(self, vision: StartVision, *, poll: float, pause: float, fades: bool = False):
        self.at = 0.0  # when it was clicked last, a yes included
        self.may_have_cooked = False
        self.began = False  # the cook runs, as whoever clicked can tell: what looks like a question from now on is none
        self._vision = vision
        self._poll = poll
        self._pause = max(0.0, pause)
        self._fades = fades
        self._command: Command | None = None  # what became of the last click
        self._watch: Observation | None = None  # the first picture after it
        self._confirmed: Counter[str] = Counter()  # how often each question got a yes
        self._answer_from = 0.0  # a yes went out: not before this again

    def click(self, observation: Observation, button: CookStartButton | Question, *, at: float | None = None) -> Command:
        """Click 开始烹饪, on the menu or as a yes: the only click that cooks. ``at``: the time it counts from, when it is not to be that
        of the click. Stale: nothing went out; look again."""
        self.may_have_cooked = True  # before it goes out: a stop can come meanwhile
        command = self._vision.start(observation, button)
        if command.stale:
            self.may_have_cooked = False
            return command
        self.at = self._vision.task.now() if at is None else at
        self._command, self._watch = command, None
        return command

    def did_nothing(self) -> bool:
        """Every picture since the click was taken without a focus change or any other input in between. If the menu is still up, the
        click had no effect then, and nothing was used."""
        nothing = (self._command is not None and not self._command.uncertain and not self._command.focus_lost
                   and self._watch is not None and self._vision.current(self._watch))
        if nothing:
            self.may_have_cooked = False
        return nothing

    def pictures(self, answer: Answer, *, until: float = math.inf) -> Iterator[Picture]:
        """The pictures since the click, for whoever clicked to see how the cook goes. What the game asks on others in between is
        answered here, as ``answer`` says. There are no more once it is ``until``."""
        vision, task, asked = self._vision, self._vision.task, False
        while True:
            if task.stopped:
                raise TaskStopped("任务已停止")
            now = task.now()
            if now >= until:
                return
            observation = vision.observe()
            if self._watch is None:
                self._watch = observation
            question = vision.warning(observation, structural=True)
            if question is None:
                yield Picture(now, observation, asked)
                asked = False
                continue
            asked = True
            if self.began or self._takes_effect(now, observation, question):
                task.wait(self._poll)
                continue
            self.may_have_cooked = False  # it asks before it cooks
            answer(Asked(question, observation, self._confirmed[question.kind], lambda: self._confirm(observation, question)))

    def _takes_effect(self, now: float, observation: Observation, question: Question) -> bool:
        """The last yes may still be working."""
        return bool(self._confirmed[question.kind]) and (
            now < self._answer_from or self._fades and self._vision.warning(observation) is None)

    def _confirm(self, observation: Observation, question: Question) -> bool:
        if self.click(observation, question).stale:
            return False
        self._confirmed[question.kind] += 1
        self._answer_from = self.at + self._pause
        return True

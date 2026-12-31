"""L3 for the pages of the cooking screen: getting to one from wherever one is (``go_to``). Whoever works on a page says that it
wants to be there, and what to tell the player when it does not open; what leads there is in ``screen.l2.cooking_page``."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from obsyc.agent.cooking.screen.l2.cooking_page import CookingPages, Page
from obsyc.agent.layers.l2 import Observation
from obsyc.agent.task_control import TaskStopped

TRIES = 3
STALE_FAILURE = "切换烹饪模式时画面一再过期（游戏窗口失焦后恢复，或有别的操作），没有按旧画面继续操作。请保持游戏在前台后重试。"


@dataclass(frozen=True)
class Opening:
    """How a page is waited for after the click that opens it. A page that is not in ``OPENINGS`` gets what stands here."""

    delay: float = 0.45  # s after the click
    rest: float = 0.0  # and s more, whether or not L1 can tell that the click went out
    looks: int = 6  # then so many looks for it, before the next try
    every: float = 0.4  # s before each of them
    patience: float | None = 0.6  # s until the next try when nothing on the screen leads there; None: there is none


# As they were where each was written first. Nobody knows why they differ, nor why nobody looks for the recipe list after
# the last click.
OPENINGS = {
    Page.RECIPES: Opening(rest=1.0, looks=0, patience=None),
    Page.EXPLORE: Opening(delay=0.6, looks=8, every=0.3, patience=None),
}


class NotOpened(Enum):
    LOST = "lost"  # it did not show, or nothing on the screen led there
    REFUSED = "refused"  # the picture was out of date before each click, so nothing was sent


def go_to(pages: CookingPages, goal: Page) -> Observation | NotOpened:
    """End on the page ``goal``, from whichever page is open. Returns the picture that shows it."""
    task, opening = pages.task, OPENINGS.get(goal, Opening())
    refused = False
    for _ in range(TRIES):
        observation = pages.observe()
        if pages.is_open(goal, observation):
            return observation
        if task.stopped:
            raise TaskStopped("任务已停止")
        command = pages.step(goal, observation, delay=opening.delay)
        refused = command is not None and command.stale
        if refused:
            continue  # nothing was sent: look again
        if command is None:
            if opening.patience is None:
                break
            task.wait(opening.patience)
            continue
        if opening.rest:
            task.wait(opening.rest)
        for _ in range(opening.looks):
            task.wait(opening.every)
            observation = pages.observe()
            if pages.is_open(goal, observation):
                return observation
    return NotOpened.REFUSED if refused else NotOpened.LOST

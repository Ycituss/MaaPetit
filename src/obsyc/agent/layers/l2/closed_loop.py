"""What every closed-loop action shares: how it finds what to click, the fresh looks it may take, and how it fails."""

from __future__ import annotations

from collections.abc import Callable

from obsyc.agent.layers.l1 import NOT_SENT, BasicOps, Command, Observation
from obsyc.agent.zh_text import normalize_zh_ocr

# Fresh pictures one action may take after L1 refused its input as stale (``Command.stale``).
STALE_LOOKS = 2


class DetectionFailed(RuntimeError):
    """A closed-loop action could not confirm its result. The message is user-facing."""


class StaleBudget:
    """The fresh looks one closed-loop action may take after L1 refuses its input as stale.

    A stale refusal sent nothing: the picture the input was aimed from no longer holds (focus
    came back, another component sent an input). The action looks again and decides again from
    the new picture, never from the old coordinates; past the limit it fails like any action
    that could not confirm its result (``DetectionFailed``)."""

    def __init__(self, ops: BasicOps, action: str, limit: int = STALE_LOOKS):
        self._ops = ops
        self._action = action
        self._left = limit

    def look_again(self) -> Observation:
        """A fresh observation to decide from, or ``DetectionFailed`` once the looks are spent."""
        if self._left <= 0:
            raise DetectionFailed(f"{self._action}时画面一再过期（游戏窗口失焦后恢复，或有别的操作），"
                                  "没有按旧画面继续操作。请保持游戏在前台后重试。")
        self._left -= 1
        return self._ops.observe()


def text_place(ops: BasicOps, observation: Observation, word: str, roi: tuple[int, int, int, int], *,
               anchor: str) -> tuple[int, int] | None:
    """The middle of the first text in ``roi`` that has ``word`` in it, to be clicked (``aim``). ``anchor``: the edge of
    the window the region keeps its distance to (``BasicOps.read``)."""
    for hit in ops.read(observation.frame, roi, min_score=0.0, anchor=anchor):
        if hit.box is not None and word in normalize_zh_ocr(hit.text.replace(" ", "")):
            x, y, w, h = hit.box
            return x + w // 2, y + h // 2
    return None


def aim(ops: BasicOps, observation: Observation, locate: Callable[[Observation], tuple[int, int] | None], *,
        delay: float, action: str) -> tuple[Command, tuple[int, int] | None]:
    """Click where ``locate`` finds the target on ``observation``, aimed from it. When L1 refuses
    the click as stale, look again and locate the target anew on the new picture, never at the
    old point (``StaleBudget``: past its looks, ``DetectionFailed``). Returns the command and the
    point clicked; not sent, and no point, when the target is not found."""
    looks = StaleBudget(ops, action)
    while True:
        point = locate(observation)
        if point is None:
            return NOT_SENT, None
        command = ops.click(*point, post_delay=delay, basis=observation)
        if not command.stale:
            return command, point
        observation = looks.look_again()

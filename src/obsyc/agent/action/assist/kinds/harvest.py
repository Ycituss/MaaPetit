"""Counts what the player catches, without doing anything in the game."""
from __future__ import annotations

import time as wall_time
from typing import TYPE_CHECKING

from obsyc.agent.action.assist.bubble_text import BubbleText, is_other_text, read_bubble
from obsyc.agent.action.assist.help import Gap, Help, Look
from obsyc.agent.action.assist.picture import Picture
from obsyc.agent.task_control import TaskStopped

if TYPE_CHECKING:
    from obsyc.agent.action.assist.facts import Assist


class HarvestStats(Help):
    """The ledgers themselves are the loop's: fishing, tongs and net write into them, whether this one is on or not."""

    name, switch, by_default = "harvest_stats", "Obsyc_Assist_HarvestStats", True
    front = cooldown = 0.25
    hush, sees_all = None, True
    said = "常驻收获统计（被动记录钓鱼 / 赶海 / 捕虫与焕彩）"

    def __init__(self, assist: Assist) -> None:
        super().__init__(assist)
        assist.harvest.watch()
        self.line: BubbleText | None = None  # the last one of a dialogue that it read itself

    def gap(self, why: Gap) -> None:
        if why is Gap.ANEW:
            self.line = None
            self.assist.harvest.reset_dialogue_sig()

    def look(self, seen: Picture) -> Look:
        if self.hands.stopped:
            return Look.NOTHING
        now, talk = wall_time.monotonic(), self.assist.talk
        gained = self.assist.harvest.observe_toast(self.hands, seen.frame, now)
        if not talk.helped and talk.detector.ready and seen.tab_visible is not True:
            try:
                self._read_the_line(seen, now)
            except TaskStopped:
                raise
            except Exception:
                pass
        return Look.ACTED if gained else Look.NOTHING

    def _read_the_line(self, seen: Picture, now: float) -> None:
        """Some catches only a dialogue names. While the player is helped with dialogues, that help hands the line on."""
        hit = self.assist.talk.detector.detect(seen.frame, include_waiting=False)
        if hit is None:
            self.line = None
            self.assist.harvest.reset_dialogue_sig()
        elif hit.kind == "teardrop":
            text = read_bubble(seen.frame, self.hands.capture_vertical_scale, self.hands.capture_horizontal_scale)
            if self.line is None or is_other_text(self.line, text):
                self.assist.harvest.observe_dialogue(self.hands, seen.frame, now, dialogue_sig=text, sig_changed=True)
                self.line = text

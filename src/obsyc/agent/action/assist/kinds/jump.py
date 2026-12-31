"""Jumps when the game shows that something is in the way."""
from __future__ import annotations

from typing import TYPE_CHECKING

from obsyc.agent.action.assist.help import Gap, Help, Look
from obsyc.agent.action.assist.picture import Picture
from obsyc.agent.jump_vision import has_jump_prompt

if TYPE_CHECKING:
    from obsyc.agent.action.assist.facts import Assist


class Jump(Help):
    """Once for each prompt, however long it stays: with the chat open every further press would write into it. After two
    pictures in a row without the prompt it may jump again. One alone can be the recognition that flickers."""

    name, switch, counts = "auto_jump", "Obsyc_Assist_AutoJump", ("jumps",)
    front, cooldown = 0.10, 0.55
    said = "自动跳跃（右侧黄色跳跃提示出现时自动按空格）"
    GONE = 2

    def __init__(self, assist: Assist) -> None:
        super().__init__(assist)
        self.key = self.hands.game_keys.get("jump")
        self.jumps = 0
        self.jumped, self.without = False, 0

    def gap(self, why: Gap) -> None:
        self.without = 0

    def look(self, seen: Picture) -> Look:
        hands = self.hands
        if not has_jump_prompt(seen.frame, vertical_scale=hands.capture_vertical_scale, horizontal_scale=hands.capture_horizontal_scale):
            self.without = self.without + 1 if self.jumped else 0
            if self.without >= self.GONE:
                self.jumped, self.without = False, 0
            return Look.NOTHING
        self.without = 0
        if self.jumped or self.assist.talk.hides(seen) or not hands.tap(self.key):
            return Look.NOTHING
        self.jumped = True
        self.jumps += 1
        self.tell(self.jumps, 20, f"自动跳跃已触发 {self.jumps} 次（检测到右侧黄色跳跃提示）。")
        return Look.ACTED

"""Runs while the player walks."""
from __future__ import annotations

import time as wall_time
from typing import TYPE_CHECKING

from obsyc.agent.action.assist.help import Gap, Help, Look
from obsyc.agent.action.assist.picture import Picture
from obsyc.agent.mouse_guard import has_unmodified_key_down
from obsyc.agent.navigation.beacon_nav import VK_LSHIFT, sprint_button_state

if TYPE_CHECKING:
    from obsyc.agent.action.assist.facts import Assist


class Sprint(Help):
    """After three pictures in a row on which the player walks. Shift also stops a player who runs, and the light of the button can
    go out for a moment while he does."""

    name, switch = "auto_sprint", "Obsyc_Assist_AutoSprint"
    front, cooldown = 0.20, 1.80
    said = "自动疾跑（前台移动时识别右下角跑步图标并按 Shift）"

    def __init__(self, assist: Assist) -> None:
        super().__init__(assist)
        keys = (self.hands.game_keys.get(name) for name in ("forward", "backward", "left", "right"))
        self.movement = tuple(key.code for key in keys if key.kind == "key")
        self.sprints = 0
        self.walking, self.walked_at = 0, 0.0  # pictures in a row on which he walks, and when the last was

    def worth_a_picture(self) -> bool:
        if self.assist.view.front and has_unmodified_key_down(self.movement):
            return True
        self.walking = 0
        return False

    def gap(self, why: Gap) -> None:
        if why in (Gap.MINIMIZED, Gap.MISSED, Gap.ANEW):
            self.walking = 0

    def look(self, seen: Picture) -> Look:
        hands, now = self.hands, wall_time.monotonic()
        walks = sprint_button_state(seen.frame, vertical_scale=hands.capture_vertical_scale, horizontal_scale=hands.capture_horizontal_scale) is False
        if not walks or now - self.walked_at > 2 * self.front:
            self.walking = 0
        if walks:
            self.walked_at = now
            self.walking += 1
        if self.walking < 3:
            return Look.NOTHING
        self.walking = 0
        if self.assist.talk.hides(seen) or not has_unmodified_key_down(self.movement) or not seen.usable:
            return Look.NOTHING
        if not hands.controller.post_click_key(VK_LSHIFT).wait().succeeded:
            return Look.NOTHING
        self.sprints += 1
        self.tell(self.sprints, 20, f"自动疾跑已触发 {self.sprints} 次。")
        return Look.ACTED

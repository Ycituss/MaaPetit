"""Eats when the strength is used up, and says whether a tool may be used now."""
from __future__ import annotations

import time as wall_time
from typing import TYPE_CHECKING

from obsyc.agent.action.assist.help import Gap, Help, Look, Missing
from obsyc.agent.action.assist.picture import Picture
from obsyc.agent.fishing_vision import is_cast_line_active
from obsyc.agent.img_types import Frame
from obsyc.agent.stamina import FoodVision, StaminaService
from obsyc.agent.ui_overlays import detect_incoming_call_popup, has_blocking_popup_cue, is_map_overlay_frame

if TYPE_CHECKING:
    from obsyc.agent.action.assist.facts import Assist


class Eating(Help):
    """When to press the key, when again and what became of it, ``stamina`` knows. This one asks it, at its own turn or because
    somebody is about to use a tool. All who use one ask, by way of ``assist.strength``, so it comes before them."""

    name, switch, counts = "auto_eat", "Obsyc_Assist_AutoEat", ("eats",)
    front, away, cooldown = 0.60, 1.20, 4.20
    hush = None
    said = "自动吃食物（力气为 0 且已配置食物时按 Z）"

    def __init__(self, assist: Assist) -> None:
        super().__init__(assist)
        vision = FoodVision(runtime=self.hands)
        if not vision.ready:
            raise Missing("缺少食物状态识别模板（resource/image/exploration/food_*.png），自动吃食物将跳过。")
        self.stamina = StaminaService(self.hands, vision)
        self.eats = 0
        self.asked = False  # on this picture
        assist.strength.eats_first = self.eats_first

    def glance(self, seen: Picture) -> None:
        self.asked = False
        self.assist.strength.blocked = self.stamina.resident.blocked(wall_time.monotonic())

    def gap(self, why: Gap) -> None:
        if why is Gap.MISSED:
            self.asked = True  # it had its turn at this picture, also for whoever asks later

    def look(self, seen: Picture) -> Look:
        self.glance(seen)
        return Look.ACTED if self._ask(seen) else Look.NOTHING

    def eats_first(self, seen: Picture) -> bool:
        """Somebody is about to use a tool. When it was not yet its turn, it looks now."""
        if not self.asked and self._ask(seen):
            self.looked(acted=True)
        return self.assist.strength.blocked

    def _ask(self, seen: Picture) -> bool:
        self.asked = True
        now = wall_time.monotonic()
        if not seen.usable:
            return False
        talk = self.assist.talk
        tick = self.stamina.tick_resident(
            seen.frame, now, is_hud_clear=lambda frame: not talk.lately(now, within=0.60) and self.in_the_world(frame, seen.tab_visible),
            close_bag=lambda: self.hands.escape(True), dialogue_visible=talk.open)
        self.eats += tick.eaten
        self.assist.strength.blocked = tick.blocked
        self.cooldown = tick.cooldown
        return tick.acted

    def in_the_world(self, frame: Frame, tab_visible: bool | None) -> bool:
        """With no tool in use, the line not in the water, and no map, call, menu or dialogue open: the key would do something else."""
        if tab_visible is False:
            return False
        fishing = self.hands.fishing_vision
        if fishing is not None and (is_cast_line_active(fishing, frame) or fishing.rod_action_ready and fishing.is_fishing_rod_active(frame)):
            return False
        if is_map_overlay_frame(frame) or detect_incoming_call_popup(frame) is not None or has_blocking_popup_cue(frame):
            return False
        detector = self.assist.talk.detector
        return not (detector.ready and detector.detect(frame, include_waiting=True) is not None)

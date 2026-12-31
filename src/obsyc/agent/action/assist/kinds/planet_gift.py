"""Send the friendship surprise box at a visited planet's gift stand."""
from __future__ import annotations

from typing import TYPE_CHECKING

from obsyc.agent.action.assist.help import Help, Look, Missing
from obsyc.agent.action.assist.picture import Picture
from obsyc.agent.action.assist.planet_gift import PANEL_DELAY, PlanetGift

if TYPE_CHECKING:
    from obsyc.agent.action.assist.facts import Assist


class GiftStand(Help):
    name, switch = "planet_gift", "Obsyc_Assist_PlanetGift"
    front, cooldown = 0.25, PANEL_DELAY
    said = "自动赠礼（友情惊喜礼盒）"

    def __init__(self, assist: Assist) -> None:
        super().__init__(assist)
        try:
            self.gift = PlanetGift(self.hands.log)
        except FileNotFoundError as error:
            raise Missing("缺少自动赠礼识别模板，已跳过自动赠礼。") from error

    def look(self, seen: Picture) -> Look:
        hands = self.hands
        if not seen.usable or hands.capture_horizontal_scale < .999:
            return Look.NOTHING
        acted = self.gift.step(
            seen.frame, hands.capture_vertical_scale,
            interact=lambda: hands.picture_current() and hands.tap(hands.game_keys.get("interact")),
            click=lambda x, y: hands.picture_current() and hands.page_click(x, y, delay=0),
        )
        return Look.TOOK_OVER if acted else Look.NOTHING

    def looked(self, acted: bool) -> None:
        super().looked(acted)
        # Anchor the next check to input completion, before logging.
        if acted:
            self.assist.schedule.next_check[self.name] = self.gift.until

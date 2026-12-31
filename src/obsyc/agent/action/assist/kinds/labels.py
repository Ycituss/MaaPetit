"""Read-only labels. The flower option includes the labels and owns the same window."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from obsyc.agent.action.assist.help import Gap, Help, Look, Missing
from obsyc.agent.navigation.controller import is_win32_controller_info

if TYPE_CHECKING:
    from obsyc.agent.action.assist.facts import Assist
    from obsyc.agent.action.assist.item_labels.resident import ResidentLabels
    from obsyc.agent.action.assist.picture import Picture


def make_labels(info: object, pairs: bool) -> ResidentLabels:
    hwnd = info.get("hwnd") if isinstance(info, dict) else None
    if sys.platform != "win32" or not isinstance(hwnd, int) or not is_win32_controller_info(info):
        raise Missing("物品名浮窗仅支持 Windows 游戏窗口。")
    from obsyc.agent.action.assist.item_labels.resident import ResidentLabels

    return ResidentLabels(hwnd, pairs)


class ItemLabels(Help):
    name, switch = "item_labels", "Obsyc_Assist_ItemLabels"
    front, cooldown = 0.20, 0.20
    hush = None  # Glenn names the item in a dialogue. No keys are sent.
    said = "物品名浮窗"
    pairs = False

    def __init__(self, assist: Assist) -> None:
        super().__init__(assist)
        self.labels: ResidentLabels | None = None
        if self.pairs or not self.hands.switched_on("Obsyc_Assist_FlowerPairs", False):
            self.labels = make_labels(self.hands.controller.info, self.pairs)

    def begin(self) -> None:
        if self.labels:
            self.hands.keep_original()
            self.labels.start()

    def turn(self) -> None:
        super().turn()
        if self.labels:
            # Loop checks window_alive first. The overlay can still notice a
            # close between that check and this turn, with the same outcome.
            self.labels.check()
            if self.assist.view.front:
                self.every = self.labels.interval

    def worth_a_picture(self) -> bool:
        return self.labels is not None and self.assist.view.front

    def look(self, seen: Picture) -> Look:
        if self.labels:
            self.labels.submit(self.hands.original)
        return Look.NOTHING

    def gap(self, why: Gap) -> None:
        if self.labels and why in (Gap.MINIMIZED, Gap.UNFOCUSED, Gap.FAILED, Gap.ANEW):
            self.labels.submit(None)

    def close(self) -> None:
        if self.labels:
            self.labels.close()


class FlowerPairs(ItemLabels):
    name, switch = "flower_pairs", "Obsyc_Assist_FlowerPairs"
    said = "花卉杂交助手"
    pairs = True

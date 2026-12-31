"""Uses the tongs and the bug net when the yellow prompt shows."""
from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from obsyc.agent.action.assist.help import Help, Look, Missing
from obsyc.agent.action.assist.picture import Picture
from obsyc.agent.tongs_vision import BugNetVision, TongsVision, ToolCatchVision

if TYPE_CHECKING:
    from obsyc.agent.action.assist.facts import Assist


class _Tool(Help):
    """The game shows the prompt only when the tool is in the player's hand and something is in reach. Both are clicks, so on one
    picture only one of them goes off."""

    front, cooldown = 0.10, 0.75
    scene: ClassVar[str]  # for the ledger
    title: ClassVar[str]

    def __init__(self, assist: Assist, vision: ToolCatchVision, missing: str) -> None:
        super().__init__(assist)
        if not vision.ready:
            raise Missing(missing)
        self.vision, self.used = vision, 0

    def look(self, seen: Picture) -> Look:
        strength = self.assist.strength
        if seen.tool_used or strength.blocked:
            return Look.NOTHING
        hit = self.vision.detect(seen.frame, candidates=seen.yellow) if seen.yellow else None
        if hit is None or strength.eats_first(seen) or not seen.usable or not self.hands.window.click_mouse(0, seconds=0.05):
            return Look.NOTHING
        seen.tool_used = True
        self.assist.harvest.activity(self.scene)
        self.used += 1
        self.tell(self.used, 15, f"{self.title}已触发 {self.used} 次（提示={hit.icon_score:.2f}）。")
        return Look.ACTED

    def counted(self) -> dict[str, float]:
        return {name: self.used for name in self.counts}


class Tongs(_Tool):
    name, switch, counts = "auto_catch", "Obsyc_Assist_AutoCatch", ("catches",)
    scene, title = "shore", "自动赶海"
    said = "自动赶海（出现黄色赶海捕捉提示时自动按左键）"

    def __init__(self, assist: Assist) -> None:
        super().__init__(assist, TongsVision(), "缺少赶海识别模板（resource/image/exploration/tongs_catch_icon.png），自动赶海将跳过。")


class BugNet(_Tool):
    name, switch, counts = "auto_bug", "Obsyc_Assist_AutoBug", ("bugs",)
    scene, title = "insect", "自动捕虫"
    said = "自动捕虫（出现黄色蝴蝶捕捉提示时自动按左键）"

    def __init__(self, assist: Assist) -> None:
        super().__init__(assist, BugNetVision(), "缺少捕虫识别模板（resource/image/exploration/bug_catch_icon.png），自动捕虫将跳过。")

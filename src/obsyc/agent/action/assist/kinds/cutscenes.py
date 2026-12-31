"""Skips the scenes that follow when the player cooks or crafts something. Which page follows which, their followers know."""
from __future__ import annotations

from abc import abstractmethod
import time as wall_time
from typing import TYPE_CHECKING, ClassVar

from obsyc.agent.action.assist.crafting_vision import CraftingSkipController, CraftingVision
from obsyc.agent.action.assist.help import Gap, Help, Look, Missing
from obsyc.agent.action.assist.picture import Picture
from obsyc.agent.cooking.after_start import SAFE_CONTINUE_CLICK, CookingSkipController
from obsyc.agent.cooking.vision import CookingVision
from obsyc.agent.shared.cutscene import CutsceneStep

if TYPE_CHECKING:
    from obsyc.agent.action.assist.facts import Assist


class _Scenes(Help):
    behind = 0.50
    hush = None                     # its follower has to know of a dialogue: that one only pauses it
    AT_THE_MENU: ClassVar[float]    # so often it looks once the page was seen that the scenes follow on
    RUNNING: ClassVar[float]        # and while they run
    title: ClassVar[str]
    steps: ClassVar[dict[str, str]]  # what the log calls them
    follower: CookingSkipController | CraftingSkipController
    clicks = 0

    def turn(self) -> None:
        super().turn()
        if self.assist.view.front:
            if self.follower.active:
                self.every = self.RUNNING
            elif self.follower.is_menu_armed(wall_time.monotonic()):
                self.every = self.AT_THE_MENU

    def gap(self, why: Gap) -> None:
        if why is Gap.MINIMIZED:
            self.follower.reset()

    def look(self, seen: Picture) -> Look:
        window = self.hands.window
        front = window.foreground()
        step = self.next_step(seen, front)
        if step.action == "none" or self.hands.stopped or not window.window_alive() or not self.do(step, front):
            return Look.NOTHING
        self.clicks += 1
        self.follower.on_acted(step, wall_time.monotonic())
        self.cooldown = step.cooldown
        self.tell(self.clicks, 10, f"{self.title}已触发 {self.clicks} 次（最近状态：{self.steps.get(step.kind, step.kind)}，"
                                   f"score={step.primary_score:.2f}/{step.secondary_score:.2f}）。")
        return Look.ACTED

    def counted(self) -> dict[str, float]:
        return {name: self.clicks for name in self.counts}

    @abstractmethod
    def next_step(self, seen: Picture, front: bool) -> CutsceneStep: ...

    @abstractmethod
    def do(self, step: CutsceneStep, front: bool) -> bool: ...


class CookingScenes(_Scenes):
    name, switch, counts = "cooking", "Obsyc_Assist_Cooking", ("cooking_clicks",)
    front, AT_THE_MENU, RUNNING, cooldown = 0.20, 0.10, 0.05, 0.40
    title = "辅助做菜"
    said = "辅助做菜（过场按 Esc 跳过，展示与获得物品页点击安全空白处并自动归位鼠标，防误按 Esc 退界面）"
    steps = {"skip": "按 Esc 跳过烹饪过场", "stage2": "点击安全空白处加速第二阶段结算展示", "reward": "点击安全空白处关闭获得物品页"}

    def __init__(self, assist: Assist) -> None:
        super().__init__(assist)
        vision = _cooking_vision(assist)
        if not vision.ready:
            raise Missing("缺少辅助做菜识别模板（resource/image/cooking/cook_*.png），辅助做菜将跳过。")
        self.follower = self.cooking = CookingSkipController(
            vision, require_menu_gate=True, cook_menu_arm_window=8.0, post_skip_window=10.0, skip_cooldown=0.18, stage2_cooldown=0.10,
            stage2_bg_cooldown=0.25, reward_cooldown=self.cooldown)

    def next_step(self, seen: Picture, front: bool) -> CutsceneStep:
        return self.cooking.step(seen.frame, wall_time.monotonic(), tab_visible=seen.tab_visible is True, foreground=front,
                                 dialogue_active=self.assist.talk.open)

    def do(self, step: CutsceneStep, front: bool) -> bool:
        """Esc only for the scene itself: once it fades out, Esc would leave the stove."""
        if step.kind == "skip":
            return self.hands.escape(front)
        return self.hands.click_and_give_back_the_cursor(SAFE_CONTINUE_CLICK, front, seconds=0.04)


class CraftingScenes(_Scenes):
    name, switch, counts = "crafting", "Obsyc_Assist_Crafting", ("crafting_clicks",)
    front, AT_THE_MENU, RUNNING, cooldown = 0.20, 0.10, 0.08, 0.40
    title = "辅助制作"
    said = "辅助制作（识别手工制作页后按 Esc 跳过制作动画并点击「继续制作」回到列表，不误伤其他过场）"
    steps = {"skip": "按 Esc 跳过制作动画", "continue": "点击「继续制作」返回图桌列表"}

    def __init__(self, assist: Assist) -> None:
        super().__init__(assist)
        hands = self.hands
        # The badge is the same for all scenes. With cooking on, its recognition serves here as well.
        vision = CraftingVision(skip_vision=_cooking_vision(assist) if hands.switched_on(CookingScenes.switch, False) else None,
                                horizontal_scale_fn=lambda: hands.capture_horizontal_scale)
        if not vision.ready:
            raise Missing("缺少辅助制作识别模板（resource/image/exploration/craft_*.png），辅助制作将跳过。")
        self.follower = self.crafting = CraftingSkipController(
            vision, require_menu_gate=True, craft_menu_arm_window=10.0, post_skip_window=8.0, skip_cooldown=0.18, continue_cooldown=self.cooldown)

    def next_step(self, seen: Picture, front: bool) -> CutsceneStep:
        return self.crafting.step(seen.frame, wall_time.monotonic(), tab_visible=seen.tab_visible is True, dialogue_active=self.assist.talk.open)

    def do(self, step: CutsceneStep, front: bool) -> bool:
        if step.action == "esc":
            return self.hands.escape(front)
        # The cursor stays: were it taken back at once, the game would take the click for a drag out of the button.
        return step.click_point is not None and self.hands.click_at(step.click_point, front, seconds=0.06)


def _cooking_vision(assist: Assist) -> CookingVision:
    hands = assist.hands
    return assist.shared(CookingVision, lambda: CookingVision(
        horizontal_scale_fn=lambda: hands.capture_horizontal_scale, vertical_scale_fn=lambda: hands.capture_vertical_scale))

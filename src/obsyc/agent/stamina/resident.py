"""Resident checks advance once per captured frame, without waiting for animation."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import cast

from obsyc.agent.game_view import horizontal_scale_of
from obsyc.agent.img_types import Frame
from obsyc.agent.protocols import FoodVisionProtocol, RuntimeProtocol

from . import engine
from .models import FoodBagBackoff, FoodBagGuard
from .vision import FoodVision

GUARD = 2.4
COOLDOWN = 4.2
RETRY = 1.0


@dataclass(frozen=True)
class ResidentTick:
    blocked: bool = False
    acted: bool = False
    eaten: int = 0
    cooldown: float = COOLDOWN


@dataclass
class ResidentState:
    pending: bool = False
    pressed: float = -100.0
    confirmed: float = -100.0
    retry_at: float = 0.0
    stalls: int = 0
    started_zero: bool = False
    consumed: bool = False
    armed: bool = False
    recovered: int = 0
    guard: FoodBagGuard = field(default_factory=FoodBagGuard)
    backoff: FoodBagBackoff = field(default_factory=FoodBagBackoff)

    def blocked(self, now: float) -> bool:
        return (self.pending and now - self.pressed < GUARD) or now - self.confirmed < GUARD

    def tick(
        self, runtime: RuntimeProtocol, vision: FoodVisionProtocol, frame: Frame, now: float,
        clear: Callable[[Frame], bool], close_bag: Callable[[], bool] | None, dialogue_visible: bool,
    ) -> ResidentTick:
        age = now - self.pressed
        hidden = not vision.is_hud_visible(frame)
        if self.pending:
            bag = self.guard
            visible = (age < (5.2 if bag.presses else GUARD) and hidden
                       and engine.is_food_bag(frame, horizontal_scale_of(runtime)))
            if bag.should_close(visible, now):
                if bag.presses == 1:
                    self.consumed = False
                    self.backoff.record(runtime)
                    self.recovered = 0
                self.armed = False
                closed = close_bag() if close_bag else runtime.press_key("menu", post_delay=0.0)
                runtime.log("自动吃食物误开背包，已发送 Esc。" if closed else "食物背包关闭按键发送失败。")
            if bag.presses and not visible:
                ready = not hidden and clear(frame)
                if ready or age >= 5.2:
                    self.pending = False
                    self.stalls += 1
                    self.retry_at = now + (RETRY if ready and self.backoff.openings == 1 else COOLDOWN)
                    if not ready:
                        runtime.log("食物背包关闭后未确认快捷栏恢复，停止本轮补按。")
            if visible or bag.presses:
                return ResidentTick(True, True, cooldown=bag.POLL_S)
        if hidden and self.pressed > 0.0 and 0.0 <= age < 6.0 and engine.resolve_resident_prompt(runtime, frame):
            self.pending = self.armed = False
            self.confirmed = now
            self.stalls = 0
            self.retry_at = now + COOLDOWN
            return ResidentTick(True, True)
        hud = clear(frame)
        status = cast(FoodVision, vision).inspect_resident(frame, hud_clear=hud, now=now)
        recovered = hud and status.hud_visible and not status.hunger_zero and not status.low_stamina_toast
        self.recovered = self.recovered + 1 if recovered else 0
        if self.recovered >= 2:
            self.backoff.reset()
        if recovered:
            self.consumed = False
        if not hud:
            return ResidentTick(self.blocked(now))
        needs = status.should_eat and (status.hunger_zero or not self.consumed)
        if age >= GUARD:
            self.armed = False
        rejected = (status.hud_visible and status.food_configured and (needs or self.armed)
                    and vision.eat_rejected(frame))
        fast = rejected and self.armed and age >= 0.15
        if fast:
            self.armed = self.pending = False
        elif self.pending and age >= 0.55:
            self.pending = False
            if hidden or not status.food_configured or (self.started_zero and not status.hunger_zero):
                self.armed = False
                self.confirmed = self.pressed
                self.stalls = 0
                self.retry_at = self.pressed + COOLDOWN
            else:
                self.stalls += 1
                self.retry_at = self.pressed + (RETRY if self.stalls < 4 else COOLDOWN if self.stalls == 4 else 8.0)
        if (needs or fast) and not self.pending and not self.backoff.paused and (fast or now >= self.retry_at):
            if runtime.press_key("food", post_delay=0.0):
                self.pressed = now
                self.guard = FoodBagGuard()
                self.pending = True
                self.started_zero = status.hunger_zero
                self.consumed |= status.low_stamina_toast
                self.armed = not rejected
                self.retry_at = now + RETRY
                runtime.log("游戏拒绝进食，已快速补按 Z。" if fast else "自动吃食物已触发，已按 Z。", detail=True)
                return ResidentTick(True, True, 1, 0.22 if self.armed else 0.6)
        elif not needs and not self.blocked(now):
            self.stalls = 0
        return ResidentTick(self.blocked(now))

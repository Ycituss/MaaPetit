"""Bounded pre-eat recovery, blocker attribution and redacted evidence."""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import cast

import cv2

from obsyc.agent import ui_overlays as overlays
from obsyc.agent.img_types import Frame
from obsyc.agent.navigation.models import GameWindowClosed
from obsyc.agent.protocols import FoodVisionProtocol, RuntimeProtocol
from obsyc.agent.task_control import FocusLost, TaskStopped

from . import engine
from .models import EatDiagnostics, EatFailure, EatMetrics, PreEatTimeout, StaminaTrigger, ToolIdlePolicy
from .vision import FoodVision

_CONTROL_FLOW_ERRORS = (TaskStopped, FocusLost, GameWindowClosed)
_DIAGNOSTIC_ERRORS = (cv2.error, ValueError, TypeError, AttributeError, RuntimeError)

_TRIGGER_LABELS: dict[str, str] = {
    StaminaTrigger.HUNGER.value: "体力归零",
    StaminaTrigger.TOAST.value: "力气不足提示",
    StaminaTrigger.PORTABLE.value: "便携低体力读数",
}


def _eat_blocker_code(checks: dict[str, bool | None]) -> EatFailure:
    # 每次超时只计一个主因。遮挡也会令工具/快捷栏消失，优先保留明确的界面线索。
    if checks["rejected"]:
        return EatFailure.REJECTED
    if any(checks[k] for k in ("map", "call", "dialogue", "popup_cue")):
        return EatFailure.OVERLAY
    if checks["rod_active"]:
        return EatFailure.TOOL
    if not checks["hud_visible"]:
        return EatFailure.HIDDEN
    return EatFailure.TOOL if checks["tool_idle"] is False else EatFailure.TIMEOUT


@dataclass
class RecoveryGuard:
    """One shared recovery budget per meal, including retries after a rejected press."""

    runtime: RuntimeProtocol
    food_vision: FoodVisionProtocol
    policy: ToolIdlePolicy
    timeouts: Counter[str] = field(default_factory=Counter)
    samples: Counter[EatFailure] = field(default_factory=Counter)
    last_blocker: EatFailure = EatFailure.TIMEOUT
    popup_cleared: bool = False
    optional: bool = False
    movement_released: bool = False

    @property
    def moving(self) -> bool:
        return self.policy.continue_moving is not None and not self.movement_released

    def stop_moving(self) -> None:
        if self.moving:
            self.movement_released = True
            self.policy.release_controls()

    def check_movement(self, img: Frame, *, allowed: bool = True, after_press: bool = False) -> None:
        check = self.policy.continue_moving
        if check is None or self.movement_released:
            return
        if not allowed or self.runtime.stopped or not check(img):
            self.stop_moving()
        elif after_press:
            # A normal meal can hide both tool and food slots. The route
            # still checks heading, and a real overlay always takes priority.
            if self.has_overlay(img):
                self.stop_moving()
        elif not self.food_vision.is_hud_visible(img) or not self.ready(img):
            self.stop_moving()

    def has_overlay(self, img: Frame) -> bool:
        return bool(
            overlays.is_map_overlay_frame(img) or overlays.detect_incoming_call_popup(img) is not None
            or overlays.has_blocking_popup_cue(img) or self.policy.dialogue and self.policy.dialogue(img)
        )

    def observe(self, code: EatFailure) -> None:
        self.samples[code] += 1

    def ready(self, img: Frame) -> bool:
        if (self.policy.is_idle and not self.policy.is_idle(img)) or (self.policy.active and self.policy.active(img)):
            self.observe(EatFailure.TOOL)
            return False
        if self.has_overlay(img):
            self.observe(EatFailure.OVERLAY)
            return False
        return True

    def inspect_blockers(self, img: Frame, rejected: bool) -> tuple[str, dict[str, bool | None]]:
        slot = self.food_vision.inspect(img)
        idle = self.policy.is_idle(img) if self.policy.is_idle else None
        active = self.policy.active(img) if self.policy.active else None
        on_map = overlays.is_map_overlay_frame(img)
        call = overlays.detect_incoming_call_popup(img) is not None
        popup = overlays.blocking_popup_cue(img)
        dialogue = self.policy.dialogue(img) if self.policy.dialogue else None
        blockers = [label for detected, label in (
            (rejected, "游戏拒绝打开界面"), (idle is False, "未确认工具空闲"),
            (active, "鱼竿激活"), (not slot.hud_visible, "快捷栏不可见"),
            (on_map, "地图"), (call, "来电"), (popup is not None, f"疑似弹窗（{popup}）"), (dialogue, "对话"),
        ) if detected]
        return "、".join(blockers) or "界面未稳定", {
            "tool_idle": idle, "rod_active": active, "map": on_map, "call": call,
            "dialogue": dialogue, "popup_cue": popup is not None, "rejected": rejected,
            "hud_visible": slot.hud_visible,
            "food_configured": slot.food_configured if slot.hud_visible else None,
            "hunger_zero": slot.hunger_zero if slot.hud_visible else None,
        }

    def _hud_probe(self, img: Frame) -> dict[str, object] | None:
        try:
            if isinstance(self.food_vision, FoodVision):
                return self.food_vision.diagnose_hud(img)
            diagnose = getattr(self.food_vision, "diagnose_hud", None)
            if not callable(diagnose):
                return None
            probe = diagnose(img)
        except _CONTROL_FLOW_ERRORS:
            raise
        except _DIAGNOSTIC_ERRORS:
            return None
        if not isinstance(probe, dict):
            return None
        return {str(k): cast(object, v) for k, v in probe.items()}

    def save_evidence(
        self, img: Frame, event: PreEatTimeout, reason: str, checks: dict[str, bool | None],
    ) -> None:
        details: dict[str, object] = {
            **checks,
            "task": self.policy.label,
            "cast_strategy": self.policy.strategy or None,
            "source": event.trigger_source,
            "attempt": event.attempt,
            "retries": event.retries,
            "sent": event.sent,
            "elapsed_s": event.elapsed_s,
        }
        probe = self._hud_probe(img)
        if probe is not None:
            details["hud_probe"] = probe
        self.runtime.diagnostic(
            "pre_eat_failed" if event.final else "pre_eat_timeout", reason, image=img,
            details=details,
        )

    def recover(self, event: PreEatTimeout, checks: dict[str, bool | None]) -> None:
        if event.retries >= 1:
            if checks["rod_active"] or checks["tool_idle"] is False:
                self.policy.release_controls()
            return
        # 首次超时即复查已知弹窗；地图、来电、对话及未知界面不盲点。
        def safe_popup(state: dict[str, bool | None]) -> bool:
            unsafe = any(state[k] for k in ("map", "call", "dialogue", "rejected"))
            return not unsafe and (state["popup_cue"] is True or state["hud_visible"] is False)

        if not safe_popup(checks):
            return
        fresh = self.runtime.capture()
        if self.runtime.stopped or engine.task_time.monotonic() >= event.deadline:
            return
        _, current = self.inspect_blockers(fresh, self.food_vision.ready and self.food_vision.eat_rejected(fresh))
        if safe_popup(current) and not self.runtime.stopped and engine.task_time.monotonic() < event.deadline:
            self.popup_cleared = overlays.recover_pre_eat_daily_card(self.runtime, fresh)
            if (not self.popup_cleared and current["popup_cue"] and not self.runtime.stopped
                    and engine.task_time.monotonic() < event.deadline):
                self.popup_cleared, _ = overlays.dismiss_blocking_popup(
                    self.runtime, self.runtime.capture(), max_steps=1, defer_monthly_card_with_skip=True,
                )

    def on_timeout(self, img: Frame, event: PreEatTimeout) -> str:
        reason, checks = self.inspect_blockers(img, event.blocked)
        trigger = _TRIGGER_LABELS.get(
            event.trigger_source,
            "力气不足提示" if event.from_toast else "体力归零",
        )
        defer = self.optional and event.attempt == 1 and not event.sent and not event.failure
        if not checks["hud_visible"]:
            slot = "快捷栏不可见，食物和零值未知"
        else:
            food = "食物已配置" if checks["food_configured"] else "食物未配置"
            zero = "识别到零值" if checks["hunger_zero"] else "未识别到零值"
            slot = f"快捷栏可见，{food}，{zero}"
        context = (f"触发来源：{trigger}，当前帧：{slot}，已发进食键 {event.sent} 次，"
                   f"前置等待 {event.elapsed_s:.1f} 秒，已重试 {event.retries}/2")
        if event.failure:
            reason = event.failure
            summary = f"进食失败：{reason}。{context}"
        else:
            self.last_blocker = _eat_blocker_code(checks)
            # 仅使用现有检查的首个阻塞项；本窗口的主因与最后一帧分开记录。
            primary = self.samples.most_common(1)[0][0] if self.samples else self.last_blocker
            self.timeouts["timeout_" + primary.value.removeprefix("eat_")] += 1
            self.samples.clear()
            if defer:
                action = "跳过本次提前进食"
            else:
                action = "安全停止" if event.final else f"准备重试 {event.retries + 1}/2"
            summary = f"进食前置检测超时：{reason}。{context}，{action}。"
        self.runtime.log(summary)
        if not defer and (not event.retries or event.final) and not self.runtime.stopped:
            self.save_evidence(img, event, summary, checks)
        if not event.final and not self.runtime.stopped and engine.task_time.monotonic() < event.deadline:
            self.recover(event, checks)
        return reason


def recover_stamina(
    runtime: RuntimeProtocol,
    food_vision: FoodVisionProtocol,
    frame: Frame,
    policy: ToolIdlePolicy,
    eat_metrics: EatMetrics,
    toast_check: Callable[[Frame], bool] | None,
    *,
    optional: bool = False,
) -> tuple[bool, int, Frame, str]:
    guard = RecoveryGuard(runtime, food_vision, policy, optional=optional)
    diagnostics = EatDiagnostics()
    ok, eaten, latest = engine.perform_safe_eat(
        runtime, food_vision, frame,
        max_attempts=overlays.MAX_EAT_ATTEMPTS,
        stamina_toast_active_fn=toast_check,
        eat_rejected_fn=food_vision.eat_rejected if food_vision.ready else None,
        idle_hud_ready_fn=policy.is_idle,
        pre_eat_ready_fn=guard.ready,
        pre_eat_timeout_s=5.2,
        pre_eat_settle_s=0.15 if optional else 0.35,
        diagnostics=diagnostics,
        recovery=guard,
    )
    if not runtime.stopped:
        counts = eat_metrics.counts
        if guard.timeouts:
            counts["precheck_timeouts"] += guard.timeouts.total()
            counts.update(guard.timeouts)
        if diagnostics.press_attempts:
            counts["press_attempts"] += diagnostics.press_attempts
            if diagnostics.press_attempts > 1:
                counts["press_retry_count"] += diagnostics.press_attempts - 1
                counts["press_retry_successes" if ok else "press_retry_failures"] += 1
        if diagnostics.pre_retries:
            counts["precheck_retry_count"] += diagnostics.pre_retries
            counts["precheck_retry_successes" if ok else "precheck_retry_failures"] += 1
            if ok:
                counts["precheck_first_retry_ok" if diagnostics.pre_retries == 1 else "precheck_second_retry_ok"] += 1
        if guard.popup_cleared and ok:
            counts["popup_recoveries"] += 1
        for key, value in (("bag_openings", diagnostics.bag_openings), ("key_failures", diagnostics.key_failures),
                           ("press_rejections", diagnostics.rejections)):
            if value:
                counts[key] += value
        if not ok:
            code = diagnostics.failure_code
            eat_metrics.timed_out = code == EatFailure.TIMEOUT
            eat_metrics.record_stop(guard.last_blocker if code == EatFailure.TIMEOUT else code)
    return ok, eaten, latest, "" if ok else diagnostics.stop_reason

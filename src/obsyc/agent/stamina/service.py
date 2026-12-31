"""One recovery contract for active tasks and resident assistance."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import cached_property

from obsyc.agent import ui_overlays
from obsyc.agent.img_types import Frame
from obsyc.agent.protocols import FoodVisionProtocol, RuntimeProtocol
from obsyc.agent.task_control import task_time
from obsyc.agent.time_budget import timed

from .models import (
    EatFailure, EatMetrics, StaminaBlocked, StaminaDepleted, StaminaOutcome,
    StaminaReady, StaminaStopped, StaminaTrigger, ToolIdlePolicy,
)
from .portable import PORTABLE_LOW_THRESHOLD, PortableGauge, read_digit
from .recovery import recover_stamina
from .vision import FoodVision
from .resident import ResidentState, ResidentTick


@dataclass(frozen=True)
class _TaggedPendingCheck:
    """Wrap a post-eat pending predicate with its originating trigger source."""

    check: Callable[[Frame], bool]
    trigger_source: str

    def __call__(self, frame: Frame) -> bool:
        return self.check(frame)


class StaminaService:
    def __init__(
        self, runtime: RuntimeProtocol, vision: FoodVisionProtocol | None = None,
        *, auto_eat: bool = True, metrics: EatMetrics | None = None,
    ) -> None:
        self.runtime = runtime
        self.vision = vision if vision is not None else FoodVision(runtime=runtime)
        self.auto_eat = auto_eat
        self.metrics: EatMetrics = metrics or getattr(self.vision, "metrics", None) or EatMetrics()

    @cached_property
    def resident(self) -> ResidentState:
        state = ResidentState()
        if backoff := getattr(self.vision, "bag_backoff", None):
            state.backoff = backoff
        return state

    @cached_property
    def portable(self) -> PortableGauge:
        return PortableGauge()

    def discard_portable_sample(self) -> None:
        """A new crossing or a blocked frame invalidates the low-reading streak."""
        self.portable.sample = None

    def precheck_counts(self) -> tuple[int, int]:
        return self.metrics.counts["precheck_timeouts"], self.metrics.counts["press_attempts"]

    def may_recheck_hidden_slot(self, checkpoint: tuple[int, int]) -> bool:
        """Only a new, pre-input hidden-slot timeout may be rechecked at rest."""
        timeouts, presses = self.precheck_counts()
        return (
            self.auto_eat and not self.runtime.stopped
            and self.metrics.timed_out and self.metrics.failure == EatFailure.HIDDEN
            and timeouts > checkpoint[0] and presses == checkpoint[1]
            and isinstance(self.vision, FoodVision) and not self.vision.bag_backoff.paused
        )

    def can_recheck_tool(self, frame: Frame) -> bool:
        """A passive tool retry never certifies that food was consumed."""
        return (
            not self.runtime.stopped
            and not self.vision.eat_rejected(frame)
            and not ui_overlays.is_map_overlay_frame(frame)
            and ui_overlays.detect_incoming_call_popup(frame) is None
            and not ui_overlays.has_blocking_popup_cue(frame)
            and not self._toast(frame)
        )

    def try_portable_food(
        self, frame: Frame, *, policy: ToolIdlePolicy, allow_eat: bool = True,
    ) -> StaminaOutcome | None:
        """Sample in transit. Only a tracked crossing can retain movement."""
        now = task_time.monotonic()
        vision = self.vision
        if (not self.auto_eat or self.runtime.stopped or not isinstance(vision, FoodVision)
                or not vision.ready or now < self.metrics.grace_until or vision.bag_backoff.paused):
            self.portable.sample = None
            return None
        status, key = vision._inspect_with_key(frame)
        if not key or not status.hud_visible or not status.food_configured:
            self.portable.sample = None
            return None
        digit = read_digit(frame, key, vision.horizontal_scale(), status.hunger_zero)
        # The digit outline can disappear against textured water. On a
        # crossing the zero template still supplies an independent low reading.
        if policy.continue_moving is not None and digit is None and status.hunger_zero:
            digit = 0
        if not self.portable.confirmed(frame, digit, now) or not allow_eat:
            return None
        self.portable.sample = None
        moving = policy.continue_moving
        released = moving is None
        if moving is None:
            policy.release_controls()
        else:
            release = policy.release_controls

            def release_once() -> None:
                nonlocal released
                if not released:
                    released = True
                    release()

            policy = replace(policy, release_controls=release_once)
        # A flickering HUD can hide the digit for a frame. Retry only the
        # observation. On a tracked crossing a skipped meal must not stop travel.
        fresh = frame
        optional = False
        for delay in (0.0 if moving is not None else 0.08, 0.09, 0.10):
            if delay:
                self.runtime.sleep(delay)
            if self.runtime.stopped:
                return StaminaStopped(fresh)
            previous, fresh = fresh, self.runtime.capture()
            if self.runtime.stopped:
                return StaminaStopped(fresh)
            if fresh is frame or fresh is previous:
                continue
            if moving is not None and not moving(fresh):
                # A lost heading invalidates the crossing, even when no food
                # was sent. Let the caller recheck the HUD before resuming.
                policy.release_controls()
                return StaminaReady(fresh, released=True)
            current, anchor = vision._inspect_with_key(fresh)
            if anchor is None or not current.hud_visible or not current.food_configured:
                continue
            fresh_digit = read_digit(fresh, anchor, vision.horizontal_scale(), current.hunger_zero)
            if fresh_digit is None and current.hunger_zero:
                fresh_digit = 0
            if fresh_digit is not None:
                if fresh_digit >= PORTABLE_LOW_THRESHOLD:
                    return None if moving else StaminaReady(fresh, released=True)
                optional = fresh_digit > 0 and not current.hunger_zero and not current.low_stamina_toast
                break
        else:
            if moving is not None:
                return None
            if vision.is_hud_visible(fresh):
                return StaminaReady(fresh, released=True)
            # At rest, keep the shared hidden-slot recovery and HUD diagnostics.

        def still_low(img: Frame) -> bool:
            current, anchor = vision._inspect_with_key(img)
            if current.low_stamina_toast or current.hunger_zero:
                return True
            # A full gauge may hide the slot. The engine requires prior animation
            # evidence and an idle HUD in that case.
            if anchor is None:
                return current.hud_visible
            return not self.portable.restored(img, anchor, vision.horizontal_scale(), task_time.monotonic())

        try:
            result = self._eat(
                fresh, policy, True,
                recovery_pending=_TaggedPendingCheck(still_low, StaminaTrigger.PORTABLE.value),
                optional=optional,
            )
            if isinstance(result, StaminaReady):
                return replace(result, released=released)
            return result
        finally:
            self.portable.sample = None

    def low_signal(self, frame: Frame) -> bool:
        """A fresh tool toast overrides the grace period for a lingering zero."""
        if self.vision.ready or self.vision.toast_ready:
            status = self.vision.inspect(frame)
            if status.low_stamina_toast:
                return True
            if status.hud_visible and status.hunger_zero and task_time.monotonic() >= self.metrics.grace_until:
                return True
        return ui_overlays.has_no_stamina_toast(self.runtime, frame)

    def ensure(
        self, frame: Frame, *, policy: ToolIdlePolicy, trigger: StaminaTrigger = StaminaTrigger.HUNGER,
        force_eat: bool = False,
    ) -> StaminaOutcome:
        if self.runtime.stopped:
            return StaminaStopped(frame)
        if trigger == StaminaTrigger.VITALITY:
            policy.release_controls()
            return StaminaDepleted(frame, "联机生机值已耗尽")
        if trigger == StaminaTrigger.PORTABLE:
            outcome = self.try_portable_food(frame, policy=policy, allow_eat=True)
            return outcome if outcome is not None else StaminaReady(frame)
        forced = force_eat or trigger == StaminaTrigger.TOAST
        if not forced:
            if not self.vision.ready or task_time.monotonic() < self.metrics.grace_until:
                return StaminaReady(frame)
            status = self.vision.inspect(frame)
            if not (status.hud_visible and status.hunger_zero):
                self.observe_recovery(status.hud_visible and not status.low_stamina_toast)
                return StaminaReady(frame)
        policy.release_controls()
        return self._eat(frame, policy, forced)

    def observe_recovery(self, recovered: bool) -> None:
        backoff = getattr(self.vision, "bag_backoff", None)
        if backoff and backoff.openings:
            self.metrics.recovered_frames = self.metrics.recovered_frames + 1 if recovered else 0
            if self.metrics.recovered_frames >= 2:
                backoff.reset()
                if self.metrics.failure == EatFailure.BAG:
                    self.metrics.failure = None
                self.metrics.recovered_frames = 0

    def _toast(self, frame: Frame) -> bool:
        if getattr(self.vision, "toast_ready", False) and self.vision.inspect(frame).low_stamina_toast:
            return True
        return ui_overlays.has_no_stamina_toast(self.runtime, frame)

    def _eat(self, frame: Frame, policy: ToolIdlePolicy, forced: bool, *,
             recovery_pending: Callable[[Frame], bool] | None = None,
             optional: bool = False) -> StaminaOutcome:
        self.metrics.recovered_frames = 0
        if not self.auto_eat:
            self.metrics.record_stop(EatFailure.DISABLED)
            self.runtime.log(f"未开启自动吃食物，{policy.label}安全停止。")
            return StaminaDepleted(frame, "未开启自动吃食物")
        presses = self.metrics.counts["press_attempts"]
        with timed("eat"):
            ok, eaten, latest, reason = recover_stamina(
                self.runtime, self.vision, frame, policy, self.metrics,
                recovery_pending or (self._toast if forced else None),
                optional=optional,
            )
        if self.runtime.stopped:
            return StaminaStopped(latest)
        if ok:
            self.metrics.failure = None
            self.metrics.timed_out = False
            self.metrics.grace_until = task_time.monotonic() + 5.0
            if eaten:
                self.runtime.log("已自动按 Z 补充食物。", detail=True)
            return StaminaReady(latest, eaten, released=True)
        if optional and self.metrics.counts["press_attempts"] == presses and (
            self.metrics.timed_out or self.metrics.failure == EatFailure.EMPTY
        ):
            self.metrics.failure = None
            self.metrics.timed_out = False
            return StaminaReady(latest, released=True)
        self.runtime.log(f"{reason}，{policy.label}安全停止。")
        if self.metrics.failure == EatFailure.EMPTY:
            return StaminaDepleted(latest, reason)
        return StaminaBlocked(latest, reason, self.metrics.failure or EatFailure.RECOVERY)

    def fallback_eat(
        self, frame: Frame, *, policy: ToolIdlePolicy, attempts: int = 0,
        prepare: Callable[[Frame], Frame] | None = None,
    ) -> StaminaOutcome:
        policy.release_controls()
        if self.runtime.stopped:
            return StaminaStopped(frame)
        if self.auto_eat and attempts >= ui_overlays.MAX_EAT_ATTEMPTS:
            reason = "体力恢复尝试次数已达上限"
            self.metrics.record_stop(EatFailure.LIMIT)
            self.runtime.diagnostic("eat_failed", reason, image=frame, details={"attempts": attempts})
            self.runtime.log(reason)
            return StaminaBlocked(frame, reason, EatFailure.LIMIT)
        if self.auto_eat and prepare:
            frame = prepare(frame)
        if self.runtime.stopped:
            return StaminaStopped(frame)
        return self._eat(frame, policy, True)

    def tick_resident(
        self, frame: Frame, now: float, *, is_hud_clear: Callable[[Frame], bool],
        close_bag: Callable[[], bool] | None = None, dialogue_visible: bool = False,
    ) -> ResidentTick:
        if not self.auto_eat or self.runtime.stopped:
            return ResidentTick()
        return self.resident.tick(self.runtime, self.vision, frame, now, is_hud_clear, close_bag, dialogue_visible)

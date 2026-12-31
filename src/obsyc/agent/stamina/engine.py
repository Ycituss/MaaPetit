"""Short-press eating state machine. All waits are interruptible."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
import math
from typing import TYPE_CHECKING

from obsyc.agent.game_view import horizontal_scale_of
from obsyc.agent.img_types import Frame
from obsyc.agent.task_control import task_time
from obsyc.agent.passive_poll import poll_passive_frame

from .models import EatDiagnostics, EatFailure, FoodBagGuard, FoodBagBackoff, PreEatTimeout, StaminaTrigger
from .vision import (
    FoodStatus, FoodVision, _FoodRuntime, OCRHitLike, is_food_bag, _matches_any_keyword,
    is_overeat_confirm_texts, is_miracle_food_confirm_texts, VK_ESCAPE,
    EAT_POLL_INTERVAL_S, EAT_SETTLE_TIMEOUT_S, OVEREAT_TOAST_COOLDOWN_S,
    OVEREAT_CHOICE_ROI, OVEREAT_BUBBLE_ROI, OVEREAT_CHOICE_SETTLED_MAX_CX,
    OVEREAT_CANCEL_KEYWORDS, OVEREAT_CONTINUE_KEYWORDS, MIRACLE_MODAL_ROI,
    MIRACLE_CONFIRM_BUTTON_LABELS,
)

if TYPE_CHECKING:
    from obsyc.agent.protocols import FoodVisionProtocol
    from .recovery import RecoveryGuard


@dataclass(frozen=True)
class _DismissSettled:
    result: tuple[bool, int, Frame]


@dataclass(frozen=True)
class _DismissStillHungry:
    pass


@dataclass(frozen=True)
class _DismissTimedOut:
    pass


_DismissPollOutcome = _DismissSettled | _DismissStillHungry | _DismissTimedOut


@dataclass(frozen=True)
class _ModalNone:
    pass


@dataclass(frozen=True)
class _ModalMiracleConfirmed:
    new_deadline: float


@dataclass(frozen=True)
class _ModalOvereatDismissed:
    settled: tuple[bool, int, Frame] | None


_ModalCheckOutcome = _ModalNone | _ModalMiracleConfirmed | _ModalOvereatDismissed


def _find_cancel_hit(hits: Iterable[OCRHitLike]) -> OCRHitLike | None:
    return next(
        (
            h
            for h in hits
            if _matches_any_keyword(h.text, OVEREAT_CANCEL_KEYWORDS)
        ),
        None,
    )


def _find_miracle_confirm_hit(hits: Iterable[OCRHitLike]) -> OCRHitLike | None:
    """Find the positive button (`确定` / `继续食用` / `Confirm` / `Eat More`), ignoring prompt sentences."""
    for h in hits:
        raw = h.text.strip()
        if not raw or len(raw) > 12:
            continue
        if any(bad in raw for bad in ("吗", "嗎", "?", "？", "美味", "奇迹", "奇蹟", "烹饪", "烹飪", "食用吗")):
            continue
        if _matches_any_keyword(raw, MIRACLE_CONFIRM_BUTTON_LABELS):
            return h
    return None


def _detect_overeat_confirm(
    runtime: _FoodRuntime,
    image: Frame,
    *,
    inspect_bubble: bool = False,
) -> tuple[bool, OCRHitLike | None, bool]:
    """Check whether an eating confirmation prompt is visible.

    Returns `(confirmed, cancel_hit, is_miracle_dish)`.
    """
    choice_hits = runtime.ocr(roi=OVEREAT_CHOICE_ROI, frame=image)
    choice_texts = [h.text for h in choice_hits]
    has_continue_choice = any(
        _matches_any_keyword(t, OVEREAT_CONTINUE_KEYWORDS) for t in choice_texts
    )
    cancel_hit = _find_cancel_hit(choice_hits)

    confirmed = has_continue_choice
    bubble_hits = runtime.ocr(roi=OVEREAT_BUBBLE_ROI, frame=image)
    texts = [*choice_texts, *(h.text for h in bubble_hits)]
    if not is_miracle_food_confirm_texts(texts) and (
        inspect_bubble or not is_overeat_confirm_texts(h.text for h in bubble_hits)
    ):
        texts.extend(h.text for h in runtime.ocr(roi=MIRACLE_MODAL_ROI, frame=image))
    is_miracle = is_miracle_food_confirm_texts(texts)
    confirmed = confirmed or is_overeat_confirm_texts(texts)
    if confirmed and cancel_hit is None:
        cancel_hit = _find_cancel_hit(bubble_hits)
    return (confirmed, cancel_hit, is_miracle)


def _click_cancel_box(
    runtime: _FoodRuntime,
    box: tuple[int, int, int, int],
    *,
    post_delay: float = 0.35,
    hold_alt: bool = False,
) -> bool:
    if hold_alt:
        bx, by, bw, bh = (int(v) for v in box)
        cx, cy = bx + bw // 2, by + bh // 2
        return runtime.click(cx, cy, post_delay=post_delay, hold_alt=True) is not False
    return runtime.click_box(box, post_delay=post_delay) is not False


def _settle_choice_hit(
    runtime: _FoodRuntime,
    hit: OCRHitLike,
    finder: Callable[[Iterable[OCRHitLike]], OCRHitLike | None],
) -> OCRHitLike:
    """Wait briefly when a right-side choice capsule is still sliding leftward into position."""
    if runtime.stopped:
        return hit
    box = hit.box
    cx = float(box[0]) + float(box[2]) / 2.0
    if cx <= OVEREAT_CHOICE_SETTLED_MAX_CX:
        return hit
    best_hit = hit
    prev_cx = cx
    for _ in range(2):
        runtime.sleep(0.25)
        if runtime.stopped:
            break
        refreshed = runtime.capture()
        retry_hits = runtime.ocr(roi=OVEREAT_CHOICE_ROI, frame=refreshed)
        next_hit = finder(retry_hits)
        if next_hit is None:
            break
        best_hit = next_hit
        next_box = next_hit.box
        next_cx = float(next_box[0]) + float(next_box[2]) / 2.0
        if next_cx <= OVEREAT_CHOICE_SETTLED_MAX_CX or abs(next_cx - prev_cx) <= 6.0:
            break
        prev_cx = next_cx
    return best_hit


def _settle_cancel_hit(runtime: _FoodRuntime, cancel_hit: OCRHitLike) -> OCRHitLike:
    return _settle_choice_hit(runtime, cancel_hit, _find_cancel_hit)


def _retry_delayed_dialog_hit(
    runtime: _FoodRuntime,
    probe_fn: Callable[[Frame], OCRHitLike | None],
    *,
    delay_s: float = 0.4,
) -> OCRHitLike | None:
    """Wait briefly once when a dialogue bubble finishes fading in before its action capsules appear."""
    if runtime.stopped:
        return None
    runtime.sleep(delay_s)
    if runtime.stopped:
        return None
    refreshed = runtime.capture()
    return probe_fn(refreshed)


def _confirm_miracle_food_dialog(
    runtime: _FoodRuntime,
    image: Frame,
    *,
    known_miracle: bool = False,
    hold_alt: bool = False,
) -> bool:
    """Confirm eating a miracle dish when the user placed it in `[Z]` and hunger is 0.

    Supports both center confirmation modals (`确定` / `Confirm`) and dialogue choice capsules
    (`继续食用` / `Eat More`). Never clicks unless the prompt explicitly matches TextMap 4692.
    """
    choice_hits = runtime.ocr(roi=OVEREAT_CHOICE_ROI, frame=image)
    confirm_hit = _find_miracle_confirm_hit(choice_hits)
    is_miracle = known_miracle or is_miracle_food_confirm_texts(
        h.text for h in choice_hits
    )
    if not is_miracle or confirm_hit is None:
        modal_hits = runtime.ocr(roi=MIRACLE_MODAL_ROI, frame=image)
        if not is_miracle:
            is_miracle = is_miracle_food_confirm_texts(
                h.text for h in modal_hits
            )
        if is_miracle and confirm_hit is None:
            confirm_hit = _find_miracle_confirm_hit(modal_hits)
    if not is_miracle:
        return False

    if confirm_hit is None:
        def _probe_miracle_button(refreshed: Frame) -> OCRHitLike | None:
            hit = _find_miracle_confirm_hit(runtime.ocr(roi=OVEREAT_CHOICE_ROI, frame=refreshed))
            if hit is not None:
                return hit
            return _find_miracle_confirm_hit(runtime.ocr(roi=MIRACLE_MODAL_ROI, frame=refreshed))

        confirm_hit = _retry_delayed_dialog_hit(runtime, _probe_miracle_button)

    if confirm_hit is None:
        return False
    confirm_hit = _settle_choice_hit(runtime, confirm_hit, _find_miracle_confirm_hit)
    if not _click_cancel_box(runtime, confirm_hit.box, post_delay=0.35, hold_alt=hold_alt):
        return False
    runtime.log("检测到奇迹美味料理的食用确认框，已自动确认食用。", detail=True)
    return True


def _log_overeat_dismissed(runtime: _FoodRuntime, *, via_escape: bool) -> None:
    action = "已按 Esc 取消并继续" if via_escape else "已自动取消并继续"
    runtime.log(f"检测到「还不是很饿」的进食确认框，{action}。", detail=True)


def _dismiss_overeat_confirm_detailed(
    runtime: _FoodRuntime,
    frame: Frame,
    *,
    inspect_bubble: bool = False,
) -> tuple[bool, bool]:
    """Resolve an eating confirmation dialog; returns `(dismissed, is_miracle_dish)`."""
    confirmed, cancel_hit, is_miracle = _detect_overeat_confirm(
        runtime, frame, inspect_bubble=inspect_bubble
    )
    if is_miracle:
        return _confirm_miracle_food_dialog(runtime, frame, known_miracle=True), True
    if not confirmed:
        return (False, False)

    # The dialogue bubble can finish fading in ~0.4s before the right-side choice capsules appear.
    # Wait briefly once for the `取消` capsule so we click it cleanly instead of relying on Esc.
    if cancel_hit is None:
        cancel_hit = _retry_delayed_dialog_hit(
            runtime,
            lambda refreshed: _find_cancel_hit(runtime.ocr(roi=OVEREAT_CHOICE_ROI, frame=refreshed)),
        )

    if cancel_hit is not None:
        cancel_hit = _settle_cancel_hit(runtime, cancel_hit)
        if not _click_cancel_box(runtime, cancel_hit.box, post_delay=0.35, hold_alt=False):
            return (False, is_miracle)
        _log_overeat_dismissed(runtime, via_escape=False)
        return (True, is_miracle)
    if runtime.press_key(VK_ESCAPE, post_delay=0.35) is False:
        return (False, is_miracle)
    _log_overeat_dismissed(runtime, via_escape=True)
    return (True, is_miracle)


def dismiss_overeat_confirm(runtime: _FoodRuntime, frame: Frame) -> bool:
    """Resolve a food prompt, confirming miracle dishes and cancelling overeating."""
    return _dismiss_overeat_confirm_detailed(runtime, frame, inspect_bubble=False)[0]


@dataclass(frozen=True)
class _PreEatBlocked:
    rejected: bool


@dataclass
class _SafeEatSession:
    """Explicit state machine backing `perform_safe_eat` without nested `nonlocal` closures."""

    runtime: _FoodRuntime
    food_vision: FoodVisionProtocol
    latest: Frame
    max_attempts: int = 2
    settle_timeout_s: float = EAT_SETTLE_TIMEOUT_S
    poll_interval_s: float = EAT_POLL_INTERVAL_S
    stamina_toast_active_fn: Callable[[Frame], bool] | None = None
    idle_hud_ready_fn: Callable[[Frame], bool] | None = None
    pre_eat_ready_fn: Callable[[Frame], bool] | None = None
    pre_eat_timeout_s: float = 2.6
    pre_eat_settle_s: float = 0.0
    eat_rejected_fn: Callable[[Frame], bool] | None = None
    diagnostics: EatDiagnostics = field(default_factory=EatDiagnostics)
    recovery: RecoveryGuard | None = None
    pre_retries: int = field(init=False, default=0)
    pre_elapsed: float = field(init=False, default=0.0)
    final_timeout: bool = field(init=False, default=False)
    attempt: int = field(init=False, default=0)
    sent: int = field(init=False, default=0)
    ref_st: FoodStatus = field(init=False)
    started_from_toast: bool = field(init=False, default=False)
    trigger_source: str = field(init=False, default=StaminaTrigger.HUNGER.value)
    saw_animation: bool = field(init=False, default=False)

    bag_backoff: FoodBagBackoff = field(init=False)

    def __post_init__(self) -> None:
        # 每个任务复用自己的检测器；不在不同实例或任务间共享失败计数。
        self.bag_backoff = getattr(self.food_vision, "bag_backoff", None) or FoodBagBackoff()
        self.ref_st = self.food_vision.inspect(self.latest)
        self.started_from_toast = bool(
            self.stamina_toast_active_fn is not None
            or (self.ref_st.low_stamina_toast and not self.ref_st.hunger_zero)
        )
        tagged_source = getattr(self.stamina_toast_active_fn, "trigger_source", "")
        self.trigger_source = (
            str(tagged_source)
            if tagged_source
            else (StaminaTrigger.TOAST.value if self.started_from_toast else StaminaTrigger.HUNGER.value)
        )

    def _is_gameplay_hud_visible(
        self,
        img: Frame,
        *,
        z_hud_visible: bool | None = None,
    ) -> bool:
        if self.idle_hud_ready_fn is not None:
            return bool(self.idle_hud_ready_fn(img))
        return self.food_vision.is_hud_visible(img) if z_hud_visible is None else z_hud_visible

    def _is_recovered(
        self,
        img: Frame,
        st: FoodStatus,
        *,
        hud_visible: bool | None = None,
    ) -> bool:
        hud_ok = self._is_gameplay_hud_visible(img) if hud_visible is None else hud_visible
        if not hud_ok or st.hunger_zero:
            return False
        if self.started_from_toast and st.low_stamina_toast:
            return False
        if self.stamina_toast_active_fn is not None and bool(self.stamina_toast_active_fn(img)):
            return False
        return True

    def _retry_close_stuck_overeat_modal(self) -> bool:
        """If the eating confirmation dialog survived the first click, retry Alt+click and Esc."""
        retried = False
        for retry_idx in range(2):
            if self.runtime.stopped:
                return retried
            still_open, retry_cancel_hit, miracle = _detect_overeat_confirm(
                self.runtime, self.latest, inspect_bubble=False
            )
            if miracle:
                if _confirm_miracle_food_dialog(self.runtime, self.latest, known_miracle=True, hold_alt=True):
                    if not self.runtime.stopped:
                        self.latest = self.runtime.capture()
                    return True
                return False
            if not still_open:
                return retried
            retried = True
            if retry_idx == 0 and retry_cancel_hit is not None:
                retry_cancel_hit = _settle_cancel_hit(self.runtime, retry_cancel_hit)
                _click_cancel_box(self.runtime, retry_cancel_hit.box, post_delay=0.35, hold_alt=True)
            else:
                self.runtime.press_key(VK_ESCAPE, post_delay=0.35)
            if self.runtime.stopped:
                return retried
            self.latest = self.runtime.capture()
            if self._is_gameplay_hud_visible(self.latest):
                return retried
        return retried

    def _classify_post_dismiss_frame(
        self,
        img: Frame,
        *,
        was_miracle: bool,
    ) -> _DismissPollOutcome | None:
        hud_ok = self._is_gameplay_hud_visible(img)
        st_after = self.food_vision.inspect(img)
        if self._is_recovered(img, st_after, hud_visible=hud_ok):
            return _DismissSettled((True, int(was_miracle), img))
        if st_after.hunger_zero:
            return _DismissStillHungry()
        return None

    def _poll_after_dismiss_once(self, *, was_miracle: bool) -> _DismissPollOutcome:
        immediate = self._classify_post_dismiss_frame(self.latest, was_miracle=was_miracle)
        if immediate is not None:
            return immediate

        # Wait briefly for dialog close animation / stale low-stamina toast fade-out.
        # Confirming a miracle dish starts the full eating animation (~2-3.5s), so use settle_timeout_s.
        wait_budget_s = (
            max(OVEREAT_TOAST_COOLDOWN_S, float(self.settle_timeout_s))
            if was_miracle
            else OVEREAT_TOAST_COOLDOWN_S
        )
        fade_step_s = max(0.15, min(0.4, float(self.poll_interval_s)))
        max_polls = max(1, int(math.ceil(wait_budget_s / fade_step_s)))
        fade_deadline = task_time.monotonic() + wait_budget_s
        for _ in range(max_polls):
            if self.runtime.stopped:
                return _DismissSettled((False, 0, self.latest))
            rem = fade_deadline - task_time.monotonic()
            if rem <= 0:
                break
            self.runtime.sleep(min(fade_step_s, rem))
            if self.runtime.stopped:
                return _DismissSettled((False, 0, self.latest))
            self.latest = self.runtime.capture()
            outcome = self._classify_post_dismiss_frame(self.latest, was_miracle=was_miracle)
            if outcome is not None:
                return outcome
        return _DismissTimedOut()

    def _after_overeat_dismiss(
        self,
        *,
        was_miracle: bool = False,
    ) -> tuple[bool, int, Frame] | None:
        """Verify state after cancelling an overeat prompt without re-pressing `Z` on full stamina."""
        self.latest = self.runtime.capture()
        first = self._poll_after_dismiss_once(was_miracle=was_miracle)
        if isinstance(first, _DismissSettled):
            return first.result
        if isinstance(first, _DismissStillHungry):
            return None

        # First cancel click may have landed mid-slide or been swallowed without Alt cursor mode.
        if self._retry_close_stuck_overeat_modal():
            second = self._poll_after_dismiss_once(was_miracle=was_miracle)
            if isinstance(second, _DismissSettled):
                return second.result
            if isinstance(second, _DismissStillHungry):
                return None

        if was_miracle or self.started_from_toast:
            return (False, 0, self.latest)
        # When full stamina auto-hides the `[Z]` widget and no `idle_hud_ready_fn` is available,
        # confirm the overeat prompt actually closed; the game itself already proved hunger > 0.
        if (
            self.idle_hud_ready_fn is None
            and not _detect_overeat_confirm(self.runtime, self.latest)[0]
        ):
            return (True, 0, self.latest)
        return (False, 0, self.latest)

    def _try_dismiss_blocking_dialog(
        self,
        *,
        inspect_bubble: bool = True,
        require_hud_hidden: bool = True,
    ) -> tuple[bool, tuple[bool, int, Frame] | None]:
        """Try dismissing a blocking overeat/miracle prompt; returns `(dismissed, terminal_result)`."""
        if require_hud_hidden and (
            self.food_vision.is_hud_visible(self.latest) or self._is_gameplay_hud_visible(self.latest)
        ):
            return (False, None)
        dismissed, was_miracle = _dismiss_overeat_confirm_detailed(
            self.runtime, self.latest, inspect_bubble=inspect_bubble
        )
        if not dismissed:
            return (False, None)
        return (True, self._after_overeat_dismiss(was_miracle=was_miracle))

    def _poll_food_frame(self, frame: Frame) -> None:
        # A visit watcher may perform OCR or accept a request. Wait for the
        # crossing to release movement before handing it a frame.
        if self.recovery is not None and self.recovery.moving:
            return
        poll_passive_frame(self.runtime, frame)

    def _wait_pre_eat_ready(
        self,
        attempt_idx: int,
        pre_eat_ready_fn: Callable[[Frame], bool],
    ) -> tuple[bool, int, Frame] | None:
        """按 Z 前等待主界面恢复空闲（未在使用工具且无弹窗/地图/对话遮挡），避免吞 Z。

        返回 `None` 表示已就绪可按 Z；返回三元组表示提前结束（已恢复/食物耗尽/停止/超时跳过）。
        仅当调用方显式传入 `pre_eat_ready_fn` 时启用，保持既有 `idle_hud_ready_fn` 行为零变更。
        """
        # 整次进食共享预算，只计按键前等待及恢复，不计正常进食动画。
        # A nonzero early meal may be deferred before the first input. A
        # rejected press or an opened bag still gets the normal recovery budget.
        optional = self.recovery is not None and self.recovery.optional and attempt_idx == 1
        windows = () if optional else (3.0, 5.0)
        window_s = min(1.0, self.pre_eat_timeout_s) if optional else self.pre_eat_timeout_s
        started = task_time.monotonic()
        deadline = started + window_s + sum(windows) - self.pre_elapsed
        while not self.runtime.stopped:
            window_end = min(deadline, task_time.monotonic() + window_s)
            result = self._wait_pre_eat_window(attempt_idx, pre_eat_ready_fn, window_end)
            if not isinstance(result, _PreEatBlocked):
                self.pre_elapsed += task_time.monotonic() - started
                return result
            if self.runtime.stopped:
                break
            if self.recovery is None:
                self.diagnostics.set_failure(EatFailure.TIMEOUT, "进食前等待工具空闲或界面恢复超时")
                reason = "当前状态无法打开界面" if result.rejected else "工具未空闲、快捷栏不可见或界面被遮挡"
                self.runtime.log(f"进食前等待超时（{reason}），第 {attempt_idx} 次尝试跳过按 Z。")
                break
            now = task_time.monotonic()
            event = PreEatTimeout(
                attempt_idx, self.pre_retries, self.pre_elapsed + now - started,
                self.started_from_toast, result.rejected, self.sent,
                self.pre_retries >= len(windows) or now >= deadline, deadline,
                source=self.trigger_source,
            )
            self.final_timeout = event.final
            reason = self.recovery.on_timeout(self.latest, event)
            if event.final or task_time.monotonic() >= deadline:
                self.diagnostics.set_failure(EatFailure.TIMEOUT, f"进食前置检测超时：{reason}")
                break
            if self.runtime.stopped:
                break
            window_s = windows[self.pre_retries]
            self.pre_retries += 1
            self.diagnostics.pre_retries = self.pre_retries
            self.latest = self.runtime.capture()
        self.pre_elapsed += task_time.monotonic() - started
        return (False, 0, self.latest)

    def _wait_pre_eat_window(
        self,
        attempt_idx: int,
        pre_eat_ready_fn: Callable[[Frame], bool],
        window_end: float,
    ) -> tuple[bool, int, Frame] | _PreEatBlocked | None:
        strict = self.recovery is not None
        previous: str | None = None
        step_s = max(0.10, min(0.20, float(self.poll_interval_s)))
        blocked = False
        pre_deadline = task_time.monotonic() + max(0.0, float(self.pre_eat_timeout_s))
        while not self.runtime.stopped:
            expired = strict and task_time.monotonic() >= window_end
            # 仅靠体力条归零触发时，首次按键前必须仍能看见快捷栏；隐藏不是零体力。
            needs_visible_slot = not self.saw_animation and (
                attempt_idx > 1 or (self.ref_st.hunger_zero and not self.started_from_toast)
            )
            blocked = self.eat_rejected_fn is not None and self.eat_rejected_fn(self.latest)
            ready = not expired and not blocked and pre_eat_ready_fn(self.latest)
            missing_slot = ready and needs_visible_slot and not self.food_vision.is_hud_visible(self.latest)
            if self.recovery is not None:
                self.recovery.check_movement(self.latest, allowed=ready and not missing_slot)
            if self.recovery is not None and not expired:
                if blocked:
                    self.recovery.observe(EatFailure.REJECTED)
                elif missing_slot:
                    self.recovery.observe(EatFailure.HIDDEN)
            if ready and not missing_slot:
                # 松键或等上一口动画结束时，体力可能已经恢复。力气不足提示可在非零时
                # 触发，不能仅因数值非零跳过该分支。先看恢复，再判断最后一份是否用完。
                if (strict and not self.sent and self.ref_st.hunger_zero and not self.saw_animation
                        and isinstance(self.food_vision, FoodVision)):
                    st_pre = self.food_vision.recheck_zero(self.latest)
                else:
                    st_pre = self.food_vision.inspect(self.latest)
                if (
                    (not self.bag_backoff.openings or previous is not None or self.pre_eat_settle_s <= 0.0)
                    and (
                        (self.ref_st.hunger_zero and not self.started_from_toast)
                        or self.saw_animation
                    )
                    and not st_pre.low_stamina_toast
                    and (st_pre.hud_visible or self.saw_animation)
                    and self._is_recovered(self.latest, st_pre)
                ):
                    state = "recovered"
                elif (
                    strict and self.started_from_toast
                    and (self.saw_animation or (self.ref_st.hud_visible and self.ref_st.hunger_zero and st_pre.hud_visible))
                    and not st_pre.low_stamina_toast and self._is_recovered(self.latest, st_pre)
                ):
                    state = "recovered"
                elif strict and not st_pre.hud_visible:
                    state = None  # 提示消失或快捷栏隐藏，不代表可以按 Z。
                    if self.recovery is not None:
                        self.recovery.observe(EatFailure.HIDDEN)
                elif st_pre.hud_visible and not st_pre.food_configured:
                    state = "empty"
                else:
                    state = "ready"

                if strict and (self.runtime.stopped or task_time.monotonic() >= window_end):
                    break
                # 工具与进食状态必须连续两帧一致；切换状态时重新计时。
                if state is not None and (not strict or previous == state):
                    if state == "recovered":
                        return (True, int(self.saw_animation), self.latest)
                    if state == "empty":
                        self.diagnostics.set_failure(EatFailure.EMPTY, "快捷栏未配置食物")
                        return (False, 0, self.latest)
                    if self.pre_eat_settle_s <= 0.0 or previous == state:
                        return None
                previous = state
                if state is not None:
                    wait = self.pre_eat_settle_s
                    # Only the first tracked crossing has already supplied
                    # two low readings and an independent fresh food frame.
                    # Still require two consistent guard frames before input.
                    if (self.recovery is not None and self.recovery.moving
                            and attempt_idx == 1 and state == "ready" and not self.sent):
                        wait = min(wait, 0.045)
                    if strict:
                        wait = min(wait or step_s, window_end - task_time.monotonic())
                    if wait > 0:
                        self.runtime.sleep(wait)
                    if self.runtime.stopped:
                        return (False, 0, self.latest)
                    self.latest = self.runtime.capture()
                    # Eating pauses the cast cycle; keep watching the visit capsule.
                    self._poll_food_frame(self.latest)
                    continue
            elif not expired:
                previous = None
                dismissed_pre, settled_pre = self._try_dismiss_blocking_dialog(
                    inspect_bubble=True, require_hud_hidden=True
                )
                if dismissed_pre:
                    if settled_pre is not None:
                        return settled_pre
                    if not strict:
                        continue
            if strict:
                pre_deadline = min(pre_deadline, window_end)
            rem = pre_deadline - task_time.monotonic()
            if rem <= 0.0:
                break
            self.runtime.sleep(min(step_s, rem))
            if self.runtime.stopped:
                return (False, 0, self.latest)
            self.latest = self.runtime.capture()
            self._poll_food_frame(self.latest)
        return _PreEatBlocked(blocked)

    def _check_occluding_modal(
        self,
        frame: Frame,
        *,
        miracle_confirm_clicks: int,
        deadline: float,
    ) -> _ModalCheckOutcome:
        """Handle miracle-dish confirmation or overeat cancellation when HUD is hidden after pressing Z."""
        overeat_confirmed, _, is_miracle_bubble = _detect_overeat_confirm(
            self.runtime, frame, inspect_bubble=True
        )
        if (is_miracle_bubble or not overeat_confirmed) and miracle_confirm_clicks < 2:
            if _confirm_miracle_food_dialog(
                self.runtime,
                frame,
                known_miracle=is_miracle_bubble,
                hold_alt=(miracle_confirm_clicks > 0),
            ):
                extended = max(deadline, task_time.monotonic() + max(0.5, float(self.settle_timeout_s)))
                return _ModalMiracleConfirmed(new_deadline=extended)
        if overeat_confirmed and not is_miracle_bubble:
            dismissed_loop, _ = _dismiss_overeat_confirm_detailed(
                self.runtime, frame, inspect_bubble=False
            )
            if dismissed_loop:
                return _ModalOvereatDismissed(settled=self._after_overeat_dismiss(was_miracle=False))
        return _ModalNone()

    def _close_food_bag(self, guard: FoodBagGuard) -> bool:
        """The third matching frame is current. Reconfirm the bag before any second Esc."""
        self._send_bag_escape(guard)
        empty = False
        for _ in range(20):
            if self.runtime.stopped:
                return False
            self.runtime.sleep(guard.POLL_S)
            if self.runtime.stopped:
                return False
            self.latest = self.runtime.capture()
            st = self.food_vision.inspect(self.latest)
            visible = not st.hud_visible and is_food_bag(self.latest, horizontal_scale_of(self.runtime))
            if guard.should_close(visible, task_time.monotonic()):
                self._send_bag_escape(guard)
            if (not st.hud_visible or not self._is_gameplay_hud_visible(self.latest)
                    or self.pre_eat_ready_fn is not None and not self.pre_eat_ready_fn(self.latest)):
                empty = False
                continue
            if st.food_configured:
                return True
            if empty:
                self.diagnostics.set_failure(EatFailure.EMPTY, "快捷栏已无食物")
                return False
            empty = True
        self.diagnostics.set_failure(EatFailure.BAG, "退出食物背包后未确认快捷栏恢复")
        self.runtime.log("食物背包退出后未确认快捷栏恢复，跳过补按。")
        return False

    def _send_bag_escape(self, guard: FoodBagGuard) -> None:
        if self.runtime.stopped:
            return
        sent = self.runtime.press_key("menu", post_delay=0.0)
        status = "已发送" if sent else "发送失败"
        self.runtime.log(f"进食误开食物背包，第 {guard.presses} 次 Esc {status}，等待快捷栏恢复。")

    def _run_single_attempt(
        self,
        attempt_idx: int,
    ) -> tuple[bool, tuple[bool, int, Frame] | None]:
        """Press `[Z]` once and poll until recovered, modal handled, stopped, or timed out."""
        if self.pre_eat_ready_fn is not None:
            early = self._wait_pre_eat_ready(attempt_idx, self.pre_eat_ready_fn)
            if early is not None:
                return (False, early)

        if self.runtime.stopped:
            return (False, (False, 0, self.latest))
        if self.bag_backoff.paused:
            self.diagnostics.set_failure(EatFailure.BAG, "连续误开食物背包，自动进食已暂停")
            return (False, (False, 0, self.latest))
        self.saw_animation = False
        bag = FoodBagGuard()
        press_at = task_time.monotonic()
        self.diagnostics.press_attempts += 1
        sent = self.runtime.press_key("food", post_delay=0.0)
        if sent is False:
            self.diagnostics.key_failures += 1
            self.diagnostics.set_failure(EatFailure.KEY, "进食按键发送失败")
            self.runtime.log(f"第 {attempt_idx} 次进食按键发送失败。")
            if self.runtime.stopped:
                return (False, (False, 0, self.latest))
            self.latest = self.runtime.capture()
            return (False, None)
        self.diagnostics.set_failure(EatFailure.RECOVERY, "进食后未能确认体力恢复")
        self.sent += 1
        self.runtime.log(f"已发送第 {attempt_idx} 次进食按键，等待体力恢复。", detail=True)
        deadline = task_time.monotonic() + max(0.5, float(self.settle_timeout_s))
        saw_modal = False
        miracle_confirm_clicks = 0
        toast_wait_polls = 0
        max_toast_wait_polls = max(1, math.ceil(0.9 / max(0.15, float(self.poll_interval_s))))

        while not self.runtime.stopped:
            remaining = deadline - task_time.monotonic()
            interval = bag.POLL_S if bag.hits else max(0.15, float(self.poll_interval_s))
            sleep_s = min(interval, max(0.0, remaining))
            if sleep_s > 0:
                self.runtime.sleep(sleep_s)
            if self.runtime.stopped:
                return (False, (False, 0, self.latest))

            curr = self.runtime.capture()
            self.latest = curr
            z_hud_up = self.food_vision.is_hud_visible(curr)
            hud_up = self._is_gameplay_hud_visible(curr, z_hud_visible=z_hud_up)
            in_bag = not z_hud_up and is_food_bag(curr, horizontal_scale_of(self.runtime))
            if self.recovery is not None:
                self.recovery.check_movement(curr, allowed=not in_bag, after_press=True)
            if bag.should_close(in_bag, task_time.monotonic()):
                self.saw_animation = False
                self.diagnostics.bag_openings += 1
                self.diagnostics.set_failure(EatFailure.BAG, "进食误开食物背包")
                self.bag_backoff.record(self.runtime)
                if not self._close_food_bag(bag):
                    return (True, (False, 0, self.latest))
                if self.bag_backoff.paused:
                    self.diagnostics.set_failure(EatFailure.BAG, "连续误开食物背包，自动进食已暂停")
                    return (True, (False, 0, self.latest))
                return (True, None)
            if in_bag:
                self.saw_animation = False
                if task_time.monotonic() >= deadline:
                    return (True, (False, 0, self.latest))
                continue
            # Eating animations take seconds; keep watching the top-right visit capsule
            # only when the food bag is not open.
            self._poll_food_frame(curr)
            st = self.food_vision.inspect(curr)
            if self.eat_rejected_fn is not None and self.eat_rejected_fn(curr):
                self.saw_animation = False
                self.diagnostics.rejections += 1
                self.diagnostics.set_failure(EatFailure.REJECTED, "当前状态无法进食")
                self.runtime.log(f"第 {attempt_idx} 次进食被游戏拒绝：当前状态无法打开界面。")
                # 交回下一次按键前的守卫，等提示消失再复核，不额外增加按键次数。
                return (False, None)
            # 快捷栏单独消失不代表进食。工具栏也消失后才允许用满体力隐藏 Z 判定恢复。
            if not hud_up and self.idle_hud_ready_fn is not None:
                self.saw_animation = True
            visible_change = st.hud_visible and self.ref_st.hunger_zero and not st.hunger_zero
            has_evidence = self.saw_animation or visible_change
            if hud_up and not z_hud_up and not has_evidence:
                if task_time.monotonic() >= deadline:
                    break
                continue
            if self._is_recovered(curr, st, hud_visible=hud_up):
                # 由力气不足 toast 触发且启用进食前守卫时，若按 Z 后 <0.9s toast 就自然消失且从未见到
                # HUD 隐藏/饥饿值变化，继续短暂观察避免把工具残余提示淡出误判为吃成功。
                now_poll = task_time.monotonic()
                if (
                    self.started_from_toast
                    and self.pre_eat_ready_fn is not None
                    and (not has_evidence)
                    and toast_wait_polls < max_toast_wait_polls
                    and (now_poll - press_at) < 0.9
                    and now_poll < deadline
                ):
                    toast_wait_polls += 1
                    continue
                return (False, (True, 1, curr))

            if not z_hud_up and not hud_up:
                if self.recovery is not None and self.recovery.moving:
                    # No visual popup cue during the animation. If it does
                    # not clear, release before the final OCR/modal check.
                    if task_time.monotonic() < deadline - 0.5:
                        continue
                    self.recovery.stop_moving()
                modal_outcome = self._check_occluding_modal(
                    curr,
                    miracle_confirm_clicks=miracle_confirm_clicks,
                    deadline=deadline,
                )
                if isinstance(modal_outcome, _ModalMiracleConfirmed):
                    miracle_confirm_clicks += 1
                    self.saw_animation = True
                    deadline = modal_outcome.new_deadline
                    continue
                if isinstance(modal_outcome, _ModalOvereatDismissed):
                    saw_modal = True
                    if modal_outcome.settled is not None:
                        return (True, modal_outcome.settled)
                    break

            if task_time.monotonic() >= deadline:
                if not has_evidence and st.hud_visible and st.hunger_zero and st.food_configured:
                    self.runtime.log(f"第 {attempt_idx} 次按 Z 后快捷栏仍有食物，体力仍为 0，未观察到进食动画。")
                break
        return (saw_modal, None)

    def run(self) -> tuple[bool, int, Frame]:
        result = self._run_attempts()
        if result[0] and (result[1] or self.recovery is not None):
            self.bag_backoff.reset()
        # Empty slots are normal depletion, even after a recovery window.
        if (
            not result[0] and not self.runtime.stopped and self.recovery is not None
            and not self.final_timeout and self.diagnostics.failure_code != EatFailure.EMPTY
        ):
            self.recovery.on_timeout(result[2], PreEatTimeout(
                attempt=self.attempt, retries=self.pre_retries, elapsed_s=self.pre_elapsed,
                from_toast=self.started_from_toast, sent=self.sent, final=True,
                blocked=bool(self.eat_rejected_fn and self.eat_rejected_fn(result[2])),
                deadline=task_time.monotonic(), failure=self.diagnostics.stop_reason,
                source=self.trigger_source,
            ))
        return result

    def _run_attempts(self) -> tuple[bool, int, Frame]:
        # Resolve a pending food prompt before sending another key.
        if self.recovery is not None:
            self.recovery.check_movement(self.latest)
        _, settled_0 = self._try_dismiss_blocking_dialog(inspect_bubble=True, require_hud_hidden=True)
        if settled_0 is not None:
            return settled_0

        attempts = max(1, int(self.max_attempts))
        for attempt_idx in range(1, attempts + 1):
            if self.runtime.stopped:
                return (False, 0, self.latest)
            self.attempt = attempt_idx
            result = None
            try:
                saw_modal, result = self._run_single_attempt(attempt_idx)
            finally:
                # The first successful meal can carry straight into the bank.
                # Release before any retry or additional dialog handling.
                if self.recovery is not None and (result is None or not result[0]):
                    self.recovery.stop_moving()
            if result is not None:
                return result
            if saw_modal:
                continue
            # Final check before retrying Z: make sure no confirmation dialog is sitting on screen.
            _, settled_final = self._try_dismiss_blocking_dialog(
                inspect_bubble=True, require_hud_hidden=False
            )
            if settled_final is not None:
                return settled_final
            # Re-check slot before sending a second Z in case food just ran out.
            st_retry = self.food_vision.inspect(self.latest)
            if st_retry.hud_visible and not st_retry.food_configured and not (
                self.recovery is not None and attempt_idx < attempts
            ):
                self.runtime.sleep(0.2)
                if self.runtime.stopped:
                    return False, 0, self.latest
                self.latest = self.runtime.capture()
                check = self.food_vision.inspect(self.latest)
                if check.hud_visible and not check.food_configured:
                    self.diagnostics.set_failure(EatFailure.EMPTY, "快捷栏已无食物")
                    return False, 0, self.latest
        return (False, 0, self.latest)


def perform_safe_eat(
    runtime: _FoodRuntime,
    food_vision: FoodVisionProtocol,
    ref_frame: Frame,
    *,
    max_attempts: int = 2,
    settle_timeout_s: float = EAT_SETTLE_TIMEOUT_S,
    poll_interval_s: float = EAT_POLL_INTERVAL_S,
    stamina_toast_active_fn: Callable[[Frame], bool] | None = None,
    idle_hud_ready_fn: Callable[[Frame], bool] | None = None,
    pre_eat_ready_fn: Callable[[Frame], bool] | None = None,
    pre_eat_timeout_s: float = 2.6,
    pre_eat_settle_s: float = 0.0,
    eat_rejected_fn: Callable[[Frame], bool] | None = None,
    diagnostics: EatDiagnostics | None = None,
    recovery: RecoveryGuard | None = None,
) -> tuple[bool, int, Frame]:
    """Press `[Z]` patiently to recover from 0 hunger while preventing double-Z overeat popups.

    Waits for the eating animation (~2-4s) to finish and update the hunger HUD instead of rapidly
    re-pressing `Z`, and cancels any overeat confirmation dialog if one appears.
    When `idle_hud_ready_fn` (e.g. bottom-right `Tab`/rod idle HUD) is provided:
    - Eating does not exit early mid-animation while the tool HUD is still hidden.
    - Full-stamina states where the `[Z]` widget auto-hides still count as recovered once the
      idle tool HUD returns and hunger is no longer `0`.
    When triggered from an OCR low-stamina toast (even if template `low_stamina_toast` missed),
    pass `stamina_toast_active_fn` so recovery requires the toast to actually disappear.

    Returns `(recovered_ok, eats_added, latest_frame)`.
    """
    return _SafeEatSession(
        runtime=runtime,
        food_vision=food_vision,
        latest=ref_frame,
        max_attempts=max_attempts,
        settle_timeout_s=settle_timeout_s,
        poll_interval_s=poll_interval_s,
        stamina_toast_active_fn=stamina_toast_active_fn,
        idle_hud_ready_fn=idle_hud_ready_fn,
        pre_eat_ready_fn=pre_eat_ready_fn,
        pre_eat_timeout_s=pre_eat_timeout_s,
        pre_eat_settle_s=pre_eat_settle_s,
        eat_rejected_fn=eat_rejected_fn,
        diagnostics=diagnostics or EatDiagnostics(),
        recovery=recovery,
    ).run()

def resolve_resident_prompt(runtime: _FoodRuntime, frame: Frame) -> bool:
    """Use the current frame only. A sliding or missing button can wait for the next tick."""
    choice_hits = runtime.ocr(roi=OVEREAT_CHOICE_ROI, frame=frame)
    choice_texts = [h.text for h in choice_hits]
    has_continue = any(_matches_any_keyword(t, OVEREAT_CONTINUE_KEYWORDS) for t in choice_texts)
    cancel_hit = _find_cancel_hit(choice_hits)
    bubble_hits = runtime.ocr(roi=OVEREAT_BUBBLE_ROI, frame=frame)
    texts = [*choice_texts, *(h.text for h in bubble_hits)]
    modal_hits: Sequence[OCRHitLike] = ()
    if not is_miracle_food_confirm_texts(texts):
        modal_hits = runtime.ocr(roi=MIRACLE_MODAL_ROI, frame=frame)
        texts.extend(h.text for h in modal_hits)
    if is_miracle_food_confirm_texts(texts):
        hit = _find_miracle_confirm_hit(choice_hits) or _find_miracle_confirm_hit(modal_hits)
        if hit is not None and not runtime.stopped and runtime.click_box(hit.box, post_delay=0.0) is not False:
            runtime.log("检测到奇迹美味料理的食用确认框，已自动确认食用。", detail=True)
            return True
        return False
    confirmed = has_continue or is_overeat_confirm_texts(texts)
    if not confirmed:
        return False
    hit = cancel_hit or _find_cancel_hit(bubble_hits)
    if hit is not None and not runtime.stopped and runtime.click_box(hit.box, post_delay=0.0) is not False:
        _log_overeat_dismissed(runtime, via_escape=False)
        return True
    return False

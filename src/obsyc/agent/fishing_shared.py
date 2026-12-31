"""Shared runtime helpers for pond, coastal patrol, and bazaar bridge fishing actions.

Centralizes shared runtime mechanics across `inland_lake_fishing`, `coastal_fishing`, and
`bazaar_bridge_fishing` while preserving all mode-specific vision thresholds,
HSV/ROI boxes, timing constants, and public action registrations.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, assert_never

from obsyc.agent import debug_hud, fishing_vision as _fv
from obsyc.agent.client_events import CatchTiming, confirmed, trace_now
from obsyc.agent.fishing_bite import BiteProbe
from obsyc.agent.fishing_vision import (
    BiteHit,
    CENTER_TOAST_ROI,
    MAX_EAT_ATTEMPTS,
    NO_STAMINA_KEYWORDS,
    ReelNetworkStatus,
)
from obsyc.agent.stamina import (
    EatFailure, EatMetrics as FishingEatMetrics, StaminaBlocked, StaminaExhausted,
    StaminaOutcome as EnsureStaminaOutcome, StaminaReady, StaminaService, StaminaStopped, ToolIdlePolicy,
)
from obsyc.agent.stamina.recovery import recover_stamina
from obsyc.agent.img_types import Frame
from obsyc.agent.navigation import controller as _nav_ctrl
from obsyc.agent.network_recovery import (
    NetworkFatal,
    NetworkOk,
    NetworkReconnectGuard,
    NetworkRecovered,
    NetworkRecoveryOutcome,
    NetworkStopped,
)
from obsyc.agent.protocols import (
    CoastalVisionProtocol,
    DialogueDetectorProtocol,
    FishingVisionProtocol,
    FoodVisionProtocol,
    ForegroundInputProtocol,
    RuntimeProtocol,
)
from obsyc.agent.task_control import task_time
from obsyc.agent.passive_poll import has_passive_frame_poll, poll_passive_frame
from obsyc.agent.time_budget import timed

if TYPE_CHECKING:
    from obsyc.agent.coastal_vision import CastReticle
    from obsyc.agent.fishing_audio import KnockGateProtocol


@dataclass(frozen=True)
class FishingModeConfig:
    """Immutable per-mode configuration passed to shared fishing runtime helpers."""

    mode_label: str
    pitch_steps: int = 12
    pitch_dy: int = 240
    pitch_settle_s: float = 0.12


def _never_expired() -> bool:
    return False


def _never_escaped(_frame: Frame, _now: float, _start: float) -> bool:
    return False


def _noop() -> None:
    return None


def is_zero_hunger(food_vision: FoodVisionProtocol, frame: Frame) -> bool:
    """Return True when the food HUD is visible and hunger is depleted."""
    if not food_vision.ready:
        return False
    st = food_vision.inspect(frame)
    return bool(st.hud_visible and st.hunger_zero)


def pitch_to_top_down(
    runtime: RuntimeProtocol,
    adapter: ForegroundInputProtocol,
    mode: FishingModeConfig,
    *,
    steps: int | None = None,
    dy_step: int | None = None,
    settle_s: float | None = None,
) -> None:
    """Push third-person camera pitch smoothly down to the maximum top-down angle."""
    resolved_steps = mode.pitch_steps if steps is None else steps
    resolved_dy = mode.pitch_dy if dy_step is None else dy_step
    resolved_settle_s = mode.pitch_settle_s if settle_s is None else settle_s
    adapter.check()
    for _ in range(resolved_steps):
        if runtime.stopped:
            return
        # Already a paced multi-step push (own `steps`/`dy_step`/sleep cadence); skip the
        # humanize sub-stepping so recalibration doesn't balloon from a few 0.03s ticks.
        _nav_ctrl.relative_camera(runtime.controller, 0, resolved_dy, humanize=False)
        runtime.sleep(0.03)
    runtime.sleep(resolved_settle_s)


def fishing_summary_ending(ending: str, reason: str) -> str:
    if ending == "已停止":
        return ending
    if reason in ("快捷栏已无食物", "快捷栏未配置食物"):
        return "因缺少食物停止"
    if reason.startswith(("进食", "连续误开食物背包", "退出食物背包", "当前状态无法进食")):
        return "进食异常安全停止"
    if reason.startswith("页面被阻挡"):
        return "界面异常安全停止"
    return ending


def _fishing_policy(
    vision: FishingVisionProtocol, detector: DialogueDetectorProtocol | None,
    adapter: ForegroundInputProtocol | None, mode: FishingModeConfig | None, strategy: str,
) -> ToolIdlePolicy:
    return ToolIdlePolicy(
        is_idle=_fv.make_idle_hud_ready_fn(vision),
        active=lambda img: _fv.is_cast_line_active(vision, img) or (
            vision.rod_action_ready and vision.is_fishing_rod_active(img)
        ),
        dialogue=(lambda img: detector.detect(img) is not None) if detector else None,
        release_controls=adapter.release if adapter else _noop,
        label=mode.mode_label if mode else "钓鱼", strategy=strategy,
    )


def _perform_fishing_eat(
    runtime: RuntimeProtocol,
    food_vision: FoodVisionProtocol,
    frame: Frame,
    fishing_vision: FishingVisionProtocol,
    dialogue_detector: DialogueDetectorProtocol | None,
    *,
    toast_check: Callable[[Frame], bool] | None = None,
    mode: FishingModeConfig | None = None,
    cast_strategy_key: str = "",
    adapter: ForegroundInputProtocol | None = None,
    eat_metrics: FishingEatMetrics | None = None,
) -> tuple[bool, int, Frame, str]:
    return recover_stamina(
        runtime, food_vision, frame,
        _fishing_policy(fishing_vision, dialogue_detector, adapter, mode, cast_strategy_key),
        eat_metrics or FishingEatMetrics(), toast_check,
    )


def ensure_stamina(
    runtime: RuntimeProtocol,
    adapter: ForegroundInputProtocol,
    food_vision: FoodVisionProtocol,
    frame: Frame,
    *,
    auto_eat: bool,
    mode: FishingModeConfig,
    cast_strategy_key: str = "",
    eat_metrics: FishingEatMetrics | None = None,
    fishing_vision: FishingVisionProtocol,
    dialogue_detector: DialogueDetectorProtocol | None = None,
) -> EnsureStaminaOutcome:
    """Ensure character is not at 0 hunger, returning a typed stamina outcome."""
    service = StaminaService(runtime, food_vision, auto_eat=auto_eat, metrics=eat_metrics)
    return service.ensure(frame, policy=_fishing_policy(
        fishing_vision, dialogue_detector, adapter, mode, cast_strategy_key,
    ))


@dataclass(frozen=True)
class FallbackEatRecovered:
    eaten: int
    next_recoveries: int


@dataclass(frozen=True)
class FallbackEatUnconfirmed:
    eaten: int
    next_recoveries: int
    stop_reason: str


@dataclass(frozen=True)
class FallbackEatBlocked:
    next_recoveries: int
    stop_reason: str


@dataclass(frozen=True)
class FallbackEatStopped:
    next_recoveries: int


FallbackEatOutcome = (
    FallbackEatRecovered
    | FallbackEatUnconfirmed
    | FallbackEatBlocked
    | FallbackEatStopped
)


def try_fallback_eat(
    runtime: RuntimeProtocol,
    food_vision: FoodVisionProtocol,
    ref_frame: Frame,
    *,
    auto_eat: bool,
    exhausted_recoveries: int,
    reason: str,
    mode: FishingModeConfig,
    cast_strategy_key: str = "",
    eat_metrics: FishingEatMetrics | None = None,
    fishing_vision: FishingVisionProtocol,
    adapter: ForegroundInputProtocol | None = None,
    dialogue_detector: DialogueDetectorProtocol | None = None,
) -> FallbackEatOutcome:
    service = StaminaService(runtime, food_vision, auto_eat=auto_eat, metrics=eat_metrics)
    result = service.fallback_eat(
        ref_frame, attempts=exhausted_recoveries,
        policy=_fishing_policy(fishing_vision, dialogue_detector, adapter, mode, cast_strategy_key),
        prepare=lambda img: _fv.retract_if_line_still_active(
            runtime, adapter, fishing_vision, img, retract_fn=_fv.retract_cast_and_wait,
        ),
    )
    next_count = exhausted_recoveries + int(auto_eat and exhausted_recoveries < MAX_EAT_ATTEMPTS)
    if isinstance(result, StaminaStopped):
        return FallbackEatStopped(next_count)
    if isinstance(result, StaminaReady):
        return FallbackEatRecovered(result.eats_added, next_count)
    if isinstance(result, StaminaBlocked) and result.failure != EatFailure.LIMIT:
        return FallbackEatUnconfirmed(0, next_count, result.stop_reason)
    return FallbackEatBlocked(exhausted_recoveries, result.stop_reason)


def make_overlay_dismisser(
    runtime: RuntimeProtocol,
) -> Callable[[Frame], bool]:
    """Build a single-arg overlay dismisser for `NetworkReconnectGuard` and `run_reel_loop`."""
    return lambda img: _fv.dismiss_fishing_blocking_popup(runtime, img)[0]


def check_network_guard(
    network_guard: NetworkReconnectGuard,
    runtime: RuntimeProtocol,
    frame: Frame,
    vision: FishingVisionProtocol,
    adapter: ForegroundInputProtocol,
    *,
    require_visual_hint: bool = True,
    dismiss_overlay_fn: Callable[[Frame], bool] | None = None,
) -> NetworkRecoveryOutcome:
    """Run `network_guard.check_and_recover` with the standard fishing overlay dismisser."""
    overlay_fn = (
        dismiss_overlay_fn
        if dismiss_overlay_fn is not None
        else make_overlay_dismisser(runtime)
    )
    return network_guard.check_and_recover(
        runtime,
        frame,
        fishing_vision=vision,
        adapter=adapter,
        require_visual_hint=require_visual_hint,
        dismiss_overlay_fn=overlay_fn,
    )


def make_reel_network_checker(
    runtime: RuntimeProtocol,
    adapter: ForegroundInputProtocol,
    vision: FishingVisionProtocol,
    network_guard: NetworkReconnectGuard | None,
    *,
    on_fatal: Callable[[str], None] | None = None,
    dismiss_overlay_fn: Callable[[Frame], bool] | None = None,
) -> Callable[[Frame], ReelNetworkStatus | None] | None:
    """Build the `check_network_disconnect` callback passed to `run_reel_loop`."""
    if network_guard is None:
        return None
    overlay_fn = (
        dismiss_overlay_fn
        if dismiss_overlay_fn is not None
        else make_overlay_dismisser(runtime)
    )

    def _check(img: Frame) -> ReelNetworkStatus | None:
        net_res = check_network_guard(
            network_guard,
            runtime,
            img,
            vision,
            adapter,
            require_visual_hint=True,
            dismiss_overlay_fn=overlay_fn,
        )
        match net_res:
            case NetworkFatal(message=msg):
                if on_fatal is not None:
                    on_fatal(msg)
                return "failed"
            case NetworkRecovered():
                return "recovered"
            case NetworkStopped():
                return "stopped"
            case NetworkOk():
                return None
            case _ as unreachable:
                assert_never(unreachable)

    return _check


@dataclass(frozen=True)
class CastConfirmed:
    frame: Frame


@dataclass(frozen=True)
class CastConfirmStamina:
    frame: Frame


@dataclass(frozen=True)
class CastUnconfirmed:
    frame: Frame


@dataclass(frozen=True)
class CastConfirmStopped:
    pass


CastConfirmOutcome = (
    CastConfirmed | CastConfirmStamina | CastUnconfirmed | CastConfirmStopped
)


def confirm_cast_entered(
    runtime: RuntimeProtocol,
    vision: FishingVisionProtocol,
    *,
    initial_frame: Frame | None = None,
    timeout_s: float = 2.2,
    poll_s: float = 0.05,
    food_vision: FoodVisionProtocol | None = None,
) -> CastConfirmOutcome:
    """Confirm that a cast entered the fishing state (bottom-right Tab disappears)."""
    if runtime.stopped:
        return CastConfirmStopped()
    if not vision.tool_tab_ready:
        check_frame = initial_frame if initial_frame is not None else runtime.capture()
        if runtime.stopped:
            return CastConfirmStopped()
        poll_passive_frame(runtime, check_frame)
        return CastConfirmed(frame=check_frame)
    cast_confirm_deadline = task_time.monotonic() + timeout_s
    while task_time.monotonic() < cast_confirm_deadline and not runtime.stopped:
        runtime.sleep(poll_s)
        check_frame = runtime.capture()
        if runtime.stopped:
            return CastConfirmStopped()
        poll_passive_frame(runtime, check_frame)
        if not vision.is_tool_visible(check_frame):
            skip_stamina_ocr = False
            fv_ready = food_vision is not None and bool(getattr(food_vision, "ready", False))
            fv_toast_ready = food_vision is not None and bool(getattr(food_vision, "toast_ready", False))
            if fv_ready and fv_toast_ready:
                assert food_vision is not None
                st = food_vision.inspect(check_frame)
                toast_pill_fn = getattr(food_vision, "has_center_toast_pill", None)
                has_toast_pill = bool(toast_pill_fn(check_frame)) if callable(toast_pill_fn) else False
                stamina_alert = (
                    bool(st.hunger_zero)
                    or bool(getattr(st, "low_stamina_toast", False))
                    or has_toast_pill
                )
                if not stamina_alert and (
                    st.hud_visible
                    or (
                        getattr(vision, "rod_action_ready", False)
                        and vision.is_fishing_rod_active(check_frame)
                    )
                ):
                    skip_stamina_ocr = True
            if skip_stamina_ocr:
                return CastConfirmed(frame=check_frame)
            has_stamina_toast = (
                runtime.find_text(
                    NO_STAMINA_KEYWORDS, roi=CENTER_TOAST_ROI, frame=check_frame, ignore_case=True
                )
                is not None
            )
            if runtime.stopped:
                return CastConfirmStopped()
            if has_stamina_toast:
                return CastConfirmStamina(frame=check_frame)
            return CastConfirmed(frame=check_frame)
    if runtime.stopped:
        return CastConfirmStopped()
    check_frame = runtime.capture()
    if (
        runtime.find_text(
            NO_STAMINA_KEYWORDS, roi=CENTER_TOAST_ROI, frame=check_frame, ignore_case=True
        )
        is not None
    ):
        return CastConfirmStamina(frame=check_frame)
    return CastUnconfirmed(frame=check_frame)


@dataclass(frozen=True)
class BiteDetected:
    hit: BiteHit
    frame: Frame


@dataclass(frozen=True)
class BiteEarlyDialogue:
    frame: Frame


@dataclass(frozen=True)
class BiteTimeout:
    frame: Frame | None


@dataclass(frozen=True)
class BiteEscaped:
    frame: Frame | None


@dataclass(frozen=True)
class BiteNoKnock:
    """No hook-knock sound within the audio gate's silence window: cast missed the bite range."""

    frame: Frame | None
    silent_seconds: float


@dataclass(frozen=True)
class BiteCancelled:
    frame: Frame


@dataclass(frozen=True)
class BiteStamina:
    frame: Frame


@dataclass(frozen=True)
class BiteDurationReached:
    frame: Frame | None
    cast_cancelled: bool = False


@dataclass(frozen=True)
class BiteNetworkRecovered:
    frame: Frame | None


@dataclass(frozen=True)
class BiteNetworkFailed:
    message: str
    frame: Frame


@dataclass(frozen=True)
class BiteStopped:
    pass


BiteWaitOutcome = (
    BiteDetected
    | BiteEarlyDialogue
    | BiteTimeout
    | BiteEscaped
    | BiteNoKnock
    | BiteCancelled
    | BiteStamina
    | BiteDurationReached
    | BiteNetworkRecovered
    | BiteNetworkFailed
    | BiteStopped
)


def wait_for_bite(
    runtime: RuntimeProtocol,
    adapter: ForegroundInputProtocol,
    vision: FishingVisionProtocol,
    detector: DialogueDetectorProtocol,
    food_vision: FoodVisionProtocol,
    *,
    initial_frame: Frame | None,
    bite_timeout: float,
    bite_probe: BiteProbe | None = None,
    duration_expired_fn: Callable[[], bool] = _never_expired,
    network_guard: NetworkReconnectGuard | None = None,
    check_escape: Callable[[Frame, float, float], bool] = _never_escaped,
    reset_escape: Callable[[], None] = _noop,
    knock_gate: KnockGateProtocol | None = None,
) -> BiteWaitOutcome:
    """Wait for the golden hook bite icon while monitoring popups, network disconnects, and escape.

    `knock_gate` (inland pond only, see `fishing_audio.KnockGate`) adds an early
    "this cast is dead" outcome: after mouse release, if no hook-knock sound is
    heard for `knock_gate.silence_seconds`, return `BiteNoKnock` so the caller
    retracts and re-casts instead of waiting out the full bite timeout.  The
    gate never triggers a reel and leaves the vision-driven escape check
    untouched; `check_escape` still wins when both would retract.
    """
    bite_deadline = task_time.monotonic() + bite_timeout
    bite_start = task_time.monotonic()
    tab_return_streak = occluded_hud_streak = 0
    last_popup_check_at = last_net_check_at = bite_start
    frame = initial_frame
    dismiss_overlay = make_overlay_dismisser(runtime)

    def _map_network_outcome(
        outcome: NetworkRecoveryOutcome,
        current_frame: Frame,
    ) -> BiteWaitOutcome | None:
        match outcome:
            case NetworkFatal(message=msg):
                return BiteNetworkFailed(message=msg, frame=current_frame)
            case NetworkStopped():
                return BiteStopped()
            case NetworkRecovered(frame=rec_frame):
                return BiteNetworkRecovered(frame=rec_frame)
            case NetworkOk():
                return None
            case _ as unreachable:
                assert_never(unreachable)

    knock_gate_was_available = False
    knock_gate_warned = False
    knock_protect_logged = False
    while task_time.monotonic() < bite_deadline and not runtime.stopped:
        if duration_expired_fn():
            return BiteStopped() if runtime.stopped else BiteDurationReached(frame=frame)
        frame = runtime.capture()
        now_b = task_time.monotonic()
        if network_guard is not None and (now_b - last_net_check_at) >= 1.0:
            last_net_check_at = now_b
            net_res = check_network_guard(
                network_guard, runtime, frame, vision, adapter, dismiss_overlay_fn=dismiss_overlay,
            )
            early_net = _map_network_outcome(net_res, frame)
            if early_net is not None:
                return early_net

        hit = vision.detect_bite(frame) if bite_probe is None else bite_probe.detect(vision, frame, now_b)
        if hit is not None:
            if debug_hud.is_active():
                cc_v = float(getattr(hit, "cc_score", 0.0) or 0.0)
                sq_v = float(getattr(hit, "sq_score", 0.0) or 0.0)
                sc_v = float(getattr(hit, "scale", 1.0) or 1.0)
                debug_hud.update_fishing(
                    phase="bite_detected",
                    phase_label="检测到咬钩",
                    detail=f"咬钩命中 (cc={cc_v:.2f}, sq={sq_v:.2f}, scale={sc_v:.2f})",
                    bite={
                        "elapsed_s": max(0.0, now_b - bite_start),
                        "timeout_s": bite_timeout,
                        "cc_score": cc_v,
                        "sq_score": sq_v,
                        "scale": sc_v,
                        "hit": True,
                        "fish_present": True,
                    },
                    force=True,
                )
            return BiteStopped() if runtime.stopped else BiteDetected(hit=hit, frame=frame)
        if detector.detect(frame) is not None:
            return BiteStopped() if runtime.stopped else BiteEarlyDialogue(frame=frame)

        # Safe point: the left mouse button is free while waiting for a bite.
        clicked = poll_passive_frame(runtime, frame)
        if runtime.stopped:
            return BiteStopped()
        if clicked:
            # The accept click already slept post_delay; start the next tick from a
            # fresh frame so a bite that appeared meanwhile is not missed.
            continue

        if (now_b - last_popup_check_at) >= 1.2:
            last_popup_check_at = now_b
            popup_hit = _fv.has_fishing_blocking_popup_cue(frame)
            rod_occluded = False
            if (
                not popup_hit
                and vision.rod_action_ready
                and not _fv.is_idle_hud(vision, frame)
                and not _fv.is_cast_line_active(vision, frame)
            ):
                occluded_hud_streak += 1
                rod_occluded = occluded_hud_streak >= 2
            else:
                occluded_hud_streak = 0
            if popup_hit or rod_occluded:
                cleared, after_pop = _fv.dismiss_fishing_blocking_popup(runtime, frame)
                occluded_hud_streak = 0
                if cleared:
                    tab_return_streak = 0
                    reset_escape()
                    frame = after_pop
                    continue
                last_popup_check_at = now_b + 3.8

        if vision.tool_tab_ready and (now_b - bite_start) >= 1.8:
            if vision.is_tool_visible(frame):
                tab_return_streak += 1
                if tab_return_streak >= 3:
                    if network_guard is not None:
                        tab_net = check_network_guard(
                            network_guard,
                            runtime,
                            frame,
                            vision,
                            adapter,
                            dismiss_overlay_fn=dismiss_overlay,
                        )
                        early_tab = _map_network_outcome(tab_net, frame)
                        if early_tab is not None:
                            return early_tab
                    if vision.rod_action_ready and not vision.is_fishing_rod_equipped(frame):
                        cleared_tab, _ = _fv.dismiss_fishing_blocking_popup(runtime, frame)
                        if cleared_tab:
                            tab_return_streak = occluded_hud_streak = 0
                            continue
                    cancelled_by_stamina = (
                        is_zero_hunger(food_vision, frame)
                        or runtime.find_text(
                            NO_STAMINA_KEYWORDS, roi=CENTER_TOAST_ROI, frame=frame, ignore_case=True
                        )
                        is not None
                    )
                    if runtime.stopped:
                        return BiteStopped()
                    if duration_expired_fn():
                        return BiteDurationReached(frame=frame, cast_cancelled=True)
                    if cancelled_by_stamina:
                        return BiteStamina(frame=frame)
                    return BiteCancelled(frame=frame)
            else:
                tab_return_streak = 0

        knock_silent: float | None = None
        knock_protects_visual = False
        if knock_gate is not None:
            if knock_gate.available:
                knock_gate_was_available = True
                knock_silent = knock_gate.silent_seconds()
                knock_count = knock_gate.knocks()
                if knock_count > 0 and knock_silent < knock_gate.silence_seconds:
                    knock_protects_visual = True
                    if not knock_protect_logged:
                        knock_protect_logged = True
                        runtime.log(
                            f"已检测到碰钩声（{knock_count} 次），暂停视觉鱼影游走提前收竿，继续等咬钩。",
                            detail=True,
                        )
            elif not knock_gate_warned:
                knock_gate_warned = True
                runtime.log(
                    "碰钩声检测在等待中失效（音频采集中断或长时间没有音频信号），"
                    "本竿回退为纯视觉等待。"
                    if knock_gate_was_available
                    else "碰钩声检测当前不可用（音频采集未运行、系统静音或没有音频信号），"
                    "本竿按纯视觉流程等待。",
                    detail=True,
                )

        if check_escape is not None and not knock_protects_visual and check_escape(frame, now_b, bite_start):
            if debug_hud.is_active():
                debug_hud.update_fishing(
                    phase="retreating",
                    phase_label="丢失鱼影回退",
                    detail="落点附近鱼影已游走，提前收竿重寻",
                    clear_timer=True,
                    fish_shadow={"state": "retreating", "retreat_reason": "鱼影游走"},
                    force=True,
                )
            if runtime.stopped:
                return BiteStopped()
            if duration_expired_fn():
                return BiteDurationReached(frame=frame)
            return BiteEscaped(frame=frame)

        if (
            knock_gate is not None
            and knock_silent is not None
            and knock_silent >= knock_gate.silence_seconds
        ):
            # Audio gate: this cast landed outside the bite range; retract early.
            silent = knock_silent
            if debug_hud.is_active():
                debug_hud.update_fishing(
                    phase="knock_timeout",
                    phase_label="无碰钩声",
                    detail=f"已 {silent:.1f}s 未听到碰钩声，收竿重抛",
                    clear_timer=True,
                    fish_shadow={"state": "retreating", "retreat_reason": "无碰钩声"},
                    force=True,
                )
            if runtime.stopped:
                return BiteStopped()
            if duration_expired_fn():
                return BiteDurationReached(frame=frame)
            return BiteNoKnock(frame=frame, silent_seconds=silent)

        if debug_hud.is_active():
            debug_hud.update_fishing(
                phase="waiting_bite",
                phase_label="等待咬钩中",
                detail="监控咬钩图标与落点鱼影中",
                timer_label="等咬钩超时",
                elapsed_s=max(0.0, now_b - bite_start),
                timeout_s=bite_timeout,
                bite={
                    "elapsed_s": max(0.0, now_b - bite_start),
                    "timeout_s": bite_timeout,
                    "tab_streak": tab_return_streak,
                    "hit": False,
                },
            )
        runtime.sleep(0.06)

    if runtime.stopped:
        return BiteStopped()
    if duration_expired_fn():
        return BiteDurationReached(frame=frame)
    if debug_hud.is_active():
        debug_hud.update_fishing(
            phase="bite_timeout",
            phase_label="等咬钩超时",
            detail=f"等待 {bite_timeout:.0f}s 未咬钩，收竿重寻",
            clear_timer=True,
            fish_shadow={"state": "retreating", "retreat_reason": "等咬钩超时"},
            force=True,
        )
    return BiteTimeout(frame=frame)


@dataclass(frozen=True)
class CastReelPolicy:
    unconfirmed_cast_log_fmt: str
    escaped_retract_log_fmt: str
    incomplete_reel_log_fmt: str
    red_line_bounds: tuple[int, int, int, int]


@dataclass(frozen=True)
class CastCaught:
    name: str | None = None
    rarity: str | None = None
    badge_bgr: tuple[int, int, int] | None = None
    is_radiant: bool = False
    is_new: bool = False
    stopped: bool = False
    timing: CatchTiming | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class CastMiss:
    frame: Frame | None = None
    stopped: bool = False
    after_bite: bool = field(default=False, compare=False)
    cause: str = field(default="", compare=False)


@dataclass(frozen=True)
class CastEscaped:
    frame: Frame | None = None


@dataclass(frozen=True)
class CastStamina:
    frame: Frame | None


@dataclass(frozen=True)
class CastDurationReached:
    pass


@dataclass(frozen=True)
class CastNetworkRecovered:
    frame: Frame | None = None


@dataclass(frozen=True)
class CastNetworkFailed:
    message: str
    frame: Frame | None = None


@dataclass(frozen=True)
class CastStopped:
    pass


SettleCatchOutcome = CastCaught | CastMiss

CastReelOutcome = (
    CastCaught
    | CastMiss
    | CastEscaped
    | CastStamina
    | CastDurationReached
    | CastNetworkRecovered
    | CastNetworkFailed
    | CastStopped
)


def settle_catch_outcome(
    runtime: RuntimeProtocol,
    vision: FishingVisionProtocol,
    detector: DialogueDetectorProtocol,
    *,
    reel_outcome: str,
    cast_idx: int,
    red_pauses: int,
    record_harvest: bool,
    detect_radiant: bool = False,
    dialogue_frame: Frame | None = None,
    toast_frames: Sequence[Frame] = (),
    new_catch_log_suffix: str = "",
    screenshot_dir: Path | None = None,
    mask_screenshot_uid: bool = True,
    mask_phone_uid: bool = False,
    incomplete_reel_log_fmt: str | None = None,
) -> SettleCatchOutcome:
    """Settle a completed reel (`new_catch` / `caught` / incomplete) without mutating harvest counters."""
    started = trace_now()
    if reel_outcome == "new_catch":
        catch_rarity, catch_badge_bgr = _fv.inspect_catch_toast_rarity(
            toast_frames, horizontal_scale=_fv.runtime_horizontal_scale(runtime),
        )
        catch_info = _fv.finish_catch_dialogue(
            runtime,
            vision,
            detector.detect,
            dialogue_frame=dialogue_frame,
            toast_frames=toast_frames,
            recognize_name=record_harvest,
            detect_radiant=detect_radiant,
            screenshot_dir=screenshot_dir,
            mask_screenshot_uid=mask_screenshot_uid,
            mask_phone_uid=mask_phone_uid,
        )
        caught_name, caught_radiant = catch_info.name, catch_info.is_radiant
        # Radiant individuals of already-collected species also use the cream catch dialogue;
        # require an explicit first-time cue before counting a radiant catch as a new encyclopedia entry.
        caught_is_new = (not caught_radiant) or bool(catch_info.has_new_cue)
        name_tag = f"「{caught_name}」" if caught_name else ""
        radiant_tag = "【焕彩】" if caught_radiant else ""
        kind_label = "新图鉴/渔获气泡" if caught_is_new else "焕彩渔获气泡"
        runtime.log(
            f"第 {cast_idx} 竿触发{kind_label}{name_tag}{radiant_tag}（红线控线 {red_pauses} 次）{new_catch_log_suffix}。",
            detail=True,
        )
        return CastCaught(
            name=caught_name,
            rarity=catch_rarity,
            badge_bgr=catch_badge_bgr,
            is_radiant=caught_radiant,
            is_new=caught_is_new,
            timing=confirmed(started),
            stopped=bool(runtime.stopped),
        )

    if reel_outcome == "caught":
        catch_rarity, catch_badge_bgr = _fv.inspect_catch_toast_rarity(
            toast_frames, horizontal_scale=_fv.runtime_horizontal_scale(runtime),
        )
        caught_name, caught_radiant = None, False
        if record_harvest or screenshot_dir is not None or detect_radiant:
            if not toast_frames:
                runtime.sleep(0.25)
            catch_info = _fv.recognize_catch_info(
                runtime,
                toast_frames=toast_frames,
                live_fallback=not bool(toast_frames),
                screenshot_dir=screenshot_dir,
                mask_screenshot_uid=mask_screenshot_uid,
                mask_phone_uid=mask_phone_uid,
            )
            caught_name = catch_info.name if record_harvest else None
            caught_radiant = catch_info.is_radiant
        name_tag = f"（{caught_name}）" if caught_name else ""
        radiant_tag = "【焕彩】" if caught_radiant else ""
        runtime.log(
            f"第 {cast_idx} 竿成功收竿{name_tag}{radiant_tag}（红线控线 {red_pauses} 次）。",
            detail=True,
        )
        return CastCaught(
            name=caught_name,
            rarity=catch_rarity,
            badge_bgr=catch_badge_bgr,
            is_radiant=caught_radiant,
            is_new=False,
            timing=confirmed(started),
            stopped=bool(runtime.stopped),
        )

    if reel_outcome == "line_snapped":
        runtime.log(
            f"第 {cast_idx} 竿已回到空闲界面，宽限期内未检测到渔获气泡，按断线跑鱼处理。",
            detail=True,
        )
    elif incomplete_reel_log_fmt is not None:
        runtime.log(
            incomplete_reel_log_fmt.format(cast_idx=cast_idx, reel_outcome=reel_outcome),
            detail=True,
        )
    cause = "line_snapped" if reel_outcome == "line_snapped" else "reel_incomplete"
    return CastMiss(stopped=bool(runtime.stopped), after_bite=True, cause=cause)


def finish_cast_and_reel(
    runtime: RuntimeProtocol,
    adapter: ForegroundInputProtocol,
    vision: FishingVisionProtocol,
    detector: DialogueDetectorProtocol,
    food_vision: FoodVisionProtocol,
    *,
    policy: CastReelPolicy,
    bite_probe: BiteProbe | None = None,
    bite_timeout: float,
    reel_timeout: float,
    record_harvest: bool,
    cast_idx: int,
    detect_radiant: bool = False,
    detect_reticle: Callable[[Frame], CastReticle | None] | None = None,
    duration_expired_fn: Callable[[], bool] = _never_expired,
    screenshot_dir: Path | None = None,
    mask_screenshot_uid: bool = True,
    mask_phone_uid: bool = False,
    network_guard: NetworkReconnectGuard | None = None,
    check_escape: Callable[[Frame, float, float], bool] = _never_escaped,
    reset_escape: Callable[[], None] = _noop,
    require_catch_evidence: bool = False,
    knock_gate: KnockGateProtocol | None = None,
) -> CastReelOutcome:
    """Confirm cast, wait for bite, reel in with red-line guard, and settle catch dialogue/OCR."""
    with timed("cast"):
        confirm = confirm_cast_entered(runtime, vision, food_vision=food_vision)
    if isinstance(confirm, CastConfirmStopped):
        return CastStopped()
    if isinstance(confirm, CastConfirmStamina):
        return CastStamina(frame=confirm.frame)
    if isinstance(confirm, CastUnconfirmed):
        runtime.log(policy.unconfirmed_cast_log_fmt.format(cast_idx=cast_idx), detail=True)
        runtime.sleep(0.45)
        return CastMiss(cause="cast_unconfirmed")

    with timed("bite_wait"):
        bite_res = wait_for_bite(
            runtime,
            adapter,
            vision,
            detector,
            food_vision,
            initial_frame=confirm.frame,
            bite_probe=bite_probe,
            bite_timeout=bite_timeout,
            duration_expired_fn=duration_expired_fn,
            network_guard=network_guard,
            check_escape=check_escape,
            reset_escape=reset_escape,
            knock_gate=knock_gate,
        )
    if bite_probe is not None and not isinstance(bite_res, BiteDetected):
        runtime.log(bite_probe.summary(cast_idx, type(bite_res).__name__), detail=True)
    if isinstance(bite_res, BiteStopped):
        return CastStopped()
    if isinstance(bite_res, BiteNetworkFailed):
        return CastNetworkFailed(message=bite_res.message, frame=bite_res.frame)
    if isinstance(bite_res, BiteNetworkRecovered):
        return CastNetworkRecovered(frame=bite_res.frame)
    if isinstance(bite_res, BiteStamina):
        return CastStamina(frame=bite_res.frame)
    if isinstance(bite_res, BiteCancelled):
        return CastMiss(cause="bite_cancelled")
    if isinstance(bite_res, BiteDurationReached):
        if not bite_res.cast_cancelled:
            with timed("retract"):
                _fv.retract_cast_and_wait(runtime, adapter, vision)
        return CastDurationReached()
    if isinstance(bite_res, BiteNoKnock):
        runtime.log(
            f"第 {cast_idx} 竿入水后 {bite_res.silent_seconds:.1f}s 未听到碰钩声，判定未抛到鱼旁，收竿重抛。",
            detail=True,
        )
        idle_frame: Frame | None = None
        with timed("retract"):
            retracted_ok = _fv.retract_cast_and_wait(runtime, adapter, vision)
        if retracted_ok and not runtime.stopped:
            captured = runtime.capture()
            if _fv.is_idle_hud(vision, captured):
                idle_frame = captured
        return CastMiss(frame=idle_frame, cause="no_knock")

    if isinstance(bite_res, (BiteEscaped, BiteTimeout)):
        escaped_retract = isinstance(bite_res, BiteEscaped)
        runtime.log(
            policy.escaped_retract_log_fmt.format(cast_idx=cast_idx)
            if escaped_retract
            else f"第 {cast_idx} 竿等待 {bite_timeout:.0f}s 未咬钩，收竿重寻。",
            detail=True,
        )
        idle_frame: Frame | None = None
        with timed("retract"):
            retracted_ok = _fv.retract_cast_and_wait(runtime, adapter, vision)
        if retracted_ok and not runtime.stopped:
            captured = runtime.capture()
            if _fv.is_idle_hud(vision, captured):
                idle_frame = captured
        return CastEscaped(frame=idle_frame) if escaped_retract else CastMiss(frame=idle_frame, cause="bite_timeout")

    reel_outcome: str
    red_pauses = 0
    dialogue_catch_frame: Frame | None = None
    toast_catch_frames: Sequence[Frame] = ()
    network_error = ""

    if isinstance(bite_res, BiteEarlyDialogue):
        reel_outcome = "new_catch"
        dialogue_catch_frame = bite_res.frame
    else:
        bite_hit = bite_res.hit
        runtime.log(
            f"第 {cast_idx} 竿检测到咬钩图标（scale={bite_hit.scale:.2f}），自动收线。",
            detail=True,
        )
        dismiss_overlay = make_overlay_dismisser(runtime)

        def _on_fatal(msg: str) -> None:
            nonlocal network_error
            network_error = msg

        with timed("reel"):
            reel_result = _fv.run_reel_loop(
                adapter,
                vision,
                capture_frame=runtime.capture,
                sleep_fn=runtime.sleep,
                is_stopped=lambda: runtime.stopped,
                now_fn=task_time.monotonic,
                detect_dialogue=detector.detect,
                detect_reticle=detect_reticle,
                reel_timeout=reel_timeout,
                allow_background=False,
                red_line_bounds=policy.red_line_bounds,
                dismiss_blocking_popup=dismiss_overlay,
                check_network_disconnect=make_reel_network_checker(
                    runtime,
                    adapter,
                    vision,
                    network_guard,
                    on_fatal=_on_fatal,
                    dismiss_overlay_fn=dismiss_overlay,
                ),
                require_catch_evidence=require_catch_evidence,
                horizontal_scale=_fv.runtime_horizontal_scale(runtime),
            )
        # Keep summary formatting and logging out of the hook-to-hold path.
        if bite_probe is not None:
            runtime.log(bite_probe.summary(cast_idx, type(bite_res).__name__, reel_result), detail=True)
        reel_outcome = reel_result.outcome
        red_pauses = reel_result.red_events
        if reel_result.dialogue_frame is not None:
            dialogue_catch_frame = reel_result.dialogue_frame
        toast_catch_frames = reel_result.catch_toast_frames

    if runtime.stopped or reel_outcome == "stopped":
        return CastStopped()
    if reel_outcome == "network_failed":
        return CastNetworkFailed(message=network_error)
    if reel_outcome == "network_recovered":
        return CastNetworkRecovered()

    with timed("settle"):
        # LMB has just been released; a safe point to approve a visit request
        # before catch OCR/dialogue work consumes the remaining popup lifetime.
        if not runtime.stopped and has_passive_frame_poll(runtime):
            settle_probe = runtime.capture()
            poll_passive_frame(runtime, settle_probe)
        return settle_catch_outcome(
            runtime,
            vision,
            detector,
            reel_outcome=reel_outcome,
            cast_idx=cast_idx,
            red_pauses=red_pauses,
            record_harvest=record_harvest,
            detect_radiant=detect_radiant,
            dialogue_frame=dialogue_catch_frame,
            toast_frames=toast_catch_frames,
            screenshot_dir=screenshot_dir,
            mask_screenshot_uid=mask_screenshot_uid,
            mask_phone_uid=mask_phone_uid,
            incomplete_reel_log_fmt=policy.incomplete_reel_log_fmt,
        )

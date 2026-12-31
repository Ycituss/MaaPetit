from __future__ import annotations

from collections.abc import Callable
from typing import Literal, assert_never
from obsyc.agent.shared.dialogue import DialogueDetector
from obsyc.agent.daily.runtime import Runtime
from obsyc.agent.fishing_shared import StaminaExhausted, check_network_guard
from obsyc.agent.fishing_vision import (
    CENTER_TOAST_ROI,
    MULTIPLAYER_VITALITY_EXHAUSTED_KEYWORDS,
    FishingVision,
    detect_incoming_call_popup,
    is_cast_line_active,
    is_map_overlay_frame,
    recover_unknown_fishing_overlay,
    retract_cast_and_wait,
)
from obsyc.agent.ui_overlays import dismiss_line_loss_reward
from obsyc.agent.visit_request import (
    VISIT_REQUEST_CHECK_INTERVAL_S,
    VISIT_REQUEST_CLICK_COOLDOWN_S,
    VISIT_REQUEST_CONFIRM_WINDOW_S,
    detect_visit_request,
    has_visit_whitelist,
    match_visit_whitelist,
    read_visit_request_nickname,
)
from obsyc.agent.stamina import FoodVision, dismiss_overeat_confirm
from obsyc.agent.task_control import task_time
from obsyc.agent.img_types import Frame
from obsyc.agent.inland_fishing_vision import SkipZone
from obsyc.agent.navigation.controller import ForegroundInput
from obsyc.agent.network_recovery import (
    NetworkFatal,
    NetworkOk,
    NetworkReconnectGuard,
    NetworkRecovered,
    NetworkStopped,
)
from .settings import PATROL_TICK_S, VITALITY_OCR_INTERVAL_S, VITALITY_PILL_OCR_COOLDOWN_S, _INLAND_MODE_CONFIG
from .state import _SessionCounters, _PatrolPopupState
from .patrol import JUMP_REJOIN_TIMEOUT_S, _ContinuousLinePatrol


def _dismiss_stuck_map_overlay(runtime: Runtime, frame: Frame) -> bool:
    """Close an accidentally lingering `M` world map safely: press `M` first, click close only if OCR re-confirms."""
    if not is_map_overlay_frame(frame):
        return False
    from obsyc.agent.navigation.beacon_nav import MAP_CLOSE_PT, VK_M, _is_map_open

    if not _is_map_open(runtime, frame):
        return False
    runtime.log("检测到 M 地图意外滞留（OCR 二次确认），优先按 M 键关闭恢复巡逻。", detail=True)
    runtime.press_key(VK_M, post_delay=0.38)
    if not runtime.stopped:
        after_m = runtime.capture()
        if after_m is not None and _is_map_open(runtime, after_m):
            runtime.click(MAP_CLOSE_PT[0], MAP_CLOSE_PT[1], post_delay=0.32)
    return True


def _is_blurred_rod_occluded(f_vision: FishingVision, frame: Frame) -> bool:
    """Detect translucent/blurred modals (e.g. monthly/season card) where Tab stays visible while the rod icon disappears."""
    return (
        bool(getattr(f_vision, "tool_tab_ready", False))
        and bool(getattr(f_vision, "rod_action_ready", False))
        and f_vision.is_tool_visible(frame)
        and not f_vision.is_fishing_rod_equipped(frame)
    )


def _reset_patrol_after_overlay(
    patrol: _ContinuousLinePatrol,
    popup_state: _PatrolPopupState,
) -> None:
    patrol.missing_ticks = 0
    patrol.dead_end_ticks = 0
    popup_state.consecutive_skip_ticks = 0
    popup_state.dialogue_recovery_failures = 0
    popup_state.blurred_rod_occluded_streak = 0
    popup_state.hidden_hud_miss_streak = 0
    popup_state.hidden_hud_diag_logged = False
    popup_state.retract_attempts = 0


def _handle_visit_request(
    runtime: Runtime,
    frame: Frame,
    state: _PatrolPopupState,
    *,
    auto_accept_visit: bool,
    visit_whitelist: str,
    now: float | None = None,
    before_click: Callable[[], None] | None = None,
) -> Literal["none", "ignored", "pending", "latched", "clicked", "stopped"]:
    """Detect a top-right planet visit request and approve whitelisted friends.

    Only called at safe capture points where the left mouse button is free;
    the continuous aim/reel loops do not poll. Detection is throttled to one
    check per second. Two fresh matching reads are required before any click.
    """
    if not auto_accept_visit or not has_visit_whitelist(visit_whitelist):
        return "none"
    if runtime.stopped:
        return "stopped"
    if now is None:
        now = task_time.monotonic()
    if (now - state.last_visit_request_check_at) < VISIT_REQUEST_CHECK_INTERVAL_S:
        return "none"
    state.last_visit_request_check_at = now
    request = detect_visit_request(frame)
    if request is None:
        state.visit_request_nickname = ""
        state.visit_request_seen_at = -999.0
        state.visit_request_clicked_name = ""
        return "none"
    nickname = read_visit_request_nickname(frame, request)
    whitelisted = bool(nickname) and match_visit_whitelist(nickname, visit_whitelist)
    if not whitelisted:
        state.visit_request_nickname = ""
        state.visit_request_seen_at = -999.0
        if nickname:
            # A readable non-whitelisted request replaced the previous one.
            state.visit_request_clicked_name = ""
        return "ignored"
    # One approval per popup: ignore the same nickname until the popup goes away
    # (nothing is shown) or a readable different request replaces it.
    if nickname == state.visit_request_clicked_name:
        return "latched"
    same_request = (
        nickname == state.visit_request_nickname
        and (now - state.visit_request_seen_at) <= VISIT_REQUEST_CONFIRM_WINDOW_S
    )
    if not same_request:
        state.visit_request_nickname = nickname
        state.visit_request_seen_at = now
        return "pending"
    # Keep the confirmation fresh while the request stays on screen.
    state.visit_request_seen_at = now
    if (now - state.visit_request_last_click_at) < VISIT_REQUEST_CLICK_COOLDOWN_S:
        return "pending"
    if before_click is not None:
        before_click()
    state.visit_request_last_click_at = now
    state.visit_request_clicked_name = nickname
    state.visit_request_nickname = ""
    state.visit_request_seen_at = -999.0
    runtime.log("检测到白名单好友的拜访星球申请，按住 Alt 点击同意。")
    runtime.click(
        request.accept_point[0], request.accept_point[1],
        post_delay=0.45, hold_alt=True,
    )
    if runtime.stopped:
        return "stopped"
    return "clicked"


def _clear_line_loss_popup(runtime: Runtime, f_vision: FishingVision) -> bool:
    """One fresh check outside the social cooldown, never a blind click on a lost line."""
    from .. import inland_lake_fishing as action

    if runtime.stopped:
        return False
    fresh = runtime.capture()
    if fresh is None or runtime.stopped:
        return False
    if action.has_fishing_blocking_popup_cue(fresh):
        cleared, latest = action.dismiss_fishing_blocking_popup(
            runtime, fresh, defer_monthly_card_with_skip=True, ignore_cooldown=True,
        )
    else:
        cleared, latest = dismiss_line_loss_reward(runtime, fresh)
    if not cleared or runtime.stopped or latest is None or action.has_fishing_blocking_popup_cue(latest):
        return False
    # Do not reset an exhausted line search while another layer still covers the HUD.
    if f_vision.tool_tab_ready or f_vision.rod_action_ready:
        if not action.is_idle_hud(f_vision, latest) or action._is_blurred_rod_occluded(f_vision, latest):
            runtime.log("弹窗处理后尚未确认钓鱼界面恢复，保留丢线保护。", detail=True)
            return False
    return True


def _recover_stuck_hidden_hud(
    runtime: Runtime,
    adapter: ForegroundInput,
    patrol: _ContinuousLinePatrol,
    frame: Frame,
    *,
    f_vision: FishingVision,
    net_guard: NetworkReconnectGuard,
    counters: _SessionCounters,
    skip_zones: list[SkipZone],
    state: _PatrolPopupState,
    include_blurred_occlusion: bool = False,
) -> tuple[
    Literal["continue", "stopped", "rod_equip_failed", "network_disconnected", "overlay_blocked"],
    Frame,
]:
    """Run force-OCR network check + full-screen unknown-overlay recovery, converging to `overlay_blocked` on failure."""
    from .. import inland_lake_fishing as action

    state.hidden_hud_diag_logged = True
    fallback_net = net_guard.check_and_recover(
        runtime,
        frame,
        fishing_vision=f_vision,
        adapter=adapter,
        force_ocr=True,
        dismiss_overlay_fn=lambda img: bool(
            action.dismiss_fishing_blocking_popup(
                runtime, img, defer_monthly_card_with_skip=True
            )[0]
        ),
    )
    match fallback_net:
        case NetworkFatal(message=msg):
            counters.stop_reason = msg
            counters.telemetry_stop_reason = "network_disconnected"
            return ("network_disconnected", frame)
        case NetworkStopped():
            counters.stop_reason = "手动停止"
            return ("stopped", frame)
        case NetworkRecovered() | NetworkOk() if runtime.stopped:
            counters.stop_reason = "手动停止"
            return ("stopped", frame)
        case NetworkRecovered():
            if not action.ensure_fishing_rod_equipped(runtime, adapter, f_vision):
                return ("rod_equip_failed", frame)
            patrol.restore_pitch_quick(runtime, adapter)
            _reset_patrol_after_overlay(patrol, state)
            skip_zones.clear()
            return ("continue", frame)
        case NetworkOk():
            pass
        case _ as unreachable:
            assert_never(unreachable)
    if callable(getattr(runtime, "diagnostic", None)):
        runtime.diagnostic("inland_hidden_hud_stuck", "主界面工具栏持续被未知界面遮挡")
    jump = getattr(patrol, "jump", None)
    recovered = recover_unknown_fishing_overlay(
        runtime,
        frame,
        is_blocked=lambda img: (
            ((jump is not None and jump.recovering) or not is_cast_line_active(f_vision, img))
            and (
                not action.is_idle_hud(f_vision, img)
                or (include_blurred_occlusion and action._is_blurred_rod_occluded(f_vision, img))
            )
        ),
    )
    if runtime.stopped:
        counters.stop_reason = "手动停止"
        return ("stopped", frame)
    if not recovered:
        counters.stop_reason = "页面被阻挡,无法继续运行"
        counters.telemetry_stop_reason = "overlay_blocked"
        runtime.log(counters.stop_reason)
        return ("overlay_blocked", frame)
    patrol.restore_pitch_quick(runtime, adapter)
    _reset_patrol_after_overlay(patrol, state)
    runtime.log("界面已恢复，继续鱼塘巡逻。", detail=True)
    after_rec = runtime.capture()
    return ("continue", after_rec if after_rec is not None else frame)


def _clear_startup_blocking_popup(
    runtime: Runtime,
    f_vision: FishingVision,
    *,
    allow_blurred_rod_hint: bool = False,
) -> bool:
    """Clear incoming calls, stuck map, or daily card/guide popups before startup scan or rod-equip retry."""
    from .. import inland_lake_fishing as action

    if runtime.stopped or not callable(getattr(runtime, "capture", None)):
        return False
    init_frame = runtime.capture()
    if init_frame is None:
        return False
    cleared_any = False

    call_xy = detect_incoming_call_popup(init_frame)
    if call_xy is not None and not runtime.stopped:
        runtime.log("寻线前检测到友邻来电，挂断后重新获取游戏画面。")
        runtime.click(call_xy[0], call_xy[1], post_delay=0.45, hold_alt=True)
        if runtime.stopped:
            return True
        cleared_any = True
        nxt = runtime.capture()
        if nxt is not None:
            init_frame = nxt

    if _dismiss_stuck_map_overlay(runtime, init_frame):
        if runtime.stopped:
            return True
        cleared_any = True
        nxt = runtime.capture()
        if nxt is not None:
            init_frame = nxt

    hud_checkable = bool(getattr(f_vision, "tool_tab_ready", False)) or bool(
        getattr(f_vision, "rod_action_ready", False)
    )
    blurred_hint = allow_blurred_rod_hint and action._is_blurred_rod_occluded(f_vision, init_frame)
    if (
        action.has_fishing_blocking_popup_cue(init_frame)
        or (hud_checkable and not action.is_idle_hud(f_vision, init_frame))
        or blurred_hint
    ):
        cleared, refreshed = action.dismiss_fishing_blocking_popup(
            runtime, init_frame, defer_monthly_card_with_skip=True
        )
        latest = refreshed if refreshed is not None else init_frame
        if runtime.stopped:
            return True
        if cleared:
            return True
        still_blocked = hud_checkable and (
            not action.is_idle_hud(f_vision, latest)
            or (allow_blurred_rod_hint and action._is_blurred_rod_occluded(f_vision, latest))
        )
        if still_blocked and not is_cast_line_active(f_vision, latest):
            recovered = recover_unknown_fishing_overlay(
                runtime,
                latest,
                is_blocked=lambda img: (
                    not is_cast_line_active(f_vision, img)
                    and (
                        not action.is_idle_hud(f_vision, img)
                        or (allow_blurred_rod_hint and action._is_blurred_rod_occluded(f_vision, img))
                    )
                ),
            )
            if recovered:
                return True
    return cleared_any


def _guard_patrol_frame(
    runtime: Runtime,
    adapter: ForegroundInput,
    patrol: _ContinuousLinePatrol,
    frame: Frame,
    *,
    f_vision: FishingVision,
    fd_vision: FoodVision,
    detector: DialogueDetector,
    net_guard: NetworkReconnectGuard,
    counters: _SessionCounters,
    skip_zones: list[SkipZone],
    auto_eat: bool,
    popup_state: _PatrolPopupState | None = None,
    cast_strategy_key: str = "",
    auto_accept_visit: bool = False,
    visit_whitelist: str = "",
) -> tuple[
    Literal["ok", "continue", "stop", "stopped", "rod_equip_failed", "network_disconnected", "overlay_blocked"],
    Frame,
]:
    """Handle network reconnect, dialogue/popups, vitality limit, and stamina checks on one patrol frame."""
    from .. import inland_lake_fishing as action

    state = popup_state if popup_state is not None else _PatrolPopupState()

    net_res = check_network_guard(net_guard, runtime, frame, f_vision, adapter)
    match net_res:
        case NetworkOk():
            pass
        case NetworkRecovered():
            patrol.stop_walk(adapter)
            if not action.ensure_fishing_rod_equipped(runtime, adapter, f_vision):
                return ("rod_equip_failed", frame)
            patrol.restore_pitch_quick(runtime, adapter)
            _reset_patrol_after_overlay(patrol, state)
            skip_zones.clear()
            return ("continue", frame)
        case NetworkFatal(message=msg):
            counters.stop_reason = msg
            counters.telemetry_stop_reason = "network_disconnected"
            return ("network_disconnected", frame)
        case NetworkStopped():
            counters.stop_reason = "手动停止"
            return ("stopped", frame)
        case _ as unreachable:
            assert_never(unreachable)

    now = action.task_time.monotonic()
    hud_checkable = f_vision.tool_tab_ready or f_vision.rod_action_ready
    d_hit = detector.detect(frame)
    if d_hit is not None:
        patrol.stop_walk(adapter)
        patrol.sync_sprint(runtime, adapter, frame, now, want=False)
        if d_hit.kind == "choice" and dismiss_overeat_confirm(runtime, frame):
            _reset_patrol_after_overlay(patrol, state)
            refreshed = runtime.capture()
            return ("continue", refreshed if refreshed is not None else frame)
        state.consecutive_skip_ticks += 1
        if state.consecutive_skip_ticks >= 3 and state.consecutive_skip_ticks % 3 == 0:
            # Throttled every 3rd skip tick: if repeated skip keys didn't clear the overlay
            # (e.g. warm-colored monthly/season card modal falsely matching DialogueDetector),
            # attempt full blocking-popup dismissal instead of looping the skip key forever.
            cleared_d, after_d = action.dismiss_fishing_blocking_popup(
                runtime, frame, defer_monthly_card_with_skip=True
            )
            after_frame = after_d if after_d is not None else frame
            if runtime.stopped:
                counters.stop_reason = "手动停止"
                return ("stopped", after_frame)
            if cleared_d:
                _reset_patrol_after_overlay(patrol, state)
                patrol.restore_pitch_quick(runtime, adapter)
                return ("continue", after_frame)
            if (
                state.consecutive_skip_ticks >= 6
                and state.consecutive_skip_ticks % 6 == 0
                and hud_checkable
                and (
                    not action.is_idle_hud(f_vision, after_frame)
                    or action._is_blurred_rod_occluded(f_vision, after_frame)
                )
                and not is_cast_line_active(f_vision, after_frame)
            ):
                if state.dialogue_recovery_failures >= 1:
                    # 2nd consecutive full-screen recovery failure (12 skip ticks with HUD still
                    # blocked): run force-OCR network check + final recovery and converge to
                    # `overlay_blocked` so unrecoverable risky modals never loop `skip` forever.
                    return _recover_stuck_hidden_hud(
                        runtime,
                        adapter,
                        patrol,
                        after_frame,
                        f_vision=f_vision,
                        net_guard=net_guard,
                        counters=counters,
                        skip_zones=skip_zones,
                        state=state,
                        include_blurred_occlusion=True,
                    )
                recovered_d = recover_unknown_fishing_overlay(
                    runtime,
                    after_frame,
                    is_blocked=lambda img: (
                        not is_cast_line_active(f_vision, img)
                        and (
                            not action.is_idle_hud(f_vision, img)
                            or action._is_blurred_rod_occluded(f_vision, img)
                        )
                    ),
                )
                if runtime.stopped:
                    counters.stop_reason = "手动停止"
                    return ("stopped", after_frame)
                if recovered_d:
                    _reset_patrol_after_overlay(patrol, state)
                    patrol.restore_pitch_quick(runtime, adapter)
                    runtime.log("界面已恢复，继续鱼塘巡逻。", detail=True)
                    refreshed = runtime.capture()
                    return ("continue", refreshed if refreshed is not None else after_frame)
                state.dialogue_recovery_failures += 1
        runtime.press_key("skip", post_delay=0.45)
        refreshed = runtime.capture()
        return ("continue", refreshed if refreshed is not None else frame)
    state.consecutive_skip_ticks = 0
    state.dialogue_recovery_failures = 0

    # Auto-approve whitelisted planet visit requests (top-right cream capsule, ~20s).
    # Checked before the incoming-call capsule below so a visit request is never mistaken
    # for a call and hung up. Only enabled on the pond task via the visit whitelist option.
    if auto_accept_visit and has_visit_whitelist(visit_whitelist):
        def _before_visit_click() -> None:
            patrol.stop_walk(adapter)
            patrol.sync_sprint(runtime, adapter, frame, now, want=False)

        visit_status = _handle_visit_request(
            runtime, frame, state,
            auto_accept_visit=auto_accept_visit, visit_whitelist=visit_whitelist,
            now=now, before_click=_before_visit_click,
        )
        if visit_status == "stopped":
            counters.stop_reason = "手动停止"
            return ("stopped", frame)
        if visit_status == "clicked":
            patrol.restore_pitch_quick(runtime, adapter)
            _reset_patrol_after_overlay(patrol, state)
            refreshed = runtime.capture()
            return ("continue", refreshed if refreshed is not None else frame)

    # Auto-dismiss top-right incoming friend-call capsule (1.5s throttled, <0.1ms OpenCV).
    if (now - state.last_incoming_call_check_at) >= 1.5:
        state.last_incoming_call_check_at = now
        call_xy = detect_incoming_call_popup(frame)
        if call_xy is not None:
            patrol.stop_walk(adapter)
            patrol.sync_sprint(runtime, adapter, frame, now, want=False)
            runtime.log("检测到右上角「友邻来电」弹窗，自动按住 Alt 点击挂断恢复巡逻。")
            runtime.click(call_xy[0], call_xy[1], post_delay=0.45, hold_alt=True)
            if runtime.stopped:
                counters.stop_reason = "手动停止"
                return ("stopped", frame)
            patrol.restore_pitch_quick(runtime, adapter)
            _reset_patrol_after_overlay(patrol, state)
            refreshed = runtime.capture()
            return ("continue", refreshed if refreshed is not None else frame)

    # Guard against blocking popups (06:00 monthly/season card, stacked guide, reward, friend
    # summary, overeat confirm) or lingering cast line BEFORE checking hunger HUD / white line.
    popup_hint = now >= state.next_social_popup_check_at and action.has_fishing_blocking_popup_cue(frame)
    if action._is_blurred_rod_occluded(f_vision, frame):
        state.blurred_rod_occluded_streak += 1
    else:
        state.blurred_rod_occluded_streak = 0
    blurred_modal_hint = state.blurred_rod_occluded_streak >= 4

    hud_hidden = hud_checkable and not action.is_idle_hud(f_vision, frame)
    # Jumping can hide Tab and shift the rod into the active slot. No cast has
    # been issued since takeoff, so wait for the idle HUD before trusting it.
    jump = getattr(patrol, "jump", None)
    if (
        hud_hidden and not popup_hint and jump is not None and jump.recovering
        and now - jump.throttle.last_jump_at < JUMP_REJOIN_TIMEOUT_S
    ):
        runtime.sleep(PATROL_TICK_S)
        return ("continue", frame)

    if hud_hidden or popup_hint or blurred_modal_hint:
        patrol.sync_sprint(runtime, adapter, frame, now, want=False)
        patrol.stop_walk(adapter)
        runtime.sleep(0.22)
        if runtime.stopped:
            counters.stop_reason = "手动停止"
            return ("stopped", frame)
        rechk = runtime.capture()
        if rechk is None:
            return ("continue", frame)
        if _dismiss_stuck_map_overlay(runtime, rechk):
            _reset_patrol_after_overlay(patrol, state)
            return ("continue", rechk)
        if detector.detect(rechk) is not None:
            return ("continue", rechk)
        rechk_popup = now >= state.next_social_popup_check_at and action.has_fishing_blocking_popup_cue(rechk)
        if (hud_checkable and not action.is_idle_hud(f_vision, rechk)) or rechk_popup or blurred_modal_hint:
            cleared, refreshed = action.dismiss_fishing_blocking_popup(
                runtime, rechk, defer_monthly_card_with_skip=True
            )
            if refreshed is not None:
                rechk = refreshed
            if runtime.stopped:
                counters.stop_reason = "手动停止"
                return ("stopped", rechk)
            if cleared:
                patrol.restore_pitch_quick(runtime, adapter)
                _reset_patrol_after_overlay(patrol, state)
                return ("continue", rechk)
            if popup_hint or rechk_popup:
                state.next_social_popup_check_at = action.task_time.monotonic() + 5.0

            if not hud_checkable or action.is_idle_hud(f_vision, rechk):
                # Translucent/blurred modal (e.g. stacked Skip guide over monthly/season card)
                # where Tab stays visible while the rod icon disappears: try bounded full-screen
                # recovery without false-aborting if the player simply unequipped the rod.
                if (
                    hud_checkable
                    and blurred_modal_hint
                    and action._is_blurred_rod_occluded(f_vision, rechk)
                    and now >= state.next_blurred_recovery_at
                ):
                    recovered_blur = recover_unknown_fishing_overlay(
                        runtime,
                        rechk,
                        is_blocked=lambda img: (
                            not is_cast_line_active(f_vision, img)
                            and (
                                not action.is_idle_hud(f_vision, img)
                                or action._is_blurred_rod_occluded(f_vision, img)
                            )
                        ),
                    )
                    if runtime.stopped:
                        counters.stop_reason = "手动停止"
                        return ("stopped", rechk)
                    if recovered_blur:
                        patrol.restore_pitch_quick(runtime, adapter)
                        _reset_patrol_after_overlay(patrol, state)
                        runtime.log("界面已恢复，继续鱼塘巡逻。", detail=True)
                        after_rec = runtime.capture()
                        return ("continue", after_rec if after_rec is not None else rechk)
                    state.next_blurred_recovery_at = action.task_time.monotonic() + 8.0
                state.hidden_hud_miss_streak = 0
                state.hidden_hud_diag_logged = False
                state.blurred_rod_occluded_streak = 0
                counters.hud_recheck_false_stops += 1
                frame = rechk
            elif (jump is not None and jump.recovering) or not is_cast_line_active(f_vision, rechk):
                state.hidden_hud_miss_streak += 1
                if state.hidden_hud_miss_streak == 12 and not state.hidden_hud_diag_logged:
                    return _recover_stuck_hidden_hud(
                        runtime,
                        adapter,
                        patrol,
                        rechk,
                        f_vision=f_vision,
                        net_guard=net_guard,
                        counters=counters,
                        skip_zones=skip_zones,
                        state=state,
                    )
                runtime.sleep(0.25)
                return ("continue", rechk)
            else:
                state.hidden_hud_miss_streak = 0
                state.retract_attempts += 1
                runtime.log("检测到鱼线仍处于抛出状态，先自动收竿再继续巡逻。", detail=True)
                retracted = retract_cast_and_wait(
                    runtime, adapter, f_vision, timeout_s=2.6, retries=1
                )
                if retracted:
                    state.retract_attempts = 0
                elif state.retract_attempts >= 2:
                    runtime.sleep(1.2)
                    state.retract_attempts = 0
                return ("continue", rechk)
        else:
            state.retract_attempts = 0
            state.hidden_hud_miss_streak = 0
            state.hidden_hud_diag_logged = False
            state.blurred_rod_occluded_streak = 0
            counters.hud_recheck_false_stops += 1
            frame = rechk
    else:
        state.retract_attempts = 0
        state.hidden_hud_miss_streak = 0
        state.hidden_hud_diag_logged = False

    now_vitality = action.task_time.monotonic()
    toast_pill_fn = getattr(fd_vision, "has_center_toast_pill", None)
    pill_vitality_due = (
        callable(toast_pill_fn)
        and (now_vitality - state.last_vitality_ocr_at) >= VITALITY_PILL_OCR_COOLDOWN_S
        and bool(toast_pill_fn(frame))
    )
    if now_vitality >= state.next_vitality_check_at or pill_vitality_due:
        state.last_vitality_ocr_at = now_vitality
        state.next_vitality_check_at = now_vitality + VITALITY_OCR_INTERVAL_S
        if (
            runtime.find_text(
                MULTIPLAYER_VITALITY_EXHAUSTED_KEYWORDS,
                roi=CENTER_TOAST_ROI,
                frame=frame,
                ignore_case=True,
            )
            is not None
        ):
            counters.stop_reason = "联机生机值已耗尽"
            runtime.log("检测到「联机生机值已耗尽」提示，鱼塘自动钓鱼安全停止。")
            return ("stop", frame)

    stam = action.ensure_stamina(
        runtime,
        adapter,
        fd_vision,
        frame,
        auto_eat=auto_eat,
        mode=_INLAND_MODE_CONFIG,
        cast_strategy_key=cast_strategy_key,
        eat_metrics=counters.eat_metrics,
        fishing_vision=f_vision,
        dialogue_detector=detector,
    )
    if isinstance(stam, StaminaExhausted):
        patrol.stop_walk(adapter)
        if runtime.stopped:
            counters.stop_reason = "手动停止"
            return ("stopped", stam.frame)
        counters.stop_reason = stam.stop_reason
        return ("stop", frame)
    # 即使未消耗食物（例如取消过饱确认），ensure_stamina 也已释放前进键。
    if stam.released:
        patrol.walking = False
    counters.eats += stam.eats_added
    return ("ok", stam.frame)

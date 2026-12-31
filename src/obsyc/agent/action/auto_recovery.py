"""Position recovery: visit a friend or a specified Star Code, return home, and move off the arrival point."""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable
import sys
from statistics import median
from typing import Literal

import cv2
import numpy as np
from obsyc.custom_action import CustomAction

from obsyc.agent.action.movement_steps import MovementStep, parse_movement_steps, run_movement_steps
from obsyc.agent.client_config import parse_custom_param
from obsyc.agent.daily.runtime import FULL_ROI, OCRHit, Runtime
from obsyc.agent.game_view import scales_of
from obsyc.agent.img_types import Frame
from obsyc.agent.layers.l1.runtime_adapter import RuntimeOps
from obsyc.agent.navigation.controller import relative_camera
from obsyc.agent.registration import agent_action
from obsyc.agent.shared.phone import APPS_ROI, phone_apps
from obsyc.agent.star_visit import match, normalize_code, return_home_icon, visit_by_star_code
from obsyc.agent.mac.controller import MacController
from obsyc.agent.claim_assist import load_resource_bgr
from obsyc.agent.task_control import task_time
from obsyc.agent.zh_text import normalize_zh_ocr
from obsyc.agent.visit_status import (
    has_visit_skip_prompt as _has_visit_skip_prompt,
    visit_rejection as _visit_rejection,
    visit_status_text as _visit_status_text,
)

# Coordinates in normalized 1280x720 game frames.
_FRIEND_APP_LABEL = "友呼"
_FRIEND_ICON_OFFSET_Y = 48
_FRIENDS_TAB_ROI = (227, 10, 216, 69)
_ENTRY_UI_ROI = (118, 10, 367, 556)  # the tab and the apps of the phone in one look
_FRIEND_INTERACT_ROI = (1035, 628, 223, 67)
_VISIT_PLANET_ROI = (1015, 280, 260, 340)
_VISIT_REQUEST_SENT = "访问请求已发出"
_VISIT_RESULT_TIMEOUT_S = 90.0
_VISIT_WARNING_INTERVAL_S = 0.30
_VISIT_WARNING_CLEAR_CHECKS = 14
_HOME_DIALOG_ROI = (388, 180, 504, 310)
_HOME_DIALOG_CONFIRM_ROI = (645, 420, 215, 60)
_HOME_BUTTON_TIMEOUT_S = 20.0
_HOME_DIALOG_TIMEOUT_S = 8.0
_HOME_LOAD_TIMEOUT_S = 30.0
_HOME_POLL_INTERVAL_S = 0.35
_HOME_READY_FRAMES = 2
_HOME_READY_SETTLE_S = 1.0
_DEFAULT_HOME_MOVEMENTS = (("backward", 2.0), ("right", 0.7), ("backward", 2.5), ("right", 2.0))
# Baseline without the "挚友" banner. It occupies 50px at the top of some lists,
# leaving only five full cards before the separate "好友申请" footer.
_FRIEND_CARD_CENTERS_Y = (135, 229, 323, 417, 511, 605)
_FRIEND_BANNER_HEIGHT = 50
_FRIEND_CARD_CLICK_X = 200
_FRIEND_CARD_TEXT_X = 115
_FRIEND_CARD_TEXT_WIDTH = 246
_FRIEND_CARD_HALF_HEIGHT = 39
_FRIEND_PITCH = _FRIEND_CARD_CENTERS_Y[1] - _FRIEND_CARD_CENTERS_Y[0]
_FRIEND_LIST_ROI = (_FRIEND_CARD_TEXT_X, 96, _FRIEND_CARD_TEXT_WIDTH, 548)
_MAX_FRIEND_SCROLLS = 120
_MAX_VISIT_ATTEMPTS = 30


def _no_deadline() -> bool:
    return False


def _read_labels(runtime: Runtime, roi: tuple[int, int, int, int], *, frame=None) -> list[tuple[str, OCRHit]]:
    if frame is None:
        frame = runtime.capture()
    return [
        ("".join(normalize_zh_ocr(hit.text).split()), hit)
        for hit in runtime.ocr(roi=roi, frame=frame)
        if _hit_in_roi(hit, roi)
    ]


def _hit_in_roi(hit: OCRHit, roi: tuple[int, int, int, int]) -> bool:
    x, y, w, h = roi
    cx, cy = hit.center
    return x <= cx < x + w and y <= cy < y + h


def open_recovery_friend_list(runtime: Runtime, *, expired: Callable[[], bool] = _no_deadline) -> bool:
    if expired() or runtime.stopped:
        return False
    frame = runtime.capture()
    labels = _read_labels(runtime, _ENTRY_UI_ROI, frame=frame)
    if expired() or runtime.stopped:
        return False
    if any(label == "星空好友" and _hit_in_roi(hit, _FRIENDS_TAB_ROI) for label, hit in labels):
        runtime.log("自动复位：友呼已打开，直接继续。")
        return True

    def read_before(_image: Frame, roi: tuple[int, int, int, int], **_: float) -> list[OCRHit]:
        return [hit for _, hit in labels if _hit_in_roi(hit, roi)]

    scales = scales_of(runtime)
    apps = phone_apps(frame, scales, read_before)
    phone_open = bool(apps)
    if not phone_open:
        if not runtime.ui.is_main_hud(frame=frame) or expired() or runtime.stopped:
            if not expired() and not runtime.stopped:
                runtime.log("自动复位：未确认当前界面可打开手机，未按 Esc。")
            return False
        if not runtime.press_key("Esc", post_delay=0.65):
            if not expired() and not runtime.stopped:
                runtime.log("自动复位：未能按 Esc 打开手机菜单。")
            return False

    for attempt in range(6):
        if expired() or runtime.stopped:
            return False
        if attempt > 0 or not phone_open:
            apps = phone_apps(runtime.capture(), scales, RuntimeOps(runtime).read)
        if expired() or runtime.stopped:
            return False
        if (entry := apps.get(_FRIEND_APP_LABEL)) is not None:
            x, icon_y = entry[0], entry[1] - _FRIEND_ICON_OFFSET_Y
            if icon_y >= APPS_ROI[1]:
                if runtime.click(x, icon_y, post_delay=0.65) and not runtime.stopped:
                    runtime.log("自动复位：已点击手机菜单中的友呼图标。")
                    return True
                if not expired() and not runtime.stopped:
                    runtime.log("自动复位：点击友呼图标失败。")
                return False
        if attempt < 5:
            runtime.sleep(0.4)

    if not expired() and not runtime.stopped:
        runtime.log("自动复位：未能确认手机菜单中的唯一友呼入口，未执行点击。")
    return False


def _click_friend_ui_label(
    runtime: Runtime, label: str, roi: tuple[int, int, int, int], *, post_delay: float = 0.65,
    expired: Callable[[], bool] = _no_deadline,
) -> bool:
    """Locate a unique, exact label before clicking; wait for the page to settle."""
    for attempt in range(6):
        if expired() or runtime.stopped:
            return False
        hits = [hit for text, hit in _read_labels(runtime, roi) if text == label]
        if expired() or runtime.stopped:
            return False
        if len(hits) == 1:
            clicked = runtime.click(*hits[0].center, post_delay=post_delay)
            if expired() or runtime.stopped:
                return False
            verb = "已点击" if clicked else "未能点击"
            runtime.log(f"自动复位：{verb}「{label}」。")
            return clicked
        if attempt < 5:
            runtime.sleep(0.4)
    if not expired() and not runtime.stopped:
        runtime.log(f"自动复位：未识别到唯一的「{label}」，停止本次操作。")
    return False


def _wait_for_visit_result(
    runtime: Runtime, *, expired: Callable[[], bool] = _no_deadline,
) -> tuple[Literal["arrived", "rejected", "timeout", "stopped"], str | None]:
    deadline = task_time.monotonic() + _VISIT_RESULT_TIMEOUT_S
    request_logged = False
    while not expired() and not runtime.stopped:
        labels = _read_labels(runtime, FULL_ROI)
        if expired() or runtime.stopped:
            break
        text = _visit_status_text(labels)
        rejection = _visit_rejection(text)
        if rejection is not None:
            return "rejected", rejection
        if _has_visit_skip_prompt(labels):
            return "arrived", None
        if not request_logged and _VISIT_REQUEST_SENT in text:
            request_logged = True
            runtime.log("自动复位：访问请求已发出，正在等待回应或到达提示。")
        remaining = deadline - task_time.monotonic()
        if remaining <= 0:
            return "timeout", None
        runtime.sleep(min(remaining, _VISIT_WARNING_INTERVAL_S))
    return "stopped", None


def _wait_for_visit_rejection_to_clear(runtime: Runtime, *, expired: Callable[[], bool] = _no_deadline) -> bool:
    for _ in range(_VISIT_WARNING_CLEAR_CHECKS):
        if expired() or runtime.stopped:
            return False
        runtime.sleep(_VISIT_WARNING_INTERVAL_S)
        if expired() or runtime.stopped:
            return False
        rejected = _visit_rejection(_visit_status_text(_read_labels(runtime, FULL_ROI)))
        if expired() or runtime.stopped:
            return False
        if rejected is None:
            return True
    return False


def _visitor_tab_active(frame: Frame) -> bool:
    # Both titles remain visible. Compare the gold backgrounds in the two
    # normalized tab interiors, away from their rounded corners.
    strip = cv2.cvtColor(frame[25:55, 66:412, :3], cv2.COLOR_BGR2HSV)
    gold = cv2.inRange(strip, np.array([12, 80, 130], np.uint8), np.array([42, 255, 255], np.uint8)) > 0
    return bool(gold[:, :144].mean() > 0.55 and gold[:, -144:].mean() < 0.20)


def _is_friend_banner(label: str, y: int) -> bool:
    # The list OCR crop truncates the beginning of "挚友将在友呼列表中置顶显示".
    return 90 <= y <= 122 and ("友呼列表" in label or "置顶显示" in label)


def _friend_page(
    runtime: Runtime, expired: Callable[[], bool], *, entering: bool = False,
) -> list[tuple[str, int]]:
    """Retry only on entry. Never switch tabs during a scroll or a visit."""
    visitors = retries = 0
    polls = 8 if entering else 1
    for poll in range(polls):
        if expired() or runtime.stopped:
            return []
        if poll:
            runtime.sleep(0.25)
            if expired() or runtime.stopped:
                return []
        frame = runtime.capture()
        tabs = [hit for label, hit in _read_labels(runtime, _FRIENDS_TAB_ROI, frame=frame) if label == "星空好友"]
        if expired() or runtime.stopped:
            return []
        if len(tabs) != 1:
            visitors = 0
            continue
        if _visitor_tab_active(frame):
            visitors += 1
            if visitors == 2 and retries < 2 and poll + 1 < polls:
                runtime.log("自动复位：仍在「星空过客」，重试切换「星空好友」。")
                if expired() or runtime.stopped or not runtime.click(*tabs[0].center, post_delay=0.65):
                    return []
                retries += 1
                visitors = 0
            continue
        visitors = 0
        labels = _read_labels(runtime, _FRIEND_LIST_ROI, frame=frame)
        if expired() or runtime.stopped:
            return []
        rows = [(label, hit.center[1]) for label, hit in labels if label and "好友申请" not in label]
        if any(not _is_friend_banner(label, y) for label, y in rows):
            return rows
    return []


def _page_shift(before: list[tuple[str, int]], after: list[tuple[str, int]]) -> int | None:
    # Only unique labels can anchor an overlap. Status labels like “在线” may
    # repeat in many rows. Don't infer movement from the requested swipe length.
    def unique(page: list[tuple[str, int]]) -> dict[str, int]:
        counts = Counter(label for label, _ in page)
        return {label: y for label, y in page if counts[label] == 1 and not _is_friend_banner(label, y)}

    old, new = unique(before), unique(after)
    deltas = [old[key] - new[key] for key in old.keys() & new.keys()]
    if not deltas:
        return None
    shift = round(median(deltas))
    if not -6 <= shift <= 4 * _FRIEND_PITCH + 10:
        return None
    if sum(abs(delta - shift) <= 6 for delta in deltas) * 2 <= len(deltas):
        return None
    return 0 if abs(shift) <= 6 else shift


def _scroll_friends(
    runtime: Runtime, before: list[tuple[str, int]], expired: Callable[[], bool], *, rewind: bool = False,
) -> tuple[list[tuple[str, int]], int] | None:
    # Keep half a page of overlap; end hold reduces inertial overscroll.
    if not before or expired() or runtime.stopped:
        return None
    start = 220 if rewind else 550
    end = start + (3 if rewind else -3) * _FRIEND_PITCH
    if not runtime.swipe(
        _FRIEND_CARD_CLICK_X, start, _FRIEND_CARD_CLICK_X, end,
        duration_ms=480, end_hold_ms=320, post_delay=0.35,
    ):
        return None
    previous = None
    for attempt in range(4):
        if expired() or runtime.stopped:
            return None
        if attempt:
            runtime.sleep(0.18)
        after = _friend_page(runtime, expired)
        if expired() or runtime.stopped:
            return None
        shift = _page_shift(after, before) if rewind else _page_shift(before, after)
        if shift is not None and previous is not None and abs(shift - previous) <= 4:
            return after, shift
        previous = shift
    return None


def _rewind_friends(runtime: Runtime, expired: Callable[[], bool]) -> int | None:
    """Return the first card center only after two stationary drags at the top."""
    still = 0
    for index in range(_MAX_FRIEND_SCROLLS):
        before = _friend_page(runtime, expired, entering=index == 0)
        if expired() or runtime.stopped:
            return None
        if not before:
            runtime.log("自动复位：未确认切到「星空好友」或未读到好友卡片，未发送拜访请求。")
            return None
        if index == 0:
            runtime.log("自动复位：正在将好友列表滚回顶部。")
        result = _scroll_friends(runtime, before, expired, rewind=True)
        if expired() or runtime.stopped:
            return None
        if result is None:
            runtime.log("自动复位：无法确认好友列表回顶，未发送拜访请求。")
            return None
        after, shift = result
        still = still + 1 if shift == 0 else 0
        if still == 2:
            first = _FRIEND_CARD_CENTERS_Y[0]
            if any(_is_friend_banner(label, y) for label, y in before + after):
                runtime.log("自动复位：检测到挚友置顶提示，从提示下方的第一张好友卡片开始。")
                return first + _FRIEND_BANNER_HEIGHT
            return first
    runtime.log("自动复位：达到回顶滚动上限，未发送拜访请求。")
    return None


def _click_friend_card(
    runtime: Runtime, center_y: int, *, expired: Callable[[], bool] = _no_deadline,
    page: list[tuple[str, int]] | None = None,
) -> bool:
    """Confirm the tab, row and (after scrolling) its expected text before clicking."""
    if expired() or runtime.stopped:
        return False
    frame = runtime.capture()
    tabs = [label for label, _ in _read_labels(runtime, _FRIENDS_TAB_ROI, frame=frame)]
    if expired() or runtime.stopped or tabs.count("星空好友") != 1 or _visitor_tab_active(frame):
        return False
    roi = (_FRIEND_CARD_TEXT_X, center_y - _FRIEND_CARD_HALF_HEIGHT,
           _FRIEND_CARD_TEXT_WIDTH, _FRIEND_CARD_HALF_HEIGHT * 2)
    texts = {label for label, hit in _read_labels(runtime, roi, frame=frame)
             if label and not _is_friend_banner(label, hit.center[1])}
    if expired() or runtime.stopped or not texts or any("好友申请" in label for label in texts):
        return False
    if page is not None and not any(label in texts and abs(y - center_y) < _FRIEND_CARD_HALF_HEIGHT
                                    for label, y in page):
        # Re-read the entire list rather than comparing two different OCR crop sizes.
        fresh = _friend_page(runtime, expired)
        if expired() or runtime.stopped or _page_shift(page, fresh) != 0:
            return False
        if not any(abs(y - center_y) <= 33 for _, y in fresh):
            return False

    return runtime.click(_FRIEND_CARD_CLICK_X, center_y, post_delay=0.65) and not runtime.stopped


def _selected_y(frame: Frame) -> int | None:
    """Find the light selected-card background, ignoring icons, text and the footer."""
    # Runtime.capture normalizes the game viewport to 1280x720.
    # Both white and cyan selection styles have a small yellow marker left of the portrait.
    marker = cv2.cvtColor(frame[96:644, 12:40, :3], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(marker, np.array([12, 90, 140], np.uint8), np.array([40, 255, 255], np.uint8))
    blobs = cv2.connectedComponentsWithStats(mask)[2][1:]
    rows = [96 + int(y) + int(h) // 2 for x, y, w, h, n in blobs
            if 6 <= w <= 24 and 11 <= h <= 30 and 55 <= n <= 480]
    if len(rows) == 1:
        return rows[0]
    if rows:
        return None
    area = frame[96:644, 130:325, :3]
    cream = (area.min(axis=2) > 135) & (area.mean(axis=2) > 170)
    cyan = (area[:, :, 0] > 145) & (area[:, :, 1] > 140) & (area[:, :, 2] > 72)
    light = (cream | cyan).mean(axis=1) > 0.48
    # Close small holes where dark lettering covers a scanline.
    mask = cv2.morphologyEx(light.astype(np.uint8).reshape(-1, 1), cv2.MORPH_CLOSE, np.ones((9, 1), np.uint8))
    edges = np.flatnonzero(np.diff(np.pad(mask[:, 0].astype(int), 1)))
    rows = [(int(a) + int(b)) // 2 + 96 for a, b in zip(edges[::2], edges[1::2]) if 46 <= b - a <= 102]
    return rows[0] if len(rows) == 1 else None


def _select_visible_friend(
    runtime: Runtime, center_y: int, page: list[tuple[str, int]] | None, expired: Callable[[], bool],
) -> int | None:
    # A successful controller click need not change the game selection. Retry
    # the card only, never the interaction or the actual visit request.
    if not 112 <= center_y <= _FRIEND_CARD_CENTERS_Y[-1] + 6:
        return None
    for _ in range(2):
        if not _click_friend_card(runtime, center_y, expired=expired, page=page):
            return None
        for poll in range(3):
            if poll:
                runtime.sleep(0.15)
            if expired() or runtime.stopped:
                return None
            selected = _selected_y(runtime.capture())
            if expired() or runtime.stopped:
                return None
            if selected is not None and abs(selected - center_y) <= _FRIEND_CARD_HALF_HEIGHT:
                return selected
    return None


def request_recovery_planet_visit(runtime: Runtime, *, expired: Callable[[], bool] = _no_deadline) -> bool:
    if not open_recovery_friend_list(runtime, expired=expired):
        return False
    if not _click_friend_ui_label(runtime, "星空好友", _FRIENDS_TAB_ROI, expired=expired):
        return False
    next_y = _rewind_friends(runtime, expired)
    if next_y is None:
        return False
    page = None
    scrolls = 0
    # Keep the next unvisited card's center in viewport coordinates. A partial
    # last page need not move by an integral number of rows.
    for index in range(_MAX_VISIT_ATTEMPTS):
        while next_y > _FRIEND_CARD_CENTERS_Y[-1] + 6:
            if expired() or runtime.stopped:
                return False
            if scrolls >= _MAX_FRIEND_SCROLLS:
                runtime.log("自动复位：已达到好友列表滚动上限，停止拜访。")
                return False
            before = _friend_page(runtime, expired)
            if page is not None and _page_shift(page, before) != 0:
                runtime.log("自动复位：好友列表位置已变化，停止拜访。")
                return False
            result_page = _scroll_friends(runtime, before, expired)
            if expired() or runtime.stopped:
                return False
            if result_page is None:
                runtime.log("自动复位：滚动失败或无法确认好友列表位置，停止拜访。")
                return False
            page, shift = result_page
            if not shift:
                runtime.log("自动复位：已尝试所有可见好友，列表已到底或未滚动。")
                return False
            scrolls += 1
            next_y -= shift
            # A visible previous selection is a second, independent anchor.
            previous = _selected_y(runtime.capture())
            if expired() or runtime.stopped:
                return False
            if previous is not None:
                if abs(previous + _FRIEND_PITCH - next_y) > 32:
                    runtime.log("自动复位：选中位置与滚动距离不符，停止拜访。")
                    return False
                next_y = previous + _FRIEND_PITCH
            runtime.log(f"自动复位：好友列表第 {scrolls} 次下翻，实测移动 {shift}px。")
        selected = _select_visible_friend(runtime, next_y, page, expired)
        if selected is None:
            if not expired() and not runtime.stopped:
                runtime.log("自动复位：无法确认下一个可见好友，停止本次操作。")
            return False
        runtime.log(f"自动复位：已确认选中第 {index + 1} 位好友，尝试拜访。")
        if not _click_friend_ui_label(runtime, "互动", _FRIEND_INTERACT_ROI, expired=expired):
            return False
        if not _click_friend_ui_label(runtime, "拜访星球", _VISIT_PLANET_ROI, post_delay=0.0, expired=expired):
            return False
        result, reason = _wait_for_visit_result(runtime, expired=expired)
        if result == "stopped" or expired() or runtime.stopped:
            return False
        if result == "arrived":
            if not runtime.press_key("Esc", post_delay=0.65) or runtime.stopped:
                if not expired() and not runtime.stopped:
                    runtime.log("自动复位：已确认拜访成功，但按 Esc 跳过失败。")
                return False
            runtime.log("自动复位：已确认拜访成功，已按 Esc 跳过。")
            return True
        if result == "timeout":
            runtime.log("自动复位：等待拜访结果超时，未确认到达，不重复发送拜访请求。")
            return False
        runtime.log(f"自动复位：拜访失败（{reason}）。")
        if index + 1 == _MAX_VISIT_ATTEMPTS:
            runtime.log("自动复位：已达到好友拜访次数上限，停止拜访。")
            return False
        if not _wait_for_visit_rejection_to_clear(runtime, expired=expired):
            if not expired() and not runtime.stopped:
                runtime.log("自动复位：拜访失败提示持续未消失，停止本次操作。")
            return False
        next_y = selected + _FRIEND_PITCH
    return False


def _find_home_button(runtime: Runtime) -> tuple[int, int] | None:
    return return_home_icon(runtime, runtime.capture())


def _find_home_confirmation(runtime: Runtime) -> tuple[int, int] | None:
    labels = _read_labels(runtime, _HOME_DIALOG_ROI)
    # Require the question and an exact Confirm button in the same frame.
    # Never act on a generic Confirm button in a different modal.
    if not _has_home_confirmation(labels):
        return None
    x, y, w, h = _HOME_DIALOG_CONFIRM_ROI
    matches = [hit.center for label, hit in labels if label == "确认"
               and x <= hit.center[0] < x + w and y <= hit.center[1] < y + h]
    return matches[0] if len(matches) == 1 else None


def _has_home_confirmation(labels: list[tuple[str, OCRHit]]) -> bool:
    return any(label.rstrip("?？") == "确认回家吗" for label, _ in labels)


def _click_return_step(
    runtime: Runtime,
    locate: Callable[[Runtime], tuple[int, int] | None],
    label: str,
    *,
    timeout: float,
    hold_alt: bool = False,
    expired: Callable[[], bool] = _no_deadline,
) -> bool:
    deadline = task_time.monotonic() + timeout
    while not expired() and not runtime.stopped:
        point = locate(runtime)
        if expired() or runtime.stopped:
            return False
        if point is not None:
            if runtime.click(*point, post_delay=0.65, hold_alt=hold_alt) and not runtime.stopped:
                return True
            if not expired() and not runtime.stopped:
                runtime.log(f"自动复位：未能点击「{label}」。")
            return False
        remaining = deadline - task_time.monotonic()
        if remaining <= 0:
            runtime.log(f"自动复位：等待「{label}」超时，未执行点击。")
            return False
        runtime.sleep(min(remaining, _HOME_POLL_INTERVAL_S))
    return False


def return_to_own_planet(runtime: Runtime, *, expired: Callable[[], bool] = _no_deadline) -> bool:
    if not _click_return_step(runtime, _find_home_button, "回家", timeout=_HOME_BUTTON_TIMEOUT_S, hold_alt=True, expired=expired):
        return False
    if not _click_return_step(runtime, _find_home_confirmation, "确认回家", timeout=_HOME_DIALOG_TIMEOUT_S, expired=expired):
        return False
    runtime.log("自动复位：已点击确认回家，等待加载完成。")
    return _wait_for_home_loaded(runtime, expired=expired)


def _mac_world_hud(frame: Frame) -> bool:
    """Require both opposite HUD corners when the main text detector misses."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if match(gray, "multiplayer_entry", (0, 0, 300, 155)) is None:
        return False
    template = load_resource_bgr("fishing/tool_tab.png")
    if template is None:
        return False
    tab = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
    return any(
        cv2.minMaxLoc(cv2.matchTemplate(
            gray[530:660, 1120:1280], cv2.resize(tab, None, fx=1., fy=sy), cv2.TM_CCOEFF_NORMED,
        ))[1] >= .85 for sy in (1., .90)
    )


def _wait_for_home_loaded(runtime: Runtime, *, expired: Callable[[], bool] = _no_deadline) -> bool:
    deadline = task_time.monotonic() + _HOME_LOAD_TIMEOUT_S
    ready_frames = 0
    ready_since: float | None = None
    last = ""
    while not expired() and not runtime.stopped and task_time.monotonic() < deadline:
        frame = runtime.capture()
        # The old planet has a main HUD too, while a loading screen can hide
        # the Return Home icon without restoring the playable HUD.
        if runtime.stopped:
            return False
        hud = frame is not None and runtime.ui.is_main_hud(frame=frame)
        fallback = frame is not None and not hud and isinstance(runtime.controller, MacController) and _mac_world_hud(frame)
        reason = "主界面文字已识别" if hud else "联机和 Tab 图标已识别"
        ready = hud or fallback
        if not ready:
            reason = "等待主界面文字或图标"
        elif not runtime.stopped and _has_home_confirmation(_read_labels(runtime, _HOME_DIALOG_ROI, frame=frame)):
            ready, reason = False, "仍有回家确认框"
        elif not runtime.stopped and return_home_icon(runtime, frame) is not None:
            ready, reason = False, "仍有回家入口"
        if expired() or runtime.stopped:
            return False
        if reason != last:
            runtime.log(f"自动复位：{reason}。")
            last = reason
        now = task_time.monotonic()
        remaining = deadline - now
        if remaining <= 0:
            break
        if not ready:
            ready_since = None
            ready_frames = 0
        else:
            if ready_since is None:
                ready_since = now
            ready_frames += 1
            if ready_frames >= _HOME_READY_FRAMES and now - ready_since >= _HOME_READY_SETTLE_S:
                runtime.log("自动复位：回家后的主界面已稳定。")
                return True
        runtime.sleep(min(remaining, _HOME_POLL_INTERVAL_S))
    if not expired() and not runtime.stopped:
        runtime.log("自动复位：未确认回家加载完成，停止任务。")
    return False


def _home_movements(params: dict[str, object]) -> tuple[MovementStep, ...]:
    enabled = params.get("custom_movement", True)
    if not isinstance(enabled, bool):
        raise ValueError("回家后自定义移动开关无效。")
    if not enabled:
        return ()
    return parse_movement_steps(params, default_steps=_DEFAULT_HOME_MOVEMENTS)


def _move_after_return(
    runtime: Runtime, steps: tuple[MovementStep, ...], *, expired: Callable[[], bool] = _no_deadline,
) -> bool:
    if not run_movement_steps(runtime, steps, expired=expired):
        if not expired() and not runtime.stopped:
            runtime.log("自动复位：回家后移动失败，停止任务。")
        return False
    runtime.log("自动复位：已完成回家后的移动。" if steps else "自动复位：已回家，留在落地点。")
    return True


def _face_coast(runtime: Runtime, expired: Callable[[], bool]) -> bool:
    # 离开码头后沿画面正前方再走一步，仅在钓鱼联动时调整站位和视角。
    if expired() or runtime.stopped or not runtime.hold_key("forward", 1.0):
        return False
    # 与海岸巡逻的 12 步环视一致，正向 3 步约为向右 90°。
    for _ in range(3):
        if expired() or runtime.stopped:
            return False
        if not relative_camera(runtime.controller, 240, 0):
            if not expired() and not runtime.stopped:
                runtime.log("自动复位：向右转动视角失败，停止任务。")
            return False
        runtime.sleep(0.06)
    if expired() or runtime.stopped:
        return False
    runtime.log("自动复位：已向前走 1 秒，视角右转约 90°。")
    return True


def parse_recovery_star_code(params: dict[str, object]) -> str | None:
    """Only an explicitly disabled or absent switch selects the friend list."""
    enabled = params.get("use_star_code", False)
    if not isinstance(enabled, bool):
        raise ValueError("使用指定星空码复位开关无效。")
    if not enabled:
        return None
    if sys.platform not in {"win32", "darwin"}:
        raise ValueError("使用指定星空码复位仅支持 Windows 和 macOS。")
    code = normalize_code(params.get("star_code"))
    if not code:
        raise ValueError("请填写有效的星空码，国际服请保留区服前缀。")
    return code


def recover_position(
    runtime: Runtime, *, expired: Callable[[], bool] = _no_deadline, for_fishing: bool = False,
    star_code: str | None = None,
) -> bool:
    arrived = (
        visit_by_star_code(runtime, star_code, expired=expired)
        if star_code is not None else request_recovery_planet_visit(runtime, expired=expired)
    )
    return (
        arrived
        and return_to_own_planet(runtime, expired=expired)
        and _move_after_return(runtime, _DEFAULT_HOME_MOVEMENTS, expired=expired)
        and (not for_fishing or _face_coast(runtime, expired))
    )


@agent_action("obsyc.auto_recovery")
class AutoRecoveryAction(CustomAction):
    def run(self, context, argv):
        from obsyc.agent.telemetry import record_task_metrics

        runtime = Runtime(context)
        try:
            params = parse_custom_param(getattr(argv, "custom_action_param", None), "自动复位参数")
            steps = _home_movements(params)
            code = parse_recovery_star_code(params)
        except ValueError as error:
            runtime.log(f"自动复位：{error}")
            record_task_metrics(for_fishing=False, step_count=0, failed_stage="invalid_params")
            return False

        step_count = len(steps)
        if code is not None:
            runtime.log("自动复位：正在使用指定星空码拜访。")
            arrived = visit_by_star_code(runtime, code)
        else:
            arrived = request_recovery_planet_visit(runtime)
        if not arrived or runtime.stopped:
            record_task_metrics(for_fishing=False, step_count=step_count, failed_stage="visit_request")
            return False
        if not return_to_own_planet(runtime):
            record_task_metrics(for_fishing=False, step_count=step_count, failed_stage="return_home")
            return False
        if not _move_after_return(runtime, steps):
            record_task_metrics(for_fishing=False, step_count=step_count, failed_stage="post_move")
            return False
        record_task_metrics(for_fishing=False, step_count=step_count, failed_stage="none")
        return True

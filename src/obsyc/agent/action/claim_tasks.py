"""Split, calibrated standalone daily UI claim tasks for 《星布谷地》(Petit Planet).

Every coordinate, ROI, and template in this module is calibrated from real
1280x720 launch-day 《星布谷地》 screenshots:
- `obsyc.claim_mail`: 手机(Esc) -> 底部栏飞件箱 -> 日常飞件 / 系统飞件 领取全部 (+可选删除已读)
- `obsyc.claim_events`: 手机(Esc) -> 活动中心 -> 树下七日七盏茶签到 + 其他活动安全领奖
- `obsyc.claim_bazaar_daily`: 街市导览 -> 每日交游 -> 领取可领的街乐果冻
"""
from __future__ import annotations

from collections.abc import Sequence
import ctypes
from ctypes import wintypes
import os
import time as wall_time
from typing import Protocol

import cv2
import numpy as np
from obsyc.custom_action import CustomAction

from obsyc.agent import video_annotations
from obsyc.agent.fishing_stats import detect_account_key
from obsyc.agent.img_types import Frame
from obsyc.agent.redeem_codes import (
    REDEEM_DEFINITE_TERMINAL_KEYWORDS,
    REDEEM_FALLBACK_TERMINAL_KEYWORDS,
    REDEEM_NON_TERMINAL_HINTS,
    classify_redeem_message,
    is_terminal_redeem_message,
    load_active_redeem_codes,
    load_done_redeem_codes,
    parse_redeem_codes,
    record_redeem_code_outcome,
    set_active_account_key,
)
from obsyc.agent.claim_assist import (
    ClaimOCRRuntime,
    ENCYCLOPEDIA_CAPSULE_ROI,
    ENCYCLOPEDIA_CATEGORY_HEADER_ROI,
    ENCYCLOPEDIA_CATEGORY_KEYWORDS,
    ENCYCLOPEDIA_HEADER_KEYWORDS,
    ENCYCLOPEDIA_HEADER_ROI,
    FOOTPRINTS_HEADER_KEYWORDS,
    FOOTPRINTS_HEADER_ROI,
    FOOTPRINTS_HUD_ENTRY_ROI,
    OCRHitLike,
    claim_encyclopedia_category_page,
    claim_encyclopedia_collection_value_page,
    claim_encyclopedia_main_page,
    claim_footprints_current_page,
    dismiss_reward_popup,
    is_encyclopedia_bar_expanded,
    is_encyclopedia_main_header,
    is_encyclopedia_value_header,
    load_resource_bgr,
)
from obsyc.agent.client_config import parse_custom_param
from obsyc.agent.daily.runtime import RESOURCE, Runtime
from obsyc.agent.zh_text import normalize_zh_ocr
from obsyc.agent.game_view import (
    click_hud,
    click_panel,
    horizontal_scale_of,
    panel_point,
    scales_of,
    search_roi,
)
from obsyc.agent.layers.l1.runtime_adapter import RuntimeOps
from obsyc.agent.registration import agent_action
from obsyc.agent.shared.phone import APPS_ROI as PHONE_APPS_ROI, DOCK_ROI as PHONE_DOCK_ROI, shows_phone
from obsyc.agent.shared.world_hud import shows_world
from obsyc.agent.task_control import task_time
from obsyc.agent.vision import anisotropic_scale


# Calibrated 1280x720 ROIs & fallback points.
PHONE_MAIL_FALLBACK = (368, 615)

CLOSE_X_ROI = (1150, 0, 130, 100)
CLOSE_X_FALLBACK = (1222, 40)

MAIL_TABS_ROI = (20, 55, 470, 75)
MAIL_DAILY_TAB_FALLBACK = (145, 92)
MAIL_SYS_TAB_FALLBACK = (335, 92)
MAIL_CLAIM_ALL_ROI = (210, 620, 240, 80)
MAIL_CLAIM_ALL_FALLBACK = (326, 661)
MAIL_DELETE_READ_ROI = (20, 620, 220, 80)
MAIL_DELETE_READ_FALLBACK = (125, 661)

EVENTS_HEADER_ROI = (30, 15, 240, 85)
EVENTS_PILLS_ROI = (25, 130, 250, 460)
EVENTS_CONTENT_ROI = (280, 100, 980, 600)
EVENTS_CAT_POINTS = ((75, 108), (152, 108))
# 树下七日七盏茶 01..07 card centers (calibrated from 1280x720 launch screenshot).
SEVEN_TEA_CARDS = (
    (826, 488),
    (945, 488),
    (1064, 488),
    (826, 628),
    (945, 628),
    (1064, 628),
    (1182, 558),
)

BAZAAR_CAP_ROI = (750, 15, 340, 65)
BAZAAR_CARDS_ROI = (160, 320, 960, 330)
BAZAAR_TAB_DAILY = (145, 215)

PHONE_SETTINGS_FALLBACK = (163, 615)
SETTINGS_HEADER_ROI = (40, 15, 200, 85)
SETTINGS_TOP_PILL_ROI = (485, 10, 315, 75)
SETTINGS_ACCOUNT_FALLBACK = (751, 44)
REDEEM_GO_ROI = (960, 180, 240, 90)
REDEEM_GO_FALLBACK = (1084, 220)
REDEEM_MODAL_TITLE_ROI = (480, 185, 320, 60)
REDEEM_INLINE_ERR_ROI = (450, 248, 380, 62)
REDEEM_INPUT_PT = (580, 322)
REDEEM_CLEAR_PT = (737, 319)
REDEEM_PASTE_PT = (793, 322)
REDEEM_SUBMIT_ROI = (520, 410, 240, 85)
REDEEM_SUBMIT_FALLBACK = (639, 449)
REDEEM_RESULT_TEXT_ROI = (410, 250, 460, 150)
REDEEM_CONFIRM_ROI = (520, 420, 240, 85)
REDEEM_CONFIRM_FALLBACK = (639, 458)
REDEEM_MODAL_CLOSE_PT = (859, 212)

MAIL_HEADER_KEYWORDS = ("飞件箱", "日常飞件", "系统飞件", "パフポスト")
EVENTS_HEADER_KEYWORDS = ("活动中心", "イベントセンター")
JA_CLAIM_ALL = ("一括受取", "すべて受け取る", "全て受け取る")
JA_EVENT_CLAIMS = (*JA_CLAIM_ALL, "受け取る", "報酬受取", "報酬を受け取る")
SAFE_CLAIM_KEYWORDS = ("一键领取", "全部领取", "领取全部", "领取奖励", "领奖", "签到", "领取")
FORBIDDEN_BUTTON_KEYWORDS = ("购买", "充值", "前往", "去完成", "解锁", "兑换", "抽取", "祈愿")


def _match_template_center(
    frame: Frame | None,
    template: Frame | None,
    roi: tuple[int, int, int, int],
    threshold: float = 0.78,
    *,
    scale_x: float = 1.0,
) -> tuple[int, int] | None:
    if frame is None or template is None or frame.ndim != 3:
        return None
    rx, ry, rw, rh = roi
    if rw <= 0 or rh <= 0 or frame.shape[0] < ry + rh or frame.shape[1] < rx + rw:
        return None
    if abs(scale_x - 1.0) > 1e-3:
        # Ultrawide squeezes glyphs horizontally, so the 1280x720 template must be
        # narrowed by the same factor before it can match the normalized frame.
        template = anisotropic_scale(template, scale_x=scale_x)
    crop = frame[ry : ry + rh, rx : rx + rw]
    th, tw = template.shape[:2]
    if crop.shape[0] < th or crop.shape[1] < tw:
        return None
    res = cv2.matchTemplate(crop, template, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    if float(max_val) < threshold:
        return None
    x, y = rx + int(max_loc[0]), ry + int(max_loc[1])
    video_annotations.publish_frame_boxes(
        frame, ((x, y, tw, th),), label=video_annotations.Label.TEMPLATE, scores=(max_val,),
    )
    return (x + tw // 2, y + th // 2)


class ClaimTaskRuntime(ClaimOCRRuntime, Protocol):
    """Narrow runtime boundary satisfied by both `Runtime` and lightweight test fakes."""

    @property
    def stopped(self) -> bool: ...
    def _use_background_input(self) -> bool: ...
    def capture(self) -> Frame | None: ...
    def click(self, x: int, y: int, /, *, post_delay: float = ...) -> bool: ...
    def click_text(
        self,
        patterns: str | Sequence[str],
        /,
        *,
        roi: tuple[int, int, int, int] = ...,
        post_delay: float = ...,
        exact: bool = ...,
    ) -> OCRHitLike | None: ...
    def wait_for_text(
        self,
        patterns: str | Sequence[str],
        /,
        *,
        roi: tuple[int, int, int, int] = ...,
        timeout: float = ...,
        exact: bool = ...,
    ) -> OCRHitLike | None: ...
    def press_key(
        self,
        target: str | int,
        /,
        *,
        post_delay: float = ...,
        allow_brief_focus: bool = ...,
    ) -> bool: ...
    def log(self, message: str, /, *, detail: bool = ...) -> None: ...
    # `_wait_phone_render` 的宽限循环靠它做可中断的短睡眠（ty 需要显式声明才能通过）。
    def sleep(self, seconds: float) -> None: ...


def _is_main_hud(runtime: ClaimOCRRuntime, frame: Frame | None) -> bool:
    return shows_world(frame, scales_of(runtime), RuntimeOps(runtime).read)


def _is_phone_open(runtime: ClaimOCRRuntime, frame: Frame | None) -> bool:
    return shows_phone(frame, scales_of(runtime), RuntimeOps(runtime).read)


PHONE_RENDER_GRACE_S = 3.0


def _wait_phone_render(runtime: ClaimTaskRuntime, timeout_s: float = PHONE_RENDER_GRACE_S) -> bool:
    """等手机面板把内容渲染出来（#363 的空白加载帧窗口）。

    手机面板弹出后会先出现一张空白/半渲染的卡片，此时画面既不是主界面、也认不出手机图标。
    这里在独立的 deadline 循环里等待，可被 ``runtime.stopped`` 立即中断，返回 True 即表示
    手机已可识别；返回 False 表示超时、被停止，或画面回到了主界面（Esc 没有生效）。
    """
    deadline = task_time.monotonic() + max(0.0, timeout_s)
    while not runtime.stopped and task_time.monotonic() < deadline:
        runtime.sleep(0.25)
        if runtime.stopped:
            return False
        frame = runtime.capture()
        if _is_phone_open(runtime, frame):
            return True
        if _is_main_hud(runtime, frame):
            return False
    return False


def _ensure_phone_open(runtime: ClaimTaskRuntime) -> bool:
    """Ensure the in-game Phone menu is open (background: invisible Esc -> idle-yielded brief-focus Esc)."""
    close_tpl = load_resource_bgr("ui/close_x.png")
    for attempt in range(4):
        if runtime.stopped:
            return False
        frame = runtime.capture()
        if _is_phone_open(runtime, frame):
            return True
        if _is_main_hud(runtime, frame):
            if not runtime._use_background_input():
                runtime.press_key(27, post_delay=0.8)
            elif attempt == 0:
                # Try invisible background Esc first (zero focus / zero cursor borrow).
                runtime.press_key(27, post_delay=0.35)
            else:
                # 3D locked-cursor mode ignores background keys: wait for user keyboard/mouse pause,
                # pulse Esc briefly (~0.3s), and immediately restore the user's foreground window.
                runtime.press_key(27, post_delay=0.8, allow_brief_focus=True)
            # #363：等待渲染用独立的内层循环，不再通过 continue 消耗外层 4 次重试；
            # 每次真正发过 Esc 都重新开始等待，后台 Esc 被游戏吞掉时这里会很快退出再重试一次。
            if _wait_phone_render(runtime):
                return True
            continue
        if runtime.stopped:
            return False
        # Some other sub-page is open: close via top-right X or Esc.
        pt = _match_template_center(
            frame,
            close_tpl,
            search_roi(runtime, CLOSE_X_ROI),
            threshold=0.78,
            scale_x=horizontal_scale_of(runtime),
        )
        if pt is not None:
            runtime.click(pt[0], pt[1], post_delay=0.7)
        else:
            runtime.press_key(27, post_delay=0.7, allow_brief_focus=(attempt >= 1))
    # #367 评审：四次重试都失败时也要先看停止标志，别在已被叫停的情况下再截图判定。
    if runtime.stopped:
        return False
    return _is_phone_open(runtime, runtime.capture())


def _return_to_main_hud(runtime: ClaimTaskRuntime) -> bool:
    """Close open UI overlays cleanly and return to the main HUD."""
    close_tpl = load_resource_bgr("ui/close_x.png")
    for _ in range(4):
        if runtime.stopped:
            return False
        frame = runtime.capture()
        if _is_main_hud(runtime, frame):
            return True
        if _is_phone_open(runtime, frame):
            # Phone overlay has a top-left close X at (58, 128) which works even in background.
            if runtime._use_background_input():
                click_panel(runtime, 58, 128, post_delay=0.65)
            else:
                runtime.press_key(27, post_delay=0.65)
            continue
        pt = _match_template_center(
            frame,
            close_tpl,
            search_roi(runtime, CLOSE_X_ROI),
            threshold=0.78,
            scale_x=horizontal_scale_of(runtime),
        )
        if pt is not None:
            runtime.click(pt[0], pt[1], post_delay=0.65)
        else:
            runtime.press_key(27, post_delay=0.65)
    return _is_main_hud(runtime, runtime.capture())


def _finish_phone_subpage(runtime: ClaimTaskRuntime) -> bool:
    """Close the active sub-page; in background mode stay on Phone so chained tasks need 0 focus flashes."""
    if not runtime._use_background_input():
        return _return_to_main_hud(runtime)
    close_tpl = load_resource_bgr("ui/close_x.png")
    for _ in range(4):
        if runtime.stopped:
            return False
        frame = runtime.capture()
        if _is_phone_open(runtime, frame) or _is_main_hud(runtime, frame):
            return True
        pt = _match_template_center(
            frame,
            close_tpl,
            search_roi(runtime, CLOSE_X_ROI),
            threshold=0.78,
            scale_x=horizontal_scale_of(runtime),
        )
        if pt is not None:
            runtime.click(pt[0], pt[1], post_delay=0.65)
        else:
            click_hud(runtime, *CLOSE_X_FALLBACK, post_delay=0.65)
    frame = runtime.capture()
    return _is_phone_open(runtime, frame) or _is_main_hud(runtime, frame)


def _is_card_claimed(frame: Frame | None, cx: int, cy: int) -> bool:
    """On 树下七日七盏茶, claimed cards turn olive-gold (darker V), while unclaimed cards are bright cream."""
    if frame is None or frame.ndim != 3:
        return False
    fh, fw = frame.shape[:2]
    patch = frame[max(0, cy - 42) : min(fh, cy - 12), max(0, cx - 35) : min(fw, cx + 35)]
    if patch.size == 0:
        return False
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    # Claimed card has warm olive-gold background (S >= 65, V <= 200)
    olive_ratio = float(np.mean((hsv[:, :, 1] >= 65) & (hsv[:, :, 2] <= 205)))
    return olive_ratio >= 0.45


def _has_red_dot(frame: Frame | None, roi: tuple[int, int, int, int]) -> bool:
    if frame is None or frame.ndim != 3:
        return False
    rx, ry, rw, rh = roi
    patch = frame[ry : ry + rh, rx : rx + rw]
    if patch.size == 0:
        return False
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    mask1 = cv2.inRange(hsv, np.array([0, 145, 165], dtype=np.uint8), np.array([15, 255, 255], dtype=np.uint8))
    mask2 = cv2.inRange(hsv, np.array([165, 145, 165], dtype=np.uint8), np.array([179, 255, 255], dtype=np.uint8))
    return int(cv2.countNonZero(cv2.bitwise_or(mask1, mask2))) >= 24


@agent_action("obsyc.claim_mail")
class ClaimMailAction(CustomAction):
    """Open 飞件箱 via Phone dock and claim both 日常飞件 and 系统飞件."""

    def _run_with_runtime(self, runtime: ClaimTaskRuntime, *, delete_read: bool = False) -> bool:
        mail_tpl = load_resource_bgr("ui/phone_mail.png")

        runtime.log("开始执行【领取飞件箱】……")
        frame = runtime.capture()
        in_mail = runtime.find_text(MAIL_HEADER_KEYWORDS, roi=(20, 15, 480, 120), frame=frame) is not None

        if not in_mail:
            if not _ensure_phone_open(runtime):
                runtime.log("未能打开手机界面，跳过领取飞件箱。")
                return False
            frame = runtime.capture()
            mail_pt = _match_template_center(
                frame,
                mail_tpl,
                search_roi(runtime, PHONE_DOCK_ROI),
                threshold=0.74,
                scale_x=horizontal_scale_of(runtime),
            )
            if mail_pt is not None:
                runtime.click(mail_pt[0], mail_pt[1], post_delay=0.9)
            else:
                click_panel(runtime, *PHONE_MAIL_FALLBACK, post_delay=0.9)
            if runtime.wait_for_text(MAIL_HEADER_KEYWORDS, roi=(20, 15, 480, 120), timeout=4.0) is None:
                runtime.log("未检测到飞件箱界面，已安全返回。")
                _finish_phone_subpage(runtime)
                return False

        claimed_tabs: list[str] = []
        for tab_name, ja_tab, tab_fallback in (
            ("日常飞件", "日常", MAIL_DAILY_TAB_FALLBACK),
            ("系统飞件", "システム", MAIL_SYS_TAB_FALLBACK),
        ):
            if runtime.stopped:
                return False
            if runtime.click_text((tab_name, ja_tab), roi=MAIL_TABS_ROI, post_delay=0.6) is None:
                click_panel(runtime, *tab_fallback, post_delay=0.6)

            # Click 领取全部
            if runtime.click_text(("领取全部", "一键领取", *JA_CLAIM_ALL), roi=MAIL_CLAIM_ALL_ROI, post_delay=0.8) is None:
                click_panel(runtime, *MAIL_CLAIM_ALL_FALLBACK, post_delay=0.8)
            dismiss_reward_popup(runtime, MAIL_HEADER_KEYWORDS, (20, 15, 480, 120))
            claimed_tabs.append(tab_name)

            if delete_read:
                if runtime.click_text("删除已读", roi=MAIL_DELETE_READ_ROI, post_delay=0.6) is None:
                    click_panel(runtime, *MAIL_DELETE_READ_FALLBACK, post_delay=0.6)
                # Confirm deletion dialog if present
                runtime.click_text(("确认", "确定"), roi=(380, 320, 520, 260), post_delay=0.5)

        _finish_phone_subpage(runtime)
        from obsyc.agent.telemetry import record_task_metrics

        record_task_metrics(tabs=len(claimed_tabs), delete_read=bool(delete_read))
        suffix = "（并清理已读）" if delete_read else ""
        runtime.log(f"【领取飞件箱】完成：已处理 {' / '.join(claimed_tabs)}{suffix}。")
        return True

    def run(self, context, argv):
        runtime = Runtime(context, allow_background=True)
        params = parse_custom_param(argv.custom_action_param)
        return self._run_with_runtime(runtime, delete_read=bool(params.get("delete_read_mail", False)))


@agent_action("obsyc.claim_events")
class ClaimEventsAction(CustomAction):
    """Open 活动中心 via Phone and claim 树下七日七盏茶 check-in and safe event rewards."""

    def _claim_safe_buttons(self, runtime: Runtime) -> int:
        claimed = 0
        for _ in range(6):
            if runtime.stopped:
                break
            frame = runtime.capture()
            hits = runtime.ocr(roi=EVENTS_CONTENT_ROI, frame=frame)
            target = None
            for kw in SAFE_CLAIM_KEYWORDS:
                for hit in hits:
                    text = normalize_zh_ocr(hit.text.strip())
                    if any(bad in text for bad in FORBIDDEN_BUTTON_KEYWORDS):
                        continue
                    if text == kw or (len(text) <= 6 and kw in text):
                        target = hit
                        break
                if target is not None:
                    break
            if target is None:
                # 購入や交換を伴うボタンを避けるため、日本語は完全一致に限定する。
                target = next((hit for hit in hits if hit.text.strip() in JA_EVENT_CLAIMS), None)
            if target is None:
                break
            runtime.click_box(target.box, post_delay=0.8)
            dismiss_reward_popup(runtime, EVENTS_HEADER_KEYWORDS, EVENTS_HEADER_ROI)
            claimed += 1
        return claimed

    def _handle_seven_tea(self, runtime: Runtime) -> int:
        frame = runtime.capture()
        clicked = 0
        for cx, cy in SEVEN_TEA_CARDS:
            if runtime.stopped:
                break
            probe_x, probe_y = panel_point(runtime, cx, cy)
            if _is_card_claimed(frame, probe_x, probe_y):
                continue
            click_panel(runtime, cx, cy, post_delay=0.75)
            if dismiss_reward_popup(runtime, EVENTS_HEADER_KEYWORDS, EVENTS_HEADER_ROI):
                clicked += 1
                frame = runtime.capture()
                break  # Only 1 daily tea check-in is claimable per day.
            # Stop after trying the first unclaimed card so we don't needlessly poke future locked days.
            break
        return clicked

    def run(self, context, argv):
        runtime = Runtime(context, allow_background=True)
        runtime.log("开始执行【活动中心签到与领奖】……")

        frame = runtime.capture()
        in_events = runtime.find_text(EVENTS_HEADER_KEYWORDS, roi=EVENTS_HEADER_ROI, frame=frame) is not None
        if not in_events:
            opened_via_shortcut = False
            # In foreground on 3D HUD, use F2 directly; in background (or when Phone is already open),
            # relay straight through the Phone screen so chained tasks need 0 focus flashes.
            if not runtime._use_background_input() and _is_main_hud(runtime, frame):
                runtime.press_key(113, post_delay=1.0)
                opened_via_shortcut = runtime.wait_for_text(EVENTS_HEADER_KEYWORDS, roi=EVENTS_HEADER_ROI, timeout=2.5) is not None
            if not opened_via_shortcut:
                if not _ensure_phone_open(runtime):
                    runtime.log("未能打开手机界面，跳过活动中心。")
                    return False
                if runtime.click_text(("活动中心", "イベント"), roi=PHONE_APPS_ROI, post_delay=1.0) is None:
                    runtime.log("未在手机界面识别到「活动中心」，已安全返回。")
                    _finish_phone_subpage(runtime)
                    return False
                if runtime.wait_for_text(EVENTS_HEADER_KEYWORDS, roi=EVENTS_HEADER_ROI, timeout=4.5) is None:
                    runtime.log("未能进入活动中心，已安全返回。")
                    _finish_phone_subpage(runtime)
                    return False

        total_claimed = 0
        visited_labels: set[str] = set()

        for cat_idx, (cat_x, cat_y) in enumerate(EVENTS_CAT_POINTS):
            if runtime.stopped:
                return False
            if cat_idx > 0:
                click_panel(runtime, cat_x, cat_y, post_delay=0.65)
            frame = runtime.capture()
            pill_hits = runtime.ocr(roi=EVENTS_PILLS_ROI, frame=frame)
            # Filter out tiny non-pill fragments and deduplicate by vertical row.
            pill_rows: list[tuple[str, tuple[int, int, int, int]]] = []
            for hit in sorted(pill_hits, key=lambda h: h.box[1]):
                txt = hit.text.strip()
                if len(txt) < 2 or txt in visited_labels:
                    continue
                if pill_rows and abs(hit.box[1] - pill_rows[-1][1][1]) < 24:
                    continue
                pill_rows.append((txt, hit.box))

            for label, box in pill_rows:
                if runtime.stopped:
                    return False
                visited_labels.add(label)
                px, py, pw, ph = box
                pill_roi = (max(0, px - 25), max(0, py - 22), min(250, pw + 75), min(70, ph + 36))
                norm_label = normalize_zh_ocr(label)
                should_visit = (
                    "七日" in norm_label
                    or "七盏茶" in norm_label
                    or "成长礼" in norm_label
                    or "成長ギフト" in label
                    or "ログインボーナス" in label
                    or "签到" in norm_label
                    or _has_red_dot(frame, pill_roi)
                )
                if not should_visit:
                    continue
                runtime.click_box(box, post_delay=0.75)
                if "七日" in norm_label or "七盏茶" in norm_label:
                    total_claimed += self._handle_seven_tea(runtime)
                total_claimed += self._claim_safe_buttons(runtime)
                frame = runtime.capture()

        _finish_phone_subpage(runtime)
        from obsyc.agent.telemetry import record_task_metrics

        record_task_metrics(claimed=total_claimed, tabs_visited=len(visited_labels))
        runtime.log(f"【活动中心签到与领奖】完成：共触发安全领奖/签到 {total_claimed} 次。")
        return True


@agent_action("obsyc.claim_bazaar_daily")
class ClaimBazaarDailyAction(CustomAction):
    """Claim completed 每日交游 rewards inside 星空街市 -> 街市导览."""

    def run(self, context, argv):
        runtime = Runtime(context, allow_background=True)
        runtime.log("开始执行【星空街市 · 每日交游领奖】……")

        frame = runtime.capture()
        in_guide = runtime.find_text(("街市导览", "每日交游"), roi=(20, 15, 420, 260), frame=frame) is not None
        if not in_guide:
            # If a previous task left Phone open for relay, close it in background to reveal 3D HUD.
            if _is_phone_open(runtime, frame):
                _return_to_main_hud(runtime)
                frame = runtime.capture()
            # In 星空街市, 街市导览 is on the top-right HUD ([F5] 街市导览).
            hud_hit = runtime.find_text("街市导览", roi=(1060, 0, 180, 100), frame=frame)
            if hud_hit is None:
                # Not in 星空街市 yet: auto-navigate to 艾莎莎尼 and teleport to 星空街市.
                from obsyc.agent.navigation.beacon_nav import travel_to_bazaar

                nav_runtime = Runtime(context, allow_background=False)
                if travel_to_bazaar(nav_runtime):
                    frame = runtime.capture()
                    hud_hit = runtime.find_text("街市导览", roi=(1060, 0, 180, 100), frame=frame)
            if hud_hit is not None:
                if runtime._use_background_input():
                    runtime.press_key(116, post_delay=0.35)
                    if runtime.find_text(("街市导览", "每日交游"), roi=(20, 15, 420, 260)) is None:
                        runtime.press_key(116, post_delay=0.85, allow_brief_focus=True)
                else:
                    runtime.press_key(116, post_delay=0.9)  # F5
                if runtime.wait_for_text(("街市导览", "每日交游"), roi=(20, 15, 420, 260), timeout=3.5) is not None:
                    frame = runtime.capture()
                    in_guide = True
        if not in_guide:
            runtime.log("未能进入星空街市或打开「街市导览」界面，已安全返回。")
            return False

        # Ensure first tab (每日交游) is active
        if runtime.find_text("每日交游", roi=(170, 130, 260, 100), frame=frame) is None:
            click_panel(runtime, *BAZAAR_TAB_DAILY, post_delay=0.6)
            frame = runtime.capture()

        cap_hit = runtime.find_text("上限", roi=BAZAAR_CAP_ROI, frame=frame)
        cap_before = cap_hit.text if cap_hit else ""

        claimed = 0
        for _ in range(8):
            if runtime.stopped:
                return False
            frame = runtime.capture()
            hit = runtime.find_text("领取", roi=BAZAAR_CARDS_ROI, frame=frame, exact=True)
            if hit is None:
                break
            runtime.click_box(hit.box, post_delay=0.8)
            dismiss_reward_popup(runtime, ("街市导览", "每日交游"), (20, 15, 420, 260))
            claimed += 1

        after_frame = runtime.capture()
        cap_after_hit = runtime.find_text("上限", roi=BAZAAR_CAP_ROI, frame=after_frame)
        cap_info = cap_after_hit.text if cap_after_hit else cap_before

        # Close 街市导览 cleanly
        close_tpl = load_resource_bgr("ui/close_x.png")
        pt = _match_template_center(
            after_frame,
            close_tpl,
            search_roi(runtime, CLOSE_X_ROI),
            threshold=0.75,
            scale_x=horizontal_scale_of(runtime),
        )
        if pt is not None:
            runtime.click(pt[0], pt[1], post_delay=0.6)
        else:
            runtime.press_key(27, post_delay=0.6)

        from obsyc.agent.telemetry import record_task_metrics

        record_task_metrics(claimed=claimed)
        extra = f"（{cap_info}）" if cap_info else ""
        runtime.log(f"【星空街市 · 每日交游领奖】完成：共领取 {claimed} 项奖励{extra}。")
        return True


@agent_action("obsyc.claim_footprints")
class ClaimFootprintsAction(CustomAction):
    """Open 足迹手册 (hotkey L) and claim permanent milestones + daily planet-orbit rewards."""

    def _run_with_runtime(self, runtime: ClaimTaskRuntime) -> bool:
        badge_tpl = load_resource_bgr("ui/gift_badge.png")
        runtime.log("开始执行【领取足迹手册】……")

        frame = runtime.capture()
        in_fp = runtime.find_text(FOOTPRINTS_HEADER_KEYWORDS, roi=FOOTPRINTS_HEADER_ROI, frame=frame) is not None
        if not in_fp:
            opened_via_shortcut = False
            if _is_main_hud(runtime, frame):
                if not runtime._use_background_input():
                    runtime.press_key(ord("L"), post_delay=0.9)
                    opened_via_shortcut = (
                        runtime.wait_for_text(FOOTPRINTS_HEADER_KEYWORDS, roi=FOOTPRINTS_HEADER_ROI, timeout=2.0)
                        is not None
                    )
                if not opened_via_shortcut:
                    if runtime.click_text(("络米足迹", "ルミートレイル"), roi=FOOTPRINTS_HUD_ENTRY_ROI, post_delay=1.0) is not None:
                        opened_via_shortcut = (
                            runtime.wait_for_text(FOOTPRINTS_HEADER_KEYWORDS, roi=FOOTPRINTS_HEADER_ROI, timeout=2.5)
                            is not None
                        )
            if not opened_via_shortcut:
                if _ensure_phone_open(runtime):
                    runtime.click_text(("络米足迹", "ルミートレイル"), roi=PHONE_APPS_ROI, post_delay=1.0)
            if runtime.wait_for_text(FOOTPRINTS_HEADER_KEYWORDS, roi=FOOTPRINTS_HEADER_ROI, timeout=4.0) is None:
                runtime.log("未能打开「足迹手册」，已安全返回。")
                _finish_phone_subpage(runtime)
                return False

        claimed, claimed_daily = claim_footprints_current_page(
            runtime,
            badge_tpl,
            resident_mode=False,
            now_fn=task_time.monotonic,
        )
        if runtime.stopped:
            return False

        _finish_phone_subpage(runtime)
        from obsyc.agent.telemetry import record_task_metrics

        record_task_metrics(claimed=claimed + claimed_daily, claimed_daily=claimed_daily)
        if claimed_daily > 0:
            runtime.log(
                f"【领取足迹手册】完成：共领取 {claimed + claimed_daily} 项奖励（常驻 {claimed} 项，每日绕圈 {claimed_daily} 次）。"
            )
        else:
            runtime.log(f"【领取足迹手册】完成：共领取 {claimed} 项足迹奖励。")
        return True

    def run(self, context, argv):
        return self._run_with_runtime(Runtime(context, allow_background=True))


def _get_clipboard_text() -> str | None:
    """Read current UTF-16LE text from the Windows clipboard if available."""
    if os.name != "nt":
        return None
    CF_UNICODETEXT = 13
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    user32.IsClipboardFormatAvailable.argtypes = [wintypes.UINT]
    user32.IsClipboardFormatAvailable.restype = wintypes.BOOL
    user32.OpenClipboard.argtypes = [wintypes.HWND]
    user32.OpenClipboard.restype = wintypes.BOOL
    user32.GetClipboardData.argtypes = [wintypes.UINT]
    user32.GetClipboardData.restype = wintypes.HANDLE
    user32.CloseClipboard.argtypes = []
    user32.CloseClipboard.restype = wintypes.BOOL

    kernel32.GlobalLock.argtypes = [wintypes.HGLOBAL]
    kernel32.GlobalLock.restype = ctypes.c_void_p
    kernel32.GlobalSize.argtypes = [wintypes.HGLOBAL]
    kernel32.GlobalSize.restype = ctypes.c_size_t
    kernel32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
    kernel32.GlobalUnlock.restype = wintypes.BOOL

    if not user32.IsClipboardFormatAvailable(CF_UNICODETEXT):
        return None
    for _ in range(5):
        if user32.OpenClipboard(None):
            break
        wall_time.sleep(0.05)
    else:
        return None

    try:
        hmem = user32.GetClipboardData(CF_UNICODETEXT)
        if not hmem:
            return None
        byte_len = int(kernel32.GlobalSize(hmem))
        if byte_len <= 0:
            return None
        ptr = kernel32.GlobalLock(hmem)
        if not ptr:
            return None
        try:
            raw = ctypes.wstring_at(ptr, byte_len // 2)
            nul = raw.find("\0")
            return raw[:nul] if nul >= 0 else raw
        finally:
            kernel32.GlobalUnlock(hmem)
    finally:
        user32.CloseClipboard()


def _set_clipboard_text(text: str) -> bool:
    """Write UTF-16LE text to the Windows clipboard for IME-safe one-click pasting."""
    if os.name != "nt":
        return False
    CF_UNICODETEXT = 13
    GMEM_MOVEABLE = 0x0002
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    user32.OpenClipboard.argtypes = [wintypes.HWND]
    user32.OpenClipboard.restype = wintypes.BOOL
    user32.EmptyClipboard.argtypes = []
    user32.EmptyClipboard.restype = wintypes.BOOL
    user32.SetClipboardData.argtypes = [wintypes.UINT, wintypes.HANDLE]
    user32.SetClipboardData.restype = wintypes.HANDLE
    user32.CloseClipboard.argtypes = []
    user32.CloseClipboard.restype = wintypes.BOOL

    kernel32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
    kernel32.GlobalAlloc.restype = wintypes.HGLOBAL
    kernel32.GlobalLock.argtypes = [wintypes.HGLOBAL]
    kernel32.GlobalLock.restype = ctypes.c_void_p
    kernel32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
    kernel32.GlobalUnlock.restype = wintypes.BOOL
    kernel32.GlobalFree.argtypes = [wintypes.HGLOBAL]
    kernel32.GlobalFree.restype = wintypes.HGLOBAL

    encoded = (text + "\0").encode("utf-16-le")
    for _ in range(5):
        if user32.OpenClipboard(None):
            break
        wall_time.sleep(0.05)
    else:
        return False

    hmem = None
    try:
        user32.EmptyClipboard()
        hmem = kernel32.GlobalAlloc(GMEM_MOVEABLE, len(encoded))
        if not hmem:
            return False
        ptr = kernel32.GlobalLock(hmem)
        if not ptr:
            kernel32.GlobalFree(hmem)
            return False
        try:
            ctypes.memmove(ptr, encoded, len(encoded))
        finally:
            kernel32.GlobalUnlock(hmem)
        if not user32.SetClipboardData(CF_UNICODETEXT, hmem):
            kernel32.GlobalFree(hmem)
            return False
        hmem = None  # Clipboard owns handle now
        return True
    finally:
        user32.CloseClipboard()


def _parse_redeem_codes(raw: str) -> list[str]:
    return parse_redeem_codes(raw)


def _load_builtin_redeem_codes() -> list[str]:
    codes, _catalog, _expired = load_active_redeem_codes(allow_remote=True)
    return codes


def _load_done_redeem_codes(account_key: str | None = None) -> set[str]:
    return load_done_redeem_codes(account_key=account_key)


def _mark_redeem_code_done(
    code: str,
    *,
    account_key: str | None = None,
    status: str = "redeemed",
    message: str = "",
) -> None:
    record_redeem_code_outcome(
        code,
        account_key=account_key,
        status="invalid" if status == "invalid" else "redeemed",
        message=message,
    )


def _is_terminal_redeem_message(msg_text: str) -> bool:
    return is_terminal_redeem_message(msg_text)


def _has_redeem_inline_error(frame: Frame | None) -> bool:
    if frame is None or frame.ndim != 3:
        return False
    rx, ry, rw, rh = REDEEM_INLINE_ERR_ROI
    if frame.shape[0] < ry + rh or frame.shape[1] < rx + rw:
        return False
    hsv = cv2.cvtColor(frame[ry : ry + rh, rx : rx + rw], cv2.COLOR_BGR2HSV)
    m1 = cv2.inRange(hsv, np.array([0, 100, 140], dtype=np.uint8), np.array([15, 255, 255], dtype=np.uint8))
    m2 = cv2.inRange(hsv, np.array([165, 100, 140], dtype=np.uint8), np.array([179, 255, 255], dtype=np.uint8))
    return int(cv2.countNonZero(cv2.bitwise_or(m1, m2))) >= 300


def _wait_redeem_submit_ready(runtime: Runtime, timeout: float = 7.5) -> bool:
    """Wait until the 5-second cooldown `兑换(Ns)` finishes and the button reads plain `兑换`."""
    deadline = task_time.monotonic() + max(0.5, float(timeout))
    while not runtime.stopped:
        frame = runtime.capture()
        hits = runtime.ocr(roi=REDEEM_SUBMIT_ROI, frame=frame)
        text = normalize_zh_ocr("".join(h.text.strip() for h in hits))
        if "兑换" in text and not any(ch in text for ch in ("(", "（", "s", "S", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9")):
            return True
        if task_time.monotonic() >= deadline:
            return False
        runtime.sleep(0.4)
    return False


@agent_action("obsyc.redeem_codes")
class RedeemCodesAction(CustomAction):
    """Redeem online/fallback and custom gift codes via 手机 -> 设置 -> 账号 -> 前往兑换."""

    def run(self, context, argv):
        runtime = Runtime(context, allow_background=True)
        params = parse_custom_param(argv.custom_action_param)
        use_builtin = bool(params.get("use_builtin", True))
        custom_codes = _parse_redeem_codes(str(params.get("codes") or ""))

        # Detect the active game UID from the bottom-right HUD watermark (same detector as fishing_stats)
        # so multi-account redemption records stay strictly isolated per UID.
        initial_frame = runtime.capture()
        account_key = detect_account_key(runtime, frame=initial_frame)
        if account_key is not None:
            try:
                set_active_account_key(account_key)
            except Exception:
                pass
            done_codes = _load_done_redeem_codes(account_key)
        else:
            # Never fall back to another account's stale current_uid when OCR misses.
            done_codes = _load_done_redeem_codes("default")

        candidate_codes: list[str] = []
        if use_builtin:
            for c in _load_builtin_redeem_codes():
                if c not in candidate_codes:
                    candidate_codes.append(c)
        for c in custom_codes:
            if c not in candidate_codes:
                candidate_codes.append(c)

        codes: list[str] = []
        skipped_codes: set[str] = set()
        for c in candidate_codes:
            if c in done_codes:
                skipped_codes.add(c)
                continue
            codes.append(c)

        skipped_total = len(skipped_codes)
        if not codes:
            if skipped_total > 0:
                runtime.log(f"【兑换码兑换】共 {skipped_total} 个兑换码均已记录兑换过，无需重复兑换。")
            else:
                runtime.log("未填写兑换码且未启用在线兑换码，已跳过。")
            return True

        gear_tpl = load_resource_bgr("ui/phone_settings.png")
        acct_tpl = load_resource_bgr("ui/settings_account.png")

        skip_note = f"（已跳过 {skipped_total} 个已记录兑换码）" if skipped_total else ""
        acct_note = "，已绑定当前账号 UID" if account_key is not None else ""
        runtime.log(f"开始执行【兑换码兑换】（待提交 {len(codes)} 个{skip_note}{acct_note}）……")

        # 1. Navigate to 设置 -> 账号 (skip if redeem modal or account page is already open).
        frame = initial_frame if initial_frame is not None else runtime.capture()
        in_modal = runtime.find_text(("请输入兑换码", "输入兑换码"), roi=REDEEM_MODAL_TITLE_ROI, frame=frame) is not None
        in_account = in_modal or runtime.find_text("前往兑换", roi=REDEEM_GO_ROI, frame=frame) is not None
        if not in_account:
            in_settings = runtime.find_text("设置", roi=SETTINGS_HEADER_ROI, frame=frame) is not None
            if not in_settings:
                if not _ensure_phone_open(runtime):
                    runtime.log("未能打开手机界面，跳过兑换码兑换。")
                    return False
                # #363：手机面板弹出后会先出现一张空白加载帧，若此时直接点齿轮（或按坐标兜底）必然失败。
                # 这里先等内容真正渲染出来（最长 5 秒），期间若手机被收起就重开一次。
                # 全程使用 task_time + runtime.sleep，并随时响应停止，避免用户暂停后仍阻塞。
                gear_pt = None
                load_deadline = task_time.monotonic() + 5.0
                while not runtime.stopped and task_time.monotonic() < load_deadline:
                    frame = runtime.capture()
                    if frame is not None:
                        gear_pt = _match_template_center(
                            frame,
                            gear_tpl,
                            search_roi(runtime, PHONE_DOCK_ROI),
                            threshold=0.74,
                            scale_x=horizontal_scale_of(runtime),
                        )
                        if gear_pt is not None:
                            break
                        if _is_main_hud(runtime, frame) and not _ensure_phone_open(runtime):
                            break
                    runtime.sleep(0.25)
                if runtime.stopped:
                    return False
                if gear_pt is None:
                    # 模板始终没命中时，只有确认手机内容已就绪才用坐标兜底；
                    # 仍是空白加载帧就安全退出，避免在空面板上盲点。
                    if not _is_phone_open(runtime, runtime.capture()):
                        runtime.log("手机界面未渲染出内容（空白加载帧），已安全返回。")
                        _finish_phone_subpage(runtime)
                        return False
                    gear_pt = panel_point(runtime, *PHONE_SETTINGS_FALLBACK)
                runtime.click(gear_pt[0], gear_pt[1], post_delay=0.9)
                if runtime.wait_for_text("设置", roi=SETTINGS_HEADER_ROI, timeout=4.0) is None:
                    runtime.log("未能进入设置界面，已安全返回。")
                    _finish_phone_subpage(runtime)
                    return False

            # Click Account tab (5th icon in top-center pill)
            frame = runtime.capture()
            if runtime.find_text("前往兑换", roi=REDEEM_GO_ROI, frame=frame) is None:
                acct_pt = _match_template_center(
                    frame,
                    acct_tpl,
                    search_roi(runtime, SETTINGS_TOP_PILL_ROI),
                    threshold=0.72,
                    scale_x=horizontal_scale_of(runtime),
                )
                if acct_pt is not None:
                    runtime.click(acct_pt[0], acct_pt[1], post_delay=0.75)
                else:
                    click_panel(runtime, *SETTINGS_ACCOUNT_FALLBACK, post_delay=0.75)
                if runtime.wait_for_text("前往兑换", roi=REDEEM_GO_ROI, timeout=3.5) is None:
                    runtime.log("未在设置→账号页找到「前往兑换」，已安全返回。")
                    _finish_phone_subpage(runtime)
                    return False

        # Second chance to bind UID after reaching Settings -> Account if initial HUD frame was occluded.
        if account_key is None:
            late_frame = runtime.capture()
            late_key = detect_account_key(runtime, frame=late_frame)
            if late_key is not None:
                account_key = late_key
                try:
                    set_active_account_key(account_key)
                except Exception:
                    pass
                done_codes = _load_done_redeem_codes(account_key)
                codes = [c for c in candidate_codes if c not in done_codes]
                if not codes:
                    _finish_phone_subpage(runtime)
                    runtime.log(f"【兑换码兑换】识别当前账号后确认共 {len(candidate_codes)} 个兑换码均已兑换，已跳过。")
                    return True

        target_account_key = account_key or "default"

        # 2. Redeem each code sequentially using the built-in paste button (IME-safe!).
        succeeded = 0
        modal_open = in_modal
        borrowed_clip_prior: str | None = None
        borrowed_clip_code: str | None = None

        def _restore_borrowed_clipboard() -> None:
            nonlocal borrowed_clip_prior, borrowed_clip_code
            if borrowed_clip_prior is None or borrowed_clip_code is None:
                borrowed_clip_prior = None
                borrowed_clip_code = None
                return
            try:
                if borrowed_clip_prior != borrowed_clip_code and _get_clipboard_text() == borrowed_clip_code:
                    _set_clipboard_text(borrowed_clip_prior)
            except Exception:
                pass
            finally:
                borrowed_clip_prior = None
                borrowed_clip_code = None

        try:
            for idx, code in enumerate(codes, 1):
                if runtime.stopped:
                    return False

                if not modal_open:
                    frame = runtime.capture()
                    if runtime.find_text(("请输入兑换码", "输入兑换码"), roi=REDEEM_MODAL_TITLE_ROI, frame=frame) is not None:
                        modal_open = True
                    else:
                        if runtime.click_text("前往兑换", roi=REDEEM_GO_ROI, post_delay=0.65) is None:
                            click_panel(runtime, *REDEEM_GO_FALLBACK, post_delay=0.65)
                        if runtime.wait_for_text(("请输入兑换码", "输入兑换码"), roi=REDEEM_MODAL_TITLE_ROI, timeout=3.5) is None:
                            runtime.log(f"第 {idx} 个兑换码（{code}）未弹出输入框，跳过。")
                            continue
                        modal_open = True
                else:
                    # Modal stayed open after an inline error: click input-box × clear button first.
                    click_panel(runtime, *REDEEM_CLEAR_PT, post_delay=0.25)

                prior_clip = _get_clipboard_text()
                pasted = _set_clipboard_text(code)
                if pasted:
                    borrowed_clip_prior = prior_clip
                    borrowed_clip_code = code
                    click_panel(runtime, *REDEEM_PASTE_PT, post_delay=0.4)
                    _restore_borrowed_clipboard()
                else:
                    click_panel(runtime, *REDEEM_INPUT_PT, post_delay=0.25)
                    runtime.controller.post_input_text(code).wait()
                    runtime.sleep(0.35)

                # Wait out the 5-second server cooldown `兑换(Ns)` if active before submitting.
                _wait_redeem_submit_ready(runtime, timeout=7.5)

                # Click 兑换
                if runtime.click_text("兑换", roi=REDEEM_SUBMIT_ROI, post_delay=0.6, exact=True) is None:
                    click_panel(runtime, *REDEEM_SUBMIT_FALLBACK, post_delay=0.6)

                # Poll for either the 兑换提示 confirmation dialog (success) OR the inline red toast (already used / invalid).
                outcome_deadline = task_time.monotonic() + 4.5
                resolved = False
                while not runtime.stopped and task_time.monotonic() < outcome_deadline:
                    res_frame = runtime.capture()
                    if runtime.find_text(("兑换提示", "确认"), roi=(420, 180, 440, 340), frame=res_frame) is not None:
                        body_hits = runtime.ocr(roi=REDEEM_RESULT_TEXT_ROI, frame=res_frame)
                        msg_text = " ".join(h.text.strip() for h in body_hits if h.text.strip())
                        if "成功" in msg_text:
                            succeeded += 1
                        outcome = classify_redeem_message(msg_text)
                        if outcome != "transient":
                            _mark_redeem_code_done(
                                code,
                                account_key=target_account_key,
                                status=outcome,
                                message=msg_text,
                            )
                        runtime.log(f"兑换码 {code}：{msg_text or '已提交'}", detail=True)
                        if runtime.click_text("确认", roi=REDEEM_CONFIRM_ROI, post_delay=0.65, exact=True) is None:
                            click_panel(runtime, *REDEEM_CONFIRM_FALLBACK, post_delay=0.65)
                        modal_open = False
                        resolved = True
                        break

                    if _has_redeem_inline_error(res_frame):
                        err_hits = runtime.ocr(roi=REDEEM_INLINE_ERR_ROI, frame=res_frame)
                        msg_text = " ".join(h.text.strip() for h in err_hits if h.text.strip())
                        outcome = classify_redeem_message(msg_text)
                        if outcome != "transient":
                            _mark_redeem_code_done(
                                code,
                                account_key=target_account_key,
                                status=outcome,
                                message=msg_text,
                            )
                        runtime.log(f"兑换码 {code}：{msg_text or '内联提示失败'}", detail=True)
                        resolved = True
                        break

                    runtime.sleep(0.35)

                if not resolved:
                    runtime.log(f"兑换码 {code} 未检测到结果提示，继续下一个。", detail=True)
        finally:
            _restore_borrowed_clipboard()

        # Close redeem modal if it remained open after the last inline error.
        if modal_open:
            click_panel(runtime, *REDEEM_MODAL_CLOSE_PT, post_delay=0.5)

        _finish_phone_subpage(runtime)
        from obsyc.agent.telemetry import record_task_metrics

        record_task_metrics(submitted=len(codes), redeemed=succeeded)
        runtime.log(f"【兑换码兑换】完成：共提交 {len(codes)} 个，成功 {succeeded} 个（奖励请前往飞件箱领取）。")
        return True


@agent_action("obsyc.claim_encyclopedia")
class ClaimEncyclopediaAction(CustomAction):
    """Open 万象收藏 via Phone and claim all milestone / collection rewards without clicking orange badges directly."""

    def _run_with_runtime(self, runtime: ClaimTaskRuntime) -> bool:
        badge_tpl = load_resource_bgr("ui/gift_badge.png")
        runtime.log("开始执行【领取万象收藏】……")

        claimed = 0
        frame = runtime.capture()
        in_main = is_encyclopedia_main_header(runtime, frame)
        in_value_page = not in_main and is_encyclopedia_value_header(runtime, frame)
        in_category = (
            not in_main
            and not in_value_page
            and runtime.find_text(ENCYCLOPEDIA_CATEGORY_KEYWORDS, roi=ENCYCLOPEDIA_CATEGORY_HEADER_ROI, frame=frame)
            is not None
            and (
                is_encyclopedia_bar_expanded(frame, horizontal_scale_of(runtime))
                or runtime.find_text(("收集度", "収集度"), roi=ENCYCLOPEDIA_CAPSULE_ROI, frame=frame) is not None
            )
        )

        if in_value_page:
            claimed += claim_encyclopedia_collection_value_page(
                runtime,
                badge_tpl,
                return_to_main=True,
                now_fn=task_time.monotonic,
            )
            if runtime.stopped:
                return False
            in_main = is_encyclopedia_main_header(runtime, runtime.capture())
        elif in_category:
            claimed += claim_encyclopedia_category_page(runtime, badge_tpl, return_to_main=True)
            if runtime.stopped:
                return False
            in_main = is_encyclopedia_main_header(runtime, runtime.capture())

        if not in_main:
            if not _ensure_phone_open(runtime):
                runtime.log("未能打开手机界面，跳过领取万象收藏。")
                return False
            if runtime.click_text(ENCYCLOPEDIA_HEADER_KEYWORDS, roi=PHONE_APPS_ROI, post_delay=1.0) is None:
                runtime.log("未在手机界面识别到「万象收藏」，已安全返回。")
                _finish_phone_subpage(runtime)
                return False
            if runtime.wait_for_text(ENCYCLOPEDIA_HEADER_KEYWORDS, roi=ENCYCLOPEDIA_HEADER_ROI, timeout=4.5) is None:
                runtime.log("未能进入万象收藏界面，已安全返回。")
                _finish_phone_subpage(runtime)
                return False

        claimed += claim_encyclopedia_main_page(
            runtime,
            badge_tpl,
            resident_mode=False,
            now_fn=task_time.monotonic,
        )
        if runtime.stopped:
            return False

        _finish_phone_subpage(runtime)
        from obsyc.agent.telemetry import record_task_metrics

        record_task_metrics(claimed=claimed)
        runtime.log(f"【领取万象收藏】完成：共领取 {claimed} 项收藏奖励。")
        return True

    def run(self, context, argv):
        return self._run_with_runtime(Runtime(context, allow_background=True))


@agent_action("obsyc.auto_navigate")
class AutoNavigateAction(CustomAction):
    """3D beacon auto-navigation: travel to 星空街市 via 艾莎莎尼 or find any villager on the map."""

    def run(self, context, argv):
        from obsyc.agent.navigation.beacon_nav import BeaconNavigator, start_map_tracking, travel_to_bazaar
        from obsyc.agent.telemetry import emit_event, record_task_metrics

        runtime = Runtime(context, allow_background=False)
        params = parse_custom_param(argv.custom_action_param)
        mode = str(params.get("mode") or "bazaar").strip().lower()
        custom_npc = str(params.get("npc_name") or "").strip()
        started = wall_time.monotonic()

        if mode == "bazaar":
            ok = travel_to_bazaar(runtime)
            record_task_metrics(mode="bazaar", reached=bool(ok))
            emit_event(
                "navigate_route",
                {
                    "mode": "bazaar",
                    "outcome": "reached" if ok else ("stopped" if runtime.stopped else "failed"),
                    "duration_s": round(max(0.0, wall_time.monotonic() - started), 1),
                },
            )
            return ok

        target_name = "艾莎莎尼" if mode == "aisashani" else (custom_npc or "艾莎莎尼")
        runtime.log(f"开始自动寻路寻找友邻「{target_name}」……")
        if not start_map_tracking(runtime, target_name, category="友邻"):
            record_task_metrics(mode=mode, stage="map_track_failed")
            emit_event(
                "navigate_route",
                {
                    "mode": mode,
                    "outcome": "stopped" if runtime.stopped else "map_track_failed",
                    "duration_s": round(max(0.0, wall_time.monotonic() - started), 1),
                },
            )
            return False
        nav = BeaconNavigator(runtime)
        ok = nav.navigate_to(target_name, timeout_s=70.0)
        record_task_metrics(mode=mode, reached=bool(ok))
        emit_event(
            "navigate_route",
            {
                "mode": mode,
                "outcome": "reached" if ok else ("stopped" if runtime.stopped else "timeout"),
                "duration_s": round(max(0.0, wall_time.monotonic() - started), 1),
            },
        )
        if ok:
            runtime.log(f"【自动寻路】已到达「{target_name}」身边。")
        else:
            runtime.log(f"【自动寻路】未能在限时内到达「{target_name}」，请检查周边地形。")
        return ok

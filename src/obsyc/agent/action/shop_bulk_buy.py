"""Automated bulk purchase of meat, egg, and milk in 《星布谷地》(Petit Planet) grocery shop."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, assert_never

import cv2
from obsyc.custom_action import CustomAction

from obsyc.agent.client_config import parse_custom_param
from obsyc.agent.daily.runtime import Runtime
from obsyc.agent.game_view import ocr_roi
from obsyc.agent.img_types import Frame
from obsyc.agent.network_recovery import (
    NetworkFatal,
    NetworkOk,
    NetworkReconnectGuard,
    NetworkRecovered,
    NetworkStopped,
)
from obsyc.agent.registration import agent_action
from obsyc.agent.shared.reward_page import RewardPage
from obsyc.agent.shop_bulk_buy_vision import (
    GROCERY_TAB_KEYWORDS,
    ITEM_CN_NAME,
    ITEM_EXACT_NAMES,
    ITEM_ORDER,
    MODAL_BUY_BUTTON_LABELS,
    MODAL_FORBIDDEN_KEYWORDS,
    MODAL_HEADER_TITLES,
    NON_GROCERY_SHOP_TAB_KEYWORDS,
    REWARD_OVERLAY_KEYWORDS,
    SAFE_DISMISS_XY,
    SHOP_GRID_SCROLL_REF_XY,
    TOP_TAB_BAR_ROI,
    CardMatch,
    PurchaseModal,
    ShopBulkBuyVision,
    _clean_ocr_label,
    _stock_from_hits,
    find_text_roi,
    runtime_display_scales,
    scroll_xy,
)
from obsyc.agent.task_control import task_time
from obsyc.agent.telemetry import record_task_metrics

BUY_SETTLE_TIMEOUT_SEC = 5.0
REWARD_CONFIRM_GRACE_AFTER_CLOSE_SEC = 2.2

__all__ = [
    "BUY_SETTLE_TIMEOUT_SEC",
    "GROCERY_TAB_KEYWORDS",
    "ITEM_CN_NAME",
    "ITEM_EXACT_NAMES",
    "ITEM_ORDER",
    "MODAL_BUY_BUTTON_LABELS",
    "MODAL_FORBIDDEN_KEYWORDS",
    "MODAL_HEADER_TITLES",
    "NON_GROCERY_SHOP_TAB_KEYWORDS",
    "REWARD_CONFIRM_GRACE_AFTER_CLOSE_SEC",
    "REWARD_OVERLAY_KEYWORDS",
    "SAFE_DISMISS_XY",
    "SHOP_GRID_SCROLL_REF_XY",
    "TOP_TAB_BAR_ROI",
    "CardMatch",
    "PurchaseModal",
    "ShopBulkBuyAction",
    "ShopBulkBuyResult",
    "ShopBulkBuyVision",
    "_clean_ocr_label",
    "_parse_shop_params",
    "_stock_from_hits",
    "run_shop_bulk_buy",
]


def _parse_shop_params(params: dict[str, Any]) -> tuple[list[str], int]:
    raw_items = params.get("items")
    selected: list[str] = []
    if isinstance(raw_items, dict):
        selected = [k for k in ITEM_ORDER if bool(raw_items.get(k, False))]
    elif isinstance(raw_items, (list, tuple)):
        selected = [k for k in ITEM_ORDER if k in raw_items]
    elif not params.get("from_ui", False):
        selected = list(ITEM_ORDER)

    if bool(params.get("use_custom_loops", False)):
        raw_loops = params.get("custom_loops", 10)
    else:
        raw_loops = params.get("loops", 10)
    try:
        loops = int(str(raw_loops).strip())
    except (TypeError, ValueError):
        loops = 10
    loops = max(1, min(999, loops))
    return (selected, loops)


@dataclass(frozen=True)
class ShopBulkBuyResult:
    succeeded: bool
    loops: int
    total_deals: int
    counts: dict[str, int]
    stop_reason: str = ""


def _frame_has_forbidden_text(runtime, frame: Frame) -> bool:
    if runtime is None or not callable(getattr(runtime, "find_text", None)):
        return False
    return (
        find_text_roi(
            runtime,
            MODAL_FORBIDDEN_KEYWORDS,
            roi=(180, 70, 920, 580),
            frame=frame,
            ignore_case=True,
            anchor="panel",
        )
        is not None
    )


def _ensure_grocery_tab_active(
    runtime: Runtime,
    vision: ShopBulkBuyVision,
    frame: Frame,
    *,
    allow_switch: bool = True,
) -> tuple[bool, Frame, str]:
    """Ensure the shop is specifically on the active Groceries (`杂货小物`) tab."""
    if not callable(getattr(runtime, "find_text", None)):
        return (any(vision.find_item_card(frame, k) is not None for k in ITEM_ORDER), frame, "")

    tab_hit = runtime.find_text(GROCERY_TAB_KEYWORDS, roi=TOP_TAB_BAR_ROI, frame=frame, ignore_case=True)
    if tab_hit is not None:
        if vision.is_tab_underlined(frame, tab_hit.box):
            return (True, frame, "")
        if allow_switch and callable(getattr(runtime, "click_box", None)):
            runtime.click_box(tab_hit.box, post_delay=0.55)
            frame = runtime.capture()
            tab_hit2 = runtime.find_text(GROCERY_TAB_KEYWORDS, roi=TOP_TAB_BAR_ROI, frame=frame, ignore_case=True)
            if tab_hit2 is not None and vision.is_tab_underlined(frame, tab_hit2.box):
                return (True, frame, "")
        return (False, frame, "wrong_shop_tab")

    if runtime.find_text(NON_GROCERY_SHOP_TAB_KEYWORDS, roi=TOP_TAB_BAR_ROI, frame=frame, ignore_case=True) is not None:
        return (False, frame, "wrong_shop_tab")

    # Unit tests or headless fakes without tab labels rendered fall back to visible grocery cards.
    if any(vision.find_item_card(frame, k) is not None for k in ITEM_ORDER):
        return (True, frame, "")
    return (False, frame, "shop_not_found")


def _cancel_if_safe(runtime: Runtime, vision: ShopBulkBuyVision, frame: Frame | None) -> bool:
    """Close only verified 2-button dialogs via their left Cancel button; never click single-button alerts."""
    if frame is None or runtime.stopped:
        return False
    modal = vision.detect_purchase_modal(frame)
    if modal is not None and not runtime.stopped:
        runtime.click(modal.cancel_xy[0], modal.cancel_xy[1], post_delay=0.35)
        return True
    cancel_xy = vision.detect_unexpected_dialog_cancel(frame)
    if cancel_xy is not None and cancel_xy[0] >= 0 and not runtime.stopped:
        runtime.click(cancel_xy[0], cancel_xy[1], post_delay=0.35)
        return True
    return False


def _same_position(first: tuple[int, int], second: tuple[int, int]) -> bool:
    return max(abs(a - b) for a, b in zip(first, second)) <= 12


def _stock_crop(runtime: Runtime, frame: Frame, modal: PurchaseModal) -> int | None:
    x, y, w, h = modal.bbox
    roi = (x + round(0.432 * w), y + round(0.145 * h), round(0.202 * w), round(0.091 * h))
    return _stock_from_hits(ocr_roi(runtime.ocr, roi=roi, frame=frame, anchor="world"), modal)


def _verify_missing_reward(
    runtime: Runtime, vision: ShopBulkBuyVision, reward_page: RewardPage | None,
    key: str, before: int | None,
) -> bool:
    # Reopen once for inspection only. Never click Buy here.
    if runtime.stopped:
        return False
    deadline = task_time.monotonic() + 6
    opened = False
    previous = None
    matches = 0
    while not runtime.stopped and task_time.monotonic() < deadline:
        runtime.sleep(0.16)
        if runtime.stopped:
            return False
        frame = runtime.capture()
        if frame is None:
            previous = None
            matches = 0
            continue
        if vision.is_reward_overlay(frame, reward_page=reward_page, runtime=runtime):
            # Inspection never submits a purchase, so this can only be the original reward.
            runtime.log("检测到延迟的获得物品画面，按正常结算处理。")
            return True
        modal = vision.detect_purchase_modal(frame)
        if not opened:
            if modal or vision.detect_unexpected_dialog_cancel(frame) is not None:
                _cancel_if_safe(runtime, vision, frame)
                return False
            if before is None:
                continue  # Only a delayed reward can confirm this transaction.
            card = vision.find_item_card(frame, key)
            if card is None or card.sold_out:
                previous = None
                continue
            if previous is not None and _same_position(previous, card.center_xy) and not runtime.stopped:
                runtime.click(*card.center_xy, post_delay=0.32)
                opened = True
            previous = card.center_xy
            continue
        if modal is None:
            matches = 0
            if vision.detect_unexpected_dialog_cancel(frame) is not None:
                break
            continue
        stock: list[int | None] = []
        valid, reason = vision.validate_modal_for_item(frame, modal, key, runtime=runtime, stock_out=stock)
        if runtime.stopped:
            return False
        if not valid or before is None:
            runtime.log(f"库存复核弹窗校验失败（{reason}）。")
            break
        after = stock[0] if stock else None
        if after is None:
            after = _stock_crop(runtime, frame, modal)
        if runtime.stopped:
            return False
        matches = matches + 1 if after == before + 10 else 0
        if matches >= 2:
            runtime.click(*modal.cancel_xy, post_delay=0.18)
            runtime.log(f"库存复核通过：{before} → {after}，计入 1 次，不重复购买。")
            return True
        if after is not None and not before <= after <= before + 10:
            runtime.log(f"库存变化异常：{before} → {after}，预期增加 10 份。")
            break
    if opened and not runtime.stopped:
        # Never act on a stale modal after a timeout.
        _cancel_if_safe(runtime, vision, runtime.capture())
    return False


def _wait_shop_return(
    runtime: Runtime, vision: ShopBulkBuyVision, reward_page: RewardPage | None,
    item_key: str, cache: _CardCache | None = None, *, final: bool = False,
) -> bool:
    # Never retry purchase. Only dismiss a currently visible reward.
    deadline = task_time.monotonic() + 6.0
    stable = clicks = shop_frames = 0
    previous = None
    while not runtime.stopped and task_time.monotonic() < deadline:
        frame = runtime.capture()
        if runtime.stopped:
            return False
        if frame is None:
            stable = shop_frames = 0
        elif vision.is_reward_overlay(frame, reward_page=reward_page, runtime=runtime):
            stable = shop_frames = 0
            if clicks >= 5 or runtime.stopped:
                return False
            clicks += 1
            runtime.click(*SAFE_DISMISS_XY, post_delay=0.16 if clicks == 1 else 0.32)
            continue
        elif (
            vision.detect_purchase_modal(frame) is None
            and vision.detect_unexpected_dialog_cancel(frame) is None
        ):
            card = vision.find_item_card(frame, item_key)
            if card is None or card.sold_out:
                stable = 0
                # A sold-out item can disappear. Require independent evidence of the shop.
                in_shop, _, _ = _ensure_grocery_tab_active(runtime, vision, frame, allow_switch=False)
                shop_frames = shop_frames + 1 if in_shop else 0
                if shop_frames >= (2 if final else 4):
                    return True  # Next round will re-locate, never cache a dim card.
            else:
                shop_frames = 0
                xy = card.center_xy
                if previous is None or not _same_position(previous, xy):
                    stable = 0
                previous = xy
                stable += 1
                if stable >= (2 if clicks else 3):
                    if cache is not None:
                        cache.remember(frame, card)
                    return True
        else:
            stable = shop_frames = 0
        runtime.sleep(0.055)
    return False


def _recheck_card(
    runtime: Runtime, vision: ShopBulkBuyVision, frame: Frame, item_key: str,
) -> tuple[Frame, CardMatch | None]:
    card = vision.find_item_card(frame, item_key) if frame is not None else None
    if card is not None and not card.sold_out:
        return frame, card
    for _ in range(4):
        if runtime.stopped:
            return frame, None
        runtime.sleep(0.22)
        if runtime.stopped:
            return frame, None
        frame = runtime.capture()
        card = vision.find_item_card(frame, item_key) if frame is not None else None
        if card is not None and not card.sold_out:
            break
    return frame, card


@dataclass
class _CardCache:
    """Single-use hint. Reuse only if fresh pixels still match the verified card."""
    card: CardMatch | None = None
    patch: Frame | None = None
    timestamp: float = 0.0

    @staticmethod
    def crop(frame: Frame, card: CardMatch) -> Frame:
        x, y = card.center_xy
        return frame[max(0, y - 50) : y + 74, max(0, x - 55) : x + 55, :3]

    def remember(self, frame: Frame, card: CardMatch) -> None:
        self.card = card
        self.patch = self.crop(frame, card).copy()
        self.timestamp = task_time.monotonic()

    def take(self, frame: Frame, key: str) -> CardMatch | None:
        card, self.card = self.card, None
        if card is None or frame is None or card.item_key != key or self.patch is None:
            return None
        if task_time.monotonic() - self.timestamp > 0.35:
            return None
        patch = self.crop(frame, card)
        if patch.size and patch.shape == self.patch.shape and cv2.absdiff(patch, self.patch).mean() < 2:
            return card
        return None


class _ShopStop(Exception):
    """Expected stop reason, reported together with already confirmed deals."""


@dataclass(frozen=True)
class _Round:
    key: str
    index: int
    total: int

    @property
    def label(self) -> str:
        return f"「{ITEM_CN_NAME[self.key]}」第 {self.index}/{self.total} 轮"


class _NetworkCheck(Protocol):
    def __call__(self, curr_frame: Frame, *, recover_to_shop: bool = False) -> tuple[bool, Frame, str]: ...


class _Unavailable(_ShopStop):
    def __init__(self, reason: str, offset: int):
        super().__init__(reason)
        self.offset = offset


def _locate_card(
    runtime: Runtime, vision: ShopBulkBuyVision, frame: Frame, key: str, cache: _CardCache, offset: int,
) -> tuple[CardMatch, int]:
    cached = cache.take(frame, key)
    if cached is not None:
        return cached, offset
    sx, sy = scroll_xy(runtime)
    for move in (0, -1, max(2, offset + 1)):
        if runtime.stopped:
            raise _ShopStop("manual_stop")
        if move:
            runtime.scroll(sx, sy, dy=240 * move, steps=3 * abs(move), post_delay=0.45)
            offset = offset + 1 if move < 0 else 0
            frame = runtime.capture()
        frame, card = _recheck_card(runtime, vision, frame, key)
        if runtime.stopped:
            raise _ShopStop("manual_stop")
        if card is not None:
            if card.sold_out:
                runtime.log(f"「{ITEM_CN_NAME[key]}」复查后仍偏暗，不能据此确认售罄。")
                raise _Unavailable("card_dim", offset)
            return card, offset
    runtime.log(f"未找到「{ITEM_CN_NAME[key]}」商品卡片。")
    diagnose = getattr(vision, "diagnose_item_card", None)
    if callable(diagnose):
        runtime.log(f"[shop_bulk_buy] 卡片识别失败诊断（{key}）：{diagnose(frame, key)}", detail=True)
    raise _Unavailable("card_missing", offset)


def _open_item(
    runtime: Runtime, vision: ShopBulkBuyVision, check_network: _NetworkCheck, order: _Round, card: CardMatch,
) -> tuple[PurchaseModal, Frame, int | None]:
    if runtime.stopped:
        raise _ShopStop("manual_stop")
    runtime.click(*card.center_xy, post_delay=0.30)
    started = task_time.monotonic()
    deadline = started + 2.8
    retried = False
    last_frame: Frame | None = None
    while not runtime.stopped and task_time.monotonic() < deadline:
        ok, frame, reason = check_network(runtime.capture(), recover_to_shop=False)
        if not ok:
            raise _ShopStop(reason)
        last_frame = frame
        modal = vision.detect_purchase_modal(frame)
        if modal is not None:
            stock: list[int | None] = []
            valid, reason = vision.validate_modal_for_item(
                frame, modal, order.key, runtime=runtime, stock_out=stock
            )
            if runtime.stopped:
                raise _ShopStop("manual_stop")
            if not valid:
                runtime.click(*modal.cancel_xy, post_delay=0.4)
                runtime.log(f"{order.label}商品校验失败（{reason}）。")
                if reason == "preview_mismatch":
                    diagnose_prev = getattr(vision, "diagnose_modal_preview", None)
                    if callable(diagnose_prev):
                        runtime.log(
                            f"[shop_bulk_buy] 弹窗预览校验失败诊断（{order.key}）：{diagnose_prev(frame, modal)}",
                            detail=True,
                        )
                raise _ShopStop("forbidden_modal" if reason == "forbidden_modal_keyword" else "modal_verify_failed")
            return modal, frame, stock[0] if stock else None
        if vision.detect_unexpected_dialog_cancel(frame) is not None or _frame_has_forbidden_text(runtime, frame):
            _cancel_if_safe(runtime, vision, frame)
            raise _ShopStop("forbidden_modal")
        if not retried and task_time.monotonic() - started >= 1.2:
            current = vision.find_item_card(frame, order.key)
            if (
                current
                and not current.sold_out
                and _same_position(card.center_xy, current.center_xy)
                and not vision.is_reward_overlay(frame, runtime=runtime)
                and _ensure_grocery_tab_active(runtime, vision, frame, allow_switch=False)[0]
                and not runtime.stopped
            ):
                retried = True
                runtime.click(*current.center_xy, post_delay=0.30)
                continue
        runtime.sleep(0.12)
    if not runtime.stopped:
        diagnose = getattr(vision, "diagnose_purchase_modal", None)
        if callable(diagnose) and last_frame is not None:
            runtime.log(
                f"[shop_bulk_buy] 购买弹窗识别超时诊断（{order.key}）：{diagnose(last_frame)}",
                detail=True,
            )
    raise _ShopStop("manual_stop" if runtime.stopped else "modal_open_timeout")


def _prepare_quantity(
    runtime: Runtime, vision: ShopBulkBuyVision, order: _Round, modal: PurchaseModal, modal_frame: Frame,
) -> tuple[PurchaseModal, Frame]:
    item_key = order.key
    # Drag only once. The track and disabled [+] may settle on different
    # frames; do not drag back across a slider that is already full.
    runtime.swipe(
        *modal.slider_left_xy, *modal.slider_right_xy,
        duration_ms=160, end_hold_ms=120, post_delay=0.15,
    )
    slider_frame = modal_frame
    post_modal = None
    slider_ok = False
    for attempt in range(3):
        if runtime.stopped:
            break
        if attempt:
            # Only correct a slider on a still-visible, matching item.
            if post_modal is None or not vision.match_modal_preview(slider_frame, post_modal, item_key):
                break
            target = post_modal.slider_right_xy if attempt == 1 else post_modal.plus_btn_xy
            runtime.click(*target, post_delay=0.15)
        for poll in range(4):
            if poll:
                runtime.sleep(0.10)
            if runtime.stopped:
                break
            slider_frame = runtime.capture()
            post_modal = vision.detect_purchase_modal(slider_frame)
            if post_modal is not None and vision.is_slider_at_max(slider_frame, post_modal):
                slider_ok = True
                break
        if slider_ok:
            break

    if runtime.stopped:
        raise _ShopStop("manual_stop")
    if not slider_ok or post_modal is None:
        _cancel_if_safe(runtime, vision, slider_frame)
        raise _ShopStop("slider_not_max")
    if not vision.match_modal_preview(slider_frame, post_modal, item_key):
        runtime.click(*post_modal.cancel_xy, post_delay=0.40)
        raise _ShopStop("modal_verify_failed")
    return post_modal, slider_frame


def _submit_once(
    runtime: Runtime, vision: ShopBulkBuyVision, reward_page: RewardPage | None,
    _check_network: _NetworkCheck, order: _Round, post_modal: PurchaseModal, before: int | None,
) -> None:
    """One submission. Neither the wait nor recovery can resubmit."""
    if runtime.stopped:
        raise _ShopStop("manual_stop")
    abort_reason = ""
    runtime.click(post_modal.buy_xy[0], post_modal.buy_xy[1], post_delay=0.25)
    buy_deadline = task_time.monotonic() + BUY_SETTLE_TIMEOUT_SEC
    modal_closed_at: float | None = None
    saw_reward = False
    while not runtime.stopped:
        chk = runtime.capture()
        net_ok, chk, net_reason = _check_network(chk, recover_to_shop=False)
        if not net_ok:
            abort_reason = net_reason
            break

        if vision.is_reward_overlay(chk, reward_page=reward_page, runtime=runtime):
            saw_reward = True
            break

        still_modal = vision.detect_purchase_modal(chk)
        now_b = task_time.monotonic()
        if still_modal is not None:
            modal_closed_at = None
            if _frame_has_forbidden_text(runtime, chk):
                runtime.click(still_modal.cancel_xy[0], still_modal.cancel_xy[1], post_delay=0.35)
                abort_reason = "insufficient_or_rejected"
                break
            if now_b >= buy_deadline:
                runtime.click(still_modal.cancel_xy[0], still_modal.cancel_xy[1], post_delay=0.35)
                abort_reason = "insufficient_or_rejected"
                break
        else:
            unexpected_cancel = vision.detect_unexpected_dialog_cancel(chk)
            if unexpected_cancel is not None or _frame_has_forbidden_text(runtime, chk):
                if unexpected_cancel is not None and unexpected_cancel[0] >= 0:
                    runtime.click(unexpected_cancel[0], unexpected_cancel[1], post_delay=0.35)
                abort_reason = "insufficient_or_rejected"
                break
            if modal_closed_at is None:
                modal_closed_at = now_b
            if now_b >= buy_deadline or (now_b - modal_closed_at) >= REWARD_CONFIRM_GRACE_AFTER_CLOSE_SEC:
                abort_reason = "reward_not_confirmed"
                break

        runtime.sleep(0.18)

    if runtime.stopped:
        raise _ShopStop("manual_stop")
    if saw_reward:
        return
    if abort_reason != "reward_not_confirmed":
        raise _ShopStop(abort_reason or "reward_not_confirmed")
    if before is None:
        runtime.log(f"{order.label}未读到购买前库存，仅等待延迟结算，不补买。")
    else:
        runtime.log(f"{order.label}未见结算，核对购买前库存 {before}。")
    if not _verify_missing_reward(runtime, vision, reward_page, order.key, before):
        runtime.log("未能确认增加 10 份，本轮未计入，停止且不补买。")
        raise _ShopStop("manual_stop" if runtime.stopped else "reward_not_confirmed")


def _purchase_item(
    runtime: Runtime, vision: ShopBulkBuyVision, reward_page: RewardPage | None, check_network: _NetworkCheck,
    key: str, loops: int, counts: dict[str, int],
) -> int:
    cache = _CardCache()
    offset = 0
    for index in range(1, loops + 1):
        if runtime.stopped:
            raise _ShopStop("manual_stop")
        order = _Round(key, index, loops)
        ok, frame, reason = check_network(runtime.capture(), recover_to_shop=True)
        if not ok:
            raise _ShopStop(reason)
        card, offset = _locate_card(runtime, vision, frame, key, cache, offset)
        modal, frame, before = _open_item(runtime, vision, check_network, order, card)
        modal, frame = _prepare_quantity(runtime, vision, order, modal, frame)
        if before is None and callable(getattr(runtime, "ocr", None)):
            before = _stock_crop(runtime, frame, modal)
        _submit_once(runtime, vision, reward_page, check_network, order, modal, before)
        counts[key] += 1
        if not _wait_shop_return(runtime, vision, reward_page, key, cache, final=index == loops):
            raise _ShopStop("manual_stop" if runtime.stopped else "shop_return_timeout")
        if index % 5 == 0 or index == loops:
            runtime.log(f"【{ITEM_CN_NAME[key]}】已购买 {index}/{loops} 次。")
    return offset


def run_shop_bulk_buy(
    runtime: Runtime,
    params: dict[str, Any],
    *,
    vision: ShopBulkBuyVision | None = None,
    reward_page=None,
    network_guard: NetworkReconnectGuard | None = None,
) -> ShopBulkBuyResult:
    """Execute the bulk grocery purchase state machine on `runtime`."""
    vision = vision or ShopBulkBuyVision(
        horizontal_scale_fn=lambda: runtime_display_scales(runtime)[1],
        vertical_scale_fn=lambda: runtime_display_scales(runtime)[0],
    )
    if not vision.ready:
        runtime.log("缺少商店批量购买食材模板（resource/image/exploration/shop_*_icon.png），任务无法启动。")
        return ShopBulkBuyResult(False, 0, 0, {}, stop_reason="missing_templates")

    reward_page = (
        reward_page
        if reward_page is not None
        else vision.get_reward_page(reward_page_cls=RewardPage)
    )
    if network_guard is None and getattr(runtime, "context", None) is not None:
        network_guard = NetworkReconnectGuard.from_context(runtime.context, params=params)

    selected_items, loops = _parse_shop_params(params or {})
    if not selected_items:
        runtime.log("未勾选任何要购买的食材（肉 / 蛋 / 奶），商店批量购买安全结束。")
        return ShopBulkBuyResult(True, loops, 0, {}, stop_reason="no_items_selected")

    completed_counts: dict[str, int] = {k: 0 for k in selected_items}
    items_cn = "、".join(ITEM_CN_NAME[k] for k in selected_items)
    runtime.log(f"商店批量购买食材已启动：将依次购买【{items_cn}】，每种循环 {loops} 次（单次拉满 10 份）。")

    def _check_network(curr_frame: Frame, *, recover_to_shop: bool = False) -> tuple[bool, Frame, str]:
        if network_guard is None:
            return (True, curr_frame, "")
        net_res = network_guard.check_and_recover(runtime, curr_frame, require_visual_hint=True)
        match net_res:
            case NetworkFatal():
                return (False, curr_frame, "network_disconnect")
            case NetworkStopped():
                return (False, curr_frame, "manual_stop")
            case NetworkRecovered() | NetworkOk() if runtime.stopped:
                return (False, curr_frame, "manual_stop")
            case NetworkRecovered():
                after_frame = runtime.capture()
                if not recover_to_shop:
                    return (False, after_frame, "network_reconnected_shop_closed")
                in_shop, checked_frame, _ = _ensure_grocery_tab_active(runtime, vision, after_frame, allow_switch=True)
                if not in_shop:
                    return (False, checked_frame, "network_reconnected_shop_closed")
                return (True, checked_frame, "")
            case NetworkOk():
                return (True, curr_frame, "")
            case _ as unreachable:
                assert_never(unreachable)

    # 1. Pre-flight: network recovery + clean residual reward/dialog overlays
    frame = runtime.capture()
    net_ok, frame, net_reason = _check_network(frame, recover_to_shop=True)
    if not net_ok:
        runtime.log("商店批量购买前检测到网络异常或已退回主世界，任务已安全停止。")
        return ShopBulkBuyResult(False, loops, 0, completed_counts, stop_reason=net_reason)

    for _ in range(3):
        if runtime.stopped:
            return ShopBulkBuyResult(False, loops, 0, completed_counts, stop_reason="manual_stop")
        if vision.is_reward_overlay(frame, reward_page=reward_page, runtime=runtime):
            runtime.log("检测到残留「获得物品」结算画面，先点击关闭。", detail=True)
            runtime.click(SAFE_DISMISS_XY[0], SAFE_DISMISS_XY[1], post_delay=0.50)
            frame = runtime.capture()
            continue
        if _cancel_if_safe(runtime, vision, frame):
            runtime.log("检测到残留弹窗，已点击「取消」回到商店。", detail=True)
            frame = runtime.capture()
            continue
        break

    # 2. Strictly confirm we are on the Groceries (`杂货小物`) tab before any card interaction
    tab_ok, frame, tab_reason = _ensure_grocery_tab_active(runtime, vision, frame, allow_switch=True)
    if not tab_ok:
        if tab_reason == "wrong_shop_tab":
            runtime.log("当前不在「杂货小物」商店页签且未能切换成功，为防误买其他页签商品已停止任务。")
        else:
            runtime.log("未检测到杂货商店界面，请先在游戏内打开商店「杂货小物」页面后再运行。")
        return ShopBulkBuyResult(False, loops, 0, completed_counts, stop_reason=tab_reason or "shop_not_found")

    abort_reason = ""
    scroll_offset = 0

    try:
        for key in selected_items:
            if runtime.stopped:
                raise _ShopStop("manual_stop")
            if scroll_offset:
                sx, sy = scroll_xy(runtime)
                runtime.scroll(sx, sy, dy=240 * scroll_offset, steps=3 * scroll_offset, post_delay=0.45)
            try:
                scroll_offset = _purchase_item(
                    runtime, vision, reward_page, _check_network, key, loops, completed_counts
                )
            except _Unavailable as unavailable:
                scroll_offset = unavailable.offset
                abort_reason = abort_reason or str(unavailable)
                runtime.log(f"跳过「{ITEM_CN_NAME[key]}」剩余轮次，已成交 {completed_counts[key]}/{loops} 次。")
                if key != selected_items[-1]:
                    current = runtime.capture()
                    if (
                        vision.is_reward_overlay(current, reward_page=reward_page, runtime=runtime)
                        or vision.detect_purchase_modal(current) is not None
                        or vision.detect_unexpected_dialog_cancel(current) is not None
                        or not _ensure_grocery_tab_active(runtime, vision, current, allow_switch=False)[0]
                    ):
                        raise _ShopStop("shop_return_timeout")
    except _ShopStop as stop:
        abort_reason = str(stop)

    total_deals = sum(completed_counts.values())
    parts = [f"{ITEM_CN_NAME[k]} ×{completed_counts[k]} 次" for k in selected_items]
    summary = "、".join(parts)
    if runtime.stopped:
        abort_reason = "manual_stop"
    if abort_reason:
        if abort_reason == "manual_stop":
            runtime.log(f"商店批量购买已手动停止：{summary}（共成交 {total_deals} 次）。")
        else:
            reason_cn = {
                "card_dim": "商品卡片持续偏暗",
                "card_missing": "未找到商品卡片",
                "modal_open_timeout": "等待购买弹窗超时",
                "forbidden_modal": "遇到非预期弹窗或禁用词",
                "slider_not_max": "未确认购买数量已拉满",
                "modal_verify_failed": "商品弹窗校验失败",
                "insufficient_or_rejected": "余额不足或购买被拒绝",
                "shop_return_timeout": "未确认结算关闭并返回商店",
                "reward_not_confirmed": "无法确认本轮成交",
                "network_disconnect": "网络连接中断",
                "network_reconnected_shop_closed": "重连后无法确认商店状态",
            }.get(abort_reason, "未确认商店状态")
            runtime.log(f"商店批量购买未全部完成：{reason_cn}（{abort_reason}），{summary}（共成交 {total_deals} 次）。")
        return ShopBulkBuyResult(False, loops, total_deals, completed_counts, stop_reason=abort_reason)

    runtime.log(f"商店批量购买完成：{summary}（共成交 {total_deals} 次）。")
    return ShopBulkBuyResult(True, loops, total_deals, completed_counts, stop_reason="")


@agent_action("obsyc.shop_bulk_buy")
class ShopBulkBuyAction(CustomAction):
    """Standalone bulk grocery purchase loop for 《星布谷地》."""

    def run(self, context, argv):
        params = parse_custom_param(getattr(argv, "custom_action_param", None), "商店批量购买参数")
        runtime = Runtime(context, allow_background=False)
        vision = ShopBulkBuyVision(
            horizontal_scale_fn=lambda: runtime_display_scales(runtime)[1],
            vertical_scale_fn=lambda: runtime_display_scales(runtime)[0],
        )
        reward_page = RewardPage(
            horizontal_scale_fn=lambda: runtime_display_scales(runtime)[1],
            vertical_scale_fn=lambda: runtime_display_scales(runtime)[0],
        )
        network_guard = NetworkReconnectGuard.from_context(getattr(runtime, "context", context), params=params)
        result = run_shop_bulk_buy(
            runtime,
            params,
            vision=vision,
            reward_page=reward_page,
            network_guard=network_guard,
        )

        record_task_metrics(
            loops=result.loops,
            total_deals=result.total_deals,
            meat_deals=result.counts.get("meat", 0),
            egg_deals=result.counts.get("egg", 0),
            milk_deals=result.counts.get("milk", 0),
            stop_reason=result.stop_reason,
        )
        return result.succeeded

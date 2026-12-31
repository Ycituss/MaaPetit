"""Automated Glenn's Goods daily-caught fish selection action (MVP: never clicks sell confirm).

Reads today's 06:00 server time game-day fishing ledger for the current account, scans the
4-column Creatures (`生物`) inventory grid in Glenn's Goods sell screen, selects eligible
slots, adjusts quantities to satisfy per-(species, star) reservations and optional daily
quotas, and stops with items selected for manual review.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from obsyc.custom_action import CustomAction

from obsyc.agent.client_config import parse_custom_param
from obsyc.agent.daily.clock import server_day_key
from obsyc.agent.daily.runtime import Runtime
from obsyc.agent.fishing_stats import (
    TodayFishingRecord,
    detect_account_key,
    is_multi_account_stats_enabled,
    load_today_fishing_record,
)
from obsyc.agent.glenn_goods import (
    deselect_slot as _deselect_slot,
    is_supported_16x9_viewport as _is_supported_16x9_viewport,
    safe_click as _safe_click,
)
from obsyc.agent.glenn_sell_plan import (
    SKIP_REASON_ZH,
    GlennSellConfig,
    GlennSellPlanner,
    GlennSellSummary,
    QuotaMode,
    SkipReason,
    SlotDecision,
    SlotObservation,
    is_aquatic_category,
)
from obsyc.agent.glenn_sell_vision import (
    BUBBLE_SLIDER_MIN_XY,
    CREATURE_TAB_XY,
    GRID_SCROLL_XY,
    GridSlot,
    compute_grid_fingerprint,
    detect_grid_slots,
    detect_tile_selected,
    grid_frames_similar,
    inspect_detail_bubble,
    is_creature_tab_selected,
    is_glenn_sell_screen,
    read_selected_quantity,
    read_tile_stack_count,
    slot_visual_signature,
)
from obsyc.agent.img_types import F32Array, Frame
from obsyc.agent.registration import agent_action
from obsyc.agent.telemetry import record_task_metrics

MAX_SCROLL_PAGES = 25
SCROLL_DY = -120
SCROLL_STEPS = 5
SCROLL_POST_DELAY_S = 0.45
SWIPE_START_Y = 540
SWIPE_END_Y = 240
SWIPE_DURATION_MS = 450
SWIPE_END_HOLD_MS = 120
STAGNANT_SCROLL_LIMIT = 2
MAX_ADJUST_ROUNDS = 25
MAX_CLICKS_PER_ROUND = 7
SLIDER_JUMP_MIN_DIFF = 10
NON_AQUATIC_TAIL_STOP_STREAK = 12
ROW_SIGNATURE_MAD_THRESHOLD = 5.5
UID_DETECT_MAX_ATTEMPTS = 3
UID_DETECT_RETRY_DELAY_S = 0.25

SlotCategoryOutcome = Literal["aquatic", "non_aquatic", "unknown"]


@dataclass(frozen=True)
class GlennSellRunResult:
    """Outcome of a single Glenn's Goods auto-selection run."""

    succeeded: bool
    stop_reason: str
    summary: GlennSellSummary | None = None


def _row_signature(frame: Frame, row_slots: list[GridSlot]) -> F32Array:
    """Concatenate visual signatures across one grid row for scroll-overlap deduplication."""
    sigs = [slot_visual_signature(frame, slot) for slot in row_slots]
    return np.concatenate([s.ravel() for s in sigs])


def _row_already_seen(row_sig: F32Array, seen_rows: list[F32Array]) -> bool:
    for prev in seen_rows:
        if prev.shape == row_sig.shape and float(np.mean(np.abs(row_sig - prev))) <= ROW_SIGNATURE_MAD_THRESHOLD:
            return True
    return False


def _adjust_quantity_to_target(
    runtime: Any,
    slot: GridSlot,
    *,
    initial_qty: int,
    target_qty: int,
    minus_xy: tuple[int, int],
    plus_xy: tuple[int, int],
    slider_min_xy: tuple[int, int] = BUBBLE_SLIDER_MIN_XY,
) -> bool:
    """Adjust selected quantity via optional slider-min jump + `-`/`+` stepping, verifying OCR == `target_qty`."""
    current_qty: int | None = initial_qty
    if current_qty == target_qty:
        return True

    # Optimization: when target is much smaller than current stock and closer to 1,
    # click the leftmost end of the arc slider first to jump near 1, then fine-tune with `+`/`-`.
    if (
        current_qty - target_qty > SLIDER_JUMP_MIN_DIFF
        and target_qty < (current_qty // 2)
        and not runtime.stopped
    ):
        _safe_click(runtime, slider_min_xy[0], slider_min_xy[1], post_delay=0.28)
        if not runtime.stopped:
            jump_frame = runtime.capture()
            jumped_qty = read_selected_quantity(runtime, jump_frame, slot)
            if jumped_qty is not None and 1 <= jumped_qty < current_qty:
                current_qty = jumped_qty
                if current_qty == target_qty:
                    return True

    for _ in range(MAX_ADJUST_ROUNDS):
        if runtime.stopped:
            return False
        if current_qty is None:
            return False
        diff = current_qty - target_qty
        if diff == 0:
            return True
        if diff > 0:
            clicks = min(diff, MAX_CLICKS_PER_ROUND)
            for idx in range(clicks):
                if runtime.stopped:
                    return False
                delay = 0.25 if idx == clicks - 1 else 0.10
                _safe_click(runtime, minus_xy[0], minus_xy[1], post_delay=delay)
        else:
            clicks = min(-diff, MAX_CLICKS_PER_ROUND)
            for idx in range(clicks):
                if runtime.stopped:
                    return False
                delay = 0.25 if idx == clicks - 1 else 0.10
                _safe_click(runtime, plus_xy[0], plus_xy[1], post_delay=delay)

        frame = runtime.capture()
        current_qty = read_selected_quantity(runtime, frame, slot)
        if current_qty == target_qty:
            return True
    return False


def _ensure_creature_tab(runtime: Any, frame: Frame) -> Frame | None:
    """Ensure the `生物` (Creatures) tab is active, clicking the 3rd sidebar icon if needed."""
    if is_creature_tab_selected(runtime, frame):
        return frame
    runtime.log("格连商店当前不在「生物」页签，尝试切换至「生物」页签。")
    _safe_click(runtime, CREATURE_TAB_XY[0], CREATURE_TAB_XY[1], post_delay=0.55)
    if runtime.stopped:
        return None
    updated = runtime.capture()
    if is_creature_tab_selected(runtime, updated):
        return updated
    runtime.log("切换至「生物」页签失败，已安全退出。")
    return None


def _scroll_grid_page(runtime: Any, prev_frame: Frame) -> tuple[Frame, bool]:
    """Scroll the inventory grid using a 3-stage fallback: scroll_in_place -> scroll -> swipe.

    Under Windows Win32Controller Seize mode, plain `scroll()` can bounce the pointer to
    `(0, 0)` without scrolling the grid, whereas `scroll_in_place()` keeps the pointer over
    the grid. Returns `(latest_frame, moved)`.
    """
    prev_fp = compute_grid_fingerprint(prev_frame)
    latest_frame = prev_frame
    sx, sy = GRID_SCROLL_XY

    scroll_in_place = getattr(runtime, "scroll_in_place", None)
    if callable(scroll_in_place) and not runtime.stopped:
        ok = bool(scroll_in_place(sx, sy, dy=SCROLL_DY, steps=SCROLL_STEPS))
        if ok and not runtime.stopped:
            sleep_fn = getattr(runtime, "sleep", None)
            if callable(sleep_fn):
                sleep_fn(SCROLL_POST_DELAY_S)
            if not runtime.stopped:
                latest_frame = runtime.capture()
                if not grid_frames_similar(prev_fp, compute_grid_fingerprint(latest_frame)):
                    return (latest_frame, True)

    scroll_fn = getattr(runtime, "scroll", None)
    if callable(scroll_fn) and not runtime.stopped:
        scroll_fn(
            sx,
            sy,
            dy=SCROLL_DY,
            steps=SCROLL_STEPS,
            post_delay=SCROLL_POST_DELAY_S,
        )
        if not runtime.stopped:
            latest_frame = runtime.capture()
            if not grid_frames_similar(prev_fp, compute_grid_fingerprint(latest_frame)):
                return (latest_frame, True)

    swipe_fn = getattr(runtime, "swipe", None)
    if callable(swipe_fn) and not runtime.stopped:
        swipe_fn(
            sx,
            SWIPE_START_Y,
            sx,
            SWIPE_END_Y,
            duration_ms=SWIPE_DURATION_MS,
            end_hold_ms=SWIPE_END_HOLD_MS,
            post_delay=SCROLL_POST_DELAY_S,
        )
        if not runtime.stopped:
            latest_frame = runtime.capture()
            if not grid_frames_similar(prev_fp, compute_grid_fingerprint(latest_frame)):
                return (latest_frame, True)

    return (latest_frame, False)


def _detect_account_key_with_retry(
    runtime: Any,
    frame: Frame,
    *,
    root: Path | None = None,
    max_attempts: int = UID_DETECT_MAX_ATTEMPTS,
) -> tuple[str | None, Frame]:
    """Detect bottom-right UID on the Glenn sell screen with light retries for light-beige contrast."""
    latest_frame = frame
    attempts = max(1, int(max_attempts))
    for attempt in range(attempts):
        if runtime.stopped:
            return (None, latest_frame)
        if attempt > 0:
            sleep_fn = getattr(runtime, "sleep", None)
            if callable(sleep_fn):
                sleep_fn(UID_DETECT_RETRY_DELAY_S)
            if runtime.stopped:
                return (None, latest_frame)
            latest_frame = runtime.capture()
            if runtime.stopped:
                return (None, latest_frame)
        detected = detect_account_key(runtime, frame=latest_frame, root=root)
        if detected:
            return (detected, latest_frame)
    return (None, latest_frame)


def _group_slots_by_row(slots: list[GridSlot]) -> list[list[GridSlot]]:
    by_row: dict[int, list[GridSlot]] = {}
    for slot in slots:
        by_row.setdefault(slot.row, []).append(slot)
    return [sorted(by_row[row_idx], key=lambda s: s.col) for row_idx in sorted(by_row)]


def _process_single_slot(
    runtime: Any,
    frame: Frame,
    slot: GridSlot,
    planner: GlennSellPlanner,
) -> tuple[Frame, SlotCategoryOutcome, bool]:
    """Inspect one grid slot and either leave it verified-selected or fail-closed deselected.

    Returns `(latest_frame, category_outcome, deselect_failed)`. When `deselect_failed` is
    True, the caller must abort immediately and alert the user to manually review selection.
    """
    if slot.is_selected:
        planner.record_skip(SkipReason.ALREADY_SELECTED)
        if planner.config.quota_mode == QuotaMode.TODAY_QUOTA:
            runtime.log(
                f"提示：检测到格子 ({slot.row},{slot.col}) 在启动前已处于选中状态，已安全跳过未改动；"
                "当前为今日配额模式，该预选数量未计入配额扣减，请在点击出售前核对总数（或清空预选后重跑）。",
                detail=False,
            )
        return (frame, "unknown", False)

    if planner.config.exclude_undonated and slot.has_undonated_warn:
        planner.record_skip(SkipReason.UNDONATED)
        return (frame, "unknown", False)

    tile_stock = read_tile_stack_count(runtime, frame, slot)
    if tile_stock is not None and tile_stock <= planner.config.effective_reserve_count:
        planner.record_skip(SkipReason.RESERVE_LIMIT)
        return (frame, "unknown", False)

    _safe_click(runtime, slot.cx, slot.cy, post_delay=0.35)
    if runtime.stopped:
        return (frame, "unknown", False)

    after_click = runtime.capture()
    bubble = inspect_detail_bubble(runtime, after_click, slot)
    if bubble is None:
        if detect_tile_selected(after_click, slot.cx, slot.cy):
            deselected = _deselect_slot(runtime, slot)
            after_click = runtime.capture()
            if not deselected:
                runtime.log(
                    f"严重告警：格子 ({slot.row},{slot.col}) 未能识别详情气泡，且重试取消选中仍未确认成功！"
                    "已中止任务，请手动检查并取消多余勾选。",
                    detail=False,
                )
                if not runtime.stopped:
                    planner.record_skip(SkipReason.DESELECT_FAILED)
                    return (after_click, "unknown", True)
                return (after_click, "unknown", False)
        planner.record_skip(SkipReason.LOW_CONFIDENCE)
        return (after_click, "unknown", False)

    if is_aquatic_category(bubble.category):
        category_outcome: SlotCategoryOutcome = "aquatic"
    elif bubble.category and bubble.category.strip():
        category_outcome = "non_aquatic"
    else:
        category_outcome = "unknown"

    obs = SlotObservation(
        name=bubble.canonical_name or bubble.raw_name,
        category=bubble.category,
        stars=bubble.stars,
        stock=bubble.selected_qty,
        is_undonated=bubble.is_undonated or slot.has_undonated_warn,
        is_radiant=bubble.is_radiant,
        confidence_ok=True,
        tile_stock=tile_stock,
    )
    decision: SlotDecision = planner.evaluate(obs)
    if decision.action == "SKIP":
        reason = decision.reason or SkipReason.LOW_CONFIDENCE
        if detect_tile_selected(after_click, slot.cx, slot.cy):
            deselected = _deselect_slot(runtime, slot)
            after_click = runtime.capture()
            if not deselected:
                reason_zh = SKIP_REASON_ZH.get(reason, reason.value)
                runtime.log(
                    f"严重告警：格子 ({slot.row},{slot.col}) 跳过原因={reason_zh}，但重试取消选中仍未确认成功！"
                    "已中止任务，请手动检查并取消多余勾选。",
                    detail=False,
                )
                if not runtime.stopped:
                    planner.record_skip(SkipReason.DESELECT_FAILED)
                    return (after_click, category_outcome, True)
                return (after_click, category_outcome, False)
        planner.record_skip(reason)
        return (after_click, category_outcome, False)

    assert decision.stock is not None
    adjusted_ok = _adjust_quantity_to_target(
        runtime,
        slot,
        initial_qty=decision.stock,
        target_qty=decision.target_qty,
        minus_xy=bubble.minus_btn_xy,
        plus_xy=bubble.plus_btn_xy,
        slider_min_xy=bubble.slider_min_xy,
    )
    if not adjusted_ok:
        runtime.log(
            f"警告：{decision.canonical_name}({decision.stars}★) 调整数量至 {decision.target_qty} 校验失败，执行 Fail-Closed 取消选中。",
            detail=False,
        )
        deselected = _deselect_slot(runtime, slot)
        after_deselect = runtime.capture()
        if not deselected:
            runtime.log(
                f"严重告警：{decision.canonical_name}({decision.stars}★) 调数复核失败后，重试取消选中仍未确认成功！"
                "已中止任务，请手动检查并取消多余勾选。",
                detail=False,
            )
            if not runtime.stopped:
                planner.record_skip(SkipReason.DESELECT_FAILED)
                return (after_deselect, category_outcome, True)
            return (after_deselect, category_outcome, False)
        planner.record_skip(SkipReason.QUANTITY_VERIFY_FAILED)
        return (after_deselect, category_outcome, False)

    planner.commit_selection(decision)
    runtime.log(
        f"已勾选：{decision.canonical_name}({decision.stars}★) x{decision.target_qty} / 持有 {decision.stock}",
        detail=True,
    )
    return (runtime.capture(), category_outcome, False)


def run_glenn_auto_select_daily_fish(
    runtime: Any,
    params: dict[str, Any] | None = None,
    *,
    root: Path | None = None,
) -> GlennSellRunResult:
    """Execute the Glenn's Goods fish auto-selection loop (never clicks sell)."""
    config = GlennSellConfig.from_params(params)
    frame = runtime.capture()
    if runtime.stopped:
        return GlennSellRunResult(False, "manual_stop")

    is_16x9, detected_profile = _is_supported_16x9_viewport(runtime)
    if not is_16x9:
        runtime.log(
            f"格连自动勾选当前仅支持 16:9 画面比例（检测到 {detected_profile}），为避免坐标偏移误点已安全退出。",
            detail=False,
        )
        return GlennSellRunResult(False, "unsupported_display_profile")

    if not is_glenn_sell_screen(runtime, frame):
        runtime.log(
            "未检测到格连商店出售界面（需左上角「格连商店」与左下角「买东西」），请先打开格连商店出售页。"
        )
        return GlennSellRunResult(False, "not_glenn_sell_screen")

    if config.quota_mode == QuotaMode.ALL_SPECIES:
        record = TodayFishingRecord(
            day_key=server_day_key(),
            account_key="all_species",
            fish={},
            radiant_fish={},
            non_radiant_fish={},
            unidentified_catches=0,
            session_count=0,
        )
    else:
        account_key: str | None = None
        if is_multi_account_stats_enabled(root):
            account_key, frame = _detect_account_key_with_retry(runtime, frame, root=root)
            if runtime.stopped:
                return GlennSellRunResult(False, "manual_stop")
            if account_key is None:
                runtime.log(
                    "提示：已开启多账号钓鱼统计，但在格连商店出售页重试识别右下角账号 UID 失败（可能受浅色背景干扰），"
                    "将回退读取默认账号（default.json）的今日钓获记录；如记录不符请手动核对。",
                    detail=False,
                )
        record = load_today_fishing_record(account_key=account_key, root=root)
        if not record.has_records:
            runtime.log(
                f"今日（{record.day_key}）暂无可出售的非焕彩钓获记录，格连自动勾选已安全退出。"
            )
            return GlennSellRunResult(
                True,
                "no_today_records",
                summary=GlennSellPlanner(record, config).summary(),
            )

    tab_frame = _ensure_creature_tab(runtime, frame)
    if tab_frame is None:
        return GlennSellRunResult(False, "creature_tab_unavailable")
    frame = tab_frame

    planner = GlennSellPlanner(record, config)
    if config.quota_mode == QuotaMode.ALL_SPECIES:
        runtime.log(
            f"开始格连自动勾选（全部鱼种清仓模式，不依赖今日钓获记录，每格至少留存 {config.effective_reserve_count} 条，绝不自动点击出售）。"
        )
    else:
        runtime.log(
            f"开始格连自动勾选当日钓获鱼（日期 {record.day_key}，今日非焕彩鱼种 {len(planner.initial_quota)} 种共 {record.total_non_radiant} 条，模式 {config.quota_mode.value}，留存 {config.effective_reserve_count} 条，绝不自动点击出售）。"
        )

    seen_rows: list[F32Array] = []
    stagnant_scrolls = 0
    seen_any_aquatic = False
    consecutive_non_aquatic = 0
    tail_stopped = False
    deselect_failed = False

    for _page in range(MAX_SCROLL_PAGES):
        if runtime.stopped or not planner.has_pending_work or tail_stopped or deselect_failed:
            break

        slots = detect_grid_slots(frame)
        if not slots:
            break

        row_groups = _group_slots_by_row(slots)
        for row_slots in row_groups:
            if runtime.stopped or not planner.has_pending_work or tail_stopped or deselect_failed:
                break
            row_sig = _row_signature(frame, row_slots)
            if _row_already_seen(row_sig, seen_rows):
                continue
            for slot in row_slots:
                if runtime.stopped or not planner.has_pending_work or tail_stopped or deselect_failed:
                    break
                frame, outcome, failed_deselect = _process_single_slot(runtime, frame, slot, planner)
                if failed_deselect:
                    deselect_failed = True
                    break
                if outcome == "aquatic":
                    seen_any_aquatic = True
                    consecutive_non_aquatic = 0
                elif outcome == "non_aquatic" and seen_any_aquatic:
                    consecutive_non_aquatic += 1
                    if consecutive_non_aquatic >= NON_AQUATIC_TAIL_STOP_STREAK:
                        runtime.log(
                            f"已越过水生生物区进入非水生生物尾部（连续 {consecutive_non_aquatic} 格非水生生物），提前结束扫描。"
                        )
                        tail_stopped = True
                        break
            if deselect_failed:
                break
            seen_rows.append(row_sig)
            post_row_sig = _row_signature(frame, row_slots)
            if not _row_already_seen(post_row_sig, seen_rows):
                seen_rows.append(post_row_sig)

        if runtime.stopped or not planner.has_pending_work or tail_stopped or deselect_failed:
            break

        frame, moved = _scroll_grid_page(runtime, frame)
        if runtime.stopped:
            break
        if moved:
            stagnant_scrolls = 0
        else:
            stagnant_scrolls += 1
            if stagnant_scrolls >= STAGNANT_SCROLL_LIMIT:
                break

    summary = planner.summary()
    if deselect_failed:
        stop_reason = "deselect_failed"
        succeeded = False
    elif runtime.stopped:
        stop_reason = "manual_stop"
        succeeded = False
    else:
        stop_reason = "completed"
        succeeded = True
    runtime.log(summary.format_zh())
    return GlennSellRunResult(
        succeeded=succeeded,
        stop_reason=stop_reason,
        summary=summary,
    )


@agent_action("obsyc.glen_auto_select_daily_fish")
class GlennAutoSelectDailyFishAction(CustomAction):
    """Auto-select today's caught fish in Glenn's Goods without clicking the final sell button."""

    def run(self, context, argv):
        params = parse_custom_param(getattr(argv, "custom_action_param", None), "格连自动勾选当日钓获鱼参数")
        runtime = Runtime(context, allow_background=False)
        result = run_glenn_auto_select_daily_fish(runtime, params)
        record_task_metrics(
            selected_slots=result.summary.selected_slots if result.summary else 0,
            selected_total_qty=result.summary.selected_total_qty if result.summary else 0,
            stop_reason=result.stop_reason,
        )
        return result.succeeded

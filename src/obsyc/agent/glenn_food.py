"""Read individual servings in the shop's seven-column dish picker."""

from __future__ import annotations

import re
from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass

import cv2
import numpy as np

from obsyc.agent.glenn_food_view import ShopView
from obsyc.agent.glenn_sell_vision import (
    GridSlot,
    compute_grid_fingerprint,
    detect_grid_slots,
    grid_frames_similar,
    is_glenn_sell_screen,
    read_number,
    recognize_line,
    read_selected_quantity,
    slot_visual_signature,
)
from obsyc.agent.glenn_goods import safe_click
from obsyc.agent.img_types import Frame
from obsyc.agent.task_control import task_time


class Unreadable(ValueError):
    """A price, quantity or stack identity could not be verified."""


def require(condition: object, message: str) -> None:
    if not condition:
        raise Unreadable(message)


def wait_frame(rt: ShopView, ready: Callable[[Frame], bool], timeout: float = 0.7) -> Frame | None:
    """Return only an observed match. A stalled stream is never a new page."""
    deadline = task_time.monotonic() + timeout
    while task_time.monotonic() < deadline:
        rt.runtime.check_stopped()
        frame = rt.capture()
        if ready(frame):
            return frame
    return None


def require_frame(rt: ShopView, ready: Callable[[Frame], bool], message: str) -> Frame:
    frame = wait_frame(rt, ready)
    if frame is None:
        raise Unreadable(message)
    return frame


def wheel(rt: ShopView, x: int, y: int, ticks: int) -> Frame:
    require(rt.move(x, y), "无法定位滚动区域")
    # Let Unity see the new pointer position before sending the wheel event.
    rt.capture()
    require(rt.runtime.scroll_hovered(*rt.point(x, y), dy=120 * ticks), "滚动失败")
    return rt.capture()


def picker_open(frame: Frame) -> bool:
    # Both dark footer buttons and the light sheet. Never click a stale Confirm.
    return all(float(frame[y : y + 6, x : x + 6].mean()) < 105 for x, y in ((486, 550), (837, 550))) and all(
        float(frame[y : y + 6, x : x + 6].mean()) > 185 for x, y in ((303, 215), (962, 448), (635, 508))
    )


@dataclass(frozen=True)
class Cell:
    x: int
    y: int
    price: int


def read_price(rt: ShopView, patch: Frame) -> int:
    value, _ = read_number(rt.context, np.ascontiguousarray(patch), min_score=0.82)
    if not value:
        value, _ = read_number(rt.context, cv2.resize(patch, None, fx=3, fy=3), min_score=0.65)
    if not value:
        raise Unreadable("单价识别失败")
    return value


def read_price_row(rt: ShopView, patches: list[Frame]) -> list[int]:
    # The margins around each crop become spaces. Never infer missing separators.
    if len(patches) > 1:
        for text, score in recognize_line(rt.context, np.hstack(patches)):
            parts = text.split()
            if score >= 0.98 and len(parts) == len(patches) and all(re.fullmatch(r"[1-9][0-9]*", p) for p in parts):
                return [int(p) for p in parts]
    return [read_price(rt, patch) for patch in patches]


def price_coins(frame: Frame) -> list[tuple[int, int]]:
    hsv = cv2.cvtColor(frame[250:476, 300:975], cv2.COLOR_BGR2HSV)
    gold = cv2.inRange(hsv, np.array([12, 110, 165], np.uint8), np.array([32, 255, 255], np.uint8))
    return sorted(
        (int(y + 250 + h // 2), int(x + 300 + w))
        for x, y, w, h, area in cv2.connectedComponentsWithStats(gold)[2]
        if 13 < x < 644
        and 14 <= y <= 192
        and 14 <= w <= 21
        and 14 <= h <= 21
        and area >= 115
        and abs((x + w - 61 + 46) % 91.5 - 46) < 14
    )


def picker_aligned(coins: list[tuple[int, int]]) -> bool:
    return len(coins) == 14 and 293 <= coins[0][0] <= 294 and coins[-1][0] - coins[0][0] >= 106


def next_picker_page(rt: ShopView, previous_y: tuple[int, int], remaining: int) -> Frame:
    # A wheel step is 70 px, a row is ~106 px. Even identical pages
    # shift by 2-3 px. At the end Unity clamps the last row to y=435.
    def arrived(img: Frame) -> bool:
        if not picker_open(img):
            return False
        coins = price_coins(img)
        if remaining <= 14:
            return len(coins) >= remaining and 433 <= coins[-1][0] <= 437
        if len(coins) != 14:
            return False
        # Rounding can shift a single row by one pixel on the same page.
        top = coins[0][0] - previous_y[0]
        bottom = coins[-1][0] - previous_y[1]
        return 1 <= top <= 4 and 1 <= bottom <= 4 and top + bottom >= 3

    return require_frame(rt, arrived, "逐份列表未能确认翻页")


def price_rows(rt: ShopView, frame: Frame, remaining: int = 14) -> list[list[Cell]]:
    require(picker_open(frame), "未检测到逐份选择窗口")
    coins = price_coins(frame)
    crops: list[list[tuple[int, int, Frame]]] = []
    for y, right in coins:
        # The coin and the number are centered together, so the offset depends on digit count.
        dark = frame[y - 8 : y + 9, right + 1 : right + 49, 2] < 155
        cols = np.flatnonzero(dark.any(axis=0))
        if len(cols) < 3 or cols[0] > 6:
            continue
        width = int(cols[-1]) + 5
        patch = frame[y - 11 : y + 11, right + 1 : right + width + 1]
        require(np.count_nonzero((patch[:, :, 2] < 145).any(axis=1)) >= 8, "单价截断")
        if not crops or y - crops[-1][0][1] > 6:
            crops.append([])
        crops[-1].append((right - 10 + width // 2, y, patch))
    rows = []
    for row in crops[-((remaining + 6) // 7) :]:
        row.sort(key=lambda item: item[0])
        require(len(row) <= 7 and all(abs(x - (365 + i * 91.5)) < 12 for i, (x, _, _) in enumerate(row)), "逐份价格缺列")
        prices = read_price_row(rt, [patch for _, _, patch in row])
        rows.append([Cell(x, y, price) for (x, y, _), price in zip(row, prices, strict=True)])
    require(rows, "未找到单价")
    return rows


def checked(frame: Frame, cell: Cell) -> bool:
    # A selected serving has a bright circular border, outside the icon.
    x, y = cell.x, cell.y - 49
    patch = frame[y - 37 : y + 38, x - 37 : x + 38, 1]
    return int(np.count_nonzero(patch > 247)) > 540


def match_checks(rt: ShopView, cells: list[tuple[Cell, bool]]) -> None:
    if not cells:
        return
    for _ in range(3):
        frame = rt.capture()
        require(picker_open(frame), "逐份选择已关闭")
        pending = [cell for cell, wanted in cells if checked(frame, cell) != wanted]
        if not pending:
            return
        for cell in pending:
            # Moving to the next cell before Unity saw the button-up drags the list.
            require(rt.move(cell.x, cell.y - 49), "定位料理失败")
            rt.sleep(0.03)
            require(safe_click(rt, cell.x, cell.y - 49, post_delay=0.03), "调整勾选失败")
        if wait_frame(rt, lambda img: all(checked(img, c) == wanted for c, wanted in cells), 0.18) is not None:
            return
    raise Unreadable("个别份数未按方案勾选")


def servings(
    rt: ShopView,
    frame: Frame,
    count: int,
    total: int,
    keep: set[int] | None = None,
    expected: list[int] | None = None,
    dismiss: Callable[[], None] | None = None,
) -> list[int]:
    prices: list[int] = []
    # Three wheel ticks advance almost exactly two rows. At the lower stop the
    # final page overlaps. Anchor that page by the known stack size, not its text.
    while True:
        remaining = count - len(prices)
        # On read-only scans start the next scroll while Obsyc reads this frozen frame.
        advance = remaining > 14 and not keep
        if advance:
            require(picker_open(frame), "逐份选择已关闭")
            require(rt.runtime.scroll_hovered(*rt.point(641, 329), dy=-360), "逐份列表滚动失败")
        elif remaining <= 14 and dismiss is not None:
            # A scan always cancels the picker, even if the last frame fails OCR.
            require(picker_open(frame), "逐份选择已关闭")
            dismiss()
        rows = price_rows(rt, frame, remaining)
        checks = []
        if remaining > 14:
            require(len(rows) == 2 and all(len(row) == 7 for row in rows), "逐份列表页不完整")
        for row in rows:
            for cell in row:
                index = len(prices)
                if expected is not None:
                    require(index < len(expected) and expected[index] == cell.price, "单价已变化")
                if keep:
                    checks.append((cell, index not in keep))
                prices.append(cell.price)
        match_checks(rt, checks)
        if len(prices) >= count or remaining <= 14:
            break
        if not advance:
            wheel(rt, 641, 329, -3)
        bounds = min(c.y for c in rows[0]), max(c.y for c in rows[-1])
        frame = next_picker_page(rt, bounds, count - len(prices))
    require(len(prices) == count and sum(prices) == total, "逐份数量或总价不符")
    return prices


def normalize(name: str) -> str:
    return re.sub(r"[\W_]", "", name.casefold())


def read_stamina(text: str) -> int:
    energy = re.search(r"strength\s*[+＋]?\s*(\d+)|(\d+)\s*(?:力气|力氣|体力|體力)", text, re.IGNORECASE)
    if not energy:
        raise Unreadable("未读到体力")
    return int(energy[1] or energy[2])


def empty_selection(rt: ShopView, frame: Frame) -> bool:
    text = "".join(h.text for h in rt.ocr(frame=frame, roi=(635, 600, 220, 100)))
    return bool(re.search("选择出售物品|選擇出售物品|selectitems", normalize(text))) and not re.search(r"\d", text)


def filter_food(rt: ShopView) -> None:
    frame = rt.capture()
    require(is_glenn_sell_screen(rt, frame), "请在格连商店出售界面开始")
    require(empty_selection(rt, frame), "请先清空待售列表")

    def consumables(img: Frame) -> bool:
        # The selected category has a dark circular background behind the icon.
        y = img.shape[0] // 2 - 145
        return float((img[y - 22 : y + 22, 1196:1244, 1] < 100).mean()) > 0.35

    def menu_open(img: Frame) -> bool:
        return float((img[364:643, 853:1033, 1] < 100).mean()) > 0.5

    if not consumables(frame):
        require(safe_click(rt, 1220, 215, post_delay=0), "切换消耗品失败")
        require_frame(rt, consumables, "未进入消耗品")
    rt.panel = "filter"
    require(safe_click(rt, 948, 680, post_delay=0), "打开筛选失败")
    require_frame(rt, menu_open, "未打开筛选")
    frame = wheel(rt, 945, 520, -5)
    deadline = task_time.monotonic() + 1.5
    while True:
        hits = rt.ocr(frame=frame, roi=(840, 350, 214, 308))
        food = next((h for h in hits if normalize(h.text) in {"food", "食物", "食品", "料理", "美食"}), None)
        if food and 530 <= food.box[1] <= 560:
            break
        require(task_time.monotonic() < deadline and menu_open(frame), "未找到食物筛选")
        frame = rt.capture()
    require(safe_click(rt, 948, food.box[1] + food.box[3] // 2, post_delay=0), "筛选失败")
    require_frame(rt, lambda img: not menu_open(img), "筛选未关闭")
    rt.panel = "shop"
    # Choosing the active filter again preserves the previous scroll offset.
    for _ in range(20):
        before = rt.capture()
        frame = scroll_grid(rt, before, 10)
        if same_grid(before, frame):
            break
    else:
        raise Unreadable("背包未回到顶部")
    require(is_glenn_sell_screen(rt, frame), "商店界面已变化")


def grid_rows(frame: Frame) -> list[list[GridSlot]]:
    rows: dict[int, list[GridSlot]] = {}
    for s in detect_grid_slots(frame):
        rows.setdefault(s.row, []).append(s)
    return [
        row
        for row in rows.values()
        if min(s.cy for s in row) >= 78 and max(s.cy for s in row) <= frame.shape[0] - 110
    ]


def same_grid(before: Frame, after: Frame) -> bool:
    return grid_frames_similar(compute_grid_fingerprint(before), compute_grid_fingerprint(after))


def scroll_grid(rt: ShopView, before: Frame, ticks: int) -> Frame:
    # At either end Unity overscrolls and springs back. An unchanged first
    # capture means nothing until we have actually seen the list move.
    initial = compute_grid_fingerprint(before)
    for _ in range(2):
        frame = wheel(rt, 1035, 350, ticks)
        previous = initial
        moving = False
        stable = 0
        deadline = task_time.monotonic() + 1.2
        while task_time.monotonic() < deadline:
            rt.runtime.check_stopped()
            current = compute_grid_fingerprint(frame)
            moving |= not grid_frames_similar(initial, current)
            if moving and grid_frames_similar(previous, current, max_mad=1.0):
                stable += 1
                if stable >= 2 and grid_rows(frame):
                    return frame
            else:
                stable = 0
            previous = current
            frame = rt.capture()
        rt.runtime.check_stopped()
        require(not moving, "背包滚动未稳定")
        # A short list that fits entirely in the viewport may not bounce.
        rows = grid_rows(frame)
        if rows and rows[-1][0].cy < frame.shape[0] - 180 and same_grid(before, frame):
            return frame
    raise Unreadable("未能确认背包滚动")


def overlap(before: Frame, after: Frame, rows: list[list[GridSlot]], new: list[list[GridSlot]]) -> int:
    require(rows and new, "无法确认背包内容")
    if same_grid(before, after):
        require([len(row) for row in rows] == [len(row) for row in new], "背包格子识别不一致")
        return len(rows)
    # Five ticks move the inventory by 350 px, or less at the bottom.
    # Compare physical displacement before comparing repeated item icons.
    candidates = []
    for n in range(1, min(len(rows), len(new)) + 1):
        shift = rows[-n][0].cy - new[0][0].cy
        if not 0 < shift <= 356:
            continue
        errors = []
        for left, right in zip(rows[-n:], new[:n]):
            if len(left) != len(right) or abs(left[0].cy - right[0].cy - shift) > 6:
                break
            for a, b in zip(left, right):
                errors.append(
                    float(np.abs(slot_visual_signature(before, a) - slot_visual_signature(after, b)).mean())
                )
        else:
            if np.mean(errors) < 30:
                candidates.append((float(np.mean(errors)), n))
    candidates.sort()
    require(candidates, "背包翻页未能对齐")
    require(len(candidates) == 1 or candidates[1][0] - candidates[0][0] > 1, "背包翻页存在多个匹配位置")
    return candidates[0][1]


def grid(rt: ShopView, cursor: ScanCursor | None = None) -> Iterator[tuple[int, GridSlot]]:
    frame = rt.capture()
    rows = grid_rows(frame)
    skip = index = 0
    for _ in range(30):
        require(rows and all(len(row) == 4 for row in rows[:-1]), "背包格子不完整")
        for row in rows[skip:]:
            for slot in row:
                yield index, slot
                index += 1
        if cursor:
            cursor.clear(rt)
            # A missed cancel badge must not leave a hidden selection on an earlier page.
            before = require_frame(rt, lambda img: empty_selection(rt, img), "请检查残留勾选")
        else:
            before = rt.capture()
        frame = scroll_grid(rt, before, -5)
        new = grid_rows(frame)
        skip = overlap(before, frame, rows, new)
        if same_grid(before, frame):
            return
        rows = new
    raise Unreadable("背包滚动次数超限")


def amount(rt: ShopView, frame: Frame) -> int:
    # Price badge moves with the slider when selecting part of a stack.
    gold = cv2.inRange(
        cv2.cvtColor(frame[389:444, 600:865], cv2.COLOR_BGR2HSV),
        np.array([15, 110, 150], dtype=np.uint8),
        np.array([32, 255, 255], dtype=np.uint8),
    )
    for x, y, w, h, _ in cv2.connectedComponentsWithStats(gold)[2]:
        if w >= 44 and 22 <= h <= 39:
            roi = (int(x) + 625, int(y) + 389, int(w) - 24, int(h))
            value, _ = read_number(rt.context, frame, roi=roi, min_score=0.8)
            if value:
                return value
    raise Unreadable("未读到售价")


@dataclass(frozen=True)
class Dish:
    slot: int
    name: str
    stamina: int
    buff: bool
    perfect: bool
    prices: list[int]


def badges(frame: Frame, slot: GridSlot) -> tuple[bool, bool]:
    x, y = slot.cx, slot.cy
    hsv = cv2.cvtColor(frame[y - 31 : y - 10, x - 31 : x - 10], cv2.COLOR_BGR2HSV)
    buff = cv2.inRange(hsv, np.array([33, 85, 125], dtype=np.uint8), np.array([85, 255, 255], dtype=np.uint8))
    perfect = cv2.inRange(
        frame[y + 10 : y + 30, x - 30 : x - 10],
        np.array([150, 215, 242], dtype=np.uint8),
        np.array([230, 255, 255], dtype=np.uint8),
    )
    return cv2.countNonZero(buff) > 80, cv2.countNonZero(perfect) > 58


def selected(frame: Frame, slot: GridSlot) -> bool:
    # Orange fruit on a dark plate can satisfy the fish detector. Check the
    # actual cancel badge above the icon, including its width.
    x, y = slot.cx, slot.cy
    b, g, r = cv2.split(frame[y - 35 : y - 9, x - 2 : x + 33])
    orange = (r > 195) & (g < 157) & (b < 109)
    return bool(orange.sum() > 120 and orange.sum(axis=0).astype(bool).sum() >= 14)


def verify_released(rt: ShopView, slot: GridSlot) -> None:
    if wait_frame(rt, lambda img: not selected(img, slot), 0.32) is None:
        require(safe_click(rt, *slot.cancel_btn_xy, post_delay=0), "取消勾选失败")
        require(wait_frame(rt, lambda img: not selected(img, slot), 0.32) is not None, "无法确认已取消勾选")


def clear_slot(rt: ShopView, slot: GridSlot) -> None:
    if not rt.stopped:
        require(safe_click(rt, *slot.cancel_btn_xy, post_delay=0), "取消勾选失败")
        verify_released(rt, slot)


@dataclass
class ScanCursor:
    # Keep the detail panel open between adjacent stacks. Release the previous
    # stack only after the new one has focus. No selection crosses a page.
    previous: GridSlot | None = None

    @contextmanager
    def focus(self, rt: ShopView, slot: GridSlot) -> Generator[None, None, None]:
        previous, self.previous = self.previous, slot
        if previous is None:
            yield
            return
        # The new detail frame is immutable. Only the old badge needs a fresh frame.
        try:
            with rt.during_click(*previous.cancel_btn_xy):
                yield
        except Unreadable:
            # Retry may clear the new slot, so settle the old one first.
            rt.runtime.check_stopped()
            verify_released(rt, previous)
            raise
        verify_released(rt, previous)

    def clear(self, rt: ShopView) -> None:
        if self.previous:
            clear_slot(rt, self.previous)
            self.previous = None


def pick_servings(
    rt: ShopView,
    slot: GridSlot,
    count: int,
    total: int,
    keep: set[int],
    expected: list[int] | None,
) -> list[int]:
    # The slider removes earlier entries from the current selection.
    # Use it only as a starting point. Verify actual checks on every page.
    reduced_to_one = count - len(keep) + 2 < len(keep)
    if reduced_to_one:
        require(
            rt.runtime.swipe(
                *rt.point(812, 477), *rt.point(626, 471), duration_ms=140, end_hold_ms=60, post_delay=0.1
            ),
            "调整数量失败",
        )
        reduced = rt.capture()
        require(read_selected_quantity(rt, reduced, slot) == 1, "未能缩减至一份")
    require(safe_click(rt, 829, 531, post_delay=0), "打开逐份选择失败")
    rt.panel = "picker"

    pointer_ready = False

    def ready(img: Frame) -> bool:
        nonlocal pointer_ready
        if not picker_open(img):
            return False
        if count > 14 and not keep and not pointer_ready:
            require(rt.move(641, 329), "无法定位逐份列表")
            pointer_ready = True
            return False
        if img[220, 315, 1] < 225:
            return False
        coins = price_coins(img)
        if reduced_to_one and count > 14:
            return bool(coins)
        if count > 14:
            # While the picker scales in, both rows can be visible but the
            # wheel still goes to the opening animation. Wait for full pitch.
            return picker_aligned(coins)
        return len(coins) >= count and abs(coins[0][0] - 301) <= 1

    closing = False

    def cancel() -> None:
        nonlocal closing
        require(safe_click(rt, 521, 544, post_delay=0), "关闭逐份选择失败")
        closing = True

    confirm = False
    try:
        popup = require_frame(rt, ready, "未打开逐份选择")
        if reduced_to_one and count > 14:
            # The picker opens at the first checked serving, now the last row.
            wheel(rt, 641, 329, 3 * ((count + 13) // 14))

            def at_top(img: Frame) -> bool:
                # Scrolling back to the top clamps seven pixels lower than opening there.
                coins = price_coins(img)
                return len(coins) == 14 and 300 <= coins[0][0] <= 301

            popup = require_frame(rt, at_top, "逐份列表未回到顶部")
        prices = servings(rt, popup, count, total, keep, expected, cancel if expected is None and not keep else None)
        confirm = bool(keep)
    finally:
        if not rt.stopped:
            if not closing and picker_open(rt.capture()):
                require(safe_click(rt, 753 if confirm else 521, 544, post_delay=0), "关闭逐份选择失败")
            rt.panel = "shop"
            require_frame(rt, lambda img: not picker_open(img) and selected(img, slot), "逐份选择未关闭")
            rt.picker_closed = True
    return prices


def inspect(
    rt: ShopView,
    index: int,
    slot: GridSlot,
    names: dict[str, str],
    target: tuple[Dish, set[int]] | None = None,
    cursor: ScanCursor | None = None,
) -> Dish | None:
    before = rt.capture()
    require(not selected(before, slot), "发现已勾选物品")
    buff, perfect = badges(before, slot)
    if rt.picker_closed:
        # The dialog disappears before inventory buttons accept input. The next
        # icon starts enlarging as soon as the grid receives hover events.
        rt.picker_closed = False
        x, y = slot.cx, slot.cy
        icon = before[y - 25 : y + 25, x - 25 : x + 25]
        require(rt.move(x, y), "定位背包格子失败")
        wait_frame(rt, lambda img: cv2.absdiff(icon, img[y - 25 : y + 25, x - 25 : x + 25]).mean() > 1.5, 0.3)
    for _ in range(2):
        require(safe_click(rt, slot.cx, slot.cy, post_delay=0), "选中失败")
        frame = wait_frame(rt, lambda img: selected(img, slot), 0.32)
        if frame is not None:
            break
    else:
        raise Unreadable("无法确认选中状态")
    retain = False
    try:
        opening = not cursor or not cursor.previous
        with cursor.focus(rt, slot) if cursor else nullcontext():
            if opening:
                frame = require_frame(rt, lambda img: img[224, 587, 1] > 170, "未显示料理详情")
            hits = sorted(
                rt.ocr(frame=frame[187:327, 550:872].copy(), roi=(0, 0, 322, 140)), key=lambda hit: hit.box[1]
            )
            label = "".join(h.text for h in hits if h.box[1] < 57)
            name = names.get(normalize(label))
            if not name:
                # Short Chinese titles can merge with the divider in the larger crop.
                # The first title can still be sliding when the panel becomes legible.
                source = rt.capture() if opening else frame
                title = rt.ocr(frame=source[187:247, 570:880].copy(), roi=(0, 0, 310, 60))
                name = names.get(normalize("".join(hit.text for hit in title)))
                if not name:
                    return None
            stamina = read_stamina(" ".join(h.text for h in hits))
            count = read_selected_quantity(rt, frame, slot)
            if not count or count > 99 or not stamina:
                raise Unreadable(f"{label} 数量或体力异常")
            total = amount(rt, frame)
        keep: set[int] = set()
        expected = None
        if target:
            old, keep = target
            require(
                (name, stamina, buff, perfect, count, total)
                == (old.name, old.stamina, old.buff, old.perfect, len(old.prices), sum(old.prices)),
                "库存属性或价格已变化",
            )
            if len(keep) == count:
                # Reserve witness only. Quantity and strength are verified;
                # finally deselects this stack without opening its price picker.
                return old
            expected = old.prices
        prices = [total]
        if count > 1:
            prices = pick_servings(rt, slot, count, total, keep, expected)
            if target:
                frame = rt.capture()
        if target:
            require(
                read_selected_quantity(rt, frame, slot) == count - len(keep)
                and amount(rt, frame) == sum(p for i, p in enumerate(prices) if i not in keep),
                f"第 {index + 1} 格勾选数量或售价与方案不符",
            )
            retain = True
        return Dish(index, name, stamina, buff, perfect, prices)
    finally:
        if not retain and not rt.stopped and cursor is None and rt.panel == "shop":
            require_frame(rt, lambda img: not picker_open(img) and selected(img, slot), "请检查待售列表")
            clear_slot(rt, slot)

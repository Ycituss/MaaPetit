"""Explore pending cooking cards through the visible Windows cooking UI."""
from uuid import uuid4
from obsyc.agent.cooking.text import CookingText
from obsyc.agent import diagnostics
from obsyc.agent.progress_overlay import progress_overlay
from obsyc.agent.recipe_history import history_path, load_names, save_names
from obsyc.agent.recipe_result import finish_cooking, RejectedIngredient, rejected_ingredient
from obsyc.agent.recipe_inventory import (
    FREE_SLOT_LIMIT, INVENTORY_TABS, QUALITY_KEYS, QUALITY_LABELS, SLOT_QUALITY, category_index, inventory_tabs,
    single_portion, within_reserve, slot_ranks, stack_count, batch_candidates, conflicting_plan, alternative_recipes,
)
from obsyc.agent.recipe_vision import (
    IngredientAtlas, _color_mask, inventory, verified_tray, selected_ingredients, tray_patch, minus_centers, icon_sample, same_icon, quantity_has_digit, stack_stars,
)
import json
import re
import sys

import cv2
import numpy as np
from obsyc.custom_action import CustomAction

from .recipe_hint import dish_title_roi, APPLIANCES, RecipeHintAction, recipe_card, recipe_key, recipe_title_from_hits, recipe_overlay_text, recipe_overlay_japanese, exploration_teal_ratio
from obsyc.agent.client_config import parse_custom_param
from obsyc.agent.cooking.vision import CookingVision, normalize_cook_max_quality
from obsyc.agent.cooking.vision.quantity import QUANTITY_PLUS_HUD_X
from obsyc.agent.template_detector import TemplateHit
from obsyc.agent.daily.runtime import RESOURCE, Runtime
from obsyc.agent.game_view import GameViewport, hud_x, ocr_roi, panel_x
from obsyc.agent.recipe_survey import PICKER_LABEL_ROI, read_exploration_picker
from obsyc.agent.registration import agent_action
from obsyc.paths import app_root


QUANTITY_MINUS_HUD_X = 752  # the batch bar's − button, x at 1280x720


def display_scales(rt):
    # Runtime captures are 1280x720, but edge HUD elements retain a residual squeeze.
    viewport = getattr(rt, "frame_viewport", None)
    if isinstance(viewport, GameViewport):
        return viewport.horizontal_scale, viewport.vertical_scale
    return 1.0, 1.0


def inventory_view(frame, scales):
    """Restore only the left ingredient panel. The right tray uses CookingVision's own coordinates."""
    sx, sy = scales
    if sx == sy == 1:
        return frame
    # Sample at the same positions as inventory_point. Rounding the panel width
    # before resizing changes the scale and can shift small icons off centre.
    panel_to_frame = np.array([[sx, 0, 0], [0, sy, 360 * (1 - sy)]], dtype=np.float32)
    return cv2.warpAffine(frame, panel_to_frame, (420, 720), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


def inventory_point(x, y, scales):
    sx, sy = scales
    return round(x*sx), round(360+(y-360)*sy)


def toggle_cooking_mode(rt):
    sx, sy = display_scales(rt)
    return rt.click(round(36*sx), 720-round(34*sy))


def tab_position(frame, current, target, free):
    """Return (y, is_arrow) for the moving category strip, in 720p coordinates."""
    top, bottom = (133, 596) if free else (215, 640)

    def arrow(y):
        hsv = cv2.cvtColor(frame[y-8:y+8, 56:76], cv2.COLOR_BGR2HSV)
        return cv2.countNonZero(_color_mask(hsv, (15, 32, 215), (42, 255, 255))) >= 90

    up, down = arrow(top), arrow(bottom)
    first = 180 if free else 252
    if up and not down:
        first = bottom - 29 - 7 * 65
    # The active icon has a 50 px dark surround. It moves with the strip.
    if current is not None:
        mask = _color_mask(frame[top:bottom, 33:95], (0, 30, 55), (75, 94, 123))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if 44 <= w <= 55 and 44 <= h <= 55 and abs(x + w // 2 - 31) <= 4:
                first = top + y + h // 2 - current * 65
                break
    y = first + target * 65
    if y < top + 20:
        return (top, True) if up else None
    if y > bottom - 20:
        return (bottom, True) if down else None
    return y, False


def select_inventory_tab(rt, capture, read_category, target, free):
    if target not in range(0 if free else 1, len(INVENTORY_TABS)):
        return None
    frame = capture()
    for attempt in range(5):
        category = read_category(frame)
        current = category_index(category)
        if current == target:
            return frame
        scales = display_scales(rt)
        point = tab_position(inventory_view(frame, scales), current, target, free)
        if rt.stopped or point is None:
            break
        y, is_arrow = point
        if is_arrow:
            # The chevrons indicate overflow. The strip itself is draggable.
            direction = 1 if y < 300 else -1
            rt.swipe(*inventory_point(64, 390, scales), *inventory_point(64, 390 + direction * 178, scales),
                     duration_ms=265, end_hold_ms=110, post_delay=.22)
            frame = capture()
            continue
        x, y = inventory_point(63, y, scales)
        if attempt % 2 == 0 or not native_inventory_input(rt, x, y):
            if rt.stopped:
                return None
            rt.click(x, y)
        frame = capture()
        if category_index(read_category(frame)) == target:
            return frame
        rt.sleep(.2)
        frame = capture()
    if category_index(read_category(frame)) == target:
        return frame
    rt.log(f"未能切换到「{INVENTORY_TABS[target][0]}」，当前识别为「{read_category(frame)}」。")
    return None


TOOL_CENTERS = {"pot": 767, "oven": 856, "juicer": 945}


def _has_tool_badge(hsv, sx, sy):
    # In warm scenes the permissive HDR mask connects the yellow check
    # to the counter. Test the saturated core separately before widening.
    dy, dx = hsv.shape[0] / 2, hsv.shape[1] / 2
    for low, high in (((16, 95, 190), (38, 255, 255)), ((10, 70, 165), (42, 255, 255))):
        mask = _color_mask(hsv, low, high)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            left, top, w, h = cv2.boundingRect(contour)
            if (21 <= w/sx <= 34 and 21 <= h/sy <= 34 and cv2.contourArea(contour) > 300*sx*sy
                    and abs(left+w/2-dx) <= 4 and abs(top+h/2-dy) <= 4):
                return True
    return False


def open_appliance(frame, scales=(1., 1.)):
    """Require one isolated yellow badge in the bottom-anchored tool strip."""
    sx, sy = scales
    hits = []
    for tool, center in TOOL_CENTERS.items():
        x, y = panel_x(center + 35, sx), 720 - round(201*sy)
        dx, dy = round(18*sx), round(18*sy)
        patch = frame[y-dy:y+dy, x-dx:x+dx]
        if _has_tool_badge(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV), sx, sy):
            hits.append(tool)
    return hits[0] if len(hits) == 1 else ("" if hits else None)


def prepare_appliance(rt, capture, appliance, tool):
    frame = capture()
    sx, sy = display_scales(rt)
    toggle = panel_x(827, sx), 720-round(54*sy)
    target = panel_x(TOOL_CENTERS[tool], sx), 720-round(170*sy)
    opened = closed = False
    selections = 0
    last_select = -4
    state = "等待识别"
    for poll in range(14):
        if rt.stopped:
            return False
        if poll:
            rt.sleep(.18)
            frame = capture()
        current = open_appliance(frame, (sx, sy))
        if current is None:
            labels = appliance(frame)
            matches = [key for key, label in APPLIANCES.items() if label in labels]
            if matches == [tool]:
                if opened or selections or closed:
                    rt.log(f"已确认菜单收起，当前厨具：{APPLIANCES[tool]}。")
                return True
            state = "未读到唯一厨具名称" if len(matches) != 1 else f"底部仍显示{APPLIANCES[matches[0]]}"
            if len(matches) != 1 or opened or selections or closed:
                continue
            opened = True
            rt.log(f"打开厨具栏，当前{APPLIANCES[matches[0]]}，目标{APPLIANCES[tool]}。")
            point = toggle
        elif current == tool and not closed:
            closed = True
            point = toggle
        elif current and current != tool and not closed:
            state = f"菜单仍选中{APPLIANCES[current]}"
            if selections >= 3 or poll-last_select < 4:
                continue
            selections += 1
            last_select = poll
            rt.log(f"从{APPLIANCES[current]}切换到{APPLIANCES[tool]}，第 {selections}/3 次选择。")
            point = target
        else:
            state = "菜单高亮不唯一" if not current else "菜单未收起"
            continue
        if rt.stopped or not rt.click(*point):
            return False
    if opened and not selections and not closed:
        state += "，打开厨具栏后未确认唯一选中标记"
    rt.log(f"切换至{APPLIANCES[tool]}失败：{state}，实际选择 {selections} 次。")
    return False


def inventory_thumb(frame):
    # The narrow list track sits to the right of the four ingredient columns.
    column = frame[135:657, 385, :3].astype(np.int16)
    target = np.array([184, 207, 212], dtype=np.int16)
    rows = np.flatnonzero(np.max(np.abs(column - target), axis=1) <= 9)
    if len(rows) >= 12 and rows[-1] - rows[0] < len(rows) + 8:
        return int(rows[0]) + 135, int(rows[-1]) + 135
    return None


class InventoryStalled(RuntimeError):
    """The list has not been fully searched."""


def native_inventory_input(rt, x, y, wheel=0):
    """Retry a missed category click or wheel tick in the foreground game via mouse_guard."""
    if sys.platform != "win32" or not isinstance(rt, Runtime) or rt.stopped:
        return False
    from obsyc.agent.navigation.controller import send_mouse
    import ctypes
    from ctypes import wintypes

    rt._foreground_guard(require_foreground=True)
    adapter = rt._foreground_input()
    viewport = rt._input_viewport()
    if not adapter.foreground():
        return False
    point = adapter._window_point_coords(*viewport.to_capture(x, y), ref_size=viewport.frame_size)
    if not point:
        return False
    _, sx, sy, _, _ = point
    u = adapter.user32
    with adapter._borrowed_cursor(sx, sy, enabled=True, lease_ms=900) as cursor_ok:
        if not cursor_ok:
            return False
        with adapter._per_monitor_dpi():
            rt.sleep(.08 if wheel else .18)
            pos = wintypes.POINT()
            if (rt.stopped or not adapter.foreground() or not u.GetCursorPos(ctypes.byref(pos))
                    or abs(pos.x - sx) > 3 or abs(pos.y - sy) > 3
                    or u.WindowFromPoint(pos) != adapter.hwnd):
                rt.log(f"鼠标未停在游戏目标位置，预期 ({sx}, {sy})，实际 ({pos.x}, {pos.y})。")
                return False
            cursor_ok.renew(600)
            ok = send_mouse(u, 0x0800, data=wheel) if wheel else adapter.click_mouse(0, seconds=.12)
    rt.sleep(.25 if wheel else .45)
    return ok


def scroll_inventory(rt, capture, frame, *, free=False, upward=False):
    """Advance only after seeing the thumb move in the requested direction."""
    scales = display_scales(rt)
    panel = inventory_view(frame, scales)
    thumb = inventory_thumb(panel)
    # Free cooking has a shorter panel. Its track ends at y=616, not y=656.
    top, bottom = (140, 616) if free else (213, 656)
    if not thumb:
        track = panel[216:624, 385, :3].astype(np.int16)
        if np.count_nonzero(np.max(np.abs(track - (204, 225, 228)), axis=1) <= 3) > 80:
            raise InventoryStalled("检测到食材滚动轨道，但未识别到滑块，尚未查完。")
        return frame if upward else None
    lo, hi = thumb
    if upward and lo <= top:
        return frame
    if not upward and hi >= bottom - 2:
        return None
    mid = (lo + hi) // 2
    step = max(10, int((hi - lo) * .68))
    end = top - 5 if upward else min(bottom, mid + step)
    dy = 120 if upward else -120
    # Four ticks leave at least one row of overlap at the reference scale.
    ticks = 8 if upward else 4
    attempts = [
        ("前台滚轮", lambda: native_inventory_input(rt, *inventory_point(204, 382, scales), wheel=dy * ticks)),
        ("滚轮", lambda: rt.scroll(*inventory_point(204, 382, scales), dy=dy, steps=ticks, step_interval=.04, post_delay=.23)),
        ("拖动滑块", lambda: rt.swipe(*inventory_point(385, mid, scales), *inventory_point(385, end, scales), duration_ms=450)),
        ("拖动列表", lambda: rt.swipe(*inventory_point(237, 425, scales),
                                  *inventory_point(237, 610 if upward else 240, scales), duration_ms=520)),
    ]
    for method, move in attempts:
        if rt.stopped:
            raise InventoryStalled("已停止查找食材。")
        sent = move()
        if not sent:
            continue
        refreshed = capture()
        after = inventory_thumb(inventory_view(refreshed, scales))
        # At an edge the thumb can briefly shrink before the list springs back.
        for attempt in range(3):
            if after and abs((after[1] - after[0]) - (hi - lo)) <= 4:
                if after != thumb or attempt:
                    break
            rt.sleep(.14)
            refreshed = capture()
            after = inventory_thumb(inventory_view(refreshed, scales))
        if not after or abs((after[1] - after[0]) - (hi - lo)) > 4:
            raise InventoryStalled("食材滚动条发生异常变化，无法确认查找进度。")
        delta = after[0] - lo
        rt.log(f"食材列表{method}：滑块 {lo} → {after[0]}")
        if not upward and delta > (hi - lo + 1) * .88:
            raise InventoryStalled("食材滚动跨度过大，可能漏过一行，已停止查找。")
        if delta * (-1 if upward else 1) > 0:
            return refreshed
        if delta:
            raise InventoryStalled("食材列表向反方向移动，已停止查找。")
    raise InventoryStalled(f"食材列表未滚动（滑块 {lo}–{hi}），尚未查完。请保持游戏在前台，并检查运行权限。")


def inventory_pages(rt, capture, frame, free):
    for _ in range(48):
        thumb = inventory_thumb(inventory_view(frame, display_scales(rt)))
        if not thumb or thumb[0] <= (140 if free else 213):
            break
        frame = scroll_inventory(rt, capture, frame, free=free, upward=True)
    else:
        raise InventoryStalled("食材列表未能回到顶部。")
    for _ in range(48):
        yield frame
        frame = scroll_inventory(rt, capture, frame, free=free)
        if frame is None:
            return
    raise InventoryStalled("食材列表未到底，已达到翻页上限。")


def finish_batch(rt, show, mode, reason, completed=0, skipped=0, *, t=CookingText()):
    """Keep the final summary visible while the overlay is still alive."""
    if rt.stopped:
        return False
    counts = f"解锁 {completed} 道 · 跳过 {skipped} 道"
    rt.log(f"{mode}正常结束：{reason}。{counts}。")
    counts = t("解锁 {n} 道 · 跳过 {skip} 道", n=completed, skip=skipped)
    message = f"{t(mode)} · {t('已完成')}\n{t(reason)}\n{counts}"
    for _ in range(20):
        if rt.stopped:
            return False
        show(message)
        rt.sleep(.25)
    return not rt.stopped


def remove_button(frame, center):
    """Confirm both the orange badge and its horizontal cream minus."""
    x, y = center
    x0, y0 = x + 6, y - 42
    patch = frame[y0:y-8, x0:x+43]
    matches = [(x0+cx, y0+cy) for cx, cy in minus_centers(patch, tray=True)
               if abs(x0+cx-x-24) <= 5 and abs(y0+cy-y+24) <= 5]
    return matches[0] if len(matches) == 1 else None


def tray_remove_point(frame, center, scales):
    view, origin = tray_patch(frame, center, scales)
    if origin is None:
        return None
    point = remove_button(view, origin)
    if not point:
        return None
    return (center[0] + round((point[0]-origin[0])*scales[0]),
            center[1] + round((point[1]-origin[1])*scales[1]))


def portion_confirmed(frame, lines, *, free, button, report, planned, allow_rare=False, scales=(1., 1.)):
    """Free cooking shows one removable slot per unit instead of a batch counter.

    The caller already verified the tray contents and the appliance. Reject any
    partial or conflicting count, even when the selection looks correct.
    """
    if not button or not button.enabled or not report.allowed:
        return False
    if button.kind == "start_hq":
        if not allow_rare or not any(slot.rarity in ("purple", "gold") for slot in report.slots):
            return False
    elif button.kind != "start":
        return False
    if not free:
        return single_portion(lines)
    if any(line for line in lines) and not single_portion(lines):
        return False
    if not 1 <= planned <= FREE_SLOT_LIMIT or len(report.slots) != planned:
        return False
    badges = {tray_remove_point(frame, slot.center, scales) for slot in report.slots}
    return None not in badges and len(badges) == planned


def japanese_unmastered_single_portion(frame, lines, *, button, report, planned,
                                         picker, start_label, quantity_plus, scales=(1., 1.)):
    """Japanese recipe exploration shows single removable slots, not a batch counter.

    This narrow path is only for the screenshot-confirmed two- or three-slot unmastered
    picker. The existing caller verifies recipe, appliance, item identity and
    quality before and again after this check. No other language, free-cook,
    bulk controls, rare ingredient, or unverified slot is accepted here.
    """
    if (not picker or not start_label or quantity_plus is not None
            or not button or not button.enabled or button.kind != "start"
            or not report.allowed or planned not in (2, 3) or len(report.slots) != planned
            or any(line.strip() for line in lines)):
        return False
    if any(slot.rarity not in ("normal", "blue") for slot in report.slots):
        return False
    badges = {tray_remove_point(frame, slot.center, scales) for slot in report.slots}
    return None not in badges and len(badges) == planned


def batch_controls_shown(frame, vision, button, scales=(1., 1.)):
    """Whether anything beside the cook button sets how many portions one cook makes.

    A dish below 「掌握」 has no such control: the button stands alone and one cook makes 1. With
    a control there is an active +, a pale bubble right above the button, or the yellow bar with
    its bright − button.
    """
    if vision.detect_quantity_plus_button(frame, button) is not None:
        return True
    sx, sy = scales
    x, y, w, _ = button.box
    above = frame[max(0, y-round(62*sy)):max(0, y-2), max(0, x-round(20*sx)):x+w+round(20*sx)]
    cy = button.click_point[1]
    minus, plus = hud_x(QUANTITY_MINUS_HUD_X, sx), hud_x(QUANTITY_PLUS_HUD_X, sx)
    track = frame[max(0, cy-4):cy+5, minus+round(30*sx):plus-round(30*sx)]
    disc = frame[max(0, cy-16):cy+17, max(0, minus-16):minus+17]
    if not above.size or not track.size or not disc.size:
        return True  # out of the picture: cannot tell
    _, saturation, value = cv2.split(cv2.cvtColor(above, cv2.COLOR_BGR2HSV))
    pale = ((saturation <= 60) & (value >= 200)).astype(np.uint8)
    found, _, stats, _ = cv2.connectedComponentsWithStats(pale)
    if any(width >= 60*sx and height >= 24*sy and area >= 1200*sx*sy
           for _, _, width, height, area in stats[1:found]):
        return True
    hue, saturation, value = cv2.split(cv2.cvtColor(track, cv2.COLOR_BGR2HSV))
    if ((hue >= 15) & (hue <= 35) & (saturation >= 90) & (value >= 150)).mean() >= .3:
        return True
    _, saturation, value = cv2.split(cv2.cvtColor(disc, cv2.COLOR_BGR2HSV))
    return bool(((value >= 210) & (saturation <= 70)).mean() >= .35)


def clear_ingredients(rt, vision, capture, frame):
    """Remove existing selections from the bottom up, rechecking after each click."""
    slots = vision.inspect_slots(frame).slots
    if not slots:
        return True
    rt.log(f"正在移除已放入的 {len(slots)} 份食材。")
    while slots:
        if rt.stopped or vision.detect_high_quality_warning(frame):
            return False
        point = tray_remove_point(frame, slots[-1].center, display_scales(rt))
        if not point or not rt.click(*point):
            return False
        for _ in range(5):
            if rt.stopped:
                return False
            frame = capture()
            remaining = vision.inspect_slots(frame).slots
            if len(remaining) < len(slots):
                rt.sleep(.15)
                frame = capture()
                remaining = vision.inspect_slots(frame).slots
                if len(remaining) < len(slots):
                    slots = remaining
                    break
            rt.sleep(.15)
        else:
            return False
    rt.log("食材槽已清空，继续自动选料。")
    return True


CATALOG_COLUMNS = (97, 229, 360)
BRIGHT_CARD_BOUNDS = ((201, 232, 233), (245, 255, 255))
DIMMED_CARD_BOUNDS = ((124, 134, 137), (170, 180, 183))


def _locked_padlocks(frame, scales=(1., 1.)) -> list[tuple[int, int]]:
    """Find padlock centres on the three columns of level-gated cards."""
    sx, sy = scales
    top = round(85 * sy)
    mask = _color_mask(frame[top:720 - round(62 * sy), :round(430 * sx)], (58, 98, 128), (76, 112, 146))
    padlocks: list[tuple[int, int]] = []
    for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(contour)
        if not (14 <= round(w / sx) <= 23 and 17 <= round(h / sy) <= 26):
            continue
        cx = x + w // 2
        if min(abs(cx - round(col * sx)) for col in (99, 231, 362)) <= 4:
            padlocks.append((cx, y + top + h // 2))
    return padlocks


def _dimmed_frame_edges_ok(mask, x, y, w, h, scales=(1., 1.)):
    """Require rectangular rim coverage so irregular grey background blobs cannot false-match."""
    sx, sy = scales
    box = mask[y:y + h, x:x + w]
    bx, by = max(1, round(6 * sx)), max(1, round(6 * sy))
    edges = (
        box[round(20 * sy):h - round(20 * sy), :bx],
        box[round(25 * sy):h - round(20 * sy), w - bx:],
        box[h - by:, round(15 * sx):w - round(15 * sx)],
        box[:by, round(15 * sx):w - round(35 * sx)],
    )
    return all(edge.size and cv2.countNonZero(edge) / edge.size >= 0.70 for edge in edges)


def _dimmed_catalog_cards(frame, scales=(1., 1.), bright=()) -> list[tuple[int, int]]:
    """Locate complete dimmed mastered cards, excluding bright cards and level-locked padlocks."""
    sx, sy = scales
    top = round(85 * sy)
    bottom = 720 - round(62 * sy)
    dimmed = _color_mask(frame[top:bottom, :round(430 * sx)], *DIMMED_CARD_BOUNDS)
    padlocks: list[tuple[int, int]] | None = None
    cards: list[tuple[int, int]] = []
    for contour in cv2.findContours(dimmed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(contour)
        if not (114 <= round(w / sx) <= 127 and 136 <= round(h / sy) <= 148):
            continue
        cx, cy = x + w // 2, y + top + round(64 * sy)
        if min(abs(cx / sx - col) for col in CATALOG_COLUMNS) > 6:
            continue
        if any(abs(cx - bx) <= 8 and abs(cy - by) <= 8 for bx, by, *_ in bright):
            continue
        if not _dimmed_frame_edges_ok(dimmed, x, y, w, h, scales):
            continue
        # Mastered recipes without enough ingredients show the dimmed chef-hat row.
        hats = dimmed[y + round(108 * sy):y + round(134 * sy), cx - round(45 * sx):cx + round(45 * sx)]
        if cv2.countNonZero(hats) < 55 * sx * sy:
            continue
        if padlocks is None:
            padlocks = _locked_padlocks(frame, scales)
        if any(x <= px <= x + w and y + top <= py <= y + top + h for px, py in padlocks):
            continue
        cards.append((cx, cy))
    return sorted(cards, key=lambda c: (c[1] // 15, c[0]))


def catalog_cards(frame, scales=(1., 1.), *, include_dimmed=True):
    """Match full cards in normalized screen coordinates; keep click points in that space."""
    sx, sy = scales
    top = round(85 * sy)
    bottom = 720 - round(62 * sy)
    mask = _color_mask(frame[top:bottom, :round(430 * sx)], *BRIGHT_CARD_BOUNDS)
    cards = []
    for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(contour)
        if not (114 <= round(w/sx) <= 127 and 136 <= round(h/sy) <= 148):
            continue
        cx, cy = x + w // 2, y + top + round(64*sy)
        ribbon = frame[cy+round(45*sy):cy+round(69*sy), cx-round(52*sx):cx+round(42*sx)]
        pending = cv2.countNonZero(_color_mask(ribbon, (125,130,45), (204,194,109))) > 750*sx*sy
        cards.append((cx, cy, pending))
    if include_dimmed:
        cards.extend((cx, cy, False) for cx, cy in _dimmed_catalog_cards(frame, scales, cards))
    return sorted(cards, key=lambda c: (c[1] // 15, c[0]))


def card_selected(frame, x, y, scales=(1., 1.)):
    sx, sy = scales
    edges = frame[y-round(52*sy):y+round(36*sy), x-round(66*sx):x+round(67*sx)]
    mask = _color_mask(edges, (15,85,145), (95,165,226))
    width = round(8*sx)
    return all(cv2.countNonZero(side) >= 100*sx*sy for side in (mask[:, :width], mask[:, -width:]))


def card_image(frame, x, y):
    return frame[y-27:y+27, x-27:x+27].copy()


def same_card(first, second):
    score = cv2.matchTemplate(first, second[5:-5, 5:-5], cv2.TM_SQDIFF)
    return float(score.min()) < 44 * 44 * 3 * 5**2


def catalog_thumb(frame, scales=(1., 1.)):
    """Find the translucent scroll thumb by contrast against both sides of its track."""
    sx, sy = scales
    strip = frame[round(86*sy):720-round(62*sy), round(428*sx):round(444*sx), :3]
    if strip.shape[:2] != (572, 16):
        strip = cv2.resize(strip, (16, 572))
    strip = strip.astype(np.float32).mean(axis=2)
    left = strip[:, 4:7].mean(axis=1) - strip[:, :2].mean(axis=1)
    right = strip[:, 10:12].mean(axis=1) - strip[:, 14:].mean(axis=1)
    bright = (left > 3) & (right > 3) & (left + right > 36)
    # A background edge can hide one side of the translucent thumb. Bridge only
    # short, enclosed gaps where the combined contrast still shows the thumb.
    enclosed = cv2.morphologyEx(bright.astype(np.uint8)[:, None], cv2.MORPH_CLOSE,
                                np.ones((21, 1), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=(0,))
    bright |= (enclosed[:, 0] != 0) & (left + right > 36)
    mask = cv2.morphologyEx(bright.astype(np.uint8)[:, None], cv2.MORPH_CLOSE,
                            np.ones((12, 1), np.uint8))
    rows = np.flatnonzero(mask)
    runs = np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1)
    longest = max(runs, key=len)
    if len(longest) < 35:
        return None
    return int(longest[0]) + 86, int(longest[-1]) + 86


def locked_rows(frame, scales=(1., 1.)):
    """Find padlocks centred on the three columns of level-gated cards."""
    return sorted(py for _, py in _locked_padlocks(frame, scales))


def catalog_moved(before, after, down, scales=(1., 1.)):
    first, last = catalog_thumb(before, scales), catalog_thumb(after, scales)
    if first and last and abs((first[1] - first[0]) - (last[1] - last[0])) <= 12:
        return (last[0] - first[0]) * (1 if down else -1) > 3
    # Ignore animated backgrounds, selection borders and incidental OCR changes.
    cards = catalog_cards(before, scales)
    if not cards:
        locks = locked_rows(before, scales)
        other = locked_rows(after, scales)
        return bool(locks) and (len(locks) != len(other) or any(
            abs(a - b) > 4 for a, b in zip(locks, other)))
    same = sum(same_card(card_image(before, x, y), card_image(after, x, y))
               for x, y, _ in cards)
    return same * 2 < len(cards)


def shift_catalog(rt, capture, frame, down):
    """Return the next page, or None at an edge or after a stalled movement."""
    scales = display_scales(rt)
    thumb = catalog_thumb(frame, scales)
    if rt.stopped or (thumb and (thumb[1] >= 651 if down else thumb[0] <= 94)):
        return None
    start, end = (535, 260) if down else (180, 562)
    rt.swipe(*inventory_point(163, start, scales), *inventory_point(163, end, scales),
             duration_ms=310, end_hold_ms=120, post_delay=.25)
    current = capture()
    if catalog_moved(frame, current, down, scales):
        return current
    # Retry only when the thumb positively shows there is still room to scroll.
    now = catalog_thumb(current, scales)
    if (not rt.stopped and now and (now[1] < 651 if down else now[0] > 94)
            and native_inventory_input(rt, *inventory_point(230, 375, scales), wheel=-480 if down else 480)):
        current = capture()
        if catalog_moved(frame, current, down, scales):
            return current
    return None


def catalog_walk(rt, capture, frame, down):
    """Keep advancing while there is measurable progress, independent of list length."""
    scales = display_scales(rt)
    furthest = None
    untracked = set()
    while not rt.stopped:
        thumb = catalog_thumb(frame, scales)
        if thumb:
            position = thumb[0] if down else -thumb[0]
            if furthest is not None and position <= furthest:
                raise InventoryStalled("菜谱滚动位置未继续前进，保留原待掌握记录。")
            furthest = position
        else:
            # Detect cycles if the thumb disappears against a bright background.
            cards = catalog_cards(frame, scales)
            signature = tuple((x, y // 5, cv2.resize(card_image(frame, x, y), (4, 4)).tobytes())
                              for x, y, _ in cards) or tuple(locked_rows(frame, scales))
            if signature in untracked:
                raise InventoryStalled("菜谱列表出现重复页面，保留原待掌握记录。")
            untracked.add(signature)
        yield frame
        if rt.stopped:
            return
        current = capture() if down else frame
        frame = shift_catalog(rt, capture, current, down)
        if frame is None:
            edge = catalog_thumb(current, scales)
            if (not rt.stopped and edge and (edge[1] < 651 if down else edge[0] > 94)
                    and catalog_cards(current, scales)):
                raise InventoryStalled("菜谱滚动未到边界，保留原待掌握记录。")
            return


CATALOG_TABS = (("简单", "simple", 80), ("招牌", "signature", 282), ("宴客", "banquet", 336))


def category_locked(frame, read, scales=(1., 1.)):
    # An entirely gated tab has a level message instead of the card grid.
    if catalog_cards(frame, scales) or locked_rows(frame, scales):
        return False
    message = "".join(read(frame, (60, 360, 315, 50)))
    if "烹饪能力" in message and "级后解锁" in message:
        return True
    # Japanese full-tab message extends further left and right than zh-CN.
    ja = "".join(read(frame, (20, 365, 420, 40)))
    return bool(re.search(r"料理スキルがレベル[58]に[達达]すると解放", ja))


def settled_catalog(rt, capture, frame):
    """Wait for inertial scrolling to finish before taking card coordinates."""
    scales = display_scales(rt)
    prev_cards = catalog_cards(frame, scales)
    prev_thumb = catalog_thumb(frame, scales)
    for _ in range(5):
        if rt.stopped:
            raise InventoryStalled("已停止扫描。")
        rt.sleep(.10)
        fresh = capture()
        fresh_cards = catalog_cards(fresh, scales)
        fresh_thumb = catalog_thumb(fresh, scales)
        if prev_cards == fresh_cards and prev_thumb == fresh_thumb:
            return fresh
        frame, prev_cards, prev_thumb = fresh, fresh_cards, fresh_thumb
    return frame


def catalog_overlap(frame, cards, previous, anchor, selected, scales, prior_thumb=None):
    """Track verified cells using selection or measured scrolling, never icon similarity."""
    if not previous or anchor is None:
        return {}, "首屏或无连续记录"
    ax, ay, name = anchor
    marked = [(x, y) for x, y, _ in cards if card_selected(frame, x, y, scales)]
    offset = None
    if len(marked) == 1:
        x, y = marked[0]
        if abs(x-ax) <= 5 and y < ay:
            current = selected(frame)
            if current and current != name:
                return {}, "选中菜名已变化"
            if current == name:
                offset = ay-y
    method = "选中卡片"
    if offset is None:
        thumb = catalog_thumb(frame, scales)
        if not prior_thumb or not thumb:
            return {}, "无可靠选中卡片或滚动条"
        height = prior_thumb[1] - prior_thumb[0] + 1
        delta = thumb[0] - prior_thumb[0]
        if delta < 4 or abs(thumb[1]-prior_thumb[1]-delta) > 6:
            return {}, "滚动条长度或方向异常"
        # The normalized track is 572 px. Convert its travel to content
        # displacement, then snap to a unique row on the actual card grid.
        travel = delta * (720-round(86*scales[1])-round(62*scales[1])) / height
        offsets = [py-cy for cx, cy, _ in cards for px, py in previous
                   if abs(cx-px) <= 5 and py > cy and abs(py-cy-travel) < 45*scales[1]]
        if not offsets or max(offsets)-min(offsets) > 8:
            return {}, "未定位重叠行"
        offset = round(sum(offsets)/len(offsets))
        method = "滚动条与行列"
    return overlapping_cells(cards, previous, offset), f"{method}位移 {offset}"


def overlapping_cells(cards, previous, offset):
    known = {}
    for cx, cy, ribbon in cards:
        for (px, py), (dish, waiting) in previous.items():
            if abs(cx-px) <= 5 and abs(cy+offset-py) <= 6:
                if ribbon != waiting:
                    return {}
                known[cx, cy] = dish, waiting
    return known


def catalog_diagnostics(rt, frame, scales):
    viewport = getattr(rt, "frame_viewport", None)
    size = viewport.frame_size if isinstance(viewport, GameViewport) else frame.shape[1::-1]
    sx, sy = scales
    mask = _color_mask(frame[round(85*sy):720-round(62*sy), :round(430*sx)],
                       (201, 232, 233), (245, 255, 255))
    sizes = [(w, h) for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
             for _, _, w, h in [cv2.boundingRect(contour)] if w >= 60*sx and h >= 60*sy]
    return (f"采集 {size[0]}×{size[1]}，比例 {sx:.3f}×{sy:.3f}，"
            f"候选卡框 {len(sizes)} 个 {sizes[:4]}，等级锁 {len(locked_rows(frame, scales))} 个")


def _catalog_counts(t, pending, found, total, count):
    if pending:
        return t("已找到 {n} 道待掌握菜谱", n=count)
    return f"{t('已记录')} {found}/{total} · {t('已掌握')} {found-count} · {t('待掌握')} {count}"


def scan_catalog(rt, vision, is_catalog, selected, pending, show, *, recipes=None,
                 records=None, read=None, on_record=None, missed=None, t=CookingText()):
    """In unlock mode, inspect only cards with a pending ribbon; dimmed mastered cards are never clicked. Only deduplicate by confirmed name, never by icon."""
    if records is None:
        records = {}

    def capture():
        frame = rt.capture()
        if rt.stopped or not is_catalog(frame):
            raise InventoryStalled("已离开菜谱列表，停止扫描。")
        return frame

    def inspect(cx, cy):
        # The food icon animates. Re-locate the cell by its frame, never by its pixels.
        reason = "未定位到完整卡片"
        for attempt in range(2):
            current = capture()
            cell = next(((x, y) for x, y, waiting in catalog_cards(current, scales)
                         if (not pending or waiting) and abs(x - cx) <= 6 and abs(y - cy) < 60), None)
            if cell is None:
                rt.sleep(.15)
                continue
            x, y = cell
            if rt.stopped or not rt.click(x, y, post_delay=.32):
                reason = "点击未成功"
                continue
            rt.log(f"「{label}」第 {page} 屏第 {index} 张 · 已点击 ({x}, {y}) · 第 {attempt+1} 次")
            for check in range(2):
                if check:
                    rt.sleep(.18)
                current = capture()
                if not card_selected(current, x, y, scales):
                    reason = "未确认选中边框"
                    continue
                name = selected(current)
                if not name or (recipes is not None and recipes.get(name, {}).get("category") != category):
                    reason = "未识别出本分类菜名"
                    continue
                if vision.detect_explore_button(current):
                    return name, True
                if vision.detect_cook_button(current):
                    return name, False
                reason = f"{name} 的制作或探索按钮未确认"
        rt.log(f"「{label}」第 {page} 屏第 {index} 张 ({cx}, {cy}) · {reason}")
        return None

    for tab, (label, category, x) in enumerate(CATALOG_TABS, 1):
        capture()
        scales = display_scales(rt)
        title = t("查找{label}待掌握菜谱" if pending else "核对{label}菜谱", label=t(label))
        title += f" · {t('分类')} {tab}/3"
        show(title)
        if not rt.click(round(x*scales[0]), round(50*scales[1])):
            raise InventoryStalled("未能切换菜谱分类。")
        first = capture()
        if read and category_locked(first, read, scales):
            message = f"「{label}」分类尚未达到解锁等级，跳过整类。"
            rt.log(message)
            show(f"{t(label)} · {t('分类未解锁')}" if t.words else message)
            continue
        total = sum(r["category"] == category for r in (recipes or {}).values())
        found = {}
        locked = False
        for frame in catalog_walk(rt, capture, first, False):
            pass
        if rt.stopped:
            return
        previous = {}
        prior_thumb = None
        anchor = None
        for page, frame in enumerate(catalog_walk(rt, capture, frame, True), 1):
            frame = settled_catalog(rt, capture, frame)
            cards = catalog_cards(frame, scales)
            if not cards and len(locked_rows(frame, scales)) < 2:
                rt.sleep(.25)
                frame = capture()
                cards = catalog_cards(frame, scales)
            if not cards:
                if read and category_locked(frame, read, scales):
                    locked = True
                    break
                if len(locked_rows(frame, scales)) < 2:
                    raise InventoryStalled(f"「{label}」第 {page} 屏未确认卡片或等级锁，停止扫描。"
                                           f"{catalog_diagnostics(rt, frame, scales)}，请核对画面配置。")
                show(f"{title}\n{t('本屏为等级锁定菜谱，跳过')}")
            elif pending:
                cards = [card for card in cards if card[2]]
                rt.log(f"「{label}」第 {page} 屏发现 {len(cards)} 张待掌握卡片。")
                if not cards:
                    show(f"{title} · {t('第 {n} 屏', n=page)}\n{t('本屏没有待掌握菜谱')}")
            if not cards:
                # Selection and scroll displacement only establish overlap on adjacent pages.
                previous.clear()
                anchor = prior_thumb = None
                continue
            known, source = catalog_overlap(frame, cards, previous, anchor, selected, scales, prior_thumb)
            prior_thumb = catalog_thumb(frame, scales)
            rt.log(f"「{label}」第 {page} 屏 · 卡片 {len(cards)} · 滚动条 {prior_thumb} · {source} · 免点 {len(known)} 张")
            last_page = previous
            previous = known.copy()
            anchor = None
            for index, (cx, cy, _) in enumerate(cards, 1):
                if (cx, cy) in previous:
                    continue
                progress = t("正在核对第 {n}/{total} 张 · 已记录 {count} 道", n=index, total=len(cards), count=len(found))
                show(f"{title} · {t('第 {n} 屏', n=page)}\n{progress}")
                result = inspect(cx, cy)
                if not result:
                    if missed is not None:
                        missed.append((label, page, index))
                    continue
                name, is_pending = result
                # If neither visual anchor survived, a confirmed duplicate in
                # the same column still locates the remaining overlapping cells.
                if not previous and name in records:
                    matches = [(px, py) for (px, py), old in last_page.items()
                               if old == result and abs(px-cx) <= 5 and py > cy]
                    if len(matches) == 1:
                        offset = matches[0][1]-cy
                        shared = overlapping_cells(cards, last_page, offset)
                        if len(shared) > 1:
                            previous.update(shared)
                            rt.log(f"已按菜名「{name}」定位重叠行，另免点 {len(shared)-1} 张。")
                previous[cx, cy] = result
                anchor = (cx, cy, name)
                if name in records:
                    rt.log(f"「{label}」第 {page} 屏第 {index} 张 · {name} 已在本轮记录")
                    continue
                found[name] = records[name] = is_pending
                if on_record:
                    on_record(name, is_pending)
                status = "待掌握" if is_pending else "已掌握"
                count = sum(found.values())
                progress = _catalog_counts(t, pending, len(found), total, count)
                show(f"{title} · {t('第 {n} 屏', n=page)}\n{t(name)} · {t(status)}\n{progress}")
                rt.log(f"「{label}」第 {page} 屏 · {name} · {status}（{len(found)}/{total}）")
                if is_pending == pending:
                    yield name
                    # Unlocking a dish can reorder the whole list.
                    if pending and not records.get(name):
                        previous.clear()
                        last_page = {}
                        anchor = None
        if not rt.stopped:
            count = sum(found.values())
            summary = (f"{label} · 已记录 {len(found)}/{total} · 已掌握 {len(found)-count} · 待掌握 {count}"
                       if not locked else f"{label} · 分类未解锁")
            if pending and not locked:
                summary = f"{label} · 本轮找到 {count} 道待掌握菜谱"
            rt.log(summary)
            if t.words:
                progress = t("分类未解锁") if locked else _catalog_counts(t, pending, len(found), total, count)
                summary = f"{t(label)} · {progress}"
            show(summary)


def back_to_catalog(rt, vision, name, header, is_catalog):
    """Only leave the same exploration picker. Never back out of unknown dialogs."""
    if rt.stopped:
        return False
    frame = rt.capture()
    if vision.detect_high_quality_warning(frame):
        return False
    if is_catalog(frame):
        return True
    sx, sy = display_scales(rt)
    if header(frame) != name or rt.stopped or not rt.click(1280-round(59*sx), round(40*sy)):
        return False
    for _ in range(8):
        if rt.stopped:
            return False
        if is_catalog(rt.capture()):
            return True
        rt.sleep(.2)
    return False


def visible_count(panel, center, read, *, unreadable=0):
    count = stack_count(panel, center, read, unreadable=-1)
    if count >= 0:
        return count
    has_digit = quantity_has_digit(panel, center)
    if has_digit is False:
        return 1
    if has_digit is None:
        return unreadable
    # The icon can intrude on the OCR crop (e.g. a mushroom bag read as "P9").
    # Keep the tens digit and require two different crops to agree.
    x, y = center
    first = read(panel, (x+11, y+8, 22, 18))
    if first and first.isdecimal() and len(first) <= 2:
        if first == read(panel, (x+12, y+8, 21, 18)):
            return int(first)
    return unreadable


def track_fish_count(unconfirmed, key, count):
    # Only a confirmed reading on the same star stack resolves a previous miss.
    if key[0] < 2:
        if count > 0:
            unconfirmed.discard(key)
        else:
            unconfirmed.add(key)


def scan_free_inventory(rt, capture, read_category, atlas, read, show, limit, *, reserve=0, unconfirmed_fish=None, t=CookingText()):
    """Visit each specific tab once, without a preliminary all-items pass."""
    allowed = set(atlas.names)
    stacks = {}

    def scan(tab):
        label = INVENTORY_TABS[tab][0]
        show(t("自由烹饪") + " · " + t("切换到「{label}」", label=t(label)))
        first = select_inventory_tab(rt, capture, read_category, tab, True)
        if first is None:
            raise InventoryStalled(f"未能进入「{label}」。")
        for page_no, frame in enumerate(inventory_pages(rt, capture, first, True), 1):
            if category_index(read_category(frame)) != tab:
                raise InventoryStalled("盘点期间分类变化。")
            title = f"盘点「{label}」 · 第 {page_no} 屏"
            heading = t("盘点「{label}」", label=t(label)) + " · " + t("第 {n} 屏", n=page_no)
            show(heading + "\n" + t("已记录 {n} 组可用食材", n=len(stacks)))
            shown_items = []
            recent = []
            panel = inventory_view(frame, display_scales(rt))
            for rank, item, center in inventory(panel, atlas, allowed, limit=3):
                if rt.stopped:
                    raise InventoryStalled("已停止盘点。")
                count = visible_count(panel, center, read)
                stars = stack_stars(panel, center)
                key = (rank, item, stars)
                if tab == 3 and unconfirmed_fish is not None:
                    track_fish_count(unconfirmed_fish, key, count)
                if not count:
                    rt.log(f"{item} 数量未确认，跳过该格。")
                    continue
                if rank > limit:
                    quality = QUALITY_LABELS[rank]
                    skipped = f"{t(item)} ×{count} · {t(quality)}{' · ' if t.words else ''}{t('跳过')}"
                    show(f"{heading}\n{skipped}\n" + t("已记录 {n} 组可用食材", n=len(stacks)))
                    continue
                # A star variant can appear on several overlapping pages.
                stacks[key] = max(count, stacks.get(key, 0))
                variant = f" · {stars}星" if stars else ""
                recent.append(f"{item} ×{count} · {QUALITY_LABELS[rank]}{variant}")
                shown_items.append(f"{t(item)} ×{count} · {t(QUALITY_LABELS[rank])}" + (f" · {stars}★" if stars else ""))
                show("\n".join([heading, f"{t('正在核对')} · {shown_items[-1]}", *shown_items[-4:-1],
                                t("已记录 {n} 组可用食材", n=len(stacks))]))
            rt.log(f"{title}：" + ("、".join(recent) or "未发现可用食材"))
    for tab in range(1, len(INVENTORY_TABS)):
        if rt.stopped:
            raise InventoryStalled("已停止盘点。")
        try:
            scan(tab)
        except InventoryStalled as missing:
            raise InventoryStalled(f"「{INVENTORY_TABS[tab][0]}」盘点中断：{missing}") from missing
    stock = {}
    for (rank, name, _), count in stacks.items():
        key = rank, name
        stock[key] = stock.get(key, 0) + max(count - reserve, 0)
    return stock


def confirm_selection(frame, atlas, best, chosen, reserve, read, limit, before, initial=None, *, reasons=None, stable_tray=False, source_icon=None, used_stacks=None, stack=None):
    rank, name, (x, y) = best
    def fail(reason):
        if reasons is not None:
            reasons.append(reason)
        return False

    for quality, actual, center in selected_ingredients(frame, atlas, getattr(atlas, "names", [name]), limit):
        if max(abs(x-center[0]), abs(y-center[1])) > 4:
            continue
        if (quality, actual) != (rank, name):
            return fail(f"选中后识别为{actual}（{QUALITY_LABELS[quality]}）")
        break
    else:
        if not stable_tray and not (source_icon is not None
                and same_icon(source_icon, icon_sample(frame, (x, y)))
                and any(abs(u-x-13) <= 5 and abs(v-y+23) <= 5 for u, v in minus_centers(frame))):
            return fail("原位置未确认选中标记或图标")
        center = best[2]
    count = visible_count(frame, center, read, unreadable=-1)
    if count < 0:
        return fail(f"点击前库存 {before}，点击后未读到数量")
    if (count not in (before, before - 1) or (count == 0 and (reserve != 0 or before != 1))
            or not within_reserve(before, chosen if used_stacks is None else used_stacks, stack or best[:2], reserve, initial)):
        return fail(f"库存 {before} → {count}，保留 {reserve}")
    return True


def verify_placement(rt, capture, vision, atlas, best, chosen, reserve, read, limit,
                     max_quality, before, initial, scales, *, references=None, source_icon=None, used_stacks=None, stack=None):
    """Use two matching tray frames when the left selection badge is obscured."""
    expected = [*chosen, best[:2]]
    previous_match = False
    previous_icon = None
    for attempt in range(4):
        if attempt:
            rt.sleep(.22)
        after = capture()
        report = vision.inspect_slots(after, max_quality=max_quality)
        pending, reasons = [], []
        if not verified_tray(after, atlas, report, expected, limit, scales, references=references,
                             pending=pending, reasons=reasons):
            previous_match = False
            previous_icon = None
            problem = reasons[-1] if reasons else "托盘复核未通过"
            continue
        view = inventory_view(after, scales)
        confirmed = confirm_selection(view, atlas, best, chosen, reserve, read, limit, before, initial,
                                      reasons=reasons, stable_tray=previous_match and not pending,
                                      source_icon=source_icon if pending else None, used_stacks=used_stacks, stack=stack)
        previous_match = not pending
        if not confirmed:
            previous_icon = None
            problem = reasons[-1]
        elif not pending:
            return None
        elif references is not None and same_icon(previous_icon, pending[0]):
            references[len(chosen)] = pending[0]
            rt.log(f"{best[1]} · 托盘图标未识别，已连续两次确认左侧选中状态、库存和托盘品质。")
            return None
        else:
            previous_icon = pending[0]
            problem = "新增托盘图标未稳定，无法确认食材"
    return problem


def ingredient_missing(label, ingredient, ranks, observed):
    quality = "、".join(QUALITY_LABELS[i] for i in ranks)
    if observed:
        found = "、".join(sorted(observed))
        return f"「{label}」已识别到{ingredient}（{found}），没有可用库存（要求{quality}）。请查看上方未选用原因。"
    return f"「{label}」未识别到{ingredient}（要求{quality}）。"


def wait_for_cooking(rt, show, ready, *, t=CookingText()):
    waiting = None
    while not rt.stopped:
        frame = rt.capture()
        if rt.stopped:
            return False
        message = ready(frame)
        if not message:
            return True
        if waiting != message:
            rt.log(message.replace("\n", " "))
            waiting = message
        show(t(message))
        rt.sleep(.5)
    return False


def automatic_quality(params):
    """Enforce consent before selecting ingredients, even if the game never prompts."""
    requested = "white" if params.get("ordinary_only") is True else normalize_cook_max_quality(params.get("max_quality"))
    if params.get("confirm_rare") is not True and requested in ("purple", "gold"):
        return "blue"
    return requested


class _JapaneseExploreVision(CookingVision):
    """Exact Japanese exploration label plus catalog and teal-button context."""

    def __init__(self, rt, **kwargs):
        super().__init__(**kwargs)
        self._rt = rt

    def _label(self, frame, roi, text, anchor):
        box = self.hud_roi(roi, vertical_anchors=(anchor,))
        x, y, w, h = box
        if not (frame.ndim == 3 and 0 <= x < x+w <= frame.shape[1] and 0 <= y < y+h <= frame.shape[0]):
            return None
        crop = cv2.resize(frame[y:y+h, x:x+w], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        hits = self._rt.ocr(frame=crop, roi=(0, 0, crop.shape[1], crop.shape[0]))
        return next((hit for hit in hits if hit.score >= .75 and recipe_key(hit.text) == recipe_key(text)), None)

    def detect_explore_button(self, frame):
        old = super().detect_explore_button(frame)
        if old:
            return old
        if not self.explore_ready or frame.ndim != 3:
            return None
        roi = (1030, 632, 230, 72)
        x, y, w, h = self.hud_roi(roi, vertical_anchors=(720,))
        if not (0 <= x < x+w <= frame.shape[1] and 0 <= y < y+h <= frame.shape[0]):
            return None
        ratio = exploration_teal_ratio(frame, self, roi, 720)
        if ratio < .20:
            return None
        hit = self._label(frame, roi, "調理してみる", 720)
        if not hit or not self._label(frame, (1038, 12, 115, 35), "料理スキル", 0):
            return None
        # Unlike an enabled cook button, this merely opens the ingredient picker.
        return TemplateHit(kind="explore_menu", click_point=(x+w//2, y+h//2),
                           primary_score=hit.score, secondary_score=ratio)


class _ExploreSession:
    def __init__(self, rt, params, show, *, t=CookingText()):
        self.t = t
        self.rt = rt
        self.params = params
        self.show = show
        self.verify_entry = params.get("verify_entry") is True
        self.reserve = 1
        self.max_runs = 5
        self.runs = 0
        self.evidence = 0
        self.free_target = None
        self.mode = params.get("mode", "current")
        self.batch = self.mode == "catalog" and not params.get("one_dish")
        self.pending_batch = self.mode == "pending"
        self.max_quality = automatic_quality(params)
        self.limit = QUALITY_KEYS.index(self.max_quality)
        self.vision = None
        self.recipes = {}
        self.slots = {}
        self.unlocks = {}
        self.atlas = None
        self.failure_reason = ""
        self.unsafe = False
        self.submitted = False
        self.item_tabs = {}
        self.unconfirmed_fish = set()
        self.history_error = False
        self.reuse = False
        self.account = None
        self.pending_file = None
        self.attempts_file = None
        self.history = set()
        self.archived = set()
        self.attempted = set()
        self.records = {}
        self.missed = []

    def texts(self, frame, roi, *, anchor="auto"):
        hits = ocr_roi(self.rt.ocr, frame=frame, roi=roi, anchor=anchor)
        return [recipe_key(h.text) for h in hits if h.score >= .75]

    def enlarged_text(self, frame, roi, *, width_scale=1.0):
        x, y, w, h = roi
        crop = cv2.resize(frame[y:y+h, x:x+w], None, fx=2 * width_scale, fy=2, interpolation=cv2.INTER_CUBIC)
        return next(iter(self.texts(crop, (0, 0, crop.shape[1], crop.shape[0]), anchor="world")), "")

    def inventory_text(self, panel, roi):
        # inventory_view already restored the panel. Account for Runtime.ocr's 1/sx
        # expansion in the zoom itself so that the OCR backend sees a uniform 2x.
        sx, _ = display_scales(self.rt)
        return self.enlarged_text(panel, roi, width_scale=sx)

    def selected(self, frame):
        roi = dish_title_roi((450, 173, 230, 51), *display_scales(self.rt))
        hits = ocr_roi(self.rt.ocr, frame=frame, roi=roi, anchor="world")
        raw = recipe_title_from_hits([h for h in hits if h.score >= .75])
        name = recipe_key(raw)
        if name in self.recipes:
            return name
        lines = [recipe_key(h.text) for h in hits if h.score >= .75]
        name = next((n for n in lines if n in self.recipes), None)
        if not name and len(lines) == 2:
            # Japanese dish titles can wrap; accept only a verified exact recipe key.
            joined = recipe_key("".join(lines))
            if joined in self.recipes and any("\u3040" <= c <= "\u30ff" for c in "".join(lines)):
                name = joined
        if not name:
            name = self.enlarged_text(frame, roi)
        return name if name in self.recipes else None

    def header_details(self, frame):
        assert self.vision is not None
        sx, sy = display_scales(self.rt)
        label = ""

        def reader(roi):
            nonlocal label
            value = self.enlarged_text(frame, dish_title_roi(roi, sx, sy, picker=True))
            if roi == PICKER_LABEL_ROI:
                label = value
            return value

        name = read_exploration_picker(reader, japanese_only=not bool(self.vision.detect_cook_button(frame)))
        return (name if name in self.recipes else None), label

    def header(self, frame):
        name, _ = self.header_details(frame)
        return name

    def bare_portion_context(self, frame, button, report, name, planned, lines):
        """Confirm the same exploration picker before inferring a count without OCR."""
        detected, label = self.header_details(frame)
        if detected != name:
            return None
        if label == recipe_key("探索菜肴"):
            return "zh"
        if label != recipe_key("料理探求") or not isinstance(self.vision, _JapaneseExploreVision):
            return None
        # Preserve the narrower Japanese single-portion path, including the
        # screenshot-verified slot counts, quality and removable slot checks.
        start = bool(self.vision._label(frame, (1030, 632, 230, 72), "調理開始", 720))
        plus = self.vision.detect_quantity_plus_button(frame, button)
        if japanese_unmastered_single_portion(
                frame, lines, button=button, report=report, planned=planned,
                picker=True, start_label=start, quantity_plus=plus,
                scales=display_scales(self.rt)):
            return "ja"
        return None

    def free_screen(self, frame):
        return any(label in self.texts(frame, (65, 654, 153, 44))
                   for label in ("退出自由烹饪", "フリーモード終了"))

    def inventory_category(self, frame):
        roi = (99, 111, 145, 29) if self.free_target or self.batch else (99, 181, 145, 29)
        return self.inventory_text(inventory_view(frame, display_scales(self.rt)), roi)

    def appliance(self, frame):
        sx, sy = display_scales(self.rt)
        roi = (panel_x(776, sx), 720-round(70*sy), round(100*sx), round(43*sy))
        aliases = {recipe_key("鍋"): APPLIANCES["pot"],
                   recipe_key("オーブン"): APPLIANCES["oven"],
                   recipe_key("ミキサー"): APPLIANCES["juicer"]}
        return [aliases.get(label, label) for label in self.texts(frame, roi, anchor="world")]

    def portions(self, frame):
        assert self.vision is not None
        # Match the bottom-right cook button's HUD mapping, including its 16:10 coverage.
        roi = self.vision.hud_roi((1000, 575, 240, 67), vertical_anchors=(720,))
        lines = self.texts(frame, roi, anchor="world")
        if lines:
            return lines
        fallback = self.vision.hud_roi((1060, 590, 155, 50), vertical_anchors=(720,))
        return [self.enlarged_text(frame, fallback)]

    def reread_portions(self, frame, button, lines, capture, *, bare_context=None):
        """Look again when ``lines``, read off ``frame``, are no clear 「可烹饪1份」: the bubble may still
        be opening, or the dish has no batch control at all.

        It is taken to make 1 only when two pictures in a row show nothing of a count, and none
        before them did: a control or a word seen once means that there is a count, and then only a
        clear 「可烹饪1份」 will do. Another clear count ends the wait."""
        assert self.vision is not None
        bare, counted = 0, False
        previous_context = None
        for _ in range(4):
            if any(count != "1" for line in lines for count in re.findall(r"(\d+)份", line)):
                break
            counted = (counted or any("份" in line or "烹" in line or any(c.isdigit() for c in line) for line in lines)
                       or batch_controls_shown(frame, self.vision, button, display_scales(self.rt)))
            context = None if counted else (
                bare_context(frame, button, lines) if bare_context is not None else "default"
            )
            bare = (bare + 1 if context == previous_context else 1) if context is not None else 0
            previous_context = context
            if bare >= 2:
                self.rt.log("这道菜没有份数可选，一次只做 1 份。")
                return frame, ["可烹饪1份"]
            self.rt.sleep(.3)
            frame = capture()
            current = self.vision.detect_cook_button(frame)
            if self.rt.stopped or current is None or current.kind != button.kind or not current.enabled:
                return frame, []
            button, lines = current, self.portions(frame)
            if single_portion(lines):
                break
        return frame, lines

    def checked_portions(self, capture, inspect, *, bare_context=None):
        """What one press of the cook button makes: (button, slots, count shown, picture), all read off
        the same picture. None when what was chosen is not all in place there, also after the wait
        for the count."""
        frame = capture()
        ready = inspect(frame)
        if ready is None:
            return None
        lines = self.portions(frame)
        if not self.free_target and not single_portion(lines):
            latest, lines = self.reread_portions(
                frame, ready[0], lines, capture, bare_context=bare_context)
            if latest is not frame:
                frame, ready = latest, inspect(latest)
                if ready is None:
                    return None
        return *ready, lines, frame

    def is_catalog(self, frame):
        labels = self.texts(frame, (1038, 12, 115, 35))
        return any(label in labels for label in ("烹饪能力", "料理スキル"))

    def snapshot(self):
        if self.rt.stopped or self.evidence >= 5:
            return
        self.evidence += 1
        try:
            frame = self.rt.capture()
            if isinstance(frame, np.ndarray):
                from obsyc.agent.runtime_paths import data_directory

                path = data_directory(app_root()) / "debug" / "recipe_explore" / (uuid4().hex + ".jpg")
                diagnostics.save_image(path, frame, full_frame=True)
                self.rt.log(f"已保存隐藏 UID 的诊断图：{path.name}")
        except (ValueError, OSError, RuntimeError, cv2.error) as error:
            self.rt.log(f"诊断图保存失败：{type(error).__name__}")

    def stop(self, message, *, halt=False, display=None):
        self.unsafe |= halt
        self.failure_reason = message
        self.show(display or self.t.detail(message))
        self.snapshot()
        self.rt.log(message)
        return False

    def unsupported_reason(self, dish, t=CookingText()):
        groups = self.slots.get(dish, [])
        recipe = self.recipes[dish]
        unlock = self.unlocks.get(dish)
        if unlock and "邻友" in unlock:
            return t("需先获取食谱（邻友或任务解锁）")
        if not (groups and len(groups) == len(recipe["ingredients"]) and recipe["appliance"] in APPLIANCES and unlock):
            return t("配方或解锁资料尚不完整")
        missing_qualities = [
            slot["quality"]
            for slot in recipe["ingredients"]
            if not slot_ranks(slot["quality"], self.limit)
        ]
        if missing_qualities:
            known = [SLOT_QUALITY.index(q) for q in missing_qualities if q in SLOT_QUALITY]
            if not known:
                return t("配方食材品质定义不受支持")
            needed_rank = max(known)
            needed = QUALITY_LABELS[needed_rank]
            current = QUALITY_LABELS[self.limit]
            requested = (
                "white"
                if self.params.get("ordinary_only") is True
                else normalize_cook_max_quality(self.params.get("max_quality"))
            )
            requested_limit = QUALITY_KEYS.index(requested)
            configured = QUALITY_LABELS[requested_limit]
            rare_blocked = needed_rank >= 2 and self.params.get("confirm_rare") is not True
            if t.words:
                reason = t("需要{needed}食材，当前「食材品质上限」为{configured}", needed=t(needed), configured=t(current))
                return reason + (" " + t("未允许自动消耗紫色或金色食材。") if rare_blocked else "")
            if rare_blocked and requested_limit >= needed_rank:
                return f"需要{needed}食材，但未开启「允许自动消耗紫色及以上食材」（当前实际上限：{current}）"
            if rare_blocked:
                return f"需要{needed}食材，当前「食材品质上限」为{configured}且未开启「允许自动消耗紫色及以上食材」"
            return f"需要{needed}食材，当前「食材品质上限」为{configured}"
        return None

    def supported(self, dish):
        return self.unsupported_reason(dish) is None

    def free_capture(self):
        frame = self.rt.capture()
        if self.rt.stopped or not self.free_screen(frame):
            raise InventoryStalled("已离开自由烹饪，停止盘点。")
        return frame

    def enter_catalog(self):
        assert self.vision is not None
        frame = self.rt.capture()
        if self.rt.stopped:
            return False
        if self.is_catalog(frame):
            return True
        if self.free_screen(frame):
            if not clear_ingredients(self.rt, self.vision, self.free_capture, frame):
                return False
            if self.rt.stopped or not toggle_cooking_mode(self.rt):
                return False
        else:
            dish = self.header(frame)
            if not dish or not back_to_catalog(self.rt, self.vision, dish, self.header, self.is_catalog):
                return False
        return self.is_catalog(self.rt.capture())

    def enter_free(self):
        assert self.vision is not None
        frame = self.rt.capture()
        if self.free_screen(frame):
            return True
        picker = self.header(frame)
        if picker and not back_to_catalog(self.rt, self.vision, picker, self.header, self.is_catalog):
            return False
        if self.rt.stopped or not self.is_catalog(self.rt.capture()) or not toggle_cooking_mode(self.rt):
            return False
        return self.free_screen(self.rt.capture())

    def startup_prompt(self, frame):
        assert self.vision is not None
        if self.batch or self.pending_batch:
            if self.is_catalog(frame) or self.free_screen(frame) or self.header(frame):
                return ""
        else:
            if self.header(frame) or (self.vision.detect_explore_button(frame) and self.selected(frame)):
                return ""
            if self.is_catalog(frame) or self.free_screen(frame):
                return "等待选择菜谱\n请在普通烹饪中选中一道待掌握菜谱"
        return "等待进入烹饪界面\n请打开烹饪界面，识别后自动继续"

    def remember(self, name, waiting):
        if not waiting and name in self.records:
            self.records[name] = False
        if not waiting and name not in self.history:
            self.history.add(name)
            if self.account:
                try:
                    save_names(self.account, self.history)
                except OSError as error:
                    raise InventoryStalled("无法保存已掌握菜谱，暂停以免重复制作。") from error

    def selection_failed(self, ingredient, reason, expected_slots):
        message = f"{ingredient} · {reason}"
        if not self.free_target or self.submitted or self.rt.stopped:
            return self.stop(message, halt=True)
        self.rt.log(f"{message}，准备撤回本次选料。")
        # Only unwind our own pre-submit selections, on a freshly checked screen.
        frame = self.free_capture()
        if (self.vision is None or len(self.vision.inspect_slots(frame).slots) != expected_slots
                or not clear_ingredients(self.rt, self.vision, self.free_capture, frame)
                or self.vision.inspect_slots(self.free_capture()).slots):
            return self.stop(message + "，无法确认安全清空，停止操作。", halt=True)
        self.failure_reason = message + "，已撤回选料，未制作。"
        self.show(self.t.detail(self.failure_reason))
        return False

    def explore_one(self, plan=None, expected=None):
        rt, vision, show, t = self.rt, self.vision, self.show, self.t
        assert vision is not None and self.atlas is not None
        self.submitted = False
        frame = rt.capture()
        if self.free_target:
            if not self.free_screen(frame):
                if ("切换至自由烹饪" not in self.texts(frame, (50, 650, 174, 53))
                        and not (self.is_catalog(frame) and "フリーモードに切り替える" in self.texts(frame, (65, 650, 235, 53)))):
                    return self.stop("请在菜谱列表或自由烹饪界面启动该模式。")
                if not toggle_cooking_mode(rt) or not self.free_screen(rt.capture()):
                    return self.stop("未确认已进入自由烹饪。")
        elif not self.header(frame) and not vision.detect_explore_button(frame):
            return self.stop("请在菜谱列表选中一道待掌握的菜谱。")
        name = self.free_target or self.header(frame)
        entry = None
        if not name:
            name = self.selected(frame)
            entry = vision.detect_explore_button(frame)
            if not name or not entry:
                return self.stop("请选中一道待掌握的菜谱后启动自动探索。")
        if expected and name != expected:
            return self.stop("菜谱选择发生变化，取消本次选料。", halt=True)
        rt.log(f"正在探索：{name}")
        recipe = self.recipes[name]
        groups = self.slots.get(name, [])
        reason = self.unsupported_reason(name)
        if reason:
            display = t("「{name}」无法自动探索：{reason}。", name=t(name), reason=self.unsupported_reason(name, t))
            return self.stop(f"「{name}」无法自动探索：{reason}。", display=display)

        show(f"{t('自由烹饪')} · {t(name)}" if self.free_target else t("正在进入「{name}」的选料页", name=t(name)))
        if entry:
            current = rt.capture()
            fresh_entry = vision.detect_explore_button(current)
            if rt.stopped or not fresh_entry or self.selected(current) != name:
                return self.stop("当前选中菜谱有变化，已取消点击。")
            if not rt.click(*fresh_entry.click_point):
                return self.stop("点击「探索菜肴」未成功。")
        card = recipe_card(recipe, t) + f"\n{t('食材上限')} · {t(QUALITY_LABELS[self.limit])}"
        show(card + "\n" + t("正在检查厨具和食材"))

        def capture():
            cur = rt.capture()
            matches_page = self.free_screen(cur) if self.free_target else self.header(cur) == name
            if rt.stopped or not matches_page:
                raise InventoryStalled("探索页面发生变化，停止操作。")
            return cur

        frame = capture()
        if self.verify_entry:
            rt.log(f"已进入「{name}」的探索选料页。")
            return True
        if not clear_ingredients(rt, vision, capture, frame):
            return self.stop("未能确认食材槽已清空，本菜不再继续投料。", halt=True)
        tool = recipe["appliance"]
        if not prepare_appliance(rt, capture, self.appliance, tool):
            return self.stop("厨具切换或收起失败，请检查底部厨具选择栏。", halt=True)
        conflicts = alternative_recipes(name, self.recipes, self.slots) if self.free_target else []
        chosen = []
        references = {}
        initial_counts = {}
        used_stacks = []
        for i, group in enumerate(groups):
            show(card + "\n" + t("正在寻找第 {n}/{total} 份食材", n=i+1, total=len(groups)))
            frame = capture()
            if len(vision.inspect_slots(frame).slots) != i:
                return self.stop("食材槽数量与本次选择不符。", halt=True)
            ingredient = recipe["ingredients"][i]
            tabs = inventory_tabs(ingredient["accepts"], tool)
            ordinary_fish = tabs == (3,) and ingredient["quality"] == "normal"
            unknown_fish = {key for key in self.unconfirmed_fish if key[1] in group} if plan else set()
            if plan:
                group = [plan[i][1]]
            if not tabs:
                return self.stop(f"尚未配置「{ingredient['label']}」的食材分类。")
            best = None
            searched = []
            observed = set()
            excluded_stacks = set()
            ranks = slot_ranks(ingredient["quality"], self.limit)
            if plan:
                if plan[i][0] not in ranks:
                    return self.stop("库存计划与食材品质要求不一致。")
                ranks = (plan[i][0],)
                if len(tabs) > 1:
                    tabs = self.item_tabs.get(plan[i][1], tabs)
            active_tab = None
            active_label = ""
            scales = display_scales(rt)
            def candidates_on(page):
                page = inventory_view(page, scales)
                items = list(inventory(page, self.atlas, group, limit=3))
                observed.update(QUALITY_LABELS[r] for r, _, _ in items)
                usable = []
                for item in items:
                    rank, material, center = item
                    if rank not in ranks:
                        excluded_stacks.add(f"{material}（{QUALITY_LABELS[rank]}）品质不符")
                        continue
                    count = visible_count(page, center, self.inventory_text)
                    key = rank, material, stack_stars(page, center)
                    if ordinary_fish:
                        track_fish_count(unknown_fish, key, count)
                    if within_reserve(count, used_stacks, key, self.reserve, initial_counts.get(key)):
                        usable.append(item)
                    else:
                        initial = initial_counts.get(key, count)
                        used = used_stacks.count(key)
                        if not count:
                            detail = "未读到数量"
                        elif count not in (initial, initial-used):
                            if ordinary_fish:
                                track_fish_count(unknown_fish, key, 0)
                            detail = f"库存变化，原有 {initial}，当前 {count}"
                        else:
                            detail = f"可用 {initial-used}，需保留 {self.reserve}"
                        excluded_stacks.add(f"{material}（{QUALITY_LABELS[rank]}）{detail}")
                return usable

            for tab in tabs:
                label = INVENTORY_TABS[tab][0]
                show(card + "\n" + t("切换到「{label}」", label=t(label)))
                frame = select_inventory_tab(rt, capture, self.inventory_category, tab, bool(self.free_target))
                if frame is None:
                    continue
                active_tab, active_label = tab, label
                searched.append(label)
                wanted = plan[i][1] if plan else ingredient["label"]
                search = t("在「{label}」寻找{item}", label=t(label), item=t(wanted))
                show(f"{card}\n{search} · {i+1}/{len(groups)}")
                rt.log(f"在「{label}」查找{ingredient['label']}。")
                best = min(candidates_on(frame), default=None)
                if best and (best[0] == ranks[0] or
                             (not ordinary_fish and not inventory_thumb(inventory_view(frame, scales)))):
                    break
                for frame in inventory_pages(rt, capture, frame, bool(self.free_target)):
                    if category_index(self.inventory_category(frame)) != tab:
                        return self.stop("食材分类发生变化。", halt=True)
                    current = min(candidates_on(frame), default=None)
                    if unknown_fish and not plan and (not current or current[0] >= 2):
                        rt.sleep(.18)
                        frame = capture()
                        if category_index(self.inventory_category(frame)) != tab:
                            return self.stop("复查鱼类时食材分类发生变化。", halt=True)
                        current = min(candidates_on(frame), default=None)
                    if current and (not best or current[0] <= best[0]):
                        best = current
                    if best and best[0] == ranks[0]:
                        break
                if best and best not in candidates_on(frame):
                    target_rank = best[0]
                    best = None
                    for frame in inventory_pages(rt, capture, frame, bool(self.free_target)):
                        if category_index(self.inventory_category(frame)) != tab:
                            return self.stop("食材分类发生变化。", halt=True)
                        best = min((item for item in candidates_on(frame)
                                    if item[0] <= target_rank), default=None)
                        if best:
                            break
                if best:
                    break
            if not best and len(tabs) == 1 and searched:
                rt.sleep(.4)
                frame = capture()
                if category_index(self.inventory_category(frame)) != active_tab:
                    return self.stop("复查时食材分类发生变化。", halt=True)
                best = min(candidates_on(frame), default=None)
            if not best and len(tabs) == 1 and searched:
                show(card + "\n" + t("再次确认「{label}」中的{item}", label=t(active_label), item=t(ingredient["label"])))
                rt.sleep(.4)
                frame = capture()
                if category_index(self.inventory_category(frame)) != active_tab:
                    return self.stop("复查时食材分类发生变化。", halt=True)
                best = min(candidates_on(frame), default=None)
            if not best and len(searched) != len(tabs):
                return self.stop(f"未能查完「{ingredient['label']}」的指定分类，请检查左侧分类栏。")
            if not best:
                if excluded_stacks:
                    rt.log("已识别但未选用：" + "、".join(sorted(excluded_stacks)[:8]))
                return self.stop(ingredient_missing("、".join(searched), ingredient["label"], ranks, observed))
            if ordinary_fish and best[0] >= 2:
                if unknown_fish:
                    names = "、".join(sorted({key[1] for key in unknown_fish}))
                    return self.stop(f"{names}的白色或蓝色库存未确认，不自动改用紫色或金色鱼。")
                rt.log(f"未找到符合配方及保留量的白色或蓝色{ingredient['label']}，按品质上限选用"
                       f"{best[1]}（{QUALITY_LABELS[best[0]]}）。")
            confirmed = capture()
            if category_index(self.inventory_category(confirmed)) != active_tab or best not in candidates_on(confirmed):
                return self.stop("分类或食材位置已变化。", halt=True)
            panel = inventory_view(confirmed, scales)
            before = visible_count(panel, best[2], self.inventory_text)
            stack = (*best[:2], stack_stars(panel, best[2]))
            initial = initial_counts.setdefault(stack, before)
            if not within_reserve(before, used_stacks, stack, self.reserve, initial):
                return self.stop("库存变化或数量未确认。", halt=True)
            if best[0] > self.limit:
                return self.stop("食材超过本次自动投料上限。", halt=True)
            if rt.stopped or not rt.click(*inventory_point(*best[2], scales)):
                return self.stop("未能点击食材。", halt=True)
            problem = verify_placement(rt, capture, vision, self.atlas, best, chosen, self.reserve,
                                       self.inventory_text, self.limit, self.max_quality, before, initial, scales,
                                       references=references, source_icon=icon_sample(panel, best[2]),
                                       used_stacks=used_stacks, stack=stack)
            if problem:
                return self.selection_failed(best[1], problem, i+1)
            used_stacks.append(stack)
            chosen.append(best[:2])
            rt.log(f"已选第 {i+1} 份食材：{best[1]}（{QUALITY_LABELS[best[0]]}）")
        ranks_used = [rank for rank, _ in chosen]

        def inspect(cur):
            btn = vision.detect_cook_button(cur)
            report = vision.inspect_slots(cur, max_quality=self.max_quality)
            if (not btn or not btn.enabled or len(chosen) != len(groups)
                    or not verified_tray(cur, self.atlas, report, chosen, self.limit, display_scales(rt), references=references)
                    or APPLIANCES[tool] not in self.appliance(cur)):
                return None
            return btn, report

        def bare_context(cur, _button, lines):
            # Both bare frames must independently verify the recipe, appliance,
            # exact tray contents and quality. An unknown or changed picker
            # never qualifies for the inferred one-portion path.
            ready = inspect(cur)
            if rt.stopped or ready is None:
                return None
            button, report = ready
            return self.bare_portion_context(cur, button, report, name, len(groups), lines)

        checked = self.checked_portions(capture, inspect, bare_context=bare_context)
        if checked is None:
            return self.stop("未确认制作条件。", halt=True)
        btn, report, portions, frame = checked
        if not portion_confirmed(frame, portions, free=bool(self.free_target), button=btn,
                                 report=report, planned=len(groups), scales=display_scales(rt),
                                 allow_rare=self.params.get("confirm_rare") is True and self.limit >= 2):
            reason = "自由烹饪的投料数量或槽位标记未确认" if self.free_target else "未明确识别到「可烹饪1份」"
            return self.stop(f"{reason}，已取消制作。", halt=True)
        if self.free_target:
            rt.log(f"已核对自由烹饪单份配方，托盘共 {len(chosen)} 格，食材和品质均匹配。")
        if any(rank >= 2 for rank in ranks_used) and self.params.get("confirm_rare") is not True:
            return self.stop("未允许自动消耗紫色或金色食材。", halt=True)
        if self.runs >= self.max_runs or rt.stopped:
            return False
        if self.free_target and conflicting_plan(chosen, conflicts):
            return self.stop("这组食材可能做出其他菜肴，已停在制作前。")
        show(f"{card}\n{t('投料')} · " + "、".join(t(item) for _, item in chosen))
        if rt.stopped or btn is None or not rt.click(*btn.click_point):
            return self.stop("开始烹饪的点击未成功。", halt=True)
        self.submitted = True
        self.runs += 1
        rt.log(f"本次已提交 {self.runs}/{self.max_runs} 次制作。")
        if self.free_target and self.attempts_file is not None:
            self.attempted.add(name)
            try:
                save_names(self.attempts_file, self.attempted)
            except OSError:
                rt.log("未能保存尝试记录，结算后暂停。")
                self.history_error = True

        def returned(cur):
            if self.free_target:
                return self.free_screen(cur) or self.is_catalog(cur)
            return (self.is_catalog(cur) and self.selected(cur) == name
                    and vision.detect_cook_button(cur) and not vision.detect_explore_button(cur))

        def rejection(cur):
            message = self.enlarged_text(cur, (510, 164, 263, 35))
            return rejected_ingredient(message, APPLIANCES[tool], chosen)

        result = finish_cooking(rt, vision, name, self.texts, show, returned, bool(self.free_target),
                                allow_rare=self.params.get("confirm_rare") is True and self.limit >= 2 and any(r >= 2 for r in ranks_used),
                                check_rejection=rejection if self.free_target else None, t=t)
        if result == "unverified" and self.free_target and not rt.stopped:
            current = rt.capture()
            if (self.free_screen(current) and not vision.detect_high_quality_warning(current)
                    and not vision.inspect_slots(current).slots):
                return result
        if result is not True:
            return self.stop("制作结果未确认，停止继续投料。")
        if not self.free_target:
            self.remember(name, False)
        return result

    def _run_free_batch(self):
        rt, vision, show, t = self.rt, self.vision, self.show, self.t
        assert vision is not None and self.atlas is not None
        assert self.account is not None and self.pending_file is not None and self.attempts_file is not None
        if rt.stopped or not self.enter_free():
            return self.stop("请在自由烹饪界面启动批量解锁。")
        try:
            start = self.free_capture()
            if not clear_ingredients(rt, vision, self.free_capture, start):
                return self.stop("未能清空自由烹饪食材槽。")
            if self.verify_entry:
                return True
            rt.log(f"已记录掌握 {len(self.history)} 道，另有 {len(self.attempted)} 道已尝试，本次不重复制作。")
            if self.attempted & self.records.keys():
                rt.log("有已尝试但未确认解锁的菜谱，暂不重复制作。开启「自由烹饪前重新扫描菜谱」可核实。")
            stock = scan_free_inventory(rt, self.free_capture, self.inventory_category, self.atlas,
                                        self.inventory_text, show, self.limit, reserve=self.reserve,
                                        unconfirmed_fish=self.unconfirmed_fish, t=t)
        except InventoryStalled as error:
            return self.stop(str(error))
        if not stock:
            return self.stop("未能确认可用库存，请检查食材识别和品质上限。")
        stock = {key: count for key, count in stock.items() if count > 0}
        if not stock:
            return finish_batch(rt, show, "自由烹饪", t("每组保留 {n} 个后无可用食材", n=self.reserve), t=t)

        for dish, groups in self.slots.items():
            if dish not in self.recipes:
                continue
            for slot, group in zip(self.recipes[dish]["ingredients"], groups):
                tabs = inventory_tabs(slot["accepts"], self.recipes[dish]["appliance"])
                if len(tabs) == 1:
                    for item in group:
                        self.item_tabs[item] = tabs
        completed = skipped = 0
        rt.log(f"盘点完成：{len(stock)} 种可用食材。综合菜谱和本地记录，排除 {len(self.history | self.attempted)} 道。")
        visible_categories = {category for _, category, _ in CATALOG_TABS}

        def eligible(name):
            return self.supported(name) and (
                self.recipes[name]["category"] not in visible_categories or self.records.get(name) is True
            )

        excluded = self.history | self.attempted
        oversized = sum(1 for name in self.recipes if name not in excluded and eligible(name)
                        and len(self.slots[name]) > FREE_SLOT_LIMIT)
        if oversized:
            rt.log(f"自由烹饪最多支持 {FREE_SLOT_LIMIT} 格，已跳过 {oversized} 道四格配方，可在普通菜谱中探索。")
        queue = batch_candidates(self.recipes, self.slots, stock, excluded, eligible, self.limit)
        if not queue:
            return finish_batch(rt, show, "自由烹饪", "当前库存和设置下无可解锁菜谱", t=t)
        rt.log(f"根据现有食材匹配到 {len(queue)} 道候选菜谱，逐道核对。")
        blocked = {}
        retried = set()
        for name, initial_plan in queue:
            if self.runs >= self.max_runs:
                return finish_batch(rt, show, "自由烹饪", "已达到本次制作上限", completed, skipped, t=t)
            if rt.stopped:
                return False
            plan = initial_plan
            tool = self.recipes[name]["appliance"]
            if any(stock[key] < plan.count(key) or key[1] in blocked.get(tool, ()) for key in plan):
                choices = batch_candidates(self.recipes, self.slots, stock, set(self.recipes) - {name}, eligible,
                                           self.limit, blocked=blocked)
                if not choices:
                    skipped += 1
                    continue
                plan = choices[0][1]
            self.free_target = name
            if not self.enter_free():
                return self.stop("未返回自由烹饪，暂停后续制作。")
            rt.log(f"自由烹饪「{name}」：" + "、".join(item for _, item in plan))
            try:
                result = self.explore_one(plan)
            except RejectedIngredient as error:
                self.snapshot()
                item = str(error)
                self.attempted.discard(name)
                try:
                    save_names(self.attempts_file, self.attempted)
                except OSError:
                    return self.stop("无法撤销被拒绝的制作记录，暂停选料。")
                blocked.setdefault(tool, set()).add(item)
                reason = f"{item}无法放入{APPLIANCES[tool]}"
                rt.log(f"「{name}」{reason}，已计入提交次数，未计入解锁。")
                problem = t("{item}无法放入{tool}", item=t(item), tool=t(APPLIANCES[tool]))
                show(f"{t(name)} · {problem}\n{t('清空槽位并重新配料')}")
                try:
                    if not clear_ingredients(rt, vision, self.free_capture, self.free_capture()):
                        return self.stop("未确认食材槽已清空，暂停选料。")
                except InventoryStalled as exc:
                    return self.stop(str(exc))
                if name not in retried:
                    retried.add(name)
                    choices = batch_candidates(self.recipes, self.slots, stock, set(self.recipes) - {name},
                                               eligible, self.limit, blocked=blocked)
                    if choices:
                        queue.append(choices[0])
                        rt.log(f"「{name}」已重新配料，排到本轮末尾再试一次。")
                        continue
                skipped += 1
                rt.log(f"「{name}」无可用替代或已重试，继续下一道。")
                continue
            except InventoryStalled as error:
                result = self.stop(str(error), halt=True)
            if rt.stopped:
                return False
            if not result:
                if self.unsafe or self.submitted:
                    return False
                if not self.free_screen(rt.capture()):
                    return self.stop("无法确认结算或当前界面，已停止继续投料。")
                skipped += 1
                rt.log(f"跳过「{name}」：{self.failure_reason}")
                continue
            for key in plan:
                stock[key] -= 1
            if self.history_error:
                return self.stop("无法保存本地尝试记录，请检查目录写入权限。")
            if result == "unverified":
                # Submission and reward are confirmed, but the dish is not.
                # The pre-submit attempt guard stays on disk until a fresh scan.
                skipped += 1
                rt.log(f"「{name}」已领取产物，未确认解锁。已扣减本轮库存，保留尝试记录，继续下一道。")
                show(t(name) + " · " + t("已领取产物，未确认解锁\n保留尝试记录，继续下一道"))
                continue
            completed += 1
            self.history.add(name)
            self.attempted.discard(name)
            try:
                save_names(self.account, self.history)
                save_names(self.attempts_file, self.attempted)
                save_names(self.pending_file, {n for n, waiting in self.records.items() if waiting} - self.history)
            except OSError:
                return self.stop("无法更新本地菜谱记录，暂停后续制作。")
        reason = "本轮候选已处理完" if skipped else "当前没有更多可解锁菜谱"
        return finish_batch(rt, show, "自由烹饪", reason, completed, skipped, t=t)

    def run(self):
        rt, params, show, t = self.rt, self.params, self.show, self.t
        try:
            self.reserve = int(str(params.get("reserve", 1)))
            self.max_runs = int(str(params.get("max_runs", 5)))
            if not (0 <= self.reserve <= 999 and 1 <= self.max_runs <= 999):
                raise ValueError
        except ValueError:
            rt.log("食材保留量或制作上限无效，已停止。")
            return False
        if params.get("confirm_rare") is not True:
            rt.log("未允许自动消耗高品质食材，跳过紫色和金色食材。")
        rt.log(f"本次食材品质上限：{QUALITY_LABELS[self.limit]}。")
        rt.log("开始批量自由烹饪。" if self.batch else "开始批量解锁菜谱。" if self.pending_batch else "开始单道制作。")
        self.vision = _JapaneseExploreVision(rt, horizontal_scale_fn=lambda: display_scales(rt)[0],
                                    vertical_scale_fn=lambda: display_scales(rt)[1])
        data = RESOURCE / "data"
        load = lambda file: json.loads((data / file).read_text(encoding="utf-8"))
        self.recipes = {r["name"]: r for r in load("cuisine_recipes.json")}
        self.slots = load("cuisine_slot_items.json")
        self.unlocks = load("cuisine_unlocks.json")
        self.atlas = IngredientAtlas(data / "cuisine_ingredient_icons.npz")

        try:
            if not wait_for_cooking(rt, show, self.startup_prompt, t=t):
                return False
            self.account = history_path("".join(self.texts(rt.capture(), (1140, 699, 128, 21))))
            if not self.account:
                self.account = history_path("".join(self.texts(rt.capture(), (1130, 695, 150, 25))))
            if self.account:
                self.pending_file = self.account.with_suffix(".pending.json")
                self.attempts_file = self.account.with_suffix(".attempts.json")
                try:
                    self.archived = load_names(self.account)
                    self.attempted = load_names(self.attempts_file) - self.archived
                except (ValueError, OSError) as error:
                    return self.stop(f"读取账号菜谱记录失败（{type(error).__name__}），暂停以免重复制作。")
                self.history = self.archived.copy()
                self.reuse = self.mode == "catalog" and self.batch and self.pending_file.is_file() and params.get("rescan") is not True
                if self.reuse:
                    try:
                        waiting = load_names(self.pending_file) - self.history
                    except (ValueError, OSError) as error:
                        return self.stop(f"待掌握记录无法读取（{type(error).__name__}），请用批量解锁菜谱刷新。")
                    self.records = {name: True for name in waiting if name in self.recipes}
            elif self.batch:
                return self.stop("无法识别账号，不能核对制作历史，已暂停以免重复消耗。")
            else:
                rt.log("未识别账号，本次普通探索无法保存跨任务记录。")
            if not self.batch and not self.pending_batch:
                return self.explore_one() is True

            catalog = ()
            if self.reuse:
                message = f"复用当前账号菜谱 · 已掌握 {len(self.history)} 道 · 待掌握 {len(self.records)} 道"
                rt.log(message + "，跳过菜谱扫描。")
                show(f"{t('复用当前账号菜谱')} · {t('已掌握')} {len(self.history)} · {t('待掌握')} {len(self.records)}\n"
                     + t("准备盘点食材"))
            else:
                rt.log("仅点击带「待掌握」标记的菜谱。" if self.pending_batch else "逐张核对并刷新当前账号的菜谱记录。")
                if not self.enter_catalog():
                    return self.stop("无法确认普通菜谱界面，停止批量操作。")
                catalog = scan_catalog(rt, self.vision, self.is_catalog, self.selected, self.pending_batch, show,
                                       recipes=self.recipes, records=self.records, read=self.texts,
                                       on_record=self.remember, missed=self.missed, t=t)
            completed = skipped = 0
            if self.pending_batch:
                for dish in catalog:
                    reason = self.unsupported_reason(dish)
                    if reason:
                        skipped += 1
                        rt.log(f"跳过「{dish}」：{reason}。")
                        continue
                    try:
                        result = self.explore_one(expected=dish)
                    except InventoryStalled as error:
                        result = self.stop(str(error), halt=True)
                    if self.unsafe or (self.submitted and result is not True):
                        return False
                    if result is True:
                        completed += 1
                        if self.runs >= self.max_runs:
                            return finish_batch(rt, show, "批量解锁", "已达到本次制作上限", completed, skipped, t=t)
                        continue
                    rt.log(f"跳过「{dish}」：{self.failure_reason}")
                    show(f"{t('跳过')}「{t(dish)}」\n{t.detail(self.failure_reason)}")
                    if not back_to_catalog(rt, self.vision, dish, self.header, self.is_catalog):
                        return self.stop("未确认已返回菜谱列表，停止继续选料。")
                    skipped += 1
            elif not self.reuse:
                for _ in catalog:
                    pass
            if rt.stopped:
                return False
            if self.missed:
                return self.stop(f"有 {len(self.missed)} 张卡片未核实，未覆盖待掌握清单，请重新扫描。")
            if not self.reuse and self.account and self.pending_file is not None:
                # Only a finished scan can invalidate old guards. Unseen dishes
                # (including free-only recipes) retain their duplicate protection.
                remaining = {name for name, waiting in self.records.items() if waiting}
                corrected = remaining & (self.history | self.attempted)
                self.history.difference_update(remaining)
                self.attempted.difference_update(self.records)
                try:
                    save_names(self.pending_file, remaining)
                    save_names(self.account, self.history)
                    if self.attempts_file is not None:
                        save_names(self.attempts_file, self.attempted)
                except OSError as error:
                    return self.stop(f"保存本轮菜谱记录失败（{type(error).__name__}）。")
                if corrected:
                    rt.log(f"已重新确认 {len(corrected)} 道仍待掌握，解除旧记录的重复制作保护。")
                rt.log(f"已保存本次核对的 {len(self.records)} 道菜谱，仍待掌握 {len(remaining)} 道。")
            if self.pending_batch:
                reason = "本轮待掌握菜谱已处理完" if completed or skipped else "未发现待掌握菜谱"
                return finish_batch(rt, show, "批量解锁", reason, completed, skipped, t=t)
        except InventoryStalled as error:
            return self.stop(str(error))
        except (ValueError, OSError) as error:
            return self.stop(f"菜谱扫描中断（{type(error).__name__}）：{error}")

        return self._run_free_batch()


@agent_action("obsyc.recipe_explore")
class RecipeExploreAction(CustomAction):
    def run(self, context, argv):
        params = parse_custom_param(argv.custom_action_param)
        if params.get("mode") not in ("catalog", "pending", "current"):
            from obsyc.agent.telemetry import record_task_metrics

            record_task_metrics(mode="hint_overlay")
            return RecipeHintAction().run_overlay(context)
        # Sequential pipeline overrides replace custom_action_param as a whole.
        # Use attach for the independent quality selector so it cannot reset the mode.
        node = context.get_node_data(argv.node_name) or {}
        settings = node.get("attach") or {}
        for key in ("max_quality", "reserve", "max_runs", "confirm_rare", "rescan"):
            if key in settings:
                params = {**params, key: settings[key]}
        rt = Runtime(context)
        with progress_overlay(rt) as show:
            japanese = recipe_overlay_japanese()
            return self.explore(rt, params, lambda text: show(recipe_overlay_text(text, japanese)))

    def explore(self, rt, params, show):
        from obsyc.agent.telemetry import record_task_metrics

        session = _ExploreSession(rt, params, show, t=CookingText.load())
        try:
            return session.run()
        finally:
            record_task_metrics(
                mode=session.mode,
                max_quality=session.max_quality,
                runs=session.runs,
                new_unlocked=len(session.history - session.archived),
                reused_catalog=session.reuse,
                missed_cards=len(session.missed),
                stop_reason=session.failure_reason or ("manual_stop" if rt.stopped else ""),
            )

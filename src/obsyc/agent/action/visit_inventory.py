"""Gift dialogue, inventory search and verified one-shot submission."""

import json
import re
import sys
from urllib.request import urlopen
from functools import lru_cache

import cv2
import numpy as np

from obsyc.agent.action import npc_chat as chat
from obsyc.agent.action import visit_menu
from obsyc.agent.action.visit_controls import click_verified
from obsyc.agent.action import visit_gifts as gifts
from obsyc.agent.daily.runtime import RESOURCE
from obsyc.agent.diagnostics import diagnostic_image, save_image
from obsyc.agent.game_view import scale_vertical_roi
from obsyc.agent.runtime_paths import data_directory
from obsyc.paths import app_root

FENCE = "旷野木栅栏"
PANEL = (45, 0, 150, 80)
RECIPIENT = (72, 12, 345, 50)
ITEM_NAME = (636, 199, 205, 49)
GIVE_BUTTON = (590, 415, 295, 120)
SEARCH_SCREENS = 3  # Initial view plus two scrolls per direction.
BUDGET_ITEM_SECONDS = 12
BUDGET_FILTER_SCROLLS = 5
BUDGET_ALL_SCROLLS = 30
BUDGET_ALL_SECONDS = 45


@lru_cache(maxsize=24)
def _template(key, scale):
    path = RESOURCE / "image" / "npc_visit" / f"{key}.png"
    gray = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    return cv2.resize(gray, None, fx=1, fy=scale, interpolation=cv2.INTER_AREA)


def _match(frame, key, roi, minimum=0.84, *, scale=1.0):
    anchor = 0 if key in ("panel", "category") else 360
    x, y, w, h = scale_vertical_roi(roi, scale, anchor_y=anchor, pad_y=6)
    crop = cv2.cvtColor(frame[y : y + h, x : x + w, :3], cv2.COLOR_BGR2GRAY)
    ref = _template(key, scale)
    if crop.shape[0] < ref.shape[0] or crop.shape[1] < ref.shape[1]:
        return None
    _, score, _, pos = cv2.minMaxLoc(cv2.matchTemplate(crop, ref, cv2.TM_CCOEFF_NORMED))
    if score >= minimum:
        return (x + pos[0], y + pos[1], ref.shape[1], ref.shape[0])
    return None


def _read(runtime, frame, scale, roi, *, anchor=360):
    box = scale_vertical_roi(roi, scale, anchor_y=anchor, pad_y=5)
    return "".join(chat._compact_text(hit.text) for hit in runtime.ocr(frame=frame, roi=box))


def _recipient_matches(runtime, frame, scale, names):
    header = _read(runtime, frame, scale, RECIPIENT, anchor=0).replace("：", ":")
    return header.startswith("赠礼") and header[2:].lstrip(":") in names


def _scroll(runtime, x, y, delta, delay, *, steps=2):
    if runtime.stopped:
        return False
    if sys.platform == "win32":
        # Keep the pointer over the desired pane on each wheel tick.
        if not runtime.scroll_in_place(x, y, dy=delta, steps=steps):
            return False
        runtime.sleep(delay)
        return True
    return runtime.scroll(x, y, dy=delta, steps=steps, post_delay=delay) is not False


def _filter_furniture(runtime, capture, scale, target, *, retry=False):
    """Select a visible menu label, even when the list retained its scroll offset."""
    frame = capture()
    if frame is None or not _match(frame, "category", (883, 0, 155, 50), 0.78, scale=scale):
        return False
    button = scale_vertical_roi((934, 667, 32, 31), scale, anchor_y=720)
    menu = scale_vertical_roi((855, 361, 188, 286), scale, anchor_y=720)
    labels = ("全部", "起居", "功能", "装饰", "房间", "户外", "设施")
    # A failed first pass may have left the dropdown open.
    visible_menu = retry and sum(chat._compact_text(h.text) in labels for h in
                                 runtime.ocr(frame=frame, roi=menu)) >= 2
    if runtime.stopped or (not visible_menu and runtime.click_box(button, post_delay=0.4) is False):
        return False
    for attempt in range(4):
        frame = capture()
        if frame is None:
            return False
        hits = {chat._compact_text(h.text): h.box for h in runtime.ocr(frame=frame, roi=menu)}
        if target in hits:
            if runtime.stopped or runtime.click_box(hits[target], post_delay=0.5) is False:
                return False
            frame = capture()
            if frame is None:
                return False
            remaining = {chat._compact_text(h.text) for h in runtime.ocr(frame=frame, roi=menu)}
            return len(remaining.intersection(labels)) < 2
        visible = [labels.index(label) for label in hits if label in labels]
        if len(visible) < 2 or attempt == 3:
            return False
        index = labels.index(target)
        if min(visible) < index < max(visible):
            runtime.sleep(0.25)
            continue
        delta = -120 if index > max(visible) else 120
        y = menu[1] + menu[3] // 2
        if not _scroll(runtime, 950, y, delta, 0.4):
            return False
    return False


@lru_cache(maxsize=1)
def _gift_icons():
    # Handbook icons from client/src/data/aggregatorWikiIcons.json. Grayscale
    # on neutral gray at 52 px, calibrated against the captured fence icon.
    path = RESOURCE / "data" / "visit_gift_icons.npz"
    if not path.is_file():
        return {}
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


@lru_cache(maxsize=1)
def _handbook_paths():
    path = RESOURCE / "data" / "neighbor_gift_index.json"
    try:
        return json.loads(path.read_text("utf-8"))
    except (OSError, ValueError):
        return {}


def handbook_image(name):
    # Only fetch a validated handbook asset ID. Never put user input in a URL.
    path = _handbook_paths().get(name, "")
    if not re.fullmatch(r"[a-f0-9]/[a-f0-9]{2}/[a-z0-9]+[.]png", path):
        return None
    cache = RESOURCE.parent / "cache"
    local = cache / "aggregator" / "icons" / (name + ".png")
    saved = cache / "neighbor_gifts" / path.split("/")[-1]
    for source in (local, saved, None):
        try:
            if source is None:
                with urlopen("https://patchwiki.biligame.com/images/xbgd/" + path, timeout=3) as response:
                    data = response.read(2_000_001)
            else:
                data = source.read_bytes()
            if len(data) > 2_000_000 or not data.startswith(b"\x89PNG"):
                continue
            if max(int.from_bytes(data[i:i+4], "big") for i in (16, 20)) > 1024:
                continue
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
            if image is None or image.ndim != 3 or image.shape[2] != 4:
                continue
            if source is None:
                try:
                    saved.parent.mkdir(parents=True, exist_ok=True)
                    saved.write_bytes(data)
                except OSError:
                    pass
            return image
        except (OSError, ValueError, cv2.error):
            continue
    return None


def _custom_icon(name):
    image = handbook_image(name)
    if image is None:
        return None
    alpha = image[:, :, 3] / 255
    gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    icon = cv2.resize((gray * alpha + 155 * (1-alpha)).astype("uint8"),
                      (52, 52), interpolation=cv2.INTER_AREA)
    return icon


@lru_cache(maxsize=96)
def _gift_templates(name, scale):
    icon = _gift_icons().get(name)
    if icon is None:
        icon = _custom_icon(name)
        if icon is None:
            return ()
    # Ignore the circular slot rim and the quantity printed at bottom right.
    return tuple(cv2.resize(icon[6:46, 6:46], (size, round(size * scale)),
                            interpolation=cv2.INTER_AREA) for size in (40, 37, 43))


def _contrast(gray):
    return cv2.subtract(gray, cv2.GaussianBlur(gray, (0, 0), 2), dtype=cv2.CV_32F)


# Sample the circular inventory background away from the rim and quantity.
_yy, _xx = np.ogrid[-26:26, -26:26]
_radius = _xx ** 2 + _yy ** 2
_SLOT_RING = (_radius >= 22 ** 2) & (_radius <= 25 ** 2) & ((_xx < 0) | (_yy < 0))


@lru_cache(maxsize=96)
def _slot_templates(name, background):
    original = _gift_icons()[name]
    # The bundled atlas stores transparent pixels on a flat gray background.
    icon = np.where(original == 155, background, original).astype(np.uint8)
    variants = []
    for size in (42, 46, 50, 54, 58, 62):
        image = cv2.resize(icon, (size, size), interpolation=cv2.INTER_AREA)
        pad = round(size * 0.16)
        variants.append((image[pad:-pad, pad:-pad], _contrast(image)[pad:-pad, pad:-pad]))
    return variants


def _slot_candidates(frame, scale, name, centers):
    """Rank only real inventory slots. A score is never permission to give the item."""
    half = round(26 * scale)
    hits = []
    for x, y in centers:
        patch = frame[y-half:y+half, x-26:x+26, :3]
        if patch.shape[:2] != (2 * half, 52):
            continue
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        if half != 26:
            gray = cv2.resize(gray, (52, 52), interpolation=cv2.INTER_AREA)
        background = int(np.median(gray[_SLOT_RING]) // 10) * 10 + 5
        edges = _contrast(gray)
        best = 0.0
        for ref, outline in _slot_templates(name, background):
            base = cv2.matchTemplate(gray, ref, cv2.TM_CCOEFF_NORMED)
            shape = cv2.matchTemplate(edges, outline, cv2.TM_CCOEFF_NORMED)
            score = cv2.minMaxLoc(0.45 * base + 0.55 * shape)[1]
            best = max(best, score)
        hits.append((best, x, y))
    return sorted(hits, reverse=True)


def _icon_cells(frame, scale, name):
    x, y, w, h = scale_vertical_roi((885, 53, 300, 590), scale, anchor_y=360, pad_y=6)
    grid = cv2.cvtColor(frame[y:y+h, x:x+w, :3], cv2.COLOR_BGR2GRAY)
    hits = []
    for ref in _gift_templates(name, scale):
        scores = cv2.matchTemplate(grid, ref, cv2.TM_CCOEFF_NORMED)
        # A lookalike can score above the target. Suppress that slot, not the whole page.
        for _ in range(3):
            _, score, _, (px, py) = cv2.minMaxLoc(scores)
            if score < 0.68:
                break
            hits.append((score, x + px + ref.shape[1] // 2, y + py + ref.shape[0] // 2))
            radius = round(28 * scale)
            scores[max(0, py-radius):py+radius+1, max(0, px-28):px+29] = -1
    if name in _gift_icons() and not any(score >= 0.80 for score, _, _ in hits):
        centers = gifts.visible_cells(frame, scale)
        if centers:
            # Low-contrast furniture can look different on another rarity background.
            hits = [(score, cx, cy) for score, cx, cy in hits
                    if any(abs(cx - a) < 14 and abs(cy - b) < 14 * scale for a, b in centers)]
            ranked = _slot_candidates(frame, scale, name, centers)
            hits.extend(hit for hit in ranked[:2] if hit[0] >= 0.54)
    cells = []
    for _, cx, cy in sorted(hits, reverse=True):
        if not any(abs(cx - a) < 24 and abs(cy - b) < 24 * scale for a, b in cells):
            cells.append((cx, cy))
    return cells[:3]


def _seen_on_previous_page(previous, frame, x, y, scale, *, reverse=False):
    """Skip verified icons only in the same column and expected direction of motion."""
    half = round(18 * scale)
    area = frame[y-half-6:y+half+6, x-24:x+24, :3]
    for old_x, old_y, patch in previous:
        movement = y - old_y if reverse else old_y - y
        if abs(old_x - x) > 7 or movement <= 8:
            continue
        # Match the central pixels, excluding the selection ring. Absolute color
        # error distinguishes recolors of otherwise identical furniture.
        error = cv2.minMaxLoc(cv2.matchTemplate(area, patch, cv2.TM_SQDIFF))[0]
        if error < patch.size * 12 ** 2:
            return True
    return False


def _cached_cell(positions, key, frame):
    if key not in positions:
        return None
    x, y, patch = positions[key]
    current = frame[y-16:y+16, x-16:x+16, :3]
    if current.shape == patch.shape and cv2.norm(current, patch, cv2.NORM_L1) < patch.size * 8:
        return x, y
    return None


def _same_grid(grid, previous):
    # A single new icon on a nearly empty page barely changes the global mean.
    diff = np.abs(grid - previous)
    return diff.mean() < 2 and np.count_nonzero(diff.max(axis=2) > 32) < 30


def _full_grid(frame, scale):
    # Faded placeholders below the available inventory do not justify more scrolling.
    bottom = 360 + round(190 * scale)
    return sum(
        np.std(frame[y-13:y+13, x-13:x+13, :3], axis=(0, 1)).mean() >= 17
        for x, y in gifts.visible_cells(frame, scale) if y >= bottom
    ) >= 3


def _save_missed_grids(runtime, missed_grids):
    # Keep only the last failed search for each built-in budget item.
    for item, grids in missed_grids.items():
        try:
            path = data_directory(app_root()) / "debug" / "neighbor_gifts" / f"{item}.png"
            save_image(path, cv2.hconcat(grids), full_frame=False)
            runtime.log(f"【友邻任务】未找到「{item}」，已记录 {len(grids)} 屏物品栏 · {path}", detail=True)
        except (OSError, ValueError, cv2.error) as exc:
            runtime.log(f"【友邻任务】记录物品栏失败 · {exc}", detail=True)


def _select_inventory_gift(runtime, config, items, strategy, clock, positions=None):
    """Inspect inventory details only. Submission stays in the verified dialogue flow."""
    names = {chat._compact_text(n) for n in config.target_candidates}
    scale, hs = chat._runtime_scales(runtime)
    budget = strategy == "budget"
    deadline = clock() + 60 + (BUDGET_ALL_SECONDS if budget else 0)
    header_x, header_y, width, height = scale_vertical_roi(RECIPIENT, scale, anchor_y=0, pad_y=5)
    verified_header = None

    def capture():
        nonlocal verified_header
        if runtime.stopped or clock() >= deadline:
            return None
        frame = runtime.capture()
        if frame.shape[:2] != (720, 1280) or hs < 0.999:
            return None
        if not _match(frame, "panel", PANEL, 0.76, scale=scale):
            return None
        # Only skip OCR on byte-identical headers in this search. The submission
        # path always reads the recipient and the item again on two fresh frames.
        header = frame[header_y:header_y + height, header_x:header_x + width]
        if verified_header is None or not np.array_equal(verified_header, header):
            if not _recipient_matches(runtime, frame, scale, names):
                return None
            verified_header = header.copy()
        return frame

    def searches():
        plan = tuple(gifts.search_plan(items, strategy))
        if strategy == "custom":
            if not plan:
                runtime.log(f"【友邻任务】图鉴未找到「{items[0]}」的赠礼分类，跳过查找")
                return
            tab, category, _ = plan[0]
            title = {215: "食物", 273: "植物", 331: "生物", 389: "服饰", 447: "家具", 505: "材料"}[tab]
            runtime.log(f"【友邻任务】{items[0]} · 只查找{title}" + (f" · {category}" if category else ""))
        if strategy == "custom" and len(items) == 1 and items[0] != FENCE:
            has_icon = bool(_gift_templates(items[0], scale))
            if has_icon:
                runtime.log("【友邻任务】优先按图鉴图标定位自定义礼物")
                for step in plan:
                    yield *step, True
                runtime.log("【友邻任务】图标未命中，改用逐格核对")
            else:
                runtime.log("【友邻任务】无可用图标，改用逐格核对")
            for tab, label, allowed in plan:
                # The icon pass already selected this filter. Keep it open for the detail pass.
                yield tab, None if has_icon else label, allowed, False
            return
        if budget:
            for index, step in enumerate(plan):
                item = next(iter(step[2]))
                if index:
                    runtime.log(f"【友邻任务】上一件未找到，改查「{item}」")
                # Each budget building has a local icon. Do not click unrelated cells.
                yield *step, item != FENCE and bool(_gift_templates(item, scale))
            return
        for step in plan:
            allowed = step[2]
            fast = len(allowed) == 1 and FENCE not in allowed and next(iter(allowed)) in _gift_icons()
            yield *step, fast
            # A detail pass stays in the same filter and precedes the next candidate.
            if fast and step[0] == 447 and step[1] not in (None, "全部"):
                runtime.log(f"【友邻任务】{next(iter(allowed))} · 图标未命中，在{step[1]}逐格核对名称")
                yield 447, None, allowed, False

    positions = {} if positions is None else positions
    missed_grids = {}
    active_filter = None
    active_tab = None
    bottom_verified = False
    for tab, label_filter, allowed, fast in searches():
        if capture() is None:
            return None
        tab_box = scale_vertical_roi((1208, tab - 12, 26, 24), scale, anchor_y=360)
        if tab != active_tab:
            bottom_verified = False
            if runtime.stopped or runtime.click_box(tab_box, post_delay=0.55) is False:
                return None
            active_tab = tab
            active_filter = None
        target = next(iter(allowed)) if len(allowed) == 1 else None
        if label_filter:
            if label_filter == "全部" and target:
                runtime.log(f"【友邻任务】{target} · 无子分类，直接查找全部家具")
            active_filter = label_filter
            runtime.log(f"【友邻任务】家具筛选 · {label_filter}")
            if not _filter_furniture(runtime, capture, scale, label_filter):
                if runtime.stopped:
                    return None
                runtime.sleep(0.35)
                if not _filter_furniture(runtime, capture, scale, label_filter, retry=True):
                    runtime.log("【友邻任务】家具筛选重试后仍未确认", detail=True)
                    return None
        cache_key = (tab, active_filter, target, scale)
        # Only reverse when the icon pass actually reached the bottom of this exact list.
        reverse = (bottom_verified and not fast
                   and tab == active_tab and not label_filter)
        bottom_verified = False
        # Use the longer wheel stride only for furniture icon scans.
        wheel_scan = tab == 447 and (fast or target == FENCE)
        if wheel_scan:
            runtime.log(f"【友邻任务】向下滚轮搜索家具 · {target} · {active_filter or '当前分类'}")
        directions = (120,) if reverse else (120, -120)
        if wheel_scan:
            # Filtered icon misses are followed by a bottom-up detail pass.
            # For icon-only lists also cover any rows above a retained offset.
            directions = (-120, 120) if target == FENCE or active_filter == "全部" else (-120,)
        if budget:
            directions = (-120,)
        item_deadline = deadline
        scroll_limit = SEARCH_SCREENS - 1
        if budget:
            unfiltered = active_filter == "全部"
            scroll_limit = BUDGET_ALL_SCROLLS if unfiltered else BUDGET_FILTER_SCROLLS
            seconds = BUDGET_ALL_SECONDS if unfiltered else BUDGET_ITEM_SECONDS
            item_deadline = min(deadline, clock() + seconds)
        for delta in directions:
            previous_grid = None
            previous_cells = []
            remaining = scroll_limit
            for page in range(scroll_limit + 1):
                if clock() >= item_deadline:
                    break
                frame = capture()
                if frame is None:
                    return None
                grid = frame[65:630:4, 901:1175:4, :3].astype("int16")
                if previous_grid is not None and _same_grid(grid, previous_grid):
                    # A delayed wheel event can leave the first capture unchanged.
                    if wheel_scan:
                        runtime.sleep(0.20)
                        frame = capture()
                        if frame is None:
                            return None
                        grid = frame[65:630:4, 901:1175:4, :3].astype("int16")
                    if (wheel_scan and delta < 0 and _same_grid(grid, previous_grid)
                            and (not budget or (remaining > 0 and page == 1 and _full_grid(frame, scale)))):
                        if budget:
                            remaining -= 1
                        # Retry away from the right-center overlay before declaring the end.
                        if not _scroll(runtime, 930, 495, delta, 0.45, steps=2):
                            return None
                        frame = capture()
                        if frame is None:
                            return None
                        grid = frame[65:630:4, 901:1175:4, :3].astype("int16")
                    if _same_grid(grid, previous_grid):
                        bottom_verified = fast and delta < 0
                        break
                # A hint never bypasses the price order, detail OCR or final checks.
                cached = _cached_cell(positions, cache_key, frame) if target else None
                if cached:
                    x, y = cached
                    if runtime.stopped or runtime.click_box((x-6, y-6, 12, 12), post_delay=0.24) is False:
                        return None
                    detail = capture()
                    if detail is None:
                        return None
                    if (_read(runtime, detail, scale, ITEM_NAME) == target
                            and _match(detail, "give", GIVE_BUTTON, scale=scale)):
                        runtime.log(f"【友邻任务】已核对上次位置 · {target}")
                        return target
                    positions.pop(cache_key, None)
                if wheel_scan or reverse or delta < 0 or ((fast or target == FENCE) and previous_grid is None):
                    if fast:
                        cells = _icon_cells(frame, scale, target)
                    elif allowed == {FENCE}:
                        icon = _match(frame, "icon", (885, 53, 300, 590), 0.82, scale=scale)
                        cells = ([(icon[0] + icon[2] // 2, icon[1] + icon[3] // 2)]
                                 if icon else _icon_cells(frame, scale, FENCE))
                    else:
                        cells = gifts.visible_cells(frame, scale)
                    if budget and target in gifts.catalog()["priority"]:
                        runtime.log(f"【友邻任务】{target} · 第 {page + 1} 屏 · {len(cells)} 个候选", detail=True)
                        try:
                            crop, _ = diagnostic_image(frame, full_frame=True, roi=(878, 48, 312, 602))
                            missed_grids.setdefault(target, []).append(crop.copy())
                        except (OSError, ValueError, KeyError) as exc:
                            runtime.log(f"【友邻任务】物品栏裁剪失败 · {exc}", detail=True)
                    checked = []
                    for x, y in cells:
                        if clock() >= item_deadline:
                            break
                        if runtime.stopped:
                            return None
                        track = budget or (not fast and target != FENCE)
                        if track:
                            half = round(18 * scale)
                            patch = frame[y-half:y+half, x-18:x+18, :3].copy()
                            if _seen_on_previous_page(previous_cells, frame, x, y, scale, reverse=reverse):
                                checked.append((x, y, patch))
                                continue
                        if runtime.click_box((x - 6, y - 6, 12, 12), post_delay=0.24) is False:
                            return None
                        detail = capture()
                        if detail is None:
                            return None
                        label = _read(runtime, detail, scale, ITEM_NAME)
                        if not label and tab == 447:
                            # A detail panel may still be animating on the first read.
                            runtime.sleep(0.18)
                            detail = capture()
                            if detail is None:
                                return None
                            label = _read(runtime, detail, scale, ITEM_NAME)
                        if label in allowed and _match(detail, "give", GIVE_BUTTON, scale=scale):
                            if target:
                                positions[cache_key] = (x, y, frame[y-16:y+16, x-16:x+16, :3].copy())
                            return label
                        if budget:
                            runtime.log(f"【友邻任务】{target} · 候选未通过核验 · {label or '未读到名称'}", detail=True)
                        if track and label and label not in allowed:
                            checked.append((x, y, patch))
                    previous_cells = checked
                if remaining == 0 or clock() >= item_deadline:
                    break
                remaining -= 1
                previous_grid = grid
                if not _scroll(runtime, 990, 205, delta, 0.32 if wheel_scan else 0.55,
                               steps=6 if wheel_scan else 2):
                    return None
    if missed_grids and not runtime.stopped:
        _save_missed_grids(runtime, missed_grids)
    return None


def give_gift(runtime, detector, config, candidates, clock, strategy, *, before_submit, ledger=None) -> tuple[bool, str]:
    """After submission, only advance dialogue or leave. Never return to item selection."""

    deadline = clock() + 90
    stage = "入口"
    verified = submenu = False
    gift = previous = None
    menu_misses = exits = 0
    scale = 1.0

    def match(key, roi, minimum=0.84):
        return _match(frame, key, roi, minimum, scale=scale)

    names = {chat._compact_text(n) for n in config.target_candidates}

    def entry_icon(image, state):
        roi = (790, 55, 475, 430)
        if not submenu and _match(image, "first", roi, scale=scale):
            return True
        if any(word in chat.visit_dialogue.label(c.text) for c in state.choices for word in visit_menu.GIFT_KEYWORDS):
            return False
        return _match(image, "second", roi, scale=scale) is not None

    def tap(box):
        return not runtime.stopped and runtime.click_box(box, post_delay=0.8) is not False

    while not runtime.stopped and clock() < deadline:
        runtime.sleep(0.28)
        if runtime.stopped:
            break
        frame = runtime.capture()
        scale, hs = chat._runtime_scales(runtime)
        if frame.shape[:2] != (720, 1280) or hs < 0.999:
            return False, "需要 1280×720 标准化画面"
        if stage == "入口":
            frame, state, waited = chat._visit_frame(
                runtime, detector, frame, config, clock, affinity=submenu, entry_icon=entry_icon,
            )
            deadline += waited
            if state.waiting_dots:
                continue
            if chat._plain_dialogue(state) and not entry_icon(frame, state):
                chat._advance_bubble(runtime, state)
                continue
            status, _ = chat._check_dialogue_speaker(runtime, frame, config.target_candidates)
            if visit_menu._stale_frame(runtime):
                continue
            if status == "other":
                return False, "友邻不匹配"
            if not state.in_dialogue:
                verified = False
                continue
            verified |= status == "match"
            if not verified:
                continue
            choices = state.choices
            entry = visit_menu._unique_entry(choices, visit_menu.GIFT_KEYWORDS)
            box = entry.box if entry else None
            # A picture must not override an explicit refusal recognized by OCR.
            if not box and not any(
                word in chat.visit_dialogue.label(c.text) for c in choices for word in visit_menu.GIFT_KEYWORDS
            ):
                box = match("second", (790, 55, 475, 430))
            if box:
                stage = "等待赠礼界面"
            elif not submenu:
                box = next((c.box for c in state.choices if chat._is_submenu_text(c.text)), None)
                box = box or match("first", (790, 55, 475, 430))
                submenu = bool(box)
            if not box and choices and any(chat._is_exit_text(c.text) for c in state.choices):
                menu_misses += 1
                if menu_misses >= 4:
                    return False, "当前菜单无送礼选项"
            if box:
                if not tap(box):
                    break
            continue

        panel = match("panel", PANEL, 0.76)
        if stage == "核验":
            if panel:
                continue
            frame, state, waited = chat._visit_frame(runtime, detector, frame, config, clock, affinity=True)
            deadline += waited
            if state.in_dialogue:
                if state.waiting_dots:
                    continue
                if chat._plain_dialogue(state):
                    chat._advance_bubble(runtime, state, delay=0.85)
                    continue
                speaker, _ = chat._check_dialogue_speaker(runtime, frame, config.target_candidates)
                if speaker == "other":
                    return False, "赠送后对话对象改变，已停止"
                if runtime.stopped:
                    break
                if state.pills or state.choices:
                    leave = next((c for c in state.choices if chat._is_exit_text(c.text)), None)
                    if leave and exits < 3:
                        if not tap(leave.box):
                            break
                        exits += 1
                continue
            # The verified submit click followed by a return to the overworld
            # completes the gift. A short-lived success toast can disappear between frames.
            message = _read(runtime, frame, scale, (230, 100, 820, 500))
            if "赠送失败" in message or "送礼失败" in message:
                return False, "明确失败 · 赠送失败"
            if "已达上限" in message and ("送礼" in message or "赠送" in message):
                return False, "今日送礼已达上限"
            if chat._is_main_hud_safe(runtime, frame) and not runtime.stopped and not visit_menu._stale_frame(runtime):
                return True, "赠送成功，已返回大世界"
            continue
        if not panel:
            previous = None
            if "已达上限" in _read(runtime, frame, scale, (160, 120, 960, 500)):
                return False, "今日送礼已达上限"
            if stage == "等待赠礼界面":
                frame, state, waited = chat._visit_frame(runtime, detector, frame, config, clock, affinity=True)
                deadline += waited
                chat._advance_bubble(runtime, state, delay=0.85)
            continue
        if not _recipient_matches(runtime, frame, scale, names):
            return False, "无法核对赠礼对象"
        if ledger and gift is None:
            level = _read(runtime, frame, scale, (99, 54, 37, 32), anchor=0)
            if level.isdecimal() and 1 <= int(level) <= 99:
                ledger.profile(config.target_name, level=level)
        if gift is None:
            gift = _select_inventory_gift(runtime, config, candidates, strategy, clock,
                                          ledger.gift_positions if ledger else None)
            if not gift:
                return False, "未找到可核验的礼物或赠礼界面已变化，未提交"
            runtime.log(f"【友邻任务】{config.target_name} · 已选 {gift}")
            stage = "核对礼物"
            deadline = clock() + 7
            continue
        button = match("give", GIVE_BUTTON)
        if button and (gift != FENCE or match("preview", (590, 45, 300, 166), 0.91)):
            label = _read(runtime, frame, scale, ITEM_NAME)
            if label != gift:
                return False, "详情名称不匹配，取消赠送"
            if gift == FENCE and not match("title", (630, 190, 215, 65), 0.91):
                previous = None
                continue
            if previous == button:
                if not before_submit() or runtime.stopped:
                    return False, "已取消赠送"
                clicked = click_verified(runtime, button, post_delay=0.8)
                if clicked is None:
                    previous = None
                    continue
                if not clicked:
                    return False, "赠送点击状态未知，不重复提交"
                stage = "核验"
                deadline = clock() + 25
                exits = 0
            previous = button
            continue
        previous = None
    if stage == "核验":
        return False, "已点击赠送，结果未确认，勿重复运行"
    return False, stage + "未完成，已停止"

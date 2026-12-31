"""Open the multiplayer Star Code panel and submit exactly one requested visit."""
from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
import re
import unicodedata

import cv2
import numpy as np

from obsyc.agent.daily.runtime import Runtime, RESOURCE
from obsyc.agent.game_view import GameViewport, REFERENCE_VIEWPORT, hud_point, scale_vertical_roi
from obsyc.agent.img_types import Frame
from obsyc.agent.local_ocr import read_line_label as _read_label
from obsyc.agent.mac.controller import MacController
from obsyc.agent.mac.star_clipboard import ClipboardNotice, MacTextClipboard
from obsyc.agent.task_control import active_session, task_time
from obsyc.agent.visit_status import has_visit_skip_prompt, star_visit_rejection, visit_status_text
from obsyc.agent.zh_text import normalize_zh_ocr

type Point = tuple[int, int]

_RETURN_HOME_ROI = (710, 0, 220, 88)


def _viewport(rt: Runtime) -> GameViewport:
    viewport = getattr(rt, "frame_viewport", None)
    return viewport if isinstance(viewport, GameViewport) else REFERENCE_VIEWPORT


def normalize_code(value: object) -> str:
    if not isinstance(value, str):
        return ""
    code = unicodedata.normalize("NFKC", value).strip()
    if not re.fullmatch(r"(?:(?:ASIA|USA|EUR|THM)-)?[A-Z0-9]{8}", code, re.ASCII | re.I):
        return ""
    if code.rpartition("-")[2].isdigit():
        return ""
    return code.upper()


@lru_cache(maxsize=4)
def _template(name: str) -> Frame:
    path = RESOURCE / "image/ui" / (name + ".png")
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_GRAYSCALE)


@lru_cache(maxsize=1)
def _door_template() -> tuple[Frame, Frame]:
    path = RESOURCE / "image/ui/return_home.png"
    image = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_UNCHANGED)
    # Ignore the sky around the door. The backdrop changes by planet and time of day.
    return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY), image[:, :, 3].copy()


def return_home_icon(rt: Runtime, frame: Frame | None) -> Point | None:
    """Return the centre of the right-anchored door and arrow in normalized coordinates."""
    if frame is None or not frame.size:
        return None
    view = _viewport(rt)
    x, y, w, h = view.hud_roi(_RETURN_HOME_ROI)
    area = frame[y:y+h, x:x+w]
    if not area.size:
        return None
    gray = cv2.cvtColor(area, cv2.COLOR_BGR2GRAY)
    # Template captured on 16:10: normalization compresses its height to 90%.
    # On ultrawide screens the right-anchored HUD is compressed horizontally.
    template, mask = _door_template()
    best, point = .82, None
    for sy in dict.fromkeys((view.vertical_scale / .9, 1.0)):
        tile = cv2.resize(template, None, fx=view.horizontal_scale, fy=sy)
        th, tw = tile.shape
        if th > gray.shape[0] or tw > gray.shape[1]:
            continue
        valid = cv2.resize(mask, (tw, th), interpolation=cv2.INTER_NEAREST)
        scores = cv2.matchTemplate(gray, tile, cv2.TM_CCOEFF_NORMED, mask=valid)
        # Masked normalized correlation can be non-finite on constant regions.
        scores[~np.isfinite(scores) | (scores > 1.001)] = 0
        _, score, _, (dx, dy) = cv2.minMaxLoc(scores)
        if score > best:
            # Correlation alone also accepts a dimmed HUD behind a modal.
            candidate = gray[dy:dy+th, dx:dx+tw]
            if cv2.mean(candidate, mask=valid)[0] >= 125:
                best, point = score, (x + dx + tw // 2, y + dy + th // 2)
    return point


def match(gray: Frame, name: str, roi: tuple[int, int, int, int], *, invert: bool = False) -> Point | None:
    x, y, w, h = roi
    crop = gray[y:y+h, x:x+w]
    best, point = .76, None
    for sy in (1., .90):
        for sx in ((1., .76) if sy == 1. else (1.,)):
            pattern = cv2.resize(_template(name), None, fx=sx, fy=sy)
            ph, pw = pattern.shape
            if h < ph or w < pw:
                continue
            scores = cv2.matchTemplate(crop, pattern, cv2.TM_CCOEFF_NORMED)
            _, score, _, (dx, dy) = cv2.minMaxLoc(np.abs(scores) if invert else scores)
            if score > best:
                best, point = score, (x + dx + pw // 2, y + dy + ph // 2)
    return point


def _panel_point(view: GameViewport, x: int, y: int) -> Point:
    return view.panel_x(x), round(360 + (y - 360) * view.vertical_scale)


def _panel_label(gray: Frame, view: GameViewport, roi: tuple[int, int, int, int]) -> str:
    x, y, w, h = scale_vertical_roi(view.panel_roi(roi), view.vertical_scale, anchor_y=360)
    return _read_label(gray[y:y+h, x:x+w]).replace(" ", "").casefold()


def _english_use_tab(gray: Frame, view: GameViewport) -> bool:
    return (_panel_label(gray, view, (511, 151, 80, 21)) == "usestar"
            and _panel_label(gray, view, (515, 168, 74, 24)) == "code")


def panel(frame: Frame, view: GameViewport = REFERENCE_VIEWPORT) -> tuple[Point, Point] | None:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    paste = match(gray, "star_code_paste", (745, 277, 207, 125))
    if not paste:
        return None
    visit = match(gray, "star_code_visit", (535, 427, 210, 115), invert=True)
    if visit and abs(visit[0] - view.panel_x(656)) < 14 and match(gray, "star_code_use", (424, 115, 227, 126)):
        return paste, (640, visit[1])
    # The English panel is centred on both axes, unlike the edge-anchored HUD.
    px, py = _panel_point(view, 860, 339)
    if (abs(paste[0] - px) <= 5 and abs(paste[1] - py) <= 5
            and _panel_label(gray, view, (620, 467, 77, 39)) == "visit"
            and _english_use_tab(gray, view)):
        return paste, _panel_point(view, 640, 487)
    return None


def _cell_ink(frame: Frame, paste: Point, visit: Point) -> list[Frame]:
    # Eight evenly spaced slots relative to the paste icon, with a wider centre gap.
    # Inspect ink, not text: never forward the entered code to framework OCR/logs.
    sx = (paste[0] - visit[0]) / 220
    sy = (visit[1] - paste[1]) / 148
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    cells: list[Frame] = []
    for dx in (-135, -98, -62, -25, 19, 55, 92, 128):
        x, y = visit[0] + round(dx * sx), paste[1]
        w, h = round(14 * sx), round(17 * sy)
        tile = gray[y-h:y+h, x-w:x+w]
        cells.append(cv2.resize(tile, (28, 34), interpolation=cv2.INTER_NEAREST))
    return cells


def _filled(tile: Frame) -> bool:
    # A blinking caret is a single thin upright stroke (3 x 23 at 720p).
    ink = (tile < 145).astype(np.uint8)
    _, _, w, h = cv2.boundingRect(ink)
    return bool(cv2.countNonZero(ink) > 12 and not (w <= 4 and h >= 18))


def filled_cells(frame: Frame, paste: Point, visit: Point) -> int:
    return sum(_filled(tile) for tile in _cell_ink(frame, paste, visit))


def _matches_target(cells: list[Frame], code: str) -> bool:
    """Verify an unchanged row locally; no code, crop or OCR text goes to Obsyc."""
    glyphs = []
    for cell in cells:
        x, y, w, h = cv2.boundingRect((cell < 145).astype(np.uint8))
        if not w or not h:
            return False
        glyph = cv2.resize(cell[y:y+h, x:x+w], (w, 18))
        glyphs.append(cv2.copyMakeBorder(glyph, 0, 0, 1, 1, cv2.BORDER_CONSTANT, value=(205,)))
    line = cv2.copyMakeBorder(np.hstack(glyphs), 5, 5, 0, 0, cv2.BORDER_CONSTANT, value=(205,))
    return normalize_code(_read_label(line)) == code


def _paste_ready(frame: Frame, controls: tuple[Point, Point], previous: list[Frame], *, verify: str = "") -> bool:
    cells = _cell_ink(frame, *controls)
    if not all(_filled(tile) for tile in cells):
        return False
    # The button may already be enabled for an old code. Compare against the
    # disabled reference rather than requiring a change since the last click.
    paste, (x, y) = controls
    sx, sy = (paste[0] - x) / 220, (y - paste[1]) / 148
    left, right = x - round(32 * sx), x + round(64 * sx)
    dy = round(15 * sy)
    label = cv2.resize(frame[y-dy:y+dy, left:right], (96, 30))
    gray = cv2.cvtColor(label, cv2.COLOR_BGR2GRAY)
    disabled = _template("star_code_visit")
    # The disabled English button shares the Chinese background but not the glyphs.
    if abs(float(np.median(gray)) - float(np.median(disabled))) <= 6 or np.mean(cv2.absdiff(gray, disabled)) <= 18:
        return False
    # Re-pasting the same code has no visual delta. Verify rather than trusting a missed click.
    return not all(_filled(tile) for tile in previous) or any(
        np.count_nonzero((old < 145) != (new < 145)) >= 32
        for old, new in zip(previous, cells, strict=True)
    ) or (bool(verify) and _matches_target(cells, verify))


def _no_deadline() -> bool:
    return False


def _multiplayer_entry(rt: Runtime, frame: Frame, gray: Frame) -> Point | None:
    icon = match(gray, "multiplayer_entry", (0, 0, 300, 155))
    if icon:
        return icon
    # A host's planet replaces the icon, but the button stays beside the phone.
    if return_home_icon(rt, frame) is not None:
        return hud_point(rt, 130, 40)
    # Esc alone is also present on menus. Require the phone's latency readout.
    hits = rt.ocr(roi=(0, 0, 300, 155), anchor="hud", frame=frame)
    labels = {"".join(hit.text.lower().split()) for hit in hits if hit.score >= .80}
    if "esc" in labels and any(re.fullmatch(r"\d+ms", label) for label in labels):
        return hud_point(rt, 130, 40)
    return None


def open_panel(rt: Runtime, *, expired: Callable[[], bool] = _no_deadline) -> Frame | None:
    # Glenn's Goods multiplayer path, but never select My Star Code or change access.
    stage = 0
    escapes = 0
    for _ in range(13):
        if expired() or rt.stopped:
            return None
        frame = rt.capture()
        if panel(frame, _viewport(rt)):
            return frame
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        tab = match(gray, "star_code_use", (424, 115, 227, 126), invert=True)
        if not tab and stage < 3 and _english_use_tab(gray, _viewport(rt)):
            tab = _panel_point(_viewport(rt), 552, 170)
        if tab and stage < 3:
            if expired() or not rt.click(*tab):
                return None
            stage = 3
            continue
        if stage < 2:
            entry = rt.find_text(("星空码", "星旅码", "Star Code", "StarCode"), roi=(0, 400, 490, 320), frame=frame, exact=True)
            if entry and entry.score >= .80:
                if expired() or not rt.click_box(entry.box):
                    return None
                stage = 2
                continue
            if stage == 0:
                icon = _multiplayer_entry(rt, frame, gray)
                if icon:
                    if expired() or rt.stopped or not rt.click(*icon, hold_alt=True):
                        return None
                    stage = 1
                    continue
                # Recheck every layer after Esc. Never back out once navigation starts.
                if escapes < 3:
                    if expired() or rt.stopped or not rt.press_key("menu", post_delay=.65):
                        return None
                    escapes += 1
                    continue
        rt.sleep(.25)
    return None


def visit_by_star_code(runtime: Runtime, star_code: str, *, expired: Callable[[], bool] = _no_deadline) -> bool:
    """Submit a single visit from the world, multiplayer menu or code panel.

    True means the arrival animation was detected and skipped or the return
    HUD was observed twice. It does not guarantee the world has finished loading.
    TaskStopped propagates after clipboard and foreground state cleanup.
    """
    background = runtime.allow_background
    session = active_session()
    runtime.allow_background = False
    try:
        success = _submit_visit(runtime, star_code, expired=expired)
        if not success and isinstance(runtime.controller, MacController) and not runtime.stopped and not expired():
            _close_failed_panel(runtime, expired)
        return success
    finally:
        runtime.allow_background = background
        if session is not None:
            # A failed caller must not attach the private panel to diagnostics.
            session.evidence.release_frame()
            session.set_allow_background(background)


def _close_failed_panel(rt: Runtime, expired: Callable[[], bool]) -> None:
    """Only dismiss UI we can still identify. Esc can first blur a focused field."""
    for _ in range(3):
        if rt.stopped or expired():
            return
        frame = rt.capture()
        if panel(frame, _viewport(rt)) is None:
            entry = rt.find_text(("星空码", "星旅码", "Star Code", "StarCode"), roi=(0, 400, 490, 320), frame=frame, exact=True)
            if entry and entry.score >= .80 and not rt.stopped and not expired():
                rt.press_key("Esc", post_delay=.45)
            return
        if rt.stopped or expired() or not rt.press_key("Esc", post_delay=.45):
            return


type Controls = tuple[Point, Point]


def _same_panel(found: Controls | None, initial: Controls) -> bool:
    # Both anchors must remain within four pixels of the original normalized frame.
    return found is not None and all(
        abs(a - b) <= 4 for point, reference in zip(found, initial, strict=True)
        for a, b in zip(point, reference, strict=True)
    )


def _focus_row(rt: Runtime, controls: Controls, expired: Callable[[], bool]) -> bool:
    paste, visit = controls
    first_x = visit[0] - round(135 * (paste[0] - visit[0]) / 220)
    return not rt.stopped and not expired() and rt.click(first_x, paste[1], post_delay=.22)


def _clear_row(rt: Runtime, buttons: Controls, count: int, expired: Callable[[], bool]) -> list[Frame] | None:
    if not _focus_row(rt, buttons, expired):
        if not rt.stopped and not expired():
            rt.log("星空码：未能选中输入框，已取消拜访。", kind="failure")
        return None
    # Allow two missed pulses, but stop promptly if the row stays unchanged.
    retries = 2
    while not expired() and not rt.stopped:
        if not rt.press_key(8, post_delay=.12):
            rt.log("星空码：退格失败，已取消拜访。", kind="failure")
            return None
        current = rt.capture()
        found = panel(current, _viewport(rt))
        if found is None or not _same_panel(found, buttons):
            rt.log("星空码：清除旧输入时面板发生变化，已取消拜访。", kind="failure")
            return None
        cells = _cell_ink(current, *found)
        remaining = sum(_filled(tile) for tile in cells)
        if remaining == 0:
            return cells
        if remaining > count or (remaining == count and not retries):
            rt.log("星空码：未能清空旧输入，已取消拜访。", kind="failure")
            return None
        if remaining == count:
            retries -= 1
        count = remaining
    return None


def _type_empty_row(rt: Runtime, code: str, controls: Controls, expired: Callable[[], bool]) -> bool:
    """Focus the first slot and confirm each prefix before sending another key."""
    rt.log("星空码：逐位输入。", kind="progress")
    if not _focus_row(rt, controls, expired):
        return False
    for index, char in enumerate(code):
        for _ in range(4):
            if rt.stopped or expired():
                return False
            frame = rt.capture()
            found = panel(frame, _viewport(rt))
            if found is None or not _same_panel(found, controls):
                rt.log("星空码：输入面板消失或位置变化，停止按键。", kind="failure")
                return False
            occupied = [_filled(tile) for tile in _cell_ink(frame, *found)]
            if occupied == [True] * index + [False] * (8 - index):
                break
            if any(occupied[index:]):
                rt.log("星空码：出现预期外的已填格，停止按键。", kind="failure")
                return False
            rt.sleep(.1)
        else:
            rt.log(f"星空码：键盘已发送 {index} 位，画面识别到 {sum(occupied)} 格。", kind="progress")
            return False
        if rt.stopped or expired():
            return False
        if isinstance(rt.controller, MacController):
            if not rt.press_key(ord(char), post_delay=.12):
                return False
        elif rt.input_character(char):
            rt.sleep(.12)
        else:
            return False
    return True


def _keyboard(rt: Runtime, code: str, buttons: Controls, previous: list[Frame],
              expired: Callable[[], bool], prefix: str) -> Controls | None:
    sent = _type_empty_row(rt, code, buttons, expired)
    if rt.stopped or expired():
        return None
    rt.sleep(.32)
    for _ in range(3):
        if rt.stopped or expired():
            return None
        frame = rt.capture()
        found = panel(frame, _viewport(rt))
        if found is None or not _same_panel(found, buttons):
            rt.log("星空码：未确认原面板，取消拜访。", kind="failure")
            return None
        count = filled_cells(frame, *found)
        if sent and count == 8 and _paste_ready(frame, found, previous):
            if _matches_target(_cell_ink(frame, *found), code) and (not prefix or _panel_region(frame, *found) == prefix):
                rt.log("星空码：键盘输入已核对，准备拜访。", kind="progress")
                return found
        rt.sleep(.15)
    rt.log(f"星空码：键盘输入未通过核对，已填 {count}/8 格。", kind="failure")
    return None


def _panel_region(frame: Frame, paste: Point, target: Point) -> str:
    # The fixed server label is left of the eight editable cells. Never send
    # the code row to framework OCR, including when the server cannot be read.
    x, y = target[0], paste[1]
    scale = (paste[0] - x) / 220
    label = frame[y-18:y+18, x-round(255 * scale):x-round(164 * scale)]
    return _read_label(cv2.cvtColor(label, cv2.COLOR_BGR2GRAY)).replace(" ", "").upper()


def _submit_visit(rt: Runtime, value: str, *, expired: Callable[[], bool]) -> bool:
    code = normalize_code(value)
    if not code:
        rt.log("请填写有效的星空码，国际服请保留区服前缀。", kind="failure")
        return False
    frame = open_panel(rt, expired=expired)
    if expired() or rt.stopped:
        return False
    buttons = panel(frame, _viewport(rt)) if frame is not None else None
    if buttons is None or frame is None:
        rt.log("未找到「使用星空码」，请打开该面板后重试。", kind="failure")
        return False
    paste, target = buttons
    region, separator, body = code.rpartition("-")
    prefix = region + separator
    if prefix and _panel_region(frame, *buttons) != prefix:
        rt.log("无法确认星空码与游戏区服一致，已取消拜访。", kind="failure")
        return False
    previous = _cell_ink(frame, paste, target)
    native_mac = isinstance(rt.controller, MacController)
    count = sum(_filled(tile) for tile in previous)
    if count and not native_mac:
        empty = _clear_row(rt, buttons, count, expired)
        if empty is None:
            return False
        previous = empty
        count = 0
    if count == 0:
        typed = _keyboard(rt, body, buttons, previous, expired, prefix)
        if rt.stopped or expired():
            return False
        if typed is not None:
            if not rt.click(*typed[1], post_delay=0.0):
                return False
            return _wait_for_arrival(rt, expired=expired)
        if not native_mac:
            return False
        # Wine may ignore keyboard input. Only retry if the row stayed empty.
        retry = rt.capture()
        found = panel(retry, _viewport(rt))
        if found is None or not _same_panel(found, buttons) or filled_cells(retry, *found):
            rt.log("星空码：未确认空输入框，取消粘贴和拜访。", kind="failure")
            return False
    return _mac_paste(rt, code, buttons, previous, expired)


def _mac_paste(rt: Runtime, code: str, buttons: Controls, previous: list[Frame], expired: Callable[[], bool]) -> bool:
    region, separator, body = code.rpartition("-")
    count = sum(_filled(tile) for tile in previous)
    rt.log("星空码：尝试游戏内粘贴。", kind="progress")
    try:
        clipboard = MacTextClipboard()
        with clipboard.borrow(code):
            rt.sleep(.55)
            if expired() or rt.stopped:
                return False
            check = rt.capture()
            found = panel(check, _viewport(rt))
            if found is None or not _same_panel(found, buttons) or filled_cells(check, *found) != count:
                rt.log("星空码：粘贴前面板或输入内容发生变化。", kind="failure")
                return False
            if expired() or rt.stopped or not rt.click(*found[0], post_delay=.32):
                return False
            for attempt in range(7):
                if expired() or rt.stopped:
                    return False
                current = rt.capture()
                controls = panel(current, _viewport(rt))
                if controls and _paste_ready(current, controls, previous, verify=body if attempt >= 3 else ""):
                    break
                rt.sleep(.16)
            else:
                if controls is None:
                    rt.log("星空码：粘贴后未识别到面板。", kind="failure")
                else:
                    rt.log(f"星空码：粘贴后已填 {filled_cells(current, *controls)}/8 格，未确认可拜访。", kind="failure")
                return False
            with clipboard.opened():
                # Ownership controls restoration, not whether the game pasted the
                # requested text. A format change can bump the sequence by itself.
                same_text = clipboard.snapshot(expected=code) == code
            if not same_text:
                rt.log("粘贴期间剪贴板文本已改变，已取消拜访。", kind="failure")
                return False
    except ClipboardNotice as notice:
        rt.log(f"星空码拜访：{notice}", kind="failure")
        return False
    except OSError:
        rt.log("星空码拜访：无法安全读写或恢复剪贴板，请检查剪贴板后重试。", kind="failure")
        return False
    if expired() or rt.stopped:
        return False
    final = rt.capture()
    latest = panel(final, _viewport(rt))
    if (controls is None or latest is None or not _same_panel(latest, controls)
            or (region and _panel_region(final, *latest) != region + separator)
            or not _paste_ready(final, latest, previous, verify=body) or rt.stopped):
        rt.log("拜访面板已变化，未发起拜访。", kind="failure")
        return False
    if expired() or rt.stopped or not rt.click(*latest[1], post_delay=0.0):
        return False
    return _wait_for_arrival(rt, expired=expired)


def _wait_for_arrival(rt: Runtime, *, timeout: float = 90.0, expired: Callable[[], bool] = _no_deadline) -> bool:
    """Observe the one submitted request. Never resend or confirm unknown dialogs."""
    deadline = task_time.monotonic() + timeout
    pending = False
    home_frames = 0
    while not expired() and not rt.stopped:
        frame = rt.capture()
        # Mask the full code row (including scaled layouts) before invoking Obsyc OCR.
        # Toasts and the skip prompt are above this band.
        safe = frame.copy()
        safe[280:406, 365:930] = 0
        labels = [("".join(normalize_zh_ocr(hit.text).split()), hit) for hit in rt.ocr(frame=safe) if hit.score >= .65]
        if expired() or rt.stopped:
            return False
        text = visit_status_text(labels)
        reason = star_visit_rejection(text)
        if reason:
            rt.log(f"星空码拜访失败：{reason}，不重复请求。", kind="failure")
            return False
        if not pending and re.search(r"(?:访问|拜访)请求已(?:发出|发送)|已发送(?:访问|拜访)请求", text):
            pending = True
            rt.log("星空码拜访：请求已发出，等待对方回应。", kind="waiting_response")
        remaining = deadline - task_time.monotonic()
        if remaining <= 0:
            rt.log("星空码拜访：等待结果超时，未确认到达。请检查游戏提示，不重复请求。", kind="failure")
            return False
        if panel(frame, _viewport(rt)) is None:
            if has_visit_skip_prompt(labels):
                if not rt.press_key("Esc", post_delay=.65) or rt.stopped:
                    return False
                rt.log("星空码拜访：已识别到达动画并跳过。", kind="success")
                return True
            # The previous planet may still show its return-home icon while a request is pending.
            home_frames = home_frames + 1 if return_home_icon(rt, frame) is not None else 0
            if home_frames >= 2:
                rt.log("星空码拜访：已连续识别到回家图标。", kind="success")
                return True
        else:
            home_frames = 0
        rt.sleep(min(.30, remaining))
    return False

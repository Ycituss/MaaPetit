"""Read-only Star Orders inspection at the safe boundary of a foreground patrol."""
from __future__ import annotations

import json
import os
import re
import time
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache, wraps
from pathlib import Path
from typing import Any, Callable, ParamSpec, TypeGuard, TypeVar
from uuid import uuid4

import cv2
import numpy as np

from obsyc.paths import app_root
from .account_state import account_state_lock
from .file_io import RecordError, read_json
from .fishing_stats import detect_account_key
from .daily.catalog import PHONE_APPS
from .daily.clock import server_day_key
from .game_view import desquash_frame, hud_x, panel_x
from .img_types import Frame
from .zh_text import normalize_zh_ocr, normalize_zh_recipe_name
from .ort_ctypes import create_ort_session
from .task_control import TaskStopped
from .runtime_paths import data_directory

PRICES = {150, 200, 300, 400, 450, 600, 750, 800, 1000}
# Seconds after the hour. Reserve 15 s to scan and restore before the
# 53 s agent deadline; the desktop grant expires at 60 s.
CHECK_FROM_S = 4
CHECK_UNTIL_S = 38
RESULT_UNTIL_S = 53


def _data_root() -> Path:
    return data_directory(app_root())


def _mailbox() -> Path:
    return _data_root() / "cache/star-orders"


def _quota_path() -> Path:
    return _data_root() / "config/star-order-quota.json"


def _known_account(account: str | None) -> TypeGuard[str]:
    return bool(account and re.fullmatch(r"CN:[0-9]{6,32}", account))


def _quota_empty(account: str | None, day: str) -> bool:
    if not _known_account(account):
        return False
    return _quota_for(day).get(account) is True


def _quota_for(day: str) -> dict[str, Any]:
    state = read_json(_quota_path(), default={})
    if isinstance(state, dict) and state.get("day") == day:
        return state
    return {"day": day}


def _remember_empty(account: str | None, day: str) -> None:
    _update_quota(account, day, empty=True)


def _update_quota(account: str | None, day: str, *, empty: bool) -> None:
    """Keep only this game day's confirmed zeros, never share an unknown UID."""
    if not _known_account(account):
        return
    path = _quota_path()
    if not empty and not path.exists():
        return
    try:
        with account_state_lock(_data_root()):
            state = _quota_for(day)
            if empty:
                state[account] = True
            # Track a change of player for installations without an account index.
            if not empty and state.get("lastAccount") == account:
                return
            state["lastAccount"] = account
            publish(path, json.dumps(state))
    except RecordError:
        pass  # A read-only volume still allows the in-patrol guard.


@dataclass
class Patrol:
    owner: str
    done: int = -1
    retry: float = 0
    exhausted: tuple[str, str | None] | None = None


ACTIVE: ContextVar[Patrol | None] = ContextVar("star_patrol", default=None)
P = ParamSpec("P")
R = TypeVar("R")


def publish(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _unregister(owner: str) -> None:
    path = _mailbox() / "patrol"
    try:
        if path.read_text(encoding="utf-8") == owner:
            path.unlink()
    except (OSError, ValueError):
        pass


def skip_patrol_test() -> None:
    session = ACTIVE.get()
    if session is not None:
        _unregister(session.owner)
        ACTIVE.set(None)


def patrol(fn: Callable[P, R]) -> Callable[P, R]:
    """Only the specific running task may claim a check, never resident assistance."""
    @wraps(fn)
    def run(*args: P.args, **kwargs: P.kwargs) -> R:
        if os.name != "nt":
            return fn(*args, **kwargs)
        owner = uuid4().hex
        path = _mailbox() / "patrol"
        try:
            # Windows removes the lease even if the agent is terminated forcibly.
            path.parent.mkdir(parents=True, exist_ok=True)
            lease = os.open(path.with_name(owner + ".live"),
                            os.O_CREAT | os.O_EXCL | os.O_RDWR | getattr(os, "O_TEMPORARY"))
        except OSError:
            return fn(*args, **kwargs)
        try:
            try:
                publish(path, owner)
            except OSError:
                return fn(*args, **kwargs)
            previous = ACTIVE.set(Patrol(owner))
            try:
                return fn(*args, **kwargs)
            finally:
                ACTIVE.reset(previous)
                _unregister(owner)
        finally:
            os.close(lease)
    return run


def requested(owner: str, hour: int) -> bool:
    try:
        path = _mailbox()
        return ((path / "patrol").read_text(encoding="ascii") == owner
                and (path / owner).read_text(encoding="ascii") == str(hour)
                and 0 <= time.time() - hour * 3600 < RESULT_UNTIL_S)
    except (OSError, ValueError):
        return False


def precedes_footprints() -> bool:
    """Reserve the patrol's idle slot, without consuming pending()'s retry timer."""
    session = ACTIVE.get()
    if session is None:
        return False
    now = time.time()
    hour = int(now // 3600)
    elapsed = now % 3600
    if session.done == hour or elapsed >= CHECK_UNTIL_S:
        return False
    # The desktop and the agent wake independently. Allow one second for
    # dispatch, then yield only to a request for this exact patrol and hour.
    return elapsed < 1 or requested(session.owner, hour)


def pending() -> bool:
    """Check only a short-lived request, never capture or run OCR in the polling path."""
    session = ACTIVE.get()
    if not session:
        return False
    now = time.time()
    hour = int(now // 3600)
    if session.done == hour or now < session.retry or not CHECK_FROM_S <= now % 3600 < CHECK_UNTIL_S:
        return False
    session.retry = now + 1
    if not requested(session.owner, hour):
        return False
    # A running fishing patrol belongs to one player. Do not even interrupt
    # walking on later hours when this patrol already saw the double zero.
    if session.exhausted and session.exhausted[0] == server_day_key():
        _skip_empty(session, hour, session.exhausted)
        return False
    return True


def _skip_empty(session: Patrol, hour: int, day: tuple[str, str | None]) -> None:
    session.exhausted = day
    session.done = hour
    publish_result({"status": "none", "remaining": 0, "patrol": session.owner, "hour": hour})


@lru_cache(maxsize=1)
def reader():
    root = app_root() / "resource/model/ocr"
    model = create_ort_session((root / "rec.onnx").read_bytes(), intra_op_threads=2, model_id="star_order_rec")
    if model is None:
        raise RuntimeError("本地文字识别模型不可用")
    alphabet = ["", *(root / "keys.txt").read_text(encoding="utf-8-sig").splitlines(), " "]
    return model, alphabet


def recognize(image: Frame) -> str:
    if image.size == 0:
        return ""
    net, alphabet = reader()
    w = max(1, round(48 * image.shape[1] / image.shape[0]))
    blob = np.zeros((1, 3, 48, max(320, w)), np.float32)
    blob[0, :, :, :w] = cv2.resize(image, (w, 48)).transpose(2, 0, 1) / 127.5 - 1
    output = net.run(blob)[0]
    sequence = output.argmax(1)
    return str("".join(alphabet[k] for i,k in enumerate(sequence)
                   if 0 < k < len(alphabet) and (i == 0 or sequence[i - 1] != k)
                   and output[i,k] > 0.60).strip())


def _label(crop: Frame) -> str:
    return normalize_zh_ocr("".join(recognize(crop).split()))


def order_page(frame: Frame | None) -> bool:
    return frame is not None and frame.shape[:2] == (720, 1280) and "星订单" in _label(frame[22:59, 86:176])


def remaining(frame: Frame) -> int | None:
    text = _label(frame[23:57, 181:333])
    found = re.search(r"订单\s*[:：]?\s*([0-3])\s*$", text)
    return int(found[1]) if found else None


@dataclass(frozen=True)
class Card:
    price: int
    name: str
    dish: str
    y: int
    column: int


def prices(frame: Frame) -> list[Card]:
    """Anchor to the large gold coin, never the smaller delivery-fee row."""
    if frame.shape[:2] != (720, 1280):
        return []
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([14, 66, 145], np.uint8), np.array([30, 255, 255], np.uint8))
    boxes = cv2.connectedComponentsWithStats(mask)[2][1:]
    cards = []
    for x,y,w,h,area in boxes.tolist():
        col = round((x - 202) / 252)
        if not (0 <= col < 4 and abs(x-202-col*252) <= 16 and 204 <= y <= 503
                and 15 <= w <= 23 and 16 <= h <= 22 and area >= 130):
            continue
        left = 117 + col * 252
        digits = recognize(frame[y-6:y+25, x+w+2:x+w+75])
        if not digits.isascii() or not digits.isdecimal() or int(digits) not in PRICES:
            continue
        name = _label(frame[y-112:y-80, left+21:left+219]).rstrip("。.")
        if "订单" not in name and "求助" not in name:
            # Highlight compression can erase a stroke after resizing. Retry with
            # more padding on the same frame; still require the complete label.
            name = _label(frame[y-114:y-78, left+21:left+219]).rstrip("。.")
        dish = normalize_zh_recipe_name(recognize(frame[y-76:y-45, left+72:left+213]).lstrip("0123456789 "))
        if "订单" not in name or "求助" in name or "求助" in dish:
            continue
        # A covered dish has a gold cloche with a question mark in the centre.
        # An unknown customer alone does not imply an unknown dish.
        lid = hsv[y-61:y-24, left+94:left+135]
        gold = cv2.inRange(lid, np.array([13, 46, 165], np.uint8), np.array([33, 180, 255], np.uint8))
        if not dish and cv2.countNonZero(gold) > 500:
            dish = "接单后揭晓"
        name = name.removesuffix("的星订单").removesuffix("的订单")
        cards.append(Card(int(digits), name, dish, y, col))
    return cards


def _phone(runtime, frame: Frame):
    opened, star = _phone_labels(runtime, frame)
    if not opened or star is None:
        corrected = _order_contrast(frame)
        if corrected is not frame:
            retry, hit = _phone_labels(runtime, corrected)
            if retry and (hit is not None or not opened):
                return retry, hit
    return opened, star


def _phone_labels(runtime, frame: Frame):
    # Several phone apps are also shortcuts along the top of the fishing HUD.
    # Only the phone's left-side app grid can authorize a click or a return.
    hits = [h for h in runtime.ocr(frame=frame)
            if 0 < h.center[0] < 620 and 125 < h.center[1] < 615 and h.score >= 0.60]
    names = [(normalize_zh_ocr("".join(h.text.split())), h) for h in hits]
    labels = {name for name, _ in names}
    apps = sum(bool(labels.intersection(entries)) for entries in PHONE_APPS.values())
    star = next((h for name, h in names if name in PHONE_APPS["star_express"] and h.score >= 0.75), None)
    return apps >= 3, star


def _restore(rt, idle: Callable[[Frame], bool]) -> bool:
    """Allow one retry per identified menu. Unknown frames break the streak."""
    attempts = {"orders": 0, "phone": 0}
    previous = ""
    stable = 0
    for _ in range(17):
        if rt.stopped:
            return False
        frame = rt.capture()
        if frame is None:
            screen = ""
        elif idle(frame):
            screen = "hud"
        elif order_page(_panel(rt, frame)):
            screen = "orders"
        else:
            screen = "phone" if _phone(rt, frame)[0] else ""
        stable = stable + 1 if previous == screen else 1
        previous = screen
        if screen == "hud" and stable >= 2:
            return True
        if screen in attempts and (attempts[screen] == 0 or (attempts[screen] == 1 and stable >= 4)):
            if rt.stopped:
                return False
            attempts[screen] += 1
            stable = 0
            rt.press_key("menu", post_delay=0.75)
        else:
            rt.sleep(0.14 if screen == "hud" else 0.20)
    return False


def order_view(frame, scale=1.0):
    """Undo the game's bottom-anchored vertical squeeze for the order panel only."""
    if frame is None or not isinstance(scale, (int, float)) or not 0.75 <= scale < 0.999:
        return frame
    top = round(720 * (1 - scale))
    return cv2.resize(frame[top:], (1280, 720), interpolation=cv2.INTER_LINEAR)


def _horizontal(rt) -> float:
    scale = getattr(rt, "capture_horizontal_scale", 1.0)
    return scale if isinstance(scale, (float, int)) and 0.4 <= scale < 0.999 else 1.0


def _order_contrast(frame: Frame) -> Frame:
    """Correct only compressed controller output. Leave normal HDR tone mapping intact."""
    # The dark accept buttons and light card faces provide stable references even
    # when HDR output is washed out. A shared LUT keeps the gold coin hue intact.
    # Ignore ultrawide side bars when estimating levels, apply the same LUT
    # to both HUD edges and the centre so stitched pixels stay consistent.
    left = max(0, (frame.shape[1] - 1280) // 2)
    dark, light = np.percentile(frame[::8, left:left+1280:8], (0.5, 99.5))
    span = float(light - dark)
    if not 60 <= span < 178:
        return frame
    ramp = (np.arange(256, dtype=np.float32) - float(dark)) * (202.0 / span) + 40
    return cv2.LUT(frame, np.clip(np.rint(ramp), 0, 255).astype(np.uint8))


def _panel_and_track(rt, frame):
    if frame is None or frame.shape[:2] != (720, 1280):
        return frame, None
    scale = _horizontal(rt)
    natural = _order_contrast(desquash_frame(frame, scale))
    left = (natural.shape[1] - 1280) // 2
    panel = order_view(natural[:, left:left+1280], getattr(rt, "capture_vertical_scale", 1.0))
    track_x = panel_x(1242, scale)
    if left:
        # Cards are centred. Some full-screen menus pin the title or scrollbar
        # independently to the HUD edges. Keep the candidate views independent.
        panel = panel.copy()
        if not order_page(panel) and order_page(natural[:, :1280]):
            panel[:80, :340] = natural[:80, :340]
        edge = natural[:, -1280:]
        if _thumb(panel) is None and _thumb(edge) is not None:
            panel[90:622, 1226:1246] = edge[90:622, 1226:1246]
            track_x = hud_x(1242, scale)
    return panel, track_x


def _panel(rt, frame):
    return _panel_and_track(rt, frame)[0]


def _thumb(frame: Frame) -> tuple[int, int, bool] | None:
    """Locate the bright scroll thumb against the track, not the order values."""
    if frame.shape[:2] != (720, 1280):
        return None
    track = frame[90:622, 1239:1245].mean(axis=(1, 2))
    base = frame[90:622, 1227:1233].mean(axis=(1, 2))
    contrast = track - base
    # HDR roll-off reduces the track/thumb difference near white.
    threshold = float(np.clip(np.percentile(contrast, 90) * 0.30, 3, 8))
    ids = np.flatnonzero(contrast > threshold)
    if len(ids) < 28:
        return None
    longest = max(np.split(ids, np.flatnonzero(np.diff(ids) > 4)+1), key=len)
    if len(longest) < 28:
        return None
    top, bottom = int(longest[0]), int(longest[-1])
    at_end = bottom >= 480 and np.count_nonzero(contrast[bottom+1:] < -4) < 8
    return 90+top, bottom-top+1, bool(at_end)


def _same_card(a: Card, b: Card) -> bool:
    return a.column == b.column and a.price == b.price and abs(a.y-b.y) <= 12


def _can_accept(frame: Frame, card: Card) -> bool:
    if card.y + 155 > 658:
        return False
    x = 117 + card.column * 252
    button = frame[card.y+108:card.y+156, x+66:x+167]
    label = _label(button)
    if label == "接单":
        return True
    # Dark button with light lettering: retry a clipped glyph on the same
    # frame. Never accept by shape alone or trim an explicit status like 已接单.
    if label not in ("", "接", "单"):
        return False
    dark = float(np.mean(button.max(axis=2) < 125))
    return 0.60 <= dark <= 0.96 and _label(button[4:-4, 13:88]) == "接单"


def _details(frame: Frame, card: Card) -> dict[str, Any]:
    """Read optional fields only for verified orders, without another capture."""
    x, y = 117 + 252 * card.column, card.y
    stock = ""
    if card.dish and card.dish != "接单后揭晓":
        stock = recognize(frame[y-49:y-24, x+136:x+174])
    fee = recognize(frame[y+32:y+57, x+140:x+180])
    duration = _label(frame[y+78:y+111, x+99:x+170])
    minutes = re.fullmatch(r"([1-9][0-9]?)分钟", duration)
    return {
        "price": card.price,
        "name": card.name,
        "dish": card.dish,
        "stock": int(stock) if re.fullmatch(r"[0-9]{1,4}", stock) else None,
        "fee": int(fee) if re.fullmatch(r"[0-9]{1,3}", fee) else None,
        "minutes": int(minutes[1]) if minutes else None,
    }


def _moved(before: Frame, after: Frame) -> bool:
    a, b = _thumb(before), _thumb(after)
    if a and b:
        return b[0] > a[0]+4
    # Some clients fade the scrollbar. Ignore animated clocks and the side gutters.
    diff = cv2.absdiff(before[125:637,125:1100], after[125:637,125:1100])
    return bool(np.mean(diff.max(axis=2) > 35) > 0.06)


def _settle(rt, first: Frame, left: int) -> tuple[Frame, list[Card], list[Card]] | None:
    """Require two matching readings, retrying through the opening animation."""
    previous = prices(first)
    for attempt in range(3):
        rt.sleep(0.18)
        current: Frame = _panel(rt, rt.capture())
        if not order_page(current) or remaining(current) != left:
            return None
        cards = prices(current)
        confirmed = [c for c in cards if any(_same_card(c, old) for old in previous)]
        if (confirmed and len(confirmed) == len(cards) == len(previous)) or attempt == 2:
            return current, cards, confirmed
        previous = cards
    return None


def _turn_page(rt, current: Frame, report: dict[str, Any], *, reverse: bool = False,
               short: bool = False) -> Frame | None:
    """Verify actual travel. Never start a drag on an order or a claim button."""
    thumb = _thumb(current)
    moves = []
    # On this 1280x720 viewport the scrollbar is centred at x=1242.
    if thumb:
        y = thumb[0] + thumb[1] // 2
        delta = max(28, round(thumb[1] * (0.27 if short else 0.52)))
        end = max(101, min(603, y + (-delta if reverse else delta)))
        if abs(end-y) > 8:
            moves.append((1242, y, end))
    # Some Unity scroll thumbs are decorative. Use the vertical gutter between
    # columns 2 and 3, well outside the buttons, and release after inertia decays.
    dy = 145 if short else 275
    moves.append((614, 250, 250+dy) if reverse else (614, 557, 557-dy))
    for x, start, end in moves:
        if rt.stopped or not requested(report["patrol"], report["hour"]):
            return None
        check, track_x = _panel_and_track(rt, rt.capture())
        if not order_page(check) or remaining(check) != report["remaining"]:
            return None
        if _moved(check, current) if reverse else _moved(current, check):
            return check
        if x == 1242 and (track_x is None or not _thumb(check)):
            continue
        scale = getattr(rt, "capture_vertical_scale", 1.0)
        if isinstance(scale, (float, int)) and 0.75 <= scale < 0.999:
            start, end = (round(720 - (720 - y) * scale) for y in (start, end))
        # Runtime.swipe takes normalized full-frame coordinates, not panel coordinates.
        actual_x = track_x if x == 1242 else panel_x(x, _horizontal(rt))
        rt.swipe(actual_x, start, actual_x, end, duration_ms=420, end_hold_ms=220, post_delay=0.38)
        after = _panel(rt, rt.capture())
        if not order_page(after) or remaining(after) != report["remaining"]:
            return None
        moved = _moved(after, current) if reverse else _moved(current, after)
        method = "滚动条" if x == 1242 else "卡片间隙"
        rt.log(f"星订单拖动{method}，{'已确认页面移动' if moved else '未检测到移动'}。", detail=True)
        if moved:
            return after
    return None


def _scan(rt, frame: Frame, report: dict[str, Any]) -> None:
    left = remaining(frame)
    report["remaining"] = left
    if left == 0:
        rt.sleep(0.22)
        second = _panel(rt, rt.capture())
        if order_page(second) and remaining(second) == 0:
            report["status"] = "none"
        else:
            report["remaining"] = None
        return
    if left is None:
        return

    # Reopening the list preserves the previous scroll position, even at the end.
    report["status"] = "partial"
    for _ in range(9):
        thumb = _thumb(frame)
        if thumb and thumb[0] <= 106:
            break
        upper = _turn_page(rt, frame, report, reverse=True)
        if upper is None:
            if not thumb:
                break  # No movement with a faded thumb: scan conservatively.
            rt.log("星订单未能回到顶部，无法确认首屏。", detail=True)
            return
        frame = upper
    initial = _thumb(frame)
    if initial and initial[0] > 106:
        return

    # Same-column, same-price orders can belong to different rows. Estimate the
    # physical row from thumb travel on the 1280x720 order screen.
    accepted: dict[tuple[int, int], Card] = {}
    details: dict[tuple[int, int], dict[str, Any]] = {}
    observed: set[tuple[int, int]] = set()
    positions: list[float] = []
    thumb0 = None
    offset = 0.0
    prior: list[Card] = []
    incomplete = initial is None
    covered_rows: set[int] = set()
    corrected: set[int] = set()
    steps = 2
    for index in range(10):
        if rt.stopped or not requested(report["patrol"], report["hour"]):
            return
        view = _settle(rt, frame, left)
        if view is None:
            return
        current, cards, confirmed = view
        thumb = _thumb(current)
        if index == 0:
            thumb0 = thumb
        if thumb and thumb0:
            offset = max(0.0, (thumb[0]-thumb0[0])*528/float(thumb0[1]))
            covered_rows.update(i for i in range(10) if 205 <= 267 + 357*i - offset <= 503)
        elif index:
            shifts = [a.y-b.y for a in prior for b in cards if a.column == b.column
                      and a.price == b.price and a.name == b.name and 8 < a.y-b.y < 450]
            offset += float(np.median(shifts)) if shifts else 357.0
        prior = cards
        for c in cards:
            key = (round((c.y+offset-267)/357), c.column)
            if not _can_accept(current, c):
                continue
            observed.add(key)
            if c not in confirmed:
                continue
            if key in accepted and accepted[key].price != c.price:
                incomplete = True
                continue
            if key not in accepted:
                details[key] = _details(current, c)
            accepted[key] = c

        # Commit each screen before attempting another scroll. A later failure
        # must not discard an already verified order.
        ranked = sorted(accepted.values(), key=lambda c:c.price, reverse=True)
        report["prices"] = [c.price for c in ranked]
        report["orders"] = sorted(details.values(), key=lambda item: item["price"], reverse=True)
        if not any(abs(pos-offset)<8 for pos in positions):
            positions.append(offset)
            report["pages"] = len(positions)
        rt.log(f"星订单第 {index+1} 屏，累计确认 {len(ranked)} 单，最高 {max(report['prices'],default=0)}。", detail=True)
        if thumb and thumb0:
            # In a complete row, the title and the claim button fit between
            # the header and the footer. Back up one notch if we skipped one.
            missing = next((i for i in range(10) if i not in covered_rows), None)
            if missing is not None and 267 + 357*missing - offset < 205:
                if (missing not in corrected and index < 9 and not rt.stopped
                        and requested(report["patrol"], report["hour"])):
                    corrected.add(missing)
                    steps = 1
                    earlier = _turn_page(rt, current, report, reverse=True, short=True)
                    if earlier is not None:
                        frame = earlier
                        continue
                incomplete = True
        if thumb and thumb[2]:
            if accepted and not incomplete and observed == set(accepted):
                report["status"] = "ok"
            return
        if index == 9:
            break
        following = _turn_page(rt, current, report, short=steps == 1)
        if following is None:
            rt.log("星订单列表没有继续移动，保留已核实的报价。", detail=True)
            return
        frame = following


def publish_result(report: dict[str, Any]) -> None:
    owner = report["patrol"]
    if requested(owner, report["hour"]):
        try:
            publish(_mailbox() / (owner + ".json"),
                    json.dumps(report, ensure_ascii=False))
        except OSError:
            # An unconfirmed result must not trigger a price alert.
            return


def check(rt, idle: Callable[[Frame], bool], account: str | None = None) -> bool:
    try:
        return _inspect(rt, idle, account)
    finally:
        # Release the dedicated recognizer between hours, including on cancellation.
        reader.cache_clear()


def _inspect(rt, idle: Callable[[Frame], bool], account: str | None) -> bool:
    """Caller has stopped walking. No accept, deliver or reward buttons are used."""
    session = ACTIVE.get()
    if session is None:
        return False
    owner = session.owner
    hour=int(time.time()//3600)
    if (rt.stopped or session.done == hour
            or not CHECK_FROM_S <= time.time() % 3600 < CHECK_UNTIL_S or not requested(owner, hour)):
        return False
    day = (server_day_key(), account)
    if session.exhausted == day or _quota_empty(account, day[0]):
        _skip_empty(session, hour, day)
        return False
    rt.sleep(0.17)
    frame = rt.capture()
    if frame is None or not idle(frame) or rt.stopped:
        session.retry = time.time() + 4
        return False
    if not _known_account(account):
        account = detect_account_key(rt, frame=frame)
        day = (day[0], account)
        if _quota_empty(account, day[0]) or session.exhausted == day:
            _skip_empty(session, hour, day)
            return False
    # Make sure the recognizer works before opening a menu we may be unable to close.
    try:
        panel = _panel(rt, frame)
        if panel.shape[:2] != (720, 1280) or order_page(panel):
            return False
    except TaskStopped:
        raise
    except Exception as exc:
        session.done = hour
        rt.log(f"星订单识别不可用，跳过本轮查价：{type(exc).__name__}")
        return False
    if not requested(owner, hour) or rt.stopped:
        return False
    session.done = hour
    report:dict[str,Any]={"patrol":owner,"hour":hour,"status":"failed","remaining":None,
                          "prices":[],"orders":[]}
    restored=False
    try:
        rt.log("星订单：在巡逻间隙查看基础报酬。")
        rt.press_key("phone",post_delay=0.9)
        page=rt.capture()
        opened,star=_phone(rt,page) if page is not None else (False, None)
        if opened and star and requested(owner, hour) and not rt.stopped:
            rt.click(*star.center,post_delay=1.1)
            page=_panel(rt, rt.capture())
            if order_page(page):
                _scan(rt,page,report)
                if report["status"] == "none":
                    session.exhausted = day
                    _remember_empty(account, day[0])
                elif report.get("remaining"):
                    _update_quota(account, day[0], empty=False)
    except TaskStopped:
        raise
    except Exception as exc:
        rt.log(f"星订单读取失败：{type(exc).__name__}")
    finally:
        if not rt.stopped:
            try:
                restored = _restore(rt, idle)
            except TaskStopped:
                raise
            except Exception as exc:
                rt.log(f"星订单返回失败：{type(exc).__name__}")
            if restored:
                if time.time() - hour * 3600 >= RESULT_UNTIL_S:
                    rt.log("星订单：查单结果已超出本轮 53 秒时限，跳过提醒。", detail=True)
                else:
                    publish_result(report)
    if not restored:
        if not rt.stopped:
            rt.log("星订单：无法确认回到游戏主界面，已停止钓鱼以避免误操作。")
            rt.context.tasker.post_stop()
        raise TaskStopped("星订单：未能确认已回到游戏主界面，停止操作。")
    rt.log(f"星订单：核实 {len(report['prices'])} 单，最高基础报酬 {max(report['prices'], default=0)}，恢复原巡逻。")
    return True

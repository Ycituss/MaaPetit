"""Notes when the player starts a batch in the fertilizer box, for the reminder."""
from __future__ import annotations

from dataclasses import dataclass
from queue import SimpleQueue
import re
from threading import Event, Thread
import time
from typing import TYPE_CHECKING

import cv2
import numpy as np

from obsyc.agent.action.assist.help import Gap, Help, Look
from obsyc.agent.action.assist.picture import Picture
from obsyc.agent.client_events import emit_fertilizer_start
from obsyc.agent.daily.runtime import Runtime
from obsyc.agent.game_view import GameViewport, scale_bottom_anchored_roi, scale_vertical_roi
from obsyc.agent.img_types import Frame
from obsyc.agent.zh_text import normalize_zh_ocr

if TYPE_CHECKING:
    from obsyc.agent.action.assist.facts import Assist

Box = tuple[int, int, int, int]
CLOSE_BUTTON = (1193, 17, 56, 47)


@dataclass(frozen=True)
class Batch:
    bags: int
    minutes: int


@dataclass(frozen=True)
class Click:
    pressed_at: float
    released_at: float
    started_ms: int


def parse_batch(materials: str, summary: str) -> Batch | None:
    count = re.fullmatch(r"(\d{1,2})/50", materials.replace(" ", ""))
    text = normalize_zh_ocr(re.sub(r"\s+", "", summary))
    output = re.search(r"(?<!\d)(\d{1,2})份", text)
    if not count or not 1 <= int(count[1]) <= 50 or not output or "开始配肥" not in text:
        return None
    bags = int(output[1])
    if bags != 2 and bags not in range(10, 76, 5):
        return None
    hours = re.search(r"(\d+)小时", text)
    minutes = re.search(r"(\d+)分钟", text)
    # BFertilizerTimeCfg has a shared minimum for the two lowest output tiers.
    expected = max(10, bags) * 16
    # Fill missing units from the tier, but retry a frame with conflicting digits.
    h, m = divmod(expected, 60)
    duration = (int(hours[1]) if hours else h) * 60 + (int(minutes[1]) if minutes else m)
    return Batch(bags, duration) if duration == expected else None


def _crop(frame: Frame, box: Box) -> Frame:
    x, y, w, h = box
    return frame[y:y+h, x:x+w]


def _top(viewport: GameViewport, box: Box) -> Box:
    return viewport.hud_roi(scale_vertical_roi(box, viewport.vertical_scale, anchor_y=0))


def _bottom(viewport: GameViewport, box: Box) -> Box:
    return viewport.hud_roi(scale_bottom_anchored_roi(box, viewport.vertical_scale))


def _inside(point: tuple[int, int] | None, box: Box) -> bool:
    x, y, w, h = box
    return point is not None and x <= point[0] < x+w and y <= point[1] < y+h


class ButtonSampler:
    """Capture short clicks even while OCR is in progress. Never invoke Obsyc here."""

    def __init__(self, runtime: Runtime, viewport: GameViewport, button: Box):
        self.viewport = viewport
        self.close_key = runtime.game_keys.get("menu").code
        self.stop = Event()
        self.clicks: SimpleQueue[Click] = SimpleQueue()
        self.pressed_at: float | None = None
        self.thread = Thread(target=self._sample, args=(runtime, button), daemon=True)
        self.thread.start()

    def _sample(self, runtime: Runtime, button: Box) -> None:
        previous = None
        close = _top(self.viewport, CLOSE_BUTTON)
        while not self.stop.is_set():
            sample = runtime.primary_pointer(self.viewport, self.close_key)
            if sample is None:
                return
            down, point = sample
            if down and _inside(point, close):
                return  # Manual close invalidates this page, including queued clicks.
            if down and previous is False and _inside(point, button):
                self.pressed_at = time.monotonic()
            if previous and not down and self.pressed_at is not None:
                if _inside(point, button):
                    self.clicks.put(Click(self.pressed_at, time.monotonic(), time.time_ns() // 1_000_000))
                self.pressed_at = None
            previous = down
            self.stop.wait(0.01)

    def close(self) -> None:
        self.stop.set()
        self.thread.join(timeout=0.1)


class FertilizerWatcher:
    def __init__(self, runtime: Runtime):
        self.runtime = runtime
        self.sampler: ButtonSampler | None = None
        self.reset()

    def reset(self) -> None:
        if self.sampler:
            self.sampler.close()
        self.sampler = None
        self.signature: Frame | None = None
        self.batch: Batch | None = None
        self.click: Click | None = None
        self.last_ready_at = float('-inf')
        self.missing_since: float | None = None
        self.close_template: Frame | None = None
        self.interval = 0.35

    def _read(self, frame: Frame, box: Box) -> str:
        hits = self.runtime.ocr(frame=frame, roi=box, anchor="world")
        return "".join(hit.text for hit in sorted(hits, key=lambda h: (h.box[1] // 12, h.box[0])))

    def _accept_click(self, click: Click, now: float) -> None:
        if not self.batch or now - click.released_at > 2:
            return
        # A retry needs a still-enabled panel between clicks. A double click
        # during the exit animation belongs to the original start.
        if self.click and not (self.click.released_at <= self.last_ready_at < click.pressed_at):
            return
        self.click = click
        self.missing_since = None

    def observe(self, frame: Frame, capture_started: float) -> None:
        viewport = self.runtime.viewport
        if self.sampler and (self.sampler.viewport != viewport or not self.sampler.thread.is_alive()):
            self.reset()
            return
        # The inventory strip and top-right close icon survive button hover/press.
        strip = _crop(frame, viewport.hud_roi((68, 140, 26, 430)))
        close = _crop(frame, _top(viewport, CLOSE_BUTTON))
        # Bright snow or sky in the world must not look like the cream inventory panel.
        cream = cv2.inRange(strip, np.array([185, 208, 210]), np.array([232, 255, 255]))
        inventory = cv2.countNonZero(cream) > cream.size * 0.55
        cross = np.mean(close.min(axis=2) > 190) > 0.08 and np.mean(close.max(axis=2) < 100) > 0.25
        visible = inventory and cross
        now = time.monotonic()
        if self.click and now - self.click.released_at > 2 and (
            visible or self.missing_since is None or now - self.missing_since > 0.5
        ):
            self.click = None
            self.missing_since = None
        pending: list[Click] = []
        held = False
        if self.sampler:
            pressed_at = self.sampler.pressed_at
            held = pressed_at is not None and capture_started >= pressed_at
            while not self.sampler.clicks.empty():
                click = self.sampler.clicks.get()
                if visible and capture_started < click.pressed_at:
                    pending.append(click)
                else:
                    held |= click.pressed_at <= capture_started < click.released_at
                    self._accept_click(click, now)

        if not visible:
            if self.click and self.batch:
                # During the exit animation the panels can disappear on different frames.
                if inventory or cross or frame[::12, ::12].std() <= 10 or self._dimmed(close):
                    self.missing_since = None
                    return
                if self.missing_since is None:
                    self.missing_since = now
                    return
                if self.sampler and self.sampler.thread.is_alive():
                    emit_fertilizer_start(self.click.started_ms, self.batch.bags, self.batch.minutes)
            self.reset()
            return
        self.missing_since = None
        if not self.sampler:
            title = _top(viewport, (64, 14, 78, 54))
            button = _bottom(viewport, (960, 641, 203, 49))
            self.sampler = ButtonSampler(self.runtime, viewport, button)
            if "配肥" not in self._read(frame, title):
                self.reset()
                return
            self.interval = 0.09
            self.close_template = cv2.cvtColor(close, cv2.COLOR_BGR2GRAY)
        # A capture started before the press can contain the final ingredient change.
        # Ignore dimmed frames while the button is held.
        if not held:
            self._update_batch(frame, viewport, capture_started, bool(pending))
        for click in pending:
            self._accept_click(click, now)

    def _dimmed(self, close: Frame) -> bool:
        if self.close_template is None:
            return False
        gray = cv2.cvtColor(close, cv2.COLOR_BGR2GRAY)
        similarity = cv2.matchTemplate(gray, self.close_template, cv2.TM_CCOEFF_NORMED)
        return float(similarity[0, 0]) > 0.85

    def _update_batch(self, frame: Frame, viewport: GameViewport, captured: float, pending: bool) -> None:
        label = _crop(frame, _bottom(viewport, (1042, 652, 87, 28)))
        exiting = self.click is not None and not pending
        if np.mean(label.min(axis=2) > 190) < 0.08 or np.mean(label.max(axis=2) < 100) < 0.2:
            if not exiting:
                self.batch = None
                self.signature = None
                self.click = None
            return
        numbers = _crop(frame, _bottom(viewport, (1016, 581, 112, 45)))
        signature = np.all(numbers >= (65, 187, 210), axis=2).astype(np.uint8)
        if self.signature is not None and cv2.countNonZero(cv2.absdiff(signature, self.signature)) < 35:
            self.last_ready_at = captured
            return
        materials = self._read(frame, _top(viewport, (1160, 80, 102, 45)))
        summary = self._read(frame, _bottom(viewport, (970, 570, 195, 123)))
        batch = parse_batch(materials, summary)
        # A blank OCR frame may precede a click or be part of the exit fade.
        # Never substitute stale output for a conflicting reading or zero input.
        if not batch and not re.search(r'\d', summary) and materials.replace(' ', '') != '0/50':
            if exiting or captured - self.last_ready_at <= 0.4:
                return
        if batch != self.batch:
            self.click = None  # A new recipe on the same page needs its own click.
        self.batch = batch
        self.signature = signature if self.batch else None
        if batch:
            self.last_ready_at = captured


class Fertilizer(Help):
    """Notes when the player starts a batch, for the reminder, and does nothing in the game. While the page is open it looks at every
    picture that anybody has taken: the batch counts that was there when the player clicked."""

    name, switch = "fertilizer", "Obsyc_Assist_FertilizerReminder"
    front = cooldown = 0.35
    hush, sees_all = None, True
    said = "配肥提醒"

    def __init__(self, assist: Assist) -> None:
        super().__init__(assist)
        self.watcher = FertilizerWatcher(self.hands)

    def turn(self) -> None:
        if not self.assist.view.front:
            self.every = self.away

    def gap(self, why: Gap) -> None:
        if why in (Gap.MINIMIZED, Gap.UNFOCUSED, Gap.FAILED):
            self.watcher.reset()
        if why is Gap.MISSED:
            self.every = self.watcher.interval

    def look(self, seen: Picture) -> Look:
        if seen.front and self.hands.window.foreground():
            self.watcher.observe(seen.frame, seen.asked_at)
        else:
            self.watcher.reset()
        self.every = self.watcher.interval
        return Look.NOTHING

    def glance(self, seen: Picture) -> None:
        if self.watcher.sampler is not None:
            self.look(seen)

    def close(self) -> None:
        self.watcher.reset()

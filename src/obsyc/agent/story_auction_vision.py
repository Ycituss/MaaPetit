"""Local auction recognition on the normalized 1280 x 720 game view."""
from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field as data_field
from typing import Literal

import cv2
import numpy as np

from obsyc.agent.img_types import Frame

Phase = Literal["solo", "free"]
Box = tuple[int, int, int, int]
ReadText = Callable[[Frame], str]


@dataclass(frozen=True)
class View:
    phase: Phase | None = None
    field: Literal["empty", "filled", "unknown", "locked"] = "unknown"
    clock: bool = False
    input_point: tuple[int, int] | None = None
    # Regions for the local diagnostic diagram. Tiny shifts do not change the state.
    timer: Box | None = data_field(default=None, compare=False)
    composer: Box | None = data_field(default=None, compare=False)


class AuctionOCR:
    def __init__(self, controller):
        from obsyc.resource import Resource
        from obsyc.tasker import Tasker
        from obsyc.paths import app_root

        resource = Resource()
        resource.use_cpu()
        self.tasker = Tasker()
        if not resource.post_ocr_model(app_root() / "resource/model/ocr").wait().succeeded:
            raise RuntimeError("auction OCR model unavailable")
        if not self.tasker.bind(resource, controller):
            raise RuntimeError("auction OCR controller unavailable")

    def __call__(self, crop: Frame) -> str:
        from obsyc.define import OCRResult
        from obsyc.pipeline import JOCR, JRecognitionType

        params = JOCR(expected=[".*"], threshold=.55, only_rec=True)
        job = self.tasker.post_recognition(JRecognitionType.OCR, params, crop.copy())
        detail = job.wait().get()
        try:
            if detail and detail.nodes:
                result = detail.nodes[-1].recognition
                if result and result.hit and isinstance(result.best_result, OCRResult):
                    return "".join(result.best_result.text.split())
            return ""
        finally:
            self.tasker.clear_cache()


def _components(mask: Frame) -> Iterator[tuple[int, int, int, int, int]]:
    for x, y, w, h, area in cv2.connectedComponentsWithStats(mask)[2][1:]:
        yield int(x), int(y), int(w), int(h), int(area)


def _timer(frame: Frame) -> Box | None:
    hsv = cv2.cvtColor(frame[:200, :320], cv2.COLOR_BGR2HSV)
    digits = cv2.inRange(hsv, np.array([0, 88, 140]), np.array([39, 255, 255]))
    joined = cv2.morphologyEx(digits, cv2.MORPH_CLOSE, np.ones((5, 13), np.uint8))
    for x, y, w, h, _ in _components(joined):
        if not (8 <= x < 180 and 24 <= y < 165 and 44 <= w <= 150 and 2.5 <= w/h <= 5.8):
            continue
        value = hsv[y:y+h, x:x+w, 2]
        if np.mean(value < 140) >= .29 and np.mean(value > 150) >= .12:
            return x, y, w, h
    return None


def _turn(frame: Frame, timer: Box, read: ReadText | None) -> Phase:
    x, y, w, h = timer
    skip = frame[y+2*h:y+4*h, x:x+int(1.55*w)]
    label = read(skip) if read else ""
    if "跳过发言" in label or "跳過發言" in label:
        return "solo"
    # The skip pill stays light relative to the timer even at reduced brightness.
    reference = float(np.percentile(frame[y:y+h, x:x+w].max(axis=2), 90))
    return "solo" if np.mean(skip.min(axis=2) > .73 * reference) > .40 else "free"


def _pc_field(
    gray: Frame, x: int, center: int, h: int, light: float, *, vertical_scale: float = 1.0,
) -> tuple[int, int] | None:
    # Match the mic capsule, then the thin vertical separator before the two icons.
    # Both are measured directly. The send button's width varies with rendering.
    top = center - h//2
    strip = gray[top:top+h]
    mic = (strip[:, 290:440] >= .70*light).astype(np.uint8)
    candidates = [290+u+w for u, v, w, height, area in _components(mic)
                  if .25*h < w < .65*h and .37*h < height < .76*h
                  and .12*h < v < .39*h and area > .20*w*height]
    if not candidates:
        return None
    scale = vertical_scale if 0.5 <= vertical_scale <= 1.0 else 1.0
    unscaled_h = h / scale
    left = min(candidates) + round(.31*unscaled_h)
    start = max(0, x - round(3.25 * unscaled_h))
    end = max(start + 1, x - round(2.15 * unscaled_h))
    profile = np.median(strip[h//6:-h//6, start:end], axis=0)
    baseline = np.median(profile)
    separators = np.flatnonzero((profile > baseline+.055*light) & (profile < baseline+.30*light))
    if not 1 <= len(separators) <= 7 or np.ptp(separators) > 7:
        return None
    right = start + int(separators[0]) - 4
    if not 260 < right-left < 520:
        return None
    return left, right


def _composer(frame: Frame, *, vertical_scale: float = 1.0) -> tuple[Box, float] | None:
    bottom = frame[550:]
    gold = cv2.inRange(cv2.cvtColor(bottom, cv2.COLOR_BGR2HSV), np.array([14, 105, 150]), np.array([40, 255, 255]))
    gray = cv2.cvtColor(bottom, cv2.COLOR_BGR2GRAY)
    for x, y, w, h, area in _components(gold):
        if not (700 <= x <= 1120 and 34 <= w <= 105 and 23 <= h <= 75
                and 1.08 <= w/h <= 2.35 and .55 < area/(w*h) < .91):
            continue
        center = y + h//2
        light = float(np.percentile(gray[y:y+h, x:x+w], 80))
        band = slice(center-h//4, center+h//4)
        if np.mean(gray[band, x+w//4:x+3*w//4] < .62*light) < .12:
            continue
        icons = gray[y:y+h, x-2*w:x]
        smile = icons[:, round(1.30*w):round(1.83*w)]
        idea = icons[:, round(.50*w):round(1.04*w)]
        if (.30 < np.mean(smile > .64*light) < .78 and .15 < np.mean(idea > .64*light) < .65):
            edges = _pc_field(gray, x, center, h, light, vertical_scale=vertical_scale)
            if not edges:
                continue
            left, right = edges
        elif .023 < np.mean(gold[y:y+h, x-2*w:x-w//2] > 0) < .30:
            # Compact layout with a gold idea icon and no mic divider.
            left, right = x-round(7.25*w), x-2*w
        else:
            continue
        # Dense text can cover over half of the central band. Check for
        # enough dark background without counting strokes as the background.
        if left < 0 or np.mean(gray[band, left:right] <= .55*light) < .30:
            continue
        half = round(.35*h)
        return (left, 550+center-half, right-left, 2*half), light
    return None


def inspect_frame(frame: Frame, read: ReadText | None = None, *, vertical_scale: float = 1.0) -> View:
    if frame.shape[:2] != (720, 1280):
        return View()
    timer = _timer(frame)
    if not timer:
        return View()
    composer = _composer(frame, vertical_scale=vertical_scale)
    if not composer:
        return View(clock=True, timer=timer)
    box, light = composer
    x, y, w, h = box
    text = frame[y:y+h, x:x+w]
    gray = cv2.cvtColor(text, cv2.COLOR_BGR2GRAY)
    # A caret is narrow. A highlight or horizontal line has no vertical strokes.
    bright = gray > .82*light
    columns = np.count_nonzero(bright.sum(axis=0) >= max(3, h//8))
    rows = np.count_nonzero(bright.sum(axis=1) >= 5)
    muted = (gray > .42*light) & (gray < .76*light)
    phase = _turn(frame, timer, read)
    point = (x+w//2, y+h//2)
    if columns >= 7 and rows >= h//4:
        # Scaling produces gray antialiased edges around bright strokes. Only
        # independent gray pixels are evidence of a remaining placeholder.
        strokes = cv2.dilate(bright.astype(np.uint8), np.ones((3, 3), np.uint8))
        if np.mean(muted & (strokes == 0)) < .035:
            return View(phase, "filled", True, point, timer, box)
        return View(phase, "unknown", True, point, timer, box)
    if columns <= 4 and .035 < np.mean(muted) < .60:
        label = read(text) if read else ""
        if any(word in label for word in ("非当前", "非當前", "发言轮次", "發言輪次")):
            return View(None, "locked", True, None, timer, box)
        if read and not any(word in label for word in ("输入聊天", "輸入聊天", "所有人可见", "所有人可見")):
            return View(phase, "unknown", True, point, timer, box)
        return View(phase, "empty", True, point, timer, box)
    return View(phase, "unknown", True, point, timer, box)

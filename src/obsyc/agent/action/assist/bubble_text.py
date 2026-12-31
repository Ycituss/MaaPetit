"""What is written in the bubble of a dialogue, as far as it takes to tell whether it is still the same line."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from obsyc.agent.game_view import panel_roi, scale_bottom_anchored_roi
from obsyc.agent.img_types import F32Array, Frame, I16Array

BUBBLE_ROI = (370, 540, 530, 128)


@dataclass(frozen=True)
class BubbleText:
    grid: I16Array                  # how much ink there is, in small squares, whatever the bubble has faded by
    letters: F32Array | None = None  # the same for the letters alone, stretched to one size
    width: int = 0
    height: int = 0


def read_bubble(frame: Frame, vertical_scale: float = 1.0, horizontal_scale: float = 1.0) -> BubbleText | None:
    """Ink is what differs from the paper, and the darkest of it counts as black: so a bubble that fades away still has the same
    text."""
    if frame.ndim != 3 or frame.shape[0] < 720 or frame.shape[1] < 1280:
        return None
    x, y, w, h = panel_roi(scale_bottom_anchored_roi(BUBBLE_ROI, vertical_scale), horizontal_scale)
    crop = frame[y : y + h, x : x + w]
    paper = np.median(crop[::4, ::4].reshape(-1, 3), axis=0).astype(np.int16)
    ink = np.maximum(0, np.max(np.abs(crop.astype(np.int16) - paper), axis=2) - 30).astype(np.float32)
    small = cv2.resize(ink, (64, 16), interpolation=cv2.INTER_AREA)
    peak = float(small.max())
    if peak < 2.0:
        grid = np.zeros((16, 64), dtype=np.int16)
    else:
        grid = np.rint(np.clip(small / peak, 0.0, 1.0) * 255.0).astype(np.int16)
    darkest = float(ink.max())
    if darkest < 12.0:
        return BubbleText(grid)
    ys, xs = np.where(ink >= max(10.0, darkest * 0.15))
    if ys.size < 12:
        return BubbleText(grid)
    left, right, top, bottom = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    letters = cv2.resize(ink[top : bottom + 1, left : right + 1], (48, 16), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    letters = letters - float(letters.mean())
    length = float(np.linalg.norm(letters))
    return BubbleText(grid, letters / length if length > 1e-5 else None, right - left + 1, bottom - top + 1)


def looks_different(before: I16Array | None, now: I16Array | None) -> bool:
    """Two small grey pictures. A short line is only about 2% of the bubble: on the average another one changes little, but it
    changes some squares much."""
    if before is None or now is None:
        return True
    difference = np.abs(before - now)
    return float(difference.mean()) >= 3.5 or int(np.count_nonzero(difference >= 12)) >= 6


def is_other_text(before: BubbleText | None, now: BubbleText | None) -> bool:
    """A bubble bounces as it closes, by 2 to 3%. That moves the letters over the squares, and they are still the same."""
    if before is None or now is None:
        return True
    if not looks_different(before.grid, now.grid):
        return False
    if before.letters is not None and now.letters is not None and before.width > 0 and before.height > 0:
        wider, higher = now.width / float(before.width), now.height / float(before.height)
        if 0.92 <= wider <= 1.08 and 0.92 <= higher <= 1.08 and abs(wider - higher) <= 0.05:
            return float(np.dot(before.letters, now.letters)) < 0.95
    return True

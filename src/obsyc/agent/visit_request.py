"""Top-right planet visit-request capsule: zero-OCR detection and nickname matching.

A friend asking to visit the player's planet shows a cream capsule pinned to the
top-right edge for about 20 seconds. Its two round buttons are the grey X on the
left and the gold check on the right, and the player's nickname is the top text
line. Detection is a cheap HSV + connected-component pass that is run at safe
capture points outside the continuous aim/reel loops (patrol guard, bite wait,
retract, catch dialogue, shore approach, ring positioning); the nickname is only
OCR-read when all visual cues match.

The reference geometry is 1280x720. The capsule is anchored to the right edge, so
on ultrawide frames its width and x positions shrink with the horizontal scale;
the detector derives that scale from the measured button diameter instead of
assuming a fixed viewport.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
import re
import unicodedata

import cv2
import numpy as np

from obsyc.agent.img_types import Frame

# A popup check is throttled like the incoming friend-call capsule check. The
# request stays on screen for ~20 seconds, so one second is still very safe.
VISIT_REQUEST_CHECK_INTERVAL_S = 1.0
# Two fresh frames must read the same whitelisted nickname before clicking.
VISIT_REQUEST_CONFIRM_WINDOW_S = 3.0
# Avoid re-clicking an approve button that is still animating away.
VISIT_REQUEST_CLICK_COOLDOWN_S = 1.5

# Request capsule search window in the upper-right quadrant, relative to the
# normalized frame. Wide enough for 16:10 vertical scaling and ultrawide x shifts.
_SEARCH_X0 = 0.58
_SEARCH_Y0 = 0.08
_SEARCH_Y1 = 0.45

# The reference (1280x720) approve/decline buttons are ~59 px wide; the detector
# measures them on each frame instead of assuming that size.
# Nickname box relative to the measured button pair (reference measurements).
_NAME_LEFT_DISK_RADII = 3.6
_NAME_TOP_DISK_RADII = -0.53
_NAME_HEIGHT_DISK_RADII = 0.37
_NAME_RIGHT_MARGIN_PX = 4.0

# Whitelist separators: only full-width and ASCII semicolons. Other
# punctuation stays part of a nickname; normalization strips whitespace.
_WHITELIST_SPLIT_RE = re.compile(r"[;；]+")


@dataclass(frozen=True)
class _Disk:
    cx: int
    cy: int
    width: int
    height: int
    area: int


@dataclass(frozen=True)
class VisitRequest:
    """A detected planet visit request, in normalized 1280x720 frame coordinates."""

    capsule_box: tuple[int, int, int, int]
    accept_point: tuple[int, int]
    decline_point: tuple[int, int]
    nickname_box: tuple[int, int, int, int]


def _disk_candidates(
    hsv: Frame, *, offset_x: int, offset_y: int,
    frame_width: int, frame_height: int, gold: bool,
) -> list[_Disk]:
    if gold:
        mask = (
            (hsv[:, :, 0] >= 15) & (hsv[:, :, 0] <= 40)
            & (hsv[:, :, 1] >= 80) & (hsv[:, :, 2] >= 150)
        )
    else:
        mask = (
            (hsv[:, :, 1] <= 48)
            & (hsv[:, :, 2] >= 110) & (hsv[:, :, 2] <= 225)
        )
    count, _labels, stats, centroids = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    disks: list[_Disk] = []
    for index in range(1, count):
        left, top, width, height, area = (int(v) for v in stats[index])
        if height < 0.045 * frame_height or height > 0.13 * frame_height:
            continue
        if width < 0.55 * height or width > 1.5 * height:
            continue
        if area < 0.0006 * frame_width * frame_height:
            continue
        if area > 0.015 * frame_width * frame_height:
            continue
        if not 0.45 <= area / float(max(1, width * height)) <= 0.96:
            continue
        cx = int(round(centroids[index][0])) + offset_x
        cy = int(round(centroids[index][1])) + offset_y
        disks.append(_Disk(cx, cy, width, height, area))
    return disks


def _cream_backdrop(frame: Frame, grey: _Disk, gold: _Disk, diameter: float, gap: float) -> bool:
    """Require the pale capsule surface directly above the two buttons."""
    height, width = frame.shape[:2]
    cy = (grey.cy + gold.cy) / 2.0
    x0 = max(0, int(grey.cx - 1.5 * gap))
    x1 = min(width, int(gold.cx + 0.5 * diameter))
    y0 = max(0, int(cy - 0.85 * diameter))
    y1 = max(y0 + 1, int(cy - 0.58 * diameter))
    if x1 - x0 < 4 or y1 - y0 < 2:
        return False
    patch = frame[y0:y1, x0:x1]
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    cream = (
        (hsv[:, :, 0] >= 20) & (hsv[:, :, 0] <= 42)
        & (hsv[:, :, 1] <= 65) & (hsv[:, :, 2] >= 190)
    )
    return float(cream.mean()) >= 0.75


def detect_visit_request(frame: Frame) -> VisitRequest | None:
    """Locate the top-right planet visit-request capsule, or None when absent.

    Pure OpenCV: no OCR and no click. Cheap enough to run from any fishing
    capture point; callers throttle it to one check per second.
    """
    if frame is None or frame.size == 0 or frame.ndim != 3 or frame.shape[2] < 3:
        return None
    height, width = int(frame.shape[0]), int(frame.shape[1])
    if height < 120 or width < 160:
        return None
    x0 = int(width * _SEARCH_X0)
    y0 = int(height * _SEARCH_Y0)
    y1 = min(height, int(height * _SEARCH_Y1))
    if width - x0 < 8 or y1 - y0 < 8:
        return None
    roi = frame[y0:y1, x0:width]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    gold_disks = _disk_candidates(
        hsv, offset_x=x0, offset_y=y0, frame_width=width, frame_height=height, gold=True,
    )
    grey_disks = _disk_candidates(
        hsv, offset_x=x0, offset_y=y0, frame_width=width, frame_height=height, gold=False,
    )
    for gold in gold_disks:
        for grey in grey_disks:
            if grey.cx >= gold.cx:
                continue
            diameter = max(gold.height, grey.height)
            gap = gold.cx - grey.cx
            if abs(gold.cy - grey.cy) > 0.18 * diameter:
                continue
            if not 0.75 * diameter <= gap <= 1.85 * diameter:
                continue
            if abs(gold.height - grey.height) > 0.25 * diameter:
                continue
            if not _cream_backdrop(frame, grey, gold, diameter, gap):
                continue
            disk_width = (gold.width + grey.width) / 2.0
            center_y = (gold.cy + grey.cy) / 2.0
            box_left = int(round(grey.cx - _NAME_LEFT_DISK_RADII * disk_width))
            box_right = int(round(grey.cx - grey.width / 2.0 - _NAME_RIGHT_MARGIN_PX))
            box_top = int(round(center_y + _NAME_TOP_DISK_RADII * diameter))
            box_height = int(round(_NAME_HEIGHT_DISK_RADII * diameter))
            if box_right - box_left < 4 or box_height < 4:
                continue
            capsule_left = int(round(grey.cx - 3.6 * disk_width))
            capsule_top = int(round(center_y - 0.88 * diameter))
            capsule_bottom = int(round(center_y + 0.88 * diameter))
            capsule_left = max(0, min(width - 1, capsule_left))
            capsule_top = max(0, min(height - 1, capsule_top))
            capsule_bottom = max(capsule_top + 1, min(height, capsule_bottom))
            return VisitRequest(
                capsule_box=(
                    capsule_left, capsule_top,
                    width - capsule_left, capsule_bottom - capsule_top,
                ),
                accept_point=(gold.cx, gold.cy),
                decline_point=(grey.cx, grey.cy),
                nickname_box=(box_left, box_top, box_right - box_left, box_height),
            )
    return None


def normalize_visit_nickname(value: object) -> str:
    """Normalize a nickname for whitelist comparison: NFKC, no spaces, casefold."""
    if not isinstance(value, str):
        return ""
    normalized = unicodedata.normalize("NFKC", value)
    return "".join(normalized.split()).casefold()


def parse_visit_whitelist(raw: str | Iterable[str] | None) -> tuple[str, ...]:
    """Parse semicolon-separated nicknames into normalized tokens."""
    if raw is None:
        return ()
    tokens = _WHITELIST_SPLIT_RE.split(raw) if isinstance(raw, str) else list(raw)
    result: list[str] = []
    seen: set[str] = set()
    for token in tokens:
        if not isinstance(token, str):
            continue
        cleaned = normalize_visit_nickname(token)
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            result.append(cleaned)
    return tuple(result)


def has_visit_whitelist(whitelist: str | Iterable[str] | None) -> bool:
    """Whether the whitelist names at least one nickname (separators alone are empty)."""
    return bool(parse_visit_whitelist(whitelist))


def match_visit_whitelist(nickname: str, whitelist: str | Iterable[str]) -> bool:
    """Exact (normalized) nickname match; an empty or unreadable nickname never matches."""
    normalized = normalize_visit_nickname(nickname)
    if not normalized:
        return False
    if isinstance(whitelist, str):
        tokens = parse_visit_whitelist(whitelist)
    else:
        tokens = tuple(
            cleaned for item in whitelist
            if (cleaned := normalize_visit_nickname(item))
        )
    return normalized in tokens


def _read_nickname_line(gray: Frame) -> str:
    """Read one cropped nickname line with the bundled local ONNX recognizer."""
    from obsyc.agent.local_ocr import read_line_label

    return read_line_label(gray)


def read_visit_request_nickname(frame: Frame, request: VisitRequest) -> str:
    """Read the nickname from a detected request; empty string when unreadable."""
    x, y, width, height = request.nickname_box
    frame_height, frame_width = frame.shape[:2]
    x0 = max(0, min(frame_width, x))
    y0 = max(0, min(frame_height, y))
    x1 = max(x0, min(frame_width, x + width))
    y1 = max(y0, min(frame_height, y + height))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return ""
    gray = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    try:
        text = _read_nickname_line(gray)
    except (OSError, RuntimeError, ValueError):
        return ""
    return normalize_visit_nickname(text)

"""Shared OpenCV jump-prompt detector for 《星布谷地》(Petit Planet).

Kept in a registration-free module so both 3D beacon navigation
(`navigation/beacon_nav.py`) and resident assist (`action/assist/kinds/jump.py`)
share the exact same detection logic without re-running `@agent_action`.
"""
from __future__ import annotations

import cv2
import numpy as np

from obsyc.agent import video_annotations

from obsyc.agent.img_types import Frame
from obsyc.agent.game_view import hud_roi, scale_bottom_anchored_roi


# Normalized 1280x720 ROI around the right-side yellow circular `[␣]` jump prompt.
# Keep a margin around the prompt so component checks can reject scene colors touching
# the search area's edges.
JUMP_PROMPT_ROI = (1140, 390, 140, 170)

# Compact prompts (the small hint disc) are accepted on shape alone. Real captures of the
# current, larger button are an ~83x77 disc whose bottom is bitten by the space keycap, so
# anything outside the compact bounds must also show the light glyph inside the disc.
_COMPACT_MAX_SPAN = 72
_COMPACT_MAX_AREA = 3300
_COMPACT_MIN_CIRCULARITY = 0.70
_COMPACT_FILL_RANGE = (0.62, 0.86)
_COMPACT_MIN_ENCLOSING_RATIO = 0.85
_LARGE_MAX_SPAN = 104
_LARGE_MAX_AREA = 7800
_YELLOW_LOW = np.array([18, 130, 170], dtype=np.uint8)
_YELLOW_HIGH = np.array([32, 255, 255], dtype=np.uint8)
_WARM_YELLOW_HIGH = np.array([29, 255, 255], dtype=np.uint8)


def _has_glyph_cue(hsv: Frame, contour: Frame) -> bool:
    """Whether a light, low-saturation glyph sits enclosed in the middle of the disc.

    Every quantity is a ratio against the contour's own bounding box or area, so the
    check is unchanged by independent horizontal/vertical squeezing of the frame. Plain
    yellow objects, thin specular highlights and scenery speckles do not match.
    """
    x, y, width, height = cv2.boundingRect(contour)
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    cv2.drawContours(mask, [contour], -1, (1,), thickness=-1)
    rows, cols = np.ogrid[: hsv.shape[0], : hsv.shape[1]]
    # Only the central core of the disc counts: rim reflections and the space keycap
    # outline at the bottom of the button are light too, but are not the glyph.
    core = mask.astype(bool) & (
        ((cols + 0.5 - (x + width / 2)) / (0.31 * width)) ** 2
        + ((rows + 0.5 - (y + height / 2)) / (0.31 * height)) ** 2
        <= 1.0
    )
    core_count = int(core.sum())
    if core_count <= 0:
        return False
    light = core & (hsv[:, :, 1] <= 70) & (hsv[:, :, 2] >= 190)
    if not 0.12 <= int(light.sum()) / core_count <= 0.50:
        return False
    ys, xs = np.nonzero(light)
    left = (xs.min() - x) / width
    right = (xs.max() + 1 - x) / width
    top = (ys.min() - y) / height
    bottom = (ys.max() + 1 - y) / height
    # Glyph-sized (not a dot or a scatter of speckles) and centred in the disc.
    if not 0.18 <= right - left <= 0.62 or not 0.20 <= bottom - top <= 0.62:
        return False
    return bool(0.35 <= (left + right) / 2 <= 0.65 and 0.35 <= (top + bottom) / 2 <= 0.70)


def has_jump_prompt(
    frame: Frame, *, vertical_scale: float = 1.0, horizontal_scale: float = 1.0,
) -> bool:
    """Detect right-side bright yellow circular `[␣]` obstacle-jump prompt."""
    roi = scale_bottom_anchored_roi(JUMP_PROMPT_ROI, vertical_scale)
    rx, ry, rw, rh = hud_roi(roi, horizontal_scale)
    if frame.ndim != 3 or frame.shape[0] < ry + rh or frame.shape[1] < rx + rw:
        return False
    hsv = cv2.cvtColor(frame[ry : ry + rh, rx : rx + rw], cv2.COLOR_BGR2HSV)
    yellow = cv2.inRange(hsv, _YELLOW_LOW, _YELLOW_HIGH)
    yellow_count = cv2.countNonZero(yellow)
    if not yellow_count:
        return False
    scale_x = max(0.1, horizontal_scale)
    scale_y = max(0.1, vertical_scale)
    box = _prompt_box(hsv, yellow, scale_x, scale_y, allow_compact=True)
    if box is None:
        # Sunlit grass (H=30..32) can join the rim and spoil its circularity.
        # Only recover large buttons with a central glyph, never plain scenery.
        warm = cv2.inRange(hsv, _YELLOW_LOW, _WARM_YELLOW_HIGH)
        if 0 < cv2.countNonZero(warm) < yellow_count:
            box = _prompt_box(hsv, warm, scale_x, scale_y, allow_compact=False)
    if box is None:
        return False
    x, y, width, height = box
    video_annotations.publish_frame_boxes(
        frame, ((rx + x, ry + y, width, height),), label=video_annotations.Label.JUMP,
    )
    return True


def _prompt_box(
    hsv: Frame, yellow: Frame, scale_x: float, scale_y: float, *, allow_compact: bool,
) -> tuple[int, int, int, int] | None:
    kernel = np.ones((max(3, round(5 * scale_y)), max(3, round(5 * scale_x))), dtype=np.uint8)
    yellow = cv2.morphologyEx(yellow, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(yellow, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    inverse_scale = np.array([[[1.0 / scale_x, 1.0 / scale_y]]], dtype=np.float32)
    canonical_rw = yellow.shape[1] / scale_x
    canonical_rh = yellow.shape[0] / scale_y
    for contour in contours:
        # Measure area, perimeter, bounds and hull in the same reference-sized
        # coordinates so the physical prompt keeps its size and circularity under
        # independent horizontal/vertical squeezing. Mixing raw and reference
        # coordinates makes the perimeter shrink and inflates circularity.
        canonical = contour.astype(np.float32) * inverse_scale
        area = cv2.contourArea(canonical)
        if not 900 <= area <= _LARGE_MAX_AREA:
            continue
        raw_x, raw_y, raw_width, raw_height = cv2.boundingRect(contour)
        x, y = raw_x / scale_x, raw_y / scale_y
        width, height = raw_width / scale_x, raw_height / scale_y
        if (
            x < 6 or y < 6
            or x + width > canonical_rw - 6
            or y + height > canonical_rh - 6
        ):
            continue
        center_x = x + width / 2
        center_y = y + height / 2
        if (
            not 0.20 * canonical_rw <= center_x <= 0.80 * canonical_rw
            or not 0.30 * canonical_rh <= center_y <= 0.85 * canonical_rh
        ):
            continue
        if not 34 <= width <= _LARGE_MAX_SPAN or not 34 <= height <= _LARGE_MAX_SPAN:
            continue
        if min(width, height) / max(width, height) < 0.72:
            continue
        perimeter = cv2.arcLength(canonical, True)
        circularity = 4.0 * np.pi * area / (perimeter * perimeter) if perimeter else 0.0
        fill = area / (width * height)
        if (
            area <= _COMPACT_MAX_AREA
            and width <= _COMPACT_MAX_SPAN
            and height <= _COMPACT_MAX_SPAN
        ):
            # Shape alone must say "disc": a disc fills ~0.785 of its bounding box and
            # ~0.95+ of its minimum enclosing circle, while squares (fill ~0.95, circle
            # ratio 0.64), diamonds (fill 0.5, ratio 0.64), pluses and dense flower
            # patches (ratio ~0.67) all miss at least one of these.
            (_, _), enclosing_radius = cv2.minEnclosingCircle(canonical)
            enclosing_ratio = (
                area / (np.pi * enclosing_radius * enclosing_radius) if enclosing_radius else 0.0
            )
            if (
                allow_compact
                and circularity >= _COMPACT_MIN_CIRCULARITY
                and _COMPACT_FILL_RANGE[0] <= fill <= _COMPACT_FILL_RANGE[1]
                and enclosing_ratio >= _COMPACT_MIN_ENCLOSING_RATIO
            ):
                return raw_x, raw_y, raw_width, raw_height
            continue
        # Larger disc (the current button): require a clean, round, solid body and the
        # glyph inside it, so big yellow scenery, rectangles and plain balls stay out.
        hull_area = cv2.contourArea(cv2.convexHull(canonical))
        solidity = area / hull_area if hull_area else 0.0
        if (
            min(width, height) / max(width, height) >= 0.80
            and circularity >= 0.68
            and 0.62 <= fill <= 0.86
            and solidity >= 0.85
            and _has_glyph_cue(hsv, contour)
        ):
            return raw_x, raw_y, raw_width, raw_height
    return None

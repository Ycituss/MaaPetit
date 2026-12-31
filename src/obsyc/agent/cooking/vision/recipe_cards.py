"""Recipe cards of the stove's recipe list on a picture: card frames, padlocks and the scroll thumb.

This package's own copy of what it used to borrow from the stable edition (854ebd5e):
the detectors of ``action.recipe_explore`` (#401/#812/#822), and ``dish_title_roi`` of
``action.recipe_hint``, so those modules can be deleted without touching this package.
They work on the 1280x720 capture with its residual squeeze (``scales``); nothing sends an input.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import cv2
import numpy as np

from obsyc.agent.cooking.vision.ingredients import color_mask
from obsyc.agent.game_view import hud_x, panel_x
from obsyc.agent.img_types import Frame

CATALOG_COLUMNS = (97, 229, 360)
BRIGHT_CARD_BOUNDS = ((201, 232, 233), (245, 255, 255))
DIMMED_CARD_BOUNDS = ((124, 134, 137), (170, 180, 183))


def _locked_padlocks(frame, scales=(1., 1.)) -> list[tuple[int, int]]:
    """Find padlock centres on the three columns of level-gated cards."""
    sx, sy = scales
    top = round(85 * sy)
    mask = color_mask(frame[top:720 - round(62 * sy), :round(430 * sx)], (58, 98, 128), (76, 112, 146))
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


def dimmed_cards(frame, scales=(1., 1.), bright=()) -> list[tuple[int, int]]:
    """Locate complete dimmed mastered cards, excluding bright cards and level-locked padlocks."""
    sx, sy = scales
    top = round(85 * sy)
    bottom = 720 - round(62 * sy)
    dimmed = color_mask(frame[top:bottom, :round(430 * sx)], *DIMMED_CARD_BOUNDS)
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


def find_cards(frame, scales=(1., 1.), *, include_dimmed=True):
    """Match full cards in normalized screen coordinates; keep click points in that space."""
    sx, sy = scales
    top = round(85 * sy)
    bottom = 720 - round(62 * sy)
    mask = color_mask(frame[top:bottom, :round(430 * sx)], *BRIGHT_CARD_BOUNDS)
    cards = []
    for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(contour)
        if not (114 <= round(w/sx) <= 127 and 136 <= round(h/sy) <= 148):
            continue
        cx, cy = x + w // 2, y + top + round(64*sy)
        ribbon = frame[cy+round(45*sy):cy+round(69*sy), cx-round(52*sx):cx+round(42*sx)]
        pending = cv2.countNonZero(color_mask(ribbon, (125,130,45), (204,194,109))) > 750*sx*sy
        cards.append((cx, cy, pending))
    if include_dimmed:
        cards.extend((cx, cy, False) for cx, cy in dimmed_cards(frame, scales, cards))
    return sorted(cards, key=lambda c: (c[1] // 15, c[0]))


def card_selected(frame, x, y, scales=(1., 1.)):
    sx, sy = scales
    edges = frame[y-round(52*sy):y+round(36*sy), x-round(66*sx):x+round(67*sx)]
    mask = color_mask(edges, (15,85,145), (95,165,226))
    width = round(8*sx)
    return all(cv2.countNonZero(side) >= 100*sx*sy for side in (mask[:, :width], mask[:, -width:]))


def card_image(frame, x, y):
    return frame[y-27:y+27, x-27:x+27].copy()


def recipe_thumb(frame, scales=(1., 1.)):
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


# ── the rows of the list ────────────────────────────────────────────────
# In px of the picture without its squeeze, measured on a recording (2026-12-18).
CARD_ROW_PITCH = 153.6  # from one row of cards to the next
ROW_REACH = 40  # so far apart are cards of one row at most: they come up one after the other when a tab opens
CARD_ABOVE_CENTER = 64  # a card reaches this far above its centre
FIRST_ROW_Y = 156  # the centre of the first row with the list at its top
LIST_TOP, LIST_FOOT = 86, 62  # the list shows from here, down to so far above the bottom edge
LAST_ROW_FOOT = 153  # the last row comes to rest so far above the bottom edge, 91 px above the end of what shows
PADLOCK_BELOW_CENTER = 56
SAME_CARD = 14  # pictures of one card are up to 15 apart, of two cards at least 14 and 68 on average
RIM_CONTRAST = 30  # a card's rim is at least 54 off the gap above it, the scene at most 12 off itself


@dataclass(frozen=True)
class CardRow:
    """A row of recipe cards that shows whole: how high their centres stand, a picture of each card by its column, and the
    scroll thumb. A card that the cooking level locks has no picture, they all look alike."""

    y: float
    cards: Mapping[int, Frame | None]
    thumb: tuple[int, int] | None = None


def card_column(x: float) -> int:
    """The column (0 to 2) of a card, by its centre."""
    return min(range(len(CATALOG_COLUMNS)), key=lambda column: abs(CATALOG_COLUMNS[column] - x))


def card_rows(frame: Frame, scales: tuple[float, float], cards: Iterable[tuple[int, int]],
              thumb: tuple[int, int] | None) -> list[CardRow]:
    """The rows on a picture, from the top. ``cards``: the centres of those that are not locked. One that begins where the list
    does may have lost some pixels there, and then its centre is not where it seems."""
    sx, sy = scales
    found: list[tuple[float, int, Frame | None]] = [
        (y / sy, card_column(x / sx), card_image(frame, x, y)) for x, y in cards]
    found += [(y / sy - PADLOCK_BELOW_CENTER, card_column(x / sx), None) for x, y in _locked_padlocks(frame, scales)]
    rows: list[list[tuple[float, int, Frame | None]]] = []
    for card in sorted(found, key=lambda card: card[0]):
        if rows and card[0] - rows[-1][0][0] < ROW_REACH:
            rows[-1].append(card)
        else:
            rows.append([card])
    whole = ((float(np.median([y for y, _, _ in row])), row) for row in rows)
    return [CardRow(y, {column: picture for _, column, picture in row}, thumb) for y, row in whole if y > LIST_TOP + CARD_ABOVE_CENTER]


def begins_a_card(frame: Frame, scales: tuple[float, float], y: float) -> bool:
    """Whether the first card of a row begins where one whose centre is at ``y`` would: its rim stands out from the gap above
    it, whichever kind of card it is."""
    sx, sy = scales
    left, right = round((CATALOG_COLUMNS[0] - 45) * sx), round((CATALOG_COLUMNS[0] + 30) * sx)

    def colour(upper: float, lower: float) -> Frame:
        band = frame[round((y - CARD_ABOVE_CENTER + upper) * sy):round((y - CARD_ABOVE_CENTER + lower) * sy), left:right, :3]
        return np.median(band.reshape(-1, 3), axis=0)

    return float(np.max(np.abs(colour(2, 6) - colour(-7, -2)))) >= RIM_CONTRAST


def same_picture(one: Frame | None, other: Frame | None) -> bool:
    """Whether two pictures (``CardRow.cards``) can be of one card, some pixels off."""
    if one is None or other is None or one.shape != other.shape or min(one.shape[:2]) <= 10:
        return one is other
    apart = float(cv2.matchTemplate(one, other[5:-5, 5:-5], cv2.TM_SQDIFF).min())
    return apart <= SAME_CARD ** 2 * other[5:-5, 5:-5].size


def dish_title_roi(roi, sx, sy, *, picker=False):
    """The picker header sits on the left HUD; the selected dish is on the centre panel."""
    x, y, w, h = roi
    left = hud_x(x, sx) if picker else panel_x(x, sx)
    top = round(y * sy)
    bottom = y + h if picker else round(360 + (y+h-360)*sy)
    return left, top, round(w*sx), bottom-top

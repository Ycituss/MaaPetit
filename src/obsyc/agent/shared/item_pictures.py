"""Pictures of the game's items, to tell them by where no name shows (``item_matching``): the disc behind an item, whose
colour is its quality, and the item cut out of a cell, or out of its icon.

A picture is without its background, on the 64x64 grid of a backpack cell, so it can be laid on the disc
colour of the cell it is compared with (``ItemPicture.on``). What is kept of them for a later task is in
``kept_pictures``. Everything here works on a picture; nothing looks at the game.
"""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray

from obsyc.agent.img_types import Frame
from obsyc.agent.shared.item_cell import CELL
from obsyc.agent.shared.kept_pictures import ItemPicture

Mask = NDArray[np.bool_]

# The disc behind an item, by quality 1 to 5 (white, blue, purple, gold, shimmering), BGR. The
# last one runs through pale colours all the time: its value here only stands for them, the real
# colour is always taken from the picture (``shimmer``).
DISC_COLOURS = np.array(((196, 202, 203), (186, 184, 137), (162, 128, 155), (66, 167, 205), (225, 190, 194)), np.float32)
QUALITIES = range(1, len(DISC_COLOURS) + 1)
SHIMMER = 5
DISC_DELTA = 12  # the four still colours were never further off than 3; the fifth is 20 or more away
# Clothing for neighbors stands on a disc with two ears (``has_ears``). The white one is darker there.
EARED_WHITE = np.array((175, 194, 199), np.float32)
ITEM_DELTA = 14   # further from every background colour than this is the item
MIN_SHIMMER = 60  # pixels that show the shimmering disc
ICON_SIZE = 53    # an icon, on the cell

_y, _x = np.mgrid[-CELL // 2:CELL // 2, -CELL // 2:CELL // 2]
_far = _x ** 2 + _y ** 2
# The part of a cell compared: its disc without the number (lower right) and the marks (upper left).
COMPARED = ((_far < 28 ** 2) & ~((_x > 4) & (_y > 12) & (_far > 17 ** 2)) & ~((_x < -10) & (_y < -10) & (_far > 19 ** 2)))
RIM = (_far < 28 ** 2) & (_far > 25.5 ** 2) & ~((_x > 4) & (_y > 6))
# The ears are at the upper left and right of a disc, in its colour. Any other disc is round: the smallest circle
# around what shows of it below ``EAR_ROWS`` holds its top as well, wherever it stands in the cell (it can be 3 px
# off, alone in the last row) and whatever covers that top. Of 28 000 round discs on recordings no more than 3
# pixels were outside, of an ear 39 or more. The 新 badge can cover the right ear.
EAR_ROWS = 20
EAR_DELTA, EAR_SHOWN = 20, 15
EARS_FROM, BETWEEN_TO = 10, 8  # columns, from the middle of the disc
BADGE, BADGE_DELTA, BADGE_SHOWN = np.array((114, 224, 245), np.float32), 40, 20
BADGE_AT = (slice(0, CELL // 2), slice(44, 57))


# ── comparing ───────────────────────────────────────────────────────────
def softened(picture: Frame, by: float) -> Frame:
    """``picture`` without what a move by parts of a pixel changes."""
    return cv2.GaussianBlur(picture.astype(np.float32), (0, 0), by)


def moved(cell: Frame, right: float, down: float) -> Frame:
    """``cell``, moved by parts of a pixel."""
    return cv2.warpAffine(cell, np.array(((1, 0, right), (0, 1, down)), np.float32), (CELL, CELL),
                          borderMode=cv2.BORDER_REPLICATE)


# ── cutting ─────────────────────────────────────────────────────────────
def shimmer(pixels: Frame, where: Mask) -> tuple[Frame, Mask] | None:
    """The shimmering disc under an item: its colour all over ``pixels``, and which pixels of
    ``where`` show it. None when too few do.

    At any moment its colour runs evenly from one side to the other, so a plane through the pale
    pixels is the disc, and what does not lie on it belongs to the item."""
    height, width = pixels.shape[:2]
    down, right = np.mgrid[:height, :width].astype(np.float32)
    place = np.stack([np.ones_like(down), right / width - 0.5, down / height - 0.5], axis=-1)
    pale = where & (pixels.min(axis=2) > 165) & (pixels.max(axis=2) > 218)
    shown = pale
    plane = np.zeros((3, 3), np.float32)
    for reach in (24, 14, 9, 7, 7):
        if np.count_nonzero(shown) < MIN_SHIMMER:
            return None
        plane = np.linalg.lstsq(place[shown], pixels[shown], rcond=None)[0]
        shown = pale & (np.abs(pixels - place @ plane).max(axis=2) < reach)
    if np.count_nonzero(shown) < MIN_SHIMMER:
        return None
    return np.clip(place @ plane, 0, 255).astype(np.float32), shown


def has_ears(cell: Frame, colour: Frame) -> bool:
    """Whether the disc of a cell, of this ``colour``, is one with ears."""
    pixels = cell.astype(np.float32)
    near = (np.abs(pixels - colour).max(axis=2) < EAR_DELTA).astype(np.uint8)
    disc = np.argwhere(cv2.morphologyEx(near, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)))  # not the thin edge of an item
    below = disc[disc[:, 0] >= EAR_ROWS]
    if not len(below):
        return False
    middle, radius = cv2.minEnclosingCircle(below.astype(np.float32))
    outside = disc[np.linalg.norm(disc - middle, axis=1) > radius + 1, 1] - middle[1]  # how far to the right
    # With something over its side the circle is too small, and the top of a round disc is outside as well.
    if np.count_nonzero(outside < -EARS_FROM) < EAR_SHOWN or np.any(np.abs(outside) < BETWEEN_TO):
        return False
    if np.count_nonzero(outside > EARS_FROM) >= EAR_SHOWN:
        return True
    return int(np.count_nonzero(np.abs(pixels[BADGE_AT] - BADGE).max(axis=2) < BADGE_DELTA)) >= BADGE_SHOWN


def cell_disc(cell: Frame) -> tuple[int, Frame]:
    """The quality the disc of a backpack cell shows, and its colour (one, or one for every pixel)."""
    pixels = cell.astype(np.float32)
    rim = np.median(pixels[RIM], axis=0)
    off = np.abs(DISC_COLOURS[:SHIMMER - 1] - rim).max(axis=1)
    if off.min() <= DISC_DELTA:
        quality = int(off.argmin()) + 1
        return quality, DISC_COLOURS[quality - 1]
    if np.abs(EARED_WHITE - rim).max() <= DISC_DELTA and has_ears(cell, EARED_WHITE):
        return 1, EARED_WHITE
    found = shimmer(pixels, RIM)
    return SHIMMER, DISC_COLOURS[SHIMMER - 1] if found is None else found[0]


def icon_picture(icon: Frame) -> ItemPicture | None:
    """An icon with transparency, laid on a cell."""
    if icon.ndim != 3 or icon.shape[2] != 4 or icon.dtype != np.uint8:
        return None
    small = cv2.resize(icon, (ICON_SIZE, ICON_SIZE), interpolation=cv2.INTER_AREA).astype(np.float32)
    start = (CELL - ICON_SIZE) // 2
    inside = slice(start, start + ICON_SIZE)
    paint, cover = np.zeros((CELL, CELL, 3), np.float32), np.zeros((CELL, CELL), np.float32)
    cover[inside, inside] = small[:, :, 3] / 255
    paint[inside, inside] = small[:, :, :3] * cover[inside, inside][:, :, None]
    return ItemPicture(paint, cover, np.ones((CELL, CELL), bool))


def cell_picture(cell: Frame) -> ItemPicture:
    """The item of a backpack cell. Its number and marks belong to that one moment: not ``clear``."""
    pixels = cell.astype(np.float32)
    quality, colour = cell_disc(cell)
    item = (np.abs(pixels - colour).max(axis=2) > ITEM_DELTA).astype(np.float32)
    return ItemPicture(pixels * item[:, :, None], item, COMPARED.copy(), quality)

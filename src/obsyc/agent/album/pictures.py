"""Cutting an item out of a page of the collection album: the picture above its name.

The album scan keeps these of 家具 and 服饰 for the backpack scan, which has no names to go by (``shared.kept_pictures``).
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from obsyc.agent.img_types import Frame
from obsyc.agent.shared.item_cell import CELL
from obsyc.agent.shared.item_pictures import ITEM_DELTA, SHIMMER, shimmer
from obsyc.agent.shared.kept_pictures import ItemPicture

# An item in the album: ``ALBUM_ABOVE`` px above the middle of its name and 20 below, 180 wide.
ALBUM_ABOVE, ALBUM_BELOW, ALBUM_HALF = 140, 20, 90
ALBUM_SCALE, ALBUM_CENTRE_Y = 0.45, 47.0  # onto the cell
ALBUM_BADGE = (slice(8, 38), slice(126, 160))  # the 新 badge
ALBUM_RIM = (slice(84, 122), slice(15, 166))  # the lower part of the disc, tinted by quality
ALBUM_NAME = 126  # the name starts here
PAPER = (228, 244, 244)
CREAM = (212, 232, 234)
# The disc runs from the first colour to the second towards its lower rim, by quality.
ALBUM_DISCS = {
    1: (CREAM, (203, 213, 214)),
    2: (CREAM, (190, 196, 166)),
    3: (CREAM, (180, 163, 183)),
    4: (CREAM, (116, 190, 215)),
}
MIN_SPECK = 10    # smaller spots are not


def album_crop(image: Frame, x: int, y: int) -> Frame:
    """The item above the name centred at (x, y) of a joined album list, its missing edge filled."""
    top, left = y - ALBUM_ABOVE, x - ALBUM_HALF
    crop = image[max(0, top):y + ALBUM_BELOW, max(0, left):x + ALBUM_HALF]
    above, before = max(0, -top), max(0, -left)
    return cv2.copyMakeBorder(crop, above, ALBUM_ABOVE + ALBUM_BELOW - above - crop.shape[0],
                              before, 2 * ALBUM_HALF - before - crop.shape[1], cv2.BORDER_CONSTANT, value=PAPER)


def _off_line(pixels: Frame, start: Sequence[float] | Frame, end: Sequence[float] | Frame) -> tuple[Frame, Frame]:
    """How far each pixel is from the colours between ``start`` and ``end`` (one colour, or one for
    every pixel), and how near ``end`` it is."""
    a = np.asarray(start, np.float32)
    way = np.asarray(end, np.float32) - a
    along = np.clip(((pixels - a) * way).sum(axis=-1) / np.maximum((way * way).sum(axis=-1), 1e-6), 0, 1)
    return np.abs(pixels - (a + along[..., None] * way)).max(axis=2), along


def album_disc(crop: Frame) -> tuple[int, Frame, Frame]:
    """The quality the album's disc shows, and the two colours it runs between."""
    rim = crop[ALBUM_RIM].astype(np.float32)
    votes: dict[int, int] = {}
    still = _off_line(rim, PAPER, CREAM)[0] < 7
    for quality, (start, end) in ALBUM_DISCS.items():
        off, along = _off_line(rim, start, end)
        still |= off < 7
        votes[quality] = int(np.count_nonzero((off < 7) & (along > 0.3)))  # they all start from the same cream
    best = max(votes, key=lambda quality: votes[quality])
    where = np.zeros(crop.shape[:2], bool)
    where[ALBUM_RIM] = ~still
    found = shimmer(crop.astype(np.float32), where)
    if found is not None and np.count_nonzero(found[1]) > votes[best]:
        return SHIMMER, found[0], found[0]
    start, end = (np.asarray(colour, np.float32) for colour in ALBUM_DISCS[best])
    return best, start, end


def album_picture(crop: Frame) -> ItemPicture:
    """Cut the item out of an ``album_crop``."""
    pixels = crop.astype(np.float32)
    quality, start, end = album_disc(crop)
    off = _off_line(pixels, PAPER, start)[0]
    if quality != SHIMMER:
        off = np.minimum(off, _off_line(pixels, start, end)[0])
    item = (off > ITEM_DELTA).astype(np.uint8)
    item[ALBUM_NAME:] = 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(item)
    for index in range(1, count):
        if stats[index, 4] < MIN_SPECK:
            item[labels == index] = 0
    # A hole in the item is background seen through it, or a part as pale as the disc.
    filled = np.zeros_like(item)
    outlines = cv2.findContours(item, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    cv2.drawContours(filled, outlines, -1, (1.0,), -1)
    unsure = (filled > 0) & (item == 0)
    unsure[ALBUM_BADGE] = True
    shown = ((item > 0) | unsure).astype(np.float32)

    half = CELL // 2
    onto = np.array([[ALBUM_SCALE, 0, half - ALBUM_HALF * ALBUM_SCALE],
                     [0, ALBUM_SCALE, half - ALBUM_CENTRE_Y * ALBUM_SCALE]], np.float32)

    def warp(layer: Frame) -> Frame:
        smooth = cv2.GaussianBlur(layer, (0, 0), 0.75)
        return cv2.warpAffine(smooth, onto, (CELL, CELL), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

    clear = np.asarray(warp(unsure.astype(np.float32)) < 0.25, bool)
    return ItemPicture(warp(pixels * shown[:, :, None]), warp(shown), clear, quality)

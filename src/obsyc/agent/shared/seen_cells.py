"""Cells that were named by their cards before: one that looks the same is the same item.

Many things in the backpack have no picture in the program: seeds, plants, wood, tickets. Their
names are read on their cards once, and the cell is kept (``item_pictures.cell_picture``). A later
cell gets that name only when it is the same picture all over, not merely the most alike: two items
may differ by a flower as large as a few pixels. One name can have several pictures: 南天竹丛 is green
or red, and a dish carries the marks of who cooked it.

Some items do share one picture, such as all seedlings of flowers. ``ListedItems.shared`` lists them;
they are never kept here, so every one of their cells is opened.
"""

from __future__ import annotations

from collections.abc import Iterable

import cv2
import numpy as np

from obsyc.agent.img_types import Frame
from obsyc.agent.shared.item_pictures import CELL, COMPARED, DISC_COLOURS, SHIMMER, cell_disc, cell_picture, moved, softened
from obsyc.agent.shared.kept_pictures import ItemPicture

SOFTEN = 1.2   # a cell moves by parts of a pixel
BLOCK = 7      # the side of the spots that are compared, in pixels
BLOCK_SHOWN = 0.6  # of a spot must be part of the picture
# Where the other cell may stand, in pixels, and the finer steps around the best of these places.
SHIFTS = tuple((dx / 2, dy / 2) for dx in range(-3, 4) for dy in range(-3, 4))
FINER = tuple((dx / 4, dy / 4) for dx in (-1, 0, 1) for dy in (-1, 0, 1))
# The spot that differs most, in shades of its colour. Between a recording of 664 cells and pictures
# kept from another day: one item 15 at most in most of its cells, up to 20 in some; two items 21 or
# more, but for a pair that is on the list of those that share a picture.
SAME_LOOK = 16.0
FAR_APART = 26.0  # mean difference, unaligned, of pictures that need no closer look
CLOSER = 5        # as many of the nearest are compared closely

_y, _x = np.mgrid[-CELL // 2:CELL // 2, -CELL // 2:CELL // 2]
# Without the number and its outline, the marks in the upper left (stars, who cooked it), the one in
# the lower left and the rim.
_SHOWN = (COMPARED & (_x ** 2 + _y ** 2 < 25 ** 2) & ~((_x > 4) & (_y > 7)) & ~((_x < -6) & (_y > 8))
          & ~((_x < -2) & (_y < -12))).astype(np.float32)
_WITHIN = cv2.blur(_SHOWN, (BLOCK, BLOCK))


def _apart_at(one: Frame, other: Frame, dx: float, dy: float) -> float:
    off = np.abs(one - moved(other, dx, dy)).max(axis=2) * _SHOWN
    return float((cv2.blur(off, (BLOCK, BLOCK))[_WITHIN > BLOCK_SHOWN] / _WITHIN[_WITHIN > BLOCK_SHOWN]).max())


def _apart(one: Frame, other: Frame) -> float:
    """How different two softened cells are where they differ most, at the shift that fits best."""
    _, x, y = min((_apart_at(one, other, dx, dy), dx, dy) for dx, dy in SHIFTS)
    return min(_apart_at(one, other, x + dx, y + dy) for dx, dy in FINER)


def look_difference(one: Frame, other: Frame) -> float:
    """How different two 64x64 cells are where they differ most, 0 to 255."""
    return _apart(softened(one, SOFTEN), softened(other, SOFTEN))


class SeenCells:
    """The cells of one tab whose names are known from their cards, from earlier scans and this one."""

    def __init__(self, pictures: Iterable[tuple[str, ItemPicture]] = ()):
        self._seen: dict[int, list[tuple[str, Frame]]] = {}  # by quality
        for name, picture in pictures:
            self._keep(name, picture)

    def _keep(self, name: str, picture: ItemPicture) -> None:
        if picture.quality is not None and picture.quality != SHIMMER:
            laid = softened(picture.on(DISC_COLOURS[picture.quality - 1]), SOFTEN)
            self._seen.setdefault(picture.quality, []).append((name, laid))

    def add(self, name: str, cell: Frame) -> None:
        self._keep(name, cell_picture(cell))

    def name(self, cell: Frame) -> str | None:
        """The item ``cell`` shows; None when no kept cell looks the same, or those of two items do."""
        quality = cell_disc(cell)[0]
        kept = self._seen.get(quality, [])
        if not kept:
            return None
        soft = softened(cell_picture(cell).on(DISC_COLOURS[quality - 1]), SOFTEN)
        rough = (np.abs(np.array([laid for _, laid in kept]) - soft).max(axis=3) * _SHOWN).sum(axis=(1, 2)) / _SHOWN.sum()
        near = [kept[i] for i in np.argsort(rough)[:CLOSER] if rough[i] < FAR_APART]
        names: list[str] = sorted({name for name, laid in near if _apart(soft, laid) < SAME_LOOK})
        return names[0] if len(names) == 1 else None

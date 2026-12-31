"""The grid of the backpack panel (``l2.backpack_panel``): where its cells are on a picture, and every picture taken of a cell.

Four columns of discs follow a shallow curve. Everything is measured on the *uniform* picture
(``Observation.uniform``); the panel hangs on its right edge, and the curve is centred on the height.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property

import cv2
import numpy as np

from obsyc.agent.img_types import Frame
from obsyc.agent.shared.item_cell import plain_number
from obsyc.agent.shared.item_pictures import CELL, SHIMMER, cell_disc, has_ears, softened

COLUMNS = (919.1, 988.1, 1058.1, 1128.4)  # disc centres halfway down
CURVE, SLANT = 2.03e-4, -0.0123           # how they move with the height, from halfway down
GRID = (850, 1190)                        # left and right
GRID_TOP, GRID_FOOT = 45, 80              # from the top, from the bottom
# Where the first row rests with the list at its top, and the last one, from the bottom, with a
# longer list at its end. The list fades out at both edges: nearer to them than ``FADES`` (from the
# top, from the bottom) a disc has lost some of its height.
REST_TOP, REST_FOOT = 102, 112.4
FADES = 71, 98
# Further than this from the bottom a row that the edge cuts off shows as well as any: on four pictures the
# list went down to 74 to 88 from there.
CUT_FOOT = 88
WHOLE_TOP, WHOLE_FOOT = 96, 106  # centres of discs that can be read
ROW_PITCH = 68.8
DISC_SIZE = (52, 68)
PANEL = (205, 225, 230)
PANEL_DELTA = 9
STABLE_DELTA = 1.2  # of a list that stands still
# One cell in two pictures, both softened (a cell moves by parts of a pixel): the middle difference
# was 6 at most, of two different cells 26 or more.
SOFTEN = 2.0
SAME_CELL = 12.0

_y, _x = np.mgrid[-CELL // 2:CELL // 2, -CELL // 2:CELL // 2]
_far = _x ** 2 + _y ** 2
_DISC = _far < 26 ** 2
_RING = (_far < 28 ** 2) & (_far > 24 ** 2)


@dataclass(frozen=True, eq=False)
class BackpackRow:
    """One row of the grid as one picture shows it."""

    y: float
    cells: dict[int, Frame]  # column -> 64x64 picture with the disc in the middle
    centres: dict[int, tuple[int, int]]  # column -> its place on the uniform picture

    # What rows are compared by. Each page is laid over all rows known so far, so every row is compared again and again.
    @cached_property
    def soft(self) -> dict[int, Frame]:
        return {column: softened(cell, SOFTEN)[_DISC] for column, cell in self.cells.items()}

    @cached_property
    def numbers(self) -> dict[int, int | None]:
        return {column: plain_number(cell) for column, cell in self.cells.items()}


def for_neighbor(cell: Frame) -> bool:
    """Whether a cell shows the version of an outfit that neighbors wear. It has the name and the picture
    of the player's own, on a disc with ears.

    Never on the shimmering disc: it can have the colour of the panel, and no such outfit has one."""
    quality, colour = cell_disc(cell)
    return quality != SHIMMER and has_ears(cell, colour)


# ── pictures ────────────────────────────────────────────────────────────
def column_x(column: int, y: float, size: tuple[int, int]) -> float:
    """The centre of a column at the height ``y`` of a uniform picture of ``size`` (height, width)."""
    height, width = size
    down = y - height / 2
    return width - 1280 + COLUMNS[column] + CURVE * down * down + SLANT * down


def _discs(picture: Frame) -> tuple[list[tuple[float, float]], Frame]:
    """The centres of the discs that stand apart, and the colour of the panel behind them."""
    height, width = picture.shape[:2]
    left, top = GRID[0] + width - 1280, GRID_TOP
    area = picture[top:height - GRID_FOOT, left:GRID[1] + width - 1280].astype(np.int16)
    sample = area[::7, ::7].reshape(-1, 3)
    near = sample[np.abs(sample - np.array(PANEL, np.int16)).max(axis=1) < 14]
    panel = np.median(near, axis=0) if len(near) else np.array(PANEL, np.float64)
    other = (np.abs(area - panel).max(axis=2) > PANEL_DELTA).astype(np.uint8)
    other = cv2.morphologyEx(other, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    found = []
    for outline in cv2.findContours(other, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(outline)
        if DISC_SIZE[0] <= w <= DISC_SIZE[1] and DISC_SIZE[0] <= h <= DISC_SIZE[1]:
            middle = top + y + h / 2
            if top + y + h > height - FADES[1]:  # placed by its upper edge
                middle = top + y + w / 2
            elif top + y < FADES[0]:             # by its lower one
                middle = top + y + h - w / 2
            found.append((left + x + w / 2, middle))
    return found, panel


def backpack_rows(picture: Frame) -> list[BackpackRow]:
    """The rows that show whole, top to bottom.

    Discs that stand apart place the rows. The other cells of a row follow from its height, so a
    badge or the cursor over the edge of a disc does not lose it."""
    size = picture.shape[0], picture.shape[1]
    discs, panel = _discs(picture)
    known: list[tuple[float, float, int]] = []
    for x, y in discs:
        offsets = [x - column_x(column, y, size) for column in range(len(COLUMNS))]
        column = min(range(len(offsets)), key=lambda index: abs(offsets[index]))
        if abs(offsets[column]) <= 12:
            known.append((x, y, column))
    if not known:
        return []
    slip = float(np.median([x - column_x(column, y, size) for x, y, column in known]))
    heights: list[list[float]] = []
    for y in sorted(y for _, y, _ in known):
        if heights and y - heights[-1][-1] < 14:
            heights[-1].append(y)
        else:
            heights.append([y])
    rows = [float(np.mean(group)) for group in heights]
    for above, below in zip(rows[:], rows[1:]):
        missed = round((below - above) / ROW_PITCH) - 1
        rows += [above + (below - above) * step / (missed + 1) for step in range(1, missed + 1)]

    half = CELL // 2
    result = []
    for row in sorted(rows):
        if not WHOLE_TOP <= row <= size[0] - WHOLE_FOOT:
            continue
        cells, centres = {}, {}
        for column in range(len(COLUMNS)):
            own = [(x, y) for x, y, at in known if at == column and abs(y - row) < 14]
            x, y = own[0] if own else (column_x(column, row, size) + slip, row)
            cx, cy = round(x), round(y)
            cell = picture[cy - half:cy + half, cx - half:cx + half]
            if cell.shape[:2] != (CELL, CELL):
                continue
            if not own and np.mean(np.abs(cell[_RING] - panel).max(axis=1) > PANEL_DELTA) < 0.6:
                continue  # nothing but the panel: the list ends before this cell
            cells[column], centres[column] = cell.copy(), (cx, cy)
        if cells:
            result.append(BackpackRow(row, cells, centres))
    return result


def ends_below(rows: Sequence[BackpackRow], picture: Frame) -> bool:
    """Whether nothing but the panel shows where a row after the last one of ``rows`` would begin. So it is
    where a list ends that does not fill the page, and on an empty tab. Nothing can be seen there with a longer
    list at its end: it stands too low (``REST_FOOT``)."""
    size = picture.shape[0], picture.shape[1]
    row = rows[-1].y + ROW_PITCH if rows else REST_TOP
    half = DISC_SIZE[0] // 2
    top, foot = round(row) - half, min(round(row) + half, size[0] - CUT_FOOT)
    if foot - top < 4:
        return False
    left, right = round(column_x(0, row, size)) - half, round(column_x(len(COLUMNS) - 1, row, size)) + half
    seen = np.abs(picture[top:foot, left:right].astype(np.int16) - np.array(PANEL, np.int16)).max(axis=2)
    return float(np.mean(seen < 14)) > 0.97  # one disc covers more


def stands_still(before: Frame, after: Frame) -> bool:
    """Whether the grid is the same on two uniform pictures of one size."""
    right = after.shape[1] - 1280
    area = slice(GRID_TOP, after.shape[0] - GRID_FOOT), slice(GRID[0] + 30 + right, GRID[1] + right)
    return float(cv2.absdiff(before[area], after[area]).mean()) < STABLE_DELTA


def cell_difference(a: Frame, b: Frame) -> float:
    soft = [softened(cell, SOFTEN)[_DISC] for cell in (a, b)]
    return float(np.abs(soft[0] - soft[1]).mean())


def unlike(one: BackpackRow, other: BackpackRow, column: int) -> int:
    """What speaks against both showing one cell in this column (``paging.Fit.against``). Stacks of one item differ by nothing
    but their numbers, nor do seedlings."""
    if float(np.abs(one.soft[column] - other.soft[column]).mean()) > SAME_CELL:
        return 1
    numbers = one.numbers[column], other.numbers[column]
    return 0 if None in numbers or numbers[0] == numbers[1] else 2


def _nearest_the_middle(views: Sequence[Frame]) -> Frame:
    middle = np.median(np.stack(views), axis=0)
    return min(views, key=lambda view: float(np.abs(view - middle).mean()))


class BackpackCells:
    """The cells of one tab, told by their row and column. ``rows``: every picture taken of each row of the tab, from its
    top (``JoinedRows.views``)."""

    def __init__(self, rows: Sequence[Sequence[BackpackRow]]):
        self._rows = rows

    def views(self, cell: tuple[int, int]) -> list[Frame]:
        """Every picture taken of the cell."""
        index, column = cell
        return [row.cells[column] for row in self._rows[index] if column in row.cells]

    def cells(self) -> dict[tuple[int, int], Frame]:
        """One picture per cell, in the order of the list: of those taken of it the one nearest to their middle. The
        middle itself would be blurred, for a cell never stands twice at the same part of a pixel."""
        return {(index, column): _nearest_the_middle(self.views((index, column)))
                for index, views in enumerate(self._rows) for column in sorted({column for row in views for column in row.cells})}

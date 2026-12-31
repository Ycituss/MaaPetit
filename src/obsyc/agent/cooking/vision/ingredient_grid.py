"""Where things are in the ingredient list of the cooking screens, and which stacks a picture of it shows.

Free cooking, the lists of the slots and the 探索菜肴 page draw the same list; what differs is in ``ListLayout``.
Everything here works on a picture (the 720p panel); what turns the list is in ``stack_list``, what clicks in it in
``ingredient_list`` and ``picker``. A stack is looked at in two ways: ``cell_centers`` finds those that can be named, by the
colour of their disc, and ``stack_rows`` where rows stand at all, by which the list is turned. Cell finding is ported from
``recipe_vision.inventory`` of the stable edition (e13f8338), split from identification so that cells we cannot name are
still counted and reported.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import cast

import cv2
import numpy as np

from obsyc.agent.img_types import Frame

from obsyc.agent.cooking.vision.ingredients import SWATCHES, IngredientAtlas, color_mask, minus_centers

# Free cooking: the list area, its scroll track and the category strip (720p panel coordinates).
LIST_AREA = (79, 136, 377, 658)  # left, top, right, bottom
TRACK_X = 385
TRACK_TOP, TRACK_BOTTOM = 140, 616
STRIP_TOP, STRIP_BOTTOM, STRIP_FIRST = 133, 596, 180
CATEGORY_ROI = (99, 111, 145, 29)
DETAIL_NAME_AREA = (422, 193, 655, 231)  # panel corners of the name on the selected stack's card
GIANT_WORDS = ("巨型", "巨大", "特大")
# The list grid (720p panel coordinates), measured on recordings of the 全部 list: four columns,
# rows 171, 241, 310, 380, 449, 519, 589 at the top of the list, rings about 58 px across, and 57 pitches
# from the first of 58 rows to the last. The
# list draws stacks between VIEW_TOP and VIEW_BOTTOM; a ring cut there is "clipped" (cell_centers).
COLUMN_X = (136, 204, 272, 340)
COLUMN_PITCH = 68
ROW_PITCH = 69.56
FIRST_ROW_Y = 171  # centre of the first row with the list at its top
LAST_ROW_Y = 582  # and of the last one with a list longer than the page at its end
RING_RADIUS = 29
# A stack is a disc in its quality's colour. A crab's claws and legs reach over the edge and cut
# the disc into pieces, so its outline is no ring; but a spot of the grid that shows the colour
# along most of the disc's rim, and none of it just outside, holds a stack. On two recordings the
# crabs show 0.75 to 0.88 of the rim, stacks with a selection badge at most 0.6.
RIM_SHARE = 0.68
_RIM_Y, _RIM_X = np.ogrid[-36:37, -36:37]
_RIM_DISTANCE = np.hypot(_RIM_X, _RIM_Y)
RIM = (_RIM_DISTANCE >= RING_RADIUS - 5) & (_RIM_DISTANCE <= RING_RADIUS - 1)
OUTSIDE = (_RIM_DISTANCE >= RING_RADIUS + 2) & (_RIM_DISTANCE <= RING_RADIUS + 6)
VIEW_TOP, VIEW_BOTTOM = 136, 611
CLIP_BOTTOM = VIEW_BOTTOM - 11  # a ring reaching below this line is cut by the list's lower edge
# How far the list goes for each length of its thumb: 8.4 px for a pixel of one with 56 px, measured on a recording.
SCROLL_VIEW = 470
MIN_THUMB_DRAG = 10  # thumb px: shorter drags may not register
BADGE_TO_CELL = (-13, 24)  # a stack's centre from its minus badge
LIST_BACKGROUND = (212, 234, 236)  # BGR of the cream list panel, the paper that the stacks lie on
TRACK_COLOR, THUMB_COLOR = (204, 225, 228), (184, 207, 212)
# A slot greys out what it does not take: a white stack is then only 7 off the paper (of 255, in the colour that differs
# most), and the paper itself up to 2 off what it is beside the list.
PAPER_X = slice(372, 380)
OFF_PAPER = 4
DISC_HEIGHT = range(50, 66)  # of a whole disc in the middle of its column; 57 to 63 in windows of every shape
PICTURE = 22  # half the side of a stack's picture (``StackRow``)
SAME_PICTURE = 25  # two of one stack are at most 22 apart, of two stacks 50 on average, unless only their stars differ


@dataclass(frozen=True)
class ListLayout:
    """Where a cooking screen draws the list of stacks. The constants above are free cooking's. The others draw the same
    list with its top ``top`` px lower, the band it shows ending ``bottom`` px lower and the scroll track ``track_end`` px
    lower; ``scan_bottom`` is where the thumb search stops and ``strip_end`` how much lower the category strip's down arrow
    sits. The columns, the row pitch and the track column are the same everywhere. How far the list goes and where its last row
    comes to rest goes with the track, what can be seen of it with the band."""

    top: int = 0
    bottom: int = 0
    track_end: int = 0
    scan_bottom: int = 657
    strip_end: int = 0

    @property
    def list_area(self) -> tuple[int, int, int, int]:
        left, top, right, bottom = LIST_AREA
        return left, top + self.top, right, bottom + self.bottom

    @property
    def view(self) -> tuple[int, int]:
        return VIEW_TOP + self.top, VIEW_BOTTOM + self.bottom

    @property
    def track(self) -> tuple[int, int]:
        return TRACK_TOP + self.top, TRACK_BOTTOM + self.track_end

    @property
    def rests(self) -> tuple[float, float]:
        """Where the first row stands with the list at its top, and the last one with a list longer than the page at its end.
        Free cooking's were measured. The others go with their scroll track, as ``scroll_view`` does: the band that shows
        may reach a little lower."""
        return FIRST_ROW_Y + self.top, LAST_ROW_Y + self.track_end

    @property
    def clip_bottom(self) -> int:
        return CLIP_BOTTOM + self.bottom

    @property
    def strip(self) -> tuple[int, int, int]:
        """The category strip's top, bottom and first category centre."""
        return STRIP_TOP + self.top, STRIP_BOTTOM + self.strip_end, STRIP_FIRST + self.top

    @property
    def category_roi(self) -> tuple[int, int, int, int]:
        x, y, w, h = CATEGORY_ROI
        return x, y + self.top, w, h

    @property
    def scroll_view(self) -> float:
        """How far the list goes for each length of its thumb (``paging.content_travel``): in a slot 8.0 px for a pixel of one
        with 64 px, measured on a recording."""
        return SCROLL_VIEW + self.track_end - self.top

    @property
    def max_page_shift(self) -> float:
        """How far a page may go at most. One row is then still whole on both, so the next page can be placed against the
        one before."""
        top, bottom = self.view
        return bottom - top - 2 * RING_RADIUS - ROW_PITCH

    @property
    def page_shift(self) -> float:
        """How far it is meant to go: half a row less."""
        return self.max_page_shift - ROW_PITCH / 2


FREE_LIST = ListLayout()
# The lists that the slots open over the recipe list: they begin where free cooking's does and end where the 探索菜肴 page's does.
# The thumb of one that stands at its end reaches to 656.
SLOT_LIST = ListLayout(bottom=46, track_end=39, scan_bottom=662, strip_end=40)
# The 探索菜肴 page: the whole left side moves down, and the strip shows six categories and its arrow at 636, where free cooking
# shows seven and the arrow at 596.
EXPLORE_LIST = ListLayout(top=70, bottom=46, track_end=39, scan_bottom=662, strip_end=40)


def thumb_step(length: int, layout: ListLayout = FREE_LIST) -> int:
    """How far to drag a thumb ``length`` px long for one page down.

    Aims at ``page_shift`` and drags at least ``MIN_THUMB_DRAG``, but never so far that the
    content could move more than ``max_page_shift`` with the thumb read a pixel off: a short
    thumb (a long list) moves a lot of content per pixel."""
    view = layout.scroll_view
    aim = max(MIN_THUMB_DRAG, round(layout.page_shift * length / view))
    return max(1, min(aim, math.floor(layout.max_page_shift * length / view) - 1))


# ── the scroll bar ──────────────────────────────────────────────────────
def list_thumb(panel: Frame, layout: ListLayout = FREE_LIST) -> tuple[int, int] | None:
    """The list's scroll thumb as (top, bottom), or None when no thumb is visible."""
    top, bottom = layout.list_area[1] - 1, layout.scan_bottom
    column = panel[top:bottom, TRACK_X, :3].astype(np.int16)
    rows = np.flatnonzero(np.max(np.abs(column - THUMB_COLOR), axis=1) <= 9)
    if len(rows) >= 12 and rows[-1] - rows[0] < len(rows) + 8:
        return int(rows[0]) + top, int(rows[-1]) + top
    return None


def track_absent(panel: Frame, layout: ListLayout = FREE_LIST) -> bool:
    """No scroll track and no thumb anywhere in the track column, as beside a list that fits on the page. The game also hides
    them while the cursor is on the minus of a stack in the last column."""
    track_top, track_bottom = layout.track
    column = panel[track_top - 5:track_bottom + 1, TRACK_X, :3].astype(np.int16)
    track = np.max(np.abs(column - TRACK_COLOR), axis=1) <= 3
    thumb = np.max(np.abs(column - THUMB_COLOR), axis=1) <= 9
    return int(np.count_nonzero(track | thumb)) < 6


# ── the rows ────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class StackRow:
    """A row of stacks that shows whole: how high its centre stands on the panel, a picture of each stack by its column, and
    the scroll thumb beside the list."""

    y: float
    stacks: Mapping[int, Frame]
    thumb: tuple[int, int] | None = None


def _on_paper(panel: Frame, layout: ListLayout) -> Frame:
    """Where something lies on the paper of the list, from the top to the bottom of what it shows."""
    (top, bottom), left = layout.view, COLUMN_X[0] - RING_RADIUS - 4
    area = panel[top:bottom, left:PAPER_X.stop, :3].astype(np.int16)
    paper = np.median(area[:, PAPER_X.start - left:], axis=(0, 1)).astype(np.int16)
    there = np.zeros((bottom - top, PAPER_X.stop), bool)
    there[:, left:] = np.max(np.abs(area - paper), axis=2) > OFF_PAPER
    return there


def stack_rows(panel: Frame, layout: ListLayout = FREE_LIST) -> list[StackRow]:
    """The rows of stacks that show whole, from the top.

    They are found by what lies on the paper, whatever its colour. So a row that shows is there also when a slot greys out all
    of it, and a stack also when the cursor or the next one's icon covers a part of it."""
    top, bottom = layout.view
    there, thumb = _on_paper(panel, layout), list_thumb(panel, layout)
    heights = []
    for x in COLUMN_X:
        line = there[:, x - 8:x + 9].mean(axis=1) >= 0.5
        edges = np.flatnonzero(np.diff(line, prepend=False, append=False))
        heights += [top + (start + end - 1) / 2 for start, end in zip(edges[::2], edges[1::2])
                    if start > 0 and end < len(line) and end - start in DISC_HEIGHT]
    if not heights:
        return []
    # All rows stand on one grid, so together they tell better where each of them is.
    offsets = [(y - heights[0] + ROW_PITCH / 2) % ROW_PITCH - ROW_PITCH / 2 for y in heights]
    y = heights[0] + float(np.median(offsets))
    y -= math.floor((y - RING_RADIUS + 2 - top) / ROW_PITCH) * ROW_PITCH
    rows = []
    while y + RING_RADIUS - 2 <= bottom:
        middle = round(y)
        stacks = {column: panel[middle - PICTURE:middle + PICTURE, x - PICTURE:x + PICTURE, :3].copy()
                  for column, x in enumerate(COLUMN_X)
                  if there[max(0, middle - top - PICTURE):middle - top + PICTURE, x - PICTURE:x + PICTURE].mean() >= 0.6}
        if stacks:
            rows.append(StackRow(y, stacks, thumb))
        y += ROW_PITCH
    return rows


def nothing_below(panel: Frame, rows: Sequence[StackRow], layout: ListLayout = FREE_LIST) -> bool:
    """No stack comes after ``rows``, all that show: the paper is bare beside the last one and where the next row would begin.
    False when too little of that row would show to tell. Without a row, the whole paper is bare."""
    top, bottom = layout.view
    there, right = _on_paper(panel, layout), COLUMN_X[-1] + RING_RADIUS + 3

    def bare(left: int, upper: float, lower: float) -> bool:
        box = there[max(0, round(upper) - top):round(lower) - top, left:right]
        return bool(box.size) and float(box.mean()) <= 0.02

    left = COLUMN_X[0] - RING_RADIUS - 3
    if not rows:
        return bare(left, top, bottom)
    last, column = rows[-1], max(rows[-1].stacks)
    begins = last.y + ROW_PITCH - RING_RADIUS
    beside = column == len(COLUMN_X) - 1 or bare(COLUMN_X[column] + RING_RADIUS + 4, last.y - RING_RADIUS, last.y + RING_RADIUS)
    return beside and bottom - begins >= RING_RADIUS / 2 and bare(left, begins, min(bottom, begins + 2 * RING_RADIUS))


def same_picture(one: Frame, other: Frame) -> bool:
    """Whether two pictures (``StackRow.stacks``) can be of one stack, a pixel or two off."""
    if one.shape != other.shape or one.shape[0] <= 4:
        return False
    apart = float(cv2.matchTemplate(one, other[2:-2, 2:-2], cv2.TM_SQDIFF).min())
    return apart <= SAME_PICTURE ** 2 * other[2:-2, 2:-2].size


# ── the stacks ──────────────────────────────────────────────────────────
def badges(panel: Frame, layout: ListLayout = FREE_LIST) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    """(minus button, its stack's centre) for every stack in use, in panel coordinates."""
    left, top, right, bottom = layout.list_area
    return [((left + 20 + x, top + y), (left + 20 + x + BADGE_TO_CELL[0], top + y + BADGE_TO_CELL[1]))
            for x, y in minus_centers(panel[top:bottom, left + 20:right + 1])]


def grid_column(x: float) -> int | None:
    """The list column (0 to 3) a stack centre sits in, or None when it is off the grid."""
    column = round((x - COLUMN_X[0]) / COLUMN_PITCH)
    if 0 <= column < len(COLUMN_X) and abs(x - COLUMN_X[column]) <= 14:
        return column
    return None


def _swatch_mask(area: Frame, rank: int) -> Frame:
    """Where the picture shows the disc colour of one quality."""
    color = SWATCHES[rank]
    mask = color_mask(area, tuple(v - 20 for v in color), tuple(v + 20 for v in color))
    if rank == 0:
        # A dimmed cream panel can enter the white stack's RGB range.
        mask[cv2.subtract(area[:, :, 2], area[:, :, 0]) > 18] = 0
    return mask


def _covered_rings(panel: Frame, rings: Sequence[tuple[int, tuple[int, int], str | None]],
                   layout: ListLayout) -> list[tuple[int, tuple[int, int], str | None]]:
    """Whole stacks at the grid's free spots whose icon cuts the ring (``RIM_SHARE``).

    The rings already found say where the grid is; without two that agree nothing is looked for.
    A cut rim fits several places a pixel or two apart, and the star marks are read at fixed
    distances from the centre, so the centre given is the grid's, not the best fit.
    """
    whole = [(center, column) for _, center, clipped in rings
             if clipped is None and (column := grid_column(center[0])) is not None]
    if len(whole) < 2:
        return []
    start = whole[0][0][1]
    offsets = [(center[1] - start + ROW_PITCH / 2) % ROW_PITCH - ROW_PITCH / 2 for center, _ in whole]
    middle = float(np.median(offsets))
    if sum(abs(offset - middle) <= 3 for offset in offsets) < max(2, len(whole) / 2):
        return []
    right = float(np.median([center[0] - COLUMN_X[column] for center, column in whole]))
    top, bottom = layout.view
    first = start + middle
    first -= math.floor((first - top - RING_RADIUS) / ROW_PITCH) * ROW_PITCH
    masks = [_swatch_mask(panel, rank) > 0 for rank in range(len(SWATCHES))]
    height, width = panel.shape[:2]
    reach = RIM.shape[0] // 2
    found: list[tuple[int, tuple[int, int], str | None]] = []
    for row in range(math.floor((bottom - RING_RADIUS - first) / ROW_PITCH) + 1):
        y = round(first + row * ROW_PITCH)
        for column_x in COLUMN_X:
            x = round(column_x + right)
            if any(abs(center[0] - x) <= 14 and abs(center[1] - y) <= 14 for _, center, _ in rings):
                continue
            best: tuple[float, int] | None = None
            for rank, mask in enumerate(masks):
                for u in range(x - 1, x + 2):
                    for v in range(y - 1, y + 2):
                        if not (reach <= u < width - reach and reach <= v < height - reach):
                            continue
                        spot = mask[v - reach:v + reach + 1, u - reach:u + reach + 1]
                        share = float(spot[RIM].mean())
                        if (best is None or share > best[0]) and share >= RIM_SHARE and spot[OUTSIDE].mean() <= 0.1:
                            best = share, rank
            if best is not None:
                found.append((best[1], (x, y), None))
    return found


def cell_centers(panel: Frame, layout: ListLayout = FREE_LIST) -> list[tuple[int, tuple[int, int], str | None]]:
    """Every stack ring in the list as (rank, centre, clipped), whatever its icon.

    ``clipped`` is "top" or "bottom" when the list edge cuts the ring by four pixels or more.
    """
    left, top, right, bottom = layout.list_area
    area = panel[top:bottom, left:right]
    found: list[tuple[int, tuple[int, int], str | None]] = []
    for rank in range(len(SWATCHES)):
        mask = _swatch_mask(area, rank)
        # Antennae and claws split the ring. Bridge small gaps, then fit the outer arc.
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        joined = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if not (36 <= min(w, h) and 53 <= max(w, h) <= 62):
                continue
            if min(w, h) < 55 or abs(w - h) > 3:
                (cx, cy), radius = cv2.minEnclosingCircle(contour)
                if not (27 <= radius <= 31 and 27 <= cx <= area.shape[1] - 27 and 27 <= cy <= area.shape[0] - 27):
                    continue
                # The last row may lose a few pixels along its bottom edge.
                if w >= 55 and h < w and abs(y + radius - cy) <= 1.5:
                    cx, cy = x + w // 2, y + round(radius)
                center = (left + round(cx), top + round(cy))
            else:
                center = (left + x + w // 2, top + y + h // 2)
            clipped = None
            if h <= w - 4:
                if y <= 1:
                    clipped = "top"
                elif top + y + h >= layout.clip_bottom:
                    clipped = "bottom"
            if not any(abs(center[0] - u) < 12 and abs(center[1] - v) < 12 for _, (u, v), _ in found):
                found.append((rank, center, clipped))
    found += _covered_rings(panel, found, layout)
    return sorted(found, key=lambda item: (item[1][1] // 20, item[1][0]))


def _atlas_name(atlas: IngredientAtlas, image: Frame, center: tuple[float, float], color) -> str | None:
    return cast(str | None, atlas.identify(image, center, color))


def identify(panel: Frame, atlas: IngredientAtlas, center: tuple[int, int], rank: int) -> str | None:
    color = SWATCHES[rank]
    name = _atlas_name(atlas, panel, center, color)
    if name is None:
        # Artwork can sit below the ring centre.
        name = _atlas_name(atlas, panel, (center[0], center[1] + 2), color)
    if name is None:
        name = _offset_icon(panel, atlas, center, color)
    if name is None or any(word in name for word in GIANT_WORDS):
        return None
    return name


def _offset_icon(panel: Frame, atlas: IngredientAtlas, center: tuple[int, int], color) -> str | None:
    # recipe_vision._offset_icon: only the artwork sample moves, never the click/OCR centre.
    x, y = center
    matches: list[tuple[str, int, int]] = []
    for dx, dy in ((-1, 0), (1, 0), (-2, 0), (2, 0), (0, -1), (0, -2), (0, 1), (-1, 1), (1, 1), (-1, -1), (1, -1)):
        name = _atlas_name(atlas, panel, (x + dx, y + dy), color)
        if name is not None:
            matches.append((name, dx, dy))
    if not matches:
        return None
    name, dx, dy = matches[0]
    if len(matches) >= 2:
        return name if all(hit[0] == name for hit in matches) else None
    if abs(dx) + abs(dy) != 1:
        return None
    for step in (0.5, 1.5):
        patch = cv2.getRectSubPix(panel, (67, 67), (x + step * dx, y + step * dy))
        if _atlas_name(atlas, patch, (33, 33), color) != name:
            return None
    return name

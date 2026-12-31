"""L2 for choosing what goes into one ingredient slot of the selected dish (recorded 2026-12-18).

Clicking a slot on the right of the cooking screen opens the picker: the title reads
``需放入<类>`` and the left list shows every ingredient, the ones the slot does not accept
greyed out (under a category's tab they come after all the others). A stack in use carries an
orange ``N −`` badge (``−`` takes one unit back out); clicking a stack puts one unit into the
active slot and opens a small bar under its card, ``− n +``, with the slot's count in a yellow
bubble. Each slot shows ``placed/portions`` under its icon, and the arrow at the top right goes
back to the cooking screen. A slot can hold several ingredients: the game tops a short one up
with others, and the icon is that of one of them.

Swapping a slot, as players do it: take the game's units out with the badge ``−`` (the
badge counts every slot's use of that stack), click the wanted stack, then ``+`` up to the
batch. The same ingredient has one stack per star level and quality; the stars sit at the
stack's upper left. The real cursor stays where it last clicked and can hide that badge.

The list itself is the free-cooking list, a little longer: its stacks and the minus badge are found by the same
detectors (``ingredient_grid``, ``ingredients.minus_centers``), and it is turned as ``stack_list``.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
import unicodedata

import cv2
import numpy as np

from obsyc.agent.cooking.catalog import INVENTORY_TABS
from obsyc.agent.cooking.ingredient_pictures import IngredientPictures
from obsyc.agent.cooking.vision.ingredient_grid import (
    COLUMN_X,
    DETAIL_NAME_AREA,
    RING_RADIUS,
    SLOT_LIST,
    ListLayout,
    badges,
    cell_centers,
    identify,
)
from obsyc.agent.cooking.vision.ingredients import SWATCHES, stack_stars
from obsyc.agent.cooking.vision.slots import SLOT_CENTER_X_CANDIDATES, SLOT_SCAN_Y_MAX, SLOT_SCAN_Y_MIN
from obsyc.agent.game_view import hud_x
from obsyc.agent.img_types import Frame
from obsyc.agent.layers.l1 import REPEAT_INTERVAL, STALE, BasicOps, Command, Observation
from obsyc.agent.layers.l1.ops import text_key
from obsyc.agent.layers.l2.closed_loop import DetectionFailed, aim
from obsyc.agent.layers.task import Task
from obsyc.agent.shared.item_cell import star_mask

from obsyc.agent.cooking.ingredients.l2.ingredient_list import MISREAD, IngredientListVision
from obsyc.agent.cooking.ingredients.l2.stack_list import StackList
from obsyc.agent.cooking.screen.l2.cooking_page import VK_ESCAPE

TITLE_ROI = (100, 26, 260, 40)  # 需放入<类>, top left
# A slot that takes one ingredient opens a list titled 当前菜谱需要<名> instead (realtest 2026-12-20).
TITLE_WORDS = ("需放入", "菜谱需要")
BACK_HUD = (1222, 40)  # the arrow at the top right
# Icon sizes tried, px at 1280x720. Measured on a recorded slot list (2026-12-19): a list stack
# draws its icon about 52 px across, a slot on the cooking screen about 58 (the best match of the
# real 草鱼 and 罗非鱼 slots: 57 to 59, where 56 scored 0.04 to 0.08 lower).
SLOT_ICON_SIZES = (44, 50, 54, 58)
SLOT_ICON_CROP = 36  # half the square around a slot's centre that holds its icon
SLOT_ICON_MIN = 0.55  # least shape score of a sure name
SLOT_ICON_MARGIN = 0.08  # its lead in shape over every other candidate
# A list stack in use: its badge hides the upper part of the icon, its number a corner (left, top, right,
# bottom from the centre, with 2 px around). Matched whole it reads as another ingredient of that shape.
BADGED_ICON_SIZES = (50, 54)
BADGED_ICON_CROP = 30
BADGED_ICON_COVERS = ((-24, -30, 28, -11), (8, 9, 28, 23))
# Several ingredients share one picture in other colours (青鱼 and 草鱼, the 狗鱼, many flowers).
# The shape score subtracts each channel's mean, so it hardly tells them apart: at the real slot
# size 青鱼 led 草鱼 by 0.05, or 草鱼 came out first. Candidates within ``SLOT_ICON_MARGIN`` of the
# best are told apart by the mean colour inside the icon (CIELAB, OpenCV's 8-bit scale): the right
# one measured 6 to 9 from its atlas picture on recorded slots, its twin 29 to 36. The winner must
# be within ``TWIN_COLOUR_MAX`` of its own and ``TWIN_COLOUR_GAP`` nearer than every such rival.
TWIN_COLOUR_MAX = 16.0
TWIN_COLOUR_GAP = 12.0
SLOT_COUNT_BOX = (-8, 14, 52, 22)  # "placed/portions" under a slot icon, from its centre
# Enlarged this much, the second when the first does not read whole: beside some icons 5/5 reads as 5.
SLOT_COUNT_ZOOMS = (2.0, 3.0)
# What shows of the icon above that text (left, top, right, bottom from the centre), and the mean change
# there between two pictures up to which the slot still shows the same ingredient: more than a picture's own
# noise, less than between any two that one slot can take.
SLOT_ICON_BOX = (-24, -26, 24, 12)
SAME_ICON = 3.0
# An empty slot is a plain disc with the category's outline and no count: dark, or in the quality's colour
# when the slot takes one quality only. The outline and the swap mark over its upper right take a share of
# its box (``EMPTY_SLOT_FILL``: what is left in that colour).
EMPTY_SLOT_RADIUS = 25
EMPTY_SLOT_DARK = 0.5
EMPTY_SLOT_SIZE = 64
EMPTY_SLOT_COLOURS = ((53, 65, 77), *SWATCHES)
EMPTY_SLOT_COLOUR_RANGE = 20
EMPTY_SLOT_FILL = 0.55
# Shares of the disc: at least this much in the colour, at most this much neither that nor the pale outline.
# An ingredient drawn on its own colour leaves more than that.
EMPTY_SLOT_PLAIN = 0.7
EMPTY_SLOT_REST = 0.08
DETAIL_STARS_AREA = (403, 91, 466, 139)  # stars at the top left of the card
# The name on the card counts when it reads as the one looked for, however unsure: some, such as 鲑鱼, never
# score high there. Another ingredient's name has to be a clear reading.
CARD_NAME_MIN = 0.3
CARD_OTHER_MIN = 0.9
POPUP_AREA = (520, 90, 760, 700)  # where the "− n +" bar opens, right of the list
POPUP_SPAN = 221  # from its "−" to its "+"
STEP_DELAY = 0.18
# The bar's "+" is clicked in runs (``press``), this far apart: the stable edition's pace for the
# batch "+" on the cooking screen (it has no slot list of its own).
PLUS_INTERVAL = REPEAT_INTERVAL


@dataclass(frozen=True)
class SlotIcon:
    """``slot_icon``'s answer: the name, its shape score and ``margin``, that score less the best
    other candidate's. When other candidates came within ``SLOT_ICON_MARGIN`` in shape (pictures
    that differ only in colour), the name is the one whose colour is nearest, even when it was not
    first in shape (``margin`` is then below the rule, or negative): ``colour`` is its distance and
    ``colour_gap`` how much nearer it is than every other candidate within the margin of its shape
    score. ``sure`` then goes by colour; otherwise by the shape lead."""

    name: str | None
    score: float
    margin: float
    colour: float | None = None
    colour_gap: float | None = None
    ranking: tuple[tuple[str, float], ...] = ()  # the best few candidates by shape, for failure records

    @property
    def sure(self) -> bool:
        if self.name is None or self.score < SLOT_ICON_MIN:
            return False
        if self.colour_gap is None or self.colour is None:
            return self.margin >= SLOT_ICON_MARGIN
        return self.colour <= TWIN_COLOUR_MAX and self.colour_gap >= TWIN_COLOUR_GAP

    def record(self) -> dict[str, object]:
        """What a failure record keeps of this answer."""
        return {"seen": self.name, "score": round(self.score, 3), "margin": round(self.margin, 3),
                "colour": None if self.colour is None else round(self.colour, 1),
                "colour_gap": None if self.colour_gap is None else round(self.colour_gap, 1),
                "sure": self.sure, "ranking": [(name, round(score, 3)) for name, score in self.ranking]}


@dataclass(frozen=True)
class _Template:
    image: Frame  # BGR
    mask: Frame
    lab: Frame  # mean CIELAB colour inside the mask


@dataclass(frozen=True)
class _Placed:
    """One candidate's best shape match in a slot crop."""

    name: str
    score: float
    template: _Template | None = None
    at: tuple[int, int] = (0, 0)


NOTHING = SlotIcon(None, 0.0, 0.0)  # of an empty slot


@dataclass(frozen=True)
class ListCell:
    name: str | None
    rank: int  # background colour: 0 white, 1 blue, 2 purple, 3 gold
    center: tuple[int, int]  # frame coordinates
    stars: int = 0
    count: int | None = None  # units owned, the number at the lower right (read when asked)


@dataclass(frozen=True)
class PopupBar:
    minus: tuple[int, int]
    plus: tuple[int, int]
    count: int | None


def _bubble_count(
    ops: BasicOps,
    frame: Frame,
    box: tuple[int, int, int, int],
    scales: tuple[float, float] = (1.0, 1.0),
) -> int | None:
    """The number in a yellow bubble inside ``box`` (x0, y0, x1, y1)."""
    sx = max(0.4, float(scales[0]))
    sy = max(0.5, float(scales[1]))
    x0, y0, x1, y1 = box
    bx0, by0 = max(0, x0), max(0, y0)
    band = frame[by0:y1, bx0:x1]
    if band.size == 0:
        return None
    hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
    yellow = ((hsv[..., 0] >= 15) & (hsv[..., 0] <= 35) & (hsv[..., 1] >= 90) & (hsv[..., 2] >= 170)).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(yellow)
    min_area = round(100 * sx * sy)
    max_w = round(90 * sx)
    max_h = round(60 * sy)
    in_x, in_y = round(6 * sx), round(2 * sy)
    out_x, out_y = round(4 * sx), round(2 * sy)
    min_roi_w, min_roi_h = max(4, round(8 * sx)), max(4, round(8 * sy))
    trim_h = round(9 * sy)
    width_scale = sy / sx
    for index in sorted(range(1, count), key=lambda i: -stats[i, cv2.CC_STAT_AREA])[:2]:
        bx, by, bw, bh, area = (int(v) for v in stats[index])
        if area < min_area or bw > max_w or bh > max_h:
            continue
        for roi in (
            (bx0 + bx + in_x, by0 + by + in_y, max(min_roi_w, bw - 2 * in_x), max(min_roi_h, bh - trim_h)),
            (bx0 + bx - out_x, by0 + by - out_y, bw + 2 * out_x, bh + 2 * out_y),
        ):
            for hit in ops.read(frame, roi, zoom=2.0, width_scale=width_scale, min_score=0.3):
                digits = "".join(ch for ch in unicodedata.normalize("NFKC", hit.text) if ch.isdecimal())
                if digits and 1 <= int(digits) <= 99:
                    return int(digits)
    return None


def _mean_lab(image: Frame, mask: Frame) -> Frame:
    inside = mask > 0
    if not inside.any():
        return np.zeros(3, np.float32)
    return cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_BGR2LAB)[inside].astype(np.float32).mean(axis=0)


def _colour_distance(crop: Frame, placed: _Placed) -> float:
    """How far the mean colour inside a candidate's icon, where it matched best, is from its own."""
    template = placed.template
    if template is None:
        return float("inf")
    x, y = placed.at
    h, w = template.mask.shape
    region = crop[y:y + h, x:x + w]
    if region.shape[:2] != (h, w):
        return float("inf")
    return float(np.linalg.norm(_mean_lab(region, template.mask) - template.lab))


GREYED_STD = 25.0  # brightness spread over a stack's icon below this: greyed out (vivid icons show 50 and up)


def _greyed(panel: Frame, center: tuple[int, int]) -> bool:
    """A stack the list greys out (the slot does not take it): its icon is washed out to nearly
    flat brightness."""
    x, y = center
    area = panel[max(0, y - 22):y + 18, max(0, x - 22):x + 22]
    if area.size == 0:
        return True
    return float(cv2.cvtColor(area, cv2.COLOR_BGR2HSV)[..., 2].std()) < GREYED_STD


# A list that has not drawn its stacks yet shows less spread than this anywhere, one of greyed stacks more.
BLANK_STD = 6.0
SPREAD_WINDOW = (44, 40)  # the part of a stack's icon ``_greyed`` looks at


def _spread(panel: Frame, layout: ListLayout) -> float:
    """The brightness spread at the most vivid spot of the list, whether or not a ring is found there."""
    width, height = SPREAD_WINDOW
    (top, bottom), left = layout.view, COLUMN_X[0] - width // 2
    value = panel[top:bottom, left:COLUMN_X[-1] + width // 2, :3].max(axis=2).astype(np.float32)
    mean, square = cv2.blur(value, SPREAD_WINDOW), cv2.blur(value * value, SPREAD_WINDOW)
    columns = [x - left for x in COLUMN_X]
    variance = (square - mean * mean)[height // 2:-(height // 2), columns]
    return float(np.sqrt(max(0.0, float(variance.max()))))


def _ring_rank(panel: Frame, center: tuple[int, int]) -> int:
    """The background rank of a stack whose ring the search missed (the picked one's ring is
    bright): the swatch most pixels around its edge match, white (0) when none does."""
    x, y = center
    yy, xx = np.ogrid[-31:32, -31:32]
    ring = (xx * xx + yy * yy >= 22 * 22) & (xx * xx + yy * yy <= 30 * 30)
    area = panel[y - 31:y + 32, x - 31:x + 32]
    if area.shape[:2] != ring.shape:
        return 0
    pixels = area[ring].astype(np.int16)
    shares = [float((np.abs(pixels - np.array(color, np.int16)).max(axis=1) <= 20).mean()) for color in SWATCHES]
    best = int(np.argmax(shares))
    return best if shares[best] >= 0.15 else 0


class IngredientPicker:
    """L2 for one slot's picker. Holds only an L1 ``BasicOps`` and the ingredient pictures, which
    are shared read-only across callbacks (``cooking.ingredient_pictures``)."""

    def __init__(self, ops: BasicOps, inventory: IngredientListVision, pictures: IngredientPictures):
        self._ops = ops
        self.task: Task = ops
        self._inventory = inventory
        self._atlas = pictures.atlas
        self._icons = pictures.by_name
        self._scaled: dict[tuple[str, float, float, bool], list[_Template]] = {}

    @property
    def stack_list(self) -> StackList:
        """The list that is open, for the walk through it."""
        return self._inventory.stack_list

    @property
    def _list(self) -> ListLayout:
        """Where the list sits now (the inventory vision's ``layout``; a slot's without one)."""
        return self._inventory.layout if self._inventory is not None else SLOT_LIST

    def names(self) -> tuple[str, ...]:
        """Every ingredient there is a picture of, for a slot whose candidates are not known."""
        return tuple(self._icons)

    # ── detections ──────────────────────────────────────────────────────
    def is_open(self, observation: Observation) -> bool:
        sx, sy = observation.scales
        x, y, w, h = TITLE_ROI
        roi = (round(x * sx), round(y * sy), round(w * sx), round(h * sy))
        return any(word in text_key(hit.text) for hit in self._ops.read(observation.frame, roi, min_score=0.5)
                   for word in TITLE_WORDS)

    def _templates(self, name: str, scales: tuple[float, float], badged: bool = False) -> list[_Template]:
        sx, sy = scales
        key = (name, round(sx, 3), round(sy, 3), badged)
        if key not in self._scaled:
            icon = self._icons[name]
            templates: list[_Template] = []
            for size in BADGED_ICON_SIZES if badged else SLOT_ICON_SIZES:
                small = cv2.resize(icon, (max(8, round(size * sx)), max(8, round(size * sy))), interpolation=cv2.INTER_AREA)
                image = np.ascontiguousarray(small[..., :3])
                mask = ((small[..., 3] > 128) * 255).astype(np.uint8)
                middle_y, middle_x = mask.shape[0] // 2, mask.shape[1] // 2
                for left, top, right, bottom in BADGED_ICON_COVERS if badged else ():
                    mask[max(0, middle_y + round(top * sy)):middle_y + round(bottom * sy),
                         max(0, middle_x + round(left * sx)):middle_x + round(right * sx)] = 0
                templates.append(_Template(image, mask, _mean_lab(image, mask)))
            self._scaled[key] = templates
        return self._scaled[key]

    def slot_icon(self, observation: Observation, center: tuple[int, int], candidates: Collection[str]) -> SlotIcon:
        """Which of ``candidates`` the slot (or the list stack) at ``center`` shows, from its icon.

        A masked match of the whole icon. Candidates that come within ``SLOT_ICON_MARGIN`` of the
        best in shape are told apart by colour (``SlotIcon``)."""
        return self._icon(observation, center, candidates)

    def badged_icon(self, observation: Observation, center: tuple[int, int], candidates: Collection[str]) -> SlotIcon:
        """``slot_icon`` for a list stack in use, from the part of the icon its badge leaves free."""
        return self._icon(observation, center, candidates, badged=True)

    def _icon(self, observation: Observation, center: tuple[int, int], candidates: Collection[str],
              badged: bool = False) -> SlotIcon:
        sx, sy = observation.scales
        cx, cy = center
        half = BADGED_ICON_CROP if badged else SLOT_ICON_CROP
        rx, ry = round(half * sx), round(half * sy)
        crop = observation.frame[max(0, cy - ry):cy + ry, max(0, cx - rx):cx + rx]
        found: list[_Placed] = []
        for name in candidates:
            if name not in self._icons:
                continue
            best = _Placed(name, -1.0)
            for template in self._templates(name, observation.scales, badged):
                if template.image.shape[0] > crop.shape[0] or template.image.shape[1] > crop.shape[1]:
                    continue
                result = cv2.matchTemplate(crop, template.image, cv2.TM_CCOEFF_NORMED, mask=template.mask)
                result[~np.isfinite(result)] = -1.0
                _, score, _, at = cv2.minMaxLoc(result)
                if score > best.score:
                    best = _Placed(name, float(score), template, (int(at[0]), int(at[1])))
            found.append(best)
        if not found:
            return SlotIcon(None, 0.0, 0.0)
        found.sort(key=lambda placed: placed.score, reverse=True)
        top = found[0]
        ranking = tuple((placed.name, placed.score) for placed in found[:4])
        runner_up = found[1].score if len(found) > 1 else 0.0
        contenders = [placed for placed in found if placed.score >= top.score - SLOT_ICON_MARGIN]
        if len(contenders) < 2:
            return SlotIcon(top.name, top.score, top.score - runner_up, ranking=ranking)
        colours = {placed.name: _colour_distance(crop, placed) for placed in contenders}
        winner = min(contenders, key=lambda placed: colours[placed.name])
        # Every other candidate within the margin of the winner's shape must be farther in colour.
        rivals = [placed for placed in found if placed is not winner and placed.score > winner.score - SLOT_ICON_MARGIN]
        nearest = min((colours[placed.name] if placed.name in colours else _colour_distance(crop, placed)
                       for placed in rivals), default=float("inf"))
        others = max(placed.score for placed in found if placed is not winner)
        return SlotIcon(winner.name, winner.score, winner.score - others, colours[winner.name],
                        nearest - colours[winner.name], ranking)

    def same_icon(self, before: Observation, after: Observation, center: tuple[int, int]) -> bool:
        """The slot at ``center`` surely shows one ingredient on both pictures. Much quicker than naming
        it (``slot_icon``), which tries every candidate."""
        (x, y), (sx, sy) = center, after.scales
        left, top, right, bottom = SLOT_ICON_BOX
        area = slice(max(0, y + round(top * sy)), y + round(bottom * sy)), slice(x + round(left * sx), x + round(right * sx))
        return float(cv2.absdiff(before.frame[area], after.frame[area]).mean()) <= SAME_ICON

    def slot_counts(self, observation: Observation, center: tuple[int, int]) -> tuple[int, int] | None:
        """``placed/portions`` under a slot's icon."""
        dx, dy, w, h = SLOT_COUNT_BOX
        roi = (center[0] + dx, center[1] + dy, w, h)
        for zoom in SLOT_COUNT_ZOOMS:
            for hit in self._ops.read(observation.frame, roi, zoom=zoom, min_score=0.3):
                text = unicodedata.normalize("NFKC", hit.text).replace(" ", "")
                parts = text.split("/")
                if len(parts) == 2 and all(part.isdecimal() for part in parts):
                    return int(parts[0]), int(parts[1])
        return None

    def slot_empty(self, observation: Observation, center: tuple[int, int]) -> bool:
        """The slot holds nothing: its disc is plain (only the category's outline) and has no count."""
        sx, sy = observation.scales
        rx, ry = round(EMPTY_SLOT_RADIUS * sx), round(EMPTY_SLOT_RADIUS * sy)
        cx, cy = center
        disc = observation.frame[max(0, cy - ry):cy + ry, max(0, cx - rx):cx + rx]
        if disc.size == 0:
            return False
        value = cv2.cvtColor(disc, cv2.COLOR_BGR2HSV)[..., 2]
        if float((value < 80).mean()) >= EMPTY_SLOT_DARK:
            return True
        yy, xx = np.ogrid[:disc.shape[0], :disc.shape[1]]
        inside = disc[((xx - rx) / rx) ** 2 + ((yy - ry) / ry) ** 2 <= 1].astype(np.int16)
        outline = (inside.min(axis=1) >= 170) & (inside.max(axis=1) >= 220)
        for colour in EMPTY_SLOT_COLOURS:
            plain = np.abs(inside - np.array(colour)).max(axis=1) <= EMPTY_SLOT_COLOUR_RANGE
            if plain.mean() >= EMPTY_SLOT_PLAIN and (plain | outline).mean() >= 1 - EMPTY_SLOT_REST:
                return True
        return False

    def empty_slots(self, observation: Observation, found: Collection[tuple[int, int]] = ()) -> list[tuple[int, int]]:
        """Centres of the slots that hold nothing, besides those ``found``. The stove looks for slots by
        the cream edge a filled one has, and so has an empty one only while its list is open."""
        sx, sy = observation.scales
        width, height = round(EMPTY_SLOT_SIZE * sx), round(EMPTY_SLOT_SIZE * sy)
        left, top = hud_x(SLOT_CENTER_X_CANDIDATES[0], sx) - width, SLOT_SCAN_Y_MIN - height
        column = observation.frame[top:SLOT_SCAN_Y_MAX + height, left:left + 2 * width]
        if column.size == 0:
            return []
        centres = []
        for colour in np.array(EMPTY_SLOT_COLOURS):
            plain = cv2.inRange(column, colour - EMPTY_SLOT_COLOUR_RANGE, colour + EMPTY_SLOT_COLOUR_RANGE)
            centres += [(left + x + w // 2, top + y + h // 2)
                        for x, y, w, h, area in cv2.connectedComponentsWithStats(plain)[2][1:].tolist()
                        if abs(w - width) <= 6 and abs(h - height) <= 6 and abs(x + w // 2 - width) <= 6
                        and area >= EMPTY_SLOT_FILL * w * h]
        return [(x, y) for x, y in centres if all(abs(y - other) > height // 2 for _, other in found)
                and self.slot_empty(observation, (x, y))]

    def cells(self, observation: Observation, names: Collection[str],
              candidates: Collection[str] = (), *, counts: bool = False) -> list[ListCell]:
        """Stacks in view, named only when they are one of ``names`` (cheaper than a full read).

        A stack the list reading does not name (a badge over its icon when it is in use, or an
        icon the list atlas misses) is named by matching the icon against ``candidates`` (the
        names the slot accepts) instead. Realtest 2026-12-19: a 青鱼 stack named through its
        badge in the survey was not found again once its units were taken out. A greyed-out stack
        (one the slot does not take) is never named that way: matched against a single candidate,
        a greyed 菠萝 read as 苹果 (realtest 2026-12-20).

        The stack the game shows as picked wears a bright ring the ring search misses; it is
        taken from its badge instead (realtest 2026-12-20: 苹果 in a slot that takes it alone).
        A badge over a stack the list edge cuts adds nothing: its count is cut too."""
        panel = observation.panel()
        layout = self._list
        every = cell_centers(panel, layout)
        rings = [ring for ring in every if not ring[2]]
        in_use = self._badged(panel)
        for center in in_use:
            if any(abs(center[0] - x) <= 14 and abs(center[1] - y) <= 14 for _, (x, y), _ in every):
                continue  # its ring was found, whole or cut
            if center[1] - RING_RADIUS < layout.view[0] or center[1] + RING_RADIUS > layout.view[1]:
                continue  # the list edge cuts it
            rings.append((_ring_rank(panel, center), center, None))
        found = []
        for rank, center, _ in rings:
            name = identify(panel, self._atlas, center, rank)
            point = observation.panel_point(*center)
            if name is None and candidates and not _greyed(panel, center):
                badged = any(abs(center[0] - x) <= 14 and abs(center[1] - y) <= 14 for x, y in in_use)
                guess = (self.badged_icon if badged else self.slot_icon)(observation, point, candidates)
                name = guess.name if guess.sure else None
            if name not in names:
                found.append(ListCell(None, rank, point))
                continue
            count = self._inventory.count_at(panel, center, observation.scales[0]) if counts else None
            found.append(ListCell(name, rank, point, stack_stars(panel, center), count))
        return found

    def _badged(self, panel: Frame) -> list[tuple[int, int]]:
        """The centres of the stacks in use (under a minus badge), in panel coordinates."""
        return [stack for _, stack in badges(panel, self._list)]

    def badges(self, observation: Observation) -> list[tuple[tuple[int, int], tuple[int, int]]]:
        """(minus button, its stack's centre) for every stack in use, in frame coordinates."""
        return [(observation.panel_point(*minus), observation.panel_point(*stack))
                for minus, stack in badges(observation.panel(), self._list)]

    def badge_count(self, observation: Observation, minus: tuple[int, int]) -> int | None:
        """Total units taken from this stack across all slots, left of its orange minus."""
        x, y = minus
        sx, sy = observation.scales
        roi = (x - round(35 * sx), y - round(11 * sy), round(25 * sx), round(22 * sy))
        hits = self._ops.read(observation.frame, roi, zoom=3.0, min_score=0.75)
        digits = [unicodedata.normalize("NFKC", hit.text).strip() for hit in hits]
        if len(digits) == 1 and digits[0].isdecimal() and 1 <= len(digits[0]) <= 2:
            return int(digits[0]) or None
        return None

    def uncover_badge(self, observation: Observation) -> None:
        """Move the cursor from the last minus button to the list header, without clicking."""
        if self._ops.can_move:
            self._ops.move(*observation.panel_point(*TITLE_ROI[:2]), basis=observation)

    def detail_stars(self, observation: Observation, name: str, candidates: Sequence[str]) -> int | None:
        """Read the star marks beside the ingredient picture, only on the named detail card. None when
        the card or its stars cannot be told; raises when it surely is another candidate's."""
        x, y = observation.panel_point(*DETAIL_NAME_AREA[:2])
        right, bottom = observation.panel_point(*DETAIL_NAME_AREA[2:])
        sx, sy = observation.scales
        hits = self._ops.read(observation.frame, (x, y, right - x, bottom - y), zoom=2.0,
                              width_scale=sy / sx, min_score=CARD_NAME_MIN)
        labels = {text_key(hit.text).translate(MISREAD): hit.score for hit in hits}
        if text_key(name).translate(MISREAD) not in labels:
            actual = next((candidate for candidate in candidates
                           if labels.get(text_key(candidate).translate(MISREAD), 0.0) >= CARD_OTHER_MIN), None)
            if actual is None:
                return None
            raise DetectionFailed(f"详情显示「{actual}」，与所选「{name}」不符")
        x, y = observation.panel_point(*DETAIL_STARS_AREA[:2])
        right, bottom = observation.panel_point(*DETAIL_STARS_AREA[2:])
        corner = observation.frame[y:bottom, x:right]
        if corner.size == 0:
            return None
        x0, y0, x1, y1 = DETAIL_STARS_AREA
        patch = cv2.resize(corner, (x1 - x0, y1 - y0))
        bright = star_mask(patch, detail=True)
        # The cream paper also passes the star colour mask. Separate its highlight
        # level from the brighter stars before measuring connected components.
        light = np.minimum(patch[..., 1], patch[..., 2])
        bright[light <= np.percentile(light, 60) + 3] = 0
        stats = cv2.connectedComponentsWithStats(bright)[2]
        marks = sum(3 <= w <= 12 and 3 <= h <= 12 and abs(w - h) <= 4 and 12 <= area <= 95
                    for _, _, w, h, area in stats[1:])
        return int(marks) if 1 <= marks <= 3 else None

    def check_ingredient(self, observation: Observation, name: str, stars: int, candidates: Sequence[str]) -> bool:
        marks = self.detail_stars(observation, name, candidates)
        if marks is not None and marks != stars:
            raise DetectionFailed(f"放料后「{name}」详情显示 {marks}★，与列表的 {stars}★ 不符")
        return marks == stars

    def popup(self, observation: Observation) -> PopupBar | None:
        """The ``− n +`` bar of the stack just clicked: its "+" is a white cross on a dark disc."""
        frame = observation.frame
        if frame.size == 0:
            return None
        sx = max(0.4, float(observation.scales[0]))
        sy = max(0.5, float(observation.scales[1]))
        x0, y0, x1, y1 = POPUP_AREA
        scaled = sx != 1.0 or sy != 1.0
        if not scaled:
            area = frame[y0:y1, x0:x1]
        else:
            fx0, fx1 = round(x0 * sx), round(x1 * sx)
            fy0, fy1 = round(360 + (y0 - 360) * sy), round(360 + (y1 - 360) * sy)
            if frame[max(0, fy0):fy1, max(0, fx0):fx1].size == 0:
                return None
            # Restore POPUP_AREA to reference geometry the same way Observation.panel() does.
            area_to_frame = np.array(
                [[sx, 0.0, x0 * sx], [0.0, sy, 360.0 + (y0 - 360.0) * sy]],
                dtype=np.float32,
            )
            area = cv2.warpAffine(
                frame,
                area_to_frame,
                (x1 - x0, y1 - y0),
                flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_REPLICATE,
            )
        if area.size == 0:
            return None
        hsv = cv2.cvtColor(area, cv2.COLOR_BGR2HSV)
        white = ((hsv[..., 1] <= 60) & (hsv[..., 2] >= 225)).astype(np.uint8)
        count, _, stats, centroids = cv2.connectedComponentsWithStats(white)
        ring_x = max(1, round(16 * sx))
        ring_y = max(1, round(16 * sy))
        pad_x = round(10 * sx)
        bubble_top = round(46 * sy)
        bubble_bottom = round(6 * sy)
        for index in range(1, count):
            bx, by, bw, bh, area_px = (int(v) for v in stats[index])
            if not (12 <= bw <= 26 and 12 <= bh <= 26 and abs(bw - bh) <= 5):
                continue
            fill = area_px / float(bw * bh)
            if not 0.3 <= fill <= 0.62:
                continue
            # A cross: its centre row and column are bright, its corners are not.
            patch = white[by:by + bh, bx:bx + bw]
            if patch[bh // 2, :].mean() < 0.7 or patch[:, bw // 2].mean() < 0.7 or patch[:3, :3].mean() > 0.3:
                continue
            if not scaled:
                px, py = x0 + int(centroids[index][0]), y0 + int(centroids[index][1])
            else:
                px, py = observation.panel_point(x0 + float(centroids[index][0]), y0 + float(centroids[index][1]))
            # The disc around it is dark.
            ring = frame[max(0, py - ring_y):py + ring_y + 1, max(0, px - ring_x):px + ring_x + 1]
            if ring.size == 0 or float(np.median(cv2.cvtColor(ring, cv2.COLOR_BGR2HSV)[..., 2])) > 160:
                continue
            minus = (px - round(POPUP_SPAN * sx), py)
            bubble = _bubble_count(
                self._ops,
                frame,
                (minus[0] - pad_x, py - bubble_top, px - pad_x, py - bubble_bottom),
                scales=(sx, sy),
            )
            return PopupBar(minus, (px, py), bubble)
        return None

    # ── commands ────────────────────────────────────────────────────────
    def diagnostic(self, reason: str, observation: Observation, details: dict[str, object]) -> None:
        self._ops.diagnostic("cooking_picker", reason, observation, dict(details))

    def click(self, observation: Observation, point: tuple[int, int], *, delay: float = STEP_DELAY) -> Command:
        """Click ``point``, decided on ``observation``. Stale: nothing was sent; look again."""
        return self._ops.click(*point, post_delay=delay, basis=observation)

    def press(self, observation: Observation, point: tuple[int, int], times: int, *,
              interval: float = PLUS_INTERVAL) -> Command:
        """Click ``point`` (the bar's "+") ``times`` times in one run, decided on ``observation``
        (``BasicOps.click_repeat``). Stale: nothing was sent; look again. Uncertain: some may have
        landed; read the slot before deciding again."""
        return self._ops.click_repeat(*point, times=times, interval=interval, basis=observation)

    def click_found(self, observation: Observation, locate: Callable[[Observation], tuple[int, int] | None], *,
                    delay: float = STEP_DELAY) -> tuple[Command, tuple[int, int] | None]:
        """Click where ``locate`` finds the target, aiming again on a new picture when stale (``aim``)."""
        return aim(self._ops, observation, locate, delay=delay, action="点选食材")

    def back(self, observation: Observation, *, retry: bool = False) -> Command:
        """Leave the list through its back arrow, aimed from ``observation`` (again from a new
        picture when stale)."""
        def arrow(seen: Observation) -> tuple[int, int] | None:
            # The same corner exits the stove once the picker has closed.
            if seen is not observation and not self.is_open(seen):
                return None
            return hud_x(BACK_HUD[0], seen.scales[0]), round(BACK_HUD[1] * seen.scales[1])

        if retry:
            # A floating window may cover the arrow. The caller has confirmed
            # the picker title again after waiting for the first click to settle.
            if not self._ops.is_current(observation):
                return STALE
            return self._ops.press(VK_ESCAPE, post_delay=0.25)
        return aim(self._ops, observation, arrow, delay=0.5, action="关闭食材列表")[0]

    def past_all(self, observation: Observation, tab: int) -> bool:
        """The page shows stacks, but the slot takes none of them, nor any that comes after: a category's ``tab`` has those that it takes
        first and the others, greyed out, after them. How 全部 (0) sorts them is not known."""
        return (tab != 0 and self.stack_list.thumb(observation) is not None
                and BLANK_STD <= _spread(observation.panel(), self._list) < GREYED_STD)

    def show_tab(self, tab: int) -> bool:
        """Switch the list to tab ``tab`` (``INVENTORY_TABS`` index, 0 is 全部). The list opens on
        the tab used last; an ingredient's own tab is much shorter to walk than 全部."""
        try:
            self._inventory.select_category(tab, INVENTORY_TABS[tab][0])
        except DetectionFailed:
            return False
        return True


def slot_names(recipe_slots: Sequence[Sequence[str]], index: int) -> list[str]:
    return list(dict.fromkeys(recipe_slots[index])) if 0 <= index < len(recipe_slots) else []

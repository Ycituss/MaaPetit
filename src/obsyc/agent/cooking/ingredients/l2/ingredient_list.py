"""L2 for the ingredient list of the cooking screens: reading its stacks, and the closed-loop actions on them. Where
things are in it is in ``ingredient_grid``, how it is turned in ``stack_list``.

Ported from the stable edition at e13f8338:

- ``recipe_explore``: ``tab_position``, ``select_inventory_tab``, ``visible_count``.

Star and digit checks are the pure functions of ``ingredients`` (``stack_stars``, ``quantity_has_digit``,
``stack_count``).

Every input here is aimed from an observation and names it (``basis``). When L1 refuses one as
stale, the action looks again and decides from the new picture (``StaleBudget``).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import cast

import cv2
import numpy as np

from obsyc.agent.cooking.catalog import INVENTORY_TABS
from obsyc.agent.cooking.ingredient_pictures import IngredientPictures
from obsyc.agent.cooking.ingredients.l2.stack_list import StackList
from obsyc.agent.cooking.screen.l2.cooking_page import CookingPages
from obsyc.agent.cooking.vision.ingredient_grid import (
    DETAIL_NAME_AREA,
    FREE_LIST,
    GIANT_WORDS,
    LIST_BACKGROUND,
    RING_RADIUS,
    ListLayout,
    badges,
    cell_centers,
    identify,
)
from obsyc.agent.cooking.vision.ingredients import (
    SWATCHES,
    category_index,
    color_mask,
    quantity_has_digit,
    quantity_ink_end,
    stack_count,
    stack_stars,
)
from obsyc.agent.diagnostics import diagnostic_image
from obsyc.agent.img_types import Frame
from obsyc.agent.layers.l1 import BasicOps, Observation
from obsyc.agent.layers.l1.ops import text_key
from obsyc.agent.layers.l2.closed_loop import DetectionFailed, StaleBudget
from obsyc.agent.layers.task import Task
from obsyc.agent.shared.item_cell import shown_count
from obsyc.agent.task_control import TaskStopped

STRIP_STEP = 65  # from one category of the strip to the next
STRIP_REACH = 10  # how far past the strip's edges a selected box may reach
STRIP_ARROW_MARGIN, STRIP_EDGE_MARGIN = 20, 12  # a category this near an arrow, or the strip's plain edge, is out of view
ALL_CATEGORY = "全部"

CARD_LOOKS = 10  # at a stack just clicked, for its badge and its card
TAKE_OUT_TRIES = 3
SAME_STACK = 12  # mean change up to which a spot still shows the stack it showed before
SAME_CENTRE = 20  # px between a stack's centre and the one its badge tells; the next stack is 68 away
# Rare characters of ingredient names, as OCR reads them on the card (女神鸟尾蛤, 彩石鳑鲏, 玫瑰鿕).
MISREAD = str.maketrans("乌螃皱", "鸟鳑鲏", "鿕θ")


class TrayNotEmpty(DetectionFailed):
    """A stack this tool selected may still be in the tray."""


@dataclass(frozen=True)
class Cell:
    rank: int  # background colour, an index into RANK_COLOURS
    name: str | None  # ingredient name, None when the icon was not recognised
    stars: int  # 0 when the stack has no star marks
    count: int | None  # None when the number could not be confirmed
    center: tuple[int, int]
    clipped: str | None = None  # "top" or "bottom" when the list edge cuts the stack
    # The stack (80x80, centre at 40,40) when its icon or count was not read; for logs and a second read.
    image: Frame | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class PageCells:
    cells: tuple[Cell, ...]
    selected: int  # stacks already moved to the tray (orange minus badge)


def strip_icons(panel: Frame, layout: ListLayout = FREE_LIST) -> list[int]:
    """Centres of the category icons drawn on the strip, top to bottom.

    Every icon stands out from the cream list background; a run of such rows at least 12 px tall
    is one icon. The 探索菜肴 page of 2026-12-20 16:21 showed seven of the eight categories
    (水果类 to 其他, 全部 scrolled out above) at 222, 286, ... 610 and no arrows."""
    strip_top, strip_bottom, _ = layout.strip
    top = max(0, strip_top - 40)
    band = panel[top:strip_bottom, 45:85].astype(np.int16)
    differs = np.abs(band - np.array(LIST_BACKGROUND, np.int16)).max(axis=2) > 45
    rows = (differs.sum(axis=1) > 4).tolist() + [False]
    centres: list[int] = []
    start = None
    for y, on in enumerate(rows):
        if on and start is None:
            start = y
        elif not on and start is not None:
            if y - start >= 12:
                centres.append(top + (start + y - 1) // 2)
            start = None
    return centres


def strip_position(panel: Frame, current: int | None, target: int,
                   layout: ListLayout = FREE_LIST) -> tuple[int, bool] | None:
    """Return (y, is_arrow) on the category strip, in panel coordinates (``tab_position``, free mode)."""
    strip_top, strip_bottom, strip_first = layout.strip

    def arrow(y: int) -> bool:
        hsv = cv2.cvtColor(panel[y - 8:y + 8, 56:76], cv2.COLOR_BGR2HSV)
        return cv2.countNonZero(color_mask(hsv, (15, 32, 215), (42, 255, 255))) >= 90

    up, down = arrow(strip_top), arrow(strip_bottom)
    first = strip_first
    if up and not down:
        first = strip_bottom - 29 - 7 * STRIP_STEP
    selected = False
    if current is not None:
        # The selected box of a category at the strip's edge reaches a little past it (the
        # 探索菜肴 page draws 水果类 at 222, its box from 198, with the strip from 203).
        top = max(0, strip_top - STRIP_REACH)
        mask = color_mask(panel[top:strip_bottom + STRIP_REACH, 33:95], (0, 30, 55), (75, 94, 123))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if 44 <= w <= 55 and 44 <= h <= 55 and abs(x + w // 2 - 31) <= 4:
                first = top + y + h // 2 - current * STRIP_STEP
                selected = True
                break
    if not selected and not up and not down and current in (0, len(INVENTORY_TABS) - 1):
        # The strip scrolls without arrows and the selected category is out of view. With one
        # category hidden that can only mean the strip sits at its other end: 全部 selected and
        # out of view shows 水果类 at the top, 其他 out of view shows 全部 there.
        icons = strip_icons(panel, layout)
        steps = [b - a for a, b in zip(icons, icons[1:])]
        if len(icons) == len(INVENTORY_TABS) - 1 and all(abs(step - STRIP_STEP) <= 8 for step in steps):
            shown = target - (1 if current == 0 else 0)
            if 0 <= shown < len(icons):
                return icons[shown], False
            # The hidden one: scroll the strip toward it (the caller drags it like an arrow).
            return (strip_top, True) if shown < 0 else (strip_bottom, True)
    y = first + target * STRIP_STEP
    # Out of view: scroll toward it, by its arrow or, on a strip without arrows (the 探索菜肴
    # page), by dragging the strip (the caller drags for both). A category under an arrow cannot
    # be clicked; without one the strip ends at its own edge.
    if y < strip_top + (STRIP_ARROW_MARGIN if up else STRIP_EDGE_MARGIN):
        return strip_top, True
    if y > strip_bottom - (STRIP_ARROW_MARGIN if down else STRIP_EDGE_MARGIN):
        return strip_bottom, True
    return y, False


class RankMatcher:
    """Second look at a stack the strict atlas match left unnamed.

    The cooking list draws a thick dark outline that the atlas icons lack, so pale or busy
    icons (红衫鱼, 罗非鱼, 胡萝卜, the 风铃草 colours) can miss the strict thresholds. Here a
    stack is compared only with the ingredients it can be: the same rarity as its background,
    and, when 万象收藏 was synced, ones the account has collected. The comparison uses the
    icon minus the background, skips the star and count corners, and needs a clear lead
    over the runner-up.
    """

    MIN_SIMILARITY = 0.5
    MIN_LEAD = 0.04
    SIDES = range(50, 68, 2)
    OFFSETS = ((0, 0), (0, 2), (0, -2), (2, 0), (-2, 0), (0, 4))

    def __init__(self, names: Sequence[str], icons: Frame, candidates: Mapping[int, Collection[str]]):
        weight = np.ones((24, 24, 1), np.float32)
        weight[15:, 14:] = 0  # count digits
        weight[:5, :9] = 0  # star marks
        self._weight = weight
        self._ranks: dict[int, tuple[list[str], Frame, Frame]] = {}
        for rank, color in enumerate(SWATCHES):
            allowed = candidates.get(rank, ())
            index = [i for i, name in enumerate(names)
                     if name in allowed and not any(word in name for word in GIANT_WORDS)]
            if len(index) < 2:
                continue  # a lone candidate has no runner-up to lead
            background = np.asarray(color, np.float32)
            rgba = icons[index].astype(np.float32)
            alpha = rgba[..., 3:] / 255
            composite = rgba[..., :3] * alpha + background * (1 - alpha)
            small = np.stack([cv2.resize(icon, (24, 24), interpolation=cv2.INTER_AREA) for icon in composite])
            vectors = ((small - background) * weight).reshape(len(index), -1)
            self._ranks[rank] = ([names[i] for i in index], vectors, np.linalg.norm(vectors, axis=1))

    def identify(self, panel: Frame, center: tuple[int, int], rank: int) -> str | None:
        entry = self._ranks.get(rank)
        if entry is None:
            return None
        names, vectors, norms = entry
        background = np.asarray(SWATCHES[rank], np.float32)
        best = np.full(len(names), -np.inf, np.float32)
        x, y = center
        for side in self.SIDES:
            half = side // 2
            for dx, dy in self.OFFSETS:
                crop = panel[y + dy - half:y + dy + half, x + dx - half:x + dx + half]
                if crop.shape[:2] != (side, side):
                    continue
                sample = cv2.resize(crop.astype(np.float32), (24, 24), interpolation=cv2.INTER_AREA)
                vector = ((sample - background) * self._weight).reshape(-1)
                length = float(np.linalg.norm(vector))
                if length:
                    best = np.maximum(best, vectors @ vector / (norms * length + 1e-6))
        first, second = np.argsort(-best)[:2]
        if best[first] < self.MIN_SIMILARITY or best[first] - best[second] < self.MIN_LEAD:
            return None
        return names[int(first)]


CROP = 40  # half-size of a stack crop


def stack_crop(panel: Frame, center: tuple[int, int]) -> Frame:
    """An 80x80 crop around a stack. Nothing is masked: the list shows no UID, and the scan
    reads the counts from these crops."""
    x, y = center
    image, _ = diagnostic_image(panel, roi=(x - CROP, y - CROP, 2 * CROP, 2 * CROP), full_frame=False)
    return image


class DigitReader:
    """Reads a stack count from digit shapes this scan already read without doubt.

    OCR can fail when a fin or a leg overlaps the count, or read the overlap as a digit. The
    game draws counts at fixed spots: one digit centred 19.5 px right of the ring centre, two
    digits at 14 and 22, all 16.5 px below it. Each digit's look is learned from stacks OCR
    read cleanly in this scan, then compared there. It answers only when all ten digits were
    learned and the match is clear.
    """

    WIDTH, HEIGHT = 10, 14
    CENTER_Y, SINGLE, TENS, UNITS = 16.5, 19.5, 14.0, 22.0
    MIN_SAMPLES, MAX_SAMPLES = 2, 40

    def __init__(self) -> None:
        self._samples: dict[str, list[Frame]] = defaultdict(list)
        self._templates: dict[str, Frame] | None = None

    def _patch(self, gray: Frame, dx: float, dy: float = 0.0) -> Frame:
        return cv2.getRectSubPix(gray, (self.WIDTH, self.HEIGHT), (CROP + dx, CROP + self.CENTER_Y + dy))

    @staticmethod
    def _gray(crop: Frame) -> Frame:
        return cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)

    def learn(self, crop: Frame, count: int) -> None:
        digits = str(count)
        if shown_count(digits) is None:
            return  # no stack shows this number: a misread, not a sample
        gray = self._gray(crop)
        spots = (self.SINGLE,) if len(digits) == 1 else (self.TENS, self.UNITS)
        for digit, spot in zip(digits, spots):
            samples = self._samples[digit]
            if len(samples) < self.MAX_SAMPLES:
                samples.append(self._patch(gray, spot))
                self._templates = None

    def ready(self) -> bool:
        return all(len(self._samples[str(d)]) >= self.MIN_SAMPLES for d in range(10))

    def _best(self, gray: Frame, spot: float) -> tuple[str, float]:
        if self._templates is None:
            self._templates = {d: np.median(np.stack(v), axis=0) for d, v in self._samples.items()}
        best = ("", -1.0)
        for dx in (-1.0, -0.5, 0.0, 0.5, 1.0):
            for dy in (-1.0, 0.0, 1.0):
                patch = self._patch(gray, spot + dx, dy)
                patch = patch - patch.mean()
                norm = float(np.linalg.norm(patch))
                if not norm:
                    continue
                for digit, template in self._templates.items():
                    centred = template - template.mean()
                    score = float((patch * centred).sum() / (norm * np.linalg.norm(centred) + 1e-6))
                    if score > best[1]:
                        best = (digit, score)
        return best

    def read(self, crop: Frame, has_digit: bool | None) -> int | None:
        """The count, 1 for a stack with no digits, or None when unsure.

        A reading the game never draws (a leading zero, a lone 0 or 1) is a misread: None."""
        if not self.ready():
            return None
        gray = self._gray(crop)
        single, single_score = self._best(gray, self.SINGLE)
        tens, tens_score = self._best(gray, self.TENS)
        units, units_score = self._best(gray, self.UNITS)
        if tens_score >= 0.65 and units_score >= 0.65:
            return shown_count(tens + units)
        if single_score >= 0.8 and tens_score < 0.55:
            return shown_count(single)
        # Single items show no number. Only when nothing there looks like a digit.
        if has_digit is not True and single_score < 0.68 and tens_score < 0.5 and units_score < 0.68:
            return 1
        return None


class IngredientListVision:
    """L2 for the cooking screens' ingredient list. Holds an L1 ``BasicOps``, the shared,
    read-only ingredient pictures (``cooking.ingredient_pictures``), and the pages of the screen: those that
    everybody over the same L1 looks at, its own when it is alone."""

    def __init__(self, ops: BasicOps, pictures: IngredientPictures, cooking_pages: CookingPages | None = None):
        self._ops = ops
        self.task: Task = ops
        self.cooking_pages = cooking_pages or CookingPages(ops)
        self.stack_list = StackList(ops, self.cooking_pages)  # the same list, for the walk through it
        self._pictures = pictures
        self._matcher: RankMatcher | None = None
        self._digits = DigitReader()

    @property
    def layout(self) -> ListLayout:
        """Where the list sits: the page that is open draws it there."""
        return self.cooking_pages.list_layout

    def set_candidates(self, candidates: Mapping[int, Collection[str]] | None) -> None:
        """Names a stack of each background rank can be. Enables ``RankMatcher`` for unnamed stacks."""
        pictures = self._pictures
        self._matcher = RankMatcher(pictures.names, pictures.icons, candidates) if candidates is not None else None

    # ── detections ──────────────────────────────────────────────────────
    def observe(self) -> Observation:
        return self._ops.observe()

    def category(self, observation: Observation) -> str:
        hits = self._ops.read(observation.panel(), self.layout.category_roi, zoom=2.0,
                              width_scale=observation.scales[0])
        return next((text_key(hit.text) for hit in hits), "")

    def _count(self, panel: Frame, center: tuple[int, int], width_scale: float) -> tuple[int | None, bool | None, bool]:
        """Stack size, the no-digit check and whether OCR read the number outright.

        A stack with no ink where every count ends is a single item. Check that first: OCR
        can read a crab leg in the count area as a digit.
        """

        texts: list[str] = []

        def read(image: Frame, roi: tuple[int, int, int, int]) -> str:
            hits = self._ops.read(image, roi, zoom=2.0, width_scale=width_scale)
            texts.append(next((text_key(hit.text) for hit in hits), ""))
            return texts[-1]

        has_digit = cast(bool | None, quantity_has_digit(panel, center))
        if has_digit is False:
            return 1, has_digit, False
        count = int(stack_count(panel, center, read, unreadable=-1))
        # A number no stack shows (0, 1, a leading zero, more than MAX_STACK) is a misread.
        cut = False  # OCR gave one digit of two
        if count >= 0 and shown_count(texts[-1]) == count:
            end = quantity_ink_end(panel, center)
            if end is not None and count >= 10 and end <= 22 and count % 10 != 1:
                # The ink ends where a single digit does: what reads as the tens is a leg or a claw.
                x, y = center
                units = shown_count(read(panel, (x + 13, y + 8, 20, 18)))
                return (units if units == count % 10 else None), has_digit, False
            cut = end is not None and count < 10 and end >= 23  # the ink goes on to where two digits end
            if not cut:
                return count, has_digit, True
        if has_digit is None:
            return None, has_digit, False
        # The icon can intrude on the crop. Keep the tens digit and need two crops to agree.
        x, y = center
        first = read(panel, (x + 11, y + 8, 22, 18))
        value = shown_count(first)
        if value is not None and not (cut and value < 10) and first == read(panel, (x + 12, y + 8, 21, 18)):
            return value, has_digit, False
        return None, has_digit, False

    def count_at(self, panel: Frame, center: tuple[int, int], width_scale: float) -> int | None:
        """Units in the stack at ``center`` (panel coordinates), or None when unreadable."""
        count, has_digit, _ = self._count(panel, center, width_scale)
        if count is None:
            count = self.read_count(stack_crop(panel, center))
        return count

    def read_count(self, image: Frame) -> int | None:
        """Second read of a stack OCR could not count, from the digits learned so far (``DigitReader``)."""
        return self._digits.read(image, cast(bool | None, quantity_has_digit(image, (CROP, CROP))))

    def cells(self, observation: Observation) -> PageCells:
        panel = observation.panel()
        selected = len(badges(panel, self.layout))
        cells = []
        for rank, center, clipped in cell_centers(panel, self.layout):
            if self._ops.stopped:
                raise TaskStopped("任务已停止")  # never hand back half a page as if it were whole
            name = identify(panel, self._pictures.atlas, center, rank)
            if name is None and self._matcher is not None and not clipped:
                name = self._matcher.identify(panel, center, rank)
            stars = stack_stars(panel, center)
            count, has_digit, by_ocr = self._count(panel, center, observation.scales[0])
            image = None
            if not clipped and (by_ocr and has_digit or name is None or count is None):
                image = stack_crop(panel, center)
                if by_ocr and has_digit and count is not None:
                    self._digits.learn(image, count)
                    if name is not None:
                        image = None  # read cleanly: nothing to show or reread
            cells.append(Cell(rank, name, stars, count, center, clipped, image))
        return PageCells(tuple(cells), selected)

    def card_name(self, observation: Observation) -> str:
        """The name on the card of the stack just selected, as ``text_key`` gives it; "" without one."""
        (left, top), (right, bottom) = (observation.panel_point(*DETAIL_NAME_AREA[i:i + 2]) for i in (0, 2))
        sx, sy = observation.scales
        hits = self._ops.read(observation.frame, (left, top, right - left, bottom - top), zoom=2.0,
                              width_scale=sy / sx, min_score=0.3)
        return next((key for hit in hits if (key := text_key(hit.text))), "")

    # ── commands and closed-loop actions ───────────────────────────────
    def _check(self) -> None:
        if self._ops.stopped:
            raise TaskStopped("任务已停止")

    def read_card(self, observation: Observation, cell: Cell,
                  names: Collection[str]) -> tuple[str | None, str, Observation]:
        """Select the whole stack ``cell`` of ``observation``, read its name on the card that opens,
        and take it out of the tray again with the minus on it: nothing is used. Nothing may be in
        the tray before.

        Gives the name when two looks running read the same one of ``names``, what was read last
        (``card_name``), and a picture with nothing selected to go on from. The card is this
        stack's when the only minus in the list is the one on it; with a minus anywhere else the
        click went to another stack, and nothing is told about this one. A stack the tool does not
        take gets no minus; its card counts only when it says something else than before the click.
        With a minus, a card that still says the same is looked at for longer: the minus can show
        before the card changes. Raises ``DetectionFailed`` when nothing was clicked, and
        ``TrayNotEmpty`` when the stack may still be in the tray."""
        x, y = cell.center
        around = slice(y - RING_RADIUS, y + RING_RADIUS), slice(x - RING_RADIUS, x + RING_RADIUS)
        picture = observation.panel()[around]
        before = self.card_name(observation)
        looks = StaleBudget(self._ops, "点开食材")
        self._check()
        while self._ops.click(*observation.panel_point(x, y), post_delay=0.2, basis=observation).stale:
            observation = looks.look_again()
            if cv2.absdiff(observation.panel()[around], picture).mean() > SAME_STACK:
                return None, "", observation
            self._check()
        known = {text_key(name).translate(MISREAD): name for name in names}
        selected, astray, name, last = False, False, None, ""
        for _ in range(CARD_LOOKS):
            self._check()
            observation = self._ops.observe()
            text = self.card_name(observation)
            used = [centre for _, centre in badges(observation.panel(), self.layout)]
            selected = selected or bool(used)
            astray = len(used) > 1 or any(max(abs(a - x), abs(b - y)) > SAME_CENTRE for a, b in used)
            if astray:
                break
            name = known.get(text.translate(MISREAD)) if text == last else None
            last = text
            if selected and name is not None and text != before:
                break
            self._ops.wait(0.12)
        if selected:
            try:
                observation = self._empty_tray(observation)
            except DetectionFailed as error:
                raise TrayNotEmpty(f"{error}请手动清空托盘后再扫描。") from error
        if astray:
            self._ops.log("点开时选中的是别的格子，已取出来，这一格不记名字。")
            return None, "", observation
        if not selected and last == before:
            name = None
        return name, last, observation

    def _empty_tray(self, observation: Observation) -> Observation:
        """Click the minus on the list's stacks until two looks running show none."""
        looks = StaleBudget(self._ops, "取出托盘里的食材")
        for _ in range(TAKE_OUT_TRIES):
            found = badges(observation.panel(), self.layout)
            if found:
                self._check()
                while found and self._ops.click(*observation.panel_point(*found[0][0]), post_delay=0.2,
                                                basis=observation).stale:
                    observation = looks.look_again()
                    found = badges(observation.panel(), self.layout)
                    self._check()
                self._uncover()
            clear = 0
            for _ in range(6):
                self._check()
                observation = self._ops.observe()
                clear = 0 if badges(observation.panel(), self.layout) else clear + 1
                if clear == 2:
                    return observation
                self._ops.wait(0.12)
        raise DetectionFailed("点开的食材没能从托盘里取出来。")

    def _uncover(self) -> None:
        """Move the cursor from a minus it hides, and off the stacks, to the list's header."""
        if self._ops.can_move:
            observation = self._ops.observe()
            self._ops.move(*observation.panel_point(*self.layout.category_roi[:2]), basis=observation)

    def select_category(self, target: int, label: str) -> Observation:
        """Click a category on the strip until its label shows (``select_inventory_tab``, free mode)."""
        def shows(read: str) -> bool:
            # The header can come back with a stray mark after the label (an underline as "_").
            return bool(read) and (read == text_key(label) or text_key(label) in read)

        observation = self._ops.observe()
        looks = StaleBudget(self._ops, f"切换到「{label}」")
        attempt = 0
        while attempt < 5:
            current_label = self.category(observation)
            if shows(current_label):
                return observation
            current = category_index(current_label)
            point = strip_position(observation.panel(), current, target, self.layout)
            if self._ops.stopped:
                raise TaskStopped("任务已停止")
            if point is None:
                break
            y, is_arrow = point
            if is_arrow:
                direction = 1 if y < 300 else -1
                command = self._ops.drag(observation.panel_point(64, 390),
                                         observation.panel_point(64, 390 + direction * 178),
                                         duration_ms=265, end_hold_ms=110, basis=observation)
                if command.stale:
                    observation = looks.look_again()
                    continue
                attempt += 1
                observation = self._ops.observe()
                continue
            x, y = observation.panel_point(63, y)
            if attempt % 2:
                # Every other try goes through the foreground click (the stable edition's retry).
                command = self._ops.native_click(x, y, basis=observation)
                if command.stale:
                    observation = looks.look_again()
                    continue
                if command.uncertain:
                    # It may have landed: click again only if the header shows it did not, and aim
                    # that click from the picture that shows it.
                    observation = self._ops.observe()
                    point = strip_position(observation.panel(), current, target, self.layout)
                    if self.category(observation) != current_label or point is None or point[1]:
                        attempt += 1
                        continue  # something changed: decide again from this picture
                    x, y = observation.panel_point(63, point[0])
                if not command.sent:
                    if self._ops.stopped:
                        raise TaskStopped("任务已停止")
                    command = self._ops.click(x, y, basis=observation)
            else:
                command = self._ops.click(x, y, basis=observation)
            if command.stale:
                observation = looks.look_again()
                continue
            attempt += 1
            observation = self._ops.observe()
            if shows(self.category(observation)):
                return observation
            self._ops.wait(0.2)
            observation = self._ops.observe()
        if shows(self.category(observation)):
            return observation
        raise DetectionFailed(f"未能切换到「{label}」，当前识别为「{self.category(observation) or '无'}」。")

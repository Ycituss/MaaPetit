"""L2 for 手工图桌 (the crafting table): what one picture shows, and single closed-loop actions.

Three pages matter. The *list* shows every piece the player has learned, a name on each card, with a
check when it was crafted before and a small bag when one is in the backpack. The
*detail* of a piece shows its materials as held/needed, a quantity bar and 确认制作. The *result*
says what was made and how many, and leads back to the list with 继续制作.

All three carry their own words, so a page is read whole, once, and everything on it is found from
its text. Places are on the uniform picture (``Observation.uniform``): one unit is the same length
both ways, whatever the window's shape.

The quantity is set with − and +, never by dragging the bar: the most it allows changes with the
materials, so one place on the bar means another number each time.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace
import re
from statistics import median

import cv2
import numpy as np

from obsyc.agent.img_types import Frame
from obsyc.agent.layers.l1 import BasicOps, Command, Observation
from obsyc.agent.layers.l2.closed_loop import DetectionFailed, StaleBudget
from obsyc.agent.layers.l2.paging import Fit, Move, PagedList, Settled, Sign, Way, picture_change, push, until_still
from obsyc.agent.layers.task import Task
from obsyc.agent.shared.cutscene import SkipBadge
from obsyc.agent.shared.item_names import MISREAD
from obsyc.agent.task_control import TaskStopped
from obsyc.agent.zh_text import normalize_zh_ocr

MAX_COUNT = 99  # the most the game makes at once

TABLE, DETAIL, ALL = "手工图桌", "家具详情", "全部"
CONFIRM, DONE, MORE = "确认制作", "制作完成", "继续制作"
MATERIALS = "需要材料"
MIN_TEXT = 0.5

# From the top left, and from the foot of the page.
HEAD = 75
LIST_TOP, LIST_FOOT = 96, 93
CARD_ABOVE = 60  # from a name up to the middle of its card
ROW_PITCH = 226
CARDS_ABOVE = 150  # from a row's names up to the top of its cards
PAPER, PAPER_DELTA = (211, 233, 235), 8  # behind the cards, whose frames are 12 or more off
ALL_TAB = (-207, 43)  # from the middle of the page

# The two marks at the left of a card, from the middle of its name: a check on a piece that was crafted
# before, and a small bag on one that is in the backpack. The bag stands over the check, or in its
# place when there is none, so its shape says which it is.
MARK_X, MARK_HALF = -57, 16
MARK_LOW, MARK_HIGH = -31, -53
MARK_OFF = 5  # how far from its place a mark can be, both ways
MARK_DARK = 110
MARK_SIZE = (15, 22), (9, 17)  # its width and height; of the bag, the part below the string
CHECK_FILLS, BAG_FILLS = 0.65, 0.68  # of its box: a check at most, a bag at least
CLOSE_FROM_RIGHT, CLOSE_Y = 58, 38  # back on the detail; on the list the same place closes the table

# On the detail, from the heading 需要材料: the piece's name stands this far above it, half a line high,
# and begins where the heading does: at most 7 off on five recordings, and a character is 30 wide.
NAME_ABOVE, NAME_HALF = 190, 20
NAME_BEGINS = 20
NAME_WIDTH = 330
MATERIAL_ICON = 50  # what is centred left of this, from the heading, is a material's icon, not text
PARK = (600, 360)  # left of the panel, where the pointer covers nothing that is read

# From the middle of the words 确认制作.
PILL_X = -70  # the button itself, left of its words
PILL_DARK = 85  # it is this dark or darker when it can be pressed, about 124 when greyed out
MINUS, PLUS = (-129, -67), (97, -67)
BUBBLE = (-130, -120, 230, 36)  # where the bubble with the quantity can be: x, y, width, height
BUBBLE_SIZE = (36, 56), (22, 34)  # its width and height
BUBBLE_AREA = 400
YELLOW = np.array((18, 120, 200)), np.array((28, 190, 255))
BUBBLE_INSIDE = 6, 2, 22  # its edge left out at the sides and the top, and the height above its pointer

COUNT_RUN = 30   # clicks in a row before the number is read again
COUNT_RUNS = 10
COUNT_LOOKS = 8  # for one number that reads the same twice

# Where the list is compared to see whether it stands still, and what it may differ by then. Measured on the album's list,
# which the game draws alike.
STILL_MARGINS = {"left": 90, "top": 100, "right": 100, "foot": 110}
STILL_DELTA = 2.5

# Dragging the list, in the gap between two columns.
GAP_X = 787
HALF, NEAR, FAR = 130, 260, 420  # less than a page: with ``NEAR`` a row of names is always on both pictures
DRAG_OFF = 60  # how far off they can be; the names tell the place, so this was not measured
DRAG_FROM = 570


@dataclass(frozen=True)
class CraftCard:
    name: str
    x: float  # the middle of its name
    y: float
    # Whether the mark shows. False is no answer: the pointer or the edge of the list can hide one.
    crafted: bool = False  # made before
    carried: bool = False  # in the backpack


@dataclass(frozen=True)
class CraftList:
    cards: tuple[CraftCard, ...]
    tab: str
    unread: tuple[str, ...] = ()  # texts where names stand that are no furniture: gifts, or misread

    def card(self, name: str) -> CraftCard | None:
        found = [card for card in self.cards if card.name == name]
        return found[0] if len(found) == 1 else None


@dataclass(frozen=True)
class CraftMaterial:
    name: str
    held: int
    need: int  # for one piece


@dataclass(frozen=True)
class CraftDetail:
    name: str
    materials: tuple[CraftMaterial, ...]
    confirm: tuple[float, float]
    enabled: bool  # 确认制作 can be pressed: the materials are enough for one

    @property
    def limit(self) -> int:
        """How many the materials are enough for, at most what the game makes at once. The button knows
        best whether that is none."""
        if not self.enabled:
            return 0
        return max(1, min([MAX_COUNT, *(material.held // material.need for material in self.materials)]))


@dataclass(frozen=True)
class CraftResult:
    name: str | None  # None when it did not read as a known name with a number
    count: int | None
    more: tuple[float, float]  # 继续制作


CraftPage = CraftList | CraftDetail | CraftResult


@dataclass(frozen=True)
class _Text:
    text: str
    left: float
    x: float
    y: float


def _key(text: str) -> str:
    return normalize_zh_ocr(re.sub(r"\s", "", text)).translate(MISREAD)


class CraftTableVision:
    """L2 for the crafting table. Holds an L1 ``BasicOps`` and the names of all furniture and materials."""

    def __init__(self, ops: BasicOps, names: Iterable[str], materials: Iterable[str] = ()):
        self._ops = ops
        self.task: Task = ops
        self._names = {_key(name): name for name in names}
        self._materials = {_key(name): name for name in materials}
        self._scales = (1.0, 1.0)
        self._cutscene = SkipBadge(horizontal_scale_fn=lambda: self._scales[0],
                                   vertical_scale_fn=lambda: self._scales[1])
        self._read: tuple[int, CraftPage | None] | None = None

    def observe(self) -> Observation:
        self.check()
        return self._ops.observe()

    def check(self) -> None:
        if self._ops.stopped:
            raise TaskStopped("家具制作已停止。")

    def keep(self, reason: str, observation: Observation, details: dict[str, object]) -> None:
        """Keep the picture of a page this does not know, for a later look at it."""
        self._ops.diagnostic("craft_queue", reason, observation, details)

    # ── detections ──────────────────────────────────────────────────────
    def _texts(self, observation: Observation) -> list[_Text]:
        height, width = observation.frame.shape[:2]
        sx, sy = observation.scales
        return [_Text(_key(hit.text), hit.box[0] / sx, (hit.box[0] + hit.box[2] / 2) / sx,
                      (hit.box[1] + hit.box[3] / 2) / sy)
                for hit in self._ops.read(observation.frame, (0, 0, width, height), min_score=MIN_TEXT)
                if hit.box is not None]

    def page(self, observation: Observation) -> CraftPage | None:
        """The page ``observation`` shows; None for any other, or one still fading in."""
        if self._read is None or self._read[0] != observation.seq:
            self._read = observation.seq, self._page(observation)
        return self._read[1]

    def _page(self, observation: Observation) -> CraftPage | None:
        texts = self._texts(observation)
        words = {text.text for text in texts if text.y < HEAD}
        if DETAIL in words:
            return self._detail(texts, observation)
        if TABLE in words:
            return self._list(texts, observation)
        return self._result(texts)

    @staticmethod
    def _marks(picture: Frame, x: float, y: float) -> tuple[bool, bool]:
        """Whether the check and the bag show on the card whose name is at ``x``, ``y``."""
        left, top = round(x + MARK_X - MARK_HALF), max(LIST_TOP, round(y + MARK_HIGH - MARK_HALF))
        area = picture[top:max(top, round(y + MARK_LOW + MARK_HALF)), max(0, left):max(0, left + 2 * MARK_HALF)]
        if area.size == 0:
            return False, False
        dark = (cv2.cvtColor(area, cv2.COLOR_BGR2GRAY) < MARK_DARK).astype(np.uint8)
        _, _, stats, centers = cv2.connectedComponentsWithStats(dark)
        (narrow, wide), (low, high) = MARK_SIZE
        crafted, carried = False, False
        for (_, _, w, h, size), (cx, cy) in zip(stats[1:].tolist(), centers[1:].tolist()):
            if not (narrow <= w <= wide and low <= h <= high) or abs(max(0, left) + cx - x - MARK_X) > MARK_OFF:
                continue
            places = [place for place in (MARK_LOW, MARK_HIGH) if abs(top + cy - y - place) <= MARK_OFF]
            filled = size / (w * h)
            if filled <= CHECK_FILLS and MARK_LOW in places:
                crafted = True
            elif filled >= BAG_FILLS and places:
                carried = True
        return crafted, carried

    def _list(self, texts: list[_Text], observation: Observation) -> CraftList:
        picture = observation.uniform()
        foot = picture.shape[0] - LIST_FOOT
        tab = next((text.text for text in sorted(texts, key=lambda text: text.left)
                    if text.y < HEAD and text.text != TABLE), "")
        grid = [text for text in texts if LIST_TOP < text.y < foot]
        cards = tuple(CraftCard(self._names[text.text], text.x, text.y, *self._marks(picture, text.x, text.y))
                      for text in grid if text.text in self._names)
        unread = tuple(text.text for text in grid
                       if text.text not in self._names and len(re.findall(r"[\u4e00-\u9fff]", text.text)) > 1)
        return CraftList(cards, tab, unread)

    def _detail(self, texts: list[_Text], observation: Observation) -> CraftDetail | None:
        """None until everything that decides something is read: a name, every material, the button."""
        def label(word: str) -> _Text | None:
            return next((text for text in texts if word in text.text), None)

        heading, confirm = label(MATERIALS), label(CONFIRM)
        if heading is None or confirm is None:
            return None
        name = self._detail_name(texts, heading, observation)
        rows = [text for text in texts
                if heading.y + 20 < text.y < confirm.y + BUBBLE[1] and text.x > heading.left + MATERIAL_ICON]
        materials = []
        for row in rows:
            amounts = re.fullmatch(r"(\d+)/(\d+)", row.text)
            if amounts is None:
                continue
            beside = [text for text in rows if abs(text.y - row.y) < 12 and text.left < row.left
                      and re.search(r"[\u4e00-\u9fff]", text.text)]
            if len(beside) != 1 or int(amounts[2]) == 0:
                return None
            materials.append(CraftMaterial(self._material(beside[0].text), int(amounts[1]), int(amounts[2])))
        named = sum(re.search(r"[\u4e00-\u9fff]", row.text) is not None for row in rows)
        if name is None or not materials or named != len(materials):
            return None
        picture = observation.uniform()
        x, y = round(confirm.x + PILL_X), round(confirm.y)
        pill = picture[y - 2:y + 3, x - 2:x + 3]
        enabled = pill.size > 0 and float(np.median(cv2.cvtColor(pill, cv2.COLOR_BGR2GRAY))) <= PILL_DARK
        return CraftDetail(name, tuple(materials), (confirm.x, confirm.y), enabled)

    def _detail_name(self, texts: list[_Text], heading: _Text, observation: Observation) -> str | None:
        """The name over the panel, exactly as a known one, from the beginning of its line: 双色雏菊盆栽 can
        be read as two texts, and its end is a name, too. The line is read again enlarged when the
        whole page did not give it, as when the badge before it was taken for a character."""
        line = heading.y - NAME_ABOVE
        for text in texts:
            if (abs(text.y - line) < NAME_HALF and abs(text.left - heading.left) < NAME_BEGINS
                    and text.text in self._names):
                return self._names[text.text]
        left, top = (max(0, at) for at in observation.uniform_point(heading.left - 8, line - NAME_HALF))
        right, bottom = observation.uniform_point(heading.left + NAME_WIDTH, line + NAME_HALF)
        # The picture is squeezed: L1 undoes the width of ultrawide screens itself, not the height of 16:10.
        hits = self._ops.read(observation.frame, (left, top, right - left, bottom - top), zoom=2.0,
                              width_scale=observation.scales[1], min_score=MIN_TEXT)
        return self._names.get(_key("".join(hit.text for hit in hits)))

    def _material(self, text: str) -> str:
        """A material by its known name; its icon may have been read as a character before it."""
        known = [key for key in self._materials if text.endswith(key)]
        return self._materials[max(known, key=len)] if known else text

    def _result(self, texts: list[_Text]) -> CraftResult | None:
        title = next((text for text in texts if text.text == DONE and text.y < 200), None)
        more = next((text for text in texts if text.text == MORE), None)
        if title is None or more is None:
            return None
        line = sorted((text for text in texts if 50 < text.y - title.y < 110), key=lambda text: text.left)
        said = re.fullmatch(r"(.+?)[×xX✕]([1-9]\d*)", "".join(text.text for text in line))
        name = self._names.get(said[1]) if said else None
        return CraftResult(name, int(said[2]) if said and name else None, (more.x, more.y))

    def count(self, observation: Observation, detail: CraftDetail) -> int | None:
        """The number in the bubble over the quantity bar; None when it is not clear."""
        picture = observation.uniform()
        left, top = (round(detail.confirm[axis] + BUBBLE[axis]) for axis in (0, 1))
        band = picture[top:top + BUBBLE[3], left:left + BUBBLE[2]]
        if band.size == 0:
            return None
        yellow = cv2.inRange(cv2.cvtColor(band, cv2.COLOR_BGR2HSV), *YELLOW)
        _, _, stats, _ = cv2.connectedComponentsWithStats(yellow)
        (narrow, wide), (low, high) = BUBBLE_SIZE
        found = [(x, y, w, h) for x, y, w, h, area in stats[1:].tolist()
                 if area > BUBBLE_AREA and narrow < w < wide and low < h < high]
        if len(found) != 1:
            return None
        x, y, w, _ = found[0]
        side, above, height = BUBBLE_INSIDE
        inside = band[y + above:y + above + height, x + side:x + w - side]
        # L1 stretches what it reads back to natural proportions; this picture already is.
        hits = self._ops.read(inside, (0, 0, inside.shape[1], inside.shape[0]), zoom=4.0,
                              width_scale=observation.scales[0], min_score=0.8)
        text = "".join(hit.text.strip() for hit in hits)
        return int(text) if re.fullmatch(r"[1-9]\d?", text) else None

    def has_bar(self, observation: Observation, detail: CraftDetail) -> bool:
        """Whether something of the quantity bar shows: its − or + button, dark or greyed out."""
        picture = observation.uniform()
        for dx, dy in (MINUS, PLUS):
            x, y = round(detail.confirm[0] + dx), round(detail.confirm[1] + dy)
            ring = picture[y + 7:y + 9, x - 3:x + 4]  # below the sign, inside the disc
            if ring.size and float(cv2.cvtColor(ring, cv2.COLOR_BGR2GRAY).mean()) < 170:
                return True
        return False

    def quantity(self, observation: Observation, detail: CraftDetail) -> int | None:
        """How many 确认制作 would make as this picture stands: the number over the quantity bar or, with
        materials for one only and no bar to choose on, that one. None when it is not clear, and when
        the picture is not this very detail any more: no bar on another page says nothing."""
        page = self.page(observation)
        if page is None or not self._same(page, detail):
            return None
        count = self.count(observation, detail)
        if count is None and detail.limit == 1 and not self.has_bar(observation, detail):
            return 1
        return count

    def cutscene(self, observation: Observation) -> bool:
        """Whether the crafting animation runs, by its ``[Esc] 跳过`` badge."""
        self._scales = observation.scales
        return self._cutscene.detect_skip(observation.frame) is not None

    # ── closed-loop actions ─────────────────────────────────────────────
    def find_page(self, *kinds: type, tries: int = 12) -> tuple[Observation, CraftPage | None]:
        """Wait for a page of one of ``kinds`` that reads the same twice; the last picture either way."""
        last: CraftPage | None = None
        for _ in range(tries):
            observation = self.observe()
            page = self.page(observation)
            if page is not None and isinstance(page, kinds or (CraftList, CraftDetail, CraftResult)):
                if self._same(page, last):
                    return observation, page
                last = page
            else:
                last = None
            self._ops.wait(0.12)
        return observation, None

    @staticmethod
    def _same(page: CraftPage, last: CraftPage | None) -> bool:
        if isinstance(page, CraftDetail) and isinstance(last, CraftDetail):
            return (page.name, page.materials, page.enabled) == (last.name, last.materials, last.enabled)
        if isinstance(page, CraftResult) and isinstance(last, CraftResult):
            return (page.name, page.count) == (last.name, last.count)
        return isinstance(page, CraftList) and isinstance(last, CraftList)

    def _press(self, what: str, observation: Observation, place: tuple[float, float], page: CraftPage) -> None:
        """Click ``place`` of ``page`` once. Aimed again from a new picture, and only while the same
        page still shows, when L1 refused the old one unsent."""
        looks = StaleBudget(self._ops, what)
        while self._ops.click(*observation.uniform_point(*place), post_delay=0.3, basis=observation).stale:
            observation = looks.look_again()
            again = self.page(observation)
            if again is None or not self._same(again, page):
                raise DetectionFailed(f"{what}时画面变了，没有点击。请保持手工图桌打开后重试。")

    def open_all(self, observation: Observation, page: CraftList) -> tuple[Observation, CraftList]:
        """Switch the list to the tab with every piece."""
        for _ in range(3):
            if page.tab == ALL:
                return observation, page
            middle = observation.uniform().shape[1] / 2
            self._press("切换到「全部」", observation, (middle + ALL_TAB[0], ALL_TAB[1]), page)
            self.settle()
            observation, seen = self.find_page(CraftList)
            if not isinstance(seen, CraftList):
                break
            page = seen
        raise DetectionFailed("没有切换到手工图桌的「全部」，请手动切换后重试。")

    def open_card(self, observation: Observation, page: CraftList, card: CraftCard) -> tuple[Observation, CraftDetail]:
        """Open a card of the list and wait for its detail."""
        looks = StaleBudget(self._ops, f"点开「{card.name}」")
        while True:
            y = card.y - CARD_ABOVE
            place = card.x, y if y > LIST_TOP + 10 else card.y
            if not self._ops.click(*observation.uniform_point(*place), post_delay=0.3, basis=observation).stale:
                break
            observation = looks.look_again()
            again = self.page(observation)
            found = again.card(card.name) if isinstance(again, CraftList) else None
            if found is None:
                raise DetectionFailed(f"点开「{card.name}」时画面变了，没有点击。请保持手工图桌打开后重试。")
            card = found
        if self._ops.can_move:  # the amounts of the materials are where the last column of cards was
            observation = self.observe()
            self._ops.move(*observation.uniform_point(*PARK), basis=observation)
        observation, detail = self.find_page(CraftDetail, tries=20)
        if not isinstance(detail, CraftDetail):
            raise DetectionFailed(f"「{card.name}」的详情没有打开，或者没有读清。")
        return observation, detail

    def leave_detail(self, observation: Observation, detail: CraftDetail) -> tuple[Observation, CraftList]:
        """Back from a detail to the list. The same place closes the table from the list, so it is
        pressed once, and only while the detail shows."""
        right = observation.uniform().shape[1]
        self._press("返回列表", observation, (right - CLOSE_FROM_RIGHT, CLOSE_Y), detail)
        return self._list_again()

    def make_more(self, observation: Observation, result: CraftResult) -> tuple[Observation, CraftList]:
        """继续制作 on the result page: back to the list, which stands where it was."""
        self._press("点击「继续制作」", observation, result.more, result)
        return self._list_again()

    def _list_again(self) -> tuple[Observation, CraftList]:
        observation, page = self.find_page(CraftList, tries=25)
        if not isinstance(page, CraftList):
            raise DetectionFailed("没有回到手工图桌的列表。")
        return observation, page

    def _clear_count(self, detail: CraftDetail) -> tuple[Observation, int | None]:
        """The quantity once two pictures in a row say the same."""
        last = None
        for _ in range(COUNT_LOOKS):
            observation = self.observe()
            count = self.quantity(observation, detail)
            if count is not None and count == last:
                return observation, count
            last = count
            self._ops.wait(0.08)
        return observation, None

    def set_count(self, detail: CraftDetail, target: int) -> tuple[Observation, int | None]:
        """Bring the quantity to ``target`` with − and +: a run of clicks, then the number is read
        again and decides the next run. Returns the last picture and the ``quantity`` on it: another
        one than ``target`` when the game goes no further, None when nothing says for sure."""
        looks = StaleBudget(self._ops, "调整制作数量")
        observation, count = self._clear_count(detail)
        idle = 0
        for _ in range(COUNT_RUNS):
            if count is None or count == target or idle == 2:
                break
            dx, dy = PLUS if target > count else MINUS
            command = self._ops.click_repeat(
                *observation.uniform_point(detail.confirm[0] + dx, detail.confirm[1] + dy),
                times=min(COUNT_RUN, abs(target - count)), basis=observation)
            if command.stale:
                looks.look_again()  # counts it; the number is read again below
            before = count
            observation, count = self._clear_count(detail)
            idle = idle + 1 if count == before and not command.stale else 0
        return observation, count

    def confirm(self, observation: Observation, detail: CraftDetail) -> Command:
        """Press 确认制作, which uses the materials up. Stale: nothing was sent, so read the quantity
        again before deciding anew."""
        return self._ops.click(*observation.uniform_point(*detail.confirm), post_delay=0.2, basis=observation)

    def skip(self) -> None:
        self._ops.press("skip_cutscene", post_delay=0.4)

    # ── the list ────────────────────────────────────────────────────────
    def scroll(self, observation: Observation, page: CraftList, length: int, *, upward: bool) -> Move:
        """Drag the list once by ``length``, in the gap between two columns. The caller looks where it ended."""
        columns = sorted({round(card.x) for card in page.cards})
        gaps = [(a + b) / 2 for a, b in zip(columns, columns[1:]) if 150 < b - a < 220]
        x = min(gaps, key=lambda gap: abs(gap - GAP_X), default=GAP_X)
        ys = (DRAG_FROM - length, DRAG_FROM) if upward else (DRAG_FROM, DRAG_FROM - length)

        def drag(seen: Observation) -> Command:
            self.check()
            return self._ops.drag(seen.uniform_point(x, ys[0]), seen.uniform_point(x, ys[1]),
                                  duration_ms=380, end_hold_ms=160, post_delay=0.1, basis=seen)

        way = Way(drag, Move.about(-length if upward else length, DRAG_OFF))
        return push(self._ops, observation, (way, way), action="拖动列表")

    def settle(self) -> Settled:
        """Wait until the list stands still."""
        return until_still(self.observe(), self._next_look, Observation.uniform,
                           lambda before, after: picture_change(before, after, **STILL_MARGINS) < STILL_DELTA, most=16)

    def _next_look(self) -> Observation:
        self._ops.wait(0.12)
        return self.observe()

    def room_below(self, observation: Observation, page: CraftList) -> bool:
        """Whether nothing but paper shows where the first card of one more row would begin: all of the list fits on
        the page. At the end of a longer one its last row stands too low for that."""
        picture, first = observation.uniform(), round(min(card.x for card in page.cards))
        top = round(max(card.y for card in page.cards) + ROW_PITCH - CARDS_ABOVE)
        below = picture[top:picture.shape[0] - LIST_FOOT, first - 60:first + 60].astype(np.int16)
        return below.shape[0] >= 20 and float(np.mean(np.abs(below - PAPER).max(axis=2) <= PAPER_DELTA)) > 0.97


class CraftPages(PagedList[CraftList]):
    """The list of the table, a page at a time. Every piece is in it once, so its name tells its place."""

    def __init__(self, table: CraftTableVision):
        self._table = table

    def scroll(self, seen: Observation, *, upward: bool, other_way: bool, half: bool) -> Move:
        return self._table.scroll(seen, self.page(seen), HALF if half else NEAR, upward=upward)

    def settle(self) -> Settled:
        settled = self._table.settle()
        seen, page = self._table.find_page(CraftList)
        if page is None:
            self._table.keep("list_lost", seen, {})
            raise DetectionFailed("手工图桌的列表不见了，已停下。")
        return replace(settled, latest=seen)

    def page(self, seen: Observation) -> CraftList:
        page = self._table.page(seen)
        if not isinstance(page, CraftList):
            raise DetectionFailed("手工图桌的列表没有打开。")
        return page

    def fits(self, before: CraftList, after: CraftList) -> tuple[Fit, ...]:
        was = {card.name: card.y for card in before.cards}
        moved = [was[card.name] - card.y for card in after.cards if card.name in was]
        if not moved:
            return ()
        went = median(moved)
        return (Fit(round(went / ROW_PITCH), went, still=abs(went) < 5),)

    def sign(self, seen: Observation, page: CraftList, *, top: bool) -> Sign:
        return Sign.PROOF if page.cards and self._table.room_below(seen, page) else Sign.NONE

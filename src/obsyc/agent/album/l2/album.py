"""L2 for 万象收藏 (the collection album): what one picture shows, and single closed-loop actions.

The home page leads to sections (生物, 植物, 菜肴, 家具, 服饰). A section shows one tab at a time,
picked from a dark bar at the top, with the tab's collected and total counts in the title at the
top left. Two kinds of list are read:

- *grouped* (生物, 植物, 菜肴): group headings with a round marker at the left edge. An item not
  collected is ``???`` (生物) or a grey icon (the others), and its name is not read.
- *plain* (家具, 服饰): one grid without headings. Every name shows; an item not collected is a
  grey shape with a ``?`` at the lower right of its disc. The first tab lists sets, not items.

``AlbumList`` is either of them for the walk through it (``layers.l3.coverage``), and ``AlbumStrip`` joins its pages.

Everything is measured on a *uniform* picture: the 1280x720 capture stretched back so that one
unit is the same length both ways (1280x800 at 16:10, wider than 1280 on ultrawide screens). The
lists keep their 16:9 distances from the top left on it; wider screens show more columns.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
import re

import cv2
import numpy as np

from obsyc.agent.album.pictures import PAPER, album_crop
from obsyc.agent.creature_catalog import lookup_creature
from obsyc.agent.img_types import Frame
from obsyc.agent.layers.l1 import BasicOps, Command, Observation
from obsyc.agent.layers.l2.closed_loop import DetectionFailed, StaleBudget, text_place
from obsyc.agent.layers.l2.paging import Fit, Move, PagedList, Settled, Sign, Way, picture_change, push
from obsyc.agent.layers.task import Task
from obsyc.agent.shared.reward_page import shows_reward
from obsyc.agent.task_control import TaskStopped
from obsyc.agent.zh_text import normalize_zh_ocr, normalize_zh_recipe_name, to_simplified


@dataclass(frozen=True)
class AlbumTab:
    key: str    # its name in the report
    title: str  # its name in the game's title


@dataclass(frozen=True)
class AlbumSection:
    key: str
    title: str
    label: tuple[int, int]  # its label on the home page, in the centred 16:9 band
    tabs: tuple[AlbumTab, ...]
    buttons: tuple[int, ...] = ()  # the tabs' places in the bar (centred band); empty when they are found
    lead: str | None = None  # the bar's first tab when it is not read (套组, 套装)
    grouped: bool = True

    @property
    def bar(self) -> tuple[str, ...]:
        """The titles in the bar, left to right."""
        return ((self.lead,) if self.lead else ()) + tuple(tab.title for tab in self.tabs)

    @property
    def words(self) -> tuple[str, ...]:
        """What the title of this section may say."""
        return self.title, *self.bar


def _tabs(prefix: str, *pairs: tuple[str, str]) -> tuple[AlbumTab, ...]:
    return tuple(AlbumTab(prefix + key, title) for key, title in pairs)


ALBUM_SECTIONS = (
    AlbumSection("creature", "生物", (602, 522), _tabs("", ("fish", "水生"), ("land", "陆地"), ("star", "海岸")),
                 (582, 640, 696)),
    AlbumSection("plant", "植物", (588, 223), _tabs("", ("crop", "作物"), ("flower", "花")), (555, 612)),
    AlbumSection("dishes", "菜肴", (998, 557), _tabs("", ("dishes", "菜肴"))),
    AlbumSection("furniture", "家具", (253, 465), _tabs(
        "furniture-", ("living", "起居"), ("functional", "功能家具"), ("interior", "硬装"), ("decor", "装饰物"),
        ("plants", "绿植"), ("outdoor", "户外布设"), ("other", "其他")), lead="套组", grouped=False),
    AlbumSection("clothing", "服饰", (875, 378), _tabs(
        "clothing-", ("one-pieces", "连体装"), ("tops", "上装"), ("bottoms", "下装"), ("socks", "袜子"),
        ("shoes", "鞋子"), ("accessories", "饰品"), ("hair", "头发"), ("brows", "眉毛"), ("eyes", "眼睛"),
        ("tools", "工具")), lead="套装", grouped=False),
)
CREATURE_TABS = frozenset({"fish", "land", "star"})
SUBPAGE_WORDS = ("杂物", *dict.fromkeys(word for section in ALBUM_SECTIONS for word in section.words))

HOME = "万象收藏"
HOME_ROI = (65, 0, 275, 78)
TITLE_ROI = (65, 0, 410, 74)
TITLE_PICTURE = (10, 10, 250, 58)  # compared between pictures to notice a page change
BACK_FROM_RIGHT, TOP_BUTTON_Y = 58, 40
LABEL_REACH = (140, 75)  # half the area searched around a section's label

POPUP_CLOSE = (640, 675)  # beside what the page 获得物品 shows

# The tab bar of a plain section: icons at a fixed pitch, the open one on a yellow disc.
BAR_Y = 45
BAR_HALF = 238
TAB_PITCH = 55.6
TAB_DISC = (38, 62)
MAX_TAB_STEPS = 6  # clicks and drags of the bar for one tab

# The lists. The collection badge and the sort button cover LIST_FOOT at the bottom.
LIST_HEAD, LIST_FOOT = 90, 110
LIST_RIGHT = 110
BARE, PAPER_DELTA = 100, 8  # between the names of a row and the discs of the next one there are 45 px
STABLE_DELTA = 2.5
MIN_OVERLAP = 0.85
OVERLAP_BAND = 140

# The plain grid.
FIRST_COLUMN, COLUMN_PITCH = 153.3, 184.33
FIRST_ROW, ROW_PITCH = 237, 198.4
ROW_SLACK = 12
TEXT_DARK = 140
MIN_NAME_PIXELS = 25   # dark pixels of the shortest name
MAX_NAME_PIXELS = 300  # more than this in one column says nothing more about a name
# The ``?`` at the lower right of a disc.
UNKNOWN_MARK = (
    "..+#########+..",
    ".+###########..",
    ".+###########+.",
    ".+###########+.",
    "..++##++######.",
    "....++++#####+.",
    "....+++######+.",
    "...+#########+.",
    "...+########+..",
    "...########+...",
    "..+######++....",
    "..+####++......",
    "..+##++........",
    ".+++++.........",
    ".+###+.........",
    "+#####+........",
    "+#####+........",
    "+#####+........",
    ".+####.........",
    ".++#++.........",
    "...............",
    "...............",
)
MIN_MARK_SCORE = 0.80


def section_of(tab: str) -> AlbumSection:
    return next(section for section in ALBUM_SECTIONS if any(item.key == tab for item in section.tabs))


@dataclass(frozen=True)
class AlbumTitle:
    """The title of an open page, for example ``生物 水生 48/96``."""

    text: str
    collected: int
    total: int
    single: bool  # one count was read; more than one leaves it open which is right

    @property
    def clear(self) -> bool:
        """Whether the count can be taken for what the game shows."""
        return self.single and 0 <= self.collected <= self.total and self.total > 0

    def says(self, words: Iterable[str]) -> bool:
        return any(word in self.text for word in words)


@dataclass(frozen=True)
class AlbumItem:
    """One item of a list: the picture of its name, and whether it is collected."""

    name: Frame
    collected: bool
    icon: Frame | None = None  # the item above the name, of a collected item in a plain list


# ── pictures ────────────────────────────────────────────────────────────
def list_difference(a: Frame, b: Frame) -> float:
    """How much the list differs; small when the page stands still."""
    return picture_change(a, b, left=90, top=100, right=100, foot=LIST_FOOT)


def same_page(previous: Frame, current: Frame) -> bool:
    """Whether the list did not move. A mostly locked page can move by a whole row with little
    change, so the group markers at its left edge are compared too."""
    if list_difference(previous, current) >= STABLE_DELTA:
        return False
    bottom = previous.shape[0] - LIST_FOOT
    markers = cv2.absdiff(previous[100:bottom, 75:235, 1], current[100:bottom, 75:235, 1])
    return int(np.count_nonzero(markers > 60)) < 140


def went_down(previous: Frame, page: Frame) -> int | None:
    """How far the list went down between two pages: 0 when it did not, or only sprang back at its end, None when
    they show nothing in common.

    The later page is placed by the bottom band of the one before it (or the band above that when the
    bottom one is blank). Rows of ``???`` look alike, so a tie takes the smaller movement, and a
    movement by whole rows is not taken for a page that stood still."""
    foot, right = page.shape[0] - LIST_FOOT, page.shape[1] - LIST_RIGHT
    reach = foot - LIST_HEAD
    area = page[LIST_HEAD:foot, 90:right]
    best_score, best_shift = -1.0, 0
    still: list[float] = []  # per band looked at, how well "did not move forward" fits
    for bottom in (foot, foot - OVERLAP_BAND):
        top = bottom - OVERLAP_BAND
        band = previous[top:bottom, 90:right]
        if top < LIST_HEAD or float(band.std()) < 3.5:
            continue
        still.append(-1.0)
        scores = cv2.matchTemplate(area, band, cv2.TM_CCOEFF_NORMED)
        score, y = _last_best(scores)
        shift = top - LIST_HEAD - y
        if 3 <= shift < reach:
            if score > best_score:
                best_score, best_shift = score, shift
            if score >= 0.90:
                break
        elif -120 <= shift <= 2:
            still[-1] = score
            ahead = top - LIST_HEAD - 2
            if shift >= 0 and ahead > 0:
                forward, y = _last_best(scores[:ahead])
                moved = top - LIST_HEAD - y
                if (3 <= moved < reach and forward >= max(MIN_OVERLAP, score - 0.03)
                        and forward > best_score):
                    best_score, best_shift = forward, moved
                    if forward >= 0.90:
                        break
    if best_score >= MIN_OVERLAP and 3 <= best_shift < reach:
        return best_shift
    # The upper band decides when it was looked at: something fixed over the lower one (a
    # tooltip, the cursor) must not pass a page off as one that stood still.
    rest = still[-1] if still else -1.0
    if rest >= 0.93 or (rest >= MIN_OVERLAP and list_difference(previous, page) < STABLE_DELTA * 2):
        return 0
    return None


def ends_above(page: Frame) -> bool:
    """Whether bare paper is all that a plain list shows above the foot of the page, more of it than between two rows."""
    foot = page.shape[0] - LIST_FOOT
    left = page[foot - BARE:foot, 90:page.shape[1] - LIST_RIGHT].astype(np.int16)
    return bool(np.mean(np.abs(left - PAPER).max(axis=2) <= PAPER_DELTA) > 0.99)


class AlbumStrip:
    """The pages of one list joined into one tall picture, top to bottom. A page that is no further down adds nothing."""

    def __init__(self, first: Frame):
        self._previous = first
        self._bottom = first.shape[0] - LIST_FOOT
        self._parts = [first[:self._bottom]]

    def add(self, page: Frame) -> None:
        went = 0 if same_page(self._previous, page) else went_down(self._previous, page)
        if went is None:
            raise DetectionFailed("画面重叠不足，请降低拖动速度并保持默认分组。")
        if went:
            self._parts.append(page[self._bottom - went:self._bottom])
            self._previous = page

    def image(self) -> Frame:
        """The whole list, with the covered foot of the last page below it."""
        return np.vstack([*self._parts, self._previous[self._bottom:]])


def _last_best(scores: Frame) -> tuple[float, int]:
    """The best score and its lowest position: among equal ones, the smallest movement."""
    _, score, _, (_, y) = cv2.minMaxLoc(scores[::-1])
    return float(score), scores.shape[0] - 1 - int(y)


# ── reading a joined list ───────────────────────────────────────────────
def grouped_items(image: Frame, tab: str) -> list[AlbumItem]:
    """The collected items of a grouped list. Rows are placed from each group's round marker."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    top = min(75, height)
    bottom = max(top, height - LIST_FOOT)
    contours = cv2.findContours((gray[top:bottom, :118] < 120).astype(np.uint8),
                                cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    markers: list[int] = []
    for y in sorted(y + top + 15 for x, y, w, h in map(cv2.boundingRect, contours)
                    if 77 <= x <= 83 and 27 <= w <= 34 and 27 <= h <= 34):
        if not markers or y - markers[-1] > 20:
            markers.append(y)
    if not markers:
        raise DetectionFailed("未找到图鉴分组，请使用默认分组并展开列表。")

    creature = tab in CREATURE_TABS
    columns = [167 + 184 * i for i in range(16) if 167 + 184 * i + 85 <= width - 100]
    if tab == "crop":
        columns = columns[:-1]
    items: list[AlbumItem] = []
    for start, end in zip(markers, [*markers[1:], height - 70]):
        for y in range(start + 194, end - 20, 194 if creature else 198):
            for x in columns:
                if creature:
                    if np.count_nonzero(gray[y - 13:y + 14, x - 70:x + 70] < 140) > 45:
                        items.append(AlbumItem(image[max(0, y - 17):y + 18, x - 85:x + 85].copy(), True))
                    continue
                icon = image[max(0, y - 128):max(0, y - 42), x - 60:x + 60]
                if not icon.size:
                    continue
                colour = cv2.cvtColor(icon, cv2.COLOR_BGR2HSV)[:, :, 1]
                colour[:34, -40:] = 0  # the yellow 新 badge, which a grey icon can carry too
                colour[-24:, -24:] = 0  # as it can the portrait of the neighbour a 秘制 dish comes from
                if np.count_nonzero(colour > 70) >= 100:
                    z = y + (9 if tab == "dishes" else 0)
                    items.append(AlbumItem(image[max(0, z - 13):z + 15, x - 90:x + 90].copy(), True))
    return items


def grid_columns(width: int) -> list[int]:
    """The centre of every column of a plain grid."""
    count = int((width - 100 - 85 - FIRST_COLUMN) // COLUMN_PITCH) + 1
    return [round(FIRST_COLUMN + COLUMN_PITCH * index) for index in range(count)]


def plain_items(image: Frame) -> list[AlbumItem]:
    """Every item of a plain list, collected or not, row by row.

    A name is dark with clear space right above and below it; a dark icon has neither. Rows repeat
    at a fixed pitch, and each is placed again near where the one above it says it should be, so
    small errors in joining the pages do not add up."""
    limit = image.shape[0] - LIST_FOOT
    columns = grid_columns(image.shape[1])
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    counts = np.stack([np.count_nonzero(gray[:limit, x - 70:x + 70] < TEXT_DARK, axis=1) for x in columns], axis=1)
    dark = np.vstack([np.zeros((1, len(columns)), np.int64), np.cumsum(counts, axis=0)])

    def names(y: int) -> tuple[int, Frame]:
        """How well a row of names fits at ``y``, and which columns show one."""
        name = dark[min(limit, y + 10)] - dark[y - 9]
        around = dark[y - 12] - dark[y - 19] + dark[min(limit, y + 42)] - dark[min(limit, y + 13)]
        fit = int(np.minimum(name, MAX_NAME_PIXELS).sum() - 4 * around.sum())
        return fit, (name >= MIN_NAME_PIXELS) & (around * 4 < name)

    items: list[AlbumItem] = []
    expected, slack = float(FIRST_ROW), 30
    while expected + 10 <= limit:
        places = [y for y in range(round(expected) - slack, round(expected) + slack + 1) if y + 10 <= limit]
        fits = {y: names(y)[0] for y in places}
        best = max(fits.values())
        # Neighbouring places fit equally well: take the middle one, then centre on the text itself.
        tied = [y for y in places if fits[y] >= best * 0.995]
        y = tied[len(tied) // 2] if best > 0 else round(expected)
        shown = names(y)[1]
        if shown.any():
            lines = np.arange(y - 14, min(limit, y + 15))
            weight = counts[lines][:, shown].sum(axis=1)
            y = round(float((lines * weight).sum() / weight.sum()))
        for x, there in zip(columns, shown):
            if there:
                collected = not is_unknown(image, x, y)
                items.append(AlbumItem(image[max(0, y - 17):y + 18, x - 90:x + 90].copy(), collected,
                                       album_crop(image, x, y) if collected else None))
        expected, slack = (y if shown.any() else expected) + ROW_PITCH, ROW_SLACK
    return items


_SHADES = {"#": 0.0, "+": 128.0, ".": 255.0}
_MARK = np.array([[_SHADES[char] for char in line] for line in UNKNOWN_MARK], np.float32)


def unknown_score(image: Frame, x: int, y: int) -> float:
    """How much the place at the lower right of the disc above the name (x, y) looks like a ``?``."""
    area = image[max(0, y - 46):max(0, y - 16), x + 47:x + 70]
    if area.shape[0] < _MARK.shape[0] or area.shape[1] < _MARK.shape[1]:
        return 0.0
    gray = cv2.cvtColor(area, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return float(cv2.matchTemplate(gray, _MARK, cv2.TM_CCOEFF_NORMED).max())


def is_unknown(image: Frame, x: int, y: int) -> bool:
    return unknown_score(image, x, y) >= MIN_MARK_SCORE


def album_items(image: Frame, tab: str) -> list[AlbumItem]:
    return grouped_items(image, tab) if section_of(tab).grouped else plain_items(image)


def canonical_name(tab: str, text: str) -> str:
    text = text.strip()
    if tab in CREATURE_TABS and text:
        entry = lookup_creature(text)
        return entry.name if entry is not None else to_simplified(text)
    return normalize_zh_recipe_name(text) if tab in ("dishes", "crop") and text else to_simplified(text)


def open_tab_x(picture: Frame) -> int | None:
    """The centre of the yellow disc in the tab bar, or None when none shows."""
    middle = picture.shape[1] // 2
    left = middle - BAR_HALF
    bar = cv2.cvtColor(picture[BAR_Y - 26:BAR_Y + 27, left:middle + BAR_HALF], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(bar, np.array((18, 90, 190)), np.array((32, 200, 255)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    # The icon on the disc is dark, so the disc is judged by its outline.
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    discs = [(stats[i, 4], stats[i, 0], stats[i, 2]) for i in range(1, count)
             if TAB_DISC[0] <= stats[i, 2] <= TAB_DISC[1] and stats[i, 3] >= TAB_DISC[0]]
    if not discs:
        return None
    _, x, _ = max(discs)
    return left + int(x) + 23  # the 新 badge can widen the right side, never the left


@dataclass(frozen=True)
class Pace:
    """One drag of the list: how long it takes, the pause after it, and its length."""

    duration_ms: int
    pause: float
    length: int


# Slowest first. A plain grid shows a name in every cell, so its pages join on a smaller overlap.
GROUPED_PACES = (Pace(650, 1.0, 176), Pace(500, 0.72, 176), Pace(350, 0.42, 148), Pace(200, 0.20, 108))
PLAIN_PACES = (Pace(900, 1.0, 300), Pace(700, 0.72, 300), Pace(560, 0.42, 240), Pace(300, 0.20, 160))
TO_TOP = 315  # nothing is read on the way up
# Past the end of a list, with no pause: it springs back within a fifth of a second of the release.
END_PULL = Pace(560, 0.0, 300)
END_LOOKS = 3
# Looks until a list stands still, and from how many on it was dragged too fast.
MOST_LOOKS, RESTLESS = 18, 13


class AlbumVision:
    """L2 for 万象收藏. Holds only an L1 ``BasicOps``."""

    def __init__(self, ops: BasicOps):
        self._ops = ops
        self.task: Task = ops

    def check(self) -> None:
        if self._ops.stopped:
            raise TaskStopped("图鉴同步已停止。")

    # ── detections ──────────────────────────────────────────────────────
    def picture(self, observation: Observation) -> Frame:
        """The uniform picture of ``observation``; every place below is on it."""
        return observation.uniform()

    def _centred(self, observation: Observation, x: float, y: float) -> tuple[float, float]:
        """A place of the centred 16:9 band, on the uniform picture."""
        height, width = self.picture(observation).shape[:2]
        return width / 2 + x - 640, height / 2 + y - 360

    def _heading(self, observation: Observation, roi: tuple[int, int, int, int]) -> str:
        x, y, w, h = roi
        roi = (x, y, w, max(1, round(h * observation.scales[1])))
        hits = self._ops.read(observation.frame, roi, min_score=0.0, anchor="hud")
        return normalize_zh_ocr(" ".join(hit.text.strip() for hit in hits if hit.text.strip()))

    def is_home(self, observation: Observation) -> bool:
        text = self._heading(observation, HOME_ROI).replace(" ", "")
        return HOME in text and "收藏值" not in text

    def title(self, observation: Observation) -> AlbumTitle | None:
        """The open page's title, or None when no count shows."""
        text = self._heading(observation, TITLE_ROI)
        counts = re.findall(r"(\d+)\s*/\s*(\d+)", text)
        if not counts:
            return None
        return AlbumTitle(text.replace(" ", ""), int(counts[0][0]), int(counts[0][1]), len(counts) == 1)

    def is_subpage(self, observation: Observation) -> bool:
        title = self.title(observation)
        return title is not None and HOME not in title.text and title.says(SUBPAGE_WORDS)

    def same_title(self, before: Observation, after: Observation) -> bool:
        """Whether the title looks the same, without reading it."""
        def crop(observation: Observation) -> Frame:
            sx, sy = observation.scales
            x, y, w, h = TITLE_PICTURE
            return observation.frame[round(y * sy):round((y + h) * sy), round(x * sx):round((x + w) * sx)]

        a, b = crop(before), crop(after)
        return a.shape == b.shape and float(cv2.absdiff(a, b).mean()) <= 20.0

    def _look(self) -> Observation:
        """A picture without the page 获得物品, which opens over the album when a page gives a reward."""
        observation = self._ops.observe()
        for _ in range(4):
            self.check()
            if not shows_reward(observation.frame, observation.scales, self._ops.read):
                break
            x, y = observation.uniform_point(*self._centred(observation, *POPUP_CLOSE))
            self._ops.click(x, y, post_delay=0.65, basis=observation)
            observation = self._ops.observe()  # sent, uncertain or stale: the next look decides
        return observation

    # ── closed-loop actions ─────────────────────────────────────────────
    def find_home(self, tries: int = 4) -> tuple[bool, Observation]:
        """Wait a moment for the home page; the last picture either way."""
        observation = self._look()
        for left in range(tries - 1, -1, -1):
            self.check()
            if self.is_home(observation):
                return True, observation
            if left:
                self._ops.wait(0.25)
                observation = self._look()
        return False, observation

    def find_title(self, words: Sequence[str], tries: int = 6) -> tuple[Observation, AlbumTitle]:
        """Wait for a page whose title says one of ``words``."""
        for _ in range(tries):
            observation = self._look()
            self.check()
            title = self.title(observation)
            if title is not None and title.says(words):
                return observation, title
            self._ops.wait(0.25)
        raise DetectionFailed(f"未识别到{words[0]}，请确认游戏使用简体中文并保持在万象收藏界面。")

    def leave_page(self, observation: Observation) -> Observation:
        """From an open page back to the home page. The same button leaves the album from the home
        page, so it is pressed again only while a page still shows."""
        looks = StaleBudget(self._ops, "返回万象收藏首页")
        presses = 0
        while presses < 3:
            self.check()
            width = self.picture(observation).shape[1]
            command = self._ops.click(*observation.uniform_point(width - BACK_FROM_RIGHT, TOP_BUTTON_Y),
                                      post_delay=1.0, basis=observation)
            if command.stale:
                observation = looks.look_again()
                if self.is_home(observation):
                    return observation
                continue
            presses += 1
            home, observation = self.find_home()
            if not home and not self.is_subpage(observation):
                self._ops.wait(0.6)  # still fading over
                home, observation = self.find_home()
            if home:
                return observation
            if not self.is_subpage(observation):
                break
        raise DetectionFailed("未能返回万象收藏首页，请检查游戏画面状态。")

    def open_section(self, section: AlbumSection, home: Observation) -> tuple[Observation, AlbumTitle]:
        """From the home page into a section: click its label where it is read, or where it should be."""
        observation = home
        looks = StaleBudget(self._ops, f"打开「{section.title}」")
        while True:
            self.check()
            command = self._ops.click(*self._label(observation, section), post_delay=1.0, basis=observation)
            if not command.stale:
                return self.find_title(section.words)
            observation = looks.look_again()

    def _label(self, observation: Observation, section: AlbumSection) -> tuple[int, int]:
        x, y = section.label
        reach_x, reach_y = LABEL_REACH
        roi = (max(0, x - reach_x), y - reach_y, 2 * reach_x, 2 * reach_y)
        return (text_place(self._ops, observation, section.title, roi, anchor="auto")
                or observation.uniform_point(*self._centred(observation, x, y)))

    def open_tab(self, section: AlbumSection, tab: AlbumTab, observation: Observation,
                 title: AlbumTitle) -> tuple[Observation, AlbumTitle]:
        """Open one tab of the section and confirm its title."""
        looks = StaleBudget(self._ops, f"切换到「{tab.title}」")
        steps = 0
        while not title.says((tab.title,)):
            self.check()
            if steps == MAX_TAB_STEPS:
                raise DetectionFailed(f"未识别到{tab.title}，请确认游戏使用简体中文并保持在万象收藏界面。")
            goal = self._next_tab(section, tab, observation, title)
            if goal is None:
                observation = self._drag_bar(section, tab, title, observation)
                steps += 1
                continue
            name, place = goal
            command = self._ops.click(*place, post_delay=1.0, basis=observation)
            if command.stale:
                observation = looks.look_again()
                continue
            steps += 1
            try:
                observation, title = self.find_title((name,))
            except DetectionFailed:
                observation, title = self.find_title(section.words)  # the click was missed: look again
        return observation, title

    def _next_tab(self, section: AlbumSection, tab: AlbumTab, observation: Observation,
                  title: AlbumTitle) -> tuple[str, tuple[int, int]] | None:
        """The tab to click now and where: ``tab``, or the one in view nearest to it, which keeps
        the open tab's disc in view when the bar is dragged after that. None: drag the bar first."""
        if section.buttons:
            x, _ = self._centred(observation, section.buttons[section.tabs.index(tab)], 0)
            return tab.title, observation.uniform_point(x, BAR_Y)
        disc = open_tab_x(self.picture(observation))
        current = self._current(section, title)
        if disc is None or current is None:
            return None
        middle = self.picture(observation).shape[1] / 2
        target = section.bar.index(tab.title)
        for index in range(target, current, -1 if target > current else 1):
            x = disc + (index - current) * TAB_PITCH
            if abs(x - middle) <= BAR_HALF - 18:
                return section.bar[index], observation.uniform_point(x, BAR_Y)
        return None

    @staticmethod
    def _current(section: AlbumSection, title: AlbumTitle) -> int | None:
        """Which tab of the bar the title names (``功能家具`` also holds the section's own name)."""
        return next((index for index, name in enumerate(section.bar) if name in title.text), None)

    def _drag_bar(self, section: AlbumSection, tab: AlbumTab, title: AlbumTitle,
                  observation: Observation) -> Observation:
        """Drag the tab bar towards ``tab``; it holds more tabs than it shows."""
        current = self._current(section, title)
        # Without an open tab in view, its number says which end it is near.
        later = section.bar.index(tab.title) > (len(section.bar) // 2 if current is None else current)
        if open_tab_x(self.picture(observation)) is None and current is not None:
            later = current > len(section.bar) // 2
        ends = (760, 540) if later else (540, 760)
        start, end = (observation.uniform_point(self._centred(observation, x, 0)[0], BAR_Y) for x in ends)
        self._drag(observation, start, end, Pace(500, 0.6, 220))
        return self._look()

    def _drag(self, observation: Observation, start: tuple[int, int], end: tuple[int, int], pace: Pace) -> Command:
        return self._ops.drag(start, end, duration_ms=pace.duration_ms, end_hold_ms=60, post_delay=pace.pause,
                              basis=observation)

    def scroll(self, section: AlbumSection, observation: Observation, pace: Pace, *, upward: bool) -> Move:
        """Drag the list once, in the gap between two columns. The caller looks where it ended."""
        x, foot = (810, 450) if section.grouped else (787, 540)
        ys = (200, 200 + pace.length) if upward else (foot, foot - pace.length)

        def drag(seen: Observation) -> Command:
            self.check()
            return self._drag(seen, seen.uniform_point(x, ys[0]), seen.uniform_point(x, ys[1]), pace)

        # A little of a drag is lost at its start, and after a short hold the list glides on. How far was not measured.
        least, most = 0.8 * pace.length - 15, 2.0 * pace.length
        way = Way(drag, Move(-pace.length, -most, -least) if upward else Move(pace.length, least, most))
        return push(self._ops, observation, (way, way), action="拖动列表")

    def pull_past_end(self, section: AlbumSection, observation: Observation, strip: AlbumStrip) -> Observation:
        """Drag a list that is at its end further up, and add what shows before it springs back.

        The last row of 家具 rests under the foot of the page, its first name behind the 收集度 badge;
        only a list pulled past its end shows them. Returns the picture once the list rests again."""
        self.scroll(section, observation, END_PULL, upward=False)
        for _ in range(END_LOOKS):
            page = self.picture(self._ops.observe())
            try:
                strip.add(page)
            except DetectionFailed:
                continue  # caught in the middle of a movement: the next picture may do
        return self.settle().latest

    def settle(self) -> Settled:
        """Wait until the list stands still.

        Not ``paging.until_still``: a drag hardly held at its end lets this list glide, at times past
        every look. Then the picture that differs least from the one before serves."""
        previous = self._ops.observe()
        best, chosen = float("inf"), previous
        for looks in range(1, MOST_LOOKS + 1):
            self.check()
            self._ops.wait(0.15)
            current = self._ops.observe()
            delta = list_difference(previous.uniform(), current.uniform())
            if delta < STABLE_DELTA:
                return Settled(current, True, looks)
            if looks > 6 and delta < best:
                best, chosen = delta, current
            previous = current
        return Settled(chosen, False, MOST_LOOKS)

    def read_name(self, tab: str, item: AlbumItem, scales: tuple[float, float]) -> str:
        """The name on ``item``'s picture, in simplified characters; empty when nothing was read."""
        height, width = item.name.shape[:2]
        if not height or not width:
            return ""
        # L1 stretches what it reads back to natural proportions on wide screens; this picture
        # already is, so it is handed over squeezed.
        hits = self._ops.read(item.name, (0, 0, width, height), zoom=3.0, width_scale=scales[0], min_score=0.0)
        return canonical_name(tab, "".join(hit.text for hit in hits))


class AlbumList(PagedList[Frame]):
    """The list of the open tab, a page at a time. A page is its picture: what two of them share tells how far the list went
    between them."""

    def __init__(self, album: AlbumVision, section: AlbumSection, tab: AlbumTab, seen: Observation, speed: int):
        """``seen``: a picture of the tab, opened a moment ago. ``speed``: 0 slowest to 3 fastest."""
        self._album, self._section, self._tab = album, section, tab
        self._title, self._opened = seen, album.picture(seen)
        self.speed = speed
        self.restless = False  # it went on moving for long after the last drag: a lower speed is better
        # So many may not show at its end: the last row of 家具 rests under the foot of the page (``pull_past_end``).
        self.hidden = 0 if section.grouped else len(grid_columns(self._opened.shape[1]))

    def scroll(self, seen: Observation, *, upward: bool, other_way: bool, half: bool) -> Move:
        pace = (GROUPED_PACES if self._section.grouped else PLAIN_PACES)[self.speed]
        length = pace.length // 2 if half else TO_TOP if upward else pace.length
        return self._album.scroll(self._section, seen, replace(pace, length=length), upward=upward)

    def settle(self) -> Settled:
        settled = self._album.settle()
        self.restless = settled.looks >= RESTLESS
        if self._album.same_title(self._title, settled.latest):
            return settled
        # A popup, or another page: go on only when the same tab still shows.
        self._title, _ = self._album.find_title((self._tab.title,))
        return replace(settled, latest=self._title)

    def page(self, seen: Observation) -> Frame:
        return self._album.picture(seen)

    def fits(self, before: Frame, after: Frame) -> tuple[Fit, ...]:
        if same_page(before, after):
            return (Fit(0, 0.0, still=True),)
        down, up = went_down(before, after), went_down(after, before)
        if down or up:  # both, where rows look alike
            return tuple(Fit(round(went / ROW_PITCH), went) for went in (down, -up if up else None) if went)
        return () if down is None and up is None else (Fit(0, 0.0, still=True),)

    def sign(self, seen: Observation, page: Frame, *, top: bool) -> Sign:
        if not self._section.grouped and ends_above(page):
            return Sign.PROOF
        # As the tab was opened, and tabs open at their top. How many the title says there are tells the end (``AlbumMacros``).
        return Sign.CHANCE if top and same_page(self._opened, page) else Sign.NONE

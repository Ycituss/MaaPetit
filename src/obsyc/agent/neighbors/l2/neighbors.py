"""L2 for the neighbors' pages (星湾): open 资料, and read what one neighbor thinks of gifts. The faces above it, which open
the others, are in ``faces``.

The page lists 喜爱, 好感 and 反感 below each other, each with one or more rows of marks: a circle for a
thing and a wider tag for a kind of things. What the player has found out is shown by its picture or its
name; the rest says ? and ???. Which of these a mark is shows in its width and in how its colour is off
the background, so nothing has to be concluded from a question mark, which is easily read as a 2.

The ring moves to a face at once when it is clicked, but the page goes on showing the neighbor before
for about 0.4 s and then slides in, pale at first. ``read`` waits for that.

Everything is measured on recordings, on the picture without the capture's squeeze
(``Observation.uniform``), from the right edge or from the middle.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from obsyc.agent.img_types import Frame
from obsyc.agent.layers.l1 import BasicOps, Command, Observation, TextHit
from obsyc.agent.layers.l1.ops import text_key
from obsyc.agent.layers.l2.closed_loop import DetectionFailed, StaleBudget
from obsyc.agent.layers.task import Task
from obsyc.agent.neighbors.gifts import REACTIONS
from obsyc.agent.neighbors.l2.faces import LOOK_AGAIN, FaceRow
from obsyc.agent.shared.item_matching import REACH, likeness
from obsyc.agent.shared.item_pictures import CELL, ICON_SIZE, icon_picture
from obsyc.agent.shared.world_hud import world_buttons

HEADINGS = dict(zip(REACTIONS, ("喜爱", "好感", "反感")))
BELOW = "关于"  # the heading after them, on most pages
PAGE, TAB, ENTRY = "星湾", "资料", "星湾"
DIARY, TRAVELLING = "交换日记", "正在星海旅行"  # a page only neighbors who moved in have, and what the others are doing

# Regions as (x, y, w, h): the first two from the left edge, the others from the right one.
HEADER = (40, 16, 300, 50)
MENU = (10, 110, 300, 330)
PANEL = (-460, 60, 460, 600)
STATUS = (-240, 570, 480, 90)  # from the middle

# Marks, from the right edge and from the middle of the heading above them.
MARKS_LEFT, MARKS_RIGHT = -392, -68
FIRST_ROW, ROW_PITCH = 46.5, 46.3
ROW_FREE = 20      # a row begins at least this far above the next heading
INSIDE = (10, 15)  # from the middle of a row: the part of a mark above and below what it says
OUTSIDE = (22, 25)  # beside every mark
MIN_OFF = 7        # a mark is this far off the background in one colour
ITEM_WIDTH = 46    # circles are 34 to 38 wide there, tags 56 or more
MIN_WIDTH = 24
ITEM_DISC = np.array((63, 48, 49), np.float32)  # behind the picture of a thing that is shown (BGR)
ITEM_ICON = 34     # the side of such a picture, transparent margin included
MIN_SCORE, MIN_LEAD = 0.85, 0.10  # recorded: 0.95 or more, and 0.15 before the next of all 39 things

OPEN_TRIES, TAB_TRIES = 4, 4
ENTER_LOOKS, STAY_LOOKS = 14, 5  # until 星湾 has to be there, and until a main screen that stays says the input did nothing
READ_LOOKS, REST_LOOKS = 24, 8


@dataclass(frozen=True)
class Mark:
    """One entry of the page: a thing, or a tag. ``name`` is None as long as the player has not found it
    out, and "" when it is shown but could not be told."""

    item: bool
    name: str | None


@dataclass(frozen=True)
class Profile:
    """What the page says about one neighbor."""

    name: str
    marks: Mapping[str, tuple[Mark, ...]]  # by ``REACTIONS``; empty when the page is not clear
    left: float = field(default=0.0, compare=False)  # where its headings are: it slides in


@dataclass(frozen=True)
class _Text:
    text: str
    x: float  # its middle
    y: float
    left: float
    height: float


# ── texts ───────────────────────────────────────────────────────────────
def says(text: str, word: str) -> bool:
    """Whether ``text`` is ``word``. A sign before it may have been read as one more character."""
    key = text_key(text)
    return word in (key, key[1:])


def same_name(name: str, other: str | None) -> bool:
    """Whether two readings name the same neighbor: only the corner has a sign before the name."""
    return other is not None and (says(name, other) or says(other, name))


# ── marks ───────────────────────────────────────────────────────────────
def mark_of(width: int, off: tuple[float, float, float]) -> tuple[bool, bool] | None:
    """Whether a mark is a thing (or a tag), and whether it is shown, from its width and how far it is
    off the background (BGR). None when it is like none of them, as while the page fades in."""
    blue, green, red = off
    item = width <= ITEM_WIDTH
    if red - blue >= 24 and blue < 3:
        return (True, True) if item else None
    if green >= 40 and blue >= 30:
        return None if item else (False, True)
    if 8 <= green <= 24 and blue <= green + 3 and red <= green:
        return item, False
    return None


def row_marks(picture: Frame, y: float) -> list[tuple[int, int, tuple[bool, bool] | None]]:
    """The marks of the row around ``y`` from left to right: left edge, width, and what ``mark_of`` says."""
    width, middle = picture.shape[1], round(y)
    if middle - OUTSIDE[1] < 0 or middle + OUTSIDE[1] >= picture.shape[0]:
        return []
    part = picture[:, width + MARKS_LEFT:width + MARKS_RIGHT].astype(np.float32)

    def beside(near: int, far: int) -> Frame:
        rows = np.concatenate([part[middle - far:middle - near + 1], part[middle + near:middle + far + 1]])
        return np.median(rows, axis=0)

    ground = cv2.GaussianBlur(beside(*OUTSIDE)[None], (0, 0), 25)[0]
    off = beside(*INSIDE) - ground
    there = (np.abs(off).max(axis=1) > MIN_OFF).astype(np.uint8)[None]
    there = cv2.morphologyEx(there, cv2.MORPH_CLOSE, np.ones((1, 5), np.uint8))
    there = cv2.morphologyEx(there, cv2.MORPH_OPEN, np.ones((1, 9), np.uint8))[0]
    edges = np.flatnonzero(np.diff(np.concatenate([[0], there, [0]]).astype(np.int8)))
    found: list[tuple[int, int, tuple[bool, bool] | None]] = []
    for start, end in ((int(run[0]), int(run[1])) for run in edges.reshape(-1, 2)):
        blue, green, red = np.median(off[start + 3:end - 3], axis=0).tolist()
        cut = start == 0 or end == there.size  # it goes on beyond, as while the page slides in
        kind = None if cut or end - start < MIN_WIDTH else mark_of(end - start, (blue, green, red))
        found.append((width + MARKS_LEFT + start, end - start, kind))
    return found


def cut_icon(picture: Frame, x: float, y: float) -> Frame:
    """The circle around (x, y), as large as ``item_matching.likeness`` takes a backpack cell."""
    size, scale = CELL + 2 * REACH, ITEM_ICON / ICON_SIZE
    start = np.array((x, y)) - (size - 1) / 2 * scale
    return cv2.warpAffine(picture, np.array(((scale, 0, start[0]), (0, scale, start[1])), np.float32), (size, size),
                          flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)


class NeighborVision:
    """L2 for the neighbors' pages. Holds an L1 ``BasicOps``, the ``faces`` above the page, and the pictures of the things some
    neighbor loves or dislikes, by name."""

    def __init__(self, ops: BasicOps, icons: Mapping[str, Frame]):
        self._ops = ops
        self.task: Task = ops
        self.faces = FaceRow(ops)
        self._icons = {name: picture for name, icon in icons.items() if (picture := icon_picture(icon)) is not None}

    def check(self) -> None:
        self.faces.check()

    # ── detections ──────────────────────────────────────────────────────
    def _read(self, observation: Observation, region: tuple[int, ...]) -> list[_Text]:
        """The texts of a region, with their places in the uniform picture."""
        (x, y, w, h), (sx, sy) = region, observation.scales
        if x < 0:
            x += round(observation.frame.shape[1] / sx)
        # The picture is squeezed: L1 undoes the width of ultrawide screens itself, not the height of 16:10.
        hits = self._ops.read(observation.frame, (round(x * sx), round(y * sy), round(w * sx), round(h * sy)),
                              zoom=2.0, width_scale=sy, min_score=0.3)
        return [self._placed(hit, sx, sy) for hit in hits if hit.box is not None]

    @staticmethod
    def _placed(hit: TextHit, sx: float, sy: float) -> _Text:
        assert hit.box is not None
        x, y, w, h = hit.box
        return _Text(hit.text.strip(), (x + w / 2) / sx, (y + h / 2) / sy, x / sx, h / sy)

    def _header(self, observation: Observation) -> str | None:
        """The neighbor the upper left corner names, or None on any other page of the game. The star in
        front of 星湾 may be read as some character."""
        texts = sorted(self._read(observation, HEADER), key=lambda text: text.left)
        _, page, name = text_key("".join(text.text for text in texts)).partition(PAGE)
        return name if page else None

    def look(self, observation: Observation) -> Profile | None:
        """What 资料 says about the neighbor in the corner, or None when it is not open. Without marks
        unless all of them are clear and the whole page belongs to that neighbor."""
        header = self._header(observation)
        if header is None:
            return None
        texts = self._read(observation, PANEL)
        headings = {word: text for text in texts for word in (*HEADINGS.values(), BELOW) if says(text.text, word)}
        shown = [headings[word] for word in HEADINGS.values() if word in headings]
        if len(shown) < 2:  # one of them may not be read
            return None
        above = [text for text in texts if text.y < shown[0].y - 40]
        name = text_key(max(above, key=lambda text: text.height).text) if above else ""
        if not name or not says(header, name):  # the page may still show the neighbor before
            return Profile(header or name, {}) if header or name else None
        marks = self._marks(observation.uniform(), texts, headings) if len(shown) == len(HEADINGS) else {}
        return Profile(name, marks, shown[0].left)

    def _marks(self, picture: Frame, texts: list[_Text],
               headings: Mapping[str, _Text]) -> dict[str, tuple[Mark, ...]]:
        """The marks under each heading, or none at all when some are not clear."""
        ends = [headings[word].y for word in (*HEADINGS.values(), BELOW) if word in headings]
        marks: dict[str, tuple[Mark, ...]] = {}
        for number, kind in enumerate(REACTIONS):
            foot = ends[number + 1] if number + 1 < len(ends) else float(picture.shape[0])
            read = self._section(picture, texts, ends[number], foot)
            if not read:
                return {}
            marks[kind] = read
        return marks

    def _section(self, picture: Frame, texts: list[_Text], top: float, foot: float) -> tuple[Mark, ...]:
        """The marks between two headings. None of them when one is not clear."""
        found: list[Mark] = []
        y = top + FIRST_ROW
        while y < foot - ROW_FREE:
            row = row_marks(picture, y)
            if not row:
                break
            for left, width, kind in row:
                if kind is None:
                    return ()
                item, shown = kind
                said = "".join(text.text for text in sorted(texts, key=lambda text: text.left)
                               if left <= text.x <= left + width and abs(text.y - y) <= INSIDE[1])
                if item:
                    name = self._thing(picture, left + width / 2, y) if shown else None
                else:
                    name = text_key(said) if shown else None
                    if not shown and text_key(said):
                        return ()  # a name on a tag that looks hidden: the page is still fading in
                found.append(Mark(item, name))
            y += ROW_PITCH
        return tuple(found)

    def _thing(self, picture: Frame, x: float, y: float) -> str:
        """Which thing the circle around (x, y) shows, "" when that is not certain."""
        cell = cut_icon(picture, x, y)
        ranked = sorted(((likeness(cell, icon, ITEM_DISC), name) for name, icon in self._icons.items()), reverse=True)
        if not ranked or ranked[0][0] < MIN_SCORE or len(ranked) > 1 and ranked[0][0] - ranked[1][0] < MIN_LEAD:
            return ""
        return ranked[0][1]

    # ── closed-loop actions ─────────────────────────────────────────────
    def open(self) -> tuple[str, bool]:
        """Open 资料 of a neighbor from the main screen, or from any of the neighbors' pages, and wait until
        it stands still. Returns whose it is, and whether 星湾 had to be opened: only then does the row of faces
        stand at its first one."""
        looks = StaleBudget(self._ops, "打开友邻的资料页")
        observation, opened = self._enter()
        tries = 0
        while True:
            self.check()
            if (seen := self.look(observation)) is not None:
                return (self.read(looks=REST_LOOKS) or seen).name, opened
            if tries == TAB_TRIES * 3:
                raise DetectionFailed("没有打开友邻的「资料」，请在游戏里打开星湾，选一位友邻的「资料」，再重试。")
            # Every third look, as the page needs a moment to slide in.
            tab = next((text for text in self._read(observation, MENU) if TAB in text.text), None)
            if tab is not None and tries % 3 == 0 and self._click(observation, tab.x, tab.y).stale:
                observation = looks.look_again()
                continue
            tries += 1
            self._ops.wait(0.3)
            observation = self._ops.observe()

    def _enter(self) -> tuple[Observation, bool]:
        """One of the neighbors' pages: the one that is open, or else opened from the main screen, by the
        key and, when that does nothing, by the button there. Also whether it had to be."""
        looks = StaleBudget(self._ops, "打开星湾")
        tries, left = 0, 1  # looks that may still show neither: a page may be fading over the other
        observation = self._ops.observe()
        while True:
            self.check()
            if self._header(observation) is not None:
                return observation, tries > 0
            world = world_buttons(observation.frame, observation.scales, self._ops.read)
            if world and (tries == 0 or left <= ENTER_LOOKS - STAY_LOOKS):
                if tries == OPEN_TRIES:
                    raise DetectionFailed("星湾没有打开，请先在游戏里打开星湾，选一位友邻的「资料」，再重试。")
                if self._press_entry(observation, world.get(ENTRY), by_key=tries % 2 == 0).stale:
                    observation = looks.look_again()
                    continue
                tries, left = tries + 1, ENTER_LOOKS
            elif left == 0:
                raise DetectionFailed("没有找到星湾，请在游戏里回到能走动的主界面，或先打开星湾，再重试。")
            else:
                left -= 1
            self._ops.wait(0.3)
            observation = self._ops.observe()

    def _press_entry(self, observation: Observation, button: tuple[int, int] | None, *, by_key: bool) -> Command:
        """The key of 星湾, or its button on the main screen."""
        if by_key or button is None:
            return self._ops.press("star_bay", post_delay=0.8)
        return self._ops.click(*button, post_delay=0.8, basis=observation)

    def _click(self, observation: Observation, x: float, y: float, *, post_delay: float = 0.25) -> Command:
        return self._ops.click(*observation.uniform_point(x, y), post_delay=post_delay, basis=observation)

    def shows(self, name: str) -> bool:
        """Whether the page is that of ``name`` now."""
        return same_name(self._header(self._ops.observe()) or "", name)

    def read(self, before: str | None = None, looks: int = READ_LOOKS) -> Profile | None:
        """The neighbor the page shows once it stands still: two looks say the same. Without marks when
        nothing gets clear but the name, and None when that goes on being ``before`` or is not there."""
        last: Profile | None = None
        for _ in range(looks):
            self.check()
            observation = self._ops.observe()
            seen = self.look(observation)
            if seen is None and (name := self._header(observation)):
                seen = Profile(name, {})
            if seen is not None:
                if same_name(seen.name, before):
                    last = None
                elif seen.marks and seen == last and abs(seen.left - last.left) <= 2:
                    return seen
                else:
                    last = seen
            self._ops.wait(LOOK_AGAIN)
        return replace(last, marks={}) if last else None

    def settled(self) -> bool | None:
        """Whether the neighbor on the page moved in: only then they take gifts. None when neither shows."""
        self.check()
        observation = self._ops.observe()
        if any(DIARY in text.text for text in self._read(observation, MENU)):
            return True
        x, *rest = STATUS
        middle = round(observation.frame.shape[1] / observation.scales[0] / 2)
        away = any(TRAVELLING in text.text for text in self._read(observation, (middle + x, *rest)))
        return False if away else None

    def keep(self, reason: str) -> None:
        """Keep a picture of the page as it is now, for a later look at what was not told."""
        self._ops.diagnostic("neighbor_scan", reason, self._ops.observe(), {})

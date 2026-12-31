"""What turning the pages of a list has in common for the lists of the game: sending the move, waiting until the
list stands still, and telling from two pages where the later one belongs.

How far a move takes a list is known only roughly (``Move``). At its end the list stops anywhere on the way, and a game
that hangs answers late, in part or not at all. So the pages have to show where they belong, and standing still is one
of the places like any other (``Join``). Where rows look alike they cannot always show it, and how many such rows there
are stays open (``JoinedRows.loose``). What all this proves about the whole list is in ``layers.l3.coverage``, which also
goes through it.

The rest only looks alike and stays with each list, where its evidence is (``PagedList``):

- The gesture, and how far it goes. The free-cooking list ignores the wheel on some setups and the slot
  list ignored both wheels, a drag let go of at once leaves a list gliding, and the length of a turn
  follows from what two pages have to share: a whole row of stacks or names, or a band of the picture.
- What tells its place. Rings and cards are found and stand for themselves; other lists are compared as
  pictures, where nothing covers them, and how much two pictures may differ was measured on each.
- What shows its end: a row where the last one comes to rest, the thumb at the end of its track, room for one
  more row that is empty. The rows and the scroll bar together leave no doubt (``Sign.AGREED``).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import Enum
import math
import operator
from typing import Protocol

import cv2
import numpy as np

from obsyc.agent.img_types import Frame
from obsyc.agent.layers.l1 import BasicOps, Command, Observation

from .closed_loop import DetectionFailed, StaleBudget

RESTING = 3.0       # px between two pictures of a row that stands still
SLACK = 1           # what may speak against the right place: the cursor over a cell, a name read wrong
BANDS = 30          # of a list, compared each for itself
UNDER_CURSOR = 2    # cells it can change at most on a page that stands still: where it was and where it is
OFF_ROW = 0.3       # of the way to the next row, up to which something stands in a row


# ── waiting ─────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Settled:
    """How waiting for a list ended."""

    latest: Observation  # the last picture taken: go on from this one
    still: bool          # False when the list was still moving on it
    looks: int           # pictures taken after the first


def picture_change(before: Frame, after: Frame, *, left: int, top: int, right: int, foot: int) -> float:
    """How much two pictures of a list differ inside these margins: the median over ``BANDS`` bands of its height, so what
    moves by itself in one place says nothing. How small it is when the list stands still, each list measures."""
    if before.shape != after.shape:
        raise DetectionFailed("扫描期间游戏窗口尺寸发生变化，请保持窗口大小稳定后重试。")
    trim, end = (before.shape[0] - foot - top) // BANDS * BANDS, before.shape[1] - right
    if trim <= 0 or end <= left:
        return float(cv2.absdiff(before, after).mean())
    change = cv2.absdiff(before[top:top + trim, left:end, 1], after[top:top + trim, left:end, 1])
    return float(np.median(change.reshape(BANDS, trim // BANDS, -1).mean(axis=(1, 2))))


def until_still[Place](first: Observation, look: Callable[[], Observation], place: Callable[[Observation], Place],
                       same: Callable[[Place, Place], bool] = operator.eq, *, most: int,
                       in_a_row: int = 1) -> Settled:
    """Look at a list, at ``most`` so many times more, until two pictures running show it at one place.

    ``look`` takes the next picture: it lets a moment pass first, and ends the task when that was
    stopped. ``place`` says where the list is on a picture, ``same`` whether two such places are one.
    ``first`` is the picture to start from: one taken after the gesture, or the one before it when the
    question is whether the list moved at all.

    ``in_a_row``: how many times running it has to be found where it was. Once is enough for a list that
    comes to a stop. One pulled past its end stays there for a moment before it springs back, long enough
    for two pictures of the recipe list (#1521): ask for twice where that matters."""
    latest, before, alike = first, place(first), 0
    for looks in range(1, most + 1):
        latest = look()
        now = place(latest)
        alike = alike + 1 if same(before, now) else 0
        if alike == in_a_row:
            return Settled(latest, True, looks)
        before = now
    return Settled(latest, False, most)


# ── moving ──────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Move:
    """How far a list is moved: ``by`` down, or up when below 0, but it can be anything from ``low`` to ``high``. In the
    pixels in which its pages tell it (``Fit.went``).

    How far off it can be decides between rows that look alike, so measure that, or make it large."""

    by: float
    low: float
    high: float

    @classmethod
    def about(cls, by: float, off: float) -> Move:
        """``by``, at most ``off`` more or less."""
        return cls(by, by - off, by + off)

    def __add__(self, other: Move) -> Move:
        return Move(self.by + other.by, self.low + other.low, self.high + other.high)

    def perhaps(self) -> Move:
        """The same when it is not certain that the list went all the way, or at all."""
        return Move(self.by, min(0.0, self.low), max(0.0, self.high))

    def unanswered(self) -> Move:
        """What is left of a move that seemed to do nothing: a game that hangs may still answer it later."""
        return replace(self.perhaps(), by=0.0)

    @property
    def sure(self) -> bool:
        """It takes a list that can go on some way. One that stands still after another move says nothing."""
        return self.low > 0 or self.high < 0

    def allows(self, went: float) -> bool:
        """Whether a list can have gone so far when nothing stopped it."""
        return self.low <= went <= self.high

    def cut_short(self, went: float) -> bool:
        """Whether a list that ``went`` so far stopped clearly before the end of the move, as at its own end. One that went
        the other way did not: that was an earlier move, answered late."""
        return 0 < went < self.low if self.by > 0 else self.high < went < 0


NO_MOVE = Move(0.0, 0.0, 0.0)
ANY_MOVE = Move(0.0, float("-inf"), float("inf"))


class NotSent(DetectionFailed):
    """No way to move the list went out: the game saw nothing of it."""


class Gap(DetectionFailed):
    """Two pages have nothing in common: what lies between them, if anything does, was passed unseen."""


@dataclass(frozen=True)
class Way:
    """One way to move a list, a drag or the wheel: ``send`` aims it from the picture it is given."""

    send: Callable[[Observation], Command]
    move: Move


def push(ops: BasicOps, seen: Observation, ways: Sequence[Way], *, action: str) -> Move:
    """Move a list once, the first of ``ways`` that goes out, and say how far that is.

    What the lists had to learn one by one:

    - Refused as stale: the picture was old. The same way is aimed again from a new one.
    - Not sent: the game saw nothing of it. The next way is tried, from a new picture.
    - Perhaps sent, or without the focus: the list may have gone any part of the way (``Move.perhaps``). Nothing else is
      sent before somebody looked.

    Fails when no way went out (``NotSent``), and the player reads why. Whether the list moved is not said here: that is
    one of the questions only its pages answer (``Join.stood``).

    That it stands still means nothing on a page that ignores one of the ways, the wheel for instance: each of those that
    work there has to have gone out for certain. ``Walk`` moves the list away and back instead."""
    looks = StaleBudget(ops, action)
    for tried, way in enumerate(ways):
        if tried:
            ops.wait(0.25)
            seen = ops.observe()
        while (command := way.send(seen)).stale:
            seen = looks.look_again()
        if not command.not_sent:
            return way.move if command.sent and not command.focus_lost else way.move.perhaps()
    raise NotSent(f"{action}失败，请确认游戏窗口在前台。")


def content_travel(px: float, thumb: tuple[int, int], view: float) -> float:
    """How far a list moves for ``px`` of its scroll thumb, whose (top, bottom) is ``thumb``: about
    ``view`` for each length of it.

    By proportion ``view`` is the height the list shows. Measure it on the list itself: the one of a slot in the
    kitchen shows 40 px more than the same list elsewhere, and goes that much further. It stays an estimate, since a
    thumb is read to a pixel, and that is 8 px of a list with a thumb of 63 and 42 with one of 12, so check it against
    what the pages show. Between thumbs of two lengths it says nothing: a list pulled past its end shortens its thumb."""
    return px * view / (thumb[1] - thumb[0] + 1)


class BesideBar(Protocol):
    """A row on a picture, and the scroll thumb that stood beside the list there, None when none showed."""

    @property
    def y(self) -> float: ...

    @property
    def thumb(self) -> tuple[int, int] | None: ...


def two_by_the_bar(one: BesideBar, other: BesideBar, view: float, pitch: float) -> bool:
    """Whether the scroll bar says that two rows are not the same one, however alike they look: from the one picture to the
    other the list went at least half a row (``pitch``) more or less than from the one to the other. ``view``: see
    ``content_travel``. Good for pages that follow each other."""
    if one.thumb is None or other.thumb is None:
        return False
    went = content_travel(other.thumb[0] - one.thumb[0], one.thumb, view)
    return abs(one.y - went - other.y) > pitch / 2


# ── where a page belongs ────────────────────────────────────────────────
@dataclass(frozen=True)
class Fit:
    """One way that a page fits to the one before it: ``rows`` rows further down, or up when below 0."""

    rows: int
    went: float  # how far down the list went then, as ``Move.by``
    # What speaks against it, for each thing both pages show: 0 when it can be the same, 1 when it looks different, as it
    # also does with the cursor over it, 2 when it is surely something else.
    against: tuple[int, ...] = ()
    still: bool = False  # the same rows stand at the same heights: the list did not move

    @property
    def unlike(self) -> int:
        """How many things look different."""
        return len(self.against) - self.against.count(0)

    @property
    def share_unlike(self) -> float:
        return self.unlike / max(1, len(self.against))


@dataclass(frozen=True)
class Join:
    """Where a page stands to the one before it: every way that both fit together, and how far the list was moved.

    One fit is an answer. With none the pages show nothing in common. Several are rows that look alike: the wrong one
    loses rows or counts them twice, and no later page shows it. Then the move may tell, as far as it is known."""

    fits: tuple[Fit, ...]
    move: Move = ANY_MOVE

    @property
    def possible(self) -> list[Fit]:
        """Those that are as good as the best one, the likeliest first: where something shows on both pages, the
        nearest to the move."""
        least = min((sum(fit.against) for fit in self.fits if fit.against), default=0)
        return sorted((fit for fit in self.fits if sum(fit.against) <= least + SLACK),
                      key=lambda fit: (not fit.against, abs(fit.went - self.move.by)))

    @property
    def certain(self) -> Fit | None:
        """The only one there is, or the only one that the whole move leads to. None when there is none or several."""
        possible = self.possible
        whole = [fit for fit in possible if self.move.allows(fit.went)] or possible
        return whole[0] if len(whole) == 1 else None

    @property
    def cut_short(self) -> bool:
        """Whether the list stopped clearly before the end of the move, as it does at its own end."""
        possible = self.possible
        return bool(possible) and self.move.cut_short(possible[0].went)

    @property
    def stood(self) -> bool | None:
        """Whether the list did not move. None when it may have, all the same: by whole rows, through rows that look
        alike. To stand still is then one fit of several, and nothing that was sent tells it from the others, since the
        game may not have answered."""
        here = next((fit for fit in self.fits if fit.still), None)
        if here is None:
            return False
        if all(fit.share_unlike > here.share_unlike for fit in self.fits if fit is not here):
            return True
        return None if here.unlike <= UNDER_CURSOR else False


# ── a list, for the walk through it ─────────────────────────────────────
class Sign(Enum):
    """What a picture shows of an end of its list."""

    NONE = "none"
    # It stands as at an end, and now and then elsewhere as well: a row where the last one comes to rest, a thumb within
    # the pixel or two to which it is read.
    CHANCE = "chance"
    # Something only an end has: room for one more row that is empty. But so has a list whose rows are still being drawn.
    PROOF = "proof"
    # The rows and the scroll bar say so, each for itself. Nothing has to be sent to make sure.
    AGREED = "agreed"


class PagedList[Page](ABC):
    """A list that shows a page at a time, as ``layers.l3.coverage.Walk`` goes through it. What is measured on each list and
    what its pictures show is here; what follows from it is there. ``tests/test_layers_paged_lists.py`` asks every one of
    them, on its drawn game, for what the walk takes on trust."""

    @abstractmethod
    def scroll(self, seen: Observation, *, upward: bool, other_way: bool, half: bool) -> Move:
        """Move it once, less than a page, aimed from ``seen`` (``push``); ``half``: about half as far. ``other_way``: the last
        move changed nothing, so go another way about it where there is one."""

    @abstractmethod
    def settle(self) -> Settled:
        """Wait until it stands still (``until_still``)."""

    @abstractmethod
    def page(self, seen: Observation) -> Page:
        """What the picture shows of it. Raises ``DetectionFailed`` when the game shows something else by now."""

    @abstractmethod
    def fits(self, before: Page, after: Page) -> tuple[Fit, ...]:
        """Every way that ``after`` fits to ``before``, standing still included. None when they show nothing in common."""

    @abstractmethod
    def sign(self, seen: Observation, page: Page, *, top: bool) -> Sign:
        """What the picture shows of the ``top`` of the list, or of its end. A list that fits on one page shows both only
        by the room below its last row, since nothing can be moved there."""

    def prefer_other_way(self) -> None:
        """The other way moved the list: use it from now on."""

    def is_current(self, seen: Observation) -> bool:
        """Whether nothing was sent since that picture (``BasicOps.is_current``). Asked before the walk goes on, so that it looks
        again when something was done on a page. Needed only where that happens."""
        return True


def part_of_track(thumb: tuple[int, int], track: tuple[float, float], off: float) -> tuple[float, float]:
    """The part of a list that its scroll thumb leaves in view (``RowList.part_shown``). It is read wrong by up to ``off``
    pixels, so one that is so near an end of its ``track`` counts as there."""
    (top, bottom), (first, last) = thumb, track
    return (0 if top <= first + off else (top - first) / (last - first),
            1 if bottom >= last - off else (bottom - first) / (last - first))


class RowAt(Protocol):
    @property
    def y(self) -> float: ...


class RowList[Row: RowAt](PagedList[Sequence[Row]]):
    """A list of rows, one below the other. A page has those that show whole, from the top. Find them by their frames where
    they have some, not by what is read on them: a row that is missing leaves room, and then the list does not count as
    read whole."""

    pitch: float  # from one row to the next
    shared: int   # so many of the things that ``against`` compares have to be on two pages, or all when they show fewer

    @abstractmethod
    def against(self, one: Row, other: Row) -> Sequence[int]:
        """What speaks against two rows being the same one, for each thing they show (``Fit.against``)."""

    @abstractmethod
    def rests(self, seen: Observation) -> tuple[float, float]:
        """Where the first row stands when the list is at its top, and the last one when a list longer than the page is at
        its end."""

    @abstractmethod
    def room_below(self, seen: Observation, page: Sequence[Row]) -> bool:
        """Whether the picture shows room for one more row after the last one, and nothing there."""

    def part_shown(self, seen: Observation) -> tuple[float, float] | None:
        """Which part of the list the page is by its scroll bar (``part_of_track``), from 0 at the top to 1 at the end: all of
        it, ``(0, 1)``, where such lists have a bar and this one has none. None when no bar tells."""
        return None

    def sign(self, seen: Observation, page: Sequence[Row], *, top: bool) -> Sign:
        first, last = self.rests(seen)
        rests = bool(page) and abs(page[0].y - first if top else page[-1].y - last) <= RESTING
        shown = self.part_shown(seen)
        if shown is None or shown == (0, 1):
            if self.room_below(seen, page):
                return Sign.AGREED if shown and page else Sign.PROOF  # a page without a row may not be drawn yet
            return Sign.CHANCE if rests else Sign.NONE  # a bar that does not show can be hidden as well
        if shown[0] > 0 if top else shown[1] < 1:
            return Sign.NONE
        return Sign.AGREED if rests else Sign.CHANCE

    def has_outermost(self, seen: Observation, page: Sequence[Row], *, top: bool) -> bool:
        """Whether the page of a list at its ``top`` has the first row, or that of one at its end the last row."""
        first, last = self.rests(seen)
        if top and page:
            return page[0].y < first + self.pitch / 2
        return bool(page) and page[-1].y > last - self.pitch / 2 or self.room_below(seen, page)

    def fits(self, before: Sequence[Row], after: Sequence[Row]) -> tuple[Fit, ...]:
        if not before or not after:
            return () if before or after else (Fit(0, 0.0, still=True),)
        one, other, went = self.numbered(before), self.numbered(after), before[0].y - after[0].y
        still = one.keys() == other.keys() and abs(went) <= RESTING
        return tuple(replace(fit, still=still and fit.rows == 0) for fit in self.lay_over(one, other, went))

    def numbered(self, page: Sequence[Row]) -> dict[int, Row]:
        """The rows of a page by their number on it, from 0."""
        return {round((row.y - page[0].y) / self.pitch): row for row in page}

    def lay_over(self, known: Mapping[int, Row], page: Mapping[int, Row], went: float) -> list[Fit]:
        """Every number of the ``known`` rows that the ``page`` can begin with. ``went``: how far the list went when that is
        0. Two of three things that both show have to look the same."""
        against = {rows: tuple(mark for number, row in page.items() if rows + number in known
                               for mark in self.against(known[rows + number], row))
                   for rows in range(-max(page), max(known) + 1)}
        enough = max(1, min(self.shared, max(len(marks) for marks in against.values())))
        fits = {rows: marks for rows, marks in against.items()
                if len(marks) >= enough and 3 * (len(marks) - marks.count(0)) <= len(marks)}
        if fits:  # in rows that look alike it may as well be further off, where both share too little to tell
            fits |= {rows: () for rows, marks in against.items() if len(marks) < enough and not any(marks)}
        return [Fit(rows, went + rows * self.pitch, marks) for rows, marks in fits.items()]


class JoinedRows[Row: RowAt]:
    """The rows of a list, joined from its pages top to bottom, with every view of each. Iterate it for the views of a
    row and whether it is certain that there is just this one.

    A page is compared with all rows known so far. Where it fits in several ways, the one nearest to how far the list was
    moved counts, and the rows it shares are ``loose``: there may be more or fewer of them. They are

    - for good, when it fits twice within what the move can be off;
    - until the list goes on further down, when it fits twice on the way there: its end may have cut the move short.
      A page that is no further down, as after the list was moved away and back, does not say that it did not."""

    def __init__(self, first: Sequence[Row], paged: RowList[Row], name: str):
        """``first``: the page at the top. ``name``: what the player calls the list."""
        self.views: list[list[Row]] = []  # of a row that no page could read: none
        self._paged, self._name = paged, name
        # The page that had a certain place last, the row it begins with, and what was sent since.
        self._page, self._top, self._since = first, 0, NO_MOVE
        self._open: set[int] = set()
        self._last = range(0)  # what is loose only until the list goes on
        self._take(first, 0, further=True)

    def __iter__(self) -> Iterator[tuple[list[Row], bool]]:
        loose = self.loose
        return ((views, index not in loose) for index, views in enumerate(self.views) if views)

    @property
    def loose(self) -> frozenset[int]:
        return frozenset(self._open.union(self._last))

    @property
    def top(self) -> int:
        """The row that the page taken last begins with."""
        return self._top

    def at(self, y: float) -> int | None:
        """The row that stands at the height ``y`` of the page taken last. None between two rows."""
        if not self._page:
            return None
        rows = (y - self._page[0].y) / self._paged.pitch
        return self._top + round(rows) if abs(rows - round(rows)) <= OFF_ROW else None

    def add(self, page: Sequence[Row], move: Move) -> None:
        """Take over the next page further down, after ``move``."""
        possible = self._join(page, move).possible
        if not possible:
            raise Gap(f"{self._name}两屏之间接不上，请不要操作游戏，保持窗口大小不变后重试。")
        likeliest, *others = possible
        first, known = likeliest.rows, len(self.views)

        def in_doubt(others: Sequence[Fit]) -> range:
            """The rows of the page that were known, if it may as well belong where ``others`` have it."""
            lowest, rows = min(fit.rows for fit in (likeliest, *others)), max(self._paged.numbered(page)) + 1
            return range(first, first + min(rows, known - lowest) if others else first)

        if likeliest.went <= 0:
            self._open.update(self._last)
        self._open.update(in_doubt([fit for fit in others if move.allows(fit.went) or not move.allows(likeliest.went)]))
        self._last = in_doubt([fit for fit in others if -RESTING <= fit.went <= move.high])
        self._page, self._top = page, first
        self._take(page, first, further=likeliest.went > 0)

    def _take(self, page: Sequence[Row], first: int, *, further: bool) -> None:
        """The views of a page that begins with the row ``first``. One that is no ``further`` down shows old rows, but one
        of them may have come late."""
        for index, row in ((first + number, row) for number, row in self._paged.numbered(page).items()):
            self.views += [[] for _ in range(index + 1 - len(self.views))]
            if index >= 0 and (further or not self.views[index]):
                self.views[index].append(row)

    def again(self, page: Sequence[Row]) -> None:
        """The page taken last on a later picture: what was done on it may have changed how its rows look, not where they are."""
        for row in page:
            index = self.at(row.y)
            if index is not None and 0 <= index < len(self.views) and self.views[index]:
                self.views[index][-1] = row

    def find(self, page: Sequence[Row], move: Move) -> int | None:
        """The row that ``page`` begins with, seen again on the way back up after ``move``. None when that is not
        certain."""
        self._since += move
        fit = self._join(page, self._since).certain
        if fit is None or fit.rows < 0:
            return None
        self._page, self._top, self._since = page, fit.rows, NO_MOVE
        return fit.rows

    def _join(self, page: Sequence[Row], move: Move) -> Join:
        """Every way that ``page`` fits to the rows known so far; ``Fit.rows`` is the one it begins with. Below 0 only when
        nothing else fits: above a first page that was not the top."""
        if not page or not self._page:
            return Join((), move)
        paged = self._paged
        # From the page before on, and as far above it as the list can have gone.
        above = max(0, self._top + math.floor(min(0.0, move.low) / paged.pitch) - 1)
        known = {index: views[-1] for index, views in enumerate(self.views[above:]) if views}
        went = self._page[0].y + (above - self._top) * paged.pitch - page[0].y
        fits = tuple(replace(fit, rows=above + fit.rows) for fit in paged.lay_over(known, paged.numbered(page), went))
        return Join(tuple(fit for fit in fits if fit.rows >= 0) or fits, move)

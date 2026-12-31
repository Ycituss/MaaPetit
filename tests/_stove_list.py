"""How a list of the stove moves in the tests, as the recordings show it (2026-12-18). There is one of it for all of them, with a
picture (``tests/drawn_lists``) or without one (``KitchenList``, ``KitchenCards``).

It goes as far as its thumb is dragged. By hand it goes as far as the cursor, less the first pixels, and pulled past its end it
springs back: on the first picture after that it still stands too far, and its thumb is shorter. One that was just opened shows
nothing on the first picture, while the thumb stands where that of the last list stood.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from types import SimpleNamespace
from typing import Any
import zlib

import cv2
import numpy as np

from obsyc.agent.cooking.ingredients.l2.stack_list import StackList
from obsyc.agent.cooking.recipes.l2.card_list import THUMB_OFF, THUMB_TRACK, CardList
from obsyc.agent.cooking.vision.ingredient_grid import (
    COLUMN_X,
    FIRST_ROW_Y,
    FREE_LIST,
    PICTURE,
    RING_RADIUS,
    ROW_PITCH,
    TRACK_X,
    ListLayout,
    StackRow,
)
from obsyc.agent.cooking.vision.recipe_cards import CARD_ROW_PITCH, CardRow
from obsyc.agent.cooking.vision.recipe_cards import FIRST_ROW_Y as CARDS_FIRST
from obsyc.agent.layers.l1 import Command, Observation, Sent
from obsyc.agent.layers.l2.paging import part_of_track

LOST = 14  # px at the start of a drag by hand, on which nothing moves
Thumb = tuple[int, int]


@dataclass(frozen=True)
class Shown:
    """How the list stands on a picture."""

    at: float  # px below its top
    thumb: Thumb | None
    empty: bool = False
    inputs: int = -1


class StoveList:
    """``end``: how far down it goes. ``view``: how far that is for each length of its thumb, on the ``track``."""

    def __init__(self, end: Callable[[], float], view: float, track: tuple[float, float]):
        self._end, self._view, self._track = end, view, track
        self.at = 0.0
        self.drags = 0
        self.answer: Callable[[int, float], float] = lambda nth, by: by  # how far it goes when the nth drag is one of ``by``
        self.stops = 0.0  # it only comes to rest at multiples of that
        self._over = 0.0  # how much too far it still stands
        self._last: list[Thumb | None] = []  # the thumb of the list before this one, for one more picture

    @property
    def end(self) -> float:
        return max(0.0, self._end())

    def renew(self) -> None:
        """Another list opens, from its top."""
        self._last, self.at, self._over = [self.thumb()], 0.0, 0.0

    def thumb(self, at: float | None = None) -> Thumb | None:
        """The first and the last pixel of the thumb. None for a list that fits on the page."""
        end, (top, bottom), at = self.end, self._track, self.at if at is None else at
        if not end:
            return None
        track, over = bottom - top, max(0.0, -at, at - end)
        length = track * max(0.0, self._view - over) / (end + self._view)
        start = top + (track - length) * min(1.0, max(0.0, at / end))
        return round(start), round(start + length) - 1

    def drag_thumb(self, down: float) -> None:
        """The cursor went ``down`` with the thumb."""
        self._go(down * (self.end + self._view) / (self._track[1] - self._track[0]), springs=False)

    def drag(self, up: float) -> None:
        """The cursor went ``up`` with the list."""
        self._go(max(0.0, abs(up) - LOST) * (1 if up > 0 else -1), springs=True)

    def _go(self, by: float, *, springs: bool) -> None:
        self.drags += 1
        want = self.at + self.answer(self.drags, by)
        self.at = min(self.end, max(0.0, round(want / self.stops) * self.stops if self.stops else want))
        self._over = 0.3 * (want - self.at) if springs and not 0 <= want <= self.end else 0.0

    def look(self) -> Shown:
        over, self._over = self._over, 0.0
        if self._last:
            return Shown(self.at, self._last.pop(), empty=True)
        return Shown(self.at + over, self.thumb(self.at + over))


# ── without a picture ───────────────────────────────────────────────────
@lru_cache(4096)
def picture_of(thing: Hashable) -> np.ndarray:
    """What something in a list looks like: another one for each, and none of them with the colours of the paper."""
    small = np.random.default_rng(zlib.crc32(repr(thing).encode())).integers(0, 190, (6, 6, 3), np.uint8)
    return cv2.resize(small, (2 * PICTURE, 2 * PICTURE), interpolation=cv2.INTER_LINEAR)


class Unseen:
    """The L1 of a list in a kitchen of the tests that draws nothing: the pictures are left out, the rest is the list's own.
    ``host`` is that kitchen: it takes the pictures, and has ``stopped`` and ``log``."""

    def __init__(self, host: Any, game: StoveList, inputs: Callable[[], int] = lambda: 0):
        """``inputs``: how many the host has had."""
        self._host, self.game, self._inputs = host, game, inputs
        self.turns: list[str] = []  # "up", "down", "top" and "seek"
        self.settles = 0
        self.bar_reads = True
        self.pictures: dict[int, Shown] = {}

    @property
    def at(self) -> float:
        return self.game.at

    @property
    def stopped(self) -> bool:
        return self._host.stopped

    def log(self, text: str) -> None:
        self._host.log(text)

    def wait(self, seconds: float) -> None:
        pass  # the clocks of the kitchens are for what they are asked about

    def observe(self) -> Observation:
        seen, shown = self._host.observe(), self.game.look()
        self.pictures[seen.seq] = Shown(shown.at, shown.thumb if self.bar_reads else None, shown.empty, self.game.drags + self._inputs())
        return seen

    def shown(self, seen: Observation) -> Shown:
        """One that the host took by itself shows the list as it stands."""
        return self.pictures.get(seen.seq) or Shown(self.game.at, self.game.thumb() if self.bar_reads else None)

    def is_current(self, seen: Observation) -> bool:
        return self.shown(seen).inputs in (-1, self.game.drags + self._inputs())

    def drag(self, start: tuple[int, int], end: tuple[int, int], *, duration_ms: int, end_hold_ms: int = 0, basis: Observation) -> Command:
        if not self.is_current(basis):
            return Command(Sent.NOT_SENT, stale=True)
        if start[0] == TRACK_X:
            thumb = self.game.thumb()
            assert thumb is not None and thumb[0] <= start[1] <= thumb[1], "beside the thumb"
            self.game.drag_thumb(end[1] - start[1])
        else:
            self.game.drag(start[1] - end[1])
        return Command(Sent.SENT)

    def native_wheel(self, x: int, y: int, *, delta: int, basis: Observation) -> Command:
        return Command(Sent.SENT)  # a slot's list was never moved by it

    def scroll(self, seen: Observation, *, upward: bool, other_way: bool, half: bool) -> Any:
        self.turns.append("up" if upward else "down")
        return super().scroll(seen, upward=upward, other_way=other_way, half=half)  # type: ignore[misc]

    def settle(self) -> Any:
        self.settles += 1
        return super().settle()  # type: ignore[misc]


Stacks = Mapping[int, Hashable]  # by column, what tells a stack from another one


def distinct(count: int) -> list[Stacks]:
    """So many rows, no two of whose stacks look alike."""
    return [{column: (row, column) for column in range(len(COLUMN_X))} for row in range(count)]


class KitchenList(Unseen, StackList):
    """The list of stacks."""

    def __init__(self, host: Any, rows: Callable[[], Sequence[Stacks]], *, layout: ListLayout = FREE_LIST, first: float = FIRST_ROW_Y,
                 end: Callable[[], float] | None = None, inputs: Callable[[], int] = lambda: 0):
        """``rows``: those of the list as it is now. ``first``: where the first one rests. ``end``: how far down the list goes,
        else until its last row rests as ``layout`` says."""
        StackList.__init__(self, self, SimpleNamespace(list_layout=layout))  # type: ignore[arg-type]
        end = end or (lambda: first + (len(rows()) - 1) * ROW_PITCH - layout.rests[1])
        Unseen.__init__(self, host, StoveList(end, layout.scroll_view, (layout.track[0], layout.track[1] + 1)), inputs)
        self._rows, self._first = rows, first
        self.drift = 0  # so many stops off lands a leap back to a page

    # ── what a picture shows ────────────────────────────────────────────
    def rows_on(self, seen: Observation) -> list[tuple[int, float, Stacks]]:
        """The rows of which something shows on a picture: number, height and stacks."""
        shown, (top, bottom) = self.shown(seen), self.layout.view
        heights = ((number, self._first + number * ROW_PITCH - shown.at, row) for number, row in enumerate(self._rows()))
        return [] if shown.empty else [(number, y, row) for number, y, row in heights if top - RING_RADIUS < y < bottom + RING_RADIUS]

    def thumb(self, seen: Observation) -> Thumb | None:
        return self.shown(seen).thumb

    def page(self, seen: Observation) -> Sequence[StackRow]:
        (top, bottom), thumb = self.layout.view, self.thumb(seen)
        return [StackRow(y, {column: picture_of(stack) for column, stack in row.items()}, thumb)
                for _, y, row in self.rows_on(seen) if row and top <= y - RING_RADIUS + 2 and y + RING_RADIUS - 2 <= bottom]

    def rests(self, seen: Observation) -> tuple[float, float]:
        return self._first, self._first + (len(self._rows()) - 1) * ROW_PITCH - self.game.end if self.game.end else self.layout.rests[1]

    def room_below(self, seen: Observation, page: Sequence[StackRow]) -> bool:
        if not page:
            return not self._rows()
        shows = page[-1].y + ROW_PITCH - RING_RADIUS / 2 <= self.layout.view[1]
        last, y, _ = self.rows_on(seen)[-1]
        return shows and last == len(self._rows()) - 1 and y == page[-1].y

    def part_shown(self, seen: Observation) -> tuple[float, float] | None:
        if self.shown(seen).thumb is None:
            return (0, 1) if self.bar_reads else None
        return super().part_shown(seen)

    # ── what the tests ask ──────────────────────────────────────────────
    def to_top(self, seen: Observation) -> Observation:
        drags, seen = self.game.drags, super().to_top(seen)
        self.turns += ["top"] * (self.game.drags > drags)
        return seen

    def back_to(self, seen: Observation, top: int, *, before: int = 0) -> Observation:
        drags, seen = self.game.drags, super().back_to(seen, top, before=before)
        if self.game.drags > drags:
            self.turns.append("seek")
            if self.drift:
                self.game.at = min(self.game.end, max(0.0, self.game.at + self.drift * self.game.stops))
                seen = self.settle().latest
        return seen


class KitchenCards(Unseen, CardList):
    """The list of recipe cards. Every page has two rows of three, and a turn goes one row on."""

    def __init__(self, host: Any, pages: Callable[[], int], *, inputs: Callable[[], int] = lambda: 0):
        CardList.__init__(self, self, lambda seen: self.rows_on(seen))  # type: ignore[arg-type]
        Unseen.__init__(self, host, StoveList(lambda: (pages() - 1) * CARD_ROW_PITCH, 572, (86, 658)), inputs)
        self._count = pages
        self.game.answer = lambda nth, by: CARD_ROW_PITCH * (1 if by > 0 else -1)
        self.game.stops = CARD_ROW_PITCH

    def page_on(self, seen: Observation) -> int:
        return round(self.shown(seen).at / CARD_ROW_PITCH)

    def rows_on(self, seen: Observation) -> Sequence[CardRow]:
        shown = self.shown(seen)
        return [CardRow(CARDS_FIRST + row * CARD_ROW_PITCH - shown.at, {column: picture_of((row, column)) for column in range(3)}, shown.thumb)
                for row in range(self._count() + 1) if -9 <= row * CARD_ROW_PITCH - shown.at <= 1.5 * CARD_ROW_PITCH and not shown.empty]

    def rests(self, seen: Observation) -> tuple[float, float]:
        return CARDS_FIRST, CARDS_FIRST + CARD_ROW_PITCH

    def room_below(self, seen: Observation, page: Sequence[CardRow]) -> bool:
        return self._count() == 1 and self.bar_reads

    def part_shown(self, seen: Observation) -> tuple[float, float] | None:
        thumb = self.shown(seen).thumb
        return part_of_track(thumb, THUMB_TRACK, THUMB_OFF) if thumb is not None else (0, 1) if self.bar_reads else None

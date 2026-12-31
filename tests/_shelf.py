"""A list of texts that shows some of its rows at a time: what the lists of the game have in common, without a picture."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from obsyc.agent.layers.l1 import Observation
from obsyc.agent.layers.l2.paging import Move, RowList, Settled, part_of_track

PITCH, SHOWN = 70, 7  # of the rows, and how many of them a page shows


@dataclass(frozen=True)
class Row:
    y: float
    text: str


def page(texts: Sequence[str], at: float = 0.0) -> list[Row]:
    """The whole rows that a list of ``texts`` shows after it went ``at`` pixels down."""
    return [Row(index * PITCH - at, text) for index, text in enumerate(texts) if 0 <= index * PITCH - at <= (SHOWN - 1) * PITCH]


def different(count: int) -> list[str]:
    return [chr(ord("a") + index % 26) + chr(ord("a") + (index + index // 26) % 26) for index in range(count)]


class Shelf(RowList[Row]):
    """``answer`` says how far the list goes when its nth move is one of ``by`` pixels; how far it is down, is its picture."""

    pitch, shared = PITCH, 3

    def __init__(self, texts: Sequence[str] = (), answer: Callable[[int, float], float] = lambda nth, by: by, *,
                 at: float = 0.0, off: float = 34, rough: float = 0.0, padding: float = 0.0, bar: float | None = None):
        """``off``: how far off it says a move can be. ``rough``: how wrong it is about where its ends come to rest, and
        then they never show. ``padding``: the room below its last row. ``bar``: a scroll bar stands beside it, and its thumb
        is read as at an end when the list is so many pixels short of it."""
        self.texts, self.at = list(texts), at
        self.end = max(0.0, (len(texts) - SHOWN) * PITCH + padding)
        self._answer, self._off, self._rough, self._bar = answer, off, rough, bar
        self.moves: list[float] = []
        self.glides = 0.0    # what it still goes after the wait for it is over
        self.unsure: set[int] = set()  # moves that may not have been sent
        self.unread: set[int] = set()  # rows that no picture tells
        self.halves = True   # it can be moved half a page
        self.touched = False  # something was done on it since the last picture

    def go(self, by: float) -> None:
        self.at = min(self.end, max(0.0, self.at + by))

    def scroll(self, seen: Observation, *, upward: bool, other_way: bool, half: bool) -> Move:
        by = (-1 if upward else 1) * PITCH * (2 if half and self.halves else 4)
        self.go(self.glides)
        self.glides = 0.0
        self.moves.append(by)
        self.go(self._answer(len(self.moves), by))
        move = Move.about(by, self._off)
        return move.perhaps() if len(self.moves) in self.unsure else move

    def is_current(self, seen: Observation) -> bool:
        return not self.touched

    def settle(self) -> Settled:
        self.touched = False
        return Settled(Observation(np.array([self.at])), not self.glides, 1)

    def page(self, seen: Observation) -> list[Row]:
        at = float(seen.frame[0])
        return [row for row in page(self.texts, at) if round((row.y + at) / PITCH) not in self.unread]

    def against(self, one: Row, other: Row) -> list[int]:
        return [int(a != b) for a, b in zip(one.text, other.text)]

    def rests(self, seen: Observation) -> tuple[float, float]:
        return self._rough, (SHOWN - 1) * PITCH + self._rough

    def part_shown(self, seen: Observation) -> tuple[float, float] | None:
        if self._bar is None:
            return None
        at, view = float(seen.frame[0]), SHOWN * PITCH
        return part_of_track((round(at), round(at + view)), (0, self.end + view), self._bar) if self.end else (0, 1)

    def room_below(self, seen: Observation, page: Sequence[Row]) -> bool:
        below = page[-1].y + PITCH if page else 0.0
        return below <= (SHOWN - 1) * PITCH and round((below + float(seen.frame[0])) / PITCH) >= len(self.texts)

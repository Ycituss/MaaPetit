"""L2 for turning the stove's recipe list (菜谱目录). What a card is, and which dish, is read in ``recipe_list``."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from obsyc.agent.cooking.vision.recipe_cards import (
    CARD_ROW_PITCH,
    FIRST_ROW_Y,
    LAST_ROW_FOOT,
    LIST_FOOT,
    LIST_TOP,
    CardRow,
    begins_a_card,
    recipe_thumb,
    same_picture,
)
from obsyc.agent.layers.l1 import BasicOps, Command, Observation
from obsyc.agent.layers.l2.paging import Move, RowList, Settled, Way, part_of_track, push, two_by_the_bar, until_still
from obsyc.agent.layers.task import Task
from obsyc.agent.task_control import TaskStopped

# ``recipe_thumb`` reads the thumb on a track of this length in windows of every shape. It is translucent, and before a bright
# background its ends are hidden: so far from an end of the track it counts as there. A row at rest has to say so as well.
THUMB_TRACK, THUMB_OFF = (86, 657), 12
# Between two columns of cards, for a page and for half of one. The list loses the first pixels of a drag, then it goes as far
# as the cursor (recorded 2026-12-18). The hold keeps it from gliding on. A page leaves a whole row of the one before.
DRAG_X, DRAG_DOWN, DRAG_UP = 163, (535, 260), (180, 455)
DRAG_LOST, DRAG_OFF = 14, 40
# The wheel, in the foreground where the system has that. How far it goes was never measured, and differs between systems.
WHEEL_AT, WHEEL_DELTA, WHEEL_TICKS, WHEEL_MOVE = (230, 375), 480, 3, Move(260, 60, 460)


class CardList(RowList[CardRow]):
    """The open tab of the recipe list. Holds only an L1 ``BasicOps``; ``rows`` finds those on a picture."""

    pitch, shared = CARD_ROW_PITCH, 2  # in cards

    def __init__(self, ops: BasicOps, rows: Callable[[Observation], Sequence[CardRow]]):
        self._ops = ops
        self.task: Task = ops
        self._rows = rows
        self._wheel = False  # it moved the list when a drag did not

    def _check(self) -> None:
        if self._ops.stopped:
            raise TaskStopped("任务已停止")

    # ── what a picture shows ────────────────────────────────────────────
    def page(self, seen: Observation) -> Sequence[CardRow]:
        return self._rows(seen)

    def against(self, one: CardRow, other: CardRow) -> Sequence[int]:
        both = one.cards.keys() & other.cards.keys()
        if two_by_the_bar(one, other, THUMB_TRACK[1] - THUMB_TRACK[0] + 1, self.pitch):  # as locked cards are, all of them
            return [2] * len(both)
        return [2 if (one.cards[column] is None) != (other.cards[column] is None) else
                int(not same_picture(one.cards[column], other.cards[column])) for column in both]

    def rests(self, seen: Observation) -> tuple[float, float]:
        return FIRST_ROW_Y, 720 / seen.scales[1] - LAST_ROW_FOOT

    def room_below(self, seen: Observation, page: Sequence[CardRow]) -> bool:
        """No card begins where the next row would, as far as that is in sight."""
        after = page[-1].y + CARD_ROW_PITCH if page else FIRST_ROW_Y
        in_sight = after - FIRST_ROW_Y + LIST_TOP <= 720 / seen.scales[1] - LIST_FOOT - 20
        return in_sight and not begins_a_card(seen.frame, seen.scales, after)

    def part_shown(self, seen: Observation) -> tuple[float, float] | None:
        """No thumb shows beside a tab whose cards fit on the page (秘制 with few of them)."""
        thumb = recipe_thumb(seen.frame, seen.scales)
        return (0, 1) if thumb is None else part_of_track(thumb, THUMB_TRACK, THUMB_OFF)

    # ── moving it ───────────────────────────────────────────────────────
    def scroll(self, seen: Observation, *, upward: bool, other_way: bool, half: bool) -> Move:
        drag, wheels = self._drag(upward, half), self._wheels(upward, half)
        by_wheel = not self._wheel if other_way else self._wheel
        return push(self._ops, seen, (*wheels, drag) if by_wheel else (drag, *wheels), action="翻动菜谱列表")

    def prefer_other_way(self) -> None:
        self._wheel = not self._wheel

    def _drag(self, upward: bool, half: bool) -> Way:
        start, end = DRAG_UP if upward else DRAG_DOWN
        end = (start + end) // 2 if half else end

        def send(now: Observation) -> Command:
            self._check()
            return self._ops.drag(now.panel_point(DRAG_X, start), now.panel_point(DRAG_X, end),
                                  duration_ms=310, end_hold_ms=120, basis=now)

        goes = abs(start - end) - DRAG_LOST
        return Way(send, Move.about(-goes if upward else goes, DRAG_OFF))

    def _wheels(self, upward: bool, half: bool) -> tuple[Way, Way]:
        share, way = 0.5 if half else 1.0, -1 if upward else 1
        low, high = sorted((share * way * WHEEL_MOVE.low, share * way * WHEEL_MOVE.high))
        move = Move(share * way * WHEEL_MOVE.by, low, high)

        def foreground(now: Observation) -> Command:
            self._check()
            return self._ops.native_wheel(*now.panel_point(*WHEEL_AT), delta=round(-way * share * WHEEL_DELTA), basis=now)

        def ordinary(now: Observation) -> Command:
            self._check()
            return self._ops.wheel(*now.panel_point(*WHEEL_AT), dy=-way * 120, ticks=max(1, int(share * WHEEL_TICKS)), basis=now)

        return Way(foreground, move), Way(ordinary, move)

    # ── waiting for it ──────────────────────────────────────────────────
    def settle(self) -> Settled:
        """Its cards come up one after the other when a tab opens, and it springs back when it was pulled past its end."""
        return until_still(self._ops.observe(), self._next_look, self._place, most=10)

    def _next_look(self) -> Observation:
        self._check()
        self._ops.wait(0.1)
        return self._ops.observe()

    def _place(self, seen: Observation) -> list[tuple[int, ...]]:
        """Not by the thumb: its ends come and go before the scene."""
        return [(round(row.y), *sorted(row.cards)) for row in self.page(seen)]

    def is_current(self, seen: Observation) -> bool:
        """Whether nothing was sent since that picture was taken."""
        return self._ops.is_current(seen)

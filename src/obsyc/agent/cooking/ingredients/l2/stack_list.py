"""L2 for turning the list of stacks that the cooking screens share: free cooking, a slot and the 探索菜肴 page draw it, each
where its ``ListLayout`` says. Whoever goes through it does so with ``ingredients.l3.stack_reader``; what a stack is and how
many are in it is read in ``ingredient_list`` and ``slots.l2.picker``."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from obsyc.agent.cooking.screen.l2.cooking_page import CookingPages
from obsyc.agent.cooking.vision.ingredient_grid import (
    MIN_THUMB_DRAG,
    ROW_PITCH,
    TRACK_X,
    ListLayout,
    StackRow,
    list_thumb,
    nothing_below,
    same_picture,
    stack_rows,
    thumb_step,
    track_absent,
)
from obsyc.agent.layers.l1 import BasicOps, Command, Observation
from obsyc.agent.layers.l2.closed_loop import StaleBudget
from obsyc.agent.layers.l2.paging import (
    Move,
    RowList,
    Settled,
    Way,
    content_travel,
    part_of_track,
    push,
    two_by_the_bar,
    until_still,
)
from obsyc.agent.layers.task import Task
from obsyc.agent.task_control import TaskStopped

ACTION = "翻动食材列表"
THUMB_OFF = 2  # px of the thumb: so near an end of its track it is there
# By hand between two columns of discs, for a page and for half of one. The list loses the first pixels of a drag, then it
# goes as far as the cursor (recorded 2026-12-18). The hold keeps it from gliding on.
HAND_X, HAND_FROM, HAND_PAGE, HAND_HALF = 237, 550, 300, 150
HAND_LOST, HAND_OFF = 14, 50
# A page seen before is found again by dragging the thumb back to where it stood (``back_to``), this many thumb px higher: a
# thumb px moves the content about 8 px, so the stack lands a little lower in the view, where the way down from there still
# meets it should the drag fall short.
BACK_MARGIN = 4


class StackList(RowList[StackRow]):
    """The list of stacks that is open. Holds only an L1 ``BasicOps`` and the pages of the screen, which know where it lies."""

    pitch, shared = ROW_PITCH, 3  # in stacks

    def __init__(self, ops: BasicOps, cooking_pages: CookingPages):
        self._ops = ops
        self.task: Task = ops
        self._pages = cooking_pages
        self._by_hand = False  # a drag of the list moved it when one of its thumb did not
        self.moved = 0  # times so far, for the log

    @property
    def layout(self) -> ListLayout:
        return self._pages.list_layout

    def _check(self) -> None:
        if self._ops.stopped:
            raise TaskStopped("任务已停止")

    # ── what a picture shows ────────────────────────────────────────────
    def thumb(self, seen: Observation) -> tuple[int, int] | None:
        """The scroll thumb as (top, bottom) in panel px, None when none shows."""
        return list_thumb(seen.panel(), self.layout)

    def at_top(self, seen: Observation) -> bool:
        """The list is at its top as far as its thumb tells, or it has none."""
        thumb = self.thumb(seen)
        return thumb is None or thumb[0] <= self.layout.track[0]

    def page(self, seen: Observation) -> Sequence[StackRow]:
        return stack_rows(seen.panel(), self.layout)

    def against(self, one: StackRow, other: StackRow) -> Sequence[int]:
        both = one.stacks.keys() & other.stacks.keys()
        if two_by_the_bar(one, other, self.layout.scroll_view, self.pitch):
            return [2] * len(both)
        return [int(not same_picture(one.stacks[column], other.stacks[column])) for column in both]

    def rests(self, seen: Observation) -> tuple[float, float]:
        return self.layout.rests

    def room_below(self, seen: Observation, page: Sequence[StackRow]) -> bool:
        return nothing_below(seen.panel(), page, self.layout)

    def part_shown(self, seen: Observation) -> tuple[float, float] | None:
        thumb = self.thumb(seen)
        if thumb is not None:
            return part_of_track(thumb, self.layout.track, THUMB_OFF)
        return (0, 1) if track_absent(seen.panel(), self.layout) else None

    # ── moving it ───────────────────────────────────────────────────────
    def scroll(self, seen: Observation, *, upward: bool, other_way: bool, half: bool) -> Move:
        """By its thumb, which takes it as far as the thumb goes, or by hand. The list ignores the wheel on some setups, and
        that of a slot on all of them (realtest 2026-12-19)."""
        thumb, hand = self.thumb(seen), self._hand(upward, half)
        by_thumb = hand if thumb is None else self._thumb(thumb, upward, half)
        usual, other = (hand, by_thumb) if self._by_hand else (by_thumb, hand)
        self.moved += 1
        return push(self._ops, seen, (other, usual) if other_way else (usual, other), action=ACTION)

    def prefer_other_way(self) -> None:
        self._by_hand = not self._by_hand

    def _thumb(self, thumb: tuple[int, int], upward: bool, half: bool) -> Way:
        length = thumb[1] - thumb[0] + 1
        page = thumb_step(length, self.layout) // (2 if half else 1)
        (top, bottom), middle = self.layout.track, sum(thumb) // 2
        step = max(top - 5 - middle, -page) if upward else min(bottom - middle, page)

        def send(now: Observation) -> Command:
            self._check()
            return self._drag_thumb(now, self.thumb(now) or thumb, step)

        return Way(send, Move.about(content_travel(step, thumb, self.layout.scroll_view), ROW_PITCH))

    def _drag_thumb(self, seen: Observation, thumb: tuple[int, int], by: int) -> Command:
        middle = sum(thumb) // 2
        return self._ops.drag(seen.panel_point(TRACK_X, middle), seen.panel_point(TRACK_X, middle + by),
                              duration_ms=450, basis=seen)

    def _hand(self, upward: bool, half: bool) -> Way:
        goes = HAND_HALF if half else HAND_PAGE
        start = HAND_FROM + self.layout.top
        ends = start, start - goes - HAND_LOST

        def send(now: Observation) -> Command:
            self._check()
            begin, end = (now.panel_point(HAND_X, y) for y in (ends[::-1] if upward else ends))
            return self._ops.drag(begin, end, duration_ms=520, end_hold_ms=120, basis=now)

        return Way(send, Move.about(-goes if upward else goes, HAND_OFF))

    # ── a leap, where nobody reads what it passes ───────────────────────
    def to_top(self, seen: Observation) -> Observation:
        """Drag the thumb to the top of its track. Whether the list came there only the walk through it says."""
        top = self.layout.track[0]
        return self._leap(seen, lambda first, last: None if first <= top else top - 5 - (first + last) // 2)

    def back_to(self, seen: Observation, top: int, *, before: int = 0) -> Observation:
        """Drag the thumb back to a page seen before, whose thumb top was ``top``: ``BACK_MARGIN`` higher, and ``before`` pages
        higher still.

        A drag shorter than ``MIN_THUMB_DRAG`` may not register: a target that close below is left as it is (the way down
        meets it), one above is passed by that much. Nothing here checks what the page shows: the caller looks for what he
        came for, and goes on or starts over from the top."""
        def by(first: int, last: int) -> int | None:
            track_top, track_bottom = self.layout.track
            target = top - BACK_MARGIN - before * thumb_step(last - first + 1, self.layout)
            target = max(track_top, min(target, track_bottom - (last - first)))
            if target >= first:
                return target - first if target - first >= MIN_THUMB_DRAG else None
            if target <= track_top:
                return None if first <= track_top else track_top - 5 - (first + last) // 2
            return -max(first - target, MIN_THUMB_DRAG)

        return self._leap(seen, by)

    def _leap(self, seen: Observation, by: Callable[[int, int], int | None]) -> Observation:
        """Drag the thumb as far as ``by`` says for one that reaches from its first to its last pixel, None for not at all. The
        list once it stands still."""
        looks = StaleBudget(self._ops, ACTION)
        while (thumb := self.thumb(seen)) is not None and (step := by(*thumb)) is not None:
            self._check()
            command = self._drag_thumb(seen, thumb, step)
            if command.stale:
                seen = looks.look_again()
                continue
            if command.not_sent:
                break
            self.moved += 1
            return self.settle().latest
        return seen

    # ── waiting for it ──────────────────────────────────────────────────
    def settle(self) -> Settled:
        """It slides in when a slot opens it, comes row by row after a change of tab, and springs back when it was pulled past
        its end."""
        return until_still(self._ops.observe(), self._next_look, self._place, most=14)

    def _next_look(self) -> Observation:
        self._check()
        self._ops.wait(0.12)
        return self._ops.observe()

    def _place(self, seen: Observation) -> tuple[object, ...]:
        return self.thumb(seen), [(round(row.y), *row.stacks) for row in self.page(seen)]

    def is_current(self, seen: Observation) -> bool:
        """Whether nothing was sent since that picture was taken."""
        return self._ops.is_current(seen)

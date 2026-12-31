"""The list of stacks, on a drawn one that moves as the recordings show (``tests/_stove_list.py``): where its rows stand on a
picture, how it is moved, and how a drawn list is read from its top to its end. What every list has to answer is asked in
``test_layers_paged_lists.py``."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from obsyc.agent.cooking.ingredients.l2.stack_list import BACK_MARGIN, StackList
from obsyc.agent.cooking.ingredients.l3.stack_reader import StackReader
from obsyc.agent.cooking.screen.l2.cooking_page import LIST_LAYOUTS, Page
from obsyc.agent.cooking.vision.ingredient_grid import (
    COLUMN_X,
    EXPLORE_LIST,
    FREE_LIST,
    MIN_THUMB_DRAG,
    RING_RADIUS,
    ROW_PITCH,
    SLOT_LIST,
    TRACK_X,
    list_thumb,
    nothing_below,
    stack_rows,
    thumb_step,
)
from obsyc.agent.layers.l1 import Observation
from obsyc.agent.layers.l1.runtime_adapter import RuntimeOps
from obsyc.agent.layers.l2.paging import Join, Sign, content_travel
from obsyc.agent.layers.l3.coverage import SEEN, Part, Walk, Whole
from obsyc.agent.task_control import TaskStopped
from tests.drawn_lists.stacks import RESTS, StackTable, stack_list

GREYED = [(201, 213, 218), (207, 224, 215), (210, 229, 228)]  # as a slot shows what it does not take; the paper is (212, 234, 236)
LAYOUTS = pytest.mark.parametrize("layout", [FREE_LIST, SLOT_LIST, EXPLORE_LIST], ids=["free", "slot", "explore"])


def places(reader: StackReader) -> list[set[tuple[int, int] | None]]:
    """Where the stacks of every page stand in the list, as the reader says."""
    return [{reader.place(x, row.y) for row in reader.page for column, x in enumerate(COLUMN_X) if column in row.stacks} for _ in reader]


def every(count: int) -> set[tuple[int, int]]:
    return {divmod(index, 4) for index in range(count)}


# ── from the top to the end ─────────────────────────────────────────────
@LAYOUTS
@pytest.mark.parametrize("count", [1, 7, 24, 26, 29, 118, 232, 900])
def test_a_list_is_read_whole_and_every_stack_has_one_place(layout, count):
    table = StackTable(count, layout=layout)
    table.game.at = table.game.end
    reader = StackReader(stack_list(table))
    assert set().union(*places(reader)) == every(count) and reader.of(None) == Whole(None)
    # Back to the top with one drag, then a page at a time, and nothing to make sure of the ends.
    assert table.sent.count("hand") == 0 and table.game.drags <= 1 + -(-table.game.end // layout.page_shift) * 1.15


def test_the_lists_of_the_slots_are_longer_than_the_one_of_free_cooking():
    """They were judged by the track of free cooking: 40 px of it are missing there, and in a long list that is several rows."""
    assert LIST_LAYOUTS[Page.RECIPES] is SLOT_LIST and LIST_LAYOUTS[Page.FREE] is FREE_LIST
    table = StackTable(236, layout=SLOT_LIST)
    thumbs, stacks = [], stack_list(table)
    reader = StackReader(stacks)
    for seen in reader:
        thumbs.append(stacks.thumb(seen))
    assert thumbs[-1][1] == 654 and reader.of(None) == Whole(None)
    assert reader.page[-1].y == pytest.approx(SLOT_LIST.rests[1], abs=1)


def test_the_lists_go_as_far_as_they_were_recorded_to():
    """For a pixel of the thumb 8.4 px in free cooking and 8.0 px in a slot."""
    assert content_travel(1, (560, 615), FREE_LIST.scroll_view) == pytest.approx(8.4, abs=0.05)
    assert content_travel(1, (137, 200), SLOT_LIST.scroll_view) == pytest.approx(8.0, abs=0.05)
    assert {layout: layout.rests for layout in RESTS} == RESTS


@pytest.mark.parametrize("short, sign", [(0, Sign.AGREED), (2, Sign.AGREED), (5, Sign.CHANCE), (10, Sign.CHANCE), (60, Sign.NONE)])
def test_the_thumb_at_the_end_of_its_track_takes_the_last_row_to_agree(short, sign):
    """It is read there 8 px of the list too early (frame 1369 of the recording), and more in a longer list."""
    table = StackTable(232)
    table.game.at = table.game.end - short
    stacks = stack_list(table)
    seen = stacks.settle().latest
    assert stacks.sign(seen, stacks.page(seen), top=False) is sign


def test_rows_that_look_alike_are_told_apart_by_the_thumb():
    table = StackTable(160)
    table.looks, table.colours = {index: "a fish" for index in range(40, 110)}, table.colours[:1]
    reader = StackReader(stack_list(table))
    assert set().union(*places(reader)) == every(160) and reader.of(None) == Whole(None)


def test_what_is_clicked_on_a_page_may_change_how_its_stacks_look():
    """A badge comes on the stack, the count goes down, or the cursor stays over it."""
    table = StackTable(118)
    ops = RuntimeOps(table)
    reader = StackReader(StackList(ops, stack_list(table)._pages))
    for seen in reader:
        ops.click(136, 519, basis=seen)
        table.looks |= {index: f"clicked {index}" for index in range(118)}
    assert reader.of(None) == Whole(None)


def test_a_list_that_opened_a_moment_ago_is_empty_at_first():
    table = StackTable(118, layout=SLOT_LIST)
    table.game.at = 400
    table.game.renew()
    assert not stack_rows(table.draw(), SLOT_LIST)  # and the thumb stands where that of the last list stood
    table.game.renew()
    reader = StackReader(stack_list(table))
    assert set().union(*places(reader)) == every(118)


# ── how it is moved ─────────────────────────────────────────────────────
@LAYOUTS
@pytest.mark.parametrize("count", [29, 40, 232, 2400])
def test_a_page_leaves_a_whole_row_of_the_one_before(layout, count):
    """Also with the shortest thumb, a pixel of which is half a row."""
    table = StackTable(count, layout=layout)
    stacks = stack_list(table)
    for upward in (False, True):
        table.game.at = table.game.end / 2
        seen = stacks.settle().latest
        before, move = stacks.page(seen), stacks.scroll(seen, upward=upward, other_way=False, half=False)
        went = Join(stacks.fits(before, stacks.page(stacks.settle().latest)), move).certain
        assert went is not None and 0 < abs(went.went) <= layout.max_page_shift + 1


def test_a_list_that_its_thumb_does_not_take_along_is_pulled_by_hand_from_then_on():
    table = StackTable(118)
    table.deaf = 99
    reader = StackReader(stack_list(table))
    assert set().union(*places(reader)) == every(118) and reader.of(None) == Whole(None)
    assert table.sent[:3] == ["thumb", "hand", "hand"] and "thumb" not in table.sent[2:]


def test_one_that_was_pulled_past_its_end_is_waited_for():
    table = StackTable(118)
    stacks = stack_list(table)
    table.game.at = table.game.end - 100
    seen = stacks.settle().latest
    stacks.scroll(seen, upward=False, other_way=True, half=False)
    rows = stack_rows(table.draw(), FREE_LIST)
    assert rows[-1].y < FREE_LIST.rests[1] - 30
    stacks.scroll(stacks.settle().latest, upward=False, other_way=True, half=False)
    seen = stacks.settle().latest
    assert stacks.page(seen)[-1].y == pytest.approx(FREE_LIST.rests[1], abs=2) and stacks.sign(seen, stacks.page(seen), top=False) is Sign.AGREED


def test_a_game_that_does_not_answer_leaves_a_part():
    table = StackTable(232)
    table.game.answer = lambda nth, by: by if nth <= 4 else 0.0
    reader = StackReader(stack_list(table))
    pages = places(reader)
    covered = reader.of(None)
    assert len(pages) == 5 and isinstance(covered, Part) and "没有反应" in covered.missing


def dragged(top: int, move: Callable[[StackList, Observation], object]) -> int | None:
    """How far a thumb whose top is at ``top`` is dragged. None when it is not."""
    drags: list[int] = []

    class Ops(RuntimeOps):
        def drag(self, start, end, **how):
            thumb = table.game.thumb()
            assert start == (TRACK_X, sum(thumb) // 2) and end[0] == TRACK_X
            drags.append(end[1] - start[1])
            return super().drag(start, end, **how)

    table = StackTable(232, layout=SLOT_LIST)
    while (table.game.thumb() or (0, 0))[0] < top:
        table.game.at += 1
    stacks = StackList(Ops(table), stack_list(table)._pages)
    move(stacks, stacks.settle().latest)
    return drags[0] if drags else None


def test_a_page_seen_before_is_reached_with_one_drag_a_little_higher():
    assert dragged(300, lambda stacks, seen: stacks.back_to(seen, 200)) == 200 - BACK_MARGIN - 300
    first, last = StackTable(232, layout=SLOT_LIST).game.thumb() or (0, 0)
    pages = 2 * thumb_step(last - first + 1, SLOT_LIST)
    assert dragged(300, lambda stacks, seen: stacks.back_to(seen, 280, before=2)) == pytest.approx(280 - BACK_MARGIN - pages - 300, abs=2)
    # Two pages before one near the top: the thumb is dragged past the top, from its middle.
    past = dragged(300, lambda stacks, seen: stacks.to_top(seen))
    assert past is not None and past < SLOT_LIST.track[0] - 300 and dragged(300, lambda stacks, seen: stacks.back_to(seen, 200, before=2)) == past
    # So short a drag may not register: one that goes down a little is left, the way down from here meets it.
    assert dragged(190, lambda stacks, seen: stacks.back_to(seen, 200)) is None
    assert dragged(190, lambda stacks, seen: stacks.back_to(seen, 190)) == -MIN_THUMB_DRAG


def test_a_leap_that_is_not_needed_sends_nothing():
    for count, at in ((118, 0), (7, 0)):
        table = StackTable(count)
        stacks = stack_list(table)
        seen = stacks.settle().latest
        assert stacks.to_top(seen) is seen and stacks.back_to(seen, 140) is seen and not table.sent


def test_a_stop_sends_nothing_more_and_is_no_end():
    table = StackTable(118)
    stacks = stack_list(table)
    walk = Walk(stacks, stacks.settle().latest)
    assert walk.turn(upward=True) is None and walk.coverage.top == SEEN
    table.stopped = True
    with pytest.raises(TaskStopped):
        walk.turn(upward=False)
    assert not table.sent and walk.coverage.end != SEEN


# ── what a picture shows of it ──────────────────────────────────────────
def test_a_row_is_found_whatever_a_slot_greys_out():
    """Of a greyed-out white stack only 7 of 255 are left of its colour, and the names of such stacks are nobody's business."""
    table = StackTable(232, layout=SLOT_LIST)
    table.colours += GREYED
    rows = 0
    for table.game.at in np.linspace(0, table.game.end, 40):
        found = stack_rows(table.draw(), SLOT_LIST)
        top, bottom = SLOT_LIST.view
        there = [table.stack_at(4 * row, table.game.at)[1] for row in range(58)]
        whole = [y for y in there if top + RING_RADIUS <= y <= bottom - RING_RADIUS]
        assert all(len(row.stacks) == 4 and min(abs(row.y - y) for y in there) < 1.5 for row in found)
        assert all(any(abs(row.y - y) < 1.5 for row in found) for y in whole)
        rows += len(found)
    assert rows > 240


def test_a_stack_under_the_cursor_or_behind_another_ones_claws_is_still_there():
    table = StackTable(40)
    panel = table.draw()
    (x, y), (u, v) = table.stack_at(5, 0), table.stack_at(18, 0)
    panel[y - 10:y + 34, x - 5:x + 22] = (60, 200, 245)  # the cursor
    panel[v - 40:v + 40, u - 6:u + 6] = (60, 110, 190)  # claws that reach over to the rows beside it
    rows = stack_rows(panel)
    assert [sorted(row.stacks) for row in rows] == [[0, 1, 2, 3]] * 6
    assert [row.y for row in rows] == pytest.approx([171 + row * ROW_PITCH for row in range(6)], abs=1.5)


@LAYOUTS
def test_a_list_that_fits_shows_it_by_the_bare_paper_where_the_next_stack_would_be(layout):
    """As far as the next row would show: a list may end so low that not all of it would."""
    for rows in range(1, 9):
        for last in range(1, 5):
            count = 4 * (rows - 1) + last
            table = StackTable(count, layout=layout, end=0.0)
            panel = table.draw()
            fits = table.stack_at(count - 1, 0)[1] + RING_RADIUS <= layout.view[1]
            found = stack_rows(panel, layout)
            assert nothing_below(panel, found, layout) is fits, count
            for grey in GREYED if fits else ():
                more = StackTable(count + 1, layout=layout, end=0.0)  # one more, as pale as they come
                more.colours = [grey]
                assert not nothing_below(more.draw(), found, layout), (count, grey)


def test_a_thumb_is_no_part_of_the_track():
    table = StackTable(232)
    assert list_thumb(table.draw()) == table.game.thumb()
    table.game.at = table.game.end
    assert list_thumb(table.draw()) == (560, 615)  # as recorded
    assert list_thumb(StackTable(8).draw()) is None

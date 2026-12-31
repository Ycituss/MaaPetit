"""The recipe list, on a drawn one that moves as the recordings show (``tests/_stove_list.py``): how it is read from its top to
its end. What every list has to answer is asked in ``test_layers_paged_lists.py``."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from obsyc.agent.cooking.vision.recipe_cards import CATALOG_COLUMNS, begins_a_card
from obsyc.agent.layers.l1 import Command, Sent
from obsyc.agent.layers.l1.runtime_adapter import RuntimeOps
from obsyc.agent.layers.l2.paging import Sign
from obsyc.agent.layers.l3.coverage import SEEN, ListReader, Part, Walk, Whole
from obsyc.agent.task_control import TaskStopped
from tests.drawn_lists.cards import CardTable, card_list

SCENES = pytest.mark.parametrize("scene", [(62, 48, 55), (100, 90, 66), (190, 200, 180)], ids=["by night", "by day", "bright"])


def read(table: CardTable) -> tuple[Whole[set[tuple[int, int]]] | Part[set[tuple[int, int]]], int]:
    """Where the cards of the list stand in it, and on how many pages it was."""
    cards = card_list(table)
    reader, places, pages = ListReader(cards, cards.settle().latest, "「简单」"), set(), 0
    for pages, _ in enumerate(reader.pages(), 1):
        places |= {(reader.rows.at(row.y), column) for row in reader.page for column in row.cards}
    return reader.of(places), pages


def every(count: int) -> set[tuple[int, int]]:
    return {divmod(index, 3) for index in range(count)}


@SCENES
@pytest.mark.parametrize("count, kinds", [(1, "b"), (5, "bd"), (9, "b"), (10, "b"), (32, "bdlll"), (43, "bbbd"), (44, "bbbd"), (45, "l")])
def test_a_tab_is_read_whole_and_every_card_has_one_place(count, kinds, scene):
    """Rows of locked cards look alike, all of them: only the scroll bar tells them apart."""
    table = CardTable(count, kinds=kinds, scene=scene)
    covered, pages = read(table)
    assert covered == Whole(every(count))
    assert len(table.sent) == pages - 1  # nothing to make sure of its ends


def test_a_tab_that_was_left_further_down_is_read_from_its_top():
    table = CardTable(44)
    table.game.at = table.game.end
    assert read(table)[0] == Whole(every(44))


@pytest.mark.parametrize("short, sign", [(0, Sign.AGREED), (2, Sign.AGREED), (6, Sign.CHANCE), (25, Sign.CHANCE), (80, Sign.NONE)])
def test_the_thumb_at_the_end_of_its_track_takes_the_last_row_to_agree(short, sign):
    """It is read there 25 px of the list too early, with the last row still cut (frame 179 of the recording)."""
    table = CardTable(44)
    table.game.at = table.game.end - short
    cards = card_list(table)
    seen = cards.settle().latest
    assert cards.sign(seen, cards.page(seen), top=False) is sign


@pytest.mark.parametrize("kind", "bdl")
def test_a_row_that_shows_in_part_keeps_a_tab_from_ending(kind):
    """Whichever kind of card it begins with. Without a thumb the list then goes on by moving, and by nothing else."""
    for rows in range(1, 5):
        table = CardTable(3 * rows + 1, kinds="b" * (3 * rows) + kind)
        frame = table.draw()
        below = table.card_at(3 * rows, 0)[1]
        assert begins_a_card(frame, (1.0, 1.0), below) is (below - 64 < 650) and not begins_a_card(frame, (1.0, 1.0), below + 153.6)
        with patch("obsyc.agent.cooking.recipes.l2.card_list.recipe_thumb", return_value=None):  # hidden before the scene
            cards = card_list(table)
            seen = cards.settle().latest
            assert (cards.sign(seen, cards.page(seen), top=False) is Sign.AGREED) is (rows + 1 < 4)


def test_a_tab_that_shows_no_card_may_not_be_drawn_yet():
    table = CardTable(5)
    cards = card_list(table)
    table.count = table.rows = 0
    walk = Walk(cards, cards.settle().latest)
    assert walk.turn(upward=False) is None and walk.coverage.end == SEEN and len(table.sent) == 2


def test_one_that_a_drag_does_not_move_is_turned_by_the_wheel():
    table, turned = CardTable(44), []
    table.deaf = 99

    class Ops(RuntimeOps):
        def native_wheel(self, x, y, *, delta, basis):
            assert x in range(CATALOG_COLUMNS[0], CATALOG_COLUMNS[2])
            turned.append(delta)
            table.game.drag(-delta * 0.6)
            self.invalidate()
            return Command(Sent.SENT)

    cards = card_list(table)
    cards._ops = Ops(table)
    reader = ListReader(cards, cards.settle().latest, "「简单」")
    reader.read()
    assert reader.of(len(list(reader.rows))) == Whole(15) and table.sent == ["drag"] and set(turned) == {-480}


def test_a_stop_sends_nothing_more_and_is_no_end():
    table = CardTable(44)
    cards = card_list(table)
    walk = Walk(cards, cards.settle().latest)
    table.stopped = True
    with pytest.raises(TaskStopped):
        walk.turn(upward=False)
    assert not table.sent and walk.coverage.end != SEEN

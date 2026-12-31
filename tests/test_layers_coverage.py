"""When a list counts as seen whole, and what a scan may say about what it did not see (``layers.l3.coverage``).

``Shelf`` (``tests._shelf``) shows some rows at a time. Its game answers moves as a real one can: not at all for a
while, late, in part, or still gliding when the wait for it is over. A new kind of list needs none of these cases again,
as long as it goes through ``Walk``.
"""

from __future__ import annotations

import ast
from collections import Counter
from collections.abc import Callable
from dataclasses import fields
from importlib import import_module
from pathlib import Path
import random
import re

import pytest

from obsyc.agent.layers.l2.closed_loop import DetectionFailed
from obsyc.agent.layers.l3.cards import MAX_UNREAD, UnreadCards
from obsyc.agent.layers.l3.coverage import SEEN, Coverage, End, ListReader, Part, Walk, Whole, mapped
from tests._packages import AGENT, FEATURES, modules
from tests._report import report
from tests._shelf import PITCH, SHOWN, Row, Shelf, different
from tests.drawn_lists import DRAWN_LISTS
from tests.test_backpack_scan import Bag


def deaf(first: int, moves: int) -> Callable[[int, float], float]:
    """A game that does not answer so many moves from the ``first`` on, and loses 15 px of the others, as drags do."""
    return lambda nth, by: 0.0 if first <= nth < first + moves else by - 15 if by > 0 else by + 15


def read(shelf: Shelf, *, opened: bool = False) -> tuple[Whole[list[str]] | Part[list[str]], ListReader[Row]]:
    reader = ListReader(shelf, shelf.settle().latest, "列表", opened=opened)
    reader.read()
    return reader.of([views[-1].text for views, _ in reader.rows]), reader


# ── the ends ────────────────────────────────────────────────────────────
@pytest.mark.parametrize("count", [SHOWN + 1, 12, 30])
@pytest.mark.parametrize("at", [0, 100])
def test_a_list_is_read_whole_without_any_sign_of_its_ends(count, at):
    texts = different(count)
    assert read(Shelf(texts, at=at, rough=20))[0] == Whole(texts)


@pytest.mark.parametrize("unanswered", range(1, 9))
@pytest.mark.parametrize("first", range(1, 14))
def test_moves_that_are_not_answered_are_no_end(first, unanswered):
    """Three of them ended the list, and what was not seen counted as used up (#1606)."""
    texts = different(24)
    covered, _ = read(Shelf(texts, deaf(first, unanswered)), opened=True)
    if isinstance(covered, Part):
        assert unanswered > 5 and texts[:len(covered.seen)] == covered.seen and "没有反应" in covered.missing
    else:
        assert covered.all == texts


@pytest.mark.parametrize("unanswered", [2, 3, 4])
def test_a_page_that_stands_as_at_the_end_by_chance_is_no_end(unanswered):
    """About every 14th place in the backpack does. Two moves the game did not answer there ended the scan (#1606). It
    counts only when the move before was clearly cut short."""
    texts = different(30)
    turned = Shelf(texts, lambda nth, by: 0.0 if 5 <= nth < 5 + unanswered else by)
    covered, _ = read(turned, opened=True)
    assert covered == Whole(texts)


@pytest.mark.parametrize("extra, how, moves", [
    (2, {}, 2),                  # stopped short of a whole turn, and stands where lists come to rest
    (4, {}, 5),                  # stands so after a whole turn: it can be by chance
    (2, {"rough": 20}, 5),       # nothing shows
    (3, {"padding": PITCH}, 2),  # after a whole turn, but there is room for one more row
])
def test_an_end_that_shows_saves_moves(extra, how, moves):
    shelf = Shelf(different(SHOWN + 4 + extra), **how)
    walk = Walk(shelf, shelf.settle().latest)
    while walk.turn(upward=False):
        pass
    assert walk.coverage.end == SEEN and len(shelf.moves) == 2 + moves


def test_an_end_that_the_rows_and_the_scroll_bar_both_show_takes_no_move():
    """The bar alone is read as at its end a little early, with the last row unread; a row alone stands so by chance."""
    texts = different(SHOWN + 8)
    shelf = Shelf(texts, bar=25)
    covered, _ = read(shelf)
    assert covered == Whole(texts) and shelf.moves == [4 * PITCH] * 2
    for short, moves in ((20, 1), (30, 1), (PITCH, 1), (4 * PITCH, 1), (0, 0)):  # the first: the bar is at its end, the last row is not
        shelf = Shelf(texts, bar=25, at=8 * PITCH - short)
        walk = Walk(shelf, shelf.settle().latest)
        while walk.turn(upward=False):
            pass
        assert walk.coverage.end == SEEN and len(shelf.moves) == moves and shelf.at == shelf.end


def test_a_list_without_a_scroll_bar_where_others_have_one_shows_both_ends_at_once():
    for count in (1, SHOWN - 1):
        shelf = Shelf(different(count), bar=25)
        assert read(shelf)[0] == Whole(different(count)) and not shelf.moves
    shelf = Shelf([], bar=25)  # it may not be drawn yet: two moves each way that change nothing
    assert read(shelf)[0] == Whole([]) and len(shelf.moves) == 4
    shelf = Shelf(different(SHOWN), bar=25)  # the bar can be hidden, and nothing shows room for one more row
    assert isinstance(read(shelf)[0], Part)


@pytest.mark.parametrize("bar", [None, 25])
def test_a_scroll_bar_says_that_a_row_stands_as_at_the_end_by_chance(bar):
    """A move that stops clearly short, a row at rest, and then no answer for two moves: without the bar this is an end."""
    shelf = Shelf(different(30), lambda nth, by: by - 2 * PITCH if nth == 3 else 0.0 if nth in (4, 5) else by, bar=bar)
    walk = Walk(shelf, shelf.settle().latest)
    while walk.turn(upward=False):
        pass
    assert walk.coverage.end == SEEN and (shelf.at == shelf.end) is (bar is not None)


def test_a_list_that_opens_at_its_top_says_so_with_two_moves():
    texts = different(20)
    shelf = Shelf(texts)
    walk = Walk(shelf, shelf.settle().latest, opened=True)
    assert walk.turn(upward=True) is None and walk.coverage.top == SEEN and len(shelf.moves) == 2
    walk = Walk(shelf, shelf.settle().latest)  # one that was open before can stand anywhere
    assert walk.turn(upward=True) is None and walk.coverage.top == SEEN and len(shelf.moves) == 2 + 5


@pytest.mark.parametrize("says, moves", [(24, 2), (25, 5)])
def test_a_list_that_says_how_many_it_has_ends_with_so_many(says, moves):
    """Not before it stops: what it says may have been read wrong. And as long as some are missing it takes a proof."""
    shelf, seen = Shelf(different(24), rough=20), set()
    walk = Walk(shelf, shelf.settle().latest, enough=lambda: len(seen) >= says)
    while True:
        seen |= {row.text for row in walk.page}
        if walk.turn(upward=False) is None:
            break
    assert walk.coverage.end == SEEN and len(shelf.moves) == 5 + moves
    assert (walk.coverage.top == SEEN) is (says == 24)  # nothing can be missing above either


def test_a_list_that_fits_on_the_page_has_to_show_it():
    """It cannot be moved, so nothing tells it from a game that does not answer but the room below its last row."""
    for count in range(SHOWN):
        texts = different(count)
        assert read(Shelf(texts))[0] == Whole(texts)
    texts = different(SHOWN)
    covered, _ = read(Shelf(texts))
    assert covered == Part(texts, covered.missing) and "没有反应" in covered.missing


@pytest.mark.parametrize("count, unread", [(20, 0), (20, 5), (20, 19), (4, 0), (4, 2), (4, 3), (1, 0)])
def test_a_row_that_no_page_could_read_is_missing(count, unread):
    """It leaves room: between two others, or where the first or the last one stands at the ends of the list."""
    shelf = Shelf(different(count))
    shelf.unread = {unread}
    covered, _ = read(shelf)
    assert isinstance(covered, Part) and len(covered.seen) == count - 1


@pytest.mark.parametrize("padding", [20, PITCH, 2 * PITCH])
def test_a_list_may_leave_room_below_its_last_row(padding):
    texts = different(20)
    assert read(Shelf(texts, deaf(0, 0), padding=padding))[0] == Whole(texts)


@pytest.mark.parametrize("off, halves, unsure, shown", [
    (34, True, False, True),
    (34, False, False, False),  # as long as the way away
    (150, True, False, False),  # it may be no longer: nobody knows how far it goes, as with a wheel that was not measured
    (34, True, True, False),    # it may not have been sent
])
def test_the_way_back_has_to_lead_further_than_the_list_went_away(off, halves, unsure, shown):
    """Else the list comes to stand where it stood by itself, and the next move that is not answered looks like its end."""
    shelf = Shelf(different(SHOWN + 4), rough=20, off=off)
    shelf.halves = halves
    shelf.unsure = {6} if unsure else set()  # after one turn, three that change nothing, and the way away
    walk = Walk(shelf, shelf.settle().latest)
    assert walk.turn(upward=False) and walk.turn(upward=False) is None
    assert len(shelf.moves) == 6 and (walk.coverage.end == SEEN) is shown


@pytest.mark.parametrize("last", [
    ["xx", "yy", "pp", "qq", "ss", "tt", "uu", "xx", "yy"],  # moved away, the page also fits five rows further down
    ["xx", "yy", "pp", "xx", "yy", "qq", "ss"],              # and here five rows up, which is further than it was moved
])
def test_two_rows_that_come_again_do_not_hide_the_end(last):
    shelf = Shelf([*different(9), *last], deaf(0, 0), rough=20)
    walk = Walk(shelf, shelf.settle().latest)
    while walk.turn(upward=False):
        pass
    assert walk.coverage.end == SEEN


def test_only_moves_that_were_certainly_sent_count():
    shelf = Shelf(different(SHOWN + 2))
    shelf.unsure = {2, 3}
    walk = Walk(shelf, shelf.settle().latest)
    assert walk.turn(upward=False) is not None and walk.turn(upward=False) is None
    assert walk.coverage.end == SEEN and len(shelf.moves) == 6  # these two, one more, away and back


def test_the_second_move_goes_another_way_about_it():
    class Wheel(Shelf):
        """Drags do nothing here."""
        first = "drag"

        def scroll(self, seen, *, upward, other_way, half):
            by = "wheel" if (self.first == "wheel") != other_way else "drag"
            self.ways.append(by)
            before = self.at
            move = super().scroll(seen, upward=upward, other_way=other_way, half=half)
            if by == "drag":
                self.at = before
            return move

        def prefer_other_way(self):
            self.first = "wheel"

    texts = different(20)
    shelf = Wheel(texts)
    shelf.ways = []
    assert read(shelf, opened=True)[0] == Whole(texts)
    assert shelf.ways[:6] == ["drag", "wheel", "drag", "wheel", "wheel", "wheel"]  # two for the top, then down


def test_one_move_without_an_answer_does_not_change_the_way():
    class TwoWays(Shelf):
        def scroll(self, seen, *, upward, other_way, half):
            others.append(other_way)
            return super().scroll(seen, upward=upward, other_way=other_way, half=half)

        def prefer_other_way(self):
            raise AssertionError("the usual way moved it before")

    texts, others = different(30), []
    assert read(TwoWays(texts, deaf(4, 1)), opened=True)[0] == Whole(texts)
    assert others[:7] == [False, True, False, False, True, False, False]


def test_what_was_proven_stays_so():
    shelf = Shelf(different(20))
    walk = Walk(shelf, shelf.settle().latest, opened=True)
    assert walk.turn(upward=True) is None and walk.turn(upward=False)
    shelf._answer = lambda nth, by: 0.0
    assert walk.turn(upward=True) is None and walk.coverage.top == SEEN and walk.coverage.end.missing


# ── rows that look alike ────────────────────────────────────────────────
RUN = [*different(9), *["zz"] * 16, *different(20)[9:]]


def test_a_list_that_went_whole_rows_through_a_run_may_have_moved():
    """Every row stands where another one stood, and nearly all look as before. The scan took it for a list that did not
    move, and what came below for not there (#1606)."""
    texts = [*different(9), *["zz"] * 16]
    shelf = Shelf(texts, lambda nth, by: by if shelf.at < 9 * PITCH or by < 0 else 2 * PITCH)
    covered, _ = read(shelf)
    assert isinstance(covered, Part)


@pytest.mark.parametrize("off, whole", [(34, True), (75, False)])
def test_a_run_is_counted_only_when_the_moves_are_known_well_enough(off, whole):
    covered, reader = read(Shelf(RUN, deaf(0, 0), off=off))
    assert (covered == Whole(RUN)) is whole
    if not whole:
        certain = Counter(views[-1].text for views, just_one in reader.rows if just_one)
        assert isinstance(covered, Part) and "长得一样" in covered.missing and certain["zz"] < 16
        assert all(certain[text] == 1 for text in RUN if text != "zz")


def test_a_run_to_the_end_stays_open_after_the_list_was_moved_away_and_back():
    texts = [*different(9), *["zz"] * 13]
    covered, reader = read(Shelf(texts, deaf(0, 0)))
    assert isinstance(covered, Part) and reader.rows.loose


def test_moves_that_are_answered_late_leave_a_run_open():
    """A game that hangs can make up for them: the next page is then further on than one move goes."""
    late: list[float] = []

    def answer(nth: int, by: float) -> float:
        if 4 <= nth < 6:
            late.append(by)
            return 0.0
        by, late[:] = by + sum(late), []
        return by

    texts = [*different(9), *["zz"] * 24, *different(20)[9:]]
    covered, _ = read(Shelf(texts, answer), opened=True)
    assert isinstance(covered, Part)


@pytest.mark.parametrize("nth, rows", [(6, 1), (3, 2)])  # in the run, and on the page before it
def test_a_list_that_still_glides_does_not_tell_how_far_it_goes(nth, rows):
    """The picture is of a list on its way, and what is left of the way comes on top of the next move."""
    class Gliding(Shelf):
        def scroll(self, seen, *, upward, other_way, half):
            move = super().scroll(seen, upward=upward, other_way=other_way, half=half)
            if len(self.moves) == nth:
                self.glides = rows * PITCH
                if nth > 3:
                    self.go(-self.glides)
            return move

    run = [*different(8), *["zz"] * 16, *different(20)[8:]]
    assert isinstance(read(Gliding(run, deaf(0, 0)), opened=True)[0], Part)
    if rows == 1:  # after more than that these pages have too little in common
        texts = different(30)
        assert read(Gliding(texts, deaf(0, 0)), opened=True)[0] == Whole(texts)


def test_a_stop_that_leaves_it_open_where_the_list_stands_leaves_the_next_pages_open():
    """The top was never seen for certain: the list may have gone up by whole rows before it stopped."""
    texts = ["ab", *["zz"] * 20, *different(9)]
    covered, reader = read(Shelf(texts, deaf(0, 0), at=2 * PITCH))
    assert isinstance(covered, Part)
    assert Counter(views[-1].text for views, just_one in reader.rows if just_one)["zz"] <= 20


@pytest.mark.parametrize("seed", range(300))
def test_what_is_said_for_certain_holds(seed):
    """Lists with runs, and a game that hangs, answers late, glides on or leaves it open whether a move was sent."""
    dice = random.Random(seed)
    texts: list[str] = []
    for text in different(60):
        texts += [text] * (dice.choice((1, 1, 1, 2, 5, 9, 14)) if dice.random() < 0.3 else 1)
    texts = texts[:dice.choice((3, 8, 14, 30, 45))]
    hangs, late, kind = {}, [], dice.choice(("answers", "hangs", "late", "glides", "unsure"))
    for _ in range(dice.choice((1, 2, 3)) if kind in ("hangs", "late") else 0):
        first = dice.randint(1, 30)
        hangs |= dict.fromkeys(range(first, first + dice.choice((1, 2, 3, 4, 5))), True)

    def answer(nth: int, by: float) -> float:
        by -= (1 if by > 0 else -1) * dice.uniform(0, 25)
        if nth in hangs:
            late.append(by if kind == "late" else 0.0)
            return 0.0
        for move in late:  # one after the other: at an end they do nothing
            shelf.go(move)
        late.clear()
        if kind == "glides" and dice.random() < 0.3:
            part = dice.random()
            shelf.glides, by = by * (1 - part), by * part
        return by

    shelf = Shelf(texts, answer, at=dice.choice((0, 0, dice.uniform(0, max(0, len(texts) - SHOWN) * PITCH))),
                  rough=dice.choice((0, 20)))
    shelf.unsure = {nth for nth in range(60) if kind == "unsure" and dice.random() < 0.3}
    try:
        covered, reader = read(shelf, opened=shelf.at == 0)
    except DetectionFailed as error:
        assert "接不上" in str(error)  # it went on for more than a page: nobody is told anything wrong
        return
    if isinstance(covered, Whole):
        assert covered.all == texts
    loose = {views[-1].text for views, just_one in reader.rows if not just_one}
    said = Counter(views[-1].text for views, _ in reader.rows)
    assert all(count <= Counter(texts)[text] for text, count in said.items() if text not in loose)


# ── afterwards ──────────────────────────────────────────────────────────
def test_the_way_back_up_says_which_rows_a_page_shows():
    shelf = Shelf(RUN, deaf(0, 0))
    _, reader = read(shelf, opened=True)
    pages = [(first, [row.text for row in page]) for first, page in reader.back()]
    assert pages[0][0] is not None and pages[-1][0] == 0
    assert all(RUN[first:first + len(page)] == page for first, page in pages if first is not None)


def test_the_way_back_up_leaves_open_what_a_run_leaves_open():
    texts = [*different(3), *["zz"] * 20, *different(9)[3:]]
    shelf = Shelf(texts, deaf(0, 0))
    _, reader = read(shelf, opened=True)
    shelf._off = 75
    pages = [(first, [row.text for row in page]) for first, page in reader.back()]
    assert None in [first for first, _ in pages]
    assert all(texts[first:first + len(page)] == page for first, page in pages if first is not None)


# ── to do something on every page ───────────────────────────────────────
def pages(shelf: Shelf, *, do: Callable[[ListReader[Row]], None] = lambda reader: None, **how: bool) -> tuple[list[list[int | None]], ListReader[Row]]:
    """Which rows of the list the reader says that each page has, and the reader."""
    reader, found = ListReader(shelf, shelf.settle().latest, "列表"), []
    for first in reader.pages(**how):
        found.append([reader.rows.at(row.y) for row in reader.page])
        assert first == found[-1][0] and reader.rows.at(PITCH / 2) is None
        do(reader)
    return found, reader


def test_every_page_says_which_rows_it_has():
    shelf = Shelf(different(17), at=200, bar=25)
    found, reader = pages(shelf)
    assert found == [list(range(0, 7)), list(range(4, 11)), list(range(8, 15)), list(range(10, 17))]
    assert reader.of("rows") == Whole("rows") and reader.of("rows", unread="一格没读清") == Part("rows", "一格没读清")
    shelf = Shelf(different(17), at=4 * PITCH, bar=25)  # from the page in view, which nobody saw the rows above
    found, reader = pages(shelf, from_top=False)
    assert found == [list(range(0, 7)), list(range(4, 11)), list(range(6, 13))]
    assert reader.of("rows") == Part("rows", "没有确认列表的顶部")


def test_what_is_done_on_a_page_may_change_how_its_rows_look():
    def change(reader: ListReader[Row]) -> None:
        for index in range(4, 7):  # what the next page still shows
            shelf.texts[index] = "完全不同"
        shelf.touched = tells

    for tells, whole in ((True, True), (False, False)):  # the walk looks again when it can know
        shelf = Shelf(different(17), bar=25)
        found, reader = pages(shelf, do=lambda reader: change(reader) if reader.rows.top == 0 else None)
        assert isinstance(reader.of(None), Whole) is whole and len(found) == (4 if whole else 1)


def test_a_page_that_fits_nowhere_ends_the_way_and_keeps_the_ones_before():
    shelf = Shelf(different(40), lambda nth, by: 2 * by if nth == 2 else by, bar=25)
    found, reader = pages(shelf)
    assert found == [list(range(0, 7)), list(range(4, 11))]
    assert reader.of(found) == Part(found, "列表两屏之间接不上，后面的没有计入")


def test_a_row_that_is_not_certain_counts_against_the_whole_list():
    for shelf, why in ((Shelf(different(4) + ["aa"] * 9 + different(4), off=200, bar=25), "长得一样"), (Shelf(different(17), bar=25), "没有读出来")):
        shelf.unread = {5} if "读" in why else set()
        covered = pages(shelf)[1].of(None)
        assert isinstance(covered, Part) and why in covered.missing


# ── what is handed on ───────────────────────────────────────────────────
def test_a_list_is_whole_only_when_everything_about_it_was_shown():
    assert Coverage(SEEN, SEEN).of("rows") == Whole("rows")
    for coverage, unread, missing in (
        (Coverage(), None, "底部"),  # a walk that does not say how it ended has shown nothing
        (Coverage(top=SEEN), None, "底部"),
        (Coverage(end=SEEN), None, "顶部"),
        (Coverage(SEEN, End("没有反应")), None, "没有反应"),
        (Coverage(SEEN, SEEN), "一格的数量没读清", "一格的数量没读清"),
        (Coverage(End("a"), End("b")), "c", "b"),
    ):
        covered = coverage.of("rows", unread)
        assert isinstance(covered, Part) and covered.seen == "rows" and missing in covered.missing


def test_what_was_read_may_be_taken_another_way_and_is_no_more_of_the_list_for_that():
    assert mapped(Whole([1, 2]), len) == Whole(2)
    assert mapped(Part([1, 2], "没有反应"), len) == Part(2, "没有反应")


def test_a_part_cannot_be_read_as_if_it_were_whole():
    # The type check then refuses a caller that does not tell them apart.
    assert not {field.name for field in fields(Whole)} & {field.name for field in fields(Part)}
    for found in (Whole(False), Part(False, "没有反应")):
        with pytest.raises(TypeError, match="which of the two"):
            assert not found


# Who says without the walk that an end was seen or that something is all of a list, or by a page that the list ends
# there, and what shows it. A list says so itself (``PROOF`` in ``tests/drawn_lists``). What stands here goes another way
# about it than the walk, and needs evidence that a reviewer can check.
OWN_PROOF = {
    "album/l4/album_scan.py _scan_tab Whole": "its title said twice in a row that none of so many is collected, so there is nothing to go through",
    "cooking/free/l3/free_tray.py stock SEEN": "it goes through several lists, and fails when the walk did not see one of them whole",
    "cooking/recipes/l3/recipe_list.py select_dish Whole": "the dish is selected, and that it is there takes no more; or no tab has its kind",
    "cooking/slots/l3/picker_list.py find Whole": "it is on the page in view, and that it is there takes no more",
    "crafting/l3/crafting.py find Whole": "the card shows, and that it is there takes no more",
}


def declared(function: ast.AST) -> set[str]:
    """What a function says of a list by itself: it makes a ``Whole``, or gives an end as ``SEEN`` or a page as ``PROOF``. Whoever
    asks what he was given (``isinstance(found, Whole)``, ``found == Whole(True)``, ``end == SEEN``) declares nothing."""
    def name(node: ast.AST) -> str:
        return node.attr if isinstance(node, ast.Attribute) else node.id if isinstance(node, ast.Name) else ""

    asked = {id(part) for node in ast.walk(function) if isinstance(node, (ast.Compare, ast.MatchValue)) for part in ast.walk(node)}
    said = [node for node in ast.walk(function) if id(node) not in asked]
    return {"Whole" for node in said if isinstance(node, ast.Call) and name(node.func) == "Whole"} | {
        name(node) for node in said if name(node) in ("SEEN", "PROOF")}


@pytest.mark.parametrize("source, says", [
    ("def scan(found):\n    if isinstance(found, Whole):\n        return found.all\n    return found.missing", set()),
    ("def scan(found):\n    match found:\n        case Whole(all=rows): return rows\n        case Part(missing=why): return why", set()),
    ("def ends(way):\n    return [end for end in way if end == SEEN]", set()),
    ("def go_on(found):\n    return found != Whole(True)", set()),
    ("def scan(rows):\n    return Whole(rows)", {"Whole"}),
    ("def scan(rows):\n    return coverage.Whole(rows) if rows else Part(rows, '')", {"Whole"}),
    ("def turn(self):\n    self.coverage.end = SEEN", {"SEEN"}),
    ("def sign(self, page):\n    return Sign.PROOF if page else Sign.NONE", {"PROOF"}),
])
def test_only_who_makes_a_whole_declares_it(source, says):
    assert declared(ast.parse(source)) == says


def test_nobody_declares_a_list_seen_without_saying_what_shows_it():
    found = set()
    for path in modules():
        for function in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(function, ast.FunctionDef) and path.stem not in ("coverage", "paging"):
                where = f"{path.relative_to(AGENT).as_posix()} {function.name}"
                found |= {f"{where} {name}" for name in declared(function)}
                found |= {where} if function.name in ("room_below", "past_all") else set()
    shown = OWN_PROOF | {who: what for name in DRAWN_LISTS for who, what in import_module(name).PROOF.items()}
    assert found == set(shown), "what shows it? A list says so in tests/drawn_lists, as PROOF"


def test_a_scan_says_whether_it_saw_the_whole_list(capfd):
    """That a task is a scan only its name tells, so this advises. What holds: a list is turned by the walk (below), which hands on
    a ``Covered``, and the type check refuses whoever does not ask which of the two it is (``test_layers_types.py``)."""
    found = {path.relative_to(AGENT).as_posix() for path in modules("l4") if path.stem.endswith("_scan")
             if not {"Whole", "Part"} & {node.id for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
                                         if isinstance(node, ast.Name)}}
    report([(f"src/obsyc/agent/{file}", f"{file}: does the report say whether the whole list was seen? What the walk hands on is a Whole or a Part "
             "(layers/l3/coverage.py)") for file in sorted(found)], capfd)


# Macros that turn a list by themselves. What the walk has learned about a game that hangs does not reach them. A line goes
# when its list goes through ``Walk``, and a new list has none. A list with a scroll bar beside it costs no more that way: it ends
# without an input where the rows and the bar both say so (``RowList.part_shown``).
OWN_TURNS = {
    "crafting/l3/crafting.py": "only a leap through rows that the walk has seen",
}


def turns(source: str) -> bool:
    """Whether a macro turns a list by itself (``PagedList.scroll``)."""
    return any(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "scroll" for node in ast.walk(ast.parse(source)))


def moves(source: str) -> set[str]:
    """The functions of L2 that move a list (``push``) and are no ``scroll``, which is there for the walk to ask."""
    return {function.name for function in ast.walk(ast.parse(source)) if isinstance(function, ast.FunctionDef) and function.name != "scroll"
            for node in ast.walk(function) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "push"}


def test_a_list_is_turned_by_the_walk():
    # Whoever goes on until nothing moves takes a game that hangs for the end of the list, and what stands below for not there.
    assert turns("def read(self):\n    seen = self._list.settle()\n    while (move := self._list.scroll(seen, upward=False)).sent:\n        seen = self._list.settle()")
    assert not turns("def read(self, seen):\n    reader = ListReader(self._list, seen, '友邻名单')\n    reader.read()\n    return reader.rows")
    found = {path.relative_to(AGENT).as_posix() for path in modules("l3") if path.relative_to(AGENT).parts[0] in FEATURES and turns(path.read_text(encoding="utf-8"))}
    assert found - OWN_TURNS.keys() == set(), "let ListReader or Walk of layers/l3/coverage.py turn it: they know a game that hangs from a list that ends"
    assert OWN_TURNS.keys() - found == set(), "its line can go"


def test_a_list_is_moved_for_the_walk_alone():
    # The faces of the neighbors were gone through in L2, from the first to the last, where the rule above does not look: a drag and
    # a turn of the wheel without an answer were the last neighbor.
    assert moves("def to_next(self, seen):\n    while push(self._ops, seen, self._ways, action='翻动头像').sure and not self._next(seen):\n        seen = self._look()") == {"to_next"}
    assert not moves("def scroll(self, seen, *, upward, other_way, half):\n    return push(self._ops, seen, self._ways(upward, half), action='翻动头像')")
    found = {f"{path.relative_to(AGENT).as_posix()} {name}" for path in modules("l2") if path.name != "paging.py" for name in moves(path.read_text(encoding="utf-8"))}
    assert found == set(), "make it the scroll of a PagedList (layers/l2/paging.py), and let Walk of layers/l3/coverage.py go through the list"


# ── names on cards ──────────────────────────────────────────────────────
def test_only_different_cards_without_a_known_name_end_the_opening():
    """A fish has a cell for each star level, and its name is read wrong on every one of them. That ended the opening
    for all cells after it (#1606)."""
    cards = UnreadCards()
    assert not any(cards.enough(None, "吳郭魚", cell) for cell in range(20))
    assert not cards.enough("罗非鱼", "罗非鱼", 20)
    assert [cards.enough(None, f"字{cell}", cell) for cell in range(MAX_UNREAD)] == [False] * (MAX_UNREAD - 1) + [True]
    empty = UnreadCards()
    assert [empty.enough(None, "", cell) for cell in range(MAX_UNREAD)] == [False] * (MAX_UNREAD - 1) + [True]


@pytest.mark.parametrize("locale", ["zh-cn", "en-us"])
def test_the_example_for_a_task_in_action_runs(locale):
    page = (Path(__file__).parents[1] / "docs" / locale / "develop" / "custom-agent.md").read_text(encoding="utf-8")
    example, = (code for code in re.findall(r"```python\n(.*?)```", page, re.DOTALL) if "RuntimeOps" in code)
    game = Bag({"消耗品": [(seed, 2) for seed in range(50)]})
    game.deaf = 2  # moves that the game does not answer
    said = {"runtime": game}
    exec(example, said)
    assert isinstance(said["cells"], Whole) and len(said["cells"].all) == 50

"""Where a page of a list belongs, by what it shows and by how far the list was moved (``layers.l2.paging``).

The rows here are texts at a height. A list whose rows can look alike has every case below; what they cost a player was
learned on the backpack (#1606), where the counts of whole rows were lost or doubled and looked certain.
"""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from obsyc.agent.layers.l2.closed_loop import DetectionFailed
from obsyc.agent.layers.l2.paging import NO_MOVE, RESTING, Fit, Join, JoinedRows, Move
from tests._shelf import PITCH, Row, Shelf, different, page

# How far off a turn can be. The first is measured: less than half a row to either side. The other one is not, as with a
# wheel whose ticks nobody measured.
DRAG, WHEEL = Move.about(4 * PITCH, 34), Move.about(2 * PITCH, 65)
fits = Shelf().fits


def joined(texts: Sequence[str], *turns: tuple[float, Move]) -> JoinedRows[Row]:
    """The list, joined from the pages it shows at these places, reached by such moves."""
    rows = JoinedRows(page(texts), Shelf(), "列表")
    for at, move in turns:
        rows.add(page(texts, at), move)
    return rows


# ── two pages ───────────────────────────────────────────────────────────
def test_a_page_has_a_place_only_when_there_is_one():
    assert Join((Fit(3, 210),)).certain == Fit(3, 210) and Join((Fit(0, 0),)).certain == Fit(0, 0)
    assert Join(()).certain is None and Join((Fit(4, 280), Fit(3, 210))).certain is None


def test_how_far_the_list_was_moved_decides_between_rows_that_look_alike():
    """A whole drag leads to one place. What it can be off has to be less than half a row for that."""
    places = Fit(3, 200), Fit(4, 270), Fit(5, 340)
    assert Join(places, DRAG).certain == Fit(4, 270)
    assert Join(places, Move.about(270, 75)).certain is None
    assert Join(places, Move.about(600, 34)).certain is None  # it leads to none of them
    assert Join((Fit(1, 60),), DRAG).certain == Fit(1, 60)  # cut short by the end, but there is no other


def test_the_best_likeness_counts_but_for_one_thing_the_cursor_may_cover():
    covered, other = Fit(4, 270, (0, 0, 1, 0)), Fit(1, 60, (0, 1, 1, 0))
    assert Join((covered, other)).certain is None  # one more than the best can be the cursor
    assert Join((covered, Fit(1, 60, (1, 1, 1, 0)))).certain == covered
    assert Join((Fit(4, 270, (0, 0)), Fit(1, 60, (0, 2)))).certain == Fit(4, 270, (0, 0))  # surely something else


def test_a_page_is_laid_over_the_one_before_at_every_whole_row():
    texts = different(20)
    (only,) = fits(page(texts), page(texts, 4 * PITCH - 10))
    assert (only.rows, only.went, only.unlike, only.still) == (4, 4 * PITCH - 10, 0, False)
    (up,) = fits(page(texts, 4 * PITCH), page(texts, 10))
    assert (up.rows, up.went) == (-3, 10 - 4 * PITCH)
    assert fits(page(texts), page(texts, 12 * PITCH)) == ()  # nothing in common
    assert fits([], []) == (Fit(0, 0.0, still=True),) and fits([], page(texts)) == ()


# ── a list that seems to stand still ────────────────────────────────────
RUN = ["cd", *["xx"] * 14, "yy"]  # one item fills most rows


@pytest.mark.parametrize("texts, before, after, stood", [
    (different(20), 100, 100, True),
    (different(20), 100, 100 + RESTING, True),
    (different(20), 100, 100 + 2 * PITCH, False),  # as many rows at the same heights, but other ones
    (different(20), 100, 130, False),
    (RUN, 0, 0, True),                             # the first row shows on both
    (RUN, 0, 2 * PITCH, None),                     # it does not: gone by two rows, or the cursor is over it?
    (RUN, 3 * PITCH, 5 * PITCH, None),             # every row looks as before
    (RUN, 3 * PITCH, 3 * PITCH, None),
    (["xx"] * 6, 0, 0, None),
])
def test_to_stand_still_is_one_place_of_several(texts, before, after, stood):
    """Rows that look alike and moved by whole rows look as if they had not moved. The rows below were then taken for
    used up (#1606)."""
    assert Join(fits(page(texts, before), page(texts, after))).stood is stood


def test_a_page_that_shows_one_more_row_is_another_page():
    """However little the list moved: the last row can come into view with the last pixel of the way."""
    texts = different(8)
    (fit,) = fits(page(texts, PITCH - 2), page(texts, PITCH))
    assert (fit.rows, fit.went) == (0, 2) and Join((fit,)).stood is False


def test_one_thing_that_changed_does_not_make_a_list_move():
    texts = different(20)
    covered = [Row(row.y, "?" + row.text[1]) if index == 3 else row for index, row in enumerate(page(texts))]
    assert Join(fits(page(texts), covered)).stood is True
    three = [Row(row.y, "?" + row.text[1]) if index < 3 else row for index, row in enumerate(page(RUN, 3 * PITCH))]
    assert Join(fits(three, page(RUN, 3 * PITCH))).stood is False  # more than a cursor changes


# ── all pages of a list ─────────────────────────────────────────────────
def texts_of(rows: JoinedRows[Row]) -> list[str]:
    return [views[-1].text for views, _ in rows]


def test_a_list_of_different_rows_is_joined_whatever_the_moves_were():
    texts = different(20)
    rows = joined(texts, (265, DRAG), (300, WHEEL), (620, DRAG), (13 * PITCH, WHEEL))
    assert texts_of(rows) == texts and not rows.loose
    assert [len(views) for views in rows.views][:7] == [1, 1, 1, 1, 2, 3, 3]


def test_a_run_is_counted_when_a_move_is_known_to_half_a_row():
    texts = ["ab", *["xx"] * 16, *different(6)]
    rows = joined(texts, *((at, DRAG) for at in (265, 530, 795, 1060, 16 * PITCH)))
    assert texts_of(rows) == texts and not rows.loose


def test_a_run_stays_open_when_a_move_can_be_a_row_off():
    """The wheel of the backpack: about two rows, but it was never measured. Each turn fits in two places."""
    texts = ["ab", *["xx"] * 16, *different(6)]
    rows = joined(texts, *((at, WHEEL) for at in range(110, 16 * PITCH, 110)), (16 * PITCH, WHEEL))
    assert rows.loose and {texts_of(rows)[index] for index in rows.loose} == {"xx"}
    certain = [views[-1].text for views, just_one in rows if just_one]
    assert certain[0] == "ab" and certain[-6:] == texts[-6:]  # the others hold


def test_the_last_move_can_have_ended_anywhere_on_the_way():
    texts = ["ab", *["xx"] * 14]
    rows = joined(texts, (265, DRAG))
    assert rows.loose == {4, 5, 6, 7, 8, 9}  # as long as the list does not go on
    rows.add(page(texts, 8 * PITCH), DRAG)
    assert 4 not in rows.loose and rows.loose  # it did, so that move was a whole one. Of the new one nobody knows


def test_moving_a_list_away_and_back_keeps_the_doubt():
    """At its end a list is moved away and back to see that it stops there. That page is none further down, and does not
    say that the move before it was a whole one. The doubt was gone after that (#1606)."""
    texts = ["ab", *["xx"] * 10]
    rows = joined(texts, (4 * PITCH, DRAG))
    doubt = rows.loose
    assert doubt
    rows.add(page(texts, 2 * PITCH + 5), Move.about(-2 * PITCH, 34))
    assert doubt <= rows.loose
    assert [len(views) for views in rows.views] == [1] * 4 + [2] * 3 + [1] * 4  # it shows nothing new
    rows.add(page(texts, 4 * PITCH), DRAG)
    assert doubt <= rows.loose


def test_a_move_that_leads_to_no_place_was_no_whole_one():
    """A game that stutters takes only a part of a drag. In a run that shows when the drag was measured closely."""
    texts = ["ab", *["xx"] * 16, *different(6)]
    closely = Move.about(4 * PITCH - 12, 12)
    assert not joined(texts, *((at, closely) for at in (270, 535, 805, 1070, 16 * PITCH))).loose
    assert joined(texts, *((at, closely) for at in (270, 270 + 180, 720, 985, 16 * PITCH))).loose
    assert not joined(texts, *((at, DRAG) for at in (270, 270 + 180, 720, 985, 16 * PITCH))).loose  # unnoticed


def test_a_page_that_went_too_far_to_share_a_row_leaves_a_run_open():
    """Three moves seemed to do nothing, and the next one brought all of them: it fits in the run that both pages show,
    but as well further on."""
    texts = [*different(4), *["xx"] * 20, *different(9)[4:]]
    late = DRAG.unanswered() + DRAG.unanswered() + DRAG
    assert joined(texts, (12 * PITCH, late)).loose
    at_once = joined(texts, *((at * PITCH, DRAG) for at in (4, 8, 12, 16, 20, 22)))
    assert texts_of(at_once) == texts and not at_once.loose


def test_a_row_that_shows_up_late_is_taken_over():
    texts = different(6)
    rows = JoinedRows(page(texts)[:5], Shelf(), "列表")
    rows.add(page(texts), DRAG)
    assert texts_of(rows) == texts


def test_a_row_that_could_not_be_read_does_not_move_the_others():
    """Names that a reader finds one by one, as on a page of text: one is missing now and then."""
    texts = different(10)
    first, second = page(texts), page(texts, 3 * PITCH - 15)  # rows 0 to 6 and 3 to 8
    rows = JoinedRows([*first[:2], *first[3:5], first[6]], Shelf(), "列表")
    rows.add(second[1:], DRAG)
    assert [views[-1].text if views else None for views in rows.views] == [*texts[:2], None, *texts[3:9]]
    assert not rows.loose


def test_a_page_that_lacks_a_row_may_as_well_not_have_moved():
    first = page(["aa", "bb", "cc", "dd"] * 3)
    rows = JoinedRows(first, Shelf(), "列表")
    rows.add(first[1:], DRAG)
    assert rows.loose


@pytest.mark.parametrize("back", [1, 2, 4])
def test_a_page_may_start_above_the_one_before(back):
    """The list sprang back at its end, or an earlier move was answered late."""
    texts = different(20)
    rows = joined(texts, (5 * PITCH, DRAG), ((5 - back) * PITCH, DRAG), (8 * PITCH, DRAG))
    assert texts_of(rows) == texts[:15] and not rows.loose


def test_a_page_above_the_first_one_adds_no_row():
    """The first page was not the top after all. The walk does not say that it saw one then."""
    texts = different(12)
    first = page(texts, 2 * PITCH)
    rows = JoinedRows([*first[:5], first[6]], Shelf(), "列表")
    rows.add(page(texts), Move.about(-2 * PITCH, 34))
    assert texts_of(rows) == [*texts[2:7], texts[8]]


def test_a_page_that_fits_nowhere_is_refused():
    with pytest.raises(DetectionFailed, match="列表两屏之间接不上"):
        joined(different(26), (15 * PITCH, DRAG))


def test_a_page_seen_again_has_its_row_only_when_that_is_certain():
    texts = [*different(6), *["xx"] * 12, *different(12)[6:]]
    rows = joined(texts, *((at * PITCH, DRAG) for at in (4, 8, 12, 16, 17)))
    assert rows.find(page(texts, 17 * PITCH), Move.about(0, RESTING)) == 17
    assert rows.find(page(texts, 9 * PITCH), Move.about(-8 * PITCH, 80)) is None  # nothing but the run, a row more or less
    assert rows.find(page(texts, 3 * PITCH), Move.about(-6 * PITCH, 34)) == 3     # the start of the run tells


# ── how far a list is moved ─────────────────────────────────────────────
def test_what_was_sent_since_a_page_adds_up():
    assert NO_MOVE + DRAG == DRAG
    both = DRAG + Move.about(-2 * PITCH, 34)
    assert (both.by, both.low, both.high) == (2 * PITCH, 2 * PITCH - 68, 2 * PITCH + 68)
    late = DRAG.unanswered() + DRAG
    assert late.by == DRAG.by and late.allows(DRAG.by) and late.allows(2 * DRAG.by) and not late.allows(PITCH)
    assert DRAG.sure and WHEEL.sure and not late.unanswered().sure and not NO_MOVE.sure


@pytest.mark.parametrize("way", [1, -1])
def test_a_move_is_cut_short_when_the_list_went_clearly_less(way):
    move = Move.about(way * 4 * PITCH, 34)
    assert move.cut_short(way * 200) and not move.cut_short(way * 250) and not move.cut_short(way * 330)
    assert not move.cut_short(way * -140)  # it went the other way: an earlier move, answered late

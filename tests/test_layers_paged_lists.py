"""What ``layers.l3.coverage.Walk`` takes on trust from every ``PagedList``, asked of each of them on its drawn game.

A move that goes another way or further than it says, a page that does not know itself again, a sign that also shows in
the middle of a list: each makes a part of a list pass for all of it, and no type tells. How far off a real move can be,
and where a real list comes to rest, only a recording shows.
"""

from __future__ import annotations

from collections.abc import Callable
import importlib
import inspect

import pytest

from obsyc.agent.layers.l2.paging import Join, PagedList, RowList, Sign
from obsyc.agent.layers.l3.coverage import ListReader, Whole
from tests._packages import ROOT, modules
from tests.drawn_lists import DRAWN_LISTS, Drawn

VIEWS = (1920, 1080), (2560, 1600)
# What draws each list, by the class that turns it
DRAWN = {module.LIST: module.draw for module in map(importlib.import_module, DRAWN_LISTS)}


@pytest.fixture(params=[(name, view) for name in DRAWN for view in VIEWS], ids=lambda param: f"{param[0]}-{param[1][0]}")
def draw(request) -> Callable[..., Drawn]:
    name, view = request.param
    return lambda long=True: DRAWN[name](view, long=long)


def test_every_list_is_asked():
    for path in modules("l2"):
        importlib.import_module(".".join(path.relative_to(ROOT / "src").with_suffix("").parts))
    lists, found = [PagedList], set()
    of_a_list = {name for kind in (PagedList, RowList) for name in vars(kind) if not name.startswith("_")}
    while lists:
        kind = lists.pop()
        lists += kind.__subclasses__()
        # One that says nothing of the list itself is the list that it adds something to
        if not inspect.isabstract(kind) and kind.__module__.startswith("obsyc.") and vars(kind).keys() & of_a_list:
            found.add(kind.__name__)
    assert found == set(DRAWN), "each needs a file in tests/drawn_lists that draws it"


def test_a_list_that_is_left_alone_stands_still(draw):
    drawn = draw()
    for place in drawn.places():
        drawn.stand(place)
        assert Join(drawn.paged.fits(drawn.page(), drawn.page())).stood is True, place


@pytest.mark.parametrize("upward", [False, True])
@pytest.mark.parametrize("half", [False, True])
def test_a_move_goes_as_far_as_it_says_and_the_pages_tell_it(draw, upward, half):
    drawn = draw()
    for place in drawn.places():
        drawn.stand(place)
        seen = drawn.paged.settle().latest
        before = drawn.paged.page(seen)
        move = drawn.paged.scroll(seen, upward=upward, other_way=False, half=half)
        went = drawn.at() - place
        assert move.sure and (move.by < 0) is upward
        assert move.allows(went) or drawn.at() in (0, drawn.end), (place, went)  # but for the ends, which stop it
        fit = Join(drawn.paged.fits(before, drawn.page()), move).certain
        assert fit is not None and fit.went == pytest.approx(went, abs=3), (place, went)


def test_half_a_page_is_less_than_a_page(draw):
    drawn, went = draw(), []
    for half in (True, False):
        drawn.stand(drawn.end / 2)
        move = drawn.paged.scroll(drawn.paged.settle().latest, upward=False, other_way=False, half=half)
        went += [move.by, drawn.at() - drawn.end / 2]
    assert went[0] < 0.8 * went[2] and went[1] < 0.8 * went[3]


def test_nothing_in_the_middle_of_a_list_proves_an_end(draw):
    """What needs no move to make sure (``AGREED``) shows at that end, in a list whose scroll bar is read, and nowhere else."""
    drawn = draw()
    for place in drawn.places():
        drawn.stand(place)
        seen = drawn.paged.settle().latest
        reads_its_bar = isinstance(drawn.paged, RowList) and drawn.paged.part_shown(seen) is not None
        for top, there in ((True, place == 0), (False, place == drawn.end)):
            sign = drawn.paged.sign(seen, drawn.paged.page(seen), top=top)
            assert sign is not Sign.PROOF and (sign is Sign.AGREED) is (there and reads_its_bar), (place, top)


def test_a_list_that_fits_on_the_page_shows_that_it_ends(draw):
    drawn = draw(long=False)
    seen = drawn.paged.settle().latest
    signs = {drawn.paged.sign(seen, drawn.paged.page(seen), top=top) for top in (True, False)}
    assert signs in ({Sign.PROOF}, {Sign.AGREED})


@pytest.mark.parametrize("long", [True, False])
def test_every_row_of_a_list_is_read(draw, long):
    """One that is never read where the first or the last row comes to rest is missed, and may leave no gap."""
    drawn = draw(long)
    if not isinstance(drawn.paged, RowList):
        pytest.skip("its rows tell their place themselves")
    reader = ListReader(drawn.paged, drawn.paged.settle().latest, "清单")
    reader.read()
    assert reader.of(len(list(reader.rows))) == Whole(drawn.rows)

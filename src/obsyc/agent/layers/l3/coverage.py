"""When a list longer than the screen counts as seen whole, and the walk that finds it out.

A row that was seen is there. That another one is *not* there, or that these are all, takes a proof: the top of the
list, its end, and a certain place for every page between them.

An end is proven in one of six ways (``Walk.turn``), the first two of which send nothing:

- the rows on the picture and the scroll bar beside them both say so (``Sign.AGREED``);
- the picture is past all that the list is read for, and nothing of that comes any more (``past``);
- the picture shows something only an end has (``Sign.PROOF``), and the list does not go on;
- it stands as at an end, which also happens elsewhere (``Sign.CHANCE``), and the move before stopped clearly short of
  its whole way;
- it is known how many there are, for instance because the list says so, and so many were read by the time it stops
  (``enough``): nothing is missing at its top then either;
- moved half a page away and a whole one back, the list stops where it stood.

Moves that change nothing prove none, however many there are. A game that hangs looks the same, and what lies further
on was then taken for used up (#1606). Nor does a page prove it that may have moved all the same (``Join.stood``).

A page has a certain place when it fits only once, by what it shows and by how far the list was moved
(``layers.l2.paging.JoinedRows``). The rows of the others are ``loose``: seen, but there may be more or fewer of them.

A row that shows and was not read is no row that is not there. It leaves room, between two others or where the first or
the last one comes to rest (``ListReader``). A list that turns its pages in its own way says itself what it could not read
(``unread``).

What was read is handed on through ``Coverage.of``, as a ``Whole`` or as a ``Part``. These share no attribute and are
neither true nor false, so a caller that forgets there may be more does not pass the type check.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, final

from obsyc.agent.layers.l2 import Observation
from obsyc.agent.layers.l2.closed_loop import DetectionFailed
from obsyc.agent.layers.l2.paging import NO_MOVE, RESTING, Gap, Join, JoinedRows, Move, PagedList, RowAt, RowList, Sign

# Moves running that change nothing: with a picture that stands as at an end, and before the list is moved away and back.
# The second one goes the other way about it (the wheel instead of a drag), in case the first does not work here.
AT_A_SIGN, STOPPED = 2, 3
MAX_PAGES = 200  # one way through a list
ALIKE = "有几行长得一样，说不准一共有几行"


@dataclass(frozen=True)
class End:
    """The top or the end of a list: seen, or ``missing`` says what was not."""

    missing: str | None = None


SEEN = End()


class _NoYesOrNo:
    """``if not find(name):`` would never be so, whether the list has it or not."""

    if TYPE_CHECKING:
        __bool__: ClassVar[None]  # so that the type check refuses it wherever it stands
    else:
        def __bool__(self) -> bool:
            raise TypeError("a list was seen as a Whole or as a Part: ask which of the two it is")


@final
@dataclass(frozen=True)
class Whole[T](_NoYesOrNo):
    """All of a list: what is not in it is not there."""

    all: T


@final
@dataclass(frozen=True)
class Part[T](_NoYesOrNo):
    """What was seen of a list. What is not in it may be there all the same: ``missing`` says why."""

    seen: T
    missing: str


type Covered[T] = Whole[T] | Part[T]


def mapped[T, U](covered: Covered[T], by: Callable[[T], U]) -> Covered[U]:
    """What was read, as ``by`` takes it: of the list as much was seen as before."""
    return Whole(by(covered.all)) if isinstance(covered, Whole) else Part(by(covered.seen), covered.missing)


@dataclass
class Coverage:
    """What a walk through a list has proven about its ends so far: nothing, until it got there."""

    top: End = End("没有确认列表的顶部")
    end: End = End("没有确认列表的底部")

    @property
    def missing(self) -> str | None:
        """What keeps the pages from being the whole list, None when nothing does."""
        return self.end.missing or self.top.missing

    def of[T](self, read: T, unread: str | None = None) -> Covered[T]:
        """What the walk read, as all of the list or as a part of it. ``unread`` says what showed between the ends and was not
        read, or has no certain place there; None when nothing did. Rows that tell their place themselves have one, as names
        do that come once; for all others there is ``ListReader``."""
        missing = self.missing or unread
        return Whole(read) if missing is None else Part(read, missing)


class Walk[Page]:
    """The way through a list, one page after the other: ``page`` is what it shows now, on the picture ``seen``."""

    def __init__(self, paged: PagedList[Page], seen: Observation, *, opened: bool = False,
                 enough: Callable[[], bool] = lambda: False, past: Callable[[Observation], bool] = lambda seen: False):
        """``opened``: the list was opened a moment ago, and lists of its kind open at their top. ``enough``: whether so many
        were read on the way down as there are, where that is known. It is asked where the list seems to stop. ``past``: whether
        a picture shows that nothing comes any more of what the list is read for, though the list goes on. Two of them have to."""
        self._list = paged
        self.seen, self.page = seen, paged.page(seen)
        self.coverage = Coverage()
        self._opened, self._enough, self._past = opened, enough, past
        self._works = False  # the usual way of moving it did so before
        self._cut_short: bool | None = None  # the way (up: True) on which the last move ended early
        self._late = NO_MOVE  # what the list may still have gone, or go, since ``page``

    def to_end(self, *, upward: bool, name: str = "列表") -> Iterator[Move]:
        """Every further page that way, until the list stops (``turn``). ``name``: what the player calls the list."""
        for _ in range(MAX_PAGES):
            move = self.turn(upward=upward)
            if move is None:
                return
            yield move
        raise DetectionFailed(f"{name}翻不到头。")

    def look_again(self) -> None:
        """Take its page from a new picture, after something was done on it that does not move the list. ``turn`` does so by
        itself where the list can tell (``PagedList.is_current``)."""
        self.seen = self._list.settle().latest
        self.page = self._list.page(self.seen)

    def turn(self, *, upward: bool) -> Move | None:
        """Go on to the next page that way, and say how far the list was moved for it. None where the list stops:
        ``coverage`` then says whether that is its top, or its end, for certain."""
        if not self._list.is_current(self.seen):
            self.look_again()
        if self._list.sign(self.seen, self.page, top=upward) is Sign.AGREED or not upward and self._is_past():
            return self._stop(upward, SEEN, self._late)
        # A move that seems to do nothing may be answered late: it is counted in until a page tells.
        sent, idle = self._late, 0
        for tries in range(1, STOPPED + 1):
            move = self._list.scroll(self.seen, upward=upward, other_way=tries == 2, half=False)
            page, join = self._look(sent + move)
            if join.stood is False:
                if tries != 2:
                    self._works = True
                elif not self._works:
                    self._list.prefer_other_way()
                return self._take(page, join, upward)
            sent, idle = sent + move.unanswered(), idle + move.sure
            if idle >= AT_A_SIGN and not upward and self._enough():
                self.coverage.top = SEEN
                return self._stop(upward, SEEN, NO_MOVE)
            if idle >= AT_A_SIGN and self._at_an_end(page, upward):
                return self._stop(upward, SEEN, NO_MOVE)
        return self._away_and_back(sent, upward)

    def _is_past(self) -> bool:
        return self._past(self.seen) and self._past(self._list.settle().latest)

    def _at_an_end(self, page: Page, upward: bool) -> bool:
        sign = self._list.sign(self.seen, page, top=upward)
        return sign in (Sign.PROOF, Sign.AGREED) or sign is Sign.CHANCE and (
            upward and self._opened or self._cut_short is upward)

    def _away_and_back(self, sent: Move, upward: bool) -> Move | None:
        """Nothing shows an end. Move the list half a page away and a whole one back: it stops where it stood only when
        something stops it there. At its other end it cannot be moved away, and the game may answer again after that."""
        for other_way in (False, True):
            away = self._list.scroll(self.seen, upward=not upward, other_way=other_way, half=True)
            _, join = self._look(sent + away)
            gone = join.stood is False
            sent += away if gone else away.unanswered()
            if gone:
                break
        back = self._list.scroll(self.seen, upward=upward, other_way=gone and other_way, half=False)
        # From wherever it can have stood by then, this way leads further than to where it stood before.
        ways = [-fit.went for fit in join.possible if join.move.allows(fit.went) and fit.went * back.by < 0] if gone else []
        stopped = bool(ways) and all(map(back.cut_short, ways))
        page, join = self._look(sent + back)
        if join.stood is False:
            return self._take(page, join, upward)
        if join.stood is None:
            return self._stop(upward, End("最后一屏都长得一样，说不准后面还有没有"), sent + back.unanswered())
        return self._stop(upward, SEEN if stopped else End("翻页没有反应，说不准列表是不是到头了"), NO_MOVE)

    def _look(self, sent: Move) -> tuple[Page, Join]:
        """Wait until the list rests, and see where it stands to ``page`` after what was ``sent`` since."""
        for _ in range(2):  # a page that has nothing in common with the one before may have been caught on its way
            settled = self._list.settle()
            self.seen, page = settled.latest, self._list.page(settled.latest)
            if fits := self._list.fits(self.page, page):
                break
        self._late = NO_MOVE if settled.still else sent.unanswered()
        return page, Join(fits, sent if settled.still else sent.perhaps())

    def _take(self, page: Page, join: Join, upward: bool) -> Move:
        self.page, self._opened = page, False
        self._cut_short = upward if join.cut_short else None
        return join.move

    def _stop(self, upward: bool, end: End, late: Move) -> None:
        """What was proven once stays so."""
        self._late = late
        if upward and self.coverage.top.missing:
            self.coverage.top = end
        elif not upward and self.coverage.end.missing:
            self.coverage.end = end


class ListReader[Row: RowAt](Walk[Sequence[Row]]):
    """The walk that reads all rows of a list, from its top to its end. ``rows`` has every view of each.

    ``read`` goes through it at once, for whoever looks at the rows afterwards. ``pages`` stops on every page, for whoever
    has something to do there."""

    def __init__(self, paged: RowList[Row], seen: Observation, name: str, *, opened: bool = False,
                 past: Callable[[Observation], bool] = lambda seen: False):
        """``name``: what the player calls the list."""
        super().__init__(paged, seen, opened=opened, past=past)
        self._paged, self._name = paged, name
        self.rows = JoinedRows(self.page, paged, name)
        self._has_outermost = True  # its first and its last row were read

    def read(self, each: Callable[[bool, int], None] = lambda upward, pages: None) -> None:
        """Read it. ``each`` is told of every further page: which way (up: True), and how many there were before."""
        self._go(True, each)
        self.rows = JoinedRows(self.page, self._paged, self._name)
        self._go(False, each)

    def pages(self, *, from_top: bool = True) -> Iterator[int]:
        """Every page down to the end: the row that it begins with. ``from_top`` is False for a list to go on in from the page
        in view, whose first row is number 0 then.

        Something may be done on a page before the next one is asked for (``look_again``). Which row of the list something on it
        stands in says ``rows.at``. A page that does not fit to the ones before ends the way: they stay as they are, and what
        comes after them is not known."""
        if from_top:
            self._go(True, lambda upward, pages: None)
            self.rows = JoinedRows(self.page, self._paged, self._name)
        yield 0
        for move in self.to_end(upward=False, name=self._name):
            try:
                self.rows.add(self.page, move)
            except Gap:
                self.coverage.end = End(f"{self._name}两屏之间接不上，后面的没有计入")
                return
            yield self.rows.top
        self._has_outermost &= self._paged.has_outermost(self.seen, self.page, top=False)

    def look_again(self) -> None:
        super().look_again()
        self.rows.again(self.page)

    def _go(self, upward: bool, each: Callable[[bool, int], None]) -> None:
        for pages, move in enumerate(self.to_end(upward=upward, name=self._name)):
            if not upward:
                self.rows.add(self.page, move)
            each(upward, pages)
        self._has_outermost &= self._paged.has_outermost(self.seen, self.page, top=upward)

    def back(self) -> Iterator[tuple[int | None, Sequence[Row]]]:
        """From where the list stands back up to its top, to do something with what was read: every page, and the row it
        begins with. None where rows that look alike leave that open."""
        walk, moved = Walk(self._list, self.seen), Move.about(0.0, RESTING)
        for _ in range(MAX_PAGES):
            first = self.rows.find(walk.page, moved)
            yield first, walk.page
            if first == 0:
                return
            turned = walk.turn(upward=True)
            if turned is None:
                break
            moved = turned
        raise DetectionFailed(f"{self._name}翻不动了。")

    @property
    def walked(self) -> Coverage:
        """What was proven of the list, its rows between the ends included."""
        if self.coverage.missing is not None or not self.rows.loose and self._has_outermost and all(self.rows.views):
            return self.coverage
        return Coverage(self.coverage.top, End(ALIKE if self.rows.loose else "有一行没有读出来"))

    def of[T](self, read: T, unread: str | None = None) -> Covered[T]:
        """What was made of the rows, as all of the list or as a part of it. ``unread``: see ``Coverage.of``."""
        return self.walked.of(read, unread)

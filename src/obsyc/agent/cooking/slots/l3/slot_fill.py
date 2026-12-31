"""Changing what the open slot holds, through its list: the units of an ingredient out by the badges of
its stacks (``take_out``), and units of the chosen one in, stack by stack (``put_in``). Every click is
checked on the slots beside the list, and one whose effect is not the expected one ends the step.
"""

from __future__ import annotations

from typing import Literal, NamedTuple

from obsyc.agent.cooking.ingredients.l3.stack_reader import StackReader
from obsyc.agent.cooking.slots.l2.picker import PopupBar
from obsyc.agent.cooking.vision.batch import MAX_BATCH
from obsyc.agent.layers.l2 import Observation
from obsyc.agent.layers.l2.closed_loop import DetectionFailed
from obsyc.agent.layers.l3.coverage import Whole

from obsyc.agent.cooking.stock import refill
from obsyc.agent.cooking.stock.units import Stack
from obsyc.agent.cooking.slots.l3.picker_list import ALL_TAB, OpenSlot, PageVisitor, Point
from obsyc.agent.cooking.slots.l3.round_budget import Filled, Given, Refused, Share

PLUS_RUNS = 3  # runs of "+" for one stack, each read once after it
PLUS_STALE_LOOKS = 2  # runs refused unsent (stale) before giving up on the stack
STALE_LOOKS = 2  # badge clicks refused unsent (stale) before the take-out fails

# After the badges of a page: no unit of the ingredient is in the slot any more, they give no more of them, or a click went stale.
_Outcome = Literal["over", "no more", "stale"]


def take_out(slot: OpenSlot) -> None:
    """Take every unit of what the slot shows out of it, under the tab of that ingredient, or under 全部 when they do not come out
    there. ``slot.held`` is then what it shows instead: the game tops a short pick up with another ingredient. None once it is
    empty."""
    held, pages = slot.held, slot.pages
    assert held is not None
    pages.show(slot.choice.tab(held))
    out = _TakeOut(slot, held)
    if not out.run() and out.following is None and pages.tab != ALL_TAB and pages.switch(ALL_TAB):
        out = _TakeOut(slot, held)
        out.run()
    if not out.emptied and out.following is None:
        raise Refused(f"没能把「{held}」从槽位里拿出来")
    if out.emptied and held == slot.choice.name and slot.choice.require_stars:
        pages.picker.uncover_badge(pages.stove.observe())
    slot.held = None if out.emptied else out.following


class _TakeOut(PageVisitor):
    """Takes the units of ``held``, which the slot shows, out through the badges of its stacks. A stack's minus can affect any
    slot that uses it: the slots in ``joint`` are about to be filled too and may give theirs back
    together with the active one, those in ``protected`` must not lose any.

    When the slot shows another ingredient (``following``), the units left are that one's, and a badge of ``held`` still there
    counts those of another slot."""

    _seen: Observation  # the latest picture (``_look``)
    _left: int  # units still to come out on it, those of the joint slots too

    def __init__(self, slot: OpenSlot, held: str):
        self._slot, self._held = slot, held
        self._pages, self._picker = slot.pages, slot.pages.picker
        self._tab = slot.pages.tab or ALL_TAB
        self._joint: list[Point] = []
        self._protected = list(slot.others)
        self._before = slot.pages.stove.observe()  # the slot as it shows ``held``
        self.following: str | None = None
        self.emptied = False

    def run(self) -> bool:
        """True when the slot is empty, from the page the survey saw a badge on when it did."""
        self._pages.find(self, self._pages.hints.badge(self._held, self._tab))
        self.emptied = self._look() == 0
        return self.emptied

    def visit(self, pages: StackReader) -> bool:
        for _ in range(STALE_LOOKS + 1):
            if self._look() == 0:
                return True
            outcome = self._click_badges()
            if outcome != "stale":
                return outcome == "over" or self._shows_another(self._pages.stove.observe())
        raise DetectionFailed("取出槽位里的食材时画面一再过期，没有按旧画面继续点。")

    def _shows_another(self, seen: Observation) -> bool:
        """Whether the slot surely shows another ingredient than ``held`` by now, on two pictures."""
        if self._picker.same_icon(self._before, seen, self._slot.center):
            return False
        names = set()
        for _ in range(2):
            icon = self._picker.slot_icon(self._pages.stove.observe(), self._slot.center, self._slot.choice.candidates)
            names.add(icon.name if icon.sure else None)
        name = names.pop()
        self.following = None if names or name == self._held else name
        return self.following is not None

    def _look(self) -> int:
        self._seen, placed = self._slot.read()
        self._left = self._units_left(placed)
        return self._left

    def _units_left(self, placed: int | None) -> int:
        """Units still to come out, when the active slot holds ``placed``."""
        if placed is None:
            raise DetectionFailed("读不到槽位里的数量")
        if placed == 0:
            return 0  # the next slot has its own picker
        for other in self._joint:
            count = self._pages.slots.units(self._seen, other)
            if count is None:
                raise DetectionFailed("读不到槽位里的数量")
            placed += count
        return placed

    def _click_badges(self) -> _Outcome:
        """Click the badges of ``held``'s stacks on the page in view."""
        mine = self._badges()
        if self._slot.pending and len(mine) > 1 and not self._joint:
            self._join_pending()
        for minus in mine:
            if (top := self._pages.top(self._seen)) is not None:
                self._pages.hints.saw_badge(self._held, self._tab, top)
            # Once a pile is empty its minus becomes a click on the ingredient.
            # The slot total can still be positive because of a different pile.
            limit = min(self._left, MAX_BATCH * (1 + len(self._joint)))
            if len(mine) > 1:
                limit = min(limit, self._picker.badge_count(self._seen, minus) or limit)
            outcome = self._click_minus(minus, mine, limit)
            if outcome != "no more":
                return outcome
        return "no more"

    def _badges(self) -> list[Point]:
        """The minus signs of ``held``'s stacks; when none is surely one, those most like it. What a click takes out is checked on
        the slots."""
        found = [(minus, self._picker.badged_icon(self._seen, stack, self._slot.choice.candidates))
                 for minus, stack in self._picker.badges(self._seen)]
        like = [(minus, icon) for minus, icon in found if icon.name == self._held]
        return [minus for minus, icon in like if icon.sure] or [minus for minus, _ in like]

    def _shows_held(self, center: Point) -> bool:
        icon = self._picker.slot_icon(self._seen, center, self._slot.choice.candidates)
        return icon.sure and icon.name == self._held

    def _join_pending(self) -> None:
        """Only return units of several slots together when all of them are about to be filled, never
        those of a kept or unmanaged slot."""
        centers = self._pages.slots.centers(self._seen)
        for other in self._slot.others:
            if self._shows_held(other) and other in centers and centers.index(other) in self._slot.pending:
                self._joint.append(other)
                self._protected.remove(other)
        self._left = self._units_left(self._left)

    def _click_minus(self, minus: Point, mine: list[Point], limit: int) -> _Outcome:
        """Up to ``limit`` clicks on one badge, each decided on the picture after the last. ``mine``: where all of them were."""
        slots = self._pages.slots
        for _ in range(limit):
            self._pages.check_stop()
            if not self._visible(minus) and (outcome := self._uncover(minus, mine)) is not None:
                return outcome
            before = self._left
            others = [slots.units(self._seen, other) for other in self._protected]
            if self._picker.click(self._seen, minus).stale:
                return "stale"
            self._look()
            if any(old is not None and new is not None and new < old for old, new in
                   zip(others, (slots.units(self._seen, other) for other in self._protected))):
                raise DetectionFailed(f"「{self._held}」也放在别的槽位里，减少的是别的槽位")
            if self._left == 0 or self._left < before and self._shows_another(self._seen):
                return "over"
            if self._left >= before:
                return "no more"  # this stack holds none of the active slot's units
        return "no more"

    def _uncover(self, minus: Point, mine: list[Point]) -> _Outcome | None:
        """The cursor stays where it clicked last and can hide the badge: move it off and look again. None
        when the badge is there and nothing else changed."""
        before = self._left
        self._picker.uncover_badge(self._seen)
        self._pages.stove.task.wait(0.1)
        if self._look() != before:
            return "stale"  # re-evaluate a delayed change on the new frame
        if self._visible(minus):
            return None
        # One where none was: it is still there, a little further on. The list was gliding.
        return "stale" if any(not any(_at(badge, old) for old in mine) for badge in self._badges()) else "no more"

    def _visible(self, minus: Point) -> bool:
        return any(_at(badge, minus) for badge, _ in self._picker.badges(self._seen))


def _at(point: Point, other: Point) -> bool:
    return abs(point[0] - other[0]) <= 3 and abs(point[1] - other[1]) <= 3


def put_in(slot: OpenSlot, share: Share, tab: int, back: int) -> Filled:
    """Click the stacks of the slot's ``share`` in order, each looked for from the page the survey of ``tab``
    saw it on, until the slot holds its units. ``back`` are units the take-out returned, which a list
    showing free stock did not count when it was read."""
    pages, choice = slot.pages, slot.choice
    given: list[Given] = []
    separate = None
    _, placed = slot.read()
    for stack in share.stacks:
        if placed is None or placed >= share.units:
            break
        pool = choice.allowed.pool(stack.key)
        most = min((stack.count or 0) + back, share.room.get(pool, 0))
        if most <= 0:
            continue
        pick = _StackPick(slot, stack, min(share.units, placed + most))
        if pages.find(pick, pages.hints.stack(tab, stack.key)) != Whole(True):
            _report_missing(slot, stack, share.stacks)
        before = placed
        _, placed = slot.read()
        if placed is None or placed <= before:
            continue
        share.room[pool] -= placed - before
        given.append(Given(stack, placed - before, most))
        separate = pick.separate
        if separate is not None and placed - before >= separate:
            # This stack can finish a smaller batch. Don't probe it again
            # under its new badge while the other slot is still occupied.
            break
    if placed is None:
        raise DetectionFailed("读不到槽位里的数量")
    return Filled(placed, tuple(given), separate)


def _report_missing(slot: OpenSlot, stack: Stack, stacks: tuple[Stack, ...]) -> None:
    pages, name = slot.pages, slot.choice.name
    pages.stove.task.log(f"选料时列表里没再找到盘点时看到的「{name}」{stack.key.stars}★ 那一格"
                    f"（{stack.count} 个），换下一格。")
    pages.picker.diagnostic(f"指定食材：没再找到「{name}」{stack.key.stars}★", pages.stove.observe(),
                            {"want": name, "stack": _noted(stack), "stacks": [_noted(other) for other in stacks]})


def _noted(stack: Stack) -> list[int | None]:
    """For the failure record: its stars, its quality and its count."""
    return [stack.key.stars, stack.key.rank, stack.count]


class _Click(NamedTuple):
    """What a click on a stack did: the picture after it, the slot's units and the stack's ``− n +`` bar."""

    seen: Observation
    units: int | None
    bar: PopupBar | None


class _StackPick(PageVisitor):
    """Puts units of one surveyed stack in: a click on the stack, then "+" until the slot holds ``limit``."""

    def __init__(self, slot: OpenSlot, stack: Stack, limit: int):
        self._slot, self._stack, self._limit = slot, stack, limit
        self._pages, self._picker = slot.pages, slot.pages.picker
        self.separate: int | None = None  # the stack's count, when it was found beside another one in use
        self._covered = False  # the stack was found by its badge, which hides its stars
        self._tried: set[Point] = set()  # covered stacks of this page that turned out not to be it

    def visit(self, pages: StackReader) -> bool:
        self._tried.clear()
        observation = pages.seen
        target = self._find(observation)
        while target is not None:
            self._pages.check_stop()
            _, before = self._slot.read()
            if before is None or before >= self._limit:
                return True
            point = self._click(observation, target)
            if point is None:
                return False  # gone from this picture: look on
            click = self._after_click(before)
            failure = self._check_card(click, point, before) if self._covered else None
            if failure is None:
                self._press_plus(click)
                return True
            self._tried.add(point)
            observation = self._pages.settled()
            target = self._find(observation)
            if self._slot.units(observation) != before:
                raise DetectionFailed("查看食材详情后，槽位数量与预期不符")
            if target is None or len(self._tried) >= MAX_BATCH:
                if click.units == before:
                    return True  # this stack has no free unit
                raise DetectionFailed(failure)
        return False

    def _find(self, observation: Observation) -> Point | None:
        """The stack on this page: rather one that no slot uses, and one with the count surveyed."""
        choice, stars, rank, count = self._slot.choice, self._stack.key.stars, self._stack.key.rank, self._stack.count
        self._covered, self.separate = False, None
        cells = [cell for cell in self._picker.cells(observation, {choice.name}, choice.candidates, counts=True)
                 if cell.name == choice.name and cell.rank == rank]
        same = [cell for cell in cells if cell.stars == stars and cell.count != 0]
        if not same and choice.require_stars and stars:
            # A survey may know a level's total but not how the game split it.
            # Counts only rank candidates. Check each covered stack on its detail card.
            same = self._pages.in_use(observation, [cell for cell in cells if not cell.stars and cell.count != 0
                                                    and cell.center not in self._tried])
            self._covered = True
        if not same:
            return None
        # Only a visible badge on a different ring proves an independent refill.
        badged = self._pages.in_use(observation, cells) if len(cells) > 1 else []
        target = min(same, key=lambda cell: (cell in badged, cell.count != count, refill.order(Stack(self._stack.key, cell.count))))
        if badged and target not in badged:
            self.separate = target.count
        return target.center

    def _click(self, observation: Observation, target: Point) -> Point | None:
        """Click the stack, found at ``target`` on ``observation``. Do not run the whole list detector
        twice on one image: only a stale click locates the stack afresh, on its replacement."""
        def locate(seen: Observation) -> Point | None:
            return target if seen is observation else self._find(seen)

        return self._picker.click_found(observation, locate, delay=0.35)[1]

    def _after_click(self, before: int) -> _Click:
        seen, units = self._slot.read()
        bar = self._picker.popup(seen)
        if self._covered and units == before:
            # The other slot may already have taken the entire stack.
            seen = self._pages.settled()
            units = self._slot.units(seen)
            bar = self._picker.popup(seen)
        return _Click(seen, units, bar)

    def _check_card(self, click: _Click, point: Point, before: int) -> str | None:
        """None when the detail card confirms the unit just put in from a covered stack. Otherwise why
        not, with the slot as it was before the click."""
        name = self._slot.choice.name
        if click.units == before:
            return f"「{name}」这一堆没有放入槽位"
        if click.units != before + 1:
            raise DetectionFailed(f"未能确认刚放入 1 个「{name}」")
        try:
            if self._picker.check_ingredient(click.seen, name, self._stack.key.stars, self._slot.choice.candidates):
                return None
            why = f"未能从详情确认「{name}」的星级"
        except DetectionFailed as error:
            why = str(error)
        self._slot.take_back(click.seen, point, before)
        return f"{why}，已撤回刚放入的 1 个食材"

    def _press_plus(self, click: _Click) -> None:
        """"+" in runs: as many as the slot still needs, read once after each run; a run
        that fell short is made up by the next (at most ``PLUS_RUNS``)."""
        seen, units, bar = click
        runs = looks = 0
        while runs < PLUS_RUNS and looks <= PLUS_STALE_LOOKS:
            if units is None or units >= self._limit or bar is None:
                break
            if runs:
                self._pages.stove.task.log(f"选料连点「+」后槽位里是 {units} 个，要 {self._limit} 个，补点第 {runs + 1} 轮。")
            before = units
            stale = self._picker.press(seen, bar.plus, self._limit - units).stale  # decided on the latest picture
            seen, units = self._slot.read()
            if stale:
                looks += 1
                bar = self._picker.popup(seen)  # nothing went out: aim again on the new picture, or stop
                continue
            runs += 1
            if units == before:
                break  # this stack has no more

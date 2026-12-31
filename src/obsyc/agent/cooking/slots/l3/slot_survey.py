"""Reading the stock of chosen ingredients off a slot's list: every stack with its stars and units,
each once although the pages overlap, and the stars that a stack's badge hides while it is in use.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass, replace
from typing import NamedTuple

from obsyc.agent.cooking.ingredients.l2.stack_list import StackList
from obsyc.agent.cooking.ingredients.l3.stack_reader import StackReader
from obsyc.agent.cooking.slots.l2.picker import ListCell
from obsyc.agent.cooking.vision.batch import MAX_BATCH
from obsyc.agent.layers.l2 import Observation
from obsyc.agent.layers.l2.closed_loop import DetectionFailed
from obsyc.agent.layers.l3.coverage import Coverage, Covered

from obsyc.agent.cooking.slots.l3.chosen_slot import SlotChoice
from obsyc.agent.cooking.slots.l3.picker_list import ALL_TAB, OpenSlot, PageVisitor, PickerList, Point
from obsyc.agent.cooking.stock.ledger import Badge, Survey
from obsyc.agent.cooking.stock.units import Stack, StackKey

_Found = dict[str, list[Stack]]  # stacks by ingredient
_Hidden = dict[str, list[tuple[int, int | None]]]  # the (rank, count) of those whose stars a badge hides


@dataclass(frozen=True)
class _StackReading:
    """One ring on a picker page."""

    cell: ListCell
    margin: float  # px of the panel to the nearer edge of what the list shows
    thumb: tuple[int, int] | None

    def clarity(self) -> tuple[bool, bool, float]:
        return bool(self.cell.stars), self.cell.count is not None, self.margin


class _Rings:
    """The stacks met on a walk, each once: the pages overlap."""

    def __init__(self, stacks: StackList):
        self._stacks = stacks
        self._placed: dict[tuple[int, int], _StackReading] = {}

    @property
    def readings(self) -> list[_StackReading]:
        """As they stand in the list."""
        return [self._placed[place] for place in sorted(self._placed)]

    def clear(self) -> None:
        self._placed.clear()

    def add(self, pages: StackReader, cells: Sequence[ListCell]) -> None:
        """Match by the place in the list, never by quantity. Keep the reading away from the list edge."""
        thumb, (top, bottom), (sx, sy) = self._stacks.thumb(pages.seen), self._stacks.layout.view, pages.seen.scales
        for cell in cells:
            x, y = cell.center[0] / sx, 360 + (cell.center[1] - 360) / sy
            if (place := pages.place(x, y)) is None:
                continue
            new, old = _StackReading(cell, min(y - top, bottom - y), thumb), self._placed.get(place)
            if old is None or new.clarity() > old.clarity():
                self._placed[place] = new


class _InSlots(NamedTuple):
    """The stacks of a page that are in some slot, and the dish's slots on the same picture."""

    stacks: list[ListCell]
    centers: list[Point]
    active: Point  # the slot whose list is open
    placed: int | None  # its units; None when no count reads


class _PageReader:
    """Reads the page in view, looking up the stars a badge hides where that changes no slot."""

    def __init__(self, pages: PickerList):
        self.pages = pages
        self.picker = pages.picker

    def with_stars(self, observation: Observation, choice: SlotChoice) -> list[ListCell]:
        """The stacks of the chosen ingredient on this page, with the stars a badge hides looked up on the
        stack's detail card where that is safe."""
        cells = self._stacks(observation, choice, {choice.name})
        if not choice.require_stars or all(cell.stars for cell in cells):
            return cells
        used = self._in_slots(observation, choice, cells)
        if used is None or not self._may_look_up(observation, choice, used):
            return cells
        slot = OpenSlot(self.pages, choice, used.active, placed=used.placed or 0)
        for index, cell in enumerate(used.stacks):
            if cell.stars:
                continue
            stars = self._card_stars(observation, slot, cell, again=index > 0)
            if stars is not None:
                cells[cells.index(cell)] = replace(cell, stars=stars)
        return cells

    def _may_look_up(self, observation: Observation, choice: SlotChoice, used: _InSlots) -> bool:
        """A click on a stack in use opens its card and changes no slot when the active one is full of
        it, or empty and gives back the unit it gets from the only such stack."""
        if used.placed == MAX_BATCH:
            return self.held(observation, used.active, choice) == choice.name
        if len(used.stacks) > 1:
            # Never guess which slot a minus button would affect.
            holders = [self.held(observation, center, choice) for center in used.centers]
            if holders.count(choice.name) > 1:
                raise DetectionFailed(f"多个槽位使用不同堆的「{choice.name}」，无法确认该退回哪一堆")
            return False
        return used.placed == 0 or (used.placed is None and self.picker.slot_empty(observation, used.active))

    def with_badges(self, observation: Observation, choice: SlotChoice, names: Collection[str],
                    badges: dict[str, Badge], *, single_only: bool = False) -> list[ListCell]:
        """The stacks of ``names`` on this page. The stacks a full active slot holds are looked up on their
        detail cards, and a single one's badge is added to ``badges``."""
        cells = self._stacks(observation, choice, names)
        used = self._in_slots(observation, choice, cells) if choice.require_stars and cells else None
        # Collecting alternatives must never select one in a non-full slot.
        if used is None or used.placed != MAX_BATCH:
            return cells
        name = self.held(observation, used.active, choice)
        mine = [cell for cell in used.stacks if cell.name == name]
        if name is None or name not in names or name in badges or not mine or (single_only and len(mine) > 1):
            return cells
        slot = OpenSlot(self.pages, choice, used.active, placed=used.placed)
        for index, cell in enumerate(mine):
            stars = self._card_stars(observation, slot, cell, again=index > 0)
            if stars is None:
                continue
            cells[cells.index(cell)] = replace(cell, stars=stars)
            if len(mine) == 1:
                # Several separate badges must never certify a single automatic refill.
                minus = self.pages.minus(observation, cell.center)
                if minus and (taken := self.picker.badge_count(observation, minus)):
                    badges[name] = Badge(StackKey(cell.rank, stars, name), taken, cell.count)
        return cells

    def note_badges(self, observation: Observation, choice: SlotChoice, tab: int) -> None:
        """Remember this page for every stack in use on it, to take it out from there."""
        top = self.pages.top(observation)
        if top is not None:
            for _, stack in self.picker.badges(observation):
                icon = self.picker.badged_icon(observation, stack, choice.candidates)
                if icon.sure and icon.name:
                    self.pages.hints.saw_badge(icon.name, tab, top)

    def _stacks(self, observation: Observation, choice: SlotChoice, names: Collection[str]) -> list[ListCell]:
        return [cell for cell in self.picker.cells(observation, names, choice.candidates, counts=True)
                if cell.name in names]

    def held(self, observation: Observation, center: Point, choice: SlotChoice) -> str | None:
        """The ingredient the slot at ``center`` surely shows."""
        icon = self.picker.slot_icon(observation, center, choice.candidates)
        return icon.name if icon.sure else None

    def _in_slots(self, observation: Observation, choice: SlotChoice, cells: Sequence[ListCell]) -> _InSlots | None:
        """None when no stack of ``cells`` is in use, or the picture does not show the active slot."""
        stacks = self.pages.in_use(observation, cells)
        if not stacks:
            return None
        centers = self.pages.slots.centers(observation)
        if choice.index >= len(centers):
            return None
        active = centers[choice.index]
        counts = self.picker.slot_counts(observation, active)
        return _InSlots(stacks, centers, active, counts[0] if counts is not None else None)

    def _card_stars(self, observation: Observation, slot: OpenSlot, stack: ListCell, *, again: bool) -> int | None:
        """The stars on the detail card a click on ``stack`` opens; None when it did not open or read. A
        full slot can inspect its selected stacks without adding a unit; an empty one gets a unit,
        which is taken back. ``again``: not the first stack looked at on this page."""
        assert stack.name is not None
        candidates = slot.choice.candidates
        if again:
            # The previous click may have moved the list. Verify the next ring afresh.
            observation = self.pages.settled()
            if slot.units(observation) != MAX_BATCH:
                raise DetectionFailed("查看食材详情后，槽位数量与预期不符")
            current = self.picker.cells(observation, {stack.name}, candidates, counts=True)
            if stack not in self.pages.in_use(observation, current):
                return None
        self.pages.check_stop()
        command = self.picker.click(observation, stack.center, delay=0.35)
        if command.stale or command.not_sent:
            return None
        full = slot.placed == MAX_BATCH
        fresh, placed = slot.read()
        if placed != (MAX_BATCH if full else 1):
            raise DetectionFailed("查看食材详情后，槽位数量与预期不符")
        try:
            return self.picker.detail_stars(fresh, stack.name, candidates)
        finally:
            if not full:
                slot.take_back(fresh, stack.center, 0)


def _key(cell: ListCell) -> StackKey:
    assert cell.name is not None  # only named cells are kept of a page
    return StackKey(cell.rank, cell.stars, cell.name)


class _IngredientWalk(PageVisitor):
    """Surveys one ingredient. ``known`` are the stacks its last survey found: a walk that began near
    them is over once they were all met again and a page shows no more of it."""

    def __init__(self, page: _PageReader, choice: SlotChoice, tab: int, *, badges: bool):
        self._page = page
        self._choice, self._tab, self._badges = choice, tab, badges
        self._known = page.pages.hints.known(choice.name, tab)
        self.rings = _Rings(page.pages.stacks)

    def visit(self, pages: StackReader) -> bool:
        found = self._page.with_stars(pages.seen, self._choice)
        self.rings.add(pages, found)
        if self._badges:
            self._page.note_badges(pages.seen, self._choice, self._tab)
        return not found and self.complete()

    def may_begin(self, pages: StackReader) -> bool:
        """Not on a page that already shows a stack: others may be above it."""
        name, picker = self._choice.name, self._page.picker
        return self._page.pages.stacks.at_top(pages.seen) or not any(
            cell.name == name for cell in picker.cells(pages.seen, {name}, self._choice.candidates))

    def complete(self) -> bool:
        # An empty page alone never proves that later star levels are absent.
        return bool(self._known) and self._known.issubset(
            _key(ring.cell) for ring in self.rings.readings if ring.thumb is not None)

    def restart(self) -> None:
        self._known.clear()
        self.rings.clear()


class _TabWalk(PageVisitor):
    """Surveys several ingredients to the end of the list: stacks of one can be several pages apart."""

    def __init__(self, page: _PageReader, choice: SlotChoice, names: set[str], tab: int, plain: Collection[str]):
        self._page = page
        self._choice, self._names, self._tab, self._plain = choice, names, tab, plain
        self.badges: dict[str, Badge] = {}
        self._rings = _Rings(page.pages.stacks)

    def visit(self, pages: StackReader) -> bool:
        self._page.note_badges(pages.seen, self._choice, self._tab)
        cells = self._page.with_badges(pages.seen, self._choice, self._names, self.badges)
        self._rings.add(pages, cells)
        return False

    def stacks(self) -> tuple[_Found, _Hidden]:
        """What the walk met. The pages are remembered of those whose stars read."""
        found: _Found = {name: [] for name in self._names}
        hidden: _Hidden = {}
        for ring in self._rings.readings:
            cell = ring.cell
            if cell.name is None:
                continue
            if not cell.stars and cell.name not in self._plain:
                hidden.setdefault(cell.name, []).append((cell.rank, cell.count))
                continue
            found[cell.name].append(Stack(_key(cell), cell.count))
            if ring.thumb is not None:
                self._page.pages.hints.saw_stack(self._tab, _key(cell), ring.thumb[0])
        return found, hidden


class SlotSurveyor:
    """Reads the list of the open slot (``PickerList``)."""

    def __init__(self, pages: PickerList):
        self._pages = pages
        self._page = _PageReader(pages)

    def survey(self, choice: SlotChoice, tab: int, held: str | None = None) -> Covered[Survey]:
        """The stacks of the chosen ingredient, top to bottom. Its stacks
        can be separated. Walk to the end on the first survey, then use the pages of
        each stack, and of a stack of ``held`` in a slot when one shows on the way, for the steps
        after (``slot_fill``). Starts above where the stacks began last time, unless that page
        already shows one of them, and is over once all of those were met again: then it knows as
        much as the survey that found them."""
        walk = _IngredientWalk(self._page, choice, tab, badges=held is not None or choice.require_stars)
        hints = self._pages.hints
        walked = self._pages.survey(walk, hints.first(choice.name, tab)) or hints.walked(choice.name, tab)
        tops: dict[StackKey, int] = {}
        for ring in walk.rings.readings:
            if ring.thumb is not None:
                tops.setdefault(_key(ring.cell), ring.thumb[0])
        hints.replace(choice.name, tab, tops, walked)
        stacks = tuple(Stack(_key(ring.cell), ring.cell.count) for ring in walk.rings.readings)
        hidden = choice.require_stars and any(not stack.key.stars for stack in stacks)
        return walked.of(Survey(tab, stacks), unread=_hidden_stars(choice.name) if hidden else None)

    def survey_selected(self, choices: Sequence[SlotChoice], wanted: set[str],
                        plain: Collection[str] = ()) -> dict[str, Covered[Survey]]:
        """Read the selected ingredients together, once per compatible picker and tab. The stacks whose stars a
        badge hides are left out, and then a level may have more units than its stacks say. ``plain`` are those without star
        levels: a stack of any other that shows no stars has them hidden."""
        readings: dict[str, Covered[Survey]] = {}
        for choice in choices:
            for name in choice.names:
                if name not in wanted or name in readings:
                    continue
                tab = choice.tab(name)
                names = {item for item in wanted.intersection(choice.candidates) - readings.keys()
                         if choice.tab(item) == tab}
                self._pages.check_stop()
                readings.update(self._survey_tab(choices, choice, names, tab, plain))
        return readings

    def _survey_tab(self, choices: Sequence[SlotChoice], choice: SlotChoice, names: set[str],
                    tab: int, plain: Collection[str]) -> dict[str, Covered[Survey]]:
        """Read ``names`` under ``tab`` (or 全部) of the list that ``choice``'s slot opens."""
        with self._pages.opened(choice.index):
            if not self._pages.switch(tab):
                tab = ALL_TAB
                if not self._pages.switch(tab):
                    raise DetectionFailed("食材列表没能切换分类")
            walk = _TabWalk(self._page, choice, names, tab, plain)
            walked = self._pages.survey(walk) or Coverage()
        found, hidden = walk.stacks()
        for name in found:
            self._pages.hints.surveyed(name, tab, walked)
        if hidden:
            self._resolve_hidden(choices, tab, found, hidden, walk.badges)
            # Known pages from a partial survey could end the next walk before a hidden stack.
            for name in hidden:
                self._pages.hints.forget(name, tab)
        return {name: walked.of(Survey(tab, tuple(stacks), walk.badges.get(name)),
                                unread=_hidden_stars(name) if name in hidden else None)
                for name, stacks in found.items()}

    def _resolve_hidden(self, choices: Sequence[SlotChoice], tab: int, found: _Found, hidden: _Hidden,
                        badges: dict[str, Badge]) -> None:
        """Only a full slot can show its own stack's stars without adding another unit."""
        slots = self._pages.slots
        seen = self._pages.stove.observe()
        centers = slots.centers(seen)
        for choice in choices:
            if choice.index >= len(centers):
                continue
            center = centers[choice.index]
            name = self._page.held(seen, center, choice)
            # A confirmed badge has already been counted at its own position.
            if not name or name in badges or name not in hidden or len(hidden[name]) != 1:
                continue
            counts = self._pages.picker.slot_counts(seen, center)
            if not counts or counts[0] != MAX_BATCH:
                continue
            badge = self.check_badge(replace(choice, name=name, require_stars=True), tab)
            rank, count = hidden[name][0]
            if badge is None or badge.stack.rank != rank or count is None:
                continue
            found[name].append(Stack(badge.stack, count))
            badges[name] = replace(badge, owned=count)
            self._pages.hints.is_badge(tab, badge.stack)
            del hidden[name]

    def check_badge(self, choice: SlotChoice, tab: int) -> Badge | None:
        """Check only the current/recent page of a full slot, without walking the list."""
        pages = self._pages
        badges: dict[str, Badge] = {}
        with pages.opened(choice.index):
            if pages.switch(tab):
                seen = pages.settled()
                top = pages.hints.badge(choice.name, tab)
                for attempt in range(2):
                    pages.check_stop()
                    self._page.with_badges(seen, choice, {choice.name}, badges, single_only=True)
                    if badges or attempt or top is None or pages.top(seen) in (None, top):
                        break
                    seen = pages.stacks.back_to(seen, top)
        return badges.get(choice.name)


def _hidden_stars(name: str) -> str:
    return f"未能确认「{name}」被遮挡的星级"

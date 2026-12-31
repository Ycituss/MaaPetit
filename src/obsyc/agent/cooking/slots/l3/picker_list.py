"""The list a slot opens (``IngredientPicker``) as the steps of choosing an ingredient use it: opened
from the cooking screen, walked page by page, from a remembered page when there is one, and closed
back to the cooking screen. The dish's slots stay in view beside it (``SlotReader``).

What these steps may use of the cooking screen is ``StoveView``, which has no 开始烹饪.
"""

from __future__ import annotations

from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Protocol

from obsyc.agent.cooking.ingredients.l2.stack_list import StackList
from obsyc.agent.cooking.ingredients.l3.stack_reader import StackReader
from obsyc.agent.cooking.slots.l2.picker import IngredientPicker, ListCell
from obsyc.agent.cooking.vision.batch import Batch
from obsyc.agent.cooking.vision import CookStartButton, SlotSafetyReport
from obsyc.agent.cooking.vision.slots import RARITY_RANK
from obsyc.agent.layers.l2 import Observation
from obsyc.agent.layers.l2.closed_loop import DetectionFailed
from obsyc.agent.layers.l3.coverage import Coverage, Covered, Whole
from obsyc.agent.layers.l3.failure import MacroFailed
from obsyc.agent.layers.task import Task
from obsyc.agent.task_control import TaskStopped

from obsyc.agent.cooking.slots.l3.chosen_slot import SlotChoice
from obsyc.agent.cooking.stock.units import StackKey

# Page turns a walk from a remembered page may take before it starts over from the top.
HINT_PAGES = 3
SURVEY_ABOVE = 2  # pages above the first stack last seen that a later survey begins at
ALL_TAB = 0  # 全部
STOPPED = "任务已停止"

Point = tuple[int, int]


class StoveView(Protocol):
    """What the slot macros may use of the cooking screen (``CookingStoveVision``): looking at it, and the
    task. It has no 开始烹饪."""

    task: Task

    def observe(self) -> Observation: ...

    def slots(self, observation: Observation, max_quality: str) -> SlotSafetyReport: ...

    def button(self, observation: Observation) -> CookStartButton | None: ...

    def batch(self, observation: Observation, button: CookStartButton) -> Batch: ...


@dataclass(frozen=True)
class SlotRow:
    """One of the dish's slots. ``rank``: the quality that its background shows, None when that does not tell, nor for an ``empty`` one."""

    center: Point
    rank: int | None = None
    empty: bool = False


class SlotReader:
    """The dish's slots on the cooking screen, also in view beside an open list: where they are and
    how many units each holds."""

    def __init__(self, stove: StoveView, picker: IngredientPicker):
        self._stove = stove
        self._picker = picker
        # The dish has no batch control, so no counts under its slots: as of the last ``first_look``.
        self._bare = False

    def rows(self, observation: Observation) -> list[SlotRow]:
        """The dish's slots from the top, the empty ones among them: an index counts them all. The stove looks at the quality of
        what is in them, and does not see an empty one whose list is closed."""
        found = [SlotRow(slot.center, RARITY_RANK.get(slot.rarity)) for slot in self._stove.slots(observation, "gold").slots]
        empty = self._picker.empty_slots(observation, [slot.center for slot in found])
        return sorted([*found, *(SlotRow(center, empty=True) for center in empty)], key=lambda slot: slot.center[1])

    def centers(self, observation: Observation) -> list[Point]:
        return [slot.center for slot in self.rows(observation)]

    def first_look(self, center: Point) -> int | None:
        """Units in the slot before anything is done to it (``read``), learning on the way whether the
        dish has a batch control."""
        self._bare = False
        seen, placed = self.read(center)
        if not placed and self._without_bar(seen):
            self._bare = True
            placed = self.units(seen, center)
        return placed

    def read(self, center: Point) -> tuple[Observation, int | None]:
        """Units in the slot (``units``) on a new picture, looked at twice before giving up."""
        for _ in range(2):
            observation = self._stove.observe()
            units = self.units(observation, center)
            if units is not None:
                return observation, units
            self._stove.task.wait(0.2)
        return observation, None

    def units(self, observation: Observation, center: Point) -> int | None:
        """Units in the slot on ``observation``: its ``placed/portions`` text, 0 for an empty slot
        (dark, no text). The game writes no text under the slots of a dish below 掌握, which cooks
        one portion at a time (realtest 2026-12-21: 番茄炸鱼披萨 at 入门): a filled slot holds 1
        there. On any other dish its count did not read (None)."""
        counts = self._picker.slot_counts(observation, center)
        if counts is not None:
            return counts[0]
        if self._picker.slot_empty(observation, center):
            return 0
        return 1 if self._bare else None

    def _without_bar(self, observation: Observation) -> bool:
        """The cooking screen shows 开始烹饪 and surely no batch control."""
        button = self._stove.button(observation)
        return button is not None and self._stove.batch(observation, button).state == "none"


class PageHints:
    """Where things were seen in the list, as the thumb top of their page, by tab: each stack, an
    ingredient's first stack, and a stack of it in a slot (its badge)."""

    def __init__(self) -> None:
        self.stacks: dict[tuple[int, StackKey], int] = {}
        self._first: dict[tuple[str, int], int] = {}
        self._badges: dict[tuple[str, int], int] = {}
        self._walked: dict[tuple[str, int], Coverage] = {}  # how much of the list the survey had seen that found the stacks

    def stack(self, tab: int, stack: StackKey) -> int | None:
        return self.stacks.get((tab, stack))

    def first(self, name: str, tab: int) -> int | None:
        return self._first.get((name, tab))

    def badge(self, name: str, tab: int) -> int | None:
        """The page of a stack in a slot, else of the first stack."""
        return self._badges.get((name, tab), self.first(name, tab))

    def known(self, name: str, tab: int) -> set[StackKey]:
        """The stacks remembered."""
        return {stack for category, stack in self.stacks if (stack.name, category) == (name, tab)}

    def walked(self, name: str, tab: int) -> Coverage:
        """How much of the list the survey had seen that found these stacks."""
        return self._walked.get((name, tab), Coverage())

    def saw_badge(self, name: str, tab: int, top: int) -> None:
        self._badges[name, tab] = top

    def saw_stack(self, tab: int, stack: StackKey, top: int) -> None:
        """A stack met going down the list: the first page of each and of the ingredient counts."""
        self.stacks.setdefault((tab, stack), top)
        self._first.setdefault((stack.name, tab), top)

    def is_badge(self, tab: int, stack: StackKey) -> None:
        """The stack in a slot turned out to be this one."""
        if (stack.name, tab) in self._badges:
            self.stacks[tab, stack] = self._badges[stack.name, tab]

    def replace(self, name: str, tab: int, pages: Mapping[StackKey, int], walked: Coverage) -> None:
        """A survey of the ingredient: the page of each stack, and how much of the list it has seen."""
        self.forget(name, tab)
        for stack, top in pages.items():
            self.stacks[tab, stack] = top
        if pages:
            self._first[name, tab] = min(pages.values())
            self._walked[name, tab] = walked

    def surveyed(self, name: str, tab: int, walked: Coverage) -> None:
        """The survey is over that met the stacks going down the list (``saw_stack``)."""
        self._walked[name, tab] = walked

    def forget(self, name: str, tab: int) -> None:
        """Discard inventory hints for one ingredient. Keep badge locations for taking it out."""
        self._first.pop((name, tab), None)
        self._walked.pop((name, tab), None)
        for stack in self.known(name, tab):
            del self.stacks[tab, stack]


class PageVisitor:
    """What a walk shows the pages of the list to. The other methods matter only to a walk that
    begins at a remembered page: the list may have changed since."""

    def visit(self, pages: StackReader) -> bool:
        """Look at (or act on) the page in view, whose picture is ``pages.seen``. True ends the walk."""
        raise NotImplementedError

    def may_begin(self, pages: StackReader) -> bool:
        """The page the walk came to is one it may begin at."""
        return True

    def complete(self) -> bool:
        """At the end of the list: the pages since that one showed everything the visit came for."""
        return False

    def restart(self) -> None:
        """The walk starts over from the top: what was tallied so far is counted again."""


class PickerList:
    """The list of the slot that is open, one at a time."""

    def __init__(self, stove: StoveView, picker: IngredientPicker, slots: SlotReader):
        self.stove = stove
        self.picker = picker
        self.slots = slots
        self.hints = PageHints()
        self.tab: int | None = None  # the tab in view, once this opening showed one

    @property
    def stacks(self) -> StackList:
        """The stacks of the open list, for turning it."""
        return self.picker.stack_list

    def check_stop(self) -> None:
        if self.stove.task.stopped:
            raise TaskStopped(STOPPED)

    # ── opening and closing ─────────────────────────────────────────────
    def open(self, observation: Observation, index: int) -> None:
        """Click slot ``index`` on the cooking screen and see its list open."""
        def slot_center(seen: Observation) -> Point | None:
            found = self.slots.centers(seen)
            return found[index] if index < len(found) else None

        self.tab = None
        self.picker.click_found(observation, slot_center, delay=0.4)
        for _ in range(4):
            if self.picker.is_open(self.stove.observe()):
                return
            self.stove.task.wait(0.25)
        raise MacroFailed("点开食材槽后没有出现食材列表")

    def close(self) -> None:
        """Back to the cooking screen, seen there on two pictures."""
        # 开始烹饪 is visible behind the picker too. Only retry after the list title
        # has stayed visible, never on an uncertain screen or a delayed transition.
        picker, stove = self.picker, self.stove
        seen = stove.observe()
        for attempt in range(2):
            self.check_stop()
            if picker.is_open(seen):
                try:
                    picker.back(seen, retry=bool(attempt))
                except DetectionFailed as error:
                    raise MacroFailed(f"关闭食材列表失败：{error}") from error
            visible = returned = 0
            # Allow a second confirming frame if the picker disappeared on the last poll.
            polls = 4
            for poll in range(polls + 1):
                if poll == polls and not returned:
                    break
                stove.task.wait(0.08 if returned else 0.3)
                self.check_stop()
                seen = stove.observe()
                if picker.is_open(seen):
                    visible += 1
                    returned = 0
                else:
                    visible = 0
                    returned = returned + 1 if stove.button(seen) is not None else 0
                    if returned >= 2:
                        return
            if attempt or visible < 2:
                break
            stove.task.log("食材列表仍在，重新确认后尝试按 Esc 返回烹饪界面。")
            seen = stove.observe()
        # A new recipe cannot safely be selected from an unconfirmed screen.
        raise MacroFailed("没能从食材列表回到烹饪界面，请确认游戏在前台且右上角返回键未被遮挡")

    @contextmanager
    def opened(self, index: int) -> Generator[None]:
        """Look something up in the list of slot ``index``: closed again also when a step in it fails,
        but not after a stop."""
        self.open(self.stove.observe(), index)
        try:
            yield
        except DetectionFailed as error:
            raise MacroFailed(str(error)) from error
        finally:
            if not self.stove.task.stopped:
                self.close()

    # ── tabs ────────────────────────────────────────────────────────────
    def switch(self, tab: int) -> bool:
        """Show ``tab``; False when the list did not switch."""
        if not self.picker.show_tab(tab):
            return False
        self.tab = tab
        return True

    def show(self, tab: int) -> int:
        """Show an ingredient's own tab, which is shorter to walk than 全部, else 全部. The tab in view."""
        if self.tab == tab or self.switch(tab):
            return tab
        if tab != ALL_TAB and (self.tab == ALL_TAB or self.switch(ALL_TAB)):
            return ALL_TAB
        raise DetectionFailed("食材列表没能切换分类")

    # ── pages ───────────────────────────────────────────────────────────
    def settled(self) -> Observation:
        """The list once it holds still (it slides in, and redraws after a tab change)."""
        return self.stacks.settle().latest

    def survey(self, reader: PageVisitor, first: int | None = None) -> Coverage | None:
        """Show ``reader`` every page: from ``SURVEY_ABOVE`` pages above ``first`` (a page seen before),
        or from the top. None once it has what it came for, else what was seen of the list."""
        return self._walk(self.settled(), reader, first, before=SURVEY_ABOVE)

    def find(self, seeker: PageVisitor, page: int | None) -> Covered[bool]:
        """Look for something seen on ``page``: in view already, from that page down, or else from the
        top. Whether the list has it."""
        here = StackReader(self.stacks, self.settled(), from_top=False)
        self.check_stop()
        left = None if seeker.visit(here) else self._walk(self._now(here), seeker, page, before=0)
        return Whole(True) if left is None else left.of(False)

    def _now(self, pages: StackReader) -> Observation:
        """The page in view, on a new picture when something was clicked on it."""
        return pages.seen if self.stacks.is_current(pages.seen) else self.settled()

    def _walk(self, seen: Observation, visitor: PageVisitor, page: int | None, *, before: int) -> Coverage | None:
        """From ``before`` pages above ``page``, a few pages down; from the top when that did not find it.
        Not so when the list ends there and the visitor has seen everything it came for. None once it has,
        else what was seen of the list."""
        if page is not None and self.stacks.thumb(seen) is not None:
            pages = StackReader(self.stacks, self.stacks.back_to(seen, page, before=before), from_top=False, past=self._past)
            if visitor.may_begin(pages):
                for turn, _ in enumerate(pages):
                    self.check_stop()
                    if visitor.visit(pages):
                        return None
                    if turn == HINT_PAGES:
                        break
                else:
                    if visitor.complete():
                        return None
            self.stove.task.log("食材列表在记下的位置附近没找到，从顶上重新找。")
            visitor.restart()
            seen = self._now(pages)
        pages = StackReader(self.stacks, seen, past=self._past)
        for _ in pages:
            self.check_stop()
            if visitor.visit(pages):
                return None
        return pages.walked

    def _past(self, observation: Observation) -> bool:
        """Nothing for the slot comes from here on: what does is not looked for in its list either."""
        return self.tab is not None and self.picker.past_all(observation, self.tab)

    def top(self, observation: Observation) -> int | None:
        """Where the page in view stands in the list (``PageHints``)."""
        thumb = self.stacks.thumb(observation)
        return thumb[0] if thumb is not None else None

    # ── badges ──────────────────────────────────────────────────────────
    def in_use(self, observation: Observation, cells: Sequence[ListCell]) -> list[ListCell]:
        """Those of ``cells`` under a badge. Use only badges and icons from the same frame: seeking
        can shift the entire grid."""
        badges = [stack for _, stack in self.picker.badges(observation)]
        return [cell for cell in cells if any(_near(stack, cell.center) for stack in badges)]

    def minus(self, observation: Observation, stack: Point) -> Point | None:
        """The minus button of the badge on ``stack``."""
        return next((button for button, center in self.picker.badges(observation) if _near(center, stack)), None)


def _near(a: Point, b: Point) -> bool:
    return abs(a[0] - b[0]) <= 10 and abs(a[1] - b[1]) <= 10


@dataclass
class OpenSlot:
    """The slot whose list is open: read beside the list, and changed through it."""

    pages: PickerList
    choice: SlotChoice
    center: Point
    others: tuple[Point, ...] = ()  # the dish's other slots
    pending: tuple[int, ...] = ()  # those of them (by index) still to be filled on a change of ingredients
    held: str | None = None  # the ingredient in it, None once it is empty
    placed: int = 0  # units of ``held`` when the list was opened

    def read(self) -> tuple[Observation, int | None]:
        """A new picture and the units in the slot."""
        return self.pages.slots.read(self.center)

    def units(self, observation: Observation) -> int | None:
        return self.pages.slots.units(observation, self.center)

    def take_back(self, seen: Observation, stack: Point, before: int) -> None:
        """Remove just the unit placed in the active slot, never a neighbouring stack."""
        pages, picker = self.pages, self.pages.picker
        pages.check_stop()
        # The quantity bar stops at one. The red badge on the same stack can also
        # take out the last unit, including a probe on a stack shared by two slots.
        minus = pages.minus(seen, stack)
        if minus is None and before:
            bar = picker.popup(seen)
            if bar and bar.count is not None and bar.count > 1:
                minus = bar.minus
        if minus is None:
            raise DetectionFailed("没找到刚放入的食材的减号")
        others = {center: pages.slots.units(seen, center) for center in pages.slots.centers(seen)
                  if abs(center[1] - self.center[1]) > 10}
        command = picker.click(seen, minus)
        if command.stale or command.not_sent:
            raise DetectionFailed("没能撤回刚放入的食材")
        fresh, after = self.read()
        if after != before:
            raise DetectionFailed("撤回食材后未能确认槽位数量")
        if any(count is not None and pages.slots.units(fresh, center) != count for center, count in others.items()):
            raise DetectionFailed("撤回食材后未能确认其他槽位数量")
        # The other slot may still own this stack. Leave its badge visible for the fill.
        picker.uncover_badge(fresh)

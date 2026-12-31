"""L3 macros for the ingredient list: be in free cooking, open 全部, and walk the list page by page.

Each macro checks for a stop request before every input and re-observes after
it. A macro either finishes or raises ``MacroFailed`` with a user-facing reason;
it never guesses. Nothing here consumes ingredients: a stack selected to read its name is taken
out of the tray again.
"""

from __future__ import annotations

from collections.abc import Collection, Iterator, Mapping
from dataclasses import dataclass, replace

from obsyc.agent.cooking.ingredients.l2.ingredient_list import Cell, IngredientListVision, TrayNotEmpty
from obsyc.agent.cooking.ingredients.l3.stack_reader import StackReader
from obsyc.agent.cooking.screen.l2.cooking_page import Page
from obsyc.agent.cooking.screen.l3.cooking_page import STALE_FAILURE, NotOpened, go_to
from obsyc.agent.cooking.vision.ingredient_grid import COLUMN_X
from obsyc.agent.layers.l2 import Observation
from obsyc.agent.layers.l2.closed_loop import DetectionFailed
from obsyc.agent.layers.l3.coverage import Coverage, Covered
from obsyc.agent.layers.l3.failure import MacroFailed
from obsyc.agent.task_control import TaskStopped

ALL_CATEGORY = "全部"
LIST_COLUMNS = len(COLUMN_X)
MAX_UNREAD = 4  # cards in a row without a known name: the card is not where it is expected


@dataclass(frozen=True)
class PageReading:
    """The stacks a page shows whole, each at its place in the whole list.

    ``slots[i]`` is (row, column) of ``cells[i]``: row 0 is the top of the list, columns 0 to 3.
    A stack seen on two pages has the same slot on both.
    """

    page: int
    cells: tuple[Cell, ...]
    slots: tuple[tuple[int, int], ...] = ()


class ListWalk:
    """Pages of the 全部 list from the top, each stack at its place in the list. Iterate it for them; afterwards ``of`` says
    whether they are the whole list.

    With ``names`` (background rank → the names a stack of it can have), a stack whose icon was not
    recognised is selected and named by its card, once.
    """

    def __init__(self, vision: IngredientListVision, names: Mapping[int, Collection[str]] | None = None):
        self._vision = vision
        self._names = names
        self._reader: StackReader | None = None
        self._cards: dict[tuple[int, int], str | None] = {}  # slot → what its card said
        self._unread = 0  # cards in a row without a known name

    def of[T](self, read: T) -> Covered[T]:
        """What was made of the pages, as all of the list or as a part of it."""
        return Coverage().of(read) if self._reader is None else self._reader.of(read)

    def __iter__(self) -> Iterator[PageReading]:
        try:
            self._reader = StackReader(self._vision.stack_list)
            for page, seen in enumerate(self._reader, 1):
                reading = self._reading(page, seen, self._reader)
                if reading.cells:
                    yield reading
        except DetectionFailed as error:
            raise MacroFailed(str(error)) from error

    def _reading(self, page: int, seen: Observation, reader: StackReader) -> PageReading:
        placed = {slot: cell for cell in self._read(seen) if (slot := reader.place(*cell.center)) is not None}
        for slot, cell in sorted(placed.items()):
            if cell.name is None and slot not in self._cards and self._names is not None:
                seen = self._read_card(seen, cell, slot, self._names.get(cell.rank, ()))
            if cell.name is None and (name := self._cards.get(slot)) is not None:
                placed[slot] = replace(cell, name=name)
        slots = tuple(sorted(placed))
        return PageReading(page, tuple(placed[slot] for slot in slots), slots)

    def _read(self, seen: Observation) -> tuple[Cell, ...]:
        if self._vision.task.stopped:
            raise TaskStopped("任务已停止")
        if self._vision.cooking_pages.page(seen) != Page.FREE:
            raise MacroFailed("扫描期间离开了自由烹饪。")
        reading = self._vision.cells(seen)
        if reading.selected:
            raise MacroFailed("托盘里有已选的食材，数量会少算。请先清空托盘再扫描。")
        return reading.cells

    def _read_card(self, observation: Observation, cell: Cell, slot: tuple[int, int],
                   names: Collection[str]) -> Observation:
        """Name a stack by its card. Gives the picture to go on from."""
        where = f"第 {slot[0] + 1} 行第 {slot[1] + 1} 格"
        self._cards[slot] = None
        try:
            name, text, observation = self._vision.read_card(observation, cell, names)
        except TrayNotEmpty:
            raise  # the counts and pages after it would be wrong, and the user has to empty the tray
        except DetectionFailed as error:
            self._vision.task.log(f"{where}：{error}后面认不出的格子不再点开。")
            self._names = None
            return self._vision.observe()
        self._cards[slot] = name
        self._unread = 0 if name is not None else self._unread + 1
        if name is not None:
            self._vision.task.log(f"{where}的图标没认出，点开读到「{name}」。")
        elif text:
            self._vision.task.log(f"{where}的图标没认出，点开读到「{text}」，不是这种品质里已知的食材。")
        else:
            self._vision.task.log(f"{where}的图标没认出，点开后也没读到名字。")
        if self._unread == MAX_UNREAD:
            self._vision.task.log(f"连续 {MAX_UNREAD} 格点开后没读到名字，后面认不出的格子不再点开。")
            self._names = None
        return observation


class IngredientListMacros:
    """L3 for the cooking screens. Holds only the L2 ``IngredientListVision``."""

    def __init__(self, vision: IngredientListVision):
        self._vision, self.task = vision, vision.task

    def expect_ingredients(self, candidates: Mapping[int, Collection[str]] | None) -> None:
        """Ingredient names a stack of each background rank can be, for a second look at unnamed icons."""
        self._vision.set_candidates(candidates)

    def read_count(self, image) -> int | None:
        """Second read of a stack OCR could not count, using digits this scan read cleanly."""
        return self._vision.read_count(image)

    # ── macros ──────────────────────────────────────────────────────────
    def enter_free_cooking(self) -> None:
        """Be in free cooking, whose list has everything."""
        seen = go_to(self._vision.cooking_pages, Page.FREE)
        if isinstance(seen, NotOpened):
            raise MacroFailed(STALE_FAILURE if seen is NotOpened.REFUSED
                              else "没有识别到烹饪界面。请先在灶台打开菜谱列表或自由烹饪，再开始扫描。")

    def open_all_category(self) -> None:
        try:
            self._vision.select_category(0, ALL_CATEGORY)
        except DetectionFailed as error:
            raise MacroFailed(str(error)) from error

    def inventory_pages(self, names: Mapping[int, Collection[str]] | None = None) -> ListWalk:
        """Read the 全部 list from its top, one page at a time down to the end. With
        ``names`` (background rank → names), stacks no picture named are named by their cards.

        Iterate the result for the pages; then its ``of`` says whether they cover the whole list."""
        return ListWalk(self._vision, names)

"""L3 for the way through the list of stacks that is open. The scan of the stock, a slot and the tray all go through it here:
each says what it does on a page, and nobody turns the list himself."""

from __future__ import annotations

from collections.abc import Callable, Iterator

from obsyc.agent.cooking.ingredients.l2.stack_list import StackList
from obsyc.agent.cooking.vision.ingredient_grid import ROW_PITCH, StackRow, grid_column
from obsyc.agent.layers.l2 import Observation
from obsyc.agent.layers.l3.coverage import ListReader


class StackReader(ListReader[StackRow]):
    """Every page of the list, from its top to its end:

        reader = StackReader(vision.stack_list)
        for seen in reader:
            ...  # read the picture, or click on it
        covered = reader.of(what_was_read)
    """

    def __init__(self, stacks: StackList, seen: Observation | None = None, *, from_top: bool = True,
                 past: Callable[[Observation], bool] = lambda seen: False):
        """``seen``: a new picture of the list standing still, None to wait for one. ``from_top`` is False to go on from there. ``past``:
        see ``Walk``."""
        seen = stacks.settle().latest if seen is None else seen
        super().__init__(stacks, stacks.to_top(seen) if from_top else seen, "食材列表", past=past)
        self._from_top = from_top

    def __iter__(self) -> Iterator[Observation]:
        for _ in self.pages(from_top=self._from_top):
            yield self.seen

    def place(self, x: float, y: float) -> tuple[int, int] | None:
        """Row and column of the list that the stack at a point of the panel stands in, on the page in view. A stack that two
        pages show has one place. None for one in a row that the edge of the list cuts, be it by a few pixels: it shows whole
        on the next page, or did on the one before."""
        row, column = self.rows.at(y), grid_column(x)
        whole = any(abs(shown.y - y) < ROW_PITCH / 2 and column in shown.stacks for shown in self.page)
        return (row, column) if whole and row is not None and column is not None else None

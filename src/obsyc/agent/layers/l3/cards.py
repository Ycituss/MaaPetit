"""When to stop selecting cells to read their names on their cards."""

from __future__ import annotations

MAX_UNREAD = 4  # different cards in a row without a known name


class UnreadCards:
    """The cards in a row that said no known name. So many of them mean that the card is not where it is expected, and
    that to go on would only select one cell after the other.

    Only different ones count. An item whose name is read wrong says the same on each of its stacks, and a fish has one
    for every star level."""

    def __init__(self) -> None:
        self._said: set[object] = set()

    def enough(self, name: str | None, said: str, cell: object) -> bool:
        """Whether to stop after the card of ``cell`` gave ``name``, None for no known one. ``said`` is what was read on
        it; nothing at all counts for every cell."""
        if name is not None:
            self._said.clear()
        else:
            self._said.add(said or cell)
        return len(self._said) == MAX_UNREAD

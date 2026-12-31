"""The names of the cells of one backpack tab, from all there is to tell them.

- ``item_matching``: the icons, and for 家具 and 服装 the place in the list, too.
- ``seen_cells``: cells of other goods whose cards were read before. Where these say something else than
  the icons do, the card has to decide.
- ``item_names``: the card of a cell, for what the pictures leave open.

服装 can hold two versions of an outfit, the player's own and the one for neighbors
(``backpack_grid.for_neighbor``). The list has the latter after all others of the same quality, so they
are named on their own: among the rest they would stand out of their place.

Icons, the pictures the album scan kept and those of opened cells are all used when they are there; none
of them is needed. A cell gets a name only when that is certain.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

from obsyc.agent.img_types import Frame
from obsyc.agent.shared.backpack_grid import for_neighbor
from obsyc.agent.shared.item_lists import ListedItems
from obsyc.agent.shared.item_matching import ItemMatcher, Look
from obsyc.agent.shared.item_names import name_on_card, unlisted_name
from obsyc.agent.shared.item_pictures import cell_disc, cell_picture
from obsyc.agent.shared.kept_pictures import ItemPicture
from obsyc.agent.shared.seen_cells import SeenCells

Place = tuple[int, int]  # row and column in the list


class BackpackNames:
    """Names the cells of one tab, which can hold ``items``.

    ``album``: the pictures the album scan kept, by the name read there. ``opened``: those of cells
    whose cards were read in earlier scans, with their names. ``stacks``: as for ``ItemMatcher``.
    ``versions``: the tab can hold the version for neighbors of an item, too."""

    def __init__(self, items: ListedItems, album: Mapping[str, ItemPicture],
                 opened: Sequence[tuple[str, ItemPicture]], *, stacks: bool, versions: bool = False):
        self._items = items
        self._versions = versions
        # What may be known by its look: not an item that shares it with others, nor one the lists do not
        # have, of which nobody knows whether it does.
        self._by_look = frozenset(items.names) - items.shared
        if items.ordered:
            self._matcher, before = ItemMatcher(items, album, opened, stacks=stacks), []
        else:  # a picture taken in the game is not compared with the icons, but has to look the same
            self._matcher = ItemMatcher(items, {}, stacks=stacks)
            before = [(name, picture) for name, picture in opened if name in self._by_look]
        self._before = SeenCells(before)
        self._now = SeenCells()

    def name(self, cells: Mapping[Place, Frame], check: Callable[[], None]) -> tuple[dict[Place, str], dict[Place, str]]:
        """The names of the cells that are certain, and for the others the best guess with its score
        and margin. ``cells`` is the whole list, from its top. ``check`` is called between the cells."""
        looks: dict[bool, dict[Place, Look]] = {False: {}, True: {}}  # those for neighbors apart
        for place, cell in cells.items():
            check()
            looks[self._versions and for_neighbor(cell)][place] = self._matcher.look(cell)
        matches = {place: match for some in looks.values()
                   for place, match in zip(some, self._matcher.name(list(some.values())))}
        names: dict[Place, str] = {}
        guesses: dict[Place, str] = {}
        for place, cell in cells.items():
            check()
            match = matches[place]
            said = {name for name in (match.name if match and match.sure else None, self._before.name(cell)) if name}
            if len(said) == 1:
                names[place] = said.pop()
            else:
                guesses[place] = f"{match.name} {match.score:.2f} {match.margin:.2f}" if match else "-"
        return names, guesses

    def opened_now(self, cell: Frame) -> str | None:
        """The name of a cell that looks like one opened in this scan: goods fill several cells."""
        return self._now.name(cell)

    def on_card(self, cell: Frame, texts: Sequence[str]) -> str | None:
        """The item the ``texts`` on the card of ``cell`` name."""
        return name_on_card(self._items, cell_disc(cell)[0], texts)

    def unlisted(self, cards: Sequence[Sequence[str]]) -> str | None:
        """A name that is in no list here, when all of the ``cards`` read from a cell say the same."""
        return unlisted_name(self._items, cards)

    def learn(self, name: str, cell: Frame) -> ItemPicture | None:
        """``cell`` was opened and is ``name``. Returns the picture to know it by next time; None for an
        item that shares its look with another one or may do so, and so has to be opened every time."""
        if name not in self._by_look:
            return None
        if not self._items.ordered:
            self._now.add(name, cell)
        return cell_picture(cell)


__all__ = ["BackpackNames", "Place"]

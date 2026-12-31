"""Every list that is turned page by page, on a game that draws it: a file here for each.

``LIST`` is the class that turns it, and ``draw(view, long=...)`` puts it on a drawn game in a window of that size, with
entries that all differ, many of them or so few that they fit on the page. ``test_layers_paged_lists.py`` finds the files and
asks all of them the same questions. ``PROOF`` says for each function that finds an end of the list what the picture shows
there. A wrong one makes a part of the list pass for all of it, so write down what a reviewer can check.
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from obsyc.agent.layers.l2.paging import PagedList

DRAWN_LISTS = [f"{__name__}.{path.stem}" for path in Path(__file__).parent.glob("*.py") if path.stem != "__init__"]


@dataclass
class Drawn:
    """A list on its drawn game: how far down it is, and how to put it somewhere."""

    paged: PagedList[Any]
    at: Callable[[], float]
    stand: Callable[[float], None]
    end: float
    rows: int

    def page(self) -> Any:
        return self.paged.page(self.paged.settle().latest)

    def places(self) -> Iterable[float]:
        """From the top to the end, with rows at other heights each time."""
        return (self.end * step / 9 for step in range(10))

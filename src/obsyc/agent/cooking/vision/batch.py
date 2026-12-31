"""How many portions the cooking screen says it makes at once."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

MAX_BATCH = 5  # the game cooks no more at once

BarState = Literal["read", "unread", "none"]


@dataclass(frozen=True)
class Batch:
    """The batch controls next to 开始烹饪 on one picture.

    ``read``: the count bubble above the bar's knob reads ``count`` (1 to ``MAX_BATCH``).
    ``unread``: a control is there (the count bubble, an active ``+`` or 可烹饪N份) but no count
    reads, or the picture cannot tell (a modal, 开始烹饪 not active).
    ``none``: 开始烹饪 is active with no modal over it, and there is no count bubble, no ``+`` and
    no 可烹饪N份: the dish has no batch control, and a cook makes 1 that cannot be changed
    (``count`` is 1). This is one picture's evidence; the layer above confirms it on the next."""

    state: BarState
    count: int | None = None

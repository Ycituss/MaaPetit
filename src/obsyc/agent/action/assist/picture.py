"""One picture of the game, and what more than one kind of help wants to know of it: worked out once, when first asked."""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING

from obsyc.agent.tongs_vision import extract_yellow_catch_candidates

if TYPE_CHECKING:
    from obsyc.agent.action.assist.hands import Hands
    from obsyc.agent.img_types import Frame


@dataclass
class Picture:
    hands: Hands
    frame: Frame
    asked_at: float  # monotonic, before it was taken
    at: float        # perf_counter, after it was taken: the clock of the game's audio
    front: bool      # whether the game was in front when the turn began
    tool_used: bool = field(default=False, init=False)  # tongs or net went off on it already

    @property
    def usable(self) -> bool:
        """What is sent now reaches the game in front."""
        return self.hands.window.foreground() and not self.hands.stopped

    @property
    def reachable(self) -> bool:
        """The same for those who can act behind other windows as well."""
        window = self.hands.window
        return (window.foreground() or not window.capture_requires_foreground and window.capturable()) and not self.hands.stopped

    @cached_property
    def tab_visible(self) -> bool | None:
        """The `Tab` badge of the tool: the player stands in the world with nothing open. None when nobody can tell."""
        return self.hands.tab_hud_visible(self.frame)

    @cached_property
    def yellow(self) -> list[tuple[int, int, int, int]]:
        """Where something yellow is that can be a prompt to use the tongs or the net."""
        return extract_yellow_catch_candidates(self.frame)

"""The task that is running, as every part of it sees it: whether the player has stopped it, its time, what it says to
them, and whose game it is in.

That is the same to every layer, so it is handed up as it is: L1 has it, L2 and L3 pass it on as ``task``
(``vision.task``, ``macros.task``). Everything else a layer wants to know of the game or do in it, it asks of the next one
below.
"""

from __future__ import annotations

from typing import Any, Protocol


class Task(Protocol):
    @property
    def stopped(self) -> bool:
        """The player has stopped it. Whatever acts after that raises ``TaskStopped``."""
        ...

    def wait(self, seconds: float) -> None:
        """In place of ``time.sleep``, which a stop does not end."""
        ...

    def now(self) -> float: ...

    def log(self, text: str) -> None:
        """A line for the player."""
        ...

    def overlay(self) -> Any:
        """The progress beside the game's window, as long as it is open: ``with task.overlay() as show: show(text)``."""
        ...

    def account_key(self) -> str | None:
        """Whose game it is, by the UID in its corner now. None when that does not read, as on a page that covers it."""
        ...

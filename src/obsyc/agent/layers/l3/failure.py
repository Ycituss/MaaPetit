"""How a macro ends short of its goal."""

from __future__ import annotations


class MacroFailed(RuntimeError):
    """A macro stopped short. The message says why, for the task log."""

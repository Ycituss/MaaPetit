"""The words that the player typed into a field of the settings."""
from __future__ import annotations

from collections.abc import Callable, Iterable
import re

_APART = re.compile(r"[,，、;；\s]+")


def typed_words(typed: str | Iterable[str] | None, clean: Callable[[str], str]) -> tuple[str, ...]:
    """Each once, however they were set apart. ``clean`` makes them comparable with what OCR reads."""
    if typed is None:
        return ()
    words = _APART.split(typed) if isinstance(typed, str) else typed
    return tuple(dict.fromkeys(word for word in (clean(word) for word in words if isinstance(word, str)) if word))

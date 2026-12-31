"""What an account has marked as collected in its handbooks: creatures, crops, flowers, furniture and outfits.

The host keeps it (``obsyc-account/src/marks.rs`` says what a mark is and who makes one), in a file for each account. The clients edit it, and a
scan of the backpack marks what it saw; the agent only reads it. A handbook goes by a short name of its own, a thing by its number in the
game, a flower by a short name of ours (``load_flower_ids``).

This is a side service: it never touches the game, and any feature can use it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
import json
from pathlib import Path
from types import MappingProxyType

from obsyc.agent.file_io import RecordError
from obsyc.agent.shared.account_files import read_account_file
from obsyc.paths import app_root

SCHEMA_VERSION = 1
MISSING = object()


@dataclass(frozen=True)
class Marks:
    """``things``: what is marked in each handbook. ``whole``: whether a thing without a mark is not collected, by the handbook, or by one kind of the
    things in it (``creature/fish``), which counts before the handbook. Of any other nobody knows that: it may only not have been marked yet."""

    things: Mapping[str, frozenset[str]]
    whole: Mapping[str, bool]

    def all_of(self, handbook: str, *kinds: str) -> frozenset[str] | None:
        """All that is collected of a handbook; None when nobody can say that it is all. ``kinds``: when only these of its things matter, each of
        which the game shows on a page of its own."""
        itself = self.whole.get(handbook, False)
        lists = [f"{handbook}/{kind}" for kind in kinds] or [handbook, *(name for name in self.whole if name.startswith(f"{handbook}/"))]
        return self.things.get(handbook, frozenset()) if all(self.whole.get(name, itself) for name in lists) else None


def read_marks(key: str, root: Path | None = None) -> Marks | None:
    """The marks of one account; None when it has none yet. A file that does not read says of nothing that it is not collected, and neither does
    one that does not read in part: what is not found in it would be taken for that. A mark of a later version is one all the same."""
    try:
        stored = read_account_file("marks", key, root, MISSING)
    except RecordError:
        return Marks({}, {})
    if stored is MISSING:
        return None
    if isinstance(stored, dict) and stored.get("schema_version") == SCHEMA_VERSION:
        marks, whole = stored.get("marks"), stored.get("whole")
        if isinstance(marks, dict) and isinstance(whole, dict) and all(isinstance(things, dict) for things in marks.values()):
            return Marks({handbook: frozenset(things) for handbook, things in marks.items()}, {name: known is True for name, known in whole.items()})
    return Marks({}, {})


@cache
def load_flower_ids() -> Mapping[str, int]:
    """The number in the game of every flower, by the short name that the marks have for it, also by one from before we changed it."""
    return MappingProxyType(json.loads((app_root() / "resource" / "data" / "flower_ids.json").read_text(encoding="utf-8-sig")))

"""The file with one account's backpack, which every scan that counts items fills and the client shows.

Its layout mirrors ``obsyc-account/src/backpack.rs``: a file per account (``account_files``) in the folder ``backpack``
holds one section per kind of item. An item belongs to one section only, whichever scan saw it, so it has one count.
Writers hold the cooking record's lock (``cooking.record``). Only cooking reads and writes here, and only the ingredients,
because it takes off as it goes. What the other sections say the host knows: a task that goes by how many there are of
something is told when it starts. This is a side service: it never touches the game.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from obsyc.agent.file_io import RecordError
from obsyc.agent.shared.account_files import LockedFiles, account_file, read_account_file

SCHEMA_VERSION = 1
# Cooking ingredients, with a count per star level (``inventory``). Written through ``cooking.record``.
INGREDIENTS = "ingredients"


def backpack_path(key: str, root: Path | None = None) -> Path:
    return account_file("backpack", key, root)


def read_file(key: str, root: Path | None = None) -> dict[str, Any]:
    """The account's backpack as it is stored. A section that is missing was never recorded."""
    value = read_account_file("backpack", key, root, {"schema_version": SCHEMA_VERSION, "sections": {}, "updated_at": None})
    if (not isinstance(value, dict) or value.get("schema_version") != SCHEMA_VERSION
            or not isinstance(value.get("sections"), dict)):
        raise RecordError("背包记录格式无效。")
    return value


def write_section(files: LockedFiles, key: str, name: str, section: object, stamp: str) -> None:
    """Replace one section and keep the others as they are. ``files`` are those behind the lock of the cooking record."""
    backpack = read_file(key, files.root)
    backpack["sections"][name] = section
    backpack["updated_at"] = stamp
    files.save("backpack", key, backpack)

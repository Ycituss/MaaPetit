"""In which file the record of an account is. The host has the same files (``obsyc-account/src/account_files.rs``).

A kind of record has a folder of its own in ``config``, and in there a file per account, ``CN/<UID>.json``. In
``default.json`` is what was recorded before any account was known. Which account it is that counts, is for
``current_account`` to say. This is a side service: it never touches the game, and any feature can use it.
"""

from __future__ import annotations

from collections.abc import Generator, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from obsyc.agent.client_events import emit_records_written
from obsyc.agent.file_io import locked_store, read_stored, save_stored
from obsyc.agent.runtime_paths import data_directory
from obsyc.paths import app_root

REGION = "CN"  # of the game: the only one there are records of so far


def _root(root: Path | None) -> Path:
    return Path(root) if root is not None else data_directory(app_root())


def now() -> str:
    """The time as the records write it, the host's too."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def config_dir(root: Path | None = None) -> Path:
    """Where the program keeps what it knows, below ``root`` or in its own data folder."""
    return _root(root) / "config"


def account_file(kind: str, key: str, root: Path | None = None) -> Path:
    """The file of one account in the folder ``kind``. ``key``: ``CN:<UID>``; any other means the record that was made
    without an account."""
    uid = key.removeprefix(f"{REGION}:")
    return config_dir(root) / kind / ("default.json" if uid == key else f"{REGION}/{uid}.json")


# The kinds of record that the agent writes, each with the folder whose ``store.lock`` guards it: its own, or that of the
# records it is changed together with. The host has the same (``AccountFiles.lock``).
Kind = Literal["cuisine", "backpack"]
_GUARDED_BY: dict[Kind, str] = {"cuisine": "cuisine", "backpack": "cuisine"}
# What the player calls the records that are read or written here, as in the host (``AccountFiles.label``).
_LABELS = {"cuisine": "料理记录", "backpack": "背包记录", "marks": "收集标记"}


def read_account_file(kind: Literal["cuisine", "backpack", "marks"], key: str, root: Path | None, default: Any) -> Any:
    """What stands in the file of one account; ``default`` without one. What goes wrong with it is a ``RecordError``, as with ``LockedFiles``."""
    return read_stored(account_file(kind, key, root), _LABELS[kind], default)


@dataclass(frozen=True)
class _Lock:
    """Only ``locked_files`` has one."""

    folder: str


class LockedFiles:
    """The records behind one lock, as long as nobody else writes them: no other task, not the client. ``locked_files`` hands it
    out, and whatever writes a record asks for it, so that a change that forgot the lock does not pass the type check. The host
    has the same (``LockedFiles`` in ``account_files.rs``)."""

    def __init__(self, root: Path | None, lock: _Lock):
        self.root = root
        self._lock: _Lock | None = lock
        self._written = False

    def save(self, kind: Kind, key: str, value: Mapping[str, Any]) -> None:
        """Replace the file of one account in the folder ``kind``."""
        if self._lock is None:
            raise RuntimeError("the lock is gone: somebody else may have written these records by now")
        if self._lock.folder != _GUARDED_BY[kind]:
            raise RuntimeError(f"config/{self._lock.folder}/store.lock says nothing of who else writes {kind}")
        save_stored(account_file(kind, key, self.root), _LABELS[kind], value)
        self._written = True

    def let_go(self) -> None:
        """The lock is free again: when something was written, the open pages show it at once."""
        self._lock = None
        if self._written:
            emit_records_written()


@contextmanager
def locked_files(folder: Kind, root: Path | None = None) -> Generator[LockedFiles, None, None]:
    """Hold ``config/<folder>/store.lock`` the way the host does, for one read and write.

    On Windows its File::lock holds a mandatory exclusive lock on the whole file, so nothing may touch its bytes before the
    lock is ours: this locks byte 0 at once, Windows locks past the end of a file, and never writes to it. LK_LOCK retries for
    about 10 seconds; if somebody holds the file longer, nothing is written."""
    files = LockedFiles(root, _Lock(folder))
    try:
        with locked_store(config_dir(root) / folder / "store.lock", _LABELS[folder], marker=False):
            yield files
    finally:
        files.let_go()


def is_recorded(kind: str, key: str, root: Path | None = None) -> bool:
    """Whether there is a file of this account in the folder ``kind``. Where nobody may look there is none that could be opened."""
    try:
        return account_file(kind, key, root).is_file()
    except OSError:
        return False


def recorded_uids(kind: str, root: Path | None = None) -> Iterator[str]:
    """The accounts there is a file of in the folder ``kind``: their names, UIDs or not."""
    return (path.stem for path in config_dir(root).glob(f"{kind}/{REGION}/*.json"))

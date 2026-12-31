"""Shared atomic JSON snapshots and cross-process file locks; task owners decide how failures surface.

What is kept of an account is read, saved and locked with ``read_stored``, ``save_stored`` and ``locked_store``. The error of a file system
says where the file is, and that is the name of the computer's user and often the UID; what a task says of an error gets into logs that
players pass on. So from these three comes a ``RecordError`` instead.
"""
from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
import copy
import errno
import json
import logging
import os
from pathlib import Path
import tempfile
import time
from typing import Any

# Resolved once so tests can simulate Windows without patching os.name globally.
_WINDOWS = os.name == "nt"
_LOG = logging.getLogger(__name__)


def read_json(path, default=None):
    """Read a UTF-8 JSON file, returning a fresh copy of default when absent or unreadable."""
    target = Path(path)
    try:
        if not target.is_file():
            return copy.deepcopy(default)
        return json.loads(target.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return copy.deepcopy(default)


def write_json(path, data):
    """Publish a complete UTF-8 snapshot, leaving the old file intact on failure."""
    path = Path(path)
    content = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, filename = tempfile.mkstemp(prefix=path.name+".", suffix=".tmp", dir=path.parent)
    temporary = Path(filename)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        # Windows readers/scanners may briefly deny deletion of either file.
        # Retry only the atomic publish, keeping the fsynced snapshot and old
        # destination intact. Persistent access failures still reach callers
        # after at most 0.75 seconds of backoff; successful writes never wait.
        for attempt in range(5):
            try:
                temporary.replace(path)
                break
            except PermissionError as error:
                if (not _WINDOWS or getattr(error, "winerror", None) not in {5, 32, 33}
                        or attempt == 4):
                    raise
                time.sleep(.05 * (2 ** attempt))
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def process_file_lock(
    path: Path | str,
    *,
    marker: bool = True,
) -> Generator[None, None, None]:
    """Hold an exclusive cross-process lock at path, creating its parent directory.

    marker=True writes the historical one-byte marker used by account_state and
    stats_ledger; marker=False leaves the file empty for peers such as the Rust
    cuisine store. Windows can lock byte 0 beyond the end of either file.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        if marker:
            handle.seek(0, 2)
            if handle.tell() == 0:
                handle.write(b"0")
                handle.flush()
        handle.seek(0)
        if _WINDOWS:
            import msvcrt

            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            handle.seek(0)
            if _WINDOWS:
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


class RecordError(RuntimeError):
    """What is kept of an account could not be read or changed. It says which kind of record that is and what is wrong, and neither whose it
    is nor where: a player reads it, and it stands in logs."""


def _what_is_wrong(error: OSError) -> str:
    """In words of ours: its own have the path in them."""
    code = getattr(error, "winerror", None)
    if error.errno == errno.EDEADLK:  # what Windows says when it has waited for a lock long enough
        return "被别的程序占用，等了约 10 秒仍未释放"
    if code in (32, 33):
        return "被别的程序占用"
    if error.errno == errno.ENOSPC or code in (39, 112):
        return "磁盘空间不足"
    return "访问被拒绝" if isinstance(error, PermissionError) else f"系统错误 {code or error.errno}"


@contextmanager
def _in_our_words(attempt: str) -> Generator[None, None, None]:
    """``from None``: a failure is kept with the whole chain of its errors (``registration``)."""
    try:
        yield
    except OSError as error:
        raise RecordError(f"{attempt}：{_what_is_wrong(error)}。") from None


def read_stored(path: Path, label: str, default: Any) -> Any:
    """What stands in the file; ``default`` without one. ``label``: what the player calls it."""
    with _in_our_words(f"无法读取{label}"):
        try:
            return json.loads(path.read_text(encoding="utf-8-sig"))
        except FileNotFoundError:
            return default
        except ValueError:
            raise RecordError(f"无法读取{label}：JSON 格式无效。") from None


def save_stored(path: Path, label: str, value: object) -> None:
    """Replace the file. When that cannot be done it stays as it was."""
    with _in_our_words(f"无法保存{label}"):
        write_json(path, value)


@contextmanager
def locked_store(path: Path, label: str, *, marker: bool = True) -> Generator[None, None, None]:
    """Hold a lock file. Whoever has it works with the files behind it: when the file system refuses him anything until he is done, ``label``
    could not be saved. Afterwards it is saved, also when the lock does not open as it should: he would do it once more."""
    done = False
    try:
        with process_file_lock(path, marker=marker):
            yield
            done = True
    except OSError as error:
        if not done:
            raise RecordError(f"无法保存{label}：{_what_is_wrong(error)}。") from None
        _LOG.warning("%s已经保存，放开它的锁时出错：%s", label, _what_is_wrong(error))

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from obsyc.agent.file_io import locked_store, read_json, save_stored
from obsyc.agent.runtime_paths import data_directory
from obsyc.paths import app_root

ROOT = app_root()
STATE_PATH = data_directory(ROOT) / "config" / "account_state.json"
LABEL = "账号状态"


def account_state_path(root: Path | None = None) -> Path:
    if root is None:
        return STATE_PATH
    return Path(root) / "config" / "account_state.json"


@contextmanager
def account_state_lock(root: Path | None = None, *, label: str = LABEL) -> Generator[None, None, None]:
    """Cross-process lock guarding read-modify-write updates to account_state.json. ``label``: what is changed behind it, when that is something else."""
    with locked_store(account_state_path(root).with_suffix(".lock"), label):
        yield


def load_account_state(root: Path | None = None) -> dict[str, Any]:
    path = account_state_path(root)
    data = read_json(path, default={"current_uid": None, "accounts": {}})
    return dict(data) if isinstance(data, dict) else {"current_uid": None, "accounts": {}}


def save_account_state(state: dict[str, Any], root: Path | None = None) -> None:
    save_stored(account_state_path(root), LABEL, state)

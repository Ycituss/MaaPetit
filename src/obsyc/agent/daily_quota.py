"""Shared typed daily + app-version quota state machine backed by atomic JSON.

Daily caps are process-local best-effort guarded by an in-process threading.Lock
(no cross-process file lock); atomic `file_io.write_json` prevents partial writes.
"""
from __future__ import annotations

from dataclasses import dataclass
import datetime
import json
import os
from pathlib import Path
import secrets
import threading
from typing import Literal

from obsyc.agent.file_io import write_json

__all__ = ["DailyQuotaStore", "current_app_version"]

_CLIENT_ID_LEN = 12
_HEX_CHARS = frozenset("0123456789abcdef")
OnceFlagKey = Literal["env_sent"]
_VALID_ONCE_FLAGS = frozenset({"env_sent"})


def normalize_app_version(version: str, *, max_len: int = 32) -> str:
    if max_len <= 0:
        raise ValueError(f"max_len must be positive, got {max_len!r}")
    return version.strip()[:max_len]


def current_app_version(*, max_len: int = 32) -> str:
    return normalize_app_version(os.environ.get("PI_OBSYC_APP_VERSION", ""), max_len=max_len)


def _valid_client_id(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    cid = value.strip()
    if len(cid) == _CLIENT_ID_LEN and all(ch in _HEX_CHARS for ch in cid):
        return cid
    return None


def read_valid_client_id(path: Path) -> str | None:
    """Read a valid 12-hex client_id from an existing quota JSON file without side effects."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    if not isinstance(raw, dict):
        return None
    return _valid_client_id(raw.get("client_id"))


@dataclass(frozen=True, slots=True)
class QuotaState:
    date: str
    version: str
    count: int
    client_id: str
    once_marked: bool = False

    def to_json_dict(self, *, once_flag_key: OnceFlagKey | None = None) -> dict[str, str | int | bool]:
        payload: dict[str, str | int | bool] = {
            "date": self.date,
            "version": self.version,
            "count": self.count,
            "client_id": self.client_id,
        }
        if once_flag_key is not None:
            payload[once_flag_key] = self.once_marked
        return payload


class DailyQuotaStore:
    """In-process thread-safe daily quota store with version-bump reset and atomic JSON writes."""

    def __init__(
        self,
        *,
        max_version_len: int = 32,
        once_flag_key: OnceFlagKey | None = None,
    ) -> None:
        if max_version_len <= 0:
            raise ValueError(f"max_version_len must be positive, got {max_version_len!r}")
        if once_flag_key is not None and once_flag_key not in _VALID_ONCE_FLAGS:
            raise ValueError(f"Invalid once_flag_key: {once_flag_key!r}")
        self._max_version_len = max_version_len
        self._once_flag_key = once_flag_key
        self._lock = threading.Lock()

    def _load(
        self,
        path: Path,
        *,
        version: str,
        today: str | None = None,
        fallback_client_id_path: Path | None = None,
    ) -> QuotaState:
        cur_day = datetime.date.today().isoformat() if today is None else today
        cur_ver = normalize_app_version(version, max_len=self._max_version_len)

        try:
            raw = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            raw = None

        if isinstance(raw, dict):
            raw_cid = raw.get("client_id")
            if not raw_cid:
                cid = (
                    read_valid_client_id(fallback_client_id_path)
                    if fallback_client_id_path is not None
                    else None
                )
            else:
                cid = _valid_client_id(raw_cid)
            if cid is None:
                cid = secrets.token_hex(6)

            raw_ver = raw.get("version")
            stored_ver = (
                normalize_app_version(raw_ver, max_len=self._max_version_len)
                if isinstance(raw_ver, str)
                else ""
            )
            same_day = raw.get("date") == cur_day
            same_version = (not cur_ver) or (stored_ver == cur_ver)

            if same_day and same_version:
                raw_count = raw.get("count", 0)
                count = (
                    raw_count
                    if isinstance(raw_count, int) and not isinstance(raw_count, bool) and raw_count >= 0
                    else 0
                )
                once_marked = (
                    self._once_flag_key is not None and raw.get(self._once_flag_key) is True
                )
            else:
                count = 0
                once_marked = False

            return QuotaState(
                date=cur_day,
                version=cur_ver or stored_ver,
                count=count,
                client_id=cid,
                once_marked=once_marked,
            )

        cid = read_valid_client_id(fallback_client_id_path) if fallback_client_id_path is not None else None
        return QuotaState(
            date=cur_day,
            version=cur_ver,
            count=0,
            client_id=cid or secrets.token_hex(6),
            once_marked=False,
        )

    def reserve(
        self,
        path: Path,
        *,
        version: str,
        limit: int,
        mark_once: bool = False,
        today: str | None = None,
        fallback_client_id_path: Path | None = None,
    ) -> str | None:
        if mark_once and self._once_flag_key is None:
            raise ValueError("mark_once=True requires once_flag_key on DailyQuotaStore")
        if limit <= 0:
            return None
        with self._lock:
            state = self._load(
                path,
                version=version,
                today=today,
                fallback_client_id_path=fallback_client_id_path,
            )
            if mark_once and state.once_marked:
                return None
            if state.count >= limit:
                return None
            updated = QuotaState(
                date=state.date,
                version=state.version,
                count=state.count + 1,
                client_id=state.client_id,
                once_marked=state.once_marked or mark_once,
            )
            try:
                write_json(path, updated.to_json_dict(once_flag_key=self._once_flag_key))
            except (OSError, ValueError):
                return None
            return updated.client_id

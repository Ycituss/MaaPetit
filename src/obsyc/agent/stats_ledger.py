"""Shared file layout, migration identity and interprocess locking for statistics."""
from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
import json
from pathlib import Path
from typing import Any, Literal

from obsyc.agent.file_io import locked_store
from obsyc.agent.stats_accounts import normalize_account_key


def ledger_path(base: Path, account_key: str) -> Path:
    normalized = normalize_account_key(account_key)
    if normalized.startswith("CN:"):
        return base / "CN" / f"{normalized[3:]}.json"
    return base / "default.json"


def read_ledger_for_update(
    path: Path, scope: Literal["fishing_stats", "harvest_stats"], version: int,
) -> dict[str, Any] | None:
    """Only a missing file can start a new ledger. Let read errors reach the retry path."""
    try:
        doc = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return None

    # Match the desktop's Ledger::supports. Legacy files can omit the owner and scope.
    owner = "default" if path.name == "default.json" else f"CN:{path.stem}"
    body = "days" if scope == "fishing_stats" else "kinds"
    if (
        not isinstance(doc, dict)
        or type(doc.get("schema_version")) is not int
        or doc["schema_version"] != version
        or doc.get("scope") not in (None, scope)
        or doc.get("account_key") not in (None, owner)
        or not isinstance(doc.get(body), dict)
    ):
        raise ValueError("Incompatible statistics ledger")
    # Rebuilding a summary or merging a day would silently drop malformed sessions.
    ledgers = (doc,) if scope == "fishing_stats" else doc["kinds"].values()
    for ledger in ledgers:
        if not isinstance(ledger, dict) or not isinstance(ledger.get("days"), dict):
            raise ValueError("Invalid statistics days")
        for day in ledger["days"].values():
            sessions = day.get("sessions") if isinstance(day, dict) else None
            if not isinstance(sessions, list) or not all(isinstance(entry, dict) for entry in sessions):
                raise ValueError("Invalid statistics sessions")
    return doc


def has_legacy_default_marker(doc: object) -> bool:
    if not isinstance(doc, dict):
        return False
    sources = doc.get("legacy_sources")
    return isinstance(sources, list) and "default" in sources


# By the folder of each, as the host calls them (``Ledger::name``)
_LABELS = {"fishing_stats": "钓鱼统计账本", "harvest_stats": "收获统计账本"}


@contextmanager
def ledger_lock(directory: Path) -> Generator[None, None, None]:
    """Ledgers are read and written behind this alone, so what goes wrong with the file of one leaves here as a ``RecordError``."""
    with locked_store(directory / "store.lock", _LABELS[directory.name]):
        yield

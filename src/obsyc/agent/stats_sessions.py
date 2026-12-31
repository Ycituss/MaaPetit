"""Shared lifetime and revision rules for game-day fishing and harvest sessions."""
from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
import json
import os
from typing import Any
from uuid import uuid4

from obsyc.agent.client_events import CatchTiming, confirmed, emit_harvest_session_committed


class SessionProgress:
    """A live session and its most recent successful write, across flush retries."""

    def __init__(self, kind: str) -> None:
        self._start_session(kind)

    def _start_session(self, kind: str) -> None:
        self.session_id = f"{kind}-{uuid4().hex[:10]}"
        self.catches = 0
        self.committed: dict[str, Any] | None = None
        self._last_flush_mono = 0.0
        self._pending_timing: CatchTiming | None = None
        self._finished = False

    @property
    def has_progress(self) -> bool:
        return self.catches > 0 or self.committed is not None

    def needs_close_retry(self) -> bool:
        return not self._finished and self.has_progress

    def accepts_upgrade(self, session_id: str | None) -> bool:
        """Only a live original session can absorb a delayed catch dialogue."""
        if self.committed is not None and self.committed["status"] != "running":
            return False
        return not self._finished and (session_id is None or self.session_id == session_id)

    def _note_catch(self, timing: CatchTiming | None) -> None:
        """Retain the earliest pending catch across throttling and failed writes."""
        if self._pending_timing is None:
            self._pending_timing = timing or confirmed()

    def _record_commit(
        self, entry: dict[str, Any], now: float, *, account_key: str, day_key: str,
    ) -> None:
        """Advance the durable revision and notify the host only after a successful write."""
        previous = self.committed
        self.committed = entry
        self._last_flush_mono = now
        timing, self._pending_timing = self._pending_timing, None
        emit_harvest_session_committed(
            entry, previous=previous, account_key=account_key, day_key=day_key, timing=timing,
        )


def run_plan_id() -> str | None:
    """The host starts a fresh Agent for the task group and supplies its run ID."""
    try:
        plan = json.loads(os.environ.get("PI_OBSYC_RUN_PLAN", "null"))
    except ValueError:
        return None
    if not isinstance(plan, dict) or plan.get("schema_version") != 1:
        return None
    run_id = plan.get("id")
    return run_id if isinstance(run_id, str) and run_id else None


def parse_iso_epoch(value: object) -> float | None:
    """Parse an ISO-8601 timestamp into POSIX seconds for timezone-safe ordering."""
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.astimezone()
    return dt.timestamp()


def timestamp_sort_key(value: object) -> tuple[int, float, str]:
    text = value.strip() if isinstance(value, str) else ""
    if not text:
        return (1, float("inf"), "")
    epoch = parse_iso_epoch(text)
    if epoch is not None:
        return (0, epoch, text)
    return (0, float("inf"), text)


def session_freshness_key(entry: dict[str, object]) -> tuple[float, str]:
    for field in ("updated_at", "ended_at", "started_at"):
        val = entry.get(field)
        if isinstance(val, str) and val.strip():
            epoch = parse_iso_epoch(val)
            return (epoch if epoch is not None else float("-inf"), val.strip())
    return (float("-inf"), "")


def _session_order_key(
    day_key: str,
    idx: int,
    entry: Mapping[Any, Any],
) -> tuple[int, float, str, int]:
    """Chronological ordering key for selecting the newest session across all days."""
    for field in ("started_at", "updated_at", "ended_at"):
        val = entry.get(field)
        if isinstance(val, str) and val.strip():
            epoch = parse_iso_epoch(val)
            if epoch is not None:
                return (1, epoch, day_key, idx)
    return (0, 0.0, day_key, idx)


def next_revision(entry: Mapping[str, Any]) -> int:
    previous = entry.get("revision")
    return previous + 1 if type(previous) is int and previous > 0 else 1


def _mark_session_interrupted(entry: dict[Any, Any]) -> None:
    entry["revision"] = next_revision(entry)
    entry["status"] = "interrupted"
    ended_at = entry.get("ended_at")
    if not isinstance(ended_at, str) or not ended_at.strip():
        for field in ("updated_at", "started_at"):
            val = entry.get(field)
            if isinstance(val, str) and val.strip():
                entry["ended_at"] = val.strip()
                break


def reconcile_running_sessions(
    days: dict[str, dict[str, Any]],
    *,
    active_session_key: tuple[str, str] | None = None,
    interrupted_reason: str = "",
) -> set[str]:
    """Reconcile sessions within each host run, or the legacy unowned group.

    A shared account ledger can contain live sessions from multiple instances.
    Owned sessions stay isolated. A newer session can supersede an
    unowned session, whose liveness cannot be verified.
    """
    candidates: dict[str | None, list[tuple[str, int, dict[Any, Any]]]] = {}
    for day_key, day_doc in days.items():
        if not isinstance(day_doc, dict) or not isinstance(day_doc.get("sessions"), list):
            continue
        for idx, entry in enumerate(day_doc["sessions"]):
            if not isinstance(entry, dict):
                continue
            meta = entry.get("meta")
            run_id = meta.get("obsyc_run_id") if isinstance(meta, dict) else None
            owner = run_id if isinstance(run_id, str) and run_id else None
            candidates.setdefault(owner, []).append((day_key, idx, entry))

    touched_days: set[str] = set()
    def order(item: tuple[str, int, dict[Any, Any]]) -> tuple[int, float, str, int]:
        return _session_order_key(*item)

    latest_owned = max(
        (item for owner, group in candidates.items() if owner is not None for item in group),
        key=order,
        default=None,
    )
    for owner, group in candidates.items():
        newest = max(group, key=order)
        if active_session_key is not None:
            newest = next(
                (
                    item for item in group
                    if (item[0], str(item[2].get("session_id") or "")) == active_session_key
                ),
                newest,
            )
        if owner is None and latest_owned is not None and order(latest_owned) > order(newest):
            newest = latest_owned
        for day_key, idx, entry in group:
            if (day_key, idx) != newest[:2] and entry.get("status") == "running":
                _mark_session_interrupted(entry)
                if interrupted_reason and not entry.get("stop_reason"):
                    entry["stop_reason"] = interrupted_reason
                touched_days.add(day_key)
    return touched_days

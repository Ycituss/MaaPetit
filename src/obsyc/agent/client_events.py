"""Structured events sent from the Python agent to the desktop host."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from collections.abc import Generator
from datetime import datetime
import hmac
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Literal
from uuid import uuid4


CLIENT_EVENT_PREFIX = "__OBSYC_EVENT_V1__"
HARVEST_SESSION_EVENT_PREFIX = "__OBSYC_HARVEST_SESSION_V1__"
_COUNTERS = (
    "catches", "casts", "gold_catches", "purple_catches", "gold_rarity_catches",
    "radiant_catches", "new_catches", "unidentified_catches", "eats", "escaped",
    "timeouts", "red_pauses", "duration_secs",
)

RadiantCatchMode = Literal["coastal", "inland_lake"]
RADIANT_CATCH_MODES: tuple[RadiantCatchMode, ...] = ("coastal", "inland_lake")


def _write_event_line(line: str) -> None:
    try:
        print(line, file=sys.stdout, flush=True)
    except (BrokenPipeError, OSError, UnicodeError):
        # The host may be shutting down while a task is finishing.
        pass


NO_CATCH_MINUTES = int(Path(__file__).with_name("no_catch_minutes.json").read_text(encoding="ascii"))


class FishingCatchWatch:
    """One alert per dry spell, independent of patrol stop policy."""

    def __init__(self, task: int | None, started: float) -> None:
        self._task = task
        self._since = started
        self._cycle = 1
        self._alerted = False

    def patrol(self, now: float) -> None:
        if not self._alerted and now - self._since >= NO_CATCH_MINUTES * 60:
            self._alerted = True
            self._emit(True)

    def caught(self, now: float) -> None:
        self._since = now
        if self._alerted:
            self._emit(False)
            self._cycle += 1
            self._alerted = False

    def _emit(self, active: bool) -> None:
        if type(self._task) is not int or self._task <= 0:
            return
        data = {"task": self._task, "cycle": self._cycle, "active": active}
        _write_event_line("__OBSYC_FISHING_NO_CATCH_V2__" + json.dumps(data))


def emit_fertilizer_start(started_at: int, bags: int, minutes: int) -> None:
    data = {
        "kind": "fertilizer.started", "id": uuid4().hex, "startedAt": started_at,
        "bags": bags, "minutes": minutes,
    }
    _write_event_line("__OBSYC_FERTILIZER_V1__" + json.dumps(data))


def emit_records_written() -> None:
    """Open pages read an account's records again now, not only when the task has ended."""
    _write_event_line("__OBSYC_RECORDS_V1__")


def emit_client_event(kind: str, data: dict[str, Any]) -> None:
    envelope = {
        "v": 1,
        "event_id": uuid4().hex,
        "kind": kind,
        "occurred_at": datetime.now().astimezone().isoformat(timespec="milliseconds"),
        "data": data,
    }
    encoded = json.dumps(envelope, ensure_ascii=False, separators=(",", ":"))
    _write_event_line(CLIENT_EVENT_PREFIX + encoded)


# The host opts in at Agent launch. No per-frame clocks or extra wire fields otherwise.
ISLAND_TIMING = os.environ.get("PI_OBSYC_ISLAND_TIMING") == "1"
CatchTiming = tuple[int | None, int]  # recognition start (when known), confirmation


def trace_now() -> int | None:
    return time.time_ns() // 1000 if ISLAND_TIMING else None


def confirmed(started: int | None = None) -> CatchTiming | None:
    now = trace_now()
    return (started, now) if now is not None else None


def _commit_reason(entry: dict[str, Any], previous: dict[str, Any] | None) -> str:
    # Compare durable versions: sync()+flush() and a retry after a failed
    # record_catch() need the same classification as an immediate catch.
    if entry["status"] != "running":
        return "rollover" if entry.get("stop_reason") == "跨日切换" else "finish"
    before = previous or {}
    if entry["catches"] > before.get("catches", 0):
        return "catch"
    if entry["catches"] < before.get("catches", 0):
        return "correction"
    if any(entry.get(k, 0) > before.get(k, 0) for k in ("radiant_catches", "new_catches")):
        return "upgrade"
    return "progress"


def emit_harvest_session_committed(
    snapshot: dict[str, Any], *, account_key: str, day_key: str,
    previous: dict[str, Any] | None = None, correction: bool = False,
    timing: CatchTiming | None = None,
) -> None:
    """Best-effort commit hint. Only supporting hosts supply the per-run key."""
    written = trace_now()
    key = os.environ.get("PI_OBSYC_ACCOUNT_REF_KEY")
    if not key or not isinstance(account_key, str) or not account_key:
        return
    try:
        scene = snapshot.get("kind", "fish")
        session = snapshot["session_id"]
        revision = snapshot["revision"]
        account = hmac.digest(key.encode(), account_key.encode(), "sha256").hex()[:16]
        # Send only cumulative counters, never OCR strings, account keys, paths,
        # metadata or unbounded maps. Detail consumers re-read the journal.
        data = {
            "account_ref": f"acct-{account}",
            "day_key": day_key,
            "session_id": session,
            "revision": revision,
            "scene": scene,
            "reason": "correction" if correction else _commit_reason(snapshot, previous),
            "status": snapshot["status"],
            "stats": {k: snapshot[k] for k in _COUNTERS if k in snapshot},
        }
        envelope = {
            "v": 1,
            "event_id": f"{session}:{revision}",
            "kind": "harvest.session_committed",
            "occurred_at": datetime.now().astimezone().isoformat(timespec="milliseconds"),
            "data": data,
        }
        if written is not None:
            envelope["timing"] = {
                "recognition_us": timing[0] if timing else None,
                "confirmed_us": timing[1] if timing else None,
                "written_us": written, "sent_us": trace_now(),
            }
        encoded = json.dumps(envelope, separators=(",", ":"), allow_nan=False)
        if len(encoded) <= 2048:
            _write_event_line(HARVEST_SESSION_EVENT_PREFIX + encoded)
    except (OSError, TypeError, KeyError, ValueError):
        # Neither a closed stdout nor an invalid optional hint can undo a commit.
        return


def emit_radiant_catch(
    *,
    mode: RadiantCatchMode,
    fish_name: str | None,
    cast_index: int | None,
    route: str | None = None,
) -> None:
    """Notify the client that a radiant fish was caught in the given fishing mode."""
    if mode not in RADIANT_CATCH_MODES:
        raise ValueError(f"unsupported radiant-catch mode: {mode!r}")
    normalized_name = " ".join(str(fish_name or "").split())[:40] or None
    normalized_cast = max(0, int(cast_index)) if cast_index is not None else None
    data = {"mode": mode, "fish_name": normalized_name, "cast_index": normalized_cast}
    if mode == "inland_lake" and route == "six_ponds":
        data["route"] = route
    emit_client_event("fishing.radiant_catch", data)


_tree_task: ContextVar[int | None] = ContextVar("tree_task", default=None)


@contextmanager
def tree_task(task: int | None) -> Generator[None]:
    """Scope cumulative route counts to just this native action."""
    token = _tree_task.set(task if type(task) is int and task > 0 else None)
    try:
        yield
    finally:
        _tree_task.reset(token)


def report_tree_count(count: int, unit: str = "points") -> None:
    task = _tree_task.get()
    if task is not None:
        data = {"task": task, "unit": unit, "count": count}
        _write_event_line("__OBSYC_TREE_COUNT_V1__" + json.dumps(data))

"""Game server reset clock (06:00 daily / Monday 06:00 weekly) & daily state tracking."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

from obsyc.agent.account_state import account_state_lock, load_account_state, save_account_state
from obsyc.agent.client_config import read_json
from obsyc.agent.runtime_paths import data_directory
from obsyc.paths import app_root

# Verified from ed.obb BRefreshPolicyCfg (slot 583):
# id=1 / 1000 REFRESH_POLICY_TYPE_DAILY = 21600s -> 06:00 local server time.
SERVER_TIMEZONE = timezone(timedelta(hours=8))
DAILY_RESET_HOUR = 6
WEEKLY_RESET_WEEKDAY = 0  # Monday
MAX_RETAINED_DAYS = 14


@lru_cache(maxsize=4)
def _read_timezone(path: Path, mtime_ns: int) -> timezone:
    settings = read_json(path).get("settings")
    if not isinstance(settings, dict):
        return SERVER_TIMEZONE
    server = settings.get("gameServer")
    if server not in ("cn", "asia", "cht", "us", "eu"):
        server = str(settings.get("aggregatorSource", "")).removeprefix("gameta_")
    return timezone(timedelta(hours={"us": -5, "eu": 1}.get(server, 8)))


def server_timezone() -> timezone:
    path = data_directory(app_root()) / "config" / "mxu-Obsyc.json"
    try:
        return _read_timezone(path, path.stat().st_mtime_ns)
    except (OSError, ValueError):
        return SERVER_TIMEZONE


def server_now(now: datetime | None = None) -> datetime:
    """Normalize an instant to the server clock. Naive input is server wall time."""
    zone = server_timezone()
    if now is None:
        return datetime.now(zone)
    if now.tzinfo is None:
        return now.replace(tzinfo=zone)
    return now.astimezone(zone)


def server_day_start(now: datetime | None = None) -> datetime:
    current = server_now(now)
    anchor = current.replace(hour=DAILY_RESET_HOUR, minute=0, second=0, microsecond=0)
    if current < anchor:
        anchor -= timedelta(days=1)
    return anchor


def server_day_key(now: datetime | None = None) -> str:
    """Return YYYY-MM-DD anchored to the 06:00 daily reset."""
    return server_day_start(now).strftime("%Y-%m-%d")


def next_daily_reset(now: datetime | None = None) -> datetime:
    return server_day_start(now) + timedelta(days=1)


def server_week_key(now: datetime | None = None) -> str:
    """Return ISO year-week anchored to Monday 06:00."""
    day_start = server_day_start(now)
    iso = day_start.isocalendar()
    return f"{iso.year}-W{iso.week:02d}"


def _account_bucket(state: dict[str, Any]) -> dict[str, Any]:
    uid = str(state.get("current_uid") or "default")
    accounts = state.get("accounts")
    if not isinstance(accounts, dict):
        accounts = {}
        state["accounts"] = accounts
    bucket = accounts.get(uid)
    if not isinstance(bucket, dict):
        bucket = {}
        accounts[uid] = bucket
    return bucket


def get_daily_progress(day_key: str | None = None) -> dict[str, dict[str, object]]:
    target_day = day_key or server_day_key()
    state = load_account_state()
    bucket = _account_bucket(state)
    progress = bucket.get("daily_progress", {})
    if not isinstance(progress, dict):
        return {}
    entry = progress.get(target_day, {})
    return (
        {str(k): {str(ek): ev for ek, ev in v.items()} for k, v in entry.items() if isinstance(v, dict)}
        if isinstance(entry, dict)
        else {}
    )


def is_module_completed_today(module_id: str, day_key: str | None = None) -> bool:
    entry = get_daily_progress(day_key).get(module_id)
    return entry is not None and entry.get("status") == "done"


def record_module_result(
    module_id: str,
    status: str,
    summary: str,
    *,
    day_key: str | None = None,
) -> None:
    target_day = day_key or server_day_key()
    # Redemption and footprint updates share this file. Read only after acquiring their lock.
    with account_state_lock():
        state = load_account_state()
        _update_daily_progress(state, target_day, module_id, status, summary)
        save_account_state(state)


def _update_daily_progress(
    state: dict[str, Any], target_day: str, module_id: str, status: str, summary: str,
) -> None:
    bucket = _account_bucket(state)
    progress = bucket.get("daily_progress")
    if not isinstance(progress, dict):
        progress = {}
        bucket["daily_progress"] = progress
    day_map = progress.get(target_day)
    if not isinstance(day_map, dict):
        day_map = {}
        progress[target_day] = day_map
    day_map[module_id] = {
        "status": status,
        "summary": summary,
        "updated_at": server_now().isoformat(timespec="seconds"),
    }
    # Prune old day buckets to keep account_state.json compact.
    keys = sorted(k for k in progress.keys() if isinstance(k, str))
    for stale in keys[:-MAX_RETAINED_DAYS]:
        progress.pop(stale, None)

    # Mirror active game-day progress into top-level `tasks.petit_daily` so what the
    # pages read at `/account-state` has live daily progress.
    tasks_map = state.setdefault("tasks", {})
    if not isinstance(tasks_map, dict):
        tasks_map = {}
        state["tasks"] = tasks_map
    tasks_map["petit_daily"] = {
        "period": target_day,
        "items": {
            mid: {
                "outcome": str(rec.get("status", "")),
                "confirmed_at": str(rec.get("updated_at", "")),
                "summary": str(rec.get("summary", "")),
            }
            for mid, rec in day_map.items()
            if isinstance(rec, dict)
        },
    }

"""Local 06:00-game-day resident harvest statistics ledger (赶海 / 捕虫) for 《星布谷地》(Petit Planet).

Registration-free module safe to import from resident assist (`action/assist/harvest_ledgers.py`).

Design mirrors `fishing_stats.py`:
- Game-day partitioned at 06:00 local server time (`daily.clock.server_day_key`).
- Multi-account isolation under `config/harvest_stats/CN/<uid>.json` (with
  `default.json` fallback and automatic legacy migration when a UID is detected).
- Cross-process OS file locking through file_io.process_file_lock (`msvcrt.locking` / `fcntl.flock`) + atomic JSON
  writes (`file_io.write_json`) so the Tauri desktop backend can safely read live
  progress while resident assist is running.
- Separate per-kind ledgers (`kinds.shore` for 赶海 and `kinds.insect` for 捕虫)
  so daily reports, calendars, species tables, and clearing remain clean per kind.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping
from copy import copy
from datetime import datetime, timedelta
import json
from pathlib import Path
import time
from typing import Any

from obsyc.agent import fishing_stats
from obsyc.agent.creature_catalog import (
    HARVEST_KINDS,
    HarvestKind,
    resolve_creature_rarity,
)
from obsyc.agent.client_events import CatchTiming, emit_harvest_session_committed
from obsyc.agent.daily.clock import next_daily_reset, server_day_key, server_day_start, server_now
from obsyc.agent.file_io import write_json
from obsyc.agent.fish_rarity import RARE_TIERS
from obsyc.agent.stats_accounts import (
    ResidentAccountResolver,
    UidOcrRuntime,
    detect_account_key,
    is_multi_account_stats_enabled,
    is_valid_game_uid,
    normalize_account_key,
)
from obsyc.agent.img_types import Frame
from obsyc.agent.runtime_paths import data_directory
from obsyc.agent.stats_ledger import has_legacy_default_marker, ledger_lock, ledger_path, read_ledger_for_update
from obsyc.agent.stats_sessions import SessionProgress, next_revision, reconcile_running_sessions, run_plan_id
from obsyc.paths import app_root

ROOT = app_root()
SCHEMA_VERSION = 1
MAX_DAYS = 400
MAX_SESSIONS_PER_DAY = 200
VALID_KINDS: tuple[HarvestKind, ...] = HARVEST_KINDS
STALE_RUNNING_GRACE_SECS = 600


def harvest_stats_dir(root: Path | None = None) -> Path:
    base = Path(root) if root is not None else data_directory(ROOT)
    return base / "config" / "harvest_stats"


def harvest_stats_path(root: Path | None = None, account_key: str = "default") -> Path:
    return ledger_path(harvest_stats_dir(root), account_key)


def _empty_kind_totals() -> dict[str, Any]:
    return {
        "first_recorded_at": None,
        "active_days": 0,
        "total_sessions": 0,
        "completed_sessions": 0,
        "total_catches": 0,
        "total_gold_rarity_catches": 0,
        "total_purple_catches": 0,
        "total_radiant_catches": 0,
        "total_new_catches": 0,
        "total_unidentified_catches": 0,
        "total_duration_secs": 0,
        "best_catches_per_hour": 0.0,
        "species": {},
    }


def _blank_kind_ledger() -> dict[str, Any]:
    return {
        "totals": _empty_kind_totals(),
        "days": {},
    }


def _blank_ledger(account_key: str = "default") -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "scope": "harvest_stats",
        "account_key": account_key,
        "updated_at": None,
        "kinds": {
            "shore": _blank_kind_ledger(),
            "insect": _blank_kind_ledger(),
        },
    }


def _sanitize_species_map(species: dict[str, int] | Counter[str] | None) -> dict[str, int]:
    cleaned: dict[str, int] = {}
    if not isinstance(species, dict):
        return cleaned
    for raw_name, raw_qty in species.items():
        name = str(raw_name or "").strip()
        if not name or len(name) > 24:
            continue
        try:
            qty = int(raw_qty)
        except (TypeError, ValueError):
            continue
        if qty > 0:
            cleaned[name] = cleaned.get(name, 0) + qty
    return cleaned


def _sanitize_species_rarity(species_rarity: dict[str, str] | None) -> dict[str, str]:
    cleaned: dict[str, str] = {}
    if not isinstance(species_rarity, dict):
        return cleaned
    for raw_name, raw_rarity in species_rarity.items():
        name = str(raw_name or "").strip()
        if not name or len(name) > 24:
            continue
        resolved = resolve_creature_rarity(name, str(raw_rarity or ""))
        if resolved in RARE_TIERS:
            cleaned[name] = resolved
    return cleaned


def _merge_rare_species_map(
    species_map: dict[str, int],
    recorded_rarity: dict[str, str] | None = None,
) -> tuple[dict[str, str], int, int]:
    rarity_map = _sanitize_species_rarity(recorded_rarity)
    purple_named = 0
    gold_named = 0
    for sname, qty in species_map.items():
        resolved = resolve_creature_rarity(sname, rarity_map.get(sname))
        if resolved == "gold":
            rarity_map[sname] = "gold"
            gold_named += qty
        elif resolved == "purple":
            rarity_map[sname] = "purple"
            purple_named += qty
        else:
            rarity_map.pop(sname, None)
    return rarity_map, purple_named, gold_named


def _sanitize_meta(meta: Mapping[str, Any] | None) -> dict[str, Any]:
    if not isinstance(meta, Mapping):
        return {}
    cleaned: dict[str, Any] = {}
    for k, v in list(meta.items())[:24]:
        ks = str(k or "").strip()[:40]
        if not ks or v is None:
            continue
        if isinstance(v, (bool, int, float, str)):
            cleaned[ks] = v
    return cleaned


def _sanitize_hourly(hourly: Mapping[str, Any] | None) -> dict[str, dict[str, int]]:
    cleaned: dict[str, dict[str, int]] = {}
    if not isinstance(hourly, Mapping):
        return cleaned
    for raw_hour, raw_bucket in hourly.items():
        if not isinstance(raw_bucket, dict):
            continue
        try:
            hour_num = int(str(raw_hour).strip())
        except (TypeError, ValueError):
            continue
        if not (0 <= hour_num <= 23):
            continue
        try:
            catches = max(0, int(raw_bucket.get("catches") or 0))
        except (TypeError, ValueError):
            catches = 0
        try:
            active_secs = max(0, int(round(float(raw_bucket.get("active_secs") or 0))))
        except (TypeError, ValueError):
            active_secs = 0
        if catches <= 0 and active_secs <= 0:
            continue
        key = f"{hour_num:02d}"
        prev = cleaned.get(key)
        if prev is None:
            cleaned[key] = {"catches": catches, "active_secs": active_secs}
        else:
            prev["catches"] += catches
            prev["active_secs"] += active_secs
    return cleaned


def _sanitize_last_catch(last_catch: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(last_catch, Mapping):
        return None
    caught_at = str(last_catch.get("time") or "").strip()[:40]
    if not caught_at:
        return None
    name = str(last_catch.get("name") or "").strip()[:24]
    raw_rarity = str(last_catch.get("rarity") or "").strip().lower()
    resolved = resolve_creature_rarity(name or None, raw_rarity or None) or "normal"
    if resolved not in ("gold", "purple", "normal"):
        resolved = "normal"
    return {
        "time": caught_at,
        "name": name,
        "rarity": resolved,
        "radiant": bool(last_catch.get("radiant")),
        "is_new": bool(last_catch.get("is_new")),
    }


def _recompute_day(day_doc: dict[str, Any]) -> dict[str, Any]:
    sessions = day_doc.get("sessions")
    if not isinstance(sessions, list):
        sessions = []
    if len(sessions) > MAX_SESSIONS_PER_DAY:
        sessions = sessions[-MAX_SESSIONS_PER_DAY:]

    merged_species: dict[str, int] = {}
    merged_species_rarity: dict[str, str] = {}
    merged_radiant_species: dict[str, int] = {}
    merged_hourly: dict[str, dict[str, int]] = {}
    latest_catch: dict[str, Any] | None = None
    total_catches = 0
    total_purple = 0
    total_gold_rarity = 0
    total_radiant = 0
    total_new = 0
    total_unid = 0
    total_duration = 0
    completed_sessions = 0

    for entry in sessions:
        if not isinstance(entry, dict):
            continue
        catches = max(0, int(entry.get("catches") or 0))
        new_c = max(0, int(entry.get("new_catches") or 0))
        duration = max(0, int(entry.get("duration_secs") or 0))
        status = str(entry.get("status") or "completed")

        species_map = _sanitize_species_map(entry.get("species"))
        radiant_map = _sanitize_species_map(entry.get("radiant_species"))
        species_rarity, named_purple, named_gold_rarity = _merge_rare_species_map(
            species_map,
            entry.get("species_rarity"),
        )
        purple = max(named_purple, max(0, int(entry.get("purple_catches") or 0)))
        gold_rarity = max(named_gold_rarity, max(0, int(entry.get("gold_rarity_catches") or 0)))
        radiant = max(sum(radiant_map.values()), max(0, int(entry.get("radiant_catches") or 0)))
        named_total = sum(species_map.values())
        unid = max(0, catches - named_total)

        entry["species"] = species_map
        entry["purple_catches"] = purple
        entry["gold_rarity_catches"] = gold_rarity
        entry["radiant_catches"] = radiant
        entry["unidentified_catches"] = unid
        if radiant_map:
            entry["radiant_species"] = radiant_map
        else:
            entry.pop("radiant_species", None)
        if species_rarity:
            entry["species_rarity"] = species_rarity
        else:
            entry.pop("species_rarity", None)

        entry_hourly = _sanitize_hourly(entry.get("hourly"))
        if entry_hourly:
            entry["hourly"] = entry_hourly
            for hkey, hbucket in entry_hourly.items():
                dst = merged_hourly.setdefault(hkey, {"catches": 0, "active_secs": 0})
                dst["catches"] += hbucket["catches"]
                dst["active_secs"] += hbucket["active_secs"]
        else:
            entry.pop("hourly", None)

        entry_last_catch = _sanitize_last_catch(entry.get("last_catch"))
        if entry_last_catch is not None:
            entry["last_catch"] = entry_last_catch
            if latest_catch is None or entry_last_catch["time"] >= latest_catch["time"]:
                latest_catch = entry_last_catch
        else:
            entry.pop("last_catch", None)

        clean_app_version = fishing_stats._sanitize_app_version(entry.get("app_version"))
        if clean_app_version is not None:
            entry["app_version"] = clean_app_version
        else:
            entry.pop("app_version", None)

        for sname, qty in species_map.items():
            merged_species[sname] = merged_species.get(sname, 0) + qty
        for sname, qty in radiant_map.items():
            merged_radiant_species[sname] = merged_radiant_species.get(sname, 0) + qty
        for sname, rarity in species_rarity.items():
            if rarity == "gold" or sname not in merged_species_rarity:
                merged_species_rarity[sname] = rarity

        total_catches += catches
        total_purple += purple
        total_gold_rarity += gold_rarity
        total_radiant += radiant
        total_new += new_c
        total_unid += unid
        total_duration += duration
        if status == "completed":
            completed_sessions += 1

    summary = {
        "sessions": len(sessions),
        "completed_sessions": completed_sessions,
        "catches": total_catches,
        "purple_catches": total_purple,
        "gold_rarity_catches": total_gold_rarity,
        "radiant_catches": total_radiant,
        "new_catches": total_new,
        "unidentified_catches": total_unid,
        "duration_secs": total_duration,
    }
    res: dict[str, Any] = {
        "summary": summary,
        "species": merged_species,
        "sessions": sessions,
    }
    if merged_species_rarity:
        res["species_rarity"] = merged_species_rarity
    if merged_radiant_species:
        res["radiant_species"] = merged_radiant_species
    if merged_hourly:
        res["hourly"] = merged_hourly
    if latest_catch is not None:
        res["last_catch"] = latest_catch
    return res


def _recompute_kind_totals(days: dict[str, dict[str, Any]]) -> dict[str, Any]:
    totals = _empty_kind_totals()
    species_stats: dict[str, dict[str, Any]] = {}
    active_days = 0
    first_at: str | None = None
    best_cph = 0.0

    for day_key in sorted(days.keys()):
        day_doc = days.get(day_key)
        if not isinstance(day_doc, dict):
            continue
        sessions = day_doc.get("sessions") or []
        if not sessions:
            continue
        active_days += 1
        for entry in sessions:
            if not isinstance(entry, dict):
                continue
            started = entry.get("started_at")
            if isinstance(started, str) and (first_at is None or started < first_at):
                first_at = started

            catches = max(0, int(entry.get("catches") or 0))
            entry_species = _sanitize_species_map(entry.get("species"))
            entry_rarity, named_purple, named_gold_rarity = _merge_rare_species_map(
                entry_species,
                entry.get("species_rarity"),
            )
            purple = max(named_purple, max(0, int(entry.get("purple_catches") or 0)))
            gold_rarity = max(named_gold_rarity, max(0, int(entry.get("gold_rarity_catches") or 0)))
            entry_radiant = _sanitize_species_map(entry.get("radiant_species"))
            radiant = max(sum(entry_radiant.values()), max(0, int(entry.get("radiant_catches") or 0)))
            new_c = max(0, int(entry.get("new_catches") or 0))
            unid = max(0, int(entry.get("unidentified_catches") or 0))
            duration = max(0, int(entry.get("duration_secs") or 0))
            status = str(entry.get("status") or "completed")

            totals["total_sessions"] += 1
            if status == "completed":
                totals["completed_sessions"] += 1
            totals["total_catches"] += catches
            totals["total_purple_catches"] += purple
            totals["total_gold_rarity_catches"] += gold_rarity
            totals["total_radiant_catches"] += radiant
            totals["total_new_catches"] += new_c
            totals["total_unidentified_catches"] += unid
            totals["total_duration_secs"] += duration

            if duration >= 180 and catches >= 3:
                cph = round(catches / (duration / 3600.0), 1)
                if cph > best_cph:
                    best_cph = cph

            stamp = entry.get("ended_at") or entry.get("updated_at") or started
            for sname, qty in entry_species.items():
                srec = species_stats.setdefault(sname, {"count": 0, "last_caught_at": None})
                srec["count"] += qty
                resolved = entry_rarity.get(sname) or resolve_creature_rarity(sname)
                if resolved == "gold" or (resolved == "purple" and srec.get("rarity") != "gold"):
                    srec["rarity"] = resolved
                if isinstance(stamp, str) and (srec["last_caught_at"] is None or stamp > srec["last_caught_at"]):
                    srec["last_caught_at"] = stamp
            for sname, rqty in entry_radiant.items():
                srec = species_stats.setdefault(sname, {"count": 0, "last_caught_at": None})
                srec["radiant_count"] = int(srec.get("radiant_count") or 0) + rqty
                resolved = entry_rarity.get(sname) or resolve_creature_rarity(sname)
                if resolved == "gold" or (resolved == "purple" and srec.get("rarity") != "gold"):
                    srec["rarity"] = resolved

    totals["first_recorded_at"] = first_at
    totals["active_days"] = active_days
    totals["best_catches_per_hour"] = best_cph
    totals["species"] = species_stats
    return totals


def _load_harvest_ledger(path: Path, account_key: str) -> dict[str, Any]:
    doc = read_ledger_for_update(path, "harvest_stats", SCHEMA_VERSION)
    if doc is None:
        return _blank_ledger(account_key)
    doc["account_key"] = account_key
    kinds = doc["kinds"]
    for kind in VALID_KINDS:
        kdoc = kinds.get(kind)
        if kdoc is None:
            kinds[kind] = _blank_kind_ledger()
        elif not isinstance(kdoc.get("totals"), dict):
            kdoc["totals"] = _empty_kind_totals()
    return doc


def _merge_kind_ledgers(dst_kind: dict[str, Any], src_kind: dict[str, Any]) -> None:
    dst_days = dst_kind.setdefault("days", {})
    src_days = src_kind.get("days")
    if not isinstance(src_days, dict):
        return
    for day_key, src_day in src_days.items():
        if not isinstance(src_day, dict):
            continue
        src_sessions = src_day.get("sessions")
        if not isinstance(src_sessions, list) or not src_sessions:
            continue
        dst_day = dst_days.get(day_key)
        if not isinstance(dst_day, dict):
            dst_day = {"summary": {}, "species": {}, "sessions": []}
        dst_sessions = list(dst_day.get("sessions") or [])
        existing_ids = {
            str(item.get("session_id") or "")
            for item in dst_sessions
            if isinstance(item, dict) and item.get("session_id")
        }
        for item in src_sessions:
            if not isinstance(item, dict):
                continue
            sid = str(item.get("session_id") or "")
            if sid and sid in existing_ids:
                continue
            dst_sessions.append(dict(item))
            if sid:
                existing_ids.add(sid)
        dst_day["sessions"] = dst_sessions
        dst_days[day_key] = _recompute_day(dst_day)
    if len(dst_days) > MAX_DAYS:
        for old_day in sorted(dst_days.keys())[:-MAX_DAYS]:
            del dst_days[old_day]
    dst_kind["totals"] = _recompute_kind_totals(dst_days)


def _migrate_legacy_default_locked(
    root: Path | None,
    account_key: str,
    now_iso: str,
) -> bool:
    """Fold `config/harvest_stats/default.json` into the first detected `CN:<uid>` ledger."""
    normalized = normalize_account_key(account_key)
    if not normalized.startswith("CN:"):
        return False
    default_path = harvest_stats_path(root, "default")
    if not default_path.is_file():
        return False
    cn_dir = harvest_stats_dir(root) / "CN"
    existing_cn = list(cn_dir.glob("*.json")) if cn_dir.is_dir() else []
    target_path = harvest_stats_path(root, normalized)
    # Only auto-migrate when there are no other CN accounts yet (or only this target exists).
    if any(p.resolve() != target_path.resolve() for p in existing_cn):
        return False
    try:
        legacy_doc = read_ledger_for_update(default_path, "harvest_stats", SCHEMA_VERSION)
    except (OSError, ValueError):
        # Defer migration without blocking writes to an independent, healthy account.
        return False
    if legacy_doc is None:
        return False
    legacy_kinds = legacy_doc["kinds"]
    target_doc = _load_harvest_ledger(target_path, normalized)
    for kind in VALID_KINDS:
        src_k = legacy_kinds.get(kind)
        if isinstance(src_k, dict):
            _merge_kind_ledgers(target_doc["kinds"][kind], src_k)
    target_doc["updated_at"] = now_iso
    sources = target_doc.get("legacy_sources")
    if not isinstance(sources, list):
        sources = []
    if "default" not in sources:
        target_doc["legacy_sources"] = [*sources, "default"]
    write_json(target_path, target_doc)
    try:
        default_path.unlink()
    except OSError:
        pass
    return True


def try_migrate_legacy_default_harvest_ledger(
    account_key: str,
    *,
    root: Path | None = None,
) -> bool:
    try:
        now_iso = datetime.now().astimezone().isoformat(timespec="seconds")
        with ledger_lock(harvest_stats_dir(root)):
            return _migrate_legacy_default_locked(root, account_key, now_iso)
    except Exception:
        return False


def upsert_harvest_session(
    *,
    kind: HarvestKind,
    session_id: str,
    started_at: str,
    day_key: str,
    mode: str = "assist",
    catches: int = 0,
    purple_catches: int = 0,
    gold_rarity_catches: int = 0,
    radiant_catches: int = 0,
    new_catches: int = 0,
    duration_secs: int = 0,
    status: str = "completed",
    stop_reason: str = "",
    species: dict[str, int] | Counter[str] | None = None,
    species_rarity: dict[str, str] | None = None,
    radiant_species: dict[str, int] | Counter[str] | None = None,
    hourly: Mapping[str, Any] | None = None,
    last_catch: Mapping[str, Any] | None = None,
    meta: Mapping[str, Any] | None = None,
    app_version: str | None = None,
    ended_at: str | None = None,
    root: Path | None = None,
    account_key: str = "default",
    _committed: dict[str, Any] | None = None,
    _revision_floor: int = 0,
    _active_session_key: tuple[str, str] | None = None,
) -> bool:
    if kind not in VALID_KINDS:
        return False
    normalized_account_key = normalize_account_key(account_key)
    path = harvest_stats_path(root, normalized_account_key)
    now_iso = datetime.now().astimezone().isoformat(timespec="seconds")

    species_map = _sanitize_species_map(species)
    radiant_map = _sanitize_species_map(radiant_species)
    merged_rarity, named_purple, named_gold = _merge_rare_species_map(
        species_map,
        species_rarity,
    )
    clean_catches = max(0, int(catches), sum(species_map.values()))
    clean_purple = max(named_purple, max(0, int(purple_catches)))
    clean_gold = max(named_gold, max(0, int(gold_rarity_catches)))
    clean_radiant = max(sum(radiant_map.values()), max(0, int(radiant_catches)))

    entry: dict[str, Any] = {
        "id": session_id,
        "session_id": session_id,
        "kind": kind,
        "mode": str(mode or "assist")[:32],
        "started_at": started_at,
        "updated_at": now_iso,
        "ended_at": ended_at,
        "duration_secs": max(1, int(duration_secs)),
        "status": status,
        "stop_reason": str(stop_reason or "")[:80],
        "catches": clean_catches,
        "purple_catches": clean_purple,
        "gold_rarity_catches": clean_gold,
        "radiant_catches": clean_radiant,
        "new_catches": max(0, int(new_catches)),
        "unidentified_catches": max(0, clean_catches - sum(species_map.values())),
        "species": species_map,
    }
    if merged_rarity:
        entry["species_rarity"] = merged_rarity
    if radiant_map:
        entry["radiant_species"] = radiant_map
    clean_hourly = _sanitize_hourly(hourly)
    if clean_hourly:
        entry["hourly"] = clean_hourly
    clean_last_catch = _sanitize_last_catch(last_catch)
    if clean_last_catch is not None:
        entry["last_catch"] = clean_last_catch
    clean_meta = _sanitize_meta(meta)
    if clean_meta:
        entry["meta"] = clean_meta
    clean_app_version = fishing_stats._sanitize_app_version(app_version)
    if clean_app_version is not None:
        entry["app_version"] = clean_app_version

    with ledger_lock(harvest_stats_dir(root)):
        if normalized_account_key.startswith("CN:"):
            _migrate_legacy_default_locked(root, normalized_account_key, now_iso)
        doc = _load_harvest_ledger(path, normalized_account_key)
        kind_doc = doc["kinds"][kind]
        days = kind_doc["days"]
        day_doc = days.get(day_key)
        if not isinstance(day_doc, dict):
            day_doc = {"summary": {}, "species": {}, "sessions": []}
        sessions = list(day_doc.get("sessions") or [])
        # A live tracker can outlast a cleared or deleted account journal.
        entry["revision"] = _revision_floor + 1
        replaced = False
        for idx, existing in enumerate(sessions):
            if isinstance(existing, dict) and existing.get("session_id") == session_id:
                entry["id"] = existing.get("id") or entry["id"]
                entry["revision"] = max(entry["revision"], next_revision(existing))
                if "app_version" not in entry:
                    existing_ver = fishing_stats._sanitize_app_version(existing.get("app_version"))
                    if existing_ver is not None:
                        entry["app_version"] = existing_ver
                sessions[idx] = entry
                replaced = True
                break
        if not replaced:
            sessions.append(entry)
        day_doc["sessions"] = sessions
        days[day_key] = day_doc
        active_key = (
            (day_key, str(session_id))
            if entry["status"] == "running"
            else _active_session_key
        )
        touched_days = reconcile_running_sessions(
            days, active_session_key=active_key, interrupted_reason="异常中断",
        )
        touched_days.add(day_key)
        for touched_day in touched_days:
            target_day_doc = days.get(touched_day)
            if isinstance(target_day_doc, dict):
                days[touched_day] = _recompute_day(target_day_doc)
        if len(days) > MAX_DAYS:
            for old_day in sorted(days.keys())[:-MAX_DAYS]:
                del days[old_day]
        kind_doc["totals"] = _recompute_kind_totals(days)
        doc["updated_at"] = now_iso
        write_json(path, doc)
    # Publish the normalized entry only after the atomic replacement succeeds.
    if _committed is not None:
        _committed.update(entry)
    return True


def try_upsert_harvest_session(**kwargs: Any) -> bool:
    """Best-effort wrapper that never interrupts resident assist."""
    try:
        return upsert_harvest_session(**kwargs)
    except Exception:
        return False


def _closed_session(
    path: Path, *, kind: str, day_key: str, session_id: str, name: str,
) -> tuple[Path, dict[str, Any], dict[str, Any]] | None:
    """Resolve the original session under the ledger lock, including default migration."""
    def lookup(candidate: Path) -> tuple[Path, dict[str, Any], dict[str, Any]] | None:
        # Unlike read_json, propagate transient read failures to the retry queue.
        try:
            doc = json.loads(candidate.read_text(encoding="utf-8-sig"))
        except FileNotFoundError:
            return None
        except (ValueError, UnicodeError):
            if candidate != path:
                return None
            raise
        if not isinstance(doc, dict) or doc.get("schema_version") != SCHEMA_VERSION:
            return None
        if candidate != path and (
            not has_legacy_default_marker(doc)
            or doc.get("account_key") != f"CN:{candidate.stem}"
        ):
            return None
        ledger = doc if kind == "fish" else doc.get("kinds", {}).get(kind, {})
        day = ledger.get("days", {}).get(day_key, {})
        for entry in day.get("sessions", []):
            if not isinstance(entry, dict) or entry.get("session_id") != session_id:
                continue
            if entry.get("status") == "completed" and name in entry.get("fish" if kind == "fish" else "species", {}):
                return candidate, doc, entry
        return None

    match = lookup(path)
    if match is not None or path.name != "default.json":
        return match
    # Fishing can migrate to the oldest account, not necessarily the current one.
    for candidate in (path.parent / "CN").glob("*.json"):
        if not is_valid_game_uid(candidate.stem):
            continue
        migrated = lookup(candidate)
        if migrated is not None:
            if match is not None:
                return None
            match = migrated
    return match


def amend_closed_catch(
    *, root: Path | None, kind: str, account_key: str, day_key: str, session_id: str,
    name: str, is_new: bool, is_radiant: bool,
) -> bool:
    """Patch a matched, retired toast in place. Never upsert or reopen a cleared session."""
    if not (is_new or is_radiant) or not account_key or not day_key:
        return False
    fish = kind == "fish"
    directory = fishing_stats.stats_dir(root) if fish else harvest_stats_dir(root)
    path = ledger_path(directory, account_key)
    with ledger_lock(directory):
        match = _closed_session(path, kind=kind, day_key=day_key, session_id=session_id, name=name)
        if match is None:
            return False
        path, doc, entry = match
        last = entry.get("last_catch") or {}
        if is_radiant:
            counts = entry.setdefault("radiant_fish" if fish else "radiant_species", {})
            counts[name] = counts.get(name, 0) + 1
            entry["radiant_catches"] = entry.get("radiant_catches", 0) + 1
            if last.get("name") == name:
                last["radiant"] = True
        if is_new:
            entry["new_catches"] = entry.get("new_catches", 0) + 1
            if not fish and last.get("name") == name:
                last["is_new"] = True
        entry["revision"] = next_revision(entry)
        doc["updated_at"] = entry["updated_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
        if fish:
            fishing_stats.rebuild_fishing_days(doc, (day_key,))
        else:
            ledger = doc["kinds"][kind]
            days = ledger["days"]
            days[day_key] = _recompute_day(days[day_key])
            ledger["totals"] = _recompute_kind_totals(days)
        write_json(path, doc)
    # A migrated default session now belongs to the destination account. Never
    # hold the ledger lock during pipe I/O, or retry a committed correction.
    emit_harvest_session_committed(
        entry, account_key="default" if path.name == "default.json" else f"CN:{path.stem}",
        day_key=day_key, correction=True,
    )
    return True


class HarvestSessionTracker(SessionProgress):
    """Incremental live tracker for one resident harvest kind (`shore` or `insect`)."""

    def __init__(
        self,
        kind: HarvestKind,
        *,
        mode: str = "assist",
        meta: Mapping[str, Any] | None = None,
        app_version: str | None = None,
        root: Path | None = None,
        min_flush_interval_s: float = 2.0,
        clock: Callable[[], float] | None = None,
        now_dt: Callable[[], datetime] | None = None,
        account_key: str = "default",
    ) -> None:
        if kind not in VALID_KINDS:
            raise ValueError(f"Invalid harvest kind: {kind!r}")
        self.kind: HarvestKind = kind
        self.mode: str = str(mode or "assist")[:32]
        self._run_id = run_plan_id()
        self.meta: dict[str, Any] = dict(meta or {})
        self.app_version: str | None = fishing_stats.resolve_session_app_version(app_version)
        self.root = root
        self.account_key = (
            normalize_account_key(account_key)
            if is_multi_account_stats_enabled(self.root)
            else "default"
        )
        self._account_resolver = ResidentAccountResolver(root=self.root)
        if self.account_key != "default":
            self._account_resolver.confirm_account(self.account_key)
        self.min_flush_interval_s = max(0.0, float(min_flush_interval_s))
        self._clock = clock if clock is not None else time.monotonic
        self._now_dt_fn = now_dt if now_dt is not None else server_now

        self._previous_day: HarvestSessionTracker | None = None
        self._previous_day_dirty = False
        self._last_catch_session_id: str | None = None
        self._begin_day(self._now_dt(), self._clock())

    def _begin_day(self, cur_dt: datetime, start_clock: float) -> None:
        self.day_key = server_day_key(cur_dt)
        self.started_at = cur_dt.isoformat(timespec="seconds")
        self._start_session(self.kind)
        self._start_clock = start_clock
        self._last_hourly_clock = self._start_clock
        self._last_hourly_dt = cur_dt

        self.purple_catches = 0
        self.gold_rarity_catches = 0
        self.radiant_catches = 0
        self.new_catches = 0
        self.species: Counter[str] = Counter()
        self.species_rarity: dict[str, str] = {}
        self.radiant_species: Counter[str] = Counter()
        self._hourly_catches: Counter[str] = Counter()
        self._hourly_active_secs: dict[str, float] = {}
        self.last_catch: dict[str, Any] | None = None

    def _now_dt(self) -> datetime:
        return server_now(self._now_dt_fn())

    def _rollover_beachcombing(self, now: datetime) -> None:
        if self.mode != "beachcombing" or server_day_key(now) <= self.day_key:
            return
        if self._previous_day is not None and self._previous_day_dirty:
            self._flush_previous_day(time.monotonic())
        end = next_daily_reset(self._last_hourly_dt)
        start = server_day_start(now)
        clock = self._clock()
        elapsed = max(0.0, clock - self._last_hourly_clock)
        wall = (now - self._last_hourly_dt).total_seconds()
        if wall > 0.0:
            before = elapsed * max(0.0, (end - self._last_hourly_dt).total_seconds()) / wall
            after = elapsed * max(0.0, (now - start).total_seconds()) / wall
        else:
            before = 0.0
            after = elapsed
        self._advance_hourly_time(end, self._last_hourly_clock + before)
        # Keep the closed day intact so in-flight or late clamps issued before the
        # reset still settle on their origin day, and retry if disk writes fail.
        previous = copy(self)
        previous._previous_day = None
        previous._previous_day_dirty = False
        self._previous_day = previous
        self._previous_day_dirty = True
        self.meta = self.meta.copy()
        self.meta.update(attempts=0, unconfirmed=0)
        self._begin_day(start, clock - after)

    def _resolve_session(self, session_id: str | None) -> HarvestSessionTracker:
        if (
            session_id is not None
            and self._previous_day is not None
            and self._previous_day.session_id == session_id
        ):
            return self._previous_day
        return self

    def _flush_previous_day(self, now_m: float) -> bool:
        previous = self._previous_day
        if previous is None or not self._previous_day_dirty:
            return True
        end = previous._last_hourly_dt.isoformat(timespec="seconds")
        active_key = None if self._finished else (self.day_key, self.session_id)
        if not previous._write_session(
            now_m, "completed", "跨日切换", end, active_session_key=active_key
        ):
            return False
        self._previous_day_dirty = False
        return True

    def record_clamp_attempt(self) -> tuple[str, str]:
        now = self._now_dt()
        self._rollover_beachcombing(now)
        self.meta["attempts"] = int(self.meta.get("attempts", 0)) + 1
        return self.day_key, self.session_id

    def record_clamp_unconfirmed(self, *, session_id: str | None = None) -> tuple[str, str]:
        now = self._now_dt()
        self._rollover_beachcombing(now)
        target = self._resolve_session(session_id)
        target.meta["unconfirmed"] = int(target.meta.get("unconfirmed", 0)) + 1
        if target is not self:
            self._previous_day_dirty = True
            self._flush_previous_day(time.monotonic())
        return target.day_key, target.session_id

    def reopen_clamp_unconfirmed(self, *, session_id: str | None = None) -> tuple[str, str]:
        now = self._now_dt()
        self._rollover_beachcombing(now)
        target = self._resolve_session(session_id)
        target.meta["unconfirmed"] = max(0, int(target.meta.get("unconfirmed", 0)) - 1)
        if target is not self:
            self._previous_day_dirty = True
        return target.day_key, target.session_id

    def _advance_hourly_time(self, now_dt: datetime | None = None, clock: float | None = None) -> datetime:
        cur_dt = server_now(now_dt if now_dt is not None else self._now_dt())
        cur_clock = self._clock() if clock is None else clock
        delta_active = max(0.0, cur_clock - self._last_hourly_clock)
        prev_dt = self._last_hourly_dt
        self._last_hourly_clock = cur_clock
        self._last_hourly_dt = cur_dt
        if delta_active <= 0.0:
            return cur_dt
        if (
            prev_dt.year == cur_dt.year
            and prev_dt.month == cur_dt.month
            and prev_dt.day == cur_dt.day
            and prev_dt.hour == cur_dt.hour
        ):
            key = f"{cur_dt.hour:02d}"
            self._hourly_active_secs[key] = self._hourly_active_secs.get(key, 0.0) + delta_active
            return cur_dt
        wall_total = (cur_dt - prev_dt).total_seconds()
        if wall_total <= 0.0:
            key = f"{cur_dt.hour:02d}"
            self._hourly_active_secs[key] = self._hourly_active_secs.get(key, 0.0) + delta_active
            return cur_dt
        cursor = prev_dt
        segments: list[tuple[str, float]] = []
        while cursor < cur_dt and len(segments) < 26:
            next_hour = cursor.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
            seg_end = cur_dt if cur_dt < next_hour else next_hour
            seg_wall = max(0.0, (seg_end - cursor).total_seconds())
            if seg_wall > 0.0:
                segments.append((f"{cursor.hour:02d}", seg_wall))
            cursor = seg_end
        seg_sum = sum(w for _, w in segments)
        if seg_sum <= 0.0:
            key = f"{cur_dt.hour:02d}"
            self._hourly_active_secs[key] = self._hourly_active_secs.get(key, 0.0) + delta_active
        else:
            for key, seg_wall in segments:
                self._hourly_active_secs[key] = self._hourly_active_secs.get(key, 0.0) + delta_active * (
                    seg_wall / seg_sum
                )
        return cur_dt

    def _build_hourly_snapshot(self) -> dict[str, dict[str, int]]:
        keys = set(self._hourly_catches.keys()) | set(self._hourly_active_secs.keys())
        snapshot: dict[str, dict[str, int]] = {}
        for key in sorted(keys):
            c = max(0, int(self._hourly_catches.get(key, 0)))
            s = max(0, int(round(self._hourly_active_secs.get(key, 0.0))))
            if c > 0 or s > 0:
                snapshot[key] = {"catches": c, "active_secs": s}
        return snapshot

    def matches_activity(self, session_id: str, revision: int) -> bool:
        if self.committed is None or self.session_id != session_id:
            return False
        current = self.committed["revision"]
        return type(current) is int and current == revision

    def committed_activity(self) -> dict[str, Any] | None:
        """The HUD may replay a successful write, never an unflushed observation."""
        entry = self.committed
        if not entry:
            return None
        species = Counter(entry["species"])
        return {
            "caught": True, "sessionId": entry["session_id"], "revision": entry["revision"],
            "name": entry.get("last_catch", {}).get("name", ""),
            "catches": entry["catches"], "species": len(species),
            "gold": entry["gold_rarity_catches"], "purple": entry["purple_catches"],
            "radiant": entry["radiant_catches"], "discoveries": entry["new_catches"],
            "top": species.most_common(4),
        }

    def bind_account_key(self, account_key: str | None) -> bool:
        if not is_multi_account_stats_enabled(self.root):
            return False
        normalized = normalize_account_key(account_key)
        if normalized == "default" or self.account_key != "default" or self.committed is not None:
            return False
        self.account_key = normalized
        self._account_resolver.confirm_account(normalized)
        try_migrate_legacy_default_harvest_ledger(normalized, root=self.root)
        return True

    def try_detect_account(
        self,
        runtime: UidOcrRuntime,
        frame: Frame | None = None,
        *,
        resolver: ResidentAccountResolver | None = None,
    ) -> str:
        if not is_multi_account_stats_enabled(self.root):
            return self.account_key
        if self.account_key == "default" and self.committed is None:
            active_resolver = resolver if resolver is not None else self._account_resolver
            raw_detected = detect_account_key(runtime, frame=frame, root=self.root)
            detected = active_resolver.resolve(raw_detected)
            if detected:
                self.bind_account_key(detected)
        return self.account_key

    def record_catch(
        self,
        species_name: str | None,
        *,
        rarity: str | None = None,
        is_radiant: bool = False,
        is_new: bool = False,
        meta: Mapping[str, Any] | None = None,
        timing: CatchTiming | None = None,
        session_id: str | None = None,
    ) -> tuple[str, str]:
        now = self._now_dt()
        self._rollover_beachcombing(now)
        target = self._resolve_session(session_id)
        target._note_catch(timing)
        if target is self:
            cur_dt = self._advance_hourly_time(now)
        else:
            # Attribute late confirmation to the origin day's closing second/hour.
            cur_dt = target._last_hourly_dt - timedelta(seconds=1)
        clean_name = str(species_name or "").strip()[:24]
        target.catches += 1
        target._hourly_catches[f"{cur_dt.hour:02d}"] += 1
        if is_new:
            target.new_catches += 1
        if is_radiant:
            target.radiant_catches += 1
            if clean_name:
                target.radiant_species[clean_name] += 1
        if clean_name:
            target.species[clean_name] += 1
        resolved = resolve_creature_rarity(clean_name or None, rarity) or "normal"
        if resolved == "gold":
            target.gold_rarity_catches += 1
            if clean_name:
                target.species_rarity[clean_name] = "gold"
        elif resolved == "purple":
            target.purple_catches += 1
            if clean_name and target.species_rarity.get(clean_name) != "gold":
                target.species_rarity[clean_name] = "purple"
        if meta:
            target.meta.update(meta)
        target.last_catch = {
            "time": cur_dt.isoformat(timespec="seconds"),
            "name": clean_name,
            "rarity": resolved,
            "radiant": bool(is_radiant),
            "is_new": bool(is_new),
        }
        self._last_catch_session_id = target.session_id
        now_m = time.monotonic()
        if target is self:
            self._write_session(now_m, "running", "", None)
        else:
            self._previous_day_dirty = True
            self._flush_previous_day(now_m)
        return target.day_key, target.session_id

    def upgrade_recent_catch(
        self,
        species_name: str | None,
        *,
        is_radiant: bool = False,
        is_new: bool = False,
    ) -> bool:
        """Annotate a just-recorded toast catch when its radiant/new dialogue arrives."""
        if not is_radiant and not is_new:
            return False
        target = self._resolve_session(self._last_catch_session_id)
        clean_name = str(species_name or "").strip()[:24]
        if not self.accepts_upgrade(None) or clean_name not in target.species:
            return False
        changed = False
        if is_radiant:
            target.radiant_catches += 1
            if clean_name:
                target.radiant_species[clean_name] += 1
            if target.last_catch is not None and (not clean_name or target.last_catch.get("name") == clean_name):
                target.last_catch["radiant"] = True
            changed = True
        if is_new:
            target.new_catches += 1
            if target.last_catch is not None and (not clean_name or target.last_catch.get("name") == clean_name):
                target.last_catch["is_new"] = True
            changed = True
        if changed:
            if target is self:
                self.flush(force=True)
            else:
                self._previous_day_dirty = True
                self._flush_previous_day(time.monotonic())
        return changed

    @property
    def has_progress(self) -> bool:
        return super().has_progress or self.mode == "beachcombing"

    def flush(
        self,
        *,
        force: bool = False,
        status: str = "running",
        stop_reason: str = "",
        ended_at: str | None = None,
    ) -> bool:
        if not self.has_progress:
            return False
        now_m = time.monotonic()
        if not force and (now_m - self._last_flush_mono) < self.min_flush_interval_s:
            return False
        now = self._now_dt()
        self._rollover_beachcombing(now)
        self._advance_hourly_time(now)
        return self._write_session(now_m, status, stop_reason, ended_at)

    def _write_session(
        self,
        now_m: float,
        status: str,
        stop_reason: str,
        ended_at: str | None,
        *,
        active_session_key: tuple[str, str] | None = None,
    ) -> bool:
        if self._previous_day is not None and self._previous_day_dirty:
            if not self._flush_previous_day(now_m):
                return False
        committed: dict[str, Any] = {}
        details = _sanitize_meta(self.meta)
        details.pop("obsyc_run_id", None)
        ok = try_upsert_harvest_session(
            _committed=committed,
            _revision_floor=self.committed["revision"] if self.committed else 0,
            _active_session_key=active_session_key,
            kind=self.kind,
            session_id=self.session_id,
            started_at=self.started_at,
            day_key=self.day_key,
            mode=self.mode,
            catches=self.catches,
            purple_catches=self.purple_catches,
            gold_rarity_catches=self.gold_rarity_catches,
            radiant_catches=self.radiant_catches,
            new_catches=self.new_catches,
            duration_secs=max(1, int(round(self._last_hourly_clock - self._start_clock))),
            status=status,
            stop_reason=stop_reason,
            species=self.species,
            species_rarity=self.species_rarity,
            radiant_species=self.radiant_species,
            hourly=self._build_hourly_snapshot(),
            last_catch=self.last_catch,
            meta={"obsyc_run_id": self._run_id, **details},
            app_version=self.app_version,
            ended_at=ended_at,
            root=self.root,
            account_key=self.account_key,
        )
        if ok:
            self._record_commit(committed, now_m, account_key=self.account_key, day_key=self.day_key)
        return ok

    def finish(
        self,
        *,
        status: str = "completed",
        stop_reason: str = "",
        meta: Mapping[str, Any] | None = None,
    ) -> bool:
        if self._finished:
            return False
        if meta:
            self.meta.update(meta)
        ended_iso = self._now_dt().isoformat(timespec="seconds")
        self._finished = self.flush(force=True, status=status, stop_reason=stop_reason, ended_at=ended_iso)
        return self._finished

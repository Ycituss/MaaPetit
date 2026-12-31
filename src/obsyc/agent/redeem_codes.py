"""Online gift-code catalog fetching, caching, expiry parsing, and UID-scoped redemption state.

Registration-free module shared by `claim_tasks.py` and offline tests.
Aligns account keys (`CN:<uid>` / `default`) with `fishing_stats.py` and the Rust desktop client.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
import logging
from pathlib import Path
import re
from typing import Literal
import urllib.request

from obsyc.agent.account_state import account_state_lock, load_account_state, save_account_state
from obsyc.agent.daily.clock import SERVER_TIMEZONE, server_now
from obsyc.agent.file_io import read_json, write_json
from obsyc.agent.fishing_stats import normalize_account_key
from obsyc.agent.runtime_paths import data_directory
from obsyc.agent.zh_text import normalize_zh_ocr
from obsyc.paths import app_root

_LOG = logging.getLogger(__name__)

REDEEM_CODES_API_URL = "https://petiti-planet.holyfox.net/api/codes"
REDEEM_API_TIMEOUT_S = 6.0
REDEEM_API_MAX_BYTES = 512 * 1024
REDEEM_CACHE_SCHEMA_VERSION = 1

RedeemSource = Literal["remote", "cache", "builtin"]
RedeemOutcome = Literal["redeemed", "invalid", "transient"]

REDEEM_NON_TERMINAL_HINTS = (
    "频繁",
    "冷却",
    "网络",
    "服务器",
    "连接",
    "超时",
    "繁忙",
    "重试",
    "稍后再试",
    "稍候再试",
    "系统错误",
    "系统繁忙",
    "系统异常",
    "系统维护",
    "未开启",
    "尚未",
    "暂未",
    "未成功",
    "不成功",
)
REDEEM_ALREADY_OR_SUCCESS_KEYWORDS = (
    "兑换成功",
    "已被使用",
    "已使用",
    "已兑换",
    "已领取",
    "重复兑换",
)
REDEEM_INVALID_OR_EXHAUSTED_KEYWORDS = (
    "已被领完",
    "已领完",
    "已用完",
    "过期",
    "失效",
    "不存在",
    "上限",
    "兑换码错误",
    "格式错误",
    "输入错误",
    "有误",
    "不匹配",
)
REDEEM_DEFINITE_TERMINAL_KEYWORDS = (
    *REDEEM_ALREADY_OR_SUCCESS_KEYWORDS,
    *REDEEM_INVALID_OR_EXHAUSTED_KEYWORDS,
)
REDEEM_FALLBACK_SUCCESS_KEYWORDS = ("成功", "重复")
REDEEM_FALLBACK_INVALID_KEYWORDS = ("无效",)
REDEEM_FALLBACK_TERMINAL_KEYWORDS = (
    *REDEEM_FALLBACK_SUCCESS_KEYWORDS,
    *REDEEM_FALLBACK_INVALID_KEYWORDS,
)


@dataclass(frozen=True)
class RedeemCodeEntry:
    code: str
    reward: str = ""
    all_rewards: str = ""
    expires_at: str = ""


@dataclass(frozen=True)
class RedeemCatalog:
    author: str
    codes: tuple[RedeemCodeEntry, ...]
    source: RedeemSource
    fetched_at: str | None = None


def parse_redeem_codes(raw: str) -> list[str]:
    tokens = re.split(r"[\s,，;；|、]+", str(raw or "").strip())
    seen: set[str] = set()
    codes: list[str] = []
    for tok in tokens:
        code = tok.strip()
        if not code or code in seen:
            continue
        seen.add(code)
        codes.append(code)
    return codes


def classify_redeem_message(msg_text: str) -> RedeemOutcome:
    """Classify an in-game redeem result toast/modal into redeemed, invalid, or transient."""
    text = normalize_zh_ocr(str(msg_text or "").strip())
    if not text:
        return "transient"
    # Explicit transient / maintenance / pre-open notices must never blacklist a code.
    if any(kw in text for kw in ("未开启", "尚未开启", "暂未开启")):
        return "transient"
    if any(kw in text for kw in REDEEM_ALREADY_OR_SUCCESS_KEYWORDS):
        return "redeemed"
    if any(kw in text for kw in REDEEM_INVALID_OR_EXHAUSTED_KEYWORDS):
        return "invalid"
    if any(kw in text for kw in REDEEM_NON_TERMINAL_HINTS):
        return "transient"
    if any(kw in text for kw in REDEEM_FALLBACK_SUCCESS_KEYWORDS):
        return "redeemed"
    if any(kw in text for kw in REDEEM_FALLBACK_INVALID_KEYWORDS):
        return "invalid"
    return "transient"


def is_terminal_redeem_message(msg_text: str) -> bool:
    return classify_redeem_message(msg_text) != "transient"


def parse_expires_at(raw: str | None) -> datetime | None:
    """Parse an API `expires_at` timestamp in UTC+8 server time. Blank means never expires."""
    text = str(raw or "").strip()
    if not text:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y/%m/%d %H:%M:%S", "%Y/%m/%d %H:%M"):
        try:
            return datetime.strptime(text, fmt).replace(tzinfo=SERVER_TIMEZONE)
        except ValueError:
            continue
    for fmt in ("%Y-%m-%d", "%Y/%m/%d"):
        try:
            return datetime.strptime(text, fmt).replace(hour=23, minute=59, second=59, tzinfo=SERVER_TIMEZONE)
        except ValueError:
            continue
    iso_candidate = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
    try:
        parsed = datetime.fromisoformat(iso_candidate)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=SERVER_TIMEZONE)
    return parsed.astimezone(SERVER_TIMEZONE)


def is_code_expired(entry: RedeemCodeEntry, *, now: datetime | None = None) -> bool:
    expires = parse_expires_at(entry.expires_at)
    if expires is None:
        return False
    return server_now(now) > expires


def parse_catalog_payload(payload: object) -> tuple[str, tuple[RedeemCodeEntry, ...]]:
    """Parse either the online API JSON object or a legacy/structured built-in JSON file."""
    author = ""
    raw_codes: object = payload
    if isinstance(payload, dict):
        raw_author = payload.get("author")
        if isinstance(raw_author, str):
            author = raw_author.strip()
        raw_codes = payload.get("codes")

    if not isinstance(raw_codes, list):
        return author, ()

    seen: set[str] = set()
    entries: list[RedeemCodeEntry] = []
    for item in raw_codes:
        if isinstance(item, str):
            code = item.strip()
            reward = ""
            all_rewards = ""
            expires_at = ""
        elif isinstance(item, dict):
            raw_code = item.get("code")
            code = raw_code.strip() if isinstance(raw_code, str) else ""
            raw_reward = item.get("reward")
            reward = raw_reward.strip() if isinstance(raw_reward, str) else ""
            raw_all = item.get("all_rewards")
            all_rewards = raw_all.strip() if isinstance(raw_all, str) else ""
            raw_exp = item.get("expires_at")
            expires_at = raw_exp.strip() if isinstance(raw_exp, str) else ""
        else:
            continue

        if not code or code in seen:
            continue
        seen.add(code)
        entries.append(
            RedeemCodeEntry(
                code=code,
                reward=reward,
                all_rewards=all_rewards,
                expires_at=expires_at,
            )
        )
    return author, tuple(entries)


def redeem_cache_path(root: Path | None = None) -> Path:
    base = Path(root) if root is not None else data_directory(app_root())
    return base / "config" / "redeem_codes_cache.json"


def builtin_redeem_codes_path(root: Path | None = None) -> Path:
    base = Path(root) if root is not None else app_root()
    return base / "resource" / "data" / "redeem_codes.json"


def _serialize_cache(author: str, codes: tuple[RedeemCodeEntry, ...], fetched_at: str) -> dict[str, object]:
    return {
        "schema_version": REDEEM_CACHE_SCHEMA_VERSION,
        "source_url": REDEEM_CODES_API_URL,
        "author": author,
        "fetched_at": fetched_at,
        "codes": [
            {
                "code": entry.code,
                "reward": entry.reward,
                "all_rewards": entry.all_rewards,
                "expires_at": entry.expires_at,
            }
            for entry in codes
        ],
    }


def fetch_remote_redeem_catalog(
    *,
    url: str = REDEEM_CODES_API_URL,
    timeout: float = REDEEM_API_TIMEOUT_S,
    root: Path | None = None,
) -> RedeemCatalog | None:
    """Fetch latest redeem codes from the online API and refresh the local cache on success."""
    req = urllib.request.Request(
        url,
        headers={
            "Accept": "application/json",
            "User-Agent": "Obsyc/redeem-codes",
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = getattr(resp, "status", 200)
            if status != 200:
                return None
            raw = resp.read(REDEEM_API_MAX_BYTES + 1)
            if len(raw) > REDEEM_API_MAX_BYTES:
                return None
        payload: object = json.loads(raw.decode("utf-8-sig"))
    except Exception:
        return None

    author, entries = parse_catalog_payload(payload)
    if not entries:
        return None

    fetched_at = server_now().isoformat(timespec="seconds")
    cache_path = redeem_cache_path(root)
    try:
        write_json(cache_path, _serialize_cache(author, entries, fetched_at))
    except Exception as exc:
        _LOG.debug("Failed to write redeem code cache to %s: %s", cache_path, exc)
    return RedeemCatalog(author=author, codes=entries, source="remote", fetched_at=fetched_at)


def load_cached_redeem_catalog(*, root: Path | None = None) -> RedeemCatalog | None:
    data: object = read_json(redeem_cache_path(root), default=None)
    if not isinstance(data, dict):
        return None
    author, entries = parse_catalog_payload(data)
    if not entries:
        return None
    raw_fetched = data.get("fetched_at")
    fetched_at = raw_fetched.strip() if isinstance(raw_fetched, str) and raw_fetched.strip() else None
    return RedeemCatalog(author=author, codes=entries, source="cache", fetched_at=fetched_at)


def load_bundled_redeem_catalog(*, root: Path | None = None) -> RedeemCatalog:
    data: object = read_json(builtin_redeem_codes_path(root), default=None)
    author, entries = parse_catalog_payload(data)
    fetched_at: str | None = None
    if isinstance(data, dict):
        raw_updated = data.get("updated_at")
        if isinstance(raw_updated, str) and raw_updated.strip():
            fetched_at = raw_updated.strip()
    return RedeemCatalog(author=author, codes=entries, source="builtin", fetched_at=fetched_at)


def load_redeem_catalog(
    *,
    allow_remote: bool = True,
    url: str = REDEEM_CODES_API_URL,
    timeout: float = REDEEM_API_TIMEOUT_S,
    root: Path | None = None,
) -> RedeemCatalog:
    """Resolve redeem catalog: online API -> local cache -> bundled offline fallback."""
    if allow_remote:
        remote = fetch_remote_redeem_catalog(url=url, timeout=timeout, root=root)
        if remote is not None:
            return remote
    cached = load_cached_redeem_catalog(root=root)
    if cached is not None:
        return cached
    return load_bundled_redeem_catalog(root=root)


def load_active_redeem_codes(
    *,
    allow_remote: bool = True,
    now: datetime | None = None,
    root: Path | None = None,
) -> tuple[list[str], RedeemCatalog, int]:
    """Return `(active_codes, catalog, expired_count)` filtering out already-expired codes."""
    catalog = load_redeem_catalog(allow_remote=allow_remote, root=root)
    active: list[str] = []
    expired_count = 0
    for entry in catalog.codes:
        if is_code_expired(entry, now=now):
            expired_count += 1
            continue
        active.append(entry.code)
    return active, catalog, expired_count


def _extract_done_from_bucket(bucket: object) -> set[str]:
    done: set[str] = set()
    if not isinstance(bucket, dict):
        return done
    raw_list = bucket.get("redeemed_codes")
    if isinstance(raw_list, list):
        for item in raw_list:
            text = str(item).strip()
            if text:
                done.add(text)
    raw_records = bucket.get("redeemed_records")
    if isinstance(raw_records, dict):
        for code in raw_records.keys():
            text = str(code).strip()
            if text:
                done.add(text)
    return done


def _resolve_target_account_key(state: dict[str, object], account_key: str | None) -> str:
    if account_key is not None:
        return normalize_account_key(account_key)
    raw_current = state.get("current_uid")
    if isinstance(raw_current, str) and raw_current.strip():
        return normalize_account_key(raw_current)
    return "default"


def _ensure_accounts_map(state: dict[str, object]) -> dict[str, object]:
    raw_accounts = state.get("accounts")
    if isinstance(raw_accounts, dict):
        accounts: dict[str, object] = {str(k): v for k, v in raw_accounts.items()}
    else:
        accounts = {}
    state["accounts"] = accounts
    return accounts


def _move_daily_progress(legacy: dict[str, object], current: dict[str, object]) -> None:
    """Daily progress follows current_uid, which both Python writers switch to the CN key."""
    days = legacy.get("daily_progress")
    target = current.get("daily_progress", {})
    if not isinstance(days, dict) or not isinstance(target, dict):
        return
    merged: dict[str, object] = {str(k): v for k, v in days.items()}
    for key, modules in target.items():
        day = str(key)
        if day in merged:
            previous = merged[day]
            if not isinstance(previous, dict) or not isinstance(modules, dict):
                return  # Leave both journals intact if we cannot reconcile their shape.
            modules = {**previous, **modules}
        merged[day] = modules
    current["daily_progress"] = merged
    del legacy["daily_progress"]


def _ensure_normalized_bucket(accounts: dict[str, object], normalized_key: str) -> dict[str, object]:
    raw_bucket = accounts.get(normalized_key)
    bucket: dict[str, object] = (
        {str(k): v for k, v in raw_bucket.items()} if isinstance(raw_bucket, dict) else {}
    )
    # Merge any legacy bare-digit UID bucket (e.g. "123456789") into "CN:123456789".
    if normalized_key.startswith("CN:"):
        bare_uid = normalized_key[3:]
        legacy_bucket = accounts.get(bare_uid)
        if isinstance(legacy_bucket, dict):
            existing_codes: list[str] = []
            raw_done = bucket.get("redeemed_codes")
            if isinstance(raw_done, list):
                for item in raw_done:
                    s = str(item).strip()
                    if s and s not in existing_codes:
                        existing_codes.append(s)
            for code in sorted(_extract_done_from_bucket(legacy_bucket)):
                if code not in existing_codes:
                    existing_codes.append(code)
            if existing_codes:
                bucket["redeemed_codes"] = existing_codes
            legacy_records = legacy_bucket.get("redeemed_records")
            if isinstance(legacy_records, dict):
                raw_records = bucket.get("redeemed_records")
                records: dict[str, object] = (
                    {str(k): v for k, v in raw_records.items()} if isinstance(raw_records, dict) else {}
                )
                for k, v in legacy_records.items():
                    ks = str(k).strip()
                    if ks and ks not in records:
                        records[ks] = v
                bucket["redeemed_records"] = records
            # Footprints and other journals still read the bare UID. Only remove migrated data.
            remaining = {
                str(k): v for k, v in legacy_bucket.items()
                if k not in ("redeemed_codes", "redeemed_records", "redeem_updated_at")
            }
            _move_daily_progress(remaining, bucket)
            if "redeem_updated_at" in legacy_bucket:
                bucket.setdefault("redeem_updated_at", legacy_bucket.get("redeem_updated_at"))
            if remaining:
                accounts[bare_uid] = remaining
            else:
                del accounts[bare_uid]
    accounts[normalized_key] = bucket
    return bucket


def set_active_account_key(account_key: str, *, root: Path | None = None) -> str:
    """Persist a detected `CN:<uid>` as active in `account_state.json` without losing history."""
    normalized = normalize_account_key(account_key)
    if not normalized.startswith("CN:"):
        return normalized
    with account_state_lock(root):
        state = load_account_state(root)
        accounts = _ensure_accounts_map(state)
        bucket = _ensure_normalized_bucket(accounts, normalized)
        state["current_uid"] = normalized
        bucket["last_seen_at"] = server_now().isoformat(timespec="seconds")
        save_account_state(state, root)
    return normalized


def load_done_redeem_codes(
    account_key: str | None = None,
    *,
    root: Path | None = None,
) -> set[str]:
    """Return codes already recorded as terminal for `account_key` (`CN:<uid>` or `default`)."""
    state = load_account_state(root)
    target = _resolve_target_account_key(state, account_key)
    raw_accounts = state.get("accounts")
    if not isinstance(raw_accounts, dict):
        return set()
    done = _extract_done_from_bucket(raw_accounts.get(target))
    if target.startswith("CN:"):
        done |= _extract_done_from_bucket(raw_accounts.get(target[3:]))
    return done


def record_redeem_code_outcome(
    code: str,
    *,
    account_key: str | None = None,
    status: Literal["redeemed", "invalid"] = "redeemed",
    message: str = "",
    root: Path | None = None,
) -> None:
    """Record a terminal redeem outcome under the target account bucket atomically."""
    clean_code = str(code or "").strip()
    if not clean_code:
        return
    now_iso = server_now().isoformat(timespec="seconds")
    with account_state_lock(root):
        state = load_account_state(root)
        target = _resolve_target_account_key(state, account_key)
        if target.startswith("CN:"):
            state["current_uid"] = target
        accounts = _ensure_accounts_map(state)
        bucket = _ensure_normalized_bucket(accounts, target)

        raw_done = bucket.get("redeemed_codes")
        done_list: list[str] = []
        if isinstance(raw_done, list):
            for item in raw_done:
                text = str(item).strip()
                if text and text not in done_list:
                    done_list.append(text)
        if clean_code not in done_list:
            done_list.append(clean_code)
        bucket["redeemed_codes"] = done_list

        raw_records = bucket.get("redeemed_records")
        records: dict[str, object] = (
            {str(k): v for k, v in raw_records.items()} if isinstance(raw_records, dict) else {}
        )
        records[clean_code] = {
            "status": status,
            "message": str(message or "").strip()[:120],
            "updated_at": now_iso,
        }
        bucket["redeemed_records"] = records
        bucket["redeem_updated_at"] = now_iso
        save_account_state(state, root)

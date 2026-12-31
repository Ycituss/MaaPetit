"""Lightweight, PII-free structured JSON telemetry for Obsyc tasks & modules.

Registration-free module safe to import from task actions, resident assist, and
navigation helpers. Strictly requires user opt-in (`PI_OBSYC_USAGE_TELEMETRY=1`,
falling back to legacy `PI_OBSYC_COASTAL_SAMPLES=1` when unset), release build
(`PI_OBSYC_DEV_MODE!=1`), and a valid HTTPS diagnostics endpoint (derived
automatically from `PI_OBSYC_TELEMETRY_URL` or `PI_OBSYC_COASTAL_UPLOAD_URL`).
Never collects UIDs, account names, file paths, or chat text, and silently ignores
any network errors.
"""
from __future__ import annotations

from obsyc.agent.runtime_paths import data_directory

from collections import deque
from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
import ctypes
import datetime
import enum
import json
import os
from pathlib import Path
import re
import sys
import threading
from typing import Final, Literal
import urllib.request

from obsyc.agent.coastal_samples import (
    _InfoController,
    _QUOTA_FILE as _SAMPLE_QUOTA_FILE,
    collect_environment_metadata,
)
from obsyc.agent.daily_quota import DailyQuotaStore, current_app_version
from obsyc.paths import app_root

ROOT = app_root()
_TELEMETRY_QUOTA_FILE = data_directory(ROOT) / "config" / "telemetry_quota.json"
_MAX_VERSION_LEN = 24
_TELEMETRY_QUOTA = DailyQuotaStore(max_version_len=_MAX_VERSION_LEN, once_flag_key="env_sent")
DAILY_EVENT_LIMIT = 40


class _FallbackSentinel(enum.Enum):
    USE_DEFAULT = enum.auto()


_DEFAULT_FALLBACK_CLIENT_ID_PATH: Final = _FallbackSentinel.USE_DEFAULT
UPLOAD_TIMEOUT_SEC = 6.0
MAX_EVENT_BYTES = 4096
MAX_DICT_KEYS = 64

ALLOWED_KINDS = frozenset(
    {
        "task_summary",
        "env_profile",
        "rhythm_session",
        "navigate_route",
        "daily_summary",  # legacy DailyRoutineAction; kept for schema compatibility
        "assist_summary",
    }
)

_TASK_METRICS: ContextVar[dict[str, object] | None] = ContextVar("obsyc_task_metrics", default=None)

_PERF_LOCK = threading.Lock()
_CAPTURE_MS: deque[float] = deque(maxlen=64)
_OCR_MS: deque[float] = deque(maxlen=64)
_LAST_FRAME_WH: tuple[int, int] | None = None
_ENV_SENT_DAY: str | None = None
_ENV_SENT_VERSION: str | None = None


def resolve_telemetry_url() -> str:
    explicit = os.environ.get("PI_OBSYC_TELEMETRY_URL", "").strip()
    if explicit.startswith("https://"):
        return explicit
    coastal_url = os.environ.get("PI_OBSYC_COASTAL_UPLOAD_URL", "").strip()
    if coastal_url.startswith("https://"):
        if coastal_url.endswith("/coastal-samples/upload"):
            return coastal_url[: -len("/coastal-samples/upload")] + "/telemetry/events"
        if "/coastal-samples" in coastal_url:
            return coastal_url.split("/coastal-samples", 1)[0] + "/telemetry/events"
    return ""


def telemetry_enabled() -> bool:
    dev_env = os.environ.get("PI_OBSYC_DEV_MODE", "0").strip()
    if dev_env == "1" or not resolve_telemetry_url():
        return False
    usage_raw = os.environ.get("PI_OBSYC_USAGE_TELEMETRY")
    if usage_raw is not None and usage_raw.strip() != "":
        return usage_raw.strip() == "1"
    # Backward compatibility with older MXU hosts that only inject PI_OBSYC_COASTAL_SAMPLES.
    return os.environ.get("PI_OBSYC_COASTAL_SAMPLES", "0").strip() == "1"


_WIN_DRIVE_PATH_RE = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:[\\/]")
_POSIX_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_.:/-])(?:/(?:Users|home|root|var|tmp|mnt|Volumes)/|~/)"
)


def _looks_like_path(text: str) -> bool:
    return (
        "\\\\" in text
        or "file://" in text.lower()
        or bool(_WIN_DRIVE_PATH_RE.search(text))
        or bool(_POSIX_PATH_RE.search(text))
    )


def _sanitize_str(text: str) -> str:
    cleaned = text.strip()
    if not cleaned:
        return ""
    # Check path patterns before truncating so long paths cannot bypass redaction.
    if _looks_like_path(cleaned):
        return "<redacted>"
    return cleaned[:64]


def _sanitize_value(value, *, depth: int = 0):
    if depth > 3 or value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            return None
        return round(value, 3)
    if isinstance(value, os.PathLike):
        return "<redacted>"
    if isinstance(value, str):
        return _sanitize_str(value)
    if isinstance(value, (list, tuple)):
        return [_sanitize_value(v, depth=depth + 1) for v in list(value)[:20]]
    if isinstance(value, Mapping):
        out: dict[str, object] = {}
        for k, v in list(value.items())[:MAX_DICT_KEYS]:
            ks = str(k).strip()[:40]
            if not ks:
                continue
            sv = _sanitize_value(v, depth=depth + 1)
            if sv is not None:
                out[ks] = sv
        return out
    return _sanitize_str(str(value))


def _classify_aspect(w: int, h: int) -> str:
    if w <= 0 or h <= 0:
        return "unknown"
    ratio = float(w) / float(h)
    if abs(ratio - 16.0 / 9.0) <= 0.06:
        return "16:9"
    if abs(ratio - 16.0 / 10.0) <= 0.06:
        return "16:10"
    if abs(ratio - 4.0 / 3.0) <= 0.06:
        return "4:3"
    if ratio >= 2.15:
        return "21:9+"
    return f"{ratio:.2f}:1"


def _read_display_metrics() -> dict[str, object]:
    if os.name != "nt":
        return {}
    out: dict[str, object] = {}
    try:
        user32 = ctypes.windll.user32
        monitors = int(user32.GetSystemMetrics(80))  # SM_CMONITORS
        if monitors > 0:
            out["monitors"] = monitors
        if hasattr(user32, "GetDpiForSystem"):
            dpi = int(user32.GetDpiForSystem())
            if dpi > 0:
                out["dpi_scale"] = round(dpi / 96.0, 2)
    except Exception:
        pass
    return out


def record_perf_sample(kind: str, elapsed_ms: float, frame_wh: tuple[int, int] | None = None) -> None:
    """Record a single capture or OCR timing sample in a bounded ring buffer."""
    global _LAST_FRAME_WH
    if elapsed_ms < 0.0 or elapsed_ms > 30000.0:
        return
    with _PERF_LOCK:
        if kind == "capture":
            _CAPTURE_MS.append(float(elapsed_ms))
        elif kind == "ocr":
            _OCR_MS.append(float(elapsed_ms))
        if frame_wh is not None and frame_wh[0] > 0 and frame_wh[1] > 0:
            _LAST_FRAME_WH = (int(frame_wh[0]), int(frame_wh[1]))


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * pct))))
    return round(ordered[idx], 1)


def get_perf_summary() -> dict[str, object]:
    with _PERF_LOCK:
        caps = list(_CAPTURE_MS)
        ocrs = list(_OCR_MS)
        fwh = _LAST_FRAME_WH
    out: dict[str, object] = {}
    if fwh is not None:
        out["frame_wh"] = [fwh[0], fwh[1]]
        out["aspect"] = _classify_aspect(fwh[0], fwh[1])
    if caps:
        out["capture_ms_p50"] = _percentile(caps, 0.50)
        out["capture_ms_p95"] = _percentile(caps, 0.95)
        out["capture_n"] = len(caps)
    if ocrs:
        out["ocr_ms_p50"] = _percentile(ocrs, 0.50)
        out["ocr_n"] = len(ocrs)
    return out


@contextmanager
def telemetry_scope():
    """Bind a per-action metric bag for `record_task_metrics` inside `@agent_action`."""
    bag: dict[str, object] = {}
    token = _TASK_METRICS.set(bag)
    try:
        yield bag
    finally:
        _TASK_METRICS.reset(token)


def record_task_metrics(**kwargs) -> None:
    """Attach domain-specific counters to the active action's `task_summary`."""
    bag = _TASK_METRICS.get()
    if bag is None:
        return
    for k, v in kwargs.items():
        if v is not None:
            bag[str(k)] = v


def _post_event(url: str, body: bytes, version: str, client_id: str) -> None:
    try:
        req = urllib.request.Request(
            url,
            data=body,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "X-Telemetry-Version": version[:_MAX_VERSION_LEN],
                "X-Telemetry-Client": client_id[:12],
                "User-Agent": f"Obsyc/{version or '0.0.0'}",
            },
        )
        with urllib.request.urlopen(req, timeout=UPLOAD_TIMEOUT_SEC) as resp:
            resp.read(128)
    except Exception:
        return


def emit_event(
    kind: str,
    data: Mapping[str, object],
    *,
    quota_path: Path = _TELEMETRY_QUOTA_FILE,
    fallback_client_id_path: Path | None | Literal[_FallbackSentinel.USE_DEFAULT] = _DEFAULT_FALLBACK_CLIENT_ID_PATH,
) -> bool:
    """Queue a single sanitized JSON telemetry event in a background daemon thread."""
    if kind not in ALLOWED_KINDS or not telemetry_enabled():
        return False
    url = resolve_telemetry_url()
    raw_version = current_app_version(max_len=_MAX_VERSION_LEN)
    version = raw_version or "0.0.0"
    resolved_fallback = (
        _SAMPLE_QUOTA_FILE
        if fallback_client_id_path is _DEFAULT_FALLBACK_CLIENT_ID_PATH
        else fallback_client_id_path
    )
    client_id = _TELEMETRY_QUOTA.reserve(
        quota_path,
        version=raw_version,
        limit=DAILY_EVENT_LIMIT,
        mark_once=(kind == "env_profile"),
        fallback_client_id_path=resolved_fallback,
    )
    if client_id is None:
        return False

    clean_data = _sanitize_value(data) or {}
    envelope = {
        "kind": kind,
        "version": version[:_MAX_VERSION_LEN],
        "client": client_id,
        "data": clean_data,
    }
    try:
        encoded = json.dumps(envelope, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    except Exception:
        return False
    if not encoded or len(encoded) > MAX_EVENT_BYTES:
        return False

    thread = threading.Thread(
        target=_post_event,
        args=(url, encoded, version, client_id),
        name="obsyc-telemetry",
        daemon=True,
    )
    thread.start()
    return True


def emit_env_profile_once(
    *,
    quota_path: Path = _TELEMETRY_QUOTA_FILE,
    controller: _InfoController | None = None,
    fallback_client_id_path: Path | None | Literal[_FallbackSentinel.USE_DEFAULT] = _DEFAULT_FALLBACK_CLIENT_ID_PATH,
) -> bool:
    """Emit at most one anonymous environment + performance profile per day (and per app version)."""
    global _ENV_SENT_DAY, _ENV_SENT_VERSION
    if not telemetry_enabled():
        return False
    today = datetime.date.today().isoformat()
    cur_ver = current_app_version(max_len=_MAX_VERSION_LEN)
    if _ENV_SENT_DAY == today and (not cur_ver or _ENV_SENT_VERSION == cur_ver):
        return False
    _ENV_SENT_DAY = today
    _ENV_SENT_VERSION = cur_ver

    env_meta = collect_environment_metadata(controller=controller)
    perf = get_perf_summary()
    disp = _read_display_metrics()
    os_name = "windows" if os.name == "nt" else ("macos" if sys.platform == "darwin" else "linux")
    os_major: str | None = None
    if os.name == "nt":
        try:
            winver = sys.getwindowsversion()
            os_major = "win11" if (winver.major >= 10 and winver.build >= 22000) else f"win{winver.major}"
        except Exception:
            os_major = None
    try:
        from obsyc.agent.ort_ctypes import current_ort_provider

        ort_provider = current_ort_provider()
    except Exception:
        ort_provider = "unknown"
    payload: dict[str, object] = {
        "hour": int(datetime.datetime.now().hour),
        "os": os_name,
        "ort_provider": ort_provider,
        **disp,
        **perf,
    }
    if os_major:
        payload["os_major"] = os_major
    cpu_cores = os.cpu_count()
    if isinstance(cpu_cores, int) and cpu_cores > 0:
        payload["cpu_cores"] = cpu_cores
    if "hdr" in env_meta:
        payload["hdr"] = bool(env_meta["hdr"])
    if "hdr_tonemap" in env_meta:
        payload["hdr_tonemap"] = bool(env_meta["hdr_tonemap"])
    if "gfx" in env_meta:
        payload["gfx"] = env_meta["gfx"]
        res = env_meta["gfx"].get("res") if isinstance(env_meta["gfx"], dict) else None
        if "aspect" not in payload and isinstance(res, list) and len(res) == 2:
            payload["aspect"] = _classify_aspect(int(res[0]), int(res[1]))
    return emit_event(
        "env_profile",
        payload,
        quota_path=quota_path,
        fallback_client_id_path=fallback_client_id_path,
    )

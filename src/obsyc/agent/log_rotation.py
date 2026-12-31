"""Safe in-process rotation for long-running Agent `debug/agent/obsycfw.log` files.

On Windows, ObsycFramework keeps an open file handle to `obsycfw.log` for the lifetime of the
Agent process. Long-running tasks (such as overnight fishing or resident assist) can grow a
single `obsycfw.log` to hundreds of MB or gigabytes without ever releasing the handle so the
host cleanup pass cannot reclaim it.

Toggling `Tasker.set_log_dir` to a brief staging directory releases the handle so the active
log can be atomically renamed to `obsycfw.bak.<timestamp>.log`, then restored to the original
directory for a fresh `obsycfw.log`. Once rotated, the desktop client's budget trimmer can
reclaim older `.bak` files cleanly.
"""
from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from pathlib import Path
import shutil
import threading
import time

DEFAULT_AGENT_LOG_ROTATE_BYTES = 40 * 1024 * 1024
DEFAULT_CHECK_INTERVAL_SECS = 60.0
_STAGING_DIR_NAME = ".rotate_staging"


def _is_obsycfw_log_filename(name: str) -> bool:
    lower = name.lower()
    return lower.startswith("obsycfw") and lower.endswith(".log")


def _rescue_non_obsycfw_entries(staging_dir: Path, log_dir: Path) -> None:
    try:
        entries = list(staging_dir.iterdir())
    except OSError:
        return
    for src in entries:
        if src.is_file() and _is_obsycfw_log_filename(src.name):
            continue
        dst = log_dir / src.name
        try:
            if src.is_dir() and dst.is_dir():
                _rescue_non_obsycfw_entries(src, dst)
                src.rmdir()
            elif not dst.exists():
                src.rename(dst)
        except OSError:
            continue


def _next_backup_path(log_dir: Path, now_dt: datetime) -> Path:
    stamp = now_dt.strftime("%Y.%m.%d-%H.%M.%S.") + f"{now_dt.microsecond // 1000:03d}"
    primary = log_dir / f"obsycfw.bak.{stamp}.log"
    if not primary.exists():
        return primary
    for seq in range(1, 100):
        candidate = log_dir / f"obsycfw.bak.{stamp}.{seq}.log"
        if not candidate.exists():
            return candidate
    return primary


class AgentLogRotator:
    def __init__(
        self,
        log_dir: Path,
        set_log_dir: Callable[[str], object],
        *,
        max_bytes: int = DEFAULT_AGENT_LOG_ROTATE_BYTES,
        check_interval_secs: float = DEFAULT_CHECK_INTERVAL_SECS,
        clock: Callable[[], float] = time.monotonic,
        now_factory: Callable[[], datetime] = datetime.now,
    ) -> None:
        self.log_dir = Path(log_dir)
        self._set_log_dir = set_log_dir
        self.max_bytes = max(1, int(max_bytes))
        self.check_interval_secs = max(0.0, float(check_interval_secs))
        self._clock = clock
        self._now_factory = now_factory
        self._lock = threading.Lock()
        self._last_checked_at: float | None = None

    def maybe_rotate(self, *, force_check: bool = False) -> bool:
        now = self._clock()
        if (
            not force_check
            and self._last_checked_at is not None
            and now - self._last_checked_at < self.check_interval_secs
        ):
            return False

        if not self._lock.acquire(blocking=False):
            return False
        try:
            now = self._clock()
            if (
                not force_check
                and self._last_checked_at is not None
                and now - self._last_checked_at < self.check_interval_secs
            ):
                return False
            self._last_checked_at = now
            return self._rotate_if_oversized()
        finally:
            self._lock.release()

    def _rotate_if_oversized(self) -> bool:
        active_log = self.log_dir / "obsycfw.log"
        try:
            stat = active_log.stat()
        except OSError:
            return False
        if stat.st_size < self.max_bytes:
            return False

        staging_dir = self.log_dir / _STAGING_DIR_NAME
        try:
            staging_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            return False

        switched = False
        rotated = False
        try:
            if self._set_log_dir(str(staging_dir)) is False:
                return False
            switched = True
            backup_path = _next_backup_path(self.log_dir, self._now_factory())
            try:
                active_log.rename(backup_path)
                rotated = True
            except OSError:
                rotated = False
        except Exception:
            return False
        finally:
            if switched:
                restored = False
                try:
                    restored = self._set_log_dir(str(self.log_dir)) is not False
                except Exception:
                    restored = False
                if restored:
                    _rescue_non_obsycfw_entries(staging_dir, self.log_dir)
                    shutil.rmtree(staging_dir, ignore_errors=True)
            else:
                shutil.rmtree(staging_dir, ignore_errors=True)
        return rotated


_ROTATOR: AgentLogRotator | None = None


def configure_agent_log_rotation(
    log_dir: Path,
    set_log_dir: Callable[[str], object],
    *,
    max_bytes: int = DEFAULT_AGENT_LOG_ROTATE_BYTES,
    check_interval_secs: float = DEFAULT_CHECK_INTERVAL_SECS,
) -> AgentLogRotator:
    global _ROTATOR
    _ROTATOR = AgentLogRotator(
        log_dir,
        set_log_dir,
        max_bytes=max_bytes,
        check_interval_secs=check_interval_secs,
    )
    return _ROTATOR


def maybe_rotate_agent_log() -> bool:
    rotator = _ROTATOR
    if rotator is None:
        return False
    return rotator.maybe_rotate()

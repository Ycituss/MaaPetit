"""One rolling, UID-masked frame per run, including for abrupt client exits."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
import re
import time

import cv2

from obsyc.agent.diagnostics import save_image
from obsyc.agent.img_types import Frame
from obsyc.agent.task_control import active_session


_MAX_IMAGES = 12
_MAX_BYTES = 5 * 1024 * 1024
_IMAGE_NAME = re.compile(r"[0-9]{8}-[0-9]{6}-[0-9]{6}\.jpg")


def _trim_frames(current: Path) -> None:
    """Keep this run and the newest earlier exit frames. Ignore unrelated files."""
    try:
        remaining = _MAX_BYTES - current.stat().st_size
        images = sorted(
            (p for p in current.parent.iterdir() if p != current and _IMAGE_NAME.fullmatch(p.name)),
            reverse=True,
        )
    except OSError:
        return
    slots = _MAX_IMAGES - 1
    for path in images:
        try:
            if path.is_symlink() or not path.is_file():
                continue
            size = path.stat().st_size
            if slots and size <= remaining:
                remaining -= size
                slots -= 1
            else:
                path.unlink()
        except OSError:
            continue


class ExitFrame:
    def __init__(self, directory: Path) -> None:
        self.path = directory / f"{datetime.now():%Y%m%d-%H%M%S-%f}.jpg"
        self.started = time.monotonic()
        self._last: Frame | None = None
        self._observed = self.started
        self._saved: float | None = None
        self._dirty = False
        self._next_save = self.started
        self.error = ""

    def observe(self, frame: Frame) -> bool:
        """Signal when the run summary should reference the new checkpoint."""
        # Keep only a reference to the latest normalized game frame. Never
        # capture the desktop or request a new frame after a stop/focus loss.
        self._last = frame
        self._dirty = True
        self._observed = time.monotonic()
        if self._observed >= self._next_save:
            self._next_save = self._observed + 5.0
            self._save()
            return True
        return False

    def _save(self) -> None:
        if self._last is None:
            return
        try:
            save_image(self.path, self._last, full_frame=True)
        except (OSError, ValueError, KeyError, TypeError, cv2.error) as exc:
            self.error = type(exc).__name__
        else:
            if self._saved is None:
                _trim_frames(self.path)
            self._saved = self._observed
            self._dirty = False
            self.error = ""

    def finish(self) -> str:
        # Shared helpers (eating, switching tools, dialogues) also capture
        # via Runtime. Prefer that evidence only if it belongs to this run.
        session = active_session()
        if session is not None:
            evidence = session.evidence
            if evidence.frame_at is not None and evidence.frame_at > self._observed and evidence.frame is not None:
                self._last = evidence.frame
                self._observed = evidence.frame_at
                self._dirty = True
        if self._last is None:
            return "退出前没有有效游戏帧。"
        # Different frames may share the same Windows monotonic clock tick.
        if self._dirty:
            self._save()
        self._last = None
        if self.error:
            fallback = f"保留最近一次截图 {self.path.name}。" if self._saved is not None else ""
            return f"保存退出帧失败（{self.error}）。{fallback}"
        _trim_frames(self.path)
        return f"退出帧已保存到 debug/beachcombing/{self.path.name}。"

    def summary(self) -> dict[str, object]:
        return {
            "screenshot": self.path.name if self._saved is not None else None,
            "screenshot_age_ms": round((time.monotonic() - self._saved) * 1000) if self._saved is not None else None,
            "screenshot_error": self.error or None,
        }

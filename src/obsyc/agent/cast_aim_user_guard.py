"""Detect a user moving the mouse while automatic cast calibration is running.

Calibration deliberately sends relative mouse input itself.  On Windows the
last-input timestamp changes for both real and synthetic input, so the guard is
armed only after the calibration's left button is held and short windows around
its own moves are ignored.  Any other input change means a person interfered;
the caller then throws the partial measurement away and uses the built-in
default table.  On other platforms the guard is a no-op.
"""
from __future__ import annotations

import ctypes
import os
import threading
import time
from typing import Any

_OWN_INPUT_GRACE_S = 0.05
_POLL_INTERVAL_S = 0.004


if os.name == "nt":
    from ctypes import wintypes

    class _LASTINPUTINFO(ctypes.Structure):
        _fields_ = [("cbSize", wintypes.UINT), ("dwTime", wintypes.DWORD)]

    def _last_input_tick() -> int | None:
        try:
            user32 = ctypes.WinDLL("user32", use_last_error=True)
            user32.GetLastInputInfo.argtypes = [ctypes.POINTER(_LASTINPUTINFO)]
            user32.GetLastInputInfo.restype = wintypes.BOOL
            info = _LASTINPUTINFO()
            info.cbSize = ctypes.sizeof(info)
            if not user32.GetLastInputInfo(ctypes.byref(info)):
                return None
            return int(info.dwTime)
        except (OSError, AttributeError, ValueError):
            return None
else:

    def _last_input_tick() -> int | None:
        return None


class CastAimUserInputGuard:
    """Background last-input monitor plus a small own-input suppression window."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._armed = False
        self._interfered = False
        self._own_until = 0.0
        self._seen_tick: int | None = None
        self._stop = False
        self._thread: threading.Thread | None = None
        if _last_input_tick() is not None:
            self._thread = threading.Thread(target=self._run, name="cast-aim-user-input", daemon=True)
            self._thread.start()

    def _run(self) -> None:
        while not self._stop:
            tick = _last_input_tick()
            now = time.monotonic()
            with self._lock:
                if tick is not None:
                    if self._seen_tick is None or not self._armed or now < self._own_until:
                        self._seen_tick = tick
                    elif tick != self._seen_tick:
                        self._interfered = True
                        self._seen_tick = tick
            time.sleep(_POLL_INTERVAL_S)

    def arm(self) -> None:
        with self._lock:
            self._armed = True
            self._interfered = False
            self._own_until = time.monotonic() + _OWN_INPUT_GRACE_S
            self._seen_tick = _last_input_tick()

    def begin_own_input(self) -> None:
        with self._lock:
            if not self._armed:
                self._armed = True
                self._seen_tick = _last_input_tick()
            self._own_until = time.monotonic() + _OWN_INPUT_GRACE_S

    def end_own_input(self) -> None:
        with self._lock:
            self._own_until = max(self._own_until, time.monotonic() + _OWN_INPUT_GRACE_S)

    def disarm(self) -> None:
        """Stop judging interference before the calibration's own LMB release."""
        with self._lock:
            self._armed = False

    @property
    def interfered(self) -> bool:
        with self._lock:
            return self._interfered

    def close(self) -> None:
        self._stop = True
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=0.25)


def guarded_relative_move(
    guard: CastAimUserInputGuard,
    relative_camera: Any,
    controller: object,
    dx: int,
    dy: int,
    *,
    humanize: bool | None = False,
) -> bool:
    guard.begin_own_input()
    try:
        return bool(relative_camera(controller, dx, dy, humanize=humanize))
    finally:
        guard.end_own_input()

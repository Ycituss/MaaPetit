"""Native WH_MOUSE_LL mouse-guard client, user-activity yielding, and movement-replay restore.

Adapted from ObsycNikki's seamless background touch architecture and enhanced with
borrowed-window physical movement accumulation:
- Never steals OS foreground focus.
- Yields politely when the user is holding a mouse button or actively sweeping the cursor.
- Arms the native Rust `WH_MOUSE_LL` guard (via shared memory) during cursor borrow so user
  hand motion/clicks never deflect the target click or accidentally trigger foreground apps.
- Accumulates physical user mouse deltas `(accum_dx, accum_dy)` while borrowed and applies
  them atomically upon cursor restoration (`saved + delta`, clamped to the virtual desktop).
"""
from __future__ import annotations

import atexit
from contextlib import contextmanager, nullcontext
import ctypes
from ctypes import wintypes
from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
import threading
import time as wall_time
from typing import Literal
import uuid


_CAPABILITY_MARKER = b"OBSYC_MOUSE_GUARD_NATIVE_V1\0"
_SHM_MAGIC = 0x4D50_4D47  # "MPMG"
_SHM_VERSION = 1

_CMD_DISARM = 0
_CMD_ARM = 1
_CMD_RENEW = 2
_CMD_SHUTDOWN = 3

_STATE_ARMED = 1
_STATE_DEFERRED_BUTTON_DOWN = 2

_DEFAULT_LEASE_MS = 450
_DEFAULT_MOVE_YIELD_S = 0.35
_DEFAULT_BUTTON_YIELD_S = 1.50
_USER_IDLE_THRESHOLD_MS = 150
_STILL_SAMPLES_REQUIRED = 3

_PAGE_READWRITE = 0x04
_FILE_MAP_ALL_ACCESS = 0x000F_001F
_EVENT_MODIFY_STATE = 0x0002
_SYNCHRONIZE = 0x0010_0000
_WAIT_OBJECT_0 = 0x0000_0000
_CREATE_NO_WINDOW = 0x0800_0000
_INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
_MOUSE_VKS = (0x01, 0x02, 0x04, 0x05, 0x06)  # L, R, M, X1, X2
_MODIFIER_VKS = (0x10, 0x11, 0x12, 0x5B, 0x5C)  # Shift, Ctrl, Alt, LWin, RWin
_FOCUS_IDLE_SELF_MS = 400
_FOCUS_IDLE_OTHER_MS = 1000
_FOCUS_IDLE_MAX_WAIT_S = 8.0

_SM_XVIRTUALSCREEN = 76
_SM_YVIRTUALSCREEN = 77
_SM_CXVIRTUALSCREEN = 78
_SM_CYVIRTUALSCREEN = 79


class _SharedState(ctypes.Structure):
    _fields_ = [
        ("magic", wintypes.UINT),
        ("version", wintypes.UINT),
        ("cmd_seq", wintypes.UINT),
        ("ack_seq", wintypes.UINT),
        ("command", wintypes.UINT),
        ("state", wintypes.UINT),
        ("lease_ms", wintypes.UINT),
        ("owner_pid", wintypes.UINT),
        ("blocked_count", wintypes.UINT),
        ("passed_up_count", wintypes.UINT),
        ("hook_error", wintypes.UINT),
        ("accum_dx", ctypes.c_int32),
        ("accum_dy", ctypes.c_int32),
        ("reserved", wintypes.UINT * 3),
    ]


class _LastInputInfo(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.UINT),
        ("dwTime", wintypes.DWORD),
    ]


def _make_win32_apis() -> tuple[ctypes.WinDLL, ctypes.WinDLL]:
    u32 = ctypes.WinDLL("user32", use_last_error=True)
    u32.GetAsyncKeyState.argtypes = [ctypes.c_int]
    u32.GetAsyncKeyState.restype = ctypes.c_short
    u32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
    u32.GetCursorPos.restype = wintypes.BOOL
    u32.SetCursorPos.argtypes = [ctypes.c_int, ctypes.c_int]
    u32.SetCursorPos.restype = wintypes.BOOL
    u32.GetLastInputInfo.argtypes = [ctypes.POINTER(_LastInputInfo)]
    u32.GetLastInputInfo.restype = wintypes.BOOL
    u32.ClipCursor.argtypes = [ctypes.POINTER(wintypes.RECT)]
    u32.ClipCursor.restype = wintypes.BOOL
    u32.GetClipCursor.argtypes = [ctypes.POINTER(wintypes.RECT)]
    u32.GetClipCursor.restype = wintypes.BOOL
    u32.GetSystemMetrics.argtypes = [ctypes.c_int]
    u32.GetSystemMetrics.restype = ctypes.c_int
    u32.GetForegroundWindow.argtypes = []
    u32.GetForegroundWindow.restype = wintypes.HWND
    u32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    u32.GetWindowThreadProcessId.restype = wintypes.DWORD

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetTickCount.argtypes = []
    k32.GetTickCount.restype = wintypes.DWORD
    k32.CreateFileMappingW.argtypes = [
        wintypes.HANDLE,
        wintypes.LPVOID,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.LPCWSTR,
    ]
    k32.CreateFileMappingW.restype = wintypes.HANDLE
    k32.OpenFileMappingW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
    k32.OpenFileMappingW.restype = wintypes.HANDLE
    k32.MapViewOfFile.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.c_size_t,
    ]
    k32.MapViewOfFile.restype = wintypes.LPVOID
    k32.UnmapViewOfFile.argtypes = [wintypes.LPCVOID]
    k32.UnmapViewOfFile.restype = wintypes.BOOL
    k32.CreateEventW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.BOOL, wintypes.LPCWSTR]
    k32.CreateEventW.restype = wintypes.HANDLE
    k32.OpenEventW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
    k32.OpenEventW.restype = wintypes.HANDLE
    k32.SetEvent.argtypes = [wintypes.HANDLE]
    k32.SetEvent.restype = wintypes.BOOL
    k32.ResetEvent.argtypes = [wintypes.HANDLE]
    k32.ResetEvent.restype = wintypes.BOOL
    k32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    k32.WaitForSingleObject.restype = wintypes.DWORD
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    k32.CloseHandle.restype = wintypes.BOOL
    return u32, k32


_WIN32_APIS: tuple[ctypes.WinDLL, ctypes.WinDLL] | None = None
_WIN32_LOCK = threading.Lock()


def _apis() -> tuple[ctypes.WinDLL, ctypes.WinDLL] | None:
    global _WIN32_APIS
    if os.name != "nt":
        return None
    with _WIN32_LOCK:
        if _WIN32_APIS is None:
            _WIN32_APIS = _make_win32_apis()
        return _WIN32_APIS


def _any_mouse_button_down(u32) -> bool:
    for vk in _MOUSE_VKS:
        if (u32.GetAsyncKeyState(vk) & 0x8000) != 0:
            return True
    return False


def _any_modifier_down(u32) -> bool:
    for vk in _MODIFIER_VKS:
        if (u32.GetAsyncKeyState(vk) & 0x8000) != 0:
            return True
    return False


def has_unmodified_key_down(key_codes: tuple[int, ...]) -> bool:
    """Check held movement keys while no keyboard modifier is down."""
    apis = _apis()
    if apis is None:
        return False
    u32, _ = apis
    return not _any_modifier_down(u32) and any(
        u32.GetAsyncKeyState(vk) & 0x8000 for vk in key_codes
    )


def is_any_key_down(key_codes: tuple[int, ...]) -> bool | None:
    """Check whether any key in `key_codes` is physically held, regardless of modifiers.

    Returns `None` on platforms where physical key state cannot be probed.
    """
    apis = _apis()
    if apis is None:
        return None
    u32, _ = apis
    return any(bool(u32.GetAsyncKeyState(vk) & 0x8000) for vk in key_codes)


def _is_host_client_foreground(u32) -> bool:
    fg = int(u32.GetForegroundWindow() or 0)
    if not fg:
        return False
    pid = wintypes.DWORD(0)
    u32.GetWindowThreadProcessId(fg, ctypes.byref(pid))
    return int(pid.value) in (os.getpid(), os.getppid())


def yield_for_user_idle(
    *,
    stopped=None,
    ready=None,
    game_foreground=None,
    self_idle_ms: int = _FOCUS_IDLE_SELF_MS,
    other_idle_ms: int = _FOCUS_IDLE_OTHER_MS,
    max_wait_s: float = _FOCUS_IDLE_MAX_WAIT_S,
) -> bool:
    """Wait for a natural keyboard/mouse pause before a brief focus pulse.

    Uses a shorter pause (400ms) when the user is on Obsyc itself, and a
    longer pause (1000ms) when the user is typing/working in another app so
    active typing or IME candidate selection is not interrupted.
    """
    pair = _apis()
    if pair is None:
        return True
    u32, k32 = pair
    deadline = wall_time.monotonic() + max(0.0, float(max_wait_s))
    release_deadline = deadline + 2.0
    while True:
        if stopped and stopped():
            return False
        if ready is not None and not ready():
            return False
        if game_foreground is not None and game_foreground():
            return True
        now = wall_time.monotonic()
        busy_keys = _any_mouse_button_down(u32) or _any_modifier_down(u32)
        if not busy_keys:
            threshold_ms = self_idle_ms if _is_host_client_foreground(u32) else other_idle_ms
            age_ms = _last_input_age_ms(u32, k32)
            if age_ms is None or age_ms >= threshold_ms:
                return True
            if now >= deadline:
                return True
        elif now >= release_deadline:
            return True
        if not _sleep_checked(0.04, stopped, ready):
            return False


def _cursor_point(u32) -> tuple[int, int] | None:
    pt = wintypes.POINT()
    if not u32.GetCursorPos(ctypes.byref(pt)):
        return None
    return int(pt.x), int(pt.y)


def _clamp_virtual_screen(u32, x: int, y: int) -> tuple[int, int]:
    vx = int(u32.GetSystemMetrics(_SM_XVIRTUALSCREEN))
    vy = int(u32.GetSystemMetrics(_SM_YVIRTUALSCREEN))
    vw = int(u32.GetSystemMetrics(_SM_CXVIRTUALSCREEN))
    vh = int(u32.GetSystemMetrics(_SM_CYVIRTUALSCREEN))
    if vw <= 0 or vh <= 0:
        return x, y
    return (
        max(vx, min(vx + vw - 1, int(x))),
        max(vy, min(vy + vh - 1, int(y))),
    )


def _last_input_age_ms(u32, k32) -> int | None:
    info = _LastInputInfo()
    info.cbSize = ctypes.sizeof(_LastInputInfo)
    if not u32.GetLastInputInfo(ctypes.byref(info)):
        return None
    now_tick = int(k32.GetTickCount())
    return (now_tick - int(info.dwTime)) & 0xFFFFFFFF


def _sleep_checked(seconds: float, stopped=None, ready=None) -> bool:
    if seconds <= 0:
        return not (stopped and stopped()) and (ready is None or bool(ready()))
    deadline = wall_time.monotonic() + seconds
    while True:
        if stopped and stopped():
            return False
        if ready is not None and not ready():
            return False
        rem = deadline - wall_time.monotonic()
        if rem <= 0:
            return True
        wall_time.sleep(min(0.015, rem))


def yield_for_user_mouse(
    *,
    stopped=None,
    ready=None,
    per_monitor_dpi=None,
    move_budget_s: float = _DEFAULT_MOVE_YIELD_S,
    button_budget_s: float = _DEFAULT_BUTTON_YIELD_S,
) -> bool:
    """Wait briefly when the user is holding a mouse button or actively sweeping the cursor."""
    pair = _apis()
    if pair is None:
        return True
    u32, k32 = pair
    dpi_ctx = per_monitor_dpi if per_monitor_dpi is not None else nullcontext
    button_deadline = wall_time.monotonic() + max(0.0, float(button_budget_s))
    move_deadline = wall_time.monotonic() + max(0.0, float(move_budget_s))

    saw_button_down = False
    while _any_mouse_button_down(u32):
        saw_button_down = True
        if wall_time.monotonic() >= button_deadline:
            return not (stopped and stopped()) and (ready is None or bool(ready()))
        if not _sleep_checked(0.015, stopped, ready):
            return False

    if saw_button_down:
        if not _sleep_checked(0.04, stopped, ready):
            return False
        while _any_mouse_button_down(u32) and wall_time.monotonic() < button_deadline:
            if not _sleep_checked(0.015, stopped, ready):
                return False

    age_ms = _last_input_age_ms(u32, k32)
    if age_ms is not None and age_ms >= _USER_IDLE_THRESHOLD_MS:
        return True

    with dpi_ctx():
        prev = _cursor_point(u32)
    if prev is None:
        return True

    saw_motion = False
    still_count = 0
    while wall_time.monotonic() < move_deadline:
        if not _sleep_checked(0.02, stopped, ready):
            return False
        if _any_mouse_button_down(u32):
            while _any_mouse_button_down(u32) and wall_time.monotonic() < button_deadline:
                if not _sleep_checked(0.015, stopped, ready):
                    return False
            if not _sleep_checked(0.04, stopped, ready):
                return False
            return not (stopped and stopped()) and (ready is None or bool(ready()))
        with dpi_ctx():
            cur = _cursor_point(u32)
        if cur is None:
            return True
        if cur == prev:
            if not saw_motion:
                return True
            still_count += 1
            if still_count >= _STILL_SAMPLES_REQUIRED:
                return True
        else:
            saw_motion = True
            still_count = 0
            prev = cur

    return not (stopped and stopped()) and (ready is None or bool(ready()))


_MARKER_CACHE: dict[str, tuple[int, int, bool]] = {}
_MARKER_LOCK = threading.Lock()


def _exe_supports_mouse_guard(exe_path: Path) -> bool:
    try:
        stat = exe_path.stat()
    except OSError:
        return False
    key = str(exe_path)
    sig = (int(stat.st_mtime_ns), int(stat.st_size))
    with _MARKER_LOCK:
        cached = _MARKER_CACHE.get(key)
        if cached is not None and cached[:2] == sig:
            return cached[2]

    found = False
    try:
        overlap = len(_CAPABILITY_MARKER)
        tail = b""
        with exe_path.open("rb") as stream:
            while True:
                chunk = stream.read(1024 * 1024)
                if not chunk:
                    break
                buf = tail + chunk
                if _CAPABILITY_MARKER in buf:
                    found = True
                    break
                tail = buf[-overlap:]
    except OSError:
        found = False

    with _MARKER_LOCK:
        _MARKER_CACHE[key] = (sig[0], sig[1], found)
    return found


_GuardArmStatus = Literal["armed", "deferred_button_down", "unavailable", "failed"]


@dataclass(frozen=True)
class _UninitializedGuard:
    """Native mouse-guard client before its first connection attempt."""


@dataclass(frozen=True)
class _GuardUnavailable:
    """Native mouse-guard client after initialization failure, disconnect, or close."""


@dataclass
class _ActiveGuardChannel:
    """Co-living Win32 IPC handles for an active native WH_MOUSE_LL guard channel.

    Bundling all handles into one state variant eliminates partial-handle states
    across initialization, command dispatch, and teardown.
    """

    h_map: object
    view: int
    shm: _SharedState
    wake_event: object
    ack_event: object
    owns_channel: bool
    proc: subprocess.Popen[bytes] | None = None
    last_seq: int = 0
    armed: bool = False

    def is_alive(self) -> bool:
        return self.proc is None or self.proc.poll() is None

    def next_seq(self) -> int:
        nxt = (max(self.last_seq, int(self.shm.cmd_seq)) + 1) & 0xFFFFFFFF
        if nxt == 0:
            nxt = 1
        self.last_seq = nxt
        return nxt


_GuardState = _UninitializedGuard | _ActiveGuardChannel | _GuardUnavailable


class _NativeMouseGuard:
    """Shared-memory client for the native WH_MOUSE_LL mouse guard."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._state: _GuardState = _UninitializedGuard()
        atexit.register(self.close)

    def _ensure_channel(self) -> _ActiveGuardChannel | None:
        with self._lock:
            state = self._state
            if isinstance(state, _ActiveGuardChannel):
                if state.is_alive():
                    return state
                self.close()
                return None
            if isinstance(state, _GuardUnavailable):
                return None

            pair = _apis()
            if pair is None:
                self._state = _GuardUnavailable()
                return None
            _, k32 = pair

            channel_name = os.environ.get("OBSYC_MOUSE_GUARD_CHANNEL", "").strip()
            active = (
                self._open_existing(k32, channel_name)
                if channel_name
                else self._spawn_standalone(k32)
            )
            if active is None:
                self._state = _GuardUnavailable()
                return None
            self._state = active
            return active

    def _open_existing(self, k32: ctypes.WinDLL, channel: str) -> _ActiveGuardChannel | None:
        h_map = k32.OpenFileMappingW(_FILE_MAP_ALL_ACCESS, False, f"{channel}_shm")
        if not h_map:
            return None
        raw_view = k32.MapViewOfFile(h_map, _FILE_MAP_ALL_ACCESS, 0, 0, ctypes.sizeof(_SharedState))
        if not raw_view:
            k32.CloseHandle(h_map)
            return None
        view = int(raw_view)
        shm = _SharedState.from_address(view)
        if int(shm.magic) != _SHM_MAGIC or int(shm.version) != _SHM_VERSION:
            k32.UnmapViewOfFile(view)
            k32.CloseHandle(h_map)
            return None
        wake_ev = k32.OpenEventW(_SYNCHRONIZE | _EVENT_MODIFY_STATE, False, f"{channel}_wake")
        ack_ev = k32.OpenEventW(_SYNCHRONIZE | _EVENT_MODIFY_STATE, False, f"{channel}_ack")
        if not wake_ev or not ack_ev:
            if wake_ev:
                k32.CloseHandle(wake_ev)
            if ack_ev:
                k32.CloseHandle(ack_ev)
            k32.UnmapViewOfFile(view)
            k32.CloseHandle(h_map)
            return None

        return _ActiveGuardChannel(
            h_map=h_map,
            view=view,
            shm=shm,
            wake_event=wake_ev,
            ack_event=ack_ev,
            owns_channel=False,
            last_seq=int(shm.cmd_seq),
        )

    def _spawn_standalone(self, k32: ctypes.WinDLL) -> _ActiveGuardChannel | None:
        from obsyc.paths import app_root

        exe_path = app_root() / "Obsyc.exe"
        if not exe_path.is_file() or not _exe_supports_mouse_guard(exe_path):
            return None

        prefix = f"Local\\ObsycMG_{os.getpid()}_{uuid.uuid4().hex[:12]}"
        h_map = k32.CreateFileMappingW(
            _INVALID_HANDLE_VALUE,
            None,
            _PAGE_READWRITE,
            0,
            ctypes.sizeof(_SharedState),
            f"{prefix}_shm",
        )
        if not h_map:
            return None
        raw_view = k32.MapViewOfFile(h_map, _FILE_MAP_ALL_ACCESS, 0, 0, ctypes.sizeof(_SharedState))
        if not raw_view:
            k32.CloseHandle(h_map)
            return None
        view = int(raw_view)
        ctypes.memset(view, 0, ctypes.sizeof(_SharedState))
        shm = _SharedState.from_address(view)
        shm.magic = _SHM_MAGIC
        shm.version = _SHM_VERSION
        shm.cmd_seq = 1
        shm.ack_seq = 0
        shm.command = _CMD_DISARM

        wake_ev = k32.CreateEventW(None, False, False, f"{prefix}_wake")
        ack_ev = k32.CreateEventW(None, False, False, f"{prefix}_ack")
        if not wake_ev or not ack_ev:
            if wake_ev:
                k32.CloseHandle(wake_ev)
            if ack_ev:
                k32.CloseHandle(ack_ev)
            k32.UnmapViewOfFile(view)
            k32.CloseHandle(h_map)
            return None

        try:
            proc = subprocess.Popen(
                [str(exe_path), "--mouse-guard", prefix, str(os.getpid())],
                cwd=str(exe_path.parent),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=_CREATE_NO_WINDOW,
            )
        except OSError:
            k32.CloseHandle(wake_ev)
            k32.CloseHandle(ack_ev)
            k32.UnmapViewOfFile(view)
            k32.CloseHandle(h_map)
            return None

        deadline = wall_time.monotonic() + 1.5
        ready = False
        while wall_time.monotonic() < deadline:
            if int(shm.ack_seq) == 1:
                ready = True
                break
            if proc.poll() is not None:
                break
            rem_ms = max(1, min(50, int((deadline - wall_time.monotonic()) * 1000)))
            k32.WaitForSingleObject(ack_ev, rem_ms)

        if not ready:
            try:
                proc.terminate()
            except OSError:
                pass
            k32.CloseHandle(wake_ev)
            k32.CloseHandle(ack_ev)
            k32.UnmapViewOfFile(view)
            k32.CloseHandle(h_map)
            return None

        return _ActiveGuardChannel(
            h_map=h_map,
            view=view,
            shm=shm,
            wake_event=wake_ev,
            ack_event=ack_ev,
            owns_channel=True,
            proc=proc,
            last_seq=1,
        )

    def _send_on(
        self,
        channel: _ActiveGuardChannel,
        k32: ctypes.WinDLL,
        command: int,
        *,
        lease_ms: int = _DEFAULT_LEASE_MS,
        timeout_ms: int = 80,
    ) -> int | None:
        shm = channel.shm
        seq = channel.next_seq()
        k32.ResetEvent(channel.ack_event)
        shm.command = int(command)
        shm.lease_ms = int(lease_ms)
        shm.owner_pid = int(os.getpid())
        shm.cmd_seq = seq
        k32.SetEvent(channel.wake_event)

        deadline = wall_time.monotonic() + (timeout_ms / 1000.0)
        while int(shm.ack_seq) != seq:
            rem_ms = int((deadline - wall_time.monotonic()) * 1000.0)
            if rem_ms <= 0:
                return None
            wait_res = k32.WaitForSingleObject(channel.ack_event, max(1, min(rem_ms, 20)))
            if int(shm.ack_seq) == seq:
                break
            if wait_res == _WAIT_OBJECT_0:
                continue
        return int(shm.state)

    def arm(self, lease_ms: int = _DEFAULT_LEASE_MS) -> _GuardArmStatus:
        with self._lock:
            channel = self._ensure_channel()
            pair = _apis()
            if channel is None or pair is None:
                return "unavailable"
            _, k32 = pair
            state = self._send_on(channel, k32, _CMD_ARM, lease_ms=lease_ms, timeout_ms=80)
            if state is None:
                channel.armed = False
                return "unavailable"
            if state == _STATE_ARMED:
                channel.armed = True
                return "armed"
            channel.armed = False
            if state == _STATE_DEFERRED_BUTTON_DOWN:
                return "deferred_button_down"
            return "failed"

    def renew(self, lease_ms: int = _DEFAULT_LEASE_MS) -> bool:
        with self._lock:
            channel = self._state
            if not isinstance(channel, _ActiveGuardChannel) or not channel.armed:
                return False
            if not channel.is_alive():
                self.close()
                return False
            pair = _apis()
            if pair is None:
                return False
            _, k32 = pair
            state = self._send_on(channel, k32, _CMD_RENEW, lease_ms=lease_ms, timeout_ms=30)
            if state is None:
                return False
            channel.armed = state == _STATE_ARMED
            return channel.armed

    def read_accum_delta(self) -> tuple[int, int]:
        """Read physical mouse movement accumulated while the WH_MOUSE_LL guard was armed."""
        with self._lock:
            channel = self._state
            if not isinstance(channel, _ActiveGuardChannel):
                return (0, 0)
            return (int(channel.shm.accum_dx), int(channel.shm.accum_dy))

    def disarm(self) -> None:
        with self._lock:
            channel = self._state
            if not isinstance(channel, _ActiveGuardChannel):
                return
            was_armed = channel.armed
            channel.armed = False
            if not channel.is_alive():
                self.close()
                return
            pair = _apis()
            if pair is None:
                return
            _, k32 = pair
            if self._send_on(channel, k32, _CMD_DISARM, lease_ms=0, timeout_ms=100) is None and was_armed:
                self._send_on(channel, k32, _CMD_DISARM, lease_ms=0, timeout_ms=60)

    def close(self) -> None:
        with self._lock:
            channel = self._state
            if not isinstance(channel, _ActiveGuardChannel):
                self._state = _GuardUnavailable()
                return
            pair = _apis()
            k32 = pair[1] if pair is not None else None
            if channel.armed:
                channel.armed = False
                if k32 is not None and channel.is_alive():
                    try:
                        if self._send_on(channel, k32, _CMD_DISARM, lease_ms=0, timeout_ms=100) is None:
                            self._send_on(channel, k32, _CMD_DISARM, lease_ms=0, timeout_ms=60)
                    except Exception:
                        pass
            if channel.owns_channel and k32 is not None and channel.is_alive():
                try:
                    self._send_on(channel, k32, _CMD_SHUTDOWN, lease_ms=0, timeout_ms=80)
                except Exception:
                    pass
            self._state = _GuardUnavailable()
            if channel.proc is not None:
                try:
                    channel.proc.wait(timeout=0.3)
                except Exception:
                    try:
                        channel.proc.terminate()
                    except OSError:
                        pass
            if k32 is not None:
                k32.CloseHandle(channel.wake_event)
                k32.CloseHandle(channel.ack_event)
                k32.UnmapViewOfFile(channel.view)
                k32.CloseHandle(channel.h_map)


_GUARD_SINGLETON: _NativeMouseGuard | None = None
_GUARD_LOCK = threading.Lock()


def _guard() -> _NativeMouseGuard:
    global _GUARD_SINGLETON
    with _GUARD_LOCK:
        if _GUARD_SINGLETON is None:
            _GUARD_SINGLETON = _NativeMouseGuard()
        return _GUARD_SINGLETON


class BorrowLease:
    """Active cursor-borrow lease returned by guarded_borrowed_cursor."""

    def __init__(self, ok: bool, guard: _NativeMouseGuard | None = None, *, armed: bool = False):
        self.ok = bool(ok)
        self._guard = guard
        self._armed = bool(armed)

    def __bool__(self) -> bool:
        return self.ok

    def renew(self, lease_ms: int = _DEFAULT_LEASE_MS) -> bool:
        if not self.ok or not self._armed or self._guard is None:
            return False
        return self._guard.renew(lease_ms)


def _apply_clip_fallback(u32, clip_rect: tuple[int, int, int, int]):
    prev = wintypes.RECT()
    has_prev = bool(u32.GetClipCursor(ctypes.byref(prev)))
    rect = wintypes.RECT(int(clip_rect[0]), int(clip_rect[1]), int(clip_rect[2]), int(clip_rect[3]))
    if not u32.ClipCursor(ctypes.byref(rect)):
        return False, None
    return True, (prev if has_prev else None)


@contextmanager
def guarded_borrowed_cursor(
    screen_x: int,
    screen_y: int,
    *,
    enabled: bool = True,
    clickable_check=None,
    per_monitor_dpi=None,
    stopped=None,
    ready=None,
    lease_ms: int = _DEFAULT_LEASE_MS,
    clip_rect: tuple[int, int, int, int] | None = None,
    yield_user: bool = True,
):
    """Yield for active user mouse input, intercept & accumulate motion during borrow, and restore with delta."""
    if not enabled:
        yield BorrowLease(True)
        return
    pair = _apis()
    if pair is None:
        yield BorrowLease(False)
        return
    u32, _ = pair
    if clickable_check is not None and not clickable_check(screen_x, screen_y):
        yield BorrowLease(False)
        return

    dpi_ctx = per_monitor_dpi if per_monitor_dpi is not None else nullcontext
    if yield_user:
        if not yield_for_user_mouse(stopped=stopped, ready=ready, per_monitor_dpi=dpi_ctx):
            yield BorrowLease(False)
            return
        if clickable_check is not None and not clickable_check(screen_x, screen_y):
            yield BorrowLease(False)
            return

    guard = _guard()
    armed = False
    arm_deadline = wall_time.monotonic() + _DEFAULT_BUTTON_YIELD_S
    status = guard.arm(lease_ms=lease_ms)
    while status == "deferred_button_down" and yield_user and wall_time.monotonic() < arm_deadline:
        rem = max(0.0, arm_deadline - wall_time.monotonic())
        if not yield_for_user_mouse(
            stopped=stopped,
            ready=ready,
            per_monitor_dpi=dpi_ctx,
            move_budget_s=min(0.15, rem),
            button_budget_s=rem,
        ):
            yield BorrowLease(False)
            return
        if clickable_check is not None and not clickable_check(screen_x, screen_y):
            yield BorrowLease(False)
            return
        status = guard.arm(lease_ms=lease_ms)

    if status == "armed":
        armed = True
    elif status == "deferred_button_down":
        clip_rect = None

    clipped = False
    prev_clip = None
    if not armed and clip_rect is not None:
        clipped, prev_clip = _apply_clip_fallback(u32, clip_rect)

    saved = wintypes.POINT()
    restore_cursor = False
    try:
        with dpi_ctx():
            restore_cursor = bool(u32.GetCursorPos(ctypes.byref(saved)))
            u32.SetCursorPos(int(screen_x), int(screen_y))
    except Exception:
        if clipped:
            u32.ClipCursor(ctypes.byref(prev_clip) if prev_clip is not None else None)
        if armed:
            guard.disarm()
        raise

    try:
        yield BorrowLease(True, guard=guard, armed=armed)
    finally:
        try:
            if restore_cursor:
                dx, dy = guard.read_accum_delta() if armed else (0, 0)
                with dpi_ctx():
                    rx, ry = _clamp_virtual_screen(u32, int(saved.x) + dx, int(saved.y) + dy)
                    u32.SetCursorPos(rx, ry)
        finally:
            if clipped:
                u32.ClipCursor(ctypes.byref(prev_clip) if prev_clip is not None else None)
            if armed:
                guard.disarm()

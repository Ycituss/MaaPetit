"""Window identity, geometry and focus without Win32 or implicit activation."""
from __future__ import annotations

import ctypes
import importlib
import sys
import time
from typing import Any


def _load_optional(name: str) -> Any:
    try:
        return importlib.import_module(name)
    except ImportError:  # macOS dependencies are optional on Windows
        return None


Quartz: Any = _load_optional("Quartz")
AppKit: Any = _load_optional("AppKit")
AX: Any = _load_optional("ApplicationServices")


class _ProcessSerialNumber(ctypes.Structure):
    _fields_ = [("highLongOfPSN", ctypes.c_uint32), ("lowLongOfPSN", ctypes.c_uint32)]


_AS_LIB = None
_AS_LIB_LOADED = False


def _application_services():
    global _AS_LIB, _AS_LIB_LOADED
    if _AS_LIB_LOADED:
        return _AS_LIB
    _AS_LIB_LOADED = True
    if sys.platform != "darwin":
        return None
    try:
        lib = ctypes.CDLL("/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices")
        lib.GetFrontProcess.argtypes = [ctypes.POINTER(_ProcessSerialNumber)]
        lib.GetFrontProcess.restype = ctypes.c_int32
        lib.GetProcessPID.argtypes = [ctypes.POINTER(_ProcessSerialNumber), ctypes.POINTER(ctypes.c_int32)]
        lib.GetProcessPID.restype = ctypes.c_int32
        _AS_LIB = lib
    except (OSError, AttributeError):
        _AS_LIB = None
    return _AS_LIB


def frontmost_pid() -> int | None:
    """Read the live frontmost application PID without requiring a Cocoa RunLoop.

    NSWorkspace.sharedWorkspace().frontmostApplication() caches its value and
    only updates when the main thread pumps an NSRunLoop, so headless Python
    agent worker threads observe a stale PID forever. GetFrontProcess queries
    WindowServer/Process Manager directly.
    """
    lib = _application_services()
    if lib is not None:
        psn = _ProcessSerialNumber()
        pid = ctypes.c_int32(0)
        if lib.GetFrontProcess(ctypes.byref(psn)) == 0 and lib.GetProcessPID(ctypes.byref(psn), ctypes.byref(pid)) == 0:
            return int(pid.value) if pid.value > 0 else None
    if AppKit is None:
        return None
    app = AppKit.NSWorkspace.sharedWorkspace().frontmostApplication()
    return int(app.processIdentifier()) if app is not None else None


def all_windows(*, onscreen=False) -> list[dict[str, Any]]:
    if Quartz is None:
        return []
    options = (Quartz.kCGWindowListOptionOnScreenOnly if onscreen
               else Quartz.kCGWindowListOptionAll)
    return list(Quartz.CGWindowListCopyWindowInfo(
        options | Quartz.kCGWindowListExcludeDesktopElements, Quartz.kCGNullWindowID) or [])


def window_info(window_id: int) -> dict[str, Any] | None:
    if Quartz is None:
        return None
    windows = Quartz.CGWindowListCopyWindowInfo(
        Quartz.kCGWindowListOptionIncludingWindow, int(window_id)
    ) or []
    return dict(windows[0]) if windows else None


def windows_above(window_id: int) -> list[dict[str, Any]]:
    if Quartz is None:
        return []
    return list(Quartz.CGWindowListCopyWindowInfo(
        Quartz.kCGWindowListOptionOnScreenAboveWindow | Quartz.kCGWindowListExcludeDesktopElements,
        int(window_id),
    ) or [])


def bounds(window_id: int) -> tuple[float, float, float, float] | None:
    info = window_info(window_id)
    rect = info.get("kCGWindowBounds", {}) if info else {}
    if not rect or rect.get("Width", 0) <= 0 or rect.get("Height", 0) <= 0:
        return None
    return (
        float(rect["X"]),
        float(rect["Y"]),
        float(rect["Width"]),
        float(rect["Height"]),
    )


def on_screen(window_id: int) -> bool:
    info = window_info(window_id)
    return bool(info and info.get("kCGWindowIsOnscreen"))


# Normal desktop windows live at layer 0, while Wine/MacGacha borderless
# fullscreen game windows are elevated to NSMainMenuWindowLevel + 2 (layer 26)
# while active so they cover the menu bar and Dock.
GAME_WINDOW_MAX_LAYER = 30


def _is_chrome_overlay(item: dict[str, Any], owner_pid: int, owner_rect: dict[str, Any]) -> bool:
    """Ignore tiny same-process layer-0 chrome windows (e.g. macOS 26+ traffic-light child windows)."""
    if int(item.get("kCGWindowOwnerPID", 0)) != owner_pid:
        return False
    if int(item.get("kCGWindowLayer", 0)) != 0:
        return False
    if not owner_rect:
        return False
    ox, oy = float(owner_rect.get("X", 0)), float(owner_rect.get("Y", 0))
    ow, oh = float(owner_rect.get("Width", 0)), float(owner_rect.get("Height", 0))
    if ow <= 0 or oh <= 0:
        return False
    rect = item.get("kCGWindowBounds") or {}
    w, h = float(rect.get("Width", 0)), float(rect.get("Height", 0))
    if w <= 0 or h <= 0 or w > 120 or h > 40:
        return False
    x, y = float(rect.get("X", 0)), float(rect.get("Y", 0))
    return (ox - 2 <= x and oy - 2 <= y and x + w <= ox + ow + 2 and y + h <= oy + oh + 2)


def foreground(window_id: int) -> bool:
    """Require both keyboard ownership and the selected game window on top.

    A Wine process can own several windows. PID alone does not identify which
    window receives input. Querying only the target window and windows above it
    avoids full-screen WindowServer scans that can stall 60-150ms under Metal
    load while still accepting Wine's elevated fullscreen layer (26).
    """
    front_pid = frontmost_pid()
    if front_pid is None:
        return False
    info = window_info(window_id)
    if not info or not info.get("kCGWindowIsOnscreen", False):
        return False
    owner_pid = int(info.get("kCGWindowOwnerPID", 0))
    owner_layer = int(info.get("kCGWindowLayer", 0))
    if owner_pid != front_pid or not (0 <= owner_layer <= GAME_WINDOW_MAX_LAYER):
        return False
    owner_rect = info.get("kCGWindowBounds") or {}
    for item in windows_above(window_id):
        if _is_chrome_overlay(item, owner_pid, owner_rect):
            continue
        layer = int(item.get("kCGWindowLayer", 0))
        pid = int(item.get("kCGWindowOwnerPID", 0))
        if layer == 0 or (pid == front_pid and 0 < layer <= GAME_WINDOW_MAX_LAYER):
            return False
    return True


def _attribute(element, name):
    error, value = AX.AXUIElementCopyAttributeValue(element, name, None)
    return value if error == 0 else None


def _matches(element, info) -> bool:
    # AX has no public CGWindowID attribute. Match title and bounds, never raise
    # every window owned by the Wine process (launcher dialogs share its PID).
    title = str(_attribute(element, "AXTitle") or "")
    if title != str(info.get("kCGWindowName") or ""):
        return False
    position = _attribute(element, "AXPosition")
    size = _attribute(element, "AXSize")
    if position is None or size is None:
        return False
    ok_p, point = AX.AXValueGetValue(position, AX.kAXValueCGPointType, None)
    ok_s, extent = AX.AXValueGetValue(size, AX.kAXValueCGSizeType, None)
    rect = info.get("kCGWindowBounds", {})
    return bool(ok_p and ok_s and all(abs(a-b) <= 2 for a, b in (
        (point.x, rect.get("X", 0)), (point.y, rect.get("Y", 0)),
        (extent.width, rect.get("Width", 0)), (extent.height, rect.get("Height", 0)))))


def raise_window(window_id: int) -> bool:
    info = window_info(window_id)
    if AX is None or not info:
        return False
    pid = int(info["kCGWindowOwnerPID"])
    app = AX.AXUIElementCreateApplication(pid)
    for element in _attribute(app, "AXWindows") or []:
        if not _matches(element, info):
            continue
        AX.AXUIElementSetAttributeValue(element, "AXMinimized", False)
        AX.AXUIElementPerformAction(element, "AXRaise")
        AX.AXUIElementSetAttributeValue(app, "AXFocusedWindow", element)
        AX.AXUIElementSetAttributeValue(app, "AXFrontmost", True)
        if AppKit is not None:
            running = AppKit.NSRunningApplication.runningApplicationWithProcessIdentifier_(pid)
            if running is not None:
                running.activateWithOptions_(AppKit.NSApplicationActivateIgnoringOtherApps)
        return True  # caller checks focus after the window server settles
    return False


def focus_window(window_id: int, timeout: float = 3.0, *, stopped=lambda: False) -> bool:
    if not foreground(window_id) and not raise_window(window_id):
        return False
    deadline = time.monotonic() + max(0.1, float(timeout))
    while time.monotonic() < deadline:
        if stopped():
            return False
        if foreground(window_id):
            return True
        time.sleep(.05)
    return False


def close_window(window_id: int) -> bool:
    """Press AXCloseButton on the exact matched window without affecting sibling windows."""
    info = window_info(window_id)
    if AX is None or not info:
        return False
    app = AX.AXUIElementCreateApplication(int(info["kCGWindowOwnerPID"]))
    for element in _attribute(app, "AXWindows") or []:
        if not _matches(element, info):
            continue
        button = _attribute(element, "AXCloseButton")
        if button is None:
            return False
        return bool(AX.AXUIElementPerformAction(button, "AXPress") == 0)
    return False

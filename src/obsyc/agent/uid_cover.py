"""Pictures of the game window from behind the app's own UID cover (Windows).

The cover (``uid_mask.rs``) is a separate window on top of the game. FramePool shows the game
window alone, but the fallbacks that copy the desktop (DXGI, ScreenDC) show the cover where the
UID is. PrintWindow draws the game window itself, so the UID can be read while the cover stays
on the screen.
"""
from __future__ import annotations

import ctypes
from ctypes import wintypes
from functools import cache
import sys
from typing import Any

import numpy as np

from obsyc.agent.img_types import Frame

# The window class that `uid_mask.rs` registers.
COVER_CLASS = "ObsycUidMask"
_PER_MONITOR_AWARE_V2 = -4
_PW_CLIENTONLY = 0x1
_PW_RENDERFULLCONTENT = 0x2


class _BitmapHeader(ctypes.Structure):
    _fields_ = [
        ("size", wintypes.DWORD), ("width", wintypes.LONG), ("height", wintypes.LONG),
        ("planes", wintypes.WORD), ("bits", wintypes.WORD), ("compression", wintypes.DWORD),
        ("image_size", wintypes.DWORD), ("x_density", wintypes.LONG), ("y_density", wintypes.LONG),
        ("colours_used", wintypes.DWORD), ("colours_important", wintypes.DWORD),
    ]


def _typed(dll: Any, signatures: dict[str, tuple[Any, ...]]) -> Any:
    for name, (result, *arguments) in signatures.items():
        function = getattr(dll, name)
        function.restype, function.argtypes = result, arguments
    return dll


@cache
def _user32() -> Any:
    """user32 with the signatures used here, apart from the shared ``ctypes.windll.user32``."""
    return _typed(ctypes.WinDLL("user32", use_last_error=True), {
        "FindWindowW": (wintypes.HWND, wintypes.LPCWSTR, wintypes.LPCWSTR),
        "IsWindowVisible": (wintypes.BOOL, wintypes.HWND),
        "IsHungAppWindow": (wintypes.BOOL, wintypes.HWND),
        "GetClientRect": (wintypes.BOOL, wintypes.HWND, ctypes.POINTER(wintypes.RECT)),
        "PrintWindow": (wintypes.BOOL, wintypes.HWND, wintypes.HDC, wintypes.UINT),
        "SetThreadDpiAwarenessContext": (wintypes.HANDLE, wintypes.HANDLE),
    })


@cache
def _gdi32() -> Any:
    return _typed(ctypes.WinDLL("gdi32", use_last_error=True), {
        "CreateCompatibleDC": (wintypes.HDC, wintypes.HDC),
        "DeleteDC": (wintypes.BOOL, wintypes.HDC),
        "CreateDIBSection": (
            wintypes.HBITMAP, wintypes.HDC, ctypes.POINTER(_BitmapHeader), wintypes.UINT,
            ctypes.POINTER(ctypes.c_void_p), wintypes.HANDLE, wintypes.DWORD,
        ),
        "SelectObject": (wintypes.HGDIOBJ, wintypes.HDC, wintypes.HGDIOBJ),
        "DeleteObject": (wintypes.BOOL, wintypes.HGDIOBJ),
    })


def cover_shown() -> bool:
    """Whether the UID cover is on the screen now."""
    if sys.platform != "win32":
        return False
    user = _user32()
    cover = user.FindWindowW(COVER_CLASS, None)
    return bool(cover and user.IsWindowVisible(cover))


def window_picture(hwnd: int) -> Frame | None:
    """The window's client area as BGR, without the windows above it, or ``None``."""
    if sys.platform != "win32":
        return None
    user = _user32()
    previous_dpi = user.SetThreadDpiAwarenessContext(_PER_MONITOR_AWARE_V2)
    try:
        area = wintypes.RECT()
        # PrintWindow waits for the window, so leave one that does not answer alone.
        if user.IsHungAppWindow(hwnd) or not user.GetClientRect(hwnd, ctypes.byref(area)):
            return None
        if area.right <= 0 or area.bottom <= 0:
            return None
        return _print_window(hwnd, area.right, area.bottom)
    finally:
        if previous_dpi:
            user.SetThreadDpiAwarenessContext(previous_dpi)


def _print_window(hwnd: int, width: int, height: int) -> Frame | None:
    user, gdi = _user32(), _gdi32()
    canvas = gdi.CreateCompatibleDC(None)  # A memory canvas that fits the screen.
    if not canvas:
        return None
    bitmap = original = None
    try:
        # A negative height stores the rows from the top down.
        header = _BitmapHeader(ctypes.sizeof(_BitmapHeader), width, -height, 1, 32)
        pixels = ctypes.c_void_p()
        bitmap = gdi.CreateDIBSection(canvas, ctypes.byref(header), 0, ctypes.byref(pixels), None, 0)
        if not bitmap or not pixels.value:
            return None
        original = gdi.SelectObject(canvas, bitmap)
        if not original or not user.PrintWindow(hwnd, canvas, _PW_CLIENTONLY | _PW_RENDERFULLCONTENT):
            return None
        raw = ctypes.string_at(pixels.value, width * height * 4)
        return np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 4)[:, :, :3].copy()
    finally:
        # A bitmap can only be deleted once the canvas has its first one back.
        if original:
            gdi.SelectObject(canvas, original)
        if bitmap:
            gdi.DeleteObject(bitmap)
        gdi.DeleteDC(canvas)

"""Win32 drawing helpers and a pin beside the native preview caption buttons."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import ctypes as ct
from ctypes import wintypes as wt
import struct

import cv2
import numpy as np


def api(dll, name, result, *args):
    fn = getattr(dll, name)
    fn.restype, fn.argtypes = result, args
    return fn


@contextmanager
def canvas(width: int, height: int):
    """A top-down BGRA bitmap shared by GDI and NumPy for one draw."""
    gdi = ct.WinDLL("gdi32")
    select = api(gdi, "SelectObject", wt.HANDLE, wt.HDC, wt.HANDLE)
    delete = api(gdi, "DeleteObject", wt.BOOL, wt.HANDLE)
    info = struct.pack("<IiiHHIIiiII", 40, width, -height, 1, 32, 0, 0, 0, 0, 0, 0)
    pixels = ct.c_void_p()
    with ExitStack() as stack:
        dc = api(gdi, "CreateCompatibleDC", wt.HDC, wt.HDC)(None)
        if not dc:
            raise OSError("CreateCompatibleDC")
        stack.callback(api(gdi, "DeleteDC", wt.BOOL, wt.HDC), dc)
        bitmap = api(gdi, "CreateDIBSection", wt.HBITMAP, wt.HDC, ct.c_void_p, wt.UINT,
                     ct.POINTER(ct.c_void_p), wt.HANDLE, wt.DWORD)(dc, info, 0, ct.byref(pixels), None, 0)
        if not bitmap or not pixels.value:
            raise OSError("CreateDIBSection")
        stack.callback(delete, bitmap)
        stack.callback(select, dc, select(dc, bitmap))
        buf = (ct.c_ubyte * (width * height * 4)).from_address(pixels.value)
        yield dc, np.ctypeslib.as_array(buf).reshape(height, width, 4)


class _TitleBar(ct.Structure):
    _fields_ = [("size", wt.DWORD), ("rect", wt.RECT), ("state", wt.DWORD * 6), ("buttons", wt.RECT * 6)]


def _pin_bounds(bar: _TitleBar) -> tuple[int, int, int, int] | None:
    # TITLEBARINFOEX gives screen pixels, including per-monitor scaling.
    button = bar.buttons[2]  # minimize
    width = button.right - button.left
    left, top = button.left - width, button.top
    if width <= 0 or top >= button.bottom or left < bar.rect.left:
        return None
    return int(left), int(top), int(button.left), int(button.bottom)


def _draw_pin(surface, pinned: bool, hover: bool):
    # Supersample the small glyph. UpdateLayeredWindow expects premultiplied BGRA.
    h, w = surface.shape[:2]
    mask = np.zeros((h * 4, w * 4), np.uint8)
    shape = np.array([[-4, -6], [4, -6], [3, -5], [3, 0], [5, 2], [-5, 2], [-3, 0], [-3, -5],
                      [0, 2], [0, 7]], dtype=float)
    if not pinned:
        shape = shape @ np.array([[0.8, 0.6], [-0.6, 0.8]])
    points = np.rint(shape * (4 * h / 30) + (2 * w, 2 * h)).astype(np.int32)
    stroke = max(2, round(4 * h / 30))
    if pinned:
        cv2.fillPoly(mask, [points[:8]], (255,))
    cv2.polylines(mask, [points[:8]], True, (255,), stroke)
    cv2.line(mask, tuple(points[8]), tuple(points[9]), (255,), stroke)
    alpha = cv2.resize(mask, (w, h), interpolation=cv2.INTER_AREA).astype(np.uint16)
    ink = np.array((235, 99, 37) if pinned else (40, 32, 24), dtype=np.uint16)
    surface[:, :, :3] = alpha[:, :, None] * ink // 255
    surface[:, :, 3] = alpha + ((255 - alpha) * (23 if hover else 0) // 255)


class CaptionPin:
    """Draw over the non-client area, leaving hit testing and focus with HighGUI."""

    def __init__(self, user, hwnd: int):
        self.user = user
        self.owner = hwnd
        self.bounds = None
        self.pinned = self.pressed = self.hover = False
        self._surface = None
        controls = ct.WinDLL("comctl32")
        proc = ct.WINFUNCTYPE(ct.c_ssize_t, wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM, ct.c_size_t, ct.c_size_t)
        self._callback = proc(self._dispatch)
        self._next = api(controls, "DefSubclassProc", ct.c_ssize_t, wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM)
        self._remove = api(controls, "RemoveWindowSubclass", wt.BOOL, wt.HWND, proc, ct.c_size_t)
        self._iconic = api(user, "IsIconic", wt.BOOL, wt.HWND)
        self._style = api(user, "GetWindowLongW", wt.LONG, wt.HWND, ct.c_int)
        self._capture = api(user, "SetCapture", wt.HWND, wt.HWND)
        self._release = api(user, "ReleaseCapture", wt.BOOL)
        self._to_screen = api(user, "ClientToScreen", wt.BOOL, wt.HWND, ct.POINTER(wt.POINT))
        self._show = api(user, "ShowWindow", wt.BOOL, wt.HWND, ct.c_int)
        self._update = api(user, "UpdateLayeredWindow", wt.BOOL, wt.HWND, wt.HDC, ct.POINTER(wt.POINT),
                           ct.POINTER(wt.SIZE), wt.HDC, ct.POINTER(wt.POINT), wt.COLORREF, ct.c_void_p, wt.DWORD)
        create = api(user, "CreateWindowExW", wt.HWND, wt.DWORD, wt.LPCWSTR, wt.LPCWSTR, wt.DWORD,
                     ct.c_int, ct.c_int, ct.c_int, ct.c_int, wt.HWND, wt.HMENU, wt.HINSTANCE, wt.LPVOID)
        # Owned, layered, click-through, non-activating tool. Windows hides it on
        # minimize and destroys it with its owner. It has no independent topmost flag.
        self.layer = create(0x080800A0, "STATIC", "", 0x80000000, 0, 0, 1, 1, hwnd, None, None, None)
        attach = api(controls, "SetWindowSubclass", wt.BOOL, wt.HWND, proc, ct.c_size_t, ct.c_size_t)
        if not self.layer or not attach(hwnd, self._callback, 1, 0):
            if self.layer:
                api(user, "DestroyWindow", wt.BOOL, wt.HWND)(self.layer)
            raise OSError("Could not attach preview caption button")
        self._position()

    def _position(self):
        bar = _TitleBar()
        bar.size = ct.sizeof(bar)
        previous = self.bounds
        if (self._iconic(self.owner)
                or not self.user.SendMessageW(self.owner, 0x033F, 0, ct.addressof(bar))):  # WM_GETTITLEBARINFOEX
            self.bounds = None
        else:
            self.bounds = _pin_bounds(bar)
        if not self.bounds:
            self._show(self.layer, 0)
            return
        if self.bounds != previous:
            self._paint()
            # SWP_NOSIZE | NOZORDER | NOACTIVATE | SHOWWINDOW
            self.user.SetWindowPos(self.layer, None, *self.bounds[:2], 0, 0, 0x55)

    def _paint(self):
        if not self.bounds:
            return
        x, y, right, bottom = self.bounds
        w, h = right - x, bottom - y
        key = w, h, self.pinned, self.hover
        if self._surface != key:
            with canvas(w, h) as (dc, surface):
                _draw_pin(surface, self.pinned, self.hover)
                if not self._update(self.layer, None, ct.byref(wt.POINT(x, y)), ct.byref(wt.SIZE(w, h)),
                                    dc, ct.byref(wt.POINT()), 0, bytes((0, 0, 255, 1)), 2):
                    raise OSError("Could not draw preview caption button")
            self._surface = key

    def _inside(self, lp: int, client: bool) -> bool:
        if not self.bounds:
            return False
        p = wt.POINT(ct.c_short(lp).value, ct.c_short(lp >> 16).value)
        if client and not self._to_screen(self.owner, ct.byref(p)):
            return False
        left, top, right, bottom = self.bounds
        return left <= p.x < right and top <= p.y < bottom

    def _toggle(self):
        # With an active owner at the front of the normal z-order, promoting
        # the group in one call can promote only its first (owned) window.
        flags = 0x213  # SWP_NOOWNERZORDER | NOACTIVATE | NOMOVE | NOSIZE
        target = -2 if self.pinned else -1  # HWND_NOTOPMOST / HWND_TOPMOST
        self.user.SetWindowPos(self.owner, target, 0, 0, 0, 0, flags)
        self.pinned = bool(self._style(self.owner, -20) & 8)  # GWL_EXSTYLE / WS_EX_TOPMOST
        self.user.SetWindowPos(self.layer, -1 if self.pinned else -2, 0, 0, 0, 0, flags)
        self._paint()

    def _mouse(self, msg: int, wp: int, lp: int) -> bool:
        if msg in (0xA1, 0xA3) and wp == 2 and self._inside(lp, False):  # non-client down / double-click, HTCAPTION
            self._capture(self.owner)
            self.pressed = True
            return True
        if msg == 0x202 and self.pressed:  # captured WM_LBUTTONUP is in client coordinates
            self.pressed = False
            self._release()
            if self._inside(lp, True):
                self._toggle()
            return True
        if msg == 0x215:  # WM_CAPTURECHANGED
            self.pressed = False
        if msg in (0xA0, 0x200, 0x2A2):  # non-client move, client move, non-client leave
            hover = msg != 0x2A2 and self._inside(lp, msg == 0x200)
            if self.hover != hover:
                self.hover = hover
                self._paint()
        return False

    def _dispatch(self, hwnd, msg, wp, lp, subclass, data):
        if msg == 0x82:  # WM_NCDESTROY
            self._remove(hwnd, self._callback, subclass)
            self.owner = 0
        try:
            if self.owner and self._mouse(msg, wp, lp):
                return 0
            result = self._next(hwnd, msg, wp, lp)
            if self.owner and msg in (0x47, 0x02E0):  # WM_WINDOWPOSCHANGED / WM_DPICHANGED
                self._position()
            return result
        except (cv2.error, OSError):
            self.bounds = None
            self._show(self.layer, 0)
            return 0

"""Progress window beside the game: the stable text overlay plus a row of small pictures.

Read-only and click-through like ``progress_overlay``. Pictures are BGR crops (for example
the stacks a scan could not read) drawn under the text. Windows only; elsewhere ``show``
does nothing. If a picture cannot be drawn, the text still shows; if the window cannot be
opened or drawn at all (a minimised game, a display change), the task goes on without it
and the log says so once.
"""

from __future__ import annotations

from collections.abc import Callable, Generator, Sequence
from contextlib import closing, contextmanager, suppress
import ctypes
from functools import cache
import sys
from typing import Any

import cv2
import numpy as np

from obsyc.agent.img_types import Frame
from obsyc.agent.task_control import TaskStopped

Show = Callable[..., None]
MAX_PICTURES = 6
# What a failed Win32 call or a bad picture raises. TaskStopped is a ValueError: never caught here.
DRAW_ERRORS = (OSError, RuntimeError, ValueError, TypeError, ctypes.ArgumentError, cv2.error)


def _nothing(text: str, images: Sequence[Frame] = ()) -> None:
    return None


def _thumbnails(images: Sequence[Frame], side: int) -> list[Frame]:
    """BGRA, top-down, ``side`` px squares; at most the last ``MAX_PICTURES``."""
    thumbs = []
    for image in list(images)[-MAX_PICTURES:]:
        if image is None or not getattr(image, "size", 0):
            continue
        small = cv2.resize(image, (side, side), interpolation=cv2.INTER_AREA)
        thumbs.append(np.ascontiguousarray(cv2.cvtColor(small, cv2.COLOR_BGR2BGRA)))
    return thumbs


@cache
def _picture_overlay_class() -> Any:
    """Built once: the Win32 prototypes below are this module's own function objects, so their
    argument and result types are set once and no other module's settings can change them."""
    import ctypes as win
    from ctypes import wintypes as t

    from obsyc.agent.recipe_hint_window import Overlay, get_rect, set_position, set_text, to_screen

    def api(dll: str, name: str, result: Any, *args: Any) -> Any:
        return win.WINFUNCTYPE(result, *args)((name, getattr(win.windll, dll)))

    class BitmapInfo(win.Structure):
        _fields_ = [("size", t.DWORD), ("width", t.LONG), ("height", t.LONG), ("planes", t.WORD),
                    ("bit_count", t.WORD), ("compression", t.DWORD), ("image_size", t.DWORD),
                    ("x_ppm", t.LONG), ("y_ppm", t.LONG), ("used", t.DWORD), ("important", t.DWORD),
                    ("colors", t.DWORD * 3)]

    class Blend(win.Structure):
        _fields_ = [(key, win.c_ubyte) for key in ("operation", "flags", "opacity", "format")]

    g, u = "gdi32", "user32"
    set_bits = api(g, "SetDIBitsToDevice", win.c_int, t.HDC, win.c_int, win.c_int, t.DWORD, t.DWORD,
                   win.c_int, win.c_int, t.UINT, t.UINT, win.c_void_p, win.POINTER(BitmapInfo), t.UINT)
    get_dc = api(u, "GetDC", t.HDC, t.HWND)
    release_dc = api(u, "ReleaseDC", win.c_int, t.HWND, t.HDC)
    delete_dc = api(g, "DeleteDC", t.BOOL, t.HDC)
    delete = api(g, "DeleteObject", t.BOOL, t.HGDIOBJ)
    select = api(g, "SelectObject", t.HGDIOBJ, t.HDC, t.HGDIOBJ)
    draw_text = api(u, "DrawTextW", win.c_int, t.HDC, t.LPCWSTR, win.c_int, win.POINTER(t.RECT), t.UINT)
    create_dc = api(g, "CreateCompatibleDC", t.HDC, t.HDC)
    create_font = api(g, "CreateFontW", t.HFONT, *([win.c_int] * 5), *([t.DWORD] * 8), t.LPCWSTR)
    create_bitmap = api(g, "CreateCompatibleBitmap", t.HBITMAP, t.HDC, win.c_int, win.c_int)
    create_brush = api(g, "CreateSolidBrush", t.HBRUSH, t.COLORREF)
    fill_rect = api(u, "FillRect", win.c_int, t.HDC, win.POINTER(t.RECT), t.HBRUSH)
    set_background = api(g, "SetBkMode", win.c_int, t.HDC, win.c_int)
    set_color = api(g, "SetTextColor", t.COLORREF, t.HDC, t.COLORREF)
    update_layered = api(u, "UpdateLayeredWindow", t.BOOL, t.HWND, t.HDC, win.POINTER(t.POINT),
                         win.POINTER(t.SIZE), t.HDC, win.POINTER(t.POINT), t.COLORREF,
                         win.POINTER(Blend), t.DWORD)

    class PictureOverlay(Overlay):
        """``recipe_hint_window.Overlay`` with pictures under the text."""

        def show(self, game, card: str, images: Sequence[Frame]) -> None:
            origin, area = t.POINT(), t.RECT()
            if not get_rect(game, win.byref(area)) or not to_screen(game, win.byref(origin)):
                self.hide()
                return
            width, height = area.right, area.bottom
            if width < 64 or height < 64:  # minimised or between sizes: nothing to sit beside
                self.hide()
                return
            font_size = max(15, min(27, round(height * 0.023)))
            card_width = min(round(width * 0.31), 480)
            x = origin.x + round(width * 0.56)
            y = origin.y + round(height * 0.085)
            side = font_size * 3
            thumbs = _thumbnails(images, side)
            surface = (x, y, card_width, font_size, card, tuple(hash(thumb.tobytes()) for thumb in thumbs))
            if surface != self.surface:
                self._draw(x, y, card_width, font_size, card, thumbs, side)
                self.surface = surface
                set_text(self.hwnd, card)
            set_position(self.hwnd, t.HWND(-1), 0, 0, 0, 0, 0x0053)

        def _draw(self, x, y, width, font_size, text, thumbs, side):
            screen = get_dc(None)
            canvas = create_dc(screen)
            font = create_font(-font_size, 0, 0, 0, 500, 0, 0, 0, 1, 0, 0, 4, 0, "Microsoft YaHei UI")
            original_font = select(canvas, font)
            bitmap = brush = original_bitmap = None
            try:
                padding, gap = 14, 6
                layout = t.RECT(padding, padding, width - padding, 0)
                options = 0x0010 | 0x0800  # word wrap, literal ampersands
                draw_text(canvas, text, -1, win.byref(layout), options | 0x0400)
                text_bottom = layout.bottom
                per_row = max(1, (width - 2 * padding + gap) // (side + gap))
                rows = (len(thumbs) + per_row - 1) // per_row
                height = text_bottom + padding + (rows * (side + gap) if rows else 0)
                bitmap = create_bitmap(screen, width, height)
                if not bitmap:
                    raise RuntimeError("无法创建进度窗口画面。")
                original_bitmap = select(canvas, bitmap)
                brush = create_brush(0x2F2120)
                bounds = t.RECT(0, 0, width, height)
                fill_rect(canvas, win.byref(bounds), brush)
                set_background(canvas, 1)
                set_color(canvas, 0xF5FAFF)
                layout = t.RECT(padding, padding, width - padding, text_bottom)
                draw_text(canvas, text, -1, win.byref(layout), options)
                for index, thumb in enumerate(thumbs):
                    try:
                        info = BitmapInfo(win.sizeof(BitmapInfo) - win.sizeof(t.DWORD * 3), side, -side, 1, 32, 0)
                        left = padding + (index % per_row) * (side + gap)
                        top = text_bottom + gap + (index // per_row) * (side + gap)
                        set_bits(canvas, left, top, side, side, 0, 0, 0, side,
                                 thumb.ctypes.data_as(win.c_void_p), win.byref(info), 0)
                    except (OSError, ValueError, TypeError):
                        continue  # the text matters more than any one picture
                if not update_layered(self.hwnd, screen, win.byref(t.POINT(x, y)), win.byref(t.SIZE(width, height)),
                                      canvas, win.byref(t.POINT()), 0, win.byref(Blend(0, 0, 220, 0)), 2):
                    raise RuntimeError("无法提交进度窗口画面。")
            finally:
                if original_bitmap:
                    select(canvas, original_bitmap)
                if original_font:
                    select(canvas, original_font)
                for handle in (brush, bitmap, font):
                    if handle:
                        delete(handle)
                delete_dc(canvas)
                release_dc(None, screen)

    return PictureOverlay


def _log(runtime: Any, text: str) -> None:
    log = getattr(runtime, "log", None)
    if callable(log):
        log(text)


def guarded(runtime: Any, overlay: Any, hwnd: Any, *, service: Callable[[], Any],
            foreground: Callable[[Any], bool]) -> Show:
    """``show`` for an open overlay: a window that cannot be drawn is hidden, the log says so
    once, and the task goes on. A stop is never swallowed."""
    failed = False

    def show(text: str, images: Sequence[Frame] = ()) -> None:
        nonlocal failed
        try:
            service()
            if foreground(hwnd):
                overlay.show(hwnd, text, images)
            else:
                overlay.hide()
        except TaskStopped:
            raise
        except DRAW_ERRORS as error:
            if not failed:
                failed = True
                _log(runtime, f"进度窗口没能画出（{error}），任务照常进行。")
            with suppress(*DRAW_ERRORS):
                overlay.hide()

    return show


@contextmanager
def picture_overlay(runtime) -> Generator[Show, None, None]:
    """``show(text, images=())`` next to the game window while it has focus."""
    info = runtime.controller.info
    hwnd = info.get("hwnd") if isinstance(info, dict) else None
    if sys.platform != "win32" or not hwnd:
        yield _nothing
        return

    from obsyc.agent.recipe_hint_window import configure_dpi, game_is_foreground, restore_dpi, service_messages

    prev_dpi = configure_dpi()
    try:
        try:
            overlay = _picture_overlay_class()()
        except DRAW_ERRORS as error:
            _log(runtime, f"进度窗口没能打开（{error}），任务照常进行。")
            overlay = None
        if overlay is None:
            yield _nothing
            return
        with closing(overlay):
            yield guarded(runtime, overlay, hwnd, service=service_messages, foreground=game_is_foreground)
    finally:
        restore_dpi(prev_dpi)

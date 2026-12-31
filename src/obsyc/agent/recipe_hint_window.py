"""Windows layered surface for recipe hints, progress and interactive visits."""

import ctypes as win
from ctypes import wintypes as t

def api(dll, name, result, *args):
    function = getattr(dll, name)
    function.restype = result
    function.argtypes = args
    return function


u = win.windll.user32
g = win.windll.gdi32
foreground = api(u, "GetForegroundWindow", t.HWND)
get_rect = api(u, "GetClientRect", t.BOOL, t.HWND, win.POINTER(t.RECT))
to_screen = api(u, "ClientToScreen", t.BOOL, t.HWND, win.POINTER(t.POINT))
set_position = api(u, "SetWindowPos", t.BOOL, t.HWND, t.HWND,
                   win.c_int, win.c_int, win.c_int, win.c_int, t.UINT)
show_window = api(u, "ShowWindow", t.BOOL, t.HWND, win.c_int)
set_text = api(u, "SetWindowTextW", t.BOOL, t.HWND, t.LPCWSTR)
destroy = api(u, "DestroyWindow", t.BOOL, t.HWND)

class Overlay:
    def __init__(self, *, interactive=False):
        create = api(u, "CreateWindowExW", t.HWND, t.DWORD, t.LPCWSTR, t.LPCWSTR,
                     t.DWORD, win.c_int, win.c_int, win.c_int, win.c_int, t.HWND,
                     t.HMENU, t.HINSTANCE, t.LPVOID)
        # Layered + transparent + tool window + no activation; clicks pass through.
        styles = 0x00000008 | 0x00080000 | 0x00000020 | 0x00000080 | 0x08000000
        if interactive:
            styles &= ~0x00000020  # accept mouse hits while retaining WS_EX_NOACTIVATE
        self.hwnd = create(styles, "STATIC", "", 0x80000000, 0, 0, 1, 1,
                           None, None, None, None)
        if not self.hwnd:
            raise RuntimeError("无法创建菜谱提示窗口。")
        self.surface = None

    def display(self, game, card):
        origin, area = t.POINT(), t.RECT()
        if not get_rect(game, win.byref(area)) or not to_screen(game, win.byref(origin)):
            self.hide()
            return
        width, height = area.right, area.bottom
        font_size = max(15, min(27, round(height * 0.023)))
        card_width = min(round(width * 0.31), 480)
        x = origin.x + round(width * 0.56)
        y = origin.y + round(height * 0.085)
        surface = (x, y, card_width, font_size, card)
        if surface != self.surface:
            self.draw_surface(*surface)
            self.surface = surface
            set_text(self.hwnd, card)
        # Raise the layer without resizing its backing surface or activating it.
        set_position(self.hwnd, t.HWND(-1), 0, 0, 0, 0, 0x0053)

    def draw_surface(self, x, y, width, font_size, text, *, footer=None, footer_height=0, opacity=164):
        class Blend(win.Structure):
            _fields_ = [(key, win.c_ubyte) for key in ("operation", "flags", "opacity", "format")]

        get_dc = api(u, "GetDC", t.HDC, t.HWND)
        release_dc = api(u, "ReleaseDC", win.c_int, t.HWND, t.HDC)
        delete_dc = api(g, "DeleteDC", t.BOOL, t.HDC)
        delete = api(g, "DeleteObject", t.BOOL, t.HGDIOBJ)
        select = api(g, "SelectObject", t.HGDIOBJ, t.HDC, t.HGDIOBJ)
        draw_text = api(u, "DrawTextW", win.c_int, t.HDC, t.LPCWSTR, win.c_int,
                        win.POINTER(t.RECT), t.UINT)
        screen = get_dc(None)
        canvas = api(g, "CreateCompatibleDC", t.HDC, t.HDC)(screen)
        font = api(g, "CreateFontW", t.HFONT, *([win.c_int] * 5),
                   *([t.DWORD] * 8), t.LPCWSTR)(
                       -font_size, 0, 0, 0, 500, 0, 0, 0, 1, 0, 0, 4, 0, "Microsoft YaHei UI")
        original_font = select(canvas, font)
        bitmap = brush = original_bitmap = None
        try:
            padding = 14
            layout = t.RECT(padding, padding, width - padding, 0)
            options = 0x0010 | 0x0800  # word wrap, literal ampersands
            draw_text(canvas, text, -1, win.byref(layout), options | 0x0400)
            text_bottom = layout.bottom
            height = text_bottom + padding + footer_height
            bitmap = api(g, "CreateCompatibleBitmap", t.HBITMAP, t.HDC, win.c_int, win.c_int)(
                screen, width, height)
            original_bitmap = select(canvas, bitmap)
            brush = api(g, "CreateSolidBrush", t.HBRUSH, t.COLORREF)(0x2F2120)
            bounds = t.RECT(0, 0, width, height)
            api(u, "FillRect", win.c_int, t.HDC, win.POINTER(t.RECT), t.HBRUSH)(
                canvas, win.byref(bounds), brush)
            api(g, "SetBkMode", win.c_int, t.HDC, win.c_int)(canvas, 1)
            api(g, "SetTextColor", t.COLORREF, t.HDC, t.COLORREF)(canvas, 0xF5FAFF)
            layout = t.RECT(padding, padding, width - padding, text_bottom)
            draw_text(canvas, text, -1, win.byref(layout), options)
            if footer is not None:
                footer(canvas, text_bottom + max(0, footer_height // 5))
            update = api(u, "UpdateLayeredWindow", t.BOOL, t.HWND, t.HDC,
                         win.POINTER(t.POINT), win.POINTER(t.SIZE), t.HDC,
                         win.POINTER(t.POINT), t.COLORREF, win.POINTER(Blend), t.DWORD)
            if not update(self.hwnd, screen, win.byref(t.POINT(x, y)),
                          win.byref(t.SIZE(width, height)), canvas, win.byref(t.POINT()),
                          0, win.byref(Blend(0, 0, opacity, 0)), 2):
                raise RuntimeError("无法提交菜谱遮罩画面。")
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

    def hide(self):
        if self.hwnd:
            show_window(self.hwnd, 0)

    def close(self):
        if self.hwnd:
            destroy(self.hwnd)
            self.hwnd = None


def service_messages():
    message = t.MSG()
    peek = api(u, "PeekMessageW", t.BOOL, win.POINTER(t.MSG), t.HWND, t.UINT, t.UINT, t.UINT)
    while peek(win.byref(message), None, 0, 0, 1):
        u.TranslateMessage(win.byref(message))
        u.DispatchMessageW(win.byref(message))

_set_dpi_context = api(u, "SetThreadDpiAwarenessContext", t.HANDLE, t.HANDLE)

def configure_dpi():
    return _set_dpi_context(t.HANDLE(-4))

def restore_dpi(previous):
    if previous:
        _set_dpi_context(previous)

def game_is_foreground(hwnd):
    return foreground() == hwnd

def game_exists(hwnd):
    return bool(api(u, "IsWindow", t.BOOL, t.HWND)(hwnd))
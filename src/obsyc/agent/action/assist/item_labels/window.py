"""Native click-through layer. All HWNDs and GDI objects belong to this thread."""

import ctypes as c
from ctypes import wintypes as t
from functools import lru_cache

import cv2
import numpy as np

from obsyc.agent.recipe_hint_window import (
    Overlay,
    api,
    destroy,
    foreground,
    g,
    game_exists,
    get_rect,
    set_position,
    to_screen,
    u,
)

ptr = c.POINTER
create = api(
    u,
    "CreateWindowExW",
    t.HWND,
    t.DWORD,
    t.LPCWSTR,
    t.LPCWSTR,
    t.DWORD,
    c.c_int,
    c.c_int,
    c.c_int,
    c.c_int,
    t.HWND,
    t.HMENU,
    t.HINSTANCE,
    t.LPVOID,
)
focus = api(u, "SetForegroundWindow", t.BOOL, t.HWND)
set_focus = api(u, "SetFocus", t.HWND, t.HWND)
register = api(u, "RegisterHotKey", t.BOOL, t.HWND, c.c_int, t.UINT, t.UINT)
unregister = api(u, "UnregisterHotKey", t.BOOL, t.HWND, c.c_int)
get_text = api(u, "GetWindowTextW", c.c_int, t.HWND, t.LPWSTR, c.c_int)
peek = api(u, "PeekMessageW", t.BOOL, ptr(t.MSG), t.HWND, t.UINT, t.UINT, t.UINT)
cursor = api(u, "GetCursorPos", t.BOOL, ptr(t.POINT))
send = api(u, "SendMessageW", t.LPARAM, t.HWND, t.UINT, t.WPARAM, t.LPARAM)
make_dc = api(g, "CreateCompatibleDC", t.HDC, t.HDC)
delete_dc = api(g, "DeleteDC", t.BOOL, t.HDC)
delete = api(g, "DeleteObject", t.BOOL, t.HGDIOBJ)
select = api(g, "SelectObject", t.HGDIOBJ, t.HDC, t.HGDIOBJ)
make_dib = api(g, "CreateDIBSection", t.HBITMAP, t.HDC, t.LPVOID, t.UINT, ptr(c.c_void_p), t.HANDLE, t.DWORD)
font = api(g, "CreateFontW", t.HFONT, *([c.c_int] * 5), *([t.DWORD] * 8), t.LPCWSTR)
text_color = api(g, "SetTextColor", t.COLORREF, t.HDC, t.COLORREF)
background = api(g, "SetBkMode", c.c_int, t.HDC, c.c_int)
draw = api(u, "DrawTextW", c.c_int, t.HDC, t.LPCWSTR, c.c_int, ptr(t.RECT), t.UINT)
publish = api(
    u,
    "UpdateLayeredWindow",
    t.BOOL,
    t.HWND,
    t.HDC,
    ptr(t.POINT),
    ptr(t.SIZE),
    t.HDC,
    ptr(t.POINT),
    t.COLORREF,
    t.LPVOID,
    t.DWORD,
)


class Bitmap:
    def __init__(self, w, h):
        self.dc = make_dc(None)
        data = c.c_void_p()
        # BITMAPINFOHEADER, negative height for a top-down BGRA surface.
        info = (c.c_int32 * 10)(40, w, -h, 1 | (32 << 16))
        self.handle = make_dib(self.dc, info, 0, c.byref(data), None, 0)
        if not self.handle or data.value is None:
            delete_dc(self.dc)
            raise OSError("无法创建物品名绘图表面")
        self.original = select(self.dc, self.handle)
        self.pixels = np.ctypeslib.as_array((c.c_ubyte * (h * w * 4)).from_address(data.value)).reshape(
            h, w, 4
        )

    def close(self):
        select(self.dc, self.original)
        delete(self.handle)
        delete_dc(self.dc)


@lru_cache(maxsize=256)
def chip(text, color, height, limit, hit):
    # Paint once per appearance. Motion only copies pre-rendered chips.
    pad = max(2, height // 5)
    width = min(limit, max(2 * height, round(len(text) * height * 0.75) + 2 * pad))
    size = max(7, min(round(height * 0.72), (width - 2 * pad) // max(1, len(text))))
    tile = Bitmap(width, height)
    f = font(-size, 0, 0, 0, 700, 0, 0, 0, 1, 0, 0, 4, 0, "Microsoft YaHei UI")
    prior = select(tile.dc, f)
    try:
        pixels = tile.pixels
        pixels.fill(0)
        rgb = bytes.fromhex(color)
        bg = tuple(reversed(rgb))
        rect = (pad, pad), (width - 1 - pad, height - 1 - pad)
        if hit:
            cv2.rectangle(pixels, *rect, (57, 216, 255, 255), 2 * pad, cv2.LINE_AA)
        cv2.rectangle(pixels, *rect, (*bg, 255), 2 * max(1, pad - 2) if hit else 2 * pad, cv2.LINE_AA)
        cv2.rectangle(pixels, *rect, (*bg, 255), -1)
        dark = sum(v * k for v, k in zip(rgb, (299, 587, 114))) > 149000
        text_color(tile.dc, 0x29221E if dark else 0xFFFFFF)
        background(tile.dc, 1)
        alpha = pixels[:, :, 3].copy()
        draw(tile.dc, text, -1, c.byref(t.RECT(0, 0, width, height)), 0x825)
        g.GdiFlush()
        # GDI clears alpha on text; restore it only inside the chip.
        # Preserve the rounded edge coverage while restoring GDI text.
        pixels[:, :, 3] = alpha
        return pixels.copy()
    finally:
        select(tile.dc, prior)
        delete(f)
        tile.close()


def box(hwnd):
    p, r = t.POINT(), t.RECT()
    if get_rect(hwnd, c.byref(r)) and to_screen(hwnd, c.byref(p)) and r.right and r.bottom:
        return p.x, p.y, r.right, r.bottom
    return None


class Window:
    def __init__(self, game):
        self.game = game
        self.layer = Overlay()
        self.editor = None
        self.buffer = None
        self.last = None
        self.query = ""
        self.paused = self.hover = False
        self.keys = set()
        self.conflicts = set()

    def hotkeys(self, mode, pairs):
        wanted = {}
        if foreground() == self.game:
            wanted = {"N": 3, "H": 3}
            if not self.paused and mode in ("S", "E"):
                wanted["F"] = 2
                if pairs:
                    wanted["D"] = 2
        for key in self.keys - wanted.keys():
            unregister(self.layer.hwnd, ord(key))
            self.keys.remove(key)
        self.conflicts.intersection_update(wanted)
        for key in wanted.keys() - self.keys - self.conflicts:
            if register(self.layer.hwnd, ord(key), wanted[key] | 0x4000, ord(key)):
                self.keys.add(key)
            else:
                self.conflicts.add(key)

    def search(self):
        bounds = box(self.game)
        if not bounds or self.editor:
            return
        x, y, w, h = bounds
        self.editor = create(
            0x88, "EDIT", self.query, 0x90800080, x + w // 3, y + h // 9, w // 3, 35, None, None, None, None
        )
        if self.editor:
            send(self.editor, 0xC5, 64, 0)  # EM_SETLIMITTEXT
            focus(self.editor)
            set_focus(self.editor)
            send(self.editor, 0xB1, 0, -1)

    def finish_search(self, restore=False):
        if self.editor:
            active = foreground() == self.editor
            destroy(self.editor)
            self.editor = None
            if restore and active:
                focus(self.game)

    def pump(self, mode, pairs, clear):
        self.hotkeys(mode, pairs)
        msg = t.MSG()
        toggle = False
        # Yield to the stop check even under continuous input.
        for _ in range(64):
            if not peek(c.byref(msg), None, 0, 0, 1):
                break
            if msg.message == 0x312 and msg.hWnd == self.layer.hwnd:
                key = chr(msg.wParam)
                if foreground() != self.game or key not in self.keys:
                    continue
                if key == "N":
                    self.paused = not self.paused
                if key == "H":
                    self.hover = not self.hover
                if key == "F":
                    self.search()
                if key == "D":
                    toggle = not toggle
                continue
            if self.editor and msg.hWnd == self.editor and msg.message == 0x100 and msg.wParam in (13, 27):
                if msg.wParam == 27:
                    self.query = ""
                elif self.query == "/clear":
                    clear()
                    self.query = ""
                self.finish_search(True)
                continue
            u.TranslateMessage(c.byref(msg))
            u.DispatchMessageW(c.byref(msg))
            if self.editor and msg.hWnd == self.editor:
                buf = c.create_unicode_buffer(65)
                get_text(self.editor, buf, len(buf))
                self.query = buf.value.strip()
        if self.editor and foreground() != self.editor:
            self.finish_search()
        return toggle

    def exists(self):
        return game_exists(self.game)

    def active(self):
        hwnd = foreground()
        return hwnd == self.game or (self.editor is not None and hwnd == self.editor)

    def paint(self, area, frame_size, mode, tags, colors):
        client = box(self.game)
        if not tags or not client or self.paused or not self.active():
            self.hide()
            return
        x, y, w, h = client
        sx, sy = w / frame_size[0], h / frame_size[1]
        x, y = x + round(area.x * sx), y + round(area.y * sy)
        width, height = round(area.w * sx), round(area.h * sy)
        sx, sy = width / area.width, height / area.height
        shop = mode in ("G", "N")
        query = self.query.casefold() if not shop else ""
        hover = self.hover and not shop
        if hover:
            p = t.POINT()
            cursor(c.byref(p))
            r = 29 if mode == "B" else 40
            tags = [
                tag for tag in tags if abs((p.x - x) / sx - tag[0]) < r and abs((p.y - y) / sy - tag[1]) < r
            ]
            if not tags:
                self.hide()
                return
        key = (client, area, mode, tags, query, hover)
        if self.last == key:
            return
        offset, dy, limit = {
            "B": (34, 13, 66),
            "S": (54, 18, 83),
            "E": (44, 14, 83),
            "N": (0, 19, 119),
            "G": (0, 23, 180),
        }[mode]
        if hover:
            dy, limit = 20, 164
        pieces = []
        for px, py, name in tags:
            hit = bool(query and query in name.casefold())
            color = "175852" if shop else colors.get(name, "2b302c")
            text = name if hover else name.replace("创想卡·", "卡·")
            badge = chip(text, color, max(11, round(dy * sy)), max(30, round(limit * sx)), hit)
            bh, bw = badge.shape[:2]
            left = max(0, min(width - bw, round(px * sx - bw / 2)))
            top = max(0, min(height - bh, round((py - offset) * sy - bh / 2)))
            if bw <= width and bh <= height:
                pieces.append((left, top, badge, hit))
        if not pieces:
            self.hide()
            return
        x0 = min(p[0] for p in pieces)
        y0 = max(0, min(p[1] for p in pieces) - 9)
        bw = max(a + tile.shape[1] for a, _, tile, _ in pieces) - x0
        bh = max(b + tile.shape[0] for _, b, tile, _ in pieces) - y0
        if self.buffer is None or self.buffer.pixels.shape[:2] != (bh, bw):
            if self.buffer:
                self.buffer.close()
                self.buffer = None
            self.buffer = Bitmap(bw, bh)
        pixels = self.buffer.pixels
        pixels.fill(0)
        for a, b, tile, hit in pieces:
            a, b = a - x0, b - y0
            th, tw = tile.shape[:2]
            pixels[b : b + th, a : a + tw] = tile
            if hit:
                mid = a + tw // 2
                cv2.fillConvexPoly(
                    pixels,
                    np.array([[mid - 6, b - 8], [mid + 6, b - 8], [mid, b - 1]], np.int32),
                    (57, 216, 255, 255),
                )
        blend = (c.c_ubyte * 4)(0, 0, 248, 1)
        if not publish(
            self.layer.hwnd,
            None,
            c.byref(t.POINT(x + x0, y + y0)),
            c.byref(t.SIZE(bw, bh)),
            self.buffer.dc,
            c.byref(t.POINT()),
            0,
            blend,
            2,
        ):
            raise OSError("无法显示物品名")
        set_position(self.layer.hwnd, t.HWND(-1), 0, 0, 0, 0, 0x53)
        self.last = key

    def hide(self):
        if self.last is not None:
            self.layer.hide()
            self.last = None

    def close(self):
        self.finish_search()
        for key in self.keys:
            unregister(self.layer.hwnd, ord(key))
        if self.buffer:
            self.buffer.close()
        self.layer.close()

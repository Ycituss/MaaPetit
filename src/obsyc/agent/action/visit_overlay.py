"""Temporary, non-activating Windows controls for one neighbor visit run."""

from __future__ import annotations

import sys
import threading
from dataclasses import dataclass
from queue import Empty, SimpleQueue


# F6 never changes meaning after a submission. Leaving a result unverified
# is a deliberate mouse action and is never bound to the retry shortcut.
_KEYS = {"pause": 0x74, "continue": 0x74, "resume": 0x74, "retry": 0x75, "done": 0x76}

DONE = ("done", "完成→")
RETRY = ("retry", "重做")
PENDING = ("pending", "待核实→")
CONTINUE = ("continue", "继续")
RUN_ACTIONS = (("pause", "暂停"), RETRY, DONE)
SUBMITTED_ACTIONS = (RUN_ACTIONS[0], DONE)
EXITING_ACTIONS = (RUN_ACTIONS[0],)


def action_label(title, action):
    key, label = action
    return "已接受→" if key == "done" and title.endswith(" · 委托") else label


def paused_actions(actions):
    if actions == EXITING_ACTIONS:
        return (CONTINUE,)
    return (CONTINUE, RETRY if "retry" in dict(actions) else PENDING, DONE)


@dataclass(frozen=True)
class Panel:
    title: str
    detail: str
    actions: tuple[tuple[str, str], ...] = ()


class VisitOverlay:
    def __init__(self, game=None):
        self.game = game
        self.panel = Panel("友邻任务", "正在准备")
        self.commands: SimpleQueue[tuple[Panel, str]] = SimpleQueue()
        self.closed = threading.Event()
        self.ready = threading.Event()
        self.error = ""
        self.thread = threading.Thread(target=self._run, daemon=True, name="neighbor-controls")

    def start(self):
        if sys.platform != "win32":
            return False
        self.thread.start()
        if self.ready.wait(4) and not self.closed.is_set():
            return True
        self.closed.set()
        return False

    def close(self):
        self.closed.set()
        if self.thread.is_alive():
            self.thread.join(timeout=1)

    def show(self, title, detail, actions=()):
        buttons = tuple((action[0], action_label(title, action)) for action in actions)
        self.panel = Panel(title, detail, buttons)

    def command(self, timeout: float = 0.0) -> str | None:
        # A click belongs to the exact displayed panel, never to the next activity.
        while True:
            try:
                panel, action = self.commands.get(timeout=timeout) if timeout else self.commands.get_nowait()
                timeout = 0.0
            except Empty:
                return None
            if panel is self.panel:
                return action

    def _run(self):
        try:
            _window(self)
        except Exception as exc:
            self.error = str(exc)
        finally:
            self.closed.set()
            self.ready.set()


def _window(control):
    import ctypes as c
    from ctypes import wintypes as w

    from obsyc.agent.recipe_hint_window import (
        Overlay, api, configure_dpi, g, game_is_foreground, get_rect, restore_dpi, service_messages,
        set_position, to_screen, u,
    )

    # Use a private DLL handle for the callback signatures.
    user = c.WinDLL("user32", use_last_error=True)
    pointer = c.c_ssize_t
    proc = c.WINFUNCTYPE(pointer, w.HWND, w.UINT, w.WPARAM, w.LPARAM)
    subclass = api(user, "SetWindowLongPtrW", pointer, w.HWND, c.c_int, pointer)
    forward = api(user, "CallWindowProcW", pointer, pointer, w.HWND, w.UINT, w.WPARAM, w.LPARAM)
    fill = api(u, "FillRect", c.c_int, w.HDC, c.POINTER(w.RECT), w.HBRUSH)
    brush = api(g, "CreateSolidBrush", w.HBRUSH, w.COLORREF)
    delete = api(g, "DeleteObject", w.BOOL, w.HGDIOBJ)
    color = api(g, "SetTextColor", w.COLORREF, w.HDC, w.COLORREF)
    draw = api(u, "DrawTextW", c.c_int, w.HDC, w.LPCWSTR, c.c_int, c.POINTER(w.RECT), w.UINT)
    register = api(user, "RegisterHotKey", w.BOOL, w.HWND, c.c_int, w.UINT, w.UINT)
    unregister = api(user, "UnregisterHotKey", w.BOOL, w.HWND, c.c_int)
    wait_messages = api(user, "MsgWaitForMultipleObjectsEx", w.DWORD,
                        w.DWORD, w.LPVOID, w.DWORD, w.DWORD, w.DWORD)
    hotkeys = {}
    focused = False

    def release_keys():
        for vk in hotkeys:
            unregister(hwnd, vk)
        hotkeys.clear()

    class MonitorInfo(c.Structure):
        _fields_ = [("size", w.DWORD), ("screen", w.RECT), ("work", w.RECT), ("flags", w.DWORD)]

    window_rect = api(user, "GetWindowRect", w.BOOL, w.HWND, c.POINTER(w.RECT))
    nearest = api(user, "MonitorFromRect", w.HANDLE, c.POINTER(w.RECT), w.DWORD)
    monitor_info = api(user, "GetMonitorInfoW", w.BOOL, w.HANDLE, c.POINTER(MonitorInfo))

    def fit_window(hwnd, x, y):
        # The paused panel may be taller than the running one. Keep both buttons visible.
        rect = w.RECT()
        info = MonitorInfo()
        info.size = c.sizeof(info)
        if window_rect(hwnd, c.byref(rect)) and monitor_info(nearest(c.byref(rect), 2), c.byref(info)):
            area = info.work
            if anchored:
                y = center_y - (rect.bottom - rect.top) // 2
            x = max(area.left, min(x, area.right - (rect.right - rect.left)))
            y = max(area.top, min(y, area.bottom - (rect.bottom - rect.top)))
        set_position(hwnd, w.HWND(-1), x, y, 0, 0, 0x0051)  # show, no resize or activation
        return x, y

    boxes = []
    shown = pressed = None
    queued = painted = None

    def submit(action):
        nonlocal queued
        if shown is not None and shown is control.panel and queued is None:
            queued = action
            control.commands.put((shown, action))

    old = 0

    def hit(x, y):
        return next((i for i, r in enumerate(boxes)
                     if r.left <= x < r.right and r.top <= y < r.bottom), None)

    @proc
    def process(hwnd, msg, wp, lp):
        nonlocal pressed
        x, y = c.c_short(lp).value, c.c_short(lp >> 16).value
        if msg == 0x312:  # WM_HOTKEY, delivered to this window only
            if (shown is not None and shown is control.panel and wp in hotkeys
                    and not control.closed.is_set() and game_is_foreground(control.game)):
                submit(hotkeys[wp])
            return 0
        if msg == 0x21:  # WM_MOUSEACTIVATE
            return 3
        if msg == 0x84:  # HTCAPTION outside the controls allows dragging.
            point = w.POINT()
            to_screen(hwnd, c.byref(point))
            return 1 if hit(x - point.x, y - point.y) is not None else 2
        if msg == 0x201:
            pressed = shown, hit(x, y)
            return 0
        if msg == 0x202:
            index = hit(x, y)
            if (shown is not None and shown is control.panel and index is not None
                    and pressed == (shown, index)):
                submit(shown.actions[index][0])
            pressed = None
            return 0
        if msg == 0x10:
            return 0
        return forward(old, hwnd, msg, wp, lp)

    def footer(dc, top):
        boxes.clear()
        if not shown:
            return
        gap = round(8 * scale)
        span = (width - 28 + gap) // max(1, len(shown.actions))
        for i, (action, caption) in enumerate(shown.actions):
            vk = _KEYS.get(action)
            if action == queued:
                caption = "暂停中…" if action == "pause" else "处理中…"
            elif vk is not None and vk in hotkeys:
                caption = f"F{vk - 0x6F} {caption}"
            left = 14 + i * span
            rect = w.RECT(left, top, left + span - gap, top + round(44 * scale))
            boxes.append(rect)
            handle = brush(0xBDE6FF if i == 0 else 0x50413D)
            try:
                fill(dc, c.byref(rect), handle)
            finally:
                delete(handle)
            color(dc, 0x29201F if i == 0 else 0xF5FAFF)
            draw(dc, caption, -1, c.byref(rect), 0x825)

    dpi = configure_dpi()
    layer = None
    try:
        # Read the DPI after entering the same per-monitor context as the surface.
        layer = Overlay(interactive=True)
        system_dpi = user.GetDpiForSystem() if hasattr(user, "GetDpiForSystem") else 96
        game_dpi = (api(user, "GetDpiForWindow", w.UINT, w.HWND)(control.game)
                    if control.game and hasattr(user, "GetDpiForWindow") else 0)
        scale = (game_dpi or system_dpi) / 96
        width, size = round(368 * scale), round(18 * scale)
        hwnd = layer.hwnd
        old = subclass(hwnd, -4, c.cast(process, c.c_void_p).value)
        if not old:
            raise c.WinError(c.get_last_error())
        anchored = True
        padding = round(16 * scale)
        area = w.RECT()
        x = y = center_y = 0
        while not control.closed.is_set():
            service_messages()
            active = bool(control.game and game_is_foreground(control.game))
            panel = control.panel
            if shown is not panel or active != focused or queued != painted:
                refresh_keys = shown is not panel or active != focused
                if shown is not panel:
                    queued = None
                painted = queued
                focused = active
                if refresh_keys:
                    release_keys()
                # Use absolute coordinates. ClientToScreen adds the window offset
                # to its input, so reusing a previous screen point doubles it.
                if shown is not None and window_rect(hwnd, c.byref(area)):
                    if (area.left, area.top) != (x, y):
                        anchored = False  # Preserve the user's drag across panel changes.
                    x, y = area.left, area.top
                if anchored:
                    origin = w.POINT()
                    if (control.game and get_rect(control.game, c.byref(area))
                            and to_screen(control.game, c.byref(origin))):
                        x = origin.x + max(0, area.right - width - padding)
                        center_y = origin.y + area.bottom // 2
                    else:
                        x = max(0, user.GetSystemMetrics(0) - width - padding)
                        center_y = user.GetSystemMetrics(1) // 2
                    y = center_y - round(60 * scale)
                shown, pressed = panel, None
                if focused and refresh_keys:
                    for action, _ in shown.actions:
                        vk = _KEYS.get(action)
                        # MOD_NOREPEAT prevents a held key from activating a later panel.
                        if vk is not None and register(hwnd, vk, 0x4000, vk):
                            hotkeys[vk] = action
                layer.draw_surface(x, y, width, size, f"Obsyc   ·   {shown.title}\n{shown.detail}",
                                   footer=footer, footer_height=round(58 * scale) if shown.actions else 0,
                                   opacity=235)
                x, y = fit_window(hwnd, x, y)
                control.ready.set()
            # Wake on mouse and hotkey messages, with a short timeout for worker changes.
            wait_messages(0, None, 16, 0x04FF, 4)
    finally:
        if layer is not None:
            release_keys()
            if old:
                subclass(layer.hwnd, -4, old)
            layer.close()
        restore_dpi(dpi)

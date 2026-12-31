"""Foreground Win32 click and wheel with a borrowed cursor: L1's second way to send an input.

This package's own copy of ``action.recipe_explore.native_inventory_input`` (854ebd5e), so that
module can be deleted without touching this package. Only ``runtime_adapter`` calls it.
"""

from __future__ import annotations

import sys


def native_input(rt, x, y, wheel=0):
    """Click, or turn the wheel by ``wheel``, in the foreground game through mouse_guard.

    True only when it was sent; False on anything but Windows and whenever the cursor is not
    where the game expects it."""
    from obsyc.agent.daily.runtime import Runtime

    if sys.platform != "win32" or not isinstance(rt, Runtime) or rt.stopped:
        return False
    from obsyc.agent.navigation.controller import send_mouse
    import ctypes
    from ctypes import wintypes

    rt._foreground_guard(require_foreground=True)
    adapter = rt._foreground_input()
    viewport = rt._input_viewport()
    if not adapter.foreground():
        return False
    point = adapter._window_point_coords(*viewport.to_capture(x, y), ref_size=viewport.frame_size)
    if not point:
        return False
    _, sx, sy, _, _ = point
    u = adapter.user32
    with adapter._borrowed_cursor(sx, sy, enabled=True, lease_ms=900) as cursor_ok:
        if not cursor_ok:
            return False
        with adapter._per_monitor_dpi():
            rt.sleep(.08 if wheel else .18)
            pos = wintypes.POINT()
            if (rt.stopped or not adapter.foreground() or not u.GetCursorPos(ctypes.byref(pos))
                    or abs(pos.x - sx) > 3 or abs(pos.y - sy) > 3
                    or u.WindowFromPoint(pos) != adapter.hwnd):
                rt.log(f"鼠标未停在游戏目标位置，预期 ({sx}, {sy})，实际 ({pos.x}, {pos.y})。")
                return False
            cursor_ok.renew(600)
            ok = send_mouse(u, 0x0800, data=wheel) if wheel else adapter.click_mouse(0, seconds=.12)
    rt.sleep(.25 if wheel else .45)
    return ok

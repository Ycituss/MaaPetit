"""Tests for foreground cursor-bounds confinement in `relative_camera` and `mouse_down` (Issue #120)."""
from __future__ import annotations

import ctypes
from ctypes import wintypes
from types import SimpleNamespace
import unittest
from unittest import mock

from obsyc.agent.navigation import controller as ctrl_mod
from obsyc.agent.navigation.controller import (
    ForegroundInput,
    LinuxForegroundInput,
    Win32ForegroundInput,
    relative_camera,
)
from obsyc.agent.navigation.models import NavigationError


class _Job:
    def __init__(self, succeeded: bool = True) -> None:
        self.succeeded = succeeded

    def wait(self):
        return self


class _FakeWin32User32:
    """In-memory Win32 user32 mock tracking cursor position, clip rect, and call order."""

    def __init__(
        self,
        *,
        hwnd: int = 0x1001,
        client_origin: tuple[int, int] = (0, 31),
        client_size: tuple[int, int] = (1920, 1080),
        monitor_rect: tuple[int, int, int, int] = (0, 0, 1920, 1080),
        work_rect: tuple[int, int, int, int] = (0, 0, 1920, 1040),
        cursor: tuple[int, int] = (960, 540),
        initial_clip: tuple[int, int, int, int] = (0, 0, 1920, 1080),
        clip_cursor_ok: bool = True,
        set_cursor_ok: bool = True,
        foreground_hwnd: int | None = None,
    ) -> None:
        self.hwnd = hwnd
        self.client_origin = client_origin
        self.client_size = client_size
        self.monitor_rect = monitor_rect
        self.work_rect = work_rect
        self.cursor = list(cursor)
        self.clip: tuple[int, int, int, int] | None = initial_clip
        self.clip_cursor_ok = clip_cursor_ok
        self.set_cursor_ok = set_cursor_ok
        self.foreground_hwnd = hwnd if foreground_hwnd is None else foreground_hwnd
        self.events: list[tuple] = []

        # Allow ForegroundInput.__init__ argtypes/restype attribute assignments.
        for name in (
            "GetForegroundWindow",
            "SetForegroundWindow",
            "BringWindowToTop",
            "ShowWindow",
            "GetWindowThreadProcessId",
            "AttachThreadInput",
            "IsWindowVisible",
            "IsWindow",
            "IsIconic",
            "MapVirtualKeyW",
            "PostMessageW",
            "SendMessageTimeoutW",
            "GetClientRect",
            "ClientToScreen",
            "GetCursorPos",
            "SetCursorPos",
            "ClipCursor",
            "GetClipCursor",
            "MonitorFromWindow",
            "GetMonitorInfoW",
            "SetThreadDpiAwarenessContext",
            "GetWindowTextLengthW",
            "GetWindowTextW",
            "GetClassNameW",
            "SendInput",
        ):
            setattr(self, name, self._make_callable(name))

    def _make_callable(self, name: str):
        impl = getattr(self, f"_impl_{name}", None)

        def _fn(*args):
            if impl is not None:
                return impl(*args)
            return 1

        return _fn

    def _impl_IsWindow(self, hwnd):
        return 1 if int(hwnd) == self.hwnd else 0

    def _impl_IsIconic(self, _hwnd):
        return 0

    def _impl_GetForegroundWindow(self):
        return self.foreground_hwnd

    def _impl_GetClassNameW(self, _hwnd, buf, _n):
        buf.value = "UnityWndClass"
        return len(buf.value)

    def _impl_GetWindowTextLengthW(self, _hwnd):
        return len("星布谷地")

    def _impl_GetWindowTextW(self, _hwnd, buf, _n):
        buf.value = "星布谷地"
        return len(buf.value)

    def _impl_SetThreadDpiAwarenessContext(self, ctx):
        return ctx

    def _impl_GetClientRect(self, _hwnd, rect_ptr):
        rect = rect_ptr._obj
        rect.left = 0
        rect.top = 0
        rect.right = self.client_size[0]
        rect.bottom = self.client_size[1]
        return 1

    def _impl_ClientToScreen(self, _hwnd, pt_ptr):
        pt = pt_ptr._obj
        pt.x += self.client_origin[0]
        pt.y += self.client_origin[1]
        return 1

    def _impl_MonitorFromWindow(self, _hwnd, _flags):
        return 1

    def _impl_GetMonitorInfoW(self, _hmon, mi_ptr):
        mi = mi_ptr._obj
        mi.rcMonitor.left, mi.rcMonitor.top, mi.rcMonitor.right, mi.rcMonitor.bottom = self.monitor_rect
        mi.rcWork.left, mi.rcWork.top, mi.rcWork.right, mi.rcWork.bottom = self.work_rect
        return 1

    def _impl_GetCursorPos(self, pt_ptr):
        pt = pt_ptr._obj
        pt.x = self.cursor[0]
        pt.y = self.cursor[1]
        return 1

    def _impl_SetCursorPos(self, x: int, y: int):
        self.events.append(("SetCursorPos", int(x), int(y)))
        if not self.set_cursor_ok:
            return 0
        self.cursor[0] = int(x)
        self.cursor[1] = int(y)
        return 1

    def _impl_GetClipCursor(self, rect_ptr):
        if self.clip is None:
            return 0
        rect = rect_ptr._obj
        rect.left, rect.top, rect.right, rect.bottom = self.clip
        return 1

    def _impl_ClipCursor(self, rect_ptr):
        if rect_ptr is None:
            self.events.append(("ClipCursor", None))
            if not self.clip_cursor_ok:
                return 0
            self.clip = self.monitor_rect
            return 1
        rect = rect_ptr._obj
        box = (int(rect.left), int(rect.top), int(rect.right), int(rect.bottom))
        self.events.append(("ClipCursor", box))
        if not self.clip_cursor_ok:
            return 0
        self.clip = box
        # Mirror Win32 ClipCursor clamping the current cursor inside the new rect.
        if box[0] < box[2] and box[1] < box[3]:
            self.cursor[0] = max(box[0], min(box[2] - 1, self.cursor[0]))
            self.cursor[1] = max(box[1], min(box[3] - 1, self.cursor[1]))
        return 1

    def apply_relative_motion(self, dx: int, dy: int) -> None:
        nx = self.cursor[0] + int(dx)
        ny = self.cursor[1] + int(dy)
        if self.clip is not None and self.clip[0] < self.clip[2] and self.clip[1] < self.clip[3]:
            nx = max(self.clip[0], min(self.clip[2] - 1, nx))
            ny = max(self.clip[1], min(self.clip[3] - 1, ny))
        self.cursor[0] = nx
        self.cursor[1] = ny

    def _impl_SendInput(self, _count, inp_ptr, _size):
        mouse = inp_ptr._obj.payload.mouse
        self.events.append(("SendInput", int(mouse.dwFlags), int(mouse.dx), int(mouse.dy), tuple(self.cursor)))
        if int(mouse.dwFlags) & 0x0001:
            self.apply_relative_motion(int(mouse.dx), int(mouse.dy))
        return 1


def _make_win32_adapter(user32: _FakeWin32User32, *, controller=None) -> Win32ForegroundInput:
    adapter = object.__new__(Win32ForegroundInput)
    adapter.controller = controller or SimpleNamespace()
    adapter.stopped = lambda: False
    adapter.ready = lambda: True
    adapter.held = set()
    adapter.buttons = set()
    adapter._bg_left_held = False
    adapter._bg_left_lparam = 0
    adapter.platform_mode = "win32"
    adapter.supports_background_window_messages = True
    adapter.hwnd = user32.hwnd
    adapter.user32 = user32
    adapter.kernel32 = None
    adapter.capture_requires_foreground = False
    return adapter


class TestForegroundCursorBounds(unittest.TestCase):
    def test_safe_cursor_bounds_excludes_bottom_taskbar_and_insets_edges(self) -> None:
        u32_win = _FakeWin32User32(
            client_origin=(0, 31),
            client_size=(1920, 1080),
            monitor_rect=(0, 0, 1920, 1080),
            work_rect=(0, 0, 1920, 1040),
        )
        adapter_win = _make_win32_adapter(u32_win)
        self.assertEqual(adapter_win._safe_cursor_bounds(), (4, 35, 1916, 1032))

        # Fullscreen foreground spans full monitor, still inset away from monitor seam / auto-hide taskbar.
        u32_fs = _FakeWin32User32(
            client_origin=(0, 0),
            client_size=(2560, 1600),
            monitor_rect=(0, 0, 2560, 1600),
            work_rect=(0, 0, 2560, 1552),
        )
        adapter_fs = _make_win32_adapter(u32_fs)
        self.assertEqual(adapter_fs._safe_cursor_bounds(), (4, 4, 2556, 1596))

        # Window completely hidden behind taskbar has no safe bounds.
        u32_hidden = _FakeWin32User32(
            client_origin=(0, 1045),
            client_size=(1280, 720),
            monitor_rect=(0, 0, 1920, 1080),
            work_rect=(0, 0, 1920, 1040),
        )
        self.assertIsNone(_make_win32_adapter(u32_hidden)._safe_cursor_bounds())

    def test_relative_camera_clips_unconfined_cursor_and_restores_prev_clip(self) -> None:
        u32 = _FakeWin32User32(
            cursor=(960, 900),
            initial_clip=(0, 0, 1920, 1080),
        )
        adapter = _make_win32_adapter(u32)
        seen_during_move: list[tuple] = []

        class _Ctrl:
            def post_relative_move(self, dx: int, dy: int):
                seen_during_move.append(("before", u32.clip, tuple(u32.cursor)))
                u32.apply_relative_motion(dx, dy)
                seen_during_move.append(("after", u32.clip, tuple(u32.cursor)))
                return _Job(True)

        with (
            mock.patch.object(ctrl_mod, "ForegroundInput", return_value=adapter),
            mock.patch("obsyc.agent.task_control.active_session", return_value=None),
        ):
            self.assertTrue(relative_camera(_Ctrl(), 0, 240))

        # Must clip to safe bounds strictly above taskbar, never warp in-bounds cursor, and restore clip.
        self.assertEqual(seen_during_move[0][1], (4, 35, 1916, 1032))
        self.assertEqual(seen_during_move[1][2], (960, 1031))
        self.assertEqual(u32.clip, (0, 0, 1920, 1080))
        self.assertEqual(
            u32.events,
            [
                ("ClipCursor", (4, 35, 1916, 1032)),
                ("ClipCursor", (0, 0, 1920, 1080)),
            ],
        )

        # Even if post_relative_move raises, ClipCursor must still be restored.
        u32.events.clear()

        class _BoomCtrl:
            def post_relative_move(self, _dx: int, _dy: int):
                raise RuntimeError("ipc dropped")

        with (
            mock.patch.object(ctrl_mod, "ForegroundInput", return_value=adapter),
            mock.patch("obsyc.agent.task_control.active_session", return_value=None),
            self.assertRaises(RuntimeError),
        ):
            relative_camera(_BoomCtrl(), 120, 0)
        self.assertEqual(u32.clip, (0, 0, 1920, 1080))
        self.assertEqual(u32.events[-1], ("ClipCursor", (0, 0, 1920, 1080)))

    def test_relative_camera_preserves_unity_locked_center_clip_without_interference(self) -> None:
        # Real Unity CursorLockMode.Locked clips to a degenerate 0x0 center point (1280, 800, 1280, 800).
        u32 = _FakeWin32User32(
            client_origin=(0, 0),
            client_size=(2560, 1600),
            monitor_rect=(0, 0, 2560, 1600),
            work_rect=(0, 0, 2560, 1552),
            cursor=(1280, 800),
            initial_clip=(1280, 800, 1280, 800),
        )
        adapter = _make_win32_adapter(u32)

        class _Ctrl:
            def post_relative_move(self, _dx: int, _dy: int):
                return _Job(True)

        with (
            mock.patch.object(ctrl_mod, "ForegroundInput", return_value=adapter),
            mock.patch("obsyc.agent.task_control.active_session", return_value=None),
        ):
            self.assertTrue(relative_camera(_Ctrl(), -240, 0))

        self.assertEqual(u32.events, [], "must not touch ClipCursor or SetCursorPos when Unity already locked cursor")
        self.assertEqual(u32.clip, (1280, 800, 1280, 800))

    def test_relative_camera_falls_back_to_recenter_when_clip_cursor_denied(self) -> None:
        # Simulate Windows ERROR_ACCESS_DENIED on ClipCursor while cursor is unlocked near bottom edge.
        u32 = _FakeWin32User32(
            cursor=(960, 1010),
            initial_clip=(0, 0, 1920, 1080),
            clip_cursor_ok=False,
        )
        adapter = _make_win32_adapter(u32)
        positions_during_move: list[tuple[int, int]] = []

        class _Ctrl:
            def post_relative_move(self, dx: int, dy: int):
                u32.apply_relative_motion(dx, dy)
                positions_during_move.append(tuple(u32.cursor))
                return _Job(True)

        with (
            mock.patch.object(ctrl_mod, "ForegroundInput", return_value=adapter),
            mock.patch("obsyc.agent.task_control.active_session", return_value=None),
        ):
            # Downward +240 from y=1010 would hit the Windows taskbar (y=1040..1080):
            # must pre-center to (960, 533) before moving so cursor lands at (960, 773).
            self.assertTrue(relative_camera(_Ctrl(), 0, 240))
            self.assertEqual(positions_during_move[-1], (960, 773))
            self.assertLess(u32.cursor[1], 1032)

            # A huge horizontal swing (dx=1500) that still leaves safe bounds even from center
            # must be pulled back inside safe bounds in `finally`.
            self.assertTrue(relative_camera(_Ctrl(), 1500, 0))
            self.assertEqual(tuple(u32.cursor), (960, 533))

    def test_relative_camera_win32_send_mouse_fallback_also_confines_cursor(self) -> None:
        u32 = _FakeWin32User32(
            cursor=(960, 950),
            initial_clip=(0, 0, 1920, 1080),
        )
        adapter = _make_win32_adapter(u32)

        class _FailingNativeCtrl:
            def post_relative_move(self, _dx: int, _dy: int):
                return _Job(False)

        with (
            mock.patch.object(ctrl_mod, "ForegroundInput", return_value=adapter),
            mock.patch("obsyc.agent.task_control.active_session", return_value=None),
        ):
            self.assertTrue(relative_camera(_FailingNativeCtrl(), 0, 240))

        self.assertEqual(tuple(u32.cursor), (960, 1031))
        self.assertEqual(u32.clip, (0, 0, 1920, 1080))
        send_events = [e for e in u32.events if e[0] == "SendInput"]
        self.assertEqual(len(send_events), 1)
        self.assertEqual(send_events[0][1:4], (0x0001, 0, 240))

    def test_mouse_down_keeps_in_bounds_cursor_and_recenters_escaped_taskbar_cursor(self) -> None:
        u32 = _FakeWin32User32(cursor=(960, 500))
        adapter = _make_win32_adapter(u32)

        with mock.patch("obsyc.agent.task_control.active_session", return_value=None):
            # 1. Cursor already inside safe bounds -> presses without warping cursor.
            adapter.mouse_down(0)
            self.assertEqual(u32.events, [("SendInput", 0x0002, 0, 0, (960, 500))])
            adapter.buttons.clear()
            u32.events.clear()

            # 2. Cursor sitting on Windows taskbar (y=1060) -> recenters to (960, 533) BEFORE pressing!
            u32.cursor = [960, 1060]
            adapter.mouse_down(0)
            self.assertEqual(
                u32.events,
                [
                    ("SetCursorPos", 960, 533),
                    ("SendInput", 0x0002, 0, 0, (960, 533)),
                ],
            )
            adapter.buttons.clear()
            u32.events.clear()

            # 3. If SetCursorPos fails while cursor is on taskbar -> abort safely instead of clicking taskbar.
            u32.cursor = [960, 1060]
            u32.set_cursor_ok = False
            with self.assertRaises(NavigationError):
                adapter.mouse_down(0)
            self.assertEqual(u32.events, [("SetCursorPos", 960, 533)])
            self.assertFalse(adapter.buttons)

    def test_linux_platform_skips_win32_cursor_confinement_cleanly(self) -> None:
        adapter = object.__new__(LinuxForegroundInput)
        adapter.platform_mode = "linux"
        adapter.user32 = None
        adapter.hwnd = None
        with adapter._confined_cursor_to_game(dx=240, dy=240):
            pass


if __name__ == "__main__":
    unittest.main()

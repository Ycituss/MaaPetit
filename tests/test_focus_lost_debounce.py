from __future__ import annotations

from contextlib import contextmanager
import unittest
from unittest.mock import patch

from obsyc.agent import task_control as tc_mod
from obsyc.agent.navigation.controller import (
    ForegroundInput,
    LinuxForegroundInput,
    Win32ForegroundInput,
)


class _FakeClock:
    def __init__(self, start: float = 10.0) -> None:
        self.now = start
        self.on_sleep = None

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds
        if self.on_sleep is not None:
            self.on_sleep()


class _FakeTasker:
    def __init__(self) -> None:
        self.stopping = False
        self.post_stop_calls = 0

    def post_stop(self) -> None:
        self.post_stop_calls += 1


class _FakeContext:
    def __init__(self, *, focus_lost_mode: str = "pause") -> None:
        self.tasker = _FakeTasker()
        self.notifications: list[str] = []
        self.focus_lost_mode = focus_lost_mode

    def run_task(self, node_name: str, override: dict | None = None) -> None:
        if node_name == "Obsyc_Daily_Message" and isinstance(override, dict):
            msg = override.get("Obsyc_Daily_Message", {}).get("focus", {}).get("Node.Action.Starting")
            if isinstance(msg, str):
                self.notifications.append(msg)

    def get_node_data(self, name: str) -> dict:
        if name == "Obsyc_FocusLost":
            return {"action": {"param": {"custom_action_param": {"mode": self.focus_lost_mode}}}}
        return {}


class _FakeInput:
    def __init__(self, clock: _FakeClock) -> None:
        self.clock = clock
        self.release_times: list[float] = []

    def release(self) -> None:
        self.release_times.append(self.clock.now)


class _FakeAdapter:
    capture_requires_foreground = False

    def __init__(self, clock: _FakeClock, context: _FakeContext, *, hwnd: int = 0xB0B64) -> None:
        self.clock = clock
        self.context = context
        self.hwnd = hwnd
        self.is_foreground = True
        self.is_minimized = False
        self.closed_at: float | None = None
        self.fg_info_sequence: list[dict[str, object]] = []
        self._fg_info_index = 0

    def window_alive(self) -> bool:
        return self.closed_at is None or self.clock.now < self.closed_at

    def foreground(self) -> bool:
        return self.is_foreground

    def minimized(self) -> bool:
        return self.is_minimized

    def stopped(self) -> bool:
        return self.context.tasker.stopping

    def foreground_window_info(self) -> dict[str, object]:
        if not self.fg_info_sequence:
            return {
                "expected_hwnd": self.hwnd,
                "expected_minimized": self.is_minimized,
                "fg_hwnd": None,
                "fg_class": None,
                "fg_pid": None,
                "fg_process": None,
            }
        idx = min(self._fg_info_index, len(self.fg_info_sequence) - 1)
        self._fg_info_index += 1
        return dict(self.fg_info_sequence[idx])


class FocusLostDebounceTests(unittest.TestCase):
    @contextmanager
    def _patched_runtime(self, clock: _FakeClock):
        logged: list[tuple[str, str | None]] = []
        with (
            patch.object(tc_mod.wall_time, "monotonic", clock.monotonic),
            patch.object(tc_mod.wall_time, "sleep", clock.sleep),
            patch.object(
                tc_mod,
                "write_message",
                side_effect=lambda text, display: logged.append((text, display)) or True,
            ),
        ):
            yield logged

    def _make_session(self, *, focus_lost_mode: str = "pause") -> tuple[_FakeContext, tc_mod.ForegroundSession]:
        context = _FakeContext(focus_lost_mode=focus_lost_mode)
        session = tc_mod.ForegroundSession(context)
        session.mark_started()
        return context, session

    def test_transient_focus_glitch_is_ignored_without_pause_or_release(self) -> None:
        clock = _FakeClock(start=10.0)
        context, session = self._make_session()
        inputs = _FakeInput(clock)
        session.register(inputs)
        adapter = _FakeAdapter(clock, context)
        adapter.is_foreground = False
        adapter.fg_info_sequence = [
            {
                "expected_hwnd": 0xB0B64,
                "expected_minimized": False,
                "fg_hwnd": 0x2222,
                "fg_class": "Windows.UI.Core.CoreWindow",
                "fg_pid": 4242,
                "fg_process": "TextInputHost.exe",
            }
        ]
        # Focus returns after 50ms (below FOCUS_LOST_DEBOUNCE=150ms), matching issue #197.
        clock.on_sleep = lambda: setattr(adapter, "is_foreground", clock.now >= 10.05)

        with self._patched_runtime(clock) as logged:
            session.wait(adapter)

        self.assertEqual(context.notifications, [])
        self.assertEqual(inputs.release_times, [])
        self.assertEqual(session.generation, 0)
        self.assertEqual(session.paused_seconds, 0.0)
        self.assertFalse(session.waiting)
        self.assertEqual(len(logged), 1)
        detail, display = logged[0]
        self.assertIsNone(display)
        self.assertIn("短暂失焦已自动忽略", detail)
        self.assertIn("0xB0B64", detail)
        self.assertIn("0x2222", detail)
        self.assertIn("Windows.UI.Core.CoreWindow", detail)
        self.assertIn("TextInputHost.exe", detail)
        self.assertIn("pid=4242", detail)
        self.assertEqual(session.evidence.observations[-1]["kind"], "focus_lost_debounced")

    def test_sustained_focus_loss_confirms_after_debounce_and_logs_diagnostics(self) -> None:
        clock = _FakeClock(start=10.0)
        context, session = self._make_session()
        inputs = _FakeInput(clock)
        session.register(inputs)
        adapter = _FakeAdapter(clock, context)
        adapter.is_foreground = False
        adapter.fg_info_sequence = [
            {
                "expected_hwnd": 0xB0B64,
                "expected_minimized": False,
                "fg_hwnd": None,
                "fg_class": None,
                "fg_pid": None,
                "fg_process": None,
            },
            {
                "expected_hwnd": 0xB0B64,
                "expected_minimized": False,
                "fg_hwnd": 0x3333,
                "fg_class": "Chrome_WidgetWin_1",
                "fg_pid": 8888,
                "fg_process": "QQ.exe",
            },
        ]
        clock.on_sleep = lambda: setattr(adapter, "is_foreground", clock.now >= 20.0)

        with self._patched_runtime(clock) as logged:
            session.wait(adapter)

        self.assertEqual(len(inputs.release_times), 1)
        self.assertAlmostEqual(inputs.release_times[0], 10.0 + tc_mod.FOCUS_LOST_DEBOUNCE, delta=1e-6)
        self.assertEqual(
            context.notifications,
            [
                "游戏已离开前台，任务暂停；切回星布谷地后自动继续。",
                "游戏已回到前台，任务继续。",
            ],
        )
        self.assertEqual(session.generation, 1)
        self.assertAlmostEqual(session.paused_seconds, 10.15, delta=0.2)
        self.assertFalse(session.waiting)
        self.assertEqual(len(logged), 1)
        detail, display = logged[0]
        self.assertIsNone(display)
        self.assertIn("确认游戏已离开前台", detail)
        self.assertIn("fg_hwnd=none", detail)
        self.assertIn("fg_hwnd=0x3333", detail)
        self.assertIn("Chrome_WidgetWin_1", detail)
        self.assertIn("QQ.exe", detail)
        self.assertEqual(session.evidence.observations[-1]["kind"], "focus_lost")

    def test_minimized_window_skips_debounce_and_pauses_immediately(self) -> None:
        clock = _FakeClock(start=10.0)
        context, session = self._make_session()
        inputs = _FakeInput(clock)
        session.register(inputs)
        adapter = _FakeAdapter(clock, context)
        adapter.is_foreground = False
        adapter.is_minimized = True
        adapter.fg_info_sequence = [
            {
                "expected_hwnd": 0xB0B64,
                "expected_minimized": True,
                "fg_hwnd": 0x4444,
                "fg_class": "Shell_TrayWnd",
                "fg_pid": 1200,
                "fg_process": "explorer.exe",
            }
        ]

        def _on_sleep() -> None:
            if clock.now >= 12.0:
                adapter.is_minimized = False
                adapter.is_foreground = True

        clock.on_sleep = _on_sleep

        with self._patched_runtime(clock) as logged:
            session.wait(adapter)

        # Minimized windows enter pause right at t=10.0 with zero debounce wait.
        self.assertEqual(inputs.release_times, [10.0])
        self.assertEqual(len(logged), 1)
        self.assertIn("持续 0ms", logged[0][0])
        self.assertIn("minimized=true", logged[0][0])

    def test_stop_during_debounce_raises_without_false_focus_lost_notification(self) -> None:
        clock = _FakeClock(start=10.0)
        context, session = self._make_session()
        inputs = _FakeInput(clock)
        session.register(inputs)
        adapter = _FakeAdapter(clock, context)
        adapter.is_foreground = False
        clock.on_sleep = lambda: setattr(context.tasker, "stopping", clock.now >= 10.05)

        with self._patched_runtime(clock) as logged:
            with self.assertRaises(tc_mod.TaskStopped):
                session.wait(adapter)
            self.assertAlmostEqual(session.active_seconds(), clock.now - session.paused_seconds)

        self.assertEqual(context.notifications, [])
        self.assertEqual(inputs.release_times, [])
        self.assertEqual(logged, [])
        self.assertFalse(session.waiting)

    def test_window_close_during_debounce_stops_queue_immediately(self) -> None:
        clock = _FakeClock(start=10.0)
        context, session = self._make_session()
        adapter = _FakeAdapter(clock, context)
        adapter.is_foreground = False
        adapter.closed_at = 10.05

        with self._patched_runtime(clock):
            with self.assertRaises(tc_mod.GameWindowClosed):
                session.wait(adapter)

        self.assertEqual(context.tasker.post_stop_calls, 1)
        self.assertFalse(session.waiting)

    def test_return_mode_skips_refocus_key_on_transient_glitch(self) -> None:
        clock = _FakeClock(start=10.0)
        context, session = self._make_session(focus_lost_mode="return")
        adapter = _FakeAdapter(clock, context)
        refocus_calls: list[int] = []

        class _Controller:
            def post_key_up(self, vk: int):
                refocus_calls.append(vk)
                return type("_Job", (), {"wait": lambda self: type("_Res", (), {"succeeded": True})()})()

        adapter.controller = _Controller()
        adapter.is_foreground = False
        clock.on_sleep = lambda: setattr(adapter, "is_foreground", clock.now >= 10.075)

        with self._patched_runtime(clock):
            session.wait(adapter)

        self.assertEqual(refocus_calls, [])
        self.assertEqual(context.notifications, [])
        self.assertEqual(session.generation, 0)


class ForegroundWindowInfoTests(unittest.TestCase):
    def _make_win32_adapter(self, user32, kernel32, *, hwnd: int = 0xB0B64) -> ForegroundInput:
        adapter = Win32ForegroundInput.__new__(Win32ForegroundInput)
        adapter.platform_mode = "win32"
        adapter.hwnd = hwnd
        adapter.user32 = user32
        adapter.kernel32 = kernel32
        return adapter

    def test_extracts_process_basename_and_closes_handle(self) -> None:
        closed_handles: list[int] = []

        class _FakeUser32:
            def IsIconic(self, _hwnd: int) -> int:
                return 0

            def GetForegroundWindow(self) -> int:
                return 0x1234

            def GetClassNameW(self, _hwnd: int, buf, _max_len: int) -> int:
                buf.value = "Windows.UI.Core.CoreWindow"
                return len(buf.value)

            def GetWindowThreadProcessId(self, _hwnd: int, pid_ptr) -> int:
                pid_ptr._obj.value = 9876
                return 1

        class _FakeKernel32:
            def OpenProcess(self, access: int, inherit: bool, pid: int) -> int:
                assert access == 0x1000
                assert inherit is False
                assert pid == 9876
                return 777

            def QueryFullProcessImageNameW(self, handle: int, _flags: int, buf, size_ptr) -> int:
                assert handle == 777
                full_path = r"C:\Users\SecretUsername\AppData\Local\TextInputHost.exe"
                buf.value = full_path
                size_ptr._obj.value = len(full_path)
                return 1

            def CloseHandle(self, handle: int) -> int:
                closed_handles.append(handle)
                return 1

        adapter = self._make_win32_adapter(_FakeUser32(), _FakeKernel32())
        info = adapter.foreground_window_info()

        self.assertEqual(
            info,
            {
                "expected_hwnd": 0xB0B64,
                "expected_minimized": False,
                "fg_hwnd": 0x1234,
                "fg_class": "Windows.UI.Core.CoreWindow",
                "fg_pid": 9876,
                "fg_process": "TextInputHost.exe",
            },
        )
        self.assertNotIn("SecretUsername", str(info))
        self.assertEqual(closed_handles, [777])

    def test_handles_null_foreground_hwnd_and_open_process_denied(self) -> None:
        class _NullFgUser32:
            def IsIconic(self, _hwnd: int) -> int:
                return 0

            def GetForegroundWindow(self) -> int:
                return 0

            def GetClassNameW(self, *_args) -> int:
                raise AssertionError("GetClassNameW must not be called for null hwnd")

        class _UnusedKernel32:
            def OpenProcess(self, *_args) -> int:
                raise AssertionError("OpenProcess must not be called for null hwnd")

        adapter_null = self._make_win32_adapter(_NullFgUser32(), _UnusedKernel32())
        self.assertEqual(
            adapter_null.foreground_window_info(),
            {
                "expected_hwnd": 0xB0B64,
                "expected_minimized": False,
                "fg_hwnd": None,
                "fg_class": None,
                "fg_pid": None,
                "fg_process": None,
            },
        )

        class _DeniedUser32:
            def IsIconic(self, _hwnd: int) -> int:
                return 0

            def GetForegroundWindow(self) -> int:
                return 0x5678

            def GetClassNameW(self, _hwnd: int, buf, _max_len: int) -> int:
                buf.value = "ApplicationFrameWindow"
                return len(buf.value)

            def GetWindowThreadProcessId(self, _hwnd: int, pid_ptr) -> int:
                pid_ptr._obj.value = 5432
                return 1

        class _DeniedKernel32:
            def OpenProcess(self, *_args) -> int:
                return 0

            def CloseHandle(self, *_args) -> int:
                raise AssertionError("CloseHandle must not be called when OpenProcess fails")

        adapter_denied = self._make_win32_adapter(_DeniedUser32(), _DeniedKernel32())
        self.assertEqual(
            adapter_denied.foreground_window_info(),
            {
                "expected_hwnd": 0xB0B64,
                "expected_minimized": False,
                "fg_hwnd": 0x5678,
                "fg_class": "ApplicationFrameWindow",
                "fg_pid": 5432,
                "fg_process": None,
            },
        )

    def test_linux_adapter_returns_platform_metadata_without_win32_calls(self) -> None:
        adapter = LinuxForegroundInput.__new__(LinuxForegroundInput)
        adapter.platform_mode = "linux"
        adapter.controller = type("_Ctrl", (), {"connected": True})()
        adapter.user32 = None
        adapter.kernel32 = None
        adapter.hwnd = None

        self.assertEqual(
            adapter.foreground_window_info(),
            {"platform": "linux", "connected": True},
        )


if __name__ == "__main__":
    unittest.main()

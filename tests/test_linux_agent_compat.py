"""Linux 跨平台适配：控制器输入、会话存活检查与 Windows 专属功能降级。"""
from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from obsyc.agent import client_config
from obsyc.agent import task_control as tc_mod
from obsyc.agent.daily.runtime import Runtime
from obsyc.agent.navigation.controller import (
    ForegroundInput,
    is_linux_controller_info,
    relative_camera,
)

ROOT = Path(__file__).resolve().parents[1]


class _Job:
    def __init__(self, succeeded: bool = True) -> None:
        self.succeeded = succeeded

    def wait(self):
        return self


class _FakeController:
    def __init__(self, connected: bool = True, succeeded: bool = True) -> None:
        self.info = {"type": "linux"}
        self.connected = connected
        self.succeeded = succeeded
        self.calls: list[tuple] = []

    def post_touch_down(self, x, y, contact=0):
        self.calls.append(("touch_down", x, y, contact))
        return _Job(self.succeeded)

    def post_touch_up(self, contact=0):
        self.calls.append(("touch_up", contact))
        return _Job(self.succeeded)

    def post_touch_move(self, x, y, contact=0):
        self.calls.append(("touch_move", x, y, contact))
        return _Job(self.succeeded)

    def post_key_down(self, key):
        self.calls.append(("key_down", key))
        return _Job(self.succeeded)

    def post_key_up(self, key):
        self.calls.append(("key_up", key))
        return _Job(self.succeeded)

    def post_click_key(self, key):
        self.calls.append(("click_key", key))
        return _Job(self.succeeded)

    def post_click(self, x, y):
        self.calls.append(("click", x, y))
        return _Job(self.succeeded)

    def post_swipe(self, x1, y1, x2, y2, duration, contact=0):
        self.calls.append(("swipe", x1, y1, x2, y2, duration))
        return _Job(self.succeeded)

    def post_scroll(self, dx, dy):
        self.calls.append(("scroll", dx, dy))
        return _Job(self.succeeded)

    def post_relative_move(self, dx, dy):
        self.calls.append(("relative", dx, dy))
        return _Job(self.succeeded)

    def post_input_text(self, text):
        self.calls.append(("text", text))
        return _Job(self.succeeded)


class _Tasker:
    def __init__(self) -> None:
        self.stopping = False
        self.post_stop_calls = 0

    def post_stop(self) -> None:
        self.post_stop_calls += 1


class _Context:
    def __init__(self) -> None:
        self.tasker = _Tasker()

    def get_node_data(self, _name):
        return {}

    def run_task(self, *_args, **_kwargs):
        pass


@unittest.skipIf(os.name == "nt", "Linux controller bindings")
class LinuxForegroundInputTests(unittest.TestCase):
    def _adapter(self, *, connected: bool = True, succeeded: bool = True) -> ForegroundInput:
        self.controller = _FakeController(connected, succeeded)
        return ForegroundInput(self.controller, lambda: False, bindings=object())

    def test_linux_controller_binds_without_win32_state(self) -> None:
        adapter = self._adapter()
        self.assertEqual(adapter.platform_mode, "linux")
        self.assertFalse(adapter.supports_background_window_messages)
        self.assertIsNone(adapter.user32)
        self.assertIsNone(adapter.hwnd)
        self.assertFalse(adapter.capture_requires_foreground)
        self.assertTrue(adapter.window_alive())
        self.assertTrue(adapter.foreground())
        self.assertTrue(adapter.capturable())
        self.assertFalse(adapter.minimized())

    def test_disconnected_linux_controller_reads_as_closed(self) -> None:
        adapter = self._adapter(connected=False)
        self.assertFalse(adapter.window_alive())
        self.assertFalse(adapter.foreground())
        self.assertFalse(adapter.capturable())
        from obsyc.agent.navigation.models import GameWindowClosed

        with self.assertRaises(GameWindowClosed):
            adapter.check()

        class _BrokenConnController:
            info = {"type": "linux"}

            @property
            def connected(self):
                raise RuntimeError("ipc disconnected")

        broken = ForegroundInput(_BrokenConnController(), lambda: False, bindings=object())
        self.assertFalse(broken.window_alive())

    def test_mouse_uses_center_touch_down_and_paired_up(self) -> None:
        adapter = self._adapter()
        adapter.mouse_down(0)
        adapter.mouse_up(0)
        self.assertEqual(
            self.controller.calls,
            [("touch_down", 640, 360, 0), ("touch_up", 0)],
        )
        self.assertFalse(adapter.buttons)

    def test_linux_rejects_side_buttons_instead_of_mapping_to_left(self) -> None:
        from obsyc.agent.navigation.models import NavigationError

        adapter = self._adapter()
        for button in (3, 4):
            with self.assertRaises(NavigationError):
                adapter.mouse_down(button)
        self.assertEqual(self.controller.calls, [])
        self.assertFalse(adapter.buttons)

    def test_key_pulse_and_background_click_forward_to_controller(self) -> None:
        adapter = self._adapter()
        self.assertTrue(adapter.click_window_key(65, seconds=.01))
        self.assertEqual(
            self.controller.calls,
            [("key_down", 65), ("key_up", 65)],
        )

        self.controller.calls.clear()
        self.assertTrue(adapter.click_window_pos(100, 200, seconds=.01, hold_alt=True))
        self.assertEqual(
            self.controller.calls,
            [("key_down", 18), ("click", 100, 200), ("key_up", 18)],
        )

        self.controller.calls.clear()
        self.assertTrue(adapter.click_window_pos(100.6, 200.4, seconds=.01))
        self.assertEqual(self.controller.calls, [("click", 101, 200)])

        self.controller.calls.clear()
        self.assertTrue(adapter.pulse_key_brief_focus(77))
        self.assertEqual(self.controller.calls, [("click_key", 77)])

    def test_swipe_and_scroll_use_touch_and_scroll_api(self) -> None:
        adapter = self._adapter()
        self.assertTrue(adapter.swipe_window_pos((200, 300), (400, 300), duration_ms=100))
        self.assertEqual(self.controller.calls[0][0], "swipe")

        self.controller.calls.clear()
        self.assertTrue(adapter.scroll_window_pos(640, 360, 0, -120))
        self.assertIn(("scroll", 0, -120), self.controller.calls)

    def test_background_hold_is_rejected_and_release_is_noop(self) -> None:
        adapter = self._adapter()
        self.assertFalse(adapter.bg_left_down())
        self.assertTrue(adapter.bg_left_up())
        self.assertEqual(self.controller.calls, [])

    def test_release_helpers_never_touch_win32_state(self) -> None:
        adapter = self._adapter()
        adapter.held = {65}
        adapter.buttons = {0}
        adapter.release_key(65)
        adapter.release_mouse(0)
        self.assertIn(("key_up", 65), self.controller.calls)
        self.assertIn(("touch_up", 0), self.controller.calls)
        self.assertFalse(adapter.held)
        self.assertFalse(adapter.buttons)

        self.controller.calls.clear()
        adapter.force_key_up(66)
        adapter.force_mouse_up(1)
        self.assertEqual(self.controller.calls, [("key_up", 66), ("touch_up", 1)])

        # Failed release on Linux must not issue a redundant second IPC call.
        failing_adapter = self._adapter(succeeded=False)
        failing_adapter.held = {67}
        failing_adapter.buttons = {2}
        failing_adapter.release_key(67)
        failing_adapter.release_mouse(2)
        self.assertEqual(self.controller.calls, [("key_up", 67), ("touch_up", 2)])
        self.assertFalse(failing_adapter.held)
        self.assertFalse(failing_adapter.buttons)

    def test_relative_camera_prefers_native_and_rejects_win32_fallback(self) -> None:
        controller = _FakeController()
        self.assertTrue(relative_camera(controller, 12, 0))
        self.assertEqual(controller.calls, [("relative", 12, 0)])

        failing = _FakeController(succeeded=False)
        self.assertFalse(relative_camera(failing, 12, 0))

    def test_non_linux_info_is_rejected(self) -> None:
        controller = _FakeController()
        controller.info = {"type": "win32", "hwnd": 1}
        with self.assertRaises(Exception):
            ForegroundInput(controller, lambda: False, bindings=object())

    def test_linux_info_detection(self) -> None:
        self.assertTrue(is_linux_controller_info({"type": "linux"}))
        self.assertTrue(is_linux_controller_info({"type": "WlRoots"}))
        self.assertFalse(is_linux_controller_info({"type": "win32"}))
        self.assertFalse(is_linux_controller_info(None))


@unittest.skipIf(os.name == "nt", "Linux controller bindings")
class LinuxSessionWaitTests(unittest.TestCase):
    def test_session_wait_uses_adapter_liveness_not_user32(self) -> None:
        controller = _FakeController()
        adapter = ForegroundInput(controller, lambda: False, bindings=object())
        context = _Context()
        session = tc_mod.ForegroundSession(context)
        # Must not raise AttributeError on adapter.user32 == None.
        session.wait(adapter, require_foreground=True)
        self.assertTrue(session.started)

    def test_runtime_disables_background_messages_on_linux(self) -> None:
        runtime = Runtime.__new__(Runtime)
        runtime.allow_background = True
        adapter = ForegroundInput(_FakeController(), lambda: False, bindings=object())
        runtime._input = adapter
        self.assertFalse(runtime._use_background_input())


class ClientConfigLinuxTests(unittest.TestCase):
    def test_linux_foreground_inputs(self) -> None:
        for method in ("Libei", "UInput", "Wlr"):
            self.assertTrue(client_config.supports_foreground_inputs(
                {"type": "Linux", "linux": {"input": method}}
            ))
        self.assertFalse(client_config.supports_foreground_inputs(
            {"type": "Linux", "linux": {"input": "Unknown"}}
        ))
        self.assertFalse(client_config.supports_foreground_inputs({"type": "Linux"}))

    def test_win32_behavior_unchanged(self) -> None:
        self.assertTrue(client_config.supports_foreground_inputs({
            "type": "Win32", "win32": {"mouse": "Seize", "keyboard": "Seize"},
        }))
        self.assertFalse(client_config.supports_foreground_inputs({
            "type": "Win32", "win32": {"mouse": "Seize", "keyboard": "Message"},
        }))


@unittest.skipIf(os.name == "nt", "Linux downgrade paths")
class WindowsOnlyFeatureDowngradeTests(unittest.TestCase):
    def test_mouse_guard_short_circuits_without_win32_apis(self) -> None:
        from obsyc.agent import mouse_guard

        self.assertIsNone(mouse_guard._apis())
        self.assertTrue(mouse_guard.yield_for_user_idle())
        with mouse_guard.guarded_borrowed_cursor(10, 10) as lease:
            self.assertFalse(lease)

    def test_claim_tasks_falls_back_to_post_input_text(self) -> None:
        import numpy as np
        from obsyc.agent.action import claim_tasks

        self.assertIsNone(claim_tasks._get_clipboard_text())
        self.assertFalse(claim_tasks._set_clipboard_text("code"))

        typed: list[str] = []

        class FakeRuntime:
            stopped = False

            def __init__(self, *_args, **_kwargs) -> None:
                self.controller = SimpleNamespace(
                    post_input_text=lambda text: typed.append(text) or _Job()
                )

            def log(self, *_args, **_kwargs) -> None:
                pass

            def capture(self, **_kwargs):
                return np.zeros((720, 1280, 3), dtype=np.uint8)

            def find_text(self, keys, **_kwargs):
                keys = (keys,) if isinstance(keys, str) else tuple(keys)
                if "请输入兑换码" in keys or "兑换提示" in keys:
                    return SimpleNamespace(box=(0, 0, 10, 10))
                return None

            def click(self, *_args, **_kwargs) -> None:
                pass

            def click_text(self, *_args, **_kwargs):
                return None

            def wait_for_text(self, *_args, **_kwargs):
                return SimpleNamespace(box=(0, 0, 10, 10))

            def ocr(self, **_kwargs):
                return [SimpleNamespace(text="兑换成功")]

            def sleep(self, _seconds) -> None:
                pass

        argv = SimpleNamespace(
            custom_action_param="{}",
            node_name="obsyc.redeem_codes",
            task_detail=SimpleNamespace(task_id=1),
        )
        with (
            patch.object(claim_tasks, "Runtime", FakeRuntime),
            patch.object(claim_tasks, "_load_builtin_redeem_codes", return_value=["CODE"]),
            patch.object(claim_tasks, "_load_done_redeem_codes", return_value=set()),
            patch.object(claim_tasks, "_wait_redeem_submit_ready"),
            patch.object(claim_tasks, "_mark_redeem_code_done"),
            patch.object(claim_tasks, "_finish_phone_subpage"),
        ):
            self.assertTrue(claim_tasks.RedeemCodesAction().run(object(), argv))
        self.assertEqual(typed, ["CODE"])

    def test_close_game_reports_unsupported_platform(self) -> None:
        from obsyc.agent.action import close_game

        messages: list[str] = []

        class FakeRuntime:
            def __init__(self, *_args, **_kwargs) -> None:
                pass

            def log(self, text: str, **_kwargs) -> None:
                messages.append(text)

        argv = SimpleNamespace(
            custom_action_param="{}",
            node_name="obsyc.close_game",
            task_detail=SimpleNamespace(task_id=1),
        )
        with patch.object(close_game, "Runtime", FakeRuntime), \
             patch.object(close_game.sys, "platform", "linux"), \
             patch.object(close_game.os, "name", "posix"):
            self.assertFalse(close_game.CloseGameAction().run(object(), argv))
        self.assertTrue(any("Windows" in message for message in messages))

    def test_start_game_action_uses_controller_connection(self) -> None:
        from obsyc.agent.action import start_game

        alive = SimpleNamespace(controller=SimpleNamespace(connected=True))
        dead = SimpleNamespace(controller=SimpleNamespace(connected=False))
        self.assertTrue(start_game._is_hwnd_alive(alive))
        self.assertFalse(start_game._is_hwnd_alive(dead))

    def test_start_game_bootstrap_skips_win32_enumeration(self) -> None:
        from obsyc.agent import start_game

        with patch.object(start_game.sys, "platform", "linux"), \
             patch.object(start_game.os, "name", "posix"):
            self.assertFalse(start_game.focus_window(1))
            self.assertIsNone(start_game.game_window())


class InterfaceLinuxBindingTests(unittest.TestCase):
    def test_interface_exposes_linux_controllers(self) -> None:
        interface = json.loads((ROOT / "interface.json").read_text(encoding="utf-8"))
        self.assertIn("linux", interface["agent_OS"])
        controllers = interface["controller"]
        self.assertEqual(controllers[0]["name"], "petit_windows")
        self.assertEqual(controllers[0]["type"], "Win32")

        by_name = {item["name"]: item for item in controllers}
        gamescope = by_name["petit_linux_gamescope"]
        self.assertEqual(gamescope["type"], "Linux")
        self.assertEqual(gamescope["linux"]["screencap"], "PipeWire")
        self.assertEqual(gamescope["linux"]["pipewire_source"], "Gamescope")
        self.assertEqual(gamescope["linux"]["input"], "Libei")
        self.assertIs(gamescope["linux"]["use_win32_vk_code"], True)

        portal = by_name["petit_linux_portal"]
        self.assertEqual(portal["linux"]["pipewire_source"], "Portal")
        self.assertEqual(portal["linux"]["input"], "UInput")

        self.assertEqual(
            interface["resource"][0]["controller"],
            ["petit_windows", "petit_linux_gamescope", "petit_linux_portal", "petit_macos"],
        )

    def test_task_bindings_keep_windows_only_tasks_hidden(self) -> None:
        expected = ["petit_windows", "petit_linux_gamescope", "petit_linux_portal", "petit_macos"]
        windows_only = {"recipe_explore", "star_visit"}
        for filename in ("Routine.json", "Fishing.json", "Cooking.json", "TreeChopping.json", "Daily.json"):
            data = json.loads((ROOT / "tasks" / filename).read_text(encoding="utf-8"))
            for task in data["task"]:
                controllers = ["petit_windows"] if task["name"] in windows_only else expected
                self.assertEqual(task["controller"], controllers, f"{filename}:{task['name']}")

        for filename in ("StartGame.json", "CloseGame.json"):
            data = json.loads((ROOT / "tasks" / filename).read_text(encoding="utf-8"))
            entries = data.get("task") or data.get("pretask") or []
            self.assertTrue(entries, filename)
            for task in entries:
                for linux_ctrl in ("petit_linux_gamescope", "petit_linux_portal"):
                    self.assertNotIn(linux_ctrl, task["controller"], filename)

    def test_start_game_task_uses_the_packaged_module(self) -> None:
        from importlib.util import find_spec

        data = json.loads((ROOT / "tasks" / "StartGame.json").read_text(encoding="utf-8"))
        self.assertNotIn("pretask", data)
        task = next(item for item in data["task"] if item["name"] == "start_game")
        self.assertEqual(task["entry"], "Obsyc_StartGame")
        self.assertEqual(task["group"], ["game_control"])
        self.assertEqual(task["controller"], ["petit_windows", "petit_macos"])
        self.assertTrue(task["default_check"])
        self.assertIsNotNone(find_spec("obsyc.agent.start_game"))

    def test_linux_controller_i18n_keys_exist(self) -> None:
        expected = {
            f"controller.{name}.{field}"
            for name in ("petit_linux_gamescope", "petit_linux_portal")
            for field in ("label", "description")
        }
        for locale in ("zh_cn.json", "en_us.json"):
            values = json.loads((ROOT / "resource" / "i18n" / locale).read_text(encoding="utf-8"))
            self.assertTrue(expected <= set(values), locale)
            for key in expected:
                self.assertTrue(values[key].strip(), key)


if __name__ == "__main__":
    unittest.main()

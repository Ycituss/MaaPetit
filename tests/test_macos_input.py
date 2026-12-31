"""Native input protocol checks; every physical event is mocked."""
from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import TestCase, mock
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from obsyc.agent.game_keys import Binding
from obsyc.agent.mac import pointer, window
from obsyc.agent.mac.controller import MacController
from obsyc.agent.mac.input import MacForegroundInput
from obsyc.agent.navigation.controller import adapt_controller, relative_camera
from obsyc.agent.task_control import ForegroundSession, TaskStopped


class TestMacInput(TestCase):
    def setUp(self):
        self.identity = {"kCGWindowNumber": 42, "kCGWindowOwnerPID": 123,
                         "kCGWindowName": "星布谷地", "kCGWindowIsOnscreen": True}
        for name, value in (("window_info", self.identity), ("foreground", True),
                            ("on_screen", True), ("bounds", (100, 200, 1280, 720))):
            patcher = mock.patch.object(window, name, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.inner = SimpleNamespace(info={"type": "macos", "window_id": 42})
        self.controller = MacController(self.inner)
        self.input = MacForegroundInput(self.controller, lambda: False)

    def test_cursor_click_uses_command_then_releases_it(self):
        from obsyc.agent.daily.runtime import Runtime
        from obsyc.agent.game_keys import GameKeys

        self.controller.frame_size = (1280, 720)
        rt = Runtime.__new__(Runtime)
        rt.controller = self.controller
        rt.allow_background = False
        rt.game_keys = GameKeys()
        events = mock.Mock()
        with (
            mock.patch.object(rt, "_foreground_guard"),
            mock.patch.object(rt, "sleep"),
            mock.patch.object(pointer, "key", events.key),
            mock.patch.object(pointer, "move", return_value=True),
            mock.patch.object(pointer, "button", events.button),
        ):
            for click in (rt.click, self.input.click_window_pos):
                events.reset_mock()
                self.assertTrue(click(120, 32, hold_alt=True))
                self.assertEqual(events.mock_calls, [
                    mock.call.key(55, True), mock.call.button(0, True),
                    mock.call.button(0, False), mock.call.key(55, False),
                ])
            events.reset_mock()
            rt.sleep.side_effect = TaskStopped("cancel")
            with self.assertRaises(TaskStopped):
                rt.click(120, 32, hold_alt=True)
            self.assertEqual(events.mock_calls, [mock.call.key(55, True), mock.call.key(55, False)])
            self.assertFalse(self.controller.held)
            self.assertEqual(self.controller.cursor_modifier(0x11), 0x11)
            self.controller.post_key_down(0x12)
            self.controller.post_key_up(0x12)
            events.key.assert_called_with(58, False)

    def test_repeated_scene_press_release_never_moves_cursor(self):
        with mock.patch.object(pointer, "button", return_value=True) as send, mock.patch.object(pointer, "move") as move:
            for _ in range(2):
                self.input._down(Binding("mouse", 0))
                self.input._up(Binding("mouse", 0))
            self.assertEqual(send.call_args_list, [mock.call(0, True), mock.call(0, False)]*2)
            self.assertFalse(self.input.buttons)
            move.assert_not_called()

    def test_stop_and_focus_loss_do_not_block_release(self):
        with mock.patch.object(pointer, "button", return_value=True), mock.patch.object(pointer, "key", return_value=True) as key:
            self.input._down(Binding("key", 0x57))
            self.input.mouse_down(4)
            self.input.stopped = lambda: True
            window.foreground.return_value = False
            self.input.release()
            key.assert_called_with(13, False)
            self.assertFalse(self.input.held or self.input.buttons)

    def test_failed_press_is_not_held_and_failed_release_is_retryable(self):
        with mock.patch.object(pointer, "button", return_value=False):
            self.assertFalse(self.controller.scene_down().succeeded)
            self.assertFalse(self.controller.buttons)

        with mock.patch.object(pointer, "button", side_effect=[True, False, True]):
            self.controller.scene_down()
            self.assertFalse(self.controller.post_touch_up().succeeded)
            self.assertEqual(self.controller.buttons, {0})
            self.assertTrue(self.controller.post_touch_up().succeeded)
            self.assertFalse(self.controller.buttons)

    def test_release_all_attempts_other_inputs_after_one_error(self):
        self.controller.held = {0x57}
        self.controller.buttons = {0}
        with mock.patch.object(pointer, "key", side_effect=RuntimeError("channel unavailable")), mock.patch.object(pointer, "button", return_value=True) as button:
            self.controller.release_all()
            button.assert_called_once_with(0, False)
            self.assertEqual(self.controller.held, {0x57})
            self.assertFalse(self.controller.buttons)

    def test_completed_swipe_reports_failed_release_and_retains_held_state(self):
        self.controller.frame_size = (1280, 720)
        with mock.patch.object(pointer, "button", side_effect=[True, False]), mock.patch.object(pointer, "move", return_value=True), mock.patch("obsyc.agent.mac.controller.time.monotonic", side_effect=[0, 1]):
            self.assertFalse(self.controller.post_swipe(100, 200, 300, 400).succeeded)
            self.assertEqual(self.controller.buttons, {0})
        with mock.patch.object(pointer, "button", return_value=True):
            self.controller.release_all()
            self.assertFalse(self.controller.buttons)

    def test_unfocused_input_is_rejected(self):
        window.foreground.return_value = False
        self.controller.frame_size = (1280, 720)
        with mock.patch.object(pointer, "button") as button, mock.patch.object(pointer, "key") as key:
            self.assertFalse(self.controller.scene_down().succeeded)
            self.assertFalse(self.controller.post_key_down(0x57).succeeded)
            self.assertFalse(self.controller.post_click(600, 300).succeeded)
            button.assert_not_called()
            key.assert_not_called()

    def test_camera_keeps_the_existing_stop_guard(self):
        self.controller.stopped = lambda: True
        with mock.patch.object(pointer, "relative_move") as move:
            self.assertFalse(relative_camera(self.controller, 100, 0))
            move.assert_not_called()

    def test_capture_job_uses_property_and_tracks_retina_pixels(self):
        reads = []
        frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
        class FakeInner:
            info = {"type": "macos", "window_id": 42}
            def post_screencap(self):
                return SimpleNamespace(wait=lambda: None, succeeded=True)
            @property
            def cached_image(self):
                reads.append(1)
                return frame
        self.controller = MacController(FakeInner())
        self.controller.post_screencap().wait()
        self.assertIs(self.controller.cached_image, frame)
        self.assertEqual(len(reads), 1)
        self.assertEqual(self.controller.to_global(1280, 720), (740, 560))
        window.bounds.return_value = (300, 400, 1152, 720)
        self.controller.frame_size = (1152, 720)
        self.assertEqual(self.controller.to_global(576, 360), (876, 760))

    def test_reused_window_id_with_different_owner_is_dead(self):
        window.window_info.return_value = dict(self.identity, kCGWindowOwnerPID=456)
        self.assertFalse(self.controller.window_alive())

    def test_factory_only_adapts_native_mac_controller(self):
        with mock.patch("sys.platform", "darwin"):
            self.assertIsInstance(adapt_controller(self.inner), MacController)
            adb = SimpleNamespace(info={"type": "adb"})
            self.assertIs(adapt_controller(adb), adb)
        with mock.patch("sys.platform", "linux"):
            self.assertIs(adapt_controller(self.inner), self.inner)

    def test_focus_pause_uses_platform_contract_and_releases_input(self):
        with mock.patch("obsyc.agent.task_control.display_profile", return_value="Windowed16x9"):
            session = ForegroundSession(SimpleNamespace(get_node_data=lambda _n: {}))
        session.mark_started()
        session.register(self.input)
        session.stopped = mock.Mock(side_effect=[False, False, True])
        session.notify = mock.Mock()
        session._returns_to_game = lambda: False
        window.foreground.return_value = False
        with mock.patch("obsyc.agent.task_control.FOCUS_LOST_DEBOUNCE", 0.0), \
             mock.patch.object(self.input, "release") as release:
            with self.assertRaises(TaskStopped):
                session.wait(self.input, require_foreground=True)
            release.assert_called_once()
        self.assertFalse(session.waiting)


class TestMacFocus(TestCase):
    def test_same_pid_different_window_does_not_receive_input(self):
        windows = [
            {"kCGWindowNumber": 2, "kCGWindowOwnerPID": 12, "kCGWindowLayer": 0, "kCGWindowIsOnscreen": True},
            {"kCGWindowNumber": 1, "kCGWindowOwnerPID": 12, "kCGWindowLayer": 0, "kCGWindowIsOnscreen": True},
        ]
        by_id = {w["kCGWindowNumber"]: w for w in windows}
        above = {2: [], 1: windows[:1]}
        with mock.patch.object(window, "window_info", side_effect=lambda wid: by_id.get(wid)), \
             mock.patch.object(window, "windows_above", side_effect=lambda wid: above.get(wid, [])):
            with mock.patch.object(window, "frontmost_pid", return_value=12):
                self.assertFalse(window.foreground(1))
                self.assertTrue(window.foreground(2))
            with mock.patch.object(window, "frontmost_pid", return_value=99):
                self.assertFalse(window.foreground(2))

    def test_elevated_fullscreen_layer_counts_as_foreground_only_for_frontmost_pid(self):
        windows = [
            {"kCGWindowNumber": 7683, "kCGWindowOwnerPID": 37879, "kCGWindowLayer": 26, "kCGWindowIsOnscreen": True},
            {"kCGWindowNumber": 7, "kCGWindowOwnerPID": 626, "kCGWindowLayer": 20, "kCGWindowIsOnscreen": True},
            {"kCGWindowNumber": 7860, "kCGWindowOwnerPID": 50310, "kCGWindowLayer": 0, "kCGWindowIsOnscreen": True},
        ]
        by_id = {w["kCGWindowNumber"]: w for w in windows}
        above = {7683: [], 7860: windows[:2]}
        with mock.patch.object(window, "window_info", side_effect=lambda wid: by_id.get(wid)), \
             mock.patch.object(window, "windows_above", side_effect=lambda wid: above.get(wid, [])):
            with mock.patch.object(window, "frontmost_pid", return_value=37879):
                self.assertTrue(window.foreground(7683))
            with mock.patch.object(window, "frontmost_pid", return_value=50310):
                self.assertFalse(window.foreground(7683))
                self.assertTrue(window.foreground(7860))

    def test_raise_window_activates_running_application(self):
        info = {"kCGWindowNumber": 7683, "kCGWindowOwnerPID": 37879, "kCGWindowName": "星布谷地"}
        running_app = mock.Mock()
        appkit = SimpleNamespace(
            NSRunningApplication=SimpleNamespace(
                runningApplicationWithProcessIdentifier_=mock.Mock(return_value=running_app)
            ),
            NSApplicationActivateIgnoringOtherApps=2,
        )
        fake_ax = SimpleNamespace(
            AXUIElementCreateApplication=mock.Mock(return_value="ax_app"),
            AXUIElementSetAttributeValue=mock.Mock(return_value=0),
            AXUIElementPerformAction=mock.Mock(return_value=0),
        )
        with mock.patch.object(window, "window_info", return_value=info), \
             mock.patch.object(window, "AX", fake_ax), \
             mock.patch.object(window, "AppKit", appkit), \
             mock.patch.object(window, "_attribute", return_value=["ax_win"]), \
             mock.patch.object(window, "_matches", return_value=True):
            self.assertTrue(window.raise_window(7683))
        appkit.NSRunningApplication.runningApplicationWithProcessIdentifier_.assert_called_once_with(37879)
        running_app.activateWithOptions_.assert_called_once_with(2)

    def test_long_relative_camera_motion_stays_inside_window(self):
        events = []
        quartz = SimpleNamespace(CGWarpMouseCursorPosition=lambda point: 0)
        with mock.patch.object(pointer, "Q", quartz), mock.patch.object(pointer, "cursor", return_value=(500, 300)), mock.patch.object(pointer, "move", side_effect=lambda x, y, **kwargs: events.append((x, y, kwargs)) or True):
            self.assertTrue(pointer.relative_move(1500, -240, (100, 200, 800, 450), held=0))
        self.assertTrue(all(100 <= x < 900 and 200 <= y < 650 for x, y, _ in events))
        self.assertEqual(sum(e[2]["delta"][0] for e in events), 1500)
        self.assertEqual(sum(e[2]["delta"][1] for e in events), -240)
        self.assertTrue(all(e[2]["held"] == 0 for e in events))

    def test_is_macos_controller_info_accepts_native_and_scstream_custom_proxy(self):
        from obsyc.agent.navigation.controller import is_macos_controller_info

        self.assertTrue(is_macos_controller_info({"type": "macos", "window_id": 7683}))
        self.assertTrue(is_macos_controller_info({
            "type": "custom",
            "window_id": 7683,
            "macos_scstream": True,
        }))
        self.assertFalse(is_macos_controller_info({"type": "custom", "hwnd": 12345}))
        self.assertFalse(is_macos_controller_info({"type": "macos", "window_id": 0}))

    def test_ort_default_intra_op_threads_tuned_for_macos(self):
        from obsyc.agent import ort_ctypes

        with mock.patch.object(ort_ctypes.sys, "platform", "darwin"), \
             mock.patch.object(ort_ctypes.os, "cpu_count", return_value=8):
            self.assertEqual(ort_ctypes._default_intra_op_threads(), 6)
        with mock.patch.object(ort_ctypes.sys, "platform", "darwin"), \
             mock.patch.object(ort_ctypes.os, "cpu_count", return_value=14):
            self.assertEqual(ort_ctypes._default_intra_op_threads(), 6)
        with mock.patch.object(ort_ctypes.sys, "platform", "win32"):
            self.assertEqual(ort_ctypes._default_intra_op_threads(), 0)
            self.assertFalse(ort_ctypes._default_use_coreml())
        with mock.patch.object(ort_ctypes.sys, "platform", "darwin"), \
             mock.patch.dict(ort_ctypes.os.environ, {}, clear=False):
            ort_ctypes.os.environ.pop("OBSYC_ORT_DISABLE_COREML", None)
            self.assertTrue(ort_ctypes._default_use_coreml())
        with mock.patch.object(ort_ctypes.sys, "platform", "darwin"), \
             mock.patch.dict(ort_ctypes.os.environ, {"OBSYC_ORT_DISABLE_COREML": "1"}):
            self.assertFalse(ort_ctypes._default_use_coreml())

    def test_post_click_key_holds_briefly_before_key_up(self):
        events = []
        with mock.patch("obsyc.agent.mac.controller.window.window_info", return_value={"kCGWindowOwnerPID": 42}), \
             mock.patch("obsyc.agent.mac.controller.window.foreground", return_value=True), \
             mock.patch("obsyc.agent.mac.controller.pointer.key", side_effect=lambda code, down: events.append((code, down)) or True), \
             mock.patch("obsyc.agent.mac.controller.time.sleep", side_effect=lambda s: events.append(("sleep", s))):
            ctrl = MacController(SimpleNamespace(info={"type": "macos", "window_id": 1}))
            self.assertTrue(ctrl.post_click_key(ord("Z")).succeeded)
        self.assertEqual(events, [(6, True), ("sleep", 0.045), (6, False)])

    def test_set_left_hold_is_idempotent_and_bg_left_up_does_not_release_foreground_hold(self):
        from obsyc.agent.fishing_vision import set_left_hold

        events = []
        win_info = {"kCGWindowOwnerPID": 42, "kCGWindowName": "星布谷地"}
        with mock.patch("obsyc.agent.mac.controller.window.window_info", return_value=win_info), \
             mock.patch("obsyc.agent.mac.input.window.window_info", return_value=win_info), \
             mock.patch("obsyc.agent.mac.controller.window.foreground", return_value=True), \
             mock.patch("obsyc.agent.mac.input.window.foreground", return_value=True), \
             mock.patch("obsyc.agent.mac.controller.pointer.button", side_effect=lambda btn, down: events.append((btn, down)) or True):
            ctrl = MacController(SimpleNamespace(info={"type": "macos", "window_id": 1}))
            adapter = MacForegroundInput(ctrl, stopped=lambda: False)
            for _ in range(5):
                self.assertTrue(set_left_hold(adapter, True))
            self.assertFalse(adapter.bg_left_down())
            self.assertTrue(adapter.bg_left_up())
            self.assertEqual(events, [(0, True)])
            self.assertIn(0, adapter.buttons)
            self.assertTrue(set_left_hold(adapter, False))
            self.assertEqual(events, [(0, True), (0, False)])
            self.assertNotIn(0, adapter.buttons)

    def test_mouse_down_invokes_verify_position_and_to_global_falls_back_to_cached_image(self):
        import numpy as np
        from obsyc.agent.mac import window as mac_window

        verified = []
        win_info = {"kCGWindowOwnerPID": 42, "kCGWindowName": "星布谷地", "kCGWindowIsOnscreen": True}
        with mock.patch("obsyc.agent.mac.controller.window.window_info", return_value=win_info), \
             mock.patch("obsyc.agent.mac.input.window.window_info", return_value=win_info), \
             mock.patch("obsyc.agent.mac.controller.window.foreground", return_value=True), \
             mock.patch("obsyc.agent.mac.input.window.foreground", return_value=True), \
             mock.patch("obsyc.agent.mac.controller.window.bounds", return_value=(100.0, 50.0, 1440.0, 900.0)), \
             mock.patch("obsyc.agent.mac.controller.pointer.button", return_value=True):
            cached = np.zeros((720, 1152, 3), dtype=np.uint8)
            ctrl = MacController(SimpleNamespace(info={"type": "macos", "window_id": 1}, cached_image=cached))
            self.assertIsNone(ctrl.frame_size)
            pt = ctrl.to_global(576, 360)
            self.assertEqual(pt, (100.0 + 720.0, 50.0 + 450.0))
            self.assertEqual(ctrl.frame_size, (1152, 720))

            adapter = MacForegroundInput(ctrl, stopped=lambda: False)
            adapter.mouse_down(0, verify_position=lambda: verified.append("checked"))
            self.assertEqual(verified, ["checked"])

        # Missing kCGWindowIsOnscreen must fail closed in foreground()
        with mock.patch("obsyc.agent.mac.window.frontmost_pid", return_value=42), \
             mock.patch("obsyc.agent.mac.window.window_info", return_value={"kCGWindowOwnerPID": 42, "kCGWindowName": None}):
            self.assertFalse(mac_window.foreground(1))

    def test_click_recognized_uses_raw_capture_coordinates_without_viewport_retransform(self):
        from obsyc.agent.action.game_key import ClickRecognizedAction

        clicked = []
        guarded = []
        fake_ctrl = SimpleNamespace(
            post_click=lambda x, y: (clicked.append((x, y)), SimpleNamespace(wait=lambda: SimpleNamespace(succeeded=True)))[1]
        )
        fake_rt = SimpleNamespace(
            controller=fake_ctrl,
            _foreground_guard=lambda: guarded.append(True),
        )
        with mock.patch("obsyc.agent.action.game_key.Runtime", return_value=fake_rt):
            ok = ClickRecognizedAction().run(
                object(),
                SimpleNamespace(box=(100, 200, 40, 20), node_name="TestClick"),
            )
        self.assertTrue(ok)
        self.assertEqual(guarded, [True])
        self.assertEqual(clicked, [(120, 210)])

    def test_foreground_ignores_same_process_traffic_light_chrome_overlay(self):
        from obsyc.agent.mac import window as mac_window

        game_info = {
            "kCGWindowOwnerPID": 42,
            "kCGWindowLayer": 0,
            "kCGWindowIsOnscreen": True,
            "kCGWindowBounds": {"X": 373.0, "Y": 181.0, "Width": 1280.0, "Height": 752.0},
        }
        chrome_child = {
            "kCGWindowNumber": 901,
            "kCGWindowOwnerPID": 42,
            "kCGWindowLayer": 0,
            "kCGWindowName": "Window",
            "kCGWindowBounds": {"X": 379.0, "Y": 187.0, "Width": 66.0, "Height": 20.0},
        }
        sibling_dialog = {
            "kCGWindowNumber": 902,
            "kCGWindowOwnerPID": 42,
            "kCGWindowLayer": 0,
            "kCGWindowName": "Launcher",
            "kCGWindowBounds": {"X": 400.0, "Y": 220.0, "Width": 400.0, "Height": 300.0},
        }
        other_app = {
            "kCGWindowNumber": 903,
            "kCGWindowOwnerPID": 99,
            "kCGWindowLayer": 0,
            "kCGWindowBounds": {"X": 379.0, "Y": 187.0, "Width": 66.0, "Height": 20.0},
        }
        elevated_child = {
            "kCGWindowNumber": 904,
            "kCGWindowOwnerPID": 42,
            "kCGWindowLayer": 3,
            "kCGWindowBounds": {"X": 379.0, "Y": 187.0, "Width": 66.0, "Height": 20.0},
        }
        with mock.patch("obsyc.agent.mac.window.frontmost_pid", return_value=42), \
             mock.patch("obsyc.agent.mac.window.window_info", return_value=game_info):
            with mock.patch("obsyc.agent.mac.window.windows_above", return_value=[chrome_child]):
                self.assertTrue(mac_window.foreground(791))
            with mock.patch("obsyc.agent.mac.window.windows_above", return_value=[chrome_child, sibling_dialog]):
                self.assertFalse(mac_window.foreground(791))
            with mock.patch("obsyc.agent.mac.window.windows_above", return_value=[other_app]):
                self.assertFalse(mac_window.foreground(791))
            with mock.patch("obsyc.agent.mac.window.windows_above", return_value=[elevated_child]):
                self.assertFalse(mac_window.foreground(791))

        # Missing or empty owner bounds must fail closed rather than ignoring overlays.
        for bad_bounds in (None, {}, {"X": 0.0, "Y": 0.0, "Width": 0.0, "Height": 752.0}):
            bad_info = {"kCGWindowOwnerPID": 42, "kCGWindowLayer": 0, "kCGWindowIsOnscreen": True}
            if bad_bounds is not None:
                bad_info["kCGWindowBounds"] = bad_bounds
            with mock.patch("obsyc.agent.mac.window.frontmost_pid", return_value=42), \
                 mock.patch("obsyc.agent.mac.window.window_info", return_value=bad_info), \
                 mock.patch("obsyc.agent.mac.window.windows_above", return_value=[chrome_child]):
                self.assertFalse(mac_window.foreground(791))


if __name__ == "__main__":
    unittest.main()

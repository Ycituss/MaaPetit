"""林区执行只使用合成帧和输入替身。"""
import json
import re
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from obsyc.agent.action import tree_chopping_orchard as action
from obsyc.agent.action.tree_chopping_orchard import Controller, Options, run_orchard
from obsyc.agent.stamina.vision import FoodStatus
from obsyc.agent.game_view import REFERENCE_VIEWPORT, GameViewport
from obsyc.agent.navigation.controller import ForegroundInput
from obsyc.agent.orchard import OrchardError, Point, Pulse, Tree
from obsyc.agent.orchard.harvest import Attempt, HarvestLog
from obsyc.agent.task_control import FocusLost, TaskStopped, task_session
from obsyc.agent.telemetry import telemetry_scope
from tests.test_focus_lost_debounce import _FakeContext
from tests.test_orchard_map import scene


def config(**overrides):
    return Options.parse({"route_style": "orchard_select", "orchard_code": "a123456789bc|642,174|", **overrides})


def test_blank_selection_only_scans_bad_code_and_unknown_mode_stop_before_input():
    assert config(orchard_code="").selection is None
    assert config().selection.trees == [Point(642, 174)]
    for params in ({"orchard_code": "invalid"}, {"route_style": "orchard"}, {"orchard_heading": "east"}):
        with pytest.raises(OrchardError):
            config(**params)


def fake_controller():
    c = Controller.__new__(Controller)
    c.opts = config()
    c.book = HarvestLog()
    c.rt = MagicMock(stopped=False, viewport=REFERENCE_VIEWPORT)
    c.adapter = MagicMock(generation=0)
    c.adapter.pressed.side_effect = lambda name: ForegroundInput.pressed(c.adapter, name)
    c.adapter.bindings.get.side_effect = lambda k: SimpleNamespace(kind="key", code=k)
    c.generation = 0
    return c


def test_simultaneous_pan_and_move():
    c = fake_controller()
    with patch.object(action, "relative_camera", return_value=True) as move:
        c.pulse(Pulse(-70, 128, 103, -57, 128))
        assert [sum(call.args[i] for call in move.call_args_list) for i in (1,2)] == [103,-57]
    assert [s.args[0] for s in c.adapter.release_key.call_args_list] == ["left","forward"]
    assert sum(s.args[0] for s in c.adapter.wait.call_args_list) == pytest.approx(.128)


@pytest.mark.parametrize("height", [720, 800])
def test_walk_mode_reads_bottom_anchored_sprint_and_releases_configured_key(height):
    import cv2

    from obsyc.agent.game_keys import GameKeys, parse_key
    from tests.test_resident_sprint import sprint_frame

    frame = sprint_frame(running=False)
    runner = frame[:, :, 0] > 200
    glow = frame.copy()
    cv2.circle(glow, (1224, 676), 21, (32, 170, 235), thickness=2)
    glow[runner] = frame[runner]
    view = GameViewport((1280, height), 0, height)
    rt = SimpleNamespace(capture_vertical_scale=view.vertical_scale, capture_horizontal_scale=1., sleep=MagicMock())
    adapter = MagicMock()
    adapter.pressed.side_effect = lambda name: ForegroundInput.pressed(adapter, name)
    adapter.bindings = GameKeys(values={"toggle_run": "RShift"})
    action.controls.ensure_walk_mode(rt, adapter, view.normalize(np.pad(glow, ((height - 720, 0), (0, 0), (0, 0)))))
    adapter._down.assert_called_once_with(parse_key("RShift"))
    adapter.release_key.assert_called_once_with(parse_key("RShift").code)
    assert GameKeys().get("toggle_run") == parse_key("LShift")
    assert GameKeys().get("sprint") == parse_key("MouseRight")


def test_focus_generation_stop_and_second_key_failure_release():
    c = fake_controller()
    c.adapter.wait.side_effect = TaskStopped()
    with pytest.raises(TaskStopped):
        c.pulse(Pulse(120,-120,duration_ms=120))
    assert {s.args[0] for s in c.adapter.release_key.call_args_list} == {"right","backward"}
    c.adapter.generation = 2
    with pytest.raises(OrchardError):
        c.pulse(Pulse(1, duration_ms=12))
    assert c.adapter._down.call_count == 2
    c = fake_controller()
    c.adapter._down.side_effect=[None,TaskStopped()]
    with pytest.raises(TaskStopped):
        c.pulse(Pulse(120,120,duration_ms=120))
    assert c.adapter.release_key.call_count == 2


def test_focus_change_during_input_check_never_sends_old_movement():
    c = fake_controller()

    def resume_during_check():
        if c.adapter.check.call_count == 2:
            c.adapter.generation += 1

    c.adapter.check.side_effect = resume_during_check
    with pytest.raises(OrchardError, match="会话"):
        c.pulse(Pulse(100, duration_ms=100))
    c.adapter._down.assert_not_called()


@pytest.mark.parametrize("nested", ["guard", "movement", "mouse", "swipe", "food", "camera", "drag"])
def test_nested_input_aborts_on_focus_loss_even_if_next_poll_recovers(monkeypatch, nested):
    from obsyc.agent.daily.runtime import Runtime
    from obsyc.agent.game_keys import Binding
    from obsyc.agent.navigation import controller as inputs

    adapter = object.__new__(inputs.Win32ForegroundInput)
    adapter.controller = MagicMock(info={"type": "win32", "hwnd": 42})
    adapter.held, adapter.buttons = set(), set()
    adapter.window_alive = lambda: True
    adapter.minimized = lambda: False
    adapter.stopped = lambda: False
    adapter.foreground = MagicMock(side_effect=([True] if nested == "mouse" else []) + [False, True, True])
    adapter.foreground_window_info = MagicMock(return_value={})
    adapter._ensure_cursor_in_bounds = lambda: True
    adapter.user32 = MagicMock()
    adapter.release = MagicMock()
    rt = Runtime.__new__(Runtime)
    rt.controller, rt._input, rt.allow_background = adapter.controller, adapter, False
    rt.display_profile = MagicMock()
    rt.log = MagicMock()
    rt.game_keys = MagicMock()
    rt.game_keys.get.return_value = Binding("key", 90)
    rt._tap_food = MagicMock()
    sent = MagicMock()

    def issue(self):
        if nested in ("camera", "drag"):
            # 前置检查时游戏还在前台，只有手势就绪探测能观察到本次失焦。
            def interrupt():
                adapter.foreground.side_effect = [False, True, True]
                return ForegroundInput.poll_input_focus(adapter)

            adapter.foreground.side_effect = None
            adapter.foreground.return_value = True
            adapter.poll_input_focus = interrupt
            if nested == "camera":
                with patch.object(inputs, "ForegroundInput", return_value=adapter):
                    self.pulse(Pulse(dy=40, duration_ms=128))
            else:
                self.capture = scene
                rt.frame_viewport = REFERENCE_VIEWPORT
                with patch.object(action, "map_open", return_value=True):
                    self.drag((320, 250), (640, 250))
            return True
        if nested == "guard":
            self.guard()
            return True
        if nested == "swipe":
            return rt.swipe(320, 250, 640, 250)
        if nested == "food":
            return rt.press_key("food")
        adapter._down(Binding("mouse", 0) if nested == "mouse" else Binding("key", 87))
        return True

    monkeypatch.setattr(action.sys, "platform", "win32")
    monkeypatch.setattr(inputs, "send_mouse", sent)
    monkeypatch.setattr(Controller, "execute", issue)
    with task_session(_FakeContext(), 1) as session, patch.object(action, "progress_overlay"):
        session.mark_started()
        session._adapter = adapter
        with telemetry_scope() as metrics:
            assert not run_orchard(rt, {"route_style": "orchard_select"})
        assert metrics["orchard_pause_reason"] == "focus_lost"
        message = rt.log.call_args.args[0]
        assert "暂停" in message and "失去焦点" in message and "重新定位" in message
        adapter.controller.post_key_down.assert_not_called()
        adapter.controller.post_relative_move.assert_not_called()
        adapter.controller.post_touch_down.assert_not_called()
        rt._tap_food.assert_not_called()
        sent.assert_not_called()
        adapter.release.assert_called()
        # 离开选树任务后，后续节点继续使用正常的前台等待策略。
        adapter.foreground.side_effect = [False, True, True]
        session.wait(adapter)


@pytest.mark.parametrize("in_body", [True, False])
def test_focus_loss_never_replays_cleanup_or_continues_after_skipped_cleanup(in_body):
    c = fake_controller()
    c.adapter.foreground.side_effect = [False, True, True]
    cleanup = MagicMock()
    with pytest.raises(FocusLost):
        with c._on_exit(cleanup, requires_focus=True):
            if in_body:
                c.guard()
    cleanup.assert_not_called()


def test_only_an_explicit_input_probe_latches_focus_loss_and_still_allows_release():
    from obsyc.agent.navigation.controller import Win32ForegroundInput

    adapter = object.__new__(Win32ForegroundInput)
    adapter.user32 = MagicMock()
    adapter.hwnd = 42
    adapter.user32.GetForegroundWindow.side_effect = [0, 0, 42, 42]
    adapter.stopped = lambda: False
    adapter.controller = MagicMock()
    adapter.held = {87}
    with task_session(_FakeContext(), 1) as session:
        session.mark_started()
        with session.continuous_foreground():
            before = session.generation
            assert not adapter.foreground()
            assert session.generation == before
            assert not adapter.poll_input_focus()
            adapter.release_key(87)
            adapter.controller.post_key_up.assert_called_once_with(87)
            with pytest.raises(FocusLost):
                adapter.check()


@pytest.mark.parametrize("camera", [True, False])
@pytest.mark.parametrize("height", [1080, 1200])
def test_fullscreen_focus_loss_in_bounds_check_cancels_before_mouse_input(camera, height):
    from obsyc.agent.game_keys import GameKeys
    from obsyc.agent.navigation import controller as inputs
    from tests.test_cursor_bounds import _FakeWin32User32, _make_win32_adapter

    screen = _FakeWin32User32(client_origin=(0, 0), client_size=(1920, height),
                              monitor_rect=(0, 0, 1920, height), cursor=(0, 0))
    screen.GetForegroundWindow = MagicMock(side_effect=[screen.hwnd, screen.hwnd, 0] + [screen.hwnd] * 8)
    device = MagicMock()
    adapter = _make_win32_adapter(screen, controller=device)
    adapter.bindings = GameKeys()
    with (task_session(_FakeContext(), 1) as session,
          patch.object(inputs, "ForegroundInput", return_value=adapter),
          patch.object(inputs, "send_mouse") as send):
        session.mark_started()
        with session.continuous_foreground(), pytest.raises(FocusLost):
            if camera:
                inputs.relative_camera(device, 20, 0, humanize=False)
            else:
                with adapter.pressed("primary_action"):
                    pass
        assert not adapter.buttons and not screen.events
        device.post_relative_move.assert_not_called()
        device.post_touch_up.assert_not_called()
        send.assert_not_called()


def test_overlay_focus_loss_prevents_next_input_even_if_game_is_back(monkeypatch):
    window = MagicMock()
    window.game_is_foreground.return_value = False
    monkeypatch.setattr(action.sys, "platform", "win32")
    monkeypatch.setitem(action.sys.modules, "obsyc.agent.recipe_hint_window", window)
    c = fake_controller()
    c.rt.controller.info = {"type": "win32", "hwnd": 42}
    with task_session(_FakeContext(), 1) as session:
        session.mark_started()
        c.adapter.check.side_effect = lambda: session.wait(c.adapter, require_foreground=True)

        def issue():
            c.status("扫描")
            c.pulse(Pulse(100, duration_ms=100))
            return True

        c.execute = issue
        with pytest.raises(FocusLost):
            c.run()
        window.Overlay.return_value.hide.assert_called_once()
        c.adapter._down.assert_not_called()


@pytest.mark.parametrize("name", ["forward", "primary_action"])
def test_failed_key_down_releases_the_configured_binding_even_after_stop(name):
    from obsyc.agent.game_keys import GameKeys

    adapter = MagicMock()
    adapter.bindings = GameKeys()
    adapter._down.side_effect = TaskStopped("interrupted")
    with pytest.raises(TaskStopped, match="interrupted"), ForegroundInput.pressed(adapter, name):
        pytest.fail("按下中断时不能继续执行")
    binding = adapter.bindings.get(name)
    release = adapter.release_mouse if binding.kind == "mouse" else adapter.release_key
    release.assert_called_once_with(binding.code)


@pytest.mark.parametrize("name", ["forward", "primary_action"])
def test_inner_hold_does_not_release_an_already_pressed_input(name):
    from obsyc.agent.game_keys import GameKeys

    adapter = MagicMock()
    adapter.bindings = GameKeys()
    adapter.held, adapter.buttons = {87}, {0}
    with ForegroundInput.pressed(adapter, name):
        adapter.check.assert_called()
    adapter.release_mouse.assert_not_called()
    adapter.release_key.assert_not_called()


def test_scan_has_no_swing_or_move(tmp_path):
    c = fake_controller()
    c.opts = config(orchard_code="")
    c.folder = tmp_path
    c.vision, c.dialogue = MagicMock(), MagicMock()
    c.dialogue.detect.return_value = None
    c.rt.capture_vertical_scale = 1.
    c.rt.ocr.return_value = []
    world = scene()
    island = world.copy()
    island[20:60, 1190:1230] = 255
    island[615:640, 65:135] = (34, 184, 225)
    c.rt.capture.side_effect = lambda: island if c.adapter._down.call_count == 1 else world
    c.pulse = MagicMock(side_effect=AssertionError("扫描不得走位或转动镜头"))
    assert c.execute()
    assert c.rt.swipe.called and (tmp_path / "picker.html").exists()
    assert [k.args[0].code for k in c.adapter._down.call_args_list] == ["map", "map"]
    assert not c.book.attempts and not list(tmp_path.glob("daily-*.json"))


def test_map_opens_after_black_frames_and_waits_for_hud():
    c = fake_controller()
    c.vision = MagicMock()
    c.rt.capture_vertical_scale = 1.
    black = np.zeros((720,1280,3),np.uint8)
    world = scene()
    island = world.copy()
    island[20:60,1190:1230] = 255
    island[615:640,65:135] = (34,184,225)
    c.vision.is_tool_visible.side_effect = lambda frame, runtime: frame is world
    c.hud = lambda: world
    c.rt.capture.side_effect = [world,black,black,island,black,island,island,
                                island,island,black,island,world,world]
    with patch.object(action.controls, "hold_binding_timed") as key:
        assert c.map_frame() is island
    assert [k.args[1] for k in key.call_args_list] == ["map","map"]


def test_map_already_open_uses_one_toggle():
    c = fake_controller()
    c.vision = MagicMock()
    c.rt.capture_vertical_scale = 1.
    world = scene()
    island = world.copy()
    island[20:60,1190:1230] = 255
    island[615:640,65:135] = (34,184,225)
    c.hud = lambda: world
    c.rt.capture.side_effect = [island]*5+[world,world]
    with patch.object(action.controls, "hold_binding_timed") as key:
        assert c.map_frame() is island
    assert key.call_count == 1
    c.rt.capture.side_effect = None
    c.rt.capture.return_value = world
    with pytest.raises(OrchardError, match="地图切换超时"):
        c._wait_map(True)


def test_input_loss_releases_only_axes_still_held():
    c = fake_controller()
    c.adapter.wait.side_effect = [None, TaskStopped("focus")]
    with pytest.raises(TaskStopped):
        c.pulse(Pulse(-40, 120, duration_ms=120))
    assert [s.args[0] for s in c.adapter.release_key.call_args_list] == ["left", "forward"]


def test_interrupted_pickup_keeps_only_confirmed_pages(tmp_path):
    c = fake_controller()
    c.ledger = MagicMock(day="today")
    c.opts, c.folder = config(), tmp_path
    c.prompt = MagicMock(return_value=True)
    strip = np.zeros((109, 140), np.uint8)
    c.read_feed = MagicMock(side_effect=[
        (Counter(), strip),
        (Counter({"碎木": 2}), strip), (Counter({"碎木": 2}), strip),
        (Counter({"热木": 1}), strip),
    ])
    frame = scene()
    c.hud = MagicMock(side_effect=[frame, frame, frame, TaskStopped("focus")])
    tree = Tree("T", Point(640, 160), 1, 40.)
    attempt = c.book.begin(tree, tree.stand())
    attempt.reserved, attempt.levels = 3, (10, 9, 8)
    with pytest.raises(TaskStopped):
        c.collect(frame, attempt)
    result = json.loads((tmp_path / "last_run.json").read_text(encoding="utf8"))
    assert result["confirmed"] == {"T": {"碎木": 2}}
    assert result["by_item"] == {"碎木": 2}
    c.adapter.release_key.assert_called_once_with("interact")


@pytest.mark.parametrize("platform, info", [
    ("linux", {"type": "win32", "hwnd": 42}),
    ("win32", {"type": "linux", "hwnd": 42}),
    ("win32", {"type": "win32"}),
])
def test_wrong_platform_never_opens_a_map_or_allocates_an_input_adapter(monkeypatch, platform, info):
    rt = MagicMock()
    rt.controller.info = info
    monkeypatch.setattr(action.sys, "platform", platform)
    with patch.object(action, "Controller") as controller:
        assert not run_orchard(rt, {"route_style": "orchard_select"})
    controller.assert_not_called()
    rt._foreground_input.assert_not_called()
    assert "Windows" in rt.log.call_args.args[0]


def test_ultrawide_game_capture_stops_before_any_input_even_with_a_stale_profile():
    c = fake_controller()
    c.rt.viewport = GameViewport((3440, 1440), 0, 1440)
    c.rt.capture.return_value = scene()
    c.hud = MagicMock(return_value=scene())
    c.vision = MagicMock()
    with patch.object(action.controls, "hold_binding_timed") as key:
        with pytest.raises(OrchardError, match="16:10"):
            c.map_frame()
    key.assert_not_called()
    c.rt.swipe.assert_not_called()


def test_non_chinese_map_never_starts_a_scan_or_moves():
    c = fake_controller()
    c.opts = config(orchard_code="")
    island = scene()
    island[20:60,1190:1230] = 255
    island[615:640,65:135] = (34,184,225)
    c.rt.capture.return_value = island
    c.rt.find_text.return_value = None
    c.scan, c.close_map, c.hud = MagicMock(), MagicMock(), MagicMock()
    with pytest.raises(OrchardError, match="简体中文"):
        c.execute()
    c.scan.assert_not_called()
    c.rt.swipe.assert_not_called()
    c.adapter._down.assert_not_called()


@pytest.mark.parametrize("operation", ["map", "pitch", "yaw"])
def test_cleanup_never_masks_the_original_error(operation):
    c = fake_controller()
    raw = scene()
    raw[20:60,1190:1230] = 255
    raw[615:640,65:135] = (34,184,225)
    c.rt.capture.return_value = raw
    primary, secondary = OrchardError("原始定位异常"), OrchardError("恢复失败")
    c.scan = c.hud = MagicMock(side_effect=primary)
    c.close_map = c.play = MagicMock(side_effect=secondary)
    c.pulse = MagicMock()
    with pytest.raises(OrchardError) as caught:
        if operation == "map":
            c.map_frame(scan=True)
        elif operation == "pitch":
            c.probe_canopy(raw)
        else:
            with c.swing_view(Tree("A", Point(644, 158), 1, 40), raw):
                pytest.fail("不可挥斧")
    assert caught.value is primary
    assert any("恢复失败" in note for note in caught.value.__notes__)


def test_axe_icon_hidden_during_swing_and_stop_safely():
    c = fake_controller()
    c.vision, c.food, c.dialogue, c.ledger = MagicMock(), MagicMock(), MagicMock(), MagicMock()
    c.ledger.reserve_remaining.return_value = 3
    c.read_uid = MagicMock(return_value="123456789")
    c.food.inspect.return_value = FoodStatus(True, False, True)
    c.vision.is_tool_visible.side_effect = [False,False,True]
    c.dialogue.detect.return_value = None
    c.energy = MagicMock(side_effect=[None, None, 24, 23, 22, 22, 22])
    # 连击期间有 7 个体力检查点，松开后第 3 帧恢复操作界面。
    c.rt.capture.side_effect = [scene() for _ in range(10)]
    tree = Tree("T01",Point(620,160),-1,36)
    c.save_progress = MagicMock()
    attempt = Attempt(tree, tree.stand())
    c.swing(attempt, scene())
    assert attempt.hit
    c.ledger.reserve_remaining.assert_called_with(tree, "123456789")
    c.adapter.release_key.assert_called_once_with("primary_action")
    c.adapter.wait.side_effect=TaskStopped("test")
    with pytest.raises(TaskStopped):
        c.swing(Attempt(tree, tree.stand()), scene())
    assert c.adapter.release_key.call_count == 2


@pytest.mark.parametrize("misses", [0, 1, 2])
def test_swing_retries_missing_uid_on_fresh_frames_before_reserving(tmp_path, monkeypatch, misses):
    import obsyc.agent.account_state as acct

    monkeypatch.setattr(acct, "STATE_PATH", tmp_path / "account.json")
    c = fake_controller()
    c.folder = tmp_path
    c.ledger = action.Ledger(tmp_path, "123456", action.server_day_key)
    c.vision, c.dialogue, c.food = MagicMock(), MagicMock(), MagicMock()
    c.dialogue.detect.return_value = None
    c.food.inspect.return_value = FoodStatus(True, False, True)
    c.energy = MagicMock(return_value=8)
    frames = [scene() for _ in range(misses + 1)]
    retries = iter(frames[1:])
    after = scene()
    c.rt.capture.side_effect = lambda: next(retries, after)
    c.rt.ocr.side_effect = [[]] * misses + [
        [SimpleNamespace(text="U1D:123456", score=.72, box=(1145, 705, 100, 13))],
    ]
    tree = Tree("T", Point(650, 205), 1, 40.)
    c.swing(c.book.begin(tree, tree.stand()), frames[0])
    assert c.rt.ocr.call_count == len(frames)
    for call, frame in zip(c.rt.ocr.call_args_list, frames):
        assert call.kwargs["frame"] is frame
    assert c.ledger.count(tree) == 3
    c.adapter._down.assert_called_once()


@pytest.mark.parametrize("text", ["UID:987654321", "UID:12345678", "", "123456789"])
def test_changed_or_unreadable_uid_prevents_reservation_and_swing(tmp_path, monkeypatch, text):
    import obsyc.agent.account_state as acct

    monkeypatch.setattr(acct, "STATE_PATH", tmp_path / "account.json")
    c = fake_controller()
    c.folder = tmp_path
    c.ledger = action.Ledger(tmp_path, "123456789", action.server_day_key)
    c.vision = MagicMock()
    c.dialogue = MagicMock()
    c.dialogue.detect.return_value = None
    c.rt.capture.return_value = scene()
    c.rt.capture_vertical_scale = 1.
    c.rt.ocr.return_value = [SimpleNamespace(text=text, score=.99, box=(1125, 700, 130, 18))]
    c.adapter._down.side_effect = AssertionError("不应挥斧")
    tree = Tree("T", Point(650, 205), 1, 40.)
    with pytest.raises(OrchardError, match="账号"):
        c.swing(c.book.begin(tree, tree.stand()), scene())
    assert c.rt.capture.call_count == (0 if text.startswith("UID:") else 2)
    c.adapter._down.assert_not_called()
    assert not c.ledger.count(tree)
    assert not (tmp_path / "last_run.json").exists()


@pytest.mark.parametrize(("label", "uid"), [
    ("U1D", "123456"), ("ULd", "1234567"), ("ID", "12345678"), ("UID", "123456789012345"),
])
@pytest.mark.parametrize("height", [720, 800])
def test_uid_uses_shared_hud_crop_and_ignores_unrelated_noise(label, uid, height):
    c = fake_controller()
    frame = np.zeros((height, 1280, 3), np.uint8)
    c.rt.capture_vertical_scale = 1.
    c.rt.ocr.return_value = [
        SimpleNamespace(text=uid, score=.65, box=(1176, height - 16, 68, 12)),
        SimpleNamespace(text="0", score=.31, box=(1144, height - 37, 15, 16)),
        SimpleNamespace(text="7", score=.78, box=(1178, height - 37, 15, 12)),
        SimpleNamespace(text=label, score=.72, box=(1145, height - 16, 28, 12)),
    ]
    assert c.read_uid(frame) == uid
    assert c.rt.ocr.call_count == 1
    assert c.rt.ocr.call_args.kwargs["roi"] == (1040, height - 40, 240, 40)


@pytest.mark.parametrize(("second", "expected"), [
    ("UID:123456789", "123456789"), ("123456789", None), ("UID:987654321", None),
])
def test_night_hud_requires_matching_label_on_a_tighter_crop(second, expected):
    c = fake_controller()
    c.rt.capture_vertical_scale = 1.
    c.rt.ocr.side_effect = [
        [SimpleNamespace(text="123456789", score=.99, box=(1175, 705, 70, 12))],
        [SimpleNamespace(text=second, score=.99, box=(1146, 705, 100, 13))],
    ]
    assert c.read_uid(scene()) == expected
    assert [call.kwargs["roi"][2:] for call in c.rt.ocr.call_args_list] == [(240, 40), (160, 25)]


@pytest.mark.parametrize(("parts", "expected"), [
    (["UID:123456789 0"], "1234567890"),
    (["UID:", "123456789", "0"], "1234567890"),
    (["UID:123456789", "UID:987654321"], None),
    (["UID:1234567890123456"], None),
    (["UID:123456789", "?"], None),
])
def test_account_requires_the_entire_label_in_reading_order(parts, expected):
    c = fake_controller()
    c.rt.capture_vertical_scale = 1.
    c.rt.capture.return_value = scene()
    c.rt.ocr.return_value = [
        SimpleNamespace(text=text, score=.99, box=(1120 + i * 40, 700, 35, 16))
        for i, text in reversed(list(enumerate(parts)))
    ]
    assert c.identify_account() == expected


def test_unreliable_uid_suffix_and_conflicting_frames_never_open_a_ledger(tmp_path):
    c = fake_controller()
    c.folder = tmp_path
    c.rt.capture_vertical_scale = .9
    c.rt.capture.return_value = scene()
    prefix = SimpleNamespace(text="UID:123456789", score=.99, box=(1120, 701, 115, 16))
    suffix = SimpleNamespace(text="0", score=.4, box=(1235, 701, 10, 16))
    other = SimpleNamespace(text="UID:987654321", score=.99, box=prefix.box)
    c.rt.ocr.side_effect = [[prefix, suffix]] * 3 + [[prefix], [other]]
    for _ in range(2):
        with pytest.raises(OrchardError, match="账号"):
            c.execute()
    c.adapter._down.assert_not_called()
    assert not list(tmp_path.iterdir())


def test_uid_rejects_a_suffix_below_the_normal_ocr_threshold():
    from obsyc.define import OCRResult, Rect
    from obsyc.agent.daily.runtime import Runtime

    prefix = OCRResult(Rect(1120, 700, 120, 16), .99, "UID:123456789")
    tail = OCRResult(Rect(1241, 700, 12, 16), .2, "0")
    detail = SimpleNamespace(all_results=[prefix, tail], filtered_results=[prefix])
    c = fake_controller()
    c.rt = Runtime.__new__(Runtime)
    c.rt.context = MagicMock()
    c.rt.context.run_recognition.return_value = detail
    frame = scene()
    assert [h.text for h in c.rt.ocr(frame=frame)] == [prefix.text]
    assert c.read_uid(frame) is None
    tail.score = .99
    assert c.read_uid(frame) == "1234567890"


def test_uses_faster_exhaustion_check_without_a_fourth_swing():
    c = fake_controller()
    c.vision, c.food, c.dialogue, c.ledger = MagicMock(), MagicMock(), MagicMock(), MagicMock()
    c.ledger.reserve_remaining.return_value = 3
    c.read_uid = MagicMock(return_value="123456789")
    c.food.inspect.side_effect = [FoodStatus(True, False, True), FoodStatus(True, True, True)]
    c.dialogue.detect.return_value = None
    c.rt.capture.side_effect = [scene(), scene(), scene()]
    c.energy = MagicMock(side_effect=[1, 1, 0, 0])
    c.save_progress = MagicMock()
    tree = Tree("A", Point(654, 159), 1, 40.)
    attempt = Attempt(tree, Point(642, 174))
    c.swing(attempt, scene())
    assert attempt.hit and attempt.levels[-1] == 0
    assert c.adapter.wait.call_count == 2
    c.ledger.reserve_remaining.assert_called_with(tree, "123456789")
    c.adapter.release_key.assert_called_once_with("primary_action")
    assert c.adapter._down.call_count == 1


def test_waits_for_a_stable_marker_after_open():
    c = fake_controller()
    c.rt.capture_vertical_scale = 1.
    frames = [scene() for _ in range(3)]
    c.rt.capture.side_effect = frames
    with patch.object(action, "map_open", return_value=True), patch.object(
        action, "player", side_effect=[Point(600, 185), Point(611, 185), Point(611.5, 185)]
    ):
        assert c._wait_map(True) is frames[-1]
    assert c.rt.capture.call_count == 3
    c.adapter._down.assert_not_called()


def test_low_stamina_requires_two_readings_and_a_verified_refill_before_swing():
    def runner(feed):
        c = fake_controller()
        c.opts = config(auto_eat=True)
        c.hud, c.food, c.vision, c.dialogue = MagicMock(), MagicMock(), MagicMock(), MagicMock()
        c.food.inspect_resident.return_value = FoodStatus(True, False, True)
        c.food.metrics.summary.return_value = {}
        c.energy = MagicMock(side_effect=feed)
        return c
    with patch.object(action.controls, "ensure_stamina", return_value=(True, 1, None)) as eat:
        runner([1, 16]).ensure_stamina()
        assert not eat.called
        runner([1, 1, 30]).ensure_stamina()
        assert eat.call_count == 1
        with pytest.raises(OrchardError, match="体力"):
            runner([2] * 10).ensure_stamina()
        assert eat.call_count == 2


def test_pans_a_short_distance_when_player_is_hidden_by_bottom_dock():
    c = fake_controller()
    c.opts = config(orchard_code="0123456789ab|1080,615|")
    shown = scene()
    shown[20:60, 1190:1230] = 255
    shown[615:640, 65:135] = (34, 184, 225)
    hidden = shown.copy()
    hidden[118:130, 615:666] = 0
    hidden[595:608, 1050:1110] = 245
    c.rt.capture_vertical_scale = 1.
    c.rt.capture.return_value = hidden
    c.rt.swipe.return_value = True
    c._wait_map = MagicMock(side_effect=[hidden, hidden, hidden, shown])
    c.close_map, c.hud = MagicMock(), MagicMock()
    with patch.object(action, "locate_player_on_map_4way", return_value={"found": False}) as spiral:
        assert c.map_frame() is shown
    assert c.rt.swipe.call_count == 2 and not spiral.called
    x1, y1, x2, y2 = c.rt.swipe.call_args.args
    assert 0 < y1 - y2 < 200 and 0 < x1 - x2 < 110
    c.close_map.assert_called_once()


def test_bottom_nameplate_can_trigger_short_pan_despite_unrelated_arrow_at_top():
    c = fake_controller()
    c.opts = config(orchard_code="0123456789ab|1100,615|")
    c.rt.capture_vertical_scale = 1.
    hidden = scene()
    hidden[20:60, 1190:1230] = 255
    hidden[615:640, 65:135] = (34, 184, 225)
    visible = hidden.copy()
    hidden[118:130, 615:666] = 0
    c.rt.capture.return_value = hidden
    c.rt.swipe.return_value = True
    c._wait_map = MagicMock(return_value=visible)
    with patch.object(action, "plan_pan_direction", return_value=("north", 200, "pull_off_screen")):
        assert c._short_pan(hidden) is None and not c.rt.swipe.called
        hidden[590:606, 1060:1130] = 245
        assert c._short_pan(hidden) is visible
    assert c.rt.swipe.call_count == 1 and c.rt.swipe.call_args.args[1] > c.rt.swipe.call_args.args[3]


@pytest.mark.parametrize("err", [PermissionError("denied"), TaskStopped("stop")])
def test_write_permission_hint_or_manual_stop_always_releases_inputs(monkeypatch, err):
    rt = MagicMock()
    rt.controller.info = {"type": "win32", "hwnd": 42}
    monkeypatch.setattr(action.sys, "platform", "win32")
    with (task_session(_FakeContext(), 1), patch.object(Controller, "execute", side_effect=err),
          patch.object(action, "progress_overlay")):
        if isinstance(err, PermissionError):
            assert not run_orchard(rt, {"route_style": "orchard_select"})
            assert "写入权限" in rt.log.call_args.args[0]
        else:
            with pytest.raises(TaskStopped, match="stop"):
                run_orchard(rt, {"route_style": "orchard_select"})
            rt.log.assert_not_called()
        rt._foreground_input.return_value.release.assert_called_once()


def test_single_map_entry_and_optional_code_share_the_same_task_contract():
    root = Path(__file__).resolve().parents[1]
    opts = json.loads((root / "tasks/TreeChopping.json").read_bytes())["option"]
    route = opts["TreeChopping_Route"]
    assert route["default_case"] == "line"
    cases = [case for case in route["cases"] if case["name"].startswith("orchard")]
    assert [case["name"] for case in cases] == ["orchard_select"]
    assert cases[0]["option"] == ["TreeChopping_OrchardCode", "TreeChopping_OrchardHeading", "TreeChopping_AutoEat"]
    code = opts["TreeChopping_OrchardCode"]["inputs"][0]
    assert code["default"] == "" and re.fullmatch(code["verify"], "")
    assert re.fullmatch(code["verify"], "01234abcdef0|125,140;-51,-53|212,110")
    for bad in ("abc", "01234abcdef0||", "01234abcdef0|1,,2|", "01234abcdef0|1,1|1,2;"):
        assert not re.fullmatch(code["verify"], bad)


def test_selected_tree_round_trip_counts_only_new_wood_then_skips_on_restart(tmp_path, monkeypatch):
    import obsyc.agent.account_state as acct
    from obsyc.agent.navigation.orchard_view import player
    from obsyc.agent.orchard.map import Atlas, publish

    monkeypatch.setattr(acct, "STATE_PATH", tmp_path / "account.json")
    island = scene()
    island[118:130, 615:666] = 0
    island[131:143, 616:667] = 245
    path = publish(tmp_path, Atlas(island), player(island))
    token = json.loads(path.read_text("utf8").split("const data=", 1)[1].split(";\n", 1)[0])["version"]
    c = fake_controller()
    c.opts = config(orchard_code=token + "|654,159|")
    c.folder = tmp_path
    c.rt.capture_vertical_scale = 1.
    c.rt.ocr.return_value = [SimpleNamespace(text="UID: 123456789", score=.99, box=(1125, 700, 130, 18))]
    world = np.full_like(island, (137, 59, 90))
    c.map_frame = MagicMock(return_value=island)
    c.rt.capture.return_value = world
    c.vision, c.dialogue, c.food = MagicMock(), MagicMock(), MagicMock()
    c.food.inspect_resident.return_value = FoodStatus(False, False, False)
    c.food.inspect.return_value = FoodStatus(True, False, True)
    c.dialogue.detect.return_value = None
    c.energy = MagicMock(side_effect=[11, 10, 9, 8, 8])
    now = 0.
    presses = []

    def wait(seconds, **kwargs):
        nonlocal now
        now += seconds

    strip = np.zeros((109, 140), np.uint8)
    strip[20:35, 45:55] = 255
    def read_feed(_):
        pickup = [t for k, t in presses if k == "interact"]
        if pickup and 1.05 <= now - pickup[-1] <= 2:
            return Counter({"碎木": 1} if len(pickup) == 1 else {"热木": 3}), strip
        return Counter(), np.zeros_like(strip)

    c.adapter.wait.side_effect = c.rt.sleep.side_effect = wait
    c.adapter._down.side_effect = lambda key: presses.append((key.code, now))
    c.read_feed = read_feed
    def prompt(_):
        # 开场有旧掉落，之后每完成一次连击出现一组新掉落。
        keys = [key for key, _ in presses]
        return keys.count("interact") == keys.count("primary_action")

    c.prompt = prompt
    monkeypatch.setattr(action, "task_time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(action, "ensure_axe_equipped", lambda *a: True)
    monkeypatch.setattr(action.controls, "ensure_walk_mode", lambda *a: None)
    assert c.execute()
    assert [k for k, _ in presses if k != "right"] == ["interact", "primary_action", "interact"]
    snapshot = json.loads((tmp_path / "last_run.json").read_text("utf8"))
    assert snapshot["confirmed"] == {"T01": {"热木": 3}}
    assert snapshot["unassigned"] == {"碎木": 1}
    c.book = HarvestLog()
    before = presses.copy()
    assert c.execute() and not c.book.total and presses == before
    c.map_frame.assert_called_once()


def test_zero_template_recovers_exhausted_frame_without_a_digit_but_not_a_toast():
    c = fake_controller()
    c.food = MagicMock()
    c.rt.capture_vertical_scale = 1.
    c.rt.ocr.return_value = []
    c.food.inspect.side_effect = [FoodStatus(True, True, True), FoodStatus(False, True, True),
                                  FoodStatus(True, False, True, low_stamina_toast=True)]
    assert c.energy(scene()) == 0
    assert c.energy(scene()) is None
    assert c.energy(scene()) is None


def test_visible_but_unreadable_stamina_does_not_grant_an_attempt():
    c = fake_controller()
    c.food = MagicMock()
    c.food.inspect_resident.return_value = FoodStatus(True, False, True)
    c.energy = MagicMock(return_value=None)
    c.hud = MagicMock(return_value=scene())
    with pytest.raises(OrchardError, match="体力"):
        c.ensure_stamina()
    c.adapter._down.assert_not_called()


def test_short_pan_uses_the_matching_bottom_label_even_when_a_distant_point_is_first():
    c = fake_controller()
    c.opts = config(orchard_code="0123456789ab|580,-90;1100,607;230,610|")
    hidden = scene()
    hidden[118:130, 615:666] = 0
    hidden[590:607, 194:266] = 255
    c.drag = MagicMock()
    c._wait_map = MagicMock(return_value=scene())
    with patch.object(action, "plan_pan_direction", return_value=("north", 200, "pull_off_screen")):
        assert c._short_pan(hidden) is not None
    start, end = c.drag.call_args.args
    assert start[0] < end[0] and start[1] > end[1]


def test_a_contradictory_digit_does_not_get_replaced_by_the_zero_template():
    c = fake_controller()
    c.rt.capture_vertical_scale = 1.
    c.food = MagicMock()
    c.food.inspect.return_value = FoodStatus(True, True, True)
    c.rt.ocr.return_value = [SimpleNamespace(text="12", score=.97)]
    assert c.energy(scene()) is None

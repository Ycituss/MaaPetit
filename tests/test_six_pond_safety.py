"""Offline checks for six-pond startup, stop propagation and calibration retries."""

from types import SimpleNamespace as NS
from unittest.mock import Mock, call

import pytest

from obsyc.agent.action import pond_calibration as cal
from obsyc.agent.action import pond_route as route
from obsyc.agent.action import pond_six as six
from obsyc.agent.task_control import TaskStopped


@pytest.mark.parametrize("node", ["Obsyc_SixCalibration", "Obsyc_SixFishing"])
@pytest.mark.parametrize("size", [(1920, 1200), (2560, 1080)])
def test_wrong_aspect_stops_before_input(node, size, tmp_path, monkeypatch):
    rt = Mock(stopped=False, frame_viewport=NS(content_size=size))
    rt._foreground_input.return_value.minimized.return_value = False
    monkeypatch.setattr(six, "SixRuntime", lambda ctx: rt)
    monkeypatch.setattr(route, "data_directory", lambda _: tmp_path)
    argv = NS(node_name=node, custom_action_param="{}")
    action = route.PondRouteAction()
    assert not getattr(action.run, "__wrapped__")(action, Mock(), argv)
    warning, error = rt.log.call_args_list
    assert "特定蓝图专用 / 实验性模式" in warning.args[0]
    assert "仅支持 16:9" in error.args[0] and str(tmp_path) not in error.args[0]
    rt.move_camera.assert_not_called()
    rt.press_key.assert_not_called()


@pytest.mark.parametrize("size", [(1280, 720), (1920, 1080), (1366, 768)])
def test_supported_aspect(size, tmp_path):
    six.SixPatrol(Mock(frame_viewport=NS(content_size=size)), tmp_path, {}).check_viewport()


def test_focus_wait_propagates_stop(monkeypatch, tmp_path):
    rt = Mock(stopped=False)
    rt._foreground_input.return_value.foreground.return_value = False
    rt.sleep.side_effect = TaskStopped("stop")
    monkeypatch.setattr(route, "focus_window", lambda hwnd, *, sleep: sleep(0.05))
    patrol = six.SixPatrol(rt, tmp_path, {})
    with pytest.raises(TaskStopped):
        patrol.focus_on_start()
    rt.stopped = True
    calibrator = cal.Calibrator(patrol, [], Mock(), Mock())
    for action in (patrol.capture, patrol.focus_on_start, calibrator.guard):
        with pytest.raises(TaskStopped):
            action()


@pytest.mark.parametrize("fallback", [(1700, -1800), (1701, 0), (0, -1801)])
def test_weak_probe_retries_default_scale_and_preserves_failure(monkeypatch, fallback):
    patrol = Mock(rt=Mock(stopped=False, capture_vertical_scale=1.0))
    c = cal.Calibrator(patrol, [], Mock(), Mock())
    c.fv = Mock()
    monkeypatch.setattr(c, "frame", Mock())
    monkeypatch.setattr(c, "ring", Mock(return_value=(Mock(), NS(cx=1, cy=1))))
    monkeypatch.setattr(c, "locate_pool", Mock(return_value=(None, Mock())))
    monkeypatch.setattr(cal.lake, "CoastalVision", Mock())
    hold = Mock()
    monkeypatch.setattr(cal.fv, "set_left_hold", hold)
    monkeypatch.setattr(cal, "choose_target", Mock(return_value=(10, 20)))
    response = Mock(side_effect=[(2000, 0), (0, -1900), fallback])
    monkeypatch.setattr(cal, "response", response)
    move = Mock(side_effect=cal.SampleUnavailable("no sample"))
    monkeypatch.setattr(c, "move", move)
    monkeypatch.setattr(c, "settle", Mock(side_effect=route.Lost("settle")))
    with pytest.raises(cal.SampleUnavailable):
        c.aim(NS(double=False), {"pools": {"1": {"x": 3.0, "y": 2.0}}})
    assert response.call_args.args[-1] == (1.0, 1.0)
    if fallback == (1700, -1800):
        move.assert_called_once_with(*fallback)
    else:
        move.assert_not_called()
    assert hold.call_args_list == [call(c.a, True), call(c.a, False)]


def test_recovery_can_wait_for_idle_without_transit_checks(tmp_path, monkeypatch):
    rt = Mock(stopped=False)
    patrol = six.SixPatrol(rt, tmp_path, {})
    patrol.recovery = Mock(seeking=False)
    patrol.recovery.watch.side_effect = route.Lost("blocked")
    patrol.recovery.clear_view.side_effect = [False] * 7 + [True, True]
    patrol.recovery.water_on_right.return_value = False
    rt.capture.side_effect = object
    patrol.fishing_vision = Mock()
    patrol.hold_generation = patrol.adapter.generation
    monkeypatch.setattr(patrol, "keep_running", Mock())
    monkeypatch.setattr(six, "pair_grid", lambda frame: 0)
    assert patrol.recover_crossing(rt.capture(), six.ROUTE[1])
    patrol.recovery.watch.assert_not_called()
    patrol.recovery.seeking = True
    with pytest.raises(route.Lost, match="blocked"):
        patrol.capture()


def test_stop_during_motion_is_not_lost(tmp_path):
    patrol = six.SixPatrol(Mock(stopped=True), tmp_path, {})
    with pytest.raises(TaskStopped):
        patrol.check_motion()


def test_route_log_omits_whitelist_and_screenshot_dir(tmp_path, monkeypatch):
    params = {
        "route_only": True,
        "fast_bite": True,
        "visit_whitelist": "private-player",
        "radiant_screenshot_dir": "C:/Users/private-folder/screenshots",
    }
    argv = NS(node_name="Obsyc_SixFishing", custom_action_param=params)
    monkeypatch.setattr(route, "data_directory", lambda _: tmp_path)
    monkeypatch.setattr(six, "SixRuntime", Mock())
    monkeypatch.setattr(six.SixPatrol, "focus_on_start", lambda self: None)
    monkeypatch.setattr(six.SixPatrol, "check_viewport", lambda self: None)
    monkeypatch.setattr(six.SixPatrol, "run", lambda self: self.params == params)
    assert route.PondRouteAction.run.__wrapped__(route.PondRouteAction(), Mock(), argv)
    log = next(tmp_path.rglob("route.log")).read_text(encoding="utf8")
    assert "fast_bite" in log
    assert "private-player" not in log and "private-folder" not in log
    assert params["visit_whitelist"] == "private-player"
    assert params["radiant_screenshot_dir"].endswith("private-folder/screenshots")

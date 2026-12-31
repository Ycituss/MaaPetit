"""Six-pond integration checks. No live window or game input required."""

import json
import re
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from obsyc.agent.action import pond_calibration as calibration
from obsyc.agent.action import pond_six as six
from obsyc.agent.action.pond_route import Lost
from obsyc.agent.diagnostics import diagnostic_image
from obsyc.agent.stamina import (
    FoodBagBackoff, FoodVision, StaminaReady, StaminaService, StaminaStopped, ToolIdlePolicy,
)
from obsyc.agent.stamina import portable
from obsyc.agent.task_control import TaskStopped

ROOT = Path(__file__).resolve().parents[1]


def test_six_tasks_are_opt_in_and_translated():
    manifest = json.loads((ROOT / "interface.json").read_bytes())
    assert manifest["import"].count("tasks/PondRoute.json") == 1
    raw = (ROOT / "tasks/PondRoute.json").read_text(encoding="utf8")
    ui = json.loads(raw)
    nodes = json.loads((ROOT / "resource/pipeline/pond_route.json").read_bytes())
    assert (
        {t["entry"] for t in ui["task"]}
        == set(nodes)
        == {"Obsyc_SixFishing", "Obsyc_SixCalibration"}
    )
    for task in ui["task"]:
        assert task["controller"] == ["petit_windows"]
        assert not task["default_check"]
        assert set(task["option"]) <= ui["option"].keys()
        assert nodes[task["entry"]]["custom_action"] == "obsyc.pond_route"
    for lang in ("zh_cn", "en_us"):
        strings = json.loads((ROOT / f"resource/i18n/{lang}.json").read_bytes())
        assert all(strings[k] for k in re.findall(r'"\$([\w.]+)"', raw))


def test_six_fishing_target_quality_option():
    ui = json.loads((ROOT / "tasks/PondRoute.json").read_bytes())
    nodes = json.loads((ROOT / "resource/pipeline/pond_route.json").read_bytes())
    task = next(t for t in ui["task"] if t["name"] == "six_fishing")
    assert "SixFishing_TargetQuality" in task["option"]
    opt = ui["option"]["SixFishing_TargetQuality"]
    assert opt["type"] == "select"
    assert (
        opt["default_case"]
        == nodes["Obsyc_SixFishing"]["custom_action_param"]["target_quality"]
        == "all"
    )
    cases = {
        c["name"]: c["pipeline_override"]["Obsyc_SixFishing"]["custom_action_param"]["target_quality"]
        for c in opt["cases"]
    }
    assert cases == {
        "all": "all",
        "gold_priority": "gold_priority",
        "gold_only": "gold_only",
    }


def test_separate_cast_models_and_viewport_keys():
    models = [six.seed_model(calibration.SEED_KEY, n) for n in "123"]
    assert all(models) and len({id(m) for m in models}) == 3

    assert six.seed_model(("pond", 1920, 1200), "1") is None
    assert calibration.profile_key(
        NS(frame_viewport=NS(content_size=(1920, 1200)))
    ) == ("pond", 1920, 1200)


def test_invalid_calibration_preserves_previous_profile(tmp_path, monkeypatch):
    dest = tmp_path / "profile.json"
    monkeypatch.setattr(calibration, "profile_path", lambda key: dest)
    key = calibration.SEED_KEY
    data = {"version": 2, "size": [1280, 720], "ppd": 18.75, "pools": {}}
    calibration.save_profile(key, data)
    before = dest.read_bytes()
    with pytest.raises(Lost):
        calibration.save_profile(key, dict(data, ppd=float("nan")))
    assert dest.read_bytes() == before
    assert calibration.load_profile(key) == data
    assert calibration.load_profile(("pond", 1920, 1200)) == {}


def test_water_and_target_do_not_cross_the_divider():
    both, single = six.ROUTE[:2]
    mask = np.zeros((720, 1280), np.uint8)
    mask[150:415, 220:600] = 1
    assert six.valid_water(single, six.water_fractions(mask, single))
    assert not six.valid_water(both, six.water_fractions(mask, both))
    mask[218:415, 726:982] = 1
    assert six.valid_water(both, six.water_fractions(mask, both))
    assert not six.valid_water(single, six.water_fractions(mask, single))
    for x, left in [(599, True), (600, False)]:
        fish = NS(cx=x, cy=260)
        assert six.belongs("A3", fish) == left
        assert six.belongs("A2", fish) != left


def make_route(tmp_path):
    rt = Mock(stopped=False, frame_viewport=None)
    rt.capture.return_value = np.full((720, 1280, 3), 200, np.uint8)
    return six.SixPatrol(rt, tmp_path, {"laps": 0, "route_only": True})


@pytest.mark.parametrize("interrupted", [False, True])
def test_route_only_walks_one_lap_and_releases_controls(
    tmp_path, monkeypatch, interrupted
):
    route = make_route(tmp_path)
    route.params["six_debug"] = True
    monkeypatch.setattr(
        six,
        "six_water_segmenter",
        lambda: NS(ready=True),
    )
    monkeypatch.setattr(six, "ensure_walk_mode", Mock())
    for method in ("top", "stand", "start_running", "check_motion", "ready"):
        monkeypatch.setattr(route, method, Mock())
    visits = []

    def advance():
        visits.append((route.station.name, route.station.ponds))
        if interrupted:
            raise TaskStopped("stop")
        route.leg += 1

    monkeypatch.setattr(route, "advance", advance)
    if interrupted:
        with pytest.raises(TaskStopped):
            route.run()
    else:
        assert route.run()
        assert visits == [
            ("a1", ("A3", "A2")),
            ("a2", ("A1",)),
            ("b1", ("B3", "B2")),
            ("b2", ("B1",)),
        ]
        assert route.station.name == "a1"
    route.adapter.release.assert_called_once()
    route.rt.press_key.assert_not_called()
    expected, _ = diagnostic_image(route.last, full_frame=True)
    assert np.array_equal(
        cv2.imdecode(np.fromfile(tmp_path / "initial.png", np.uint8), 1), expected
    )
    assert np.any(expected != route.last)


def test_motion_stops_on_focus_or_generation_change(tmp_path):
    route = make_route(tmp_path)
    route.hold_generation = route.adapter.generation = 1
    route.adapter.foreground.return_value = False
    with pytest.raises(Lost):
        route.check_motion()
    route.adapter.foreground.return_value = True
    route.adapter.generation = 2
    with pytest.raises(Lost):
        route.check_motion()


def portable_fixture(monkeypatch):
    rt = Mock(stopped=False)
    vision = Mock(spec=FoodVision, ready=True, bag_backoff=FoodBagBackoff())
    vision.metrics = None
    status = NS(hud_visible=True, food_configured=True, hunger_zero=False)
    vision._inspect_with_key.return_value = (status, (200, 200))
    service = StaminaService(rt, vision)
    monkeypatch.setattr("obsyc.agent.stamina.service.read_digit", lambda *args: 6)
    monkeypatch.setattr(
        "obsyc.agent.stamina.service.task_time",
        NS(monotonic=iter(i / 10 for i in range(1, 100)).__next__),
    )
    return service, status


@pytest.mark.parametrize("attr", ["stopped", "grace", "disabled", "hidden", "paused"])
def test_travel_food_respects_stamina_guards(monkeypatch, attr):
    service, status = portable_fixture(monkeypatch)
    service.runtime.stopped = attr == "stopped"
    service.metrics.grace_until = float("inf") if attr == "grace" else 0
    service.auto_eat = attr != "disabled"
    status.hud_visible = attr != "hidden"
    service.vision.bag_backoff.openings = 3 if attr == "paused" else 0
    release = Mock()
    for _ in range(3):
        assert service.try_portable_food(
            np.zeros((720, 1280, 3), np.uint8), policy=ToolIdlePolicy(release_controls=release)
        ) is None
    release.assert_not_called()
    service.runtime.press_key.assert_not_called()


def test_movement_reacquires_logical_keys_after_release(tmp_path):
    from contextlib import contextmanager

    route = make_route(tmp_path)
    adapter = route.adapter
    adapter.held = set()
    adapter.bindings = {
        "forward": NS(code=72, kind="key"),
        "toggle_run": NS(code=17, kind="key"),
    }
    entered = []

    @contextmanager
    def hold(names):
        entered.append(tuple(names))
        adapter.held.update(adapter.bindings[n].code for n in names)
        try:
            yield adapter
        finally:
            adapter.held.clear()

    route.rt.pressed_keys = hold
    route.start_running()
    route.keep_running()
    assert adapter.held == {72, 17}
    adapter.held.clear()
    route.keep_running()
    assert entered == [("forward", "toggle_run")] * 2
    route.movement_keys.close()
    assert not adapter.held


def test_patrol_fishes_six_ponds_and_stops_at_lap_limit(tmp_path, monkeypatch):
    route = make_route(tmp_path)
    route.params.update(laps=1, route_only=False)
    monkeypatch.setattr(six, "ensure_walk_mode", Mock())
    for method in (
        "top",
        "stand",
        "start_running",
        "check_motion",
        "ready",
        "resume_single",
    ):
        monkeypatch.setattr(route, method, Mock())
    visits = []

    def visit(pond):
        visits.append(pond)
        return False

    def advance():
        route.leg += 1
        assert route.leg <= 4

    monkeypatch.setattr(route, "advance", advance)
    fishing = NS(seg=NS(ready=True), visit=visit)
    assert route.run(fishing)
    assert visits == ["A3", "A2", "A1", "B3", "B2", "B1"]
    route.adapter.release.assert_called_once()


def test_travel_food_requires_distinct_frames_and_shared_recovery(monkeypatch):
    service, _ = portable_fixture(monkeypatch)
    release = Mock()
    policy = ToolIdlePolicy(release_controls=release)
    frame = np.zeros((720, 1280, 3), np.uint8)

    def recover(runtime, vision, image, idle, metrics, pending):
        release.assert_called_once()
        assert runtime is service.runtime and vision is service.vision
        assert metrics is service.metrics and idle is policy and callable(pending)
        return True, 1, image, ""

    monkeypatch.setattr("obsyc.agent.stamina.service.recover_stamina", recover)
    assert service.try_portable_food(frame, policy=policy, allow_eat=False) is None
    assert service.try_portable_food(frame, policy=policy) is None
    release.assert_not_called()
    result = service.try_portable_food(frame.copy(), policy=policy)
    assert isinstance(result, StaminaReady) and result.eats_added == 1
    assert service.metrics.grace_until > 5
    service.runtime.press_key.assert_not_called()


def test_efficiency_window_and_recovery_time(monkeypatch):
    now = 0.0
    monkeypatch.setattr(six, "time", NS(monotonic=lambda: now))
    fishing = NS(route=Mock(), rt=Mock(stopped=False), count=NS(casts=3, catches=2))
    meter = six.EfficiencyMeter(fishing)
    meter.record("A2", 2, 1)
    now = 10.0
    meter.pause()
    now = 20.0
    meter.pause()
    meter.resume()
    now = 1799.0
    meter.record("B2", 1, 1)
    meter.report()
    fishing.rt.log.assert_not_called()
    now = 1800.0
    meter.report()
    meter.report()
    fishing.rt.log.assert_called_once()
    event = fishing.route.event.call_args.args[0]
    assert "recent=1" in event and "pool2=2/3" in event
    assert "recasts=1 recoveries=1 recovery_s=10.00" in event
    now = 1810.0
    meter.report(final=True)
    assert "final=1" in fishing.route.event.call_args.args[0]


def test_recovery_requires_two_fresh_matching_frames_and_releases_forward(
    tmp_path, monkeypatch
):
    from contextlib import contextmanager

    route = make_route(tmp_path)
    recovery = six.SixRecovery(NS(route=route, visit_leg=None, count=NS(catches=3)))
    frame = route.rt.capture()
    fresh = frame.copy()
    recovery.idle_frame = Mock(side_effect=[frame, frame, fresh])
    recovery.locate = Mock(return_value=(1, NS(x=12, y=6), 10))
    monkeypatch.setattr(six, "pair_grid", lambda frame: 0)

    @contextmanager
    def hold(keys):
        assert keys == ["forward"]
        yield
        assert not route.recovered

    route.rt.pressed_keys = hold
    assert recovery.walk_to_corner()
    assert recovery.idle_frame.call_count == 3
    assert route.recovered and route.last is fresh
    assert route.station.name == "a2" and route.leg == 0


@pytest.mark.parametrize("outcome", ["ok", "yaw", "stop"])
def test_meal_waits_for_alignment_and_resumes_same_leg(tmp_path, monkeypatch, outcome):
    s, recovery = recovery_fixture(tmp_path)
    route = s.route
    route.leg = 1
    route.hold_generation = route.adapter.generation
    route.adapter.buttons = set()
    route.keep_running = Mock()
    route.rt.capture.side_effect = lambda: np.zeros((720, 1280, 3), np.uint8)
    recovery.clear_view = Mock(return_value=True)
    monkeypatch.setattr(six, "pair_grid", lambda frame: 10 if outcome == "yaw" else 0)
    s.food_watch = Mock()
    frame = route.rt.capture()
    s.food_watch.try_portable_food.return_value = (
        StaminaStopped(frame) if outcome == "stop" else StaminaReady(frame, 1, True)
    )
    if outcome == "ok":
        assert recovery.crossing_food(frame, allow_eat=True) is not None
        assert route.leg == 1 and s.count.eats == 1
        route.keep_running.assert_called_once()
        assert recovery.meter.meals == recovery.meter.meal_resumes == 1
    else:
        with pytest.raises(TaskStopped if outcome == "stop" else Lost):
            recovery.crossing_food(frame, allow_eat=True)
        route.keep_running.assert_not_called()
    route.rt.press_key.assert_not_called()


def test_pool_two_trace_pairs_only_same_frame_and_skips_first_cast_success():
    trace = six.PoolTwoTrace("A2", NS(cx=800, cy=250))
    trace.hold = NS(dx=600)
    frame = object()
    trace.observe_ring(frame, NS(state="hit", cx=812, cy=255))
    fish = NS(cx=805, cy=258)
    trace.scan(object(), [fish])
    trace.scan(frame, [fish, fish])
    assert trace.pair is None
    trace.scan(frame, [fish])
    assert trace.pair == (7, -3)
    session = NS(rt=NS(stopped=False), route=Mock())
    result = NS(status="caught", cancel_reason="")
    trace.finish(session, result, 1)
    session.route.save_pool_two.assert_not_called()
    trace.finish(session, result, 2)
    session.route.save_pool_two.assert_called_once_with(trace)


def test_pool_two_image_limit_and_uid_mask(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    route = make_route(tmp_path)
    frame = route.rt.capture()
    route.params["six_debug"] = True
    with ThreadPoolExecutor(max_workers=1) as saver:
        route.saver = saver
        for pond in ("A2", "B2"):
            trace = six.PoolTwoTrace(pond, NS(cx=800, cy=250))
            trace.first = frame
            for _ in range(9):
                route.save_pool_two(trace)
    masked, _ = diagnostic_image(frame, full_frame=True)
    assert np.any(masked != frame)
    for pond in ("A2", "B2"):
        images = list(tmp_path.glob(f"pool2_{pond}_*.png"))
        assert len(images) == 8
        assert np.array_equal(cv2.imdecode(np.fromfile(images[0], np.uint8), 1), masked)


def test_automatic_calibration_and_legacy_modes():
    nodes = json.loads((ROOT / "resource/pipeline/pond_route.json").read_bytes())
    ui = json.loads((ROOT / "tasks/PondRoute.json").read_bytes())
    node = nodes["Obsyc_SixCalibration"]
    assert node["timeout"] == 300000
    assert (
        node["custom_action_param"]["calibration"]
        == ui["option"]["SixCalibration_Mode"]["default_case"]
        == "auto_all"
    )
    assert calibration.usable_pools("auto_all", six.ROUTE[0]) == ("3", "2", "1")
    assert calibration.usable_pools("both", six.ROUTE[0]) == ("3", "2")
    assert calibration.usable_pools("pool1", six.ROUTE[1]) == ("1",)
    with pytest.raises(Lost):
        calibration.usable_pools("auto_all", six.ROUTE[1])
    assert "SixFishing_Pool3Left" not in ui["task"][0]["option"]


@pytest.mark.parametrize("interrupted", [True, False])
def test_calibration_transfer_releases_keys_and_checks_a2(
    tmp_path, monkeypatch, interrupted
):
    route = make_route(tmp_path)
    route.adapter.held = set()
    route.adapter.buttons = set()
    cal = calibration.Calibrator(
        route, six.ROUTE, six.seed_model, six.six_water_segmenter
    )
    cal.frame = Mock(return_value=route.rt.capture())
    cal.travel_view = Mock()
    cal.bank = Mock(side_effect=six.ROUTE[:2])
    monkeypatch.setattr(calibration, "ensure_walk_mode", Mock())
    route.start_running = Mock()
    released = Mock()
    route.movement_keys.callback(released)

    def advance():
        assert route.calibration_guard is cal.travel_view
        if interrupted:
            raise TaskStopped("stop")
        route.leg += 1

    route.advance = advance
    if interrupted:
        with pytest.raises(TaskStopped):
            cal.go_to_a2()
    else:
        assert cal.go_to_a2() == six.ROUTE[1]
    released.assert_called_once()
    route.adapter.release.assert_called_once()
    assert route.calibration_guard is None and route.hold_generation is None


def test_default_route_only_logs_checkpoints_and_failure(tmp_path):
    route = make_route(tmp_path)
    route.last = route.rt.capture()
    route.event("initial", "initial")
    route.event("ready a1", "ready_a1")
    route.event("verbose_sample")
    assert not list(tmp_path.glob("*.png"))
    route.event("reason", "failed")
    text = (tmp_path / "route.log").read_text(encoding="utf8")
    assert "ready a1" in text and "reason" in text and "verbose_sample" not in text
    masked, _ = diagnostic_image(route.last, full_frame=True)
    assert np.array_equal(
        cv2.imdecode(np.fromfile(tmp_path / "failed.png", np.uint8), 1), masked
    )


def test_six_uses_standard_water_model(monkeypatch):
    model = object()
    factory = Mock(return_value=model)
    monkeypatch.setattr(six.lake, "get_inland_segmenter", factory)
    assert six.six_water_segmenter() is model
    factory.assert_called_once_with(six.DEFAULT_INLAND_LINE_MODEL)


@pytest.mark.parametrize(
    "other_brightness,previous,expected",
    [(155, 640, 640), (220, 640, None), (155, 680, None), (155, None, None)],
)
def test_divider_rejects_ambiguous_reflections(other_brightness, previous, expected):
    frame = np.zeros((720, 1280, 3), np.uint8)
    frame[160:460, 630:651] = 220
    frame[160:460, 710:731] = other_brightness
    # A short bright glint near the ring cannot establish a second waterfall.
    frame[280:300, 710:731] = 240
    water = np.ones(frame.shape[:2], np.uint8)
    info = {}
    assert calibration.divider_x(frame, water, previous=previous, info=info) == expected
    assert len(info["candidates"]) == 2
    if expected is not None:
        assert info["method"] == "foam_continuity"
        assert info["bright_rows"][640] >= 0.70
        assert calibration.divider_x(frame, previous=previous) is None
        water[:, :640] = 0
        assert calibration.divider_x(frame, water, previous=previous) is None


def test_divider_diagnostics_are_masked_and_only_saved_in_debug(tmp_path):
    route = make_route(tmp_path)
    cal = calibration.Calibrator(
        route, six.ROUTE, six.seed_model, six.six_water_segmenter
    )
    frame = route.rt.capture()
    cal.ring_images = {"divider_3_first": frame, "other": frame}
    cal.save_ring_evidence(attempt=1)
    assert not list(tmp_path.glob("*.png"))
    route.params["six_debug"] = True
    for attempt in (1, 2):
        cal.save_ring_evidence(attempt=attempt)
        expected, _ = diagnostic_image(frame, full_frame=True)
        image = tmp_path / f"cal_ring_divider_3_first_try{attempt}.png"
        assert np.array_equal(cv2.imdecode(np.fromfile(image, np.uint8), 1), expected)
    assert not list(tmp_path.glob("cal_ring_other_try*.png"))


def recovery_fixture(tmp_path):
    route = make_route(tmp_path)
    s = Mock(
        route=route,
        rt=route.rt,
        adapter=route.adapter,
        food_watch=None,
        per_visit=0,
        look=False,
    )
    s.count = six.lake._SessionCounters()
    s.stop.check.return_value = s.stop.timed_stop.return_value = None
    recovery = six.SixRecovery(s)
    recovery.clear_popup = Mock()
    recovery.restore = Mock()
    recovery.meter.report = Mock()
    return s, recovery


@pytest.mark.parametrize(
    "status", ["stop", "network_failed", "network_disconnected", "overlay_blocked"]
)
def test_engine_stop_never_restarts_navigation(status, tmp_path, monkeypatch):
    from obsyc.agent.action.pond_fishing import PondFishing
    from obsyc.agent.action.pond_route import PondAborted

    s, recovery = recovery_fixture(tmp_path)

    def run(session):
        session.count.stop_reason = "terminal reason"
        if status in ("stop", "network_failed"):
            session.confirm.return_value = (NS(cx=20, cy=50), None)
            session.cast.return_value = NS(status=status, cancel_reason="")
            return PondFishing.visit(session, "A2")
        monkeypatch.setattr(
            six.lake, "_guard_patrol_frame", lambda *a, **kw: (status, None)
        )
        return PondFishing.check_hud(session)

    s.route.run = Mock(side_effect=run)
    recovery.restore.side_effect = AssertionError("terminal outcome was retried")
    with pytest.raises(PondAborted, match="terminal reason"):
        recovery.run()
    assert s.count.stop_reason == "terminal reason"
    s.adapter.release.assert_called_once()


@pytest.mark.parametrize("error", [OSError("disk"), RuntimeError("unexpected")])
def test_unexpected_errors_release_controls_without_retry(error, tmp_path):
    s, recovery = recovery_fixture(tmp_path)
    s.route.run = Mock(side_effect=error)
    recovery.restore.side_effect = AssertionError("unexpected exception was retried")
    with pytest.raises(type(error), match=str(error)):
        recovery.run()
    s.adapter.release.assert_called_once()


def test_position_retries_bounded_until_progress(tmp_path):
    from obsyc.agent.action.pond_route import PondAborted

    s, recovery = recovery_fixture(tmp_path)

    def run(session):
        if s.route.run.call_count == 3:
            session.count.catches += 1
        if s.route.run.call_count > 8:
            pytest.fail("retry limit missing")
        raise Lost("bank missing")

    s.route.run = Mock(side_effect=run)
    with pytest.raises(PondAborted, match="bank missing"):
        recovery.run()
    assert recovery.restore.call_count == 2 + recovery.MAX_STALLED_RETRIES
    assert s.route.recovery is None


@pytest.mark.parametrize(
    "error,expected",
    [
        (None, "completed"),
        (TaskStopped("stop"), "stopped"),
        (six.FocusLost(), "interrupted"),
        (six.GameWindowClosed("closed"), "interrupted"),
        (ValueError("unexpected"), "interrupted"),
    ],
)
def test_pond_session_outcome_preserves_cancellation_and_failure(
    tmp_path, error, expected
):
    from obsyc.agent.action.pond_fishing import PondFishing

    s, _ = recovery_fixture(tmp_path)
    if error is None:
        s.run_session.return_value = True
        assert PondFishing.run(s)
    else:
        s.run_session.side_effect = error
        with pytest.raises(type(error)):
            PondFishing.run(s)
    assert s.stats.finish.call_args.kwargs["status"] == expected
    s.adapter.release.assert_called_once()


@pytest.mark.parametrize("value,expected", [(7, 1), (8, 1), (9, 1), (6, 0), (None, 0)])
def test_food_receipt_requires_recognized_high_digit_on_fresh_frames(value, expected):
    gauge = portable.PortableGauge()
    frame = np.zeros((720, 1280, 3), np.uint8)
    if value is None:
        frame[161:176, 132:138] = 245
    else:
        frame[161:177, 132:144] = portable._GLYPHS[value, :, :, None] * 245
    assert not gauge.restored(frame, (200, 200), 1.0, 10.3)
    assert not gauge.restored(frame, (200, 200), 1.0, 10.4)
    assert gauge.restored(frame.copy(), (200, 200), 1.0, 10.5) == expected


@pytest.mark.parametrize("key", [(40, 100), (100, 2), (300, 200), (200, 300)])
def test_food_receipt_skips_invalid_rois(key):
    frame = np.zeros((200, 200, 3), np.uint8)
    assert not portable.PortableGauge().restored(frame, key, 1.0, 0.1)


def make_six_fishing(tmp_path, monkeypatch):
    from obsyc.agent.action import pond_fishing as pf

    route = make_route(tmp_path)
    route.rt.controller = object()
    route.rt.display_profile = None
    route.rt.context = None
    monkeypatch.setattr(
        six.SixFishing, "water_segmenter", staticmethod(lambda: NS(ready=True))
    )
    monkeypatch.setattr(six.lake, "get_fish_detector", lambda: NS(ready=True))
    monkeypatch.setattr(
        six.PairFishing,
        "vision_type",
        staticmethod(
            lambda *a, **kw: NS(bite_ready=True, first_check=None, hooked_at=None)
        ),
    )
    monkeypatch.setattr(six.lake, "CoastalVision", lambda: NS(reticle_ready=True))
    monkeypatch.setattr(six.lake, "FoodVision", lambda **kw: NS(ready=True))
    monkeypatch.setattr(six.lake, "DialogueDetector", lambda **kw: NS())
    monkeypatch.setattr(
        six.lake.NetworkReconnectGuard, "from_context", lambda *a, **kw: NS()
    )
    monkeypatch.setattr(six.lake, "FishingSessionTracker", lambda *a, **kw: NS())
    monkeypatch.setattr(six, "SixCastVision", lambda cv, fv, rt: cv)
    monkeypatch.setattr(six, "StaminaService", lambda *a, **kw: None)
    assert pf.PondFishing.sample_mode == "inland_lake"
    return six.SixFishing(route, "task-1815")


def test_six_fishing_initializes_visual_sampler(tmp_path, monkeypatch):
    from obsyc.agent.coastal_samples import CoastalSampleCollector

    monkeypatch.delenv("PI_OBSYC_COASTAL_SAMPLES", raising=False)
    session = make_six_fishing(tmp_path, monkeypatch)
    assert isinstance(session.sampler, CoastalSampleCollector)
    assert session.sampler.mode == "inland_lake"
    assert session.sampler.controller is session.rt.controller
    assert session.sampler.enabled is False


def test_six_fishing_cast_forwards_sampler(tmp_path, monkeypatch):
    session = make_six_fishing(tmp_path, monkeypatch)
    session.pond = "A1"
    monkeypatch.setattr(session, "cast_setup", lambda frame: (session.adapter, {}))
    fish_target = Mock(return_value=NS(status="caught", cancel_reason=""))
    monkeypatch.setattr(six.lake, "_fish_confirmed_target", fish_target)

    target = NS(cx=320.0, cy=240.0, is_gold=False)
    frame = np.zeros((720, 1280, 3), np.uint8)
    result = session.cast(target, frame)

    assert result.status == "caught"
    fish_target.assert_called_once()
    assert fish_target.call_args.kwargs["sampler"] is session.sampler

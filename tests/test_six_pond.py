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
from obsyc.agent.action.pond_fishing import PondFishing
from obsyc.agent.action.pond_route import Lost, PondAborted
from obsyc.agent.diagnostics import diagnostic_image
from obsyc.agent.stamina import (
    EatFailure, FoodBagBackoff, FoodVision, StaminaBlocked, StaminaReady,
    StaminaService, StaminaStopped, ToolIdlePolicy,
)
from obsyc.agent.stamina import portable
from obsyc.agent.task_control import TaskStopped

ROOT = Path(__file__).resolve().parents[1]


def test_six_tasks_are_opt_in_and_translated():
    manifest = json.loads((ROOT / "interface.json").read_bytes())
    assert manifest["import"].count("tasks/PondRoute.json") == 1
    assert "tasks/Fishing.json" in manifest["import"]
    shared = json.loads((ROOT / "tasks/Fishing.json").read_bytes())["option"]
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
        assert set(task["option"]) <= ui["option"].keys() | shared.keys()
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
    status = NS(hud_visible=True, food_configured=True, hunger_zero=False, low_stamina_toast=False)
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


def test_portable_zero_template_can_prime_before_departure(monkeypatch):
    service, status = portable_fixture(monkeypatch)
    status.hunger_zero = True
    monkeypatch.setattr("obsyc.agent.stamina.service.read_digit", lambda *args: None)
    frame = np.zeros((720, 1280, 3), np.uint8)
    service.runtime.capture.side_effect = lambda: frame.copy()
    service._eat = Mock(return_value=StaminaReady(frame.copy(), 1))
    policy = ToolIdlePolicy(continue_moving=lambda _: True, release_controls=Mock())
    assert service.try_portable_food(frame, policy=policy, allow_eat=False) is None
    assert service.try_portable_food(frame, policy=policy) is None
    service._eat.assert_not_called()
    result = service.try_portable_food(frame.copy(), policy=policy)
    assert isinstance(result, StaminaReady) and result.eats_added == 1 and not result.released
    assert service._eat.call_args.kwargs["optional"] is False
    service.runtime.sleep.assert_not_called()
    policy.release_controls.assert_not_called()


@pytest.mark.parametrize("leg", [1, 3])
def test_start_long_crossing_checks_food_before_first_travel_wait(tmp_path, monkeypatch, leg):
    s, recovery = recovery_fixture(tmp_path)
    route = s.route
    route.leg = leg
    route.hold_generation = route.adapter.generation
    route.adapter.held = {87, 160}
    route.movement = {87, 160}
    route.recovery = recovery
    route.food_watch = s.food_watch = Mock()
    route.pending_right = NS(leg=leg, generation=route.adapter.generation, sent=1694, goal=1694, last_send=0)
    frame = route.rt.capture()
    first, second = frame.copy(), frame.copy()
    route.rt.capture.side_effect = [first, second]
    route.verify = Mock(return_value=False)
    recovery.water_on_right = Mock(return_value=False)
    monkeypatch.setattr(six, "pair_grid", lambda img: 0.1)
    seen = []

    def sample(img, *, allow_eat):
        assert route.adapter.held == {87, 160}
        seen.append((img is first, img is second, allow_eat))
        return 0.0 if allow_eat else None

    recovery.crossing_food = sample
    route.adapter.wait.side_effect = TaskStopped("end of departure")
    with pytest.raises(TaskStopped, match="end of departure"):
        route.advance()
    assert seen == [(True, False, False), (False, True, True)]
    route.food_watch.discard_portable_sample.assert_called_once()


def test_travel_food_requires_distinct_frames_and_shared_recovery(monkeypatch):
    service, _ = portable_fixture(monkeypatch)
    release = Mock()
    policy = ToolIdlePolicy(release_controls=release)
    frame = np.zeros((720, 1280, 3), np.uint8)

    stationary = frame.copy()
    service.runtime.capture.return_value = stationary

    def recover(runtime, vision, image, idle, metrics, pending, *, optional):
        release.assert_called_once()
        assert optional and image is stationary
        assert pending.trigger_source == "portable_gauge"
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


def test_optional_meal_can_skip_inconclusive_precheck_but_not_a_failed_press(monkeypatch):
    service, _ = portable_fixture(monkeypatch)
    frame = np.zeros((720, 1280, 3), np.uint8)
    service.runtime.capture.side_effect = lambda: frame.copy()

    def blocked(runtime, vision, image, idle, metrics, pending, *, optional):
        assert optional
        metrics.timed_out = True
        metrics.failure = EatFailure.HIDDEN
        return False, 0, image, "快捷栏不可见"

    monkeypatch.setattr("obsyc.agent.stamina.service.recover_stamina", blocked)
    policy = ToolIdlePolicy(release_controls=Mock())
    assert service.try_portable_food(frame, policy=policy) is None
    result = service.try_portable_food(frame.copy(), policy=policy)
    assert isinstance(result, StaminaReady) and result.released and result.eats_added == 0
    assert service.metrics.failure is None and not service.metrics.timed_out

    def failed_press(runtime, vision, image, idle, metrics, pending, *, optional):
        metrics.counts["press_attempts"] += 1
        return blocked(runtime, vision, image, idle, metrics, pending, optional=optional)

    monkeypatch.setattr("obsyc.agent.stamina.service.recover_stamina", failed_press)
    assert service.try_portable_food(frame, policy=policy) is None
    result = service.try_portable_food(frame.copy(), policy=policy)
    assert isinstance(result, StaminaBlocked)
    assert result.failure == EatFailure.HIDDEN


def hidden_slot_fixture(tmp_path):
    session = six.SixFishing.__new__(six.SixFishing)
    session.route = make_route(tmp_path)
    session.route.recovery = Mock()
    session.rt = session.route.rt
    session.rt.capture.side_effect = lambda: np.zeros((720, 1280, 3), np.uint8)
    session.rt.find_text.return_value = None
    session.adapter = session.route.adapter
    session.dialog = Mock()
    session.dialog.detect.return_value = None
    session.count = six.lake._SessionCounters()
    session.count.stop_reason = "快捷栏不可见"
    session.food_hud_retry_at = None
    session.stop = Mock()
    session.stop.timed_stop.return_value = None
    session.skip = []
    vision = Mock(spec=FoodVision, ready=True, bag_backoff=FoodBagBackoff(), toast_ready=True)
    vision.eat_rejected.return_value = False
    vision.inspect.return_value = NS(low_stamina_toast=False)
    session.stamina = StaminaService(session.rt, vision, metrics=session.count.eat_metrics)
    return session


def test_retry_hidden_food_hud_once_per_catch(tmp_path, monkeypatch):
    session = hidden_slot_fixture(tmp_path)
    metrics = session.count.eat_metrics
    calls = []

    def visit(self, pond):
        calls.append(pond)
        metrics.timed_out = True
        metrics.failure = EatFailure.HIDDEN
        metrics.counts["precheck_timeouts"] += 3
        raise PondAborted("快捷栏不可见")

    monkeypatch.setattr(PondFishing, "visit", visit)
    with pytest.raises(PondAborted, match="快捷栏不可见"):
        session.work_pond("A3")
    assert calls == ["A3", "A3"]
    assert session.rt.capture.call_count == 2
    session.adapter.release.assert_called_once()
    session.rt.press_key.assert_not_called()
    session.route.recovery.seek.assert_not_called()


@pytest.mark.parametrize("case", ["stale", "press", "bag", "popup", "toast", "frozen", "empty", "busy"])
def test_no_retry_when_hidden_slot_is_unsafe(tmp_path, case):
    session = hidden_slot_fixture(tmp_path)
    metrics = session.count.eat_metrics
    checkpoint = session.stamina.precheck_counts()
    metrics.failure = EatFailure.EMPTY if case == "empty" else EatFailure.HIDDEN
    metrics.timed_out = True
    metrics.counts["precheck_timeouts"] += int(case != "stale")
    metrics.counts["press_attempts"] += int(case == "press")
    if case == "bag":
        session.stamina.vision.bag_backoff.openings = 3
    if case == "popup":
        session.dialog.detect.return_value = True
    if case == "toast":
        session.stamina.vision.inspect.return_value = NS(low_stamina_toast=True)
    if case == "frozen":
        session.rt.capture.side_effect = None
        session.rt.capture.return_value = np.zeros((720, 1280, 3), np.uint8)
    if case == "busy":
        session.route.recovery.clear_view.return_value = False
    assert not session.retry_hidden_food_hud(checkpoint)
    assert session.count.stop_reason == "快捷栏不可见"
    session.rt.press_key.assert_not_called()


def test_recovery_uses_stationary_water_when_bank_edge_is_obscured(tmp_path, monkeypatch):
    _, recovery = recovery_fixture(tmp_path)
    frame = recovery.rt.capture()
    recovery.idle_frame = Mock(return_value=frame.copy())
    monkeypatch.setattr(six, "pair_grid", lambda frame: 0)
    monkeypatch.setattr(six, "white_corner", lambda frame: NS(x=794, y=647, yaw=0))
    monkeypatch.setattr(six, "bank_pose", lambda station, *args: 600 if station.double else None)
    monkeypatch.setattr(six, "bank_edges", lambda *a: False)
    monkeypatch.setattr(six, "landmark", lambda *a: 600)
    monkeypatch.setattr(six, "water_fractions", lambda *a: (0.8, 0.8))
    recovery.r.seg = Mock()

    assert recovery.locate(frame) is None
    assert recovery.confirm(frame)
    monkeypatch.setattr(six, "water_fractions", lambda *a: (0.5, 0.5))
    assert not recovery.confirm(frame)
    recovery.r.seg.segment.return_value = None
    assert not recovery.confirm(frame)


def test_later_location_retry_scans_before_walking(tmp_path, monkeypatch):
    _, recovery = recovery_fixture(tmp_path)
    recovery.failures = 2
    recovery.idle_frame = Mock(return_value=recovery.rt.capture())
    recovery.confirm = Mock(return_value=False)
    recovery.scan_headings = Mock(return_value=True)
    recovery.walk_to_corner = Mock()
    monkeypatch.setattr(six, "pair_grid", lambda frame: 0)
    recovery.r.top = Mock()
    recovery.r.turn = Mock()
    recovery.water_on_right = Mock(return_value=False)

    assert recovery.seek()
    recovery.scan_headings.assert_called_once_with()
    recovery.walk_to_corner.assert_not_called()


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

    session, recovery = recovery_fixture(tmp_path)
    route = session.route
    session.visit_leg = None
    session.count.catches = 3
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
    s.dialog.detect.return_value = None
    s.stop.check.return_value = s.stop.timed_stop.return_value = None
    recovery = six.SixRecovery(s)
    recovery.clear_popup = Mock()
    recovery.restore = Mock()
    recovery.meter.report = Mock()
    return s, recovery


def test_recovery_filters_clipped_scenery_but_blocks_centered_stars(tmp_path):
    s, recovery = recovery_fixture(tmp_path)
    s.adapter.buttons = set()
    s.fv.tool_tab_ready = True
    s.fv.is_tool_visible.return_value = s.fv.is_fishing_rod_equipped.return_value = True
    frame = s.rt.capture.return_value
    frame[:] = (58, 121, 52)
    cv2.ellipse(frame, (674, 221), (44, 49), 0, 0, 360, (70, 210, 245), -1)
    recovery.seeking = True
    assert recovery.idle_frame() is frame
    recovery.watch(frame)
    frame[:] = 0
    for x in (610, 670):
        cv2.ellipse(frame, (x, 192), (36, 38), 0, 0, 360, (40, 214, 247), -1)
    with pytest.raises(Lost, match="好友完成星标"):
        recovery.idle_frame()
    with pytest.raises(Lost, match="好友完成星标"):
        recovery.watch(frame)
    s.rt.ocr.assert_not_called()
    s.rt.click.assert_not_called()
    s.rt.press_key.assert_not_called()


@pytest.mark.parametrize(
    "buttons, idle, equipped, reason",
    [({0}, True, True, "鼠标按键"), (set(), False, False, "空闲主界面"), (set(), True, False, "装备鱼竿")],
)
def test_recovery_reports_why_idle_check_failed(tmp_path, buttons, idle, equipped, reason):
    s, recovery = recovery_fixture(tmp_path)
    s.adapter.buttons = buttons
    s.fv.tool_tab_ready = s.fv.rod_action_ready = True
    s.fv.is_tool_visible.return_value = idle
    s.fv.is_fishing_rod_equipped.return_value = equipped
    with pytest.raises(Lost, match=reason):
        recovery.idle_frame()
    s.rt.press_key.assert_not_called()


@pytest.mark.parametrize("status", ["stopped", "stop", "network_failed", "miss"])
def test_partial_reel_turn_rechecks_bank_only_for_recoverable_results(tmp_path, monkeypatch, status):
    route = make_route(tmp_path)
    s = six.SixFishing.__new__(six.SixFishing)
    s.route, s.rt, s.adapter = route, route.rt, route.adapter
    s.pond, s.pool_trackers = "B1", {}
    result = NS(status=status)

    def cast(self, *_args, **_kwargs):
        self.rt.reel_frame.sent = 520
        self.rt.reel_frame.goal = 1680
        return result

    monkeypatch.setattr(six.PairFishing, "cast", cast)
    if status == "miss":
        with pytest.raises(Lost, match="B1.*520/1680"):
            s.cast(None, None)
    else:
        assert s.cast(None, None) is result
    assert route.rt.reel_frame is None
    assert s.handoff is None and route.pending_right is None


@pytest.mark.parametrize(
    "status", ["stop", "network_failed", "network_disconnected", "overlay_blocked"]
)
def test_engine_stop_never_restarts_navigation(status, tmp_path, monkeypatch):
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
        if s.route.run.call_count > 13:
            pytest.fail("retry limit missing")
        raise Lost("bank missing")

    s.route.run = Mock(side_effect=run)
    with pytest.raises(PondAborted, match="bank missing"):
        recovery.run()
    assert recovery.restore.call_count == 2 + recovery.DEFAULT_STALLED_RETRIES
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


@pytest.mark.parametrize("case", ["right", "left", "front", "partial", "empty", "bad_yaw"])
def test_side_view_requires_water_on_right_only(tmp_path, monkeypatch, case):
    _, recovery = recovery_fixture(tmp_path)
    mask = np.zeros((720, 1280), np.uint8)
    if case != "empty":
        mask[170:660, 709:1160] = 255
    if case == "front":
        mask[170:660, 120:575] = 255
    if case == "left":
        mask = cv2.flip(mask, 1)
    if case == "partial":
        mask[460:, :] = 0
    monkeypatch.setattr(six, "pair_grid", lambda frame: 4 if case == "bad_yaw" else 0)
    recovery.r.seg = Mock()
    recovery.r.seg.segment.return_value = NS(water_mask=mask)
    assert recovery.water_on_right(recovery.rt.capture()) is (case == "right")


@pytest.mark.parametrize("stale", [False, True])
def test_scan_side_view_before_walking(tmp_path, monkeypatch, stale):
    _, recovery = recovery_fixture(tmp_path)
    frame = recovery.rt.capture()
    recovery.idle_frame = Mock(side_effect=lambda *a: frame if stale else frame.copy())
    recovery.water_on_right = Mock(return_value=True)
    recovery.r.turn = Mock()
    recovery.confirm = Mock(side_effect=[False, False, False, True])
    recovery.walk_to_corner = Mock()
    monkeypatch.setattr(six, "pair_grid", lambda frame: 0)
    assert recovery.seek() == (not stale)
    assert recovery.r.turn.call_count == (1 if stale else 2)
    if not stale:
        recovery.r.turn.assert_called_with(90)
    recovery.walk_to_corner.assert_not_called()


def test_stalled_navigation_keeps_original_cause(tmp_path):
    session, recovery = recovery_fixture(tmp_path)
    session.route.run = Mock(side_effect=Lost("前往 a2 超时"))
    recovery.restore.side_effect = Lost("未确认钓位")
    with pytest.raises(PondAborted, match="首次原因：前往 a2 超时.*最后原因：未确认钓位"):
        recovery.run()
    assert recovery.restore.call_count == 10


def test_recovered_departure_stops_movement_during_turn_and_needs_fresh_hits(tmp_path, monkeypatch):
    route = make_route(tmp_path)
    route.stationary_departure = True
    route.hold_generation = route.adapter.generation
    route.adapter.held = {1, 2}
    route.adapter.release.side_effect = route.adapter.held.clear
    route.keep_running = Mock(side_effect=lambda: route.adapter.held.update({1, 2}))
    now = 0.0

    def wait(*args, **kwargs):
        nonlocal now
        now += 0.6

    def turn(crossing):
        assert crossing is None
        assert not route.adapter.held

    def verify(station, frame):
        assert route.adapter.held == {1, 2}
        route.verified = NS(frame=frame, generation=route.adapter.generation, corner=None)
        return True

    frame = route.rt.capture()
    route.rt.capture.side_effect = [frame, frame, frame.copy()]
    route.adapter.wait.side_effect = wait
    monkeypatch.setattr(six, "time", NS(monotonic=lambda: now))
    monkeypatch.setattr(six, "pair_grid", lambda frame: 0)
    route.finish_right = turn
    route.verify = verify
    route.advance()
    assert route.leg == 1 and now > 1.7
    route.keep_running.assert_called_once_with()


def test_meal_can_wait_for_animation_before_restoring_movement(tmp_path, monkeypatch):
    session, recovery = recovery_fixture(tmp_path)
    route = session.route
    route.adapter.buttons = set()
    route.hold_generation = route.adapter.generation
    route.keep_running = Mock()
    frame = route.rt.capture()
    session.food_watch = Mock()
    session.food_watch.try_portable_food.return_value = StaminaReady(frame, 1, True)
    recovery.clear_view = Mock(side_effect=[True, False, False, True, True])
    route.rt.capture.side_effect = lambda: frame.copy()
    monkeypatch.setattr(six, "pair_grid", lambda frame: 0)
    assert recovery.crossing_food(frame, allow_eat=True) is not None
    route.keep_running.assert_called_once_with()
    assert session.count.eats == 1


@pytest.mark.parametrize("obstacle", ["仍在出发钓位", "水面仅在右侧"])
def test_departure_needs_two_fresh_observations_to_abort(tmp_path, monkeypatch, obstacle):
    route = make_route(tmp_path)
    route.recovery = Mock()
    route.recovery.departure_obstacle.return_value = obstacle
    route.hold_generation = route.adapter.generation
    route.keep_running = Mock()
    route.finish_right = Mock(return_value=False)
    route.verify = Mock(return_value=False)
    frame = route.rt.capture()
    route.rt.capture.side_effect = [frame, frame, frame.copy()]
    clock = iter([0.0, 0.0, 1.9, 2.1, 2.3])
    monkeypatch.setattr(six, "time", NS(monotonic=lambda: next(clock)))
    monkeypatch.setattr(six, "pair_grid", lambda frame: 0)
    with pytest.raises(Lost, match=obstacle):
        route.advance()
    assert route.leg == 0
    assert route.recovery.departure_obstacle.call_count == 3
    route.adapter.release.assert_called_once_with()


@pytest.mark.parametrize("limit, expected", [(1, 1), ("4", 4), (30, 30), (None, 10), (0, 10), (31, 10), (2.5, 10)])
def test_recovery_limit_is_bounded_and_honored(tmp_path, limit, expected):
    session, _ = recovery_fixture(tmp_path)
    session.route.params["recovery_attempts"] = limit
    recovery = six.SixRecovery(session)
    recovery.clear_popup = Mock()
    recovery.restore = Mock(side_effect=Lost("未确认钓位"))
    recovery.meter.report = Mock()
    session.route.run = Mock(side_effect=Lost("前往 b1 超时"))
    with pytest.raises(PondAborted, match=f"连续 {expected} 次"):
        recovery.run()
    assert recovery.restore.call_count == expected


def test_search_walks_only_two_forward_axes_even_after_scans(tmp_path, monkeypatch):
    session, recovery = recovery_fixture(tmp_path)
    frame = session.rt.capture()
    monkeypatch.setattr(six, "pair_grid", lambda frame: 0)
    recovery.idle_frame = Mock(side_effect=lambda *a: frame.copy())
    recovery.confirm = Mock(return_value=False)
    recovery.water_on_right = Mock(return_value=False)
    recovery.r.top = Mock()
    heading = 0
    walks = []

    def turn(degrees):
        nonlocal heading
        heading = (heading + degrees) % 360

    def walk():
        walks.append(heading)
        return False

    recovery.r.turn = turn
    recovery.walk_to_corner = walk
    for attempt in range(1, 7):
        recovery.failures = attempt
        recovery.reset()
        assert not recovery.seek()
    assert walks == [0, 90, 0, 90, 0, 90]


@pytest.mark.parametrize("moving", [False, True])
def test_recovery_walk_duration_and_release(tmp_path, monkeypatch, moving):
    from contextlib import nullcontext

    session, recovery = recovery_fixture(tmp_path)
    frame = session.rt.capture()
    now = 0.0

    def capture(delay):
        nonlocal now
        now += delay
        if moving:
            frame[:] = 255 - frame
        return frame.copy()

    monkeypatch.setattr(six, "time", NS(monotonic=lambda: now))
    monkeypatch.setattr(six, "pair_grid", lambda frame: 0)
    session.rt.pressed_keys.return_value = nullcontext()
    recovery.idle_frame = capture
    recovery.locate = Mock(return_value=None)
    assert not recovery.walk_to_corner()
    assert 7.99 <= now <= 8.01 if moving else 3.0 <= now < 3.2


@pytest.mark.parametrize("issue", ["hidden", "stale", "digit", "high", "stopped", "zero"])
def test_travel_meal_rechecks_only_transient_readings(monkeypatch, issue):
    service, status = portable_fixture(monkeypatch)
    first = np.zeros((720, 1280, 3), np.uint8)
    second, third, fourth = first.copy(), first.copy(), first.copy()

    def inspect(frame):
        if frame is third and issue == "hidden":
            return status, None
        if frame is third and issue == "zero":
            return NS(hud_visible=True, food_configured=True, hunger_zero=True), (200, 200)
        return status, (200, 200)

    def digit(frame, *args):
        if frame is third:
            return 9 if issue == "high" else None
        return 6

    service.vision._inspect_with_key.side_effect = inspect
    monkeypatch.setattr("obsyc.agent.stamina.service.read_digit", digit)
    service.runtime.capture.side_effect = [second if issue == "stale" else third, fourth]
    if issue == "stopped":
        service.runtime.sleep.side_effect = lambda _: setattr(service.runtime, "stopped", True)
    service._eat = Mock(return_value=StaminaReady(fourth, 1, True))
    policy = ToolIdlePolicy(release_controls=Mock())
    assert service.try_portable_food(first, policy=policy) is None
    result = service.try_portable_food(second, policy=policy)
    policy.release_controls.assert_called_once()
    if issue == "stopped":
        assert isinstance(result, StaminaStopped)
        service.runtime.capture.assert_not_called()
        service._eat.assert_not_called()
    elif issue == "high":
        assert isinstance(result, StaminaReady) and result.eats_added == 0
        service.runtime.capture.assert_called_once()
        service._eat.assert_not_called()
    else:
        assert isinstance(result, StaminaReady) and result.eats_added == 1
        service._eat.assert_called_once()
        assert service._eat.call_args.args[0] is (third if issue == "zero" else fourth)
        assert service._eat.call_args.kwargs["optional"] == (issue != "zero")


def test_aligned_meal_keeps_running_through_bank_confirmation(tmp_path, monkeypatch):
    s, recovery = recovery_fixture(tmp_path)
    route = s.route
    route.hold_generation = s.adapter.generation
    route.adapter.buttons = set()
    route.movement = {1, 2}
    route.adapter.held = {1, 2}
    route.rt.capture.side_effect = lambda: np.zeros((720, 1280, 3), np.uint8)
    recovery.clear_view = Mock(return_value=True)
    monkeypatch.setattr(six, "pair_grid", lambda frame: 0)
    route.event = Mock()
    s.food_watch = Mock()
    s.food_watch.try_portable_food.return_value = StaminaReady(route.rt.capture(), 1, False)
    assert recovery.crossing_food(route.rt.capture(), allow_eat=True) == 0
    route.adapter.release.assert_not_called()
    route.rt.pressed_keys.assert_not_called()
    assert "paused=0 eaten=1" in route.event.call_args.args[0]


@pytest.mark.parametrize("result", ["aligned", "drift", "unknown", "stale", "stopped"])
def test_portable_food_drift_releases_before_patrol_rechecks_heading(tmp_path, monkeypatch, result):
    from contextlib import contextmanager

    s, recovery = recovery_fixture(tmp_path)
    service, _ = portable_fixture(monkeypatch)
    s.food_watch = service
    service.runtime = s.rt
    service._eat = Mock(side_effect=AssertionError("no food after drift"))
    recovery.clear_view = Mock(return_value=True)
    route = s.route
    route.leg = 1
    route.hold_generation = s.adapter.generation
    route.movement = {87, 160}
    s.adapter.buttons = set()
    s.adapter.held = route.movement.copy()
    s.adapter.release.side_effect = s.adapter.held.clear
    first = s.rt.capture.return_value
    low, drift, stable = first.copy(), first.copy(), first.copy()
    checks = []

    @contextmanager
    def hold(actions):
        assert result == "aligned" and len(checks) == 3
        assert tuple(actions) == ("forward", "toggle_run")
        s.adapter.held.update(route.movement)
        try:
            yield s.adapter
        finally:
            s.adapter.held.clear()

    def capture():
        if not s.adapter.release.called:
            return drift
        assert not s.adapter.held
        if result == "stopped":
            s.rt.stopped = True
        frame = stable if result == "stale" else stable.copy()
        checks.append(frame)
        return frame

    def heading(frame):
        if frame is drift:
            return 9.0
        if result == "unknown":
            return None
        # Even a small residual over the movement limit must not restart a sprint.
        return 2.0 if result == "drift" or len(checks) == 1 else 0.0

    monkeypatch.setattr(six, "pair_grid", heading)
    s.rt.capture.side_effect = capture
    s.rt.pressed_keys = hold
    assert recovery.crossing_food(first, allow_eat=False) is None
    s.adapter.release.assert_not_called()
    if result == "aligned":
        assert recovery.crossing_food(low, allow_eat=True) is not None
        assert s.adapter.held == route.movement
        route.movement_keys.close()
    else:
        with pytest.raises(TaskStopped if result == "stopped" else Lost):
            recovery.crossing_food(low, allow_eat=True)
        assert not s.adapter.held
    s.adapter.release.assert_called_once_with()
    s.rt.press_key.assert_not_called()
    service._eat.assert_not_called()
    assert route.leg == 1
    assert s.count.eats == recovery.meter.meals == recovery.meter.meal_resumes == 0


@pytest.mark.parametrize("issue", ["hidden", "unreadable", "high", "stale"])
def test_unconfirmed_meal_keeps_moving_without_food_input(monkeypatch, issue):
    service, status = portable_fixture(monkeypatch)
    first = np.zeros((720, 1280, 3), np.uint8)
    second = first.copy()
    service.runtime.capture.side_effect = lambda: second if issue == "stale" else first.copy()

    if issue == "hidden":
        service.vision._inspect_with_key.side_effect = lambda img: (
            (status, (200, 200)) if img is first or img is second else (NS(hud_visible=False), None)
        )

    def digit(img, *args):
        if img is first or img is second:
            return 6
        return 8 if issue == "high" else None

    monkeypatch.setattr("obsyc.agent.stamina.service.read_digit", digit)
    policy = ToolIdlePolicy(continue_moving=lambda img: True, release_controls=Mock())
    service._eat = Mock()
    assert service.try_portable_food(first, policy=policy) is None
    assert service.try_portable_food(second, policy=policy) is None
    policy.release_controls.assert_not_called()
    service._eat.assert_not_called()
    assert service.runtime.capture.call_count <= 3


@pytest.mark.parametrize("pond", ["A1", "B1"])
@pytest.mark.parametrize("blocked", ["none", "friend", "popup", "target", "stopped", "idle", "red_line"])
def test_fourth_fish_waits_for_zoom_and_turns_once_per_frame(tmp_path, monkeypatch, blocked, pond):
    route = make_route(tmp_path)
    route.ppd = 18.82437748792797
    route.burst = Mock()
    s = six.SixFishing.__new__(six.SixFishing)
    s.route, s.rt, s.adapter = route, route.rt, route.adapter
    s.pond = pond
    s.side_key, s.side_start, s.visit_start = (pond[0], 2), 0, 3
    s.count = NS(catches=3)
    s.fv = Mock(hooked_at=0)
    s.fv.detect_red_line.return_value = True if blocked == "red_line" else None
    s.dialog = Mock()
    s.dialog.detect.return_value = None
    s.adapter.buttons = {0}
    s.stop = Mock()
    s.stop.timed_stop.return_value = None
    s.stop.policy.effective_target_catches = 4 if blocked == "target" else 0
    s.rt.stopped = blocked == "stopped"
    now = 2.0
    monkeypatch.setattr(six, "time", NS(monotonic=lambda: now))
    monkeypatch.setattr(six.fv, "is_idle_hud", lambda *a: blocked == "idle" and now >= 2.2)
    monkeypatch.setattr(six.fv, "score_catch_toast_frame", lambda frame: 1)
    monkeypatch.setattr(six.fv, "is_friend_catch_toast", lambda frame: blocked == "friend")
    monkeypatch.setattr(six.fv, "has_fishing_blocking_popup_cue", lambda frame: blocked == "popup")
    reel = six.SixReel(s)
    first = s.rt.capture()
    reel(first)
    for now in (2.08, 2.16, 2.24):
        reel(first.copy())
    now = 2.3
    reel(first)
    route.burst.assert_not_called()
    for i in range(10):
        now = 2.3 + 0.09 * i
        frame = first.copy()
        reel(frame)
        reel(frame)
        if blocked == "none":
            assert route.burst.call_count == min(i + 1, 7)
    if blocked == "none":
        assert [call.args[0] for call in route.burst.call_args_list] == [260] * 6 + [134]
        assert reel.depart and reel.sent == reel.goal == 1694
        assert reel.finished
    else:
        route.burst.assert_not_called()


def test_large_residual_corrects_with_movement_released(tmp_path):
    route = make_route(tmp_path)
    route.check_motion = Mock()
    route.movement_keys = Mock()
    route.pending_right = NS(leg=0, generation=route.adapter.generation, sent=1688, goal=1688, last_send=0)
    frame = route.rt.capture()
    route.read = Mock(side_effect=[(frame.copy(), yaw) for yaw in (26.25, 41.91, 20.67, 20.5, -0.23, 0.1)])

    def turn(degrees):
        route.movement_keys.close.assert_called_once()
        assert degrees == 0

    route.turn = turn
    assert route.finish_right()
    assert route.read.call_count == 6


def test_unstable_reel_turn_never_drives_blind(tmp_path):
    route = make_route(tmp_path)
    route.check_motion = Mock()
    route.pending_right = NS(leg=0, generation=route.adapter.generation, sent=1688, goal=1688, last_send=0)
    route.turn = Mock()
    route.read = Mock(return_value=(route.rt.capture(), 26.25))
    with pytest.raises(Lost, match="镜头仍在摆动"):
        route.finish_right()
    route.turn.assert_not_called()


def test_six_recovery_attempts_default_and_bounds():
    manifest = json.loads((ROOT / "tasks/PondRoute.json").read_bytes())
    node = json.loads((ROOT / "resource/pipeline/pond_route.json").read_bytes())["Obsyc_SixFishing"]
    key = "SixFishing_RecoveryAttempts"
    assert key in next(task for task in manifest["task"] if task["entry"] == "Obsyc_SixFishing")["option"]
    settings = manifest["option"][key]
    row, = settings["inputs"]
    params = settings["pipeline_override"]["Obsyc_SixFishing"]["custom_action_param"]
    assert params["recovery_attempts"] == "{" + row["name"] + "}"
    assert row["pipeline_type"] == "int"
    assert int(row["default"]) == node["custom_action_param"]["recovery_attempts"] == 10
    for value in range(-2, 33):
        assert bool(re.fullmatch(row["verify"], str(value))) == (1 <= value <= 30)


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


@pytest.mark.parametrize("audio", [False, True])
def test_six_fishing_cast_forwards_sampler_and_knock_gate(tmp_path, monkeypatch, audio):
    session = make_six_fishing(tmp_path, monkeypatch)
    session.knock_gate = Mock() if audio else None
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
    assert fish_target.call_args.kwargs["knock_gate"] is session.knock_gate

"""Offline tests of optional six-pond helpers at the inland fishing boundary."""

import json
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from obsyc.agent.action import pond_six as six
from obsyc.agent.action.pond_fishing import PondFishing, pond_stop_policy
from obsyc.agent.action.pond_route import Lost
from obsyc.agent.fishing_stop import FishingStopController
from obsyc.agent.task_control import TaskStopped


ROOT = Path(__file__).resolve().parents[1]
UI = json.loads((ROOT / "tasks/PondRoute.json").read_bytes())
DEFAULTS = json.loads((ROOT / "resource/pipeline/pond_route.json").read_bytes())[
    "Obsyc_SixFishing"
]["custom_action_param"]


@pytest.fixture
def session_factory(tmp_path, monkeypatch):
    monkeypatch.setattr(six.SixFishing, "water_segmenter", Mock(return_value=NS(ready=True)))
    monkeypatch.setattr(six.lake, "get_fish_detector", Mock(return_value=NS(ready=True)))
    monkeypatch.setattr(six.lake, "FishingSessionTracker", Mock(return_value=Mock(account_key="default")))
    monkeypatch.setattr(six.lake.NetworkReconnectGuard, "from_context", Mock())
    monkeypatch.setattr(six.lake, "CollectionAssistVision", Mock(return_value=NS(ready=True)))
    monkeypatch.setattr(six.lake, "maybe_claim_hud_footprints", Mock(return_value=NS(triggered=False, reason="not_due")))
    monkeypatch.setattr(six.lake, "_fish_confirmed_target", Mock(return_value=NS(status="caught")))

    def create(**settings):
        rt = Mock(stopped=False, capture_horizontal_scale=1.0, capture_vertical_scale=1.0)
        rt.capture.side_effect = lambda: np.zeros((720, 1280, 3), np.uint8)
        route = six.SixPatrol(rt, tmp_path, {"auto_eat": False, **settings})
        route.adapter.buttons = set()
        session = six.SixFishing(route, task_id=42)
        session.fv = Mock(tool_tab_ready=True, rod_action_ready=False)
        session.fv.is_tool_visible.return_value = True
        session.cast_setup = Mock(return_value=(session.adapter, {}))
        session.equip = Mock()
        session.stop = Mock()
        session.stop.timed_stop.return_value = session.stop.check.return_value = None
        return session

    return create


def test_footprints_options_use_inland_modes_and_defaults():
    assert "SixFishing_AutoClaimFootprints" in UI["task"][0]["option"]
    assert DEFAULTS["auto_claim_footprints"] is False
    assert DEFAULTS["auto_claim_footprints_mode"] == "realtime"
    assert DEFAULTS["auto_claim_footprints_time"] == "05:50"
    assert DEFAULTS["auto_claim_footprints_interval_minutes"] == 60
    inland = json.loads((ROOT / "tasks/Fishing.json").read_bytes())["option"]
    for suffix in ("", "Mode", "Time", "Interval"):
        name = "AutoClaimFootprints" + suffix
        expected = json.dumps(inland["InlandLakeFishing_" + name]).replace("InlandLakeFishing", "SixFishing")
        assert UI["option"]["SixFishing_" + name] == json.loads(expected)


@pytest.mark.parametrize("enabled", [False, True])
def test_footprints_startup_and_cast_share_account_and_state(session_factory, enabled):
    s = session_factory(**({"auto_claim_footprints": True} if enabled else {}))
    s.stats.account_key = "player"
    s.start_session()
    PondFishing.cast(s, NS(is_gold=False), s.rt.capture())
    assert six.lake.CollectionAssistVision.call_count == int(enabled)
    assert six.lake.maybe_claim_hud_footprints.call_count == int(enabled)
    if enabled:
        call = six.lake.maybe_claim_hud_footprints.call_args
        assert call.args[2] is s.footprints_vision
        assert call.args[3] is s.footprints
        assert call.kwargs["account_key"] == "player"
    forwarded = six.lake._fish_confirmed_target.call_args.kwargs
    assert forwarded["footprints_vision"] is s.footprints_vision
    assert (s.footprints_vision is not None) is enabled
    assert forwarded["footprints_state"] is s.footprints


def test_footprints_due_at_bank_rechecks_hud_and_discards_preview(session_factory, monkeypatch):
    s = session_factory(auto_claim_footprints=True, auto_claim_footprints_mode="periodic",
                        auto_claim_footprints_interval_minutes=30)
    assert s.footprints.normalized_periodic_interval_minutes == 30
    s.route.hold_generation = s.adapter.generation
    s.route.keep_running = Mock()
    s.cached = s.transfer = object()
    first, fresh = s.rt.capture(), s.rt.capture()
    guard = Mock(side_effect=[("ok", first), ("ok", fresh)])
    monkeypatch.setattr(six.lake, "_guard_patrol_frame", guard)
    monkeypatch.setattr(six.lake, "is_scheduled_footprints_claim_due", Mock(side_effect=[True, False]))
    claim = six.lake.maybe_claim_hud_footprints
    claim.return_value = NS(triggered=True, reason="done")
    assert s.check_hud() is fresh
    assert s.cached is s.transfer is None
    assert claim.call_count == 1 and claim.call_args.args[1] is first
    assert claim.call_args.kwargs["account_key"] is None
    assert guard.call_count == 2
    s.route.keep_running.assert_called_once()


def test_footprints_skip_recovery_and_propagate_stop(session_factory, monkeypatch):
    s = session_factory(auto_claim_footprints=True, auto_claim_footprints_mode="scheduled",
                        auto_claim_footprints_time="05:15")
    assert s.footprints.normalized_scheduled_time == "05:15"
    monkeypatch.setattr(six.lake, "is_scheduled_footprints_claim_due", Mock(return_value=True))
    assert not s._claim_footprints(s.rt.capture())
    s.route.hold_generation = s.adapter.generation
    s.adapter.buttons.add(0)
    assert not s._claim_footprints(s.rt.capture())
    six.lake.maybe_claim_hud_footprints.assert_not_called()
    s.adapter.buttons.clear()
    six.lake.maybe_claim_hud_footprints.return_value = NS(triggered=True, reason="stopped")
    with pytest.raises(TaskStopped):
        s._claim_footprints(s.rt.capture())


def test_footprints_after_catch_blocks_turn_on_missing_hud(session_factory):
    s = session_factory(auto_claim_footprints=True)
    s.fv.is_tool_visible.return_value = False

    def catch(*args, footprints_state, **kwargs):
        footprints_state.attempts += 1
        return NS(status="caught")

    six.lake._fish_confirmed_target.side_effect = catch
    with pytest.raises(Lost, match="足迹"):
        PondFishing.cast(s, NS(is_gold=False), s.rt.capture())
    assert s.route.pending_right is None


def test_visit_options_whitelist_only_when_enabled():
    switch = UI["option"]["SixFishing_AutoAcceptVisit"]
    assert switch["default_case"] == "No"
    assert "SixFishing_AutoAcceptVisit" in UI["task"][0]["option"]
    assert "SixFishing_VisitWhitelist" not in UI["task"][0]["option"]
    for case in switch["cases"]:
        params = case["pipeline_override"]["Obsyc_SixFishing"]["custom_action_param"]
        enabled = case["name"] == "Yes"
        assert params["auto_accept_visit"] is enabled
        assert case.get("option", []) == (["SixFishing_VisitWhitelist"] if enabled else [])
    child = UI["option"]["SixFishing_VisitWhitelist"]
    assert child["inputs"][0]["default"] == ""
    assert child["pipeline_override"]["Obsyc_SixFishing"]["custom_action_param"] == {
        "visit_whitelist": "{keywords}"
    }
    assert not {"auto_accept_visit", "visit_whitelist"}.intersection(DEFAULTS)


@pytest.mark.parametrize("params", [
    {}, {"auto_accept_visit": False, "visit_whitelist": "River"},
    {"auto_accept_visit": True, "visit_whitelist": " ;； "},
    {"auto_accept_visit": "false", "visit_whitelist": "River"},
])
def test_visit_poll_needs_opt_in_and_a_name(session_factory, monkeypatch, params):
    s = session_factory(**params)
    monkeypatch.setattr(six.lake, "_finish_inland_tracker", Mock())

    def run():
        assert s.rt.passive_frame_poll is None
        return True

    s.run_session = run
    assert s.run()
    assert s.rt.passive_frame_poll is None


def test_visit_poll_and_guard_share_live_state_and_clear_on_stop(session_factory, monkeypatch):
    s = session_factory(auto_accept_visit=True, visit_whitelist="River")
    frame = s.rt.capture()
    guard = Mock(return_value=("ok", frame))
    poll = Mock(return_value="clicked")
    monkeypatch.setattr(six.lake, "_guard_patrol_frame", guard)
    monkeypatch.setattr(six.lake, "_handle_visit_request", poll)
    monkeypatch.setattr(six.lake, "_finish_inland_tracker", Mock())

    def run():
        assert s.check_hud() is frame
        assert guard.call_args.kwargs["auto_accept_visit"] is True
        assert guard.call_args.kwargs["visit_whitelist"] == "River"
        s.adapter.buttons.add(0)
        assert not s.rt.passive_frame_poll(frame)
        poll.assert_not_called()
        s.adapter.buttons.clear()
        s.popup = six.lake._PatrolPopupState()  # recovery reset
        assert s.rt.passive_frame_poll(frame)
        assert poll.call_args.args[2] is s.popup
        assert poll.call_args.kwargs["visit_whitelist"] == "River"
        assert poll.call_args.kwargs["before_click"] is s.adapter.release
        raise TaskStopped("stop")

    s.run_session = run
    with pytest.raises(TaskStopped):
        s.run()
    assert s.rt.passive_frame_poll is None


def test_visit_acceptance_invalidates_stationary_confirmation(session_factory):
    s = session_factory(auto_accept_visit=True, visit_whitelist="River")
    s.rt.passive_frame_poll = Mock(return_value=True)
    s.observe_school = Mock(return_value=([NS(source="fish")], 1))
    s.observed_frame = s.rt.capture()
    assert PondFishing.confirm(s, "A1", s.rt.capture()) is None
    s.rt.passive_frame_poll.assert_called_once()
    assert s.observed_frame is None
    assert s.observe_school.call_count == 1


def test_knock_setting_defaults_to_visual_and_limits_wait_input():
    import re

    switch = UI["option"]["SixFishing_KnockSound"]
    assert switch["default_case"] == "No"
    assert "SixFishing_KnockSound" in UI["task"][0]["option"]
    for case in switch["cases"]:
        params = case["pipeline_override"]["Obsyc_SixFishing"]["custom_action_param"]
        enabled = case["name"] == "Yes"
        assert params["knock_sound_gate"] is enabled
        assert case.get("option", []) == (["SixFishing_KnockSoundWait"] if enabled else [])
    wait = UI["option"]["SixFishing_KnockSoundWait"]
    assert wait["inputs"][0]["default"] == "8"
    assert wait["pipeline_override"]["Obsyc_SixFishing"]["custom_action_param"] == {
        "knock_silence_seconds": "{seconds}"
    }
    pattern = wait["inputs"][0]["verify"]
    assert [i for i in range(25) if re.fullmatch(pattern, str(i))] == list(range(4, 21))
    assert not DEFAULTS.get("knock_sound_gate", False)


@pytest.mark.parametrize("value,expected", [(None, 8), ("nan", 8), ("12", 12), (-2, 4), (23, 20)])
def test_knock_threshold_normalization(session_factory, value, expected):
    assert session_factory(knock_silence_seconds=value).knock_silence_seconds == expected


@pytest.mark.parametrize("enabled,available", [(False, False), (True, False), (True, True)])
def test_knock_monitor_optional_and_reused_on_all_casts(session_factory, monkeypatch, enabled, available):
    s = session_factory(**({"knock_sound_gate": True} if enabled else {}))
    monitor = Mock(running=available, source="process")
    create = Mock(return_value=monitor)
    monkeypatch.setattr(six.lake, "KnockMonitor", create)
    monkeypatch.setattr(six.lake, "_finish_inland_tracker", Mock())

    def run():
        for _ in range(2):
            PondFishing.cast(s, NS(is_gold=False), s.rt.capture())
        return True

    s.run_session = run
    assert s.run()
    gates = [c.kwargs["knock_gate"] for c in six.lake._fish_confirmed_target.call_args_list]
    assert len(gates) == 2 and gates[0] is gates[1]
    assert (gates[0] is not None) is available
    assert create.call_count == monitor.start.call_count == monitor.stop.call_count == int(enabled)
    assert s.knock_gate is None


@pytest.mark.parametrize("error", [TaskStopped("stop"), RuntimeError("failed")])
def test_knock_monitor_stops_and_releases_inputs_on_interruption(session_factory, monkeypatch, error):
    s = session_factory(knock_sound_gate=True)
    monitor = Mock()
    monkeypatch.setattr(six.lake, "_setup_knock_gate", Mock(return_value=(Mock(), monitor)))
    monkeypatch.setattr(six.lake, "_finish_inland_tracker", Mock())
    s.run_session = Mock(side_effect=error)
    with pytest.raises(type(error)):
        s.run()
    monitor.stop.assert_called_once()
    s.adapter.release.assert_called()
    assert s.knock_gate is s.rt.passive_frame_poll is None


def test_no_knock_recast_arms_both_casts_without_turning(session_factory, monkeypatch):
    from obsyc.agent.action.inland.cast import _fish_confirmed_target
    from obsyc.agent.coastal.models import AimResult, FishShadow
    from obsyc.agent.fishing_shared import CastMiss

    s = session_factory(knock_sound_gate=True)
    s.pond = "B1"
    s.fv.hooked_at = None
    s.pool_trackers = {}
    s.adaptive = Mock()
    s.stop.timed_stop.return_value = None
    s.knock_gate = Mock()
    frame = s.rt.capture()
    target = FishShadow(630, 255, 500, 35.0, (615, 245, 30, 20), 155)
    retry = FishShadow(700, 255, 500, 35.0, (685, 245, 30, 20), 180)
    aim = Mock(side_effect=[
        AimResult("hit_cast", frame, drop_xy=(630, 255), released_at=1.5),
        AimResult("hit_cast", frame, drop_xy=(700, 255), released_at=12.0),
    ])
    reel = Mock(return_value=CastMiss(frame=frame, cause="no_knock"))
    monkeypatch.setattr(six.lake, "_fish_confirmed_target", _fish_confirmed_target)
    monkeypatch.setattr(six.lake, "aim_and_cast_reticle", aim)
    monkeypatch.setattr(six.lake, "finish_cast_and_reel", reel)
    monkeypatch.setattr(six.lake, "reacquire_nearby_fish", Mock(return_value=(retry, frame)))
    assert s.cast(target, frame).status == "miss"
    assert [call.args[0] for call in s.knock_gate.arm.call_args_list] == [1.5, 12.0]
    assert s.count.casts == s.count.miss_causes["no_knock"] == 2
    assert s.count.catches == 0
    assert s.handoff is s.route.pending_right is s.rt.reel_frame is None
    s.rt.move_camera.assert_not_called()


def test_startup_footprints_retry_does_not_restart_timers(session_factory):
    s = session_factory(auto_claim_footprints=True)
    now = 0
    s.task_id = None
    s.stop = FishingStopController(pond_stop_policy({"custom_max_duration_minutes": 1}), now_fn=lambda: now)
    s.fv.is_tool_visible.side_effect = [True, False, True]
    six.lake.maybe_claim_hud_footprints.side_effect = [
        NS(triggered=True, reason="close_failed"), NS(triggered=False, reason="cooldown")
    ]
    with pytest.raises(Lost):
        s.start_session()
    now = 20
    s.start_session()
    now = 61
    assert s.stop.timed_stop() == "duration_reached"


def test_scheduled_footprints_at_empty_bank_cannot_outlive_timer(session_factory, monkeypatch):
    s = session_factory(auto_claim_footprints=True, auto_claim_footprints_mode="scheduled")
    now = 0
    s.stop = FishingStopController(pond_stop_policy({"no_catch_stop_minutes": 1}), now_fn=lambda: now)
    s.stop.start()
    s.route.hold_generation = s.adapter.generation
    s.route.keep_running = Mock()
    s.view_ok = Mock(return_value=True)
    s.observe_school = Mock(return_value=([], 0))
    s.report_school = Mock()
    monkeypatch.setattr(six.lake, "_guard_patrol_frame", Mock(return_value=("ok", s.rt.capture())))
    monkeypatch.setattr(six.lake, "is_scheduled_footprints_claim_due", Mock(side_effect=[False, False, True, False, False]))

    def claim(*args, **kwargs):
        nonlocal now
        now += 12
        return NS(triggered=True, reason="done")

    six.lake.maybe_claim_hud_footprints.side_effect = claim
    now = 55
    assert s.work_pond("B1")
    assert s.count.stop_reason.code == "no_catch"
    assert s.route.keep_running.call_count == 2
    assert s.observe_school.call_count == 2


def test_limit_during_last_pond_recheck_prevents_departure(session_factory):
    s = session_factory(custom_max_duration_minutes=1)
    now = 0
    s.stop = FishingStopController(pond_stop_policy(s.route.params), now_fn=lambda: now)
    s.stop.start()
    route = s.route
    route.recovery = six.SixRecovery(s)
    route.recovered = True
    route.stand = route.ready = route.start_running = route.check_motion = Mock()
    route.advance = Mock(side_effect=AssertionError("moved after the deadline"))

    def visit(pond):
        nonlocal now
        if pond == "A2":
            now = 60
        return False

    s.visit = visit
    assert route.run(s)
    assert s.count.stop_reason.code == "time_limit"
    route.advance.assert_not_called()
    s.adapter.release.assert_called_once()


def test_stop_during_visit_confirmation_prevents_cast(session_factory, monkeypatch):
    from obsyc.agent.coastal.models import FishShadow

    s = session_factory(auto_accept_visit=True, visit_whitelist="River")
    fish = FishShadow(630, 255, 500, 35.0, (615, 245, 30, 20), 155)
    s.observe_school = Mock(return_value=([fish], 1))
    s.check_hud = Mock(return_value=s.rt.capture())
    s.view_ok = Mock(return_value=True)
    s.cast = Mock(return_value=NS(status="stopped", cancel_reason=""))

    def stop_on_approval(*args, **kwargs):
        s.rt.stopped = True
        return "stopped"

    monkeypatch.setattr(six.lake, "_handle_visit_request", stop_on_approval)
    s.run_session = lambda: PondFishing.visit(s, "B1")
    with pytest.raises(TaskStopped):
        s.run()
    s.cast.assert_not_called()
    assert s.rt.passive_frame_poll is None


def test_final_catch_is_recorded_before_skipping_footprints_and_hud(session_factory, monkeypatch):
    from obsyc.agent.action.inland.cast import _fish_confirmed_target
    from obsyc.agent.coastal.models import AimResult, FishShadow
    from obsyc.agent.fishing_shared import CastCaught

    s = session_factory(auto_claim_footprints=True, max_catches=1)
    s.stop = FishingStopController(pond_stop_policy(s.route.params))
    s.stop.start()
    s.pond = "A1"
    s.pool_trackers = {}
    s.adaptive = Mock()
    frame = s.rt.capture()
    s.rt.capture.reset_mock()
    target = FishShadow(630, 255, 500, 35.0, (615, 245, 30, 20), 155)
    s.check_hud = Mock(return_value=frame)
    s.view_ok = Mock(return_value=True)
    s.confirm = Mock(return_value=(target, frame))
    s._after_footprints = Mock()
    s.run_session = lambda: PondFishing.visit(s, "A1")
    monkeypatch.setattr(six.lake, "_fish_confirmed_target", _fish_confirmed_target)
    monkeypatch.setattr(six.lake, "aim_and_cast_reticle", Mock(return_value=AimResult("hit_cast", frame)))
    monkeypatch.setattr(six.lake, "finish_cast_and_reel", Mock(return_value=CastCaught(name="fish")))
    monkeypatch.setattr(six.lake, "_finish_inland_tracker", Mock())

    assert s.run()
    assert (s.count.casts, s.count.catches) == (1, 1)
    assert s.count.stop_reason.code == "catch_limit"
    s.stats.record_catch.assert_called_once()
    s.check_hud.assert_called_once()
    s.rt.capture.assert_not_called()
    six.lake.maybe_claim_hud_footprints.assert_not_called()
    s._after_footprints.assert_not_called()
    s.adapter.release.assert_called_once()


@pytest.mark.parametrize("outcome", ["normal", "stopped", "deadline"])
def test_visit_click_after_catch_invalidates_footprints_frame(session_factory, monkeypatch, outcome):
    from obsyc.agent.action.inland.cast import _fish_confirmed_target
    from obsyc.agent.coastal.models import AimResult, FishShadow
    from obsyc.agent.fishing_shared import CastCaught

    s = session_factory(auto_claim_footprints=True, auto_accept_visit=True, visit_whitelist="River")
    s.adaptive = Mock()
    now = 0
    s.stop = FishingStopController(pond_stop_policy({"custom_max_duration_minutes": 1}), now_fn=lambda: now)
    s.stop.start()
    old, new = s.rt.capture(), s.rt.capture()
    s.rt.capture.reset_mock()
    s.rt.capture.side_effect = [old, new]
    target = FishShadow(630, 255, 500, 35.0, (615, 245, 30, 20), 155)
    monkeypatch.setattr(six.lake, "_fish_confirmed_target", _fish_confirmed_target)
    monkeypatch.setattr(six.lake, "aim_and_cast_reticle", Mock(return_value=AimResult("hit_cast", old)))
    monkeypatch.setattr(six.lake, "finish_cast_and_reel", Mock(return_value=CastCaught(name="fish")))

    def approve(frame):
        nonlocal now
        assert frame is old
        s.rt.stopped = outcome == "stopped"
        if outcome == "deadline":
            now = 60
        return True

    s.rt.passive_frame_poll = approve
    PondFishing.cast(s, target, old)
    assert s.count.catches == 1
    claim = six.lake.maybe_claim_hud_footprints
    if outcome != "normal":
        claim.assert_not_called()
        assert s.rt.capture.call_count == 1
    else:
        assert claim.call_args.args[1] is new


@pytest.mark.parametrize("stage", ["backoff", "hud", "equip", "walk", "turn", "manual"])
def test_recovery_respects_deadline_before_more_inputs(session_factory, monkeypatch, stage):
    from contextlib import contextmanager

    s = session_factory()
    now = 0
    s.stop = FishingStopController(pond_stop_policy({"custom_max_duration_minutes": 1}), now_fn=lambda: now)
    s.stop.start()
    s.start_session = Mock()
    s.route.run = Mock(side_effect=Lost("bank missing"))
    s.route.turn, s.route.top, s.route.burst = Mock(), Mock(), Mock()
    # The deadline expires on a straight road, without a water-side turn cue.
    s.route.seg = Mock()
    s.route.seg.segment.return_value = NS(water_mask=np.zeros((720, 1280), dtype=np.uint8))
    recovery = six.SixRecovery(s)
    recovery.clear_popup = Mock()
    recovery.clear_view = Mock(return_value=True)
    recovery.locate = Mock(return_value=None)
    monkeypatch.setattr(six, "pair_grid", lambda frame: 0.0)
    keys = []

    def expire(phase):
        nonlocal now
        if stage == phase:
            now = 60

    def wait(seconds):
        if keys:
            expire("walk")
            if stage == "manual":
                expire("manual")
                s.rt.stopped = True
        elif seconds == 0.5:
            expire("backoff")

    @contextmanager
    def hold(actions):
        keys.extend(actions)
        try:
            yield
        finally:
            keys.clear()

    s.rt.pressed_keys = Mock(side_effect=hold)
    s.rt.sleep.side_effect = wait
    s.check_hud = Mock(side_effect=lambda: expire("hud"))
    s.equip.side_effect = lambda: expire("equip")
    if stage == "turn":
        # The clock expires as the corner walk ends, before looking around.
        recovery.walk_to_corner = lambda: expire("turn")
    if stage == "manual":
        with pytest.raises(TaskStopped):
            recovery.run()
    else:
        assert recovery.run()
        assert s.count.stop_reason.code == "time_limit"
    assert recovery.failures == 1
    assert not recovery.seeking and s.route.hold_generation is None
    assert not keys
    s.adapter.release.assert_called()
    s.route.run.assert_called_once()
    if stage in ("walk", "manual", "turn"):
        s.route.turn.assert_called_once_with(0)
    else:
        s.route.turn.assert_not_called()
    if stage in ("walk", "manual"):
        s.rt.pressed_keys.assert_called_once_with(["forward"])
    else:
        s.rt.pressed_keys.assert_not_called()
    if stage in ("backoff", "hud"):
        s.equip.assert_not_called()
    s.route.burst.assert_not_called()
    s.route.top.assert_not_called()


@pytest.mark.parametrize("option,reason", [
    ("custom_max_duration_minutes", "time_limit"),
    ("no_catch_stop_minutes", "no_catch"),
])
def test_limit_while_waiting_for_arrival_does_not_resume_or_extend_retry(
    session_factory, monkeypatch, option, reason,
):
    now = 0.0
    s = session_factory(**{option: 1})
    s.stop = FishingStopController(pond_stop_policy(s.route.params), now_fn=lambda: now)
    s.stop.start()
    s.start_session = Mock()
    s.count.catches = 4
    r = s.route
    s.rt.reel_frame = None
    r.fishing_vision = s.fv
    r.hold_generation = s.adapter.generation
    r.movement = s.adapter.held = {87, 160}
    s.adapter.release.side_effect = lambda: setattr(s.adapter, "held", set())
    s.rt.pressed_keys.side_effect = AssertionError("movement restarted after expiry")
    r.run = lambda session: r.advance()
    r.finish_right = Mock(return_value=False)
    r.turn, r.burst = Mock(), Mock()
    recovery = six.SixRecovery(s)
    recovery.clear_popup = Mock()
    recovery.clear_view = Mock(return_value=True)
    recovery.meter.report = Mock()
    monkeypatch.setattr(six, "time", NS(monotonic=lambda: now))
    monkeypatch.setattr(six, "pair_grid", lambda frame: 0.0)
    monkeypatch.setattr(six.fv, "is_idle_hud", lambda *_: True)

    def timeout(*args, **kwargs):
        nonlocal now
        assert now == 0, "the expired crossing received another arrival window"
        now = 8.0

    def expire(delay):
        nonlocal now
        assert delay == 0.18 and not s.adapter.held
        now = 60.0

    s.adapter.wait.side_effect = timeout
    s.rt.sleep.side_effect = expire
    assert recovery.run()
    assert s.count.stop_reason.code == reason
    assert s.count.catches == 4 and recovery.failures == 0
    assert not s.adapter.held
    s.adapter.release.assert_called()
    s.adapter.wait.assert_called_once()
    s.rt.sleep.assert_called_once()
    s.rt.pressed_keys.assert_not_called()
    r.turn.assert_not_called()
    r.burst.assert_not_called()


@pytest.mark.parametrize("option,reason", [
    ("custom_max_duration_minutes", "time_limit"),
    ("no_catch_stop_minutes", "no_catch"),
])
@pytest.mark.parametrize("stage", ["recheck", "defer", "unclear"])
def test_limit_during_school_recheck_prevents_realignment(session_factory, monkeypatch, option, reason, stage):
    now = 0
    s = session_factory(**{option: 1})
    s.stop = FishingStopController(pond_stop_policy(s.route.params), now_fn=lambda: now)
    s.stop.start()
    s.route.hold_generation = s.adapter.generation
    s.route.stand = Mock(side_effect=AssertionError("turned after expiry"))
    s.view_ok = Mock(return_value=False)
    s.retry_scan = Mock()
    s.count.catches = 2

    def expire(*args):
        nonlocal now
        now = 60
        return s.rt.capture()

    if stage == "unclear":
        monkeypatch.setattr(six.PairFishing, "visit", Mock(side_effect=six.UnclearWater("uncertain")))
        s.rt.sleep.side_effect = expire
    else:
        monkeypatch.setattr(six.PairFishing, "visit", Mock(return_value=False))
        s.leave_after_catch = Mock(return_value=False)
        s.check_hud = expire
        monkeypatch.setattr(six.fv, "is_idle_hud", lambda *_: True)
    if stage == "defer":
        assert s.defer_pond("A1", "uncertain")
    else:
        assert s.work_pond("A1")
    assert s.count.stop_reason.code == reason
    assert s.count.catches == 2
    s.route.stand.assert_not_called()
    s.retry_scan.assert_not_called()

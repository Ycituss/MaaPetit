"""Stop limits for six-pond fishing, including empty ponds and in-cast timeouts."""

import json
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from obsyc.agent.action import inland_lake_fishing as lake
from obsyc.agent.action.pond_fishing import PondFishing, pond_stop_policy, pond_stop_reason
from obsyc.agent.action.pond_route import PondAborted
from obsyc.agent.fishing_stop import FishingStopController, settled_reason

ROOT = Path(__file__).resolve().parents[1]


def test_six_timer_options_map_to_disabled_defaults():
    options = json.loads((ROOT / "tasks/PondRoute.json").read_bytes())["option"]
    node = json.loads((ROOT / "resource/pipeline/pond_route.json").read_bytes())["Obsyc_SixFishing"]
    settings = options["SixFishing_Settings"]
    inputs = {row["name"]: row for row in settings["inputs"]}
    params = settings["pipeline_override"]["Obsyc_SixFishing"]["custom_action_param"]
    for name, param, limit in (
        ("no_catch_stop_minutes", "no_catch_stop_minutes", 999),
        ("max_duration_minutes", "custom_max_duration_minutes", 9999),
    ):
        row = inputs[name]
        assert params[param] == "{" + name + "}"
        assert row["pipeline_type"] == "int"
        assert int(row["default"]) == node["custom_action_param"][param] == 0
        for value in (0, 1, limit):
            assert re.fullmatch(row["verify"], str(value))
        for bad in ("-1", "1.5", str(limit + 1)):
            assert not re.fullmatch(row["verify"], bad)


def test_six_legacy_queue_and_catch_limit_with_duration():
    legacy = pond_stop_policy({})
    assert not legacy.custom_enabled and not legacy.no_catch_stop_minutes
    assert legacy.effective_target_catches == legacy.max_duration_seconds == 0
    policy = pond_stop_policy({"max_catches": "4", "custom_max_duration_minutes": "20"})
    assert policy.max_duration_seconds == 1200
    assert policy.effective_target_catches == 4
    ctrl = FishingStopController(policy, now_fn=lambda: 0)
    ctrl.start()
    assert pond_stop_reason(ctrl, 3) is None
    assert settled_reason("completed", pond_stop_reason(ctrl, 4))["reason_code"] == "catch_limit"


def test_six_catch_restarts_only_no_catch_timer():
    now = 0
    ctrl = FishingStopController(
        pond_stop_policy({"custom_max_duration_minutes": 3, "no_catch_stop_minutes": 2}),
        now_fn=lambda: now,
    )
    ctrl.start()
    now = 90
    ctrl.note_catch()
    now = 120
    assert pond_stop_reason(ctrl, 1) is None
    now = 180
    assert settled_reason("completed", pond_stop_reason(ctrl, 1))["reason_code"] == "time_limit"


@pytest.mark.parametrize("at_cast", [False, True])
@pytest.mark.parametrize("key, code", [("no_catch_stop_minutes", "no_catch"), ("custom_max_duration_minutes", "time_limit")])
def test_six_timed_limit_is_completed_even_without_a_confirmed_catch(at_cast, key, code):
    now = 0
    session = Mock(rt=Mock(stopped=False), per_visit=0, look=False)
    session.count = lake._SessionCounters()
    session.stop = FishingStopController(pond_stop_policy({key: 1}), now_fn=lambda: now)
    session.stop.start()
    session.confirm.return_value = (SimpleNamespace(cx=30, cy=60), None)

    def cast(*args, **kwargs):
        nonlocal now
        now = 60
        session.count.stop_reason = lake._timed_stop_label(session.stop)
        return SimpleNamespace(status="stop", cancel_reason="")

    if not at_cast:
        now = 60
    session.cast.side_effect = cast
    session.run_session.side_effect = lambda: PondFishing.visit(session, "A2")
    assert PondFishing.run(session)
    assert session.cast.call_count == int(at_cast)
    finish = session.stats.finish.call_args.kwargs
    assert finish["status"] == "completed"
    assert settled_reason(finish["status"], finish["stop_reason"]) == {"reason_code": code, "reason_value": 1}
    session.adapter.release.assert_called_once()


def test_six_timed_limit_does_not_mask_a_concurrent_failure():
    now = 0
    session = Mock(rt=Mock(stopped=False), per_visit=0, look=False)
    session.count = lake._SessionCounters()
    session.stop = FishingStopController(pond_stop_policy({"no_catch_stop_minutes": 1}), now_fn=lambda: now)
    session.stop.start()
    session.confirm.return_value = (SimpleNamespace(cx=30, cy=60), None)

    def cast(*args, **kwargs):
        nonlocal now
        now = 60
        session.count.stop_reason = "体力耗尽"
        return SimpleNamespace(status="stop", cancel_reason="")

    session.cast.side_effect = cast
    with pytest.raises(PondAborted, match="体力耗尽"):
        PondFishing.visit(session, "A2")

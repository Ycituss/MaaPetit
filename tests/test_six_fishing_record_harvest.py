"""Tests for six-pond fishing record_harvest switch and parameter forwarding."""

import json
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from obsyc.agent.action import pond_six as six
from obsyc.agent.action.pond_fishing import PondFishing

ROOT = Path(__file__).resolve().parents[1]


def test_six_fishing_record_harvest_option_matches_pipeline_default():
    ui = json.loads((ROOT / "tasks/PondRoute.json").read_text(encoding="utf8"))
    nodes = json.loads(
        (ROOT / "resource/pipeline/pond_route.json").read_text(encoding="utf8")
    )

    option = ui["option"]["SixFishing_RecordHarvest"]
    cases = {
        c["name"]: c["pipeline_override"]["Obsyc_SixFishing"][
            "custom_action_param"
        ]["record_harvest"]
        for c in option["cases"]
    }
    assert cases == {"Yes": True, "No": False}
    assert (
        nodes["Obsyc_SixFishing"]["custom_action_param"]["record_harvest"]
        is cases[option["default_case"]]
        is True
    )


@pytest.mark.parametrize(
    "params,expected",
    [
        ({}, True),
        ({"record_harvest": True}, True),
        ({"record_harvest": False}, False),
    ],
)
def test_pond_fishing_record_harvest_param_forwarding(
    params, expected, tmp_path, monkeypatch
):
    class _DummyPond(PondFishing):
        @staticmethod
        def water_segmenter():
            return NS(ready=True)

        def run_session(self):
            return True

        def in_pond(self, fishes, angle=0):
            return fishes

        def view_ok(self, frame):
            return True

        def empty_preview(self, pond):
            return False

        def leave_after_catch(self, pond):
            return False

        def cast_setup(self, frame):
            return self.adapter, {}

    rt = Mock(
        stopped=False,
        frame_viewport=None,
        display_profile=six.lake.DisplayProfile.WINDOWED,
        capture_horizontal_scale=1.0,
        capture_vertical_scale=1.0,
        context=Mock(),
    )
    rt.capture.return_value = np.full((720, 1280, 3), 200, np.uint8)
    route = six.SixPatrol(rt, tmp_path, dict(params))

    tracker_calls = []

    def _fake_tracker(mode, *, record_harvest=True, meta=None, clock=None):
        tracker_calls.append((mode, record_harvest))
        return Mock(record_harvest=record_harvest)

    cast_calls = []

    def _fake_cast(*args, **kwargs):
        cast_calls.append(kwargs["record_harvest"])
        return NS(status="caught", cancel_reason="")

    monkeypatch.setattr(six.lake, "get_fish_detector", lambda: NS(ready=True))
    monkeypatch.setattr(
        _DummyPond, "vision_type", staticmethod(lambda **kw: NS(bite_ready=True))
    )
    monkeypatch.setattr(six.lake, "CoastalVision", lambda: NS(reticle_ready=True))
    monkeypatch.setattr(six.lake, "FoodVision", lambda **kw: NS(ready=True))
    monkeypatch.setattr(six.lake, "DialogueDetector", lambda **kw: NS())
    monkeypatch.setattr(
        six.lake.NetworkReconnectGuard,
        "from_context",
        classmethod(lambda cls, *a, **kw: Mock()),
    )
    monkeypatch.setattr(six.lake, "FishingSessionTracker", _fake_tracker)
    monkeypatch.setattr(six.lake, "_fish_confirmed_target", _fake_cast)

    session = _DummyPond(route, task_id=42)
    assert session.record_harvest is expected
    assert tracker_calls == [("inland_lake", expected)]

    target = NS(cx=640.0, cy=360.0, is_gold=False)
    frame = np.zeros((720, 1280, 3), np.uint8)
    session.cast(target, frame)
    assert cast_calls == [expected]

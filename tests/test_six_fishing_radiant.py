"""Six-pond radiant catches use the existing inland settlement path."""

import json
from functools import partial
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from obsyc.agent import client_events, fishing_shared as fs, fishing_vision as fv
from obsyc.agent.action import pond_six as six
from obsyc.agent.action.inland.cast import _fish_confirmed_target
from obsyc.agent.fishing_shared import CastCaught


def test_six_radiant_options_match_inland_capture_options():
    tasks = Path(__file__).resolve().parents[1] / "tasks"
    six_ui = json.loads((tasks / "PondRoute.json").read_bytes())
    inland = json.loads((tasks / "Fishing.json").read_bytes())
    task = next(t for t in six_ui["task"] if t["name"] == "six_fishing")
    assert "SixFishing_AutoRadiantScreenshot" in task["option"]
    for name in ("AutoRadiantScreenshot", "RadiantScreenshotDir", "RadiantScreenshotMaskUid"):
        other = inland["option"]["InlandLakeFishing_" + name]
        expected = json.loads(json.dumps(other).replace("InlandLakeFishing", "SixFishing"))
        assert six_ui["option"]["SixFishing_" + name] == expected


@pytest.fixture
def capture_cast(tmp_path, monkeypatch):
    rt = Mock(stopped=False, capture_horizontal_scale=1.0, capture_vertical_scale=1.0)
    monkeypatch.setattr(six.SixFishing, "water_segmenter", Mock(return_value=NS(ready=True)))
    monkeypatch.setattr(six.lake, "get_fish_detector", lambda: NS(ready=True))
    monkeypatch.setattr(six.SixFishing, "vision_type", Mock(return_value=NS(bite_ready=True, hooked_at=None)))
    monkeypatch.setattr(six.lake, "CoastalVision", Mock(return_value=NS(reticle_ready=True)))
    monkeypatch.setattr(six.lake.NetworkReconnectGuard, "from_context", Mock())
    monkeypatch.setattr(six.lake, "FishingSessionTracker", Mock())
    settle = Mock(return_value=NS(status="miss"))
    monkeypatch.setattr(six.lake, "_fish_confirmed_target", settle)

    def cast(**params):
        route = six.SixPatrol(rt, tmp_path, dict(auto_eat=False, **params))
        session = six.SixFishing(route, task_id=42)
        session.pond = "A1"
        session.cast_setup = Mock(return_value=(session.adapter, {}))
        session.cast(NS(cx=640, cy=360, is_gold=False), None)
        return settle.call_args.kwargs

    return cast


def test_six_radiant_screenshots_default_off_and_mask_uid_when_enabled(capture_cast):
    disabled = capture_cast()
    assert disabled["screenshot_dir"] is None
    assert disabled["mask_screenshot_uid"] is True
    enabled = capture_cast(auto_radiant_screenshot=True)
    assert enabled["screenshot_dir"] == six.lake.radiant_screenshot_dir("")
    assert enabled["mask_screenshot_uid"] is True


def test_six_custom_radiant_folder_independent_of_fish_names(capture_cast, tmp_path):
    args = capture_cast(
        record_harvest=False,
        auto_radiant_screenshot=True,
        radiant_screenshot_dir=str(tmp_path),
        radiant_screenshot_mask_uid=False,
    )
    assert args["record_harvest"] is False
    assert args["screenshot_dir"] == tmp_path
    assert args["mask_screenshot_uid"] is False


def test_six_invalid_screenshot_directory_does_not_interrupt_cast(capture_cast, monkeypatch):
    resolve = Mock(side_effect=RuntimeError("unknown home"))
    monkeypatch.setattr(six.lake, "radiant_screenshot_dir", resolve)
    assert capture_cast(auto_radiant_screenshot=False)["screenshot_dir"] is None
    resolve.assert_not_called()
    assert capture_cast(auto_radiant_screenshot=True)["screenshot_dir"] is None
    resolve.assert_called_once()


def test_six_radiant_route_survives_shared_inland_settlement(capture_cast, monkeypatch):
    from tests.test_inland_lake_fishing import _fish_on_short_route

    route = capture_cast()["radiant_route"]
    assert route == "six_ponds"
    # Run the existing short inland route with the same route hint as SixFishing.
    send = Mock()
    monkeypatch.setattr(client_events, "_write_event_line", send)
    monkeypatch.setattr(
        six.lake, "_fish_confirmed_target", partial(_fish_confirmed_target, radiant_route=route)
    )
    _, _, [reel] = _fish_on_short_route({"record_harvest": False}, CastCaught(name=None, is_radiant=True))
    assert reel["mask_phone_uid"] is True
    events = [
        json.loads(line.args[0].removeprefix(client_events.CLIENT_EVENT_PREFIX))
        for line in send.call_args_list
        if line.args[0].startswith(client_events.CLIENT_EVENT_PREFIX)
    ]
    assert len(events) == 1
    assert events[0]["data"] == {
        "mode": "inland_lake", "route": "six_ponds", "fish_name": None, "cast_index": 1,
    }


@pytest.mark.parametrize("source", ["raw_dialogue", "missing_raw", "expired_toast"])
@pytest.mark.parametrize("mask_uid", [True, False])
def test_six_radiant_png_masks_corner_and_phone_at_saved_resolution(
    capture_cast, tmp_path, monkeypatch, source, mask_uid
):
    from obsyc.agent.action.inland.cast import _INLAND_CAST_REEL_POLICY
    from tests._fishing_fakes import FakeDialogueDetector, FakeFishingVision, FakeRuntime
    from tests.test_fishing_stats import _CaptureController

    params = {} if mask_uid else {"radiant_screenshot_mask_uid": False}
    options = capture_cast(auto_radiant_screenshot=True, radiant_screenshot_dir=str(tmp_path), **params)
    evidence = np.full((720, 1280, 3), 73, np.uint8)
    raw = np.full((1440, 2560, 3), 127, np.uint8)
    # Synthetic UID strokes in the phone header and the bottom right of both captures.
    for scale, frame in ((1, evidence), (2, raw)):
        frame[152*scale:164*scale, 150*scale:250*scale] = (0, 0, 255)
        frame[708*scale:716*scale, 1150*scale:1250*scale] = (0, 0, 255)
    runtime = FakeRuntime(controller=_CaptureController((2560, 1440), raw, succeeded=source != "missing_raw"))
    monkeypatch.setattr(fs, "confirm_cast_entered", Mock(return_value=fs.CastConfirmed(evidence)))
    if source == "raw_dialogue":
        bite = fs.BiteEarlyDialogue(evidence)
        hit = NS(text="更好的生态让生物焕发了新光彩！", box=(400, 560, 360, 26), score=0.96)
    else:
        # The live raw capture may no longer contain the buffered radiant toast.
        bite = fs.BiteDetected(NS(scale=1.0), evidence)
        hit = NS(text="青鱼（焕彩）", box=(68, 400, 100, 22), score=0.99)
        reel = fv.ReelResult("caught", 0, False, catch_toast_frames=(evidence,))
        monkeypatch.setattr(fv, "run_reel_loop", Mock(return_value=reel))
    monkeypatch.setattr(fs, "wait_for_bite", Mock(return_value=bite))
    runtime.ocr_fn = lambda roi, frame: [hit]
    outcome = fs.finish_cast_and_reel(
        runtime, Mock(), FakeFishingVision(), FakeDialogueDetector(), Mock(),
        policy=_INLAND_CAST_REEL_POLICY, bite_timeout=20, reel_timeout=45, cast_idx=1,
        record_harvest=False, detect_radiant=True, screenshot_dir=options["screenshot_dir"],
        mask_screenshot_uid=options["mask_screenshot_uid"], mask_phone_uid=True,
    )
    assert isinstance(outcome, CastCaught) and outcome.is_radiant
    path, = tmp_path.glob("*.png")
    saved = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    original, scale = (raw, 2) if source == "raw_dialogue" else (evidence, 1)
    assert saved.shape == original.shape
    if mask_uid:
        assert not saved[148*scale:196*scale, 96*scale:280*scale].any()
        assert not saved[700*scale:, 1140*scale:].any()
        np.testing.assert_array_equal(saved[:, 400*scale:1000*scale], original[:, 400*scale:1000*scale])
        assert original[155*scale, 160*scale, 2] == original[710*scale, 1200*scale, 2] == 255
    else:
        np.testing.assert_array_equal(saved, original)

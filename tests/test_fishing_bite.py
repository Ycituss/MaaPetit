"""The experimental path is local to pond casts and must never disable the original matcher."""
import json
import random
from pathlib import Path
from unittest.mock import Mock, call, patch

import numpy as np
import pytest

from obsyc.agent import fishing_shared as fs
from obsyc.agent import fishing_vision as fv
from obsyc.agent import telemetry as tm
from obsyc.agent.fishing_bite import BiteProbe, BiteSessionStats

ROOT = Path(__file__).resolve().parents[1]


def test_switch_is_pond_only_and_defaults_off():
    cfg = json.loads((ROOT / "tasks/Fishing.json").read_text(encoding="utf-8"))
    pipeline = json.loads((ROOT / "resource/pipeline/common.json").read_text(encoding="utf-8"))
    key, node = "InlandLakeFishing_FastBite", "Obsyc_InlandLakeFishing"
    assert [t["entry"] for t in cfg["task"] if key in t.get("option", [])] == [node]
    assert pipeline[node]["custom_action_param"]["fast_bite"] is False
    switch = cfg["option"][key]
    assert switch["type"] == "switch" and switch["default_case"] == "No"
    assert {c["name"]: c["pipeline_override"][node]["custom_action_param"]["fast_bite"]
            for c in switch["cases"]} == {"Yes": True, "No": False}


@pytest.mark.parametrize("fast,center", [(False, (400, 320)), (True, None), (True, (-1, 200))])
def test_disabled_or_missing_target_always_uses_original_call(fast, center):
    vision = fv.FishingVision()
    probe = BiteProbe(fast, center)
    frame = object()
    with patch.object(vision, "detect_bite", return_value=None) as detect:
        for t in (1.0, 1.06, 1.12):
            assert probe.detect(vision, frame, t) is None
        assert detect.call_args_list == [call(frame)] * 3
    assert "局部=0 原范围=3" in probe.summary(2, "BiteTimeout")


@pytest.mark.parametrize("x,y", [(530, 300), (82, 43), (1160, 610)])
def test_fast_hit_matches_original_in_full_frame_coordinates(x, y):
    vision = fv.FishingVision()
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    icon = dict(vision._bite_templates)[1.0]
    h, w = icon.shape[:2]
    frame[y:y+h, x:x+w] = icon
    expected = vision.detect_bite(frame)
    assert expected is not None
    probe = BiteProbe(True, (x + 10, y + 45))
    hit = probe.detect(vision, frame, 1.0)
    assert hit is not None and hit.box == expected.box and hit.scale == expected.scale
    assert "局部=1 原范围=0 命中=局部" in probe.summary(3, "BiteDetected")


def test_stale_target_periodically_falls_back_on_the_same_frame():
    vision = fv.FishingVision()
    probe = BiteProbe(True, (320, 330))
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    assert probe.detect(vision, frame, 1.0) is None
    icon = dict(vision._bite_templates)[1.0]
    h, w = icon.shape[:2]
    frame[300:300+h, 800:800+w] = icon
    assert probe.detect(vision, frame, 1.08) is None
    assert probe.detect(vision, frame, 1.21) is not None
    assert "局部=3 原范围=2 命中=原范围" in probe.summary(1, "BiteDetected")


@pytest.mark.parametrize("fast", [False, True])
def test_per_cast_summary_after_reel_not_before_hold(fast):
    runtime = Mock(stopped=False)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    runtime.capture.return_value = frame
    vision = fv.FishingVision()
    detector = Mock()
    detector.detect.return_value = None
    probe = BiteProbe(fast, (500, 400))
    logs = []
    runtime.log.side_effect = lambda text, **kw: logs.append(text)

    def reel(*args, **kwargs):
        assert not any("[咬钩性能]" in m for m in logs)
        return fv.ReelResult("caught", 0, False, first_hold_at=1.025)

    with (
        patch.object(fs, "confirm_cast_entered", return_value=fs.CastConfirmed(frame)),
        patch.object(vision, "detect_bite", return_value=fv.BiteHit(1.0, 0.9, 0.9, (500, 350, 20, 20))),
        patch("obsyc.agent.fishing_bite.perf_counter", side_effect=[1.0, 1.010, 3.025]),
        patch.object(fv, "run_reel_loop", side_effect=reel),
        patch.object(fs, "settle_catch_outcome", return_value=fs.CastCaught()),
    ):
        result = fs.finish_cast_and_reel(
            runtime, Mock(), vision, detector, Mock(), bite_probe=probe,
            policy=fs.CastReelPolicy("", "", "", fv.RED_LINE_ROI),
            bite_timeout=10, reel_timeout=10, record_harvest=True, cast_idx=7,
        )
    assert isinstance(result, fs.CastCaught)
    summaries = [m for m in logs if "[咬钩性能]" in m]
    assert len(summaries) == 1
    assert ("模式=快速" if fast else "模式=原版") in summaries[0]
    assert "识别耗时P50/P95=10.0/10.0ms" in summaries[0]
    assert "命中至首次按下=15.0ms 按下至收线结束=2.00s" in summaries[0]


def test_session_stats_aggregates_local_full_percentiles_and_abnormal_reels():
    vision = fv.FishingVision()
    frame = object()
    hit = fv.BiteHit(1.0, 0.9, 0.9, (500, 350, 20, 20))
    session = BiteSessionStats(fast=True)
    assert session.to_telemetry() is None

    # Cast 1: fast local hit + caught
    probe1 = BiteProbe(True, (500, 400), session=session)
    with (
        patch.object(vision, "detect_bite", side_effect=[None, None, hit]),
        patch("obsyc.agent.fishing_bite.perf_counter", side_effect=[1.000, 1.005, 1.040, 1.044, 3.060, 3.060]),
    ):
        assert probe1.detect(vision, frame, 1.000) is None
        assert probe1.detect(vision, frame, 1.040) is hit
        reel1 = fv.ReelResult("caught", 0, True, first_hold_at=1.060)
        probe1.summary(1, "BiteDetected", reel1)
        # Idempotent if summary() is formatted more than once.
        probe1.summary(1, "BiteDetected", reel1)

    # Cast 2: fast local miss -> full fallback hit + abnormal reel failure
    probe2 = BiteProbe(True, (500, 400), session=session)
    with (
        patch.object(vision, "detect_bite", side_effect=[None, hit]),
        patch("obsyc.agent.fishing_bite.perf_counter", side_effect=[2.000, 2.020, 6.050]),
    ):
        assert probe2.detect(vision, frame, 2.000) is hit
        reel2 = fv.ReelResult("failed", 1, False, first_hold_at=2.050)
        probe2.summary(2, "BiteDetected", reel2)

    # Cast 3: user-stopped reel does not count as abnormal
    probe3 = BiteProbe(True, (500, 400), session=session)
    with (
        patch.object(vision, "detect_bite", side_effect=[hit]),
        patch("obsyc.agent.fishing_bite.perf_counter", side_effect=[3.000, 3.006, 4.020]),
    ):
        assert probe3.detect(vision, frame, 3.000) is hit
        probe3.summary(3, "BiteDetected", fv.ReelResult("stopped", 0, False, first_hold_at=3.020))

    # Cast 4: timeout with no reel
    probe4 = BiteProbe(True, (500, 400), session=session)
    with (
        patch.object(vision, "detect_bite", side_effect=[None, None]),
        patch("obsyc.agent.fishing_bite.perf_counter", side_effect=[4.000, 4.012]),
    ):
        assert probe4.detect(vision, frame, 4.000) is None
        probe4.summary(4, "BiteTimeout")

    payload = session.to_telemetry()
    assert payload is not None
    assert payload["fast"] is True
    assert payload["casts"] == 4
    assert payload["frames"] == 5
    assert payload["local_n"] == 5
    assert payload["full_n"] == 3
    assert payload["hit_local"] == 2
    assert payload["hit_full"] == 1
    assert payload["reel_n"] == 3
    assert payload["reel_abn"] == 1
    assert payload["int_p50"] == 40.0 and payload["int_p95"] == 40.0
    assert payload["cost_p50"] == 6.0 and payload["cost_p95"] == 20.0
    assert payload["hold_p50"] == 16.0 and payload["hold_p95"] == 30.0
    assert payload["reel_p50"] == 2.0 and payload["reel_p95"] == 4.0

    sanitized = tm._sanitize_value(payload)
    assert sanitized == payload
    assert len(json.dumps(sanitized, separators=(",", ":")).encode("utf-8")) < 400


def test_session_stats_reservoir_preserves_global_random_state():
    saved_state = random.getstate()
    try:
        random.seed(20261220)
        before = random.getstate()
        session = BiteSessionStats(fast=False)
        for i in range(400):
            probe = BiteProbe(False, None, session=session)
            probe._intervals.append(0.03 + (i % 7) * 0.001)
            probe._costs.append(0.005 + (i % 5) * 0.001)
            probe._full = 1
            session.record_cast(probe)
        assert random.getstate() == before
        assert len(session._intervals.samples) == 256
        assert len(session._costs.samples) == 256
        payload = session.to_telemetry()
        assert payload is not None and payload["casts"] == 400
    finally:
        random.setstate(saved_state)


def test_session_stats_new_catch_not_counted_as_abnormal():
    session = BiteSessionStats(fast=True)
    for outcome in ("caught", "new_catch", "stopped", "timeout", "focus_lost"):
        probe = BiteProbe(True, (500, 400), session=session)
        probe._local = 1
        probe._costs.append(0.004)
        probe._hit_source = "局部"
        probe._hit_at = 1.000
        session.record_cast(
            probe,
            reel=fv.ReelResult(outcome, 0, True, first_hold_at=1.015),
            reel_s=2.5,
        )
    payload = session.to_telemetry()
    assert payload is not None
    assert payload["reel_n"] == 5
    assert payload["reel_abn"] == 2

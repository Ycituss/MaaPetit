"""Offline beachcombing state machine regressions. No controller or live game is opened."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from obsyc.agent.action import beachcombing as beach
from obsyc.agent.beachcombing_ai import (
    SEG_BEACH_SAND,
    SEG_DEEP_OCEAN,
    SEG_OTHER,
    SEG_SHALLOW_SHOAL,
    BeachDetection,
    BeachSegResult,
)
from obsyc.agent.shared.dialogue import DialogueHit
from obsyc.agent.daily.runtime import OCRHit, RESOURCE
from obsyc.agent.stamina.vision import FoodStatus
from obsyc.agent.game_keys import GameKeys
from obsyc.agent.network_recovery import NetworkOk, NetworkRecovered, NetworkStopped
from obsyc.agent.task_control import TaskStopped


def target(kind, x=640, y=360):
    return BeachDetection(kind, 0.93, (x - 25, y - 20, x + 25, y + 20))


def _sand_left_seg() -> BeachSegResult:
    m = np.full((192, 320), SEG_SHALLOW_SHOAL, dtype=np.uint8)
    m[:36, :] = SEG_OTHER
    m[36:, :148] = SEG_BEACH_SAND
    return BeachSegResult(mask=m, sand_px=int(np.count_nonzero(m == SEG_BEACH_SAND)),
                          shoal_px=int(np.count_nonzero(m == SEG_SHALLOW_SHOAL)), deep_px=0)


class _Input:
    def __init__(self):
        self.bindings = GameKeys()
        self.generation = 0
        self.held = set()
        self.buttons = set()
        self.events = []

    def check(self):
        pass

    def foreground(self):
        return True

    def release_key(self, code):
        self.held.remove(code)
        self.events.append(("up", code))

    def _down(self, binding):
        held = self.buttons if binding.kind == "mouse" else self.held
        assert binding.code not in held
        held.add(binding.code)
        self.events.append(("down", binding.code))

    def _up(self, binding):
        held = self.buttons if binding.kind == "mouse" else self.held
        held.remove(binding.code)
        self.events.append(("up", binding.code))

    def release(self):
        for code in self.held | self.buttons:
            self.events.append(("cleanup", code))
        self.buttons.clear()
        self.held.clear()


@pytest.fixture
def blank():
    return np.full((720, 1280, 3), (110, 90, 75), dtype=np.uint8)


def _with_tool_icon(blank, filename="tongs_catch_icon.png", *, x=620, y=280):
    template = RESOURCE / "image" / "exploration" / filename
    rgba = cv2.imdecode(np.fromfile(str(template), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    h, w = rgba.shape[:2]
    frame = blank.copy()
    region = frame[y:y + h, x:x + w]
    alpha = rgba[:, :, 3:4] / 255
    region[:] = rgba[:, :, :3] * alpha + region * (1 - alpha)
    return frame


@pytest.fixture
def yellow(blank):
    return _with_tool_icon(blank)


@pytest.fixture
def camera(monkeypatch):
    move = Mock(return_value=True)
    monkeypatch.setattr(beach, "relative_camera", move)
    return move


@pytest.fixture
def run(monkeypatch, blank, camera):
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(beach, "task_time", SimpleNamespace(monotonic=lambda: clock.now))
    rt = Mock(stopped=False, capture_vertical_scale=1.0)
    rt._foreground_input.return_value = _Input()
    rt.sleep.side_effect = lambda seconds: setattr(clock, "now", clock.now + seconds)
    rt.capture.return_value = blank
    rt.ocr.return_value = []
    rt.find_text.return_value = None
    rt.press_key.return_value = True
    network = Mock()
    network.check_and_recover.return_value = NetworkOk(blank)
    detector = Mock()
    detector.detect.return_value = []
    detector.detect_crop.return_value = []
    segmenter = Mock()
    segmenter.segment.return_value = _sand_left_seg()
    food, dialogue = Mock(), Mock()
    food.metrics = food.bag_backoff = None
    food.inspect.return_value = FoodStatus(True, False, True)
    dialogue.detect.return_value = None
    monkeypatch.setattr(beach, "FoodVision", Mock(return_value=food))
    monkeypatch.setattr(beach, "DialogueDetector", Mock(return_value=dialogue))
    monkeypatch.setattr(beach, "FishingVision", Mock())
    session = beach._BeachRun(
        rt, detector, segmenter, beach._Options(max_catches=1, record_harvest=False, contour_patrol=False), network,
    )
    session._blocked = Mock(return_value=False)
    return session


def test_removed_combined_switch_cannot_enable_fishing_from_an_old_preset(run):
    import json
    root = Path(__file__).resolve().parents[1]
    task = json.loads((root / "tasks/Beachcombing.json").read_text(encoding="utf8"))
    pipe = json.loads((root / "resource/pipeline/Beachcombing.json").read_text(encoding="utf8"))
    assert "Beachcombing_AlsoFish" not in str(task)
    assert "fish_while_patrolling" not in str(pipe)
    assert beach._Options.parse({"fish_while_patrolling": True}) == beach._Options.parse({})
    assert not hasattr(run, "_fish_once")


def test_rechase_input_drives_the_pipeline_and_default_matches_legacy_presets():
    import json
    root = Path(__file__).resolve().parents[1]
    task = json.loads((root / "tasks/Beachcombing.json").read_text(encoding="utf8"))
    pipe = json.loads((root / "resource/pipeline/Beachcombing.json").read_text(encoding="utf8"))
    name = "Beachcombing_RechaseConfidence"
    assert name in task["task"][0]["option"]
    option = task["option"][name]
    entry = task["task"][0]["entry"]
    field = option["inputs"][0]
    key = field["name"]
    assert option["pipeline_override"][entry]["custom_action_param"][key] == "{" + key + "}"
    assert int(field["default"]) == pipe[entry]["custom_action_param"][key] == 18
    assert beach._Options.parse({}).rechase_confidence == .18
    for invalid in (0, 101, "1.5", "nan", True):
        with pytest.raises(ValueError):
            beach._Options.parse({key: invalid})


@pytest.mark.parametrize("percent,expected", [(1, True), (18, True), (19, True), (20, False), (100, False)])
def test_rechase_input_affects_only_post_clamp_matches(run, blank, percent, expected):
    run.options = beach._Options.parse({"confidence_percent": 25, "rechase_confidence_percent": str(percent)})
    run.taps = 1
    crab = replace(target(1, 550, 410), confidence=.19)
    run._last_approach_target = target(1, 553, 410)
    run.detector.detect.return_value = [crab]
    assert not run._passes_acquisition_gate(crab)
    assert run._tracking_confidence() == pytest.approx(.1625)
    assert (run._confirm(blank, allow_rechase=True) is not None) == expected
    assert all(c.kwargs["confidence"] == percent / 100 for c in run.detector.detect.call_args_list)
    logs = [c.args[0] for c in run.rt.log.call_args_list]
    assert any("第 1 钳复追第 1 帧" in s and f"阈值 {percent}%" in s for s in logs)
    assert ("复追命中" if expected else "两帧均未匹配") in logs[-1]
    assert run._rechases == int(expected)


def assert_single_release(run):
    assert [event for event in run.adapter.events if event[1] == 0] == [("down", 0), ("up", 0)]
    assert run.releases == 1 and run.taps == 0
    assert not run.adapter.held and not run.adapter.buttons
    assert not any(code == run.adapter.bindings.get("slow_walk").code for _, code in run.adapter.events)
    run.rt.press_key.assert_not_called()


@pytest.mark.parametrize("kind", [5, 6, 7, 8, 9, 10])
def test_first_lobster_sighting_brakes_and_holds_before_status_or_prompt(run, blank, kind):
    run._walk("forward", "left")
    run.detector.detect.return_value = [target(kind, x=631, y=205)]
    run.detector.detect_crop.return_value = run.detector.detect.return_value
    run._prompt = Mock(side_effect=AssertionError("prompt scan preceded brake"))

    def check_brake(frame):
        assert not run.adapter.held and run.adapter.buttons == {0}
        assert run.adapter.events[-3:] == [("up", ord("W")), ("up", ord("A")), ("down", 0)]
        raise TaskStopped("checked")

    run._status = check_brake
    run._ensure_tongs = Mock(return_value=True)
    run._level = Mock()
    with pytest.raises(TaskStopped, match="checked"):
        run.run()
    assert not run.adapter.held and not run.adapter.buttons
    run.rt.press_key.assert_not_called()


def test_first_clawed_sighting_interrupts_crab_crop_and_holds_before_prompt(run, blank, yellow):
    crab = target(1, y=180)
    clawed = target(7, x=633, y=210)
    run.detector.detect_crop.return_value = [clawed]
    run.detector.detect.return_value = [crab, clawed]

    def check_hold(frame, *, fast):
        assert not fast and not run.adapter.held and run._held("primary_action")
        return frame is yellow

    run._prompt = check_hold
    run.rt.capture.side_effect = [blank, yellow]
    assert run._approach(crab, blank, prompt=False) is yellow
    assert run.detector.detect.call_count == 1
    # Same-frame validation before preemption, then the normal tracking crop.
    assert run.detector.detect_crop.call_count == 2
    assert run._last_approach_target.class_id == 7
    assert_single_release(run)


@pytest.mark.parametrize("local", [[], [target(1, 505, 176)], [target(7, 595, 176)]])
def test_unverified_distant_side_lobster_cannot_hijack_a_crab(run, blank, local):
    crab = target(1, 789, 176)
    candidate = target(7, 505, 176)
    run.detector.detect_crop.return_value = local
    run.detector.detect.return_value = [crab, candidate]
    assert run._detect(blank, locked=crab) == [crab]
    run.rt.capture.side_effect = [blank, blank, TaskStopped("end")]
    with pytest.raises(TaskStopped, match="end"):
        run._pursue(crab, blank)
    assert run._last_approach_target == crab
    assert ("down", 0) not in run.adapter.events


def test_scattered_side_hits_across_a_sweep_do_not_establish_a_permanent_lock(run, blank):
    run.options = replace(run.options, debug=True)
    candidate = target(7, 505, 176)
    run.detector.detect.side_effect = [[]] * 9 + [[candidate]] * 2 + [[]] * 28 + [TaskStopped("stuck")]
    assert run._approach(candidate, blank) is None
    assert run.missed == 37
    assert not any("已多帧确认" in args.args[0] for args in run.rt.log.call_args_list)


def test_distant_side_lobster_requires_sustained_evidence_then_can_search(run, blank, yellow):
    run.options = replace(run.options, debug=True)
    candidate = target(7, 546, 176)
    run.detector.detect.side_effect = [[candidate]] * 10 + [[]] * 33 + [[target(8, 546, 216)]] * 2
    run.rt.capture.side_effect = [blank] * 43 + [yellow] * 2
    sleep = run.rt.sleep.side_effect
    run.rt.sleep.side_effect = lambda seconds: sleep(max(seconds, 0.06))
    confirmed = []

    def log(message, **kwargs):
        if "已多帧确认" in message:
            confirmed.append(run.rt.capture.call_count)

    run.rt.log.side_effect = log
    assert run._approach(candidate, blank) is yellow
    assert len(confirmed) == 1 and 6 <= confirmed[0] <= 10
    assert ("down", ord("D")) in run.adapter.events
    assert_single_release(run)


def test_crop_loss_brakes_before_full_detector_and_keeps_tongs_down(run, blank, yellow):
    run.detector.detect_crop.side_effect = [[target(7)], []] + [[target(8)]] * 3

    def check_brake(frame, **kwargs):
        assert not run.adapter.held and run._held("primary_action")
        assert ("down", ord("W")) in run.adapter.events
        return [target(9 if run.rt.capture.call_count == 2 else 8)]

    run.detector.detect.side_effect = check_brake
    run.rt.capture.side_effect = [blank, blank] + [yellow] * 3
    assert run._approach(target(7), blank) is yellow
    assert_single_release(run)


def test_clawed_lobster_keeps_front_pose_after_lowering_and_releases_on_prompt(run, blank, yellow, camera):
    run.rt.capture.side_effect = [blank] * 5 + [yellow]
    run.detector.detect.side_effect = [
        [target(9, x=720, y=320)],
        [target(8, x=680, y=360)],
        [target(8, x=668, y=376)],
        [target(8, x=658, y=380)],
        [target(8, x=650, y=385)],
        [target(7, x=650, y=390)],
    ]
    assert run._approach(target(9, x=760, y=300), blank) is yellow
    assert_single_release(run)
    assert ("down", ord("W")) not in run.adapter.events
    assert any(c.args[2] > 0 for c in camera.call_args_list)


def test_lost_clawed_lobster_cleans_up_hold_without_counting_a_clamp(run, blank):
    run.rt.capture.return_value = blank
    run.detector.detect.return_value = []
    run._confirm = Mock()
    run._pursue(target(9, x=1245, y=386), blank)
    assert run.adapter.events == [("down", 0), ("cleanup", 0)]
    assert not run.adapter.buttons and run.releases == 0
    run.rt.press_key.assert_not_called()
    run._confirm.assert_not_called()


@pytest.mark.parametrize("kind,x,y,sign", [(1, 600, 170, -1), (2, 960, 400, 1), (9, 800, 360, 1)])
def test_every_capture_5_to_12_gets_a_new_angle_and_no_blind_tap(run, blank, yellow, camera, kind, x, y, sign):
    views = []

    def capture():
        views.append(sum(c.args[1] for c in camera.call_args_list))
        if len(views) >= 5:
            if kind in (1, 2):
                assert run._held("forward")
            else:
                assert not run.adapter.held
            return yellow  # A prompt without the tracked animal must not trigger a tap during the sweep.
        return blank

    run.rt.capture.side_effect = capture
    assert run._approach(target(kind, x=x, y=y), blank, prompt=False) is None
    assert len(views) == (28 if kind == 9 else 12)
    assert all(a != b for a, b in zip(views[3:11], views[4:12]))
    assert (views[4] - views[3]) * sign > 0
    assert (views[9] - views[0]) * sign < 0
    assert views[11] == views[0]
    run.rt.press_key.assert_not_called()


@pytest.mark.parametrize("kind", [0, 1, 2])
@pytest.mark.parametrize("in_shoal", [False, True])
def test_fleeing_seafood_walks_from_first_frame_through_loss_and_return_to_patrol(
    run, blank, yellow, kind, in_shoal, monkeypatch,
):
    monkeypatch.setattr(beach, "_safe_is_sprinting", lambda *a, **kw: False)
    run.detector.detect.return_value = []
    if not in_shoal:
        dry = _sand_left_seg().mask.copy()
        dry[36:, :195] = SEG_BEACH_SAND
        run.segmenter.segment.return_value = SimpleNamespace(mask=dry)

    def capture():
        assert run._held("forward")
        assert ("down", beach.VK_LSHIFT) not in run.adapter.events
        return yellow if run.rt.capture.call_count >= 3 else blank

    run.rt.capture.side_effect = capture
    run._pursue(target(kind, x=630, y=280), blank, prompt=False, resume_patrol=True)
    assert run.missed == 12 and run.sand_return.returning == in_shoal
    assert run._held("forward") == (not in_shoal)
    releases = [e for e, key in run.adapter.events if e in ("up", "cleanup") and key == ord("W")]
    assert releases == (["cleanup"] if in_shoal else [])
    run.rt.press_key.assert_not_called()


@pytest.mark.parametrize("x,sign", [(31, -1), (1189, 1)])
def test_patrol_turns_on_first_box_before_status_path_and_sprint(run, blank, camera, x, sign):
    order = []
    run.detector.detect.return_value = [target(1, x, 183)]
    run.rt.capture.side_effect = [blank, TaskStopped("done")]
    camera.side_effect = lambda *a, **kw: order.append("camera") or True
    run._status = Mock(side_effect=lambda frame: order.append("status"))
    run.segmenter.segment.side_effect = lambda frame: order.append("terrain") or _sand_left_seg()
    run._sync_sprint = Mock(side_effect=lambda *a, **kw: order.append("sprint"))
    with pytest.raises(TaskStopped, match="done"):
        run._patrol()
    assert order == ["camera", "status", "terrain", "sprint"]
    assert 208 < camera.call_args.args[1] * sign <= 336
    assert not run.adapter.held


def test_camera_follows_live_box_across_center_even_when_velocity_and_reef_disagree(run, blank, camera, monkeypatch):
    state = beach._ChaseState(target(1, 740, 195))
    run.reefs = [target(14, 690, 380)]
    monkeypatch.setattr(beach, "reef_apf_avoidance_deg", lambda *a, **kw: -28.0)
    monkeypatch.setattr(beach, "path_hits_deep_ocean", lambda *a, **kw: False)
    for x in (740, 540, 643):
        state.current = target(1, x, 195)
        state.kf.reset(1280 - x, 195)
        state.kf.state[2] = -500 if x > 640 else 500
        plan = run._plan_chase(state, prompt=False)
        assert run._apply_chase_plan(blank, state, plan, prompt=False) == "continue"
        assert run._held("forward")
    yaws = [c.args[1] for c in camera.call_args_list]
    assert len(yaws) == 2 and yaws[0] == -yaws[1] and yaws[0] > 0
    assert run._held("left")  # A reef affects footwork only.


@pytest.mark.parametrize("x,sign", [(595, -1), (640, 1), (677, 1)])
def test_overshot_crab_turns_and_runs_back_even_on_the_centerline(run, blank, camera, x, sign):
    state = beach._ChaseState(target(1, x, 689))
    run._walk("forward")
    plan = run._plan_chase(state, prompt=False)
    assert run._apply_chase_plan(blank, state, plan, prompt=False) == "continue"
    assert camera.call_args.args[1] * sign > 0
    assert state.turning_back and not run._held("forward")
    assert run._held("backward") or run._held("left" if sign < 0 else "right")
    run._search_missing_target(
        blank, state, plan, [], prompt=False, searching=False, near_body=True, level_y=689,
    )
    assert camera.call_args.args[1] * sign > 0
    plan = run._plan_chase(state, prompt=False)
    assert run._apply_chase_plan(blank, state, plan, prompt=False) == "continue"
    assert not run._held("forward")
    state.current, state.misses = target(1, 640, 200), 0
    plan = run._plan_chase(state, prompt=False)
    assert run._apply_chase_plan(blank, state, plan, prompt=False) == "continue"
    assert not state.turning_back and run._held("forward")


@pytest.mark.parametrize("kind,x", [(2, 622), (2, 658), (1, 640), (0, 631)])
def test_critter_just_behind_feet_reverses_without_sideways_pivot(run, blank, camera, kind, x):
    run.options = replace(run.options, continuous_patrol=True, contour_patrol=True)
    run.chase_dy = 540
    run._walk("forward")
    state = beach._ChaseState(target(kind, x, 536))
    run._search_lane_clear = Mock(return_value=True)
    plan = run._plan_chase(state, prompt=False)
    assert run._apply_chase_plan(blank, state, plan, prompt=False) == "continue"
    run._search_lane_clear.assert_called_once_with(blank, ("backward",))
    assert state.turning_back and run._held("backward") and len(run.adapter.held) == 1
    camera.assert_not_called()
    assert not run.attempts
    run._search_missing_target(
        blank, state, plan, [], prompt=False, searching=False, near_body=True, level_y=536,
    )
    if x != 640:
        assert camera.call_args.args[1] * (x - 640) > 0


def test_near_rear_rechase_checks_lane_and_waits_for_real_prompt(run, blank, yellow, camera):
    run.options = replace(run.options, continuous_patrol=True, contour_patrol=True)
    run.chase_dy = 540
    run._search_lane_clear = Mock(return_value=True)
    run.rt.capture.return_value = yellow
    assert run._approach(target(2, 622, 536), blank, prompt=False) is yellow
    camera.assert_not_called()
    assert run.adapter.events == [("down", ord("S")), ("up", ord("S"))]
    assert run.taps == 1


@pytest.mark.parametrize("obstacle", ["pier", "reef", "deep"])
@pytest.mark.parametrize("x,y", [(640, 655), (622, 570)])
def test_rear_chase_stops_at_a_blocked_reverse_lane(run, blank, obstacle, x, y):
    state = beach._ChaseState(target(1, x, y))
    run._walk("forward")
    if obstacle == "reef":
        run.reefs = [target(14, 645, 615)]
    elif obstacle == "pier":
        mask = np.zeros((192, 320), np.uint8)
        mask[160] = 255
        run.pier_segmenter = Mock(ready=True)
        run.pier_segmenter.segment.return_value = SimpleNamespace(ocean_mask=None, pier_mask=mask)
    else:
        run.segmenter.segment.return_value.mask[161] = SEG_DEEP_OCEAN
    plan = run._plan_chase(state, prompt=False)
    assert run._apply_chase_plan(blank, state, plan, prompt=False) == "abort"
    assert not run.adapter.held and run.taps == 0


@pytest.mark.parametrize("late", [False, True])
def test_blocked_return_only_watches_a_short_fresh_cue_without_moving(run, blank, yellow, late):
    run._search_lane_clear = Mock(return_value=False)
    run.detector.detect.return_value = [target(1, 661, 630)]
    run.rt.capture.side_effect = [blank] + [blank] * (20 if late else 7) + [yellow]
    outcome = run._approach(target(1, 661, 390), blank, prompt=False)
    assert outcome is (None if late else yellow)
    assert run.taps == int(not late)
    assert not run.adapter.held and ("down", ord("S")) not in run.adapter.events


def test_crab_after_turn_rechecks_stale_deep_water_but_keeps_real_ocean_veto(run, blank):
    crab = target(1, 678, 185)
    previous = target(1, 1109, 183)
    run.detector.detect.return_value = [crab]
    run.pier_segmenter = Mock(ready=True)
    for ocean in (0, 255):
        run.last_ocean_mask = np.full((720, 1280), 255, np.uint8)
        mask = np.full((720, 1280), ocean, np.uint8)
        run.pier_segmenter.segment.return_value = SimpleNamespace(ocean_mask=mask, pier_mask=None)
        run.last_seg_mask = np.full((192, 320), SEG_DEEP_OCEAN, dtype=np.uint8)
        run.segmenter.segment.return_value = SimpleNamespace(
            mask=np.full((192, 320), SEG_DEEP_OCEAN if ocean else SEG_SHALLOW_SHOAL, dtype=np.uint8),
        )
        found = run._detect(blank, locked=previous, confidence=0.18, expected_shift=(-430.0, 0.0))
        assert found == ([] if ocean else [crab])


def test_isolated_crab_label_change_only_matches_near_projected_box():
    before = target(2, 1189, 182)
    observed = target(1, 681, 176)
    assert beach.match_crab_after_turn(before, [observed], (-620, 0)) is observed
    for detections in ([observed, target(1, 790, 170)], [target(1, 682, 400)], [target(0, 682, 176)]):
        assert beach.match_crab_after_turn(before, detections, (-620, 0)) is None
    assert beach.match_crab_after_turn(before, [observed], (0, 0)) is None


@pytest.mark.parametrize("kind,misses", [(0, 1), (1, 6), (2, 3), (3, 4)])
def test_locked_prompt_stops_and_taps_before_detection_despite_occlusion(run, blank, yellow, kind, misses):
    run.detector.detect.side_effect = [[target(kind, 630, 169)]] + [[]] * misses
    run.rt.capture.side_effect = [blank] * (1 + misses) + [yellow]
    run.rt.press_key.side_effect = lambda *a, **kw: not run.adapter.held
    assert run._approach(target(kind, 635, 137), blank, prompt=False) is yellow
    assert run.matched == 1 and run.missed == misses and run.taps == 1
    run.rt.press_key.assert_called_once_with("primary_action", post_delay=0)


def test_stale_confirmed_chase_cannot_use_a_new_unrelated_icon(run, blank, yellow):
    crab = target(1, 635, 180)
    run.detector.detect.side_effect = [[crab]] + [[]] * 12

    def capture():
        if run.rt.capture.call_count == 2:
            run.rt.sleep(2.0)
            return yellow
        return blank

    run.rt.capture.side_effect = capture
    assert run._approach(crab, blank, prompt=False) is None
    run.rt.press_key.assert_not_called()


@pytest.mark.parametrize("blocked", [False, True])
def test_cue_during_slow_inference_has_priority_but_cannot_bypass_overlay(run, blank, yellow, blocked):
    from threading import Event

    release = Event()
    crab = target(1, 650, 455)

    def slow_detector(*args, **kwargs):
        assert release.wait(2)
        return [crab]

    def capture():
        if run.rt.capture.call_count == 1:
            return blank
        release.set()
        return yellow

    run._blocked.side_effect = lambda frame: blocked and frame is yellow
    run.rt.capture.side_effect = capture
    run.detector.detect.side_effect = slow_detector
    assert run._approach(crab, blank, prompt=False) is (None if blocked else yellow)
    assert run.matched == run.missed == 0
    assert run.taps == int(not blocked) and not run.adapter.held


def test_crab_patch_updates_only_one_frame_before_full_detection(run, blank, camera):
    patch = np.random.default_rng(12).integers(0, 255, (40, 50, 3), dtype=np.uint8)
    def scene(*centers):
        f = blank.copy()
        for x in centers:
            f[170:210, x - 25:x + 25] = patch
        return f

    first, second, third = scene(740), scene(550), scene(680)
    run.rt.capture.side_effect = [second, third, TaskStopped("done")]
    run.detector.detect.return_value = [target(1, 680, 190)]
    with pytest.raises(TaskStopped, match="done"):
        run._pursue(target(1, 740, 190), first, prompt=False)
    assert run.detector.detect.call_count == 1 and run.detector.detect.call_args.args[0] is third
    assert [np.sign(c.args[1]) for c in camera.call_args_list] == [1, -1, 1]
    assert run.taps == run.missed == 0
    assert beach.track_crab_patch(first, scene(550, 690), target(1, 740, 190), (-120, 0)) is None
    assert beach.track_crab_patch(first, blank, target(1, 740, 190), (-120, 0)) is None


def test_patch_alone_never_authorizes_clamp_on_yellow(run, blank, yellow, monkeypatch):
    monkeypatch.setattr(beach, "track_crab_patch", Mock(return_value=target(1, 660, 200)))
    run.rt.capture.side_effect = [yellow, TaskStopped("done")]
    run.detector.detect.return_value = []
    with pytest.raises(TaskStopped, match="done"):
        run._pursue(target(1, 740, 190), blank, prompt=False)
    assert run.detector.detect.call_count == 1 and run.missed == 1 and run.taps == 0


@pytest.mark.parametrize("obstacle", ["deep", "pier"])
def test_running_search_does_not_keep_going_into_a_blocked_lane(run, blank, obstacle):
    seg = _sand_left_seg().mask.copy()
    if obstacle == "deep":
        seg[80:160] = SEG_DEEP_OCEAN
    else:
        run.pier_segmenter = Mock(ready=True)
        run.pier_segmenter.segment.return_value = SimpleNamespace(
            ocean_mask=None, pier_mask=np.full((720, 1280), 255, dtype=np.uint8),
        )
    run.segmenter.segment.side_effect = [_sand_left_seg()] + [SimpleNamespace(mask=seg)] * 15
    run._pursue(target(1, y=220), blank, prompt=False, resume_patrol=True)
    assert run.missed < 12 and not run.adapter.held and not run.adapter.buttons


@pytest.mark.parametrize("found_on", [5, 8, 12])
@pytest.mark.parametrize("kind", [3, 4])
def test_view_search_stops_on_relock(run, blank, yellow, camera, found_on, kind):
    stationary = target(kind, x=620, y=380)
    run.detector.detect.side_effect = [[]] * (found_on - 1) + [[stationary]]
    run.rt.capture.side_effect = [blank] * (found_on - 1) + [yellow]
    assert run._approach(stationary, blank, prompt=False) is yellow
    assert run.matched == 1 and run.missed == found_on - 1
    assert run.rt.capture.call_count == found_on
    run.rt.press_key.assert_called_once_with("primary_action", post_delay=0)


@pytest.mark.parametrize("safe,warning", [(5, 6), (7, 9), (8, 9)])
def test_lobsters_hold_tongs_and_stop_even_for_a_distant_warning(run, blank, yellow, monkeypatch, safe, warning):
    run._walk("forward", "right")
    monkeypatch.setattr(beach, "_safe_is_sprinting", lambda frame, **kw: frame is blank)
    moving = {ord("W")}
    keys = []

    def capture():
        assert run._held("primary_action")
        keys.append(set(run.adapter.held))
        return yellow if len(keys) in (2, 3, 8 if warning == 9 else 6) else blank

    run.rt.capture.side_effect = capture
    run.detector.detect.side_effect = [
        [target(safe, y=130)],
        [target(warning, y=135)], [target(warning, y=140)],
        *([[target(safe, y=145)]] * 2 if warning == 9 else []),
        [target(safe, y=155)], [target(safe, y=190)], [target(safe, y=225)],
    ]
    assert run._approach(target(safe, y=130), blank) is yellow
    if warning == 9:
        assert keys == [set(), moving if safe == 7 else set()] + [set()] * 6
    else:
        assert keys == [set(), moving] + [set()] * 3 + [moving]
    assert run.adapter.events[2:7] == [
        ("up", ord("W")), ("up", ord("D")),
        ("down", beach.VK_LSHIFT), ("up", beach.VK_LSHIFT), ("down", 0),
    ]
    assert_single_release(run)


@pytest.mark.parametrize("warning,safe", [(6, 5), (9, 8)])
def test_lobster_warning_stops_until_safe_pose_even_with_yellow_button(run, yellow, warning, safe):
    run._walk("forward", "right")
    run.rt.capture.return_value = yellow
    required = 3 if warning == 9 else 1
    run.detector.detect.side_effect = [[target(warning)]] + [[target(safe)]] * required
    assert run._approach(target(warning), yellow) is yellow
    assert run.rt.capture.call_count == 1 + required
    assert run.adapter.events[2:4] == [("up", ord("W")), ("up", ord("D"))]
    assert_single_release(run)


@pytest.mark.parametrize("kind", range(5))
def test_direct_prompt_uses_one_click_and_unconfirmed_reward_does_not_count(run, yellow, kind):
    run._pursue(target(kind), yellow)
    run.rt.press_key.assert_called_once_with("primary_action", post_delay=0)
    assert not run.adapter.events
    assert run.catches == run.unconfirmed == 0 and beach.task_time.monotonic() < 0.45
    assert "结果待确认 1 次" in run._attempt_summary()
    run.rt.sleep(beach._CONFIRM_TIMEOUT)
    run._frame()
    assert run.attempts == run.unconfirmed == 1
    assert any("第 1 次出钳未确认收获" in call.args[0] for call in run.rt.log.call_args_list)


def test_stopping_during_confirmation_keeps_attempt_unresolved(run, yellow, tmp_path):
    run.summary_path = tmp_path / "summary.json"
    run._confirm = Mock(side_effect=TaskStopped("stop"))
    with pytest.raises(TaskStopped):
        run._pursue(target(1), yellow, prompt=True)
    data = beach.read_json(run.summary_path)
    assert data["attempts"] == data["pending"] == 1
    assert data["catches"] == data["unconfirmed"] == 0
    assert "结果待确认 1 次" in run._attempt_summary()


def test_focus_loss_after_tongs_release_keeps_attempt_pending(run, yellow, tmp_path):
    run.summary_path = tmp_path / "summary.json"
    run._set("primary_action", True)
    run.adapter.foreground = lambda: run._held("primary_action")
    with pytest.raises(beach._Rescan):
        run._catch(yellow, clawed=True)
    assert not run.adapter.buttons
    data = beach.read_json(run.summary_path)
    assert data["attempts"] == data["pending"] == 1
    assert data["catches"] == data["unconfirmed"] == 0


def test_error_before_tongs_release_does_not_count(run, yellow):
    run._set("primary_action", True)
    run.adapter._up = Mock(side_effect=TaskStopped("stop"))
    with pytest.raises(TaskStopped):
        run._catch(yellow, clawed=True)
    assert run.attempts == 0


def test_failed_button_input_is_not_an_attempt(run, yellow):
    run.rt.press_key.return_value = False
    run._confirm = Mock()
    run._pursue(target(1), yellow, prompt=True)
    run._confirm.assert_not_called()
    assert run.attempts == run.unconfirmed == 0


@pytest.mark.parametrize("kind", [0, 5, 7])
def test_close_box_without_button_cannot_trigger_a_click(run, blank, kind):
    run._confirm = Mock()
    run._pursue(target(kind, y=460), blank)
    run.rt.press_key.assert_not_called()
    run._confirm.assert_not_called()
    expected_misses = 28 if kind in (5, 7) else beach._MAX_MISSES
    assert run.missed == expected_misses
    assert run.attempts == run.unconfirmed == 0


@pytest.mark.parametrize("warning", [6, 9])
def test_lobster_warning_never_releases_until_user_stops(run, yellow, warning):
    run.rt.capture.side_effect = [yellow, yellow, TaskStopped("stop")]
    run.detector.detect.return_value = [target(warning)]
    run._confirm = Mock()
    with pytest.raises(TaskStopped, match="stop"):
        run._pursue(target(warning), yellow)
    assert run.adapter.events == [("down", 0), ("cleanup", 0)]
    assert run.catches == 0 and not run.adapter.buttons
    run._confirm.assert_not_called()
    run.rt.press_key.assert_not_called()


@pytest.mark.parametrize("warning,safe", [(6, 5), (9, 7)])
def test_patrol_holds_through_long_warning_before_moving(run, yellow, warning, safe):
    run._walk("forward")
    def status(frame):
        assert not run.adapter.held and run._held("primary_action")
    run._status = status
    sleep = run.rt.sleep.side_effect
    run.rt.sleep.side_effect = lambda seconds: sleep(2.0)
    run._confirm = _mock_reward(run)
    run.rt.capture.return_value = yellow
    required = 3 if warning == 9 else 1
    run.detector.detect.side_effect = [[target(warning)]] * 5 + [[target(safe)]] * required
    run._patrol()
    assert run.detector.detect.call_count == 5 + required
    assert beach.task_time.monotonic() > 6.0 and run.catches == 1
    assert_single_release(run)


def test_distant_top_bar_lobster_rejected_and_cannot_steal_prompt(run, blank, yellow):
    # Top-bar/horizon false lobster at y=24 must be rejected by _filter_detections and never clamp on a prompt.
    from obsyc.agent.beachcombing.species import ChaseContext, get_species_strategy

    sky_lobster = target(7, x=626, y=24)
    assert run._filter_detections([sky_lobster], blank) == []
    dec = get_species_strategy(7).decide(
        ChaseContext(sky_lobster, True, True, False, 0, False, 520.0, False, None, clamp_ready=True)
    )
    assert dec.action == "approach"


def test_recovery_lifts_pitch_only_and_never_unwinds_horizontal_yaw(run, blank, camera):
    run.detector.detect.side_effect = [[target(0, 760, 460)], *([[]] * beach._MAX_MISSES)]
    run._pursue(target(0, 820, 460), blank)
    moves = camera.call_args_list
    assert all(c.kwargs == {"humanize": False} and abs(c.args[2]) <= 280 for c in moves)
    # Pitch goes down near target and lifts back to 0 on exit.
    assert sum(c.args[2] for c in moves) == 0 and any(c.args[2] > 0 for c in moves)
    # Horizontal yaw turns gently (capped <= 16 deg) and is NEVER blindly reversed in _recovery.
    assert moves[0].args[1] > 0
    assert moves[-1].args[1] == 0 and moves[-1].args[2] < 0


def test_far_chase_progressively_raises_overhead_and_restores(run, blank, yellow, camera):
    run.detector.detect.side_effect = [[target(0, y=y)] for y in [300, 360, 410, 455, 440]]
    run.rt.capture.side_effect = [blank] * 4 + [yellow]
    run._confirm = _mock_reward(run)

    def click(*args, **kwargs):
        pitches = [c.args[2] for c in camera.call_args_list if c.args[2] != 0]
        # Progressively lifts camera overhead (+dy) as target approaches, up to 540px total.
        assert len(pitches) >= 3 and all(p > 0 for p in pitches) and sum(pitches) == 540
        return True

    run.rt.press_key.side_effect = click
    run._pursue(target(0, y=240), blank)
    # Full pitch sum returns cleanly to 0 after recovery.
    assert sum(c.args[2] for c in camera.call_args_list) == 0
    # The final yellow frame bypasses the fifth inference.
    assert run.catches == 1 and run.matched == 4
    run.rt.press_key.assert_called_once_with("primary_action", post_delay=0)


@pytest.mark.parametrize("interruption", ["stopped", "focus"])
def test_no_camera_unwind_after_cancellation_or_focus_loss(run, blank, camera, interruption):
    def capture():
        if interruption == "focus":
            run.adapter.generation += 1
        else:
            run.rt.stopped = True
        return blank

    run.rt.capture.side_effect = capture
    with pytest.raises(beach._Rescan if interruption == "focus" else TaskStopped):
        run._pursue(target(0, 690, 460), blank)
    assert camera.call_count == 1 and camera.call_args.args[2] > 0
    assert not run.adapter.held and not run.adapter.buttons


def _mock_reward(run):
    def accepted(before, **kwargs):
        run.catches += 1
        run._need_post_catch_sweep = True
    return Mock(side_effect=accepted)


def _queue_clamp(run, before, kind=1):
    run.options = replace(run.options, max_catches=10)
    run.taps += 1
    run._last_approach_target = target(kind)
    run._confirm(before)


def _toast(text):
    return [OCRHit(text, (69, 400, 155, 24))] if text else []


@pytest.mark.parametrize(
    ("before", "after", "expected"),
    [
        ("True Lobster", ["螯龙虾 ×1"], None),
        ("True Lobster", ["", "", "True Lobster x1"], "螯龙虾"),
        ("海胆", ["Obtained: Hermit Crab (Radiant) x1"], "寄居蟹"),
        ("", ["获得了海螯虾 ×1"], "海螯虾"),
    ],
)
def test_confirmation_rejects_stale_toast_until_clean_gap(run, blank, before, after, expected):
    samples = iter([before, *after])
    run.rt.ocr.side_effect = lambda *, roi, frame: _toast(next(samples, after[-1])) if roi == beach.CATCH_TOAST_STACK_ROI else []
    _queue_clamp(run, blank)
    for _ in after:
        run.rt.sleep(0.21)
        run._frame()
    assert run.catches == int(expected is not None)
    if expected:
        assert expected in run.rt.log.call_args.args[0]
    run.rt.press_key.assert_not_called()


@pytest.mark.parametrize("delay", [12.0, 18.0])
def test_late_first_catch_reuses_fishing_handler_and_only_repairs_recent_miss(run, blank, monkeypatch, delay):
    from obsyc.agent import fishing_vision
    finish = Mock(wraps=fishing_vision.finish_catch_dialogue)
    monkeypatch.setattr(beach, "finish_catch_dialogue", finish)
    _queue_clamp(run, blank, 10)
    run.rt.sleep(delay)
    run._frame()
    assert run.unconfirmed == 1
    run.rt.ocr.side_effect = lambda *, roi, frame: (
        [OCRHit("抓到了！第一次抓到了皮皮虾！", (440, 599, 360, 21))] if roi[0] == 370 else []
    )
    hit = DialogueHit("teardrop", "arrow", 1, 1)
    run.dialogue.detect.side_effect = lambda *_a, **_kw: None if run.rt.press_key.called else hit
    with pytest.raises(beach._Rescan):
        beach._BeachRun._blocked(run, blank)
    finish.assert_called_once()
    run.rt.press_key.assert_called_once_with("skip", post_delay=0.45)
    assert run.catches == int(delay < 15)
    assert run.catches + run.unconfirmed == run.attempts == 1
    assert not run._pending_clamps


@pytest.mark.parametrize("kind", ["choice", "waiting", "teardrop"])
def test_dialogue_after_timeout_does_not_dismiss_quest_or_invent_a_catch(run, blank, kind):
    _queue_clamp(run, blank)
    run.rt.sleep(12)
    run._frame()
    run.dialogue.detect.return_value = DialogueHit(kind, "arrow", 1, 1)
    run.rt.ocr.return_value = [OCRHit("第一次来到这里？", (440, 599, 360, 21))]
    assert beach._BeachRun._blocked(run, blank)
    run.rt.press_key.assert_not_called()
    assert run.catches == 0 and run.unconfirmed == 1


def test_visual_blocking_cue_requires_readonly_ocr_confirmation_and_throttles(run, blank, monkeypatch):
    from obsyc.agent.ui_overlays import (
        BLOCKING_MODAL_ROI,
        BLOCKING_PROMPT_ROI,
        FRIENDSHIP_PROMPT_ROI,
        FRIENDSHIP_TITLE_ROI,
        confirm_blocking_popup,
    )

    cue_state = {"value": "好友完成星标"}
    monkeypatch.setattr(beach, "blocking_popup_cue", lambda _frame: cue_state["value"])

    # 1. False positive (e.g. gold-star hat cosmetic): OCR returns empty -> not blocked, zero clicks/keys.
    run.rt.ocr.return_value = []
    assert not beach._BeachRun._blocked(run, blank)
    first_ocr_calls = run.rt.ocr.call_count
    assert first_ocr_calls >= 1
    run.rt.click.assert_not_called()
    run.rt.press_key.assert_not_called()

    # 2. Repeated same visual cue within 1.5s cooldown is throttled without extra OCR.
    assert not beach._BeachRun._blocked(run, blank)
    assert run.rt.ocr.call_count == first_ocr_calls

    # 3. After cooldown expires, a real friendship-completion popup is confirmed as blocking (read-only).
    run.rt.sleep(1.6)
    run.rt.ocr.side_effect = lambda *, roi, frame: (
        [OCRHit("You're now friends!", (420, 150, 440, 40))]
        if roi == FRIENDSHIP_TITLE_ROI
        else [OCRHit("Click anywhere to close", (480, 620, 320, 30))]
        if roi == FRIENDSHIP_PROMPT_ROI
        else []
    )
    assert beach._BeachRun._blocked(run, blank)
    run.rt.click.assert_not_called()
    run.rt.press_key.assert_not_called()

    # 4. Unsafe modal (e.g. purchase/delete buttons) that auto-dismiss would skip must STILL block.
    run.rt.ocr.side_effect = lambda *, roi, frame: (
        [OCRHit("确认购买", (560, 420, 140, 36))]
        if roi in (BLOCKING_MODAL_ROI, BLOCKING_PROMPT_ROI)
        else []
    )
    assert confirm_blocking_popup(run.rt, blank, cue="友邻摘要")
    assert confirm_blocking_popup(run.rt, blank, cue="功能引导按钮")
    cue_state["value"] = "功能引导按钮"
    assert beach._BeachRun._blocked(run, blank)
    run.rt.click.assert_not_called()
    run.rt.press_key.assert_not_called()


def test_only_confirmed_new_catch_dialogue_advances(run, blank):
    run.rt.capture_vertical_scale = 0.9
    run.rt.ocr.side_effect = lambda *, roi, frame: (
        [OCRHit("我第一次捕获了「螯龙虾」！", (440, 599, 360, 21))] if roi[0] == 370 else []
    )
    hit = DialogueHit("teardrop", "arrow", 1, 1)
    run.dialogue.detect.side_effect = lambda *_a, **_kw: None if run.rt.press_key.called else hit
    _queue_clamp(run, blank)
    with pytest.raises(beach._Rescan):
        run._frame()
    assert run.catches == 1 and "螯龙虾" in run.rt.log.call_args.args[0]
    run.rt.press_key.assert_called_once_with("skip", post_delay=0.45)


@pytest.mark.parametrize(
    ("page", "skips"),
    [("matching", 2), ("other", 0), ("choice", 0), ("waiting", 0), ("unrelated", 0), ("none", 0)],
)
def test_catch_toast_before_delayed_showcase(run, blank, page, skips):
    before = blank.copy()
    run.hud.is_tool_visible.return_value = False
    run.hud.is_fishing_rod_equipped.return_value = False
    run.food.is_hud_visible.return_value = False
    gap = False

    def dialogue(*args, **kwargs):
        nonlocal gap
        if beach.task_time.monotonic() < 1.65 or page == "none" or run.rt.press_key.call_count >= 2:
            return None
        if run.rt.press_key.call_count == 1 and not gap:
            gap = True
            return None
        kind = page if page in ("choice", "waiting") else "teardrop"
        return DialogueHit(kind, "arrow", 1, 1)

    def ocr(*, roi, frame):
        if roi == beach.CATCH_TOAST_STACK_ROI and frame is not before:
            return _toast("火焰海胆")
        if roi[0] == 370:
            text = {"other": "抓到了螯龙虾", "unrelated": "今天天气真好"}.get(page, "抓到了，是少见的火焰海胆！")
            return [OCRHit(text, (440, 599, 360, 21))]
        return []

    run.dialogue.detect.side_effect = dialogue
    run.rt.ocr.side_effect = ocr
    _queue_clamp(run, before, 3)
    run.rt.sleep(0.21)
    run._frame()
    assert run.catches == 1 and "火焰海胆" in run.rt.log.call_args.args[0]
    run.rt.sleep(1.5)
    if page == "matching":
        with pytest.raises(beach._Rescan):
            run._frame()
    else:
        run._frame()
    assert run.catches == 1
    assert run.rt.press_key.call_count == skips
    assert beach.task_time.monotonic() < 5.0
    run.detector.detect.assert_not_called()


def test_catch_toast_with_normal_hud_does_not_wait_for_showcase(run, blank):
    before = blank.copy()
    run.hud.is_tool_visible.return_value = True
    run.rt.ocr.side_effect = lambda *, roi, frame: (
        _toast("火焰海胆") if roi == beach.CATCH_TOAST_STACK_ROI and frame is not before else []
    )
    _queue_clamp(run, before, 3)
    run.rt.sleep(0.21)
    run._frame()
    assert run.catches == 1 and "火焰海胆" in run.rt.log.call_args.args[0]
    assert beach.task_time.monotonic() < 1.0
    run.rt.press_key.assert_not_called()


@pytest.mark.parametrize("mode", ["all", "small", "lobster", "langoustine"])
def test_target_scope_applies_to_saved_options_full_frame_and_crop(run, blank, mode):
    run.options = beach._Options.parse({"target_mode": mode})
    boxes = [target(i, x=100 + 65 * i) for i in range(15)]
    run.detector.detect.return_value = boxes
    run.detector.detect_crop.return_value = boxes
    assert run._detect(blank) == boxes[:11]
    assert run.reefs == [boxes[14]]
    assert run._detect_crop(blank, (640, 360), confidence=0.15, locked=boxes[1]) == boxes[:11]


@pytest.mark.parametrize("kind", [None, 11, 12, 13, 14])
def test_yellow_prompt_alone_or_with_excluded_class_never_fires(run, yellow, kind):
    hit = target(kind) if kind is not None else None
    run.detector.detect.return_value = [hit] if hit else []
    run.rt.capture.side_effect = [yellow, TaskStopped("done")]
    run._begin_sneak = Mock(side_effect=AssertionError("excluded classes must never sneak"))
    with pytest.raises(TaskStopped, match="done"):
        run._patrol()
    assert run._approach(hit, yellow, prompt=True) is None
    run.rt.press_key.assert_not_called()
    assert run.acquired == run.taps == run.releases == 0
    assert not any(code == 0 for _, code in run.adapter.events)


def test_options_parse_patrol_direction_and_ignore_fish_keep_spiny_lobster(run, blank):
    assert beach._Options.parse({}).patrol_direction == "auto"
    opts = beach._Options.parse({"patrol_direction": "cw", "max_catches": "50", "confidence": 0.3})
    assert opts.patrol_direction == "cw" and opts.max_catches == 50 and opts.confidence == 0.3
    with pytest.raises(ValueError):
        beach._Options.parse({"patrol_direction": "invalid"})
    run.detector.detect.return_value = [target(i, x=100 + 65 * i) for i in range(15)]
    assert [d.class_id for d in run._detect(blank)] == list(range(11))


def test_patrol_only_ignores_crab_and_yellow_icon_and_keeps_reef_detection(run, yellow):
    run.options = beach._Options.parse({"patrol_only": True, "contour_patrol": False})
    assert not run.options.auto_eat and not run.options.record_harvest
    run._pursue = Mock(side_effect=AssertionError("chase disabled"))
    run._ensure_tongs = Mock(side_effect=AssertionError("do not change tools"))
    run._prompt = Mock(side_effect=AssertionError("do not scan catch prompt"))
    run._status = Mock(side_effect=AssertionError("do not eat"))
    run.detector.detect.return_value = [target(1)]
    dry = _sand_left_seg().mask.copy()
    dry[36:, :190] = SEG_BEACH_SAND
    run.segmenter.segment.return_value = SimpleNamespace(mask=dry)
    run.rt.capture.side_effect = [yellow] * 10 + [TaskStopped("done")]
    with pytest.raises(TaskStopped, match="done"):
        run.run()
    assert run.detector.detect.called and run.taps == run.releases == run.acquired == 0
    assert not run.adapter.buttons and not run.adapter.held
    assert ("down", ord("W")) in run.adapter.events
    run.rt.press_key.assert_not_called()


def test_shoal_entry_and_sand_rejoin_require_three_consecutive_frames():
    state = beach.SandReturn()
    wet = np.full((192, 320), SEG_SHALLOW_SHOAL, dtype=np.uint8)
    dry = np.full_like(wet, SEG_BEACH_SAND)
    mixed = wet.copy()
    mixed[:, :160] = SEG_BEACH_SAND
    for frame in [wet, wet, mixed, wet, None, wet, wet]:
        state.observe(frame)
        assert not state.returning
    for frame in [wet, dry, dry, mixed, wet, dry, None, dry, dry]:
        state.observe(frame)
        assert state.returning
    state.observe(dry)
    assert not state.returning


@pytest.mark.parametrize("direction,step", [("cw", "D"), ("ccw", "A")])
def test_shoal_return_precedes_next_pursuit_and_resumes_same_direction(run, blank, direction, step):
    run.patrol_dir = direction
    wet = np.full((192, 320), SEG_SHALLOW_SHOAL, dtype=np.uint8)
    wet[:, 198:] = SEG_BEACH_SAND
    dry = wet.copy()
    dry[:, 103:] = SEG_BEACH_SAND
    if direction == "ccw":
        wet, dry = wet[:, ::-1], dry[:, ::-1]
    run.sand_return.finish_chase()
    run._detect = Mock(return_value=[target(1)])
    run._pursue = Mock(side_effect=TaskStopped("next"))
    run._need_post_catch_sweep = True
    run.segmenter.segment.side_effect = [SimpleNamespace(mask=m) for m in [wet, wet, wet, dry, dry, dry]]
    with pytest.raises(TaskStopped, match="next"):
        run._patrol()
    assert run.rt.capture.call_count == 6 and run.patrol_dir == direction
    assert ("down", ord(step)) in run.adapter.events
    assert not run._need_post_catch_sweep and not run.sand_return.returning
    run._pursue.assert_called_once()


@pytest.mark.parametrize("direction,sign", [("cw", 1), ("ccw", -1)])
def test_shoal_rejoin_checks_ocean_side_before_taking_another_target(run, blank, camera, direction, sign):
    run.patrol_dir = direction
    run.sand_return.returning = True
    reverse = np.full((192, 320), SEG_BEACH_SAND, dtype=np.uint8)
    reverse[:, 210:] = SEG_SHALLOW_SHOAL
    if direction == "ccw":
        reverse = reverse[:, ::-1]
    toward_water = np.full_like(reverse, SEG_BEACH_SAND)
    toward_water[:120] = SEG_DEEP_OCEAN
    aligned = reverse[:, ::-1]
    run._detect = Mock(return_value=[target(1)])
    run._pursue = Mock(side_effect=TaskStopped("resumed"))
    frames = [reverse] * 3 + [toward_water, aligned]
    run.segmenter.segment.side_effect = [SimpleNamespace(mask=m) for m in frames]
    with pytest.raises(TaskStopped, match="resumed"):
        run._patrol()
    assert run.rt.capture.call_count == 5
    assert [c.args[1] for c in camera.call_args_list] == [
        -sign * round(24 * run._yaw_scale), sign * round(18 * run._yaw_scale),
    ]
    assert not run.adapter.held and run.sand_return.align_turns == 0
    assert run.patrol_dir == direction
    run._pursue.assert_called_once()


@pytest.mark.parametrize("caught", [True, False])
def test_chase_remembers_submerged_feet_after_camera_restore(run, blank, caught):
    wet = np.full((192, 320), SEG_BEACH_SAND, dtype=np.uint8)
    wet[121:139, :] = SEG_SHALLOW_SHOAL  # Above the usual foot strip in the overhead view.
    run.segmenter.segment.return_value = SimpleNamespace(mask=wet)

    def cross_shoal(*args, **kwargs):
        run.chase_dy = 540
        for _ in range(3):
            run._chase_ground(blank)
        return blank if caught else None

    run._approach = Mock(side_effect=cross_shoal)
    run._confirm = _mock_reward(run)
    run._pursue(target(1), blank, resume_patrol=True)
    assert run.chase_dy == 0 and run.sand_return.returning
    assert run.catches == int(caught)
    dry = np.full_like(wet, SEG_BEACH_SAND)
    assert run._return_to_sand(blank, dry, 1.0)
    assert not run._need_post_catch_sweep
    assert run._return_to_sand(blank, dry, 1.1)
    assert not run._return_to_sand(blank, dry, 1.2)


@pytest.mark.parametrize("water", [SEG_SHALLOW_SHOAL, SEG_DEEP_OCEAN])
def test_shoal_return_uses_both_sides_of_cloak_without_counting_water_as_dry(water):
    state = beach.SandReturn(returning=True)
    seg = np.full((192, 320), SEG_BEACH_SAND, dtype=np.uint8)
    seg[130:160, 135:185] = water
    for _ in range(3):
        state.observe(seg)
    assert state.returning
    seg[130:160, 135:185] = SEG_OTHER
    for _ in range(3):
        state.observe(seg)
    assert not state.returning


def test_far_sand_can_guide_short_steps_only_across_a_clear_shoal():
    shelf = np.full((192, 320), SEG_SHALLOW_SHOAL, dtype=np.uint8)
    shelf[24:46, 65:259] = SEG_BEACH_SAND
    shelf[48:66] = SEG_DEEP_OCEAN  # The far surf line must be rechecked as we approach.
    shelf[81:144, 147:173] = SEG_OTHER
    def lane():
        return beach.sand_return_keys(shelf, ocean_mask=None, pier_mask=None, reef_boxes=[], patrol_dir="ccw")
    assert lane() == ("forward",)
    shelf[88:93] = SEG_DEEP_OCEAN
    assert not lane()
    shelf[88:93] = SEG_SHALLOW_SHOAL
    shelf[24:46] = SEG_OTHER
    assert not lane()


@pytest.mark.parametrize("side", ["left", "right"])
def test_far_sand_diagonal_goes_around_deep_corner_only_when_lane_is_clear(side):
    shelf = np.full((192, 320), SEG_SHALLOW_SHOAL, dtype=np.uint8)
    shelf[22:48, 90:280] = SEG_BEACH_SAND
    shelf[80:145, :150] = SEG_DEEP_OCEAN
    if side == "left":
        shelf = shelf[:, ::-1].copy()
    assert beach.sand_return_keys(shelf, ocean_mask=None, pier_mask=None, reef_boxes=[], patrol_dir=None) == (
        "forward", side,
    )
    reef = (725, 350, 920, 515) if side == "right" else (360, 350, 555, 515)
    assert not beach.sand_return_keys(shelf, ocean_mask=None, pier_mask=None, reef_boxes=[reef], patrol_dir=None)


def test_far_sand_on_a_shadowed_beach_guides_a_safe_sidestep_around_a_rock():
    shelf = np.full((192, 320), SEG_SHALLOW_SHOAL, dtype=np.uint8)
    shelf[18:42] = SEG_OTHER
    shelf[86:128, :156] = SEG_DEEP_OCEAN
    frame = np.zeros((192, 320, 3), dtype=np.uint8)
    frame[18:42] = (171, 127, 156)
    masks = dict(ocean_mask=None, pier_mask=None, reef_boxes=[(797, 240, 1050, 345)], patrol_dir="ccw")
    assert not beach.sand_return_keys(shelf, **masks)
    assert beach.sand_return_keys(shelf, frame=frame, **masks) == ("right",)
    shelf[118:150, 205:221] = SEG_DEEP_OCEAN
    assert not beach.sand_return_keys(shelf, frame=frame, **masks)


def test_return_can_step_towards_distant_sand_only_on_a_clear_near_shelf():
    wet = np.full((192, 320), SEG_SHALLOW_SHOAL, dtype=np.uint8)
    wet[40:63] = SEG_BEACH_SAND
    wet[85:100, 120:145] = SEG_DEEP_OCEAN
    wet[100:149, 138:182] = SEG_OTHER
    masks = dict(ocean_mask=None, pier_mask=None, reef_boxes=[], patrol_dir="ccw")
    assert beach.sand_return_keys(wet, **masks) == ("forward",)
    wet[120:124] = SEG_DEEP_OCEAN
    assert not beach.sand_return_keys(wet, **masks)


def test_no_shoal_return_through_deep_water_or_pier():
    wet = np.full((192, 320), SEG_SHALLOW_SHOAL, dtype=np.uint8)
    wet[:, 198:] = SEG_BEACH_SAND
    for obstruction in ("ocean_mask", "pier_mask"):
        masks = {"ocean_mask": None, "pier_mask": None}
        barrier = np.zeros_like(wet)
        barrier[:, 192:193] = 255
        masks[obstruction] = barrier
        assert not beach.sand_return_keys(wet, **masks, reef_boxes=[], patrol_dir="cw")


def test_patrol_locks_sand_edge_direction_without_sprinting(run, blank, camera):
    dry = _sand_left_seg().mask.copy()
    dry[36:, :178] = SEG_BEACH_SAND
    run.segmenter.segment.return_value = SimpleNamespace(mask=dry)
    run.rt.capture.side_effect = [*([blank] * 36), TaskStopped("end")]
    with pytest.raises(TaskStopped, match="end"):
        run._patrol()
    assert run.patrol_dir == "ccw" and run.side == "right"
    assert run.adapter.events[0] == ("down", ord("W"))
    assert run._held("forward")
    assert ("down", beach.VK_LSHIFT) not in run.adapter.events


def test_arrival_envelope_uses_strafe_assist_and_smooth_pd_yaw(run, blank, yellow, camera):
    # A close target slightly right of the feet needs a short strafe, without sprint.
    near_right = target(2, x=730, y=470)
    run.detector.detect.side_effect = [[near_right]]
    run.rt.capture.side_effect = [yellow]
    assert run._approach(near_right, blank, prompt=False) is yellow
    assert ("down", ord("D")) in run.adapter.events
    assert run._move_mode == "walk_chase"
    assert ("down", beach.VK_LSHIFT) not in run.adapter.events


def test_pier_flank_unstick_backs_out_flanks_inland_and_escalates(run, blank, camera):
    run.patrol_dir = "cw"  # sand/ramp is on RIGHT
    run._pier_flank_unstick(blank, attempt=1)
    assert ("down", ord("S")) in run.adapter.events
    assert ("down", ord("D")) in run.adapter.events
    assert camera.call_args_list[-1].args[1] > 0  # re-aim right
    assert run.unsticks == 1
    # Attempt 3 flips to seaward (left) + taps Space jump when inland side is also walled.
    run.adapter.events.clear()
    run._pier_flank_unstick(blank, attempt=3)
    assert ("down", ord("S")) in run.adapter.events
    assert ("down", 32) in run.adapter.events  # VK_SPACE jump
    assert ("down", ord("A")) in run.adapter.events


def test_species_strategy_registry_and_mid_chase_priority_preemption(run, blank, yellow):
    from obsyc.agent.beachcombing.species import get_species_strategy

    assert get_species_strategy(5).name == "langoustine"
    assert get_species_strategy(9).name == "clawed_lobster"
    assert get_species_strategy(1).name == "small_seafood"
    assert get_species_strategy(7).priority_tier < get_species_strategy(5).priority_tier < get_species_strategy(1).priority_tier

    # Switch to the langoustine and hold the tongs before moving on the next frame.
    crab = target(1, x=640, y=180)
    lang = target(5, x=720, y=240)
    run.detector.detect.side_effect = [[crab, lang], [lang]]
    run.rt.capture.side_effect = [blank, yellow]
    assert run._approach(crab, blank, prompt=False) is yellow
    assert_single_release(run)


def test_raised_clawed_lobster_preempts_langoustine_on_first_sighting_without_releasing(run, blank, yellow):
    lang = target(5, y=140)
    clawed = target(9, x=770, y=245)
    states = []

    def capture():
        states.append((run._last_approach_target.class_id, set(run.adapter.held)))
        return blank if len(states) == 1 else yellow

    run.rt.capture.side_effect = capture
    run.detector.detect.side_effect = [[lang, clawed], [lang, clawed]] + [[target(7, x=765, y=255)]] * 3
    assert run._approach(lang, blank) is yellow
    assert states == [(5, set()), (9, set()), (9, set()), (7, set()), (7, set())]
    assert run._last_approach_target.class_id == 7
    assert_single_release(run)


def test_patrol_holds_heading_through_short_dropout_then_moves_onto_sand(run, blank, camera):
    blocked = BeachSegResult(mask=np.full((192, 320), SEG_OTHER, dtype=np.uint8), sand_px=0, shoal_px=0, deep_px=0)
    run.segmenter.segment.side_effect = [blocked, blocked, _sand_left_seg()]
    run.rt.capture.side_effect = [blank, blank, blank, TaskStopped("end")]
    with pytest.raises(TaskStopped, match="end"):
        run._patrol()
    camera.assert_not_called()
    assert run.patrol_dir == "ccw" and run._held("forward") and run._held("left")


def test_progress_requires_real_forward_dy_not_turning(monkeypatch, blank):
    monkeypatch.setattr(beach, "coastal_scene_motion", Mock(return_value=0.1))
    monkeypatch.setattr(beach, "extract_shore_features", Mock(return_value=object()))
    # Pure rotation (angle=20, dy=0) must NOT clear stall!
    monkeypatch.setattr(beach, "match_shore_progress", Mock(return_value=(True, 30, 0.0, 2.0, 20.0)))
    progress = beach._Progress()
    mask = np.zeros(blank.shape[:2], dtype=np.uint8)
    for step in range(8):
        progress.stalled(blank, mask, "right", step * 0.5)
    assert progress.stalled(blank, mask, "right", 4.5)


def test_shore_step_steps_toward_beach_sand_side(run):
    seg = _sand_left_seg().mask
    run.patrol_dir = "ccw"
    assert run._shore_step(seg)
    assert run.adapter.events == [("down", ord("A")), ("up", ord("A"))]
    run.patrol_dir = "cw"
    assert run._shore_step(seg[:, ::-1].copy())
    assert run.adapter.events[-2:] == [("down", ord("D")), ("up", ord("D"))]


def test_seg_blocked_ahead_ignores_avatar_body_and_blocks_only_deep_ocean():
    m = np.full((192, 320), SEG_SHALLOW_SHOAL, dtype=np.uint8)
    # Avatar body occupying y=45%..75%, x=42%..58% as SEG_OTHER must NEVER block chase!
    m[86:145, 134:186] = SEG_OTHER
    assert not beach._seg_blocked_ahead(m)
    # Real deep ocean ahead of the player's head (y=20%..44%) DOES block chase.
    m[38:84, 134:186] = SEG_DEEP_OCEAN
    assert beach._seg_blocked_ahead(m)


def test_initial_look_turns_seaward_and_yaw_scale_never_drifts_on_moving_crab(run, blank, yellow, camera):
    run.patrol_dir = "ccw"
    run._initial_look()
    assert camera.call_args_list[-1].args[1] > 0  # ccw sea is on RIGHT (+dx)
    run.patrol_dir = "cw"
    run._initial_look()
    assert camera.call_args_list[-1].args[1] < 0  # cw sea is on LEFT (-dx)

    # Even when a fast crab runs sideways during a turn, _yaw_scale stays rock-solid (no 14 px/deg inflation!).
    t0 = target(2, x=1160, y=330)
    t1 = target(2, x=760, y=330)
    run.detector.detect.side_effect = [[t1]]
    run.rt.capture.side_effect = [yellow]
    assert run._approach(t0, blank, prompt=False) is yellow
    assert run._yaw_scale == 8.0
    # Chase yaw steps are decisive for far-side targets yet bounded (<= 45 deg * 8 = 360px).
    chase_yaws = [abs(c.args[1]) for c in camera.call_args_list[2:]]
    assert chase_yaws and max(chase_yaws) >= 120 and all(y <= 360 for y in chase_yaws)


@pytest.mark.parametrize("scenario", ["shrimp", "crab", "changed", "far", "two", "snow", "lobster", "pier", "occluded"])
def test_clamp_relocks_only_the_nearby_runner_without_waiting(run, blank, scenario):
    kind = 1 if scenario == "crab" else 5 if scenario == "lobster" else 0
    run.options = replace(run.options, continuous_patrol=True, contour_patrol=True)
    run._last_approach_target = target(kind, 569, 428)
    run.taps = 1
    run._segment = Mock()
    pier = np.ones((720, 1280), dtype=np.uint8) * 255 if scenario == "pier" else None
    run._coastal_masks = Mock(return_value=pier)
    fresh = blank.copy()
    if scenario == "snow":
        fresh[145:520, 420:860] = (217, 238, 245)
    run.rt.capture.return_value = fresh
    hit = replace(target(2 if scenario == "changed" else kind, 300 if scenario == "far" else 444, 381), confidence=.19)
    boxes = [hit, target(kind, 700, 411)] if scenario == "two" else [hit]
    run.detector.detect.side_effect = ([[]] if scenario == "occluded" else []) + [boxes, boxes]
    retry = run._confirm(blank, allow_rechase=True)
    if scenario in ("shrimp", "crab", "occluded"):
        assert retry is not None and retry[0] is hit and retry[1] is fresh
        assert run.rt.capture.call_count == (2 if scenario == "occluded" else 1)
        assert run.detector.detect.call_args.kwargs["confidence"] == pytest.approx(0.18)
    else:
        assert retry is None
    assert beach.task_time.monotonic() == 0 and run.catches == run.unconfirmed == 0
    run.rt.ocr.assert_not_called()
    run.rt.press_key.assert_not_called()


@pytest.mark.parametrize("side,x", [("right", 802), ("left", 478)])
@pytest.mark.parametrize("case", ["ready", "gone", "blocked", "unsafe", "multiple", "stale", "facing", "changed"])
def test_side_urchin_uses_one_guarded_step_and_rechecks_icon(run, blank, side, x, case):
    run.options = replace(run.options, continuous_patrol=True, contour_patrol=True)
    run._last_approach_target = target(3, x, 508)
    run._search_lane_clear = Mock(return_value=case != "unsafe")
    cue = _with_tool_icon(blank, x=x - 25, y=400)
    if case == "multiple":
        cue = _with_tool_icon(cue, x=620, y=280)
    stable = blank if case == "stale" else cue.copy()
    after = blank if case == "gone" else cue.copy()
    if case == "changed":
        after = _with_tool_icon(blank, x=1280 - x - 25, y=400)
    run.rt.capture.side_effect = [stable, after]
    run._blocked = Mock(side_effect=lambda f: case == "blocked" and f is after)
    if case == "facing":
        run._walk(side)
    else:
        run._walk("forward", side)
    result = run._catch(cue, clawed=False)
    code = run.adapter.bindings.get(side).code
    stepped = case in ("ready", "gone", "blocked", "changed")
    assert run.adapter.events.count(("down", code)) == 1 + int(stepped)
    assert not run.adapter.held and not run.adapter.buttons
    assert run.attempts == int(case in ("ready", "unsafe", "multiple", "facing"))
    if case == "ready":
        assert result is after
    if not run.attempts:
        assert result is None
        run.rt.press_key.assert_not_called()


@pytest.mark.parametrize("side,sign", [("right", 1), ("left", -1)])
def test_urchin_icon_drift_after_running_past_target(run, blank, side, sign):
    run.options = replace(run.options, continuous_patrol=True, contour_patrol=True)
    run._last_approach_target = target(3, 640 + sign * 66, 483)
    run._search_lane_clear = Mock(return_value=True)
    cue = _with_tool_icon(blank, x=640 + sign * 140 - 25, y=372)
    fresh = cue.copy()
    after = _with_tool_icon(blank, x=640 + sign * 90 - 25, y=372)
    run.rt.capture.side_effect = [fresh, after]
    run._walk("forward")
    assert run._catch(cue, clawed=False) is after
    assert run.adapter.events.count(("down", run.adapter.bindings.get(side).code)) == 1
    assert not run.adapter.held and run.attempts == 1


@pytest.mark.parametrize("kind,x", [(0, 802), (1, 802), (2, 802), (3, 704), (4, 802)])
def test_other_taps_and_front_urchins_do_not_step(run, blank, kind, x):
    run.options = replace(run.options, continuous_patrol=True, contour_patrol=True)
    run._last_approach_target = target(kind, x, 498)
    cue = _with_tool_icon(blank, x=x - 25, y=400)
    run._walk("forward")
    assert run._catch(cue, clawed=False) is cue
    run.rt.capture.assert_not_called()
    assert len(run.adapter.events) == 2 and not run.adapter.held and run.taps == 1


@pytest.mark.parametrize("case", ["crab", "shrimp", "blocked", "changed", "vanished", "already_back"])
def test_continuous_runner_faces_a_verified_rear_cue_before_tapping(run, blank, case):
    run.options = replace(run.options, contour_patrol=True, continuous_patrol=True)
    shrimp = case == "shrimp"
    run._last_approach_target = target(0, 571, 634) if shrimp else target(1, 545, 485)
    run._search_lane_clear = Mock(return_value=case != "blocked")
    cue = _with_tool_icon(blank, x=577 if shrimp else 613, y=397 if shrimp else 380)
    check = _with_tool_icon(blank, x=850, y=380) if case == "changed" else cue.copy()
    after = blank if case == "vanished" else cue.copy()
    run.rt.capture.side_effect = [check, after]
    run._walk(*(("backward",) if case == "already_back" else ("left",) if shrimp else ("forward", "left")))
    result = run._catch(cue, clawed=False)
    code = run.adapter.bindings.get("backward").code
    assert run.adapter.events.count(("down", code)) == int(case in ("crab", "shrimp", "vanished", "already_back"))
    assert not run.adapter.held and not run.adapter.buttons
    if case == "already_back":
        run._search_lane_clear.assert_not_called()
        assert result is cue
    elif case in ("crab", "shrimp"):
        assert result is after
        run._search_lane_clear.assert_called_once_with(cue, ("backward",))
    else:
        assert result is None
    assert run.attempts == int(result is not None)


def test_pursue_immediately_rechases_when_clamp_misses_nearby_crab(run, blank, yellow):
    crab = target(1, x=680, y=380)
    run.options = replace(run.options, max_catches=10)
    run.detector.detect.side_effect = lambda frame, confidence=0.25: [crab] if run.taps < 2 else []
    run.rt.capture.side_effect = [blank, yellow] + [blank] * 6
    run.rt.ocr.side_effect = lambda *, roi, frame: (
        _toast("获得了青蟹") if run.taps >= 2 and frame is blank and roi == beach.CATCH_TOAST_STACK_ROI else []
    )
    run._pursue(crab, yellow, prompt=True)
    assert run.taps == 2 and beach.task_time.monotonic() < 0.45
    assert run.catches == run.unconfirmed == 0
    run.rt.sleep(.30)
    run._frame()
    assert run.catches == 1 and run.unconfirmed == 0
    run.rt.sleep(beach._CONFIRM_TIMEOUT)
    run._frame()
    assert run.attempts == 2 and run.unconfirmed == 1
    messages = [c.args[0] for c in run.rt.log.call_args_list if "出钳" in c.args[0] and not c.kwargs.get("detail")]
    assert len(messages) == 2
    assert "第 2 次出钳" in messages[0] and "青蟹" in messages[0]
    assert "第 1 次出钳未确认收获" in messages[1]


def test_two_slow_post_clamp_detection_frames_do_not_wait_for_empty_ocr(run, blank):
    run.rt.capture.side_effect = lambda: run.rt.sleep(.42) or blank
    run.taps = 1
    run._last_approach_target = target(1)
    assert run._confirm(blank, allow_rechase=True) is None
    assert run.detector.detect.call_count == 2
    run.rt.ocr.assert_not_called()
    run._frame()
    assert run.rt.ocr.called


def test_post_clamp_camera_shift_relocks_one_runner_but_not_two(run, blank):
    moved = target(1, 628, 338)
    run.detector.detect.return_value = [moved]
    run._last_approach_target = target(1, 849, 604)
    run.taps = 1
    retry = run._confirm(blank, allow_rechase=True)
    assert retry is not None and retry[0] is moved
    run.detector.detect.return_value = [moved, target(1, 860, 411)]
    run._last_approach_target = target(1, 849, 604)
    run.taps = 2
    assert run._confirm(blank, allow_rechase=True) is None
    assert run.catches == run.unconfirmed == 0


def test_old_prompt_does_not_immediately_double_tap_after_clamp(run, yellow):
    crab = target(1, 680, 380)
    run.detector.detect.return_value = [crab]
    run.rt.capture.side_effect = [yellow, yellow, TaskStopped("end of clip")]
    with pytest.raises(TaskStopped, match="end of clip"):
        run._pursue(crab, yellow, prompt=True)
    assert run.taps == 1 and run.acquired == 2
    assert run.catches == run.unconfirmed == 0 and not run.adapter.held


def test_delayed_toast_during_patrol_triggers_one_sweep(run, blank, yellow):
    run.options = replace(run.options, contour_patrol=True, patrol_direction="ccw")
    _queue_clamp(run, yellow, 1)
    run.rt.ocr.side_effect = lambda *, roi, frame: (
        _toast("获得了青蟹") if frame is blank and roi == beach.CATCH_TOAST_STACK_ROI else []
    )
    def follow(tracker, clock):
        if run.catches:
            raise TaskStopped("loop complete")
        run.rt.sleep(.32)
        run._frame()
        return None
    run._follow_contour = follow
    run._contour_view = Mock()
    run._sweep_level = Mock(return_value=False)
    with pytest.raises(TaskStopped, match="loop complete"):
        run._contour_patrol()
    run._sweep_level.assert_called_once()
    assert run.catches == 1 and not run._need_post_catch_sweep


def test_late_toast_during_rechase_stops_without_a_second_click(run, blank, yellow):
    crab = target(1, 680, 380)
    run.detector.detect.return_value = [crab]
    def capture():
        if run.rt.capture.call_count == 2:
            assert run.acquired == 2 and beach.task_time.monotonic() < .45
            run.rt.sleep(.3)
        assert run.rt.capture.call_count <= 2
        return blank
    run.rt.capture.side_effect = capture
    run.rt.ocr.side_effect = lambda *, roi, frame: (
        _toast("获得了青蟹") if frame is blank and roi == beach.CATCH_TOAST_STACK_ROI else []
    )
    run._pursue(crab, yellow, prompt=True)
    assert run.catches == run.attempts == 1 and run.unconfirmed == 0 and run._need_post_catch_sweep
    assert not run.adapter.buttons and not run.adapter.held and not run._pending_clamps


def test_late_toast_does_not_cancel_another_chase_or_count_twice(run, blank, yellow):
    _queue_clamp(run, yellow, 1)
    run._last_approach_target = target(0)
    run.rt.ocr.side_effect = lambda *, roi, frame: (
        _toast("获得了青蟹") if frame is blank and roi == beach.CATCH_TOAST_STACK_ROI else []
    )
    with run._recovery():
        run.rt.sleep(.4)
        run._frame()
        assert run.catches == 1
        _queue_clamp(run, blank, 0)
        run.rt.sleep(.4)
        run._frame()
        assert run.catches == 1 and len(run._pending_clamps) == 1
    assert run.attempts == 2 and run.unconfirmed == 0


def test_catch_releases_held_lmb_when_class9_flickers_to_langoustine(run, blank, yellow):
    # Regression (Round 17): holding MouseLeft from a transient class 9 (clawed_raised) detection
    # and then catching a class 5 (langoustine) on yellow prompt MUST release LMB instead of crashing!
    run._set("primary_action", True)
    assert run._held("primary_action")
    out = run._catch(yellow, clawed=False)
    assert out is yellow
    assert not run._held("primary_action")
    assert run.releases == 1 and run.taps == 0


def test_clawed_lobster_never_abandoned_to_distant_crab_on_brief_occlusion(run, blank, yellow):
    # While approaching a clawed lobster (9/7), brief occlusion with a distant crab (1) on screen must NOT
    # switch to the lower-priority crab. Only release the tongs after seeing the lobster again.
    distant_crab = target(1, x=450, y=120)
    run.rt.capture.side_effect = [blank] * 4 + [yellow] * 4
    run.detector.detect.side_effect = [[distant_crab]] * 4 + [[target(7, x=524, y=321)]] * 4
    assert run._approach(target(9, x=524, y=321), blank) is yellow
    assert_single_release(run)
    assert not run._held("primary_action")


@pytest.mark.parametrize("mode", ["all", "lobster"])
def test_clawed_lobster_warning_misread_as_langoustine_keeps_lock_and_freezes(run, blank, yellow, camera, mode):
    run.options = beach._Options(target_mode=mode)
    states = []

    def capture():
        states.append((run._last_approach_target.class_id, set(run.adapter.held), camera.call_count))
        return blank if len(states) == 1 else yellow

    run.rt.capture.side_effect = capture
    run.detector.detect.side_effect = [
        [target(9, x=625, y=252)],
        *([[target(6, x=621, y=252)]] * 14),
        [target(9, x=620, y=255)],
        *([[target(8, x=621, y=256)]] * 3),
    ]
    assert run._approach(target(7, x=630, y=250), blank) is yellow
    assert len(states) == 19 and run.missed == 0
    assert all(kind == 9 and not held for kind, held, _ in states[1:17])
    assert all(not held for _, held, _ in states[17:])
    assert all(c.args[1] == 0 and 0 < c.args[2] <= beach._SNEAK_PITCH_STEP for c in camera.call_args_list)
    assert sum(c.args[2] for c in camera.call_args_list) <= 540
    assert run._last_approach_target.class_id == 8
    assert_single_release(run)


def test_overlapping_langoustine_warning_vetoes_clawed_lobster_motion_only_at_same_location(run, blank, yellow):
    clawed = target(7)
    conflict = target(6, x=645)
    assert run._filter_detections([clawed, target(6, x=720)], blank)[0] == clawed
    chosen = beach.select_priority_target(run._filter_detections([clawed, conflict], blank))
    assert chosen.class_id == 7 and chosen.warning_class_id == 6
    run.rt.capture.return_value = yellow
    run.detector.detect.return_value = [clawed]
    assert run._approach(chosen, yellow) is yellow
    assert run.rt.capture.call_count == 1
    assert_single_release(run)


@pytest.mark.parametrize("missing", [1, 2, 3])
def test_occluded_lobster_uses_the_exact_resident_tongs_prompt(run, blank, camera, missing):
    from obsyc.agent.tongs_vision import TongsVision, extract_yellow_catch_candidates

    # The full resident-assist region includes the upper right of the avatar beyond the fast crop.
    icon = _with_tool_icon(blank, x=865, y=175)
    cands = extract_yellow_catch_candidates(icon)
    assert TongsVision().detect(icon, candidates=cands) is not None
    assert not run._prompt(icon, fast=True)
    run.rt.capture.side_effect = [blank] * (missing - 1) + [icon]
    run.detector.detect.return_value = []
    assert run._approach(target(7, y=415), blank) is icon
    assert run.missed == missing
    assert all(c.args[1] == 0 and c.args[2] == beach._SNEAK_PITCH_STEP for c in camera.call_args_list)
    assert camera.call_count == missing
    assert_single_release(run)


@pytest.mark.parametrize("case", ["bug", "gold", "rival", "warning", "late", "far"])
def test_missing_box_never_releases_for_an_unrelated_or_unsafe_prompt(run, blank, yellow, case):
    wrong = yellow
    if case == "bug":
        wrong = _with_tool_icon(blank, "bug_catch_icon.png")
    elif case == "gold":
        wrong = blank.copy()
        cv2.circle(wrong, (648, 302), 20, (30, 205, 250), -1)
    run.rt.capture.side_effect = [blank] * (3 if case == "late" else 0) + [wrong, TaskStopped("end")]
    run.detector.detect.return_value = [target(1, y=415)] if case == "rival" else []
    with pytest.raises(TaskStopped, match="end"):
        run._pursue(target(9 if case == "warning" else 7, y=175 if case == "far" else 415), blank)
    assert not run.releases and not run.taps and not run.catches
    assert ("up", 0) not in run.adapter.events
    assert not run.adapter.buttons
    run.rt.press_key.assert_not_called()


def test_lobster_pitch_progresses_from_first_sighting_and_restores_after_clamp(run, blank, yellow, camera):
    observed = []
    positions = [195, 220, 240, 260, 280, 300, 325, 350, 375, 395, 415]
    run.detector.detect.side_effect = [[target(7, y=y)] for y in positions]

    def capture():
        assert run._held("primary_action")
        observed.append(run.chase_dy)
        return yellow if len(observed) == len(positions) else blank

    run.rt.capture.side_effect = capture
    run._confirm = _mock_reward(run)
    run._pursue(target(7, y=180), blank)
    assert 0 < observed[0] <= beach._SNEAK_PITCH_STEP
    assert all(0 <= b - a <= beach._SNEAK_PITCH_STEP for a, b in zip(observed, observed[1:]))
    assert observed[-1] == 540 and len(set(observed)) >= 9
    assert sum(c.args[2] for c in camera.call_args_list) == 0 and run.chase_dy == 0
    assert_single_release(run)


@pytest.mark.parametrize("kind", [5, 7])
@pytest.mark.parametrize("direction", [-1, 1])
def test_sneak_turn_stops_walking_before_yaw(run, blank, yellow, camera, kind, direction):
    off_axis = target(kind, x=640 + direction * 120, y=410)
    held_during_turn = []

    def rotate(controller, dx, dy, **kwargs):
        if dx:
            held_during_turn.append(set(run.adapter.held))
            assert run._held("primary_action")
        return True

    camera.side_effect = rotate
    run.rt.capture.side_effect = [blank, blank, yellow]
    run.detector.detect.return_value = [off_axis]
    assert run._approach(off_axis, blank) is yellow
    assert held_during_turn and not any(held_during_turn)
    assert_single_release(run)


@pytest.mark.parametrize("kind", [5, 7])
def test_lobster_sweep_reacquisition_faces_original_heading_and_rechecks_prompt(run, blank, yellow, kind):
    original = target(kind, y=410)
    shifted = target(kind, x=640 + beach.project_oblique_shift(10, 0)[0], y=410)
    # Right look during a loss. The first yellow icon vanishes after we face the original line.
    run.detector.detect.side_effect = [[original]] * 8 + [[]] * 4 + [[shifted], [original], [original]]
    run.rt.capture.side_effect = [blank] * 12 + [yellow, blank, yellow]
    assert run._approach(original, blank) is yellow
    assert run.rt.capture.call_count == 15
    assert abs(run.heading.total_yaw_deg) < 0.1
    assert run.adapter.events[-3:] == [("down", ord("W")), ("up", ord("W")), ("up", 0)]
    assert_single_release(run)


@pytest.mark.parametrize("x,side", [(640, "A"), (630, "D")])
def test_sideways_peek_cannot_release_until_facing_forward_again(run, blank, yellow, x, side):
    lobster = target(7, x=x, y=410)
    run.detector.detect.side_effect = [[lobster]] * 8 + [[], []] + [[lobster]] * 2
    run.rt.capture.side_effect = [blank] * 10 + [yellow, yellow]
    assert run._approach(lobster, blank) is yellow
    assert run.rt.capture.call_count == 12
    assert run.adapter.events[-5:] == [
        ("down", ord(side)), ("up", ord(side)), ("down", ord("W")), ("up", ord("W")), ("up", 0),
    ]
    assert_single_release(run)


def test_patrol_has_no_inactivity_timeout_after_three_minutes(run, blank):
    run.rt.sleep(600.0)
    assert run._frame() is blank
    run._ensure_tongs = Mock(return_value=True)
    run._level = Mock()
    run._patrol = Mock(side_effect=TaskStopped("still patrolling"))
    with pytest.raises(TaskStopped, match="still patrolling"):
        run.run()
    run._patrol.assert_called_once()


@pytest.mark.parametrize("kind", [1, 6, 9])
def test_visible_target_has_no_time_limit_and_stop_releases_controls(run, blank, kind):
    obj = target(kind, y=370)
    run.detector.detect.return_value = [obj]

    def capture():
        if run.rt.capture.call_count == 8:
            raise TaskStopped("manual stop")
        run.rt.sleep(30.0)
        return blank

    run.rt.capture.side_effect = capture
    with pytest.raises(TaskStopped, match="manual stop"):
        run._pursue(obj, blank)
    assert run.rt.capture.call_count == 8
    assert not run.adapter.held and not run.adapter.buttons
    assert run.catches == run.taps == run.releases == 0
    assert run._skipped_target is None


def test_locked_lobster_holds_during_overlay_until_user_stops(run, blank):
    guard = target(9, y=380)
    run.detector.detect.return_value = [guard]
    run._blocked.side_effect = lambda frame: run.rt.capture.call_count >= 3

    def capture():
        if run.rt.capture.call_count == 8:
            assert run._held("primary_action") and not run.adapter.held
            raise TaskStopped("manual stop")
        run.rt.sleep(30.0)
        return blank

    run.rt.capture.side_effect = capture
    with pytest.raises(TaskStopped, match="manual stop"):
        run._pursue(guard, blank)
    assert run.rt.capture.call_count == 8
    assert not run.adapter.buttons and not run.adapter.held
    assert run.adapter.events.count(("cleanup", 0)) == 1


@pytest.mark.parametrize("occlusion_secs", [90.0, 240.0])
def test_locked_lobster_holds_through_occlusion_and_peeks_at_full_pitch(run, blank, yellow, occlusion_secs):
    lobster = target(7, y=410)
    run.detector.detect.side_effect = [[lobster]] * 8 + [[]] * 42 + [[target(8, x=752, y=404)]] * 2
    run._confirm = _mock_reward(run)
    sleep = run.rt.sleep.side_effect
    steps = []

    def elapsed(seconds):
        if seconds == beach._SNEAK_SIDE_STEP_S:
            assert run.chase_dy == 540 and run._held("primary_action")
            assert run.adapter.held in ({ord("A")}, {ord("D")})
            steps.append(next(iter(run.adapter.held)))
        sleep(seconds)

    def capture():
        assert run._held("primary_action") and not run.releases
        if run.rt.capture.call_count == 40:
            sleep(occlusion_secs)
        return yellow if run.rt.capture.call_count >= 51 else blank

    run.rt.sleep.side_effect = elapsed
    run.rt.capture.side_effect = capture
    run._pursue(lobster, blank)
    assert run.missed == 42 and run.catches == 1
    assert steps[:4] == [ord("A"), ord("A"), ord("D"), ord("D")]
    offset = 0
    extremes = []
    for key in steps:
        offset += 1 if key == ord("D") else -1
        assert abs(offset) * beach._SNEAK_SIDE_STEP_S <= 0.48
        if not offset:
            continue
        if not extremes or offset * extremes[-1] < 0:
            extremes.append(offset)
        elif abs(offset) > abs(extremes[-1]):
            extremes[-1] = offset
    assert [v * beach._SNEAK_SIDE_STEP_S for v in extremes[:3]] == pytest.approx([-0.24, 0.36, -0.48])
    assert_single_release(run)


@pytest.mark.parametrize(("x", "y"), [(671, 308), (859, 265)])
def test_raised_claws_allow_lateral_search_but_no_forward_surge_on_side_flicker(run, blank, yellow, x, y):
    raised, side = target(9, x=x, y=y), target(7, x=x, y=y)
    run.detector.detect.side_effect = [[raised]] * 9 + [[]] * 32 + [[side]] * 2 + [[raised], [side], [], [side]] + [[side]] * 4
    run.rt.capture.side_effect = [blank] * 41 + [yellow] * 10
    assert run._approach(raised, blank) is yellow
    assert run.rt.capture.call_count == 50
    assert [key for action, key in run.adapter.events if action == "down" and key in (ord("A"), ord("D"))]
    assert run.adapter.events.count(("down", ord("W"))) == 1  # face forward, then recheck
    assert not run.adapter.held
    assert_single_release(run)


@pytest.mark.parametrize("raised_in_crop", [True, False])
def test_side_pose_cannot_override_same_frame_raised_claws(run, yellow, raised_in_crop):
    raised, side = target(9), target(7)
    run.detector.detect.side_effect = lambda *a, **kw: [side if raised_in_crop or run.rt.capture.call_count > 4 else raised]
    run.detector.detect_crop.side_effect = lambda *a, **kw: [
        raised if raised_in_crop and run.rt.capture.call_count <= 4 else side
    ]
    run.rt.capture.return_value = yellow
    assert run._approach(raised, yellow) is yellow
    assert run.rt.capture.call_count == 7
    assert run.adapter.events == [("down", 0), ("up", 0)]
    assert_single_release(run)


@pytest.mark.parametrize("initial", [8, 9])
@pytest.mark.parametrize("pose", [7, 8, 9])
def test_frontal_lobster_never_resumes_free_walking_after_peeking(run, blank, initial, pose):
    state = beach._ChaseState(target(initial, 640, 300))
    run._begin_sneak(blank)
    run._plan_chase(state, prompt=False)
    state.course.sidestepped = True
    state.course.sweep_dx = 80
    run._search_lane_clear = Mock(return_value=True)
    state.current = target(pose, 640, 300)
    for _ in range(6):
        plan = run._plan_chase(state, prompt=False)
        assert run._apply_chase_plan(blank, state, plan, prompt=False) == "continue"
        assert state.lock.front_seen and run._held("primary_action")
        assert not run.adapter.held
        run.rt.sleep(.3)
    assert state.course.sweep_dx == 0
    assert ("down", ord("W")) not in run.adapter.events
    run.rt.sleep(3.0)
    plan = run._plan_chase(state, prompt=False)
    run._apply_chase_plan(blank, state, plan, prompt=False)
    assert run.adapter.events[-2:] == [("down", ord("W")), ("up", ord("W"))]
    assert not state.course.sidestepped and run._held("primary_action")
    assert not beach._ChaseState(target(7)).lock.front_seen


def test_lost_clawed_search_finishes_even_with_intermittent_glimpses(run, blank, yellow, camera):
    lobster = target(7, y=410)
    run.detector.detect.side_effect = [[lobster]] * 8 + [[]] * 72 + ([[lobster]] + [[]] * 15) * 3 + [[lobster]] * 2
    run.rt.capture.side_effect = [blank] * 128 + [yellow] * 2
    run._prompt = Mock(side_effect=lambda frame, **kw: frame is yellow)
    assert run._approach(lobster, blank) is yellow
    sides = [key for action, key in run.adapter.events if action == "down" and key in (ord("A"), ord("D"))]
    # Three increasingly wide out-and-back passes. A single glimpse cannot restart them.
    assert len(sides) == 2 * (2 + 3 + 4)
    assert sides.count(ord("A")) == sides.count(ord("D"))
    turns = [call.args[1] for call in camera.call_args_list if call.args[1]]
    assert len(turns) == 8 and sum(turns) == 0
    assert_single_release(run)


@pytest.mark.parametrize("sightings", [1, 5])
def test_raised_lobster_flicker_cannot_restart_search_turns(run, blank, camera, sightings):
    raised = target(9, y=410)
    run.detector.detect.side_effect = [[raised]] * (sightings - 1) + ([[]] * 13 + [[raised]]) * 5
    run.rt.capture.side_effect = [blank] * (sightings - 1 + 70) + [TaskStopped("end of flicker")]
    run._prompt = Mock(return_value=False)
    with pytest.raises(TaskStopped, match="end of flicker"):
        run._approach(raised, blank)
    turns = [call.args[1] for call in camera.call_args_list if call.args[1]]
    assert len(turns) == 8 and sum(turns) == 0
    assert not run.adapter.held and run._held("primary_action")
    assert not any(k in (ord("W"), ord("S")) for _, k in run.adapter.events)
    assert any(k in (ord("A"), ord("D")) for _, k in run.adapter.events) == (sightings == 5)


@pytest.mark.parametrize("pose, blocked", [(9, False), (8, False), (9, True)])
def test_disappeared_lobster_ends_search_and_releases_inputs_without_claiming_catch(run, blank, pose, blocked):
    lobster = target(pose, y=410)
    run.chase_dy = 540
    run._prompt = Mock(return_value=False)
    run.detector.detect.side_effect = lambda *a, **kw: [lobster] if run.rt.capture.call_count <= 6 else []
    run.rt.capture.side_effect = [blank] * 160 + [TaskStopped("stale lobster lock")]
    if blocked:
        run._peek_around_lobster = Mock(return_value=False)
    run._pursue(lobster, blank)
    assert run.missed == (120 if blocked else 84)
    assert not run.adapter.held and not run.adapter.buttons
    assert run.catches == run.taps == run.releases == 0
    if not blocked:
        sides = [k for action, k in run.adapter.events if action == "down" and k in (ord("A"), ord("D"))]
        assert sides.count(ord("A")) == sides.count(ord("D")) == 9


@pytest.mark.parametrize("signal", ["yellow", "crop", "full"])
def test_signal_on_final_empty_frame_keeps_lobster_lock(run, blank, yellow, signal):
    raised = target(9, y=410)
    run.chase_dy = 540
    run._prompt = Mock(side_effect=lambda frame, **kw: frame is yellow)
    run.rt.capture.side_effect = [blank] * 89 + [yellow if signal == "yellow" else blank] + [blank] * 20 + [
        TaskStopped("still searching"),
    ]
    run.detector.detect.side_effect = lambda *a, **kw: [raised] if (
        run.rt.capture.call_count <= 6 or (signal == "full" and run.rt.capture.call_count == 90)
    ) else []
    run.detector.detect_crop.side_effect = lambda *a, **kw: [raised] if (
        signal == "crop" and run.rt.capture.call_count == 90
    ) else []
    with pytest.raises(TaskStopped, match="still searching"):
        run._approach(raised, blank)
    assert run._held("primary_action") and not run.releases


def test_lost_clawed_stops_walking_but_can_recover_from_local_view(run, blank, yellow):
    lobster = target(8, y=410)
    run.detector.detect.side_effect = [[lobster]] * 8 + [[]] * 100
    run._prompt = Mock(side_effect=lambda frame, **kw: frame is yellow)
    run.detector.detect_crop.side_effect = lambda *a, **kw: [lobster] if run.rt.capture.call_count >= 80 else []
    stopped_at = None

    def capture():
        nonlocal stopped_at
        tick = run.rt.capture.call_count
        assert run._held("primary_action")
        if tick == 60:
            stopped_at = len(run.adapter.events)
        if 60 <= tick <= 80:
            assert len(run.adapter.events) == stopped_at and not run.adapter.held
        if tick > 90:
            pytest.fail("lost clawed lobster never rechecked the local view")
        return yellow if tick >= 80 else blank

    run.rt.capture.side_effect = capture
    assert run._approach(lobster, blank) is yellow
    assert_single_release(run)


def test_short_glimpse_during_lateral_search_preserves_the_return_path(run, blank, yellow):
    lobster = target(7, y=415)
    run.detector.detect.side_effect = [[lobster]] * 8 + [[], [], [lobster], [], [], [lobster], [lobster]]
    run.rt.capture.side_effect = [blank] * 13 + [yellow] * 2
    assert run._approach(lobster, blank) is yellow
    sides = [code for event, code in run.adapter.events if event == "down" and code in (ord("A"), ord("D"))]
    assert sides == [ord("A"), ord("D")]
    assert_single_release(run)


def test_returning_warning_interrupts_first_wide_peek_immediately(run, blank, yellow):
    lobster = target(7, y=415)
    run.detector.detect.side_effect = [[lobster]] * 8 + [[], []] + [[target(9, y=400)]] * 3 + [[lobster]] * 4
    run.rt.capture.side_effect = [blank] * 13 + [yellow] * 4
    assert run._approach(lobster, blank) is yellow
    assert run.adapter.events.count(("down", ord("A"))) == 1
    assert ("down", ord("D")) not in run.adapter.events
    assert_single_release(run)


def test_locked_lobster_requires_persistent_uncontested_icon_after_long_occlusion(run, blank, yellow):
    lobster = target(8, y=420)
    # One flash, a rival's icon, two cues to realign, then two new cues after the step.
    run.detector.detect.side_effect = [[lobster]] * 2 + [[]] * 30 + [[], [target(1, y=405)]] + [[]] * 4
    run.rt.capture.side_effect = [blank] * 32 + [yellow] * 6
    assert run._approach(lobster, blank) is yellow
    assert run.rt.capture.call_count == 38
    assert_single_release(run)


def test_locked_warning_and_temporary_overlay_never_release_or_walk(run, blank, yellow):
    raised = target(9, y=380)
    run._blocked.side_effect = [False, False, True, True] + [False] * 39
    run.rt.capture.return_value = yellow
    run.detector.detect.side_effect = [[raised]] * 2 + [[]] * 35 + [[raised]] + [[target(7, y=390)]] * 3
    assert run._approach(raised, blank) is yellow
    assert run.rt.capture.call_count == 43
    assert run.adapter.events == [("down", 0), ("up", 0)]
    assert_single_release(run)


def test_frontal_lobster_does_not_attempt_normal_approach_after_lowering(run, blank, yellow, monkeypatch):
    guard = target(9, y=180)
    monkeypatch.setattr(beach, "path_hits_deep_ocean", Mock(return_value=True))
    run.rt.capture.side_effect = [blank] * 7 + [yellow]
    run.detector.detect.side_effect = [[guard], [guard]] + [[target(8, y=180)]] * 5 + [[target(7, y=225)]]
    assert run._approach(guard, blank) is yellow
    assert not beach.path_hits_deep_ocean.called  # no normal approach after a frontal warning
    assert run.adapter.events == [("down", 0), ("up", 0)]
    assert_single_release(run)


@pytest.mark.parametrize("blocked_side", ["left", "both", "rock", "ocean", "pier"])
def test_full_pitch_sidestep_respects_deep_water_and_reefs(run, blank, blocked_side):
    lock = beach.ClawedLobsterLock(sightings=3, confirmed_at=0.0)
    run._set("primary_action", True)
    run.chase_dy = 540
    m = _sand_left_seg().mask.copy()
    if blocked_side == "rock":
        run.reefs = [BeachDetection(14, 0.9, (410.0, 370.0, 545.0, 565.0))]
    elif blocked_side in ("ocean", "pier"):
        hazard = np.zeros((720, 1280), dtype=np.uint8)
        hazard[460:570, 490:555] = 255
        run.pier_segmenter = Mock(ready=True)
        run.pier_segmenter.segment.return_value = SimpleNamespace(
            ocean_mask=hazard if blocked_side == "ocean" else None,
            pier_mask=hazard if blocked_side == "pier" else None,
        )
    else:
        m[115:155, 90:137] = SEG_DEEP_OCEAN
        if blocked_side == "both":
            m[115:155, 183:230] = SEG_DEEP_OCEAN
    run.segmenter.segment.return_value = SimpleNamespace(mask=m)
    for _ in range(6):
        run._peek_around_lobster(blank, lock, 660.0)
        run.rt.sleep(1.0)
    # The first excursion must stop at its limit if the return lane is blocked.
    assert run.adapter.events == [("down", 0)] + (
        [] if blocked_side == "both" else [("down", ord("D")), ("up", ord("D"))] * 2
    )
    assert run._held("primary_action") and not run.adapter.held


def test_pier_appearing_between_search_steps_turns_back_early(run, blank):
    lock = beach.ClawedLobsterLock(sightings=3, confirmed_at=0.0)
    run._set("primary_action", True)
    run.chase_dy = 540
    run._peek_around_lobster(blank, lock, 671.0)
    assert lock.side_offset == -1
    pier = np.zeros((720, 1280), dtype=np.uint8)
    pier[460:570, 490:555] = 255
    run.pier_segmenter = Mock(ready=True)
    run.pier_segmenter.segment.return_value = SimpleNamespace(ocean_mask=None, pier_mask=pier)
    run._peek_around_lobster(blank, lock, 671.0)
    assert lock.side_offset == 0 and run._held("primary_action")
    assert run.adapter.events[-2:] == [("down", ord("D")), ("up", ord("D"))]


def test_stopping_during_lateral_search_releases_held_tongs_and_movement(run, blank):
    lobster = target(7, y=420)
    run.detector.detect.side_effect = [[lobster]] * 8 + [[], []]
    sleep = run.rt.sleep.side_effect

    def stop(seconds):
        if seconds == beach._SNEAK_SIDE_STEP_S:
            assert run._held("primary_action") and run._held("left")
            raise TaskStopped("manual stop")
        sleep(seconds)

    run.rt.sleep.side_effect = stop
    with pytest.raises(TaskStopped, match="manual stop"):
        run._pursue(lobster, blank)
    assert not run.adapter.held and not run.adapter.buttons
    assert run.adapter.events.count(("cleanup", 0)) == 1 and not run.releases
    run.rt.press_key.assert_not_called()


def test_lost_clawed_lobster_cannot_downgrade_or_use_unrelated_prompt(run, blank, yellow):
    run.rt.capture.return_value = yellow
    run.detector.detect.return_value = [target(5, x=1040, y=250)]
    assert run._approach(target(7), blank) is None
    assert run.missed == 28 and run._last_approach_target.class_id == 7
    assert not run.adapter.held
    run.rt.press_key.assert_not_called()


def test_stopping_during_sneak_releases_all_keys(run, blank):
    def stop():
        assert run._held("primary_action")
        if run.rt.capture.call_count == 1:
            return blank
        assert run._held("forward")
        raise TaskStopped("end")

    run.detector.detect.return_value = [target(5, y=240)]
    run.rt.capture.side_effect = stop
    with pytest.raises(TaskStopped, match="end"):
        run._pursue(target(5, y=240), blank)
    assert not run.adapter.held and not run.adapter.buttons
    run.rt.press_key.assert_not_called()


def test_small_seafood_walks_in_arrival_and_looks_back_instead_of_hijacking_to_far_crab(
    run, blank, yellow, camera,
):
    from obsyc.agent.beachcombing.species import ChaseContext, get_species_strategy

    crab = target(1, x=660, y=420)
    small_dec = get_species_strategy(1).decide(
        ChaseContext(crab, False, False, False, 0, False, 120.0, True, "right")
    )
    lang_dec = get_species_strategy(5).decide(
        ChaseContext(target(5, 660, 420), False, False, False, 0, False, 120.0, True, None)
    )
    assert small_dec.move_mode == "walk_chase" and small_dec.allow_strafe
    assert lang_dec.move_mode == "sneak"

    # Close hermit crab (2) gets momentarily occluded while a distant crab (1) is visible at y=160:
    # on misses 1..4 it MUST look back for the hermit crab (not hijack to distant crab at miss 3!),
    # keep forward held on miss 1, and catch when hermit crab reappears on frame 4.
    hermit = target(2, x=640, y=420)
    far_crab = target(1, x=1040, y=160)
    run.rt.capture.side_effect = [blank, blank, blank, yellow]
    run.detector.detect.side_effect = [[far_crab], [far_crab], [far_crab], [hermit]]
    assert run._approach(hermit, blank, prompt=False) is yellow
    assert ("down", beach.VK_LSHIFT) not in run.adapter.events
    # Should have executed look-back yaw turns on misses 2..3 instead of switching to far_crab!
    yaw_turns = [c.args[1] for c in camera.call_args_list if c.args[1] != 0]
    assert len(yaw_turns) >= 2
    assert run.taps == 1


def test_confirmed_catch_sets_zero_cooldown_and_clears_stale_reefs_for_immediate_chaining(run, blank, yellow, monkeypatch):
    monkeypatch.setattr(beach, "score_catch_toast_frame", lambda f: float(f is blank))
    # Immediate chaining is for dry sand. The default fixture puts both feet on the shoal.
    dry = _sand_left_seg().mask.copy()
    dry[36:, :195] = SEG_BEACH_SAND
    run.segmenter.segment.return_value = SimpleNamespace(mask=dry)
    crab1 = target(1, x=640, y=360)
    crab2 = target(1, x=840, y=340)
    run.options = beach._Options(max_catches=2)
    run.reefs = [BeachDetection(14, 0.90, (400.0, 220.0, 760.0, 500.0))]
    run.reef_frame = blank
    saw_crab2_patrol = {"n": 0}

    def fake_capture():
        assert run.rt.capture.call_count < 12
        run.rt.sleep(.21)  # Each fresh capture advances game time even without a confirmation loop.
        if run.taps == 0:
            return yellow
        if run.catches == 1 and run.taps == 1:
            saw_crab2_patrol["n"] += 1
            # Patrol frame right after catch #1 (blank, no yellow yet!) -> locks crab2 via YOLO;
            # next frame inside _approach sees yellow prompt and catches crab2!
            return blank if saw_crab2_patrol["n"] == 1 else yellow
        return blank

    run.rt.capture.side_effect = fake_capture
    run.detector.detect.side_effect = lambda frame, confidence=0.25: [crab1] if run.catches == 0 else [crab2]

    def fake_ocr(*, roi=None, frame=None):
        if frame is blank and roi == beach.CATCH_TOAST_STACK_ROI:
            return _toast("获得了青蟹")
        return []

    run.rt.ocr.side_effect = fake_ocr
    run._patrol()
    assert run.catches == 2
    assert run.acquired == 2
    assert run.cooldown == 0.0
    assert run.reef_orbiter.orbits_started == 0


def test_tongs_equip_vision_and_ensure_tongs_equipped_9_oclock_wheel(monkeypatch, blank):
    from obsyc.agent.beachcombing import tool as tongs_tool
    from obsyc.agent.fishing_vision import ROD_ACTION_ROI, WHEEL_BADGE_ROI

    equip = tongs_tool.TongsEquipVision()
    assert equip.tongs_action_ready

    # Synthesize a frame with the white tongs HUD icon inside ROD_ACTION_ROI -> fast-path score >= 0.9!
    tpl = equip._tongs_action_templates[1]  # scale 1.00
    tongs_frame = blank.copy()
    rx, ry, _, _ = ROD_ACTION_ROI
    th, tw = tpl.shape[:2]
    region = tongs_frame[ry + 30 : ry + 30 + th, rx + 25 : rx + 25 + tw]
    region[tpl > 0] = (250, 250, 250)
    assert equip.is_tongs_equipped(tongs_frame)
    assert not equip.is_tongs_equipped(blank)

    # Full Tab radial-wheel flow: starts on blank (not equipped), opens Tab wheel with cream tongs glyph
    # at 2:40 (810, 329), template-matches it, drags right (+170, -31), releases Tab, and verifies equipped!
    cam_moves = []
    monkeypatch.setattr(
        tongs_tool,
        "relative_camera",
        lambda ctrl, dx, dy, humanize=False: (cam_moves.append((dx, dy)), True)[1],
    )
    rt = Mock(stopped=False, capture_vertical_scale=1.0)
    rt.sleep.return_value = None
    rt.move.return_value = True
    rt.click.return_value = True
    wheel_frame = blank.copy()
    # Paint cream disc + dark tongs glyph at (810, 329) + golden highlight so BOTH template match & highlight pass.
    cv2.circle(wheel_frame, (810, 329), 42, (200, 235, 245), -1)
    wtpl = equip._wheel_tongs_templates[1]  # scale 1.00
    wh, ww = wtpl.shape[:2]
    wreg = wheel_frame[329 - wh // 2 : 329 - wh // 2 + wh, 810 - ww // 2 : 810 - ww // 2 + ww]
    wreg[wtpl > 0] = (45, 55, 70)
    assert equip.find_wheel_tongs_slot(wheel_frame) is not None
    wheel_hi_frame = wheel_frame.copy()
    wheel_hi_frame[299:359, 780:840] = (30, 210, 240)
    frames = iter([blank, wheel_frame, wheel_hi_frame, tongs_frame])
    rt.capture.side_effect = lambda: next(frames)

    def fake_find_text(keywords, *, roi=None, frame=None, ignore_case=False):
        if frame is wheel_frame and roi == WHEEL_BADGE_ROI:
            return OCRHit("工具焕新", (1050, 60, 120, 30))
        if frame is wheel_hi_frame and any("赶海" in k for k in keywords):
            return OCRHit("赶海钳", (770, 270, 80, 24))
        return None

    rt.find_text.side_effect = fake_find_text
    adapter = _Input()
    adapter.controller = Mock()
    adapter.controller.post_key_down.return_value.wait.return_value.succeeded = True
    hud = Mock(tool_tab_ready=True)
    hud.is_tool_visible.return_value = True
    hud.find_wheel_rod_slot.return_value = None

    assert tongs_tool.ensure_tongs_equipped(rt, adapter, hud, equip) is True
    assert cam_moves and cam_moves[0][0] > 140 and cam_moves[0][1] < 0
    assert not adapter.held  # Tab cleanly released!


def test_fish_shadow_overlap_and_coastal_ocean_mask_filter_false_crabs(run, blank):
    # Regression (Round 21 sunset): a crab detection overlapping a fish shadow (class 13) OR sitting
    # inside coastal_seg's ocean_mask must be rejected so we never chase fish shadows in sunset water!
    fish_box = BeachDetection(13, 0.55, (140.0, 390.0, 220.0, 460.0))
    crab_on_fish = BeachDetection(1, 0.36, (150.0, 400.0, 210.0, 450.0))
    crab_in_sunset_sea = BeachDetection(1, 0.35, (710.0, 395.0, 770.0, 445.0))
    real_crab_on_shoal = BeachDetection(1, 0.50, (900.0, 420.0, 960.0, 470.0))

    ocean_m = np.zeros((720, 1280), dtype=np.uint8)
    ocean_m[350:500, 650:820] = 255
    run.last_ocean_mask = ocean_m

    filtered = run._filter_detections(
        [fish_box, crab_on_fish, crab_in_sunset_sea, real_crab_on_shoal],
        blank,
    )
    assert filtered == [real_crab_on_shoal]


def test_acquisition_gate_uses_same_confidence_on_sand_and_water_and_includes_shells(run, blank):
    seg_m = np.full((192, 320), SEG_SHALLOW_SHOAL, dtype=np.uint8)
    seg_m[:, 160:] = SEG_BEACH_SAND  # right half (x >= 640) is dry inland sand with zero water
    run.last_seg_mask = seg_m

    dry_shell_as_crab = BeachDetection(1, 0.33, (740.0, 320.0, 790.0, 365.0))
    dry_shell_cls4 = BeachDetection(4, 0.88, (820.0, 360.0, 870.0, 405.0))
    low_water_crab = BeachDetection(1, 0.34, (240.0, 360.0, 290.0, 405.0))
    good_water_crab = BeachDetection(1, 0.52, (320.0, 360.0, 370.0, 405.0))
    rare_langoustine = BeachDetection(5, 0.28, (400.0, 300.0, 460.0, 360.0))
    rare_clawed = BeachDetection(7, 0.27, (480.0, 300.0, 540.0, 360.0))

    run.detector.detect.return_value = [
        dry_shell_as_crab,
        dry_shell_cls4,
        low_water_crab,
        good_water_crab,
        rare_langoustine,
        rare_clawed,
    ]
    assert run._detect(blank) == [
        dry_shell_as_crab, dry_shell_cls4, low_water_crab, good_water_crab, rare_langoustine, rare_clawed,
    ]
    seg_m[:, 160:] = SEG_OTHER
    inland = run._detect(blank)
    assert dry_shell_as_crab not in inland and dry_shell_cls4 not in inland


def _seagrass_seg():
    # No sand. Both forward wings see the ocean, a left reef and grass labelled as shoal at the feet.
    m = np.full((192, 320), SEG_SHALLOW_SHOAL, dtype=np.uint8)
    m[:110, :] = SEG_DEEP_OCEAN
    m[88:150, 140:180] = SEG_OTHER
    m[90:, :62] = SEG_OTHER
    m[110:140, 210:] = SEG_DEEP_OCEAN
    return SimpleNamespace(mask=m)


@pytest.mark.parametrize("obstacle", ["left", "behind", "deep"])
def test_seagrass_retreat_checks_rear_and_resumes_on_real_sand(run, blank, camera, obstacle):
    slope = _seagrass_seg()
    if obstacle == "deep":
        slope.mask[155:174, 150:170] = SEG_DEEP_OCEAN
    rock = (520, 450, 740, 710) if obstacle == "behind" else (0, 338, 252, 711)
    run.detector.detect.side_effect = [[BeachDetection(14, 0.87, rock)], [], [], []]
    run.patrol_dir = "ccw"
    run.segmenter.segment.side_effect = [slope, slope, _sand_left_seg(), _sand_left_seg()]
    run.rt.capture.side_effect = [blank] * 4 + [TaskStopped("done")]
    run._walk("forward", "right")
    with pytest.raises(TaskStopped, match="done"):
        run._patrol()
    assert run.adapter.events[2:4] == [("up", ord("W")), ("up", ord("D"))]
    assert run.adapter.events.count(("down", ord("S"))) == (1 if obstacle == "left" else 0)
    assert run._held("forward") and run._held("left")
    assert camera.call_count == 1


def test_seagrass_recovery_rejects_open_water_and_waits_after_one_scan(run, blank, camera):
    slope = _seagrass_seg()
    assert beach.faces_seagrass_edge(slope.mask)
    assert not beach.is_beach_underfoot(slope.mask)
    assert beach.shore_recovery_hint(slope.mask, blank) is None
    assert beach.plan_sand_edge_route(slope.mask, patrol_dir="cw") is None
    run.segmenter.segment.return_value = slope
    run.rt.capture.side_effect = [blank] * 21 + [TaskStopped("end")]
    with pytest.raises(TaskStopped, match="end"):
        run._patrol()
    assert run.adapter.events == [("down", ord("S")), ("up", ord("S"))]
    assert camera.call_count == 12
    run.rt.press_key.assert_not_called()


def test_seagrass_scan_ignores_water_hint_and_stale_sand(run, blank):
    water = np.full((192, 320), SEG_OTHER, dtype=np.uint8)
    water[55:85, 50:130] = SEG_DEEP_OCEAN
    assert beach.shore_recovery_hint(water, blank) is not None
    assert beach.shore_recovery_hint(water, blank, sand_only=True) is None
    run.segmenter.segment.return_value = _seagrass_seg()
    assert not run._probe_shore(beach.ShoreHint(900, 0.0, "沙滩"), sand_only=True)
    assert not run.adapter.events


def test_initial_look_never_walks_forward_into_inland_grass_after_full_scan(run, blank, camera):
    # Regression (Round 23): when surrounded by inland grass/trees (`SEG_OTHER`), completing a full
    # 360° `_initial_look` scan must NOT blindly hold `"forward"` into the trees!
    grass = np.full((192, 320), SEG_OTHER, dtype=np.uint8)
    run.patrol_dir = "cw"
    for _ in range(beach._MAX_INITIAL_LOOKS):
        run._initial_look(grass)
    assert not run._initial_look(grass)
    assert [c.args[1] for c in camera.call_args_list] == [-240] * 12
    assert run.heading.estimated_laps == 0
    for _ in range(beach._MAX_INITIAL_LOOKS + 1):
        run._initial_look(grass)
    assert camera.call_count == 12
    run.rt.press_key.assert_not_called()
    assert ("down", ord("W")) not in run.adapter.events


def test_scan_returns_to_best_sand_view_rechecks_and_walks_from_grass(run, blank, camera):
    grass = np.full((192, 320), SEG_OTHER, dtype=np.uint8)
    sand = grass.copy()
    sand[55:90, 100:221] = SEG_BEACH_SAND
    run.patrol_dir = "ccw"
    for step in range(12):
        run._initial_look(sand if step == 10 else grass, blank)
    run.segmenter.segment.side_effect = [SimpleNamespace(mask=sand), _sand_left_seg()]
    run._initial_look(grass, blank)
    assert [c.args[1] for c in camera.call_args_list] == [240] * 12 + [-240, -240]
    assert run.adapter.events == [("down", ord("W")), ("up", ord("W"))]
    assert run.initial_looks == 0
    run.rt.press_key.assert_not_called()


def test_stale_sand_direction_cannot_authorize_a_step_and_scan_preserves_locked_direction(run, blank):
    grass = np.full((192, 320), SEG_OTHER, dtype=np.uint8)
    run.segmenter.segment.return_value = SimpleNamespace(mask=grass)
    run.patrol_dir = "cw"
    run.path_memory.record_cruising_heading()
    run.path_memory.begin_detour()
    run._initial_look(_sand_left_seg().mask, blank)
    for _ in range(11):
        run._initial_look(grass, blank)
    assert not run._initial_look(grass, blank)
    assert not run.adapter.events and run.patrol_dir == "cw"
    assert run._scan_retry_at > beach.task_time.monotonic()
    assert run.path_memory.detour_rejoin_yaw_deg() is None
    assert run.last_ocean_mask is None and run.last_seg_mask is None
    run.rt.press_key.assert_not_called()


def test_pivot_only_plan_does_not_open_map(run, blank, camera, monkeypatch):
    plan = beach.BeachRoute("ccw", "right", "deep_edge", 38.0, False, False, False, False)
    monkeypatch.setattr(beach, "plan_sand_edge_route", Mock(return_value=plan))
    run.rt.capture.side_effect = [blank] * 26 + [TaskStopped("end")]
    with pytest.raises(TaskStopped, match="end"):
        run._patrol()
    run.rt.press_key.assert_not_called()
    assert not run.adapter.held


def test_visible_beach_resumes_patrol_during_scan_cooldown_without_map(run, blank, camera, monkeypatch):
    from obsyc.agent.navigation import map_return

    map_nav = Mock(side_effect=AssertionError("beachcombing must not open the map"))
    monkeypatch.setattr(map_return, "return_to_coast_via_map", map_nav)
    grass = SimpleNamespace(mask=np.full((192, 320), SEG_OTHER, dtype=np.uint8))
    run._ensure_tongs = Mock(return_value=True)
    run._level = Mock()
    run.tongs = Mock(ready=True)
    run._prompt = Mock(return_value=False)
    run.rt.capture.side_effect = [blank] * 19 + [TaskStopped("resumed")]
    run.segmenter.segment.side_effect = [grass] * 17 + [_sand_left_seg()] * 2
    with pytest.raises(TaskStopped, match="resumed"):
        run.run()
    map_nav.assert_not_called()
    run.rt.press_key.assert_not_called()
    assert run._level.call_count == 1 and camera.call_count == 12
    assert run.patrol_dir == "ccw"
    assert ("down", ord("W")) in run.adapter.events
    assert not run.adapter.held


def test_loop_escape_cancels_inland_flank_on_grass(run, blank):
    run.patrol_dir = "ccw"
    edge = _sand_left_seg().mask.copy()
    edge[116:154, 90:136] = SEG_OTHER
    run.segmenter.segment.return_value = SimpleNamespace(mask=edge)
    run._escape_obstacle_loop(1.0)
    assert ("down", ord("A")) not in run.adapter.events
    assert ("down", ord("W")) not in run.adapter.events


@pytest.mark.parametrize("patrol_dir,sign", [("cw", -1), ("ccw", 1)])
@pytest.mark.parametrize("region", ["feet", "ahead"])
def test_pier_bypass_brakes_and_turns_seaward_as_soon_as_beach_ends(run, blank, camera, patrol_dir, sign, region):
    run.patrol_dir = patrol_dir
    pier = np.zeros(blank.shape[:2], dtype=np.uint8)
    pier[80:275, 360:920] = 255
    clear = np.zeros_like(pier)
    run.pier_segmenter = Mock(ready=True)
    run.pier_segmenter.segment.side_effect = [
        SimpleNamespace(pier_mask=m, ocean_mask=clear) for m in (pier, clear, clear)
    ]
    edge = _sand_left_seg().mask.copy()
    if region == "feet":
        edge[133:157] = SEG_OTHER
    else:
        edge[75:130] = SEG_OTHER
    run.segmenter.segment.side_effect = [_sand_left_seg(), _sand_left_seg(), SimpleNamespace(mask=edge)]
    run.rt.capture.side_effect = [blank, blank, blank, TaskStopped("end")]
    with pytest.raises(TaskStopped, match="end"):
        run._patrol()
    assert run.adapter.events == [("down", ord("W")), ("up", ord("W"))]
    assert camera.call_args_list[-1].args[1] * sign > 0
    assert not run.adapter.held and run.pier_hits == 1
    assert beach.task_time.monotonic() < 1.0


def test_pier_occlusion_keeps_dry_flank_and_heading_until_clear(run, blank, camera):
    run.options = replace(run.options, debug=True)
    run.patrol_dir = "ccw"
    # Ramp covers boots and forward view, but there is a clear sand strip on the left.
    pier = np.zeros(blank.shape[:2], dtype=np.uint8)
    pier[160:590, 560:] = 255
    empty = np.zeros_like(pier)
    sand = np.full((192, 320), SEG_BEACH_SAND, dtype=np.uint8)
    obscured = sand.copy()
    obscured[50:158, 140:] = SEG_OTHER
    run.pier_segmenter = Mock(ready=True)
    sequence = [pier] * 5 + [empty] * 4 + [pier] * 3 + [empty] * 34
    run.pier_segmenter.segment.side_effect = [
        SimpleNamespace(pier_mask=mask, ocean_mask=empty) for mask in sequence
    ]
    run.segmenter.segment.side_effect = [
        SimpleNamespace(mask=obscured if mask is pier else sand) for mask in sequence
    ]
    run.rt.capture.side_effect = [blank] * len(sequence) + [TaskStopped("end")]
    with pytest.raises(TaskStopped, match="end"):
        run._patrol()
    assert run.adapter.events[:3] == [("down", ord("A")), ("up", ord("A")), ("down", ord("W"))]
    assert ("down", 160) not in run.adapter.events
    assert run.pier_hits == 1 and run.initial_looks == 0
    assert sum("已沿干沙通过码头" in c.args[0] for c in run.rt.log.call_args_list) == 1
    camera.assert_not_called()


def _pier_verge():
    # A large pier roof in the upper frame, grass just under the boots and a
    # strip of sand beside the left boot leading into a wide clear lane.
    pier = np.zeros((720, 1280), dtype=np.uint8)
    pier[:266, :830] = 255
    edge = np.full((192, 320), SEG_OTHER, dtype=np.uint8)
    edge[80:132, 100:250] = SEG_BEACH_SAND
    edge[126:144, 110:140] = SEG_BEACH_SAND
    edge[80:130, 140:180] = SEG_OTHER
    return pier, edge


@pytest.mark.parametrize("patrol_dir,inland", [("cw", "D"), ("ccw", "A")])
def test_distant_pier_verge_returns_to_sand_before_diagonal_bypass(run, blank, camera, patrol_dir, inland):
    run.options = replace(run.options, debug=True)
    run.patrol_dir = patrol_dir
    pier, edge = _pier_verge()
    if patrol_dir == "ccw":
        edge, pier = edge[:, ::-1].copy(), pier[:, ::-1].copy()
    assert not beach.is_beach_underfoot(edge)
    assert not beach.pier_sand_flank(edge, pier, patrol_dir)
    empty = np.zeros_like(pier)
    sand = np.full_like(edge, SEG_BEACH_SAND)
    sequence = [(pier, edge)] * 3 + [(pier, sand)] * 4 + [(empty, sand)] * 28
    run.pier_segmenter = Mock(ready=True)
    run.pier_segmenter.segment.side_effect = [
        SimpleNamespace(pier_mask=p, ocean_mask=empty) for p, _ in sequence
    ]
    run.segmenter.segment.side_effect = [SimpleNamespace(mask=m) for _, m in sequence]
    run.rt.capture.side_effect = [blank] * len(sequence) + [TaskStopped("end")]
    with pytest.raises(TaskStopped, match="end"):
        run._patrol()
    assert run.adapter.events[:3] == [("down", ord("W")), ("down", ord(inland)), ("up", ord(inland))]
    assert ("down", 160) not in run.adapter.events
    assert run.pier_hits == 1 and run.initial_looks == 0
    assert any("已沿干沙通过码头" in c.args[0] for c in run.rt.log.call_args_list)
    camera.assert_not_called()


@pytest.mark.parametrize("hazard", ["timeout", "pier", "ocean", "deep", "grass"])
def test_pier_verge_probe_is_bounded_and_rechecks_near_path(run, blank, camera, hazard):
    run.patrol_dir = "cw"
    pier, edge = _pier_verge()
    wall, ocean, terrain = pier.copy(), np.zeros_like(pier), edge.copy()
    if hazard == "pier":
        wall[400:420, 530:750] = 255
    elif hazard == "ocean":
        ocean[400:510, 530:750] = 255
    elif hazard == "deep":
        terrain[103:133, 130:190] = SEG_DEEP_OCEAN
    elif hazard == "grass":
        terrain[126:] = SEG_OTHER
    clear = SimpleNamespace(pier_mask=pier, ocean_mask=np.zeros_like(pier))
    blocked = SimpleNamespace(pier_mask=wall, ocean_mask=ocean)
    run.pier_segmenter = Mock(ready=True)
    run.pier_segmenter.segment.side_effect = [clear] * 2 + [blocked] * 12
    run.segmenter.segment.side_effect = [SimpleNamespace(mask=edge)] * 2 + [SimpleNamespace(mask=terrain)] * 12
    run.rt.capture.side_effect = [blank] * 14 + [TaskStopped("end")]
    with pytest.raises(TaskStopped, match="end"):
        run._patrol()
    assert run.adapter.events == [("down", ord("W")), ("up", ord("W"))]
    assert run.pier_hits == 1 and run.initial_looks == 0
    camera.assert_not_called()


@pytest.mark.parametrize("direction,turn", [("cw", -1), ("ccw", 1)])
def test_repeated_blocked_pier_turns_to_visible_sand_without_changing_loop(run, blank, camera, direction, turn):
    run.patrol_dir = direction
    pier = np.zeros(blank.shape[:2], dtype=np.uint8)
    pier[:, 680:] = 255
    if direction == "ccw":
        pier = pier[:, ::-1].copy()
    run.pier_segmenter = Mock(ready=True)
    run.pier_segmenter.segment.return_value = SimpleNamespace(pier_mask=pier, ocean_mask=np.zeros_like(pier))
    run.segmenter.segment.return_value = SimpleNamespace(mask=np.full((192, 320), SEG_BEACH_SAND, dtype=np.uint8))
    run.rt.capture.side_effect = [blank] * 77 + [TaskStopped("end")]
    with pytest.raises(TaskStopped, match="end"):
        run._patrol()
    assert run.pier_hits == 2 and run.patrol_dir == direction
    assert camera.call_count == 1 and camera.call_args.args[1] * turn > 0
    assert not run.adapter.held and ("down", ord("W")) not in run.adapter.events


def test_impassable_pier_cannot_reset_lost_route_counter_forever(run, blank):
    run.patrol_dir = "cw"
    pier, edge = _pier_verge()
    edge.fill(SEG_OTHER)
    run.pier_segmenter = Mock(ready=True)
    run.pier_segmenter.segment.return_value = SimpleNamespace(pier_mask=pier, ocean_mask=np.zeros_like(pier))
    run.segmenter.segment.return_value = SimpleNamespace(mask=edge)
    run.rt.capture.side_effect = [blank] * 4 + [TaskStopped("end")]
    with pytest.raises(TaskStopped, match="end"):
        run._patrol()
    assert not run.adapter.events
    assert run.pier_hits == 0 and run.initial_looks == 1


def test_unconfirmed_route_cannot_restart_scan_on_every_frame(run, blank, camera):
    run.options = replace(run.options, debug=True)
    grass = SimpleNamespace(mask=np.full((192, 320), SEG_OTHER, dtype=np.uint8))
    sequence = [grass] * 4 + [_sand_left_seg(), grass] * 5
    run.rt.capture.side_effect = [blank] * len(sequence) + [TaskStopped("end")]
    run.segmenter.segment.side_effect = sequence
    with pytest.raises(TaskStopped, match="end"):
        run._patrol()
    assert run.initial_looks == 6
    assert sum("原地环视" in c.args[0] for c in run.rt.log.call_args_list) == 1
    assert not run.adapter.held


def test_reappearing_pier_during_cooldown_cannot_trigger_a_pivot(run, blank, camera):
    run.patrol_dir = "ccw"
    pier = np.zeros(blank.shape[:2], dtype=np.uint8)
    pier[100:440, 560:] = 255
    empty = np.zeros_like(pier)
    run.pier_segmenter = Mock(ready=True)
    sand = np.full((192, 320), SEG_BEACH_SAND, dtype=np.uint8)
    run.segmenter.segment.return_value = SimpleNamespace(mask=sand)
    count = 0

    def coastal_frame(frame):
        nonlocal count
        count += 1
        mask = empty if 2 <= count <= 31 else pier
        return SimpleNamespace(pier_mask=mask, ocean_mask=empty)

    run.pier_segmenter.segment.side_effect = coastal_frame
    run.rt.capture.side_effect = [blank] * 43 + [TaskStopped("end")]
    with pytest.raises(TaskStopped, match="end"):
        run._patrol()
    assert run.pier_hits == 1 and not run.adapter.held
    camera.assert_not_called()


def test_no_post_catch_spin_without_a_neighbour(run, blank, camera):
    run._need_post_catch_sweep = True
    run.rt.capture.side_effect = [blank, TaskStopped("end")]
    with pytest.raises(TaskStopped, match="end"):
        run._patrol()
    camera.assert_not_called()
    assert run._held("forward")


def test_open_map_does_not_trigger_any_map_input_before_equipping(run, blank, monkeypatch):
    frame = blank.copy()
    assert not beach.is_map_overlay_frame(frame)
    frame[650:] = (59, 64, 65)
    cv2.line(frame, (1214, 32), (1230, 48), (220, 240, 250), 7)
    cv2.line(frame, (1230, 32), (1214, 48), (220, 240, 250), 7)
    assert beach.is_map_overlay_frame(frame)
    run.rt.capture.side_effect = [frame, frame, blank, blank]
    run.tongs_equip = Mock(tongs_action_ready=True)
    equip = Mock(return_value=True)
    monkeypatch.setattr(beach, "ensure_tongs_equipped", equip)
    with pytest.raises(beach._Abort, match="地图遮挡"):
        run._ensure_tongs()
    run.rt.press_key.assert_not_called()
    equip.assert_not_called()


def test_inland_snowman_prop_rejected_as_reef_and_post_catch_sweep_chains_offscreen_crab(run, blank, yellow, camera):
    # Regression (Round 25):
    # 1) A class-14 detection sitting on dry sand/grass (snowman/fence, 0% water) is NOT a coastal reef;
    #    a real coastal boulder in/beside water IS kept.
    seg_m = np.full((192, 320), SEG_OTHER, dtype=np.uint8)
    seg_m[54:, :180] = SEG_BEACH_SAND
    seg_m[54:, 200:] = SEG_SHALLOW_SHOAL
    run.last_seg_mask = seg_m
    snowman = BeachDetection(14, 0.80, (120.0, 240.0, 340.0, 520.0))
    coastal_rock = BeachDetection(14, 0.80, (860.0, 260.0, 1040.0, 480.0))
    run._filter_detections([snowman, coastal_rock], blank, update_reefs=True)
    assert run.reefs == [coastal_rock]

    # 2) Glance toward the left-side sibling and start on the first eligible box.
    crab2 = target(1, x=640, y=360)
    run._sibling_hint_dir = -1.0  # crab #2 was last seen on the left!
    run.detector.detect.side_effect = [[crab2]]
    run.rt.capture.side_effect = [blank, yellow]
    found, confirmation = run._post_catch_sweep()
    assert found is crab2
    assert confirmation is blank
    assert [call.args[1] for call in camera.call_args_list if call.args[1]] == [round(-6 * run._yaw_scale)]
    assert run.heading.total_yaw_deg == pytest.approx(-6)


def test_escape_obstacle_loop_restores_cruise_heading_and_clears_sand_side(run, blank, camera):
    run.patrol_dir = "ccw"
    run.path_memory.record_yaw(0.0)
    run.path_memory.record_cruising_heading()
    run.path_memory.record_yaw(60.0)  # drifted +60° seaward right into a boulder
    run._escape_obstacle_loop(10.0)
    # Must turn LEFT back toward 0° cruise heading, sidestep LEFT onto dry sand, then walk forward!
    assert camera.call_args_list[0].args[1] < 0
    assert ("down", ord("A")) in run.adapter.events
    assert ("down", ord("W")) in run.adapter.events
    assert run.path_memory.loop_escapes == 1
    assert run.path_memory.detour_grace_active(beach.task_time.monotonic() + 1.5)


@pytest.mark.parametrize("width,height,vertical,horizontal", [
    (1280, 720, 1.0, 1.0), (1152, 720, 0.9, 1.0), (1680, 720, 1.0, 1280 / 1680),
])
def test_patrol_and_chase_use_runtime_viewport_on_every_frame(run, width, height, vertical, horizontal):
    controller = SimpleNamespace(
        post_screencap=Mock(return_value=Mock(succeeded=True)),
        cached_image=np.full((height, width, 3), 80, dtype=np.uint8),
    )
    context = SimpleNamespace(get_node_data={}.get, tasker=SimpleNamespace(controller=controller, stopping=False))
    run.rt = beach.Runtime(context)
    for tick in range(1, 5):
        controller.cached_image.fill(80 + tick)
        frame = run._frame()
        assert frame.shape == (720, 1280, 3) and frame[0, 0, 0] == 80 + tick
        assert run.rt.capture_vertical_scale == pytest.approx(vertical)
        assert run.rt.capture_horizontal_scale == pytest.approx(horizontal)
        assert run.network.check_and_recover.call_args.args[1] is frame
    assert controller.post_screencap.call_count == run.network.check_and_recover.call_count == 4


def test_old_draft_parameters_cannot_override_bundled_models_or_global_backend(monkeypatch):
    params = {"model_path": "outside/resources.onnx", "use_dml": True}
    assert beach._Options.parse(params) == beach._Options.parse({})
    detector, segmenter = Mock(), Mock(return_value=None)
    monkeypatch.setattr(beach, "Runtime", Mock())
    monkeypatch.setattr(beach, "get_beach_detector", detector)
    monkeypatch.setattr(beach, "get_beach_segmenter", segmenter)
    action = beach.BeachcombingAction()
    assert action.run.__wrapped__(action, Mock(), SimpleNamespace(custom_action_param=params)) is False
    detector.assert_called_once_with()
    segmenter.assert_called_once_with()


def test_network_recovery_and_vitality_stop(run, blank):
    run.network.check_and_recover.return_value = NetworkRecovered(blank, 1)
    with pytest.raises(beach._Rescan):
        run._pursue(target(1), blank)
    run.network.check_and_recover.return_value = NetworkStopped(blank)
    with pytest.raises(TaskStopped):
        run._pursue(target(1), blank)
    run.rt.ocr.return_value = [OCRHit("联机生机值已耗尽", (420, 160, 210, 24))]
    with pytest.raises(beach._Abort, match="生机值"):
        run._status(blank)


def test_safe_food_runs_only_after_releasing_inputs(run, blank, monkeypatch):
    from obsyc.agent.stamina import service as food_vision

    run.food.inspect.return_value = FoodStatus(True, True, True)
    run.hud.is_tool_visible.return_value = True
    eat = Mock(return_value=(True, 1, blank, ""))
    monkeypatch.setattr(food_vision, "recover_stamina", eat)
    run._walk("forward")
    with pytest.raises(beach._Rescan):
        run._status(blank)
    assert not run.adapter.held
    eat.assert_called_once()


def test_lobsters_never_use_predictive_lead_or_clamp_ready_and_capture_on_prompt_only(run, blank, yellow):
    from obsyc.agent.beachcombing.species import ChaseContext, get_species_strategy

    for kind in (5, 6, 7, 8, 9, 10):
        strat = get_species_strategy(kind)
        det = target(kind, x=640, y=380)
        assert strat.lead_seconds(det, 160.0) == 0.0
        # Even with clamp_ready=True and in_catch_zone=True, NEVER catches when prompt_visible=False!
        dec = strat.decide(
            ChaseContext(
                target=det,
                prompt_visible=False,
                holding_primary=(kind in (7, 8, 9)),
                in_catch_zone=True,
                misses=0,
                was_waiting_pose=False,
                raw_distance_px=90.0,
                in_arrival=True,
                strafe_dir=None,
                clamp_ready=True,
            )
        )
        assert dec.action not in ("catch_tap", "catch_release")

    for kind in (5, 7, 8):
        strat = get_species_strategy(kind)
        start = strat.decide(ChaseContext(target(kind), False, False, False, 0, False, 450.0, False, None))
        assert start.action == "start_sneak" and start.hold_primary
        ready = strat.decide(ChaseContext(target(kind), True, True, True, 0, False, 90.0, True, None, clamp_ready=False))
        assert ready.action == "catch_release" and not ready.hold_primary


def test_beachcombing_includes_empty_patrol_time_but_resident_does_not(tmp_path, run, blank):
    import json
    from obsyc.agent.harvest_stats import HarvestSessionTracker, harvest_stats_path

    clock = [10.0]
    tracker = HarvestSessionTracker(
        "shore", mode="beachcombing", root=tmp_path, min_flush_interval_s=0.0, clock=lambda: clock[0],
    )
    run._harvest_stats = tracker
    run.rt.capture.return_value = blank
    run._frame()
    clock[0] += 60
    run._next_harvest_update = 0.0
    run._frame()
    doc = json.loads(harvest_stats_path(tmp_path, "default").read_text(encoding="utf-8"))
    row = doc["kinds"]["shore"]["days"][tracker.day_key]["sessions"][0]
    assert row["catches"] == 0 and row["duration_secs"] == 60 and row["status"] == "running"
    assert not HarvestSessionTracker("shore", root=tmp_path).flush(force=True)


def test_beachcombing_records_shore_harvest_stats_and_finishes_session(tmp_path, run, blank, yellow):
    import json
    from obsyc.agent.harvest_stats import HarvestSessionTracker, harvest_stats_path

    tracker = HarvestSessionTracker(
        "shore",
        mode="beachcombing",
        root=tmp_path,
        min_flush_interval_s=0.0,
    )
    run._harvest_stats = tracker
    run.options = beach._Options(max_catches=1, record_harvest=True, contour_patrol=False)
    run._ensure_tongs = Mock(return_value=True)
    run._level = Mock()
    crab = target(1, x=640, y=360)
    run.detector.detect.return_value = [crab]
    def capture():
        assert run.rt.capture.call_count < 10
        run.rt.sleep(.1)
        return yellow if run.taps == 0 else blank

    run.rt.capture.side_effect = capture

    def fake_ocr(*, roi=None, frame=None):
        if frame is blank and roi == beach.CATCH_TOAST_STACK_ROI:
            return _toast("获得了草莓蟹的焕彩个体 x1")
        return []

    run.rt.ocr.side_effect = fake_ocr
    assert run.run() is True
    ledger_path = harvest_stats_path(tmp_path, "default")
    assert ledger_path.is_file()
    doc = json.loads(ledger_path.read_text(encoding="utf-8"))
    shore = doc["kinds"]["shore"]
    assert shore["totals"]["total_catches"] == 1
    assert shore["totals"]["total_purple_catches"] == 1
    assert shore["totals"]["total_radiant_catches"] == 1
    assert shore["totals"]["species"]["草莓蟹"]["count"] == 1
    day_doc = next(iter(shore["days"].values()))
    assert day_doc["sessions"][0]["mode"] == "beachcombing"
    assert day_doc["sessions"][0]["status"] == "completed"


def test_shell_patrol_waits_for_yellow_and_credits_actual_ocr_species(run, blank, yellow):
    shell = target(4, 560, 404)
    run.detector.detect.return_value = [shell]
    run._harvest_stats = Mock(account_key="account")
    run._ensure_tongs = Mock(return_value=True)
    run._level = Mock()
    def capture():
        assert run.rt.capture.call_count <= 8
        run.rt.sleep(.12)
        if run.rt.capture.call_count == 1:
            return blank
        if run.rt.capture.call_count == 2:
            run.rt.press_key.assert_not_called()
            return yellow
        return blank

    run.rt.capture.side_effect = capture
    run.rt.ocr.side_effect = lambda *, roi, frame: (
        _toast("获得了心鸟蛤 ×1") if run.taps and frame is blank and roi == beach.CATCH_TOAST_STACK_ROI else []
    )
    assert run.run()
    assert run.taps == run.catches == 1
    run.rt.press_key.assert_called_once_with("primary_action", post_delay=0)
    run._harvest_stats.record_catch.assert_called_once_with("心鸟蛤", is_radiant=False, is_new=False)


def test_late_shell_reward_does_not_credit_a_more_recent_crab(run, blank):
    _queue_clamp(run, blank, 4)
    run.rt.sleep(.4)
    _queue_clamp(run, blank, 1)
    run.rt.sleep(.4)
    run._credit_clamp("珠贝", blank, radiant=False, new=False, dialogue=False)
    assert [p.kind for p in run._pending_clamps] == [1]


@pytest.mark.parametrize("outcome", ["success", "timeout", "late_dialogue"])
def test_cross_day_pending_clamp_preserves_origin_day_counts(tmp_path, run, blank, monkeypatch, outcome):
    import json
    from datetime import datetime, timedelta, timezone
    from obsyc.agent.harvest_stats import HarvestSessionTracker, harvest_stats_path

    start = datetime(2026, 12, 13, 5, 59, 59, tzinfo=timezone(timedelta(hours=8)))
    t0 = beach.task_time.monotonic()
    tracker = HarvestSessionTracker(
        "shore",
        mode="beachcombing",
        root=tmp_path,
        min_flush_interval_s=0.0,
        clock=lambda: beach.task_time.monotonic() - t0,
        now_dt=lambda: start + timedelta(seconds=beach.task_time.monotonic() - t0),
    )
    run._harvest_stats = tracker
    _queue_clamp(run, blank, 4)
    assert run._pending_clamps[0].session_id == tracker.session_id

    if outcome == "success":
        run.rt.sleep(2.0)  # 06:00:01 on the new game day
        run._credit_clamp("椰子螺", blank, radiant=False, new=False, dialogue=False)
    elif outcome == "timeout":
        run.rt.sleep(3.0)  # 06:00:02 (> 2.8s confirm timeout)
        run._expire_clamps(beach.task_time.monotonic())
    else:
        run.rt.sleep(3.0)  # 06:00:02 expires the clamp into _late_clamp
        run._expire_clamps(beach.task_time.monotonic())
        assert run._late_clamp is not None
        run.rt.sleep(7.0)  # 06:00:09 (<= 15s late dialogue window)
        hit = DialogueHit("typing", "arrow", 1, 1)
        monkeypatch.setattr(beach, "wait_for_catch_dialogue_settle", lambda *_a, **_kw: (blank, None))
        monkeypatch.setattr(beach, "_dialogue_species_info", lambda *_a, **_kw: ("椰子螺", False, True))
        with pytest.raises(beach._Rescan):
            run._handle_catch_dialogue(blank, hit)

    assert tracker.finish()
    days = json.loads(harvest_stats_path(tmp_path, "default").read_text(encoding="utf-8"))["kinds"]["shore"]["days"]
    old = days["2026-12-12"]["sessions"][0]
    new = days["2026-12-13"]["sessions"][0]
    if outcome == "timeout":
        assert (old["meta"]["attempts"], old["catches"], old["meta"]["unconfirmed"]) == (1, 0, 1)
    else:
        assert (old["meta"]["attempts"], old["catches"], old["meta"].get("unconfirmed", 0)) == (1, 1, 0)
        assert old["species"] == {"椰子螺": 1}
    assert (new["meta"]["attempts"], new["catches"], new["meta"].get("unconfirmed", 0)) == (0, 0, 0)


def test_fishing_contour_is_the_default_route():
    assert beach._Options.parse({}).contour_patrol
    assert beach._Options().contour_patrol
    assert not beach._Options.parse({"contour_patrol": False}).contour_patrol


def test_survey_only_counts_confirmed_motion_and_ignores_gaps():
    clock = beach.SurveyClock()
    clock.observe(8.0, 10)
    clock.since = 10
    clock.observe(10.4, 0)
    assert clock.elapsed == 0
    for i in range(20):
        clock.since = 11 + i
        clock.observe(11.25 + i, 8.5)
    assert clock.due and clock.elapsed == 5.0


@pytest.mark.parametrize(("side", "sign"), [("left", -1), ("right", 1)])
@pytest.mark.parametrize("continuous", [False, True])
def test_empty_survey_stops_then_scans_forward_to_shoal(run, blank, camera, side, sign, continuous):
    run.options = replace(run.options, continuous_patrol=continuous)
    run._walk("forward")
    run._pursue = Mock()
    run.heading.total_yaw_deg = 107.0
    captures = []

    def capture():
        assert not run.adapter.held
        assert run.heading.total_yaw_deg == pytest.approx(107.0 - sign * 22.5 * len(captures), abs=.05)
        captures.append(beach.task_time.monotonic())
        return blank

    def detect(frame, **kwargs):
        run.rt.sleep(0.16)
        return []

    run.rt.capture.side_effect = capture
    run.detector.detect.side_effect = detect
    assert not run._survey_shoal(side, None)
    assert run.adapter.events == [("down", ord("W")), ("up", ord("W"))]
    assert run.heading.total_yaw_deg == pytest.approx(107.0)
    assert not run.adapter.held and not run.adapter.buttons
    turns = [call.args[1] for call in camera.call_args_list]
    assert turns[:4] == [0] * 4
    assert sum(turns[4:8]) == -sign * 90 * beach._SURVEY_PX_PER_DEG
    assert sum(turns[8:]) == sign * 90 * beach._SURVEY_PX_PER_DEG
    assert sum(call.args[2] for call in camera.call_args_list[:4]) == -beach._LEVEL_DY
    assert sum(turns) == 0 and run.heading.patrol_yaw_deg == 0
    assert len(captures) == run.detector.detect.call_count == 5
    assert captures[0] >= beach._SURVEY_SETTLE_S
    assert captures[-1] - captures[0] == pytest.approx(1.0)
    run._pursue.assert_not_called()


@pytest.mark.parametrize("hazard", ["lane", "snow", "reef"])
def test_stopped_survey_never_starts_lateral_motion_on_hazard(run, blank, hazard):
    run.options = replace(run.options, contour_patrol=True)
    run._walk("forward")
    run._search_lane_clear = Mock(return_value=hazard != "lane")
    if hazard == "snow":
        blank[160:540, 380:900] = (213, 235, 243)
    if hazard == "reef":
        run.detector.detect.return_value = [target(14, 600, 450)]
    assert not run._survey_shoal("right", None)
    assert run.adapter.events == [("down", ord("W")), ("up", ord("W"))]
    assert not run.adapter.held
    assert run.detector.detect.call_count >= 1
    assert abs(run.heading.total_yaw_deg) < 0.1


@pytest.mark.parametrize("side", ["left", "right"])
def test_stopped_survey_interrupt_does_not_move_or_turn_after_stop(run, blank, camera, side):
    run._walk("forward")
    run.rt.capture.side_effect = [blank, TaskStopped("manual")]
    with pytest.raises(TaskStopped):
        run._survey_shoal(side, None)
    assert not run.adapter.held and not run.adapter.buttons
    assert camera.call_count == 5
    assert abs(run.heading.total_yaw_deg) == pytest.approx(22.5, abs=0.05)


@pytest.mark.parametrize("matched", [True, False])
def test_contour_survey_uses_edge_hit_even_without_repeat(run, blank, camera, matched):
    run._pursue = Mock()
    hits = iter([[target(1, 1235)], [target(1, 1220)] if matched else []])
    run.detector.detect.side_effect = lambda *args, **kwargs: next(hits, [])
    run.last_ocean_mask = np.full((720, 1280), 255, np.uint8)
    assert run._survey_shoal("right", target(2, 896))
    assert run._pursue.call_args.args[0].center == (1235, 360)
    assert run.detector.detect.call_count == 1
    assert run.heading.total_yaw_deg == 0


def test_overhead_langoustine_retains_bearing_past_an_unrelated_crab(run, blank):
    run._pursue = Mock()
    run._segment = Mock(return_value=np.full((192, 320), beach.SEG_SHALLOW_SHOAL, np.uint8))
    run._coastal_masks = Mock(return_value=None)
    hint = target(5, 740, 246)  # About 30 degrees to the right in the overhead view.
    crab = target(1, 400, 250)
    lang = target(6, 650, 185)
    run.detector.detect.return_value = [crab]
    def localized(frame, center, **kwargs):
        return [lang] if abs(center[0] - 640) < 80 else []

    run.detector.detect_crop.side_effect = localized
    assert run._survey_shoal("right", hint)
    assert run._pursue.call_args.args[0] == lang
    assert run.heading.total_yaw_deg == pytest.approx(30, abs=1)


@pytest.mark.parametrize("second_hit", [None, target(2, 649), target(1, 910)])
def test_survey_does_not_wait_for_another_crab(run, blank, camera, second_hit):
    run._pursue = Mock()
    detections = iter([[target(1, 640)], [second_hit] if second_hit else []])
    run.detector.detect.side_effect = lambda *args, **kwargs: next(detections, [])

    assert run._survey_sample(blank)
    assert run.detector.detect.call_count == 1
    run._pursue.assert_called_once_with(target(1, 640), blank, status_due=True)
    camera.assert_not_called()


def test_survey_accepts_a_qualified_lobster_on_its_first_frame(run, blank):
    lobster = target(10)
    run._pursue = Mock()
    run.detector.detect.return_value = [target(1, 660), lobster]

    assert run._survey_sample(blank)

    run.detector.detect.assert_called_once()
    run.rt.capture.assert_not_called()
    run._pursue.assert_called_once_with(lobster, blank, status_due=True)


def test_survey_keeps_first_urchin_before_a_later_crab(run, blank, camera):
    weak_urchin = replace(target(3), confidence=0.55)
    crab = target(1, 650)
    frames = [blank.copy(), blank.copy()]
    run.rt.capture.side_effect = frames
    run.detector.detect.side_effect = [[weak_urchin], [crab], [crab]]
    run._pursue = Mock()

    assert run._survey_sample(blank)

    run._pursue.assert_called_once_with(weak_urchin, blank, status_due=True)
    camera.assert_not_called()


def test_survey_chooses_a_single_target_when_multiple_visible(run, blank):
    run.detector.detect.side_effect = [[target(1), target(3)], [], [], []]
    run._pursue = Mock()

    assert run._survey_sample(blank)
    run._pursue.assert_called_once()
    assert run.detector.detect.call_count == 1


def test_level_sweep_stops_rotating_on_the_first_crab(run, blank, camera):
    candidate, confirmed = target(1, 630), target(1, 650)
    frames = [blank.copy() for _ in range(4)]
    run.rt.capture.side_effect = frames
    run._pursue = Mock()

    def detect(frame, **kwargs):
        if frame is frames[0]:
            assert camera.call_count == 1
            return []
        assert camera.call_count == 2
        assert not run.adapter.held
        if frame is frames[1]:
            return [candidate]
        return [confirmed] if frame is frames[3] else []

    run.detector.detect.side_effect = detect

    assert run._sweep_level(90 * beach._SURVEY_PX_PER_DEG, 1.0)

    assert camera.call_count == 2
    assert run.heading.total_yaw_deg == pytest.approx(12)
    run._pursue.assert_called_once_with(candidate, frames[1], status_due=True)


def test_contour_survey_stops_on_popup(run, blank):
    run._blocked = Mock(return_value=True)
    run._walk("forward")
    with pytest.raises(beach._Abort):
        run._survey_shoal("left", None)
    assert not run.adapter.held
    run.detector.detect.assert_not_called()


@pytest.mark.parametrize("pier_present", [False, True])
def test_contour_tracks_open_water_like_fishing_even_on_a_wide_shoal(run, blank, monkeypatch, pier_present):
    from obsyc.agent.action import coastal_fishing as fishing

    ocean = np.zeros((720, 1280), np.uint8)
    ocean[:, 960:] = 255
    pier = np.zeros_like(ocean)
    if pier_present:
        pier[35:135, 400:] = 255
    run.options = beach._Options.parse({"patrol_only": True, "patrol_direction": "ccw"})
    run._segment = Mock(side_effect=AssertionError("beach_seg must not choose the patrol lane"))
    run._return_to_sand = Mock(side_effect=AssertionError("no dry sand waypoint"))
    run._contour_frame = Mock(side_effect=[blank, blank, TaskStopped("end")])
    monkeypatch.setattr(beach, "segment_coastal_scene", lambda *args, **kwargs: (ocean, pier))
    trace = Mock(wraps=beach.plan_coastal_contour_2d)
    monkeypatch.setattr(beach, "plan_coastal_contour_2d", trace)
    with pytest.raises(TaskStopped):
        run.run()
    water, side = trace.call_args.args
    assert np.array_equal(water, fishing.extend_ocean_with_surf(blank, ocean, pier_mask=pier))
    assert side == "right"
    opts = trace.call_args.kwargs
    assert opts["pier_mask"] is (pier if pier_present else None)
    assert opts["desired_offset_px"] == 55.0
    assert opts["pier_extra_pad_px"] == 52.0 and opts["allow_pier_only"]
    assert opts["preview_px"] == 280 and opts["lookahead_px"] == (135 if pier_present else 165)
    from obsyc.agent.action.coastal_patrol import steering
    from obsyc.agent.beachcombing import lane_settings
    assert beach.fishing_contour_options is lane_settings.fishing_contour_options
    assert beach.contour_2d_steer_step is steering._contour_2d_steer_step
    assert ("down", beach.VK_LSHIFT) not in run.adapter.events
    if not pier_present:
        assert fishing.plan_coastal_contour_2d(water, side, **opts).bearing_deg > 30


def test_contour_patrol_only_skips_hint_and_survey(run, blank, monkeypatch):
    run.options = beach._Options(patrol_only=True, contour_patrol=True, record_harvest=False)
    ocean = np.zeros((720, 1280), np.uint8)
    ocean[:, 725:] = 255
    monkeypatch.setattr(beach, "segment_coastal_scene", lambda *args, **kwargs: (ocean, None))
    monkeypatch.setattr(beach, "coastal_scene_motion", lambda *args, **kwargs: 12.0)
    monkeypatch.setattr(beach.StaticStallDetector, "stalled", lambda *args, **kwargs: False)
    run._survey_shoal = Mock()
    run._status = Mock()
    run._segment = Mock(return_value=None)
    run._contour_frame = Mock(side_effect=[blank] * 120 + [TaskStopped("stop")])
    with pytest.raises(TaskStopped):
        run.run()
    assert run.side == "right" and not run.adapter.held
    run._survey_shoal.assert_not_called()
    run.detector.detect.assert_not_called()
    assert ("down", beach.VK_LSHIFT) not in run.adapter.events


@pytest.mark.parametrize("motion", [0.0, 10.0])
def test_contour_clock_includes_inference_while_walking_only(run, blank, motion, monkeypatch):
    ocean = np.zeros((720, 1280), np.uint8)
    ocean[:, 725:] = 255
    run.options = beach._Options(contour_patrol=True, record_harvest=False)
    monkeypatch.setattr(beach, "coastal_scene_motion", lambda *args, **kwargs: motion)
    monkeypatch.setattr(beach.StaticStallDetector, "stalled", lambda *args, **kwargs: False)
    def slow_coastal_scene(*args, **kwargs):
        run.rt.sleep(0.16)
        return ocean, None

    monkeypatch.setattr(beach, "segment_coastal_scene", slow_coastal_scene)
    run._segment = Mock(side_effect=AssertionError("no beach segmentation while cruising"))
    run._status = Mock()
    run._contour_frame = Mock(side_effect=[blank] * 33 + [TaskStopped("end")])
    run._survey_shoal = Mock(side_effect=TaskStopped("survey"))
    run._ensure_tongs = Mock(return_value=True)
    with pytest.raises(TaskStopped):
        run.run()
    if motion:
        run._survey_shoal.assert_called_once_with("right", None)
        assert 5.0 < beach.task_time.monotonic() < 6.5
    else:
        run._survey_shoal.assert_not_called()
    assert not run.adapter.held


@pytest.mark.parametrize("kind", [1, 4])
def test_fish_shadow_cannot_start_a_survey_chase(run, blank, kind):
    run._pursue = Mock()
    run.detector.detect.return_value = [target(13, 865), target(kind, 865)]
    assert not run._survey_shoal("right", None)
    run._pursue.assert_not_called()


def test_snow_guard_stops_forward_search_even_when_segmenter_reports_sand(run, blank):
    run.options = beach._Options.parse({"continuous_patrol": True})
    run._walk("forward")
    blank[180:470, 420:860] = (213, 235, 243)
    run._chase_ground = Mock(return_value=np.full((192, 320), SEG_BEACH_SAND, np.uint8))
    state = beach._ChaseState(target(1))
    assert run._next_chase_frame(state, searching=True) is blank
    assert not run._held("forward")
    assert not run._search_lane_clear(blank, ("forward",))
    run._chase_ground.assert_not_called()
    assert run._filter_detections([target(1)], blank) == []


@pytest.mark.parametrize("keys", [("forward",), ("forward", "left"), ("forward", "right")])
def test_lost_runner_brakes_on_dry_lane_before_crossing_into_snow(run, blank, keys):
    run.options = replace(run.options, contour_patrol=True, continuous_patrol=True)
    mask = np.full((192, 320), SEG_BEACH_SAND, np.uint8)
    run._chase_ground = Mock(return_value=mask)
    run._coastal_masks = Mock(return_value=None)
    assert not run._search_lane_clear(blank, keys, lost_runner=True)
    run._coastal_masks.assert_not_called()
    assert run._search_lane_clear(blank, keys)
    assert run._search_lane_clear(blank, ("backward",), lost_runner=True)
    mask[35:94, 74:90] = SEG_SHALLOW_SHOAL
    assert run._search_lane_clear(blank, keys, lost_runner=True)


def test_lost_runner_stops_both_keys_on_second_dry_miss(run, blank):
    run.options = replace(run.options, contour_patrol=True, continuous_patrol=True)
    run._chase_ground = Mock(return_value=np.full((192, 320), SEG_BEACH_SAND, np.uint8))
    run._coastal_masks = Mock(return_value=None)
    state = beach._ChaseState(target(1, 680, 350))
    state.misses = 1
    plan = run._plan_chase(state, prompt=False)
    assert run._apply_chase_plan(blank, state, plan, prompt=False) == "continue"
    assert run._held("forward")
    run._walk("forward", "right")
    state.misses = 2
    plan = run._plan_chase(state, prompt=False)
    assert run._apply_chase_plan(blank, state, plan, prompt=False) == "abort"
    assert not run.adapter.held and not run.adapter.buttons and run.taps == 0


def test_snow_guard_keeps_foam_streaks_and_sand_passable(blank):
    blank[:] = (120, 155, 226)
    blank[260:295] = (231, 233, 240)
    assert not beach.snow_ahead(blank, 420)
    blank[130:480, :638] = (217, 238, 245)
    assert not beach.snow_ahead(blank, 420)
    blank[130:480, 638:] = (217, 238, 245)
    assert beach.snow_ahead(blank, 420)


@pytest.mark.parametrize("cue", [False, True])
def test_snow_during_slow_detection_brakes_before_checking_prompt(run, blank, yellow, cue):
    from threading import Event

    release = Event()
    run.options = replace(run.options, contour_patrol=True)
    crab = target(1, 650, 455)
    fresh = (yellow if cue else blank).copy()
    fresh[140:510, 420:541] = fresh[140:510, 739:860] = (213, 235, 243)

    def capture():
        if run.rt.capture.call_count == 1:
            return blank
        assert run._held("forward")
        release.set()
        return fresh

    def detect(*args, **kwargs):
        assert release.wait(2)
        return [crab]

    run.rt.capture.side_effect = capture
    run.detector.detect.side_effect = detect
    assert run._approach(crab, blank, prompt=False) is (fresh if cue else None)
    assert not run.adapter.held and run.taps == int(cue)
    assert run.matched == run.missed == 0


def test_snow_blocks_probe_and_verified_sand_return_before_inference(run, blank, monkeypatch):
    ocean = np.zeros((720, 1280), np.uint8)
    ocean[:90] = 255
    blank[160:355, 420:860] = (213, 235, 243)
    run._contour_frame = Mock(return_value=blank)
    run._coastal_masks = Mock()
    assert run._probe_outer_water(ocean, None)
    assert not run.adapter.held
    run._coastal_masks.assert_not_called()
    run._walk("forward")
    segment = Mock()
    monkeypatch.setattr(beach, "segment_coastal_scene", segment)
    assert not run._approach_outer_edge(beach.CoastalAdaptiveTracker(), "right", allow_sand=True)
    segment.assert_not_called()
    assert not run.adapter.held


def test_continuous_route_loss_retries_without_resetting_stats_or_direction(run, blank):
    run.options = beach._Options.parse({"continuous_patrol": True})
    run.patrol_dir = "ccw"
    run.catches, run.taps, run.unconfirmed = 2, 4, 2
    run._contour_view = Mock()
    run._contour_frame = Mock(return_value=blank)
    run._sync_sprint = Mock()
    run._walk("forward")
    run._follow_contour = Mock(side_effect=[
        beach._RouteLost("lost"), beach._RouteLost("stalled"), TaskStopped("manual stop"),
    ])
    with pytest.raises(TaskStopped, match="manual stop"):
        run._contour_patrol()
    assert run._follow_contour.call_count == 3 and not run.adapter.held
    assert run.side == "right" and beach.task_time.monotonic() == 4
    assert (run.catches, run.attempts, run.unconfirmed) == (2, 4, 2)


@pytest.mark.parametrize("continuous,exc", [(False, beach._RouteLost("lost")), (True, beach._Abort("unsafe"))])
def test_no_continuous_retry_on_unsafe_or_normal_patrol(run, blank, continuous, exc):
    run.options = beach._Options.parse({"continuous_patrol": continuous})
    run._contour_view = Mock()
    run._contour_frame = Mock(return_value=blank)
    run._sync_sprint = Mock()
    run._follow_contour = Mock(side_effect=[exc])
    with pytest.raises(type(exc)):
        run._contour_patrol()
    run._follow_contour.assert_called_once()


def test_shoal_recovery_requires_broad_clear_lane_from_sand(blank):
    ocean = np.zeros((720, 1280), np.uint8)
    mask = np.full((192, 320), SEG_BEACH_SAND, np.uint8)
    assert not beach.level_coast_from_sand(blank, ocean, None, mask)
    mask[33:68] = SEG_SHALLOW_SHOAL
    assert beach.level_coast_from_sand(blank, ocean, None, mask)
    assert not beach.level_coast_from_sand(blank, ocean, np.full_like(ocean, 255), mask)
    mask[33:68, 110:145] = SEG_OTHER
    assert not beach.level_coast_from_sand(blank, ocean, None, mask)


@pytest.mark.parametrize("side", ["right", "left"])
def test_pier_exit_needs_clear_center_water_sand_and_correct_side(blank, side):
    ocean = np.zeros((720, 1280), np.uint8)
    ocean[100:190, 575:748] = 255
    blank[ocean > 0] = (194, 178, 94)
    mask = np.full_like(ocean, SEG_BEACH_SAND)
    mask[ocean > 0] = SEG_DEEP_OCEAN
    pier = np.zeros_like(ocean)
    flank = slice(765, 1160) if side == "right" else slice(120, 515)
    pier[100:280, flank] = 255
    assert beach.level_pier_exit_ahead(blank, ocean, pier, mask, side)
    opposite = "left" if side == "right" else "right"
    assert not beach.level_pier_exit_ahead(blank, ocean, pier, mask, opposite)
    assert not beach.level_pier_exit_ahead(blank, np.zeros_like(ocean), pier, mask, side)
    assert not beach.level_pier_exit_ahead(blank, ocean, pier, np.full_like(mask, SEG_BEACH_SAND), side)
    mixed = np.maximum(pier, pier[:, ::-1])
    assert not beach.level_pier_exit_ahead(blank, ocean, mixed, mask, side)
    pier[55:96, 603:714] = 255
    assert beach.level_pier_exit_ahead(blank, ocean, pier, mask, side)
    pier[96:203, 681:690] = 255
    assert not beach.level_pier_exit_ahead(blank, ocean, pier, mask, side)
    pier[96:203, 681:690] = 0
    ocean[100:190, 633:636] = 0
    assert not beach.level_pier_exit_ahead(blank, ocean, pier, mask, side)
    ocean[100:190, 633:636] = 255
    pier[300, 710] = 255
    assert not beach.level_pier_exit_ahead(blank, ocean, pier, mask, side)
    pier[300, 710] = 0
    blank[220:340, 510:765] = (217, 238, 245)
    assert not beach.level_pier_exit_ahead(blank, ocean, pier, mask, side)


@pytest.mark.parametrize("retries,views,dx", [(0, 12, 450), (1, 20, 270)])
def test_continuous_open_coast_search_refines_only_on_retry(run, blank, camera, monkeypatch, retries, views, dx):
    run.options = replace(run.options, continuous_patrol=True, contour_patrol=True)
    run._route_retries = retries
    water = np.zeros((720, 1280), np.uint8)
    run._contour_frame = Mock(return_value=blank)
    run._segment = Mock(return_value=None)
    monkeypatch.setattr(beach, "segment_coastal_scene", lambda *a, **kw: (water, None))
    assert not run._find_outer_water(beach.CoastalAdaptiveTracker(), "left")
    assert run.detector.detect.call_count == views
    run.detector.detect_crop.assert_not_called()
    assert [c.args[1] for c in camera.call_args_list if c.args[1]] == [-dx] * (views - 1)
    assert not run.adapter.held and not run.adapter.buttons


def test_pier_scan_finds_narrow_gap_and_holds_for_second_view(run, blank, camera, monkeypatch):
    run.options = replace(run.options, continuous_patrol=True, contour_patrol=True)
    water = np.zeros((720, 1280), np.uint8)
    pier = np.zeros_like(water)
    pier[100:260, 775:1090] = 255
    run._contour_frame = Mock(return_value=blank)
    run._segment = Mock(return_value=np.full((192, 320), SEG_BEACH_SAND, np.uint8))
    monkeypatch.setattr(beach, "segment_coastal_scene", lambda *a, **kw: (water, pier))
    monkeypatch.setattr(beach, "level_pier_exit_ahead", Mock(side_effect=[False, True, False, True, True]))
    assert run._find_outer_water(beach.CoastalAdaptiveTracker(), "right") == "sand"
    assert run._contour_frame.call_count == 5
    assert [c.args[1] for c in camera.call_args_list if c.args[1]] == [135, 135]
    assert not run.adapter.held


def test_distant_surf_from_snow_requires_sand_and_two_masks(blank):
    ocean = np.zeros((720, 1280), np.uint8)
    mask = np.full((192, 320), SEG_BEACH_SAND, np.uint8)
    blank[:65] = (194, 178, 94)
    ocean[:65] = 255
    assert not beach.level_coast_from_sand(blank, ocean, None, mask)
    mask[:16] = SEG_DEEP_OCEAN
    assert beach.level_coast_from_sand(blank, ocean, None, mask)
    assert not beach.level_coast_from_sand(blank, np.zeros_like(ocean), None, mask)
    assert not beach.level_coast_from_sand(blank, ocean, ocean, mask)
    mask[33:65] = SEG_OTHER
    assert not beach.level_coast_from_sand(blank, ocean, None, mask)


def test_wet_chase_rejoins_fishing_contour_without_dry_sand(run, blank):
    run.options = beach._Options.parse({})
    run.patrol_dir = "ccw"
    run._segment = Mock(return_value=np.full((192, 320), SEG_SHALLOW_SHOAL, dtype=np.uint8))
    run._return_to_sand = Mock(side_effect=AssertionError("must not seek a dry waypoint"))
    run._approach = Mock(return_value=None)
    run._confirm = Mock(return_value=None)
    for _ in range(4):
        run._chase_ground(blank)
    run._pursue(target(1), blank)
    run._contour_view = Mock()
    run._contour_rejoin()
    assert not run.sand_return.pending and run.side == "right"
    run._contour_view.assert_called_once_with(0, down=True)
    run._return_to_sand.assert_not_called()


def test_contour_horizon_probe_checks_pier_and_stops_on_reacquisition(run, blank):
    ocean = np.zeros((720, 1280), np.uint8)
    ocean[:90, :] = 255
    assert not run._probe_outer_water(ocean, np.full_like(ocean, 255))
    run.last_ocean_mask = np.full_like(ocean, 255)
    run._coastal_masks = Mock(return_value=None)
    assert run._probe_outer_water(ocean, None)
    assert not run.adapter.held and run._coastal_masks.call_count == 1


@pytest.mark.parametrize("appears_at", [1, 2, 3, 4, 5])
def test_shoal_survey_pursues_on_first_frame_during_stopped_look(run, blank, appears_at):
    run._walk("forward")
    run._pursue = Mock()
    first, confirmation = blank.copy(), blank.copy()
    run.rt.capture.side_effect = [blank] * (appears_at - 1) + [first, confirmation]

    run._search_lane_clear = Mock(return_value=True)
    def detect(frame, **kwargs):
        assert not run.adapter.held
        run.rt.sleep(0.16)
        if frame is first:
            return [target(1, 525)]
        return [target(1, 533)] if frame is confirmation else []

    run.detector.detect.side_effect = detect
    assert run._survey_shoal("right", None)
    assert run.rt.capture.call_count == appears_at
    run._pursue.assert_called_once()
    assert run._pursue.call_args.args[1] is first
    assert not run.adapter.held
    assert run.heading.total_yaw_deg == pytest.approx(-22.5 * (appears_at - 1), abs=0.05)


def test_shoal_survey_accepts_edge_hit_at_deadline_once(run, blank):
    run._pursue = Mock()

    def detect(frame, **kwargs):
        run.rt.sleep(0.30)
        return [target(1, 1235)] if run.detector.detect.call_count >= 4 else []

    run.detector.detect.side_effect = detect
    assert run._survey_shoal("right", None)
    assert run.detector.detect.call_count == 4
    run._pursue.assert_called_once()


def test_shoal_survey_respects_stop_during_longer_look(run, blank):
    run._walk("forward")
    run.rt.capture.side_effect = [blank] * 3 + [TaskStopped("cancelled")]
    run._pursue = Mock()
    with pytest.raises(TaskStopped, match="cancelled"):
        run._survey_shoal("right", None)
    assert not run.adapter.held and not run.adapter.buttons
    run._pursue.assert_not_called()


@pytest.mark.parametrize("side,sign", [("right", -1), ("left", 1)])
def test_new_harvest_sweeps_one_ring_without_walking_or_rejoining_early(run, blank, camera, side, sign):
    run.options = replace(run.options, max_catches=3, contour_patrol=True)
    run.catches = 1
    run._walk("forward")

    def detect(frame, **kwargs):
        assert not run.adapter.held and not run.adapter.buttons
        run.rt.sleep(0.135)
        return []

    run.detector.detect.side_effect = detect
    run._scan_after_harvest(side, 0)
    assert [c.args[1:] for c in camera.call_args_list] == [(sign * 90, 0)] * 60
    assert beach.task_time.monotonic() >= 60 * 0.135
    assert run.heading.total_yaw_deg == pytest.approx(sign * 360)
    assert run.heading.patrol_yaw_deg == 0
    assert run.detector.detect.call_count == 60
    run.rt.log.assert_not_called()


@pytest.mark.parametrize("side,sign", [("right", -1), ("left", 1)])
def test_continuous_empty_sweeps_budget_one_full_pass_per_heading(run, camera, side, sign):
    run.options = replace(run.options, max_catches=3, contour_patrol=True, continuous_patrol=True)
    run.catches = 1

    def detect(frame, **kwargs):
        run.rt.sleep(.37)
        return []

    run.detector.detect.side_effect = detect
    run._scan_after_harvest(side, 0)
    turns = [c.args[1] for c in camera.call_args_list]
    assert turns == [sign * 675] * 8
    assert sum(turns) == sign * 5400
    assert not run.adapter.held and run.heading.patrol_yaw_deg == 0
    camera.reset_mock()
    assert not run._sweep_level(sign * 1350, 1.0)
    assert len(camera.call_args_list) == 4
    assert sum(c.args[1] for c in camera.call_args_list) == sign * 1350
    assert run.detector.detect.call_count == 12
    run.detector.detect_crop.assert_not_called()


@pytest.mark.parametrize("dx,seconds,largest", [(-1350, 1., 338), (5400, 1.6, 675), (-1350, .24, 420)])
def test_continuous_very_slow_surveys_keep_bearings_and_fine_directed_scans(run, camera, dx, seconds, largest):
    run.options = replace(run.options, contour_patrol=True, continuous_patrol=True)

    def detect(frame, **kwargs):
        run.rt.sleep(.51)
        return []

    run.detector.detect.side_effect = detect
    assert not run._sweep_level(dx, seconds)
    turns = [call.args[1] for call in camera.call_args_list]
    assert sum(turns) == dx
    assert max(map(abs, turns)) == largest
    assert run.detector.detect.call_count == len(turns)
    assert not run.adapter.held and not run.adapter.buttons


@pytest.mark.parametrize("dx", [-1354, 564, -12, 170])
def test_continuous_hint_approaches_quickly_and_samples_final_bearing(run, camera, dx):
    run.options = replace(run.options, continuous_patrol=True, contour_patrol=True)
    run._survey_sample = Mock(return_value=False)
    assert not run._sweep_level(dx, .24, follow_langoustine=True)
    turns = [call.args[1] for call in camera.call_args_list]
    assert sum(turns) == dx and len(turns) <= 4
    assert max(map(abs, turns)) <= 450
    assert abs(turns[-1]) <= 90
    assert run._survey_sample.call_count == len(turns)
    assert run._survey_sample.call_args.kwargs["langoustine_yaw"] == 0


def test_continuous_ring_stops_turning_on_first_crab(run, camera):
    run.options = replace(run.options, max_catches=3, contour_patrol=True, continuous_patrol=True)
    run.catches = 1
    crab = target(1, 650, 450)
    run._pursue = Mock()

    def detect(frame, **kwargs):
        call = run.detector.detect.call_count
        run.rt.sleep(.37 if call <= 2 else .08)
        return [crab] if call >= 4 else []

    run.detector.detect.side_effect = detect
    run._scan_after_harvest("right", 0)
    assert [c.args[1] for c in camera.call_args_list] == [-675] * 4
    assert run.detector.detect.call_count == 4
    run._pursue.assert_called_once()


@pytest.mark.parametrize("confirmed,maximum,expected_views", [(False, 3, 0), (True, 1, 0), (True, 3, 60)])
def test_only_confirmed_catch_below_limit_earns_a_scan(run, yellow, confirmed, maximum, expected_views):
    run.options = replace(run.options, max_catches=maximum, contour_patrol=True)
    run._approach = Mock(return_value=yellow)
    run._confirm = _mock_reward(run) if confirmed else Mock(return_value=None)
    run._pursue(target(3), yellow)
    run._scan_after_harvest("right", 0)
    assert run.catches == int(confirmed)
    assert run.detector.detect.call_count == expected_views


def test_ring_stops_on_target_and_repeats_only_for_a_new_harvest(run, blank):
    run.options = replace(run.options, max_catches=5, contour_patrol=True)
    run.catches = 1
    run.detector.detect.side_effect = [[], [target(10)], [target(2)], [target(2, 653)]]

    def pursue(hit, frame, **kwargs):
        if hit.class_id == 10:
            run.catches += 1

    run._pursue = Mock(side_effect=pursue)
    run._scan_after_harvest("right", 0)
    assert [c.args[0].class_id for c in run._pursue.call_args_list] == [10, 2]
    assert run.catches == 2
    assert run.detector.detect.call_count == 3
    assert run.segmenter.segment.call_count == 2
    assert run.heading.total_yaw_deg == pytest.approx(-18)


def test_ring_aborts_on_popup_without_input_or_chase(run, blank):
    run.options = replace(run.options, max_catches=3, contour_patrol=True)
    run.catches = 1
    run._blocked.side_effect = [False, True]
    run._pursue = Mock()
    with pytest.raises(beach._Abort):
        run._scan_after_harvest("right", 0)
    assert not run.adapter.held and not run.adapter.buttons
    run._pursue.assert_not_called()


@pytest.mark.parametrize("fault,expected", [(TaskStopped("stop"), "stopped"), (RuntimeError("boom"), "interrupted")])
def test_run_reports_exit_even_before_first_catch_and_recognizes_incomplete_run(run, tmp_path, fault, expected):
    run.summary_path = tmp_path / "summary.json"
    beach.write_json(run.summary_path, {"status": "running", "catches": 7})
    run._ensure_tongs = Mock(return_value=True)
    run._level = Mock()
    run._patrol = Mock(side_effect=fault)
    with pytest.raises(type(fault)):
        run.run()
    messages = [c.args[0] for c in run.rt.log.call_args_list]
    assert "7 只" in messages[0] and "复追 18%" in messages[1] and "收获 0 只" in messages[-1]
    assert run.rt.log.call_args.kwargs["after_stop"]
    data = beach.read_json(run.summary_path)
    assert data["status"] == expected and data["catches"] == 0
    assert ("手动停止" if expected == "stopped" else "RuntimeError") in data["reason"]


@pytest.mark.parametrize("status", ["completed", "stopped", "interrupted", "exception"])
def test_exit_frame_uses_last_good_capture_without_recapturing_or_leaking_uid(run, tmp_path, blank, status):
    from obsyc.agent.diagnostics import diagnostic_image
    run.summary_path = tmp_path / "summary.json"
    run._exit_frame = beach.ExitFrame(tmp_path)
    run._ensure_tongs = Mock(return_value=True)
    run._level = Mock()
    last = np.full_like(blank, 210)
    run.rt.capture.side_effect = [blank, last, AssertionError("must not capture after stop")]

    def patrol():
        run._frame()
        # A masked checkpoint exists even if the process is killed before cleanup.
        assert run._exit_frame.path.is_file()
        assert beach.read_json(run.summary_path)["screenshot"] == run._exit_frame.path.name
        run._frame()
        if status == "stopped":
            raise TaskStopped("stop")
        if status == "interrupted":
            raise beach._Abort("blocked")
        if status == "exception":
            raise RuntimeError("broken")
        run.catches = run.taps = 1

    run._patrol = patrol
    if status in ("stopped", "exception"):
        with pytest.raises(TaskStopped if status == "stopped" else RuntimeError):
            run.run()
    else:
        assert run.run() is (status == "completed")
    data = beach.read_json(run.summary_path)
    assert data["status"] == ("interrupted" if status == "exception" else status)
    assert data["frames"] == run.rt.capture.call_count == 2
    assert data["screenshot"] in run.rt.log.call_args.args[0]
    assert data["rechase_confidence_percent"] == 18
    saved = cv2.imdecode(np.fromfile(tmp_path / data["screenshot"], dtype=np.uint8), cv2.IMREAD_COLOR)
    _, boxes = diagnostic_image(last, full_frame=True)
    assert saved[0, 0].mean() == pytest.approx(210, abs=2)
    assert boxes and all(saved[y + h // 2, x + w // 2].max() < 4 for x, y, w, h in boxes)
    assert last.min() == 210 and len(list(tmp_path.glob("*.jpg"))) == 1


def test_screenshot_io_failure_does_not_swallow_original_error(run, blank, tmp_path, monkeypatch):
    run._exit_frame = beach.ExitFrame(tmp_path)
    monkeypatch.setattr("obsyc.agent.beachcombing.recording.save_image", Mock(side_effect=OSError("disk full")))
    run._ensure_tongs = Mock(return_value=True)
    run._level = Mock()
    run._patrol = lambda: run._frame()
    run.rt.capture.side_effect = [blank, TaskStopped("stop")]
    with pytest.raises(TaskStopped, match="stop"):
        run.run()
    assert "保存退出帧失败" in run.rt.log.call_args.args[0]


def test_beach_exit_retention_only_trims_managed_images(tmp_path, monkeypatch):
    from obsyc.agent.beachcombing import recording
    images = [tmp_path / f"20261221-120000-{i:06d}.jpg" for i in range(16)]
    for image in images:
        image.write_bytes(b"img")
    extra = tmp_path / "personal.jpg"
    extra.write_bytes(b"unrelated")
    recording._trim_frames(images[-1])
    assert [p for p in images if p.exists()] == images[-12:]
    monkeypatch.setattr(recording, "_MAX_BYTES", 7)
    recording._trim_frames(images[-1])
    assert [p for p in images if p.exists()] == images[-2:]
    assert extra.read_bytes() == b"unrelated"


def test_repeated_debug_logs_cannot_hide_clamps_or_flood_disk(run, blank):
    run.options = replace(run.options, debug=True)
    for _ in range(300):
        run._detail("寻岸")
    assert run.rt.log.call_count == 2
    for i in range(300):
        run._trace(f"追捕 {i}")
    assert run.rt.log.call_count <= 40 and run._suppressed_details >= 560
    run._last_approach_target = target(1)
    run._catch(blank, clawed=False)
    run._confirm(blank, allow_rechase=True)
    assert "两帧均未匹配" in run.rt.log.call_args.args[0]
    run._detail_window = 0
    run._detail("寻岸")
    assert run.rt.log.call_args.args[0] == "寻岸"


def test_extra_lost_target_images_are_spaced_and_bounded(run, blank):
    run.options = replace(run.options, debug=True)
    run._approach = Mock(return_value=None)
    for _ in range(6):
        run._pursue(target(1), blank)
        run._pursue(target(1), blank)
        run.rt.sleep(61)
    assert run.rt.diagnostic.call_count == 3


@pytest.mark.parametrize("direction,side,sign", [("ccw", "right", 1), ("cw", "left", -1)])
@pytest.mark.parametrize("after_pitch", ["clear", "frontal_flash", "blocked_flash", "dry_sand", "mixed_sand"])
def test_wide_shoal_rejoin_uses_level_view_before_giving_up(
    run, blank, camera, monkeypatch, direction, side, sign, after_pitch,
):
    run.options = beach._Options.parse({"patrol_only": True, "patrol_direction": direction})
    run.patrol_dir = direction
    run.catches = 4
    shoal = np.full((192, 320), SEG_SHALLOW_SHOAL, np.uint8)
    run._segment = Mock(return_value=shoal)
    run._sync_sprint = Mock()
    run._return_to_sand = Mock(side_effect=AssertionError("no dry sand detour"))
    water = np.zeros((720, 1280), np.uint8)
    level = water.copy()
    level[170:320, 110:1170] = 255
    if after_pitch in ("dry_sand", "mixed_sand"):
        # From the treeline only a pale strip of open water clears the beach.
        level[:] = 0
        level[42:115, 160:1000] = 255
        blank[42:115, 160:1000] = (198, 159, 112)
        shoal[:] = SEG_BEACH_SAND
        if after_pitch == "mixed_sand":
            shoal[:52, :] = SEG_SHALLOW_SHOAL
            shoal[52:, 180:] = SEG_SHALLOW_SHOAL
    front = water.copy()
    front[180:400, 510:780] = 255
    edge = water.copy()
    edge[:, 900:] = 255
    if side == "left":
        edge = np.fliplr(edge).copy()
    saw_level = 0
    lowered_frames = 0
    advanced = False
    planned = False

    def scene(frame, **kwargs):
        nonlocal saw_level, lowered_frames, advanced
        last_pitch = next((c.args[2] for c in reversed(camera.call_args_list) if c.args[2]), 0)
        if last_pitch < 0:
            assert not run._held("forward")
            saw_level += 1
            lowered_frames = 0
            return (level if saw_level > 1 else water), None
        if saw_level:
            lowered_frames += 1
            if lowered_frames == 1 and after_pitch == "frontal_flash":
                return front, None
            if after_pitch == "blocked_flash":
                run._segment.return_value = None if lowered_frames == 1 else shoal
        if run._held("forward"):
            assert saw_level >= 3
            advanced = True
        return (edge if advanced else water), None

    def plan(mask, ocean_side, **opts):
        nonlocal planned
        assert advanced and ocean_side == side and np.array_equal(mask, edge)
        planned = True
        return SimpleNamespace(bearing_deg=0.0, preview_bearing_deg=0.0, dist_to_lane_px=0.0)

    def frame():
        if planned and run._held("forward"):
            raise TaskStopped("resumed")
        return blank

    monkeypatch.setattr(beach, "segment_coastal_scene", scene)
    monkeypatch.setattr(beach, "extend_ocean_with_surf", lambda _f, ocean, **kw: ocean)
    monkeypatch.setattr(beach, "plan_coastal_contour_2d", plan)
    run._contour_frame = Mock(side_effect=frame)
    with pytest.raises(TaskStopped, match="resumed"):
        run._contour_patrol()
    assert run.side == side and run.catches == 4
    assert saw_level == 3
    turns = [c.args[1] for c in camera.call_args_list if c.args[1]]
    assert turns and all(dx * sign > 0 for dx in turns)
    assert not run.sand_return.pending


@pytest.mark.parametrize("side, key", [("right", "A"), ("left", "D")])
def test_stalled_contour_steps_around_reef_toward_shoal(run, blank, monkeypatch, side, key):
    run.options = beach._Options(contour_patrol=True, continuous_patrol=True, record_harvest=False)
    run.heading.lock("ccw" if side == "right" else "cw")
    run._status = Mock()
    run._sync_sprint = Mock()
    run._contour_frame = Mock(side_effect=[blank] * 7 + [TaskStopped("end")])
    ocean = np.zeros((720, 1280), np.uint8)
    ocean[:, 725:] = 255
    if side == "left":
        ocean = np.fliplr(ocean).copy()
    monkeypatch.setattr(beach, "segment_coastal_scene", lambda *a, **kw: (ocean, None))
    monkeypatch.setattr(beach.StaticStallDetector, "stalled", lambda *a, **kw: True)
    run._scan_boxes = Mock(return_value=[BeachDetection(14, 0.86, (468, 180, 739, 457))])
    with pytest.raises(TaskStopped, match="end"):
        run._follow_contour(beach.CoastalAdaptiveTracker(), beach.SurveyClock())
    assert ("down", ord(key)) in run.adapter.events
    assert ("up", ord(key)) in run.adapter.events
    assert ("down", ord("D" if key == "A" else "A")) not in run.adapter.events


@pytest.mark.parametrize("hazard", ["deep", "ocean", "pier", "rock", "lost", "cleared", "stop"])
def test_reef_flank_rechecks_each_step_and_stops_at_hazards(run, blank, monkeypatch, hazard):
    water = np.zeros((720, 1280), np.uint8)
    pier = np.zeros_like(water)
    floor = np.full((192, 320), SEG_SHALLOW_SHOAL, np.uint8)
    if hazard == "deep":
        floor[116:122, 100:115] = SEG_DEEP_OCEAN
    elif hazard == "ocean":
        water[420:490, 380:470] = 255
    elif hazard == "pier":
        pier[410:440, 400:510] = 255
    monkeypatch.setattr(beach, "segment_coastal_scene", lambda *a, **kw: (water, pier))
    run._segment = Mock(return_value=None if hazard == "lost" else floor)
    run._contour_frame = Mock(return_value=blank)
    front = BeachDetection(14, 0.86, (468, 180, 739, 385))
    run._scan_boxes = Mock(return_value=[front, target(14, 430, 470)] if hazard == "rock" else [front])
    if hazard == "cleared":
        run._scan_boxes.side_effect = [[front], []]
    if hazard == "stop":
        run.rt.sleep.side_effect = TaskStopped("stop")
        with pytest.raises(TaskStopped):
            run._reef_flank(beach.CoastalAdaptiveTracker(), "right")
    else:
        run._reef_flank(beach.CoastalAdaptiveTracker(), "right")
    assert run.adapter.events.count(("down", ord("A"))) == int(hazard in ("cleared", "stop"))
    assert not run.adapter.held


def test_rejoin_leaves_a_close_reef_then_follows_the_original_side(run, blank, camera, monkeypatch):
    run.options = beach._Options.parse({"patrol_direction": "ccw", "patrol_only": True})
    run.patrol_dir = "ccw"
    run.catches = 1
    run._contour_frame = Mock(return_value=blank)
    run._sync_sprint = Mock()
    run._segment = Mock(return_value=np.full((192, 320), SEG_SHALLOW_SHOAL, np.uint8))
    run._record_path_step = Mock(side_effect=TaskStopped("resumed"))
    empty = np.zeros((720, 1280), np.uint8)
    edge = empty.copy()
    edge[:, 900:] = 255
    front = BeachDetection(14, 0.86, (583, 189, 829, 452))
    behind = BeachDetection(14, 0.86, (410, 362, 709, 697))
    safe_views = 0

    def detect(frame, **kw):
        nonlocal safe_views
        if run.adapter.events:
            return []
        pitch = next((c.args[2] for c in reversed(camera.call_args_list) if c.args[2]), 0)
        if pitch > 0 and camera.call_args.args[1]:
            safe_views += 1
            return [behind]
        return [front]

    def scene(frame, **kw):
        if run.adapter.events:
            assert safe_views >= 2
            return edge, None
        return empty, None

    run.detector.detect.side_effect = detect
    monkeypatch.setattr(beach, "segment_coastal_scene", scene)
    monkeypatch.setattr(beach, "extend_ocean_with_surf", lambda _f, ocean, **kw: ocean)
    monkeypatch.setattr(beach, "plan_coastal_contour_2d", lambda *args, **kw: SimpleNamespace(
        bearing_deg=0.0, preview_bearing_deg=0.0, dist_to_lane_px=0.0,
    ))
    with pytest.raises(TaskStopped, match="resumed"):
        run._follow_contour(beach.CoastalAdaptiveTracker(), beach.SurveyClock())
    assert run.side == "right" and run.catches == 1
    assert [evt for evt, _ in run.adapter.events][:3] == ["down", "up", "down"]


@pytest.mark.parametrize("hazard", ["deep", "pier", "water", "front", "grass", "snow", "flash", "cancel", "sighting"])
def test_reef_exit_checks_both_views_before_moving(run, blank, monkeypatch, hazard):
    rock = BeachDetection(14, 0.86, (410, 362, 709, 697))
    other = target(14, 680, 240)
    crab = replace(target(1, 470, 245), confidence=0.45)
    water = np.zeros((720, 1280), np.uint8)
    pier = np.zeros_like(water)
    ground = np.full((192, 320), SEG_SHALLOW_SHOAL, np.uint8)
    if hazard == "water":
        water[210:320, 570:690] = 255
    elif hazard == "pier":
        pier[200:230, 550:660] = 255
    elif hazard == "deep":
        ground[86:100, 120:150] = SEG_DEEP_OCEAN
    elif hazard == "grass":
        ground[52:94, 135:185] = SEG_OTHER
    elif hazard == "snow":
        blank[160:355, 420:860] = (213, 235, 243)
        ground[:] = SEG_BEACH_SAND
    run._segment = Mock(return_value=ground)
    run._contour_frame = Mock(return_value=blank)
    run.detector.detect.return_value = [rock, other] if hazard == "front" else [rock]
    if hazard == "flash":
        run.detector.detect.side_effect = [[rock], [rock, other]] * 9
    if hazard == "sighting":
        run.detector.detect.side_effect = [[rock], [rock, crab]]
    monkeypatch.setattr(beach, "segment_coastal_scene", lambda *args, **kw: (water, pier))
    monkeypatch.setattr(beach, "extend_ocean_with_surf", lambda *args, **kw: water)
    if hazard == "cancel":
        run._contour_frame.side_effect = [blank, TaskStopped("cancel")]
        with pytest.raises(TaskStopped, match="cancel"):
            run._leave_close_reef(beach.CoastalAdaptiveTracker(), "left")
    else:
        result = run._leave_close_reef(beach.CoastalAdaptiveTracker(), "left")
        if hazard == "sighting":
            assert isinstance(result, beach._RouteSight) and result.target is crab
        else:
            assert not result
    assert not run.adapter.events and run._contour_frame.call_count <= 18


@pytest.mark.parametrize("hazard", ["none", "sky", "pier", "inland", "side", "sand"])
def test_distant_water_across_dry_beach_needs_a_continuous_sea_band(blank, hazard):
    water = np.zeros((720, 1280), np.uint8)
    water[42:112, 260:830] = 255
    pier = np.zeros_like(water)
    ground = np.full((192, 320), SEG_BEACH_SAND, np.uint8)
    blank[water > 0] = (198, 159, 112)
    if hazard == "sky":
        blank[water > 0] = (250, 220, 185)
    elif hazard == "sand":
        blank[water > 0] = (142, 145, 212)
    elif hazard == "pier":
        pier[85:145, 578:610] = 255
    elif hazard == "inland":
        ground[43:80] = SEG_OTHER
    elif hazard == "side":
        water[:, 585:] = 0
    assert beach.level_water_ahead(blank, water, pier, ground) is (hazard == "none")


@pytest.mark.parametrize("condition", ["moving", "stalled", "blocked"])
def test_rejoin_counts_failed_bearings_only_when_no_progress(run, blank, monkeypatch, condition):
    run.options = beach._Options.parse({"patrol_only": True, "patrol_direction": "ccw"})
    run.patrol_dir = "ccw"
    run._contour_frame = Mock(return_value=blank)
    run._find_outer_water = Mock(side_effect=[True, True, TaskStopped("next section")])
    run._sync_sprint = Mock()
    surface = SEG_DEEP_OCEAN if condition == "blocked" else SEG_SHALLOW_SHOAL
    run._segment = Mock(return_value=np.full((192, 320), surface, np.uint8))
    empty = np.zeros((720, 1280), np.uint8)
    monkeypatch.setattr(beach, "segment_coastal_scene", lambda *args, **kw: (empty, None))
    monkeypatch.setattr(beach, "extend_ocean_with_surf", lambda *args, **kw: empty)
    monkeypatch.setattr(beach, "coastal_scene_motion", lambda *args, **kw: 12.0 if condition == "moving" else 0.0)

    if condition == "moving":
        with pytest.raises(TaskStopped, match="next section"):
            run._follow_contour(beach.CoastalAdaptiveTracker(), beach.SurveyClock())
        assert beach.task_time.monotonic() >= 7.0
    else:
        with pytest.raises(beach._Abort, match="两次寻岸"):
            run._follow_contour(beach.CoastalAdaptiveTracker(), beach.SurveyClock())
        assert run._find_outer_water.call_count == 2
        assert bool(run.adapter.events) == (condition == "stalled")
    assert not run.adapter.held


@pytest.mark.parametrize("obstacle", ["sky", "top", "inland", "rock", "pier", "flash", "side"])
def test_level_water_rejects_false_or_blocked_bearings(run, blank, monkeypatch, camera, obstacle):
    mask = np.zeros((720, 1280), np.uint8)
    mask[170:330, 150:1130] = 255
    pier = np.zeros_like(mask)
    ground = np.full((192, 320), SEG_SHALLOW_SHOAL, np.uint8)
    if obstacle == "sky":
        blank[mask > 0] = (248, 214, 165)
    elif obstacle == "top":
        mask[185:] = 0
    elif obstacle == "inland":
        ground[:] = SEG_OTHER
    elif obstacle == "rock":
        run.detector.detect.return_value = [target(14, 620, 290)]
    elif obstacle == "pier":
        pier[250:380, 690:735] = 255
    elif obstacle == "side":
        mask[:, :820] = 0
    run._segment = Mock(return_value=ground)
    run._contour_frame = Mock(return_value=blank)

    def scene(frame, **kwargs):
        if obstacle == "flash" and run._contour_frame.call_count > 1:
            return np.zeros_like(mask), pier
        return mask, pier

    monkeypatch.setattr(beach, "segment_coastal_scene", scene)
    assert not run._find_outer_water(beach.CoastalAdaptiveTracker(), "right")
    assert run._contour_frame.call_count in (60, 61)
    assert [call.args[1] for call in camera.call_args_list if call.args[1]] == [90] * 59
    assert camera.call_args.args[2] > 0
    assert not run.adapter.held and not run.adapter.buttons


@pytest.mark.parametrize("kind", [0, 1, 2, 3, 4])
@pytest.mark.parametrize("case", ["stable", "single", "different", "dry", "deep", "below", "configured"])
def test_faint_single_frame_honors_terrain_and_user_threshold(run, blank, kind, case):
    run.options = replace(run.options, contour_patrol=True, continuous_patrol=True,
                          confidence=.40 if case == "configured" else .30)
    first = replace(target(kind, 420, 270), confidence=.29 if case == "below" else .32)
    again = replace(target(kind, 820 if case == "different" else 442, 282), confidence=first.confidence)
    ground = {"dry": SEG_BEACH_SAND, "deep": SEG_DEEP_OCEAN}.get(case, SEG_SHALLOW_SHOAL)
    mask = np.full((192, 320), ground, np.uint8)
    run._segment = Mock(side_effect=lambda f: setattr(run, "last_seg_mask", mask))
    run._coastal_masks = Mock(return_value=None)
    run.detector.detect.side_effect = [[first], [] if case == "single" else [again], [], []]
    run._pursue = Mock()
    accepted = case in ("stable", "single", "different", "dry")
    assert run._survey_sample(blank) == accepted
    assert run._pursue.call_count == int(accepted)
    assert run.detector.detect.call_count == 1
    if accepted:
        assert run._pursue.call_args.args[0] is first
    run.rt.press_key.assert_not_called()


def test_slow_empty_center_crop_waits_after_inference_but_hints_are_immediate(run, blank):
    def crop(*args, **kwargs):
        run.rt.sleep(.24)
        return []

    run.detector.detect_crop.side_effect = crop
    run._scan_boxes(blank, confidence=.35)
    run.rt.sleep(.32)
    run._scan_boxes(blank, confidence=.35)
    assert run.detector.detect_crop.call_count == 1
    weak = replace(target(5, 430, 262), confidence=.10)
    run.detector.detect.side_effect = [[weak], [], []]
    run._scan_boxes(blank, confidence=.35)
    run._scan_boxes(blank, confidence=.35, focus=(575., 310.))
    run._scan_boxes(blank, confidence=.35)
    assert [c.args[1] for c in run.detector.detect_crop.call_args_list] == [
        (640., 322.), weak.center, (575., 310.), (640., 322.),
    ]


@pytest.mark.parametrize("kind", [5, 6])
def test_level_search_accepts_langoustine_crop_on_same_frame(run, blank, kind):
    weak = replace(target(kind, 430, 262), confidence=0.10)
    first = replace(weak, confidence=0.33)
    second = replace(target(kind, 441, 270), confidence=0.42)
    run._segment = Mock(return_value=np.full((192, 320), SEG_SHALLOW_SHOAL, np.uint8))
    run._coastal_masks = Mock(return_value=None)
    run._contour_frame = Mock(return_value=blank.copy())
    run.detector.detect.side_effect = [[weak], []]
    run.detector.detect_crop.side_effect = [[first], [second]]
    sight, _ = run._watch_route(blank, None, None, level=True)
    assert sight is not None and sight.target is first
    assert sight.frame is blank and sight.level
    assert [c.args[1] for c in run.detector.detect_crop.call_args_list] == [weak.center]


@pytest.mark.parametrize("case", ["disappears", "below", "pier", "deep", "unrelated", "other_class"])
def test_langoustine_extra_view_respects_terrain_and_user_threshold(run, blank, case):
    weak = replace(target(5, 635, 245), confidence=0.10)
    local = replace(weak, confidence=0.32)
    sea = np.zeros((720, 1280), np.uint8)
    pier = np.zeros_like(sea)
    if case == "below":
        local = replace(local, confidence=0.24)
    elif case == "pier":
        pier[350:400, 595:680] = 255
    elif case == "deep":
        sea[:] = 255
    elif case == "unrelated":
        local = target(5, 890, 240)
    elif case == "other_class":
        local = target(1, 635, 245)
    run.detector.detect.side_effect = [[weak], []]
    run.detector.detect_crop.side_effect = [[local], []]
    run._contour_frame = Mock(return_value=blank.copy())
    run._coastal_masks = Mock(return_value=None)
    run._segment = Mock(return_value=np.full((192, 320), SEG_SHALLOW_SHOAL, np.uint8))
    sight, _ = run._watch_route(blank, sea, pier, level=True)
    assert (sight is not None) == (case == "disappears")
    assert not run.adapter.held and run.detector.detect_crop.called


@pytest.mark.parametrize("kind,fresh_kind", [(1, 1), (3, 3), (0, 0), (5, 6), (6, 5), (10, 10)])
def test_outer_water_search_takes_first_hit_before_turning_again(run, blank, camera, monkeypatch, kind, fresh_kind):
    candidate = replace(target(kind, 632, 300), confidence=0.52)
    confirmed = replace(target(fresh_kind, 655, 300), confidence=0.55)
    frames = [blank.copy() for _ in range(3)]
    run.rt.capture.side_effect = frames
    run.detector.detect.side_effect = [[], [candidate], [confirmed]]
    monkeypatch.setattr(beach, "segment_coastal_scene", lambda *args, **kwargs: (None, None))
    monkeypatch.setattr(beach, "level_water_ahead", lambda *args: False)

    sight = run._find_outer_water(beach.CoastalAdaptiveTracker(), "right")

    assert sight.target is candidate and sight.frame is frames[1] and sight.level
    assert [call.args[1] for call in camera.call_args_list if call.args[1]] == [90]


@pytest.mark.parametrize("obstacle", ["deep", "inland", "reef", "pier", "still", "cancel", "cancel_moving", "time"])
def test_rejoin_probe_stops_on_unsafe_ground_or_stall(run, blank, monkeypatch, obstacle):
    water = np.zeros((720, 1280), np.uint8)
    pier = np.zeros_like(water)
    ground = np.full((192, 320), SEG_SHALLOW_SHOAL, np.uint8)
    run._segment = Mock(return_value=ground)
    run._walk = Mock(wraps=run._walk)
    run._contour_frame = Mock(return_value=blank)
    if obstacle == "pier":
        pier[300:400, 600:680] = 255
    elif obstacle == "deep":
        ground[65:98, 135:185] = SEG_DEEP_OCEAN
    elif obstacle == "inland":
        ground[:] = SEG_BEACH_SAND
    elif obstacle == "reef":
        run.detector.detect.return_value = [target(14, 560, 350)]
    monkeypatch.setattr(beach, "segment_coastal_scene", lambda *args, **kw: (water, pier))
    monkeypatch.setattr(beach, "extend_ocean_with_surf", lambda *args, **kw: water)
    if obstacle == "time":
        monkeypatch.setattr(beach, "coastal_scene_motion", lambda *args, **kw: 12.0)
    if obstacle.startswith("cancel"):
        moving = obstacle == "cancel_moving"
        run._contour_frame.side_effect = [blank] * (2 if moving else 1) + [TaskStopped("cancel")]
        with pytest.raises(TaskStopped, match="cancel"):
            run._approach_outer_edge(beach.CoastalAdaptiveTracker(), "right")
        assert bool(run.adapter.events) == moving
    else:
        run._approach_outer_edge(beach.CoastalAdaptiveTracker(), "right")
    if obstacle == "still":
        assert 0.8 <= beach.task_time.monotonic() <= 1.0
    elif obstacle == "time":
        assert 3.5 <= beach.task_time.monotonic() < 3.7
    elif not obstacle.startswith("cancel"):
        assert not any(c.args for c in run._walk.call_args_list)
    assert not run.adapter.held and not run.adapter.buttons


def test_rejoin_keeps_watching_for_crabs_while_confirming_the_edge(run, blank, camera, monkeypatch):
    water = np.zeros((720, 1280), np.uint8)
    water[180:400, 510:780] = 255
    run._contour_frame = Mock(return_value=blank)
    crab = replace(target(1, 465, 260), confidence=0.45)
    run.detector.detect.side_effect = [[], [crab]]
    run._segment = Mock(return_value=np.full((192, 320), SEG_SHALLOW_SHOAL, np.uint8))
    monkeypatch.setattr(beach, "segment_coastal_scene", lambda *args, **kw: (water, None))
    monkeypatch.setattr(beach, "extend_ocean_with_surf", lambda *args, **kw: water)

    sight = run._approach_outer_edge(beach.CoastalAdaptiveTracker(), "right")

    assert isinstance(sight, beach._RouteSight) and sight.target is crab
    assert not run.adapter.events
    camera.assert_not_called()


@pytest.mark.parametrize("side,correction", [("right", -675), ("left", 675)])
@pytest.mark.parametrize("after_turn", ["visible", "blink", "lost"])
def test_rejoin_probe_turns_out_of_frontal_water_to_preserve_direction(
    run, blank, monkeypatch, camera, side, correction, after_turn,
):
    water = np.zeros((720, 1280), np.uint8)
    water[180:400, 510:780] = 255
    empty = np.zeros_like(water)
    run._contour_frame = Mock(return_value=blank)
    run._walk = Mock(wraps=run._walk)
    run._segment = Mock(return_value=np.full((192, 320), SEG_SHALLOW_SHOAL, np.uint8))
    turned_frames = 0

    def scene(frame, **kwargs):
        nonlocal turned_frames
        if camera.called:
            turned_frames += 1
            if after_turn == "lost" or (after_turn == "blink" and turned_frames == 1):
                return empty, None
        return water, None

    monkeypatch.setattr(beach, "segment_coastal_scene", scene)
    monkeypatch.setattr(beach, "extend_ocean_with_surf", lambda _f, ocean, **kw: ocean)
    run._approach_outer_edge(beach.CoastalAdaptiveTracker(), side)
    assert not any(c.args for c in run._walk.call_args_list)
    assert turned_frames >= 2
    expected = [correction, round(-correction / 2)] if after_turn == "lost" else [correction]
    assert [c.args[1] for c in camera.call_args_list] == expected


@pytest.mark.parametrize("view", ["sea", "sky", "pier", "reef", "sand", "pink", "grass", "narrow", "flash", "first"])
def test_sunset_recovery_verifies_a_wide_ripple_band_over_clear_shoal(run, blank, camera, monkeypatch, view):
    run.options = replace(run.options, continuous_patrol=True)
    run._route_retries = 0 if view == "first" else 1
    ocean = np.zeros((720, 1280), np.uint8)
    pier = np.zeros_like(ocean)
    ground = np.full((192, 320), SEG_SHALLOW_SHOAL, np.uint8)
    ground[:22] = SEG_OTHER
    blank[:100] = (42, 104, 182)
    if view != "sky":
        blank[10:84:4, :540 if view == "narrow" else 960] = (57, 125, 211)
    if view == "pier":
        pier[24:32, 620:640] = 255
    if view == "sand":
        ground[24:44] = SEG_BEACH_SAND
    if view == "pink":
        blank[:80, 330:413] = (95, 66, 233)
    if view == "grass":
        # Warm glints broken by vertical blades have no dominant wave direction.
        blank[:100, ::5] = (25, 62, 127)
    if view == "reef":
        run.detector.detect.return_value = [target(14, 615, 260)]
    run._segment = Mock(return_value=ground)
    run._contour_frame = Mock(return_value=blank)
    if view == "flash":
        run._contour_frame.side_effect = [blank] + [np.zeros_like(blank)] * 50
    monkeypatch.setattr(beach, "segment_coastal_scene", lambda *a, **kw: (ocean, pier))
    assert run._find_outer_water(beach.CoastalAdaptiveTracker(), "right") is (view == "sea")
    if view == "sea":
        assert run._contour_frame.call_count == 2
    assert not run.adapter.held


@pytest.mark.parametrize("persistent", [False, True])
def test_continuous_route_stops_before_rechecking_transient_overlay(run, blank, persistent):
    run.options = replace(run.options, continuous_patrol=True)
    run._walk("forward")
    run._frame = Mock(side_effect=[blank, blank.copy()])
    run._blocked = Mock(side_effect=[True, persistent])
    run.hud.is_tool_visible = Mock(return_value=True)
    if persistent:
        with pytest.raises(beach._Abort):
            run._contour_frame()
    else:
        assert run._contour_frame() is not blank
    assert run._frame.call_count == 2
    assert not run.adapter.held


@pytest.mark.parametrize("view", ["waves", "sky", "reef", "ridge", "pier", "inland", "no_ocean"])
def test_thin_blue_water_over_wide_shoal_requires_ripples_and_safe_lane(blank, view):
    ocean = np.zeros((720, 1280), np.uint8)
    pier = np.zeros_like(ocean)
    ground = np.full((192, 320), SEG_SHALLOW_SHOAL, np.uint8)
    ground[:30] = SEG_OTHER
    blank[:100] = (252, 228, 165)
    blank[100:152] = (200, 176, 122)
    if view != "sky":
        blank[100:152:3] = (162, 126, 78)
    if view != "no_ocean":
        ocean[100:152, 400:820] = 255
    if view == "reef":
        ocean[:, :565] = 0
    elif view == "ridge":
        ground[42:46] = SEG_BEACH_SAND
    elif view == "pier":
        pier[210:250, 620:634] = 255
    elif view == "inland":
        ground[:] = SEG_OTHER
    assert not beach.level_water_ahead(blank, ocean, pier, ground)
    assert beach.distant_shoal_water_ahead(blank, ocean, pier, ground) is (view == "waves")


@pytest.mark.parametrize("view", ["open", "daylight", "sky", "inland", "rock", "edge", "sand", "ridge", "pier"])
def test_level_water_far_strip_above_seagrass(run, blank, view):
    # Wide grass flats can leave only y=40..100 of dark open sea in a level view.
    ocean = np.zeros((720, 1280), np.uint8)
    ocean[30:130, 180:1100] = 255
    blank[42:100, 180:1100] = (185, 125, 16)
    ground = np.full((192, 320), SEG_SHALLOW_SHOAL, np.uint8)
    ground[:25] = SEG_OTHER
    if view == "daylight":
        blank[30:130] = (194, 168, 112)
    elif view == "sky":
        blank[30:130] = (250, 190, 100)
    elif view == "inland":
        ground[:] = SEG_OTHER
    elif view == "rock":
        ocean[:, 530:] = 0
    elif view == "edge":
        ocean[:, :565] = 0
    elif view == "sand":
        blank[30:130] = (168, 110, 188)
    elif view == "ridge":
        ground[31:46] = SEG_BEACH_SAND
    pier = np.zeros_like(ocean)
    if view == "pier":
        pier[80:120, 545:650] = 255
    assert beach.level_water_ahead(blank, ocean, pier, ground) is (view in ("open", "daylight"))


@pytest.mark.parametrize("misses", [1, 4, 11])
def test_spiny_lobster_uses_tongs_prompt_even_when_reef_blocks_realign(run, blank, misses):
    lobster = target(10, 582, 310)
    cue = _with_tool_icon(blank, x=620, y=128)
    run.rt.capture.side_effect = [blank] * (misses - 1) + [cue, TaskStopped("missed prompt")]
    run._face_approach_line = Mock(return_value=None)
    run._search_lane_clear = Mock(return_value=False)
    assert run._approach(lobster, blank) is cue
    assert run.rt.capture.call_count == misses
    assert_single_release(run)


@pytest.mark.parametrize("phase", ["straight", "turn", "pier", "lost", "level", "approach", "probe"])
def test_contour_spots_target_during_navigation(run, blank, monkeypatch, phase):
    run.options = beach._Options(max_catches=1, patrol_direction="ccw", record_harvest=False)
    run.patrol_dir = "ccw"
    ocean = np.zeros((720, 1280), np.uint8)
    ocean[:, 850:] = 255
    empty = np.zeros_like(ocean)
    horizon = empty.copy()
    horizon[:90] = 255
    pier = empty.copy()
    pier[35:135, 400:] = 255
    patch = replace(target(1, 465, 260), confidence=0.45)
    run._status = Mock()
    run._sync_sprint = Mock()
    run._segment = Mock(return_value=np.full((192, 320), SEG_SHALLOW_SHOAL, np.uint8))
    run._coastal_masks = Mock(return_value=None)
    run._contour_view = Mock()
    run._contour_frame = Mock(side_effect=[blank] * 12 + [TaskStopped("missed target")])
    run._survey_shoal = Mock(return_value=True)
    run._pursue = Mock()
    run._scan_after_harvest = Mock(side_effect=TaskStopped("chased"))

    def scene(frame, **kw):
        if phase == "probe":
            return horizon, None
        if phase in ("level", "approach", "lost"):
            return empty, None
        return ocean, pier if phase == "pier" else None

    def detect(frame, **kw):
        raised = not run._contour_view.call_args.kwargs["down"]
        if phase == "level":
            return [patch] if raised else []
        if phase == "approach":
            return [patch] if run._contour_view.call_count >= 3 else []
        if phase == "probe":
            return [patch] if run._held("forward") else []
        if phase == "straight":
            return [patch] if run.detector.detect.call_count == 2 else []
        return [patch]

    run.detector.detect.side_effect = detect
    monkeypatch.setattr(beach, "segment_coastal_scene", scene)
    monkeypatch.setattr(beach, "extend_ocean_with_surf", lambda f, sea, **kw: sea)
    monkeypatch.setattr(beach, "level_water_ahead", lambda *args: True)
    monkeypatch.setattr(beach, "contour_2d_steer_step", lambda *args: (phase == "turn", 0, 0))
    with pytest.raises(TaskStopped, match="chased"):
        run._contour_patrol()
    assert not run.adapter.held
    run._pursue.assert_called_once_with(patch, blank, status_due=True, overhead=phase != "level")
    run._survey_shoal.assert_not_called()
    if phase == "straight":
        assert run._contour_frame.call_count == 3


@pytest.mark.parametrize("kind,confidence,accepted", [
    (1, 0.24, False), (1, 0.25, True), (2, 0.45, True),
    (3, 0.59, True), (0, 0.60, True), (5, 0.60, True),
])
def test_first_route_hint_uses_outer_water_search_thresholds(run, blank, kind, confidence, accepted):
    hit = replace(target(kind, 680, 260), confidence=confidence)
    run.detector.detect.return_value = [hit]
    run._walk("forward")

    hint, _ = run._watch_route(blank, None, None)
    assert (hint is not None) == accepted
    assert run._held("forward") == (not accepted)
    assert run.detector.detect.call_count == 1
    if hint is not None:
        assert hint.target == hit and not hint.level and hint.frame is blank

    # The same configured floor applies to both camera angles.
    if not accepted:
        run.detector.detect.side_effect = [[hit], []]
    sight, _ = run._watch_route(blank, None, None, level=True)
    assert (sight is not None) == accepted


@pytest.mark.parametrize("phase", ["reef", "approach", "contour"])
def test_navigation_checks_cropped_langoustine_before_leaving_view(run, blank, monkeypatch, phase):
    ocean = np.zeros((720, 1280), np.uint8)
    monkeypatch.setattr(beach, "segment_coastal_scene", lambda *a, **kw: (ocean, None))
    run._contour_frame = Mock(side_effect=[blank, TaskStopped("skipped the crop")])
    hit = replace(target(5, 600, 260), confidence=0.38)
    run.detector.detect.return_value = [replace(hit, confidence=0.10)] if phase == "reef" else []
    run.detector.detect_crop.return_value = [hit]
    run._walk("forward")
    tracker = beach.CoastalAdaptiveTracker()
    if phase == "reef":
        sight = run._leave_close_reef(tracker, "right")
    elif phase == "approach":
        sight = run._approach_outer_edge(tracker, "right")
    else:
        sight, _ = run._watch_route(blank, ocean, None)
    assert isinstance(sight, beach._RouteSight) and sight.target == hit
    assert not run.adapter.held
    assert run.detector.detect.call_count == run.detector.detect_crop.call_count == 1


@pytest.mark.parametrize("kind", range(11))
@pytest.mark.parametrize("level", [True, False])
def test_one_eligible_detection_starts_pursuit_on_the_original_frame(run, blank, kind, level):
    run.options = replace(run.options, contour_patrol=True, continuous_patrol=True, confidence=0.30)
    hit = replace(target(kind, x=63, y=290), confidence=0.30)
    under = replace(hit, confidence=0.299)
    assert run._watch_route(blank, None, None, level=level, boxes=[under])[0] is None
    sight, _ = run._watch_route(blank, None, None, level=level, boxes=[hit])
    assert sight is not None and sight.target == hit
    run._follow_contour = Mock(side_effect=[sight, TaskStopped("done")])
    run._contour_frame = Mock(return_value=blank)
    run._contour_view = Mock()
    run._approach = Mock(return_value=None)
    run._survey_shoal = Mock(side_effect=AssertionError("requesting another sighting"))
    with pytest.raises(TaskStopped, match="done"):
        run._contour_patrol()
    assert run._approach.call_count == 1
    assert run._approach.call_args.args[0] == hit and run._approach.call_args.args[1] is blank
    run.rt.capture.assert_not_called()


def test_route_sighting_pauses_only_the_rejected_hint(run, blank):
    crab = replace(target(1, 460, 250), confidence=0.45)
    run.detector.detect.return_value = [crab, target(14, 600, 300)]
    sight, blocked = run._watch_route(blank, None, None, check_reefs=True)
    assert blocked and sight.target == crab and run.detector.detect.call_count == 1
    run._empty_hint, run._route_hint_after = crab, 1.5
    run.detector.detect.return_value = [target(1, 457, 249), target(0, 800, 230)]
    assert run._watch_route(blank, None, None)[0].target.class_id == 0


@pytest.mark.parametrize("obstacle", ["pier", "fish", "ocean", "player"])
def test_route_rejects_hazards_even_with_a_confident_box(run, blank, obstacle):
    ocean = np.zeros((720, 1280), np.uint8)
    pier = np.zeros_like(ocean)
    hits = [target(1, 380, 250)]
    if obstacle == "pier":
        pier[315:355, 490:530] = 255
    elif obstacle == "ocean":
        ocean[:, :440] = 255
    elif obstacle == "fish":
        hits.append(target(13, 390, 250))
    else:
        hits = [target(1, 640, 420)]
    run.detector.detect.return_value = hits
    for _ in range(2):
        assert run._watch_route(blank, ocean, pier) == (None, False)


@pytest.mark.parametrize("kind, x, clear, steps", [(6, 640, True, 2), (6, 400, True, 0), (6, 640, False, 0), (8, 640, True, 2), (9, 640, True, 2), (9, 640, False, 0)])
def test_sneaking_lobster_advances_one_step_per_three_stationary_seconds(run, blank, yellow, kind, x, clear, steps):
    waiting = target(kind, x, 295)
    safe = target(5 if kind == 6 else 7, x, 309)
    run._search_lane_clear = Mock(return_value=clear)
    sleep = run.rt.sleep.side_effect
    advances = []

    def wait(seconds):
        if run._held("forward"):
            assert run._held("primary_action") and 0 < seconds <= 0.12
            advances.append(beach.task_time.monotonic())
        sleep(seconds)

    def capture():
        assert not run.adapter.held and run._held("primary_action")
        sleep(0.5)
        return blank if run.rt.capture.call_count < 15 else yellow

    run.rt.sleep.side_effect = wait
    run.rt.capture.side_effect = capture
    run.detector.detect.side_effect = [[waiting]] * 14 + [[safe]] * 3
    assert run._approach(waiting, blank) is yellow
    assert len(advances) == steps
    if steps:
        assert 3 <= advances[0] < 3.6 and 3 <= advances[1] - advances[0] < 3.7
    assert_single_release(run)


@pytest.mark.parametrize("front", [8, 9])
def test_peek_rechecks_front_pose_on_crop_and_keeps_alert_when_side_returns(run, blank, front):
    side = target(7, 640, 330)
    face = target(front, 643, 330)
    run._begin_sneak(blank)
    state = beach._ChaseState(side)
    state.course.sidestepped = True
    run.detector.detect.return_value = [side]
    run.detector.detect_crop.return_value = [face]
    plan = run._plan_chase(state, prompt=False)
    state, _ = run._update_chase(blank, state, plan, dt_kf=0.05, searching=False)
    assert state.current == face
    run.detector.detect_crop.return_value = []
    for i in range(6):
        plan = run._plan_chase(state, prompt=False)
        run._apply_chase_plan(blank, state, plan, prompt=False)
        assert state.lock.front_seen and not run.adapter.held
        state, _ = run._update_chase(blank, state, plan, dt_kf=0.05, searching=False)
    assert state.current == side and run._held("primary_action")
    assert not any(k == ord("W") for _, k in run.adapter.events)


@pytest.mark.parametrize("kind", [6, 8, 9])
def test_held_step_requires_visible_target_and_fresh_icon(run, blank, kind):
    run._begin_sneak(blank)
    state = beach._ChaseState(target(kind, 640, 305))
    run._search_lane_clear = Mock(return_value=True)
    state.still_since = beach.task_time.monotonic()
    run.rt.sleep(4)
    state.misses = 1
    run._step_sneaking_target(blank, state, prompt=False)
    assert not state.step_cue_frames and run.adapter.events == [("down", 0)]
    state.misses = 0
    run._step_sneaking_target(blank, state, prompt=False)
    assert run.adapter.events[-2:] == [("down", ord("W")), ("up", ord("W"))]
    assert run._held("primary_action")
    state.misses = 1
    plan = run._plan_chase(state, prompt=False)
    assert run._apply_chase_plan(blank, state, plan, prompt=False) == "continue"
    assert run._held("primary_action")
    plan = run._plan_chase(state, prompt=True)
    assert run._apply_chase_plan(blank, state, plan, prompt=True) == "catch_release"


def test_langoustine_flickering_to_raised_at_same_spot_never_changes_species(run, blank, yellow):
    lang = target(5, 635, 295)
    raised = target(9, 639, 295)
    run.rt.capture.side_effect = [blank, yellow, TaskStopped("stuck waiting for wrong species")]
    run.detector.detect.side_effect = [[raised], [lang]]
    assert run._approach(lang, blank) is yellow
    assert run._last_approach_target.class_id == 5
    assert not any(event[1] == ord("W") for event in run.adapter.events)
    assert_single_release(run)


def test_langoustine_uses_motion_prediction_through_occlusion_instead_of_a_distant_box(run, blank):
    state = beach._ChaseState(target(5, 540, 240))
    run._set("primary_action", True)
    for x in (565, 590, 615):
        run.detector.detect.return_value = [target(5, x, 240)]
        plan = run._plan_chase(state, prompt=False)
        state, _ = run._update_chase(blank, state, plan, dt_kf=0.1, searching=False)
    # A right camera pan moves the real subject left. Another animal is still visible farther right.
    state.record_camera(10, 0, 1.0)
    run.detector.detect.return_value = [target(5, 853, 245)]
    plan = run._plan_chase(state, prompt=False)
    state, _ = run._update_chase(blank, state, plan, dt_kf=0.1, searching=False)
    assert state.misses == 1 and state.current.center == (615, 240)
    assert not run.adapter.held and run._held("primary_action")
    visible = target(6, 501, 239)
    run.detector.detect_crop.return_value = [visible]
    plan = run._plan_chase(state, prompt=False)
    state, _ = run._update_chase(blank, state, plan, dt_kf=0.1, searching=False)
    centers = [c.args[1][0] for c in run.detector.detect_crop.call_args_list]
    assert 435 < centers[0] < centers[1] < 550
    assert state.current is visible and not state.misses
    assert run._plan_chase(state, prompt=True).decision.action == "wait_pose"


def test_langoustine_walks_again_after_same_spot_raised_burst(run, blank, yellow):
    lang = target(5, 640, 168)
    raised = target(9, 643, 170)
    run.detector.detect.side_effect = [[raised]] * 3 + [[lang]] * 6 + [[target(5, 640, 220)]]
    run.detector.detect_crop.return_value = [lang]
    moving = []

    def capture():
        moving.append(run._held("forward"))
        assert len(moving) <= 10, "still waiting despite repeated side-view langoustine detections"
        return yellow if len(moving) >= 10 else blank

    run.rt.capture.side_effect = capture
    assert run._approach(lang, blank) is yellow
    assert not any(moving[:7]) and any(moving[7:])
    assert run._last_approach_target.class_id == 5
    assert_single_release(run)


@pytest.mark.parametrize("other_frames", [1, 2])
def test_chase_rejects_competing_crab_and_raised_labels_without_waiting_two_minutes(run, blank, other_frames):
    crab, raised = target(1, 724, 152), target(9, 726, 154)
    run.detector.detect.side_effect = [[raised]] * 4 + ([[crab]] * other_frames + [[raised]]) * 12
    run.detector.detect_crop.return_value = [crab]

    def capture():
        run.rt.sleep(0.5)
        assert beach.task_time.monotonic() < 12, "stalled on conflicting crab / raised labels"
        return blank

    run.rt.capture.side_effect = capture
    run._pursue(crab, blank)
    assert not run.adapter.buttons and not run.adapter.held
    assert run.catches == run.releases == run.taps == 0
    assert run._skipped_target is not None
    other = target(1, 989, 170)
    assert run._filter_detections([raised, crab, other], blank) == [other]
    run.rt.sleep(6)
    assert run._filter_detections([crab, other], blank) == [crab, other]


@pytest.mark.parametrize("case", ["warning", "two_frames", "distant", "known_clawed", "clawed_in_crop"])
def test_raised_review_cannot_override_a_real_warning_or_a_different_target(run, blank, yellow, case):
    raised, safe = target(9, 630, 260), target(7, 630, 260)
    lang = target(5, 910 if case == "distant" else 633, 260)
    initial = safe if case == "known_clawed" else target(5, 633, 260)
    views = [[lang]] * (2 if case == "two_frames" else 3)
    run.detector.detect.side_effect = [[raised]] * 4 + views + [[raised]] + [[safe]] * 3

    def crop(*args, **kwargs):
        if case == "clawed_in_crop" and 5 <= run.rt.capture.call_count <= 7:
            return [safe]
        return [raised] if case == "warning" and run.rt.capture.call_count <= 7 else []

    run.detector.detect_crop.side_effect = crop
    run.rt.capture.return_value = yellow
    assert run._approach(initial, blank, prompt=False) is yellow
    assert run._last_approach_target == safe
    assert run.rt.capture.call_count == 8 + len(views)
    assert_single_release(run)


@pytest.mark.parametrize("miss", [[], [target(1, 638, 176)]])
def test_langoustine_rechecks_missing_full_view_in_crop(run, blank, yellow, miss):
    lang = target(5, 638, 176)
    run.detector.detect.return_value = miss
    run.detector.detect_crop.return_value = [lang]
    run.rt.capture.side_effect = [blank, blank, yellow, TaskStopped("missed visible langoustine")]
    assert run._approach(lang, blank) is yellow
    assert run.missed == 0
    assert ("down", ord("W")) in run.adapter.events
    assert_single_release(run)


def test_distant_front_langoustine_can_take_one_guarded_step(run, blank, yellow):
    waiting = target(6, 565, 168)
    run._search_lane_clear = Mock(return_value=True)

    def capture():
        run.rt.sleep(3.1)
        assert run.rt.capture.call_count <= 2, "did not move toward the distant langoustine"
        return blank if run.rt.capture.call_count == 1 else yellow

    run.rt.capture.side_effect = capture
    run.detector.detect.return_value = [waiting]
    assert run._approach(waiting, blank) is yellow
    assert run.adapter.events == [("down", 0), ("down", ord("W")), ("up", ord("W")), ("up", 0)]
    assert_single_release(run)


def test_langoustine_late_prompt_preempts_due_step(run, blank, yellow):
    run._search_lane_clear = Mock(return_value=True)

    def capture():
        run.rt.sleep(3.2)
        return yellow

    run.rt.capture.side_effect = capture
    run.detector.detect.return_value = [target(5, y=300)]
    assert run._approach(target(6, y=296), blank) is yellow
    run._search_lane_clear.assert_not_called()
    assert_single_release(run)


@pytest.mark.parametrize("lost", [False, True])
def test_langoustine_checks_yellow_immediately_after_the_step(run, blank, yellow, lost):
    waiting = target(6, 630, 301)
    run._search_lane_clear = Mock(return_value=True)
    def capture():
        assert run._held("primary_action") and not run._held("forward")
        if run.rt.capture.call_count == 1:
            run.rt.sleep(3.2)
            return blank
        if run.rt.capture.call_count == 2:
            return yellow
        raise TaskStopped("missed post-step cue")

    run.rt.capture.side_effect = capture
    run.detector.detect.side_effect = [[waiting], [] if lost else [waiting]]
    assert run._approach(waiting, blank) is yellow
    assert run.adapter.events == [("down", 0), ("down", ord("W")), ("up", ord("W")), ("up", 0)]
    assert_single_release(run)


@pytest.mark.parametrize("clawed", [False, True])
def test_rescan_after_catch_guard_still_expires_pending_clamp(run, yellow, tmp_path, clawed):
    run.summary_path = tmp_path / "summary.json"
    kind = 7 if clawed else 1
    run._last_approach_target = target(kind)
    if clawed:
        run._set("primary_action", True)
        run.adapter.foreground = lambda: run._held("primary_action")
    else:
        lost_focus = False

        def tap(*args, **kwargs):
            nonlocal lost_focus
            lost_focus = True
            return True

        run.rt.press_key.side_effect = tap
        run.adapter.foreground = lambda: not lost_focus

    with pytest.raises(beach._Rescan):
        run._catch(yellow, clawed=clawed)
    assert run.attempts == 1
    assert len(run._pending_clamps) == 1
    assert run._pending_clamps[0].number == 1 and run._pending_clamps[0].kind == kind
    data = beach.read_json(run.summary_path)
    assert data["attempts"] == data["pending"] == 1
    assert data["catches"] == data["unconfirmed"] == 0

    run.adapter.foreground = lambda: True
    run.rt.sleep(beach._CONFIRM_TIMEOUT)
    run._frame()
    assert not run._pending_clamps
    assert run.unconfirmed == 1 and run.catches == 0
    assert "结果待确认" not in run._attempt_summary()
    settled = beach.read_json(run.summary_path)
    assert settled["attempts"] == settled["unconfirmed"] == 1
    assert settled["catches"] == settled["pending"] == 0


@pytest.mark.parametrize("clawed", [False, True])
def test_harvest_toast_after_catch_guard_rescan_credits_registered_clamp(run, blank, yellow, tmp_path, clawed):
    run.summary_path = tmp_path / "summary.json"
    kind, toast_text = (7, "获得了螯龙虾") if clawed else (1, "获得了青蟹")
    run._last_approach_target = target(kind)
    if clawed:
        run._set("primary_action", True)
        run.adapter.foreground = lambda: run._held("primary_action")
    else:
        lost_focus = False

        def tap(*args, **kwargs):
            nonlocal lost_focus
            lost_focus = True
            return True

        run.rt.press_key.side_effect = tap
        run.adapter.foreground = lambda: not lost_focus

    with pytest.raises(beach._Rescan):
        run._catch(yellow, clawed=clawed)
    assert len(run._pending_clamps) == 1

    run.adapter.foreground = lambda: True
    run.rt.capture.return_value = blank
    run.rt.ocr.side_effect = lambda *, roi, frame: (
        _toast(toast_text) if frame is blank and roi == beach.CATCH_TOAST_STACK_ROI else []
    )
    run.rt.sleep(0.30)
    with pytest.raises(beach._Rescan):
        run._frame()
    assert run.catches == 1 and run.unconfirmed == 0 and not run._pending_clamps
    assert "结果待确认" not in run._attempt_summary()
    settled = beach.read_json(run.summary_path)
    assert settled["attempts"] == settled["catches"] == 1
    assert settled["unconfirmed"] == settled["pending"] == 0


def test_normal_catch_then_confirm_registers_single_pending_clamp(run, blank, yellow):
    run._pursue(target(1), yellow, prompt=True)
    assert run.attempts == 1
    assert len(run._pending_clamps) == 1
    assert run._pending_clamps[0].number == 1 and run._pending_clamps[0].kind == 1
    run.rt.sleep(beach._CONFIRM_TIMEOUT)
    run._frame()
    assert run.unconfirmed == 1 and run.catches == 0 and not run._pending_clamps
    assert "结果待确认" not in run._attempt_summary()


def test_rescan_in_run_loop_settles_expired_clamp_before_exit(run, yellow, tmp_path):
    run.summary_path = tmp_path / "summary.json"
    run._ensure_tongs = Mock(return_value=True)
    run._level = Mock()
    calls = 0

    def patrol():
        nonlocal calls
        calls += 1
        if calls == 1:
            run._last_approach_target = target(7)
            run._set("primary_action", True)
            run.adapter.foreground = lambda: run._held("primary_action")
            run._catch(yellow, clawed=True)
        run.adapter.foreground = lambda: True
        run.rt.sleep(beach._CONFIRM_TIMEOUT)
        raise TaskStopped("stop")

    run._patrol = patrol
    with pytest.raises(TaskStopped, match="stop"):
        run.run()
    assert calls == 2
    assert run.attempts == run.unconfirmed == 1 and run.catches == 0 and not run._pending_clamps
    assert "结果待确认" not in run._attempt_summary()
    settled = beach.read_json(run.summary_path)
    assert settled["attempts"] == settled["unconfirmed"] == 1
    assert settled["catches"] == settled["pending"] == 0

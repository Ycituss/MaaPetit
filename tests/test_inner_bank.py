"""Synthetic segmented ponds and integration with the existing fishing loop."""

from dataclasses import replace
from itertools import count
import json
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pytest

from obsyc.agent.action import inland_lake_fishing as pond
from obsyc.agent.coastal_vision import INLAND_CAST_STRATEGY_SPECS
from obsyc.agent.inland_ai import InlandSegResult
from obsyc.agent.navigation.inner_bank import InnerBankRoute
from obsyc.agent.task_control import TaskStopped


def _pools(lip=588, *, mirror=False):
    water = np.zeros((720, 1280), np.uint8)
    water[:320, :lip] = 255
    water[500:, :lip] = 255
    return water[:, ::-1].copy() if mirror else water


def _spur(top, lip=588, *, yaw=0, sign=1):
    # Water runs around the free end of a short grass strip.
    water = np.zeros((720, 1280), np.uint8)
    water[:, :lip] = 255
    water[top:top + 180, lip - 300:] = 0
    if yaw:
        matrix = cv2.getRotationMatrix2D((640, 448), yaw, 1.0)
        water = cv2.warpAffine(water, matrix, (1280, 720), flags=cv2.INTER_NEAREST)
    return water if sign == 1 else water[:, ::-1].copy()


@pytest.mark.parametrize("sign", [1, -1])
def test_follow_main_bank_past_a_spur_with_connected_water(sign):
    route = InnerBankRoute()
    for top in range(120, 501, 20):
        water = _spur(top, sign=sign)
        before = water.copy()
        assert cv2.connectedComponents(water)[0] == 2
        plan = route.plan(water)
        assert plan.found and route.inward == sign and route.rejoin_dx == 0
        assert abs(plan.bearing_deg) < 16 and abs(plan.preview_bearing_deg) < 8
        assert np.array_equal(water, before)
    # With the camera now facing the spur, turn in place back to the main bank.
    for yaw in (-45, -55, -70, -90):
        plan = route.plan(_spur(270, yaw=yaw, sign=sign))
        assert plan.found and plan.bearing_deg * sign > 34
        assert abs(plan.bearing_deg * sign + yaw) < 12
        assert route.inward == sign


@pytest.mark.parametrize("sign", [1, -1])
def test_right_angle_is_not_rounded_into_an_early_turn(sign):
    route = InnerBankRoute(inward=sign)
    water = np.zeros((720, 1280), np.uint8)
    water[:, :588] = 255
    water[:224, :] = 255
    plan = route.plan(water if sign == 1 else water[:, ::-1].copy())
    # The near target is still on the straight, the far target sees the bend.
    assert plan.found and abs(plan.bearing_deg) < 5
    assert plan.preview_bearing_deg * sign > 20 and route.rejoin_dx == 0


@pytest.mark.parametrize("sign", [1, -1])
def test_rejoin_short_spur_only_on_a_dry_strip(sign):
    route = InnerBankRoute(inward=sign)
    water = _spur(320, lip=840, sign=sign)
    assert not route.plan(water).found and 0 < sign * route.rejoin_dx <= 144
    barrier = water if sign == 1 else water[:, ::-1]
    barrier[424:472, 700:724] = 255
    assert not route.plan(water).found and route.rejoin_dx == 0
    assert route.plan(_spur(320, sign=sign)).found and route.inward == sign


@pytest.mark.parametrize("sign", [1, -1])
def test_lost_bank_reverses_part_of_last_pivot_then_searches_both_sides(sign):
    turns = []
    patrol = pond._ContinuousLinePatrol(camera_move_fn=lambda _, dx, dy: turns.append(dx))
    route = InnerBankRoute(inward=sign)
    patrol.inner_bank = route
    patrol.turn_hint_sign = sign
    patrol._turn_hint_ticks = 3
    patrol._last_pivot = (sign * 300, sign * 45.0, 12.0, True)
    adapter = Mock()
    runtime = Mock(stopped=False)
    with patch.object(patrol, "sync_sprint"), patch.object(patrol, "start_walk") as walk:
        for i in range(4):
            status, travel = patrol.step(
                runtime, adapter, _pools(), route.plan(None), now=1.0 + i * 0.1, align_camera=True,
                loop_at_end=True, has_fish_candidate=False, enable_sprint=False,
            )
            assert status == "pivoted" and travel == 0
        walk.assert_not_called()
    assert turns[0] == -sign * 150
    assert min(turns[1:]) < 0 < max(turns[1:])
    assert route.inward == sign


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("height", [720, 800])
def test_follow_inner_lip_in_either_direction_without_filling_the_cast_mask(sign, height):
    water = cv2.resize(_pools(mirror=sign < 0), (1280, height), interpolation=cv2.INTER_NEAREST)
    original = water.copy()
    route = InnerBankRoute()
    straight = route.plan(water)
    assert straight.found and not straight.at_dead_end and route.inward == sign
    assert abs(straight.bearing_deg) < 5 and abs(straight.preview_bearing_deg) < 5
    assert straight.reach_px > 235 and straight.dist_to_line_px < 8
    assert np.array_equal(water, original)
    assert not route.plan(None).found
    corner = _pools(mirror=sign < 0)
    corner[:296] = 255
    turn = route.plan(corner)
    assert turn.found and sign * turn.bearing_deg > 34 and route.inward == sign


@pytest.mark.parametrize("sign", [1, -1])
def test_rejoin_before_casting_and_resume_the_same_lap(sign):
    route = InnerBankRoute()
    bank = _pools(mirror=sign < 0)
    assert route.plan(bank).found
    spur = _pools(840, mirror=sign < 0)
    assert not route.plan(spur).found
    assert 0 < route.rejoin_dx * sign <= 144
    assert not route.plan(None).found and not route.rejoin_dx
    assert route.plan(bank).found and route.inward == sign and not route.rejoin_dx


def test_no_crossing_water_or_switching_to_a_distant_shore():
    route = InnerBankRoute()
    assert route.plan(_pools()).found
    water = _pools(850)
    water[416:478, 690:722] = 255
    assert not route.plan(water).found and route.rejoin_dx == 0
    for mask in (np.zeros_like(water), np.full_like(water, 255), _pools(100)):
        assert not route.plan(mask).found and not route.rejoin_dx
    assert route.inward == 1
    assert not InnerBankRoute().plan(_pools() | _pools(mirror=True)).found


def test_side_step_releases_binding_on_task_stop():
    patrol = pond._ContinuousLinePatrol()
    patrol.inner_bank = InnerBankRoute(inward=-1, rejoin_dx=-100)
    adapter = Mock()
    adapter.wait.side_effect = TaskStopped("stop")
    with patch.object(patrol, "sync_sprint"), patch.object(pond, "release_binding") as release:
        with pytest.raises(TaskStopped):
            patrol.rejoin_bank(Mock(stopped=False), adapter, _pools(), 1.0)
    adapter.bindings.get.assert_called_once_with("left")
    release.assert_called_once_with(adapter, adapter.bindings.get.return_value)


def _run(monkeypatch, masks, params, *, model=True):
    frame = np.zeros((720, 1280, 3), np.uint8)
    runtime = Mock(stopped=False, capture_horizontal_scale=1.0, capture_vertical_scale=1.0)
    runtime.capture.return_value = frame
    adapter = Mock()
    tracker = Mock()
    tracker.fish_rarity = {}

    def make_tracker(mode, *, meta, **kwargs):
        tracker.meta = meta
        return tracker

    monkeypatch.setattr(pond, "FishingSessionTracker", make_tracker)
    detector = Mock(return_value=[])
    seg = Mock(backend="test")
    seg.segment.side_effect = [
        InlandSegResult(np.zeros_like(w), w, 0, int(np.count_nonzero(w))) if w is not None else None
        for w in masks
    ]
    for name in ("_clear_startup_blocking_popup", "pitch_to_top_down", "ensure_walk_mode",
                 "_emit_inland_telemetry", "CoastalSampleCollector", "relative_camera"):
        monkeypatch.setattr(pond, name, Mock())
    monkeypatch.setattr(pond, "ensure_fishing_rod_equipped", Mock(return_value=True))
    monkeypatch.setattr(pond, "_guard_patrol_frame", Mock(return_value=("ok", frame)))
    monkeypatch.setattr(pond, "_safe_is_sprinting", Mock(return_value=False))
    pulse = Mock()
    monkeypatch.setattr(pond, "_hold_keys_pulse", pulse)
    result = pond.run_inland_lake_fishing(
        runtime, adapter, params, fishing_vision=Mock(bite_ready=True), coastal_vision=Mock(reticle_ready=True),
        food_vision=Mock(), dialogue_detector=Mock(), network_guard=Mock(), fish_detector_fn=detector,
        inland_segmenter=seg if model else None,
    )
    return result, pulse, detector, tracker


@pytest.mark.parametrize("mirror", [False, True])
def test_wrong_turn_is_bounded_and_never_reported_as_success(monkeypatch, mirror):
    result, pulse, detector, tracker = _run(
        monkeypatch, [_pools(mirror=mirror)] + [_pools(840, mirror=mirror)] * 5,
        {"patrol_strategy": "inner_bank", "target_quality": "gold_only"},
    )
    assert not result.succeeded and result.stop_reason == "bank_rejoin_failed"
    assert tracker.meta["patrol_strategy"] == "inner_bank"
    assert pulse.call_count == 4 and not detector.called
    assert all(c.args[1] == (("left",) if mirror else ("right",)) for c in pulse.call_args_list)
    assert tracker.finish.call_args.kwargs["status"] == "stopped"


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("at_start", [False, True])
def test_shaded_bank_can_resume_only_on_the_same_shore(monkeypatch, mirror, at_start):
    # The tree shadow connects to the pond across the player's feet.
    clear = np.zeros((720, 1280), np.uint8)
    clear[:, :588] = 255
    shaded = clear.copy()
    shaded[340:540, :920] = 255
    shaded[452:460, 636:644] = 0
    if mirror:
        clear, shaded = clear[:, ::-1].copy(), shaded[:, ::-1].copy()
    verifier = Mock()
    monkeypatch.setattr(pond, "get_inland_segmenter", lambda model: verifier)
    monkeypatch.setattr(pond, "_clear_line_loss_popup", Mock(return_value=False))
    for mask, can_resume in ((clear, True), (clear[:, ::-1].copy(), False)):
        verifier.segment.return_value = InlandSegResult(
            np.zeros_like(mask), mask, 0, int(np.count_nonzero(mask)),
        )
        result, pulse, detector, _ = _run(
            monkeypatch, [shaded if at_start else clear] + [shaded] * 20,
            {"patrol_strategy": "inner_bank", "max_grid_steps": 1},
        )
        failure = "no_start_bank" if at_start else "bank_lost"
        assert result.stop_reason == ("max_steps_reached" if can_resume else failure)
        assert not pulse.called and not detector.called


def test_missing_segmentation_stops_without_a_blind_walk_or_cast(monkeypatch):
    monkeypatch.setattr(pond, "_clear_line_loss_popup", Mock(return_value=False))
    monkeypatch.setattr(pond._ContinuousLinePatrol, "_pulse_forward", Mock(side_effect=AssertionError))
    result, pulse, detector, tracker = _run(
        monkeypatch, [_pools()] + [None] * 20, {"patrol_strategy": "inner_bank"},
    )
    assert not result.succeeded and result.stop_reason == "bank_lost"
    assert not pulse.called and not detector.called
    assert tracker.finish.call_args.kwargs["status"] == "stopped"


def test_unconfirmed_start_does_not_begin_a_lap(monkeypatch):
    result, pulse, detector, tracker = _run(monkeypatch, [None], {"patrol_strategy": "inner_bank"})
    assert not result.succeeded and result.stop_reason == "no_start_bank"
    assert not pulse.called and not detector.called
    assert tracker.finish.call_args.kwargs["status"] == "stopped"


def test_missing_model_declines_inner_bank(monkeypatch):
    result, *_ = _run(monkeypatch, [], {"patrol_strategy": "inner_bank"}, model=False)
    assert not result.succeeded and result.stop_reason == "missing_water_model"


@pytest.mark.parametrize("params", [
    {},
    {"patrol_strategy": "white_line"},
    {"patrol_strategy": "unknown"},
    {"patrol_strategy": "inner_bank", "route_end_mode": "stop"},
])
def test_default_and_explicit_stop_keep_the_white_line(monkeypatch, params):
    with patch.object(InnerBankRoute, "plan", side_effect=AssertionError):
        # No painted line in the frame. The usual white-line startup check must run.
        result, pulse, _, tracker = _run(monkeypatch, [_pools()], {**params, "align_camera": False})
    assert not result.succeeded and result.stop_reason == "no_start_line"
    assert tracker.meta["patrol_strategy"] == "white_line"
    assert not pulse.called


def test_option_is_scoped_to_inland_and_defaults_to_white_line():
    root = Path(__file__).resolve().parents[1]
    cfg = json.loads((root / "tasks/Fishing.json").read_text("utf-8"))
    key = "InlandLakeFishing_PatrolStrategy"
    assert [t["name"] for t in cfg["task"] if key in t.get("option", [])] == ["fishing_inland_lake"]
    option = cfg["option"][key]
    assert option["default_case"] == "white_line"
    assert {"white_line", "inner_bank"} <= {case["name"] for case in option["cases"]}
    for case in option["cases"]:
        assert case["pipeline_override"] == {
            "Obsyc_InlandLakeFishing": {"custom_action_param": {"patrol_strategy": case["name"]}}
        }


def _school_fish(x, y):
    return pond.FishShadow(x, y, 6144, 90.0, (x-48, y-32, 96, 64), float(np.hypot(x-640, y-420)), source="ai_fish")


@pytest.mark.parametrize("sign", [1, -1])
def test_inner_bank_orders_by_shore_before_applying_cast_range(sign):
    from obsyc.agent.navigation.inner_bank import match_on_bank
    from obsyc.agent.navigation.inner_bank_cast import bank_targets, bank_position

    water = np.zeros((720, 1280), np.uint8)
    water[:, 720:] = 255
    if sign == 1:
        water = water[:, ::-1].copy()
    side = "right" if sign == -1 else "left"
    ahead = _school_fish(640 - sign*254, 308)
    trailing = _school_fish(640 - sign*422, 329)
    assert not pond.is_ready_to_cast_inland(trailing, water_mask=water)
    assert bank_targets([ahead, trailing], water, side=side, quality="all") == [trailing, ahead]
    step = bank_position(trailing, water, side)
    assert step is not None and "forward" in step.keys
    assert abs(step.path[-1][1] - trailing.cy) < 18
    assert all(not water[y, x] for x, y in step.path)
    moved = _school_fish(640 - sign*467, 476)
    assert match_on_bank([trailing], [moved], direction=1) is moved


def test_inner_bank_position_ignores_short_sprite_bulge_without_mutating_water():
    from obsyc.agent.navigation.inner_bank_cast import bank_position

    water = np.zeros((720, 1280), np.uint8)
    for y in range(720):
        water[y, round(620 + 0.12*y):] = 255
    water[333:406, 625:] = 255
    saved = water.copy()
    step = bank_position(_school_fish(900, 287), water, "right")
    assert step is not None and step.keys == ("forward",) and step.dy < -70
    assert np.array_equal(water, saved)


def test_inner_bank_resumes_walking_after_one_sharp_turn():
    patrol = pond._ContinuousLinePatrol(camera_move_fn=Mock())
    patrol.inner_bank = InnerBankRoute(inward=-1)
    adapter = Mock()
    runtime = Mock(stopped=False)
    results = []
    with patch.object(patrol, "sync_sprint"):
        for i, angle in enumerate((35.4, -28, -20.4, -10)):
            plan = pond.LineContour2DPlan(True, False, bearing_deg=angle, reach_px=350)
            status, _ = patrol.step(
                runtime, adapter, _pools(), plan, now=i*0.5, align_camera=True,
                loop_at_end=False, has_fish_candidate=False, enable_sprint=False,
            )
            results.append((status, patrol.walking))
    assert results == [("pivoted", False)] + [("moved", True)] * 3


def test_reacquired_bank_can_turn_even_at_the_search_limit():
    patrol = pond._ContinuousLinePatrol(camera_move_fn=Mock())
    patrol.inner_bank = InnerBankRoute(inward=1)
    patrol.missing_ticks = pond.MAX_MISSING_LINE_TICKS
    patrol._non_progress_search_ticks = pond.MAX_NON_PROGRESS_SEARCH_TICKS
    runtime, adapter = Mock(stopped=False), Mock()
    with patch.object(patrol, "sync_sprint"):
        for i, angle in enumerate((90, 70, 50, 10)):
            plan = pond.LineContour2DPlan(True, False, bearing_deg=angle, reach_px=350)
            status, _ = patrol.step(
                runtime, adapter, _pools(), plan, now=i*0.1, align_camera=True,
                loop_at_end=False, has_fish_candidate=False, enable_sprint=False,
            )
            assert status == ("pivoted" if angle > 34 else "moved")
            assert patrol.missing_ticks == patrol._non_progress_search_ticks == 0


def test_inner_bank_recovers_pitch_and_bounds_false_reacquisitions():
    moves = []
    patrol = pond._ContinuousLinePatrol(camera_move_fn=lambda _, dx, dy: moves.append((dx, dy)))
    patrol.inner_bank = InnerBankRoute(inward=1)
    runtime, adapter = Mock(stopped=False), Mock()
    frame = _pools()
    missing = patrol.inner_bank.plan(None)
    turn = pond.LineContour2DPlan(True, False, bearing_deg=95, reach_px=350)
    straight = patrol.inner_bank.plan(frame)

    def step(plan):
        return patrol.step(
            runtime, adapter, frame, plan, now=len(moves) * 0.2, align_camera=True,
            loop_at_end=False, has_fish_candidate=False, enable_sprint=False,
        )[0]

    with patch.object(patrol, "sync_sprint"):
        for i in range(24):
            assert step((missing, turn)[i % 2]) == "pivoted"
            if any(dy > 0 for _, dy in moves):
                break
        assert any(dy > 0 for _, dy in moves) and not patrol.walking
        for _ in range(5):
            assert step(straight) == "moved"
        assert patrol.inner_bank.inward == 1
        moves.clear()
        # An occasional straight frame among false banks must not allow endless rotation.
        for i in range(60):
            if step((missing, turn, straight)[i % 3]) == "line_lost":
                break
        else:
            pytest.fail("inner-bank search did not terminate")
        assert any(dy > 0 for _, dy in moves) and not patrol.walking


@pytest.mark.parametrize("sign", [1, -1])
def test_repeated_opposite_pivots_recover_the_original_shore(sign):
    moves = []
    patrol = pond._ContinuousLinePatrol(camera_move_fn=lambda _, dx, dy: moves.append(dx))
    route = patrol.inner_bank = InnerBankRoute(inward=sign)
    runtime, adapter = Mock(stopped=False), Mock()
    water = np.zeros((720, 1280), np.uint8)
    water[:, :432] = 255
    cv2.ellipse(water, (846, 464), (110, 96), 0, 0, 360, 255, -1)
    if sign < 0:
        water = water[:, ::-1].copy()
    original = water.copy()
    ticks = count()

    def step(plan):
        return patrol.step(runtime, adapter, water, plan, now=next(ticks) * 0.3, align_camera=True,
                           loop_at_end=False, has_fish_candidate=False, enable_sprint=False)[0]

    with patch.object(patrol, "sync_sprint"), patch.object(pond, "pitch_to_top_down"):
        for angle in (95, -95, 95, -95, 95):
            assert step(pond.LineContour2DPlan(True, False, bearing_deg=angle * sign)) == "pivoted"
            assert not patrol.bank_side_locked
        assert step(pond.LineContour2DPlan(True, False, bearing_deg=-95 * sign)) == "pivoted"
        assert patrol.bank_side_locked
        plan = route.plan(water, focus_side=patrol.bank_side_locked)
        assert plan.found and plan.bearing_deg * sign < 0 and np.array_equal(water, original)
        assert step(plan) == "pivoted" and moves[-1] * sign < 0
        assert step(pond.LineContour2DPlan(True, False, bearing_deg=95 * sign)) == "pivoted"
        assert moves[-1] * sign < 0 and not patrol.walking
        straight = route.plan(_pools(mirror=sign < 0))
        assert step(straight) == "moved" and patrol.bank_side_locked
        assert step(straight) == step(straight) == "moved"
        assert not patrol.bank_side_locked and route.inward == sign


@pytest.mark.parametrize("sign", [1, -1])
def test_recess_uses_the_same_hull_chord_for_walking_and_approach(sign):
    from obsyc.agent.navigation.inner_bank_cast import _bank_lane

    water = np.zeros((720, 1280), np.uint8)
    water[:, :588] = 255
    water[224:408, 508:] = 0
    if sign < 0:
        water = water[:, ::-1].copy()
    saved = water.copy()
    route = InnerBankRoute(inward=sign)
    plan = route.plan(water)
    assert plan.found and abs(plan.bearing_deg) < 5 and abs(plan.preview_bearing_deg) < 5
    lane = _bank_lane(water, route.side)
    assert lane is not None
    across = [x for x, y in lane.points if 224 < y < 408]
    assert across and max(across) - min(across) <= 4
    assert np.array_equal(water, saved)


@pytest.mark.parametrize("sign", [1, -1])
def test_clipped_next_pool_does_not_draw_the_player_onto_the_cross_path(sign):
    from obsyc.agent.navigation.inner_bank_cast import bank_position

    # Only the far end of the divider is visible below the current pool.
    water = np.zeros((720, 1280), np.uint8)
    water[:480, :600] = 255
    water[480:, :300] = 255
    if sign < 0:
        water = water[:, ::-1].copy()
    fish = _school_fish(640 - sign * 292, 365)
    step = bank_position(fish, water, "left" if sign > 0 else "right")
    assert step is not None and step.keys == ("forward",)
    assert abs(step.path[-1][0] - 640) <= 20
    assert abs(step.path[-1][1] - fish.cy) <= 22


@pytest.mark.parametrize("sign", [1, -1])
def test_turn_back_to_the_locked_bank_without_stepping_into_the_water(sign):
    water = np.zeros((720, 1280), np.uint8)
    water[596:, :] = 255
    route = InnerBankRoute(inward=sign)
    patrol = pond._ContinuousLinePatrol(camera_move_fn=Mock())
    patrol.inner_bank = route
    plan = route.plan(water)
    assert plan.found and abs(plan.bearing_deg + sign * 90) <= 3
    assert route.advance_once and not route.rejoin_dx
    with patch.object(patrol, "sync_sprint"), patch.object(patrol, "start_walk") as walk:
        status, distance = patrol.step(
            Mock(stopped=False), Mock(), water, plan, now=1.0, align_camera=True,
            loop_at_end=False, has_fish_candidate=False, enable_sprint=True,
        )
        assert status == "pivoted" and distance == 0
        walk.assert_not_called()
    # An unresponsive camera must not lead to an endless turn.
    assert any(not route.plan(water).found for _ in range(12))
    assert route.plan(_pools(mirror=sign < 0)).found
    assert route.inward == sign and route.plan(water).found


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("visible", [True, False])
@pytest.mark.parametrize("reverse", [True, False])
def test_inner_bank_faces_the_current_fish_and_verifies_it_again(sign, visible, reverse):
    from obsyc.agent.navigation import inner_bank_fishing as fishing
    from obsyc.agent.navigation.inner_bank_cast import BankPosition

    water = np.zeros((720, 1280), np.uint8)
    water[:, :588] = 255
    if sign < 0:
        water = water[:, ::-1].copy()
    route = InnerBankRoute(inward=sign)
    frame = np.zeros((720, 1280, 3), np.uint8)
    runtime = Mock(stopped=False)
    runtime.capture.return_value = frame
    move = Mock()
    start = _school_fish(640 - sign * 170, 519)
    close = _school_fish(640 - sign * 201, 414)
    fresh = _school_fish(640 - sign * 194, 413)
    detect = Mock(side_effect=([[close]] if reverse else []) + [[fresh] if visible else [], []])
    step = BankPosition(((640, 450), (640, 582)), ("backward",), 0, 132)
    shifts = ([(0, -105)] if reverse else []) + [(0, 0), (0, 0)]
    with (patch.object(fishing, "bank_position", side_effect=[step if reverse else None, None]),
          patch.object(fishing, "coastal_background_shift", side_effect=shifts)):
        result = fishing.position_ring_cast(
            runtime, move, start if reverse else close, frame, ring=route, water=water,
            segment=lambda _: Mock(water_px=200000, water_mask=water), detect=detect,
            target_quality="all", skip_zones=[], expired=lambda: False, ground_shift=Mock(),
        )
    expected = [("backward",), (route.side,)] if reverse else [(route.side,)]
    assert [call.args[0] for call in move.call_args_list] == expected
    assert move.call_args.args[1] == (0.14 if reverse else 0.075)
    if visible:
        assert result is not None and result[0] is fresh
    else:
        assert result is None


@pytest.mark.parametrize("quality", ["all", "gold_priority", "gold_only"])
@pytest.mark.parametrize("reliable", [True, False])
def test_approach_filters_sightings_and_shifts_zones_only_with_measured_motion(quality, reliable):
    from obsyc.agent.navigation import inner_bank_fishing as fishing
    from obsyc.agent.navigation.inner_bank_cast import BankPosition

    route = InnerBankRoute(inward=1)
    water = np.zeros((720, 1280), np.uint8)
    water[:, :588] = 255
    frame = np.zeros((720, 1280, 3), np.uint8)
    runtime = Mock(stopped=False)
    runtime.capture.return_value = frame
    start = replace(_school_fish(448, 286), is_gold=True)
    goal = replace(_school_fish(448, 418), is_gold=True)
    ordinary = _school_fish(448, 540)
    step = BankPosition(((640, 450), (640, 318)), ("forward",), 0, -132)
    zones = [(300, 240, 100)]
    # A spurious sideways shift misses the target. Only the stride can associate it.
    shift = (0, 132) if reliable else (20, 0)
    with (patch.object(fishing, "bank_position", side_effect=[step, None]),
          patch.object(fishing, "coastal_background_shift", side_effect=[shift, (0, 0)]),
          patch.object(fishing, "_landmark_shift", return_value=None),
          patch.object(fishing.task_time, "monotonic", side_effect=count(1, 0.2))):
        result = fishing.position_ring_cast(
            runtime, Mock(), start, frame, ring=route, water=water,
            segment=lambda _: Mock(water_px=200000, water_mask=water),
            detect=lambda *_: [ordinary, goal], target_quality=quality,
            skip_zones=zones, expired=lambda: False, ground_shift=Mock(),
        )
    assert result is not None and result[0] is goal
    assert zones == [(300, 372 if reliable else 240, 100)]
    assert route.sightings.pending is (None if quality == "gold_only" else ordinary)


def test_recent_sighting_uses_the_patrol_timestamp_for_expiry():
    from obsyc.agent.navigation import inner_bank_fishing as fishing

    ring = InnerBankRoute(inward=1)
    ring.sightings.remember_passed(_school_fish(420, 535), 10.0)
    with patch.object(fishing, "scan_behind") as back, patch.object(fishing.task_time, "monotonic", return_value=25.1):
        assert fishing.recent_sighting(ring, _pools(), 24.9, []) is back.return_value
        assert fishing.recent_sighting(ring, _pools(), 24.9, []) is None


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("reverse", [True, False])
def test_lift_keeps_the_same_shadow_when_the_other_moves_onto_its_old_pixel(sign, reverse):
    from obsyc.agent.navigation.inner_bank import BankSightings
    from obsyc.agent.navigation.inner_bank_fishing import paired_bank_scan

    def fish(x, y):
        return _school_fish(640 + sign * (x - 640), y)

    frame = np.zeros((720, 1280, 3), np.uint8)
    target, other = fish(659.5, 277), fish(563, 223)
    moved, neighbour = fish(718, 300), fish(611.5, 236.5)
    later = fish(716, 328)
    pair = [neighbour, moved] if reverse else [moved, neighbour]
    sightings = BankSightings()
    sightings.observe([target, other], target, 1.0, "all")
    assert sightings.pair == (target, other)
    detector = Mock(side_effect=[pair, [fish(732, 318)], [fish(541, 219)], [fish(548, 215), later], pair])
    wrap = paired_bank_scan(frame, target, other)
    scan = wrap(detector)
    lifted = frame.copy()
    assert scan(lifted) == [moved]
    assert scan(lifted)[0].cy == 318
    assert not scan(lifted)
    assert scan(lifted) == [later]
    assert wrap(detector)(lifted) == pair  # a recast starts with a fresh selection


@pytest.mark.parametrize("key", INLAND_CAST_STRATEGY_SPECS)
def test_all_inland_strategies_pair_at_lift_and_start_fresh_on_target_switch(key):
    from obsyc.agent import cast_aim_entry
    from obsyc.agent.navigation import inner_bank_fishing as fishing

    strategy = INLAND_CAST_STRATEGY_SPECS[key]
    runtime = Mock(stopped=False, capture_horizontal_scale=1.0, capture_vertical_scale=1.0)
    frame = np.zeros((720, 1280, 3), np.uint8)
    runtime.capture.return_value = frame
    water = np.zeros((720, 1280), np.uint8)
    water[:, :588] = 255
    start = [_school_fish(462, 405), _school_fish(350, 352)]
    lifted = [_school_fish(554, 442), _school_fish(442, 389)]
    scan = Mock(return_value=lifted[::-1])
    adaptive, locked = Mock(return_value=scan), Mock(return_value=scan)
    independent = strategy.aim_engine == "independent"
    raw = scan if independent else Mock(side_effect=AssertionError)
    selected = []

    def aim(*args, initial_target, fish_detector, **kwargs):
        selected.append(initial_target)
        if key == "predictive_flick":
            # The unzoomed velocity sample must preserve the full school.
            assert fish_detector(frame) == lifted[::-1]
        assert fish_detector(frame.copy()) == [lifted[len(selected)-1]]
        return pond.AimResult("cancelled" if len(selected) == 1 else "stopped", frame)

    with (patch.object(fishing, "bank_position", return_value=None),
          patch.object(fishing, "coastal_background_shift", return_value=(0, 0)),
          patch.object(pond, "aim_and_cast_reticle", side_effect=aim),
          patch.object(cast_aim_entry, "aim_and_cast_reticle_v2", side_effect=aim)):
        status, _ = pond._run_confirmed_school_session(
            runtime, Mock(), Mock(inner_bank=InnerBankRoute(inward=1)),
            initial_target=start[0], initial_frame=frame, water_mask=water, approach_shore=False,
            segment_frame=lambda _: Mock(water_px=200000, water_mask=water), plan_frame=Mock(),
            aim_scan_factory=adaptive if key == "adaptive_flick" else None,
            make_locked_aim_detector=locked if key != "adaptive_flick" else None,
            detect_fish=raw, detect_fish_with_water=lambda *_: start,
            c_vision=Mock(), f_vision=Mock(), detector=Mock(), fd_vision=Mock(), adaptive_tracker=Mock(),
            stop_ctrl=Mock(**{"check.return_value": None, "timed_stop.return_value": None}),
            net_guard=Mock(), tracker=Mock(), harvest_counts=Mock(), counters=pond._SessionCounters(),
            skip_zones=[], target_quality="all", cast_strategy_key=key, verify_fish_before_release=True,
            predictive_lead=strategy.predictive_lead, direct_first_move=strategy.direct_first_move,
            bite_timeout=20, reel_timeout=12, auto_eat=False, record_harvest=False,
            footprints_vision=None, footprints_state=Mock(),
        )
    assert status == "stopped" and selected == start
    assert adaptive.call_count == (2 if key == "adaptive_flick" else 0)
    assert locked.call_count == (0 if independent or key == "adaptive_flick" else 2)
    assert all(call.args[0] is frame and call.args[1] is water for call in locked.call_args_list)


def test_inner_bank_single_shadow_and_ambiguous_pair_pass_through():
    from obsyc.agent.navigation.inner_bank_fishing import paired_bank_scan

    frame = np.zeros((720, 1280, 3), np.uint8)
    target = _school_fish(810, 320)
    for hits in ([target], [target, _school_fish(706, 322)]):
        scan = paired_bank_scan(frame, target, None)(lambda _: hits)
        assert scan(frame.copy()) is hits


def test_stance_arrow_starts_at_end_of_bank_path_and_points_to_fish():
    from obsyc.agent.navigation import inner_bank_fishing as fishing
    from obsyc.agent.navigation.inner_bank_cast import BankPosition

    path = tuple((640 - i, 450 - 2*i) for i in range(41))
    with patch.object(fishing.video_annotations, "publish") as publish:
        fishing._show_stance(BankPosition(path), _school_fish(638, 258))
        assert publish.call_args.args == ("path", (path[-1], (638, 258)))
        lane = publish.call_args.kwargs["details"]
        assert len(lane) <= 24 and lane[0] == path[0] and lane[-1] == path[-1]


@pytest.mark.parametrize("sign", [1, -1])
def test_angled_divider_steers_along_the_near_lip(sign):
    route = InnerBankRoute(inward=sign)
    # At 420 - 138 the near sample is still on the divider. The far
    # sample at 420 - 295 can already see the wider pool ahead.
    water = np.zeros((720, 1280), np.uint8)
    water[:225, :708] = 255
    water[405:, :588] = 255
    if sign < 0:
        water = water[:, ::-1].copy()
    plan = route.plan(water)
    assert plan.found and not route.rejoin_dx
    assert abs(plan.bearing_deg) < 12 and sign * plan.preview_bearing_deg > 12

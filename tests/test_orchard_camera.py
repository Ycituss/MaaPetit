from collections import Counter
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest

from obsyc.agent.orchard import OrchardError, Point, Pulse, Tree
from obsyc.agent.orchard.camera import SceneTrack, look_while_walking
from obsyc.agent.orchard.harvest import Attempt
from obsyc.agent.orchard.map import Selection, terrain
from obsyc.agent.orchard.navigation import Approach, Route
from obsyc.agent.task_control import TaskStopped
from tests.test_orchard import fake_controller


def woods():
    f = np.full((720, 1280, 3), (38, 106, 54), np.uint8)
    rng = np.random.default_rng(4)
    for x, y in rng.integers((170, 148), (1100, 595), (500, 2)):
        cv2.rectangle(f, (x, y), (x+12, y+17), (18, 42, 79), -1)
        cv2.circle(f, (x+4, y+12), 3, (55, 96, 141), -1)
    return f


def shifted(f, dx, dy):
    return cv2.warpAffine(f, np.float32([[1, 0, dx], [0, 1, dy]]), (1280, 720), borderMode=cv2.BORDER_REFLECT)


def trees():
    return [Tree("T01", Point(654, 159), 1, 40), Tree("T02", Point(655, 194), 1, 40)]


def test_tilt_is_balanced_and_only_on_long_legs():
    steps = (Pulse(0, 150, duration_ms=150),) * 5
    moved = look_while_walking(steps)
    assert moved[0].dy > 0 and sum(p.dy for p in moved) == 0
    assert all(not p.dx for p in moved)
    assert [(p.right_ms, p.forward_ms, p.duration_ms) for p in steps] == [
        (p.right_ms, p.forward_ms, p.duration_ms) for p in moved]
    assert look_while_walking(steps[:2]) == steps[:2]


def test_pitch_probe_uses_both_sides_and_never_backs_away_from_a_limit():
    frame = woods()
    anchor = SceneTrack(frame)
    assert abs(anchor.pitch_response(SceneTrack(shifted(frame, 0, 20)))) == pytest.approx(10, abs=1)
    assert anchor.pitch_response(SceneTrack(frame*0)) is None
    c = fake_controller()
    c.hud = MagicMock(return_value=frame)
    c.prompt = MagicMock(return_value=False)
    c.pulse = MagicMock()
    c.probe_canopy(frame)
    assert [s.args[0].dy for s in c.pulse.call_args_list] == [60]


def test_pitch_probe_restores_view_after_pickup_and_aborts_on_focus_loss():
    frame = woods()
    c = fake_controller()
    c.hud = MagicMock(side_effect=[shifted(frame, 0, 20), shifted(frame, 0, 44)])
    c.prompt = MagicMock(side_effect=[False, True])
    c.collect, c.pulse = MagicMock(), MagicMock()
    attempt = Attempt(trees()[0], Point(642, 174), reserved=3, levels=(12, 11))
    c.probe_canopy(frame, attempt)
    values = [s.args[0].dy for s in c.pulse.call_args_list]
    assert len(values) == 4 and sum(values) == 0 and values[1] != values[0]
    assert c.collect.call_args.args[1] is attempt and c.collect.call_args.kwargs["recovery"]
    c.pulse.reset_mock()
    c.adapter.foreground.return_value = False
    c.hud = MagicMock(side_effect=TaskStopped("focus"))
    with pytest.raises(TaskStopped):
        c.probe_canopy(frame, attempt)
    assert c.pulse.call_count == 1


def test_holds_a_clear_side_view_during_the_swing_then_restores_heading():
    hidden = woods()
    hidden[322:470, 585:695] = (35, 112, 43)
    clear = shifted(hidden, 87, 0)
    clear[322:470, 585:695] = (120, 56, 61)
    c = fake_controller()
    c.ensure_stamina = c.collect = c.save_progress = MagicMock()
    c.prompt, c.feed = lambda _: False, lambda _: Counter()
    tree = Tree("T", Point(638, 164), -1, 40.)
    yaw, observed = [], []
    def turn(p):
        assert not p.forward_ms and not p.right_ms and not p.dy
        yaw.append(p.dx)
    def swing(attempt, frame):
        observed.append(sum(yaw))
        assert frame is clear
        return clear
    c.hud = lambda: clear if sum(yaw) <= -260 else hidden
    c.pulse, c.swing = turn, swing
    c.harvest(Approach(tree, tree.stand(), ()), MagicMock(), MagicMock())
    assert len(observed) == 1 and -320 <= observed[0] <= -260
    assert sum(yaw) == 0 and len(yaw) <= 4


@pytest.mark.parametrize("obscured_again", [True, False])
def test_relocates_before_one_more_look_without_replaying_a_swing(obscured_again):
    hidden = woods()
    hidden[322:470, 585:695] = (35, 112, 43)
    clear = hidden.copy()
    clear[322:470, 585:695] = (120, 56, 61)
    tree = Tree("T", Point(936, 405), 1, 40.)
    grid, floor = terrain(np.full((1400, 2100, 3), (30, 104, 50), np.uint8),
                          Selection("demo", [tree.center], []))
    route = Route([tree], set(), heading=1, interval=160, grid=grid, floor=floor)
    visit = route.approach(tree.stand(), lambda steps, goal: goal)
    c = fake_controller()
    c.ensure_stamina = c.collect = c.save_progress = c.pulse = MagicMock()
    c.prompt, c.feed = lambda _: False, lambda _: Counter()
    c.ledger = MagicMock()
    c.ledger.count.return_value = 0
    positions = []
    def travel(pulses, goal):
        assert not c.book.attempts
        positions.append(bool(pulses))
        return Point(927.92, 414.37) if not pulses else Point(923, 419.43)

    c.hud = lambda: clear if any(positions) and not obscured_again else hidden
    c.swing = MagicMock(return_value=clear)
    if obscured_again:
        with pytest.raises(OrchardError, match="遮挡"):
            c.harvest(visit, route, travel)
        assert positions == [False, True]
        assert not c.swing.called and not c.book.attempts
        return
    c.harvest(visit, route, travel)
    assert positions == [False, True]
    assert c.swing.call_count == 1 and c.book.attempts[0].at == Point(923, 419.43)
    assert route.last_stand == c.book.attempts[0].at and not route.remaining


def test_aborts_before_second_side_when_camera_did_not_return():
    base = woods()
    base[322:470, 585:695] = (35, 112, 43)
    other = shifted(base, 28, 0)
    other[322:470, 585:695] = (35, 112, 43)
    c = fake_controller()
    c.pulse, c.hud = MagicMock(), MagicMock(return_value=other)
    with pytest.raises(OrchardError, match="回正"):
        with c.swing_view(Tree("T", Point(600, 300), 1, 40.), base):
            pytest.fail("镜头偏移时不应挥斧")
    assert c.pulse.call_count == 4 and not c.book.attempts


def test_side_view_never_spends_an_attempt_on_occlusion_or_sends_input_after_focus_loss():
    scene = woods()
    scene[322:470, 585:695] = (35, 112, 43)
    c = fake_controller()
    c.pulse, c.hud = MagicMock(), MagicMock(return_value=scene)
    tree = Tree("T", Point(600, 300), 1, 40.)
    with pytest.raises(OrchardError, match="遮挡"):
        with c.swing_view(tree, scene):
            pytest.fail("不应进入挥斧阶段")
    turns = [call.args[0].dx for call in c.pulse.call_args_list]
    assert len(turns) == 8 and sum(turns) == 0 and not c.book.attempts
    c.pulse.reset_mock()
    def lose_focus():
        c.adapter.foreground.return_value = False
        raise TaskStopped("focus")
    c.hud.side_effect = lose_focus
    with pytest.raises(TaskStopped):
        with c.swing_view(tree, scene):
            pytest.fail("失焦后不应继续")
    assert c.pulse.call_count == 2 and not c.book.attempts

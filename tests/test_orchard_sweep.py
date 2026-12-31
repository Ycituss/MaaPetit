"""模拟地图落点和掉落，运行正式调度、次数预留、补捡与持久化。"""
import json
from collections import Counter
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

import obsyc.agent.account_state as acct
from obsyc.agent.action import tree_chopping_orchard as action
from obsyc.agent.orchard import OrchardError, Point, Tree
from obsyc.agent.orchard.map import OX, OY, RouteBlocked, Selection, cell, terrain
from obsyc.agent.orchard.navigation import Route
from obsyc.agent.task_control import FocusLost, TaskStopped
from tests.test_orchard import config, fake_controller
from tests.test_orchard_map import scene


def run_field(folder, monkeypatch, observations, *, rear=(), start_energy=30, stops=None,
              keep_rear_prompt=False, uid="123456789"):
    """模拟定位和屏幕观测。正式控制器规划、分配次数、决策及保存结果。"""
    monkeypatch.setattr(acct, "STATE_PATH", folder/"account.json")
    monkeypatch.setattr(action, "ensure_axe_equipped", lambda *a: True)
    monkeypatch.setattr(action.controls, "ensure_walk_mode", lambda *a: None)
    frame = scene()
    frame[322:470, 585:695] = (124, 69, 75)  # 主流程回放中角色可见，遮挡在专项用例中注入。
    canvas = np.full((OY+440, OX+800, 3), (21, 147, 65), np.uint8)
    monkeypatch.setattr(Selection, "load", lambda s, d: (frame, canvas))
    points = [Point(650, 175+i*36) for i in range(len(observations))]
    at = Point(638, 190)
    c = fake_controller()
    c.opts = config(orchard_code="0123456789ab|"+";".join(f"{q.x},{q.y}" for q in points)+"|")
    c.folder = folder
    c.vision = MagicMock()
    c.rt.capture_vertical_scale = 1.
    c.rt.capture.return_value = frame
    c.rt.ocr.return_value = [SimpleNamespace(text=f"UID: {uid}", score=.99, box=(1125, 700, 130, 18))]
    c.map_frame, c.hud = lambda: frame, lambda: frame
    c.ensure_stamina = c.play = c.probe_canopy = MagicMock()
    cuts = []
    behind = set(rear)
    stamina = start_energy
    visible = None
    def swing(attempt, image):
        nonlocal stamina, visible
        i = points.index(attempt.tree.center)
        cuts.append(i)
        attempt.reserved = c.ledger.reserve_remaining(attempt.tree, uid)
        cost, visible = observations[i]
        attempt.levels = (stamina, stamina-cost)
        stamina -= cost
        return image
    def position(self, frame, goal=None):
        nonlocal at, visible
        if goal is None:
            return at
        if stops:
            stops(len(cuts))
        if goal not in [p.tree_foot() for p in points]:
            at = goal
        for i in list(behind):
            if at.distance(Point(662, 190+i*36)) < 2:
                visible = "热木"
                behind.remove(i)
        return at
    def collect(image, attempt=None, *, recovery=False):
        nonlocal visible
        wood = Counter({"碎木": 3}) if visible == "碎木" else Counter({"热木": 1}) if visible == "热木" else Counter()
        if visible:
            c.book.receive(wood, attempt, recovery=recovery)
            c.save_progress()
            visible = "芒果" if recovery and keep_rear_prompt else None
        return wood.total()
    monkeypatch.setattr(action.OrchardLocator, "position", position)
    c.swing, c.collect = swing, collect
    c.prompt, c.feed = lambda f: bool(visible), lambda f: Counter()
    return c, cuts, c.execute()


def test_identity_comes_from_live_frames_even_when_account_cache_changes(tmp_path, monkeypatch):
    cases = [(3, "碎木")]
    _, cuts, done = run_field(tmp_path, monkeypatch, cases)
    assert cuts == [0] and done
    cache = tmp_path / "account.json"
    cache.write_text(json.dumps({"current_uid": "CN:123456789"}))
    _, cuts, done = run_field(tmp_path, monkeypatch, cases)
    assert not cuts and done
    # 同一份缓存没有刷新，但游戏已经换号。
    _, cuts, done = run_field(tmp_path, monkeypatch, cases, uid="987654321")
    assert cuts == [0] and done
    assert "987654321" not in cache.read_text()


def test_one_miss_does_not_abort_remaining_trees_or_count_as_completed(tmp_path, monkeypatch):
    c, cuts, complete = run_field(tmp_path, monkeypatch, [(0, None), (3, "碎木")])
    assert cuts == [0, 1] and not complete
    assert c.book.confirmed == {"T02": {"碎木": 3}}
    again, retried, _ = run_field(tmp_path, monkeypatch, [(0, None), (3, "碎木")])
    assert not retried and not again.book.attempts


def test_mango_only_prompts_immediate_look_behind_before_the_next_tree(tmp_path, monkeypatch):
    c, cuts, complete = run_field(tmp_path, monkeypatch, [(3, "芒果"), (3, "碎木")], rear=[0])
    assert complete and cuts == [0, 1]
    assert c.book.confirmed == {"T01": {"热木": 1}, "T02": {"碎木": 3}}
    assert not c.book.attempts[0].direct
    assert c.book.attempts[0].recovered == {"热木": 1}


def test_receipt_with_persistent_prompt_survives_restart_without_another_swing(tmp_path, monkeypatch):
    observations = [(1, None)]
    c, cuts, done = run_field(tmp_path, monkeypatch, observations, rear=[0], keep_rear_prompt=True)
    assert cuts == [0] and not done
    assert c.book.confirmed == {"T01": {"热木": 1}}

    resumed, cuts, done = run_field(tmp_path, monkeypatch, observations, rear=[0])
    assert not cuts and done
    assert resumed.book.total == {"热木": 1}
    assert not resumed.book.confirmed  # 复查的散落物不能再记到原树。
    again, cuts, done = run_field(tmp_path, monkeypatch, observations, rear=[0])
    assert not cuts and done and not again.book.total


def test_return_pass_recovers_drops_without_crediting_a_previous_tree(tmp_path, monkeypatch):
    c, cuts, complete = run_field(tmp_path, monkeypatch, [(3, "热木"), (3, "碎木")], rear=[0])
    assert cuts == [0, 1] and complete
    assert c.book.confirmed == {"T01": {"热木": 1}, "T02": {"碎木": 3}}
    assert c.book.total == {"热木": 2, "碎木": 3}
    saved = json.loads((tmp_path/"last_run.json").read_text(encoding="utf8"))
    assert saved["unassigned"] == {"热木": 1}
    assert "timing" not in saved and not (tmp_path / "runs").exists()
    other, repeat, _ = run_field(tmp_path, monkeypatch, [(3, "热木"), (3, "碎木")], rear=[0])
    assert not repeat and not other.book.total


def test_interrupted_sweep_resumes_pickups_without_swinging_again(tmp_path, monkeypatch):
    def interrupt(cuts):
        if cuts:
            raise TaskStopped("lost focus")
    with pytest.raises(TaskStopped, match="lost focus"):
        run_field(tmp_path, monkeypatch, [(3, "热木")], rear=[0], stops=interrupt)
    c, cuts, _ = run_field(tmp_path, monkeypatch, [(3, "热木")], rear=[0])
    assert not cuts and not c.book.confirmed
    assert c.book.total == {"热木": 1}
    again, _, _ = run_field(tmp_path, monkeypatch, [(3, "热木")], rear=[0])
    assert not again.book.total


def test_blocked_reverse_side_stays_pending_but_other_trees_are_harvested(tmp_path, monkeypatch):
    def edge(image, selected):
        grid, floor = terrain(image, selected)
        x, _ = cell(Point(650, 190))
        grid[:, x+1:] = floor[:, x+1:] = 0
        return grid, floor
    monkeypatch.setattr(action, "terrain", edge)
    c, cuts, done = run_field(tmp_path, monkeypatch, [(3, "芒果"), (3, "碎木")], rear=[0])
    assert cuts == [0, 1] and not done and c.book.total == {"碎木": 3}
    assert c.ledger.has_deferred()
    pending = action.Ledger(tmp_path, "123456789", action.server_day_key).returns(c.selection.version, [Tree("T01", Point(650, 175), 1, 40.)], {})
    assert [t.name for t in pending] == ["T01"]


def test_three_consecutive_missing_hits_stop_the_rest_of_the_route(tmp_path, monkeypatch):
    with pytest.raises(OrchardError, match="连续"):
        run_field(tmp_path, monkeypatch, [(0, None)] * 4)
    attempts = json.loads((tmp_path/"last_run.json").read_text("utf8"))["attempts"]
    assert len(attempts) == 3 and all(not item["confirmed"] for item in attempts)


def test_blocked_return_picks_up_visible_wood_once_without_crediting_the_tree():
    c = fake_controller()
    tree = Tree("edge", Point(650, 180), 1, 40.)
    attempt = c.book.begin(tree, tree.stand())
    attempt.reserved, attempt.levels = 3, (10, 9, 8, 7)
    grid = np.zeros((200, 300), np.uint8)
    route = Route([tree], {tree.name}, heading=1, interval=160, grid=grid, floor=grid)
    frame = scene()
    c.hud, c.prompt = MagicMock(return_value=frame), MagicMock(return_value=True)
    def collect(image, selected=None, *, recovery=False):
        assert image is frame and selected is None and recovery
        c.book.receive(Counter({"热木": 1}), selected, recovery=True)
        return 1
    c.collect = MagicMock(side_effect=collect)
    move = MagicMock()
    with pytest.raises(OrchardError, match="起点"):
        c.check_other_side(tree, tree.stand(), route, move, immediate=attempt)
    assert c.collect.call_count == 1 and not move.called and not attempt.confirmed
    assert c.book.snapshot()["unassigned"] == {"热木": 1}


def test_blocked_return_does_not_interact_after_focus_loss_or_without_a_pickup_prompt():
    c = fake_controller()
    c.hud, c.prompt, c.collect = MagicMock(return_value=scene()), MagicMock(return_value=False), MagicMock()
    tree = Tree("edge", Point(650, 180), 1, 40.)
    route = MagicMock()
    route.approach.side_effect = RouteBlocked("受阻")
    with pytest.raises(RouteBlocked, match="受阻"):
        c.check_other_side(tree, tree.stand(), route, MagicMock())
    c.adapter.foreground.return_value = False
    c.prompt.return_value = True
    with pytest.raises(FocusLost, match="焦点"):
        c.check_other_side(tree, tree.stand(), route, MagicMock())
    c.collect.assert_not_called()
    assert c.hud.call_count == 1


def test_restart_does_not_report_a_full_selection_when_a_tree_still_has_no_receipt(tmp_path, monkeypatch):
    observations = [(0, None), (3, "碎木")]
    _, original, complete = run_field(tmp_path, monkeypatch, observations)
    assert original == [0, 1] and not complete
    resumed, repeated, complete = run_field(tmp_path, monkeypatch, observations)
    assert not repeated and not resumed.book.total
    assert not complete


def test_attempted_rows_without_observed_hits_stay_visible_with_no_receipt(tmp_path, monkeypatch):
    # 连续两棵空砍，只有下一棵出现了木材提示。三棵都预留过次数。
    cases = [(0, None), (0, None), (3, "碎木")]
    c, cuts, complete = run_field(tmp_path, monkeypatch, cases)
    assert not complete and cuts == [0, 1, 2]
    assert c.book.confirmed == {"T03": {"碎木": 3}}
    page = json.loads((tmp_path/"last_run.json").read_text("utf8"))
    assert page["unconfirmed"] == ["T01", "T02"]
    resumed, cuts, done = run_field(tmp_path, monkeypatch, cases)
    assert not cuts and not done and not resumed.book.total


@pytest.mark.parametrize("immediate", [True, False])
def test_check_the_front_strip_when_no_prompt_is_visible_behind(immediate):
    c = fake_controller()
    t = Tree("A", Point(650, 205), 1, 40.)
    g, f = terrain(np.full((OY+320, OX+770, 3), (26, 128, 48), np.uint8), Selection("test", [t.center], []))
    route = Route([t], {"A"}, heading=1, interval=160, grid=g, floor=f)
    attempt = c.book.begin(t, t.stand())
    attempt.reserved, attempt.levels = 3, (9, 6)
    here = Point(662, 220)
    moves = []
    def travel(steps, goal):
        nonlocal here
        assert steps and all(not step.dx and not step.dy for step in steps)
        here = goal
        moves.append(goal)
        return here
    c.ledger = MagicMock()
    c.hud = MagicMock(return_value=scene())
    c.prompt = lambda frame: here.y >= 229 and not c.collect.called
    def collect(frame, selected=None, *, recovery=False):
        assert recovery and (selected is attempt if immediate else selected is None)
        c.book.receive(Counter({"碎木": 1}), selected, recovery=True)
        return 1
    c.collect = MagicMock(side_effect=collect)
    at = c.check_other_side(t, here, route, travel, immediate=attempt if immediate else None)
    assert at == here and len(moves) == 1 and c.collect.call_count == 1
    assert attempt.confirmed == immediate and c.book.total == {"碎木": 1}
    c.ledger.checked.assert_called_once()


def test_no_extra_pickup_step_towards_unknown_ground_or_another_trunk():
    a = Tree("A", Point(650, 205), -1, 40.)
    b = Tree("B", Point(657, 223), 1, 40.)
    for trees in ([a], [a, b]):
        g, f = terrain(np.full((OY+320, OX+770, 3), (30, 110, 30), np.uint8),
                       Selection("test", [t.center for t in trees], []))
        if len(trees) == 1:
            _, y = cell(Point(662, 230))
            f[y:, :] = g[y:, :] = 0
        route = Route(trees, {"A"}, heading=1, interval=160, grid=g, floor=f)
        route.last = a
        move = MagicMock()
        assert route.front_pickup(a, a.stand(), move) is None
        move.assert_not_called()


def test_drift_during_front_pickup_leaves_the_return_pending():
    c = fake_controller()
    t = Tree("A", Point(650, 205), 1, 40.)
    g, f = terrain(np.full((OY+320, OX+770, 3), (30, 110, 30), np.uint8), Selection("test", [t.center], []))
    route = Route([t], {"A"}, heading=1, interval=160, grid=g, floor=f)
    c.hud = MagicMock(return_value=scene())
    c.prompt = MagicMock(return_value=False)
    c.ledger = MagicMock()
    c.collect = MagicMock()
    with pytest.raises(RouteBlocked):
        c.check_other_side(t, Point(662, 220), route, lambda steps, goal: Point(664, 248))
    c.ledger.checked.assert_not_called()
    c.collect.assert_not_called()


def test_return_does_not_mark_a_persistent_pickup_prompt_as_checked():
    c = fake_controller()
    t = Tree("A", Point(650, 205), 1, 40.)
    c.hud = MagicMock(return_value=scene())
    c.prompt = MagicMock(return_value=True)
    c.collect = MagicMock(return_value=0)
    c.ledger = MagicMock()
    route = MagicMock()
    route.approach.return_value.at = Point(662, 220)
    move = MagicMock()
    c.check_other_side(t, Point(662, 220), route, move)
    assert c.collect.call_count == 1
    c.ledger.checked.assert_not_called()
    c.ledger.defer.assert_called_once_with(t)
    move.assert_not_called()

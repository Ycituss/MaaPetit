"""离线走位检查。路线只产生动作，模拟器只返回实际落点。"""
import math
import random
from unittest.mock import MagicMock

import numpy as np
import pytest

from obsyc.agent.orchard import OrchardError, Point, Tree, aligned
from obsyc.agent.orchard.map import OX, OY, STEP, Selection, cell, clear_segment, terrain, walkable
from obsyc.agent.orchard.navigation import Route, facing_steps


def landscape(points, blocked=()):
    image = np.full((OY+685, OX+1020, 3), (16, 104, 55), np.uint8)
    return terrain(image, Selection("test", points, list(blocked)))


def test_dark_shadows_do_not_override_water_unknown_or_marked_ground():
    image = np.full((OY+250, OX+370, 3), (16, 104, 55), np.uint8)
    shore, sea, shade, road = [Point(x, 140) for x in (130, 175, 220, 260)]
    for p, color in [(shore, (0, 0, 0)), (sea, (164, 93, 26)), (shade, (6, 16, 0))]:
        x, y = cell(p)
        image[y*6, x*6] = color
    grid, floor = terrain(image, Selection("test", [], [road]))
    for layer in (grid, floor):
        assert walkable(layer, shade)
        assert all(not walkable(layer, p) for p in (shore, sea, road))
        assert not clear_segment(layer, Point(145, 140), Point(190, 140))


def test_shortcut_checks_diagonal_neighbors():
    grid, _ = landscape([])
    a = Point(146, 136)
    b = Point(170, 160)
    x, y = cell(a)
    assert clear_segment(grid, a, b)
    grid[y, x+1] = 0
    assert not clear_segment(grid, a, b)
    assert not clear_segment(grid, b, a)


@pytest.mark.parametrize("heading", [-1, 1])
@pytest.mark.parametrize("side", [-1, 1])
def test_facing_uses_actual_gap_without_diagonal_input(heading, side):
    tree = Tree("T", Point(300, 130), side, 40)
    def turn(gap, approaching=False):
        steps = facing_steps(tree, Point(300-gap*side, 145), heading, 95, approaching=approaching)
        assert all(p.duration_ms <= 95 and not p.forward_ms and not p.dx and not p.dy for p in steps)
        return sum(p.right_ms for p in steps)*heading*side
    assert turn(8) < turn(14, True) < turn(14) < turn(17)
    with pytest.raises(OrchardError, match="站位"):
        turn(-1)


@pytest.mark.parametrize("heading", [-1, 1])
def test_two_full_rows_move_with_rotation_noise_and_skip_attempted(heading):
    # 目标相距 40 像素，站位受树干自身占位限制。
    points = [Point(460 + i, 155 + i * 34) for i in range(10)]
    points += [Point(500 + i, 156 + i * 34) for i in reversed(range(10))]
    trees = [Tree(str(i), p, -1 if i < 10 else 1, 40.) for i, p in enumerate(points)]
    grid, floor = landscape(points)
    route = Route(trees, {"5"}, heading=heading, interval=95, grid=grid, floor=floor)
    at = Point(480, 171)
    rng = random.Random(247)
    commands = []
    def travel(pulses, goal):
        nonlocal at
        commands.append(pulses)
        v = 0j
        for p in pulses:
            assert 0 < p.duration_ms <= 95
            d = min(abs(p.right_ms), abs(p.forward_ms)) * (1 - math.sqrt(.5))
            v += complex(p.right_ms - math.copysign(d, p.right_ms), -p.forward_ms + math.copysign(d, p.forward_ms))
        delta = v / 25 * heading * complex(.94, .06)
        at = Point(at.x + delta.real + rng.uniform(-.6, .6), at.y + delta.imag + rng.uniform(-.6, .6))
        return at
    visited = []
    while route.remaining:
        visit = route.approach(at, travel)
        assert visit.at == at and visit.tree.name not in visited
        visited.append(visit.tree.name)
        at = Point(at.x + visit.tree.side*2, at.y)
    assert set(visited) == {t.name for t in trees} - {"5"}
    assert 18 <= len(commands) < 60
    assert route.history.history
    with pytest.raises(OrchardError, match="没有剩余"):
        route.approach(at, travel)


def test_refuse_stalls_and_wrong_direction():
    tree = Tree("T", Point(200, 150), -1, 40)
    start = Point(212, 134)
    grid, floor = landscape([tree.center])
    for result, expected, calls in [(start, "无进展", 4), (Point(214, 110), "方向", 1)]:
        route = Route([tree], set(), heading=1, interval=120, grid=grid, floor=floor)
        travel = MagicMock(return_value=result)
        with pytest.raises(OrchardError, match=expected):
            route.approach(start, travel)
        assert travel.call_count == calls and list(route.remaining) == ["T"]
        assert not route.history.history


def test_exit_stays_on_approach_side_and_never_unblocks_forbidden_cells():
    first, second = Point(442, 180), Point(442, 215)
    trees = [Tree("A", first, 1, 40), Tree("B", second, 1, 40)]
    for blocked in (True, False):
        grid, floor = landscape([first, second])
        route = Route(trees, set(), heading=1, interval=150, grid=grid, floor=floor)
        initial = route.approach(Point(430, 195), MagicMock())
        assert initial.tree.side == 1
        at = Point(436, 195)
        x, y = cell(at)
        assert not grid[y, x]
        if blocked:
            floor[y, x] = 0
        before = grid.copy()
        travel = MagicMock(side_effect=lambda steps, dest: dest)
        if blocked:
            with pytest.raises(OrchardError, match="离开"):
                route.approach(at, travel)
            travel.assert_not_called()
        else:
            assert route.approach(at, travel).tree.name == "B"
            assert all(p.right_ms < 0 and p.forward_ms == 0 for p in travel.call_args_list[0].args[0])
        assert np.array_equal(grid, before)


def test_reverse_pickup_goes_around_the_trunk_and_preserves_chopping_queue():
    trees = [Tree(f"T{i}", Point(650, 190 + i * 35), 1, 40.) for i in range(3)]
    tile = np.full((OY + 330, OX + 740, 3), (17, 131, 70), np.uint8)
    grid, floor = terrain(tile, Selection("test", [t.center for t in trees], []))
    route = Route(trees, set(), heading=1, interval=160, grid=grid, floor=floor)
    at = trees[1].stand()
    stops = []
    def travel(steps, goal):
        nonlocal at
        assert steps and clear_segment(grid, at, goal)
        at = goal
        stops.append(at)
        return at
    front = route.approach(at, travel)
    before = dict(route.remaining)
    rear = route.approach(at, travel, back_of=front.tree)
    assert rear.tree.center == front.tree.center and rear.tree.side == -front.tree.side
    assert rear.at.x > 650 and route.near_target(rear.tree, rear.at)
    assert not rear.facing and route.remaining == before
    assert len(stops) >= 2 and any(abs(p.y-front.tree.foot().y) >= 8 for p in stops)


def test_return_uses_a_nearby_free_cell_if_the_exact_back_stand_is_blocked():
    t = Tree("A", Point(650, 190), 1, 40.)
    tile = np.full((OY+330, OX+740, 3), (17, 131, 70), np.uint8)
    grid, floor = terrain(tile, Selection("test", [t.center], []))
    back = Point(662, 205)
    x, y = cell(back)
    grid[y, x] = floor[y, x] = 0
    route = Route([t], {"A"}, heading=1, interval=160, grid=grid, floor=floor)
    at = t.stand()
    def travel(steps, goal):
        nonlocal at
        assert clear_segment(grid, at, goal)
        at = goal
        return at
    visit = route.approach(at, travel, back_of=t)
    assert visit.at.x > t.center.x and visit.at.distance(t.foot()) <= 17 and cell(visit.at) != (x, y)
    assert not visit.facing


def test_starts_neighboring_column_at_its_end_instead_of_cutting_across():
    trees = [Tree("A1", Point(1034, 172), -1, 40.),
             Tree("B1", Point(998, 164), -1, 40.), Tree("B2", Point(1001, 196), -1, 40.)]
    tile = np.full((OY+306, OX+1200, 3), (22, 100, 58), np.uint8)
    grid, floor = terrain(tile, Selection("demo", [t.center for t in trees], []))
    route = Route(trees, {"A1"}, heading=1, interval=160, grid=grid, floor=floor)
    route.last = trees[0]
    visit = route.approach(Point(1044, 187), lambda steps, goal: goal)
    assert visit.tree.name == "B1" and list(route.remaining) == ["B2"]


def test_approach_slows_before_a_stand_beside_unknown_terrain():
    tile = np.full((OY+356, OX+840, 3), (21, 147, 65), np.uint8)
    t = Tree("A", Point(650, 210), 1, 40.)
    grid, floor = terrain(tile, Selection("test", [t.center], []))
    x, y = cell(t.stand())
    grid[y+1, x] = floor[y+1, x] = 0
    route = Route([t], set(), heading=1, interval=160, grid=grid, floor=floor)
    at = Point(638, 185)
    goals = []
    def step(_, goal):
        nonlocal at
        goals.append(goal)
        at = Point(goal.x, goal.y + .11 * (goal.y - at.y))
        assert walkable(floor, at)
        return at
    visit = route.approach(at, step)
    assert len(goals) >= 2 and visit.tree == t


def test_first_departure_can_lag_but_never_press_through_a_barrier():
    a = Tree("A", Point(650, 190), 1, 40.)
    b = Tree("B", Point(650, 226), 1, 40.)
    frame = np.full((OY+350, OX+750, 3), (24, 132, 55), np.uint8)
    grid, floor = terrain(frame, Selection("test", [a.center, b.center], []))
    start = Point(644, 205)
    def trial(block=False):
        r = Route([a, b], {a.name}, heading=1, interval=160, grid=grid, floor=floor)
        r.last = a
        def move(steps, goal):
            actions.append(steps)
            if block or len(actions) == 1:
                return start
            return goal
        return r.approach(start, move)
    actions = []
    assert trial().tree.name == b.name
    assert all(s.right_ms < 0 and s.forward_ms == 0 for leg in actions[:2] for s in leg)
    actions.clear()
    with pytest.raises(OrchardError):
        trial(True)
    assert len(actions) == 2
    actions.clear()
    x, y = cell(start)
    floor[y, x] = 0
    with pytest.raises(OrchardError):
        trial(True)
    assert not actions


def test_replans_a_single_measured_overshoot_only_on_clear_ground():
    t = Tree("A", Point(650, 210), 1, 40.)
    image = np.full((OY+332, OX+760, 3), (21, 143, 60), np.uint8)
    grid, floor = terrain(image, Selection("demo", [t.center], []))
    start = Point(638, 205)
    def test_step(end):
        route = Route([t], set(), heading=1, interval=155, grid=grid, floor=floor)
        def travel(steps, goal):
            seen.append(goal)
            return end if len(seen) == 1 else goal
        return route.approach(start, travel)
    seen = []
    assert test_step(Point(638, 242)).tree == t and len(seen) == 2
    for bad in [Point(638, 188), Point(666, 240)]:
        seen.clear()
        with pytest.raises(OrchardError, match="方向"):
            test_step(bad)
        assert len(seen) == 1
    x, y = cell(Point(638, 237))
    grid[y, x] = floor[y, x] = 0
    seen.clear()
    with pytest.raises(OrchardError):
        test_step(Point(638, 242))
    assert len(seen) == 1


def test_braking_tries_shorter_safe_legs_along_a_narrow_passage():
    # 斜线穿过狭窄拐角时，第一次试探的减速点可能落在被挡的邻格边界上。
    t = Tree("B", Point(644, 193), -1, 40.)
    grid = np.ones((285, 400), np.uint8)
    x, y = cell(Point(632, 208))
    grid[y:y+2, x-1] = 0
    grid[y+6, x-1:x+1] = 0
    at = Point(620.15, 250.4)
    r = Route([t], {"B"}, heading=1, interval=160, grid=grid, floor=grid.copy())
    jumps = []
    def move(steps, dest):
        nonlocal at
        assert clear_segment(grid, at, dest)
        jumps.append(at.distance(dest))
        at = dest
        return at
    r.approach(at, move, back_of=t)
    assert len(jumps) > 1 and max(jumps) < 35


def test_departs_on_the_actual_side_if_the_player_ended_past_the_trunk():
    tree = Tree("B", Point(638, 164), -1, 40.)
    other = Tree("N", Point(637, 196), -1, 40.)
    grid, floor = terrain(np.full((OY + 300, OX + 800, 3), (25, 107, 41), np.uint8),
                          Selection("demo", [tree.center, other.center], []))
    start = Point(635.5, 172)
    assert not walkable(grid, start) and walkable(floor, start)
    route = Route([tree, other], {"B"}, heading=1, interval=160, grid=grid, floor=floor)
    route.last = tree
    goals = []
    def move(steps, goal):
        goals.append(goal)
        return goal
    visit = route.approach(start, move)
    assert goals[0].x < start.x and goals[0].y == start.y
    assert visit.tree.name == "N"


def test_only_retrace_to_the_observed_stand_from_an_isolated_dark_tint():
    a = Tree("A", Point(684, 271), -1, 40.)
    b = Tree("B", Point(681, 237), -1, 40.)
    first, after = Point(697.5, 286), Point(701.5, 284.5)
    for color, allowed in [((56, 36, 25), True), ((201, 120, 58), False), ((0, 0, 0), False)]:
        canvas = np.full((OY+366, OX+791, 3), (23, 140, 50), np.uint8)
        x, y = cell(after)
        canvas[y*STEP-2:y*STEP+3, x*STEP-2:x*STEP+3] = color
        grid, floor = terrain(canvas, Selection("test", [a.center, b.center], []))
        assert walkable(grid, first) and not walkable(floor, after)
        before = grid.copy()
        route = Route([a, b], set(), heading=1, interval=160, grid=grid, floor=floor, atlas=canvas)
        goals = []
        def move(_, goal):
            goals.append(goal)
            return goal
        assert route.approach(first, move).tree == a
        if allowed:
            assert route.approach(after, move).tree == b
            assert goals[0] == first
        else:
            with pytest.raises(OrchardError):
                route.approach(after, move)
            assert not goals
        assert np.array_equal(before, grid) and not walkable(floor, after)


def test_reaches_safe_offset_when_both_default_stands_are_blocked():
    tree = Tree("edge", Point(648, 200), 1, 40.)
    grid = np.ones((200, 300), dtype=np.uint8)
    for side in (1, -1):
        x, y = cell(Tree(tree.name, tree.center, side, 40.).stand())
        grid[y, x] = 0
    before = grid.copy()
    route = Route([tree], set(), heading=1, interval=160, grid=grid,
                  floor=grid.copy())
    start = Point(616, 228)
    visit = route.approach(start, lambda steps, goal: goal)
    assert aligned(visit.at, visit.tree, [tree]) and visit.facing
    assert clear_segment(grid, start, visit.at) and walkable(grid, visit.at)
    assert np.array_equal(grid, before)


def test_checks_last_step_to_trunk_before_committing_to_a_stand():
    tree = Tree("edge", Point(650, 200), 1, 40.)
    floor = np.ones((200, 300), dtype=np.uint8)
    x, y = cell(Point(642, 215))
    floor[y, x] = 0
    grid = floor.copy()
    grid[y, x + 1] = 0
    assert not clear_segment(floor, tree.stand(), Point(642, 215))
    route = Route([tree], set(), heading=1, interval=160, grid=grid, floor=floor)
    visit = route.approach(Point(614, 215), lambda steps, goal: goal)
    edge = Point(tree.center.x - visit.tree.side * 8, visit.at.y)
    assert visit.facing and clear_segment(floor, visit.at, edge)
    assert visit.at != tree.stand()


def test_detours_once_around_a_step_hidden_by_a_canopy():
    tree = Tree("step", Point(650, 245), -1, 40.)
    atlas = np.full((OY + 330, OX + 740, 3), (17, 131, 70), np.uint8)
    grid, floor = terrain(atlas, Selection("test", [tree.center], []))
    before = grid.copy()
    route = Route([tree], set(), heading=1, interval=160, grid=grid, floor=floor)
    at = Point(662, 232)
    x, y = cell(at)
    actual = grid.copy()
    actual[y + 1, x - 1:x + 2] = 0
    stops = []
    def travel(steps, goal):
        nonlocal at
        if not clear_segment(actual, at, goal):
            stops.append(goal)
            return at
        at = goal
        return at
    visit = route.approach(at, travel)
    assert len(stops) == 2 and aligned(visit.at, visit.tree, [tree])
    assert visit.facing and not route.remaining
    assert np.array_equal(grid, before) and floor[y + 1, x]


def test_hidden_step_does_not_cause_repeated_detours_or_change_the_source_map():
    tree = Tree("step", Point(650, 245), -1, 40.)
    grid = np.ones((200, 300), np.uint8)
    start = Point(662, 232)
    route = Route([tree], set(), heading=1, interval=160, grid=grid, floor=grid)
    stuck = MagicMock(return_value=start)
    with pytest.raises(OrchardError, match="无进展"):
        route.approach(start, stuck)
    assert stuck.call_count == 4
    assert grid.all() and route.remaining == {tree.name: tree.center}


def test_selection_preserves_spacing_after_subset_and_return():
    first = Tree("A", Point(640, 210), 1, 50.)
    second = Tree("B", Point(640, 246), 1, 32.)
    g, f = landscape([first.center, second.center])
    r = Route([first, second], set(), heading=1, interval=160, grid=g, floor=f)
    visit = r.approach(first.stand(), lambda _, p: p)
    assert visit.tree == first
    nxt = r.approach(visit.at, lambda _, p: p)
    assert nxt.tree.name == second.name and nxt.tree.spacing == second.spacing
    back = r.approach(nxt.at, lambda _, p: p, back_of=second)
    assert back.tree.spacing == second.spacing and not back.facing


def test_visited_neighbour_still_blocks_return_and_single_target_replans():
    from obsyc.agent.orchard.map import next_stop

    a = Tree("A", Point(649, 200), 1, 40.)
    b = Tree("B", Point(673, 200), -1, 40.)
    g, f = landscape([a.center, b.center])
    initial = Point(662, 215)
    assert walkable(g, initial) and initial.distance(b.foot()) < 14
    for allowed in (None, -1):
        tree, path = next_stop(g, initial, {"A": a.center}, trees=[a, b], required_side=allowed)
        assert tree.name == "A" and path
        assert path[-1].distance(b.foot()) > 14
    r = Route([a, b], {"A", "B"}, heading=1, interval=160, grid=g, floor=f)
    travel = MagicMock(side_effect=lambda steps, p: p)
    visit = r.approach(initial, travel, back_of=a)
    assert travel.called and visit.at.distance(b.foot()) > 14 and not visit.facing


def test_exit_retries_subpixel_registration_jitter_once_on_the_same_cell():
    a = Tree("A", Point(1007, 343), 1, 40.)
    b = Tree("B", Point(1005, 308), 1, 40.)
    grid, floor = landscape([a.center, b.center])
    start, still = Point(995.04, 360.38), Point(995.06, 360.43)
    assert cell(start) == cell(still) and not walkable(grid, start)
    route = Route([a, b], {"A"}, heading=1, interval=160, grid=grid, floor=floor)
    route.last = a
    travel = MagicMock(side_effect=[still, Point(989, 360)])
    assert route._depart(start, a, travel) == Point(989, 360)
    assert all(p.right_ms < 0 for args in travel.call_args_list for p in args.args[0])
    for unsafe in (Point(996, 360), Point(995.06, 361), Point(995.06, 366)):
        stop = MagicMock(return_value=unsafe)
        with pytest.raises(OrchardError):
            route._depart(start, a, stop)
        assert stop.call_count == 1


def test_realign_near_rounded_trunk_uses_measured_ground_and_stays_on_same_side():
    tree = Tree("C", Point(965, 229), -1, 40.)
    grid, floor = landscape([tree.center])
    route = Route([tree], set(), heading=1, interval=160, grid=grid, floor=floor)
    visit = route.approach(Point(981.51, 243.38), lambda steps, goal: goal)
    after = Point(976.98, 243.41)
    assert not walkable(grid, after) and walkable(floor, after)
    def travel(steps, goal):
        return after if steps else Point(969.97, 237.39)

    corrected = route.realign(visit, travel)
    assert corrected.at == after and corrected.tree == tree
    assert all(step.right_ms < 0 for step in corrected.facing)


def test_initial_return_uses_the_same_stand_check_as_later_route_updates(monkeypatch):
    t = Tree("return", Point(650, 205), 1, 40.)
    grid, floor = landscape([t.center])
    route = Route([t], {t.name}, heading=1, interval=160, grid=grid, floor=floor)
    # 已到默认背面站位，但该位置不可用，相邻格仍能复查。
    unsuitable = Point(662, 220)
    validate = route._can_recheck
    monkeypatch.setattr(route, "_can_recheck", lambda tree, at: at.distance(unsuitable) > 4 and validate(tree, at))
    targets = []
    def travel(steps, goal):
        targets.append(goal)
        return goal

    visit = route.approach(unsuitable, travel, back_of=t)
    assert not visit.facing and route._can_recheck(visit.tree, visit.at)
    assert targets and unsuitable not in targets

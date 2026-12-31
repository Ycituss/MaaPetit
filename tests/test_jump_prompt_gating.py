from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from obsyc.agent.action.minimap_goto import run_minimap_goto
from obsyc.agent.navigation.island_cache import IslandCacheStore
from obsyc.agent.navigation.map_objects import MapObjectResult
from obsyc.agent.navigation.motion import JumpThrottler, execute_timed_step_jump
from obsyc.agent.navigation.odometry import LkMotionSample, MotionVerdict
from obsyc.agent.navigation.terrain_cost import TERRAIN_FLAT
from obsyc.agent.navigation.weighted_grid import (
    WeightedPath,
    WeightedTraversableGrid,
    WeightedWaypoint,
)


class _RecordingAdapter:
    bindings = {"jump": "space"}

    def __init__(self) -> None:
        self.events: list[tuple[str, object]] = []

    def _down(self, key: object) -> None:
        self.events.append(("down", key))

    def _up(self, key: object) -> None:
        self.events.append(("up", key))

    def release(self) -> None:
        self.events.append(("release", None))


def test_jump_throttler_refuses_space_when_prompt_not_visible() -> None:
    adapter = _RecordingAdapter()
    throttler = JumpThrottler(cooldown_s=0.55, sleep_fn=lambda _s: None)

    assert not throttler.try_jump(adapter, "space", now=1.0, prompt_visible=False)
    assert adapter.events == []

    assert throttler.try_jump(adapter, "space", now=1.1, prompt_visible=True)
    assert adapter.events == [("down", "space"), ("up", "space")]
    # 冷却期内即使亮起也不连按
    assert not throttler.try_jump(adapter, "space", now=1.2, prompt_visible=True)


def test_execute_timed_step_jump_aborts_early_when_blocked_without_prompt() -> None:
    t = [0.0]
    polls = [0]
    dir_events: list[str] = []
    jump_taps: list[float] = []

    def _sleep(dt: float) -> None:
        t[0] += dt

    def _has_prompt() -> bool:
        polls[0] += 1
        return False

    def _tap_jump() -> bool:
        jump_taps.append(t[0])
        return True

    outcome = execute_timed_step_jump(
        press_dir=lambda: dir_events.append("press"),
        release_dir=lambda: dir_events.append("release"),
        tap_jump=_tap_jump,
        has_prompt=_has_prompt,
        max_approach_s=2.8,
        poll_interval_s=0.05,
        sleep_fn=_sleep,
        monotonic_fn=lambda: t[0],
        should_abort_blocked=lambda: polls[0] >= 3,
    )
    assert outcome.jumps_triggered == 0
    assert outcome.aborted_blocked
    assert not outcome.timed_out
    assert jump_taps == []
    assert dir_events == ["press", "release"]
    # 必须在 3 次轮询内早退，远短于 2.8 s 满超时
    assert outcome.elapsed_s < 0.5


def test_minimap_goto_non_chord_stall_never_blind_jumps_without_prompt(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """非固定视角分支即使路线含 jump=True，画面无跳跃键时受阻绝不可盲按 Space。"""
    import obsyc.agent.action.minimap_goto as mg_mod

    cache_root = tmp_path / "cache"
    store = IslandCacheStore(cache_root / "islands")
    island_id = "noghost_jump_nonchord"
    gh, gw, res_px = 16, 16, 32
    pano = np.full((gh * res_px, gw * res_px, 3), (110, 155, 110), dtype=np.uint8)
    grid = WeightedTraversableGrid(
        cost=np.ones((gh, gw), dtype=np.float32),
        jump_mask=np.zeros((gh, gw), dtype=np.uint8),
        terrain_code=np.full((gh, gw), TERRAIN_FLAT, dtype=np.uint8),
        resolution_px=res_px,
        pano_w=gw * res_px,
        pano_h=gh * res_px,
    )
    meta = {
        "island_id": island_id,
        "planet_name": "无盲跳测试星",
        "flat_rectified": True,
        "pano_w": gw * res_px,
        "pano_h": gh * res_px,
        "tile_px": float(res_px),
        "grid_resolution_px": res_px,
        "world_grid": {"gx_min": 320, "gz_min": 128, "width": gw, "height": gh, "meters_per_cell": 0.6},
    }
    store.save_pano(island_id, pano)
    store.save_meta(island_id, meta)
    store.save_grid(island_id, grid)
    store.save_objects(island_id, MapObjectResult())

    start_px = grid.cell_to_world(8, 10)
    jump_px = grid.cell_to_world(8, 9)
    goal_px = grid.cell_to_world(8, 6)
    monkeypatch.setattr(
        mg_mod,
        "_locate_player_anchor",
        lambda *a, **kw: SimpleNamespace(x=start_px[0], y=start_px[1], yaw_deg=0.0, yaw_known=True, confidence=0.95),
    )
    monkeypatch.setattr(mg_mod, "pitch_to_top_down", lambda *a, **kw: None)
    monkeypatch.setattr(mg_mod, "has_jump_prompt", lambda *a, **kw: False)
    monkeypatch.setattr(
        mg_mod,
        "weighted_astar_plan",
        lambda *a, **kw: WeightedPath(
            waypoints=(
                WeightedWaypoint(start_px[0], start_px[1], jump=False),
                WeightedWaypoint(jump_px[0], jump_px[1], jump=True),
                WeightedWaypoint(goal_px[0], goal_px[1], jump=False),
            ),
            total_cost=100.0,
            reachable=True,
        ),
    )
    # 模拟首帧 WALL_STOP、次帧 LOW_TEXTURE，验证两条停滞路径在 prompt_visible=False 下均 0 次盲按 Space。
    verdicts = iter([MotionVerdict.WALL_STOP, MotionVerdict.LOW_TEXTURE, MotionVerdict.WALL_STOP])

    def _fake_observe(self, *_a, **_kw) -> LkMotionSample:
        v = next(verdicts, MotionVerdict.WALL_STOP)
        return LkMotionSample(
            d_right_m=0.0,
            d_fwd_m=0.0,
            v_fwd_mps=0.0,
            v_lat_mps=0.0,
            eta_fwd=0.0,
            eta_lat=0.0,
            observability=0.9,
            inliers=20,
            verdict=v,
        )

    monkeypatch.setattr(mg_mod.SparseLkMotionMonitor, "observe", _fake_observe)

    adapter = _RecordingAdapter()
    fake_frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    class _StopAfterTicksRuntime:
        def __init__(self) -> None:
            self.ticks = 0
            self.stopped = False

        def log(self, _m: str, **_: object) -> None:
            pass

        def sleep(self, _s: float) -> None:
            self.ticks += 1
            if self.ticks >= 4:
                self.stopped = True

        def capture(self) -> np.ndarray:
            return fake_frame

    class _FakeDriver:
        sprint_controller = SimpleNamespace(is_active=lambda _f: False)

        def __init__(self) -> None:
            self.adapter = adapter

        def move(self, _f: float, _s: float) -> None:
            pass

        def turn(self, _dx: int, _dy: int = 0) -> None:
            pass

        def set_sprint(self, _w: bool, **_: object) -> None:
            pass

        def release_all(self) -> None:
            pass

    run_minimap_goto(
        _StopAfterTicksRuntime(),
        island_id=island_id,
        target_x=goal_px[0],
        target_y=goal_px[1],
        standby_sec=0.0,
        cache_root=cache_root / "islands",
        motion_driver=_FakeDriver(),
        fixed_camera=False,
        prefer_navmesh=False,
        precision_final_approach=False,
    )
    assert all(k != "space" for _, k in adapter.events)


def test_minimap_goto_planned_jump_without_prompt_blocks_edge_and_detours(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """固定视角规划跨阶边始终未亮跳跃键且受阻时，应早退、封禁该不可跳边并改走平地绕行到达。"""
    import obsyc.agent.action.minimap_goto as mg_mod

    cache_root = tmp_path / "cache"
    store = IslandCacheStore(cache_root / "islands")
    island_id = "fake_jump_edge_detour"
    gh, gw, res_px = 16, 16, 32
    pano = np.full((gh * res_px, gw * res_px, 3), (110, 155, 110), dtype=np.uint8)
    grid = WeightedTraversableGrid(
        cost=np.ones((gh, gw), dtype=np.float32),
        jump_mask=np.zeros((gh, gw), dtype=np.uint8),
        terrain_code=np.full((gh, gw), TERRAIN_FLAT, dtype=np.uint8),
        resolution_px=res_px,
        pano_w=gw * res_px,
        pano_h=gh * res_px,
    )
    meta = {
        "island_id": island_id,
        "planet_name": "假跳边封禁测试星",
        "flat_rectified": True,
        "pano_w": gw * res_px,
        "pano_h": gh * res_px,
        "tile_px": float(res_px),
        "grid_resolution_px": res_px,
        "world_grid": {"gx_min": 320, "gz_min": 128, "width": gw, "height": gh, "meters_per_cell": 0.6},
    }
    store.save_pano(island_id, pano)
    store.save_meta(island_id, meta)
    store.save_grid(island_id, grid)
    store.save_objects(island_id, MapObjectResult())

    start_px = grid.cell_to_world(8, 10)
    fake_jump_px = grid.cell_to_world(8, 9)
    detour_px = grid.cell_to_world(10, 9)
    goal_px = grid.cell_to_world(10, 7)

    monkeypatch.setattr(
        mg_mod,
        "_locate_player_anchor",
        lambda *a, **kw: SimpleNamespace(x=start_px[0], y=start_px[1], yaw_deg=0.0, yaw_known=True, confidence=0.95),
    )
    monkeypatch.setattr(mg_mod, "pitch_to_top_down", lambda *a, **kw: None)
    monkeypatch.setattr(mg_mod, "has_jump_prompt", lambda *a, **kw: False)

    seen_blocked_edges: list[set[tuple[tuple[int, int], tuple[int, int]]]] = []

    def _fake_astar(_g, _s, _e, *, blocked_edges=None, **_kw) -> WeightedPath:
        bset = set(blocked_edges or ())
        seen_blocked_edges.append(bset)
        if ((8, 10), (8, 9)) not in bset:
            return WeightedPath(
                waypoints=(
                    WeightedWaypoint(start_px[0], start_px[1], jump=False),
                    WeightedWaypoint(fake_jump_px[0], fake_jump_px[1], jump=True),
                    WeightedWaypoint(goal_px[0], goal_px[1], jump=False),
                ),
                total_cost=100.0,
                reachable=True,
            )
        # 该不可跳边被封禁后，重规划改走纯平地绕行路线。
        return WeightedPath(
            waypoints=(
                WeightedWaypoint(start_px[0], start_px[1], jump=False),
                WeightedWaypoint(detour_px[0], detour_px[1], jump=False),
                WeightedWaypoint(goal_px[0], goal_px[1], jump=False),
            ),
            total_cost=140.0,
            reachable=True,
        )

    monkeypatch.setattr(mg_mod, "weighted_astar_plan", _fake_astar)
    # 逼近假跳边期间 SparseLk 报告受阻，但在侧向绕行段放行
    monkeypatch.setattr(
        mg_mod.SparseLkMotionMonitor,
        "observe",
        lambda self, *_a, **_kw: LkMotionSample(
            d_right_m=0.0,
            d_fwd_m=0.0,
            v_fwd_mps=0.0,
            v_lat_mps=0.0,
            eta_fwd=0.0,
            eta_lat=0.0,
            observability=0.9,
            inliers=16,
            verdict=MotionVerdict.WALL_STOP,
        ),
    )
    # 绕行平地直弦顺畅执行，不触发假撞墙
    from obsyc.agent.action.minimap_goto import _ChordExecOutcome

    monkeypatch.setattr(
        mg_mod,
        "_execute_modulated_chord",
        lambda _rt, _drv, *, distance_m, **_kw: _ChordExecOutcome(
            executed_m=distance_m,
            effective_move_s=distance_m / 2.9,
            elapsed_s=distance_m / 2.9,
            stalled=False,
        ),
    )

    adapter = _RecordingAdapter()
    logs: list[str] = []
    fake_frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    class _FakeDriver:
        sprint_controller = SimpleNamespace(is_active=lambda _f: False)

        def __init__(self) -> None:
            self.adapter = adapter

        def move(self, _f: float, _s: float) -> None:
            pass

        def turn(self, _dx: int, _dy: int = 0) -> None:
            pass

        def set_sprint(self, _w: bool, **_: object) -> None:
            pass

        def release_all(self) -> None:
            pass

    class _FakeRuntime:
        stopped = False

        def log(self, msg: str, **_: object) -> None:
            logs.append(msg)

        def sleep(self, _s: float) -> None:
            pass

        def capture(self) -> np.ndarray:
            return fake_frame

    res = run_minimap_goto(
        _FakeRuntime(),
        island_id=island_id,
        target_x=goal_px[0],
        target_y=goal_px[1],
        standby_sec=0.0,
        cache_root=cache_root / "islands",
        motion_driver=_FakeDriver(),
        checkpoint_density="low",
        fixed_camera=True,
        prefer_navmesh=False,
        precision_final_approach=False,
    )
    assert res.succeeded
    assert all(k != "space" for _, k in adapter.events)
    assert any(((8, 10), (8, 9)) in bset for bset in seen_blocked_edges)
    assert any("已封禁不可跳边" in m for m in logs)


def test_execute_timed_step_jump_skips_count_and_settle_when_tap_jump_returns_false() -> None:
    """`tap_jump` 返回 False（未实际发出按键输入）时，绝不可累计跳跃次数或等待落地收招。"""
    t = [0.0]
    sleeps: list[float] = []
    tap_calls = [0]

    def _sleep(dt: float) -> None:
        sleeps.append(dt)
        t[0] += dt

    def _tap_refused() -> bool:
        tap_calls[0] += 1
        return False

    outcome = execute_timed_step_jump(
        press_dir=lambda: None,
        release_dir=lambda: None,
        tap_jump=_tap_refused,
        has_prompt=lambda: True,
        post_space_hold_s=0.20,
        landing_settle_s=0.80,
        max_approach_s=0.15,
        poll_interval_s=0.05,
        sleep_fn=_sleep,
        monotonic_fn=lambda: t[0],
    )
    assert tap_calls[0] >= 1
    assert outcome.jumps_triggered == 0
    assert outcome.triggered_at_s == ()
    assert outcome.timed_out
    assert all(dt < 0.5 for dt in sleeps)

    # 即便动态回调返回 None，也不得视为成功触发跳跃
    from typing import Any

    none_cb: Any = lambda: None
    t2 = [0.0]
    sleeps2: list[float] = []
    outcome_none = execute_timed_step_jump(
        press_dir=lambda: None,
        release_dir=lambda: None,
        tap_jump=none_cb,
        has_prompt=lambda: True,
        post_space_hold_s=0.20,
        landing_settle_s=0.80,
        max_approach_s=0.12,
        poll_interval_s=0.05,
        sleep_fn=lambda dt: (sleeps2.append(dt), t2.__setitem__(0, t2[0] + dt))[0],
        monotonic_fn=lambda: t2[0],
    )
    assert outcome_none.jumps_triggered == 0
    assert outcome_none.timed_out
    assert all(dt < 0.5 for dt in sleeps2)

    # 仅明确返回 True 时计次并等待落地收招
    t3 = [0.0]
    sleeps3: list[float] = []
    outcome_ok = execute_timed_step_jump(
        press_dir=lambda: None,
        release_dir=lambda: None,
        tap_jump=lambda: True,
        has_prompt=lambda: True,
        post_space_hold_s=0.20,
        landing_settle_s=0.80,
        max_approach_s=0.5,
        poll_interval_s=0.05,
        sleep_fn=lambda dt: (sleeps3.append(dt), t3.__setitem__(0, t3[0] + dt))[0],
        monotonic_fn=lambda: t3[0],
    )
    assert outcome_ok.jumps_triggered == 1
    assert not outcome_ok.timed_out
    assert any(abs(dt - 0.80) < 1e-6 for dt in sleeps3)


def test_coastal_route_test_gates_all_jump_branches_on_prompt_visible(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """巡海路径中规划跳点、光流受阻和低纹理停滞分支均须由 `has_jump_prompt` 统一门控。"""
    import obsyc.agent.action.coastal_route_test as crt_mod
    from obsyc.agent.action.coastal_route_test import CoastalPatrolPlan, CoastalWaypoint, run_coastal_route_test

    cache_root = tmp_path / "cache"
    store = IslandCacheStore(cache_root / "islands")
    island_id = "coastal_jump_gate_island"
    gh, gw, res_px = 16, 16, 32
    pano = np.full((gh * res_px, gw * res_px, 3), (110, 155, 110), dtype=np.uint8)
    grid = WeightedTraversableGrid(
        cost=np.ones((gh, gw), dtype=np.float32),
        jump_mask=np.zeros((gh, gw), dtype=np.uint8),
        terrain_code=np.full((gh, gw), TERRAIN_FLAT, dtype=np.uint8),
        resolution_px=res_px,
        pano_w=gw * res_px,
        pano_h=gh * res_px,
    )
    meta = {
        "island_id": island_id,
        "planet_name": "巡海门控测试星",
        "flat_rectified": True,
        "pano_w": gw * res_px,
        "pano_h": gh * res_px,
        "tile_px": float(res_px),
        "grid_resolution_px": res_px,
        "world_grid": {"gx_min": 320, "gz_min": 128, "width": gw, "height": gh, "meters_per_cell": 0.6},
    }
    store.save_pano(island_id, pano)
    store.save_meta(island_id, meta)
    store.save_grid(island_id, grid)
    store.save_objects(island_id, MapObjectResult())

    p0 = grid.cell_to_world(8, 10)
    p1 = grid.cell_to_world(8, 9)
    p2 = grid.cell_to_world(9, 9)
    plan = CoastalPatrolPlan(
        waypoints=(
            CoastalWaypoint(p0[0], p0[1], True, 0.0, 270.0),
            CoastalWaypoint(p1[0], p1[1], True, 90.0, 0.0),
            CoastalWaypoint(p2[0], p2[1], True, 90.0, 0.0),
        ),
        total_length_m=1.2,
        jump_count=3,
        anchor_count=3,
        clockwise=True,
    )
    monkeypatch.setattr(crt_mod, "build_coastal_patrol_plan", lambda *a, **kw: plan)
    monkeypatch.setattr(
        crt_mod,
        "render_coastal_patrol_image",
        lambda _pano_img, _plan, out_path, *_a, **_kw: Path(out_path),
    )
    monkeypatch.setattr(crt_mod, "pitch_to_top_down", lambda *a, **kw: None)
    monkeypatch.setattr(
        crt_mod,
        "_locate_player_anchor",
        lambda *a, **kw: SimpleNamespace(x=p0[0], y=p0[1], yaw_deg=270.0, yaw_known=True, confidence=0.95),
    )

    fake_frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    def _run_case(prompt_flag: bool) -> list[tuple[str, object]]:
        monkeypatch.setattr(crt_mod, "has_jump_prompt", lambda *a, **kw: prompt_flag)
        verdicts = iter([MotionVerdict.WALL_STOP, MotionVerdict.LOW_TEXTURE, MotionVerdict.WALL_SLIDE])
        monkeypatch.setattr(
            crt_mod.SparseLkMotionMonitor,
            "observe",
            lambda self, *_a, **_kw: LkMotionSample(
                d_right_m=0.0,
                d_fwd_m=0.0,
                v_fwd_mps=0.0,
                v_lat_mps=0.0,
                eta_fwd=0.0,
                eta_lat=0.0,
                observability=0.9,
                inliers=16,
                verdict=next(verdicts, MotionVerdict.WALL_STOP),
            ),
        )
        adapter = _RecordingAdapter()

        class _FakeDriver:
            sprint_controller = SimpleNamespace(is_active=lambda _f: False)

            def __init__(self) -> None:
                self.adapter = adapter

            def move(self, _f: float, _s: float) -> None:
                pass

            def turn(self, _dx: int, _dy: int = 0) -> None:
                pass

            def set_sprint(self, _w: bool, **_: object) -> None:
                pass

            def release_all(self) -> None:
                pass

        class _StopRuntime:
            def __init__(self) -> None:
                self.ticks = 0
                self.stopped = False

            def log(self, _m: str, **_: object) -> None:
                pass

            def sleep(self, _s: float) -> None:
                self.ticks += 1
                if self.ticks >= 4:
                    self.stopped = True

            def capture(self) -> np.ndarray:
                return fake_frame

        run_coastal_route_test(
            _StopRuntime(),
            island_id=island_id,
            laps=1,
            export_only=False,
            cache_root=cache_root / "islands",
            motion_driver=_FakeDriver(),
        )
        return adapter.events

    # 画面无跳跃键时，即便规划 wp.jump=True 且光流受阻/低纹理停滞，仍须 0 次按 Space。
    events_no_prompt = _run_case(False)
    assert all(k != "space" for _, k in events_no_prompt)
    # 画面亮起跳跃键时正常触发跳跃。
    events_with_prompt = _run_case(True)
    assert any(ev == ("down", "space") for ev in events_with_prompt)


def test_real_weighted_astar_step_up_down_blocking_and_detour_in_minimap_goto(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """回归（第4轮项2）：保留真实 weighted_astar_plan 输出进入 run_minimap_goto，验证上下台阶语义统一与跳边封禁绕行。"""
    import obsyc.agent.action.minimap_goto as mg_mod
    from obsyc.agent.action.minimap_goto import _ChordExecOutcome, run_minimap_goto
    from obsyc.agent.navigation.island_cache import IslandCacheStore
    from obsyc.agent.navigation.jump_edges import build_grid_terrain
    from obsyc.agent.navigation.map_objects import MapObjectResult
    from obsyc.agent.navigation.terrain_cost import TERRAIN_FLAT
    from obsyc.agent.navigation.weighted_grid import WeightedTraversableGrid, weighted_astar_plan

    cache_root = tmp_path / "cache"
    store = IslandCacheStore(cache_root / "islands")
    island_id = "real_grid_step_island"
    gh, gw, res_px = 14, 18, 32
    pano = np.full((gh * res_px, gw * res_px, 3), (105, 150, 105), dtype=np.uint8)
    grid = WeightedTraversableGrid(
        cost=np.ones((gh, gw), dtype=np.float32),
        jump_mask=np.zeros((gh, gw), dtype=np.uint8),
        terrain_code=np.full((gh, gw), TERRAIN_FLAT, dtype=np.uint8),
        resolution_px=res_px,
        pano_w=gw * res_px,
        pano_h=gh * res_px,
    )
    heights = np.zeros((gh, gw), dtype=np.float32)
    heights[:, 9:] = 0.6  # col 8 (0.0m) <-> col 9 (0.6m) 为真实单层台阶
    walk = np.ones((gh, gw), dtype=bool)
    grid.terrain = build_grid_terrain(heights, walkable=walk, nav_walkable=walk, grid_shape=(gh, gw), cell_meters=0.6)
    meta = {
        "island_id": island_id,
        "planet_name": "真栅格台阶星",
        "flat_rectified": True,
        "pano_w": gw * res_px,
        "pano_h": gh * res_px,
        "tile_px": float(res_px),
        "grid_resolution_px": res_px,
        "world_grid": {"gx_min": 320, "gz_min": 128, "width": gw, "height": gh, "meters_per_cell": 0.6},
    }
    store.save_pano(island_id, pano)
    store.save_meta(island_id, meta)
    store.save_grid(island_id, grid)
    store.save_objects(island_id, MapObjectResult())

    # 1. 验证规范化函数把真实 weighted_astar_plan 的「起跳点标 jump」翻转为「落地点标 jump」（上跳与下跳）
    p_up_raw = weighted_astar_plan(grid, grid.cell_to_world(5, 7), grid.cell_to_world(12, 7), simplify=True)
    p_up_norm = mg_mod._normalize_grid_path_jump_semantics(p_up_raw, grid)
    up_jump_cells = [grid.world_to_cell(w.x, w.y) for w in p_up_norm.waypoints if w.jump]
    assert up_jump_cells == [(9, 7)], f"step-up landing cell must be (9,7), got {up_jump_cells}"

    p_dn_raw = weighted_astar_plan(grid, grid.cell_to_world(12, 7), grid.cell_to_world(5, 7), simplify=True)
    p_dn_norm = mg_mod._normalize_grid_path_jump_semantics(p_dn_raw, grid)
    dn_jump_cells = [grid.world_to_cell(w.x, w.y) for w in p_dn_norm.waypoints if w.jump]
    assert dn_jump_cells == [(8, 7)], f"step-down landing cell must be (8,7), got {dn_jump_cells}"

    # 2. 端到端走真实 weighted_astar_plan 进入 run_minimap_goto：
    #    - 上跳 (5,7) -> (12,7)（第 7 行台阶无跳跃键触发封边，自动改道绕行邻行完成起跳并抵达！）
    #    - 下跳 (12,7) -> (5,7)（正常触发一次跳跃抵达！）
    def _run_grid_scenario(start_cell: tuple[int, int], goal_cell: tuple[int, int], *, block_row7_prompt: bool):
        start_px = grid.cell_to_world(*start_cell)
        goal_px = grid.cell_to_world(*goal_cell)
        clock_t = [0.0]
        cur_xy = [float(start_px[0]), float(start_px[1])]
        jump_attempts: list[tuple[int, int]] = []
        space_presses = [0]

        class _Adapter:
            bindings = {"jump": "space"}

            def _down(self, k: object) -> None:
                if k == "space":
                    space_presses[0] += 1

            def _up(self, _k: object) -> None:
                pass

        class _Drv:
            adapter = _Adapter()
            sprint_controller = SimpleNamespace(is_active=lambda _f: False)

            def move(self, _f: float, _s: float) -> None:
                pass

            def turn(self, _dx: int, _dy: int = 0) -> None:
                pass

            def set_sprint(self, _w: bool, **_: object) -> None:
                pass

            def release_all(self) -> None:
                pass

        fake_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        rt = SimpleNamespace(
            stopped=False,
            log=lambda *a, **kw: None,
            sleep=lambda s: clock_t.__setitem__(0, clock_t[0] + float(s)),
            capture=lambda: fake_frame,
        )

        monkeypatch.setattr(mg_mod, "pitch_to_top_down", lambda *a, **kw: None)
        monkeypatch.setattr(
            mg_mod,
            "_locate_player_anchor",
            lambda *a, **kw: SimpleNamespace(x=cur_xy[0], y=cur_xy[1], yaw_deg=0.0, yaw_known=True, confidence=0.95),
        )
        px_per_m = res_px / 0.6

        def _sim_chord(_rt, _drv, *, rel_yaw_deg: float, distance_m: float, **_kw) -> _ChordExecOutcome:
            rad = float(np.deg2rad(rel_yaw_deg))
            cur_xy[0] += float(np.sin(rad)) * distance_m * px_per_m
            cur_xy[1] += -float(np.cos(rad)) * distance_m * px_per_m
            clock_t[0] += max(0.08, distance_m / 2.95)
            return _ChordExecOutcome(
                executed_m=distance_m, effective_move_s=distance_m / 2.95, elapsed_s=max(0.08, distance_m / 2.95),
                motion_verified=True,
            )

        monkeypatch.setattr(mg_mod, "_execute_modulated_chord", _sim_chord)

        orig_jump = mg_mod._execute_planned_step_jump_phase

        def _wrap_jump(ctx, st, **kw):
            j_wp = st.cur_path.waypoints[kw["lookahead_jump_idx"]]
            j_cell = grid.world_to_cell(j_wp.x, j_wp.y)
            jump_attempts.append(j_cell)
            cur_xy[0], cur_xy[1] = float(ctx.pose.x), float(ctx.pose.y)
            out = orig_jump(ctx, st, **kw)
            cur_xy[0], cur_xy[1] = float(ctx.pose.x), float(ctx.pose.y)
            return out

        monkeypatch.setattr(mg_mod, "_execute_planned_step_jump_phase", _wrap_jump)
        monkeypatch.setattr(
            mg_mod,
            "has_jump_prompt",
            lambda *_a, **_kw: (False if (block_row7_prompt and jump_attempts and jump_attempts[-1][1] == 7) else True),
        )

        res = run_minimap_goto(
            rt,
            island_id=island_id,
            target_x=goal_px[0],
            target_y=goal_px[1],
            standby_sec=0.0,
            cache_root=cache_root / "islands",
            motion_driver=_Drv(),
            checkpoint_density="low",
            fixed_camera=True,
            prefer_navmesh=False,
            precision_final_approach=False,
            clock_fn=lambda: clock_t[0],
        )
        return res, jump_attempts, space_presses[0]

    # 上跳受阻于第 7 行 -> 封禁真实跳边 (8,7)->(9,7) -> 真实 weighted_astar_plan 绕道邻行起跳抵达
    res_up, attempts_up, spaces_up = _run_grid_scenario((5, 7), (12, 7), block_row7_prompt=True)
    assert res_up.succeeded, f"expected detour over unblocked step row, got {res_up}"
    assert attempts_up[0] == (9, 7)
    assert any(c[0] == 9 and c[1] != 7 for c in attempts_up[1:]), f"expected detoured jump row, got {attempts_up}"
    assert spaces_up >= 1

    # 下跳 (12,7) -> (5,7) -> 准确以 (8,7) 为落点完成一次下跳抵达
    res_dn, attempts_dn, spaces_dn = _run_grid_scenario((12, 7), (5, 7), block_row7_prompt=False)
    assert res_dn.succeeded
    assert attempts_dn == [(8, 7)]
    assert spaces_dn == 1


def test_real_non_1to1_16px_world_6px_nav_multi_cell_jump_blocking_and_detour(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """回归（第5轮项1）：默认 16px 世界格 / 6px 导航格下，真实地形跳边跨 2-3 个导航格，失败封边必须完整保留并成功绕行。"""
    import obsyc.agent.action.minimap_goto as mg_mod
    from obsyc.agent.navigation.jump_edges import build_grid_terrain

    world_h, world_w, world_cell_px, nav_res_px = 14, 18, 16, 6
    pano_h, pano_w = world_h * world_cell_px, world_w * world_cell_px  # 224 x 288
    gh, gw = pano_h // nav_res_px, pano_w // nav_res_px  # 37 x 48
    cell_m_nav = 0.6 * (float(nav_res_px) / float(world_cell_px))  # 0.225 m/nav-cell

    # 世界格 x < 9 为平地 0.0m，x >= 9 为高台 +0.6m
    nav_h = np.zeros((world_h, world_w), dtype=np.float32)
    nav_h[:, 9:] = 0.60
    cost = np.ones((gh, gw), dtype=np.float32)
    terrain = build_grid_terrain(
        nav_h,
        walkable=np.ones((gh, gw), dtype=bool),
        grid_shape=(gh, gw),
        cell_meters=cell_m_nav,
    )
    assert terrain is not None and terrain.jumps is not None and terrain.jumps.count > 0
    # 确认在 16/6 尺度下确实存在跨越 >= 2 个导航格的真实地形跳边
    multi_cell_jumps = [
        (u, v)
        for (u, v) in terrain.jumps.edges
        if max(abs((v % gw) - (u % gw)), abs((v // gw) - (u // gw))) >= 2
    ]
    assert multi_cell_jumps, "expected multi-cell jump edges under 16px world / 6px nav resolution"

    grid = WeightedTraversableGrid(
        cost=cost,
        jump_mask=np.zeros((gh, gw), dtype=np.uint8),
        terrain_code=np.full((gh, gw), TERRAIN_FLAT, dtype=np.uint8),
        resolution_px=nav_res_px,
        pano_w=pano_w,
        pano_h=pano_h,
        terrain=terrain,
    )
    cache_root = tmp_path / "cache_16_6"
    store = IslandCacheStore(cache_root / "islands")
    island_id = "non_1to1_step_island"
    store.save_pano(island_id, np.full((pano_h, pano_w, 3), (105, 150, 105), dtype=np.uint8))
    store.save_meta(
        island_id,
        {
            "island_id": island_id,
            "planet_name": "非等比台阶测试星",
            "flat_rectified": True,
            "pano_w": pano_w,
            "pano_h": pano_h,
            "world_cell_px": float(world_cell_px),
            "tile_px": float(world_cell_px),
            "grid_resolution_px": nav_res_px,
            "world_grid": {"gx_min": 320, "gz_min": 128, "width": world_w, "height": world_h, "meters_per_cell": 0.6},
        },
    )
    store.save_grid(island_id, grid)
    store.save_objects(island_id, MapObjectResult())

    start_px = (5.5 * world_cell_px, 7.5 * world_cell_px)
    goal_px = (13.5 * world_cell_px, 7.5 * world_cell_px)
    cur_xy = [float(start_px[0]), float(start_px[1])]
    clock_t = [0.0]
    px_per_m = float(world_cell_px) / 0.6
    failed_first_edge: list[tuple[tuple[int, int], tuple[int, int]]] = []
    attempted_edges: list[tuple[tuple[int, int], tuple[int, int]]] = []

    class _Adapter:
        bindings = {"jump": "space"}

        def _down(self, _k: object) -> None:
            pass

        def _up(self, _k: object) -> None:
            pass

    class _Drv:
        adapter = _Adapter()
        sprint_controller = SimpleNamespace(is_active=lambda _f: False)

        def move(self, _f: float, _s: float) -> None:
            pass

        def turn(self, _dx: int, _dy: int = 0) -> None:
            pass

        def set_sprint(self, _w: bool, **_: object) -> None:
            pass

        def release_all(self) -> None:
            pass

    fake_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    rt = SimpleNamespace(
        stopped=False,
        log=lambda *a, **kw: None,
        sleep=lambda s: clock_t.__setitem__(0, clock_t[0] + max(0.02, float(s))),
        capture=lambda: fake_frame,
    )
    monkeypatch.setattr(mg_mod, "pitch_to_top_down", lambda *a, **kw: None)
    monkeypatch.setattr(
        mg_mod,
        "_locate_player_anchor",
        lambda *a, **kw: SimpleNamespace(x=cur_xy[0], y=cur_xy[1], yaw_deg=0.0, yaw_known=True, confidence=0.95),
    )

    def _sim_chord(_rt, _drv, *, rel_yaw_deg: float, distance_m: float, **_kw) -> mg_mod._ChordExecOutcome:
        rad = float(np.deg2rad(rel_yaw_deg))
        cur_xy[0] += float(np.sin(rad)) * distance_m * px_per_m
        cur_xy[1] += -float(np.cos(rad)) * distance_m * px_per_m
        clock_t[0] += max(0.08, distance_m / 2.95)
        return mg_mod._ChordExecOutcome(
            executed_m=distance_m,
            effective_move_s=distance_m / 2.95,
            elapsed_s=max(0.08, distance_m / 2.95),
            motion_verified=True,
        )

    monkeypatch.setattr(mg_mod, "_execute_modulated_chord", _sim_chord)

    orig_jump = mg_mod._execute_planned_step_jump_phase
    orig_rec = mg_mod._record_blocked_edge

    def _spy_rec(ctx, st, u_px, v_px, **kw):
        out = orig_rec(ctx, st, u_px, v_px, **kw)
        failed_first_edge.append((out[0], out[1]))
        return out

    monkeypatch.setattr(mg_mod, "_record_blocked_edge", _spy_rec)

    def _wrap_jump(ctx, st, **kw):
        wps = st.cur_path.waypoints
        j_idx = kw["lookahead_jump_idx"]
        u_c = grid.world_to_cell(wps[j_idx - 1].x, wps[j_idx - 1].y)
        v_c = grid.world_to_cell(wps[j_idx].x, wps[j_idx].y)
        attempted_edges.append((u_c, v_c))
        cur_xy[0], cur_xy[1] = float(ctx.pose.x), float(ctx.pose.y)
        out = orig_jump(ctx, st, **kw)
        cur_xy[0], cur_xy[1] = float(ctx.pose.x), float(ctx.pose.y)
        return out

    monkeypatch.setattr(mg_mod, "_execute_planned_step_jump_phase", _wrap_jump)
    # 首次尝试的真实多格跳边模拟无跳跃键失败，后续绕行邻行台阶放行
    monkeypatch.setattr(
        mg_mod,
        "has_jump_prompt",
        lambda *_a, **_kw: len(attempted_edges) >= 2 and attempted_edges[-1] != attempted_edges[0],
    )

    res = run_minimap_goto(
        rt,
        island_id=island_id,
        target_x=goal_px[0],
        target_y=goal_px[1],
        standby_sec=0.0,
        cache_root=cache_root / "islands",
        motion_driver=_Drv(),
        checkpoint_density="low",
        fixed_camera=True,
        prefer_navmesh=False,
        precision_final_approach=False,
        clock_fn=lambda: clock_t[0],
    )
    assert res.succeeded, f"expected 16/6 multi-cell jump failure to block full edge and detour, got {res}"
    assert failed_first_edge, "expected failed jump edge to be recorded"
    u0, v0 = failed_first_edge[0]
    assert max(abs(v0[0] - u0[0]), abs(v0[1] - u0[1])) >= 2, f"multi-cell jump edge was truncated: {(u0, v0)}"
    assert (u0, v0) == attempted_edges[0]
    assert len(attempted_edges) >= 2 and attempted_edges[1] != attempted_edges[0]

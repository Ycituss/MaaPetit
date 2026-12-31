from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import obsyc.agent.action.minimap_goto as mg_mod
from obsyc.agent.action.minimap_goto import _ChordExecOutcome, run_minimap_goto
from obsyc.agent.navigation.island_cache import IslandCacheStore
from obsyc.agent.navigation.map_objects import MapObjectResult
from obsyc.agent.navigation.terrain_cost import TERRAIN_FLAT
from obsyc.agent.navigation.weighted_grid import WeightedPath, WeightedTraversableGrid


def _setup_flat_island(tmp_path: Path, island_id: str = "fin_approach_island") -> tuple[Path, WeightedTraversableGrid]:
    cache_root = tmp_path / "cache"
    store = IslandCacheStore(cache_root / "islands")
    gh, gw, res_px = 20, 20, 32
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
        "planet_name": "终点精近测试星",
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
    return cache_root, grid


def _make_driver() -> object:
    class _FakeDriver:
        adapter = SimpleNamespace(bindings={"jump": "space"})
        sprint_controller = SimpleNamespace(is_active=lambda _f: False)

        def move(self, _f: float, _s: float) -> None:
            pass

        def turn(self, _dx: int, _dy: int = 0) -> None:
            pass

        def set_sprint(self, _w: bool, **_: object) -> None:
            pass

        def release_all(self) -> None:
            pass

    return _FakeDriver()


def test_final_approach_handles_stopped_without_false_arrival(tmp_path: Path, monkeypatch) -> None:
    cache_root, grid = _setup_flat_island(tmp_path)
    start_px = grid.cell_to_world(4, 10)
    goal_px = grid.cell_to_world(10, 10)
    near_px = (goal_px[0] - 80.0, goal_px[1])  # 残余 1.5 m

    anchors = iter([
        SimpleNamespace(x=start_px[0], y=start_px[1], yaw_deg=90.0, yaw_known=True, confidence=0.95),
        SimpleNamespace(x=near_px[0], y=near_px[1], yaw_deg=90.0, yaw_known=True, confidence=0.95),
    ])
    monkeypatch.setattr(mg_mod, "_locate_player_anchor", lambda *a, **kw: next(anchors))
    monkeypatch.setattr(mg_mod, "pitch_to_top_down", lambda *a, **kw: None)

    fake_frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    class _Rt:
        stopped = False

        def log(self, _m: str, **_: object) -> None:
            pass

        def sleep(self, _s: float) -> None:
            pass

        def capture(self) -> np.ndarray:
            return fake_frame

    rt = _Rt()
    call_idx = [0]

    def _fake_chord(_rt, _drv, *, distance_m: float, **_kw) -> _ChordExecOutcome:
        call_idx[0] += 1
        if call_idx[0] == 1:
            return _ChordExecOutcome(executed_m=distance_m, effective_move_s=distance_m / 2.9, elapsed_s=1.5)
        rt.stopped = True
        return _ChordExecOutcome(executed_m=0.1, effective_move_s=0.03, elapsed_s=0.1, stopped=True)

    monkeypatch.setattr(mg_mod, "_execute_modulated_chord", _fake_chord)
    res = run_minimap_goto(
        rt,
        island_id="fin_approach_island",
        target_x=goal_px[0],
        target_y=goal_px[1],
        standby_sec=0.0,
        cache_root=cache_root / "islands",
        motion_driver=_make_driver(),
        checkpoint_density="low",
        fixed_camera=True,
        prefer_navmesh=False,
        precision_final_approach=True,
    )
    assert not res.succeeded
    assert res.reached_targets == 0
    assert res.reason == "stopped"


def test_final_approach_handles_retarget_without_marking_old_goal_arrived(tmp_path: Path, monkeypatch) -> None:
    cache_root, grid = _setup_flat_island(tmp_path)
    start_px = grid.cell_to_world(4, 10)
    old_goal_px = grid.cell_to_world(10, 10)
    near_old_px = (old_goal_px[0] - 80.0, old_goal_px[1])
    new_goal_px = grid.cell_to_world(14, 10)

    anchors = iter([
        SimpleNamespace(x=start_px[0], y=start_px[1], yaw_deg=90.0, yaw_known=True, confidence=0.95),
        SimpleNamespace(x=near_old_px[0], y=near_old_px[1], yaw_deg=90.0, yaw_known=True, confidence=0.95),
        SimpleNamespace(x=new_goal_px[0], y=new_goal_px[1], yaw_deg=90.0, yaw_known=True, confidence=0.95),
    ])
    monkeypatch.setattr(mg_mod, "_locate_player_anchor", lambda *a, **kw: next(anchors))
    monkeypatch.setattr(mg_mod, "pitch_to_top_down", lambda *a, **kw: None)

    fake_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    call_idx = [0]

    def _fake_chord(_rt, _drv, *, distance_m: float, **_kw) -> _ChordExecOutcome:
        call_idx[0] += 1
        if call_idx[0] == 2:
            # 末段精近中途收到小地图实时改点
            return _ChordExecOutcome(
                executed_m=0.2,
                effective_move_s=0.07,
                elapsed_s=0.15,
                retarget_cmd={"seq": 99, "island_id": "fin_approach_island", "x": new_goal_px[0], "y": new_goal_px[1]},
            )
        return _ChordExecOutcome(executed_m=distance_m, effective_move_s=distance_m / 2.9, elapsed_s=1.4)

    monkeypatch.setattr(mg_mod, "_execute_modulated_chord", _fake_chord)
    rt = SimpleNamespace(stopped=False, log=lambda *a, **kw: None, sleep=lambda _s: None, capture=lambda: fake_frame)
    res = run_minimap_goto(
        rt,
        island_id="fin_approach_island",
        target_x=old_goal_px[0],
        target_y=old_goal_px[1],
        standby_sec=0.0,
        cache_root=cache_root / "islands",
        motion_driver=_make_driver(),
        checkpoint_density="low",
        fixed_camera=True,
        prefer_navmesh=False,
        precision_final_approach=True,
    )
    assert res.succeeded
    assert res.reached_targets == 1
    assert res.final_xy is not None
    assert abs(res.final_xy[0] - new_goal_px[0]) <= 20.0


def test_final_approach_handles_stall_and_under_execution_without_teleport_or_false_arrival(
    tmp_path: Path,
    monkeypatch,
) -> None:
    cache_root, grid = _setup_flat_island(tmp_path)
    start_px = grid.cell_to_world(4, 10)
    goal_px = grid.cell_to_world(10, 10)
    near_px = (goal_px[0] - 96.0, goal_px[1])  # 残余 1.8 m

    monkeypatch.setattr(mg_mod, "pitch_to_top_down", lambda *a, **kw: None)
    monkeypatch.setattr(mg_mod, "has_jump_prompt", lambda *a, **kw: False)
    fake_frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    # 1. 末段精近受阻：绝不可直接赋 pose=goal_xy 误报抵达
    anchors_stall = iter([
        SimpleNamespace(x=start_px[0], y=start_px[1], yaw_deg=90.0, yaw_known=True, confidence=0.95),
        SimpleNamespace(x=near_px[0], y=near_px[1], yaw_deg=90.0, yaw_known=True, confidence=0.95),
        SimpleNamespace(x=near_px[0], y=near_px[1], yaw_deg=90.0, yaw_known=True, confidence=0.95),
    ])
    monkeypatch.setattr(mg_mod, "_locate_player_anchor", lambda *a, **kw: next(anchors_stall))

    call_n = [0]

    def _chord_stall(_rt, _drv, *, distance_m: float, **_kw) -> _ChordExecOutcome:
        call_n[0] += 1
        if call_n[0] == 1:
            return _ChordExecOutcome(executed_m=distance_m, effective_move_s=distance_m / 2.9, elapsed_s=1.4)
        return _ChordExecOutcome(
            executed_m=0.04,
            effective_move_s=0.014,
            elapsed_s=0.95,
            stalled=True,
            stall_forward_m=0.02,
            wall_hits=2,
            last_frame=fake_frame,
        )

    monkeypatch.setattr(mg_mod, "_execute_modulated_chord", _chord_stall)
    orig_astar = mg_mod.weighted_astar_plan
    plan_calls = [0]

    def _astar_fail_after_first(*a, **kw) -> WeightedPath:
        plan_calls[0] += 1
        if plan_calls[0] == 1:
            return orig_astar(*a, **kw)
        return WeightedPath(waypoints=(), total_cost=float("inf"), reachable=False)

    monkeypatch.setattr(mg_mod, "weighted_astar_plan", _astar_fail_after_first)
    rt1 = SimpleNamespace(stopped=False, log=lambda *a, **kw: None, sleep=lambda _s: None, capture=lambda: fake_frame)
    res_stall = run_minimap_goto(
        rt1,
        island_id="fin_approach_island",
        target_x=goal_px[0],
        target_y=goal_px[1],
        standby_sec=0.0,
        cache_root=cache_root / "islands",
        motion_driver=_make_driver(),
        checkpoint_density="low",
        fixed_camera=True,
        prefer_navmesh=False,
        precision_final_approach=True,
    )
    assert not res_stall.succeeded
    assert res_stall.reached_targets == 0
    assert res_stall.reason == "unreachable"
    assert res_stall.final_xy is not None
    assert abs(res_stall.final_xy[0] - goal_px[0]) > 60.0  # 绝未被强行瞬移到 goal_xy

    # 2. 末段精近执行距离严重不足（未 stall 但仅走了 0.15m / 1.8m），重规划失败后不可误报抵达
    anchors_short = iter([
        SimpleNamespace(x=start_px[0], y=start_px[1], yaw_deg=90.0, yaw_known=True, confidence=0.95),
        SimpleNamespace(x=near_px[0], y=near_px[1], yaw_deg=90.0, yaw_known=True, confidence=0.95),
        SimpleNamespace(x=near_px[0], y=near_px[1], yaw_deg=90.0, yaw_known=True, confidence=0.95),
    ])
    monkeypatch.setattr(mg_mod, "_locate_player_anchor", lambda *a, **kw: next(anchors_short))
    call_n2 = [0]

    def _chord_short(_rt, _drv, *, distance_m: float, **_kw) -> _ChordExecOutcome:
        call_n2[0] += 1
        if call_n2[0] == 1:
            return _ChordExecOutcome(executed_m=distance_m, effective_move_s=distance_m / 2.9, elapsed_s=1.4)
        return _ChordExecOutcome(executed_m=0.15, effective_move_s=0.05, elapsed_s=0.12, stalled=False)

    monkeypatch.setattr(mg_mod, "_execute_modulated_chord", _chord_short)
    plan_calls[0] = 0
    rt2 = SimpleNamespace(stopped=False, log=lambda *a, **kw: None, sleep=lambda _s: None, capture=lambda: fake_frame)
    res_short = run_minimap_goto(
        rt2,
        island_id="fin_approach_island",
        target_x=goal_px[0],
        target_y=goal_px[1],
        standby_sec=0.0,
        cache_root=cache_root / "islands",
        motion_driver=_make_driver(),
        checkpoint_density="low",
        fixed_camera=True,
        prefer_navmesh=False,
        precision_final_approach=True,
    )
    assert not res_short.succeeded
    assert res_short.reached_targets == 0
    assert res_short.reason == "unreachable"
    assert res_short.final_xy is not None
    assert abs(res_short.final_xy[0] - goal_px[0]) > 50.0


def test_final_approach_failed_replan_empty_path_never_reports_arrived(tmp_path: Path, monkeypatch) -> None:
    """末段实测距目标 >4.5 m 触发重规划但返回不可达空路径时，绝不可被主循环空路径分支误判抵达。"""
    cache_root, grid = _setup_flat_island(tmp_path)
    start_px = grid.cell_to_world(4, 10)
    goal_px = grid.cell_to_world(15, 10)  # 距 start 约 6.6 m

    anchors = iter([
        SimpleNamespace(x=start_px[0], y=start_px[1], yaw_deg=90.0, yaw_known=True, confidence=0.95),
        # 末段实测 M 图发现实际还在起点（残余 6.6 m > 4.5 m -> 触发末段重规划）
        SimpleNamespace(x=start_px[0], y=start_px[1], yaw_deg=90.0, yaw_known=True, confidence=0.95),
    ])
    monkeypatch.setattr(mg_mod, "_locate_player_anchor", lambda *a, **kw: next(anchors))
    monkeypatch.setattr(mg_mod, "pitch_to_top_down", lambda *a, **kw: None)

    orig_astar = mg_mod.weighted_astar_plan
    plan_n = [0]

    def _astar_second_unreachable(*a, **kw) -> WeightedPath:
        plan_n[0] += 1
        if plan_n[0] == 1:
            return orig_astar(*a, **kw)
        return WeightedPath(waypoints=(), total_cost=float("inf"), reachable=False)

    monkeypatch.setattr(mg_mod, "weighted_astar_plan", _astar_second_unreachable)
    monkeypatch.setattr(
        mg_mod,
        "_execute_modulated_chord",
        lambda _rt, _drv, *, distance_m, **_kw: _ChordExecOutcome(
            executed_m=distance_m, effective_move_s=distance_m / 2.9, elapsed_s=2.0
        ),
    )

    fake_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    rt = SimpleNamespace(stopped=False, log=lambda *a, **kw: None, sleep=lambda _s: None, capture=lambda: fake_frame)
    res = run_minimap_goto(
        rt,
        island_id="fin_approach_island",
        target_x=goal_px[0],
        target_y=goal_px[1],
        standby_sec=0.0,
        cache_root=cache_root / "islands",
        motion_driver=_make_driver(),
        checkpoint_density="low",
        fixed_camera=True,
        prefer_navmesh=False,
        precision_final_approach=True,
    )
    assert not res.succeeded
    assert res.reached_targets == 0
    assert res.reason == "unreachable"


def test_final_approach_anchor_none_never_reports_arrived_when_far_or_unconfirmed(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """回归：末段精近 _locate_player_anchor 返回 None 时绝不可跳过距离校验直接返回 arrived。"""
    from obsyc.agent.navigation.coordinates import IslandCoordinateMapper
    from obsyc.agent.navigation.game_cache import WorldGrid
    from obsyc.agent.navigation.motion import JumpThrottler
    from obsyc.agent.navigation.motion_kinematics import MotionProfile
    from obsyc.agent.navigation.odometry import OnlineSpeedEstimator, SparseLkMotionMonitor, StallDetector
    from obsyc.agent.navigation.pose_fusion import PoseConfig, PoseEstimator2D
    from obsyc.agent.navigation.models import MapCheckpointDensity

    cache_root, grid = _setup_flat_island(tmp_path)
    start_px = grid.cell_to_world(4, 10)
    goal_px = grid.cell_to_world(10, 10)
    fake_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    rt = SimpleNamespace(stopped=False, log=lambda *a, **kw: None, sleep=lambda _s: None, capture=lambda: fake_frame)

    # 1. 直接复现：当前 (0,0)、目标 (64,0)、容差 8px，且 _locate_player_anchor 返回 None -> 绝不可返回 arrived
    monkeypatch.setattr(mg_mod, "_locate_player_anchor", lambda *a, **kw: None)
    wg = WorldGrid(gx_min=320, gz_min=128, width=20, height=20, meters_per_cell=0.6)
    mapper = IslandCoordinateMapper(world_grid=wg, cell_px=32.0)
    pose = PoseEstimator2D(x=0.0, y=0.0, yaw_deg=90.0, config=PoseConfig(tile_px=32.0))
    ctx = mg_mod._GotoSession(
        runtime=rt,
        driver=_make_driver(),
        store=IslandCacheStore(cache_root / "islands"),
        runtime_base=tmp_path / "rt",
        pub=SimpleNamespace(publish=lambda **_: None),
        cid="fin_approach_island",
        planet_name="终点精近测试星",
        grid=grid,
        nav_graph=None,
        wg=wg,
        eff_wg=wg,
        coord_mapper=mapper,
        pano_cache=None,
        h_rect=None,
        session=SimpleNamespace(),
        self_name="",
        active_trees=[],
        ov_rev=0,
        pw=640,
        ph=640,
        res_px=32,
        cell_m=0.6,
        px_per_m=32.0 / 0.6,
        clearance_map=np.ones((20, 20), dtype=np.float32),
        pose=pose,
        resolved_density=MapCheckpointDensity.LOW,
        fixed_camera=True,
        prefer_navmesh=False,
        standby_sec=0.0,
        anc0_yaw_known=True,
        precision_final_approach=True,
        max_leg_sec=45.0,
        cal={},
    )
    st = mg_mod._GotoLegState(
        active_seq=0,
        tx=64.0,
        ty=0.0,
        cur_path=WeightedPath(waypoints=(), total_cost=0.0, reachable=True),
        goal_xy=(64.0, 0.0),
        wp_idx=0,
        reached_count=0,
        leg_start_t=0.0,
        last_tick_t=0.0,
        last_poll_t=0.0,
        last_progress_log_t=0.0,
        sprint_since=None,
        jumper=JumpThrottler(),
        step_timing=MotionProfile().step_execution_timing(),
        jump_prompt_latched=False,
        stall_det=StallDetector(),
        lk_monitor=SparseLkMotionMonitor(),
        speed_est=OnlineSpeedEstimator(),
        anchor_ref_xy=(0.0, 0.0),
        yaw_vector_calibrated=True,
        last_body_yaw_deg=90.0,
        prev_elev_m=None,
        prev_frame=fake_frame,
        standby_until=None,
    )
    outcome1, _ = mg_mod._run_precision_final_approach(ctx, st, goal_tol_px=8.0)
    assert outcome1.status != "arrived"
    assert outcome1.status in ("replanned", "unconfirmed", "unreachable")
    # 再次失败不得无限重规划，须落入 unconfirmed
    outcome2, _ = mg_mod._run_precision_final_approach(ctx, st, goal_tol_px=8.0)
    assert outcome2.status == "unconfirmed"

    # 2. 端到端：起点定位成功，走到终点进入精近后反复定位失败（始终返回 None）-> 返回 final_reprobe_failed 而非 arrived
    locate_calls = [0]

    def _locate_fail_on_final(*_a, **_kw):
        locate_calls[0] += 1
        if locate_calls[0] == 1:
            return SimpleNamespace(x=start_px[0], y=start_px[1], yaw_deg=90.0, yaw_known=True, confidence=0.95)
        return None

    monkeypatch.setattr(mg_mod, "_locate_player_anchor", _locate_fail_on_final)
    monkeypatch.setattr(mg_mod, "pitch_to_top_down", lambda *a, **kw: None)
    monkeypatch.setattr(
        mg_mod,
        "_execute_modulated_chord",
        lambda _rt, _drv, *, distance_m, **_kw: _ChordExecOutcome(
            executed_m=distance_m, effective_move_s=distance_m / 2.9, elapsed_s=1.4
        ),
    )

    res = run_minimap_goto(
        rt,
        island_id="fin_approach_island",
        target_x=goal_px[0],
        target_y=goal_px[1],
        standby_sec=0.0,
        cache_root=cache_root / "islands",
        motion_driver=_make_driver(),
        checkpoint_density="low",
        fixed_camera=True,
        prefer_navmesh=False,
        precision_final_approach=True,
    )
    assert not res.succeeded
    assert res.reached_targets == 0
    assert res.reason == "final_reprobe_failed"
    assert locate_calls[0] >= 3


def test_waypoints_exhausted_far_from_goal_never_reports_arrived(tmp_path: Path, monkeypatch) -> None:
    """回归：路点索引耗尽（wp_idx >= len(wps)）但当前位姿距目标仍超容差时，绝不可直接判定 arrived。"""
    from obsyc.agent.navigation.weighted_grid import WeightedWaypoint

    cache_root, grid = _setup_flat_island(tmp_path)
    start_px = grid.cell_to_world(4, 10)
    goal_px = grid.cell_to_world(10, 10)

    monkeypatch.setattr(
        mg_mod,
        "_locate_player_anchor",
        lambda *a, **kw: SimpleNamespace(x=start_px[0], y=start_px[1], yaw_deg=90.0, yaw_known=True, confidence=0.95),
    )
    monkeypatch.setattr(mg_mod, "pitch_to_top_down", lambda *a, **kw: None)

    orig_plan = mg_mod._plan_goto_route
    replan_calls = [0]

    def _plan_and_count(ctx, st, gx, gy, tag="路线规划"):
        replan_calls[0] += 1
        return orig_plan(ctx, st, gx, gy, tag)

    monkeypatch.setattr(mg_mod, "_plan_goto_route", _plan_and_count)
    call_idx = [0]

    def _astar_exhaust(*a, **kw) -> WeightedPath:
        call_idx[0] += 1
        if call_idx[0] == 1:
            return WeightedPath(
                waypoints=(
                    WeightedWaypoint(x=start_px[0], y=start_px[1], jump=False),
                    WeightedWaypoint(x=goal_px[0], y=goal_px[1], jump=False),
                ),
                total_cost=6.0,
                reachable=True,
            )
        return WeightedPath(waypoints=(), total_cost=float("inf"), reachable=False)

    monkeypatch.setattr(mg_mod, "weighted_astar_plan", _astar_exhaust)
    # 模拟执行完把 wp_idx 推进到 len(wps) 耗尽，但 pose 仍留在距目标 > 64px 处
    monkeypatch.setattr(
        mg_mod,
        "_execute_fixed_camera_chord_phase",
        lambda _ctx, st, **_kw: (setattr(st, "wp_idx", len(st.cur_path.waypoints)), None)[1],
    )

    fake_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    rt = SimpleNamespace(stopped=False, log=lambda *a, **kw: None, sleep=lambda _s: None, capture=lambda: fake_frame)
    res = run_minimap_goto(
        rt,
        island_id="fin_approach_island",
        target_x=goal_px[0],
        target_y=goal_px[1],
        standby_sec=0.0,
        cache_root=cache_root / "islands",
        motion_driver=_make_driver(),
        checkpoint_density="low",
        fixed_camera=True,
        prefer_navmesh=False,
        precision_final_approach=False,
    )
    assert not res.succeeded
    assert res.reached_targets == 0
    assert res.reason == "unreachable"
    assert replan_calls[0] >= 2


def test_short_chord_under_750ms_still_polls_retarget_without_capture(tmp_path: Path) -> None:
    """回归：短弦（hold_s < 0.75s）虽跳过截屏采样，但必须解耦实时改点轮询并立即中断。"""
    from obsyc.agent.file_io import write_json
    from obsyc.agent.navigation.minimap_bridge import default_minimap_nav_target_path
    from obsyc.agent.navigation.odometry import SparseLkMotionMonitor, StallDetector

    runtime_base = tmp_path / "rt"
    nav_target_path = default_minimap_nav_target_path(runtime_base)
    nav_target_path.parent.mkdir(parents=True, exist_ok=True)
    capture_calls = [0]
    sleep_calls = [0]
    clock_t = [0.0]

    class _ShortRt:
        stopped = False

        def sleep(self, s: float) -> None:
            clock_t[0] += float(s)
            sleep_calls[0] += 1
            if sleep_calls[0] == 2:
                write_json(
                    nav_target_path,
                    {"seq": 42, "island_id": "fin_approach_island", "x": 400.0, "y": 300.0},
                )

        def capture(self) -> np.ndarray:
            capture_calls[0] += 1
            return np.zeros((720, 1280, 3), dtype=np.uint8)

    out = mg_mod._execute_modulated_chord(
        _ShortRt(),
        _make_driver(),
        rel_yaw_deg=0.0,
        distance_m=0.65,  # hold_s ≈ 0.29s < 0.75s
        speed_mps=2.99,
        turn_angle_deg=0.0,
        continuous=False,
        release_on_finish=True,
        lk_monitor=SparseLkMotionMonitor(),
        stall_det=StallDetector(),
        runtime_base=runtime_base,
        active_seq=0,
        cid="fin_approach_island",
        watch_jump_prompt=False,
        clock_fn=lambda: clock_t[0],
    )
    assert out.retarget_cmd is not None
    assert int(out.retarget_cmd["seq"]) == 42
    assert float(out.retarget_cmd["x"]) == 400.0
    assert float(out.retarget_cmd["y"]) == 300.0
    assert capture_calls[0] == 0


def test_executor_waypoint_skip_preserves_safe_corner_and_never_cuts_air_wall(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """回归：A -> B -> C 安全绕过动态空气墙时，即使 A 在 B 的 wp_tol 内也不得跳过 B 造成 A -> C 穿墙。"""
    from obsyc.agent.navigation.air_wall import BarrierKind, DynamicBarrierSegment
    from obsyc.agent.navigation.coordinates import IslandCoordinateMapper
    from obsyc.agent.navigation.game_cache import WorldGrid
    from obsyc.agent.navigation.weighted_grid import WeightedWaypoint

    cache_root, grid = _setup_flat_island(tmp_path)
    wg = WorldGrid(gx_min=320, gz_min=128, width=20, height=20, meters_per_cell=0.6)
    mapper = IslandCoordinateMapper(world_grid=wg, cell_px=32.0)

    # A=(100,320)，安全拐点 B=(100,308)（距 A 仅 12px <= wp_tol=14.4px），目标 C=(180,308)。
    # 动态空气墙放在 (140,318) 附近，使 A->C 直接穿墙而 A->B 和 B->C 均保持无碰撞安全余量！
    pt_a = (100.0, 320.0)
    pt_b = (100.0, 308.0)
    pt_c = (180.0, 308.0)
    a_xz = mapper.cell_to_world_xy(*mapper.pano_to_cell(*pt_a))
    b_xz = mapper.cell_to_world_xy(*mapper.pano_to_cell(*pt_b))
    c_xz = mapper.cell_to_world_xy(*mapper.pano_to_cell(*pt_c))
    wall_xz = mapper.cell_to_world_xy(*mapper.pano_to_cell(140.0, 319.5))
    barrier = DynamicBarrierSegment(
        center_xz=wall_xz,
        normal_xz=(0.0, 1.0),
        tangent_xz=(1.0, 0.0),
        half_width_m=0.14,
        thickness_m=0.06,
        kind=BarrierKind.CONFIRMED_AIR_WALL,
        hits=2,
    )
    assert barrier.intersects_segment(a_xz, c_xz, margin_m=0.08)
    assert not barrier.intersects_segment(a_xz, b_xz, margin_m=0.08)
    assert not barrier.intersects_segment(b_xz, c_xz, margin_m=0.08)

    orig_plan = mg_mod._plan_goto_route

    def _plan_with_barrier(ctx, st, gx, gy, tag="路线规划"):
        if barrier not in st.air_wall_tracker._barriers:
            st.air_wall_tracker._barriers.append(barrier)
        return orig_plan(ctx, st, gx, gy, tag)

    monkeypatch.setattr(mg_mod, "_plan_goto_route", _plan_with_barrier)
    monkeypatch.setattr(
        mg_mod,
        "_locate_player_anchor",
        lambda *a, **kw: SimpleNamespace(x=pt_a[0], y=pt_a[1], yaw_deg=0.0, yaw_known=True, confidence=0.95),
    )
    monkeypatch.setattr(mg_mod, "pitch_to_top_down", lambda *a, **kw: None)
    monkeypatch.setattr(
        mg_mod,
        "weighted_astar_plan",
        lambda *a, **kw: WeightedPath(
            waypoints=(
                WeightedWaypoint(x=pt_a[0], y=pt_a[1], jump=False),
                WeightedWaypoint(x=pt_b[0], y=pt_b[1], jump=False),
                WeightedWaypoint(x=pt_c[0], y=pt_c[1], jump=False),
            ),
            total_cost=4.0,
            reachable=True,
        ),
    )

    executed_segments: list[tuple[float, float]] = []

    def _record_chord(_rt, _drv, *, rel_yaw_deg: float, distance_m: float, **_kw) -> _ChordExecOutcome:
        executed_segments.append((float(rel_yaw_deg), float(distance_m)))
        return _ChordExecOutcome(executed_m=distance_m, effective_move_s=distance_m / 2.9, elapsed_s=0.3)

    monkeypatch.setattr(mg_mod, "_execute_modulated_chord", _record_chord)
    fake_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    rt = SimpleNamespace(stopped=False, log=lambda *a, **kw: None, sleep=lambda _s: None, capture=lambda: fake_frame)
    res = run_minimap_goto(
        rt,
        island_id="fin_approach_island",
        target_x=pt_c[0],
        target_y=pt_c[1],
        standby_sec=0.0,
        cache_root=cache_root / "islands",
        motion_driver=_make_driver(),
        checkpoint_density="low",
        fixed_camera=True,
        prefer_navmesh=False,
        precision_final_approach=False,
    )
    assert res.succeeded
    # 第一段必须朝正北（rel_yaw≈0°）先走到安全拐点 B，再朝正东（rel_yaw≈90°）走到 C，绝不跳过 B 直切 A->C
    assert len(executed_segments) >= 2
    assert abs(executed_segments[0][0]) < 15.0, f"expected first leg north to B, got {executed_segments}"
    assert abs(executed_segments[1][0] - 90.0) < 15.0, f"expected second leg east B->C, got {executed_segments}"


def test_final_approach_direct_chord_blocked_by_air_wall_replans_instead_of_cutting_through(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """回归：终点精近实测位置直连目标穿越动态空气墙时，必须放弃直连微调并改由规划绕行或返回不可达。"""
    from obsyc.agent.navigation.air_wall import BarrierKind, DynamicBarrierSegment
    from obsyc.agent.navigation.coordinates import IslandCoordinateMapper
    from obsyc.agent.navigation.game_cache import WorldGrid
    from obsyc.agent.navigation.weighted_grid import WeightedWaypoint

    cache_root, grid = _setup_flat_island(tmp_path)
    wg = WorldGrid(gx_min=320, gz_min=128, width=20, height=20, meters_per_cell=0.6)
    mapper = IslandCoordinateMapper(world_grid=wg, cell_px=32.0)
    start_px = grid.cell_to_world(4, 10)
    goal_px = grid.cell_to_world(10, 10)
    near_px = (goal_px[0] - 80.0, goal_px[1])  # 距目标 1.5 m，处于精近直连范围（<= 4.5 m）
    mid_xz = mapper.cell_to_world_xy(*mapper.pano_to_cell(goal_px[0] - 40.0, goal_px[1]))
    barrier = DynamicBarrierSegment(
        center_xz=mid_xz,
        normal_xz=(1.0, 0.0),
        tangent_xz=(0.0, 1.0),
        half_width_m=2.0,
        thickness_m=0.5,
        kind=BarrierKind.CONFIRMED_AIR_WALL,
        hits=2,
    )

    captured_states: list[mg_mod._GotoLegState] = []
    orig_plan = mg_mod._plan_goto_route

    def _plan_capture_state(ctx, st, gx, gy, tag="路线规划"):
        captured_states.append(st)
        return orig_plan(ctx, st, gx, gy, tag)

    monkeypatch.setattr(mg_mod, "_plan_goto_route", _plan_capture_state)
    locate_n = [0]

    def _locate_inject_wall_on_final(*_a, **_kw):
        locate_n[0] += 1
        if locate_n[0] == 1:
            return SimpleNamespace(x=start_px[0], y=start_px[1], yaw_deg=90.0, yaw_known=True, confidence=0.95)
        # 进入精近阶段时已有动态空气墙横在 near_px -> goal_px 之间
        captured_states[-1].air_wall_tracker._barriers.append(barrier)
        return SimpleNamespace(x=near_px[0], y=near_px[1], yaw_deg=90.0, yaw_known=True, confidence=0.95)

    monkeypatch.setattr(mg_mod, "_locate_player_anchor", _locate_inject_wall_on_final)
    monkeypatch.setattr(mg_mod, "pitch_to_top_down", lambda *a, **kw: None)

    chord_calls = [0]

    def _chord_counter(_rt, _drv, *, distance_m: float, **_kw) -> _ChordExecOutcome:
        chord_calls[0] += 1
        return _ChordExecOutcome(executed_m=distance_m, effective_move_s=distance_m / 2.9, elapsed_s=1.5)

    monkeypatch.setattr(mg_mod, "_execute_modulated_chord", _chord_counter)

    plan_n = [0]

    def _astar_block_on_replan(*a, **kw) -> WeightedPath:
        plan_n[0] += 1
        if plan_n[0] == 1:
            return WeightedPath(
                waypoints=(
                    WeightedWaypoint(x=start_px[0], y=start_px[1], jump=False),
                    WeightedWaypoint(x=goal_px[0], y=goal_px[1], jump=False),
                ),
                total_cost=6.0,
                reachable=True,
            )
        return WeightedPath(waypoints=(), total_cost=float("inf"), reachable=False)

    monkeypatch.setattr(mg_mod, "weighted_astar_plan", _astar_block_on_replan)
    fake_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    rt = SimpleNamespace(stopped=False, log=lambda *a, **kw: None, sleep=lambda _s: None, capture=lambda: fake_frame)
    res = run_minimap_goto(
        rt,
        island_id="fin_approach_island",
        target_x=goal_px[0],
        target_y=goal_px[1],
        standby_sec=0.0,
        cache_root=cache_root / "islands",
        motion_driver=_make_driver(),
        checkpoint_density="low",
        fixed_camera=True,
        prefer_navmesh=False,
        precision_final_approach=True,
    )
    assert not res.succeeded
    assert res.reached_targets == 0
    assert res.reason == "unreachable"
    # 末段精近必须因直连穿墙而放弃直连发弦（仅初段发弦 1 次，绝不发出穿墙的第 2 次精近弦）
    assert chord_calls[0] == 1
    assert plan_n[0] >= 2


def test_planner_output_into_executor_detours_air_wall_with_zero_barrier_crossings(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """集成回归：真实规划器输出绕墙路径直接进入 run_minimap_goto 执行器，全程零穿墙并成功抵达。"""
    from obsyc.agent.navigation.air_wall import BarrierKind, DynamicBarrierSegment
    from obsyc.agent.navigation.coordinates import IslandCoordinateMapper
    from obsyc.agent.navigation.game_cache import WorldGrid

    cache_root, grid = _setup_flat_island(tmp_path)
    wg = WorldGrid(gx_min=320, gz_min=128, width=20, height=20, meters_per_cell=0.6)
    mapper = IslandCoordinateMapper(world_grid=wg, cell_px=32.0)

    start_px = grid.cell_to_world(4, 10)
    goal_px = grid.cell_to_world(14, 10)
    # 在起点与终点正中间横放一道宽 2.4 m 的确证空气墙（可从南北两侧安全绕行）
    mid_xz = mapper.cell_to_world_xy(*mapper.pano_to_cell(*grid.cell_to_world(9, 10)))
    barrier = DynamicBarrierSegment(
        center_xz=mid_xz,
        normal_xz=(1.0, 0.0),
        tangent_xz=(0.0, 1.0),
        half_width_m=1.2,
        thickness_m=0.5,
        kind=BarrierKind.CONFIRMED_AIR_WALL,
        hits=2,
    )

    orig_plan = mg_mod._plan_goto_route

    def _plan_with_seeded_wall(ctx, st, gx, gy, tag="路线规划"):
        if barrier not in st.air_wall_tracker._barriers:
            st.air_wall_tracker._barriers.append(barrier)
        return orig_plan(ctx, st, gx, gy, tag)

    monkeypatch.setattr(mg_mod, "_plan_goto_route", _plan_with_seeded_wall)
    monkeypatch.setattr(
        mg_mod,
        "_locate_player_anchor",
        lambda *a, **kw: SimpleNamespace(x=start_px[0], y=start_px[1], yaw_deg=0.0, yaw_known=True, confidence=0.95),
    )
    monkeypatch.setattr(mg_mod, "pitch_to_top_down", lambda *a, **kw: None)

    px_per_m = 32.0 / 0.6
    cur_pos = [start_px[0], start_px[1]]
    executed_world_segs: list[tuple[tuple[float, float], tuple[float, float]]] = []

    def _exec_and_trace(_rt, _drv, *, rel_yaw_deg: float, distance_m: float, **_kw) -> _ChordExecOutcome:
        p0_px = (cur_pos[0], cur_pos[1])
        rad = float(np.deg2rad(rel_yaw_deg))
        # yaw_deg=0（正北 -y，正东 +x）
        dx_px = float(np.sin(rad)) * distance_m * px_per_m
        dy_px = -float(np.cos(rad)) * distance_m * px_per_m
        p1_px = (p0_px[0] + dx_px, p0_px[1] + dy_px)
        cur_pos[0], cur_pos[1] = p1_px
        a_xz = mapper.cell_to_world_xy(*mapper.pano_to_cell(*p0_px))
        b_xz = mapper.cell_to_world_xy(*mapper.pano_to_cell(*p1_px))
        executed_world_segs.append((a_xz, b_xz))
        return _ChordExecOutcome(executed_m=distance_m, effective_move_s=distance_m / 2.9, elapsed_s=0.4)

    monkeypatch.setattr(mg_mod, "_execute_modulated_chord", _exec_and_trace)
    fake_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    rt = SimpleNamespace(stopped=False, log=lambda *a, **kw: None, sleep=lambda _s: None, capture=lambda: fake_frame)
    res = run_minimap_goto(
        rt,
        island_id="fin_approach_island",
        target_x=goal_px[0],
        target_y=goal_px[1],
        standby_sec=0.0,
        cache_root=cache_root / "islands",
        motion_driver=_make_driver(),
        checkpoint_density="low",
        fixed_camera=True,
        prefer_navmesh=False,
        precision_final_approach=False,
    )
    assert res.succeeded
    assert res.reached_targets == 1
    assert len(executed_world_segs) >= 2
    for a_xz, b_xz in executed_world_segs:
        assert not barrier.intersects_segment(a_xz, b_xz, margin_m=0.0), (
            f"executor chord {a_xz} -> {b_xz} cut through dynamic air wall"
        )


def test_real_chord_static_scene_never_reports_false_arrival_in_final_approach(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """回归（项 1）：保留真实 _execute_modulated_chord，角色实际未移动（有纹理静止或低纹理静止）绝不得凭计时推算误报抵达。"""
    cache_root, grid = _setup_flat_island(tmp_path)
    start_px = grid.cell_to_world(4, 10)
    goal_px = grid.cell_to_world(10, 10)
    near_px = (goal_px[0] - 64.0, goal_px[1])  # 实测距目标 1.2 m（短弦 < 0.75 s！）

    import cv2

    rng = np.random.default_rng(101)
    coarse = rng.integers(50, 210, size=(36, 64, 3), dtype=np.uint8)
    static_textured = cv2.resize(coarse, (1280, 720), interpolation=cv2.INTER_CUBIC)
    for _ in range(180):
        cx = int(rng.integers(20, 1260))
        cy = int(rng.integers(20, 700))
        rad = int(rng.integers(6, 16))
        col = tuple(int(c) for c in rng.integers(30, 240, size=3))
        cv2.circle(static_textured, (cx, cy), rad, col, -1)
    static_blank = np.full((720, 1280, 3), 180, dtype=np.uint8)
    orig_astar = mg_mod.weighted_astar_plan

    for label, frame_img in (("textured_static", static_textured), ("low_texture_static", static_blank)):
        clock_t = [0.0]
        locate_n = [0]

        def _locate_stuck(*_a, **_kw):
            locate_n[0] += 1
            if locate_n[0] == 1:
                return SimpleNamespace(x=start_px[0], y=start_px[1], yaw_deg=90.0, yaw_known=True, confidence=0.95)
            # 角色始终卡在 near_px 未向 goal_px 移动
            return SimpleNamespace(x=near_px[0], y=near_px[1], yaw_deg=90.0, yaw_known=True, confidence=0.95)

        monkeypatch.setattr(mg_mod, "_locate_player_anchor", _locate_stuck)
        monkeypatch.setattr(mg_mod, "pitch_to_top_down", lambda *a, **kw: None)
        monkeypatch.setattr(mg_mod, "has_jump_prompt", lambda *a, **kw: False)

        plan_n = [0]

        def _astar_replan_unreachable(*a, **kw) -> WeightedPath:
            plan_n[0] += 1
            if plan_n[0] == 1:
                return orig_astar(*a, **kw)
            return WeightedPath(waypoints=(), total_cost=float("inf"), reachable=False)

        monkeypatch.setattr(mg_mod, "weighted_astar_plan", _astar_replan_unreachable)

        class _StuckRt:
            stopped = False

            def log(self, _m: str, **_: object) -> None:
                pass

            def sleep(self, s: float) -> None:
                clock_t[0] += float(s)

            def capture(self) -> np.ndarray:
                # 初段按真实前向光流速率平稳滚动到达终点附近；一旦进入精近阶段（locate_n >= 2）角色完全卡死、画面静止！
                if locate_n[0] <= 1:
                    shift = int(round(clock_t[0] * 1.6 * 65.0))
                    return np.roll(static_textured, shift, axis=0)
                return frame_img

        res = run_minimap_goto(
            _StuckRt(),
            island_id="fin_approach_island",
            target_x=goal_px[0],
            target_y=goal_px[1],
            standby_sec=0.0,
            cache_root=cache_root / "islands",
            motion_driver=_make_driver(),
            checkpoint_density="low",
            fixed_camera=True,
            prefer_navmesh=False,
            precision_final_approach=True,
            clock_fn=lambda: clock_t[0],
        )
        assert not res.succeeded, f"{label}: static character must never report arrived"
        assert res.reached_targets == 0
        assert res.reason in ("unreachable", "air_wall_unreachable", "final_reprobe_failed")


def test_chord_pause_clock_excludes_foreground_pause_wall_time(tmp_path: Path) -> None:
    """回归（项 3）：使用有效任务时钟计时，前台暂停跳过墙钟时不计入有效移动时长，绝不高估位移。"""
    from obsyc.agent.navigation.odometry import SparseLkMotionMonitor, StallDetector

    runtime_base = tmp_path / "rt"
    runtime_base.mkdir(parents=True, exist_ok=True)
    active_clock = [0.0]
    wall_clock = [0.0]
    sleep_steps: list[float] = []
    rng = np.random.default_rng(77)
    base_tex = rng.integers(35, 220, size=(720, 1280, 3), dtype=np.uint8)

    class _PauseRt:
        stopped = False

        def sleep(self, s: float) -> None:
            dt = float(s)
            sleep_steps.append(dt)
            if len(sleep_steps) == 3:
                # 模拟第 3 拍发生 15 秒前台暂停（墙钟跳走 15s，有效任务时钟仅推进 dt）
                wall_clock[0] += 15.0 + dt
                active_clock[0] += dt
            else:
                wall_clock[0] += dt
                active_clock[0] += dt

        def capture(self) -> np.ndarray:
            shift = int(round(active_clock[0] * 180.0))
            return np.roll(base_tex, shift, axis=0)

    out = mg_mod._execute_modulated_chord(
        _PauseRt(),
        _make_driver(),
        rel_yaw_deg=0.0,
        distance_m=1.2,
        speed_mps=3.0,
        turn_angle_deg=0.0,
        continuous=False,
        release_on_finish=True,
        lk_monitor=SparseLkMotionMonitor(),
        stall_det=StallDetector(),
        runtime_base=runtime_base,
        active_seq=0,
        cid="fin_approach_island",
        watch_jump_prompt=False,
        clock_fn=lambda: active_clock[0],
        initial_frame=base_tex,
    )
    assert wall_clock[0] > 15.0
    assert 0.44 <= out.elapsed_s <= 0.56
    assert abs(out.executed_m - 1.2) < 0.05
    assert out.motion_verified
    assert len(sleep_steps) >= 10


def test_jump_lookahead_and_post_jump_skip_respect_corner_and_dynamic_barriers(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """回归（项 2）：非共线起跳前瞻不得绕过规划起跳点，落地后跳点同样受跳跃保护与动态空气墙约束。"""
    from obsyc.agent.navigation.air_wall import BarrierKind, DynamicBarrierSegment
    from obsyc.agent.navigation.coordinates import IslandCoordinateMapper
    from obsyc.agent.navigation.game_cache import WorldGrid
    from obsyc.agent.navigation.motion import JumpThrottler
    from obsyc.agent.navigation.motion_kinematics import MotionProfile
    from obsyc.agent.navigation.models import MapCheckpointDensity
    from obsyc.agent.navigation.odometry import OnlineSpeedEstimator, SparseLkMotionMonitor, StallDetector
    from obsyc.agent.navigation.pose_fusion import PoseConfig, PoseEstimator2D
    from obsyc.agent.navigation.weighted_grid import WeightedWaypoint

    cache_root, grid = _setup_flat_island(tmp_path)
    wg = WorldGrid(gx_min=320, gz_min=128, width=20, height=20, meters_per_cell=0.6)
    mapper = IslandCoordinateMapper(world_grid=wg, cell_px=32.0)

    # 1. L 型非共线起跳：A(100,100) -> B(100,136, 起跳拐点) -> C(136,136, 落点 jump=True) -> D(200,136)
    pt_a = (100.0, 100.0)
    pt_b = (100.0, 136.0)
    pt_c = (136.0, 136.0)
    pt_d = (200.0, 136.0)
    clock_t = [0.0]

    monkeypatch.setattr(
        mg_mod,
        "_locate_player_anchor",
        lambda *a, **kw: SimpleNamespace(x=pt_a[0], y=pt_a[1], yaw_deg=0.0, yaw_known=True, confidence=0.95),
    )
    monkeypatch.setattr(mg_mod, "pitch_to_top_down", lambda *a, **kw: None)
    monkeypatch.setattr(mg_mod, "has_jump_prompt", lambda *a, **kw: True)
    monkeypatch.setattr(
        mg_mod,
        "weighted_astar_plan",
        lambda *a, **kw: WeightedPath(
            waypoints=(
                WeightedWaypoint(*pt_a, jump=False),
                WeightedWaypoint(*pt_b, jump=False),
                WeightedWaypoint(*pt_c, jump=True),
                WeightedWaypoint(*pt_d, jump=False),
            ),
            total_cost=5.0,
            reachable=True,
        ),
    )

    events: list[tuple[str, float]] = []
    orig_jump_phase = mg_mod._execute_planned_step_jump_phase

    def _trace_chord(_rt, _drv, *, rel_yaw_deg: float, distance_m: float, **_kw) -> _ChordExecOutcome:
        events.append(("chord", float(rel_yaw_deg)))
        return _ChordExecOutcome(
            executed_m=distance_m,
            effective_move_s=distance_m / 2.9,
            elapsed_s=0.3,
            motion_verified=True,
        )

    def _trace_jump(ctx, st, **kw):
        events.append(("jump", float(ctx.pose.y)))
        return orig_jump_phase(ctx, st, **kw)

    monkeypatch.setattr(mg_mod, "_execute_modulated_chord", _trace_chord)
    monkeypatch.setattr(mg_mod, "_execute_planned_step_jump_phase", _trace_jump)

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
        sleep=lambda s: clock_t.__setitem__(0, clock_t[0] + float(s)),
        capture=lambda: fake_frame,
    )
    res = run_minimap_goto(
        rt,
        island_id="fin_approach_island",
        target_x=pt_d[0],
        target_y=pt_d[1],
        standby_sec=0.0,
        cache_root=cache_root / "islands",
        motion_driver=_Drv(),
        checkpoint_density="low",
        fixed_camera=True,
        prefer_navmesh=False,
        precision_final_approach=False,
        clock_fn=lambda: clock_t[0],
    )
    assert res.succeeded
    assert len(events) >= 2
    assert events[0][0] == "chord" and abs(abs(events[0][1]) - 180.0) < 15.0, f"expected chord to takeoff B first, got {events}"
    assert events[1][0] == "jump" and events[1][1] >= 120.0, f"expected jump only after reaching takeoff B, got {events}"

    # 2. 落地后复用 _advance_safe_waypoints：8px 内的后续跳跃点或穿墙后继路点均不得被误跳过
    pose = PoseEstimator2D(x=136.0, y=136.0, yaw_deg=0.0, config=PoseConfig(tile_px=32.0))
    ctx = mg_mod._GotoSession(
        runtime=rt,
        driver=_Drv(),
        store=IslandCacheStore(cache_root / "islands"),
        runtime_base=tmp_path / "rt",
        pub=SimpleNamespace(publish=lambda **_: None),
        cid="fin_approach_island",
        planet_name="测试星",
        grid=grid,
        nav_graph=None,
        wg=wg,
        eff_wg=wg,
        coord_mapper=mapper,
        pano_cache=None,
        h_rect=None,
        session=SimpleNamespace(),
        self_name="",
        active_trees=[],
        ov_rev=0,
        pw=640,
        ph=640,
        res_px=32,
        cell_m=0.6,
        px_per_m=32.0 / 0.6,
        clearance_map=np.ones((20, 20), dtype=np.float32),
        pose=pose,
        resolved_density=MapCheckpointDensity.LOW,
        fixed_camera=True,
        prefer_navmesh=False,
        standby_sec=0.0,
        anc0_yaw_known=True,
        precision_final_approach=False,
        max_leg_sec=45.0,
        cal={},
        clock_fn=lambda: clock_t[0],
    )
    wall_xz = mapper.cell_to_world_xy(*mapper.pano_to_cell(165.0, 136.0))
    wall = DynamicBarrierSegment(
        center_xz=wall_xz,
        normal_xz=(1.0, 0.0),
        tangent_xz=(0.0, 1.0),
        half_width_m=0.5,
        thickness_m=0.3,
        kind=BarrierKind.CONFIRMED_AIR_WALL,
        hits=2,
    )
    st = mg_mod._GotoLegState(
        active_seq=0,
        tx=200.0,
        ty=136.0,
        cur_path=WeightedPath(
            waypoints=(
                WeightedWaypoint(136.0, 136.0, jump=True),
                WeightedWaypoint(139.0, 136.0, jump=False),  # 距落点 3px <= 8px
                WeightedWaypoint(195.0, 136.0, jump=False),  # 穿墙后继点
            ),
            total_cost=2.0,
            reachable=True,
        ),
        goal_xy=(195.0, 136.0),
        wp_idx=1,
        reached_count=0,
        leg_start_t=0.0,
        last_tick_t=0.0,
        last_poll_t=0.0,
        last_progress_log_t=0.0,
        sprint_since=None,
        jumper=JumpThrottler(),
        step_timing=MotionProfile().step_execution_timing(),
        jump_prompt_latched=False,
        stall_det=StallDetector(),
        lk_monitor=SparseLkMotionMonitor(),
        speed_est=OnlineSpeedEstimator(),
        anchor_ref_xy=(136.0, 136.0),
        yaw_vector_calibrated=True,
        last_body_yaw_deg=90.0,
        prev_elev_m=None,
        prev_frame=fake_frame,
        standby_until=None,
    )
    st.air_wall_tracker._barriers.append(wall)
    blocked = mg_mod._advance_safe_waypoints(ctx, st, tol_px=8.0, ref_xy=(136.0, 136.0))
    assert blocked is True
    assert st.wp_idx == 1


def test_production_combo_navmesh_real_chord_and_precision_final_approach(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """生产组合端到端回归（项 7）：同时保持 prefer_navmesh=True、precision_final_approach=True 与真实 _execute_modulated_chord。

    验证两条闭环场景：
    1) 真实 3D NavMesh 多边形图绕过动态空气墙 -> 真实弦调制器驱动物理位移与光流 -> 末段精近收敛至目标 <= 0.25m 且零穿墙；
    2) 物理封堵导致角色近目标静止 -> 真实光流与精近核验绝不凭计时推算误报抵达。
    """
    import cv2

    from obsyc.agent.navigation.air_wall import BarrierKind, DynamicBarrierSegment
    from obsyc.agent.navigation.coordinates import IslandCoordinateMapper
    from obsyc.agent.navigation.game_cache import NavPolygon, WorldGrid
    from obsyc.agent.navigation.motion_kinematics import DeadReckoningKinematics, MotionProfile
    from obsyc.agent.navigation.navmesh_planner import NavMeshGraph

    cache_root, grid = _setup_flat_island(tmp_path, island_id="prod_combo_island")
    wg = WorldGrid(gx_min=320, gz_min=128, width=20, height=20, meters_per_cell=0.6)
    mapper = IslandCoordinateMapper(world_grid=wg, cell_px=32.0)
    px_per_m = 32.0 / 0.6

    # 用真实世界坐标构造多边形覆盖整座 20x20 格平地（带跨 tile 共享边，完整走真实 3D NavMesh A* + SSFA 漏斗）
    wx0, wz0 = mapper.cell_to_world_xy(1.0, 19.0)
    wx1, wz1 = mapper.cell_to_world_xy(19.0, 1.0)
    w_min_x, w_max_x = min(wx0, wx1), max(wx0, wx1)
    w_min_z, w_max_z = min(wz0, wz1), max(wz0, wz1)
    w_mid_x = 0.5 * (w_min_x + w_max_x)
    w_mid_z = 0.5 * (w_min_z + w_max_z)

    def _rect_poly(x0: float, z0: float, x1: float, z1: float) -> NavPolygon:
        return NavPolygon(((x0, 0.0, z0), (x1, 0.0, z0), (x1, 0.0, z1), (x0, 0.0, z1)), flags=1)

    nav_graph = NavMeshGraph.from_polygons(
        [
            _rect_poly(w_min_x, w_min_z, w_mid_x, w_max_z),
            _rect_poly(w_mid_x, w_min_z, w_max_x, w_mid_z),
            _rect_poly(w_mid_x, w_mid_z, w_max_x, w_max_z),
        ],
        allow_step_portals=False,
    )
    assert nav_graph.polygon_count == 3
    assert nav_graph.walk_portal_count >= 4

    # 生成无周期平滑地面纹理，与真实 SparseLkMotionMonitor 金字塔光流尺度严格匹配
    rng = np.random.default_rng(202612)
    coarse = rng.integers(45, 215, size=(36, 64, 3), dtype=np.uint8)
    base_tex = cv2.resize(coarse, (1280, 720), interpolation=cv2.INTER_CUBIC)
    for _ in range(220):
        cx = int(rng.integers(16, 1264))
        cy = int(rng.integers(16, 704))
        rad = int(rng.integers(7, 18))
        col = tuple(int(c) for c in rng.integers(25, 240, size=3))
        cv2.circle(base_tex, (cx, cy), rad, col, -1)

    start_px = grid.cell_to_world(4, 10)
    goal_px = grid.cell_to_world(14, 10)
    wall_xz = mapper.cell_to_world_xy(*mapper.pano_to_cell(*grid.cell_to_world(9, 10)))
    detour_barrier = DynamicBarrierSegment(
        center_xz=wall_xz,
        normal_xz=(1.0, 0.0),
        tangent_xz=(0.0, 1.0),
        half_width_m=1.1,
        thickness_m=0.35,
        kind=BarrierKind.CONFIRMED_AIR_WALL,
        hits=2,
    )

    orig_plan_nav = mg_mod.plan_navmesh_path
    orig_plan_astar = mg_mod.weighted_astar_plan
    orig_plan_route = mg_mod._plan_goto_route
    orig_final_approach = mg_mod._run_precision_final_approach

    def _run_sim(
        *,
        physical_walls: list[DynamicBarrierSegment],
        seeded_barriers: list[DynamicBarrierSegment],
    ):
        clock_t = [0.0]
        pos_px = [float(start_px[0]), float(start_px[1])]
        cmd = [0.0, 0.0]
        moving = [False]
        body_yaw = [0.0]
        turn_loss_rem = [0.0]
        traj_world: list[tuple[tuple[float, float], tuple[float, float]]] = []
        navmesh_plan_calls = [0]
        astar_plan_calls = [0]
        final_approach_calls = [0]

        def _counting_plan_nav(*a, **kw):
            navmesh_plan_calls[0] += 1
            return orig_plan_nav(*a, **kw)

        def _counting_plan_astar(*a, **kw):
            astar_plan_calls[0] += 1
            return orig_plan_astar(*a, **kw)

        def _counting_final_approach(*a, **kw):
            final_approach_calls[0] += 1
            return orig_final_approach(*a, **kw)

        monkeypatch.setattr(mg_mod, "plan_navmesh_path", _counting_plan_nav)
        monkeypatch.setattr(mg_mod, "weighted_astar_plan", _counting_plan_astar)
        monkeypatch.setattr(mg_mod, "_run_precision_final_approach", _counting_final_approach)
        monkeypatch.setattr(mg_mod, "_try_load_navmesh_graph", lambda *_a, **_kw: nav_graph)
        monkeypatch.setattr(mg_mod, "pitch_to_top_down", lambda *_a, **_kw: None)
        monkeypatch.setattr(mg_mod, "has_jump_prompt", lambda *_a, **_kw: False)

        def _seed_route(ctx, st, gx, gy, tag="路线规划"):
            for b in seeded_barriers:
                if b not in st.air_wall_tracker._barriers:
                    st.air_wall_tracker._barriers.append(b)
            return orig_plan_route(ctx, st, gx, gy, tag)

        monkeypatch.setattr(mg_mod, "_plan_goto_route", _seed_route)
        monkeypatch.setattr(
            mg_mod,
            "_locate_player_anchor",
            lambda *_a, **_kw: SimpleNamespace(
                x=pos_px[0], y=pos_px[1], yaw_deg=0.0, yaw_known=True, confidence=0.96
            ),
        )

        class _PhysDriver:
            adapter = SimpleNamespace(bindings={"jump": "space"})
            sprint_controller = SimpleNamespace(is_active=lambda _f: False)

            def move(self, fwd: float, right: float) -> None:
                f_v, r_v = float(fwd), float(right)
                if not moving[0] and (abs(f_v) > 1e-6 or abs(r_v) > 1e-6):
                    # 复现真实客户端静止起步与原地转向延迟（与 DeadReckoningKinematics 同源物理模型）
                    cmd_brg = float(np.degrees(np.arctan2(r_v, f_v))) % 360.0
                    d_ang = ((cmd_brg - body_yaw[0] + 180.0) % 360.0) - 180.0
                    turn_loss_rem[0] = DeadReckoningKinematics.cn_turn_loss_seconds(d_ang, continuous=False)
                    body_yaw[0] = cmd_brg
                    moving[0] = True
                cmd[0] = f_v
                cmd[1] = r_v

            def turn(self, _dx: int, _dy: int = 0) -> None:
                pass

            def set_sprint(self, _w: bool, **_: object) -> None:
                pass

            def release_all(self) -> None:
                cmd[0] = 0.0
                cmd[1] = 0.0
                moving[0] = False
                turn_loss_rem[0] = 0.0

        class _PhysRt:
            stopped = False

            def log(self, _m: str, **_: object) -> None:
                pass

            def sleep(self, s: float) -> None:
                dt = float(s)
                clock_t[0] += dt
                fwd, right = cmd[0], cmd[1]
                mag = float(np.hypot(fwd, right))
                if mag > 1e-6 and dt > 0.0:
                    eff_dt = dt
                    if turn_loss_rem[0] > 0.0:
                        used = min(turn_loss_rem[0], eff_dt)
                        turn_loss_rem[0] -= used
                        eff_dt -= used
                    if eff_dt <= 0.0:
                        return
                    ux, uy = right / mag, -fwd / mag  # 北向固定镜头：fwd -> -y, right -> +x
                    step_m = MotionProfile.WALK_MPS_DEFAULT * eff_dt
                    nx = pos_px[0] + ux * step_m * px_per_m
                    ny = pos_px[1] + uy * step_m * px_per_m
                    a_xz = mapper.cell_to_world_xy(*mapper.pano_to_cell(pos_px[0], pos_px[1]))
                    b_xz = mapper.cell_to_world_xy(*mapper.pano_to_cell(nx, ny))
                    if not any(w.intersects_segment(a_xz, b_xz, margin_m=0.02) for w in physical_walls):
                        pos_px[0], pos_px[1] = nx, ny
                        traj_world.append((a_xz, b_xz))

            def capture(self) -> np.ndarray:
                dx_m = (pos_px[0] - start_px[0]) / px_per_m
                dz_m = -(pos_px[1] - start_px[1]) / px_per_m
                sx = -int(round(dx_m * 95.0))
                sy = int(round(dz_m * 55.0))
                return np.roll(np.roll(base_tex, sx, axis=1), sy, axis=0)

        res = run_minimap_goto(
            _PhysRt(),
            island_id="prod_combo_island",
            target_x=goal_px[0],
            target_y=goal_px[1],
            standby_sec=0.0,
            cache_root=cache_root / "islands",
            motion_driver=_PhysDriver(),
            checkpoint_density="low",
            fixed_camera=True,
            prefer_navmesh=True,
            precision_final_approach=True,
            max_leg_sec=28.0,
            clock_fn=lambda: clock_t[0],
        )
        return res, tuple(pos_px), traj_world, navmesh_plan_calls[0], astar_plan_calls[0], final_approach_calls[0]

    # 场景 1：真实 NavMesh 规划绕墙 + 真实 _execute_modulated_chord 执行 + 真实精近收口
    res_ok, final_ok, traj_ok, nav_calls_ok, astar_calls_ok, fin_calls_ok = _run_sim(
        physical_walls=[detour_barrier],
        seeded_barriers=[detour_barrier],
    )
    assert nav_calls_ok >= 1
    assert astar_calls_ok == 0
    assert fin_calls_ok >= 1
    assert res_ok.succeeded, f"expected production combo arrival, got reason={res_ok.reason}"
    assert res_ok.reached_targets == 1
    assert traj_ok
    for a_xz, b_xz in traj_ok:
        assert not detour_barrier.intersects_segment(a_xz, b_xz, margin_m=0.0)
    final_err_m = float(np.hypot(final_ok[0] - goal_px[0], final_ok[1] - goal_px[1])) / px_per_m
    assert final_err_m <= 0.25, f"expected precision final error <= 0.25m, got {final_err_m:.3f}m"

    # 场景 2：整条横贯物理墙彻底封死目标（未预先写入 barrier），真实光流检测到受阻且绝不误报抵达
    full_block_wall = DynamicBarrierSegment(
        center_xz=mapper.cell_to_world_xy(*mapper.pano_to_cell(*grid.cell_to_world(12, 10))),
        normal_xz=(1.0, 0.0),
        tangent_xz=(0.0, 1.0),
        half_width_m=20.0,
        thickness_m=0.35,
        kind=BarrierKind.CONFIRMED_AIR_WALL,
        hits=2,
    )
    res_blk, final_blk, _, nav_calls_blk, _, fin_calls_blk = _run_sim(
        physical_walls=[full_block_wall],
        seeded_barriers=[],
    )
    assert nav_calls_blk >= 1
    assert fin_calls_blk >= 1
    assert not res_blk.succeeded
    assert res_blk.reached_targets == 0
    blk_err_m = float(np.hypot(final_blk[0] - goal_px[0], final_blk[1] - goal_px[1])) / px_per_m
    assert blk_err_m >= 0.80


def test_short_one_cell_static_and_low_texture_brightness_drift_never_false_arrive(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """回归（第4轮项1）：一格短距离持续静止（规划器持续返回可达）及低纹理纯亮度漂移均不得误报抵达，且重规划出口重置 final_refined_leg。"""
    cache_root, grid = _setup_flat_island(tmp_path, island_id="short_static_island")
    start_px = grid.cell_to_world(6, 10)
    goal_px = grid.cell_to_world(7, 10)  # 仅相距 1 格 (0.6 m)

    monkeypatch.setattr(mg_mod, "pitch_to_top_down", lambda *a, **kw: None)
    monkeypatch.setattr(mg_mod, "has_jump_prompt", lambda *a, **kw: False)
    monkeypatch.setattr(
        mg_mod,
        "_locate_player_anchor",
        lambda *a, **kw: SimpleNamespace(x=start_px[0], y=start_px[1], yaw_deg=0.0, yaw_known=True, confidence=0.95),
    )

    # 场景 A：纯灰无纹理静止画面 + 真实 weighted_astar_plan（始终不人为置不可达）
    # 场景 B：低纹理画面每次截屏发生全局亮度 +18 漂移（零空间位移，平均像素差 > threshold）
    for mode in ("blank_static", "low_texture_brightness_drift"):
        clock_t = [0.0]
        cap_idx = [0]

        class _StaticRt:
            stopped = False

            def log(self, _m: str, **_: object) -> None:
                pass

            def sleep(self, s: float) -> None:
                clock_t[0] += float(s)

            def capture(self) -> np.ndarray:
                cap_idx[0] += 1
                if mode == "blank_static":
                    return np.full((720, 1280, 3), 160, dtype=np.uint8)
                # 全局亮度交替漂移 ±18（纯照明/云影变化，零空间移动）
                val = 140 if (cap_idx[0] % 2 == 0) else 158
                return np.full((720, 1280, 3), val, dtype=np.uint8)

        res = run_minimap_goto(
            _StaticRt(),
            island_id="short_static_island",
            target_x=goal_px[0],
            target_y=goal_px[1],
            standby_sec=0.0,
            cache_root=cache_root / "islands",
            motion_driver=_make_driver(),
            checkpoint_density="low",
            fixed_camera=True,
            prefer_navmesh=False,
            precision_final_approach=True,
            max_leg_sec=20.0,
            clock_fn=lambda: clock_t[0],
        )
        assert not res.succeeded, f"{mode}: stationary 1-cell run must never false-arrive"
        assert res.reached_targets == 0
        assert res.reason in ("unreachable", "target_unreachable_air_wall", "final_reprobe_failed")


def test_jump_lookahead_near_corner_full_jump_distance_and_bc_blocked_edge(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """回归（第4轮项3）：近拐点非共线不得绕过 B、前瞻校验须覆盖 1.228m 完整跳距、前瞻失败须封禁 B→C 而非 A→C。"""
    from obsyc.agent.navigation.air_wall import BarrierKind, DynamicBarrierSegment
    from obsyc.agent.navigation.coordinates import IslandCoordinateMapper
    from obsyc.agent.navigation.game_cache import WorldGrid
    from obsyc.agent.navigation.weighted_grid import WeightedWaypoint

    cache_root, grid = _setup_flat_island(tmp_path, island_id="jump_lookahead_island")
    wg = WorldGrid(gx_min=320, gz_min=128, width=20, height=20, meters_per_cell=0.6)
    mapper = IslandCoordinateMapper(world_grid=wg, cell_px=32.0)

    # 1. 非共线近拐点：A(100,100) -> B(100,111, dist=11px <= wp_tol=14.4px 但 > at_takeoff=5.1px) -> C(140,111, jump=True)
    pt_a = (100.0, 100.0)
    pt_b = (100.0, 111.0)
    pt_c = (140.0, 111.0)
    pt_d = (200.0, 111.0)
    clock_t = [0.0]
    events: list[tuple[str, float]] = []
    monkeypatch.setattr(
        mg_mod,
        "_locate_player_anchor",
        lambda *a, **kw: SimpleNamespace(x=pt_a[0], y=pt_a[1], yaw_deg=0.0, yaw_known=True, confidence=0.95),
    )
    monkeypatch.setattr(mg_mod, "pitch_to_top_down", lambda *a, **kw: None)
    monkeypatch.setattr(mg_mod, "has_jump_prompt", lambda *a, **kw: True)
    monkeypatch.setattr(
        mg_mod,
        "weighted_astar_plan",
        lambda *a, **kw: WeightedPath(
            waypoints=(
                WeightedWaypoint(*pt_a, jump=False),
                WeightedWaypoint(*pt_b, jump=False),
                WeightedWaypoint(*pt_c, jump=True),
                WeightedWaypoint(*pt_d, jump=False),
            ),
            total_cost=5.0,
            reachable=True,
        ),
    )
    monkeypatch.setattr(
        mg_mod,
        "_execute_modulated_chord",
        lambda _rt, _drv, *, rel_yaw_deg, distance_m, **_kw: (
            events.append(("chord", float(rel_yaw_deg))),
            _ChordExecOutcome(executed_m=distance_m, effective_move_s=distance_m / 2.9, elapsed_s=0.1, motion_verified=True),
        )[1],
    )
    orig_jump = mg_mod._execute_planned_step_jump_phase
    monkeypatch.setattr(
        mg_mod,
        "_execute_planned_step_jump_phase",
        lambda ctx, st, **kw: (events.append(("jump", float(ctx.pose.y))), orig_jump(ctx, st, **kw))[1],
    )

    class _Adapter:
        bindings = {"jump": "space"}
        def _down(self, _k: object) -> None: pass
        def _up(self, _k: object) -> None: pass

    class _Drv:
        adapter = _Adapter()
        sprint_controller = SimpleNamespace(is_active=lambda _f: False)
        def move(self, _f: float, _s: float) -> None: pass
        def turn(self, _dx: int, _dy: int = 0) -> None: pass
        def set_sprint(self, _w: bool, **_: object) -> None: pass
        def release_all(self) -> None: pass

    fake_fr = np.zeros((720, 1280, 3), dtype=np.uint8)
    rt = SimpleNamespace(
        stopped=False,
        log=lambda *a, **kw: None,
        sleep=lambda s: clock_t.__setitem__(0, clock_t[0] + float(s)),
        capture=lambda: fake_fr,
    )
    res1 = run_minimap_goto(
        rt,
        island_id="jump_lookahead_island",
        target_x=pt_d[0],
        target_y=pt_d[1],
        standby_sec=0.0,
        cache_root=cache_root / "islands",
        motion_driver=_Drv(),
        checkpoint_density="low",
        fixed_camera=True,
        prefer_navmesh=False,
        precision_final_approach=False,
        clock_fn=lambda: clock_t[0],
    )
    assert res1.succeeded
    assert events[0][0] == "chord" and abs(abs(events[0][1]) - 180.0) < 15.0
    assert events[1][0] == "jump" and events[1][1] >= 107.0

    # 2. 共线前瞻 B→C（间距仅 0.56 m < 固定跳距 1.228 m），在 C 前方 0.38 m（距起点 0.94 m < 1.228 m）放置空气墙：必须拦下起跳
    pt_a2 = (100.0, 200.0)
    pt_b2 = (118.0, 200.0)
    pt_c2 = (148.0, 200.0)
    wall_beyond_c = DynamicBarrierSegment(
        center_xz=mapper.cell_to_world_xy(*mapper.pano_to_cell(158.0, 200.0)),
        normal_xz=(1.0, 0.0),
        tangent_xz=(0.0, 1.0),
        half_width_m=0.8,
        thickness_m=0.2,
        kind=BarrierKind.CONFIRMED_AIR_WALL,
        hits=2,
    )
    jump_called_2 = [0]
    orig_plan_route = mg_mod._plan_goto_route

    def _plan_seed_beyond(ctx, st, gx, gy, tag="路线规划"):
        if wall_beyond_c not in st.air_wall_tracker._barriers:
            st.air_wall_tracker._barriers.append(wall_beyond_c)
        return orig_plan_route(ctx, st, gx, gy, tag)

    monkeypatch.setattr(mg_mod, "_plan_goto_route", _plan_seed_beyond)
    monkeypatch.setattr(
        mg_mod,
        "_locate_player_anchor",
        lambda *a, **kw: SimpleNamespace(x=pt_a2[0], y=pt_a2[1], yaw_deg=0.0, yaw_known=True, confidence=0.95),
    )
    plan_seq_2 = [0]

    def _astar_2(*_a, **_kw):
        plan_seq_2[0] += 1
        if plan_seq_2[0] == 1:
            return WeightedPath(
                waypoints=(
                    WeightedWaypoint(*pt_a2, jump=False),
                    WeightedWaypoint(*pt_b2, jump=False),
                    WeightedWaypoint(*pt_c2, jump=True),
                ),
                total_cost=2.0,
                reachable=True,
            )
        return WeightedPath(waypoints=(), total_cost=float("inf"), reachable=False)

    monkeypatch.setattr(mg_mod, "weighted_astar_plan", _astar_2)
    cont_called_2 = [0]
    orig_cont = mg_mod._execute_continuous_step_phase
    monkeypatch.setattr(
        mg_mod,
        "_execute_continuous_step_phase",
        lambda ctx, st, **kw: (cont_called_2.__setitem__(0, cont_called_2[0] + 1), orig_cont(ctx, st, **kw))[1],
    )
    monkeypatch.setattr(
        mg_mod,
        "_execute_planned_step_jump_phase",
        lambda ctx, st, **kw: (jump_called_2.__setitem__(0, jump_called_2[0] + 1), orig_jump(ctx, st, **kw))[1],
    )
    res2 = run_minimap_goto(
        rt,
        island_id="jump_lookahead_island",
        target_x=pt_c2[0],
        target_y=pt_c2[1],
        standby_sec=0.0,
        cache_root=cache_root / "islands",
        motion_driver=_Drv(),
        checkpoint_density="low",
        fixed_camera=True,
        prefer_navmesh=False,
        precision_final_approach=False,
        clock_fn=lambda: clock_t[0],
    )
    assert not res2.succeeded
    assert jump_called_2[0] == 0
    assert cont_called_2[0] == 0
    assert plan_seq_2[0] >= 2
    monkeypatch.setattr(mg_mod, "_execute_continuous_step_phase", orig_cont)

    # 3. 共线前瞻 B→C 跳跃失败（无跳跃键超时）：封禁的必须是 (cell(B), cell(C)) 而绝非 (cell(A), cell(C))
    monkeypatch.setattr(mg_mod, "_plan_goto_route", orig_plan_route)
    monkeypatch.setattr(mg_mod, "has_jump_prompt", lambda *a, **kw: False)
    monkeypatch.setattr(mg_mod, "_execute_planned_step_jump_phase", orig_jump)
    pt_a3 = grid.cell_to_world(4, 10)
    pt_b3 = (pt_a3[0] + 22.0, pt_a3[1])  # 处于不同栅格 (cell 5, 10) 且在共线前瞻范围内 (22 <= 32*0.85=27.2)
    pt_c3 = grid.cell_to_world(6, 10)
    assert grid.world_to_cell(*pt_a3) == (4, 10)
    assert grid.world_to_cell(*pt_b3) == (5, 10)
    assert grid.world_to_cell(*pt_c3) == (6, 10)
    recorded_edges: list[tuple[tuple[int, int], tuple[int, int]]] = []
    orig_rec = mg_mod._record_blocked_edge

    def _spy_rec(ctx, st, u_px, v_px, **kw):
        out = orig_rec(ctx, st, u_px, v_px, **kw)
        recorded_edges.append((out[0], out[1]))
        return out

    monkeypatch.setattr(mg_mod, "_record_blocked_edge", _spy_rec)
    monkeypatch.setattr(
        mg_mod,
        "_locate_player_anchor",
        lambda *a, **kw: SimpleNamespace(x=pt_a3[0], y=pt_a3[1], yaw_deg=0.0, yaw_known=True, confidence=0.95),
    )
    plan_seq_3 = [0]

    def _astar_3(*_a, **_kw):
        plan_seq_3[0] += 1
        if plan_seq_3[0] == 1:
            return WeightedPath(
                waypoints=(
                    WeightedWaypoint(*pt_a3, jump=False),
                    WeightedWaypoint(*pt_b3, jump=False),
                    WeightedWaypoint(*pt_c3, jump=True),
                ),
                total_cost=2.0,
                reachable=True,
            )
        return WeightedPath(waypoints=(), total_cost=float("inf"), reachable=False)

    monkeypatch.setattr(mg_mod, "weighted_astar_plan", _astar_3)
    res3 = run_minimap_goto(
        rt,
        island_id="jump_lookahead_island",
        target_x=pt_c3[0],
        target_y=pt_c3[1],
        standby_sec=0.0,
        cache_root=cache_root / "islands",
        motion_driver=_Drv(),
        checkpoint_density="low",
        fixed_camera=True,
        prefer_navmesh=False,
        precision_final_approach=False,
        clock_fn=lambda: clock_t[0],
    )
    assert not res3.succeeded
    assert ((5, 10), (6, 10)) in recorded_edges
    assert ((4, 10), (6, 10)) not in recorded_edges


def test_air_wall_lateral_probe_syncs_pose_relocates_and_consumes_retarget(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """回归（第4轮项4）：侧向探墙后须同步更新位姿（运动证据不足则补做重定位）并优先消费探墙期间收到的改点指令。"""
    from obsyc.agent.navigation.coordinates import IslandCoordinateMapper
    from obsyc.agent.navigation.game_cache import WorldGrid
    from obsyc.agent.navigation.motion import JumpThrottler
    from obsyc.agent.navigation.motion_kinematics import MotionProfile
    from obsyc.agent.navigation.models import MapCheckpointDensity
    from obsyc.agent.navigation.odometry import OnlineSpeedEstimator, SparseLkMotionMonitor, StallDetector
    from obsyc.agent.navigation.pose_fusion import PoseConfig, PoseEstimator2D
    from obsyc.agent.navigation.weighted_grid import WeightedWaypoint

    cache_root, grid = _setup_flat_island(tmp_path, island_id="probe_sync_island")
    wg = WorldGrid(gx_min=320, gz_min=128, width=20, height=20, meters_per_cell=0.6)
    mapper = IslandCoordinateMapper(world_grid=wg, cell_px=32.0)
    fake_fr = np.zeros((720, 1280, 3), dtype=np.uint8)
    clock_t = [0.0]
    rt = SimpleNamespace(
        stopped=False,
        log=lambda *a, **kw: None,
        sleep=lambda s: clock_t.__setitem__(0, clock_t[0] + float(s)),
        capture=lambda: fake_fr,
    )

    def _make_ctx_st(start_x: float = 200.0, start_y: float = 320.0):
        pose = PoseEstimator2D(x=start_x, y=start_y, yaw_deg=0.0, config=PoseConfig(tile_px=32.0))
        ctx = mg_mod._GotoSession(
            runtime=rt,
            driver=_make_driver(),
            store=IslandCacheStore(cache_root / "islands"),
            runtime_base=tmp_path / "rt",
            pub=SimpleNamespace(publish=lambda **_: None),
            cid="probe_sync_island",
            planet_name="探墙同步测试星",
            grid=grid,
            nav_graph=None,
            wg=wg,
            eff_wg=wg,
            coord_mapper=mapper,
            pano_cache=None,
            h_rect=None,
            session=SimpleNamespace(),
            self_name="",
            active_trees=[],
            ov_rev=0,
            pw=640,
            ph=640,
            res_px=32,
            cell_m=0.6,
            px_per_m=32.0 / 0.6,
            clearance_map=np.ones((20, 20), dtype=np.float32),
            pose=pose,
            resolved_density=MapCheckpointDensity.LOW,
            fixed_camera=True,
            prefer_navmesh=False,
            standby_sec=0.0,
            anc0_yaw_known=True,
            precision_final_approach=False,
            max_leg_sec=45.0,
            cal={},
            clock_fn=lambda: clock_t[0],
        )
        st = mg_mod._GotoLegState(
            active_seq=1,
            tx=460.0,
            ty=320.0,
            cur_path=WeightedPath(waypoints=(WeightedWaypoint(start_x, start_y), WeightedWaypoint(460.0, 320.0)), total_cost=5.0, reachable=True),
            goal_xy=(460.0, 320.0),
            wp_idx=1,
            reached_count=0,
            leg_start_t=0.0,
            last_tick_t=0.0,
            last_poll_t=0.0,
            last_progress_log_t=0.0,
            sprint_since=None,
            jumper=JumpThrottler(),
            step_timing=MotionProfile().step_execution_timing(),
            jump_prompt_latched=False,
            stall_det=StallDetector(),
            lk_monitor=SparseLkMotionMonitor(),
            speed_est=OnlineSpeedEstimator(),
            anchor_ref_xy=(start_x, start_y),
            yaw_vector_calibrated=True,
            last_body_yaw_deg=90.0,
            prev_elev_m=None,
            prev_frame=fake_fr,
            standby_until=None,
        )
        return ctx, st

    monkeypatch.setattr(mg_mod, "has_jump_prompt", lambda *a, **kw: False)

    # 1. 有运动验证的侧向横移 + 前探：_reprobe_and_update_anchor 重规划前 ctx.pose 必须已同步到探墙后新位置
    ctx1, st1 = _make_ctx_st()
    monkeypatch.setattr(
        mg_mod,
        "_locate_player_anchor",
        lambda *a, **kw: SimpleNamespace(x=200.0, y=320.0, yaw_deg=0.0, yaw_known=True, confidence=0.95),
    )
    chord_seq1 = iter([
        _ChordExecOutcome(executed_m=0.85, effective_move_s=0.30, elapsed_s=0.35, motion_verified=True),
        _ChordExecOutcome(executed_m=0.0, effective_move_s=0.0, elapsed_s=0.25, stalled=True, motion_verified=False),
    ])
    monkeypatch.setattr(mg_mod, "_execute_modulated_chord", lambda *a, **kw: next(chord_seq1))
    replan_start_xy1: list[tuple[float, float]] = []
    orig_plan_r = mg_mod._plan_goto_route
    monkeypatch.setattr(
        mg_mod,
        "_plan_goto_route",
        lambda ctx, st, gx, gy, tag="路线规划": (replan_start_xy1.append((ctx.pose.x, ctx.pose.y)), orig_plan_r(ctx, st, gx, gy, tag))[1],
    )
    mg_mod._reprobe_and_update_anchor(
        ctx1, st1, reason="hard_stalled", stalled=True, blocked_bearing_deg=90.0, hold_duration_s=0.9, stall_lk_fwd_m=0.0, last_fr=fake_fr,
        allow_online_cal=False, save_cal_on_update=False,
    )
    assert replan_start_xy1
    assert math.hypot(replan_start_xy1[0][0] - 200.0, replan_start_xy1[0][1] - 320.0) >= 30.0

    # 2. 横移缺乏运动验证（motion_verified=False）：重规划前须自动补做一次 M 图重定位并用重定位后坐标规划
    ctx2, st2 = _make_ctx_st()
    anc_calls2 = [0]

    def _loc_post_probe(*_a, **_kw):
        anc_calls2[0] += 1
        if anc_calls2[0] == 1:
            return SimpleNamespace(x=200.0, y=320.0, yaw_deg=0.0, yaw_known=True, confidence=0.95)
        return SimpleNamespace(x=200.0, y=275.0, yaw_deg=0.0, yaw_known=True, confidence=0.95)

    monkeypatch.setattr(mg_mod, "_locate_player_anchor", _loc_post_probe)
    chord_seq2 = iter([
        _ChordExecOutcome(executed_m=0.85, effective_move_s=0.30, elapsed_s=0.35, motion_verified=False),
        _ChordExecOutcome(executed_m=0.0, effective_move_s=0.0, elapsed_s=0.25, stalled=True, motion_verified=False),
    ])
    monkeypatch.setattr(mg_mod, "_execute_modulated_chord", lambda *a, **kw: next(chord_seq2))
    replan_start_xy2: list[tuple[float, float]] = []
    monkeypatch.setattr(
        mg_mod,
        "_plan_goto_route",
        lambda ctx, st, gx, gy, tag="路线规划": (replan_start_xy2.append((ctx.pose.x, ctx.pose.y)), orig_plan_r(ctx, st, gx, gy, tag))[1],
    )
    mg_mod._reprobe_and_update_anchor(
        ctx2, st2, reason="hard_stalled", stalled=True, blocked_bearing_deg=90.0, hold_duration_s=0.9, stall_lk_fwd_m=0.0, last_fr=fake_fr,
        allow_online_cal=False, save_cal_on_update=False,
    )
    assert anc_calls2[0] == 2
    assert replan_start_xy2 and abs(replan_start_xy2[0][1] - 275.0) <= 1.0

    # 3. 探墙横移中途收到新改点 retarget_cmd：必须立即中止前探并切换到新目标
    ctx3, st3 = _make_ctx_st()
    monkeypatch.setattr(
        mg_mod,
        "_locate_player_anchor",
        lambda *a, **kw: SimpleNamespace(x=200.0, y=320.0, yaw_deg=0.0, yaw_known=True, confidence=0.95),
    )
    monkeypatch.setattr(
        mg_mod,
        "_execute_modulated_chord",
        lambda *a, **kw: _ChordExecOutcome(
            executed_m=0.3,
            effective_move_s=0.1,
            elapsed_s=0.15,
            motion_verified=True,
            retarget_cmd={"seq": 777, "island_id": "probe_sync_island", "x": 120.0, "y": 140.0},
        ),
    )
    monkeypatch.setattr(mg_mod, "_plan_goto_route", orig_plan_r)
    mg_mod._reprobe_and_update_anchor(
        ctx3, st3, reason="hard_stalled", stalled=True, blocked_bearing_deg=90.0, hold_duration_s=0.9, stall_lk_fwd_m=0.0, last_fr=fake_fr,
        allow_online_cal=False, save_cal_on_update=False,
    )
    assert st3.active_seq == 777
    assert (st3.tx, st3.ty) == (120.0, 140.0)


def test_multi_hop_blocked_edge_maps_to_1hop_and_step_jump_handles_stop_and_anchor_none(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """回归（C2/C6/C15）：多格抽稀封边落成 1-hop 边；跨阶受停立即退不封边；重锚 None 仍重规划；超短弦光流受阻置 stalled。"""
    import obsyc.agent.action.minimap_goto as mg_mod
    from obsyc.agent.navigation.coordinates import IslandCoordinateMapper
    from obsyc.agent.navigation.game_cache import WorldGrid
    from obsyc.agent.navigation.models import MapCheckpointDensity
    from obsyc.agent.navigation.motion import JumpThrottler
    from obsyc.agent.navigation.motion_kinematics import MotionProfile
    from obsyc.agent.navigation.odometry import MotionVerdict, SparseLkMotionMonitor, StallDetector
    from obsyc.agent.navigation.pose_fusion import PoseConfig, PoseEstimator2D
    from obsyc.agent.navigation.weighted_grid import WeightedWaypoint

    cache_root, grid = _setup_flat_island(tmp_path)
    store = IslandCacheStore(cache_root / "islands")
    wg = WorldGrid(gx_min=320, gz_min=128, width=20, height=20, meters_per_cell=0.6)
    mapper = IslandCoordinateMapper(world_grid=wg, cell_px=32.0, island_id="fin_approach_island", pano_size=(640, 640))
    fake_fr = np.zeros((720, 1280, 3), dtype=np.uint8)
    clock_t = [10.0]

    class _Drv:
        adapter = SimpleNamespace(bindings={"jump": "space"}, _down=lambda *_: None, _up=lambda *_: None)
        sprint_controller = SimpleNamespace(is_active=lambda _f: False)

        def move(self, _f: float, _s: float) -> None:
            pass

        def turn(self, _dx: int, _dy: int = 0) -> None:
            pass

        def set_sprint(self, _w: bool, **_: object) -> None:
            pass

        def release_all(self) -> None:
            pass

    rt = SimpleNamespace(
        stopped=False,
        log=lambda *a, **kw: None,
        sleep=lambda s: clock_t.__setitem__(0, clock_t[0] + float(s)),
        capture=lambda: fake_fr,
    )
    start_px = grid.cell_to_world(2, 6)
    pose = PoseEstimator2D(x=start_px[0], y=start_px[1], yaw_deg=90.0, config=PoseConfig(tile_px=32.0), clock_fn=lambda: clock_t[0])
    ctx = mg_mod._GotoSession(
        runtime=rt, driver=_Drv(), store=store, runtime_base=tmp_path / "rt",
        pub=SimpleNamespace(publish=lambda **_: None), cid="fin_approach_island", planet_name="测试星",
        grid=grid, nav_graph=None, wg=wg, eff_wg=wg, coord_mapper=mapper, pano_cache=None, h_rect=None,
        session=SimpleNamespace(), self_name="", active_trees=[], ov_rev=0, pw=640, ph=640,
        res_px=32, cell_m=0.6, px_per_m=32.0 / 0.6, clearance_map=np.ones((20, 20), dtype=np.float32),
        pose=pose, resolved_density=MapCheckpointDensity.LOW, fixed_camera=True, prefer_navmesh=False,
        standby_sec=0.0, anc0_yaw_known=True, precision_final_approach=True, max_leg_sec=30.0,
        cal={}, clock_fn=lambda: clock_t[0],
    )
    st = mg_mod._GotoLegState(
        active_seq=0, tx=grid.cell_to_world(10, 6)[0], ty=grid.cell_to_world(10, 6)[1],
        cur_path=WeightedPath(
            waypoints=(
                WeightedWaypoint(*grid.cell_to_world(2, 6)),
                WeightedWaypoint(*grid.cell_to_world(3, 6), jump=True),
            ),
            total_cost=2.0,
            reachable=True,
        ),
        goal_xy=grid.cell_to_world(10, 6), wp_idx=1, reached_count=0,
        leg_start_t=10.0, last_tick_t=10.0, last_poll_t=10.0, last_progress_log_t=10.0,
        sprint_since=None, jumper=JumpThrottler(), step_timing=MotionProfile().step_execution_timing(),
        jump_prompt_latched=False, stall_det=StallDetector(), lk_monitor=SparseLkMotionMonitor(),
        speed_est=mg_mod.OnlineSpeedEstimator(), anchor_ref_xy=start_px, yaw_vector_calibrated=True,
        last_body_yaw_deg=90.0, prev_elev_m=None, prev_frame=fake_fr, standby_until=None,
    )

    # 1. C2: 多格抽稀弦 (1,6)->(10,6) 在当前位姿 (2,6) 受阻，应落成 1-hop 边 ((2,6),(3,6))
    u_b, v_b, did = mg_mod._record_blocked_edge(
        ctx, st, grid.cell_to_world(1, 6), grid.cell_to_world(10, 6), require_repeat=False
    )
    assert did is True
    assert (u_b, v_b) == ((2, 6), (3, 6))
    assert ((2, 6), (3, 6)) in st.blocked_edges

    # 2. C6a: 跨阶执行中途任务停止，不得封边也不得调 M 图重定位
    st.blocked_edges.clear()
    locate_called = [0]
    monkeypatch.setattr(mg_mod, "_locate_player_anchor", lambda *a, **kw: (locate_called.__setitem__(0, locate_called[0] + 1), None)[1])

    def _stop_during_jump(**_kw):
        rt.stopped = True
        return SimpleNamespace(jumps_triggered=0, aborted_blocked=False, elapsed_s=0.1, triggered_at_s=())

    monkeypatch.setattr(mg_mod, "execute_timed_step_jump", _stop_during_jump)
    mg_mod._execute_planned_step_jump_phase(
        ctx, st, prev_wp=st.cur_path.waypoints[0], lookahead_jump_idx=1, dist_to_jump_wp=32.0,
    )
    assert len(st.blocked_edges) == 0 and locate_called[0] == 0

    # 3. C6b: 跨阶失败且 M 图重锚返回 None 时，仍必须执行重规划并复位 final_refined_leg=False
    rt.stopped = False
    st.final_refined_leg = True
    replanned = [0]
    orig_plan = mg_mod._plan_goto_route
    monkeypatch.setattr(
        mg_mod,
        "_plan_goto_route",
        lambda c, s, gx, gy, tag="": (replanned.__setitem__(0, replanned[0] + 1), orig_plan(c, s, gx, gy, tag))[1],
    )
    monkeypatch.setattr(
        mg_mod,
        "execute_timed_step_jump",
        lambda **_kw: SimpleNamespace(jumps_triggered=0, aborted_blocked=False, elapsed_s=1.0, triggered_at_s=()),
    )
    mg_mod._execute_planned_step_jump_phase(
        ctx, st, prev_wp=st.cur_path.waypoints[0], lookahead_jump_idx=1, dist_to_jump_wp=32.0,
    )
    assert ((2, 6), (3, 6)) in st.blocked_edges
    assert replanned[0] == 1
    assert st.final_refined_leg is False

    # 4. C15: <0.30m 超短弦上若光流实证 WALL_STOP，必须置 stalled=True 且清零虚增位移
    class _WallLk:
        def reset(self, **_kw) -> None:
            pass

        def observe(self, *_a, **_kw) -> object:
            return SimpleNamespace(
                t_s=10.2, dt_s=0.1, inliers=12,
                d_fwd_m=0.0, d_right_m=0.0, eta_fwd=0.0, eta_lat=0.0,
                verdict=MotionVerdict.WALL_STOP,
            )

    fr_a = np.full((720, 1280, 3), 60, dtype=np.uint8)
    fr_b = np.full((720, 1280, 3), 65, dtype=np.uint8)  # 亮度微波动 >1.0，但光流实证 WALL_STOP
    rt_short = SimpleNamespace(
        stopped=False,
        sleep=lambda s: clock_t.__setitem__(0, clock_t[0] + float(s)),
        capture=lambda: fr_b,
    )
    out_short = mg_mod._execute_modulated_chord(
        rt_short, _Drv(), rel_yaw_deg=0.0, distance_m=0.20, speed_mps=2.9,
        turn_angle_deg=0.0, continuous=False, release_on_finish=True,
        lk_monitor=_WallLk(), stall_det=StallDetector(),  # type: ignore[arg-type]
        runtime_base=tmp_path / "rt", active_seq=0, cid="fin_approach_island",
        clock_fn=lambda: clock_t[0], initial_frame=fr_a,
    )
    assert out_short.stalled is True
    assert out_short.executed_m <= 0.01


def test_fixed_camera_false_with_precision_final_approach_still_verifies_on_map(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """回归（C8）：fixed_camera=False 且 precision_final_approach=True 时，到达前必须开图核验，不得盲信开环推算。"""
    import obsyc.agent.action.minimap_goto as mg_mod

    cache_root, grid = _setup_flat_island(tmp_path)
    start_px = grid.cell_to_world(4, 8)
    goal_px = grid.cell_to_world(7, 8)
    clock_t = [0.0]

    # 模拟自由转镜模式下开环以为走到目标，但真实 M 图核验显示玩家仍在起点未动！
    anchor_calls = [0]

    def _always_at_start(*_a, **_kw):
        anchor_calls[0] += 1
        return SimpleNamespace(x=start_px[0], y=start_px[1], yaw_deg=90.0, yaw_known=True, confidence=0.95)

    monkeypatch.setattr(mg_mod, "_locate_player_anchor", _always_at_start)
    monkeypatch.setattr(mg_mod, "pitch_to_top_down", lambda *a, **kw: None)
    monkeypatch.setattr(mg_mod, "has_jump_prompt", lambda *a, **kw: False)

    fake_fr = np.full((720, 1280, 3), 90, dtype=np.uint8)

    class _Drv:
        adapter = SimpleNamespace(bindings={"jump": "space"}, _down=lambda *_: None, _up=lambda *_: None)
        sprint_controller = SimpleNamespace(is_active=lambda _f: False)

        def move(self, _f: float, _s: float) -> None:
            pass

        def turn(self, _dx: int, _dy: int = 0) -> None:
            pass

        def set_sprint(self, _w: bool, **_: object) -> None:
            pass

        def release_all(self) -> None:
            pass

    rt = SimpleNamespace(
        stopped=False,
        log=lambda *a, **kw: None,
        sleep=lambda s: clock_t.__setitem__(0, clock_t[0] + max(0.08, float(s))),
        capture=lambda: fake_fr,
    )
    res = run_minimap_goto(
        rt,
        island_id="fin_approach_island",
        target_x=goal_px[0],
        target_y=goal_px[1],
        standby_sec=0.0,
        cache_root=cache_root / "islands",
        motion_driver=_Drv(),
        checkpoint_density="low",
        fixed_camera=False,
        prefer_navmesh=False,
        precision_final_approach=True,
        max_leg_sec=20.0,
        clock_fn=lambda: clock_t[0],
    )
    assert res.succeeded is False
    assert anchor_calls[0] >= 2

    # 扩展回归（第5轮项3 + 宽限期防误判）：一格短程（0.6m，(4,8)->(5,8)）在「纯静止」「低纹理亮度漂移」与
    # 「高纹理静止帧（触发 SparseLk 宽限期 FREE 且 d_fwd_m=0）」下均不得误报抵达
    one_cell_goal = grid.cell_to_world(5, 8)
    rng = np.random.default_rng(42)
    textured_static_fr = rng.integers(30, 225, size=(720, 1280, 3), dtype=np.uint8)
    for mode in ("static", "brightness_drift", "textured_static"):
        clock_t[0] = 0.0
        anchor_calls[0] = 0
        frame_tick = [0]

        def _cap_frame(_mode: str = mode) -> np.ndarray:
            frame_tick[0] += 1
            if _mode == "static":
                return fake_fr
            if _mode == "textured_static":
                return textured_static_fr
            val = int(70 + (frame_tick[0] % 15) * 4)
            return np.full((720, 1280, 3), val, dtype=np.uint8)

        rt_short = SimpleNamespace(
            stopped=False,
            log=lambda *a, **kw: None,
            sleep=lambda s: clock_t.__setitem__(0, clock_t[0] + max(0.06, float(s))),
            capture=_cap_frame,
        )
        res_1c = run_minimap_goto(
            rt_short,
            island_id="fin_approach_island",
            target_x=one_cell_goal[0],
            target_y=one_cell_goal[1],
            standby_sec=0.0,
            cache_root=cache_root / "islands",
            motion_driver=_Drv(),
            checkpoint_density="low",
            fixed_camera=False,
            prefer_navmesh=False,
            precision_final_approach=True,
            max_leg_sec=20.0,
            clock_fn=lambda: clock_t[0],
        )
        assert res_1c.succeeded is False, f"1-cell free-cam {mode} falsely reported arrived"
        assert anchor_calls[0] >= 2, f"1-cell free-cam {mode} skipped final M-map verify"


def test_step_jump_8way_quantized_barrier_check_approach_abort_and_landing_consistency(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """回归（第5轮项4）：八向按键量化偏移防穿墙、助跑后起跳轨迹复核拒跳，以及落地预测与实际按键方向一致。"""
    import obsyc.agent.action.minimap_goto as mg_mod
    from obsyc.agent.navigation.air_wall import BarrierKind, DynamicBarrierSegment
    from obsyc.agent.navigation.coordinates import IslandCoordinateMapper
    from obsyc.agent.navigation.game_cache import WorldGrid
    from obsyc.agent.navigation.models import MapCheckpointDensity
    from obsyc.agent.navigation.motion import JumpThrottler
    from obsyc.agent.navigation.motion_kinematics import MotionProfile
    from obsyc.agent.navigation.odometry import SparseLkMotionMonitor, StallDetector
    from obsyc.agent.navigation.pose_fusion import PoseConfig, PoseEstimator2D
    from obsyc.agent.navigation.weighted_grid import WeightedWaypoint

    cache_root, grid = _setup_flat_island(tmp_path)
    store = IslandCacheStore(cache_root / "islands")
    wg = WorldGrid(gx_min=320, gz_min=128, width=20, height=20, meters_per_cell=0.6)
    mapper = IslandCoordinateMapper(world_grid=wg, cell_px=32.0, island_id="fin_approach_island", pano_size=(640, 640))
    px_per_m = 32.0 / 0.6

    # 1. 相机朝北 0°，目标方向偏东 20°（八向量化为正北 0°）：
    #    校验终点必须落向正北 (x 不变、y 减小)，使位于正北 1.0m 的空气墙被命中拦截！
    start_xy = grid.cell_to_world(10, 12)
    dist_t = 32.0
    ang20 = math.radians(20.0)
    target_20 = (start_xy[0] + math.sin(ang20) * dist_t, start_xy[1] - math.cos(ang20) * dist_t)
    sector, uf, ur, act_brg, end_px = mg_mod._compute_step_jump_trajectory(
        start_xy,
        target_20,
        camera_yaw_deg=0.0,
        fixed_camera=True,
        expected_jump_px=1.228 * px_per_m,
        approach_dist_px=0.35 * px_per_m,
    )
    assert sector == 0 and abs(act_brg) < 1e-6
    assert abs(uf - 1.0) < 1e-6 and abs(ur) < 1e-6
    assert abs(end_px[0] - start_xy[0]) < 1e-3
    assert (start_xy[1] - end_px[1]) >= (1.228 + 0.35) * px_per_m - 1e-2

    # 2. 落地预测一致性：实际按键量化为正北 0° (uf=1, ur=0)，跳跃成功后 pose 须沿正北前进（x 不偏东）
    clock_t = [0.0]
    fake_fr = np.zeros((720, 1280, 3), dtype=np.uint8)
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

    rt = SimpleNamespace(
        stopped=False,
        log=lambda *a, **kw: None,
        sleep=lambda s: clock_t.__setitem__(0, clock_t[0] + float(s)),
        capture=lambda: fake_fr,
    )

    def _make_ctx_st(cur_xy: tuple[float, float], tgt_xy: tuple[float, float]):
        pose = PoseEstimator2D(
            x=cur_xy[0],
            y=cur_xy[1],
            yaw_deg=0.0,
            config=PoseConfig(v_walk_px_s=2.924 * px_per_m, tile_px=32.0),
            clock_fn=lambda: clock_t[0],
        )
        ctx = mg_mod._GotoSession(
            runtime=rt, driver=_Drv(), store=store, runtime_base=tmp_path / "rt",
            pub=SimpleNamespace(publish=lambda **_: None), cid="fin_approach_island", planet_name="测试星",
            grid=grid, nav_graph=None, wg=wg, eff_wg=wg, coord_mapper=mapper, pano_cache=None, h_rect=None,
            session=SimpleNamespace(), self_name="", active_trees=[], ov_rev=0, pw=640, ph=640,
            res_px=32, cell_m=0.6, px_per_m=px_per_m, clearance_map=np.ones((20, 20), dtype=np.float32),
            pose=pose, resolved_density=MapCheckpointDensity.LOW, fixed_camera=True, prefer_navmesh=False,
            standby_sec=0.0, anc0_yaw_known=True, precision_final_approach=False, max_leg_sec=30.0,
            cal={}, clock_fn=lambda: clock_t[0],
        )
        st = mg_mod._GotoLegState(
            active_seq=0, tx=tgt_xy[0], ty=tgt_xy[1],
            cur_path=WeightedPath(
                waypoints=(WeightedWaypoint(*cur_xy), WeightedWaypoint(*tgt_xy, jump=True)),
                total_cost=2.0,
                reachable=True,
            ),
            goal_xy=tgt_xy, wp_idx=1, reached_count=0,
            leg_start_t=0.0, last_tick_t=0.0, last_poll_t=0.0, last_progress_log_t=0.0,
            sprint_since=None, jumper=JumpThrottler(), step_timing=MotionProfile().step_execution_timing(),
            jump_prompt_latched=False, stall_det=StallDetector(), lk_monitor=SparseLkMotionMonitor(),
            speed_est=mg_mod.OnlineSpeedEstimator(), anchor_ref_xy=cur_xy, yaw_vector_calibrated=True,
            last_body_yaw_deg=0.0, prev_elev_m=None, prev_frame=fake_fr, standby_until=None,
        )
        return ctx, st

    ctx_land, st_land = _make_ctx_st(start_xy, target_20)
    monkeypatch.setattr(mg_mod, "has_jump_prompt", lambda *_a, **_kw: True)
    mg_mod._execute_planned_step_jump_phase(
        ctx_land, st_land, prev_wp=st_land.cur_path.waypoints[0], lookahead_jump_idx=1, dist_to_jump_wp=dist_t,
    )
    assert space_presses[0] == 1
    assert abs(ctx_land.pose.x - start_xy[0]) <= 0.5, f"landing x drifted off 8-way north: {ctx_land.pose.x} vs {start_xy[0]}"
    assert ctx_land.pose.y < start_xy[1] - 1.10 * px_per_m

    # 3. 助跑后复核拒跳：空气墙在正北 1.6m（纯原地跳 1.228m 碰不到，但助跑 0.5s 往前 0.6m 后起跳必撞墙）
    space_presses[0] = 0
    clock_t[0] = 0.0
    ctx_ab, st_ab = _make_ctx_st(start_xy, (start_xy[0], start_xy[1] - 1.2 * px_per_m))
    wall_xz = mapper.cell_to_world_xy(*mapper.pano_to_cell(start_xy[0], start_xy[1] - 1.6 * px_per_m))
    st_ab.air_wall_tracker._barriers.append(
        DynamicBarrierSegment(
            center_xz=wall_xz,
            normal_xz=(0.0, 1.0),
            tangent_xz=(1.0, 0.0),
            half_width_m=2.0,
            thickness_m=0.4,
            kind=BarrierKind.CONFIRMED_AIR_WALL,
            hits=2,
        )
    )
    # 模拟助跑前 0.35s 没亮跳跃键，第 0.40s 亮起时估算助跑+跳距已撞墙 -> 必须拒跳早退（0 次按空格）
    monkeypatch.setattr(mg_mod, "has_jump_prompt", lambda *_a, **_kw: clock_t[0] >= 0.36)
    monkeypatch.setattr(
        mg_mod,
        "_locate_player_anchor",
        lambda *_a, **_kw: SimpleNamespace(x=start_xy[0], y=start_xy[1], yaw_deg=0.0, yaw_known=True, confidence=0.95),
    )
    mg_mod._execute_planned_step_jump_phase(
        ctx_ab, st_ab, prev_wp=st_ab.cur_path.waypoints[0], lookahead_jump_idx=1, dist_to_jump_wp=1.2 * px_per_m,
    )
    assert space_presses[0] == 0


def test_air_wall_probe_retarget_with_needs_relocate_and_relocate_failure(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """回归（第5轮项5）：探墙未验证位移叠加改点必须先重定位再规划新目标；重定位失败绝不拿旧位姿重规划。"""
    import obsyc.agent.action.minimap_goto as mg_mod
    from obsyc.agent.navigation.air_wall import AirWallAssessment, BarrierKind
    from obsyc.agent.navigation.coordinates import IslandCoordinateMapper
    from obsyc.agent.navigation.game_cache import WorldGrid
    from obsyc.agent.navigation.models import MapCheckpointDensity
    from obsyc.agent.navigation.motion import JumpThrottler
    from obsyc.agent.navigation.motion_kinematics import MotionProfile
    from obsyc.agent.navigation.odometry import SparseLkMotionMonitor, StallDetector
    from obsyc.agent.navigation.pose_fusion import PoseConfig, PoseEstimator2D
    from obsyc.agent.navigation.weighted_grid import WeightedWaypoint

    cache_root, grid = _setup_flat_island(tmp_path)
    store = IslandCacheStore(cache_root / "islands")
    wg = WorldGrid(gx_min=320, gz_min=128, width=20, height=20, meters_per_cell=0.6)
    mapper = IslandCoordinateMapper(world_grid=wg, cell_px=32.0, island_id="fin_approach_island", pano_size=(640, 640))
    fake_fr = np.zeros((720, 1280, 3), dtype=np.uint8)
    clock_t = [0.0]

    def _make_pair():
        rt = SimpleNamespace(
            stopped=False,
            log=lambda *a, **kw: None,
            sleep=lambda s: clock_t.__setitem__(0, clock_t[0] + float(s)),
            capture=lambda: fake_fr,
        )
        pose = PoseEstimator2D(x=200.0, y=320.0, yaw_deg=0.0, config=PoseConfig(tile_px=32.0), clock_fn=lambda: clock_t[0])
        ctx = mg_mod._GotoSession(
            runtime=rt, driver=_make_driver(), store=store, runtime_base=tmp_path / "rt",
            pub=SimpleNamespace(publish=lambda **_: None), cid="fin_approach_island", planet_name="测试星",
            grid=grid, nav_graph=None, wg=wg, eff_wg=wg, coord_mapper=mapper, pano_cache=None, h_rect=None,
            session=SimpleNamespace(), self_name="", active_trees=[], ov_rev=0, pw=640, ph=640,
            res_px=32, cell_m=0.6, px_per_m=32.0 / 0.6, clearance_map=np.ones((20, 20), dtype=np.float32),
            pose=pose, resolved_density=MapCheckpointDensity.LOW, fixed_camera=True, prefer_navmesh=False,
            standby_sec=0.0, anc0_yaw_known=True, precision_final_approach=False, max_leg_sec=30.0,
            cal={}, clock_fn=lambda: clock_t[0],
        )
        st = mg_mod._GotoLegState(
            active_seq=1, tx=500.0, ty=320.0,
            cur_path=WeightedPath(waypoints=(WeightedWaypoint(200.0, 320.0), WeightedWaypoint(500.0, 320.0)), total_cost=5.0, reachable=True),
            goal_xy=(500.0, 320.0), wp_idx=1, reached_count=0,
            leg_start_t=0.0, last_tick_t=0.0, last_poll_t=0.0, last_progress_log_t=0.0,
            sprint_since=None, jumper=JumpThrottler(), step_timing=MotionProfile().step_execution_timing(),
            jump_prompt_latched=False, stall_det=StallDetector(), lk_monitor=SparseLkMotionMonitor(),
            speed_est=mg_mod.OnlineSpeedEstimator(), anchor_ref_xy=(200.0, 320.0), yaw_vector_calibrated=True,
            last_body_yaw_deg=90.0, prev_elev_m=None, prev_frame=fake_fr, standby_until=None,
        )
        return ctx, st

    dummy_eval = AirWallAssessment(
        kind=BarrierKind.SUSPECTED_AIR_WALL,
        suppress_jump=True,
        barrier=None,
        suggested_probe_bearings_deg=(),
        same_wall_hits=1,
        should_abort_unreachable=False,
        reason="test",
    )
    retarget_payload = {"seq": 888, "island_id": "fin_approach_island", "x": 120.0, "y": 140.0}
    orig_plan = mg_mod._plan_goto_route

    # 1. 同时存在 needs_relocate=True 与 retarget_cmd：必须先重定位至 (200, 265)，再从新位姿规划新目标 (120, 140)
    ctx1, st1 = _make_pair()
    plan_starts: list[tuple[tuple[float, float], tuple[float, float]]] = []
    monkeypatch.setattr(
        mg_mod,
        "_locate_player_anchor",
        lambda *_a, **_kw: SimpleNamespace(x=200.0, y=265.0, yaw_deg=0.0, yaw_known=True, confidence=0.95),
    )
    monkeypatch.setattr(
        mg_mod,
        "_plan_goto_route",
        lambda c, s, gx, gy, tag="": (plan_starts.append(((c.pose.x, c.pose.y), (gx, gy))), orig_plan(c, s, gx, gy, tag))[1],
    )
    probe_both = mg_mod._AirWallProbeResult(
        assessment=dummy_eval,
        retarget_cmd=retarget_payload,
        stopped=False,
        probe_moved=False,
        needs_relocate=True,
    )
    handled1, moved1, abort1 = mg_mod._finalize_air_wall_probe_result(
        ctx1, st1, probe_both, pre_anchor_xy=(200.0, 320.0), preserve_camera_yaw=True,
    )
    assert handled1 is True and moved1 is True and abort1 is None
    assert st1.active_seq == 888 and (st1.tx, st1.ty) == (120.0, 140.0)
    assert plan_starts and abs(plan_starts[0][0][1] - 265.0) <= 1.0 and plan_starts[0][1] == (120.0, 140.0)

    # 2. needs_relocate=True 且重定位返回 None（含同时改点）：保留最新目标，绝不拿旧位姿调 _plan_goto_route，返回 probe_relocate_failed
    ctx2, st2 = _make_pair()
    plan_starts.clear()
    monkeypatch.setattr(mg_mod, "_locate_player_anchor", lambda *_a, **_kw: None)
    handled2, _, abort2 = mg_mod._finalize_air_wall_probe_result(
        ctx2, st2, probe_both, pre_anchor_xy=(200.0, 320.0), preserve_camera_yaw=True,
    )
    assert handled2 is True
    assert st2.active_seq == 888 and (st2.tx, st2.ty) == (120.0, 140.0)
    assert len(plan_starts) == 0
    assert abort2 is not None and abort2.succeeded is False and abort2.reason == "probe_relocate_failed"

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from obsyc.agent.action.minimap_goto import _ChordExecOutcome, run_minimap_goto
from obsyc.agent.navigation.air_wall import (
    BarrierKind,
    DynamicAirWallTracker,
    DynamicBarrierSegment,
    stamp_barriers_onto_grid,
)
from obsyc.agent.navigation.game_cache import NavPolygon, WorldGrid
from obsyc.agent.navigation.island_cache import IslandCacheStore
from obsyc.agent.navigation.map_objects import MapObjectResult
from obsyc.agent.navigation.navmesh_planner import NavMeshGraph, plan_navmesh_path
from obsyc.agent.navigation.terrain_cost import (
    TERRAIN_BUILDING,
    TERRAIN_FLAT,
    TERRAIN_RIVER_NARROW,
)
from obsyc.agent.navigation.weighted_grid import WeightedTraversableGrid, weighted_astar_plan


def _rect_poly(x0: float, z0: float, x1: float, z1: float, y: float = 0.0) -> NavPolygon:
    return NavPolygon(((x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1)), flags=1)


def test_air_wall_tracker_disambiguates_jump_prompt_known_terrain_point_and_linear_wall() -> None:
    tracker = DynamicAirWallTracker(max_confirmed_rehits=2)

    # 1. 画面跳跃键已亮起 -> 属真实可跳台阶，绝不误判为空气墙，且不抑制跳跃。
    ev_jump = tracker.assess_stall(
        pos_xz=(0.0, 0.0),
        desired_dir_xz=(0.0, 1.0),
        hold_duration_s=1.0,
        actual_forward_disp_m=0.05,
        jump_prompt_visible=True,
        ahead_walkable=True,
        ahead_height_delta_m=0.0,
    )
    assert ev_jump.kind == BarrierKind.KNOWN_TERRAIN
    assert not ev_jump.suppress_jump
    assert tracker.barriers == ()

    # 2. 缓存前方已知高差/建筑/河道且未亮跳跃键 -> 已知地形阻挡，抑制盲跳但不创建空气墙切片。
    for ahead_kw in (
        {"ahead_height_delta_m": 0.60},
        {"ahead_terrain_code": TERRAIN_BUILDING},
        {"ahead_terrain_code": TERRAIN_RIVER_NARROW},
        {"ahead_walkable": False},
        {"ahead_coverage": 0.50},
    ):
        ev_known = tracker.assess_stall(
            pos_xz=(0.0, 0.0),
            desired_dir_xz=(0.0, 1.0),
            hold_duration_s=1.0,
            actual_forward_disp_m=0.02,
            jump_prompt_visible=False,
            **ahead_kw,
        )
        assert ev_known.kind == BarrierKind.KNOWN_TERRAIN
        assert ev_known.suppress_jump
    assert tracker.barriers == ()

    # 3. 平地高覆盖无已知障碍且未亮跳跃键 -> 初次停滞判 SUSPECTED_AIR_WALL 并给出 ±55° 侧向探墙角。
    ev_sus = tracker.assess_stall(
        pos_xz=(2.0, 10.0),
        desired_dir_xz=(0.0, 1.0),
        hold_duration_s=1.1,
        actual_forward_disp_m=0.03,
        jump_prompt_visible=False,
        ahead_walkable=True,
        ahead_height_delta_m=0.0,
        ahead_coverage=1.0,
        ahead_terrain_code=TERRAIN_FLAT,
    )
    assert ev_sus.kind == BarrierKind.SUSPECTED_AIR_WALL
    assert ev_sus.suppress_jump
    assert ev_sus.barrier is not None
    assert len(ev_sus.suggested_probe_bearings_deg) == 2
    assert not ev_sus.should_abort_unreachable

    # 4. 侧向探墙绕过（点状树/家具）：横移 0.85 m 后向北推进 0.60 m 畅通 -> 降级为 POINT_OBSTACLE，不扩宽。
    ev_pt = tracker.record_lateral_probe(
        start_xz=(2.0, 10.0),
        after_lateral_xz=(2.85, 10.0),
        after_push_xz=(2.85, 10.60),
        blocked_dir_xz=(0.0, 1.0),
        push_stalled=False,
        jump_prompt_visible=False,
    )
    assert ev_pt.kind == BarrierKind.POINT_OBSTACLE
    assert ev_pt.barrier is not None
    assert ev_pt.barrier.half_width_m <= 0.70

    # 5. 新位置遭遇纯平地线性空气墙：横移 0.90 m 后向北推进依然停滞在同一条直线 -> 升级 CONFIRMED_AIR_WALL 并加宽。
    ev_sus2 = tracker.assess_stall(
        pos_xz=(6.0, 20.0),
        desired_dir_xz=(0.0, 1.0),
        hold_duration_s=1.0,
        actual_forward_disp_m=0.02,
        jump_prompt_visible=False,
    )
    assert ev_sus2.kind == BarrierKind.SUSPECTED_AIR_WALL
    ev_conf = tracker.record_lateral_probe(
        start_xz=(6.0, 20.0),
        after_lateral_xz=(6.90, 20.0),
        after_push_xz=(6.90, 20.04),
        blocked_dir_xz=(0.0, 1.0),
        push_stalled=True,
        jump_prompt_visible=False,
    )
    assert ev_conf.kind == BarrierKind.CONFIRMED_AIR_WALL
    assert ev_conf.barrier is not None
    assert ev_conf.barrier.half_width_m >= 1.90
    assert not ev_conf.should_abort_unreachable

    # 6. 同段寻路再次撞到该已确证空气墙 -> should_abort_unreachable=True 触发早停。
    ev_rehit = tracker.assess_stall(
        pos_xz=(7.8, 20.05),
        desired_dir_xz=(0.0, 1.0),
        hold_duration_s=0.95,
        actual_forward_disp_m=0.01,
        jump_prompt_visible=False,
    )
    assert ev_rehit.kind == BarrierKind.CONFIRMED_AIR_WALL
    assert ev_rehit.should_abort_unreachable


def test_dynamic_barriers_block_navmesh_and_weighted_grid_replanning() -> None:
    # 1. 3D NavMesh 单多边形与多边形通道均受 blocked_barriers 拦截。
    polys = [
        _rect_poly(0.0, 0.0, 4.0, 4.0, y=0.0),
        _rect_poly(0.0, 4.0, 4.0, 8.0, y=0.0),
    ]
    g = NavMeshGraph.from_polygons(polys, allow_step_portals=False)
    assert plan_navmesh_path(g, (2.0, 1.5), (2.0, 6.5)).reachable

    wall = DynamicBarrierSegment(
        center_xz=(2.0, 4.0),
        normal_xz=(0.0, 1.0),
        tangent_xz=(-1.0, 0.0),
        half_width_m=2.5,
        thickness_m=0.60,
        kind=BarrierKind.CONFIRMED_AIR_WALL,
        hits=2,
    )
    p_blocked = plan_navmesh_path(g, (2.0, 1.5), (2.0, 6.5), blocked_barriers=(wall,))
    assert not p_blocked.reachable
    # 单多边形内部被空气墙横切同样不可直穿
    p_single_blocked = plan_navmesh_path(
        NavMeshGraph.from_polygons([_rect_poly(0.0, 0.0, 4.0, 8.0, y=0.0)], allow_step_portals=False),
        (2.0, 1.5),
        (2.0, 6.5),
        blocked_barriers=(wall,),
    )
    assert not p_single_blocked.reachable

    # 2. 栅格 A* 写入动态禁行切片后自动生成新副本并阻断横跨通路。
    wg = WorldGrid(gx_min=320, gz_min=128, width=12, height=12, meters_per_cell=0.6)
    grid = WeightedTraversableGrid(
        cost=np.ones((12, 12), dtype=np.float32),
        jump_mask=np.zeros((12, 12), dtype=np.uint8),
        terrain_code=np.full((12, 12), TERRAIN_FLAT, dtype=np.uint8),
        resolution_px=32,
        pano_w=12 * 32,
        pano_h=12 * 32,
    )
    start_px = grid.cell_to_world(6, 9)
    goal_px = grid.cell_to_world(6, 2)
    assert weighted_astar_plan(grid, start_px, goal_px, simplify=False).reachable

    wall_wx, wall_wz = wg.continuous_cell_to_world(6.0, 5.5)
    grid_wall = DynamicBarrierSegment(
        center_xz=(wall_wx, wall_wz),
        normal_xz=(0.0, 1.0),
        tangent_xz=(-1.0, 0.0),
        half_width_m=6.0,
        thickness_m=0.80,
        kind=BarrierKind.CONFIRMED_AIR_WALL,
        hits=2,
    )
    stamped = stamp_barriers_onto_grid(grid, wg, (grid_wall,))
    assert stamped is not grid
    assert grid.is_walkable(6, 5)  # 不原地篡改原栅格
    assert not stamped.is_walkable(6, 5)
    assert not weighted_astar_plan(stamped, start_px, goal_px, simplify=False).reachable


def test_minimap_goto_aborts_cleanly_on_confirmed_flat_air_wall_without_jumping(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """端到端模拟纯平地隐形空气墙：侧向探墙确证后立即干净中止且全程 0 次盲按跳跃键。"""
    import obsyc.agent.action.minimap_goto as mg_mod

    cache_root = tmp_path / "cache"
    store = IslandCacheStore(cache_root / "islands")
    island_id = "airwall_test_island"
    gh, gw = 16, 16
    res_px = 32
    pano = np.full((gh * res_px, gw * res_px, 3), (120, 160, 110), dtype=np.uint8)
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
        "planet_name": "空气墙测试星",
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

    # 起点 (8, 10) 向北目标 (8, 3)，但 y<=10*32 处存在横贯全岛的纯平地隐形空气墙，M 图始终原地不动。
    start_px = grid.cell_to_world(8, 10)
    goal_px = grid.cell_to_world(8, 3)
    monkeypatch.setattr(
        mg_mod,
        "_locate_player_anchor",
        lambda *a, **kw: SimpleNamespace(x=start_px[0], y=start_px[1], yaw_deg=0.0, yaw_known=True, confidence=0.95),
    )
    monkeypatch.setattr(mg_mod, "pitch_to_top_down", lambda *a, **kw: None)
    monkeypatch.setattr(mg_mod, "has_jump_prompt", lambda *a, **kw: False)

    fake_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    chord_calls: list[tuple[float, float]] = []

    def _fake_chord(_rt, _drv, *, rel_yaw_deg: float, distance_m: float, **_kw) -> _ChordExecOutcome:
        chord_calls.append((rel_yaw_deg, distance_m))
        # 向北推进（|rel_yaw| < 35°）撞空气墙停滞；侧向探墙（|rel_yaw| >= 35°）顺畅横移 0.85 m。
        norm_rel = ((rel_yaw_deg + 180.0) % 360.0) - 180.0
        if abs(norm_rel) < 35.0:
            return _ChordExecOutcome(
                executed_m=0.05,
                effective_move_s=0.02,
                elapsed_s=0.95,
                stalled=True,
                stall_forward_m=0.02,
                wall_hits=2,
                prompt_seen=False,
                last_frame=fake_frame,
            )
        return _ChordExecOutcome(
            executed_m=distance_m,
            effective_move_s=distance_m / 2.9,
            elapsed_s=0.35,
            stalled=False,
            stall_forward_m=distance_m,
            wall_hits=0,
            prompt_seen=False,
            last_frame=fake_frame,
            motion_verified=True,
        )

    monkeypatch.setattr(mg_mod, "_execute_modulated_chord", _fake_chord)

    logs: list[str] = []
    space_presses: list[object] = []

    class _FakeAdapter:
        bindings = {"jump": "space"}

        def _down(self, key: object) -> None:
            if key == "space":
                space_presses.append(key)

        def _up(self, _key: object) -> None:
            pass

    class _FakeDriver:
        adapter = _FakeAdapter()
        sprint_controller = SimpleNamespace(is_active=lambda _f: False)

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
    assert not res.succeeded
    assert res.reason == "target_unreachable_air_wall"
    assert space_presses == []
    assert any("[空气墙确证]" in m for m in logs)
    assert any("[空气墙中止]" in m for m in logs)


def test_navmesh_barrier_inside_goal_polygon_blocks_and_reroutes_around_unblocked_side() -> None:
    """墙体位于目标多边形内部时：单入口必须判不可达；若存在未受阻的另一入口，应自动绕入且末段零穿墙。"""
    # 1. 单入口双多边形通道：墙体完全横切在目标多边形 poly1 内部（最后门户中点 z=4.0 与目标 z=7.0 之间）
    g_single = NavMeshGraph.from_polygons(
        [_rect_poly(0.0, 0.0, 4.0, 4.0, y=0.0), _rect_poly(0.0, 4.0, 4.0, 8.0, y=0.0)],
        allow_step_portals=False,
    )
    wall_in_goal = DynamicBarrierSegment(
        center_xz=(2.0, 5.5),
        normal_xz=(0.0, 1.0),
        tangent_xz=(-1.0, 0.0),
        half_width_m=2.5,
        thickness_m=0.50,
        kind=BarrierKind.CONFIRMED_AIR_WALL,
        hits=2,
    )
    p_cut = plan_navmesh_path(g_single, (2.0, 1.5), (2.0, 7.0), blocked_barriers=(wall_in_goal,))
    assert not p_cut.reachable

    # 2. 环形四多边形：目标多边形 poly_goal=(4..8, 4..8) 同时有南入口 (4..8, 4) 与西入口 (4, 4..8)；
    #    墙体位于目标多边形内部南侧（仅挡住南入口 -> (6.5, 6.8)，不挡西入口 -> (6.5, 6.8)）。
    polys_ring = [
        _rect_poly(4.0, 0.0, 8.0, 4.0, y=0.0),  # 南起点块
        _rect_poly(0.0, 0.0, 4.0, 4.0, y=0.0),  # 西南绕行块
        _rect_poly(0.0, 4.0, 4.0, 8.0, y=0.0),  # 西北绕行块
        _rect_poly(4.0, 4.0, 8.0, 8.0, y=0.0),  # 目标块（东西南侧联通）
    ]
    g_ring = NavMeshGraph.from_polygons(polys_ring, allow_step_portals=False)
    wall_south_side = DynamicBarrierSegment(
        center_xz=(6.5, 5.2),
        normal_xz=(0.0, 1.0),
        tangent_xz=(-1.0, 0.0),
        half_width_m=1.4,
        thickness_m=0.45,
        kind=BarrierKind.CONFIRMED_AIR_WALL,
        hits=2,
    )
    p_reroute = plan_navmesh_path(g_ring, (6.0, 2.0), (6.5, 6.8), blocked_barriers=(wall_south_side,))
    assert p_reroute.reachable
    # 最终输出所有相邻路点连线均不得与目标多边形内部的墙体相交
    for i in range(len(p_reroute.waypoints) - 1):
        a = (p_reroute.waypoints[i].x, p_reroute.waypoints[i].z)
        b = (p_reroute.waypoints[i + 1].x, p_reroute.waypoints[i + 1].z)
        assert not wall_south_side.intersects_segment(a, b, margin_m=0.04)


def test_navmesh_ssfa_funnel_push_and_simplify_never_cut_through_dynamic_barrier() -> None:
    """L 形宽走廊内角放空气墙：门户中点折线安全绕行，但 SSFA 拉直会切角穿墙时，最终路径须保持零穿墙。"""
    polys_l = [
        _rect_poly(0.0, 0.0, 4.0, 4.0, y=0.0),   # 西段
        _rect_poly(4.0, 0.0, 8.0, 4.0, y=0.0),   # 拐角块（门户中点 (4,2) -> (6,4) 远离 (4.2, 3.6)）
        _rect_poly(4.0, 4.0, 8.0, 8.0, y=0.0),   # 北段
    ]
    g_l = NavMeshGraph.from_polygons(polys_l, allow_step_portals=False)
    # 墙体紧贴内角 (4.15, 3.80)，位于 (2.0, 3.2) -> (4.6, 6.5) 的 SSFA 拉直切角连线上，但不挡门户中点折线 (2.0,3.2)->(4,2)->(6,4)->(4.6,6.5)
    corner_wall = DynamicBarrierSegment(
        center_xz=(4.15, 3.80),
        normal_xz=(0.7071, -0.7071),
        tangent_xz=(0.7071, 0.7071),
        half_width_m=0.55,
        thickness_m=0.45,
        kind=BarrierKind.CONFIRMED_AIR_WALL,
        hits=2,
    )
    # 先确认无障碍时的 SSFA 拉直路径确实会穿过 corner_wall，保证本测试覆盖真实的拉直切角穿墙路径。
    p_unconstrained = plan_navmesh_path(g_l, (2.0, 3.2), (4.6, 6.5), agent_radius_m=0.20, corner_push_clearance_m=0.10)
    assert p_unconstrained.reachable
    assert any(
        corner_wall.intersects_segment(
            (p_unconstrained.waypoints[i].x, p_unconstrained.waypoints[i].z),
            (p_unconstrained.waypoints[i + 1].x, p_unconstrained.waypoints[i + 1].z),
            margin_m=0.04,
        )
        for i in range(len(p_unconstrained.waypoints) - 1)
    )

    # 传入 blocked_barriers 后：最终输出路径（含拉直/推离/抽稀）所有段均不得穿过 corner_wall。
    p_safe = plan_navmesh_path(
        g_l,
        (2.0, 3.2),
        (4.6, 6.5),
        agent_radius_m=0.20,
        corner_push_clearance_m=0.10,
        blocked_barriers=(corner_wall,),
    )
    assert p_safe.reachable
    for i in range(len(p_safe.waypoints) - 1):
        a = (p_safe.waypoints[i].x, p_safe.waypoints[i].z)
        b = (p_safe.waypoints[i + 1].x, p_safe.waypoints[i + 1].z)
        assert not corner_wall.intersects_segment(a, b, margin_m=0.04)


def test_air_wall_rehit_no_center_drift_point_obstacle_stable_and_bypass_not_confirmed() -> None:
    """回归（C10/C11/C12）：重复撞击空气墙不漂移中心；点障同点复撞不重复探墙；已前推绕过障碍不误升空气墙。"""
    tracker = DynamicAirWallTracker()
    # 1. 先确证一条法向朝北 (0, 1) 的线性空气墙，再在同线多次重撞，中心 z 不得向前持续漂移
    tracker.assess_stall(
        pos_xz=(10.0, 20.0), desired_dir_xz=(0.0, 1.0), hold_duration_s=1.0,
        actual_forward_disp_m=0.0, jump_prompt_visible=False,
    )
    ev1 = tracker.assess_stall(
        pos_xz=(11.0, 20.0), desired_dir_xz=(0.0, 1.0), hold_duration_s=1.0,
        actual_forward_disp_m=0.0, jump_prompt_visible=False,
    )
    assert ev1.kind == BarrierKind.CONFIRMED_AIR_WALL and ev1.barrier is not None
    z0 = ev1.barrier.center_xz[1]
    for _ in range(4):
        ev_re = tracker.assess_stall(
            pos_xz=(10.5, 20.0), desired_dir_xz=(0.0, 1.0), hold_duration_s=1.0,
            actual_forward_disp_m=0.0, jump_prompt_visible=False,
        )
        assert ev_re.barrier is not None
        assert abs(ev_re.barrier.center_xz[1] - z0) <= 0.05

    # 2. 点状障碍同点复撞必须维持 POINT_OBSTACLE 且不重新建议侧向探墙
    t_pt = DynamicAirWallTracker()
    t_pt.assess_stall(
        pos_xz=(5.0, 5.0), desired_dir_xz=(0.0, 1.0), hold_duration_s=1.0,
        actual_forward_disp_m=0.0, jump_prompt_visible=False,
    )
    ev_bypass = t_pt.record_lateral_probe(
        start_xz=(5.0, 5.0), after_lateral_xz=(5.8, 5.0), after_push_xz=(5.8, 5.6),
        blocked_dir_xz=(0.0, 1.0), push_stalled=False, jump_prompt_visible=False,
    )
    assert ev_bypass.kind == BarrierKind.POINT_OBSTACLE
    ev_pt_rehit = t_pt.assess_stall(
        pos_xz=(5.02, 5.0), desired_dir_xz=(0.0, 1.0), hold_duration_s=1.0,
        actual_forward_disp_m=0.0, jump_prompt_visible=False,
    )
    assert ev_pt_rehit.kind == BarrierKind.POINT_OBSTACLE
    assert ev_pt_rehit.suggested_probe_bearings_deg == ()

    # 3. 探墙横移后前推超过 max_stall_disp_m（例如 0.55m）即便末段轻蹭 push_stalled=True，也不得误判成空气墙
    t_by = DynamicAirWallTracker()
    t_by.assess_stall(
        pos_xz=(2.0, 2.0), desired_dir_xz=(0.0, 1.0), hold_duration_s=1.0,
        actual_forward_disp_m=0.0, jump_prompt_visible=False,
    )
    ev_moved = t_by.record_lateral_probe(
        start_xz=(2.0, 2.0), after_lateral_xz=(2.8, 2.0), after_push_xz=(2.8, 2.55),
        blocked_dir_xz=(0.0, 1.0), push_stalled=True, jump_prompt_visible=False,
    )
    assert ev_moved.kind != BarrierKind.CONFIRMED_AIR_WALL

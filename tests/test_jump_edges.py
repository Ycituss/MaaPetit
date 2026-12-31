"""高度阶梯过滤 + 跳跃边（`jump_edges`）与生产 A* 集成的最小闭环测试。

覆盖：0.6 m 台阶必须跳、1.2 m 台阶不可跳（保守）、抽稀不能跨台阶、
高度不可用时优雅退回纯 2D、npz 往返保留高程与跳边。
"""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for p in (str(ROOT), str(ROOT / "agent")):
    if p not in sys.path:
        sys.path.insert(0, p)

from obsyc.agent.navigation.jump_edges import (  # noqa: E402
    JUMP_DOWN_MAX, JUMP_UP_MAX, WALK_STEP_TOL, HeightTerrain, build_grid_terrain, build_jump_edges,
)
from obsyc.agent.navigation.weighted_grid import (  # noqa: E402
    TERRAIN_FLAT, WeightedTraversableGrid, weighted_astar_plan,
)


def _two_level_grid(level_m: float = 0.6, gh: int = 21, gw: int = 41) -> tuple[WeightedTraversableGrid, np.ndarray]:
    """左半低地、右半一个 `level_m` 高的台地，中间一条笔直台阶（0.6 m/格）。"""
    cost = np.ones((gh, gw), dtype=np.float32)
    grid = WeightedTraversableGrid(
        cost=cost, jump_mask=np.zeros((gh, gw), dtype=np.uint8),
        terrain_code=np.full((gh, gw), TERRAIN_FLAT, dtype=np.uint8),
        resolution_px=1, pano_w=gw, pano_h=gh,
    )
    height = np.zeros((gh, gw), dtype=np.float32)
    height[:, gw // 2 :] = np.float32(level_m)
    return grid, height


def _attach(grid: WeightedTraversableGrid, height: np.ndarray) -> None:
    walk = np.isfinite(grid.cost)
    grid.terrain = build_grid_terrain(height, walkable=walk, nav_walkable=walk, grid_shape=grid.shape,
                                      cell_meters=0.6)


class JumpEdgeTests(unittest.TestCase):
    def test_single_level_step_becomes_jump(self) -> None:
        grid, height = _two_level_grid(0.6)
        _attach(grid, height)
        self.assertIsNotNone(grid.terrain)
        path = weighted_astar_plan(grid, (5.5, 10.5), (35.5, 10.5), simplify=True)
        self.assertTrue(path.reachable)
        self.assertGreaterEqual(sum(1 for wp in path.waypoints if wp.jump), 1)
        # 跳边方向：仅上跳 1 层（0.33~0.93 m）
        ups = [e for e in grid.terrain.jumps.edges
               if float(height[e[1] // grid.shape[1], e[1] % grid.shape[1]]) >
               float(height[e[0] // grid.shape[1], e[0] % grid.shape[1]])]
        self.assertGreater(len(ups), 0)
        for u, v in ups:
            dh = float(height[v // grid.shape[1], v % grid.shape[1]]) - \
                 float(height[u // grid.shape[1], u % grid.shape[1]])
            self.assertLessEqual(dh, JUMP_UP_MAX + 1e-6)

    def test_single_level_step_down_becomes_jump(self) -> None:
        """实机验证 0.6m 跌落亦需按跳跃越过：下台阶应生成 _KIND_DOWN 跳边并标记 wp.jump。"""
        grid, height = _two_level_grid(0.6)
        _attach(grid, height)
        self.assertIsNotNone(grid.terrain)
        path = weighted_astar_plan(grid, (35.5, 10.5), (5.5, 10.5), simplify=True)
        self.assertTrue(path.reachable)
        self.assertGreaterEqual(sum(1 for wp in path.waypoints if wp.jump), 1)
        downs = [
            e for e in grid.terrain.jumps.edges
            if float(height[e[1] // grid.shape[1], e[1] % grid.shape[1]]) <
            float(height[e[0] // grid.shape[1], e[0] % grid.shape[1]])
        ]
        self.assertGreater(len(downs), 0)
        for u, v in downs:
            dh = float(height[v // grid.shape[1], v % grid.shape[1]]) - \
                 float(height[u // grid.shape[1], u % grid.shape[1]])
            self.assertLess(dh, -WALK_STEP_TOL)
            self.assertGreaterEqual(dh, -JUMP_DOWN_MAX - 1e-6)

    def test_two_level_step_is_not_jumpable_up(self) -> None:
        grid, height = _two_level_grid(1.2)
        _attach(grid, height)
        path = weighted_astar_plan(grid, (5.5, 10.5), (35.5, 10.5), simplify=False)
        self.assertFalse(path.reachable, "1.2 m 台地不允许上跳（jump_up_levels=1）")

    def test_no_terrain_reproduces_2d_walk_over_step(self) -> None:
        grid, _height = _two_level_grid(0.6)
        path = weighted_astar_plan(grid, (5.5, 10.5), (35.5, 10.5), simplify=False)
        self.assertTrue(path.reachable)
        self.assertEqual(sum(1 for wp in path.waypoints if wp.jump), 0)

    def test_simplification_never_collapses_across_step(self) -> None:
        grid, height = _two_level_grid(0.6)
        _attach(grid, height)
        path = weighted_astar_plan(grid, (5.5, 8.5), (35.5, 8.5), simplify=True)
        self.assertTrue(path.reachable)
        cells = [grid.world_to_cell(wp.x, wp.y) for wp in path.waypoints]
        jumps = grid.terrain.jumps.edges
        gw = grid.shape[1]
        for a, b in zip(cells, cells[1:]):
            if (a[1] * gw + a[0], b[1] * gw + b[0]) in jumps:
                continue
            dh = float(height[b[1], b[0]]) - float(height[a[1], a[0]])
            self.assertLessEqual(abs(dh), WALK_STEP_TOL + 1e-6, f"抽稀跨台阶 {a}->{b} dh={dh}")

    def test_nan_heights_degrade_to_2d(self) -> None:
        grid, height = _two_level_grid(0.6)
        nan_h = np.full_like(height, np.nan)
        self.assertIsNone(
            build_grid_terrain(nan_h, walkable=np.isfinite(grid.cost), grid_shape=grid.shape, cell_meters=0.6)
        )
        grid.terrain = None
        self.assertTrue(weighted_astar_plan(grid, (5.5, 10.5), (35.5, 10.5)).reachable)

    def test_world_jump_edges_are_conservative(self) -> None:
        height = np.zeros((30, 30), dtype=np.float32)
        height[:, 15:] = 0.6                    # 一层台地
        height[:3, :] = 2.4                     # 北侧高崖（2 层以上，禁止上跳）
        walk = np.ones((30, 30), dtype=bool)
        walk[10, :] = False                     # 一条 1 格缝（当前 gap_max=1 不产生跨缝边）
        edges = build_jump_edges(height, walk)
        dh = height[edges.v // 30, edges.v % 30] - height[edges.u // 30, edges.u % 30]
        self.assertGreater(len(edges), 0)
        self.assertTrue(np.all(dh <= JUMP_UP_MAX + 1e-6))
        self.assertTrue(np.all(dh >= -JUMP_DOWN_MAX - 1e-6))
        # 崖顶（2 层以上）不允许作为上跳落点
        self.assertFalse(np.any((dh > WALK_STEP_TOL) & (edges.v // 30 < 3)))

    def test_npz_roundtrip_keeps_terrain(self) -> None:
        grid, height = _two_level_grid(0.6)
        _attach(grid, height)
        with tempfile.TemporaryDirectory() as td:
            p = grid.save(Path(td) / "grid.npz")
            back = WeightedTraversableGrid.load(p)
        self.assertIsNotNone(back.terrain)
        self.assertTrue(np.array_equal(back.terrain.height, grid.terrain.height, equal_nan=True))
        self.assertEqual(back.terrain.jumps.edges, grid.terrain.jumps.edges)
        self.assertAlmostEqual(back.terrain.cell_meters, 0.6, places=6)

    def test_height_terrain_step_ok(self) -> None:
        t = HeightTerrain(np.zeros((2, 2), dtype=np.float32), 0.6)
        self.assertTrue(t.step_ok(0.0, WALK_STEP_TOL))
        self.assertTrue(t.step_ok(0.30, 0.0))        # 缓坡下落（<=0.33m）可直接走
        self.assertFalse(t.step_ok(0.0, 0.61))
        self.assertFalse(t.step_ok(0.6, 0.0))        # 实机确认：下落 1 层（0.6m）亦需跳跃，不可直接走下
        self.assertFalse(t.step_ok(1.2, 0.0))        # 下落 2 层不可走
        self.assertTrue(t.step_ok(np.nan, 0.6))      # 未知高度不阻塞

    def test_blocked_edges_exclude_terrain_jump_edges_and_detour(self) -> None:
        """临时封边必须同时过滤地形跳边：封禁中路台阶跳边后自动绕行邻行，全封禁则不可达。"""
        grid, height = _two_level_grid(0.6, gh=9, gw=16)
        _attach(grid, height)
        assert grid.terrain is not None and grid.terrain.jumps is not None
        step_x = 16 // 2  # 台阶位于 col 7 -> col 8
        p_direct = weighted_astar_plan(grid, (2.5, 4.5), (13.5, 4.5), simplify=False)
        self.assertTrue(p_direct.reachable)
        direct_cells = [grid.world_to_cell(w.x, w.y) for w in p_direct.waypoints]
        self.assertIn((step_x - 1, 4), direct_cells)
        self.assertIn((step_x, 4), direct_cells)

        # 封禁第 4 行的跨台阶跳边（含相邻对角跳边），规划必须绕道其他行
        blocked_row4 = {
            ((step_x - 1, 4), (step_x, r))
            for r in (3, 4, 5)
            if 0 <= r < 9
        }
        p_detour = weighted_astar_plan(
            grid, (2.5, 4.5), (13.5, 4.5), blocked_edges=blocked_row4, simplify=False
        )
        self.assertTrue(p_detour.reachable)
        detour_pairs = list(
            zip(
                [grid.world_to_cell(w.x, w.y) for w in p_detour.waypoints],
                [grid.world_to_cell(w.x, w.y) for w in p_detour.waypoints[1:]],
            )
        )
        for edge in blocked_row4:
            self.assertNotIn(edge, detour_pairs)

        # 封禁整条台阶上所有跳边，必须返回不可达
        gw = grid.shape[1]
        all_jump_edges = {
            ((u % gw, u // gw), (v % gw, v // gw))
            for (u, v) in grid.terrain.jumps.edges
        }
        p_none = weighted_astar_plan(
            grid, (2.5, 4.5), (13.5, 4.5), blocked_edges=all_jump_edges, simplify=False
        )
        self.assertFalse(p_none.reachable)

    def test_simplify_respects_blocked_diagonal_edges(self) -> None:
        """封禁对角边时，simplify=True 的视线抽稀不得把绕行路径重新拉直穿回被封禁斜边。"""
        from obsyc.agent.navigation.weighted_grid import _has_flat_los

        grid, _ = _two_level_grid(0.0, gh=8, gw=8)
        blocked_diag = {((2, 2), (3, 3))}
        self.assertFalse(_has_flat_los(grid, (1, 1), (4, 4), blocked_diag))
        self.assertFalse(_has_flat_los(grid, (2, 2), (3, 3), blocked_diag))
        path = weighted_astar_plan(
            grid,
            grid.cell_to_world(1, 1),
            grid.cell_to_world(5, 5),
            blocked_edges=blocked_diag,
            simplify=True,
        )
        self.assertTrue(path.reachable)
        # 抽稀后的每段直连视线都不应穿过被封禁斜边 ((2,2),(3,3))
        wp_cells = [grid.world_to_cell(w.x, w.y) for w in path.waypoints]
        for a_c, b_c in zip(wp_cells, wp_cells[1:]):
            self.assertTrue(_has_flat_los(grid, a_c, b_c, blocked_diag))

    def test_terrain_jump_expansion_rechecks_dynamic_barrier_landing_walkability(self) -> None:
        """动态封墙将跳边落点标为 inf 后，weighted_astar_plan 不得展开落到不可走格的跳边。"""
        from obsyc.agent.navigation.air_wall import BarrierKind, DynamicBarrierSegment, stamp_barriers_onto_grid
        from obsyc.agent.navigation.game_cache import WorldGrid

        grid, height = _two_level_grid(0.6, gh=9, gw=16)
        _attach(grid, height)
        wg = WorldGrid(gx_min=0, gz_min=0, width=16, height=9, meters_per_cell=0.6)
        # 在整条 x=8（台阶高侧落点列）贴一道横向空气墙，把整列落点都封为 inf
        wall_xz = wg.continuous_cell_to_world(8.5, 4.5)
        wall = DynamicBarrierSegment(
            center_xz=wall_xz,
            normal_xz=(1.0, 0.0),
            tangent_xz=(0.0, 1.0),
            half_width_m=6.0,
            thickness_m=0.6,
            kind=BarrierKind.CONFIRMED_AIR_WALL,
            hits=2,
        )
        stamped = stamp_barriers_onto_grid(grid, wg, (wall,), margin_m=0.15)
        # 确认落点列已被封为 inf
        self.assertTrue(bool(np.all(~np.isfinite(stamped.cost[:, 8]))))
        p_blocked = weighted_astar_plan(stamped, (2.5, 4.5), (13.5, 4.5), simplify=False)
        self.assertFalse(p_blocked.reachable)

        # 仅封中路 (8, 4) 单个落点格：必须绕行邻行台阶，绝不落到被封格 (8, 4)
        p_mid_xz = wg.continuous_cell_to_world(8.5, 4.5)
        small_wall = DynamicBarrierSegment(
            center_xz=p_mid_xz,
            normal_xz=(1.0, 0.0),
            tangent_xz=(0.0, 1.0),
            half_width_m=0.25,
            thickness_m=0.25,
            kind=BarrierKind.POINT_OBSTACLE,
            hits=1,
        )
        stamped_mid = stamp_barriers_onto_grid(grid, wg, (small_wall,), margin_m=0.05)
        self.assertFalse(bool(np.isfinite(stamped_mid.cost[4, 8])))
        p_detour = weighted_astar_plan(stamped_mid, (2.5, 4.5), (13.5, 4.5), simplify=False)
        self.assertTrue(p_detour.reachable)
        detour_cells = [stamped_mid.world_to_cell(w.x, w.y) for w in p_detour.waypoints]
        self.assertNotIn((8, 4), detour_cells)

    def test_legacy_grid_and_jump_edge_cache_auto_rebuild_on_rules_version_upgrade(self) -> None:
        """旧版 grid.npz 与 jump_edges.npz 缺规则版本（仅含上跳无单层下跳）加载时须自动重建新版跳边。"""
        import tempfile
        from pathlib import Path
        from obsyc.agent.navigation.jump_edges import (
            JUMP_RULES_VERSION,
            WorldJumpEdges,
            load_or_build_jump_edges,
        )

        grid, height = _two_level_grid(0.6, gh=9, gw=16)
        _attach(grid, height)
        assert grid.terrain is not None and grid.terrain.jumps is not None
        # 先验证正常 v2 缓存可上可下
        self.assertGreater(grid.terrain.jumps.kinds.get("down", 0), 0)

        with tempfile.TemporaryDirectory() as tmp:
            npz_path = Path(tmp) / "legacy_grid.npz"
            grid.save(npz_path)
            # 改写为旧版 v1 格式：删去 jump_rules_version 并移除全部下跳边（仅留上跳边）
            with np.load(npz_path, allow_pickle=False) as raw:
                payload = {k: raw[k] for k in raw.files if k != "jump_rules_version"}
            keep_up = payload["jump_kind"] == 0
            for k in ("jump_u", "jump_v", "jump_cost", "jump_kind"):
                payload[k] = payload[k][keep_up]
            np.savez_compressed(npz_path, **payload)

            reloaded = WeightedTraversableGrid.load(npz_path)
            self.assertIsNotNone(reloaded.terrain)
            assert reloaded.terrain is not None
            self.assertEqual(reloaded.terrain.rules_version, JUMP_RULES_VERSION)
            self.assertIsNotNone(reloaded.terrain.jumps)
            assert reloaded.terrain.jumps is not None
            self.assertGreater(reloaded.terrain.jumps.kinds.get("down", 0), 0)
            # 升级后高台 (13.5, 4.5) 必须能成功规划路径下跳回平地 (2.5, 4.5)
            p_down = weighted_astar_plan(reloaded, (13.5, 4.5), (2.5, 4.5), simplify=False)
            self.assertTrue(p_down.reachable)

            # 独立 jump_edges.npz 若使用旧版无 jv2: 前缀的 key，load_or_build_jump_edges 必须自动失效重建
            je_path = Path(tmp) / "jump_edges.npz"
            old_key = "legacy_nav:100:200"
            np.savez_compressed(
                je_path,
                key=np.frombuffer(old_key.encode("utf-8"), dtype=np.uint8),
                u=np.asarray([1], dtype=np.int32),
                v=np.asarray([2], dtype=np.int32),
                kind=np.asarray([0], dtype=np.int8),
                dh=np.asarray([0.6], dtype=np.float32),
            )
            rebuilt_calls = [0]

            def _builder() -> WorldJumpEdges:
                rebuilt_calls[0] += 1
                return WorldJumpEdges(
                    u=np.asarray([1, 2], dtype=np.int32),
                    v=np.asarray([2, 1], dtype=np.int32),
                    kind=np.asarray([0, 1], dtype=np.int8),
                    dh=np.asarray([0.6, -0.6], dtype=np.float32),
                )

            upgraded = load_or_build_jump_edges(je_path, old_key, _builder)
            self.assertEqual(rebuilt_calls[0], 1)
            self.assertEqual(len(upgraded), 2)
            # 再次按同一 key 加载命中新版缓存，不再重复构建
            cached_again = load_or_build_jump_edges(je_path, old_key, _builder)
            self.assertEqual(rebuilt_calls[0], 1)
            self.assertEqual(len(cached_again), 2)

            # 非 1:1 (16px 世界格 / 6px 导航格, cell_m=0.225m) 旧版 grid.npz 且台阶沿夹 1 导航格不可走缝隙：
            # rebuild_terrain_jumps 须先降采样回 0.6m 世界格再映射，完整恢复上下跳边且双向可达！
            from obsyc.agent.navigation.jump_edges import build_grid_terrain

            world_h = np.zeros((24, 24), dtype=np.float32)
            world_h[:, 12:] = 0.60
            nav_gh, nav_gw = 64, 64
            cell_m_fine = 0.6 * (24.0 / 64.0)  # 0.225 m
            fine_cost = np.ones((nav_gh, nav_gw), dtype=np.float32)
            fine_cost[:, 32] = np.inf  # 台阶沿 1 导航格宽不可走缝隙
            fine_terrain = build_grid_terrain(
                world_h, walkable=np.isfinite(fine_cost), grid_shape=(nav_gh, nav_gw), cell_meters=cell_m_fine,
            )
            assert fine_terrain is not None and fine_terrain.jumps is not None
            fine_grid = WeightedTraversableGrid(
                cost=fine_cost,
                jump_mask=np.zeros((nav_gh, nav_gw), dtype=np.uint8),
                terrain_code=np.zeros((nav_gh, nav_gw), dtype=np.uint8),
                resolution_px=6,
                pano_w=nav_gw * 6,
                pano_h=nav_gh * 6,
                terrain=fine_terrain,
            )
            fine_npz = Path(tmp) / "legacy_fine_grid.npz"
            fine_grid.save(fine_npz)
            with np.load(fine_npz, allow_pickle=False) as raw_f:
                fine_payload = {k: raw_f[k] for k in raw_f.files if k != "jump_rules_version"}
            keep_up_f = fine_payload["jump_kind"] == 0
            for k in ("jump_u", "jump_v", "jump_cost", "jump_kind"):
                fine_payload[k] = fine_payload[k][keep_up_f]
            np.savez_compressed(fine_npz, **fine_payload)

            reloaded_fine = WeightedTraversableGrid.load(fine_npz)
            self.assertIsNotNone(reloaded_fine.terrain)
            assert reloaded_fine.terrain is not None and reloaded_fine.terrain.jumps is not None
            self.assertGreater(reloaded_fine.terrain.jumps.kinds.get("up", 0), 0)
            self.assertGreater(reloaded_fine.terrain.jumps.kinds.get("down", 0), 0)
            self.assertTrue(
                weighted_astar_plan(reloaded_fine, reloaded_fine.cell_to_world(10, 32), reloaded_fine.cell_to_world(50, 32)).reachable
            )
            self.assertTrue(
                weighted_astar_plan(reloaded_fine, reloaded_fine.cell_to_world(50, 32), reloaded_fine.cell_to_world(10, 32)).reachable
            )


if __name__ == "__main__":
    unittest.main()

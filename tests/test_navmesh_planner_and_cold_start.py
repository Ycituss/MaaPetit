from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from obsyc.agent.action.minimap_goto import run_minimap_goto
from obsyc.agent.navigation.coordinates import IslandCoordinateMapper, IslandElevationProvider
from obsyc.agent.navigation.game_cache import NavPolygon, WorldGrid
from obsyc.agent.navigation.grid_diff_localizer import (
    GridDiffCalibrator,
    PHASE_LOCK_NAMEPLATE_FOOT_DY_NORM,
    PHASE_LOCK_NAMEPLATE_ROW_OFFSET_CELLS,
    resolve_cold_start_phase_lock_without_atlas,
)
from obsyc.agent.navigation.island_cache import IslandCacheStore
from obsyc.agent.navigation.map_objects import MapObjectResult
from obsyc.agent.navigation.map_player_locator import (
    MapOrangeArrowInfo,
    MapPlayerDetection,
    MapPlayerLocateFrameResult,
    MapPlayerLocateState,
    MapPlayerLocateSummary,
)
from obsyc.agent.navigation.navmesh_planner import NavMeshGraph, plan_navmesh_path
from obsyc.agent.navigation.terrain_cost import TERRAIN_FLAT, TERRAIN_WATER_DEEP
from obsyc.agent.navigation.weighted_grid import WeightedTraversableGrid


def _rect_poly(x0: float, z0: float, x1: float, z1: float, y: float = 0.0) -> NavPolygon:
    return NavPolygon(((x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1)), flags=1)


def test_navmesh_t_junction_ssfa_funnel_and_corner_clearance() -> None:
    """验证跨 tile T-junction 无缝连通、L 型拐角 SSFA 连续拉直且外推远离障碍墙角。"""
    # 构造宽 4m 的 L 型平地通道，并在 x=4 处故意制造 T-junction（左侧 1 个大矩形，右侧拆成 2 个小矩形）
    polys = [
        _rect_poly(0.0, 0.0, 4.0, 4.0, y=0.0),    # 入口西块
        _rect_poly(4.0, 0.0, 8.0, 2.0, y=0.0),    # 中段下块（与入口形成 T-junction）
        _rect_poly(4.0, 2.0, 8.0, 4.0, y=0.0),    # 中段上块
        _rect_poly(4.0, 4.0, 8.0, 8.0, y=0.0),    # 北伸臂（拐角内墙在 (4, 4)）
    ]
    g = NavMeshGraph.from_polygons(polys, allow_step_portals=False)
    assert g.polygon_count == 4
    assert g.walk_portal_count >= 6

    path = plan_navmesh_path(
        g,
        (1.0, 1.5),
        (6.0, 7.0),
        agent_radius_m=0.45,
        corner_push_clearance_m=0.58,
    )
    assert path.reachable
    assert path.jump_count == 0
    assert len(path.waypoints) >= 3
    # 拐点不得贴死在内墙角 (4.0, 4.0)，须保持安全净空 >= 0.40 m
    mid_wps = path.waypoints[1:-1]
    assert mid_wps
    for wp in mid_wps:
        assert wp.clearance_m >= 0.40
        assert math.hypot(wp.x - 4.0, wp.z - 4.0) >= 0.45

    # 验证可无损转换为实时预览 UI 使用的 WeightedPath
    wg = WorldGrid(gx_min=320, gz_min=128, width=64, height=64, meters_per_cell=0.6)
    mapper = IslandCoordinateMapper(world_grid=wg, cell_px=32.0)
    wpath = path.to_weighted_path(mapper)
    assert wpath.reachable
    assert len(wpath.waypoints) == len(path.waypoints)


def test_navmesh_bidirectional_step_portals_respect_physics_limits() -> None:
    """验证 0.6m 台阶双向可跳（上 1 层 / 下 2 层），但 2 层（1.2m）绝壁禁止上跳且允许下跳。"""
    polys = [
        _rect_poly(0.0, 0.0, 4.0, 4.0, y=0.0),     # L0 平地
        _rect_poly(4.2, 0.0, 8.2, 4.0, y=0.6),     # L1 台地（+0.6m：可上下跳）
        _rect_poly(8.4, 0.0, 12.4, 4.0, y=1.8),    # L3 高崖（相对 L1 +1.2m：禁止上跳，允许下跳）
    ]
    g = NavMeshGraph.from_polygons(polys, allow_step_portals=True)
    # L0 <-> L1 双向可达且必须带跳跃标记
    p_up = plan_navmesh_path(g, (2.0, 2.0), (6.2, 2.0), start_y_hint=0.0, goal_y_hint=0.6)
    assert p_up.reachable and p_up.jump_count == 1
    assert any(w.jump and w.jump_kind == "step_up" for w in p_up.waypoints)

    p_down = plan_navmesh_path(g, (6.2, 2.0), (2.0, 2.0), start_y_hint=0.6, goal_y_hint=0.0)
    assert p_down.reachable and p_down.jump_count == 1
    assert any(w.jump and w.jump_kind == "step_down" for w in p_down.waypoints)

    # L1 -> L3 (+1.2m > JUMP_UP_MAX=0.93m) 必须不可达
    p_too_high = plan_navmesh_path(g, (6.2, 2.0), (10.4, 2.0), start_y_hint=0.6, goal_y_hint=1.8)
    assert not p_too_high.reachable

    # L3 -> L1 (-1.2m <= JUMP_DOWN_MAX=1.53m) 可单跳落下
    p_drop2 = plan_navmesh_path(g, (10.4, 2.0), (6.2, 2.0), start_y_hint=1.8, goal_y_hint=0.6)
    assert p_drop2.reachable and p_drop2.jump_count == 1
    assert any(w.jump and w.jump_kind == "step_down" for w in p_drop2.waypoints)


def test_cold_start_zero_atlas_phase_lock_without_prior() -> None:
    """磁盘零全景、零先验（prior_cell=None）下，凭缓存海岸线几何 + 16×16 绿线相位锁准确锁死 chunk (<9cm)。"""
    wg = WorldGrid(gx_min=320, gz_min=128, width=128, height=96, meters_per_cell=0.6)
    # 构造一座形态独特的非对称半岛（陆地=暖白雪地，海洋=青蓝深海），确保各 chunk 轮廓唯一可辨
    tc = np.full((wg.height, wg.width), TERRAIN_WATER_DEEP, dtype=np.uint8)
    heights = np.full((wg.height, wg.width), np.nan, dtype=np.float32)
    tc[24:74, 34:96] = TERRAIN_FLAT
    heights[24:74, 34:96] = 0.0
    # 挖出西北海湾与东南峡湾，使半岛海岸轮廓极具辨识度
    tc[24:44, 34:54] = TERRAIN_WATER_DEEP
    heights[24:44, 34:54] = np.nan
    tc[52:74, 72:96] = TERRAIN_WATER_DEEP
    heights[52:74, 72:96] = np.nan
    # 抬升中部台地 (+0.6m)
    tc[34:56, 56:76] = TERRAIN_FLAT
    heights[34:56, 56:76] = 0.6

    # 渲染正交世界底图 (16 px/格)，雪地 BGR=(235, 240, 238)，台地偏暖白，深海青蓝 BGR=(155, 130, 52)
    ppc = 16
    world_img = np.full((wg.height * ppc, wg.width * ppc, 3), (155, 130, 52), dtype=np.uint8)
    land_mask_px = np.repeat(np.repeat(tc != TERRAIN_WATER_DEEP, ppc, axis=0), ppc, axis=1)
    world_img[land_mask_px] = (232, 238, 236)
    hi_mask_px = np.repeat(np.repeat(np.nan_to_num(heights, nan=-1.0) > 0.3, ppc, axis=0), ppc, axis=1)
    world_img[hi_mask_px] = (210, 224, 220)

    # 选在西北弯角边缘（清晰看见海岸线！）的真实位置
    true_u, true_v = 58.35, 36.70
    elev_m = 0.6
    elev_layers = elev_m / wg.meters_per_cell
    fh, fw = 720, 1280
    anchor_uv = (0.50, 0.43)
    ax_px, ay_px = anchor_uv[0] * fw, anchor_uv[1] * fh

    # 以正交 16 px/格（16 格 = 256 px，高 229 px）裁剪出当前最大倍率视口并叠加 16×16 绿线
    sx_c = 256.0 / 16.0
    sy_c = 229.0 / 16.0
    row_vis = true_v - 1.0 - 0.883 * elev_layers
    xs_grid = (np.arange(fw, dtype=np.float32) - ax_px) / sx_c + true_u
    ys_grid = (np.arange(fh, dtype=np.float32) - ay_px) / sy_c + row_vis
    map_x = np.broadcast_to((xs_grid * ppc)[None, :], (fh, fw)).astype(np.float32)
    map_y = np.broadcast_to((ys_grid * ppc)[:, None], (fh, fw)).astype(np.float32)
    plain = cv2.remap(world_img, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(155, 130, 52))
    grid_img = plain.copy()

    # 按世界整 16 格边界绘制荧光绿加载网格线
    for ku in range(0, wg.width + 1, 16):
        xp = int(round(ax_px + (ku - true_u) * sx_c))
        if 115 <= xp <= fw - 35:
            cv2.line(grid_img, (xp, 56), (xp, 530), (40, 235, 65), 2)
    for kv in range(0, wg.height + 1, 16):
        yp = int(round(ay_px + (kv - row_vis) * sy_c))
        if 56 <= yp <= 530:
            cv2.line(grid_img, (115, yp), (fw - 35, yp), (40, 235, 65), 2)

    elev_provider = IslandElevationProvider(
        terrain_height=heights,
        terrain_code=tc,
        world_grid_shape=(wg.height, wg.width),
    )
    res = resolve_cold_start_phase_lock_without_atlas(
        plain,
        grid_img,
        anchor_uv,
        world_grid=wg,
        elevation_provider=elev_provider,
        row_offset_cells=1.0,
    )
    assert res is not None
    assert res.stage == "cold_phase_lock"
    err_cells = math.hypot(res.point.col - true_u, res.point.row - true_v)
    assert err_cells < 0.20, f"cold start error too high: {err_cells:.4f} cells"


def test_snow_nameplate_lateral_bleed_guard_falls_back_x_to_player_pos(monkeypatch: pytest.MonkeyPatch) -> None:
    """铭牌框在雪地边缘被左侧树影拉宽导致 |plate_cx - player_pos_x| > 16px 时，横向回退 player_pos_x、纵向保留 plate_cy。"""
    import obsyc.agent.navigation.grid_diff_localizer as gdl

    wg = WorldGrid(gx_min=320, gz_min=128, width=128, height=96, meters_per_cell=0.6)
    mapper = IslandCoordinateMapper(world_grid=wg, cell_px=32.0, island_id="isl_guard")
    fh, fw = 720, 1280
    rng = np.random.default_rng(99)
    plain = cv2.GaussianBlur(rng.integers(100, 200, size=(fh, fw, 3), dtype=np.uint8), (5, 5), 1.0)
    grid_img = plain.copy()

    true_u, true_v = 62.50, 48.20
    # 模拟真实角色中心在 x=640.0，但左侧树影把铭牌框拉宽 60px -> plate_cx = 610.0（差 30px > 16px！）
    true_x_px = 640.0
    plate_cy_px = 280.0
    foot_y_px = plate_cy_px + PHASE_LOCK_NAMEPLATE_FOOT_DY_NORM * fh
    col_phase = true_u % 16.0
    row_phase = true_v % 16.0
    step_x, step_y = 256.0, 229.0
    x0 = true_x_px - (col_phase / 16.0) * step_x
    y0 = foot_y_px - (row_phase / 16.0) * step_y
    for xl in (x0 - step_x, x0, x0 + step_x, x0 + 2 * step_x):
        xi = int(round(xl))
        if 115 <= xi <= fw - 35:
            cv2.line(grid_img, (xi, 56), (xi, 530), (40, 235, 65), 2)
    for yl in (y0 - step_y, y0, y0 + step_y, y0 + 2 * step_y):
        yi = int(round(yl))
        if 56 <= yi <= 530:
            cv2.line(grid_img, (115, yi), (fw - 35, yi), (40, 235, 65), 2)

    det = MapPlayerDetection(
        state=MapPlayerLocateState.IN_VIEW,
        player_pos=(true_x_px, 315.0),
        nameplate_bbox=(550, int(plate_cy_px - 8), 120, 16),  # plate_cx=610 (偏移 -30px！), plate_cy=280
        orange_arrow=MapOrangeArrowInfo(
            bbox=(630, 310, 20, 16),
            centroid=(640.0, 318.0),
            tip=(630.0, 318.0),
            facing_vec=(-1.0, 0.0),
            facing_angle_deg=180.0,
            compass_heading_deg=270.0,
            area=200,
            base_len=20.0,
            height_len=14.0,
            solidity=0.92,
            mean_h=16.0,
            mean_s=180.0,
            mean_v=240.0,
            mean_lab_a=145.0,
            edge_sharpness=40.0,
            is_blurred=False,
            confidence=0.9,
        ),
        confidence=0.9,
    )
    monkeypatch.setattr(
        gdl,
        "locate_player_on_map_closed_loop",
        lambda *_a, **_kw: MapPlayerLocateSummary(
            succeeded=True,
            final_state=MapPlayerLocateState.IN_VIEW,
            message="ok",
            detection=det,
            pan_steps=1,
            elapsed_seconds=0.5,
            reached_boundary=False,
            frame=plain,
            zoomed_to_max=True,
        ),
    )
    cal = GridDiffCalibrator()
    monkeypatch.setattr(cal, "_capture_grid_toggle_pair", lambda *_a, **_kw: grid_img)

    rt = SimpleNamespace(stopped=False, capture=lambda: plain, log=lambda *_a, **_kw: None)
    pos = cal.calibrate(
        rt,
        cache_root=None,
        coord_mapper=mapper,
        prior_cell=(true_u + 2.0, true_v - 2.0),
        ensure_map_open=False,
        close_on_finish=False,
        toggle_load_grid=True,
    )
    assert pos is not None and pos.cell_xy is not None
    # 若未触发横向护栏会偏 30px (~1.88 格 = 113 cm)；触发后必须 < 0.12 格 (< 7 cm)！
    assert abs(pos.cell_xy[0] - true_u) < 0.12
    assert abs(pos.cell_xy[1] - true_v) < 0.12


def test_minimap_goto_cache_only_without_pano_and_fixed_camera(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """无 60 步拼接 pano.png（仅有缓存 grid.npz + meta.json）时，默认固定视角 8 向 WASD 正常抵达且 0 次转镜。"""
    cache_root = tmp_path / "cache"
    store = IslandCacheStore(cache_root / "islands")
    island_id = "cache_only_fixed_cam"
    cost = np.ones((16, 16), dtype=np.float32)
    jump = np.zeros((16, 16), dtype=np.uint8)
    tcode = np.full((16, 16), TERRAIN_FLAT, dtype=np.uint8)
    grid = WeightedTraversableGrid(cost=cost, jump_mask=jump, terrain_code=tcode, resolution_px=32, pano_w=512, pano_h=512)
    meta = {
        "island_id": island_id,
        "planet_name": "零全景测试星",
        "flat_rectified": True,
        "pano_w": 512,
        "pano_h": 512,
        "tile_px": 32.0,
        "grid_resolution_px": 32,
        "world_grid": {"gx_min": 320, "gz_min": 128, "width": 16, "height": 16, "meters_per_cell": 0.6},
    }
    # 故意不保存 pano.png！
    store.save_meta(island_id, meta)
    store.save_grid(island_id, grid)
    store.save_objects(island_id, MapObjectResult())
    assert store.load_pano(island_id) is None

    # 初始相机朝北 (0°)，目标在正东 (300, 80) —— 固定视角应直接发右移 (right > 0.8) 且 0 次 turn()！
    def _locate_track(*_a: object, **kw: object) -> SimpleNamespace:
        pred = kw.get("predicted_xy")
        if isinstance(pred, tuple):
            return SimpleNamespace(x=float(pred[0]), y=float(pred[1]), yaw_deg=0.0, yaw_known=True, confidence=0.95)
        return SimpleNamespace(x=80.0, y=80.0, yaw_deg=0.0, yaw_known=True, confidence=0.95)

    monkeypatch.setattr("obsyc.agent.action.minimap_goto._locate_player_anchor", _locate_track)
    monkeypatch.setattr("obsyc.agent.action.minimap_goto.pitch_to_top_down", lambda *a, **kw: None)

    rng = np.random.default_rng(7)
    base_tex = rng.integers(40, 215, size=(720, 1280, 3), dtype=np.uint8)
    clock_t = [0.0]
    turns: list[tuple[int, int]] = []
    moves: list[tuple[float, float]] = []

    class _FakeRuntime:
        stopped = False

        def log(self, _m: str, **_: object) -> None:
            pass

        def sleep(self, s: float) -> None:
            clock_t[0] += float(s)

        def capture(self) -> np.ndarray:
            shift = int(round(clock_t[0] * 180.0))
            return np.roll(base_tex, -shift, axis=1)

    class _FakeDriver:
        adapter = SimpleNamespace(bindings={})
        sprint_controller = SimpleNamespace(is_active=lambda _f: False)

        def move(self, fwd: float, strafe: float) -> None:
            moves.append((fwd, strafe))

        def turn(self, dx: int, dy: int = 0) -> None:
            turns.append((dx, dy))

        def set_sprint(self, _w: bool, **_: object) -> None:
            pass

        def release_all(self) -> None:
            pass

    res = run_minimap_goto(
        _FakeRuntime(),
        island_id=island_id,
        target_x=300.0,
        target_y=80.0,
        standby_sec=0.0,
        cache_root=cache_root / "islands",
        motion_driver=_FakeDriver(),
        fixed_camera=True,
        clock_fn=lambda: clock_t[0],
    )
    assert res.succeeded
    assert res.reached_targets == 1
    assert turns == []
    assert any(st > 0.8 for _, st in moves)


def test_ssfa_straight_corridor_zero_zigzag_and_both_l_turns() -> None:
    """Shift-Left 回归测试：直通道必须拉直为仅 2 点（零锯齿），左/右 90° L 通道均须紧绕内角产出 3 点最优折线。"""
    # 1. 6 块拼接的宽 6m 直通道（含错位门户），SSFA 必须拉成 1 条直线（恰好 2 个路点）
    straight = [
        _rect_poly(0.0, float(k * 3), 6.0, float((k + 1) * 3), y=0.0)
        for k in range(6)
    ]
    g_s = NavMeshGraph.from_polygons(straight, allow_step_portals=False)
    p_s = plan_navmesh_path(g_s, (1.5, 1.0), (4.5, 17.0), agent_radius_m=0.45, corner_push_clearance_m=0.55)
    assert p_s.reachable
    assert len(p_s.waypoints) == 2
    assert abs(p_s.total_distance_m - math.hypot(3.0, 16.0)) < 0.05

    # 2. 右转 90° L 通道（内角在 (4, 4)）
    l_right = [
        _rect_poly(0.0, 0.0, 4.0, 8.0, y=0.0),
        _rect_poly(4.0, 4.0, 12.0, 8.0, y=0.0),
    ]
    g_r = NavMeshGraph.from_polygons(l_right, allow_step_portals=False)
    p_r = plan_navmesh_path(g_r, (2.0, 1.0), (10.0, 6.0), agent_radius_m=0.45, corner_push_clearance_m=0.58)
    assert p_r.reachable
    assert len(p_r.waypoints) == 3
    mid_r = p_r.waypoints[1]
    assert 3.0 <= mid_r.x <= 5.5 and 3.5 <= mid_r.z <= 5.8
    assert p_r.total_distance_m < 12.5

    # 3. 左转 90° L 通道（内角在 (0, 4)）
    l_left = [
        _rect_poly(0.0, 0.0, 4.0, 8.0, y=0.0),
        _rect_poly(-8.0, 4.0, 0.0, 8.0, y=0.0),
    ]
    g_l = NavMeshGraph.from_polygons(l_left, allow_step_portals=False)
    p_l = plan_navmesh_path(g_l, (2.0, 1.0), (-6.0, 6.0), agent_radius_m=0.45, corner_push_clearance_m=0.58)
    assert p_l.reachable
    assert len(p_l.waypoints) == 3
    mid_l = p_l.waypoints[1]
    assert -1.5 <= mid_l.x <= 1.0 and 3.5 <= mid_l.z <= 5.8
    assert p_l.total_distance_m < 12.5


def test_quantize_8way_camera_cmd_sectors_and_hysteresis() -> None:
    """验证 8 向 WASD 单位矢量量化消除 deadzone=0.15 提前偏航，并正确生效 ±4° 界线滞回。"""
    from obsyc.agent.navigation.navmesh_planner import quantize_8way_camera_cmd

    # 18° 仍在正前 W 扇区 (< 22.5°)，不应因 sin(18°)=0.31 > 0.15 提前误按 W+D
    sec, fwd, rgt = quantize_8way_camera_cmd(18.0)
    assert sec == 0 and fwd == 1.0 and rgt == 0.0
    # 25°（无滞回）落入 W+D，带 prev_sector=0 且滞回 4° 时仍维持 W（25° <= 26.5°）
    sec_no_hyst, f2, r2 = quantize_8way_camera_cmd(25.0)
    assert sec_no_hyst == 1 and abs(f2 - 0.70710678) < 1e-4 and abs(r2 - 0.70710678) < 1e-4
    sec_hyst, _, _ = quantize_8way_camera_cmd(25.0, prev_sector=0, hysteresis_deg=4.0)
    assert sec_hyst == 0
    # 超过 26.5°（28°）平滑切到 W+D
    sec_sw, _, _ = quantize_8way_camera_cmd(28.0, prev_sector=0, hysteresis_deg=4.0)
    assert sec_sw == 1
    # 全部 8 个扇区均为单位矢量（长度 = 1.0）
    for deg in range(0, 360, 45):
        s, f, r = quantize_8way_camera_cmd(float(deg))
        assert s == (deg // 45) % 8
        assert abs(math.hypot(f, r) - 1.0) < 1e-6


def test_map_return_heading_uses_householder_symmetry_across_8_dirs() -> None:
    """验证 map_return 统一改用 Householder 镜像对称 IoU 后 8 方向零 180° 翻转且拒绝等边噪点。"""
    from obsyc.agent.navigation.map_return import estimate_map_player_heading_deg

    cx, cy = 540, 260
    for deg in range(0, 360, 45):
        im = np.full((720, 1280, 3), (92, 152, 96), dtype=np.uint8)
        rad = math.radians(deg)
        # 构造标准尖头等腰橙色箭头（尖端沿罗盘角 deg，底边宽 18px，高 26px）
        fx, fy = math.sin(rad), -math.cos(rad)
        rx, ry = math.cos(rad), math.sin(rad)
        tip = (int(round(cx + fx * 16.0)), int(round(cy + fy * 16.0)))
        bl = (int(round(cx - fx * 10.0 - rx * 9.0)), int(round(cy - fy * 10.0 - ry * 9.0)))
        br = (int(round(cx - fx * 10.0 + rx * 9.0)), int(round(cy - fy * 10.0 + ry * 9.0)))
        cv2.fillConvexPoly(im, np.array([tip, bl, br], dtype=np.int32), (10, 125, 250))
        hdg = estimate_map_player_heading_deg(im, (cx, cy))
        assert hdg is not None, f"heading missing at {deg}°"
        diff = abs((hdg - float(deg) + 180.0) % 360.0 - 180.0)
        assert diff <= 4.5, f"deg={deg}, got={hdg}, diff={diff}"

    # 近等边三角形无明确朝向信息，必须返回 None 而不是瞎猜
    im_eq = np.full((720, 1280, 3), (92, 152, 96), dtype=np.uint8)
    pts_eq = np.array(
        [
            [int(round(cx + 12 * math.cos(math.radians(a)))), int(round(cy + 12 * math.sin(math.radians(a))))]
            for a in (0, 120, 240)
        ],
        dtype=np.int32,
    )
    cv2.fillConvexPoly(im_eq, pts_eq, (10, 125, 250))
    assert estimate_map_player_heading_deg(im_eq, (cx, cy)) is None


def test_reprobe_player_on_map_zero_panorama_cache_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """`reprobe_player_on_map` 传入 `pano_cache=None` 时直接走零全景 `grid_diff` 校准，失败时干净返回 None 不崩。"""
    from obsyc.agent.navigation.models import PlayerPosition3D
    from obsyc.agent.navigation.pose_fusion import reprobe_player_on_map
    import obsyc.agent.navigation.positioning as pos_mod

    wg = WorldGrid(gx_min=320, gz_min=128, width=64, height=64, meters_per_cell=0.6)
    mapper = IslandCoordinateMapper(world_grid=wg, cell_px=32.0, island_id="zero_pano_isl")
    rt = SimpleNamespace(stopped=False, log=lambda *_a, **_kw: None)

    fake_pos = PlayerPosition3D(
        x=12.0, y=0.6, z=-4.0,
        pano_xy=(400.0, 320.0),
        yaw_deg=135.0, yaw_known=True, confidence=0.92,
        source="grid_diff:cold_phase_lock", calibration_mode="grid_diff",
        meta={"swipes_used": 2},
    )
    monkeypatch.setattr(pos_mod, "get_position_calibrator", lambda _m: SimpleNamespace(calibrate=lambda *_a, **_kw: fake_pos))
    anc = reprobe_player_on_map(rt, None, None, coord_mapper=mapper)
    assert anc is not None
    assert anc.x == 400.0 and anc.y == 320.0 and anc.yaw_deg == 135.0 and anc.swipes_used == 2

    monkeypatch.setattr(pos_mod, "get_position_calibrator", lambda _m: SimpleNamespace(calibrate=lambda *_a, **_kw: None))
    assert reprobe_player_on_map(rt, None, None, coord_mapper=mapper) is None


def test_minimap_goto_cache_only_skips_pano_cache_and_waits_for_jump_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """无 pano.png 时跳过 IslandPanoramaCache 实例；规划跳点在 `[␣]` 亮起前不盲按 Space，亮起后执行定时起跳且防连按。"""
    import obsyc.agent.action.minimap_goto as mg_mod
    from obsyc.agent.navigation.weighted_grid import WeightedPath, WeightedWaypoint

    cache_root = tmp_path / "cache"
    store = IslandCacheStore(cache_root / "islands")
    island_id = "cache_step_jump"
    cost = np.ones((16, 16), dtype=np.float32)
    jump = np.zeros((16, 16), dtype=np.uint8)
    tcode = np.full((16, 16), TERRAIN_FLAT, dtype=np.uint8)
    grid = WeightedTraversableGrid(cost=cost, jump_mask=jump, terrain_code=tcode, resolution_px=32, pano_w=512, pano_h=512)
    meta = {
        "island_id": island_id,
        "planet_name": "零全景台阶星",
        "flat_rectified": True,
        "pano_w": 512,
        "pano_h": 512,
        "tile_px": 32.0,
        "grid_resolution_px": 32,
        "world_grid": {"gx_min": 320, "gz_min": 128, "width": 16, "height": 16, "meters_per_cell": 0.6},
    }
    store.save_meta(island_id, meta)
    store.save_grid(island_id, grid)
    store.save_objects(island_id, MapObjectResult())

    # 强制确认零全景模式绝不构建 IslandPanoramaCache
    def _forbid_pano_cache(*_a: object, **_kw: object) -> object:
        raise AssertionError("cache-only mode must not instantiate IslandPanoramaCache")

    monkeypatch.setattr(mg_mod, "_build_in_memory_pano_cache", _forbid_pano_cache)
    def _locate_step(*_a: object, **kw: object) -> SimpleNamespace:
        pred = kw.get("predicted_xy")
        if isinstance(pred, tuple):
            return SimpleNamespace(x=float(pred[0]), y=float(pred[1]), yaw_deg=90.0, yaw_known=True, confidence=0.95)
        return SimpleNamespace(x=80.0, y=80.0, yaw_deg=90.0, yaw_known=True, confidence=0.95)

    monkeypatch.setattr(mg_mod, "_locate_player_anchor", _locate_step)
    monkeypatch.setattr(mg_mod, "pitch_to_top_down", lambda *a, **kw: None)
    # 规划一条包含显式跳跃路点的短路径
    monkeypatch.setattr(
        mg_mod,
        "weighted_astar_plan",
        lambda *_a, **_kw: WeightedPath(
            waypoints=(
                WeightedWaypoint(80.0, 80.0, False),
                WeightedWaypoint(110.0, 80.0, True),
                WeightedWaypoint(200.0, 80.0, False),
            ),
            total_cost=120.0,
            reachable=True,
        ),
    )

    # 第 1~2 帧 `[␣]` 未亮（必须 0 次按跳！），第 3~4 帧 `[␣]` 持续亮起（只触发 1 次定时跨阶跳！）
    prompt_seq = iter([False, False, True, True, False, False, False, False])
    monkeypatch.setattr(mg_mod, "has_jump_prompt", lambda *_a, **_kw: next(prompt_seq, False))

    jump_taps: list[str] = []
    releases: list[int] = []
    rng = np.random.default_rng(11)
    base_tex = rng.integers(40, 215, size=(720, 1280, 3), dtype=np.uint8)
    clock_t = [0.0]

    class _FakeAdapter:
        bindings = {"jump": "space"}

        def _down(self, key: object) -> None:
            jump_taps.append(f"down:{key}")

        def _up(self, key: object) -> None:
            jump_taps.append(f"up:{key}")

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
            releases.append(1)

    class _FakeRuntime:
        stopped = False

        def log(self, _m: str, **_: object) -> None:
            pass

        def sleep(self, s: float) -> None:
            clock_t[0] += float(s)

        def capture(self) -> np.ndarray:
            shift = int(round(clock_t[0] * 180.0))
            return np.roll(base_tex, shift, axis=0)

    res = run_minimap_goto(
        _FakeRuntime(),
        island_id=island_id,
        target_x=200.0,
        target_y=80.0,
        standby_sec=0.0,
        cache_root=cache_root / "islands",
        motion_driver=_FakeDriver(),
        fixed_camera=True,
        prefer_navmesh=False,
        clock_fn=lambda: clock_t[0],
    )
    assert res.succeeded
    # 必须恰好触发 1 次定时跳跃（down+up space），绝不在提示亮前盲按、也不在亮起两帧内连按
    assert jump_taps.count("down:space") == 1
    assert len(releases) >= 2


def test_coastal_route_test_cache_only_without_pano(tmp_path: Path) -> None:
    """巡海路线测试在无 60 步拼接 pano.png 时，直接基于缓存地形栅格合成预览底图并成功导出环岛路线。"""
    from obsyc.agent.action.coastal_route_test import run_coastal_route_test

    cache_root = tmp_path / "cache"
    store = IslandCacheStore(cache_root / "islands")
    island_id = "coastal_cache_only"
    gh, gw = 32, 32
    cost = np.full((gh, gw), np.inf, dtype=np.float32)
    tcode = np.full((gh, gw), TERRAIN_WATER_DEEP, dtype=np.uint8)
    cost[6:26, 6:26] = 1.0
    tcode[6:26, 6:26] = TERRAIN_FLAT
    grid = WeightedTraversableGrid(
        cost=cost,
        jump_mask=np.zeros((gh, gw), dtype=np.uint8),
        terrain_code=tcode,
        resolution_px=32,
        pano_w=gw * 32,
        pano_h=gh * 32,
    )
    meta = {
        "island_id": island_id,
        "planet_name": "零全景巡海星",
        "flat_rectified": True,
        "pano_w": gw * 32,
        "pano_h": gh * 32,
        "tile_px": 32.0,
        "grid_resolution_px": 32,
        "world_grid": {"gx_min": 320, "gz_min": 128, "width": gw, "height": gh, "meters_per_cell": 0.6},
    }
    store.save_meta(island_id, meta)
    store.save_grid(island_id, grid)
    assert store.load_pano(island_id) is None

    rt = SimpleNamespace(stopped=False, log=lambda *_a, **_kw: None)
    res = run_coastal_route_test(
        rt,
        island_id=island_id,
        export_only=True,
        cache_root=cache_root / "islands",
    )
    assert res.succeeded
    assert res.waypoint_count >= 8
    assert Path(res.route_image_path).is_file()


def test_closed_loop_locator_rejects_unverified_npc_nameplate_without_orange_arrow() -> None:
    """Shift-Left 回归测试：闭环定位严禁把无橙色箭头、未匹配玩家名的 NPC/友邻铭牌（如乌乌乌哩）当成玩家。"""
    from obsyc.agent.navigation.map_player_locator import locate_player_on_map_closed_loop

    # 构造带无橙箭头白底深描边 NPC 铭牌的地图帧
    frame = np.full((720, 1280, 3), (88, 128, 86), dtype=np.uint8)
    cv2.rectangle(frame, (271, 246), (336, 264), (42, 42, 42), -1)
    cv2.rectangle(frame, (274, 249), (333, 261), (242, 242, 242), -1)
    cv2.putText(frame, "NPC", (282, 259), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (40, 40, 40), 1)

    class _FakeRt:
        stopped = False

        def capture(self) -> np.ndarray:
            return frame

        def log(self, _m: str, **_: object) -> None:
            pass

        def sleep(self, _s: float) -> None:
            pass

        def hold_key(self, _a: str, _d: float) -> None:
            pass

    summary = locate_player_on_map_closed_loop(
        _FakeRt(),
        target_name=None,
        max_steps=2,
        ensure_map_open=False,
        close_on_finish=False,
        zoom_max_after_found=False,
        settle_s=0.0,
    )
    assert not summary.succeeded
    assert summary.final_state == MapPlayerLocateState.NOT_FOUND


def test_locked_camera_pose_is_immune_to_orb_yaw_drift_and_edge_elevation_fallback() -> None:
    """验证锁定相机下 ORB 旋转噪声绝不污染 yaw，且 5×5 高程邻域兜底补齐海滩外沿 NaN 格。"""
    from obsyc.agent.navigation.pose_fusion import PoseConfig, PoseEstimator2D

    class _FakeOrbOdom:
        last_method = "orb"
        last_sampled = True
        last_confidence = 0.95
        last_dtheta_deg = 12.0  # 故意注入 +12° 假旋转噪声

        def step(self, _frame: object, _dt: float) -> object:
            return SimpleNamespace(dx=0.0, dy=-5.0, hard_stalled=False, stalled=False)

    pose = PoseEstimator2D(
        x=100.0, y=100.0, yaw_deg=255.0,
        config=PoseConfig(tile_px=32.0, max_vo_weight=0.5),
        odometry=_FakeOrbOdom(),
        yaw_known=True,
    )
    pose.lock_camera(True)
    pose.predict_motion(0.1, move_forward=1.0, move_right=0.0, dx_mouse=0.0)
    pose.observe_visual_frame(np.zeros((100, 100, 3), dtype=np.uint8), 0.1)
    assert abs(pose.yaw_deg - 255.0) < 1e-6

    # 2 格外的浅滩斜坡高程（-0.49m）应通过 5×5 反距离插值补齐，绝不退回 None/0.0m
    th = np.full((12, 12), np.nan, dtype=np.float32)
    th[6, 8] = -0.49
    ep = IslandElevationProvider(terrain_height=th, world_grid_shape=(12, 12))
    z_m, z_src, _ = ep.sample_elevation(6.2, 6.2)
    assert z_src == "navmesh" and z_m is not None and abs(z_m - (-0.49)) < 0.02


def test_terrace_flat_walk_with_height_terrain_emits_zero_bogus_jumps() -> None:
    """沿 +0.60 m 台地悬崖边平走（无高度跨越）时，jmask 保持全 0，绝不把平地路点标成连续十跳。"""
    from obsyc.agent.navigation.jump_edges import build_grid_terrain
    from obsyc.agent.navigation.weighted_grid import weighted_astar_plan

    gh, gw = 16, 24
    heights = np.full((gh, gw), 0.0, dtype=np.float32)
    heights[4:10, 4:20] = 0.60  # 中间台地，南北两侧均为 0.60m 悬崖边（全是 jumps.by_src！）
    walkable = np.ones((gh, gw), dtype=bool)
    terrain = build_grid_terrain(heights, walkable=walkable, grid_shape=(gh, gw), cell_meters=0.6)
    assert terrain is not None and terrain.jumps is not None and len(terrain.jumps.by_src) > 10

    grid = WeightedTraversableGrid(
        cost=np.ones((gh, gw), dtype=np.float32),
        jump_mask=np.zeros((gh, gw), dtype=np.uint8),  # 有 HeightTerrain 时 jmask 必须全 0
        terrain_code=np.full((gh, gw), TERRAIN_FLAT, dtype=np.uint8),
        terrain=terrain,
        resolution_px=32,
        pano_w=gw * 32,
        pano_h=gh * 32,
    )
    # 沿台地北沿 (row=4) 从 col=5 平走到 col=18（全程 y=+0.60m，0 跨层！）
    p_flat = weighted_astar_plan(grid, (5.5 * 32.0, 4.5 * 32.0), (18.5 * 32.0, 4.5 * 32.0))
    assert p_flat.reachable
    assert sum(1 for w in p_flat.waypoints if w.jump) == 0

    # 从 L0 平地 (row=2) 跨上 L1 台地 (row=6) 必须恰好只标 1 次真实跳跃
    p_up = weighted_astar_plan(grid, (10.5 * 32.0, 2.5 * 32.0), (10.5 * 32.0, 6.5 * 32.0))
    assert p_up.reachable
    assert sum(1 for w in p_up.waypoints if w.jump) == 1


def test_land_mask_rejects_green_trees_and_snow_shadows_and_recovers_fragmented_plate() -> None:
    """Shift-Left：水陆掩码拒绝森林绿树与雪地冷蓝阴影，且铭牌精修可从单字残片还原完整字带中心。"""
    import obsyc.agent.navigation.grid_diff_localizer as gdl

    # 1) 构造含纯白雪地、冷蓝雪影、绿树与高饱和青蓝海洋的色块
    patch = np.zeros((40, 80, 3), dtype=np.uint8)
    patch[0:20, 0:40] = (232, 238, 236)   # 纯白雪地
    patch[0:20, 40:80] = (106, 113, 89)   # 绿树/草坑（H~76, S~54, B-R=17）
    patch[20:40, 0:40] = (168, 138, 88)   # 雪地冷蓝阴影（H~101, G-R=50, 但 B>G）——高饱和青蓝除外：测试中低饱和雪影
    patch[20:40, 0:40] = (165, 152, 135)  # 真实雪地浅蓝阴影（S~46, B-R=30, G-R=17）
    patch[20:40, 40:80] = (155, 130, 52)  # 真实青蓝海洋（H=97, S=169, B-R=103, G-R=78）
    land = gdl._segment_map_land_mask(patch)
    assert float(land[0:20, 0:40].mean()) == 1.0
    assert float(land[0:20, 40:80].mean()) == 1.0
    assert float(land[20:40, 0:40].mean()) == 1.0
    assert float(land[20:40, 40:80].mean()) == 0.0

    # 2) 在 720p 亮白雪地上绘制 4 个深棕描边+亮白字芯字符（x=500..563, y=180..195），仅传入尾字残片 (548, 182, 15, 12)
    img = np.full((720, 1280, 3), (226, 232, 230), dtype=np.uint8)
    for gx in (500, 516, 532, 548):
        cv2.rectangle(img, (gx, 180), (gx + 13, 195), (95, 100, 110), -1)   # 深棕描边
        cv2.rectangle(img, (gx + 2, 182), (gx + 11, 193), (242, 246, 248), -1)  # 亮白字芯
    cx, cy = gdl._refine_nameplate_subpixel_center(img, (548, 182, 15, 12))
    # 完整 4 字范围 x=[500..561], y=[180..195]，中心应精确回归至 (~530.5, ~187.5)
    assert abs(cx - 530.5) <= 1.5, f"cx={cx} failed to recover full 4-char nameplate"
    assert abs(cy - 187.5) <= 1.5, f"cy={cy} failed to recover full nameplate height"


def test_local_occluded_north_orange_arrow_detected_with_discrete_rect_fill() -> None:
    """Shift-Left：朝北贴崖仅露出 11×5 (~30px) 鲜橙箭尖时，离散 rect_fill 与局部纯橙门槛应准确检出。"""
    from obsyc.agent.navigation.map_player_locator import _find_local_orange_arrow

    img = np.full((720, 1280, 3), (218, 224, 222), dtype=np.uint8)
    # 模拟铭牌 (220, 146, 64, 16) 右下方紧贴悬崖处露出 11×5 纯 UI 橙色小三角尖 (BGR=(45, 125, 225) -> Lab_a~152, H~13)
    pts = np.array([[258, 179], [269, 174], [269, 179]], dtype=np.int32)
    cv2.fillConvexPoly(img, pts, (45, 125, 225))
    arrow = _find_local_orange_arrow(img, (220, 146, 64, 16), 720.0 / 1080.0)
    assert arrow is not None
    assert arrow.mean_lab_a >= 142.0


def test_continuous_vector_modulator_360_accuracy_and_capture_jitter_compensation() -> None:
    """Shift-Left 回归测试：主轴长按 ΔΣ 调制器须全 360° 保持高精度，并在 240ms 截屏抖动下零航向偏漂。"""
    from obsyc.agent.navigation.motion_kinematics import ContinuousVectorModulator, DeadReckoningKinematics

    # 1. 全 360° 任意角平均合成方向与有效速度系数检验
    for deg in range(-180, 180, 7):
        mod = ContinuousVectorModulator(float(deg))
        sum_f, sum_r = 0.0, 0.0
        for _ in range(200):
            kf, kr = mod.tick(0.040)
            n = math.hypot(kf, kr)
            assert n >= 0.99, "主轴必须全程保持按住，不得在调制中出现零输入空拍"
            sum_f += kf / n
            sum_r += kr / n
        avg_ang = math.degrees(math.atan2(sum_r, sum_f))
        err = abs(((avg_ang - float(deg) + 180.0) % 360.0) - 180.0)
        assert err < 1.8, f"deg={deg} avg={avg_ang:.2f} err={err:.2f}"
        assert 0.92 <= mod.ideal_speed_factor <= 1.0001
        assert mod.ideal_speed_factor <= mod.effective_speed_factor <= 1.0001

    # 2. 注入 240ms 截屏阻塞抖动：时间加权赤字积分必须自动偿还，保持 22.5° 航向误差 < 0.6°
    mod22 = ContinuousVectorModulator(22.5)
    t_f, t_r = 0.0, 0.0
    dts = [0.240 if (i % 12 == 3) else 0.040 for i in range(120)]
    prev_dt: float | None = None
    for dt in dts:
        kf, kr = mod22.tick(prev_dt)
        n = math.hypot(kf, kr)
        t_f += (kf / n) * dt
        t_r += (kr / n) * dt
        prev_dt = dt
    jitter_ang = math.degrees(math.atan2(t_r, t_f))
    assert abs(jitter_ang - 22.5) < 0.6, f"capture jitter shifted bearing to {jitter_ang:.2f}°"

    # 3. CN-0.2 弦段时长与反算互逆，且连续切弦 90° 损耗显著小于静止重起 90°
    loss_stop_90 = DeadReckoningKinematics.cn_turn_loss_seconds(90.0, continuous=False)
    loss_cont_90 = DeadReckoningKinematics.cn_turn_loss_seconds(90.0, continuous=True)
    assert loss_cont_90 < loss_stop_90 * 0.4
    hold_s = DeadReckoningKinematics.compute_cn_chord_hold_s(
        5.4, speed_mps=2.92, modulator_speed_factor=mod22.effective_speed_factor, turn_angle_deg=90.0, continuous=True,
    )
    est_m = DeadReckoningKinematics.estimate_cn_chord_meters(
        hold_s, speed_mps=2.92, modulator_speed_factor=mod22.effective_speed_factor, turn_angle_deg=90.0, continuous=True,
    )
    assert abs(est_m - 5.4) < 1e-6


def test_minimap_goto_low_density_long_multiturn_zero_midwalk_map_opens(tmp_path: Path, monkeypatch) -> None:
    """Shift-Left 回归测试：20m 复杂绕墙路线在 low 档下必须实现 0 次中途开图（仅起点+可选末段精近）。"""
    import obsyc.agent.action.minimap_goto as mg_mod

    cache_root = tmp_path / "cache"
    store = IslandCacheStore(cache_root / "islands")
    island_id = "low_open_l_route"
    gh, gw = 48, 48
    cost = np.ones((gh, gw), dtype=np.float32)
    tcode = np.full((gh, gw), TERRAIN_FLAT, dtype=np.uint8)
    # 中央放一堵 24×6 建筑墙迫使规划器走出完整绕行多拐弯路线（>20m）
    cost[10:34, 18:24] = np.inf
    tcode[10:34, 18:24] = 4
    grid = WeightedTraversableGrid(
        cost=cost,
        jump_mask=np.zeros((gh, gw), dtype=np.uint8),
        terrain_code=tcode,
        resolution_px=32,
        pano_w=gw * 32,
        pano_h=gh * 32,
    )
    meta = {
        "island_id": island_id,
        "planet_name": "零中途开图测试星",
        "flat_rectified": True,
        "pano_w": gw * 32,
        "pano_h": gh * 32,
        "tile_px": 32.0,
        "grid_resolution_px": 32,
        "world_grid": {"gx_min": 320, "gz_min": 128, "width": gw, "height": gh, "meters_per_cell": 0.6},
    }
    store.save_meta(island_id, meta)
    store.save_grid(island_id, grid)
    store.save_objects(island_id, MapObjectResult())

    locate_calls: list[tuple[float, float] | None] = []
    start_xy = (10 * 32.0 + 16.0, 20 * 32.0 + 16.0)
    goal_xy = (34 * 32.0 + 16.0, 20 * 32.0 + 16.0)

    def _fake_locate(*_a: object, **kw: object) -> SimpleNamespace:
        pred = kw.get("predicted_xy")
        locate_calls.append(pred if isinstance(pred, tuple) else None)
        if pred is None:
            return SimpleNamespace(x=start_xy[0], y=start_xy[1], yaw_deg=15.0, yaw_known=True, confidence=0.95)
        return SimpleNamespace(x=float(pred[0]), y=float(pred[1]), yaw_deg=15.0, yaw_known=True, confidence=0.95)

    monkeypatch.setattr(mg_mod, "_locate_player_anchor", _fake_locate)
    monkeypatch.setattr(mg_mod, "pitch_to_top_down", lambda *_a, **_kw: None)

    rng = np.random.default_rng(19)
    # 构造非周期平滑合成地形（无周期方格混叠），并按 SparseLk 默认 (px_per_m_x=175, px_per_m_z=65) 比例滚动
    coarse = rng.integers(50, 210, size=(36, 64, 3), dtype=np.uint8)
    base_tex = cv2.resize(coarse, (1280, 720), interpolation=cv2.INTER_CUBIC)
    for _ in range(180):
        cx = int(rng.integers(20, 1260))
        cy = int(rng.integers(20, 700))
        rad = int(rng.integers(6, 16))
        col = tuple(int(c) for c in rng.integers(30, 240, size=3))
        cv2.circle(base_tex, (cx, cy), rad, col, -1)
    clock_t = [0.0]
    world_shift = [0.0, 0.0]
    active_cmd = [0.0, 0.0]

    class _FakeRuntime:
        stopped = False

        def log(self, _m: str, **_: object) -> None:
            pass

        def sleep(self, s: float) -> None:
            dt = float(s)
            clock_t[0] += dt
            n = math.hypot(active_cmd[0], active_cmd[1])
            if n > 0.1:
                uf, ur = active_cmd[0] / n, active_cmd[1] / n
                # 模拟 1.6 m/s 有效观测速率（eta_fwd≈0.55 >= 0.25，且 0.55s 帧间位移处于 LK 3 层金字塔精准跟踪窗内）
                world_shift[0] -= ur * 1.6 * 175.0 * dt
                world_shift[1] += uf * 1.6 * 65.0 * dt

        def capture(self) -> np.ndarray:
            sx = int(round(world_shift[0]))
            sy = int(round(world_shift[1]))
            return np.roll(np.roll(base_tex, sx, axis=1), sy, axis=0)

    class _FakeDriver:
        adapter = SimpleNamespace(bindings={})
        sprint_controller = SimpleNamespace(is_active=lambda _f: False)

        def move(self, fwd: float, strafe: float) -> None:
            active_cmd[0], active_cmd[1] = float(fwd), float(strafe)

        def turn(self, _dx: int, _dy: int = 0) -> None:
            pass

        def set_sprint(self, _w: bool, **_: object) -> None:
            pass

        def release_all(self) -> None:
            active_cmd[0], active_cmd[1] = 0.0, 0.0

    # 1. 纯开环（precision_final_approach=False）：全长 >20m 绕墙路线仅开图 1 次（起点），0 次中途开图！
    res_blind = run_minimap_goto(
        _FakeRuntime(),
        island_id=island_id,
        target_x=goal_xy[0],
        target_y=goal_xy[1],
        standby_sec=0.0,
        cache_root=cache_root / "islands",
        motion_driver=_FakeDriver(),
        checkpoint_density="low",
        fixed_camera=True,
        prefer_navmesh=False,
        precision_final_approach=False,
        clock_fn=lambda: clock_t[0],
    )
    assert res_blind.succeeded
    assert len(locate_calls) == 1, f"Expected 1 total map open (0 mid-walk), got {len(locate_calls)}"

    # 2. 开启末段精近（precision_final_approach=True）：仅起点 1 次 + 到达精近 1 次 = 总计 2 次，中途依然 0 次！
    locate_calls.clear()
    res_trim = run_minimap_goto(
        _FakeRuntime(),
        island_id=island_id,
        target_x=goal_xy[0],
        target_y=goal_xy[1],
        standby_sec=0.0,
        cache_root=cache_root / "islands",
        motion_driver=_FakeDriver(),
        checkpoint_density="low",
        fixed_camera=True,
        prefer_navmesh=False,
        precision_final_approach=True,
        clock_fn=lambda: clock_t[0],
    )
    assert res_trim.succeeded
    assert len(locate_calls) == 2, f"Expected 2 total map opens (start + 1 final trim), got {len(locate_calls)}"


def test_minimap_goto_never_skips_lookahead_cliff_lip_jump(tmp_path: Path, monkeypatch) -> None:
    """Shift-Left 回归测试：3D SSFA 崖沿入口 #1 -> 跨阶落点 #2[跳] -> 重复落点 #3 必须触发定时跨阶，绝不静默跳过。"""
    import obsyc.agent.action.minimap_goto as mg_mod
    from obsyc.agent.navigation.weighted_grid import WeightedPath, WeightedWaypoint

    cache_root = tmp_path / "cache"
    store = IslandCacheStore(cache_root / "islands")
    island_id = "cliff_lip_lookahead"
    gh, gw = 24, 24
    grid = WeightedTraversableGrid(
        cost=np.ones((gh, gw), dtype=np.float32),
        jump_mask=np.zeros((gh, gw), dtype=np.uint8),
        terrain_code=np.full((gh, gw), TERRAIN_FLAT, dtype=np.uint8),
        resolution_px=32,
        pano_w=gw * 32,
        pano_h=gh * 32,
    )
    meta = {
        "island_id": island_id,
        "planet_name": "崖沿跨阶回归星",
        "flat_rectified": True,
        "pano_w": gw * 32,
        "pano_h": gh * 32,
        "tile_px": 32.0,
        "grid_resolution_px": 32,
        "world_grid": {"gx_min": 320, "gz_min": 128, "width": gw, "height": gh, "meters_per_cell": 0.6},
    }
    store.save_meta(island_id, meta)
    store.save_grid(island_id, grid)
    store.save_objects(island_id, MapObjectResult())

    monkeypatch.setattr(
        mg_mod,
        "_locate_player_anchor",
        lambda *_a, **_kw: SimpleNamespace(x=100.0, y=100.0, yaw_deg=180.0, yaw_known=True, confidence=0.95),
    )
    monkeypatch.setattr(mg_mod, "pitch_to_top_down", lambda *_a, **_kw: None)
    # 复现真实 3D SSFA 崖沿序列：#0(起点) -> #1(距 0.33m 崖沿入口, jump=False) -> #2(跨阶落点, jump=True) -> #3(重复落点) -> #4(终点)
    monkeypatch.setattr(
        mg_mod,
        "weighted_astar_plan",
        lambda *_a, **_kw: WeightedPath(
            waypoints=(
                WeightedWaypoint(100.0, 100.0, False),
                WeightedWaypoint(100.0, 118.0, False),
                WeightedWaypoint(100.0, 146.0, True),
                WeightedWaypoint(100.0, 146.0, False),
                WeightedWaypoint(100.0, 320.0, False),
            ),
            total_cost=220.0,
            reachable=True,
        ),
    )

    prompt_seq = iter([False, False, True, False, False])
    monkeypatch.setattr(mg_mod, "has_jump_prompt", lambda *_a, **_kw: next(prompt_seq, False))
    space_events: list[str] = []
    rng = np.random.default_rng(23)
    base_tex = rng.integers(35, 220, size=(720, 1280, 3), dtype=np.uint8)
    clock_t = [0.0]

    class _FakeAdapter:
        bindings = {"jump": "space"}

        def _down(self, key: object) -> None:
            space_events.append(f"down:{key}")

        def _up(self, key: object) -> None:
            space_events.append(f"up:{key}")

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

        def log(self, _m: str, **_: object) -> None:
            pass

        def sleep(self, s: float) -> None:
            clock_t[0] += float(s)

        def capture(self) -> np.ndarray:
            shift = int(round(clock_t[0] * 180.0))
            return np.roll(base_tex, shift, axis=0)

    res = run_minimap_goto(
        _FakeRuntime(),
        island_id=island_id,
        target_x=100.0,
        target_y=320.0,
        standby_sec=0.0,
        cache_root=cache_root / "islands",
        motion_driver=_FakeDriver(),
        checkpoint_density="low",
        fixed_camera=True,
        prefer_navmesh=False,
        precision_final_approach=False,
        clock_fn=lambda: clock_t[0],
    )
    assert res.succeeded
    assert space_events.count("down:space") == 1, f"Expected exactly 1 timed jump at cliff lip, got {space_events}"


def test_navmesh_riverbank_inland_water_blocks_step_down_and_prunes_north_shore() -> None:
    """复现北河空气墙剖面：NVDB 保留河面多边形时，接入 RiverBank 掩码后禁止合成跨河下跳并裁剪孤立北岸。"""
    from obsyc.agent.navigation.game_cache_map import compute_btid_inland_water_mask

    wg = WorldGrid(gx_min=320, gz_min=128, width=32, height=32, meters_per_cell=0.6)

    def _cell_rect_poly(c0: int, r0: int, c1: int, r1: int, y: float) -> NavPolygon:
        # WorldGrid continuous_world_position 中行号 r 向下（南）增大，z 向北增大。
        x0, z_north = wg.continuous_cell_to_world(float(c0), float(r0))
        x1, z_south = wg.continuous_cell_to_world(float(c1), float(r1))
        return _rect_poly(x0, z_south, x1, z_north, y=y)

    # 构造 4 段南北剖面：北岸孤岛 (r=4..7, y=0.0) | 围合河道 (r=9..11, y=0.02) | 崖唇空缝 (r=12) | 南岸高台 (r=13..18, y=0.60)
    polys: list[NavPolygon] = []
    # 北岸孤岛（多边形数 >= 8 满足 _MIN_STEP_COMPONENT_POLYS）
    for c in range(8, 16):
        polys.append(_cell_rect_poly(c, 4, c + 1, 8, y=0.0))
    # 河道内仍保留有效 NVDB 多边形（复现 Unity 烘焙不抠空内陆河）
    for c in range(8, 16):
        polys.append(_cell_rect_poly(c, 9, c + 1, 12, y=0.02))
    # 南岸高台（与河道南沿相距 0.45 m 空缝，高差 -0.58 m）
    for c in range(8, 16):
        x0, z_n = wg.continuous_cell_to_world(float(c), 12.75)
        x1, z_s = wg.continuous_cell_to_world(float(c + 1), 19.0)
        polys.append(_rect_poly(x0, z_s, x1, z_n, y=0.60))

    south_pt = wg.continuous_cell_to_world(12.0, 16.0)
    river_pt = wg.continuous_cell_to_world(12.0, 10.5)
    north_pt = wg.continuous_cell_to_world(12.0, 6.0)

    # 未接入 RiverBank 掩码前：NavMesh 会误合成从南岸高台往下跳进河里的 step_down 门户
    g_raw = NavMeshGraph.from_polygons(polys, allow_step_portals=True)
    p_raw = plan_navmesh_path(g_raw, south_pt, river_pt, start_y_hint=0.60, goal_y_hint=0.02)
    assert p_raw.reachable and p_raw.jump_count >= 1

    # 构造 BTID RiverBank 四面围合河道 (r=9..11, c=7..16)
    river_bank = np.zeros((wg.height, wg.width), dtype=np.bool_)
    river_bank[8, 6:18] = True
    river_bank[12, 6:18] = True
    river_bank[8:13, 6] = True
    river_bank[8:13, 17] = True
    open_area = np.zeros((wg.height, wg.width), dtype=np.bool_)
    open_area[14:19, 8:16] = True
    heights = np.full((wg.height, wg.width), 0.60, dtype=np.float32)
    coverage = np.ones((wg.height, wg.width), dtype=np.float32)
    heights[9:12, 7:17] = 0.02
    heights[12, 8:16] = 0.06
    coverage[12, 8:16] = 0.56

    water_masks = compute_btid_inland_water_mask(
        {"RiverBank": river_bank, "OpenArea": open_area},
        (wg.height, wg.width),
        heights=heights,
        coverage=coverage,
    )
    assert bool(water_masks.inland_water[10, 12])
    assert bool(water_masks.riverbank_lip_blocked[12, 12])

    # 接入 blocked_mask 后：河道多边形被剔除、零跨河 step_down、去往河内与孤立北岸均不可达
    g_masked = NavMeshGraph.from_polygons(
        polys,
        allow_step_portals=True,
        blocked_mask=water_masks.blocked,
        world_grid=wg,
    )
    assert g_masked.polygon_count == 16  # 8 南岸 + 8 北岸，8 个河道多边形已剔除
    assert g_masked.step_portal_count == 0
    p_north = plan_navmesh_path(g_masked, south_pt, north_pt, start_y_hint=0.60, goal_y_hint=0.0)
    assert not p_north.reachable
    assert p_north.goal_snapped_m <= 0.1


def test_build_grid_from_game_cache_marks_enclosed_river_and_cliff_lip(monkeypatch) -> None:
    """验证 _build_grid_from_game_cache 把有限高度围合内陆河标为不可走河道、崖唇空缝标为悬崖而非假河。"""
    import obsyc.agent.action.minimap_goto as mg_mod
    from obsyc.agent.navigation.flat_map import ChunkGrid, FlatMapBundle
    from obsyc.agent.navigation.game_cache import BtidLayerMask, NavGrid
    from obsyc.agent.navigation.terrain_cost import TERRAIN_CLIFF_1, TERRAIN_RIVER_NARROW

    gh, gw = 16, 16
    wg = WorldGrid(gx_min=320, gz_min=128, width=gw, height=gh, meters_per_cell=0.6)
    heights = np.full((gh, gw), 0.60, dtype=np.float32)
    cov = np.ones((gh, gw), dtype=np.float32)
    # 外圈留 1 格深海，避免 floodFill 边界贴陆地
    heights[0, :] = heights[-1, :] = heights[:, 0] = heights[:, -1] = np.nan
    cov[0, :] = cov[-1, :] = cov[:, 0] = cov[:, -1] = 0.0
    # 河道内 (r=4..5, c=5..10) 保留有限 NVDB 高度；南崖唇 (r=6, c=6..9) 设 NaN 空缝
    heights[4:6, 5:11] = 0.02
    heights[6, 6:10] = np.nan
    cov[6, 6:10] = 0.0

    rb = np.zeros((gh, gw), dtype=np.bool_)
    rb[3, 4:12] = True
    rb[6, 4:12] = True
    rb[3:7, 4] = True
    rb[3:7, 11] = True
    oa = np.zeros((gh, gw), dtype=np.bool_)
    oa[8:11, 4:12] = True

    nav = NavGrid(height=heights, flags=np.ones((gh, gw), dtype=np.uint16), coverage=cov)
    world = SimpleNamespace(
        grid=wg,
        nav=nav,
        layers={
            "RiverBank": BtidLayerMask("RiverBank", (), rb),
            "OpenArea": BtidLayerMask("OpenArea", (), oa),
        },
        polygon_count=10,
        nav_coverage=0.8,
    )
    bundle = FlatMapBundle(
        np.zeros((gh * 16, gw * 16, 3), dtype=np.uint8),
        ChunkGrid((0.0, float(gw * 16)), (0.0, float(gh * 16)), float(gw * 16), float(gh * 16), 16),
        cell_meters=0.6,
        registration={"world_grid": {"gx_min": 320, "gz_min": 128, "width": gw, "height": gh, "meters_per_cell": 0.6}},
    )
    chosen = SimpleNamespace(prefix="2_99999999", nav_path=None)
    monkeypatch.setattr(mg_mod, "build_cache_bundle", lambda **_kw: (bundle, world, chosen))

    built = mg_mod._build_grid_from_game_cache(cell_px=16)
    assert built is not None
    _, wgrid, _, _ = built
    # 有限高度内陆河必须是不可走 + TERRAIN_RIVER_NARROW
    assert not wgrid.is_walkable(7, 4)
    assert int(wgrid.terrain_code[4, 7]) == TERRAIN_RIVER_NARROW
    # 河岸 NaN 崖唇空缝归为 TERRAIN_CLIFF_1，不再误标假河道
    assert not wgrid.is_walkable(7, 6)
    assert int(wgrid.terrain_code[6, 7]) == TERRAIN_CLIFF_1
    # 河外非 OpenArea 干地高台 (r=13, c=7) 仍保持可走 TERRAIN_FLAT
    assert wgrid.is_walkable(7, 13)
    assert int(wgrid.terrain_code[13, 7]) == TERRAIN_FLAT

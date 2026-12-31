from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace
import struct

import cv2
import numpy as np

from obsyc.agent.action.coastal_route_test import run_coastal_route_test
from obsyc.agent.action.minimap_goto import run_minimap_goto
from obsyc.agent.file_io import write_json
from obsyc.agent.navigation.flat_map import ChunkGrid, rectify_to_square_chunks
from obsyc.agent.navigation.game_cache import GameCacheSet, WorldGrid
from obsyc.agent.navigation.island_cache import IslandCacheStore
from obsyc.agent.navigation.map_objects import ClassicalVoxelObjectDetector, MapObjectResult
from obsyc.agent.navigation.minimap_bridge import (
    MinimapStatePublisher,
    default_minimap_nav_target_path,
    read_minimap_nav_target,
)
from obsyc.agent.navigation.weighted_grid import TERRAIN_FLAT, WeightedTraversableGrid


def _make_btid_bytes(scene: int, map_id: int, cells: list[tuple[int, int]]) -> bytes:
    hdr = struct.pack("<4sIIIII", b"BTID", 2, scene, map_id, 0, 1)
    reg = struct.pack("<6I", 0, 0, 0, 0, 0, len(cells))
    body = b"".join(struct.pack("<hh", gx, gz) for gx, gz in cells)
    return hdr + reg + body


def test_infer_world_grid_preserves_northern_expanded_chunks(tmp_path: Path) -> None:
    btid = tmp_path / "2_10000040_OpenArea.bin"
    # 模拟扩建岛屿（如星海星）：北部延伸至 gz=310（超原硬编码 272），南部 gz=135，东西 gx=323..512。
    btid.write_bytes(_make_btid_bytes(2, 10000040, [(323, 135), (512, 200), (438, 310)]))
    cs = GameCacheSet(
        root=tmp_path,
        uid="101579547",
        scene=2,
        map_id=10000040,
        nav_path=None,
        btid_paths={"OpenArea": btid},
    )
    wg = cs.infer_world_grid()
    assert wg.gx_min == 320
    assert wg.gz_min == 128
    assert wg.width == 208
    assert wg.height == 192
    # 验证北部 gz=310 与南部 gz=135 全部落入栅格且 0 格越界丢失。
    c_north, r_north = wg.grid_position(438, 310)
    c_south, r_south = wg.grid_position(323, 135)
    assert wg.in_bounds(int(c_north), int(r_north))
    assert wg.in_bounds(int(c_south), int(r_south))
    assert WorldGrid.from_meta({"gx_min": 320, "gz_min": 128, "width": 208, "height": 192}) == wg


def test_rectify_out_of_bounds_eliminates_1d_barcode_streaks() -> None:
    src = np.full((128, 128, 3), (120, 130, 88), dtype=np.uint8)
    # 右边界最后一列故意放高频黑白条纹：旧纯 BORDER_REPLICATE 会把它拉成整片水平条形码。
    src[::2, -1] = (250, 250, 250)
    src[1::2, -1] = (10, 10, 10)
    cg = ChunkGrid((0.0, 96.0, 192.0), (0.0, 96.0), 96.0, 96.0, 16)
    rect, valid = rectify_to_square_chunks(src, cg, cell_px=8)
    assert rect.shape == (128, 256, 3)
    assert int(valid[:, 240].max()) == 0
    # 越界区域（x=220..255）行间标准差应已被平滑压低，不再有黑白交替条形码。
    row_diff = np.abs(rect[1:, 230:, :].astype(np.float32) - rect[:-1, 230:, :].astype(np.float32)).mean()
    assert row_diff < 8.0


def test_detector_32px_ignores_green_chunk_grid_lines() -> None:
    # 构造带荧光绿 16×16 区块网格线的 32 px/cell 合成雪地底图：绿线绝不可被误检为建筑。
    img = np.full((512 * 2, 512 * 2, 3), (215, 220, 225), dtype=np.uint8)
    for k in (0, 512, 1023):
        cv2.line(img, (k, 0), (k, 1023), (40, 220, 80), 3)
        cv2.line(img, (0, k), (1023, k), (40, 220, 80), 3)
    det = ClassicalVoxelObjectDetector()
    res = det.detect(img, meta={"tile_px": 32.0, "flat_rectified": True})
    assert len(res.buildings) == 0


def test_navigation_only_auto_selects_a_unique_cached_island(tmp_path: Path) -> None:
    runtime = SimpleNamespace(log=lambda *_: None)
    store = IslandCacheStore(tmp_path / "cache" / "islands")

    def check(expected: str, selected: str = "", explicit: str = "") -> None:
        goto = run_minimap_goto(runtime, island_id=explicit, target_x=50, target_y=60, cache_root=store.root)
        coast = run_coastal_route_test(runtime, island_id=explicit, export_only=True, cache_root=store.root)
        for result in (goto, coast):
            assert not result.succeeded
            assert result.reason == expected
            assert result.island_id == selected

    check("no_island_cache")
    store.save_meta("island_b", {})
    check("incomplete_cache", "island_b")
    store.save_meta("island_a", {})
    check("ambiguous_island_cache")
    check("incomplete_cache", "island_b", explicit="island_b")


def test_minimap_goto_plans_logs_and_arrives(tmp_path: Path, monkeypatch) -> None:
    cache_root = tmp_path / "cache"
    store = IslandCacheStore(cache_root / "islands")
    island_id = "test_island_1234abcd"
    pano = np.full((512, 512, 3), (90, 150, 90), dtype=np.uint8)
    cost = np.ones((16, 16), dtype=np.float32)
    jump = np.zeros((16, 16), dtype=np.uint8)
    tcode = np.full((16, 16), TERRAIN_FLAT, dtype=np.uint8)
    grid = WeightedTraversableGrid(cost=cost, jump_mask=jump, terrain_code=tcode, resolution_px=32, pano_w=512, pano_h=512)
    meta = {
        "island_id": island_id,
        "planet_name": "测试星",
        "flat_rectified": True,
        "pano_w": 512,
        "pano_h": 512,
        "tile_px": 32.0,
        "grid_resolution_px": 32,
        "world_grid": {"gx_min": 320, "gz_min": 128, "width": 16, "height": 16, "meters_per_cell": 0.6},
    }
    store.save_pano(island_id, pano)
    store.save_meta(island_id, meta)
    store.save_grid(island_id, grid)
    store.save_objects(island_id, MapObjectResult())

    target_file = default_minimap_nav_target_path(cache_root)
    write_json(target_file, {"seq": 101, "island_id": island_id, "x": 300.0, "y": 80.0})
    assert read_minimap_nav_target(cache_root) == {"seq": 101, "island_id": island_id, "x": 300.0, "y": 80.0}

    import cv2

    px_per_m = 32.0 / 0.6
    clock_t = [0.0]
    pos_px = [80.0, 80.0]
    cmd = [0.0, 0.0]
    rng = np.random.default_rng(1010)
    base_tex = cv2.resize(rng.integers(50, 210, size=(36, 64, 3), dtype=np.uint8), (1280, 720), interpolation=cv2.INTER_CUBIC)
    for _ in range(180):
        cv2.circle(
            base_tex,
            (int(rng.integers(16, 1264)), int(rng.integers(16, 704))),
            int(rng.integers(6, 16)),
            tuple(int(c) for c in rng.integers(30, 235, size=3)),
            -1,
        )

    monkeypatch.setattr(
        "obsyc.agent.action.minimap_goto._locate_player_anchor",
        lambda *a, **kw: SimpleNamespace(x=pos_px[0], y=pos_px[1], yaw_deg=0.0, yaw_known=True, confidence=0.95),
    )
    monkeypatch.setattr("obsyc.agent.action.minimap_goto.pitch_to_top_down", lambda *a, **kw: None)

    logs: list[str] = []

    class FakeRuntime:
        stopped = False

        def log(self, msg: str, **_: object) -> None:
            logs.append(msg)

        def sleep(self, s: float) -> None:
            dt = float(s)
            clock_t[0] += dt
            mag = float(np.hypot(cmd[0], cmd[1]))
            if mag > 1e-6 and dt > 0.0:
                pos_px[0] += (cmd[1] / mag) * 2.95 * dt * px_per_m
                pos_px[1] += (-cmd[0] / mag) * 2.95 * dt * px_per_m

        def capture(self) -> np.ndarray:
            sx = -int(round((pos_px[0] - 80.0) / px_per_m * 95.0))
            sy = int(round(-(pos_px[1] - 80.0) / px_per_m * 55.0))
            return np.roll(np.roll(base_tex, sx, axis=1), sy, axis=0)

    class FakeDriver:
        adapter = SimpleNamespace(bindings={})
        sprint_controller = SimpleNamespace(is_active=lambda _f: False)

        def move(self, fwd: float, right: float) -> None:
            cmd[0], cmd[1] = float(fwd), float(right)

        def turn(self, _dx: int, _dy: int = 0) -> None:
            pass

        def set_sprint(self, _w: bool, **_: object) -> None:
            pass

        def release_all(self) -> None:
            cmd[0], cmd[1] = 0.0, 0.0

    pub = MinimapStatePublisher(cache_root=cache_root)
    pub.publish(active=True, task_name="minimap_goto", target_xy=(300.0, 80.0), force=True)

    res = run_minimap_goto(
        FakeRuntime(),
        standby_sec=0.0,
        cache_root=cache_root / "islands",
        motion_driver=FakeDriver(),
        clock_fn=lambda: clock_t[0],
    )
    assert res.succeeded
    assert res.reached_targets == 1
    assert any("[路线规划]" in m for m in logs)
    assert any("[路线明细]" in m for m in logs)
    assert any("[定点到达]" in m for m in logs)


def test_align_chunk_grid_lighting_invariant_sunset_sea() -> None:
    from obsyc.agent.navigation.flat_map import detect_chunk_grid
    from obsyc.agent.navigation.game_cache_map import align_chunk_grid_to_world

    # 6x5 区块 = 96x80 格，模拟黄昏暖光海面 BGR=(76,101,64) [HSV H=70 < 75] 与暖色雪陆 BGR=(63,160,195)。
    cx, cy, cs = 6, 5, 16
    gw, gh = cx * cs, cy * cs
    step_x, step_y = 200, 180
    ox, oy = 40, 30
    img = np.full((oy + cy * step_y + 30, ox + cx * step_x - 35, 3), (76, 101, 64), dtype=np.uint8)

    open_mask = np.zeros((gh, gw), dtype=bool)
    open_mask[16:64, 18:76] = True
    # 绘入黄昏陆地像素
    px0 = int(round(ox + (18 / cs) * step_x))
    px1 = int(round(ox + (76 / cs) * step_x))
    py0 = int(round(oy + (16 / cs) * step_y))
    py1 = int(round(oy + (64 / cs) * step_y))
    img[py0:py1, px0:px1] = (63, 160, 195)

    # 绘入 M 图 16x16 荧光绿网格线（东侧最末一条落在画布外，模拟第 13 列相机止点）
    for k in range(cx):
        x = ox + k * step_x
        if 0 <= x < img.shape[1]:
            img[:, max(0, x - 1) : min(img.shape[1], x + 2)] = (60, 235, 110)
    for m in range(cy + 1):
        y = oy + m * step_y
        if 0 <= y < img.shape[0]:
            img[max(0, y - 1) : min(img.shape[0], y + 2), :] = (60, 235, 110)

    wg = WorldGrid(gx_min=320, gz_min=128, width=gw, height=gh, meters_per_cell=0.6)
    nav_h = np.where(open_mask, 1.2, np.nan).astype(np.float32)
    nav_cov = np.where(open_mask, 1.0, 0.0).astype(np.float32)
    world = SimpleNamespace(
        grid=wg,
        nav=SimpleNamespace(height=nav_h, coverage=nav_cov),
        layers={"OpenArea": SimpleNamespace(mask=open_mask)},
    )
    base_cg = detect_chunk_grid(img)
    assert base_cg is not None
    aligned, (res_dc, res_dr), score = align_chunk_grid_to_world(img, base_cg, world)
    assert aligned.chunks_x == cx and aligned.chunks_y == cy
    assert abs(aligned.x_lines[0] - ox) <= 6.0
    assert abs(aligned.y_lines[0] - oy) <= 6.0
    assert abs(res_dc) <= 1 and abs(res_dr) <= 1
    assert score > 0.70


def test_map_player_locator_zoom_max_after_found_and_dark_vignette_arrow() -> None:
    from obsyc.agent.navigation.map_player_locator import (
        MapPlayerLocateState,
        locate_map_player,
        locate_player_on_map_closed_loop,
    )

    # 模拟 1024x576 窗口右下纯黑暗角（V=4 < 18）中的离屏指示器「幻歆 ▶」。
    off_fr = np.full((576, 1024, 3), (6, 8, 8), dtype=np.uint8)
    # 两枚白字铭牌笔画（BGR≈165,185,192）
    cv2.rectangle(off_fr, (898, 421), (907, 431), (165, 185, 192), -1)
    cv2.rectangle(off_fr, (910, 421), (921, 431), (168, 188, 194), -1)
    # 右侧 5px 外的微型右向白三角 ▶（宽 6px 高 7px）
    tri_r = np.array([[926, 422], [932, 426], [926, 430]], dtype=np.int32)
    cv2.fillConvexPoly(off_fr, tri_r, (215, 228, 232))

    det_off = locate_map_player(off_fr, enable_global_fallback=False)
    assert det_off.state == MapPlayerLocateState.OFF_SCREEN
    assert det_off.primary is not None and det_off.primary.white_arrow is not None
    assert det_off.primary.white_arrow.cardinal_direction == "RIGHT"

    # 模拟平移向东后玩家进入视野中央，测试「先找到 -> 点击 + 放大至最大 -> 二次微调居中」流程。
    in_fr = np.full((720, 1280, 3), (45, 95, 55), dtype=np.uint8)
    cv2.rectangle(in_fr, (620, 252), (634, 266), (210, 230, 235), -1)
    cv2.rectangle(in_fr, (638, 252), (654, 266), (210, 230, 235), -1)
    cv2.circle(in_fr, (637, 260), 22, (20, 28, 20), 2)
    cv2.rectangle(in_fr, (620, 252), (634, 266), (210, 230, 235), -1)
    cv2.rectangle(in_fr, (638, 252), (654, 266), (210, 230, 235), -1)
    orange_tri = np.array([[610, 286], [628, 276], [626, 298]], dtype=np.int32)
    cv2.fillConvexPoly(in_fr, orange_tri, (20, 145, 248))

    events: list[str] = []
    frames = [off_fr, in_fr, in_fr, in_fr, in_fr]

    class _FakeRt:
        stopped = False
        idx = 0

        def capture(self) -> np.ndarray:
            return frames[min(self.idx, len(frames) - 1)]

        def hold_key(self, action: str, _s: float) -> None:
            events.append(f"pan:{action}")
            self.idx += 1

        def click(self, x: int, y: int, **_: object) -> None:
            events.append(f"click:{x},{y}")

        def sleep(self, _s: float) -> None:
            pass

        def log(self, _m: str, **_: object) -> None:
            pass

    summary = locate_player_on_map_closed_loop(
        _FakeRt(),
        max_steps=8,
        ensure_map_open=False,
        close_on_finish=False,
        settle_s=0.0,
        zoom_max_after_found=True,
    )
    assert summary.succeeded
    assert events[0] == "pan:right"
    assert events.count("click:46,225") == 8
    assert events.index("pan:right") < events.index("click:46,225")


def test_coastal_patrol_plan_image_and_vector_modulator(tmp_path: Path) -> None:
    from obsyc.agent.action.coastal_route_test import (
        VectorMoveModulator,
        build_coastal_patrol_plan,
        render_coastal_patrol_image,
    )
    from obsyc.agent.navigation.terrain_cost import TERRAIN_WATER_DEEP

    # 32x32 格岛屿：外圈 6 格为深海，中间 20x20 格为可通行陆地。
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
    plan = build_coastal_patrol_plan(grid, cell_meters=0.6, clockwise=True, anchor_step_cells=6)
    assert len(plan.waypoints) >= 8
    assert plan.total_length_m > 20.0

    # 顺时针巡海时大海恒在行进方向左侧（sea_yaw ≈ walk_yaw - 90°）。
    orth_hits = 0
    for wp in plan.waypoints:
        diff = ((wp.sea_yaw_deg - (wp.walk_yaw_deg - 90.0) + 180.0) % 360.0) - 180.0
        if abs(diff) <= 50.0:
            orth_hits += 1
    assert orth_hits >= int(len(plan.waypoints) * 0.75)

    out_png = tmp_path / "coastal_patrol_route.png"
    pano = np.full((gh * 32, gw * 32, 3), (90, 140, 80), dtype=np.uint8)
    render_coastal_patrol_image(pano, plan, out_png)
    assert out_png.is_file() and out_png.stat().st_size > 5000

    # 验证 ΔΣ 向量调制器在任意非 45° 偏角（例如 72°）下长时间积分方向误差 < 2°。
    mod = VectorMoveModulator()
    target_deg = 72.0
    uf, us = math.cos(math.radians(target_deg)), math.sin(math.radians(target_deg))
    sum_f, sum_s = 0.0, 0.0
    for _ in range(120):
        kf, ks, _ = mod.step(uf, us)
        n = math.hypot(kf, ks) or 1.0
        sum_f += kf / n
        sum_s += ks / n
    got_deg = math.degrees(math.atan2(sum_s, sum_f))
    assert abs(got_deg - target_deg) < 2.0


def test_coastal_dock_bypass_and_shallow_shoal_edge() -> None:
    from types import SimpleNamespace
    from obsyc.agent.action._island_flat import (
        _encode_mask_runs,
        compute_coastal_dock_mask,
        decode_mask_runs,
    )
    from obsyc.agent.action.coastal_route_test import build_coastal_patrol_plan
    from obsyc.agent.navigation.terrain_cost import TERRAIN_WATER_DEEP

    # 44x48 格海岛：干地 [8:28, 8:40]，南侧浅滩 [28:38, 18:40]（h=-0.35m，内含 3x3 礁石洞），
    # 西南外伸架空码头 [28:39, 10:15]（h=+0.45m，不在 SeaCatchingArea 内，引桥 [27, 11:14] h=+0.18m）。
    gh, gw = 44, 48
    beach = np.zeros((gh, gw), dtype=bool)
    beach[8:28, 8:40] = True
    sea = np.zeros((gh, gw), dtype=bool)
    sea[28:38, 18:40] = True
    nav_cov = np.zeros((gh, gw), dtype=np.float32)
    nav_h = np.full((gh, gw), np.nan, dtype=np.float32)

    nav_cov[8:28, 8:40] = 1.0
    nav_h[8:28, 8:40] = 0.05
    nav_h[27, 11:14] = 0.18  # 码头引桥斜坡
    nav_cov[28:38, 18:40] = 1.0
    nav_h[28:38, 18:40] = -0.35
    nav_cov[32:35, 27:30] = 0.0  # 浅滩礁石障碍孔洞
    nav_h[32:35, 27:30] = np.nan
    nav_cov[28:39, 10:15] = 1.0  # 架空外伸码头
    nav_h[28:39, 10:15] = 0.45

    layers = {"Beach": SimpleNamespace(mask=beach), "SeaCatchingArea": SimpleNamespace(mask=sea)}
    dock_mask, _ = compute_coastal_dock_mask(layers, nav_cov, nav_h)
    assert np.all(dock_mask[28:39, 10:15])
    assert np.all(dock_mask[27, 11:14])
    assert not np.any(dock_mask[28:38, 18:40])

    walk = (nav_cov >= 0.20) & np.isfinite(nav_h)
    cost = np.where(walk, np.float32(1.0), np.float32(np.inf))
    cost[sea & walk] = 1.25
    tcode = np.where(walk, np.uint8(TERRAIN_FLAT), np.uint8(TERRAIN_WATER_DEEP))
    runs = _encode_mask_runs(dock_mask)
    assert np.array_equal(decode_mask_runs(runs, (gh, gw)), dock_mask)

    grid = WeightedTraversableGrid(
        cost=cost,
        jump_mask=np.zeros((gh, gw), dtype=np.uint8),
        terrain_code=tcode,
        resolution_px=32,
        pano_w=gw * 32,
        pano_h=gh * 32,
        meta={"coastal_dock_runs": runs},
    )
    plan = build_coastal_patrol_plan(grid, cell_meters=0.6, clockwise=True, anchor_step_cells=5)
    cells = [grid.world_to_cell(w.x, w.y) for w in plan.waypoints]
    assert len(cells) >= 20
    assert all(not dock_mask[r, c] for c, r in cells)
    # 路线必须深入南侧浅滩最外沿（row >= 35），而不是退回 row <= 27 的干沙滩。
    shoal_edge_hits = sum(1 for c, r in cells if 20 <= c <= 38 and r >= 35)
    assert shoal_edge_hits >= 8


def test_southern_crop_tab_bar_mask_and_seam_healing() -> None:
    from obsyc.agent.action._flat_wasd import _SAFE_CROP, _build_crop_valid_mask
    from obsyc.agent.navigation.seam_compositor import composite_rows

    # 南缘裁剪下界必须扩展至 >= 0.79，避免截断岛屿最南端约 5.7 行（row 186..191）。
    assert _SAFE_CROP[3] >= 0.79
    vmask = _build_crop_valid_mask(1126, 501)
    assert vmask is not None and vmask.shape == (501, 1126)
    # 左下角「友邻/设施/房屋」页签条为 0，右侧南部有效地图像素（如机场码头/南侧浅滩）为 255。
    assert vmask[478, 120] == 0
    assert vmask[478, 620] == 255

    # 验证带 HUD 孔洞的瓦片拼接时，右侧重叠瓦片能无痕补齐左侧瓦片左下角的页签盲区且不保留伪像素。
    rng = np.random.default_rng(42)
    world_img = rng.integers(50, 210, size=(220, 420, 3), dtype=np.uint8)
    t_mask = np.full((160, 240), 255, dtype=np.uint8)
    t_mask[110:160, 0:90] = 0  # 模拟固定在每帧左下角的 HUD 遮挡块

    t0 = world_img[0:160, 0:240].copy()
    t1 = world_img[0:160, 150:390].copy()
    t0[110:160, 0:90] = (15, 220, 250)  # 注入高亮 HUD 脏色块
    t1[110:160, 0:90] = (15, 220, 250)

    canvas, valid_cov = composite_rows(
        [t0, t1],
        [(0, 0), (150, 0)],
        [[0, 1]],
        [(0, 1)],
        tile_valid_mask=t_mask,
    )
    # t1 左下角的 HUD 区间对应画布 x=[150:240], y=[110:160]，应被 t0 的纯净地图完整覆盖愈合。
    diff = np.abs(canvas[115:155, 155:235].astype(np.int16) - world_img[115:155, 155:235].astype(np.int16))
    assert float(diff.mean()) < 1.5
    assert int(valid_cov[158, 300]) == 255


def test_zoom_max_pan_damping_and_dpp_sigma_yaw_recovery() -> None:
    from obsyc.agent.action.minimap_goto import _locate_player_anchor
    from obsyc.agent.navigation.map_panorama import ISLAND_2D_CONFIG, IslandPanoramaCache
    from obsyc.agent.navigation.map_player_locator import (
        MapPlayerDetection,
        MapPlayerLocateFrameResult,
        MapPlayerLocateState,
        plan_pan_direction,
    )
    from obsyc.agent.navigation.map_session import MapViewSession
    from obsyc.agent.navigation.pose_fusion import PoseConfig, PoseEstimator2D

    # 1. 放大到最大倍率后按键时长必须显著衰减，且同轴反向时再次减半防乒乓发散。
    det = MapPlayerDetection(
        state=MapPlayerLocateState.IN_VIEW,
        player_pos=(640.0, 120.0),
        confidence=0.9,
        name_text="幻歆",
    )
    fr_res = MapPlayerLocateFrameResult(
        state=MapPlayerLocateState.IN_VIEW,
        primary=det,
        all_detections=(det,),
        candidate_plate_count=1,
        frame_width=1280,
        frame_height=720,
    )
    d_wide, h_wide, _ = plan_pan_direction(fr_res, zoomed_max=False)
    d_zmax, h_zmax, _ = plan_pan_direction(fr_res, zoomed_max=True)
    d_rev, h_rev, _ = plan_pan_direction(fr_res, last_dir="south", zoomed_max=True)
    assert d_wide == d_zmax == d_rev == "north"
    assert h_zmax <= int(h_wide * 0.65)
    assert h_rev <= int(h_zmax * 0.65)

    # 2. 在线学出实测 dpp 后，sigma_yaw_per_deg 必须恢复回 0.08，绝不能继续残留 >1.0 导致每 4.5s 弹 M 图。
    cfg = PoseConfig(deg_per_mouse_px=0.046, sigma_yaw_thresh=24.0)
    assert cfg.dpp_source != "measured"
    assert cfg.sigma_yaw_per_deg > 1.0
    pose = PoseEstimator2D(x=100.0, y=100.0, yaw_deg=0.0, config=cfg, yaw_known=True)
    pose.apply_map_anchor(100.0, 100.0, 0.0, allow_online_cal=False, now_sec=1.0, yaw_known=True)
    pose.predict_motion(1.0, move_forward=1.0, dx_mouse=1000.0)
    pose.apply_map_anchor(100.0, 20.0, 102.0, allow_online_cal=True, now_sec=6.0, yaw_known=True)
    pose.predict_motion(1.0, move_forward=1.0, dx_mouse=1000.0)
    pose.apply_map_anchor(100.0, -60.0, 204.0, allow_online_cal=True, now_sec=12.0, yaw_known=True)
    assert pose.dpp_source == "measured"
    assert abs(pose.config.sigma_yaw_per_deg - 0.08) < 1e-6
    # 恢复后即便一次转镜 120°，sigma_yaw 也远低于 24° 重探门限！
    pose.predict_motion(0.2, move_forward=1.0, dx_mouse=1180.0)
    assert pose.sigma_yaw < 16.0

    # 3. flat_wasd_rows 高清底图不得回退到尺度失配的 min 缩放重探。
    pc = IslandPanoramaCache(config=ISLAND_2D_CONFIG, scale=1.0)
    pc.meta = {"stitch_mode": "flat_wasd_rows", "flat_rectified": True}
    seen_modes: list[str] = []

    import obsyc.agent.action.minimap_goto as mg_mod
    orig_reprobe = mg_mod.reprobe_player_on_map
    try:
        mg_mod.reprobe_player_on_map = lambda *a, **kw: (seen_modes.append(kw.get("zoom_mode", "")), None)[1]
        class _DummyRt:
            stopped = False
        _locate_player_anchor(
            _DummyRt(), pc, np.eye(3), session=MapViewSession(), self_name="幻歆", planet_name="星海星",
        )
    finally:
        mg_mod.reprobe_player_on_map = orig_reprobe
    assert seen_modes == ["max"]

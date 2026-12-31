"""回归测试（第4轮项5、6）：多账号目录一致性、纯缓存默认落盘世界尺度、真实停止信号穿透与含空格路径脱敏。"""
from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from obsyc.agent.action._island_flat import run_flat_map_import
from obsyc.agent.action.island_map import _refresh_approach_points, _save_island_artifacts
from obsyc.agent.action.minimap_goto import _ChordExecOutcome, run_minimap_goto
from obsyc.agent.navigation.air_wall import BarrierKind, DynamicBarrierSegment, stamp_barriers_onto_grid
from obsyc.agent.navigation.coordinates import IslandCoordinateMapper, resolve_world_cell_px
from obsyc.agent.navigation.flat_map import ChunkGrid, FlatMapBundle
from obsyc.agent.navigation.game_cache import BtidLayerMask, GameCacheWorld, MapKey, NavGrid, WorldGrid
from obsyc.agent.navigation.game_cache_map import (
    account_cache_tag,
    attach_game_cache,
    build_cache_bundle,
    check_existing_cache_account,
    make_cache_island_id,
    redact_sensitive_path_text,
    resolve_active_cache_uid,
)
from obsyc.agent.navigation.island_cache import IslandCacheStore
from obsyc.agent.navigation.map_objects import MapObjectResult
from obsyc.agent.navigation.models import GameWindowClosed
from obsyc.agent.stats_accounts import detect_account_key
from obsyc.agent.task_control import TaskStopped


def _make_fake_cache_world(wg: WorldGrid | None = None) -> GameCacheWorld:
    grid = wg if wg is not None else WorldGrid(gx_min=320, gz_min=128, width=32, height=32, meters_per_cell=0.6)
    gh, gw = grid.height, grid.width
    open_mask = np.zeros((gh, gw), dtype=bool)
    open_mask[4 : gh - 4, 4 : gw - 4] = True
    heights = np.full((gh, gw), np.nan, dtype=np.float32)
    heights[open_mask] = 0.0
    cov = np.zeros((gh, gw), dtype=np.float32)
    cov[open_mask] = 1.0
    return GameCacheWorld(
        grid=grid,
        key=MapKey(2, 10000040),
        uid="",
        polygons=(),
        nav=NavGrid(height=heights, coverage=cov, flags=open_mask.astype(np.uint16)),
        layers={"OpenArea": BtidLayerMask(name="OpenArea", cells=(), mask=open_mask)},
    )


def _touch_uid_cache_dir(root: Path, uid: str, prefix: str = "2_10000040") -> Path:
    nav_d = root / "Navmesh" / f"Uid_{uid}"
    btid_d = root / "BlockTerrainInfo" / f"Uid_{uid}"
    nav_d.mkdir(parents=True, exist_ok=True)
    btid_d.mkdir(parents=True, exist_ok=True)
    (nav_d / f"navmesh_{prefix}_0.nav").write_bytes(b"NVDB")
    (btid_d / f"{prefix}_OpenArea.bin").write_bytes(b"BTID")
    return nav_d


def test_existing_cache_of_account_a_rejected_when_only_account_b_exists_and_uid_unknown(tmp_path: Path) -> None:
    """活跃 UID 未识别时，本地岛屿缓存属账号 A 但游戏目录仅剩账号 B，必须拦截为 account_cache_mismatch。"""
    game_root = tmp_path / "game_cache"
    _touch_uid_cache_dir(game_root, "200000002")
    tag_a = account_cache_tag("100000001")
    meta_a = {
        "island_id": make_cache_island_id("2_10000040", "100000001"),
        "account_tag": tag_a,
        "map_source": "game_cache",
        "game_cache": {"root": str(game_root), "uid": "100000001", "account_tag": tag_a},
    }
    verdict = check_existing_cache_account(
        meta_a,
        island_id=meta_a["island_id"],
        active_uid="",
        cache_root=game_root,
    )
    assert verdict == "account_cache_mismatch"


def test_stale_account_a_flat_bundle_attaching_account_b_cache_never_reuses_old_dir(tmp_path: Path) -> None:
    """带旧账号 A island_id 的导入文件附加新账号 B 缓存时，不得复用旧账号 A 目录。"""
    store = IslandCacheStore(tmp_path / "islands")
    wg = WorldGrid(gx_min=320, gz_min=128, width=32, height=32, meters_per_cell=0.6)
    world = _make_fake_cache_world(wg)
    xs = tuple(float(i * 16 * 16) for i in range(3))
    ys = tuple(float(i * 16 * 16) for i in range(3))
    cgrid = ChunkGrid(xs, ys, 256.0, 256.0, 16)
    img = np.full((32 * 16, 32 * 16, 3), (95, 145, 95), dtype=np.uint8)

    id_a = make_cache_island_id("2_10000040", "100000001")
    tag_a = account_cache_tag("100000001")
    tag_b = account_cache_tag("200000002")

    # 先为账号 A 落盘一份缓存并写入独立校准
    bundle_a = FlatMapBundle(
        img.copy(),
        cgrid,
        cell_meters=0.6,
        registration={"island_id": id_a, "account_tag": tag_a, "map_source": "flat_cache"},
    )
    rt = SimpleNamespace(stopped=False, log=lambda *a, **kw: None)
    det = SimpleNamespace(detect=lambda *a, **kw: MapObjectResult())
    res_a = run_flat_map_import(
        rt,
        store=store,
        detector=det,
        bundle=bundle_a,
        planet_name="home",
        resolution_px=6,
        export_diagnostic=False,
        refresh_approach=_refresh_approach_points,
        save_artifacts=_save_island_artifacts,
        result_cls=lambda ok, cid, *a, **kw: SimpleNamespace(succeeded=ok, island_id=cid),
        detect_objects=False,
        nav_world=world,
    )
    assert res_a.succeeded and res_a.island_id == id_a
    store.save_calibration(id_a, {"self_player_name": "AccountAOnly"})

    # 现在有一份残留了旧账号 A island_id 的 FlatMapBundle，经 attach_game_cache 附加账号 B 缓存
    stale_bundle = FlatMapBundle(
        img.copy(),
        cgrid,
        cell_meters=0.6,
        registration={"island_id": id_a, "account_tag": tag_a},
    )
    fake_set_b = SimpleNamespace(
        root=tmp_path / "game_b",
        uid="200000002",
        scene=2,
        map_id=10000040,
        prefix="2_10000040",
        nav_path=None,
        to_world_grid=lambda **_: world,
    )
    with patch("obsyc.agent.navigation.game_cache_map.select_cache_set", return_value=fake_set_b):
        attached_b, got_world_b, _ = attach_game_cache(stale_bundle, tmp_path / "game_b", uid="200000002")

    assert "island_id" not in attached_b.registration
    assert attached_b.registration["account_tag"] == tag_b
    res_b = run_flat_map_import(
        rt,
        store=store,
        detector=det,
        bundle=attached_b,
        planet_name="home",
        resolution_px=6,
        export_diagnostic=False,
        refresh_approach=_refresh_approach_points,
        save_artifacts=_save_island_artifacts,
        result_cls=lambda ok, cid, *a, **kw: SimpleNamespace(succeeded=ok, island_id=cid),
        detect_objects=False,
        nav_world=got_world_b,
    )
    assert res_b.succeeded
    assert res_b.island_id != id_a
    assert tag_b in res_b.island_id
    # 账号 A 的校准文件绝未被覆盖
    assert store.load_calibration(id_a).get("self_player_name") == "AccountAOnly"


def test_default_game_cache_save_reload_world_roundtrip_and_minimap_goto_planning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """回归（项5）：默认参数（cell_px=16, resolution_px=6）纯缓存落盘→重载→世界坐标往返、障壁写入与寻路尺度严格一致。"""
    import obsyc.agent.action.minimap_goto as mg_mod

    store = IslandCacheStore(tmp_path / "islands")
    wg = WorldGrid(gx_min=320, gz_min=128, width=32, height=32, meters_per_cell=0.6)
    world = _make_fake_cache_world(wg)
    fake_set = SimpleNamespace(
        root=tmp_path / "game_cache",
        uid="300000003",
        scene=2,
        map_id=10000040,
        prefix="2_10000040",
        nav_path=None,
        to_world_grid=lambda **_: world,
    )
    # 1. 默认 cell_px=16 建纯缓存 bundle，并以默认 resolution_px=6 落盘
    with patch("obsyc.agent.navigation.game_cache_map.select_cache_set", return_value=fake_set):
        bundle, built_world, _ = build_cache_bundle(tmp_path / "game_cache", uid="300000003")
    assert bundle.image.shape[:2] == (32 * 16, 32 * 16)
    assert bundle.meters_per_pixel == pytest.approx(0.6 / 16.0, rel=1e-6)

    rt_imp = SimpleNamespace(stopped=False, log=lambda *a, **kw: None)
    imp = run_flat_map_import(
        rt_imp,
        store=store,
        detector=SimpleNamespace(detect=lambda *a, **kw: MapObjectResult()),
        bundle=bundle,
        planet_name="home",
        resolution_px=6,  # 默认导航栅格分辨率 6 px，与 16 px 世界格解耦
        export_diagnostic=False,
        refresh_approach=_refresh_approach_points,
        save_artifacts=_save_island_artifacts,
        result_cls=lambda ok, cid, *a, **kw: SimpleNamespace(succeeded=ok, island_id=cid),
        detect_objects=False,
        nav_world=built_world,
    )
    assert imp.succeeded
    cid = imp.island_id

    # 2. 重载检查：meta/mapper 必须解析出 16.0 px/世界格（绝非 6.0 px/导航格）
    meta = store.load_meta(cid) or {}
    grid = store.load_grid(cid)
    assert grid is not None and grid.resolution_px == 6
    assert resolve_world_cell_px(meta, world_grid=wg, grid=grid, pano_size=(512, 512)) == pytest.approx(16.0, abs=1e-4)

    mapper = IslandCoordinateMapper.from_island_cache(store, cid)
    assert mapper.cell_px == pytest.approx(16.0, abs=1e-4)
    wx_in, wz_in = mapper.cell_to_world_xy(10.5, 12.5)
    px_map, py_map = mapper.cell_to_pano(10.5, 12.5)
    assert (px_map, py_map) == pytest.approx((10.5 * 16.0, 12.5 * 16.0), abs=1e-3)
    cu_back, cv_back = mapper.pano_to_cell(px_map, py_map)
    wx_back, wz_back = mapper.cell_to_world_xy(cu_back, cv_back)
    assert math.hypot(wx_back - wx_in, wz_back - wz_in) < 1e-4

    # 3. 动态空气墙写入 6 px 导航栅格时，须按比例精准封堵对应世界米制位置（而非错打到 2.67× 偏位）
    mid_wx, mid_wz = mapper.cell_to_world_xy(16.0, 16.0)
    bar = DynamicBarrierSegment(
        center_xz=(mid_wx, mid_wz),
        normal_xz=(1.0, 0.0),
        tangent_xz=(0.0, 1.0),
        half_width_m=0.8,
        thickness_m=0.6,
        kind=BarrierKind.CONFIRMED_AIR_WALL,
        hits=2,
    )
    stamped = stamp_barriers_onto_grid(grid, wg, [bar], margin_m=0.1)
    mid_nc, mid_nr = grid.world_to_cell(16.0 * 16.0, 16.0 * 16.0)
    assert not np.isfinite(stamped.cost[mid_nr, mid_nc])

    # 4. 重载后直接用 target_world_xz 调用 run_minimap_goto，验证下发弦长严格按 16 px/格 物理距离计算（4 格 = 2.4 m，而非 6.4 m）
    start_px = mapper.cell_to_pano(10.0, 16.0)
    goal_wx, goal_wz = mapper.cell_to_world_xy(14.0, 16.0)  # 东移恰好 4 格 = 2.4 m
    monkeypatch.setattr(mg_mod, "pitch_to_top_down", lambda *a, **kw: None)
    monkeypatch.setattr(
        mg_mod,
        "_locate_player_anchor",
        lambda *a, **kw: SimpleNamespace(x=start_px[0], y=start_px[1], yaw_deg=0.0, yaw_known=True, confidence=0.95),
    )
    seen_distances_m: list[float] = []

    def _rec_chord(_rt, _drv, *, distance_m: float, **_kw) -> _ChordExecOutcome:
        seen_distances_m.append(float(distance_m))
        return _ChordExecOutcome(
            executed_m=distance_m, effective_move_s=distance_m / 2.95, elapsed_s=0.3, motion_verified=True
        )

    monkeypatch.setattr(mg_mod, "_execute_modulated_chord", _rec_chord)
    clock_t = [0.0]
    fake_fr = np.zeros((720, 1280, 3), dtype=np.uint8)
    rt_nav = SimpleNamespace(
        stopped=False,
        log=lambda *a, **kw: None,
        sleep=lambda s: clock_t.__setitem__(0, clock_t[0] + float(s)),
        capture=lambda: fake_fr,
    )
    drv = SimpleNamespace(
        adapter=SimpleNamespace(bindings={"jump": "space"}),
        sprint_controller=SimpleNamespace(is_active=lambda _f: False),
        move=lambda *a, **kw: None,
        turn=lambda *a, **kw: None,
        set_sprint=lambda *a, **kw: None,
        release_all=lambda: None,
    )
    res = run_minimap_goto(
        rt_nav,
        island_id=cid,
        target_world_xz=(goal_wx, goal_wz),
        standby_sec=0.0,
        cache_root=store.root,
        account_uid="300000003",
        motion_driver=drv,
        checkpoint_density="low",
        fixed_camera=True,
        prefer_navmesh=False,
        precision_final_approach=False,
        clock_fn=lambda: clock_t[0],
    )
    assert res.succeeded
    assert seen_distances_m
    total_cmd_m = sum(seen_distances_m)
    assert 2.0 <= total_cmd_m <= 2.8, f"expected ~2.4m chord total (16px/cell), got {total_cmd_m:.2f}m"


@pytest.mark.parametrize("exc_cls", [TaskStopped, GameWindowClosed])
def test_runtime_control_flow_exceptions_propagate_through_real_detect_account_key(
    exc_cls: type[BaseException],
) -> None:
    """回归（项6）：不 mock detect_account_key，直接从 Runtime capture/ocr 注入停止异常，须原样向上穿透。"""
    class _StopOnCaptureRt:
        stopped = False

        def capture(self) -> np.ndarray:
            raise exc_cls("capture interrupted")

        def ocr(self, *, roi, frame=None):
            del roi, frame
            return ()

    with pytest.raises(exc_cls):
        detect_account_key(_StopOnCaptureRt())  # type: ignore[arg-type]
    with pytest.raises(exc_cls):
        resolve_active_cache_uid(_StopOnCaptureRt())

    class _StopOnOcrRt:
        stopped = False

        def capture(self) -> np.ndarray:
            return np.full((720, 1280, 3), 80, dtype=np.uint8)

        def ocr(self, *, roi, frame=None):
            del roi, frame
            raise exc_cls("ocr interrupted")

    with pytest.raises(exc_cls):
        detect_account_key(_StopOnOcrRt())  # type: ignore[arg-type]
    with pytest.raises(exc_cls):
        resolve_active_cache_uid(_StopOnOcrRt())


def test_redact_sensitive_path_text_masks_spaced_and_quoted_paths() -> None:
    """回归（项6）：含空格用户名、带引号异常文本与 POSIX/Windows 路径必须完整脱敏且不泄露 UID。"""
    samples = [
        r"FileNotFoundError: [Errno 2] No such file or directory: 'C:\Users\John Doe\AppData\LocalLow\MiHoYo\Uid_99887766\nav.bytes'",
        r'Failed reading "C:\Users\Jane Smith\My Game Files\Uid_11223344\scene 2.btid" right now',
        r"游戏缓存 B 读取失败：C:\Users\John Doe\AppData\LocalLow\Uid_99887766（权限不足）",
        r"Read error on /Users/John Doe/Library/Application Support/Uid_55667788/world.nav: denied",
    ]
    for raw in samples:
        out = redact_sensitive_path_text(raw)
        assert "John Doe" not in out
        assert "Jane Smith" not in out
        assert "AppData" not in out
        assert "Application Support" not in out
        assert "99887766" not in out
        assert "11223344" not in out
        assert "55667788" not in out
        assert "<path>/" in out

    p_out = redact_sensitive_path_text(Path(r"C:\Users\John Doe\AppData\Uid_77889900\island.nav"))
    assert p_out == "<path>/island.nav"

    # 额外边界：括号目录名（Program Files (x86) / copy / backup）、裸用户名目录与分号双路径
    extra_cases = [
        (r"C:\Program Files (x86)\Game\Alice\Uid_12345678\secret.dat", "<path>/secret.dat"),
        (r"D:\foo (copy)\bar\baz.bin", "<path>/baz.bin"),
        (r"Reading (C:\Users\Alice\cache (backup)\nav.nvdb) failed", "Reading (<path>/nav.nvdb) failed"),
        (r"C:\Users\Alice Smith", "<path>"),
        (r"C:\Users\Alice\a.nav; D:\Users\Bob\b.btid", "<path>/a.nav; <path>/b.btid"),
        (
            r"Failed on C:\Users\Alice\data\nav.bytes permission denied",
            "Failed on <path>/nav.bytes permission denied",
        ),
    ]
    for raw, expected in extra_cases:
        out = redact_sensitive_path_text(raw)
        assert out == expected, f"raw={raw!r} -> {out!r} != {expected!r}"
        for secret in ("Alice", "Bob", "Smith", "12345678", "Program Files"):
            assert secret not in out


def test_check_existing_cache_account_falls_back_to_default_root_when_recorded_root_deleted(
    tmp_path: Path,
) -> None:
    """meta['game_cache']['root'] 失效或被删除时，必须回退探测 default_game_cache_root 防止绕过拦截。"""
    default_root = tmp_path / "default_game_cache"
    _touch_uid_cache_dir(default_root, "200000002")
    stale_deleted_root = tmp_path / "removed_drive" / "game_cache"
    tag_a = account_cache_tag("100000001")
    meta_a = {
        "island_id": make_cache_island_id("2_10000040", "100000001"),
        "account_tag": tag_a,
        "map_source": "game_cache",
        "game_cache": {"root": str(stale_deleted_root), "uid": "100000001", "account_tag": tag_a},
    }
    with patch(
        "obsyc.agent.navigation.game_cache_map.default_game_cache_root",
        return_value=default_root,
    ):
        assert check_existing_cache_account(meta_a, island_id=meta_a["island_id"], active_uid="") == "account_cache_mismatch"


def test_attach_terrain_and_navmesh_reject_tag_mismatch_and_multi_account_unknown_uid(
    tmp_path: Path,
) -> None:
    """无 game_cache.uid 但有 account_tag，或活跃 UID 未知且本地有双账号时，高程/NavMesh 均须拒绝挂接。"""
    from obsyc.agent.action._island_flat import attach_terrain_from_meta, try_flat_map_source
    from obsyc.agent.action.island_map import _probe_game_cache_world
    from obsyc.agent.action.minimap_goto import _try_load_navmesh_graph
    from obsyc.agent.navigation.weighted_grid import WeightedTraversableGrid

    game_root = tmp_path / "game_cache"
    _touch_uid_cache_dir(game_root, "100000001")
    _touch_uid_cache_dir(game_root, "200000002")

    tag_a = account_cache_tag("100000001")
    wg_meta = {"gx_min": 320, "gz_min": 128, "width": 32, "height": 32, "meters_per_cell": 0.6}
    meta_tag_only = {
        "island_id": make_cache_island_id("2_10000040", "100000001"),
        "account_tag": tag_a,
        "game_cache": {"root": str(game_root), "scene": 2, "map_id": 10000040},
        "world_grid": wg_meta,
    }
    logs: list[str] = []
    rt_b = SimpleNamespace(stopped=False, log=logs.append)
    grid = WeightedTraversableGrid(
        cost=np.ones((32, 32), dtype=np.float32),
        jump_mask=np.zeros((32, 32), dtype=np.uint8),
        terrain_code=np.zeros((32, 32), dtype=np.uint8),
        resolution_px=6,
    )

    with patch("obsyc.agent.navigation.game_cache_map.resolve_active_cache_uid", return_value="200000002"):
        assert attach_terrain_from_meta(rt_b, grid, meta_tag_only) is False
        assert _probe_game_cache_world(rt_b, dict(meta_tag_only), game_root) == (None, None)
    assert _try_load_navmesh_graph(meta_tag_only, active_uid="200000002") is None

    # 活跃 UID 未知 + 磁盘存在双账号，即使 meta 带旧 uid 也绝不能绕过 strict_multi_account
    meta_with_uid = dict(meta_tag_only)
    meta_with_uid["game_cache"] = {**meta_tag_only["game_cache"], "uid": "100000001"}
    with patch("obsyc.agent.navigation.game_cache_map.resolve_active_cache_uid", return_value=""):
        assert attach_terrain_from_meta(rt_b, grid, meta_with_uid) is False
        assert _probe_game_cache_world(rt_b, dict(meta_with_uid), game_root) == (None, None)
    assert _try_load_navmesh_graph(meta_with_uid, active_uid="") is None

    # flat_cache 多账号歧义必须返回 ambiguous_account_cache，禁止降级覆盖他人目录
    flat_dir = tmp_path / "flat_in"
    flat_dir.mkdir(parents=True, exist_ok=True)
    xs = tuple(float(i * 16 * 16) for i in range(3))
    ys = tuple(float(i * 16 * 16) for i in range(3))
    FlatMapBundle(
        image=np.full((512, 512, 3), 90, dtype=np.uint8),
        grid=ChunkGrid(xs, ys, 256.0, 256.0, 16),
        registration={"planet_name": "home"},
    ).save(flat_dir)
    store = IslandCacheStore(tmp_path / "islands_flat")
    with patch("obsyc.agent.navigation.game_cache_map.resolve_active_cache_uid", return_value=""):
        res = try_flat_map_source(
            rt_b,
            store=store,
            detector=SimpleNamespace(detect=lambda img, meta=None: MapObjectResult()),
            map_source="flat_cache",
            flat_map_dir=flat_dir,
            resolution_px=6,
            export_diagnostic=False,
            refresh_approach=lambda obj, g: obj,
            save_artifacts=lambda *a, **kw: "",
            result_cls=lambda succeeded=False, reason="": SimpleNamespace(succeeded=succeeded, reason=reason),
            game_cache_root=game_root,
        )
    assert res is not None and res.succeeded is False and res.reason == "ambiguous_account_cache"


def test_calibrators_skip_mismatched_account_islands(tmp_path: Path) -> None:
    """GridDiffCalibrator 与 ImageRecognitionCalibrator 必须跳过非当前账号的本地缓存岛屿。"""
    from obsyc.agent.navigation.grid_diff_localizer import GridDiffCalibrator
    from obsyc.agent.navigation.positioning import ImageRecognitionCalibrator

    store = IslandCacheStore(tmp_path / "islands")
    cid_a = make_cache_island_id("2_10000040", "100000001")
    tag_a = account_cache_tag("100000001")
    store.save_pano(cid_a, np.full((64, 64, 3), 80, dtype=np.uint8))
    store.save_meta(
        cid_a,
        {
            "island_id": cid_a,
            "account_tag": tag_a,
            "map_source": "game_cache",
            "game_cache": {"uid": "100000001", "account_tag": tag_a},
            "world_grid": {"gx_min": 320, "gz_min": 128, "width": 32, "height": 32, "meters_per_cell": 0.6},
        },
    )
    rt = SimpleNamespace(stopped=False, capture=lambda: np.zeros((720, 1280, 3), dtype=np.uint8))
    with patch("obsyc.agent.navigation.grid_diff_localizer.resolve_active_cache_uid", return_value="200000002"):
        gd_cal = GridDiffCalibrator()
        pos = gd_cal.calibrate(
            rt,
            cache_root=store.root,
            plain_frame=np.zeros((720, 1280, 3), dtype=np.uint8),
            grid_frame=np.zeros((720, 1280, 3), dtype=np.uint8),
            toggle_load_grid=False,
        )
        assert pos is None

    fake_summary = SimpleNamespace(
        succeeded=True,
        final_state=SimpleNamespace(value="in_view"),
        pan_steps=0,
        zoomed_to_max=True,
        reached_boundary=False,
        elapsed_seconds=0.1,
        message="ok",
        frame=np.zeros((720, 1280, 3), dtype=np.uint8),
        detection=None,
    )
    with (
        patch("obsyc.agent.navigation.positioning.resolve_active_cache_uid", return_value="200000002"),
        patch("obsyc.agent.navigation.positioning.locate_player_on_map_closed_loop", return_value=fake_summary),
        patch("obsyc.agent.navigation.positioning.close_map_safe"),
    ):
        img_cal = ImageRecognitionCalibrator()
        assert img_cal.calibrate(rt, cache_root=store.root) is None


def test_grid_diff_terrain_code_scaling_with_default_16px_world_and_6px_nav_grid() -> None:
    """默认 cell_px=16 / grid.resolution_px=6 下，热锁相深水拒绝必须按世界格比例索引 terrain_code。"""
    from obsyc.agent.navigation.grid_diff_localizer import (
        GridDiffCalibrator,
        GridPoint,
        MapZoomEndpoint,
        MapZoomReading,
        RegistrationResult,
    )
    from obsyc.agent.navigation.terrain_cost import TERRAIN_WATER_DEEP

    wg = WorldGrid(gx_min=320, gz_min=128, width=32, height=32, meters_per_cell=0.6)
    # 512x512 pano @ 6px/cell -> nav grid shape (85, 85); 东半陆地仅在世界格 col >= 16 -> nav col >= 42
    tc = np.full((85, 85), TERRAIN_WATER_DEEP, dtype=np.uint8)
    tc[40:80, 40:80] = 0  # 世界格 (20, 20) 映射到 nav (53, 53) 是陆地，但未缩放索引 (20, 20) 是深水！

    class _ElevProv:
        terrain_code = tc

        def sample_elevation(self, col: float, row: float) -> tuple[float, float, int]:
            return (0.0, 1.0, 0)

    mapper = IslandCoordinateMapper(
        world_grid=wg,
        cell_px=16.0,
        island_id="scale_test",
        elevation_provider=_ElevProv(),  # type: ignore[arg-type]
    )
    cal = GridDiffCalibrator()
    fake_reg = RegistrationResult(
        point=GridPoint(20.0, 20.0),
        score=0.92,
        second_peak_margin=0.25,
        stage="phase_lock",
        error_cells=0.05,
        used_perspective_grid=True,
    )
    fr = np.zeros((720, 1280, 3), dtype=np.uint8)
    cap = {
        "eff_phase_anchor": (0.5, 0.5),
        "eff_phase_row_offset": 0.0,
        "yaw_deg": 0.0,
        "pan_steps": 0,
        "opened_here": False,
        "cardinal8": "N",
    }
    zr = MapZoomReading(fraction=1.0, endpoint=MapZoomEndpoint.MAX, bottom_bar_detected=True)
    with (
        patch("obsyc.agent.navigation.grid_diff_localizer.resolve_phase_lock_without_atlas", return_value=fake_reg),
        patch("obsyc.agent.navigation.grid_diff_localizer.resolve_cold_start_phase_lock_without_atlas", return_value=None),
    ):
        pos = cal._try_hot_phase_lock(
            frame=fr,
            eff_grid_frame=fr,
            cap=cap,
            phase_mapper=mapper,
            direct_prior=GridPoint(20.0, 20.0),
            eff_hs=1.0,
            eff_vs=1.0,
            zoom_reading=zr,
        )
    assert pos is not None
    assert math.isclose(pos.grid_cell[0], 20.0, abs_tol=1e-6)


def test_map_zoom_reader_supports_ultrawide_21_9_and_16_10_scales() -> None:
    """21:9 (horizontal_scale=0.744) 与 16:10 (vertical_scale=0.90) 下左侧缩放滑块必须准确读数。"""
    from obsyc.agent.navigation.map_zoom import MapZoomReader

    # 21:9 归一化 1280x720 帧：左边缘滑块向左侧收缩至 x * hs
    hs = 0.744
    fr_uw = np.zeros((720, 1280, 3), dtype=np.uint8)
    # 滑块中点 frac=0.5 -> ny = (0.3514 + 0.5202)/2 = 0.4358 -> y=314; x 位于 [0.025*hs, 0.048*hs]*1280 = [24, 46]
    x0 = int(round(0.026 * hs * 1280))
    x1 = int(round(0.046 * hs * 1280))
    y_mid = int(round(0.5 * (MapZoomReader.TRACK_TOP_NORM_Y + MapZoomReader.TRACK_BOTTOM_NORM_Y) * 720))
    fr_uw[y_mid : y_mid + 8, x0:x1] = (20, 210, 240)  # BGR 黄色
    frac_uw = MapZoomReader.estimate_zoom_fraction(fr_uw, horizontal_scale=hs, vertical_scale=1.0)
    assert frac_uw is not None and abs(frac_uw - 0.5) <= 0.04

    # 16:10 归一化 1280x720 帧：轨道纵向按 0.5 + (y - 0.5) * vs 缩放
    vs = 0.90
    fr_1610 = np.zeros((720, 1280, 3), dtype=np.uint8)
    y_max_1610 = int(round((0.5 + (MapZoomReader.TRACK_TOP_NORM_Y - 0.5) * vs) * 720))
    fr_1610[y_max_1610 : y_max_1610 + 8, 34:58] = (20, 210, 240)
    frac_1610 = MapZoomReader.estimate_zoom_fraction(fr_1610, horizontal_scale=1.0, vertical_scale=vs)
    assert frac_1610 is not None and frac_1610 >= 0.95


def test_householder_heading_refinement_does_not_clip_right_side_of_21_9_desquashed_frame() -> None:
    """21:9 去压扁自然宽帧 (1720x720) 右侧区域 (x=1500) 箭头复核时不得被 16:9 UI 掩码截断。"""
    import cv2
    from obsyc.agent.navigation.map_player_locator import (
        MapOrangeArrowInfo,
        _refine_orange_heading_with_householder,
    )

    frame = np.full((720, 1720, 3), (80, 130, 80), dtype=np.uint8)
    # 在右侧 x=1500, y=360 画一个朝东 (compass=90°) 的亮橙色等腰三角形
    tri = np.array([[1516, 360], [1488, 346], [1488, 374]], dtype=np.int32)
    cv2.fillConvexPoly(frame, tri, (20, 125, 245))
    # 故意给错的初始朝向 (0° 北)，验证 Householder 能检出并修正到 ~90° 东
    wrong_orange = MapOrangeArrowInfo(
        bbox=(1488, 346, 28, 28),
        centroid=(1497.0, 360.0),
        tip=(1497.0, 346.0),
        facing_vec=(0.0, -1.0),
        facing_angle_deg=-90.0,
        compass_heading_deg=0.0,
        area=390,
        base_len=28.0,
        height_len=28.0,
        solidity=0.95,
        mean_h=15.0,
        mean_s=220.0,
        mean_v=245.0,
        mean_lab_a=165.0,
        edge_sharpness=20.0,
        is_blurred=False,
        confidence=0.90,
    )
    refined = _refine_orange_heading_with_householder(frame, wrong_orange, scale=1.0)
    assert abs(((refined.compass_heading_deg - 90.0 + 180.0) % 360.0) - 180.0) <= 12.0


def test_untagged_flat_import_never_overwrites_account_tagged_directory(tmp_path: Path) -> None:
    """回归（第5轮项6）：无账号标签平面图导入命中图像相似的带账号标签目录时，严禁静默覆写。"""
    store = IslandCacheStore(tmp_path / "islands")
    xs = tuple(float(i * 16 * 16) for i in range(3))
    ys = tuple(float(i * 16 * 16) for i in range(3))
    cgrid = ChunkGrid(xs, ys, 256.0, 256.0, 16)
    img = np.full((32 * 16, 32 * 16, 3), (95, 145, 95), dtype=np.uint8)
    img[60:220, 80:260] = (145, 180, 125)

    tag_a = account_cache_tag("100000001")
    rt = SimpleNamespace(stopped=False, log=lambda *a, **kw: None)
    det = SimpleNamespace(detect=lambda *a, **kw: MapObjectResult())

    # 1. 先以账号 A 落盘（非 cache_ 前缀的常规 dHash 匹配目录，携带 account_tag）
    bundle_a = FlatMapBundle(
        img.copy(),
        cgrid,
        cell_meters=0.6,
        registration={"account_tag": tag_a, "map_source": "flat_cache"},
    )
    res_a = run_flat_map_import(
        rt,
        store=store,
        detector=det,
        bundle=bundle_a,
        planet_name="home",
        resolution_px=6,
        export_diagnostic=False,
        refresh_approach=_refresh_approach_points,
        save_artifacts=_save_island_artifacts,
        result_cls=lambda ok, iid, *a, **kw: SimpleNamespace(succeeded=ok, island_id=iid),
        detect_objects=False,
    )
    assert res_a.succeeded
    cal_a = store.load_calibration(res_a.island_id)
    cal_a["v_walk_px_s"] = 88.88
    store.save_calibration(res_a.island_id, cal_a)

    # 2. 用图像完全一致但无任何账号标签的普通平面图导入（当前活跃 UID 未知或为账号 B）
    untagged_bundle = FlatMapBundle(img.copy(), cgrid, cell_meters=0.6, registration={"map_source": "flat"})
    for active_uid in ("", "200000002"):
        with patch("obsyc.agent.action._island_flat.resolve_active_cache_uid", return_value=active_uid):
            res_u = run_flat_map_import(
                rt,
                store=store,
                detector=det,
                bundle=untagged_bundle,
                planet_name="home",
                resolution_px=6,
                export_diagnostic=False,
                refresh_approach=_refresh_approach_points,
                save_artifacts=_save_island_artifacts,
                result_cls=lambda ok, iid, *a, **kw: SimpleNamespace(succeeded=ok, island_id=iid),
                detect_objects=False,
            )
        assert res_u.succeeded
        assert res_u.island_id != res_a.island_id, f"untagged import overwrote account A dir under active_uid={active_uid!r}"
        assert store.load_calibration(res_a.island_id).get("v_walk_px_s") == 88.88
        assert (store.load_meta(res_a.island_id) or {}).get("account_tag") == tag_a
        if active_uid == "200000002":
            tag_b = account_cache_tag("200000002")
            assert res_u.island_id.endswith(f"_{tag_b}")
            assert (store.load_meta(res_u.island_id) or {}).get("account_tag") == tag_b

    # 3. 即使导入 bundle 显式携带了旧账号 A 的 island_id，在账号 B 或未知 UID 下也严禁覆写账号 A 目录
    stale_id_bundle = FlatMapBundle(
        img.copy(),
        cgrid,
        cell_meters=0.6,
        registration={"island_id": res_a.island_id, "map_source": "flat"},
    )
    for active_uid in ("", "200000002"):
        with patch("obsyc.agent.action._island_flat.resolve_active_cache_uid", return_value=active_uid):
            res_s = run_flat_map_import(
                rt,
                store=store,
                detector=det,
                bundle=stale_id_bundle,
                planet_name="home",
                resolution_px=6,
                export_diagnostic=False,
                refresh_approach=_refresh_approach_points,
                save_artifacts=_save_island_artifacts,
                result_cls=lambda ok, iid, *a, **kw: SimpleNamespace(succeeded=ok, island_id=iid),
                detect_objects=False,
            )
        assert res_s.succeeded
        assert res_s.island_id != res_a.island_id
        assert store.load_calibration(res_a.island_id).get("v_walk_px_s") == 88.88


def test_redact_sensitive_path_text_handles_brackets_commas_trailing_spaces_and_never_raises() -> None:
    """回归（第5轮项7）：合法特殊字符（[] {} （） , ;）及未配对括号目录完整脱敏，尾随空格与异常对象绝不抛错。"""
    cases = [
        (r"C:\Users\Example [Work]\AppData\Uid_123456\nav.bin", "<path>/nav.bin"),
        (r"Error [C:\Users\Example [Work]\nav.bin] failed", "Error [<path>/nav.bin] failed"),
        (r"D:\Users\Alice, Bob\data\map.bin", "<path>/map.bin"),
        (r"C:\Users\Alice\dir;v2\secret.dat", "<path>/secret.dat"),
        (r"C:\Users\Alice\a.nav, D:\Users\Bob\b.btid", "<path>/a.nav, <path>/b.btid"),
        (r"failed: C:\Users\Alice\foo.bin, retry later", "failed: <path>/foo.bin, retry later"),
        (r"C:\Users\Alice{1}\secret.nav", "<path>/secret.nav"),
        (r"C:\Users\Alice（1）\secret.nav", "<path>/secret.nav"),
        (r"C:\Users\Alice\dir\{guid-123}\secret.nav", "<path>/secret.nav"),
        (r"C:\Users\Alice]b\secret.nav", "<path>/secret.nav"),
        (r"C:\Users\Alice)b\secret.nav", "<path>/secret.nav"),
        (r"C:\Users\Alice\My (bad] path\secret.nav", "<path>/secret.nav"),
        (r"C:\Users\Alice\My [bad) path\secret.nav", "<path>/secret.nav"),
        (r"C:\Users\Alice\sub)next\secret.nav", "<path>/secret.nav"),
        (r"C:\Users\Alice\sub]next\secret.nav", "<path>/secret.nav"),
        (r"C:\Users\Alice\My Folder (v1]\sub)extra", "<path>/sub)extra"),
        ("C:\\Users\\Alice\\foo.bin ", "<path>/foo.bin "),
        ("C:\\Users\\Alice ", "<path> "),
        ("C:\\Users\\Alice\\Uid_99887766   ", "<path>/Uid_<redacted>   "),
    ]
    for raw, expected in cases:
        out = redact_sensitive_path_text(raw)
        assert out == expected, f"raw={raw!r} -> {out!r} != {expected!r}"
        for secret in ("Example", "Alice", "Bob", "123456", "99887766", "AppData", "guid-123", "My Folder"):
            assert secret not in out

    class _BadStr:
        def __str__(self) -> str:
            raise RuntimeError("boom")

    assert redact_sensitive_path_text(_BadStr()) == "<redacted>"


def test_synthetic_game_cache_pano_stays_cache_only_and_uses_cold_phase_lock(tmp_path: Path) -> None:
    """回归（第5轮补充1）：纯缓存合成预览图落盘后仍视为纯缓存模式，绝不跳过零全景冷启动去跑拼接图集配准。"""
    from obsyc.agent.action.minimap_goto import _load_verified_island_cache
    from obsyc.agent.navigation.game_cache_map import is_synthetic_cache_pano
    from obsyc.agent.navigation.grid_diff_localizer import GridDiffCalibrator
    from obsyc.agent.navigation.weighted_grid import WeightedTraversableGrid

    store = IslandCacheStore(tmp_path / "islands")
    cid = make_cache_island_id("2_10000040", "300000003")
    tag = account_cache_tag("300000003")
    pano_preview = np.full((256, 256, 3), (86, 138, 86), dtype=np.uint8)
    grid = WeightedTraversableGrid(
        cost=np.ones((32, 32), dtype=np.float32),
        jump_mask=np.zeros((32, 32), dtype=np.uint8),
        terrain_code=np.zeros((32, 32), dtype=np.uint8),
        resolution_px=8,
    )
    meta = {
        "island_id": cid,
        "planet_name": "home",
        "account_tag": tag,
        "map_source": "game_cache",
        "world_cell_px": 8.0,
        "tile_px": 8.0,
        "grid_resolution_px": 8,
        "world_grid": {"gx_min": 320, "gz_min": 128, "width": 32, "height": 32, "meters_per_cell": 0.6},
    }
    store.save_pano(cid, pano_preview)
    store.save_grid(cid, grid)
    store.save_meta(cid, meta)
    assert is_synthetic_cache_pano(meta) is True
    assert is_synthetic_cache_pano({"map_source": "pano"}) is False

    rt = SimpleNamespace(stopped=False, log=lambda *a, **kw: None, capture=lambda: np.zeros((720, 1280, 3), dtype=np.uint8))
    with patch("obsyc.agent.action.minimap_goto.resolve_active_cache_uid", return_value="300000003"):
        loaded = _load_verified_island_cache(
            rt,
            store,
            island_id=cid,
            game_cache_root=None,
            account_uid="300000003",
            use_game_cache=False,
            prefer_navmesh=False,
        )
    assert hasattr(loaded, "is_cache_only") and loaded.is_cache_only is True

    # GridDiffCalibrator 面对带合成预览 pano.png 的纯缓存岛屿，必须走 _try_cold_phase_lock 而非 _try_register_stitched_atlas
    gd_cal = GridDiffCalibrator()
    cold_called = [0]
    atlas_called = [0]
    fr = np.zeros((720, 1280, 3), dtype=np.uint8)
    with (
        patch("obsyc.agent.navigation.grid_diff_localizer.resolve_active_cache_uid", return_value="300000003"),
        patch.object(
            gd_cal,
            "_try_cold_phase_lock",
            side_effect=lambda *a, **kw: (cold_called.__setitem__(0, cold_called[0] + 1), None)[1],
        ),
        patch.object(
            gd_cal,
            "_try_register_stitched_atlas",
            side_effect=lambda *a, **kw: (atlas_called.__setitem__(0, atlas_called[0] + 1), None)[1],
        ),
    ):
        gd_cal.calibrate(
            rt,
            cache_root=store.root,
            island_id=cid,
            plain_frame=fr,
            grid_frame=fr,
            toggle_load_grid=False,
        )
    assert cold_called[0] == 1
    # 即便进入 _try_register_stitched_atlas，也必须跳过 map_source=='game_cache' 的合成预览图
    res_atlas = gd_cal._try_register_stitched_atlas(
        runtime=rt,
        store=store,
        cids=[cid],
        coord_mapper=None,
        frame=fr,
        eff_grid_frame=fr,
        cap={"eff_anchor": (0.5, 0.5), "eff_plate_box": None, "yaw_deg": 0.0, "pan_steps": 0, "opened_here": False, "cardinal8": "N"},
        prior_gp=None,
        predicted_pano_xy=None,
        max_prior_radius_cells=None,
        projection=None,
        eff_hs=1.0,
        eff_vs=1.0,
        zoom_reading=gd_cal.zoom_reader.read(fr),
    )
    assert res_atlas is None

    # ImageRecognitionCalibrator / match_existing_island_id / run_calibrate_motion 同样绝不把合成预览图当真实全景底图
    from obsyc.agent.action.motion_calibrate_action import run_calibrate_motion
    from obsyc.agent.navigation.map_rectify import match_existing_island_id
    from obsyc.agent.navigation.positioning import ImageRecognitionCalibrator

    store.save_center_thumb(cid, pano_preview)
    store.save_objects(cid, MapObjectResult())
    assert match_existing_island_id(store.root, "home", pano_preview) is None
    cal_res = run_calibrate_motion(rt, island_id=cid, cache_root=store.root)
    assert cal_res.succeeded is False and cal_res.reason == "synthetic_cache_pano_unsupported"

    fake_summary = SimpleNamespace(
        succeeded=True, final_state=SimpleNamespace(value="in_view"), pan_steps=0, zoomed_to_max=True,
        reached_boundary=False, elapsed_seconds=0.1, message="ok", frame=fr, detection=None,
    )
    with (
        patch("obsyc.agent.navigation.positioning.resolve_active_cache_uid", return_value="300000003"),
        patch("obsyc.agent.navigation.positioning.locate_player_on_map_closed_loop", return_value=fake_summary),
        patch("obsyc.agent.navigation.positioning.close_map_safe"),
    ):
        assert ImageRecognitionCalibrator().calibrate(rt, cache_root=store.root, island_id=cid) is None

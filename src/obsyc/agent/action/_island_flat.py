"""平面 M 图（A）导入建图的独立执行块，避免 `island_map.py` 继续膨胀。

调用方传入 `refresh_approach` / `save_artifacts` / `result_cls`，本模块不反向
import `island_map`，以免初始化期循环依赖。
"""
from __future__ import annotations

from dataclasses import replace
import datetime as _dt
from pathlib import Path
from typing import Any, Callable
import zlib

import cv2
import numpy as np

from obsyc.agent.img_types import F32Array, Frame, MaskBool
from obsyc.agent.navigation.flat_map import FlatMapBundle
from obsyc.agent.navigation.game_cache_map import (
    account_cache_tag,
    check_existing_cache_account,
    extract_cache_account_tag,
    redact_sensitive_path_text,
    resolve_active_cache_uid,
)
from obsyc.agent.navigation.island_cache import (
    IslandCacheStore, default_calibration, default_overrides,
)
from obsyc.agent.navigation.jump_edges import DEGRADE_NOTE, build_grid_terrain, resample_height
from obsyc.agent.navigation.map_objects import MapObjectDetector, MapObjectResult
from obsyc.agent.navigation.map_rectify import build_island_id, compute_center_dhash, match_existing_island_id
from obsyc.agent.navigation.models import GameWindowClosed
from obsyc.agent.navigation.terrain_cost import (
    HardMaskConfig, TERRAIN_BRIDGE, TERRAIN_BUILDING, TERRAIN_CLIFF_1, TERRAIN_FLAT,
    TERRAIN_RIVER_NARROW, TERRAIN_TREE_TRUNK, TERRAIN_WATER_DEEP, apply_hard_mask,
)
from obsyc.agent.navigation.weighted_grid import build_weighted_grid_from_panorama, decode_building_mask
from obsyc.agent.task_control import TaskStopped

# 海面 / navmesh 之外虚空的硬掩膜开关。
# 实测：生产栅格 29.8% 的"可走格"落在 navmesh 之外（高度 NaN，台阶过滤对它们无从判断），
# 开它会改变可行走域（一批格从可走变不可走），所以默认关闭，等主控看过
# `.build/pathfind2/REPORT.md §5` 的影响量化再决定。
HARD_MASK_ENABLED: bool = False


def resolve_flat_map_dir(store: IslandCacheStore, raw: str | Path | None) -> Path:
    """定位平面图目录：显式路径优先，否则用 `cache/flat_map`。"""
    if raw not in (None, ""):
        return Path(raw).expanduser()
    return store.root / "flat_map"


def _compute_island_interior_mask(layers: dict[str, Any], nav_cov: F32Array, nav_h: F32Array) -> tuple[MaskBool, MaskBool]:
    """区分岛屿陆地内包络 `inland_mask` 与外部连通海洋/大型水系 `water_body_mask`。

    防止码头边海面夕阳阴影（`nav_cov=0` 的海面）被当成 3D 建筑孔洞，也防止陆地内部家具/悬崖微缝
    被标成 `TERRAIN_WATER_DEEP`（半透明蓝水格）。
    """
    gh, gw = nav_cov.shape
    sea_m = layers["SeaCatchingArea"].mask if "SeaCatchingArea" in layers else np.zeros((gh, gw), dtype=bool)
    fish_m = layers["Fishing"].mask if "Fishing" in layers else np.zeros((gh, gw), dtype=bool)
    dry_land = np.zeros((gh, gw), dtype=bool)
    for lname in ("OpenArea", "Beach", "RiverBank", "Farmland", "Cliff"):
        if lname in layers:
            dry_land |= layers[lname].mask
    solid_land = dry_land | ((nav_cov >= 0.22) & np.isfinite(nav_h) & (~sea_m) & (~fish_m))

    # 从四边外海 floodFill 标记外部连通海洋，被陆地围合的内部建筑/障碍孔洞保留在 inland_mask 内。
    pad = np.ones((gh + 2, gw + 2), dtype=np.uint8)
    pad[1:-1, 1:-1] = (~solid_land).astype(np.uint8)
    cv2.floodFill(pad, np.zeros((gh + 4, gw + 4), dtype=np.uint8), (0, 0), (2,))
    ext_ocean = pad[1:-1, 1:-1] == 2

    # 内陆水体 = 钓鱼池塘层 + 面积 >= 18 格且非干地层的河道/水湾无网格区（排除家具/树隙等零星 1~6 格碰撞洞）。
    raw_unwalk = (~solid_land) & (~ext_ocean)
    river_like = np.zeros((gh, gw), dtype=bool)
    if np.any(raw_unwalk):
        n_cc, lbl, st, _ = cv2.connectedComponentsWithStats(raw_unwalk.astype(np.uint8), connectivity=8)
        rb_m = layers["RiverBank"].mask if "RiverBank" in layers else np.zeros((gh, gw), dtype=bool)
        rb_near = cv2.dilate(rb_m.astype(np.uint8), np.ones((3, 3), dtype=np.uint8)) > 0 if np.any(rb_m) else rb_m
        for k in range(1, n_cc):
            area = int(st[k, cv2.CC_STAT_AREA])
            comp = lbl == k
            if area >= 22 and np.any(comp & rb_near):
                river_like |= comp
    water_body = ext_ocean | fish_m | river_like | (sea_m & (~dry_land))
    inland = (~ext_ocean) & (~fish_m) & (~river_like) & (~(sea_m & (~dry_land)))
    return inland, water_body


def _encode_mask_runs(mask: MaskBool) -> list[int]:
    """将二维布尔掩膜压缩为一维游程 `[start_idx, length, ...]`，便于无损存入 `grid.meta` JSON。"""
    flat = np.asarray(mask, dtype=bool).reshape(-1)
    if not np.any(flat):
        return []
    padded = np.concatenate(([False], flat, [False]))
    diffs = np.diff(padded.astype(np.int8))
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0]
    runs: list[int] = []
    for s, e in zip(starts.tolist(), ends.tolist()):
        runs.extend((int(s), int(e - s)))
    return runs


def decode_mask_runs(runs: Any, shape: tuple[int, int]) -> MaskBool:
    """从 `grid.meta` 的一维游程列表还原二维布尔掩膜。"""
    gh, gw = int(shape[0]), int(shape[1])
    total = gh * gw
    flat = np.zeros(total, dtype=bool)
    if isinstance(runs, (list, tuple)):
        for idx in range(0, len(runs) - 1, 2):
            try:
                s = max(0, int(runs[idx]))
                ln = max(0, int(runs[idx + 1]))
            except (TypeError, ValueError):
                continue
            if s < total and ln > 0:
                flat[s : min(total, s + ln)] = True
    return flat.reshape((gh, gw))


def compute_coastal_dock_mask(
    layers: dict[str, Any], nav_cov: F32Array, nav_h: F32Array,
) -> tuple[MaskBool, MaskBool]:
    """从 BTID + NVDB 提取外伸海面架空码头/栈桥掩膜 `dock_mask` 与陆地层外侧海区 `ext_outside_dry`。

    判据（实测对齐 `2_10000040` 南部机场码头 310 格与 `2_10000031` 西/南双栈桥）：
    - 伸出 BTID 干地层闭运算外包络、不属于 `SeaCatchingArea` 浅滩层、且 `nav_h >= -0.05m` 的架空导航网格为码头主体；
    - 连带并入与码头主体紧邻（3 格内）的 `Beach` 引桥斜坡格（`nav_h >= 0.12m`），使巡海路线从引桥根部平滑绕过。
    """
    gh, gw = nav_cov.shape
    nav_walk = (nav_cov >= 0.20) & np.isfinite(nav_h)
    dry_btid = np.zeros((gh, gw), dtype=bool)
    for lname in ("Beach", "OpenArea", "Cliff", "RiverBank", "Farmland"):
        if lname in layers:
            dry_btid |= layers[lname].mask
    if not np.any(dry_btid):
        return np.zeros((gh, gw), dtype=bool), np.zeros((gh, gw), dtype=bool)

    dry_closed = cv2.morphologyEx(dry_btid.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), dtype=np.uint8)) > 0
    pad = np.ones((gh + 2, gw + 2), dtype=np.uint8)
    pad[1:-1, 1:-1] = (~dry_closed).astype(np.uint8)
    cv2.floodFill(pad, np.zeros((gh + 4, gw + 4), dtype=np.uint8), (0, 0), (2,))
    ext_outside_dry = pad[1:-1, 1:-1] == 2

    sea_m = layers["SeaCatchingArea"].mask if "SeaCatchingArea" in layers else np.zeros((gh, gw), dtype=bool)
    dock_core = nav_walk & ext_outside_dry & (~sea_m) & (nav_h >= -0.05)
    if not np.any(dock_core):
        return np.zeros((gh, gw), dtype=bool), ext_outside_dry

    dock_near = cv2.dilate(dock_core.astype(np.uint8), np.ones((7, 7), dtype=np.uint8)) > 0
    beach_m = layers["Beach"].mask if "Beach" in layers else np.zeros((gh, gw), dtype=bool)
    raw_dock = dock_core | (nav_walk & beach_m & (nav_h >= 0.12) & dock_near)
    n_cc, lbl, st, _ = cv2.connectedComponentsWithStats(raw_dock.astype(np.uint8), connectivity=8)
    dock_mask = np.zeros((gh, gw), dtype=bool)
    for k in range(1, n_cc):
        if int(st[k, cv2.CC_STAT_AREA]) >= 16:
            dock_mask |= lbl == k
    return dock_mask, ext_outside_dry


def filter_buildings_by_nav_world(
    obj_result: MapObjectResult, world: Any, resolution_px: int,
) -> MapObjectResult:
    """在 1:1 区块对齐的世界栅格上，用 Unity 3D 烘焙的内陆 NVDB 碰撞孔洞过滤 2D 误检假建筑（雪地露草、木码头、海面夕阳阴影）。"""
    nav = getattr(world, "nav", None)
    wgrid = getattr(world, "grid", None)
    if nav is None or wgrid is None or not obj_result.buildings or resolution_px <= 0:
        return obj_result
    nav_cov = np.asarray(nav.coverage, dtype=np.float32)
    nav_h = np.asarray(nav.height, dtype=np.float32)
    gh, gw = nav_cov.shape
    layers = getattr(world, "layers", {}) or {}
    inland_mask, water_body = _compute_island_interior_mask(layers, nav_cov, nav_h)
    dry_land = np.zeros((gh, gw), dtype=bool)
    for lname in ("OpenArea", "Beach", "RiverBank", "Farmland", "Cliff"):
        if lname in layers:
            dry_land |= layers[lname].mask

    kept = []
    for bd in obj_result.buildings:
        bx, by, bw, bh = bd.bbox
        c0, r0 = max(0, int(bx // resolution_px)), max(0, int(by // resolution_px))
        c1, r1 = min(gw, int((bx + bw) // resolution_px) + 1), min(gh, int((by + bh) // resolution_px) + 1)
        if c1 <= c0 or r1 <= r0:
            continue
        fg = decode_building_mask(bd.mask)
        if fg is not None and fg.size > 0:
            fg_cells = cv2.resize((fg > 0).astype(np.uint8), (c1 - c0, r1 - r0), interpolation=cv2.INTER_AREA) > 0.25
        else:
            fg_cells = np.ones((r1 - r0, c1 - c0), dtype=bool)
        tot_fg = max(1, int(np.count_nonzero(fg_cells)))
        inland_fg = fg_cells & inland_mask[r0:r1, c0:c1] & (~water_body[r0:r1, c0:c1])
        inland_cnt = int(np.count_nonzero(inland_fg))
        # 绝不把落在海面/码头水影上的色块（如码头夕阳阴影）当成建筑。
        if inland_cnt < 6 or (inland_cnt / float(tot_fg)) < 0.40:
            continue
        # 周围 1 格环带必须紧邻真实陆地层（排除孤立海上礁石/栈桥边缘灯柱）。
        er0, ec0 = max(0, r0 - 1), max(0, c0 - 1)
        er1, ec1 = min(gh, r1 + 1), min(gw, c1 + 1)
        if float(dry_land[er0:er1, ec0:ec1].mean()) < 0.25:
            continue
        inland_holes = int(np.count_nonzero(inland_fg & (nav_cov[r0:r1, c0:c1] < 0.25)))
        if inland_holes >= 5 and (inland_holes / float(inland_cnt)) >= 0.26:
            kept.append(bd)
    if len(kept) == len(obj_result.buildings):
        return obj_result
    for idx, bd in enumerate(kept, start=1):
        bd.id = f"bldg_{idx:04d}"
    new_meta = dict(obj_result.meta)
    new_meta["nvdb_filtered_buildings"] = len(obj_result.buildings) - len(kept)
    new_meta["building_count"] = len(kept)
    return replace(obj_result, buildings=kept, meta=new_meta)


def attach_terrain(
    runtime: Any, grid: Any, world: Any, cell_meters: float, cache_dir: Path | None = None,
    nav_path: Path | str | None = None, *, fuse_exact_cells: bool = False,
) -> bool:
    """把 world grid 高程 + 跳边挂到加权栅格；不可用时只告警、绝不阻断建图（纯 2D 退化）。"""
    nav = getattr(world, "nav", None)
    if nav is None or getattr(nav, "height", None) is None:
        runtime.log(f"[警告] {DEGRADE_NOTE}")
        return False
    layers = getattr(world, "layers", {}) or {}
    nav_h_raw = np.asarray(nav.height, dtype=np.float32)
    nav_cov_raw = np.asarray(nav.coverage, dtype=np.float32)
    exact_1to1 = bool(fuse_exact_cells) and nav_h_raw.shape == grid.shape
    if exact_1to1:
        sea_m = layers["SeaCatchingArea"].mask if "SeaCatchingArea" in layers else np.zeros(grid.shape, dtype=bool)
        fish_m = layers["Fishing"].mask if "Fishing" in layers else np.zeros(grid.shape, dtype=bool)
        cliff_m = layers["Cliff"].mask if "Cliff" in layers else np.zeros(grid.shape, dtype=bool)
        dry_land = np.zeros(grid.shape, dtype=bool)
        for lname in ("OpenArea", "Beach", "RiverBank", "Farmland", "Cliff"):
            if lname in layers:
                dry_land |= layers[lname].mask
        inland_mask, water_body = _compute_island_interior_mask(layers, nav_cov_raw, nav_h_raw)

        # 1) 4x4 亚格采样下只要 nav_cov >= 0.20 且非池塘/树干即真实可走（消除 2x2 采样在崖边/栈桥板缝处的散点死格）；
        #    同时清理 2D 颜色在黄昏阴影下残留的伪窄河/伪深水标记。
        walk_nav = (
            (grid.terrain_code != TERRAIN_TREE_TRUNK)
            & (nav_cov_raw >= 0.20)
            & np.isfinite(nav_h_raw)
            & (~fish_m)
        )
        rescue = (~np.isfinite(grid.cost)) & walk_nav
        if np.any(rescue):
            base_c = np.where(cliff_m[rescue], 2.2, np.where(nav_cov_raw[rescue] < 0.50, 1.6, 1.0))
            grid.cost[rescue] = base_c.astype(np.float32)
            grid.terrain_code[rescue] = np.where(cliff_m[rescue], TERRAIN_CLIFF_1, TERRAIN_FLAT).astype(np.uint8)
        false_2d_water = (
            walk_nav
            & dry_land
            & ((grid.terrain_code == TERRAIN_RIVER_NARROW) | (grid.terrain_code == TERRAIN_WATER_DEEP))
        )
        if np.any(false_2d_water):
            grid.terrain_code[false_2d_water] = np.where(cliff_m[false_2d_water], TERRAIN_CLIFF_1, TERRAIN_FLAT).astype(np.uint8)
            grid.cost[false_2d_water] = np.where(cliff_m[false_2d_water], 2.2, 1.0).astype(np.float32)

        # 2) 用 NVDB 硬可行域（coverage_min=0.19）封死深海、池塘（Fishing）、无桥宽河与真实 3D 建筑/家具碰撞孔洞；
        #    半透明蓝色 TERRAIN_WATER_DEEP 仅赋给真实连通水系/池塘，陆地内部 3D 障碍孔洞统一标为 TERRAIN_BUILDING，
        #    彻底消除陆地与码头上的零散单个蓝色噪点格！
        counts = apply_hard_mask(
            grid, nav_h_raw, coverage=nav_cov_raw, sea_layer=fish_m,
            cfg=HardMaskConfig(unmapped=True, sea=True, sea_height_m=-2.0, coverage_min=0.19, keep_codes=(TERRAIN_BRIDGE,)),
        )
        blocked_now = (~np.isfinite(grid.cost)) & (grid.terrain_code != TERRAIN_TREE_TRUNK)
        true_water_blocked = blocked_now & water_body
        inland_obs_blocked = blocked_now & (~water_body) & inland_mask
        grid.terrain_code[true_water_blocked] = TERRAIN_WATER_DEEP
        grid.terrain_code[inland_obs_blocked] = TERRAIN_BUILDING

        dock_mask, ext_outside_dry = compute_coastal_dock_mask(layers, nav_cov_raw, nav_h_raw)
        grid.meta["coastal_dock_runs"] = _encode_mask_runs(dock_mask)
        grid.meta["coastal_dock_cells"] = int(np.count_nonzero(dock_mask))

        # 3) NVDB 烘焙的赶海浅滩区（SeaCatchingArea 及紧邻浅水过渡带，h≈-0.56..-0.05m，flags=1）
        #    直至浅滩最外沿在游戏内均真实可涉水通行；赋予温和涉水代价 1.25（内陆砍树仍微倾向干地 1.0，
        #    巡海与浅滩定点寻路可直走浅滩最外沿，同时避免在诊断图上涂抹伪窄河色块）。
        shoal_walk = (
            np.isfinite(grid.cost)
            & ((sea_m & (~dry_land)) | (ext_outside_dry & (nav_h_raw < -0.05)))
            & (~dock_mask)
            & (grid.terrain_code != TERRAIN_BRIDGE)
        )
        if np.any(shoal_walk):
            grid.cost[shoal_walk] = np.float32(1.25)
            grid.terrain_code[shoal_walk] = TERRAIN_FLAT
        runtime.log(
            f"游戏缓存逐格融合完成：封禁水域/建筑障碍 {counts['blocked']} 格（内陆3D障碍 {int(np.count_nonzero(inland_obs_blocked))} 格），"
            f"可走浅滩 {int(np.count_nonzero(shoal_walk))} 格，识别外伸码头 {int(np.count_nonzero(dock_mask))} 格，"
            f"总可通行 {counts['walkable_after']} 格。"
        )
    elif HARD_MASK_ENABLED:
        # 必须在 build_grid_terrain 之前封格：跳边表按目标栅格的可走掩膜映射，先封才跳不进水里。
        sea = layers.get("SeaCatchingArea")
        counts = apply_hard_mask(
            grid, resample_height(nav_h_raw, grid.shape),
            coverage=resample_height(nav_cov_raw, grid.shape),
            sea_layer=None if sea is None else sea.mask,
            cfg=HardMaskConfig(),
        )
        runtime.log(
            f"地形硬掩膜已启用：封 {counts['blocked']} 格（海面 {counts['sea']} / "
            f"navmesh 外虚空 {counts['unmapped']}），可走 {counts['walkable_before']} -> {counts['walkable_after']}"
        )
    walkable = np.isfinite(grid.cost)
    walk_crc = zlib.crc32(np.packbits(np.ascontiguousarray(walkable).reshape(-1)).tobytes()) & 0xFFFFFFFF
    cell_m = float(cell_meters)
    key = f"{getattr(world, 'prefix', '')}:{grid.shape}:{cell_m:.4f}:{walk_crc:08x}"
    if nav_path is not None:
        try:
            st = Path(nav_path).stat()
            key = f"{nav_path}:{int(st.st_mtime)}:{st.st_size}:{grid.shape}:{cell_m:.4f}:{walk_crc:08x}"
        except OSError:
            pass
    try:
        terrain = build_grid_terrain(
            np.asarray(nav.height, dtype=np.float32), walkable=walkable, grid_shape=grid.shape,
            cell_meters=cell_m, nav_walkable=np.asarray(nav.coverage, dtype=np.float32) >= 0.45,
            cache_path=(Path(cache_dir) / "jump_edges.npz") if cache_dir else None, cache_key=key,
        )
    except (OSError, ValueError, TypeError) as exc:
        runtime.log(f"[警告] 高程场构建失败（{exc}），{DEGRADE_NOTE}")
        return False
    if terrain is None:
        runtime.log(f"[警告] {DEGRADE_NOTE}（NavGrid.height 不可用或 NaN 过多）")
        return False
    grid.terrain = terrain
    kinds = terrain.jumps.kinds if terrain.jumps is not None else {}
    runtime.log(
        f"高程导航已启用：{grid.shape[0]}×{grid.shape[1]} 栅格、{cell_m:.3f} m/格，"
        f"跳边 {terrain.jumps.count if terrain.jumps else 0} 条（上 {kinds.get('up', 0)} / 下 {kinds.get('down', 0)} / "
        f"跨缝 {kinds.get('gap', 0)}）；0.6 m 台阶必须跳，A* 不再直接翻台。"
    )
    return True


def attach_terrain_from_meta(runtime: Any, grid: Any, meta: dict[str, Any] | None) -> bool:
    """pano 建图/增量更新：按 meta 里的 `game_cache` + `world_grid` 回挂高程（失败只告警不改图）。"""
    info = (meta or {}).get("game_cache")
    wg = (meta or {}).get("world_grid")
    if not isinstance(info, dict) or not isinstance(wg, dict):
        runtime.log(f"[警告] {DEGRADE_NOTE}（meta 无 game_cache/world_grid）")
        return False
    try:
        from obsyc.agent.navigation.game_cache import WorldGrid
        from obsyc.agent.navigation.game_cache_map import (
            check_existing_cache_account,
            resolve_active_cache_uid,
            select_cache_set,
        )
        # 米制格宽必须行列一致：不校验就会把全岛高度硬拉成残图的行数，高程错位。
        m_per_w = float(wg["meters_per_cell"]) * float(wg["width"])
        m_per_h = float(wg["meters_per_cell"]) * float(wg["height"])
        cell_m = m_per_w / max(1.0, float(grid.shape[1]))
        cell_m_y = m_per_h / max(1.0, float(grid.shape[0]))
        if abs(cell_m / cell_m_y - 1.0) > 0.20:
            runtime.log(
                f"[警告] M 图覆盖范围与全岛不符（横 {cell_m:.3f} m/格 vs 纵 {cell_m_y:.3f} m/格），"
                f"本次不挂接高程；请在 M 图里关闭「区域加载网格」后重新建图。{DEGRADE_NOTE}"
            )
            return False
        active_uid = resolve_active_cache_uid(runtime)
        acct_status = check_existing_cache_account(
            meta,
            island_id=str((meta or {}).get("island_id") or ""),
            active_uid=active_uid,
            cache_root=info.get("root"),
        )
        if acct_status != "ok":
            runtime.log(f"[警告] 缓存高程归属校验未通过（{acct_status}），已跳过跨账号高程挂接。{DEGRADE_NOTE}")
            return False
        meta_uid = str(info.get("uid") or "").strip()
        eff_uid = active_uid or meta_uid
        chosen = select_cache_set(
            info.get("root"),
            uid=eff_uid,
            scene=info.get("scene"),
            map_id=info.get("map_id"),
            strict_multi_account=True,
        )
        if chosen is None:
            raise FileNotFoundError("缓存集不存在或已被清理")
        wg_obj = WorldGrid.from_meta(wg)
        world = chosen.to_world_grid(grid=wg_obj, samples=4)
    except (TaskStopped, GameWindowClosed):
        raise
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        runtime.log(f"[警告] 游戏缓存高程不可用（{redact_sensitive_path_text(exc)}），{DEGRADE_NOTE}")
        return False
    exact = bool((meta or {}).get("flat_rectified")) and world.grid.height == grid.shape[0] and world.grid.width == grid.shape[1]
    return attach_terrain(runtime, grid, world, cell_m, nav_path=chosen.nav_path, fuse_exact_cells=exact)


def run_flat_map_import[T](
    runtime: Any,
    *,
    store: IslandCacheStore,
    detector: MapObjectDetector,
    bundle: FlatMapBundle,
    planet_name: str,
    resolution_px: int = 6,
    export_diagnostic: bool = True,
    refresh_approach: Callable[[Any, Any], Any],
    save_artifacts: Callable[..., str],
    result_cls: Callable[..., T],
    detect_objects: bool = True,
    nav_world: Any = None,
    nav_path: Path | str | None = None,
) -> T:
    """把 BPP 的 `live_stitched_square.png` 平面图导入为本地底图（A 的离线入口）。

    不重新跑 M 图采集，直接复用扫描产物里的 16×16 网格；同时把
    `meters_per_pixel` 写进 meta，后续速度标定可直接做 px/s→m/s。
    """
    clean_pano = bundle.image
    if clean_pano is None or clean_pano.size == 0:
        runtime.log("平面图导入失败：图像为空。")
        return result_cls(succeeded=False, reason="flat_map_empty")
    ph, pw = clean_pano.shape[:2]
    center_rect = (
        cv2.resize(clean_pano, (1280, 720), interpolation=cv2.INTER_AREA)
        if (pw, ph) != (1280, 720) else clean_pano.copy()
    )
    det_meta: dict[str, Any] = {
        "scale": 1.0, "unwarp": None, "flat_map": True,
        "chunk_grid": bundle.grid.to_dict() if bundle.grid is not None else None,
        "meters_per_pixel": bundle.meters_per_pixel,
    }
    obj_result = (
        detector.detect(clean_pano, meta=det_meta) if detect_objects
        else MapObjectResult(detector="game_cache", meta={"source": "game_cache"})
    )
    grid = build_weighted_grid_from_panorama(
        clean_pano, buildings=obj_result.buildings, trees=obj_result.trees,
        resolution_px=resolution_px, valid_mask=None,
    )
    obj_result = refresh_approach(obj_result, grid)
    reg = bundle.registration if isinstance(bundle.registration, dict) else {}
    bundle_cache_id = str(reg.get("island_id") or "").strip()
    reg_acct_tag = extract_cache_account_tag(reg, island_id="")
    id_acct_tag = extract_cache_account_tag(None, island_id=bundle_cache_id)
    acct_tag = reg_acct_tag or id_acct_tag
    active_uid = resolve_active_cache_uid(runtime)
    active_tag = account_cache_tag(active_uid)
    use_bundle_id = bool(bundle_cache_id and (not reg_acct_tag or id_acct_tag == reg_acct_tag))
    if use_bundle_id:
        existing_meta_by_id = store.load_meta(bundle_cache_id)
        existing_tag_by_id = (
            extract_cache_account_tag(existing_meta_by_id, island_id=bundle_cache_id)
            if existing_meta_by_id is not None
            else ""
        )
        # 校验 bundle 显式 island_id 是否与当前活跃账号及磁盘既有目录归属一致，防止旧/伪造 island_id 跨账号覆写。
        if acct_tag and active_tag and acct_tag != active_tag:
            use_bundle_id = False
            acct_tag = active_tag
        elif existing_meta_by_id is not None:
            if acct_tag:
                if existing_tag_by_id != acct_tag:
                    use_bundle_id = False
            else:
                if existing_tag_by_id:
                    if not (active_tag and existing_tag_by_id == active_tag):
                        use_bundle_id = False
                elif check_existing_cache_account(existing_meta_by_id, island_id=bundle_cache_id, active_uid=active_uid) != "ok":
                    use_bundle_id = False
    if use_bundle_id:
        # 纯缓存 bundle 已通过账号归属核验，保留其隔离标识，严禁被基于图像的 dHash 匹配覆盖成他账号目录。
        island_id = bundle_cache_id
        existing_id: str | None = island_id if store.load_meta(island_id) is not None else None
        if not acct_tag and active_tag:
            acct_tag = active_tag
    else:
        if not acct_tag and active_tag:
            acct_tag = active_tag
        matched_id = match_existing_island_id(store.root, planet_name, center_rect)
        if matched_id:
            matched_meta = store.load_meta(matched_id) or {}
            matched_tag = extract_cache_account_tag(matched_meta, island_id=matched_id)
            if acct_tag:
                if matched_tag != acct_tag:
                    matched_id = None
            else:
                # 当前导入未携带账号标签且无法识别活跃 UID：严禁覆写已归属特定账号的目录。
                if matched_tag:
                    matched_id = None
                elif check_existing_cache_account(matched_meta, island_id=matched_id, active_uid=active_uid) != "ok":
                    matched_id = None
        existing_id = matched_id
        if existing_id:
            island_id = existing_id
        else:
            base_id = build_island_id(planet_name, center_rect)
            island_id = f"{base_id}_{acct_tag}" if acct_tag else base_id
    if nav_world is not None:
        attach_terrain(runtime, grid, nav_world, float(bundle.meters_per_pixel) * grid.resolution_px,
                       store.island_dir(island_id), nav_path=nav_path)
    else:
        runtime.log(f"[警告] {DEGRADE_NOTE}（本次建图未附加游戏缓存）")
    overrides = store.load_overrides(island_id) if existing_id else default_overrides()
    calibration = store.load_calibration(island_id) if existing_id else default_calibration()
    calibration["meters_per_pixel"] = round(float(bundle.meters_per_pixel), 8)
    calibration["cell_meters"] = round(float(bundle.cell_meters), 6)
    world_cell_px = (
        float(bundle.cell_meters) / max(float(bundle.meters_per_pixel), 1e-6)
        if (bundle.meters_per_pixel and float(bundle.meters_per_pixel) > 0.0)
        else (float(bundle.grid.cell_width_px) if bundle.grid is not None else float(resolution_px))
    )
    meta = dict(bundle.to_meta())
    meta.update({
        "island_id": island_id, "planet_name": planet_name,
        "center_dhash": compute_center_dhash(center_rect),
        "rectify": {"source": "flat_chunk_grid"},
        "H_rect": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        "map_source": str(bundle.registration.get("map_source", "flat")),
        "grid_resolution_px": int(resolution_px),
        "world_cell_px": round(float(world_cell_px), 6),
        "tile_px": round(float(world_cell_px), 6),
        "tile_count": 1, "raw_tile_count": 1, "tile_w": pw, "tile_h": ph,
        "canvas_w": pw, "canvas_h": ph, "west_x": 0.0, "east_x": float(pw),
        "north_y": 0.0, "south_y": float(ph),
        "built_at": _dt.datetime.now().isoformat(timespec="seconds"),
    })
    if acct_tag:
        meta["account_tag"] = acct_tag
    diag_path = save_artifacts(
        store, island_id, clean_pano, center_rect, meta, grid, obj_result, overrides,
        calibration=calibration, export_diagnostic=export_diagnostic,
    )
    active = [t for t in obj_result.trees if not t.removed]
    fruit_n = sum(1 for t in active if t.species == "fruit")
    runtime.log(
        f"平面图导入完成：{island_id}（{planet_name}），尺寸={pw}×{ph}，"
        f"识别树木 {len(active)} 棵（果树 {fruit_n}）、建筑 {len(obj_result.buildings)} 处；"
        f"尺度={bundle.meters_per_pixel:.6f} m/px。"
    )
    return result_cls(
        True, island_id, planet_name, len(active), fruit_n, len(active) - fruit_n,
        len(obj_result.buildings), False, diag_path, "flat_map_imported",
    )


def try_flat_map_source[T](
    runtime: Any, *, store: IslandCacheStore, detector: MapObjectDetector,
    map_source: str, flat_map_dir: str | Path | None, resolution_px: int,
    export_diagnostic: bool, refresh_approach: Callable[[Any, Any], Any],
    save_artifacts: Callable[..., str], result_cls: Callable[..., T],
    game_cache_root: str | Path | None = None,
) -> T | None:
    """`map_source=flat*` 时读取平面图；非平面源返回 None 交给主流程。"""
    source = str(map_source or "pano").strip().lower()
    if source not in ("flat", "flat_scan", "flat_map", "game_cache", "flat_cache"):
        return None
    if source == "game_cache":
        try:
            from obsyc.agent.navigation.game_cache_map import (
                AmbiguousGameCacheAccountError,
                build_cache_bundle,
                resolve_active_cache_uid,
            )
            active_uid = resolve_active_cache_uid(runtime)
            bundle, world, chosen = build_cache_bundle(
                game_cache_root,
                uid=active_uid,
                strict_multi_account=True,
            )
        except (TaskStopped, GameWindowClosed):
            raise
        except AmbiguousGameCacheAccountError as exc:
            runtime.log(f"游戏缓存 B 账号不明确：{redact_sensitive_path_text(exc)}")
            return result_cls(succeeded=False, reason="ambiguous_account_cache")
        except (OSError, ValueError) as exc:
            src_hint = redact_sensitive_path_text(game_cache_root) if game_cache_root else "自动探测"
            runtime.log(f"游戏缓存 B 读取失败：{src_hint}（{redact_sensitive_path_text(exc)}）。")
            return result_cls(succeeded=False, reason="game_cache_read_failed")
        runtime.log(f"游戏缓存 B：{chosen.prefix}，图层 {sorted(world.layers)}，多边形 {world.polygon_count}。")
        return run_flat_map_import(
            runtime, store=store, detector=detector, bundle=bundle, planet_name="home",
            resolution_px=resolution_px, export_diagnostic=export_diagnostic,
            refresh_approach=refresh_approach, save_artifacts=save_artifacts,
            result_cls=result_cls, detect_objects=False,
            nav_world=world, nav_path=chosen.nav_path,
        )
    flat_dir = resolve_flat_map_dir(store, flat_map_dir)
    try:
        bundle = FlatMapBundle.load(flat_dir)
    except (TaskStopped, GameWindowClosed):
        raise
    except (OSError, ValueError) as exc:
        runtime.log(
            f"平面图目录不可用：{redact_sensitive_path_text(flat_dir)}（{redact_sensitive_path_text(exc)}）；改为进入游戏自动扫描平面 M 图。"
        )
        return None
    nav_world, nav_path = None, None
    if source == "flat_cache":
        try:
            from obsyc.agent.navigation.game_cache_map import (
                AmbiguousGameCacheAccountError,
                attach_game_cache,
                resolve_active_cache_uid,
            )
            active_uid = resolve_active_cache_uid(runtime)
            bundle, nav_world, chosen = attach_game_cache(
                bundle,
                game_cache_root,
                uid=active_uid,
                strict_multi_account=True,
            )
            nav_path = chosen.nav_path
            bundle.registration["map_source"] = "flat_cache"
            runtime.log(
                f"平面图 A + 缓存 B：{chosen.prefix}，图层 {sorted(nav_world.layers)}，"
                f"多边形 {nav_world.polygon_count}，尺度 {bundle.meters_per_pixel:.6f} m/px。"
            )
        except (TaskStopped, GameWindowClosed):
            raise
        except AmbiguousGameCacheAccountError as exc:
            runtime.log(f"游戏缓存 B 账号不明确：{redact_sensitive_path_text(exc)}")
            return result_cls(succeeded=False, reason="ambiguous_account_cache")
        except (OSError, ValueError) as exc:
            runtime.log(f"缓存 B 附加失败，继续使用平面图 A：{redact_sensitive_path_text(exc)}")
    planet_name = str(bundle.registration.get("planet_name") or "home")
    return run_flat_map_import(
        runtime, store=store, detector=detector, bundle=bundle, planet_name=planet_name,
        resolution_px=resolution_px, export_diagnostic=export_diagnostic,
        refresh_approach=refresh_approach, save_artifacts=save_artifacts, result_cls=result_cls,
        nav_world=nav_world, nav_path=nav_path,
    )


from obsyc.agent.navigation.bundle_stitcher import largest_valid_rect as _largest_valid_rect


def _repair_black_holes(img: Frame) -> tuple[Frame, int]:
    """用最近有效像素填补未覆盖黑块；大洞比 inpaint 更不容易糊成色带。"""
    maxc = img.max(axis=2)
    raw = maxc <= 6
    if not np.any(raw):
        return img, 0
    n, labels, stats, _ = cv2.connectedComponentsWithStats(raw.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, dtype=bool)
    if n > 1:
        keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= 24
    holes = keep[labels]
    if not np.any(holes):
        return img, 0
    out = img.copy()
    valid_ys, valid_xs = np.nonzero(~holes)
    if valid_ys.size > 0:
        _dist, vlabels = cv2.distanceTransformWithLabels(
            holes.astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL,
        )
        nearest_idx = np.clip(vlabels[holes] - 1, 0, valid_ys.size - 1)
        out[holes] = img[valid_ys[nearest_idx], valid_xs[nearest_idx]]
    else:
        out = cv2.inpaint(out, (holes.astype(np.uint8) * 255), 7, cv2.INPAINT_TELEA)
    soft = cv2.GaussianBlur(out, (0, 0), 1.2)
    out[holes] = soft[holes]
    return out, int(np.count_nonzero(holes))


def rectify_flat_pano(pano_cache: Any, log: Callable[[str], None] | None = None) -> bool:
    """把自动扫出的 M 图按 16×16 区块网格矫正；无网格时保留原图继续。"""
    from obsyc.agent.navigation.flat_map import detect_chunk_grid, rectify_to_square_chunks
    img = getattr(pano_cache, "pano_bgr", None)
    if img is None or img.size == 0:
        return False
    # 自动扫描可能因拖拽方向误差拼出超大画布；先限边，避免 4 亿像素图把识别拖死。
    max_dim = 4096
    h, w = img.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        img = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        pano_cache._set_pano_images(img)
        if log is not None:
            log(f"自动平面扫描画布过大（{w}×{h}），已缩放到 {img.shape[1]}×{img.shape[0]} 后继续。")
    # 先裁掉扫描未覆盖的外围黑边，再做网格检测；否则黑边会被当成有效内容参与拼接。
    valid = img.max(axis=2) > 6
    rect = _largest_valid_rect(valid)
    if rect is not None:
        x, y, rw, rh = rect
        if rw >= 32 and rh >= 32 and (rw * rh) < (w * h):
            img = np.ascontiguousarray(img[y : y + rh, x : x + rw])
            pano_cache._set_pano_images(img)
            if log is not None:
                log(f"已裁掉外围未覆盖黑边：{w}×{h} → {rw}×{rh}。")
    grid = detect_chunk_grid(img)
    if grid is None:
        repaired, n_holes = _repair_black_holes(img)
        if n_holes:
            pano_cache._set_pano_images(repaired)
            if log is not None:
                log(f"未检测到区块网格，已用最近有效像素填补 {n_holes} 个黑块像素。")
        meta = dict(getattr(pano_cache, "meta", {}) or {})
        meta.update({"canvas_w": int(repaired.shape[1]), "canvas_h": int(repaired.shape[0]),
                     "east_x": float(repaired.shape[1]), "west_x": 0.0,
                     "south_y": float(repaired.shape[0]), "north_y": 0.0})
        pano_cache.meta = meta
        return False
    # 整岛世界栅格是 13×9 个 chunk；超过这个量级说明扫到了重复/错误网格，
    # 继续按它矫正会得到几万像素的假画布，直接拒绝并保留已限边的拼接图。
    if grid.chunks_x > 20 or grid.chunks_y > 16:
        if log is not None:
            log(f"网格异常（{grid.chunks_x}×{grid.chunks_y} chunk），跳过矫正。")
        return False
    cell_px = max(8, min(32, max_dim // max(grid.cells_x, grid.cells_y)))
    rectified, _valid = rectify_to_square_chunks(img, grid, cell_px=cell_px)
    rectified, n_holes = _repair_black_holes(rectified)
    if n_holes and log is not None:
        log(f"已填补 {n_holes} 个黑块像素。")
    pano_cache._set_pano_images(rectified)
    meta = dict(getattr(pano_cache, "meta", {}) or {})
    meta.update({
        "chunk_grid": grid.to_dict(), "flat_rectified": True,
        "unwarp": None, "meters_per_pixel": 0.6 / max(cell_px, 1),
        "east_x": float(rectified.shape[1]), "west_x": 0.0,
        "north_y": 0.0, "south_y": float(rectified.shape[0]),
    })
    pano_cache.meta = meta
    return True


__all__ = [
    "attach_terrain", "attach_terrain_from_meta", "filter_buildings_by_nav_world",
    "rectify_flat_pano", "resolve_flat_map_dir", "run_flat_map_import", "try_flat_map_source",
]

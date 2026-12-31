"""岛屿三维坐标映射与高程 `z` 采样服务（全景像素 ↔ 连续 0.6 m 格 ↔ 世界米制 `(x, y, z)`）。

为什么独立模块：
- `game_cache.py` 负责二进制 BTID/NVDB 解析与 `WorldGrid` 基础变换；
- `models.py` 保持零 numpy/cv2 运行时依赖；
- 本模块将 `WorldGrid` 连续零半格映射、`ChunkGrid`、NavMesh 高程真值与视觉悬崖层高推断
  收口到统一 `IslandElevationProvider` 与 `IslandCoordinateMapper`，供图像识别、两线相交校准、
  实时位姿融合与上层定位接口共享同一套 `(x, y, z)` 口径。
"""
from __future__ import annotations

from collections import deque
from collections.abc import Mapping
import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from obsyc.agent.img_types import F32Array, U8Array
from obsyc.agent.task_control import TaskStopped
from .flat_map import ChunkGrid
from .game_cache import WorldGrid
from .island_cache import IslandCacheStore
from .jump_edges import LEVEL_M
from .models import ElevationProvider, GameWindowClosed, PlayerPosition3D
from .terrain_cost import (
    SEA_HEIGHT_M,
    TERRAIN_CLIFF_1,
    TERRAIN_CLIFF_HIGH,
    TERRAIN_WATER_DEEP,
)


def _infer_tiers_from_terrain_code(terrain_code: U8Array) -> NDArray[np.int16]:
    """基于深水基准与悬崖分割做 0-1 BFS，按距海岸跨崖次数推算离散台地层高 `tier`。

    为什么用 0-1 BFS 而非直接累加像素步数：
    - 视觉检测出的悬崖带常有 2~4 格宽度，进入同一条崖带只应计一次爬升（`land -> cliff` +1，
      `cliff -> cliff` 与 `cliff -> land` 代价为 0），避免宽崖带被误算成多层台地；
    - 深水格（`TERRAIN_WATER_DEEP=4`）固定为 `tier=0`，紧邻海岸的平地连通域为 `tier=1`，
      每跨过一道 `TERRAIN_CLIFF_1`/`TERRAIN_CLIFF_HIGH` 递增 1 层。
    """
    tc = np.asarray(terrain_code, dtype=np.uint8)
    gh, gw = tc.shape[:2]
    tiers = np.full((gh, gw), -1, dtype=np.int16)
    if gh == 0 or gw == 0:
        return tiers

    is_water = tc == TERRAIN_WATER_DEEP
    is_cliff = (tc == TERRAIN_CLIFF_1) | (tc == TERRAIN_CLIFF_HIGH)
    q: deque[tuple[int, int]] = deque()

    if np.any(is_water):
        tiers[is_water] = 0
        wys, wxs = np.nonzero(is_water)
        for r, c in zip(wys.tolist(), wxs.tolist()):
            q.append((int(r), int(c)))
    else:
        # 局部裁剪图不含深水时，以外圈非崖格作为基准台地 tier=1 保证相对层差仍可用。
        for c in range(gw):
            for r in (0, gh - 1):
                if not is_cliff[r, c] and tiers[r, c] < 0:
                    tiers[r, c] = 1
                    q.append((r, c))
        for r in range(1, gh - 1):
            for c in (0, gw - 1):
                if not is_cliff[r, c] and tiers[r, c] < 0:
                    tiers[r, c] = 1
                    q.append((r, c))

    neighbors = ((-1, 0), (1, 0), (0, -1), (0, 1))
    while q:
        r, c = q.popleft()
        cur_t = int(tiers[r, c])
        src_water = bool(is_water[r, c])
        src_cliff = bool(is_cliff[r, c])
        for dr, dc in neighbors:
            nr, nc = r + dr, c + dc
            if nr < 0 or nr >= gh or nc < 0 or nc >= gw:
                continue
            dst_water = bool(is_water[nr, nc])
            dst_cliff = bool(is_cliff[nr, nc])
            if dst_water:
                step = 0
                cand = 0
            elif src_water:
                # 海岸登陆或海蚀崖：离开深水进入陆地至少抬升 1 层。
                step = 1
                cand = cur_t + 1
            elif dst_cliff and not src_cliff:
                # 首次跨入悬崖带：层高 +1；崖带内部及从崖带登上新平地不重复累加。
                step = 1
                cand = cur_t + 1
            else:
                step = 0
                cand = cur_t
            prev_t = int(tiers[nr, nc])
            if prev_t < 0 or cand < prev_t:
                tiers[nr, nc] = cand
                if step == 0:
                    q.appendleft((nr, nc))
                else:
                    q.append((nr, nc))

    return tiers


class IslandElevationProvider:
    """岛屿高程提供者：优先 NavMesh 真值 + 3×3 NaN 邻域反距离插值，缺失时降级为视觉层高推断。"""

    def __init__(
        self,
        *,
        terrain_height: F32Array | None = None,
        terrain_code: U8Array | None = None,
        world_grid_shape: tuple[int, int] | None = None,
        sea_height_m: float = SEA_HEIGHT_M,
        level_m: float = LEVEL_M,
    ) -> None:
        self.terrain_height: F32Array | None = (
            np.asarray(terrain_height, dtype=np.float32)
            if terrain_height is not None and np.asarray(terrain_height).ndim == 2
            else None
        )
        self.terrain_code: U8Array | None = (
            np.asarray(terrain_code, dtype=np.uint8)
            if terrain_code is not None and np.asarray(terrain_code).ndim == 2
            else None
        )
        self.world_grid_shape = world_grid_shape
        self.sea_height_m = float(sea_height_m)
        self.level_m = max(1e-3, float(level_m))
        self._inferred_tiers: NDArray[np.int16] | None = None

    def _map_cell_to_array(
        self, cell_x: float, cell_y: float, arr_shape: tuple[int, int],
    ) -> tuple[float, float] | None:
        gh, gw = int(arr_shape[0]), int(arr_shape[1])
        if gh <= 0 or gw <= 0:
            return None
        if self.world_grid_shape is not None:
            wh, ww = int(self.world_grid_shape[0]), int(self.world_grid_shape[1])
            if wh > 0 and ww > 0 and (wh != gh or ww != gw):
                gx = float(cell_x) * (float(gw) / float(ww))
                gy = float(cell_y) * (float(gh) / float(wh))
            else:
                gx, gy = float(cell_x), float(cell_y)
        else:
            gx, gy = float(cell_x), float(cell_y)
        if not (math.isfinite(gx) and math.isfinite(gy)):
            return None
        if gx < -0.5 or gx > float(gw) + 0.5 or gy < -0.5 or gy > float(gh) + 0.5:
            return None
        return (gx, gy)

    def _tier_from_height(self, z_m: float) -> int:
        return int(round((float(z_m) - self.sea_height_m) / self.level_m))

    def _get_inferred_tiers(self) -> NDArray[np.int16] | None:
        if self.terrain_code is None:
            return None
        if self._inferred_tiers is None:
            self._inferred_tiers = _infer_tiers_from_terrain_code(self.terrain_code)
        return self._inferred_tiers

    def sample_elevation(self, cell_x: float, cell_y: float) -> tuple[float | None, str, int | None]:
        """查询连续格 `(cell_x, cell_y)` 处的高程，返回 `(z_m, z_source, elevation_tier)`。"""
        if self.terrain_height is not None:
            mapped = self._map_cell_to_array(cell_x, cell_y, (self.terrain_height.shape[0], self.terrain_height.shape[1]))
            if mapped is not None:
                gx, gy = mapped
                gh, gw = self.terrain_height.shape[:2]
                col = max(0, min(gw - 1, int(math.floor(gx))))
                row = max(0, min(gh - 1, int(math.floor(gy))))
                val = float(self.terrain_height[row, col])
                if math.isfinite(val):
                    z = round(val, 3)
                    return (z, "navmesh", self._tier_from_height(z))
                # 落在 NavMesh 空洞（如树干/礁石/浅滩边缘 NaN 格）时，先尝试 3×3 再扩至 5×5 反距离加权插值补齐高程，
                # 消除海滩与台地外沿因单格 NaN 退回 0.0m 造成的 ~43 cm 高程视差偏置。
                for radius in (1, 2):
                    w_sum = 0.0
                    v_sum = 0.0
                    for dr in range(-radius, radius + 1):
                        nr = row + dr
                        if nr < 0 or nr >= gh:
                            continue
                        for dc in range(-radius, radius + 1):
                            if dr == 0 and dc == 0:
                                continue
                            nc = col + dc
                            if nc < 0 or nc >= gw:
                                continue
                            nv = float(self.terrain_height[nr, nc])
                            if not math.isfinite(nv):
                                continue
                            dist = math.hypot(gx - (nc + 0.5), gy - (nr + 0.5))
                            w = 1.0 / max(1e-3, dist)
                            w_sum += w
                            v_sum += w * nv
                    if w_sum > 0.0:
                        z = round(v_sum / w_sum, 3)
                        return (z, "navmesh", self._tier_from_height(z))

        tiers = self._get_inferred_tiers()
        if tiers is not None:
            mapped = self._map_cell_to_array(cell_x, cell_y, (tiers.shape[0], tiers.shape[1]))
            if mapped is not None:
                gx, gy = mapped
                gh, gw = tiers.shape[:2]
                col = max(0, min(gw - 1, int(math.floor(gx))))
                row = max(0, min(gh - 1, int(math.floor(gy))))
                tier_val = int(tiers[row, col])
                if tier_val >= 0:
                    z = round(self.sea_height_m + tier_val * self.level_m, 3)
                    return (z, "inferred_tier", tier_val)

        return (None, "none", None)


def resolve_world_cell_px(
    meta: Mapping[str, Any] | None,
    *,
    world_grid: WorldGrid | None = None,
    grid: Any = None,
    pano_size: tuple[int, int] | None = None,
    calibration: Mapping[str, Any] | None = None,
) -> float:
    """区分世界格像素尺寸（如纯缓存 16 px/格）与导航栅格分辨率（如 6 px），返回准确的每世界格像素数。"""
    m = meta if isinstance(meta, Mapping) else {}
    cal = calibration if isinstance(calibration, Mapping) else {}

    def _pos_float(val: Any) -> float | None:
        try:
            f = float(val)
        except (TypeError, ValueError):
            return None
        return f if (math.isfinite(f) and f > 0.0) else None

    explicit = _pos_float(m.get("world_cell_px"))
    if explicit is not None:
        return explicit

    cell_m = (
        float(world_grid.meters_per_cell)
        if (world_grid is not None and math.isfinite(float(world_grid.meters_per_cell)) and float(world_grid.meters_per_cell) > 0.0)
        else (_pos_float(m.get("cell_meters")) or _pos_float(cal.get("cell_meters")) or 0.6)
    )
    raw_reg = m.get("registration")
    reg = raw_reg if isinstance(raw_reg, Mapping) else {}
    mpp = (
        _pos_float(m.get("meters_per_pixel"))
        or _pos_float(reg.get("meters_per_pixel"))
        or _pos_float(cal.get("meters_per_pixel"))
    )
    if mpp is not None:
        derived = cell_m / mpp
        if 1.0 <= derived <= 256.0:
            return round(derived, 6)

    tile_px = _pos_float(m.get("tile_px"))
    if tile_px is not None:
        return tile_px

    if (
        pano_size is not None
        and pano_size[0] > 0
        and pano_size[1] > 0
        and world_grid is not None
        and world_grid.width > 0
        and world_grid.height > 0
        and (bool(m.get("flat_rectified")) or str(m.get("map_source") or "") in ("game_cache", "flat", "flat_cache"))
    ):
        return round(0.5 * (float(pano_size[0]) / float(world_grid.width) + float(pano_size[1]) / float(world_grid.height)), 6)

    grid_res = _pos_float(getattr(grid, "resolution_px", None)) if grid is not None else None
    if grid_res is not None:
        return grid_res
    return _pos_float(m.get("grid_resolution_px")) or 32.0


class IslandCoordinateMapper:
    """岛屿统一坐标映射器：连接全景像素、`ChunkGrid`、`WorldGrid` 与高程提供者。"""

    def __init__(
        self,
        *,
        world_grid: WorldGrid | None = None,
        cell_px: float = 32.0,
        chunk_grid: ChunkGrid | None = None,
        elevation_provider: ElevationProvider | None = None,
        island_id: str = "",
        planet_name: str = "",
        pano_size: tuple[int, int] | None = None,
        chunk_size: int = 16,
    ) -> None:
        self.world_grid: WorldGrid = world_grid if world_grid is not None else WorldGrid()
        self.chunk_grid: ChunkGrid | None = chunk_grid
        self.cell_px: float = max(1e-3, float(cell_px))
        self.elevation_provider: ElevationProvider | None = elevation_provider
        self.island_id: str = str(island_id)
        self.planet_name: str = str(planet_name)
        self.pano_size: tuple[int, int] | None = pano_size
        self.chunk_size: int = int(chunk_grid.chunk_size if chunk_grid is not None else max(1, int(chunk_size)))

    def pano_to_cell(self, pano_x: float, pano_y: float) -> tuple[float, float]:
        """全景像素 `(pano_x, pano_y)` -> 连续 0.6 m 格坐标 `(cell_x, cell_y)`。"""
        if self.chunk_grid is not None:
            return self.chunk_grid.pixel_to_cell(float(pano_x), float(pano_y))
        return (float(pano_x) / self.cell_px, float(pano_y) / self.cell_px)

    def cell_to_pano(self, cell_x: float, cell_y: float) -> tuple[float, float]:
        """连续 0.6 m 格坐标 `(cell_x, cell_y)` -> 全景像素 `(pano_x, pano_y)`。"""
        if self.chunk_grid is not None:
            return self.chunk_grid.cell_to_pixel(float(cell_x), float(cell_y))
        return (float(cell_x) * self.cell_px, float(cell_y) * self.cell_px)

    def cell_to_world_xy(self, cell_x: float, cell_y: float) -> tuple[float, float]:
        """连续格坐标 `(cell_x, cell_y)` -> 世界米制水平坐标 `(world_x_east, world_y_north)`。"""
        return self.world_grid.continuous_cell_to_world(float(cell_x), float(cell_y))

    def world_xy_to_cell(self, world_x: float, world_y: float) -> tuple[float, float]:
        """世界米制水平坐标 `(world_x_east, world_y_north)` -> 连续格坐标 `(cell_x, cell_y)`。"""
        return self.world_grid.continuous_world_position(float(world_x), float(world_y))

    def world_to_cell(self, world_x: float, world_y: float) -> tuple[float, float]:
        """`CoordinateMapper` 协议别名：世界米制 `(x, y)` -> 连续格 `(cell_x, cell_y)`。"""
        return self.world_xy_to_cell(world_x, world_y)

    def cell_to_position3d(
        self,
        cell_x: float,
        cell_y: float,
        *,
        yaw_deg: float | None = None,
        yaw_known: bool = False,
        calibration_mode: str = "",
        source: str = "",
        confidence: float = 0.0,
        timestamp: float = 0.0,
        meta: dict[str, Any] | None = None,
    ) -> PlayerPosition3D:
        """从连续单格坐标 `(cell_x, cell_y)` 构建完整 `PlayerPosition3D(x, y, z)`。"""
        cx, cy = float(cell_x), float(cell_y)
        wx, wy = self.cell_to_world_xy(cx, cy)
        if self.elevation_provider is not None:
            z, z_source, tier = self.elevation_provider.sample_elevation(cx, cy)
        else:
            z, z_source, tier = (None, "none", None)
        px, py = self.cell_to_pano(cx, cy)
        col, row = self.world_grid.continuous_cell_index(cx, cy)
        wg_x = self.world_grid.gx_min + col
        wg_z = self.world_grid.gz_min + self.world_grid.height - 1 - row
        ch_x = int(math.floor(cx / float(self.chunk_size)))
        ch_y = int(math.floor(cy / float(self.chunk_size)))
        return PlayerPosition3D(
            x=round(wx, 3), y=round(wy, 3), z=(round(z, 3) if z is not None else None),
            z_source=z_source, elevation_tier=tier,
            yaw_deg=(round(float(yaw_deg) % 360.0, 2) if yaw_deg is not None else None),
            yaw_known=bool(yaw_known), pano_xy=(round(px, 2), round(py, 2)),
            cell_xy=(round(cx, 3), round(cy, 3)), grid_cell=(col, row),
            world_grid_xy=(wg_x, wg_z), chunk_xy=(ch_x, ch_y),
            island_id=self.island_id, planet_name=self.planet_name,
            calibration_mode=str(calibration_mode), source=str(source),
            confidence=round(float(confidence), 3), timestamp=float(timestamp),
            meta=dict(meta) if meta else {},
        )

    def pano_to_position3d(
        self, pano_x: float, pano_y: float, *, yaw_deg: float | None = None, yaw_known: bool = False,
        calibration_mode: str = "", source: str = "", confidence: float = 0.0,
        timestamp: float = 0.0, meta: dict[str, Any] | None = None,
    ) -> PlayerPosition3D:
        """从全景像素坐标 `(pano_x, pano_y)` 构建完整 `PlayerPosition3D(x, y, z)`。"""
        cx, cy = self.pano_to_cell(pano_x, pano_y)
        return self.cell_to_position3d(
            cx, cy, yaw_deg=yaw_deg, yaw_known=yaw_known, calibration_mode=calibration_mode,
            source=source, confidence=confidence, timestamp=timestamp, meta=meta,
        )

    def world_to_position3d(
        self, world_x: float, world_y: float, *, z_override: float | None = None,
        yaw_deg: float | None = None, yaw_known: bool = False, calibration_mode: str = "",
        source: str = "", confidence: float = 0.0, timestamp: float = 0.0, meta: dict[str, Any] | None = None,
    ) -> PlayerPosition3D:
        """从世界米制水平坐标 `(world_x, world_y)` 反查单格、全景像素与高程 `z`。"""
        cx, cy = self.world_xy_to_cell(world_x, world_y)
        pos = self.cell_to_position3d(
            cx, cy, yaw_deg=yaw_deg, yaw_known=yaw_known, calibration_mode=calibration_mode,
            source=source, confidence=confidence, timestamp=timestamp, meta=meta,
        )
        if z_override is None or not math.isfinite(float(z_override)):
            return pos
        zf = round(float(z_override), 3)
        return PlayerPosition3D(
            x=pos.x, y=pos.y, z=zf, z_source="override", elevation_tier=int(round((zf - SEA_HEIGHT_M) / LEVEL_M)),
            yaw_deg=pos.yaw_deg, yaw_known=pos.yaw_known, pano_xy=pos.pano_xy, cell_xy=pos.cell_xy,
            grid_cell=pos.grid_cell, world_grid_xy=pos.world_grid_xy, chunk_xy=pos.chunk_xy,
            island_id=pos.island_id, planet_name=pos.planet_name, calibration_mode=pos.calibration_mode,
            source=pos.source, confidence=pos.confidence, timestamp=pos.timestamp, meta=dict(pos.meta),
        )

    @classmethod
    def from_island_cache(
        cls,
        store: IslandCacheStore,
        island_id: str,
        *,
        runtime: Any = None,
    ) -> "IslandCoordinateMapper":
        """从 `IslandCacheStore` 加载世界栅格、高程场与地形编码并构建统一映射器。"""
        meta = store.load_meta(island_id) or {}
        grid = store.load_grid(island_id)
        if grid is not None and grid.terrain is None and runtime is not None and isinstance(meta.get("game_cache"), dict):
            try:
                from obsyc.agent.action._island_flat import attach_terrain_from_meta
                attach_terrain_from_meta(runtime, grid, meta)
            except (TaskStopped, GameWindowClosed):
                raise
            except Exception:
                pass

        world_grid = WorldGrid.from_meta(meta.get("world_grid"))
        if world_grid is None and grid is not None:
            gh, gw = grid.shape
            if gh > 0 and gw > 0:
                world_grid = WorldGrid(width=int(gw), height=int(gh))
        if world_grid is None:
            world_grid = WorldGrid()

        canvas_w = int(meta.get("canvas_w") or meta.get("flat_map_width") or 0)
        canvas_h = int(meta.get("canvas_h") or meta.get("flat_map_height") or 0)
        pano_size = (canvas_w, canvas_h) if (canvas_w > 0 and canvas_h > 0) else None
        raw_cell_px = resolve_world_cell_px(
            meta,
            world_grid=world_grid,
            grid=grid,
            pano_size=pano_size,
        )

        # 仅在未拉正为等宽 cell_px 画布且 chunk_grid 与全景尺寸一致时使用分段线性 ChunkGrid，
        # 避免把拉正前原图坐标系的 x_lines 误套到已拉正的 32px/格 全景上。
        chunk_grid: ChunkGrid | None = None
        if not bool(meta.get("flat_rectified")):
            cand = ChunkGrid.from_registration(meta)
            if cand is not None:
                if pano_size is None:
                    chunk_grid = cand
                else:
                    span_w = cand.x_lines[-1] - cand.x_lines[0]
                    span_h = cand.y_lines[-1] - cand.y_lines[0]
                    if (
                        abs(span_w - float(pano_size[0])) <= max(float(cand.chunk_width_px), 64.0)
                        and abs(span_h - float(pano_size[1])) <= max(float(cand.chunk_height_px), 64.0)
                    ):
                        chunk_grid = cand

        terrain_height: F32Array | None = None
        terrain_code: U8Array | None = None
        if grid is not None:
            if grid.terrain is not None and grid.terrain.height is not None:
                terrain_height = grid.terrain.height
            terrain_code = grid.terrain_code

        elevation_provider = IslandElevationProvider(
            terrain_height=terrain_height,
            terrain_code=terrain_code,
            world_grid_shape=(world_grid.height, world_grid.width),
        )
        return cls(
            world_grid=world_grid,
            cell_px=raw_cell_px,
            chunk_grid=chunk_grid,
            elevation_provider=elevation_provider,
            island_id=str(island_id),
            planet_name=str(meta.get("planet_name") or island_id),
            pano_size=pano_size,
        )


__all__ = [
    "IslandCoordinateMapper",
    "IslandElevationProvider",
    "resolve_world_cell_px",
]

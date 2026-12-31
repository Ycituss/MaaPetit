"""星布谷地本地缓存（BTID/NVDB）只读解析与世界栅格构建。

为什么独立成模块：地图源 B 需要在游戏未运行时离线重建地形与导航高度，
因此这里只做纯二进制解析 + numpy 栅格化，不依赖截图链路，也绝不写入游戏目录。
BTID 给出 208x144 世界栅格上的区块占用，NVDB 给出带高度的导航多边形；
二者都是游戏登录自己星球后写入 LocalLow 的本地缓存，本模块只以只读方式打开。
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
import struct
from typing import Any

import numpy as np
from numpy.typing import NDArray

from obsyc.agent.img_types import F32Array, Frame, MaskBool

BTID_MAGIC = b"BTID"
NVDB_MAGIC = b"NVDB"
VAND_MAGIC = b"VAND"
BTID_VERSION = 2
NVDB_TILE_VERSION = 16
BTID_HEADER_BYTES = 24
BTID_REGION_HEADER_BYTES = 24
NVDB_HEADER_BYTES = 20
VAND_HEADER_BYTES = 72
NVDB_TILE_TRAILER_BYTES = 16
NVDB_POLYGON_BYTES = 32
NVDB_VERTEX_BYTES = 12
MIN_POLYGON_EDGES = 3
MAX_POLYGON_EDGES = 6

# 当前客户端实际出现的图层；Farmland 是旧命名，保留用于提示缺层而不硬编码失败。
KNOWN_LAYERS = (
    "Beach", "Cliff", "Farmland", "Fishing", "OpenArea", "RiverBank", "SeaCatchingArea",
)

_UID_DIR_RE = re.compile(r"^Uid_(\d+)$")
_NAV_FILE_RE = re.compile(r"^navmesh_(\d+)_(\d+)_(-?\d+)\.nav$", re.IGNORECASE)
_BTID_FILE_RE = re.compile(r"^(\d+)_(\d+)_(.+)\.bin$", re.IGNORECASE)


class GameCacheFormatError(ValueError):
    """缓存文件格式不符合预期；继承 ValueError 便于调用方按参数错误处理。"""


@dataclass(frozen=True, slots=True)
class MapKey:
    """场景/地图标识，对应文件名前缀 ``{scene}_{map_id}``。"""

    scene: int
    map_id: int

    @property
    def prefix(self) -> str:
        return f"{self.scene}_{self.map_id}"


@dataclass(frozen=True, slots=True)
class WorldGrid:
    """与客户端一致的 208x144 世界栅格。

    为什么保留整数 Gx/Gz 原点：BTID 直接给出整数区块坐标，只有世界米制坐标
    才需要 ``MetersPerCell`` 与 ``OriginGx/OriginGz`` 换算；两层换算分开后
    正反变换可以无损往返，且 y 轴翻转只在 ``grid_position`` 内发生一次。
    """

    gx_min: int = 320
    gz_min: int = 128
    width: int = 208
    height: int = 144
    meters_per_cell: float = 0.6
    origin_gx: float = 416.0
    origin_gz: float = 208.0

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError("WorldGrid 宽高必须为正")
        if not np.isfinite(self.meters_per_cell) or self.meters_per_cell <= 0:
            raise ValueError("WorldGrid.MetersPerCell 必须为有限正数")

    @property
    def cell_count(self) -> int:
        return self.width * self.height

    def grid_position(self, gx: Any, gz: Any) -> tuple[Any, Any]:
        """区块坐标 -> 栅格 (col,row)；row 向下增长，因此对 Gz 做一次翻转。"""
        return gx - self.gx_min, self.gz_min + self.height - 1 - gz

    def world_position(self, x: Any, z: Any) -> tuple[Any, Any]:
        """世界米制坐标 -> 栅格浮点 (col,row)，整数位置正好是单元格中心。"""
        return self.grid_position(
            x / self.meters_per_cell + self.origin_gx,
            z / self.meters_per_cell + self.origin_gz,
        )

    def cell_to_world(self, col: Any, row: Any) -> tuple[Any, Any]:
        """``world_position`` 的逆变换：栅格 (col,row) -> 世界 (x,z)。"""
        gx = col + self.gx_min
        gz = self.gz_min + self.height - 1 - row
        return (
            (gx - self.origin_gx) * self.meters_per_cell,
            (gz - self.origin_gz) * self.meters_per_cell,
        )

    def cell_index(self, col: float, row: float) -> tuple[int, int]:
        """与客户端 Math.Round 一致的最近单元格索引（Python round 同为银行家舍入）。"""
        return int(round(float(col))), int(round(float(row)))

    def continuous_world_position(self, world_x: float, world_z: float) -> tuple[float, float]:
        """世界米制 `(world_x, world_z)` -> 连续画布格坐标 `(u, v)`（无半格偏移）。

        采用游戏左闭右开格 `[gx, gx+1) × [gz, gz+1)` 约定：单格 `(col, row)` 中心位于
        `(col + 0.5, row + 0.5)`，与 0.6 m 视觉画布及 BTID 区块边界零偏移对齐。
        """
        u = float(world_x) / self.meters_per_cell + self.origin_gx - self.gx_min
        v = (self.gz_min + self.height) - (float(world_z) / self.meters_per_cell + self.origin_gz)
        return (u, v)

    def continuous_cell_to_world(self, u: float, v: float) -> tuple[float, float]:
        """`continuous_world_position` 的精确逆变换：连续格 `(u, v)` -> 世界米制 `(world_x, world_z)`。"""
        gx_cont = float(u) + self.gx_min
        gz_cont = (self.gz_min + self.height) - float(v)
        return (
            (gx_cont - self.origin_gx) * self.meters_per_cell,
            (gz_cont - self.origin_gz) * self.meters_per_cell,
        )

    def continuous_cell_index(self, u: float, v: float) -> tuple[int, int]:
        """连续画布格坐标 `(u, v)` -> 所属离散格索引 `(col, row)`（左闭右开 `floor` 语义）。"""
        return (int(math.floor(float(u))), int(math.floor(float(v))))

    def green_grid_phase_to_continuous(
        self,
        col_phase_mod16: float,
        row_phase_mod16: float,
        *,
        prior_u: float,
        prior_v: float,
        elevation_m: float = 0.0,
        parallax_cells_per_layer: float = 0.883,
        row_offset_cells: float = 1.0,
        chunk_size: int = 16,
    ) -> tuple[float, float]:
        """将 M 图 16×16 绿色加载网格亚块相位解缠为 `continuous_world_position` 空间 `(u, v)`。

        实机多点与四正交朝向抓包标定证实：
        1. 游戏绘制的 16×16 绿线相对角色锚点存在固定行偏置 `row_offset_cells`
           （`player_pos` 约 `1.0` 行，纯铭牌中心 `nameplate_center` 为 `2.553` 行且 360° 零公转误差）；
        2. 地形高程在 M 图斜视角中相对 `y=0` 网格产生 `0.883 格/层`（`level=0.6 m`）的有符号线性视差。
        当先验误差 `< chunk_size / 2`（±4.8 m）时，零全景底图即可唯一解缠整块号并消除偏置与视差。
        """
        cs = float(chunk_size)
        # 3D 俯斜视角的高度视差对正高程（高台）与负高程（斜坡海滩 y<0）均保持线性关系。
        elev_layers = float(elevation_m) / float(self.meters_per_cell)
        pu = float(col_phase_mod16) % cs
        pv_cont = (
            float(row_phase_mod16)
            + float(parallax_cells_per_layer) * elev_layers
            + float(row_offset_cells)
        ) % cs
        u_unwrapped = round((float(prior_u) - pu) / cs) * cs + pu
        v_unwrapped = round((float(prior_v) - pv_cont) / cs) * cs + pv_cont
        return (u_unwrapped, v_unwrapped)

    def in_bounds(self, col: int, row: int) -> bool:
        return 0 <= col < self.width and 0 <= row < self.height

    @classmethod
    def from_meta(cls, raw: Mapping[str, Any] | None) -> "WorldGrid | None":
        """从 `pano_meta.json` 的 `world_grid` 字典恢复完整世界栅格定义。"""
        if not isinstance(raw, Mapping):
            return None
        try:
            return cls(
                gx_min=int(raw.get("gx_min", 320)),
                gz_min=int(raw.get("gz_min", 128)),
                width=int(raw.get("width", 208)),
                height=int(raw.get("height", 144)),
                meters_per_cell=float(raw.get("meters_per_cell", 0.6)),
                origin_gx=float(raw.get("origin_gx", 416.0)),
                origin_gz=float(raw.get("origin_gz", 208.0)),
            )
        except (TypeError, ValueError):
            return None


@dataclass(frozen=True, slots=True)
class NavPolygon:
    """NVDB 中 kind==0 的导航多边形（3..6 边）及其 flags。"""

    vertices: tuple[tuple[float, float, float], ...]
    flags: int = 0

    def __post_init__(self) -> None:
        verts = tuple((float(v[0]), float(v[1]), float(v[2])) for v in self.vertices)
        object.__setattr__(self, "vertices", verts)
        object.__setattr__(self, "flags", int(self.flags))
        if not MIN_POLYGON_EDGES <= len(verts) <= MAX_POLYGON_EDGES:
            raise ValueError(f"导航多边形边数必须在 {MIN_POLYGON_EDGES}..{MAX_POLYGON_EDGES}")
        if not 0 <= self.flags <= 0xFFFF:
            raise ValueError("导航多边形 flags 必须是 uint16")

    @property
    def edge_count(self) -> int:
        return len(self.vertices)

    @property
    def mean_y(self) -> float:
        return sum(v[1] for v in self.vertices) / len(self.vertices)


@dataclass(slots=True)
class NavGrid:
    """导航栅格；高度为 NaN 表示该单元格没有导航网格。"""

    height: F32Array
    flags: NDArray[np.uint16]
    coverage: F32Array
    samples: int = 1

    def __post_init__(self) -> None:
        height = np.asarray(self.height, dtype=np.float32)
        flags = np.asarray(self.flags, dtype=np.uint16)
        coverage = np.asarray(self.coverage, dtype=np.float32)
        if height.ndim != 2 or height.shape != flags.shape or height.shape != coverage.shape:
            raise ValueError("NavGrid 的 height/flags/coverage 必须是同形状二维数组")
        if self.samples < 1:
            raise ValueError("NavGrid.samples 必须 >= 1")
        self.height = height
        self.flags = flags
        self.coverage = coverage
        self.samples = int(self.samples)

    @property
    def covered_cells(self) -> int:
        return int(np.count_nonzero(self.coverage > 0.0))

    @property
    def coverage_mean(self) -> float:
        return float(np.mean(self.coverage)) if self.coverage.size else 0.0

    def height_range(self) -> tuple[float, float] | None:
        valid = self.height[np.isfinite(self.height)]
        if valid.size == 0:
            return None
        return float(np.min(valid)), float(np.max(valid))

    def summarize(self) -> dict[str, Any]:
        hr = self.height_range()
        return {
            "samples": self.samples, "cells": int(self.coverage.size),
            "covered_cells": self.covered_cells,
            "coverage": round(self.coverage_mean, 6),
            "height_min": None if hr is None else round(hr[0], 4),
            "height_max": None if hr is None else round(hr[1], 4),
        }


@dataclass(frozen=True, slots=True)
class BtidLayerMask:
    """单层 BTID 区块在世界栅格上的布尔掩码。"""

    name: str
    cells: tuple[tuple[int, int], ...]
    mask: MaskBool

    def __post_init__(self) -> None:
        mask = np.asarray(self.mask, dtype=np.bool_)
        if mask.ndim != 2:
            raise ValueError("BtidLayerMask.mask 必须是二维数组")
        object.__setattr__(self, "mask", mask)
        mask.setflags(write=False)

    @classmethod
    def from_cells(
        cls,
        name: str,
        cells: Iterable[tuple[int, int]],
        grid: WorldGrid,
    ) -> "BtidLayerMask":
        raw = tuple((int(gx), int(gz)) for gx, gz in cells)
        mask = np.zeros((grid.height, grid.width), dtype=np.bool_)
        if raw:
            arr = np.asarray(raw, dtype=np.int64)
            cols, rows = grid.grid_position(arr[:, 0], arr[:, 1])
            ix = np.rint(cols).astype(np.int64)
            iy = np.rint(rows).astype(np.int64)
            ok = (ix >= 0) & (ix < grid.width) & (iy >= 0) & (iy < grid.height)
            mask[iy[ok], ix[ok]] = True
        return cls(name=str(name), cells=raw, mask=mask)

    @property
    def raw_count(self) -> int:
        return len(self.cells)

    @property
    def count(self) -> int:
        """落在世界栅格内的去重单元格数（越界/重复区块不计数）。"""
        return int(np.count_nonzero(self.mask))

    @property
    def coverage(self) -> float:
        return self.count / self.mask.size if self.mask.size else 0.0


@dataclass(slots=True)
class GameCacheSet:
    """同一 (uid, scene, map_id) 下的 navmesh 与 BTID 图层文件集合。"""

    root: Path
    uid: str
    scene: int
    map_id: int
    nav_path: Path | None
    btid_paths: dict[str, Path]

    @property
    def key(self) -> MapKey:
        return MapKey(self.scene, self.map_id)

    @property
    def prefix(self) -> str:
        return f"{self.scene}_{self.map_id}"

    def summarize(self) -> dict[str, Any]:
        """只做 stat，不解析二进制，供 ``--list`` 快速枚举。"""
        layers: list[dict[str, Any]] = []
        btid_bytes = 0
        for name, path in sorted(self.btid_paths.items()):
            size = _safe_size(path)
            btid_bytes += size
            layers.append({"name": name, "path": str(path), "bytes": size})
        nav_size = _safe_size(self.nav_path) if self.nav_path is not None else 0
        return {
            "root": str(self.root), "uid": self.uid,
            "scene": self.scene,
            "map_id": self.map_id,
            "prefix": self.prefix,
            "nav_path": None if self.nav_path is None else str(self.nav_path),
            "nav_bytes": nav_size,
            "has_navmesh": self.nav_path is not None,
            "layer_count": len(layers),
            "layers": layers,
            "btid_bytes": btid_bytes,
            "missing_layers": [n for n in KNOWN_LAYERS if n not in self.btid_paths],
        }

    def infer_world_grid(
        self,
        *,
        chunk_size: int = 16,
        surface: int = 0,
        meters_per_cell: float = 0.6,
        origin_gx: float = 416.0,
        origin_gz: float = 208.0,
    ) -> WorldGrid:
        """完整扫描 BTID 全部图层与 NVDB 多边形范围，按 16 格区块边界向上取整推导 WorldGrid。

        扩建后的家园岛（如 `2_10000040`，北部扩建至 `gz=310`）不再被硬编码的 144 行（`gz<272`）截断北部 3 排区块。
        """
        cs = max(1, int(chunk_size))
        mpc = float(meters_per_cell)
        min_gx, max_gx = float("inf"), float("-inf")
        min_gz, max_gz = float("inf"), float("-inf")

        for path in self.btid_paths.values():
            try:
                cells = parse_btid(path.read_bytes(), key=self.key)
            except (OSError, GameCacheFormatError, ValueError):
                continue
            if cells:
                arr = np.asarray(cells, dtype=np.int64)
                # 家园岛（scene==2）使用全局区块坐标（>=128）；局部子场景坐标不混入全局边界。
                if self.scene == 2 and int(arr[:, 0].max()) < 128:
                    continue
                min_gx = min(min_gx, float(arr[:, 0].min()))
                max_gx = max(max_gx, float(arr[:, 0].max()))
                min_gz = min(min_gz, float(arr[:, 1].min()))
                max_gz = max(max_gz, float(arr[:, 1].max()))

        if self.nav_path is not None and self.nav_path.is_file():
            try:
                polys = parse_nvdb(self.nav_path.read_bytes(), surface=surface, key=self.key)
            except (OSError, GameCacheFormatError, ValueError):
                polys = []
            if polys:
                verts = np.asarray([v for p in polys for v in p.vertices], dtype=np.float64)
                finite = np.isfinite(verts).all(axis=1)
                if np.any(finite):
                    vf = verts[finite]
                    gx_v = vf[:, 0] / mpc + float(origin_gx)
                    gz_v = vf[:, 2] / mpc + float(origin_gz)
                    min_gx = min(min_gx, float(gx_v.min()))
                    max_gx = max(max_gx, float(gx_v.max()))
                    min_gz = min(min_gz, float(gz_v.min()))
                    max_gz = max(max_gz, float(gz_v.max()))

        if not (math.isfinite(min_gx) and math.isfinite(max_gx) and math.isfinite(min_gz) and math.isfinite(max_gz)):
            return WorldGrid(meters_per_cell=mpc, origin_gx=origin_gx, origin_gz=origin_gz)

        gx0 = int(math.floor(min_gx / cs)) * cs
        gx1 = (int(math.floor(max_gx / cs)) + 1) * cs
        gz0 = int(math.floor(min_gz / cs)) * cs
        gz1 = (int(math.floor(max_gz / cs)) + 1) * cs
        if self.scene == 2 or gx0 >= 128:
            gx0 = min(320, gx0)
            gx1 = max(528, gx1)
            gz0 = min(128, gz0)
            gz1 = max(272, gz1)
        return WorldGrid(
            gx_min=gx0,
            gz_min=gz0,
            width=max(cs, gx1 - gx0),
            height=max(cs, gz1 - gz0),
            meters_per_cell=mpc,
            origin_gx=origin_gx,
            origin_gz=origin_gz,
        )

    def to_world_grid(
        self,
        grid: WorldGrid | None = None,
        *,
        surface: int = 0,
        samples: int = 1,
    ) -> "GameCacheWorld":
        if self.nav_path is None:
            raise GameCacheFormatError(f"缓存集 {self.prefix} 缺少 navmesh 文件")
        resolved_grid = self.infer_world_grid(surface=surface) if grid is None else grid
        return load_game_cache_set(
            self.nav_path,
            self.btid_paths,
            grid=resolved_grid,
            key=self.key,
            surface=surface,
            samples=samples,
            uid=self.uid,
        )


@dataclass(slots=True)
class GameCacheWorld:
    """一个缓存集解析后的世界栅格结果。"""

    grid: WorldGrid
    key: MapKey | None
    uid: str
    polygons: tuple[NavPolygon, ...]
    nav: NavGrid
    layers: dict[str, BtidLayerMask]

    @property
    def polygon_count(self) -> int:
        return len(self.polygons)

    @property
    def nav_coverage(self) -> float:
        return self.nav.coverage_mean

    def summarize(self) -> dict[str, Any]:
        return {
            "uid": self.uid, "key": None if self.key is None else self.key.prefix,
            "grid": {
                "width": self.grid.width, "height": self.grid.height,
                "meters_per_cell": self.grid.meters_per_cell,
                "gx_min": self.grid.gx_min, "gz_min": self.grid.gz_min,
            },
            "polygons": self.polygon_count,
            "nav": self.nav.summarize(),
            "layers": {
                name: {
                    "cells": layer.raw_count,
                    "in_grid": layer.count,
                    "coverage": round(layer.coverage, 6),
                }
                for name, layer in sorted(self.layers.items())
            },
        }


def _safe_size(path: Path) -> int:
    try:
        return int(path.stat().st_size)
    except OSError: return 0


def _byte_view(data: Any) -> memoryview:
    try:
        view = memoryview(data)
    except TypeError as exc:
        raise TypeError("缓存数据必须是 bytes/bytearray/memoryview") from exc
    if view.ndim != 1 or view.itemsize != 1:
        view = view.cast("B")
    return view


def _coerce_key(key: MapKey | tuple[int, int] | None) -> MapKey | None:
    if key is None:
        return None
    if isinstance(key, MapKey):
        return key
    if isinstance(key, (tuple, list)) and len(key) == 2:
        return MapKey(int(key[0]), int(key[1]))
    raise TypeError("key 必须是 MapKey 或 (scene, map_id)")


def _key_from_name(name: str) -> MapKey | None:
    match = _NAV_FILE_RE.match(name) or _BTID_FILE_RE.match(name)
    if match is None:
        return None
    return MapKey(int(match.group(1)), int(match.group(2)))


def parse_btid(
    data: bytes | bytearray | memoryview,
    key: MapKey | tuple[int, int] | None = None,
) -> list[tuple[int, int]]:
    """解析 BTID v2，返回全部区域的 (gx,gz) 单元格。

    严格校验 magic/version/24B 头/24B 区域头/单元格字节数/尾部多余字节，
    避免把截断或版本不符的文件静默栅格化成错误地形。
    """
    view = _byte_view(data)
    size = len(view)
    if size < BTID_HEADER_BYTES:
        raise GameCacheFormatError("BTID 头被截断")
    if bytes(view[:4]) != BTID_MAGIC:
        raise GameCacheFormatError("BTID magic 无效")

    version, scene, map_id = struct.unpack_from("<III", view, 4)
    regions = struct.unpack_from("<I", view, 20)[0]
    if version != BTID_VERSION:
        raise GameCacheFormatError(f"不支持的 BTID 版本: {version}")

    expected = _coerce_key(key)
    if expected is not None and (scene != expected.scene or map_id != expected.map_id):
        raise GameCacheFormatError(f"BTID 属于 {scene}_{map_id}，期望 {expected.prefix}")

    # 每个区域至少 24B；先做整体上限检查，损坏的巨量 regions 不会导致长循环。
    if regions > (size - BTID_HEADER_BYTES) // BTID_REGION_HEADER_BYTES:
        raise GameCacheFormatError("BTID 区域头被截断")

    offset = BTID_HEADER_BYTES
    cells: list[tuple[int, int]] = []
    for _ in range(regions):
        if offset + BTID_REGION_HEADER_BYTES > size:
            raise GameCacheFormatError("BTID 区域头被截断")
        count = struct.unpack_from("<I", view, offset + 20)[0]
        offset += BTID_REGION_HEADER_BYTES
        if count > (size - offset) // 4:
            raise GameCacheFormatError("BTID 区域单元格被截断")
        chunk = view[offset : offset + count * 4]
        cells.extend(struct.iter_unpack("<hh", chunk))
        offset += count * 4

    if offset != size:
        raise GameCacheFormatError(f"BTID 区域后存在 {size - offset} 个多余字节")
    return cells


def parse_nvdb(
    data: bytes | bytearray | memoryview,
    surface: int = 0,
    key: MapKey | tuple[int, int] | None = None,
) -> list[NavPolygon]:
    """解析 NVDB 指定 surface 的 VAND v16 tile，返回 kind==0 的多边形。

    NVDB 头只记录 map_id，不记录 scene；key 中的 scene 无法从二进制校验，
    因此这里只校验 map_id（scene 由文件名/缓存集负责配对）。
    """
    view = _byte_view(data)
    size = len(view)
    if size < NVDB_HEADER_BYTES:
        raise GameCacheFormatError("NVDB 头被截断")
    if bytes(view[:4]) != NVDB_MAGIC:
        raise GameCacheFormatError("NVDB magic 无效")
    if surface < 0:
        raise GameCacheFormatError(f"NVDB surface 索引非法: {surface}")

    map_id = struct.unpack_from("<I", view, 4)[0]
    surface_count = struct.unpack_from("<I", view, 16)[0]
    if surface >= surface_count:
        raise GameCacheFormatError(f"NVDB surface {surface} 超出范围（共 {surface_count} 个）")

    expected = _coerce_key(key)
    if expected is not None and map_id != expected.map_id:
        raise GameCacheFormatError(f"NVDB 属于地图 {map_id}，期望 {expected.map_id}")

    offset = NVDB_HEADER_BYTES
    for index in range(surface + 1):
        if offset + 8 > size:
            raise GameCacheFormatError("NVDB surface 头被截断")
        surface_size, name_len = struct.unpack_from("<II", view, offset)
        end = offset + 4 + surface_size
        name_start = offset + 8
        name_end = name_start + name_len
        if end > size or end < name_start + 4 or name_end + 4 > end:
            raise GameCacheFormatError("NVDB surface 被截断")

        cursor = name_end
        tile_count = struct.unpack_from("<I", view, cursor)[0]
        cursor += 4
        offset = end
        if index < surface:
            continue

        polygons: list[NavPolygon] = []
        for _ in range(tile_count):
            if cursor + 4 > end:
                raise GameCacheFormatError("NVDB tile 长度字段被截断")
            length = struct.unpack_from("<I", view, cursor)[0]
            start = cursor + 4
            tile_end = start + length
            next_cursor = tile_end + NVDB_TILE_TRAILER_BYTES
            if length < VAND_HEADER_BYTES or next_cursor > end:
                raise GameCacheFormatError("NVDB tile 被截断")

            if bytes(view[start : start + 4]) != VAND_MAGIC:
                raise GameCacheFormatError("不支持的 navmesh tile magic")
            tile_version = struct.unpack_from("<i", view, start + 4)[0]
            if tile_version != NVDB_TILE_VERSION:
                raise GameCacheFormatError(f"不支持的 navmesh tile 版本: {tile_version}")

            poly_count, vert_count = struct.unpack_from("<ii", view, start + 20)
            if poly_count < 0 or vert_count < 0:
                raise GameCacheFormatError("NVDB tile 顶点/多边形数量为负")
            verts_start = start + VAND_HEADER_BYTES
            poly_start = verts_start + vert_count * NVDB_VERTEX_BYTES
            if poly_start + poly_count * NVDB_POLYGON_BYTES > tile_end:
                raise GameCacheFormatError("NVDB tile 顶点/多边形数据被截断")

            verts = [
                struct.unpack_from("<fff", view, verts_start + v * NVDB_VERTEX_BYTES)
                for v in range(vert_count)
            ]
            for p in range(poly_count):
                po = poly_start + p * NVDB_POLYGON_BYTES
                kind = view[po + 27]
                if kind != 0:
                    # 非导航多边形（如 detail mesh）不参与世界栅格，跳过即可。
                    continue
                edge_count = view[po + 28]
                if not MIN_POLYGON_EDGES <= edge_count <= MAX_POLYGON_EDGES:
                    raise GameCacheFormatError(f"NVDB 多边形边数非法: {edge_count}")
                flags = struct.unpack_from("<H", view, po + 24)[0]
                indices = struct.unpack_from("<" + "H" * edge_count, view, po)
                if any(idx >= vert_count for idx in indices):
                    raise GameCacheFormatError("NVDB 多边形顶点索引越界")
                polygons.append(NavPolygon(tuple(verts[idx] for idx in indices), flags))
            cursor = next_cursor
        return polygons

    raise GameCacheFormatError("NVDB 缺少 surface")


def _points_in_polygon(
    xs: Frame,
    ys: Frame,
    poly_x: Frame,
    poly_y: Frame,
) -> MaskBool:
    """向量化射线法；边界点按半开规则处理，足以稳定覆盖栅格中心。"""
    inside = np.zeros(xs.shape, dtype=np.bool_)
    count = len(poly_x)
    j = count - 1
    for i in range(count):
        yi = poly_y[i]
        yj = poly_y[j]
        straddle = (yi > ys) != (yj > ys)
        if np.any(straddle):
            with np.errstate(divide="ignore", invalid="ignore"):
                x_cross = (poly_x[j] - poly_x[i]) * (ys - yi) / (yj - yi) + poly_x[i]
            inside ^= straddle & (xs < x_cross)
        j = i
    return inside


def rasterize_navmesh(
    polygons: Sequence[NavPolygon],
    grid: WorldGrid | None = None,
    samples: int = 1,
) -> NavGrid:
    """把导航多边形栅格化成高度/flags/覆盖率。

    为什么默认 samples=1：真实缓存有上万多边形，逐子采样会显著变慢；
    高度用多边形所在平面拟合后取中位数，覆盖率仍能表达边缘部分占用。
    多边形按平均高度从低到高叠加，高处的平台可覆盖低处的地面。
    """
    grid = WorldGrid() if grid is None else grid
    if samples < 1:
        raise ValueError("samples 必须 >= 1")

    sub_h = grid.height * samples
    sub_w = grid.width * samples
    total_samples = samples * samples
    height = np.full((sub_h, sub_w), np.nan, dtype=np.float32)
    flags = np.zeros((sub_h, sub_w), dtype=np.uint16)

    ordered = sorted(polygons, key=lambda p: p.mean_y)
    for poly in ordered:
        if not MIN_POLYGON_EDGES <= poly.edge_count <= MAX_POLYGON_EDGES:
            raise ValueError(f"导航多边形边数非法: {poly.edge_count}")
        if not 0 <= int(poly.flags) <= 0xFFFF:
            raise ValueError("导航多边形 flags 必须是 uint16")
        verts = np.asarray(poly.vertices, dtype=np.float64)
        if not np.isfinite(verts).all():
            # 损坏 tile 不应污染整张世界栅格；单多边形跳过并保留其余结果。
            continue

        cols, rows = grid.world_position(verts[:, 0], verts[:, 2])
        cols = np.asarray(cols, dtype=np.float64)
        rows = np.asarray(rows, dtype=np.float64)
        px = np.rint((cols + 0.5) * samples - 0.5).astype(np.int64)
        py = np.rint((rows + 0.5) * samples - 0.5).astype(np.int64)
        x0 = max(int(px.min()), 0)
        x1 = min(int(px.max()), sub_w - 1)
        y0 = max(int(py.min()), 0)
        y1 = min(int(py.max()), sub_h - 1)
        if x1 < x0 or y1 < y0:
            continue

        cell_x = (np.arange(x0, x1 + 1, dtype=np.float64) + 0.5) / samples - 0.5
        cell_y = (np.arange(y0, y1 + 1, dtype=np.float64) + 0.5) / samples - 0.5
        sample_x, sample_y = np.meshgrid(cell_x, cell_y)
        inside = _points_in_polygon(sample_x, sample_y, cols, rows)
        if not np.any(inside):
            continue

        ys = verts[:, 1]
        min_y = float(ys.min())
        max_y = float(ys.max())
        matrix = np.column_stack((cols, rows, np.ones_like(cols)))
        try:
            coeff, *_ = np.linalg.lstsq(matrix, ys, rcond=None)
        except np.linalg.LinAlgError:
            coeff = None
        if coeff is None or not np.isfinite(coeff).all():
            values = np.full(sample_x.shape, float(ys.mean()), dtype=np.float32)
        else:
            values = (
                sample_x * coeff[0] + sample_y * coeff[1] + coeff[2]
            ).astype(np.float32)
            np.clip(values, min_y, max_y, out=values)

        window_h = height[y0 : y1 + 1, x0 : x1 + 1]
        window_f = flags[y0 : y1 + 1, x0 : x1 + 1]
        take = inside & (np.isnan(window_h) | (window_h <= values + 1e-4))
        window_h[take] = values[take]
        window_f[take] = np.uint16(poly.flags)

    flat_h = (
        height.reshape(grid.height, samples, grid.width, samples)
        .transpose(0, 2, 1, 3)
        .reshape(grid.height, grid.width, total_samples)
    )
    flat_f = (
        flags.reshape(grid.height, samples, grid.width, samples)
        .transpose(0, 2, 1, 3)
        .reshape(grid.height, grid.width, total_samples)
        .astype(np.int64)
    )
    valid = ~np.isnan(flat_h)
    counts = valid.sum(axis=-1)

    # 用 +inf 填充无效样本后排序，既避免 nanmedian 的全 NaN 警告，也便于取中位。
    sorted_h = np.where(valid, flat_h, np.inf)
    sorted_h.sort(axis=-1)
    hi = np.clip(counts // 2, 0, total_samples - 1)
    lo = np.clip((counts - 1) // 2, 0, total_samples - 1)
    median = 0.5 * (
        np.take_along_axis(sorted_h, lo[..., None], axis=-1)[..., 0]
        + np.take_along_axis(sorted_h, hi[..., None], axis=-1)[..., 0]
    )
    median[counts == 0] = np.nan

    sample_flags = np.where(valid, flat_f, -1)
    out_flags = np.zeros((grid.height, grid.width), dtype=np.uint16)
    best_count = np.zeros((grid.height, grid.width), dtype=np.int32)
    for value in np.unique(sample_flags[valid]) if np.any(valid) else ():
        matches = np.sum(sample_flags == int(value), axis=-1)
        better = matches > best_count
        out_flags[better] = np.uint16(int(value))
        best_count[better] = matches[better]

    coverage = counts.astype(np.float32) / np.float32(total_samples)
    return NavGrid(
        height=median.astype(np.float32),
        flags=out_flags,
        coverage=coverage,
        samples=samples,
    )


def _iter_btid_paths(
    paths: Mapping[str, Path | str] | Sequence[Path | str],
) -> Iterable[tuple[str, Path]]:
    if isinstance(paths, Mapping):
        for name, path in paths.items():
            if not isinstance(path, (str, Path)):
                raise TypeError(f"Invalid BTID path for {name}")
            yield str(name), Path(path)
        return
    for path in paths:
        item = Path(path)
        stem = item.stem
        layer = stem.rsplit("_", 1)[-1] if "_" in stem else stem
        yield layer, item


def build_btid_masks(
    btid_paths: Mapping[str, Path | str] | Sequence[Path | str],
    grid: WorldGrid | None = None,
    key: MapKey | tuple[int, int] | None = None,
) -> dict[str, BtidLayerMask]:
    """逐层只读解析 BTID 并生成世界栅格掩码，图层名保持文件名语义。"""
    grid = WorldGrid() if grid is None else grid
    masks: dict[str, BtidLayerMask] = {}
    for name, path in _iter_btid_paths(btid_paths):
        cells = parse_btid(path.read_bytes(), key=key)
        masks[name] = BtidLayerMask.from_cells(name, cells, grid)
    return masks


def default_game_cache_root() -> Path:
    """``%USERPROFILE%/AppData/LocalLow/miHoYo/星布谷地``（可用环境变量覆盖）。"""
    override = os.environ.get("OBSYC_GAME_CACHE_ROOT")
    if override:
        return Path(override).expanduser()
    profile = os.environ.get("USERPROFILE")
    home = Path(profile) if profile else Path.home()
    return home / "AppData" / "LocalLow" / "miHoYo" / "星布谷地"


def discover_game_cache(root: Path | str | None = None) -> list[GameCacheSet]:
    """只读枚举缓存目录，按 (uid, scene, map_id) 配对 navmesh 与 BTID 图层。

    navmesh 同名键出现多份时保留 mtime 最新的（与客户端参考实现一致）；
    BTID 图层名取文件名 ``{scene}_{map_id}_{layer}.bin`` 的 layer 部分。
    目录不存在或不可读时返回空列表，由 CLI 给出清晰提示而不是抛异常。
    """
    base = default_game_cache_root() if root is None else Path(root).expanduser()
    nav_root = base / "Navmesh"
    btid_root = base / "BlockTerrainInfo"
    if not nav_root.is_dir() and not btid_root.is_dir():
        return []

    nav_paths: dict[tuple[str, int, int], Path] = {}
    nav_stamps: dict[tuple[str, int, int], tuple[int, int]] = {}
    if nav_root.is_dir():
        try:
            uid_dirs = list(nav_root.iterdir())
        except OSError:
            uid_dirs = []
        for uid_dir in uid_dirs:
            match = _UID_DIR_RE.match(uid_dir.name)
            if match is None or not uid_dir.is_dir():
                continue
            uid = match.group(1)
            try:
                files = list(uid_dir.iterdir())
            except OSError:
                continue
            for nav in files:
                nav_match = _NAV_FILE_RE.match(nav.name)
                if nav_match is None or not nav.is_file():
                    continue
                scene = int(nav_match.group(1))
                map_id = int(nav_match.group(2))
                cache_key = (uid, scene, map_id)
                try:
                    stat = nav.stat()
                except OSError:
                    continue
                stamp = (int(stat.st_mtime_ns), int(stat.st_size))
                if cache_key not in nav_stamps or stamp > nav_stamps[cache_key]:
                    nav_stamps[cache_key] = stamp
                    nav_paths[cache_key] = nav

    layers: dict[tuple[str, int, int], dict[str, Path]] = {}
    if btid_root.is_dir():
        try:
            uid_dirs = list(btid_root.iterdir())
        except OSError:
            uid_dirs = []
        for uid_dir in uid_dirs:
            match = _UID_DIR_RE.match(uid_dir.name)
            if match is None or not uid_dir.is_dir():
                continue
            uid = match.group(1)
            try:
                files = list(uid_dir.iterdir())
            except OSError:
                continue
            for btid in files:
                btid_match = _BTID_FILE_RE.match(btid.name)
                if btid_match is None or not btid.is_file():
                    continue
                scene = int(btid_match.group(1))
                map_id = int(btid_match.group(2))
                layer = btid_match.group(3).rsplit("_", 1)[-1]
                layers.setdefault((uid, scene, map_id), {})[layer] = btid

    all_keys = sorted(set(nav_paths) | set(layers), key=lambda k: (k[0], k[1], k[2]))
    sets: list[GameCacheSet] = []
    for uid, scene, map_id in all_keys:
        sets.append(
            GameCacheSet(
                root=base,
                uid=uid,
                scene=scene,
                map_id=map_id,
                nav_path=nav_paths.get((uid, scene, map_id)),
                btid_paths=dict(sorted(layers.get((uid, scene, map_id), {}).items())),
            )
        )
    return sets


def load_game_cache_set(
    nav_path: Path | str,
    btid_paths: Mapping[str, Path | str] | Sequence[Path | str],
    grid: WorldGrid | None = None,
    *,
    key: MapKey | tuple[int, int] | None = None,
    surface: int = 0,
    samples: int = 1,
    uid: str = "",
) -> GameCacheWorld:
    """只读加载一个缓存集：NVDB -> 多边形 -> 导航栅格，BTID -> 图层掩码。"""
    grid = WorldGrid() if grid is None else grid
    nav_file = Path(nav_path)
    polygons = parse_nvdb(nav_file.read_bytes(), surface=surface, key=key)
    nav = rasterize_navmesh(polygons, grid, samples=samples)
    layer_masks = build_btid_masks(btid_paths, grid, key=key)
    map_key = _coerce_key(key)
    if map_key is None:
        map_key = _key_from_name(nav_file.name)
    return GameCacheWorld(
        grid=grid,
        key=map_key,
        uid=str(uid),
        polygons=tuple(polygons),
        nav=nav,
        layers=layer_masks,
    )

"""原生 3D NVDB 连续多边形对偶图 + SSFA 漏斗拉直 + 双向台阶跳跃门寻路引擎。

核心第一性原理：
1. 直接消费游戏本地只读 `NVDB`（优先 `Surface_1` 7 cm 安全缩边面，缺失时回退 `Surface_0` 物理面）的原始
   3D 凸多边形 `NavPolygon(vertices=((x,y,z), ...), flags)`，彻底消除 0.6 m 栅格光栅化锯齿与阶梯量化误差。
2. 统一通过共线重叠段检测（容差 8 cm 水平 + `WALK_STEP_TOL=0.33 m` 垂直）建立 `WalkPortal`，天然兼容
   VAND tile 内共享边与跨 tile T-junction 缝隙，零连通域断裂。
3. 精确计算每个多边形到物理外边界（悬崖/水边/墙体）的连续欧氏净空距离，在对偶图 A* 代价中施加平方净空排斥，
   并在 SSFA（Simple Stupid Funnel Algorithm）拉直前对门户端点做有界 `agent_radius_m` 内缩，既得最短连续折线，
   又天然远离障碍边缘不贴墙滑行。
4. 对外边界邻近多边形按实机物理规律（上跳 `0.33..0.93 m`，下跳 `0.33..1.53 m`）自动合成定向 `StepPortal`，
   与连续行走段自然拼接，并可无损转换为 `WeightedPath` 供小地图实时预览 UI 渲染。
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
import heapq
import math
from pathlib import Path
import struct
from typing import Any, Collection, Literal

from obsyc.agent.img_types import MaskBool
from .air_wall import DynamicBarrierSegment
from .game_cache import NavPolygon, WorldGrid, parse_nvdb
from .jump_edges import (
    FALL_PEN_PER_M,
    JUMP_DOWN_MAX,
    JUMP_UP_MAX,
    WALK_STEP_TOL,
)
from .weighted_grid import WeightedPath, WeightedWaypoint

# 连续世界坐标系：+x 为东，+z 为北，+y 为垂直向上（Unity 右手/左手平面投影中 (x, z) 为地面）。
Point2D = tuple[float, float]
Point3D = tuple[float, float, float]

# 跨 tile 共享边/T-junction 重叠检测容差
_PORTAL_NORMAL_TOL_M: float = 0.09
_PORTAL_MIN_OVERLAP_M: float = 0.16
# 台阶跳跃门最大水平边距（实机确认跨越上限约 0.6 m，含双边容差取 1.10 m）
_STEP_PORTAL_MAX_GAP_M: float = 1.10
_STEP_PORTAL_BASE_COST_M: float = 3.2
_MIN_STEP_COMPONENT_POLYS: int = 8


def _cross2(o: Point2D, a: Point2D, b: Point2D) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _dist2(a: Point2D, b: Point2D) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _point_to_segment_dist_and_proj(p: Point2D, a: Point2D, b: Point2D) -> tuple[float, Point2D, float]:
    """计算点 `p` 到线段 `ab` 的欧氏距离、最近投影点及归一化参数 `t ∈ [0, 1]`。"""
    vx, vz = b[0] - a[0], b[1] - a[1]
    l2 = vx * vx + vz * vz
    if l2 <= 1e-12:
        return (_dist2(p, a), a, 0.0)
    t = max(0.0, min(1.0, ((p[0] - a[0]) * vx + (p[1] - a[1]) * vz) / l2))
    proj = (a[0] + t * vx, a[1] + t * vz)
    return (_dist2(p, proj), proj, t)


def _point_in_convex_or_simple_poly_2d(px: float, pz: float, verts_xz: tuple[Point2D, ...]) -> bool:
    """稳健射线法判断点 `(px, pz)` 是否位于 2D 多边形内（兼容顺/逆时针及边界点）。"""
    n = len(verts_xz)
    if n < 3:
        return False
    # 边界容差判定（2 cm 内视为在多边形上）
    for i in range(n):
        d, _, _ = _point_to_segment_dist_and_proj((px, pz), verts_xz[i], verts_xz[(i + 1) % n])
        if d <= 0.02:
            return True
    inside = False
    j = n - 1
    for i in range(n):
        xi, zi = verts_xz[i]
        xj, zj = verts_xz[j]
        if ((zi > pz) != (zj > pz)) and (px < (xj - xi) * (pz - zi) / ((zj - zi) + 1e-18) + xi):
            inside = not inside
        j = i
    return inside


def _collinear_segment_overlap(
    a0: Point2D,
    a1: Point2D,
    b0: Point2D,
    b1: Point2D,
    *,
    normal_tol: float = _PORTAL_NORMAL_TOL_M,
    min_overlap: float = _PORTAL_MIN_OVERLAP_M,
) -> tuple[Point2D, Point2D, float, float] | None:
    """判断两段 2D 边是否共线相邻并求其精确重叠子段 `(p_start, p_end, length, mid_t_on_a)`。"""
    ax, az = a1[0] - a0[0], a1[1] - a0[1]
    alen = math.hypot(ax, az)
    bx, bz = b1[0] - b0[0], b1[1] - b0[1]
    blen = math.hypot(bx, bz)
    if alen < min_overlap or blen < min_overlap:
        return None
    ux, uz = ax / alen, az / alen
    # 方向近平行检查（|sin θ| <= 0.12，约 <= 7°）
    sin_th = abs(ux * (bz / blen) - uz * (bx / blen))
    if sin_th > 0.12:
        return None
    # 端点到直线 a 的法向距离必须 <= normal_tol
    n0 = abs((b0[0] - a0[0]) * (-uz) + (b0[1] - a0[1]) * ux)
    n1 = abs((b1[0] - a0[0]) * (-uz) + (b1[1] - a0[1]) * ux)
    if max(n0, n1) > normal_tol:
        return None
    tb0 = (b0[0] - a0[0]) * ux + (b0[1] - a0[1]) * uz
    tb1 = (b1[0] - a0[0]) * ux + (b1[1] - a0[1]) * uz
    lo = max(0.0, min(tb0, tb1))
    hi = min(alen, max(tb0, tb1))
    ov = hi - lo
    if ov < min_overlap:
        return None
    p0 = (a0[0] + ux * lo, a0[1] + uz * lo)
    p1 = (a0[0] + ux * hi, a0[1] + uz * hi)
    return (p0, p1, ov, 0.5 * (lo + hi) / alen)


def _point_in_blocked_mask(
    x: float,
    z: float,
    blocked_mask: MaskBool,
    world_grid: WorldGrid,
) -> bool:
    """使用与 `WorldToCellEdge` 一致的 `continuous_world_position` 口径查询世界点是否落入禁行掩码。"""
    u, v = world_grid.continuous_world_position(x, z)
    col, row = world_grid.continuous_cell_index(u, v)
    gh, gw = blocked_mask.shape
    return 0 <= row < gh and 0 <= col < gw and bool(blocked_mask[row, col])


def _polygon_hits_blocked_mask(
    centroid_xz: Point2D,
    verts_xz: tuple[Point2D, ...],
    blocked_mask: MaskBool,
    world_grid: WorldGrid,
) -> bool:
    """质心落入禁行掩码，或过半采样点落入禁行掩码时判为禁行多边形。"""
    if _point_in_blocked_mask(centroid_xz[0], centroid_xz[1], blocked_mask, world_grid):
        return True
    total = 1 + len(verts_xz)
    hits = 0
    for vx, vz in verts_xz:
        if _point_in_blocked_mask(vx, vz, blocked_mask, world_grid):
            hits += 1
    return hits * 2 >= total


def _segment_hits_blocked_mask(
    a: Point2D,
    b: Point2D,
    blocked_mask: MaskBool,
    world_grid: WorldGrid,
) -> bool:
    """沿连续线段均匀采样（步长 <= 0.20 m），拦截跨越窄河或低覆盖河岸崖唇的非法门户。"""
    dist = _dist2(a, b)
    steps = max(6, int(math.ceil(dist / 0.20)))
    for i in range(1, steps + 1):
        t = i / float(steps)
        px = a[0] + (b[0] - a[0]) * t
        pz = a[1] + (b[1] - a[1]) * t
        if _point_in_blocked_mask(px, pz, blocked_mask, world_grid):
            return True
    return False


@dataclass(frozen=True, slots=True)
class NavMeshPortal:
    """相邻多边形之间的连续行走门户或定向跨层跳跃门。"""

    src_poly: int
    dst_poly: int
    left: Point2D
    right: Point2D
    mid_xz: Point2D
    mid_y: float
    width_m: float
    kind: Literal["walk", "step_up", "step_down"] = "walk"
    takeoff_xz: Point2D | None = None
    landing_xz: Point2D | None = None
    delta_y_m: float = 0.0
    extra_cost_m: float = 0.0


@dataclass(frozen=True, slots=True)
class NavMeshWaypoint:
    """连续 3D 世界米制路径点（`+x`=东, `+y`=上, `+z`=北）。"""

    x: float
    y: float
    z: float
    poly_id: int
    jump: bool = False
    jump_kind: Literal["none", "step_up", "step_down"] = "none"
    clearance_m: float = 1.0


@dataclass(frozen=True, slots=True)
class NavMeshPath:
    """原生 3D 连续多边形寻路输出。"""

    waypoints: tuple[NavMeshWaypoint, ...]
    poly_ids: tuple[int, ...]
    total_distance_m: float
    total_cost_m: float
    jump_count: int
    reachable: bool
    start_snapped_m: float = 0.0
    goal_snapped_m: float = 0.0

    def to_weighted_path(self, coord_mapper: Any) -> WeightedPath:
        """转换为 `WeightedPath`（全景/预览画布像素坐标 + 跳跃标记），无缝衔接实时预览 UI。"""
        if not self.reachable or not self.waypoints:
            return WeightedPath(waypoints=(), total_cost=float("inf"), reachable=False)
        out: list[WeightedWaypoint] = []
        for wp in self.waypoints:
            cu, cv = coord_mapper.world_xy_to_cell(wp.x, wp.z)
            px, py = coord_mapper.cell_to_pano(cu, cv)
            out.append(
                WeightedWaypoint(
                    x=round(float(px), 2),
                    y=round(float(py), 2),
                    jump=bool(wp.jump),
                )
            )
        return WeightedPath(
            waypoints=tuple(out),
            total_cost=round(float(self.total_cost_m), 3),
            reachable=True,
        )


@dataclass(slots=True)
class _PolyGeom:
    poly_id: int
    verts_xz: tuple[Point2D, ...]
    verts_y: tuple[float, ...]
    centroid_xz: Point2D
    mean_y: float
    bbox: tuple[float, float, float, float]  # (min_x, min_z, max_x, max_z)
    flags: int
    clearance_m: float = 1.5
    walk_comp_id: int = -1


class NavMeshGraph:
    """原生 3D NVDB 连续多边形对偶图（含空间哈希点定位、边界净空场与定向台阶跳跃门）。"""

    def __init__(
        self,
        polys: list[_PolyGeom],
        portals_by_src: dict[int, tuple[NavMeshPortal, ...]],
        boundary_edges: list[tuple[int, Point2D, Point2D, float]],
        *,
        bucket_m: float = 2.4,
        surface_index: int = 0,
    ) -> None:
        self._polys = polys
        self._portals_by_src = portals_by_src
        self._boundary_edges = boundary_edges
        self._bucket_m = max(0.5, float(bucket_m))
        self.surface_index = int(surface_index)

        # 构建多边形与物理外边界的 2D 空间桶，加速点定位与连续净空查询
        self._poly_buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
        self._bnd_buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
        bm = self._bucket_m
        for pg in polys:
            min_x, min_z, max_x, max_z = pg.bbox
            bx0, bx1 = int(math.floor(min_x / bm)), int(math.floor(max_x / bm))
            bz0, bz1 = int(math.floor(min_z / bm)), int(math.floor(max_z / bm))
            for bx in range(bx0, bx1 + 1):
                for bz in range(bz0, bz1 + 1):
                    self._poly_buckets[(bx, bz)].append(pg.poly_id)
        for bidx, (_, ea, eb, _) in enumerate(boundary_edges):
            bx0 = int(math.floor(min(ea[0], eb[0]) / bm))
            bx1 = int(math.floor(max(ea[0], eb[0]) / bm))
            bz0 = int(math.floor(min(ea[1], eb[1]) / bm))
            bz1 = int(math.floor(max(ea[1], eb[1]) / bm))
            for bx in range(bx0, bx1 + 1):
                for bz in range(bz0, bz1 + 1):
                    self._bnd_buckets[(bx, bz)].append(bidx)

    @property
    def polygon_count(self) -> int:
        return len(self._polys)

    @property
    def walk_portal_count(self) -> int:
        return sum(1 for plist in self._portals_by_src.values() for p in plist if p.kind == "walk")

    @property
    def step_portal_count(self) -> int:
        return sum(1 for plist in self._portals_by_src.values() for p in plist if p.kind != "walk")

    def polygon_clearance(self, poly_id: int) -> float:
        return float(self._polys[poly_id].clearance_m) if 0 <= poly_id < len(self._polys) else 0.0

    def polygon_height(self, poly_id: int) -> float:
        return float(self._polys[poly_id].mean_y) if 0 <= poly_id < len(self._polys) else 0.0

    def polygon_centroid(self, poly_id: int) -> Point3D:
        pg = self._polys[poly_id]
        return (pg.centroid_xz[0], pg.mean_y, pg.centroid_xz[1])

    def portals_from(self, poly_id: int) -> tuple[NavMeshPortal, ...]:
        return self._portals_by_src.get(poly_id, ())

    def point_clearance_and_push(
        self,
        pt: Point2D,
        y_ref: float,
        *,
        desired_clearance_m: float = 0.58,
    ) -> tuple[float, Point2D]:
        """计算连续点 `pt` 到同层物理外边界的精确欧氏净空，并返回安全背离外推后的候选点。"""
        bm = self._bucket_m
        bx, bz = int(math.floor(pt[0] / bm)), int(math.floor(pt[1] / bm))
        best_d = 2.5
        best_proj: Point2D | None = None
        for dx in (-1, 0, 1):
            for dz in (-1, 0, 1):
                for bidx in self._bnd_buckets.get((bx + dx, bz + dz), ()):
                    _, ea, eb, ey = self._boundary_edges[bidx]
                    if abs(ey - y_ref) > 0.45:
                        continue
                    d, proj, _ = _point_to_segment_dist_and_proj(pt, ea, eb)
                    if d < best_d:
                        best_d = d
                        best_proj = proj
        if best_proj is None or best_d >= desired_clearance_m or best_d < 1e-5:
            return (best_d, pt)
        vx, vz = pt[0] - best_proj[0], pt[1] - best_proj[1]
        vlen = math.hypot(vx, vz)
        if vlen < 1e-6:
            return (best_d, pt)
        ux, uz = vx / vlen, vz / vlen
        for frac in (1.0, 0.6, 0.3):
            step = (desired_clearance_m - best_d) * frac
            cand = (pt[0] + ux * step, pt[1] + uz * step)
            loc = self.locate_point(cand[0], cand[1], y_hint=y_ref, max_snap_m=0.05)
            if loc is not None and loc[2] <= 0.01 and abs(self.polygon_height(loc[0]) - y_ref) <= 0.35:
                new_d = 2.5
                nbx, nbz = int(math.floor(cand[0] / bm)), int(math.floor(cand[1] / bm))
                for dx in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        for bidx in self._bnd_buckets.get((nbx + dx, nbz + dz), ()):
                            _, ea, eb, ey = self._boundary_edges[bidx]
                            if abs(ey - y_ref) > 0.45:
                                continue
                            nd, _, _ = _point_to_segment_dist_and_proj(cand, ea, eb)
                            if nd < new_d:
                                new_d = nd
                if new_d > best_d + 0.02:
                    return (new_d, cand)
        return (best_d, pt)

    @classmethod
    def from_nvdb_bytes(
        cls,
        data: bytes | bytearray | memoryview,
        *,
        prefer_buffered_surface: bool = False,
        allow_step_portals: bool = True,
        blocked_mask: MaskBool | None = None,
        world_grid: WorldGrid | None = None,
    ) -> "NavMeshGraph":
        """从原始 NVDB 二进制直接构建 3D 连续多边形图（默认 `Surface_0` 全连通物理面，可选 `Surface_1` 缩边面）。"""
        view = memoryview(data)
        surface_count = struct.unpack_from("<I", view, 16)[0] if len(view) >= 20 else 1
        chosen_surface = 1 if (prefer_buffered_surface and surface_count >= 2) else 0
        polys = parse_nvdb(view, surface=chosen_surface)
        if not polys and chosen_surface != 0:
            chosen_surface = 0
            polys = parse_nvdb(view, surface=0)
        return cls.from_polygons(
            polys,
            allow_step_portals=allow_step_portals,
            surface_index=chosen_surface,
            blocked_mask=blocked_mask,
            world_grid=world_grid,
        )

    @classmethod
    def from_nvdb_path(
        cls,
        path: Path | str,
        *,
        prefer_buffered_surface: bool = False,
        allow_step_portals: bool = True,
        blocked_mask: MaskBool | None = None,
        world_grid: WorldGrid | None = None,
    ) -> "NavMeshGraph":
        return cls.from_nvdb_bytes(
            Path(path).read_bytes(),
            prefer_buffered_surface=prefer_buffered_surface,
            allow_step_portals=allow_step_portals,
            blocked_mask=blocked_mask,
            world_grid=world_grid,
        )

    @classmethod
    def from_polygons(
        cls,
        polygons: list[NavPolygon],
        *,
        allow_step_portals: bool = True,
        surface_index: int = 0,
        blocked_mask: MaskBool | None = None,
        world_grid: WorldGrid | None = None,
    ) -> "NavMeshGraph":
        """从 `NavPolygon` 列表构建完整 3D 对偶图、净空场与定向台阶跳跃门。

        传入 `blocked_mask` 与 `world_grid` 时，剔除落入内陆水体/低覆盖河岸崖唇的多边形，
        并禁止跨禁行掩码合成 `WalkPortal` 与 `StepPortal`。
        """
        use_mask = blocked_mask is not None and world_grid is not None
        geoms: list[_PolyGeom] = []
        edge_buckets: dict[tuple[int, int], list[tuple[int, int, Point2D, Point2D, float]]] = defaultdict(list)
        bm = 2.0

        for poly in polygons:
            verts = poly.vertices
            # 统一转为逆时针 2D 绕向，保证 SSFA 门户左右端点定向严格一致（left 在前进方向左侧）
            area2 = 0.0
            for i in range(len(verts)):
                x0, _, z0 = verts[i]
                x1, _, z1 = verts[(i + 1) % len(verts)]
                area2 += x0 * z1 - x1 * z0
            if area2 < 0.0:
                verts = tuple(reversed(verts))
            v_xz = tuple((v[0], v[2]) for v in verts)
            v_y = tuple(v[1] for v in verts)
            xs = [p[0] for p in v_xz]
            zs = [p[1] for p in v_xz]
            cx = sum(xs) / len(xs)
            cz = sum(zs) / len(zs)
            if use_mask and blocked_mask is not None and world_grid is not None:
                if _polygon_hits_blocked_mask((cx, cz), v_xz, blocked_mask, world_grid):
                    continue
            pid = len(geoms)
            my = sum(v_y) / len(v_y)
            pg = _PolyGeom(
                poly_id=pid,
                verts_xz=v_xz,
                verts_y=v_y,
                centroid_xz=(cx, cz),
                mean_y=my,
                bbox=(min(xs), min(zs), max(xs), max(zs)),
                flags=poly.flags,
            )
            geoms.append(pg)
            n = len(v_xz)
            for ei in range(n):
                a = v_xz[ei]
                b = v_xz[(ei + 1) % n]
                ey = 0.5 * (v_y[ei] + v_y[(ei + 1) % n])
                bx0 = int(math.floor(min(a[0], b[0]) / bm))
                bx1 = int(math.floor(max(a[0], b[0]) / bm))
                bz0 = int(math.floor(min(a[1], b[1]) / bm))
                bz1 = int(math.floor(max(a[1], b[1]) / bm))
                rec = (pid, ei, a, b, ey)
                for bx in range(bx0, bx1 + 1):
                    for bz in range(bz0, bz1 + 1):
                        edge_buckets[(bx, bz)].append(rec)

        # 1. 匹配同层连续 WalkPortal（覆盖 tile 内共享边与跨 tile T-junction 重叠边）
        walk_matched_edges: set[tuple[int, int]] = set()
        seen_walk_pairs: set[tuple[int, int]] = set()
        portals_acc: dict[int, list[NavMeshPortal]] = defaultdict(list)

        for bucket_edges in edge_buckets.values():
            m = len(bucket_edges)
            if m < 2:
                continue
            for i in range(m):
                p1, e1, a0, a1, y1 = bucket_edges[i]
                for j in range(i + 1, m):
                    p2, e2, b0, b1, y2 = bucket_edges[j]
                    if p1 == p2:
                        continue
                    pair = (p1, p2) if p1 < p2 else (p2, p1)
                    if pair in seen_walk_pairs:
                        continue
                    if abs(y1 - y2) > WALK_STEP_TOL:
                        continue
                    ov = _collinear_segment_overlap(a0, a1, b0, b1)
                    if ov is None:
                        continue
                    ov_p0, ov_p1, ov_len, _ = ov
                    mid_xz = (0.5 * (ov_p0[0] + ov_p1[0]), 0.5 * (ov_p0[1] + ov_p1[1]))
                    if use_mask and blocked_mask is not None and world_grid is not None:
                        if _point_in_blocked_mask(mid_xz[0], mid_xz[1], blocked_mask, world_grid):
                            continue
                    seen_walk_pairs.add(pair)
                    walk_matched_edges.add((p1, e1))
                    walk_matched_edges.add((p2, e2))
                    mid_y = 0.5 * (y1 + y2)

                    # 按逆时针多边形外法向定向门户 (left, right)：从 p1 看向 p2 时，
                    # 若 cross(c1, ov_p0, ov_p1) > 0 说明 ov_p0 在右、ov_p1 在左（CCW 中左在逆时针侧）。
                    c1 = geoms[p1].centroid_xz
                    if _cross2(c1, ov_p0, ov_p1) >= 0.0:
                        left_12, right_12 = ov_p1, ov_p0
                    else:
                        left_12, right_12 = ov_p0, ov_p1
                    portals_acc[p1].append(
                        NavMeshPortal(
                            src_poly=p1,
                            dst_poly=p2,
                            left=left_12,
                            right=right_12,
                            mid_xz=mid_xz,
                            mid_y=mid_y,
                            width_m=ov_len,
                            kind="walk",
                        )
                    )
                    portals_acc[p2].append(
                        NavMeshPortal(
                            src_poly=p2,
                            dst_poly=p1,
                            left=right_12,
                            right=left_12,
                            mid_xz=mid_xz,
                            mid_y=mid_y,
                            width_m=ov_len,
                            kind="walk",
                        )
                    )

        # 2. 收集所有物理外边界边（非 WalkPortal 边）并计算同层行走连通分量
        boundary_edges: list[tuple[int, Point2D, Point2D, float]] = []
        bnd_buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
        for pg in geoms:
            n = len(pg.verts_xz)
            for ei in range(n):
                if (pg.poly_id, ei) in walk_matched_edges:
                    continue
                a = pg.verts_xz[ei]
                b = pg.verts_xz[(ei + 1) % n]
                ey = 0.5 * (pg.verts_y[ei] + pg.verts_y[(ei + 1) % n])
                bidx = len(boundary_edges)
                boundary_edges.append((pg.poly_id, a, b, ey))
                bx0 = int(math.floor(min(a[0], b[0]) / bm))
                bx1 = int(math.floor(max(a[0], b[0]) / bm))
                bz0 = int(math.floor(min(a[1], b[1]) / bm))
                bz1 = int(math.floor(max(a[1], b[1]) / bm))
                for bx in range(bx0, bx1 + 1):
                    for bz in range(bz0, bz1 + 1):
                        bnd_buckets[(bx, bz)].append(bidx)

        # 同层行走连通分量大小（用于过滤孤立 1 格悬崖小碎块，防止合成非法跳边）
        comp_sizes: dict[int, int] = {}
        comp_id = 0
        for pg in geoms:
            if pg.walk_comp_id >= 0:
                continue
            stack = [pg.poly_id]
            pg.walk_comp_id = comp_id
            members = 0
            while stack:
                cur = stack.pop()
                members += 1
                for pt in portals_acc.get(cur, ()):
                    if pt.kind == "walk" and geoms[pt.dst_poly].walk_comp_id < 0:
                        geoms[pt.dst_poly].walk_comp_id = comp_id
                        stack.append(pt.dst_poly)
            comp_sizes[comp_id] = members
            comp_id += 1

        # 3. 计算每个多边形质心到最近同层外边界的精确欧氏净空距离（截断于 2.5 m）
        for pg in geoms:
            cx, cz = pg.centroid_xz
            bx = int(math.floor(cx / bm))
            bz = int(math.floor(cz / bm))
            best_d = 2.5
            for dx in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for bidx in bnd_buckets.get((bx + dx, bz + dz), ()):
                        _, ea, eb, ey = boundary_edges[bidx]
                        if abs(ey - pg.mean_y) > 0.45:
                            continue
                        d, _, _ = _point_to_segment_dist_and_proj((cx, cz), ea, eb)
                        if d < best_d:
                            best_d = d
            pg.clearance_m = round(best_d, 4)

        # 4. 合成双向 3D StepPortal（上跳 0.33..0.93 m / 下跳 0.33..1.53 m）
        if allow_step_portals and boundary_edges:
            seen_step: set[tuple[int, int]] = set()
            min_comp = min(_MIN_STEP_COMPONENT_POLYS, max(1, len(geoms) // 4))
            for bidx, (p_src, sa, sb, sy) in enumerate(boundary_edges):
                if comp_sizes.get(geoms[p_src].walk_comp_id, 0) < min_comp:
                    continue
                smid = (0.5 * (sa[0] + sb[0]), 0.5 * (sa[1] + sb[1]))
                bx = int(math.floor(smid[0] / bm))
                bz = int(math.floor(smid[1] / bm))
                # 在相邻 3×3 空间桶内寻找跨台阶目标外边界
                for dx in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        for oidx in bnd_buckets.get((bx + dx, bz + dz), ()):
                            if oidx == bidx:
                                continue
                            p_dst, da, db, dy_e = boundary_edges[oidx]
                            if p_dst == p_src or (p_src, p_dst) in seen_step:
                                continue
                            if comp_sizes.get(geoms[p_dst].walk_comp_id, 0) < min_comp:
                                continue
                            dh = dy_e - sy
                            if WALK_STEP_TOL < dh <= JUMP_UP_MAX:
                                skind: Literal["step_up", "step_down"] = "step_up"
                                extra = _STEP_PORTAL_BASE_COST_M
                            elif -JUMP_DOWN_MAX <= dh < -WALK_STEP_TOL:
                                skind = "step_down"
                                extra = _STEP_PORTAL_BASE_COST_M + abs(dh) * FALL_PEN_PER_M * 3.0
                            else:
                                continue
                            d_gap, proj_dst, _ = _point_to_segment_dist_and_proj(smid, da, db)
                            if d_gap > _STEP_PORTAL_MAX_GAP_M:
                                continue
                            # 起跳点与落地点分别从各自边中点向多边形内部收缩 0.22 m，确保起跳稳固不掉崖
                            c_src = geoms[p_src].centroid_xz
                            c_dst = geoms[p_dst].centroid_xz
                            ds_len = max(1e-6, _dist2(smid, c_src))
                            dd_len = max(1e-6, _dist2(proj_dst, c_dst))
                            in_s = min(0.22, ds_len * 0.5)
                            in_d = min(0.22, dd_len * 0.5)
                            takeoff = (
                                smid[0] + (c_src[0] - smid[0]) * (in_s / ds_len),
                                smid[1] + (c_src[1] - smid[1]) * (in_s / ds_len),
                            )
                            landing = (
                                proj_dst[0] + (c_dst[0] - proj_dst[0]) * (in_d / dd_len),
                                proj_dst[1] + (c_dst[1] - proj_dst[1]) * (in_d / dd_len),
                            )
                            if use_mask and blocked_mask is not None and world_grid is not None:
                                # 严禁跨越内陆河道或河岸低覆盖崖唇合成 step_up/step_down 跳边。
                                if _segment_hits_blocked_mask(takeoff, landing, blocked_mask, world_grid) or _segment_hits_blocked_mask(
                                    smid, proj_dst, blocked_mask, world_grid
                                ):
                                    continue
                            seen_step.add((p_src, p_dst))
                            portals_acc[p_src].append(
                                NavMeshPortal(
                                    src_poly=p_src,
                                    dst_poly=p_dst,
                                    left=takeoff,
                                    right=takeoff,
                                    mid_xz=(0.5 * (takeoff[0] + landing[0]), 0.5 * (takeoff[1] + landing[1])),
                                    mid_y=0.5 * (sy + dy_e),
                                    width_m=0.0,
                                    kind=skind,
                                    takeoff_xz=takeoff,
                                    landing_xz=landing,
                                    delta_y_m=round(dh, 4),
                                    extra_cost_m=round(extra, 3),
                                )
                            )

        frozen_portals = {k: tuple(v) for k, v in portals_acc.items()}
        return cls(geoms, frozen_portals, boundary_edges, bucket_m=2.4, surface_index=surface_index)

    def locate_point(
        self,
        x: float,
        z: float,
        *,
        y_hint: float | None = None,
        max_snap_m: float = 4.5,
    ) -> tuple[int, Point2D, float] | None:
        """将连续世界点 `(x, z)` 定位至包含多边形 `(poly_id, snapped_xz, snap_dist_m)`。"""
        if not self._polys:
            return None
        bm = self._bucket_m
        bx, bz = int(math.floor(x / bm)), int(math.floor(z / bm))
        hits: list[tuple[float, int]] = []
        checked: set[int] = set()
        for pid in self._poly_buckets.get((bx, bz), ()):
            checked.add(pid)
            pg = self._polys[pid]
            min_x, min_z, max_x, max_z = pg.bbox
            if x < min_x - 0.03 or x > max_x + 0.03 or z < min_z - 0.03 or z > max_z + 0.03:
                continue
            if _point_in_convex_or_simple_poly_2d(x, z, pg.verts_xz):
                y_diff = abs(pg.mean_y - float(y_hint)) if (y_hint is not None and math.isfinite(float(y_hint))) else 0.0
                hits.append((y_diff, pid))
        if hits:
            hits.sort(key=lambda item: item[0])
            return (hits[0][1], (float(x), float(z)), 0.0)

        # 未精确命中内部时在周边空间桶吸附至最近多边形安全点（向质心微缩 5 cm 防压边界线）
        r_buckets = max(1, int(math.ceil(max_snap_m / bm)))
        best: tuple[float, int, Point2D] | None = None
        for dx in range(-r_buckets, r_buckets + 1):
            for dz in range(-r_buckets, r_buckets + 1):
                for pid in self._poly_buckets.get((bx + dx, bz + dz), ()):
                    if pid in checked:
                        continue
                    checked.add(pid)
                    pg = self._polys[pid]
                    n = len(pg.verts_xz)
                    for ei in range(n):
                        d, proj, _ = _point_to_segment_dist_and_proj((x, z), pg.verts_xz[ei], pg.verts_xz[(ei + 1) % n])
                        if d <= max_snap_m:
                            y_pen = 0.25 * abs(pg.mean_y - float(y_hint)) if (y_hint is not None and math.isfinite(float(y_hint))) else 0.0
                            score = d + y_pen
                            if best is None or score < best[0]:
                                dc = max(1e-6, _dist2(proj, pg.centroid_xz))
                                pull = min(0.06, dc * 0.4)
                                safe_pt = (
                                    proj[0] + (pg.centroid_xz[0] - proj[0]) * (pull / dc),
                                    proj[1] + (pg.centroid_xz[1] - proj[1]) * (pull / dc),
                                )
                                best = (score, pid, safe_pt)
        if best is None:
            return None
        return (best[1], best[2], _dist2((x, z), best[2]))


def _ssfa_funnel_corridor(
    start: Point2D,
    goal: Point2D,
    portals: list[tuple[Point2D, Point2D]],
    *,
    agent_radius_m: float = 0.42,
) -> list[Point2D]:
    """带门户端点安全内缩的 Simple Stupid Funnel Algorithm（SSFA）连续最优路径拉直。"""
    if not portals:
        return [start, goal]

    # 对每道可行走门户向内收缩 agent_radius_m（最多收缩至门户宽度 35% 处，防止窄口塌陷交叉）
    shrunk: list[tuple[Point2D, Point2D]] = []
    for lp, rp in portals:
        w = _dist2(lp, rp)
        if w > 1e-4 and agent_radius_m > 0.0:
            shrink = min(float(agent_radius_m), w * 0.35)
            ratio = shrink / w
            nl = (lp[0] + (rp[0] - lp[0]) * ratio, lp[1] + (rp[1] - lp[1]) * ratio)
            nr = (rp[0] + (lp[0] - rp[0]) * ratio, rp[1] + (lp[1] - rp[1]) * ratio)
            shrunk.append((nl, nr))
        else:
            shrunk.append((lp, rp))
    shrunk.append((goal, goal))

    path: list[Point2D] = [start]
    apex = start
    left = start
    right = start
    apex_idx = 0
    left_idx = 0
    right_idx = 0

    i = 0
    n_p = len(shrunk)
    max_iters = n_p * 8 + 64
    iters = 0
    while i < n_p and iters < max_iters:
        iters += 1
        p_left, p_right = shrunk[i]
        # 更新右漏斗边：在 +x东/+z北 右手平面中，left 位于 right 逆时针侧（cross(apex, right, left) >= 0）。
        # p_right 相对 right 向逆时针内收时 cross(apex, right, p_right) >= 0；未越过 left 时 cross(apex, left, p_right) < 0。
        if _cross2(apex, right, p_right) >= 0.0:
            if apex == right or apex == left or _cross2(apex, left, p_right) < 0.0:
                right = p_right
                right_idx = i
            else:
                # 右边越过左边：固定 left 为新拐点并重启漏斗
                if _dist2(path[-1], left) > 0.03:
                    path.append(left)
                apex = left
                apex_idx = left_idx
                left = apex
                right = apex
                left_idx = apex_idx
                right_idx = apex_idx
                i = apex_idx + 1
                continue
        # 更新左漏斗边：p_left 相对 left 向顺时针内收时 cross(apex, left, p_left) <= 0；
        # 未越过 right 时 cross(apex, right, p_left) > 0。
        if _cross2(apex, left, p_left) <= 0.0:
            if apex == left or apex == right or _cross2(apex, right, p_left) > 0.0:
                left = p_left
                left_idx = i
            else:
                # 左边越过右边：固定 right 为新拐点并重启漏斗
                if _dist2(path[-1], right) > 0.03:
                    path.append(right)
                apex = right
                apex_idx = right_idx
                left = apex
                right = apex
                left_idx = apex_idx
                right_idx = apex_idx
                i = apex_idx + 1
                continue
        i += 1

    if _dist2(path[-1], goal) > 0.02:
        path.append(goal)
    return path


_DYNAMIC_BARRIER_MARGIN_M = 0.08


def _segment_hits_barriers(
    a: Point2D,
    b: Point2D,
    barriers: tuple[DynamicBarrierSegment, ...],
    *,
    margin_m: float = _DYNAMIC_BARRIER_MARGIN_M,
) -> bool:
    return bool(barriers) and any(bar.intersects_segment(a, b, margin_m=margin_m) for bar in barriers)


def _polyline_hits_barriers(
    pts: Sequence[Point2D],
    barriers: tuple[DynamicBarrierSegment, ...],
    *,
    margin_m: float = _DYNAMIC_BARRIER_MARGIN_M,
) -> bool:
    if not barriers:
        return False
    for i in range(len(pts) - 1):
        if _segment_hits_barriers(pts[i], pts[i + 1], barriers, margin_m=margin_m):
            return True
    return False


def plan_navmesh_path(
    graph: NavMeshGraph,
    start_xz: Point2D,
    goal_xz: Point2D,
    *,
    start_y_hint: float | None = None,
    goal_y_hint: float | None = None,
    preferred_clearance_m: float = 1.05,
    clearance_penalty_weight: float = 2.8,
    agent_radius_m: float = 0.48,
    corner_push_clearance_m: float = 0.58,
    allow_jumps: bool = True,
    blocked_edges: Collection[tuple[int, int]] | None = None,
    blocked_barriers: Collection[DynamicBarrierSegment] | None = None,
    max_snap_m: float = 4.5,
) -> NavMeshPath:
    """在原生 3D NVDB 连续多边形对偶图上执行净空感知 A* + SSFA 漏斗拉直，返回连续米制 3D 路径。"""
    s_loc = graph.locate_point(start_xz[0], start_xz[1], y_hint=start_y_hint, max_snap_m=max_snap_m)
    g_loc = graph.locate_point(goal_xz[0], goal_xz[1], y_hint=goal_y_hint, max_snap_m=max_snap_m)
    if s_loc is None or g_loc is None:
        return NavMeshPath(
            (),
            (),
            0.0,
            float("inf"),
            0,
            False,
            start_snapped_m=(float("inf") if s_loc is None else s_loc[2]),
            goal_snapped_m=(float("inf") if g_loc is None else g_loc[2]),
        )

    barriers = tuple(blocked_barriers) if blocked_barriers else ()
    s_poly, s_pt, s_snap = s_loc
    g_poly, g_pt, g_snap = g_loc
    if barriers and any(bar.contains_point(g_pt[0], g_pt[1], margin_m=_DYNAMIC_BARRIER_MARGIN_M) for bar in barriers):
        return NavMeshPath((), (), 0.0, float("inf"), 0, False, s_snap, g_snap)
    if s_poly == g_poly:
        if barriers and any(bar.intersects_segment(s_pt, g_pt, margin_m=_DYNAMIC_BARRIER_MARGIN_M) for bar in barriers):
            return NavMeshPath((), (), 0.0, float("inf"), 0, False, s_snap, g_snap)
        sy = graph.polygon_height(s_poly)
        clr = graph.polygon_clearance(s_poly)
        dist = _dist2(s_pt, g_pt)
        wps = (
            NavMeshWaypoint(s_pt[0], sy, s_pt[1], s_poly, False, "none", clr),
            NavMeshWaypoint(g_pt[0], sy, g_pt[1], g_poly, False, "none", clr),
        )
        return NavMeshPath(wps, (s_poly,), round(dist, 4), round(dist, 4), 0, True, s_snap, g_snap)

    blocked = set(blocked_edges) if blocked_edges else set()
    pref_c = max(0.0, float(preferred_clearance_m))
    clr_w = max(0.0, float(clearance_penalty_weight))

    # A* on continuous polygon dual graph (state = poly_id, entry position tracked for tight metric cost)
    g_score: dict[int, float] = {s_poly: 0.0}
    came_from: dict[int, tuple[int, NavMeshPortal]] = {}
    entry_pos: dict[int, Point2D] = {s_poly: s_pt}
    heap: list[tuple[float, float, int]] = [(_dist2(s_pt, g_pt), 0.0, s_poly)]

    found = False
    while heap:
        _, cur_g, cur = heapq.heappop(heap)
        if cur == g_poly:
            found = True
            break
        if cur_g > g_score.get(cur, float("inf")) + 1e-9:
            continue
        cur_pt = entry_pos[cur]
        cur_clr = graph.polygon_clearance(cur)
        for portal in graph.portals_from(cur):
            if portal.kind != "walk" and not allow_jumps:
                continue
            nxt = portal.dst_poly
            if (cur, nxt) in blocked:
                continue
            nxt_pt = portal.landing_xz if portal.landing_xz is not None else portal.mid_xz
            if barriers and any(
                bar.contains_point(portal.mid_xz[0], portal.mid_xz[1], margin_m=0.10)
                or bar.intersects_segment(cur_pt, nxt_pt, margin_m=_DYNAMIC_BARRIER_MARGIN_M)
                for bar in barriers
            ):
                continue
            if nxt == g_poly and _segment_hits_barriers(nxt_pt, g_pt, barriers, margin_m=_DYNAMIC_BARRIER_MARGIN_M):
                # 动态空气墙横切目标多边形内部：拒绝从被挡侧进入 g_poly，允许 A* 从另一侧未受阻门户绕入。
                continue
            seg_d = _dist2(cur_pt, portal.takeoff_xz if portal.takeoff_xz is not None else portal.mid_xz)
            if portal.takeoff_xz is not None and portal.landing_xz is not None:
                seg_d += _dist2(portal.takeoff_xz, portal.landing_xz)
            # 障碍远离净空排斥：越靠近物理外边界/悬崖代价越高，普适防贴墙滑行
            min_clr = min(cur_clr, graph.polygon_clearance(nxt))
            clr_mul = 1.0
            if pref_c > 1e-4 and min_clr < pref_c:
                deficit = 1.0 - max(0.0, min_clr) / pref_c
                clr_mul += clr_w * (deficit * deficit)
            cand_g = cur_g + seg_d * clr_mul + float(portal.extra_cost_m)
            if cand_g + 1e-9 < g_score.get(nxt, float("inf")):
                g_score[nxt] = cand_g
                came_from[nxt] = (cur, portal)
                entry_pos[nxt] = nxt_pt
                h_est = _dist2(nxt_pt, g_pt)
                heapq.heappush(heap, (cand_g + h_est, cand_g, nxt))

    if not found:
        return NavMeshPath((), (), 0.0, float("inf"), 0, False, s_snap, g_snap)

    # 回溯多边形通道与门户链
    poly_chain: list[int] = [g_poly]
    portal_chain: list[NavMeshPortal] = []
    cur = g_poly
    while cur in came_from:
        prev, pt = came_from[cur]
        portal_chain.append(pt)
        poly_chain.append(prev)
        cur = prev
    poly_chain.reverse()
    portal_chain.reverse()

    # 按 StepPortal 分段，每段纯 WalkPortal 通道内部执行 SSFA 漏斗拉直
    waypoints: list[NavMeshWaypoint] = []
    seg_start = s_pt
    seg_start_poly = s_poly
    seg_portals: list[tuple[Point2D, Point2D]] = []
    seg_portal_mids: list[Point2D] = []
    seg_polys: list[int] = [s_poly]
    jump_count = 0

    def _emit_walk_run(
        run_start: Point2D,
        run_end: Point2D,
        run_portals: list[tuple[Point2D, Point2D]],
        run_portal_mids: list[Point2D],
        run_polys: list[int],
    ) -> None:
        pts = _ssfa_funnel_corridor(run_start, run_end, run_portals, agent_radius_m=agent_radius_m)
        if barriers and _polyline_hits_barriers(pts, barriers, margin_m=_DYNAMIC_BARRIER_MARGIN_M):
            # SSFA 拉直切角穿过动态空气墙时，回退至 A* 已逐段校验无穿墙的门户中点折线。
            fallback_pts: list[Point2D] = [run_start]
            for mid_pt in run_portal_mids:
                if _dist2(fallback_pts[-1], mid_pt) > 0.03:
                    fallback_pts.append(mid_pt)
            if _dist2(fallback_pts[-1], run_end) > 0.03:
                fallback_pts.append(run_end)
            pts = fallback_pts
        last_idx = len(pts) - 1
        # 拐点推离后再做安全共线抽稀：每一步均重新校验动态障碍约束，严禁推离或抽稀重新穿墙。
        run_wps: list[NavMeshWaypoint] = []
        for idx_p, pt_xz in enumerate(pts):
            loc_p = graph.locate_point(pt_xz[0], pt_xz[1], max_snap_m=1.2)
            pid = loc_p[0] if loc_p is not None else run_polys[min(idx_p, len(run_polys) - 1)]
            py = graph.polygon_height(pid)
            if 0 < idx_p < last_idx and corner_push_clearance_m > 0.0:
                pt_clr, pushed = graph.point_clearance_and_push(
                    pt_xz, py, desired_clearance_m=corner_push_clearance_m
                )
                prev_ref = (run_wps[-1].x, run_wps[-1].z) if run_wps else pts[idx_p - 1]
                next_ref = pts[idx_p + 1]
                push_safe = not barriers or (
                    not any(bar.contains_point(pushed[0], pushed[1], margin_m=_DYNAMIC_BARRIER_MARGIN_M) for bar in barriers)
                    and not _segment_hits_barriers(prev_ref, pushed, barriers, margin_m=_DYNAMIC_BARRIER_MARGIN_M)
                    and not _segment_hits_barriers(pushed, next_ref, barriers, margin_m=_DYNAMIC_BARRIER_MARGIN_M)
                )
                if push_safe:
                    pt_xz = pushed
                    loc_pushed = graph.locate_point(pt_xz[0], pt_xz[1], y_hint=py, max_snap_m=0.5)
                    if loc_pushed is not None:
                        pid = loc_pushed[0]
                        py = graph.polygon_height(pid)
                else:
                    pt_clr, _ = graph.point_clearance_and_push(pt_xz, py, desired_clearance_m=0.0)
            else:
                pt_clr, _ = graph.point_clearance_and_push(pt_xz, py, desired_clearance_m=0.0)
            wp = NavMeshWaypoint(
                x=round(pt_xz[0], 4),
                y=round(py, 4),
                z=round(pt_xz[1], 4),
                poly_id=pid,
                jump=False,
                jump_kind="none",
                clearance_m=round(pt_clr, 4),
            )
            if run_wps and _dist2((run_wps[-1].x, run_wps[-1].z), (wp.x, wp.z)) <= 0.03:
                continue
            run_wps.append(wp)

        if len(run_wps) >= 3:
            simplified: list[NavMeshWaypoint] = [run_wps[0]]
            i_s = 1
            while i_s < len(run_wps) - 1:
                a_wp = simplified[-1]
                b_wp = run_wps[i_s]
                c_wp = run_wps[i_s + 1]
                perp_d, _, _ = _point_to_segment_dist_and_proj((b_wp.x, b_wp.z), (a_wp.x, a_wp.z), (c_wp.x, c_wp.z))
                can_skip = False
                if (
                    perp_d <= 0.16
                    and abs(a_wp.y - c_wp.y) <= WALK_STEP_TOL
                    and not _segment_hits_barriers((a_wp.x, a_wp.z), (c_wp.x, c_wp.z), barriers, margin_m=_DYNAMIC_BARRIER_MARGIN_M)
                ):
                    can_skip = True
                    seg_len = _dist2((a_wp.x, a_wp.z), (c_wp.x, c_wp.z))
                    n_chk = max(2, int(math.ceil(seg_len / 0.6)))
                    for k_c in range(1, n_chk):
                        t_c = k_c / float(n_chk)
                        mx = a_wp.x + (c_wp.x - a_wp.x) * t_c
                        mz = a_wp.z + (c_wp.z - a_wp.z) * t_c
                        my = a_wp.y + (c_wp.y - a_wp.y) * t_c
                        loc_m = graph.locate_point(mx, mz, y_hint=my, max_snap_m=0.05)
                        if loc_m is None or loc_m[2] > 0.01 or abs(graph.polygon_height(loc_m[0]) - my) > WALK_STEP_TOL:
                            can_skip = False
                            break
                        clr_m, _ = graph.point_clearance_and_push((mx, mz), my, desired_clearance_m=0.0)
                        if clr_m < 0.30:
                            can_skip = False
                            break
                if not can_skip:
                    simplified.append(b_wp)
                i_s += 1
            simplified.append(run_wps[-1])
            run_wps = simplified

        for wp in run_wps:
            if waypoints and _dist2((waypoints[-1].x, waypoints[-1].z), (wp.x, wp.z)) <= 0.03 and not waypoints[-1].jump:
                continue
            waypoints.append(wp)

    for portal in portal_chain:
        if portal.kind == "walk":
            seg_portals.append((portal.left, portal.right))
            seg_portal_mids.append(portal.mid_xz)
            seg_polys.append(portal.dst_poly)
        else:
            # 先拉直抵达起跳点的行走段
            takeoff = portal.takeoff_xz if portal.takeoff_xz is not None else portal.mid_xz
            landing = portal.landing_xz if portal.landing_xz is not None else portal.mid_xz
            _emit_walk_run(seg_start, takeoff, seg_portals, seg_portal_mids, seg_polys)
            # 标记起跳与落地跨层跳跃点
            jump_count += 1
            j_kind: Literal["step_up", "step_down"] = "step_up" if portal.kind == "step_up" else "step_down"
            waypoints.append(
                NavMeshWaypoint(
                    x=round(landing[0], 4),
                    y=round(graph.polygon_height(portal.dst_poly), 4),
                    z=round(landing[1], 4),
                    poly_id=portal.dst_poly,
                    jump=True,
                    jump_kind=j_kind,
                    clearance_m=graph.polygon_clearance(portal.dst_poly),
                )
            )
            seg_start = landing
            seg_start_poly = portal.dst_poly
            seg_portals = []
            seg_portal_mids = []
            seg_polys = [seg_start_poly]

    _emit_walk_run(seg_start, g_pt, seg_portals, seg_portal_mids, seg_polys)
    if barriers and _polyline_hits_barriers([(w.x, w.z) for w in waypoints], barriers, margin_m=_DYNAMIC_BARRIER_MARGIN_M):
        return NavMeshPath((), (), 0.0, float("inf"), 0, False, s_snap, g_snap)
    total_dist = sum(
        _dist2((waypoints[i].x, waypoints[i].z), (waypoints[i + 1].x, waypoints[i + 1].z))
        for i in range(len(waypoints) - 1)
    )
    return NavMeshPath(
        waypoints=tuple(waypoints),
        poly_ids=tuple(poly_chain),
        total_distance_m=round(total_dist, 4),
        total_cost_m=round(float(g_score[g_poly]), 4),
        jump_count=jump_count,
        reachable=True,
        start_snapped_m=round(s_snap, 4),
        goal_snapped_m=round(g_snap, 4),
    )


def quantize_8way_camera_cmd(
    yaw_err_deg: float,
    *,
    prev_sector: int | None = None,
    hysteresis_deg: float = 4.0,
) -> tuple[int, float, float]:
    """将相机相对方位误差 `yaw_err_deg` 精确量化为 8 向 WASD 单位矢量 `(sector, fwd_cmd, right_cmd)`。

    相比直接向 `driver.move(cos, sin)` 喂连续分量（0.15 死区导致 8.6°..81.4° 全按对角、最大 36.4° 偏航，
    且运动学/光流假设与真实 8 向按键不一致），本函数确保按键、航位推算与 SparseLk 监督三者矢量完全一致，
    并带小幅滞回防止 10 Hz 闭环在 22.5° 扇区界线上抖动换键。
    """
    ang = float(yaw_err_deg) % 360.0
    if prev_sector is not None and 0 <= prev_sector < 8 and hysteresis_deg > 0.0:
        center = prev_sector * 45.0
        diff = ((ang - center + 180.0) % 360.0) - 180.0
        if abs(diff) <= 22.5 + float(hysteresis_deg):
            sector = prev_sector
        else:
            sector = int(math.floor((ang + 22.5) / 45.0)) % 8
    else:
        sector = int(math.floor((ang + 22.5) / 45.0)) % 8

    inv_s2 = 0.7071067811865476
    # (fwd_cmd, right_cmd) 按顺时针 45° 排列：0=W, 1=W+D, 2=D, 3=S+D, 4=S, 5=S+A, 6=A, 7=W+A
    table: tuple[tuple[float, float], ...] = (
        (1.0, 0.0),
        (inv_s2, inv_s2),
        (0.0, 1.0),
        (-inv_s2, inv_s2),
        (-1.0, 0.0),
        (-inv_s2, -inv_s2),
        (0.0, -1.0),
        (inv_s2, -inv_s2),
    )
    fwd_cmd, right_cmd = table[sector]
    return (sector, fwd_cmd, right_cmd)


__all__ = [
    "NavMeshGraph",
    "NavMeshPath",
    "NavMeshPortal",
    "NavMeshWaypoint",
    "plan_navmesh_path",
    "quantize_8way_camera_cmd",
]
